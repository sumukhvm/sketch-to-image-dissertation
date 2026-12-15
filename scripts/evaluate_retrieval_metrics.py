"""Evaluate zero-shot sketch-to-generated-image retrieval fidelity with CLIP."""

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from PIL import Image


def discover(runs_dir):
    rows = []
    for path in sorted(Path(runs_dir).rglob("metadata.json")):
        metadata = json.loads(path.read_text(encoding="utf-8"))
        generated = path.parent / "generated.png"
        sketch = path.parent / "input_sketch.png"
        if metadata.get("status") == "ok" and generated.exists() and sketch.exists():
            rows.append((metadata, sketch, generated))
    return rows


def encode(model, preprocess, paths, device, batch_size):
    features = []
    with torch.no_grad():
        for start in range(0, len(paths), batch_size):
            batch = torch.stack([
                preprocess(Image.open(path).convert("RGB")) for path in paths[start:start + batch_size]
            ]).to(device)
            encoded = model.encode_image(batch)
            encoded = encoded / encoded.norm(dim=-1, keepdim=True)
            features.append(encoded.cpu())
    return torch.cat(features).numpy()


def retrieval_stats(query, gallery):
    similarity = query @ gallery.T
    order = np.argsort(-similarity, axis=1)
    correct = np.arange(len(query))[:, None]
    ranks = np.argmax(order == correct, axis=1) + 1
    return {
        "recall_at_1": float(np.mean(ranks <= 1)),
        "recall_at_5": float(np.mean(ranks <= 5)),
        "recall_at_10": float(np.mean(ranks <= 10)),
        "mean_reciprocal_rank": float(np.mean(1.0 / ranks)),
        "median_rank": float(np.median(ranks)),
        "mean_rank": float(np.mean(ranks)),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--runs-dir", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--batch-size", type=int, default=16)
    args = parser.parse_args()

    import open_clip

    device = "mps" if torch.backends.mps.is_available() else "cpu"
    model, _, preprocess = open_clip.create_model_and_transforms(
        "ViT-B-32", pretrained="laion2b_s34b_b79k", device=device
    )
    model.eval()

    groups = defaultdict(list)
    for metadata, sketch, generated in discover(args.runs_dir):
        key = (metadata["method"], metadata["condition_mode"], str(metadata.get("seed", "")))
        groups[key].append((metadata["sketch_name"], sketch, generated))

    records = []
    sketch_cache = {}
    for (method, condition, seed), items in sorted(groups.items()):
        items = sorted(items, key=lambda item: item[0])
        stems = [item[0] for item in items]
        missing = [(stem, sketch) for stem, sketch, _ in items if stem not in sketch_cache]
        if missing:
            encoded = encode(model, preprocess, [path for _, path in missing], device, args.batch_size)
            sketch_cache.update({stem: feature for (stem, _), feature in zip(missing, encoded)})
        sketch_features = np.stack([sketch_cache[stem] for stem in stems])
        generated_features = encode(
            model, preprocess, [generated for _, _, generated in items], device, args.batch_size
        )
        forward = retrieval_stats(sketch_features, generated_features)
        reverse = retrieval_stats(generated_features, sketch_features)
        records.append({
            "method": method,
            "condition_mode": condition,
            "seed": seed,
            "n": len(items),
            **{f"sketch_to_image_{key}": value for key, value in forward.items()},
            **{f"image_to_sketch_{key}": value for key, value in reverse.items()},
            "metric_definition": "zero_shot_openclip_vit_b32_gallery_retrieval",
        })

    output = Path(args.output_dir)
    output.mkdir(parents=True, exist_ok=True)
    with (output / "retrieval_metrics.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)
    (output / "retrieval_metrics.json").write_text(json.dumps(records, indent=2), encoding="utf-8")
    print(f"Retrieval metrics: {output / 'retrieval_metrics.csv'}")


if __name__ == "__main__":
    main()
