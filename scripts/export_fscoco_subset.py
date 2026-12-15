"""
Export a reproducible FS-COCO sketch subset for dissertation benchmarking.

The Hugging Face package stores the sketch guide as a light drawing on a dark
background. This script normalizes each guide to black strokes on a white
background, writes the sketches/photos to disk, and emits a prompt map used by
the comparison runners.
"""

import argparse
import json
import os
import random
import sys
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from nuanced_abstraction_protocol import NuancedMultiDomainAbstractionProtocol


BAD_CAPTION_FRAGMENTS = (
    "high-quality",
    "high quality",
    "professional image",
    "detailed image",
)


def normalize_guide(guide):
    image = guide.convert("L")
    arr = np.array(image)
    if float(arr.mean()) < 127.0:
        arr = 255 - arr
    stroke = arr < 235
    out = np.full(arr.shape, 255, dtype=np.uint8)
    out[stroke] = np.minimum(arr[stroke], 40)
    return Image.fromarray(out, mode="L").convert("RGB")


def clean_caption(text):
    text = " ".join(str(text).replace("\n", " ").split()).strip()
    if not text:
        return ""
    return text[0].upper() + text[1:]


def valid_caption(text):
    lower = text.lower()
    if len(text.split()) < 4:
        return False
    return not any(fragment in lower for fragment in BAD_CAPTION_FRAGMENTS)


def prompt_from_caption(caption):
    return f"{caption}, photorealistic, high quality photography"


def abstraction_score(protocol, sketch):
    score = protocol.score_sketch(sketch)
    return float(score["metrics"]["estimated_abstraction"])


def stratified_select(candidates, num_samples):
    candidates = sorted(candidates, key=lambda item: item["estimated_abstraction"])
    if len(candidates) <= num_samples:
        return candidates

    bins = max(2, min(num_samples, 5))
    selected = []
    used = set()
    per_bin = max(1, num_samples // bins)
    extras = num_samples % bins

    scores = [item["estimated_abstraction"] for item in candidates]
    edges = np.quantile(scores, np.linspace(0.0, 1.0, bins + 1))

    for bin_index in range(bins):
        lo = edges[bin_index]
        hi = edges[bin_index + 1]
        bucket = [
            item
            for item in candidates
            if item["dataset_index"] not in used
            and item["estimated_abstraction"] >= lo
            and (item["estimated_abstraction"] <= hi if bin_index == bins - 1 else item["estimated_abstraction"] < hi)
        ]
        target = per_bin + (1 if bin_index < extras else 0)
        if not bucket:
            continue
        midpoint = (lo + hi) / 2.0
        bucket = sorted(bucket, key=lambda item: abs(item["estimated_abstraction"] - midpoint))
        for item in bucket[:target]:
            selected.append(item)
            used.add(item["dataset_index"])

    if len(selected) < num_samples:
        remaining = [item for item in candidates if item["dataset_index"] not in used]
        stride = max(1, len(remaining) // max(1, num_samples - len(selected)))
        for item in remaining[::stride]:
            selected.append(item)
            used.add(item["dataset_index"])
            if len(selected) >= num_samples:
                break

    return sorted(selected[:num_samples], key=lambda item: item["dataset_index"])


def load_excluded_indices(paths):
    indices = set()
    resolved = []
    for raw_path in paths or []:
        path = Path(raw_path).expanduser().resolve()
        manifest = json.loads(path.read_text(encoding="utf-8"))
        for item in manifest.get("items", []):
            if item.get("dataset_index") is not None:
                indices.add(int(item["dataset_index"]))
        resolved.append(str(path))
    return indices, resolved


def main():
    parser = argparse.ArgumentParser(description="Export a stratified FS-COCO subset.")
    parser.add_argument("--output", default="data/fscoco_subset_n10_seed42")
    parser.add_argument("--num-samples", type=int, default=10)
    parser.add_argument("--candidate-pool", type=int, default=600)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--cache-dir", default="results/hf_datasets_cache")
    parser.add_argument("--resolution", type=int, default=512)
    parser.add_argument(
        "--exclude-manifest",
        action="append",
        default=[],
        help="Manifest whose FS-COCO indices must not appear in this split; repeatable.",
    )
    args = parser.parse_args()

    from datasets import load_dataset

    random.seed(args.seed)
    np.random.seed(args.seed)
    excluded_indices, excluded_manifests = load_excluded_indices(args.exclude_manifest)

    cache_dir = Path(args.cache_dir).resolve()
    dataset = load_dataset(
        "xiaoyue1028/fscoco_sketch",
        split="train",
        cache_dir=str(cache_dir),
    )
    protocol = NuancedMultiDomainAbstractionProtocol(
        resolution=args.resolution,
        default_seed=args.seed,
    )

    population = [index for index in range(len(dataset)) if index not in excluded_indices]
    random.shuffle(population)
    population = population[: min(args.candidate_pool, len(population))]

    candidates = []
    for dataset_index in population:
        row = dataset[dataset_index]
        caption = clean_caption(row["text"])
        if not valid_caption(caption):
            continue
        sketch = normalize_guide(row["guide"]).resize((args.resolution, args.resolution), Image.LANCZOS)
        estimated = abstraction_score(protocol, sketch)
        candidates.append(
            {
                "dataset_index": int(dataset_index),
                "caption": caption,
                "prompt": prompt_from_caption(caption),
                "estimated_abstraction": estimated,
            }
        )

    if len(candidates) < args.num_samples:
        raise RuntimeError(f"Only found {len(candidates)} valid candidates for {args.num_samples} samples.")

    selected = stratified_select(candidates, args.num_samples)

    output = Path(args.output)
    sketch_dir = output / "sketches"
    photo_dir = output / "photos"
    sketch_dir.mkdir(parents=True, exist_ok=True)
    photo_dir.mkdir(parents=True, exist_ok=True)

    prompts = {}
    items = []
    for rank, item in enumerate(selected):
        row = dataset[item["dataset_index"]]
        stem = f"fscoco_{item['dataset_index']:05d}"
        sketch_path = sketch_dir / f"{stem}.png"
        photo_path = photo_dir / f"{stem}.png"
        sketch = normalize_guide(row["guide"]).resize((args.resolution, args.resolution), Image.LANCZOS)
        photo = row["image"].convert("RGB").resize((args.resolution, args.resolution), Image.LANCZOS)
        sketch.save(sketch_path)
        photo.save(photo_path)
        prompts[stem] = item["prompt"]
        items.append(
            {
                "rank": rank,
                "stem": stem,
                "dataset_index": item["dataset_index"],
                "caption": item["caption"],
                "prompt": item["prompt"],
                "estimated_abstraction": item["estimated_abstraction"],
                "sketch": str(sketch_path),
                "photo": str(photo_path),
            }
        )

    manifest = {
        "dataset": "xiaoyue1028/fscoco_sketch",
        "split": "train",
        "num_samples": len(items),
        "candidate_pool": args.candidate_pool,
        "seed": args.seed,
        "resolution": args.resolution,
        "selection": "stratified_by_nmap_estimated_abstraction",
        "excluded_manifests": excluded_manifests,
        "excluded_dataset_indices": sorted(excluded_indices),
        "prompts": prompts,
        "items": items,
    }
    (output / "prompt_map.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    print(f"Exported {len(items)} FS-COCO samples to {output.resolve()}")
    for item in items:
        print(
            f"{item['stem']} idx={item['dataset_index']} "
            f"abstraction={item['estimated_abstraction']:.4f} "
            f"text={item['caption'][:80]}"
        )


if __name__ == "__main__":
    main()
