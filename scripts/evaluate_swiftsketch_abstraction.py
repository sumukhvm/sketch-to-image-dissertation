#!/usr/bin/env python3
"""Measure semantic and structural failure across SwiftSketch stroke prefixes."""

from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageOps
from scipy import ndimage

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from paper_reproductions.sketchaa import assign_points_to_blocks, make_hierarchy
from paper_reproductions.swiftsketch_adapter import stroke_points_from_svg


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--ladders", type=Path, required=True)
    parser.add_argument("--photos", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--skip-clip", action="store_true")
    parser.add_argument("--edge-f1-floor", type=float, default=0.65)
    parser.add_argument("--clip-drop", type=float, default=0.05)
    return parser.parse_args()


def binary_strokes(image: Image.Image) -> np.ndarray:
    return np.asarray(image.convert("L"), dtype=np.uint8) < 200


def tolerant_edge_metrics(candidate: np.ndarray, reference: np.ndarray, tolerance: float = 2.0) -> dict:
    if not candidate.any() or not reference.any():
        return {"edge_precision": 0.0, "edge_recall": 0.0, "edge_f1": 0.0, "chamfer_px": math.inf}
    distance_to_reference = ndimage.distance_transform_edt(~reference)
    distance_to_candidate = ndimage.distance_transform_edt(~candidate)
    precision = float((distance_to_reference[candidate] <= tolerance).mean())
    recall = float((distance_to_candidate[reference] <= tolerance).mean())
    f1 = 2 * precision * recall / max(precision + recall, 1e-12)
    chamfer = 0.5 * (float(distance_to_reference[candidate].mean()) + float(distance_to_candidate[reference].mean()))
    return {"edge_precision": precision, "edge_recall": recall, "edge_f1": f1, "chamfer_px": chamfer}


def sketchaa_coverage(svg_path: Path, levels: int = 3) -> dict:
    strokes = stroke_points_from_svg(svg_path)
    points = np.asarray([point for stroke in strokes for point in stroke], dtype=np.float32)
    blocks = make_hierarchy(224, 224, levels)
    memberships = assign_points_to_blocks(points, blocks)
    result = {"sampled_vector_points": int(len(points))}
    for level in range(1, levels + 1):
        indices = [block.index for block in blocks if block.level == level]
        occupied = sum(bool(len(memberships[index])) for index in indices)
        result[f"sketchaa_l{level}_occupied"] = occupied
        result[f"sketchaa_l{level}_coverage"] = occupied / (level * level)
    return result


class ClipMetrics:
    def __init__(self, device: str):
        import open_clip
        import torch

        self.torch = torch
        self.model, _, self.preprocess = open_clip.create_model_and_transforms(
            "ViT-B-32", pretrained="laion2b_s34b_b79k", device=device
        )
        self.tokenizer = open_clip.get_tokenizer("ViT-B-32")
        self.device = device
        self.model.eval()

    def encode_images(self, images: list[Image.Image]):
        with self.torch.no_grad():
            batch = self.torch.stack([self.preprocess(image.convert("RGB")) for image in images]).to(self.device)
            features = self.model.encode_image(batch)
            return features / features.norm(dim=-1, keepdim=True)

    def encode_text(self, text: str):
        with self.torch.no_grad():
            tokens = self.tokenizer([text]).to(self.device)
            features = self.model.encode_text(tokens)
            return features / features.norm(dim=-1, keepdim=True)


def first_failure(rows: list[dict], key: str) -> int | None:
    for row in sorted(rows, key=lambda item: item["stroke_count"], reverse=True):
        if row[key]:
            return int(row["stroke_count"])
    return None


def save_grid(all_rows: list[dict], output: Path) -> None:
    names = sorted({row["sample"] for row in all_rows})
    counts = sorted({int(row["stroke_count"]) for row in all_rows}, reverse=True)
    tile = 224
    label_width = 110
    header_height = 34
    canvas = Image.new("RGB", (label_width + tile * len(counts), header_height + tile * len(names)), "white")
    draw = ImageDraw.Draw(canvas)
    for column, count in enumerate(counts):
        draw.text((label_width + column * tile + 8, 9), f"{count} strokes", fill="black")
    lookup = {(row["sample"], int(row["stroke_count"])): row for row in all_rows}
    for row_index, name in enumerate(names):
        draw.text((8, header_height + row_index * tile + 10), name.replace("_", " "), fill="black")
        for column, count in enumerate(counts):
            item = lookup[(name, count)]
            with Image.open(item["png"]) as image:
                canvas.paste(ImageOps.contain(image.convert("RGB"), (tile, tile)),
                             (label_width + column * tile, header_height + row_index * tile))
    output.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(output)


def main() -> None:
    args = parse_args()
    manifests = sorted(args.ladders.glob("*/manifest.json"))
    if not manifests:
        raise SystemExit(f"No ladder manifests found in {args.ladders}")
    args.output.mkdir(parents=True, exist_ok=True)
    clip = None if args.skip_clip else ClipMetrics(args.device)
    all_rows: list[dict] = []
    boundaries = []

    for manifest_path in manifests:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        name = manifest_path.parent.name
        photo_path = args.photos / f"{name}.png"
        if not photo_path.exists():
            raise FileNotFoundError(f"Missing source photo: {photo_path}")
        with Image.open(photo_path) as handle:
            photo = handle.convert("RGB")

        levels = sorted(manifest["levels"], key=lambda item: item["stroke_count"], reverse=True)
        images = []
        for level in levels:
            with Image.open(level["png"]) as handle:
                images.append(handle.convert("RGB"))
        reference_edges = binary_strokes(images[0])
        image_features = clip.encode_images([photo] + images) if clip else None
        text_feature = clip.encode_text(f"a photo of a {name.replace('_', ' ')}") if clip else None
        full_clip_image = float((image_features[0] @ image_features[1]).item()) if clip else None

        sample_rows = []
        for index, (level, image) in enumerate(zip(levels, images)):
            metrics = tolerant_edge_metrics(binary_strokes(image), reference_edges)
            row = {
                "sample": name,
                "stroke_count": int(level["stroke_count"]),
                "retained_fraction": float(level["retained_fraction"]),
                "photo": str(photo_path.resolve()),
                "svg": level["svg"],
                "png": level["png"],
                **metrics,
                **sketchaa_coverage(Path(level["svg"])),
            }
            if clip:
                feature = image_features[index + 1]
                row["clip_image_to_photo"] = float((image_features[0] @ feature).item())
                row["clip_text"] = float((text_feature[0] @ feature).item())
                row["clip_drop_from_full"] = full_clip_image - row["clip_image_to_photo"]
            else:
                row.update({"clip_image_to_photo": "", "clip_text": "", "clip_drop_from_full": ""})
            row["structure_failed"] = row["edge_f1"] < args.edge_f1_floor
            row["semantic_failed"] = bool(clip and row["clip_drop_from_full"] > args.clip_drop)
            row["joint_failed"] = row["structure_failed"] or row["semantic_failed"]
            sample_rows.append(row)
            all_rows.append(row)

        boundaries.append({
            "sample": name,
            "structure_failure_strokes": first_failure(sample_rows, "structure_failed"),
            "semantic_failure_strokes": first_failure(sample_rows, "semantic_failed") if clip else None,
            "joint_failure_strokes": first_failure(sample_rows, "joint_failed"),
        })

    fieldnames = list(all_rows[0].keys())
    with (args.output / "per_level_metrics.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(all_rows)
    with (args.output / "failure_boundaries.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(boundaries[0].keys()))
        writer.writeheader()
        writer.writerows(boundaries)

    counts = sorted({int(row["stroke_count"]) for row in all_rows}, reverse=True)
    summary = []
    for count in counts:
        selected = [row for row in all_rows if int(row["stroke_count"]) == count]
        summary.append({
            "stroke_count": count,
            "n": len(selected),
            "edge_f1_mean": float(np.mean([row["edge_f1"] for row in selected])),
            "chamfer_px_mean": float(np.mean([row["chamfer_px"] for row in selected])),
            "clip_image_to_photo_mean": (
                float(np.mean([row["clip_image_to_photo"] for row in selected])) if clip else None
            ),
            "semantic_failure_rate": float(np.mean([row["semantic_failed"] for row in selected])),
            "structure_failure_rate": float(np.mean([row["structure_failed"] for row in selected])),
        })
    (args.output / "summary.json").write_text(json.dumps({
        "status": "pilot",
        "thresholds": {
            "edge_f1_floor": args.edge_f1_floor,
            "maximum_clip_drop_from_32_strokes": args.clip_drop,
            "warning": "Operational pilot thresholds; calibrate on a validation set before final dissertation claims.",
        },
        "summary_by_stroke_count": summary,
        "boundaries": boundaries,
    }, indent=2) + "\n", encoding="utf-8")
    save_grid(all_rows, args.output / "abstraction_ladder_grid.png")
    print(json.dumps({"samples": len(manifests), "levels": len(all_rows), "output": str(args.output)}, indent=2))


if __name__ == "__main__":
    main()
