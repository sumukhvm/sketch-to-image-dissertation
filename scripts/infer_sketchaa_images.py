#!/usr/bin/env python3
"""Run a trained SketchAA classifier on arbitrary raster sketch images."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from skimage.morphology import skeletonize

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from paper_reproductions.abstraction_consistency import normalized_entropy_confidence
from scripts.evaluate_sketchaa_ladder import MEAN, STD, build_model


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("images", nargs="+", type=Path)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--top-k", type=int, default=3)
    return parser.parse_args()


def composite_on_white(path: Path, size: int = 224) -> Image.Image:
    with Image.open(path) as handle:
        rgba = handle.convert("RGBA")
    background = Image.new("RGBA", rgba.size, (255, 255, 255, 255))
    image = Image.alpha_composite(background, rgba).convert("L")
    return image.resize((size, size), Image.Resampling.LANCZOS)


def image_and_points(path: Path) -> tuple[torch.Tensor, torch.Tensor, Image.Image]:
    image = composite_on_white(path)
    array = np.asarray(image, dtype=np.float32)
    ink = array < 245.0
    skeleton = skeletonize(ink)
    y, x = np.nonzero(skeleton)
    if len(x) == 0:
        raise ValueError(f"no sketch strokes found in {path}")

    points = torch.from_numpy(np.stack((x, y), axis=1).astype(np.float32))
    tensor = torch.from_numpy(array / 255.0).unsqueeze(0).repeat(3, 1, 1)
    tensor = (tensor - MEAN) / STD
    return tensor, points, image


@torch.no_grad()
def main() -> None:
    args = parse_args()
    device = torch.device(args.device)
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    model = build_model(checkpoint).to(device).eval()
    categories = list(checkpoint["categories"])
    top_k = min(max(1, args.top_k), len(categories))
    args.output.mkdir(parents=True, exist_ok=True)

    rows = []
    for path in args.images:
        image, points, preview = image_and_points(path)
        logits = model(image.unsqueeze(0).to(device), [points.to(device)])
        probabilities = logits.softmax(dim=1)[0]
        values, indices = probabilities.topk(top_k)
        confidence = float(normalized_entropy_confidence(logits)[0])
        row = {
            "input": str(path.resolve()),
            "known_categories": categories,
            "forced_prediction": categories[int(indices[0])],
            "forced_prediction_probability": float(values[0]),
            "entropy_confidence": confidence,
            "top_predictions": [
                {"category": categories[int(index)], "probability": float(value)}
                for value, index in zip(values, indices)
            ],
            "stroke_point_count_before_sampling": int(len(points)),
            "warning": "Closed-set output: the model must choose one trained category and cannot identify unknown classes.",
        }
        rows.append(row)
        preview.save(args.output / f"{path.stem}_preprocessed.png")

    report = {
        "checkpoint": str(args.checkpoint.resolve()),
        "checkpoint_test_accuracy": checkpoint.get("test_accuracy"),
        "results": rows,
    }
    output_path = args.output / "predictions.json"
    output_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
