#!/usr/bin/env python3
"""Find where a trained SketchAA recognizer fails on SwiftSketch ladders."""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch import nn

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from paper_reproductions.sketchaa import SketchAAGraphEncoder
from paper_reproductions.swiftsketch_adapter import stroke_points_from_svg


MEAN = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)


class RecognitionModel(nn.Module):
    def __init__(self, encoder, feature_dim: int, classes: int):
        super().__init__()
        self.encoder = encoder
        self.classifier = nn.Linear(feature_dim, classes)

    def forward(self, image, points):
        return self.classifier(self.encoder(image, points))


def tiny_backbone(feature_dim: int) -> nn.Module:
    return nn.Sequential(
        nn.Conv2d(3, 32, 5, stride=2, padding=2), nn.ReLU(),
        nn.Conv2d(32, feature_dim, 3, stride=2, padding=1), nn.ReLU(),
        nn.Conv2d(feature_dim, feature_dim, 3, stride=2, padding=1), nn.ReLU(),
    )


def build_model(checkpoint: dict) -> RecognitionModel:
    feature_dim = int(checkpoint["feature_dim"])
    if checkpoint["backbone"] == "tiny":
        extractor = tiny_backbone(feature_dim)
        encoder = SketchAAGraphEncoder(
            levels=int(checkpoint["levels"]),
            gcn_layers=int(checkpoint["gcn_layers"]),
            feature_extractor=extractor,
            feature_dim=feature_dim,
            imagenet_pretrained=False,
        )
    else:
        encoder = SketchAAGraphEncoder(
            levels=int(checkpoint["levels"]),
            gcn_layers=int(checkpoint["gcn_layers"]),
            imagenet_pretrained=False,
        )
    model = RecognitionModel(encoder, feature_dim, len(checkpoint["categories"]))
    model.load_state_dict(checkpoint["model"])
    return model


def image_tensor(path: Path) -> torch.Tensor:
    with Image.open(path) as handle:
        array = np.asarray(handle.convert("L"), dtype=np.float32) / 255.0
    tensor = torch.from_numpy(array).unsqueeze(0).repeat(3, 1, 1)
    return (tensor - MEAN) / STD


def first_failed(rows: list[dict], key: str) -> int | None:
    for row in sorted(rows, key=lambda item: int(item["stroke_count"]), reverse=True):
        if row[key]:
            return int(row["stroke_count"])
    return None


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--ladders", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--confidence-drop", type=float, default=0.15)
    return parser.parse_args()


@torch.no_grad()
def main() -> None:
    args = parse_args()
    device = torch.device(args.device)
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    model = build_model(checkpoint).to(device).eval()
    categories = list(checkpoint["categories"])
    rows = []
    boundaries = []

    for manifest_path in sorted(args.ladders.glob("*/manifest.json")):
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        sample = manifest_path.parent.name
        category = sample.replace("_", " ")
        if category not in categories:
            raise ValueError(f"{category!r} is absent from checkpoint categories {categories}")
        target = categories.index(category)
        sample_rows = []
        full_probability = None
        for level in sorted(manifest["levels"], key=lambda item: item["stroke_count"], reverse=True):
            image = image_tensor(Path(level["png"])).unsqueeze(0).to(device)
            strokes = stroke_points_from_svg(Path(level["svg"]))
            points = torch.tensor([point for stroke in strokes for point in stroke], dtype=torch.float32, device=device)
            logits = model(image, [points])
            probabilities = logits.softmax(dim=1)[0]
            predicted_index = int(probabilities.argmax())
            true_probability = float(probabilities[target])
            if full_probability is None:
                full_probability = true_probability
            row = {
                "sample": sample,
                "stroke_count": int(level["stroke_count"]),
                "retained_fraction": float(level["retained_fraction"]),
                "true_category": category,
                "predicted_category": categories[predicted_index],
                "correct": predicted_index == target,
                "true_category_probability": true_probability,
                "predicted_probability": float(probabilities[predicted_index]),
                "confidence_drop_from_32": full_probability - true_probability,
                "recognition_failed": predicted_index != target,
                "confidence_failed": full_probability - true_probability > args.confidence_drop,
                "png": level["png"],
            }
            row["joint_failed"] = row["recognition_failed"] or row["confidence_failed"]
            rows.append(row)
            sample_rows.append(row)
        boundaries.append({
            "sample": sample,
            "correct_at_32": sample_rows[0]["correct"],
            "recognition_failure_strokes": first_failed(sample_rows, "recognition_failed"),
            "confidence_failure_strokes": first_failed(sample_rows, "confidence_failed"),
            "joint_failure_strokes": first_failed(sample_rows, "joint_failed"),
        })

    args.output.mkdir(parents=True, exist_ok=True)
    with (args.output / "per_level_predictions.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    with (args.output / "failure_boundaries.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(boundaries[0]))
        writer.writeheader()
        writer.writerows(boundaries)

    by_count = []
    for count in sorted({int(row["stroke_count"]) for row in rows}, reverse=True):
        selected = [row for row in rows if int(row["stroke_count"]) == count]
        by_count.append({
            "stroke_count": count,
            "accuracy": float(np.mean([row["correct"] for row in selected])),
            "true_category_probability_mean": float(np.mean([row["true_category_probability"] for row in selected])),
            "failure_rate": float(np.mean([row["joint_failed"] for row in selected])),
        })
    report = {
        "status": "cross-domain pilot",
        "checkpoint": str(args.checkpoint.resolve()),
        "checkpoint_epoch": int(checkpoint["epoch"]),
        "checkpoint_validation_accuracy": float(checkpoint["validation_accuracy"]),
        "categories": categories,
        "confidence_drop_threshold": args.confidence_drop,
        "warning": "Seven-class, 700-sample pilot; not the paper's 345-class QuickDraw benchmark.",
        "summary_by_stroke_count": by_count,
        "boundaries": boundaries,
    }
    (args.output / "summary.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
