#!/usr/bin/env python3
"""Download/prepare a balanced QuickDraw subset for SketchAA recognition."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from paper_reproductions.quickdraw import prepare_quickdraw_arrays, split_arrays


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--categories", nargs="+", default=["angel", "camel", "chair", "crab", "horse", "ice cream", "rabbit"])
    parser.add_argument("--samples-per-category", type=int, default=1000)
    parser.add_argument("--image-size", type=int, default=224)
    parser.add_argument("--maximum-points", type=int, default=20)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--source-dir", type=Path)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    arrays, labels = prepare_quickdraw_arrays(
        args.categories,
        samples_per_category=args.samples_per_category,
        image_size=args.image_size,
        maximum_points=args.maximum_points,
        seed=args.seed,
        source_dir=args.source_dir,
    )
    splits = split_arrays(arrays)
    args.output.mkdir(parents=True, exist_ok=True)
    for name, split in splits.items():
        np.savez_compressed(args.output / f"{name}.npz", **split)
        print(f"{name}: {len(split['labels'])} samples")
    manifest = {
        "source": "Google QuickDraw simplified vector dataset",
        "categories": labels,
        "samples_per_category": args.samples_per_category,
        "image_size": args.image_size,
        "maximum_points": args.maximum_points,
        "seed": args.seed,
        "splits": {name: len(split["labels"]) for name, split in splits.items()},
    }
    (args.output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
