#!/usr/bin/env python3
"""Prepare a balanced FS-COCO10 source package for SwiftSketch-to-ControlNet."""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_SOURCE = ROOT / "data/fscoco10_seed2026/test"
DEFAULT_OUTPUT = ROOT / "results/kaggle/swiftsketch_controlnet_source_upload"
SELECTED_RANKS = (0, 4, 9)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def select_items(manifest: dict, ranks: tuple[int, ...] = SELECTED_RANKS) -> list[dict]:
    by_category: dict[str, list[dict]] = {}
    for item in manifest["items"]:
        by_category.setdefault(item["category"], []).append(item)
    selected = []
    for category in manifest["categories"]:
        category_items = sorted(by_category[category], key=lambda item: item["rank_in_category"])
        lookup = {item["rank_in_category"]: item for item in category_items}
        missing = [rank for rank in ranks if rank not in lookup]
        if missing:
            raise ValueError(f"{category} is missing ranks {missing}")
        selected.extend(lookup[rank] for rank in ranks)
    return selected


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", type=Path, default=DEFAULT_SOURCE)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    source_manifest = json.loads((args.source / "prompt_map.json").read_text(encoding="utf-8"))
    selected = select_items(source_manifest)
    if len(selected) != 30:
        raise RuntimeError(f"Expected 30 balanced samples, selected {len(selected)}")

    photos = args.output / "photos"
    sketches = args.output / "human_sketches"
    photos.mkdir(parents=True, exist_ok=True)
    sketches.mkdir(parents=True, exist_ok=True)
    packaged = []
    for item in selected:
        stem = item["stem"]
        source_photo = args.source / "photos" / f"{stem}.png"
        source_sketch = args.source / "sketches" / f"{stem}.png"
        if not source_photo.exists() or not source_sketch.exists():
            raise FileNotFoundError(f"Missing paired files for {stem}")
        target_photo = photos / source_photo.name
        target_sketch = sketches / source_sketch.name
        shutil.copy2(source_photo, target_photo)
        shutil.copy2(source_sketch, target_sketch)
        packaged.append({
            "stem": stem,
            "category": item["category"],
            "caption": item["caption"],
            "prompt": item["prompt"],
            "dataset_index": item["dataset_index"],
            "source_rank_in_category": item["rank_in_category"],
            "source_abstraction": item["estimated_abstraction"],
            "photo": f"photos/{stem}.png",
            "human_sketch": f"human_sketches/{stem}.png",
            "photo_sha256": sha256(target_photo),
            "human_sketch_sha256": sha256(target_sketch),
        })

    study = {
        "study": "SwiftSketch-to-ControlNet persistent failure study",
        "status": "frozen_source_manifest",
        "source_split": "FS-COCO10 held-out test",
        "selection": {
            "categories": source_manifest["categories"],
            "ranks_per_category": list(SELECTED_RANKS),
            "interpretation": "low, middle and high source-sketch abstraction strata",
            "sample_count": len(packaged),
        },
        "swiftsketch": {
            "stroke_budgets": [32, 27, 22, 17, 12, 8],
            "seeds": [20, 120, 220],
            "levels_are_independent": True,
        },
        "controlnet": {
            "checkpoint": "lllyasviel/sd-controlnet-scribble",
            "base_model": "stable-diffusion-v1-5/stable-diffusion-v1-5",
            "diffusion_seeds": [42, 142, 242],
            "condition_modes": ["sketch_only", "sketch_text"],
            "steps": 20,
            "guidance_scale": 7.5,
            "conditioning_scale": 1.0,
            "paired_noise_rule": "generation seed depends on source stem and diffusion seed only",
        },
        "items": packaged,
    }
    (args.output / "study_manifest.json").write_text(
        json.dumps(study, indent=2) + "\n", encoding="utf-8"
    )
    (args.output / "dataset-metadata.json").write_text(json.dumps({
        "title": "SwiftSketch ControlNet FSCOCO30 Source",
        "id": "sumukhvm2002/swiftsketch-controlnet-fscoco30",
        "licenses": [{"name": "other"}],
        "isPrivate": True,
    }, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"output": str(args.output), "samples": len(packaged)}, indent=2))


if __name__ == "__main__":
    main()
