"""Create the frozen caption-derived FS-COCO-10 dissertation subset.

FS-COCO does not provide category labels. Categories here are derived from
caption regexes with singular/plural and common synonym normalisation. Records
matching multiple selected categories, low-information boilerplate captions,
and all prior dissertation FS-COCO manifests are excluded before splitting.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
import sys
from collections import Counter
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))
from export_fscoco_subset import clean_caption, normalize_guide, prompt_from_caption, valid_caption


CATEGORY_PATTERNS = {
    "aircraft": r"\b(?:aircraft|airplanes?|aeroplanes?|planes?|aero\s*planes?|jets?|fighter\s+jets?|flights?)\b",
    "giraffe": r"\bgiraffes?\b",
    "kite": r"\bkites?\b",
    "zebra": r"\bzebras?\b",
    "horse": r"\bhorses?\b",
    "clock": r"\bclocks?\b",
    "train": r"\btrains?\b",
    "bird": r"\bbirds?\b",
    "dog": r"\bdogs?\b",
    "elephant": r"\belephants?\b",
}


def load_exclusions(paths: list[Path]) -> tuple[set[int], list[str]]:
    indices: set[int] = set()
    resolved = []
    for path in paths:
        manifest = json.loads(path.read_text(encoding="utf-8"))
        indices.update(int(item["dataset_index"]) for item in manifest.get("items", [])
                       if item.get("dataset_index") is not None)
        resolved.append(str(path.resolve()))
    return indices, resolved


def category_for_caption(caption: str) -> str | None:
    matches = [category for category, pattern in CATEGORY_PATTERNS.items()
               if re.search(pattern, caption.lower())]
    return matches[0] if len(matches) == 1 else None


def deterministic_order(items: list[dict], seed: int) -> list[dict]:
    """Return a seeded order without decoding image columns during selection."""
    ordered = list(items)
    rng = random.Random(seed)
    rng.shuffle(ordered)
    return ordered


def save_pair(row: dict, destination: Path, stem: str, resolution: int) -> tuple[Path, Path, str, str]:
    sketch = normalize_guide(row["guide"]).resize((resolution, resolution), Image.Resampling.LANCZOS)
    photo = row["image"].convert("RGB").resize((resolution, resolution), Image.Resampling.LANCZOS)
    sketch_path = destination / "sketches" / f"{stem}.png"
    photo_path = destination / "photos" / f"{stem}.png"
    sketch_path.parent.mkdir(parents=True, exist_ok=True)
    photo_path.parent.mkdir(parents=True, exist_ok=True)
    sketch.save(sketch_path, optimize=True)
    photo.save(photo_path, optimize=True)
    sketch_hash = hashlib.sha256(np.asarray(sketch).tobytes()).hexdigest()
    photo_hash = hashlib.sha256(np.asarray(photo).tobytes()).hexdigest()
    return sketch_path, photo_path, sketch_hash, photo_hash


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=Path("data/fscoco10_seed2026"))
    parser.add_argument("--train-per-category", type=int, default=95)
    parser.add_argument("--validation-per-category", type=int, default=10)
    parser.add_argument("--test-per-category", type=int, default=10)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--resolution", type=int, default=512)
    parser.add_argument("--cache-dir", type=Path, default=Path("results/hf_datasets_cache"))
    parser.add_argument("--exclude-manifest", action="append", type=Path, default=[])
    args = parser.parse_args()

    from datasets import load_dataset
    dataset = load_dataset("xiaoyue1028/fscoco_sketch", split="train", cache_dir=str(args.cache_dir.resolve()))
    excluded, exclusion_paths = load_exclusions(args.exclude_manifest)
    required = args.train_per_category + args.validation_per_category + args.test_per_category

    candidates = {category: [] for category in CATEGORY_PATTERNS}
    rejection_counts = Counter()
    captions = dataset["text"]
    for dataset_index, raw_caption in enumerate(captions):
        if dataset_index in excluded:
            rejection_counts["prior_experiment"] += 1
            continue
        caption = clean_caption(raw_caption)
        if not valid_caption(caption):
            rejection_counts["invalid_caption"] += 1
            continue
        category = category_for_caption(caption)
        if category is None:
            rejection_counts["zero_or_multiple_categories"] += 1
            continue
        candidates[category].append({
            "dataset_index": dataset_index,
            "category": category,
            "caption": caption,
            "prompt": prompt_from_caption(caption),
        })

    for category, items in candidates.items():
        if len(items) < required:
            raise RuntimeError(f"{category} has {len(items)} valid candidates; {required} required")

    split_sizes = {"train": args.train_per_category, "validation": args.validation_per_category,
                   "test": args.test_per_category}
    manifests = {split: {"items": [], "prompts": {}} for split in split_sizes}
    selected_indices: set[int] = set()
    sketch_hashes: set[str] = set()
    photo_hashes: set[str] = set()
    category_counts = {}
    for category_index, (category, items) in enumerate(candidates.items()):
        ordered = deterministic_order(items, args.seed + category_index)
        selected = ordered[:required]
        cursor = 0
        category_counts[category] = {"available": len(items), "selected": required}
        for split, count in split_sizes.items():
            for rank_in_category, item in enumerate(selected[cursor:cursor + count]):
                dataset_index = item["dataset_index"]
                if dataset_index in selected_indices:
                    raise RuntimeError(f"Dataset index leakage: {dataset_index}")
                selected_indices.add(dataset_index)
                stem = f"fscoco10_{category}_{dataset_index:05d}"
                split_dir = args.output / split
                row = dataset[dataset_index]
                sketch_for_density = normalize_guide(row["guide"]).resize(
                    (args.resolution, args.resolution), Image.Resampling.LANCZOS
                )
                item["ink_coverage"] = float(np.mean(
                    np.asarray(sketch_for_density.convert("L"), dtype=np.uint8) < 235
                ))
                sketch_path, photo_path, sketch_hash, photo_hash = save_pair(row, split_dir, stem, args.resolution)
                if sketch_hash in sketch_hashes or photo_hash in photo_hashes:
                    raise RuntimeError(f"Image-content leakage at dataset index {dataset_index}")
                sketch_hashes.add(sketch_hash); photo_hashes.add(photo_hash)
                record = {**item, "stem": stem, "split": split, "rank_in_category": rank_in_category,
                          "sketch": str(sketch_path), "photo": str(photo_path),
                          "sketch_sha256": sketch_hash, "photo_sha256": photo_hash}
                manifests[split]["items"].append(record)
                manifests[split]["prompts"][stem] = item["prompt"]
            cursor += count

    common = {
        "dataset": "xiaoyue1028/fscoco_sketch",
        "study_name": "FS-COCO-10",
        "label_source": "exclusive synonym-normalised caption regex",
        "categories": list(CATEGORY_PATTERNS),
        "category_patterns": CATEGORY_PATTERNS,
        "seed": args.seed,
        "resolution": args.resolution,
        "selection": "category-balanced deterministic random sampling; ink coverage recorded post-selection",
        "excluded_manifests": exclusion_paths,
        "excluded_dataset_indices": sorted(excluded),
    }
    for split, content in manifests.items():
        content.update(common, split=split, num_samples=len(content["items"]),
                       per_category=split_sizes[split])
        (args.output / split / "prompt_map.json").write_text(json.dumps(content, indent=2), encoding="utf-8")

    summary = {**common, "status": "complete", "total_samples": len(selected_indices),
               "split_sizes": {split: len(content["items"]) for split, content in manifests.items()},
               "per_category_split": split_sizes, "category_counts": category_counts,
               "rejection_counts": dict(rejection_counts), "leakage_checks": {
                   "unique_dataset_indices": len(selected_indices), "unique_sketch_hashes": len(sketch_hashes),
                   "unique_photo_hashes": len(photo_hashes), "prior_manifest_overlap": 0}}
    (args.output / "dataset_manifest.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
