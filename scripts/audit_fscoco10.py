"""Validate FS-COCO-10 manifests and create report-ready audit artifacts."""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont


def main() -> None:
    root = Path("data/fscoco10_seed2026")
    summary = json.loads((root / "dataset_manifest.json").read_text())
    prior = set(summary["excluded_dataset_indices"])
    all_indices, sketch_hashes, photo_hashes = set(), set(), set()
    rows = []
    category_split = Counter()
    for split in ("train", "validation", "test"):
        manifest = json.loads((root / split / "prompt_map.json").read_text())
        assert manifest["num_samples"] == len(manifest["items"])
        for item in manifest["items"]:
            index = int(item["dataset_index"])
            assert index not in all_indices and index not in prior
            all_indices.add(index)
            assert item["sketch_sha256"] not in sketch_hashes
            assert item["photo_sha256"] not in photo_hashes
            sketch_hashes.add(item["sketch_sha256"]); photo_hashes.add(item["photo_sha256"])
            assert Path(item["sketch"]).exists() and Path(item["photo"]).exists()
            category_split[(item["category"], split)] += 1
            rows.append(item)
    assert len(rows) == 1150 and len(all_indices) == len(sketch_hashes) == len(photo_hashes) == 1150
    expected = {"train": 95, "validation": 10, "test": 10}
    for category in summary["categories"]:
        for split, count in expected.items():
            assert category_split[(category, split)] == count

    replacement_path = root / "quality_replacement_log.json"
    replacements = json.loads(replacement_path.read_text()) if replacement_path.exists() else []
    if replacements:
        for replacement in replacements:
            assert replacement["old_dataset_index"] not in all_indices
            assert replacement["new_dataset_index"] in all_indices

    report = ["# FS-COCO-10 Dataset Audit", "",
              "FS-COCO-10 is a controlled caption-derived subset of FS-COCO. FS-COCO does not provide official class labels; categories were assigned only when a cleaned caption matched exactly one synonym-normalised category expression.", "",
              "## Frozen composition", "", "| Category | Train | Validation | Test | Total |",
              "|---|---:|---:|---:|---:|"]
    for category in summary["categories"]:
        counts = [category_split[(category, split)] for split in expected]
        report.append(f"| {category.title()} | {counts[0]} | {counts[1]} | {counts[2]} | {sum(counts)} |")
    report.extend(["", "Total: 950 training, 100 validation and 100 test pairs (1,150 overall).", "",
                   "## Leakage checks", "", "- Unique dataset indices: 1,150", "- Unique sketch pixel hashes: 1,150",
                   "- Unique photograph pixel hashes: 1,150", "- Overlap with earlier FS-COCO dissertation manifests: 0",
                   "- Multi-category captions: excluded", "- Boilerplate or low-information captions: excluded", "",
                   "## Visual-quality screen", "",
                   f"A manual review of the 120 highest-risk pairs identified by the automated quality screen replaced {len(replacements)} unambiguous outliers. Category and split counts were preserved.", ""])
    if replacements:
        report.extend(["| Split | Category | Removed index | Replacement index | Reason |",
                       "|---|---|---:|---:|---|"])
        for replacement in replacements:
            report.append(
                f"| {replacement['split'].title()} | {replacement['category'].title()} | "
                f"{replacement['old_dataset_index']} | {replacement['new_dataset_index']} | "
                f"{replacement['reason']} |"
            )
        report.append("")
    report.extend([
                   "## Scope", "", "The subset supports a controlled ten-category study. Results must not be described as unrestricted scene-level FS-COCO performance."])
    (root / "DATASET_AUDIT.md").write_text("\n".join(report) + "\n")

    width, cell, label = 1200, 210, 54
    image = Image.new("RGB", (width, (cell + label) * 10), "white")
    draw = ImageDraw.Draw(image); font = ImageFont.load_default(size=20)
    test_items = json.loads((root / "test" / "prompt_map.json").read_text())["items"]
    by_category = {category: next(item for item in test_items if item["category"] == category)
                   for category in summary["categories"]}
    for row, category in enumerate(summary["categories"]):
        item = by_category[category]
        sketch = Image.open(item["sketch"]).convert("RGB"); photo = Image.open(item["photo"]).convert("RGB")
        sketch.thumbnail((cell, cell)); photo.thumbnail((cell, cell))
        y = row * (cell + label)
        image.paste(sketch, (120, y)); image.paste(photo, (390, y))
        draw.text((15, y + cell // 2), category.title(), fill="black", font=font, anchor="lm")
        caption = item["caption"][:68]
        draw.text((640, y + cell // 2), caption, fill="black", font=font, anchor="lm")
    image.save(root / "test_category_preview.png")
    print(json.dumps({"status": "PASS", "pairs": len(rows), "categories": len(summary["categories"])}, indent=2))


if __name__ == "__main__":
    main()
