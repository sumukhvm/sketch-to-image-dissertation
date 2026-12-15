"""Create category-matched replacement candidates for manually rejected pairs."""

from __future__ import annotations

import json
import random
import sys
from collections import Counter
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

sys.path.insert(0, str(Path(__file__).resolve().parent))
from export_fscoco10 import category_for_caption
from export_fscoco_subset import clean_caption, normalize_guide, valid_caption
from screen_fscoco10_quality import CategoryScorer, visual_metrics


REJECTIONS = {
    "Q0285": ("kite", "train", 4414, "category mismatch"),
    "Q0349": ("zebra", "train", 87, "zebra crossing rather than animal"),
    "Q0437": ("horse", "train", 5171, "strong repeated watermark"),
    "Q0487": ("clock", "train", 3938, "visible watermark"),
    "Q0650": ("train", "train", 42, "visible watermark"),
    "Q0692": ("bird", "train", 9715, "visible watermark"),
    "Q0719": ("bird", "train", 8680, "decorative border and watermark"),
    "Q0725": ("bird", "train", 9849, "sign rather than visible birds"),
    "Q0888": ("elephant", "train", 7230, "strong watermark"),
    "Q1025": ("bird", "validation", 1631, "composited/fantasy image"),
    "Q1131": ("dog", "test", 8043, "meme text overlay"),
}


def main() -> None:
    from datasets import load_dataset
    root = Path("data/fscoco10_seed2026")
    output = Path("results/fscoco10_quality_screen/replacements"); output.mkdir(parents=True, exist_ok=True)
    dataset = load_dataset("xiaoyue1028/fscoco_sketch", split="train",
                           cache_dir=str(Path("results/hf_datasets_cache").resolve()))
    selected = set()
    for split in ("train", "validation", "test"):
        manifest = json.loads((root / split / "prompt_map.json").read_text())
        selected.update(int(item["dataset_index"]) for item in manifest["items"])
    selected.update(json.loads((root / "dataset_manifest.json").read_text())["excluded_dataset_indices"])
    needs = Counter(category for category, _, _, _ in REJECTIONS.values())
    captions = dataset["text"]
    pools = {category: [] for category in needs}
    for index, raw in enumerate(captions):
        if index in selected:
            continue
        caption = clean_caption(raw)
        category = category_for_caption(caption)
        if category in pools and valid_caption(caption):
            pools[category].append((index, caption))
    rng = random.Random(20260813)
    categories = list(json.loads((root / "dataset_manifest.json").read_text())["categories"])
    scorer = CategoryScorer(categories, "cpu")
    records = []
    for category, count in needs.items():
        rng.shuffle(pools[category])
        candidates = pools[category][:max(8, count * 8)]
        scored = []
        for index, caption in candidates:
            row = dataset[index]
            photo = row["image"].convert("RGB").resize((512, 512), Image.Resampling.LANCZOS)
            sketch = normalize_guide(row["guide"]).resize((512, 512), Image.Resampling.LANCZOS)
            photo_path = output / f"candidate_{category}_{index:05d}_photo.png"
            sketch_path = output / f"candidate_{category}_{index:05d}_sketch.png"
            photo.save(photo_path); sketch.save(sketch_path)
            category_clip, margin, best = scorer.score(photo, category)
            metrics = visual_metrics(photo_path)
            scored.append({"category": category, "dataset_index": index, "caption": caption,
                           "photo": str(photo_path), "sketch": str(sketch_path),
                           "category_clip": category_clip, "category_margin": margin,
                           "best_clip_category": best, **metrics})
        scored.sort(key=lambda item: (item["category_clip"] - 0.002 * item["border_character_components"]), reverse=True)
        for rank, item in enumerate(scored[:count * 5], 1):
            item["candidate_id"] = f"R_{category}_{rank:02d}"
            records.append(item)
    (output / "replacement_candidates.json").write_text(json.dumps(records, indent=2))

    panel, label_h, columns = 220, 75, 5
    rows = int(np.ceil(len(records) / columns))
    canvas = Image.new("RGB", (columns * panel, 45 + rows * (panel + label_h)), "white")
    draw = ImageDraw.Draw(canvas); font = ImageFont.load_default(size=16)
    draw.text((canvas.width // 2, 12), "FS-COCO-10 replacement candidates", fill="black",
              font=ImageFont.load_default(size=22), anchor="ma")
    for position, item in enumerate(records):
        x = position % columns * panel; y = 45 + position // columns * (panel + label_h)
        image = Image.open(item["photo"]); image.thumbnail((panel, panel)); canvas.paste(image, (x, y))
        label = f"{item['candidate_id']} idx {item['dataset_index']}\nCLIP {item['category_clip']:.3f}; text {item['border_character_components']}\n{item['caption'][:29]}"
        draw.multiline_text((x + 4, y + panel + 3), label, fill="black", font=font, spacing=2)
    canvas.save(output / "replacement_candidates.png")
    print(json.dumps({"rejections": len(REJECTIONS), "candidates": len(records)}, indent=2))


if __name__ == "__main__":
    main()
