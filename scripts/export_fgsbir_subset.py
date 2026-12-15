"""
Export FG-SBIR ChairV2/ShoeV2 vector sketches into the comparison-runner layout.

Input repositories store sketches as pickled coordinate arrays and photos as PNGs.
This script rasterizes the vector sketch strokes to black-on-white PNGs, copies the
matched photos, and writes a prompt_map.json that scripts/run_method_comparison.py
can consume directly.
"""

import argparse
import json
import pickle
import random
import re
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageOps


LABEL_PROMPTS = {
    "chair": "a realistic product photo of a chair, clean background, preserve the sketch outline and chair identity",
    "shoe": "a realistic product photo of a shoe, clean background, preserve the sketch outline and shoe identity",
    "handbag": "a realistic product photo of a handbag, clean background, preserve the sketch outline and handbag identity",
}


def safe_stem(text):
    text = str(text).strip().replace("/", "_")
    text = re.sub(r"[^A-Za-z0-9_.-]+", "_", text)
    text = re.sub(r"_+", "_", text).strip("_")
    return text[:120] or "item"


def load_coordinate_pickle(path):
    with Path(path).open("rb") as handle:
        return pickle.load(handle, encoding="latin1")


def split_key(key):
    key = str(key).strip()
    split = "unknown"
    if key.startswith("/"):
        parts = key.strip("/").split("/")
        if len(parts) >= 2:
            split = parts[0]
            basename = parts[-1]
        else:
            basename = parts[0]
    else:
        basename = Path(key).name
    if "_" in basename:
        photo_base, sketch_index = basename.rsplit("_", 1)
    else:
        photo_base, sketch_index = basename, "0"
    return split, photo_base, sketch_index


def vector_stats(points):
    points = np.asarray(points, dtype=np.float32)
    if len(points) == 0:
        return {
            "num_points": 0,
            "num_strokes": 0,
            "stroke_length": 0.0,
            "bbox_area": 0.0,
        }

    diffs = np.diff(points[:, :2], axis=0)
    continuation = points[:-1, 2] != 1
    lengths = np.linalg.norm(diffs, axis=1) * continuation
    mins = points[:, :2].min(axis=0)
    maxs = points[:, :2].max(axis=0)
    bbox = np.maximum(maxs - mins, 0.0)
    return {
        "num_points": int(len(points)),
        "num_strokes": int(np.count_nonzero(points[:, 2] == 1) + 1),
        "stroke_length": float(lengths.sum()),
        "bbox_area": float(bbox[0] * bbox[1]),
    }


def rasterize_vector(points, resolution=512, stroke_width=4):
    points = np.asarray(points, dtype=np.float32)
    image = Image.new("L", (resolution, resolution), 255)
    if len(points) == 0:
        return image.convert("RGB")

    scale = (resolution - 1) / 256.0
    coords = np.clip(points[:, :2] * scale, 0, resolution - 1)
    draw = ImageDraw.Draw(image)

    prev = tuple(coords[0])
    for index in range(1, len(coords)):
        current = tuple(coords[index])
        if points[index - 1, 2] == 1:
            prev = current
            continue
        draw.line([prev, current], fill=0, width=stroke_width, joint="curve")
        prev = current

    return image.convert("RGB")


def fit_on_white(image, resolution=512):
    image = image.convert("RGBA")
    background = Image.new("RGBA", image.size, (255, 255, 255, 255))
    background.alpha_composite(image)
    image = background.convert("RGB")
    image.thumbnail((resolution, resolution), Image.Resampling.LANCZOS)
    canvas = Image.new("RGB", (resolution, resolution), (255, 255, 255))
    canvas.paste(image, ((resolution - image.width) // 2, (resolution - image.height) // 2))
    return canvas


def select_records(records, num_samples, seed):
    if len(records) <= num_samples:
        return records
    rng = random.Random(seed)
    shuffled = records[:]
    rng.shuffle(shuffled)
    shuffled.sort(key=lambda item: item["stats"]["stroke_length"])

    selected = []
    used = set()
    if num_samples == 1:
        midpoint = len(shuffled) // 2
        return [shuffled[midpoint]]

    positions = np.linspace(0, len(shuffled) - 1, num_samples)
    for pos in positions:
        start = int(round(pos))
        for offset in range(len(shuffled)):
            found = False
            for index in (start - offset, start + offset):
                if 0 <= index < len(shuffled) and index not in used:
                    selected.append(shuffled[index])
                    used.add(index)
                    found = True
                    break
            if found or len(selected) >= num_samples:
                break
    return selected[:num_samples]


def make_preview(items, output_path, panel=180):
    if not items:
        return
    rows = len(items)
    grid = Image.new("RGB", (panel * 2, rows * panel), (255, 255, 255))
    for row, item in enumerate(items):
        sketch = Image.open(item["sketch"]).convert("RGB")
        photo = Image.open(item["photo"]).convert("RGB")
        sketch = ImageOps.contain(sketch, (panel, panel), Image.Resampling.LANCZOS)
        photo = ImageOps.contain(photo, (panel, panel), Image.Resampling.LANCZOS)
        grid.paste(sketch, ((panel - sketch.width) // 2, row * panel + (panel - sketch.height) // 2))
        grid.paste(photo, (panel + (panel - photo.width) // 2, row * panel + (panel - photo.height) // 2))
    grid.save(output_path, quality=95)


def main():
    parser = argparse.ArgumentParser(description="Export a small FG-SBIR dataset subset.")
    parser.add_argument("--dataset-name", required=True, help="Dataset label, e.g. ChairV2 or ShoeV2.")
    parser.add_argument("--coordinate", required=True, help="Path to ChairV2_Coordinate or ShoeV2_Coordinate.")
    parser.add_argument("--photo-dir", required=True, help="Directory containing matched product photos.")
    parser.add_argument("--output", required=True, help="Output directory with sketches/photos/prompt_map.json.")
    parser.add_argument("--label", required=True, choices=sorted(LABEL_PROMPTS))
    parser.add_argument("--split", default="test")
    parser.add_argument("--num-samples", type=int, default=3)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--resolution", type=int, default=512)
    parser.add_argument("--stroke-width", type=int, default=4)
    parser.add_argument("--source-url", default="")
    parser.add_argument(
        "--exclude-manifest",
        action="append",
        default=[],
        help="Optional prior prompt_map.json whose source_key entries must be excluded.",
    )
    args = parser.parse_args()

    coordinates = load_coordinate_pickle(args.coordinate)
    photo_dir = Path(args.photo_dir)
    excluded_keys = set()
    for manifest_path in args.exclude_manifest:
        manifest = json.loads(Path(manifest_path).read_text(encoding="utf-8"))
        excluded_keys.update(str(item.get("source_key")) for item in manifest.get("items", []))
    records = []
    for key, points in coordinates.items():
        if str(key) in excluded_keys:
            continue
        split, photo_base, sketch_index = split_key(key)
        if args.split and split != args.split:
            continue
        photo_path = photo_dir / f"{photo_base}.png"
        if not photo_path.exists():
            continue
        stats = vector_stats(points)
        records.append(
            {
                "key": str(key),
                "split": split,
                "photo_base": photo_base,
                "sketch_index": sketch_index,
                "points": points,
                "photo_path": photo_path,
                "stats": stats,
            }
        )

    if not records:
        raise RuntimeError(f"No usable records found for split={args.split!r}.")

    selected = select_records(records, args.num_samples, args.seed)
    output = Path(args.output)
    sketch_dir = output / "sketches"
    photo_out_dir = output / "photos"
    sketch_dir.mkdir(parents=True, exist_ok=True)
    photo_out_dir.mkdir(parents=True, exist_ok=True)

    prompt = LABEL_PROMPTS[args.label]
    prompts = {}
    items = []
    for rank, record in enumerate(selected):
        stem = safe_stem(f"{args.dataset_name}_{rank:03d}_{record['photo_base']}_{record['sketch_index']}")
        sketch_path = sketch_dir / f"{stem}.png"
        photo_path = photo_out_dir / f"{stem}.png"
        rasterize_vector(record["points"], args.resolution, args.stroke_width).save(sketch_path)
        fit_on_white(Image.open(record["photo_path"]), args.resolution).save(photo_path)
        prompts[stem] = prompt
        item = {
            "rank": rank,
            "stem": stem,
            "dataset": args.dataset_name,
            "label": args.label,
            "source_key": record["key"],
            "source_photo": str(record["photo_path"]),
            "split": record["split"],
            "prompt": prompt,
            "sketch": str(sketch_path),
            "photo": str(photo_path),
            **record["stats"],
        }
        items.append(item)

    manifest = {
        "dataset": args.dataset_name,
        "label": args.label,
        "source_url": args.source_url,
        "coordinate_file": str(Path(args.coordinate)),
        "photo_dir": str(photo_dir),
        "split": args.split,
        "num_samples": len(items),
        "seed": args.seed,
        "resolution": args.resolution,
        "selection": "stroke_length_stratified",
        "excluded_source_keys": sorted(excluded_keys),
        "prompts": prompts,
        "items": items,
    }
    (output / "prompt_map.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    make_preview(items, output / "subset_preview.png")

    print(f"Exported {len(items)} {args.dataset_name} samples to {output.resolve()}")
    for item in items:
        print(
            f"{item['stem']} points={item['num_points']} strokes={item['num_strokes']} "
            f"length={item['stroke_length']:.1f}"
        )


if __name__ == "__main__":
    main()
