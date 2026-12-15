"""Regenerate canonical FS-COCO-10 files from an already frozen manifest."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))
from export_fscoco_subset import normalize_guide


def digest(image: Image.Image) -> str:
    return hashlib.sha256(np.asarray(image).tobytes()).hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=Path("data/fscoco10_seed2026"))
    parser.add_argument("--category", required=True)
    args = parser.parse_args()
    from datasets import load_dataset
    dataset = load_dataset("xiaoyue1028/fscoco_sketch", split="train",
                           cache_dir=str(Path("results/hf_datasets_cache").resolve()))
    repaired = verified = 0
    for split in ("train", "validation", "test"):
        manifest_path = args.root / split / "prompt_map.json"
        manifest = json.loads(manifest_path.read_text())
        changed = False
        for item in manifest["items"]:
            if item["category"] != args.category:
                continue
            row = dataset[int(item["dataset_index"])]
            sketch = normalize_guide(row["guide"]).resize((512, 512), Image.Resampling.LANCZOS)
            photo = row["image"].convert("RGB").resize((512, 512), Image.Resampling.LANCZOS)
            sketch_path, photo_path = Path(item["sketch"]), Path(item["photo"])
            if not sketch_path.exists():
                sketch_path.parent.mkdir(parents=True, exist_ok=True); sketch.save(sketch_path, optimize=True); repaired += 1
            if not photo_path.exists():
                photo_path.parent.mkdir(parents=True, exist_ok=True); photo.save(photo_path, optimize=True); repaired += 1
            sketch_hash, photo_hash = digest(sketch), digest(photo)
            if item.get("sketch_sha256") != sketch_hash or item.get("photo_sha256") != photo_hash:
                item["sketch_sha256"], item["photo_sha256"] = sketch_hash, photo_hash; changed = True
            item["ink_coverage"] = float(np.mean(np.asarray(sketch.convert("L")) < 235)); changed = True
            assert digest(Image.open(sketch_path).convert("RGB")) == sketch_hash
            assert digest(Image.open(photo_path).convert("RGB")) == photo_hash
            verified += 1
        if changed:
            manifest_path.write_text(json.dumps(manifest, indent=2))
    print(json.dumps({"category": args.category, "records_verified": verified, "files_repaired": repaired}))


if __name__ == "__main__":
    main()
