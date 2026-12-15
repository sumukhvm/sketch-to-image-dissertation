"""Freeze the private Kaggle source package for the FS-COCO-10 comparison."""

from __future__ import annotations

import hashlib
import json
import shutil
from pathlib import Path

import numpy as np
from PIL import Image


ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "data" / "fscoco10_seed2026" / "test"
OUTPUT = ROOT / "results" / "kaggle" / "fscoco10_baseline_source_upload"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def pixel_sha256(path: Path) -> str:
    image = Image.open(path).convert("RGB")
    return hashlib.sha256(np.asarray(image).tobytes()).hexdigest()


def main() -> None:
    manifest = json.loads((SOURCE / "prompt_map.json").read_text(encoding="utf-8"))
    if len(manifest.get("items", [])) != 100:
        raise RuntimeError("The frozen FS-COCO-10 test manifest must contain exactly 100 items")

    OUTPUT.mkdir(parents=True, exist_ok=True)
    sketches = OUTPUT / "sketches"
    sketches.mkdir(exist_ok=True)
    expected_names = set()
    for item in manifest["items"]:
        name = f"{item['stem']}.png"
        expected_names.add(name)
        source = SOURCE / "sketches" / name
        if pixel_sha256(source) != item["sketch_sha256"]:
            raise RuntimeError(f"Sketch checksum mismatch: {source}")
        shutil.copy2(source, sketches / name)

    for existing in sketches.glob("*.png"):
        if existing.name not in expected_names:
            existing.unlink()
    shutil.copy2(SOURCE / "prompt_map.json", OUTPUT / "prompt_map.json")
    shutil.copy2(ROOT / "scripts" / "fscoco10_baseline_worker.py", OUTPUT / "fscoco10_baseline_worker.py")

    metadata = {
        "title": "FS-COCO-10 Baseline Comparison Source",
        "id": "sumukhvm2002/fscoco10-baseline-comparison-source",
        "licenses": [{"name": "other"}],
        "isPrivate": True,
    }
    (OUTPUT / "dataset-metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    package = {
        "status": "frozen",
        "samples": len(expected_names),
        "categories": sorted({item["category"] for item in manifest["items"]}),
        "manifest_sha256": sha256(OUTPUT / "prompt_map.json"),
        "worker_sha256": sha256(OUTPUT / "fscoco10_baseline_worker.py"),
        "sketch_pixel_hashes_verified": True,
    }
    (OUTPUT / "PACKAGE_AUDIT.json").write_text(json.dumps(package, indent=2), encoding="utf-8")
    print(json.dumps(package, indent=2))


if __name__ == "__main__":
    main()
