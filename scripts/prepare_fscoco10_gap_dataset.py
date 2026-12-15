"""Prepare the private Kaggle dataset containing frozen FS-COCO sketches."""

from __future__ import annotations

import hashlib
import json
import shutil
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "data" / "fscoco10_seed2026"
OUTPUT = ROOT / "results" / "kaggle" / "fscoco10_gap_dataset_source_upload"


def digest(path: Path) -> str:
    value = hashlib.sha256()
    value.update(path.read_bytes())
    return value.hexdigest()


def main() -> None:
    if OUTPUT.exists():
        shutil.rmtree(OUTPUT)
    OUTPUT.mkdir(parents=True)
    files = {}
    for split in ("test", "train"):
        split_output = OUTPUT / split
        split_output.mkdir()
        manifest = SOURCE / split / "prompt_map.json"
        shutil.copy2(manifest, split_output / "prompt_map.json")
        files[f"{split}/prompt_map.json"] = digest(manifest)
        shutil.copytree(SOURCE / split / "sketches", split_output / "sketches")
        files[f"{split}/sketches"] = str(len(list((split_output / "sketches").glob("*.png"))))
    metadata = {
        "title": "FS-COCO-10 Baseline Gap Study Source",
        "id": "sumukhvm2002/fscoco10-gap-study-source",
        "licenses": [{"name": "other"}],
        "isPrivate": True,
    }
    (OUTPUT / "dataset-metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    audit = {
        "status": "frozen",
        "test_items": 100,
        "train_items": 950,
        "purpose": "causal, abstraction, calibration and input-convention baseline study",
        "files": files,
    }
    (OUTPUT / "PACKAGE_AUDIT.json").write_text(json.dumps(audit, indent=2), encoding="utf-8")
    print(json.dumps(audit, indent=2))


if __name__ == "__main__":
    main()
