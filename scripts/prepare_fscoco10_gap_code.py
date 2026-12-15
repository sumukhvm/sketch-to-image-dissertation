"""Prepare the private Kaggle code package for baseline gap experiments."""

from __future__ import annotations

import hashlib
import json
import shutil
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "results" / "kaggle" / "fscoco10_gap_code_source_upload"


def digest(path: Path) -> str:
    value = hashlib.sha256()
    value.update(path.read_bytes())
    return value.hexdigest()


def main() -> None:
    if OUTPUT.exists():
        shutil.rmtree(OUTPUT)
    OUTPUT.mkdir(parents=True)
    files = [
        ROOT / "scripts" / "fscoco10_gap_worker.py",
        ROOT / "scripts" / "run_research_question_suite.py",
        ROOT / "scripts" / "cv2_compat.py",
    ]
    for path in files:
        shutil.copy2(path, OUTPUT / path.name)
    metadata = {
        "title": "FS-COCO-10 Baseline Gap Study Code",
        "id": "sumukhvm2002/fscoco10-gap-study-code",
        "licenses": [{"name": "other"}],
        "isPrivate": True,
    }
    (OUTPUT / "dataset-metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    audit = {"status": "frozen", "files": {path.name: digest(path) for path in files}}
    (OUTPUT / "PACKAGE_AUDIT.json").write_text(json.dumps(audit, indent=2), encoding="utf-8")
    print(json.dumps(audit, indent=2))


if __name__ == "__main__":
    main()
