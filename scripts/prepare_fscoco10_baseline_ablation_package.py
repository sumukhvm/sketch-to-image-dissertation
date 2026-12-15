"""Prepare the private Kaggle code package for focused baseline ablations."""

from __future__ import annotations

import hashlib
import json
import shutil
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "results" / "kaggle" / "fscoco10_baseline_ablation_source_upload"


def digest(path: Path) -> str:
    value = hashlib.sha256()
    value.update(path.read_bytes())
    return value.hexdigest()


def main() -> None:
    OUTPUT.mkdir(parents=True, exist_ok=True)
    files = [
        ROOT / "scripts" / "fscoco10_baseline_ablation_worker.py",
        ROOT / "scripts" / "run_research_question_suite.py",
        ROOT / "scripts" / "cv2_compat.py",
    ]
    for path in files:
        shutil.copy2(path, OUTPUT / path.name)
    metadata = {
        "title": "FS-COCO-10 Baseline Ablation Source",
        "id": "sumukhvm2002/fscoco10-baseline-ablation-source",
        "licenses": [{"name": "other"}],
        "isPrivate": True,
    }
    (OUTPUT / "dataset-metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    audit = {
        "status": "frozen",
        "strength_cases_per_method": 600,
        "abstraction_cases_per_method": 450,
        "total_cases": 2100,
        "strengths": [0.4, 0.7, 1.0],
        "operations": ["regional_deletion", "fragmentation", "distortion"],
        "severities": [0.0, 0.25, 0.5, 0.75, 1.0],
        "abstraction_samples": "three deterministic samples per category, ten categories",
        "files": {path.name: digest(path) for path in files},
    }
    (OUTPUT / "PACKAGE_AUDIT.json").write_text(json.dumps(audit, indent=2), encoding="utf-8")
    print(json.dumps(audit, indent=2))


if __name__ == "__main__":
    main()
