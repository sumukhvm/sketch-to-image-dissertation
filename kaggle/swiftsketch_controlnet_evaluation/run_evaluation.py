"""Evaluate the completed private SwiftSketch-ControlNet failure study."""

from __future__ import annotations

import json
import subprocess
import sys
import zipfile
from pathlib import Path


WORK = Path("/kaggle/working")
OUTPUT = WORK / "swiftsketch_controlnet_evaluation"


def find_study() -> Path:
    for completion in Path("/kaggle/input").rglob("completion.json"):
        payload = json.loads(completion.read_text(encoding="utf-8"))
        if payload.get("controlnet_images") == 3420:
            return completion.parent

    archives = list(Path("/kaggle/input").rglob("swiftsketch_controlnet_study.zip"))
    if not archives:
        raise FileNotFoundError("Completed SwiftSketch-ControlNet study was not mounted")
    extracted = WORK / "study_input"
    with zipfile.ZipFile(archives[0]) as handle:
        handle.extractall(extracted)
    completions = list(extracted.rglob("completion.json"))
    if len(completions) != 1:
        raise RuntimeError(f"Expected one completion manifest, found {len(completions)}")
    return completions[0].parent


def main() -> None:
    subprocess.run(
        [
            sys.executable,
            "-m",
            "pip",
            "install",
            "-q",
            "open_clip_torch>=2.29,<3",
            "lpips>=0.1.4,<0.2",
        ],
        check=True,
    )
    study = find_study()
    print(json.dumps({"study": str(study), "output": str(OUTPUT)}, indent=2), flush=True)
    subprocess.run(
        [
            sys.executable,
            str(Path(__file__).with_name("evaluate_swiftsketch_controlnet_study.py")),
            "--study",
            str(study),
            "--output",
            str(OUTPUT),
            "--device",
            "cuda",
            "--bootstrap-samples",
            "5000",
        ],
        check=True,
    )
    expected = {
        "per_output_metrics.csv",
        "summary_by_budget.csv",
        "paired_effects_from_32.csv",
        "persistent_failure_onsets.json",
        "evaluation_manifest.json",
    }
    missing = sorted(name for name in expected if not (OUTPUT / name).exists())
    if missing:
        raise RuntimeError(f"Evaluation outputs missing: {missing}")
    print(json.dumps({"status": "complete", "files": sorted(expected)}, indent=2))


if __name__ == "__main__":
    main()
