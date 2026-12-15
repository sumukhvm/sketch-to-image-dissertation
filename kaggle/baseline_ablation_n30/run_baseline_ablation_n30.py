"""Kaggle entry point for the frozen established-baseline ablation suite."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from pathlib import Path


WORK = Path("/kaggle/working")
OUTPUT = WORK / "baseline_ablation_n30"


def find_source() -> Path:
    candidates = list(Path("/kaggle/input").rglob("run_baseline_ablation_suite.py"))
    if not candidates:
        raise FileNotFoundError("Uploaded source dataset was not attached")
    return candidates[0].parent


def run(command: list[str], retries: int = 1) -> None:
    for attempt in range(1, retries + 1):
        try:
            subprocess.run(command, check=True)
            return
        except subprocess.CalledProcessError:
            if attempt == retries:
                raise
            time.sleep(15 * attempt)


def main() -> None:
    source = find_source()
    run(
        [
            sys.executable,
            "-m",
            "pip",
            "install",
            "-q",
            "diffusers==0.37.1",
            "transformers>=4.48,<5",
            "accelerate>=1.2",
            "safetensors",
        ],
        retries=3,
    )
    command = [
        sys.executable,
        str(source / "run_baseline_ablation_suite.py"),
        "--config",
        str(source / "baseline_ablation_n30.json"),
        "--sketch-dir",
        str(source / "sketches"),
        "--prompt-map",
        str(source / "prompt_map.json"),
        "--output",
        str(OUTPUT),
        "--device",
        "cuda",
        "--resume",
    ]
    run(command)
    subprocess.run(["zip", "-qr", str(WORK / "baseline_ablation_n30.zip"), str(OUTPUT)], check=True)
    summary = {
        "status": "complete",
        "output": str(OUTPUT),
        "archive": str(WORK / "baseline_ablation_n30.zip"),
        "generated_images": len(list(OUTPUT.rglob("generated.png"))),
    }
    (WORK / "baseline_ablation_n30_complete.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    main()
