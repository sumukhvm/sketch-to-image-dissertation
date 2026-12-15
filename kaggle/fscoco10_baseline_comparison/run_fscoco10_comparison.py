"""Kaggle entry point for the frozen FS-COCO-10 baseline comparison."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import time
import zipfile
from pathlib import Path


WORK = Path("/kaggle/working")
OUTPUT = WORK / "fscoco10_baseline_comparison"


def find_source() -> Path:
    matches = sorted(Path("/kaggle/input").rglob("fscoco10_baseline_worker.py"))
    if not matches:
        raise FileNotFoundError("The FS-COCO-10 comparison source dataset is not attached")
    return matches[0].parent


def materialize_source(source: Path) -> Path:
    if (source / "sketches").is_dir():
        return source
    archive = source / "sketches.zip"
    if not archive.exists():
        raise FileNotFoundError("Attached source contains neither sketches/ nor sketches.zip")
    local = WORK / "fscoco10_source"
    local.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(archive) as handle:
        handle.extractall(local)
    for name in ("prompt_map.json", "fscoco10_baseline_worker.py", "PACKAGE_AUDIT.json"):
        (local / name).write_bytes((source / name).read_bytes())
    if not (local / "sketches").is_dir():
        raise FileNotFoundError("Sketch archive did not produce a sketches/ directory")
    return local


def run(command: list[str], retries: int = 1, env: dict[str, str] | None = None) -> None:
    for attempt in range(1, retries + 1):
        try:
            subprocess.run(command, check=True, env=env)
            return
        except subprocess.CalledProcessError:
            if attempt == retries:
                raise
            time.sleep(20 * attempt)


def main() -> None:
    source = materialize_source(find_source())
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
    OUTPUT.mkdir(parents=True, exist_ok=True)
    gpu_count = int(subprocess.check_output(
        [sys.executable, "-c", "import torch; print(torch.cuda.device_count())"], text=True
    ).strip())
    if gpu_count < 1:
        raise RuntimeError("A Kaggle GPU accelerator is required")

    methods = ["controlnet_sd15", "t2i_adapter"]

    def launch(method: str, gpu_index: int) -> subprocess.Popen:
        env = os.environ.copy()
        env["CUDA_VISIBLE_DEVICES"] = str(gpu_index)
        env["TOKENIZERS_PARALLELISM"] = "false"
        command = [
            sys.executable,
            str(source / "fscoco10_baseline_worker.py"),
            "--source",
            str(source),
            "--output",
            str(OUTPUT),
            "--method",
            method,
            "--resume",
        ]
        return subprocess.Popen(command, env=env)

    failures = []
    if gpu_count >= 2:
        processes = [(method, launch(method, index)) for index, method in enumerate(methods)]
        for method, process in processes:
            code = process.wait()
            if code:
                failures.append({"method": method, "exit_code": code})
    else:
        for method in methods:
            code = launch(method, 0).wait()
            if code:
                failures.append({"method": method, "exit_code": code})
                break
    if failures:
        raise RuntimeError(f"Generation workers failed: {failures}")

    generated = len(list(OUTPUT.rglob("generated.png")))
    expected = 100 * 2 * 3 * 2
    if generated != expected:
        raise RuntimeError(f"Expected {expected} images, found {generated}")

    archive = WORK / "fscoco10_baseline_comparison.zip"
    run(["zip", "-qr", str(archive), str(OUTPUT)])
    summary = {
        "status": "complete",
        "gpu_count": gpu_count,
        "generated_images": generated,
        "expected_images": expected,
        "output": str(OUTPUT),
        "archive": str(archive),
    }
    (WORK / "fscoco10_baseline_comparison_complete.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
