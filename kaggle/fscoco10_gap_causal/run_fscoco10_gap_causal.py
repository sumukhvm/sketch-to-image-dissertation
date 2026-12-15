"""Kaggle runner for causal dependence and train-only calibration probes."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import time
import zipfile
from pathlib import Path


WORK = Path("/kaggle/working")
OUTPUT = WORK / "fscoco10_gap_causal"
SUITES = ("causal", "calibration")
# 900 causal + 180 train-only calibration cases per method, two methods.
EXPECTED = 2160


def find_dataset_root() -> Path:
    matches = sorted(Path("/kaggle/input").rglob("test/prompt_map.json"))
    if matches:
        return matches[0].parent.parent
    archives = sorted(Path("/kaggle/input").rglob("test.zip"))
    train_archives = sorted(Path("/kaggle/input").rglob("train.zip"))
    if archives and train_archives and archives[0].parent == train_archives[0].parent:
        return archives[0].parent
    raise FileNotFoundError("Could not find test/prompt_map.json or test.zip/train.zip in attached dataset")


def find_code_root() -> Path:
    matches = sorted(Path("/kaggle/input").rglob("fscoco10_gap_worker.py"))
    if not matches:
        raise FileNotFoundError("Could not find fscoco10_gap_worker.py in attached code dataset")
    return matches[0].parent


def materialize() -> Path:
    local = WORK / "fscoco10_gap_source"
    local.mkdir(parents=True, exist_ok=True)
    dataset = find_dataset_root()
    code = find_code_root()
    for split in ("test", "train"):
        (local / split).mkdir(parents=True, exist_ok=True)
        source_split = dataset / split
        archive = dataset / f"{split}.zip"
        if not (source_split / "prompt_map.json").exists() and archive.exists():
            with zipfile.ZipFile(archive) as handle:
                handle.extractall(local / split)
        else:
            shutil.copy2(source_split / "prompt_map.json", local / split / "prompt_map.json")
            shutil.copytree(source_split / "sketches", local / split / "sketches", dirs_exist_ok=True)
    for path in code.glob("*.py"):
        shutil.copy2(path, local / path.name)
    return local


def install() -> None:
    command = [sys.executable, "-m", "pip", "install", "-q", "diffusers==0.37.1",
               "transformers>=4.48,<5", "accelerate>=1.2", "safetensors"]
    for attempt in range(1, 4):
        try:
            subprocess.run(command, check=True)
            return
        except subprocess.CalledProcessError:
            if attempt == 3:
                raise
            time.sleep(20 * attempt)


def launch(source: Path, method: str, suite: str, gpu: int) -> subprocess.Popen:
    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = str(gpu)
    env["TOKENIZERS_PARALLELISM"] = "false"
    env["PYTHONPATH"] = str(source)
    return subprocess.Popen([
        sys.executable, str(source / "fscoco10_gap_worker.py"),
        "--source", str(source), "--output", str(OUTPUT),
        "--method", method, "--suite", suite, "--resume",
    ], env=env)


def main() -> None:
    source = materialize()
    install()
    OUTPUT.mkdir(parents=True, exist_ok=True)
    gpu_count = int(subprocess.check_output(
        [sys.executable, "-c", "import torch; print(torch.cuda.device_count())"], text=True
    ).strip())
    if gpu_count < 1:
        raise RuntimeError("A Kaggle GPU accelerator is required")
    methods = ["controlnet_sd15", "t2i_adapter"]
    failures = []
    for suite in SUITES:
        if gpu_count >= 2:
            processes = [(method, launch(source, method, suite, index)) for index, method in enumerate(methods)]
            for method, process in processes:
                if process.wait():
                    failures.append(f"{method}/{suite}")
        else:
            for method in methods:
                if launch(source, method, suite, 0).wait():
                    failures.append(f"{method}/{suite}")
                    break
    if failures:
        raise RuntimeError(f"Gap workers failed: {failures}")
    generated = len(list((OUTPUT / "runs").rglob("generated.png")))
    if generated != EXPECTED:
        raise RuntimeError(f"Expected {EXPECTED} generated images, found {generated}")
    archive = WORK / "fscoco10_gap_causal.zip"
    subprocess.run(["zip", "-qr", str(archive), str(OUTPUT)], check=True)
    summary = {"status": "complete", "gpu_count": gpu_count, "generated_images": generated,
               "expected_images": EXPECTED, "suites": SUITES, "archive": str(archive)}
    (WORK / "fscoco10_gap_causal_complete.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
