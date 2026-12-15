"""Kaggle entry point for the focused FS-COCO-10 baseline ablations."""

from __future__ import annotations

import json
import shutil
import subprocess
import sys
import time
import zipfile
from pathlib import Path
import os


WORK = Path("/kaggle/working")
OUTPUT = WORK / "fscoco10_baseline_ablations"


def find(name: str) -> Path:
    matches = sorted(Path("/kaggle/input").rglob(name))
    if not matches:
        raise FileNotFoundError(f"Missing attached file {name}")
    return matches[0]


def materialize() -> Path:
    prompt_map = find("prompt_map.json")
    dataset_root = prompt_map.parent
    code_root = find("fscoco10_baseline_ablation_worker.py").parent
    local = WORK / "fscoco10_ablation_source"
    local.mkdir(parents=True, exist_ok=True)
    shutil.copy2(prompt_map, local / "prompt_map.json")
    if (dataset_root / "sketches").is_dir():
        shutil.copytree(dataset_root / "sketches", local / "sketches", dirs_exist_ok=True)
    else:
        with zipfile.ZipFile(dataset_root / "sketches.zip") as handle:
            handle.extractall(local)
    for path in code_root.glob("*.py"):
        shutil.copy2(path, local / path.name)
    return local


def install() -> None:
    command = [sys.executable, "-m", "pip", "install", "-q", "diffusers==0.37.1",
               "transformers>=4.48,<5", "accelerate>=1.2", "safetensors"]
    for attempt in range(1, 4):
        try:
            subprocess.run(command, check=True); return
        except subprocess.CalledProcessError:
            if attempt == 3: raise
            time.sleep(20 * attempt)


def launch(source: Path, method: str, gpu: int) -> subprocess.Popen:
    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = str(gpu)
    env["TOKENIZERS_PARALLELISM"] = "false"
    env["PYTHONPATH"] = str(source)
    return subprocess.Popen([
        sys.executable, str(source / "fscoco10_baseline_ablation_worker.py"),
        "--source", str(source), "--output", str(OUTPUT), "--method", method, "--resume",
    ], env=env)


def main() -> None:
    source = materialize(); install(); OUTPUT.mkdir(parents=True, exist_ok=True)
    gpu_count = int(subprocess.check_output(
        [sys.executable, "-c", "import torch; print(torch.cuda.device_count())"], text=True
    ).strip())
    if gpu_count < 1:
        raise RuntimeError("A Kaggle GPU accelerator is required")
    methods = ["controlnet_sd15", "t2i_adapter"]
    failures = []
    if gpu_count >= 2:
        processes = [(method, launch(source, method, index)) for index, method in enumerate(methods)]
        for method, process in processes:
            if process.wait(): failures.append(method)
    else:
        for method in methods:
            if launch(source, method, 0).wait(): failures.append(method); break
    if failures:
        raise RuntimeError(f"Baseline ablation workers failed: {failures}")
    generated = len(list(OUTPUT.rglob("generated.png")))
    if generated != 2100:
        raise RuntimeError(f"Expected 2100 generated images, found {generated}")
    archive = WORK / "fscoco10_baseline_ablations.zip"
    subprocess.run(["zip", "-qr", str(archive), str(OUTPUT)], check=True)
    summary = {"status": "complete", "gpu_count": gpu_count, "generated_images": generated,
               "expected_images": 2100, "archive": str(archive)}
    (WORK / "fscoco10_baseline_ablations_complete.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
