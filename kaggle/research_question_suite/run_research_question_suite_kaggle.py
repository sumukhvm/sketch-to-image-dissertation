"""Kaggle entry point for the frozen dissertation research-question suite."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import time
import zipfile
from pathlib import Path


WORK = Path("/kaggle/working")
OUTPUT = WORK / "research_question_suite"


def find_source() -> Path:
    matches = list(Path("/kaggle/input").rglob("run_research_question_suite.py"))
    if not matches:
        raise FileNotFoundError("Research-question source dataset was not attached")
    return matches[0].parent


def run(command: list[str], retries: int = 1) -> None:
    for attempt in range(1, retries + 1):
        try:
            subprocess.run(command, check=True)
            return
        except subprocess.CalledProcessError:
            if attempt == retries:
                raise
            time.sleep(20 * attempt)


def ensure_compatible_torch() -> None:
    """Install a Pascal-capable wheel when Kaggle assigns a P100."""
    import torch

    if not torch.cuda.is_available():
        raise RuntimeError("No CUDA GPU is attached to this Kaggle run")
    capability = torch.cuda.get_device_capability(0)
    architecture = f"sm_{capability[0]}{capability[1]}"
    supported = torch.cuda.get_arch_list()
    report = {
        "torch": torch.__version__,
        "gpu": torch.cuda.get_device_name(0),
        "capability": list(capability),
        "supported_architectures": supported,
        "architecture_supported": architecture in supported,
    }
    print(json.dumps(report, indent=2), flush=True)
    if report["architecture_supported"]:
        return
    if os.environ.get("RQ_TORCH_COMPAT_RESTARTED") == "1":
        raise RuntimeError("Compatibility PyTorch still does not support the assigned GPU")
    if capability > (6, 0):
        raise RuntimeError(f"No compatibility rule for compute capability {capability}")
    run([
        sys.executable, "-m", "pip", "install", "--no-cache-dir", "--force-reinstall",
        "torch==2.8.0", "torchvision==0.23.0", "--index-url", "https://download.pytorch.org/whl/cu126",
    ])
    environment = os.environ.copy()
    environment["RQ_TORCH_COMPAT_RESTARTED"] = "1"
    os.execve(sys.executable, [sys.executable, *sys.argv], environment)


def main() -> None:
    ensure_compatible_torch()
    source = find_source()
    sketch_dir = source / "sketches"
    if not sketch_dir.exists():
        archive = source / "sketches.zip"
        if not archive.exists():
            raise FileNotFoundError("Neither sketches/ nor sketches.zip is present in the source dataset")
        sketch_dir = Path("/kaggle/temp/research_question_sketches")
        sketch_dir.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(archive) as handle:
            handle.extractall(sketch_dir)
    run([
        sys.executable, "-m", "pip", "install", "-q",
        "diffusers==0.37.1", "transformers>=4.48,<5", "accelerate>=1.2", "safetensors",
    ], retries=3)
    base = [
        sys.executable, str(source / "run_research_question_suite.py"),
        "--config", str(source / "research_question_suite.json"),
        "--sketch-dir", str(sketch_dir),
        "--prompt-map", str(source / "prompt_map.json"),
        "--device", "cuda", "--resume",
    ]
    import torch
    methods = ["controlnet_sd15", "t2i_adapter"]
    if torch.cuda.device_count() >= 2:
        processes = []
        for gpu, method in enumerate(methods):
            environment = os.environ.copy()
            environment["CUDA_VISIBLE_DEVICES"] = str(gpu)
            command = base + ["--methods", method, "--output", str(OUTPUT / method)]
            processes.append((method, subprocess.Popen(command, env=environment)))
        outcomes = [(method, process.wait()) for method, process in processes]
        failures = [(method, code) for method, code in outcomes if code != 0]
        if failures:
            raise RuntimeError(f"GPU workers failed: {failures}")
    else:
        for method in methods:
            run(base + ["--methods", method, "--output", str(OUTPUT / method)])
    subprocess.run(["zip", "-qr", str(WORK / "research_question_suite.zip"), str(OUTPUT)], check=True)
    summary = {"status": "complete", "generated": len(list(OUTPUT.rglob("generated.png")))}
    (WORK / "research_question_suite_complete.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    main()
