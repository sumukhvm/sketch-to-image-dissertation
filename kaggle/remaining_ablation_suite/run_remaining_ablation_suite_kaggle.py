"""Kaggle entry point for the final automatic dissertation ablations."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import time
import zipfile
from pathlib import Path


WORK = Path("/kaggle/working/remaining_ablation_suite")


def run(command: list[str], environment=None, retries: int = 1) -> None:
    for attempt in range(1, retries + 1):
        try:
            subprocess.run(command, check=True, env=environment)
            return
        except subprocess.CalledProcessError:
            if attempt == retries:
                raise
            time.sleep(20 * attempt)


def ensure_torch() -> None:
    import torch
    if not torch.cuda.is_available():
        raise RuntimeError("No CUDA GPU attached")
    architecture = "sm_%d%d" % torch.cuda.get_device_capability(0)
    print(json.dumps({"torch": torch.__version__, "gpus": [torch.cuda.get_device_name(i)
                      for i in range(torch.cuda.device_count())], "architectures": torch.cuda.get_arch_list()}, indent=2))
    if architecture in torch.cuda.get_arch_list():
        return
    if os.environ.get("FINAL_ABLATION_TORCH_RESTARTED") == "1":
        raise RuntimeError("Compatibility Torch remains incompatible")
    run([sys.executable, "-m", "pip", "install", "--no-cache-dir", "--force-reinstall",
         "torch==2.8.0", "torchvision==0.23.0", "--index-url", "https://download.pytorch.org/whl/cu126"])
    environment = os.environ.copy()
    environment["FINAL_ABLATION_TORCH_RESTARTED"] = "1"
    os.execve(sys.executable, [sys.executable, *sys.argv], environment)


def source_root() -> Path:
    matches = list(Path("/kaggle/input").rglob("run_remaining_ablation_suite.py"))
    if not matches:
        raise FileNotFoundError("Final-ablation source dataset is not attached")
    return matches[0].parent


def extract(source: Path, name: str) -> Path:
    mounted = source / name
    if mounted.exists():
        manifests = list(mounted.rglob("prompt_map.json"))
        if len(manifests) == 1:
            return manifests[0].parent
        if manifests:
            raise RuntimeError(f"Ambiguous mounted dataset {name}: {manifests}")
    archive = source / f"{name}.zip"
    destination = Path("/kaggle/temp") / name
    if not destination.exists():
        destination.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(archive) as handle:
            handle.extractall(destination)
    manifests = list(destination.rglob("prompt_map.json"))
    if len(manifests) != 1:
        raise RuntimeError(f"Expected one manifest after extracting {archive}, found {manifests}")
    return manifests[0].parent


def worker(source: Path, methods: list[str], gpu: int) -> None:
    fs = extract(source, "fscoco_heldout")
    chair = extract(source, "ChairV2_n30_seed2026")
    environment = os.environ.copy()
    environment["CUDA_VISIBLE_DEVICES"] = str(gpu)
    command = [sys.executable, str(source / "run_remaining_ablation_suite.py"),
               "--config", str(source / "remaining_ablation_suite.json"),
               "--fs-manifest", str(fs / "prompt_map.json"),
               "--chair-manifest", str(chair / "prompt_map.json"),
               "--chair-coordinate", str(source / "ChairV2_Coordinate"),
               "--output", str(WORK), "--device", "cuda", "--resume", "--methods", *methods]
    run(command, environment=environment)


def main() -> None:
    ensure_torch()
    run([sys.executable, "-m", "pip", "install", "-q", "diffusers==0.37.1",
         "transformers>=4.48,<5", "accelerate>=1.2", "safetensors", "controlnet-aux>=0.0.9"], retries=3)
    source = source_root()
    import torch
    assignments = [(["controlnet_sd15", "controlnet_canny"], 0),
                   (["t2i_adapter", "controlnet_hed"], 1 if torch.cuda.device_count() >= 2 else 0)]
    if torch.cuda.device_count() >= 2:
        processes = []
        for methods, gpu in assignments:
            command = [sys.executable, __file__, "--worker", str(gpu), *methods]
            processes.append((methods, subprocess.Popen(command)))
        failures = [(methods, process.wait()) for methods, process in processes]
        failures = [(methods, code) for methods, code in failures if code]
        if failures:
            raise RuntimeError(f"Workers failed: {failures}")
    else:
        for methods, gpu in assignments:
            worker(source, methods, gpu)
    subprocess.run(["zip", "-qr", "/kaggle/working/remaining_ablation_suite.zip", str(WORK)], check=True)
    summary = {"status": "complete", "generated": len(list(WORK.rglob("generated.png")))}
    Path("/kaggle/working/remaining_ablation_suite_complete.json").write_text(json.dumps(summary, indent=2))


if __name__ == "__main__":
    if "--worker" in sys.argv:
        index = sys.argv.index("--worker")
        worker(source_root(), sys.argv[index + 2:], int(sys.argv[index + 1]))
    else:
        main()
