"""Kaggle entry point for corrected RQ3 and external RQ6 follow-ups."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import time
import zipfile
from pathlib import Path


WORK = Path("/kaggle/working/rq_followups")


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
    capability = torch.cuda.get_device_capability(0)
    architecture = f"sm_{capability[0]}{capability[1]}"
    print(json.dumps({"torch": torch.__version__, "gpu": torch.cuda.get_device_name(0),
                      "capability": capability, "architectures": torch.cuda.get_arch_list()}, indent=2))
    if architecture in torch.cuda.get_arch_list():
        return
    if os.environ.get("RQ_FOLLOWUP_TORCH_RESTARTED") == "1":
        raise RuntimeError("Compatibility Torch remains incompatible")
    run([sys.executable, "-m", "pip", "install", "--no-cache-dir", "--force-reinstall",
         "torch==2.8.0", "torchvision==0.23.0", "--index-url", "https://download.pytorch.org/whl/cu126"])
    environment = os.environ.copy()
    environment["RQ_FOLLOWUP_TORCH_RESTARTED"] = "1"
    os.execve(sys.executable, [sys.executable, *sys.argv], environment)


def source_root() -> Path:
    matches = list(Path("/kaggle/input").rglob("run_external_generalisation_suite.py"))
    if not matches:
        raise FileNotFoundError("Follow-up source dataset not attached")
    return matches[0].parent


def extract(source: Path, name: str) -> Path:
    directory = source / name
    if directory.exists():
        return directory
    archive = source / f"{name}.zip"
    if not archive.exists():
        raise FileNotFoundError(name)
    destination = Path("/kaggle/temp") / name
    destination.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(archive) as handle:
        handle.extractall(destination)
    return destination


def method_commands(source: Path, method: str) -> list[list[str]]:
    primary_sketches = extract(source, "fscoco_sketches")
    chair = extract(source, "ChairV2_n30_seed2026")
    shoe = extract(source, "ShoeV2_n30_seed2026")
    common = ["--device", "cuda", "--methods", method, "--resume"]
    conflict = [sys.executable, str(source / "run_conflicting_prompt_followup.py"),
                "--config", str(source / "research_question_suite.json"),
                "--sketch-dir", str(primary_sketches),
                "--output", str(WORK / "conflicting_prompt"), *common]
    external = [sys.executable, str(source / "run_external_generalisation_suite.py"),
                "--config", str(source / "research_question_suite.json"),
                "--dataset", str(chair), "--dataset", str(shoe),
                "--output", str(WORK / "external_generalisation"), *common]
    return [conflict, external]


def worker(source: Path, method: str, environment=None) -> None:
    for command in method_commands(source, method):
        run(command, environment=environment)


def main() -> None:
    ensure_torch()
    run([sys.executable, "-m", "pip", "install", "-q", "diffusers==0.37.1",
         "transformers>=4.48,<5", "accelerate>=1.2", "safetensors"], retries=3)
    source = source_root()
    import torch
    methods = ["controlnet_sd15", "t2i_adapter"]
    if torch.cuda.device_count() >= 2:
        processes = []
        for gpu, method in enumerate(methods):
            environment = os.environ.copy()
            environment["CUDA_VISIBLE_DEVICES"] = str(gpu)
            command = [sys.executable, __file__, "--worker", method]
            processes.append((method, subprocess.Popen(command, env=environment)))
        failures = [(method, process.wait()) for method, process in processes]
        failures = [(method, code) for method, code in failures if code]
        if failures:
            raise RuntimeError(f"Workers failed: {failures}")
    else:
        for method in methods:
            worker(source, method)
    subprocess.run(["zip", "-qr", "/kaggle/working/rq_followups.zip", str(WORK)], check=True)
    summary = {"status": "complete", "generated": len(list(WORK.rglob("generated.png")))}
    Path("/kaggle/working/rq_followups_complete.json").write_text(json.dumps(summary, indent=2))


if __name__ == "__main__":
    if "--worker" in sys.argv:
        method = sys.argv[sys.argv.index("--worker") + 1]
        worker(source_root(), method)
    else:
        main()
