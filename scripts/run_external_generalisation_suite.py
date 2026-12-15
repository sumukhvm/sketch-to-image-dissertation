"""Run frozen ControlNet and T2I-Adapter on external FG-SBIR subsets."""

from __future__ import annotations

import argparse
import gc
import json
import os
import sys
import time
from pathlib import Path

import torch
from PIL import Image


ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
from run_research_question_suite import GENERIC_PROMPT, NEGATIVE_PROMPT, Pipelines, canonical_condition, stable_seed


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", action="append", type=Path, required=True)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", choices=("cuda", "mps", "cpu"), default="cuda")
    parser.add_argument("--methods", nargs="+", default=["controlnet_sd15", "t2i_adapter"])
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()

    config = json.loads(args.config.read_text())
    args.output.mkdir(parents=True, exist_ok=True)
    pipeline = Pipelines(config, args.device)
    for method in args.methods:
        pipeline.load(method)
        for dataset_dir in args.dataset:
            manifest = json.loads((dataset_dir / "prompt_map.json").read_text())
            for item in manifest["items"]:
                sid = item["stem"]
                sketch = canonical_condition(Image.open(dataset_dir / "sketches" / f"{sid}.png"), config["resolution"])
                for mode, prompt in (("sketch_only", GENERIC_PROMPT), ("sketch_text", item["prompt"])):
                    directory = args.output / manifest["dataset"] / sid / mode / method
                    metadata_path = directory / "metadata.json"
                    if args.resume and (directory / "generated.png").exists() and metadata_path.exists():
                        continue
                    directory.mkdir(parents=True, exist_ok=True)
                    seed = stable_seed(config["seed"], sid)
                    started = time.time()
                    try:
                        image = pipeline.generate(method, sketch, prompt, 1.0, seed)
                        image.save(directory / "generated.png")
                        sketch.convert("RGB").save(directory / "input_sketch.png")
                        sketch.convert("RGB").save(directory / "condition_image.png")
                        metadata = {
                            "status": "ok", "error": "", "sketch_name": sid, "sample_id": sid,
                            "dataset": manifest["dataset"], "method": method, "condition_mode": mode,
                            "prompt": prompt, "generation_prompt": prompt, "seed": seed, "strength": 1.0,
                            "elapsed_seconds": time.time() - started,
                        }
                    except Exception as exc:
                        metadata = {"status": "error", "error": f"{type(exc).__name__}: {exc}", "sketch_name": sid,
                                    "dataset": manifest["dataset"], "method": method, "condition_mode": mode, "seed": seed}
                        metadata_path.write_text(json.dumps(metadata, indent=2))
                        raise
                    metadata_path.write_text(json.dumps(metadata, indent=2))
                    print(method, manifest["dataset"], sid, mode, flush=True)
        pipeline.pipe = None
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    print(json.dumps({"status": "complete", "generated": len(list(args.output.rglob("generated.png")))}, indent=2))


if __name__ == "__main__":
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    main()
