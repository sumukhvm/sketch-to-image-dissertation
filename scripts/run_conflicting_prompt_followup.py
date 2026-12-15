"""Run the corrected out-of-set conflicting-prompt cells only."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

from PIL import Image

from run_research_question_suite import (
    CONFLICTING_PROMPT,
    Pipelines,
    canonical_condition,
    completed,
    save_case,
    stable_seed,
)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--sketch-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", choices=("cuda", "mps", "cpu"), default="cuda")
    parser.add_argument("--methods", nargs="+", default=["controlnet_sd15", "t2i_adapter"])
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    config = json.loads(args.config.read_text())
    size = config["resolution"]
    originals = {sid: canonical_condition(Image.open(args.sketch_dir / f"{sid}.png"), size)
                 for sid in config["sample_ids"]}
    pipelines = Pipelines(config, args.device)
    for method in args.methods:
        pipelines.load(method)
        for sid, sketch in originals.items():
            directory = args.output / method / sid / "corrected_conflicting_prompt"
            if args.resume and completed(directory):
                continue
            seed = stable_seed(config["seed"], sid)
            image = pipelines.generate(method, sketch, CONFLICTING_PROMPT, 1.0, seed)
            metadata = {
                "suite": "prompt", "sample_id": sid, "sketch_name": sid,
                "target_sample_id": sid, "relation": "matched", "prompt_type": "conflicting",
                "prompt": CONFLICTING_PROMPT, "generation_prompt": CONFLICTING_PROMPT,
                "condition_mode": "sketch_text", "strength": 1.0, "perturbation": "none",
                "severity": 0.0, "method": method, "seed": seed,
                "steps": config["steps"], "guidance_scale": config["guidance_scale"],
                "counterfactual_design": "fixed_out_of_set_fruit_prompt",
            }
            save_case(directory, image, sketch, sketch, metadata)
            print(method, sid, flush=True)
    print(json.dumps({"status": "complete", "generated": len(list(args.output.rglob("generated.png")))}, indent=2))


if __name__ == "__main__":
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    main()
