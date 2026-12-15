"""Run the final ControlNet/T2I-Adapter strength and causal ablations.

This runner is intentionally independent of every proposed method. It supports
local MPS and Kaggle CUDA, writes one metadata record per generated image, and
resumes safely after interruption.
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import os
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageOps


GENERIC_PROMPT = "a high quality photorealistic image"
NEGATIVE_PROMPT = "poorly drawn, ugly, tiling, out of frame, blurry, bad anatomy, text, watermark"


def stable_sample_seed(base_seed: int, sample_id: str) -> int:
    digest = hashlib.sha256(sample_id.encode("utf-8")).digest()
    return int(base_seed + int.from_bytes(digest[:4], "little") % 1_000_000)


def canonical_condition(image: Image.Image, size: int) -> Image.Image:
    """Convert arbitrary sketch polarity to bright lines on a black canvas."""
    gray = ImageOps.autocontrast(image.convert("L")).resize((size, size), Image.Resampling.LANCZOS)
    array = np.asarray(gray, dtype=np.float32)
    border = np.concatenate([array[0], array[-1], array[:, 0], array[:, -1]])
    background = float(np.median(border))
    condition = np.abs(array - background)
    peak = float(np.percentile(condition, 99.5))
    if peak > 1e-6:
        condition = np.clip(condition * (255.0 / peak), 0, 255)
    return Image.fromarray(condition.astype(np.uint8), mode="L")


def choose_device(requested: str) -> tuple[str, torch.dtype]:
    if requested == "auto":
        requested = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
    dtype = torch.float16 if requested == "cuda" else torch.float32
    return requested, dtype


def load_prompt_map(path: Path) -> dict[str, str]:
    data = json.loads(path.read_text(encoding="utf-8"))
    return {str(key): str(value) for key, value in data.get("prompts", data).items()}


def completed(out_dir: Path) -> bool:
    image_path = out_dir / "generated.png"
    metadata_path = out_dir / "metadata.json"
    if not image_path.exists() or not metadata_path.exists():
        return False
    try:
        return json.loads(metadata_path.read_text(encoding="utf-8")).get("status") == "ok"
    except Exception:
        return False


def save_case(
    out_dir: Path,
    generated: Image.Image,
    target_condition: Image.Image,
    actual_condition: Image.Image,
    metadata: dict,
) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    generated.convert("RGB").save(out_dir / "generated.png")
    target_condition.convert("RGB").save(out_dir / "target_sketch.png")
    target_condition.convert("RGB").save(out_dir / "input_sketch.png")
    actual_condition.convert("RGB").save(out_dir / "condition_image.png")
    metadata["status"] = "ok"
    metadata["error"] = ""
    (out_dir / "metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")


class Pipelines:
    def __init__(self, config: dict, device: str, dtype: torch.dtype):
        self.config = config
        self.device = device
        self.dtype = dtype
        self.controlnet = None
        self.adapter = None

    def clear(self) -> None:
        self.controlnet = None
        self.adapter = None
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        if torch.backends.mps.is_available():
            torch.mps.empty_cache()

    def load_method(self, method: str) -> None:
        self.clear()
        if method == "controlnet_sd15":
            from diffusers import ControlNetModel, StableDiffusionControlNetPipeline, UniPCMultistepScheduler

            controlnet = ControlNetModel.from_pretrained(self.config["controlnet_model"], torch_dtype=self.dtype)
            pipe = StableDiffusionControlNetPipeline.from_pretrained(
                self.config["base_model"], controlnet=controlnet, torch_dtype=self.dtype, safety_checker=None
            )
            pipe.scheduler = UniPCMultistepScheduler.from_config(pipe.scheduler.config)
            self.controlnet = pipe.to(self.device)
            self.controlnet.enable_vae_slicing()
        elif method == "t2i_adapter":
            from diffusers import StableDiffusionAdapterPipeline, T2IAdapter, UniPCMultistepScheduler

            adapter = T2IAdapter.from_pretrained(
                self.config["t2i_adapter_model"], torch_dtype=self.dtype, use_safetensors=False
            )
            pipe = StableDiffusionAdapterPipeline.from_pretrained(
                self.config["base_model"], adapter=adapter, torch_dtype=self.dtype, safety_checker=None
            )
            pipe.scheduler = UniPCMultistepScheduler.from_config(pipe.scheduler.config)
            self.adapter = pipe.to(self.device)
            self.adapter.enable_vae_slicing()
        else:
            raise ValueError(method)

    def generate(self, method: str, condition: Image.Image, prompt: str, strength: float, seed: int) -> Image.Image:
        generator_device = "cpu" if self.device == "mps" else self.device
        generator = torch.Generator(device=generator_device).manual_seed(seed)
        common = dict(
            prompt=prompt,
            negative_prompt=NEGATIVE_PROMPT,
            num_inference_steps=int(self.config["steps"]),
            guidance_scale=float(self.config["guidance_scale"]),
            generator=generator,
            height=int(self.config["resolution"]),
            width=int(self.config["resolution"]),
        )
        if method == "controlnet_sd15":
            return self.controlnet(
                image=condition.convert("RGB"), controlnet_conditioning_scale=float(strength), **common
            ).images[0]
        return self.adapter(
            image=condition, adapter_conditioning_scale=float(strength), **common
        ).images[0]


def derangement(sample_ids: list[str]) -> dict[str, str]:
    return {sample_id: sample_ids[(index + 1) % len(sample_ids)] for index, sample_id in enumerate(sample_ids)}


def prompt_for(condition_mode: str, sample_id: str, prompts: dict[str, str]) -> str:
    return GENERIC_PROMPT if condition_mode == "sketch_only" else prompts[sample_id]


def run_strength_suite(args, config, sample_ids, prompts, conditions, pipelines, method):
    size = int(config["resolution"])
    for sample_id in sample_ids:
        sketch_path = args.sketch_dir / f"{sample_id}.png"
        target = canonical_condition(Image.open(sketch_path), size)
        for condition_mode in config["conditions"]:
            prompt = prompt_for(condition_mode, sample_id, prompts)
            for strength in config["strengths"]:
                variant = f"scale_{float(strength):.2f}".replace(".", "_")
                out_dir = args.output / "strength" / sample_id / condition_mode / method / variant
                if args.resume and completed(out_dir):
                    continue
                seed = stable_sample_seed(int(config["seed"]), sample_id)
                started = time.time()
                metadata = {
                    "suite": "strength",
                    "base_method": method,
                    "method": f"{method}_{variant}",
                    "sample_id": sample_id,
                    "sketch_name": sample_id,
                    "condition_mode": condition_mode,
                    "conditioning_relation": "matched",
                    "conditioning_sample_id": sample_id,
                    "strength": float(strength),
                    "prompt": prompt,
                    "seed": seed,
                    "steps": int(config["steps"]),
                    "guidance_scale": float(config["guidance_scale"]),
                    "condition_preprocessing": "border_relative_white_lines_on_black",
                }
                try:
                    generated = pipelines.generate(method, target, prompt, float(strength), seed)
                    metadata["elapsed_seconds"] = time.time() - started
                    save_case(out_dir, generated, target, target, metadata)
                    print(f"strength {method} {sample_id} {condition_mode} {strength:.2f}", flush=True)
                except Exception as exc:
                    out_dir.mkdir(parents=True, exist_ok=True)
                    metadata.update(status="error", error=f"{type(exc).__name__}: {exc}", elapsed_seconds=time.time() - started)
                    (out_dir / "metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
                    raise


def run_causal_suite(args, config, sample_ids, prompts, conditions, pipelines, method):
    size = int(config["resolution"])
    shuffled = derangement(sample_ids)
    cache = {sample_id: canonical_condition(Image.open(args.sketch_dir / f"{sample_id}.png"), size) for sample_id in sample_ids}
    absent = Image.new("L", (size, size), 0)
    for sample_id in sample_ids:
        target = cache[sample_id]
        for condition_mode in config["conditions"]:
            prompt = prompt_for(condition_mode, sample_id, prompts)
            for relation in config["causal_conditions"]:
                conditioning_id = sample_id if relation == "matched" else shuffled[sample_id] if relation == "shuffled" else None
                condition = target if relation == "matched" else cache[conditioning_id] if relation == "shuffled" else absent
                out_dir = args.output / "causal" / sample_id / condition_mode / method / relation
                if args.resume and completed(out_dir):
                    continue
                seed = stable_sample_seed(int(config["seed"]), sample_id)
                started = time.time()
                metadata = {
                    "suite": "causal",
                    "base_method": method,
                    "method": f"{method}_{relation}",
                    "sample_id": sample_id,
                    "sketch_name": sample_id,
                    "condition_mode": condition_mode,
                    "conditioning_relation": relation,
                    "conditioning_sample_id": conditioning_id,
                    "strength": 1.0,
                    "prompt": prompt,
                    "seed": seed,
                    "steps": int(config["steps"]),
                    "guidance_scale": float(config["guidance_scale"]),
                    "condition_preprocessing": "border_relative_white_lines_on_black",
                }
                try:
                    generated = pipelines.generate(method, condition, prompt, 1.0, seed)
                    metadata["elapsed_seconds"] = time.time() - started
                    save_case(out_dir, generated, target, condition, metadata)
                    condition.convert("RGB").save(out_dir / "actual_condition.png")
                    print(f"causal {method} {sample_id} {condition_mode} {relation}", flush=True)
                except Exception as exc:
                    out_dir.mkdir(parents=True, exist_ok=True)
                    metadata.update(status="error", error=f"{type(exc).__name__}: {exc}", elapsed_seconds=time.time() - started)
                    (out_dir / "metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
                    raise


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--sketch-dir", type=Path, required=True)
    parser.add_argument("--prompt-map", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--methods", nargs="+", choices=["controlnet_sd15", "t2i_adapter"])
    parser.add_argument("--suites", nargs="+", default=["strength", "causal"], choices=["strength", "causal"])
    parser.add_argument("--device", default="auto", choices=["auto", "cuda", "mps", "cpu"])
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()

    config = json.loads(args.config.read_text(encoding="utf-8"))
    sample_ids = list(config["sample_ids"])
    prompts = load_prompt_map(args.prompt_map)
    missing = [sample_id for sample_id in sample_ids if not (args.sketch_dir / f"{sample_id}.png").exists()]
    if missing:
        raise FileNotFoundError(f"Missing {len(missing)} sketches: {missing[:3]}")
    if not all(sample_id in prompts for sample_id in sample_ids):
        raise KeyError("Prompt map does not contain every selected sample")
    methods = args.methods or config["methods"]
    device, dtype = choose_device(args.device)
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "frozen_config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
    runtime = {
        "torch": torch.__version__,
        "device": device,
        "dtype": str(dtype),
        "cuda_device_count": torch.cuda.device_count(),
        "methods": methods,
        "suites": args.suites,
    }
    (args.output / "runtime.json").write_text(json.dumps(runtime, indent=2), encoding="utf-8")

    pipelines = Pipelines(config, device, dtype)
    for method in methods:
        pipelines.load_method(method)
        if "strength" in args.suites:
            run_strength_suite(args, config, sample_ids, prompts, None, pipelines, method)
        if "causal" in args.suites:
            run_causal_suite(args, config, sample_ids, prompts, None, pipelines, method)
    pipelines.clear()
    print(json.dumps({"status": "complete", "output": str(args.output)}, indent=2))


if __name__ == "__main__":
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    main()
