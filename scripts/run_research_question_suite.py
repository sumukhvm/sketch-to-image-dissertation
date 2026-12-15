"""Run the dissertation research-question generation suite.

The suite evaluates frozen SD1.5 ControlNet Scribble and T2I-Adapter Sketch
under controlled sketch abstraction, conditioning strength, causal controls,
and prompt counterfactuals. It is resumable and writes one metadata record per
image so that every comparison remains paired by sample and random seed.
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

try:
    import cv2
except ModuleNotFoundError:
    import cv2_compat as cv2


GENERIC_PROMPT = "a high quality photorealistic image"
NEGATIVE_PROMPT = "poorly drawn, ugly, tiling, out of frame, blurry, bad anatomy, text, watermark"
CONFLICTING_PROMPT = "a close-up high quality photograph of a bowl of fruit on a table"


def stable_seed(base_seed: int, sample_id: str) -> int:
    digest = hashlib.sha256(sample_id.encode("utf-8")).digest()
    return int(base_seed + int.from_bytes(digest[:4], "little") % 1_000_000)


def canonical_condition(image: Image.Image, size: int) -> Image.Image:
    gray = ImageOps.autocontrast(image.convert("L")).resize((size, size), Image.Resampling.LANCZOS)
    array = np.asarray(gray, dtype=np.float32)
    border = np.concatenate([array[0], array[-1], array[:, 0], array[:, -1]])
    background = float(np.median(border))
    condition = np.abs(array - background)
    peak = float(np.percentile(condition, 99.5))
    if peak > 1e-6:
        condition = np.clip(condition * (255.0 / peak), 0, 255)
    return Image.fromarray(condition.astype(np.uint8), mode="L")


def regional_deletion(condition: Image.Image, severity: float, seed: int) -> Image.Image:
    """Delete coherent spatial regions of ink while preserving line appearance."""
    array = np.asarray(condition, dtype=np.uint8)
    rng = np.random.default_rng(seed)
    coarse = rng.normal(size=(12, 12)).astype(np.float32)
    field = cv2.resize(coarse, (array.shape[1], array.shape[0]), interpolation=cv2.INTER_CUBIC)
    field = cv2.GaussianBlur(field, (0, 0), sigmaX=10.0)
    ink = array > 12
    threshold = np.quantile(field[ink], severity) if np.any(ink) else np.inf
    output = array.copy()
    output[ink & (field <= threshold)] = 0
    return Image.fromarray(output, mode="L")


def contour_fragmentation(condition: Image.Image, severity: float, seed: int) -> Image.Image:
    """Introduce local contour gaps without globally moving the remaining ink."""
    array = np.asarray(condition, dtype=np.uint8).copy()
    points = np.argwhere(array > 24)
    if not len(points):
        return Image.fromarray(array, mode="L")
    rng = np.random.default_rng(seed)
    gap_count = max(1, int(round((8 + 34 * severity) * len(points) / 12000)))
    radius = int(round(3 + 7 * severity))
    selected = points[rng.integers(0, len(points), size=gap_count)]
    for y, x in selected:
        cv2.circle(array, (int(x), int(y)), radius, 0, thickness=-1)
    return Image.fromarray(array, mode="L")


def geometric_distortion(condition: Image.Image, severity: float, seed: int) -> Image.Image:
    """Apply a smooth non-rigid displacement while retaining approximately all ink."""
    array = np.asarray(condition, dtype=np.uint8)
    height, width = array.shape
    rng = np.random.default_rng(seed)
    dx = cv2.resize(rng.normal(size=(8, 8)).astype(np.float32), (width, height), interpolation=cv2.INTER_CUBIC)
    dy = cv2.resize(rng.normal(size=(8, 8)).astype(np.float32), (width, height), interpolation=cv2.INTER_CUBIC)
    dx = cv2.GaussianBlur(dx, (0, 0), sigmaX=18)
    dy = cv2.GaussianBlur(dy, (0, 0), sigmaX=18)
    amplitude = 3.0 + 22.0 * severity
    dx = amplitude * dx / max(float(np.std(dx)), 1e-6)
    dy = amplitude * dy / max(float(np.std(dy)), 1e-6)
    grid_x, grid_y = np.meshgrid(np.arange(width, dtype=np.float32), np.arange(height, dtype=np.float32))
    warped = cv2.remap(array, grid_x + dx, grid_y + dy, interpolation=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)
    return Image.fromarray(warped, mode="L")


PERTURBATIONS = {
    "regional_deletion": regional_deletion,
    "fragmentation": contour_fragmentation,
    "distortion": geometric_distortion,
}


def completed(directory: Path) -> bool:
    try:
        return (directory / "generated.png").exists() and json.loads(
            (directory / "metadata.json").read_text(encoding="utf-8")
        ).get("status") == "ok"
    except (FileNotFoundError, json.JSONDecodeError):
        return False


class Pipelines:
    def __init__(self, config: dict, device: str):
        self.config = config
        self.device = device
        self.dtype = torch.float16 if device == "cuda" else torch.float32
        self.pipe = None

    def load(self, method: str) -> None:
        self.pipe = None
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        from diffusers import UniPCMultistepScheduler
        if method == "controlnet_sd15":
            from diffusers import ControlNetModel, StableDiffusionControlNetPipeline
            control = ControlNetModel.from_pretrained(self.config["controlnet_model"], torch_dtype=self.dtype)
            self.pipe = StableDiffusionControlNetPipeline.from_pretrained(
                self.config["base_model"], controlnet=control, torch_dtype=self.dtype, safety_checker=None
            )
        elif method == "t2i_adapter":
            from diffusers import StableDiffusionAdapterPipeline, T2IAdapter
            adapter = T2IAdapter.from_pretrained(
                self.config["t2i_adapter_model"], torch_dtype=self.dtype, use_safetensors=False
            )
            self.pipe = StableDiffusionAdapterPipeline.from_pretrained(
                self.config["base_model"], adapter=adapter, torch_dtype=self.dtype, safety_checker=None
            )
        else:
            raise ValueError(f"Unknown method: {method}")
        self.pipe.scheduler = UniPCMultistepScheduler.from_config(self.pipe.scheduler.config)
        self.pipe = self.pipe.to(self.device)
        self.pipe.enable_vae_slicing()

    def generate(self, method: str, condition: Image.Image, prompt: str, strength: float, seed: int) -> Image.Image:
        generator_device = "cpu" if self.device == "mps" else self.device
        generator = torch.Generator(device=generator_device).manual_seed(seed)
        kwargs = dict(
            prompt=prompt,
            negative_prompt=NEGATIVE_PROMPT,
            num_inference_steps=int(self.config["steps"]),
            guidance_scale=float(self.config["guidance_scale"]),
            generator=generator,
            height=int(self.config["resolution"]),
            width=int(self.config["resolution"]),
        )
        if method == "controlnet_sd15":
            return self.pipe(
                image=condition.convert("RGB"), controlnet_conditioning_scale=float(strength), **kwargs
            ).images[0]
        return self.pipe(image=condition, adapter_conditioning_scale=float(strength), **kwargs).images[0]


def save_case(directory: Path, generated: Image.Image, target: Image.Image, condition: Image.Image, metadata: dict) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    generated.convert("RGB").save(directory / "generated.png")
    target.convert("RGB").save(directory / "target_sketch.png")
    target.convert("RGB").save(directory / "input_sketch.png")
    condition.convert("RGB").save(directory / "condition_image.png")
    metadata.update(status="ok", error="")
    (directory / "metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")


def make_cases(config: dict, prompts: dict[str, str]) -> list[dict]:
    sample_ids = config["sample_ids"]
    shuffled_ids = {sid: sample_ids[(i + 1) % len(sample_ids)] for i, sid in enumerate(sample_ids)}
    cases = []
    for sid in sample_ids:
        for prompt_type, prompt in (("generic", GENERIC_PROMPT), ("correct", prompts[sid])):
            for strength in config["strengths"]:
                cases.append(dict(suite="strength", sample_id=sid, relation="matched", prompt_type=prompt_type,
                                  prompt=prompt, strength=strength, perturbation="none", severity=0.0))
            for relation in ("shuffled", "absent"):
                cases.append(dict(suite="causal", sample_id=sid, relation=relation, prompt_type=prompt_type,
                                  prompt=prompt, strength=1.0, conditioning_id=shuffled_ids[sid] if relation == "shuffled" else None,
                                  perturbation="none", severity=0.0))
        cases.append(dict(suite="prompt", sample_id=sid, relation="matched", prompt_type="conflicting",
                          prompt=CONFLICTING_PROMPT, strength=1.0, perturbation="none", severity=0.0))
        for operation in config["abstraction_operations"]:
            for severity in config["abstraction_severities"]:
                cases.append(dict(suite="abstraction", sample_id=sid, relation="matched", prompt_type="generic",
                                  prompt=GENERIC_PROMPT, strength=1.0, perturbation=operation, severity=severity))
    return cases


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--sketch-dir", type=Path, required=True)
    parser.add_argument("--prompt-map", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", choices=("cuda", "mps", "cpu"), default="cuda")
    parser.add_argument("--methods", nargs="+", choices=("controlnet_sd15", "t2i_adapter"))
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--max-cases", type=int)
    args = parser.parse_args()

    config = json.loads(args.config.read_text(encoding="utf-8"))
    prompt_data = json.loads(args.prompt_map.read_text(encoding="utf-8"))
    prompts = prompt_data.get("prompts", prompt_data)
    methods = args.methods or config["methods"]
    size = int(config["resolution"])
    originals = {
        sid: canonical_condition(Image.open(args.sketch_dir / f"{sid}.png"), size)
        for sid in config["sample_ids"]
    }
    cases = make_cases(config, prompts)
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "frozen_config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
    (args.output / "case_manifest.json").write_text(json.dumps(cases, indent=2), encoding="utf-8")
    runtime = dict(torch=torch.__version__, device=args.device, methods=methods, cases_per_method=len(cases))
    (args.output / "runtime.json").write_text(json.dumps(runtime, indent=2), encoding="utf-8")

    pipelines = Pipelines(config, args.device)
    for method in methods:
        pipelines.load(method)
        processed = 0
        for case in cases:
            if args.max_cases is not None and processed >= args.max_cases:
                break
            sid = case["sample_id"]
            target = originals[sid]
            relation = case["relation"]
            if relation == "absent":
                condition = Image.new("L", (size, size), 0)
            elif relation == "shuffled":
                condition = originals[case["conditioning_id"]]
            elif case["perturbation"] != "none":
                perturb_seed = stable_seed(config["perturbation_seed"], f"{sid}:{case['perturbation']}")
                condition = PERTURBATIONS[case["perturbation"]](target, float(case["severity"]), perturb_seed)
            else:
                condition = target
            variant = (
                f"{case['suite']}__{case['prompt_type']}__{case['relation']}__"
                f"{case['perturbation']}__sev_{case['severity']:.2f}__scale_{case['strength']:.2f}"
            ).replace(".", "_")
            directory = args.output / method / sid / variant
            if args.resume and completed(directory):
                continue
            seed = stable_seed(config["seed"], sid)
            condition_mode = "sketch_only" if case["prompt_type"] == "generic" else "sketch_text"
            metadata = dict(
                case,
                method=method,
                seed=seed,
                steps=config["steps"],
                guidance_scale=config["guidance_scale"],
                target_sample_id=sid,
                sketch_name=sid,
                condition_mode=condition_mode,
                generation_prompt=case["prompt"],
            )
            started = time.time()
            try:
                generated = pipelines.generate(method, condition, case["prompt"], case["strength"], seed)
                metadata["elapsed_seconds"] = time.time() - started
                save_case(directory, generated, target, condition, metadata)
                print(f"{method} {sid} {variant}", flush=True)
            except Exception as exc:
                directory.mkdir(parents=True, exist_ok=True)
                metadata.update(status="error", error=f"{type(exc).__name__}: {exc}", elapsed_seconds=time.time() - started)
                (directory / "metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
                raise
            processed += 1

    total = len(list(args.output.rglob("generated.png")))
    (args.output / "complete.json").write_text(json.dumps({"status": "complete", "generated": total}, indent=2))
    print(json.dumps({"status": "complete", "generated": total}, indent=2))


if __name__ == "__main__":
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    main()
