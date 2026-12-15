"""Generate one frozen FS-COCO-10 baseline method on one CUDA device."""

from __future__ import annotations

import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image


GENERIC_PROMPT = "a high quality photorealistic image"
NEGATIVE_PROMPT = "poorly drawn, ugly, tiling, out of frame, blurry, bad anatomy, text, watermark"
SEEDS = (42, 142, 242)
STEPS = 20
GUIDANCE = 7.5
SIZE = 512


def stable_seed(base_seed: int, stem: str) -> int:
    digest = hashlib.sha256(stem.encode("utf-8")).digest()
    return base_seed + int.from_bytes(digest[:4], "little") % 1_000_000


def canonical_condition(image: Image.Image) -> Image.Image:
    image = image.convert("RGB").resize((SIZE, SIZE), Image.Resampling.LANCZOS)
    array = np.asarray(image, dtype=np.float32) / 255.0
    border = np.concatenate([array[0], array[-1], array[:, 0], array[:, -1]], axis=0)
    background = np.median(border, axis=0)
    distance = np.linalg.norm(array - background[None, None, :], axis=2)
    positive = distance[distance > 1e-5]
    if not positive.size:
        control = np.zeros(distance.shape, dtype=np.uint8)
    else:
        scale = max(float(np.quantile(positive, 0.98)), 1e-5)
        control = np.clip((np.clip(distance / scale, 0.0, 1.0) ** 0.82) * 255, 0, 255).astype(np.uint8)
    return Image.fromarray(control, mode="L")


def load_pipeline(method: str):
    from diffusers import (
        ControlNetModel,
        StableDiffusionAdapterPipeline,
        StableDiffusionControlNetPipeline,
        T2IAdapter,
        UniPCMultistepScheduler,
    )

    dtype = torch.float16
    base = "stable-diffusion-v1-5/stable-diffusion-v1-5"
    if method == "controlnet_sd15":
        controlnet = ControlNetModel.from_pretrained(
            "lllyasviel/sd-controlnet-scribble", torch_dtype=dtype
        )
        pipe = StableDiffusionControlNetPipeline.from_pretrained(
            base, controlnet=controlnet, torch_dtype=dtype, safety_checker=None
        )
    elif method == "t2i_adapter":
        adapter = T2IAdapter.from_pretrained(
            "TencentARC/t2iadapter_sketch_sd15v2", torch_dtype=dtype, use_safetensors=False
        )
        pipe = StableDiffusionAdapterPipeline.from_pretrained(
            base, adapter=adapter, torch_dtype=dtype, safety_checker=None
        )
    else:
        raise ValueError(method)
    pipe.scheduler = UniPCMultistepScheduler.from_config(pipe.scheduler.config)
    pipe = pipe.to("cuda")
    pipe.enable_vae_slicing()
    return pipe


def complete(directory: Path) -> bool:
    try:
        metadata = json.loads((directory / "metadata.json").read_text(encoding="utf-8"))
        return metadata.get("status") == "ok" and (directory / "generated.png").exists()
    except (FileNotFoundError, json.JSONDecodeError):
        return False


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--method", choices=("controlnet_sd15", "t2i_adapter"), required=True)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()

    manifest = json.loads((args.source / "prompt_map.json").read_text(encoding="utf-8"))
    items = manifest["items"]
    if len(items) != 100:
        raise RuntimeError(f"Frozen test manifest must contain 100 items, found {len(items)}")
    pipe = load_pipeline(args.method)
    processed = 0
    for base_seed in SEEDS:
        for item in items:
            stem = item["stem"]
            sketch = Image.open(args.source / "sketches" / f"{stem}.png").convert("RGB")
            condition = canonical_condition(sketch)
            for condition_mode in ("sketch_only", "sketch_text"):
                directory = (
                    args.output / "runs" / f"seed_{base_seed:06d}" /
                    stem / condition_mode / args.method
                )
                if args.resume and complete(directory):
                    continue
                directory.mkdir(parents=True, exist_ok=True)
                prompt = GENERIC_PROMPT if condition_mode == "sketch_only" else item["prompt"]
                seed = stable_seed(base_seed, stem)
                generator = torch.Generator(device="cuda").manual_seed(seed)
                kwargs = dict(
                    prompt=prompt,
                    negative_prompt=NEGATIVE_PROMPT,
                    image=condition.convert("RGB") if args.method == "controlnet_sd15" else condition,
                    num_inference_steps=STEPS,
                    guidance_scale=GUIDANCE,
                    generator=generator,
                    height=SIZE,
                    width=SIZE,
                )
                if args.method == "controlnet_sd15":
                    kwargs["controlnet_conditioning_scale"] = 1.0
                else:
                    kwargs["adapter_conditioning_scale"] = 1.0
                started = time.time()
                try:
                    generated = pipe(**kwargs).images[0]
                    generated.save(directory / "generated.png")
                    sketch.resize((SIZE, SIZE), Image.Resampling.LANCZOS).save(directory / "input_sketch.png")
                    condition.convert("RGB").save(directory / "condition_image.png")
                    metadata = {
                        "status": "ok",
                        "error": "",
                        "sketch_name": stem,
                        "category": item["category"],
                        "dataset_index": item["dataset_index"],
                        "condition_mode": condition_mode,
                        "method": args.method,
                        "prompt": prompt,
                        "evaluation_prompt": item["prompt"],
                        "seed": base_seed,
                        "generation_seed": seed,
                        "steps": STEPS,
                        "guidance_scale": GUIDANCE,
                        "conditioning_scale": 1.0,
                        "condition_preprocessing": "border_relative_white_lines_on_black",
                        "elapsed_seconds": time.time() - started,
                    }
                    (directory / "metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
                    processed += 1
                    print(
                        f"{args.method} {base_seed} {stem} {condition_mode} "
                        f"{processed}/600 {metadata['elapsed_seconds']:.1f}s",
                        flush=True,
                    )
                except Exception as exc:
                    (directory / "metadata.json").write_text(json.dumps({
                        "status": "error",
                        "error": f"{type(exc).__name__}: {exc}",
                        "sketch_name": stem,
                        "condition_mode": condition_mode,
                        "method": args.method,
                        "seed": base_seed,
                        "generation_seed": seed,
                    }, indent=2), encoding="utf-8")
                    raise


if __name__ == "__main__":
    main()
