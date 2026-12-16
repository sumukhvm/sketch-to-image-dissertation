"""Compare the four pretrained baselines in the FS-COCO benchmark."""
import argparse
import gc
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from sketch_inputs import DEFAULT_PROMPTS, NEGATIVE_PROMPT, load_sketch

BENCHMARK_DATA = Path(__file__).resolve().parents[1] / "data" / "fscoco_heldout_n100_seed2026"
METHODS = ("controlnet_sd15", "t2i_adapter", "sd15_img2img", "instruct_pix2pix")
GENERIC_PROMPT = "a high quality photorealistic image"

def collect_sketches(sketch=None, folder=None):
    paths = []
    if sketch:
        paths.append(Path(sketch))
    elif folder:
        for pattern in ("*.png", "*.jpg", "*.jpeg", "*.webp"):
            paths.extend(sorted(Path(folder).glob(pattern)))
    return sorted(set(paths))


def load_prompt_map(path=None):
    if not path:
        return {}
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    if "prompts" in data:
        data = data["prompts"]
    elif "items" in data:
        return {
            str(item["stem"]): str(item.get("prompt") or item.get("caption") or item["stem"])
            for item in data["items"]
            if item.get("stem")
        }
    return {str(key): str(value) for key, value in data.items()}


def choose_prompt(sketch_name, condition_mode, prompt_map):
    if condition_mode == "sketch_only":
        return GENERIC_PROMPT
    return prompt_map.get(
        sketch_name,
        DEFAULT_PROMPTS.get(sketch_name, f"a photorealistic image of {sketch_name}"),
    )


class MethodRunner:
    def __init__(self, args):
        from utils_device import get_device, get_dtype

        self.args = args
        self.device = get_device()
        self.dtype = get_dtype(self.device)
        self._controlnet = None
        self._t2i_adapter = None
        self._sd_img2img = None
        self._instruct_pix2pix = None

    def run(self, method, sketch, prompt, out_dir, metadata):
        if method == "controlnet_sd15":
            return self._run_controlnet_sd15(sketch, prompt, out_dir, metadata)
        if method == "t2i_adapter":
            return self._run_t2i_adapter(sketch, prompt, out_dir, metadata)
        if method == "sd15_img2img":
            return self._run_sd15_img2img(sketch, prompt, out_dir, metadata)
        if method == "instruct_pix2pix":
            return self._run_instruct_pix2pix(sketch, prompt, out_dir, metadata)
        raise ValueError(f"Unknown method: {method}")

    def _run_controlnet_sd15(self, sketch, prompt, out_dir, metadata):
        from baseline_inference import BaselineZeroShotPipeline

        if self._controlnet is None or not self._controlnet.model_loaded:
            self._controlnet = BaselineZeroShotPipeline(model_key=self.args.controlnet_model)
            if not self._controlnet.model_loaded:
                raise RuntimeError("Could not load SD1.5 ControlNet.")

        model_condition = self._controlnet.prepare_condition(sketch)
        image = self._controlnet.generate(
            sketch_image=model_condition,
            prompt=prompt,
            negative_prompt=NEGATIVE_PROMPT,
            num_inference_steps=self.args.steps,
            guidance_scale=self.args.guidance,
            controlnet_conditioning_scale=1.0,
            control_guidance_start=0.0,
            control_guidance_end=1.0,
            seed=self.args.seed,
            height=self.args.size,
            width=self.args.size,
        )
        metadata["condition_preprocessing"] = "border_relative_white_lines_on_black"
        return image, model_condition, metadata

    def _run_t2i_adapter(self, sketch, prompt, out_dir, metadata):
        import torch
        from diffusers import StableDiffusionAdapterPipeline, T2IAdapter, UniPCMultistepScheduler

        if self._t2i_adapter is None:
            adapter = T2IAdapter.from_pretrained(
                self.args.t2i_adapter_model,
                torch_dtype=self.dtype,
                use_safetensors=False,
            )
            pipe = StableDiffusionAdapterPipeline.from_pretrained(
                self.args.t2i_base_model,
                adapter=adapter,
                torch_dtype=self.dtype,
                safety_checker=None,
            )
            pipe.scheduler = UniPCMultistepScheduler.from_config(pipe.scheduler.config)
            pipe = pipe.to(self.device)
            self._t2i_adapter = pipe
            try:
                self._t2i_adapter.vae.enable_slicing()
            except Exception:
                pass

        generator_device = "cpu" if str(self.device) == "mps" else self.device
        generator = torch.Generator(device=generator_device).manual_seed(self.args.seed)
        from baseline_inference import BaselineZeroShotPipeline

        adapter_image = BaselineZeroShotPipeline.prepare_condition(sketch).convert("L")
        output = self._t2i_adapter(
            prompt=prompt,
            negative_prompt=NEGATIVE_PROMPT,
            image=adapter_image,
            num_inference_steps=self.args.steps,
            guidance_scale=self.args.guidance,
            adapter_conditioning_scale=self.args.t2i_scale,
            generator=generator,
            height=self.args.size,
            width=self.args.size,
        )
        metadata["condition_preprocessing"] = "border_relative_white_lines_on_black"
        return output.images[0], adapter_image.convert("RGB"), metadata

    @staticmethod
    def _photo_edit_condition(sketch, size):
        """Return a conventional black-on-white sketch for image editors."""
        gray = ImageOps.autocontrast(sketch.convert("L")).resize((size, size))
        array = np.asarray(gray)
        border = np.concatenate([array[0], array[-1], array[:, 0], array[:, -1]])
        if float(np.median(border)) < 127.0:
            gray = ImageOps.invert(gray)
        return gray.convert("RGB")

    def _run_sd15_img2img(self, sketch, prompt, out_dir, metadata):
        """Generic SDEdit-style baseline with no dedicated sketch controller."""
        import torch
        from diffusers import StableDiffusionImg2ImgPipeline, UniPCMultistepScheduler

        if self._sd_img2img is None:
            pipe = StableDiffusionImg2ImgPipeline.from_pretrained(
                self.args.sd_img2img_model,
                torch_dtype=self.dtype,
                safety_checker=None,
            )
            pipe.scheduler = UniPCMultistepScheduler.from_config(pipe.scheduler.config)
            pipe = pipe.to(self.device)
            try:
                pipe.vae.enable_slicing()
            except Exception:
                pass
            self._sd_img2img = pipe

        condition = self._photo_edit_condition(sketch, self.args.size)
        generator_device = "cpu" if str(self.device) == "mps" else self.device
        generator = torch.Generator(device=generator_device).manual_seed(self.args.seed)
        output = self._sd_img2img(
            prompt=prompt,
            negative_prompt=NEGATIVE_PROMPT,
            image=condition,
            strength=self.args.sd_img2img_strength,
            num_inference_steps=self.args.steps,
            guidance_scale=self.args.guidance,
            generator=generator,
        )
        metadata.update(
            {
                "baseline_family": "generic_image_to_image_diffusion",
                "baseline_protocol": "SDEdit-style latent noising and denoising",
                "img2img_strength": self.args.sd_img2img_strength,
                "condition_preprocessing": "polarity_normalized_black_lines_on_white",
            }
        )
        return output.images[0], condition, metadata

    def _run_instruct_pix2pix(self, sketch, prompt, out_dir, metadata):
        """Instruction-tuned editor baseline using the sketch as its source image."""
        import torch
        from diffusers import (
            EulerAncestralDiscreteScheduler,
            StableDiffusionInstructPix2PixPipeline,
        )

        if self._instruct_pix2pix is None:
            pipe = StableDiffusionInstructPix2PixPipeline.from_pretrained(
                self.args.instruct_pix2pix_model,
                torch_dtype=self.dtype,
                safety_checker=None,
            )
            pipe.scheduler = EulerAncestralDiscreteScheduler.from_config(pipe.scheduler.config)
            pipe = pipe.to(self.device)
            try:
                pipe.vae.enable_slicing()
            except Exception:
                pass
            self._instruct_pix2pix = pipe

        condition = self._photo_edit_condition(sketch, self.args.size)
        if metadata.get("condition_mode") == "sketch_only":
            instruction = (
                "Turn this sketch into a high quality photorealistic image while preserving "
                "its silhouette, part layout, pose and spatial relationships"
            )
        else:
            instruction = (
                f"Turn this sketch into {prompt} while preserving its silhouette, part layout, "
                "pose and spatial relationships"
            )
        generator_device = "cpu" if str(self.device) == "mps" else self.device
        generator = torch.Generator(device=generator_device).manual_seed(self.args.seed)
        output = self._instruct_pix2pix(
            prompt=instruction,
            image=condition,
            num_inference_steps=self.args.steps,
            guidance_scale=self.args.guidance,
            image_guidance_scale=self.args.instruct_pix2pix_image_guidance,
            generator=generator,
        )
        metadata.update(
            {
                "prompt": instruction,
                "baseline_family": "instruction_tuned_image_editing",
                "image_guidance_scale": self.args.instruct_pix2pix_image_guidance,
                "condition_preprocessing": "polarity_normalized_black_lines_on_white",
            }
        )
        return output.images[0], condition, metadata

def write_run(out_dir, sketch, condition, image, metadata):
    out_dir.mkdir(parents=True, exist_ok=True)
    sketch.save(out_dir / "input_sketch.png")
    condition.save(out_dir / "condition_image.png")
    if image is not None:
        image.save(out_dir / "generated.png")
    else:
        Image.new("RGB", sketch.size, (200, 200, 200)).save(out_dir / "generated.png")
    (out_dir / "metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description="Run multi-method sketch generation comparison.")
    parser.add_argument("--sketch", type=str)
    parser.add_argument("--folder", type=str, default=None)
    parser.add_argument("--output", type=str, default="results/benchmark/runs")
    parser.add_argument("--prompt-map", type=str, default=None, help="JSON mapping sketch stems to text prompts")
    parser.add_argument("--methods", nargs="+", choices=METHODS, default=list(METHODS))
    parser.add_argument("--conditions", nargs="+", default=["sketch_only", "sketch_text"], choices=["sketch_only", "sketch_text"])
    parser.add_argument("--steps", type=int, default=20)
    parser.add_argument("--guidance", type=float, default=7.5)
    parser.add_argument("--seed", type=int, help="Run one seed directly in --output")
    parser.add_argument("--size", type=int, default=512)
    parser.add_argument("--controlnet-model", default="sd15_scribble", choices=["sd15_hed", "sd15_canny", "sd15_scribble"])
    parser.add_argument(
        "--t2i-base-model", default="stable-diffusion-v1-5/stable-diffusion-v1-5"
    )
    parser.add_argument("--t2i-adapter-model", default="TencentARC/t2iadapter_sketch_sd15v2")
    parser.add_argument("--t2i-scale", type=float, default=1.0)
    parser.add_argument("--sd-img2img-model", default="runwayml/stable-diffusion-v1-5")
    parser.add_argument("--sd-img2img-strength", type=float, default=0.68)
    parser.add_argument("--instruct-pix2pix-model", default="timbrooks/instruct-pix2pix")
    parser.add_argument("--instruct-pix2pix-image-guidance", type=float, default=1.5)
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Skip cells that already contain an ok metadata record and generated image.",
    )
    return parser.parse_args(argv)


def main():
    args = parse_args()
    benchmark = not args.sketch and not args.folder
    if benchmark:
        args.folder = BENCHMARK_DATA / "sketches"
        if not args.prompt_map:
            args.prompt_map = str(BENCHMARK_DATA / "prompt_map.json")
    paths = collect_sketches(args.sketch, args.folder)
    if not paths:
        raise FileNotFoundError(f"No sketches found in {args.folder}. See EXPERIMENTS.md.")
    prompt_map = load_prompt_map(args.prompt_map)
    if benchmark and (len(paths) != 100 or {p.stem for p in paths} != set(prompt_map)):
        raise ValueError("Expected the 100 held-out sketch files matching the prompt map.")
    if args.seed is None and benchmark:
        for seed in (42, 142, 242):
            args.seed = seed
            run_seed(args, paths, prompt_map, Path(args.output) / f"seed_{seed:06d}")
    else:
        if args.seed is None:
            args.seed = 42
        run_seed(args, paths, prompt_map, Path(args.output))


def run_seed(args, paths, prompt_map, output_root):
    import torch

    failures = 0
    # Keep one model family resident at a time to fit Apple unified memory.
    for method in args.methods:
        runner = MethodRunner(args)
        for path in paths:
            sketch_name = path.stem
            sketch = load_sketch(path, args.size)
            for condition_mode in args.conditions:
                prompt = choose_prompt(sketch_name, condition_mode, prompt_map)
                out_dir = output_root / sketch_name / condition_mode / method
                if args.resume and (out_dir / "generated.png").exists() and (out_dir / "metadata.json").exists():
                    try:
                        existing = json.loads((out_dir / "metadata.json").read_text(encoding="utf-8"))
                    except Exception:
                        existing = {}
                    if existing.get("status") == "ok":
                        print(f"\n[{sketch_name} / {condition_mode} / {method}] skipped existing")
                        continue
                metadata = {
                    "sketch_name": sketch_name,
                    "source_sketch": str(path),
                    "condition_mode": condition_mode,
                    "method": method,
                    "prompt": prompt,
                    "steps": args.steps,
                    "seed": args.seed,
                    "size": args.size,
                    "status": "ok",
                    "error": "",
                }
                print(f"\n[{sketch_name} / {condition_mode} / {method}]")
                try:
                    t0 = time.time()
                    image, condition, metadata = runner.run(method, sketch, prompt, out_dir, metadata)
                    metadata["elapsed_sec"] = time.time() - t0
                    write_run(out_dir, sketch, condition, image, metadata)
                    if metadata.get("status") == "ok":
                        print(f"  saved: {out_dir / 'generated.png'}")
                    else:
                        print(f"  unavailable: {metadata.get('error')}")
                except Exception as exc:
                    failures += 1
                    metadata["status"] = "failed"
                    metadata["error"] = f"{type(exc).__name__}: {exc}"
                    write_run(out_dir, sketch, sketch, None, metadata)
                    print(f"  failed: {metadata['error']}")
        del runner
        gc.collect()
        if torch.backends.mps.is_available():
            torch.mps.empty_cache()

    print("\nComparison generation complete.")
    print(f"Outputs: {output_root.resolve()}")

    manifest = {
        "methods": args.methods,
        "conditions": args.conditions,
        "steps": args.steps,
        "guidance": args.guidance,
        "seed": args.seed,
        "size": args.size,
        "prompt_map": args.prompt_map,
        "controlnet_model": args.controlnet_model,
        "t2i_base_model": args.t2i_base_model,
        "t2i_adapter_model": args.t2i_adapter_model,
        "t2i_scale": args.t2i_scale,
        "sd_img2img_model": args.sd_img2img_model,
        "sd_img2img_strength": args.sd_img2img_strength,
        "instruct_pix2pix_model": args.instruct_pix2pix_model,
        "instruct_pix2pix_image_guidance": args.instruct_pix2pix_image_guidance,
    }
    (output_root / "comparison_manifest.json").write_text(
        json.dumps(manifest, indent=2),
        encoding="utf-8",
    )
    if failures:
        raise RuntimeError(f"{failures} generations failed. Review the saved metadata.")


if __name__ == "__main__":
    main()
