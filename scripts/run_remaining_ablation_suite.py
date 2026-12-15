"""Run the final automatic ablations for the dissertation baseline study.

The suite is deliberately diagnostic rather than a model leaderboard. It tests
seed stability, raster structure, nuisance robustness, true vector-stroke
retention, prompt composition, and ControlNet checkpoint/preprocessor choice.
All comparisons are paired by sample and generation seed and are resumable.
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import os
import pickle
import sys
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw

try:
    import cv2
except ModuleNotFoundError:
    import cv2_compat as cv2

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
from run_research_question_suite import (
    CONFLICTING_PROMPT,
    GENERIC_PROMPT,
    NEGATIVE_PROMPT,
    canonical_condition,
    geometric_distortion,
    regional_deletion,
    stable_seed,
)


CORE_METHODS = ("controlnet_sd15", "t2i_adapter")
CHECKPOINT_METHODS = ("controlnet_canny", "controlnet_hed")


def completed(directory: Path) -> bool:
    try:
        return (directory / "generated.png").exists() and json.loads(
            (directory / "metadata.json").read_text(encoding="utf-8")
        ).get("status") == "ok"
    except (FileNotFoundError, json.JSONDecodeError):
        return False


def ink_image(array: np.ndarray) -> Image.Image:
    return Image.fromarray(np.clip(array, 0, 255).astype(np.uint8), mode="L")


def structure_component(condition: Image.Image, component: str) -> Image.Image:
    """Separate a raster sketch into an outer-contour proxy and residual detail."""
    source = np.asarray(condition, dtype=np.uint8)
    mask = (source > 12).astype(np.uint8) * 255
    closed = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((13, 13), np.uint8))
    contours, _ = cv2.findContours(closed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    outer = np.zeros_like(mask)
    cv2.drawContours(outer, contours, -1, 255, thickness=4)
    if component == "coarse_outer":
        return ink_image(outer)
    neighbourhood = cv2.dilate(outer, np.ones((9, 9), np.uint8), iterations=1)
    detail = np.where((mask > 0) & (neighbourhood == 0), source, 0)
    return ink_image(detail)


def nuisance_variant(condition: Image.Image, nuisance: str, seed: int) -> Image.Image:
    source = np.asarray(condition, dtype=np.uint8)
    kernel = np.ones((3, 3), np.uint8)
    if nuisance == "thin":
        return ink_image(cv2.erode(source, kernel, iterations=1))
    if nuisance == "thick":
        return ink_image(cv2.dilate(source, kernel, iterations=2))
    if nuisance == "shift":
        matrix = np.float32([[1, 0, 24], [0, 1, -18]])
        return ink_image(cv2.warpAffine(source, matrix, source.shape[::-1], borderValue=0))
    if nuisance == "rotate":
        centre = (source.shape[1] / 2.0, source.shape[0] / 2.0)
        matrix = cv2.getRotationMatrix2D(centre, 8.0, 1.0)
        return ink_image(cv2.warpAffine(source, matrix, source.shape[::-1], borderValue=0))
    if nuisance == "spurious":
        rng = np.random.default_rng(seed)
        output = source.copy()
        for _ in range(8):
            p1 = tuple(int(v) for v in rng.integers(12, source.shape[0] - 12, size=2))
            p2 = tuple(int(v) for v in rng.integers(12, source.shape[0] - 12, size=2))
            cv2.line(output, p1, p2, int(rng.integers(150, 256)), thickness=2)
        return ink_image(output)
    raise ValueError(nuisance)


def split_strokes(points: np.ndarray) -> list[np.ndarray]:
    points = np.asarray(points, dtype=np.float32)
    if not len(points):
        return []
    starts = [0]
    for index in range(1, len(points)):
        if points[index - 1, 2] == 1:
            starts.append(index)
    return [points[a:b] for a, b in zip(starts, starts[1:] + [len(points)]) if b > a]


def stroke_length(stroke: np.ndarray) -> float:
    if len(stroke) < 2:
        return 0.0
    return float(np.linalg.norm(np.diff(stroke[:, :2], axis=0), axis=1).sum())


def rasterize_strokes(strokes: list[np.ndarray], indices: list[int], resolution: int) -> Image.Image:
    canvas = Image.new("L", (resolution, resolution), 255)
    draw = ImageDraw.Draw(canvas)
    scale = (resolution - 1) / 256.0
    for index in indices:
        coordinates = np.clip(strokes[index][:, :2] * scale, 0, resolution - 1)
        if len(coordinates) == 1:
            x, y = coordinates[0]
            draw.ellipse((x - 2, y - 2, x + 2, y + 2), fill=0)
        else:
            draw.line([tuple(point) for point in coordinates], fill=0, width=4, joint="curve")
    return canonical_condition(canvas, resolution)


def select_strokes(strokes: list[np.ndarray], retention: float, policy: str, seed: int) -> list[int]:
    count = max(1, min(len(strokes), int(math.ceil(len(strokes) * retention))))
    if policy == "chronological":
        return list(range(count))
    if policy == "longest":
        return sorted(range(len(strokes)), key=lambda i: stroke_length(strokes[i]), reverse=True)[:count]
    if policy == "random":
        rng = np.random.default_rng(seed)
        return sorted(int(i) for i in rng.choice(len(strokes), size=count, replace=False))
    raise ValueError(policy)


def counterfactual_caption(caption: str) -> tuple[str, str] | None:
    swaps = (
        (" two ", " one ", "count"), ("Two ", "One ", "count"),
        (" group of ", " single ", "count"), ("A group of ", "A single ", "count"),
        (" near ", " far from ", "relation"), (" beside ", " far from ", "relation"),
        (" behind ", " in front of ", "relation"), (" in front of ", " behind ", "relation"),
        (" under ", " above ", "relation"), (" above ", " below ", "relation"),
        (" on the ", " beside the ", "relation"), (" by the side of ", " far from ", "relation"),
    )
    padded = f" {caption.strip()} "
    for old, new, kind in swaps:
        if old in padded:
            return padded.replace(old, new, 1).strip(), kind
    return None


def build_cases(config: dict, fs_manifest: dict, chair_manifest: dict) -> list[dict]:
    sample_ids = config["sample_ids"]
    prompts = fs_manifest["prompts"]
    cases: list[dict] = []
    for sid in sample_ids:
        for seed_base in config["additional_seed_bases"]:
            cases.extend([
                dict(family="seed", sample_id=sid, prompt_type="generic", prompt=GENERIC_PROMPT,
                     variant="original", seed_base=seed_base),
                dict(family="seed", sample_id=sid, prompt_type="generic", prompt=GENERIC_PROMPT,
                     variant="regional_deletion_0.75", seed_base=seed_base),
                dict(family="seed", sample_id=sid, prompt_type="generic", prompt=GENERIC_PROMPT,
                     variant="distortion_0.75", seed_base=seed_base),
                dict(family="seed", sample_id=sid, prompt_type="correct", prompt=prompts[sid],
                     variant="original", seed_base=seed_base),
                dict(family="seed", sample_id=sid, prompt_type="conflicting", prompt=CONFLICTING_PROMPT,
                     variant="original", seed_base=seed_base),
            ])
        for component in ("coarse_outer", "internal_detail"):
            cases.append(dict(family="structure", sample_id=sid, prompt_type="generic", prompt=GENERIC_PROMPT,
                              variant=component, seed_base=config["base_seed"], structure_component=component))
        for nuisance in ("thin", "thick", "shift", "rotate", "spurious"):
            cases.append(dict(family="nuisance", sample_id=sid, prompt_type="generic", prompt=GENERIC_PROMPT,
                              variant=nuisance, seed_base=config["base_seed"], nuisance=nuisance))

    counterfactuals = []
    for item in fs_manifest["items"]:
        sid = item["stem"]
        if sid not in sample_ids:
            continue
        changed = counterfactual_caption(item["caption"])
        if changed:
            prompt, kind = changed
            counterfactuals.append((sid, prompt, kind, item["caption"]))
    for sid, prompt, kind, original in counterfactuals[:20]:
        cases.append(dict(family="composition", sample_id=sid, prompt_type="counterfactual", prompt=prompt,
                          variant=kind, seed_base=config["base_seed"], source_caption=original))

    for item in chair_manifest["items"]:
        sid = item["stem"]
        for policy in config["stroke_policies"]:
            for retention in config["stroke_retentions"]:
                cases.append(dict(family="stroke", sample_id=sid, prompt_type="generic", prompt=GENERIC_PROMPT,
                                  variant=f"{policy}_{retention:.2f}", seed_base=config["base_seed"],
                                  policy=policy, retention=retention, source_key=item["source_key"],
                                  dataset=chair_manifest["dataset"]))
    return cases


class Pipelines:
    def __init__(self, config: dict, device: str):
        self.config = config
        self.device = device
        self.dtype = torch.float16 if device == "cuda" else torch.float32
        self.pipe = None
        self.processor = None

    def load(self, method: str) -> None:
        self.pipe = None
        self.processor = None
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        from diffusers import UniPCMultistepScheduler
        if method.startswith("controlnet_"):
            from diffusers import ControlNetModel, StableDiffusionControlNetPipeline
            control = ControlNetModel.from_pretrained(self.config["controlnet_models"][method], torch_dtype=self.dtype)
            self.pipe = StableDiffusionControlNetPipeline.from_pretrained(
                self.config["base_model"], controlnet=control, torch_dtype=self.dtype, safety_checker=None
            )
            if method == "controlnet_hed":
                from controlnet_aux import HEDdetector
                self.processor = HEDdetector.from_pretrained("lllyasviel/Annotators")
        elif method == "t2i_adapter":
            from diffusers import StableDiffusionAdapterPipeline, T2IAdapter
            adapter = T2IAdapter.from_pretrained(
                self.config["t2i_adapter_model"], torch_dtype=self.dtype, use_safetensors=False
            )
            self.pipe = StableDiffusionAdapterPipeline.from_pretrained(
                self.config["base_model"], adapter=adapter, torch_dtype=self.dtype, safety_checker=None
            )
        else:
            raise ValueError(method)
        self.pipe.scheduler = UniPCMultistepScheduler.from_config(self.pipe.scheduler.config)
        self.pipe = self.pipe.to(self.device)
        self.pipe.enable_vae_slicing()

    def preprocess(self, method: str, condition: Image.Image) -> Image.Image:
        if method == "controlnet_canny":
            edges = cv2.Canny(np.asarray(condition, dtype=np.uint8), 50, 150)
            return ink_image(edges)
        if method == "controlnet_hed":
            return self.processor(condition.convert("RGB"), scribble=False).convert("L")
        return condition

    def generate(self, method: str, condition: Image.Image, prompt: str, seed: int) -> tuple[Image.Image, Image.Image]:
        processed = self.preprocess(method, condition)
        generator_device = "cpu" if self.device == "mps" else self.device
        generator = torch.Generator(device=generator_device).manual_seed(seed)
        kwargs = dict(prompt=prompt, negative_prompt=NEGATIVE_PROMPT,
                      num_inference_steps=int(self.config["steps"]),
                      guidance_scale=float(self.config["guidance_scale"]), generator=generator,
                      height=int(self.config["resolution"]), width=int(self.config["resolution"]))
        if method.startswith("controlnet_"):
            image = self.pipe(image=processed.convert("RGB"), controlnet_conditioning_scale=1.0, **kwargs).images[0]
        else:
            image = self.pipe(image=processed, adapter_conditioning_scale=1.0, **kwargs).images[0]
        return image, processed


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--fs-manifest", type=Path, required=True)
    parser.add_argument("--chair-manifest", type=Path, required=True)
    parser.add_argument("--chair-coordinate", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", choices=("cuda", "mps", "cpu"), default="cuda")
    parser.add_argument("--methods", nargs="+", default=list(CORE_METHODS + CHECKPOINT_METHODS))
    parser.add_argument("--families", nargs="+")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--max-cases", type=int)
    args = parser.parse_args()

    config = json.loads(args.config.read_text(encoding="utf-8"))
    fs_manifest = json.loads(args.fs_manifest.read_text(encoding="utf-8"))
    chair_manifest = json.loads(args.chair_manifest.read_text(encoding="utf-8"))
    config["sample_ids"] = config.get("sample_ids") or [item["stem"] for item in fs_manifest["items"][:30]]
    fs_root, chair_root = args.fs_manifest.parent, args.chair_manifest.parent
    with args.chair_coordinate.open("rb") as handle:
        coordinates = pickle.load(handle, encoding="latin1")
    originals = {sid: canonical_condition(Image.open(fs_root / "sketches" / f"{sid}.png"), config["resolution"])
                 for sid in config["sample_ids"]}
    chair_originals = {item["stem"]: canonical_condition(
        Image.open(chair_root / "sketches" / f"{item['stem']}.png"), config["resolution"]
    ) for item in chair_manifest["items"]}
    cases = build_cases(config, fs_manifest, chair_manifest)
    if args.families:
        cases = [case for case in cases if case["family"] in set(args.families)]
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "frozen_config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
    (args.output / "case_manifest.json").write_text(json.dumps(cases, indent=2), encoding="utf-8")

    pipelines = Pipelines(config, args.device)
    for method in args.methods:
        method_cases = [case for case in cases if
                        (case["family"] == "checkpoint" or method in CORE_METHODS)]
        if method in CHECKPOINT_METHODS:
            method_cases = [dict(family="checkpoint", sample_id=sid, prompt_type=prompt_type,
                                 prompt=GENERIC_PROMPT if prompt_type == "generic" else fs_manifest["prompts"][sid],
                                 variant=method, seed_base=config["base_seed"])
                            for sid in config["sample_ids"] for prompt_type in ("generic", "correct")]
        if args.max_cases is not None:
            method_cases = method_cases[:args.max_cases]
        pipelines.load(method)
        for case in method_cases:
            sid = case["sample_id"]
            if case["family"] == "stroke":
                strokes = split_strokes(coordinates[case["source_key"]])
                indices = select_strokes(strokes, case["retention"], case["policy"],
                                         stable_seed(config["perturbation_seed"], sid))
                target = chair_originals[sid]
                condition = rasterize_strokes(strokes, indices, config["resolution"])
                dataset = case["dataset"]
            else:
                target = originals[sid]
                condition = target
                dataset = "FS-COCO"
                if case["family"] == "seed" and case["variant"] == "regional_deletion_0.75":
                    condition = regional_deletion(target, 0.75, stable_seed(config["perturbation_seed"], sid))
                elif case["family"] == "seed" and case["variant"] == "distortion_0.75":
                    condition = geometric_distortion(target, 0.75, stable_seed(config["perturbation_seed"], sid))
                elif case["family"] == "structure":
                    condition = structure_component(target, case["structure_component"])
                elif case["family"] == "nuisance":
                    condition = nuisance_variant(target, case["nuisance"], stable_seed(config["perturbation_seed"], sid))
            variant = f"{case['family']}__{case['prompt_type']}__{case['variant']}__seed_{case['seed_base']}"
            directory = args.output / method / sid / variant
            if args.resume and completed(directory):
                continue
            seed = stable_seed(case["seed_base"], sid)
            metadata = dict(case, method=method, seed=seed, sketch_name=sid, target_sample_id=sid,
                            dataset=dataset, condition_mode="sketch_only" if case["prompt_type"] == "generic" else "sketch_text",
                            generation_prompt=case["prompt"], steps=config["steps"], guidance_scale=config["guidance_scale"])
            started = time.time()
            try:
                generated, processed = pipelines.generate(method, condition, case["prompt"], seed)
                directory.mkdir(parents=True, exist_ok=True)
                generated.convert("RGB").save(directory / "generated.png")
                target.convert("RGB").save(directory / "input_sketch.png")
                processed.convert("RGB").save(directory / "condition_image.png")
                metadata.update(status="ok", error="", elapsed_seconds=time.time() - started)
                (directory / "metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
                print(method, sid, variant, flush=True)
            except Exception as exc:
                directory.mkdir(parents=True, exist_ok=True)
                metadata.update(status="error", error=f"{type(exc).__name__}: {exc}", elapsed_seconds=time.time() - started)
                (directory / "metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
                raise
        pipelines.pipe = None
        pipelines.processor = None
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    summary = {"status": "complete", "generated": len(list(args.output.rglob("generated.png")))}
    (args.output / "complete.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    main()
