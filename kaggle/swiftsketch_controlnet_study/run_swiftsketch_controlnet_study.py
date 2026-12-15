"""Private Kaggle runner for the SwiftSketch-to-ControlNet failure study."""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import time
import zipfile
from pathlib import Path

import numpy as np
from PIL import Image


WORK = Path("/kaggle/working")
OUTPUT = WORK / "swiftsketch_controlnet_study"
STROKE_BUDGETS = (32, 27, 22, 17, 12, 8)
SWIFT_SEEDS = (20, 120, 220)
DIFFUSION_SEEDS = (42, 142, 242)
GENERIC_PROMPT = "a high quality photorealistic image"
NEGATIVE_PROMPT = "poorly drawn, ugly, tiling, out of frame, blurry, bad anatomy, text, watermark"


def run(command: list[str], *, cwd: Path | None = None, env: dict | None = None, retries: int = 1) -> None:
    for attempt in range(1, retries + 1):
        try:
            subprocess.run(command, cwd=cwd, env=env, check=True)
            return
        except subprocess.CalledProcessError:
            if attempt == retries:
                raise
            time.sleep(30 * attempt)


def find_one(pattern: str) -> Path:
    matches = sorted(Path("/kaggle/input").rglob(pattern))
    if not matches:
        raise FileNotFoundError(f"Required Kaggle input not found: {pattern}")
    return matches[0]


def find_swiftsketch_generate() -> Path:
    matches = sorted(Path("/kaggle/input").rglob("generate.py"))
    for path in matches:
        if (path.parent / "model").is_dir() and (path.parent / "utils").is_dir():
            return path
    archive = find_one("SwiftSketch.zip")
    extracted = WORK / "swiftsketch_upstream"
    if not extracted.exists():
        extracted.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(archive) as handle:
            handle.extractall(extracted)
    matches = sorted(extracted.rglob("generate.py"))
    for path in matches:
        if (path.parent / "model").is_dir() and (path.parent / "utils").is_dir():
            return path
    raise FileNotFoundError("SwiftSketch generate.py was not found after extracting the runtime archive")


def materialize_source(manifest_path: Path) -> Path:
    attached = manifest_path.parent
    if (attached / "photos").is_dir() and (attached / "human_sketches").is_dir():
        return attached
    target = WORK / "swiftsketch_controlnet_source"
    target.mkdir(parents=True, exist_ok=True)
    shutil.copy2(manifest_path, target / "study_manifest.json")
    for name in ("photos", "human_sketches"):
        archive = attached / f"{name}.zip"
        if not archive.exists():
            raise FileNotFoundError(f"Attached source is missing {name}/ and {name}.zip")
        directory = target / name
        directory.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(archive) as handle:
            handle.extractall(directory)
        if len(list(directory.glob("*.png"))) != 30:
            raise RuntimeError(f"Expected 30 images after extracting {archive}")
    return target


def find_checkpoint(filename: str) -> Path:
    matches = sorted(Path("/kaggle/input").rglob(filename))
    if matches:
        return matches[0]
    archive = find_one("checkpoints.zip")
    target = WORK / "swiftsketch_checkpoints"
    if not target.exists():
        target.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(archive) as handle:
            handle.extractall(target)
    matches = sorted(target.rglob(filename))
    if not matches:
        raise FileNotFoundError(f"{filename} was not found after extracting {archive}")
    return matches[0]


def install_dependencies() -> None:
    run([
        sys.executable, "-m", "pip", "install", "-q",
        "blobfile>=3.0", "cairosvg>=2.7", "wandb>=0.16", "timm==0.6.7",
        "ftfy>=6.0", "diffusers==0.37.1", "transformers>=4.48,<5",
        "accelerate>=1.2", "safetensors", "svgpathtools>=1.6",
    ], retries=3)


def preserve_source(source: Path) -> None:
    target = OUTPUT / "source"
    target.mkdir(parents=True, exist_ok=True)
    shutil.copy2(source / "study_manifest.json", target / "study_manifest.json")
    for directory_name in ("photos", "human_sketches"):
        source_directory = source / directory_name
        target_directory = target / directory_name
        target_directory.mkdir(parents=True, exist_ok=True)
        for image in source_directory.glob("*.png"):
            destination = target_directory / image.name
            if not destination.exists():
                shutil.copy2(image, destination)


def patch_swiftsketch(source_generate: Path) -> Path:
    source_root = source_generate.parent
    target = WORK / "SwiftSketch_runtime"
    if target.exists():
        shutil.rmtree(target)
    shutil.copytree(source_root, target)

    # Kaggle recursively expands compressed dataset files and renames this
    # tokenizer vocabulary from .txt.gz to .txt. Restore the filename and
    # compression format expected by SwiftSketch's bundled OpenAI CLIP code.
    vocabulary_gz = target / "CLIP_/clip/bpe_simple_vocab_16e6.txt.gz"
    vocabulary_txt = target / "CLIP_/clip/bpe_simple_vocab_16e6.txt"
    if not vocabulary_gz.exists() and vocabulary_txt.exists():
        with vocabulary_txt.open("rb") as source, gzip.open(vocabulary_gz, "wb") as destination:
            shutil.copyfileobj(source, destination)
    if not vocabulary_gz.exists():
        raise FileNotFoundError(f"Missing SwiftSketch CLIP vocabulary: {vocabulary_gz}")

    generate_path = target / "generate.py"
    text = generate_path.read_text(encoding="utf-8")
    text = text.replace(
        "    args = generate_args()\n    fixseed(args.seed)",
        "    args = generate_args()\n"
        "    if os.environ.get('SWIFTSKETCH_NUM_PATHS'):\n"
        "        args.num_paths = int(os.environ['SWIFTSKETCH_NUM_PATHS'])\n"
        "    fixseed(args.seed)",
    )
    text = text.replace(
        "    dist_util.setup_dist(args.device)\n",
        "    dist_util.setup_dist(args.device)\n    device = dist_util.dev()\n",
        1,
    )
    text = text.replace(".to(args.device)", ".to(device)")
    text = text.replace("get_mask(input_image, args.device, mask_model)", "get_mask(input_image, device, mask_model)")
    text = text.replace("if len(image_features)==0:", "if len(image_features_lst)==0:")
    generate_path.write_text(text, encoding="utf-8")

    # Generation only needs SVG serialization. Avoid compiling pydiffvg by
    # replacing its renderer with a deterministic cubic-Bezier serializer.
    sketch_utils = target / "utils/sketch_utils.py"
    text = sketch_utils.read_text(encoding="utf-8")
    text = text.replace("import pydiffvg", "pydiffvg = None  # generation-only runtime")
    text = text.replace("import cairosvg", "cairosvg = None  # rasterised by the study runner")
    mask_postprocess = (
        "    result = (result - torch.min(result)) / (torch.max(result) - torch.min(result))\n"
        "    return result\n"
    )
    if mask_postprocess not in text:
        raise RuntimeError("SwiftSketch mask postprocessing block was not found")
    text = text.replace(
        mask_postprocess,
        "    result = (result - torch.min(result)) / (torch.max(result) - torch.min(result))\n"
        "    result = F.interpolate(\n"
        "        result[None, None], size=orig_im.shape[:2], mode='bilinear', align_corners=False\n"
        "    )[0, 0]\n"
        "    return result.numpy()\n",
    )
    replacement = '''def rander_image_from_points(control_points_batch, canvas_width, canvas_height, return_svg_content=False):
    device = control_points_batch.device
    svg_content_list = []
    for sample in control_points_batch.detach().cpu().numpy():
        paths = []
        for points in sample:
            p = points.tolist()
            paths.append(
                f'<path d="M {p[0][0]:.4f},{p[0][1]:.4f} C '
                f'{p[1][0]:.4f},{p[1][1]:.4f} {p[2][0]:.4f},{p[2][1]:.4f} '
                f'{p[3][0]:.4f},{p[3][1]:.4f}" fill="none" stroke="black" '
                f'stroke-width="2.5" stroke-linecap="round" stroke-linejoin="round"/>'
            )
        svg_content_list.append(
            f'<svg xmlns="http://www.w3.org/2000/svg" width="{canvas_width}" '
            f'height="{canvas_height}" viewBox="0 0 {canvas_width} {canvas_height}">'
            f'<rect width="100%" height="100%" fill="white"/>{"".join(paths)}</svg>'
        )
    blank = torch.ones(
        (len(svg_content_list), canvas_height, canvas_width, 3),
        dtype=control_points_batch.dtype,
        device=device,
    )
    return blank, svg_content_list


def save_svg_from_points'''
    text, substitutions = re.subn(
        r"def rander_image_from_points\(.*?\n\n\ndef save_svg_from_points",
        replacement,
        text,
        flags=re.DOTALL,
    )
    if substitutions != 1:
        raise RuntimeError(f"Could not patch SwiftSketch renderer: {substitutions} matches")
    sketch_utils.write_text(text, encoding="utf-8")
    return target


def rasterise_svg(svg_path: Path, png_path: Path) -> None:
    import cairosvg

    png_path.parent.mkdir(parents=True, exist_ok=True)
    temporary = png_path.with_suffix(".rgba.png")
    cairosvg.svg2png(url=str(svg_path), write_to=str(temporary), output_width=512, output_height=512)
    with Image.open(temporary) as image:
        rgba = image.convert("RGBA")
        white = Image.new("RGBA", rgba.size, "white")
        white.alpha_composite(rgba)
        white.convert("RGB").save(png_path)
    temporary.unlink(missing_ok=True)


def generate_swiftsketch(source: Path, runtime: Path, diffusion_ckpt: Path, refine_ckpt: Path) -> None:
    manifest = json.loads((source / "study_manifest.json").read_text(encoding="utf-8"))
    expected_stems = {item["stem"] for item in manifest["items"]}
    for swift_seed in SWIFT_SEEDS:
        for budget in STROKE_BUDGETS:
            directory = OUTPUT / "swiftsketch" / f"seed_{swift_seed:06d}" / f"strokes_{budget:02d}"
            png_directory = OUTPUT / "swiftsketch_png" / f"seed_{swift_seed:06d}" / f"strokes_{budget:02d}"
            existing = {path.stem for path in directory.glob("*.svg")}
            if existing != expected_stems:
                directory.mkdir(parents=True, exist_ok=True)
                env = os.environ.copy()
                env["SWIFTSKETCH_NUM_PATHS"] = str(budget)
                env["TOKENIZERS_PARALLELISM"] = "false"
                run([
                    sys.executable, "generate.py",
                    "--model_path", str(diffusion_ckpt),
                    "--refine_model_path", str(refine_ckpt),
                    "--input_data", str(source / "photos"),
                    "--output_dir", str(directory),
                    "--generate_batch_size", "10",
                    "--seed", str(swift_seed),
                    "--device", "0",
                    "--use_refine", "1",
                    "--save_svg", "1",
                    "--use_wandb", "0",
                    "--fix_scale", "1",
                ], cwd=runtime, env=env, retries=2)
            generated = {path.stem for path in directory.glob("*.svg")}
            if generated != expected_stems:
                raise RuntimeError(
                    f"SwiftSketch seed={swift_seed} budget={budget}: "
                    f"expected {len(expected_stems)}, found {len(generated)}"
                )
            for svg in sorted(directory.glob("*.svg")):
                png = png_directory / f"{svg.stem}.png"
                if not png.exists():
                    rasterise_svg(svg, png)
            print(f"SwiftSketch complete seed={swift_seed} budget={budget}", flush=True)


def canonical_condition(image: Image.Image) -> Image.Image:
    image = image.convert("RGB").resize((512, 512), Image.Resampling.LANCZOS)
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


def stable_seed(base_seed: int, stem: str) -> int:
    digest = hashlib.sha256(stem.encode("utf-8")).digest()
    return base_seed + int.from_bytes(digest[:4], "little") % 1_000_000


def is_complete(directory: Path) -> bool:
    try:
        metadata = json.loads((directory / "metadata.json").read_text(encoding="utf-8"))
        return metadata.get("status") == "ok" and (directory / "generated.png").exists()
    except (FileNotFoundError, json.JSONDecodeError):
        return False


def controlnet_worker(source: Path, condition_mode: str) -> None:
    import torch
    from diffusers import ControlNetModel, StableDiffusionControlNetPipeline, UniPCMultistepScheduler

    manifest = json.loads((source / "study_manifest.json").read_text(encoding="utf-8"))
    dtype = torch.float16
    controlnet = ControlNetModel.from_pretrained("lllyasviel/sd-controlnet-scribble", torch_dtype=dtype)
    pipe = StableDiffusionControlNetPipeline.from_pretrained(
        "stable-diffusion-v1-5/stable-diffusion-v1-5",
        controlnet=controlnet,
        torch_dtype=dtype,
        safety_checker=None,
    )
    pipe.scheduler = UniPCMultistepScheduler.from_config(pipe.scheduler.config)
    pipe = pipe.to("cuda")
    pipe.enable_vae_slicing()
    processed = 0

    for item in manifest["items"]:
        stem = item["stem"]
        prompt = GENERIC_PROMPT if condition_mode == "sketch_only" else item["prompt"]
        conditions = [("human", None, None, source / item["human_sketch"])]
        for swift_seed in SWIFT_SEEDS:
            for budget in STROKE_BUDGETS:
                conditions.append((
                    "swiftsketch", swift_seed, budget,
                    OUTPUT / "swiftsketch_png" / f"seed_{swift_seed:06d}" /
                    f"strokes_{budget:02d}" / f"{stem}.png",
                ))
        for source_kind, swift_seed, budget, sketch_path in conditions:
            with Image.open(sketch_path) as sketch_handle:
                sketch = sketch_handle.convert("RGB")
            condition = canonical_condition(sketch)
            for diffusion_seed in DIFFUSION_SEEDS:
                source_label = (
                    "human" if source_kind == "human"
                    else f"swift_seed_{swift_seed:06d}/strokes_{budget:02d}"
                )
                directory = (
                    OUTPUT / "controlnet" / condition_mode / stem /
                    source_label / f"diff_seed_{diffusion_seed:06d}"
                )
                if is_complete(directory):
                    continue
                directory.mkdir(parents=True, exist_ok=True)
                generation_seed = stable_seed(diffusion_seed, stem)
                generator = torch.Generator(device="cuda").manual_seed(generation_seed)
                started = time.time()
                generated = pipe(
                    prompt=prompt,
                    negative_prompt=NEGATIVE_PROMPT,
                    image=condition.convert("RGB"),
                    num_inference_steps=20,
                    guidance_scale=7.5,
                    controlnet_conditioning_scale=1.0,
                    generator=generator,
                    height=512,
                    width=512,
                ).images[0]
                generated.save(directory / "generated.png")
                metadata = {
                    "status": "ok",
                    "stem": stem,
                    "category": item["category"],
                    "caption": item["caption"],
                    "condition_mode": condition_mode,
                    "source_kind": source_kind,
                    "swift_seed": swift_seed,
                    "stroke_budget": budget,
                    "diffusion_seed": diffusion_seed,
                    "generation_seed": generation_seed,
                    "prompt": prompt,
                    "evaluation_prompt": item["prompt"],
                    "photo": str(source / item["photo"]),
                    "input_sketch": str(sketch_path),
                    "elapsed_seconds": time.time() - started,
                }
                (directory / "metadata.json").write_text(
                    json.dumps(metadata, indent=2) + "\n", encoding="utf-8"
                )
                processed += 1
                print(
                    f"{condition_mode} {processed} {stem} {source_label} "
                    f"diff={diffusion_seed} {metadata['elapsed_seconds']:.1f}s",
                    flush=True,
                )


def package_outputs() -> None:
    expected_swift = 30 * len(SWIFT_SEEDS) * len(STROKE_BUDGETS)
    expected_control = 2 * 30 * (1 + len(SWIFT_SEEDS) * len(STROKE_BUDGETS)) * len(DIFFUSION_SEEDS)
    actual_swift = len(list((OUTPUT / "swiftsketch").rglob("*.svg")))
    actual_control = len(list((OUTPUT / "controlnet").rglob("generated.png")))
    if actual_swift != expected_swift or actual_control != expected_control:
        raise RuntimeError(
            f"Incomplete output: SwiftSketch {actual_swift}/{expected_swift}, "
            f"ControlNet {actual_control}/{expected_control}"
        )
    summary = {
        "status": "complete",
        "swiftsketch_svgs": actual_swift,
        "controlnet_images": actual_control,
        "paired_noise_across_budgets": True,
        "output": str(OUTPUT),
    }
    (OUTPUT / "completion.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    run(["zip", "-qr", str(WORK / "swiftsketch_controlnet_study.zip"), str(OUTPUT)])
    print(json.dumps(summary, indent=2), flush=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--worker", choices=("sketch_only", "sketch_text"))
    args = parser.parse_args()
    source_manifest = find_one("study_manifest.json")
    source = materialize_source(source_manifest)
    if args.worker:
        controlnet_worker(source, args.worker)
        return

    install_dependencies()
    OUTPUT.mkdir(parents=True, exist_ok=True)
    import torch

    gpu_count = torch.cuda.device_count()
    if gpu_count < 1:
        raise RuntimeError("A Kaggle GPU is required")
    gpu_environment = {
        "torch_version": torch.__version__,
        "cuda_version": torch.version.cuda,
        "gpu_count": gpu_count,
        "gpu_names": [torch.cuda.get_device_name(index) for index in range(gpu_count)],
        "compute_capabilities": [
            list(torch.cuda.get_device_capability(index)) for index in range(gpu_count)
        ],
    }
    (WORK / "gpu_environment.json").write_text(
        json.dumps(gpu_environment, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(gpu_environment, indent=2), flush=True)
    if any("T4" not in name for name in gpu_environment["gpu_names"]):
        raise RuntimeError(
            "This experiment requires a Tesla T4 allocation; received "
            f"{gpu_environment['gpu_names']}. Resubmit with "
            "--accelerator NvidiaTeslaT4."
        )
    preserve_source(source)
    source_generate = find_swiftsketch_generate()
    diffusion_ckpt = find_checkpoint("model000450000.pt")
    refine_ckpt = find_checkpoint("model000430000.pt")
    runtime = patch_swiftsketch(source_generate)
    generate_swiftsketch(source, runtime, diffusion_ckpt, refine_ckpt)

    script = Path(__file__).resolve()
    modes = ("sketch_only", "sketch_text")
    if gpu_count >= 2:
        workers = []
        for gpu, mode in enumerate(modes):
            env = os.environ.copy()
            env["CUDA_VISIBLE_DEVICES"] = str(gpu)
            env["TOKENIZERS_PARALLELISM"] = "false"
            workers.append((mode, subprocess.Popen([sys.executable, str(script), "--worker", mode], env=env)))
        failures = [(mode, process.wait()) for mode, process in workers]
        failures = [item for item in failures if item[1] != 0]
        if failures:
            raise RuntimeError(f"ControlNet workers failed: {failures}")
    else:
        for mode in modes:
            controlnet_worker(source, mode)
    package_outputs()


if __name__ == "__main__":
    main()
