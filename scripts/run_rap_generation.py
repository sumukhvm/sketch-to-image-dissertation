"""
Run Stable Diffusion ControlNet with the RAP abstraction protocol.

This script generates RAP condition packs for a sketch, then uses the
reliability-weighted sketch and RAP conditioning schedule for image generation.

Examples:
  python scripts/run_rap_generation.py --sketch input_sketches/cat.png --prompt "a cute fluffy cat"
  python scripts/run_rap_generation.py --folder input_sketches --steps 20
  python scripts/run_rap_generation.py --sketch input_sketches/cat.png --dry-run
"""

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from reliability_abstraction_protocol import ReliabilityAwareAbstractionProtocol
from visual_comparison import ComparisonGridRenderer


DEFAULT_PROMPTS = {
    "cat": "a cute fluffy cat face with whiskers, photorealistic, detailed fur, studio lighting, high quality photography",
    "pencil": "a sharp yellow wooden pencil with graphite tip and eraser, photorealistic product photography on a white background",
    "glass": "a clear drinking glass with reflections and refractions, photorealistic studio product photography on a white background",
}

NEGATIVE_PROMPT = (
    "low quality, blurry, distorted, bad anatomy, watermark, text, cartoon, "
    "illustration, extra objects, duplicate objects"
)


def convert_colored_strokes_to_black(img):
    """Convert red/colored/dark sketch strokes to black-on-white ControlNet input."""
    if img.mode in ("RGBA", "LA") or (img.mode == "P" and "transparency" in img.info):
        rgba = img.convert("RGBA")
        bg = Image.new("RGB", img.size, "white")
        bg.paste(rgba, mask=rgba.split()[-1])
        img = bg
    else:
        img = img.convert("RGB")

    arr = np.array(img).astype(np.float32)
    r, g, b = arr[..., 0], arr[..., 1], arr[..., 2]
    non_white = (r + g + b) < (255 * 3 - 90)
    red_or_colored = ((r > g + 25) & (r > b + 25)) | (np.maximum.reduce([r, g, b]) - np.minimum.reduce([r, g, b]) > 35)
    dark = (r < 165) & (g < 165) & (b < 165)
    stroke = non_white & (red_or_colored | dark)

    out = np.full_like(arr, 255)
    out[stroke] = [0, 0, 0]
    return Image.fromarray(out.astype(np.uint8))


def load_sketch(path, size):
    sketch = Image.open(path)
    sketch = convert_colored_strokes_to_black(sketch)
    return sketch.resize((size, size), Image.LANCZOS)


def collect_sketches(sketch_path=None, folder=None):
    paths = []
    if sketch_path:
        paths.append(Path(sketch_path))
    if folder:
        folder_path = Path(folder)
        for pattern in ("*.png", "*.jpg", "*.jpeg", "*.webp"):
            paths.extend(sorted(folder_path.glob(pattern)))
    return sorted(set(paths))


def run_for_sketch(path, args, pipeline, protocol, output_root):
    sketch_name = path.stem
    prompt = args.prompt or DEFAULT_PROMPTS.get(sketch_name, f"a photorealistic image of {sketch_name}")
    sketch = load_sketch(path, args.size)

    out_dir = output_root / sketch_name
    out_dir.mkdir(parents=True, exist_ok=True)
    sketch.save(out_dir / "00_input_converted.png")

    print(f"\n[{sketch_name}] Prompt: {prompt}")
    print(f"[{sketch_name}] Building RAP condition packs...")
    rap_results = protocol.generate_levels(sketch, seed=args.seed)
    summary_path = protocol.save_results(rap_results, out_dir / "rap_conditions")
    print(f"[{sketch_name}] RAP summary: {summary_path}")

    selected = [item for item in rap_results if item["name"] == args.level]
    if not selected:
        valid = ", ".join(item["name"] for item in rap_results)
        raise ValueError(f"Unknown RAP level '{args.level}'. Choose one of: {valid}")
    condition_pack = selected[0]
    plan = condition_pack["conditioning_plan"]

    condition_image = (
        condition_pack["weighted_sketch"]
        if args.condition == "weighted"
        else condition_pack["sketch"]
    )
    condition_path = out_dir / f"01_{args.level}_{args.condition}_condition.png"
    condition_image.save(condition_path)

    run_metadata = {
        "sketch": str(path),
        "prompt": prompt,
        "level": args.level,
        "condition": args.condition,
        "model": args.model,
        "steps": args.steps,
        "seed": args.seed,
        "negative_prompt": NEGATIVE_PROMPT,
        "rap_metrics": condition_pack["metrics"],
        "rap_conditioning_plan": plan,
    }
    metadata_path = out_dir / "run_metadata.json"
    metadata_path.write_text(json.dumps(run_metadata, indent=2), encoding="utf-8")

    print(
        f"[{sketch_name}] RAP plan: scale={plan['control_scale']:.3f}, "
        f"start={plan['control_start_fraction']:.3f}, "
        f"end={plan['control_end_fraction']:.3f}, omega={plan['omega']:.3f}"
    )

    if args.dry_run:
        print(f"[{sketch_name}] Dry run only. Condition image saved: {condition_path}")
        return None

    print(f"[{sketch_name}] Generating with ControlNet...")
    t0 = time.time()
    generated = pipeline.generate(
        sketch_image=condition_image,
        prompt=prompt,
        negative_prompt=NEGATIVE_PROMPT,
        num_inference_steps=args.steps,
        guidance_scale=args.guidance,
        controlnet_conditioning_scale=plan["control_scale"],
        control_guidance_start=plan["control_start_fraction"],
        control_guidance_end=plan["control_end_fraction"],
        seed=args.seed,
        height=args.size,
        width=args.size,
    )
    elapsed = time.time() - t0

    output_path = out_dir / f"02_{args.level}_rap_generated.png"
    generated.save(output_path)

    renderer = ComparisonGridRenderer(panel_size=min(256, args.size), gap=12)
    grid = renderer.render_grid(
        [sketch, condition_pack["sketch"], condition_pack["reliability_map"].convert("RGB"), condition_image, generated],
        ["Input", f"RAP {args.level}", "Reliability", "Condition", "Generated"],
        title=f"RAP generation: {sketch_name}",
        ncols=5,
    )
    grid_path = out_dir / f"03_{args.level}_rap_grid.png"
    grid.save(grid_path, quality=95)

    print(f"[{sketch_name}] Done in {elapsed:.1f}s")
    print(f"[{sketch_name}] Generated: {output_path}")
    print(f"[{sketch_name}] Grid: {grid_path}")
    return output_path


def main():
    parser = argparse.ArgumentParser(description="Run image generation with RAP conditioning.")
    parser.add_argument("--sketch", type=str, help="Path to one sketch image")
    parser.add_argument("--folder", type=str, help="Folder of sketch images")
    parser.add_argument("--prompt", type=str, default=None, help="Prompt to use for all sketches")
    parser.add_argument("--output", type=str, default="results/rap_model_runs", help="Output directory")
    parser.add_argument("--model", type=str, default="sd15_hed", choices=["sd15_hed", "sd15_canny", "sd15_scribble"])
    parser.add_argument(
        "--level",
        type=str,
        default="semantic_shorthand",
        choices=["faithful", "reliable_partial", "semantic_shorthand", "ambiguous_intent", "minimal_cue"],
        help="RAP abstraction level to feed into the model",
    )
    parser.add_argument("--condition", choices=["weighted", "plain"], default="weighted")
    parser.add_argument("--steps", type=int, default=20)
    parser.add_argument("--guidance", type=float, default=7.5)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--size", type=int, default=512)
    parser.add_argument("--dry-run", action="store_true", help="Build RAP inputs but do not load/generate with models")
    args = parser.parse_args()

    if not args.sketch and not args.folder:
        parser.error("Provide --sketch or --folder")

    paths = collect_sketches(args.sketch, args.folder)
    if not paths:
        raise FileNotFoundError("No sketch files found.")

    output_root = Path(args.output)
    output_root.mkdir(parents=True, exist_ok=True)
    protocol = ReliabilityAwareAbstractionProtocol(resolution=args.size, default_seed=args.seed)

    pipeline = None
    if not args.dry_run:
        print("=" * 72)
        print("LOADING STABLE DIFFUSION CONTROLNET")
        print("=" * 72)
        from baseline_inference import BaselineZeroShotPipeline

        pipeline = BaselineZeroShotPipeline(model_key=args.model)
        if not pipeline.model_loaded:
            raise RuntimeError(
                "Model pipeline could not be loaded. Install dependencies and ensure first-time "
                "Hugging Face model downloads are available."
            )

    for path in paths:
        run_for_sketch(path, args, pipeline, protocol, output_root)

    print("\nRAP model run complete.")
    print(f"Outputs: {output_root.resolve()}")


if __name__ == "__main__":
    main()
