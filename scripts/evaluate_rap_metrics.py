"""
Evaluate baseline vs RAP sketch-conditioned generations.

The metrics are intentionally lightweight and reproducible, so they can be run
locally for dissertation experiments without needing Inception/CLIP/LPIPS
checkpoints. They are not a replacement for human judgement, but they provide
useful quantitative evidence for:

  - sketch faithfulness: edge/stroke alignment, Chamfer distance
  - reliability-aware faithfulness: alignment weighted by RAP reliability map
  - visual quality proxies: sharpness, contrast, entropy, colorfulness

Example:
  /private/tmp/sketchgen-venv/bin/python scripts/evaluate_rap_metrics.py \
    --runs-dir results/rap_model_runs_all \
    --generate-baseline \
    --steps 8
"""

import argparse
import csv
import json
import os
import sys
import time
from pathlib import Path

import cv2
import numpy as np
from PIL import Image
from scipy import ndimage

from sketch_geometry import stroke_mask

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

NEGATIVE_PROMPT = (
    "low quality, blurry, distorted, bad anatomy, watermark, text, cartoon, "
    "illustration, extra objects, duplicate objects"
)


def load_rgb(path, size=None):
    image = Image.open(path).convert("RGB")
    if size is not None:
        image = image.resize((size, size), Image.LANCZOS)
    return image


def to_gray(image):
    return np.array(image.convert("L"))


def sketch_stroke_mask(sketch_image, polarity="auto"):
    return stroke_mask(sketch_image, polarity=polarity)


def image_edges(image):
    gray = to_gray(image)
    gray = cv2.GaussianBlur(gray, (3, 3), 0)
    median = float(np.median(gray))
    low = int(max(20, 0.66 * median))
    high = int(min(255, 1.33 * median + 20))
    edges = cv2.Canny(gray, low, high) > 0
    return edges


def edge_alignment_metrics(sketch_image, generated_image, reliability_image=None, tolerance=5,
                           polarity="auto"):
    sketch_mask = sketch_stroke_mask(sketch_image, polarity=polarity)
    gen_edges = image_edges(generated_image)

    if sketch_mask.sum() == 0 or gen_edges.sum() == 0:
        return {
            "edge_precision": 0.0,
            "edge_recall": 0.0,
            "edge_f1": 0.0,
            "weighted_edge_f1": 0.0,
            "chamfer_px": float("inf"),
            "sketch_stroke_pixels": int(sketch_mask.sum()),
            "generated_edge_pixels": int(gen_edges.sum()),
        }

    sketch_dilated = ndimage.binary_dilation(sketch_mask, iterations=tolerance)
    gen_dilated = ndimage.binary_dilation(gen_edges, iterations=tolerance)

    precision = float((gen_edges & sketch_dilated).sum() / max(gen_edges.sum(), 1))
    recall = float((sketch_mask & gen_dilated).sum() / max(sketch_mask.sum(), 1))
    f1 = _f1(precision, recall)

    weighted_f1 = f1
    if reliability_image is not None:
        reliability = np.array(reliability_image.convert("L")).astype(np.float32) / 255.0
        if reliability.shape != sketch_mask.shape:
            reliability = np.array(
                reliability_image.convert("L").resize(sketch_mask.shape[::-1], Image.BILINEAR)
            ).astype(np.float32) / 255.0
        weights = reliability * sketch_mask.astype(np.float32)
        weighted_recall = float(((gen_dilated & sketch_mask) * weights).sum() / max(weights.sum(), 1e-8))
        weighted_f1 = _f1(precision, weighted_recall)

    dist_to_gen = ndimage.distance_transform_edt(~gen_edges)
    dist_to_sketch = ndimage.distance_transform_edt(~sketch_mask)
    chamfer = 0.5 * (
        float(dist_to_gen[sketch_mask].mean()) + float(dist_to_sketch[gen_edges].mean())
    )

    return {
        "edge_precision": precision,
        "edge_recall": recall,
        "edge_f1": f1,
        "weighted_edge_f1": weighted_f1,
        "chamfer_px": chamfer,
        "sketch_stroke_pixels": int(sketch_mask.sum()),
        "generated_edge_pixels": int(gen_edges.sum()),
    }


def image_quality_metrics(image):
    arr = np.array(image.convert("RGB")).astype(np.float32)
    gray = cv2.cvtColor(arr.astype(np.uint8), cv2.COLOR_RGB2GRAY)

    sharpness = float(cv2.Laplacian(gray, cv2.CV_64F).var())
    contrast = float(gray.std())

    hist, _ = np.histogram(gray, bins=256, range=(0, 255), density=True)
    hist = hist[hist > 0]
    entropy = float(-np.sum(hist * np.log2(hist)))

    rg = arr[..., 0] - arr[..., 1]
    yb = 0.5 * (arr[..., 0] + arr[..., 1]) - arr[..., 2]
    colorfulness = float(
        np.sqrt(rg.std() ** 2 + yb.std() ** 2)
        + 0.3 * np.sqrt(rg.mean() ** 2 + yb.mean() ** 2)
    )

    return {
        "sharpness_laplacian": sharpness,
        "contrast_std": contrast,
        "entropy": entropy,
        "colorfulness": colorfulness,
    }


def _f1(precision, recall):
    return float(2.0 * precision * recall / max(precision + recall, 1e-8))


def discover_runs(runs_dir):
    runs = []
    for item in sorted(Path(runs_dir).iterdir()):
        if not item.is_dir():
            continue
        metadata_path = item / "run_metadata.json"
        if metadata_path.exists():
            runs.append(item)
    return runs


def ensure_baseline(run_dir, metadata, args, pipeline):
    output_path = run_dir / "02_baseline_fixed_generated.png"
    if output_path.exists() and not args.force:
        return output_path

    sketch = load_rgb(run_dir / "00_input_converted.png", size=args.size)
    print(f"[{run_dir.name}] Generating baseline fixed ControlNet output...")
    t0 = time.time()
    image = pipeline.generate(
        sketch_image=sketch,
        prompt=metadata["prompt"],
        negative_prompt=metadata.get("negative_prompt", NEGATIVE_PROMPT),
        num_inference_steps=args.steps,
        guidance_scale=args.guidance,
        controlnet_conditioning_scale=1.0,
        control_guidance_start=0.0,
        control_guidance_end=1.0,
        seed=args.seed,
        height=args.size,
        width=args.size,
    )
    image.save(output_path)
    print(f"[{run_dir.name}] Baseline saved in {time.time() - t0:.1f}s: {output_path}")
    return output_path


def evaluate_run(run_dir, args, pipeline=None):
    metadata = json.loads((run_dir / "run_metadata.json").read_text(encoding="utf-8"))
    sketch = load_rgb(run_dir / "00_input_converted.png", size=args.size)
    reliability_path = run_dir / "rap_conditions" / f"02_{metadata['level']}_reliability.png"
    if not reliability_path.exists():
        reliability_candidates = sorted((run_dir / "rap_conditions").glob(f"*_{metadata['level']}_reliability.png"))
        reliability_path = reliability_candidates[0] if reliability_candidates else None
    reliability = load_rgb(reliability_path, size=args.size) if reliability_path else None

    rows = []
    image_specs = []

    rap_path = run_dir / f"02_{metadata['level']}_rap_generated.png"
    if rap_path.exists():
        image_specs.append(("rap", rap_path))

    baseline_path = run_dir / "02_baseline_fixed_generated.png"
    if args.generate_baseline:
        if pipeline is None:
            raise ValueError("Pipeline required for baseline generation.")
        baseline_path = ensure_baseline(run_dir, metadata, args, pipeline)
    if baseline_path.exists():
        image_specs.append(("baseline_fixed", baseline_path))

    for method, image_path in image_specs:
        generated = load_rgb(image_path, size=args.size)
        row = {
            "sketch": run_dir.name,
            "method": method,
            "image_path": str(image_path),
            "prompt": metadata["prompt"],
            "rap_level": metadata["level"],
        }
        row.update(edge_alignment_metrics(sketch, generated, reliability_image=reliability))
        row.update(image_quality_metrics(generated))
        if method == "rap":
            plan = metadata.get("rap_conditioning_plan", {})
            row.update({
                "control_scale": plan.get("control_scale"),
                "control_start_fraction": plan.get("control_start_fraction"),
                "control_end_fraction": plan.get("control_end_fraction"),
                "rap_abstraction_score": plan.get("abstraction_score"),
                "rap_reliability_score": plan.get("reliability_score"),
            })
        else:
            row.update({
                "control_scale": 1.0,
                "control_start_fraction": 0.0,
                "control_end_fraction": 1.0,
                "rap_abstraction_score": "",
                "rap_reliability_score": "",
            })
        rows.append(row)

    return rows


def aggregate(rows):
    grouped = {}
    numeric_keys = [
        "edge_precision",
        "edge_recall",
        "edge_f1",
        "weighted_edge_f1",
        "chamfer_px",
        "sharpness_laplacian",
        "contrast_std",
        "entropy",
        "colorfulness",
    ]
    for row in rows:
        grouped.setdefault(row["method"], []).append(row)

    summary = []
    for method, items in sorted(grouped.items()):
        out = {"method": method, "n": len(items)}
        for key in numeric_keys:
            values = [float(item[key]) for item in items if item[key] != "" and np.isfinite(float(item[key]))]
            out[f"{key}_mean"] = float(np.mean(values)) if values else ""
            out[f"{key}_std"] = float(np.std(values)) if values else ""
        summary.append(out)
    return summary


def write_csv(path, rows):
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    keys = list(rows[0].keys())
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=keys)
        writer.writeheader()
        writer.writerows(rows)


def write_report(path, rows, summary):
    lines = [
        "# RAP Evaluation Report",
        "",
        "Higher edge F1 / weighted edge F1 is better. Lower Chamfer distance is better.",
        "Sharpness, contrast, entropy, and colorfulness are no-reference image quality proxies.",
        "",
        "## Aggregate",
        "",
        "| Method | N | Edge F1 | Weighted F1 | Chamfer px | Sharpness | Contrast | Entropy | Colorfulness |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for item in summary:
        lines.append(
            "| {method} | {n} | {edge_f1_mean:.4f} | {weighted_edge_f1_mean:.4f} | "
            "{chamfer_px_mean:.2f} | {sharpness_laplacian_mean:.1f} | "
            "{contrast_std_mean:.2f} | {entropy_mean:.3f} | {colorfulness_mean:.2f} |".format(**item)
        )

    lines.extend(["", "## Per Sketch", ""])
    for row in rows:
        lines.append(
            "- {sketch} / {method}: edge_f1={edge_f1:.4f}, weighted_f1={weighted_edge_f1:.4f}, "
            "chamfer={chamfer_px:.2f}px, sharpness={sharpness_laplacian:.1f}".format(**row)
        )

    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def make_grid(runs_dir, output_path, rows):
    from visual_comparison import ComparisonGridRenderer

    renderer = ComparisonGridRenderer(panel_size=220, gap=12, label_height=34)
    images = []
    labels = []
    for run_dir in discover_runs(runs_dir):
        sketch = load_rgb(run_dir / "00_input_converted.png")
        images.append(sketch)
        labels.append(f"{run_dir.name}\ninput")

        baseline = run_dir / "02_baseline_fixed_generated.png"
        if baseline.exists():
            row = next((r for r in rows if r["sketch"] == run_dir.name and r["method"] == "baseline_fixed"), None)
            images.append(load_rgb(baseline))
            labels.append(f"baseline\nF1={row['edge_f1']:.2f}" if row else "baseline")

        rap_candidates = sorted(run_dir.glob("*_rap_generated.png"))
        if rap_candidates:
            row = next((r for r in rows if r["sketch"] == run_dir.name and r["method"] == "rap"), None)
            images.append(load_rgb(rap_candidates[0]))
            labels.append(f"RAP\nF1={row['edge_f1']:.2f}" if row else "RAP")

    if images:
        grid = renderer.render_grid(images, labels, title="Baseline vs RAP Evaluation", ncols=3)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        grid.save(output_path, quality=95)


def main():
    parser = argparse.ArgumentParser(description="Evaluate RAP and baseline generations.")
    parser.add_argument("--runs-dir", default="results/rap_model_runs_all")
    parser.add_argument("--output-dir", default="results/evaluation")
    parser.add_argument("--generate-baseline", action="store_true")
    parser.add_argument("--force", action="store_true", help="Regenerate baseline images even if present")
    parser.add_argument("--model", default="sd15_hed", choices=["sd15_hed", "sd15_canny", "sd15_scribble"])
    parser.add_argument("--steps", type=int, default=8)
    parser.add_argument("--guidance", type=float, default=7.5)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--size", type=int, default=512)
    args = parser.parse_args()

    runs_dir = Path(args.runs_dir)
    output_dir = Path(args.output_dir)
    run_dirs = discover_runs(runs_dir)
    if not run_dirs:
        raise FileNotFoundError(f"No run_metadata.json files found under {runs_dir}")

    pipeline = None
    if args.generate_baseline:
        from baseline_inference import BaselineZeroShotPipeline

        print("=" * 72)
        print("LOADING BASELINE MODEL FOR COMPARISON GENERATION")
        print("=" * 72)
        pipeline = BaselineZeroShotPipeline(model_key=args.model)
        if not pipeline.model_loaded:
            raise RuntimeError("Baseline model could not be loaded.")

    rows = []
    for run_dir in run_dirs:
        print(f"[eval] {run_dir.name}")
        rows.extend(evaluate_run(run_dir, args, pipeline=pipeline))

    summary = aggregate(rows)
    output_dir.mkdir(parents=True, exist_ok=True)
    write_csv(output_dir / "per_image_metrics.csv", rows)
    write_csv(output_dir / "aggregate_metrics.csv", summary)
    (output_dir / "per_image_metrics.json").write_text(json.dumps(rows, indent=2), encoding="utf-8")
    (output_dir / "aggregate_metrics.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    write_report(output_dir / "evaluation_report.md", rows, summary)
    make_grid(runs_dir, output_dir / "baseline_vs_rap_grid.png", rows)

    print("\nEvaluation complete.")
    print(f"Per-image CSV: {output_dir / 'per_image_metrics.csv'}")
    print(f"Aggregate CSV: {output_dir / 'aggregate_metrics.csv'}")
    print(f"Report: {output_dir / 'evaluation_report.md'}")
    print(f"Grid: {output_dir / 'baseline_vs_rap_grid.png'}")


if __name__ == "__main__":
    main()
