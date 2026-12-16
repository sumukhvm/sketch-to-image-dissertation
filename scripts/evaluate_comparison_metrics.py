"""
Evaluate multi-method sketch-generation comparisons.

Expected run layout:
  results/method_comparison/<sketch>/<condition>/<method>/
    input_sketch.png
    condition_image.png
    generated.png
    metadata.json

Metrics:
  - CLIP score against the text prompt (when open_clip weights are available)
  - sketch-edge precision/recall/F1 and Chamfer distance
  - SSIM between sketch edges and generated image edges
  - LPIPS against the selected baseline reference when available (optional)
  - no-reference quality proxies: sharpness, contrast, entropy, colorfulness
"""

import argparse
import csv
import json
import os
import sys
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image
from scipy import ndimage
from scipy.stats import wilcoxon
from skimage.metrics import structural_similarity as ssim

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from image_metrics import (
    edge_alignment_metrics,
    image_quality_metrics,
    load_rgb,
)
from sketch_geometry import edge_ssim


DEFAULT_PROMPTS = {
    "cat": "a cute fluffy cat face with whiskers, photorealistic, detailed fur, studio lighting, high quality photography",
    "pencil": "a sharp yellow wooden pencil with graphite tip and eraser, photorealistic product photography on a white background",
    "glass": "a clear drinking glass with reflections and refractions, photorealistic studio product photography on a white background",
}


class CLIPScorer:
    def __init__(
        self, device="cpu", model_name="ViT-B-32",
        pretrained="laion2b_s34b_b79k", hf_model=None,
    ):
        self.available = False
        self.error = None
        self.device = device
        try:
            if hf_model:
                from transformers import AutoProcessor, CLIPModel

                self.backend = "transformers"
                self.processor = AutoProcessor.from_pretrained(hf_model)
                self.model = CLIPModel.from_pretrained(hf_model).to(device).eval()
                self.available = True
                return
            import open_clip

            self.backend = "open_clip"
            self.open_clip = open_clip
            self.model, _, self.preprocess = open_clip.create_model_and_transforms(
                model_name,
                pretrained=pretrained,
                device=device,
            )
            self.tokenizer = open_clip.get_tokenizer(model_name)
            self.model.eval()
            self.available = True
        except Exception as exc:
            self.error = str(exc)

    @torch.no_grad()
    def score(self, image, text):
        if not self.available or not text:
            return ""
        if self.backend == "transformers":
            batch = self.processor(images=[image], text=[text], return_tensors="pt", padding=True)
            batch = {key: value.to(self.device) for key, value in batch.items()}
            result = self.model(**batch)
            image_features = result.image_embeds
            text_features = result.text_embeds
            image_features = image_features / image_features.norm(dim=-1, keepdim=True)
            text_features = text_features / text_features.norm(dim=-1, keepdim=True)
            return float((image_features @ text_features.T).item())
        image_tensor = self.preprocess(image).unsqueeze(0).to(self.device)
        text_tensor = self.tokenizer([text]).to(self.device)
        image_features = self.model.encode_image(image_tensor)
        text_features = self.model.encode_text(text_tensor)
        image_features = image_features / image_features.norm(dim=-1, keepdim=True)
        text_features = text_features / text_features.norm(dim=-1, keepdim=True)
        return float((image_features @ text_features.T).item())

    @torch.no_grad()
    def image_similarity(self, image_a, image_b):
        if not self.available:
            return ""
        if self.backend == "transformers":
            pixels = self.processor(images=[image_a, image_b], return_tensors="pt").pixel_values.to(self.device)
            result = self.model.get_image_features(pixel_values=pixels)
            if hasattr(result, "image_embeds"):
                features = result.image_embeds
            elif hasattr(result, "pooler_output"):
                features = result.pooler_output
                if features.shape[-1] != int(self.model.config.projection_dim):
                    features = self.model.visual_projection(features)
            else:
                features = result
            features = features / features.norm(dim=-1, keepdim=True)
            return float((features[0] @ features[1]).item())
        batch = torch.stack([self.preprocess(image_a), self.preprocess(image_b)]).to(self.device)
        features = self.model.encode_image(batch)
        features = features / features.norm(dim=-1, keepdim=True)
        return float((features[0] @ features[1]).item())


class LPIPSScorer:
    def __init__(self, device="cpu"):
        self.available = False
        self.error = None
        self.device = device
        try:
            import lpips

            self.loss_fn = lpips.LPIPS(net="alex").to(device)
            self.loss_fn.eval()
            self.available = True
        except Exception as exc:
            self.error = str(exc)

    @torch.no_grad()
    def score(self, image_a, image_b):
        if not self.available:
            return ""
        a = self._to_tensor(image_a).to(self.device)
        b = self._to_tensor(image_b).to(self.device)
        return float(self.loss_fn(a, b).item())

    @staticmethod
    def _to_tensor(image):
        arr = np.array(image.convert("RGB")).astype(np.float32) / 127.5 - 1.0
        arr = np.transpose(arr, (2, 0, 1))
        return torch.from_numpy(arr).unsqueeze(0)


def discover_outputs(root):
    root = Path(root)
    return sorted(root.rglob("metadata.json"))


def load_ground_truth_map(paths, roots=None):
    if not paths:
        return {}
    roots = [Path(root).resolve() for root in (roots or [])]
    root_index = {}
    for root in roots:
        if root.is_dir():
            for candidate in root.rglob("*"):
                if candidate.is_file():
                    root_index.setdefault(candidate.name, candidate)
                    root_index.setdefault(candidate.stem, candidate)
    result = {}
    for path in paths:
        manifest_path = Path(path).resolve()
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        for item in manifest.get("items", []):
            photo = Path(item.get("photo", ""))
            if not photo.is_absolute():
                candidates = [Path.cwd() / photo, manifest_path.parent / photo]
                photo = next((candidate for candidate in candidates if candidate.exists()), candidates[0])
            if not photo.exists() and photo.name:
                photo_id = str(item.get("photo_id", ""))
                photo = root_index.get(photo.name, root_index.get(photo.stem, root_index.get(photo_id, photo)))
            if photo.exists():
                result[str(item.get("stem"))] = photo
    return result


def paired_reference_metrics(generated, target, clip_scorer, lpips_scorer):
    target = target.convert("RGB").resize(generated.size, Image.Resampling.LANCZOS)
    gen = np.asarray(generated.convert("RGB"), dtype=np.float32) / 255.0
    ref = np.asarray(target, dtype=np.float32) / 255.0
    mse = float(np.mean((gen - ref) ** 2))
    return {
        "paired_psnr": float(-10.0 * np.log10(max(mse, 1e-12))),
        "paired_ssim": float(ssim(gen, ref, data_range=1.0, channel_axis=2)),
        "lpips_vs_ground_truth": lpips_scorer.score(generated, target),
        "clip_image_similarity": clip_scorer.image_similarity(generated, target),
    }


def evaluation_prompt(metadata, prompt_map):
    """Return one method-independent semantic target for each matched cell."""
    stem = str(metadata["sketch_name"])
    label = stem.replace("_", " ").replace("-", " ").strip()
    # The evaluation target must describe the paired reference even when the
    # generation prompt is generic or deliberately conflicting. A filename is
    # not a meaningful CLIP-T target.
    return prompt_map.get(stem, DEFAULT_PROMPTS.get(stem, f"a photorealistic image of {label}"))


def evaluate_one(
    metadata_path,
    clip_scorer,
    lpips_scorer,
    reference_by_key,
    ground_truth_by_stem,
    prompt_map,
):
    run_dir = metadata_path.parent
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    sketch = load_rgb(run_dir / "input_sketch.png")
    generated = load_rgb(run_dir / "generated.png")
    condition = load_rgb(run_dir / "condition_image.png")

    row = {
        "sketch": metadata["sketch_name"],
        "condition_mode": metadata["condition_mode"],
        "method": metadata["method"],
        "seed": metadata.get("seed", ""),
        "status": metadata.get("status", "ok"),
        "prompt": evaluation_prompt(metadata, prompt_map),
        "generation_prompt": metadata.get("prompt", ""),
        "image_path": str(run_dir / "generated.png"),
    }
    # Preserve intervention metadata for causal and abstraction analyses. These
    # fields are ignored by legacy comparisons but make each generated case
    # traceable without altering any metric definition.
    for key in (
        "suite",
        "relation",
        "prompt_type",
        "strength",
        "perturbation",
        "severity",
        "conditioning_id",
        "target_sample_id",
        "family",
        "variant",
        "preprocessing",
        "seed_base",
        "structure_component",
        "nuisance",
        "policy",
        "retention",
        "dataset",
        "source_caption",
        "split",
        "category",
        "dataset_index",
        "generation_seed",
        "completion",
        "photo_id",
        "semantic_scale",
        "spatial_scale",
    ):
        row[key] = metadata.get(key, "")

    if metadata.get("status") != "ok":
        row.update(_empty_metric_values())
        row["error"] = metadata.get("error", "")
        return row

    row.update(edge_alignment_metrics(sketch, generated))
    row["edge_ssim"] = edge_ssim(sketch, generated)
    row.update(image_quality_metrics(generated))
    row["clip_score"] = clip_scorer.score(generated, row["prompt"])
    if metadata.get("prompt_type") in {"conflicting", "counterfactual"}:
        row["clip_generation_prompt_score"] = clip_scorer.score(
            generated, metadata.get("generation_prompt", metadata.get("prompt", ""))
        )
    else:
        row["clip_generation_prompt_score"] = ""

    target_path = ground_truth_by_stem.get(metadata["sketch_name"])
    if target_path is not None:
        row.update(paired_reference_metrics(generated, load_rgb(target_path), clip_scorer, lpips_scorer))
        row["ground_truth_path"] = str(target_path)
    else:
        row.update({
            "paired_psnr": "",
            "paired_ssim": "",
            "lpips_vs_ground_truth": "",
            "clip_image_similarity": "",
        })
        row["ground_truth_path"] = ""

    ref_key = (metadata["sketch_name"], metadata["condition_mode"], metadata.get("seed", ""))
    reference = reference_by_key.get(ref_key)
    if reference is not None and metadata["method"] != reference["method"]:
        row["lpips_vs_reference"] = lpips_scorer.score(
            generated,
            load_rgb(reference["image_path"]),
        )
    else:
        row["lpips_vs_reference"] = ""
    row["error"] = ""
    _ = condition
    return row


def _empty_metric_values():
    keys = [
        "edge_precision",
        "edge_recall",
        "edge_f1",
        "weighted_edge_f1",
        "chamfer_px",
        "sketch_stroke_pixels",
        "generated_edge_pixels",
        "edge_ssim",
        "sharpness_laplacian",
        "contrast_std",
        "entropy",
        "colorfulness",
        "clip_score",
        "lpips_vs_reference",
        "paired_psnr",
        "paired_ssim",
        "lpips_vs_ground_truth",
        "clip_image_similarity",
        "ground_truth_path",
    ]
    return {key: "" for key in keys}


def bootstrap_mean_ci(values, samples=1000, confidence=0.95, seed=42):
    if not values:
        return "", ""
    values = np.asarray(values, dtype=np.float64)
    if len(values) == 1 or samples <= 0:
        value = float(values[0])
        return value, value
    rng = np.random.default_rng(seed)
    draws = rng.choice(values, size=(samples, len(values)), replace=True)
    means = draws.mean(axis=1)
    alpha = (1.0 - confidence) / 2.0
    return (
        float(np.quantile(means, alpha)),
        float(np.quantile(means, 1.0 - alpha)),
    )


def aggregate(rows, bootstrap_samples=1000, confidence=0.95, seed=42):
    numeric = [
        "edge_f1",
        "weighted_edge_f1",
        "chamfer_px",
        "edge_ssim",
        "clip_score",
        "lpips_vs_reference",
        "sharpness_laplacian",
        "contrast_std",
        "entropy",
        "colorfulness",
        "paired_psnr",
        "paired_ssim",
        "lpips_vs_ground_truth",
        "clip_image_similarity",
    ]
    groups = {}
    for row in rows:
        groups.setdefault((row["method"], row["condition_mode"]), []).append(row)

    out = []
    for group_index, ((method, condition_mode), items) in enumerate(sorted(groups.items())):
        record = {"method": method, "condition_mode": condition_mode, "n": len(items)}
        ok_items = [item for item in items if item.get("status") == "ok"]
        record["n_ok"] = len(ok_items)
        for key in numeric:
            vals = []
            for item in ok_items:
                value = item.get(key, "")
                if value == "":
                    continue
                try:
                    value = float(value)
                except Exception:
                    continue
                if np.isfinite(value):
                    vals.append(value)
            record[f"{key}_mean"] = float(np.mean(vals)) if vals else ""
            record[f"{key}_std"] = float(np.std(vals)) if vals else ""
            ci_low, ci_high = bootstrap_mean_ci(
                vals,
                samples=bootstrap_samples,
                confidence=confidence,
                seed=seed + group_index,
            )
            record[f"{key}_ci_low"] = ci_low
            record[f"{key}_ci_high"] = ci_high
        out.append(record)
    return out


def paired_comparisons(rows, reference_method, bootstrap_samples=2000, confidence=0.95, seed=42):
    """Compare every method with the reference method on matched cells.

    Deltas are oriented so positive always means the reference method is better.
    This avoids comparing independent confidence intervals when runs share the
    same sketches and seeds.
    """
    directions = {
        "edge_f1": 1.0,
        "chamfer_px": -1.0,
        "edge_ssim": 1.0,
        "clip_score": 1.0,
        "clip_image_similarity": 1.0,
        "lpips_vs_ground_truth": -1.0,
        "paired_ssim": 1.0,
    }
    ok = [row for row in rows if row.get("status") == "ok"]
    indexed = {
        (row["sketch"], row["condition_mode"], row.get("seed", ""), row["method"]): row
        for row in ok
    }
    methods = sorted({row["method"] for row in ok if row["method"] != reference_method})
    conditions = sorted({row["condition_mode"] for row in ok})
    output = []
    rng = np.random.default_rng(seed)
    for method in methods:
        for condition in conditions:
            keys = sorted({
                (row["sketch"], row.get("seed", ""))
                for row in ok
                if row["method"] == reference_method and row["condition_mode"] == condition
            })
            for metric, direction in directions.items():
                deltas = []
                for sketch, run_seed in keys:
                    ref = indexed.get((sketch, condition, run_seed, reference_method), {})
                    other = indexed.get((sketch, condition, run_seed, method), {})
                    try:
                        ref_value = float(ref.get(metric, ""))
                        other_value = float(other.get(metric, ""))
                    except (TypeError, ValueError):
                        continue
                    if np.isfinite(ref_value) and np.isfinite(other_value):
                        deltas.append(direction * (ref_value - other_value))
                if not deltas:
                    continue
                values = np.asarray(deltas, dtype=np.float64)
                if len(values) > 1 and bootstrap_samples > 0:
                    draws = rng.choice(values, size=(bootstrap_samples, len(values)), replace=True).mean(axis=1)
                    alpha = (1.0 - confidence) / 2.0
                    low, high = np.quantile(draws, [alpha, 1.0 - alpha])
                else:
                    low = high = values.mean()
                try:
                    p_value = float(wilcoxon(values).pvalue) if len(values) >= 5 and np.any(values != 0) else ""
                except ValueError:
                    p_value = ""
                output.append({
                    "reference_method": reference_method,
                    "comparison_method": method,
                    "condition_mode": condition,
                    "metric": metric,
                    "n_pairs": int(len(values)),
                    "oriented_mean_delta": float(values.mean()),
                    "ci_low": float(low),
                    "ci_high": float(high),
                    "reference_win_rate": float(np.mean(values > 0)),
                    "wilcoxon_p_uncorrected": p_value,
                    "interpretation": "positive_delta_favours_reference",
                })
    return output


def write_csv(path, rows):
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    keys = list(rows[0].keys())
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=keys)
        writer.writeheader()
        writer.writerows(rows)


def write_report(path, summary, clip_scorer, lpips_scorer):
    lines = [
        "# Multi-Method Comparison Metrics",
        "",
        "Higher edge scores, common-prompt CLIP-T, CLIP-I, paired SSIM and PSNR are better. Lower Chamfer and LPIPS are better.",
        "CLIP-T uses one method-independent evaluation prompt per sketch and condition; it never scores a method's private/internal prompt.",
        "Values are shown as mean with bootstrap 95% confidence intervals in brackets when available.",
        "",
    ]
    if not clip_scorer.available:
        lines.append(f"CLIP unavailable: {clip_scorer.error}")
        lines.append("")
    if not lpips_scorer.available:
        lines.append(f"LPIPS unavailable: {lpips_scorer.error}")
        lines.append("")
    lines.extend([
        "| Method | Condition | N ok | Edge F1 | Chamfer | Edge SSIM | CLIP-T | CLIP-I GT | LPIPS GT | SSIM GT | PSNR GT |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ])
    for row in summary:
        lines.append(
            "| {method} | {condition_mode} | {n_ok} | {edge_f1} | {chamfer_px} | "
            "{edge_ssim} | {clip_score} | {clip_image_similarity} | "
            "{lpips_vs_ground_truth} | {paired_ssim} | {paired_psnr} |".format(
                method=row["method"],
                condition_mode=row["condition_mode"],
                n_ok=row["n_ok"],
                edge_f1=_fmt_mean_ci(row, "edge_f1"),
                chamfer_px=_fmt_mean_ci(row, "chamfer_px"),
                edge_ssim=_fmt_mean_ci(row, "edge_ssim"),
                clip_score=_fmt_mean_ci(row, "clip_score"),
                clip_image_similarity=_fmt_mean_ci(row, "clip_image_similarity"),
                lpips_vs_ground_truth=_fmt_mean_ci(row, "lpips_vs_ground_truth"),
                paired_ssim=_fmt_mean_ci(row, "paired_ssim"),
                paired_psnr=_fmt_mean_ci(row, "paired_psnr"),
            )
        )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _fmt(value):
    if isinstance(value, float):
        return f"{value:.4f}"
    return value


def _fmt_mean_ci(row, key):
    mean = row.get(f"{key}_mean", "")
    low = row.get(f"{key}_ci_low", "")
    high = row.get(f"{key}_ci_high", "")
    if mean == "":
        return ""
    if low == "" or high == "":
        return _fmt(mean)
    return f"{_fmt(mean)} [{_fmt(low)}, {_fmt(high)}]"


def make_grid(root, output_path):
    from visual_comparison import ComparisonGridRenderer

    output_path = Path(output_path)
    renderer = ComparisonGridRenderer(panel_size=180, gap=10, label_height=44)
    images = []
    labels = []
    records = []
    preferred = [
        "controlnet_sd15",
        "t2i_adapter",
        "sd15_img2img",
        "instruct_pix2pix",
    ]
    method_rank = {method: index for index, method in enumerate(preferred)}
    for metadata_path in discover_outputs(root):
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        records.append((metadata_path, metadata))
    records.sort(
        key=lambda item: (
            item[1].get("sketch_name", ""),
            item[1].get("condition_mode", ""),
            method_rank.get(item[1].get("method"), len(method_rank)),
            item[1].get("method", ""),
        )
    )
    for metadata_path, metadata in records:
        run_dir = metadata_path.parent
        if metadata.get("status") != "ok":
            continue
        images.append(load_rgb(run_dir / "generated.png"))
        labels.append(f"{metadata['sketch_name']}\n{metadata['condition_mode']}\n{metadata['method']}")
    if images:
        method_count = max(1, len({metadata.get("method") for _, metadata in records}))
        grid = renderer.render_grid(images, labels, title="Matched Method Comparison", ncols=method_count)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        grid.save(output_path, quality=95)


def main():
    parser = argparse.ArgumentParser(description="Evaluate multi-method comparison outputs.")
    parser.add_argument("--runs-dir", default="results/benchmark/runs")
    parser.add_argument("--output-dir", default="results/benchmark/metrics")
    parser.add_argument("--reference-method", default="controlnet_sd15")
    parser.add_argument("--bootstrap-samples", type=int, default=5000)
    parser.add_argument("--confidence", type=float, default=0.95)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--method", default=None, help="Evaluate only this method.")
    parser.add_argument("--family", default=None, help="Evaluate only this experiment family.")
    parser.add_argument("--device", choices=("auto", "cuda", "mps", "cpu"), default="auto")
    parser.add_argument(
        "--hf-clip-model",
        help="Optional local/Hugging Face CLIP model, avoiding an OpenCLIP weight download.",
    )
    parser.add_argument("--shard-index", type=int, default=0)
    parser.add_argument("--shard-count", type=int, default=1)
    parser.add_argument("--skip-grid", action="store_true", help="Skip the potentially large qualitative contact sheet.")
    parser.add_argument(
        "--dataset-manifest",
        action="append",
        default=[],
        help="Paired manifest containing items with stem and photo fields; may be repeated.",
    )
    parser.add_argument(
        "--prompt-map",
        action="append",
        default=[],
        help="JSON mapping sketch stems to common evaluation prompts; may be repeated.",
    )
    parser.add_argument(
        "--ground-truth-root",
        action="append",
        default=[],
        help="Directory used to rebase stale absolute ground-truth photo paths; may be repeated.",
    )
    args = parser.parse_args()

    if args.runs_dir == "results/benchmark/runs":
        manifest = Path(__file__).resolve().parents[1] / "data/fscoco_heldout_n100_seed2026/prompt_map.json"
        args.dataset_manifest = args.dataset_manifest or [manifest]
        args.prompt_map = args.prompt_map or [manifest]
    metadata_paths = discover_outputs(args.runs_dir)
    if args.method or args.family:
        selected = []
        for metadata_path in metadata_paths:
            metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
            if args.method and metadata.get("method") != args.method:
                continue
            if args.family and metadata.get("family") != args.family:
                continue
            selected.append(metadata_path)
        metadata_paths = selected
    if args.shard_count < 1 or not 0 <= args.shard_index < args.shard_count:
        raise ValueError("Require shard_count >= 1 and 0 <= shard_index < shard_count")
    metadata_paths = metadata_paths[args.shard_index::args.shard_count]
    if not metadata_paths:
        raise FileNotFoundError(f"No metadata files found under {args.runs_dir}")

    if args.device == "auto":
        device = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
    else:
        device = args.device
    clip_scorer = CLIPScorer(device=device, hf_model=args.hf_clip_model)
    lpips_scorer = LPIPSScorer(device=device)
    ground_truth_by_stem = load_ground_truth_map(args.dataset_manifest, args.ground_truth_root)
    prompt_map = {}
    for prompt_path in args.prompt_map:
        prompt_data = json.loads(Path(prompt_path).read_text(encoding="utf-8"))
        prompt_map.update(prompt_data.get("prompts", prompt_data))

    reference_by_key = {}
    for metadata_path in metadata_paths:
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        if metadata.get("method") == args.reference_method and metadata.get("status") == "ok":
            reference_by_key[(metadata["sketch_name"], metadata["condition_mode"], metadata.get("seed", ""))] = {
                "method": metadata["method"],
                "image_path": str(metadata_path.parent / "generated.png"),
            }

    rows = [
        evaluate_one(
            metadata_path,
            clip_scorer,
            lpips_scorer,
            reference_by_key,
            ground_truth_by_stem,
            prompt_map,
        )
        for metadata_path in metadata_paths
    ]
    summary = aggregate(
        rows,
        bootstrap_samples=args.bootstrap_samples,
        confidence=args.confidence,
        seed=args.seed,
    )
    paired = paired_comparisons(
        rows,
        reference_method=args.reference_method,
        bootstrap_samples=args.bootstrap_samples,
        confidence=args.confidence,
        seed=args.seed,
    )

    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    write_csv(out / "per_image_metrics.csv", rows)
    write_csv(out / "aggregate_metrics.csv", summary)
    write_csv(out / "paired_comparisons.csv", paired)
    (out / "per_image_metrics.json").write_text(json.dumps(rows, indent=2), encoding="utf-8")
    (out / "aggregate_metrics.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    (out / "paired_comparisons.json").write_text(json.dumps(paired, indent=2), encoding="utf-8")
    write_report(out / "comparison_report.md", summary, clip_scorer, lpips_scorer)
    if not args.skip_grid:
        make_grid(args.runs_dir, out / "comparison_grid.png")

    print("Evaluation complete.")
    print(f"Report: {out / 'comparison_report.md'}")
    print(f"Aggregate CSV: {out / 'aggregate_metrics.csv'}")
    print(f"Paired comparisons: {out / 'paired_comparisons.csv'}")
    print(f"Per-image CSV: {out / 'per_image_metrics.csv'}")


if __name__ == "__main__":
    main()
