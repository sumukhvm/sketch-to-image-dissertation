"""Build dissertation-ready baseline tables and figures from completed runs.

The script intentionally excludes proposed methods. It combines the frozen
FS-COCO N=100, three-seed benchmark with precomputed sketch-only abstraction
scores and writes a self-contained evidence package for the baseline report.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image, ImageDraw, ImageFont, ImageOps


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_RUN = ROOT / "results" / "nmap_v4_fscoco_heldout_n100"
DEFAULT_SCORES = (
    ROOT
    / "results"
    / "trained_nmap_stage_b_fscoco_n100"
    / "trained_nmap_stage_b_fscoco_n100"
    / "abstraction_stratified"
    / "abstraction_scores.csv"
)
DEFAULT_OUTPUT = ROOT / "results" / "baseline_dissertation_analysis"

METHODS = ["controlnet_sd15", "t2i_adapter", "sd15_img2img", "instruct_pix2pix"]
PRIMARY_METHODS = ["controlnet_sd15", "t2i_adapter"]
LABELS = {
    "controlnet_sd15": "ControlNet Scribble",
    "t2i_adapter": "T2I-Adapter Sketch",
    "sd15_img2img": "SD1.5 Img2Img",
    "instruct_pix2pix": "InstructPix2Pix",
}
COLORS = {
    "controlnet_sd15": "#2E6F95",
    "t2i_adapter": "#D97732",
    "sd15_img2img": "#6B7280",
    "instruct_pix2pix": "#6A8E3A",
}
CONDITION_LABELS = {"sketch_only": "Sketch only", "sketch_text": "Sketch + text"}

METRICS = {
    "edge_f1": ("Edge F1", True),
    "chamfer_px": ("Chamfer distance (px)", False),
    "clip_score": ("CLIP-T", True),
    "clip_image_similarity": ("CLIP-I", True),
    "lpips_vs_ground_truth": ("LPIPS", False),
}


def bootstrap_ci(values: np.ndarray, seed: int = 2026, samples: int = 5000) -> tuple[float, float]:
    values = np.asarray(values, dtype=np.float64)
    values = values[np.isfinite(values)]
    if values.size < 2:
        return (float("nan"), float("nan"))
    rng = np.random.default_rng(seed)
    means = np.empty(samples, dtype=np.float64)
    for start in range(0, samples, 250):
        count = min(250, samples - start)
        indices = rng.integers(0, values.size, size=(count, values.size))
        means[start : start + count] = values[indices].mean(axis=1)
    return tuple(np.quantile(means, [0.025, 0.975]).tolist())


def aggregate_with_ci(frame: pd.DataFrame, groups: list[str], metrics: list[str]) -> pd.DataFrame:
    rows = []
    for keys, group in frame.groupby(groups, sort=True):
        if not isinstance(keys, tuple):
            keys = (keys,)
        row = dict(zip(groups, keys))
        row["n"] = int(len(group))
        for metric in metrics:
            raw_values = pd.to_numeric(group[metric], errors="coerce").to_numpy(dtype=np.float64)
            row[f"{metric}_undefined"] = int((~np.isfinite(raw_values)).sum())
            values = raw_values[np.isfinite(raw_values)]
            independent = group.assign(_metric=raw_values).replace(
                [np.inf, -np.inf], np.nan).groupby("sketch")["_metric"].mean().dropna()
            lo, hi = bootstrap_ci(independent.to_numpy())
            row[f"{metric}_n_sketches"] = int(len(independent))
            row[f"{metric}_mean"] = float(np.mean(values)) if len(values) else np.nan
            row[f"{metric}_std"] = float(np.std(values, ddof=1)) if len(values) > 1 else np.nan
            row[f"{metric}_ci_low"] = lo
            row[f"{metric}_ci_high"] = hi
        rows.append(row)
    return pd.DataFrame(rows)


def build_text_effects(frame: pd.DataFrame) -> pd.DataFrame:
    index = ["sketch", "method", "seed"]
    metrics = list(METRICS)
    wide = frame.pivot_table(index=index, columns="condition_mode", values=metrics, aggfunc="first")
    rows = []
    for method in METHODS:
        try:
            method_frame = wide.xs(method, level="method")
        except KeyError:
            continue
        row = {"method": method, "n": int(len(method_frame))}
        for metric in metrics:
            delta = method_frame[(metric, "sketch_text")] - method_frame[(metric, "sketch_only")]
            values = delta.replace([np.inf, -np.inf], np.nan).groupby(level="sketch").mean().to_numpy(dtype=np.float64)
            values = values[np.isfinite(values)]
            lo, hi = bootstrap_ci(values)
            row[f"{metric}_delta"] = float(values.mean()) if len(values) else np.nan
            row[f"{metric}_ci_low"] = lo
            row[f"{metric}_ci_high"] = hi
        rows.append(row)
    return pd.DataFrame(rows)


def load_inputs(run_root: Path, score_path: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    metrics = pd.read_csv(run_root / "metrics" / "per_image_metrics.csv")
    metrics = metrics[(metrics["status"] == "ok") & metrics["method"].isin(METHODS)].copy()
    scores = pd.read_csv(score_path).rename(columns={"abstraction_stratum": "abstraction_stratum_original"})
    scores = scores.sort_values("abstraction_score").reset_index(drop=True)
    scores["abstraction_stratum"] = pd.qcut(
        scores["abstraction_score"], q=3, labels=["Low", "Medium", "High"]
    ).astype(str)
    merged = metrics.merge(scores[["sketch", "abstraction_score", "abstraction_stratum"]], on="sketch", how="left")
    return metrics, merged


def plot_main_metrics(aggregate: pd.DataFrame, output: Path) -> None:
    shown = ["edge_f1", "clip_score", "clip_image_similarity", "lpips_vs_ground_truth"]
    fig, axes = plt.subplots(2, 2, figsize=(11.5, 7.2), dpi=220)
    for ax, metric in zip(axes.flat, shown):
        x = np.arange(len(METHODS))
        width = 0.35
        for offset, condition in [(-width / 2, "sketch_only"), (width / 2, "sketch_text")]:
            values, lows, highs = [], [], []
            for method in METHODS:
                row = aggregate[(aggregate.method == method) & (aggregate.condition_mode == condition)].iloc[0]
                mean = row[f"{metric}_mean"]
                values.append(mean)
                lows.append(mean - row[f"{metric}_ci_low"])
                highs.append(row[f"{metric}_ci_high"] - mean)
            ax.bar(
                x + offset,
                values,
                width,
                yerr=np.array([lows, highs]),
                capsize=2,
                label=CONDITION_LABELS[condition],
                color="#427AA1" if condition == "sketch_only" else "#E08E45",
                alpha=0.9,
            )
        ax.set_title(METRICS[metric][0], fontsize=11, weight="bold")
        ax.set_xticks(x, ["ControlNet", "T2I", "SD Img2Img", "Instruct\nPix2Pix"], fontsize=8)
        ax.grid(axis="y", alpha=0.25)
        if metric == "lpips_vs_ground_truth":
            ax.text(0.98, 0.05, "lower is better", transform=ax.transAxes, ha="right", fontsize=7)
        else:
            ax.text(0.98, 0.05, "higher is better", transform=ax.transAxes, ha="right", fontsize=7)
    axes[0, 0].legend(frameon=False, fontsize=8)
    fig.suptitle("FS-COCO held-out benchmark: 100 sketches, three seeds", fontsize=14, weight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(output, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def plot_text_effects(effects: pd.DataFrame, output: Path) -> None:
    metrics = ["edge_f1", "clip_score", "clip_image_similarity", "lpips_vs_ground_truth"]
    fig, axes = plt.subplots(1, 4, figsize=(13.2, 3.6), dpi=220)
    for ax, metric in zip(axes, metrics):
        values = []
        errors = [[], []]
        for method in METHODS:
            row = effects[effects.method == method].iloc[0]
            value = row[f"{metric}_delta"]
            values.append(value)
            errors[0].append(value - row[f"{metric}_ci_low"])
            errors[1].append(row[f"{metric}_ci_high"] - value)
        ax.bar(
            np.arange(len(METHODS)),
            values,
            yerr=np.asarray(errors),
            color=[COLORS[m] for m in METHODS],
            capsize=2,
        )
        ax.axhline(0, color="#222222", linewidth=0.8)
        ax.set_xticks(np.arange(len(METHODS)), ["CN", "T2I", "Img2Img", "IP2P"], fontsize=8)
        ax.set_title(f"Delta {METRICS[metric][0]}", fontsize=10, weight="bold")
        ax.grid(axis="y", alpha=0.25)
    fig.suptitle("Paired effect of adding semantic text (sketch + text minus sketch only)", fontsize=13, weight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.9))
    fig.savefig(output, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def plot_abstraction(stratified: pd.DataFrame, output: Path) -> None:
    order = ["Low", "Medium", "High"]
    fig, axes = plt.subplots(2, 2, figsize=(10.5, 7.2), dpi=220, sharex=True)
    for row_idx, condition in enumerate(["sketch_only", "sketch_text"]):
        for col_idx, metric in enumerate(["edge_f1", "clip_image_similarity"]):
            ax = axes[row_idx, col_idx]
            for method in PRIMARY_METHODS:
                rows = stratified[(stratified.method == method) & (stratified.condition_mode == condition)].set_index(
                    "abstraction_stratum"
                )
                values = [rows.loc[level, f"{metric}_mean"] for level in order]
                ax.plot(order, values, marker="o", linewidth=2, color=COLORS[method], label=LABELS[method])
            ax.set_title(f"{CONDITION_LABELS[condition]}: {METRICS[metric][0]}", fontsize=10, weight="bold")
            ax.grid(alpha=0.25)
    axes[0, 0].legend(frameon=False, fontsize=8)
    fig.suptitle("Controller performance across sketch-derived abstraction tertiles", fontsize=13, weight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    fig.savefig(output, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def fit_panel(image: Image.Image, size: tuple[int, int], background: str = "white") -> Image.Image:
    panel = Image.new("RGB", size, background)
    image = ImageOps.contain(image.convert("RGB"), (size[0] - 20, size[1] - 20), Image.Resampling.LANCZOS)
    panel.paste(image, ((size[0] - image.width) // 2, (size[1] - image.height) // 2))
    return panel


def qualitative_grid(run_root: Path, scores: pd.DataFrame, output: Path, condition: str) -> None:
    selected = []
    for level in ["Low", "Medium", "High"]:
        band = scores[scores.abstraction_stratum == level].sort_values("abstraction_score")
        selected.append(band.iloc[len(band) // 2].sketch)

    panel_size = (350, 350)
    header_h = 58
    row_label_w = 125
    columns = ["Sketch", "Target", "ControlNet", "T2I-Adapter", "SD Img2Img", "InstructPix2Pix"]
    canvas = Image.new(
        "RGB",
        (row_label_w + panel_size[0] * len(columns), header_h + panel_size[1] * len(selected)),
        "white",
    )
    draw = ImageDraw.Draw(canvas)
    font = ImageFont.load_default()
    for col, label in enumerate(columns):
        x = row_label_w + col * panel_size[0]
        draw.text((x + panel_size[0] // 2, 22), label, fill="#111111", anchor="mm", font=font)

    method_columns = ["controlnet_sd15", "t2i_adapter", "sd15_img2img", "instruct_pix2pix"]
    for row, sketch_name in enumerate(selected):
        score_row = scores[scores.sketch == sketch_name].iloc[0]
        y = header_h + row * panel_size[1]
        label = f"{score_row.abstraction_stratum}\na={score_row.abstraction_score:.3f}"
        draw.multiline_text((row_label_w // 2, y + panel_size[1] // 2), label, fill="#111111", anchor="mm", align="center", font=font)
        paths = [
            ROOT / "data" / "fscoco_heldout_n100_seed2026" / "sketches" / f"{sketch_name}.png",
            ROOT / "data" / "fscoco_heldout_n100_seed2026" / "photos" / f"{sketch_name}.png",
        ]
        paths.extend(
            run_root / "runs" / "seed_000042" / sketch_name / condition / method / "generated.png"
            for method in method_columns
        )
        for col, path in enumerate(paths):
            panel = fit_panel(Image.open(path), panel_size)
            canvas.paste(panel, (row_label_w + col * panel_size[0], y))
            draw.rectangle(
                (row_label_w + col * panel_size[0], y, row_label_w + (col + 1) * panel_size[0] - 1, y + panel_size[1] - 1),
                outline="#D1D5DB",
                width=1,
            )
    canvas.save(output, quality=95)


def distribution_summary(run_root: Path) -> pd.DataFrame:
    frame = pd.read_csv(run_root / "distribution_metrics" / "distribution_metrics.csv")
    frame = frame[(frame.status == "ok") & frame.method.isin(METHODS)]
    return frame.groupby(["method", "condition_mode"], as_index=False).agg(
        n=("n", "sum"), fid_mean=("fid_i_clean", "mean"), fid_std=("fid_i_clean", "std"),
        kid_mean=("kid_i_clean", "mean"), kid_std=("kid_i_clean", "std")
    )


def retrieval_summary(run_root: Path) -> pd.DataFrame:
    frame = pd.read_csv(run_root / "retrieval_metrics" / "retrieval_metrics.csv")
    frame = frame[frame.method.isin(METHODS)]
    columns = [
        "sketch_to_image_recall_at_1",
        "sketch_to_image_recall_at_5",
        "sketch_to_image_mean_reciprocal_rank",
        "image_to_sketch_recall_at_1",
    ]
    return frame.groupby(["method", "condition_mode"], as_index=False)[columns].mean()


def write_markdown(
    output: Path,
    aggregate: pd.DataFrame,
    effects: pd.DataFrame,
    distribution: pd.DataFrame,
    retrieval: pd.DataFrame,
    stratified: pd.DataFrame,
) -> None:
    lines = [
        "# Established-Baseline Evidence Package",
        "",
        "This package excludes every proposed method. The principal benchmark contains 100 held-out FS-COCO pairs, three shared seeds, two conditions and 20 denoising steps (300 outputs per method-condition).",
        "",
        "## Main paired-image and conditioning metrics",
        "",
        "| Method | Condition | N | Edge F1 | Chamfer | CLIP-T | CLIP-I | LPIPS |",
        "|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    for _, row in aggregate.iterrows():
        lines.append(
            f"| {LABELS[row.method]} | {CONDITION_LABELS[row.condition_mode]} | {int(row.n)} | "
            f"{row.edge_f1_mean:.4f} | {row.chamfer_px_mean:.2f} | {row.clip_score_mean:.4f} | "
            f"{row.clip_image_similarity_mean:.4f} | {row.lpips_vs_ground_truth_mean:.4f} |"
        )
    lines.extend([
        "",
        "InstructPix2Pix and SD Img2Img obtain unusually high edge overlap because many outputs retain line-art appearance. Their edge and retrieval scores must not be interpreted as photorealistic sketch-to-photo success; their much poorer FID/KID and qualitative grids expose this copying behaviour.",
        "",
        "## Paired effect of adding text",
        "",
        "| Method | Delta Edge F1 | Delta CLIP-T | Delta CLIP-I | Delta LPIPS |",
        "|---|---:|---:|---:|---:|",
    ])
    for _, row in effects.iterrows():
        lines.append(
            f"| {LABELS[row.method]} | {row.edge_f1_delta:+.4f} | {row.clip_score_delta:+.4f} | "
            f"{row.clip_image_similarity_delta:+.4f} | {row.lpips_vs_ground_truth_delta:+.4f} |"
        )
    lines.extend([
        "",
        "Positive deltas are sketch-plus-text minus sketch-only. For LPIPS, a negative delta is an improvement.",
        "",
        "## Distribution metrics",
        "",
        "| Method | Condition | FID mean | FID SD | KID mean |",
        "|---|---|---:|---:|---:|",
    ])
    for _, row in distribution.iterrows():
        lines.append(
            f"| {LABELS[row.method]} | {CONDITION_LABELS[row.condition_mode]} | {row.fid_mean:.2f} | "
            f"{row.fid_std:.2f} | {row.kid_mean:.4f} |"
        )
    lines.extend([
        "",
        "## Retrieval metrics",
        "",
        "| Method | Condition | S2I R@1 | S2I R@5 | S2I MRR | I2S R@1 |",
        "|---|---|---:|---:|---:|---:|",
    ])
    for _, row in retrieval.iterrows():
        lines.append(
            f"| {LABELS[row.method]} | {CONDITION_LABELS[row.condition_mode]} | "
            f"{row.sketch_to_image_recall_at_1:.3f} | {row.sketch_to_image_recall_at_5:.3f} | "
            f"{row.sketch_to_image_mean_reciprocal_rank:.3f} | {row.image_to_sketch_recall_at_1:.3f} |"
        )
    lines.extend([
        "",
        "## Primary-controller abstraction strata",
        "",
        "| Method | Condition | Stratum | N | Edge F1 | CLIP-I |",
        "|---|---|---|---:|---:|---:|",
    ])
    for _, row in stratified.iterrows():
        lines.append(
            f"| {LABELS[row.method]} | {CONDITION_LABELS[row.condition_mode]} | {row.abstraction_stratum} | "
            f"{int(row.n)} | {row.edge_f1_mean:.4f} | {row.clip_image_similarity_mean:.4f} |"
        )
    lines.extend([
        "",
        "## Evidence limits",
        "",
        "- The abstraction strata are equal-sized tertiles derived from observable raster-sketch measurements; they are an operational protocol, not human ground truth.",
        "- Readout Guidance remains a completed three-sketch pilot and is not mixed into this N=100 table.",
        "- Human ratings are not reported until two independent raters complete the blinded forms.",
        "- Original pix2pix is a trainable paired-GAN baseline, not an inference ablation; it requires a separately declared training protocol.",
    ])
    (output / "baseline_evidence_report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-root", type=Path, default=DEFAULT_RUN)
    parser.add_argument("--abstraction-scores", type=Path, default=DEFAULT_SCORES)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)

    metrics, merged = load_inputs(args.run_root, args.abstraction_scores)
    metric_names = list(METRICS)
    aggregate = aggregate_with_ci(metrics, ["method", "condition_mode"], metric_names)
    effects = build_text_effects(metrics)
    stratified = aggregate_with_ci(
        merged[merged.method.isin(PRIMARY_METHODS)],
        ["method", "condition_mode", "abstraction_stratum"],
        ["edge_f1", "chamfer_px", "clip_score", "clip_image_similarity", "lpips_vs_ground_truth"],
    )
    seed_summary = aggregate_with_ci(
        metrics, ["method", "condition_mode", "seed"], ["edge_f1", "clip_score", "clip_image_similarity"]
    )
    distribution = distribution_summary(args.run_root)
    retrieval = retrieval_summary(args.run_root)

    aggregate.to_csv(args.output / "aggregate_metrics.csv", index=False)
    effects.to_csv(args.output / "paired_text_effects.csv", index=False)
    stratified.to_csv(args.output / "abstraction_stratified_metrics.csv", index=False)
    seed_summary.to_csv(args.output / "seed_robustness.csv", index=False)
    distribution.to_csv(args.output / "distribution_summary.csv", index=False)
    retrieval.to_csv(args.output / "retrieval_summary.csv", index=False)
    merged.to_csv(args.output / "per_image_metrics_with_abstraction.csv", index=False)

    plot_main_metrics(aggregate, args.output / "figure_main_metrics.png")
    plot_text_effects(effects, args.output / "figure_text_effect.png")
    plot_abstraction(stratified, args.output / "figure_abstraction_strata.png")
    scores = merged[["sketch", "abstraction_score", "abstraction_stratum"]].drop_duplicates()
    qualitative_grid(args.run_root, scores, args.output / "figure_qualitative_sketch_only.png", "sketch_only")
    qualitative_grid(args.run_root, scores, args.output / "figure_qualitative_sketch_text.png", "sketch_text")
    write_markdown(args.output, aggregate, effects, distribution, retrieval, stratified)

    manifest = {
        "run_root": str(args.run_root.resolve()),
        "abstraction_scores": str(args.abstraction_scores.resolve()),
        "methods": METHODS,
        "primary_methods": PRIMARY_METHODS,
        "conditions": ["sketch_only", "sketch_text"],
        "seeds": sorted(int(seed) for seed in metrics.seed.unique()),
        "sample_count": int(metrics.sketch.nunique()),
        "generated_rows_analysed": int(len(metrics)),
    }
    (args.output / "analysis_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(args.output)


if __name__ == "__main__":
    main()
