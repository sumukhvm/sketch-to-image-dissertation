"""Create research-question tables and figures from the unified suite metrics."""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import wilcoxon


METRICS = {
    "edge_f1": 1.0,
    "chamfer_px": -1.0,
    "clip_image_similarity": 1.0,
    "lpips_vs_ground_truth": -1.0,
    "clip_score": 1.0,
}


def bootstrap(values: np.ndarray, seed: int = 2026, draws: int = 5000) -> tuple[float, float]:
    values = np.asarray(values, dtype=float)
    values = values[np.isfinite(values)]
    if len(values) < 2:
        return (float("nan"), float("nan"))
    rng = np.random.default_rng(seed)
    samples = rng.choice(values, size=(draws, len(values)), replace=True).mean(axis=1)
    return tuple(np.quantile(samples, [0.025, 0.975]))


def aggregate(frame: pd.DataFrame, groups: list[str]) -> pd.DataFrame:
    rows = []
    for keys, group in frame.groupby(groups, dropna=False, sort=True):
        keys = keys if isinstance(keys, tuple) else (keys,)
        row = dict(zip(groups, keys))
        row["n"] = len(group)
        for metric in METRICS:
            values = pd.to_numeric(group[metric], errors="coerce").dropna().to_numpy()
            lo, hi = bootstrap(values)
            row[f"{metric}_mean"] = float(values.mean()) if len(values) else np.nan
            row[f"{metric}_ci_low"] = lo
            row[f"{metric}_ci_high"] = hi
        rows.append(row)
    return pd.DataFrame(rows)


def paired_delta(frame: pd.DataFrame, treatment: pd.DataFrame, baseline: pd.DataFrame, groups: list[str]) -> pd.DataFrame:
    rows = []
    keys = ["sketch", "method", "seed"]
    base_columns = keys + list(METRICS)
    for group_keys, subset in treatment.groupby(groups, dropna=False, sort=True):
        group_keys = group_keys if isinstance(group_keys, tuple) else (group_keys,)
        merged = subset.merge(baseline[base_columns], on=keys, suffixes=("", "_baseline"), validate="one_to_one")
        for metric, direction in METRICS.items():
            values = direction * (
                pd.to_numeric(merged[metric], errors="coerce")
                - pd.to_numeric(merged[f"{metric}_baseline"], errors="coerce")
            )
            values = values.dropna().to_numpy()
            lo, hi = bootstrap(values)
            try:
                p = float(wilcoxon(values).pvalue) if len(values) >= 5 and np.any(values != 0) else np.nan
            except ValueError:
                p = np.nan
            row = dict(zip(groups, group_keys))
            row.update(metric=metric, n=len(values), oriented_delta=float(values.mean()), ci_low=lo, ci_high=hi,
                       wilcoxon_p_uncorrected=p, interpretation="negative means degradation from matched baseline")
            rows.append(row)
    return pd.DataFrame(rows)


def plot_rq1(summary: pd.DataFrame, output: Path) -> None:
    if summary.empty or "method" not in summary.columns:
        return
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.2), dpi=220)
    for ax, metric, label in zip(axes, ("edge_f1", "clip_image_similarity"), ("Edge F1", "CLIP-I")):
        for method, colour in (("controlnet_sd15", "#2E6F95"), ("t2i_adapter", "#D97732")):
            for operation, marker in (("regional_deletion", "o"), ("fragmentation", "s"), ("distortion", "^")):
                rows = summary[(summary.method == method) & (summary.perturbation == operation)].sort_values("severity")
                ax.plot(rows.severity, rows[f"{metric}_mean"], color=colour, marker=marker,
                        linestyle="-" if method == "controlnet_sd15" else "--",
                        label=f"{method.replace('_sd15','')} / {operation.replace('_',' ')}")
        ax.set(xlabel="Intervention severity", ylabel=label)
        ax.grid(alpha=.25)
    axes[1].legend(fontsize=6, frameon=False, ncol=2)
    fig.suptitle("RQ1: performance under factorised sketch abstraction")
    fig.tight_layout()
    fig.savefig(output, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def plot_rq2(summary: pd.DataFrame, output: Path) -> None:
    if summary.empty or "method" not in summary.columns:
        return
    fig, axes = plt.subplots(1, 2, figsize=(9.5, 4), dpi=220)
    for ax, metric, label in zip(axes, ("edge_f1", "clip_image_similarity"), ("Edge F1", "CLIP-I")):
        for (method, prompt_type), rows in summary.groupby(["method", "prompt_type"]):
            rows = rows.sort_values("strength")
            ax.plot(rows.strength, rows[f"{metric}_mean"], marker="o", label=f"{method} / {prompt_type}")
        ax.set(xlabel="Conditioning strength", ylabel=label)
        ax.grid(alpha=.25)
    axes[1].legend(fontsize=7, frameon=False)
    fig.suptitle("RQ2: conditioning-strength response")
    fig.tight_layout()
    fig.savefig(output, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--metrics", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    frame = pd.read_csv(args.metrics)
    frame = frame[frame.status == "ok"].copy()
    args.output.mkdir(parents=True, exist_ok=True)

    rq1 = frame[frame.suite == "abstraction"]
    rq1_summary = aggregate(rq1, ["method", "perturbation", "severity"])
    rq1_summary.to_csv(args.output / "rq1_abstraction_summary.csv", index=False)
    baseline_generic = frame[(frame.suite == "strength") & (frame.prompt_type == "generic") & (frame.strength == 1.0)]
    if not rq1.empty and not baseline_generic.empty:
        paired_delta(frame, rq1, baseline_generic, ["method", "perturbation", "severity"]).to_csv(
            args.output / "rq1_paired_deltas.csv", index=False
        )

    rq2 = frame[frame.suite == "strength"]
    rq2_summary = aggregate(rq2, ["method", "prompt_type", "strength"])
    rq2_summary.to_csv(args.output / "rq2_strength_summary.csv", index=False)
    causal = frame[frame.suite.isin(["causal", "strength"]) & frame.relation.isin(["matched", "shuffled", "absent"])]
    causal = causal[(causal.suite == "causal") | (causal.strength == 1.0)]
    aggregate(causal, ["method", "prompt_type", "relation"]).to_csv(args.output / "rq2_causal_summary.csv", index=False)

    rq3 = frame[((frame.suite == "strength") & (frame.strength == 1.0)) | (frame.suite == "prompt")]
    rq3_summary = aggregate(rq3, ["method", "prompt_type"])
    rq3_summary.to_csv(args.output / "rq3_prompt_summary.csv", index=False)
    conflict = frame[frame.prompt_type == "conflicting"].copy()
    if "clip_generation_prompt_score" in conflict:
        conflict["prompt_override_margin"] = (
            pd.to_numeric(conflict["clip_generation_prompt_score"], errors="coerce")
            - pd.to_numeric(conflict["clip_score"], errors="coerce")
        )
        conflict.groupby("method", as_index=False).agg(
            n=("prompt_override_margin", "count"),
            correct_target_clip_mean=("clip_score", "mean"),
            conflicting_target_clip_mean=("clip_generation_prompt_score", "mean"),
            prompt_override_margin_mean=("prompt_override_margin", "mean"),
        ).to_csv(args.output / "rq3_prompt_override.csv", index=False)

    plot_rq1(rq1_summary, args.output / "figure_rq1_abstraction.png")
    plot_rq2(rq2_summary, args.output / "figure_rq2_strength.png")
    print(f"Research-question analysis written to {args.output}")


if __name__ == "__main__":
    main()
