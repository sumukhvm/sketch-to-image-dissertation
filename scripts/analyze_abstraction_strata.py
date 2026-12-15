#!/usr/bin/env python3
"""Stratify completed comparison metrics by NMAP's input-only abstraction score."""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image
from scipy.stats import spearmanr


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "hybrid_training"))

from baseline_inference import BaselineZeroShotPipeline
from nmap_hybrid.features import build_feature_stack


METRICS = {
    "edge_f1": 1.0,
    "chamfer_px": -1.0,
    "edge_ssim": 1.0,
    "clip_score": 1.0,
    "clip_image_similarity": 1.0,
    "lpips_vs_ground_truth": -1.0,
    "paired_ssim": 1.0,
    "paired_psnr": 1.0,
}


def abstraction_score(path):
    image = Image.open(path).convert("RGB")
    condition = BaselineZeroShotPipeline.prepare_condition(image).convert("L")
    sketch = np.asarray(condition, dtype=np.float32) / 255.0
    _, score = build_feature_stack(sketch)
    return float(score)


def bootstrap_ci(values, samples=5000, seed=2026):
    values = np.asarray(values, dtype=np.float64)
    values = values[np.isfinite(values)]
    if not len(values):
        return np.nan, np.nan
    rng = np.random.default_rng(seed)
    indices = rng.integers(0, len(values), size=(samples, len(values)))
    estimates = values[indices].mean(axis=1)
    return tuple(np.quantile(estimates, [0.025, 0.975]))


def write_csv(path, rows):
    if not rows:
        return
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--metrics", required=True)
    parser.add_argument("--sketch-dir", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--reference", default="proposed_nmap_stage_b")
    parser.add_argument("--bootstrap-samples", type=int, default=5000)
    args = parser.parse_args()

    sketch_paths = sorted(Path(args.sketch_dir).glob("*.png"))
    scores = pd.DataFrame({
        "sketch": [path.stem for path in sketch_paths],
        "abstraction_score": [abstraction_score(path) for path in sketch_paths],
    }).sort_values(["abstraction_score", "sketch"]).reset_index(drop=True)
    scores["abstraction_stratum"] = pd.qcut(
        scores["abstraction_score"].rank(method="first"),
        q=3,
        labels=["low", "medium", "high"],
    ).astype(str)

    metrics = pd.read_csv(args.metrics)
    metrics = metrics.merge(scores, on="sketch", how="left", validate="many_to_one")
    if metrics["abstraction_score"].isna().any():
        missing = sorted(metrics.loc[metrics["abstraction_score"].isna(), "sketch"].unique())
        raise ValueError(f"Missing abstraction scores for {missing[:5]}")
    ok = metrics[metrics["status"] == "ok"].copy()

    aggregate_rows = []
    for keys, group in ok.groupby(
        ["method", "condition_mode", "abstraction_stratum"], sort=True
    ):
        row = dict(zip(("method", "condition_mode", "abstraction_stratum"), keys))
        row["n"] = len(group)
        row["n_sketches"] = group["sketch"].nunique()
        row["abstraction_mean"] = float(group["abstraction_score"].mean())
        for metric in METRICS:
            values = pd.to_numeric(group[metric], errors="coerce").dropna().to_numpy()
            low, high = bootstrap_ci(values, args.bootstrap_samples)
            row[f"{metric}_mean"] = float(np.mean(values)) if len(values) else ""
            row[f"{metric}_ci_low"] = low if np.isfinite(low) else ""
            row[f"{metric}_ci_high"] = high if np.isfinite(high) else ""
        aggregate_rows.append(row)

    paired_rows = []
    correlations = []
    reference = ok[ok["method"] == args.reference]
    comparisons = sorted(set(ok["method"]) - {args.reference})
    pair_keys = ["sketch", "condition_mode", "seed"]
    for comparison in comparisons:
        other = ok[ok["method"] == comparison]
        merged = reference.merge(
            other,
            on=pair_keys,
            suffixes=("_reference", "_comparison"),
            validate="one_to_one",
        )
        for condition in sorted(merged["condition_mode"].unique()):
            condition_rows = merged[merged["condition_mode"] == condition]
            for metric, direction in METRICS.items():
                ref = pd.to_numeric(condition_rows[f"{metric}_reference"], errors="coerce")
                cmp = pd.to_numeric(condition_rows[f"{metric}_comparison"], errors="coerce")
                oriented = direction * (ref - cmp)
                valid = ref.notna() & cmp.notna()
                correlation_input = pd.DataFrame({
                    "sketch": condition_rows.loc[valid, "sketch"],
                    "abstraction": condition_rows.loc[
                        valid, "abstraction_score_reference"
                    ],
                    "delta": oriented.loc[valid],
                }).groupby("sketch", as_index=False).mean(numeric_only=True)
                rho, p_value = spearmanr(
                    correlation_input["abstraction"], correlation_input["delta"]
                )
                correlations.append({
                    "reference_method": args.reference,
                    "comparison_method": comparison,
                    "condition_mode": condition,
                    "metric": metric,
                    "n_sketches": len(correlation_input),
                    "spearman_rho": float(rho),
                    "spearman_p": float(p_value),
                    "positive_delta_favours_reference": True,
                })
                for stratum in ("low", "medium", "high"):
                    mask = valid & (
                        condition_rows["abstraction_stratum_reference"] == stratum
                    )
                    deltas = oriented.loc[mask].to_numpy()
                    low, high = bootstrap_ci(deltas, args.bootstrap_samples)
                    paired_rows.append({
                        "reference_method": args.reference,
                        "comparison_method": comparison,
                        "condition_mode": condition,
                        "abstraction_stratum": stratum,
                        "metric": metric,
                        "n_pairs": len(deltas),
                        "oriented_mean_delta": float(np.mean(deltas)) if len(deltas) else "",
                        "ci_low": low if np.isfinite(low) else "",
                        "ci_high": high if np.isfinite(high) else "",
                        "reference_win_rate": float(np.mean(deltas > 0)) if len(deltas) else "",
                    })

    output = Path(args.output_dir)
    output.mkdir(parents=True, exist_ok=True)
    scores.to_csv(output / "abstraction_scores.csv", index=False)
    write_csv(output / "stratified_aggregate.csv", aggregate_rows)
    write_csv(output / "stratified_paired_deltas.csv", paired_rows)
    write_csv(output / "abstraction_delta_correlations.csv", correlations)
    metrics.to_csv(output / "per_image_metrics_with_abstraction.csv", index=False)

    compact_metrics = ("edge_f1", "chamfer_px", "clip_score", "clip_image_similarity")
    lines = [
        "# Abstraction-Stratified FS-COCO Analysis",
        "",
        "Positive paired deltas favour trained NMAP; Chamfer and LPIPS are sign-corrected.",
        "Strata are equal-sized tertiles computed only from sketch pixels.",
        "",
    ]
    for condition in sorted(ok["condition_mode"].unique()):
        lines.extend([f"## {condition}", ""])
        for metric in compact_metrics:
            lines.extend([
                f"### {metric}",
                "",
                "| Comparison | Low | Medium | High | Spearman rho |",
                "|---|---:|---:|---:|---:|",
            ])
            for comparison in comparisons:
                selected = [
                    row for row in paired_rows
                    if row["comparison_method"] == comparison
                    and row["condition_mode"] == condition
                    and row["metric"] == metric
                ]
                selected_by_stratum = {
                    row["abstraction_stratum"]: row for row in selected
                }
                correlation = next(
                    row for row in correlations
                    if row["comparison_method"] == comparison
                    and row["condition_mode"] == condition
                    and row["metric"] == metric
                )
                values = [
                    selected_by_stratum[name]["oriented_mean_delta"]
                    for name in ("low", "medium", "high")
                ]
                lines.append(
                    f"| {comparison} | {values[0]:.4f} | {values[1]:.4f} | "
                    f"{values[2]:.4f} | {correlation['spearman_rho']:.4f} |"
                )
            lines.append("")
    (output / "abstraction_stratified_report.md").write_text(
        "\n".join(lines) + "\n", encoding="utf-8"
    )
    (output / "analysis_manifest.json").write_text(json.dumps({
        "metrics": str(Path(args.metrics).resolve()),
        "sketch_dir": str(Path(args.sketch_dir).resolve()),
        "reference_method": args.reference,
        "sketches": len(scores),
        "rows": len(metrics),
        "stratum_counts": scores["abstraction_stratum"].value_counts().to_dict(),
    }, indent=2), encoding="utf-8")
    print(output / "abstraction_stratified_report.md")


if __name__ == "__main__":
    main()
