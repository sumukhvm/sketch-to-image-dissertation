"""Analyse the final ablation suite with paired, sample-level uncertainty."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd


METRICS = ("clip_image_similarity", "clip_score", "edge_f1", "weighted_edge_f1",
           "chamfer_px", "lpips_vs_ground_truth")


def numeric(frame: pd.DataFrame) -> pd.DataFrame:
    for column in METRICS + ("clip_generation_prompt_score", "retention", "seed_base"):
        if column in frame:
            frame[column] = pd.to_numeric(frame[column], errors="coerce")
    return frame


def bootstrap(values: np.ndarray, seed: int = 2026, repetitions: int = 10000) -> tuple[float, float]:
    values = values[np.isfinite(values)]
    if not len(values):
        return np.nan, np.nan
    rng = np.random.default_rng(seed)
    means = np.empty(repetitions)
    for index in range(repetitions):
        means[index] = rng.choice(values, size=len(values), replace=True).mean()
    return tuple(float(v) for v in np.quantile(means, [0.025, 0.975]))


def summarise(frame: pd.DataFrame, groups: list[str], output: Path) -> pd.DataFrame:
    rows = []
    for keys, part in frame.groupby(groups, dropna=False):
        keys = keys if isinstance(keys, tuple) else (keys,)
        row = dict(zip(groups, keys))
        row["n"] = int(part["sketch"].nunique())
        row["generations"] = len(part)
        for metric in METRICS:
            values = part[metric].dropna().to_numpy(dtype=float)
            row[f"{metric}_mean"] = float(values.mean()) if len(values) else np.nan
            row[f"{metric}_std"] = float(values.std(ddof=1)) if len(values) > 1 else np.nan
        rows.append(row)
    result = pd.DataFrame(rows)
    result.to_csv(output, index=False)
    return result


def paired_delta(frame: pd.DataFrame, family: str, treatment: str, reference: str,
                 metric: str, output: Path) -> pd.DataFrame:
    part = frame[frame["family"] == family]
    table = part.pivot_table(index=["method", "sketch", "seed_base"], columns="variant", values=metric)
    if treatment not in table or reference not in table:
        pd.DataFrame().to_csv(output, index=False)
        return pd.DataFrame()
    table["delta"] = table[treatment] - table[reference]
    rows = []
    for method, values in table.groupby(level="method"):
        deltas = values["delta"].dropna().to_numpy(dtype=float)
        low, high = bootstrap(deltas)
        rows.append({"method": method, "family": family, "treatment": treatment, "reference": reference,
                     "metric": metric, "n": len(deltas), "mean_delta": float(deltas.mean()),
                     "ci95_low": low, "ci95_high": high})
    result = pd.DataFrame(rows)
    result.to_csv(output, index=False)
    return result


def seed_stability(frame: pd.DataFrame, output: Path) -> pd.DataFrame:
    part = frame[frame["family"] == "seed"]
    rows = []
    for (method, variant, prompt_type), group in part.groupby(["method", "variant", "prompt_type"]):
        for metric in ("clip_image_similarity", "edge_f1", "lpips_vs_ground_truth"):
            table = group.pivot_table(index="sketch", columns="seed_base", values=metric)
            per_sample_sd = table.std(axis=1, ddof=1).dropna().to_numpy(dtype=float)
            low, high = bootstrap(per_sample_sd)
            rows.append({"method": method, "variant": variant, "prompt_type": prompt_type, "metric": metric,
                         "n": len(per_sample_sd), "mean_within_sample_seed_sd": float(per_sample_sd.mean()),
                         "ci95_low": low, "ci95_high": high})
    result = pd.DataFrame(rows)
    result.to_csv(output, index=False)
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--metrics", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    frame = numeric(pd.read_csv(args.metrics))
    frame = frame[frame["status"] == "ok"].copy()
    summaries = {}
    for family in ("seed", "structure", "nuisance", "stroke", "composition", "checkpoint"):
        part = frame[frame["family"] == family]
        if part.empty:
            continue
        groups = [column for column in ("method", "variant", "prompt_type", "retention", "policy")
                  if column in part and (column in ("method", "variant", "prompt_type") or part[column].notna().any())]
        summaries[family] = len(summarise(part, groups, args.output / f"{family}_summary.csv"))
    seed_stability(frame, args.output / "seed_stability.csv")
    paired_delta(frame, "structure", "internal_detail", "coarse_outer", "clip_image_similarity",
                 args.output / "structure_paired_delta.csv")
    composition = frame[frame["family"] == "composition"].copy()
    if not composition.empty:
        composition["prompt_override_margin"] = composition["clip_generation_prompt_score"] - composition["clip_score"]
        composition.to_csv(args.output / "composition_case_scores.csv", index=False)
    (args.output / "analysis_manifest.json").write_text(json.dumps({
        "status": "complete", "metric_rows": len(frame), "summary_rows": summaries,
        "bootstrap_repetitions": 10000, "unit_of_pairing": "sample and diffusion seed"
    }, indent=2), encoding="utf-8")
    print(json.dumps({"status": "complete", "rows": len(frame), "families": summaries}, indent=2))


if __name__ == "__main__":
    main()
