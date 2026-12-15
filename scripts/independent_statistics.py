"""Paired, independent-unit inference for repeated diffusion outputs."""

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon


def bootstrap_mean(values, seed=2026, repetitions=5000):
    values = np.asarray(values, dtype=float)
    values = values[np.isfinite(values)]
    if not len(values):
        return np.nan, np.nan
    rng = np.random.default_rng(seed)
    draws = np.empty(repetitions)
    for start in range(0, repetitions, 250):
        count = min(250, repetitions - start)
        draws[start:start + count] = rng.choice(values, (count, len(values))).mean(axis=1)
    return tuple(np.quantile(draws, [0.025, 0.975]))


def paired_inference(frame, unit="sketch", value="delta"):
    finite = frame[[unit, value]].copy()
    finite[value] = finite[value].replace([np.inf, -np.inf], np.nan)
    finite = finite.dropna(subset=[unit, value])
    effects = finite.groupby(unit, sort=True)[value].mean().to_numpy(dtype=float)
    low, high = bootstrap_mean(effects)
    p = 1.0 if len(effects) and np.all(effects == 0) else (
        float(wilcoxon(effects, alternative="two-sided", zero_method="wilcox").pvalue)
        if len(effects) else np.nan
    )
    return {"n_units": len(effects), "n_paired_outputs": len(finite),
            "n_nonfinite_pairs": len(frame) - len(finite), "unit": unit,
            "mean_effect": float(effects.mean()) if len(effects) else np.nan,
            "ci_low": low, "ci_high": high, "p_raw": p}


def holm(frame, families):
    frame = frame.copy()
    frame["p_holm"] = np.nan
    for _, group in frame.groupby(families, dropna=False):
        valid = group[group.p_raw.notna()].sort_values("p_raw", kind="stable")
        values = np.minimum(1, np.maximum.accumulate(
            valid.p_raw.to_numpy() * np.arange(len(valid), 0, -1)))
        frame.loc[valid.index, "p_holm"] = values
    return frame
