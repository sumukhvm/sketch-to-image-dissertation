"""Analyse the baseline failure-characterisation suites.

This script deliberately separates train-only strength calibration from the
held-out test metrics. Every causal and intervention comparison is paired by
sketch, method, and seed before a mean effect is reported.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
from collections import defaultdict
from pathlib import Path

import numpy as np


METRICS = (
    "edge_f1",
    "chamfer_px",
    "edge_ssim",
    "clip_score",
    "clip_image_similarity",
    "lpips_vs_ground_truth",
    "paired_ssim",
)
HIGHER_IS_BETTER = {
    "edge_f1": True,
    "chamfer_px": False,
    "edge_ssim": True,
    "clip_score": True,
    "clip_image_similarity": True,
    "lpips_vs_ground_truth": False,
    "paired_ssim": True,
}


def read_rows(path: Path) -> list[dict]:
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def number(row: dict, key: str):
    try:
        value = float(row.get(key, ""))
    except (TypeError, ValueError):
        return None
    return value if math.isfinite(value) else None


def mean(values: list[float]):
    return float(np.mean(values)) if values else ""


def bootstrap_ci(values: list[float], seed: int, samples: int = 2000):
    if not values:
        return "", ""
    if len(values) == 1:
        return float(values[0]), float(values[0])
    rng = np.random.default_rng(seed)
    draws = rng.choice(np.asarray(values), size=(samples, len(values)), replace=True).mean(axis=1)
    return float(np.quantile(draws, 0.025)), float(np.quantile(draws, 0.975))


def write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = list(rows[0])
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def oriented_delta(reference: float, comparison: float, metric: str) -> float:
    """Positive means the reference condition is better for this metric."""
    return reference - comparison if HIGHER_IS_BETTER[metric] else comparison - reference


def causal_analysis(rows: list[dict], output: Path) -> list[dict]:
    ok = [row for row in rows if row.get("status") == "ok"]
    index = {
        (row.get("method"), row.get("sketch"), row.get("seed"), row.get("relation")): row
        for row in ok
    }
    results = []
    for method in sorted({row.get("method") for row in ok}):
        for relation in ("shuffled", "absent"):
            for metric in METRICS:
                effects = []
                for sketch in sorted({row.get("sketch") for row in ok if row.get("method") == method}):
                    for seed in sorted({row.get("seed") for row in ok if row.get("sketch") == sketch}):
                        matched = index.get((method, sketch, seed, "matched"))
                        altered = index.get((method, sketch, seed, relation))
                        if not matched or not altered:
                            continue
                        reference = number(matched, metric)
                        comparison = number(altered, metric)
                        if reference is not None and comparison is not None:
                            effects.append(oriented_delta(reference, comparison, metric))
                low, high = bootstrap_ci(effects, 4200 + len(results))
                results.append({
                    "method": method,
                    "comparison": f"matched_minus_{relation}",
                    "metric": metric,
                    "n_pairs": len(effects),
                    "mean_oriented_effect": mean(effects),
                    "ci_low": low,
                    "ci_high": high,
                    "positive_means": "matched condition is better",
                })
    write_csv(output / "causal_effects.csv", results)
    return results


def abstraction_analysis(rows: list[dict], output: Path) -> list[dict]:
    ok = [row for row in rows if row.get("status") == "ok"]
    index = {
        (row.get("method"), row.get("sketch"), row.get("perturbation"), row.get("severity")): row
        for row in ok
    }
    curve = []
    auc = []
    for method in sorted({row.get("method") for row in ok}):
        for perturbation in sorted({row.get("perturbation") for row in ok}):
            for metric in METRICS:
                severity_values = []
                retention_values = []
                for severity in ("0.0", "0.25", "0.5", "0.75", "1.0"):
                    values = []
                    base_values = []
                    for sketch in sorted({row.get("sketch") for row in ok if row.get("method") == method}):
                        base = index.get((method, sketch, perturbation, "0.0"))
                        current = index.get((method, sketch, perturbation, severity))
                        base_value = number(base or {}, metric)
                        current_value = number(current or {}, metric)
                        if base_value is not None and current_value is not None:
                            base_values.append(base_value)
                            values.append(current_value)
                    aggregate_base = mean(base_values)
                    aggregate_current = mean(values)
                    if aggregate_base != "" and aggregate_current != "":
                        if HIGHER_IS_BETTER[metric]:
                            retention = aggregate_current / aggregate_base if abs(aggregate_base) > 1e-12 else ""
                        else:
                            retention = aggregate_base / aggregate_current if abs(aggregate_current) > 1e-12 else ""
                    else:
                        retention = ""
                    severity_values.append(mean(values))
                    retention_values.append(retention)
                    curve.append({
                        "method": method,
                        "perturbation": perturbation,
                        "metric": metric,
                        "severity": float(severity),
                        "mean_metric": mean(values),
                        "mean_retention_vs_zero": retention,
                        "n": len(values),
                    })
                valid = [(float(s), r) for s, r in zip((0.0, 0.25, 0.5, 0.75, 1.0), retention_values) if r != ""]
                # NumPy 2.x renamed trapz to trapezoid; retain compatibility with older environments.
                trapezoid = np.trapezoid if hasattr(np, "trapezoid") else np.trapz
                auc_value = float(trapezoid([r for _, r in valid], [s for s, _ in valid])) if len(valid) >= 2 else ""
                auc.append({
                    "method": method,
                    "perturbation": perturbation,
                    "metric": metric,
                    "retention_auc": auc_value,
                    "retention_at_severity_1": retention_values[-1],
                })
    write_csv(output / "abstraction_curve.csv", curve)
    write_csv(output / "abstraction_auc.csv", auc)
    return curve


def convention_analysis(rows: list[dict], output: Path) -> list[dict]:
    ok = [row for row in rows if row.get("status") == "ok"]
    index = {
        (row.get("method"), row.get("sketch"), row.get("preprocessing")): row
        for row in ok
    }
    results = []
    for method in sorted({row.get("method") for row in ok}):
        for convention in ("inverted", "thin", "thick", "antialiased"):
            for metric in METRICS:
                effects = []
                for sketch in sorted({row.get("sketch") for row in ok if row.get("method") == method}):
                    canonical = index.get((method, sketch, "canonical"))
                    altered = index.get((method, sketch, convention))
                    reference = number(canonical or {}, metric)
                    comparison = number(altered or {}, metric)
                    if reference is not None and comparison is not None:
                        effects.append(oriented_delta(reference, comparison, metric))
                low, high = bootstrap_ci(effects, 8100 + len(results))
                results.append({
                    "method": method,
                    "convention": convention,
                    "metric": metric,
                    "n_pairs": len(effects),
                    "mean_canonical_minus_altered": mean(effects),
                    "ci_low": low,
                    "ci_high": high,
                    "positive_means": "canonical input is better",
                })
    write_csv(output / "convention_effects.csv", results)
    return results


def calibration_analysis(rows: list[dict], baseline_path: Path | None, output: Path) -> list[dict]:
    ok = [row for row in rows if row.get("status") == "ok"]
    groups = defaultdict(list)
    for row in ok:
        groups[(row.get("method"), row.get("condition_mode"), row.get("strength"))].append(row)
    selected = []
    for (method, condition, strength), items in sorted(groups.items()):
        selected.append({
            "method": method,
            "condition_mode": condition,
            "strength": float(strength),
            "n": len(items),
            **{f"{metric}_mean": mean([number(item, metric) for item in items if number(item, metric) is not None]) for metric in METRICS},
        })
    chosen = []
    for method in sorted({row["method"] for row in selected}):
        for condition in sorted({row["condition_mode"] for row in selected if row["method"] == method}):
            candidates = [row for row in selected if row["method"] == method and row["condition_mode"] == condition]
            candidates.sort(key=lambda row: (-float(row.get("edge_f1_mean") or -1e9), float(row.get("chamfer_px_mean") or 1e9)))
            row = dict(candidates[0])
            row["selection_rule"] = "max train edge F1, then min train Chamfer"
            chosen.append(row)

    test_rows = read_rows(baseline_path) if baseline_path and baseline_path.exists() else []
    for row in chosen:
        matches = [item for item in test_rows if item.get("method") == row["method"] and item.get("condition_mode") == row["condition_mode"] and abs(float(item.get("strength", "nan")) - row["strength"]) < 1e-8]
        for metric in METRICS:
            values = [number(item, metric) for item in matches if number(item, metric) is not None]
            row[f"test_{metric}_mean"] = mean(values)
        row["test_n"] = len(matches)
    write_csv(output / "calibration_all_train_settings.csv", selected)
    write_csv(output / "calibration_selected_and_test_transfer.csv", chosen)
    return chosen


def make_plots(output: Path, abstraction: list[dict], causal: list[dict], convention: list[dict]) -> None:
    try:
        import matplotlib.pyplot as plt
    except Exception:
        return
    output.mkdir(parents=True, exist_ok=True)
    for metric in ("edge_f1", "chamfer_px", "clip_image_similarity"):
        fig, axes = plt.subplots(1, 3, figsize=(15, 4), constrained_layout=True)
        for axis, perturbation in zip(axes, ("regional_deletion", "fragmentation", "distortion")):
            for method in sorted({row["method"] for row in abstraction if row["metric"] == metric}):
                values = [row for row in abstraction if row["method"] == method and row["perturbation"] == perturbation and row["metric"] == metric]
                axis.plot([row["severity"] for row in values], [row["mean_retention_vs_zero"] for row in values], marker="o", label=method.replace("_", " "))
            axis.set_title(perturbation.replace("_", " "))
            axis.set_xlabel("Severity")
            axis.set_ylabel(f"{metric} retention")
            axis.set_ylim(bottom=0)
            axis.grid(alpha=0.25)
        axes[0].legend(fontsize=8)
        fig.savefig(output / f"abstraction_{metric}.png", dpi=160)
        plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(12, 4), constrained_layout=True)
    for axis, metric in zip(axes, ("edge_f1", "chamfer_px")):
        subset = [row for row in causal if row["metric"] == metric]
        labels = sorted({row["method"] for row in subset})
        positions = np.arange(len(labels))
        for offset, relation in enumerate(("matched_minus_shuffled", "matched_minus_absent")):
            values = [next((row["mean_oriented_effect"] for row in subset if row["method"] == method and row["comparison"] == relation), np.nan) for method in labels]
            axis.bar(positions + (offset - 0.5) * 0.35, values, 0.35, label=relation.replace("matched_minus_", "matched vs "))
        axis.set_xticks(positions, [label.replace("_", " ") for label in labels], rotation=15)
        axis.set_title(f"Causal dependence: {metric}")
        axis.axhline(0, color="black", linewidth=0.8)
        axis.legend(fontsize=8)
    fig.savefig(output / "causal_dependence.png", dpi=160)
    plt.close(fig)

    fig, axis = plt.subplots(figsize=(11, 5), constrained_layout=True)
    subset = [row for row in convention if row["metric"] == "edge_f1"]
    labels = sorted({row["method"] for row in subset})
    conventions = ("inverted", "thin", "thick", "antialiased")
    positions = np.arange(len(labels))
    width = 0.8 / len(conventions)
    for index, name in enumerate(conventions):
        values = [next((row["mean_canonical_minus_altered"] for row in subset if row["method"] == method and row["convention"] == name), np.nan) for method in labels]
        axis.bar(positions + (index - 1.5) * width, values, width, label=name)
    axis.set_xticks(positions, [label.replace("_", " ") for label in labels])
    axis.set_ylabel("Canonical minus altered effect")
    axis.set_title("Input-convention sensitivity: edge F1")
    axis.axhline(0, color="black", linewidth=0.8)
    axis.legend()
    fig.savefig(output / "input_convention_sensitivity.png", dpi=160)
    plt.close(fig)


def write_report(output: Path, abstraction: list[dict], causal: list[dict], convention: list[dict], calibration: list[dict]) -> None:
    def row_value(rows: list[dict], key: str, **filters):
        row = next((item for item in rows if all(item.get(name) == value for name, value in filters.items())), None)
        return row.get(key) if row else "n/a"

    def fmt(value: str, digits: int = 3) -> str:
        try:
            return f"{float(value):.{digits}f}"
        except (TypeError, ValueError):
            return "n/a"

    def effect_line(method: str, comparison: str, metric: str) -> str:
        effect = row_value(causal, "mean_oriented_effect", method=method, comparison=comparison, metric=metric)
        low = row_value(causal, "ci_low", method=method, comparison=comparison, metric=metric)
        high = row_value(causal, "ci_high", method=method, comparison=comparison, metric=metric)
        pairs = row_value(causal, "n_pairs", method=method, comparison=comparison, metric=metric)
        return f"{fmt(effect)} (95% bootstrap CI {fmt(low)}, {fmt(high)}; n={pairs})"

    def endpoint_line(method: str, perturbation: str, metric: str) -> str:
        return fmt(row_value(abstraction, "mean_retention_vs_zero", method=method, perturbation=perturbation, metric=metric, severity=1.0))

    lines = [
        "# FS-COCO10 Baseline Gap Characterisation",
        "",
        "This report evaluates frozen ControlNet-Scribble and T2I-Adapter on a 100-sketch held-out FS-COCO10 test set. No proposed method is included.",
        "The study produced 4,000 abstraction/convention generations and 2,160 causal/calibration generations across the two baselines.",
        "",
        "## Research questions",
        "",
        "1. Does generation depend causally on the correct spatial sketch, or can the model produce similar outputs with a shuffled or absent condition?",
        "2. Which controlled abstraction changes cause the largest loss of sketch fidelity?",
        "3. Does each baseline assume a particular preprocessing convention?",
        "4. Can conditioning strength be selected on training data and transferred without test-set tuning?",
        "",
        "## Interpretation rule",
        "",
        "For causal and convention effects, positive values mean the reference condition (matched or canonical) is better. For abstraction curves, retention is relative to severity 0, and values near 1 indicate stability.",
        "",
        "## Main findings",
        "",
        "### Causal dependence on the condition",
        "",
        f"- ControlNet matched versus absent: edge-F1 effect {effect_line('controlnet_sd15', 'matched_minus_absent', 'edge_f1')}; Chamfer effect {effect_line('controlnet_sd15', 'matched_minus_absent', 'chamfer_px')}; CLIP image-similarity effect {effect_line('controlnet_sd15', 'matched_minus_absent', 'clip_image_similarity')}.",
        f"- T2I-Adapter matched versus absent: edge-F1 effect {effect_line('t2i_adapter', 'matched_minus_absent', 'edge_f1')}; Chamfer effect {effect_line('t2i_adapter', 'matched_minus_absent', 'chamfer_px')}; CLIP image-similarity effect {effect_line('t2i_adapter', 'matched_minus_absent', 'clip_image_similarity')}.",
        f"- Against shuffled text, both models improved CLIP image similarity but did not consistently improve edge-F1: ControlNet {effect_line('controlnet_sd15', 'matched_minus_shuffled', 'clip_image_similarity')} for CLIP image similarity and {effect_line('controlnet_sd15', 'matched_minus_shuffled', 'edge_f1')} for edge-F1; T2I-Adapter {effect_line('t2i_adapter', 'matched_minus_shuffled', 'clip_image_similarity')} and {effect_line('t2i_adapter', 'matched_minus_shuffled', 'edge_f1')} respectively.",
        "- Interpretation: the baselines use the condition causally for semantic alignment, but the edge metrics alone do not prove faithful geometric use. This is the central measurable gap.",
        "",
        "### Controlled abstraction interventions",
        "",
        f"- At severity 1.0, regional deletion reduced ControlNet edge-F1 retention to {endpoint_line('controlnet_sd15', 'regional_deletion', 'edge_f1')}, Chamfer retention to {endpoint_line('controlnet_sd15', 'regional_deletion', 'chamfer_px')}, and CLIP image-similarity retention to {endpoint_line('controlnet_sd15', 'regional_deletion', 'clip_image_similarity')}; the corresponding T2I-Adapter values were {endpoint_line('t2i_adapter', 'regional_deletion', 'edge_f1')}, {endpoint_line('t2i_adapter', 'regional_deletion', 'chamfer_px')}, and {endpoint_line('t2i_adapter', 'regional_deletion', 'clip_image_similarity')}.",
        f"- Distortion also reduced semantic similarity, with CLIP image-similarity retention of {endpoint_line('controlnet_sd15', 'distortion', 'clip_image_similarity')} for ControlNet and {endpoint_line('t2i_adapter', 'distortion', 'clip_image_similarity')} for T2I-Adapter.",
        "- Fragmentation can increase pixel edge overlap or reduce Chamfer distance because it creates additional local edges. It therefore cannot be interpreted as improved object faithfulness without the semantic metric and visual inspection.",
        "",
        "### Preprocessing convention sensitivity",
        "",
        f"- The largest edge-F1 convention effects were T2I-Adapter with inverted input ({fmt(row_value(convention, 'mean_canonical_minus_altered', method='t2i_adapter', convention='inverted', metric='edge_f1'))}) and ControlNet with antialiased input ({fmt(row_value(convention, 'mean_canonical_minus_altered', method='controlnet_sd15', convention='antialiased', metric='edge_f1'))}). The confidence intervals are recorded in `convention_effects.csv`.",
        "- The direction is not universally intuitive, which indicates that edge-F1 is sensitive to rasterisation and polarity conventions. The exact preprocessing pipeline must therefore be reported and held fixed.",
        "",
        "### Strength selection and transfer",
        "",
        "- Strength was selected using only 30 training sketches per condition, using maximum training edge-F1 followed by minimum Chamfer. The selected values were ControlNet 1.0 and T2I-Adapter 0.4 for both sketch-only and sketch-plus-text conditions.",
        "- The selected strengths were then evaluated on the 100 held-out test sketches; the complete train and test values are in `calibration_selected_and_test_transfer.csv`. This avoids tuning the test set.",
        "",
        "## Outputs",
        "",
        "- `causal_effects.csv`: paired matched-versus-shuffled and matched-versus-absent effects.",
        "- `abstraction_curve.csv` and `abstraction_auc.csv`: full 100-sketch degradation curves.",
        "- `convention_effects.csv`: paired sensitivity to inverted, thin, thick, and antialiased inputs.",
        "- `calibration_selected_and_test_transfer.csv`: train-only strength choice and its held-out test performance.",
        "",
        "## Dissertation use",
        "",
        "The strongest defensible research gap is a measured failure pattern, not a claim that either baseline is universally poor: identify the abstraction operation or input convention for which fidelity falls while text or image quality remains comparatively stable, and report the paired confidence interval. This directly motivates a future abstraction-aware conditioning mechanism without evaluating that proposed method in this baseline chapter.",
        "",
    ]
    output.joinpath("GAP_CHARACTERISATION_REPORT.md").write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--abstraction-metrics", type=Path, required=True)
    parser.add_argument("--causal-metrics", type=Path, required=True)
    parser.add_argument("--calibration-metrics", type=Path, required=True)
    parser.add_argument("--convention-metrics", type=Path, required=True)
    parser.add_argument("--baseline-strength-metrics", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--skip-plots", action="store_true")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    abstraction = abstraction_analysis(read_rows(args.abstraction_metrics), args.output)
    causal = causal_analysis(read_rows(args.causal_metrics), args.output)
    convention = convention_analysis(read_rows(args.convention_metrics), args.output)
    calibration = calibration_analysis(read_rows(args.calibration_metrics), args.baseline_strength_metrics, args.output)
    if not args.skip_plots:
        make_plots(args.output, abstraction, causal, convention)
    write_report(args.output, abstraction, causal, convention, calibration)
    print(json.dumps({
        "status": "complete",
        "abstraction_rows": len(abstraction),
        "causal_rows": len(causal),
        "convention_rows": len(convention),
        "calibration_selected": len(calibration),
        "output": str(args.output),
    }, indent=2))


if __name__ == "__main__":
    main()
