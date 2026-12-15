"""Run paired statistical tests for the FS-COCO10 failure-characterisation study.

The script keeps the experimental units paired by sketch, method and seed. It
reports two-sided Wilcoxon signed-rank tests and applies Holm correction within
the causal, abstraction-endpoint and convention-test families. Bootstrap
intervals are retained because they communicate effect uncertainty in the
original metric units more clearly than p-values alone.
"""

from __future__ import annotations

import argparse
import csv
import math
from pathlib import Path

import numpy as np
from scipy.stats import wilcoxon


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


def median(values: list[float]):
    return float(np.median(values)) if values else ""


def bootstrap_ci(values: list[float], seed: int, samples: int = 4000):
    if not values:
        return "", ""
    if len(values) == 1:
        return float(values[0]), float(values[0])
    rng = np.random.default_rng(seed)
    draws = rng.choice(np.asarray(values), size=(samples, len(values)), replace=True).mean(axis=1)
    return float(np.quantile(draws, 0.025)), float(np.quantile(draws, 0.975))


def oriented_delta(reference: float, comparison: float, metric: str) -> float:
    """Positive means the reference condition is better."""
    return reference - comparison if HIGHER_IS_BETTER[metric] else comparison - reference


def holm_adjust(rows: list[dict], p_key: str = "p_raw") -> None:
    valid = [(index, float(row[p_key])) for index, row in enumerate(rows) if row.get(p_key, "") != ""]
    ordered = sorted(valid, key=lambda item: item[1])
    previous = 0.0
    total = len(ordered)
    adjusted = {}
    for rank, (index, p_value) in enumerate(ordered):
        corrected = min(1.0, max(previous, (total - rank) * p_value))
        adjusted[index] = corrected
        previous = corrected
    for index, row in enumerate(rows):
        row["p_holm"] = adjusted.get(index, "")


def test_effects(
    effects: list[float],
    *,
    family: str,
    method: str,
    comparison: str,
    metric: str,
    seed: int,
    direction: str,
) -> dict:
    if effects:
        try:
            statistic, p_value = wilcoxon(effects, alternative="two-sided", zero_method="wilcox")
            statistic = float(statistic)
            p_value = float(p_value)
        except ValueError:
            statistic, p_value = "", ""
    else:
        statistic, p_value = "", ""
    low, high = bootstrap_ci(effects, seed)
    return {
        "family": family,
        "method": method,
        "comparison": comparison,
        "metric": metric,
        "n_pairs": len(effects),
        "mean_oriented_effect": mean(effects),
        "median_oriented_effect": median(effects),
        "ci_low": low,
        "ci_high": high,
        "wilcoxon_statistic": statistic,
        "p_raw": p_value,
        "p_holm": "",
        "direction": direction,
    }


def causal_tests(rows: list[dict]) -> list[dict]:
    ok = [row for row in rows if row.get("status") == "ok"]
    index = {(row.get("method"), row.get("sketch"), row.get("seed"), row.get("relation")): row for row in ok}
    results = []
    methods = sorted({row.get("method") for row in ok})
    sketches = sorted({row.get("sketch") for row in ok})
    for method in methods:
        for relation in ("shuffled", "absent"):
            for metric in METRICS:
                effects = []
                for sketch in sketches:
                    seed_effects = []
                    seeds = sorted({row.get("seed") for row in ok if row.get("method") == method and row.get("sketch") == sketch})
                    for seed in seeds:
                        matched = index.get((method, sketch, seed, "matched"))
                        altered = index.get((method, sketch, seed, relation))
                        reference = number(matched or {}, metric)
                        comparison = number(altered or {}, metric)
                        if reference is not None and comparison is not None:
                            seed_effects.append(oriented_delta(reference, comparison, metric))
                    if seed_effects:
                        effects.append(float(np.mean(seed_effects)))
                results.append(test_effects(
                    effects,
                    family="causal",
                    method=method,
                    comparison=f"matched_minus_{relation}",
                    metric=metric,
                    seed=4200 + len(results),
                    direction="positive means the matched condition is better",
                ))
    holm_adjust(results)
    return results


def abstraction_tests(rows: list[dict]) -> list[dict]:
    ok = [row for row in rows if row.get("status") == "ok"]
    index = {(row.get("method"), row.get("sketch"), row.get("perturbation"), str(row.get("severity"))): row for row in ok}
    results = []
    methods = sorted({row.get("method") for row in ok})
    sketches = sorted({row.get("sketch") for row in ok})
    perturbations = ("regional_deletion", "fragmentation", "distortion")
    for method in methods:
        for perturbation in perturbations:
            for metric in METRICS:
                effects = []
                for sketch in sketches:
                    base = index.get((method, sketch, perturbation, "0.0"))
                    current = index.get((method, sketch, perturbation, "1.0"))
                    reference = number(base or {}, metric)
                    comparison = number(current or {}, metric)
                    if reference is not None and comparison is not None:
                        effects.append(oriented_delta(reference, comparison, metric))
                results.append(test_effects(
                    effects,
                    family="abstraction_endpoint",
                    method=method,
                    comparison=f"severity_0_minus_{perturbation}_severity_1",
                    metric=metric,
                    seed=6200 + len(results),
                    direction="positive means severity 1 is worse than severity 0",
                ))
    holm_adjust(results)
    return results


def convention_tests(rows: list[dict]) -> list[dict]:
    ok = [row for row in rows if row.get("status") == "ok"]
    index = {(row.get("method"), row.get("sketch"), row.get("preprocessing")): row for row in ok}
    results = []
    methods = sorted({row.get("method") for row in ok})
    sketches = sorted({row.get("sketch") for row in ok})
    for method in methods:
        for convention in ("inverted", "thin", "thick", "antialiased"):
            for metric in METRICS:
                effects = []
                for sketch in sketches:
                    canonical = index.get((method, sketch, "canonical"))
                    altered = index.get((method, sketch, convention))
                    reference = number(canonical or {}, metric)
                    comparison = number(altered or {}, metric)
                    if reference is not None and comparison is not None:
                        effects.append(oriented_delta(reference, comparison, metric))
                results.append(test_effects(
                    effects,
                    family="convention",
                    method=method,
                    comparison=f"canonical_minus_{convention}",
                    metric=metric,
                    seed=8200 + len(results),
                    direction="positive means the canonical convention is better",
                ))
    holm_adjust(results)
    return results


def write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        return
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def fmt(value, digits: int = 3) -> str:
    try:
        return f"{float(value):.{digits}f}"
    except (TypeError, ValueError):
        return "n/a"


def fmt_p(value) -> str:
    try:
        value = float(value)
    except (TypeError, ValueError):
        return "n/a"
    return f"{value:.2e}" if value < 0.001 else f"{value:.4f}"


def find(rows: list[dict], **filters) -> dict:
    return next((row for row in rows if all(row.get(key) == value for key, value in filters.items())), {})


def make_report(output: Path, causal: list[dict], abstraction: list[dict], convention: list[dict]) -> None:
    def effect(rows, **filters):
        row = find(rows, **filters)
        return f"{fmt(row.get('mean_oriented_effect'))} (95% CI {fmt(row.get('ci_low'))}, {fmt(row.get('ci_high'))}; p={fmt_p(row.get('p_raw'))}; Holm p={fmt_p(row.get('p_holm'))}; n={row.get('n_pairs', 'n/a')})"

    lines = [
        "# Statistical Analysis of the FS-COCO10 Baseline Gap Study",
        "",
        "This report adds paired inferential tests to the completed ControlNet-Scribble and T2I-Adapter study. The proposed method is intentionally excluded.",
        "",
        "## Why paired tests were used",
        "",
        "Each sketch is evaluated under multiple conditions. A paired comparison therefore holds the sketch identity, category, image target and random seed constant while changing one experimental factor. This is more informative than comparing independent means because the large variation between sketches is removed from the primary contrast.",
        "",
        "The Wilcoxon signed-rank test is used as a distribution-robust two-sided test of whether the paired oriented differences are centred at zero. It does not assume normally distributed metric values. Bootstrap confidence intervals remain the primary uncertainty summary because they show the magnitude in the original metric units.",
        "",
        "Holm correction is applied separately within each planned family: causal tests, abstraction endpoint tests and convention tests. The correction controls family-wise error while avoiding the overly conservative practice of treating every unrelated metric and question as one undifferentiated family.",
        "",
        "## Orientation of effects",
        "",
        "For edge-F1, Edge-SSIM, CLIP score, CLIP image similarity and paired SSIM, a positive effect means the reference condition has the higher score. For Chamfer distance and LPIPS, where lower is better, a positive effect means the comparison condition has the larger distance. Thus positive values consistently mean that the named reference condition is preferable.",
        "",
        "For abstraction endpoints, the reference is severity 0 and the comparison is severity 1. Positive values therefore mean that the most severe intervention is worse. For convention tests, the reference is canonical input and positive values mean the altered convention is worse.",
        "",
        "## Causal dependence",
        "",
        f"ControlNet matched versus absent: edge-F1 {effect(causal, method='controlnet_sd15', comparison='matched_minus_absent', metric='edge_f1')}; CLIP image similarity {effect(causal, method='controlnet_sd15', comparison='matched_minus_absent', metric='clip_image_similarity')}; Chamfer {effect(causal, method='controlnet_sd15', comparison='matched_minus_absent', metric='chamfer_px')}.",
        f"T2I-Adapter matched versus absent: edge-F1 {effect(causal, method='t2i_adapter', comparison='matched_minus_absent', metric='edge_f1')}; CLIP image similarity {effect(causal, method='t2i_adapter', comparison='matched_minus_absent', metric='clip_image_similarity')}; Chamfer {effect(causal, method='t2i_adapter', comparison='matched_minus_absent', metric='chamfer_px')}.",
        "",
        f"ControlNet matched versus shuffled: edge-F1 {effect(causal, method='controlnet_sd15', comparison='matched_minus_shuffled', metric='edge_f1')}; CLIP image similarity {effect(causal, method='controlnet_sd15', comparison='matched_minus_shuffled', metric='clip_image_similarity')}.",
        f"T2I-Adapter matched versus shuffled: edge-F1 {effect(causal, method='t2i_adapter', comparison='matched_minus_shuffled', metric='edge_f1')}; CLIP image similarity {effect(causal, method='t2i_adapter', comparison='matched_minus_shuffled', metric='clip_image_similarity')}.",
        "",
        "The inference is deliberately split. The positive semantic effects against absent conditions show that the spatial condition changes the generated image in a target-relevant direction. The negative edge-F1 effects against shuffled conditions show that local edge overlap is not a sufficient causal measure: a shuffled or denser condition can accidentally produce edges that score well while the output is less semantically aligned. The evidence supports condition use, but not dependable sketch-only identity preservation.",
        "",
        "## Abstraction endpoints",
        "",
        f"ControlNet regional deletion: edge-F1 {effect(abstraction, method='controlnet_sd15', comparison='severity_0_minus_regional_deletion_severity_1', metric='edge_f1')}; CLIP image similarity {effect(abstraction, method='controlnet_sd15', comparison='severity_0_minus_regional_deletion_severity_1', metric='clip_image_similarity')}; Chamfer {effect(abstraction, method='controlnet_sd15', comparison='severity_0_minus_regional_deletion_severity_1', metric='chamfer_px')}.",
        f"T2I-Adapter regional deletion: edge-F1 {effect(abstraction, method='t2i_adapter', comparison='severity_0_minus_regional_deletion_severity_1', metric='edge_f1')}; CLIP image similarity {effect(abstraction, method='t2i_adapter', comparison='severity_0_minus_regional_deletion_severity_1', metric='clip_image_similarity')}; Chamfer {effect(abstraction, method='t2i_adapter', comparison='severity_0_minus_regional_deletion_severity_1', metric='chamfer_px')}.",
        "",
        "Regional deletion is the clearest failure intervention because it removes coherent evidence rather than merely changing raster appearance. Fragmentation is harder to interpret: added local gaps can alter edge density and sometimes improve edge-based scores even when semantic similarity falls. This is why the dissertation should present edge metrics together with CLIP image similarity, Chamfer distance, qualitative grids and the intervention definition.",
        "",
        "## Input convention tests",
        "",
        f"The strongest convention result for T2I-Adapter is the inverted-input edge-F1 contrast {effect(convention, method='t2i_adapter', comparison='canonical_minus_inverted', metric='edge_f1')}. For ControlNet, the clearest edge-F1 contrast is the antialiased-input comparison {effect(convention, method='controlnet_sd15', comparison='canonical_minus_antialiased', metric='edge_f1')}.",
        "",
        "These results do not mean that inversion or antialiasing is intrinsically beneficial. They show that edge metrics react to polarity, stroke width and rasterisation in method-dependent ways. The fair-comparison choice is therefore to freeze the preprocessing convention, report it exactly, and avoid interpreting a single edge score as semantic faithfulness.",
        "",
        "## What the statistical evidence supports",
        "",
        "1. Both controllers use the supplied condition; removing it harms target-relevant semantic and geometric measures.",
        "2. Correct spatial conditioning is not equivalent to reliable sketch-only object identity. The shuffled-condition result is the key warning: semantic and geometric metrics can disagree.",
        "3. Coherent information loss is more damaging than simple raster perturbation, especially for regional deletion.",
        "4. Evaluation must be multi-metric and intervention-based. FID, CLIP score, edge overlap or LPIPS alone would each support an incomplete conclusion.",
        "5. The defensible research gap is not that ControlNet or T2I-Adapter never work; it is that they lack an explicit mechanism for deciding which abstract strokes are semantically reliable and how much spatial control to apply to each region.",
        "",
        "## What the evidence does not support",
        "",
        "The study does not prove that one baseline is universally superior, does not establish human preference, and does not validate a new proposed method. The human evaluation was cancelled and is reported as a limitation. The 100-sketch FS-COCO10 result is a controlled diagnostic, not evidence of performance on every sketch domain.",
        "",
        "## Reproducibility files",
        "",
        "- `causal_wilcoxon.csv`: all paired causal tests and Holm-adjusted p-values.",
        "- `abstraction_endpoint_wilcoxon.csv`: severity 0 versus severity 1 tests.",
        "- `convention_wilcoxon.csv`: canonical versus altered input tests.",
        "- `GAP_CHARACTERISATION_REPORT.md`: metric summary, experiment design and generated figures.",
        "- `research_question_experiment_protocol.md`: pre-specified protocol and scope boundaries.",
        "",
    ]
    (output / "DETAILED_STATISTICAL_REPORT.md").write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--causal-metrics", type=Path, required=True)
    parser.add_argument("--abstraction-metrics", type=Path, required=True)
    parser.add_argument("--convention-metrics", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    causal = causal_tests(read_rows(args.causal_metrics))
    abstraction = abstraction_tests(read_rows(args.abstraction_metrics))
    convention = convention_tests(read_rows(args.convention_metrics))
    write_csv(args.output / "causal_wilcoxon.csv", causal)
    write_csv(args.output / "abstraction_endpoint_wilcoxon.csv", abstraction)
    write_csv(args.output / "convention_wilcoxon.csv", convention)
    make_report(args.output, causal, abstraction, convention)
    print({
        "status": "complete",
        "causal_tests": len(causal),
        "abstraction_tests": len(abstraction),
        "convention_tests": len(convention),
        "output": str(args.output),
    })


if __name__ == "__main__":
    main()
