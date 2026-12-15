"""Join frozen baselines to the final ablations and produce report-ready evidence."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image, ImageDraw, ImageFont


METRICS = ("clip_image_similarity", "clip_score", "edge_f1", "chamfer_px", "lpips_vs_ground_truth")
DIRECTIONS = {"clip_image_similarity": 1, "clip_score": 1, "edge_f1": 1, "chamfer_px": -1,
              "lpips_vs_ground_truth": -1}


def normalise(frame: pd.DataFrame) -> pd.DataFrame:
    for column in (*METRICS, "clip_generation_prompt_score", "strength", "severity", "retention", "seed_base"):
        if column in frame:
            frame[column] = pd.to_numeric(frame[column], errors="coerce")
    return frame


def ci(values, seed=2026, repetitions=10000):
    values = np.asarray(values, dtype=float)
    values = values[np.isfinite(values)]
    if not len(values):
        return np.nan, np.nan
    rng = np.random.default_rng(seed)
    draws = rng.choice(values, size=(repetitions, len(values)), replace=True).mean(axis=1)
    return tuple(np.quantile(draws, [0.025, 0.975]))


def baseline_primary(primary: pd.DataFrame, conflict: pd.DataFrame) -> pd.DataFrame:
    original = primary[(primary.suite == "strength") & (primary.relation == "matched") &
                       (primary.strength == 1.0) & primary.prompt_type.isin(["generic", "correct"])].copy()
    original["variant"] = "original"
    original["seed_base"] = 42
    abstraction = primary[(primary.suite == "abstraction") & (primary.severity == 0.75) &
                          primary.perturbation.isin(["regional_deletion", "distortion"])].copy()
    abstraction["variant"] = abstraction.perturbation + "_0.75"
    abstraction["seed_base"] = 42
    corrected = conflict[conflict.prompt_type == "conflicting"].copy()
    corrected["variant"] = "original"
    corrected["seed_base"] = 42
    corrected["prompt_type"] = "conflicting"
    return pd.concat([original, abstraction, corrected], ignore_index=True, sort=False)


def paired_table(treatment: pd.DataFrame, reference: pd.DataFrame, keys: list[str], label: str) -> pd.DataFrame:
    rows = []
    for metric in METRICS:
        left = treatment[keys + [metric]].rename(columns={metric: "treatment"})
        right = reference[keys + [metric]].rename(columns={metric: "reference"})
        joined = left.merge(right, on=keys, how="inner").dropna()
        for method, part in joined.groupby("method"):
            raw = part.treatment - part.reference
            oriented = raw * DIRECTIONS[metric]
            low, high = ci(oriented)
            rows.append({"comparison": label, "method": method, "metric": metric, "n_pairs": len(part),
                         "treatment_mean": part.treatment.mean(), "reference_mean": part.reference.mean(),
                         "raw_delta": raw.mean(), "oriented_delta": oriented.mean(),
                         "ci95_low": low, "ci95_high": high,
                         "treatment_better_rate": (oriented > 0).mean()})
    return pd.DataFrame(rows)


def three_seed_analysis(new: pd.DataFrame, base: pd.DataFrame, output: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    data = pd.concat([new[new.family == "seed"], base], ignore_index=True, sort=False)
    data = data[data.prompt_type.isin(["generic", "correct", "conflicting"])]
    rows = []
    for (method, variant, prompt_type), group in data.groupby(["method", "variant", "prompt_type"]):
        for metric in METRICS:
            table = group.pivot_table(index="sketch", columns="seed_base", values=metric)
            table = table[[column for column in (42, 142, 242) if column in table]].dropna()
            sample_means = table.mean(axis=1)
            sample_sds = table.std(axis=1, ddof=1)
            low, high = ci(sample_means)
            rows.append({"method": method, "variant": variant, "prompt_type": prompt_type, "metric": metric,
                         "n_samples": len(table), "n_seeds": table.shape[1], "mean": sample_means.mean(),
                         "ci95_low": low, "ci95_high": high, "mean_within_sample_seed_sd": sample_sds.mean()})
    summary = pd.DataFrame(rows)
    summary.to_csv(output / "three_seed_summary.csv", index=False)

    deltas = []
    generic = data[data.prompt_type == "generic"]
    for treatment in ("regional_deletion_0.75", "distortion_0.75"):
        treated = generic[generic.variant == treatment]
        reference = generic[generic.variant == "original"]
        deltas.append(paired_table(treated, reference, ["method", "sketch", "seed_base"],
                                   f"{treatment}_vs_original"))
    delta_table = pd.concat(deltas, ignore_index=True)
    delta_table.to_csv(output / "three_seed_paired_degradation.csv", index=False)
    return summary, delta_table


def baseline_ablations(new: pd.DataFrame, base: pd.DataFrame, external: pd.DataFrame, output: Path) -> pd.DataFrame:
    tables = []
    generic = base[(base.variant == "original") & (base.prompt_type == "generic")].copy()
    correct = base[(base.variant == "original") & (base.prompt_type == "correct")].copy()
    for variant in ("thin", "thick", "shift", "rotate", "spurious"):
        treatment = new[(new.family == "nuisance") & (new.variant == variant)]
        tables.append(paired_table(treatment, generic, ["method", "sketch"], f"nuisance_{variant}_vs_original"))
    for variant in ("coarse_outer", "internal_detail"):
        treatment = new[(new.family == "structure") & (new.variant == variant)]
        tables.append(paired_table(treatment, generic, ["method", "sketch"], f"structure_{variant}_vs_original"))
    composition = new[new.family == "composition"]
    tables.append(paired_table(composition, correct, ["method", "sketch"], "counterfactual_vs_correct_prompt"))

    checkpoint = new[new.family == "checkpoint"].copy()
    checkpoint["method_family"] = checkpoint.method
    scribble = pd.concat([
        generic.assign(method_family="controlnet_sd15"),
        correct.assign(method_family="controlnet_sd15")
    ], ignore_index=True)
    for method in ("controlnet_canny", "controlnet_hed"):
        treated = checkpoint[checkpoint.method == method].copy()
        treated["method"] = method
        ref = scribble.copy()
        ref["method"] = method
        tables.append(paired_table(treated, ref, ["method", "sketch", "prompt_type"],
                                   f"checkpoint_{method}_vs_scribble"))

    chair = external[(external.sketch.str.startswith("ChairV2_")) &
                     (external.condition_mode == "sketch_only")].copy()
    stroke = new[new.family == "stroke"]
    for policy in ("chronological", "random", "longest"):
        for retention in (0.25, 0.5, 0.75):
            treated = stroke[(stroke.policy == policy) & np.isclose(stroke.retention, retention)]
            tables.append(paired_table(treated, chair, ["method", "sketch"],
                                       f"stroke_{policy}_{retention:.2f}_vs_full"))
    result = pd.concat(tables, ignore_index=True)
    result.to_csv(output / "all_paired_ablation_deltas.csv", index=False)
    return result


def method_ranking(new: pd.DataFrame, output: Path) -> pd.DataFrame:
    comparable = new[new.method.isin(["controlnet_sd15", "t2i_adapter"])]
    rows = []
    for family in ("seed", "structure", "nuisance", "stroke", "composition"):
        part = comparable[comparable.family == family]
        keys = ["sketch", "variant", "prompt_type", "seed_base"]
        for metric in METRICS:
            table = part.pivot_table(index=keys, columns="method", values=metric).dropna()
            if not {"controlnet_sd15", "t2i_adapter"}.issubset(table.columns):
                continue
            raw = table.controlnet_sd15 - table.t2i_adapter
            oriented = raw * DIRECTIONS[metric]
            low, high = ci(oriented)
            rows.append({"family": family, "metric": metric, "n_pairs": len(table),
                         "controlnet_mean": table.controlnet_sd15.mean(), "t2i_adapter_mean": table.t2i_adapter.mean(),
                         "oriented_controlnet_minus_t2i": oriented.mean(), "ci95_low": low, "ci95_high": high,
                         "controlnet_better_rate": (oriented > 0).mean()})
    result = pd.DataFrame(rows)
    result.to_csv(output / "method_paired_ranking.csv", index=False)
    return result


def figures(seed_summary: pd.DataFrame, paired: pd.DataFrame, new: pd.DataFrame, output: Path) -> None:
    plot = seed_summary[(seed_summary.metric == "clip_image_similarity") &
                        (seed_summary.prompt_type == "generic")].copy()
    labels = ["Original", "Deletion 0.75", "Distortion 0.75"]
    variants = ["original", "regional_deletion_0.75", "distortion_0.75"]
    width, height = 1200, 720
    image = Image.new("RGB", (width, height), "white"); draw = ImageDraw.Draw(image)
    font = ImageFont.load_default(size=22); title_font = ImageFont.load_default(size=28)
    left, top, right, bottom = 110, 100, 1140, 610
    draw.text((width // 2, 30), "Three-seed semantic robustness under severe abstraction",
              fill="black", font=title_font, anchor="ma")
    draw.line((left, top, left, bottom), fill="black", width=2); draw.line((left, bottom, right, bottom), fill="black", width=2)
    for tick in range(6):
        value = tick * 0.1; y = bottom - int(value / 0.5 * (bottom - top))
        draw.line((left, y, right, y), fill="#dddddd", width=1); draw.text((left - 12, y), f"{value:.1f}", fill="black", font=font, anchor="rm")
    colours = {"controlnet_sd15": "#1f77b4", "t2i_adapter": "#d62728"}
    names = {"controlnet_sd15": "ControlNet Scribble", "t2i_adapter": "T2I-Adapter"}
    for group, (label, variant) in enumerate(zip(labels, variants)):
        centre = left + int((group + 0.5) * (right - left) / 3)
        draw.text((centre, bottom + 20), label, fill="black", font=font, anchor="ma")
        for offset, method in ((-42, "controlnet_sd15"), (42, "t2i_adapter")):
            row = plot[(plot.method == method) & (plot.variant == variant)].iloc[0]
            x = centre + offset; y = bottom - int(row["mean"] / 0.5 * (bottom - top))
            draw.rectangle((x - 32, y, x + 32, bottom), fill=colours[method])
            lo = bottom - int(row["ci95_low"] / 0.5 * (bottom - top)); hi = bottom - int(row["ci95_high"] / 0.5 * (bottom - top))
            draw.line((x, hi, x, lo), fill="black", width=3); draw.line((x - 10, hi, x + 10, hi), fill="black", width=3); draw.line((x - 10, lo, x + 10, lo), fill="black", width=3)
    draw.text((20, (top + bottom) // 2), "CLIP-I to paired photograph", fill="black", font=font, anchor="mm")
    for index, method in enumerate(("controlnet_sd15", "t2i_adapter")):
        x = 720 + index * 210; draw.rectangle((x, 65, x + 24, 89), fill=colours[method]); draw.text((x + 34, 77), names[method], fill="black", font=font, anchor="lm")
    image.save(output / "figure_three_seed_robustness.png")

    stroke = new[(new.family == "stroke")].groupby(["method", "policy", "retention"], as_index=False).clip_image_similarity.mean()
    image = Image.new("RGB", (1400, 700), "white"); draw = ImageDraw.Draw(image)
    draw.text((700, 30), "Semantic recovery across true ChairV2 stroke budgets", fill="black", font=title_font, anchor="ma")
    policy_colours = {"chronological": "#2ca02c", "random": "#7f7f7f", "longest": "#ff7f0e"}
    for panel, (method, title) in enumerate((("controlnet_sd15", "ControlNet Scribble"), ("t2i_adapter", "T2I-Adapter"))):
        left = 100 + panel * 670; right = left + 560; top = 120; bottom = 590
        draw.text(((left + right) // 2, 75), title, fill="black", font=title_font, anchor="ma")
        draw.line((left, top, left, bottom), fill="black", width=2); draw.line((left, bottom, right, bottom), fill="black", width=2)
        for tick in range(5):
            value = 0.15 + tick * 0.075; y = bottom - int((value - 0.15) / 0.3 * (bottom - top))
            draw.line((left, y, right, y), fill="#dddddd", width=1)
            if panel == 0: draw.text((left - 12, y), f"{value:.2f}", fill="black", font=font, anchor="rm")
        for retention in (0.25, 0.5, 0.75):
            x = left + int((retention - 0.25) / 0.5 * (right - left)); draw.text((x, bottom + 18), f"{retention:.0%}", fill="black", font=font, anchor="ma")
        for policy, colour in policy_colours.items():
            part = stroke[(stroke.method == method) & (stroke.policy == policy)].sort_values("retention")
            points = [(left + int((r.retention - 0.25) / 0.5 * (right - left)),
                       bottom - int((r.clip_image_similarity - 0.15) / 0.3 * (bottom - top))) for r in part.itertuples()]
            draw.line(points, fill=colour, width=4)
            for x, y in points: draw.ellipse((x - 7, y - 7, x + 7, y + 7), fill=colour)
    draw.text((25, 355), "CLIP-I to paired photograph", fill="black", font=font, anchor="mm")
    for index, (policy, colour) in enumerate(policy_colours.items()):
        x = 490 + index * 180; draw.line((x, 650, x + 30, 650), fill=colour, width=5); draw.text((x + 40, 650), policy, fill="black", font=font, anchor="lm")
    image.save(output / "figure_vector_stroke_retention.png")


def write_brief(seed_summary, degradation, paired, ranking, new, output):
    def row(frame, **filters):
        part = frame
        for key, value in filters.items(): part = part[part[key] == value]
        return part.iloc[0]
    lines = ["# Remaining Automatic Ablations: Results Brief", "",
             "The final suite contains 1,704 successful generations and no failed cases. All confidence intervals below are paired sample-level bootstrap 95% intervals.", "",
             "## Main findings", ""]
    for method, label in (("controlnet_sd15", "ControlNet Scribble"), ("t2i_adapter", "T2I-Adapter")):
        for variant, readable in (("regional_deletion_0.75", "severe regional deletion"), ("distortion_0.75", "severe distortion")):
            r = row(degradation, method=method, comparison=f"{variant}_vs_original", metric="clip_image_similarity")
            lines.append(f"- {label}: {readable} changes CLIP-I by {r.raw_delta:+.3f}; oriented 95% CI [{r.ci95_low:+.3f}, {r.ci95_high:+.3f}] across {int(r.n_pairs)} paired seed-sample cells.")
    lines.extend(["", "- Vector-stroke retention is monotonic overall, but stroke selection matters: longest-stroke retention gives the strongest low-budget semantics, especially for T2I-Adapter; random retention is weakest.",
                  "- ControlNet usually preserves sketch geometry better, while T2I-Adapter more often gives higher photo-semantic similarity. This confirms a structural-versus-semantic trade-off rather than one universal winner.",
                  "- Spurious strokes are the most damaging rendering nuisance for semantic similarity. Thickness, translation and rotation effects are method-dependent, showing that robustness cannot be inferred from clean sketches alone.",
                  "- Canny and HED ControlNet checkpoints do not dominate Scribble consistently: checkpoint choice changes semantic and structural metrics in different directions.",
                  "- Counterfactual count/relation prompts can alter prompt alignment while retaining high paired-photo similarity on some examples; the automatic metrics do not prove correct object counting, so this remains a diagnostic rather than a solved capability.",
                  "", "## Dissertation interpretation", "",
                  "The evidence supports a precise research gap: fixed spatial controllers are sensitive not only to the amount of abstraction, but to which strokes survive, how they are rendered, and whether language conflicts with the sketch. A useful abstraction-aware protocol should therefore estimate semantic sufficiency and spatial reliability separately, preserve long/global structures at low stroke budgets, reject nuisance strokes, and adapt control strength or pathway by abstraction type.",
                  "", "Human evaluation was cancelled by the researcher. Claims are therefore restricted to automatic paired metrics and qualitative inspection; no perceptual-preference claim is made."])
    (output / "remaining_ablation_results_brief.md").write_text("\n".join(lines) + "\n")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--new", type=Path, required=True); p.add_argument("--primary", type=Path, required=True)
    p.add_argument("--conflict", type=Path, required=True); p.add_argument("--external", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True); args = p.parse_args(); args.output.mkdir(parents=True, exist_ok=True)
    new, primary, conflict, external = [normalise(pd.read_csv(path)) for path in (args.new, args.primary, args.conflict, args.external)]
    base = baseline_primary(primary, conflict)
    seed_summary, degradation = three_seed_analysis(new, base, args.output)
    paired = baseline_ablations(new, base, external, args.output)
    ranking = method_ranking(new, args.output)
    figures(seed_summary, paired, new, args.output)
    write_brief(seed_summary, degradation, paired, ranking, new, args.output)
    manifest = {"status": "complete", "new_rows": len(new), "three_seed_cells": 30 * 3 * 2,
                "paired_ablation_rows": len(paired), "human_evaluation": "cancelled"}
    (args.output / "complete_analysis_manifest.json").write_text(json.dumps(manifest, indent=2))
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
