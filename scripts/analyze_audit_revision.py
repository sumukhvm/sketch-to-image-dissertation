"""Produce corrected, source-clustered dissertation evidence from saved scores."""

import hashlib
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image

from independent_statistics import bootstrap_mean, paired_inference, holm
from analyze_complete_remaining_ablation import baseline_primary
from analyze_baseline_results import aggregate_with_ci, build_text_effects, plot_main_metrics, plot_text_effects, plot_abstraction
from analyze_fscoco10_gap_statistics import causal_tests, abstraction_tests, convention_tests, read_rows
from analyze_fscoco10_gap_characterisation import calibration_analysis

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results/dissertation_audit_revision_20260831"
FIG = OUT / "figures"
METRICS = ["edge_f1", "chamfer_px", "clip_image_similarity", "clip_score", "lpips_vs_ground_truth"]
NAMES = {"controlnet_sd15": "ControlNet", "t2i_adapter": "T2I-Adapter", "controlnet_canny": "Canny", "controlnet_hed": "HED"}
COLORS = {"controlnet_sd15": "#227c83", "t2i_adapter": "#b44958"}


def load(name):
    return pd.read_csv(OUT / f"{name}_metrics.csv")


def summary(data, groups, unit="sketch"):
    rows = []
    for keys, part in data.groupby(groups, dropna=False):
        if not isinstance(keys, tuple):
            keys = (keys,)
        for metric in METRICS:
            finite = part[[unit, metric]].copy()
            finite[metric] = finite[metric].replace([np.inf, -np.inf], np.nan)
            vals = finite.groupby(unit)[metric].mean().dropna()
            low, high = bootstrap_mean(vals)
            rows.append(dict(zip(groups, keys), metric=metric, mean=float(vals.mean()),
                             ci_low=low, ci_high=high, n_units=len(vals), unit=unit,
                             n_outputs=len(part), nonfinite=int((~np.isfinite(part[metric])).sum())))
    return pd.DataFrame(rows)


def contrast(treatment, reference, keys, family, label, unit="sketch"):
    rows = []
    if treatment.empty:
        return rows
    joined = treatment.merge(reference, on=keys, suffixes=("_t", "_r"), validate="one_to_one")
    if unit not in joined:
        joined[unit] = joined[f"{unit}_t"]
    for method, part in joined.groupby("method"):
        for metric in METRICS:
            effect = part.copy()
            effect["delta"] = (part[f"{metric}_t"] - part[f"{metric}_r"]) * (-1 if metric in ["chamfer_px", "lpips_vs_ground_truth"] else 1)
            rows.append(dict(family=family, comparison=label, method=method, metric=metric,
                             **paired_inference(effect, unit=unit)))
    return rows


def lineplot(data, x, group, metrics, filename, xlabel, order=None):
    fig, axes = plt.subplots(1, len(metrics), figsize=(8, 4.0), squeeze=False, constrained_layout=True)
    for ax, metric in zip(axes[0], metrics):
        for key, part in data.groupby(group):
            means = part.groupby(x)[metric].mean()
            if order:
                means = means.reindex(order)
            short = {**NAMES, "controlnet_sd15": "CN", "t2i_adapter": "T2I", "sketch_only": "generic", "sketch_text": "caption"}
            label = short.get(key, key) if isinstance(key, str) else " / ".join(short.get(str(k), str(k)) for k in key)
            labels = [str(v).replace("regional_deletion_0.75", "Deletion").replace("distortion_0.75", "Distortion").replace("antialiased", "AA").replace("canonical", "Canon.").replace("inverted", "Invert.") for v in means.index]
            ax.plot(labels, means.values, marker="o", label=label, linewidth=2)
        ax.set(xlabel=xlabel, ylabel={"clip_image_similarity": "CLIP-I (higher)", "edge_f1": "Edge F1 (higher)", "chamfer_px": "Chamfer pixels (lower)"}.get(metric, metric))
        ax.grid(alpha=.2)
        ax.tick_params(labelsize=12)
        ax.xaxis.label.set_size(14); ax.yaxis.label.set_size(14)
    axes[0, 0].legend(fontsize=11)
    fig.savefig(FIG / filename, dpi=220)
    plt.close(fig)


def main_figures(agg, effects, strata):
    # Retain the supervisor draft's original chart formatting while plotting the
    # corrected drawing-level estimates and intervals.
    plot_main_metrics(agg, FIG / "main_metrics.png")
    plot_text_effects(effects, FIG / "main_text.png")
    plot_abstraction(strata, FIG / "main_strata.png")


def qualitative(reference, altered, family, filename, altered_label):
    keys = ["method", "sketch", "seed"]
    joined = reference.merge(altered, on=keys, suffixes=("_r", "_a"), validate="one_to_one")
    joined["drop"] = joined.clip_image_similarity_r - joined.clip_image_similarity_a
    joined["category"] = joined.sketch.str.split("_").str[1]
    selected = joined.sort_values("drop", ascending=False).drop_duplicates("category").head(2)
    fig, axes = plt.subplots(2, 4, figsize=(10, 6.6), constrained_layout=True)
    records = []
    for rownum, (_, row) in enumerate(selected.iterrows()):
        paths = [row.target_path_r, str(Path(row.image_path_a).parent / "condition_image.png"), row.image_path_r, row.image_path_a]
        labels = ["Target sketch", altered_label, "Matched output", "Changed output"]
        for col, (path, label) in enumerate(zip(paths, labels)):
            axes[rownum, col].imshow(Image.open(path).convert("RGB"))
            axes[rownum, col].set_title(label, fontsize=16)
            axes[rownum, col].set_xticks([]); axes[rownum, col].set_yticks([])
            for spine in axes[rownum, col].spines.values(): spine.set_visible(False)
        axes[rownum, 0].set_ylabel(NAMES[row.method] + "\n" + row.category, fontsize=15)
        for col, suffix in [(2, "r"), (3, "a")]:
            axes[rownum, col].set_xlabel(f"F1 {row['edge_f1_'+suffix]:.3f}\nCLIP-I {row['clip_image_similarity_'+suffix]:.3f}", fontsize=14)
        records.append({"family": family, "sketch": row.sketch, "method": row.method,
                        "seed": row.seed, "selection_drop": row["drop"], "panels": paths,
                        "rule": "Largest CLIP-I drop, distinct categories; fixed paired seed"})
    fig.savefig(FIG / filename, dpi=220)
    plt.close(fig)
    return records


def main():
    FIG.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.size": 11, "axes.spines.top": False, "axes.spines.right": False})
    fig, axes = plt.subplots(1, 3, figsize=(8, 2.9), constrained_layout=True)
    readout = ROOT / "results/readout_guidance_quality/cat"
    for ax, path, title in zip(axes, [ROOT / "input_sketches/cat.png", readout / "sketch_only/readout_guidance_weight_0_50/generated.png", readout / "sketch_text/readout_guidance_weight_0_50/generated.png"], ["Input sketch", "Generic prompt", "Cat prompt"]):
        ax.imshow(Image.open(path)); ax.axis("off"); ax.set_title(title, fontsize=16)
    fig.savefig(FIG / "readout.png", dpi=220); plt.close(fig)
    main_data = load("main")
    agg = aggregate_with_ci(main_data, ["method", "condition_mode"], METRICS)
    agg.to_csv(OUT / "main_aggregate.csv", index=False)
    effects = build_text_effects(main_data)
    effects.to_csv(OUT / "main_text_effects.csv", index=False)
    strata = aggregate_with_ci(main_data, ["method", "condition_mode", "abstraction_stratum"], METRICS)
    strata.to_csv(OUT / "main_strata.csv", index=False)
    main_figures(agg, effects, strata)

    gap = load("gap_abstraction")
    causal = load("gap_causal")
    abstraction = gap[gap.suite == "abstraction"]
    convention = gap[gap.suite == "convention"]
    # Filter families before indexing, so NaN metadata cannot overwrite valid rows.
    tests = causal_tests(read_rows(OUT / "gap_causal_metrics.csv"))
    tests += abstraction_tests(abstraction.fillna("").assign(severity=lambda d: d.severity.astype(str)).to_dict("records"))
    tests += convention_tests(convention.fillna("").to_dict("records"))
    pd.DataFrame(tests).to_csv(OUT / "gap_tests.csv", index=False)
    summary(causal, ["method", "relation"]).to_csv(OUT / "gap_causal_summary.csv", index=False)
    summary(abstraction, ["method", "perturbation", "severity"]).to_csv(OUT / "gap_curves.csv", index=False)
    summary(convention, ["method", "preprocessing"]).to_csv(OUT / "gap_conventions.csv", index=False)
    calibration_analysis(read_rows(OUT / "gap_calibration_metrics.csv"), OUT / "gap_transfer_metrics.csv", OUT)
    lineplot(causal, "relation", "method", ["edge_f1", "clip_image_similarity"], "gap_causal.png", "Spatial condition", ["matched", "shuffled", "absent"])
    lineplot(convention, "preprocessing", "method", ["edge_f1", "clip_image_similarity"], "gap_convention.png", "Input convention", ["canonical", "inverted", "thin", "thick", "antialiased"])
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.8), constrained_layout=True)
    for ax, op in zip(axes, ["regional_deletion", "fragmentation", "distortion"]):
        for method, part in abstraction[abstraction.perturbation == op].groupby("method"):
            means = part.groupby("severity").clip_image_similarity.mean()
            ax.plot(means.index, means.values, "o-", label={"controlnet_sd15": "CN", "t2i_adapter": "T2I"}[method], color=COLORS[method])
        ax.set(title=op.replace("_", " ").title(), xlabel="Operator severity", ylabel="CLIP-I")
        ax.title.set_size(16)
        ax.xaxis.label.set_size(14); ax.yaxis.label.set_size(14)
        ax.tick_params(labelsize=13)
        ax.set_xticks([0, .5, 1])
        ax.grid(alpha=.2)
    axes[0].legend(fontsize=13)
    fig.savefig(FIG / "gap_abstraction.png", dpi=220)
    plt.close(fig)
    lineplot(load("gap_transfer"), "strength", ["method", "condition_mode"], ["edge_f1", "clip_image_similarity"], "strength.png", "Conditioning scale")
    selections = []
    deletion = abstraction[abstraction.perturbation == "regional_deletion"]
    selections += qualitative(deletion[deletion.severity == 0], deletion[deletion.severity == 1], "blank_endpoint", "deletion_cases.png", "Blank endpoint")
    selections += qualitative(causal[(causal.relation == "matched") & (causal.seed_base == 42)], causal[(causal.relation == "shuffled") & (causal.seed_base == 42)], "shuffled", "shuffled_cases.png", "Shuffled input")
    selections += qualitative(convention[convention.preprocessing == "canonical"], convention[convention.preprocessing == "inverted"], "polarity", "polarity_cases.png", "Inverted input")
    (OUT / "qualitative_selection_manifest.json").write_text(json.dumps(selections, indent=2))

    primary, new, external = load("rq_primary"), load("rq_remaining"), load("rq_external")
    base = baseline_primary(primary, load("rq_conflict"))
    items = json.loads((ROOT / "results/research_question_experiments/external_manifest.json").read_text())["items"]
    photos = {}
    for item in items:
        im = Image.open(item["photo"]).convert("RGB")
        photos[item["stem"]] = hashlib.sha256(im.tobytes()).hexdigest()
    for frame in [external, new]:
        frame["photo_id"] = frame.sketch.map(photos)
    external["dataset"] = external.sketch.str.split("_").str[0]
    external.to_csv(OUT / "external_photo_clusters.csv", index=False)
    summary(external, ["dataset", "method", "condition_mode"], "photo_id").to_csv(OUT / "external_summary.csv", index=False)
    # Drawing-weighted descriptive means accompany photo-weighted inferential estimates.
    external.groupby(["dataset", "method", "condition_mode"])[METRICS].mean().to_csv(OUT / "external_drawing_means.csv")
    repeated = pd.concat([base, new[new.family == "seed"]], ignore_index=True)
    if repeated.duplicated(["method", "sketch", "variant", "prompt_type", "seed_base"]).any():
        raise ValueError("Duplicate repeated-seed generation keys")
    summary(repeated, ["method", "variant", "prompt_type"]).to_csv(OUT / "three_seed_summary.csv", index=False)
    repeated.to_csv(OUT / "three_seed_joined.csv", index=False)
    contrasts = []
    generic = base[(base.variant == "original") & (base.prompt_type == "generic")]
    correct = base[(base.variant == "original") & (base.prompt_type == "correct")]
    for family in ["nuisance", "structure", "composition"]:
        for variant, part in new[new.family == family].groupby("variant"):
            ref = correct if family == "composition" else generic
            contrasts += contrast(part, ref, ["method", "sketch"], family, variant)
    for variant in ["regional_deletion_0.75", "distortion_0.75"]:
        sub = repeated[repeated.prompt_type == "generic"]
        contrasts += contrast(sub[sub.variant == variant], sub[sub.variant == "original"], ["method", "sketch", "seed_base"], "seed_degradation", variant)
    original = repeated[repeated.variant == "original"]
    for prompt in ["correct", "conflicting"]:
        contrasts += contrast(original[original.prompt_type == prompt], original[original.prompt_type == "generic"], ["method", "sketch", "seed_base"], "prompt", prompt)
    scribble = base[(base.method == "controlnet_sd15") & (base.variant == "original") & base.prompt_type.isin(["generic", "correct"])]
    checkpoint = pd.concat([new[new.family == "checkpoint"], scribble], ignore_index=True)
    summary(checkpoint, ["method", "prompt_type"]).to_csv(OUT / "checkpoint_summary.csv", index=False)
    for method in ["controlnet_canny", "controlnet_hed"]:
        contrasts += contrast(new[new.method == method], scribble.assign(method=method), ["method", "sketch", "prompt_type"], "checkpoint", method + "_vs_scribble")
    for (policy, retention), part in new[new.family == "stroke"].groupby(["policy", "retention"]):
        ref = external[(external.dataset == "ChairV2") & (external.condition_mode == "sketch_only")]
        contrasts += contrast(part, ref, ["method", "sketch"], "stroke", f"{policy}_{retention}", "photo_id")
    for dataset, part in external.groupby("dataset"):
        contrasts += contrast(part[part.condition_mode == "sketch_text"], part[part.condition_mode == "sketch_only"], ["method", "sketch"], "external_text", dataset, "photo_id")
        only = part[part.condition_mode == "sketch_only"]
        contrasts += contrast(only[only.method == "t2i_adapter"], only[only.method == "controlnet_sd15"].assign(method="t2i_adapter"), ["method", "sketch"], "external_method", dataset, "photo_id")
    holm(pd.DataFrame(contrasts), ["family"]).to_csv(OUT / "rq_tests.csv", index=False)
    summary(new[new.family.isin(["nuisance", "structure", "composition"])], ["family", "method", "variant"]).to_csv(OUT / "rq_group_summary.csv", index=False)
    summary(new[new.family == "stroke"], ["method", "policy", "retention"], "photo_id").to_csv(OUT / "stroke_summary.csv", index=False)
    lineplot(repeated[repeated.prompt_type == "generic"], "variant", "method", ["edge_f1", "clip_image_similarity"], "three_seed.png", "Condition", ["original", "regional_deletion_0.75", "distortion_0.75"])
    lineplot(new[new.family == "nuisance"], "variant", "method", ["edge_f1", "clip_image_similarity"], "nuisance.png", "Rendering change")
    lineplot(original, "prompt_type", "method", ["edge_f1", "clip_image_similarity"], "prompt.png", "Text condition", ["generic", "correct", "conflicting"])
    lineplot(new[new.family == "stroke"], "retention", ["method", "policy"], ["clip_image_similarity"], "stroke.png", "Fraction of vector strokes retained")
    ext = external[external.condition_mode == "sketch_only"].copy()
    lineplot(ext, "dataset", "method", ["edge_f1", "clip_image_similarity"], "external.png", "External dataset")
    manifest = {"geometry_manifest_sha256": hashlib.sha256((OUT / "geometry_manifest.json").read_bytes()).hexdigest(),
                "statistics": "Within-drawing seed averages; external tests cluster by photo pixel hash; two-sided Wilcoxon; Holm within named family", "bootstrap_draws": 5000,
                "independent_external_photos": external.groupby("dataset").photo_id.nunique().to_dict(),
                "files": {f.name: hashlib.sha256(f.read_bytes()).hexdigest() for f in OUT.glob("*.csv")}}
    (OUT / "analysis_manifest.json").write_text(json.dumps(manifest, indent=2))
    print(json.dumps(manifest["independent_external_photos"]))


if __name__ == "__main__":
    main()
