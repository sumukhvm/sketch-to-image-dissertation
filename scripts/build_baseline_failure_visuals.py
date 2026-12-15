"""Create metric-selected qualitative panels for the FS-COCO10 baseline study.

The panels are illustrative rather than additional statistical evidence. Each
example is selected by a documented, deterministic metric rule on the held-out
set and a distinct-category constraint, then linked to the source outputs.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd
from PIL import Image

# This is a batch report builder; an interactive macOS backend can exit before
# saving figures when the script is run outside a GUI event loop.
matplotlib.use("Agg")
import matplotlib.pyplot as plt


ROOT = Path(__file__).resolve().parents[1]
ABSTRACTION_METRICS = ROOT / "results/kaggle/fscoco10_gap_abstraction_t4_download/metrics/per_image_metrics.csv"
CAUSAL_METRICS = ROOT / "results/kaggle/fscoco10_gap_causal_t4_download/metrics_causal/per_image_metrics.csv"
ANALYSIS = ROOT / "results/kaggle/fscoco10_gap_characterisation_analysis"
ASSETS = ROOT / "reports/dissertation/assets"

METHOD_LABELS = {
    "controlnet_sd15": "ControlNet",
    "t2i_adapter": "T2I-Adapter",
}


def local_path(value: str) -> Path:
    path = Path(value)
    return path if path.is_absolute() else ROOT / path


def row_image(row: pd.Series, name: str) -> Path:
    return local_path(row["image_path"]).parent / name


def select_distinct_categories(frame: pd.DataFrame, score: str, count: int = 3) -> pd.DataFrame:
    selected = []
    seen_categories: set[str] = set()
    for _, row in frame.sort_values(score, ascending=False).iterrows():
        if row["category"] in seen_categories:
            continue
        selected.append(row)
        seen_categories.add(row["category"])
        if len(selected) == count:
            break
    if len(selected) < count:
        raise RuntimeError(f"Only selected {len(selected)} qualitative cases")
    return pd.DataFrame(selected).reset_index(drop=True)


def pivot_metric_pairs(
    frame: pd.DataFrame,
    index: list[str],
    comparison_column: str,
    left: str | float,
    right: str | float,
    metric: str,
) -> pd.DataFrame:
    subset = frame[frame[comparison_column].isin([left, right])].copy()
    return subset.pivot_table(index=index, columns=comparison_column, values=metric, aggfunc="first").reset_index()


def build_regional_deletion_cases(abstraction: pd.DataFrame) -> pd.DataFrame:
    subset = abstraction[
        (abstraction["suite"] == "abstraction")
        & (abstraction["perturbation"] == "regional_deletion")
        & (abstraction["seed"] == 42)
        & (abstraction["severity"].isin([0.0, 1.0]))
    ].copy()
    keys = ["sketch", "method", "category"]
    clip = pivot_metric_pairs(subset, keys, "severity", 0.0, 1.0, "clip_image_similarity")
    clip["semantic_drop"] = clip[0.0] - clip[1.0]
    grouped = clip.groupby(["sketch", "category"], as_index=False).agg(
        semantic_drop=("semantic_drop", "mean"),
        controlnet_drop=("semantic_drop", lambda values: values.iloc[0]),
    )
    # Preserve method-specific numbers in the manifest; method rows are joined later.
    case_rows = []
    for (sketch, category), group in clip.groupby(["sketch", "category"]):
        values = dict(zip(group["method"], group["semantic_drop"]))
        case_rows.append(
            {
                "sketch": sketch,
                "category": category,
                "score": float(group["semantic_drop"].mean()),
                "controlnet_semantic_drop": float(values["controlnet_sd15"]),
                "t2i_semantic_drop": float(values["t2i_adapter"]),
            }
        )
    return select_distinct_categories(pd.DataFrame(case_rows), "score")


def build_shuffled_cases(causal: pd.DataFrame) -> pd.DataFrame:
    subset = causal[
        (causal["suite"] == "causal")
        & (causal["seed"] == 42)
        & (causal["relation"].isin(["matched", "shuffled"]))
    ].copy()
    keys = ["sketch", "method", "category"]
    edge = pivot_metric_pairs(subset, keys, "relation", "matched", "shuffled", "edge_f1")
    semantic = pivot_metric_pairs(subset, keys, "relation", "matched", "shuffled", "clip_image_similarity")
    joined = edge.merge(semantic, on=keys, suffixes=("_edge", "_clip"))
    joined["edge_gain_from_shuffle"] = joined["shuffled_edge"] - joined["matched_edge"]
    joined["semantic_loss_from_shuffle"] = joined["matched_clip"] - joined["shuffled_clip"]
    rows = []
    for (sketch, category), group in joined.groupby(["sketch", "category"]):
        mean_edge = float(group["edge_gain_from_shuffle"].mean())
        mean_semantic = float(group["semantic_loss_from_shuffle"].mean())
        if mean_edge <= 0 or mean_semantic <= 0:
            continue
        rows.append(
            {
                "sketch": sketch,
                "category": category,
                "score": mean_edge + mean_semantic,
                "mean_edge_gain_from_shuffle": mean_edge,
                "mean_semantic_loss_from_shuffle": mean_semantic,
            }
        )
    return select_distinct_categories(pd.DataFrame(rows), "score")


def build_inversion_cases(abstraction: pd.DataFrame) -> pd.DataFrame:
    subset = abstraction[
        (abstraction["suite"] == "convention")
        & (abstraction["seed"] == 42)
        & (abstraction["preprocessing"].isin(["canonical", "inverted"]))
    ].copy()
    keys = ["sketch", "method", "category"]
    edge = pivot_metric_pairs(subset, keys, "preprocessing", "canonical", "inverted", "edge_f1")
    semantic = pivot_metric_pairs(subset, keys, "preprocessing", "canonical", "inverted", "clip_image_similarity")
    joined = edge.merge(semantic, on=keys, suffixes=("_edge", "_clip"))
    joined["edge_shift"] = (joined["canonical_edge"] - joined["inverted_edge"]).abs()
    joined["semantic_loss_from_inversion"] = joined["canonical_clip"] - joined["inverted_clip"]
    rows = []
    for (sketch, category), group in joined.groupby(["sketch", "category"]):
        rows.append(
            {
                "sketch": sketch,
                "category": category,
                "score": float((group["edge_shift"] + group["semantic_loss_from_inversion"].clip(lower=0)).mean()),
                "mean_edge_shift": float(group["edge_shift"].mean()),
                "mean_semantic_loss_from_inversion": float(group["semantic_loss_from_inversion"].mean()),
            }
        )
    return select_distinct_categories(pd.DataFrame(rows), "score")


def lookup(frame: pd.DataFrame, **conditions: object) -> pd.Series:
    mask = np.ones(len(frame), dtype=bool)
    for column, value in conditions.items():
        mask &= frame[column].eq(value).to_numpy()
    found = frame.loc[mask]
    if len(found) != 1:
        raise RuntimeError(f"Expected exactly one row for {conditions}, found {len(found)}")
    return found.iloc[0]


def plot_image(ax, path: Path, title: str) -> None:
    with Image.open(path) as image:
        ax.imshow(image.convert("RGB"))
    ax.set_title(title, fontsize=8, pad=5)
    ax.set_xticks([])
    ax.set_yticks([])
    for spine in ax.spines.values():
        spine.set_color("#c7c7c7")
        spine.set_linewidth(0.6)


def add_row_label(figure, axis, text: str) -> None:
    box = axis.get_position()
    figure.text(0.008, (box.y0 + box.y1) / 2, text, ha="left", va="center", fontsize=7.5, rotation=90)


def build_regional_panel(cases: pd.DataFrame, abstraction: pd.DataFrame) -> Path:
    columns = ["Target", "Clean sketch", "CN clean", "CN deletion", "T2I clean", "T2I deletion"]
    figure, axes = plt.subplots(len(cases), len(columns), figsize=(13.6, 6.5))
    figure.suptitle("Regional deletion: held-out failure cases at severity 1.0", fontsize=15, fontweight="bold", y=0.99)
    for row_index, case in cases.iterrows():
        clean_cn = lookup(abstraction, suite="abstraction", sketch=case.sketch, method="controlnet_sd15", perturbation="regional_deletion", severity=0.0, seed=42)
        deleted_cn = lookup(abstraction, suite="abstraction", sketch=case.sketch, method="controlnet_sd15", perturbation="regional_deletion", severity=1.0, seed=42)
        clean_t2i = lookup(abstraction, suite="abstraction", sketch=case.sketch, method="t2i_adapter", perturbation="regional_deletion", severity=0.0, seed=42)
        deleted_t2i = lookup(abstraction, suite="abstraction", sketch=case.sketch, method="t2i_adapter", perturbation="regional_deletion", severity=1.0, seed=42)
        paths = [
            local_path(clean_cn.ground_truth_path),
            row_image(clean_cn, "condition_image.png"),
            local_path(clean_cn.image_path),
            local_path(deleted_cn.image_path),
            local_path(clean_t2i.image_path),
            local_path(deleted_t2i.image_path),
        ]
        for column_index, (axis, path, title) in enumerate(zip(axes[row_index], paths, columns)):
            plot_image(axis, path, title if row_index == 0 else "")
        add_row_label(
            figure,
            axes[row_index, 0],
            f"{case.category}\nCLIP-I loss\nCN {case.controlnet_semantic_drop:+.3f}\nT2I {case.t2i_semantic_drop:+.3f}",
        )
    figure.subplots_adjust(left=0.08, right=0.99, top=0.89, bottom=0.04, wspace=0.04, hspace=0.16)
    output = ASSETS / "baseline_failure_regional_deletion.png"
    figure.savefig(output, dpi=220, bbox_inches="tight", facecolor="white")
    plt.close(figure)
    return output


def build_shuffled_panel(cases: pd.DataFrame, causal: pd.DataFrame) -> Path:
    columns = ["Target", "Matched sketch", "Shuffled sketch", "CN matched", "CN shuffled", "T2I matched", "T2I shuffled"]
    figure, axes = plt.subplots(len(cases), len(columns), figsize=(15.0, 6.5))
    figure.suptitle("Metric disagreement: shuffled conditions can raise edge overlap while reducing semantic match", fontsize=14, fontweight="bold", y=0.99)
    for row_index, case in cases.iterrows():
        matched_cn = lookup(causal, suite="causal", sketch=case.sketch, method="controlnet_sd15", relation="matched", seed=42)
        shuffled_cn = lookup(causal, suite="causal", sketch=case.sketch, method="controlnet_sd15", relation="shuffled", seed=42)
        matched_t2i = lookup(causal, suite="causal", sketch=case.sketch, method="t2i_adapter", relation="matched", seed=42)
        shuffled_t2i = lookup(causal, suite="causal", sketch=case.sketch, method="t2i_adapter", relation="shuffled", seed=42)
        paths = [
            local_path(matched_cn.ground_truth_path),
            row_image(matched_cn, "condition_image.png"),
            row_image(shuffled_cn, "condition_image.png"),
            local_path(matched_cn.image_path),
            local_path(shuffled_cn.image_path),
            local_path(matched_t2i.image_path),
            local_path(shuffled_t2i.image_path),
        ]
        for axis, path, title in zip(axes[row_index], paths, columns):
            plot_image(axis, path, title if row_index == 0 else "")
        add_row_label(
            figure,
            axes[row_index, 0],
            f"{case.category}\nmean shuffle effect\nEdge F1 {case.mean_edge_gain_from_shuffle:+.3f}\nCLIP-I {case.mean_semantic_loss_from_shuffle:+.3f}",
        )
    figure.subplots_adjust(left=0.09, right=0.99, top=0.89, bottom=0.04, wspace=0.035, hspace=0.16)
    output = ASSETS / "baseline_failure_shuffled_metric_disagreement.png"
    figure.savefig(output, dpi=220, bbox_inches="tight", facecolor="white")
    plt.close(figure)
    return output


def build_inversion_panel(cases: pd.DataFrame, abstraction: pd.DataFrame) -> Path:
    columns = ["Target", "Canonical sketch", "Inverted sketch", "CN canonical", "CN inverted", "T2I canonical", "T2I inverted"]
    figure, axes = plt.subplots(len(cases), len(columns), figsize=(15.0, 6.5))
    figure.suptitle("Input-convention sensitivity: the same drawing with inverted polarity", fontsize=15, fontweight="bold", y=0.99)
    for row_index, case in cases.iterrows():
        canonical_cn = lookup(abstraction, suite="convention", sketch=case.sketch, method="controlnet_sd15", preprocessing="canonical", seed=42)
        inverted_cn = lookup(abstraction, suite="convention", sketch=case.sketch, method="controlnet_sd15", preprocessing="inverted", seed=42)
        canonical_t2i = lookup(abstraction, suite="convention", sketch=case.sketch, method="t2i_adapter", preprocessing="canonical", seed=42)
        inverted_t2i = lookup(abstraction, suite="convention", sketch=case.sketch, method="t2i_adapter", preprocessing="inverted", seed=42)
        paths = [
            local_path(canonical_cn.ground_truth_path),
            row_image(canonical_cn, "condition_image.png"),
            row_image(inverted_cn, "condition_image.png"),
            local_path(canonical_cn.image_path),
            local_path(inverted_cn.image_path),
            local_path(canonical_t2i.image_path),
            local_path(inverted_t2i.image_path),
        ]
        for axis, path, title in zip(axes[row_index], paths, columns):
            plot_image(axis, path, title if row_index == 0 else "")
        add_row_label(
            figure,
            axes[row_index, 0],
            f"{case.category}\nmean inversion effect\n|Edge F1| {case.mean_edge_shift:.3f}\nCLIP-I loss {case.mean_semantic_loss_from_inversion:+.3f}",
        )
    figure.subplots_adjust(left=0.09, right=0.99, top=0.89, bottom=0.04, wspace=0.035, hspace=0.16)
    output = ASSETS / "baseline_failure_input_convention.png"
    figure.savefig(output, dpi=220, bbox_inches="tight", facecolor="white")
    plt.close(figure)
    return output


def build_summary_bars() -> Path:
    causal_effects = pd.read_csv(ANALYSIS / "causal_effects.csv")
    abstraction_auc = pd.read_csv(ANALYSIS / "abstraction_auc.csv")
    convention = pd.read_csv(ANALYSIS / "convention_effects.csv")

    methods = ["controlnet_sd15", "t2i_adapter"]
    labels = [METHOD_LABELS[m] for m in methods]
    colors = ["#2f6f95", "#db7c2e"]
    figure, axes = plt.subplots(1, 3, figsize=(13.2, 3.9))
    figure.suptitle("Summary of the strongest measured failure patterns", fontsize=15, fontweight="bold", y=1.03)

    absent = causal_effects[(causal_effects.comparison == "matched_minus_absent") & (causal_effects.metric == "clip_image_similarity")]
    absent_values = [float(absent.loc[absent.method == method, "mean_oriented_effect"].iloc[0]) for method in methods]
    axes[0].bar(labels, absent_values, color=colors)
    axes[0].set_title("Semantic effect of removing sketch")
    axes[0].set_ylabel("Matched - absent CLIP-I")

    deletion = abstraction_auc[(abstraction_auc.perturbation == "regional_deletion") & (abstraction_auc.metric == "clip_image_similarity")]
    deletion_values = [1 - float(deletion.loc[deletion.method == method, "retention_at_severity_1"].iloc[0]) for method in methods]
    axes[1].bar(labels, deletion_values, color=colors)
    axes[1].set_title("Semantic loss from regional deletion")
    axes[1].set_ylabel("1 - CLIP-I retention")

    inverted = convention[(convention.convention == "inverted") & (convention.metric == "edge_f1")]
    inverted_values = [abs(float(inverted.loc[inverted.method == method, "mean_canonical_minus_altered"].iloc[0])) for method in methods]
    axes[2].bar(labels, inverted_values, color=colors)
    axes[2].set_title("Polarity sensitivity")
    axes[2].set_ylabel("Absolute Edge F1 change")

    for axis in axes:
        axis.set_ylim(bottom=0)
        axis.grid(axis="y", color="#dddddd", linewidth=0.7)
        axis.set_axisbelow(True)
        axis.tick_params(axis="x", labelrotation=12)
        for bar in axis.patches:
            axis.annotate(f"{bar.get_height():.3f}", (bar.get_x() + bar.get_width() / 2, bar.get_height()), ha="center", va="bottom", fontsize=9, xytext=(0, 3), textcoords="offset points")
    figure.tight_layout()
    output = ASSETS / "baseline_failure_summary_bars.png"
    figure.savefig(output, dpi=220, bbox_inches="tight", facecolor="white")
    plt.close(figure)
    return output


def main() -> None:
    ASSETS.mkdir(parents=True, exist_ok=True)
    ANALYSIS.mkdir(parents=True, exist_ok=True)
    abstraction = pd.read_csv(ABSTRACTION_METRICS)
    causal = pd.read_csv(CAUSAL_METRICS)

    regional = build_regional_deletion_cases(abstraction)
    shuffled = build_shuffled_cases(causal)
    inversion = build_inversion_cases(abstraction)

    manifest = pd.concat(
        [
            regional.assign(panel="regional_deletion"),
            shuffled.assign(panel="shuffled_metric_disagreement"),
            inversion.assign(panel="inverted_input"),
        ],
        ignore_index=True,
        sort=False,
    )
    manifest.to_csv(ANALYSIS / "qualitative_selection_manifest.csv", index=False)

    outputs = [
        build_summary_bars(),
        build_regional_panel(regional, abstraction),
        build_shuffled_panel(shuffled, causal),
        build_inversion_panel(inversion, abstraction),
    ]
    for output in outputs:
        print(output)


if __name__ == "__main__":
    main()
