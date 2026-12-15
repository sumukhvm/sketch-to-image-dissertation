"""Build baseline-only figures for the near-final dissertation draft."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results/research_question_experiments"
OUTPUT = ROOT / "reports/dissertation/assets"

METHOD_LABELS = {
    "controlnet_sd15": "ControlNet",
    "t2i_adapter": "T2I-Adapter",
}
COLORS = {"controlnet_sd15": "#2f6f8f", "t2i_adapter": "#d97a2b"}


def style_axis(axis):
    axis.spines["top"].set_visible(False)
    axis.spines["right"].set_visible(False)
    axis.grid(axis="y", alpha=0.22, linewidth=0.7)
    axis.set_axisbelow(True)


def prompt_conflict_figure():
    path = RESULTS / "analysis_rq3_combined/rq3_prompt_summary.csv"
    frame = pd.read_csv(path)
    order = ["generic", "correct", "conflicting"]
    figure, axes = plt.subplots(1, 2, figsize=(10.8, 4.2))
    width = 0.34
    x = np.arange(len(order))
    for method_index, method in enumerate(METHOD_LABELS):
        subset = frame[frame["method"] == method].set_index("prompt_type").loc[order]
        offset = (method_index - 0.5) * width
        axes[0].bar(
            x + offset,
            subset["clip_image_similarity_mean"],
            width,
            color=COLORS[method],
            label=METHOD_LABELS[method],
        )
        axes[1].bar(
            x + offset,
            subset["clip_score_mean"],
            width,
            color=COLORS[method],
            label=METHOD_LABELS[method],
        )
    axes[0].set_title("Paired-photo semantic similarity")
    axes[0].set_ylabel("CLIP-I (higher is better)")
    axes[1].set_title("Agreement with evaluation prompt")
    axes[1].set_ylabel("CLIP-T (higher is better)")
    for axis in axes:
        axis.set_xticks(x, ["Generic", "Correct", "Conflicting"])
        style_axis(axis)
    handles, labels = axes[0].get_legend_handles_labels()
    figure.legend(handles, labels, frameon=False, loc="lower center", ncol=2)
    figure.suptitle("Prompt information can complement or override sketch identity", weight="bold")
    figure.tight_layout(rect=(0, 0.09, 1, 1))
    figure.savefig(OUTPUT / "final_prompt_conflict.png", dpi=220, bbox_inches="tight")
    plt.close(figure)


def three_seed_figure():
    path = RESULTS / "final_remaining_ablation_analysis/three_seed_summary.csv"
    frame = pd.read_csv(path)
    frame = frame[
        (frame["prompt_type"] == "generic")
        & (frame["metric"] == "clip_image_similarity")
        & frame["variant"].isin(["original", "regional_deletion_0.75", "distortion_0.75"])
    ]
    order = ["original", "regional_deletion_0.75", "distortion_0.75"]
    labels = ["Original", "Regional deletion", "Distortion"]
    figure, axis = plt.subplots(figsize=(8.8, 4.4))
    width = 0.34
    x = np.arange(len(order))
    for method_index, method in enumerate(METHOD_LABELS):
        subset = frame[frame["method"] == method].set_index("variant").loc[order]
        offset = (method_index - 0.5) * width
        means = subset["mean"].to_numpy()
        lower = means - subset["ci95_low"].to_numpy()
        upper = subset["ci95_high"].to_numpy() - means
        axis.bar(
            x + offset,
            means,
            width,
            yerr=np.vstack([lower, upper]),
            capsize=4,
            color=COLORS[method],
            label=METHOD_LABELS[method],
        )
    axis.set_xticks(x, labels)
    axis.set_ylabel("CLIP-I to paired photograph")
    axis.set_title("Three-seed semantic robustness under severe abstraction", weight="bold")
    axis.legend(frameon=False, ncol=2, loc="upper right")
    style_axis(axis)
    figure.tight_layout()
    figure.savefig(OUTPUT / "final_three_seed_robustness.png", dpi=220, bbox_inches="tight")
    plt.close(figure)


def stroke_retention_figure():
    path = RESULTS / "analysis_remaining_ablation/stroke_summary.csv"
    frame = pd.read_csv(path)
    policies = ["chronological", "longest", "random"]
    labels = {"chronological": "Chronological", "longest": "Longest", "random": "Random"}
    policy_colors = {"chronological": "#3a923a", "longest": "#e4862a", "random": "#7f7f7f"}
    figure, axes = plt.subplots(1, 2, figsize=(10.8, 4.2), sharey=True)
    for axis, method in zip(axes, METHOD_LABELS):
        subset = frame[frame["method"] == method]
        for policy in policies:
            line = subset[subset["policy"] == policy].sort_values("retention")
            axis.plot(
                line["retention"] * 100,
                line["clip_image_similarity_mean"],
                marker="o",
                linewidth=2,
                color=policy_colors[policy],
                label=labels[policy],
            )
        axis.set_title(METHOD_LABELS[method])
        axis.set_xlabel("Retained strokes (%)")
        axis.set_xticks([25, 50, 75])
        style_axis(axis)
    axes[0].set_ylabel("CLIP-I to paired photograph")
    axes[1].legend(frameon=False, loc="lower right")
    figure.suptitle("Semantic recovery depends on which vector strokes are retained", weight="bold")
    figure.tight_layout()
    figure.savefig(OUTPUT / "final_stroke_retention.png", dpi=220, bbox_inches="tight")
    plt.close(figure)


def external_generalisation_figure():
    path = RESULTS / "metrics_external/rq6_dataset_summary.csv"
    frame = pd.read_csv(path, header=[0, 1, 2])
    frame.columns = [
        "dataset",
        "method",
        "condition",
        "edge_mean",
        "edge_std",
        "edge_n",
        "chamfer_mean",
        "chamfer_std",
        "chamfer_n",
        "clip_t_mean",
        "clip_t_std",
        "clip_t_n",
        "clip_i_mean",
        "clip_i_std",
        "clip_i_n",
        "lpips_mean",
        "lpips_std",
        "lpips_n",
    ]
    frame = frame[frame["condition"] == "sketch_only"].copy()
    datasets = ["ChairV2", "ShoeV2"]
    figure, axes = plt.subplots(1, 2, figsize=(10.8, 4.2))
    width = 0.34
    x = np.arange(len(datasets))
    for method_index, method in enumerate(METHOD_LABELS):
        subset = frame[frame["method"] == method].set_index("dataset").loc[datasets]
        offset = (method_index - 0.5) * width
        axes[0].bar(
            x + offset,
            subset["edge_mean"],
            width,
            color=COLORS[method],
            label=METHOD_LABELS[method],
        )
        axes[1].bar(
            x + offset,
            subset["clip_i_mean"],
            width,
            color=COLORS[method],
            label=METHOD_LABELS[method],
        )
    axes[0].set_title("Sketch geometry")
    axes[0].set_ylabel("Edge F1 (higher is better)")
    axes[1].set_title("Paired-photo semantics")
    axes[1].set_ylabel("CLIP-I (higher is better)")
    for axis in axes:
        axis.set_xticks(x, datasets)
        style_axis(axis)
    handles, labels = axes[0].get_legend_handles_labels()
    figure.legend(handles, labels, frameon=False, loc="lower center", ncol=2)
    figure.suptitle("Sketch-only external validation exposes a geometry-semantic trade-off", weight="bold")
    figure.tight_layout(rect=(0, 0.09, 1, 1))
    figure.savefig(OUTPUT / "final_external_generalisation.png", dpi=220, bbox_inches="tight")
    plt.close(figure)


def nuisance_figure():
    path = RESULTS / "analysis_remaining_ablation/nuisance_summary.csv"
    frame = pd.read_csv(path)
    order = ["rotate", "shift", "spurious", "thick", "thin"]
    labels = ["Rotation", "Translation", "Spurious strokes", "Thick", "Thin"]
    figure, axes = plt.subplots(1, 2, figsize=(10.8, 4.2))
    width = 0.34
    x = np.arange(len(order))
    for method_index, method in enumerate(METHOD_LABELS):
        subset = frame[frame["method"] == method].set_index("variant").loc[order]
        offset = (method_index - 0.5) * width
        axes[0].bar(
            x + offset,
            subset["clip_image_similarity_mean"],
            width,
            color=COLORS[method],
            label=METHOD_LABELS[method],
        )
        axes[1].bar(
            x + offset,
            subset["edge_f1_mean"],
            width,
            color=COLORS[method],
            label=METHOD_LABELS[method],
        )
    axes[0].set_title("Paired-photo semantic similarity")
    axes[0].set_ylabel("CLIP-I (higher is better)")
    axes[1].set_title("Sketch geometry")
    axes[1].set_ylabel("Edge F1 (higher is better)")
    for axis in axes:
        axis.set_xticks(x, labels, rotation=18, ha="right")
        style_axis(axis)
    axes[0].legend(frameon=False, loc="upper center", ncol=2)
    figure.suptitle("Rendering nuisances affect the two controllers differently", weight="bold")
    figure.tight_layout()
    figure.savefig(OUTPUT / "final_nuisance_sensitivity.png", dpi=220, bbox_inches="tight")
    plt.close(figure)


def main():
    OUTPUT.mkdir(parents=True, exist_ok=True)
    prompt_conflict_figure()
    external_generalisation_figure()
    nuisance_figure()
    three_seed_figure()
    stroke_retention_figure()
    for name in (
        "final_prompt_conflict.png",
        "final_external_generalisation.png",
        "final_nuisance_sensitivity.png",
        "final_three_seed_robustness.png",
        "final_stroke_retention.png",
    ):
        print(OUTPUT / name)


if __name__ == "__main__":
    main()
