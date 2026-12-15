#!/usr/bin/env python3
"""Create dissertation figures for the SwiftSketch-ControlNet failure study."""

from __future__ import annotations

import argparse
import csv
from collections import defaultdict
from pathlib import Path

import matplotlib.pyplot as plt
from PIL import Image, ImageOps


BUDGETS = (32, 27, 22, 17, 12, 8)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--study", type=Path, required=True)
    parser.add_argument("--metrics", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    return parser.parse_args()


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def plot_metric_ladder(summary: list[dict[str, str]], output: Path) -> None:
    swift = [row for row in summary if row["source_kind"] == "swiftsketch"]
    human = {
        row["condition_mode"]: row
        for row in summary
        if row["source_kind"] == "human"
    }
    metrics = (
        ("edge_f1_mean", "Edge F1", True),
        ("chamfer_px_mean", "Chamfer distance (px)", False),
        ("clip_image_similarity_mean", "CLIP image similarity", True),
        ("clip_text_similarity_mean", "CLIP text similarity", True),
        ("category_correct_mean", "Category accuracy", True),
        ("lpips_mean", "LPIPS", False),
    )
    colors = {"sketch_only": "#276FBF", "sketch_text": "#C84C3A"}
    labels = {"sketch_only": "Sketch only", "sketch_text": "Sketch + text"}
    figure, axes = plt.subplots(2, 3, figsize=(13.5, 7.8), constrained_layout=True)
    for axis, (metric, title, higher_is_better) in zip(axes.flat, metrics):
        for mode in ("sketch_only", "sketch_text"):
            indexed = {
                int(row["stroke_budget"]): float(row[metric])
                for row in swift
                if row["condition_mode"] == mode
            }
            axis.plot(
                BUDGETS,
                [indexed[budget] for budget in BUDGETS],
                marker="o",
                linewidth=2,
                color=colors[mode],
                label=labels[mode],
            )
            axis.axhline(
                float(human[mode][metric]),
                color=colors[mode],
                linestyle=":",
                alpha=0.55,
            )
        axis.set_title(title)
        axis.set_xlabel("SwiftSketch stroke budget")
        axis.set_xticks(BUDGETS)
        axis.invert_xaxis()
        axis.grid(alpha=0.22)
        direction = "higher is better" if higher_is_better else "lower is better"
        axis.set_ylabel(direction)
    axes.flat[0].legend(frameon=False, loc="best")
    figure.suptitle(
        "ControlNet response to progressive SwiftSketch abstraction\n"
        "Dotted lines show performance with the original human sketches",
        fontsize=14,
    )
    figure.savefig(output / "metric_ladder.png", dpi=220, bbox_inches="tight")
    figure.savefig(output / "metric_ladder.pdf", bbox_inches="tight")
    plt.close(figure)


def select_failure_cases(rows: list[dict[str, str]]) -> list[str]:
    values: dict[tuple[str, int], list[float]] = defaultdict(list)
    for row in rows:
        if row["condition_mode"] != "sketch_only" or row["source_kind"] != "swiftsketch":
            continue
        values[(row["stem"], int(row["stroke_budget"]))].append(
            float(row["clip_image_similarity"])
        )
    scores = []
    stems = sorted({stem for stem, _ in values})
    for stem in stems:
        reference = sum(values[(stem, 32)]) / len(values[(stem, 32)])
        abstract = sum(values[(stem, 8)]) / len(values[(stem, 8)])
        scores.append((reference - abstract, stem))
    return [stem for _, stem in sorted(scores, reverse=True)[:3]]


def load_panel(path: Path, size: int = 256) -> Image.Image:
    with Image.open(path) as handle:
        image = ImageOps.contain(handle.convert("RGB"), (size, size))
    canvas = Image.new("RGB", (size, size), "white")
    canvas.paste(image, ((size - image.width) // 2, (size - image.height) // 2))
    return canvas


def generation_path(study: Path, mode: str, stem: str, budget: int) -> Path:
    return (
        study
        / "controlnet"
        / mode
        / stem
        / "swift_seed_000020"
        / f"strokes_{budget:02d}"
        / "diff_seed_000042"
        / "generated.png"
    )


def plot_failure_montage(study: Path, rows: list[dict[str, str]], output: Path) -> None:
    stems = select_failure_cases(rows)
    columns = (
        "Reference photo",
        "Human sketch",
        "32-stroke sketch",
        "Sketch-only, 32",
        "22-stroke sketch",
        "Sketch-only, 22",
        "8-stroke sketch",
        "Sketch-only, 8",
        "Sketch + text, 8",
    )
    figure, axes = plt.subplots(len(stems), len(columns), figsize=(18, 6.4))
    for row_index, stem in enumerate(stems):
        paths = (
            study / "source/photos" / f"{stem}.png",
            study / "source/human_sketches" / f"{stem}.png",
            study / "swiftsketch_png/seed_000020/strokes_32" / f"{stem}.png",
            generation_path(study, "sketch_only", stem, 32),
            study / "swiftsketch_png/seed_000020/strokes_22" / f"{stem}.png",
            generation_path(study, "sketch_only", stem, 22),
            study / "swiftsketch_png/seed_000020/strokes_08" / f"{stem}.png",
            generation_path(study, "sketch_only", stem, 8),
            generation_path(study, "sketch_text", stem, 8),
        )
        category = stem.split("_")[1]
        for column_index, path in enumerate(paths):
            axes[row_index, column_index].imshow(load_panel(path))
            axes[row_index, column_index].axis("off")
            if row_index == 0:
                axes[row_index, column_index].set_title(columns[column_index], fontsize=9)
        axes[row_index, 0].text(
            -0.08,
            0.5,
            category.title(),
            transform=axes[row_index, 0].transAxes,
            rotation=90,
            va="center",
            ha="center",
            fontsize=11,
            fontweight="bold",
        )
    figure.suptitle(
        "Largest sketch-only semantic drops from 32 to 8 strokes\n"
        "SwiftSketch seed 20 and paired ControlNet diffusion seed 42",
        fontsize=14,
    )
    figure.tight_layout(rect=(0, 0, 1, 0.91))
    figure.savefig(output / "qualitative_failure_ladder.png", dpi=220, bbox_inches="tight")
    figure.savefig(output / "qualitative_failure_ladder.pdf", bbox_inches="tight")
    plt.close(figure)
    (output / "qualitative_selection.txt").write_text("\n".join(stems) + "\n", encoding="utf-8")


def main() -> None:
    args = parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    summary = read_csv(args.metrics / "summary_by_budget.csv")
    rows = read_csv(args.metrics / "per_output_metrics.csv")
    plot_metric_ladder(summary, args.output)
    plot_failure_montage(args.study, rows, args.output)
    print(f"Wrote figures to {args.output}")


if __name__ == "__main__":
    main()
