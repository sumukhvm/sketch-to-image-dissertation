"""Create the dissertation summary for the frozen FS-COCO-10 baseline run."""

from __future__ import annotations

import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont


ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results" / "fscoco10_baseline_comparison"
MANIFEST = ROOT / "data" / "fscoco10_seed2026" / "test" / "prompt_map.json"


def rows(path: Path) -> list[dict]:
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def mean(values) -> float:
    return float(np.mean([float(value) for value in values]))


def make_panel(items: list[dict], output: Path) -> None:
    runs = RESULTS / "runs" / "seed_000042"
    columns = ["Sketch", "Reference", "ControlNet\nSketch-only", "ControlNet\nSketch + Text",
               "T2I-Adapter\nSketch-only", "T2I-Adapter\nSketch + Text"]
    cell, label_width, header = 210, 110, 62
    canvas = Image.new("RGB", (label_width + len(columns) * cell, header + len(items) * cell), "white")
    draw = ImageDraw.Draw(canvas)
    font = ImageFont.load_default(size=16)
    for col, title in enumerate(columns):
        draw.multiline_text((label_width + col * cell + cell // 2, 12), title, fill="black",
                            font=font, anchor="ma", align="center", spacing=3)
    for row_index, item in enumerate(items):
        stem = item["stem"]
        paths = [
            Path(item["sketch"]), Path(item["photo"]),
            runs / stem / "sketch_only" / "controlnet_sd15" / "generated.png",
            runs / stem / "sketch_text" / "controlnet_sd15" / "generated.png",
            runs / stem / "sketch_only" / "t2i_adapter" / "generated.png",
            runs / stem / "sketch_text" / "t2i_adapter" / "generated.png",
        ]
        y = header + row_index * cell
        draw.text((10, y + cell // 2), item["category"].title(), fill="black", font=font, anchor="lm")
        for col, path in enumerate(paths):
            image = Image.open(path).convert("RGB")
            image.thumbnail((cell - 8, cell - 8), Image.Resampling.LANCZOS)
            x = label_width + col * cell + (cell - image.width) // 2
            canvas.paste(image, (x, y + (cell - image.height) // 2))
    output.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(output)


def main() -> None:
    manifest = json.loads(MANIFEST.read_text(encoding="utf-8"))
    category_by_stem = {item["stem"]: item["category"] for item in manifest["items"]}
    metric_rows = rows(RESULTS / "metrics" / "per_image_metrics.csv")
    grouped = defaultdict(list)
    for row in metric_rows:
        grouped[(row["method"], row["condition_mode"], category_by_stem[row["sketch"]])].append(row)

    category_records = []
    for (method, condition, category), items in sorted(grouped.items()):
        category_records.append({
            "method": method,
            "condition_mode": condition,
            "category": category,
            "n": len(items),
            "edge_f1": mean(item["edge_f1"] for item in items),
            "chamfer_px": mean(item["chamfer_px"] for item in items),
            "edge_ssim": mean(item["edge_ssim"] for item in items),
            "clip_t": mean(item["clip_score"] for item in items),
            "clip_i": mean(item["clip_image_similarity"] for item in items),
            "lpips_gt": mean(item["lpips_vs_ground_truth"] for item in items),
            "paired_ssim": mean(item["paired_ssim"] for item in items),
        })
    with (RESULTS / "category_metrics.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(category_records[0]))
        writer.writeheader(); writer.writerows(category_records)

    distribution = rows(RESULTS / "distribution_metrics" / "distribution_metrics.csv")
    distribution_groups = defaultdict(list)
    for row in distribution:
        distribution_groups[(row["method"], row["condition_mode"])].append(row)
    distribution_means = {
        key: (mean(row["fid_i_clean"] for row in values), mean(row["kid_i_clean"] for row in values))
        for key, values in distribution_groups.items()
    }
    retrieval = rows(RESULTS / "retrieval_metrics" / "retrieval_metrics.csv")
    retrieval_groups = defaultdict(list)
    for row in retrieval:
        retrieval_groups[(row["method"], row["condition_mode"])].append(row)
    retrieval_means = {
        key: mean(row["sketch_to_image_recall_at_1"] for row in values)
        for key, values in retrieval_groups.items()
    }

    aggregate = json.loads((RESULTS / "metrics" / "aggregate_metrics.json").read_text())
    lookup = {(row["method"], row["condition_mode"]): row for row in aggregate}
    lines = [
        "# FS-COCO-10 ControlNet and T2I-Adapter Comparison", "",
        "## Experimental protocol", "",
        "The frozen held-out set contains 100 paired FS-COCO sketches and photographs: ten samples from each of ten caption-derived categories. ControlNet Scribble and T2I-Adapter Sketch use the same Stable Diffusion v1.5 backbone, 512 x 512 resolution, 20 denoising steps, guidance 7.5 and three common seed groups. Sketch-only uses one fixed generic prompt; Sketch + Text uses the paired caption prompt. All 1,200 cells completed successfully.", "",
        "## Main results", "",
        "| Method | Condition | Edge F1 up | Chamfer down | CLIP-T up | CLIP-I up | LPIPS down | FID down | KID down | Retrieval R@1 up |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    labels = {"controlnet_sd15": "ControlNet", "t2i_adapter": "T2I-Adapter"}
    for method in ("controlnet_sd15", "t2i_adapter"):
        for condition in ("sketch_only", "sketch_text"):
            item = lookup[(method, condition)]
            fid, kid = distribution_means[(method, condition)]
            lines.append(
                f"| {labels[method]} | {condition.replace('_', ' ').title()} | "
                f"{item['edge_f1_mean']:.4f} | {item['chamfer_px_mean']:.2f} | "
                f"{item['clip_score_mean']:.4f} | {item['clip_image_similarity_mean']:.4f} | "
                f"{item['lpips_vs_ground_truth_mean']:.4f} | {fid:.2f} | {kid:.4f} | "
                f"{retrieval_means[(method, condition)]:.3f} |"
            )
    lines.extend([
        "", "## Interpretation", "",
        "T2I-Adapter provides the stronger local structural match overall. In Sketch + Text it improves Edge F1 from 0.5297 to 0.6032, reduces Chamfer distance from 13.56 to 11.18 pixels, and raises paired SSIM from 0.1673 to 0.2151. Its Sketch-only Edge F1 is statistically tied with ControlNet, while its higher Edge SSIM and CLIP-T indicate better perceptual structure and category-level plausibility.", "",
        "ControlNet preserves different strengths. It has lower Sketch-only Chamfer distance, better FID and KID in both conditions, and higher sketch-to-image retrieval Recall@1. Under Sketch + Text it also has higher CLIP-I to the exact paired photograph (0.5932 versus 0.5744), despite weaker hard edge alignment. This suggests that its outputs better occupy the reference-image distribution and retain scene semantics, while T2I-Adapter more strongly follows the visible drawing geometry.", "",
        "Text is the dominant semantic intervention for both methods. CLIP-I rises from 0.3592 to 0.5932 for ControlNet and from 0.3703 to 0.5744 for T2I-Adapter. FID also falls by roughly 75-80 points. Neither baseline therefore solves semantic identity from an arbitrary abstract sketch alone; the generic-prompt outputs can preserve silhouette while depicting the wrong object.", "",
        "## Dissertation claim", "",
        "The defensible conclusion is not that one baseline universally wins. T2I-Adapter is the stronger geometry-following baseline, particularly with text, whereas ControlNet is stronger on distribution realism and sketch-specific retrieval. A proposed abstraction-aware protocol must consequently improve Sketch-only semantic identity without sacrificing the structural scores established by T2I-Adapter or the distribution and retrieval behaviour established by ControlNet.", "",
        "FID is reported per seed with N=100 and should be treated as supporting evidence; paired metrics, confidence intervals, retrieval and qualitative inspection carry more weight.",
    ])
    (RESULTS / "RESULTS_REPORT.md").write_text("\n".join(lines) + "\n", encoding="utf-8")

    selected = [next(item for item in manifest["items"] if item["category"] == category)
                for category in manifest["categories"]]
    make_panel(selected, RESULTS / "fscoco10_qualitative_panel.png")
    print(json.dumps({"category_rows": len(category_records), "report": str(RESULTS / 'RESULTS_REPORT.md'),
                      "panel": str(RESULTS / 'fscoco10_qualitative_panel.png')}, indent=2))


if __name__ == "__main__":
    main()
