#!/usr/bin/env python3
"""Evaluate persistent failure across a SwiftSketch-to-ControlNet ladder."""

from __future__ import annotations

import argparse
import csv
import json
import math
import subprocess
import sys
import zipfile
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
import cv2
from PIL import Image
from scipy import ndimage
from scipy.stats import wilcoxon


BUDGETS = (32, 27, 22, 17, 12, 8)
REDUCED_BUDGETS = BUDGETS[1:]
METRIC_DIRECTIONS = {
    "clip_image_similarity": 1.0,
    "clip_text_similarity": 1.0,
    "edge_f1": 1.0,
    "chamfer_px": -1.0,
    "lpips": -1.0,
    "category_correct": 1.0,
}


def edge_alignment_metrics(
    sketch_image: Image.Image,
    generated_image: Image.Image,
    tolerance: int = 5,
) -> dict[str, float | int]:
    sketch_gray = np.asarray(sketch_image.convert("L"))
    generated_gray = np.asarray(generated_image.convert("L"))
    sketch_mask = sketch_gray < 200
    blurred = cv2.GaussianBlur(generated_gray, (3, 3), 0)
    median = float(np.median(blurred))
    low = int(max(20, 0.66 * median))
    high = int(min(255, 1.33 * median + 20))
    generated_edges = cv2.Canny(blurred, low, high) > 0

    if sketch_mask.sum() == 0 or generated_edges.sum() == 0:
        return {
            "edge_precision": 0.0,
            "edge_recall": 0.0,
            "edge_f1": 0.0,
            "weighted_edge_f1": 0.0,
            "chamfer_px": float("inf"),
            "sketch_stroke_pixels": int(sketch_mask.sum()),
            "generated_edge_pixels": int(generated_edges.sum()),
        }

    sketch_dilated = ndimage.binary_dilation(sketch_mask, iterations=tolerance)
    generated_dilated = ndimage.binary_dilation(generated_edges, iterations=tolerance)
    precision = float(
        (generated_edges & sketch_dilated).sum() / max(generated_edges.sum(), 1)
    )
    recall = float(
        (sketch_mask & generated_dilated).sum() / max(sketch_mask.sum(), 1)
    )
    edge_f1 = float(2.0 * precision * recall / max(precision + recall, 1e-8))
    distance_to_generated = ndimage.distance_transform_edt(~generated_edges)
    distance_to_sketch = ndimage.distance_transform_edt(~sketch_mask)
    chamfer = 0.5 * (
        float(distance_to_generated[sketch_mask].mean())
        + float(distance_to_sketch[generated_edges].mean())
    )
    return {
        "edge_precision": precision,
        "edge_recall": recall,
        "edge_f1": edge_f1,
        "weighted_edge_f1": edge_f1,
        "chamfer_px": chamfer,
        "sketch_stroke_pixels": int(sketch_mask.sum()),
        "generated_edge_pixels": int(generated_edges.sum()),
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--study", type=Path)
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("/kaggle/working/swiftsketch_controlnet_evaluation"),
    )
    parser.add_argument("--device", default="auto")
    parser.add_argument("--skip-lpips", action="store_true")
    parser.add_argument("--bootstrap-samples", type=int, default=5000)
    return parser.parse_args()


def find_kaggle_study() -> Path:
    for completion in Path("/kaggle/input").rglob("completion.json"):
        payload = json.loads(completion.read_text(encoding="utf-8"))
        if payload.get("controlnet_images") == 3420:
            return completion.parent

    archives = list(Path("/kaggle/input").rglob("swiftsketch_controlnet_study.zip"))
    if not archives:
        raise FileNotFoundError("Completed SwiftSketch-ControlNet study was not mounted")
    extracted = Path("/kaggle/working/study_input")
    with zipfile.ZipFile(archives[0]) as handle:
        handle.extractall(extracted)
    completions = list(extracted.rglob("completion.json"))
    if len(completions) != 1:
        raise RuntimeError(f"Expected one completion manifest, found {len(completions)}")
    return completions[0].parent


def resolve_device(requested: str) -> str:
    if requested != "auto":
        return requested
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


class SemanticScorer:
    def __init__(self, categories: list[str], device: str):
        import open_clip

        self.device = device
        self.model, _, self.preprocess = open_clip.create_model_and_transforms(
            "ViT-B-32", pretrained="laion2b_s34b_b79k", device=device
        )
        self.tokenizer = open_clip.get_tokenizer("ViT-B-32")
        self.model.eval()
        self.text_cache: dict[str, torch.Tensor] = {}
        self.categories = categories
        prompts = [f"a photograph of {category}" for category in categories]
        self.category_features = self.encode_texts(prompts)

    @torch.no_grad()
    def encode_image(self, image: Image.Image) -> torch.Tensor:
        tensor = self.preprocess(image.convert("RGB")).unsqueeze(0).to(self.device)
        feature = self.model.encode_image(tensor)
        return feature / feature.norm(dim=-1, keepdim=True)

    @torch.no_grad()
    def encode_texts(self, texts: list[str]) -> torch.Tensor:
        tokens = self.tokenizer(texts).to(self.device)
        features = self.model.encode_text(tokens)
        return features / features.norm(dim=-1, keepdim=True)

    def encode_text(self, text: str) -> torch.Tensor:
        if text not in self.text_cache:
            self.text_cache[text] = self.encode_texts([text])
        return self.text_cache[text]

    def category_prediction(self, image_feature: torch.Tensor) -> str:
        index = int((image_feature @ self.category_features.T).argmax(dim=1).item())
        return self.categories[index]


class PerceptualScorer:
    def __init__(self, device: str, disabled: bool):
        self.available = not disabled
        if self.available:
            import lpips

            self.model = lpips.LPIPS(net="alex").to(device).eval()
            self.device = device

    @torch.no_grad()
    def score(self, image_a: Image.Image, image_b: Image.Image) -> float | str:
        if not self.available:
            return ""
        tensors = []
        for image in (image_a, image_b):
            array = np.asarray(image.convert("RGB"), dtype=np.float32) / 127.5 - 1.0
            tensors.append(torch.from_numpy(array.transpose(2, 0, 1)).unsqueeze(0).to(self.device))
        return float(self.model(tensors[0], tensors[1]).item())


def discover_rows(study: Path) -> list[tuple[Path, dict]]:
    rows = []
    for metadata_path in sorted((study / "controlnet").rglob("metadata.json")):
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        if metadata.get("status") == "ok" and (metadata_path.parent / "generated.png").exists():
            rows.append((metadata_path.parent, metadata))
    return rows


def input_sketch_path(study: Path, metadata: dict) -> Path:
    if metadata["source_kind"] == "human":
        return study / "source/human_sketches" / f"{metadata['stem']}.png"
    return (
        study / "swiftsketch_png" / f"seed_{metadata['swift_seed']:06d}" /
        f"strokes_{metadata['stroke_budget']:02d}" / f"{metadata['stem']}.png"
    )


def evaluate_outputs(study: Path, device: str, skip_lpips: bool) -> list[dict]:
    manifest = json.loads((study / "source/study_manifest.json").read_text(encoding="utf-8"))
    categories = manifest["selection"]["categories"]
    semantic = SemanticScorer(categories, device)
    perceptual = PerceptualScorer(device, skip_lpips)
    photo_features = {}
    rows = []
    discovered = discover_rows(study)
    for index, (directory, metadata) in enumerate(discovered, 1):
        stem = metadata["stem"]
        with Image.open(directory / "generated.png") as handle:
            generated = handle.convert("RGB")
        with Image.open(study / "source/photos" / f"{stem}.png") as handle:
            photo = handle.convert("RGB").resize(generated.size, Image.Resampling.LANCZOS)
        with Image.open(input_sketch_path(study, metadata)) as handle:
            sketch = handle.convert("RGB").resize(generated.size, Image.Resampling.LANCZOS)

        generated_feature = semantic.encode_image(generated)
        if stem not in photo_features:
            photo_features[stem] = semantic.encode_image(photo)
        text_feature = semantic.encode_text(metadata["evaluation_prompt"])
        predicted = semantic.category_prediction(generated_feature)
        structural = edge_alignment_metrics(sketch, generated)
        row = {
            "stem": stem,
            "category": metadata["category"],
            "condition_mode": metadata["condition_mode"],
            "source_kind": metadata["source_kind"],
            "swift_seed": metadata["swift_seed"] if metadata["swift_seed"] is not None else "",
            "stroke_budget": metadata["stroke_budget"] if metadata["stroke_budget"] is not None else "",
            "diffusion_seed": metadata["diffusion_seed"],
            "generation_seed": metadata["generation_seed"],
            "image_path": str(directory / "generated.png"),
            "clip_image_similarity": float((generated_feature @ photo_features[stem].T).item()),
            "clip_text_similarity": float((generated_feature @ text_feature.T).item()),
            "category_prediction": predicted,
            "category_correct": float(predicted == metadata["category"]),
            "lpips": perceptual.score(generated, photo),
            **structural,
        }
        rows.append(row)
        if index % 50 == 0 or index == len(discovered):
            print(f"evaluated {index}/{len(discovered)}", flush=True)
    return rows


def bootstrap_ci(values: np.ndarray, samples: int, seed: int) -> tuple[float, float]:
    rng = np.random.default_rng(seed)
    draws = rng.choice(values, size=(samples, len(values)), replace=True).mean(axis=1)
    return float(np.quantile(draws, 0.025)), float(np.quantile(draws, 0.975))


def holm_adjust(p_values: list[float]) -> list[float]:
    order = np.argsort(p_values)
    adjusted = np.empty(len(p_values), dtype=np.float64)
    running = 0.0
    total = len(p_values)
    for rank, index in enumerate(order):
        value = min(1.0, (total - rank) * p_values[index])
        running = max(running, value)
        adjusted[index] = running
    return adjusted.tolist()


def paired_effects(rows: list[dict], bootstrap_samples: int) -> list[dict]:
    swift = [row for row in rows if row["source_kind"] == "swiftsketch"]
    indexed = {
        (row["condition_mode"], row["stem"], int(row["swift_seed"]),
         int(row["diffusion_seed"]), int(row["stroke_budget"])): row
        for row in swift
    }
    effects = []
    for condition_mode in ("sketch_only", "sketch_text"):
        for metric, direction in METRIC_DIRECTIONS.items():
            family = []
            for budget in REDUCED_BUDGETS:
                by_stem = defaultdict(list)
                for key, candidate in indexed.items():
                    mode, stem, swift_seed, diffusion_seed, candidate_budget = key
                    if mode != condition_mode or candidate_budget != budget:
                        continue
                    reference = indexed[(mode, stem, swift_seed, diffusion_seed, 32)]
                    if candidate[metric] == "" or reference[metric] == "":
                        continue
                    # Positive values always mean degradation from 32 strokes.
                    degradation = direction * (float(reference[metric]) - float(candidate[metric]))
                    by_stem[stem].append(degradation)
                source_effects = np.asarray(
                    [np.mean(values) for values in by_stem.values()], dtype=np.float64
                )
                low, high = bootstrap_ci(source_effects, bootstrap_samples, 2026 + budget)
                try:
                    p_value = (
                        1.0
                        if np.allclose(source_effects, 0.0)
                        else float(wilcoxon(source_effects, alternative="greater").pvalue)
                    )
                except ValueError:
                    p_value = 1.0
                if not np.isfinite(p_value):
                    p_value = 1.0
                family.append({
                    "condition_mode": condition_mode,
                    "metric": metric,
                    "stroke_budget": budget,
                    "n_sources": len(source_effects),
                    "mean_degradation_from_32": float(source_effects.mean()),
                    "ci_low": low,
                    "ci_high": high,
                    "wilcoxon_one_sided_p": p_value,
                })
            adjusted = holm_adjust([record["wilcoxon_one_sided_p"] for record in family])
            for record, corrected in zip(family, adjusted):
                record["holm_p"] = corrected
                record["significant_degradation"] = bool(
                    corrected < 0.05 and record["ci_low"] > 0
                )
            effects.extend(family)
    return effects


def persistent_onsets(effects: list[dict]) -> list[dict]:
    output = []
    families = defaultdict(dict)
    for record in effects:
        families[(record["condition_mode"], record["metric"])][record["stroke_budget"]] = record
    for (condition_mode, metric), records in sorted(families.items()):
        onset = None
        for index, budget in enumerate(REDUCED_BUDGETS):
            lower = REDUCED_BUDGETS[index:]
            if all(records[value]["significant_degradation"] for value in lower):
                onset = budget
                break
        output.append({
            "condition_mode": condition_mode,
            "metric": metric,
            "persistent_failure_onset": onset,
            "definition": "highest reduced budget from which all lower budgets significantly degrade from paired 32-stroke output",
        })
    return output


def aggregate(rows: list[dict]) -> list[dict]:
    groups = defaultdict(list)
    for row in rows:
        key = (row["condition_mode"], row["source_kind"], row["stroke_budget"])
        groups[key].append(row)
    output = []
    metrics = list(METRIC_DIRECTIONS)
    for (mode, kind, budget), selected in sorted(groups.items(), key=str):
        record = {
            "condition_mode": mode,
            "source_kind": kind,
            "stroke_budget": budget,
            "n": len(selected),
        }
        for metric in metrics:
            values = [float(row[metric]) for row in selected if row[metric] != "" and math.isfinite(float(row[metric]))]
            record[f"{metric}_mean"] = float(np.mean(values)) if values else ""
            record[f"{metric}_std"] = float(np.std(values)) if values else ""
        output.append(record)
    return output


def write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    args = parse_args()
    if args.study is None:
        subprocess.run(
            [
                sys.executable,
                "-m",
                "pip",
                "install",
                "-q",
                "open_clip_torch>=2.29,<3",
                "lpips>=0.1.4,<0.2",
            ],
            check=True,
        )
        args.study = find_kaggle_study()
    print(json.dumps({"study": str(args.study), "output": str(args.output)}, indent=2), flush=True)
    device = resolve_device(args.device)
    args.output.mkdir(parents=True, exist_ok=True)
    rows = evaluate_outputs(args.study, device, args.skip_lpips)
    effects = paired_effects(rows, args.bootstrap_samples)
    onsets = persistent_onsets(effects)
    summary = aggregate(rows)
    write_csv(args.output / "per_output_metrics.csv", rows)
    write_csv(args.output / "summary_by_budget.csv", summary)
    write_csv(args.output / "paired_effects_from_32.csv", effects)
    (args.output / "persistent_failure_onsets.json").write_text(
        json.dumps(onsets, indent=2) + "\n", encoding="utf-8"
    )
    (args.output / "evaluation_manifest.json").write_text(json.dumps({
        "status": "complete",
        "study": str(args.study.resolve()),
        "device": device,
        "outputs_evaluated": len(rows),
        "stroke_reference": 32,
        "inference": "source-level paired bootstrap and one-sided Wilcoxon with Holm correction",
        "hard_threshold_used": False,
    }, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"outputs": len(rows), "failure_onsets": onsets}, indent=2))


if __name__ == "__main__":
    main()
