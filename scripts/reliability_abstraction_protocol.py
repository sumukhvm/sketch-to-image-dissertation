"""
Reliability-Aware Partial Abstraction Protocol (RAP)
====================================================

This protocol is a second, independent abstraction protocol for the
dissertation. It is inspired by two sketch generation papers, but keeps the
implementation lightweight enough to run locally without trained diffusion,
StyleGAN, CLIP, or FG-SBIR checkpoints.

Paper inspirations:
  [A] Koley et al. 2023, "Picture that Sketch" (arXiv:2303.11162)
      - Partial-aware augmentation: partial sketches should condition fewer
        fine-grained generative degrees of freedom.
      - Fine-grained sketch-photo association: useful sketch signals are not
        all equally reliable.

  [B] Koley et al. 2024, "It's All About Your Sketch" (arXiv:2403.07234)
      - Abstract sketches need abstraction-aware conditioning instead of a
        single fixed spatial guidance strength.
      - Adaptive timestep sampling can bias generation toward high-level
        semantics for abstract inputs.

Novel contribution in this repository:
  RAP turns a sketch into an end-to-end condition pack:
    1. an abstracted sketch,
    2. a per-pixel reliability map,
    3. a reliability-weighted conditioning sketch,
    4. a diffusion/control schedule with timestep skew, guidance scale, and
       partial-latent-token budget.

The resulting protocol is useful for the dissertation because it supports
controlled robustness experiments and directly produces metadata for an
abstraction-aware conditioning strategy.
"""

from dataclasses import dataclass
from pathlib import Path
import json
import math
import random

import numpy as np
from PIL import Image, ImageDraw, ImageFilter
from scipy import ndimage


def _clip01(value):
    return float(np.clip(value, 0.0, 1.0))


def _seed(seed):
    if seed is not None:
        np.random.seed(seed)
        random.seed(seed)


def _as_rgb(sketch_pil):
    return sketch_pil.convert("RGB")


def _to_gray(arr):
    if arr.ndim == 3:
        gray = (
            0.299 * arr[..., 0].astype(np.float32)
            + 0.587 * arr[..., 1].astype(np.float32)
            + 0.114 * arr[..., 2].astype(np.float32)
        )
        return np.clip(gray, 0, 255).astype(np.uint8)
    return arr.copy()


def _stroke_mask(gray, threshold=200):
    return gray < threshold


@dataclass
class ComponentInfo:
    label: int
    area: int
    bbox: tuple
    centroid: tuple
    reliability: float
    length_score: float
    centrality_score: float
    support_score: float


@dataclass
class ReliabilityAnalysis:
    reliability_map: np.ndarray
    stroke_mask: np.ndarray
    labels: np.ndarray
    components: list
    metrics: dict


RAP_LEVELS = [
    {
        "name": "faithful",
        "target_abstraction": 0.00,
        "partial_fraction": 1.00,
        "drift": 0.00,
        "erasure": 0.00,
        "quality": 0.00,
    },
    {
        "name": "reliable_partial",
        "target_abstraction": 0.25,
        "partial_fraction": 0.78,
        "drift": 0.16,
        "erasure": 0.12,
        "quality": 0.12,
    },
    {
        "name": "semantic_shorthand",
        "target_abstraction": 0.50,
        "partial_fraction": 0.55,
        "drift": 0.32,
        "erasure": 0.28,
        "quality": 0.28,
    },
    {
        "name": "ambiguous_intent",
        "target_abstraction": 0.72,
        "partial_fraction": 0.36,
        "drift": 0.48,
        "erasure": 0.46,
        "quality": 0.46,
    },
    {
        "name": "minimal_cue",
        "target_abstraction": 0.90,
        "partial_fraction": 0.22,
        "drift": 0.62,
        "erasure": 0.62,
        "quality": 0.62,
    },
]


class SketchReliabilityAnalyzer:
    """
    Estimates which strokes in a sketch are reliable enough to be used as
    spatial conditioning.

    The score is training-free and component-based. Long, central, supported
    components are treated as structural intent; tiny isolated components are
    treated as uncertain detail. This gives the protocol a concrete notion of
    "what to keep" when making partial sketches.
    """

    def __init__(self, stroke_threshold=200):
        self.stroke_threshold = stroke_threshold

    def analyze(self, sketch_pil):
        arr = np.array(_as_rgb(sketch_pil))
        gray = _to_gray(arr)
        mask = _stroke_mask(gray, self.stroke_threshold)
        h, w = mask.shape
        total_pixels = h * w
        stroke_pixels = int(mask.sum())

        labels = np.zeros_like(gray, dtype=np.int32)
        reliability_map = np.zeros_like(gray, dtype=np.float32)
        components = []

        if stroke_pixels == 0:
            return ReliabilityAnalysis(
                reliability_map=reliability_map,
                stroke_mask=mask,
                labels=labels,
                components=components,
                metrics={
                    "stroke_pixels": 0,
                    "stroke_density": 0.0,
                    "component_count": 0,
                    "mean_reliability": 0.0,
                    "continuity": 0.0,
                    "balance": 0.0,
                    "density_score": 0.0,
                    "reliability_score": 0.0,
                    "estimated_abstraction": 1.0,
                },
            )

        labels, num_labels = ndimage.label(mask)

        diag = math.sqrt(h * h + w * w)
        max_center_dist = math.sqrt((h / 2.0) ** 2 + (w / 2.0) ** 2)
        support = ndimage.gaussian_filter(
            mask.astype(np.float32),
            sigma=max(1.0, min(h, w) / 64.0),
        )

        large_component_pixels = 0

        for label in range(1, num_labels + 1):
            comp_mask = labels == label
            ys, xs = np.where(comp_mask)
            area = int(len(xs))
            if area <= 0:
                continue

            x = int(xs.min())
            y = int(ys.min())
            bw = int(xs.max() - xs.min() + 1)
            bh = int(ys.max() - ys.min() + 1)
            cx = float(xs.mean())
            cy = float(ys.mean())

            bbox_diag = math.sqrt(bw * bw + bh * bh)
            length_score = _clip01(bbox_diag / max(diag * 0.45, 1.0))
            area_score = _clip01(math.sqrt(area) / max(diag * 0.12, 1.0))
            center_dist = math.sqrt((cx - w / 2.0) ** 2 + (cy - h / 2.0) ** 2)
            centrality_score = _clip01(1.0 - center_dist / max(max_center_dist, 1.0))
            support_score = _clip01(float(support[comp_mask].mean()) * 3.0)

            reliability = _clip01(
                0.40 * length_score
                + 0.25 * area_score
                + 0.20 * centrality_score
                + 0.15 * support_score
            )

            reliability_map[comp_mask] = reliability
            if area >= max(6, int(stroke_pixels * 0.015)):
                large_component_pixels += area

            components.append(
                ComponentInfo(
                    label=label,
                    area=area,
                    bbox=(x, y, bw, bh),
                    centroid=(float(cx), float(cy)),
                    reliability=reliability,
                    length_score=length_score,
                    centrality_score=centrality_score,
                    support_score=support_score,
                )
            )

        soft_reliability = ndimage.gaussian_filter(
            reliability_map,
            sigma=max(1.0, min(h, w) / 96.0),
        )
        reliability_map = np.maximum(reliability_map, soft_reliability * 0.65)
        reliability_map = np.clip(reliability_map, 0.0, 1.0).astype(np.float32)

        mean_reliability = float(reliability_map[mask].mean())
        stroke_density = stroke_pixels / float(total_pixels)
        continuity = large_component_pixels / float(max(stroke_pixels, 1))
        balance = self._quadrant_balance(mask)

        # Clean sketches usually have enough strokes to describe intent, but not
        # so many that the image behaves like an edge map or texture map.
        ideal_density = 0.08
        density_score = _clip01(1.0 - abs(stroke_density - ideal_density) / ideal_density)

        reliability_score = _clip01(
            0.35 * mean_reliability
            + 0.25 * continuity
            + 0.20 * balance
            + 0.20 * density_score
        )

        metrics = {
            "stroke_pixels": stroke_pixels,
            "stroke_density": float(stroke_density),
            "component_count": int(len(components)),
            "mean_reliability": float(mean_reliability),
            "continuity": float(continuity),
            "balance": float(balance),
            "density_score": float(density_score),
            "reliability_score": float(reliability_score),
            "estimated_abstraction": float(1.0 - reliability_score),
        }

        return ReliabilityAnalysis(
            reliability_map=reliability_map,
            stroke_mask=mask,
            labels=labels,
            components=components,
            metrics=metrics,
        )

    @staticmethod
    def _quadrant_balance(mask):
        ys, xs = np.where(mask)
        if len(xs) == 0:
            return 0.0

        y_mid = (float(ys.min()) + float(ys.max())) / 2.0
        x_mid = (float(xs.min()) + float(xs.max())) / 2.0
        quadrants = np.array(
            [
                ((ys < y_mid) & (xs < x_mid)).sum(),
                ((ys < y_mid) & (xs >= x_mid)).sum(),
                ((ys >= y_mid) & (xs < x_mid)).sum(),
                ((ys >= y_mid) & (xs >= x_mid)).sum(),
            ],
            dtype=np.float32,
        )
        quadrants /= quadrants.sum() + 1e-8
        uniform = np.full(4, 0.25, dtype=np.float32)
        tv_distance = np.abs(quadrants - uniform).sum() / 2.0
        return _clip01(1.0 - tv_distance / 0.75)


class ReliabilityAwareAbstractionProtocol:
    """
    End-to-end reliability-aware abstraction generator.

    Main usage:
        protocol = ReliabilityAwareAbstractionProtocol()
        results = protocol.generate_levels(sketch)
        protocol.save_results(results, "results/rap_test")
    """

    def __init__(self, resolution=512, default_seed=42, stroke_threshold=200):
        self.resolution = resolution
        self.default_seed = default_seed
        self.analyzer = SketchReliabilityAnalyzer(stroke_threshold=stroke_threshold)

    def generate_levels(self, sketch_pil, levels=None, seed=None):
        if levels is None:
            levels = RAP_LEVELS

        base_seed = self.default_seed if seed is None else seed
        sketch = _as_rgb(sketch_pil)
        if sketch.size != (self.resolution, self.resolution):
            sketch = sketch.resize((self.resolution, self.resolution), Image.LANCZOS)

        original_analysis = self.analyzer.analyze(sketch)
        results = []

        for index, level in enumerate(levels):
            level_seed = base_seed + index * 100
            _seed(level_seed)

            target_abstraction = _clip01(level["target_abstraction"])
            partial = self._apply_reliability_partial(
                sketch,
                original_analysis,
                keep_fraction=_clip01(level["partial_fraction"]),
                target_abstraction=target_abstraction,
                seed=level_seed + 1,
            )
            partial = self._apply_reliability_erasure(
                partial,
                erasure_level=_clip01(level["erasure"]),
                seed=level_seed + 2,
            )
            partial = self._apply_reliability_drift(
                partial,
                drift_level=_clip01(level["drift"]),
                seed=level_seed + 3,
            )
            partial = self._apply_quality_degradation(
                partial,
                quality_level=_clip01(level["quality"]),
                seed=level_seed + 4,
            )

            output_analysis = self.analyzer.analyze(partial)
            reliability_image = self._reliability_to_image(output_analysis.reliability_map)
            weighted_sketch = self._make_weighted_condition(partial, output_analysis)
            plan = self.build_conditioning_plan(
                target_abstraction=target_abstraction,
                reliability_score=output_analysis.metrics["reliability_score"],
                partial_fraction=_clip01(level["partial_fraction"]),
            )

            results.append(
                {
                    "name": level["name"],
                    "sketch": partial,
                    "reliability_map": reliability_image,
                    "weighted_sketch": weighted_sketch,
                    "params": {
                        "target_abstraction": target_abstraction,
                        "partial_fraction": _clip01(level["partial_fraction"]),
                        "drift": _clip01(level["drift"]),
                        "erasure": _clip01(level["erasure"]),
                        "quality": _clip01(level["quality"]),
                    },
                    "metrics": output_analysis.metrics,
                    "conditioning_plan": plan,
                }
            )

        return results

    def score_sketch(self, sketch_pil):
        sketch = _as_rgb(sketch_pil)
        if sketch.size != (self.resolution, self.resolution):
            sketch = sketch.resize((self.resolution, self.resolution), Image.LANCZOS)
        analysis = self.analyzer.analyze(sketch)
        abstraction = analysis.metrics["estimated_abstraction"]
        plan = self.build_conditioning_plan(
            target_abstraction=abstraction,
            reliability_score=analysis.metrics["reliability_score"],
            partial_fraction=1.0 - abstraction,
        )
        return {
            "metrics": analysis.metrics,
            "conditioning_plan": plan,
            "reliability_map": self._reliability_to_image(analysis.reliability_map),
            "weighted_sketch": self._make_weighted_condition(sketch, analysis),
        }

    def build_conditioning_plan(
        self,
        target_abstraction,
        reliability_score,
        partial_fraction,
        num_train_timesteps=1000,
    ):
        abstraction = _clip01(0.70 * target_abstraction + 0.30 * (1.0 - reliability_score))
        omega = _clip01(0.20 + 0.60 * abstraction)
        control_scale = float(np.clip(1.0 - 0.68 * abstraction, 0.30, 1.00))

        # Inspired by the 2023 partial-latent idea: more partial sketches should
        # influence fewer fine-detail degrees of freedom.
        latent_tokens = int(np.clip(round(3 + 7 * partial_fraction), 3, 10))

        pdf = self.timestep_pdf(omega, num_train_timesteps)
        third = num_train_timesteps // 3
        timestep_mass = {
            "early": float(pdf[:third].sum()),
            "middle": float(pdf[third : 2 * third].sum()),
            "late": float(pdf[2 * third :].sum()),
        }

        return {
            "abstraction_score": float(abstraction),
            "reliability_score": float(_clip01(reliability_score)),
            "omega": float(omega),
            "control_scale": float(control_scale),
            "control_start_fraction": float(np.clip(0.03 + 0.12 * abstraction, 0.0, 0.35)),
            "control_end_fraction": float(np.clip(0.98 - 0.30 * abstraction, 0.55, 1.0)),
            "adapter_mix": float(np.clip(0.25 + 0.55 * abstraction, 0.25, 0.85)),
            "latent_tokens": latent_tokens,
            "timestep_mass": timestep_mass,
            "recommended_condition": "weighted_sketch",
            "auxiliary_condition": "reliability_map",
        }

    @staticmethod
    def timestep_pdf(omega, num_train_timesteps=1000):
        omega = _clip01(omega)
        t = np.arange(num_train_timesteps, dtype=np.float64)
        denom = max(num_train_timesteps - 1, 1)
        pdf = 1.0 - omega * np.cos(np.pi * t / denom)
        pdf = np.maximum(pdf, 1e-8)
        pdf /= pdf.sum()
        return pdf

    def sample_timesteps(self, omega, count, seed=None, num_train_timesteps=1000):
        rng = np.random.default_rng(seed)
        pdf = self.timestep_pdf(omega, num_train_timesteps)
        sampled = rng.choice(np.arange(num_train_timesteps), size=count, replace=True, p=pdf)
        return np.sort(sampled).astype(int)

    def save_results(self, results, output_dir):
        out = Path(output_dir)
        out.mkdir(parents=True, exist_ok=True)
        summary = []

        for index, result in enumerate(results):
            stem = f"{index:02d}_{result['name']}"
            sketch_path = out / f"{stem}_sketch.png"
            reliability_path = out / f"{stem}_reliability.png"
            weighted_path = out / f"{stem}_weighted_condition.png"

            result["sketch"].save(sketch_path)
            result["reliability_map"].save(reliability_path)
            result["weighted_sketch"].save(weighted_path)

            summary.append(
                {
                    "name": result["name"],
                    "params": result["params"],
                    "metrics": result["metrics"],
                    "conditioning_plan": result["conditioning_plan"],
                    "files": {
                        "sketch": str(sketch_path),
                        "reliability_map": str(reliability_path),
                        "weighted_sketch": str(weighted_path),
                    },
                }
            )

        summary_path = out / "rap_summary.json"
        summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
        return summary_path

    def _apply_reliability_partial(
        self,
        sketch_pil,
        analysis,
        keep_fraction,
        target_abstraction,
        seed=None,
    ):
        _seed(seed)
        arr = np.array(_as_rgb(sketch_pil))
        result = np.full_like(arr, 255)
        stroke = analysis.stroke_mask
        if not analysis.components or keep_fraction >= 0.999:
            return sketch_pil.copy()

        total_area = sum(comp.area for comp in analysis.components)
        target_area = max(1, int(total_area * keep_fraction))

        ordered = sorted(
            analysis.components,
            key=lambda comp: comp.reliability + np.random.uniform(0.0, 0.015),
            reverse=True,
        )

        keep_mask = np.zeros(stroke.shape, dtype=bool)
        kept_area = 0
        for comp in ordered:
            comp_mask = analysis.labels == comp.label
            keep_mask |= comp_mask
            kept_area += comp.area
            if kept_area >= target_area:
                break

        final_mask = np.zeros(stroke.shape, dtype=bool)
        for comp in ordered:
            comp_mask = keep_mask & (analysis.labels == comp.label)
            if not comp_mask.any():
                continue
            thin_probability = min(
                0.62,
                target_abstraction * (0.12 + 0.58 * (1.0 - comp.reliability)),
            )
            pixel_keep = np.random.random(stroke.shape) > thin_probability
            final_mask |= comp_mask & pixel_keep

        result[final_mask] = arr[final_mask]
        return Image.fromarray(result)

    def _apply_reliability_erasure(self, sketch_pil, erasure_level, seed=None):
        _seed(seed)
        if erasure_level < 0.01:
            return sketch_pil.copy()

        arr = np.array(_as_rgb(sketch_pil))
        h, w = arr.shape[:2]
        analysis = self.analyzer.analyze(sketch_pil)
        stroke = analysis.stroke_mask
        if int(stroke.sum()) == 0:
            return sketch_pil.copy()

        candidates = self._region_candidates(h, w, erasure_level)
        best_name = None
        best_mask = None
        best_score = float("inf")

        for name, mask in candidates:
            affected = mask & stroke
            affected_count = int(affected.sum())
            if affected_count < max(4, int(stroke.sum() * 0.03)):
                continue
            average_reliability = float(analysis.reliability_map[affected].mean())
            area_fraction = affected_count / float(max(stroke.sum(), 1))
            score = average_reliability - 0.10 * area_fraction
            if score < best_score:
                best_name = name
                best_mask = mask
                best_score = score

        if best_mask is None:
            return sketch_pil.copy()

        reliability_threshold = 0.30 + 0.58 * erasure_level
        erase = best_mask & stroke & (analysis.reliability_map <= reliability_threshold)
        if int(erase.sum()) < max(3, int(stroke.sum() * 0.02)):
            erase = best_mask & stroke

        result = arr.copy()
        result[erase] = 255
        _ = best_name  # Kept for debugger/readability without changing output.
        return Image.fromarray(result)

    @staticmethod
    def _region_candidates(h, w, level):
        masks = []
        strength = _clip01(level)

        bottom = np.zeros((h, w), dtype=bool)
        bottom[int(h * (1.0 - 0.55 * strength)) :, :] = True
        masks.append(("bottom", bottom))

        right = np.zeros((h, w), dtype=bool)
        right[:, int(w * (1.0 - 0.55 * strength)) :] = True
        masks.append(("right", right))

        top = np.zeros((h, w), dtype=bool)
        top[: int(h * 0.45 * strength), :] = True
        masks.append(("top", top))

        left = np.zeros((h, w), dtype=bool)
        left[:, : int(w * 0.45 * strength)] = True
        masks.append(("left", left))

        center = np.zeros((h, w), dtype=bool)
        cy, cx = h // 2, w // 2
        rh = int(h * 0.25 * strength)
        rw = int(w * 0.25 * strength)
        center[max(0, cy - rh) : min(h, cy + rh), max(0, cx - rw) : min(w, cx + rw)] = True
        masks.append(("center", center))

        quadrants = [
            ("top_left", (0, h // 2, 0, w // 2)),
            ("top_right", (0, h // 2, w // 2, w)),
            ("bottom_left", (h // 2, h, 0, w // 2)),
            ("bottom_right", (h // 2, h, w // 2, w)),
        ]
        for name, (y1, y2, x1, x2) in quadrants:
            q = np.zeros((h, w), dtype=bool)
            q[y1:y2, x1:x2] = True
            masks.append((name, q))

        diagonal = np.zeros((h, w), dtype=bool)
        half_width = max(1, int(w * 0.18 * strength))
        for y in range(h):
            x_center = int(w * y / max(h - 1, 1))
            diagonal[y, max(0, x_center - half_width) : min(w, x_center + half_width)] = True
        masks.append(("diagonal", diagonal))

        return masks

    def _apply_reliability_drift(self, sketch_pil, drift_level, seed=None):
        _seed(seed)
        if drift_level < 0.01:
            return sketch_pil.copy()

        arr = np.array(_as_rgb(sketch_pil))
        h, w = arr.shape[:2]
        analysis = self.analyzer.analyze(sketch_pil)
        if not analysis.components:
            return sketch_pil.copy()

        result = np.full_like(arr, 255)
        for comp in analysis.components:
            comp_mask = analysis.labels == comp.label
            ys, xs = np.where(comp_mask)
            if len(xs) == 0:
                continue

            reliability_gate = 0.35 + 0.75 * (1.0 - comp.reliability)
            amount = drift_level * reliability_gate
            max_translate = amount * max(h, w) * 0.055
            max_rotate = amount * 18.0

            cx, cy = comp.centroid
            tx = np.random.uniform(-max_translate, max_translate)
            ty = np.random.uniform(-max_translate, max_translate)
            angle = math.radians(np.random.uniform(-max_rotate, max_rotate))
            cos_a = math.cos(angle)
            sin_a = math.sin(angle)

            new_xs = np.round(cx + cos_a * (xs - cx) - sin_a * (ys - cy) + tx).astype(int)
            new_ys = np.round(cy + sin_a * (xs - cx) + cos_a * (ys - cy) + ty).astype(int)

            valid = (new_xs >= 0) & (new_xs < w) & (new_ys >= 0) & (new_ys < h)
            result[new_ys[valid], new_xs[valid]] = arr[ys[valid], xs[valid]]

        return Image.fromarray(result)

    @staticmethod
    def _apply_quality_degradation(sketch_pil, quality_level, seed=None):
        _seed(seed)
        if quality_level < 0.01:
            return sketch_pil.copy()

        arr = np.array(_as_rgb(sketch_pil)).astype(np.float32)
        blur_kernel = max(1, int(quality_level * 6)) | 1
        if blur_kernel > 1:
            blurred = Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8)).filter(
                ImageFilter.GaussianBlur(radius=blur_kernel / 2.0)
            )
            arr = np.array(blurred).astype(np.float32)

        noise_sigma = quality_level * 38.0
        arr += np.random.normal(0, noise_sigma, arr.shape).astype(np.float32)

        contrast = 1.0 - 0.42 * quality_level
        arr = (arr - 255.0) * contrast + 255.0
        arr = np.clip(arr, 0, 255).astype(np.uint8)
        return Image.fromarray(arr)

    @staticmethod
    def _reliability_to_image(reliability_map):
        arr = np.clip(reliability_map * 255.0, 0, 255).astype(np.uint8)
        return Image.fromarray(arr)

    def _make_weighted_condition(self, sketch_pil, analysis):
        arr = np.array(_as_rgb(sketch_pil))
        gray = _to_gray(arr)
        stroke = _stroke_mask(gray, self.analyzer.stroke_threshold)

        weighted = np.full_like(arr, 255)
        values = 255.0 - 230.0 * analysis.reliability_map
        values = np.clip(values, 25, 230).astype(np.uint8)
        for channel in range(3):
            weighted[..., channel][stroke] = values[stroke]
        return Image.fromarray(weighted)


def _make_demo_sketch(size=256):
    img = Image.new("RGB", (size, size), "white")
    draw = ImageDraw.Draw(img)
    draw.rectangle([size // 5, size // 3, 4 * size // 5, 5 * size // 6], outline="black", width=4)
    draw.polygon(
        [
            (size // 5, size // 3),
            (size // 2, size // 7),
            (4 * size // 5, size // 3),
        ],
        outline="black",
        width=4,
    )
    draw.rectangle([size // 2 - 18, size // 2, size // 2 + 18, 5 * size // 6], outline="black", width=2)
    draw.rectangle([size // 4, size // 2, size // 4 + 28, size // 2 + 28], outline="black", width=2)
    draw.rectangle([3 * size // 4 - 28, size // 2, 3 * size // 4, size // 2 + 28], outline="black", width=2)
    for offset in range(0, 44, 11):
        draw.arc([size // 2 - 54 + offset, size // 3 + 18, size // 2 + 54 + offset, size // 3 + 72], 200, 330, fill="black", width=1)
    return img


if __name__ == "__main__":
    print("=" * 72)
    print("RELIABILITY-AWARE PARTIAL ABSTRACTION PROTOCOL (RAP) SELF-TEST")
    print("=" * 72)

    script_dir = Path(__file__).resolve().parent
    output_dir = script_dir.parent / "results" / "rap_test"

    protocol = ReliabilityAwareAbstractionProtocol(resolution=256, default_seed=7)
    demo = _make_demo_sketch(256)
    output_dir.mkdir(parents=True, exist_ok=True)
    demo.save(output_dir / "00_input_sketch.png")

    results = protocol.generate_levels(demo, seed=7)
    summary_path = protocol.save_results(results, output_dir)

    print(f"\nOutputs saved to: {output_dir}")
    print(f"Summary saved to: {summary_path}")
    print()
    print(f"{'level':<20} {'rel':>6} {'abs':>6} {'scale':>7} {'omega':>7} {'tokens':>7}")
    print("-" * 62)
    for item in results:
        plan = item["conditioning_plan"]
        print(
            f"{item['name']:<20} "
            f"{item['metrics']['reliability_score']:>6.3f} "
            f"{plan['abstraction_score']:>6.3f} "
            f"{plan['control_scale']:>7.3f} "
            f"{plan['omega']:>7.3f} "
            f"{plan['latent_tokens']:>7d}"
        )

    print("\nRAP self-test complete.")
