"""
Nuanced Multi-Domain Abstraction Protocol (NMAP)
================================================

NMAP is a stronger abstraction protocol for the dissertation. It keeps the
training-free reliability idea from RAP, then adds image-domain and
colorization-inspired condition channels that can be used directly by
ControlNet, T2I-Adapter, Readout Guidance, or the proposed method.

Paper inspirations:
  [1] Learning Deep Sketch Abstraction (arXiv:1804.04804)
      - Treat abstraction as a recognizability/stroke-budget tradeoff.
      - Use stroke/component saliency to decide what can be removed.

  [2] Mastering Sketching: Adversarial Augmentation for Structured Prediction
      (arXiv:1703.08966)
      - Rough sketches should be simplified toward cleaner line structure.
      - Structure-aware simplification is useful before generation.

  [3] Holistically-Nested Edge Detection (arXiv:1504.06375) and
      Difference-of-Gaussians/XDoG style image abstraction
      - Multi-scale boundaries carry object structure across abstraction levels.

  [4] Cutout (arXiv:1708.04552) and GridMask (arXiv:2001.04086)
      - Structured information removal makes conditioning robust to missing
        sketch regions instead of only random pixel noise.

  [5] Reference-Based Sketch Image Colorization (arXiv:2005.05207)
      - Sparse, low-frequency color hints can compensate for sketch information
        scarcity without forcing exact texture.

  [6] Learning to Shadow Hand-drawn Sketches (arXiv:2002.11812)
      - Shadow-like tonal hints communicate coarse 3D/layout cues from lines.

Novel contribution in this repository:
  NMAP produces an end-to-end condition pack for each abstraction level:
    1. an abstracted line sketch,
    2. a per-pixel reliability/saliency map,
    3. a shape field for no-text sketch-only generation,
    4. a sparse color hint map,
    5. a soft shadow/depth hint map,
    6. a fused multi-condition RGB image,
    7. a diffusion conditioning plan with MPS-friendly training guidance.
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
        random.seed(seed)
        np.random.seed(seed)


def _as_rgb(image):
    return image.convert("RGB")


def _to_gray(arr):
    if arr.ndim == 2:
        return arr.astype(np.uint8)
    gray = (
        0.299 * arr[..., 0].astype(np.float32)
        + 0.587 * arr[..., 1].astype(np.float32)
        + 0.114 * arr[..., 2].astype(np.float32)
    )
    return np.clip(gray, 0, 255).astype(np.uint8)


def _normalize_sketch_polarity(image, ink_threshold=0.08):
    """Return a black-ink-on-white sketch regardless of input colors.

    Inspired by absketch's robust loader: estimate the background from the image
    border, then treat color distance from that background as ink. This fixes
    red-on-black and other nonstandard sketch inputs without needing cv2.
    """
    img = _as_rgb(image)
    arr = np.asarray(img, dtype=np.float32) / 255.0
    border = np.concatenate([arr[0], arr[-1], arr[:, 0], arr[:, -1]], axis=0)
    background = np.median(border, axis=0)
    ink = np.linalg.norm(arr - background[None, None], axis=2)
    max_ink = float(ink.max())
    if max_ink < 1e-6:
        return Image.new("RGB", img.size, "white")
    ink = ink / max_ink
    mask = ink > float(ink_threshold)
    result = np.full(arr.shape, 255, dtype=np.uint8)
    result[mask] = 0
    return Image.fromarray(result)


def _stroke_mask(gray, threshold=210):
    return gray < threshold


def _normalize_map(values):
    values = values.astype(np.float32)
    lo = float(values.min())
    hi = float(values.max())
    if hi - lo < 1e-8:
        return np.zeros_like(values, dtype=np.float32)
    return (values - lo) / (hi - lo)


def _safe_quantile(values, q, default=1.0):
    values = values[np.isfinite(values)]
    if values.size == 0:
        return float(default)
    return float(np.quantile(values, q))


@dataclass
class NuancedComponent:
    label: int
    area: int
    bbox: tuple
    centroid: tuple
    saliency: float
    span_score: float
    area_score: float
    centrality_score: float
    support_score: float
    junction_score: float


@dataclass
class NuancedAnalysis:
    reliability_map: np.ndarray
    stroke_mask: np.ndarray
    labels: np.ndarray
    components: list
    metrics: dict


NMAP_LEVELS = [
    {
        "name": "faithful_clean",
        "target_abstraction": 0.00,
        "keep_fraction": 1.00,
        "simplification": 0.08,
        "dog_mix": 0.10,
        "structured_occlusion": 0.00,
        "coherence_jitter": 0.00,
        "color_hint": 0.10,
        "shadow_hint": 0.10,
    },
    {
        "name": "clean_partial",
        "target_abstraction": 0.25,
        "keep_fraction": 0.80,
        "simplification": 0.22,
        "dog_mix": 0.24,
        "structured_occlusion": 0.10,
        "coherence_jitter": 0.12,
        "color_hint": 0.25,
        "shadow_hint": 0.22,
    },
    {
        "name": "semantic_bandpass",
        "target_abstraction": 0.50,
        "keep_fraction": 0.58,
        "simplification": 0.40,
        "dog_mix": 0.42,
        "structured_occlusion": 0.24,
        "coherence_jitter": 0.24,
        "color_hint": 0.45,
        "shadow_hint": 0.35,
    },
    {
        "name": "gestalt_hint",
        "target_abstraction": 0.72,
        "keep_fraction": 0.40,
        "simplification": 0.56,
        "dog_mix": 0.58,
        "structured_occlusion": 0.40,
        "coherence_jitter": 0.35,
        "color_hint": 0.60,
        "shadow_hint": 0.50,
    },
    {
        "name": "minimal_multimodal_cue",
        "target_abstraction": 0.90,
        "keep_fraction": 0.24,
        "simplification": 0.70,
        "dog_mix": 0.70,
        "structured_occlusion": 0.52,
        "coherence_jitter": 0.46,
        "color_hint": 0.72,
        "shadow_hint": 0.65,
    },
]

NMAP_V1_LEVELS = NMAP_LEVELS

# v2 keeps the v1 condition pack but makes the abstraction ladder more nuanced.
# It borrows three lessons from the codebases we ran:
#   - CLIPascene: use a visible abstraction ladder instead of one hand-picked
#     level, with shallow/mid/deep layer proxies.
#   - absketch: preserve region reliability and relax control spatially/temporally.
#   - NMAP ablation: keep a small exploratory stroke quota because pure saliency
#     budgeting was not always the strongest hard-geometry choice.
NMAP_V2_LEVELS = [
    {
        "name": "scene_fidelity",
        "target_abstraction": 0.00,
        "keep_fraction": 1.00,
        "simplification": 0.05,
        "dog_mix": 0.10,
        "structured_occlusion": 0.00,
        "coherence_jitter": 0.00,
        "color_hint": 0.08,
        "shadow_hint": 0.08,
        "budget_explore_fraction": 0.00,
        "clip_layer_proxy": 2,
        "abstraction_role": "scene-faithful",
    },
    {
        "name": "faithful_clean",
        "target_abstraction": 0.12,
        "keep_fraction": 0.92,
        "simplification": 0.14,
        "dog_mix": 0.18,
        "structured_occlusion": 0.04,
        "coherence_jitter": 0.05,
        "color_hint": 0.16,
        "shadow_hint": 0.14,
        "budget_explore_fraction": 0.06,
        "clip_layer_proxy": 2,
        "abstraction_role": "clean-local-contour",
    },
    {
        "name": "object_clean",
        "target_abstraction": 0.25,
        "keep_fraction": 0.80,
        "simplification": 0.24,
        "dog_mix": 0.25,
        "structured_occlusion": 0.10,
        "coherence_jitter": 0.12,
        "color_hint": 0.25,
        "shadow_hint": 0.22,
        "budget_explore_fraction": 0.10,
        "clip_layer_proxy": 2,
        "abstraction_role": "object-readable",
    },
    {
        "name": "balanced_partial",
        "target_abstraction": 0.38,
        "keep_fraction": 0.68,
        "simplification": 0.33,
        "dog_mix": 0.34,
        "structured_occlusion": 0.18,
        "coherence_jitter": 0.18,
        "color_hint": 0.36,
        "shadow_hint": 0.30,
        "budget_explore_fraction": 0.14,
        "clip_layer_proxy": 8,
        "abstraction_role": "balanced-object-scene",
    },
    {
        "name": "semantic_bandpass",
        "target_abstraction": 0.50,
        "keep_fraction": 0.58,
        "simplification": 0.40,
        "dog_mix": 0.42,
        "structured_occlusion": 0.24,
        "coherence_jitter": 0.24,
        "color_hint": 0.45,
        "shadow_hint": 0.36,
        "budget_explore_fraction": 0.18,
        "clip_layer_proxy": 8,
        "abstraction_role": "semantic-midlevel",
    },
    {
        "name": "gestalt_scene",
        "target_abstraction": 0.62,
        "keep_fraction": 0.48,
        "simplification": 0.50,
        "dog_mix": 0.52,
        "structured_occlusion": 0.32,
        "coherence_jitter": 0.30,
        "color_hint": 0.54,
        "shadow_hint": 0.44,
        "budget_explore_fraction": 0.20,
        "clip_layer_proxy": 8,
        "abstraction_role": "scene-gesture",
    },
    {
        "name": "gestalt_object",
        "target_abstraction": 0.74,
        "keep_fraction": 0.38,
        "simplification": 0.58,
        "dog_mix": 0.60,
        "structured_occlusion": 0.40,
        "coherence_jitter": 0.36,
        "color_hint": 0.62,
        "shadow_hint": 0.52,
        "budget_explore_fraction": 0.22,
        "clip_layer_proxy": 11,
        "abstraction_role": "object-gesture",
    },
    {
        "name": "minimal_readable",
        "target_abstraction": 0.84,
        "keep_fraction": 0.30,
        "simplification": 0.66,
        "dog_mix": 0.66,
        "structured_occlusion": 0.48,
        "coherence_jitter": 0.42,
        "color_hint": 0.70,
        "shadow_hint": 0.60,
        "budget_explore_fraction": 0.24,
        "clip_layer_proxy": 11,
        "abstraction_role": "minimal-but-readable",
    },
    {
        "name": "symbolic_cue",
        "target_abstraction": 0.92,
        "keep_fraction": 0.23,
        "simplification": 0.72,
        "dog_mix": 0.72,
        "structured_occlusion": 0.54,
        "coherence_jitter": 0.48,
        "color_hint": 0.76,
        "shadow_hint": 0.66,
        "budget_explore_fraction": 0.26,
        "clip_layer_proxy": 11,
        "abstraction_role": "symbolic-layout-cue",
    },
]


def get_nmap_levels(version="v2"):
    if str(version).lower() in {"v1", "1", "legacy"}:
        return NMAP_V1_LEVELS
    if str(version).lower() in {"v2", "2", "hybrid"}:
        return NMAP_V2_LEVELS
    raise ValueError(f"Unknown NMAP version: {version!r}")


class NuancedSketchAnalyzer:
    """Training-free structural analysis for line sketches."""

    def __init__(
        self,
        stroke_threshold=210,
        fill_interiors=True,
        interior_confidence=0.62,
        max_fill_fraction=0.33,
    ):
        self.stroke_threshold = stroke_threshold
        self.fill_interiors = fill_interiors
        self.interior_confidence = interior_confidence
        self.max_fill_fraction = max_fill_fraction

    def analyze(self, sketch_pil):
        arr = np.array(_as_rgb(sketch_pil))
        gray = _to_gray(arr)
        mask = _stroke_mask(gray, self.stroke_threshold)
        h, w = mask.shape
        stroke_pixels = int(mask.sum())
        labels = np.zeros_like(gray, dtype=np.int32)
        reliability_map = np.zeros_like(gray, dtype=np.float32)
        components = []

        if stroke_pixels == 0:
            return NuancedAnalysis(
                reliability_map=reliability_map,
                stroke_mask=mask,
                labels=labels,
                components=components,
                metrics={
                    "stroke_pixels": 0,
                    "stroke_density": 0.0,
                    "component_count": 0,
                    "mean_saliency": 0.0,
                    "structural_coverage": 0.0,
                    "junction_density": 0.0,
                    "balance": 0.0,
                    "recognizability_proxy": 0.0,
                    "estimated_abstraction": 1.0,
                },
            )

        labels, num_labels = ndimage.label(mask)
        support = ndimage.gaussian_filter(
            mask.astype(np.float32),
            sigma=max(1.0, min(h, w) / 72.0),
        )
        neighbor_count = ndimage.convolve(
            mask.astype(np.float32),
            np.array([[1, 1, 1], [1, 0, 1], [1, 1, 1]], dtype=np.float32),
            mode="constant",
            cval=0.0,
        )
        junction_pixels = mask & (neighbor_count >= 4.0)

        diag = math.sqrt(h * h + w * w)
        max_center_dist = math.sqrt((h / 2.0) ** 2 + (w / 2.0) ** 2)
        large_pixels = 0

        for label in range(1, num_labels + 1):
            comp_mask = labels == label
            ys, xs = np.where(comp_mask)
            area = int(len(xs))
            if area <= 0:
                continue

            x1 = int(xs.min())
            y1 = int(ys.min())
            bw = int(xs.max() - xs.min() + 1)
            bh = int(ys.max() - ys.min() + 1)
            cx = float(xs.mean())
            cy = float(ys.mean())

            span_score = _clip01(math.sqrt(bw * bw + bh * bh) / max(diag * 0.42, 1.0))
            area_score = _clip01(math.sqrt(area) / max(diag * 0.11, 1.0))
            center_dist = math.sqrt((cx - w / 2.0) ** 2 + (cy - h / 2.0) ** 2)
            centrality_score = _clip01(1.0 - center_dist / max(max_center_dist, 1.0))
            support_score = _clip01(float(support[comp_mask].mean()) * 3.0)
            junction_score = _clip01(float(junction_pixels[comp_mask].mean()) * 3.2)

            saliency = _clip01(
                0.30 * span_score
                + 0.22 * area_score
                + 0.16 * centrality_score
                + 0.16 * support_score
                + 0.16 * junction_score
            )

            reliability_map[comp_mask] = saliency
            if area >= max(6, int(stroke_pixels * 0.015)):
                large_pixels += area

            components.append(
                NuancedComponent(
                    label=label,
                    area=area,
                    bbox=(x1, y1, bw, bh),
                    centroid=(cx, cy),
                    saliency=saliency,
                    span_score=span_score,
                    area_score=area_score,
                    centrality_score=centrality_score,
                    support_score=support_score,
                    junction_score=junction_score,
                )
            )

        soft = ndimage.gaussian_filter(
            reliability_map,
            sigma=max(1.0, min(h, w) / 96.0),
        )
        reliability_map = np.maximum(reliability_map, soft * 0.65)
        if self.fill_interiors:
            reliability_map = self._fill_reliable_interiors(reliability_map, mask)
        reliability_map = np.clip(reliability_map, 0.0, 1.0).astype(np.float32)

        mean_saliency = float(reliability_map[mask].mean())
        stroke_density = stroke_pixels / float(h * w)
        structural_coverage = large_pixels / float(max(stroke_pixels, 1))
        junction_density = float(junction_pixels.sum() / max(stroke_pixels, 1))
        balance = self._quadrant_balance(mask)

        ideal_density = 0.075
        density_score = _clip01(1.0 - abs(stroke_density - ideal_density) / ideal_density)
        recognizability_proxy = _clip01(
            0.32 * mean_saliency
            + 0.24 * structural_coverage
            + 0.18 * balance
            + 0.14 * density_score
            + 0.12 * _clip01(junction_density * 4.0)
        )

        return NuancedAnalysis(
            reliability_map=reliability_map,
            stroke_mask=mask,
            labels=labels,
            components=components,
            metrics={
                "stroke_pixels": int(stroke_pixels),
                "stroke_density": float(stroke_density),
                "component_count": int(len(components)),
                "mean_saliency": float(mean_saliency),
                "structural_coverage": float(structural_coverage),
                "junction_density": float(junction_density),
                "balance": float(balance),
                "density_score": float(density_score),
                "recognizability_proxy": float(recognizability_proxy),
                "estimated_abstraction": float(1.0 - recognizability_proxy),
            },
        )

    def _fill_reliable_interiors(self, reliability_map, stroke_mask):
        """absketch-inspired region reliability for closed or near-closed shapes.

        Stroke-only maps under-control object interiors. Filling compact enclosed
        regions gives the downstream gate a useful "this region belongs to the
        sketch" signal without flooding large background pockets.
        """
        h, w = stroke_mask.shape
        close_size = max(3, int(round(min(h, w) / 42.0)))
        if close_size % 2 == 0:
            close_size += 1
        structure = np.ones((close_size, close_size), dtype=bool)
        closed = ndimage.binary_closing(stroke_mask, structure=structure)
        holes = ndimage.binary_fill_holes(closed) & ~stroke_mask
        labels, num_labels = ndimage.label(holes)
        if num_labels == 0:
            return reliability_map

        keep = np.zeros_like(holes, dtype=bool)
        area_cap = int(max(8, self.max_fill_fraction * holes.size))
        for label in range(1, num_labels + 1):
            component = labels == label
            area = int(component.sum())
            if 0 < area <= area_cap:
                keep |= component

        if not keep.any():
            return reliability_map

        soft_region = ndimage.gaussian_filter(
            keep.astype(np.float32),
            sigma=max(1.0, min(h, w) / 96.0),
        )
        soft_region = _normalize_map(soft_region)
        return np.maximum(
            reliability_map,
            soft_region * float(self.interior_confidence),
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


class NuancedMultiDomainAbstractionProtocol:
    """
    End-to-end NMAP condition generator.

    Main usage:
        protocol = NuancedMultiDomainAbstractionProtocol()
        results = protocol.generate_levels(sketch, source_image=photo_or_none)
        protocol.save_results(results, "results/nmap_test")
    """

    def __init__(
        self,
        resolution=512,
        default_seed=42,
        stroke_threshold=210,
        version="v2",
        use_region_reliability=True,
    ):
        self.resolution = resolution
        self.default_seed = default_seed
        self.version = str(version).lower()
        self.levels = get_nmap_levels(self.version)
        self.analyzer = NuancedSketchAnalyzer(
            stroke_threshold=stroke_threshold,
            fill_interiors=use_region_reliability,
        )

    def generate_levels(self, sketch_pil, source_image=None, levels=None, seed=None):
        if levels is None:
            levels = self.levels

        base_seed = self.default_seed if seed is None else seed
        sketch = _normalize_sketch_polarity(sketch_pil)
        if sketch.size != (self.resolution, self.resolution):
            sketch = sketch.resize((self.resolution, self.resolution), Image.NEAREST)

        source = None
        if source_image is not None:
            source = _as_rgb(source_image)
            if source.size != (self.resolution, self.resolution):
                source = source.resize((self.resolution, self.resolution), Image.LANCZOS)

        results = []
        for index, level in enumerate(levels):
            level_seed = base_seed + index * 1000
            _seed(level_seed)

            target = _clip01(level["target_abstraction"])
            simplified = self._simplify_sketch(
                sketch,
                simplification=_clip01(level["simplification"]),
            )
            analysis = self.analyzer.analyze(simplified)
            abstracted = self._apply_saliency_budget(
                simplified,
                analysis,
                keep_fraction=_clip01(level["keep_fraction"]),
                target_abstraction=target,
                seed=level_seed + 1,
                budget_explore_fraction=_clip01(level.get("budget_explore_fraction", 0.0)),
            )
            abstracted = self._apply_multiscale_edge_prior(
                abstracted,
                source,
                dog_mix=_clip01(level["dog_mix"]),
                target_abstraction=target,
                seed=level_seed + 2,
            )
            abstracted = self._apply_structured_occlusion(
                abstracted,
                occlusion_level=_clip01(level["structured_occlusion"]),
                seed=level_seed + 3,
            )
            abstracted = self._apply_coherent_jitter(
                abstracted,
                jitter_level=_clip01(level["coherence_jitter"]),
                seed=level_seed + 4,
            )

            output_analysis = self.analyzer.analyze(abstracted)
            reliability_image = self._reliability_to_image(output_analysis.reliability_map)
            shape_field = self._make_shape_field(abstracted, output_analysis)
            shape_reliability = self._make_shape_reliability(output_analysis)
            color_hint = self._make_color_hint(
                abstracted,
                output_analysis,
                source,
                hint_strength=_clip01(level["color_hint"]),
                seed=level_seed + 5,
            )
            shadow_hint = self._make_shadow_hint(
                abstracted,
                output_analysis,
                hint_strength=_clip01(level["shadow_hint"]),
            )
            condition_rgb = self._make_fused_condition(
                abstracted,
                output_analysis,
                color_hint,
                shadow_hint,
            )
            plan = self.build_conditioning_plan(
                target_abstraction=target,
                metrics=output_analysis.metrics,
                color_hint_strength=_clip01(level["color_hint"]),
                shadow_hint_strength=_clip01(level["shadow_hint"]),
            )

            results.append(
                {
                    "name": level["name"],
                    "protocol_version": self.version,
                    "sketch": abstracted,
                    "reliability_map": reliability_image,
                    "shape_field": shape_field,
                    "shape_reliability_map": shape_reliability,
                    "color_hint": color_hint,
                    "shadow_hint": shadow_hint,
                    "condition_rgb": condition_rgb,
                    "params": {
                        "target_abstraction": target,
                        "keep_fraction": _clip01(level["keep_fraction"]),
                        "simplification": _clip01(level["simplification"]),
                        "dog_mix": _clip01(level["dog_mix"]),
                        "structured_occlusion": _clip01(level["structured_occlusion"]),
                        "coherence_jitter": _clip01(level["coherence_jitter"]),
                        "color_hint": _clip01(level["color_hint"]),
                        "shadow_hint": _clip01(level["shadow_hint"]),
                        "budget_explore_fraction": _clip01(level.get("budget_explore_fraction", 0.0)),
                        "clip_layer_proxy": int(level.get("clip_layer_proxy", 8)),
                        "abstraction_role": str(level.get("abstraction_role", "unspecified")),
                    },
                    "metrics": output_analysis.metrics,
                    "conditioning_plan": plan,
                }
            )

        return results

    def score_sketch(self, sketch_pil):
        sketch = _normalize_sketch_polarity(sketch_pil)
        if sketch.size != (self.resolution, self.resolution):
            sketch = sketch.resize((self.resolution, self.resolution), Image.NEAREST)
        analysis = self.analyzer.analyze(sketch)
        return {
            "metrics": analysis.metrics,
            "reliability_map": self._reliability_to_image(analysis.reliability_map),
            "conditioning_plan": self.build_conditioning_plan(
                target_abstraction=analysis.metrics["estimated_abstraction"],
                metrics=analysis.metrics,
                color_hint_strength=0.0,
                shadow_hint_strength=0.0,
            ),
        }

    def build_conditioning_plan(
        self,
        target_abstraction,
        metrics,
        color_hint_strength,
        shadow_hint_strength,
        num_train_timesteps=1000,
    ):
        recognizability = _clip01(metrics.get("recognizability_proxy", 0.0))
        abstraction = _clip01(0.62 * target_abstraction + 0.38 * (1.0 - recognizability))
        structural_coverage = _clip01(metrics.get("structural_coverage", 0.0))

        line_control_scale = float(np.clip(1.05 - 0.62 * abstraction, 0.28, 1.05))
        adapter_mix = float(np.clip(0.22 + 0.56 * abstraction, 0.22, 0.86))
        color_control_scale = float(np.clip(0.12 + 0.75 * color_hint_strength, 0.0, 0.78))
        shadow_control_scale = float(np.clip(0.10 + 0.68 * shadow_hint_strength, 0.0, 0.72))
        gate_g_min = float(np.clip(0.06 + 0.20 * structural_coverage - 0.04 * abstraction, 0.06, 0.28))
        gate_g_late = float(np.clip(0.18 + 0.38 * (1.0 - abstraction) + 0.08 * structural_coverage, 0.18, 0.62))
        gate_temporal_power = float(np.clip(0.85 + 0.75 * abstraction, 0.85, 1.60))
        gated_conditioning_scale = float(np.clip(line_control_scale * (1.03 + 0.18 * abstraction), 0.34, 1.12))
        sketch_only_scale = float(np.clip(gated_conditioning_scale * 1.30, 1.12, 1.36))
        sketch_only_g_min = float(np.clip(max(gate_g_min, 0.42 + 0.16 * structural_coverage), 0.42, 0.64))
        sketch_only_g_late = float(np.clip(max(gate_g_late, 0.74 + 0.10 * structural_coverage), 0.74, 0.90))
        sketch_only_power = float(np.clip(min(gate_temporal_power, 0.78), 0.62, 0.78))
        sketch_text_scale = float(np.clip(gated_conditioning_scale * 1.05, 0.96, 1.18))
        sketch_text_g_min = float(np.clip(max(gate_g_min, 0.24 + 0.12 * structural_coverage), 0.24, 0.42))
        sketch_text_g_late = float(np.clip(max(gate_g_late, 0.58 + 0.12 * structural_coverage), 0.58, 0.78))
        sketch_text_power = float(np.clip(min(gate_temporal_power, 0.95), 0.78, 0.95))
        semantic_weight = float(np.clip(0.42 + 0.42 * abstraction + 0.16 * (1.0 - recognizability), 0.42, 0.88))
        geometry_weight = float(np.clip(0.62 + 0.30 * structural_coverage - 0.18 * abstraction, 0.52, 0.92))
        omega = _clip01(0.18 + 0.62 * abstraction)
        pdf = self.timestep_pdf(omega, num_train_timesteps)
        third = num_train_timesteps // 3

        return {
            "abstraction_score": float(abstraction),
            "recognizability_proxy": float(recognizability),
            "line_control_scale": line_control_scale,
            "adapter_mix": adapter_mix,
            "color_control_scale": color_control_scale,
            "shadow_control_scale": shadow_control_scale,
            "gated_conditioning_scale": gated_conditioning_scale,
            "readout_guidance_scale": float(np.clip(0.18 + 0.52 * abstraction, 0.18, 0.72)),
            "control_start_fraction": float(np.clip(0.02 + 0.10 * abstraction, 0.0, 0.25)),
            "control_end_fraction": float(np.clip(0.98 - 0.26 * abstraction, 0.58, 1.0)),
            "latent_token_budget": int(np.clip(round(4 + 8 * structural_coverage), 4, 12)),
            "dual_anchor_controller": {
                "enabled": True,
                "semantic_anchor_weight": semantic_weight,
                "geometry_anchor_weight": geometry_weight,
                "coarse_to_fine_policy": (
                    "Use a sketch-derived semantic anchor for identity while the "
                    "reliability map preserves high-confidence geometry."
                ),
                "inspiration": [
                    "CLIPasso semantic recognizability",
                    "CLIPascene abstraction axes",
                    "abstract-sketch discriminative guidance",
                    "KnobGen coarse/fine balancing",
                    "absketch reliability gating",
                ],
            },
            "reliability_gate": {
                "enabled": True,
                "g_min": gate_g_min,
                "g_late": gate_g_late,
                "temporal_power": gate_temporal_power,
                "interpretation": (
                    "Spatially trust high-reliability regions and relax control late "
                    "in denoising so the diffusion prior can repair unreliable sketch regions."
                ),
            },
            "mode_overrides": {
                "sketch_only": {
                    "policy": "strict_shape_preservation",
                    "prompt": (
                        "a clean isolated rendering of one centered object on a pure "
                        "white background, crisp visible object boundaries, preserve "
                        "the supplied outline, silhouette, internal contours, and "
                        "part layout"
                    ),
                    "guidance_scale": 5.4,
                    "negative_prompt_suffix": (
                        "textured background, patterned background, fabric, grid, "
                        "table, clutter, pencil sketch, graphite drawing, monochrome, "
                        "grey background, faded, washed out, low contrast"
                    ),
                    "visibility_calibration": {
                        "enabled": True,
                        "variant": "gentle",
                        "autocontrast_cutoff": 0.0,
                        "contrast_factor": 1.15,
                        "sharpness_factor": 1.05,
                    },
                    "line_control_scale": float(np.clip(line_control_scale * 1.08, 0.90, 1.12)),
                    "gated_conditioning_scale": sketch_only_scale,
                    "control_start_fraction": 0.0,
                    "control_end_fraction": 1.0,
                    "reliability_gate": {
                        "g_min": sketch_only_g_min,
                        "g_late": sketch_only_g_late,
                        "temporal_power": sketch_only_power,
                    },
                },
                "sketch_text": {
                    "policy": "text_semantic_shape_refinement",
                    "prompt_suffix": (
                        "preserve the supplied outline, silhouette, layout, and key "
                        "internal contours while keeping the described object identity"
                    ),
                    "negative_prompt_suffix": (
                        "ignore sketch, wrong object, misplaced parts, distorted outline"
                    ),
                    "guidance_scale": 7.2,
                    "line_control_scale": float(np.clip(line_control_scale * 1.04, 0.78, 1.08)),
                    "gated_conditioning_scale": sketch_text_scale,
                    "control_start_fraction": 0.0,
                    "control_end_fraction": float(np.clip(0.96 - 0.10 * abstraction, 0.82, 1.0)),
                    "reliability_gate": {
                        "g_min": sketch_text_g_min,
                        "g_late": sketch_text_g_late,
                        "temporal_power": sketch_text_power,
                    },
                },
            },
            "timestep_skew_omega": float(omega),
            "timestep_mass": {
                "early": float(pdf[:third].sum()),
                "middle": float(pdf[third : 2 * third].sum()),
                "late": float(pdf[2 * third :].sum()),
            },
            "primary_condition": "condition_rgb",
            "auxiliary_conditions": [
                "sketch",
                "shape_field",
                "reliability_map",
                "shape_reliability_map",
                "color_hint",
                "shadow_hint",
            ],
            "mps_training_hint": {
                "device": "mps_if_available",
                "recommended_resolution": self.resolution,
                "batch_size": 1,
                "gradient_accumulation_steps": 4,
                "mixed_precision": "fp16_or_bf16_if_supported",
                "notes": "MacBook Air M4 24GB is suitable for LoRA/T2I-Adapter style fine-tuning, not full FLUX training.",
            },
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

    def save_results(self, results, output_dir):
        out = Path(output_dir)
        out.mkdir(parents=True, exist_ok=True)
        summary = []

        for index, result in enumerate(results):
            stem = f"{index:02d}_{result['name']}"
            sketch_path = out / f"{stem}_sketch.png"
            reliability_path = out / f"{stem}_reliability.png"
            shape_path = out / f"{stem}_shape_field.png"
            shape_reliability_path = out / f"{stem}_shape_reliability.png"
            color_path = out / f"{stem}_color_hint.png"
            shadow_path = out / f"{stem}_shadow_hint.png"
            condition_path = out / f"{stem}_condition_rgb.png"

            result["sketch"].save(sketch_path)
            result["reliability_map"].save(reliability_path)
            result["shape_field"].save(shape_path)
            result["shape_reliability_map"].save(shape_reliability_path)
            result["color_hint"].save(color_path)
            result["shadow_hint"].save(shadow_path)
            result["condition_rgb"].save(condition_path)

            summary.append(
                {
                    "name": result["name"],
                    "protocol_version": result.get("protocol_version", self.version),
                    "params": result["params"],
                    "metrics": result["metrics"],
                    "conditioning_plan": result["conditioning_plan"],
                    "files": {
                        "sketch": str(sketch_path),
                        "reliability_map": str(reliability_path),
                        "shape_field": str(shape_path),
                        "shape_reliability_map": str(shape_reliability_path),
                        "color_hint": str(color_path),
                        "shadow_hint": str(shadow_path),
                        "condition_rgb": str(condition_path),
                    },
                }
            )

        summary_path = out / "nmap_summary.json"
        summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
        return summary_path

    def _simplify_sketch(self, sketch_pil, simplification):
        if simplification < 0.01:
            return sketch_pil.copy()

        arr = np.array(_as_rgb(sketch_pil))
        gray = _to_gray(arr)
        mask = _stroke_mask(gray, self.analyzer.stroke_threshold)
        if int(mask.sum()) == 0:
            return sketch_pil.copy()

        min_area = max(2, int(2 + simplification * 28))
        mask = self._remove_small_components(mask, min_area=min_area)

        close_iter = 1 + int(simplification > 0.35)
        mask = ndimage.binary_closing(mask, iterations=close_iter)

        if simplification > 0.30:
            smooth = ndimage.gaussian_filter(mask.astype(np.float32), sigma=0.55 + simplification)
            mask = smooth > (0.16 + 0.06 * simplification)

        if simplification > 0.58:
            mask = ndimage.binary_dilation(mask, iterations=1)

        result = np.full_like(arr, 255)
        result[mask] = 0
        return Image.fromarray(result)

    def _apply_saliency_budget(
        self,
        sketch_pil,
        analysis,
        keep_fraction,
        target_abstraction,
        seed=None,
        budget_explore_fraction=0.0,
    ):
        _seed(seed)
        arr = np.array(_as_rgb(sketch_pil))
        if not analysis.components or keep_fraction >= 0.999:
            return sketch_pil.copy()

        total_area = sum(comp.area for comp in analysis.components)
        target_area = max(1, int(total_area * keep_fraction))
        exploratory_area = int(target_area * _clip01(budget_explore_fraction))
        salient_area = max(1, target_area - exploratory_area)
        ordered = sorted(
            analysis.components,
            key=lambda comp: comp.saliency + np.random.uniform(0.0, 0.012),
            reverse=True,
        )

        keep_mask = np.zeros(analysis.stroke_mask.shape, dtype=bool)
        kept = 0
        kept_labels = set()
        for comp in ordered:
            comp_mask = analysis.labels == comp.label
            keep_mask |= comp_mask
            kept += comp.area
            kept_labels.add(comp.label)
            if kept >= salient_area:
                break

        if exploratory_area > 0:
            candidates = [comp for comp in analysis.components if comp.label not in kept_labels]
            exploratory_order = sorted(
                candidates,
                key=lambda comp: (
                    0.42 * comp.span_score
                    + 0.25 * comp.centrality_score
                    + 0.18 * comp.area_score
                    + 0.15 * np.random.random()
                ),
                reverse=True,
            )
            explored = 0
            for comp in exploratory_order:
                comp_mask = analysis.labels == comp.label
                keep_mask |= comp_mask
                explored += comp.area
                if explored >= exploratory_area:
                    break

        final_mask = np.zeros_like(keep_mask)
        for comp in ordered:
            comp_mask = keep_mask & (analysis.labels == comp.label)
            if not comp_mask.any():
                continue
            thin_probability = min(
                0.66,
                target_abstraction * (0.08 + 0.46 * (1.0 - comp.saliency)),
            )
            keep_noise = np.random.random(keep_mask.shape)
            if target_abstraction > 0.12:
                keep_noise = ndimage.gaussian_filter(
                    keep_noise,
                    sigma=max(1.0, min(keep_mask.shape) / 96.0),
                )
                keep_noise = _normalize_map(keep_noise)
            pixel_keep = keep_noise > thin_probability
            final_mask |= comp_mask & pixel_keep

        if int(final_mask.sum()) < max(3, int(total_area * 0.04)):
            first = ordered[0]
            final_mask |= analysis.labels == first.label

        if target_abstraction > 0.18:
            final_mask = ndimage.binary_closing(final_mask, structure=np.ones((2, 2), dtype=bool))
        if target_abstraction > 0.44:
            final_mask = ndimage.binary_closing(final_mask, iterations=1)
        if target_abstraction > 0.62:
            final_mask = ndimage.binary_dilation(final_mask, iterations=1)
        final_mask = self._remove_small_components(
            final_mask,
            min_area=max(2, int(3 + 18 * target_abstraction)),
        )

        result = np.full_like(arr, 255)
        result[final_mask] = arr[final_mask]
        return Image.fromarray(result)

    def _apply_multiscale_edge_prior(
        self,
        sketch_pil,
        source_image,
        dog_mix,
        target_abstraction,
        seed=None,
    ):
        _seed(seed)
        if source_image is None or dog_mix < 0.01:
            return sketch_pil.copy()

        sketch_arr = np.array(_as_rgb(sketch_pil))
        source_arr = np.array(_as_rgb(source_image))
        gray = _to_gray(source_arr)
        edge_score = self._dog_bandpass(gray, target_abstraction=target_abstraction)
        threshold = _safe_quantile(edge_score[edge_score > 0], 1.0 - (0.18 + 0.26 * dog_mix), 1.0)
        edges = edge_score >= threshold
        edges = self._remove_small_components(edges, min_area=max(4, int(3 + 24 * target_abstraction)))

        if target_abstraction > 0.45:
            edges = ndimage.binary_dilation(edges, iterations=1)
            edges = ndimage.binary_closing(edges, iterations=1)

        stroke = _stroke_mask(_to_gray(sketch_arr), self.analyzer.stroke_threshold)
        rng_gate = np.random.random(edges.shape) < (0.30 + 0.62 * dog_mix)
        merged = stroke | (edges & rng_gate)

        result = np.full_like(sketch_arr, 255)
        result[merged] = 0
        return Image.fromarray(result)

    @staticmethod
    def _dog_bandpass(gray, target_abstraction):
        x = gray.astype(np.float32) / 255.0
        sigma_base = 0.7 + 1.2 * target_abstraction
        pairs = [
            (sigma_base, sigma_base * 1.6),
            (sigma_base * 1.8, sigma_base * 3.0),
            (sigma_base * 3.0, sigma_base * 5.0),
        ]
        weights = np.array(
            [
                0.52 * (1.0 - target_abstraction) + 0.10,
                0.34,
                0.14 + 0.52 * target_abstraction,
            ],
            dtype=np.float32,
        )
        weights /= weights.sum()

        score = np.zeros_like(x, dtype=np.float32)
        for weight, (s1, s2) in zip(weights, pairs):
            band = ndimage.gaussian_filter(x, s1) - ndimage.gaussian_filter(x, s2)
            score += float(weight) * np.abs(band)
        return _normalize_map(score)

    def _apply_structured_occlusion(self, sketch_pil, occlusion_level, seed=None):
        _seed(seed)
        if occlusion_level < 0.01:
            return sketch_pil.copy()

        arr = np.array(_as_rgb(sketch_pil))
        analysis = self.analyzer.analyze(sketch_pil)
        stroke = analysis.stroke_mask
        if int(stroke.sum()) == 0:
            return sketch_pil.copy()

        h, w = stroke.shape
        candidates = self._structured_masks(h, w, occlusion_level, seed=seed)
        target_fraction = 0.04 + 0.34 * occlusion_level
        best_mask = None
        best_score = float("inf")

        for mask in candidates:
            affected = mask & stroke
            affected_count = int(affected.sum())
            if affected_count < max(3, int(stroke.sum() * 0.02)):
                continue
            fraction = affected_count / float(max(stroke.sum(), 1))
            mean_rel = float(analysis.reliability_map[affected].mean())
            score = abs(fraction - target_fraction) + 0.35 * mean_rel
            if score < best_score:
                best_score = score
                best_mask = mask

        if best_mask is None:
            return sketch_pil.copy()

        gate = analysis.reliability_map <= (0.32 + 0.50 * occlusion_level)
        random_keepout = np.random.random(stroke.shape) < (0.55 + 0.35 * occlusion_level)
        erase = best_mask & stroke & (gate | random_keepout)
        if int(erase.sum()) < max(3, int(stroke.sum() * 0.025)):
            erase = best_mask & stroke

        result = arr.copy()
        result[erase] = 255
        return Image.fromarray(result)

    @staticmethod
    def _structured_masks(h, w, level, seed=None):
        rng = np.random.default_rng(seed)
        masks = []
        strength = _clip01(level)

        yy, xx = np.indices((h, w))
        period = max(12, int(min(h, w) * (0.22 - 0.10 * strength)))
        gap = max(2, int(period * (0.18 + 0.20 * strength)))
        phase_x = int(rng.integers(0, period))
        phase_y = int(rng.integers(0, period))
        grid = (((xx + phase_x) % period) < gap) | (((yy + phase_y) % period) < gap)
        masks.append(grid)

        stripe_w = max(2, int(w * (0.06 + 0.18 * strength)))
        x0 = int(rng.integers(0, max(1, w - stripe_w)))
        vertical = np.zeros((h, w), dtype=bool)
        vertical[:, x0 : x0 + stripe_w] = True
        masks.append(vertical)

        stripe_h = max(2, int(h * (0.06 + 0.18 * strength)))
        y0 = int(rng.integers(0, max(1, h - stripe_h)))
        horizontal = np.zeros((h, w), dtype=bool)
        horizontal[y0 : y0 + stripe_h, :] = True
        masks.append(horizontal)

        box_h = max(4, int(h * (0.16 + 0.20 * strength)))
        box_w = max(4, int(w * (0.16 + 0.20 * strength)))
        by = int(rng.integers(0, max(1, h - box_h)))
        bx = int(rng.integers(0, max(1, w - box_w)))
        cutout = np.zeros((h, w), dtype=bool)
        cutout[by : by + box_h, bx : bx + box_w] = True
        masks.append(cutout)

        diagonal = np.zeros((h, w), dtype=bool)
        half_width = max(1, int(w * (0.035 + 0.12 * strength)))
        slope = rng.choice([-1.0, 1.0])
        for y in range(h):
            if slope > 0:
                center = int(w * y / max(h - 1, 1))
            else:
                center = int(w * (1.0 - y / max(h - 1, 1)))
            diagonal[y, max(0, center - half_width) : min(w, center + half_width)] = True
        masks.append(diagonal)

        return masks

    def _apply_coherent_jitter(self, sketch_pil, jitter_level, seed=None):
        _seed(seed)
        if jitter_level < 0.01:
            return sketch_pil.copy()

        arr = np.array(_as_rgb(sketch_pil))
        analysis = self.analyzer.analyze(sketch_pil)
        if not analysis.components:
            return sketch_pil.copy()

        h, w = analysis.stroke_mask.shape
        result = np.full_like(arr, 255)

        for comp in analysis.components:
            comp_mask = analysis.labels == comp.label
            ys, xs = np.where(comp_mask)
            if len(xs) == 0:
                continue

            instability = 0.42 + 0.78 * (1.0 - comp.saliency)
            amount = jitter_level * instability
            max_translate = amount * max(h, w) * 0.045
            max_rotate = amount * 14.0
            max_scale = amount * 0.045

            cx, cy = comp.centroid
            tx = np.random.uniform(-max_translate, max_translate)
            ty = np.random.uniform(-max_translate, max_translate)
            angle = math.radians(np.random.uniform(-max_rotate, max_rotate))
            scale = 1.0 + np.random.uniform(-max_scale, max_scale)
            cos_a = math.cos(angle) * scale
            sin_a = math.sin(angle) * scale

            new_xs = np.round(cx + cos_a * (xs - cx) - sin_a * (ys - cy) + tx).astype(int)
            new_ys = np.round(cy + sin_a * (xs - cx) + cos_a * (ys - cy) + ty).astype(int)
            valid = (new_xs >= 0) & (new_xs < w) & (new_ys >= 0) & (new_ys < h)
            result[new_ys[valid], new_xs[valid]] = arr[ys[valid], xs[valid]]

        if jitter_level > 0.28:
            stroke = _stroke_mask(_to_gray(result), self.analyzer.stroke_threshold)
            stroke = ndimage.binary_dilation(stroke, iterations=1)
            fixed = np.full_like(result, 255)
            fixed[stroke] = 0
            result = fixed

        return Image.fromarray(result)

    def _make_color_hint(self, sketch_pil, analysis, source_image, hint_strength, seed=None):
        _seed(seed)
        arr = np.array(_as_rgb(sketch_pil))
        h, w = analysis.stroke_mask.shape
        soft_support = ndimage.gaussian_filter(
            analysis.reliability_map.astype(np.float32),
            sigma=max(2.0, min(h, w) * (0.012 + 0.030 * hint_strength)),
        )
        soft_support = _normalize_map(soft_support)

        if source_image is not None:
            source = np.array(_as_rgb(source_image)).astype(np.float32)
            blur_radius = max(2.0, min(h, w) * (0.010 + 0.030 * hint_strength))
            for channel in range(3):
                source[..., channel] = ndimage.gaussian_filter(source[..., channel], sigma=blur_radius)
            color_field = source
        else:
            yy, xx = np.indices((h, w))
            x = xx.astype(np.float32) / max(w - 1, 1)
            y = yy.astype(np.float32) / max(h - 1, 1)
            color_field = np.zeros((h, w, 3), dtype=np.float32)
            color_field[..., 0] = 172 + 52 * x + 18 * np.sin(2 * np.pi * y)
            color_field[..., 1] = 150 + 58 * (1.0 - y) + 14 * np.cos(2 * np.pi * x)
            color_field[..., 2] = 128 + 62 * (0.5 * x + 0.5 * y)

        # Keep hints sparse and low-frequency: useful for sketch+text and
        # multi-condition runs without turning the sketch into a colored target.
        rng = np.random.default_rng(seed)
        sample_gate = rng.random((h, w)) < (0.30 + 0.45 * hint_strength)
        support = np.clip(soft_support * sample_gate.astype(np.float32), 0.0, 1.0)
        support = ndimage.gaussian_filter(support, sigma=max(1.0, min(h, w) / 90.0))
        support = _normalize_map(support) * (0.20 + 0.55 * hint_strength)

        white = np.full_like(color_field, 255.0)
        hint = white * (1.0 - support[..., None]) + color_field * support[..., None]

        # Put a few reliable color anchors directly near salient strokes.
        if int(analysis.stroke_mask.sum()) > 0 and hint_strength > 0.12:
            hint_img = Image.fromarray(np.clip(hint, 0, 255).astype(np.uint8))
            draw = ImageDraw.Draw(hint_img, "RGBA")
            ys, xs = np.where(analysis.stroke_mask & (analysis.reliability_map > 0.20))
            if len(xs) > 0:
                count = int(np.clip(4 + 18 * hint_strength, 4, 22))
                choice = rng.choice(np.arange(len(xs)), size=min(count, len(xs)), replace=False)
                radius = max(3, int(min(h, w) * (0.012 + 0.018 * hint_strength)))
                for idx in choice:
                    x0 = int(xs[idx])
                    y0 = int(ys[idx])
                    color = tuple(np.clip(color_field[y0, x0], 0, 255).astype(np.uint8).tolist())
                    alpha = int(34 + 74 * hint_strength)
                    draw.ellipse(
                        [x0 - radius, y0 - radius, x0 + radius, y0 + radius],
                        fill=(int(color[0]), int(color[1]), int(color[2]), alpha),
                    )
            hint = np.array(hint_img).astype(np.float32)

        return Image.fromarray(np.clip(hint, 0, 255).astype(np.uint8))

    def _make_shadow_hint(self, sketch_pil, analysis, hint_strength):
        arr = np.array(_as_rgb(sketch_pil))
        gray = _to_gray(arr)
        stroke = _stroke_mask(gray, self.analyzer.stroke_threshold)
        h, w = stroke.shape
        if int(stroke.sum()) == 0 or hint_strength < 0.01:
            return Image.new("L", (w, h), 255)

        offset_y = int(max(1, h * (0.012 + 0.025 * hint_strength)))
        offset_x = int(max(1, w * (0.008 + 0.018 * hint_strength)))
        shifted = ndimage.shift(
            stroke.astype(np.float32),
            shift=(offset_y, offset_x),
            order=0,
            mode="constant",
            cval=0.0,
        )
        shadow = ndimage.gaussian_filter(
            shifted,
            sigma=max(1.2, min(h, w) * (0.010 + 0.028 * hint_strength)),
        )
        proximity = np.exp(-ndimage.distance_transform_edt(~stroke) / max(2.0, min(h, w) * 0.08))
        shadow = _normalize_map(0.72 * shadow + 0.28 * proximity * analysis.reliability_map)
        shade = 255.0 - shadow * (68 + 94 * hint_strength)
        return Image.fromarray(np.clip(shade, 0, 255).astype(np.uint8))

    def _make_shape_field(self, sketch_pil, analysis):
        """Geometry-only condition for sketch-only runs without a semantic anchor.

        The field keeps black strokes, adds a light object-support wash around
        reliable strokes/interiors, and adds faint contour bands from the distance
        transform. ControlNet still sees a sketch-like image, but it gets more
        information about silhouette support than a raw sparse line drawing.
        """
        sketch_arr = np.array(_as_rgb(sketch_pil))
        gray = _to_gray(sketch_arr)
        stroke = _stroke_mask(gray, self.analyzer.stroke_threshold)
        h, w = stroke.shape
        if int(stroke.sum()) == 0:
            return Image.new("RGB", (w, h), "white")

        reliability = np.clip(analysis.reliability_map.astype(np.float32), 0.0, 1.0)
        support = ndimage.gaussian_filter(
            reliability,
            sigma=max(1.2, min(h, w) / 54.0),
        )
        support = _normalize_map(support)

        distance = ndimage.distance_transform_edt(~stroke)
        distance_norm = np.clip(distance / max(1.0, min(h, w) * 0.16), 0.0, 1.0)
        proximity = np.exp(-distance / max(2.0, min(h, w) * 0.065))
        bands = 0.5 + 0.5 * np.cos(np.clip(distance_norm, 0.0, 1.0) * np.pi * 5.0)
        bands *= proximity

        field = np.full((h, w), 255.0, dtype=np.float32)
        field -= 30.0 * support
        field -= 14.0 * bands * support

        # Keep original high-confidence geometry visually dominant.
        stroke_soft = ndimage.binary_dilation(stroke, iterations=1)
        field[stroke_soft] = 12.0

        # Emphasize likely part junctions/endpoints without inventing a class.
        neighbor_count = ndimage.convolve(
            stroke.astype(np.float32),
            np.array([[1, 1, 1], [1, 0, 1], [1, 1, 1]], dtype=np.float32),
            mode="constant",
            cval=0.0,
        )
        anchors = stroke & ((neighbor_count <= 1.0) | (neighbor_count >= 4.0))
        if anchors.any():
            anchor_map = ndimage.binary_dilation(anchors, iterations=2)
            field[anchor_map] = np.minimum(field[anchor_map], 0.0)

        rgb = np.repeat(np.clip(field, 0, 255).astype(np.uint8)[..., None], 3, axis=2)
        return Image.fromarray(rgb)

    def _make_shape_reliability(self, analysis):
        reliability = np.clip(analysis.reliability_map.astype(np.float32), 0.0, 1.0)
        h, w = reliability.shape
        support = ndimage.gaussian_filter(
            reliability,
            sigma=max(1.0, min(h, w) / 64.0),
        )
        support = _normalize_map(support)
        shape_reliability = np.maximum(reliability, 0.72 * support)
        return self._reliability_to_image(np.clip(shape_reliability, 0.0, 1.0))

    def _make_fused_condition(self, sketch_pil, analysis, color_hint, shadow_hint):
        sketch_arr = np.array(_as_rgb(sketch_pil))
        color_arr = np.array(_as_rgb(color_hint)).astype(np.float32)
        shadow = np.array(shadow_hint.convert("L")).astype(np.float32)
        shadow_rgb = np.repeat(shadow[..., None], 3, axis=2)

        condition = 0.68 * color_arr + 0.32 * shadow_rgb
        stroke = _stroke_mask(_to_gray(sketch_arr), self.analyzer.stroke_threshold)
        line_value = 255.0 - 235.0 * np.clip(analysis.reliability_map, 0.20, 1.0)
        for channel in range(3):
            condition[..., channel][stroke] = line_value[stroke]
        return Image.fromarray(np.clip(condition, 0, 255).astype(np.uint8))

    @staticmethod
    def _reliability_to_image(reliability_map):
        return Image.fromarray(np.clip(reliability_map * 255.0, 0, 255).astype(np.uint8))

    @staticmethod
    def _remove_small_components(mask, min_area):
        labels, num_labels = ndimage.label(mask)
        if num_labels == 0:
            return mask
        counts = np.bincount(labels.ravel())
        keep = counts >= int(max(1, min_area))
        keep[0] = False
        return keep[labels]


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
    draw.arc([size // 2 - 72, size // 3 + 16, size // 2 + 72, size // 3 + 82], 200, 340, fill="black", width=1)
    draw.line([(0, 5 * size // 6), (size, 5 * size // 6)], fill="black", width=3)
    return img


def _make_demo_source(size=256):
    img = Image.new("RGB", (size, size), (232, 237, 238))
    draw = ImageDraw.Draw(img)
    draw.rectangle([size // 5, size // 3, 4 * size // 5, 5 * size // 6], fill=(214, 187, 148))
    draw.polygon(
        [
            (size // 5, size // 3),
            (size // 2, size // 7),
            (4 * size // 5, size // 3),
        ],
        fill=(132, 73, 70),
    )
    draw.rectangle([size // 2 - 18, size // 2, size // 2 + 18, 5 * size // 6], fill=(93, 72, 62))
    draw.rectangle([size // 4, size // 2, size // 4 + 28, size // 2 + 28], fill=(146, 181, 198))
    draw.rectangle([3 * size // 4 - 28, size // 2, 3 * size // 4, size // 2 + 28], fill=(146, 181, 198))
    draw.rectangle([0, 5 * size // 6, size, size], fill=(116, 151, 105))
    return img.filter(ImageFilter.GaussianBlur(radius=0.4))


if __name__ == "__main__":
    print("=" * 76)
    print("NUANCED MULTI-DOMAIN ABSTRACTION PROTOCOL (NMAP) SELF-TEST")
    print("=" * 76)

    script_dir = Path(__file__).resolve().parent
    output_dir = script_dir.parent / "results" / "nmap_test"
    output_dir.mkdir(parents=True, exist_ok=True)

    demo = _make_demo_sketch(256)
    source = _make_demo_source(256)
    demo.save(output_dir / "00_input_sketch.png")
    source.save(output_dir / "00_optional_source_image.png")

    protocol = NuancedMultiDomainAbstractionProtocol(resolution=256, default_seed=11)
    results = protocol.generate_levels(demo, source_image=source, seed=11)
    summary_path = protocol.save_results(results, output_dir)

    print(f"\nOutputs saved to: {output_dir}")
    print(f"Summary saved to: {summary_path}")
    print()
    print(f"{'level':<24} {'rec':>6} {'abs':>6} {'line':>7} {'color':>7} {'shadow':>7}")
    print("-" * 70)
    for item in results:
        plan = item["conditioning_plan"]
        print(
            f"{item['name']:<24} "
            f"{item['metrics']['recognizability_proxy']:>6.3f} "
            f"{plan['abstraction_score']:>6.3f} "
            f"{plan['line_control_scale']:>7.3f} "
            f"{plan['color_control_scale']:>7.3f} "
            f"{plan['shadow_control_scale']:>7.3f}"
        )

    print("\nNMAP self-test complete.")
