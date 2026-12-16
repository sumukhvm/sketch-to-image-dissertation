"""Structural measurements used to stratify FS-COCO sketches."""
from dataclasses import dataclass
import math

import numpy as np
from PIL import Image
from scipy import ndimage


def _clip01(value):
    return float(np.clip(value, 0.0, 1.0))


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



    def abstraction_score(self, image, resolution):
        sketch = _normalize_sketch_polarity(image)
        if sketch.size != (resolution, resolution):
            sketch = sketch.resize((resolution, resolution), Image.NEAREST)
        return float(self.analyze(sketch).metrics["estimated_abstraction"])
