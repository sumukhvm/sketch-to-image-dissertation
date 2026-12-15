"""NMAP v4: continuous, topology-aware abstraction control.

This module is deliberately independent of any diffusion implementation.  It
turns an arbitrary raster sketch into a condition pack and a sampling plan that
can be consumed by the existing ControlNet runner.  The protocol uses only the
sketch in ``sketch_only`` experiments; class labels, filenames, captions and
ground-truth photographs never enter this module.

The main design change from NMAP v1-v3 is that abstraction is continuous rather
than selected from a five-level ladder.  Evidence that survives several spatial
scales is trusted, endpoints and junctions preserve topology, and unreliable
detail is released before the final denoising steps.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
from PIL import Image
from scipy import ndimage

from nuanced_abstraction_protocol import (
    NuancedSketchAnalyzer,
    _normalize_map,
    _normalize_sketch_polarity,
)


PROTOCOL_NAME = "NMAP-CTU"
PROTOCOL_VERSION = "4.0"
PROTOCOL_EXPANSION = (
    "Nuanced Multi-domain Abstraction Protocol with Continuous Topology and "
    "Uncertainty-aware control"
)

VARIANTS = {
    "full",
    "no_topology",
    "no_multiscale",
    "no_reliability",
    "fixed_schedule",
}


def _clip(value: float) -> float:
    return float(np.clip(value, 0.0, 1.0))


def _to_image(values: np.ndarray) -> Image.Image:
    return Image.fromarray(np.clip(values * 255.0, 0, 255).astype(np.uint8))


def _rgb(values: np.ndarray) -> Image.Image:
    gray = np.clip(values * 255.0, 0, 255).astype(np.uint8)
    return Image.fromarray(np.repeat(gray[..., None], 3, axis=2))


@dataclass(frozen=True)
class AbstractionVector:
    sparsity: float
    fragmentation: float
    topology_ambiguity: float
    scale_instability: float
    closure_deficit: float
    overall: float

    def as_dict(self) -> dict[str, float]:
        return {
            "sparsity": self.sparsity,
            "fragmentation": self.fragmentation,
            "topology_ambiguity": self.topology_ambiguity,
            "scale_instability": self.scale_instability,
            "closure_deficit": self.closure_deficit,
            "overall": self.overall,
        }


class NMAPV4Protocol:
    """Build a continuous abstraction-aware condition from one sketch."""

    def __init__(self, resolution: int = 512, stroke_threshold: int = 210):
        if resolution < 64:
            raise ValueError("resolution must be at least 64 pixels")
        self.resolution = int(resolution)
        self.stroke_threshold = int(stroke_threshold)
        self.analyzer = NuancedSketchAnalyzer(
            stroke_threshold=stroke_threshold,
            fill_interiors=True,
        )

    def prepare(self, sketch: Image.Image, variant: str = "full") -> dict[str, Any]:
        if variant not in VARIANTS:
            raise ValueError(f"Unknown NMAP v4 variant {variant!r}; choose from {sorted(VARIANTS)}")

        normalized = _normalize_sketch_polarity(sketch)
        if normalized.size != (self.resolution, self.resolution):
            normalized = normalized.resize(
                (self.resolution, self.resolution), Image.Resampling.NEAREST
            )
        gray = np.asarray(normalized.convert("L"), dtype=np.uint8)
        stroke = gray < self.stroke_threshold
        if int(stroke.sum()) == 0:
            raise ValueError("The sketch contains no detectable strokes after normalization")

        analysis = self.analyzer.analyze(normalized)
        persistence, fine, meso, coarse = self._multiscale_fields(stroke)
        topology, topology_stats = self._topology_field(stroke)
        closure, closure_ratio = self._closure_field(stroke)
        abstraction = self._abstraction_vector(
            stroke,
            analysis,
            persistence,
            topology_stats,
            closure_ratio,
        )

        if variant == "no_topology":
            topology = np.zeros_like(topology)
        if variant == "no_multiscale":
            persistence = stroke.astype(np.float32)
            meso = fine.copy()
            coarse = fine.copy()

        reliability = self._reliability_field(
            stroke=stroke,
            base=analysis.reliability_map,
            persistence=persistence,
            topology=topology,
            closure=closure,
            variant=variant,
        )
        condition = self._compose_condition(
            fine=fine,
            meso=meso,
            coarse=coarse,
            topology=topology,
            reliability=reliability,
            abstraction=abstraction.overall,
            variant=variant,
        )
        plan = self._conditioning_plan(abstraction, reliability, variant)

        return {
            "protocol_name": PROTOCOL_NAME,
            "protocol_version": PROTOCOL_VERSION,
            "protocol_expansion": PROTOCOL_EXPANSION,
            "variant": variant,
            "input_normalized": normalized,
            "condition": _rgb(condition),
            "reliability_map": _to_image(reliability),
            "topology_map": _to_image(topology),
            "persistence_map": _to_image(persistence),
            "fine_map": _to_image(fine),
            "meso_map": _to_image(meso),
            "coarse_map": _to_image(coarse),
            "closure_map": _to_image(closure),
            "abstraction_vector": abstraction.as_dict(),
            "topology_stats": topology_stats,
            "conditioning_plan": plan,
            "information_policy": {
                "uses_user_text": False,
                "uses_class_label": False,
                "uses_filename": False,
                "uses_ground_truth_photo": False,
                "uses_sketch_pixels": True,
            },
        }

    @staticmethod
    def _multiscale_fields(stroke: np.ndarray):
        fine = ndimage.gaussian_filter(stroke.astype(np.float32), 0.45)
        fine = _normalize_map(fine)

        meso = ndimage.gaussian_filter(stroke.astype(np.float32), 1.35)
        meso = _normalize_map(meso)

        closed = ndimage.binary_closing(stroke, iterations=2)
        coarse_seed = ndimage.binary_fill_holes(closed)
        if coarse_seed.sum() > 0.80 * coarse_seed.size:
            coarse_seed = closed
        coarse = ndimage.gaussian_filter(coarse_seed.astype(np.float32), 3.2)
        coarse = _normalize_map(coarse)

        supports = []
        for sigma in (0.55, 1.25, 2.5, 4.0):
            response = ndimage.gaussian_filter(stroke.astype(np.float32), sigma)
            positive = response[response > 0]
            threshold = float(np.quantile(positive, 0.42)) if positive.size else 1.0
            supports.append(response >= threshold)
        persistence = np.mean(np.stack(supports, axis=0), axis=0).astype(np.float32)
        persistence = ndimage.gaussian_filter(persistence, 0.75)
        persistence = _normalize_map(persistence)
        return persistence, fine, meso, coarse

    @staticmethod
    def _topology_field(stroke: np.ndarray):
        kernel = np.ones((3, 3), dtype=np.float32)
        kernel[1, 1] = 0.0
        neighbors = ndimage.convolve(stroke.astype(np.float32), kernel, mode="constant")
        endpoints = stroke & (neighbors <= 2.0)
        junctions = stroke & (neighbors >= 4.0)
        anchors = endpoints | junctions
        topology = ndimage.gaussian_filter(anchors.astype(np.float32), 2.0)
        topology = _normalize_map(topology)
        stroke_count = max(int(stroke.sum()), 1)
        stats = {
            "endpoint_pixels": int(endpoints.sum()),
            "junction_pixels": int(junctions.sum()),
            "anchor_fraction": float(anchors.sum() / stroke_count),
        }
        return topology, stats

    @staticmethod
    def _closure_field(stroke: np.ndarray):
        closed = ndimage.binary_closing(stroke, iterations=2)
        filled = ndimage.binary_fill_holes(closed)
        interior = filled & ~closed
        if interior.sum() > 0.75 * interior.size:
            interior[:] = False
        closure = ndimage.gaussian_filter((closed | interior).astype(np.float32), 2.2)
        closure = _normalize_map(closure)
        bbox = np.argwhere(stroke)
        if bbox.size == 0:
            return closure, 0.0
        y0, x0 = bbox.min(axis=0)
        y1, x1 = bbox.max(axis=0)
        bbox_area = max(int((y1 - y0 + 1) * (x1 - x0 + 1)), 1)
        closure_ratio = _clip(float(interior.sum()) / bbox_area * 4.0)
        return closure, closure_ratio

    def _abstraction_vector(
        self,
        stroke: np.ndarray,
        analysis,
        persistence: np.ndarray,
        topology_stats: dict[str, float],
        closure_ratio: float,
    ) -> AbstractionVector:
        ys, xs = np.where(stroke)
        bbox_area = max(int((ys.max() - ys.min() + 1) * (xs.max() - xs.min() + 1)), 1)
        density = float(stroke.sum()) / bbox_area
        sparsity = _clip((0.085 - density) / 0.075)

        component_count = len(analysis.components)
        fragmentation = _clip((component_count - 1.0) / 18.0)
        anchor_fraction = float(topology_stats["anchor_fraction"])
        topology_ambiguity = _clip(abs(anchor_fraction - 0.075) / 0.16)
        stroke_persistence = float(persistence[stroke].mean()) if stroke.any() else 0.0
        scale_instability = _clip(1.0 - stroke_persistence)
        closure_deficit = _clip(1.0 - closure_ratio)
        overall = _clip(
            0.30 * sparsity
            + 0.22 * fragmentation
            + 0.16 * topology_ambiguity
            + 0.20 * scale_instability
            + 0.12 * closure_deficit
        )
        return AbstractionVector(
            sparsity=sparsity,
            fragmentation=fragmentation,
            topology_ambiguity=topology_ambiguity,
            scale_instability=scale_instability,
            closure_deficit=closure_deficit,
            overall=overall,
        )

    @staticmethod
    def _reliability_field(stroke, base, persistence, topology, closure, variant):
        if variant == "no_reliability":
            support = np.maximum(stroke.astype(np.float32), 0.55 * closure)
            return np.clip(ndimage.gaussian_filter(support, 1.0), 0.0, 1.0)
        base = np.clip(base.astype(np.float32), 0.0, 1.0)
        reliability = (
            0.44 * base
            + 0.26 * persistence
            + 0.18 * topology
            + 0.12 * closure
        )
        reliability = ndimage.gaussian_filter(reliability, 0.65)
        reliability = _normalize_map(reliability)
        reliability[stroke] = np.maximum(reliability[stroke], 0.48)
        return np.clip(reliability, 0.0, 1.0)

    @staticmethod
    def _compose_condition(fine, meso, coarse, topology, reliability, abstraction, variant):
        if variant == "no_multiscale":
            ink = fine
        else:
            # Abstract sketches need more global support; detailed sketches can
            # retain more of their local evidence.
            w_coarse = 0.20 + 0.24 * abstraction
            w_meso = 0.28
            w_fine = 1.0 - w_coarse - w_meso
            ink = w_fine * fine + w_meso * meso + w_coarse * coarse
        if variant != "no_topology":
            ink = np.maximum(ink, (0.20 + 0.20 * abstraction) * topology)
        confidence = 0.38 + 0.62 * reliability
        ink = np.clip(ink * confidence, 0.0, 1.0)
        # ControlNet expects black structure on a white canvas.
        return 1.0 - ink

    @staticmethod
    def _conditioning_plan(abstraction: AbstractionVector, reliability, variant):
        a = abstraction.overall
        mean_reliability = float(np.mean(reliability[reliability > 0])) if np.any(reliability > 0) else 0.0
        if variant == "fixed_schedule":
            scale, start, end = 1.0, 0.0, 1.0
        else:
            scale = float(np.clip(1.16 - 0.12 * a + 0.04 * mean_reliability, 1.02, 1.20))
            start = 0.0
            end = 1.0
        gate_min = float(np.clip(0.26 + 0.34 * mean_reliability - 0.08 * a, 0.20, 0.56))
        gate_late = float(np.clip(0.62 + 0.18 * (1.0 - a), 0.62, 0.80))
        gate_power = float(np.clip(0.78 + 0.50 * a, 0.78, 1.28))
        return {
            "line_control_scale": scale,
            "control_start_fraction": start,
            "control_end_fraction": end,
            "guidance_scale_sketch_only": float(np.clip(6.8 + 0.8 * a, 6.8, 7.6)),
            "guidance_scale_sketch_text": float(np.clip(7.0 + 0.4 * (1.0 - a), 7.0, 7.4)),
            "abstraction_score": a,
            "mean_reliability": mean_reliability,
            "schedule_policy": (
                "fixed_control" if variant == "fixed_schedule" else "abstraction_dependent_release"
            ),
            "spatiotemporal_gate": {
                "enabled": variant != "fixed_schedule",
                "g_min": gate_min,
                "g_late": gate_late,
                "temporal_power": gate_power,
            },
            "schedule_interpretation": (
                "Coarse persistent structure is injected throughout early denoising; "
                "unreliable local evidence is released before the final refinement steps."
            ),
        }
