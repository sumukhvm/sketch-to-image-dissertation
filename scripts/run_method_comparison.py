"""
Generate comparison outputs for dissertation experiments.

Methods:
  - proposed_hag_gen: learned hierarchical sketch tokens + spatial ControlNet condition
  - proposed_nmap_stage_b: trained Stage A reliability + Stage B release gate
  - proposed_nmap_v4: continuous topology/uncertainty-aware NMAP (proposed)
  - proposed_nmap: this dissertation's NMAP-conditioned SD1.5 ControlNet method
  - proposed_nmap_gated: NMAP v2 condition + absketch reliability-gated ControlNet
  - proposed_nmap_shape_only: no-semantic-anchor NMAP shape-field + reranking
  - proposed_nmap_identity_guided: automatic sketch-recognition NMAP shape field + reranking
  - proposed_rap: earlier RAP-conditioned SD1.5 ControlNet method
  - controlnet_sd15: fixed SD1.5 ControlNet baseline
  - t2i_adapter: TencentARC sketch T2I-Adapter baseline
  - sd15_img2img: SDEdit-style Stable Diffusion image-to-image baseline
  - instruct_pix2pix: instruction-tuned image editing baseline
  - flux_controlnet: FLUX ControlNet baseline (optional/heavy)
  - readout_guidance: official external method placeholder unless a local
    readout implementation is provided

Conditions:
  - sketch_only: uses a generic prompt so the sketch carries the main signal
  - sketch_text: uses the object-specific text prompt plus sketch
"""

import argparse
import copy
import gc
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageEnhance, ImageOps

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from reliability_abstraction_protocol import ReliabilityAwareAbstractionProtocol
from nuanced_abstraction_protocol import NuancedMultiDomainAbstractionProtocol
from run_rap_generation import (
    DEFAULT_PROMPTS,
    NEGATIVE_PROMPT,
    load_sketch,
)
from sketch_semantic_anchor import DEFAULT_SEMANTIC_GROUPS, SketchSemanticAnchor, parse_candidate_labels
from nmap_v4_protocol import NMAPV4Protocol, PROTOCOL_EXPANSION as NMAP_V4_DEFINITION
from utils_device import get_device, get_dtype


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
ABSKETCH_ROOT = ROOT / "absketch"
if ABSKETCH_ROOT.exists() and str(ABSKETCH_ROOT) not in sys.path:
    sys.path.insert(0, str(ABSKETCH_ROOT))

GENERIC_PROMPT = "a high quality photorealistic image"
PROPOSED_PROTOCOL_NAME = "NMAP-Control"
PROPOSED_PROTOCOL_VERSION = "v3.0"
PROPOSED_PROTOCOL_DEFINITION = (
    "Dual-Anchor Nuanced Multi-Domain Abstraction Protocol with a CLIPascene-style "
    "abstraction ladder, region-aware reliability maps inspired by absketch, "
    "CLIP-derived sketch semantic anchors for sketch-only identity, and "
    "reliability-gated coarse/fine ControlNet injection."
)
SHAPE_ONLY_PROTOCOL_VERSION = "v3.1-shape-only"
SHAPE_ONLY_PROTOCOL_DEFINITION = (
    "No-semantic-anchor NMAP variant. It removes CLIP/filename object labels in "
    "sketch-only mode and replaces them with a geometry-only shape field, "
    "expanded shape reliability gate, full-denoising structural control, and "
    "optional candidate reranking using only sketch-edge alignment metrics."
)
IDENTITY_GUIDED_PROTOCOL_VERSION = "v3.2-identity-guided"
IDENTITY_GUIDED_PROTOCOL_DEFINITION = (
    "Recognition-guided NMAP variant inspired by sketch-guided diffusion, "
    "fine-grained sketch-based image retrieval, semantic object sketching, and "
    "structure-controlled diffusion. It derives object identity automatically "
    "from the sketch, uses NMAP's shape field and expanded reliability gate for "
    "geometry, then reranks candidates by sketch-edge fidelity plus image-text "
    "identity agreement."
)
STAGE_B_ABLATION_MODES = {
    "proposed_nmap_stage_b": "full",
    "nmap_stage_b_no_reliability": "no_reliability",
    "nmap_stage_b_no_abstraction": "no_abstraction",
    "nmap_stage_b_spatial_only": "spatial_only",
    "nmap_stage_b_temporal_only": "temporal_only",
    "nmap_stage_b_fixed_schedule": "fixed_schedule",
}


class FixedReliabilityEstimator:
    """Adapter that lets absketch consume NMAP's reliability map directly."""

    def __init__(self, reliability_image):
        arr = np.asarray(reliability_image.convert("L"), dtype=np.float32) / 255.0
        self.reliability = arr

    def __call__(self, sketch_tensor):
        import torch.nn.functional as F

        tensor = torch.from_numpy(self.reliability)[None, None].float().to(sketch_tensor.device)
        if tensor.shape[-2:] != sketch_tensor.shape[-2:]:
            tensor = F.interpolate(
                tensor,
                size=sketch_tensor.shape[-2:],
                mode="bilinear",
                align_corners=False,
            )
        return tensor


def _canonical_label_from_text(text):
    text = " ".join(str(text).lower().replace("-", " ").replace("_", " ").split())
    for label, aliases in DEFAULT_SEMANTIC_GROUPS.items():
        candidates = [label, *aliases]
        if any(candidate in text for candidate in candidates):
            return label
    for label in ("drinking glass", "handbag", "chair", "shoe", "pencil", "cat", "dog"):
        if label in text:
            return label
    if "glass" in text:
        return "drinking glass"
    if "bag" in text or "purse" in text:
        return "handbag"
    return text or "object"


def collect_sketches(sketch=None, folder=None):
    paths = []
    if sketch:
        paths.append(Path(sketch))
    elif folder:
        for pattern in ("*.png", "*.jpg", "*.jpeg", "*.webp"):
            paths.extend(sorted(Path(folder).glob(pattern)))
    return sorted(set(paths))


def load_prompt_map(path=None):
    if not path:
        return {}
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    if "prompts" in data:
        data = data["prompts"]
    elif "items" in data:
        return {
            str(item["stem"]): str(item.get("prompt") or item.get("caption") or item["stem"])
            for item in data["items"]
            if item.get("stem")
        }
    return {str(key): str(value) for key, value in data.items()}


def choose_prompt(sketch_name, condition_mode, prompt_map):
    if condition_mode == "sketch_only":
        return GENERIC_PROMPT
    return prompt_map.get(
        sketch_name,
        DEFAULT_PROMPTS.get(sketch_name, f"a photorealistic image of {sketch_name}"),
    )


class MethodRunner:
    def __init__(self, args):
        self.args = args
        self.device = get_device()
        self.dtype = get_dtype(self.device)
        self._controlnet = None
        self._t2i_adapter = None
        self._sd_img2img = None
        self._instruct_pix2pix = None
        self._flux = None
        self._nmap_gated_pipe = None
        self._stage_b_controller = None
        self._hag_gen = None
        self._semantic_anchor = None
        self._candidate_clip_scorer = None
        self.rap = ReliabilityAwareAbstractionProtocol(
            resolution=args.size,
            default_seed=args.seed,
        )
        self.nmap = NuancedMultiDomainAbstractionProtocol(
            resolution=args.size,
            default_seed=args.seed,
            version=args.nmap_version,
            use_region_reliability=not args.nmap_disable_region_reliability,
        )
        self.nmap_v4 = NMAPV4Protocol(resolution=args.size)

    def run(self, method, sketch, prompt, out_dir, metadata):
        if method == "proposed_hag_gen":
            return self._run_proposed_hag_gen(sketch, prompt, out_dir, metadata)
        if method in STAGE_B_ABLATION_MODES:
            return self._run_proposed_nmap_stage_b(
                sketch,
                prompt,
                out_dir,
                metadata,
                mode=STAGE_B_ABLATION_MODES[method],
            )
        nmap_v4_variants = {
            "proposed_nmap_v4": "full",
            "nmap_v4_no_semantic": "full",
            "nmap_v4_no_topology": "no_topology",
            "nmap_v4_no_multiscale": "no_multiscale",
            "nmap_v4_no_reliability": "no_reliability",
            "nmap_v4_fixed_schedule": "fixed_schedule",
        }
        if method in nmap_v4_variants:
            return self._run_proposed_nmap_v4(
                sketch,
                prompt,
                out_dir,
                metadata,
                nmap_v4_variants[method],
                semantic_enabled=method != "nmap_v4_no_semantic",
            )
        if method == "proposed_nmap":
            return self._run_proposed_nmap(sketch, prompt, out_dir, metadata)
        if method == "proposed_nmap_gated":
            return self._run_proposed_nmap_gated(sketch, prompt, out_dir, metadata)
        if method == "proposed_nmap_shape_only":
            return self._run_proposed_nmap_shape_only(sketch, prompt, out_dir, metadata)
        if method == "proposed_nmap_identity_guided":
            return self._run_proposed_nmap_identity_guided(sketch, prompt, out_dir, metadata)
        if method == "proposed_rap":
            return self._run_proposed_rap(sketch, prompt, out_dir, metadata)
        if method == "controlnet_sd15":
            return self._run_controlnet_sd15(sketch, prompt, out_dir, metadata)
        if method == "t2i_adapter":
            return self._run_t2i_adapter(sketch, prompt, out_dir, metadata)
        if method == "sd15_img2img":
            return self._run_sd15_img2img(sketch, prompt, out_dir, metadata)
        if method == "instruct_pix2pix":
            return self._run_instruct_pix2pix(sketch, prompt, out_dir, metadata)
        if method == "flux_controlnet":
            return self._run_flux_controlnet(sketch, prompt, out_dir, metadata)
        if method == "readout_guidance":
            return self._run_readout_guidance_placeholder(sketch, prompt, out_dir, metadata)
        raise ValueError(f"Unknown method: {method}")

    def _run_proposed_nmap_v4(
        self, sketch, prompt, out_dir, metadata, variant, semantic_enabled=True
    ):
        """Run the self-contained NMAP v4 condition through the shared backbone.

        In true sketch-only mode this path intentionally bypasses the legacy CLIP
        semantic-anchor code.  This keeps the comparison honest: only sketch
        pixels and a fixed, non-class-specific rendering instruction are used.
        """
        from baseline_inference import BaselineZeroShotPipeline

        if self._controlnet is None or not self._controlnet.model_loaded:
            self._controlnet = BaselineZeroShotPipeline(model_key=self.args.controlnet_model)
            if not self._controlnet.model_loaded:
                raise RuntimeError("Could not load SD1.5 ControlNet for NMAP v4.")

        pack = self.nmap_v4.prepare(sketch, variant=variant)
        plan = dict(pack["conditioning_plan"])
        if metadata.get("condition_mode") == "sketch_only":
            semantic_anchor = None
            if semantic_enabled:
                semantic_anchor = self._nmap_v4_semantic_anchor(sketch)
            if semantic_anchor:
                prompt = semantic_anchor["prompt"]
                negative_suffix = semantic_anchor.get("negative_prompt_suffix", "")
                metadata["nmap_v4_sketch_semantic_anchor"] = semantic_anchor
                semantic_source = semantic_anchor.get("source", "clip_zero_shot_from_sketch")
            else:
                prompt = (
                    "a high quality realistic image of the single object or scene "
                    "specified by the supplied sketch, preserve its silhouette, part "
                    "layout and spatial relationships"
                )
                negative_suffix = ""
                semantic_source = "disabled"
            prompt = f"{prompt}, preserve the supplied sketch geometry and part layout"
            guidance = plan["guidance_scale_sketch_only"]
            negative = (
                f"{NEGATIVE_PROMPT}, text, watermark, duplicate object, ignore sketch, "
                f"wrong layout, drawing, line art, {negative_suffix}"
            )
            metadata["condition_definition"] = (
                "sketch_only_input_with_frozen_sketch_semantic_inference"
                if semantic_anchor
                else "strict_geometry_only_generic_prompt"
            )
        else:
            prompt = (
                f"{prompt}, preserve the supplied sketch silhouette, part layout, "
                "pose and spatial relationships"
            )
            guidance = plan["guidance_scale_sketch_text"]
            negative = f"{NEGATIVE_PROMPT}, ignore sketch, wrong layout, misplaced parts"
            metadata["condition_definition"] = "sketch_plus_user_or_dataset_text"
        metadata["prompt"] = prompt

        model_condition = self._controlnet.prepare_condition(pack["condition"])
        gate = plan.get("spatiotemporal_gate", {})
        image = self._controlnet.generate(
            sketch_image=model_condition,
            prompt=prompt,
            negative_prompt=negative,
            num_inference_steps=self.args.steps,
            guidance_scale=guidance,
            controlnet_conditioning_scale=plan["line_control_scale"],
            control_guidance_start=plan["control_start_fraction"],
            control_guidance_end=plan["control_end_fraction"],
            seed=self.args.seed,
            height=self.args.size,
            width=self.args.size,
            reliability_image=(
                pack["reliability_map"] if gate.get("enabled", False) else None
            ),
            gate_min=gate.get("g_min", 0.20),
            gate_late=gate.get("g_late", 0.65),
            gate_power=gate.get("temporal_power", 1.0),
        )

        out_dir.mkdir(parents=True, exist_ok=True)
        auxiliary = {
            "nmap_v4_reliability.png": "reliability_map",
            "nmap_v4_topology.png": "topology_map",
            "nmap_v4_persistence.png": "persistence_map",
            "nmap_v4_fine.png": "fine_map",
            "nmap_v4_meso.png": "meso_map",
            "nmap_v4_coarse.png": "coarse_map",
            "nmap_v4_closure.png": "closure_map",
        }
        for filename, key in auxiliary.items():
            pack[key].save(out_dir / filename)

        metadata.update(
            {
                "proposed_protocol_name": pack["protocol_name"],
                "proposed_protocol_version": pack["protocol_version"],
                "proposed_protocol_definition": NMAP_V4_DEFINITION,
                "nmap_v4_variant": variant,
                "nmap_v4_abstraction_vector": pack["abstraction_vector"],
                "nmap_v4_topology_stats": pack["topology_stats"],
                "nmap_v4_conditioning_plan": plan,
                "nmap_v4_information_policy": pack["information_policy"],
                "nmap_v4_generation_information_policy": {
                    "user_inputs": ["sketch"] if metadata.get("condition_mode") == "sketch_only" else ["sketch", "text"],
                    "semantic_inference": semantic_source if metadata.get("condition_mode") == "sketch_only" else "user_or_dataset_text",
                    "uses_filename": False,
                    "uses_ground_truth_photo": False,
                },
                "nmap_generator_base": self.args.controlnet_model,
                "nmap_v4_auxiliary_files": sorted(auxiliary),
            }
        )
        return image, model_condition, metadata

    def _nmap_v4_semantic_anchor(self, sketch):
        """Infer identity from sketch pixels only; never use filename fallback."""
        if self._semantic_anchor is None:
            self._semantic_anchor = SketchSemanticAnchor(
                extra_candidates=parse_candidate_labels(self.args.nmap_semantic_candidates),
                device="cpu",
            )
        result = self._semantic_anchor.predict(
            sketch,
            min_confidence=self.args.nmap_semantic_min_confidence,
        )
        if not result.available or result.label == "object":
            return None
        return {
            "label": result.label,
            "confidence": float(result.confidence),
            "top_scores": result.top_scores,
            "prompt": result.prompt,
            "negative_prompt_suffix": SketchSemanticAnchor.negative_suffix_for_label(result.label),
            "source": result.source,
        }

    def _apply_nmap_condition_mode(self, prompt, plan, metadata, sketch=None):
        condition_mode = metadata.get("condition_mode")
        if condition_mode == "sketch_only":
            return self._apply_nmap_sketch_only_mode(prompt, plan, metadata, sketch=sketch)
        if condition_mode == "sketch_text":
            return self._apply_nmap_sketch_text_mode(prompt, plan, metadata)
        return prompt, plan

    def _apply_nmap_sketch_only_mode(self, prompt, plan, metadata, sketch=None):
        if self.args.nmap_disable_sketch_only_strict:
            return prompt, plan

        overrides = plan.get("mode_overrides", {}).get("sketch_only", {})
        if not overrides:
            return prompt, plan

        adjusted = copy.deepcopy(plan)
        metadata["nmap_base_prompt"] = metadata.get("prompt", prompt)
        metadata["nmap_mode_override"] = overrides.get("policy", "sketch_only_override")

        override_prompt = overrides.get("prompt")
        if override_prompt:
            prompt = override_prompt
            metadata["prompt"] = prompt

        semantic_anchor = self._resolve_nmap_semantic_anchor(sketch, metadata)
        if semantic_anchor:
            prompt = semantic_anchor["prompt"]
            metadata["prompt"] = prompt
            metadata["nmap_sketch_only_semantic_anchor"] = semantic_anchor
            adjusted["semantic_anchor"] = semantic_anchor

        if overrides.get("guidance_scale") is not None:
            adjusted["guidance_scale"] = float(overrides["guidance_scale"])

        negative_suffix = overrides.get("negative_prompt_suffix")
        if negative_suffix:
            adjusted["negative_prompt"] = f"{NEGATIVE_PROMPT}, {negative_suffix}"

        if semantic_anchor and semantic_anchor.get("negative_prompt_suffix"):
            base_negative = adjusted.get("negative_prompt", NEGATIVE_PROMPT)
            adjusted["negative_prompt"] = f"{base_negative}, {semantic_anchor['negative_prompt_suffix']}"

        if "visibility_calibration" in overrides:
            adjusted["visibility_calibration"] = copy.deepcopy(overrides["visibility_calibration"])

        for key in (
            "line_control_scale",
            "gated_conditioning_scale",
            "control_start_fraction",
            "control_end_fraction",
        ):
            if key in overrides:
                adjusted[key] = overrides[key]

        adjusted.setdefault("reliability_gate", {}).update(overrides.get("reliability_gate", {}))
        return prompt, adjusted

    def _apply_nmap_sketch_text_mode(self, prompt, plan, metadata):
        if self.args.nmap_disable_sketch_text_refinement:
            return prompt, plan

        overrides = plan.get("mode_overrides", {}).get("sketch_text", {})
        if not overrides:
            return prompt, plan

        adjusted = copy.deepcopy(plan)
        metadata["nmap_base_prompt"] = metadata.get("prompt", prompt)
        metadata["nmap_mode_override"] = overrides.get("policy", "sketch_text_refinement")

        suffix = overrides.get("prompt_suffix")
        if suffix and suffix.lower() not in prompt.lower():
            prompt = f"{prompt}, {suffix}"
            metadata["prompt"] = prompt

        if overrides.get("guidance_scale") is not None:
            adjusted["guidance_scale"] = float(overrides["guidance_scale"])

        negative_suffix = overrides.get("negative_prompt_suffix")
        if negative_suffix:
            adjusted["negative_prompt"] = f"{NEGATIVE_PROMPT}, {negative_suffix}"

        for key in (
            "line_control_scale",
            "gated_conditioning_scale",
            "control_start_fraction",
            "control_end_fraction",
        ):
            if key in overrides:
                adjusted[key] = overrides[key]

        adjusted.setdefault("reliability_gate", {}).update(overrides.get("reliability_gate", {}))
        metadata["nmap_sketch_text_refinement"] = {
            "enabled": True,
            "policy": overrides.get("policy", "sketch_text_refinement"),
            "prompt_suffix": suffix,
            "negative_prompt_suffix": negative_suffix,
        }
        return prompt, adjusted

    def _apply_nmap_shape_only_mode(self, plan, metadata):
        adjusted = copy.deepcopy(plan)
        prompt = (
            "a high quality photorealistic studio product image of one single "
            "centered object on a clean white background, crisp visible "
            "boundaries, natural material, realistic lighting, match the supplied "
            "silhouette, proportions, internal contours, and part layout"
        )
        adjusted["guidance_scale"] = 6.2
        adjusted["negative_prompt"] = (
            f"{NEGATIVE_PROMPT}, text, watermark, label, logo, busy background, "
            "extra objects, duplicate object, cropped object, wrong silhouette, "
            "missing parts, misplaced parts, distorted outline, ignore sketch, "
            "flat line drawing, pencil sketch, cartoon"
        )
        base_scale = float(adjusted.get("gated_conditioning_scale", adjusted.get("line_control_scale", 1.0)))
        adjusted["gated_conditioning_scale"] = float(np.clip(base_scale * 1.16, 1.06, 1.30))
        adjusted["line_control_scale"] = float(np.clip(adjusted.get("line_control_scale", 1.0) * 1.08, 0.94, 1.14))
        adjusted["control_start_fraction"] = 0.0
        adjusted["control_end_fraction"] = 1.0
        adjusted["visibility_calibration"] = {
            "enabled": True,
            "variant": "shape_only_contrast",
            "autocontrast_cutoff": 0.2,
            "contrast_factor": 1.28,
            "sharpness_factor": 1.14,
        }
        gate = adjusted.setdefault("reliability_gate", {})
        structural_coverage = float(adjusted.get("recognizability_proxy", 0.0))
        gate["g_min"] = float(np.clip(max(gate.get("g_min", 0.1), 0.46 + 0.10 * structural_coverage), 0.46, 0.66))
        gate["g_late"] = float(np.clip(max(gate.get("g_late", 0.3), 0.80), 0.80, 0.92))
        gate["temporal_power"] = float(np.clip(min(gate.get("temporal_power", 1.0), 0.72), 0.58, 0.72))
        metadata["prompt"] = prompt
        metadata["nmap_shape_only"] = {
            "enabled": True,
            "semantic_anchor": "disabled",
            "protocol_version": SHAPE_ONLY_PROTOCOL_VERSION,
            "condition": self.args.nmap_shape_condition,
            "rerank_candidates": int(self.args.nmap_shape_rerank_candidates),
            "policy": "geometry_only_shape_field_full_control",
        }
        return prompt, adjusted

    def _resolve_nmap_semantic_anchor(self, sketch, metadata):
        mode = self.args.nmap_sketch_only_semantic_anchor
        if mode == "none" or metadata.get("condition_mode") != "sketch_only":
            return None

        if mode == "filename":
            return self._filename_semantic_anchor(metadata)

        result = None
        if mode in {"clip", "auto"}:
            if self._semantic_anchor is None:
                self._semantic_anchor = SketchSemanticAnchor(
                    extra_candidates=parse_candidate_labels(self.args.nmap_semantic_candidates),
                    device="cpu",
                )
            result = self._semantic_anchor.predict(
                sketch,
                min_confidence=self.args.nmap_semantic_min_confidence,
            )
            anchor = {
                "enabled": True,
                "mode": "clip",
                "source": result.source,
                "label": result.label,
                "confidence": float(result.confidence),
                "prompt": result.prompt,
                "negative_prompt_suffix": SketchSemanticAnchor.negative_suffix_for_label(result.label),
                "available": bool(result.available),
                "error": result.error,
                "top_scores": result.top_scores,
            }
            if result.available and result.label != "object":
                return anchor
            if mode == "clip":
                return anchor

        if mode == "auto":
            fallback = self._filename_semantic_anchor(metadata)
            fallback["fallback_from"] = "clip"
            if result is not None:
                fallback["clip_error"] = result.error
                fallback["clip_top_scores"] = result.top_scores
            return fallback
        return None

    @staticmethod
    def _filename_semantic_anchor(metadata):
        raw_label = str(metadata.get("sketch_name", "object")).replace("_", " ").strip().lower() or "object"
        label = _canonical_label_from_text(raw_label)
        prompt = SketchSemanticAnchor.prompt_for_label(label)
        return {
            "enabled": True,
            "mode": "filename",
            "source": "filename_stem_metadata",
            "label": label,
            "confidence": 1.0,
            "prompt": prompt,
            "negative_prompt_suffix": SketchSemanticAnchor.negative_suffix_for_label(label),
            "available": True,
            "error": "",
            "top_scores": [{"label": label, "score": 1.0}],
        }

    def _calibration_config(self, plan):
        variant = self.args.nmap_sketch_only_calibration
        if variant == "none":
            return None
        if variant == "plan":
            config = plan.get("visibility_calibration", {})
            if not config.get("enabled", False):
                return None
            return config
        if variant == "gentle":
            return {
                "enabled": True,
                "variant": "gentle",
                "autocontrast_cutoff": 0.0,
                "contrast_factor": 1.15,
                "sharpness_factor": 1.05,
            }
        if variant == "strong":
            return {
                "enabled": True,
                "variant": "strong",
                "autocontrast_cutoff": 0.5,
                "contrast_factor": 1.35,
                "sharpness_factor": 1.25,
            }
        raise ValueError(f"Unknown NMAP sketch-only calibration: {variant}")

    def _apply_nmap_visibility_calibration(self, image, plan, metadata):
        if metadata.get("condition_mode") != "sketch_only":
            return image
        config = self._calibration_config(plan)
        if not config:
            metadata["nmap_visibility_calibration"] = {"enabled": False}
            return image

        calibrated = ImageOps.autocontrast(
            image.convert("RGB"),
            cutoff=float(config.get("autocontrast_cutoff", 0.0)),
        )
        calibrated = ImageEnhance.Contrast(calibrated).enhance(float(config.get("contrast_factor", 1.0)))
        calibrated = ImageEnhance.Sharpness(calibrated).enhance(float(config.get("sharpness_factor", 1.0)))
        metadata["nmap_visibility_calibration"] = {
            "enabled": True,
            "variant": config.get("variant", self.args.nmap_sketch_only_calibration),
            "autocontrast_cutoff": float(config.get("autocontrast_cutoff", 0.0)),
            "contrast_factor": float(config.get("contrast_factor", 1.0)),
            "sharpness_factor": float(config.get("sharpness_factor", 1.0)),
            "scope": "sketch_only_outputs",
        }
        return calibrated

    def _run_proposed_nmap(self, sketch, prompt, out_dir, metadata):
        from baseline_inference import BaselineZeroShotPipeline

        if self._controlnet is None or not self._controlnet.model_loaded:
            self._controlnet = BaselineZeroShotPipeline(model_key=self.args.controlnet_model)
            if not self._controlnet.model_loaded:
                raise RuntimeError("Could not load SD1.5 ControlNet for proposed NMAP.")

        selected = self._select_nmap_output(sketch, metadata)
        condition = selected[self.args.nmap_condition]
        plan = selected["conditioning_plan"]
        prompt, plan = self._apply_nmap_condition_mode(prompt, plan, metadata, sketch=sketch)

        image = self._controlnet.generate(
            sketch_image=condition,
            prompt=prompt,
            negative_prompt=plan.get("negative_prompt", NEGATIVE_PROMPT),
            num_inference_steps=self.args.steps,
            guidance_scale=plan.get("guidance_scale", self.args.guidance),
            controlnet_conditioning_scale=plan["line_control_scale"],
            control_guidance_start=plan["control_start_fraction"],
            control_guidance_end=plan["control_end_fraction"],
            seed=self.args.seed,
            height=self.args.size,
            width=self.args.size,
        )
        image = self._apply_nmap_visibility_calibration(image, plan, metadata)

        out_dir.mkdir(parents=True, exist_ok=True)
        self._write_nmap_aux(out_dir, selected, metadata, plan, generator_base=self.args.controlnet_model)
        return image, condition, metadata

    def _run_proposed_nmap_gated(self, sketch, prompt, out_dir, metadata):
        from absketch.pipeline import build_pipeline, generate

        if self._nmap_gated_pipe is None:
            self._nmap_gated_pipe = build_pipeline(
                backend="controlnet",
                device=self.device,
            )

        selected = self._select_nmap_output(sketch, metadata)
        condition = selected[self.args.nmap_condition]
        plan = selected["conditioning_plan"]
        prompt, plan = self._apply_nmap_condition_mode(prompt, plan, metadata, sketch=sketch)
        gate = plan.get("reliability_gate", {})
        estimator = FixedReliabilityEstimator(selected["reliability_map"])

        image = generate(
            self._nmap_gated_pipe,
            condition,
            prompt,
            gate_on=True,
            estimator=estimator,
            negative_prompt=plan.get("negative_prompt", NEGATIVE_PROMPT),
            steps=self.args.steps,
            guidance=plan.get("guidance_scale", self.args.guidance),
            seed=self.args.seed,
            g_min=float(gate.get("g_min", self.args.nmap_gate_min)),
            g_late=float(gate.get("g_late", self.args.nmap_gate_late)),
            p=float(gate.get("temporal_power", self.args.nmap_gate_power)),
            cond_scale=float(plan.get("gated_conditioning_scale", plan["line_control_scale"])),
            size=self.args.size,
        )
        image = self._apply_nmap_visibility_calibration(image, plan, metadata)

        out_dir.mkdir(parents=True, exist_ok=True)
        self._write_nmap_aux(out_dir, selected, metadata, plan, generator_base="absketch_controlnet_gated")
        metadata["nmap_gate_backend"] = "absketch_controlnet"
        metadata["nmap_gate_source"] = "nmap_reliability_map"
        metadata["nmap_gate_parameters"] = {
            "g_min": float(gate.get("g_min", self.args.nmap_gate_min)),
            "g_late": float(gate.get("g_late", self.args.nmap_gate_late)),
            "temporal_power": float(gate.get("temporal_power", self.args.nmap_gate_power)),
            "cond_scale": float(plan.get("gated_conditioning_scale", plan["line_control_scale"])),
        }
        return image, condition, metadata

    def _run_proposed_nmap_shape_only(self, sketch, prompt, out_dir, metadata):
        from absketch.pipeline import build_pipeline, generate

        if self._nmap_gated_pipe is None:
            self._nmap_gated_pipe = build_pipeline(
                backend="controlnet",
                device=self.device,
            )

        selected = self._select_nmap_output(sketch, metadata)
        condition = selected.get(self.args.nmap_shape_condition, selected.get("shape_field", selected["sketch"]))
        plan = selected["conditioning_plan"]
        prompt, plan = self._apply_nmap_shape_only_mode(plan, metadata)
        gate = plan.get("reliability_gate", {})
        reliability = selected.get("shape_reliability_map", selected["reliability_map"])
        estimator = FixedReliabilityEstimator(reliability)

        out_dir.mkdir(parents=True, exist_ok=True)
        candidates = []
        cond_multipliers = [1.0, 1.08, 0.94, 1.16, 0.88]
        total = max(1, int(self.args.nmap_shape_rerank_candidates))
        for candidate_index in range(total):
            candidate_seed = int(self.args.seed + candidate_index * self.args.nmap_shape_rerank_seed_stride)
            cond_scale = float(plan["gated_conditioning_scale"] * cond_multipliers[candidate_index % len(cond_multipliers)])
            image = generate(
                self._nmap_gated_pipe,
                condition,
                prompt,
                gate_on=True,
                estimator=estimator,
                negative_prompt=plan.get("negative_prompt", NEGATIVE_PROMPT),
                steps=self.args.steps,
                guidance=plan.get("guidance_scale", self.args.guidance),
                seed=candidate_seed,
                g_min=float(gate.get("g_min", self.args.nmap_gate_min)),
                g_late=float(gate.get("g_late", self.args.nmap_gate_late)),
                p=float(gate.get("temporal_power", self.args.nmap_gate_power)),
                cond_scale=cond_scale,
                size=self.args.size,
            )
            score = self._score_shape_only_candidate(sketch, image, reliability)
            if total > 1:
                image.save(out_dir / f"candidate_{candidate_index:02d}.png")
            candidates.append(
                {
                    "index": candidate_index,
                    "seed": candidate_seed,
                    "cond_scale": cond_scale,
                    "score": score,
                    "image": image,
                }
            )

        best = max(candidates, key=lambda item: item["score"]["shape_score"])
        image = best["image"]
        image = self._apply_nmap_visibility_calibration(image, plan, metadata)

        self._write_nmap_aux(out_dir, selected, metadata, plan, generator_base="absketch_controlnet_shape_only")
        metadata["proposed_protocol_version"] = SHAPE_ONLY_PROTOCOL_VERSION
        metadata["proposed_protocol_definition"] = SHAPE_ONLY_PROTOCOL_DEFINITION
        metadata["nmap_gate_backend"] = "absketch_controlnet"
        metadata["nmap_gate_source"] = "nmap_shape_reliability_map"
        metadata["nmap_gate_parameters"] = {
            "g_min": float(gate.get("g_min", self.args.nmap_gate_min)),
            "g_late": float(gate.get("g_late", self.args.nmap_gate_late)),
            "temporal_power": float(gate.get("temporal_power", self.args.nmap_gate_power)),
            "cond_scale": float(best["cond_scale"]),
        }
        metadata["nmap_shape_only_rerank"] = {
            "selected_index": int(best["index"]),
            "selected_seed": int(best["seed"]),
            "candidate_count": len(candidates),
            "ranking_metric": "geometry_only_edge_f1_weighted_f1_chamfer_quality",
            "candidates": [
                {
                    "index": int(item["index"]),
                    "seed": int(item["seed"]),
                    "cond_scale": float(item["cond_scale"]),
                    **item["score"],
                }
                for item in candidates
            ],
        }
        return image, condition, metadata

    def _run_proposed_nmap_identity_guided(self, sketch, prompt, out_dir, metadata):
        from absketch.pipeline import build_pipeline, generate

        if self._nmap_gated_pipe is None:
            self._nmap_gated_pipe = build_pipeline(
                backend="controlnet",
                device=self.device,
            )

        selected = self._select_nmap_output(sketch, metadata)
        condition = selected.get(
            self.args.nmap_identity_condition,
            selected.get("shape_field", selected["sketch"]),
        )
        plan = selected["conditioning_plan"]
        semantic_anchor = self._identity_guided_anchor(sketch, metadata)
        prompt, plan = self._apply_nmap_identity_guided_mode(plan, metadata, semantic_anchor)
        gate = plan.get("reliability_gate", {})
        reliability = selected.get("shape_reliability_map", selected["reliability_map"])
        estimator = FixedReliabilityEstimator(reliability)

        out_dir.mkdir(parents=True, exist_ok=True)
        candidates = []
        cond_multipliers = [1.0, 1.08, 0.94, 1.16, 0.88]
        total = max(1, int(self.args.nmap_identity_rerank_candidates))
        for candidate_index in range(total):
            candidate_seed = int(self.args.seed + candidate_index * self.args.nmap_identity_rerank_seed_stride)
            cond_scale = float(
                np.clip(
                    plan["gated_conditioning_scale"] * cond_multipliers[candidate_index % len(cond_multipliers)],
                    0.88,
                    1.48,
                )
            )
            image = generate(
                self._nmap_gated_pipe,
                condition,
                prompt,
                gate_on=True,
                estimator=estimator,
                negative_prompt=plan.get("negative_prompt", NEGATIVE_PROMPT),
                steps=self.args.steps,
                guidance=plan.get("guidance_scale", self.args.guidance),
                seed=candidate_seed,
                g_min=float(gate.get("g_min", self.args.nmap_gate_min)),
                g_late=float(gate.get("g_late", self.args.nmap_gate_late)),
                p=float(gate.get("temporal_power", self.args.nmap_gate_power)),
                cond_scale=cond_scale,
                size=self.args.size,
            )
            score = self._score_identity_guided_candidate(sketch, image, reliability, semantic_anchor["prompt"])
            if total > 1:
                image.save(out_dir / f"candidate_{candidate_index:02d}.png")
            candidates.append(
                {
                    "index": candidate_index,
                    "seed": candidate_seed,
                    "cond_scale": cond_scale,
                    "score": score,
                    "image": image,
                }
            )

        best = max(candidates, key=lambda item: item["score"]["identity_shape_score"])
        image = best["image"]
        image = self._apply_nmap_visibility_calibration(image, plan, metadata)

        self._write_nmap_aux(out_dir, selected, metadata, plan, generator_base="absketch_controlnet_identity_guided")
        metadata["proposed_protocol_version"] = IDENTITY_GUIDED_PROTOCOL_VERSION
        metadata["proposed_protocol_definition"] = IDENTITY_GUIDED_PROTOCOL_DEFINITION
        metadata["nmap_gate_backend"] = "absketch_controlnet"
        metadata["nmap_gate_source"] = "nmap_shape_reliability_map"
        metadata["nmap_gate_parameters"] = {
            "g_min": float(gate.get("g_min", self.args.nmap_gate_min)),
            "g_late": float(gate.get("g_late", self.args.nmap_gate_late)),
            "temporal_power": float(gate.get("temporal_power", self.args.nmap_gate_power)),
            "cond_scale": float(best["cond_scale"]),
        }
        metadata["nmap_identity_guided_rerank"] = {
            "selected_index": int(best["index"]),
            "selected_seed": int(best["seed"]),
            "candidate_count": len(candidates),
            "ranking_metric": "edge_f1_weighted_f1_chamfer_clip_identity_quality",
            "candidates": [
                {
                    "index": int(item["index"]),
                    "seed": int(item["seed"]),
                    "cond_scale": float(item["cond_scale"]),
                    **item["score"],
                }
                for item in candidates
            ],
        }
        return image, condition, metadata

    def _identity_guided_anchor(self, sketch, metadata):
        if self._semantic_anchor is None:
            self._semantic_anchor = SketchSemanticAnchor(
                extra_candidates=parse_candidate_labels(self.args.nmap_semantic_candidates),
                device="cpu",
            )
        result = self._semantic_anchor.predict(
            sketch,
            min_confidence=self.args.nmap_semantic_min_confidence,
        )
        anchor = {
            "enabled": True,
            "mode": "clip_zero_shot_auto",
            "source": result.source,
            "label": result.label,
            "confidence": float(result.confidence),
            "prompt": result.prompt,
            "negative_prompt_suffix": SketchSemanticAnchor.negative_suffix_for_label(result.label),
            "available": bool(result.available),
            "error": result.error,
            "top_scores": result.top_scores,
        }
        if (not result.available or result.label == "object") and self.args.nmap_identity_allow_filename_fallback:
            fallback = self._filename_semantic_anchor(metadata)
            fallback["fallback_from"] = "clip_zero_shot_auto"
            fallback["clip_error"] = result.error
            fallback["clip_top_scores"] = result.top_scores
            anchor = fallback
        metadata["nmap_sketch_identity_anchor"] = anchor
        return anchor

    def _apply_nmap_identity_guided_mode(self, plan, metadata, semantic_anchor):
        adjusted = copy.deepcopy(plan)
        prompt = semantic_anchor["prompt"]
        adjusted["guidance_scale"] = 7.0
        adjusted["negative_prompt"] = (
            f"{NEGATIVE_PROMPT}, {semantic_anchor.get('negative_prompt_suffix', '')}, "
            "wrong object, ignore sketch, missing parts, extra object, cropped object"
        )
        base_scale = float(adjusted.get("gated_conditioning_scale", adjusted.get("line_control_scale", 1.0)))
        adjusted["gated_conditioning_scale"] = float(np.clip(base_scale * 1.18, 1.08, 1.34))
        adjusted["line_control_scale"] = float(np.clip(adjusted.get("line_control_scale", 1.0) * 1.08, 0.94, 1.14))
        adjusted["control_start_fraction"] = 0.0
        adjusted["control_end_fraction"] = 1.0
        adjusted["visibility_calibration"] = {
            "enabled": True,
            "variant": "identity_guided_contrast",
            "autocontrast_cutoff": 0.2,
            "contrast_factor": 1.18,
            "sharpness_factor": 1.08,
        }
        gate = adjusted.setdefault("reliability_gate", {})
        recognizability = float(adjusted.get("recognizability_proxy", 0.0))
        gate["g_min"] = float(np.clip(max(gate.get("g_min", 0.1), 0.40 + 0.10 * recognizability), 0.40, 0.60))
        gate["g_late"] = float(np.clip(max(gate.get("g_late", 0.3), 0.72), 0.72, 0.88))
        gate["temporal_power"] = float(np.clip(min(gate.get("temporal_power", 1.0), 0.80), 0.62, 0.80))
        metadata["prompt"] = prompt
        metadata["nmap_identity_guided"] = {
            "enabled": True,
            "protocol_version": IDENTITY_GUIDED_PROTOCOL_VERSION,
            "condition": self.args.nmap_identity_condition,
            "rerank_candidates": int(self.args.nmap_identity_rerank_candidates),
            "policy": "automatic_sketch_recognition_shape_field_self_rerank",
        }
        return prompt, adjusted

    def _score_identity_guided_candidate(self, sketch, image, reliability, prompt):
        shape = self._score_shape_only_candidate(sketch, image, reliability)
        clip_score = self._candidate_clip_score(image, prompt)
        identity_shape_score = (
            shape["shape_score"]
            + 2.20 * clip_score
            + 0.35 * shape["edge_f1"]
            - 0.010 * min(shape["chamfer_px"], 60.0)
        )
        return {
            **shape,
            "clip_identity_score": float(clip_score),
            "identity_shape_score": float(identity_shape_score),
        }

    def _candidate_clip_score(self, image, prompt):
        if self._candidate_clip_scorer is None:
            from evaluate_comparison_metrics import CLIPScorer

            self._candidate_clip_scorer = CLIPScorer(device="cpu")
        if not self._candidate_clip_scorer.available:
            return 0.0
        try:
            return float(self._candidate_clip_scorer.score(image, prompt))
        except Exception:
            return 0.0

    @staticmethod
    def _score_shape_only_candidate(sketch, image, reliability):
        from evaluate_rap_metrics import edge_alignment_metrics, image_quality_metrics

        metrics = edge_alignment_metrics(sketch, image, reliability_image=reliability)
        quality = image_quality_metrics(image)
        sketch_pixels = max(float(metrics.get("sketch_stroke_pixels", 1)), 1.0)
        edge_pixels = max(float(metrics.get("generated_edge_pixels", 1)), 1.0)
        edge_ratio_penalty = abs(float(np.log(edge_pixels / sketch_pixels)))
        chamfer = float(metrics.get("chamfer_px", 999.0))
        edge_f1 = float(metrics.get("edge_f1", 0.0))
        weighted_f1 = float(metrics.get("weighted_edge_f1", edge_f1))
        sharpness = float(quality.get("sharpness_laplacian", 0.0))
        contrast = float(quality.get("contrast_std", 0.0))
        shape_score = (
            1.25 * weighted_f1
            + 0.75 * edge_f1
            - 0.030 * min(chamfer, 60.0)
            - 0.045 * min(edge_ratio_penalty, 8.0)
            + 0.000018 * min(sharpness, 8000.0)
            + 0.0015 * min(contrast, 90.0)
        )
        return {
            "shape_score": float(shape_score),
            "edge_f1": edge_f1,
            "weighted_edge_f1": weighted_f1,
            "chamfer_px": chamfer,
            "generated_edge_pixels": int(metrics.get("generated_edge_pixels", 0)),
            "sketch_stroke_pixels": int(metrics.get("sketch_stroke_pixels", 0)),
            "edge_ratio_penalty": float(edge_ratio_penalty),
            "sharpness_laplacian": sharpness,
            "contrast_std": contrast,
        }

    def _select_nmap_output(self, sketch, metadata):
        nmap_results = self.nmap.generate_levels(sketch, source_image=None, seed=self.args.seed)
        if self.args.nmap_level == "auto":
            score = self.nmap.score_sketch(sketch)
            estimated = score["metrics"]["estimated_abstraction"]
            selected = min(
                nmap_results,
                key=lambda item: abs(item["params"]["target_abstraction"] - estimated),
            )
            metadata["nmap_auto_estimated_abstraction"] = float(estimated)
        else:
            selected = [item for item in nmap_results if item["name"] == self.args.nmap_level][0]
        return selected

    def _write_nmap_aux(self, out_dir, selected, metadata, plan, generator_base):
        selected["sketch"].save(out_dir / "nmap_sketch.png")
        selected["reliability_map"].save(out_dir / "nmap_reliability_map.png")
        if "shape_field" in selected:
            selected["shape_field"].save(out_dir / "nmap_shape_field.png")
        if "shape_reliability_map" in selected:
            selected["shape_reliability_map"].save(out_dir / "nmap_shape_reliability_map.png")
        selected["color_hint"].save(out_dir / "nmap_color_hint.png")
        selected["shadow_hint"].save(out_dir / "nmap_shadow_hint.png")
        selected["condition_rgb"].save(out_dir / "nmap_condition_rgb.png")

        metadata["nmap_level"] = selected["name"]
        metadata["nmap_protocol_version"] = self.args.nmap_version
        metadata["nmap_condition"] = self.args.nmap_condition
        metadata["proposed_protocol_name"] = PROPOSED_PROTOCOL_NAME
        metadata["proposed_protocol_version"] = PROPOSED_PROTOCOL_VERSION
        metadata["proposed_protocol_definition"] = PROPOSED_PROTOCOL_DEFINITION
        metadata["nmap_selection_policy"] = (
            "auto_match_estimated_abstraction"
            if self.args.nmap_level == "auto"
            else "fixed_level"
        )
        metadata["nmap_generator_base"] = generator_base
        metadata["nmap_conditioning_plan"] = plan
        metadata["nmap_metrics"] = selected["metrics"]
        metadata["nmap_params"] = selected.get("params", {})
        metadata["nmap_auxiliary_files"] = {
            "sketch": "nmap_sketch.png",
            "reliability_map": "nmap_reliability_map.png",
            "shape_field": "nmap_shape_field.png" if "shape_field" in selected else "",
            "shape_reliability_map": "nmap_shape_reliability_map.png" if "shape_reliability_map" in selected else "",
            "color_hint": "nmap_color_hint.png",
            "shadow_hint": "nmap_shadow_hint.png",
            "condition_rgb": "nmap_condition_rgb.png",
        }

    def _run_proposed_rap(self, sketch, prompt, out_dir, metadata):
        from baseline_inference import BaselineZeroShotPipeline

        if self._controlnet is None or not self._controlnet.model_loaded:
            self._controlnet = BaselineZeroShotPipeline(model_key=self.args.controlnet_model)
            if not self._controlnet.model_loaded:
                raise RuntimeError("Could not load SD1.5 ControlNet for proposed RAP.")

        rap_results = self.rap.generate_levels(sketch, seed=self.args.seed)
        selected = [item for item in rap_results if item["name"] == self.args.rap_level][0]
        condition = selected["weighted_sketch"] if self.args.rap_condition == "weighted" else selected["sketch"]
        plan = selected["conditioning_plan"]

        image = self._controlnet.generate(
            sketch_image=condition,
            prompt=prompt,
            negative_prompt=NEGATIVE_PROMPT,
            num_inference_steps=self.args.steps,
            guidance_scale=self.args.guidance,
            controlnet_conditioning_scale=plan["control_scale"],
            control_guidance_start=plan["control_start_fraction"],
            control_guidance_end=plan["control_end_fraction"],
            seed=self.args.seed,
            height=self.args.size,
            width=self.args.size,
        )
        metadata["rap_conditioning_plan"] = plan
        metadata["rap_metrics"] = selected["metrics"]
        return image, condition, metadata

    def _run_controlnet_sd15(self, sketch, prompt, out_dir, metadata):
        from baseline_inference import BaselineZeroShotPipeline

        if self._controlnet is None or not self._controlnet.model_loaded:
            self._controlnet = BaselineZeroShotPipeline(model_key=self.args.controlnet_model)
            if not self._controlnet.model_loaded:
                raise RuntimeError("Could not load SD1.5 ControlNet.")

        model_condition = self._controlnet.prepare_condition(sketch)
        image = self._controlnet.generate(
            sketch_image=model_condition,
            prompt=prompt,
            negative_prompt=NEGATIVE_PROMPT,
            num_inference_steps=self.args.steps,
            guidance_scale=self.args.guidance,
            controlnet_conditioning_scale=1.0,
            control_guidance_start=0.0,
            control_guidance_end=1.0,
            seed=self.args.seed,
            height=self.args.size,
            width=self.args.size,
        )
        metadata["condition_preprocessing"] = "border_relative_white_lines_on_black"
        return image, model_condition, metadata

    def _run_proposed_hag_gen(self, sketch, prompt, out_dir, metadata):
        from hag_gen.inference import HAGGenerationPipeline

        if self._hag_gen is None:
            self._hag_gen = HAGGenerationPipeline(
                self.args.hag_bundle,
                base_model=self.args.hag_base_model,
                device=self.device,
            )
        image, condition, reliability, hag_metadata = self._hag_gen.generate(
            sketch,
            prompt=prompt,
            negative_prompt=NEGATIVE_PROMPT,
            size=self.args.size,
            steps=self.args.steps,
            guidance_scale=self.args.guidance,
            control_scale=self.args.hag_control_scale,
            seed=self.args.seed,
        )
        out_dir.mkdir(parents=True, exist_ok=True)
        reliability.save(out_dir / "hierarchy_reliability.png")
        metadata.update(hag_metadata)
        metadata.update({
            "method": "proposed_hag_gen",
            "architecture": (
                "hierarchical_sketch_encoder_plus_graph_message_passing_plus_"
                "sketch_tokens_plus_learned_spatial_controlnet"
            ),
            "condition_preprocessing": "black_ink_on_white",
            "reliability_image": "hierarchy_reliability.png",
        })
        return image, condition.convert("RGB"), metadata

    def _run_proposed_nmap_stage_b(
        self, sketch, prompt, out_dir, metadata, mode="full"
    ):
        """Run the actually trained NMAP reliability estimator and release gate."""
        from baseline_inference import BaselineZeroShotPipeline

        if self.args.controlnet_model != "sd15_scribble":
            raise ValueError(
                "Stage B was trained with sd15_scribble; use --controlnet-model sd15_scribble"
            )
        if self._controlnet is None or not self._controlnet.model_loaded:
            self._controlnet = BaselineZeroShotPipeline(model_key="sd15_scribble")
            if not self._controlnet.model_loaded:
                raise RuntimeError("Could not load the shared SD1.5 Scribble ControlNet")
        if self._stage_b_controller is None:
            hybrid_root = ROOT / "hybrid_training"
            if str(hybrid_root) not in sys.path:
                sys.path.insert(0, str(hybrid_root))
            from nmap_hybrid.inference import LearnedReleaseController

            self._stage_b_controller = LearnedReleaseController(
                self.args.stage_a_checkpoint,
                self.args.stage_b_checkpoint,
                device=self.device,
            )

        model_condition = self._controlnet.prepare_condition(sketch).resize(
            (self.args.size, self.args.size), Image.Resampling.LANCZOS
        )
        reliability_image, abstraction = self._stage_b_controller.prepare(model_condition)
        out_dir.mkdir(parents=True, exist_ok=True)
        reliability_image.save(out_dir / "stage_b_reliability.png")
        train_timesteps = int(
            getattr(self._controlnet.pipeline.scheduler.config, "num_train_timesteps", 1000)
        )
        with self._stage_b_controller.install(
            self._controlnet.pipeline.controlnet,
            num_train_timesteps=train_timesteps,
            mode=mode,
        ):
            image = self._controlnet.generate(
                sketch_image=model_condition,
                prompt=prompt,
                negative_prompt=NEGATIVE_PROMPT,
                num_inference_steps=self.args.steps,
                guidance_scale=self.args.guidance,
                controlnet_conditioning_scale=1.0,
                control_guidance_start=0.0,
                control_guidance_end=1.0,
                seed=self.args.seed,
                height=self.args.size,
                width=self.args.size,
            )
        metadata.update(self._stage_b_controller.metadata())
        metadata.update({
            "architecture": "stage_a_reliability_unet_plus_stage_b_learned_release_gate",
            "stage_b_ablation_mode": mode,
            "stage_b_ablation_definition": {
                "full": "trained reliability, abstraction and timestep inputs",
                "no_reliability": "replace spatial reliability with constant 0.5",
                "no_abstraction": "replace scalar abstraction with constant 0.5",
                "spatial_only": "freeze gate timestep at final denoising state",
                "temporal_only": "replace reliability and abstraction with constants",
                "fixed_schedule": "replace learned gate with uniform 0.75 late control",
            }[mode],
            "abstraction_score": abstraction,
            "gate_scale_summary": self._stage_b_controller.scale_summary(),
            "condition_preprocessing": "border_relative_white_lines_on_black",
            "reliability_image": "stage_b_reliability.png",
            "shared_backbone_with_controlnet": True,
        })
        return image, model_condition, metadata

    def _run_t2i_adapter(self, sketch, prompt, out_dir, metadata):
        from diffusers import StableDiffusionAdapterPipeline, T2IAdapter, UniPCMultistepScheduler

        if self._t2i_adapter is None:
            adapter = T2IAdapter.from_pretrained(
                self.args.t2i_adapter_model,
                torch_dtype=self.dtype,
                use_safetensors=False,
            )
            pipe = StableDiffusionAdapterPipeline.from_pretrained(
                self.args.t2i_base_model,
                adapter=adapter,
                torch_dtype=self.dtype,
                safety_checker=None,
            )
            pipe.scheduler = UniPCMultistepScheduler.from_config(pipe.scheduler.config)
            pipe = pipe.to(self.device)
            self._t2i_adapter = pipe
            try:
                self._t2i_adapter.vae.enable_slicing()
            except Exception:
                pass

        generator_device = "cpu" if self.device == "mps" else self.device
        generator = torch.Generator(device=generator_device).manual_seed(self.args.seed)
        from baseline_inference import BaselineZeroShotPipeline

        adapter_image = BaselineZeroShotPipeline.prepare_condition(sketch).convert("L")
        output = self._t2i_adapter(
            prompt=prompt,
            negative_prompt=NEGATIVE_PROMPT,
            image=adapter_image,
            num_inference_steps=self.args.steps,
            guidance_scale=self.args.guidance,
            adapter_conditioning_scale=self.args.t2i_scale,
            generator=generator,
            height=self.args.size,
            width=self.args.size,
        )
        metadata["condition_preprocessing"] = "border_relative_white_lines_on_black"
        return output.images[0], adapter_image.convert("RGB"), metadata

    @staticmethod
    def _photo_edit_condition(sketch, size):
        """Return a conventional black-on-white sketch for image editors."""
        gray = ImageOps.autocontrast(sketch.convert("L")).resize((size, size))
        array = np.asarray(gray)
        border = np.concatenate([array[0], array[-1], array[:, 0], array[:, -1]])
        if float(np.median(border)) < 127.0:
            gray = ImageOps.invert(gray)
        return gray.convert("RGB")

    def _run_sd15_img2img(self, sketch, prompt, out_dir, metadata):
        """Generic SDEdit-style baseline with no dedicated sketch controller."""
        from diffusers import StableDiffusionImg2ImgPipeline, UniPCMultistepScheduler

        if self._sd_img2img is None:
            pipe = StableDiffusionImg2ImgPipeline.from_pretrained(
                self.args.sd_img2img_model,
                torch_dtype=self.dtype,
                safety_checker=None,
            )
            pipe.scheduler = UniPCMultistepScheduler.from_config(pipe.scheduler.config)
            pipe = pipe.to(self.device)
            try:
                pipe.vae.enable_slicing()
            except Exception:
                pass
            self._sd_img2img = pipe

        condition = self._photo_edit_condition(sketch, self.args.size)
        generator_device = "cpu" if self.device == "mps" else self.device
        generator = torch.Generator(device=generator_device).manual_seed(self.args.seed)
        output = self._sd_img2img(
            prompt=prompt,
            negative_prompt=NEGATIVE_PROMPT,
            image=condition,
            strength=self.args.sd_img2img_strength,
            num_inference_steps=self.args.steps,
            guidance_scale=self.args.guidance,
            generator=generator,
        )
        metadata.update(
            {
                "baseline_family": "generic_image_to_image_diffusion",
                "baseline_protocol": "SDEdit-style latent noising and denoising",
                "img2img_strength": self.args.sd_img2img_strength,
                "condition_preprocessing": "polarity_normalized_black_lines_on_white",
            }
        )
        return output.images[0], condition, metadata

    def _run_instruct_pix2pix(self, sketch, prompt, out_dir, metadata):
        """Instruction-tuned editor baseline using the sketch as its source image."""
        from diffusers import (
            EulerAncestralDiscreteScheduler,
            StableDiffusionInstructPix2PixPipeline,
        )

        if self._instruct_pix2pix is None:
            pipe = StableDiffusionInstructPix2PixPipeline.from_pretrained(
                self.args.instruct_pix2pix_model,
                torch_dtype=self.dtype,
                safety_checker=None,
            )
            pipe.scheduler = EulerAncestralDiscreteScheduler.from_config(pipe.scheduler.config)
            pipe = pipe.to(self.device)
            try:
                pipe.vae.enable_slicing()
            except Exception:
                pass
            self._instruct_pix2pix = pipe

        condition = self._photo_edit_condition(sketch, self.args.size)
        if metadata.get("condition_mode") == "sketch_only":
            instruction = (
                "Turn this sketch into a high quality photorealistic image while preserving "
                "its silhouette, part layout, pose and spatial relationships"
            )
        else:
            instruction = (
                f"Turn this sketch into {prompt} while preserving its silhouette, part layout, "
                "pose and spatial relationships"
            )
        generator_device = "cpu" if self.device == "mps" else self.device
        generator = torch.Generator(device=generator_device).manual_seed(self.args.seed)
        output = self._instruct_pix2pix(
            prompt=instruction,
            image=condition,
            num_inference_steps=self.args.steps,
            guidance_scale=self.args.guidance,
            image_guidance_scale=self.args.instruct_pix2pix_image_guidance,
            generator=generator,
        )
        metadata.update(
            {
                "prompt": instruction,
                "baseline_family": "instruction_tuned_image_editing",
                "image_guidance_scale": self.args.instruct_pix2pix_image_guidance,
                "condition_preprocessing": "polarity_normalized_black_lines_on_white",
            }
        )
        return output.images[0], condition, metadata

    def _run_flux_controlnet(self, sketch, prompt, out_dir, metadata):
        from diffusers import FluxControlNetModel, FluxControlNetPipeline

        if self._flux is None:
            controlnet = FluxControlNetModel.from_pretrained(
                self.args.flux_controlnet_model,
                torch_dtype=self.dtype,
            )
            pipe = FluxControlNetPipeline.from_pretrained(
                self.args.flux_base_model,
                controlnet=controlnet,
                torch_dtype=self.dtype,
            )
            pipe = pipe.to(self.device)
            try:
                pipe.enable_model_cpu_offload()
            except Exception:
                pass
            self._flux = pipe

        generator_device = "cpu" if self.device == "mps" else self.device
        generator = torch.Generator(device=generator_device).manual_seed(self.args.seed)
        output = self._flux(
            prompt=prompt,
            control_image=sketch,
            num_inference_steps=self.args.flux_steps or self.args.steps,
            guidance_scale=self.args.flux_guidance,
            controlnet_conditioning_scale=self.args.flux_control_scale,
            generator=generator,
            height=self.args.size,
            width=self.args.size,
        )
        return output.images[0], sketch, metadata

    def _run_readout_guidance_placeholder(self, sketch, prompt, out_dir, metadata):
        metadata["status"] = "unavailable"
        metadata["error"] = (
            "Readout Guidance requires the official google-research/readout_guidance "
            "implementation plus trained edge/depth/pose readout head weights. The "
            "official repository targets a separate Python 3.8 environment and does "
            "not ship inside this dissertation repo, so this run is recorded as an "
            "unavailable external baseline rather than a fabricated result."
        )
        return None, sketch, metadata


def write_run(out_dir, sketch, condition, image, metadata):
    out_dir.mkdir(parents=True, exist_ok=True)
    sketch.save(out_dir / "input_sketch.png")
    condition.save(out_dir / "condition_image.png")
    if image is not None:
        image.save(out_dir / "generated.png")
    else:
        Image.new("RGB", sketch.size, (200, 200, 200)).save(out_dir / "generated.png")
    (out_dir / "metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description="Run multi-method sketch generation comparison.")
    parser.add_argument("--sketch", type=str)
    parser.add_argument("--folder", type=str, default="input_sketches")
    parser.add_argument("--output", type=str, default="results/method_comparison")
    parser.add_argument("--prompt-map", type=str, default=None, help="JSON mapping sketch stems to text prompts")
    parser.add_argument(
        "--methods",
        nargs="+",
        default=[
            "proposed_nmap_v4",
            "controlnet_sd15",
            "t2i_adapter",
            "sd15_img2img",
            "instruct_pix2pix",
        ],
    )
    parser.add_argument("--conditions", nargs="+", default=["sketch_only", "sketch_text"], choices=["sketch_only", "sketch_text"])
    parser.add_argument("--steps", type=int, default=8)
    parser.add_argument("--guidance", type=float, default=7.5)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--size", type=int, default=512)
    parser.add_argument("--nmap-version", default="v2", choices=["v1", "v2"])
    parser.add_argument("--nmap-disable-region-reliability", action="store_true")
    parser.add_argument("--nmap-level", default="auto")
    parser.add_argument(
        "--nmap-condition",
        choices=[
            "sketch",
            "shape_field",
            "reliability_map",
            "shape_reliability_map",
            "color_hint",
            "shadow_hint",
            "condition_rgb",
        ],
        default="sketch",
    )
    parser.add_argument(
        "--nmap-shape-condition",
        choices=["shape_field", "sketch", "condition_rgb"],
        default="shape_field",
        help="Condition image used by proposed_nmap_shape_only.",
    )
    parser.add_argument(
        "--nmap-shape-rerank-candidates",
        type=int,
        default=1,
        help="Generate this many no-anchor candidates and keep the best by sketch-only geometry metrics.",
    )
    parser.add_argument(
        "--nmap-shape-rerank-seed-stride",
        type=int,
        default=997,
        help="Seed offset between shape-only reranking candidates.",
    )
    parser.add_argument(
        "--nmap-identity-condition",
        choices=["shape_field", "sketch", "condition_rgb"],
        default="shape_field",
        help="Condition image used by proposed_nmap_identity_guided.",
    )
    parser.add_argument(
        "--nmap-identity-rerank-candidates",
        type=int,
        default=3,
        help="Generate this many identity-guided candidates and keep the best by shape plus CLIP identity metrics.",
    )
    parser.add_argument(
        "--nmap-identity-rerank-seed-stride",
        type=int,
        default=997,
        help="Seed offset between identity-guided reranking candidates.",
    )
    parser.add_argument(
        "--nmap-identity-allow-filename-fallback",
        action="store_true",
        help="Use the sketch filename as fallback only if automatic sketch recognition is unavailable.",
    )
    parser.add_argument("--nmap-gate-min", type=float, default=0.10)
    parser.add_argument("--nmap-gate-late", type=float, default=0.30)
    parser.add_argument("--nmap-gate-power", type=float, default=1.0)
    parser.add_argument("--nmap-disable-sketch-only-strict", action="store_true")
    parser.add_argument(
        "--nmap-sketch-only-calibration",
        choices=["plan", "none", "gentle", "strong"],
        default="plan",
    )
    parser.add_argument("--nmap-disable-sketch-text-refinement", action="store_true")
    parser.add_argument(
        "--nmap-sketch-only-semantic-anchor",
        choices=["none", "clip", "filename", "auto"],
        default="clip",
        help="Infer an internal semantic prompt from the sketch for sketch-only NMAP runs.",
    )
    parser.add_argument(
        "--nmap-semantic-min-confidence",
        type=float,
        default=0.16,
        help="Minimum CLIP zero-shot confidence before the semantic anchor falls back to object/auto fallback.",
    )
    parser.add_argument(
        "--nmap-semantic-candidates",
        default=None,
        help="Comma-separated labels or a text file of extra labels for sketch-only semantic anchoring.",
    )
    parser.add_argument("--rap-level", default="faithful")
    parser.add_argument("--rap-condition", choices=["weighted", "plain"], default="weighted")
    parser.add_argument("--controlnet-model", default="sd15_hed", choices=["sd15_hed", "sd15_canny", "sd15_scribble"])
    parser.add_argument(
        "--t2i-base-model", default="stable-diffusion-v1-5/stable-diffusion-v1-5"
    )
    parser.add_argument("--t2i-adapter-model", default="TencentARC/t2iadapter_sketch_sd15v2")
    parser.add_argument("--t2i-scale", type=float, default=1.0)
    parser.add_argument(
        "--hag-bundle",
        default=(
            "results/kaggle/hag_stage_b_pilot_complete/hag_gen_stage_b_pilot/"
            "stage_b/best"
        ),
    )
    parser.add_argument(
        "--hag-base-model",
        default="stable-diffusion-v1-5/stable-diffusion-v1-5",
    )
    parser.add_argument("--hag-control-scale", type=float, default=1.0)
    parser.add_argument(
        "--stage-a-checkpoint",
        default="results/hybrid_training/stage_a_coco_val2017_mps/best.pt",
    )
    parser.add_argument(
        "--stage-b-checkpoint",
        default="results/hybrid_training/stage_b_coco_val2017_t4/best.pt",
    )
    parser.add_argument("--sd-img2img-model", default="runwayml/stable-diffusion-v1-5")
    parser.add_argument("--sd-img2img-strength", type=float, default=0.68)
    parser.add_argument("--instruct-pix2pix-model", default="timbrooks/instruct-pix2pix")
    parser.add_argument("--instruct-pix2pix-image-guidance", type=float, default=1.5)
    parser.add_argument("--flux-base-model", default="black-forest-labs/FLUX.1-dev")
    parser.add_argument("--flux-controlnet-model", default="InstantX/FLUX.1-dev-Controlnet-Canny")
    parser.add_argument("--flux-control-scale", type=float, default=0.7)
    parser.add_argument("--flux-guidance", type=float, default=3.5)
    parser.add_argument("--flux-steps", type=int, default=None)
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Skip cells that already contain an ok metadata record and generated image.",
    )
    args = parser.parse_args()

    paths = collect_sketches(args.sketch, args.folder)
    if not paths:
        raise FileNotFoundError("No sketches found.")

    output_root = Path(args.output)
    prompt_map = load_prompt_map(args.prompt_map)

    # Keep one model family resident at a time to fit Apple unified memory.
    for method in args.methods:
        runner = MethodRunner(args)
        for path in paths:
            sketch_name = path.stem
            sketch = load_sketch(path, args.size)
            for condition_mode in args.conditions:
                prompt = choose_prompt(sketch_name, condition_mode, prompt_map)
                out_dir = output_root / sketch_name / condition_mode / method
                if args.resume and (out_dir / "generated.png").exists() and (out_dir / "metadata.json").exists():
                    try:
                        existing = json.loads((out_dir / "metadata.json").read_text(encoding="utf-8"))
                    except Exception:
                        existing = {}
                    if existing.get("status") == "ok":
                        print(f"\n[{sketch_name} / {condition_mode} / {method}] skipped existing")
                        continue
                metadata = {
                    "sketch_name": sketch_name,
                    "source_sketch": str(path),
                    "condition_mode": condition_mode,
                    "method": method,
                    "prompt": prompt,
                    "steps": args.steps,
                    "seed": args.seed,
                    "size": args.size,
                    "status": "ok",
                    "error": "",
                }
                print(f"\n[{sketch_name} / {condition_mode} / {method}]")
                try:
                    t0 = time.time()
                    image, condition, metadata = runner.run(method, sketch, prompt, out_dir, metadata)
                    metadata["elapsed_sec"] = time.time() - t0
                    write_run(out_dir, sketch, condition, image, metadata)
                    if metadata.get("status") == "ok":
                        print(f"  saved: {out_dir / 'generated.png'}")
                    else:
                        print(f"  unavailable: {metadata.get('error')}")
                except Exception as exc:
                    metadata["status"] = "failed"
                    metadata["error"] = f"{type(exc).__name__}: {exc}"
                    write_run(out_dir, sketch, sketch, None, metadata)
                    print(f"  failed: {metadata['error']}")
        del runner
        gc.collect()
        if torch.backends.mps.is_available():
            torch.mps.empty_cache()

    print("\nComparison generation complete.")
    print(f"Outputs: {output_root.resolve()}")

    manifest = {
        "protocol_name": PROPOSED_PROTOCOL_NAME,
        "protocol_version": PROPOSED_PROTOCOL_VERSION,
        "protocol_definition": PROPOSED_PROTOCOL_DEFINITION,
        "methods": args.methods,
        "conditions": args.conditions,
        "steps": args.steps,
        "guidance": args.guidance,
        "seed": args.seed,
        "size": args.size,
        "prompt_map": args.prompt_map,
        "nmap_version": args.nmap_version,
        "nmap_region_reliability": not args.nmap_disable_region_reliability,
        "nmap_level": args.nmap_level,
        "nmap_condition": args.nmap_condition,
        "nmap_shape_condition": args.nmap_shape_condition,
        "nmap_shape_rerank_candidates": args.nmap_shape_rerank_candidates,
        "nmap_shape_rerank_seed_stride": args.nmap_shape_rerank_seed_stride,
        "nmap_identity_condition": args.nmap_identity_condition,
        "nmap_identity_rerank_candidates": args.nmap_identity_rerank_candidates,
        "nmap_identity_rerank_seed_stride": args.nmap_identity_rerank_seed_stride,
        "nmap_identity_allow_filename_fallback": args.nmap_identity_allow_filename_fallback,
        "nmap_gate_defaults": {
            "g_min": args.nmap_gate_min,
            "g_late": args.nmap_gate_late,
            "temporal_power": args.nmap_gate_power,
        },
        "nmap_sketch_only_strict": not args.nmap_disable_sketch_only_strict,
        "nmap_sketch_only_calibration": args.nmap_sketch_only_calibration,
        "nmap_sketch_text_refinement": not args.nmap_disable_sketch_text_refinement,
        "nmap_sketch_only_semantic_anchor": args.nmap_sketch_only_semantic_anchor,
        "nmap_semantic_min_confidence": args.nmap_semantic_min_confidence,
        "nmap_semantic_candidates": args.nmap_semantic_candidates,
        "controlnet_model": args.controlnet_model,
        "t2i_base_model": args.t2i_base_model,
        "t2i_adapter_model": args.t2i_adapter_model,
        "t2i_scale": args.t2i_scale,
        "sd_img2img_model": args.sd_img2img_model,
        "sd_img2img_strength": args.sd_img2img_strength,
        "instruct_pix2pix_model": args.instruct_pix2pix_model,
        "instruct_pix2pix_image_guidance": args.instruct_pix2pix_image_guidance,
        "flux_base_model": args.flux_base_model,
        "flux_controlnet_model": args.flux_controlnet_model,
        "flux_control_scale": args.flux_control_scale,
        "flux_guidance": args.flux_guidance,
        "flux_steps": args.flux_steps,
    }
    (output_root / "comparison_manifest.json").write_text(
        json.dumps(manifest, indent=2),
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
