"""Sketch-derived semantic anchors for sketch-only generation.

The anchor keeps the external condition sketch-only: no user text prompt is
provided. Instead, a frozen CLIP image encoder estimates an object label from
the sketch and the runner uses that label as an internal pseudo-prompt.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import torch
from PIL import Image, ImageOps

from nuanced_abstraction_protocol import _normalize_sketch_polarity


DEFAULT_SEMANTIC_GROUPS = {
    "cat": ["cat", "cat face", "kitten"],
    "dog": ["dog", "dog face", "puppy"],
    "drinking glass": ["drinking glass", "glass tumbler", "tumbler glass", "water glass", "glass cup", "cup"],
    "pencil": ["pencil", "wooden pencil", "colored pencil"],
    "pen": ["pen", "marker pen"],
    "mug": ["mug", "coffee mug"],
    "bottle": ["bottle", "water bottle"],
    "vase": ["vase"],
    "chair": ["chair"],
    "table": ["table"],
    "car": ["car", "automobile"],
    "bicycle": ["bicycle", "bike"],
    "airplane": ["airplane", "plane"],
    "boat": ["boat"],
    "bird": ["bird"],
    "fish": ["fish"],
    "horse": ["horse"],
    "flower": ["flower"],
    "tree": ["tree"],
    "house": ["house"],
    "face": ["face", "human face"],
    "clock": ["clock"],
    "shoe": ["shoe"],
    "umbrella": ["umbrella"],
    "guitar": ["guitar"],
    "phone": ["phone", "mobile phone"],
    "laptop": ["laptop", "computer"],
    "handbag": ["handbag", "hand bag", "purse", "bag"],
}

# Broad open-vocabulary shortlist for scene sketches and FS-COCO.  These are
# candidate concepts for frozen zero-shot CLIP inference, not labels read from a
# dataset manifest.  Keeping them here makes the sketch-only information path
# auditable and prevents filename/caption leakage.
DEFAULT_SEMANTIC_GROUPS.update({
    "person": ["person", "man", "woman", "child"],
    "cow": ["cow", "cattle"],
    "sheep": ["sheep", "lamb"],
    "elephant": ["elephant"],
    "giraffe": ["giraffe"],
    "zebra": ["zebra"],
    "bear": ["bear"],
    "teddy bear": ["teddy bear", "plush bear"],
    "bus": ["bus"],
    "train": ["train", "locomotive"],
    "truck": ["truck", "lorry"],
    "motorcycle": ["motorcycle", "motorbike"],
    "skateboard": ["skateboard"],
    "surfboard": ["surfboard"],
    "kite": ["kite"],
    "traffic light": ["traffic light"],
    "stop sign": ["stop sign", "road sign"],
    "bench": ["bench"],
    "backpack": ["backpack", "rucksack"],
    "suitcase": ["suitcase", "travel case"],
    "sports ball": ["sports ball", "ball"],
    "baseball bat": ["baseball bat", "bat"],
    "tennis racket": ["tennis racket", "racket"],
    "cup": ["cup", "drinking cup"],
    "fork": ["fork"],
    "knife": ["knife"],
    "spoon": ["spoon"],
    "bowl": ["bowl"],
    "banana": ["banana"],
    "apple": ["apple"],
    "sandwich": ["sandwich"],
    "pizza": ["pizza"],
    "cake": ["cake"],
    "bed": ["bed"],
    "toilet": ["toilet"],
    "television": ["television", "tv monitor"],
    "keyboard": ["computer keyboard", "keyboard"],
    "book": ["book"],
    "scissors": ["scissors"],
    "hair dryer": ["hair dryer"],
    "toothbrush": ["toothbrush"],
    "building": ["building", "tower"],
    "road": ["road", "street"],
    "mountain": ["mountain", "hill"],
    "cloud": ["cloud"],
    "sun": ["sun"],
})

DEFAULT_TEMPLATES = [
    "a sketch of a {}",
    "a line drawing of a {}",
    "an outline drawing of a {}",
    "a simple drawing of a {}",
    "a red sketch of a {}",
]

SEMANTIC_PROMPT_TEMPLATES = {
    "cat": (
        "a recognizable cat face with ears, eyes, nose, and whiskers, centered "
        "on a pure white background, preserve the supplied sketch outline, "
        "silhouette, internal contours, and part layout"
    ),
    "drinking glass": (
        "a transparent empty drinking glass tumbler with a visible rim, thin "
        "glass walls and subtle reflections, centered on a pure white background, "
        "preserve the supplied outline, silhouette, contours, and part layout"
    ),
    "pencil": (
        "a recognizable wooden pencil with a sharpened graphite tip, centered "
        "on a pure white background, preserve the supplied sketch outline, "
        "silhouette, internal contours, and part layout"
    ),
    "chair": (
        "a recognizable product photo of one chair with visible seat, legs, "
        "backrest, and structural contours, centered on a pure white background, "
        "preserve the supplied sketch silhouette, internal contours, and part layout"
    ),
    "shoe": (
        "a recognizable product photo of one shoe with sole, opening, heel, and "
        "upper details, centered on a pure white background, preserve the supplied "
        "sketch silhouette, internal contours, and part layout"
    ),
    "handbag": (
        "a recognizable product photo of one handbag or purse with handle, body, "
        "flap or pocket details, centered on a pure white background, preserve the "
        "supplied sketch silhouette, internal contours, and part layout"
    ),
}

SEMANTIC_NEGATIVE_SUFFIXES = {
    "cat": "abstract object, toy, mask, fruit, apple",
    "drinking glass": "opaque cup, mug, bucket, vase, colored liquid, lid, solid plastic object",
    "pencil": "pen, marker, bottle, tower, abstract object",
    "chair": "table, stool without back, lamp, abstract object, unrecognizable furniture",
    "shoe": "boot unless sketched, handbag, box, abstract object, unrecognizable footwear",
    "handbag": "shoe, chair, suitcase, wallet unless sketched, abstract object, unrecognizable accessory",
}


@dataclass
class SemanticAnchorResult:
    label: str
    confidence: float
    top_scores: list[dict]
    prompt: str
    source: str
    available: bool = True
    error: str = ""


class SketchSemanticAnchor:
    def __init__(
        self,
        candidate_groups: dict[str, list[str]] | None = None,
        extra_candidates: Iterable[str] | None = None,
        model_name: str = "ViT-B-32",
        pretrained: str = "laion2b_s34b_b79k",
        device: str = "cpu",
    ):
        self.candidate_groups = dict(candidate_groups or DEFAULT_SEMANTIC_GROUPS)
        for candidate in extra_candidates or []:
            label = _clean_label(candidate)
            if label and label not in self.candidate_groups:
                self.candidate_groups[label] = [label]
        self.model_name = model_name
        self.pretrained = pretrained
        self.device = device
        self.model = None
        self.preprocess = None
        self.tokenizer = None
        self.text_features = None
        self.alias_to_label = []

    def predict(self, sketch: Image.Image | str | Path, min_confidence: float = 0.16) -> SemanticAnchorResult:
        try:
            self._ensure_loaded()
            variants = self._sketch_variants(sketch)
            scores = self._score_variants(variants)
            ranked = sorted(scores.items(), key=lambda item: item[1], reverse=True)
            label, confidence = ranked[0]
            top_scores = [
                {"label": item_label, "score": float(score)}
                for item_label, score in ranked[:8]
            ]
            if confidence < min_confidence:
                return SemanticAnchorResult(
                    label="object",
                    confidence=float(confidence),
                    top_scores=top_scores,
                    prompt=self.prompt_for_label("object"),
                    source="clip_zero_shot_low_confidence",
                    available=True,
                    error=f"Top confidence {confidence:.3f} below threshold {min_confidence:.3f}",
                )
            return SemanticAnchorResult(
                label=label,
                confidence=float(confidence),
                top_scores=top_scores,
                prompt=self.prompt_for_label(label),
                source="clip_zero_shot_from_sketch",
            )
        except Exception as exc:  # keep generation runnable when CLIP is unavailable
            return SemanticAnchorResult(
                label="object",
                confidence=0.0,
                top_scores=[],
                prompt=self.prompt_for_label("object"),
                source="unavailable",
                available=False,
                error=f"{type(exc).__name__}: {exc}",
            )

    @staticmethod
    def prompt_for_label(label: str) -> str:
        if label in SEMANTIC_PROMPT_TEMPLATES:
            return SEMANTIC_PROMPT_TEMPLATES[label]
        return (
            f"a clean isolated rendering of one centered {label} on a pure white "
            "background, preserve the supplied outline, silhouette, internal "
            "contours, and part layout, recognizable object identity"
        )

    @staticmethod
    def negative_suffix_for_label(label: str) -> str:
        return SEMANTIC_NEGATIVE_SUFFIXES.get(label, "abstract object, unrecognizable object")

    def _ensure_loaded(self):
        if self.model is not None:
            return
        import open_clip

        self.model, _, self.preprocess = open_clip.create_model_and_transforms(
            self.model_name,
            pretrained=self.pretrained,
            device=self.device,
        )
        self.model.eval()
        self.tokenizer = open_clip.get_tokenizer(self.model_name)

        prompts = []
        self.alias_to_label = []
        for label, aliases in self.candidate_groups.items():
            for alias in aliases:
                for template in DEFAULT_TEMPLATES:
                    prompts.append(template.format(alias))
                    self.alias_to_label.append(label)

        with torch.no_grad():
            tokens = self.tokenizer(prompts).to(self.device)
            text_features = self.model.encode_text(tokens)
            self.text_features = text_features / text_features.norm(dim=-1, keepdim=True)

    def _sketch_variants(self, sketch):
        if isinstance(sketch, (str, Path)):
            raw = Image.open(sketch).convert("RGB")
        else:
            raw = sketch.convert("RGB")
        normalized = _normalize_sketch_polarity(raw).convert("RGB")
        return [
            raw,
            normalized,
            ImageOps.invert(normalized),
        ]

    def _score_variants(self, variants):
        totals = {label: 0.0 for label in self.candidate_groups}
        with torch.no_grad():
            for variant in variants:
                image = self.preprocess(variant).unsqueeze(0).to(self.device)
                image_features = self.model.encode_image(image)
                image_features = image_features / image_features.norm(dim=-1, keepdim=True)
                probs = (100.0 * image_features @ self.text_features.T).softmax(dim=-1)[0]
                variant_scores = {label: 0.0 for label in self.candidate_groups}
                for score, label in zip(probs.tolist(), self.alias_to_label):
                    variant_scores[label] += float(score)
                for label, score in variant_scores.items():
                    totals[label] = max(totals[label], score)
        score_sum = sum(totals.values())
        if score_sum > 1e-8:
            totals = {label: score / score_sum for label, score in totals.items()}
        return totals


def parse_candidate_labels(value: str | None) -> list[str]:
    if not value:
        return []
    path = Path(value)
    if path.exists():
        labels = []
        for line in path.read_text(encoding="utf-8").splitlines():
            label = _clean_label(line)
            if label:
                labels.append(label)
        return labels
    return [_clean_label(part) for part in value.split(",") if _clean_label(part)]


def _clean_label(value: str) -> str:
    return " ".join(str(value).strip().lower().replace("_", " ").split())
