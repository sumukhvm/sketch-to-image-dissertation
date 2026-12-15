"""
Proposed Method: Abstraction-Aware Adaptive Conditioning
============================================================
A lightweight inference-time method that adapts ControlNet conditioning strength
based on estimated sketch quality — WITHOUT training a full diffusion model.

Formula: strength = min_strength + quality * (max_strength - min_strength)
Default: min=0.3, max=1.0
"""
from PIL import Image
import numpy as np
from pathlib import Path
import json

try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
except ModuleNotFoundError:
    torch = None
    F = None

    class _MissingTorchModule:
        pass

    class _MissingTorchNN:
        Module = _MissingTorchModule

    nn = _MissingTorchNN()


def _torch_required():
    if torch is None:
        raise ImportError("PyTorch is required for this learned/model-backed path.")


def _no_grad():
    if torch is None:
        def decorator(func):
            return func
        return decorator
    return torch.no_grad()


class SketchQualityEstimator(nn.Module):
    """Lightweight CNN that estimates sketch abstraction level."""

    def __init__(self, input_channels=3, base_channels=16):
        _torch_required()
        super().__init__()

        self.conv_blocks = nn.Sequential(
            nn.Conv2d(input_channels, base_channels, 3, 2, 1),
            nn.BatchNorm2d(base_channels),
            nn.ReLU(inplace=True),
            nn.Dropout2d(0.1),
            nn.Conv2d(base_channels, base_channels * 2, 3, 2, 1),
            nn.BatchNorm2d(base_channels * 2),
            nn.ReLU(inplace=True),
            nn.Dropout2d(0.1),
            nn.Conv2d(base_channels * 2, base_channels * 4, 3, 2, 1),
            nn.BatchNorm2d(base_channels * 4),
            nn.ReLU(inplace=True),
            nn.Conv2d(base_channels * 4, base_channels * 4, 3, 2, 1),
            nn.BatchNorm2d(base_channels * 4),
            nn.ReLU(inplace=True),
        )

        self.global_pool = nn.AdaptiveAvgPool2d(1)

        self.quality_head = nn.Sequential(
            nn.Flatten(),
            nn.Linear(base_channels * 4, 64),
            nn.ReLU(inplace=True),
            nn.Dropout(0.2),
            nn.Linear(64, 32),
            nn.ReLU(inplace=True),
            nn.Linear(32, 1),
            nn.Sigmoid(),
        )

        self._count_parameters()

    def _count_parameters(self):
        total = sum(p.numel() for p in self.parameters())
        trainable = sum(p.numel() for p in self.parameters() if p.requires_grad)
        print(f"[QualityEstimator] Parameters: {total:,} total, {trainable:,} trainable")

    def forward(self, sketch_images):
        features = self.conv_blocks(sketch_images)
        pooled = self.global_pool(features)
        quality = self.quality_head(pooled)
        return quality


class RuleBasedQualityEstimator:
    """
    Rule-based quality estimation (no training needed).
    Uses computer vision heuristics to estimate sketch quality.
    Output: quality score in [0, 1]
    """

    def __init__(self):
        try:
            import cv2
        except ModuleNotFoundError:
            import cv2_compat as cv2
        self.cv2 = cv2

    def estimate(self, sketch_image):
        """
        Estimate sketch quality from PIL Image.
        Returns: (quality, metrics) where quality in [0, 1]
        """
        if isinstance(sketch_image, Image.Image):
            sketch_array = np.array(sketch_image.convert('L'))
        else:
            sketch_array = sketch_image

        h, w = sketch_array.shape

        # 1. Stroke density
        stroke_mask = sketch_array < 200
        density = np.sum(stroke_mask) / (h * w)

        if density < 0.01:
            density_score = 0.1
        elif density > 0.3:
            density_score = 0.3
        else:
            density_score = 1.0 - abs(density - 0.1) / 0.1
            density_score = max(0.0, min(1.0, density_score))

        # 2. Edge continuity
        num_labels, labels, stats, centroids = self.cv2.connectedComponentsWithStats(
            stroke_mask.astype(np.uint8), 8
        )
        num_components = num_labels - 1

        if num_components < 1:
            continuity_score = 0.0
        elif num_components > 50:
            continuity_score = 0.3
        else:
            continuity_score = 1.0 - num_components / 50.0

        # 3. Stroke sharpness
        laplacian = self.cv2.Laplacian(sketch_array, self.cv2.CV_64F)
        lap_var = laplacian.var()

        if lap_var < 100:
            sharpness_score = 0.2
        elif lap_var > 2000:
            sharpness_score = 1.0
        else:
            sharpness_score = (lap_var - 100) / 1900

        # 4. Geometric regularity
        ys, xs = np.where(stroke_mask)
        if len(xs) > 0:
            bbox_w = xs.max() - xs.min()
            bbox_h = ys.max() - ys.min()
            aspect = min(bbox_w, bbox_h) / max(bbox_w, bbox_h) if max(bbox_w, bbox_h) > 0 else 0
            regularity_score = aspect
        else:
            regularity_score = 0.0

        # Combine
        weights = {'density': 0.35, 'continuity': 0.25, 'sharpness': 0.25, 'regularity': 0.15}
        quality = (
            weights['density'] * density_score +
            weights['continuity'] * continuity_score +
            weights['sharpness'] * sharpness_score +
            weights['regularity'] * regularity_score
        )
        quality = max(0.0, min(1.0, quality))

        metrics = {
            'overall_quality': quality,
            'density': density,
            'density_score': density_score,
            'num_components': num_components,
            'continuity_score': continuity_score,
            'laplacian_var': lap_var,
            'sharpness_score': sharpness_score,
            'regularity_score': regularity_score,
        }

        return quality, metrics


class AdaptiveConditioningPipeline:
    """
    Proposed method: adapts ControlNet conditioning strength
    based on estimated sketch quality.
    """

    def __init__(
        self,
        baseline_model_key="sd15_hed",
        min_strength=0.3,
        max_strength=1.0,
        use_rule_based=True,
        device=None,
        dtype=None,
    ):
        _torch_required()
        from utils_device import get_device, get_dtype

        self.device = device if device is not None else get_device()
        self.dtype = dtype if dtype is not None else get_dtype(self.device)
        self.min_strength = min_strength
        self.max_strength = max_strength

        print(f"\n[Proposed] Initializing adaptive conditioning pipeline")
        print(f"[Proposed] Strength range: [{min_strength}, {max_strength}]")

        from baseline_inference import BaselineZeroShotPipeline
        self.baseline = BaselineZeroShotPipeline(
            model_key=baseline_model_key,
            device=self.device,
            dtype=self.dtype,
        )

        if use_rule_based:
            print("[Proposed] Using rule-based quality estimator")
            self.quality_estimator = RuleBasedQualityEstimator()
            self.estimator_type = "rule_based"
        else:
            print("[Proposed] Using learned CNN quality estimator")
            self.quality_estimator = SketchQualityEstimator().to(self.device)
            self.estimator_type = "learned_cnn"

        self.use_rule_based = use_rule_based

    def compute_adaptive_strength(self, sketch_image, verbose=False):
        if self.use_rule_based:
            quality, metrics = self.quality_estimator.estimate(sketch_image)
        else:
            from torchvision import transforms
            transform = transforms.Compose([transforms.Resize(512), transforms.ToTensor()])
            sketch_tensor = transform(sketch_image).unsqueeze(0).to(self.device)
            with torch.no_grad():
                quality_tensor = self.quality_estimator(sketch_tensor)
            quality = quality_tensor.item()
            metrics = {'cnn_quality': quality}

        strength = self.min_strength + quality * (self.max_strength - self.min_strength)

        if verbose:
            print(f"  Sketch quality: {quality:.3f}")
            print(f"  Adaptive strength: {strength:.3f}")

        return strength, quality, metrics

    @_no_grad()
    def generate(
        self,
        sketch_image,
        prompt="a photorealistic image",
        negative_prompt="low quality, blurry, distorted",
        num_inference_steps=20,
        guidance_scale=7.5,
        seed=42,
        height=512,
        width=512,
        verbose=False,
        return_info=False,
    ):
        strength, quality, metrics = self.compute_adaptive_strength(sketch_image, verbose=verbose)

        image = self.baseline.generate(
            sketch_image=sketch_image,
            prompt=prompt,
            negative_prompt=negative_prompt,
            num_inference_steps=num_inference_steps,
            guidance_scale=guidance_scale,
            controlnet_conditioning_scale=strength,
            seed=seed,
            height=height,
            width=width,
        )

        if return_info:
            return {
                'image': image,
                'quality': quality,
                'adaptive_strength': strength,
                'metrics': metrics,
                'estimator_type': self.estimator_type,
            }

        return image


if __name__ == '__main__':
    print("=" * 70)
    print("PROPOSED: Abstraction-Aware Adaptive Conditioning")
    print("=" * 70)

    print("\n[1] Testing rule-based quality estimator...")
    estimator = RuleBasedQualityEstimator()

    from PIL import ImageDraw
    sketch = Image.new('L', (512, 512), 255)
    draw = ImageDraw.Draw(sketch)
    draw.rectangle([100, 100, 400, 400], outline=0, width=3)
    draw.polygon([(100, 100), (250, 30), (400, 100)], outline=0, width=3)

    quality, metrics = estimator.estimate(sketch)
    print(f"  Overall quality: {quality:.3f}")
    for k, v in metrics.items():
        if isinstance(v, float):
            print(f"  {k}: {v:.3f}")
        else:
            print(f"  {k}: {v}")

    min_s, max_s = 0.3, 1.0
    adaptive = min_s + quality * (max_s - min_s)
    print(f"\n  Adaptive conditioning strength: {adaptive:.3f}")

    print("\n[2] Testing CNN estimator architecture...")
    device = get_device()
    cnn_estimator = SketchQualityEstimator().to(device)
    test_input = torch.randn(2, 3, 512, 512).to(device)
    with torch.no_grad():
        output = cnn_estimator(test_input)
    print(f"  Input: {test_input.shape} -> Output: {output.shape}")

    print("\nProposed method implementation complete!")
