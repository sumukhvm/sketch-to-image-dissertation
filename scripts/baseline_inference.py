"""
Baseline Inference Pipeline for Sketch-Conditioned Image Generation
=============================================================
Uses pre-trained Stable Diffusion v1.5 + ControlNet for zero-shot sketch-to-image.
No training required — this is the baseline that the proposed method improves upon.
"""
import torch
import numpy as np
from PIL import Image
from diffusers import (
    StableDiffusionControlNetPipeline,
    ControlNetModel,
    UniPCMultistepScheduler,
    StableDiffusionPipeline,
)
try:
    import cv2
except ModuleNotFoundError:
    import cv2_compat as cv2
import os
import types
import warnings

from utils_device import get_device, get_dtype, optimize_pipeline_memory


class BaselineZeroShotPipeline:
    """
    Zero-shot baseline: SD v1.5 + ControlNet (Canny/HED/Scribble).
    No fine-tuning, no training — evaluates performance on abstract sketches directly.
    """

    MODELS = {
        "sd15_canny": {
            "base": "stable-diffusion-v1-5/stable-diffusion-v1-5",
            "controlnet": "lllyasviel/sd-controlnet-canny",
            "description": "SD v1.5 + Canny edge ControlNet"
        },
        "sd15_hed": {
            "base": "stable-diffusion-v1-5/stable-diffusion-v1-5",
            "controlnet": "lllyasviel/sd-controlnet-hed",
            "description": "SD v1.5 + HED soft-edge ControlNet"
        },
        "sd15_scribble": {
            "base": "stable-diffusion-v1-5/stable-diffusion-v1-5",
            "controlnet": "lllyasviel/sd-controlnet-scribble",
            "description": "SD v1.5 + Scribble ControlNet"
        },
    }

    def __init__(self, model_key="sd15_hed", device=None, dtype=None, offline_mode=False):
        self.device = device if device is not None else get_device()
        self.dtype = dtype if dtype is not None else get_dtype(self.device)
        self.model_config = self.MODELS.get(model_key, self.MODELS["sd15_hed"])
        self.model_key = model_key

        print(f"[Baseline] Loading: {self.model_config['description']}")
        print(f"[Baseline] Device: {self.device}, dtype: {self.dtype}")

        if offline_mode:
            self.pipeline = None
            self.model_loaded = False
            return

        try:
            controlnet = ControlNetModel.from_pretrained(
                self.model_config["controlnet"],
                torch_dtype=self.dtype,
            )

            self.pipeline = StableDiffusionControlNetPipeline.from_pretrained(
                self.model_config["base"],
                controlnet=controlnet,
                torch_dtype=self.dtype,
                safety_checker=None,
            )

            self.pipeline.scheduler = UniPCMultistepScheduler.from_config(
                self.pipeline.scheduler.config
            )

            self.pipeline = self.pipeline.to(self.device)
            self.pipeline = optimize_pipeline_memory(self.pipeline, self.device)

            print(f"[Baseline] Pipeline loaded successfully!")
            self.model_loaded = True

        except Exception as e:
            print(f"[Baseline] ERROR loading model: {e}")
            self.pipeline = None
            self.model_loaded = False

    @torch.no_grad()
    def generate(
        self,
        sketch_image,
        prompt="a photorealistic image",
        negative_prompt="low quality, blurry, distorted, bad anatomy",
        num_inference_steps=20,
        guidance_scale=7.5,
        controlnet_conditioning_scale=1.0,
        seed=42,
        height=512,
        width=512,
        control_guidance_start=0.0,
        control_guidance_end=1.0,
        reliability_image=None,
        gate_min=0.20,
        gate_late=0.65,
        gate_power=1.0,
    ):
        """Generate image from sketch using zero-shot ControlNet."""
        if not self.model_loaded:
            print("[Baseline] WARNING: Model not loaded, returning placeholder")
            return Image.new('RGB', (width, height), (128, 128, 128))

        if isinstance(sketch_image, str):
            sketch_image = Image.open(sketch_image).convert('RGB')

        sketch_image = self.prepare_condition(sketch_image).resize((width, height))

        # MPS uses CPU generator for reproducibility
        generator_device = "cpu" if str(self.device) == "mps" else self.device
        generator = torch.Generator(device=generator_device).manual_seed(seed)

        restore_forward = None
        if reliability_image is not None:
            restore_forward = self._install_spatiotemporal_gate(
                reliability_image,
                gate_min=gate_min,
                gate_late=gate_late,
                gate_power=gate_power,
            )
        try:
            output = self.pipeline(
                prompt=prompt,
                negative_prompt=negative_prompt,
                image=sketch_image,
                num_inference_steps=num_inference_steps,
                guidance_scale=guidance_scale,
                controlnet_conditioning_scale=controlnet_conditioning_scale,
                control_guidance_start=control_guidance_start,
                control_guidance_end=control_guidance_end,
                generator=generator,
                height=height,
                width=width,
            )
        finally:
            if restore_forward is not None:
                self.pipeline.controlnet.forward = restore_forward

        return output.images[0]

    def _install_spatiotemporal_gate(self, reliability_image, gate_min, gate_late, gate_power):
        """Gate ControlNet residuals with spatial reliability and denoising time."""
        import torch.nn.functional as functional

        model = self.pipeline.controlnet
        original_forward = model.forward
        reliability = np.asarray(reliability_image.convert("L"), dtype=np.float32) / 255.0
        reliability = torch.from_numpy(reliability)[None, None].to(self.device, dtype=self.dtype)
        g_min = float(np.clip(gate_min, 0.0, 1.0))
        g_late = float(np.clip(gate_late, 0.0, 1.0))
        power = max(float(gate_power), 1e-3)
        train_steps = float(getattr(self.pipeline.scheduler.config, "num_train_timesteps", 1000) - 1)

        def gated_forward(this, *args, **kwargs):
            result = original_forward(*args, **kwargs)
            timestep = kwargs.get("timestep", args[1] if len(args) > 1 else train_steps)
            if isinstance(timestep, torch.Tensor):
                timestep_value = float(timestep.detach().flatten()[0].cpu())
            else:
                timestep_value = float(timestep)
            progress = float(np.clip(1.0 - timestep_value / max(train_steps, 1.0), 0.0, 1.0))
            temporal = 1.0 - (1.0 - g_late) * (progress ** power)

            if isinstance(result, tuple):
                down_samples, mid_sample = result
                gated_down = []
                for sample in down_samples:
                    spatial = functional.interpolate(
                        reliability, size=sample.shape[-2:], mode="bilinear", align_corners=False
                    )
                    gate = temporal * (g_min + (1.0 - g_min) * spatial)
                    gated_down.append(sample * gate)
                spatial = functional.interpolate(
                    reliability, size=mid_sample.shape[-2:], mode="bilinear", align_corners=False
                )
                mid_gate = temporal * (g_min + (1.0 - g_min) * spatial)
                return gated_down, mid_sample * mid_gate

            down_samples = []
            for sample in result.down_block_res_samples:
                spatial = functional.interpolate(
                    reliability, size=sample.shape[-2:], mode="bilinear", align_corners=False
                )
                down_samples.append(sample * temporal * (g_min + (1.0 - g_min) * spatial))
            spatial = functional.interpolate(
                reliability,
                size=result.mid_block_res_sample.shape[-2:],
                mode="bilinear",
                align_corners=False,
            )
            result.down_block_res_samples = tuple(down_samples)
            result.mid_block_res_sample = (
                result.mid_block_res_sample * temporal * (g_min + (1.0 - g_min) * spatial)
            )
            return result

        model.forward = types.MethodType(gated_forward, model)
        return original_forward

    @staticmethod
    def prepare_condition(sketch_image):
        """Convert arbitrary sketch colors/polarity to checkpoint-native control.

        SD1.5 Canny, HED, and Scribble ControlNets are trained on bright lines
        over a black canvas.  Border-relative color distance handles black-on-
        white, white-on-black, red-on-black, transparency-flattened sketches,
        and NMAP's soft confidence field with one deterministic transform.
        """
        if isinstance(sketch_image, (str, os.PathLike)):
            sketch_image = Image.open(sketch_image).convert("RGB")
        image = sketch_image.convert("RGB")
        arr = np.asarray(image, dtype=np.float32) / 255.0
        border = np.concatenate([arr[0], arr[-1], arr[:, 0], arr[:, -1]], axis=0)
        background = np.median(border, axis=0)
        distance = np.linalg.norm(arr - background[None, None, :], axis=2)
        positive = distance[distance > 1e-5]
        if positive.size == 0:
            control = np.zeros(distance.shape, dtype=np.uint8)
        else:
            scale = max(float(np.quantile(positive, 0.98)), 1e-5)
            strength = np.clip(distance / scale, 0.0, 1.0) ** 0.82
            control = np.clip(strength * 255.0, 0, 255).astype(np.uint8)
        return Image.fromarray(np.repeat(control[..., None], 3, axis=2))

    def generate_at_multiple_strengths(
        self,
        sketch_image,
        prompt,
        strengths=[0.2, 0.5, 1.0],
        num_inference_steps=20,
        seed=42,
        height=512,
        width=512,
    ):
        """Generate with varying conditioning strengths — useful for ablation."""
        results = {}
        for strength in strengths:
            img = self.generate(
                sketch_image=sketch_image,
                prompt=prompt,
                controlnet_conditioning_scale=strength,
                num_inference_steps=num_inference_steps,
                seed=seed,
                height=height,
                width=width,
            )
            results[strength] = img
        return results


class TextOnlyBaseline:
    """Text-only baseline (no sketch conditioning) for comparison."""

    def __init__(self, model_key="runwayml/stable-diffusion-v1-5", device=None, dtype=None):
        self.device = device if device is not None else get_device()
        self.dtype = dtype if dtype is not None else get_dtype(self.device)

        print(f"[Text-Only Baseline] Loading: {model_key}")

        try:
            self.pipeline = StableDiffusionPipeline.from_pretrained(
                model_key, torch_dtype=self.dtype, safety_checker=None,
            )
            self.pipeline = self.pipeline.to(self.device)
            self.pipeline = optimize_pipeline_memory(self.pipeline, self.device)
            self.model_loaded = True
        except Exception as e:
            print(f"[Text-Only Baseline] ERROR: {e}")
            self.pipeline = None
            self.model_loaded = False

    @torch.no_grad()
    def generate(self, prompt, num_inference_steps=20, seed=42, height=512, width=512):
        if not self.model_loaded:
            return Image.new('RGB', (width, height), (128, 128, 128))

        generator_device = "cpu" if str(self.device) == "mps" else self.device
        generator = torch.Generator(device=generator_device).manual_seed(seed)

        output = self.pipeline(
            prompt=prompt, num_inference_steps=num_inference_steps,
            generator=generator, height=height, width=width,
        )
        return output.images[0]


def main():
    """Demo baseline pipeline."""
    print("=" * 70)
    print("BASELINE: Zero-Shot ControlNet for Sketch-to-Image")
    print("=" * 70)

    baseline = BaselineZeroShotPipeline(model_key="sd15_hed")

    if not baseline.model_loaded:
        print("\nModel loading failed. This is expected if diffusers/models")
        print("aren't downloaded yet. On your MacBook with MPS and internet,")
        print("this will download ~5GB of models and work correctly.")
        return

    test_sketch = Image.new('RGB', (512, 512), color='white')

    print("\nGenerating with blank sketch (will be text-driven)...")
    image = baseline.generate(
        sketch_image=test_sketch,
        prompt="a beautiful sunset landscape",
        num_inference_steps=20,
        seed=42,
    )

    output_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'results')
    os.makedirs(output_dir, exist_ok=True)
    output_path = os.path.join(output_dir, "baseline_test_output.png")
    image.save(output_path)
    print(f"\nSaved to: {output_path}")


if __name__ == '__main__':
    main()
