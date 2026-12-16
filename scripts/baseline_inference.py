"""Pretrained Stable Diffusion 1.5 with sketch conditioning."""
import os
import torch
import numpy as np
from PIL import Image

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

    def __init__(self, model_key="sd15_scribble", device=None, dtype=None, offline_mode=False):
        self.device = device if device is not None else get_device()
        self.dtype = dtype if dtype is not None else get_dtype(self.device)
        self.model_config = self.MODELS[model_key]
        self.model_key = model_key

        print(f"[Baseline] Loading: {self.model_config['description']}")
        print(f"[Baseline] Device: {self.device}, dtype: {self.dtype}")

        if offline_mode:
            self.pipeline = None
            self.model_loaded = False
            return

        try:
            from diffusers import ControlNetModel, StableDiffusionControlNetPipeline, UniPCMultistepScheduler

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

        return output.images[0]

    @staticmethod
    def prepare_condition(sketch_image):
        """Convert arbitrary sketch colors/polarity to checkpoint-native control.

        SD1.5 Canny, HED, and Scribble ControlNets are trained on bright lines
        over a black canvas.  Border-relative color distance handles black-on-
        white, white-on-black, red-on-black, transparency-flattened sketches,
        and soft confidence fields with one deterministic transform.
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
