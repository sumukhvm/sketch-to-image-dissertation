"""Shared geometry contract: identify ink independently of raster polarity."""

import cv2
import numpy as np
from skimage.metrics import structural_similarity

METRIC_VERSION = "ink-polarity-v2"


def infer_polarity(image):
    gray = np.asarray(image.convert("L"))
    border = np.concatenate((gray[0], gray[-1], gray[:, 0], gray[:, -1]))
    return "dark_on_light" if np.median(border) >= 127.5 else "light_on_dark"


def stroke_mask(image, polarity="auto", threshold=200):
    if polarity == "auto":
        polarity = infer_polarity(image)
    if polarity not in ("dark_on_light", "light_on_dark"):
        raise ValueError(f"Unknown sketch polarity: {polarity}")
    gray = np.asarray(image.convert("L"))
    # A uniform condition contains no identifiable strokes in either encoding.
    if gray.min() == gray.max():
        return np.zeros(gray.shape, dtype=bool)
    normalised = gray if polarity == "dark_on_light" else 255 - gray
    return normalised < threshold


def edge_ssim(sketch_image, generated_image, polarity="auto"):
    sketch_edges = stroke_mask(sketch_image, polarity).astype(np.float32)
    gray = np.asarray(generated_image.convert("L"))
    generated_edges = (cv2.Canny(gray, 50, 150) > 0).astype(np.float32)
    return float(structural_similarity(sketch_edges, generated_edges, data_range=1.0))
