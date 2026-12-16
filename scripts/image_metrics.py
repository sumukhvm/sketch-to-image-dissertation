"""Edge alignment and visual quality measurements."""
import cv2
import numpy as np
from PIL import Image
from scipy import ndimage

from sketch_geometry import stroke_mask


def load_rgb(path, size=None):
    image = Image.open(path).convert("RGB")
    if size is not None:
        image = image.resize((size, size), Image.LANCZOS)
    return image


def to_gray(image):
    return np.array(image.convert("L"))


def sketch_stroke_mask(sketch_image, polarity="auto"):
    return stroke_mask(sketch_image, polarity=polarity)


def image_edges(image):
    gray = to_gray(image)
    gray = cv2.GaussianBlur(gray, (3, 3), 0)
    median = float(np.median(gray))
    low = int(max(20, 0.66 * median))
    high = int(min(255, 1.33 * median + 20))
    edges = cv2.Canny(gray, low, high) > 0
    return edges


def edge_alignment_metrics(sketch_image, generated_image, reliability_image=None, tolerance=5,
                           polarity="auto"):
    sketch_mask = sketch_stroke_mask(sketch_image, polarity=polarity)
    gen_edges = image_edges(generated_image)

    if sketch_mask.sum() == 0 or gen_edges.sum() == 0:
        return {
            "edge_precision": 0.0,
            "edge_recall": 0.0,
            "edge_f1": 0.0,
            "weighted_edge_f1": 0.0,
            "chamfer_px": float("inf"),
            "sketch_stroke_pixels": int(sketch_mask.sum()),
            "generated_edge_pixels": int(gen_edges.sum()),
        }

    sketch_dilated = ndimage.binary_dilation(sketch_mask, iterations=tolerance)
    gen_dilated = ndimage.binary_dilation(gen_edges, iterations=tolerance)

    precision = float((gen_edges & sketch_dilated).sum() / max(gen_edges.sum(), 1))
    recall = float((sketch_mask & gen_dilated).sum() / max(sketch_mask.sum(), 1))
    f1 = _f1(precision, recall)

    weighted_f1 = f1
    if reliability_image is not None:
        reliability = np.array(reliability_image.convert("L")).astype(np.float32) / 255.0
        if reliability.shape != sketch_mask.shape:
            reliability = np.array(
                reliability_image.convert("L").resize(sketch_mask.shape[::-1], Image.BILINEAR)
            ).astype(np.float32) / 255.0
        weights = reliability * sketch_mask.astype(np.float32)
        weighted_recall = float(((gen_dilated & sketch_mask) * weights).sum() / max(weights.sum(), 1e-8))
        weighted_f1 = _f1(precision, weighted_recall)

    dist_to_gen = ndimage.distance_transform_edt(~gen_edges)
    dist_to_sketch = ndimage.distance_transform_edt(~sketch_mask)
    chamfer = 0.5 * (
        float(dist_to_gen[sketch_mask].mean()) + float(dist_to_sketch[gen_edges].mean())
    )

    return {
        "edge_precision": precision,
        "edge_recall": recall,
        "edge_f1": f1,
        "weighted_edge_f1": weighted_f1,
        "chamfer_px": chamfer,
        "sketch_stroke_pixels": int(sketch_mask.sum()),
        "generated_edge_pixels": int(gen_edges.sum()),
    }


def image_quality_metrics(image):
    arr = np.array(image.convert("RGB")).astype(np.float32)
    gray = cv2.cvtColor(arr.astype(np.uint8), cv2.COLOR_RGB2GRAY)

    sharpness = float(cv2.Laplacian(gray, cv2.CV_64F).var())
    contrast = float(gray.std())

    hist, _ = np.histogram(gray, bins=256, range=(0, 255), density=True)
    hist = hist[hist > 0]
    entropy = float(-np.sum(hist * np.log2(hist)))

    rg = arr[..., 0] - arr[..., 1]
    yb = 0.5 * (arr[..., 0] + arr[..., 1]) - arr[..., 2]
    colorfulness = float(
        np.sqrt(rg.std() ** 2 + yb.std() ** 2)
        + 0.3 * np.sqrt(rg.mean() ** 2 + yb.mean() ** 2)
    )

    return {
        "sharpness_laplacian": sharpness,
        "contrast_std": contrast,
        "entropy": entropy,
        "colorfulness": colorfulness,
    }


def _f1(precision, recall):
    return float(2.0 * precision * recall / max(precision + recall, 1e-8))
