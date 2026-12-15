"""
Small OpenCV compatibility layer for lightweight local verification.

The project normally uses opencv-python-headless from requirements.txt. Some
local Python environments do not have it installed, so this module implements
the limited cv2 surface used by the dissertation scripts with NumPy, SciPy,
and PIL-friendly arrays. Real OpenCV is still preferred whenever available.
"""

import numpy as np
from scipy import ndimage


COLOR_RGB2GRAY = 1
COLOR_GRAY2RGB = 2
CV_64F = np.float64
INTER_LINEAR = 1
BORDER_CONSTANT = 0

CC_STAT_LEFT = 0
CC_STAT_TOP = 1
CC_STAT_WIDTH = 2
CC_STAT_HEIGHT = 3
CC_STAT_AREA = 4


def cvtColor(arr, code):
    arr = np.asarray(arr)
    if code == COLOR_RGB2GRAY:
        if arr.ndim == 2:
            return arr.copy()
        gray = (
            0.299 * arr[..., 0].astype(np.float32)
            + 0.587 * arr[..., 1].astype(np.float32)
            + 0.114 * arr[..., 2].astype(np.float32)
        )
        return np.clip(gray, 0, 255).astype(np.uint8)
    if code == COLOR_GRAY2RGB:
        if arr.ndim == 3:
            return arr.copy()
        return np.stack([arr, arr, arr], axis=-1)
    raise ValueError(f"Unsupported cvtColor code: {code}")


def GaussianBlur(src, ksize, sigmaX=0):
    src = np.asarray(src)
    sigma = float(sigmaX) if sigmaX and sigmaX > 0 else _sigma_from_kernel(ksize)
    if src.ndim == 3:
        blurred = ndimage.gaussian_filter(src, sigma=(sigma, sigma, 0))
    else:
        blurred = ndimage.gaussian_filter(src, sigma=sigma)
    if np.issubdtype(src.dtype, np.integer):
        return np.clip(blurred, 0, 255).astype(src.dtype)
    return blurred.astype(src.dtype, copy=False)


def remap(
    src,
    map_x,
    map_y,
    interpolation=INTER_LINEAR,
    borderMode=BORDER_CONSTANT,
    borderValue=0,
):
    src = np.asarray(src)
    map_x = np.asarray(map_x, dtype=np.float64)
    map_y = np.asarray(map_y, dtype=np.float64)
    coords = [map_y, map_x]
    order = 1 if interpolation == INTER_LINEAR else 0
    mode = "constant" if borderMode == BORDER_CONSTANT else "nearest"

    if src.ndim == 2:
        cval = float(borderValue if not isinstance(borderValue, tuple) else borderValue[0])
        remapped = ndimage.map_coordinates(src, coords, order=order, mode=mode, cval=cval)
    else:
        channels = []
        for channel in range(src.shape[2]):
            if isinstance(borderValue, tuple):
                cval = float(borderValue[min(channel, len(borderValue) - 1)])
            else:
                cval = float(borderValue)
            channels.append(
                ndimage.map_coordinates(
                    src[..., channel],
                    coords,
                    order=order,
                    mode=mode,
                    cval=cval,
                )
            )
        remapped = np.stack(channels, axis=-1)

    if np.issubdtype(src.dtype, np.integer):
        return np.clip(remapped, 0, 255).astype(src.dtype)
    return remapped.astype(src.dtype, copy=False)


def Canny(image, threshold1, threshold2):
    gray = image if np.asarray(image).ndim == 2 else cvtColor(image, COLOR_RGB2GRAY)
    gray = gray.astype(np.float32)
    gx = ndimage.sobel(gray, axis=1)
    gy = ndimage.sobel(gray, axis=0)
    magnitude = np.hypot(gx, gy)
    edges = magnitude > float(threshold1)
    return (edges.astype(np.uint8) * 255)


def Sobel(src, ddepth, dx, dy, ksize=3):
    src = np.asarray(src).astype(np.float64)
    result = src
    if dx:
        result = ndimage.sobel(result, axis=1)
    if dy:
        result = ndimage.sobel(result, axis=0)
    return result.astype(np.float64)


def Laplacian(src, ddepth):
    return ndimage.laplace(np.asarray(src).astype(np.float64)).astype(np.float64)


def connectedComponentsWithStats(mask, connectivity=8):
    mask = np.asarray(mask).astype(bool)
    if connectivity == 8:
        structure = np.ones((3, 3), dtype=int)
    else:
        structure = np.array([[0, 1, 0], [1, 1, 1], [0, 1, 0]], dtype=int)

    labels, num_features = ndimage.label(mask, structure=structure)
    stats = np.zeros((num_features + 1, 5), dtype=np.int32)
    centroids = np.zeros((num_features + 1, 2), dtype=np.float64)

    bg_y, bg_x = np.where(labels == 0)
    if len(bg_x):
        stats[0] = [0, 0, mask.shape[1], mask.shape[0], int(len(bg_x))]
        centroids[0] = [float(bg_x.mean()), float(bg_y.mean())]

    for label in range(1, num_features + 1):
        ys, xs = np.where(labels == label)
        if len(xs) == 0:
            continue
        x_min = int(xs.min())
        y_min = int(ys.min())
        width = int(xs.max() - xs.min() + 1)
        height = int(ys.max() - ys.min() + 1)
        area = int(len(xs))
        stats[label] = [x_min, y_min, width, height, area]
        centroids[label] = [float(xs.mean()), float(ys.mean())]

    return num_features + 1, labels.astype(np.int32), stats, centroids


def _sigma_from_kernel(ksize):
    if isinstance(ksize, tuple):
        k = max(int(ksize[0]), int(ksize[1]))
    else:
        k = int(ksize)
    if k <= 1:
        return 0.0
    return max(0.8, 0.3 * ((k - 1) * 0.5 - 1) + 0.8)
