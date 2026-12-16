"""Input preparation shared by benchmark and Readout Guidance runs."""
import numpy as np
from PIL import Image


DEFAULT_PROMPTS = {
    "cat": "a cute fluffy cat face with whiskers, photorealistic, detailed fur, studio lighting, high quality photography",
    "pencil": "a sharp yellow wooden pencil with graphite tip and eraser, photorealistic product photography on a white background",
    "glass": "a clear drinking glass with reflections and refractions, photorealistic studio product photography on a white background",
}

NEGATIVE_PROMPT = (
    "low quality, blurry, distorted, bad anatomy, watermark, text, cartoon, "
    "illustration, extra objects, duplicate objects"
)


def convert_colored_strokes_to_black(img):
    """Convert red/colored/dark sketch strokes to black-on-white ControlNet input."""
    if img.mode in ("RGBA", "LA") or (img.mode == "P" and "transparency" in img.info):
        rgba = img.convert("RGBA")
        bg = Image.new("RGB", img.size, "white")
        bg.paste(rgba, mask=rgba.split()[-1])
        img = bg
    else:
        img = img.convert("RGB")

    arr = np.array(img).astype(np.float32)
    r, g, b = arr[..., 0], arr[..., 1], arr[..., 2]
    non_white = (r + g + b) < (255 * 3 - 90)
    red_or_colored = ((r > g + 25) & (r > b + 25)) | (np.maximum.reduce([r, g, b]) - np.minimum.reduce([r, g, b]) > 35)
    dark = (r < 165) & (g < 165) & (b < 165)
    stroke = non_white & (red_or_colored | dark)

    out = np.full_like(arr, 255)
    out[stroke] = [0, 0, 0]
    return Image.fromarray(out.astype(np.uint8))


def load_sketch(path, size):
    sketch = Image.open(path)
    sketch = convert_colored_strokes_to_black(sketch)
    return sketch.resize((size, size), Image.LANCZOS)
