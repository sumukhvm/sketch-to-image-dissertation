import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from PIL import Image, ImageDraw, ImageOps

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from sketch_geometry import edge_ssim, stroke_mask
from evaluate_rap_metrics import edge_alignment_metrics
from independent_statistics import paired_inference, holm


@pytest.fixture
def sketch():
    image = Image.new("L", (64, 64), 255)
    ImageDraw.Draw(image).line([(10, 10), (48, 50), (12, 50)], fill=30, width=3)
    return image


def test_mask_inversion_equivalence(sketch):
    inverse = ImageOps.invert(sketch)
    assert np.array_equal(stroke_mask(sketch), stroke_mask(inverse))
    assert np.array_equal(stroke_mask(sketch), np.asarray(sketch) < 200)
    assert np.array_equal(stroke_mask(inverse, "light_on_dark"), stroke_mask(sketch, "dark_on_light"))


def test_geometry_inversion_equivalence(sketch):
    output = sketch.convert("RGB")
    assert edge_alignment_metrics(sketch, output) == edge_alignment_metrics(ImageOps.invert(sketch), output)
    assert edge_ssim(sketch, output) == edge_ssim(ImageOps.invert(sketch), output)


@pytest.mark.parametrize("background", [0, 128, 255])
def test_blank_has_no_ink(background, sketch):
    blank = Image.new("L", (64, 64), background)
    assert not stroke_mask(blank).any()
    result = edge_alignment_metrics(blank, sketch)
    assert result["edge_f1"] == 0 and np.isinf(result["chamfer_px"])


def test_antialiased_polarities(sketch):
    smooth = sketch.resize((27, 27), Image.Resampling.LANCZOS)
    assert np.array_equal(stroke_mask(smooth), stroke_mask(ImageOps.invert(smooth)))


def test_unknown_polarity_rejected(sketch):
    with pytest.raises(ValueError):
        stroke_mask(sketch, "guess")


def test_identical_repeated_seeds_do_not_increase_precision():
    base = pd.DataFrame({"sketch": list("abcd"), "delta": [-1, 2, 3, 4]})
    a = paired_inference(base)
    b = paired_inference(pd.concat([base] * 3, ignore_index=True))
    for key in ["n_units", "mean_effect", "ci_low", "ci_high", "p_raw"]:
        assert a[key] == b[key]
    assert b["n_paired_outputs"] == 12


def test_photo_clustering():
    frame = pd.DataFrame({"photo_id": ["one", "one", "two"], "delta": [0, 2, 3]})
    result = paired_inference(frame, unit="photo_id")
    assert result["n_units"] == 2 and result["mean_effect"] == 2


def test_all_zero_is_not_significant():
    result = paired_inference(pd.DataFrame({"sketch": ["a", "b"], "delta": [0, 0]}))
    assert result["p_raw"] == 1.0


def test_holm_separates_families():
    frame = pd.DataFrame({"family": ["a", "a", "b"], "p_raw": [.01, .04, .03]})
    assert np.allclose(holm(frame, ["family"]).p_holm, [.02, .04, .03])
