import sys
import unittest
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from baseline_inference import BaselineZeroShotPipeline


class ConditionPreprocessingTests(unittest.TestCase):
    def test_black_on_white_becomes_white_on_black(self):
        image = Image.new("RGB", (64, 64), "white")
        ImageDraw.Draw(image).line((8, 32, 56, 32), fill="black", width=4)
        result = np.asarray(BaselineZeroShotPipeline.prepare_condition(image))
        self.assertLess(result[0, 0, 0], 5)
        self.assertGreater(result[32, 32, 0], 245)

    def test_red_on_black_becomes_white_on_black(self):
        image = Image.new("RGB", (64, 64), "black")
        ImageDraw.Draw(image).line((8, 32, 56, 32), fill=(220, 25, 25), width=4)
        result = np.asarray(BaselineZeroShotPipeline.prepare_condition(image))
        self.assertLess(result[0, 0, 0], 5)
        self.assertGreater(result[32, 32, 0], 245)


if __name__ == "__main__":
    unittest.main()
