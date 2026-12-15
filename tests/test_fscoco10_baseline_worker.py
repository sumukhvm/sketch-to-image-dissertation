from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np
from PIL import Image


ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location(
    "fscoco10_worker", ROOT / "scripts" / "fscoco10_baseline_worker.py"
)
MODULE = importlib.util.module_from_spec(SPEC)
assert SPEC.loader is not None
SPEC.loader.exec_module(MODULE)


def test_stable_seed_is_deterministic_and_changes_by_base_seed():
    first = MODULE.stable_seed(42, "fscoco10_aircraft_03423")
    assert first == MODULE.stable_seed(42, "fscoco10_aircraft_03423")
    assert MODULE.stable_seed(142, "fscoco10_aircraft_03423") - first == 100


def test_canonical_condition_uses_bright_lines_on_black():
    array = np.full((64, 64, 3), 255, dtype=np.uint8)
    array[30:34, 8:56] = 0
    condition = np.asarray(MODULE.canonical_condition(Image.fromarray(array)))
    assert condition.shape == (MODULE.SIZE, MODULE.SIZE)
    assert float(condition[MODULE.SIZE // 2].mean()) > 150
    assert float(condition[0].mean()) < 5
