from __future__ import annotations

import importlib.util
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location(
    "fscoco10_baseline_ablation_worker",
    ROOT / "scripts" / "fscoco10_baseline_ablation_worker.py",
)
MODULE = importlib.util.module_from_spec(SPEC)
assert SPEC.loader is not None
SPEC.loader.exec_module(MODULE)


def _items():
    import json
    return json.loads((ROOT / "data/fscoco10_seed2026/test/prompt_map.json").read_text())["items"]


def test_strength_grid_is_balanced_and_paired():
    cases = MODULE.cases_for_strength(_items(), (0.4, 0.7, 1.0))
    assert len(cases) == 600
    assert {case["condition_mode"] for case in cases} == {"sketch_only", "sketch_text"}
    assert {case["strength"] for case in cases} == {0.4, 0.7, 1.0}


def test_abstraction_grid_selects_three_samples_per_category():
    selected = MODULE.balanced_abstraction_items(_items())
    assert len(selected) == 30
    assert {item["category"] for item in selected} == {
        "aircraft", "giraffe", "kite", "zebra", "horse", "clock", "train", "bird", "dog", "elephant"
    }
    cases = MODULE.cases_for_abstraction(
        _items(),
        ("regional_deletion", "fragmentation", "distortion"),
        (0.0, 0.25, 0.5, 0.75, 1.0),
    )
    assert len(cases) == 450
    assert {case["condition_mode"] for case in cases} == {"sketch_only"}
