from __future__ import annotations

import importlib.util
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location(
    "fscoco10_gap_worker",
    ROOT / "scripts" / "fscoco10_gap_worker.py",
)
MODULE = importlib.util.module_from_spec(SPEC)
assert SPEC.loader is not None
SPEC.loader.exec_module(MODULE)


def items(split: str):
    import json

    return json.loads((ROOT / f"data/fscoco10_seed2026/{split}/prompt_map.json").read_text())["items"]


def test_abstraction_covers_all_test_sketches_and_severities():
    cases = MODULE.build_cases(items("test"), items("train"), "abstraction")
    assert len(cases) == 1500
    assert {case["severity"] for case in cases} == {0.0, 0.25, 0.5, 0.75, 1.0}
    assert {case["perturbation"] for case in cases} == {"regional_deletion", "fragmentation", "distortion"}


def test_causal_grid_reuses_seed_across_relations():
    cases = MODULE.build_cases(items("test"), items("train"), "causal")
    assert len(cases) == 900
    for stem in {case["sample_id"] for case in cases}:
        sample = [case for case in cases if case["sample_id"] == stem]
        assert {case["relation"] for case in sample} == {"matched", "shuffled", "absent"}
        assert {case["seed_base"] for case in sample} == {42, 142, 242}


def test_calibration_uses_train_split_only():
    cases = MODULE.build_cases(items("test"), items("train"), "calibration")
    assert len(cases) == 180
    assert {case["split"] for case in cases} == {"train"}
    assert {case["condition_mode"] for case in cases} == {"sketch_only", "sketch_text"}


def test_convention_grid_has_five_input_conventions():
    cases = MODULE.build_cases(items("test"), items("train"), "convention")
    assert len(cases) == 500
    assert {case["preprocessing"] for case in cases} == {
        "canonical", "inverted", "thin", "thick", "antialiased"
    }
