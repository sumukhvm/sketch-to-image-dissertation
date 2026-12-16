from __future__ import annotations

import csv
import importlib.util
import json
from pathlib import Path

import numpy as np
from PIL import Image


ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location("rq_suite", ROOT / "scripts" / "run_research_question_suite.py")
MODULE = importlib.util.module_from_spec(SPEC)
assert SPEC.loader is not None
SPEC.loader.exec_module(MODULE)


def test_case_grid_has_no_duplicate_experimental_cells():
    results = ROOT / "results/dissertation_audit_revision_20260831/rq_primary_metrics.csv"
    with results.open(newline="") as source:
        rows = list(csv.DictReader(source))
    config = {
        "sample_ids": sorted({row["sketch"] for row in rows}),
        "strengths": [0.4, 0.7, 1.0],
        "abstraction_operations": ["distortion", "fragmentation", "regional_deletion"],
        "abstraction_severities": [0.25, 0.5, 0.75],
    }
    manifest = ROOT / "data/fscoco_heldout_n100_seed2026/prompt_map.json"
    prompts = json.loads(manifest.read_text())["prompts"]
    assert len(config["sample_ids"]) == 30
    cases = MODULE.make_cases(config, prompts)
    assert len(cases) == 20 * len(config["sample_ids"])
    keys = {
        (
            case["suite"], case["sample_id"], case["relation"], case["prompt_type"],
            case["strength"], case["perturbation"], case["severity"],
        )
        for case in cases
    }
    assert len(keys) == len(cases)
    assert keys == {
        (r["suite"], r["sketch"], r["relation"], r["prompt_type"],
         float(r["strength"]), r["perturbation"], float(r["severity"]))
        for r in rows
    }


def test_perturbations_are_deterministic_and_nontrivial():
    source = Image.new("L", (128, 128), 0)
    array = np.asarray(source).copy()
    array[20:108:4, 12:116] = 255
    source = Image.fromarray(array)
    for function in MODULE.PERTURBATIONS.values():
        first = np.asarray(function(source, 0.5, 123))
        second = np.asarray(function(source, 0.5, 123))
        assert np.array_equal(first, second)
        assert not np.array_equal(first, np.asarray(source))


def test_regional_deletion_removes_more_ink_at_higher_severity():
    source = Image.fromarray(np.full((128, 128), 255, dtype=np.uint8))
    low = np.count_nonzero(np.asarray(MODULE.regional_deletion(source, 0.25, 99)))
    high = np.count_nonzero(np.asarray(MODULE.regional_deletion(source, 0.75, 99)))
    assert high < low
