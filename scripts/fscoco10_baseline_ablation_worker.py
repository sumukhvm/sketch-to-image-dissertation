"""Focused FS-COCO-10 ControlNet/T2I-Adapter strength and abstraction sweep."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image


def load_suite(source: Path):
    sys.path.insert(0, str(source))
    from run_research_question_suite import (
        GENERIC_PROMPT,
        NEGATIVE_PROMPT,
        PERTURBATIONS,
        Pipelines,
        canonical_condition,
        stable_seed,
    )
    return GENERIC_PROMPT, NEGATIVE_PROMPT, PERTURBATIONS, Pipelines, canonical_condition, stable_seed


def complete(directory: Path) -> bool:
    try:
        data = json.loads((directory / "metadata.json").read_text(encoding="utf-8"))
        return data.get("status") == "ok" and (directory / "generated.png").exists()
    except (FileNotFoundError, json.JSONDecodeError):
        return False


def save_case(directory: Path, generated: Image.Image, sketch: Image.Image, condition: Image.Image, metadata: dict) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    generated.convert("RGB").save(directory / "generated.png")
    sketch.convert("RGB").save(directory / "input_sketch.png")
    condition.convert("RGB").save(directory / "condition_image.png")
    metadata.update(status="ok", error="")
    (directory / "metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")


def cases_for_strength(items: list[dict], strengths: tuple[float, ...]) -> list[dict]:
    cases = []
    for item in items:
        for condition_mode, prompt_type, prompt in (
            ("sketch_only", "generic", "a high quality photorealistic image"),
            ("sketch_text", "correct", item["prompt"]),
        ):
            for strength in strengths:
                cases.append({
                    "suite": "strength",
                    "sample_id": item["stem"],
                    "condition_mode": condition_mode,
                    "prompt_type": prompt_type,
                    "prompt": prompt,
                    "strength": strength,
                    "perturbation": "none",
                    "severity": 0.0,
                })
    return cases


def balanced_abstraction_items(items: list[dict]) -> list[dict]:
    grouped = {}
    for item in items:
        grouped.setdefault(item["category"], []).append(item)
    selected = []
    for category in sorted(grouped):
        category_items = sorted(grouped[category], key=lambda item: item["stem"])
        selected.extend(category_items[index] for index in (0, 4, 9))
    return selected


def cases_for_abstraction(items: list[dict], operations: tuple[str, ...], severities: tuple[float, ...]) -> list[dict]:
    cases = []
    for item in balanced_abstraction_items(items):
        for operation in operations:
            for severity in severities:
                cases.append({
                    "suite": "abstraction",
                    "sample_id": item["stem"],
                    "condition_mode": "sketch_only",
                    "prompt_type": "generic",
                    "prompt": "a high quality photorealistic image",
                    "strength": 1.0,
                    "perturbation": operation,
                    "severity": severity,
                })
    return cases


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--method", choices=("controlnet_sd15", "t2i_adapter"), required=True)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()

    generic, negative, perturbations, Pipelines, canonical_condition, stable_seed = load_suite(args.source)
    manifest = json.loads((args.source / "prompt_map.json").read_text(encoding="utf-8"))
    items = manifest["items"]
    if len(items) != 100:
        raise RuntimeError(f"Expected 100 frozen test items, found {len(items)}")
    config = {
        "base_model": "stable-diffusion-v1-5/stable-diffusion-v1-5",
        "controlnet_model": "lllyasviel/sd-controlnet-scribble",
        "t2i_adapter_model": "TencentARC/t2iadapter_sketch_sd15v2",
        "resolution": 512,
        "steps": 20,
        "guidance_scale": 7.5,
        "perturbation_seed": 2026,
    }
    strengths = (0.4, 0.7, 1.0)
    operations = ("regional_deletion", "fragmentation", "distortion")
    severities = (0.0, 0.25, 0.5, 0.75, 1.0)
    strength_cases = cases_for_strength(items, strengths)
    abstraction_items = balanced_abstraction_items(items)
    abstraction_cases = cases_for_abstraction(items, operations, severities)
    cases = strength_cases + abstraction_cases
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "frozen_ablation_config.json").write_text(json.dumps({
        **config,
        "methods": [args.method],
        "strengths": strengths,
        "abstraction_operations": operations,
        "abstraction_severities": severities,
        "strength_case_count": len(strength_cases),
        "abstraction_case_count": len(abstraction_cases),
        "abstraction_sample_ids": [item["stem"] for item in abstraction_items],
    }, indent=2), encoding="utf-8")
    (args.output / "abstraction_sample_ids.json").write_text(
        json.dumps([item["stem"] for item in abstraction_items], indent=2), encoding="utf-8"
    )

    originals = {
        item["stem"]: canonical_condition(
            Image.open(args.source / "sketches" / f"{item['stem']}.png").convert("RGB"), 512
        )
        for item in items
    }
    item_by_stem = {item["stem"]: item for item in items}
    pipelines = Pipelines(config, "cuda")
    pipelines.load(args.method)
    processed = 0
    for case in cases:
        stem = case["sample_id"]
        target = originals[stem]
        if case["suite"] == "abstraction" and case["severity"] <= 0:
            condition = target
        elif case["perturbation"] == "none":
            condition = target
        else:
            perturb_seed = stable_seed(config["perturbation_seed"], f"{stem}:{case['perturbation']}")
            condition = perturbations[case["perturbation"]](target, float(case["severity"]), perturb_seed)
        variant = (
            f"{case['suite']}__{case['condition_mode']}__{case['prompt_type']}__"
            f"{case['perturbation']}__sev_{case['severity']:.2f}__scale_{case['strength']:.2f}"
        ).replace(".", "_")
        directory = args.output / "runs" / case["suite"] / args.method / stem / variant
        if args.resume and complete(directory):
            continue
        item = item_by_stem[stem]
        generation_seed = stable_seed(42, stem)
        metadata = {
            **case,
            "method": args.method,
            "sketch_name": stem,
            "category": item["category"],
            "dataset_index": item["dataset_index"],
            "seed": 42,
            "generation_seed": generation_seed,
            "steps": config["steps"],
            "guidance_scale": config["guidance_scale"],
            "evaluation_prompt": item["prompt"],
        }
        started = time.time()
        try:
            generated = pipelines.generate(
                args.method,
                condition,
                case["prompt"],
                float(case["strength"]),
                generation_seed,
            )
            metadata["elapsed_seconds"] = time.time() - started
            save_case(directory, generated, target, condition, metadata)
            processed += 1
            print(f"{args.method} {case['suite']} {stem} {variant} {processed}", flush=True)
        except Exception as exc:
            directory.mkdir(parents=True, exist_ok=True)
            metadata.update(status="error", error=f"{type(exc).__name__}: {exc}", elapsed_seconds=time.time() - started)
            (directory / "metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
            raise

    expected = len(cases)
    generated = len(list((args.output / "runs").rglob("generated.png")))
    print(json.dumps({"method": args.method, "expected_cases": expected, "generated_in_shared_output": generated}, indent=2), flush=True)


if __name__ == "__main__":
    main()
