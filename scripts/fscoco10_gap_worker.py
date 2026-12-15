"""Generate the baseline failure-characterisation suites for FS-COCO-10.

The worker keeps calibration data separate from the frozen 100-sketch test set
and uses identical seeds across matched, shuffled and absent conditions. It is
designed for one method per GPU and is resumable at individual-image level.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

from PIL import Image, ImageFilter, ImageOps


def load_suite(source: Path):
    sys.path.insert(0, str(source))
    from run_research_question_suite import (
        GENERIC_PROMPT,
        PERTURBATIONS,
        Pipelines,
        canonical_condition,
        stable_seed,
    )

    return GENERIC_PROMPT, PERTURBATIONS, Pipelines, canonical_condition, stable_seed


def complete(directory: Path) -> bool:
    try:
        metadata = json.loads((directory / "metadata.json").read_text(encoding="utf-8"))
    except (FileNotFoundError, json.JSONDecodeError):
        return False
    return metadata.get("status") == "ok" and (directory / "generated.png").exists()


def selected_calibration_items(items: list[dict]) -> list[dict]:
    grouped: dict[str, list[dict]] = {}
    for item in items:
        grouped.setdefault(item["category"], []).append(item)
    selected = []
    for category in sorted(grouped):
        category_items = sorted(grouped[category], key=lambda item: item["stem"])
        selected.extend(category_items[index] for index in (0, 4, 9))
    return selected


def rotated_mapping(items: list[dict]) -> dict[str, str]:
    stems = [item["stem"] for item in items]
    return {stem: stems[(index + 1) % len(stems)] for index, stem in enumerate(stems)}


def convention_transform(condition: Image.Image, name: str) -> Image.Image:
    if name == "canonical":
        return condition
    if name == "inverted":
        return ImageOps.invert(condition.convert("L"))
    if name == "thin":
        return condition.filter(ImageFilter.MinFilter(3))
    if name == "thick":
        return condition.filter(ImageFilter.MaxFilter(3))
    if name == "antialiased":
        return condition.filter(ImageFilter.GaussianBlur(1.2))
    raise ValueError(f"Unknown input convention: {name}")


def build_cases(
    test_items: list[dict],
    train_items: list[dict],
    suite: str,
) -> list[dict]:
    cases: list[dict] = []
    if suite == "abstraction":
        for item in test_items:
            for operation in ("regional_deletion", "fragmentation", "distortion"):
                for severity in (0.0, 0.25, 0.5, 0.75, 1.0):
                    cases.append({
                        "suite": "abstraction",
                        "split": "test",
                        "sample_id": item["stem"],
                        "condition_mode": "sketch_only",
                        "prompt_type": "generic",
                        "prompt": "a high quality photorealistic image",
                        "relation": "matched",
                        "strength": 1.0,
                        "perturbation": operation,
                        "severity": severity,
                        "seed_base": 42,
                    })
    elif suite == "causal":
        mapping = rotated_mapping(test_items)
        for item in test_items:
            for seed_base in (42, 142, 242):
                for relation in ("matched", "shuffled", "absent"):
                    cases.append({
                        "suite": "causal",
                        "split": "test",
                        "sample_id": item["stem"],
                        "condition_mode": "sketch_only",
                        "prompt_type": "generic",
                        "prompt": "a high quality photorealistic image",
                        "relation": relation,
                        "conditioning_id": mapping[item["stem"]] if relation == "shuffled" else "",
                        "strength": 1.0,
                        "perturbation": "none",
                        "severity": 0.0,
                        "seed_base": seed_base,
                    })
    elif suite == "calibration":
        for item in selected_calibration_items(train_items):
            for condition_mode, prompt_type, prompt in (
                ("sketch_only", "generic", "a high quality photorealistic image"),
                ("sketch_text", "correct", item["prompt"]),
            ):
                for strength in (0.4, 0.7, 1.0):
                    cases.append({
                        "suite": "calibration",
                        "split": "train",
                        "sample_id": item["stem"],
                        "condition_mode": condition_mode,
                        "prompt_type": prompt_type,
                        "prompt": prompt,
                        "relation": "matched",
                        "strength": strength,
                        "perturbation": "none",
                        "severity": 0.0,
                        "seed_base": 42,
                    })
    elif suite == "convention":
        for item in test_items:
            for convention in ("canonical", "inverted", "thin", "thick", "antialiased"):
                cases.append({
                    "suite": "convention",
                    "split": "test",
                    "sample_id": item["stem"],
                    "condition_mode": "sketch_only",
                    "prompt_type": "generic",
                    "prompt": "a high quality photorealistic image",
                    "relation": "matched",
                    "strength": 1.0,
                    "perturbation": "none",
                    "severity": 0.0,
                    "preprocessing": convention,
                    "seed_base": 42,
                })
    else:
        raise ValueError(f"Unknown suite: {suite}")
    return cases


def save_case(directory: Path, generated: Image.Image, target: Image.Image, condition: Image.Image, metadata: dict) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    generated.convert("RGB").save(directory / "generated.png")
    target.convert("RGB").save(directory / "input_sketch.png")
    condition.convert("RGB").save(directory / "condition_image.png")
    metadata.update(status="ok", error="")
    (directory / "metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--method", choices=("controlnet_sd15", "t2i_adapter"), required=True)
    parser.add_argument("--suite", choices=("abstraction", "causal", "calibration", "convention"), required=True)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()

    generic_prompt, perturbations, Pipelines, canonical_condition, stable_seed = load_suite(args.source)
    test_manifest = json.loads((args.source / "test" / "prompt_map.json").read_text(encoding="utf-8"))
    train_manifest = json.loads((args.source / "train" / "prompt_map.json").read_text(encoding="utf-8"))
    test_items = test_manifest["items"]
    train_items = train_manifest["items"]
    if len(test_items) != 100 or len(train_items) < 30:
        raise RuntimeError(f"Expected 100 test items and at least 30 train items, got {len(test_items)} and {len(train_items)}")

    config = {
        "base_model": "stable-diffusion-v1-5/stable-diffusion-v1-5",
        "controlnet_model": "lllyasviel/sd-controlnet-scribble",
        "t2i_adapter_model": "TencentARC/t2iadapter_sketch_sd15v2",
        "resolution": 512,
        "steps": 20,
        "guidance_scale": 7.5,
        "perturbation_seed": 2026,
        "suite": args.suite,
        "method": args.method,
    }
    cases = build_cases(test_items, train_items, args.suite)
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "frozen_gap_config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
    (args.output / "case_manifest.json").write_text(json.dumps(cases, indent=2), encoding="utf-8")

    item_by_stem = {item["stem"]: item for item in [*test_items, *train_items]}
    canonical = {}
    for split, items in (("test", test_items), ("train", train_items)):
        for item in items:
            path = args.source / split / "sketches" / f"{item['stem']}.png"
            canonical[item["stem"]] = canonical_condition(Image.open(path).convert("RGB"), 512)
    pipelines = Pipelines(config, "cuda")
    pipelines.load(args.method)

    for index, case in enumerate(cases, start=1):
        stem = case["sample_id"]
        target = canonical[stem]
        if case["suite"] == "abstraction":
            if case["severity"] == 0:
                condition = target
            else:
                perturb_seed = stable_seed(
                    config["perturbation_seed"], f"{stem}:{case['perturbation']}:{case['severity']:.2f}"
                )
                condition = perturbations[case["perturbation"]](target, float(case["severity"]), perturb_seed)
        elif case["suite"] == "causal":
            if case["relation"] == "absent":
                condition = Image.new("L", target.size, 0)
            elif case["relation"] == "shuffled":
                condition = canonical[case["conditioning_id"]]
            else:
                condition = target
        elif case["suite"] == "convention":
            condition = convention_transform(target, case["preprocessing"])
        else:
            condition = target

        variant = (
            f"{case['suite']}__{case['condition_mode']}__{case['prompt_type']}__{case['relation']}__"
            f"{case.get('perturbation', 'none')}__{case.get('preprocessing', 'canonical')}__"
            f"sev_{case['severity']:.2f}__scale_{case['strength']:.2f}__seed_{case['seed_base']}"
        ).replace(".", "_")
        directory = args.output / "runs" / args.suite / args.method / case["split"] / stem / variant
        if args.resume and complete(directory):
            continue
        item = item_by_stem[stem]
        generation_seed = stable_seed(int(case["seed_base"]), stem)
        metadata = {
            **case,
            "method": args.method,
            "sketch_name": stem,
            "category": item["category"],
            "dataset_index": item["dataset_index"],
            "seed": int(case["seed_base"]),
            "generation_seed": generation_seed,
            "steps": config["steps"],
            "guidance_scale": config["guidance_scale"],
            "evaluation_prompt": item["prompt"],
        }
        started = time.time()
        try:
            generated = pipelines.generate(args.method, condition, case["prompt"], float(case["strength"]), generation_seed)
            metadata["elapsed_seconds"] = time.time() - started
            save_case(directory, generated, target, condition, metadata)
            print(f"{args.method} {args.suite} {index}/{len(cases)} {stem}", flush=True)
        except Exception as exc:
            directory.mkdir(parents=True, exist_ok=True)
            metadata.update(status="error", error=f"{type(exc).__name__}: {exc}", elapsed_seconds=time.time() - started)
            (directory / "metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
            raise

    generated = len(list((args.output / "runs" / args.suite / args.method).rglob("generated.png")))
    expected = len(cases)
    if generated != expected:
        raise RuntimeError(f"{args.method}/{args.suite}: expected {expected} generated images, found {generated}")
    print(json.dumps({"status": "complete", "suite": args.suite, "method": args.method, "generated": generated}, indent=2), flush=True)


if __name__ == "__main__":
    main()
