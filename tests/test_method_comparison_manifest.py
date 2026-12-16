from __future__ import annotations

import importlib.util
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location(
    "method_comparison", ROOT / "scripts" / "run_method_comparison.py"
)
MODULE = importlib.util.module_from_spec(SPEC)
assert SPEC.loader is not None
SPEC.loader.exec_module(MODULE)


def test_load_prompt_map_supports_item_manifests(tmp_path):
    manifest = tmp_path / "prompt_map.json"
    manifest.write_text(
        json.dumps({
            "items": [
                {
                    "stem": "fscoco10_bird_00001",
                    "caption": "A bird on a branch",
                    "prompt": "A bird on a branch, photorealistic",
                },
                {
                    "stem": "fscoco10_dog_00002",
                    "caption": "A dog running",
                },
            ]
        }),
        encoding="utf-8",
    )

    prompts = MODULE.load_prompt_map(manifest)

    assert prompts == {
        "fscoco10_bird_00001": "A bird on a branch, photorealistic",
        "fscoco10_dog_00002": "A dog running",
    }


def test_fscoco10_test_manifest_resolves_every_prompt():
    path = ROOT / "data" / "fscoco10_seed2026" / "test" / "prompt_map.json"
    data = json.loads(path.read_text(encoding="utf-8"))

    prompts = MODULE.load_prompt_map(path)

    assert len(prompts) == 100
    assert set(prompts) == {item["stem"] for item in data["items"]}
    assert all("photorealistic" in prompt.lower() for prompt in prompts.values())


def test_published_benchmark_defaults():
    args = MODULE.parse_args([])
    assert args.methods == ["controlnet_sd15", "t2i_adapter", "sd15_img2img", "instruct_pix2pix"]
    assert args.conditions == ["sketch_only", "sketch_text"]
    assert args.controlnet_model == "sd15_scribble"
    assert (args.steps, args.size, args.guidance) == (20, 512, 7.5)


def test_benchmark_uses_separate_paired_seed_directories(monkeypatch):
    prompts = MODULE.load_prompt_map(MODULE.BENCHMARK_DATA / "prompt_map.json")
    paths = [Path(stem + ".png") for stem in prompts]
    args = MODULE.parse_args([])
    calls = []
    monkeypatch.setattr(MODULE, "collect_sketches", lambda *_: paths)
    monkeypatch.setattr(MODULE, "parse_args", lambda: args)
    monkeypatch.setattr(MODULE, "run_seed",
                        lambda options, inputs, captions, out: calls.append((options.seed, out.name)))
    MODULE.main()
    assert calls == [(42, "seed_000042"), (142, "seed_000142"), (242, "seed_000242")]
