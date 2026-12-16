# Running the experiments

## Verify the saved results

From the repository root, run the following with Python 3.10 or newer. This uses the standard library and runs on CPU.

```sh
python3 scripts/verify_benchmark.py
```

The script checks the analysis file hashes and verifies that all eight method and condition combinations share the same 100 sketches and three seeds. It recomputes Edge F1, CLIP-I and LPIPS means from 2,400 saved score rows and compares them with the published table. Per-image paths refer to the original experiment layout. The analysis checksums reflect the portable paths in this repository.

## Research code

- [Generation](scripts/run_method_comparison.py) and [metric evaluation](scripts/evaluate_comparison_metrics.py) implement the comparison pipeline. The runner defaults to the four published methods and uses ControlNet Scribble as the evaluation reference.
- [Ablations](scripts/run_research_question_suite.py), [statistical analysis](scripts/analyze_audit_revision.py) and [geometry evaluation](scripts/sketch_geometry.py) cover the controlled experiments.
- [Kaggle runners](kaggle), [configurations](configs), [sample manifests](data) and [tests](tests) document the original setup.

Install [the Python dependencies](requirements.txt) and supply the 100 paired sketches and photos listed in the [held-out manifest](data/fscoco_heldout_n100_seed2026/prompt_map.json) under its adjacent `sketches/` and `photos/` folders. Run from the repository root.

```sh
python3 scripts/run_method_comparison.py --resume
python3 scripts/evaluate_comparison_metrics.py --skip-grid
```

The full generation command runs 2,400 images. It uses ControlNet Scribble, T2I-Adapter Sketch, SD 1.5 Img2Img and InstructPix2Pix with both prompting conditions, 20 steps, 512 × 512 pixels and guidance 7.5. Shared seeds 42, 142 and 242 have separate directories under `results/benchmark/runs/`. Use `--seed 42 --output runs/seed_42` for a single run. Custom sketch or folder inputs default to one seed.

Full generation and image-level reanalysis require the original datasets, external model weights and generated images. The repository contains compact scores and selected figures. Historical Kaggle paths in the study notes describe the original runs. SwiftSketch and Readout Guidance require their upstream implementations and checkpoints.
