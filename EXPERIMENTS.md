# Running the experiments

## Verify the saved results

From the repository root, run the following with Python 3.10 or newer. This uses the standard library and runs on CPU.

```sh
python3 scripts/verify_benchmark.py
```

The script checks the analysis file hashes and verifies that all eight method and condition combinations share the same 100 sketches and three seeds. It recomputes Edge F1, CLIP-I and LPIPS means from 2,400 saved score rows and compares them with the published table. Per-image paths refer to the original experiment layout. The analysis checksums reflect the portable paths in this repository.

## Research code

- [Generation](scripts/run_method_comparison.py) and [metric evaluation](scripts/evaluate_comparison_metrics.py) implement the comparison pipeline. Shared modules also support exploratory controllers. The main table covers the four methods listed above.
- [Ablations](scripts/run_research_question_suite.py), [statistical analysis](scripts/analyze_audit_revision.py) and [geometry evaluation](scripts/sketch_geometry.py) cover the controlled experiments.
- [Kaggle runners](kaggle), [configurations](configs), [sample manifests](data) and [tests](tests) document the original setup.

For a fresh inference run, install [the Python dependencies](requirements.txt) in a virtual environment. Supply the FS-COCO sketches matching the included prompt map under `data/fscoco_heldout_n100_seed2026/sketches`. The example below runs one of the three seeds. Use separate output folders for seeds 142 and 242.

```sh
python3 scripts/run_method_comparison.py \
  --folder data/fscoco_heldout_n100_seed2026/sketches \
  --prompt-map data/fscoco_heldout_n100_seed2026/prompt_map.json \
  --methods controlnet_sd15 t2i_adapter sd15_img2img instruct_pix2pix \
  --controlnet-model sd15_scribble \
  --conditions sketch_only sketch_text --steps 20 --size 512 --guidance 7.5 \
  --seed 42 --output runs/seed_42
```

Full generation and image-level reanalysis require the original datasets, external model weights and generated images. The repository contains compact scores and selected figures. Historical Kaggle paths in the study notes describe the original runs. SwiftSketch and Readout Guidance require their upstream implementations and checkpoints.
