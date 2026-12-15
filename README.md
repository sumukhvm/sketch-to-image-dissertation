# High-Fidelity Image Generation from Arbitrary Abstract Sketches

**Sumukh Marathe** · MSc Computer Vision, Robotics and Machine Learning · University of Surrey · September 2026

[Read the dissertation (PDF)](Final_Submission.pdf)

How much of a generated photograph comes from the drawing, and how much comes from the caption? This dissertation studies how image generators respond when freehand sketches lose detail, change shape, or conflict with the text.

## Experimental design

The main benchmark compares ControlNet Scribble, T2I-Adapter Sketch, Stable Diffusion image-to-image and InstructPix2Pix on 100 held-out FS-COCO sketch–photo pairs with three shared seeds. A separate set of 100 sketches supports controlled tests of how the models use visual information.

Further experiments examine stroke selection, line rendering, prompt conflict and transfer to ChairV2 and ShoeV2. A SwiftSketch study varies the number of strokes from 32 to 8 to measure how ControlNet responds to increasingly sparse drawings.

## Findings

- Of the two sketch controllers, T2I-Adapter achieved higher edge agreement in both prompting conditions. ControlNet achieved higher similarity to the reference photograph with captions and lower FID and KID.
- Removing parts of a sketch or distorting its geometry reduced similarity to the paired photograph.
- In the SwiftSketch study, captions helped preserve the object category even as generated outlines drifted away from the sketch. Evaluating category and geometry separately exposed that difference.

Supervised by Professor Yi-Zhe Song.

## Explore the results

![Main comparison across four generators](results/dissertation_audit_revision_20260831/figures/main_metrics.png)

| Study | Quantitative results | Examples |
| --- | --- | --- |
| Main FS-COCO benchmark | [Group means and intervals](results/dissertation_audit_revision_20260831/main_aggregate.csv) · [Per-image scores](results/dissertation_audit_revision_20260831/main_metrics.csv) | [Sketch only](results/dissertation_audit_revision_20260831/figures/main_qual_sketch_only.png) · [With captions](results/dissertation_audit_revision_20260831/figures/main_qual_sketch_text.png) |
| Sketch dependence | [Matched, absent and shuffled conditions](results/dissertation_audit_revision_20260831/gap_causal_summary.csv) | [Shuffled sketches](results/dissertation_audit_revision_20260831/figures/shuffled_cases.png) |
| Abstraction and robustness | [Paired tests](results/dissertation_audit_revision_20260831/gap_tests.csv) · [Seed analysis](results/dissertation_audit_revision_20260831/three_seed_summary.csv) | [Regional deletion](results/dissertation_audit_revision_20260831/figures/deletion_cases.png) |
| ChairV2 and ShoeV2 | [External validation](results/dissertation_audit_revision_20260831/external_summary.csv) | [Comparison plot](results/dissertation_audit_revision_20260831/figures/external.png) |
| SwiftSketch with ControlNet | [Stroke budget study](reports/swiftsketch_controlnet_failure_study_results.md) | [Generated examples](results/dissertation_audit_revision_20260831/figures/swift_examples.png) |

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
