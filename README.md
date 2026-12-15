# High-Fidelity Image Generation from Arbitrary Abstract Sketches

**Sumukh Marathe** · MSc Computer Vision, Robotics and Machine Learning · University of Surrey · September 2026<br>
Supervised by Professor Yi-Zhe Song

[Dissertation PDF](Final_Submission.pdf) · [Experimental design](#experimental-design) · [Benchmark results](#benchmark-results) · [Failure analysis](#failure-analysis) · [Research code](scripts)

**Can an image generator recognise the right object and still lose the shape you drew?** In my ControlNet experiment, a caption kept category agreement above 94% at both 32 and 8 strokes. Over the same interval, agreement with the drawn edges fell by **43%**.

## From sketch to photograph

![Three FS-COCO sketches of a skateboarder, an aircraft and a person reaching for a disc, alongside reference photographs and the four caption-guided outputs](results/dissertation_audit_revision_20260831/figures/main_qual_sketch_text.png)

Each row starts with a freehand sketch and the corresponding reference photograph. The four columns on the right show what each model generated from the sketch and caption. The reference photo was used for evaluation.

Look at the **aircraft** in the middle row. ControlNet and T2I-Adapter interpret the two lines below the plane as a runway. Both invent a setting that differs from the field in the photograph. InstructPix2Pix preserves the black lines but changes the viewpoint. These are three separate questions about the result. Did the model recognise the plane? Did it follow the drawing? Did it produce a convincing photograph?

<details>
<summary><strong>Compare the same three drawings without descriptive captions</strong></summary>

![Same three scenes and methods with category-neutral guidance. The aircraft and disc scenes show large changes in object identity.](results/dissertation_audit_revision_20260831/figures/main_qual_sketch_only.png)

The bottom row shows why text can help. With the caption, both controllers produce a person reaching upwards. Without it, the figure is difficult to recognise in the T2I-Adapter output. These selected examples illustrate behaviour. The table below covers all 100 scenes.

[Sample IDs and seeds](results/dissertation_audit_revision_20260831/legacy_grid_sources.json)
</details>

## Experimental design

I built a PyTorch evaluation pipeline to isolate how the drawing, the caption and the random starting noise influence an image. I used pretrained models and varied one input at a time in paired tests.

| Research question | What I varied | What I held fixed |
| --- | --- | --- |
| How much does a caption help? | Four methods, each with and without a descriptive caption | 100 held-out FS-COCO pairs, three shared seeds, 512 × 512 output, 20 denoising steps |
| Does the model use the correct sketch? | Matched, shuffled or absent drawing | A separate 100-scene cohort across ten categories, generic prompt and paired seeds |
| Which changes cause failure? | Regional deletion, distortion, stray strokes, rendering style and conflicting prompts | The source scene and starting noise within each comparison |
| How much structure survives abstraction? | Six SwiftSketch stroke budgets from 32 to 8 | 30 source photographs, one ControlNet checkpoint and paired diffusion noise |
| Do the findings transfer to individual objects? | 30 ChairV2 and 30 ShoeV2 drawings | The same two controllers and prompting conditions |

I averaged repeated seeds within each drawing before estimating uncertainty. For ChairV2 and ShoeV2, several drawings shared a photograph, so I grouped the observations by reference photo. That left **27 independent chair photos and 26 shoe photos**.

## Benchmark results

**2,400 images** across four methods and two prompting conditions. Each row averages 300 outputs from the same 100 drawings. “Sketch only” uses a generic prompt or editing instruction without a scene description.

| Method | Input | Edge F1 ↑ | CLIP-I ↑ | LPIPS ↓ | FID ↓ | KID ↓ |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| ControlNet Scribble | Sketch only | 0.588 | 0.373 | 0.813 | 228.28 | 0.0430 |
| T2I-Adapter Sketch | Sketch only | 0.617 | 0.389 | 0.799 | 235.15 | 0.0586 |
| SD 1.5 Img2Img | Sketch only | 0.848 | 0.327 | 0.821 | 338.80 | 0.1756 |
| InstructPix2Pix | Sketch only | 0.958 | 0.391 | 0.817 | 345.46 | 0.2196 |
| ControlNet Scribble | Sketch + caption | 0.586 | 0.573 | 0.769 | 166.44 | 0.0084 |
| T2I-Adapter Sketch | Sketch + caption | 0.662 | 0.558 | 0.768 | 173.27 | 0.0145 |
| SD 1.5 Img2Img | Sketch + caption | 0.827 | 0.438 | 0.827 | 306.60 | 0.1329 |
| InstructPix2Pix | Sketch + caption | 0.761 | 0.452 | 0.822 | 285.54 | 0.1019 |

**T2I-Adapter followed the drawn edges more closely** than ControlNet in both conditions. With captions, **ControlNet scored higher on reference-photo similarity** and had lower FID and KID. The two controllers were close on LPIPS.

**Why does InstructPix2Pix score 0.958 on Edge F1?** Many outputs retained the input line art, as the rightmost column above illustrates. Copying contours earns a high edge score even when the result still looks like a sketch.

<details>
<summary><strong>How to read the metrics and uncertainty</strong></summary>

- **Edge F1** measures how closely generated edges align with sketch strokes.
- **CLIP-I** compares the visual content of each output with its paired photograph. Several different photographs could plausibly match one sketch.
- **LPIPS** measures perceptual distance from that photograph using learned visual features.
- **FID and KID** compare generated and reference image distributions. The values are means across seeds. Small sample sizes make these estimates sensitive to the evaluation set.

![Benchmark means and drawing-level confidence intervals for the four methods](results/dissertation_audit_revision_20260831/figures/main_metrics.png)

[Means and 95% intervals](results/dissertation_audit_revision_20260831/main_aggregate.csv) · [Per-image measurements](results/dissertation_audit_revision_20260831/main_metrics.csv) · [FID and KID](results/baseline_dissertation_analysis/distribution_summary.csv) · [Retrieval](results/baseline_dissertation_analysis/retrieval_summary.csv)
</details>

## Failure analysis

### Does the correct sketch matter?

I swapped the sketch for an unrelated drawing while keeping the prompt and seed fixed. Mean CLIP-I fell from **0.360 to 0.317** for ControlNet and from **0.365 to 0.340** for T2I-Adapter. After correcting for multiple comparisons, the ControlNet difference was statistically significant. The T2I-Adapter result fell just outside the 0.05 threshold (Holm-adjusted *p* = 0.052).

[Matched, shuffled and absent inputs](results/dissertation_audit_revision_20260831/figures/shuffled_cases.png) · [Scores](results/dissertation_audit_revision_20260831/gap_causal_summary.csv) · [Paired tests](results/dissertation_audit_revision_20260831/gap_tests.csv)

### What happens when the drawing is damaged or the caption is wrong?

I repeated the following tests with three seeds on 30 scenes. Each column reports mean CLIP-I against the original reference photograph. The deletion and distortion tests used the generic prompt. The two caption tests used the intact sketch.

| Controller | Original | Partial deletion | Distortion | Correct caption | Conflicting caption |
| --- | ---: | ---: | ---: | ---: | ---: |
| ControlNet | 0.356 | 0.279 | 0.282 | 0.587 | 0.259 |
| T2I-Adapter | 0.349 | 0.283 | 0.308 | 0.568 | 0.276 |

For both controllers, a conflicting caption reduced similarity more than either tested change to the drawing. This makes prompt conflict a useful stress test for systems that combine visual evidence with language.

[Three-seed results](results/dissertation_audit_revision_20260831/three_seed_summary.csv) · [Prompt comparison](results/dissertation_audit_revision_20260831/figures/prompt.png) · [Rendering sensitivity](results/dissertation_audit_revision_20260831/figures/nuisance.png)

### When does the drawing lose its shape?

SwiftSketch generated six versions of each source photograph at **32, 27, 22, 17, 12 and 8 strokes**. I passed those sketches through ControlNet and included the original human drawings as a comparison. The study produced **540 machine sketches and 3,420 generated images**.

| ControlNet input | Edge F1 at 32 strokes | Edge F1 at 8 strokes | Category agreement at 32 → 8 strokes |
| --- | ---: | ---: | ---: |
| Sketch only | 0.389 | 0.209 | 11.5% → 11.1% |
| Sketch + caption | 0.308 | 0.174 | 94.1% → 96.3% |

The category score comes from CLIP choosing among ten classes. Chance performance was 10%, so sketch-only recognition was already weak at 32 strokes. With captions, the model often recovered the category while changing the number, pose or arrangement of objects.

<img src="results/dissertation_audit_revision_20260831/figures/swift_examples.png" alt="SwiftSketch and ControlNet failure examples showing the reference, 32-stroke and eight-stroke sketches, and the effect of adding a caption" width="640">

[Full stroke-budget study](reports/swiftsketch_controlnet_failure_study_results.md) · [Metric curves](results/dissertation_audit_revision_20260831/figures/swift_metrics.png) · [ChairV2 and ShoeV2 transfer](results/dissertation_audit_revision_20260831/external_summary.csv)

## What I would test next

My ChairV2 experiments compared keeping the earliest, longest or randomly chosen strokes. I would extend that study by asking whether a short, distinctive detail can be worth more than a long contour. For example, at a fixed stroke budget, does keeping the bars of a chair back help preserve the chair style more than keeping another segment of the outline? I would measure both recognition of the chair style and agreement with its drawn geometry.

[Stroke retention results](results/dissertation_audit_revision_20260831/stroke_summary.csv) · [Analysis tables and figures](results/dissertation_audit_revision_20260831) · [Code, setup and result verification](EXPERIMENTS.md)
