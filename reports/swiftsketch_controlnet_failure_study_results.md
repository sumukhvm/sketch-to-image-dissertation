# SwiftSketch-ControlNet Abstraction Failure Study

## Aim

This experiment investigates where a standard sketch-conditioned ControlNet begins to fail as structural information is progressively removed. SwiftSketch is used to generate controlled sketch abstractions at six stroke budgets. Each abstraction is then passed through the same ControlNet pipeline under sketch-only and sketch-plus-text conditions. The experiment isolates the effect of abstraction because the diffusion noise is paired across stroke budgets.

## Experimental Design

The held-out source set contains 30 FS-COCO examples from ten categories: aircraft, giraffe, kite, zebra, horse, clock, train, bird, dog and elephant. Three examples per category were selected to represent low, middle and high source-sketch abstraction ranks.

SwiftSketch generated each source at 32, 27, 22, 17, 12 and 8 strokes using three independent seeds. This produced 540 machine-generated sketches. ControlNet Scribble with Stable Diffusion v1.5 generated images using three diffusion seeds under two conditions:

- **Sketch-only:** a category-neutral prompt, `a high quality photorealistic image`.
- **Sketch + text:** the FS-COCO caption followed by a photorealistic quality suffix.

The original human sketches were also evaluated under both conditions. In total, 3,420 ControlNet images were generated:

\[
2\text{ conditions}\times30\text{ sources}\times
(1\text{ human}+3\text{ SwiftSketch seeds}\times6\text{ budgets})
\times3\text{ diffusion seeds}=3420.
\]

The ControlNet checkpoint, base diffusion model, inference steps, guidance scale and conditioning scale were held fixed. For each source and diffusion seed, the same diffusion noise was reused across stroke budgets. Consequently, differences within a paired ladder are attributable primarily to the changed sketch representation.

## Metrics and Statistical Analysis

The following automatic metrics were calculated for every output:

- **Edge F1:** agreement between sketch strokes and generated-image edges; higher is better.
- **Chamfer distance:** spatial distance between sketch strokes and generated edges; lower is better.
- **CLIP-I:** semantic similarity between the generated image and paired reference photograph; higher is better.
- **CLIP-T:** alignment between the generated image and evaluation caption; higher is better.
- **Category accuracy:** whether CLIP selected the correct class among the ten study categories.
- **LPIPS:** perceptual distance from the reference photograph; lower is better.

For each source, results were first averaged over SwiftSketch and diffusion seeds to avoid treating repeated generations as independent samples. Every reduced budget was then compared with the paired 32-stroke result. Mean effects and 95% source-level bootstrap confidence intervals were calculated using 5,000 bootstrap samples. One-sided Wilcoxon signed-rank tests were corrected within each metric family using the Holm procedure.

Persistent failure onset is defined as the highest reduced stroke budget from which that metric is significantly worse than the 32-stroke reference at every lower budget. A missing onset means that this strict pattern was not established; it does not prove that the method is successful.

## Aggregate Results

| Condition | Source | Strokes | Edge F1 | Chamfer | CLIP-I | CLIP-T | Category accuracy | LPIPS |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Sketch-only | Human | - | 0.525 | 13.88 | 0.353 | 0.178 | 28.9% | 0.868 |
| Sketch-only | SwiftSketch | 32 | 0.389 | 30.26 | 0.280 | 0.130 | 11.5% | 0.873 |
| Sketch-only | SwiftSketch | 22 | 0.348 | 32.24 | 0.274 | 0.129 | 10.4% | 0.879 |
| Sketch-only | SwiftSketch | 8 | 0.209 | 40.73 | 0.262 | 0.123 | 11.1% | 0.887 |
| Sketch + text | Human | - | 0.526 | 13.33 | 0.597 | 0.320 | 91.1% | 0.820 |
| Sketch + text | SwiftSketch | 32 | 0.308 | 37.22 | 0.573 | 0.319 | 94.1% | 0.804 |
| Sketch + text | SwiftSketch | 22 | 0.275 | 37.42 | 0.567 | 0.317 | 94.4% | 0.807 |
| Sketch + text | SwiftSketch | 8 | 0.174 | 42.19 | 0.569 | 0.318 | 96.3% | 0.815 |

![Metric response across stroke budgets](../results/swiftsketch_controlnet_failure_study/metric_ladder.png)

## Persistent Failure Onsets

| Condition | Metric | Onset | Interpretation |
|---|---|---:|---|
| Sketch-only | Edge F1 | 22 | Structural edge agreement degrades persistently from 22 strokes. |
| Sketch-only | Chamfer | 22 | Spatial displacement from the sketch degrades persistently from 22 strokes. |
| Sketch-only | LPIPS | 22 | Reference-photo perceptual similarity degrades persistently from 22 strokes. |
| Sketch-only | CLIP-I | 8 | A significant semantic-reference drop is established only at 8 strokes. |
| Sketch-only | CLIP-T | None | No corrected persistent degradation pattern is established. |
| Sketch-only | Category accuracy | None | Accuracy is already near the ten-class chance level, leaving little further decline to detect. |
| Sketch + text | Edge F1 | 27 | Even a small stroke reduction significantly reduces edge faithfulness. |
| Sketch + text | Chamfer | 17 | Spatial mismatch becomes persistently worse from 17 strokes. |
| Sketch + text | CLIP-I, CLIP-T, category, LPIPS | None | Text-conditioned semantic measures remain statistically stable across budgets. |

For sketch-only generation, Edge F1 falls from 0.389 at 32 strokes to 0.209 at 8 strokes, a relative reduction of approximately 46%. Chamfer distance increases from 30.26 to 40.73 pixels, approximately 35% worse. CLIP-I falls by approximately 6%, with the corrected paired test becoming significant at 8 strokes. These results show that geometry deteriorates earlier and more consistently than global semantic similarity.

Sketch-only category accuracy is 11.5% at 32 strokes and 11.1% at 8 strokes. Since random performance among ten balanced categories is 10%, the absence of a significant category-accuracy decline must not be interpreted as robustness. Instead, the category-neutral ControlNet pipeline fails to recover reliable object identity even from the least abstract SwiftSketch condition.

With text, category accuracy remains between approximately 94% and 97%, and CLIP-T remains almost unchanged. However, Edge F1 still falls by approximately 43% from 32 to 8 strokes. Text therefore supplies semantic identity but does not prevent loss of spatial faithfulness. In this setting, a semantically correct image can still be a poor reconstruction of the sketch.

## Qualitative Failure Cases

The figure below shows the three sources with the largest average sketch-only CLIP-I decline from 32 to 8 strokes. The SwiftSketch seed and diffusion seed are fixed within each row.

![Qualitative abstraction failure ladder](../results/swiftsketch_controlnet_failure_study/qualitative_failure_ladder.png)

The examples demonstrate three recurring behaviours:

1. **Class substitution under sketch-only conditioning.** Coarse animal or object outlines are mapped to visually plausible but incorrect categories. For example, zebra geometry produces bird-like or horse-like imagery.
2. **Background and texture prior dominance.** When strokes become sparse, Stable Diffusion fills the image using familiar photographic compositions that are weakly related to the condition.
3. **Semantic rescue without geometric rescue.** The caption restores the intended category at eight strokes, but the output may still differ in object count, pose, scale, viewpoint and local structure.

## Main Inference

The experiment identifies a precise ControlNet limitation: it can enforce visible lines, but it does not reliably infer which semantic structure those lines represent when the sketch is abstract and text is absent. Reducing stroke information produces a gradual, statistically supported loss of spatial correspondence. Caption conditioning can mask this failure in semantic metrics because the diffusion model can recover the class from language while paying less attention to sketch geometry.

This separates two different research problems:

- **Semantic ambiguity:** determining what object an abstract sketch represents.
- **Spatial uncertainty:** determining which sparse strokes should constrain the generated image and how strongly.

A promising future direction is therefore not simply to increase ControlNet strength. It is to introduce an abstraction-aware conditioning representation that estimates semantic identity and spatial confidence separately, then balances them during diffusion. Evaluation should continue to report both semantic and structural metrics because either family alone gives an incomplete conclusion.

## Limitations

The experiment uses 30 held-out sources across ten categories, which is suitable for a controlled diagnostic study but not a dataset-wide benchmark. SwiftSketch abstractions are generated from reference photographs rather than by progressively deleting strokes from each human FS-COCO sketch. The abstraction ladder therefore measures downstream response to SwiftSketch's learned photo-to-sketch representation. Category accuracy is a closed-set CLIP diagnostic rather than a trained classifier. Finally, Stable Diffusion v1.5 and one ControlNet Scribble checkpoint are studied; conclusions should be presented as evidence about this evaluated pipeline rather than every possible ControlNet implementation.

## Reproducibility Artifacts

- Raw archive: `results/kaggle/swiftsketch_controlnet_study_v5/swiftsketch_controlnet_study.zip`
- Extracted generations: `results/kaggle/swiftsketch_controlnet_study_v5/extracted/`
- Per-output metrics: `results/kaggle/swiftsketch_controlnet_evaluation/swiftsketch_controlnet_evaluation/per_output_metrics.csv`
- Aggregated metrics: `results/kaggle/swiftsketch_controlnet_evaluation/swiftsketch_controlnet_evaluation/summary_by_budget.csv`
- Statistical tests: `results/kaggle/swiftsketch_controlnet_evaluation/swiftsketch_controlnet_evaluation/paired_effects_from_32.csv`
- Failure onsets: `results/kaggle/swiftsketch_controlnet_evaluation/swiftsketch_controlnet_evaluation/persistent_failure_onsets.json`
- Figure-generation script: `scripts/plot_swiftsketch_controlnet_results.py`
