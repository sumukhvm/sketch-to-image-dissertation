"""Re-evaluate saved outputs without loading or running a generative model."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
from pathlib import Path
import time

import cv2
import numpy as np
import pandas as pd
from PIL import Image
import scipy
import skimage

from evaluate_rap_metrics import edge_alignment_metrics
from sketch_geometry import METRIC_VERSION, edge_ssim, infer_polarity

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "results/dissertation_audit_revision_20260831"
SOURCES = {
    "main": "results/baseline_dissertation_analysis/per_image_metrics_with_abstraction.csv",
    "gap_abstraction": "results/kaggle/fscoco10_gap_abstraction_t4_download/metrics/per_image_metrics.csv",
    "gap_causal": "results/kaggle/fscoco10_gap_causal_t4_download/metrics_causal/per_image_metrics.csv",
    "gap_calibration": "results/kaggle/fscoco10_gap_causal_t4_download/metrics_calibration/per_image_metrics.csv",
    "gap_transfer": "results/fscoco10_baseline_ablations_download/strength_metrics/per_image_metrics.csv",
    "rq_primary": "results/research_question_experiments/metrics_primary/per_image_metrics.csv",
    "rq_conflict": "results/research_question_experiments/metrics_conflicting_prompt/per_image_metrics.csv",
    "rq_remaining": "results/research_question_experiments/metrics_remaining_ablation/per_image_metrics.csv",
    "rq_external": "results/research_question_experiments/metrics_external/per_image_metrics.csv",
}


def evaluate(job):
    row, expected_polarity = job
    cv2.setNumThreads(1)
    generated_path = Path(row["image_path"])
    if not generated_path.is_absolute():
        generated_path = ROOT / generated_path
    target_path = generated_path.parent / "input_sketch.png"
    with Image.open(target_path) as handle:
        sketch = handle.convert("RGB")
    with Image.open(generated_path) as handle:
        generated = handle.convert("RGB")
    if infer_polarity(sketch) != expected_polarity:
        raise ValueError(f"Unexpected target polarity in {target_path}")
    metrics = edge_alignment_metrics(sketch, generated, polarity=expected_polarity)
    metrics["edge_ssim"] = edge_ssim(sketch, generated, polarity=expected_polarity)
    for key, value in metrics.items():
        row[f"legacy_{key}"] = row.get(key, np.nan)
        row[key] = value
    row["metric_version"] = METRIC_VERSION
    row["target_polarity"] = expected_polarity
    row["image_path"] = str(generated_path)
    row["target_path"] = str(target_path)
    return row


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--suite", choices=list(SOURCES), action="append")
    args = parser.parse_args()
    OUTPUT.mkdir(parents=True, exist_ok=True)
    manifest_path = OUTPUT / "geometry_manifest.json"
    manifest = json.loads(manifest_path.read_text()) if manifest_path.exists() else {}
    manifest.update(metric_version=METRIC_VERSION, versions={
        "opencv": cv2.__version__, "numpy": np.__version__,
        "scipy": scipy.__version__, "skimage": skimage.__version__},
        inference_performed=False, workers=args.workers)
    manifest.setdefault("suites", {})
    script_hash = hashlib.sha256(b"".join(
        (ROOT / "scripts" / name).read_bytes() for name in
        ["recompute_audit_geometry.py", "sketch_geometry.py", "evaluate_rap_metrics.py"])).hexdigest()
    for suite in args.suite or SOURCES:
        source = ROOT / SOURCES[suite]
        source_hash = hashlib.sha256(source.read_bytes()).hexdigest()
        out = OUTPUT / f"{suite}_metrics.csv"
        previous = manifest["suites"].get(suite, {})
        if out.exists() and previous.get("script_sha256") == script_hash and previous.get("source_sha256") == source_hash:
            print(f"{suite}: verified existing recomputation", flush=True)
            continue
        frame = pd.read_csv(source)
        if not (frame.status == "ok").all():
            raise ValueError(f"Source contains failed generations: {suite}")
        rows = frame.to_dict("records")
        polarity = "dark_on_light" if suite == "main" else "light_on_dark"
        started = time.time()
        corrected = []
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            for index, result in enumerate(pool.map(evaluate, ((r, polarity) for r in rows), chunksize=8), 1):
                corrected.append(result)
                if index % 200 == 0 or index == len(rows):
                    print(f"{suite} {index}/{len(rows)} elapsed={time.time()-started:.1f}s", flush=True)
        result = pd.DataFrame(corrected)
        result.to_csv(out, index=False)
        manifest["suites"][suite] = {
            "source": str(source), "source_sha256": source_hash, "script_sha256": script_hash,
            "output": str(out), "rows": len(result), "sketches": int(result.sketch.nunique()),
            "target_polarity": polarity, "nonfinite_chamfer": int((~np.isfinite(result.chamfer_px)).sum()),
            "mean_edge_f1_change": float((result.edge_f1 - result.legacy_edge_f1).mean()),
            "elapsed_seconds": time.time() - started,
        }
        manifest_path.write_text(json.dumps(manifest, indent=2))
    print(json.dumps(manifest, indent=2), flush=True)


if __name__ == "__main__":
    main()
