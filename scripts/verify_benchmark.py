"""Recompute main benchmark means from saved predictions using only Python."""

import csv
import hashlib
import json
import math
import statistics
from collections import defaultdict
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results/dissertation_audit_revision_20260831"


def verify():
    manifest = json.loads((RESULTS / "analysis_manifest.json").read_text())
    checksums = dict(manifest["files"])
    checksums["geometry_manifest.json"] = manifest["geometry_manifest_sha256"]
    for name, expected in checksums.items():
        if hashlib.sha256((RESULTS / name).read_bytes()).hexdigest() != expected:
            raise ValueError(f"Checksum mismatch for {name}")

    groups = defaultdict(dict)
    with (RESULTS / "main_metrics.csv").open(newline="") as source:
        for row in csv.DictReader(source):
            group = row["method"], row["condition_mode"]
            key = row["sketch"], int(row["seed"])
            if key in groups[group] or row["status"] != "ok":
                raise ValueError(f"Duplicate or failed run for {group} {key}")
            groups[group][key] = row

    with (RESULTS / "main_aggregate.csv").open(newline="") as source:
        expected = {(r["method"], r["condition_mode"]): r for r in csv.DictReader(source)}
    if len(groups) != 8 or groups.keys() != expected.keys():
        raise ValueError("Expected four methods under both prompt conditions")
    sketches = {sketch for sketch, seed in next(iter(groups.values()))}
    keys = {(sketch, seed) for sketch in sketches for seed in (42, 142, 242)}
    print("Method / condition                  Edge F1  CLIP-I  LPIPS")
    for group, runs in sorted(groups.items()):
        if len(sketches) != 100 or runs.keys() != keys:
            raise ValueError(f"Unpaired sketches or seeds in {group}")
        means = []
        for metric in ("edge_f1", "clip_image_similarity", "lpips_vs_ground_truth"):
            mean = statistics.fmean(float(r[metric]) for r in runs.values())
            if not math.isclose(mean, float(expected[group][metric + "_mean"]), abs_tol=1e-8):
                raise ValueError(f"Mean mismatch for {group} {metric}")
            means.append(mean)
        print(f"{' / '.join(group):36}", "  ".join(f"{m:.4f}" for m in means))


if __name__ == "__main__":
    verify()
