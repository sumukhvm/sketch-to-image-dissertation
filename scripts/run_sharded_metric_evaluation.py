"""Run comparison metrics in bounded processes and merge only a complete run."""

from __future__ import annotations

import argparse
import csv
import json
import subprocess
import sys
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--runs-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--dataset-manifest", action="append", required=True)
    parser.add_argument("--prompt-map", action="append", required=True)
    parser.add_argument("--shard-count", type=int, default=100)
    parser.add_argument("--expected-rows", type=int, required=True)
    parser.add_argument("--device", choices=("cpu", "mps"), default="cpu")
    args = parser.parse_args()

    shards = args.output_dir / "shards"
    shards.mkdir(parents=True, exist_ok=True)
    evaluator = Path(__file__).with_name("evaluate_comparison_metrics.py")
    for index in range(args.shard_count):
        destination = shards / f"shard_{index:03d}"
        csv_path = destination / "per_image_metrics.csv"
        if csv_path.exists() and csv_path.stat().st_size:
            print(f"shard {index + 1}/{args.shard_count}: existing", flush=True)
            continue
        command = [sys.executable, str(evaluator), "--runs-dir", str(args.runs_dir),
                   "--output-dir", str(destination), "--device", args.device,
                   "--shard-count", str(args.shard_count), "--shard-index", str(index),
                   "--bootstrap-samples", "10", "--skip-grid"]
        for path in args.dataset_manifest:
            command.extend(["--dataset-manifest", path])
        for path in args.prompt_map:
            command.extend(["--prompt-map", path])
        subprocess.run(command, check=True)
        print(f"shard {index + 1}/{args.shard_count}: complete", flush=True)

    rows = []
    for csv_path in sorted(shards.glob("shard_*/per_image_metrics.csv")):
        with csv_path.open(newline="", encoding="utf-8") as handle:
            rows.extend(csv.DictReader(handle))
    identities = {(row["image_path"], row["method"], row.get("seed", "")) for row in rows}
    if len(rows) != args.expected_rows or len(identities) != args.expected_rows:
        raise RuntimeError(f"Expected {args.expected_rows} unique rows, got {len(rows)} rows and {len(identities)} identities")
    output = args.output_dir / "per_image_metrics.csv"
    with output.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    (args.output_dir / "sharded_evaluation_manifest.json").write_text(json.dumps({
        "status": "complete", "rows": len(rows), "unique_rows": len(identities),
        "shard_count": args.shard_count, "device": args.device,
    }, indent=2), encoding="utf-8")
    print(json.dumps({"status": "complete", "rows": len(rows), "output": str(output)}, indent=2))


if __name__ == "__main__":
    main()
