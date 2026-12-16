"""Compute clean FID/KID for sufficiently large paired experiment groups.

Unlike per-image metrics, distribution metrics are computed separately for each
seed.  The script refuses undersized groups by default instead of publishing an
unstable FID from a handful of examples.
"""

import argparse
import csv
import json
import shutil
import tempfile
from pathlib import Path


def load_ground_truth(manifest_path):
    manifest_path = Path(manifest_path).resolve()
    data = json.loads(manifest_path.read_text(encoding="utf-8"))
    result = {}
    for item in data.get("items", []):
        path = Path(item.get("photo", ""))
        if not path.is_absolute():
            path = Path.cwd() / path
        if path.exists():
            result[str(item.get("stem"))] = path
    return result


def discover(runs_dir):
    rows = []
    for metadata_path in sorted(Path(runs_dir).rglob("metadata.json")):
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        generated = metadata_path.parent / "generated.png"
        if metadata.get("status") == "ok" and generated.exists():
            rows.append((metadata, generated))
    return rows


def write_csv(path, rows):
    if not rows:
        return
    with Path(path).open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description="Clean FID/KID for dissertation runs")
    parser.add_argument("--runs-dir", required=True)
    parser.add_argument("--dataset-manifest", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--min-samples", type=int, default=50)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()

    try:
        from cleanfid import fid
    except ImportError as exc:
        raise RuntimeError("Install clean-fid to compute FID/KID: pip install clean-fid") from exc

    ground_truth = load_ground_truth(args.dataset_manifest)
    groups = {}
    for metadata, generated in discover(args.runs_dir):
        key = (metadata["method"], metadata["condition_mode"], metadata.get("seed", ""))
        groups.setdefault(key, []).append((metadata["sketch_name"], generated))

    output = Path(args.output_dir)
    output.mkdir(parents=True, exist_ok=True)
    records = []
    for (method, condition, seed), items in sorted(groups.items()):
        paired = [(stem, generated, ground_truth[stem]) for stem, generated in items if stem in ground_truth]
        record = {
            "method": method,
            "condition_mode": condition,
            "seed": seed,
            "n": len(paired),
            "fid_i_clean": "",
            "kid_i_clean": "",
            "status": "ok",
            "note": "",
        }
        if len(paired) < args.min_samples:
            record["status"] = "insufficient_n"
            record["note"] = f"requires at least {args.min_samples} paired samples"
            records.append(record)
            continue
        with tempfile.TemporaryDirectory(prefix="benchmark_fid_", dir=output) as temporary:
            temporary = Path(temporary)
            generated_dir = temporary / "generated"
            reference_dir = temporary / "reference"
            generated_dir.mkdir()
            reference_dir.mkdir()
            for index, (stem, generated, reference) in enumerate(paired):
                shutil.copyfile(generated, generated_dir / f"{index:05d}_{stem}.png")
                shutil.copyfile(reference, reference_dir / f"{index:05d}_{stem}.png")
            record["fid_i_clean"] = float(fid.compute_fid(
                str(generated_dir), str(reference_dir), mode="clean", device=args.device, num_workers=0
            ))
            record["kid_i_clean"] = float(fid.compute_kid(
                str(generated_dir), str(reference_dir), mode="clean", device=args.device, num_workers=0
            ))
        records.append(record)

    write_csv(output / "distribution_metrics.csv", records)
    (output / "distribution_metrics.json").write_text(json.dumps(records, indent=2), encoding="utf-8")
    print(f"Distribution metrics: {output / 'distribution_metrics.csv'}")


if __name__ == "__main__":
    main()
