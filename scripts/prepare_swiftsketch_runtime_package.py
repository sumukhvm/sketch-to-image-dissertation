#!/usr/bin/env python3
"""Package the official SwiftSketch source and released checkpoints for Kaggle."""

from __future__ import annotations

import argparse
import json
import shutil
import zipfile
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUTPUT = ROOT / "results/kaggle/swiftsketch_runtime_upload"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    source = ROOT / "external/SwiftSketch"
    archive = args.output / "SwiftSketch.zip"
    with zipfile.ZipFile(archive, "w", compression=zipfile.ZIP_DEFLATED) as handle:
        for path in sorted(source.rglob("*")):
            if not path.is_file() or "__pycache__" in path.parts or path.suffix == ".pyc":
                continue
            handle.write(path, Path("SwiftSketch") / path.relative_to(source))

    checkpoint_root = ROOT / "results/paper_reproductions/swiftsketch_checkpoints"
    for relative in (
        "sketch-diffusion/args.json",
        "sketch-diffusion/model000450000.pt",
        "refinement-network/args.json",
        "refinement-network/model000430000.pt",
    ):
        source_path = checkpoint_root / relative
        if not source_path.exists():
            raise FileNotFoundError(source_path)
        destination = args.output / "checkpoints" / relative
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source_path, destination)

    metadata = {
        "title": "SwiftSketch Runtime and Released Checkpoints",
        "id": "sumukhvm2002/swiftsketch-runtime-checkpoints",
        "licenses": [{"name": "other"}],
        "isPrivate": True,
    }
    (args.output / "dataset-metadata.json").write_text(
        json.dumps(metadata, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps({
        "output": str(args.output),
        "archive_bytes": archive.stat().st_size,
        "checkpoint_files": 4,
    }, indent=2))


if __name__ == "__main__":
    main()
