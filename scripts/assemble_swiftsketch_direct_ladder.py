#!/usr/bin/env python3
"""Assemble independently generated SwiftSketch stroke budgets into ladders."""

from __future__ import annotations

import argparse
import json
import shutil
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from paper_reproductions.swiftsketch_adapter import ordered_paths, render_svg_preview


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--raw-root", type=Path, required=True, help="Directory containing raw_08, raw_12, ...")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--samples", nargs="+", default=["angel", "camel", "chair", "crab", "horse", "ice_cream", "rabbit"])
    parser.add_argument("--source-images", type=Path, required=True)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    level_dirs = sorted(args.raw_root.glob("raw_*"))
    counts = sorted({int(path.name.rsplit("_", 1)[1]) for path in level_dirs}, reverse=True)
    if not counts:
        raise SystemExit(f"No raw stroke-budget directories found under {args.raw_root}")
    maximum = max(counts)
    for sample in args.samples:
        rows = []
        for count in counts:
            source_svg = args.raw_root / f"raw_{count:02d}" / f"{sample}.svg"
            if not source_svg.exists():
                raise FileNotFoundError(source_svg)
            actual = len(ordered_paths(ET.parse(source_svg).getroot()))
            if actual != count:
                raise ValueError(f"{source_svg} contains {actual} paths, expected {count}")
            svg_output = (args.output / sample / "svg" / f"strokes_{count:02d}.svg").resolve()
            png_output = (args.output / sample / "png" / f"strokes_{count:02d}.png").resolve()
            svg_output.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(source_svg, svg_output)
            render_svg_preview(svg_output, png_output)
            rows.append({
                "stroke_count": count,
                "retained_fraction": count / maximum,
                "svg": str(svg_output),
                "png": str(png_output),
            })
        manifest = {
            "method": "SwiftSketch direct variable-length diffusion",
            "source_image": str((args.source_images / f"{sample}.png").resolve()),
            "seed": 20,
            "total_strokes": maximum,
            "level_semantics": "Each level is independently sampled at the requested sequence length; no SVG truncation.",
            "levels": rows,
        }
        output = args.output / sample / "manifest.json"
        output.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
        print(f"{sample}: {counts}")


if __name__ == "__main__":
    main()
