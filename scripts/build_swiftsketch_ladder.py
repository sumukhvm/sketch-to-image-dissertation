#!/usr/bin/env python3
"""Create controlled stroke-prefix abstraction ladders from SwiftSketch SVGs."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from paper_reproductions.swiftsketch_adapter import build_abstraction_ladder


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, required=True, help="SwiftSketch SVG file or output directory")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--strokes", type=int, nargs="+", default=[32, 27, 22, 17, 12, 8])
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    sources = sorted(args.input.glob("*.svg")) if args.input.is_dir() else [args.input]
    if not sources:
        raise SystemExit(f"No SVG files found at {args.input}")
    for source in sources:
        manifest = build_abstraction_ladder(source, args.output / source.stem, args.strokes)
        print(f"{source.name}: {len(manifest['levels'])} levels -> {args.output / source.stem}")


if __name__ == "__main__":
    main()
