"""Combine external FG-SBIR subset manifests with portable local paths."""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", action="append", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    prompts, items = {}, []
    for path in args.input:
        manifest = json.loads(path.read_text())
        base = path.parent
        prompts.update(manifest["prompts"])
        for item in manifest["items"]:
            copied = dict(item)
            copied["sketch"] = str((base / "sketches" / f"{item['stem']}.png").resolve())
            copied["photo"] = str((base / "photos" / f"{item['stem']}.png").resolve())
            items.append(copied)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps({"datasets": [str(p) for p in args.input], "prompts": prompts, "items": items}, indent=2))
    print(f"Wrote {len(items)} paired items to {args.output}")


if __name__ == "__main__":
    main()
