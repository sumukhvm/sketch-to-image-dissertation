"""Apply the manually approved FS-COCO-10 quality replacements."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
from PIL import Image


REPLACEMENTS = {
    4414: "R_kite_04",
    87: "R_zebra_02",
    5171: "R_horse_04",
    3938: "R_clock_04",
    42: "R_train_02",
    9715: "R_bird_01",
    8680: "R_bird_02",
    9849: "R_bird_06",
    1631: "R_bird_07",
    7230: "R_elephant_01",
    8043: "R_dog_03",
}

REASONS = {
    4414: "category mismatch",
    87: "caption refers to zebra crossing rather than zebra animal",
    5171: "strong repeated watermark",
    3938: "visible watermark",
    42: "visible watermark",
    9715: "visible watermark",
    8680: "decorative border and watermark",
    9849: "sign rather than visible birds",
    1631: "composited fantasy image",
    7230: "strong watermark",
    8043: "meme text overlay",
}


def digest(image: Image.Image) -> str:
    return hashlib.sha256(np.asarray(image).tobytes()).hexdigest()


def main() -> None:
    root = Path("data/fscoco10_seed2026")
    candidates_path = Path("results/fscoco10_quality_screen/replacements/replacement_candidates.json")
    candidates = {item["candidate_id"]: item for item in json.loads(candidates_path.read_text())}
    used_new_indices = set()
    log = []
    for split in ("train", "validation", "test"):
        path = root / split / "prompt_map.json"
        manifest = json.loads(path.read_text())
        changed = False
        for position, item in enumerate(manifest["items"]):
            old_index = int(item["dataset_index"])
            if old_index not in REPLACEMENTS:
                continue
            candidate = candidates[REPLACEMENTS[old_index]]
            assert candidate["category"] == item["category"]
            new_index = int(candidate["dataset_index"])
            assert new_index not in used_new_indices
            used_new_indices.add(new_index)
            old_sketch, old_photo = Path(item["sketch"]), Path(item["photo"])
            new_stem = f"fscoco10_{item['category']}_{new_index:05d}"
            new_sketch = root / split / "sketches" / f"{new_stem}.png"
            new_photo = root / split / "photos" / f"{new_stem}.png"
            sketch = Image.open(candidate["sketch"]).convert("RGB")
            photo = Image.open(candidate["photo"]).convert("RGB")
            sketch.save(new_sketch, optimize=True); photo.save(new_photo, optimize=True)
            caption = candidate["caption"]
            prompt = f"{caption}, photorealistic, high quality photography"
            replacement = {
                **item,
                "stem": new_stem,
                "dataset_index": new_index,
                "caption": caption,
                "prompt": prompt,
                "ink_coverage": float(np.mean(np.asarray(sketch.convert("L")) < 235)),
                "sketch": str(new_sketch),
                "photo": str(new_photo),
                "sketch_sha256": digest(sketch),
                "photo_sha256": digest(photo),
                "quality_screen_replacement": True,
                "replaced_dataset_index": old_index,
                "replacement_reason": REASONS[old_index],
            }
            manifest["items"][position] = replacement
            manifest["prompts"].pop(item["stem"])
            manifest["prompts"][new_stem] = prompt
            old_sketch.unlink(missing_ok=True); old_photo.unlink(missing_ok=True)
            log.append({"split": split, "category": item["category"], "old_dataset_index": old_index,
                        "new_dataset_index": new_index, "old_stem": item["stem"], "new_stem": new_stem,
                        "reason": REASONS[old_index], "candidate_id": REPLACEMENTS[old_index]})
            changed = True
        if changed:
            path.write_text(json.dumps(manifest, indent=2))
    if len(log) != len(REPLACEMENTS):
        raise RuntimeError(f"Expected {len(REPLACEMENTS)} replacements, applied {len(log)}")
    (root / "quality_replacement_log.json").write_text(json.dumps(log, indent=2))
    summary_path = root / "dataset_manifest.json"
    summary = json.loads(summary_path.read_text())
    summary["quality_screen"] = {
        "status": "complete",
        "automatic_screen": "CLIP category agreement, blur/exposure, and border component heuristics",
        "manual_review_candidates": 120,
        "replacements": len(log),
        "policy": "replace only unambiguous category mismatch, text overlay, strong watermark, compositing, or unusable image",
        "replacement_log": str(root / "quality_replacement_log.json"),
    }
    summary_path.write_text(json.dumps(summary, indent=2))
    print(json.dumps({"status": "complete", "replacements": len(log)}, indent=2))


if __name__ == "__main__":
    main()
