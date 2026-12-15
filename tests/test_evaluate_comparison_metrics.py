from __future__ import annotations

import importlib.util
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location(
    "evaluate_comparison_metrics", ROOT / "scripts" / "evaluate_comparison_metrics.py"
)
MODULE = importlib.util.module_from_spec(SPEC)
assert SPEC.loader is not None
SPEC.loader.exec_module(MODULE)


def test_ground_truth_root_rebases_stale_absolute_path(tmp_path):
    photos = tmp_path / "photos"
    photos.mkdir()
    photo = photos / "raw-chair-id.png"
    photo.write_bytes(b"photo")
    manifest = tmp_path / "manifest.json"
    manifest.write_text(
        json.dumps({
            "items": [{
                "stem": "chair_001",
                "photo": "/kaggle/working/old-run/photo/ChairV2_001_raw-chair-id_1.png",
                "photo_id": "raw-chair-id",
            }]
        }),
        encoding="utf-8",
    )

    mapping = MODULE.load_ground_truth_map([manifest], [photos])

    assert mapping == {"chair_001": photo}
