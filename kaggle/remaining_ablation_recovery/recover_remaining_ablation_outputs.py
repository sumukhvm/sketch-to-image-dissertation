"""Repackage a completed Kaggle kernel's output into bounded verified archives."""

from __future__ import annotations

import json
import zipfile
from collections import Counter
from pathlib import Path


OUTPUT = Path("/kaggle/working/recovered_remaining_ablation")


def locate_run() -> Path:
    candidates = [path.parent for path in Path("/kaggle/input").rglob("complete.json")
                  if path.parent.name == "remaining_ablation_suite"]
    if len(candidates) != 1:
        raise RuntimeError(f"Expected one completed remaining-ablation run, found {candidates}")
    return candidates[0]


def archive_group(run: Path, method: str, family: str, metadata_paths: list[Path]) -> dict:
    target = OUTPUT / f"{method}__{family}.zip"
    file_count = 0
    with zipfile.ZipFile(target, "w", compression=zipfile.ZIP_STORED, allowZip64=True) as handle:
        for metadata_path in metadata_paths:
            case_dir = metadata_path.parent
            for name in ("metadata.json", "generated.png", "input_sketch.png", "condition_image.png"):
                source = case_dir / name
                if not source.exists():
                    raise FileNotFoundError(source)
                handle.write(source, source.relative_to(run))
                file_count += 1
    with zipfile.ZipFile(target) as handle:
        corrupt = handle.testzip()
        if corrupt:
            raise RuntimeError(f"Corrupt member in {target}: {corrupt}")
    return {"archive": target.name, "method": method, "family": family,
            "cases": len(metadata_paths), "files": file_count, "bytes": target.stat().st_size}


def main() -> None:
    run = locate_run()
    OUTPUT.mkdir(parents=True, exist_ok=True)
    records: dict[tuple[str, str], list[Path]] = {}
    errors = []
    for path in sorted(run.rglob("metadata.json")):
        metadata = json.loads(path.read_text())
        if metadata.get("status") != "ok":
            errors.append({"path": str(path.relative_to(run)), "error": metadata.get("error", "")})
            continue
        key = (str(metadata["method"]), str(metadata["family"]))
        records.setdefault(key, []).append(path)
    if errors:
        raise RuntimeError(f"Run contains {len(errors)} error records: {errors[:5]}")
    archives = [archive_group(run, method, family, paths)
                for (method, family), paths in sorted(records.items())]
    for name in ("complete.json", "frozen_config.json", "case_manifest.json"):
        source = run / name
        if source.exists():
            (OUTPUT / name).write_bytes(source.read_bytes())
    summary = {
        "status": "complete",
        "source": str(run),
        "total_cases": sum(item["cases"] for item in archives),
        "counts": {f"{method}/{family}": len(paths) for (method, family), paths in sorted(records.items())},
        "archives": archives,
        "total_archive_bytes": sum(item["bytes"] for item in archives),
    }
    (OUTPUT / "recovery_manifest.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
