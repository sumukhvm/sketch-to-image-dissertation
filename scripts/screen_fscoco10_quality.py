"""Rank FS-COCO-10 photographs for focused manual quality review."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont


def visual_metrics(path: Path) -> dict:
    rgb = np.asarray(Image.open(path).convert("RGB"), dtype=np.uint8)
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    blur = float(cv2.Laplacian(gray, cv2.CV_64F).var())
    mean = float(gray.mean())
    clipped = float(np.mean((gray < 8) | (gray > 247)))
    edges = cv2.Canny(gray, 80, 180)
    height, width = gray.shape
    band = np.zeros_like(edges)
    band[: height // 4] = edges[: height // 4]
    band[3 * height // 4 :] = edges[3 * height // 4 :]
    components, _, stats, _ = cv2.connectedComponentsWithStats((band > 0).astype(np.uint8), 8)
    character_like = 0
    for x, y, w, h, area in stats[1:]:
        if 3 <= w <= width * 0.22 and 5 <= h <= height * 0.12 and 4 <= area <= width * height * 0.01:
            character_like += 1
    return {"blur": blur, "mean_luminance": mean, "clipped_fraction": clipped,
            "border_character_components": character_like}


class CategoryScorer:
    def __init__(self, categories: list[str], device: str):
        import open_clip
        self.device = device
        self.model, _, self.preprocess = open_clip.create_model_and_transforms(
            "ViT-B-32", pretrained="laion2b_s34b_b79k", device=device
        )
        self.model.eval()
        tokenizer = open_clip.get_tokenizer("ViT-B-32")
        prompts = [f"a photograph containing a {category}" for category in categories]
        with torch.no_grad():
            text = self.model.encode_text(tokenizer(prompts).to(device))
            self.text = text / text.norm(dim=-1, keepdim=True)
        self.categories = categories

    @torch.no_grad()
    def score(self, image: Image.Image, category: str) -> tuple[float, float, str]:
        tensor = self.preprocess(image.convert("RGB")).unsqueeze(0).to(self.device)
        feature = self.model.encode_image(tensor)
        feature = feature / feature.norm(dim=-1, keepdim=True)
        similarities = (feature @ self.text.T)[0].float().cpu().numpy()
        target = self.categories.index(category)
        best = int(np.argmax(similarities))
        return float(similarities[target]), float(similarities[target] - similarities[best]), self.categories[best]


def contact_sheet(rows: list[dict], output: Path, title: str, columns: int = 5) -> None:
    panel, label_height = 220, 74
    rows_count = int(np.ceil(len(rows) / columns))
    canvas = Image.new("RGB", (columns * panel, 50 + rows_count * (panel + label_height)), "white")
    draw = ImageDraw.Draw(canvas); font = ImageFont.load_default(size=16)
    draw.text((canvas.width // 2, 16), title, fill="black", font=ImageFont.load_default(size=22), anchor="ma")
    for index, row in enumerate(rows):
        x = (index % columns) * panel; y = 50 + (index // columns) * (panel + label_height)
        image = Image.open(row["photo"]).convert("RGB"); image.thumbnail((panel, panel))
        canvas.paste(image, (x + (panel - image.width) // 2, y + (panel - image.height) // 2))
        label = f"{row['review_id']} {row['category']} {row['split']}\nCLIP {row['category_clip']:.3f}; text {row['border_character_components']}\n{row['caption'][:28]}"
        draw.multiline_text((x + 5, y + panel + 4), label, fill="black", font=font, spacing=2)
    canvas.save(output)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=Path("data/fscoco10_seed2026"))
    parser.add_argument("--output", type=Path, default=Path("results/fscoco10_quality_screen"))
    parser.add_argument("--device", choices=("cpu", "mps"), default="cpu")
    args = parser.parse_args(); args.output.mkdir(parents=True, exist_ok=True)
    summary = json.loads((args.root / "dataset_manifest.json").read_text())
    scorer = CategoryScorer(summary["categories"], args.device)
    records = []
    for split in ("train", "validation", "test"):
        manifest = json.loads((args.root / split / "prompt_map.json").read_text())
        for item in manifest["items"]:
            metrics = visual_metrics(Path(item["photo"]))
            score, margin, best = scorer.score(Image.open(item["photo"]), item["category"])
            records.append({**item, **metrics, "category_clip": score, "category_margin": margin,
                            "best_clip_category": best})
    clips = np.asarray([row["category_clip"] for row in records])
    blurs = np.log1p([row["blur"] for row in records])
    chars = np.asarray([row["border_character_components"] for row in records], dtype=float)
    clip_bad = (np.median(clips) - clips) / max(np.std(clips), 1e-6)
    blur_bad = (np.median(blurs) - blurs) / max(np.std(blurs), 1e-6)
    char_bad = (chars - np.median(chars)) / max(np.std(chars), 1e-6)
    for index, (row, a, b, c) in enumerate(zip(records, clip_bad, blur_bad, char_bad), 1):
        row["review_score"] = float(0.55 * a + 0.20 * b + 0.25 * c)
        row["review_id"] = f"Q{index:04d}"
    ranked = sorted(records, key=lambda row: row["review_score"], reverse=True)
    fields = list(ranked[0])
    with (args.output / "quality_scores.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields); writer.writeheader(); writer.writerows(ranked)
    (args.output / "quality_scores.json").write_text(json.dumps(ranked, indent=2))
    for page in range(4):
        subset = ranked[page * 30:(page + 1) * 30]
        contact_sheet(subset, args.output / f"flagged_page_{page + 1}.png", f"FS-COCO-10 quality candidates {page * 30 + 1}-{(page + 1) * 30}")
    print(json.dumps({"status": "complete", "scored": len(records), "review_candidates": 120}, indent=2))


if __name__ == "__main__":
    main()
