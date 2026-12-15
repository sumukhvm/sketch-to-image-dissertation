#!/usr/bin/env python3
"""Train the SketchAA graph encoder for category-level recognition."""

from __future__ import annotations

import argparse
import csv
import json
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from paper_reproductions.sketchaa import SketchAAGraphEncoder


IMAGENET_MEAN = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
IMAGENET_STD = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)


class SketchAAArrayDataset(Dataset):
    def __init__(self, path: Path):
        data = np.load(path)
        self.images = data["images"]
        self.points = data["points"]
        self.point_masks = data["point_masks"]
        self.labels = data["labels"]

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, index: int):
        image = torch.from_numpy(self.images[index]).float().div(255.0).unsqueeze(0).repeat(3, 1, 1)
        image = (image - IMAGENET_MEAN) / IMAGENET_STD
        points = torch.from_numpy(self.points[index][self.point_masks[index]]).float()
        return image, points, int(self.labels[index])


def collate(batch):
    images, points, labels = zip(*batch)
    return torch.stack(images), list(points), torch.tensor(labels, dtype=torch.long)


class RecognitionModel(nn.Module):
    def __init__(self, encoder: SketchAAGraphEncoder, feature_dim: int, classes: int):
        super().__init__()
        self.encoder = encoder
        self.classifier = nn.Linear(feature_dim, classes)

    def forward(self, images, points):
        return self.classifier(self.encoder(images, points))


def tiny_backbone(feature_dim: int = 64) -> nn.Module:
    return nn.Sequential(
        nn.Conv2d(3, 32, 5, stride=2, padding=2), nn.ReLU(),
        nn.Conv2d(32, feature_dim, 3, stride=2, padding=1), nn.ReLU(),
        nn.Conv2d(feature_dim, feature_dim, 3, stride=2, padding=1), nn.ReLU(),
    )


def choose_device(requested: str) -> torch.device:
    if requested != "auto":
        return torch.device(requested)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--backbone", choices=["resnet50", "tiny"], default="resnet50")
    parser.add_argument("--levels", type=int, default=2)
    parser.add_argument("--gcn-layers", type=int, default=2)
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--seed", type=int, default=2026)
    return parser.parse_args()


@torch.no_grad()
def evaluate(model, loader, device):
    model.eval()
    loss_sum = 0.0
    correct = 0
    total = 0
    for images, points, labels in loader:
        images, labels = images.to(device), labels.to(device)
        points = [item.to(device) for item in points]
        logits = model(images, points)
        loss_sum += nn.functional.cross_entropy(logits, labels, reduction="sum").item()
        correct += int((logits.argmax(dim=1) == labels).sum())
        total += len(labels)
    return {"loss": loss_sum / max(total, 1), "accuracy": correct / max(total, 1)}


def main() -> None:
    args = parse_args()
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = choose_device(args.device)
    manifest = json.loads((args.data / "manifest.json").read_text(encoding="utf-8"))
    classes = len(manifest["categories"])
    if args.backbone == "tiny":
        feature_dim = 64
        encoder = SketchAAGraphEncoder(
            levels=args.levels,
            gcn_layers=args.gcn_layers,
            feature_extractor=tiny_backbone(feature_dim),
            feature_dim=feature_dim,
            imagenet_pretrained=False,
        )
    else:
        feature_dim = 2048
        encoder = SketchAAGraphEncoder(levels=args.levels, gcn_layers=args.gcn_layers)
    model = RecognitionModel(encoder, feature_dim, classes).to(device)

    loaders = {
        split: DataLoader(
            SketchAAArrayDataset(args.data / f"{split}.npz"),
            batch_size=args.batch_size,
            shuffle=split == "train",
            num_workers=args.workers,
            collate_fn=collate,
        )
        for split in ("train", "validation", "test")
    }
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    args.output.mkdir(parents=True, exist_ok=True)
    history = []
    best_accuracy = -1.0
    started = time.time()

    for epoch in range(1, args.epochs + 1):
        learning_rate = 1e-3 if epoch <= 5 else 1e-4
        for group in optimizer.param_groups:
            group["lr"] = learning_rate
        model.train()
        running_loss = 0.0
        seen = 0
        for images, points, labels in loaders["train"]:
            images, labels = images.to(device), labels.to(device)
            points = [item.to(device) for item in points]
            optimizer.zero_grad(set_to_none=True)
            logits = model(images, points)
            loss = nn.functional.cross_entropy(logits, labels)
            loss.backward()
            optimizer.step()
            running_loss += float(loss.item()) * len(labels)
            seen += len(labels)
        validation = evaluate(model, loaders["validation"], device)
        row = {
            "epoch": epoch,
            "train_loss": running_loss / max(seen, 1),
            "validation_loss": validation["loss"],
            "validation_accuracy": validation["accuracy"],
            "learning_rate": learning_rate,
            "elapsed_seconds": time.time() - started,
        }
        history.append(row)
        print(json.dumps(row))
        checkpoint = {
            "model": model.state_dict(),
            "categories": manifest["categories"],
            "backbone": args.backbone,
            "feature_dim": feature_dim,
            "levels": args.levels,
            "gcn_layers": args.gcn_layers,
            "epoch": epoch,
            "validation_accuracy": validation["accuracy"],
        }
        torch.save(checkpoint, args.output / "last.pt")
        if validation["accuracy"] > best_accuracy:
            best_accuracy = validation["accuracy"]
            torch.save(checkpoint, args.output / "best.pt")

    best_checkpoint = torch.load(args.output / "best.pt", map_location=device, weights_only=False)
    model.load_state_dict(best_checkpoint["model"])
    test = evaluate(model, loaders["test"], device)
    with (args.output / "history.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(history[0]))
        writer.writeheader()
        writer.writerows(history)
    (args.output / "result.json").write_text(json.dumps({
        "status": "complete",
        "device": str(device),
        "backbone": args.backbone,
        "best_validation_accuracy": best_accuracy,
        "evaluated_checkpoint_epoch": int(best_checkpoint["epoch"]),
        "test": test,
        "paper_faithful_settings": args.backbone == "resnet50" and args.levels == 2 and args.epochs == 10,
    }, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"test": test, "best_validation_accuracy": best_accuracy}))


if __name__ == "__main__":
    main()
