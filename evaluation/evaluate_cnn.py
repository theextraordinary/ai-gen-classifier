"""Evaluate trained CNN checkpoint."""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader
from tqdm import tqdm

from datasets.image_dataset import ImageManifestDataset, build_image_transforms
from evaluation.metrics import compute_binary_classification_metrics, save_confusion_matrix_plot
from models.cnn.resnet18_baseline import ResNet18BinaryClassifier
from utils.io import ensure_dir, save_json
from utils.logging_utils import setup_logging

LOGGER = logging.getLogger("evaluate_cnn")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Evaluate CNN baseline.")
    p.add_argument("--checkpoint-path", type=Path, required=True)
    p.add_argument("--manifest", type=Path, required=True)
    p.add_argument("--path-column", type=str, default="path")
    p.add_argument("--label-column", type=str, default="label")
    p.add_argument("--root-dir", type=Path, default=Path("."))
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--image-size", type=int, default=None)
    p.add_argument("--num-workers", type=int, default=2)
    p.add_argument("--output-dir", type=Path, default=Path("artifacts/cnn/eval"))
    return p.parse_args()


def main() -> None:
    setup_logging()
    args = parse_args()
    out_dir = ensure_dir(args.output_dir)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    ckpt = torch.load(args.checkpoint_path, map_location=device)
    saved_args = ckpt.get("args", {})
    image_size = args.image_size or int(saved_args.get("image_size", 224))

    ds = ImageManifestDataset(
        manifest_csv=args.manifest,
        path_column=args.path_column,
        label_column=args.label_column,
        root_dir=args.root_dir,
        transform=build_image_transforms(image_size, split="test"),
    )
    loader = DataLoader(ds, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers, pin_memory=device.type == "cuda")

    model = ResNet18BinaryClassifier(pretrained=False).to(device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()

    criterion = nn.BCEWithLogitsLoss()
    total_loss = 0.0
    y_true_all: list[np.ndarray] = []
    y_prob_all: list[np.ndarray] = []

    with torch.no_grad():
        for images, labels, _ in tqdm(loader, leave=False):
            images = images.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)
            logits = model(images)
            loss = criterion(logits, labels)
            total_loss += float(loss.item()) * images.size(0)
            y_true_all.append(labels.cpu().numpy())
            y_prob_all.append(torch.sigmoid(logits).cpu().numpy())

    y_true = np.concatenate(y_true_all).astype(np.int64)
    y_prob = np.concatenate(y_prob_all)
    y_pred = (y_prob >= 0.5).astype(np.int64)
    metrics = compute_binary_classification_metrics(y_true, y_pred, y_prob)
    metrics["loss"] = total_loss / len(ds)

    save_json(metrics, out_dir / "metrics.json")
    save_confusion_matrix_plot(np.array(metrics["confusion_matrix"]), out_dir / "confusion_matrix.png")
    LOGGER.info("Saved metrics at %s", out_dir / "metrics.json")


if __name__ == "__main__":
    main()

