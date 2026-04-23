"""Train ResNet18 binary classifier baseline."""

from __future__ import annotations

import argparse
import logging
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn
from torch.amp import GradScaler, autocast
from torch.utils.data import DataLoader
from tqdm import tqdm

from datasets.image_dataset import ImageManifestDataset, build_image_transforms
from evaluation.metrics import compute_binary_classification_metrics, save_confusion_matrix_plot
from models.cnn.resnet18_baseline import ResNet18BinaryClassifier
from utils.io import ensure_dir, load_yaml, save_json
from utils.logging_utils import setup_logging
from utils.seed import set_global_seed

LOGGER = logging.getLogger("train_cnn")


def _config_parser() -> argparse.Namespace:
    p = argparse.ArgumentParser(add_help=False)
    p.add_argument("--config", type=Path, default=None)
    return p.parse_known_args()[0]


def parse_args(config: dict[str, Any]) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Train ResNet18 CNN baseline.")
    p.add_argument("--config", type=Path, default=None)
    p.add_argument("--train-manifest", type=Path, default=Path(config.get("train_manifest", "data/splits/train_split.csv")))
    p.add_argument("--val-manifest", type=Path, default=Path(config.get("val_manifest", "data/splits/val_split.csv")))
    p.add_argument("--test-manifest", type=Path, default=Path(config.get("test_manifest", "data/splits/test_split.csv")))
    p.add_argument("--path-column", type=str, default=config.get("path_column", "path"))
    p.add_argument("--label-column", type=str, default=config.get("label_column", "label"))
    p.add_argument("--root-dir", type=Path, default=Path(config.get("root_dir", ".")))
    p.add_argument("--batch-size", type=int, default=int(config.get("batch_size", 32)))
    p.add_argument("--image-size", type=int, default=int(config.get("image_size", 224)))
    p.add_argument("--lr", type=float, default=float(config.get("lr", 3e-4)))
    p.add_argument("--epochs", type=int, default=int(config.get("epochs", 10)))
    p.add_argument("--weight-decay", type=float, default=float(config.get("weight_decay", 1e-4)))
    p.add_argument("--early-stopping-patience", type=int, default=int(config.get("early_stopping_patience", 3)))
    p.add_argument("--seed", type=int, default=int(config.get("seed", 42)))
    p.add_argument("--num-workers", type=int, default=int(config.get("num_workers", 2)))
    p.add_argument("--amp", action="store_true", default=bool(config.get("amp", False)))
    p.add_argument("--no-pretrained", action="store_true")
    p.add_argument("--output-dir", type=Path, default=Path(config.get("output_dir", "artifacts/cnn/baseline")))
    return p.parse_args()


def run_epoch(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
    optimizer: torch.optim.Optimizer | None = None,
    use_amp: bool = False,
    scaler: GradScaler | None = None,
) -> tuple[float, np.ndarray, np.ndarray]:
    train_mode = optimizer is not None
    model.train(train_mode)
    total_loss = 0.0
    y_true_all: list[np.ndarray] = []
    y_prob_all: list[np.ndarray] = []

    context = torch.enable_grad if train_mode else torch.no_grad
    with context():
        for images, labels, _ in tqdm(loader, leave=False):
            images = images.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)
            if train_mode:
                optimizer.zero_grad(set_to_none=True)
            with autocast(device_type=device.type, enabled=use_amp):
                logits = model(images)
                loss = criterion(logits, labels)
            if train_mode:
                assert scaler is not None
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()
            total_loss += float(loss.item()) * images.size(0)
            y_true_all.append(labels.detach().cpu().numpy())
            y_prob_all.append(torch.sigmoid(logits).detach().cpu().numpy())

    y_true = np.concatenate(y_true_all).astype(np.int64)
    y_prob = np.concatenate(y_prob_all)
    return total_loss / len(loader.dataset), y_true, y_prob


def main() -> None:
    setup_logging()
    cargs = _config_parser()
    config = load_yaml(cargs.config) if cargs.config else {}
    args = parse_args(config)
    set_global_seed(args.seed)
    out_dir = ensure_dir(args.output_dir)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = bool(args.amp and device.type == "cuda")

    train_ds = ImageManifestDataset(args.train_manifest, args.path_column, args.label_column, args.root_dir, build_image_transforms(args.image_size, "train"))
    val_ds = ImageManifestDataset(args.val_manifest, args.path_column, args.label_column, args.root_dir, build_image_transforms(args.image_size, "val"))
    test_ds = ImageManifestDataset(args.test_manifest, args.path_column, args.label_column, args.root_dir, build_image_transforms(args.image_size, "test"))

    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, num_workers=args.num_workers, pin_memory=device.type == "cuda")
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers, pin_memory=device.type == "cuda")
    test_loader = DataLoader(test_ds, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers, pin_memory=device.type == "cuda")

    model = ResNet18BinaryClassifier(pretrained=not args.no_pretrained).to(device)
    criterion = nn.BCEWithLogitsLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scaler = GradScaler(enabled=use_amp)

    best_val_loss = float("inf")
    best_epoch = -1
    patience = 0
    history: list[dict[str, Any]] = []
    best_ckpt = out_dir / "best_model.pt"

    for epoch in range(1, args.epochs + 1):
        train_loss, train_true, train_prob = run_epoch(model, train_loader, criterion, device, optimizer, use_amp, scaler)
        train_pred = (train_prob >= 0.5).astype(np.int64)
        train_metrics = compute_binary_classification_metrics(train_true, train_pred, train_prob)

        val_loss, val_true, val_prob = run_epoch(model, val_loader, criterion, device, None, use_amp, scaler)
        val_pred = (val_prob >= 0.5).astype(np.int64)
        val_metrics = compute_binary_classification_metrics(val_true, val_pred, val_prob)

        history.append({"epoch": epoch, "train_loss": train_loss, "val_loss": val_loss, "train_metrics": train_metrics, "val_metrics": val_metrics})
        LOGGER.info("Epoch %d/%d train_loss=%.4f val_loss=%.4f val_f1=%.4f", epoch, args.epochs, train_loss, val_loss, val_metrics["f1"])

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_epoch = epoch
            patience = 0
            torch.save({"model_state_dict": model.state_dict(), "epoch": epoch, "val_loss": val_loss, "args": vars(args)}, best_ckpt)
        else:
            patience += 1
        if patience >= args.early_stopping_patience:
            LOGGER.info("Early stopping triggered.")
            break

    ckpt = torch.load(best_ckpt, map_location=device)
    model.load_state_dict(ckpt["model_state_dict"])
    test_loss, test_true, test_prob = run_epoch(model, test_loader, criterion, device, None, use_amp, scaler)
    test_pred = (test_prob >= 0.5).astype(np.int64)
    test_metrics = compute_binary_classification_metrics(test_true, test_pred, test_prob)
    test_metrics["loss"] = test_loss

    save_json({"best_epoch": best_epoch, "best_val_loss": best_val_loss, "history": history, "test_metrics": test_metrics}, out_dir / "metrics.json")
    save_confusion_matrix_plot(np.array(test_metrics["confusion_matrix"]), out_dir / "test_confusion_matrix.png")
    LOGGER.info("Saved artifacts under %s", out_dir)


if __name__ == "__main__":
    main()

