"""Run robustness suite on a CNN checkpoint."""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader
from torchvision import transforms
from tqdm import tqdm

from datasets.image_dataset import ImageManifestDataset
from evaluation.metrics import compute_binary_classification_metrics
from evaluation.robustness import get_perturbation
from models.cnn.resnet18_baseline import ResNet18BinaryClassifier
from utils.io import ensure_dir, save_json
from utils.logging_utils import setup_logging

LOGGER = logging.getLogger("robustness_suite")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Run robustness perturbation suite.")
    p.add_argument("--checkpoint-path", type=Path, required=True)
    p.add_argument("--manifest", type=Path, required=True)
    p.add_argument("--path-column", type=str, default="path")
    p.add_argument("--label-column", type=str, default="label")
    p.add_argument("--root-dir", type=Path, default=Path("."))
    p.add_argument("--image-size", type=int, default=224)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--num-workers", type=int, default=2)
    p.add_argument("--perturbations", nargs="+", default=["jpeg", "resize_down_up", "gaussian_blur", "center_crop", "random_crop", "screenshot_like"])
    p.add_argument("--output-dir", type=Path, default=Path("artifacts/cnn/robustness"))
    return p.parse_args()


def eval_loader(model: torch.nn.Module, loader: DataLoader, device: torch.device) -> dict[str, float | list[list[int]] | None]:
    model.eval()
    y_true_all: list[np.ndarray] = []
    y_prob_all: list[np.ndarray] = []
    with torch.no_grad():
        for images, labels, _ in tqdm(loader, leave=False):
            logits = model(images.to(device, non_blocking=True))
            y_true_all.append(labels.numpy())
            y_prob_all.append(torch.sigmoid(logits).cpu().numpy())
    y_true = np.concatenate(y_true_all).astype(np.int64)
    y_prob = np.concatenate(y_prob_all)
    y_pred = (y_prob >= 0.5).astype(np.int64)
    return compute_binary_classification_metrics(y_true, y_pred, y_prob)


def main() -> None:
    setup_logging()
    args = parse_args()
    out_dir = ensure_dir(args.output_dir)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    ckpt = torch.load(args.checkpoint_path, map_location=device)
    model = ResNet18BinaryClassifier(pretrained=False).to(device)
    model.load_state_dict(ckpt["model_state_dict"])

    results: dict[str, dict[str, float | list[list[int]] | None]] = {}
    for name in args.perturbations:
        perturb = get_perturbation(name)
        transform = transforms.Compose(
            [
                transforms.Lambda(perturb),
                transforms.Resize(int(args.image_size * 1.15)),
                transforms.CenterCrop(args.image_size),
                transforms.ToTensor(),
            ]
        )
        ds = ImageManifestDataset(
            manifest_csv=args.manifest,
            path_column=args.path_column,
            label_column=args.label_column,
            root_dir=args.root_dir,
            transform=transform,
        )
        loader = DataLoader(ds, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers, pin_memory=device.type == "cuda")
        results[name] = eval_loader(model, loader, device)
        LOGGER.info("%s -> %s", name, results[name])

    save_json(results, out_dir / "robustness_metrics.json")
    LOGGER.info("Saved robustness suite metrics.")


if __name__ == "__main__":
    main()

