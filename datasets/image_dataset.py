"""Image dataset from CSV manifest."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import pandas as pd
import torch
from PIL import Image, ImageFile
from torch.utils.data import Dataset
from torchvision import transforms

ImageFile.LOAD_TRUNCATED_IMAGES = True
LOGGER = logging.getLogger("image_dataset")


def build_image_transforms(image_size: int, split: str = "train") -> transforms.Compose:
    if split == "train":
        return transforms.Compose(
            [
                transforms.RandomResizedCrop(image_size, scale=(0.8, 1.0)),
                transforms.RandomHorizontalFlip(p=0.5),
                transforms.ToTensor(),
            ]
        )
    return transforms.Compose(
        [
            transforms.Resize(int(image_size * 1.15)),
            transforms.CenterCrop(image_size),
            transforms.ToTensor(),
        ]
    )


class ImageManifestDataset(Dataset):
    def __init__(
        self,
        manifest_csv: str | Path,
        path_column: str = "path",
        label_column: str = "label",
        root_dir: str | Path | None = None,
        transform: transforms.Compose | None = None,
        strict: bool = False,
        fallback_size: int = 224,
    ) -> None:
        self.manifest_path = Path(manifest_csv)
        self.frame = pd.read_csv(self.manifest_path)
        self.path_column = path_column
        self.label_column = label_column
        self.root_dir = Path(root_dir) if root_dir else None
        self.transform = transform or transforms.ToTensor()
        self.strict = strict
        self.fallback_size = fallback_size

        if self.path_column not in self.frame.columns:
            raise ValueError(f"Missing path column '{self.path_column}'.")
        if self.label_column not in self.frame.columns:
            raise ValueError(f"Missing label column '{self.label_column}'.")

    def __len__(self) -> int:
        return len(self.frame)

    def _resolve_path(self, value: str) -> Path:
        p = Path(value)
        if p.is_absolute():
            return p
        if self.root_dir is not None:
            return self.root_dir / p
        return (self.manifest_path.parent / p).resolve()

    def _read_image(self, path: Path) -> Image.Image:
        try:
            with Image.open(path) as img:
                return img.convert("RGB")
        except Exception as exc:
            if self.strict:
                raise RuntimeError(f"Could not read image: {path}") from exc
            LOGGER.warning("Unreadable image '%s'. Using blank fallback.", path)
            return Image.new("RGB", (self.fallback_size, self.fallback_size), (0, 0, 0))

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor, dict[str, Any]]:
        row = self.frame.iloc[idx]
        image_path = self._resolve_path(str(row[self.path_column]))
        image = self._read_image(image_path)
        x = self.transform(image)
        y = torch.tensor(float(int(row[self.label_column])), dtype=torch.float32)
        meta = {"path": str(image_path), "index": int(idx)}
        return x, y, meta

