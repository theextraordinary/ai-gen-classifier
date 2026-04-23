"""Tabular dataset helpers."""

from __future__ import annotations

from pathlib import Path
from typing import Sequence

import numpy as np
import pandas as pd


def load_tabular_csv(
    csv_path: str | Path,
    label_column: str = "label",
    drop_columns: Sequence[str] | None = None,
) -> tuple[pd.DataFrame, np.ndarray, np.ndarray, list[str]]:
    frame = pd.read_csv(csv_path)
    if label_column not in frame.columns:
        raise ValueError(f"Missing label column '{label_column}'.")

    excluded = set(drop_columns or [])
    excluded.add(label_column)
    feature_frame = frame.drop(columns=[c for c in excluded if c in frame.columns], errors="ignore")
    feature_frame = feature_frame.select_dtypes(include=[np.number])
    if feature_frame.empty:
        raise ValueError("No numeric feature columns available.")

    feature_cols = feature_frame.columns.tolist()
    X = feature_frame.to_numpy(dtype=np.float32)
    y = frame[label_column].to_numpy(dtype=np.int64)
    return frame, X, y, feature_cols

