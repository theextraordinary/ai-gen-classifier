"""Evaluate trained sklearn MLP baseline."""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from evaluation.metrics import compute_binary_classification_metrics, save_confusion_matrix_plot
from utils.io import ensure_dir, load_json, save_json
from utils.logging_utils import setup_logging

LOGGER = logging.getLogger("evaluate_mlp")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Evaluate MLP baseline.")
    p.add_argument("--model-path", type=Path, required=True)
    p.add_argument("--scaler-path", type=Path, required=True)
    p.add_argument("--csv-path", type=Path, required=True)
    p.add_argument("--label-column", type=str, default="label")
    p.add_argument("--metadata-path", type=Path, default=None)
    p.add_argument("--split-manifest", type=Path, default=None)
    p.add_argument("--split-name", choices=["train", "val", "test"], default=None)
    p.add_argument("--output-dir", type=Path, default=Path("artifacts/mlp/eval"))
    return p.parse_args()


def infer_feature_columns(frame: pd.DataFrame, label_column: str) -> list[str]:
    return [c for c in frame.select_dtypes(include=[np.number]).columns.tolist() if c != label_column]


def main() -> None:
    setup_logging()
    args = parse_args()
    out_dir = ensure_dir(args.output_dir)

    model = joblib.load(args.model_path)
    scaler = joblib.load(args.scaler_path)
    frame = pd.read_csv(args.csv_path)
    if args.label_column not in frame.columns:
        raise ValueError(f"Missing label column '{args.label_column}'.")

    if args.split_manifest is not None:
        if args.split_name is None:
            raise ValueError("--split-name is required when --split-manifest is provided.")
        split_df = pd.read_csv(args.split_manifest)
        if "sample_id" not in split_df.columns or "split" not in split_df.columns:
            raise ValueError("Split manifest must contain sample_id and split columns.")
        ids = split_df.loc[split_df["split"] == args.split_name, "sample_id"].to_numpy()
        frame = frame.loc[frame.index.isin(ids)].copy()

    if args.metadata_path is not None:
        meta = load_json(args.metadata_path)
        feature_cols = list(meta.get("feature_columns", [])) or infer_feature_columns(frame, args.label_column)
    else:
        feature_cols = infer_feature_columns(frame, args.label_column)

    missing = [c for c in feature_cols if c not in frame.columns]
    if missing:
        raise ValueError(f"Missing expected feature columns: {missing[:10]}")

    X = frame[feature_cols].to_numpy(dtype=np.float32)
    y = frame[args.label_column].to_numpy(dtype=np.int64)
    X_scaled = scaler.transform(X)
    pred = model.predict(X_scaled)
    prob = model.predict_proba(X_scaled)[:, 1] if hasattr(model, "predict_proba") else None

    metrics = compute_binary_classification_metrics(y, pred, prob)
    save_json(metrics, out_dir / "metrics.json")
    save_confusion_matrix_plot(np.array(metrics["confusion_matrix"]), out_dir / "confusion_matrix.png")
    LOGGER.info("Saved metrics at %s", out_dir / "metrics.json")


if __name__ == "__main__":
    main()

