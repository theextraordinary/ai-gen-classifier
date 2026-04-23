"""Train tabular MLP baseline."""

from __future__ import annotations

import argparse
import logging
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from datasets.tabular_dataset import load_tabular_csv
from evaluation.metrics import compute_binary_classification_metrics, save_confusion_matrix_plot
from models.mlp.sklearn_mlp import build_mlp_classifier
from utils.io import ensure_dir, load_yaml, save_json
from utils.logging_utils import setup_logging
from utils.seed import set_global_seed

LOGGER = logging.getLogger("train_mlp")


def _config_parser() -> argparse.Namespace:
    p = argparse.ArgumentParser(add_help=False)
    p.add_argument("--config", type=Path, default=None)
    return p.parse_known_args()[0]


def parse_args(config: dict[str, Any]) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Train sklearn MLP baseline.")
    p.add_argument("--config", type=Path, default=None)
    p.add_argument("--csv-path", type=Path, default=Path(config.get("csv_path", "dataset_features.csv")))
    p.add_argument("--label-column", type=str, default=config.get("label_column", "label"))
    p.add_argument("--drop-columns", nargs="*", default=config.get("drop_columns", []))
    p.add_argument("--seed", type=int, default=int(config.get("seed", 42)))
    p.add_argument("--test-size", type=float, default=float(config.get("test_size", 0.2)))
    p.add_argument("--val-size", type=float, default=float(config.get("val_size", 0.1)))
    p.add_argument("--hidden-layers", nargs="+", type=int, default=list(config.get("hidden_layers", [128, 64])))
    p.add_argument("--max-iter", type=int, default=int(config.get("max_iter", 300)))
    p.add_argument("--output-dir", type=Path, default=Path(config.get("output_dir", "artifacts/mlp/baseline")))
    return p.parse_args()


def main() -> None:
    setup_logging()
    cargs = _config_parser()
    config = load_yaml(cargs.config) if cargs.config else {}
    args = parse_args(config)
    set_global_seed(args.seed)

    out_dir = ensure_dir(args.output_dir)
    frame, X, y, feature_cols = load_tabular_csv(args.csv_path, args.label_column, args.drop_columns)
    indices = frame.index.to_numpy(dtype=np.int64)

    X_train_val, X_test, y_train_val, y_test, idx_train_val, idx_test = train_test_split(
        X, y, indices, test_size=args.test_size, random_state=args.seed, stratify=y
    )
    val_ratio = args.val_size / (1.0 - args.test_size)
    X_train, X_val, y_train, y_val, idx_train, idx_val = train_test_split(
        X_train_val, y_train_val, idx_train_val, test_size=val_ratio, random_state=args.seed, stratify=y_train_val
    )

    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train)
    X_val = scaler.transform(X_val)
    X_test = scaler.transform(X_test)

    model = build_mlp_classifier(tuple(args.hidden_layers), args.max_iter, args.seed)
    model.fit(X_train, y_train)

    val_pred = model.predict(X_val)
    test_pred = model.predict(X_test)
    val_prob = model.predict_proba(X_val)[:, 1] if hasattr(model, "predict_proba") else None
    test_prob = model.predict_proba(X_test)[:, 1] if hasattr(model, "predict_proba") else None
    val_metrics = compute_binary_classification_metrics(y_val, val_pred, val_prob)
    test_metrics = compute_binary_classification_metrics(y_test, test_pred, test_prob)

    joblib.dump(model, out_dir / "mlp_model.joblib")
    joblib.dump(scaler, out_dir / "scaler.joblib")
    split_df = pd.concat(
        [
            pd.DataFrame({"sample_id": idx_train, "label": y_train, "split": "train"}),
            pd.DataFrame({"sample_id": idx_val, "label": y_val, "split": "val"}),
            pd.DataFrame({"sample_id": idx_test, "label": y_test, "split": "test"}),
        ],
        ignore_index=True,
    )
    split_df.to_csv(out_dir / "split_manifest.csv", index=False)
    save_json(
        {
            "csv_path": str(args.csv_path),
            "label_column": args.label_column,
            "feature_columns": feature_cols,
            "seed": args.seed,
            "test_size": args.test_size,
            "val_size": args.val_size,
            "hidden_layers": list(args.hidden_layers),
            "max_iter": args.max_iter,
            "num_samples": len(frame),
            "num_features": len(feature_cols),
        },
        out_dir / "training_metadata.json",
    )
    save_json({"val": val_metrics, "test": test_metrics}, out_dir / "metrics.json")
    save_confusion_matrix_plot(np.array(test_metrics["confusion_matrix"]), out_dir / "test_confusion_matrix.png")

    LOGGER.info("MLP artifacts saved under %s", out_dir)


if __name__ == "__main__":
    main()

