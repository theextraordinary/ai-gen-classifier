"""CSV split manifest generator."""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from utils.io import ensure_dir, save_json
from utils.logging_utils import setup_logging
from utils.seed import set_global_seed

LOGGER = logging.getLogger("split_builder")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Build split manifests from CSV.")
    p.add_argument("--input-csv", type=Path, required=True)
    p.add_argument("--output-dir", type=Path, default=Path("data/splits"))
    p.add_argument("--mode", choices=["random", "unseen-generator", "robustness", "ood"], default="random")
    p.add_argument("--label-column", type=str, default="label")
    p.add_argument("--id-column", type=str, default="sample_id")
    p.add_argument("--group-column", type=str, default=None)
    p.add_argument("--generator-column", type=str, default="generator")
    p.add_argument("--source-column", type=str, default="source")
    p.add_argument("--category-column", type=str, default="category")
    p.add_argument("--test-size", type=float, default=0.2)
    p.add_argument("--val-size", type=float, default=0.1)
    p.add_argument("--seed", type=int, default=42)
    return p.parse_args()


def _resolve_group_column(args: argparse.Namespace, frame: pd.DataFrame) -> str | None:
    if args.group_column:
        return args.group_column if args.group_column in frame.columns else None
    if args.mode == "unseen-generator" and args.generator_column in frame.columns:
        return args.generator_column
    if args.mode == "robustness" and args.source_column in frame.columns:
        return args.source_column
    if args.mode == "ood" and args.category_column in frame.columns:
        return args.category_column
    return None


def _random_split(
    frame: pd.DataFrame,
    label_column: str,
    test_size: float,
    val_size: float,
    seed: int,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    train_val, test = train_test_split(
        frame,
        test_size=test_size,
        random_state=seed,
        stratify=frame[label_column],
    )
    val_ratio = val_size / (1.0 - test_size)
    train, val = train_test_split(
        train_val,
        test_size=val_ratio,
        random_state=seed,
        stratify=train_val[label_column],
    )
    return train.copy(), val.copy(), test.copy()


def _group_split(
    frame: pd.DataFrame,
    group_col: str,
    test_size: float,
    val_size: float,
    seed: int,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    work = frame.copy()
    work[group_col] = work[group_col].fillna("__MISSING__")
    groups = work[group_col].unique()
    if len(groups) < 3:
        raise ValueError(f"Need at least 3 unique groups in '{group_col}'.")

    rng = np.random.default_rng(seed)
    groups = rng.permutation(groups)
    n = len(groups)
    n_test = max(1, int(round(test_size * n)))
    n_val = max(1, int(round(val_size * n)))
    n_train = n - n_test - n_val
    if n_train < 1:
        raise ValueError("Split fractions leave no train groups.")

    test_groups = set(groups[:n_test])
    val_groups = set(groups[n_test : n_test + n_val])
    train_groups = set(groups[n_test + n_val :])
    train = work[work[group_col].isin(train_groups)].copy()
    val = work[work[group_col].isin(val_groups)].copy()
    test = work[work[group_col].isin(test_groups)].copy()
    return train, val, test


def _save_split_files(train: pd.DataFrame, val: pd.DataFrame, test: pd.DataFrame, out_dir: Path) -> dict[str, str]:
    train = train.copy()
    val = val.copy()
    test = test.copy()
    train["split"] = "train"
    val["split"] = "val"
    test["split"] = "test"

    train_path = out_dir / "train_split.csv"
    val_path = out_dir / "val_split.csv"
    test_path = out_dir / "test_split.csv"
    full_path = out_dir / "split_manifest_full.csv"

    train.to_csv(train_path, index=False)
    val.to_csv(val_path, index=False)
    test.to_csv(test_path, index=False)
    pd.concat([train, val, test], ignore_index=True).to_csv(full_path, index=False)
    return {
        "train": str(train_path),
        "val": str(val_path),
        "test": str(test_path),
        "full": str(full_path),
    }


def main() -> None:
    setup_logging()
    args = parse_args()
    set_global_seed(args.seed)

    frame = pd.read_csv(args.input_csv)
    if args.label_column not in frame.columns:
        raise ValueError(f"Missing label column '{args.label_column}'.")
    if args.id_column not in frame.columns:
        frame[args.id_column] = np.arange(len(frame), dtype=np.int64)

    out_dir = ensure_dir(args.output_dir)
    group_col = _resolve_group_column(args, frame)
    fallback_random = args.mode != "random" and group_col is None

    if args.mode == "random" or fallback_random:
        if fallback_random:
            LOGGER.warning("Missing metadata for '%s'; falling back to random split.", args.mode)
        train, val, test = _random_split(frame, args.label_column, args.test_size, args.val_size, args.seed)
        effective_mode = "random"
    else:
        train, val, test = _group_split(frame, group_col, args.test_size, args.val_size, args.seed)
        effective_mode = args.mode

    paths = _save_split_files(train, val, test, out_dir)
    payload = {
        "requested_mode": args.mode,
        "effective_mode": effective_mode,
        "group_column_used": group_col,
        "label_column": args.label_column,
        "seed": args.seed,
        "test_size": args.test_size,
        "val_size": args.val_size,
        "counts": {"train": len(train), "val": len(val), "test": len(test), "total": len(frame)},
        "paths": paths,
    }
    save_json(payload, out_dir / "split_metadata.json")
    LOGGER.info("Saved split metadata to %s", out_dir / "split_metadata.json")


if __name__ == "__main__":
    main()

