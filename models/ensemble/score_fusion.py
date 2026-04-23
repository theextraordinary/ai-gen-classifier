"""Score fusion helpers for future ensembles."""

from __future__ import annotations

import numpy as np


def weighted_average_probabilities(probabilities: list[np.ndarray], weights: list[float] | None = None) -> np.ndarray:
    if not probabilities:
        raise ValueError("No probability arrays provided.")
    shape = probabilities[0].shape
    for p in probabilities:
        if p.shape != shape:
            raise ValueError("All arrays must share shape.")
    if weights is None:
        weights = [1.0] * len(probabilities)
    if len(weights) != len(probabilities):
        raise ValueError("weights length mismatch.")
    w = np.asarray(weights, dtype=np.float64)
    w = w / w.sum()
    return np.average(np.stack(probabilities, axis=0), axis=0, weights=w)

