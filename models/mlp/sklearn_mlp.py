"""Sklearn MLP baseline builder."""

from __future__ import annotations

from sklearn.neural_network import MLPClassifier


def build_mlp_classifier(
    hidden_layers: tuple[int, ...] = (128, 64),
    max_iter: int = 300,
    random_seed: int = 42,
) -> MLPClassifier:
    return MLPClassifier(
        hidden_layer_sizes=hidden_layers,
        activation="relu",
        solver="adam",
        max_iter=max_iter,
        random_state=random_seed,
        early_stopping=True,
        n_iter_no_change=15,
        validation_fraction=0.1,
    )

