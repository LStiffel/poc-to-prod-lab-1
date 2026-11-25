"""Règle de décision commune : seuil global + « au moins un Tag »."""

from __future__ import annotations

import numpy as np
from sklearn.metrics import f1_score

DEFAULT_GRID = np.round(np.arange(0.01, 1.0, 0.01), 2)


def decide(proba: np.ndarray, threshold: float) -> np.ndarray:
    """Tagging binaire (n, k) : Tags de probabilité >= seuil ; si aucun, le Tag le plus probable."""
    proba = np.asarray(proba)
    pred = (proba >= threshold).astype(np.int8)
    empty = pred.sum(axis=1) == 0
    pred[empty, proba[empty].argmax(axis=1)] = 1
    return pred


def tune_threshold(proba: np.ndarray, Y: np.ndarray, grid: np.ndarray = DEFAULT_GRID) -> float:
    """Seuil global de ``grid`` qui maximise la micro-F1 (à appeler sur la validation uniquement)."""
    scores = [f1_score(Y, decide(proba, t), average="micro", zero_division=0) for t in grid]
    return float(grid[int(np.argmax(scores))])
