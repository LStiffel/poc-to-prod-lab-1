"""Métriques, latence d'inférence et sauvegarde des résultats."""

from __future__ import annotations

import json
import time
from datetime import datetime
from pathlib import Path
from typing import Callable, Sequence

import numpy as np
from sklearn.metrics import f1_score


def tagging_metrics(Y: np.ndarray, pred: np.ndarray, vocabulary: Sequence[str]) -> dict:
    """micro-F1 (métrique principale), macro-F1 et F1 par Tag."""
    per_tag = f1_score(Y, pred, average=None, zero_division=0)
    return {
        "micro_f1": float(f1_score(Y, pred, average="micro", zero_division=0)),
        "macro_f1": float(f1_score(Y, pred, average="macro", zero_division=0)),
        "per_tag_f1": {t: float(f) for t, f in zip(vocabulary, per_tag)},
    }


def measure_latency_ms(
    predict: Callable[[list[str]], np.ndarray], questions: Sequence[str], repeats: int = 1, warmup: int = 3
) -> float:
    """Latence médiane (ms) d'une prédiction sur **une** Question à la fois, comme en service."""
    questions = list(questions)
    for q in questions[:warmup]:
        predict([q])
    timings = []
    for _ in range(repeats):
        for q in questions:
            start = time.perf_counter()
            predict([q])
            timings.append((time.perf_counter() - start) * 1000)
    return float(np.median(timings))


def save_results(results: dict, results_dir: str | Path, name: str) -> Path:
    """Écrit ``results`` dans ``results_dir/<horodatage>_<name>.json`` et renvoie le chemin."""
    out_dir = Path(results_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"{datetime.now():%Y%m%d-%H%M%S}_{name}.json"
    path.write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")
    return path
