"""Chargement, nettoyage, Vocabulaire de Tags et découpage des Questions."""

from __future__ import annotations

from collections import Counter
from pathlib import Path
from typing import Sequence

import numpy as np
import pandas as pd


def load_questions(path: str | Path, drop_last_question: bool = True) -> pd.DataFrame:
    """Lit le CSV long (une ligne par couple Question/Tag) et renvoie une ligne par Question.

    Colonnes renvoyées : ``post_id``, ``title``, ``tags`` (liste, sans doublon, ordre d'apparition).
    - les lignes sans ``tag_name`` sont retirées ;
    - ``drop_last_question`` retire la dernière Question du fichier : le CSV est coupé à
      10 000 lignes, ses Tags sont donc potentiellement incomplets.
    """
    df = pd.read_csv(path, usecols=["post_id", "tag_name", "title"])
    last_post_id = df["post_id"].iloc[-1]
    df = df.dropna(subset=["tag_name"])
    df = df[df["tag_name"].str.strip() != ""]
    if drop_last_question:
        df = df[df["post_id"] != last_post_id]

    grouped = df.groupby("post_id", sort=False).agg(
        title=("title", "first"),
        tags=("tag_name", lambda s: list(dict.fromkeys(s))),
    )
    return grouped.reset_index()


def build_vocabulary(tags: Sequence[Sequence[str]], k: int) -> list[str]:
    """Les ``k`` Tags les plus fréquents (ordre : fréquence décroissante, puis alphabétique)."""
    counts = Counter(t for ts in tags for t in ts)
    ranked = sorted(counts.items(), key=lambda kv: (-kv[1], kv[0]))
    return [t for t, _ in ranked[:k]]


def encode_tags(questions: pd.DataFrame, vocabulary: Sequence[str]) -> tuple[pd.DataFrame, np.ndarray]:
    """Encode les Tags de référence en matrice binaire (n, len(vocabulary)).

    Les Tags inconnus sont ignorés ; les Questions sans aucun Tag connu sont retirées.
    """
    index = {t: i for i, t in enumerate(vocabulary)}
    Y = np.zeros((len(questions), len(vocabulary)), dtype=np.int8)
    for row, tags in enumerate(questions["tags"]):
        for t in tags:
            if t in index:
                Y[row, index[t]] = 1
    keep = Y.sum(axis=1) > 0
    return questions[keep].reset_index(drop=True), Y[keep]


def split_questions(
    Y: np.ndarray, ratios: tuple[float, float, float], seed: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Découpage train/validation/test stratifié multi-label (iterative stratification).

    Renvoie trois tableaux d'indices de lignes de ``Y``, disjoints et couvrant tout ``Y``.
    """
    from iterstrat.ml_stratifiers import MultilabelStratifiedShuffleSplit

    train_r, val_r, test_r = ratios
    if not np.isclose(train_r + val_r + test_r, 1.0):
        raise ValueError(f"Les ratios doivent sommer à 1 : {ratios}")

    all_idx = np.arange(len(Y))
    first = MultilabelStratifiedShuffleSplit(n_splits=1, test_size=val_r + test_r, random_state=seed)
    train_idx, rest_idx = next(first.split(all_idx, Y))

    second = MultilabelStratifiedShuffleSplit(
        n_splits=1, test_size=test_r / (val_r + test_r), random_state=seed
    )
    val_pos, test_pos = next(second.split(rest_idx, Y[rest_idx]))
    return np.sort(train_idx), np.sort(rest_idx[val_pos]), np.sort(rest_idx[test_pos])
