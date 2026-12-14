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


def load_wide_questions(path: str | Path) -> pd.DataFrame:
    """Lit le CSV large (``question;tag1;...;tag5``, séparateur ``;``) : une ligne par Question.

    Mêmes colonnes que ``load_questions`` ; ``post_id`` vaut ``<nom du fichier>:<numéro de ligne>``.
    Les Tags vides sont ignorés, les Questions sans titre ou sans Tag sont retirées.
    """
    path = Path(path)
    df = pd.read_csv(path, sep=";", encoding="utf-8-sig", dtype=str, keep_default_na=False)
    tag_cols = [c for c in df.columns if c.lower().startswith("tag")]
    if "question" not in df.columns or not tag_cols:
        raise ValueError(f"{path} : colonnes attendues « question;tag1;tag2;... », trouvées {list(df.columns)}")
    tags = [list(dict.fromkeys(t.strip() for t in row if t.strip())) for row in df[tag_cols].itertuples(index=False)]
    out = pd.DataFrame({"post_id": [f"{path.stem}:{i}" for i in range(len(df))], "title": df["question"].str.strip(), "tags": tags})
    keep = (out["title"] != "") & (out["tags"].str.len() > 0)
    return out[keep].reset_index(drop=True)


def load_sources(sources: Sequence[dict], root: str | Path = ".") -> pd.DataFrame:
    """Charge et concatène plusieurs fichiers de Questions ; ajoute la colonne ``source`` (nom du fichier).

    Chaque source : ``{"path": ..., "format": "long" | "wide", "drop_last_question": bool}`` (le dernier
    champ ne vaut que pour le format long). Une Question dont le titre apparaît déjà dans une source
    précédente est retirée : elle ne doit pas pouvoir se retrouver à la fois en train et en test.
    """
    frames = []
    for src in sources:
        path = Path(root) / src["path"]
        fmt = src.get("format", "long")
        if fmt == "long":
            df = load_questions(path, drop_last_question=src.get("drop_last_question", True))
            df["post_id"] = path.stem + ":" + df["post_id"].astype(str)
        elif fmt == "wide":
            df = load_wide_questions(path)
        else:
            raise ValueError(f"format inconnu pour {path} : {fmt!r} (attendu : long ou wide)")
        frames.append(df.assign(source=path.name))
    questions = pd.concat(frames, ignore_index=True)
    return questions.drop_duplicates(subset="title", keep="first").reset_index(drop=True)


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
