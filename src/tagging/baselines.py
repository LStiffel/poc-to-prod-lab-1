"""Baselines : règles sans apprentissage qui servent de points de repère (pas des Modèles)."""

from __future__ import annotations

import re
from typing import Sequence

import numpy as np


class FrequencyBaseline:
    """Prédit toujours les ``n`` Tags les plus fréquents du jeu d'entraînement."""

    def __init__(self, n: int = 2):
        self.n = n

    def fit(self, questions: Sequence[str], Y: np.ndarray) -> "FrequencyBaseline":
        self.top_ = np.argsort(-Y.sum(axis=0), kind="stable")[: self.n]
        self.k_ = Y.shape[1]
        return self

    def predict(self, questions: Sequence[str]) -> np.ndarray:
        pred = np.zeros((len(questions), self.k_), dtype=np.int8)
        pred[:, self.top_] = 1
        return pred


class KeywordBaseline:
    """Prédit un Tag si son nom apparaît dans la Question ; sinon le Tag le plus fréquent.

    Insensible à la casse. Le nom doit être un « mot » : pas précédé d'une lettre/chiffre et pas
    suivi d'une lettre/chiffre ni de ``#`` / ``+`` (``c`` ne matche donc ni ``c#`` ni ``c++``,
    ``.net`` ne matche pas ``asp.net``). Les tirets d'un Tag peuvent aussi s'écrire en espaces
    (``ruby-on-rails`` ↔ « ruby on rails »).
    """

    def __init__(self, vocabulary: Sequence[str]):
        self.vocabulary = list(vocabulary)
        self.patterns = [self._pattern(t) for t in self.vocabulary]

    @staticmethod
    def _pattern(tag: str) -> re.Pattern:
        variants = {re.escape(tag), re.escape(tag).replace(r"\-", r"[\s\-]")}
        alternation = "|".join(sorted(variants))
        return re.compile(rf"(?<![a-z0-9])(?:{alternation})(?![a-z0-9#+])", re.IGNORECASE)

    def fit(self, questions: Sequence[str], Y: np.ndarray) -> "KeywordBaseline":
        self.most_frequent_ = int(np.argmax(Y.sum(axis=0)))
        return self

    def predict(self, questions: Sequence[str]) -> np.ndarray:
        pred = np.zeros((len(questions), len(self.vocabulary)), dtype=np.int8)
        for i, q in enumerate(questions):
            for j, pattern in enumerate(self.patterns):
                if pattern.search(q):
                    pred[i, j] = 1
            if pred[i].sum() == 0:
                pred[i, self.most_frequent_] = 1
        return pred
