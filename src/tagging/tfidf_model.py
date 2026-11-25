"""Modèle 1 : TF-IDF + Régression Logistique One-vs-Rest."""

from __future__ import annotations

from pathlib import Path
from typing import Sequence

import joblib
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.multiclass import OneVsRestClassifier
from sklearn.pipeline import FeatureUnion, Pipeline


class TfidfTagger:
    def __init__(
        self,
        word_ngrams: tuple[int, int] = (1, 1),
        use_char_ngrams: bool = False,
        char_ngram_range: tuple[int, int] = (2, 5),
        C: float = 1.0,
    ):
        self.params = {
            "word_ngrams": tuple(word_ngrams),
            "use_char_ngrams": bool(use_char_ngrams),
            "char_ngram_range": tuple(char_ngram_range),
            "C": float(C),
        }
        features = [
            (
                "word",
                TfidfVectorizer(
                    ngram_range=tuple(word_ngrams),
                    lowercase=True,
                    # garde les tokens comme « c# », « c++ », « .net », « asp.net »
                    token_pattern=r"(?u)[\w.#+]*\w[\w#+]*|[\w.]*[#+]+",
                    sublinear_tf=True,
                ),
            )
        ]
        if use_char_ngrams:
            features.append(
                ("char", TfidfVectorizer(analyzer="char_wb", ngram_range=tuple(char_ngram_range), sublinear_tf=True))
            )
        self.pipeline = Pipeline(
            [
                ("features", FeatureUnion(features)),
                ("clf", OneVsRestClassifier(LogisticRegression(C=C, max_iter=2000, solver="liblinear"))),
            ]
        )

    def fit(self, questions: Sequence[str], Y: np.ndarray) -> "TfidfTagger":
        self.pipeline.fit(list(questions), Y)
        return self

    def predict_proba(self, questions: Sequence[str]) -> np.ndarray:
        return self.pipeline.predict_proba(list(questions))

    def save(self, path: str | Path) -> None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(self, path)

    @staticmethod
    def load(path: str | Path) -> "TfidfTagger":
        return joblib.load(path)
