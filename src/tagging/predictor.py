"""Tagging de Questions avec les Modèles exportés (``models/<auteur>_*``), pour la CLI et l'API."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Sequence

import joblib
import numpy as np

from tagging.decision import decide


class Predictor:
    """Les deux Modèles exportés et leurs seuils, décrits par le fichier de métadonnées écrit par ``export``."""

    def __init__(self, metadata_path: str | Path, device: str = "cpu"):
        from tagging.bert_model import BertTagger

        metadata_path = Path(metadata_path)
        meta = json.loads(metadata_path.read_text(encoding="utf-8"))
        root = metadata_path.parent
        self.vocabulary: list[str] = meta["vocabulary"]
        self.tfidf = joblib.load(root / meta["tfidf"]["file"])
        self.tfidf_threshold: float = meta["tfidf"]["threshold"]
        self.bert = BertTagger.load(root / meta["bert"]["dir"], max_len=meta["bert"]["max_len"], device=device)
        self.bert_threshold: float = meta["bert"]["threshold"]

    def _to_tags(self, row: np.ndarray) -> list[str]:
        return [self.vocabulary[j] for j in np.flatnonzero(row)]

    def predict(self, questions: Sequence[str]) -> list[dict]:
        """Un dict par Question : ``{"question", "tfidf": [Tags], "bert": [Tags]}``, dans l'ordre reçu."""
        questions = list(questions)
        if not questions:
            return []
        tfidf_pred = decide(self.tfidf.predict_proba(questions), self.tfidf_threshold)
        bert_pred = decide(self.bert.predict_proba(questions), self.bert_threshold)
        return [
            {"question": q, "tfidf": self._to_tags(t), "bert": self._to_tags(b)}
            for q, t, b in zip(questions, tfidf_pred, bert_pred)
        ]
