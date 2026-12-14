"""Tagging de Questions avec les Modèles exportés (``models/<auteur>_*``), pour la CLI et l'API."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Sequence

import joblib
import numpy as np

from tagging.decision import decide


class Predictor:
    """Les deux Modèles exportés et leurs seuils, décrits par le fichier de métadonnées écrit par ``export``.

    ``use_bert=False`` ne charge que TF-IDF (ni PyTorch ni BERT en mémoire) : ``predict`` renvoie alors
    ``"bert": None``. Sert au déploiement sur une machine à 512 Mo de RAM. Même effet si les métadonnées
    n'ont pas de section ``bert`` (export TF-IDF seul sur un corpus dont le Vocabulaire a changé).
    """

    def __init__(self, metadata_path: str | Path, device: str = "cpu", use_bert: bool = True):
        metadata_path = Path(metadata_path)
        meta = json.loads(metadata_path.read_text(encoding="utf-8"))
        root = metadata_path.parent
        self.vocabulary: list[str] = meta["vocabulary"]
        self.tfidf = joblib.load(root / meta["tfidf"]["file"])
        self.tfidf_threshold: float = meta["tfidf"]["threshold"]
        self.bert = None
        self.bert_threshold: float | None = meta["bert"]["threshold"] if "bert" in meta else None
        if use_bert and "bert" in meta:
            from tagging.bert_model import BertTagger  # importe PyTorch : seulement si BERT est servi

            self.bert = BertTagger.load(root / meta["bert"]["dir"], max_len=meta["bert"]["max_len"], device=device)

    def _to_tags(self, row: np.ndarray) -> list[str]:
        return [self.vocabulary[j] for j in np.flatnonzero(row)]

    def predict(self, questions: Sequence[str]) -> list[dict]:
        """Un dict par Question : ``{"question", "tfidf": [Tags], "bert": [Tags] ou None}``, dans l'ordre reçu."""
        questions = list(questions)
        if not questions:
            return []
        tfidf_pred = decide(self.tfidf.predict_proba(questions), self.tfidf_threshold)
        if self.bert is None:
            bert_tags = [None] * len(questions)
        else:
            bert_tags = [self._to_tags(b) for b in decide(self.bert.predict_proba(questions), self.bert_threshold)]
        return [
            {"question": q, "tfidf": self._to_tags(t), "bert": b}
            for q, t, b in zip(questions, tfidf_pred, bert_tags)
        ]
