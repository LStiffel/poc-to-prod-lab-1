"""Tagging de Questions avec les Modèles exportés (``models/<auteur>_*``), pour la CLI, l'API et l'app Streamlit."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Sequence

import joblib
import numpy as np
import yaml

from tagging.decision import select

ROOT = Path(__file__).resolve().parents[2]
MODELS = ("tfidf", "bert")


def default_metadata_path() -> Path:
    """``models/<auteur>_metadata.json`` d'après ``configs/config.yaml``, ou la variable ``TAGGING_METADATA``."""
    if "TAGGING_METADATA" in os.environ:
        return Path(os.environ["TAGGING_METADATA"])
    cfg = yaml.safe_load((ROOT / "configs" / "config.yaml").read_text(encoding="utf-8"))
    return ROOT / cfg["export"]["dir"] / f"{cfg['export']['author']}_metadata.json"


def bert_enabled() -> bool:
    """``TAGGING_BERT=0`` ne sert que TF-IDF (déploiement sur Render Free, 512 Mo de RAM)."""
    return os.environ.get("TAGGING_BERT", "1") != "0"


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

    def predict_proba(self, questions: Sequence[str], models: Sequence[str] = MODELS) -> dict[str, np.ndarray | None]:
        """Probabilités (n, k) de chaque Modèle de ``models``, colonnes dans l'ordre du Vocabulaire.

        Seuls les Modèles demandés sont calculés ; les autres, et BERT s'il n'est pas servi, valent None.
        """
        questions = list(questions)
        return {
            "tfidf": self.tfidf.predict_proba(questions) if "tfidf" in models else None,
            "bert": self.bert.predict_proba(questions) if "bert" in models and self.bert is not None else None,
        }

    def tags(self, proba: np.ndarray, threshold: float, top_k: int | None = None) -> list[list[dict]]:
        """Tags retenus par la règle de décision, ``{"tag", "confidence"}`` par confiance décroissante."""
        return [
            [{"tag": self.vocabulary[j], "confidence": round(p, 4)} for j, p in row]
            for row in select(proba, threshold, top_k)
        ]

    def predict(
        self, questions: Sequence[str], threshold: float | None = None, top_k: int | None = None,
        models: Sequence[str] = MODELS,
    ) -> list[dict]:
        """Un dict par Question, dans l'ordre reçu : ``{"question", "tfidf": [Tags] ou None, "bert": [Tags] ou None}``,
        chaque Tag étant ``{"tag", "confidence"}``. Un Modèle non demandé dans ``models``, ou BERT s'il n'est
        pas servi, vaut None.

        ``threshold`` remplace pour les deux Modèles le seuil réglé sur la validation ; ``top_k`` limite le
        nombre de Tags par Question. Le Tag le plus probable est toujours gardé (un Tagging n'est jamais vide).
        """
        questions = list(questions)
        if not questions:
            return []
        proba = self.predict_proba(questions, models)
        tuned = {"tfidf": self.tfidf_threshold, "bert": self.bert_threshold}
        tags = {
            m: [None] * len(questions) if proba[m] is None
            else self.tags(proba[m], tuned[m] if threshold is None else threshold, top_k)
            for m in MODELS
        }
        return [
            {"question": q, "tfidf": t, "bert": b} for q, t, b in zip(questions, tags["tfidf"], tags["bert"])
        ]
