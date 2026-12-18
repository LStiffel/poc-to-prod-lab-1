"""Tagging de Questions avec les Modèles exportés (``models/<auteur>_*``), pour la CLI, l'API et l'app Streamlit.

Les Modèles servis ne sont pas écrits dans le code : ce sont ceux de la section ``models`` du fichier de
métadonnées écrit par ``export``, une entrée par Modèle :

    "models": {
      "tfidf": {"kind": "sklearn", "file": "..._tfidf.joblib", "threshold": 0.11,
                "label": "TF-IDF + LR", "description": "...", "recommended": true, "enabled": true},
      "bert":  {"kind": "hf", "dir": "..._bert", "max_len": 64, "threshold": 0.42, "label": "BERT fine-tuné",
                "enabled": false, ...}
    }

``kind`` choisit la façon de charger le Modèle (``LOADERS``) : ajouter un Modèle d'un type déjà connu ne
demande qu'une entrée dans les métadonnées ; un nouveau type, une fonction de chargement de plus.
``enabled`` (vrai par défaut) dit si le Modèle est servi ; faux, il reste au catalogue sans être chargé.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Callable, Collection, Protocol, Sequence

import joblib
import numpy as np
import yaml

from tagging.decision import select

ROOT = Path(__file__).resolve().parents[2]


class ProbaModel(Protocol):
    def predict_proba(self, questions: list[str]) -> np.ndarray: ...


def _load_sklearn(root: Path, section: dict, device: str) -> ProbaModel:
    """Pipeline scikit-learn sérialisé avec joblib (``file``)."""
    return joblib.load(root / section["file"])


def _load_hf(root: Path, section: dict, device: str) -> ProbaModel:
    """Modèle Hugging Face fine-tuné (``dir``, ``max_len``) ; importe PyTorch seulement s'il est chargé."""
    from tagging.bert_model import BertTagger

    return BertTagger.load(root / section["dir"], max_len=section["max_len"], device=device)


LOADERS: dict[str, Callable[[Path, dict, str], ProbaModel]] = {"sklearn": _load_sklearn, "hf": _load_hf}

# Métadonnées écrites avant la section ``models`` (release v1.1 : sections ``tfidf`` et ``bert`` à la racine)
_LEGACY = {
    "tfidf": {"kind": "sklearn", "label": "TF-IDF + LR", "recommended": True, "enabled": True,
              "description": "TF-IDF (mots et caractères) + Régression Logistique One-vs-Rest"},
    "bert": {"kind": "hf", "label": "BERT fine-tuné", "recommended": False, "enabled": False,
             "description": "bert-base-uncased fine-tuné"},
}


def model_sections(meta: dict) -> dict[str, dict]:
    """Section de chaque Modèle des métadonnées, dans leur ordre ; accepte l'ancien format (v1.1)."""
    if "models" in meta:
        return meta["models"]
    return {m: {**_LEGACY[m], **meta[m]} for m in _LEGACY if m in meta}


def default_metadata_path() -> Path:
    """``models/<auteur>_metadata.json`` d'après ``configs/config.yaml``, ou la variable ``TAGGING_METADATA``."""
    if "TAGGING_METADATA" in os.environ:
        return Path(os.environ["TAGGING_METADATA"])
    cfg = yaml.safe_load((ROOT / "configs" / "config.yaml").read_text(encoding="utf-8"))
    return ROOT / cfg["export"]["dir"] / f"{cfg['export']['author']}_metadata.json"


def enabled_models() -> set[str] | None:
    """Modèles à charger d'après ``TAGGING_MODELS`` (ids séparés par des virgules, ex. ``tfidf,bert``), qui
    remplace ``enabled`` ; None (variable absente) : les Modèles ``enabled`` des métadonnées."""
    value = os.environ.get("TAGGING_MODELS")
    return None if value is None else {m.strip() for m in value.split(",") if m.strip()}


def model_path(section: dict) -> str:
    """Fichier (``file``) ou dossier (``dir``) d'un Modèle, relatif au dossier des métadonnées."""
    return section["file"] if "file" in section else section["dir"]


def models_to_load(sections: dict[str, dict], models: Collection[str] | None = None) -> list[str]:
    """Modèles à charger, dans l'ordre des métadonnées : ceux de ``models``, ou (None) ceux qui sont ``enabled``.
    Même règle pour l'API et pour scripts/fetch_models.py, qui ne télécharge que ces Modèles."""
    return [m for m, s in sections.items() if (s.get("enabled", True) if models is None else m in models)]


class Predictor:
    """Les Modèles décrits par le fichier de métadonnées, avec leurs seuils réglés sur la validation.

    ``models`` choisit les Modèles chargés (None : ceux qui sont ``enabled`` dans les métadonnées) ; les autres
    restent au catalogue, non servis (BERT ne tient pas dans les 512 Mo de RAM du déploiement).
    """

    def __init__(self, metadata_path: str | Path, device: str = "cpu", models: Collection[str] | None = None):
        metadata_path = Path(metadata_path)
        meta = json.loads(metadata_path.read_text(encoding="utf-8"))
        self.vocabulary: list[str] = meta["vocabulary"]
        sections = model_sections(meta)
        unknown = {s["kind"] for s in sections.values()} - LOADERS.keys()
        if unknown:
            raise ValueError(f"Type de Modèle inconnu dans {metadata_path.name} : {sorted(unknown)} (connus : {sorted(LOADERS)})")
        self.loaded: dict[str, ProbaModel] = {
            m: LOADERS[sections[m]["kind"]](metadata_path.parent, sections[m], device)
            for m in models_to_load(sections, models)
        }
        self.catalog: dict[str, dict] = {
            m: {
                "label": s.get("label", m),
                "description": s.get("description", ""),
                "recommended": bool(s.get("recommended", False)),
                "threshold": s["threshold"],
                "served": m in self.loaded,
            }
            for m, s in sections.items()
        }

    @property
    def served(self) -> list[str]:
        """Modèles chargés, dans l'ordre du catalogue."""
        return list(self.loaded)

    def predict_proba(self, questions: Sequence[str], models: Sequence[str] | None = None) -> dict[str, np.ndarray]:
        """Probabilités (n, k) de chaque Modèle de ``models`` (None : tous les servis), colonnes dans l'ordre
        du Vocabulaire. ``KeyError`` si un Modèle demandé n'est pas servi."""
        questions = list(questions)
        return {m: self.loaded[m].predict_proba(questions) for m in (self.served if models is None else models)}

    def tags(self, proba: np.ndarray, threshold: float, top_k: int | None = None) -> list[list[dict]]:
        """Tags retenus par la règle de décision, ``{"tag", "confidence"}`` par confiance décroissante."""
        return [
            [{"tag": self.vocabulary[j], "confidence": round(p, 4)} for j, p in row]
            for row in select(proba, threshold, top_k)
        ]

    def predict(
        self, questions: Sequence[str], threshold: float | None = None, top_k: int | None = None,
        models: Sequence[str] | None = None,
    ) -> list[dict]:
        """Un dict par Question, dans l'ordre reçu : ``{"question", "tags": {Modèle: [Tags]}}``, une clé par
        Modèle de ``models`` (None : tous les servis), chaque Tag étant ``{"tag", "confidence"}``.

        ``threshold`` remplace pour tous les Modèles le seuil réglé sur la validation ; ``top_k`` limite le
        nombre de Tags par Question. Le Tag le plus probable est toujours gardé (un Tagging n'est jamais vide).
        """
        questions = list(questions)
        if not questions:
            return []
        proba = self.predict_proba(questions, models)
        tags = {
            m: self.tags(p, self.catalog[m]["threshold"] if threshold is None else threshold, top_k)
            for m, p in proba.items()
        }
        return [{"question": q, "tags": {m: tags[m][i] for m in tags}} for i, q in enumerate(questions)]
