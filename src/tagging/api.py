"""API de Tagging : ``python -m uvicorn tagging.api:app --app-dir src`` (dans le venv du projet).

Routes :
  GET  /health                                         -> état du service et Modèles servis
  POST /predict/single  {"question": "..."}            -> {"question", "tfidf": [Tags], "bert": [Tags] ou null}
  POST /predict/batch   fichier CSV (multipart, champ ``file``), une Question par ligne dans la colonne
                        ``question``                    -> {"predictions": [...]}, dans l'ordre du fichier

Chaque Tag est ``{"tag", "confidence"}``, par confiance décroissante. Les deux routes de prédiction
acceptent les paramètres de requête ``model`` (``both``, ``tfidf`` ou ``bert`` : Modèle(s) à interroger ;
celui qui n'est pas demandé vaut ``null`` ; ``bert`` donne une erreur 503 si BERT n'est pas servi), ``threshold`` (seuil de confiance, remplace pour les deux Modèles le
seuil réglé sur la validation) et ``top_k`` (nombre maximum de Tags par Question). Le Tag le plus probable
est toujours gardé : un Tagging n'est jamais vide.

Le frontend Streamlit (``streamlit_app.py``) est un client de cette API ; ``serve.py`` sert les deux sur un
seul port, l'API montée sous ``/api``.

Les Modèles exportés sont chargés une fois au démarrage. Par défaut, le fichier de métadonnées
est celui de ``configs/config.yaml`` (``models/<auteur>_metadata.json``) ; la variable
d'environnement ``TAGGING_METADATA`` permet d'en donner un autre.

``TAGGING_BERT=0`` ne sert que TF-IDF : BERT n'est pas chargé et le champ ``bert`` vaut ``null``
(déploiement sur Render Free, 512 Mo de RAM).
"""

from __future__ import annotations

import csv
import io
from contextlib import asynccontextmanager
from typing import Annotated, Callable, Literal

from fastapi import FastAPI, File, HTTPException, Query, Request, UploadFile
from pydantic import BaseModel, Field, StringConstraints

from tagging.predictor import Predictor, bert_enabled, default_metadata_path

MAX_BATCH_SIZE = 256  # borne la latence d'un appel (BERT ≈ 65 ms par Question sur CPU)
MAX_LEN = 1000
MAX_CSV_BYTES = 2 * 1024 * 1024
CSV_COLUMN = "question"

Question = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=MAX_LEN)]
Threshold = Annotated[
    float | None,
    Query(ge=0.0, le=1.0, description="Seuil de confiance (0 à 1) ; par défaut, le seuil réglé de chaque Modèle"),
]
ModelChoice = Annotated[
    Literal["both", "tfidf", "bert"],
    Query(description="Modèle(s) à interroger : les deux, TF-IDF + LR seul, ou BERT seul (indisponible si TAGGING_BERT=0)"),
]
MODEL_SETS = {"both": ("tfidf", "bert"), "tfidf": ("tfidf",), "bert": ("bert",)}
TopK = Annotated[int | None, Query(ge=1, description="Nombre maximum de Tags par Question ; par défaut, pas de limite")]


class SingleRequest(BaseModel):
    question: Question = Field(examples=["How do I parse JSON in Python?"])


class Tag(BaseModel):
    tag: str
    confidence: float = Field(description="Probabilité du Tag selon le Modèle, entre 0 et 1")


class Prediction(BaseModel):
    question: str
    tfidf: list[Tag] | None = Field(description="Tags prédits par TF-IDF + Régression Logistique (Modèle recommandé) ; null si non demandé")
    bert: list[Tag] | None = Field(description="Tags prédits par BERT fine-tuné ; null si non demandé ou si BERT n'est pas servi (TAGGING_BERT=0)")


class BatchResponse(BaseModel):
    predictions: list[Prediction]


class Health(BaseModel):
    status: str
    models: dict[str, bool] = Field(description="Modèles servis")
    thresholds: dict[str, float | None] = Field(description="Seuils réglés sur la validation")
    vocabulary_size: int


def read_questions(raw: bytes) -> list[str]:
    """Questions de la colonne ``question`` d'un CSV (UTF-8, en-tête obligatoire) ; lignes vides ignorées.

    Lève ``HTTPException(422)`` si le fichier est illisible ou si le lot est vide, trop grand ou contient
    une Question trop longue.
    """
    try:
        text = raw.decode("utf-8-sig")
    except UnicodeDecodeError:
        raise HTTPException(422, "Le fichier doit être un CSV encodé en UTF-8.")
    try:
        reader = csv.DictReader(io.StringIO(text, newline=""))
        columns = [c.strip() for c in reader.fieldnames or []]
        if CSV_COLUMN not in columns:
            raise HTTPException(422, f"Colonne « {CSV_COLUMN} » absente du CSV (colonnes : {columns or 'aucune'}).")
        reader.fieldnames = columns
        questions = [(row.get(CSV_COLUMN) or "").strip() for row in reader]
    except csv.Error as e:
        raise HTTPException(422, f"CSV illisible : {e}")
    questions = [q for q in questions if q]
    if not questions:
        raise HTTPException(422, "Le CSV ne contient aucune Question.")
    if len(questions) > MAX_BATCH_SIZE:
        raise HTTPException(422, f"{len(questions)} Questions : {MAX_BATCH_SIZE} maximum par lot.")
    for i, q in enumerate(questions, 1):
        if len(q) > MAX_LEN:
            raise HTTPException(422, f"La Question {i} dépasse {MAX_LEN} caractères.")
    return questions


def chosen_models(predictor: Predictor, model: str) -> tuple[str, ...]:
    """Modèles à calculer ; ``HTTPException(503)`` si BERT seul est demandé alors qu'il n'est pas servi."""
    if model == "bert" and predictor.bert is None:
        raise HTTPException(503, "BERT n'est pas disponible sur ce déploiement (TAGGING_BERT=0 ou absent des métadonnées).")
    return MODEL_SETS[model]


def create_app(
    load_predictor: Callable[[], Predictor] = lambda: Predictor(default_metadata_path(), use_bert=bert_enabled()),
) -> FastAPI:
    @asynccontextmanager
    async def lifespan(app: FastAPI):
        app.state.predictor = load_predictor()
        yield

    app = FastAPI(title="Tagging de Questions Stack Overflow", version="2.0", lifespan=lifespan)

    @app.get("/health", response_model=Health)
    def health(request: Request) -> dict:
        p = request.app.state.predictor
        return {
            "status": "ok",
            "models": {"tfidf": True, "bert": p.bert is not None},
            "thresholds": {"tfidf": p.tfidf_threshold, "bert": p.bert_threshold},
            "vocabulary_size": len(p.vocabulary),
        }

    # routes synchrones : FastAPI les exécute dans un pool de threads, l'inférence ne bloque pas la boucle
    @app.post("/predict/single", response_model=Prediction)
    def predict_single(
        body: SingleRequest, request: Request, model: ModelChoice = "both", threshold: Threshold = None, top_k: TopK = None,
    ) -> dict:
        p = request.app.state.predictor
        return p.predict([body.question], threshold=threshold, top_k=top_k, models=chosen_models(p, model))[0]

    @app.post("/predict/batch", response_model=BatchResponse)
    def predict_batch(
        request: Request,
        file: Annotated[UploadFile, File(description=f"CSV UTF-8 avec une colonne « {CSV_COLUMN} », {MAX_BATCH_SIZE} lignes max")],
        model: ModelChoice = "both",
        threshold: Threshold = None,
        top_k: TopK = None,
    ) -> dict:
        p = request.app.state.predictor
        models = chosen_models(p, model)
        raw = file.file.read(MAX_CSV_BYTES + 1)
        if len(raw) > MAX_CSV_BYTES:
            raise HTTPException(413, f"Fichier trop volumineux : {MAX_CSV_BYTES // (1024 * 1024)} Mo maximum.")
        questions = read_questions(raw)
        return {"predictions": p.predict(questions, threshold=threshold, top_k=top_k, models=models)}

    return app


app = create_app()
