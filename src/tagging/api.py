"""API de Tagging : ``python -m uvicorn tagging.api:app --app-dir src`` (dans le venv du projet).

Routes :
  GET  /health                                         -> état du service et Modèles servis
  GET  /models                                         -> catalogue des Modèles : id, libellé, description,
                                                          recommandé, servi ou non, seuil réglé
  POST /predict/single  {"question": "..."}            -> {"question", "tags": {Modèle: [Tags]}}
  POST /predict/batch   fichier CSV (multipart, champ ``file``), une Question par ligne dans la colonne
                        ``question``                    -> {"predictions": [...]}, dans l'ordre du fichier

Chaque Tag est ``{"tag", "confidence"}``, par confiance décroissante. Les deux routes de prédiction
acceptent les paramètres de requête ``model`` (répétable, ex. ``?model=tfidf&model=bert`` : Modèles à
interroger, par défaut tous les Modèles servis ; 422 si un id est inconnu, 503 s'il n'est pas servi),
``threshold`` (seuil de confiance, remplace pour tous les Modèles le seuil réglé sur la validation) et
``top_k`` (nombre maximum de Tags par Question). Le Tag le plus probable est toujours gardé : un Tagging
n'est jamais vide.

La liste des Modèles n'est pas écrite dans le code : c'est celle du fichier de métadonnées
(voir ``tagging.predictor``). Le frontend Streamlit (``streamlit_app.py``), client de cette API, la lit sur
``/models`` ; ``serve.py`` sert les deux sur un seul port, l'API montée sous ``/api``.

Les Modèles exportés sont chargés une fois au démarrage. Par défaut, le fichier de métadonnées
est celui de ``configs/config.yaml`` (``models/<auteur>_metadata.json``) ; la variable
d'environnement ``TAGGING_METADATA`` permet d'en donner un autre.

Sont servis les Modèles ``enabled`` des métadonnées. ``TAGGING_MODELS=tfidf,bert`` remplace ce choix et ne charge que les Modèles listés (ids séparés par des virgules) : les autres
restent au catalogue, non servis (déploiement sur Render Free, 512 Mo de RAM).
"""

from __future__ import annotations

import csv
import io
from contextlib import asynccontextmanager
from typing import Annotated, Callable

from fastapi import FastAPI, File, HTTPException, Query, Request, UploadFile
from pydantic import BaseModel, Field, StringConstraints

from tagging.predictor import Predictor, default_metadata_path, enabled_models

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
    list[str] | None,
    Query(description="Modèles à interroger (répétable : ?model=tfidf&model=bert) ; par défaut, tous les Modèles servis. Ids : GET /models"),
]
TopK = Annotated[int | None, Query(ge=1, description="Nombre maximum de Tags par Question ; par défaut, pas de limite")]


class SingleRequest(BaseModel):
    question: Question = Field(examples=["How do I parse JSON in Python?"])


class Tag(BaseModel):
    tag: str
    confidence: float = Field(description="Probabilité du Tag selon le Modèle, entre 0 et 1")


class Prediction(BaseModel):
    question: str
    tags: dict[str, list[Tag]] = Field(description="Tags prédits par chaque Modèle interrogé, par id de Modèle")


class BatchResponse(BaseModel):
    predictions: list[Prediction]


class ModelInfo(BaseModel):
    id: str = Field(description="Valeur du paramètre model")
    label: str
    description: str
    recommended: bool
    served: bool = Field(description="Faux si le Modèle n'est pas chargé sur ce déploiement (enabled dans les métadonnées, ou TAGGING_MODELS)")
    threshold: float = Field(description="Seuil de confiance réglé sur la validation")


class Health(BaseModel):
    status: str
    models: list[str] = Field(description="Modèles servis")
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


def chosen_models(predictor: Predictor, models: list[str] | None) -> list[str]:
    """Modèles à calculer (par défaut, tous les servis) ; ``HTTPException`` 422 pour un id inconnu, 503 pour
    un Modèle du catalogue qui n'est pas servi."""
    if not models:
        return predictor.served
    unknown = [m for m in models if m not in predictor.catalog]
    if unknown:
        raise HTTPException(422, f"Modèle inconnu : {', '.join(unknown)} (Modèles : {', '.join(predictor.catalog)}).")
    absent = [m for m in models if not predictor.catalog[m]["served"]]
    if absent:
        raise HTTPException(503, f"Modèle non disponible sur ce déploiement : {', '.join(absent)}.")
    return list(dict.fromkeys(models))


def create_app(
    load_predictor: Callable[[], Predictor] = lambda: Predictor(default_metadata_path(), models=enabled_models()),
) -> FastAPI:
    @asynccontextmanager
    async def lifespan(app: FastAPI):
        app.state.predictor = load_predictor()
        yield

    app = FastAPI(title="Tagging de Questions Stack Overflow", version="3.0", lifespan=lifespan)

    @app.get("/health", response_model=Health)
    def health(request: Request) -> dict:
        p = request.app.state.predictor
        return {"status": "ok", "models": p.served, "vocabulary_size": len(p.vocabulary)}

    @app.get("/models", response_model=list[ModelInfo])
    def models(request: Request) -> list[dict]:
        return [{"id": m, **info} for m, info in request.app.state.predictor.catalog.items()]

    # routes synchrones : FastAPI les exécute dans un pool de threads, l'inférence ne bloque pas la boucle
    @app.post("/predict/single", response_model=Prediction)
    def predict_single(
        body: SingleRequest, request: Request, model: ModelChoice = None, threshold: Threshold = None, top_k: TopK = None,
    ) -> dict:
        p = request.app.state.predictor
        return p.predict([body.question], threshold=threshold, top_k=top_k, models=chosen_models(p, model))[0]

    @app.post("/predict/batch", response_model=BatchResponse)
    def predict_batch(
        request: Request,
        file: Annotated[UploadFile, File(description=f"CSV UTF-8 avec une colonne « {CSV_COLUMN} », {MAX_BATCH_SIZE} lignes max")],
        model: ModelChoice = None,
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
