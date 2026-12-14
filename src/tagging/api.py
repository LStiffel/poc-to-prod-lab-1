"""API de Tagging : ``python -m uvicorn tagging.api:app --app-dir src`` (dans le venv du projet).

Routes :
  GET  /                                              -> Frontend (page HTML qui appelle les deux routes ci-dessous)
  POST /predict/single  {"question": "..."}           -> {"question", "tfidf": [Tags], "bert": [Tags] ou null}
  POST /predict/batch   {"questions": ["...", ...]}   -> {"predictions": [...]}, dans l'ordre reçu

Les Modèles exportés sont chargés une fois au démarrage. Par défaut, le fichier de métadonnées
est celui de ``configs/config.yaml`` (``models/<auteur>_metadata.json``) ; la variable
d'environnement ``TAGGING_METADATA`` permet d'en donner un autre.

``TAGGING_BERT=0`` ne sert que TF-IDF : BERT n'est pas chargé et le champ ``bert`` vaut ``null``
(déploiement sur Render Free, 512 Mo de RAM).
"""

from __future__ import annotations

import os
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Annotated, Callable

import yaml
from fastapi import FastAPI, Request
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field, StringConstraints

from tagging.predictor import Predictor

ROOT = Path(__file__).resolve().parents[2]
FRONTEND = Path(__file__).resolve().parent / "static" / "index.html"
MAX_BATCH_SIZE = 256  # borne la latence d'un appel (BERT ≈ 65 ms par Question sur CPU)

Question = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=1000)]


class SingleRequest(BaseModel):
    question: Question = Field(examples=["How do I parse JSON in Python?"])


class BatchRequest(BaseModel):
    questions: list[Question] = Field(
        min_length=1, max_length=MAX_BATCH_SIZE,
        examples=[["How do I parse JSON in Python?", "jQuery click event not firing"]],
    )


class Prediction(BaseModel):
    question: str
    tfidf: list[str] = Field(description="Tags prédits par TF-IDF + Régression Logistique (Modèle recommandé)")
    bert: list[str] | None = Field(description="Tags prédits par BERT fine-tuné ; null si BERT n'est pas servi (TAGGING_BERT=0)")


class BatchResponse(BaseModel):
    predictions: list[Prediction]


def default_metadata_path() -> Path:
    if "TAGGING_METADATA" in os.environ:
        return Path(os.environ["TAGGING_METADATA"])
    cfg = yaml.safe_load((ROOT / "configs" / "config.yaml").read_text(encoding="utf-8"))
    return ROOT / cfg["export"]["dir"] / f"{cfg['export']['author']}_metadata.json"


def bert_enabled() -> bool:
    return os.environ.get("TAGGING_BERT", "1") != "0"


def create_app(
    load_predictor: Callable[[], Predictor] = lambda: Predictor(default_metadata_path(), use_bert=bert_enabled()),
) -> FastAPI:
    @asynccontextmanager
    async def lifespan(app: FastAPI):
        app.state.predictor = load_predictor()
        yield

    app = FastAPI(title="Tagging de Questions Stack Overflow", version="1.0", lifespan=lifespan)

    @app.get("/", include_in_schema=False)
    def frontend() -> FileResponse:
        return FileResponse(FRONTEND, media_type="text/html")

    # routes synchrones : FastAPI les exécute dans un pool de threads, l'inférence ne bloque pas la boucle
    @app.post("/predict/single", response_model=Prediction)
    def predict_single(body: SingleRequest, request: Request) -> dict:
        return request.app.state.predictor.predict([body.question])[0]

    @app.post("/predict/batch", response_model=BatchResponse)
    def predict_batch(body: BatchRequest, request: Request) -> dict:
        return {"predictions": request.app.state.predictor.predict(body.questions)}

    return app


app = create_app()
