"""API de Tagging : routes health, models, single et batch (CSV)."""

import pytest

pytest.importorskip("fastapi")
from fastapi.testclient import TestClient  # noqa: E402

from tagging.api import MAX_BATCH_SIZE, MAX_CSV_BYTES, create_app, default_metadata_path  # noqa: E402


class FakePredictor:
    """Tague chaque Question par les mots du vocabulaire qu'elle contient : pas besoin des vrais Modèles.

    Trois Modèles au catalogue, dont un non servi : l'API n'en connaît aucun par son nom."""

    vocabulary = ["python", "jquery", "java"]
    catalog = {
        "tfidf": {"label": "TF-IDF + LR", "description": "d1", "recommended": True, "threshold": 0.3, "served": True},
        "bert": {"label": "BERT", "description": "d2", "recommended": False, "threshold": 0.4, "served": True},
        "big": {"label": "Gros Modèle", "description": "d3", "recommended": False, "threshold": 0.5, "served": False},
    }

    def __init__(self):
        self.calls = []

    @property
    def served(self):
        return [m for m, info in self.catalog.items() if info["served"]]

    def predict(self, questions, threshold=None, top_k=None, models=None):
        models = self.served if models is None else list(models)
        self.calls.append({"questions": list(questions), "threshold": threshold, "top_k": top_k, "models": tuple(models)})
        tags = lambda q: [{"tag": t, "confidence": 0.9} for t in self.vocabulary if t in q.lower()][:top_k]
        # les Modèles autres que tfidf ne gardent que le premier Tag : ils se distinguent dans les réponses
        return [{"question": q, "tags": {m: tags(q)[: None if m == "tfidf" else 1] for m in models}} for q in questions]


def csv_file(content: str | bytes, name: str = "questions.csv"):
    data = content.encode("utf-8") if isinstance(content, str) else content
    return {"file": (name, data, "text/csv")}


def tag_names(tags):
    return [t["tag"] for t in tags]


@pytest.fixture
def fake():
    return FakePredictor()


@pytest.fixture
def client(fake):
    with TestClient(create_app(lambda: fake)) as c:
        yield c


def test_health_reports_the_served_models(client):
    r = client.get("/health")
    assert r.status_code == 200
    assert r.json() == {"status": "ok", "models": ["tfidf", "bert"], "vocabulary_size": 3}


def test_models_lists_the_catalog_in_order(client):
    r = client.get("/models")
    assert r.status_code == 200
    assert [m["id"] for m in r.json()] == ["tfidf", "bert", "big"]
    assert r.json()[2] == {"id": "big", "label": "Gros Modèle", "description": "d3", "recommended": False,
                           "served": False, "threshold": 0.5}


def test_single_returns_the_tags_of_every_served_model_by_default(client, fake):
    r = client.post("/predict/single", json={"question": "  Python and jQuery  "})
    assert r.status_code == 200
    assert r.json() == {
        "question": "Python and jQuery",
        "tags": {
            "tfidf": [{"tag": "python", "confidence": 0.9}, {"tag": "jquery", "confidence": 0.9}],
            "bert": [{"tag": "python", "confidence": 0.9}],
        },
    }
    assert fake.calls[0]["models"] == ("tfidf", "bert")


def test_threshold_and_top_k_are_passed_to_the_models(client, fake):
    r = client.post("/predict/single?threshold=0.7&top_k=1", json={"question": "Python and jQuery"})
    assert r.status_code == 200
    assert tag_names(r.json()["tags"]["tfidf"]) == ["python"]
    assert fake.calls == [{"questions": ["Python and jQuery"], "threshold": 0.7, "top_k": 1, "models": ("tfidf", "bert")}]


@pytest.mark.parametrize("query, models", [
    ("model=tfidf", ("tfidf",)),
    ("model=bert", ("bert",)),
    ("model=bert&model=tfidf", ("bert", "tfidf")),
    ("model=tfidf&model=tfidf", ("tfidf",)),
])
def test_model_parameter_chooses_the_models(client, fake, query, models):
    r = client.post(f"/predict/single?{query}", json={"question": "python lists"})
    assert r.status_code == 200
    assert fake.calls[0]["models"] == models
    assert tuple(r.json()["tags"]) == models


def test_model_parameter_on_batch(client, fake):
    r = client.post("/predict/batch?model=tfidf", files=csv_file("question\npython lists\n"))
    assert r.status_code == 200
    assert list(r.json()["predictions"][0]["tags"]) == ["tfidf"] and fake.calls[0]["models"] == ("tfidf",)


def test_batch_reads_the_question_column_of_a_csv_in_order(client, fake):
    content = 'id,question\n1,java threads\n2,"python lists, dicts"\n3,\n4,jquery ajax\n'
    r = client.post("/predict/batch?top_k=2", files=csv_file(content))
    assert r.status_code == 200
    predictions = r.json()["predictions"]
    assert [p["question"] for p in predictions] == ["java threads", "python lists, dicts", "jquery ajax"]
    assert [tag_names(p["tags"]["tfidf"]) for p in predictions] == [["java"], ["python"], ["jquery"]]
    assert len(fake.calls) == 1 and fake.calls[0]["top_k"] == 2  # un seul appel aux Modèles pour tout le lot


def test_batch_accepts_a_utf8_bom(client):
    r = client.post("/predict/batch", files=csv_file("﻿question\npython lists\n".encode("utf-8")))
    assert r.status_code == 200
    assert r.json()["predictions"][0]["question"] == "python lists"


@pytest.mark.parametrize("content, message", [
    ("text\npython\n", "Colonne « question » absente"),
    ("", "Colonne « question » absente"),
    ("question\n\n  \n", "aucune Question"),
    ("question\n" + "q\n" * (MAX_BATCH_SIZE + 1), f"{MAX_BATCH_SIZE} maximum"),
    ("question\n" + "x" * 1001 + "\n", "dépasse 1000 caractères"),
    ("question\npython é\n".encode("latin-1"), "UTF-8"),
])
def test_invalid_csv_is_rejected_without_calling_the_models(client, fake, content, message):
    r = client.post("/predict/batch", files=csv_file(content))
    assert r.status_code == 422
    assert message in r.json()["detail"]
    assert fake.calls == []


def test_oversized_csv_is_rejected(client, fake):
    r = client.post("/predict/batch", files=csv_file("question\n" + "x" * MAX_CSV_BYTES))
    assert r.status_code == 413
    assert fake.calls == []


@pytest.mark.parametrize("route, kwargs", [
    ("/predict/single", {"json": {"question": ""}}),
    ("/predict/single", {"json": {"question": "   "}}),
    ("/predict/single", {"json": {}}),
    ("/predict/single", {"json": {"question": "x" * 1001}}),
    ("/predict/single?threshold=1.5", {"json": {"question": "python"}}),
    ("/predict/single?threshold=-0.1", {"json": {"question": "python"}}),
    ("/predict/single?top_k=0", {"json": {"question": "python"}}),
    ("/predict/batch", {}),
    ("/predict/batch", {"json": {"questions": ["python"]}}),
    ("/predict/batch?top_k=0", {"files": csv_file("question\npython\n")}),
])
def test_invalid_requests_are_rejected_without_calling_the_models(client, fake, route, kwargs):
    assert client.post(route, **kwargs).status_code == 422
    assert fake.calls == []


@pytest.mark.parametrize("route, kwargs", [
    ("/predict/single?model=gpt", {"json": {"question": "python"}}),
    ("/predict/batch?model=tfidf&model=gpt", {"files": csv_file("question\npython\n")}),
])
def test_unknown_model_is_rejected_with_the_known_ones(client, fake, route, kwargs):
    r = client.post(route, **kwargs)
    assert r.status_code == 422
    assert r.json()["detail"] == "Modèle inconnu : gpt (Modèles : tfidf, bert, big)."
    assert fake.calls == []


@pytest.mark.parametrize("route, kwargs", [
    ("/predict/single?model=big", {"json": {"question": "python"}}),
    ("/predict/batch?model=tfidf&model=big", {"files": csv_file("question\npython\n")}),
])
def test_model_not_served_is_unavailable(client, fake, route, kwargs):
    r = client.post(route, **kwargs)
    assert r.status_code == 503
    assert "non disponible sur ce déploiement : big" in r.json()["detail"]
    assert fake.calls == []


@pytest.mark.skipif(not default_metadata_path().exists(), reason="Modèles exportés absents (python -m tagging.cli export)")
def test_real_models_tag_an_obvious_question():
    with TestClient(create_app()) as c:
        health = c.get("/health").json()
        catalog = c.get("/models").json()
        single = c.post("/predict/single", json={"question": "How do I parse JSON in Python?"}).json()
        batch = c.post("/predict/batch", files=csv_file("question\nHow do I parse JSON in Python?\n")).json()
        top1 = c.post("/predict/single?model=tfidf&threshold=0&top_k=1", json={"question": "How do I parse JSON in Python?"}).json()
    assert health["status"] == "ok" and health["vocabulary_size"] == 50
    assert "tfidf" in health["models"] and any(m["id"] == "tfidf" and m["recommended"] for m in catalog)
    assert list(single["tags"]) == health["models"]
    assert all("python" in tag_names(tags) for tags in single["tags"].values())
    assert batch["predictions"] == [single]
    assert top1["tags"] == {"tfidf": [top1["tags"]["tfidf"][0]]} and top1["tags"]["tfidf"][0]["tag"] == "python"
    confidences = [t["confidence"] for t in single["tags"]["tfidf"]]
    assert confidences == sorted(confidences, reverse=True) and all(0 <= c <= 1 for c in confidences)


@pytest.mark.skipif(not default_metadata_path().exists(), reason="Modèles exportés absents (python -m tagging.cli export)")
def test_predictor_loads_only_the_enabled_models(monkeypatch):
    from tagging.predictor import Predictor, enabled_models

    monkeypatch.setenv("TAGGING_MODELS", "tfidf, nothing")
    assert enabled_models() == {"tfidf", "nothing"}
    pred = Predictor(default_metadata_path(), models=enabled_models())
    assert pred.served == ["tfidf"]
    assert all(not info["served"] for m, info in pred.catalog.items() if m != "tfidf")
    [p] = pred.predict(["How do I parse JSON in Python?"])
    assert list(p["tags"]) == ["tfidf"] and "python" in tag_names(p["tags"]["tfidf"])
