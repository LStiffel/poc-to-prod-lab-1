"""API de Tagging : routes health, single et batch (CSV)."""

import pytest

pytest.importorskip("fastapi")
from fastapi.testclient import TestClient  # noqa: E402

from tagging.api import MAX_BATCH_SIZE, MAX_CSV_BYTES, create_app, default_metadata_path  # noqa: E402


class FakePredictor:
    """Tague chaque Question par les mots du vocabulaire qu'elle contient : pas besoin des vrais Modèles."""

    vocabulary = ["python", "jquery", "java"]
    bert = object()
    tfidf_threshold = 0.3
    bert_threshold = 0.4

    def __init__(self):
        self.calls = []

    def predict(self, questions, threshold=None, top_k=None, models=("tfidf", "bert")):
        self.calls.append({"questions": list(questions), "threshold": threshold, "top_k": top_k, "models": tuple(models)})
        tags = lambda q: [{"tag": t, "confidence": 0.9} for t in self.vocabulary if t in q.lower()][:top_k]
        return [
            {"question": q, "tfidf": tags(q) if "tfidf" in models else None, "bert": tags(q)[:1] if "bert" in models else None}
            for q in questions
        ]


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
    assert r.json() == {
        "status": "ok",
        "models": {"tfidf": True, "bert": True},
        "thresholds": {"tfidf": 0.3, "bert": 0.4},
        "vocabulary_size": 3,
    }


def test_single_returns_the_tags_of_one_question(client):
    r = client.post("/predict/single", json={"question": "  Python and jQuery  "})
    assert r.status_code == 200
    assert r.json() == {
        "question": "Python and jQuery",
        "tfidf": [{"tag": "python", "confidence": 0.9}, {"tag": "jquery", "confidence": 0.9}],
        "bert": [{"tag": "python", "confidence": 0.9}],
    }


def test_threshold_and_top_k_are_passed_to_the_models(client, fake):
    r = client.post("/predict/single?threshold=0.7&top_k=1", json={"question": "Python and jQuery"})
    assert r.status_code == 200
    assert tag_names(r.json()["tfidf"]) == ["python"]
    assert fake.calls == [{"questions": ["Python and jQuery"], "threshold": 0.7, "top_k": 1, "models": ("tfidf", "bert")}]


@pytest.mark.parametrize("model, models", [("both", ("tfidf", "bert")), ("tfidf", ("tfidf",)), ("bert", ("bert",))])
def test_model_parameter_chooses_the_models(client, fake, model, models):
    r = client.post(f"/predict/single?model={model}", json={"question": "python lists"})
    assert r.status_code == 200
    assert fake.calls[0]["models"] == models
    assert (r.json()["tfidf"] is None) == ("tfidf" not in models)
    assert (r.json()["bert"] is None) == ("bert" not in models)


def test_model_parameter_on_batch(client, fake):
    r = client.post("/predict/batch?model=tfidf", files=csv_file("question\npython lists\n"))
    assert r.status_code == 200
    assert r.json()["predictions"][0]["bert"] is None and fake.calls[0]["models"] == ("tfidf",)


def test_batch_reads_the_question_column_of_a_csv_in_order(client, fake):
    content = 'id,question\n1,java threads\n2,"python lists, dicts"\n3,\n4,jquery ajax\n'
    r = client.post("/predict/batch?top_k=2", files=csv_file(content))
    assert r.status_code == 200
    predictions = r.json()["predictions"]
    assert [p["question"] for p in predictions] == ["java threads", "python lists, dicts", "jquery ajax"]
    assert [tag_names(p["tfidf"]) for p in predictions] == [["java"], ["python"], ["jquery"]]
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
    ("/predict/single?model=gpt", {"json": {"question": "python"}}),
    ("/predict/batch", {}),
    ("/predict/batch", {"json": {"questions": ["python"]}}),
    ("/predict/batch?top_k=0", {"files": csv_file("question\npython\n")}),
])
def test_invalid_requests_are_rejected_without_calling_the_models(client, fake, route, kwargs):
    assert client.post(route, **kwargs).status_code == 422
    assert fake.calls == []


@pytest.mark.skipif(not default_metadata_path().exists(), reason="Modèles exportés absents (python -m tagging.cli export)")
def test_real_models_tag_an_obvious_question():
    with TestClient(create_app()) as c:
        health = c.get("/health").json()
        single = c.post("/predict/single", json={"question": "How do I parse JSON in Python?"}).json()
        batch = c.post("/predict/batch", files=csv_file("question\nHow do I parse JSON in Python?\n")).json()
        top1 = c.post("/predict/single?threshold=0&top_k=1", json={"question": "How do I parse JSON in Python?"}).json()
    assert health["status"] == "ok" and health["vocabulary_size"] == 50
    assert "python" in tag_names(single["tfidf"])
    assert single["bert"] is None or "python" in tag_names(single["bert"])  # BERT absent si le Vocabulaire a changé
    assert batch["predictions"] == [single]
    assert tag_names(top1["tfidf"]) == ["python"]  # seuil 0 : tous les Tags passent, top_k n'en garde qu'un
    confidences = [t["confidence"] for t in single["tfidf"]]
    assert confidences == sorted(confidences, reverse=True) and all(0 <= c <= 1 for c in confidences)


def test_bert_is_null_when_not_served():
    class TfidfOnly(FakePredictor):
        bert = None
        bert_threshold = None

        def predict(self, questions, threshold=None, top_k=None, models=("tfidf", "bert")):
            return [{**p, "bert": None} for p in super().predict(questions, threshold, top_k, models)]

    with TestClient(create_app(TfidfOnly)) as c:
        r = c.post("/predict/single", json={"question": "python lists"})
        health = c.get("/health").json()
    assert r.status_code == 200
    assert r.json() == {"question": "python lists", "tfidf": [{"tag": "python", "confidence": 0.9}], "bert": None}
    assert health["models"] == {"tfidf": True, "bert": False}
    assert health["thresholds"]["bert"] is None


@pytest.mark.parametrize("route, kwargs", [
    ("/predict/single?model=bert", {"json": {"question": "python"}}),
    ("/predict/batch?model=bert", {"files": csv_file("question\npython\n")}),
])
def test_bert_alone_is_unavailable_when_not_served(route, kwargs):
    class TfidfOnly(FakePredictor):
        bert = None

    fake = TfidfOnly()
    with TestClient(create_app(lambda: fake)) as c:
        r = c.post(route, **kwargs)
    assert r.status_code == 503
    assert "BERT n'est pas disponible" in r.json()["detail"]
    assert fake.calls == []


@pytest.mark.skipif(not default_metadata_path().exists(), reason="Modèles exportés absents (python -m tagging.cli export)")
def test_tfidf_only_predictor_does_not_load_bert():
    from tagging.predictor import Predictor

    pred = Predictor(default_metadata_path(), use_bert=False)
    assert pred.bert is None
    [p] = pred.predict(["How do I parse JSON in Python?"])
    assert "python" in tag_names(p["tfidf"]) and p["bert"] is None
