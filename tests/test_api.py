"""API de Tagging : routes single et batch."""

import pytest

pytest.importorskip("fastapi")
from fastapi.testclient import TestClient  # noqa: E402

from tagging.api import MAX_BATCH_SIZE, create_app, default_metadata_path  # noqa: E402


class FakePredictor:
    """Tague chaque Question par les mots du vocabulaire qu'elle contient : pas besoin des vrais Modèles."""

    vocabulary = ["python", "jquery", "java"]

    def __init__(self):
        self.calls = []

    def predict(self, questions):
        self.calls.append(list(questions))
        tags = lambda q: [t for t in self.vocabulary if t in q.lower()]
        return [{"question": q, "tfidf": tags(q), "bert": tags(q)[:1]} for q in questions]


@pytest.fixture
def fake():
    return FakePredictor()


@pytest.fixture
def client(fake):
    with TestClient(create_app(lambda: fake)) as c:
        yield c


def test_single_returns_the_tags_of_one_question(client):
    r = client.post("/predict/single", json={"question": "  Python and jQuery  "})
    assert r.status_code == 200
    assert r.json() == {"question": "Python and jQuery", "tfidf": ["python", "jquery"], "bert": ["python"]}


def test_batch_returns_one_prediction_per_question_in_order(client, fake):
    questions = ["java threads", "python lists", "jquery ajax"]
    r = client.post("/predict/batch", json={"questions": questions})
    assert r.status_code == 200
    assert [p["question"] for p in r.json()["predictions"]] == questions
    assert [p["tfidf"] for p in r.json()["predictions"]] == [["java"], ["python"], ["jquery"]]
    assert fake.calls == [questions]  # un seul appel aux Modèles pour tout le lot


@pytest.mark.parametrize("route, body", [
    ("/predict/single", {"question": ""}),
    ("/predict/single", {"question": "   "}),
    ("/predict/single", {}),
    ("/predict/single", {"question": "x" * 1001}),
    ("/predict/batch", {"questions": []}),
    ("/predict/batch", {"questions": ["ok", ""]}),
    ("/predict/batch", {"questions": "pas une liste"}),
    ("/predict/batch", {"questions": ["q"] * (MAX_BATCH_SIZE + 1)}),
])
def test_invalid_requests_are_rejected_without_calling_the_models(client, fake, route, body):
    assert client.post(route, json=body).status_code == 422
    assert fake.calls == []


@pytest.mark.skipif(not default_metadata_path().exists(), reason="Modèles exportés absents (python -m tagging.cli export)")
def test_real_models_tag_an_obvious_question():
    with TestClient(create_app()) as c:
        single = c.post("/predict/single", json={"question": "How do I parse JSON in Python?"}).json()
        batch = c.post("/predict/batch", json={"questions": ["How do I parse JSON in Python?"]}).json()
    assert "python" in single["tfidf"] and "python" in single["bert"]
    assert batch["predictions"] == [single]


def test_root_serves_the_frontend(client):
    r = client.get("/")
    assert r.status_code == 200
    assert r.headers["content-type"].startswith("text/html")
    assert "/predict/batch" in r.text and "/predict/single" in r.text
