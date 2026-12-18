"""Client HTTP de l'API, utilisé par le frontend Streamlit : testé contre l'API servie en mémoire."""

import csv
import io

import httpx
import pytest
from fastapi.testclient import TestClient

from tagging.api import create_app
from tagging.client import ApiClient, ApiError, default_api_url, filter_tags, to_csv
from test_api import FakePredictor

TAGS = [{"tag": "python", "confidence": 0.9}, {"tag": "json", "confidence": 0.4}, {"tag": "django", "confidence": 0.2}]


@pytest.fixture
def client():
    with TestClient(create_app(FakePredictor)) as http:
        yield ApiClient("http://testserver", http=http)


def test_filter_tags_applies_the_decision_rule():
    assert filter_tags(TAGS, 0.3) == TAGS[:2]
    assert filter_tags(TAGS, 0.0, top_k=1) == TAGS[:1]
    assert filter_tags(TAGS, 0.95) == TAGS[:1]  # jamais vide : le plus probable
    assert filter_tags([], 0.5) == []


def test_csv_round_trip_keeps_commas_and_quotes():
    questions = ['a, b', 'say "hi"', "é"]
    rows = list(csv.DictReader(io.StringIO(to_csv(questions).decode("utf-8"))))
    assert [r["question"] for r in rows] == questions


def test_default_url_uses_env_then_port(monkeypatch):
    monkeypatch.delenv("TAGGING_API_URL", raising=False)
    assert default_api_url(8766) == "http://127.0.0.1:8766/api"
    monkeypatch.setenv("TAGGING_API_URL", "http://api:9000")
    assert default_api_url(8766) == "http://api:9000"


def test_models_and_all_tags(client):
    assert [m["id"] for m in client.models()] == ["tfidf", "bert", "big"]
    assert client.health()["models"] == ["tfidf", "bert"]
    assert client.all_tags(["python, java", "jquery"], "tfidf") == [
        [{"tag": "python", "confidence": 0.9}, {"tag": "java", "confidence": 0.9}],
        [{"tag": "jquery", "confidence": 0.9}],
    ]


def test_all_tags_csv_sends_the_file_as_is(client):
    questions, tags = client.all_tags_csv(b"id,question\n1,jquery\n2,\n3,python\n", "tfidf", "mine.csv")
    assert questions == ["jquery", "python"]
    assert tags == [[{"tag": "jquery", "confidence": 0.9}], [{"tag": "python", "confidence": 0.9}]]


def test_all_tags_csv_reports_a_missing_column(client):
    with pytest.raises(ApiError, match="Colonne « question » absente"):
        client.all_tags_csv(b"title\npython\n", "tfidf")


def test_api_errors_carry_the_api_message(client):
    with pytest.raises(ApiError, match="dépasse 1000 caractères"):
        client.all_tags(["x" * 1001], "tfidf")


def test_unreachable_api():
    with pytest.raises(ApiError, match="API injoignable"):
        ApiClient("http://127.0.0.1:1", http=httpx.Client(timeout=1)).health()


def test_a_server_that_is_not_the_api_is_reported():
    html = httpx.MockTransport(lambda request: httpx.Response(200, text="<!doctype html><html></html>"))
    with pytest.raises(ApiError, match="Pas d'API de Tagging"):
        ApiClient("http://localhost:8501/api", http=httpx.Client(transport=html)).health()
