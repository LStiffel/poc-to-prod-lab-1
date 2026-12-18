"""``serve.py`` : l'app Streamlit et l'API servies ensemble, l'API sous ``/api``."""

import sys
from pathlib import Path

import pytest
from starlette.testclient import TestClient

from tagging.predictor import default_metadata_path

ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.skipif(not default_metadata_path().exists(), reason="Modèles exportés absents (python -m tagging.cli export)")
def test_app_and_api_share_one_server(monkeypatch):
    monkeypatch.setenv("TAGGING_MODELS", "tfidf")
    monkeypatch.syspath_prepend(str(ROOT))
    sys.modules.pop("serve", None)
    import serve

    with TestClient(serve.app) as c:
        assert c.get("/api/health").json()["status"] == "ok"  # les Modèles de l'API sont chargés
        assert c.get("/_stcore/health").text == "ok"
        assert c.get("/").status_code == 200
        assert c.get("/api/docs").status_code == 200
        assert "/api/openapi.json" in c.get("/api/docs").text
