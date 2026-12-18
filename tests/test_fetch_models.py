"""``scripts/fetch_models.py`` : les fichiers extraits sont ceux des Modèles à servir d'après les métadonnées."""

import importlib.util
import json
import zipfile
from pathlib import Path

import pytest

spec = importlib.util.spec_from_file_location("fetch_models", Path(__file__).resolve().parents[1] / "scripts" / "fetch_models.py")
fetch_models = importlib.util.module_from_spec(spec)
spec.loader.exec_module(fetch_models)

META = "models/a_metadata.json"
MODELS = {
    "tfidf": {"kind": "sklearn", "file": "a_tfidf.joblib", "threshold": 0.1, "enabled": True},
    "svm": {"kind": "sklearn", "file": "a_svm.joblib", "threshold": 0.2},  # enabled absent : servi
    "bert": {"kind": "hf", "dir": "a_bert", "threshold": 0.4, "enabled": False},
}
FILES = ["models/a_tfidf.joblib", "models/a_svm.joblib", "models/a_bert/config.json", "models/a_bert/model.safetensors"]


@pytest.fixture(autouse=True)
def no_override(monkeypatch):
    monkeypatch.delenv("TAGGING_MODELS", raising=False)


def members(tmp_path, meta, files=FILES, **kwargs):
    path = tmp_path / "models.zip"
    with zipfile.ZipFile(path, "w") as zf:
        zf.writestr(META, json.dumps(meta))
        for f in files:
            zf.writestr(f, "x")
    with zipfile.ZipFile(path) as zf:
        return fetch_models.members_to_extract(zf, META, **kwargs)


def test_extracts_the_enabled_models_of_the_metadata(tmp_path):
    assert members(tmp_path, {"models": MODELS}) == [META, "models/a_tfidf.joblib", "models/a_svm.joblib"]


def test_all_extracts_every_model_folders_included(tmp_path):
    assert members(tmp_path, {"models": MODELS}, everything=True) == [META, *FILES]


def test_environment_variable_replaces_enabled(tmp_path, monkeypatch):
    monkeypatch.setenv("TAGGING_MODELS", "bert")
    assert members(tmp_path, {"models": MODELS}) == [META, *FILES[2:]]


def test_legacy_release_extracts_tfidf_only(tmp_path):
    legacy = {m: {k: v for k, v in MODELS[m].items() if k not in ("kind", "enabled")} for m in ("tfidf", "bert")}
    assert members(tmp_path, legacy) == [META, "models/a_tfidf.joblib"]


def test_build_fails_on_a_missing_file_or_without_model(tmp_path):
    with pytest.raises(SystemExit, match="svm.*a_svm.joblib"):
        members(tmp_path, {"models": MODELS}, files=FILES[:1])
    with pytest.raises(SystemExit, match="Aucun Modèle à servir"):
        members(tmp_path, {"models": {"bert": MODELS["bert"]}})
