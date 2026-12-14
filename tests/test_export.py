"""Export TF-IDF seul : sort de BERT, Predictor sans BERT, archive de release."""

import json
import zipfile

import pytest

from tagging import cli
from tagging.predictor import Predictor


@pytest.fixture
def paths(tmp_path):
    return {"metadata": tmp_path / "a_metadata.json", "bert": tmp_path / "a_bert", "tfidf": tmp_path / "a_tfidf.joblib"}


def write_metadata(paths, vocabulary, with_bert=True):
    meta = {"vocabulary": vocabulary, "tfidf": {"file": paths["tfidf"].name, "threshold": 0.3}}
    if with_bert:
        meta["bert"] = {"dir": paths["bert"].name, "threshold": 0.4, "max_len": 64}
    paths["metadata"].write_text(json.dumps(meta), encoding="utf-8")


def test_previous_bert_is_kept_only_for_the_same_vocabulary(paths):
    paths["bert"].mkdir()
    write_metadata(paths, ["python", "java"])
    assert cli._previous_bert_section(paths, ["python", "java"])["threshold"] == 0.4
    assert cli._previous_bert_section(paths, ["java", "python"]) is None  # ordre des sorties différent
    assert cli._previous_bert_section(paths, ["python", "rust"]) is None


def test_previous_bert_is_dropped_without_export_or_without_its_folder(paths):
    assert cli._previous_bert_section(paths, ["python"]) is None
    write_metadata(paths, ["python"])
    assert cli._previous_bert_section(paths, ["python"]) is None  # dossier BERT absent


def test_predictor_serves_tfidf_only_when_metadata_has_no_bert(paths):
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import LogisticRegression
    from sklearn.multiclass import OneVsRestClassifier
    from sklearn.pipeline import Pipeline
    import joblib
    import numpy as np

    X = ["python list", "python dict", "java class", "java thread"]
    Y = np.array([[1, 0], [1, 0], [0, 1], [0, 1]])
    joblib.dump(Pipeline([("v", TfidfVectorizer()), ("c", OneVsRestClassifier(LogisticRegression()))]).fit(X, Y), paths["tfidf"])
    write_metadata(paths, ["python", "java"], with_bert=False)

    pred = Predictor(paths["metadata"])  # use_bert=True par défaut, mais rien à charger
    assert pred.bert is None
    [p] = pred.predict(["python list"])
    assert p["question"] == "python list" and "python" in [t["tag"] for t in p["tfidf"]] and p["bert"] is None


def test_package_models_uses_release_paths(tmp_path, monkeypatch):
    monkeypatch.setattr(cli, "ROOT", tmp_path)
    (tmp_path / "models" / "a_bert").mkdir(parents=True)
    (tmp_path / "models" / "a_bert" / "config.json").write_text("{}")
    (tmp_path / "models" / "a_metadata.json").write_text("{}")
    archive = cli.package_models([tmp_path / "models" / "a_metadata.json", tmp_path / "models" / "a_bert"], tmp_path / "dist" / "models.zip")
    assert sorted(zipfile.ZipFile(archive).namelist()) == ["models/a_bert/config.json", "models/a_metadata.json"]
