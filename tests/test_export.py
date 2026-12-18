"""Export TF-IDF seul : sort de BERT, catalogue des Modèles lu dans les métadonnées, archive de release."""

import json
import zipfile

import pytest

from tagging import cli
from tagging.predictor import Predictor


@pytest.fixture
def paths(tmp_path):
    return {"metadata": tmp_path / "a_metadata.json", "bert": tmp_path / "a_bert", "tfidf": tmp_path / "a_tfidf.joblib"}


def write_metadata(paths, vocabulary, with_bert=True, legacy=False, extra=None):
    """Métadonnées au format actuel (section ``models``) ou à celui de la release v1.1 (``legacy``)."""
    models = {"tfidf": {"kind": "sklearn", "file": paths["tfidf"].name, "threshold": 0.3, "label": "TF-IDF"}}
    if with_bert:
        models["bert"] = {"kind": "hf", "dir": paths["bert"].name, "threshold": 0.4, "max_len": 64}
    models.update(extra or {})
    if legacy:
        meta = {"vocabulary": vocabulary, **{m: {k: v for k, v in s.items() if k not in ("kind", "label")} for m, s in models.items()}}
    else:
        meta = {"vocabulary": vocabulary, "models": models}
    paths["metadata"].write_text(json.dumps(meta), encoding="utf-8")


def fit_tfidf(path):
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import LogisticRegression
    from sklearn.multiclass import OneVsRestClassifier
    from sklearn.pipeline import Pipeline
    import joblib
    import numpy as np

    X = ["python list", "python dict", "java class", "java thread"]
    Y = np.array([[1, 0], [1, 0], [0, 1], [0, 1]])
    joblib.dump(Pipeline([("v", TfidfVectorizer()), ("c", OneVsRestClassifier(LogisticRegression()))]).fit(X, Y), path)


@pytest.mark.parametrize("legacy", [False, True])
def test_previous_bert_is_kept_only_for_the_same_vocabulary(paths, legacy):
    paths["bert"].mkdir()
    write_metadata(paths, ["python", "java"], legacy=legacy)
    kept = cli._previous_sections(paths, ["python", "java"])
    assert list(kept) == ["bert"] and kept["bert"]["threshold"] == 0.4 and kept["bert"]["enabled"] is False
    assert cli._previous_sections(paths, ["java", "python"]) == {}  # ordre des sorties différent
    assert cli._previous_sections(paths, ["python", "rust"]) == {}


def test_previous_models_are_dropped_without_export_or_without_their_files(paths):
    assert cli._previous_sections(paths, ["python"]) == {}
    write_metadata(paths, ["python"])
    assert cli._previous_sections(paths, ["python"]) == {}  # dossier BERT absent


@pytest.mark.parametrize("same_vocabulary", [True, False])
def test_reexporting_tfidf_keeps_the_other_models_and_packages_them(tmp_path, monkeypatch, same_vocabulary):
    from types import SimpleNamespace

    import joblib

    from tagging.tfidf_model import TfidfTagger

    monkeypatch.setattr(cli, "ROOT", tmp_path)
    monkeypatch.setattr(cli, "data_fingerprint", lambda cfg: "new")
    src = tmp_path / "results"
    src.mkdir()
    monkeypatch.setattr(cli, "models_dir", lambda cfg: src)
    (src / "tfidf.json").write_text(json.dumps({"threshold": 0.2, "params": {}, "val_micro_f1": 0.6}), encoding="utf-8")
    fit_tfidf(tmp_path / "new.joblib")
    monkeypatch.setattr(TfidfTagger, "load", lambda path: SimpleNamespace(pipeline=joblib.load(tmp_path / "new.joblib")))

    cfg = {"export": {"dir": "models", "author": "a"}}
    paths = cli._export_paths(cfg)
    paths["metadata"].parent.mkdir()
    svm = {"kind": "sklearn", "file": "a_svm.joblib", "threshold": 0.9, "label": "SVM", "enabled": True}
    fit_tfidf(paths["metadata"].parent / "a_svm.joblib")
    write_metadata(paths, ["python", "java"], with_bert=False, extra={"svm": svm})

    vocabulary = ["python", "java"] if same_vocabulary else ["python", "rust"]
    exported = cli.cmd_export(cfg, SimpleNamespace(vocabulary=vocabulary), SimpleNamespace(models="tfidf"))
    models = json.loads(paths["metadata"].read_text(encoding="utf-8"))["models"]
    names = zipfile.ZipFile(cli.package_models(exported, tmp_path / "dist" / "models.zip")).namelist()
    assert models["tfidf"]["threshold"] == 0.2  # TF-IDF est bien le nouveau
    if same_vocabulary:
        assert models["svm"] == svm and "models/a_svm.joblib" in names
        assert Predictor(paths["metadata"]).served == ["tfidf", "svm"]
    else:
        assert list(models) == ["tfidf"] and "models/a_svm.joblib" not in names


def test_predictor_serves_the_models_of_the_metadata(paths):
    fit_tfidf(paths["tfidf"])
    write_metadata(paths, ["python", "java"], with_bert=False)
    pred = Predictor(paths["metadata"])
    assert pred.served == ["tfidf"] and list(pred.catalog) == ["tfidf"]
    assert pred.catalog["tfidf"] == {"label": "TF-IDF", "description": "", "recommended": False, "threshold": 0.3, "served": True}
    [p] = pred.predict(["python list"])
    assert p["question"] == "python list" and list(p["tags"]) == ["tfidf"] and "python" in [t["tag"] for t in p["tags"]["tfidf"]]


def test_a_second_model_of_a_known_kind_needs_only_metadata(paths):
    """Ajouter un Modèle : une entrée dans les métadonnées, aucune ligne de code."""
    fit_tfidf(paths["tfidf"])
    other = {"kind": "sklearn", "file": paths["tfidf"].name, "threshold": 0.9, "label": "Autre"}
    write_metadata(paths, ["python", "java"], with_bert=False, extra={"other": other})
    pred = Predictor(paths["metadata"])
    assert pred.served == ["tfidf", "other"]
    [p] = pred.predict(["python list"])
    assert list(p["tags"]) == ["tfidf", "other"]


def test_models_not_enabled_stay_in_the_catalog_unloaded(paths):
    fit_tfidf(paths["tfidf"])
    write_metadata(paths, ["python", "java"])  # BERT au catalogue, son dossier absent : il ne doit pas être chargé
    pred = Predictor(paths["metadata"], models={"tfidf"})
    assert pred.served == ["tfidf"] and pred.catalog["bert"]["served"] is False


def test_enabled_in_the_metadata_chooses_the_served_models(paths):
    fit_tfidf(paths["tfidf"])
    off = {"kind": "sklearn", "file": paths["tfidf"].name, "threshold": 0.9, "enabled": False}
    write_metadata(paths, ["python", "java"], with_bert=False, extra={"off": off})
    pred = Predictor(paths["metadata"])
    assert pred.served == ["tfidf"] and pred.catalog["off"]["served"] is False
    assert Predictor(paths["metadata"], models={"off"}).served == ["off"]  # un choix explicite l'emporte


def test_legacy_metadata_is_read(paths):
    fit_tfidf(paths["tfidf"])
    write_metadata(paths, ["python", "java"], legacy=True)
    pred = Predictor(paths["metadata"], models={"tfidf"})
    assert list(pred.catalog) == ["tfidf", "bert"]
    assert pred.catalog["tfidf"]["label"] == "TF-IDF + LR" and pred.catalog["tfidf"]["recommended"]


def test_unknown_kind_is_refused(paths):
    write_metadata(paths, ["python"], with_bert=False, extra={"x": {"kind": "onnx", "threshold": 0.5}})
    with pytest.raises(ValueError, match="Type de Modèle inconnu.*onnx"):
        Predictor(paths["metadata"])


def test_package_models_uses_release_paths(tmp_path, monkeypatch):
    monkeypatch.setattr(cli, "ROOT", tmp_path)
    (tmp_path / "models" / "a_bert").mkdir(parents=True)
    (tmp_path / "models" / "a_bert" / "config.json").write_text("{}")
    (tmp_path / "models" / "a_metadata.json").write_text("{}")
    archive = cli.package_models([tmp_path / "models" / "a_metadata.json", tmp_path / "models" / "a_bert"], tmp_path / "dist" / "models.zip")
    assert sorted(zipfile.ZipFile(archive).namelist()) == ["models/a_bert/config.json", "models/a_metadata.json"]
