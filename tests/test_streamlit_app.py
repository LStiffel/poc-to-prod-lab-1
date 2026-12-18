"""Frontend Streamlit, exécuté sans navigateur par ``streamlit.testing``, client d'une vraie API lancée dans
un thread : avec les vrais Modèles (TF-IDF seul), ou avec le Predictor factice de test_api (trois Modèles au
catalogue, dont un non servi) pour vérifier que l'app suit le catalogue de l'API."""

import socket
import threading
import time
from contextlib import contextmanager
from pathlib import Path

import pytest
import uvicorn
from streamlit.testing.v1 import AppTest

from tagging.api import create_app
from tagging.predictor import Predictor, default_metadata_path
from test_api import FakePredictor

APP = str(Path(__file__).resolve().parents[1] / "streamlit_app.py")

pytestmark = pytest.mark.skipif(
    not default_metadata_path().exists(), reason="Modèles exportés absents (python -m tagging.cli export)"
)


@contextmanager
def serve(api):
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    server = uvicorn.Server(uvicorn.Config(api, host="127.0.0.1", port=port, log_level="warning"))
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()
    while not server.started:
        time.sleep(0.05)
    yield f"http://127.0.0.1:{port}"
    server.should_exit = True
    thread.join()


@pytest.fixture(scope="module")
def api_url():
    with serve(create_app(lambda: Predictor(default_metadata_path(), models={"tfidf"}))) as url:
        yield url


@pytest.fixture(scope="module")
def fake_api_url():
    with serve(create_app(FakePredictor)) as url:
        yield url


def start(monkeypatch, url: str) -> AppTest:
    monkeypatch.setenv("TAGGING_API_URL", url)
    at = AppTest.from_file(APP, default_timeout=60)
    at.run()
    assert not at.exception
    return at


@pytest.fixture
def app(monkeypatch, api_url):
    return start(monkeypatch, api_url)


@pytest.fixture
def fake_app(monkeypatch, fake_api_url):
    return start(monkeypatch, fake_api_url)


def predict(at: AppTest, text: str) -> AppTest:
    at.text_area(key="questions").set_value(text)
    next(b for b in at.button if b.label == "Prédire les Tags").click()
    return at.run()


def test_tags_an_obvious_question(app):
    predict(app, "How do I parse JSON in Python?")
    assert not app.exception and not app.error
    assert "1 Question taguée" in app.success[0].value
    assert any("python" in m.value for m in app.markdown)


def test_models_come_from_the_api_catalog(fake_app):
    box = fake_app.multiselect(key="models")
    assert box.options == ["TF-IDF + LR (recommandé)", "BERT"]  # servis seulement, libellés de l'API
    assert box.value == ["tfidf", "bert"]  # par défaut, tous les Modèles servis
    assert any("Non servis sur ce déploiement" in c.value and "Gros Modèle" in c.value for c in fake_app.caption)
    assert [s.key for s in fake_app.slider] == ["tfidf_threshold", "bert_threshold", "top_k"]
    assert fake_app.slider(key="bert_threshold").value == pytest.approx(0.4)

    predict(fake_app, "python and jquery")
    assert not fake_app.exception and not fake_app.error
    headers = [m.value for m in fake_app.markdown]
    assert "**TF-IDF + LR** _(recommandé)_" in headers and "**BERT**" in headers
    assert any(":green-badge[python" in m for m in headers) and any(":blue-badge[jquery" in m for m in headers)


def test_deselecting_a_model_hides_its_column_and_slider(fake_app):
    predict(fake_app, "python and jquery")
    fake_app.multiselect(key="models").set_value(["bert"]).run()
    assert not fake_app.exception
    assert [s.key for s in fake_app.slider] == ["bert_threshold", "top_k"]
    assert "**TF-IDF + LR** _(recommandé)_" not in [m.value for m in fake_app.markdown]
    fake_app.multiselect(key="models").set_value([]).run()
    assert "Choisir au moins un Modèle." in fake_app.warning[0].value
    assert not fake_app.success


def test_threshold_is_kept_when_switching_models(fake_app):
    fake_app.slider(key="tfidf_threshold").set_value(0.5).run()
    fake_app.multiselect(key="models").set_value(["bert"]).run()
    fake_app.multiselect(key="models").set_value(["tfidf", "bert"]).run()
    assert fake_app.slider(key="tfidf_threshold").value == 0.5


def test_one_row_per_line(app):
    predict(app, "How do I parse JSON in Python?\n\n  jQuery click event not firing  \n")
    assert "2 Questions taguées" in app.success[0].value
    assert [t.value for t in app.text] == ["How do I parse JSON in Python?", "jQuery click event not firing"]


@pytest.mark.parametrize("text, message", [
    ("   \n ", "Saisir au moins une Question."),
    ("x" * 1001, "La Question 1 dépasse 1000 caractères."),
    ("\n".join(["q"] * 257), "257 Questions : 256 maximum par lot."),
])
def test_invalid_input_is_refused(app, text, message):
    predict(app, text)
    assert len(app.error) == 1 and message in app.error[0].value  # message de l'API, sauf pour le lot vide
    assert not app.success


def test_example_buttons_fill_the_text_area(app):
    next(b for b in app.button if b.label == "Tous les exemples").click()
    app.run()
    assert app.text_area(key="questions").value.count("\n") == 4


def tfidf_badges(at: AppTest) -> list[str]:
    """Markdown des cellules TF-IDF (celles qui contiennent des badges), une par Question."""
    return [m.value for m in at.markdown if "-badge[" in m.value and "sous le seuil" not in m.value]


def test_sliders_default_to_the_tuned_threshold(app):
    tuned = Predictor(default_metadata_path(), models={"tfidf"}).catalog["tfidf"]["threshold"]
    assert app.slider(key="tfidf_threshold").value == pytest.approx(tuned)
    assert app.slider(key="top_k").value == 5


def test_top_k_slider_limits_the_tags_without_new_prediction(app):
    predict(app, "How do I parse JSON in Python?")
    app.slider(key="tfidf_threshold").set_value(0.0)
    app.slider(key="top_k").set_value(3).run()
    assert not app.exception
    [cell] = tfidf_badges(app)
    assert cell.count("-badge[") == 3 and "python" in cell
    app.slider(key="top_k").set_value(1).run()
    [cell] = tfidf_badges(app)
    assert cell.count("-badge[") == 1


def test_tags_below_the_threshold_are_gray(app):
    predict(app, "How do I parse JSON in Python?")
    app.slider(key="tfidf_threshold").set_value(1.0).run()
    [cell] = tfidf_badges(app)
    assert cell.startswith(":blue-badge[python")  # le plus probable est toujours retenu
    assert cell.count(":blue-badge[") == 1 and cell.count(":gray-badge[") == 4  # 5 Tags au plus, gris compris
    app.slider(key="tfidf_threshold").set_value(0.0).run()
    assert ":gray-badge[" not in tfidf_badges(app)[0]


def test_confidence_can_be_hidden(app):
    predict(app, "How do I parse JSON in Python?")
    assert "%" in tfidf_badges(app)[0]
    app.toggle(key="show_confidence").set_value(False).run()
    assert "%" not in tfidf_badges(app)[0]


def upload(at: AppTest, content: bytes, name: str = "questions.csv") -> AppTest:
    at.file_uploader(key="csv_file").set_value((name, content, "text/csv"))
    at.run()
    next(b for b in at.button if b.label == "Prédire les Tags du fichier").click()
    return at.run()


def test_file_button_is_disabled_without_a_file(app):
    assert next(b for b in app.button if b.label == "Prédire les Tags du fichier").disabled


def test_csv_file_is_tagged_in_order(app):
    upload(app, b'id,question\n1,How do I parse JSON in Python?\n2,\n3,"jQuery click event, not firing"\n', "mine.csv")
    assert not app.exception and not app.error
    assert "2 Questions taguées depuis mine.csv" in app.success[0].value
    assert [t.value for t in app.text] == ["How do I parse JSON in Python?", "jQuery click event, not firing"]
    assert "python" in tfidf_badges(app)[0] and "jquery" in tfidf_badges(app)[1]


@pytest.mark.parametrize("content, message", [
    (b"title\npython\n", "Colonne « question » absente"),
    (b"question\n\n", "aucune Question"),
    ("question\nété\n".encode("latin-1"), "encodé en UTF-8"),
])
def test_invalid_csv_file_shows_the_api_message(app, content, message):
    upload(app, content)
    assert len(app.error) == 1 and message in app.error[0].value
    assert not app.success


def test_docs_link_points_to_the_api(app, api_url):
    assert any(f"{api_url}/docs" in m.value for m in app.markdown)


def test_unreachable_api_is_reported(monkeypatch):
    monkeypatch.setenv("TAGGING_API_URL", "http://127.0.0.1:1")
    at = AppTest.from_file(APP, default_timeout=60)
    at.run()
    assert not at.exception
    assert "API injoignable" in at.error[0].value
