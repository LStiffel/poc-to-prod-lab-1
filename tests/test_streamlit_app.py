"""Frontend Streamlit, exécuté sans navigateur par ``streamlit.testing``, client d'une vraie API
(lancée dans un thread avec les vrais Modèles, TF-IDF seul)."""

import socket
import threading
import time
from pathlib import Path

import pytest
import uvicorn
from streamlit.testing.v1 import AppTest

from tagging.api import create_app
from tagging.predictor import Predictor, default_metadata_path

APP = str(Path(__file__).resolve().parents[1] / "streamlit_app.py")

pytestmark = pytest.mark.skipif(
    not default_metadata_path().exists(), reason="Modèles exportés absents (python -m tagging.cli export)"
)


@pytest.fixture(scope="module")
def api_url():
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    api = create_app(lambda: Predictor(default_metadata_path(), use_bert=False))
    server = uvicorn.Server(uvicorn.Config(api, host="127.0.0.1", port=port, log_level="warning"))
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()
    while not server.started:
        time.sleep(0.05)
    yield f"http://127.0.0.1:{port}"
    server.should_exit = True
    thread.join()


@pytest.fixture
def app(monkeypatch, api_url):
    monkeypatch.setenv("TAGGING_API_URL", api_url)
    at = AppTest.from_file(APP, default_timeout=60)
    at.run()
    assert not at.exception
    return at


def predict(at: AppTest, text: str) -> AppTest:
    at.text_area(key="questions").set_value(text)
    next(b for b in at.button if b.label == "Prédire les Tags").click()
    return at.run()


def test_tags_an_obvious_question(app):
    predict(app, "How do I parse JSON in Python?")
    assert not app.exception and not app.error
    assert "1 Question taguée" in app.success[0].value
    assert any("python" in m.value for m in app.markdown)


def test_bert_is_listed_but_unavailable_when_not_served(app):
    box = app.selectbox(key="model")
    assert box.value == "tfidf"
    assert box.options == ["Les deux Modèles — indisponible ici", "TF-IDF + LR (recommandé)", "BERT fine-tuné — indisponible ici"]
    assert not app.warning
    box.set_value("bert").run()
    assert "BERT n'est pas servi" in app.warning[0].value
    assert not any(s.key == "bert_threshold" for s in app.slider)
    predict(app, "How do I parse JSON in Python?")  # TF-IDF répond à sa place
    assert not app.exception and "python" in tfidf_badges(app)[0]


def test_threshold_is_kept_when_switching_models(app):
    app.slider(key="tfidf_threshold").set_value(0.5).run()
    app.selectbox(key="model").set_value("bert").run()
    app.selectbox(key="model").set_value("tfidf").run()
    assert app.slider(key="tfidf_threshold").value == 0.5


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
    return [m.value for m in at.markdown if "-badge[" in m.value and "les deux Modèles" not in m.value]


def test_sliders_default_to_the_tuned_threshold(app):
    tuned = Predictor(default_metadata_path(), use_bert=False).tfidf_threshold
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


def test_high_threshold_keeps_only_the_most_probable_tag(app):
    predict(app, "How do I parse JSON in Python?")
    app.slider(key="tfidf_threshold").set_value(1.0).run()
    [cell] = tfidf_badges(app)
    assert cell.count("-badge[") == 1 and "python" in cell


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
