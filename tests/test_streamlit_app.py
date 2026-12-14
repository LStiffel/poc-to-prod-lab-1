"""Frontend Streamlit, exécuté sans navigateur par ``streamlit.testing`` avec les vrais Modèles (TF-IDF seul)."""

from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

from tagging.predictor import default_metadata_path

APP = str(Path(__file__).resolve().parents[1] / "streamlit_app.py")

pytestmark = pytest.mark.skipif(
    not default_metadata_path().exists(), reason="Modèles exportés absents (python -m tagging.cli export)"
)


@pytest.fixture
def app(monkeypatch):
    monkeypatch.setenv("TAGGING_BERT", "0")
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
    assert "BERT n'est pas servi" in app.info[0].value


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
    assert [e.value for e in app.error] == [message]
    assert not app.success


def test_example_buttons_fill_the_text_area(app):
    next(b for b in app.button if b.label == "Tous les exemples").click()
    app.run()
    assert app.text_area(key="questions").value.count("\n") == 4
