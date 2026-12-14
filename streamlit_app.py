"""Frontend Streamlit du Tagging : ``streamlit run streamlit_app.py`` (venv activé, package installé avec ``pip install -e .``).

Une Question par ligne ; affiche côte à côte les Tags TF-IDF et BERT (en vert ceux prédits par les deux).
Les Modèles sont ceux de ``default_metadata_path()`` ; ``TAGGING_BERT=0`` ne charge que TF-IDF (Render Free).
"""

from __future__ import annotations

import time

import streamlit as st

from tagging.predictor import Predictor, bert_enabled, default_metadata_path

MAX_BATCH_SIZE = 256  # mêmes bornes que l'API
MAX_LEN = 1000
EXAMPLES = [
    "How do I parse JSON in Python?",
    "How to center a div with CSS?",
    "NullPointerException in Java Android app",
    "LINQ group by in C#",
    "jQuery click event not firing",
]


def parse_questions(text: str) -> tuple[list[str], str | None]:
    """Les Questions non vides, une par ligne, et le message d'erreur si le lot est refusé."""
    questions = [line.strip() for line in text.splitlines() if line.strip()]
    if not questions:
        return questions, "Saisir au moins une Question."
    if len(questions) > MAX_BATCH_SIZE:
        return questions, f"{len(questions)} Questions : {MAX_BATCH_SIZE} maximum par lot."
    for i, q in enumerate(questions, 1):
        if len(q) > MAX_LEN:
            return questions, f"La Question {i} dépasse {MAX_LEN} caractères."
    return questions, None


@st.cache_resource(show_spinner="Chargement des Modèles…")
def load_predictor() -> Predictor:
    return Predictor(default_metadata_path(), use_bert=bert_enabled())


def badges(tags: list[str], other: list[str], color: str) -> str:
    if not tags:
        return "—"
    return " ".join(f":{'green' if t in other else color}-badge[{t}]" for t in tags)


def add_example(text: str) -> None:
    current = st.session_state.questions.rstrip()
    st.session_state.questions = f"{current}\n{text}" if current else text


st.set_page_config(page_title="Tagging de Questions Stack Overflow", page_icon="🏷️", layout="centered")
st.title("Tagging de Questions :orange[Stack Overflow]")
st.caption(
    "Prédit les Tags d'une Question parmi les 50 plus fréquents, avec les deux Modèles : "
    "TF-IDF + Régression Logistique et BERT fine-tuné."
)

predictor = load_predictor()

st.session_state.setdefault("questions", "")
st.text_area(
    "Questions — une par ligne, 256 max, 1 000 caractères max chacune",
    key="questions",
    placeholder="How do I parse JSON in Python?",
    height=150,
)

st.write("Exemples :")
cols = st.columns(3)
for i, ex in enumerate(EXAMPLES):
    cols[i % 3].button(ex, on_click=add_example, args=(ex,), width="stretch")
cols[len(EXAMPLES) % 3].button(
    "Tous les exemples", on_click=lambda: st.session_state.update(questions="\n".join(EXAMPLES)),
    width="stretch",
)

left, right = st.columns([1, 1])
submitted = left.button("Prédire les Tags", type="primary", width="stretch")
right.button("Effacer", on_click=lambda: st.session_state.update(questions=""), width="stretch")

if submitted:
    questions, error = parse_questions(st.session_state.questions)
    if error:
        st.error(error)
    else:
        t0 = time.perf_counter()
        predictions = predictor.predict(questions)
        ms = round((time.perf_counter() - t0) * 1000)
        plural = "s" if len(questions) > 1 else ""
        st.success(f"{len(questions)} Question{plural} taguée{plural} en {ms} ms")

        show_bert = any(p["bert"] is not None for p in predictions)
        if show_bert:
            st.caption(":green-badge[les deux Modèles] :blue-badge[TF-IDF seul] :violet-badge[BERT seul]")
        widths = [5, 3, 3] if show_bert else [5, 6]
        header = st.columns(widths)
        header[0].markdown("**Question**")
        header[1].markdown("**TF-IDF + LR** _(recommandé)_")
        if show_bert:
            header[2].markdown("**BERT**")
        for p in predictions:
            st.divider()
            row = st.columns(widths)
            row[0].text(p["question"])
            row[1].markdown(badges(p["tfidf"], p["bert"] or [], "blue"))
            if show_bert:
                row[2].markdown(badges(p["bert"], p["tfidf"], "violet"))
        if not show_bert:
            st.info(
                "BERT n'est pas servi sur ce déploiement (limite mémoire) : "
                "seul TF-IDF + LR, le Modèle recommandé, répond."
            )
