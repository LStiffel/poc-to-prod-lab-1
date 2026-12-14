"""Frontend Streamlit du Tagging, client de l'API (``tagging.api``).

Lancer l'app et l'API ensemble, sur un seul port (l'API est montée sous ``/api``) :
``streamlit run serve.py`` (venv activé, package installé avec ``pip install -e .``).
Pour viser une API lancée ailleurs : ``TAGGING_API_URL=http://hôte:port streamlit run streamlit_app.py``.

Une Question par ligne, ou un fichier CSV (colonne ``question``) envoyé tel quel à ``/predict/batch`` ; affiche côte à côte les Tags TF-IDF et BERT (en vert ceux prédits par les deux),
avec leur confiance. L'app demande à l'API tous les Tags avec leur confiance, une fois par Modèle ; les
sliders de la barre latérale (seuil de confiance, nombre maximum de Tags) les filtrent sans rappeler l'API. Les Tags affichés se téléchargent en CSV.
"""

from __future__ import annotations

import os
import time

import streamlit as st

from tagging.client import ApiClient, ApiError, default_api_url, filter_tags, to_csv, to_csv_rows

DEFAULT_TOP_K = 5
MAX_TOP_K = 10
MODEL_LABELS = {"both": "Les deux Modèles", "tfidf": "TF-IDF + LR (recommandé)", "bert": "BERT fine-tuné"}
MODEL_SETS = {"both": ("tfidf", "bert"), "tfidf": ("tfidf",), "bert": ("bert",)}
EXAMPLES = [
    "How do I parse JSON in Python?",
    "How to center a div with CSS?",
    "NullPointerException in Java Android app",
    "LINQ group by in C#",
    "jQuery click event not firing",
]


def parse_questions(text: str) -> list[str]:
    """Les Questions non vides, une par ligne ; les autres limites (nombre, longueur) sont vérifiées par l'API."""
    return [line.strip() for line in text.splitlines() if line.strip()]


@st.cache_resource
def get_client(url: str) -> ApiClient:
    return ApiClient(url)


@st.cache_data(ttl=30, show_spinner="Connexion à l'API…")
def get_health(url: str) -> dict:
    return get_client(url).health()


def badges(tags: list[dict], other: list[dict], color: str, show_confidence: bool) -> str:
    if not tags:
        return "—"
    others = {t["tag"] for t in other}
    label = lambda t: f"{t['tag']} · {t['confidence']:.0%}" if show_confidence else t["tag"]
    return " ".join(f":{'green' if t['tag'] in others else color}-badge[{label(t)}]" for t in tags)


def reset_settings(tuned: dict) -> None:
    for m, t in tuned.items():
        if t is not None:
            st.session_state[f"{m}_threshold"] = t
    st.session_state.top_k = DEFAULT_TOP_K


def add_example(text: str) -> None:
    current = st.session_state.questions.rstrip()
    st.session_state.questions = f"{current}\n{text}" if current else text


st.set_page_config(page_title="Tagging de Questions Stack Overflow", page_icon="🏷️", layout="centered")
st.title("Tagging de Questions :orange[Stack Overflow]")
st.caption(
    "Prédit les Tags d'une Question parmi les 50 plus fréquents, avec TF-IDF + Régression Logistique, "
    "BERT fine-tuné, ou les deux (choix du Modèle dans la barre latérale)."
)

api_url = default_api_url(st.get_option("server.port"))
# lien vers la doc pour le navigateur : relatif si l'API est servie avec l'app (serve.py)
docs_url = f"{api_url.rstrip('/')}/docs" if os.environ.get("TAGGING_API_URL") else "/api/docs"
try:
    health = get_health(api_url)
except ApiError as e:
    st.error(f"{e}\n\nLancer l'app avec `streamlit run serve.py`, ou définir `TAGGING_API_URL`.")
    st.stop()
client = get_client(api_url)
bert_served = health["models"]["bert"]
tuned = health["thresholds"]

# Streamlit oublie la valeur d'un widget masqué : la réaffecter garde le seuil réglé quand on change de Modèle
for key in ("tfidf_threshold", "bert_threshold"):
    if key in st.session_state:
        st.session_state[key] = st.session_state[key]

with st.sidebar:
    st.header("Modèle")
    st.session_state.setdefault("model", "both" if bert_served else "tfidf")
    st.selectbox(
        "Modèle à interroger", list(MODEL_LABELS), key="model",
        format_func=lambda m: MODEL_LABELS[m] + ("" if bert_served or m == "tfidf" else " — indisponible ici"),
    )
    if st.session_state.model != "tfidf" and not bert_served:
        st.warning(
            "BERT n'est pas servi sur ce déploiement (limite de 512 Mo de RAM sur Render) : "
            "seul TF-IDF + LR répond. Lancer l'app en local pour utiliser BERT."
        )
    # Modèles réellement affichés : BERT est retiré s'il n'est pas servi
    models = tuple(m for m in MODEL_SETS[st.session_state.model] if m == "tfidf" or bert_served) or ("tfidf",)

    st.header("Affichage des Tags")
    st.session_state.setdefault("tfidf_threshold", tuned["tfidf"])
    if "tfidf" in models:
        st.slider(
            "Seuil de confiance TF-IDF", 0.0, 1.0, step=0.01, key="tfidf_threshold",
            help=f"Tags de probabilité ≥ seuil. Seuil réglé sur la validation : {tuned['tfidf']:.2f}.",
        )
    if "bert" in models:
        st.session_state.setdefault("bert_threshold", tuned["bert"])
        st.slider(
            "Seuil de confiance BERT", 0.0, 1.0, step=0.01, key="bert_threshold",
            help=f"Tags de probabilité ≥ seuil. Seuil réglé sur la validation : {tuned['bert']:.2f}.",
        )
    st.session_state.setdefault("top_k", DEFAULT_TOP_K)
    st.slider("Nombre maximum de Tags par Question", 1, MAX_TOP_K, step=1, key="top_k")
    st.toggle("Afficher la confiance", value=True, key="show_confidence")
    st.button("Seuils réglés par défaut", on_click=reset_settings, args=(tuned,), width="stretch")
    st.caption(
        "Le Tag le plus probable est toujours affiché, même sous le seuil : un Tagging n'est jamais vide. "
        "Les sliders filtrent les résultats déjà calculés, sans rappeler l'API."
    )

    st.header("API")
    st.markdown(f"Prédictions servies par l'API de Tagging : [documentation interactive]({docs_url})")

def clear() -> None:
    st.session_state.questions = ""
    st.session_state.pop("results", None)


def results_csv(questions: list[str], tags: dict[str, list[list[dict]]]) -> bytes:
    """Les Tags affichés (après seuil et nombre maximum), une colonne par Modèle, Tags séparés par des espaces."""
    return to_csv_rows(
        ["question", *tags],
        [[q, *(" ".join(t["tag"] for t in tags[m][i]) for m in tags)] for i, q in enumerate(questions)],
    )


st.session_state.setdefault("questions", "")
text_tab, file_tab = st.tabs(["Saisir des Questions", "Importer un fichier CSV"])

with text_tab:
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
    right.button("Effacer", on_click=clear, width="stretch")

with file_tab:
    uploaded = st.file_uploader(
        "Fichier CSV — UTF-8, avec une colonne « question », 256 lignes max, 2 Mo max",
        type="csv", key="csv_file",
        help="Envoyé tel quel à la route /predict/batch de l'API. Les autres colonnes et les lignes vides sont ignorées.",
    )
    st.download_button(
        "Télécharger un CSV d'exemple", to_csv_rows(["id", "question"], list(enumerate(EXAMPLES, 1))),
        file_name="questions_exemple.csv", mime="text/csv",
    )
    submitted_file = st.button("Prédire les Tags du fichier", type="primary", width="stretch", disabled=uploaded is None)

if submitted:
    questions = parse_questions(st.session_state.questions)
    if not questions:
        st.session_state.pop("results", None)
        st.error("Saisir au moins une Question.")
    else:
        st.session_state.results = {"csv": to_csv(questions), "filename": "questions.csv", "from_file": False, "tags": {}, "ms": 0}
elif submitted_file and uploaded is not None:
    # l'API lit et valide le fichier : les Questions sont celles qu'elle renvoie
    st.session_state.results = {"csv": uploaded.getvalue(), "filename": uploaded.name, "from_file": True, "tags": {}, "ms": 0}

results = st.session_state.get("results")
if results:
    # chaque Modèle est demandé une fois à l'API : changer de Modèle n'appelle que celui qui manque
    try:
        for m in models:
            if m not in results["tags"]:
                t0 = time.perf_counter()
                results["questions"], results["tags"][m] = client.all_tags_csv(results["csv"], m, results["filename"])
                results["ms"] += round((time.perf_counter() - t0) * 1000)
    except ApiError as e:
        st.session_state.pop("results", None)
        st.error(str(e))
        st.stop()
    questions = results["questions"]

    top_k, show_confidence = st.session_state.top_k, st.session_state.show_confidence
    thresholds = {m: st.session_state[f"{m}_threshold"] for m in models}
    tags = {m: [filter_tags(t, thresholds[m], top_k) for t in results["tags"][m]] for m in models}

    plural = "s" if len(questions) > 1 else ""
    source = f" depuis {results['filename']}" if results["from_file"] else ""
    st.success(f"{len(questions)} Question{plural} taguée{plural}{source} en {results['ms']} ms")
    st.download_button(
        "Télécharger les Tags (CSV)", results_csv(questions, tags), file_name="tags.csv", mime="text/csv",
        help="Les Tags affichés, avec le seuil et le nombre maximum de Tags choisis.",
    )

    both = len(models) == 2
    if both:
        st.caption(":green-badge[les deux Modèles] :blue-badge[TF-IDF seul] :violet-badge[BERT seul]")
    widths = [5, 3, 3] if both else [5, 6]
    titles = {"tfidf": "**TF-IDF + LR** _(recommandé)_", "bert": "**BERT**"}
    colors = {"tfidf": "blue", "bert": "violet"}
    header = st.columns(widths)
    header[0].markdown("**Question**")
    for col, m in zip(header[1:], models):
        col.markdown(titles[m])
    for i, q in enumerate(questions):
        st.divider()
        row = st.columns(widths)
        row[0].text(q)
        for col, m in zip(row[1:], models):
            other = [t for o in models if o != m for t in tags[o][i]]
            col.markdown(badges(tags[m][i], other, colors[m], show_confidence))
