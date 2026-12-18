"""Frontend Streamlit du Tagging, client de l'API (``tagging.api``).

Lancer l'app et l'API ensemble, sur un seul port (l'API est montée sous ``/api``) :
``streamlit run serve.py`` (venv activé, package installé avec ``pip install -e .``).
Pour viser une API lancée ailleurs : ``TAGGING_API_URL=http://hôte:port streamlit run streamlit_app.py``.

Les Modèles proposés sont ceux du catalogue de l'API (``/models``) : aucun n'est écrit ici, un Modèle ajouté
aux métadonnées apparaît sans modifier l'app. Une Question par ligne, ou un fichier CSV (colonne ``question``)
envoyé tel quel à ``/predict/batch`` ; affiche côte à côte les Tags de chaque Modèle choisi (en vert ceux
prédits par plusieurs Modèles, en gris ceux qui sont sous le seuil), avec leur confiance. L'app demande à l'API tous les Tags avec leur confiance, une fois par Modèle ; les
sliders de la barre latérale (seuil de confiance, nombre maximum de Tags) les trient sans rappeler l'API. Les Tags retenus (hors gris) se téléchargent en CSV.
"""

from __future__ import annotations

import os
import time

import streamlit as st

from tagging.client import ApiClient, ApiError, default_api_url, filter_tags, to_csv, to_csv_rows

DEFAULT_TOP_K = 5
MAX_TOP_K = 10
COLORS = ["blue", "violet", "orange", "red", "yellow"]  # une par Modèle, dans l'ordre du catalogue ; vert : Tag partagé, gris : sous le seuil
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
def get_catalog(url: str) -> dict[str, dict]:
    """Catalogue des Modèles de l'API, par id, dans son ordre."""
    return {m["id"]: m for m in get_client(url).models()}


def model_title(info: dict) -> str:
    return info["label"] + (" (recommandé)" if info["recommended"] else "")


def badges(tags: list[dict], below: list[dict], other: list[dict], color: str, show_confidence: bool) -> str:
    """Tags retenus (``tags``), en vert s'ils le sont aussi par un autre Modèle (``other``), puis en gris les
    Tags suivants, sous le seuil (``below``)."""
    if not tags:
        return "—"
    others = {t["tag"] for t in other}
    label = lambda t: f"{t['tag']} · {t['confidence']:.0%}" if show_confidence else t["tag"]
    colored = [("green" if t["tag"] in others else color, t) for t in tags] + [("gray", t) for t in below]
    return " ".join(f":{c}-badge[{label(t)}]" for c, t in colored)


def reset_settings(catalog: dict[str, dict]) -> None:
    for m, info in catalog.items():
        st.session_state[f"{m}_threshold"] = info["threshold"]
    st.session_state.top_k = DEFAULT_TOP_K


def add_example(text: str) -> None:
    current = st.session_state.questions.rstrip()
    st.session_state.questions = f"{current}\n{text}" if current else text


st.set_page_config(page_title="Tagging de Questions Stack Overflow", page_icon="🏷️", layout="centered")
st.title("Tagging de Questions :orange[Stack Overflow]")
st.caption(
    "Prédit les Tags d'une Question parmi les plus fréquents de Stack Overflow, avec un ou plusieurs "
    "Modèles servis par l'API (choix dans la barre latérale)."
)

api_url = default_api_url(st.get_option("server.port"))
# lien vers la doc pour le navigateur : relatif si l'API est servie avec l'app (serve.py)
docs_url = f"{api_url.rstrip('/')}/docs" if os.environ.get("TAGGING_API_URL") else "/api/docs"
try:
    catalog = get_catalog(api_url)
except ApiError as e:
    st.error(f"{e}\n\nLancer l'app avec `streamlit run serve.py`, ou définir `TAGGING_API_URL`.")
    st.stop()
client = get_client(api_url)
served = [m for m, info in catalog.items() if info["served"]]
if not served:
    st.error("L'API ne sert aucun Modèle (voir `TAGGING_MODELS`).")
    st.stop()
colors = {m: COLORS[i % len(COLORS)] for i, m in enumerate(catalog)}

# Streamlit oublie la valeur d'un widget masqué : la réaffecter garde le seuil réglé quand on change de Modèles
for key in (f"{m}_threshold" for m in catalog):
    if key in st.session_state:
        st.session_state[key] = st.session_state[key]

with st.sidebar:
    st.header("Modèles")
    # par défaut tous les Modèles servis ; un Modèle retiré de l'API depuis la dernière visite est oublié
    st.session_state.models = [m for m in st.session_state.get("models", served) if m in served]
    st.multiselect(
        "Modèles à interroger", served, key="models", format_func=lambda m: model_title(catalog[m]),
        help="\n\n".join(f"**{catalog[m]['label']}** : {catalog[m]['description']}" for m in served),
    )
    unavailable = [catalog[m]["label"] for m in catalog if not catalog[m]["served"]]
    if unavailable:
        st.caption(f"Non servis sur ce déploiement (mémoire limitée) : {', '.join(unavailable)}. Lancer l'app en local pour en disposer.")
    # dans l'ordre du catalogue, quel que soit l'ordre de sélection
    models = tuple(m for m in served if m in st.session_state.models)
    if not models:
        st.warning("Choisir au moins un Modèle.")

    st.header("Affichage des Tags")
    for m in models:
        st.session_state.setdefault(f"{m}_threshold", catalog[m]["threshold"])
        st.slider(
            f"Seuil de confiance {catalog[m]['label']}", 0.0, 1.0, step=0.01, key=f"{m}_threshold",
            help=f"Tags de probabilité ≥ seuil ; les autres sont en gris. Seuil réglé sur la validation : {catalog[m]['threshold']:.2f}.",
        )
    st.session_state.setdefault("top_k", DEFAULT_TOP_K)
    st.slider("Nombre maximum de Tags par Question", 1, MAX_TOP_K, step=1, key="top_k", help="Tags en gris compris.")
    st.toggle("Afficher la confiance", value=True, key="show_confidence")
    st.button("Seuils réglés par défaut", on_click=reset_settings, args=(catalog,), width="stretch")
    st.caption(
        "En gris : les Tags sous le seuil, non retenus. Le Tag le plus probable est toujours retenu, même sous le "
        "seuil : un Tagging n'est jamais vide. Les sliders trient les résultats déjà calculés, sans rappeler l'API."
    )

    st.header("API")
    st.markdown(f"Prédictions servies par l'API de Tagging : [documentation interactive]({docs_url})")

def clear() -> None:
    st.session_state.questions = ""
    st.session_state.pop("results", None)


def results_csv(questions: list[str], tags: dict[str, list[list[dict]]]) -> bytes:
    """Les Tags retenus (après seuil et nombre maximum, sans les gris), une colonne par Modèle, Tags séparés par des espaces."""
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
if results and models:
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
    # les Tags sont triés par confiance : ceux sous le seuil suivent les retenus, jusqu'au nombre maximum
    below = {m: [t[len(kept):top_k] for t, kept in zip(results["tags"][m], tags[m])] for m in models}

    plural = "s" if len(questions) > 1 else ""
    source = f" depuis {results['filename']}" if results["from_file"] else ""
    st.success(f"{len(questions)} Question{plural} taguée{plural}{source} en {results['ms']} ms")
    st.download_button(
        "Télécharger les Tags (CSV)", results_csv(questions, tags), file_name="tags.csv", mime="text/csv",
        help="Les Tags retenus avec le seuil et le nombre maximum de Tags choisis, sans ceux en gris.",
    )

    several = len(models) > 1
    legend = [":green-badge[plusieurs Modèles]", *(f":{colors[m]}-badge[{catalog[m]['label']} seul]" for m in models)] if several else []
    st.caption(" ".join([*legend, ":gray-badge[sous le seuil]"]))
    widths = [5, *[6 / len(models)] * len(models)]
    header = st.columns(widths)
    header[0].markdown("**Question**")
    for col, m in zip(header[1:], models):
        col.markdown(f"**{catalog[m]['label']}**" + (" _(recommandé)_" if catalog[m]["recommended"] else ""))
    for i, q in enumerate(questions):
        st.divider()
        row = st.columns(widths)
        row[0].text(q)
        for col, m in zip(row[1:], models):
            other = [t for o in models if o != m for t in tags[o][i]]
            col.markdown(badges(tags[m][i], below[m][i], other, colors[m], show_confidence))
