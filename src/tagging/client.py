"""Client HTTP de l'API de Tagging, utilisé par le frontend Streamlit.

Le frontend lit la liste des Modèles sur ``/models`` (aucun Modèle n'est écrit dans son code), puis demande à l'API **tous** les Tags avec leur confiance (``threshold=0``, sans ``top_k``), une fois
par Modèle, puis applique lui-même le seuil et le nombre maximum de Tags choisis avec les sliders
(``filter_tags``) : bouger un slider ne rappelle pas l'API.
"""

from __future__ import annotations

import csv
import io
import os

import httpx

TIMEOUT = 120.0  # BERT sur CPU : ≈ 65 ms par Question, 256 Questions max par lot


class ApiError(Exception):
    """Erreur de l'API (message lisible, à afficher tel quel) ou API injoignable."""


def default_api_url(port: int | None = None) -> str:
    """``TAGGING_API_URL``, sinon l'API montée sous ``/api`` sur le même serveur que Streamlit (``serve.py``)."""
    return os.environ.get("TAGGING_API_URL") or f"http://127.0.0.1:{port or 8501}/api"


def to_csv_rows(header: list[str], rows) -> bytes:
    """CSV UTF-8 (virgules et guillemets échappés) d'un en-tête et de lignes."""
    buf = io.StringIO(newline="")
    writer = csv.writer(buf)
    writer.writerow(header)
    writer.writerows(rows)
    return buf.getvalue().encode("utf-8")


def to_csv(questions: list[str]) -> bytes:
    return to_csv_rows(["question"], ([q] for q in questions))


def filter_tags(tags: list[dict], threshold: float, top_k: int | None = None) -> list[dict]:
    """Même règle que l'API, sur des Tags triés par confiance décroissante : confiance >= seuil, le plus
    probable si aucun ne passe, puis au plus ``top_k`` Tags."""
    kept = [t for t in tags if t["confidence"] >= threshold] or tags[:1]
    return kept[:top_k]


class ApiClient:
    def __init__(self, base_url: str, http: httpx.Client | None = None):
        self.base_url = base_url.rstrip("/")
        self.http = http or httpx.Client(timeout=TIMEOUT)

    def _request(self, method: str, path: str, **kwargs) -> dict:
        try:
            r = self.http.request(method, f"{self.base_url}{path}", **kwargs)
        except httpx.HTTPError as e:
            raise ApiError(f"API injoignable ({self.base_url}) : {e}") from e
        if r.status_code >= 400:
            try:
                detail = r.json()["detail"]
            except Exception:
                detail = r.text
            if not isinstance(detail, str):  # erreurs de validation de FastAPI : liste de dicts
                detail = "; ".join(d.get("msg", str(d)) for d in detail)
            raise ApiError(f"Erreur {r.status_code} de l'API : {detail}")
        try:
            return r.json()
        except ValueError:  # ex. Streamlit lancé seul : sa page HTML répond à toutes les URL
            raise ApiError(f"Pas d'API de Tagging à {self.base_url} (la réponse n'est pas du JSON).") from None

    def health(self) -> dict:
        return self._request("GET", "/health")

    def models(self) -> list[dict]:
        """Catalogue des Modèles : ``{"id", "label", "description", "recommended", "served", "threshold"}``."""
        return self._request("GET", "/models")

    def all_tags(self, questions: list[str], model: str) -> list[list[dict]]:
        """Tous les Tags du Modèle ``model`` (un id de ``models()``) pour chaque Question, par confiance décroissante."""
        return self.all_tags_csv(to_csv(questions), model)[1]

    def all_tags_csv(self, csv_bytes: bytes, model: str, filename: str = "questions.csv") -> tuple[list[str], list[list[dict]]]:
        """Comme ``all_tags``, pour un fichier CSV envoyé tel quel (colonne ``question``, lu et validé par l'API) :
        renvoie les Questions lues par l'API, dans l'ordre du fichier, et leurs Tags."""
        body = self._request(
            "POST", "/predict/batch", params={"model": model, "threshold": 0},
            files={"file": (filename, csv_bytes, "text/csv")},
        )
        return [p["question"] for p in body["predictions"]], [p["tags"][model] for p in body["predictions"]]
