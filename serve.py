"""Sert l'app Streamlit et l'API de Tagging dans un seul processus, sur un seul port.

    streamlit run serve.py                       # http://localhost:8501, doc de l'API sur /api/docs

L'API (``tagging.api``) est montée sous ``/api`` (``/api/health``, ``/api/predict/...``, ``/api/docs``) ;
l'app Streamlit (``streamlit_app.py``) est servie à la racine et appelle l'API sur ce même serveur.
Un seul service suffit ainsi sur Render, et les Modèles ne sont chargés qu'une fois, par l'API.
"""

from __future__ import annotations

from contextlib import asynccontextmanager
from pathlib import Path

import streamlit as st
from starlette.routing import Mount

from tagging.api import create_app

api = create_app()


@asynccontextmanager
async def lifespan(_app):
    # Starlette ne lance pas le lifespan d'une app montée : on charge ici les Modèles de l'API
    async with api.router.lifespan_context(api):
        yield None


app = st.App(Path(__file__).with_name("streamlit_app.py"), routes=[Mount("/api", app=api)], lifespan=lifespan)
