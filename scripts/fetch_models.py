"""Télécharge les Modèles exportés depuis la release GitHub et les extrait dans ``models/``.

    python scripts/fetch_models.py            # métadonnées + Modèles à servir
    python scripts/fetch_models.py --all      # tous les Modèles des métadonnées, BERT compris

Aucun Modèle n'est écrit ici : les fichiers à extraire sont ceux (``file`` ou ``dir``) des Modèles des métadonnées
de l'archive, choisis par la même règle que l'API (``enabled``, ou la variable ``TAGGING_MODELS``).

Utilisé par la commande de build de Render (voir render.yaml), après l'installation du paquet ``tagging``.
L'URL de l'archive est ``deploy.models_url`` de configs/config.yaml (versionnée avec le code : un commit déploie
les Modèles qu'il désigne) ; la variable d'environnement ``MODELS_URL`` permet de la remplacer ponctuellement.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import tempfile
import urllib.request
import zipfile
from pathlib import Path

import yaml

from tagging.predictor import enabled_models, model_path, model_sections, models_to_load

ROOT = Path(__file__).resolve().parents[1]


def members_to_extract(zf: zipfile.ZipFile, metadata: str, everything: bool = False) -> list[str]:
    """Métadonnées et fichiers des Modèles à servir (``everything`` : de tous les Modèles). ``SystemExit`` si
    l'archive est incomplète ou si aucun Modèle n'est à servir : le build échoue, l'ancien déploiement reste."""
    names = [n for n in zf.namelist() if not n.endswith("/")]
    if metadata not in names:
        raise SystemExit(f"Métadonnées absentes de l'archive : {metadata}")
    sections = model_sections(json.loads(zf.read(metadata)))
    chosen = list(sections) if everything else models_to_load(sections, enabled_models())
    if not chosen:
        raise SystemExit(f"Aucun Modèle à servir (Modèles des métadonnées : {', '.join(sections) or 'aucun'}).")
    folder = metadata.rpartition("/")[0]
    members = [metadata]
    for m in chosen:
        path = f"{folder}/{model_path(sections[m])}"
        found = [n for n in names if n == path or n.startswith(f"{path}/")]
        if not found:
            raise SystemExit(f"Fichiers du Modèle {m} absents de l'archive : {path}")
        members += found
    return list(dict.fromkeys(members))  # deux Modèles peuvent partager un fichier


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--all", action="store_true", help="extraire tous les Modèles, même non servis (BERT ≈ 210 Mo)")
    args = parser.parse_args()
    cfg = yaml.safe_load((ROOT / "configs" / "config.yaml").read_text(encoding="utf-8"))
    url = os.environ.get("MODELS_URL", cfg["deploy"]["models_url"])
    metadata = f"{cfg['export']['dir']}/{cfg['export']['author']}_metadata.json"

    with tempfile.TemporaryDirectory() as tmp:
        archive = Path(tmp) / "models.zip"
        print(f"Téléchargement de {url}", flush=True)
        with urllib.request.urlopen(url) as resp, archive.open("wb") as out:
            shutil.copyfileobj(resp, out, length=1 << 20)
        with zipfile.ZipFile(archive) as zf:
            members = members_to_extract(zf, metadata, everything=args.all)
            zf.extractall(ROOT, members=members)
    for m in members:
        print(f"  {m}")


if __name__ == "__main__":
    main()
