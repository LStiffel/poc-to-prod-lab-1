"""Télécharge les Modèles exportés depuis la release GitHub et les extrait dans ``models/``.

    python scripts/fetch_models.py            # TF-IDF + métadonnées (déploiement sans BERT)
    python scripts/fetch_models.py --bert     # tout, BERT compris

Utilisé par la commande de build de Render (voir render.yaml). L'URL de l'archive est ``deploy.models_url``
de configs/config.yaml (versionnée avec le code : un commit déploie les Modèles qu'il désigne) ; la variable
d'environnement ``MODELS_URL`` permet de la remplacer ponctuellement.
"""

from __future__ import annotations

import argparse
import os
import shutil
import tempfile
import urllib.request
import zipfile
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--bert", action="store_true", help="extraire aussi BERT (≈ 210 Mo)")
    args = parser.parse_args()
    cfg = yaml.safe_load((ROOT / "configs" / "config.yaml").read_text(encoding="utf-8"))
    url = os.environ.get("MODELS_URL", cfg["deploy"]["models_url"])
    author = cfg["export"]["author"]
    light_files = {f"models/{author}_metadata.json", f"models/{author}_tfidf.joblib"}

    with tempfile.TemporaryDirectory() as tmp:
        archive = Path(tmp) / "models.zip"
        print(f"Téléchargement de {url}", flush=True)
        with urllib.request.urlopen(url) as resp, archive.open("wb") as out:
            shutil.copyfileobj(resp, out, length=1 << 20)
        with zipfile.ZipFile(archive) as zf:
            members = [m for m in zf.namelist() if args.bert or m in light_files]
            missing = set() if args.bert else light_files - set(members)
            if missing:
                raise SystemExit(f"Fichiers absents de l'archive : {sorted(missing)}")
            zf.extractall(ROOT, members=members)
    for m in members:
        print(f"  {m}")


if __name__ == "__main__":
    main()
