"""Télécharge les Modèles exportés depuis la release GitHub et les extrait dans ``models/``.

    python scripts/fetch_models.py            # TF-IDF + métadonnées (déploiement sans BERT)
    python scripts/fetch_models.py --bert     # tout, BERT compris

Utilisé par la commande de build de Render (voir render.yaml). Sans dépendance : bibliothèque standard seule.
L'URL de l'archive peut être changée avec la variable d'environnement ``MODELS_URL``.
"""

from __future__ import annotations

import argparse
import os
import shutil
import tempfile
import urllib.request
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_URL = "https://github.com/LStiffel/poc-to-prod-lab-1/releases/download/v1.0/models.zip"
AUTHOR = "STIFFEL_Leopold"  # = export.author de configs/config.yaml
LIGHT_FILES = {f"models/{AUTHOR}_metadata.json", f"models/{AUTHOR}_tfidf.joblib"}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--bert", action="store_true", help="extraire aussi BERT (≈ 210 Mo)")
    args = parser.parse_args()
    url = os.environ.get("MODELS_URL", DEFAULT_URL)

    with tempfile.TemporaryDirectory() as tmp:
        archive = Path(tmp) / "models.zip"
        print(f"Téléchargement de {url}", flush=True)
        with urllib.request.urlopen(url) as resp, archive.open("wb") as out:
            shutil.copyfileobj(resp, out, length=1 << 20)
        with zipfile.ZipFile(archive) as zf:
            members = [m for m in zf.namelist() if args.bert or m in LIGHT_FILES]
            missing = set() if args.bert else LIGHT_FILES - set(members)
            if missing:
                raise SystemExit(f"Fichiers absents de l'archive : {sorted(missing)}")
            zf.extractall(ROOT, members=members)
    for m in members:
        print(f"  {m}")


if __name__ == "__main__":
    main()
