# POC to Prod — Lab 1 : Tagging de Questions Stack Overflow

Deux modèles NLP qui prennent le titre d'une Question Stack Overflow et prédisent ses Tags, parmi les 50 Tags les plus fréquents :

- **ML** : TF-IDF (mots 1–2 + caractères 2–5) + Régression Logistique One-vs-Rest (scikit-learn)
- **DL** : `bert-base-uncased` fine-tuné (Hugging Face Transformers)

| Modèle (jeu de test, 586 Questions) | micro-F1 | macro-F1 | latence CPU / Question |
|---|---|---|---|
| Baseline mots-clés | 0,475 | 0,462 | 0,15 ms |
| **TF-IDF + LR** | **0,566** | **0,524** | 36 ms |
| BERT (3 graines) | 0,551 ± 0,014 | 0,475 ± 0,024 | 65 ms |

La démarche, l'analyse des résultats et la proposition de passage en production sont détaillées dans [RAPPORT.md](RAPPORT.md). Le cadrage est dans [SPEC.md](SPEC.md) et le vocabulaire dans [GLOSSARY.md](GLOSSARY.md).

## 1. Installation

Python ≥ 3.11.

```bash
git clone https://github.com/LStiffel/poc-to-prod-lab-1.git
cd poc-to-prod-lab-1
python -m venv .venv
.venv/Scripts/activate            # Windows ; sous Linux/macOS : source .venv/bin/activate
pip install -r requirements.txt --extra-index-url https://download.pytorch.org/whl/cu126
pip install -e .
```

`requirements.txt` épingle PyTorch en build CUDA 12.6. Sans GPU NVIDIA, installer d'abord PyTorch CPU (`pip install torch --index-url https://download.pytorch.org/whl/cpu`), puis les autres dépendances en retirant la ligne `torch` de `requirements.txt`. L'inférence (`predict`) tourne sur CPU.

## 2. Obtenir les modèles

Les modèles ne sont pas versionnés dans git (`models/` est dans `.gitignore`, BERT pèse 210 Mo). Deux façons de les avoir :

### Option A : télécharger les modèles entraînés

Ils sont publiés dans la release [v1.0](https://github.com/LStiffel/poc-to-prod-lab-1/releases/tag/v1.0). Décompresser l'archive à la racine du repo :

```bash
curl -L -o models.zip https://github.com/LStiffel/poc-to-prod-lab-1/releases/download/v1.0/models.zip
unzip models.zip                  # Windows PowerShell : Expand-Archive models.zip -DestinationPath .
```

On obtient :

| Fichier | Contenu | Taille |
|---|---|---|
| `models/STIFFEL_Leopold_tfidf.joblib` | `Pipeline` scikit-learn TF-IDF + Régression Logistique, rechargeable avec scikit-learn seul | 23 Mo |
| `models/STIFFEL_Leopold_bert/` | BERT fine-tuné, format Hugging Face, poids en fp16 (rechargés en fp32) | 210 Mo |
| `models/STIFFEL_Leopold_metadata.json` | Vocabulaire des 50 Tags (ordre des sorties), seuils de décision, hyperparamètres | 4 Ko |

### Option B : réentraîner

Les données sont dans `data/` ; le corpus est la concaténation des sources listées dans `data.sources` de la config (voir §5). Les commandes s'enchaînent dans cet ordre ; les hyperparamètres sont dans [configs/config.yaml](configs/config.yaml).

```bash
python -m tagging.cli data        # statistiques du corpus après nettoyage et découpage
python -m tagging.cli baselines   # Baselines sur la validation
python -m tagging.cli tfidf       # grille TF-IDF + réglage du seuil (validation)
python -m tagging.cli bert        # learning rate + 3 graines (validation), ≈ 25 min sur RTX 4060 ; GPU conseillé
python -m tagging.cli test        # évaluation finale sur le test (une seule fois, sinon --force)
python -m tagging.cli export      # écrit les modèles livrables dans models/
```

Les modèles intermédiaires vont dans `results/models/`, les scores dans `results/*.json`. `export` garde la graine BERT la meilleure en validation et vérifie que l'export fp16 donne la même micro-F1.

`bert` écrit un checkpoint par run dans `results/checkpoints/bert_lr<lr>_seed<graine>/` : `last.pt` (état complet à la fin de chaque epoch : poids, optimizer, scheduler, RNG, early stopping) et `best.pt` (meilleurs poids en validation). Si la commande est interrompue, la relancer reprend après la dernière epoch terminée et saute les runs déjà finis ; `--restart` efface les checkpoints et réentraîne tout. Compter ≈ 1,7 Go de disque par run en cours, ≈ 0,45 Go par run fini (l'état de l'optimizer est alors supprimé).

## 3. Tester les modèles

### Prédire des Tags

```bash
python -m tagging.cli predict --question "How to parse JSON in Python?" --question "LINQ group by in C#"
```

```
{"question": "How to parse JSON in Python?", "tfidf": ["python"], "bert": ["python"]}
{"question": "LINQ group by in C#", "tfidf": ["c#", "linq"], "bert": ["c#", "linq"]}
```

Règle de décision commune : on garde les Tags dont la probabilité dépasse le seuil du JSON de métadonnées ; si aucun ne le dépasse, on garde le Tag le plus probable.

### Frontend (Streamlit) et API, sur un seul serveur

```bash
streamlit run serve.py   # venv activé (voir Installation)
```

`serve.py` sert dans un seul processus, sur un seul port, l'app Streamlit et l'API de Tagging :

| URL | Contenu |
|---|---|
| http://localhost:8501 | app Streamlit |
| http://localhost:8501/api/docs | documentation interactive de l'API (Swagger), aussi accessible par un lien dans la barre latérale |
| http://localhost:8501/api/health, `/api/predict/...` | routes de l'API (voir plus bas) |

L'app Streamlit est un **client de l'API** : elle ne charge aucun Modèle, elle envoie les Questions saisies à `/api/predict/batch` (en CSV), ou, dans l'onglet « Importer un fichier CSV », le fichier choisi tel quel (colonne `question`, mêmes règles que l'API ci-dessous) ; les Tags affichés se téléchargent en CSV et lit `/api/health` pour savoir quels Modèles sont servis et quels sont leurs seuils réglés. Les Modèles ne sont chargés qu'une fois, par l'API, au démarrage. Pour viser une API lancée ailleurs : `TAGGING_API_URL=http://hôte:port streamlit run streamlit_app.py` ; si l'API est injoignable, l'app l'affiche.

Dans l'app, Une Question par ligne (256 max, 1 000 caractères max chacune) : elle affiche côte à côte les Tags TF-IDF et BERT avec leur confiance, en vert ceux prédits par les deux. La barre latérale propose une liste déroulante pour choisir le Modèle (les deux, TF-IDF + LR seul ou BERT seul). Quand BERT n'est pas servi (sur Render, ou si les métadonnées n'ont pas de section `bert`), ses options restent dans la liste, marquées « indisponible ici », et TF-IDF répond à sa place, avec un avertissement. Chaque Modèle n'est demandé à l'API qu'à sa première sélection. La barre latérale règle aussi l'affichage : un slider de seuil de confiance par Modèle (par défaut, le seuil réglé sur la validation), le nombre maximum de Tags par Question (5 par défaut, 10 max) et l'affichage de la confiance ; l'app demande à l'API tous les Tags avec leur confiance (`threshold=0`), une fois par Modèle, et ces réglages les filtrent sans rappeler l'API.

### API (FastAPI)

L'API sert le frontend et tout autre programme qui veut intégrer le Tagging. Avec `serve.py`, elle est sous `/api` (en local comme sur Render). Pour la lancer seule :

```bash
python -m uvicorn tagging.api:app --app-dir src --port 8000   # doc sur http://127.0.0.1:8000/docs
```

Les Modèles de `models/` sont chargés au démarrage (quelques secondes). Pour utiliser un autre fichier de métadonnées, définir `TAGGING_METADATA`. Les exemples ci-dessous visent l'API lancée seule ; avec `serve.py`, remplacer `http://127.0.0.1:8000` par `http://localhost:8501/api`.

| Route | Entrée | Réponse |
|---|---|---|
| `GET /health` | — | `{"status": "ok", "models": {"tfidf", "bert"}, "thresholds": {...}, "vocabulary_size"}` |
| `POST /predict/single` | JSON `{"question": "..."}` | `{"question", "tfidf": [Tags], "bert": [Tags] ou null}` |
| `POST /predict/batch` | fichier CSV (multipart, champ `file`), colonne `question`, 1 à 256 lignes | `{"predictions": [...]}`, dans l'ordre du fichier |

Chaque Tag est `{"tag", "confidence"}`, par confiance décroissante. Les deux routes de prédiction acceptent trois paramètres de requête facultatifs (dans `/docs`, `model` s'affiche en liste déroulante) :

- `model` (`both` par défaut, `tfidf` ou `bert`) : Modèle(s) à interroger ; le champ du Modèle non demandé vaut `null`. `model=bert` renvoie une erreur 503 si BERT n'est pas servi ; avec `both`, `bert` vaut alors `null` ;

- `threshold` (0 à 1) : seuil de confiance, qui remplace pour les deux Modèles le seuil réglé sur la validation ;
- `top_k` (≥ 1) : nombre maximum de Tags par Question (par défaut, pas de limite).

Le Tag le plus probable est toujours gardé, même sous le seuil : un Tagging n'est jamais vide.

```bash
curl http://127.0.0.1:8000/health
# {"status":"ok","models":{"tfidf":true,"bert":false},"thresholds":{"tfidf":0.11,"bert":null},"vocabulary_size":50}

curl -X POST "http://127.0.0.1:8000/predict/single?top_k=3" -H "Content-Type: application/json" \
     -d '{"question": "How to center a div with CSS?"}'
# {"question":"How to center a div with CSS?","tfidf":[{"tag":"css","confidence":1.0},{"tag":"html","confidence":0.9198},
#  {"tag":"javascript","confidence":0.2218}],"bert":null}

# questions.csv :  id,question
#                  1,How do I parse JSON in Python?
#                  2,LINQ group by in C#
curl -X POST "http://127.0.0.1:8000/predict/batch?threshold=0.2" -F "file=@questions.csv"
# {"predictions":[{"question":"How do I parse JSON in Python?","tfidf":[{"tag":"python","confidence":1.0}],"bert":null},
#                 {"question":"LINQ group by in C#","tfidf":[{"tag":"c#","confidence":1.0}],"bert":null}]}
```

Le CSV doit être en UTF-8 (BOM accepté), avec une ligne d'en-tête contenant `question` ; les autres colonnes sont ignorées, comme les lignes vides. Sont refusés avec une erreur 422 : une Question vide ou de plus de 1 000 caractères, un lot vide ou de plus de 256 Questions, un CSV sans colonne `question` ou mal encodé, un `threshold` hors de [0, 1] ou un `top_k` < 1. Un fichier de plus de 2 Mo est refusé avec une erreur 413.

### Sans le paquet `tagging`

```python
import json, joblib, numpy as np, torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

meta = json.load(open("models/STIFFEL_Leopold_metadata.json", encoding="utf-8"))
vocab = meta["vocabulary"]
questions = ["How to parse JSON in Python?"]

def decide(proba, threshold):
    keep = proba >= threshold
    keep[np.arange(len(proba)), proba.argmax(1)] = True   # au moins un Tag
    return [[vocab[j] for j in np.flatnonzero(row)] for row in keep]

tfidf = joblib.load("models/STIFFEL_Leopold_tfidf.joblib")
print(decide(tfidf.predict_proba(questions), meta["tfidf"]["threshold"]))

tok = AutoTokenizer.from_pretrained("models/STIFFEL_Leopold_bert")
bert = AutoModelForSequenceClassification.from_pretrained("models/STIFFEL_Leopold_bert", dtype=torch.float32).eval()
with torch.no_grad():
    enc = tok(questions, truncation=True, max_length=meta["bert"]["max_len"], padding=True, return_tensors="pt")
    proba = torch.sigmoid(bert(**enc).logits).numpy()
print(decide(proba, meta["bert"]["threshold"]))
```

### Tests unitaires

```bash
pytest
```

Ils couvrent le découpage des données, la règle de décision, les métriques, les checkpoints BERT, l'API, son client, le frontend Streamlit (contre une vraie API lancée dans un thread) et `serve.py`.

## 4. Déploiement sur Render

L'app Streamlit et l'API sont déployées ensemble, en **un seul service** [Render](https://render.com) (offre Free), par le blueprint [render.yaml](render.yaml) : l'app à la racine de l'URL du service, l'API sous `/api` (doc sur `/api/docs`).

**Seul TF-IDF + LR est servi.** L'offre Free donne 512 Mo de RAM, et le service avec BERT en occupe ≈ 1,2 Go (BERT fp32 seul : 440 Mo). Le déploiement définit donc `TAGGING_BERT=0` : BERT n'est pas chargé, `/api/health` indique `"bert": false` et l'app le marque « indisponible ici ». TF-IDF est de toute façon le Modèle recommandé (meilleure micro-F1 et macro-F1, latence plus faible).

Ce que fait Render à chaque push sur `main` :

1. installe [requirements-deploy.txt](requirements-deploy.txt) : Streamlit, FastAPI et scikit-learn, sans PyTorch ni Transformers ;
2. `python scripts/fetch_models.py` télécharge l'archive désignée par `deploy.models_url` de [configs/config.yaml](configs/config.yaml) (une release GitHub) et n'en extrait que le `.joblib` TF-IDF et les métadonnées ;
3. lance `streamlit run serve.py --server.port $PORT --server.address 0.0.0.0 --server.headless true` ; le health check de Render interroge `/api/health`, qui ne répond qu'une fois les Modèles chargés.

Mise en place (une seule fois) : sur le dashboard Render, **New → Blueprint**, choisir ce repo GitHub, valider. L'offre Free met le service en veille après 15 min sans requête ; le premier appel suivant prend alors ≈ 1 min.

Pour reproduire le déploiement en local :

```bash
TAGGING_BERT=0 streamlit run serve.py   # PowerShell : $env:TAGGING_BERT="0"
```

## 5. Réentraîner TF-IDF sur de nouvelles données

Une seule commande fait tout, depuis la machine de développement :

```bash
python -m tagging.cli retrain-tfidf --publish v1.1
```

1. **corpus** : charge toutes les sources de `data.sources` (config), recalcule le Vocabulaire des 50 Tags et le découpage ;
2. **grille TF-IDF** sur la validation, réglage du seuil ;
3. **test** : Baselines et TF-IDF, avec la micro-F1 par source (BERT n'est pas évalué) ;
4. **contrôle qualité** : si TF-IDF ne bat pas la meilleure Baseline, la commande s'arrête et rien n'est exporté ni publié ;
5. **export** dans `models/` et archive `dist/models.zip` ;
6. **publication** : release GitHub `v1.1` avec l'archive et les scores, `deploy.models_url` mis à jour, commit et push sur la branche courante. Render redéploie avec les nouveaux Modèles.

Sans `--publish`, la commande s'arrête après l'étape 5 : pour regarder les scores avant de décider. Il faut `gh` connecté (`gh auth login`) ; la commande vérifie avant d'entraîner que la release n'existe pas déjà.

**Ajouter des données** : déposer le CSV dans `data/` et l'ajouter à `data.sources`. Deux formats sont lus :

| `format` | Structure | Exemple |
|---|---|---|
| `long` | une ligne par couple Question/Tag, séparateur `,` | `post_id,tag_name,tag_id,tag_position,title` |
| `wide` | une ligne par Question, séparateur `;` | `question;tag1;tag2;tag3;tag4;tag5` |

Une Question dont le titre existe déjà dans une source précédente n'est gardée qu'une fois.

**BERT** : si le nouveau corpus change le Vocabulaire, l'ancien BERT ne correspond plus aux Tags. L'export le retire alors des métadonnées et l'API répond `"bert": null` (et `/health` indique `"bert": false`) et l'app Streamlit marque BERT « indisponible ici » dans la liste des Modèles, en local comme sur Render. Pour le réintégrer : `bert` puis `export` (sans `--models tfidf`).

**Revenir en arrière** : remettre l'URL de la release précédente dans `deploy.models_url`, commit, push.

**Jeu de test** : un marqueur par corpus (`results/test_markers/<empreinte>.txt`) empêche `test` de réévaluer deux fois le même jeu sans `--force`. Un nouveau corpus a un nouveau test.

## Structure

```
configs/config.yaml   hyperparamètres, découpage, chemins
data/                 corpus Stack Overflow : stackoverflow_posts.csv (format long), stackoverflow_questions.csv (wide, récent)
notebooks/            exploration des données
src/tagging/          code : données, Baselines, TF-IDF, BERT, décision, évaluation, CLI, API et son client
serve.py              app Streamlit + API sur un seul serveur (déployé sur Render)
streamlit_app.py      frontend Streamlit, client de l'API
tests/                tests unitaires
scripts/              téléchargement des Modèles depuis la release (build Render)
results/              scores de validation et de test (JSON), logs d'entraînement
models/               modèles exportés (non versionné, voir « Obtenir les modèles »)
```
