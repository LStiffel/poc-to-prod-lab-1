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

### Frontend (Streamlit)

```bash
streamlit run streamlit_app.py   # venv activé (voir Installation)
```

L'app s'ouvre sur http://localhost:8501. Une Question par ligne (256 max, 1 000 caractères max chacune) : elle affiche côte à côte les Tags TF-IDF et BERT, en vert ceux prédits par les deux. Les Modèles sont chargés une fois, au premier affichage. Elle appelle `Predictor` directement, sans passer par l'API.

### API (FastAPI)

```bash
python -m uvicorn tagging.api:app --app-dir src --port 8000   # venv activé (voir Installation)
```

Les Modèles de `models/` sont chargés au démarrage (quelques secondes). L'API n'est pas déployée : elle sert en local, pour intégrer le Tagging à un autre programme. La documentation interactive est sur http://127.0.0.1:8000/docs. Pour utiliser un autre fichier de métadonnées, définir `TAGGING_METADATA`.

| Route | Corps | Réponse |
|---|---|---|
| `POST /predict/single` | `{"question": "..."}` | `{"question", "tfidf": [Tags], "bert": [Tags]}` |
| `POST /predict/batch` | `{"questions": ["...", ...]}` (1 à 256) | `{"predictions": [...]}`, dans l'ordre reçu |

```bash
curl -X POST http://127.0.0.1:8000/predict/single -H "Content-Type: application/json" \
     -d '{"question": "How to center a div with CSS?"}'
# {"question":"How to center a div with CSS?","tfidf":["html","css"],"bert":["css"]}

curl -X POST http://127.0.0.1:8000/predict/batch -H "Content-Type: application/json" \
     -d '{"questions": ["NullPointerException in Java Android app", "LINQ group by in C#"]}'
# {"predictions":[{"question":"NullPointerException in Java Android app","tfidf":["java","android"],"bert":["java","android"]},
#                 {"question":"LINQ group by in C#","tfidf":["c#","linq"],"bert":["c#","linq"]}]}
```

Une Question vide, de plus de 1 000 caractères, ou un lot vide ou de plus de 256 Questions est refusé avec une erreur 422.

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

Ils couvrent le découpage des données, la règle de décision, les métriques, les checkpoints BERT, l'API et le frontend Streamlit.

## 4. Déploiement sur Render

Le frontend Streamlit est déployé sur [Render](https://render.com) (offre Free) par le blueprint [render.yaml](render.yaml).

**Seul TF-IDF + LR est servi.** L'offre Free donne 512 Mo de RAM, et le service avec BERT en occupe ≈ 1,2 Go (BERT fp32 seul : 440 Mo). Le déploiement définit donc `TAGGING_BERT=0` : BERT n'est pas chargé et l'app masque sa colonne. TF-IDF est de toute façon le Modèle recommandé (meilleure micro-F1 et macro-F1, latence plus faible).

Ce que fait Render à chaque push sur `main` :

1. installe [requirements-deploy.txt](requirements-deploy.txt) : Streamlit et scikit-learn, sans PyTorch ni Transformers ;
2. `python scripts/fetch_models.py` télécharge l'archive désignée par `deploy.models_url` de [configs/config.yaml](configs/config.yaml) (une release GitHub) et n'en extrait que le `.joblib` TF-IDF et les métadonnées ;
3. lance `streamlit run streamlit_app.py --server.port $PORT --server.address 0.0.0.0 --server.headless true` ; le health check de Render interroge `/_stcore/health`.

Mise en place (une seule fois) : sur le dashboard Render, **New → Blueprint**, choisir ce repo GitHub, valider. L'offre Free met le service en veille après 15 min sans requête ; le premier appel suivant prend alors ≈ 1 min.

Pour reproduire le déploiement en local :

```bash
TAGGING_BERT=0 streamlit run streamlit_app.py   # PowerShell : $env:TAGGING_BERT="0"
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

**BERT** : si le nouveau corpus change le Vocabulaire, l'ancien BERT ne correspond plus aux Tags. L'export le retire alors des métadonnées et l'API répond `"bert": null` et l'app Streamlit masque la colonne BERT, en local comme sur Render. Pour le réintégrer : `bert` puis `export` (sans `--models tfidf`).

**Revenir en arrière** : remettre l'URL de la release précédente dans `deploy.models_url`, commit, push.

**Jeu de test** : un marqueur par corpus (`results/test_markers/<empreinte>.txt`) empêche `test` de réévaluer deux fois le même jeu sans `--force`. Un nouveau corpus a un nouveau test.

## Structure

```
configs/config.yaml   hyperparamètres, découpage, chemins
data/                 corpus Stack Overflow : stackoverflow_posts.csv (format long), stackoverflow_questions.csv (wide, récent)
notebooks/            exploration des données
src/tagging/          code : données, Baselines, TF-IDF, BERT, décision, évaluation, CLI, API
streamlit_app.py      frontend Streamlit (déployé sur Render)
tests/                tests unitaires
scripts/              téléchargement des Modèles depuis la release (build Render)
results/              scores de validation et de test (JSON), logs d'entraînement
models/               modèles exportés (non versionné, voir « Obtenir les modèles »)
```
