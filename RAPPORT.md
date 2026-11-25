# Rapport — POC de Tagging de Questions

> Vocabulaire : voir [GLOSSARY.md](./GLOSSARY.md). Spécification : [SPEC.md](./SPEC.md).
> Résultats bruts : `results/*_val.json` (réglage) et `results/20261125-164720_test.json` (évaluation finale, unique).

**En bref.** Les deux Modèles battent les Baselines, mais aucun n'atteint l'écart visé. TF-IDF obtient **0,566** de micro-F1 sur le test, soit +9,1 points au-dessus de la Baseline mots-clés (objectif : +10). BERT obtient **0,551 ± 0,014**, soit **moins** que TF-IDF. Les deux tiennent la contrainte de latence. **Recommandation : passer TF-IDF en production**, en sachant que le plafond observé (≈ 0,55–0,57) tient surtout à l'entrée elle-même : un titre seul est un signal pauvre.

## 1. Critères de succès (fixés avant toute mesure)

| Critère | Seuil |
|---|---|
| TF-IDF réussit | micro-F1 test ≥ meilleure Baseline + 10 points |
| BERT vaut son coût | micro-F1 test (moyenne sur 3 graines) ≥ TF-IDF + 5 points ; sinon, TF-IDF en production |
| Latence | < 100 ms par Question sur CPU, pour chaque Modèle |

Pas de seuil absolu imposé (du type « F1 ≥ 0,6 »), faute de référence pour le fixer honnêtement.

## 2. Démarche

### Données et nettoyage
`data/stackoverflow_posts.csv` : 9 999 lignes au format long (une ligne par couple Question/Tag), 4 609 Questions, 681 Tags. Une Question se réduit à son titre (≈ 50 caractères en moyenne, ni corps ni code).

- 4 lignes au `tag_name` vide sont retirées.
- **La dernière Question du fichier est retirée.** Le fichier est coupé à exactement 10 000 lignes, donc ses Tags sont peut-être incomplets. Les données ne permettent pas de le vérifier (elle a des Tags en positions 0 et 1, ce qui est compatible avec les deux hypothèses), d'où le retrait par précaution. Cela concerne 1 Question sur 4 609.
- `tag_position` est ignoré.

### Vocabulaire de Tags
Les **50 Tags les plus fréquents** (paramètre `top_k_tags`). Les Questions sans aucun Tag connu sont retirées : il en reste **3 846 sur 4 608, soit une couverture de 83,5 %**. Les Tags inconnus d'une Question gardée sont ignorés. Le Vocabulaire est calculé sur tout le corpus, avant le découpage, comme le prévoit la spec. Les fréquences du jeu de test pèsent donc un peu dans le choix des 50 Tags : la fuite est négligeable, mais elle existe. Après ce filtrage, une Question porte en moyenne 1,45 Tag de référence.

### Découpage
70 / 15 / 15 au niveau de la Question, avec une **stratification multi-label itérative** (`iterative-stratification`, graine 42) : **2 682 / 578 / 586** Questions. Le même découpage sert pour les Baselines et les deux Modèles. Des tests (`tests/test_data.py`) vérifient l'absence de fuite, les proportions, la stratification par Tag et le déterminisme.

### Règle de décision (commune)
Chaque Modèle produit une probabilité par Tag. Un Tag est prédit si sa probabilité est ≥ un **seuil global**, réglé sur la validation (grille de 0,01 à 0,99) pour maximiser la micro-F1, séparément pour chaque Modèle et chaque graine. Si aucun Tag n'atteint le seuil, on prédit le Tag le plus probable : un Tagging n'est jamais vide (`src/tagging/decision.py`, testé).

### Baselines
- **Fréquence** : toujours `c#` et `php`.
- **Mots-clés** : un Tag est prédit si son nom apparaît comme un mot dans la Question. La recherche est insensible à la casse et gère `c#`, `c++`, `.net`, ainsi que les tirets écrits en espaces (`ruby on rails`). Sans correspondance, on prédit `c#`.

### Modèle 1 — TF-IDF + Régression Logistique One-vs-Rest
TF-IDF sur les mots, avec un découpage en tokens qui garde `c#`, `c++`, `.net` et `asp.net`, en option des n-grammes de caractères (2–5), puis une Régression Logistique One-vs-Rest. Grille réglée sur la validation :

| n-grammes de mots | n-grammes de caractères | C | micro-F1 val |
|---|---|---|---|
| (1,1) | non | 10 | 0,523 |
| (1,1) | oui | 10 | 0,539 |
| (1,2) | non | 10 | 0,511 |
| **(1,2)** | **oui** | **10** | **0,554** |
| (1,2) | oui | 30 | 0,553 |

La grille prévue, C ∈ {0,1 ; 1 ; 10}, a été **élargie à 30 et 100** parce que le meilleur C tombait sur son bord. C = 10 reste l'optimum. Seuil retenu : 0,26.

### Modèle 2 — BERT fine-tuné
`bert-base-uncased`, fine-tuning complet avec une tête de 50 sorties sigmoïde + BCE, `max_len` 64, batch 32, jusqu'à 10 epochs avec **arrêt anticipé sur la micro-F1 de validation** (patience 3, le meilleur epoch est conservé). Entraînement en fp16 sur la RTX 4060.

**Un problème rencontré, et sa correction.** Lors du premier entraînement, BERT restait bloqué à ≈ 0,16 de micro-F1 de validation, ce qui revient à prédire `c#` partout, quelle que soit la graine ou le learning rate. Diagnostic :
- les poids pré-entraînés se chargeaient correctement, et désactiver le fp16 ne changeait rien ;
- un test de sur-apprentissage sur 64 Questions échouait (3 % de bonnes réponses exactes après 150 pas).

Cause : les Tags sont très creux (≈ 3 % de positifs). Avec un biais nul, la tête démarre à p = 0,5 et le gradient sert d'abord à faire tomber les 50 sorties vers l'a priori, tandis que l'encodeur ne reçoit presque aucun signal. Correction (`src/tagging/bert_model.py`) :
1. le **biais de la tête est initialisé à logit(fréquence du Tag)** ;
2. la tête, initialisée aléatoirement, a un **learning rate dédié (1e-3)**.

Avec ces deux changements, le même test passe à 100 %. Le log du premier essai est conservé dans `results/bert_train_v1_stuck.log`.

Le learning rate de l'encodeur est réglé sur la validation avec la graine 0 :

| learning rate | micro-F1 val (graine 0) |
|---|---|
| 2e-5 | 0,520 |
| 3e-5 | 0,530 |
| **5e-5** | **0,560** |

Avec 5e-5 sur 3 graines : micro-F1 de validation de **0,561 ± 0,007**. 5e-5 est la borne haute de l'intervalle fixé par la spec, qui n'a pas été dépassée.

## 3. Évaluation (jeu de test, 586 Questions, une seule évaluation)

| | micro-F1 | macro-F1 | latence CPU / Question |
|---|---|---|---|
| Baseline fréquence | 0,145 | 0,009 | < 0,1 ms |
| Baseline mots-clés | 0,475 | 0,462 | 0,15 ms |
| **TF-IDF + LR** | **0,566** | **0,524** | **36 ms** |
| BERT (moyenne ± écart-type, 3 graines) | 0,551 ± 0,014 | 0,475 ± 0,024 | 65 ms (52 ms sur GPU) |

BERT par graine : 0,562 / 0,555 / 0,535. Les écarts-types sont des écarts-types d'échantillon (ddof = 1), recalculés à partir de ces valeurs : le JSON de test, produit avant la correction, contient l'écart-type de population (0,011). La latence est la médiane d'une prédiction sur **une** Question à la fois, comme en service, mesurée sur 200 Questions de test.

### Verdict sur les critères

| Critère | Résultat | Verdict |
|---|---|---|
| TF-IDF ≥ meilleure Baseline + 10 pts | 0,566 contre 0,475 + 0,10 = 0,575 (+9,1 pts) | ❌ **Non atteint**, de 0,9 point |
| BERT ≥ TF-IDF + 5 pts | 0,551 contre 0,566 + 0,05 = 0,616 (−1,5 pt) | ❌ **Non atteint**, d'où une recommandation TF-IDF |
| Latence TF-IDF < 100 ms CPU | 36 ms | ✅ |
| Latence BERT < 100 ms CPU | 65 ms | ✅ |

Lecture honnête de ces résultats :
- **Critère 1.** Avec 586 Questions de test, un écart de 2 à 3 points relève du bruit. Il manque 0,9 point : le critère n'est pas rempli, mais on ne peut pas non plus conclure que TF-IDF fait moins bien que prévu. Le gain sur la Baseline est réel (+9 points de micro-F1). Il est surtout net sur les Tags que la Baseline ne voit pas, dont le nom n'apparaît pas dans le titre : `ruby-on-rails` (0,12 → 0,64), `apache-flex` (0 → 0,80), `actionscript-3` (0 → 0,53), `c++` (0,59 → 0,81), `regex` (0,50 → 0,71).
- **Critère 2.** BERT ne fait pas mieux que TF-IDF. Sur 2 682 titres d'entraînement d'environ 8 mots, le signal dominant est lexical (le nom du langage ou d'un outil), et TF-IDF le capte déjà bien. BERT décroche nettement sur plusieurs Tags rares, où la F1 tombe à 0 (`performance`, `oop`, `xcode`), d'où sa macro-F1 plus basse.
- **BERT est peut-être un peu sous-entraîné.** Sur deux graines sur trois et avec lr = 2e-5, la F1 de validation montait encore à l'epoch 10, et le meilleur learning rate (5e-5) est la borne haute de l'intervalle fixé. Plus d'epochs ou un lr plus élevé pourraient faire gagner un ou deux points. Ce ne serait pas assez pour combler les 6,5 points qui manquent au critère 2.

### F1 par Tag (extrait, test)

| Tag | Mots-clés | TF-IDF | BERT (graine 0) |
|---|---|---|---|
| c# | 0,32 | 0,49 | 0,51 |
| php | 0,61 | 0,61 | 0,71 |
| java | 0,54 | 0,64 | 0,65 |
| javascript | 0,52 | 0,59 | 0,53 |
| iphone | 0,52 | 0,76 | 0,71 |
| .net | 0,34 | 0,38 | 0,28 |
| c++ | 0,59 | 0,81 | 0,63 |
| ruby-on-rails | 0,12 | 0,64 | 0,81 |
| ajax | 0,14 | 0,15 | 0,15 |
| string | 0,70 | 0,53 | 0,22 |
| performance | 0,67 | 0,67 | 0,00 |
| winapi | 0,00 | 0,00 | 0,00 |

Le détail des 50 Tags se trouve dans `results/20261125-164720_test.json` (`per_tag_f1`).

### Exemples d'erreurs (TF-IDF)

| Question | Tags de référence | Tagging |
|---|---|---|
| SQL Question ... should I use a Group By? | php, mysql, sql | sql |
| satchmo can't handle 500 error | django | python |
| Extending BitMap class. will addChild() accept subClasses? | actionscript-3, flash | c# |
| HTTPWebRequest, SSL end point validation and | .net | c# |
| Poor numpy.cross() performance | python, performance | performance |

Les erreurs se rangent en trois familles :
1. **des Tags absents du titre** (`php` pour une question SQL, `html` pour une question JavaScript), qu'aucun Modèle ne peut deviner sans le corps de la Question ;
2. **des confusions entre Tags voisins** (`c#` / `.net`, `django` / `python`) ;
3. **des connaissances implicites** (`addChild` est de l'ActionScript, `satchmo` est du Django), que le corpus d'entraînement, trop petit, n'apprend pas.

### Limite de couverture
Avec 50 Tags, **16,5 % des Questions n'ont aucun Tag connu**. Elles sont exclues de l'entraînement **et de l'évaluation**. Les scores ci-dessus valent donc pour les Questions qui relèvent du Vocabulaire de Tags. En service, ces 16,5 % recevraient de toute façon un Tagging, forcément faux.

## 4. Proposition de passage en production

**Modèle retenu : TF-IDF + Régression Logistique.** Il est plus précis que BERT sur ce corpus (+1,5 point de micro-F1, +4,8 points de macro-F1), deux fois plus rapide sur CPU, ne demande pas de GPU, pèse quelques Mo contre ≈ 440 Mo et se réentraîne en quelques secondes.

- **Service.** Un microservice d'inférence (par ex. FastAPI) qui charge `tfidf.joblib` et son seuil, et expose `POST /tags {question} -> {tags}`. Il est conteneurisé (Docker) et sans état, donc réplicable horizontalement. La règle de décision (`decision.py`) est embarquée telle quelle.
- **Versionnement et suivi des expériences.** Les fichiers JSON de `results/` sont remplacés par **MLflow** : paramètres, métriques, seuil, artefact du modèle et version du découpage. Le registre de modèles sert à promouvoir une version.
- **Réentraînement.** Il est périodique (par ex. mensuel) ou déclenché par une alerte de dérive, avec la même CLI (`python -m tagging.cli tfidf`). La promotion n'a lieu que si la micro-F1 sur un jeu de test récent est au moins égale à celle du modèle en place. **Le corpus doit être agrandi** : avec 4 600 Questions, les Tags rares ont moins de 40 exemples.
- **Suivi en service.**
  - Dérive des entrées : longueur des Questions, part de tokens hors vocabulaire TF-IDF.
  - Dérive des sorties : distribution des Tags prédits, part des Taggings obtenus par repli sur le Tag le plus probable (un bon indicateur de Questions hors domaine).
  - Qualité réelle : comparaison avec les Tags finalement choisis par les utilisateurs.
  - Latence p50 / p95.
- **Tags hors vocabulaire.**
  - Étendre K à 100 Tags (90 % de couverture), en surveillant la F1 des Tags les plus rares.
  - Ajouter une sortie « aucun Tag sûr » quand la probabilité maximale est très basse, plutôt que de forcer un Tag.
  - Recalculer le Vocabulaire à chaque réentraînement.
- **Améliorations prioritaires du Modèle.** L'entrée compte plus que le Modèle : ajouter le **corps de la Question** est le levier attendu le plus fort. Viennent ensuite les seuils par Tag et des modèles orientés code (`codebert`), hors périmètre de ce POC. BERT ne sera à réévaluer qu'avec plus de données et le corps des Questions.

## 5. Modèles livrés (`models/`)

| Fichier | Contenu | Taille |
|---|---|---|
| `STIFFEL_Leopold_tfidf.joblib` | Modèle ML : `Pipeline` scikit-learn (TF-IDF mots 1–2 + caractères 2–5, Régression Logistique OvR, C = 10), rechargeable avec scikit-learn seul | 23 Mo |
| `STIFFEL_Leopold_bert/` | Modèle DL : `bert-base-uncased` fine-tuné, format Hugging Face, poids stockés en fp16 | 210 Mo |
| `STIFFEL_Leopold_metadata.json` | Vocabulaire de Tags (ordre des 50 sorties), seuils de décision, hyperparamètres | 4 Ko |

- **BERT livré : la graine 2.** C'est la meilleure des 3 graines en validation (micro-F1 0,569), choisie sans regarder le test. Sur le test, elle obtient 0,535, ce qui en fait la moins bonne des trois et illustre le bruit entre graines évoqué plus haut.
- Le stockage en fp16 divise la taille par deux **sans perte** : la micro-F1 de validation est identique (0,5689), et les poids sont rechargés en fp32 pour l'inférence.
- Les Modèles sortent des probabilités par Tag. La règle de décision (seuil du JSON + au moins un Tag) s'applique ensuite.

```bash
python -m tagging.cli predict --question "How to parse JSON in Python?" --question "LINQ group by in C#"
# {"question": "How to parse JSON in Python?", "tfidf": ["python"], "bert": ["python"]}
# {"question": "LINQ group by in C#", "tfidf": ["c#", "linq"], "bert": ["c#", "linq"]}
```

Sans le paquet `tagging` :

```python
import json, joblib, numpy as np, torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer
meta = json.load(open("models/STIFFEL_Leopold_metadata.json", encoding="utf-8"))
tfidf = joblib.load("models/STIFFEL_Leopold_tfidf.joblib")
proba = tfidf.predict_proba(["How to parse JSON in Python?"])          # (1, 50), même ordre que meta["vocabulary"]
tok = AutoTokenizer.from_pretrained("models/STIFFEL_Leopold_bert")
bert = AutoModelForSequenceClassification.from_pretrained("models/STIFFEL_Leopold_bert", dtype=torch.float32)
proba = torch.sigmoid(bert(**tok(["How to parse JSON in Python?"], return_tensors="pt")).logits)
```

## 6. Reproduire

```bash
python -m venv .venv && .venv/Scripts/activate
pip install -r requirements.txt --extra-index-url https://download.pytorch.org/whl/cu126
pip install -e .
pytest                                # tests du découpage, de la règle de décision et des métriques
python -m tagging.cli data            # statistiques après nettoyage
python -m tagging.cli baselines       # validation
python -m tagging.cli tfidf           # grille + seuil (validation), sauvegarde du Modèle
python -m tagging.cli bert            # réglage du learning rate + 3 graines (validation), ≈ 25 min sur RTX 4060
python -m tagging.cli test            # évaluation finale (une seule fois ; refusée ensuite sans --force)
python -m tagging.cli export          # Modèles livrables dans models/ (BERT de meilleure graine, fp16)
```
