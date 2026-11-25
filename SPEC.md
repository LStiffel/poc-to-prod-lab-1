# Spécification — POC de Tagging de Questions (Lab1)

> Statut : **implémentée** le 2026-11-25 — résultats et écarts dans [RAPPORT.md](./RAPPORT.md).
> Vocabulaire : voir [GLOSSARY.md](./GLOSSARY.md). Les termes en gras (**Question**, **Tag**, **Tagging**, **Vocabulaire de Tags**, **Modèle**, **Baseline**, **Tags de référence**) y sont définis.

## 1. Objectif

Consigne (`Assignement.txt`) : deux Modèles NLP qui prennent une **Question** en entrée et produisent des **Tags** en sortie :

1. un Modèle de Machine Learning classique ;
2. un Modèle de Deep Learning : BERT fine-tuné.

Périmètre : **POC uniquement**. Pas d'API ni de déploiement à ce stade, mais un code organisé, en suivant les recommandations « production-ready » du cours. Le POC doit contenir les 4 éléments d'un bon POC vus en cours : critères de succès, démarche documentée, évaluation, proposition de passage en production.

## 2. Données

Fichier : `stackoverflow_posts.csv`, au format long (une ligne par couple question/tag).

| Colonne | Contenu |
|---|---|
| `post_id` | identifiant de la Question |
| `tag_name` | nom du Tag |
| `tag_id` | identifiant du Tag |
| `tag_position` | rang du Tag dans la Question (0–4) : **ignoré** |
| `title` | texte de la Question (titre seul) |

Constats de l'exploration :
- 9 999 lignes, **4 609 Questions**, **681 Tags** différents.
- De 1 à 5 Tags par Question, **2,2 en moyenne**.
- Titres de 15 à 150 caractères, **≈ 50 en moyenne**. Il n'y a ni corps ni code.
- **4 lignes ont un `tag_name` vide** : à retirer.
- Le fichier fait exactement 10 000 lignes (en-tête compris), donc **la dernière Question est peut-être tronquée** (Tags manquants) : à vérifier, et à retirer si c'est le cas.
- Distribution très déséquilibrée :

| Top-K Tags | Questions couvertes (≥ 1 Tag dans le top) | Effectif du K-ième Tag |
|---|---|---|
| 10 | 56 % | 190 |
| 20 | 71 % | 90 |
| **50** | **83,5 %** | **33** |
| 100 | 90 % | 17 |

Tags les plus fréquents : `c#` (505), `php` (469), `java` (361), `javascript` (268), `iphone` (248), `python` (233), `.net` (232), `asp.net` (229), `jquery` (221), `c++` (190).

## 3. Définition du problème

- **Entrée** : une Question, c'est-à-dire uniquement le titre, sans corps ni code.
- **Sortie** : un ensemble **non ordonné** d'**au moins un** Tag, pris dans le Vocabulaire de Tags. C'est un problème **multi-label**.
- **Vocabulaire de Tags** : les **50 Tags les plus fréquents**. K = 50 est un paramètre de configuration.
- Questions sans aucun Tag connu : **retirées** de tous les jeux (≈ 16,5 % du corpus). Cette limite de couverture est à signaler dans le rapport.
- Tags inconnus d'une Question gardée : **ignorés**. Ses Tags de référence = ses seuls Tags connus.
- `tag_position` : ignoré, pas de notion de Tag principal.

## 4. Protocole d'évaluation

### Découpage
- **70 / 15 / 15** (train / validation / test), au niveau de la Question.
- Stratification multi-label (*iterative stratification*, par ex. `iterative-stratification` / `skmultilearn`).
- Graine fixe. **Les deux Modèles et les Baselines utilisent exactement le même découpage.**

### Règle de décision (commune à tous)
1. Chaque Modèle produit une probabilité par Tag.
2. Un Tag est prédit si sa probabilité dépasse un **seuil global**. Ce seuil est réglé sur le jeu de **validation** pour maximiser la micro-F1, **séparément pour chaque Modèle**.
3. Si aucun Tag ne dépasse le seuil, on prédit **le Tag le plus probable** : un Tagging n'est jamais vide.

### Métriques
- **Principale : micro-F1** sur le jeu de test.
- Complémentaires : macro-F1, F1 par Tag, latence d'inférence.
- Le jeu de test sert **une seule fois**, à la fin. Tout le réglage (hyperparamètres, seuil) se fait sur la validation.

### Baselines (points de repère, pas des Modèles)
1. **Fréquence** : toujours prédire les 2 Tags les plus fréquents (`c#`, `php`).
2. **Mots-clés** : prédire un Tag si son nom apparaît dans la Question (insensible à la casse, avec une gestion simple des tags comme `c#`, `.net`, `c++`). S'il n'y a aucune correspondance, prédire le Tag le plus fréquent.

## 5. Critères de succès (fixés avant toute mesure)

| Critère | Seuil |
|---|---|
| TF-IDF réussit | micro-F1 test ≥ **meilleure Baseline + 10 points** |
| BERT vaut son coût | micro-F1 test (moyenne sur 3 graines) ≥ **TF-IDF + 5 points**. Sinon, la recommandation pour la production est TF-IDF. |
| Latence | **< 100 ms par Question sur CPU** (pour chaque Modèle, à mesurer) |

Pas de seuil absolu imposé (du type « F1 ≥ 0,6 »), faute de référence pour le fixer honnêtement.

## 6. Modèles

### Modèle 1 — TF-IDF + Régression Logistique
- Vectorisation TF-IDF sur la Question.
- Classifieur : **Régression Logistique en One-vs-Rest** (`sklearn`).
- Petite grille sur la validation :
  - n-grammes de mots : (1,1) vs (1,2) ;
  - n-grammes de caractères (2–5) : ajoutés ou non ;
  - `C` ∈ {0.1, 1, 10} (environ).
- Déterministe : un seul entraînement.

### Modèle 2 — BERT fine-tuné
- `bert-base-uncased` (Hugging Face `transformers` + PyTorch), fine-tuning complet.
- Tête multi-label : sortie à 50 neurones, **sigmoïde + BCE** (`problem_type="multi_label_classification"`).
- `max_len = 64` (les titres sont courts).
- Matériel : **GPU NVIDIA RTX 4060 (8 Go) en local**.
- Hyperparamètres :
  - learning rate ∈ [2e-5, 5e-5] ;
  - batch size 32 ;
  - jusqu'à 10 epochs, **arrêt anticipé sur la micro-F1 de validation**.
- **3 graines** : on rapporte la moyenne ± l'écart-type. Le jeu de test (≈ 580 Questions) est assez petit pour qu'un écart de 2–3 points soit du bruit.

### Interface commune
Les deux Modèles exposent `fit(questions, tags)` et `predict_proba(questions) -> matrice (n, 50)`. La règle de décision et l'évaluation sont donc partagées.

## 7. Organisation du code

```
Lab1/
├── data/stackoverflow_posts.csv
├── notebooks/01_exploration.ipynb      ← exploration uniquement
├── src/tagging/
│   ├── data.py         ← chargement, nettoyage, Vocabulaire de Tags, découpage
│   ├── baselines.py
│   ├── tfidf_model.py
│   ├── bert_model.py
│   ├── decision.py     ← seuil global + « au moins un Tag »
│   └── evaluate.py     ← métriques, latence, comparaison
├── configs/config.yaml ← K=50, graine, ratios du découpage, hyperparamètres
├── tests/              ← pytest : découpage (pas de fuite, stratification) + règle de décision
├── results/            ← métriques en JSON horodatés + modèles sauvegardés (hors git)
├── RAPPORT.md
├── GLOSSARY.md
├── SPEC.md
└── requirements.txt    ← dépendances figées
```

- Git dès le départ (le dossier n'est pas encore un dépôt git).
- Suivi des expériences : **fichiers JSON** dans `results/`, pas de MLflow (à citer dans la proposition de passage en production).
- Notebooks limités à l'exploration. Entraînement et évaluation se lancent en scripts / CLI.

## 8. Livrable : `RAPPORT.md`

1. **Critères de succès** : ceux de la section 5.
2. **Démarche** : données, nettoyage, vocabulaire, découpage, Modèles.
3. **Évaluation** : tableau Baselines / TF-IDF / BERT (micro-F1, macro-F1, latence), F1 par Tag, exemples d'erreurs, limite de couverture (16,5 %), verdict au regard de chaque critère.
4. **Proposition de passage en production** : Modèle retenu et pourquoi, service sous forme de microservice, réentraînement, suivi (dérive, MLflow), traitement des Tags hors vocabulaire.

## 9. Hors périmètre (pour l'instant)

- API / microservice, conteneurisation, CI/CD, cloud.
- Corps de la Question, extraction de code.
- Prédiction d'un Tag principal ou ordonné.
- Seuils par Tag, modèles orientés code (`codebert`…), autres variantes de BERT.

## 10. Prochaines étapes

1. `git init`, structure des dossiers, `requirements.txt`, `config.yaml`.
2. `data.py` : nettoyage (lignes sans tag, dernière Question tronquée), vocabulaire, découpage, plus ses tests.
3. `decision.py` et `evaluate.py`, plus leurs tests.
4. Baselines, puis mesure de leurs scores sur la validation.
5. Modèle TF-IDF : grille, seuil, score de validation.
6. Modèle BERT : fine-tuning sur la 4060, 3 graines.
7. Évaluation finale sur le test (une seule fois), puis rédaction de `RAPPORT.md`.
