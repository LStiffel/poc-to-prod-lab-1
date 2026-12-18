"""Point d'entrée : ``python -m tagging.cli <commande>``.

Commandes, dans l'ordre :
  data       statistiques du corpus après nettoyage et découpage
  baselines  scores des Baselines sur la validation
  tfidf      grille TF-IDF sur la validation, sauvegarde du meilleur Modèle et de son seuil
  bert       réglage du learning rate (1re graine) puis 3 graines, sauvegarde + seuils ;
             checkpoints par run, une commande interrompue reprend où elle s'était arrêtée (--restart : repartir de zéro)
  test       évaluation finale sur le jeu de test (une seule fois par corpus) ; --models tfidf : sans BERT
  export     Modèles livrables nommés (models/<auteur>_*), BERT en fp16 ; --models tfidf : TF-IDF seul
  retrain-tfidf  tout le réentraînement TF-IDF : tfidf -> test -> export -> dist/models.zip ;
             --publish vX.Y : release GitHub + deploy.models_url de la config + commit + push (redéploie Render)
  predict    Tagging de Questions : --question "..." (répétable)
"""

from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import logging
import re
import shutil
import subprocess
import zipfile
from dataclasses import dataclass
from pathlib import Path

import joblib
import numpy as np
import yaml

from tagging.baselines import FrequencyBaseline, KeywordBaseline
from tagging.data import build_vocabulary, encode_tags, load_sources, split_questions
from tagging.decision import decide, tune_threshold
from tagging.evaluate import measure_latency_ms, save_results, tagging_metrics

log = logging.getLogger("tagging")
ROOT = Path(__file__).resolve().parents[2]


@dataclass
class Dataset:
    vocabulary: list[str]
    questions: list[str]
    Y: np.ndarray
    train: np.ndarray
    val: np.ndarray
    test: np.ndarray
    stats: dict
    sources: list[str]  # fichier d'origine de chaque Question

    def part(self, name: str) -> tuple[list[str], np.ndarray]:
        idx = getattr(self, name)
        return [self.questions[i] for i in idx], self.Y[idx]


def load_config(path: Path) -> dict:
    return yaml.safe_load(path.read_text(encoding="utf-8"))


def data_sources(cfg: dict) -> list[dict]:
    """Fichiers du corpus ; accepte aussi l'ancienne forme de config (``data.path`` seul, format long)."""
    d = cfg["data"]
    if "sources" in d:
        return d["sources"]
    return [{"path": d["path"], "format": "long", "drop_last_question": d.get("drop_last_question", True)}]


def data_fingerprint(cfg: dict) -> str:
    """Empreinte du corpus : contenu et options des sources, découpage, taille du Vocabulaire."""
    h = hashlib.sha1()
    for src in data_sources(cfg):
        h.update(json.dumps(src, sort_keys=True).encode())
        h.update((ROOT / src["path"]).read_bytes())
    h.update(json.dumps([cfg["split"], cfg["data"]["top_k_tags"]], sort_keys=True).encode())
    return h.hexdigest()[:12]


def prepare(cfg: dict) -> Dataset:
    raw = load_sources(data_sources(cfg), root=ROOT)
    vocabulary = build_vocabulary(raw["tags"], k=cfg["data"]["top_k_tags"])
    kept, Y = encode_tags(raw, vocabulary)
    s = cfg["split"]
    train, val, test = split_questions(Y, ratios=(s["train"], s["val"], s["test"]), seed=s["seed"])
    stats = {
        "questions_after_cleaning": len(raw),
        "questions_kept": len(kept),
        "coverage": len(kept) / len(raw),
        "vocabulary_size": len(vocabulary),
        "split_sizes": {"train": len(train), "val": len(val), "test": len(test)},
        "mean_reference_tags": float(Y.sum(1).mean()),
        "sources": {name: int(n) for name, n in kept["source"].value_counts(sort=False).items()},
    }
    return Dataset(vocabulary, kept["title"].tolist(), Y, train, val, test, stats, kept["source"].tolist())


def models_dir(cfg: dict) -> Path:
    return ROOT / cfg["results_dir"] / "models"


# --------------------------------------------------------------------------- commandes


def cmd_data(cfg: dict, ds: Dataset, args) -> None:
    print(json.dumps(ds.stats, indent=2))
    print("Vocabulaire :", ", ".join(ds.vocabulary))


def cmd_baselines(cfg: dict, ds: Dataset, args) -> None:
    Xtr, Ytr = ds.part("train")
    Xva, Yva = ds.part("val")
    results = {}
    for name, baseline in [("frequency", FrequencyBaseline(2)), ("keywords", KeywordBaseline(ds.vocabulary))]:
        baseline.fit(Xtr, Ytr)
        m = tagging_metrics(Yva, baseline.predict(Xva), ds.vocabulary)
        results[name] = {"val_micro_f1": m["micro_f1"], "val_macro_f1": m["macro_f1"]}
        log.info("%s : %s", name, results[name])
    print(save_results({"split": "val", "baselines": results}, ROOT / cfg["results_dir"], "baselines_val"))


def cmd_tfidf(cfg: dict, ds: Dataset, args) -> None:
    from tagging.tfidf_model import TfidfTagger

    Xtr, Ytr = ds.part("train")
    Xva, Yva = ds.part("val")
    g = cfg["tfidf"]
    runs = []
    for word_ngrams, use_char, C in itertools.product(g["word_ngrams"], g["use_char_ngrams"], g["C"]):
        model = TfidfTagger(word_ngrams, use_char, g["char_ngram_range"], C).fit(Xtr, Ytr)
        proba = model.predict_proba(Xva)
        t = tune_threshold(proba, Yva)
        m = tagging_metrics(Yva, decide(proba, t), ds.vocabulary)
        run = {"params": model.params, "threshold": t, "val_micro_f1": m["micro_f1"], "val_macro_f1": m["macro_f1"]}
        log.info("%s", run)
        runs.append((run, model))
    best_run, best_model = max(runs, key=lambda r: r[0]["val_micro_f1"])
    best_model.save(models_dir(cfg) / "tfidf.joblib")
    (models_dir(cfg) / "tfidf.json").write_text(json.dumps(best_run, indent=2), encoding="utf-8")
    log.info("meilleur TF-IDF : %s", best_run)
    print(save_results({"split": "val", "grid": [r for r, _ in runs], "best": best_run}, ROOT / cfg["results_dir"], "tfidf_val"))


def _train_bert(cfg: dict, ds: Dataset, lr: float, seed: int, restart: bool = False):
    from tagging.bert_model import BertTagger

    b = cfg["bert"]
    Xtr, Ytr = ds.part("train")
    Xva, Yva = ds.part("val")
    ckpt = ROOT / b["checkpoint_dir"] / f"bert_lr{lr:g}_seed{seed}"
    if restart and ckpt.exists():
        shutil.rmtree(ckpt)
    model = BertTagger(
        num_tags=len(ds.vocabulary), model_name=b["model_name"], max_len=b["max_len"], batch_size=b["batch_size"],
        learning_rate=lr, head_learning_rate=b["head_learning_rate"], max_epochs=b["max_epochs"], patience=b["patience"], seed=seed,
    ).fit(Xtr, Ytr, Xva, Yva, checkpoint_dir=ckpt)
    proba = model.predict_proba(Xva)
    t = tune_threshold(proba, Yva)
    m = tagging_metrics(Yva, decide(proba, t), ds.vocabulary)
    run = {
        "learning_rate": lr, "seed": seed, "threshold": t, "val_micro_f1": m["micro_f1"],
        "val_macro_f1": m["macro_f1"], "history": model.history,
    }
    log.info("BERT lr=%s seed=%s -> val micro-F1 %.4f", lr, seed, m["micro_f1"])
    return run, model


def cmd_bert(cfg: dict, ds: Dataset, args) -> None:
    b = cfg["bert"]
    seeds = b["seeds"]
    out = models_dir(cfg)

    # 1) learning rate réglé sur la validation avec la première graine
    lr_runs = []
    best = None
    for lr in b["learning_rates"]:
        run, model = _train_bert(cfg, ds, lr, seeds[0], args.restart)
        lr_runs.append(run)
        if best is None or run["val_micro_f1"] > best[0]["val_micro_f1"]:
            best = None  # libère l'ancien meilleur Modèle avant d'en garder un nouveau
            best = (run, model)
            model.save(out / f"bert_seed{seeds[0]}")
        else:
            del model
    best_lr = best[0]["learning_rate"]
    seed_runs = [best[0]]
    del best

    # 2) graines restantes avec le learning rate retenu
    for seed in seeds[1:]:
        run, model = _train_bert(cfg, ds, best_lr, seed, args.restart)
        model.save(out / f"bert_seed{seed}")
        seed_runs.append(run)
        del model

    summary = {
        "learning_rate": best_lr,
        "seeds": {r["seed"]: {"threshold": r["threshold"], "val_micro_f1": r["val_micro_f1"]} for r in seed_runs},
        "val_micro_f1_mean": float(np.mean([r["val_micro_f1"] for r in seed_runs])),
        "val_micro_f1_std": float(np.std([r["val_micro_f1"] for r in seed_runs], ddof=1)),
    }
    (out / "bert.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    log.info("BERT : %s", summary)
    print(save_results({"split": "val", "lr_search": lr_runs, "seed_runs": seed_runs, "summary": summary},
                       ROOT / cfg["results_dir"], "bert_val"))


def _error_examples(questions, Y, pred, vocabulary, n=10) -> list[dict]:
    wrong = np.flatnonzero((Y != pred).any(axis=1))[:n]
    tags = lambda row: [vocabulary[j] for j in np.flatnonzero(row)]
    return [{"question": questions[i], "reference": tags(Y[i]), "predicted": tags(pred[i])} for i in wrong]


def test_marker(cfg: dict) -> Path:
    """Marqueur « ce jeu de test a déjà servi », propre à chaque corpus (empreinte des données et du découpage)."""
    return ROOT / cfg["results_dir"] / "test_markers" / f"{data_fingerprint(cfg)}.txt"


def cmd_test(cfg: dict, ds: Dataset, args) -> dict:
    """Évaluation finale sur le test. ``--models tfidf`` : Baselines et TF-IDF seulement (BERT ni chargé ni évalué)."""
    with_bert = args.models == "all"
    marker = test_marker(cfg)
    if marker.exists() and not args.force:
        raise SystemExit(f"Le jeu de test de ce corpus a déjà servi ({marker}). Relancer avec --force si c'est voulu.")

    Xtr, Ytr = ds.part("train")
    Xte, Yte = ds.part("test")
    test_sources = np.asarray(ds.sources)[ds.test]
    out = models_dir(cfg)
    latency_sample = Xte[:200]
    results: dict = {"split": "test", "models": args.models, "data_fingerprint": data_fingerprint(cfg), "data": ds.stats}

    for name, baseline in [("frequency", FrequencyBaseline(2)), ("keywords", KeywordBaseline(ds.vocabulary))]:
        baseline.fit(Xtr, Ytr)
        m = tagging_metrics(Yte, baseline.predict(Xte), ds.vocabulary)
        results[f"baseline_{name}"] = {**m, "latency_ms_cpu": measure_latency_ms(baseline.predict, latency_sample)}

    from tagging.tfidf_model import TfidfTagger

    tfidf_meta = json.loads((out / "tfidf.json").read_text(encoding="utf-8"))
    tfidf = TfidfTagger.load(out / "tfidf.joblib")
    pred = decide(tfidf.predict_proba(Xte), tfidf_meta["threshold"])
    per_source = {}
    for src in sorted(set(test_sources)):
        mask = test_sources == src
        m = tagging_metrics(Yte[mask], pred[mask], ds.vocabulary)
        per_source[src] = {"questions": int(mask.sum()), "micro_f1": m["micro_f1"], "macro_f1": m["macro_f1"]}
    results["tfidf"] = {
        **tagging_metrics(Yte, pred, ds.vocabulary),
        "per_source": per_source,
        "params": tfidf_meta["params"],
        "threshold": tfidf_meta["threshold"],
        "latency_ms_cpu": measure_latency_ms(tfidf.predict_proba, latency_sample),
        "errors": _error_examples(Xte, Yte, pred, ds.vocabulary),
    }
    if with_bert:
        results["bert"] = _test_bert(cfg, ds, Xte, Yte, latency_sample)

    best_baseline = max(results["baseline_frequency"]["micro_f1"], results["baseline_keywords"]["micro_f1"])
    tfidf_f1 = results["tfidf"]["micro_f1"]
    criteria = {
        "tfidf_beats_best_baseline_by_10pts": tfidf_f1 >= best_baseline + 0.10,
        "tfidf_latency_under_100ms_cpu": results["tfidf"]["latency_ms_cpu"] < 100,
    }
    if with_bert:
        criteria["bert_beats_tfidf_by_5pts"] = results["bert"]["micro_f1_mean"] >= tfidf_f1 + 0.05
        criteria["bert_latency_under_100ms_cpu"] = results["bert"]["latency_ms_cpu"] < 100
    results["success_criteria"] = criteria
    path = save_results(results, ROOT / cfg["results_dir"], "test" if with_bert else "tfidf_test")
    marker.parent.mkdir(parents=True, exist_ok=True)
    marker.write_text(str(path.relative_to(ROOT).as_posix()), encoding="utf-8")
    results["path"] = path
    summary = {
        "baseline_frequency": results["baseline_frequency"]["micro_f1"],
        "baseline_keywords": results["baseline_keywords"]["micro_f1"],
        "tfidf": tfidf_f1,
        "tfidf_per_source": {k: v["micro_f1"] for k, v in per_source.items()},
        "criteria": criteria,
    }
    if with_bert:
        summary.update(bert_mean=results["bert"]["micro_f1_mean"], bert_std=results["bert"]["micro_f1_std"])
    print(path)
    print(json.dumps(summary, indent=2))
    return results


def _test_bert(cfg: dict, ds: Dataset, Xte: list[str], Yte: np.ndarray, latency_sample: list[str]) -> dict:
    import torch

    from tagging.bert_model import BertTagger

    out = models_dir(cfg)
    bert_meta = json.loads((out / "bert.json").read_text(encoding="utf-8"))
    per_seed = {}
    for seed, meta in bert_meta["seeds"].items():
        model = BertTagger.load(out / f"bert_seed{seed}", max_len=cfg["bert"]["max_len"])
        if model.model.config.num_labels != len(ds.vocabulary):
            raise SystemExit(f"BERT graine {seed} a {model.model.config.num_labels} sorties pour un vocabulaire de "
                             f"{len(ds.vocabulary)} Tags : il a été entraîné sur un autre corpus (relancer bert, "
                             "ou évaluer TF-IDF seul avec --models tfidf).")
        pred = decide(model.predict_proba(Xte), meta["threshold"])
        per_seed[seed] = {**tagging_metrics(Yte, pred, ds.vocabulary), "threshold": meta["threshold"]}
        if seed == next(iter(bert_meta["seeds"])):
            per_seed[seed]["errors"] = _error_examples(Xte, Yte, pred, ds.vocabulary)
            model.to("cpu")
            per_seed[seed]["latency_ms_cpu"] = measure_latency_ms(model.predict_proba, latency_sample)
            if torch.cuda.is_available():
                model.to("cuda")
                per_seed[seed]["latency_ms_gpu"] = measure_latency_ms(model.predict_proba, latency_sample)
        del model
    micro = [s["micro_f1"] for s in per_seed.values()]
    macro = [s["macro_f1"] for s in per_seed.values()]
    first = next(iter(per_seed.values()))
    return {
        "learning_rate": bert_meta["learning_rate"],
        "micro_f1_mean": float(np.mean(micro)), "micro_f1_std": float(np.std(micro, ddof=1)),
        "macro_f1_mean": float(np.mean(macro)), "macro_f1_std": float(np.std(macro, ddof=1)),
        "latency_ms_cpu": first["latency_ms_cpu"], "latency_ms_gpu": first.get("latency_ms_gpu"),
        "per_seed": per_seed,
    }


def _export_paths(cfg: dict) -> dict[str, Path]:
    e = cfg["export"]
    out = ROOT / e["dir"]
    return {
        "tfidf": out / f"{e['author']}_tfidf.joblib",
        "bert": out / f"{e['author']}_bert",
        "metadata": out / f"{e['author']}_metadata.json",
    }


def _export_bert(cfg: dict, ds: Dataset, paths: dict[str, Path]) -> dict:
    """BERT de meilleure graine (validation) en fp16 ; renvoie sa section des métadonnées."""
    from tagging.bert_model import BertTagger

    src = models_dir(cfg)
    Xva, Yva = ds.part("val")
    bert_meta = json.loads((src / "bert.json").read_text(encoding="utf-8"))
    seed, seed_meta = max(bert_meta["seeds"].items(), key=lambda kv: kv[1]["val_micro_f1"])
    BertTagger.load(src / f"bert_seed{seed}", max_len=cfg["bert"]["max_len"]).save(paths["bert"], half=True)

    # contrôle : l'export fp16 rechargé donne la même micro-F1 de validation
    exported = BertTagger.load(paths["bert"], max_len=cfg["bert"]["max_len"])
    pred = decide(exported.predict_proba(Xva), seed_meta["threshold"])
    fp16_f1 = tagging_metrics(Yva, pred, ds.vocabulary)["micro_f1"]
    log.info("BERT graine %s : micro-F1 val fp32 %.4f, export fp16 %.4f", seed, seed_meta["val_micro_f1"], fp16_f1)
    return {"kind": "hf", "label": "BERT fine-tuné", "recommended": False,
            "enabled": False,  # au catalogue, mais trop gros pour Render Free ; en local : TAGGING_MODELS=tfidf,bert
            "description": f"{cfg['bert']['model_name']} fine-tuné (graine {seed})",
            "dir": paths["bert"].name, "threshold": seed_meta["threshold"], "seed": int(seed),
            "learning_rate": bert_meta["learning_rate"], "max_len": cfg["bert"]["max_len"],
            "val_micro_f1_fp32": seed_meta["val_micro_f1"], "val_micro_f1_fp16": fp16_f1}


def _previous_sections(paths: dict[str, Path], vocabulary: list[str]) -> dict[str, dict]:
    """Sections des Modèles déjà exportés autres que TF-IDF (BERT, Modèles ajoutés à la main), à garder telles
    quelles. Un Modèle est retiré, avec un avertissement, si le Vocabulaire a changé (ordre des sorties compris)
    ou si son fichier est absent."""
    if not paths["metadata"].exists():
        return {}
    from tagging.predictor import model_path, model_sections

    previous = json.loads(paths["metadata"].read_text(encoding="utf-8"))
    sections = {m: s for m, s in model_sections(previous).items() if m != "tfidf"}
    if sections and previous["vocabulary"] != vocabulary:
        log.warning("Vocabulaire différent de celui de l'export précédent : %s retiré(s) des métadonnées. "
                    "Réentraîner ces Modèles sur le nouveau Vocabulaire pour les réintégrer.", ", ".join(sections))
        return {}
    kept = {}
    for m, s in sections.items():
        if (paths["metadata"].parent / model_path(s)).exists():
            kept[m] = s
        else:
            log.warning("Modèle %s retiré des métadonnées : %s est absent.", m, model_path(s))
    if "bert" in kept:
        kept["bert"] = {"enabled": False, **kept["bert"]}  # exports antérieurs à enabled : non servi
    return kept


def cmd_export(cfg: dict, ds: Dataset, args) -> list[Path]:
    """Exporte les Modèles livrables. ``--models tfidf`` : réexporte TF-IDF seul, sans BERT. Les autres Modèles
    déjà dans les métadonnées sont gardés si le Vocabulaire n'a pas changé (``_previous_sections``)."""
    from tagging.predictor import model_path
    from tagging.tfidf_model import TfidfTagger

    src, paths = models_dir(cfg), _export_paths(cfg)
    paths["tfidf"].parent.mkdir(parents=True, exist_ok=True)

    tfidf_meta = json.loads((src / "tfidf.json").read_text(encoding="utf-8"))
    tfidf = TfidfTagger.load(src / "tfidf.joblib")

    others = _previous_sections(paths, ds.vocabulary)
    if args.models == "all":
        others["bert"] = _export_bert(cfg, ds, paths)
    joblib.dump(tfidf.pipeline, paths["tfidf"])  # rechargeable avec scikit-learn seul

    # section models : catalogue lu par le Predictor, l'API (GET /models) et l'app Streamlit
    models = {
        "tfidf": {"kind": "sklearn", "label": "TF-IDF + LR", "recommended": True, "enabled": True,
                  "description": "TF-IDF (mots et caractères) + Régression Logistique One-vs-Rest",
                  "file": paths["tfidf"].name, "threshold": tfidf_meta["threshold"], "params": tfidf_meta["params"],
                  "val_micro_f1": tfidf_meta["val_micro_f1"]},
        **others,
    }
    metadata = {
        "vocabulary": ds.vocabulary,
        "data_fingerprint": data_fingerprint(cfg),
        "models": models,
        "decision_rule": "Tags de probabilité >= threshold ; si aucun, le Tag le plus probable.",
    }
    paths["metadata"].write_text(json.dumps(metadata, indent=2, ensure_ascii=False), encoding="utf-8")
    # sans doublon : deux Modèles peuvent partager un fichier
    exported = list(dict.fromkeys([paths["metadata"], *(paths["metadata"].parent / model_path(s) for s in models.values())]))
    for p in exported:
        print(p)
    return exported


def package_models(exported: list[Path], archive: Path) -> Path:
    """Archive ``models.zip`` au format de la release (chemins ``models/...``), lue par scripts/fetch_models.py."""
    archive.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(archive, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for p in exported:
            for f in sorted(p.rglob("*")) if p.is_dir() else [p]:
                if f.is_file():
                    zf.write(f, f.relative_to(ROOT).as_posix())
    return archive


def _run(*cmd: str) -> str:
    return subprocess.run(cmd, cwd=ROOT, check=True, capture_output=True, text=True, encoding="utf-8").stdout.strip()


def cmd_retrain_tfidf(cfg: dict, ds: Dataset, args) -> None:
    """Tout le réentraînement TF-IDF en une commande : corpus -> grille (validation) -> test -> contrôle
    qualité -> export -> models.zip ; avec ``--publish vX.Y`` : release GitHub, ``deploy.models_url`` de
    la config mis à jour, commit et push (Render redéploie avec ces Modèles)."""
    if args.publish:  # vérifications avant les minutes d'entraînement
        if subprocess.run(["gh", "release", "view", args.publish], cwd=ROOT, capture_output=True).returncode == 0:
            raise SystemExit(f"La release {args.publish} existe déjà : choisir un autre numéro.")
        _run("gh", "auth", "status")

    log.info("1/5 corpus")
    cmd_data(cfg, ds, args)
    log.info("2/5 grille TF-IDF sur la validation")
    cmd_tfidf(cfg, ds, args)
    log.info("3/5 évaluation sur le test")
    args.models, args.force = "tfidf", True
    results = cmd_test(cfg, ds, args)
    best_baseline = max(results["baseline_frequency"]["micro_f1"], results["baseline_keywords"]["micro_f1"])
    if results["tfidf"]["micro_f1"] <= best_baseline:
        raise SystemExit(f"Contrôle qualité raté : TF-IDF (micro-F1 {results['tfidf']['micro_f1']:.3f}) ne bat pas "
                         f"la meilleure Baseline ({best_baseline:.3f}). Rien n'est exporté.")
    log.info("4/5 export")
    exported = cmd_export(cfg, ds, args)
    archive = package_models(exported, ROOT / "dist" / "models.zip")
    log.info("archive : %s (%.1f Mo)", archive, archive.stat().st_size / 2**20)

    if not args.publish:
        log.info("5/5 publication sautée. Pour déployer : python -m tagging.cli retrain-tfidf --publish vX.Y")
        return
    log.info("5/5 publication %s", args.publish)
    t = results["tfidf"]
    notes = "\n".join([
        f"TF-IDF + LR réentraîné ({ds.stats['questions_kept']} Questions, sources : {', '.join(ds.stats['sources'])}).",
        "",
        f"Test : micro-F1 {t['micro_f1']:.3f}, macro-F1 {t['macro_f1']:.3f}, {t['latency_ms_cpu']:.1f} ms / Question (CPU).",
        *[f"- {s} : micro-F1 {v['micro_f1']:.3f} ({v['questions']} Questions)" for s, v in t["per_source"].items()],
        "",
        "Modèles de l'archive : " + ", ".join(json.loads(_export_paths(cfg)["metadata"].read_text(encoding="utf-8"))["models"]) + ".",
    ])
    _run("gh", "release", "create", args.publish, str(archive), "--title", args.publish, "--notes", notes)
    url = f"{_run('gh', 'repo', 'view', '--json', 'url', '-q', '.url')}/releases/download/{args.publish}/models.zip"
    config = args.config
    text, n = re.subn(r"(?m)^(\s+models_url: ).*$", lambda m: m.group(1) + url, config.read_text(encoding="utf-8"))
    if n != 1:
        raise SystemExit(f"deploy.models_url introuvable dans {config} : release créée, URL à reporter à la main ({url}).")
    config.write_text(text, encoding="utf-8")
    to_commit = [config.resolve().relative_to(ROOT).as_posix(), results["path"].relative_to(ROOT).as_posix(),
                 test_marker(cfg).relative_to(ROOT).as_posix(), *[s["path"] for s in data_sources(cfg)]]
    _run("git", "add", "--", *to_commit)
    message = f"Modèles {args.publish} : TF-IDF réentraîné (micro-F1 test {t['micro_f1']:.3f})"
    _run("git", "commit", "-m", message, "--", *to_commit)  # seulement ces fichiers, pas le reste de l'index
    _run("git", "push")
    log.info("Publié : %s. Render redéploie avec %s", args.publish, url)


def cmd_predict(cfg: dict, ds: Dataset | None, args) -> None:
    """Tagging des Questions passées en argument, par les Modèles servis (``enabled``, ou ``TAGGING_MODELS``)."""
    from tagging.predictor import Predictor, enabled_models

    for prediction in Predictor(_export_paths(cfg)["metadata"], models=enabled_models()).predict(args.question):
        print(json.dumps(prediction, ensure_ascii=False))


COMMANDS = {
    "data": cmd_data, "baselines": cmd_baselines, "tfidf": cmd_tfidf, "bert": cmd_bert, "test": cmd_test,
    "export": cmd_export, "predict": cmd_predict, "retrain-tfidf": cmd_retrain_tfidf,
}


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("command", choices=COMMANDS)
    parser.add_argument("--config", type=Path, default=ROOT / "configs" / "config.yaml")
    parser.add_argument("--force", action="store_true", help="test : autoriser une nouvelle évaluation sur le test")
    parser.add_argument("--restart", action="store_true", help="bert : ignorer les checkpoints et tout réentraîner")
    parser.add_argument("--question", action="append", default=[], help="predict : Question à tagger (répétable)")
    parser.add_argument("--models", choices=["all", "tfidf"], default="all", help="test, export : tous les Modèles ou TF-IDF seul")
    parser.add_argument("--publish", metavar="vX.Y", help="retrain-tfidf : publier la release vX.Y et redéployer Render")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    logging.getLogger("transformers").setLevel(logging.ERROR)
    cfg = load_config(args.config)
    ds = None if args.command == "predict" else prepare(cfg)
    COMMANDS[args.command](cfg, ds, args)


if __name__ == "__main__":
    main()
