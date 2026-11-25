"""Point d'entrée : ``python -m tagging.cli <commande>``.

Commandes, dans l'ordre :
  data       statistiques du corpus après nettoyage et découpage
  baselines  scores des Baselines sur la validation
  tfidf      grille TF-IDF sur la validation, sauvegarde du meilleur Modèle et de son seuil
  bert       réglage du learning rate (1re graine) puis 3 graines, sauvegarde + seuils
  test       évaluation finale sur le jeu de test (une seule fois)
  export     Modèles livrables nommés (models/<auteur>_*), BERT en fp16
  predict    Tagging de Questions : --question "..." (répétable)
"""

from __future__ import annotations

import argparse
import itertools
import json
import logging
from dataclasses import dataclass
from pathlib import Path

import joblib
import numpy as np
import yaml

from tagging.baselines import FrequencyBaseline, KeywordBaseline
from tagging.data import build_vocabulary, encode_tags, load_questions, split_questions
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

    def part(self, name: str) -> tuple[list[str], np.ndarray]:
        idx = getattr(self, name)
        return [self.questions[i] for i in idx], self.Y[idx]


def load_config(path: Path) -> dict:
    return yaml.safe_load(path.read_text(encoding="utf-8"))


def prepare(cfg: dict) -> Dataset:
    raw = load_questions(ROOT / cfg["data"]["path"], drop_last_question=cfg["data"]["drop_last_question"])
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
    }
    return Dataset(vocabulary, kept["title"].tolist(), Y, train, val, test, stats)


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


def _train_bert(cfg: dict, ds: Dataset, lr: float, seed: int):
    from tagging.bert_model import BertTagger

    b = cfg["bert"]
    Xtr, Ytr = ds.part("train")
    Xva, Yva = ds.part("val")
    model = BertTagger(
        num_tags=len(ds.vocabulary), model_name=b["model_name"], max_len=b["max_len"], batch_size=b["batch_size"],
        learning_rate=lr, head_learning_rate=b["head_learning_rate"], max_epochs=b["max_epochs"], patience=b["patience"], seed=seed,
    ).fit(Xtr, Ytr, Xva, Yva)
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
        run, model = _train_bert(cfg, ds, lr, seeds[0])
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
        run, model = _train_bert(cfg, ds, best_lr, seed)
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


def cmd_test(cfg: dict, ds: Dataset, args) -> None:
    import torch

    from tagging.bert_model import BertTagger
    from tagging.tfidf_model import TfidfTagger

    marker = ROOT / cfg["results_dir"] / "TEST_DONE"
    if marker.exists() and not args.force:
        raise SystemExit(f"Le jeu de test a déjà servi ({marker}). Relancer avec --force si c'est voulu.")

    Xtr, Ytr = ds.part("train")
    Xte, Yte = ds.part("test")
    out = models_dir(cfg)
    latency_sample = Xte[:200]
    results: dict = {"split": "test", "data": ds.stats}

    for name, baseline in [("frequency", FrequencyBaseline(2)), ("keywords", KeywordBaseline(ds.vocabulary))]:
        baseline.fit(Xtr, Ytr)
        m = tagging_metrics(Yte, baseline.predict(Xte), ds.vocabulary)
        results[f"baseline_{name}"] = {**m, "latency_ms_cpu": measure_latency_ms(baseline.predict, latency_sample)}

    tfidf_meta = json.loads((out / "tfidf.json").read_text(encoding="utf-8"))
    tfidf = TfidfTagger.load(out / "tfidf.joblib")
    pred = decide(tfidf.predict_proba(Xte), tfidf_meta["threshold"])
    results["tfidf"] = {
        **tagging_metrics(Yte, pred, ds.vocabulary),
        "params": tfidf_meta["params"],
        "threshold": tfidf_meta["threshold"],
        "latency_ms_cpu": measure_latency_ms(tfidf.predict_proba, latency_sample),
        "errors": _error_examples(Xte, Yte, pred, ds.vocabulary),
    }

    bert_meta = json.loads((out / "bert.json").read_text(encoding="utf-8"))
    per_seed = {}
    for seed, meta in bert_meta["seeds"].items():
        model = BertTagger.load(out / f"bert_seed{seed}", max_len=cfg["bert"]["max_len"])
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
    results["bert"] = {
        "learning_rate": bert_meta["learning_rate"],
        "micro_f1_mean": float(np.mean(micro)), "micro_f1_std": float(np.std(micro, ddof=1)),
        "macro_f1_mean": float(np.mean(macro)), "macro_f1_std": float(np.std(macro, ddof=1)),
        "latency_ms_cpu": first["latency_ms_cpu"], "latency_ms_gpu": first.get("latency_ms_gpu"),
        "per_seed": per_seed,
    }

    best_baseline = max(results["baseline_frequency"]["micro_f1"], results["baseline_keywords"]["micro_f1"])
    tfidf_f1 = results["tfidf"]["micro_f1"]
    results["success_criteria"] = {
        "tfidf_beats_best_baseline_by_10pts": tfidf_f1 >= best_baseline + 0.10,
        "bert_beats_tfidf_by_5pts": results["bert"]["micro_f1_mean"] >= tfidf_f1 + 0.05,
        "tfidf_latency_under_100ms_cpu": results["tfidf"]["latency_ms_cpu"] < 100,
        "bert_latency_under_100ms_cpu": results["bert"]["latency_ms_cpu"] < 100,
    }
    path = save_results(results, ROOT / cfg["results_dir"], "test")
    marker.write_text(str(path), encoding="utf-8")
    print(path)
    print(json.dumps({
        "baseline_frequency": results["baseline_frequency"]["micro_f1"],
        "baseline_keywords": results["baseline_keywords"]["micro_f1"],
        "tfidf": tfidf_f1,
        "bert_mean": results["bert"]["micro_f1_mean"], "bert_std": results["bert"]["micro_f1_std"],
        "criteria": results["success_criteria"],
    }, indent=2))


def _export_paths(cfg: dict) -> dict[str, Path]:
    e = cfg["export"]
    out = ROOT / e["dir"]
    return {
        "tfidf": out / f"{e['author']}_tfidf.joblib",
        "bert": out / f"{e['author']}_bert",
        "metadata": out / f"{e['author']}_metadata.json",
    }


def cmd_export(cfg: dict, ds: Dataset, args) -> None:
    """Exporte les Modèles livrables : pipeline sklearn seul, BERT de meilleure graine (validation) en fp16."""
    from tagging.bert_model import BertTagger
    from tagging.tfidf_model import TfidfTagger

    src, paths = models_dir(cfg), _export_paths(cfg)
    paths["tfidf"].parent.mkdir(parents=True, exist_ok=True)
    Xva, Yva = ds.part("val")

    tfidf_meta = json.loads((src / "tfidf.json").read_text(encoding="utf-8"))
    tfidf = TfidfTagger.load(src / "tfidf.joblib")
    joblib.dump(tfidf.pipeline, paths["tfidf"])  # rechargeable avec scikit-learn seul

    bert_meta = json.loads((src / "bert.json").read_text(encoding="utf-8"))
    seed, seed_meta = max(bert_meta["seeds"].items(), key=lambda kv: kv[1]["val_micro_f1"])
    BertTagger.load(src / f"bert_seed{seed}", max_len=cfg["bert"]["max_len"]).save(paths["bert"], half=True)

    # contrôle : l'export fp16 rechargé donne la même micro-F1 de validation
    exported = BertTagger.load(paths["bert"], max_len=cfg["bert"]["max_len"])
    pred = decide(exported.predict_proba(Xva), seed_meta["threshold"])
    fp16_f1 = tagging_metrics(Yva, pred, ds.vocabulary)["micro_f1"]
    log.info("BERT graine %s : micro-F1 val fp32 %.4f, export fp16 %.4f", seed, seed_meta["val_micro_f1"], fp16_f1)

    metadata = {
        "vocabulary": ds.vocabulary,
        "tfidf": {"file": paths["tfidf"].name, "threshold": tfidf_meta["threshold"], "params": tfidf_meta["params"],
                  "val_micro_f1": tfidf_meta["val_micro_f1"]},
        "bert": {"dir": paths["bert"].name, "threshold": seed_meta["threshold"], "seed": int(seed),
                 "learning_rate": bert_meta["learning_rate"], "max_len": cfg["bert"]["max_len"],
                 "val_micro_f1_fp32": seed_meta["val_micro_f1"], "val_micro_f1_fp16": fp16_f1},
        "decision_rule": "Tags de probabilité >= threshold ; si aucun, le Tag le plus probable.",
    }
    paths["metadata"].write_text(json.dumps(metadata, indent=2, ensure_ascii=False), encoding="utf-8")
    for p in paths.values():
        print(p)


def cmd_predict(cfg: dict, ds: Dataset | None, args) -> None:
    """Tagging des Questions passées en argument, par les deux Modèles exportés."""
    from tagging.bert_model import BertTagger

    paths = _export_paths(cfg)
    meta = json.loads(paths["metadata"].read_text(encoding="utf-8"))
    vocab = meta["vocabulary"]
    tfidf = joblib.load(paths["tfidf"])
    bert = BertTagger.load(paths["bert"], max_len=meta["bert"]["max_len"], device="cpu")
    to_tags = lambda row: [vocab[j] for j in np.flatnonzero(row)]
    tfidf_pred = decide(tfidf.predict_proba(args.question), meta["tfidf"]["threshold"])
    bert_pred = decide(bert.predict_proba(args.question), meta["bert"]["threshold"])
    for q, t, b in zip(args.question, tfidf_pred, bert_pred):
        print(json.dumps({"question": q, "tfidf": to_tags(t), "bert": to_tags(b)}, ensure_ascii=False))


COMMANDS = {
    "data": cmd_data, "baselines": cmd_baselines, "tfidf": cmd_tfidf, "bert": cmd_bert, "test": cmd_test,
    "export": cmd_export, "predict": cmd_predict,
}


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("command", choices=COMMANDS)
    parser.add_argument("--config", type=Path, default=ROOT / "configs" / "config.yaml")
    parser.add_argument("--force", action="store_true", help="test : autoriser une nouvelle évaluation sur le test")
    parser.add_argument("--question", action="append", default=[], help="predict : Question à tagger (répétable)")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    logging.getLogger("transformers").setLevel(logging.ERROR)
    cfg = load_config(args.config)
    ds = None if args.command == "predict" else prepare(cfg)
    COMMANDS[args.command](cfg, ds, args)


if __name__ == "__main__":
    main()
