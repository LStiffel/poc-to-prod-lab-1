"""Modèle 2 : BERT fine-tuné (tête multi-label sigmoïde + BCE)."""

from __future__ import annotations

import copy
import logging
import os
import random
from pathlib import Path
from typing import Sequence

import numpy as np
import torch
from sklearn.metrics import f1_score
from transformers import AutoModelForSequenceClassification, AutoTokenizer, get_linear_schedule_with_warmup

from tagging.decision import decide, tune_threshold

log = logging.getLogger(__name__)


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def _save_atomic(obj, path: Path) -> None:
    """Écrit dans un fichier temporaire puis renomme : une interruption ne laisse jamais un checkpoint à moitié écrit."""
    tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save(obj, tmp)
    os.replace(tmp, path)


def _rng_state() -> dict:
    return {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch": torch.get_rng_state(),
        "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [],
    }


def _set_rng_state(state: dict) -> None:
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch"])
    if state["cuda"] and torch.cuda.is_available():
        torch.cuda.set_rng_state_all(state["cuda"])


class BertTagger:
    def __init__(
        self,
        num_tags: int,
        model_name: str = "bert-base-uncased",
        max_len: int = 64,
        batch_size: int = 32,
        learning_rate: float = 3e-5,
        head_learning_rate: float = 1e-3,
        max_epochs: int = 10,
        patience: int = 3,
        seed: int = 0,
        device: str | None = None,
    ):
        self.params = dict(
            model_name=model_name, max_len=max_len, batch_size=batch_size, learning_rate=learning_rate,
            head_learning_rate=head_learning_rate,
            max_epochs=max_epochs, patience=patience, seed=seed,
        )
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        set_seed(seed)
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModelForSequenceClassification.from_pretrained(
            model_name, num_labels=num_tags, problem_type="multi_label_classification"
        ).to(self.device)
        self.history: list[dict] = []

    def _encode(self, questions: Sequence[str]) -> dict:
        return self.tokenizer(
            list(questions), padding=True, truncation=True, max_length=self.params["max_len"], return_tensors="pt"
        )

    def fit(
        self,
        questions: Sequence[str],
        Y: np.ndarray,
        val_questions: Sequence[str] | None = None,
        val_Y: np.ndarray | None = None,
        checkpoint_dir: str | Path | None = None,
    ) -> "BertTagger":
        """Fine-tuning complet ; arrêt anticipé sur la micro-F1 de validation si fournie.

        Avec ``checkpoint_dir``, l'état complet est écrit à la fin de chaque epoch (``last.pt`` : poids,
        optimizer, scheduler, scaler, générateurs aléatoires, compteurs d'arrêt anticipé, historique) et
        les meilleurs poids dans ``best.pt``. Relancer ``fit`` avec le même dossier reprend après la
        dernière epoch terminée ; un run déjà fini n'est pas réentraîné.
        """
        p = self.params
        set_seed(p["seed"])
        questions = list(questions)
        labels = torch.tensor(Y, dtype=torch.float32)
        n = len(questions)
        steps_per_epoch = (n + p["batch_size"] - 1) // p["batch_size"]

        # Tags très creux (≈ 3 % de positifs) : avec un biais nul, la tête part de p = 0.5 et
        # l'entraînement reste bloqué sur l'a priori (prédire « c# » partout). On initialise donc
        # le biais à logit(fréquence du Tag) et la tête, aléatoire, apprend avec un lr plus élevé.
        prior = np.clip(np.asarray(Y, dtype=np.float64).mean(axis=0), 1e-4, 1 - 1e-4)
        head = self.model.classifier
        with torch.no_grad():
            head.bias.copy_(torch.tensor(np.log(prior / (1 - prior)), dtype=head.bias.dtype))
        head_ids = {id(w) for w in head.parameters()}
        optimizer = torch.optim.AdamW(
            [
                {"params": [w for w in self.model.parameters() if id(w) not in head_ids], "lr": p["learning_rate"]},
                {"params": list(head.parameters()), "lr": p["head_learning_rate"]},
            ],
            weight_decay=0.01,
        )
        scheduler = get_linear_schedule_with_warmup(
            optimizer, int(0.1 * steps_per_epoch * p["max_epochs"]), steps_per_epoch * p["max_epochs"]
        )
        use_amp = self.device.type == "cuda"
        scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
        generator = torch.Generator().manual_seed(p["seed"])

        best_f1, best_state, epochs_without_gain, start_epoch, done = -1.0, None, 0, 1, False
        ckpt_dir = Path(checkpoint_dir) if checkpoint_dir is not None else None
        signature = {"params": p, "n_train": n, "num_tags": int(labels.shape[1])}
        if ckpt_dir is not None:
            ckpt_dir.mkdir(parents=True, exist_ok=True)
            last = ckpt_dir / "last.pt"
            if last.exists():
                # fichier écrit par ce code : weights_only=False nécessaire pour l'état numpy des RNG
                ckpt = torch.load(last, map_location="cpu", weights_only=False)
                if ckpt["signature"] != signature:
                    raise ValueError(
                        f"{last} vient d'un autre run ({ckpt['signature']} ≠ {signature}) : "
                        "supprimer le dossier ou utiliser --restart"
                    )
                best_f1, epochs_without_gain = ckpt["best_f1"], ckpt["epochs_without_gain"]
                self.history, done, start_epoch = ckpt["history"], ckpt["done"], ckpt["epoch"] + 1
                if not done:
                    self.model.load_state_dict(ckpt["model"])
                    optimizer.load_state_dict(ckpt["optimizer"])
                    scheduler.load_state_dict(ckpt["scheduler"])
                    scaler.load_state_dict(ckpt["scaler"])
                    generator.set_state(ckpt["generator"])
                    _set_rng_state(ckpt["rng"])
                log.info("seed=%s reprise depuis %s (epoch %s terminée%s)", p["seed"], last, ckpt["epoch"],
                         ", run déjà fini" if done else "")
                del ckpt

        for epoch in range(start_epoch, p["max_epochs"] + 1):
            if done:
                break
            self.model.train()
            order = torch.randperm(n, generator=generator).tolist()
            total_loss = 0.0
            for start in range(0, n, p["batch_size"]):
                idx = order[start : start + p["batch_size"]]
                batch = self._encode([questions[i] for i in idx]).to(self.device)
                with torch.autocast(device_type=self.device.type, dtype=torch.float16, enabled=use_amp):
                    out = self.model(**batch, labels=labels[idx].to(self.device))
                optimizer.zero_grad()
                scaler.scale(out.loss).backward()
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
                scaler.step(optimizer)
                scaler.update()
                scheduler.step()
                total_loss += out.loss.item() * len(idx)

            record = {"epoch": epoch, "train_loss": total_loss / n}
            if val_questions is not None:
                proba = self.predict_proba(val_questions)
                t = tune_threshold(proba, val_Y)
                record["val_micro_f1"] = float(f1_score(val_Y, decide(proba, t), average="micro", zero_division=0))
                record["val_threshold"] = t
            self.history.append(record)
            log.info("seed=%s %s", p["seed"], record)

            # sans validation, le « meilleur » Modèle est celui de la dernière epoch
            if val_questions is None or record["val_micro_f1"] > best_f1:
                best_f1, epochs_without_gain = record.get("val_micro_f1", best_f1), 0
                weights = {k: v.detach().cpu().clone() for k, v in self.model.state_dict().items()}
                if ckpt_dir is not None:
                    _save_atomic(weights, ckpt_dir / "best.pt")
                else:
                    best_state = weights
            else:
                epochs_without_gain += 1
            done = epochs_without_gain >= p["patience"] or epoch == p["max_epochs"]

            if ckpt_dir is not None:
                state = {
                    "signature": signature, "epoch": epoch, "done": done, "best_f1": best_f1,
                    "epochs_without_gain": epochs_without_gain, "history": self.history,
                }
                if not done:  # un run fini n'a plus besoin de l'optimizer (≈ 2× la taille du modèle)
                    state.update(
                        model=self.model.state_dict(), optimizer=optimizer.state_dict(),
                        scheduler=scheduler.state_dict(), scaler=scaler.state_dict(),
                        generator=generator.get_state(), rng=_rng_state(),
                    )
                _save_atomic(state, ckpt_dir / "last.pt")
            if done:
                break

        if ckpt_dir is not None and (ckpt_dir / "best.pt").exists():
            best_state = torch.load(ckpt_dir / "best.pt", map_location="cpu", weights_only=True)
        if best_state is not None:
            self.model.load_state_dict(best_state)
        return self

    @torch.no_grad()
    def predict_proba(self, questions: Sequence[str], batch_size: int = 128) -> np.ndarray:
        self.model.eval()
        questions = list(questions)
        out = []
        for start in range(0, len(questions), batch_size):
            batch = self._encode(questions[start : start + batch_size]).to(self.device)
            out.append(torch.sigmoid(self.model(**batch).logits.float()).cpu().numpy())
        return np.concatenate(out) if out else np.zeros((0, self.model.config.num_labels))

    def to(self, device: str) -> "BertTagger":
        self.device = torch.device(device)
        self.model.to(self.device)
        return self

    def save(self, path: str | Path, half: bool = False) -> None:
        """Sauvegarde au format Hugging Face ; ``half`` stocke les poids en fp16 (taille divisée par 2)."""
        path = Path(path)
        path.mkdir(parents=True, exist_ok=True)
        model = copy.deepcopy(self.model).half() if half else self.model
        model.save_pretrained(path)
        self.tokenizer.save_pretrained(path)

    @classmethod
    def load(cls, path: str | Path, max_len: int = 64, device: str | None = None) -> "BertTagger":
        obj = cls.__new__(cls)
        obj.params = {"max_len": max_len}
        obj.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        obj.tokenizer = AutoTokenizer.from_pretrained(path)
        # toujours recharger en fp32, même si les poids ont été stockés en fp16 (inférence CPU)
        obj.model = AutoModelForSequenceClassification.from_pretrained(path, dtype=torch.float32).to(obj.device)
        obj.history = []
        return obj
