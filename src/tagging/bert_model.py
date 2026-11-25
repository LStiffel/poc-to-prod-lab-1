"""Modèle 2 : BERT fine-tuné (tête multi-label sigmoïde + BCE)."""

from __future__ import annotations

import copy
import logging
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
    ) -> "BertTagger":
        """Fine-tuning complet ; arrêt anticipé sur la micro-F1 de validation si fournie."""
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

        best_f1, best_state, epochs_without_gain = -1.0, None, 0
        for epoch in range(1, p["max_epochs"] + 1):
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

            if val_questions is None:
                continue
            if record["val_micro_f1"] > best_f1:
                best_f1, epochs_without_gain = record["val_micro_f1"], 0
                best_state = copy.deepcopy({k: v.detach().cpu() for k, v in self.model.state_dict().items()})
            else:
                epochs_without_gain += 1
                if epochs_without_gain >= p["patience"]:
                    break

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
