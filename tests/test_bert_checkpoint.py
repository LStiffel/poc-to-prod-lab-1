"""Checkpoints de BertTagger : un entraînement interrompu puis repris donne le même résultat qu'un entraînement d'une traite."""

import numpy as np
import pytest

torch = pytest.importorskip("torch")
transformers = pytest.importorskip("transformers")

from tagging.bert_model import BertTagger  # noqa: E402

QUESTIONS = [f"how to {verb} a {noun} in python" for verb in ("sort", "parse", "merge", "split") for noun in ("list", "dict", "string")]
Y = np.array([[i % 2, (i // 2) % 2, int(i % 3 == 0)] for i in range(len(QUESTIONS))])


@pytest.fixture(scope="module")
def tiny_bert(tmp_path_factory):
    """BERT minuscule et aléatoire, avec le tokenizer de bert-base-uncased s'il est déjà en cache (pas de réseau)."""
    try:
        tokenizer = transformers.AutoTokenizer.from_pretrained("bert-base-uncased", local_files_only=True)
    except OSError:
        pytest.skip("tokenizer bert-base-uncased absent du cache Hugging Face")
    path = tmp_path_factory.mktemp("tiny_bert")
    config = transformers.BertConfig(
        vocab_size=tokenizer.vocab_size, hidden_size=16, num_hidden_layers=1, num_attention_heads=2,
        intermediate_size=32, max_position_embeddings=64, num_labels=Y.shape[1],
    )
    torch.manual_seed(0)
    transformers.BertForSequenceClassification(config).save_pretrained(path)
    tokenizer.save_pretrained(path)
    return str(path)


def make_tagger(model_name):
    return BertTagger(num_tags=Y.shape[1], model_name=model_name, max_len=16, batch_size=4,
                      max_epochs=4, patience=10, seed=0, device="cpu")


class Interrupted(Exception):
    pass


def test_interrupted_training_resumes_to_the_same_result(tiny_bert, tmp_path, monkeypatch):
    reference = make_tagger(tiny_bert).fit(QUESTIONS, Y, QUESTIONS, Y)

    # interruption pendant l'évaluation de la 3e epoch : les epochs 1 et 2 sont dans le checkpoint
    tagger = make_tagger(tiny_bert)
    calls = {"n": 0}
    original = BertTagger.predict_proba

    def crash_on_third_call(self, *args, **kwargs):
        calls["n"] += 1
        if calls["n"] == 3:
            raise Interrupted
        return original(self, *args, **kwargs)

    monkeypatch.setattr(BertTagger, "predict_proba", crash_on_third_call)
    with pytest.raises(Interrupted):
        tagger.fit(QUESTIONS, Y, QUESTIONS, Y, checkpoint_dir=tmp_path)
    monkeypatch.undo()
    assert [r["epoch"] for r in torch.load(tmp_path / "last.pt", weights_only=False)["history"]] == [1, 2]

    resumed = make_tagger(tiny_bert).fit(QUESTIONS, Y, QUESTIONS, Y, checkpoint_dir=tmp_path)

    assert [r["epoch"] for r in resumed.history] == [1, 2, 3, 4]
    for got, want in zip(resumed.history, reference.history):
        assert got["train_loss"] == pytest.approx(want["train_loss"], rel=1e-5)
        assert got["val_micro_f1"] == pytest.approx(want["val_micro_f1"])
    np.testing.assert_allclose(resumed.predict_proba(QUESTIONS), reference.predict_proba(QUESTIONS), rtol=1e-4, atol=1e-6)


def test_finished_run_is_reloaded_without_training(tiny_bert, tmp_path, monkeypatch):
    first = make_tagger(tiny_bert).fit(QUESTIONS, Y, QUESTIONS, Y, checkpoint_dir=tmp_path)
    assert "optimizer" not in torch.load(tmp_path / "last.pt", weights_only=False)  # run fini : checkpoint allégé

    monkeypatch.setattr(BertTagger, "_encode", lambda *a, **k: pytest.fail("aucun entraînement attendu"))
    again = make_tagger(tiny_bert).fit(QUESTIONS, Y, QUESTIONS, Y, checkpoint_dir=tmp_path)
    monkeypatch.undo()

    assert again.history == first.history
    np.testing.assert_allclose(again.predict_proba(QUESTIONS), first.predict_proba(QUESTIONS), rtol=1e-6)


def test_checkpoint_of_another_run_is_refused(tiny_bert, tmp_path):
    make_tagger(tiny_bert).fit(QUESTIONS, Y, QUESTIONS, Y, checkpoint_dir=tmp_path)
    other = BertTagger(num_tags=Y.shape[1], model_name=tiny_bert, max_len=16, batch_size=4,
                       learning_rate=1e-4, max_epochs=4, patience=10, seed=0, device="cpu")
    with pytest.raises(ValueError, match="autre run"):
        other.fit(QUESTIONS, Y, QUESTIONS, Y, checkpoint_dir=tmp_path)
