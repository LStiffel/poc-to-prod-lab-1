import numpy as np
import pandas as pd
import pytest

from tagging.data import build_vocabulary, encode_tags, load_questions, load_sources, load_wide_questions, split_questions

CSV = """post_id,tag_name,tag_id,tag_position,title
1,php,5,0,How to echo in PHP?
1,arrays,6,1,How to echo in PHP?
2,,7,0,Mystery question
2,java,17,1,Mystery question
3,java,17,0,Java generics
4,,7,0,Only an empty tag
5,c#,9,0,LINQ in C#
5,.net,1,1,LINQ in C#
"""


@pytest.fixture
def csv_path(tmp_path):
    p = tmp_path / "posts.csv"
    p.write_text(CSV, encoding="utf-8")
    return p


def test_load_questions_groups_tags_per_question_and_drops_empty_tags(csv_path):
    q = load_questions(csv_path, drop_last_question=False)
    assert list(q["post_id"]) == [1, 2, 3, 5]
    assert q.set_index("post_id").loc[2, "tags"] == ["java"]
    assert q.set_index("post_id").loc[1, "title"] == "How to echo in PHP?"


def test_load_questions_can_drop_possibly_truncated_last_question(csv_path):
    q = load_questions(csv_path, drop_last_question=True)
    assert 5 not in set(q["post_id"])


def test_vocabulary_is_the_k_most_frequent_tags():
    tags = [["php"], ["php", "java"], ["java"], ["php", "c#"]]
    assert build_vocabulary(tags, k=2) == ["php", "java"]


def test_encode_drops_questions_without_known_tag_and_ignores_unknown_tags():
    questions = pd.DataFrame(
        {"post_id": [1, 2, 3], "title": ["a", "b", "c"], "tags": [["php", "arrays"], ["ruby"], ["java"]]}
    )
    kept, Y = encode_tags(questions, ["php", "java"])
    assert list(kept["post_id"]) == [1, 3]
    np.testing.assert_array_equal(Y, [[1, 0], [0, 1]])


def _synthetic_multilabel(n=1000, k=8, seed=0):
    rng = np.random.default_rng(seed)
    freqs = np.linspace(0.4, 0.03, k)
    Y = (rng.random((n, k)) < freqs).astype(int)
    Y[Y.sum(1) == 0, 0] = 1
    return Y


def test_split_is_a_partition_without_leakage():
    Y = _synthetic_multilabel()
    tr, va, te = split_questions(Y, ratios=(0.7, 0.15, 0.15), seed=42)
    assert not set(tr) & set(va) and not set(tr) & set(te) and not set(va) & set(te)
    assert sorted(np.concatenate([tr, va, te])) == list(range(len(Y)))


def test_split_respects_ratios():
    Y = _synthetic_multilabel()
    tr, va, te = split_questions(Y, ratios=(0.7, 0.15, 0.15), seed=42)
    assert len(tr) == pytest.approx(700, abs=15)
    assert len(va) == pytest.approx(150, abs=15)
    assert len(te) == pytest.approx(150, abs=15)


def test_split_is_stratified_on_every_tag():
    Y = _synthetic_multilabel()
    tr, va, te = split_questions(Y, ratios=(0.7, 0.15, 0.15), seed=42)
    overall = Y.mean(0)
    for idx in (tr, va, te):
        np.testing.assert_allclose(Y[idx].mean(0), overall, atol=0.03)


def test_split_is_deterministic_for_a_given_seed():
    Y = _synthetic_multilabel()
    a = split_questions(Y, ratios=(0.7, 0.15, 0.15), seed=42)
    b = split_questions(Y, ratios=(0.7, 0.15, 0.15), seed=42)
    for x, y in zip(a, b):
        np.testing.assert_array_equal(x, y)


WIDE = (
    "\ufeffquestion;tag1;tag2;tag3\n"
    "How to echo in PHP?;php;arrays;\n"
    '"Quoted; with a semicolon";python; python ;\n'
    "No tag at all;;;\n"
    ";java;;\n"
)


@pytest.fixture
def wide_path(tmp_path):
    p = tmp_path / "recent.csv"
    p.write_text(WIDE, encoding="utf-8")
    return p


def test_load_wide_questions_reads_one_question_per_line(wide_path):
    q = load_wide_questions(wide_path)
    assert q["title"].tolist() == ["How to echo in PHP?", "Quoted; with a semicolon"]
    assert q["tags"].tolist() == [["php", "arrays"], ["python"]]  # Tags vides ignorés, doublons fusionnés
    assert q["post_id"].tolist() == ["recent:0", "recent:1"]


def test_load_wide_questions_rejects_an_unexpected_header(tmp_path):
    p = tmp_path / "bad.csv"
    p.write_text("title,tags\nx,y\n", encoding="utf-8")
    with pytest.raises(ValueError, match="question;tag1"):
        load_wide_questions(p)


def test_load_sources_concatenates_formats_and_drops_repeated_titles(csv_path, wide_path):
    q = load_sources([
        {"path": csv_path.name, "format": "long", "drop_last_question": False},
        {"path": wide_path.name, "format": "wide"},
    ], root=csv_path.parent)
    assert q["title"].tolist() == [
        "How to echo in PHP?", "Mystery question", "Java generics", "LINQ in C#", "Quoted; with a semicolon",
    ]  # « How to echo in PHP? » de recent.csv est un doublon : seule la 1re occurrence reste
    assert q["source"].tolist() == ["posts.csv"] * 4 + ["recent.csv"]
    assert q["post_id"].is_unique


def test_load_sources_rejects_an_unknown_format(csv_path):
    with pytest.raises(ValueError, match="format inconnu"):
        load_sources([{"path": csv_path.name, "format": "json"}], root=csv_path.parent)
