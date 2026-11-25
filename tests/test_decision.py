import numpy as np

from tagging.decision import decide, tune_threshold


def test_tags_above_threshold_are_predicted():
    proba = np.array([[0.9, 0.6, 0.1]])
    np.testing.assert_array_equal(decide(proba, threshold=0.5), [[1, 1, 0]])


def test_a_tagging_is_never_empty_most_probable_tag_is_used():
    proba = np.array([[0.2, 0.3, 0.1], [0.05, 0.01, 0.04]])
    np.testing.assert_array_equal(decide(proba, threshold=0.5), [[0, 1, 0], [1, 0, 0]])


def test_threshold_is_tuned_to_maximise_micro_f1():
    # Tags de référence : Q1 -> {0, 1}, Q2 -> {2}.
    Y = np.array([[1, 1, 0], [0, 0, 1]])
    proba = np.array([[0.9, 0.45, 0.30], [0.20, 0.35, 0.40]])
    # Seuil dans [0.40, 0.45] : Q1 -> {0, 1}, Q2 -> {2} (directement ou par repli) : micro-F1 = 1.
    # Seuil 0.50 : Q1 -> {0}, rappel 2/3. Seuil 0.35 : Q2 -> {1, 2}, faux positif.
    t = tune_threshold(proba, Y, grid=np.round(np.arange(0.05, 0.96, 0.05), 2))
    assert 0.40 - 1e-9 <= t <= 0.45 + 1e-9
    np.testing.assert_array_equal(decide(proba, t), Y)
