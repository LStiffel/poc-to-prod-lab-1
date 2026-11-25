import time

import numpy as np
import pytest

from tagging.evaluate import measure_latency_ms, tagging_metrics


def test_tagging_metrics_on_a_worked_example():
    vocab = ["php", "java"]
    Y = np.array([[1, 0], [1, 1], [0, 1]])
    pred = np.array([[1, 0], [1, 0], [1, 1]])
    m = tagging_metrics(Y, pred, vocab)
    # TP = 3 (php, php, java), FP = 1 (php Q3), FN = 1 (java Q2) -> micro-F1 = 6/8.
    assert m["micro_f1"] == pytest.approx(0.75)
    # php : P=2/3, R=1 -> F1=0.8 ; java : P=1, R=1/2 -> F1=2/3.
    assert m["per_tag_f1"] == pytest.approx({"php": 0.8, "java": 2 / 3})
    assert m["macro_f1"] == pytest.approx((0.8 + 2 / 3) / 2)


def test_latency_is_reported_per_question_in_milliseconds():
    def slow_predict(questions):
        time.sleep(0.01)
        return np.zeros((len(questions), 2))

    ms = measure_latency_ms(slow_predict, ["q1", "q2", "q3"], repeats=1)
    assert 8 <= ms <= 200  # borne haute large : la mesure dépend de la charge machine
