import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import accuracy_score
from sklearn.tree import DecisionTreeClassifier

from mqtt_dos.evaluation import (
    bayes_ceiling,
    bootstrap_ci,
    evaluate,
    seen_mask,
    wilson_interval,
)
from mqtt_dos.pipeline import build_pipeline

NAN = float("nan")
METRICS = {
    "n",
    "accuracy",
    "precision_weighted",
    "f1_weighted",
    "f1_macro",
    "log_loss",
    "mcc",
    "recall_dos",
    "fpr_normal",
    "fp",
    "fn",
}


def make_data():
    X = pd.DataFrame(
        {
            "frame.len": [60.0, 54.0, 61.0, 55.0, 62.0, 56.0, 63.0, 57.0],
            "mqtt.len": [2.0, NAN, 2.0, NAN, 4.0, 2.0, NAN, NAN],
        }
    )
    y = pd.Series(["DoS", "normal"] * 4)
    is_mqtt = X["mqtt.len"].notna()  # (1)!
    return X, y, is_mqtt


def fitted_tree(X, y):
    return build_pipeline(
        DecisionTreeClassifier(random_state=0), scale=False, calibrate=False
    ).fit(X, y)  # (2)!


def test_evaluate_returns_all_metrics():
    X, y, _ = make_data()

    result = evaluate(fitted_tree(X, y), X, y)

    assert set(result.metrics) == METRICS  # (1)!
    assert result.metrics["mcc"] == 1.0
    assert result.metrics["fp"] == 0
    assert len(result.y_pred) == len(y)


def test_subsets_partition_the_data():
    X, y, is_mqtt = make_data()
    seen = np.array([True, True, False, False, True, True, False, False])

    result = evaluate(fitted_tree(X, y), X, y, is_mqtt=is_mqtt, seen_mask=seen)

    sizes = {name: metrics["n"] for name, metrics in result.subsets.items()}
    assert sizes == {"mqtt": 4, "non_mqtt": 4, "seen": 4, "unseen": 4}  # (2)!


def test_seen_mask_compares_whole_vectors():
    X = pd.DataFrame({"a": [1.0, 1.0, 1.0, 2.0], "b": [NAN, NAN, 5.0, NAN]})

    seen = seen_mask(X, reference=np.array([0]), rows=np.array([1, 2, 3]))

    assert seen.tolist() == [True, False, False]  # (3)!


def test_ceiling_is_one_without_conflicts():
    X, y, _ = make_data()
    repeated = pd.concat([X, X], ignore_index=True)  # (1)!
    labels = pd.concat([y, y], ignore_index=True)

    assert bayes_ceiling(repeated, labels, np.arange(8, 16)) == 1.0


def test_cluster_bootstrap_resamples_whole_flows():
    y = np.array(["DoS"] * 101)
    pred = np.array(["DoS"] * 100 + ["normal"])  # (2)!
    groups = np.array(["big"] * 100 + ["small"])

    low, high = bootstrap_ci(y, pred, metric=accuracy_score, groups=groups, n_boot=500)

    assert (low, high) == (0.0, 1.0)  # (3)!


def test_wilson_known_value():
    assert wilson_interval(2, 80) == pytest.approx((0.0069, 0.0866), abs=1e-4)  # (4)!
