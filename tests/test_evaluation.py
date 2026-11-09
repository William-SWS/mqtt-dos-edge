import numpy as np
import pandas as pd
import pytest
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.metrics import accuracy_score
from sklearn.tree import DecisionTreeClassifier

from mqtt_dos.evaluation import (
    bayes_ceiling,
    bootstrap_ci,
    cluster_rate_interval,
    evaluate,
    evaluate_by_msgtype,
    foreign_dos_frames,
    oof_predictions,
    scope_table,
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


class Remembers(
    ClassifierMixin, BaseEstimator
):  ## Diz "seen" para o que a coluna `key` já mostrou no ajuste e "new" para o resto.
    def __init__(self, key="row"):
        self.key = key

    def fit(self, X, y):
        self.classes_ = np.array(sorted(set(y)))
        self.seen_ = set(X[self.key])
        return self

    def predict(self, X):
        return np.where(X[self.key].isin(self.seen_), "seen", "new")


def make_frame(n=120):  ## 24 fluxos de 5 linhas; as classes alternam dentro de cada fluxo.
    groups = pd.Series([f"flow{index // 5}" for index in range(n)])
    X = pd.DataFrame({"row": np.arange(n, dtype=float), "flow_id": pd.factorize(groups)[0]})
    y = pd.Series(["DoS", "normal"] * (n // 2))
    return X, y, groups


def test_oof_covers_every_row_once():
    X, y, groups = make_frame()

    predicted = oof_predictions(Remembers(), X, y, groups)

    assert len(predicted) == len(y)
    assert set(predicted) == {"new"}


def test_oof_never_trains_on_the_flow_it_predicts():
    X, y, groups = make_frame()

    predicted = oof_predictions(Remembers("flow_id"), X, y, groups)

    assert set(predicted) == {"new"}


def test_oof_is_deterministic_with_seed():
    X, y, groups = make_frame()

    first = oof_predictions(Remembers(), X, y, groups, seed=7)
    second = oof_predictions(Remembers(), X, y, groups, seed=7)

    assert (first == second).all()


def test_oof_accepts_custom_strata():
    X, y, groups = make_frame()
    strata = (X["row"] % 4).to_numpy()

    predicted = oof_predictions(Remembers(), X, y, groups, strata=strata)

    assert set(predicted) == {"new"}


def make_messages():
    y = pd.Series(["DoS", "DoS", "normal", "normal", "normal", "DoS", "normal", "DoS"])
    msgtype = pd.Series([3.0, 3.0, 3.0, 12.0, 12.0, NAN, NAN, 1.0])
    predicted = np.array(["DoS", "normal", "DoS", "normal", "normal", "normal", "normal", "DoS"])
    return y, predicted, msgtype


def test_msgtype_table_counts_each_kind():
    y, predicted, msgtype = make_messages()

    table = evaluate_by_msgtype(y, predicted, msgtype)

    publish = table.loc["PUBLISH"]
    assert (publish["n"], publish["n_dos"], publish["n_normal"]) == (3, 2, 1)
    assert publish["recall_dos"] == pytest.approx(0.5)
    assert (publish["fp"], publish["fpr"]) == (1, 1.0)
    assert table.loc["PINGREQ", "fpr"] == 0.0
    assert table["n"].sum() == len(y)


def test_msgtype_table_has_a_row_for_non_mqtt_and_nan_where_a_class_is_missing():
    y, predicted, msgtype = make_messages()

    table = evaluate_by_msgtype(y, predicted, msgtype)

    assert table.loc["não MQTT", "n"] == 2
    assert np.isnan(table.loc["CONNECT", "fpr"])
    assert table.loc["CONNECT", "recall_dos"] == 1.0


def test_msgtype_interval_is_wilson():
    y = pd.Series(["normal"] * 80)
    predicted = np.array(["DoS"] + ["normal"] * 79)
    msgtype = pd.Series([3.0] * 80)

    table = evaluate_by_msgtype(y, predicted, msgtype)

    assert table.loc["PUBLISH", "fpr_high"] == pytest.approx(0.0675, abs=1e-4)


def test_foreign_dos_frames_keeps_only_dos_without_the_attacker():
    raw = pd.DataFrame(
        {
            "type": ["DoS", "DoS", "DoS", "DoS", "normal", "normal"],
            "ip.src": ["10.0.0.9", "10.0.0.1", "10.0.0.7", NAN, "10.0.0.7", "10.0.0.1"],
            "ip.dst": ["10.0.0.1", "10.0.0.7", "10.0.0.1", NAN, "10.0.0.1", "10.0.0.7"],
        }
    )

    foreign = foreign_dos_frames(raw, attacker="10.0.0.9")

    assert foreign.tolist() == [False, True, True, True, False, False]


def test_scope_table_splits_every_predictor_in_three_scopes():
    y, predicted, msgtype = make_messages()
    is_mqtt = msgtype.notna()
    rule = np.where(is_mqtt, "DoS", "normal")

    table = scope_table(y, is_mqtt, {"model": predicted, "rule": rule})

    assert table.loc[("model", "tudo"), "n"] == 8
    assert table.loc[("model", "só MQTT"), "n"] == 6
    assert table.loc[("model", "só não MQTT"), "n"] == 2
    assert table.loc[("rule", "só MQTT"), "fpr"] == 1.0
    assert table.loc[("rule", "só não MQTT"), "fp"] == 0


def test_cluster_rate_interval_resamples_whole_flows():
    flagged = np.array([True] * 50 + [False] * 50)
    groups = np.array(["a"] * 50 + ["b"] * 50)

    low, high = cluster_rate_interval(flagged, groups, n_boot=500)

    assert (low, high) == (0.0, 1.0)
    assert wilson_interval(50, 100)[1] < 0.65
