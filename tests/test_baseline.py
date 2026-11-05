import numpy as np
import pandas as pd

from mqtt_dos import RunConfig
from mqtt_dos.baseline import RULE_NAME, IsMqttRule, run_baseline, summarize, support_vector_count
from mqtt_dos.config import MODEL_NAMES
from mqtt_dos.registry import model_registry
from mqtt_dos.split import SplitIndices

NAN = float("nan")


def make_data(n=400):
    rng = np.random.default_rng(0)
    is_dos = rng.random(n) < 0.5
    X = pd.DataFrame(
        {
            "frame.len": np.where(is_dos, 60.0, 54.0) + rng.integers(0, 10, size=n),
            "frame.cap_len": rng.integers(0, 6, size=n).astype(float),
            "mqtt.msgtype": np.where(is_dos | (rng.random(n) < 0.1), 1.0, NAN),
        }
    )
    y = pd.Series(np.where(is_dos, "DoS", "normal"))
    split = SplitIndices(
        tune=np.arange(0, 240), validation=np.arange(240, 320), test=np.arange(320, n)
    )
    return X, y, X["mqtt.msgtype"].notna(), split


def test_rule_predicts_dos_for_every_mqtt_packet():
    X, y, _, _ = make_data()

    rule = IsMqttRule().fit(X, y)

    assert (rule.predict(X) == np.where(X["mqtt.msgtype"].notna(), "DoS", "normal")).all()
    assert list(rule.classes_) == ["DoS", "normal"]
    assert np.allclose(rule.predict_proba(X).sum(axis=1), 1)


def test_baseline_includes_rule_and_uncalibrated_rows():
    X, y, is_mqtt, split = make_data()

    table = run_baseline(X, y, split, is_mqtt, RunConfig())

    expected = set(MODEL_NAMES) | {RULE_NAME, "QDA:uncalibrated", "GaussianNB:uncalibrated"}
    assert set(table.index) == expected
    assert table["mcc"].is_monotonic_decreasing
    assert table.loc[RULE_NAME, "delta_mcc_vs_rule"] == 0
    assert np.allclose(table["delta_mcc_vs_rule"], table["mcc"] - table.loc[RULE_NAME, "mcc"])


def test_baseline_does_not_look_at_the_test_part():
    X, y, is_mqtt, split = make_data()
    corrupted = y.copy()
    corrupted.iloc[split.test] = "DoS"
    config = RunConfig(models=("DecisionTree",))

    clean = run_baseline(X, y, split, is_mqtt, config)
    changed = run_baseline(X, corrupted, split, is_mqtt, config)

    assert clean["mcc"].equals(changed["mcc"])


def test_svm_reports_n_support():
    X, y, is_mqtt, split = make_data()
    config = RunConfig(models=("SVM", "LDA"), tune_subsample={"SVM": 100})
    registry = model_registry(config)

    svm = summarize(registry["SVM"].pipeline(0), X, y, split, is_mqtt)
    lda = summarize(registry["LDA"].pipeline(0), X, y, split, is_mqtt)

    assert 0 < svm["n_support"] <= 100
    assert np.isnan(lda["n_support"])


def test_support_vector_count_is_nan_without_svm():
    X, y, _, _ = make_data()
    pipeline = model_registry(RunConfig())["LDA"].pipeline(0).fit(X, y)

    assert np.isnan(support_vector_count(pipeline))
