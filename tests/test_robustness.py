import numpy as np
import pandas as pd
import pytest
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeClassifier

from mqtt_dos.baseline import IsMqttRule
from mqtt_dos.pipeline import build_pipeline
from mqtt_dos.robustness import (
    ALT_STRATEGIES,
    COEXISTENCE_WINDOW,
    SEEDED_VARIANTS,
    TEST_SIZE,
    VARIANTS,
    alt_split,
    grouped_cv_scores,
    paired_delta_interval,
    robustness_table,
    unit_comparison,
)


def make_frame(n=400):  ## 40 fluxos, ambas as classes, tempo crescente e uma minoria MQTT normal.
    rng = np.random.default_rng(0)
    is_dos = rng.random(n) < 0.5
    X = pd.DataFrame(
        {
            "strong": np.where(is_dos, 2.0, 0.0) + rng.normal(size=n),
            "noise": rng.normal(size=n),
        }
    )
    y = pd.Series(np.where(is_dos, "DoS", "normal"))
    groups = pd.Series([f"flow{index // 10}" for index in range(n)])
    is_mqtt = pd.Series(is_dos | (rng.random(n) < 0.3))
    times = pd.Series(np.linspace(0.0, 900.0, n) + rng.random(n))
    return X, y, times, groups, is_mqtt


def tree():  ## Árvore default
    return build_pipeline(DecisionTreeClassifier(random_state=0), scale=False, calibrate=False)


@pytest.mark.parametrize("strategy", ALT_STRATEGIES)
def test_every_strategy_holds_out_a_fifth_of_its_rows(strategy):
    _, y, times, _, _ = make_frame()
    low, high = COEXISTENCE_WINDOW
    usable = len(y) if strategy != "temporal_coexistence" else int(times.between(low, high).sum())

    split = alt_split(y, times, strategy=strategy, seed=0)

    assert len(split.test) == pytest.approx(TEST_SIZE * usable, abs=4)
    assert len(split.test) == len(set(split.test))


def test_random_packet_shares_flows():
    _, y, times, groups, _ = make_frame()

    split = alt_split(y, times, strategy="random_packet", seed=0)

    seen = groups.iloc[split.test].isin(groups.iloc[split.tune])
    assert seen.mean() > 0.5


def test_temporal_coexistence_respects_time():
    _, y, times, _, _ = make_frame()

    split = alt_split(y, times, strategy="temporal_coexistence", seed=0)
    low, high = COEXISTENCE_WINDOW
    tune_times, test_times = times.iloc[split.tune], times.iloc[split.test]

    assert tune_times.between(low, high).all()
    assert test_times.between(low, high).all()
    assert tune_times.max() <= test_times.min()


def test_the_temporal_cut_follows_the_clock_and_not_the_row_order():
    _, y, times, _, _ = make_frame()
    shuffled = np.random.default_rng(1).permutation(len(y))
    y, times = y.iloc[shuffled].reset_index(drop=True), times.iloc[shuffled].reset_index(drop=True)

    split = alt_split(y, times, strategy="temporal_coexistence", seed=0)

    assert times.iloc[split.tune].max() <= times.iloc[split.test].min()


def test_temporal_per_class_respects_time():
    _, y, times, _, _ = make_frame()

    split = alt_split(y, times, strategy="temporal_per_class", seed=0)

    for label in y.unique():
        tune = times[(y == label).to_numpy() & np.isin(np.arange(len(y)), split.tune)]
        test = times[(y == label).to_numpy() & np.isin(np.arange(len(y)), split.test)]
        assert tune.max() <= test.min()
        assert len(test) > 0


def test_random_packet_keeps_both_classes_and_many_flows():
    _, y, times, groups, _ = make_frame()

    split = alt_split(y, times, strategy="random_packet", seed=0)

    assert set(y.iloc[split.test].unique()) == {"DoS", "normal"}
    assert groups.iloc[split.test].nunique() > 20


def test_alt_split_refuses_an_unknown_strategy():
    _, y, times, _, _ = make_frame()

    with pytest.raises(ValueError, match="desconhecida"):
        alt_split(y, times, strategy="temporal_global", seed=0)


def test_robustness_table_columns():
    X, y, times, groups, is_mqtt = make_frame(n=300)

    table = robustness_table(
        X,
        y,
        times,
        groups,
        is_mqtt,
        pipelines={"DecisionTree": tree()},
        seeds=(0, 1),
    )

    for column in ("mcc", "fpr_mqtt_normal", "seen_flow_share", "dup_vector_share"):
        assert column in table.columns
        assert table[column].notna().all()
    assert {"test_neff", "largest_flow_share", "dos_share_tune", "dos_share_test"} <= set(
        table.columns
    )
    assert set(table["variant"]) == set(VARIANTS)


def test_only_the_variants_that_draw_repeat_per_seed():
    X, y, times, groups, is_mqtt = make_frame(n=300)

    table = robustness_table(
        X, y, times, groups, is_mqtt, pipelines={"DecisionTree": tree()}, seeds=(0, 1, 2)
    )

    runs = table.groupby("variant").size()
    for variant in VARIANTS:
        assert runs[variant] == (3 if variant in SEEDED_VARIANTS else 1)


def test_the_protocol_rows_share_no_flow_and_the_random_rows_do():
    X, y, times, groups, is_mqtt = make_frame(n=300)

    table = robustness_table(
        X, y, times, groups, is_mqtt, pipelines={"DecisionTree": tree()}, seeds=(0,)
    ).set_index("variant")

    assert table.loc["flow_group", "seen_flow_share"] == 0
    assert table.loc["random_packet", "seen_flow_share"] > 0.9


def test_fpr_counts_only_the_mqtt_normal_rows_of_the_test_part():
    _, y, times, groups, is_mqtt = make_frame(n=200)
    X = is_mqtt.to_frame("mqtt.msgtype").astype(float).where(is_mqtt)
    rule = Pipeline([("model", IsMqttRule())])
    split = alt_split(y, times, strategy="random_packet", seed=0)
    mqtt_normal = (is_mqtt.iloc[split.test] & (y.iloc[split.test] == "normal")).sum()

    table = robustness_table(
        X,
        y,
        times,
        groups,
        is_mqtt,
        pipelines={"rule": rule},
        variants=("random_packet",),
        seeds=(0,),
    )

    assert (table["n_mqtt_normal"] == mqtt_normal).all()
    assert (table["n_mqtt_normal"] < (is_mqtt & (y == "normal")).sum()).all()
    assert (table["fpr_mqtt_normal"] == 1.0).all()


def test_grouped_cv_scores_is_reproducible():
    X, y, _, groups, is_mqtt = make_frame(n=300)

    first = grouped_cv_scores(X, y, is_mqtt, groups, pipeline=tree())
    second = grouped_cv_scores(X, y, is_mqtt, groups, pipeline=tree())

    pd.testing.assert_frame_equal(first, second)


def test_grouped_cv_scores_holds_each_mqtt_normal_out_once():
    X, y, _, groups, is_mqtt = make_frame(n=300)

    scores = grouped_cv_scores(X, y, is_mqtt, groups, pipeline=tree(), seeds=(0,))

    assert scores.loc[0, "n_mqtt_normal"] == int((is_mqtt & (y == "normal")).sum())
    assert scores.loc[0, "mcc_sd"] > 0


def test_the_paired_interval_of_a_model_against_itself_is_zero():
    _, y, _, groups, _ = make_frame()
    is_dos = (y == "DoS").to_numpy()

    assert paired_delta_interval(is_dos, is_dos, is_dos, groups.to_numpy()) == (0.0, 0.0)


def test_the_paired_interval_sees_a_better_model():
    _, y, _, groups, _ = make_frame()
    is_dos = (y == "DoS").to_numpy()
    noisy = is_dos ^ (np.random.default_rng(0).random(len(y)) < 0.2)

    low, high = paired_delta_interval(is_dos, is_dos, noisy, groups.to_numpy())

    assert 0 < low <= high


def test_unit_comparison_reproduces_the_first_fold_of_the_protocol():
    X, y, times, groups, is_mqtt = make_frame(n=300)

    table = robustness_table(
        X,
        y,
        times,
        groups,
        is_mqtt,
        pipelines={"DecisionTree": tree()},
        variants=("flow_group",),
        seeds=(0,),
    )
    comparison = unit_comparison(X, y, is_mqtt, groups, pipeline=tree(), seeds=(0,))

    assert comparison.loc[0, "first_fold_flow"] == pytest.approx(table.loc[0, "mcc"])
    assert comparison.loc[0, "delta_low"] <= comparison.loc[0, "delta_high"]
