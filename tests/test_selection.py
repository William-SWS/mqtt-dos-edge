import numpy as np
import pandas as pd
import pytest
from sklearn.tree import DecisionTreeClassifier

from mqtt_dos import RunConfig
from mqtt_dos.config import RAW_DATA_PATH
from mqtt_dos.data import TARGET_COLUMN, drop_unused_columns, load_raw
from mqtt_dos.features import add_temporal_features
from mqtt_dos.flows import flow_key
from mqtt_dos.pipeline import build_pipeline
from mqtt_dos.selection import (
    DISCRETE_FIELDS,
    SCORERS,
    DuplicateColumnDropper,
    FeatureSelection,
    choose_fields,
    consensus_matrix,
    feature_cost,
    imputed_copy,
    jaccard,
    low_variance_fields,
    mutual_information_scores,
    nogueira_index,
    select_features,
    selection_stability,
    stability_table,
    top_k_fields,
)
from mqtt_dos.split import SplitIndices

NAN = float("nan")
ACTIVE = RunConfig().selectors


def make_data(n=300):
    rng = np.random.default_rng(0)
    is_dos = rng.random(n) < 0.5
    X = pd.DataFrame(
        {
            "strong": np.where(is_dos, 5.0, 0.0) + rng.normal(size=n),
            "medium": np.where(is_dos, 1.0, 0.0) + rng.normal(size=n),
            "noise": rng.normal(size=n),
            "tiny": rng.normal(scale=0.01, size=n) + np.where(is_dos, 0.05, 0.0),
            "constant": np.zeros(n),
        }
    )
    y = pd.Series(np.where(is_dos, "DoS", "normal"))
    split = SplitIndices(
        tune=np.arange(0, 180), validation=np.arange(180, 240), test=np.arange(240, n)
    )
    return X, y, split


def test_duplicate_columns_are_dropped():
    X = pd.DataFrame(
        {
            "frame.cap_len": [60, 54, 60, 70],
            "frame.len": [60, 54, 60, 70],
            "mqtt.len": [2.0, NAN, 2.0, NAN],
            "mqtt.qos": [2.0, NAN, 2.0, NAN],
            "mqtt.kalive": [2.0, NAN, 3.0, NAN],
        }
    )

    dropper = DuplicateColumnDropper().fit(X)

    assert dropper.dropped_ == ["frame.cap_len", "mqtt.len"]
    assert list(dropper.transform(X).columns) == ["frame.len", "mqtt.qos", "mqtt.kalive"]


def test_dropper_learns_only_from_the_rows_it_fits():
    X = pd.DataFrame({"a": [1, 2, 3, 9], "b": [1, 2, 3, 4]})

    dropper = DuplicateColumnDropper().fit(X.iloc[:3])

    assert dropper.dropped_ == ["a"]
    assert list(dropper.transform(X).columns) == ["b"]


@pytest.mark.skipif(not RAW_DATA_PATH.exists(), reason="CSV bruto ausente")
def test_real_csv_keeps_16_fields():
    raw = load_raw()
    data = drop_unused_columns(add_temporal_features(raw, flow_key(raw)))

    dropper = DuplicateColumnDropper().fit(data.drop(columns=TARGET_COLUMN))

    assert dropper.dropped_ == [
        "frame.cap_len",
        "mqtt.conflag.passwd",
        "mqtt.conflag.qos",
        "mqtt.conflag.reserved",
        "mqtt.conflag.retain",
        "mqtt.conflag.uname",
    ]
    assert len(dropper.kept_) == 16


@pytest.mark.skipif(not RAW_DATA_PATH.exists(), reason="CSV bruto ausente")
def test_discrete_fields_exist_in_the_real_table():
    raw = load_raw()
    data = drop_unused_columns(add_temporal_features(raw, flow_key(raw)))

    assert set(DISCRETE_FIELDS) <= set(data.columns)


def test_imputed_copy_keeps_a_column_without_values():
    X = pd.DataFrame({"a": [1.0, NAN], "empty": [NAN, NAN]})

    imputed = imputed_copy(X)

    assert list(imputed.columns) == ["a", "empty"]
    assert imputed.to_numpy().tolist() == [[1.0, 0.0], [0.0, 0.0]]
    assert X["a"].isna().sum() == 1


def test_low_variance_does_not_truncate():
    rng = np.random.default_rng(0)
    X = pd.DataFrame({f"wide{i}": rng.normal(size=100) for i in range(30)})
    X["narrow"] = rng.normal(scale=0.01, size=100)

    assert len(low_variance_fields(X)) == 30
    assert "narrow" not in low_variance_fields(X)


@pytest.mark.parametrize("selector", ACTIVE[1:])
def test_supervised_selectors_use_lowvariance_budget(selector):
    X, y, split = make_data()
    config = RunConfig(selectors=("LowVariance", selector))

    selection = select_features(X, y, split, config)

    assert selection.k == 3
    assert selection.features["LowVariance"] == ["strong", "medium", "noise"]
    assert len(selection.features[selector]) == selection.k
    assert "strong" in selection.features[selector]


def test_budget_follows_the_data_and_is_not_fixed():
    X, y, split = make_data()
    X["wide"] = np.arange(len(X), dtype=float)

    selection = select_features(X, y, split, RunConfig(selectors=ACTIVE))

    assert selection.k == 4
    assert all(len(fields) == 4 for fields in selection.features.values())


def test_constant_column_is_chosen_last_by_anova():
    X, y, _ = make_data()
    is_dos = (y == "DoS").astype(int).to_numpy()

    fields = choose_fields("ANOVA", X, is_dos, 4, seed=0)

    assert "constant" not in fields


def test_mutual_information_of_discrete_fields_ignores_the_seed():
    rng = np.random.default_rng(0)
    is_dos = (rng.random(300) < 0.5).astype(int)
    X = pd.DataFrame(
        {
            "mqtt.retain": ((is_dos + (rng.random(300) < 0.3)) % 2).astype(float),
            "mqtt.kalive": is_dos + rng.integers(0, 4, size=300).astype(float),
        }
    )

    first, second = (mutual_information_scores(X, is_dos, seed) for seed in (0, 1))

    assert first[0] == second[0]
    assert first[1] != second[1]


def test_top_k_warns_when_scores_run_out():
    with pytest.warns(UserWarning, match="menos de 2 campos"):
        fields = top_k_fields(np.array([0.0, 3.0, 0.0]), ["a", "b", "c"], 2)

    assert fields == ["a", "b"]


def test_selection_ignores_heldout_rows():
    X, y, split = make_data()
    corrupted_X = X.copy()
    corrupted_y = y.copy()
    heldout = np.concatenate([split.validation, split.test])
    corrupted_X.iloc[heldout] = 1e9
    corrupted_y.iloc[heldout] = "DoS"
    config = RunConfig(selectors=ACTIVE)

    assert select_features(X, y, split, config) == select_features(
        corrupted_X, corrupted_y, split, config
    )


def test_indicator_follows_selected_fields():
    X = pd.DataFrame(
        {
            "frame.len": [60.0, 54.0, 61.0, 55.0],
            "mqtt.len": [2.0, NAN, 3.0, NAN],
            "mqtt.qos": [1.0, NAN, 0.0, NAN],
        }
    )
    y = pd.Series(["DoS", "normal", "DoS", "normal"])
    chosen = ["frame.len", "mqtt.len"]

    pipeline = build_pipeline(DecisionTreeClassifier(), scale=False, calibrate=False)
    pipeline.fit(X[chosen], y)

    assert list(pipeline[:-1].get_feature_names_out()) == [
        "frame.len",
        "mqtt.len",
        "missingindicator_mqtt.len",
    ]
    assert list(pipeline.feature_names_in_) == chosen


def test_selection_is_reproducible():
    X, y, split = make_data()
    config = RunConfig(selectors=ACTIVE)

    assert select_features(X, y, split, config) == select_features(X, y, split, config)


def test_consensus_counts_votes():
    selection = FeatureSelection(
        ["a", "b", "c"], 2, {"LowVariance": ["a", "b"], "ANOVA": ["b", "c"]}
    )

    table = consensus_matrix(selection)

    assert list(table.index) == ["b", "a", "c"]
    assert table["votes"].tolist() == [2, 1, 1]
    assert table.loc["a", "LowVariance"]
    assert not table.loc["a", "ANOVA"]


@pytest.mark.parametrize("selector", ["Lasso", "LinearSVC"])
def test_scale_invariance_of_l1_selectors(selector):
    X, y, _ = make_data()
    is_dos = (y == "DoS").astype(int).to_numpy()
    rescaled = X.assign(tiny=X["tiny"] * 1000)

    scores = SCORERS[selector](X, is_dos, 0)

    assert np.allclose(scores, SCORERS[selector](rescaled, is_dos, 0), rtol=1e-3, atol=1e-6)
    assert choose_fields(selector, X, is_dos, 2, seed=0) == ["strong", "tiny"]


def test_jaccard_of_small_sets():
    assert jaccard(["a", "b"], ["a", "b"]) == 1
    assert jaccard(["a", "b"], ["c"]) == 0
    assert jaccard(["a", "b", "c"], ["b", "c", "d"]) == 0.5


def test_nogueira_index_known_value():
    candidates = ["a", "b", "c", "d"]

    assert nogueira_index([["a", "b"], ["a", "b"]], candidates) == 1
    assert nogueira_index([["a", "b"], ["a", "c"]], candidates) == 0
    assert nogueira_index([["a", "b"], ["a", "b"], ["a", "c"]], candidates) == pytest.approx(1 / 3)


def test_unstable_selector_is_flagged():
    selection = FeatureSelection(
        list("abcdef"),
        4,
        {"Steady": list("abcd"), "AtTheLimit": list("abcd"), "Shaky": list("abcd")},
    )
    fold_sets = {
        "Steady": [list("abcd"), list("abcd")],
        "AtTheLimit": [list("abcd"), list("abcde")],
        "Shaky": [list("abcd"), list("abef")],
    }

    table = stability_table(selection, fold_sets)

    assert not table.loc["Steady", "unstable"]
    assert not table.loc["AtTheLimit", "unstable"]
    assert table.loc["Shaky", "unstable"]
    assert table.loc["Shaky", "jaccard_min"] == pytest.approx(1 / 3)


def test_selection_stability_uses_only_tune_rows():
    X, y, split = make_data()
    flows = pd.Series(np.arange(len(X)) // 5)
    is_mqtt = pd.Series(np.arange(len(X)) % 2 == 0)
    config = RunConfig(selectors=("LowVariance", "ANOVA"), cv_folds=3)
    selection = select_features(X, y, split, config)
    corrupted = X.copy()
    corrupted.iloc[split.validation] = 1e9

    table = selection_stability(X, y, split, flows, is_mqtt, selection, config)
    same = selection_stability(corrupted, y, split, flows, is_mqtt, selection, config)

    assert list(table.index) == ["LowVariance", "ANOVA"]
    assert table.loc["LowVariance", "nogueira"] == 1
    assert table.equals(same)


def test_field_that_rests_on_one_flow_is_flagged():
    X, y, split = make_data()
    flows = pd.Series(np.arange(len(X)) // 5)
    is_mqtt = pd.Series(np.arange(len(X)) % 2 == 0)
    X["spiky"] = np.where(flows == 0, 5.0, 0.0)
    config = RunConfig(selectors=("LowVariance",), cv_folds=3)
    selection = select_features(X, y, split, config)

    table = selection_stability(X, y, split, flows, is_mqtt, selection, config)

    assert "spiky" in selection.features["LowVariance"]
    assert table.loc["LowVariance", "jaccard_min"] == 0.75
    assert table.loc["LowVariance", "unstable"]


def test_feature_cost_counts():
    features = [
        "frame.len",
        "frame.cap_len",
        "mqtt.len",
        "mqtt.qos",
        "flow_time_delta",
        "publish_gap",
    ]

    assert feature_cost(features, "ANOVA") == {
        "n_features": 5,
        "n_mqtt_dissector": 3,
        "n_stateful": 2,
        "uses_label": True,
    }
    assert feature_cost(features, "LowVariance")["uses_label"] is False
