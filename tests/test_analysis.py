from dataclasses import replace

import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import f1_score, matthews_corrcoef

from mqtt_dos.analysis import (
    evaluate_grid,
    flow_bootstrap,
    flow_confusion_counts,
    mcc_and_f1_macro,
    rank_agreement,
    rank_by_validation,
)
from mqtt_dos.evaluation import bootstrap_ci
from mqtt_dos.split import kish_neff
from mqtt_dos.tuning import run_grid
from test_tuning import GRID, make_data, make_selection, make_split

CONFIG_KEYS = [("LowVariance", "LDA"), ("LowVariance", "DecisionTree"), ("ANOVA", "LDA")]


def make_run():  ## Dados com valores repetidos (existem vetores "vistos") e alguns NaN.
    X, y, groups, is_mqtt = make_data()
    X = X.round()
    X.loc[::7, "noise"] = np.nan
    rare = np.r_[260:270, 330:340]  # vetores que o ajuste nunca viu
    X.loc[rare, "strong"] = 100 + np.arange(len(rare))
    grid = run_grid(X, y, make_split(), groups, is_mqtt, make_selection(), GRID)
    return X, y, groups, is_mqtt, grid


@pytest.fixture(scope="module")
def run():
    return make_run()


def heldout(run, part):
    X, y, groups, is_mqtt, grid = run
    return evaluate_grid(
        grid, X, y, make_split(), groups, is_mqtt, make_selection(), GRID, part=part, n_boot=200
    )


def test_flow_counts_follow_the_confusion_matrix():
    is_dos = np.array([1, 1, 0, 0, 1, 0], dtype=bool)
    predicted = np.array([1, 0, 0, 1, 1, 0], dtype=bool)
    groups = np.array(["b", "b", "a", "a", "c", "c"])

    counts = flow_confusion_counts(is_dos, predicted, groups)

    assert counts.tolist() == [[1, 1, 0, 0], [0, 0, 1, 1], [1, 0, 0, 1]]


def test_mcc_and_f1_from_counts_match_scikit_learn():
    rng = np.random.default_rng(0)
    is_dos, predicted = rng.random(500) < 0.4, rng.random(500) < 0.4
    counts = flow_confusion_counts(is_dos, predicted, np.zeros(500))

    mcc, f1_macro = mcc_and_f1_macro(counts)

    assert mcc[0] == pytest.approx(matthews_corrcoef(is_dos, predicted))
    assert f1_macro[0] == pytest.approx(f1_score(is_dos, predicted, average="macro"))


def test_counts_without_positives_do_not_divide_by_zero():
    mcc, f1_macro = mcc_and_f1_macro(np.array([[5, 0, 0, 0]]))

    assert mcc[0] == 0
    assert f1_macro[0] == 0.5


def test_flow_bootstrap_matches_the_row_by_row_bootstrap():
    rng = np.random.default_rng(1)
    groups = rng.integers(0, 30, size=600)
    is_dos = rng.random(600) < 0.5
    predicted = is_dos ^ (rng.random(600) < 0.1)

    fast = flow_bootstrap(is_dos, predicted, groups, n_boot=300)

    slow_mcc = bootstrap_ci(is_dos, predicted, metric=matthews_corrcoef, groups=groups, n_boot=300)
    assert fast["mcc"] == pytest.approx(slow_mcc)


def test_heldout_tables_have_all_configs(run):
    grid = run[-1]
    for part in ("validation", "test"):
        result = heldout(run, part)

        assert list(zip(result.table["selector"], result.table["model"], strict=True)) == list(
            zip(grid.table["selector"], grid.table["model"], strict=True)
        )
        assert result.table["n"].eq(len(getattr(make_split(), part))).all()
        assert result.table["mcc_low"].lt(result.table["mcc"]).all()
        assert result.table["mcc"].lt(result.table["mcc_high"]).all()
        assert set(result.y_pred) == set(CONFIG_KEYS) | {("ANOVA", "DecisionTree")}


def test_each_part_reports_its_own_effective_n(run):
    groups = run[2]
    split = make_split()

    for part in ("validation", "test"):
        n_eff = heldout(run, part).table["n_eff"]

        assert n_eff.eq(kish_neff(groups.iloc[getattr(split, part)])).all()


def test_the_ceiling_belongs_to_the_field_set(run):
    table = heldout(run, "validation").table

    assert table.groupby("selector")["bayes_ceiling"].nunique().eq(1).all()


def test_the_tune_part_is_not_evaluated_here(run):
    with pytest.raises(ValueError, match="part"):
        heldout(run, "tune")


def test_failed_config_keeps_its_row_without_metrics(run):
    X, y, groups, is_mqtt, grid = run
    table = grid.table.copy()
    table.loc[0, "status"] = "failed"
    key = (table.loc[0, "selector"], table.loc[0, "model"])
    broken = replace(
        grid, table=table, pipelines={k: v for k, v in grid.pipelines.items() if k != key}
    )

    result = evaluate_grid(
        broken, X, y, make_split(), groups, is_mqtt, make_selection(), GRID, part="validation"
    )

    assert len(result.table) == len(table)
    assert result.table.loc[0, "status"] == "failed"
    assert np.isnan(result.table.loc[0, "mcc"])


def test_ranking_only_orders():
    table = pd.DataFrame(
        {
            "selector": ["B", "A", "A", "C"],
            "model": ["m", "m", "m2", "m"],
            "mcc": [0.9, 0.9, 0.95, np.nan],
        }
    )

    ranked = rank_by_validation(table)

    assert ranked["rank"].tolist() == [1, 2, 3, 4]
    assert ranked["selector"].tolist() == ["A", "A", "B", "C"]
    assert ranked["model"].tolist() == ["m2", "m", "m", "m"]
    assert set(ranked.columns) == set(table.columns) | {"rank"}


def test_rank_agreement_is_one_for_the_same_order_and_minus_one_for_the_opposite():
    keys = {"selector": list("ABCD"), "model": ["m"] * 4}
    validation = pd.DataFrame({**keys, "mcc": [0.9, 0.8, 0.7, 0.6]})

    same = pd.DataFrame({**keys, "mcc": [0.95, 0.85, 0.75, 0.65]})
    opposite = pd.DataFrame({**keys, "mcc": [0.1, 0.2, 0.3, 0.4]})

    assert rank_agreement(validation, same) == pytest.approx(1.0)
    assert rank_agreement(validation, opposite) == pytest.approx(-1.0)
