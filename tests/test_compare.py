import numpy as np
import pandas as pd
import pytest

from mqtt_dos import RunConfig, compare
from mqtt_dos.compare import (
    ROPE,
    holm,
    mcnemar_exact,
    paired_bootstrap,
    reevaluate_unstable,
    refit_inside_cv,
    variance_decomposition,
)
from mqtt_dos.selection import FeatureSelection
from mqtt_dos.split import SplitIndices


def flow_labels(n_flows=20, size=10):  ## Cada fluxo tem metade DoS e metade normal.
    y = np.array((["DoS"] * (size // 2) + ["normal"] * (size // 2)) * n_flows)
    groups = np.repeat([f"flow{index}" for index in range(n_flows)], size)
    return y, groups


def test_identical_predictions_give_rope_one():
    y, groups = flow_labels()
    rng = np.random.default_rng(0)
    pred = np.where(rng.random(len(y)) < 0.9, y, np.where(y == "DoS", "normal", "DoS"))

    result = paired_bootstrap(y, pred, pred, groups=groups)

    assert (result.delta, result.low, result.high) == (0.0, 0.0, 0.0)
    assert (result.p_rope, result.p_worse, result.p_better) == (1.0, 0.0, 0.0)


def test_paired_bootstrap_resamples_whole_flows():
    y = np.array((["DoS"] * 10 + ["normal"] * 10) * 2)
    groups = np.repeat(["agree", "differ"], 20)
    perfect = y.copy()
    inverted = np.where(y == "DoS", "normal", "DoS")
    pred_b = np.concatenate([perfect[:20], inverted[20:]])

    result = paired_bootstrap(y, perfect, pred_b, groups=groups, n_boot=500)

    assert (result.low, result.high) == (0.0, 2.0)


def test_worse_candidate_has_probability_mass_left_of_the_rope():
    y, groups = flow_labels()
    rng = np.random.default_rng(1)
    flip = rng.random(len(y)) < 0.3
    noisy = np.where(flip, np.where(y == "DoS", "normal", "DoS"), y)

    result = paired_bootstrap(y, noisy, y, groups=groups)

    assert result.delta < -ROPE
    assert result.p_worse > 0.95
    assert result.p_worse + result.p_rope + result.p_better == pytest.approx(1.0)


def test_f1_macro_is_also_available_and_unknown_metrics_are_refused():
    y, groups = flow_labels()

    result = paired_bootstrap(y, y, y, groups=groups, metric="f1_macro")

    assert result.p_rope == 1.0
    with pytest.raises(ValueError, match="metric"):
        paired_bootstrap(y, y, y, groups=groups, metric="accuracy")


def grid_of_scores(model_effect, selector_effect, interaction=None):
    rows = []
    for i, model in enumerate(["LDA", "DT", "RF"]):
        for j, selector in enumerate(["A", "B", "C", "D"]):
            extra = 0.0 if interaction is None else interaction[i][j]
            rows.append(
                {
                    "model": model,
                    "selector": selector,
                    "mcc": 0.5 + model_effect[i] + selector_effect[j] + extra,
                }
            )
    return pd.DataFrame(rows)


def test_variance_decomposition_sums_to_one():
    results = grid_of_scores(
        [0.0, 0.3, 0.4], [0.0, 0.01, -0.01, 0.02], [[0.0] * 4, [0.01, 0, 0, -0.01], [0] * 4]
    )

    shares = variance_decomposition(results)

    assert set(shares) == {"model", "selector", "interaction"}
    assert sum(shares.values()) == pytest.approx(1.0)


def test_variance_decomposition_attributes_an_additive_grid():
    results = grid_of_scores([0.0, 0.3, 0.4], [0.0, 0.0, 0.0, 0.0])

    shares = variance_decomposition(results)

    assert shares["model"] == pytest.approx(1.0)
    assert shares["selector"] == pytest.approx(0.0, abs=1e-12)
    assert shares["interaction"] == pytest.approx(0.0, abs=1e-12)


def test_variance_decomposition_drops_selectors_with_a_failed_cell():
    results = grid_of_scores([0.0, 0.3, 0.4], [0.0, 0.01, -0.01, 0.02])
    results.loc[(results["selector"] == "B") & (results["model"] == "RF"), "mcc"] = np.nan

    shares = variance_decomposition(results)

    assert sum(shares.values()) == pytest.approx(1.0)


def make_unstable_case(  ## Uma coluna forte e duas fracas; o conjunto fixo do ANOVA já tem a forte.
    n=240,
):
    rng = np.random.default_rng(3)
    is_dos = rng.random(n) < 0.5
    X = pd.DataFrame(
        {
            "strong": np.where(is_dos, 2.0, 0.0) + rng.normal(size=n),
            "weak_a": np.where(is_dos, 0.3, 0.0) + rng.normal(size=n),
            "weak_b": rng.normal(size=n),
        }
    )
    y = pd.Series(np.where(is_dos, "DoS", "normal"))
    groups = pd.Series([f"flow{index // 6}" for index in range(n)])
    is_mqtt = pd.Series(is_dos | (rng.random(n) < 0.3))
    split = SplitIndices(np.arange(0, 160), np.arange(160, 200), np.arange(200, n))
    selection = FeatureSelection(
        candidates=list(X.columns),
        k=1,
        features={"ANOVA": ["strong"], "LowVariance": list(X.columns)},
    )
    config = RunConfig(models=("DecisionTree",), selectors=("ANOVA",), cv_folds=3)
    return X, y, groups, is_mqtt, split, selection, config


def test_unstable_selector_is_refit_inside_cv(monkeypatch):
    X, y, groups, is_mqtt, split, selection, config = make_unstable_case()
    seen_sizes = []
    real = compare.choose_fields

    def spy(selector, frame, is_dos, k, seed):
        seen_sizes.append(len(frame))
        return real(selector, frame, is_dos, k, seed)

    monkeypatch.setattr(compare, "choose_fields", spy)

    row = refit_inside_cv(
        "ANOVA", "DecisionTree", {"max_depth": 3}, X, y, split, groups, is_mqtt, selection, config
    )

    assert len(seen_sizes) == config.cv_folds
    assert max(seen_sizes) < len(split.tune)
    assert {"mcc_frozen", "mcc_inside_cv", "delta"} <= set(row)
    assert row["delta"] == pytest.approx(row["mcc_inside_cv"] - row["mcc_frozen"])


def test_only_unstable_selectors_are_reevaluated():
    X, y, groups, is_mqtt, split, selection, config = make_unstable_case()
    grid_table = pd.DataFrame(
        {
            "selector": ["ANOVA"],
            "model": ["DecisionTree"],
            "status": ["ok"],
            "best_params": ['{"max_depth": 3}'],
        }
    )
    validation = pd.DataFrame(
        {"selector": ["ANOVA"], "model": ["DecisionTree"], "status": ["ok"], "mcc": [0.7]}
    )
    stability = pd.DataFrame({"unstable": [True, False]}, index=["ANOVA", "LowVariance"])

    table = reevaluate_unstable(
        grid_table, validation, stability, X, y, split, groups, is_mqtt, selection, config
    )

    assert table["selector"].tolist() == ["ANOVA"]
    assert table.loc[0, "model"] == "DecisionTree"


def test_mcnemar_exact_matches_a_hand_computed_table():
    y = np.array(["DoS"] * 14)
    right = np.array(["DoS"] * 14)
    wrong = np.array(["normal"] * 14)
    pred_a = np.concatenate([right[:12], wrong[:2]])
    pred_b = np.concatenate([wrong[:10], right[:4]])

    p_value = mcnemar_exact(y, pred_a, pred_b)

    assert p_value == pytest.approx(2 * (1 + 12 + 66) / 2**12)


def test_mcnemar_without_discordant_pairs_is_one():
    y = np.array(["DoS", "normal", "DoS"])

    assert mcnemar_exact(y, y, y) == 1.0


def test_holm_follows_the_step_down_example():
    adjusted, reject = holm([0.01, 0.04, 0.03, 0.005], alpha=0.05)

    assert adjusted == pytest.approx([0.03, 0.06, 0.06, 0.02])
    assert reject.tolist() == [True, False, False, True]
