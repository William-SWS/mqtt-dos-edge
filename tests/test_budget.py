import numpy as np
import pandas as pd

from mqtt_dos import RunConfig
from mqtt_dos.budget import budget_experiment
from mqtt_dos.registry import model_registry


def make_study(n=600):  ## Duas colunas informativas, uma mais forte, e três de ruído.
    rng = np.random.default_rng(5)
    is_dos = rng.random(n) < 0.5
    X = pd.DataFrame(
        {
            "strong": np.where(is_dos, 3.0, 0.0) + rng.normal(size=n),
            "medium": np.where(is_dos, 1.0, 0.0) + rng.normal(size=n),
            "noise_a": rng.normal(size=n),
            "noise_b": rng.normal(size=n),
            "noise_c": rng.normal(size=n),
        }
    )
    y = pd.Series(np.where(is_dos, "DoS", "normal"))
    groups = pd.Series(np.repeat([f"flow{index}" for index in range(n // 6)], 6))
    is_mqtt = pd.Series(is_dos | (rng.random(n) < 0.3))
    return X, y, groups, is_mqtt


def run(y_val_override=None, **kwargs):
    X, y, groups, is_mqtt = make_study()
    tune, val = np.arange(0, 420), np.arange(420, 600)
    y_val = y.iloc[val] if y_val_override is None else y_val_override
    config = RunConfig(models=("DecisionTree",), cv_folds=3)
    family = model_registry(config)["DecisionTree"]
    finalist_pred = np.where(X["strong"].iloc[val] > 1.5, "DoS", "normal")
    return budget_experiment(
        family,
        {"max_depth": 3},
        X.iloc[tune],
        y.iloc[tune],
        groups.iloc[tune],
        is_mqtt.iloc[tune],
        X.iloc[val],
        y_val,
        groups.iloc[val],
        finalist_pred,
        config,
        ks=(1, 2),
        selectors=("ANOVA", "ExtraTrees"),
        n_boot=200,
        **kwargs,
    )


def test_budget_table_has_one_row_per_k_and_selector():
    table = run()

    assert len(table) == 4
    assert set(table["config"]) == {"ANOVA-k1", "ExtraTrees-k1", "ANOVA-k2", "ExtraTrees-k2"}
    assert table.groupby("k")["picked"].sum().tolist() == [1, 1]
    assert table.loc[~table["picked"], "mcc_validation"].isna().all()


def test_budget_selection_uses_tune_only():
    honest = run()
    flipped = make_study()[1].iloc[420:].map({"DoS": "normal", "normal": "DoS"})

    scrambled = run(y_val_override=flipped)

    assert honest["picked"].tolist() == scrambled["picked"].tolist()
    assert honest["cv_mcc"].tolist() == scrambled["cv_mcc"].tolist()
    on_validation = ["mcc_validation", "delta_vs_finalist"]
    assert not honest.loc[honest["picked"], on_validation].equals(
        scrambled.loc[scrambled["picked"], on_validation]
    )


def test_only_a_picked_equivalent_configuration_goes_to_the_device():
    table = run()

    candidates = table[table["candidate_for_device"]]
    assert candidates["picked"].all()
    assert (candidates["p_worse"] <= 0.05).all()
