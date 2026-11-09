import numpy as np
import optuna
import pandas as pd
import pytest
from sklearn.metrics import f1_score, matthews_corrcoef
from sklearn.tree import DecisionTreeClassifier

from mqtt_dos import RunConfig, tuning
from mqtt_dos.registry import ModelSpec, model_registry
from mqtt_dos.selection import FeatureSelection
from mqtt_dos.split import SplitIndices
from mqtt_dos.subsample import SubsampledClassifier
from mqtt_dos.tuning import make_folds, run_grid, suggest_params, tune_config

FAST = RunConfig(n_trials=3, cv_folds=2, models=("DecisionTree",), selectors=("LowVariance",))
TREE = model_registry(FAST)["DecisionTree"]


def make_data(n=400):
    rng = np.random.default_rng(0)
    is_dos = rng.random(n) < 0.5
    X = pd.DataFrame(
        {
            "strong": np.where(is_dos, 2.0, 0.0) + rng.normal(size=n),
            "noise": rng.normal(size=n),
        }
    )
    y = pd.Series(np.where(is_dos, "DoS", "normal"))
    groups = pd.Series([f"flow{i % 40}" for i in range(n)])
    is_mqtt = pd.Series(rng.random(n) < 0.5)
    return X, y, groups, is_mqtt


def asked(space):  ## Sorteia um trial nesse espaço, com um estudo de verdade.
    study = optuna.create_study(sampler=optuna.samplers.RandomSampler(seed=0))
    trial = study.ask()
    return suggest_params(trial, space), trial


@pytest.mark.parametrize(
    ("space", "kind"),
    [
        ({"a": ("int", 2, 20)}, "IntDistribution"),
        ({"a": ("float", 0.01, 0.95)}, "FloatDistribution"),
        ({"a": ("log_float", 0.1, 100.0)}, "FloatDistribution"),
        ({"a": ("categorical", ["x", "y"])}, "CategoricalDistribution"),
    ],
)
def test_suggest_params_translates_each_kind(space, kind):
    _, trial = asked(space)

    assert type(trial.distributions["a"]).__name__ == kind


def test_log_float_uses_a_log_scale():
    _, trial = asked({"a": ("log_float", 0.1, 100.0)})

    assert trial.distributions["a"].log


@pytest.mark.parametrize("solver", ["svd", "lsqr"])
def test_condition_controls_shrinkage(solver):
    space = {
        "solver": ("categorical", [solver]),
        "shrinkage": ("categorical", ["auto", None], {"solver": "lsqr"}),
    }

    params, _ = asked(space)

    assert ("shrinkage" in params) == (solver == "lsqr")


def test_unknown_kind_is_refused():
    with pytest.raises(ValueError, match="desconhecido"):
        asked({"a": ("inteiro", 1, 2)})


def test_every_registry_space_can_be_sampled():
    for spec in model_registry(RunConfig()).values():
        params, _ = asked(spec.search_space)
        spec.factory(0).set_params(**params)


def test_params_reach_the_model_inside_the_wrappers():
    spec = model_registry(RunConfig(tune_subsample={"SVM": 50}))["SVM"]

    calibrated = spec.pipeline(0, params={"C": 7.0}).named_steps["model"]

    assert calibrated.estimator.estimator.C == 7.0


def test_folds_do_not_split_flows():
    _, y, groups, is_mqtt = make_data()

    folds = make_folds(y, groups, is_mqtt, RunConfig(cv_folds=4))

    assert len(folds) == 4
    for fit_rows, check_rows in folds:
        assert not set(groups.iloc[fit_rows]) & set(groups.iloc[check_rows])


def test_objective_is_mcc():
    X, y, groups, is_mqtt = make_data()
    folds = make_folds(y, groups, is_mqtt, FAST)
    spec = ModelSpec(
        "Tree",
        lambda seed: DecisionTreeClassifier(random_state=seed),
        {"max_depth": ("categorical", [2])},
        needs_scaling=False,
        needs_calibration=False,
    )
    mcc, f1_macro = [], []
    for fit_rows, check_rows in folds:
        tree = spec.pipeline(FAST.random_state, params={"max_depth": 2})
        predicted = tree.fit(X.iloc[fit_rows], y.iloc[fit_rows]).predict(X.iloc[check_rows])
        mcc.append(matthews_corrcoef(y.iloc[check_rows], predicted))
        f1_macro.append(f1_score(y.iloc[check_rows], predicted, average="macro"))

    row = tune_config("LowVariance", spec, X, y, folds, FAST).row

    assert row["cv_mcc"] == pytest.approx(np.mean(mcc))
    assert row["cv_f1_macro"] == pytest.approx(np.mean(f1_macro))
    assert row["cv_f1_macro"] != pytest.approx(row["cv_mcc"])


def test_study_is_deterministic_with_seed():
    X, y, groups, is_mqtt = make_data()
    folds = make_folds(y, groups, is_mqtt, FAST)

    first = tune_config("LowVariance", TREE, X, y, folds, FAST).trials
    second = tune_config("LowVariance", TREE, X, y, folds, FAST).trials

    pd.testing.assert_frame_equal(first, second)


def test_final_fit_uses_the_best_params():
    X, y, groups, is_mqtt = make_data()
    folds = make_folds(y, groups, is_mqtt, FAST)

    result = tune_config("LowVariance", TREE, X, y, folds, FAST)

    best = result.trials.loc[result.trials["value"].idxmax()]
    tree = result.pipeline.named_steps["model"]
    assert tree.max_depth == best["params_max_depth"]
    assert result.row["cv_mcc"] == best["value"]
    assert result.pipeline.predict(X).shape == (len(X),)


def test_svm_subsample_is_part_of_estimator(monkeypatch):
    X, y, groups, is_mqtt = make_data()
    config = RunConfig(n_trials=1, cv_folds=2, tune_subsample={"SVM": 50})
    folds = make_folds(y, groups, is_mqtt, config)
    n_train = []
    original_fit = SubsampledClassifier.fit

    def spy(self, X, y):
        fitted = original_fit(self, X, y)
        n_train.append(fitted.n_train_)
        return fitted

    monkeypatch.setattr(SubsampledClassifier, "fit", spy)
    spec = model_registry(config)["SVM"]

    result = tune_config("LowVariance", spec, X, y, folds, config)

    assert set(n_train) == {50}
    final_svm = result.pipeline.named_steps["model"].calibrated_classifiers_[0].estimator
    assert final_svm.n_train_ == 50


def broken_spec():
    return ModelSpec(
        "DecisionTree",
        lambda seed: DecisionTreeClassifier(random_state=seed),
        {"max_depth": ("int", -5, -1)},
        needs_scaling=False,
        needs_calibration=False,
    )


def test_failed_trials_are_pruned_and_the_config_is_failed():
    X, y, groups, is_mqtt = make_data()
    folds = make_folds(y, groups, is_mqtt, FAST)

    result = tune_config("LowVariance", broken_spec(), X, y, folds, FAST)

    assert result.row["status"] == "failed"
    assert result.row["n_pruned"] == FAST.n_trials
    assert np.isnan(result.row["cv_mcc"])
    assert result.pipeline is None
    assert result.trials["state"].eq("PRUNED").all()
    assert "max_depth" in result.trials["user_attrs_error"].iloc[0]


def test_programming_error_is_not_hidden():
    X, y, groups, is_mqtt = make_data()
    folds = make_folds(y, groups, is_mqtt, FAST)
    spec = ModelSpec(
        "Tree",
        lambda seed: DecisionTreeClassifier(random_states=seed),
        {"max_depth": ("int", 2, 3)},
        needs_scaling=False,
        needs_calibration=False,
    )

    with pytest.raises(TypeError):
        tune_config("LowVariance", spec, X, y, folds, FAST)


def make_split():
    return SplitIndices(
        tune=np.arange(0, 240), validation=np.arange(240, 320), test=np.arange(320, 400)
    )


def make_selection():
    return FeatureSelection(
        ["strong", "noise"], 1, {"LowVariance": ["strong", "noise"], "ANOVA": ["strong"]}
    )


GRID = RunConfig(
    n_trials=2, cv_folds=2, models=("LDA", "DecisionTree"), selectors=("LowVariance", "ANOVA")
)


def smoke_grid(**kwargs):
    X, y, groups, is_mqtt = make_data()
    return run_grid(X, y, make_split(), groups, is_mqtt, make_selection(), GRID, **kwargs)


def test_failed_config_does_not_abort_grid(monkeypatch):
    registry = {"DecisionTree": broken_spec(), "LDA": model_registry(GRID)["LDA"]}
    monkeypatch.setattr(tuning, "model_registry", lambda config: registry)

    grid = smoke_grid()

    assert grid.table.groupby("model")["status"].unique().map(list).to_dict() == {
        "DecisionTree": ["failed"],
        "LDA": ["ok"],
    }
    assert ("LowVariance", "LDA") in grid.pipelines
    assert ("LowVariance", "DecisionTree") not in grid.pipelines


def test_grid_smoke():
    grid = smoke_grid()

    assert len(grid.table) == 4
    assert grid.table["status"].eq("ok").all()
    assert len(grid.pipelines) == 4
    assert list(grid.pipelines["ANOVA", "LDA"].feature_names_in_) == ["strong"]
    assert len(grid.trials["ANOVA", "LDA"]) == GRID.n_trials


def test_grid_has_no_heldout_columns():
    columns = smoke_grid().table.columns

    assert not [name for name in columns if "validation" in name or "test" in name]


def test_grid_ignores_heldout_rows():
    X, y, groups, is_mqtt = make_data()
    split = make_split()
    heldout = np.concatenate([split.validation, split.test])
    corrupted_X, corrupted_y = X.copy(), y.copy()
    corrupted_X.iloc[heldout] = 1e9
    corrupted_y.iloc[heldout] = "DoS"

    clean = smoke_grid().table
    corrupted = run_grid(corrupted_X, corrupted_y, split, groups, is_mqtt, make_selection(), GRID)

    assert clean["cv_mcc"].tolist() == corrupted.table["cv_mcc"].tolist()


def test_parallel_grid_matches_serial():
    serial = smoke_grid(n_jobs=1).table
    parallel = smoke_grid(n_jobs=2).table

    assert serial["cv_mcc"].tolist() == parallel["cv_mcc"].tolist()
    assert serial["best_params"].tolist() == parallel["best_params"].tolist()
