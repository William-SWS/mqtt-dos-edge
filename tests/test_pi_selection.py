import json
import pickle

import joblib
import numpy as np
import pandas as pd
import pytest

from mqtt_dos import RunConfig
from mqtt_dos.artifacts import export_config, sha256_of
from mqtt_dos.pi_selection import (
    LOWVARIANCE_ANCHORS,
    choose_for_pi,
    copy_for_pi,
    export_budget_config,
    fit_budget_pipeline,
    portable_pipeline,
    write_selection_for_pi,
)
from mqtt_dos.registry import model_registry
from mqtt_dos.selection import SCORERS, imputed_copy, top_k_fields

MODELS = ("LDA", "DecisionTree", "GradientBoosting", "RandomForest", "SVM", "QDA", "GaussianNB")
FEATURES = ["size", "gap", "qos", "kalive"]
REGISTRY = model_registry(RunConfig())


def selector_choice():  ## Uma linha escolhida (LowVariance) e uma perdedora (ANOVA) por família.
    rows = []
    for model in MODELS:
        rows.append(("LowVariance", model, 11, True))
        rows.append(("ANOVA", model, 11, False))
    return pd.DataFrame(rows, columns=["selector", "model", "n_features", "chosen"])


def model_equivalence():  ## Gradient Boosting e Random Forest são as finalistas.
    return pd.DataFrame(
        {
            "model": list(MODELS),
            "equivalent": [m in ("GradientBoosting", "RandomForest") for m in MODELS],
        }
    )


def budget(  ## k = 5 e k = 8 por família.
    *,
    models=("GradientBoosting", "RandomForest"),
    candidate=True,
):
    rows = [
        (f"MutualInformation-k{k}", k, "MutualInformation", model, candidate)
        for model in models
        for k in (5, 8)
    ]
    return pd.DataFrame(rows, columns=["config", "k", "selector", "model", "candidate_for_device"])


def test_choice_includes_anchors_once():
    table = choose_for_pi(selector_choice(), model_equivalence(), budget())

    assert table["config"].is_unique
    anchors = table[table["anchor"]]
    assert set(zip(anchors["selector"], anchors["model"], strict=True)) == set(LOWVARIANCE_ANCHORS)


def test_choice_gives_each_config_the_first_reason_that_names_it():
    table = choose_for_pi(selector_choice(), model_equivalence(), budget())

    reasons = table.set_index("config")["reason"]
    assert reasons["LowVariance__SVM"] == "chosen_by_rule"
    assert reasons["MutualInformation-k5__GradientBoosting"] == "budget"
    assert (table["reason"] == "chosen_by_rule").sum() == len(MODELS)
    assert (table["reason"] == "budget").sum() == 4


def test_choice_marks_an_anchor_that_the_rule_did_not_choose_as_anchor():
    only_some = selector_choice().query("not (model == 'SVM' and selector == 'LowVariance')")
    rows = pd.DataFrame([("LowVariance", "SVM", 11, False)], columns=only_some.columns)

    table = choose_for_pi(pd.concat([only_some, rows]), model_equivalence(), budget())

    assert table.set_index("config").loc["LowVariance__SVM", "reason"] == "anchor"


def test_choice_skips_budget_rows_that_are_not_candidates():
    table = choose_for_pi(selector_choice(), model_equivalence(), budget(candidate=False))

    assert "budget" not in set(table["reason"])


def test_choice_refuses_a_budget_candidate_from_a_family_that_is_not_a_finalist():
    with pytest.raises(ValueError, match="não é finalista"):
        choose_for_pi(selector_choice(), model_equivalence(), budget(models=("LDA",)))


def test_choice_refuses_an_anchor_that_has_no_row():
    with pytest.raises(ValueError, match="sem linha"):
        choose_for_pi(
            selector_choice(), model_equivalence(), budget(), anchors=(("Lasso", "LDA"),)
        )


def test_selection_for_pi_is_written_as_records(tmp_path):
    table = choose_for_pi(selector_choice(), model_equivalence(), budget())
    (tmp_path / "paper").mkdir()

    path = write_selection_for_pi(tmp_path / "paper", table)

    payload = json.loads(path.read_text())
    assert payload["run_name"] == "paper"
    assert [entry["config"] for entry in payload["configs"]] == list(table["config"])
    assert payload["configs"][0] == {
        "config": "LowVariance__LDA",
        "selector": "LowVariance",
        "model": "LDA",
        "k": 11,
        "reason": "chosen_by_rule",
        "anchor": True,
        "finalist": False,
    }


def synthetic_frame(  ## Quatro colunas com ausentes e um rótulo que depende de duas.
    rows=600,
    seed=0,
):
    rng = np.random.default_rng(seed)
    X = pd.DataFrame(rng.normal(size=(rows, 4)), columns=FEATURES)
    y = pd.Series(np.where(X["size"] + 0.5 * X["gap"] > 0, "DoS", "normal"))
    X = X.mask(rng.random(X.shape) < 0.1)
    return X, y


def export_source(directory, model="SVM"):  ## Treina e exporta uma configuração no formato do run.
    X, y = synthetic_frame()
    pipeline = REGISTRY[model].pipeline(42).fit(X.iloc[:400], y.iloc[:400])
    test = X.iloc[400:]
    info = {"selector": "LowVariance", "model": model}
    export_config(
        directory,
        pipeline,
        test,
        y.iloc[400:],
        test.index.to_numpy(),
        pipeline.predict(test),
        info,
    )
    return pipeline


def test_portable_pipeline_drops_the_training_package_and_keeps_the_predictions(tmp_path):
    pipeline = export_source(tmp_path / "svm")
    portable = portable_pipeline(pipeline)
    X, _ = synthetic_frame()

    assert b"mqtt_dos" in pickle.dumps(pipeline)
    assert b"mqtt_dos" not in pickle.dumps(portable)
    assert (portable.predict(X) == pipeline.predict(X)).all()
    assert np.array_equal(portable.predict_proba(X), pipeline.predict_proba(X))


def test_copy_for_pi_writes_the_portable_files_and_a_manifest_that_matches_them(tmp_path):
    export_source(tmp_path / "svm")

    manifest = copy_for_pi(tmp_path / "svm", tmp_path / "pi" / "svm")

    target = tmp_path / "pi" / "svm"
    assert sorted(path.name for path in target.iterdir()) == [
        "X_test.npy",
        "config_manifest.json",
        "pipeline.joblib",
        "y_pred_expected.npy",
        "y_test.npy",
    ]
    assert manifest["files"]["pipeline.joblib"] == sha256_of(target / "pipeline.joblib")
    assert manifest["portable_from"] != manifest["files"]["pipeline.joblib"]
    assert b"mqtt_dos" not in (target / "pipeline.joblib").read_bytes()


def test_copy_for_pi_refuses_a_run_whose_expected_predictions_do_not_match(tmp_path):
    export_source(tmp_path / "svm")
    expected = np.load(tmp_path / "svm" / "y_pred_expected.npy")
    expected[0] = 1 - expected[0]
    np.save(tmp_path / "svm" / "y_pred_expected.npy", expected)

    with pytest.raises(ValueError, match="prediz diferente"):
        copy_for_pi(tmp_path / "svm", tmp_path / "pi" / "svm")

    assert not (tmp_path / "pi").exists()


def test_fit_budget_pipeline_uses_the_fields_the_experiment_would_pick():
    X, y = synthetic_frame()

    pipeline, fields = fit_budget_pipeline(
        REGISTRY["DecisionTree"], {"max_depth": 3}, "ANOVA", 2, X, y, 42
    )

    imputed = imputed_copy(X)
    scores = SCORERS["ANOVA"](imputed, (y == "DoS").astype(int).to_numpy(), 42)
    assert fields == top_k_fields(scores, imputed.columns, 2)
    assert list(pipeline.feature_names_in_) == fields
    assert pipeline.named_steps["model"].max_depth == 3


def test_export_budget_config_goes_through_the_same_door_as_the_others(tmp_path):
    X, y = synthetic_frame()
    pipeline, fields = fit_budget_pipeline(
        REGISTRY["DecisionTree"], {}, "ANOVA", 2, X.iloc[:400], y.iloc[:400], 42
    )
    test = X.iloc[400:][fields]

    manifest = export_budget_config(
        tmp_path / "pi" / "ANOVA-k2__DecisionTree",
        pipeline,
        test,
        y.iloc[400:],
        test.index.to_numpy(),
        pipeline.predict(test),
        {"selector": "ANOVA", "model": "DecisionTree", "k": 2},
    )

    assert manifest["features"] == fields
    assert manifest["k"] == 2
    loaded = joblib.load(tmp_path / "pi" / "ANOVA-k2__DecisionTree" / "pipeline.joblib")
    assert list(loaded.feature_names_in_) == fields
