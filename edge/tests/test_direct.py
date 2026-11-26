from pathlib import Path

import numpy as np
import pytest
from sklearn.calibration import CalibratedClassifierCV
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis, QuadraticDiscriminantAnalysis
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.naive_bayes import GaussianNB
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

from conftest import CLASSES, make_data, write_config
from edge_bench import direct
from edge_bench.direct import load_direct_predict, load_predict, make_direct_predict
from edge_bench.matrix import claim_predictor, plan_batch_sweep, plan_capacity_in_process


def calibrated(  ## O modelo envolvido na calibração sigmoide, como no treino.
    model,
) -> CalibratedClassifierCV:
    return CalibratedClassifierCV(model, method="sigmoid", cv=3, ensemble=False)


def fitted(  ## Um Pipeline como o do treino (imputação com indicador, escala opcional), ajustado em dados sintéticos.
    model, scale: bool
) -> Pipeline:
    X, y = make_data(rows=2000, seed=1)
    steps = [("impute", SimpleImputer(strategy="constant", fill_value=0, add_indicator=True))]
    if scale:
        steps.append(("scale", StandardScaler()))
    return Pipeline([*steps, ("model", model)]).fit(X, np.array(CLASSES)[y])


@pytest.mark.parametrize(
    ("model", "scale"),
    [
        (DecisionTreeClassifier(max_depth=8, random_state=0), False),
        (LinearDiscriminantAnalysis(), True),
        (calibrated(GaussianNB()), False),
        (calibrated(QuadraticDiscriminantAnalysis(reg_param=0.05)), True),
        (calibrated(SVC(C=1.0, gamma="scale")), True),
        (GradientBoostingClassifier(n_estimators=20, max_depth=3, random_state=0), False),
        (RandomForestClassifier(n_estimators=15, max_depth=6, random_state=0), False),
    ],
)
def test_direct_predict_matches_the_pipeline_in_batches_and_single_rows(model, scale):
    pipeline = fitted(model, scale)
    predict = make_direct_predict(pipeline)
    X, _ = make_data(rows=500, seed=2)

    assert np.array_equal(predict(X), pipeline.predict(X))
    assert all(
        np.array_equal(predict(X[i : i + 1]), pipeline.predict(X[i : i + 1])) for i in range(50)
    )


def test_direct_predict_refuses_other_models():
    with pytest.raises(ValueError, match="não cobre GaussianNB"):
        make_direct_predict(fitted(GaussianNB(), scale=False))


def test_load_direct_predict_refuses_a_predictor_that_diverges(config_dir, monkeypatch):
    monkeypatch.setattr(direct, "make_direct_predict", lambda p: lambda X: np.full(len(X), "DoS"))

    with pytest.raises(ValueError, match="diverge do Pipeline"):
        load_direct_predict(config_dir)


def test_load_predict_gives_the_same_labels_with_both_predictors(config_dir):
    X = np.load(config_dir / "X_test.npy")

    assert np.array_equal(load_predict(config_dir)(X), load_predict(config_dir, "direto")(X))


def test_only_the_direct_predictor_changes_the_child_arguments(tmp_path: Path):
    tree = "LowVariance__DecisionTree"
    default = plan_batch_sweep(tmp_path, (tree,), processes=1) + plan_capacity_in_process(
        tmp_path, (tree,), processes=1
    )
    chosen = plan_batch_sweep(tmp_path, (tree,), processes=1, predictor="direto")

    assert all("--predictor" not in c.cell.child for c in default)
    assert all(c.cell.child[-2:] == ["--predictor", "direto"] for c in chosen)


def test_a_folder_measured_with_one_predictor_refuses_the_other(tmp_path: Path):
    old = tmp_path / "pipeline_part"
    old.mkdir()
    (old / "x.cell.json").write_text("{}")
    claim_predictor(old, "pipeline")
    with pytest.raises(SystemExit):
        claim_predictor(old, "direto")

    new = tmp_path / "direct_part"
    claim_predictor(new, "direto")
    claim_predictor(new, "direto")
    with pytest.raises(SystemExit):
        claim_predictor(new, "pipeline")


def test_direct_batch_and_capacity_parts_end_to_end(tmp_path: Path):
    from edge_bench.matrix import BATCH_SWEEP, CAPACITY_IN_PROCESS, analyze, run_matrix

    write_config(tmp_path / "configs" / "LowVariance__DecisionTree")
    configs, out = tmp_path / "configs", tmp_path / "matriz"
    tree = ("LowVariance__DecisionTree",)
    batches = plan_batch_sweep(configs, tree, {1: (50, 5)}, processes=1, predictor="direto")
    records = run_matrix(batches, out / BATCH_SWEEP, scope=False)
    assert records[0]["ok"], records
    assert records[0]["result"]["preditor"] == "direto"
    capacity = plan_capacity_in_process(
        configs,
        tree,
        processes=1,
        predictor="direto",
        window_s=0.3,
        rate_min=10,
        rate_max=40,
        rate_points=2,
        refine_steps=0,
    )
    records = run_matrix(capacity, out / CAPACITY_IN_PROCESS, scope=False)
    assert records[0]["result"]["preditor"] == "direto"
    assert records[0]["result"]["capacidade_rps"] == pytest.approx(40)
    assert analyze(out, n_boot=50)[BATCH_SWEEP]["por_condicao"][0]["lote"] == 1
