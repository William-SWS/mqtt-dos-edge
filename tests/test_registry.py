import numpy as np
import pandas as pd
import pytest

from mqtt_dos import RunConfig
from mqtt_dos.config import MODEL_NAMES
from mqtt_dos.registry import SPECS, model_registry

NAN = float("nan")
FLAGS = {
    "LDA": (True, False),
    "QDA": (True, True),
    "GaussianNB": (False, True),
    "DecisionTree": (False, False),
    "RandomForest": (False, False),
    "GradientBoosting": (False, False),
    "SVM": (True, True),
}


def make_data(n=240):
    rng = np.random.default_rng(0)
    is_dos = np.arange(n) % 2 == 0
    X = pd.DataFrame(
        {
            "frame.len": np.where(is_dos, 60.0, 54.0) + rng.normal(size=n),
            "frame.cap_len": rng.normal(size=n),
            "mqtt.len": np.where(is_dos, 2.0 + rng.normal(size=n), NAN),
        }
    )
    y = pd.Series(np.where(is_dos, "DoS", "normal"))
    return X, y


def test_registry_has_seven_models():
    registry = model_registry(RunConfig())

    assert list(registry) == list(MODEL_NAMES)


def test_registry_follows_the_config():
    registry = model_registry(RunConfig(models=("LDA", "SVM")))

    assert list(registry) == ["LDA", "SVM"]


@pytest.mark.parametrize("name", MODEL_NAMES)
def test_scaling_and_calibration_flags(name):
    spec = model_registry(RunConfig())[name]

    assert (spec.needs_scaling, spec.needs_calibration) == FLAGS[name]


@pytest.mark.parametrize("spec", SPECS, ids=lambda spec: spec.name)
def test_search_space_uses_real_parameters(spec):
    parameters = spec.factory(0).get_params()

    for name, (kind, *_) in spec.search_space.items():
        assert name in parameters
        assert kind in {"int", "float", "log_float", "categorical"}


@pytest.mark.parametrize("spec", SPECS, ids=lambda spec: spec.name)
def test_pipeline_accepts_nan_and_returns_probabilities(spec):
    X, y = make_data()

    pipeline = spec.pipeline(0).fit(X, y)
    proba = pipeline.predict_proba(X)

    assert proba.shape == (len(y), 2)
    assert np.allclose(proba.sum(axis=1), 1)
    assert list(pipeline.classes_) == ["DoS", "normal"]


def test_factories_return_fresh_estimators():
    spec = model_registry(RunConfig())["DecisionTree"]

    assert spec.factory(0) is not spec.factory(0)


def test_calibrated_qda_has_one_base_estimator():
    X, y = make_data()
    spec = model_registry(RunConfig())["QDA"]

    model = spec.pipeline(0).fit(X, y).named_steps["model"]

    assert len(model.calibrated_classifiers_) == 1


def test_calibration_can_be_turned_off():
    X, y = make_data()
    spec = model_registry(RunConfig())["QDA"]

    model = spec.pipeline(0, calibrate=False).fit(X, y).named_steps["model"]

    assert not hasattr(model, "calibrated_classifiers_")