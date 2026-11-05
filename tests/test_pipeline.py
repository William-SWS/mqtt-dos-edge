import numpy as np
import pandas as pd
import pytest
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.naive_bayes import GaussianNB
from sklearn.tree import DecisionTreeClassifier

from mqtt_dos.pipeline import build_pipeline, fit_on_tune
from mqtt_dos.split import SplitIndices

NAN = float("nan")


def make_data():
    is_dos = np.arange(20) % 2 == 0  # (1)!
    X = pd.DataFrame(
        {
            "frame.len": np.where(is_dos, 60.0, 54.0) + np.arange(20),
            "mqtt.len": np.where(is_dos, 2.0, NAN),  # (2)!
        }
    )
    y = pd.Series(np.where(is_dos, "DoS", "normal"))
    return X, y


@pytest.mark.parametrize(
    ("estimator", "scale", "calibrate"),
    [
        (DecisionTreeClassifier(random_state=0), False, False),
        (LinearDiscriminantAnalysis(), True, False),
        (GaussianNB(), True, True),
    ],
    ids=["tree", "lda-scaled", "nb-calibrated"],  # (1)!
)
def test_pipeline_accepts_nan(estimator, scale, calibrate):
    X, y = make_data()

    pipeline = build_pipeline(estimator, scale=scale, calibrate=calibrate).fit(X, y)
    proba = pipeline.predict_proba(X)

    assert proba.shape == (20, 2)
    assert np.allclose(proba.sum(axis=1), 1)  # (2)!


def test_indicator_columns_are_added():
    X, y = make_data()

    pipeline = build_pipeline(DecisionTreeClassifier(), scale=False, calibrate=False).fit(X, y)

    assert list(pipeline[:-1].get_feature_names_out()) == [
        "frame.len",
        "mqtt.len",
        "missingindicator_mqtt.len",  # (3)!
    ]


def test_fit_ignores_heldout_rows():
    X, y = make_data()
    split = SplitIndices(tune=np.arange(12), validation=np.arange(12, 16), test=np.arange(16, 20))
    corrupted = X.copy()
    corrupted.iloc[12:] = 1e9  # (1)!
    pipeline = build_pipeline(LinearDiscriminantAnalysis(), scale=True, calibrate=False)

    clean_fit = fit_on_tune(pipeline, X, y, split)
    corrupted_fit = fit_on_tune(pipeline, corrupted, y, split)

    assert np.array_equal(
        clean_fit.named_steps["scale"].mean_, corrupted_fit.named_steps["scale"].mean_
    )  # (2)!
    assert not hasattr(pipeline.named_steps["model"], "classes_")  # (3)!
