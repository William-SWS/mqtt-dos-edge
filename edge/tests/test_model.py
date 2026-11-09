import warnings

import numpy as np
import pytest
from sklearn.ensemble import RandomForestClassifier

from conftest import FEATURES, make_data, write_config
from edge_bench.model import load_pipeline, make_predict, single_job


def test_load_pipeline_accepts_arrays_without_the_feature_names_warning(config_dir):
    pipeline = load_pipeline(config_dir)
    X, _ = make_data(rows=5)

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        pipeline.predict(X)


def test_load_pipeline_rejects_the_same_features_in_another_order(tmp_path):
    shuffled = FEATURES[::-1]
    write_config(tmp_path / "config", manifest_features=shuffled)

    with pytest.raises(ValueError, match="diferem das do manifesto"):
        load_pipeline(tmp_path / "config")


def test_single_job_pins_every_n_jobs_parameter(tmp_path):
    forest = RandomForestClassifier(n_estimators=3, n_jobs=4, random_state=0)
    write_config(tmp_path / "config", model=forest)
    pipeline = load_pipeline(tmp_path / "config")

    assert pipeline.get_params()["model__n_jobs"] == 1
    assert single_job(pipeline) == {"model__n_jobs": 1}


def test_make_predict_returns_the_pipeline_labels(config_dir):
    pipeline = load_pipeline(config_dir)
    X, _ = make_data(rows=20)

    assert (make_predict(pipeline)(X) == pipeline.predict(X)).all()
    assert isinstance(make_predict(pipeline)(X), np.ndarray)
