import hashlib
import json
import shutil

import joblib
import numpy as np
import pandas as pd
import pytest

from mqtt_dos.analysis import evaluate_grid
from mqtt_dos.artifacts import (
    check_parity,
    export_run,
    git_state,
    library_versions,
    load_predictions,
    prepare_run_directory,
    unfitted_pipeline,
    verify_run,
)
from mqtt_dos.split import kish_neff
from test_analysis import make_run
from test_tuning import GRID, make_selection, make_split

KEY = "LowVariance__DecisionTree"


@pytest.fixture(scope="module")
def exported(tmp_path_factory):
    X, y, groups, is_mqtt, grid = make_run()
    split, selection = make_split(), make_selection()
    parts = {
        part: evaluate_grid(
            grid, X, y, split, groups, is_mqtt, selection, GRID, part=part, n_boot=100
        )
        for part in ("validation", "test")
    }
    data = tmp_path_factory.mktemp("data") / "DoS.csv"
    data.write_text("a,b\n1,2\n")
    directory = tmp_path_factory.mktemp("runs") / "smoke"
    export_run(
        grid,
        parts["validation"],
        parts["test"],
        X,
        y,
        groups,
        split,
        selection,
        GRID,
        output_dir=directory,
        data_path=data,
    )
    return {"directory": directory, "data": data, "X": X, "y": y, "groups": groups}


def config_dir(exported, name=KEY):
    return exported["directory"] / "configs" / name


def test_exported_pipeline_reproduces_expected_predictions(exported):
    for folder in (exported["directory"] / "configs").iterdir():
        assert check_parity(folder) == []

    folder = config_dir(exported)
    pipeline = joblib.load(folder / "pipeline.joblib")
    features = json.loads((folder / "config_manifest.json").read_text())["features"]
    X = pd.DataFrame(np.load(folder / "X_test.npy"), columns=features)
    expected = np.load(folder / "y_pred_expected.npy")
    assert (pipeline.predict(X) == np.array(["DoS", "normal"])[expected]).all()


def test_manifest_hashes_match_files(exported):
    directory = exported["directory"]
    manifest = json.loads((directory / "manifest.json").read_text())

    assert verify_run(directory) == []
    for name, digest in manifest["files"].items():
        assert hashlib.sha256((directory / name).read_bytes()).hexdigest() == digest


def test_verify_run_finds_a_changed_or_missing_file(exported, tmp_path):
    copy = tmp_path / "copy"
    shutil.copytree(exported["directory"], copy)
    changed = copy / "configs" / KEY / "X_test.npy"
    changed.write_bytes(changed.read_bytes()[:-1] + b"\x00")
    (copy / "validation.csv").unlink()

    problems = verify_run(copy)

    assert f"configs/{KEY}/X_test.npy: sha256 diferente do manifesto" in problems
    assert "validation.csv: ausente" in problems


def test_x_test_is_float64_c_order_and_keeps_nan(exported):
    X_test = np.load(config_dir(exported) / "X_test.npy")

    assert X_test.dtype == np.float64
    assert X_test.flags.c_contiguous
    assert np.isnan(X_test).any()


def test_x_test_columns_follow_feature_names_in(exported):
    folder = config_dir(exported)
    pipeline = joblib.load(folder / "pipeline.joblib")
    manifest = json.loads((folder / "config_manifest.json").read_text())
    X_test = np.load(folder / "X_test.npy")
    test_rows = make_split().test

    assert manifest["features"] == list(pipeline.feature_names_in_)
    expected = exported["X"].iloc[test_rows][manifest["features"]]
    np.testing.assert_array_equal(X_test, expected.to_numpy(dtype="float64"))


def test_labels_are_codes_in_the_order_of_classes(exported):
    folder = config_dir(exported)
    manifest = json.loads((folder / "config_manifest.json").read_text())
    y_test = np.load(folder / "y_test.npy")
    expected = np.load(folder / "y_pred_expected.npy")
    proba = np.load(folder / "proba_expected.npy")

    assert manifest["classes"] == ["DoS", "normal"]
    assert y_test.dtype == np.int8
    assert (np.array(manifest["classes"])[y_test] == exported["y"].iloc[make_split().test]).all()
    assert (proba.argmax(axis=1) == expected).all()
    assert (np.load(folder / "test_index.npy") == make_split().test).all()


def test_validation_predictions_and_flows_are_saved_for_the_paired_bootstrap(exported):
    directory = exported["directory"]
    n_validation = len(make_split().validation)

    assert np.load(config_dir(exported) / "y_pred_validation.npy").shape == (n_validation,)
    assert np.load(directory / "y_validation.npy").shape == (n_validation,)
    assert np.load(directory / "groups_validation.npy").shape == (n_validation,)


def test_run_manifest_fields(exported):
    manifest = json.loads((exported["directory"] / "manifest.json").read_text())
    validation_rows = make_split().validation

    assert manifest["split_strategy"] == "flow_group_3way"
    assert manifest["data_sha256"] == hashlib.sha256(exported["data"].read_bytes()).hexdigest()
    assert manifest["k_low_variance"] == make_selection().k
    assert manifest["parts"]["validation"]["n_eff"] == pytest.approx(
        kish_neff(exported["groups"].iloc[validation_rows])
    )
    assert manifest["versions"] == library_versions()
    assert {"commit", "dirty", "config", "platform", "features_by_selector"} <= set(manifest)


def test_same_run_name_overwrites(exported, tmp_path):
    copy = tmp_path / "smoke"
    shutil.copytree(exported["directory"], copy)
    (copy / "configs" / "old__model").mkdir()

    prepare_run_directory(copy)

    assert list(copy.iterdir()) == []


def test_a_choice_folder_belongs_to_the_run_and_goes_with_it(exported, tmp_path):
    copy = tmp_path / "smoke"
    shutil.copytree(exported["directory"], copy)
    (copy / "choice").mkdir()
    (copy / "choice" / "selector_choice.csv").write_text("a\n1\n")

    prepare_run_directory(copy)

    assert list(copy.iterdir()) == []  # (1)!


def test_unfitted_pipeline_keeps_the_hyperparameters_and_drops_the_fit(exported):
    fitted = joblib.load(config_dir(exported) / "pipeline.joblib")

    fresh = unfitted_pipeline(exported["directory"], "LowVariance", "DecisionTree")

    assert fresh.named_steps["model"].get_params() == fitted.named_steps["model"].get_params()
    assert not hasattr(fresh.named_steps["model"], "tree_")  # (2)!


def test_load_predictions_gives_the_labels_of_every_configuration(exported):
    predictions = load_predictions(exported["directory"])

    folders = {path.name for path in (exported["directory"] / "configs").iterdir()}
    assert {"__".join(key) for key in predictions} == folders
    values = predictions[("LowVariance", "DecisionTree")]
    assert set(values) <= {"DoS", "normal"}
    assert len(values) == len(make_split().validation)


def test_a_folder_that_is_not_a_run_is_not_wiped(tmp_path):
    (tmp_path / "notes.txt").write_text("minhas anotações")

    with pytest.raises(FileExistsError, match="notes.txt"):
        prepare_run_directory(tmp_path)

    assert (tmp_path / "notes.txt").read_text() == "minhas anotações"


def test_git_state_outside_a_repository_is_unknown(tmp_path):
    assert git_state(tmp_path) == {"commit": None, "dirty": None}


def test_what_the_pi_selection_writes_belongs_to_the_run_and_goes_with_it(exported, tmp_path):
    copy = tmp_path / "smoke"
    shutil.copytree(exported["directory"], copy)
    (copy / "pi" / "configs").mkdir(parents=True)
    (copy / "selection_for_pi.json").write_text("{}")

    prepare_run_directory(copy)

    assert list(copy.iterdir()) == []
