import numpy as np
import pandas as pd
import pytest

from mqtt_dos.external import MIN_COVERAGE, feature_mapping_report, mapping_coverage

NAN = float("nan")
FIELDS = ["mqtt.len", "mqtt.msgtype", "frame.len", "flow_time_delta", "publish_gap"]


@pytest.fixture
def other_csv(tmp_path):  ## Um CSV com duas das cinco colunas, uma delas com metade de nulos.
    path = tmp_path / "other.csv"
    pd.DataFrame({"mqtt.len": [1.0, NAN, 3.0, NAN], "mqtt.msgtype": [1, 2, 3, 4]}).to_csv(
        path, index=False
    )
    return path


def test_mapping_report_flags_missing_columns(other_csv):
    report = feature_mapping_report(other_csv, FIELDS)

    assert report["exists"].to_dict() == {
        "mqtt.len": True,
        "mqtt.msgtype": True,
        "frame.len": False,
        "flow_time_delta": False,
        "publish_gap": False,
    }
    assert report.loc["mqtt.len", "null_share"] == 0.5
    assert np.isnan(report.loc["frame.len", "null_share"])


def test_temporal_features_are_marked_as_derived(other_csv):
    report = feature_mapping_report(other_csv, FIELDS)

    assert report["derived"].to_dict() == {
        "mqtt.len": False,
        "mqtt.msgtype": False,
        "frame.len": False,
        "flow_time_delta": True,
        "publish_gap": True,
    }


def test_an_alias_maps_a_field_to_another_name(other_csv):
    report = feature_mapping_report(other_csv, ["frame.len"], aliases={"frame.len": "mqtt.len"})

    assert report.loc["frame.len", "name_in_other"] == "mqtt.len"
    assert report.loc["frame.len", "exists"]


def test_coverage_is_the_share_of_the_features_that_exist(other_csv):
    report = feature_mapping_report(other_csv, FIELDS)

    assert (
        mapping_coverage(report, ["mqtt.len", "mqtt.msgtype", "frame.len", "publish_gap"]) == 0.5
    )
    assert mapping_coverage(report, ["mqtt.len", "mqtt.msgtype"]) >= MIN_COVERAGE


def test_a_frame_works_as_well_as_a_path():
    other = pd.DataFrame({"mqtt.len": [1.0, 2.0]})

    report = feature_mapping_report(other, ["mqtt.len"])

    assert report.loc["mqtt.len", "null_share"] == 0.0
