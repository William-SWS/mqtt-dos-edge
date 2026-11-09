import pandas as pd
from pandas.testing import assert_frame_equal, assert_series_equal
import pytest

from mqtt_dos.config import RAW_DATA_PATH
from mqtt_dos.data import TARGET_COLUMN, drop_unused_columns, load_raw
from mqtt_dos.features import TEMPORAL_COLUMNS, add_temporal_features
from mqtt_dos.flows import flow_key

NAN = float("nan")


def make_stream():
    return pd.DataFrame(
        {
            "frame.time_epoch": [0.0, 1.0, 1.5, 2.0, 4.0, 6.0, 7.0],
            "frame.time_delta": [0.0, 1.0, 0.5, 0.5, 2.0, 2.0, 1.0],
            "ip.src": ["A", "A", "B", "B", "A", "A", "A"],
            "mqtt.msgtype": [1.0, 3.0, None, 3.0, 3.0, 1.0, 3.0],
            "type": ["normal", "DoS", "normal", "normal", "normal", "DoS", "DoS"],
        }
    )


FLOWS = pd.Series(["a", "a", "b", "b", "a", "c", "c"])


def expected(column, values):
    return pd.Series(values, name=column)


def test_first_packet_of_flow_is_nan():
    features = add_temporal_features(make_stream(), FLOWS)

    assert_series_equal(
        features["flow_time_delta"],
        expected("flow_time_delta", [NAN, 1.0, NAN, 0.5, 3.0, NAN, 1.0]),
    )


def test_gap_only_counts_same_flow():
    features = add_temporal_features(make_stream(), FLOWS)

    assert_series_equal(
        features["publish_gap"],
        expected("publish_gap", [NAN, NAN, NAN, NAN, 3.0, NAN, NAN]),
    )


def test_connect_gap_is_per_client_host():
    features = add_temporal_features(make_stream(), FLOWS)

    assert_series_equal(
        features["connect_gap"],
        expected("connect_gap", [NAN, NAN, NAN, NAN, NAN, 6.0, NAN]),
    )


def test_temporal_features_do_not_depend_on_the_label():
    stream = make_stream()
    relabeled = stream.assign(type=stream["type"][::-1].to_numpy())

    columns = list(TEMPORAL_COLUMNS)
    assert_frame_equal(
        add_temporal_features(stream, FLOWS)[columns],
        add_temporal_features(relabeled, FLOWS)[columns],
    )


def test_features_follow_time_not_row_order():
    stream = make_stream()
    shuffled = stream.sample(frac=1, random_state=0)

    assert_frame_equal(
        add_temporal_features(shuffled, FLOWS).sort_index(),
        add_temporal_features(stream, FLOWS),
    )


def test_global_time_delta_is_dropped():
    stream = make_stream()

    features = add_temporal_features(stream, FLOWS)

    kept = [column for column in stream.columns if column != "frame.time_delta"]
    assert list(features.columns) == [*kept, *TEMPORAL_COLUMNS]
    assert "frame.time_delta" in stream.columns


@pytest.mark.skipif(not RAW_DATA_PATH.exists(), reason="CSV bruto ausente")
def test_candidate_count_after_temporal_features():
    raw = load_raw()

    data = drop_unused_columns(add_temporal_features(raw, flow_key(raw)))

    assert data.shape == (94_625, 23)
    assert TARGET_COLUMN in data.columns


def test_global_scope_keeps_the_wireshark_delta_and_widens_the_gaps():
    stream = make_stream()

    features = add_temporal_features(stream, FLOWS, scope="global")

    assert "flow_time_delta" not in features.columns
    assert_series_equal(features["frame.time_delta"], stream["frame.time_delta"])
    assert_series_equal(
        features["publish_gap"],
        expected("publish_gap", [NAN, NAN, NAN, 1.0, 2.0, NAN, 3.0]),
    )


def test_global_scope_puts_every_host_in_one_group():
    stream = pd.DataFrame(
        {
            "frame.time_epoch": [0.0, 1.0, 2.0],
            "frame.time_delta": [0.0, 1.0, 1.0],
            "ip.src": ["A", "B", "A"],
            "mqtt.msgtype": [1.0, 1.0, 1.0],
            "type": ["DoS", "DoS", "DoS"],
        }
    )

    features = add_temporal_features(stream, pd.Series(["a", "b", "a"]), scope="global")

    assert_series_equal(features["connect_gap"], expected("connect_gap", [NAN, 1.0, 1.0]))


def test_unknown_scope_is_refused():
    with pytest.raises(ValueError, match="scope"):
        add_temporal_features(make_stream(), FLOWS, scope="por_fluxo")
