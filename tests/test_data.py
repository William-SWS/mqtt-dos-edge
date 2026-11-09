import pandas as pd
import pytest

from mqtt_dos.data import DROP_COLUMNS, TARGET_COLUMN, drop_unused_columns


def make_frame(columns):
    return pd.DataFrame({column: [1.0, 2.0] for column in columns})


def test_drop_columns_has_46_unique_names():
    assert len(DROP_COLUMNS) == 46
    assert len(set(DROP_COLUMNS)) == 46


def test_drop_removes_listed_columns_and_keeps_the_rest():
    raw = make_frame([*DROP_COLUMNS, "frame.len", "mqtt.msgtype", TARGET_COLUMN])

    clean = drop_unused_columns(raw)

    assert list(clean.columns) == ["frame.len", "mqtt.msgtype", TARGET_COLUMN]


def test_drop_does_not_change_the_input():
    raw = make_frame([*DROP_COLUMNS, "frame.len"])

    drop_unused_columns(raw)

    assert len(raw.columns) == 47


def test_missing_columns_are_ignored_with_a_warning():
    raw = make_frame(["frame.number", "frame.len"])

    with pytest.warns(UserWarning, match="frame.time_epoch"):
        clean = drop_unused_columns(raw)

    assert list(clean.columns) == ["frame.len"]
