import numpy as np
import pandas as pd
import pytest

from mqtt_dos.split import kish_neff, split_three_way

FLOW_SIZE = 10
KINDS = ["dos"] * 20 + ["normal"] * 20 + ["mqtt_normal"] * 5  # (1)!


def make_packets():
    kinds = pd.Series(np.repeat(KINDS, FLOW_SIZE))  # (2)!
    groups = pd.Series(np.repeat([f"flow{i}" for i in range(len(KINDS))], FLOW_SIZE))
    y = kinds.map({"dos": "DoS", "normal": "normal", "mqtt_normal": "normal"})
    is_mqtt = kinds != "normal"
    return y, groups, is_mqtt


def parts_of(split):
    return {"tune": split.tune, "validation": split.validation, "test": split.test}


def test_no_flow_is_shared_between_parts():
    y, groups, is_mqtt = make_packets()

    parts = parts_of(split_three_way(y, groups, is_mqtt))

    flows = [set(groups.iloc[rows]) for rows in parts.values()]  # (1)!
    assert flows[0].isdisjoint(flows[1])
    assert flows[0].isdisjoint(flows[2])
    assert flows[1].isdisjoint(flows[2])
    assert sorted(np.concatenate(list(parts.values()))) == list(range(len(y)))  # (2)!


def test_parts_are_stratified():
    y, groups, is_mqtt = make_packets()
    dos_share = (y == "DoS").mean()
    mqtt_normal = (is_mqtt & (y == "normal")).to_numpy()

    parts = parts_of(split_three_way(y, groups, is_mqtt))

    for rows in parts.values():
        assert (y.iloc[rows] == "DoS").mean() == pytest.approx(dos_share, abs=0.03)  # (3)!
        assert mqtt_normal[rows].sum() >= 0.15 * mqtt_normal.sum()  # (4)!


def test_kish_neff_known_value():
    assert kish_neff(pd.Series(["a", "b", "c", "c"])) == pytest.approx(16 / 6)  # (5)!
