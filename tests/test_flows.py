import pandas as pd
import pytest

from mqtt_dos.config import RAW_DATA_PATH
from mqtt_dos.data import load_raw
from mqtt_dos.flows import flow_key

SWAP_DIRECTION = {
    "ip.src": "ip.dst",
    "ip.dst": "ip.src",
    "tcp.srcport": "tcp.dstport",
    "tcp.dstport": "tcp.srcport",
    "eth.src": "eth.dst",
    "eth.dst": "eth.src",
}


def make_packets():
    return pd.DataFrame(
        {
            "ip.src": ["10.0.0.5", "10.0.0.1", "10.0.0.5", "10.0.0.5", None],
            "ip.dst": ["10.0.0.1", "10.0.0.5", "10.0.0.1", "8.8.8.8", None],
            "tcp.srcport": [50000.0, 1883.0, 50001.0, None, None],
            "tcp.dstport": [1883.0, 50000.0, 1883.0, None, None],
            "eth.src": ["aa", "bb", "aa", "aa", "cc"],
            "eth.dst": ["bb", "aa", "bb", "bb", "aa"],
        }
    )


def test_flow_key_separates_connections():
    keys = flow_key(make_packets())

    assert keys.tolist() == [
        "10.0.0.1:1883 <-> 10.0.0.5:50000",
        "10.0.0.1:1883 <-> 10.0.0.5:50000",
        "10.0.0.1:1883 <-> 10.0.0.5:50001",
        "10.0.0.5:- <-> 8.8.8.8:-",
        "mac aa <-> cc",
    ]


def test_flow_key_is_direction_free():
    packets = make_packets()
    swapped = packets.rename(columns=SWAP_DIRECTION)

    assert flow_key(swapped).equals(flow_key(packets))


def test_flow_key_keeps_the_index():
    packets = make_packets().set_index(pd.Index([10, 20, 30, 40, 50]))

    assert flow_key(packets).index.equals(packets.index)


@pytest.mark.skipif(not RAW_DATA_PATH.exists(), reason="CSV bruto ausente")
def test_flow_count_on_real_data():
    assert flow_key(load_raw()).nunique() == 1316
