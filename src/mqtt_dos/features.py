"""Features temporais por fluxo e por host cliente, calculadas sem o rótulo."""

import pandas as pd

TIME_COLUMN = "frame.time_epoch"
MSGTYPE_COLUMN = "mqtt.msgtype"
CLIENT_COLUMN = "ip.src"
GLOBAL_DELTA_COLUMN = "frame.time_delta"
CONNECT = 1
PUBLISH = 3
TEMPORAL_COLUMNS = ("flow_time_delta", "publish_gap", "connect_gap")


def time_since_previous(times: pd.Series, groups: pd.Series) -> pd.Series:
    """Segundos desde o evento anterior do mesmo grupo; NaN no primeiro evento de cada grupo."""
    in_time_order = times.sort_values(kind="stable")
    return in_time_order.groupby(groups).diff()


def add_temporal_features(raw: pd.DataFrame, flows: pd.Series) -> pd.DataFrame:
    """Troca o delta global pelas três features temporais; NaN onde a feature não se aplica."""
    times = raw[TIME_COLUMN]
    msgtype = raw[MSGTYPE_COLUMN]
    features = raw.drop(columns=GLOBAL_DELTA_COLUMN)
    features["flow_time_delta"] = time_since_previous(times, flows)
    features["publish_gap"] = time_since_previous(times[msgtype == PUBLISH], flows)
    features["connect_gap"] = time_since_previous(times[msgtype == CONNECT], raw[CLIENT_COLUMN])
    return features
