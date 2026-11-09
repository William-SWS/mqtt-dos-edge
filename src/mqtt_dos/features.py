## Features temporais por fluxo e por host cliente, calculadas sem o rótulo.

import pandas as pd

TIME_COLUMN = "frame.time_epoch"
MSGTYPE_COLUMN = "mqtt.msgtype"
CLIENT_COLUMN = "ip.src"
GLOBAL_DELTA_COLUMN = "frame.time_delta"
CONNECT = 1
PUBLISH = 3
TEMPORAL_COLUMNS = ("flow_time_delta", "publish_gap", "connect_gap")
SCOPES = ("flow", "global")


def time_since_previous(  ## Segundos desde o evento anterior do mesmo grupo; NaN no primeiro evento de cada grupo.
    times: pd.Series, groups: pd.Series
) -> pd.Series:
    in_time_order = times.sort_values(kind="stable")
    return in_time_order.groupby(groups).diff()


def add_temporal_features(  ## Troca o delta global pelas três features temporais; NaN onde a feature não se aplica.
    raw: pd.DataFrame, flows: pd.Series, *, scope: str = "flow"
) -> pd.DataFrame:
    if scope not in SCOPES:
        raise ValueError(f"scope deve ser um de {SCOPES}, recebido {scope!r}")
    same_group = pd.Series(0, index=raw.index)
    by_flow = flows if scope == "flow" else same_group
    by_client = raw[CLIENT_COLUMN] if scope == "flow" else same_group
    times = raw[TIME_COLUMN]
    msgtype = raw[MSGTYPE_COLUMN]
    features = raw.copy() if scope == "global" else raw.drop(columns=GLOBAL_DELTA_COLUMN)
    if scope == "flow":
        features["flow_time_delta"] = time_since_previous(times, by_flow)
    features["publish_gap"] = time_since_previous(times[msgtype == PUBLISH], by_flow)
    features["connect_gap"] = time_since_previous(times[msgtype == CONNECT], by_client)
    return features
