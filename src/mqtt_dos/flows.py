"""Chave de fluxo: a conversa a que cada pacote pertence."""

import pandas as pd

NO_PORT = "-"


def endpoint_pair(a: pd.Series, b: pd.Series) -> pd.Series:
    """'menor <-> maior' em cada linha: a mesma chave nos dois sentidos."""
    a_first = a <= b
    return a.where(a_first, b) + " <-> " + b.where(a_first, a)


def _port(port: pd.Series) -> pd.Series:
    """Porta como texto ('1883', e não '1883.0'); '-' quando o pacote não tem porta TCP."""
    return port.astype("Int64").astype(str).fillna(NO_PORT)


def flow_key(raw: pd.DataFrame) -> pd.Series:
    """Fluxo bidirecional de cada pacote: IP:porta das duas pontas; sem IP, o par de MAC."""
    source = raw["ip.src"] + ":" + _port(raw["tcp.srcport"])
    destination = raw["ip.dst"] + ":" + _port(raw["tcp.dstport"])
    by_ip = endpoint_pair(source, destination)
    by_mac = "mac " + endpoint_pair(raw["eth.src"], raw["eth.dst"])
    return by_ip.where(raw["ip.src"].notna(), by_mac).rename("flow")
