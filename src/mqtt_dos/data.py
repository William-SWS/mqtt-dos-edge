"""Carga e limpeza do dataset bruto de DoS."""

from pathlib import Path
import warnings

import pandas as pd

from mqtt_dos.config import RAW_DATA_PATH

TARGET_COLUMN = "type"
POSITIVE_CLASS = "DoS"
NEGATIVE_CLASS = "normal"

DROP_COLUMNS = (
    # Metadados do frame: timestamps absolutos, identificadores e artefatos do Wireshark
    "frame.time_delta_displayed",
    "frame.time_epoch",
    "frame.time_invalid",
    "frame.time_relative",
    "frame.coloring_rule.name",
    "frame.coloring_rule.string",
    "frame.comment",
    "frame.comment.expert",
    "frame.encap_type",
    "frame.file_off",
    "frame.ignored",
    "frame.incomplete",
    "frame.interface_id",
    "frame.interface_name",
    "frame.link_nr",
    "frame.marked",
    "frame.md5_hash",
    "frame.number",
    "frame.offset_shift",
    # Endereços IP e MAC: identificam máquinas, não padrões de tráfego
    "ip.src",
    "ip.dst",
    "eth.src",
    "eth.dst",
    # Portas TCP
    "tcp.srcport",
    "tcp.dstport",
    # Campos MQTT textuais, de sessão, compostos ou quase vazios
    "mqtt.clientid",
    "mqtt.conack.flags",
    "mqtt.conflags",
    "mqtt.dupflag",
    "mqtt.hdrflags",
    "mqtt.msg",
    "mqtt.msgid",
    "mqtt.passwd",
    "mqtt.passwd_len",
    "mqtt.proto_len",
    "mqtt.protoname",
    "mqtt.sub.qos",
    "mqtt.suback.qos",
    "mqtt.topic",
    "mqtt.username",
    "mqtt.username_len",
    "mqtt.ver",
    "mqtt.willmsg",
    "mqtt.willmsg_len",
    "mqtt.willtopic",
    "mqtt.willtopic_len",
)


def load_raw(path: Path = RAW_DATA_PATH) -> pd.DataFrame:
    """Lê o CSV bruto exportado do Wireshark."""
    return pd.read_csv(path, low_memory=False)


def drop_unused_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Remove as colunas que não generalizam ou não existem em produção."""
    missing = [column for column in DROP_COLUMNS if column not in df.columns]
    if missing:
        warnings.warn(f"colunas ausentes ignoradas na limpeza: {missing}", stacklevel=2)
    present = [column for column in DROP_COLUMNS if column in df.columns]
    return df.drop(columns=present)
