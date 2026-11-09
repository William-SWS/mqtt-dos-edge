## Validação externa: o que um dataset de outro testbed oferece das features do pipeline.

from pathlib import Path

import pandas as pd

from mqtt_dos.features import TEMPORAL_COLUMNS
from mqtt_dos.selection import NEEDS_MSGTYPE

MIN_COVERAGE = 0.70
DERIVED_FIELDS = (*TEMPORAL_COLUMNS, *NEEDS_MSGTYPE)


def feature_mapping_report(  ## Para cada campo: se ele existe no outro dataset, com que nome e com que fração de nulos.
    mqttset_csv: Path | str | pd.DataFrame,
    fields: list[str],
    *,
    aliases: dict[str, str] | None = None,
) -> pd.DataFrame:
    other = mqttset_csv if isinstance(mqttset_csv, pd.DataFrame) else pd.read_csv(mqttset_csv)
    aliases = aliases or {}
    rows = {}
    for field in fields:
        name = aliases.get(field, field)
        found = name in other.columns
        rows[field] = {
            "exists": found,
            "name_in_other": name if found else None,
            "null_share": float(other[name].isna().mean()) if found else float("nan"),
            "derived": field in DERIVED_FIELDS,
        }
    return pd.DataFrame.from_dict(rows, orient="index")


def mapping_coverage(  ## A fração dos campos de uma configuração que existem no outro dataset.
    report: pd.DataFrame, features: list[str]
) -> float:
    return float(report.loc[features, "exists"].mean())
