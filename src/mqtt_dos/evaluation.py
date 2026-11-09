from collections.abc import Callable
from dataclasses import dataclass
import math
from statistics import NormalDist
import time

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    log_loss,
    matthews_corrcoef,
    precision_score,
)
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import Pipeline

from mqtt_dos.data import NEGATIVE_CLASS, POSITIVE_CLASS, TARGET_COLUMN

LABELS = [NEGATIVE_CLASS, POSITIVE_CLASS]


@dataclass(frozen=True)
class EvaluationResult:  ## Métricas da parte inteira e de cada recorte, as predições e o tempo do `predict`.
    metrics: dict[str, float]
    subsets: dict[str, dict[str, float]]
    y_pred: np.ndarray
    predict_seconds: float


def _ratio(numerator: int, denominator: int) -> float:
    return numerator / denominator if denominator else float("nan")


def classification_metrics(
    y_true: np.ndarray, y_pred: np.ndarray, proba: np.ndarray, classes: np.ndarray
) -> dict[str, float]:
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=LABELS).ravel()
    return {
        "n": len(y_true),
        "accuracy": accuracy_score(y_true, y_pred),
        "precision_weighted": precision_score(y_true, y_pred, average="weighted", zero_division=0),
        "f1_weighted": f1_score(y_true, y_pred, average="weighted"),
        "f1_macro": f1_score(y_true, y_pred, average="macro"),
        "log_loss": log_loss(y_true, proba, labels=classes),
        "mcc": matthews_corrcoef(y_true, y_pred),
        "recall_dos": _ratio(tp, tp + fn),
        "fpr_normal": _ratio(fp, fp + tn),
        "fp": int(fp),
        "fn": int(fn),
    }


def evaluate(
    pipeline: Pipeline,
    X: pd.DataFrame,
    y: pd.Series,
    *,
    is_mqtt: pd.Series | None = None,
    seen_mask: np.ndarray | None = None,
) -> EvaluationResult:
    start = time.perf_counter()
    y_pred = pipeline.predict(X)
    predict_seconds = time.perf_counter() - start
    proba = pipeline.predict_proba(X)
    y_true = y.to_numpy()

    def on(rows: np.ndarray) -> dict[str, float]:
        return classification_metrics(y_true[rows], y_pred[rows], proba[rows], pipeline.classes_)

    subsets = {}
    if is_mqtt is not None:
        mqtt = is_mqtt.to_numpy()
        subsets["mqtt"], subsets["non_mqtt"] = on(mqtt), on(~mqtt)
    if seen_mask is not None:
        subsets["seen"], subsets["unseen"] = on(seen_mask), on(~seen_mask)
    everything = np.ones(len(y_true), dtype=bool)
    return EvaluationResult(
        metrics=on(everything), subsets=subsets, y_pred=y_pred, predict_seconds=predict_seconds
    )


def vector_ids(X: pd.DataFrame) -> pd.Series:
    return pd.util.hash_pandas_object(X, index=False)


def seen_mask(X: pd.DataFrame, reference: np.ndarray, rows: np.ndarray) -> np.ndarray:
    ids = vector_ids(X)
    return ids.iloc[rows].isin(ids.iloc[reference]).to_numpy()


def bayes_ceiling(  ## MCC do oráculo que prevê o rótulo majoritário de cada vetor idêntico.
    X: pd.DataFrame, y: pd.Series, eval_idx: np.ndarray
) -> float:
    ids = vector_ids(X)
    majority = pd.crosstab(ids, y).idxmax(axis=1)
    oracle = ids.map(majority)
    return matthews_corrcoef(y.iloc[eval_idx], oracle.iloc[eval_idx])


def bootstrap_ci(
    y: np.ndarray,
    pred: np.ndarray,
    *,
    metric: Callable[[np.ndarray, np.ndarray], float],
    groups: np.ndarray | pd.Series,
    n_boot: int = 2000,
    seed: int = 42,
) -> tuple[float, float]:
    groups = pd.Series(np.asarray(groups))
    rows_of = list(groups.groupby(groups).indices.values())
    rng = np.random.default_rng(seed)
    values = []
    for _ in range(n_boot):
        drawn = rng.integers(len(rows_of), size=len(rows_of))
        rows = np.concatenate([rows_of[group] for group in drawn])
        values.append(metric(y[rows], pred[rows]))
    low, high = np.percentile(values, [2.5, 97.5])
    return float(low), float(high)


def wilson_interval(  ## Intervalo de Wilson para a proporção k/n.
    k: int, n: int, confidence: float = 0.95
) -> tuple[float, float]:
    z = NormalDist().inv_cdf((1 + confidence) / 2)
    p = k / n
    center = (p + z**2 / (2 * n)) / (1 + z**2 / n)
    half = z * math.sqrt(p * (1 - p) / n + z**2 / (4 * n**2)) / (1 + z**2 / n)
    return center - half, center + half


MSGTYPE_NAMES = {
    0: "reservado (0)",
    1: "CONNECT",
    2: "CONNACK",
    3: "PUBLISH",
    4: "PUBACK",
    5: "PUBREC",
    6: "PUBREL",
    7: "PUBCOMP",
    8: "SUBSCRIBE",
    9: "SUBACK",
    10: "UNSUBSCRIBE",
    11: "UNSUBACK",
    12: "PINGREQ",
    13: "PINGRESP",
    14: "DISCONNECT",
    15: "reservado (15)",
}
NOT_MQTT = 99  # fora dos 16 códigos possíveis: o pacote não tem o campo `mqtt.msgtype`
MSGTYPE_NAMES[NOT_MQTT] = "não MQTT"


def oof_predictions(  ## A predição de cada linha por um modelo que não viu o fluxo dela, numa CV agrupada.
    pipeline: Pipeline,
    X: pd.DataFrame,
    y: pd.Series,
    groups: pd.Series,
    *,
    n_splits: int = 5,
    seed: int = 42,
    strata: np.ndarray | None = None,
) -> np.ndarray:
    folds = StratifiedGroupKFold(n_splits, shuffle=True, random_state=seed)
    labels = np.asarray(y if strata is None else strata)
    predicted = np.full(len(y), "", dtype=object)
    for fit_rows, check_rows in folds.split(np.zeros(len(y)), labels, groups.to_numpy()):
        fitted = clone(pipeline).fit(X.iloc[fit_rows], y.iloc[fit_rows])
        predicted[check_rows] = fitted.predict(X.iloc[check_rows])
    return predicted.astype(str)


def evaluate_by_msgtype(  ## Por tipo de mensagem MQTT: n, recall de DoS, FP, FPR e o IC de Wilson do FPR.
    y: pd.Series, predicted: np.ndarray, msgtype: pd.Series
) -> pd.DataFrame:
    is_dos = (y == POSITIVE_CLASS).to_numpy()
    flagged = np.asarray(predicted) == POSITIVE_CLASS
    kinds = msgtype.fillna(NOT_MQTT).astype(int).to_numpy()
    rows = {}
    for kind in np.unique(kinds):
        here = kinds == kind
        n_dos, n_normal = int((here & is_dos).sum()), int((here & ~is_dos).sum())
        false_alarms = int((here & ~is_dos & flagged).sum())
        low, high = wilson_interval(false_alarms, n_normal) if n_normal else (np.nan, np.nan)
        rows[MSGTYPE_NAMES[kind]] = {
            "n": int(here.sum()),
            "n_dos": n_dos,
            "n_normal": n_normal,
            "recall_dos": _ratio(int((here & is_dos & flagged).sum()), n_dos),
            "fp": false_alarms,
            "fpr": _ratio(false_alarms, n_normal),
            "fpr_low": low,
            "fpr_high": high,
        }
    return pd.DataFrame.from_dict(rows, orient="index")


def scope_table(  ## Uma linha por previsor e recorte (tudo, só MQTT, só não MQTT): MCC, recall, FP e FPR.
    y: pd.Series, is_mqtt: pd.Series, predictions: dict[str, np.ndarray]
) -> pd.DataFrame:
    is_dos = (y == POSITIVE_CLASS).to_numpy()
    mqtt = is_mqtt.to_numpy()
    scopes = {"tudo": np.ones(len(y), dtype=bool), "só MQTT": mqtt, "só não MQTT": ~mqtt}
    rows = {}
    for name, predicted in predictions.items():
        flagged = np.asarray(predicted) == POSITIVE_CLASS
        for scope, here in scopes.items():
            n_dos, n_normal = int((here & is_dos).sum()), int((here & ~is_dos).sum())
            false_alarms = int((here & ~is_dos & flagged).sum())
            rows[(name, scope)] = {
                "n": int(here.sum()),
                "mcc": matthews_corrcoef(is_dos[here], flagged[here]),
                "recall_dos": _ratio(int((here & is_dos & flagged).sum()), n_dos),
                "fp": false_alarms,
                "fpr": _ratio(false_alarms, n_normal),
            }
    return pd.DataFrame.from_dict(rows, orient="index")


def foreign_dos_frames(  ## Os quadros DoS em que o atacante não é nenhuma das pontas: possível ruído de rótulo.
    raw: pd.DataFrame, attacker: str
) -> pd.Series:
    involves_attacker = (raw["ip.src"] == attacker) | (raw["ip.dst"] == attacker)
    return (raw[TARGET_COLUMN] == POSITIVE_CLASS) & ~involves_attacker


def cluster_rate_interval(  ## IC 95% da fração de `flagged`, sorteando os grupos inteiros em vez das linhas.
    flagged: np.ndarray, groups: np.ndarray, *, n_boot: int = 2000, seed: int = 42
) -> tuple[float, float]:
    codes = pd.factorize(groups)[0]
    hits = np.bincount(codes, weights=np.asarray(flagged, dtype=float))
    sizes = np.bincount(codes)
    drawn = np.random.default_rng(seed).integers(len(sizes), size=(n_boot, len(sizes)))
    rates = hits[drawn].sum(axis=1) / sizes[drawn].sum(axis=1)
    low, high = np.percentile(rates, [2.5, 97.5])
    return float(low), float(high)
