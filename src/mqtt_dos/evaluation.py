from collections.abc import Callable
from dataclasses import dataclass
import math
from statistics import NormalDist
import time

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    log_loss,
    matthews_corrcoef,
    precision_score,
)
from sklearn.pipeline import Pipeline

from mqtt_dos.data import NEGATIVE_CLASS, POSITIVE_CLASS

LABELS = [NEGATIVE_CLASS, POSITIVE_CLASS]


@dataclass(frozen=True)
class EvaluationResult:
    """Métricas da parte inteira e de cada recorte, as predições e o tempo do `predict`."""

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


def bayes_ceiling(X: pd.DataFrame, y: pd.Series, eval_idx: np.ndarray) -> float:
    """MCC do oráculo que prevê o rótulo majoritário de cada vetor idêntico."""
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


def wilson_interval(k: int, n: int, confidence: float = 0.95) -> tuple[float, float]:
    """Intervalo de Wilson para a proporção k/n."""
    z = NormalDist().inv_cdf((1 + confidence) / 2)
    p = k / n
    center = (p + z**2 / (2 * n)) / (1 + z**2 / n)
    half = z * math.sqrt(p * (1 - p) / n + z**2 / (4 * n**2)) / (1 + z**2 / n)
    return center - half, center + half
