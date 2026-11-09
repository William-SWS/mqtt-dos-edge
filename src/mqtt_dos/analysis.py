## Avaliação das configurações do grid onde a validação decide e o teste reporta

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.metrics import matthews_corrcoef

from mqtt_dos.config import RunConfig
from mqtt_dos.data import NEGATIVE_CLASS, POSITIVE_CLASS
from mqtt_dos.evaluation import bayes_ceiling, evaluate, seen_mask, wilson_interval
from mqtt_dos.selection import FeatureSelection
from mqtt_dos.split import SplitIndices, kish_neff
from mqtt_dos.tuning import GridResult

PARTS = ("validation", "test")  # ajuste fica de fora
KEY_COLUMNS = ["selector", "model"]
SCORE_COLUMNS = (
    "accuracy",
    "precision_weighted",
    "f1_weighted",
    "log_loss",
    "recall_dos",
    "fpr_normal",
    "fp",
    "fn",
)


def flow_confusion_counts(  ## As contagens [tn, fp, fn, tp] de cada fluxo, uma linha por fluxo.
    is_dos: np.ndarray, predicted_dos: np.ndarray, groups: np.ndarray
) -> np.ndarray:
    _, flow = np.unique(groups, return_inverse=True)
    cell = 2 * is_dos.astype(int) + predicted_dos.astype(int)
    return np.bincount(flow * 4 + cell, minlength=4 * (flow.max() + 1)).reshape(-1, 4)


def _ratio(numerator: np.ndarray, denominator: np.ndarray) -> np.ndarray:
    return np.divide(
        numerator, denominator, out=np.zeros_like(numerator), where=denominator > 0
    )  ## Caso não venha nenhum DoS, o denominador do MCC é zero, fazendo o NumPy devolver nan


def mcc_and_f1_macro(
    totals: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:  ## MCC e F1 macro de cada linha de contagens [tn, fp, fn, tp]
    tn, fp, fn, tp = totals.T.astype(
        float
    )  ## O método totals.T transforma as 4 colunas em 4 vetores para evitar estouro de produto de quatro termos
    mcc = _ratio(tp * tn - fp * fn, np.sqrt((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn)))
    f1_dos = _ratio(2 * tp, 2 * tp + fp + fn)
    f1_normal = _ratio(2 * tn, 2 * tn + fn + fp)
    return mcc, (f1_dos + f1_normal) / 2


def flow_bootstrap(
    is_dos: np.ndarray,
    predicted_dos: np.ndarray,
    groups: np.ndarray,
    *,
    n_boot: int = 2000,
    seed: int = 42,
) -> dict[
    str, tuple[float, float]
]:  ## IC 95% do MCC e do F1 macro, sorteando fluxos inteiros a partir das contagens por fluxo.
    counts = flow_confusion_counts(is_dos, predicted_dos, groups)
    drawn = np.random.default_rng(seed).integers(len(counts), size=(n_boot, len(counts)))
    mcc, f1_macro = mcc_and_f1_macro(counts[drawn].sum(axis=1))
    return {
        name: tuple(float(bound) for bound in np.percentile(values, [2.5, 97.5]))
        for name, values in {"mcc": mcc, "f1_macro": f1_macro}.items()
    }


def interval_columns(  ## Os quatro limites dos IC por fluxo
    y_part: pd.Series, y_pred: np.ndarray, groups_part: pd.Series, *, n_boot: int, seed: int
) -> dict[str, float]:
    interval = flow_bootstrap(
        (y_part == POSITIVE_CLASS).to_numpy(),
        y_pred == POSITIVE_CLASS,
        groups_part.to_numpy(),
        n_boot=n_boot,
        seed=seed,
    )
    return {
        f"{metric}_{side}": bound
        for metric, bounds in interval.items()
        for side, bound in zip(("low", "high"), bounds, strict=True)
    }


def mqtt_normal_columns(  ## Falsos positivos entre os pacotes MQTT normais, com o limite superior de Wilson.
    y_part: pd.Series, y_pred: np.ndarray, is_mqtt_part: pd.Series
) -> dict[str, float]:
    mqtt_normal = (is_mqtt_part & (y_part == NEGATIVE_CLASS)).to_numpy()
    n_mqtt_normal = int(mqtt_normal.sum())
    false_alarms = int((y_pred[mqtt_normal] == POSITIVE_CLASS).sum())
    upper = wilson_interval(false_alarms, n_mqtt_normal)[1] if n_mqtt_normal else float("nan")
    return {
        "n_mqtt_normal": n_mqtt_normal,
        "fp_mqtt_normal": false_alarms,
        "fpr_mqtt_normal_high": upper,
    }


def heldout_row(
    pipeline,
    X_part: pd.DataFrame,
    y_part: pd.Series,
    groups_part: pd.Series,
    is_mqtt_part: pd.Series,
    *,
    seen: np.ndarray,
    ceiling: float,
    rule_mcc: float,
    n_boot: int,
    seed: int,
) -> tuple[
    dict, np.ndarray
]:  ## A linha de uma configuração numa parte, e as predições que a geraram.
    result = evaluate(pipeline, X_part, y_part, is_mqtt=is_mqtt_part, seen_mask=seen)
    metrics = result.metrics
    row = {
        "n": metrics["n"],
        "n_eff": kish_neff(groups_part),
        "mcc": metrics["mcc"],
        "f1_macro": metrics["f1_macro"],
        **interval_columns(y_part, result.y_pred, groups_part, n_boot=n_boot, seed=seed),
        "delta_mcc_vs_rule": metrics["mcc"] - rule_mcc,
        **{name: metrics[name] for name in SCORE_COLUMNS},
        **mqtt_normal_columns(y_part, result.y_pred, is_mqtt_part),
        "bayes_ceiling": ceiling,
        "mcc_seen": result.subsets["seen"]["mcc"],
        "mcc_unseen": result.subsets["unseen"]["mcc"],
        "share_seen": float(seen.mean()),
        "predict_seconds": result.predict_seconds,
    }
    return row, result.y_pred


@dataclass(frozen=True)
class HeldoutResult:  ## A tabela de uma parte, com uma linha por configuração, e as predições de cada uma.
    table: pd.DataFrame
    y_pred: dict[tuple[str, str], np.ndarray]


def evaluate_grid(
    grid: GridResult,
    X: pd.DataFrame,
    y: pd.Series,
    split: SplitIndices,
    groups: pd.Series,
    is_mqtt: pd.Series,
    selection: FeatureSelection,
    config: RunConfig,
    *,
    part: str,
    n_boot: int = 2000,
) -> (
    HeldoutResult
):  ## Avalia cada Pipeline do grid numa parte, validação ou teste: uma linha por configuração.
    if part not in PARTS:
        raise ValueError(f"part deve ser 'validation' ou 'test', recebido {part!r}")
    rows = getattr(split, part)
    y_part, groups_part, is_mqtt_part = y.iloc[rows], groups.iloc[rows], is_mqtt.iloc[rows]
    rule_pred = np.where(is_mqtt_part, POSITIVE_CLASS, NEGATIVE_CLASS)
    rule_mcc = matthews_corrcoef(y_part, rule_pred)
    by_selector = {
        name: (seen_mask(X[fields], split.tune, rows), bayes_ceiling(X[fields], y, rows))
        for name, fields in selection.features.items()
    }
    table, predictions = [], {}
    for entry in grid.table.itertuples():
        key = (entry.selector, entry.model)
        row = {"selector": entry.selector, "model": entry.model, "status": entry.status}
        if key in grid.pipelines:
            seen, ceiling = by_selector[entry.selector]
            metrics, predictions[key] = heldout_row(
                grid.pipelines[key],
                X[selection.features[entry.selector]].iloc[rows],
                y_part,
                groups_part,
                is_mqtt_part,
                seen=seen,
                ceiling=ceiling,
                rule_mcc=rule_mcc,
                n_boot=n_boot,
                seed=config.random_state,
            )
            row |= metrics
        table.append(row)
    return HeldoutResult(pd.DataFrame(table), predictions)


def rank_by_validation(validation: pd.DataFrame) -> pd.DataFrame:  ## Ordena pelo MCC na validação
    ranked = validation.sort_values(
        ["mcc", *KEY_COLUMNS],
        ascending=[False, True, True],
        na_position="last",
        ignore_index=True,
    )
    ranked.insert(0, "rank", ranked.index + 1)
    return ranked


def rank_agreement(
    validation: pd.DataFrame, test: pd.DataFrame, column: str = "mcc"
) -> (
    float
):  ## Correlação de postos de Spearman entre as duas tabelas, configuração a configuração.
    both = validation.merge(test, on=KEY_COLUMNS, suffixes=("_validation", "_test"))
    return both[f"{column}_validation"].corr(both[f"{column}_test"], method="spearman")
