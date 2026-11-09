## Comparação de configurações na validação: bootstrap pareado por fluxo, ROPE e decomposição da variância.

from collections.abc import Sequence
from dataclasses import dataclass
import json
import math

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.metrics import matthews_corrcoef

from mqtt_dos.analysis import KEY_COLUMNS, flow_confusion_counts, mcc_and_f1_macro
from mqtt_dos.config import RunConfig
from mqtt_dos.data import POSITIVE_CLASS
from mqtt_dos.registry import model_registry
from mqtt_dos.selection import FeatureSelection, choose_fields, imputed_copy
from mqtt_dos.split import SplitIndices
from mqtt_dos.tuning import cv_scores, make_folds

ROPE = 0.005
MAX_P_WORSE = 0.05
METRICS = ("mcc", "f1_macro")


@dataclass(frozen=True)
class BootstrapResult:  ## O ΔMCC observado, o IC 95% e as três probabilidades em torno da ROPE.
    delta: float
    low: float
    high: float
    p_worse: float
    p_rope: float
    p_better: float


def _score(  ## A métrica de cada linha de contagens [tn, fp, fn, tp].
    totals: np.ndarray, metric: str
) -> np.ndarray:
    mcc, f1_macro = mcc_and_f1_macro(totals)
    return mcc if metric == "mcc" else f1_macro


def paired_bootstrap(  ## Δ = métrica(a) − métrica(b), sorteando os mesmos fluxos inteiros para os dois lados.
    y: np.ndarray,
    pred_a: np.ndarray,
    pred_b: np.ndarray,
    *,
    groups: np.ndarray,
    metric: str = "mcc",
    n_boot: int = 2000,
    seed: int = 42,
    rope: float = ROPE,
) -> BootstrapResult:
    if metric not in METRICS:
        raise ValueError(f"metric deve ser um de {METRICS}, recebido {metric!r}")
    is_dos, flows = np.asarray(y) == POSITIVE_CLASS, np.asarray(groups)
    counts_a = flow_confusion_counts(is_dos, np.asarray(pred_a) == POSITIVE_CLASS, flows)
    counts_b = flow_confusion_counts(is_dos, np.asarray(pred_b) == POSITIVE_CLASS, flows)
    observed = _score(counts_a.sum(axis=0, keepdims=True), metric) - _score(
        counts_b.sum(axis=0, keepdims=True), metric
    )
    drawn = np.random.default_rng(seed).integers(len(counts_a), size=(n_boot, len(counts_a)))
    deltas = _score(counts_a[drawn].sum(axis=1), metric) - _score(
        counts_b[drawn].sum(axis=1), metric
    )
    deltas = deltas[np.isfinite(deltas)]
    low, high = np.percentile(deltas, [2.5, 97.5])
    return BootstrapResult(
        delta=float(observed[0]),
        low=float(low),
        high=float(high),
        p_worse=float((deltas < -rope).mean()),
        p_rope=float((np.abs(deltas) <= rope).mean()),
        p_better=float((deltas > rope).mean()),
    )


def variance_decomposition(  ## A parte da soma de quadrados do MCC que é do modelo, do seletor e da interação.
    results: pd.DataFrame, column: str = "mcc"
) -> dict[str, float]:
    grid = results.pivot(index="selector", columns="model", values=column)
    values = grid.dropna(axis=1, how="all").dropna(axis=0).to_numpy()
    n_selectors, n_models = values.shape
    grand_mean = values.mean()
    total = ((values - grand_mean) ** 2).sum()
    if total == 0:
        raise ValueError("todas as configurações têm o mesmo valor: não há variância a repartir")
    by_model = n_selectors * ((values.mean(axis=0) - grand_mean) ** 2).sum()
    by_selector = n_models * ((values.mean(axis=1) - grand_mean) ** 2).sum()
    shares = {"model": by_model / total, "selector": by_selector / total}
    shares["interaction"] = 1 - sum(shares.values())
    return {name: float(share) for name, share in shares.items()}


def refit_inside_cv(  ## O MCC da CV da parte de ajuste com os campos fixos e com o seletor refeito em cada dobra.
    selector: str,
    model: str,
    params: dict,
    X: pd.DataFrame,
    y: pd.Series,
    split: SplitIndices,
    groups: pd.Series,
    is_mqtt: pd.Series,
    selection: FeatureSelection,
    config: RunConfig,
) -> dict[str, float]:
    X_tune, y_tune = X.iloc[split.tune], y.iloc[split.tune]
    folds = make_folds(y_tune, groups.iloc[split.tune], is_mqtt.iloc[split.tune], config)
    pipeline = model_registry(config)[model].pipeline(config.random_state, params=params)
    frozen = cv_scores(pipeline, X_tune[selection.features[selector]], y_tune, folds)["mcc"]
    imputed = imputed_copy(X_tune[selection.candidates])
    is_dos = (y_tune == POSITIVE_CLASS).astype(int).to_numpy()
    inside = []
    for fit_rows, check_rows in folds:
        fields = choose_fields(
            selector, imputed.iloc[fit_rows], is_dos[fit_rows], selection.k, config.random_state
        )
        fitted = clone(pipeline).fit(X_tune[fields].iloc[fit_rows], y_tune.iloc[fit_rows])
        predicted = fitted.predict(X_tune[fields].iloc[check_rows])
        inside.append(matthews_corrcoef(y_tune.iloc[check_rows], predicted))
    return {
        "mcc_frozen": float(np.mean(frozen)),
        "mcc_inside_cv": float(np.mean(inside)),
        "delta": float(np.mean(inside) - np.mean(frozen)),
    }


def reevaluate_unstable(  ## A melhor configuração de cada seletor instável, reavaliada com o seletor dentro da CV.
    grid_table: pd.DataFrame,
    validation: pd.DataFrame,
    stability: pd.DataFrame,
    X: pd.DataFrame,
    y: pd.Series,
    split: SplitIndices,
    groups: pd.Series,
    is_mqtt: pd.Series,
    selection: FeatureSelection,
    config: RunConfig,
) -> pd.DataFrame:
    best = (
        validation[validation["status"] == "ok"]
        .sort_values("mcc", ascending=False)
        .drop_duplicates("selector")
        .set_index("selector")
    )
    params = grid_table.set_index(KEY_COLUMNS)["best_params"]
    rows = []
    for selector in stability.index[stability["unstable"]]:
        model = best.loc[selector, "model"]
        row = refit_inside_cv(
            selector,
            model,
            json.loads(params[(selector, model)]),
            X,
            y,
            split,
            groups,
            is_mqtt,
            selection,
            config,
        )
        rows.append({"selector": selector, "model": model, **row})
    return pd.DataFrame(rows)


def mcnemar_exact(  ## O p bilateral do teste exato: dos pares em que só um acerta, quantos são de `a`?
    y: np.ndarray, pred_a: np.ndarray, pred_b: np.ndarray
) -> float:
    right_a = np.asarray(pred_a) == np.asarray(y)
    right_b = np.asarray(pred_b) == np.asarray(y)
    only_a, only_b = int((right_a & ~right_b).sum()), int((~right_a & right_b).sum())
    discordant = only_a + only_b
    if discordant == 0:
        return 1.0
    tail = sum(math.comb(discordant, i) for i in range(min(only_a, only_b) + 1))
    return min(1.0, 2 * tail / 2**discordant)


def holm(  ## O p ajustado de Holm de cada hipótese (na ordem de entrada) e quais ele rejeita.
    p_values: Sequence[float], alpha: float = 0.05
) -> tuple[np.ndarray, np.ndarray]:
    p = np.asarray(p_values, dtype=float)
    order = np.argsort(p, kind="stable")
    steps = (len(p) - np.arange(len(p))) * p[order]
    adjusted = np.empty(len(p))
    adjusted[order] = np.minimum(1.0, np.maximum.accumulate(steps))
    return adjusted, adjusted <= alpha
