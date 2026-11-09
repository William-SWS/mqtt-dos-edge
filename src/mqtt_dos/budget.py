## O experimento de orçamento: quantas features bastam para a família finalista.

from joblib import Parallel, delayed
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.metrics import matthews_corrcoef
from sklearn.pipeline import Pipeline

from mqtt_dos.compare import MAX_P_WORSE, ROPE, paired_bootstrap
from mqtt_dos.config import RunConfig
from mqtt_dos.data import POSITIVE_CLASS
from mqtt_dos.registry import ModelSpec
from mqtt_dos.selection import SCORERS, imputed_copy, top_k_fields
from mqtt_dos.tuning import Folds, cv_scores, make_folds

SUPERVISED_SELECTORS = ("ANOVA", "MutualInformation", "Lasso", "LinearSVC", "ExtraTrees")
BUDGETS = (3, 5, 8)


def _cv_mcc(  ## O MCC médio da CV da parte de ajuste com os campos dados.
    pipeline: Pipeline, X: pd.DataFrame, y: pd.Series, folds: Folds, fields: list[str]
) -> float:
    return float(np.mean(cv_scores(pipeline, X[fields], y, folds)["mcc"]))


def budget_experiment(  ## Para cada k, o melhor seletor supervisionado na CV do ajuste, medido na validação.
    family: ModelSpec,
    params: dict,
    X_tune: pd.DataFrame,
    y_tune: pd.Series,
    groups_tune: pd.Series,
    is_mqtt_tune: pd.Series,
    X_val: pd.DataFrame,
    y_val: pd.Series,
    groups_val: pd.Series,
    finalist_pred: np.ndarray,
    config: RunConfig,
    *,
    ks: tuple[int, ...] = BUDGETS,
    selectors: tuple[str, ...] = SUPERVISED_SELECTORS,
    rope: float = ROPE,
    max_p_worse: float = MAX_P_WORSE,
    n_boot: int = 2000,
    n_jobs: int = 1,
) -> pd.DataFrame:
    folds = make_folds(y_tune, groups_tune, is_mqtt_tune, config)
    imputed = imputed_copy(X_tune)
    is_dos = (y_tune == POSITIVE_CLASS).astype(int).to_numpy()
    pipeline = family.pipeline(config.random_state, params=params)
    scores = {name: SCORERS[name](imputed, is_dos, config.random_state) for name in selectors}
    pairs = [(k, selector) for k in ks for selector in selectors]
    fields_of = {
        (k, selector): top_k_fields(scores[selector], imputed.columns, k) for k, selector in pairs
    }
    cv_values = Parallel(n_jobs=n_jobs)(
        delayed(_cv_mcc)(pipeline, X_tune, y_tune, folds, fields_of[pair]) for pair in pairs
    )
    cv_of = dict(zip(pairs, cv_values, strict=True))
    rows = []
    for k in ks:
        scored = {
            selector: (fields_of[(k, selector)], cv_of[(k, selector)]) for selector in selectors
        }
        best = max(scored, key=lambda name: scored[name][1])
        fields, _ = scored[best]
        fitted = clone(pipeline).fit(X_tune[fields], y_tune)
        predicted = fitted.predict(X_val[fields])
        verdict = paired_bootstrap(
            y_val.to_numpy(),
            predicted,
            finalist_pred,
            groups=groups_val.to_numpy(),
            rope=rope,
            n_boot=n_boot,
        )
        for selector, (_, cv_mcc) in scored.items():
            picked = selector == best
            rows.append(
                {
                    "config": f"{selector}-k{k}",
                    "k": k,
                    "selector": selector,
                    "cv_mcc": cv_mcc,
                    "picked": picked,
                    "mcc_validation": matthews_corrcoef(y_val, predicted) if picked else np.nan,
                    "delta_vs_finalist": verdict.delta if picked else np.nan,
                    "p_worse": verdict.p_worse if picked else np.nan,
                    "p_rope": verdict.p_rope if picked else np.nan,
                    "candidate_for_device": picked and verdict.p_worse <= max_p_worse,
                }
            )
    return pd.DataFrame(rows)
