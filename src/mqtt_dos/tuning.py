from dataclasses import dataclass
import json
import time

from joblib import Parallel, delayed
import numpy as np
import optuna
import pandas as pd
from sklearn.base import clone
from sklearn.metrics import f1_score, matthews_corrcoef
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import Pipeline

from mqtt_dos.config import RunConfig
from mqtt_dos.registry import ModelSpec, model_registry
from mqtt_dos.selection import FeatureSelection
from mqtt_dos.split import SplitIndices, combined_strata

optuna.logging.set_verbosity(optuna.logging.WARNING)

TRIAL_ERRORS = (ValueError, np.linalg.LinAlgError)
Folds = list[tuple[np.ndarray, np.ndarray]]


def suggest_params(  ## Traduz as tuplas do registro em chamadas `suggest_*`, respeitando as condições.
    trial: optuna.Trial, space: dict[str, tuple]
) -> dict:
    params = {}
    for name, (kind, *args) in space.items():
        if isinstance(args[-1], dict):
            *args, condition = args
            if any(params.get(key) != value for key, value in condition.items()):
                continue
        if kind == "int":
            params[name] = trial.suggest_int(name, *args)
        elif kind == "float":
            params[name] = trial.suggest_float(name, *args)
        elif kind == "log_float":
            params[name] = trial.suggest_float(name, *args, log=True)
        elif kind == "categorical":
            params[name] = trial.suggest_categorical(name, *args)
        else:
            raise ValueError(f"tipo de hiperparâmetro desconhecido: {kind}")
    return params


def make_folds(  ## As dobras do tuning: sem partir fluxos e estratificadas pelo rótulo combinado.
    y: pd.Series, groups: pd.Series, is_mqtt: pd.Series, config: RunConfig
) -> Folds:
    splitter = StratifiedGroupKFold(
        n_splits=config.cv_folds, shuffle=True, random_state=config.random_state
    )
    strata = combined_strata(y, is_mqtt)
    return list(splitter.split(np.zeros(len(y)), strata, groups))


def cv_scores(  ## MCC e F1 macro de cada dobra, com uma cópia nova do Pipeline em cada uma.
    pipeline: Pipeline, X: pd.DataFrame, y: pd.Series, folds: Folds
) -> dict[str, list]:
    mcc, f1_macro = [], []
    for fit_rows, check_rows in folds:
        fitted = clone(pipeline).fit(X.iloc[fit_rows], y.iloc[fit_rows])
        predicted = fitted.predict(X.iloc[check_rows])
        mcc.append(matthews_corrcoef(y.iloc[check_rows], predicted))
        f1_macro.append(f1_score(y.iloc[check_rows], predicted, average="macro"))
    return {"mcc": mcc, "f1_macro": f1_macro}


def make_objective(  ## O objetivo do estudo: a média do MCC nas dobras; um erro de ajuste poda o trial.
    spec: ModelSpec, X: pd.DataFrame, y: pd.Series, folds: Folds, seed: int
):
    def objective(trial: optuna.Trial) -> float:
        params = suggest_params(trial, spec.search_space)
        try:
            scores = cv_scores(spec.pipeline(seed, params=params), X, y, folds)
        except TRIAL_ERRORS as error:
            trial.set_user_attr("error", repr(error))
            raise optuna.TrialPruned(repr(error)) from error
        trial.set_user_attr("f1_macro", float(np.mean(scores["f1_macro"])))
        trial.set_user_attr("mcc_folds", [float(value) for value in scores["mcc"]])
        return float(np.mean(scores["mcc"]))

    return objective


@dataclass(frozen=True)
class TuningResult:  ## O que sobra de um estudo: a linha da tabela, os trials e o Pipeline final (ou nada).
    row: dict
    trials: pd.DataFrame
    pipeline: Pipeline | None


def tune_config(  ## Um estudo com TPE e seed; depois, o ajuste final com os melhores hiperparâmetros.
    selector: str,
    spec: ModelSpec,
    X_tune: pd.DataFrame,
    y_tune: pd.Series,
    folds: Folds,
    config: RunConfig,
) -> TuningResult:
    start = time.perf_counter()
    sampler = optuna.samplers.TPESampler(seed=config.random_state)
    study = optuna.create_study(direction="maximize", sampler=sampler)
    objective = make_objective(spec, X_tune, y_tune, folds, config.random_state)
    study.optimize(objective, n_trials=config.n_trials, n_jobs=1)
    tune_seconds = time.perf_counter() - start

    trials = study.trials_dataframe(attrs=("number", "value", "params", "user_attrs", "state"))
    completed = study.get_trials(states=[optuna.trial.TrialState.COMPLETE])
    row = {
        "selector": selector,
        "model": spec.name,
        "status": "ok" if completed else "failed",
        "cv_mcc": float("nan"),
        "cv_mcc_std": float("nan"),
        "cv_f1_macro": float("nan"),
        "n_complete": len(completed),
        "n_pruned": len(study.trials) - len(completed),
        "best_params": "{}",
        "tune_seconds": tune_seconds,
        "fit_seconds": float("nan"),
    }
    if not completed:
        return TuningResult(row, trials, None)

    best = study.best_trial
    start = time.perf_counter()
    pipeline = spec.pipeline(config.random_state, params=best.params).fit(X_tune, y_tune)
    row |= {
        "cv_mcc": best.value,
        "cv_mcc_std": float(np.std(best.user_attrs["mcc_folds"], ddof=1)),
        "cv_f1_macro": best.user_attrs["f1_macro"],
        "best_params": json.dumps(best.params),
        "fit_seconds": time.perf_counter() - start,
    }
    return TuningResult(row, trials, pipeline)


@dataclass(frozen=True)
class GridResult:  ## A tabela do grid, uma linha por configuração, e os Pipelines e trials de cada uma.
    table: pd.DataFrame
    pipelines: dict[tuple[str, str], Pipeline]
    trials: dict[tuple[str, str], pd.DataFrame]


def run_grid(  ## Seletores × modelos, só com as linhas de ajuste; o paralelismo é entre estudos.
    X: pd.DataFrame,
    y: pd.Series,
    split: SplitIndices,
    groups: pd.Series,
    is_mqtt: pd.Series,
    selection: FeatureSelection,
    config: RunConfig,
    *,
    n_jobs: int = 1,
) -> GridResult:
    X_tune, y_tune = X.iloc[split.tune], y.iloc[split.tune]
    folds = make_folds(y_tune, groups.iloc[split.tune], is_mqtt.iloc[split.tune], config)
    registry = model_registry(config)
    configs = [(name, spec) for name in selection.features for spec in registry.values()]
    results = Parallel(n_jobs=n_jobs)(
        delayed(tune_config)(name, spec, X_tune[selection.features[name]], y_tune, folds, config)
        for name, spec in configs
    )
    keys = [(name, spec.name) for name, spec in configs]
    return GridResult(
        table=pd.DataFrame([result.row for result in results]),
        pipelines={
            key: result.pipeline
            for key, result in zip(keys, results, strict=True)
            if result.pipeline is not None
        },
        trials={key: result.trials for key, result in zip(keys, results, strict=True)},
    )
