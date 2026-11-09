## A escolha pré-registrada do seletor e do modelo, usando só a validação.

from dataclasses import replace
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import matthews_corrcoef

from mqtt_dos.compare import MAX_P_WORSE, ROPE, holm, mcnemar_exact, paired_bootstrap
from mqtt_dos.config import RunConfig
from mqtt_dos.pipeline import fit_on_tune
from mqtt_dos.registry import model_registry
from mqtt_dos.selection import select_features
from mqtt_dos.split import split_three_way

SEEDS = (42, 43, 44, 45, 46)
CRITERIA = (
    ("não usa o rótulo", "uses_label"),
    ("menos features distintas", "n_features"),
    ("menos features com dissector ou estado", "n_demanding"),
    ("maior estabilidade", "instability"),
)


def _against_best(  ## Cada linha do grupo contra a de maior MCC: ΔMCC, P(pior por mais da ROPE) e P(ROPE).
    group: pd.DataFrame,
    y_val: np.ndarray,
    predictions_val: dict,
    groups_val: np.ndarray,
    *,
    rope: float,
    max_p_worse: float,
    n_boot: int,
    seed: int,
) -> pd.DataFrame:
    best = group["mcc"].idxmax()
    best_key = (group.loc[best, "selector"], group.loc[best, "model"])
    rows = {}
    for index, row in group.iterrows():
        result = paired_bootstrap(
            y_val,
            predictions_val[(row["selector"], row["model"])],
            predictions_val[best_key],
            groups=groups_val,
            rope=rope,
            n_boot=n_boot,
            seed=seed,
        )
        rows[index] = {
            "delta_vs_best": result.delta,
            "p_worse": result.p_worse,
            "p_rope": result.p_rope,
            "equivalent": result.p_worse <= max_p_worse,
        }
    return pd.DataFrame.from_dict(rows, orient="index")


def _apply_criteria(  ## Os critérios em ordem, cada um só entre os que sobraram; devolve o escolhido e os motivos.
    alive: pd.DataFrame,
) -> tuple[int, dict[int, str], str]:
    reasons, decider = {}, "única equivalente ao melhor"
    for name, column in CRITERIA:
        if len(alive) == 1:
            break
        best_value = alive[column].min()
        for index in alive.index[alive[column] > best_value]:
            reasons[index] = f"perde em: {name}"
        if (alive[column] > best_value).any():
            decider = name
        alive = alive[alive[column] == best_value]
    chosen = alive["mcc"].idxmax()
    for index in alive.index.drop(chosen):
        reasons[index] = "perde em: desempate pelo MCC"
        decider = "desempate pelo MCC"
    return chosen, reasons, decider


def choose_selector(  ## Por família de modelo, o seletor que a regra lexicográfica escolhe entre os equivalentes ao melhor.
    results_val: pd.DataFrame,
    y_val: np.ndarray,
    predictions_val: dict,
    groups_val: np.ndarray,
    costs: pd.DataFrame,
    *,
    rope: float = ROPE,
    max_p_worse: float = MAX_P_WORSE,
    n_boot: int = 2000,
    seed: int = 42,
) -> pd.DataFrame:
    table = results_val[
        [(s, m) in predictions_val for s, m in zip(results_val["selector"], results_val["model"])]
    ][["selector", "model", "mcc"]].reset_index(drop=True)
    missing = sorted(set(table["selector"]) - set(costs.index))
    if missing:
        raise ValueError(f"faltam custos para os seletores: {missing}")
    table = table.join(costs, on="selector")
    table["n_demanding"] = table["n_mqtt_dissector"] + table["n_stateful"]
    table["instability"] = -table["nogueira"]
    kwargs = {"rope": rope, "max_p_worse": max_p_worse, "n_boot": n_boot, "seed": seed}
    verdicts = [
        _against_best(group, y_val, predictions_val, groups_val, **kwargs)
        for _, group in table.groupby("model", sort=False)
    ]
    table = table.join(pd.concat(verdicts))
    table["reason"], table["chosen"] = "", False
    for _, group in table.groupby("model", sort=False):
        table.loc[group.index[~group["equivalent"]], "reason"] = "fora da equivalência"
        chosen, reasons, decider = _apply_criteria(group[group["equivalent"]])
        for index, reason in reasons.items():
            table.loc[index, "reason"] = reason
        table.loc[chosen, ["chosen", "reason"]] = [True, decider]
    return table.drop(columns=["n_demanding", "instability"])


def choose_models(  ## Marca as famílias equivalentes à de maior MCC, cada uma com o seletor que a regra escolheu.
    y_val: np.ndarray,
    predictions_val: dict,
    groups_val: np.ndarray,
    selector_choice: pd.DataFrame,
    *,
    rope: float = ROPE,
    max_p_worse: float = MAX_P_WORSE,
    n_boot: int = 2000,
    seed: int = 42,
) -> pd.DataFrame:
    families = selector_choice[selector_choice["chosen"]][["model", "selector", "mcc"]]
    families = families.reset_index(drop=True)
    verdict = _against_best(
        families,
        y_val,
        predictions_val,
        groups_val,
        rope=rope,
        max_p_worse=max_p_worse,
        n_boot=n_boot,
        seed=seed,
    )
    return families.join(verdict).sort_values("mcc", ascending=False, ignore_index=True)


def choice_sensitivity(  ## Repete split → seletor → ajuste → validação em outras seeds e diz qual família vence cada uma.
    X: pd.DataFrame,
    y: pd.Series,
    groups: pd.Series,
    is_mqtt: pd.Series,
    finalists: dict[str, tuple[str, dict]],
    config: RunConfig,
    *,
    seeds: tuple[int, ...] = SEEDS,
) -> pd.DataFrame:
    selectors = tuple({selector for selector, _ in finalists.values()})
    rows = []
    for seed in seeds:
        seeded = replace(config, random_state=seed, selectors=selectors)
        split = split_three_way(
            y,
            groups,
            is_mqtt,
            validation_size=config.validation_size,
            test_size=config.test_size,
            seed=seed,
        )
        selection = select_features(X, y, split, seeded)
        registry = model_registry(seeded)
        scores = {}
        for model, (selector, params) in finalists.items():
            fields = selection.features[selector]
            fitted = fit_on_tune(
                registry[model].pipeline(seed, params=params), X[fields], y, split
            )
            predicted = fitted.predict(X[fields].iloc[split.validation])
            scores[model] = matthews_corrcoef(y.iloc[split.validation], predicted)
        best = max(scores, key=scores.get)
        rows += [
            {
                "seed": seed,
                "model": model,
                "selector": finalists[model][0],
                "mcc": mcc,
                "wins": model == best,
            }
            for model, mcc in scores.items()
        ]
    return pd.DataFrame(rows)


def confirm_on_test(  ## Cada candidata contra a escolhida no teste: ΔMCC por fluxo, McNemar exato e Holm.
    y_test: np.ndarray,
    predictions_test: dict,
    groups_test: np.ndarray,
    chosen: tuple[str, str],
    validation_equivalent: dict,
    *,
    rope: float = ROPE,
    max_p_worse: float = MAX_P_WORSE,
    n_boot: int = 2000,
    seed: int = 42,
) -> pd.DataFrame:
    rows = {}
    for key, predicted in predictions_test.items():
        if key == chosen:
            continue
        boot = paired_bootstrap(
            y_test,
            predicted,
            predictions_test[chosen],
            groups=groups_test,
            rope=rope,
            n_boot=n_boot,
            seed=seed,
        )
        rows[key] = {
            "delta": boot.delta,
            "low": boot.low,
            "high": boot.high,
            "p_worse": boot.p_worse,
            "p_rope": boot.p_rope,
            "mcnemar_p": mcnemar_exact(y_test, predicted, predictions_test[chosen]),
            "test_equivalent": boot.p_worse <= max_p_worse,
            "validation_equivalent": validation_equivalent[key],
        }
    table = pd.DataFrame.from_dict(rows, orient="index")
    table.index = pd.MultiIndex.from_tuples(table.index, names=["selector", "model"])
    table["holm_p"], table["holm_rejects"] = holm(table["mcnemar_p"])
    table["diverges"] = table["test_equivalent"] != table["validation_equivalent"]
    return table.reset_index()


def write_choice(  ## Grava as tabelas e a decomposição da variância em `choice/`, dentro da pasta do run.
    directory: Path,
    tables: dict[str, pd.DataFrame],
    decomposition: dict[str, float] | None = None,
) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    for name, table in tables.items():
        table.to_csv(directory / f"{name}.csv", index=False)
    if decomposition is not None:
        (directory / "variance_decomposition.json").write_text(json.dumps(decomposition, indent=2))
