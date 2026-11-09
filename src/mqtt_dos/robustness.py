## Ablações do protocolo: o que muda quando a unidade do split ou as features mudam.

from collections.abc import Iterable
from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.metrics import matthews_corrcoef
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline

from mqtt_dos.analysis import flow_confusion_counts, mcc_and_f1_macro
from mqtt_dos.data import NEGATIVE_CLASS, POSITIVE_CLASS
from mqtt_dos.evaluation import seen_mask
from mqtt_dos.pipeline import fit_on_tune
from mqtt_dos.split import combined_strata, kish_neff, split_three_way

TEST_SIZE = 0.2  # a mesma fração de teste do protocolo
COEXISTENCE_WINDOW = (225.6, 789.5)  # janela do ataque, em segundos desde o primeiro pacote
ALT_STRATEGIES = ("random_packet", "temporal_per_class", "temporal_coexistence")
VARIANTS = ("flow_group", *ALT_STRATEGIES)  # o protocolo primeiro, e as três ablações
SEEDED_VARIANTS = ("flow_group", "random_packet")  # as únicas que sorteiam alguma coisa
SEEDS = (42, 43, 44, 45, 46)  # a seed do protocolo e mais quatro
CV_SEEDS = (0, 1, 2)  # as três sementes da ablação de features


@dataclass(frozen=True)
class RobustSplit:  ## Duas partes: onde o modelo treina e onde ele é medido.
    tune: np.ndarray
    test: np.ndarray


def _cut(  ## As primeiras (1 − test_size) linhas em ordem de tempo ficam para o ajuste.
    rows: np.ndarray, times: np.ndarray, test_size: float
) -> tuple[np.ndarray, np.ndarray]:
    order = rows[np.argsort(times[rows], kind="stable")]
    cut = round((1 - test_size) * len(order))
    return np.sort(order[:cut]), np.sort(order[cut:])


def alt_split(  ## Um split alternativo à unidade do protocolo, com a mesma fração de teste.
    y: pd.Series,
    t: pd.Series,
    *,
    strategy: str,
    seed: int = 42,
) -> RobustSplit:
    if strategy not in ALT_STRATEGIES:
        raise ValueError(f"estratégia desconhecida: {strategy!r}; use {ALT_STRATEGIES}")
    labels = np.asarray(y)
    times = np.asarray(t, dtype="float64")
    everything = np.arange(len(times))
    if strategy == "random_packet":
        tune, test = train_test_split(
            everything, test_size=TEST_SIZE, stratify=labels, random_state=seed
        )
        return RobustSplit(np.sort(tune), np.sort(test))
    if strategy == "temporal_per_class":
        parts = [
            _cut(everything[labels == label], times, TEST_SIZE) for label in np.unique(labels)
        ]
        return RobustSplit(
            np.sort(np.concatenate([tune for tune, _ in parts])),
            np.sort(np.concatenate([test for _, test in parts])),
        )
    low, high = COEXISTENCE_WINDOW
    in_window = everything[(times >= low) & (times <= high)]
    tune, test = _cut(in_window, times, TEST_SIZE)
    return RobustSplit(tune, test)


def _variant_split(  ## A partição de uma variante; no protocolo, a validação entra no ajuste.
    y: pd.Series,
    t: pd.Series,
    groups: pd.Series,
    is_mqtt: pd.Series,
    *,
    variant: str,
    seed: int,
) -> RobustSplit:
    if variant != "flow_group":
        return alt_split(y, t, strategy=variant, seed=seed)
    three = split_three_way(y, groups, is_mqtt, seed=seed)
    return RobustSplit(np.sort(np.concatenate([three.tune, three.validation])), three.test)


def _row(  ## As medidas de uma variante: tamanho, composição, métrica e os dois diagnósticos.
    pipeline: Pipeline,
    X: pd.DataFrame,
    y: pd.Series,
    groups: pd.Series,
    is_mqtt: pd.Series,
    split: RobustSplit,
) -> dict[str, float]:
    fitted = fit_on_tune(pipeline, X, y, split)
    y_test = y.iloc[split.test]
    predicted = fitted.predict(X.iloc[split.test])
    test_flows = groups.iloc[split.test]
    mqtt_normal = (is_mqtt.iloc[split.test] & (y_test == NEGATIVE_CLASS)).to_numpy()
    false_alarms = int((predicted[mqtt_normal] == POSITIVE_CLASS).sum())
    return {
        "n_tune": len(split.tune),
        "n_test": len(split.test),
        "n_test_flows": int(test_flows.nunique()),
        "test_neff": float(kish_neff(test_flows)),
        "largest_flow_share": float(test_flows.value_counts(normalize=True).iloc[0]),
        "dos_share_tune": float((y.iloc[split.tune] == POSITIVE_CLASS).mean()),
        "dos_share_test": float((y_test == POSITIVE_CLASS).mean()),
        "mcc": float(matthews_corrcoef(y_test, predicted)),
        "n_mqtt_normal": int(mqtt_normal.sum()),
        "fp_mqtt_normal": false_alarms,
        "fpr_mqtt_normal": false_alarms / mqtt_normal.sum() if mqtt_normal.any() else np.nan,
        "seen_flow_share": float(test_flows.isin(groups.iloc[split.tune]).mean()),
        "dup_vector_share": float(seen_mask(X, split.tune, split.test).mean()),
    }


def robustness_table(  ## Uma linha por família × variante × semente; quem não sorteia roda uma vez.
    X: pd.DataFrame,
    y: pd.Series,
    t: pd.Series,
    groups: pd.Series,
    is_mqtt: pd.Series,
    *,
    pipelines: dict[str, Pipeline],
    variants: tuple[str, ...] = VARIANTS,
    seeds: tuple[int, ...] = SEEDS,
) -> pd.DataFrame:
    rows = {}
    for model, pipeline in pipelines.items():
        for variant in variants:
            for seed in seeds if variant in SEEDED_VARIANTS else seeds[:1]:
                split = _variant_split(y, t, groups, is_mqtt, variant=variant, seed=seed)
                rows[(model, variant, seed)] = _row(pipeline, X, y, groups, is_mqtt, split)
    index = pd.MultiIndex.from_tuples(rows, names=["model", "variant", "seed"])
    return pd.DataFrame(list(rows.values()), index=index).reset_index()


def _out_of_fold(  ## A predição de cada linha pelo modelo que não a viu, e o MCC de cada dobra.
    pipeline: Pipeline,
    X: pd.DataFrame,
    y: pd.Series,
    folds: Iterable[tuple[np.ndarray, np.ndarray]],
) -> tuple[np.ndarray, list[float]]:
    predicted_dos = np.zeros(len(y), dtype=bool)
    fold_mcc = []
    for tune, test in folds:
        predicted = clone(pipeline).fit(X.iloc[tune], y.iloc[tune]).predict(X.iloc[test])
        predicted_dos[test] = predicted == POSITIVE_CLASS
        fold_mcc.append(float(matthews_corrcoef(y.iloc[test], predicted)))
    return predicted_dos, fold_mcc


def grouped_cv_scores(  ## Uma linha por semente: o MCC médio das dobras e os FP fora da dobra.
    X: pd.DataFrame,
    y: pd.Series,
    is_mqtt: pd.Series,
    groups: pd.Series,
    *,
    pipeline: Pipeline,
    seeds: tuple[int, ...] = CV_SEEDS,
    folds: int = 5,
) -> pd.DataFrame:
    labels, flow_ids = y.to_numpy(), groups.to_numpy()
    mqtt_normal = (is_mqtt & (y == NEGATIVE_CLASS)).to_numpy()
    rows = []
    for seed in seeds:
        splitter = StratifiedGroupKFold(folds, shuffle=True, random_state=seed)
        splits = splitter.split(np.zeros(len(labels)), labels, flow_ids)
        predicted_dos, fold_mcc = _out_of_fold(pipeline, X, y, splits)
        false_alarms = int(predicted_dos[mqtt_normal].sum())
        rows.append(
            {
                "seed": seed,
                "mcc": float(np.mean(fold_mcc)),
                "mcc_sd": float(np.std(fold_mcc, ddof=1)),
                "fp_mqtt_normal": false_alarms,
                "n_mqtt_normal": int(mqtt_normal.sum()),
                "fpr_mqtt_normal": false_alarms / mqtt_normal.sum(),
            }
        )
    return pd.DataFrame(rows)


def paired_delta_interval(  ## IC 95% de MCC(a) − MCC(b), sorteando os mesmos fluxos para os dois.
    is_dos: np.ndarray,
    predicted_a: np.ndarray,
    predicted_b: np.ndarray,
    groups: np.ndarray,
    *,
    n_boot: int = 2000,
    seed: int = 42,
) -> tuple[float, float]:
    counts_a = flow_confusion_counts(is_dos, predicted_a, groups)
    counts_b = flow_confusion_counts(is_dos, predicted_b, groups)
    drawn = np.random.default_rng(seed).integers(len(counts_a), size=(n_boot, len(counts_a)))
    mcc_a, _ = mcc_and_f1_macro(counts_a[drawn].sum(axis=1))
    mcc_b, _ = mcc_and_f1_macro(counts_b[drawn].sum(axis=1))
    low, high = np.percentile(mcc_a - mcc_b, [2.5, 97.5])
    return float(low), float(high)


def unit_comparison(  ## Por pacote × por fluxo nas mesmas linhas, uma linha por semente.
    X: pd.DataFrame,
    y: pd.Series,
    is_mqtt: pd.Series,
    groups: pd.Series,
    *,
    pipeline: Pipeline,
    seeds: tuple[int, ...] = SEEDS,
    folds: int = 5,
) -> pd.DataFrame:
    labels, flow_ids = y.to_numpy(), groups.to_numpy()
    is_dos = labels == POSITIVE_CLASS
    strata = combined_strata(y, is_mqtt)
    blank = np.zeros(len(labels))
    rows = []
    for seed in seeds:
        by_flow = StratifiedGroupKFold(folds, shuffle=True, random_state=seed)
        by_packet = StratifiedKFold(folds, shuffle=True, random_state=seed)
        flow_dos, flow_folds = _out_of_fold(pipeline, X, y, by_flow.split(blank, strata, flow_ids))
        packet_dos, packet_folds = _out_of_fold(pipeline, X, y, by_packet.split(blank, labels))
        mcc_flow = float(matthews_corrcoef(is_dos, flow_dos))
        mcc_packet = float(matthews_corrcoef(is_dos, packet_dos))
        low, high = paired_delta_interval(is_dos, packet_dos, flow_dos, flow_ids, seed=seed)
        rows.append(
            {
                "seed": seed,
                "first_fold_flow": flow_folds[0],
                "mcc_flow": mcc_flow,
                "mcc_packet": mcc_packet,
                "delta": mcc_packet - mcc_flow,
                "delta_low": low,
                "delta_high": high,
                "fold_sd_flow": float(np.std(flow_folds, ddof=1)),
                "fold_sd_packet": float(np.std(packet_folds, ddof=1)),
            }
        )
    return pd.DataFrame(rows)
