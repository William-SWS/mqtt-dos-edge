"""Filtro de duplicatas e seletores de features, ajustados só na parte de ajuste."""

from collections.abc import Iterable, Sequence
from dataclasses import dataclass
import warnings

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.feature_selection import VarianceThreshold, f_classif, mutual_info_classif
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LassoCV
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC

from mqtt_dos.config import RunConfig
from mqtt_dos.data import POSITIVE_CLASS
from mqtt_dos.features import TEMPORAL_COLUMNS
from mqtt_dos.split import SplitIndices, combined_strata

VARIANCE_THRESHOLD = 0.01
DISCRETE_FIELDS = (
    "mqtt.conack.flags.reserved",
    "mqtt.conack.flags.sp",
    "mqtt.conack.val",
    "mqtt.conflag.cleansess",
    "mqtt.conflag.passwd",
    "mqtt.conflag.qos",
    "mqtt.conflag.reserved",
    "mqtt.conflag.retain",
    "mqtt.conflag.uname",
    "mqtt.conflag.willflag",
    "mqtt.msgtype",
    "mqtt.qos",
    "mqtt.retain",
)
UNSTABLE_BELOW = 0.8
UNSUPERVISED_SELECTORS = ("LowVariance",)
SAME_FIELD = {"frame.cap_len": "frame.len"}
MQTT_DISSECTOR_PREFIX = "mqtt."
NEEDS_MSGTYPE = ("publish_gap", "connect_gap")


class DuplicateColumnDropper(TransformerMixin, BaseEstimator):
    """Remove colunas idênticas a uma coluna seguinte; `NaN` na mesma linha conta como igual."""

    def fit(self, X: pd.DataFrame, y=None):
        values = X.to_numpy(dtype=float)
        n_columns = values.shape[1]
        self.dropped_ = [
            name
            for i, name in enumerate(X.columns)
            if any(
                np.array_equal(values[:, i], values[:, j], equal_nan=True)
                for j in range(i + 1, n_columns)
            )
        ]
        self.kept_ = [name for name in X.columns if name not in self.dropped_]
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        return X[self.kept_]


def imputed_copy(X: pd.DataFrame) -> pd.DataFrame:
    """A cópia que os seletores leem: `NaN` vira 0, e nenhuma coluna some."""
    imputer = SimpleImputer(strategy="constant", fill_value=0, keep_empty_features=True)
    return imputer.set_output(transform="pandas").fit_transform(X)


def low_variance_fields(X: pd.DataFrame) -> list[str]:
    """Os campos com variância acima do limiar, sem truncar: o tamanho deles é o orçamento."""
    support = VarianceThreshold(VARIANCE_THRESHOLD).fit(X).get_support()
    return list(X.columns[support])


def anova_scores(X: pd.DataFrame, is_dos: np.ndarray, seed: int) -> np.ndarray:
    """O F da ANOVA de cada campo; uma coluna constante dá `NaN`, e o aviso é esperado."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return f_classif(X, is_dos)[0]


def mutual_information_scores(X: pd.DataFrame, is_dos: np.ndarray, seed: int) -> np.ndarray:
    """A informação mútua com a classe: `DISCRETE_FIELDS` por contagem, o resto por vizinhos."""
    discrete = X.columns.isin(DISCRETE_FIELDS)
    return mutual_info_classif(X, is_dos, discrete_features=discrete, random_state=seed, n_jobs=-1)


def lasso_scores(X: pd.DataFrame, is_dos: np.ndarray, seed: int) -> np.ndarray:
    """O |coeficiente| do Lasso sobre os campos escalonados, com o alfa escolhido por CV."""
    scaled = StandardScaler().fit_transform(X)
    return np.abs(LassoCV(cv=5, max_iter=2000).fit(scaled, is_dos).coef_)


def linear_svc_scores(X: pd.DataFrame, is_dos: np.ndarray, seed: int) -> np.ndarray:
    """O |coeficiente| do LinearSVC L1 sobre os campos escalonados."""
    scaled = StandardScaler().fit_transform(X)
    model = LinearSVC(C=1.0, penalty="l1", dual=False, max_iter=20_000, random_state=seed)
    return np.abs(model.fit(scaled, is_dos).coef_.ravel())


def extra_trees_scores(X: pd.DataFrame, is_dos: np.ndarray, seed: int) -> np.ndarray:
    """A importância por impureza de cada campo, na média de 100 árvores aleatórias."""
    model = ExtraTreesClassifier(n_estimators=100, random_state=seed, n_jobs=-1)
    return model.fit(X, is_dos).feature_importances_


SCORERS = {
    "ANOVA": anova_scores,
    "MutualInformation": mutual_information_scores,
    "Lasso": lasso_scores,
    "LinearSVC": linear_svc_scores,
    "ExtraTrees": extra_trees_scores,
}


def top_k_fields(scores: np.ndarray, columns: Sequence[str], k: int) -> list[str]:
    """Os `k` campos de maior escore, na ordem da tabela; o `argsort` põe `NaN` no fim."""
    if (scores > 0).sum() < k:
        warnings.warn(f"menos de {k} campos com escore positivo", stacklevel=2)
    best = np.argsort(-scores, kind="stable")[:k]
    return [columns[i] for i in sorted(best)]


def choose_fields(
    selector: str, X: pd.DataFrame, is_dos: np.ndarray, k: int, seed: int
) -> list[str]:
    """Os campos que um seletor escolhe; `X` já é a cópia imputada."""
    if selector == "LowVariance":
        return low_variance_fields(X)
    return top_k_fields(SCORERS[selector](X, is_dos, seed), X.columns, k)


@dataclass(frozen=True)
class FeatureSelection:
    """O resultado da seleção: os campos base, o orçamento e os campos de cada seletor."""

    candidates: list[str]
    k: int
    features: dict[str, list[str]]


def select_features(
    X: pd.DataFrame, y: pd.Series, split: SplitIndices, config: RunConfig
) -> FeatureSelection:
    """Filtro de duplicatas e seletores do `RunConfig`, só com as linhas de ajuste."""
    base = DuplicateColumnDropper().fit_transform(X.iloc[split.tune])
    imputed = imputed_copy(base)
    is_dos = (y.iloc[split.tune] == POSITIVE_CLASS).astype(int).to_numpy()
    k = len(low_variance_fields(imputed))
    features = {
        name: choose_fields(name, imputed, is_dos, k, config.random_state)
        for name in config.selectors
    }
    return FeatureSelection(list(base.columns), k, features)


def consensus_matrix(selection: FeatureSelection) -> pd.DataFrame:
    """Uma linha por campo base, uma coluna por seletor, e quantos seletores o escolheram."""
    chosen = pd.DataFrame(
        {
            name: [field in fields for field in selection.candidates]
            for name, fields in selection.features.items()
        },
        index=selection.candidates,
    )
    chosen["votes"] = chosen.sum(axis=1)
    return chosen.sort_values("votes", ascending=False, kind="stable")


def jaccard(a: Iterable[str], b: Iterable[str]) -> float:
    """|A ∩ B| / |A ∪ B|: 1 para conjuntos iguais, 0 para conjuntos sem nada em comum."""
    a, b = set(a), set(b)
    return len(a & b) / len(a | b)


def nogueira_index(sets: Sequence[Iterable[str]], candidates: Sequence[str]) -> float:
    """Estabilidade de Nogueira et al. (2018): 1 é idêntico; 0 é o esperado por acaso."""
    chosen = [set(fields) for fields in sets]
    Z = np.array([[field in fields for field in candidates] for fields in chosen], dtype=float)
    share = Z.sum(axis=1).mean() / Z.shape[1]
    return 1 - Z.var(axis=0, ddof=1).mean() / (share * (1 - share))


def stability_table(
    selection: FeatureSelection, fold_sets: dict[str, list[list[str]]]
) -> pd.DataFrame:
    """Jaccard de cada dobra contra o conjunto inteiro, Nogueira e a marca de instável."""
    rows = {}
    for name, sets in fold_sets.items():
        scores = [jaccard(selection.features[name], fields) for fields in sets]
        rows[name] = {
            "jaccard_mean": np.mean(scores),
            "jaccard_min": min(scores),
            "nogueira": nogueira_index(sets, selection.candidates),
            "unstable": min(scores) < UNSTABLE_BELOW,
        }
    return pd.DataFrame.from_dict(rows, orient="index")


def selection_stability(
    X: pd.DataFrame,
    y: pd.Series,
    split: SplitIndices,
    groups: pd.Series,
    is_mqtt: pd.Series,
    selection: FeatureSelection,
    config: RunConfig,
) -> pd.DataFrame:
    """Repete cada seletor em dobras da parte de ajuste, sem partir fluxos e com o mesmo k."""
    imputed = imputed_copy(X.iloc[split.tune][selection.candidates])
    is_dos = (y.iloc[split.tune] == POSITIVE_CLASS).astype(int).to_numpy()
    strata = combined_strata(y.iloc[split.tune], is_mqtt.iloc[split.tune])
    folds = StratifiedGroupKFold(
        n_splits=config.cv_folds, shuffle=True, random_state=config.random_state
    )
    fold_sets = {name: [] for name in selection.features}
    for fit_rows, _ in folds.split(imputed, strata, groups.iloc[split.tune]):
        for name, sets in fold_sets.items():
            sets.append(
                choose_fields(
                    name,
                    imputed.iloc[fit_rows],
                    is_dos[fit_rows],
                    selection.k,
                    config.random_state,
                )
            )
    return stability_table(selection, fold_sets)


def feature_cost(features: Iterable[str], selector: str) -> dict[str, int | bool]:
    """O que um conjunto custa: campos distintos, dissector MQTT, estado e uso do rótulo."""
    distinct = {SAME_FIELD.get(field, field) for field in features}
    return {
        "n_features": len(distinct),
        "n_mqtt_dissector": sum(
            field.startswith(MQTT_DISSECTOR_PREFIX) or field in NEEDS_MSGTYPE for field in distinct
        ),
        "n_stateful": sum(field in TEMPORAL_COLUMNS for field in distinct),
        "uses_label": selector not in UNSUPERVISED_SELECTORS,
    }
