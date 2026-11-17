## Fronteira de Pareto em vários eixos: dominância estrita, empates práticos por margem, probabilidade de pertencer à fronteira e hipervolume normalizado

from collections.abc import Mapping, Sequence

import numpy as np
import pandas as pd

from mqtt_dos.analysis import flow_confusion_counts, mcc_and_f1_macro


def _minimized(  ## Os eixos como colunas de uma matriz em que menor é sempre melhor.
    values: Mapping[str, np.ndarray], maximize: Sequence[str], minimize: Sequence[str]
) -> np.ndarray:
    columns = [-np.asarray(values[c], float) for c in maximize]
    columns += [np.asarray(values[c], float) for c in minimize]
    return np.stack(columns, axis=-1)


def _dominated(  ## Para pontos (..., n, eixos), quais são dominados estritamente por algum outro do mesmo grupo.
    points: np.ndarray,
) -> np.ndarray:
    others, own = points[..., None, :, :], points[..., :, None, :]
    return ((others <= own).all(-1) & (others < own).any(-1)).any(-1)


def pareto_mask(  ## Quem está na fronteira: ninguém é melhor ou igual em todos os eixos e melhor em algum.
    df: pd.DataFrame, *, maximize: Sequence[str], minimize: Sequence[str]
) -> np.ndarray:
    return ~_dominated(_minimized(df, maximize, minimize))


def _beyond_margin(  ## Quanto `a` passa de `b` além da margem máx(relativa × maior valor, absoluta), por eixo.
    a: np.ndarray, b: np.ndarray, margins: np.ndarray
) -> np.ndarray:
    tolerance = np.maximum(margins[:, 0] * np.maximum(np.abs(a), np.abs(b)), margins[:, 1])
    return a - b > tolerance


def practical_ties(  ## Por linha, quem a ε-domina e com quem ela empata em todos os eixos; `eps` dá (relativa, absoluta) por coluna.
    df: pd.DataFrame,
    *,
    maximize: Sequence[str],
    minimize: Sequence[str],
    eps: Mapping[str, tuple[float, float]],
) -> pd.DataFrame:
    points = _minimized(df, maximize, minimize)
    margins = np.array([eps[c] for c in (*maximize, *minimize)], float)
    names = list(df.index)
    dominated_by, tied_with = [], []
    for i, own in enumerate(points):
        winners, ties = [], []
        for j, other in enumerate(points):
            if i == j:
                continue
            worse = _beyond_margin(other, own, margins)
            better = _beyond_margin(own, other, margins)
            if better.any() and not worse.any():
                winners.append(names[j])
            if not better.any() and not worse.any():
                ties.append(names[j])
        dominated_by.append(", ".join(winners))
        tied_with.append(", ".join(ties))
    return pd.DataFrame(
        {
            "eps_frontier": [not w for w in dominated_by],
            "eps_dominated_by": dominated_by,
            "tied_with": tied_with,
        },
        index=df.index,
    )


def mcc_replicates(  ## MCC de cada configuração em `n_boot` sorteios de fluxos inteiros, os mesmos fluxos para todas; `predicted_dos` é configurações × linhas.
    is_dos: np.ndarray,
    predicted_dos: np.ndarray,
    groups: np.ndarray,
    *,
    n_boot: int = 1000,
    seed: int = 42,
) -> np.ndarray:
    counts = np.stack([flow_confusion_counts(is_dos, p, groups) for p in predicted_dos])
    n_flows = counts.shape[1]
    drawn = np.random.default_rng(seed).integers(n_flows, size=(n_boot, n_flows))
    totals = counts[:, drawn].sum(axis=2)
    return mcc_and_f1_macro(totals.reshape(-1, 4))[0].reshape(len(counts), n_boot).T


def frontier_probability(  ## Fração das réplicas em que cada configuração fica na fronteira; cada eixo é réplicas × configurações.
    replicates: Mapping[str, np.ndarray], *, maximize: Sequence[str], minimize: Sequence[str]
) -> np.ndarray:
    return (~_dominated(_minimized(replicates, maximize, minimize))).mean(axis=0)


def hypervolume(  ## Volume dominado pelos pontos, com cada eixo levado a [0, 1] entre o ideal (0) e a referência (1).
    df: pd.DataFrame, *, ideal: Mapping[str, float], reference: Mapping[str, float]
) -> float:
    axes = list(ideal)
    points = np.column_stack(
        [((df[c] - ideal[c]) / (reference[c] - ideal[c])).clip(0, 1) for c in axes]
    )
    edges = [np.unique(np.append(points[:, k], 1.0)) for k in range(len(axes))]
    lower = np.stack(np.meshgrid(*[e[:-1] for e in edges], indexing="ij"), -1)
    sizes = np.stack(np.meshgrid(*[np.diff(e) for e in edges], indexing="ij"), -1)
    lower, sizes = lower.reshape(-1, len(axes)), sizes.reshape(-1, len(axes))
    covered = (points[None, :, :] <= lower[:, None, :]).all(-1).any(-1)
    return float(sizes[covered].prod(axis=1).sum())
