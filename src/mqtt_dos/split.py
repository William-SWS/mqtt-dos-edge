"""Split por fluxo em ajuste, validação e teste."""

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

from mqtt_dos.data import POSITIVE_CLASS


@dataclass(frozen=True)
class SplitIndices:
    """Posições das linhas de cada parte; nenhum fluxo aparece em duas."""

    tune: np.ndarray
    validation: np.ndarray
    test: np.ndarray


def combined_strata(y: pd.Series, is_mqtt: pd.Series) -> np.ndarray:
    """O rótulo combinado classe × "é MQTT?", que espalha os MQTT normais pelas partes."""
    return (2 * (y == POSITIVE_CLASS) + is_mqtt).to_numpy()


def _hold_out(
    strata: np.ndarray, groups: np.ndarray, size: float, seed: int
) -> tuple[np.ndarray, np.ndarray]:
    """Separa uma dobra de cerca de `size` das linhas, estratificada e sem partir grupos."""
    folds = StratifiedGroupKFold(n_splits=round(1 / size), shuffle=True, random_state=seed)
    return next(folds.split(np.zeros(len(strata)), strata, groups))


def split_three_way(
    y: pd.Series,
    groups: pd.Series,
    is_mqtt: pd.Series,
    *,
    validation_size: float = 0.2,
    test_size: float = 0.2,
    seed: int = 42,
) -> SplitIndices:
    """Ajuste/validação/teste por fluxo, estratificado pela classe e por "é MQTT?"."""
    strata = combined_strata(y, is_mqtt)
    flow_ids = groups.to_numpy()
    rest, test = _hold_out(strata, flow_ids, test_size, seed)
    share_of_rest = validation_size / (1 - test_size)
    tune, validation = _hold_out(strata[rest], flow_ids[rest], share_of_rest, seed)
    return SplitIndices(tune=rest[tune], validation=rest[validation], test=test)


def kish_neff(groups: pd.Series) -> float:
    """n efetivo de Kish: (Σ nᵢ)² / Σ nᵢ², com nᵢ o número de linhas de cada grupo."""
    sizes = groups.value_counts()
    return sizes.sum() ** 2 / (sizes**2).sum()
