## Carrega um Pipeline exportado do jeito que o dispositivo o usa: sem nomes de colunas e com uma thread.

from collections.abc import Callable
import json
from pathlib import Path

import joblib
import numpy as np
from sklearn import config_context
from sklearn.pipeline import Pipeline


def read_manifest(  ## O `config_manifest.json` de uma configuração.
    config_dir: Path,
) -> dict:
    return json.loads((Path(config_dir) / "config_manifest.json").read_text())


def check_features(  ## Recusa um Pipeline ajustado em outras colunas, ou na mesma lista em outra ordem.
    pipeline: Pipeline, features: list[str]
) -> None:
    fitted = list(pipeline.feature_names_in_)
    if fitted != list(features):
        raise ValueError(f"colunas do Pipeline {fitted} diferem das do manifesto {list(features)}")


def strip_feature_names(  ## Apaga os nomes das colunas dos passos, para que `predict` aceite um array sem avisar.
    pipeline: Pipeline,
) -> None:
    for _, step in pipeline.steps:
        if hasattr(step, "feature_names_in_"):
            del step.feature_names_in_


def single_job(  ## Põe todo parâmetro `n_jobs` em 1 e devolve o que mudou.
    pipeline: Pipeline,
) -> dict[str, int]:
    names = [name for name in pipeline.get_params() if name.endswith("n_jobs")]
    pipeline.set_params(**dict.fromkeys(names, 1))
    return dict.fromkeys(names, 1)


def load_pipeline(  ## Carrega o Pipeline, confere as colunas contra o manifesto e o deixa pronto para arrays.
    config_dir: Path,
) -> Pipeline:
    pipeline = joblib.load(Path(config_dir) / "pipeline.joblib")
    check_features(pipeline, read_manifest(config_dir)["features"])
    strip_feature_names(pipeline)
    single_job(pipeline)
    return pipeline


def make_predict(  ## A chamada de predição do dispositivo: sem varrer a entrada atrás de infinitos.
    model: Pipeline,
) -> Callable[[np.ndarray], np.ndarray]:
    def predict(X: np.ndarray) -> np.ndarray:
        with config_context(assume_finite=True):
            return model.predict(X)

    return predict
