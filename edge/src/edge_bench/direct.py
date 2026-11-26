## Preditor direto: as mesmas predições do Pipeline da árvore de decisão ou do LDA, sem passar pelo scikit-learn a cada
## chamada. Os parâmetros saem do Pipeline treinado; antes de medir, as predições são conferidas no conjunto de teste.

from collections.abc import Callable
from pathlib import Path

import numpy as np
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

from edge_bench.model import load_pipeline, make_predict

PREDICTORS = ("pipeline", "direto")


def preprocessing(  ## A imputação constante com indicador de ausência e, se houver, a escala do Pipeline, em numpy.
    pipeline: Pipeline,
) -> Callable[[np.ndarray], np.ndarray]:
    names = [name for name, _ in pipeline.steps]
    if names not in (["impute", "model"], ["impute", "scale", "model"]):
        raise ValueError(f"preditor direto não cobre os passos {names}")
    imputer, scaler = pipeline.named_steps["impute"], pipeline.named_steps.get("scale")
    supported = (
        isinstance(imputer, SimpleImputer)
        and imputer.strategy == "constant"
        and isinstance(imputer.missing_values, float)
        and np.isnan(imputer.missing_values)
        and imputer.add_indicator
        and imputer.indicator_.features == "missing-only"
    )
    if not supported or (scaler is not None and not isinstance(scaler, StandardScaler)):
        raise ValueError(
            "preditor direto só cobre imputação constante de NaN com indicador e StandardScaler"
        )
    fill, flagged = float(imputer.fill_value), imputer.indicator_.features_

    def transform(X: np.ndarray) -> np.ndarray:
        missing = np.isnan(X)
        Z = np.hstack([np.where(missing, fill, X), missing[:, flagged]])
        if scaler is not None and scaler.with_mean:
            Z -= scaler.mean_
        if scaler is not None and scaler.with_std:
            Z /= scaler.scale_
        return Z

    return transform


def tree_predict(  ## Percorre a árvore linha a linha, comparando em float32 como o scikit-learn.
    model: DecisionTreeClassifier, transform: Callable[[np.ndarray], np.ndarray]
) -> Callable[[np.ndarray], np.ndarray]:
    tree = model.tree_
    left, right = tree.children_left.tolist(), tree.children_right.tolist()
    feature, threshold = tree.feature.tolist(), tree.threshold.tolist()
    leaf_label = model.classes_[tree.value[:, 0, :].argmax(axis=1)]

    def predict(X: np.ndarray) -> np.ndarray:
        leaves = []
        for row in transform(X).astype(np.float32).tolist():
            node = 0
            while left[node] != -1:
                node = left[node] if row[feature[node]] <= threshold[node] else right[node]
            leaves.append(node)
        return leaf_label[leaves]

    return predict


def lda_predict(  ## O escore linear do LDA de duas classes: classe 1 quando o escore passa de zero.
    model: LinearDiscriminantAnalysis, transform: Callable[[np.ndarray], np.ndarray]
) -> Callable[[np.ndarray], np.ndarray]:
    if len(model.classes_) != 2:
        raise ValueError("preditor direto do LDA só cobre duas classes")
    weights, intercept, classes = model.coef_.T, model.intercept_, model.classes_

    def predict(X: np.ndarray) -> np.ndarray:
        scores = (transform(X) @ weights + intercept).reshape(-1)
        return classes[(scores > 0).astype(int)]

    return predict


def make_direct_predict(  ## O preditor direto de um Pipeline de árvore de decisão ou de LDA; outro modelo é recusado.
    pipeline: Pipeline,
) -> Callable[[np.ndarray], np.ndarray]:
    transform, model = preprocessing(pipeline), pipeline.named_steps["model"]
    if isinstance(model, DecisionTreeClassifier):
        return tree_predict(model, transform)
    if isinstance(model, LinearDiscriminantAnalysis):
        return lda_predict(model, transform)
    raise ValueError(f"preditor direto não cobre {type(model).__name__}")


def load_direct_predict(  ## Carrega o Pipeline, monta o preditor direto e recusa se ele divergir do Pipeline em alguma linha do teste.
    config_dir: Path,
) -> Callable[[np.ndarray], np.ndarray]:
    pipeline = load_pipeline(config_dir)
    predict = make_direct_predict(pipeline)
    X = np.load(Path(config_dir) / "X_test.npy")
    expected, got = make_predict(pipeline)(X), predict(X)
    if not np.array_equal(expected, got):
        raise ValueError(
            f"preditor direto diverge do Pipeline em {int((expected != got).sum())} de {len(X)} linhas"
        )
    return predict


def load_predict(  ## A chamada de predição medida: a do Pipeline (padrão) ou a direta, conferida contra ele.
    config_dir: Path, predictor: str = "pipeline"
) -> Callable[[np.ndarray], np.ndarray]:
    if predictor not in PREDICTORS:
        raise ValueError(f"preditor desconhecido: {predictor}")
    if predictor == "direto":
        return load_direct_predict(config_dir)
    return make_predict(load_pipeline(config_dir))
