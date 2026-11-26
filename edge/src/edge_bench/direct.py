## Preditor direto: as mesmas predições do Pipeline, sem passar pelo scikit-learn a cada chamada. Cobre árvore de
## decisão, LDA, GaussianNB, QDA e SVM (os três últimos com a calibração sigmoide), Gradient Boosting e Random Forest, de
## duas classes. Os parâmetros saem do Pipeline treinado; antes de medir, as predições são conferidas no conjunto de teste.

from collections.abc import Callable
from pathlib import Path

import numpy as np
from scipy.special import expit
from sklearn.calibration import CalibratedClassifierCV
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis, QuadraticDiscriminantAnalysis
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.naive_bayes import GaussianNB
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

from edge_bench.model import load_pipeline, make_predict

PREDICTORS = ("pipeline", "direto")
SVM_ROWS_PER_CHUNK = 64  ## limita a memória do núcleo: linhas × vetores de suporte por vez
PARITY_ROWS = 100  ## linhas do teste conferidas uma a uma, além do teste inteiro de uma vez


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


def binary(  ## Recusa modelos com mais de duas classes.
    model,
) -> None:
    if len(model.classes_) != 2:
        raise ValueError(f"preditor direto de {type(model).__name__} só cobre duas classes")


def gaussian_nb_score(  ## A probabilidade da classe 1 do GaussianNB, com as contas na ordem do scikit-learn (inclusive o logsumexp).
    model: GaussianNB,
) -> Callable[[np.ndarray], np.ndarray]:
    prior = [np.log(model.class_prior_[i]) for i in range(2)]
    const = [-0.5 * np.sum(np.log(2.0 * np.pi * model.var_[i, :])) for i in range(2)]

    def score(Z: np.ndarray) -> np.ndarray:
        jll = np.stack(
            [
                prior[i]
                + (
                    const[i]
                    - 0.5 * np.sum(((Z - model.theta_[i, :]) ** 2) / model.var_[i, :], axis=1)
                )
                for i in range(2)
            ]
        ).T
        top = np.max(jll, axis=1, keepdims=True)
        at_top = jll == top
        rest = np.array(jll, copy=True)
        rest[at_top] = -np.inf
        count = np.sum(at_top.astype(rest.dtype), axis=1, keepdims=True, dtype=rest.dtype)
        shift = np.where(np.isfinite(top), top, 0)
        total = np.sum(np.exp(rest - shift), axis=1, keepdims=True, dtype=rest.dtype)
        total = np.where(total == 0, total, total / count)
        log_evidence = np.squeeze(np.log1p(total) + np.log(count) + top, axis=1)
        return np.exp(jll - log_evidence[:, None])[:, 1]

    return score


def qda_score(  ## A diferença de log-posteriores do QDA (classe 1 menos classe 0), na ordem do scikit-learn.
    model: QuadraticDiscriminantAnalysis,
) -> Callable[[np.ndarray], np.ndarray]:
    rotated = [model.rotations_[i] * (model.scalings_[i] ** (-0.5)) for i in range(2)]
    log_det = np.asarray([np.sum(np.log(s)) for s in model.scalings_])
    log_prior = np.log(model.priors_)

    def score(Z: np.ndarray) -> np.ndarray:
        norm2 = np.array(
            [np.sum(np.dot(Z - model.means_[i], rotated[i]) ** 2, axis=1) for i in range(2)]
        ).T
        decision = -0.5 * (norm2 + log_det) + log_prior
        return decision[:, 1] - decision[:, 0]

    return score


def svc_score(  ## A função de decisão do SVM de kernel RBF contra os vetores de suporte, em blocos de linhas.
    model: SVC,
) -> Callable[[np.ndarray], np.ndarray]:
    if model.kernel != "rbf" or model._impl != "c_svc" or model._sparse:
        raise ValueError("preditor direto do SVM só cobre c_svc denso de kernel RBF")
    vectors, coef = model.support_vectors_, model._dual_coef_[0]
    intercept, gamma = model._intercept_[0], model._gamma

    def score(Z: np.ndarray) -> np.ndarray:
        out = np.empty(len(Z))
        for start in range(0, len(Z), SVM_ROWS_PER_CHUNK):
            rows = Z[start : start + SVM_ROWS_PER_CHUNK]
            squared = np.zeros((len(rows), len(vectors)))
            for j in range(vectors.shape[1]):
                diff = rows[:, j, None] - vectors[None, :, j]
                squared += diff * diff
            kernel = np.exp(-gamma * squared)
            out[start : start + SVM_ROWS_PER_CHUNK] = -(
                np.cumsum(coef * kernel, axis=1)[:, -1] + intercept
            )
        return out

    return score


def calibrated_predict(  ## O escore do modelo interno passado pela calibração sigmoide; classe 1 quando a probabilidade calibrada passa a da classe 0.
    model: CalibratedClassifierCV, transform: Callable[[np.ndarray], np.ndarray]
) -> Callable[[np.ndarray], np.ndarray]:
    binary(model)
    if model.method != "sigmoid" or len(model.calibrated_classifiers_) != 1:
        raise ValueError(
            "preditor direto só cobre a calibração sigmoide sem conjunto (ensemble=False)"
        )
    inner = model.calibrated_classifiers_[0]
    calibrator, estimator = inner.calibrators[0], inner.estimator
    scorers = {
        GaussianNB: gaussian_nb_score,
        QuadraticDiscriminantAnalysis: qda_score,
        SVC: svc_score,
    }
    if type(estimator) not in scorers:
        raise ValueError(f"preditor direto não cobre {type(estimator).__name__} calibrado")
    score, classes = scorers[type(estimator)](estimator), model.classes_

    def predict(X: np.ndarray) -> np.ndarray:
        positive = expit(-(calibrator.a_ * score(transform(X)) + calibrator.b_))
        return classes[(positive > 1.0 - positive).astype(int)]

    return predict


def forest_leaves(  ## As folhas de várias árvores ao mesmo tempo: os nós de todas num só vetor, percorridos nível a nível em float32.
    trees: list,
) -> tuple[Callable[[np.ndarray], np.ndarray], np.ndarray]:
    roots = np.cumsum([0] + [t.node_count for t in trees])[:-1]
    left = np.concatenate(
        [
            np.where(t.children_left == -1, -1, t.children_left + r)
            for t, r in zip(trees, roots, strict=True)
        ]
    )
    right = np.concatenate(
        [
            np.where(t.children_right == -1, -1, t.children_right + r)
            for t, r in zip(trees, roots, strict=True)
        ]
    )
    feature = np.concatenate([t.feature for t in trees])
    threshold = np.concatenate([t.threshold for t in trees])
    values = np.concatenate([t.value[:, 0, :] for t in trees])

    def leaves(Z32: np.ndarray) -> np.ndarray:
        nodes = np.broadcast_to(roots, (len(Z32), len(roots))).copy()
        rows = np.arange(len(Z32))[:, None]
        while True:
            children = left[nodes]
            inner = children != -1
            if not inner.any():
                return nodes
            go_left = Z32[rows, feature[nodes]] <= threshold[nodes]
            nodes = np.where(inner, np.where(go_left, children, right[nodes]), nodes)

    return leaves, values


def gradient_boosting_predict(  ## A soma das árvores do Gradient Boosting na ordem dos estágios, a partir da predição inicial; classe 1 quando a soma é ≥ 0.
    model: GradientBoostingClassifier, transform: Callable[[np.ndarray], np.ndarray]
) -> Callable[[np.ndarray], np.ndarray]:
    binary(model)
    leaves, values = forest_leaves([e.tree_ for e in model.estimators_[:, 0]])
    start = model._raw_predict_init(np.zeros((1, model.n_features_in_), np.float32))[0, 0]
    rate, classes = model.learning_rate, model.classes_

    def predict(X: np.ndarray) -> np.ndarray:
        Z = transform(X).astype(np.float32)
        steps = rate * values[leaves(Z), 0]
        raw = np.cumsum(np.hstack([np.full((len(Z), 1), start), steps]), axis=1)[:, -1]
        return classes[(raw >= 0).astype(int)]

    return predict


def random_forest_predict(  ## A média das probabilidades das árvores do Random Forest, somadas na ordem das árvores.
    model: RandomForestClassifier, transform: Callable[[np.ndarray], np.ndarray]
) -> Callable[[np.ndarray], np.ndarray]:
    binary(model)
    leaves, values = forest_leaves([e.tree_ for e in model.estimators_])
    count, classes = len(model.estimators_), model.classes_

    def predict(X: np.ndarray) -> np.ndarray:
        proba = (
            np.cumsum(values[leaves(transform(X).astype(np.float32))], axis=1)[:, -1, :] / count
        )
        return classes[(proba[:, 1] > proba[:, 0]).astype(int)]

    return predict


def make_direct_predict(  ## O preditor direto do Pipeline, conforme o modelo; outro modelo é recusado.
    pipeline: Pipeline,
) -> Callable[[np.ndarray], np.ndarray]:
    transform, model = preprocessing(pipeline), pipeline.named_steps["model"]
    if isinstance(model, DecisionTreeClassifier):
        return tree_predict(model, transform)
    if isinstance(model, LinearDiscriminantAnalysis):
        return lda_predict(model, transform)
    builders = {
        CalibratedClassifierCV: calibrated_predict,
        GradientBoostingClassifier: gradient_boosting_predict,
        RandomForestClassifier: random_forest_predict,
    }
    if type(model) in builders:
        return builders[type(model)](model, transform)
    raise ValueError(f"preditor direto não cobre {type(model).__name__}")


def load_direct_predict(  ## Carrega o Pipeline, monta o preditor direto e recusa se ele divergir do Pipeline em alguma linha do teste.
    config_dir: Path,
) -> Callable[[np.ndarray], np.ndarray]:
    pipeline = load_pipeline(config_dir)
    predict = make_direct_predict(pipeline)
    X = np.load(Path(config_dir) / "X_test.npy")
    reference = make_predict(pipeline)
    expected, got = reference(X), predict(X)
    if not np.array_equal(expected, got):
        raise ValueError(
            f"preditor direto diverge do Pipeline em {int((expected != got).sum())} de {len(X)} linhas"
        )
    for i in np.linspace(0, len(X) - 1, min(PARITY_ROWS, len(X))).astype(int):
        if not np.array_equal(reference(X[i : i + 1]), predict(X[i : i + 1])):
            raise ValueError(f"preditor direto diverge do Pipeline na linha {i}, chamada sozinha")
    return predict


def load_predict(  ## A chamada de predição medida: a do Pipeline (padrão) ou a direta, conferida contra ele.
    config_dir: Path, predictor: str = "pipeline"
) -> Callable[[np.ndarray], np.ndarray]:
    if predictor not in PREDICTORS:
        raise ValueError(f"preditor desconhecido: {predictor}")
    if predictor == "direto":
        return load_direct_predict(config_dir)
    return make_predict(load_pipeline(config_dir))
