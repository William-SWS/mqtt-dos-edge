## O registro dos sete modelos: o que cada um precisa para entrar no Pipeline.

from collections.abc import Callable
from dataclasses import dataclass, replace

from sklearn.base import ClassifierMixin
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis, QuadraticDiscriminantAnalysis
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.pipeline import Pipeline
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

from mqtt_dos.config import RunConfig
from mqtt_dos.pipeline import build_pipeline
from mqtt_dos.subsample import SubsampledClassifier


@dataclass(frozen=True)
class ModelSpec:  ## Tudo o que o resto do pacote precisa saber sobre um modelo.
    name: str
    factory: Callable[[int], ClassifierMixin]
    search_space: dict[str, tuple]
    needs_scaling: bool
    needs_calibration: bool
    train_subsample: int | None = None

    def estimator(  ## O modelo que entra no Pipeline: a fábrica, os `params` e a subamostra, quando há uma.
        self, seed: int, params: dict | None = None
    ) -> ClassifierMixin:
        estimator = self.factory(seed).set_params(**(params or {}))
        if self.train_subsample is not None:
            estimator = SubsampledClassifier(estimator, self.train_subsample, seed)
        return estimator

    def pipeline(  ## O Pipeline de inferência; `params` troca hiperparâmetros, `calibrate` força a calibração.
        self, seed: int, *, params: dict | None = None, calibrate: bool | None = None
    ) -> Pipeline:
        use_calibration = self.needs_calibration if calibrate is None else calibrate
        return build_pipeline(
            self.estimator(seed, params), scale=self.needs_scaling, calibrate=use_calibration
        )


SPECS = (
    ModelSpec(
        "LDA",
        lambda seed: LinearDiscriminantAnalysis(),
        {
            "solver": ("categorical", ["svd", "lsqr"]),
            "shrinkage": ("categorical", ["auto", None], {"solver": "lsqr"}),
        },
        needs_scaling=True,
        needs_calibration=False,
    ),
    ModelSpec(
        "QDA",
        lambda seed: QuadraticDiscriminantAnalysis(reg_param=0.01),
        {"reg_param": ("float", 0.01, 0.95)},
        needs_scaling=True,
        needs_calibration=True,
    ),
    ModelSpec(
        "GaussianNB",
        lambda seed: GaussianNB(),
        {"var_smoothing": ("log_float", 1e-12, 1e-7)},
        needs_scaling=False,
        needs_calibration=True,
    ),
    ModelSpec(
        "DecisionTree",
        lambda seed: DecisionTreeClassifier(random_state=seed),
        {
            "max_depth": ("int", 2, 20),
            "min_samples_split": ("int", 2, 15),
            "min_samples_leaf": ("int", 1, 8),
        },
        needs_scaling=False,
        needs_calibration=False,
    ),
    ModelSpec(
        "RandomForest",
        lambda seed: RandomForestClassifier(random_state=seed, n_jobs=1),
        {
            "n_estimators": ("int", 30, 120),
            "max_depth": ("int", 3, 20),
            "min_samples_split": ("int", 2, 15),
            "min_samples_leaf": ("int", 1, 8),
        },
        needs_scaling=False,
        needs_calibration=False,
    ),
    ModelSpec(
        "GradientBoosting",
        lambda seed: GradientBoostingClassifier(random_state=seed),
        {
            "n_estimators": ("int", 30, 120),
            "max_depth": ("int", 2, 8),
            "learning_rate": ("log_float", 0.01, 0.3),
            "min_samples_split": ("int", 2, 15),
        },
        needs_scaling=False,
        needs_calibration=False,
    ),
    ModelSpec(
        "SVM",
        lambda seed: SVC(random_state=seed),
        {"C": ("log_float", 0.1, 100.0), "gamma": ("categorical", ["scale", "auto"])},
        needs_scaling=True,
        needs_calibration=True,
    ),
)


def model_registry(  ## Os modelos que o `RunConfig` pede, na ordem do registro.
    config: RunConfig,
) -> dict[str, ModelSpec]:
    return {
        spec.name: replace(spec, train_subsample=config.tune_subsample.get(spec.name))
        for spec in SPECS
        if spec.name in config.models
    }
