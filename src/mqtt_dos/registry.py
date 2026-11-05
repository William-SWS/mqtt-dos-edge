"""O registro dos sete modelos: o que cada um precisa para entrar no Pipeline."""

from collections.abc import Callable
from dataclasses import dataclass

from sklearn.base import ClassifierMixin
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis, QuadraticDiscriminantAnalysis
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.pipeline import Pipeline
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

from mqtt_dos.config import RunConfig
from mqtt_dos.pipeline import build_pipeline


@dataclass(frozen=True)
class ModelSpec:
    """Tudo o que o resto do pacote precisa saber sobre um modelo."""

    name: str
    factory: Callable[[int], ClassifierMixin]  # recebe a seed e devolve um classificador
    search_space: dict[str, tuple]  # hiperparâmetro -> tupla que o descreve
    needs_scaling: bool
    needs_calibration: bool

    def pipeline(self, seed: int, *, calibrate: bool | None = None) -> Pipeline:
        """O Pipeline de inferência do modelo; `calibrate` força ligar ou desligar a calibração."""
        use_calibration = self.needs_calibration if calibrate is None else calibrate
        return build_pipeline(
            self.factory(seed), scale=self.needs_scaling, calibrate=use_calibration
        )


SPECS = (
    ModelSpec(
        "LDA",
        lambda seed: LinearDiscriminantAnalysis(),  # o LDA não tem random_state
        {
            "solver": ("categorical", ["svd", "lsqr"]),
            "shrinkage": ("categorical", ["auto", None], {"solver": "lsqr"}),
        },
        needs_scaling=True,
        needs_calibration=False,
    ),
    ModelSpec(
        "QDA",
        lambda seed: QuadraticDiscriminantAnalysis(reg_param=0.01),  # reg_param=0 não ajusta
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
        lambda seed: DecisionTreeClassifier(random_state=seed),  # a seed desempata as features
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
        # n_jobs=1: o Optuna (ticket 07) já paraleliza por fora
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
        # sem probability=True: a calibração dá as probabilidades
        lambda seed: SVC(random_state=seed),
        {"C": ("log_float", 0.1, 100.0), "gamma": ("categorical", ["scale", "auto"])},
        needs_scaling=True,
        needs_calibration=True,
    ),
)


def model_registry(config: RunConfig) -> dict[str, ModelSpec]:
    """Os modelos que o `RunConfig` pede, na ordem do registro."""
    return {spec.name: spec for spec in SPECS if spec.name in config.models}
