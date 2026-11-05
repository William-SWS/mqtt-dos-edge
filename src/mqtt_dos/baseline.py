"""A tabela de baseline: os sete modelos e a regra "é MQTT" na validação."""

import time

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.pipeline import Pipeline

from mqtt_dos.config import RunConfig
from mqtt_dos.data import NEGATIVE_CLASS, POSITIVE_CLASS
from mqtt_dos.evaluation import evaluate, seen_mask
from mqtt_dos.pipeline import fit_on_tune
from mqtt_dos.registry import model_registry
from mqtt_dos.split import SplitIndices
from mqtt_dos.subsample import SubsampledClassifier

MQTT_COLUMN = "mqtt.msgtype"
RULE_NAME = "Rule:is_mqtt"
ABLATE_CALIBRATION = ("QDA", "GaussianNB")


class IsMqttRule(ClassifierMixin, BaseEstimator):
    """A regra de uma linha: todo pacote MQTT é DoS, todo o resto é normal. Não aprende nada."""

    def fit(self, X, y=None):
        self.classes_ = np.array([POSITIVE_CLASS, NEGATIVE_CLASS])
        return self

    def predict(self, X):
        return np.where(X[MQTT_COLUMN].notna(), POSITIVE_CLASS, NEGATIVE_CLASS)

    def predict_proba(self, X):
        is_mqtt = X[MQTT_COLUMN].notna().to_numpy().astype(float)
        return np.column_stack([is_mqtt, 1 - is_mqtt])


def support_vector_count(pipeline: Pipeline) -> float:
    """Vetores de suporte do SVM do Pipeline; `nan` para os outros modelos."""
    estimator = pipeline.named_steps["model"]
    if hasattr(estimator, "calibrated_classifiers_"):
        estimator = estimator.calibrated_classifiers_[0].estimator
    if isinstance(estimator, SubsampledClassifier):
        estimator = estimator.estimator_
    n_support = getattr(estimator, "n_support_", None)
    return float("nan") if n_support is None else float(n_support.sum())


def summarize(
    pipeline: Pipeline, X: pd.DataFrame, y: pd.Series, split: SplitIndices, is_mqtt: pd.Series
) -> dict[str, float]:
    """Ajusta o Pipeline na parte de ajuste e resume a avaliação na validação."""
    start = time.perf_counter()
    fitted = fit_on_tune(pipeline, X, y, split)
    fit_seconds = time.perf_counter() - start
    X_val, y_val = X.iloc[split.validation], y.iloc[split.validation]
    is_mqtt_val = is_mqtt.iloc[split.validation]
    seen = seen_mask(X, split.tune, split.validation)
    result = evaluate(fitted, X_val, y_val, is_mqtt=is_mqtt_val, seen_mask=seen)
    mqtt_normal = (is_mqtt_val & (y_val == NEGATIVE_CLASS)).to_numpy()
    return {
        "mcc": result.metrics["mcc"],
        "f1_macro": result.metrics["f1_macro"],
        "recall_dos": result.metrics["recall_dos"],
        "fpr_normal": result.metrics["fpr_normal"],
        "fp_mqtt_normal": float((result.y_pred[mqtt_normal] == POSITIVE_CLASS).sum()),
        "log_loss": result.metrics["log_loss"],
        "mcc_unseen": result.subsets["unseen"]["mcc"],
        "fit_seconds": fit_seconds,
        "predict_seconds": result.predict_seconds,
        "n_support": support_vector_count(fitted),
    }


def run_baseline(
    X: pd.DataFrame, y: pd.Series, split: SplitIndices, is_mqtt: pd.Series, config: RunConfig
) -> pd.DataFrame:
    """A regra e os modelos do registro (mais QDA e GaussianNB sem calibração), ordenados por MCC."""
    pipelines = {RULE_NAME: Pipeline([("model", IsMqttRule())])}
    for name, spec in model_registry(config).items():
        pipelines[name] = spec.pipeline(config.random_state)
        if name in ABLATE_CALIBRATION:
            pipelines[f"{name}:uncalibrated"] = spec.pipeline(config.random_state, calibrate=False)
    rows = {label: summarize(pipe, X, y, split, is_mqtt) for label, pipe in pipelines.items()}
    table = pd.DataFrame.from_dict(rows, orient="index")
    table.loc[RULE_NAME, "log_loss"] = float("nan")
    table.insert(1, "delta_mcc_vs_rule", table["mcc"] - table.loc[RULE_NAME, "mcc"])
    return table.sort_values("mcc", ascending=False)
