import pandas as pd
from sklearn.base import ClassifierMixin, clone
from sklearn.calibration import CalibratedClassifierCV
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from mqtt_dos.split import SplitIndices


def build_pipeline(  ## Imputação com indicador → [escala] → modelo [calibrado]; aceita as features brutas.
    estimator: ClassifierMixin, *, scale: bool, calibrate: bool
) -> Pipeline:
    steps = [("impute", SimpleImputer(strategy="constant", fill_value=0, add_indicator=True))]
    if scale:
        steps.append(("scale", StandardScaler()))
    if calibrate:
        estimator = CalibratedClassifierCV(estimator, method="sigmoid", cv=3, ensemble=False)
    steps.append(("model", estimator))
    return Pipeline(steps)


def fit_on_tune(  ## Uma cópia nova do Pipeline, ajustada só nas linhas de ajuste.
    pipeline: Pipeline, X: pd.DataFrame, y: pd.Series, split: SplitIndices
) -> Pipeline:
    return clone(pipeline).fit(X.iloc[split.tune], y.iloc[split.tune])
