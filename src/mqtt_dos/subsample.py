"""Um estimador que treina o modelo numa subamostra estratificada das linhas de ajuste."""

import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin, clone
from sklearn.model_selection import train_test_split


class SubsampledClassifier(ClassifierMixin, BaseEstimator):
    """Ajusta `estimator` em `n_samples` linhas sorteadas, mantendo a proporção das classes."""

    def __init__(self, estimator, n_samples, random_state=42):
        self.estimator = estimator
        self.n_samples = n_samples
        self.random_state = random_state

    def fit(self, X, y):
        X, y = np.asarray(X), np.asarray(y)
        if len(y) > self.n_samples:
            X, _, y, _ = train_test_split(
                X, y, train_size=self.n_samples, stratify=y, random_state=self.random_state
            )
        self.estimator_ = clone(self.estimator).fit(X, y)
        self.classes_ = self.estimator_.classes_
        self.n_train_ = len(y)
        return self

    def predict(self, X):
        return self.estimator_.predict(X)

    def decision_function(self, X):
        return self.estimator_.decision_function(X)
