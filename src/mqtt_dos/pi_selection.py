## O que vai ao Pi: a lista de configurações, o Pipeline sem dependências de treino e o orçamento reduzido treinado.

import copy
import json
from pathlib import Path
import shutil
import tempfile

import joblib
import numpy as np
import pandas as pd
from sklearn.pipeline import Pipeline

from mqtt_dos.artifacts import CODES, export_config, sha256_of
from mqtt_dos.data import POSITIVE_CLASS
from mqtt_dos.registry import ModelSpec
from mqtt_dos.selection import SCORERS, imputed_copy, top_k_fields
from mqtt_dos.subsample import SubsampledClassifier

LOWVARIANCE_ANCHORS = tuple(
    ("LowVariance", model)
    for model in ("LDA", "DecisionTree", "GradientBoosting", "RandomForest", "SVM")
)
REASONS = ("chosen_by_rule", "budget", "anchor")
DATA_FILES = ("pipeline.joblib", "X_test.npy", "y_test.npy", "y_pred_expected.npy")


def choose_for_pi(  ## A lista do que vai ao Pi: as escolhidas pela regra, as de orçamento candidatas e as âncoras, sem repetir.
    selector_choice: pd.DataFrame,
    model_equivalence: pd.DataFrame,
    budget: pd.DataFrame,
    *,
    anchors: tuple[tuple[str, str], ...] = LOWVARIANCE_ANCHORS,
) -> pd.DataFrame:
    finalists = set(model_equivalence.loc[model_equivalence["equivalent"], "model"])
    rows = [
        (f"{r.selector}__{r.model}", r.selector, r.model, r.n_features, "chosen_by_rule")
        for r in selector_choice[selector_choice["chosen"]].itertuples()
    ]
    for r in budget[budget["candidate_for_device"]].itertuples():
        if r.model not in finalists:
            raise ValueError(f"{r.config} é candidata, mas {r.model} não é finalista")
        rows.append((f"{r.config}__{r.model}", r.selector, r.model, r.k, "budget"))
    known = selector_choice.set_index(["selector", "model"])["n_features"]
    for selector, model in anchors:
        if (selector, model) not in known.index:
            raise ValueError(f"âncora {selector} × {model} sem linha em selector_choice")
        rows.append((f"{selector}__{model}", selector, model, known[(selector, model)], "anchor"))
    table = pd.DataFrame(rows, columns=["config", "selector", "model", "k", "reason"])
    anchor_ids = {f"{selector}__{model}" for selector, model in anchors}
    return (
        table.drop_duplicates("config")
        .assign(
            anchor=lambda t: t["config"].isin(anchor_ids),
            finalist=lambda t: t["model"].isin(finalists),
        )
        .reset_index(drop=True)
    )


def write_selection_for_pi(  ## Grava `selection_for_pi.json` na pasta do run.
    run_dir: Path, table: pd.DataFrame
) -> Path:
    path = Path(run_dir) / "selection_for_pi.json"
    payload = {
        "run_name": Path(run_dir).name,
        "configs": json.loads(table.to_json(orient="records")),
    }
    path.write_text(json.dumps(payload, indent=2))
    return path


def portable_pipeline(  ## Uma cópia que só usa classes do scikit-learn: cada `SubsampledClassifier` vira o estimador que ele ajustou.
    pipeline: Pipeline,
) -> Pipeline:
    portable = copy.deepcopy(pipeline)
    for _, step in portable.steps:
        for calibrated in getattr(step, "calibrated_classifiers_", []):
            if isinstance(calibrated.estimator, SubsampledClassifier):
                calibrated.estimator = calibrated.estimator.estimator_
        if isinstance(getattr(step, "estimator", None), SubsampledClassifier):
            step.estimator = step.estimator.estimator
    return portable


def copy_for_pi(  ## Grava em `target` a configuração de `source` sem o pacote de treino, depois de conferir que prediz o mesmo.
    source: Path, target: Path
) -> dict:
    manifest = json.loads((source / "config_manifest.json").read_text())
    portable = portable_pipeline(joblib.load(source / "pipeline.joblib"))
    X = pd.DataFrame(np.load(source / "X_test.npy"), columns=manifest["features"])
    codes = pd.Series(portable.predict(X)).map(CODES).to_numpy(dtype="int8")
    if not np.array_equal(codes, np.load(source / "y_pred_expected.npy")):
        raise ValueError(f"{source.name}: o Pipeline portátil prediz diferente do run")
    target.mkdir(parents=True)
    joblib.dump(portable, target / "pipeline.joblib")
    for name in DATA_FILES[1:]:
        shutil.copy2(source / name, target / name)
    manifest["portable_from"] = manifest["files"]["pipeline.joblib"]
    manifest["model_size_bytes"] = (target / "pipeline.joblib").stat().st_size
    manifest["files"] = {name: sha256_of(target / name) for name in DATA_FILES}
    (target / "config_manifest.json").write_text(json.dumps(manifest, indent=2))
    return manifest


def fit_budget_pipeline(  ## Ajusta a família com os `k` campos do seletor, pelo mesmo caminho que o experimento de orçamento mediu.
    family: ModelSpec,
    params: dict,
    selector: str,
    k: int,
    X_tune: pd.DataFrame,
    y_tune: pd.Series,
    seed: int,
) -> tuple[Pipeline, list[str]]:
    imputed = imputed_copy(X_tune)
    is_dos = (y_tune == POSITIVE_CLASS).astype(int).to_numpy()
    fields = top_k_fields(SCORERS[selector](imputed, is_dos, seed), imputed.columns, k)
    return family.pipeline(seed, params=params).fit(X_tune[fields], y_tune), fields


def export_budget_config(  ## Exporta uma configuração de orçamento pelo mesmo caminho das outras: formato do run, depois `copy_for_pi`.
    target: Path,
    pipeline: Pipeline,
    X_test: pd.DataFrame,
    y_test: pd.Series,
    test_index: np.ndarray,
    y_pred_validation: np.ndarray,
    info: dict,
) -> dict:
    with tempfile.TemporaryDirectory() as scratch:
        source = Path(scratch) / target.name
        export_config(source, pipeline, X_test, y_test, test_index, y_pred_validation, info)
        return copy_for_pi(source, target)
