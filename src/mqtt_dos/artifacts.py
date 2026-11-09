## O pacote verificável de um run: os arquivos, os hashes e o manifesto.

from dataclasses import asdict
import hashlib
from importlib.metadata import version
import json
from pathlib import Path
import platform
import shutil
import subprocess

import joblib
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.pipeline import Pipeline

from mqtt_dos.analysis import KEY_COLUMNS, HeldoutResult
from mqtt_dos.config import PROJECT_ROOT, RAW_DATA_PATH, RunConfig
from mqtt_dos.data import NEGATIVE_CLASS, POSITIVE_CLASS
from mqtt_dos.selection import FeatureSelection
from mqtt_dos.split import SplitIndices, kish_neff
from mqtt_dos.tuning import GridResult

SPLIT_STRATEGY = "flow_group_3way"
LIBRARIES = ("numpy", "pandas", "scikit-learn", "optuna", "joblib")
CLASSES = tuple(sorted((POSITIVE_CLASS, NEGATIVE_CLASS)))  # a ordem de `pipeline.classes_`
CODES = {label: code for code, label in enumerate(CLASSES)}
RUN_FILES = (
    "grid.csv",
    "validation.csv",
    "test.csv",
    "y_validation.npy",
    "groups_validation.npy",
)
RUN_FOLDERS = ("configs", "choice", "pi")
PI_FILES = ("selection_for_pi.json",)


def sha256_of(path: Path) -> str:  ## O sha256 do conteúdo de um arquivo, em hexadecimal.
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def git_state(  ## O commit de HEAD e se há mudanças ainda não commitadas.
    root: Path = PROJECT_ROOT,
) -> dict:
    def git(*args: str) -> str:
        done = subprocess.run(["git", *args], cwd=root, capture_output=True, text=True, check=True)
        return done.stdout.strip()

    try:
        return {"commit": git("rev-parse", "HEAD"), "dirty": bool(git("status", "--porcelain"))}
    except (OSError, subprocess.CalledProcessError):
        return {"commit": None, "dirty": None}


def library_versions(  ## As versões que o modelo salvo exige que sejam as mesmas ao carregar.
) -> dict[str, str]:
    return {"python": platform.python_version(), **{name: version(name) for name in LIBRARIES}}


def prepare_run_directory(  ## Cria a pasta do run. Se ela existe, só apaga o que é de um run; o resto, recusa.
    directory: Path,
) -> None:
    if directory.exists():
        strangers = sorted(
            path.name
            for path in directory.iterdir()
            if path.name not in {*RUN_FILES, "manifest.json", *RUN_FOLDERS, *PI_FILES}
        )
        if strangers:
            raise FileExistsError(f"{directory} tem o que não é de um run: {strangers}")
        shutil.rmtree(directory)
    directory.mkdir(parents=True)


def label_codes(  ## O código de cada rótulo é a posição dele em `classes_`, a mesma das colunas de `proba`.
    pipeline: Pipeline,
) -> dict[str, int]:
    if tuple(pipeline.classes_) != CLASSES:
        raise ValueError(f"classes inesperadas: {list(pipeline.classes_)}")
    return CODES


def export_config(  ## Grava os arquivos de uma configuração e o `config_manifest.json` com o sha256 de cada um.
    directory: Path,
    pipeline: Pipeline,
    X_test: pd.DataFrame,
    y_test: pd.Series,
    test_index: np.ndarray,
    y_pred_validation: np.ndarray,
    info: dict,
) -> dict:
    directory.mkdir(parents=True)
    features = list(pipeline.feature_names_in_)
    X_test = X_test[features]
    codes = label_codes(pipeline)

    def as_codes(labels) -> np.ndarray:
        return pd.Series(np.asarray(labels)).map(codes).to_numpy(dtype="int8")

    arrays = {
        "X_test.npy": np.ascontiguousarray(X_test.to_numpy(dtype="float64")),
        "y_test.npy": as_codes(y_test),
        "test_index.npy": np.asarray(test_index),
        "y_pred_expected.npy": as_codes(pipeline.predict(X_test)),
        "proba_expected.npy": pipeline.predict_proba(X_test),
        "y_pred_validation.npy": as_codes(y_pred_validation),
    }
    for name, array in arrays.items():
        np.save(directory / name, array)
    joblib.dump(pipeline, directory / "pipeline.joblib")
    X_test.assign(label=y_test).to_csv(directory / "test_raw.csv", index_label="row")
    manifest = {
        **info,
        "features": features,
        "classes": list(CLASSES),
        "model_size_bytes": (directory / "pipeline.joblib").stat().st_size,
        "files": {path.name: sha256_of(path) for path in sorted(directory.iterdir())},
    }
    (directory / "config_manifest.json").write_text(json.dumps(manifest, indent=2))
    return manifest


def write_run_files(  ## As tabelas do run, e o que a comparação entre configurações na validação precisa.
    directory: Path,
    grid: GridResult,
    validation: HeldoutResult,
    test: HeldoutResult,
    y_validation: pd.Series,
    groups_validation: pd.Series,
) -> None:
    grid.table.to_csv(directory / "grid.csv", index=False)
    validation.table.to_csv(directory / "validation.csv", index=False)
    test.table.to_csv(directory / "test.csv", index=False)
    np.save(directory / "y_validation.npy", y_validation.map(CODES).to_numpy(dtype="int8"))
    np.save(directory / "groups_validation.npy", pd.factorize(groups_validation)[0])


def config_info(  ## O que o `config_manifest.json` diz da configuração, além dos arquivos.
    key: tuple[str, str],
    grid: GridResult,
    validation: HeldoutResult,
    test: HeldoutResult,
    *,
    n_test: int,
) -> dict:
    tuned = grid.table.set_index(KEY_COLUMNS).loc[key]
    return {
        "selector": key[0],
        "model": key[1],
        "best_params": json.loads(tuned["best_params"]),
        "cv_mcc": float(tuned["cv_mcc"]),
        "validation_mcc": float(validation.table.set_index(KEY_COLUMNS).loc[key, "mcc"]),
        "test_mcc": float(test.table.set_index(KEY_COLUMNS).loc[key, "mcc"]),
        "n_test": n_test,
    }


def run_manifest(  ## O `manifest.json`: de onde o run veio e o sha256 de tudo o que ele guarda.
    directory: Path,
    config: RunConfig,
    selection: FeatureSelection,
    groups: pd.Series,
    split: SplitIndices,
    configs: dict[str, str],
    data_path: Path,
) -> dict:
    parts = {"tune": split.tune, "validation": split.validation, "test": split.test}
    return {
        "run_name": config.run_name,
        "config": asdict(config),
        **git_state(),
        "data_sha256": sha256_of(data_path),
        "split_strategy": SPLIT_STRATEGY,
        "k_low_variance": selection.k,
        "parts": {
            name: {
                "rows": len(rows),
                "flows": int(groups.iloc[rows].nunique()),
                "n_eff": kish_neff(groups.iloc[rows]),
            }
            for name, rows in parts.items()
        },
        "features_by_selector": selection.features,
        "versions": library_versions(),
        "platform": platform.platform(),
        "files": {name: sha256_of(directory / name) for name in RUN_FILES},
        "configs": configs,
    }


def export_run(  ## Grava `outputs/<run_name>/`: as tabelas, uma pasta por configuração e o `manifest.json`.
    grid: GridResult,
    validation: HeldoutResult,
    test: HeldoutResult,
    X: pd.DataFrame,
    y: pd.Series,
    groups: pd.Series,
    split: SplitIndices,
    selection: FeatureSelection,
    config: RunConfig,
    *,
    output_dir: Path | None = None,
    data_path: Path = RAW_DATA_PATH,
) -> Path:
    directory = config.output_dir if output_dir is None else Path(output_dir)
    prepare_run_directory(directory)
    y_validation, groups_validation = y.iloc[split.validation], groups.iloc[split.validation]
    write_run_files(directory, grid, validation, test, y_validation, groups_validation)
    X_test, y_test = X.iloc[split.test], y.iloc[split.test]
    configs = {}
    for key, pipeline in grid.pipelines.items():
        config_dir = directory / "configs" / "__".join(key)
        info = config_info(key, grid, validation, test, n_test=len(split.test))
        fields = selection.features[key[0]]
        y_pred_validation = validation.y_pred[key]
        export_config(
            config_dir, pipeline, X_test[fields], y_test, split.test, y_pred_validation, info
        )
        configs[config_dir.name] = sha256_of(config_dir / "config_manifest.json")
    manifest = run_manifest(directory, config, selection, groups, split, configs, data_path)
    (directory / "manifest.json").write_text(json.dumps(manifest, indent=2))
    return directory


def _mismatch(directory: Path, path: Path, expected: str) -> str | None:
    name = path.relative_to(directory)
    if not path.exists():
        return f"{name}: ausente"
    if sha256_of(path) != expected:
        return f"{name}: sha256 diferente do manifesto"
    return None


def verify_run(  ## Os problemas entre os arquivos e os hashes do manifesto; lista vazia = tudo confere.
    directory: Path,
) -> list[str]:
    manifest = json.loads((directory / "manifest.json").read_text())
    expected = {directory / name: digest for name, digest in manifest["files"].items()}
    problems = []
    for name, digest in manifest["configs"].items():
        config_dir = directory / "configs" / name
        problem = _mismatch(directory, config_dir / "config_manifest.json", digest)
        if problem:
            problems.append(problem)
            continue
        files = json.loads((config_dir / "config_manifest.json").read_text())["files"]
        expected |= {config_dir / file: file_digest for file, file_digest in files.items()}
    problems += [_mismatch(directory, path, digest) for path, digest in expected.items()]
    return [problem for problem in problems if problem]


def check_parity(  ## Recarrega o Pipeline e compara com as predições gravadas; lista vazia = idênticas.
    config_dir: Path,
) -> list[str]:
    manifest = json.loads((config_dir / "config_manifest.json").read_text())
    pipeline = joblib.load(config_dir / "pipeline.joblib")
    X = pd.DataFrame(np.load(config_dir / "X_test.npy"), columns=manifest["features"])
    labels = pipeline.predict(X)
    codes = pd.Series(labels).map(label_codes(pipeline)).to_numpy(dtype="int8")
    problems = []
    if not np.array_equal(codes, np.load(config_dir / "y_pred_expected.npy")):
        problems.append("y_pred_expected.npy: as predições mudaram")
    if not np.array_equal(pipeline.predict_proba(X), np.load(config_dir / "proba_expected.npy")):
        problems.append("proba_expected.npy: as probabilidades mudaram")
    return problems


def unfitted_pipeline(  ## Uma cópia sem ajuste do Pipeline gravado: a mesma estrutura e os mesmos hiperparâmetros.
    run_dir: Path, selector: str, model: str
) -> Pipeline:
    return clone(joblib.load(run_dir / "configs" / f"{selector}__{model}" / "pipeline.joblib"))


def load_predictions(  ## As predições gravadas de cada configuração, como rótulos (`y_pred_validation.npy` por padrão).
    run_dir: Path, file: str = "y_pred_validation.npy"
) -> dict[tuple[str, str], np.ndarray]:
    labels = np.array(CLASSES)
    predictions = {}
    for config_dir in sorted((run_dir / "configs").iterdir()):
        selector, model = config_dir.name.split("__")
        predictions[(selector, model)] = labels[np.load(config_dir / file)]
    return predictions
