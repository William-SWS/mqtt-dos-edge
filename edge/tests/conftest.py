import hashlib
import json
from pathlib import Path
import platform

import joblib
import numpy as np
import pytest
import sklearn
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeClassifier

from edge_bench.bundle import build_bundle

FEATURES = ["size", "gap", "qos", "kalive"]
CLASSES = ["DoS", "normal"]


def sha256_of(path: Path) -> str:  ## O sha256 do conteúdo de um arquivo.
    return hashlib.sha256(path.read_bytes()).hexdigest()


def make_data(  ## Linhas sintéticas com ausentes e o rótulo como código (0 = DoS, 1 = normal).
    rows: int = 1200, seed: int = 0
) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(rows, len(FEATURES)))
    y = (X[:, 0] + 0.5 * X[:, 1] > 0).astype("int8")
    X[rng.random(X.shape) < 0.1] = np.nan
    return X, y


def write_config(  ## Grava uma configuração no formato que o treino exporta e devolve o manifesto.
    directory: Path,
    *,
    model=None,
    manifest_features: list[str] | None = None,
    corrupt_expected: bool = False,
) -> dict:
    directory.mkdir(parents=True)
    X, y = make_data()
    if model is None:
        model = DecisionTreeClassifier(max_depth=4, random_state=0)
    pipeline = Pipeline(
        [
            ("impute", SimpleImputer(strategy="constant", fill_value=0, add_indicator=True)),
            ("model", model),
        ]
    )
    pipeline.fit(X, np.array(CLASSES)[y])
    expected = pipeline.predict(X)
    names = np.array(FEATURES, dtype=object)  # como no ajuste com um DataFrame
    pipeline.steps[0][1].feature_names_in_ = names
    codes = np.where(expected == "DoS", 0, 1).astype("int8")
    if corrupt_expected:
        codes[0] = 1 - codes[0]
    np.save(directory / "X_test.npy", np.ascontiguousarray(X))
    np.save(directory / "y_test.npy", y)
    np.save(directory / "y_pred_expected.npy", codes)
    joblib.dump(pipeline, directory / "pipeline.joblib")
    manifest = {
        "selector": "LowVariance",
        "model": type(model).__name__,
        "features": manifest_features or FEATURES,
        "classes": CLASSES,
        "model_size_bytes": (directory / "pipeline.joblib").stat().st_size,
    }
    manifest["files"] = {path.name: sha256_of(path) for path in sorted(directory.iterdir())}
    (directory / "config_manifest.json").write_text(json.dumps(manifest, indent=2))
    return manifest


@pytest.fixture
def config_dir(tmp_path: Path) -> Path:
    write_config(tmp_path / "configs" / "LowVariance__DecisionTree")
    return tmp_path / "configs" / "LowVariance__DecisionTree"


def write_run(  ## Uma pasta de run com `manifest.json`, `selection_for_pi.json` e as configurações em `pi/configs/`.
    root: Path, configs: tuple[str, ...] = ("LowVariance__DecisionTree",), **options
) -> Path:
    run_dir = root / "run"
    for config in configs:
        write_config(run_dir / "pi" / "configs" / config, **options)
    selection = [
        {
            "config": config,
            "selector": "LowVariance",
            "model": "DecisionTree",
            "k": 4,
            "reason": "chosen_by_rule",
            "anchor": False,
            "finalist": True,
        }
        for config in configs
    ]
    (run_dir / "selection_for_pi.json").write_text(
        json.dumps({"run_name": "run", "configs": selection})
    )
    versions = {
        "python": platform.python_version(),
        "numpy": np.__version__,
        "scikit-learn": sklearn.__version__,
    }
    manifest = {
        "run_name": "run",
        "commit": "abc123",
        "data_sha256": "0" * 64,
        "versions": versions,
    }
    (run_dir / "manifest.json").write_text(json.dumps(manifest))
    return run_dir


@pytest.fixture
def run_dir(tmp_path: Path) -> Path:
    return write_run(tmp_path, ("LowVariance__DecisionTree", "MutualInformation-k5__DecisionTree"))


@pytest.fixture
def bundle_dir(run_dir: Path, tmp_path: Path) -> Path:
    build_bundle(run_dir, tmp_path / "bundle")
    return tmp_path / "bundle"
