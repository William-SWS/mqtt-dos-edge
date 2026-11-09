import inspect
import json
from pathlib import Path
import warnings

from fastapi.testclient import TestClient
import joblib
import numpy as np
import pytest
from sklearn import config_context
from sklearn.ensemble import RandomForestClassifier

from conftest import write_run
from edge_bench.api import (
    StartupError,
    create_app,
    read_governor,
    read_irq_affinity,
    to_codes,
)
from edge_bench.bundle import MANIFEST, build_bundle
from edge_bench.model import load_pipeline

MODEL = "LowVariance__DecisionTree"


@pytest.fixture
def client(bundle_dir):
    return TestClient(create_app(bundle_dir, MODEL))


def rows_of(bundle_dir):  ## As linhas de teste do bundle e as predições que o treino esperava.
    config = bundle_dir / "configs" / MODEL
    return np.load(config / "X_test.npy"), np.load(config / "y_pred_expected.npy")


def post_rows(  ## O corpo binário: float64, ordem C, com a forma nos cabeçalhos.
    client, X, path="/predict"
):
    body = np.ascontiguousarray(X, dtype="<f8").tobytes()
    return client.post(
        path, content=body, headers={"X-Rows": str(len(X)), "X-Cols": str(X.shape[1])}
    )


def bundle_with(  ## Um bundle novo, construído a partir de uma configuração com defeito.
    tmp_path, **options
):
    build_bundle(write_run(tmp_path, (MODEL,), **options), tmp_path / "bundle")
    return tmp_path / "bundle"


def edit_manifest(  ## Troca um campo do manifesto; o manifesto não é protegido por hash.
    bundle_dir, change
):
    manifest = json.loads((bundle_dir / MANIFEST).read_text())
    change(manifest)
    (bundle_dir / MANIFEST).write_text(json.dumps(manifest))


def test_health_names_the_model(client):
    assert client.get("/health").json() == {"status": "ok", "model_id": MODEL}


def test_predict_matches_expected(client, bundle_dir):
    X, expected = rows_of(bundle_dir)

    whole = np.frombuffer(post_rows(client, X).content, dtype="int8")
    singles = [
        np.frombuffer(post_rows(client, X[i : i + 1]).content, dtype="int8")[0] for i in range(30)
    ]

    assert np.array_equal(whole, expected)
    assert np.array_equal(singles, expected[:30])


def test_predict_rejects_a_body_that_does_not_match_the_headers(client, bundle_dir):
    X, _ = rows_of(bundle_dir)

    short = client.post(
        "/predict", content=X[:3].tobytes(), headers={"X-Rows": "4", "X-Cols": "4"}
    )
    wide = client.post("/predict", content=X[:3].tobytes(), headers={"X-Rows": "3", "X-Cols": "5"})

    assert short.status_code == 400 and "bytes" in short.json()["detail"]
    assert wide.status_code == 400 and "colunas" in wide.json()["detail"]


def route_function(client, path):  ## A função que atende a rota `path`.
    routes = {
        route.path: route.endpoint for route in client.app.routes if hasattr(route, "endpoint")
    }
    return routes[path]


def test_predict_endpoint_is_sync(client):
    assert not inspect.iscoroutinefunction(route_function(client, "/predict"))


def test_startup_rejects_a_changed_file(bundle_dir):
    file = bundle_dir / "configs" / MODEL / "pipeline.joblib"
    file.write_bytes(file.read_bytes() + b"\0")

    with pytest.raises(StartupError, match="pipeline.joblib: sha256 diferente"):
        create_app(bundle_dir, MODEL)


@pytest.mark.parametrize("library", ["scikit-learn", "numpy"])
def test_startup_rejects_a_different_library_version(bundle_dir, library):
    edit_manifest(bundle_dir, lambda manifest: manifest["versions"].update({library: "0.0.1"}))

    with pytest.raises(StartupError, match=f"{library} .* instalado, mas o treino usou 0.0.1"):
        create_app(bundle_dir, MODEL)


def test_startup_rejects_features_that_differ_from_the_manifest(tmp_path):
    bundle = bundle_with(tmp_path, manifest_features=["gap", "size", "qos", "kalive"])

    with pytest.raises(StartupError, match="diferem das do manifesto"):
        create_app(bundle, MODEL)


def test_startup_rejects_predictions_that_differ_from_the_expected(tmp_path):
    bundle = bundle_with(tmp_path, corrupt_expected=True)

    with pytest.raises(StartupError, match="diferem das esperadas"):
        create_app(bundle, MODEL)


def test_startup_rejects_a_model_that_is_not_in_the_bundle(bundle_dir):
    with pytest.raises(StartupError, match="fora do bundle"):
        create_app(bundle_dir, "ANOVA__SVM")


def test_assume_finite_keeps_nan_handling(client, bundle_dir):
    X, expected = rows_of(bundle_dir)
    assert np.isnan(X).any()
    pipeline = load_pipeline(bundle_dir / "configs" / MODEL)
    with config_context(assume_finite=False):
        strict = to_codes(pipeline.predict(X), ["DoS", "normal"])

    served = np.frombuffer(post_rows(client, X).content, dtype="int8")

    assert np.array_equal(strict, served)
    assert np.array_equal(served, expected)


def test_no_feature_name_warning_per_request(client, bundle_dir):
    X, _ = rows_of(bundle_dir)
    raw = joblib.load(bundle_dir / "configs" / MODEL / "pipeline.joblib")
    with warnings.catch_warnings(record=True) as control:
        warnings.simplefilter("always")
        raw.predict(X[:2])

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        for _ in range(3):
            assert post_rows(client, X[:2]).status_code == 200

    assert any("valid feature names" in str(warning.message) for warning in control)
    assert not [warning for warning in caught if "feature names" in str(warning.message)]


def test_run_meta_fields(client, bundle_dir):
    meta = client.get("/meta").json()

    expected = {
        "model_id", "selector", "model", "k", "files_sha256", "manifest_sha256", "run_name",
        "commit", "data_sha256", "versions", "threadpool_info", "gpu_backend", "n_support",
        "kernel", "machine", "cpu_governor", "irq_affinity",
    }  # fmt: skip
    assert expected <= set(meta)
    assert meta["model_id"] == MODEL
    assert meta["gpu_backend"] == "none"
    assert (
        meta["versions"]["scikit-learn"]
        == json.loads((bundle_dir / MANIFEST).read_text())["versions"]["scikit-learn"]
    )


def simulated_platform(  ## Um /sys e um /proc de mentira, com uma placa de rede e um USB.
    root: Path,
):
    for cpu, governor in (("cpu0", "performance"), ("cpu1", "ondemand")):
        file = root / "sys/devices/system/cpu" / cpu / "cpufreq/scaling_governor"
        file.parent.mkdir(parents=True)
        file.write_text(governor + "\n")
    (root / "proc/irq/35").mkdir(parents=True)
    (root / "proc/irq/35/smp_affinity_list").write_text("3\n")
    (root / "proc/interrupts").write_text(
        "           CPU0       CPU1\n"
        " 35:       1234        567     GICv2  93 Level     eth0\n"
        " 36:          1          0     GICv2  94 Level     xhci_hcd\n"
        "LOC:        999        888   Local timer interrupts\n"
    )
    return root / "sys", root / "proc"


def test_meta_reports_governor_and_irq_affinity(bundle_dir, tmp_path):
    sys_root, proc_root = simulated_platform(tmp_path / "fake")
    app = create_app(bundle_dir, MODEL, sys_root=sys_root, proc_root=proc_root)

    meta = TestClient(app).get("/meta").json()

    assert meta["cpu_governor"] == {"cpu0": "performance", "cpu1": "ondemand"}
    assert meta["irq_affinity"] == {"eth0": {"35": "3"}}


def test_the_platform_readers_return_empty_when_the_files_do_not_exist(tmp_path):
    assert read_governor(tmp_path) == {}
    assert read_irq_affinity(tmp_path) == {}


def test_ping_does_not_touch_model(client, bundle_dir):
    X, _ = rows_of(bundle_dir)

    def forbidden(rows):
        raise AssertionError("o /ping chamou o modelo")

    client.app.state.predict = forbidden
    response = post_rows(client, X[:7], "/ping")

    assert response.status_code == 200
    assert response.content == bytes(7)


def fastest(  ## O menor tempo de algumas chamadas, para tirar o ruído.
    client, path, parameter, value, repeats=3
):
    times = [
        client.get(path, params={parameter: value}).json()["elapsed_ns"] for _ in range(repeats)
    ]
    return min(times)


def test_canaries_scale_with_size(client):
    assert fastest(client, "/canary/cpu", "iterations", 400_000) > 3 * fastest(
        client, "/canary/cpu", "iterations", 50_000
    )
    assert fastest(client, "/canary/mem", "passes", 40) > 3 * fastest(
        client, "/canary/mem", "passes", 5
    )


def test_json_and_binary_agree(client, bundle_dir):
    X, expected = rows_of(bundle_dir)
    rows = np.where(np.isnan(X), None, X).tolist()

    binary = np.frombuffer(post_rows(client, X).content, dtype="int8")
    served = client.post("/predict-json", json=rows)

    assert served.status_code == 200
    assert None in rows[np.isnan(X).any(axis=1).argmax()]
    assert np.array_equal(served.json(), binary)
    assert np.array_equal(binary, expected)


def test_json_rejects_rows_with_the_wrong_number_of_values(client):
    assert client.post("/predict-json", json=[[1.0, 2.0]]).status_code == 400
    assert client.post("/predict-json", json=[[1.0, 2.0, 3.0, 4.0], [1.0]]).status_code == 400


def test_other_model_loads_too(tmp_path):
    forest = RandomForestClassifier(n_estimators=5, random_state=0)
    build_bundle(write_run(tmp_path, ("A__Forest",), model=forest), tmp_path / "bundle")

    app = create_app(tmp_path / "bundle", "A__Forest")

    assert TestClient(app).get("/health").json()["model_id"] == "A__Forest"


def test_the_other_endpoints_that_receive_a_body_are_sync_too(client):
    for path in ("/ping", "/predict-json"):
        assert not inspect.iscoroutinefunction(route_function(client, path)), path
