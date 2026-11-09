## O serviço de inferência do dispositivo: confere o bundle ao subir e prediz sobre um corpo binário.

from functools import cache
import json
import os
from pathlib import Path
import platform
import re
import time
from typing import Annotated

from fastapi import Depends, FastAPI, Header, HTTPException, Request, Response
import numpy as np
import sklearn
from sklearn.pipeline import Pipeline
from threadpoolctl import threadpool_info

from edge_bench.bundle import manifest_digest, verify_bundle
from edge_bench.model import load_pipeline, make_predict, read_manifest
from edge_bench.profile import find_n_support

OCTET_STREAM = "application/octet-stream"
CHECKED_VERSIONS = {"scikit-learn": sklearn.__version__, "numpy": np.__version__}
NETWORK_DEVICE = re.compile(r"^(eth|en|wl)\w*$")
CACHE_LINE = 64
CANARY_MIB = 16


def to_codes(  ## O código de cada rótulo: a posição dele em `classes`, a mesma do `y_pred_expected.npy`.
    labels: np.ndarray, classes: list[str]
) -> np.ndarray:
    return (np.asarray(labels)[:, None] == np.array(classes)).argmax(axis=1).astype("int8")


def decode(  ## Do corpo binário para a matriz: float64 little-endian, ordem C, sem copiar.
    body: bytes, rows: int, cols: int, n_features: int
) -> np.ndarray:
    if cols != n_features:
        raise HTTPException(400, f"X-Cols é {cols}, mas o modelo tem {n_features} colunas")
    if len(body) != rows * cols * 8:
        raise HTTPException(
            400, f"o corpo tem {len(body)} bytes; X-Rows × X-Cols pedem {rows * cols * 8}"
        )
    return np.frombuffer(body, dtype="<f8").reshape(rows, cols)


async def read_body(  ## Lê o corpo da requisição; é a única parte assíncrona, e os endpoints seguem síncronos.
    request: Request,
) -> bytes:
    return await request.body()


class StartupError(RuntimeError):  ## O motivo pelo qual o serviço se recusa a subir.
    pass


def read_governor(  ## O governor de cada CPU, lido do sysfs; vazio se a máquina não expõe o cpufreq.
    sys_root: Path = Path("/sys"),
) -> dict[str, str]:
    files = sorted((sys_root / "devices/system/cpu").glob("cpu[0-9]*/cpufreq/scaling_governor"))
    return {file.parts[-3]: file.read_text().strip() for file in files}


def read_irq_affinity(  ## A afinidade (lista de CPUs) de cada IRQ das placas de rede, lida do /proc.
    proc_root: Path = Path("/proc"),
) -> dict[str, dict[str, str | None]]:
    try:
        lines = (proc_root / "interrupts").read_text().splitlines()[1:]
    except OSError:
        return {}
    affinity: dict[str, dict[str, str | None]] = {}
    for line in lines:
        fields = line.split()
        irq = fields[0].rstrip(":") if fields else ""
        if irq.isdigit() and NETWORK_DEVICE.match(fields[-1]):
            file = proc_root / "irq" / irq / "smp_affinity_list"
            affinity.setdefault(fields[-1], {})[irq] = (
                file.read_text().strip() if file.exists() else None
            )
    return affinity


def check_startup(  ## Confere hashes, versões, colunas e predições; só devolve o modelo se tudo bater.
    bundle_dir: Path, model_id: str
) -> tuple[Pipeline, dict, dict]:
    problems = verify_bundle(bundle_dir)
    if problems:
        raise StartupError(f"o bundle não confere com o manifesto: {problems}")
    bundle = json.loads((bundle_dir / "bundle_manifest.json").read_text())
    for library, installed in CHECKED_VERSIONS.items():
        expected = bundle["versions"][library]
        if installed != expected:
            raise StartupError(f"{library} {installed} instalado, mas o treino usou {expected}")
    if model_id not in bundle["configs"]:
        raise StartupError(f"modelo {model_id!r} fora do bundle: {sorted(bundle['configs'])}")
    config_dir = bundle_dir / "configs" / model_id
    try:
        pipeline = load_pipeline(config_dir)
    except ValueError as error:
        raise StartupError(str(error)) from error
    classes = read_manifest(config_dir)["classes"]
    labels = make_predict(pipeline)(np.load(config_dir / "X_test.npy"))
    if not np.array_equal(to_codes(labels, classes), np.load(config_dir / "y_pred_expected.npy")):
        raise StartupError("as predições sobre X_test.npy diferem das esperadas pelo treino")
    return pipeline, bundle, read_manifest(config_dir)


def run_meta(  ## Quem está rodando: modelo, hashes, versões, threads e os controles da plataforma.
    bundle_dir: Path, model_id: str, bundle: dict, pipeline, sys_root: Path, proc_root: Path
) -> dict:
    entry = bundle["configs"][model_id]
    return {
        "model_id": model_id,
        "selector": entry["selector"],
        "model": entry["model"],
        "k": entry["k"],
        "files_sha256": entry["files"],
        "manifest_sha256": manifest_digest(bundle_dir),
        "run_name": bundle["run_name"],
        "commit": bundle["commit"],
        "data_sha256": bundle["data_sha256"],
        "versions": {"python": platform.python_version(), **CHECKED_VERSIONS},
        "threadpool_info": threadpool_info(),
        "gpu_backend": "none",
        "n_support": find_n_support(pipeline),
        "kernel": platform.release(),
        "machine": platform.machine(),
        "cpu_governor": read_governor(sys_root),
        "irq_affinity": read_irq_affinity(proc_root),
    }


@cache
def canary_buffer(  ## O buffer do canário de memória, criado na primeira chamada para não pesar no PSS antes disso.
    mib: int,
) -> np.ndarray:
    return np.ones(mib * 2**20, dtype=np.uint8)


def cpu_canary(  ## Um laço de inteiros em Python puro: o tempo cresce com as iterações e não depende do modelo.
    iterations: int,
) -> int:
    total = 0
    for i in range(iterations):
        total = (total + i * i) % 1_000_003
    return total


def mem_canary(  ## Varre uma posição por linha de cache de um buffer maior que o L2: o tempo cresce com as passadas.
    buffer: np.ndarray, passes: int
) -> int:
    total = 0
    for _ in range(passes):
        total += int(buffer[::CACHE_LINE].sum(dtype=np.int64))
    return total


def create_app(  ## Confere o bundle e devolve o app; se algo não bater, a exceção sai daqui e o servidor nem sobe.
    bundle_dir: Path,
    model_id: str,
    *,
    sys_root: Path = Path("/sys"),
    proc_root: Path = Path("/proc"),
) -> FastAPI:
    bundle_dir = Path(bundle_dir)
    pipeline, bundle, config = check_startup(bundle_dir, model_id)
    classes, n_features = config["classes"], len(config["features"])
    app = FastAPI(title="edge-bench")
    app.state.predict = make_predict(pipeline)
    app.state.meta = run_meta(bundle_dir, model_id, bundle, pipeline, sys_root, proc_root)
    Body = Annotated[bytes, Depends(read_body)]
    Rows = Annotated[int, Header()]
    Cols = Annotated[int, Header()]

    def codes_response(codes: np.ndarray) -> Response:
        return Response(
            codes.tobytes(),
            media_type=OCTET_STREAM,
            headers={"X-Rows": str(len(codes))},
        )

    @app.get("/health")
    def health() -> dict:
        return {"status": "ok", "model_id": model_id}

    @app.get("/meta")
    def meta() -> dict:
        return app.state.meta

    @app.post("/predict")
    def predict(body: Body, x_rows: Rows, x_cols: Cols) -> Response:
        X = decode(body, x_rows, x_cols, n_features)
        return codes_response(to_codes(app.state.predict(X), classes))

    @app.post("/ping")
    def ping(body: Body, x_rows: Rows, x_cols: Cols) -> Response:
        X = decode(body, x_rows, x_cols, n_features)
        return codes_response(np.zeros(len(X), dtype="int8"))

    @app.post("/predict-json")
    def predict_json(rows: list[list[float | None]]) -> list[int]:
        try:
            X = np.array(rows, dtype="float64")
        except ValueError as error:
            raise HTTPException(400, f"linhas de tamanhos diferentes: {error}") from error
        if X.ndim != 2 or X.shape[1] != n_features:
            raise HTTPException(400, f"esperava linhas de {n_features} valores; veio {X.shape}")
        return to_codes(app.state.predict(X), classes).tolist()

    @app.get("/canary/cpu")
    def canary_cpu(iterations: int = 100_000) -> dict:
        start = time.perf_counter_ns()
        checksum = cpu_canary(iterations)
        return {
            "iterations": iterations,
            "elapsed_ns": time.perf_counter_ns() - start,
            "checksum": checksum,
        }

    @app.get("/canary/mem")
    def canary_mem(passes: int = 20) -> dict:
        buffer = canary_buffer(CANARY_MIB)
        start = time.perf_counter_ns()
        checksum = mem_canary(buffer, passes)
        return {
            "passes": passes,
            "elapsed_ns": time.perf_counter_ns() - start,
            "checksum": checksum,
        }

    return app


def app_from_env(  ## Para `uvicorn --factory`: o bundle e o modelo vêm das variáveis EDGE_BUNDLE e EDGE_MODEL.
) -> FastAPI:
    return create_app(Path(os.environ["EDGE_BUNDLE"]), os.environ["EDGE_MODEL"])
