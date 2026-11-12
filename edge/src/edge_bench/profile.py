## Mede uma configuração num processo novo, com as threads fixadas em uma, e devolve os números num dicionário.

import argparse
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from datetime import datetime
import json
import multiprocessing
import os
from pathlib import Path
import platform
import resource
import time

import numpy as np
import sklearn
from sklearn.dummy import DummyClassifier
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from threadpoolctl import threadpool_info, threadpool_limits

from edge_bench.model import load_pipeline, make_predict, read_manifest, single_job

THREAD_VARIABLES = (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "BLIS_NUM_THREADS",
)
SMAPS_ROLLUP = Path("/proc/self/smaps_rollup")
THERMAL_ZONE = Path("/sys/class/thermal/thermal_zone0/temp")
CPUFREQ = Path("/sys/devices/system/cpu/cpu0/cpufreq")


def parse_smaps_rollup(  ## Os campos "Nome: N kB" do smaps_rollup, em bytes.
    text: str,
) -> dict[str, int]:
    fields = {}
    for line in text.splitlines():
        name, _, rest = line.partition(":")
        parts = rest.split()
        if len(parts) == 2 and parts[1] == "kB":
            fields[name] = int(parts[0]) * 1024
    return fields


def read_memory(  ## O pico (`maxrss_b`), o PSS e o USS do próprio processo, em bytes.
    smaps: Path = SMAPS_ROLLUP,
) -> dict[str, int]:
    fields = parse_smaps_rollup(smaps.read_text())
    return {
        "maxrss_b": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024,
        "pss_b": fields["Pss"],
        "uss_b": fields["Private_Clean"] + fields["Private_Dirty"],
    }


def make_batches(  ## `n_calls` lotes de `batch_size` linhas, como visões do array, andando pelas linhas.
    X: np.ndarray, batch_size: int, n_calls: int
) -> list[np.ndarray]:
    if batch_size > len(X):
        raise ValueError(f"lote de {batch_size} linhas, mas só há {len(X)}")
    starts = (np.arange(n_calls) * batch_size) % (len(X) - batch_size + 1)
    return [X[start : start + batch_size] for start in starts]


def timed_calls(  ## Cronometra cada chamada e a CPU do laço todo; nada além disso roda entre os relógios.
    predict: Callable[[np.ndarray], np.ndarray], batches: list[np.ndarray]
) -> tuple[np.ndarray, int]:
    durations = np.empty(len(batches), dtype="int64")
    cpu_start = time.thread_time_ns()
    for i, batch in enumerate(batches):
        start = time.perf_counter_ns()
        predict(batch)
        durations[i] = time.perf_counter_ns() - start
    return durations, time.thread_time_ns() - cpu_start


def summarize(  ## Os percentis da latência e a CPU por registro de um laço.
    durations: np.ndarray, cpu_ns: int, batch_size: int
) -> dict[str, int | float]:
    p50, p95, p99 = np.percentile(durations, [50, 95, 99])
    return {
        "p50_ns": int(p50),
        "p95_ns": int(p95),
        "p99_ns": int(p99),
        "cpu_ns_per_record": cpu_ns / (len(durations) * batch_size),
    }


def save_durations(  ## Grava a duração de cada chamada, na ordem em que ocorreram: um arquivo por B e por repetição.
    durations: dict[str, np.ndarray], target: Path, repetition: int
) -> list[Path]:
    target.mkdir(parents=True, exist_ok=True)
    paths = []
    for batch_size, values in durations.items():
        path = target / f"latency_B{batch_size}_rep{repetition:02d}.npy"
        np.save(path, values)
        paths.append(path)
    return paths


def find_n_support(  ## O total de vetores de suporte, se houver um SVM dentro do modelo; senão, `None`.
    obj, _seen: set[int] | None = None
) -> int | None:
    seen = set() if _seen is None else _seen
    if id(obj) in seen:
        return None
    seen.add(id(obj))
    if hasattr(obj, "n_support_"):
        return int(np.sum(obj.n_support_))
    if isinstance(obj, list | tuple):
        children = obj
    elif hasattr(obj, "__dict__"):
        children = list(vars(obj).values())
    else:
        return None
    for child in children:
        found = find_n_support(child, seen)
        if found is not None:
            return found
    return None


def null_model(  ## O worker sem modelo: o mesmo imputador de todas as configurações e um estimador que devolve sempre a mesma classe.
    n_features: int,
) -> Pipeline:
    steps = [
        ("impute", SimpleImputer(strategy="constant", fill_value=0, add_indicator=True)),
        ("model", DummyClassifier(strategy="constant", constant=0)),
    ]
    return Pipeline(steps).fit(np.zeros((2, n_features)), np.array([0, 1]))


def measure(  ## Roda dentro do filho: carrega, aquece, cronometra cada B e só então lê a memória.
    config_dir: Path, null: bool, batch_sizes: tuple[int, ...], n_calls: int, warmup: int
) -> dict:
    manifest = read_manifest(config_dir)
    X = np.load(config_dir / "X_test.npy")
    by_batch, raw_durations = {}, {}
    with threadpool_limits(1):
        model = null_model(X.shape[1]) if null else load_pipeline(config_dir)
        predict = make_predict(model)
        for batch_size in batch_sizes:
            for batch in make_batches(X, batch_size, warmup):
                predict(batch)
            durations, cpu_ns = timed_calls(predict, make_batches(X, batch_size, n_calls))
            by_batch[str(batch_size)] = summarize(durations, cpu_ns, batch_size)
            raw_durations[str(batch_size)] = durations
        threads = threadpool_info()
    return {
        "status": "ok",
        "config": config_dir.name,
        "selector": manifest["selector"],
        "model": manifest["model"],
        "null_model": null,
        "pid": os.getpid(),
        "ppid": os.getppid(),
        "by_batch": by_batch,
        "durations_ns": raw_durations,
        **read_memory(),
        "threadpool_info": threads,
        "thread_variables": {name: os.environ.get(name) for name in THREAD_VARIABLES},
        "n_jobs": {} if null else single_job(model),
        "gpu_backend": "none",
        "n_support": None if null else find_n_support(model),
        "n_calls": n_calls,
        "warmup": warmup,
        "versions": {
            "python": platform.python_version(),
            "numpy": np.__version__,
            "scikit-learn": sklearn.__version__,
        },
    }


def child_main(  ## O ponto de entrada do filho: mede e devolve o dicionário pelo cano.
    sender, config_dir: Path, null: bool, batch_sizes: tuple[int, ...], n_calls: int, warmup: int
) -> None:
    sender.send(measure(config_dir, null, batch_sizes, n_calls, warmup))
    sender.close()


@contextmanager
def single_thread_environment(  ## Fixa as variáveis de threads enquanto o filho nasce e as devolve ao pai.
) -> Iterator[None]:
    before = {name: os.environ.get(name) for name in THREAD_VARIABLES}
    os.environ.update(dict.fromkeys(THREAD_VARIABLES, "1"))
    try:
        yield
    finally:
        for name, value in before.items():
            if value is None:
                os.environ.pop(name, None)
            else:
                os.environ[name] = value


def spawn_measurement(  ## Cria o filho com `spawn`, espera a resposta até o prazo e traduz a morte do filho em status.
    config_dir: Path,
    *,
    null: bool,
    batch_sizes: tuple[int, ...],
    n_calls: int,
    warmup: int,
    timeout_s: float,
) -> dict:
    context = multiprocessing.get_context("spawn")
    receiver, sender = context.Pipe(duplex=False)
    args = (sender, config_dir, null, batch_sizes, n_calls, warmup)
    child = context.Process(target=child_main, args=args)
    with single_thread_environment():
        child.start()
    sender.close()
    result = {"status": "timeout", "config": config_dir.name, "null_model": null}
    try:
        if receiver.poll(timeout_s):
            try:
                result = receiver.recv()
            except EOFError:
                child.join()
                result = {
                    "status": "crashed",
                    "config": config_dir.name,
                    "null_model": null,
                    "exitcode": child.exitcode,
                }
    finally:
        child.kill()
        child.join()
        receiver.close()
    return result | {"start_method": "spawn"}


def profile_config(  ## Mede uma configuração (ou o modelo nulo) em `repeats` processos novos; o ΔPSS é o PSS dela menos o do nulo.
    config_dir: Path,
    *,
    null_model: bool = False,
    batch_sizes: tuple[int, ...] = (1, 1024),
    n_calls: int = 2000,
    warmup: int = 200,
    timeout_s: float = 600,
    repeats: int = 1,
    durations_dir: Path | None = None,
) -> dict:
    if repeats < 1:
        raise ValueError(f"repeats deve ser pelo menos 1, mas veio {repeats}")
    config_dir = Path(config_dir)
    options = {
        "batch_sizes": tuple(batch_sizes),
        "n_calls": n_calls,
        "warmup": warmup,
        "timeout_s": timeout_s,
    }
    measurements = []
    for repetition in range(repeats):
        one = spawn_measurement(config_dir, null=null_model, **options)
        if one["status"] != "ok":
            return one
        durations = one.pop("durations_ns", {})
        if durations_dir is not None and not null_model:
            save_durations(durations, Path(durations_dir) / config_dir.name, repetition)
        measurements.append(one)
    measured = measurements[0] | {
        "repeats": repeats,
        "repetitions": [one["by_batch"] for one in measurements],
    }
    if null_model:
        return measured | {"model_size_disk_b": 0, "delta_pss_b": 0, "measurements": measurements}
    baseline = spawn_measurement(config_dir, null=True, **options)
    if baseline["status"] != "ok":
        return baseline
    baseline.pop("durations_ns", None)
    return measured | {
        "model_size_disk_b": (config_dir / "pipeline.joblib").stat().st_size,
        "null_pss_b": baseline["pss_b"],
        "delta_pss_b": measured["pss_b"] - baseline["pss_b"],
        "measurements": [
            one | {"delta_pss_b": one["pss_b"] - baseline["pss_b"]} for one in measurements
        ],
        "null_measurement": baseline,
    }


def read_environment(  ## A temperatura do chip, o governor e a frequência da CPU neste instante; `None` onde o sistema não expõe o arquivo.
    thermal: Path = THERMAL_ZONE, cpufreq: Path = CPUFREQ
) -> dict:
    def read(path: Path) -> str | None:
        try:
            return path.read_text().strip()
        except OSError:
            return None

    temp, freq = read(thermal), read(cpufreq / "scaling_cur_freq")
    return {
        "temp_c": None if temp is None else int(temp) / 1000,
        "governor": read(cpufreq / "scaling_governor"),
        "freq_khz": None if freq is None else int(freq),
    }


def summary_line(  ## Uma linha legível por configuração: arquivo, memória e a latência de cada B.
    result: dict,
) -> str:
    if result["status"] != "ok":
        return f"{result['config']}: {result['status']}"
    batches = " | ".join(
        f"B={size}: p95 {values['p95_ns'] / 1e3:.1f} µs"
        for size, values in result["by_batch"].items()
    )
    return (
        f"{result['config']} | disco {result['model_size_disk_b'] / 1024:.1f} KiB"
        f" | PSS {result['pss_b'] / 2**20:.1f} MiB | ΔPSS {result['delta_pss_b'] / 2**20:.2f} MiB"
        f" | {batches}"
    )


def main(  ## `python -m edge_bench.profile CONFIG_DIR...`: mede cada configuração e imprime uma linha por uma.
    argv: list[str] | None = None,
) -> None:
    parser = argparse.ArgumentParser(prog="python -m edge_bench.profile")
    parser.add_argument("config_dirs", nargs="+", type=Path)
    parser.add_argument("--n-calls", type=int, default=2000)
    parser.add_argument("--warmup", type=int, default=200)
    parser.add_argument("--batch-sizes", type=int, nargs="+", default=[1, 1024])
    parser.add_argument("--repeats", type=int, default=1)
    parser.add_argument("--durations-dir", type=Path, default=None)
    parser.add_argument("--json-out", type=Path, default=None)
    args = parser.parse_args(argv)
    if args.json_out is not None:
        if args.json_out.exists():
            parser.error(f"{args.json_out} já existe; use outro nome para não sobrescrever")
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
    for config_dir in args.config_dirs:
        before = read_environment()
        result = profile_config(
            config_dir,
            batch_sizes=tuple(args.batch_sizes),
            n_calls=args.n_calls,
            warmup=args.warmup,
            repeats=args.repeats,
            durations_dir=args.durations_dir,
        )
        after = read_environment()
        print(summary_line(result), flush=True)
        if args.json_out is not None:
            record = result | {
                "environment_before": before,
                "environment_after": after,
                "finished_at": datetime.now().astimezone().isoformat(timespec="seconds"),
            }
            with args.json_out.open("a", encoding="utf-8") as file:
                file.write(json.dumps(record) + "\n")


if __name__ == "__main__":
    main()
