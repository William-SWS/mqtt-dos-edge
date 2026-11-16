## Cliente de carga da latência via HTTP em loopback: um pedido por vez (laço fechado), conexão persistente, em loopback.

import argparse
import http.client
import json
from pathlib import Path
import sys
import time

import numpy as np

OCTET = {"Content-Type": "application/octet-stream"}
JSON = {"Content-Type": "application/json"}


def sysfs(  ## Lê um arquivo do sysfs; vazio se a máquina não o expõe.
    path: str,
) -> str:
    try:
        return Path(path).read_text().strip()
    except OSError:
        return ""


def environment() -> dict:  ## Temperatura (m°C), governor e frequência (kHz); lidos antes e depois, nunca durante.
    cpu = "/sys/devices/system/cpu/cpu0/cpufreq/"
    return {
        "temp_mC": sysfs("/sys/class/thermal/thermal_zone0/temp"),
        "governor": sysfs(cpu + "scaling_governor"),
        "freq_kHz": sysfs(cpu + "scaling_cur_freq"),
    }


def connect(  ## Abre a conexão e espera o /health responder (o serviço confere o bundle ao subir).
    port: int, timeout_s: float = 180
) -> http.client.HTTPConnection:
    deadline = time.monotonic() + timeout_s
    while True:
        conn = http.client.HTTPConnection("127.0.0.1", port, timeout=120)
        try:
            conn.request("GET", "/health")
            response = conn.getresponse()
            response.read()
            if response.status == 200:
                return conn
        except OSError:
            pass
        conn.close()
        if time.monotonic() > deadline:
            sys.exit("o serviço não respondeu a tempo")
        time.sleep(1)


def call(  ## Um pedido; devolve a duração (ns, do envio até o corpo lido) e o corpo. Aborta se o status não for 200.
    conn: http.client.HTTPConnection, method: str, path: str, body, headers: dict
) -> tuple[int, bytes]:
    start = time.perf_counter_ns()
    conn.request(method, path, body=body, headers=headers)
    response = conn.getresponse()
    data = response.read()
    elapsed = time.perf_counter_ns() - start
    if response.status != 200:
        sys.exit(f"{method} {path}: status {response.status}: {data[:200]!r}")
    return elapsed, data


def run(  ## Aquece e mede; devolve as durações (ns) e os corpos das respostas medidas.
    conn: http.client.HTTPConnection, method: str, path: str, requests: list, warmup: int
) -> tuple[np.ndarray, list[bytes]]:
    results = [call(conn, method, path, body, headers) for body, headers in requests]
    measured = results[warmup:]
    return np.array([r[0] for r in measured], dtype="int64"), [r[1] for r in measured]


def main() -> None:  ## Mede /ping, /predict e /predict-json com B = 1 e os dois canários, e grava durações e resumo.
    parser = argparse.ArgumentParser()
    parser.add_argument("--port", type=int, default=8768)
    parser.add_argument("--bundle", required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--rep", type=int, required=True)
    parser.add_argument("--n-calls", type=int, default=2000)
    parser.add_argument("--warmup", type=int, default=200)
    parser.add_argument("--canary-calls", type=int, default=100)
    args = parser.parse_args()

    config = Path(args.bundle) / "configs" / args.model
    X = np.load(config / "X_test.npy").astype("<f8")
    expected = np.load(config / "y_pred_expected.npy")
    out = Path(args.out) / args.model
    out.mkdir(parents=True, exist_ok=True)
    summary_file = out / f"rep{args.rep:02d}.json"
    if summary_file.exists():
        sys.exit(f"{summary_file} já existe; use outra pasta ou outra repetição")

    total = args.warmup + args.n_calls
    rows = np.arange(total) % len(X)
    cols = {"X-Rows": "1", "X-Cols": str(X.shape[1])}
    binary = [(X[i : i + 1].tobytes(), {**OCTET, **cols}) for i in rows]
    as_json = [
        (json.dumps([[None if v != v else v for v in X[i].tolist()]]), JSON) for i in rows
    ]
    canary = [(None, {})] * (args.canary_calls + 10)

    conn = connect(args.port)
    meta = json.loads(call(conn, "GET", "/meta", None, {})[1])
    threads = sorted({p["num_threads"] for p in meta["threadpool_info"]})
    if threads != [1]:
        sys.exit(f"o /meta mostra threads {threads}; esperado só 1 (variáveis *_NUM_THREADS)")

    env_before = environment()
    plan = [
        ("canary_cpu_before", "GET", "/canary/cpu", canary, 10),
        ("canary_mem_before", "GET", "/canary/mem", canary, 10),
        ("ping", "POST", "/ping", binary, args.warmup),
        ("predict", "POST", "/predict", binary, args.warmup),
        ("predict_json", "POST", "/predict-json", as_json, args.warmup),
        ("canary_cpu_after", "GET", "/canary/cpu", canary, 10),
        ("canary_mem_after", "GET", "/canary/mem", canary, 10),
    ]
    endpoints = {}
    for name, method, path, requests, warmup in plan:
        durations, bodies = run(conn, method, path, requests, warmup)
        if name == "predict":
            got = np.frombuffer(b"".join(bodies), dtype="int8")
            if not np.array_equal(got, expected[rows[warmup:]]):
                sys.exit("as predições do /predict diferem das esperadas pelo treino")
        np.save(out / f"{name}_rep{args.rep:02d}.npy", durations)
        p50, p95, p99 = np.percentile(durations / 1e6, [50, 95, 99])
        endpoints[name] = {"n": len(durations), "p50_ms": p50, "p95_ms": p95, "p99_ms": p99}
        print(f"{args.model} rep{args.rep} {name}: p50 {p50:.2f} p95 {p95:.2f} p99 {p99:.2f} ms")

    with open(summary_file, "x") as file:
        json.dump(
            {
                "model": args.model,
                "rep": args.rep,
                "n_calls": args.n_calls,
                "warmup": args.warmup,
                "threads": threads,
                "versions": meta["versions"],
                "cpu_governor": meta["cpu_governor"],
                "environment_before": env_before,
                "environment_after": environment(),
                "endpoints": endpoints,
            },
            file,
            indent=1,
        )


if __name__ == "__main__":
    main()
