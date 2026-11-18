## Rodada final sem estresse: latência em processo, latência via HTTP em loopback e memória, em processos novos, com o IC da latência por bootstrap em dois níveis.

import argparse
from collections.abc import Sequence
import csv
import http.client
import json
import os
from pathlib import Path
import subprocess
import sys
import time

import numpy as np
from threadpoolctl import threadpool_limits

from edge_bench.metrics import CgroupV2
from edge_bench.model import load_pipeline, make_predict
from edge_bench.profile import make_batches, null_model, read_memory, timed_calls
from edge_bench.validation import (
    LIMIT_PCT,
    MIB,
    SEED,
    STATS,
    Cell,
    check_platform,
    interval_report,
    load_cells,
    loop_args,
    read_samples,
    run_plan,
    short_name,
    sibling,
)

MODULE = "edge_bench.isolated_round"
CONFIGS = tuple(
    f"LowVariance__{model}"
    for model in (
        "DecisionTree",
        "LDA",
        "GradientBoosting",
        "GaussianNB",
        "QDA",
        "SVM",
        "RandomForest",
    )
)
PROCESSES, BLOCK = 6, 29
NULL = "modelo-nulo"
IN_PROCESS, HTTP, MEMORY = "latencia_em_processo", "latencia_http_loopback", "memoria"
DEFAULT_BUNDLE = Path("outputs/paper_protocol/pi/bundle")
DEFAULT_OUT = Path("outputs/device/rodada_final_sem_estresse")


def shuffled(  ## As células em ordem sorteada com a semente.
    cells: list[Cell], seed: int = SEED
) -> list[Cell]:
    return [cells[i] for i in np.random.default_rng(seed).permutation(len(cells))]


def label(  ## O rótulo de uma célula: parte, configuração e número do processo.
    part: str, config: str, process: int
) -> str:
    return f"{part}__{short_name(config)}__processo{process:02d}"


def plan_in_process(  ## R processos novos por configuração, cada um com `n_calls` chamadas de 1 linha, sem o medidor de memória.
    configs_dir: Path,
    configs: Sequence[str] = CONFIGS,
    *,
    processes: int = PROCESSES,
    n_calls: int = 10_000,
    warmup: int = 200,
    cpus: str | None = "2",
    seed: int = SEED,
) -> list[Cell]:
    cells = [
        Cell(label(IN_PROCESS, c, i), loop_args(configs_dir, c, 1, n_calls, warmup, 1), cpus=cpus)
        for c in configs
        for i in range(1, processes + 1)
    ]
    return shuffled(cells, seed)


def plan_http(  ## R processos novos por configuração, cada um com um servidor novo (núcleo do servidor) e o cliente (núcleo do cliente).
    bundle: Path,
    configs: Sequence[str] = CONFIGS,
    *,
    processes: int = PROCESSES,
    n_calls: int = 10_000,
    warmup: int = 200,
    server_cpu: str | None = "2",
    client_cpu: str | None = "3",
    port: int = 8768,
    seed: int = SEED,
) -> list[Cell]:
    cores = [("--server-cpu", server_cpu), ("--client-cpu", client_cpu)]
    pinning = [arg for flag, cpu in cores if cpu for arg in (flag, cpu)]
    cpus = f"{server_cpu},{client_cpu}" if server_cpu and client_cpu else None
    cells = [
        Cell(
            label(HTTP, c, i),
            [
                "http",
                "--bundle",
                str(bundle),
                "--model",
                c,
                "--n-calls",
                str(n_calls),
                "--warmup",
                str(warmup),
                "--port",
                str(port),
                *pinning,
            ],
            cpus=cpus,
            module=MODULE,
        )
        for c in configs
        for i in range(1, processes + 1)
    ]
    return shuffled(cells, seed)


def plan_memory(  ## R processos novos por configuração e do modelo nulo, com o medidor de memória ao lado só como conferência.
    configs_dir: Path,
    configs: Sequence[str] = CONFIGS,
    *,
    processes: int = PROCESSES,
    n_calls: int = 2000,
    warmup: int = 200,
    cpus: str | None = "2",
    seed: int = SEED,
) -> list[Cell]:
    common = ["--n-calls", str(n_calls), "--warmup", str(warmup)]
    targets = [(c, ["--config-dir", str(configs_dir / c)]) for c in configs]
    targets.append((NULL, ["--config-dir", str(configs_dir / configs[0]), "--null"]))
    cells = [
        Cell(
            label(MEMORY, name, i),
            ["memory", *args, *common],
            cpus=cpus,
            sampler=True,
            module=MODULE,
        )
        for name, args in targets
        for i in range(1, processes + 1)
    ]
    return shuffled(cells, seed)


def wait_for_health(  ## Espera o `/health` do servidor responder (ele confere o bundle ao subir); falha se o servidor morrer ou o prazo acabar.
    port: int, server: subprocess.Popen, timeout_s: float = 300
) -> http.client.HTTPConnection:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        if server.poll() is not None:
            raise RuntimeError(f"o servidor saiu com {server.returncode} antes de responder")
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
        time.sleep(0.5)
    raise RuntimeError("o servidor não respondeu a tempo")


def start_server(  ## Sobe um servidor novo (1 worker, no núcleo pedido) com o bundle e o modelo dados.
    bundle: Path, model: str, port: int, server_cpu: str | None
) -> subprocess.Popen:
    taskset = ["taskset", "-c", server_cpu] if server_cpu else []
    return subprocess.Popen(
        [
            *taskset, sys.executable, "-m", "uvicorn", "--factory", "edge_bench.api:app_from_env",
            "--workers", "1", "--host", "127.0.0.1", "--port", str(port), "--log-level", "warning",
        ],
        env=os.environ | {"EDGE_BUNDLE": str(bundle), "EDGE_MODEL": model},
    )  # fmt: skip


def stop_server(  ## Derruba o servidor com SIGTERM e, se ele não sair em 30 s, com SIGKILL.
    server: subprocess.Popen,
) -> None:
    server.terminate()
    try:
        server.wait(30)
    except subprocess.TimeoutExpired:
        server.kill()
        server.wait()


def connect_and_check(  ## Espera o servidor, lê o `/meta` e confere que todos os conjuntos de threads têm 1 thread.
    port: int, server: subprocess.Popen
) -> tuple[http.client.HTTPConnection, dict, list[int]]:
    conn = wait_for_health(port, server)
    conn.request("GET", "/meta")
    meta = json.loads(conn.getresponse().read())
    threads = sorted({pool["num_threads"] for pool in meta["threadpool_info"]})
    if threads not in ([], [1]):
        raise RuntimeError(f"o /meta mostra threads {threads}; esperado só 1")
    return conn, meta, threads


def http_latency(  ## Sobe um servidor novo, mede `/predict` com 1 linha por chamada (um pedido por vez, conexão persistente) e confere as predições.
    bundle: Path,
    model: str,
    n_calls: int,
    warmup: int,
    port: int,
    server_cpu: str | None,
    client_cpu: str | None,
) -> tuple[np.ndarray, dict]:
    config = bundle / "configs" / model
    X = np.load(config / "X_test.npy").astype("<f8")
    expected = np.load(config / "y_pred_expected.npy")
    rows = np.arange(warmup + n_calls) % len(X)
    bodies = [X[i : i + 1].tobytes() for i in rows]
    headers = {
        "Content-Type": "application/octet-stream",
        "X-Rows": "1",
        "X-Cols": str(X.shape[1]),
    }
    server = start_server(bundle, model, port, server_cpu)
    if client_cpu:
        os.sched_setaffinity(0, {int(client_cpu)})
    try:
        conn, meta, threads = connect_and_check(port, server)
        durations = np.empty(len(bodies), dtype="int64")
        answers, statuses = [], set()
        for i, body in enumerate(bodies):
            start = time.perf_counter_ns()
            conn.request("POST", "/predict", body=body, headers=headers)
            response = conn.getresponse()
            data = response.read()
            durations[i] = time.perf_counter_ns() - start
            statuses.add(response.status)
            answers.append(data)
        conn.close()
    finally:
        stop_server(server)
    if statuses != {200}:
        raise RuntimeError(f"/predict respondeu com status {sorted(statuses)}")
    got = np.frombuffer(b"".join(answers[warmup:]), dtype="int8")
    if not np.array_equal(got, expected[rows[warmup:]]):
        raise RuntimeError("as predições do /predict diferem das esperadas pelo treino")
    return durations[warmup:][None, :], {
        "threads": threads,
        "versions": meta["versions"],
        "cpu_governor": meta.get("cpu_governor"),
    }


def memory_footprint(  ## Carrega, aquece, zera o pico pelo mesmo descritor, faz as chamadas e lê o pico, o PSS e o USS.
    config_dir: Path, null: bool, n_calls: int, warmup: int
) -> dict:
    X = np.load(config_dir / "X_test.npy")
    cgroup = CgroupV2()
    with threadpool_limits(1):
        predict = make_predict(null_model(X.shape[1]) if null else load_pipeline(config_dir))
        for batch in make_batches(X, 1, warmup):
            predict(batch)
        reset = cgroup.reset_peak()
        started = time.monotonic_ns()
        timed_calls(predict, make_batches(X, 1, n_calls))
        finished = time.monotonic_ns()
        peak = cgroup.read_peak()
        memory = read_memory()
    cgroup.close()
    return {"reset_ok": reset, "peak_b": peak, "t0_ns": started, "t1_ns": finished, **memory}


def child_main(  ## O ponto de entrada do filho de uma célula: mede e grava `<prefixo>.npy` (se houver durações) e `<prefixo>.result.json`.
    args: argparse.Namespace,
) -> None:
    prefix = Path(args.out)
    prefix.parent.mkdir(parents=True, exist_ok=True)
    if args.kind == "http":
        durations, result = http_latency(
            Path(args.bundle),
            args.model,
            args.n_calls,
            args.warmup,
            args.port,
            args.server_cpu,
            args.client_cpu,
        )
        np.save(sibling(prefix, ".npy"), durations)
    else:
        result = memory_footprint(Path(args.config_dir), args.null, args.n_calls, args.warmup)
    result["pid"] = os.getpid()
    sibling(prefix, ".result.json").write_text(json.dumps(result, indent=1))


def by_process(  ## As células válidas de uma parte, como (configuração, processo, registro), em ordem de rótulo.
    directory: Path, part: str
) -> list[tuple[str, str, dict]]:
    cells = load_cells(directory / part, f"{part}__")
    return [(*name.split("__")[1:], cell) for name, cell in sorted(cells.items())]


def analyze_latency(  ## Por configuração, o IC95% de p50, p95, p99 e média (no p95, a união com o IC-t) e a conferência da meia-largura do p95; e uma linha por processo.
    directory: Path,
    part: str,
    block: int = BLOCK,
    n_boot: int = 2000,
    limit_pct: float = LIMIT_PCT,
) -> tuple[list[dict], list[dict]]:
    rows: dict[str, list[np.ndarray]] = {}
    processes = []
    for config, process, cell in by_process(directory, part):
        durations = cell["durations_us"][0]
        rows.setdefault(config, []).append(durations)
        p50, p95, p99 = np.percentile(durations, [50, 95, 99])
        processes.append(
            {
                "configuracao": config,
                "processo": process,
                "chamadas": len(durations),
                "p50_us": p50,
                "p95_us": p95,
                "p99_us": p99,
                "media_us": durations.mean(),
                "temperatura_antes_c": cell["before"]["temp_c"],
                "temperatura_depois_c": cell["after"]["temp_c"],
                "throttled_depois": cell["after"]["throttled"],
                "segundos": cell["seconds"],
            }
        )
    configs = []
    for config, reps in rows.items():
        if len(reps) < 2:
            continue
        report = interval_report(np.array(reps), block, n_boot)
        line = {
            "configuracao": config,
            "processos": len(reps),
            "chamadas_por_processo": len(reps[0]),
            "bloco": block,
        }
        for stat in STATS:
            line[f"{stat}_us"] = report["estimativa"][stat]
            line[f"{stat}_ic95_inferior_us"] = report["inf"][stat]
            line[f"{stat}_ic95_superior_us"] = report["sup"][stat]
            line[f"{stat}_meia_largura_pct"] = report["meia_largura_pct"][stat]
        line["limite_meia_largura_p95_pct"] = limit_pct
        line["p95_dentro_do_limite"] = report["meia_largura_pct"]["p95"] <= limit_pct
        configs.append(line)
    return configs, processes


def sampled_maximum(  ## O maior `cg_mem_current_b` amostrado pelo medidor dentro da janela das chamadas, e quantas amostras caíram nela.
    directory: Path, name: str, result: dict
) -> tuple[int | None, int]:
    resources = sibling(directory / name, ".resources.ndjson")
    if not resources.exists():
        return None, 0
    inside = [
        s["cg_mem_current_b"]
        for s in read_samples(resources)
        if result["t0_ns"] <= s["t_ns"] <= result["t1_ns"] and s["cg_mem_current_b"] is not None
    ]
    return max(inside, default=None), len(inside)


def analyze_memory(  ## Por processo, PSS, USS, pico do contador e máximo amostrado, com o ΔPSS e o Δpico contra a mediana do modelo nulo; por configuração, mediana e amplitude entre processos.
    directory: Path,
) -> tuple[list[dict], list[dict]]:
    processes = []
    for config, process, cell in by_process(directory, MEMORY):
        result = cell["result"]
        name = f"{MEMORY}__{config}__{process}"
        sampled, samples = sampled_maximum(directory / MEMORY, name, result)
        processes.append(
            {
                "configuracao": config,
                "processo": process,
                "pss_mib": result["pss_b"] / MIB,
                "uss_mib": result["uss_b"] / MIB,
                "maxrss_mib": result["maxrss_b"] / MIB,
                "pico_contador_mib": None if result["peak_b"] is None else result["peak_b"] / MIB,
                "pico_zerado": result["reset_ok"],
                "maximo_amostrado_mib": None if sampled is None else sampled / MIB,
                "amostras_na_janela": samples,
                "temperatura_depois_c": cell["after"]["temp_c"],
            }
        )
    null = [p for p in processes if p["configuracao"] == NULL]
    null_pss = float(np.median([p["pss_mib"] for p in null])) if null else None
    null_peaks = [p["pico_contador_mib"] for p in null if p["pico_contador_mib"] is not None]
    null_peak = float(np.median(null_peaks)) if null_peaks else None
    for p in processes:
        p["delta_pss_mib"] = None if null_pss is None else p["pss_mib"] - null_pss
        peak = p["pico_contador_mib"]
        p["delta_pico_mib"] = None if null_peak is None or peak is None else peak - null_peak
        sampled = p["maximo_amostrado_mib"]
        p["lacuna_pico_amostrado_pct"] = (
            None if peak is None or sampled is None else 100 * (peak - sampled) / peak
        )
    configs = []
    for config in dict.fromkeys(p["configuracao"] for p in processes):
        group = [p for p in processes if p["configuracao"] == config]
        line = {"configuracao": config, "processos": len(group)}
        for key in ("pss_mib", "delta_pss_mib", "pico_contador_mib", "delta_pico_mib"):
            values = [p[key] for p in group if p[key] is not None]
            line[f"{key}_mediana"] = float(np.median(values)) if values else None
            line[f"{key}_amplitude"] = float(np.ptp(values)) if values else None
        gaps = [p["lacuna_pico_amostrado_pct"] for p in group]
        line["maior_lacuna_pico_amostrado_pct"] = max(
            (g for g in gaps if g is not None), default=None
        )
        configs.append(line)
    return configs, processes


def write_csv(  ## Grava as linhas num CSV com todas as colunas que aparecem, na ordem em que aparecem (vazio onde a linha não tem a coluna); não grava nada se não há linhas.
    path: Path, rows: list[dict]
) -> None:
    if not rows:
        return
    columns = list(dict.fromkeys(key for row in rows for key in row))
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)


def analyze(  ## Analisa as três partes que existirem em `directory`, grava os CSVs por configuração e por processo e o `resumo.json`, e devolve o resumo.
    directory: Path, block: int = BLOCK, n_boot: int = 2000
) -> dict:
    directory = Path(directory)
    summary = {}
    for part in (IN_PROCESS, HTTP, MEMORY):
        if not (directory / part).is_dir():
            continue
        if part == MEMORY:
            configs, processes = analyze_memory(directory)
        else:
            configs, processes = analyze_latency(directory, part, block, n_boot)
        write_csv(directory / f"{part}_por_configuracao.csv", configs)
        write_csv(directory / f"{part}_por_processo.csv", processes)
        summary[part] = {"por_configuracao": configs, "por_processo": processes}
    (directory / "resumo.json").write_text(json.dumps(summary, indent=1))
    return summary


def summary_lines(  ## Uma linha legível por configuração e parte.
    summary: dict,
) -> list[str]:
    lines = []
    for part in (IN_PROCESS, HTTP):
        for r in summary.get(part, {}).get("por_configuracao", []):
            inside = "dentro" if r["p95_dentro_do_limite"] else "FORA"
            lines.append(
                f"{part} | {r['configuracao']} | R = {r['processos']} | p95 {r['p95_us']:.1f} µs"
                f" [{r['p95_ic95_inferior_us']:.1f}; {r['p95_ic95_superior_us']:.1f}]"
                f" | meia-largura {r['p95_meia_largura_pct']:.2f}% ({inside} de"
                f" {r['limite_meia_largura_p95_pct']:.1f}%)"
            )
    for r in summary.get(MEMORY, {}).get("por_configuracao", []):
        delta = r["delta_pss_mib_mediana"]
        lines.append(
            f"{MEMORY} | {r['configuracao']} | R = {r['processos']}"
            f" | ΔPSS {'?' if delta is None else f'{delta:.2f}'} MiB"
            f" (amplitude {r['pss_mib_amplitude']:.2f}) | pico {r['pico_contador_mib_mediana']:.2f} MiB"
        )
    return lines


def build_parser(  ## O parser de `python -m edge_bench.isolated_round`.
) -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="python -m edge_bench.isolated_round")
    sub = parser.add_subparsers(dest="command", required=True)
    calls = {"latencia-em-processo": 10_000, "latencia-http-loopback": 10_000, "memoria": 2000}
    for name, n_calls in calls.items():
        run = sub.add_parser(name)
        run.add_argument("--bundle", type=Path, default=DEFAULT_BUNDLE)
        run.add_argument("--out", type=Path, default=DEFAULT_OUT)
        run.add_argument("--config", action="append", help="repetível; padrão: as 7 LowVariance")
        run.add_argument("--processes", type=int, default=PROCESSES)
        run.add_argument("--n-calls", type=int, default=n_calls)
        run.add_argument("--warmup", type=int, default=200)
        run.add_argument("--worker-cpus", default="2", help="núcleo do worker ou do servidor")
        run.add_argument(
            "--no-scope", action="store_true", help="sem systemd-run (só fora do rasp)"
        )
        run.add_argument("--skip-platform-check", action="store_true")
        run.add_argument("--no-analyze", action="store_true", help="só mede; `analyze` no PC")
    sub.choices["latencia-http-loopback"].add_argument("--client-cpu", default="3")
    sub.choices["latencia-http-loopback"].add_argument("--port", type=int, default=8768)
    sub.choices["memoria"].add_argument("--sampler-cpu", default="1")
    sub.choices["memoria"].add_argument("--interval", type=float, default=1.0)
    analysis = sub.add_parser("analyze")
    analysis.add_argument("--out", type=Path, default=DEFAULT_OUT)
    analysis.add_argument("--block", type=int, default=BLOCK)
    analysis.add_argument("--n-boot", type=int, default=2000)
    child = sub.add_parser("child")
    child.add_argument("kind", choices=["http", "memory"])
    child.add_argument("--out", type=Path, required=True)
    child.add_argument("--bundle")
    child.add_argument("--model")
    child.add_argument("--config-dir")
    child.add_argument("--null", action="store_true")
    child.add_argument("--n-calls", type=int, default=10_000)
    child.add_argument("--warmup", type=int, default=200)
    child.add_argument("--port", type=int, default=8768)
    child.add_argument("--server-cpu")
    child.add_argument("--client-cpu")
    return parser


def main(  ## `python -m edge_bench.isolated_round <parte>|analyze`: mede uma parte no rasp ou analisa no PC; `child` é o filho de uma célula.
    argv: list[str] | None = None,
) -> None:
    args = build_parser().parse_args(argv)
    if args.command == "child":
        child_main(args)
        return
    if args.command == "analyze":
        summary = analyze(args.out, args.block, args.n_boot)
    else:
        if not args.skip_platform_check:
            check_platform()
        configs = args.config or CONFIGS
        common = {"processes": args.processes, "n_calls": args.n_calls, "warmup": args.warmup}
        configs_dir = args.bundle / "configs"
        options = {"scope": not args.no_scope, "sampler_cpu": None}
        if args.command == "latencia-em-processo":
            part = IN_PROCESS
            cells = plan_in_process(configs_dir, configs, cpus=args.worker_cpus, **common)
        elif args.command == "latencia-http-loopback":
            part = HTTP
            cells = plan_http(
                args.bundle,
                configs,
                server_cpu=args.worker_cpus,
                client_cpu=args.client_cpu,
                port=args.port,
                **common,
            )
        else:
            part = MEMORY
            cells = plan_memory(configs_dir, configs, cpus=args.worker_cpus, **common)
            options |= {"sampler_cpu": args.sampler_cpu, "interval_s": args.interval}
        run_plan(cells, args.out / part, **options)
        if args.no_analyze:
            return
        summary = analyze(args.out)
    for line in summary_lines(summary):
        print(line)


if __name__ == "__main__":
    main()
