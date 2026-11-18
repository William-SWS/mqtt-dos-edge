## Validação do protocolo de medição no dispositivo: planos dos experimentos, execução em processos novos, regras de decisão e calibração do intervalo de confiança.

import argparse
from collections.abc import Callable, Sequence
import csv
import itertools
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import time
from typing import NamedTuple

import numpy as np
from scipy import stats
from threadpoolctl import threadpool_info, threadpool_limits

from edge_bench.metrics import CgroupV2, platform_meta, read_governor, read_sensors
from edge_bench.model import load_pipeline, make_predict
from edge_bench.profile import THREAD_VARIABLES, make_batches, timed_calls

SEED = 42
MIB = 2**20
STATS = ("p50", "p95", "p99", "media")
BLOCK_GRID = (10, 25, 50, 100, 200)
R_SIZES = (3, 4, 5, 6, 8, 10)
SAME_PROCESS_TOLERANCE = 0.05
OBSERVER_RELATIVE, OBSERVER_FLOOR_US = 0.02, 5.0
SAMPLED_PEAK_TOLERANCE, SAMPLED_PEAK_MIN_SAMPLES = 0.05, 30
SVM_THREADS_TOLERANCE = 0.05
LIMIT_PCT = 1.0
PEAK_RESET_ALLOCATION, PEAK_RESET_SECOND_ALLOCATION, PEAK_RESET_NOISE = (
    100 * MIB,
    30 * MIB,
    8 * MIB,
)
DEFAULT_CONFIGS = Path("outputs/paper_protocol/pi/configs")
DEFAULT_OUT = Path("outputs/device/validation")
TREE, FOREST, SVM = "LowVariance__DecisionTree", "LowVariance__RandomForest", "LowVariance__SVM"
NOT_A_CELL = {"ordem.json", "plataforma.json", "resumo.json"}


def autocorrelation(  ## A autocorrelação de `x` do lag 0 até `max_lag`, por FFT.
    x: np.ndarray, max_lag: int
) -> np.ndarray:
    x = np.asarray(x, dtype=float) - np.mean(x)
    spectrum = np.fft.rfft(x, 2 * len(x))
    acf = np.fft.irfft(spectrum * np.conj(spectrum))[: max_lag + 1]
    return acf / acf[0]


def acf_summary(  ## A autocorrelação média dos processos: lag 1, o bloco da regra do primeiro lag abaixo de 2/√n, o tempo integrado e o n efetivo.
    reps: np.ndarray,
) -> dict:
    n = reps.shape[1]
    cap = max(10, n // 10)
    mean = np.mean([autocorrelation(rep, cap) for rep in reps], axis=0)
    threshold = 2 / np.sqrt(n)
    cut = next((k for k in range(1, len(mean)) if mean[k] < threshold), len(mean) - 1)
    tau = 1 + 2 * float(mean[1:cut].sum())
    lags = {str(k): float(mean[k]) for k in (1, 2, 5, 10, 25, 50, 100, 200) if k < len(mean)}
    return {
        "lag1": float(mean[1]),
        "l_acf": int(min(max(cut, 10), cap)),
        "tau": tau,
        "n_efetivo": float(n / tau),
        "limiar": float(threshold),
        "por_lag": lags,
    }


def bootstrap_stats(  ## O bootstrap de dois níveis (processos; blocos circulares de chamadas) de p50, p95, p99 e média do conjunto de todos os processos.
    reps: np.ndarray, block: int, n_boot: int, seed: int = SEED
) -> np.ndarray:
    rng = np.random.default_rng(seed)
    count, n = reps.shape
    blocks = -(-n // block)
    offsets = np.arange(block)
    out = np.empty((n_boot, len(STATS)))
    for i in range(n_boot):
        who = rng.integers(0, count, count)
        start = rng.integers(0, n, (count, blocks))
        pos = ((start[:, :, None] + offsets) % n).reshape(count, blocks * block)[:, :n]
        sample = reps[who[:, None], pos]
        out[i, :3] = np.percentile(sample, [50, 95, 99])
        out[i, 3] = sample.mean()
    return out


def t_interval(  ## O IC-t de 95% da média dos valores (um por processo).
    values: Sequence[float],
) -> tuple[float, float]:
    v = np.asarray(values, dtype=float)
    half = stats.t.ppf(0.975, len(v) - 1) * v.std(ddof=1) / np.sqrt(len(v))
    return float(v.mean() - half), float(v.mean() + half)


def interval_report(  ## Estimativa, IC95% e meia-largura (em % da estimativa) de cada estatística; no p95, a união do bootstrap com o IC-t dos p95 por processo.
    reps: np.ndarray, block: int, n_boot: int = 2000, seed: int = SEED
) -> dict:
    estimate = np.array([*np.percentile(reps, [50, 95, 99]), reps.mean()])
    low, high = np.percentile(bootstrap_stats(reps, block, n_boot, seed), [2.5, 97.5], axis=0)
    t_low, t_high = t_interval(np.percentile(reps, 95, axis=1))
    low[1], high[1] = min(low[1], t_low), max(high[1], t_high)
    half = 100 * (high - low) / 2 / estimate
    return {
        "bloco": block,
        "estimativa": dict(zip(STATS, map(float, estimate), strict=True)),
        "inf": dict(zip(STATS, map(float, low), strict=True)),
        "sup": dict(zip(STATS, map(float, high), strict=True)),
        "meia_largura_pct": dict(zip(STATS, map(float, half), strict=True)),
    }


def calibrate(  ## Escolhe o bloco e o R mínimo para que a meia-largura do IC95% do p95 caiba no limite (em %); `reps` é processos × chamadas, em µs.
    reps: np.ndarray,
    *,
    limit_pct: float = LIMIT_PCT,
    grid: Sequence[int] = BLOCK_GRID,
    sizes: Sequence[int] = R_SIZES,
    n_boot: int = 2000,
    n_boot_subset: int = 200,
    max_subsets: int = 100,
    seed: int = SEED,
) -> dict:
    reps = np.asarray(reps, dtype=float)
    count, n = reps.shape
    acf = acf_summary(reps)
    by_block = {b: interval_report(reps, b, n_boot, seed) for b in grid if b <= n}
    half = {b: report["meia_largura_pct"]["p95"] for b, report in by_block.items()}
    ordered = sorted(half)
    steady = next(
        (
            b
            for b, after in itertools.pairwise(ordered)
            if abs(half[b] - half[after]) < 0.1 * half[after]
        ),
        ordered[-1],
    )
    used = max(steady, acf["l_acf"])
    if used not in by_block:
        by_block[used] = interval_report(reps, used, n_boot, seed)
    rng = np.random.default_rng(seed)
    by_r = []
    for size in (s for s in sizes if s <= count):
        if math.comb(count, size) <= max_subsets:
            subsets = list(itertools.combinations(range(count), size))
        else:
            subsets = [tuple(rng.choice(count, size, replace=False)) for _ in range(max_subsets)]
        widths = [
            interval_report(reps[list(s)], used, n_boot_subset, seed)["meia_largura_pct"]["p95"]
            for s in subsets
        ]
        by_r.append(
            {
                "R": size,
                "subconjuntos": len(subsets),
                "meia_largura_media_pct": float(np.mean(widths)),
                "meia_largura_max_pct": float(np.max(widths)),
            }
        )
    r_min = next((row["R"] for row in by_r if row["meia_largura_media_pct"] <= limit_pct), None)
    return {
        "R": count,
        "n": n,
        "limite_pct": limit_pct,
        "acf": acf,
        "bloco_estavel": steady,
        "bloco_usado": used,
        "por_bloco": {str(b): report for b, report in sorted(by_block.items())},
        "por_R": by_r,
        "R_minimo": r_min,
        "atinge_limite": r_min is not None,
    }


def decide_same_vs_new_process(  ## Mesmo processo × processo novo: o p95 por laço no mesmo processo contra o p95 por processo novo; acima da tolerância, o processo novo é obrigatório.
    same_p95: Sequence[float], new_p95: Sequence[float], tolerance: float = SAME_PROCESS_TOLERANCE
) -> dict:
    same, new = float(np.median(same_p95)), float(np.median(new_p95))
    difference = (same - new) / new
    return {
        "mesmo_us": same,
        "novo_us": new,
        "diferenca_relativa": difference,
        "obrigatorio": abs(difference) > tolerance,
    }


def decide_observer_cost(  ## Custo do medidor de memória: a diferença pareada do p95 com e sem o amostrador (listas de durações em µs, bloco a bloco) contra máx(2%, 5 µs).
    with_us: Sequence[np.ndarray],
    without_us: Sequence[np.ndarray],
    n_boot: int = 2000,
    seed: int = SEED,
) -> dict:
    def paired(q: float) -> np.ndarray:
        return np.array(
            [
                np.percentile(a, q) - np.percentile(b, q)
                for a, b in zip(with_us, without_us, strict=True)
            ]
        )

    diffs = paired(95)
    base = float(np.median([np.percentile(b, 95) for b in without_us]))
    limit = max(OBSERVER_RELATIVE * base, OBSERVER_FLOOR_US)
    rng = np.random.default_rng(seed)
    medians = [np.median(rng.choice(diffs, len(diffs))) for _ in range(n_boot)]
    low, high = np.percentile(medians, [2.5, 97.5])
    delta = float(np.median(diffs))
    verdict = "separar" if delta > limit else "fundir" if high <= limit else "inconclusivo"
    return {
        "p95_sem_us": base,
        "delta_us": delta,
        "ic_inf_us": float(low),
        "ic_sup_us": float(high),
        "limite_us": limit,
        "delta_p50_us": float(np.median(paired(50))),
        "delta_p99_us": float(np.median(paired(99))),
        "blocos": len(diffs),
        "veredito": verdict,
    }


def decide_sampled_vs_counter_peak(  ## Pico amostrado × contador: a lacuna entre o pico do contador e o maior valor amostrado na janela da rajada, em cada processo; acima de 5% só contadores valem.
    runs: Sequence[dict],
) -> dict:
    valid = [r for r in runs if r["amostras"] >= SAMPLED_PEAK_MIN_SAMPLES]
    for r in valid:
        r["lacuna"] = (r["pico_b"] - r["maximo_amostrado_b"]) / r["pico_b"]
    worst = max((r["lacuna"] for r in valid), default=None)
    if worst is None:
        verdict = "invalida"
    else:
        verdict = "so_contadores" if worst > SAMPLED_PEAK_TOLERANCE else "amostra_vale"
    return {
        "processos": list(runs),
        "validos": len(valid),
        "maior_lacuna": worst,
        "veredito": verdict,
    }


def decide_peak_reset(  ## Zerar o contador de pico: o reset do `memory.peak` pelo mesmo descritor com 100 MiB alocados; falha se o pico continuar sombreado.
    r: dict,
) -> dict:
    if not r.get("resettable"):
        return {"checks": {}, "passou": False, "motivo": "o kernel não aceita zerar o pico"}
    checks = {
        "conta_a_alocacao": r["p1_b"] >= r["r0_b"] + 0.95 * PEAK_RESET_ALLOCATION,
        "reset_zera": r["p2_b"] <= r["c2_b"] + PEAK_RESET_NOISE,
        "queda_do_pico": r["p1_b"] - r["p2_b"] >= 0.9 * PEAK_RESET_ALLOCATION,
        "conta_de_novo": r["p3_b"] >= r["p2_b"] + 0.9 * PEAK_RESET_SECOND_ALLOCATION,
        "nao_sombreado": r["p3_b"] <= r["p1_b"] - PEAK_RESET_ALLOCATION / 2,
    }
    return {"checks": checks, "passou": all(checks.values()), "motivo": ""}


def decide_svm_threads(  ## SVM com 1 × 4 threads: a diferença do p50 do SVM com 4 e com 1 thread, por tamanho de lote; acima de 5% em algum, ele entra no subexperimento de threads.
    p50: dict[tuple[int, int], Sequence[float]], p95: dict[tuple[int, int], Sequence[float]]
) -> dict:
    rows = {}
    for batch in sorted({b for b, _ in p50}):
        one, four = p50.get((batch, 1)), p50.get((batch, 4))
        if not one or not four:
            continue
        difference_p50 = (float(np.median(four)) - float(np.median(one))) / float(np.median(one))
        difference_p95 = (
            float(np.median(p95[batch, 4])) - float(np.median(p95[batch, 1]))
        ) / float(np.median(p95[batch, 1]))
        rows[str(batch)] = {
            "p50_1_us": float(np.median(one)),
            "p50_4_us": float(np.median(four)),
            "diferenca_relativa_p50": difference_p50,
            "diferenca_relativa_p95": difference_p95,
            "processos": [len(one), len(four)],
        }
    entra = any(
        abs(row["diferenca_relativa_p50"]) > SVM_THREADS_TOLERANCE for row in rows.values()
    )
    return {"por_lote": rows, "entra_no_subexperimento": entra}


def threads_effective(  ## Se o `threadpool_info` confirma que o braço de `threads` threads usou mesmo esse número.
    info: list[dict], threads: int
) -> bool:
    if threads == 1:
        return all(pool["num_threads"] == 1 for pool in info)
    return any(pool["num_threads"] == threads for pool in info)


def throttled_status(  ## Se a célula vale: o `throttled` não mudou durante ela e nenhum bit de "agora" está ligado.
    before: str | None, after: str | None
) -> tuple[bool, str]:
    if before is None or after is None:
        return True, "sem leitura do throttled"
    if before != after:
        return False, f"throttled mudou de {before} para {after}"
    if int(after, 16) & 0xF:
        return False, f"throttled {after} com bits de agora ligados"
    return True, ""


class Cell(NamedTuple):  ## Uma célula planejada.
    label: str
    child: list[str]
    threads: int = 1
    cpus: str | None = None
    sampler: bool = False
    module: str = "edge_bench.validation"
    properties: tuple[str, ...] = ()


def short_name(  ## O nome de uma configuração sem o separador duplo, para os rótulos.
    config: str,
) -> str:
    return config.replace("__", "-")


def loop_args(  ## Os argumentos do filho que roda `loops` laços de `n_calls` chamadas de lote `batch_size`.
    configs_dir: Path, config: str, batch_size: int, n_calls: int, warmup: int, loops: int
) -> list[str]:
    return [
        "loops",
        "--config-dir", str(configs_dir / config),
        "--batch-size", str(batch_size),
        "--n-calls", str(n_calls),
        "--warmup", str(warmup),
        "--loops", str(loops),
    ]  # fmt: skip


def plan_same_vs_new_process(  ## Duas rodadas por configuração: 1 processo "mesmo" (5 laços) e 5 "novo" (1 laço), em ordem sorteada.
    configs_dir: Path,
    configs: Sequence[str] = (TREE, FOREST),
    *,
    n_calls: int = 2000,
    warmup: int = 200,
    rounds: int = 2,
    same_loops: int = 5,
    cpus: str | None = "2",
    seed: int = SEED,
) -> list[Cell]:
    rng = np.random.default_rng(seed)
    cells = []
    for config in configs:
        name = short_name(config)
        for rnd in range(1, rounds + 1):
            units = [("mesmo", same_loops)] + [(f"novo{i}", 1) for i in range(1, same_loops + 1)]
            for kind, loops in (units[i] for i in rng.permutation(len(units))):
                args = loop_args(configs_dir, config, 1, n_calls, warmup, loops)
                cells.append(
                    Cell(f"mesmo_vs_novo_processo__{name}__rodada{rnd}__{kind}", args, cpus=cpus)
                )
    return cells


def plan_observer_cost(  ## Blocos de duas células (com e sem amostrador) em ordem sorteada dentro de cada bloco.
    configs_dir: Path,
    config: str = TREE,
    *,
    n_calls: int = 10_000,
    warmup: int = 200,
    blocks: int = 10,
    cpus: str | None = "2",
    seed: int = SEED,
) -> list[Cell]:
    rng = np.random.default_rng(seed)
    args = loop_args(configs_dir, config, 1, n_calls, warmup, 1)
    cells = []
    for block in range(1, blocks + 1):
        for arm in rng.permutation(["com_medidor", "sem_medidor"]):
            cells.append(
                Cell(
                    f"custo_do_medidor__bloco{block:02d}__{arm}",
                    args,
                    cpus=cpus,
                    sampler=arm == "com_medidor",
                )
            )
    return cells


def plan_sampled_vs_counter_peak(  ## Uma rajada de chamadas B = 1 por processo, com o amostrador ligado.
    configs_dir: Path,
    config: str = FOREST,
    *,
    n_calls: int = 10_000,
    warmup: int = 200,
    processes: int = 3,
    cpus: str | None = "2",
) -> list[Cell]:
    args = [
        "burst",
        "--config-dir", str(configs_dir / config),
        "--n-calls", str(n_calls),
        "--warmup", str(warmup),
    ]  # fmt: skip
    return [
        Cell(f"pico_amostrado_vs_contador__processo{i}", args, cpus=cpus, sampler=True)
        for i in range(1, processes + 1)
    ]


def plan_peak_reset(  ## O worker que aloca, zera e aloca de novo.
    cpus: str | None = "2",
) -> list[Cell]:
    return [Cell("zerar_contador_de_pico", ["peak"], cpus=cpus)]


def plan_svm_threads(  ## O SVM com 1 e 4 threads, B = 1 e B = 1.024, em ordem sorteada, nos núcleos 0 a 3.
    configs_dir: Path,
    config: str = SVM,
    *,
    reps: int = 5,
    calls: dict[int, tuple[int, int]] | None = None,
    cpus: str | None = "0-3",
    seed: int = SEED,
) -> list[Cell]:
    calls = calls or {1: (2000, 200), 1024: (200, 10)}
    cells = [
        Cell(
            f"svm_1_vs_4_threads__lote{batch}__threads{threads}__rep{rep}",
            loop_args(configs_dir, config, batch, *calls[batch], 1) + ["--threads", str(threads)],
            threads=threads,
            cpus=cpus,
        )
        for batch in calls
        for threads in (1, 4)
        for rep in range(1, reps + 1)
    ]
    rng = np.random.default_rng(seed)
    return [cells[i] for i in rng.permutation(len(cells))]


def plan_ci_repetitions(  ## R processos novos de 10.000 chamadas B = 1 de cada configuração, sem amostrador, numerados a partir de `first`.
    configs_dir: Path,
    configs: Sequence[str] = (TREE, FOREST),
    *,
    processes: int = 10,
    first: int = 1,
    n_calls: int = 10_000,
    warmup: int = 200,
    cpus: str | None = "2",
) -> list[Cell]:
    cells = []
    for config in configs:
        args = loop_args(configs_dir, config, 1, n_calls, warmup, 1)
        name = short_name(config)
        cells += [
            Cell(f"repeticoes_para_ic__{name}__processo{i:02d}", args, cpus=cpus)
            for i in range(first, first + processes)
        ]
    return cells


def sibling(  ## O caminho `<prefixo><sufixo>`, sem tratar um ponto do rótulo como extensão.
    prefix: Path, suffix: str
) -> Path:
    return Path(str(prefix) + suffix)


def command_for(  ## A linha de comando do filho: o escopo do systemd, os núcleos e `python -m <módulo da célula> child`.
    cell: Cell, prefix: Path, scope: bool
) -> list[str]:
    command = []
    if scope:
        command += ["systemd-run", "--user", "--scope", "--quiet", "-p", "MemoryAccounting=yes"]
        command += [arg for prop in cell.properties for arg in ("-p", prop)]
    if cell.cpus:
        command += ["taskset", "-c", cell.cpus]
    return [
        *command,
        sys.executable,
        "-m",
        cell.module,
        "child",
        *cell.child,
        "--out",
        str(prefix),
    ]


def wait_for_scope(  ## Espera o processo `pid` sair do cgroup em que nasceu (o do pai) e entrar no escopo; `False` se ele morreu ou o prazo acabou.
    pid: int, timeout_s: float = 15
) -> bool:
    own = Path("/proc/self/cgroup").read_text()
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        try:
            if Path(f"/proc/{pid}/cgroup").read_text() != own:
                return True
        except OSError:
            return False
        time.sleep(0.05)
    return False


def run_cell(  ## Roda uma célula num processo novo (com o amostrador ao lado, se pedido) e grava `<rótulo>.cell.json`; uma célula válida já gravada não se repete.
    cell: Cell,
    out_dir: Path,
    *,
    scope: bool = True,
    sampler_cpu: str | None = "1",
    interval_s: float = 1.0,
    timeout_s: float = 3600,
    judge: Callable[[dict], tuple[bool, str]] | None = None,
) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    prefix = out_dir / cell.label
    done = sibling(prefix, ".cell.json")
    if done.exists():
        previous = json.loads(done.read_text())
        if previous["ok"] and previous["valid"]:
            return previous
        done.rename(sibling(prefix, ".invalida.json"))
    for stale in out_dir.glob(f"{cell.label}.*"):
        if not stale.name.endswith(".invalida.json"):
            stale.unlink()
    env = os.environ | dict.fromkeys(THREAD_VARIABLES, str(cell.threads))
    before = read_sensors()
    started = time.time()
    log = sibling(prefix, ".log").open("w")
    worker = subprocess.Popen(command_for(cell, prefix, scope), env=env, stdout=log, stderr=log)
    watcher = None
    if cell.sampler and wait_for_scope(worker.pid):
        taskset = ["taskset", "-c", sampler_cpu] if sampler_cpu else []
        sampler = ["-m", "edge_bench.sampler", "--pid", str(worker.pid)]
        sampler += [
            "--out",
            str(sibling(prefix, ".resources.ndjson")),
            "--interval",
            str(interval_s),
        ]
        watcher = subprocess.Popen([*taskset, sys.executable, *sampler], stdout=log, stderr=log)
    try:
        worker.wait(timeout_s)
    except subprocess.TimeoutExpired:
        worker.kill()
        worker.wait()
    if watcher is not None:
        try:
            watcher.wait(30)
        except subprocess.TimeoutExpired:
            watcher.terminate()
            watcher.wait()
    log.close()
    after = read_sensors()
    result_file = sibling(prefix, ".result.json")
    result = json.loads(result_file.read_text()) if result_file.exists() else None
    ok = worker.returncode == 0 and result is not None
    record = {
        "label": cell.label,
        "child": cell.child,
        "threads": cell.threads,
        "cpus": cell.cpus,
        "sampler": cell.sampler and watcher is not None,
        "returncode": worker.returncode,
        "ok": ok,
        "before": before,
        "after": after,
        "started": started,
        "seconds": round(time.time() - started, 1),
        "result": result,
    }
    if judge is None:
        valid, reason = throttled_status(before["throttled"], after["throttled"])
    else:
        valid, reason = judge(record)
    record |= {"valid": valid, "motivo": reason}
    done.write_text(json.dumps(record, indent=1))
    return record


def check_platform(  ## Recusa começar se algum núcleo não está em `performance` (a condição de referência).
) -> None:
    governors = read_governor()
    wrong = {cpu: g for cpu, g in governors.items() if g != "performance"}
    if wrong:
        sys.exit(f"governor fora de performance ({wrong}); rode platform_setup.sh apply antes")


def run_plan(  ## Roda as células na ordem do plano; as que falharem ou forem descartadas são refeitas uma vez, no fim.
    cells: Sequence[Cell], out_dir: Path, **options
) -> list[dict]:
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "ordem.json").write_text(json.dumps([c.label for c in cells], indent=1))
    plataforma = out_dir / "plataforma.json"
    if not plataforma.exists():
        plataforma.write_text(json.dumps(platform_meta(), indent=1))
    records = {}
    for attempt in (1, 2):
        for number, cell in enumerate(cells, 1):
            if (
                attempt == 2
                and records.get(cell.label, {}).get("ok")
                and records[cell.label]["valid"]
            ):
                continue
            record = run_cell(cell, out_dir, **options)
            records[cell.label] = record
            flag = (
                "ok"
                if record["ok"] and record["valid"]
                else f"DESCARTADA ({record['motivo'] or 'falhou'})"
            )
            temp = record["after"]["temp_c"]
            print(
                f"[{attempt}:{number}/{len(cells)}] {cell.label} {flag} {record['seconds']} s {temp} °C",
                flush=True,
            )
    return list(records.values())


def timed_loops(  ## Aquece e roda `loops` laços seguidos de `n_calls` chamadas, com `threads` threads; devolve as durações (laços × chamadas, ns).
    config_dir: Path, batch_size: int, n_calls: int, warmup: int, loops: int, threads: int
) -> tuple[np.ndarray, dict]:
    X = np.load(config_dir / "X_test.npy")
    with threadpool_limits(threads):
        predict = make_predict(load_pipeline(config_dir))
        for batch in make_batches(X, batch_size, warmup):
            predict(batch)
        started = time.monotonic_ns()
        rows = [
            timed_calls(predict, make_batches(X, batch_size, n_calls))[0] for _ in range(loops)
        ]
        info = threadpool_info()
    meta = {"t0_ns": started, "t1_ns": time.monotonic_ns(), "threadpool_info": info}
    return np.array(rows), meta


def child_burst(  ## Pico amostrado × contador, dentro do worker: zera o pico antes da rajada e o lê logo depois, pelo mesmo descritor.
    config_dir: Path, n_calls: int, warmup: int
) -> tuple[np.ndarray, dict]:
    cgroup = CgroupV2()
    X = np.load(config_dir / "X_test.npy")
    with threadpool_limits(1):
        predict = make_predict(load_pipeline(config_dir))
        for batch in make_batches(X, 1, warmup):
            predict(batch)
        reset = cgroup.reset_peak()
        started = time.monotonic_ns()
        durations, _ = timed_calls(predict, make_batches(X, 1, n_calls))
        finished = time.monotonic_ns()
        peak = cgroup.read_peak()
    cgroup.close()
    return durations[None, :], {
        "reset_ok": reset,
        "peak_b": peak,
        "t0_ns": started,
        "t1_ns": finished,
    }


def touched(  ## Aloca `size` bytes e escreve em todos, para as páginas serem de fato cobradas ao cgroup.
    size: int,
) -> np.ndarray:
    return np.ones(size, dtype=np.uint8)


def child_peak(  ## Zerar o contador de pico, dentro do worker: aloca 100 MiB, libera, zera pelo mesmo descritor, aloca 30 MiB e lê o pico por um descritor novo.
) -> dict:
    cgroup = CgroupV2()

    def current() -> int:
        return int((cgroup.directory / "memory.current").read_text())

    if not cgroup.reset_peak():
        return {"resettable": False}
    r0 = cgroup.read_peak()
    block = touched(PEAK_RESET_ALLOCATION)
    p1, c1 = cgroup.read_peak(), current()
    del block
    c2 = current()
    cgroup.reset_peak()
    p2 = cgroup.read_peak()
    block = touched(PEAK_RESET_SECOND_ALLOCATION)
    p3 = cgroup.read_peak()
    del block
    fresh = int((cgroup.directory / "memory.peak").read_text())
    cgroup.close()
    return {
        "resettable": True,
        "r0_b": r0,
        "p1_b": p1,
        "c1_b": c1,
        "c2_b": c2,
        "p2_b": p2,
        "p3_b": p3,
        "pico_por_descritor_novo_b": fresh,
    }


def child_main(  ## O ponto de entrada do filho de uma célula: mede e grava `<prefixo>.npy` e `<prefixo>.result.json`.
    args: argparse.Namespace,
) -> None:
    prefix = Path(args.out)
    prefix.parent.mkdir(parents=True, exist_ok=True)
    durations = None
    if args.kind == "loops":
        durations, result = timed_loops(
            Path(args.config_dir),
            args.batch_size,
            args.n_calls,
            args.warmup,
            args.loops,
            args.threads,
        )
        result |= {"threads": args.threads, "batch_size": args.batch_size}
    elif args.kind == "burst":
        durations, result = child_burst(Path(args.config_dir), args.n_calls, args.warmup)
    else:
        result = child_peak()
    if durations is not None:
        np.save(sibling(prefix, ".npy"), durations)
    result["pid"] = os.getpid()
    sibling(prefix, ".result.json").write_text(json.dumps(result, indent=1))


def load_cells(  ## As células válidas de um experimento (rótulo → registro com `durations_us`, laços × chamadas, quando há `.npy`).
    directory: Path, prefix: str
) -> dict[str, dict]:
    cells = {}
    for path in sorted(Path(directory).glob(f"{prefix}*.cell.json")):
        cell = json.loads(path.read_text())
        if not (cell["ok"] and cell["valid"]):
            continue
        npy = sibling(path.with_name(cell["label"]), ".npy")
        if npy.exists():
            cell["durations_us"] = np.atleast_2d(np.load(npy)).astype(float) / 1e3
        cells[cell["label"]] = cell
    return cells


def p95_of_rows(  ## O p95 de cada linha (laço) de uma matriz de durações.
    rows: np.ndarray,
) -> list[float]:
    return [float(np.percentile(row, 95)) for row in rows]


def analyze_same_vs_new_process(  ## Mesmo processo × processo novo, por configuração, a partir das células `mesmo_vs_novo_processo__*`.
    directory: Path,
) -> dict:
    groups: dict[str, dict[str, list[float]]] = {}
    for label, cell in load_cells(directory, "mesmo_vs_novo_processo__").items():
        _, name, _, kind = label.split("__")
        arm = "mesmo" if kind == "mesmo" else "novo"
        groups.setdefault(name, {"mesmo": [], "novo": []})[arm] += p95_of_rows(
            cell["durations_us"]
        )
    return {
        name: decide_same_vs_new_process(arms["mesmo"], arms["novo"])
        | {"p95_mesmo": arms["mesmo"], "p95_novo": arms["novo"]}
        for name, arms in groups.items()
        if arms["mesmo"] and arms["novo"]
    }


def analyze_observer_cost(  ## Custo do medidor de memória, com os blocos que têm as duas células válidas.
    directory: Path,
) -> dict:
    blocks: dict[str, dict[str, np.ndarray]] = {}
    for label, cell in load_cells(directory, "custo_do_medidor__").items():
        _, block, arm = label.split("__")
        blocks.setdefault(block, {})[arm] = cell["durations_us"][0]
    paired = [b for b in blocks.values() if {"com_medidor", "sem_medidor"} <= b.keys()]
    if not paired:
        return {}
    return decide_observer_cost(
        [b["com_medidor"] for b in paired], [b["sem_medidor"] for b in paired]
    )


def read_samples(  ## As amostras (`type == "sample"`) de um `resources.ndjson`.
    path: Path,
) -> list[dict]:
    lines = (json.loads(line) for line in path.read_text().splitlines() if line)
    return [line for line in lines if line.get("type") == "sample"]


def analyze_sampled_vs_counter_peak(  ## Pico amostrado × contador: por processo, o pico do contador contra o maior `cg_mem_current_b` amostrado dentro da janela da rajada.
    directory: Path,
) -> dict:
    runs = []
    for label, cell in load_cells(directory, "pico_amostrado_vs_contador__").items():
        result = cell["result"]
        resources = sibling(Path(directory) / label, ".resources.ndjson")
        if not resources.exists() or result["peak_b"] is None:
            continue
        start = result["t0_ns"] if result["reset_ok"] else 0
        inside = [
            s["cg_mem_current_b"]
            for s in read_samples(resources)
            if start <= s["t_ns"] <= result["t1_ns"] and s["cg_mem_current_b"] is not None
        ]
        runs.append(
            {
                "rotulo": label,
                "reset_ok": result["reset_ok"],
                "pico_b": result["peak_b"],
                "primeira_amostra_b": inside[0] if inside else None,
                "maximo_amostrado_b": max(inside, default=0),
                "amostras": len(inside),
            }
        )
    return decide_sampled_vs_counter_peak(runs) if runs else {}


def analyze_peak_reset(  ## Zerar o contador de pico, a partir da célula `zerar_contador_de_pico`.
    directory: Path,
) -> dict:
    cells = load_cells(directory, "zerar_contador_de_pico")
    return (
        decide_peak_reset(cells["zerar_contador_de_pico"]["result"])
        | {"leituras": cells["zerar_contador_de_pico"]["result"]}
        if cells
        else {}
    )


def analyze_svm_threads(  ## SVM com 1 × 4 threads, com a conferência de que cada braço usou o número de threads pedido.
    directory: Path,
) -> dict:
    p50: dict[tuple[int, int], list[float]] = {}
    p95: dict[tuple[int, int], list[float]] = {}
    invalid = []
    for label, cell in load_cells(directory, "svm_1_vs_4_threads__").items():
        _, batch, threads, _ = label.split("__")
        key = (int(batch.removeprefix("lote")), int(threads.removeprefix("threads")))
        if not threads_effective(cell["result"]["threadpool_info"], key[1]):
            invalid.append(label)
            continue
        row = cell["durations_us"][0]
        p50.setdefault(key, []).append(float(np.percentile(row, 50)))
        p95.setdefault(key, []).append(float(np.percentile(row, 95)))
    if not p50:
        return {"invalidas": invalid} if invalid else {}
    return decide_svm_threads(p50, p95) | {"invalidas": invalid}


def analyze_ci_repetitions(  ## A calibração do IC de cada configuração, com todos os processos `repeticoes_para_ic__<configuração>__*` válidos.
    directory: Path, **options
) -> dict:
    groups: dict[str, list[np.ndarray]] = {}
    for label, cell in load_cells(directory, "repeticoes_para_ic__").items():
        groups.setdefault(label.split("__")[1], []).append(cell["durations_us"][0])
    return {
        name: calibrate(np.array(rows), **options)
        for name, rows in groups.items()
        if len(rows) >= 3
    }


def decision_rows(  ## A tabela de decisões: uma linha por resultado, com a estatística, o limite, o veredito e o efeito no protocolo.
    summary: dict,
) -> list[dict]:
    rows = []

    def add(
        experiment: str,
        config: str,
        stat: str,
        value: str,
        limit: str,
        verdict: str,
        effect: str,
        n,
    ) -> None:
        rows.append(
            {
                "experimento": experiment,
                "configuracao": config,
                "estatistica": stat,
                "valor": value,
                "limite": limit,
                "veredito": verdict,
                "efeito_no_protocolo": effect,
                "n": n,
            }
        )

    for name, r in summary.get("mesmo_vs_novo_processo", {}).items():
        forced = r["obrigatorio"]
        add(
            "Mesmo processo × processo novo",
            name,
            "(mediana p95 mesmo - novo) / novo",
            f"{100 * r['diferenca_relativa']:+.2f}%",
            "|d| <= 5%",
            "obrigatório" if forced else "não detectado",
            "processo novo por configuração é obrigatório"
            if forced
            else "sem mudança: o protocolo já usa processo novo",
            len(r["p95_novo"]),
        )
    if r := summary.get("custo_do_medidor"):
        value = f"{r['delta_us']:+.2f} µs [{r['ic_inf_us']:+.2f}; {r['ic_sup_us']:+.2f}]"
        add(
            "Custo do medidor de memória",
            "árvore, B = 1",
            "Δp95 pareado (com - sem amostrador), mediana [IC95%]",
            value,
            f"<= {r['limite_us']:.2f} µs (máx(2%, 5 µs))",
            r["veredito"],
            "L e R podem ser fundidas" if r["veredito"] == "fundir" else "L e R ficam separadas",
            r["blocos"],
        )
    if r := summary.get("pico_amostrado_vs_contador"):
        valid = [p for p in r["processos"] if "lacuna" in p]
        excursion = max((p["pico_b"] - p["primeira_amostra_b"] for p in valid), default=0) / MIB
        gap = (
            "sem janela válida"
            if r["maior_lacuna"] is None
            else f"{100 * r['maior_lacuna']:.2f}% (o pico subiu {excursion:.2f} MiB na rajada)"
        )
        counters = r["veredito"] == "so_contadores"
        add(
            "Pico amostrado × contador",
            "RandomForest, B = 1",
            "maior lacuna (contador - amostrado) / contador",
            gap,
            "<= 5%",
            r["veredito"],
            "só contadores entram nas tabelas"
            if counters
            else "o máximo amostrado pode entrar nas tabelas",
            r["validos"],
        )
    if r := summary.get("zerar_contador_de_pico"):
        failed = [k for k, ok in r["checks"].items() if not ok] or [r["motivo"]]
        add(
            "Zerar o contador de pico",
            "worker no escopo",
            "5 conferências do reset com 100 MiB",
            "todas passam" if r["passou"] else "falharam: " + ", ".join(failed),
            "todas",
            "passa" if r["passou"] else "falha",
            "o reset pelo mesmo descritor funciona" if r["passou"] else "escopo novo por janela",
            1,
        )
    for batch, row in summary.get("svm_1_vs_4_threads", {}).get("por_lote", {}).items():
        changes = abs(row["diferenca_relativa_p50"]) > SVM_THREADS_TOLERANCE
        add(
            "SVM com 1 × 4 threads",
            f"SVM, B = {batch}",
            "(mediana p50 com 4 - com 1 thread) / com 1",
            f"{100 * row['diferenca_relativa_p50']:+.2f}%",
            "|d| <= 5%",
            "muda" if changes else "não muda",
            "SVM entra no subexperimento de threads"
            if changes
            else "SVM fora do subexperimento de threads",
            min(row["processos"]),
        )
    for name, r in summary.get("calibracao", {}).items():
        used = r["por_bloco"][str(r["bloco_usado"])]["meia_largura_pct"]["p95"]
        reached = r["atinge_limite"]
        add(
            "Repetições para o intervalo de confiança",
            name,
            f"meia-largura do IC95% do p95 (R = {r['R']}, bloco {r['bloco_usado']})",
            f"{used:.2f}%",
            f"<= {r['limite_pct']:.2f}%",
            f"R mínimo {r['R_minimo']}, bloco {r['bloco_usado']}" if reached else "inatingível",
            f"usar R >= {r['R_minimo']} e bloco {r['bloco_usado']}"
            if reached
            else "coletar mais processos ou rever o limite",
            r["R"],
        )
    return rows


def analyze(  ## Analisa tudo o que há em `directory`, grava `resumo.json` e `decisions.csv` e devolve o resumo.
    directory: Path, **calibration_options
) -> dict:
    directory = Path(directory)
    summary = {
        "mesmo_vs_novo_processo": analyze_same_vs_new_process(directory),
        "custo_do_medidor": analyze_observer_cost(directory),
        "pico_amostrado_vs_contador": analyze_sampled_vs_counter_peak(directory),
        "zerar_contador_de_pico": analyze_peak_reset(directory),
        "svm_1_vs_4_threads": analyze_svm_threads(directory),
        "calibracao": analyze_ci_repetitions(directory, **calibration_options),
    }
    summary = {key: value for key, value in summary.items() if value}
    rows = decision_rows(summary)
    (directory / "resumo.json").write_text(json.dumps(summary, indent=1))
    with (directory / "decisions.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]) if rows else ["experimento"])
        writer.writeheader()
        writer.writerows(rows)
    return summary


def add_run_options(  ## As opções comuns dos subcomandos que rodam células.
    parser: argparse.ArgumentParser,
) -> None:
    parser.add_argument("--configs-dir", type=Path, default=DEFAULT_CONFIGS)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--worker-cpus", default="2")
    parser.add_argument("--sampler-cpu", default="1")
    parser.add_argument("--interval", type=float, default=1.0)
    parser.add_argument(
        "--no-scope", action="store_true", help="sem systemd-run (só para testar fora do rasp)"
    )
    parser.add_argument("--skip-platform-check", action="store_true")
    parser.add_argument(
        "--no-analyze", action="store_true", help="só mede; analise depois com `analyze`"
    )


def build_parser(  ## O parser de `python -m edge_bench.validation`.
) -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="python -m edge_bench.validation")
    sub = parser.add_subparsers(dest="command", required=True)
    for name in (
        "mesmo-vs-novo-processo",
        "custo-do-medidor",
        "pico-amostrado-vs-contador",
        "zerar-contador-de-pico",
        "svm-1-vs-4-threads",
        "repeticoes-para-ic",
    ):
        add_run_options(sub.add_parser(name))
    sub.choices["mesmo-vs-novo-processo"].add_argument("--n-calls", type=int, default=2000)
    sub.choices["mesmo-vs-novo-processo"].add_argument("--warmup", type=int, default=200)
    sub.choices["mesmo-vs-novo-processo"].add_argument("--rounds", type=int, default=2)
    sub.choices["custo-do-medidor"].add_argument("--n-calls", type=int, default=10_000)
    sub.choices["custo-do-medidor"].add_argument("--warmup", type=int, default=200)
    sub.choices["custo-do-medidor"].add_argument("--blocks", type=int, default=10)
    sub.choices["pico-amostrado-vs-contador"].add_argument("--n-calls", type=int, default=10_000)
    sub.choices["pico-amostrado-vs-contador"].add_argument("--warmup", type=int, default=200)
    sub.choices["pico-amostrado-vs-contador"].add_argument("--processes", type=int, default=3)
    sub.choices["svm-1-vs-4-threads"].add_argument("--reps", type=int, default=5)
    sub.choices["repeticoes-para-ic"].add_argument("--n-calls", type=int, default=10_000)
    sub.choices["repeticoes-para-ic"].add_argument("--warmup", type=int, default=200)
    sub.choices["repeticoes-para-ic"].add_argument("--processes", type=int, default=10)
    sub.choices["repeticoes-para-ic"].add_argument(
        "--config",
        action="append",
        help="configuração (repetível; padrão: árvore e Random Forest)",
    )
    sub.choices["repeticoes-para-ic"].add_argument(
        "--first", type=int, default=1, help="número da primeira célula (11 para a coleta extra)"
    )
    analysis = sub.add_parser("analyze")
    analysis.add_argument("--out", type=Path, default=DEFAULT_OUT)
    child = sub.add_parser("child")
    child.add_argument("kind", choices=["loops", "burst", "peak"])
    child.add_argument("--out", type=Path, required=True)
    child.add_argument("--config-dir")
    child.add_argument("--batch-size", type=int, default=1)
    child.add_argument("--n-calls", type=int, default=2000)
    child.add_argument("--warmup", type=int, default=200)
    child.add_argument("--loops", type=int, default=1)
    child.add_argument("--threads", type=int, default=1)
    return parser


def main(  ## `python -m edge_bench.validation <experimento>|analyze`: roda o experimento no rasp e analisa; `child` é o filho de uma célula.
    argv: list[str] | None = None,
) -> None:
    args = build_parser().parse_args(argv)
    if args.command == "child":
        child_main(args)
        return
    if args.command == "analyze":
        summary = analyze(args.out)
    else:
        if not args.skip_platform_check:
            check_platform()
        cpus = args.worker_cpus
        plans = {
            "mesmo-vs-novo-processo": lambda: plan_same_vs_new_process(
                args.configs_dir,
                n_calls=args.n_calls,
                warmup=args.warmup,
                rounds=args.rounds,
                cpus=cpus,
            ),
            "custo-do-medidor": lambda: plan_observer_cost(
                args.configs_dir,
                n_calls=args.n_calls,
                warmup=args.warmup,
                blocks=args.blocks,
                cpus=cpus,
            ),
            "pico-amostrado-vs-contador": lambda: plan_sampled_vs_counter_peak(
                args.configs_dir,
                n_calls=args.n_calls,
                warmup=args.warmup,
                processes=args.processes,
                cpus=cpus,
            ),
            "zerar-contador-de-pico": lambda: plan_peak_reset(cpus),
            "svm-1-vs-4-threads": lambda: plan_svm_threads(args.configs_dir, reps=args.reps),
            "repeticoes-para-ic": lambda: plan_ci_repetitions(
                args.configs_dir,
                args.config or (TREE, FOREST),
                n_calls=args.n_calls,
                warmup=args.warmup,
                processes=args.processes,
                first=args.first,
                cpus=cpus,
            ),
        }
        run_plan(
            plans[args.command](),
            args.out,
            scope=not args.no_scope,
            sampler_cpu=args.sampler_cpu,
            interval_s=args.interval,
        )
        if args.no_analyze:
            return
        summary = analyze(args.out)
    for row in decision_rows(summary):
        print(
            " | ".join(
                str(row[key])
                for key in (
                    "experimento",
                    "configuracao",
                    "valor",
                    "limite",
                    "veredito",
                    "efeito_no_protocolo",
                )
            )
        )


if __name__ == "__main__":
    main()
