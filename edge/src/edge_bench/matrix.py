## Matriz de estresse: verificação de manipulação com os canários, latência sob níveis de carga e perfis de dispositivo, varredura de lote sem carga, capacidade em loop aberto, descarte por regime, degradação e deriva térmica.

import argparse
from collections.abc import Callable, Sequence
import json
import os
from pathlib import Path
import resource
import sys
import time
from typing import NamedTuple

import numpy as np
from scipy import stats
from threadpoolctl import threadpool_info, threadpool_limits

from edge_bench.api import CANARY_MIB, canary_buffer, cpu_canary, mem_canary
from edge_bench.direct import PREDICTORS, load_predict
from edge_bench.isolated_round import (
    CONFIGS,
    connect_and_check,
    start_server,
    stop_server,
    write_csv,
)
from edge_bench.loadgen import (
    CAPACITY_TARGET_PPS,
    CAPACITY_TARGET_RANGE_PPS,
    capacity,
    http_request,
    measure_http,
    measure_in_process,
    rate_grid,
    sweep,
)
from edge_bench.metrics import platform_meta, read_sensors
from edge_bench.profile import make_batches, timed_calls
from edge_bench.stress import (
    BASELINE_LEVEL,
    BASELINE_PROFILE,
    LEVELS,
    LEVELS_BY_NAME,
    MANIPULATION_ORDER,
    MQTT_PORT,
    PROFILES,
    PROFILES_BY_NAME,
    SETTLE_S,
    STRESS_CPUS,
    Stressors,
    missing_tools,
    scope_properties,
    stress_record,
)
from edge_bench.validation import (
    LIMIT_PCT,
    MIB,
    SEED,
    STATS,
    Cell,
    bootstrap_stats,
    check_platform,
    interval_report,
    load_cells,
    run_cell,
    short_name,
    sibling,
)

MODULE = "edge_bench.matrix"
PROCESSES, BLOCK = 6, 29
CAPACITY_PROCESSES = 3
MANIPULATION = "verificacao_de_manipulacao"
LOAD_LEVELS = "niveis_de_carga"
DEVICE_PROFILES = "perfis_de_dispositivo"
BATCH_SWEEP = "lotes_sem_carga"
CAPACITY_IN_PROCESS = "capacidade_em_processo"
CAPACITY_HTTP = "capacidade_http_loopback"
LATENCY_PARTS = (LOAD_LEVELS, DEVICE_PROFILES, BATCH_SWEEP)
CAPACITY_PARTS = (CAPACITY_IN_PROCESS, CAPACITY_HTTP)
BATCH_CALLS = {32: (2000, 200), 1024: (200, 10), 18925: (20, 2)}
ALL_BATCH_CALLS = {1: (10_000, 200), **BATCH_CALLS}
PREDICTOR_FILE = "preditor.txt"
CELL_CANARY_CALLS = 25
CHECK_CANARY_CALLS, CHECK_PROCESSES = 200, 3
MANIPULATION_TOLERANCE, MANIPULATION_MIN_TOP = 0.02, 1.10
SAMPLER_MIN_COVERAGE = 0.9
UNDERVOLTAGE_NOW, UNDERVOLTAGE_OCCURRED = 0x1, 0x10000
THROTTLING_NOW, THROTTLING_OCCURRED = 0xE, 0xE0000
DEFAULT_BUNDLE = Path("outputs/paper_protocol/pi/bundle")
DEFAULT_OUT = Path("outputs/device/matriz_de_estresse")
CHECK_FILE = "verificacao_de_manipulacao.json"


class MatrixCell(
    NamedTuple
):  ## Uma célula da matriz: a célula do executor, o nível de carga que sobe em volta e o perfil do escopo.
    cell: Cell
    level: str = BASELINE_LEVEL
    profile: str = BASELINE_PROFILE

    @property
    def baseline(  ## Sem carga e sem limite: o regime em que majflt, amostrador e throttling descartam.
        self,
    ) -> bool:
        return self.level == BASELINE_LEVEL and self.profile == BASELINE_PROFILE


def shuffled(  ## As células em ordem sorteada com a semente.
    cells: list[MatrixCell], seed: int = SEED
) -> list[MatrixCell]:
    return [cells[i] for i in np.random.default_rng(seed).permutation(len(cells))]


def label(  ## O rótulo de uma célula de latência: parte, configuração, nível, perfil, lote e processo.
    part: str, config: str, level: str, profile: str, batch: int, process: int
) -> str:
    return f"{part}__{short_name(config)}__{level}__{profile}__lote{batch}__processo{process:02d}"


def parse_label(  ## As partes de um rótulo de latência, como dicionário.
    name: str,
) -> dict:
    part, config, level, profile, batch, process = name.split("__")
    return {
        "parte": part,
        "configuracao": config,
        "nivel": level,
        "perfil": profile,
        "lote": int(batch.removeprefix("lote")),
        "processo": process,
    }


def latency_cell(  ## Uma célula de latência: B, chamadas, aquecimento e canários antes e depois, no escopo com o perfil pedido.
    part: str,
    configs_dir: Path,
    config: str,
    level: str,
    profile: str,
    batch: int,
    process: int,
    n_calls: int,
    warmup: int,
    cpus: str | None,
    predictor: str = "pipeline",
    sampler: bool = False,
) -> MatrixCell:
    child = [
        "latency",
        "--config-dir", str(configs_dir / config),
        "--batch-size", str(batch),
        "--n-calls", str(n_calls),
        "--warmup", str(warmup),
        "--canary-calls", str(CELL_CANARY_CALLS),
        *predictor_args(predictor),
    ]  # fmt: skip
    cell = Cell(
        label(part, config, level, profile, batch, process),
        child,
        cpus=cpus,
        sampler=sampler,
        module=MODULE,
        properties=scope_properties(PROFILES_BY_NAME[profile]),
    )
    return MatrixCell(cell, level, profile)


def plan_manipulation_check(  ## Os dois canários em cada nível de carga, em `processes` processos novos por nível, em ordem sorteada.
    levels: Sequence[str] = tuple(level.name for level in LEVELS),
    *,
    processes: int = CHECK_PROCESSES,
    calls: int = CHECK_CANARY_CALLS,
    cpus: str | None = "2",
    seed: int = SEED,
) -> list[MatrixCell]:
    cells = [
        MatrixCell(
            Cell(
                f"{MANIPULATION}__{level}__processo{i:02d}",
                ["canary", "--calls", str(calls)],
                cpus=cpus,
                module=MODULE,
            ),
            level,
        )
        for level in levels
        for i in range(1, processes + 1)
    ]
    return shuffled(cells, seed)


def batch_calls(  ## Chamadas e aquecimento de cada lote pedido: B = 1 usa `n_calls` e `warmup`; os outros, a tabela fixa dos lotes.
    batches: Sequence[int], n_calls: int, warmup: int
) -> dict[int, tuple[int, int]]:
    return {b: (n_calls, warmup) if b == 1 else ALL_BATCH_CALLS[b] for b in batches}


def plan_load_levels(  ## Cada configuração em cada nível de carga e em cada lote pedido (padrão B = 1), sem limite de dispositivo, R processos novos, tudo em ordem sorteada.
    configs_dir: Path,
    configs: Sequence[str] = CONFIGS,
    levels: Sequence[str] = tuple(level.name for level in LEVELS),
    *,
    processes: int = PROCESSES,
    n_calls: int = 10_000,
    warmup: int = 200,
    cpus: str | None = "2",
    seed: int = SEED,
    sampler: bool = False,
    batches: Sequence[int] = (1,),
) -> list[MatrixCell]:
    cells = [
        latency_cell(
            LOAD_LEVELS,
            configs_dir,
            c,
            level,
            BASELINE_PROFILE,
            b,
            i,
            *calls,
            cpus,
            sampler=sampler,
        )
        for c in configs
        for level in levels
        for b, calls in batch_calls(batches, n_calls, warmup).items()
        for i in range(1, processes + 1)
    ]
    return shuffled(cells, seed)


def plan_device_profiles(  ## Cada configuração em cada perfil de dispositivo (e a referência sem limite) e em cada lote pedido (padrão B = 1), sem carga, R processos novos, em ordem sorteada.
    configs_dir: Path,
    configs: Sequence[str] = CONFIGS,
    profiles: Sequence[str] = tuple(profile.name for profile in PROFILES),
    *,
    processes: int = PROCESSES,
    n_calls: int = 10_000,
    warmup: int = 200,
    cpus: str | None = "2",
    seed: int = SEED,
    sampler: bool = False,
    batches: Sequence[int] = (1,),
) -> list[MatrixCell]:
    if BASELINE_PROFILE not in profiles:
        profiles = (BASELINE_PROFILE, *profiles)
    cells = [
        latency_cell(
            DEVICE_PROFILES,
            configs_dir,
            c,
            BASELINE_LEVEL,
            p,
            b,
            i,
            *calls,
            cpus,
            sampler=sampler,
        )
        for c in configs
        for p in profiles
        for b, calls in batch_calls(batches, n_calls, warmup).items()
        for i in range(1, processes + 1)
    ]
    return shuffled(cells, seed)


def plan_batch_sweep(  ## Os lotes maiores que 1 linha, só sem carga e sem limite (B = 1 já está nos níveis de carga), R processos novos.
    configs_dir: Path,
    configs: Sequence[str] = CONFIGS,
    batches: dict[int, tuple[int, int]] = BATCH_CALLS,
    *,
    processes: int = PROCESSES,
    cpus: str | None = "2",
    seed: int = SEED,
    predictor: str = "pipeline",
) -> list[MatrixCell]:
    cells = [
        latency_cell(
            BATCH_SWEEP,
            configs_dir,
            c,
            BASELINE_LEVEL,
            BASELINE_PROFILE,
            b,
            i,
            *calls,
            cpus,
            predictor,
        )
        for c in configs
        for b, calls in batches.items()
        for i in range(1, processes + 1)
    ]
    return shuffled(cells, seed)


def predictor_args(  ## O preditor na linha de comando do filho; nada quando é o Pipeline, para as células de antes não mudarem.
    predictor: str,
) -> list[str]:
    return [] if predictor == "pipeline" else ["--predictor", predictor]


def capacity_args(  ## Os argumentos comuns da varredura de taxa.
    options: dict,
) -> list[str]:
    return [
        "--window", str(options.get("window_s", 10.0)),
        "--rate-min", str(options.get("rate_min", 10.0)),
        "--rate-max", str(options.get("rate_max", 20_000.0)),
        "--rate-points", str(options.get("rate_points", 12)),
        "--refine-steps", str(options.get("refine_steps", 5)),
        "--arrivals", options.get("arrivals", "constante"),
    ]  # fmt: skip


def plan_capacity_in_process(  ## A varredura de taxa em processo, sem carga e sem limite, `processes` processos por configuração, em ordem sorteada.
    configs_dir: Path,
    configs: Sequence[str] = CONFIGS,
    *,
    processes: int = CAPACITY_PROCESSES,
    cpus: str | None = "2",
    seed: int = SEED,
    predictor: str = "pipeline",
    **options,
) -> list[MatrixCell]:
    cells = [
        MatrixCell(
            Cell(
                f"{CAPACITY_IN_PROCESS}__{short_name(c)}__processo{i:02d}",
                [
                    "capacity-in-process",
                    "--config-dir",
                    str(configs_dir / c),
                    *capacity_args(options),
                    *predictor_args(predictor),
                ],
                cpus=cpus,
                module=MODULE,
            )
        )
        for c in configs
        for i in range(1, processes + 1)
    ]
    return shuffled(cells, seed)


def plan_capacity_http(  ## A varredura de taxa via HTTP em loopback: um servidor novo por processo (núcleo do servidor) e o cliente no outro núcleo.
    bundle: Path,
    configs: Sequence[str] = CONFIGS,
    *,
    processes: int = CAPACITY_PROCESSES,
    server_cpu: str | None = "2",
    client_cpu: str | None = "3",
    port: int = 8769,
    connections: int = 32,
    seed: int = SEED,
    **options,
) -> list[MatrixCell]:
    cores = [("--server-cpu", server_cpu), ("--client-cpu", client_cpu)]
    pinning = [arg for flag, cpu in cores if cpu for arg in (flag, cpu)]
    cpus = f"{server_cpu},{client_cpu}" if server_cpu and client_cpu else None
    cells = [
        MatrixCell(
            Cell(
                f"{CAPACITY_HTTP}__{short_name(c)}__processo{i:02d}",
                [
                    "capacity-http",
                    "--bundle", str(bundle),
                    "--model", c,
                    "--port", str(port),
                    "--connections", str(connections),
                    *pinning,
                    *capacity_args(options),
                ],
                cpus=cpus,
                module=MODULE,
            )
        )
        for c in configs
        for i in range(1, processes + 1)
    ]  # fmt: skip
    return shuffled(cells, seed)


def throttled_bits(  ## O valor do `throttled` como inteiro; None sem leitura.
    value: str | None,
) -> int | None:
    return None if value is None else int(value, 16)


def sampler_coverage(  ## A fração das amostras esperadas que o medidor gravou (None se a célula rodou sem ele).
    record: dict, prefix: Path, interval_s: float
) -> float | None:
    if not record.get("sampler"):
        return None
    path = sibling(prefix, ".resources.ndjson")
    if not path.exists():
        return 0.0
    lines = path.read_text().splitlines()
    samples = sum(1 for line in lines if json.loads(line).get("type") == "sample")
    expected = max(1.0, record["seconds"] / interval_s)
    return min(1.0, samples / expected)


def discard_reasons(  ## Por que a célula é descartada: subtensão sempre; falta de página maior, medidor abaixo de 90% e throttling só sem carga e sem limite.
    before: str | None,
    after: str | None,
    major_faults: int | None,
    coverage: float | None,
    baseline: bool,
) -> list[str]:
    reasons = []
    b, a = throttled_bits(before), throttled_bits(after)
    if a is not None and (a & UNDERVOLTAGE_NOW or (a & ~(b or 0)) & UNDERVOLTAGE_OCCURRED):
        reasons.append(f"subtensão (throttled {after})")
    if not baseline:
        return reasons
    if major_faults:
        reasons.append(f"{major_faults} faltas de página maiores")
    if coverage is not None and coverage < SAMPLER_MIN_COVERAGE:
        reasons.append(f"medidor gravou {100 * coverage:.0f}% das amostras")
    if a is not None and (a & THROTTLING_NOW or (a & ~(b or 0)) & THROTTLING_OCCURRED):
        reasons.append(f"throttling (throttled {before} → {after})")
    return reasons


def resource_summary(  ## O resumo do medidor de uma célula: memória, temperatura, frequência e relógio real, potência, ventoinha, ocupação dos núcleos, pressão, rede e throttling durante ela; vazio sem medidor.
    prefix: Path,
) -> dict:
    samples = read_samples(prefix)

    def values(key: str) -> list:  ## Os valores presentes de um campo nas amostras.
        return [s[key] for s in samples if s.get(key) is not None]

    peak, pss = values("cg_peak_b"), values("proc_pss_b")
    temps, freqs = values("temp_c"), values("freq_khz")
    now = [throttled_bits(t) & THROTTLING_NOW for t in values("throttled")]
    clocks, power, fans = values("arm_clock_hz"), values("pmic_power_w"), values("fan_rpm")
    rss_peak, available = values("proc_rss_peak_b"), values("sys_mem_available_b")
    swap, oom = values("cg_swap_current_b"), values("cg_oom_kills")
    cores = [u for u in values("cpu_core_util_pct") if None not in u]
    core_mean = np.mean(cores, axis=0) if cores else []
    return {
        "amostras_do_medidor": len(samples) if samples else None,
        "pico_memoria_cgroup_mib": max(peak) / MIB if peak else None,
        "pss_max_mib": max(pss) / MIB if pss else None,
        "temperatura_max_durante_c": max(temps) if temps else None,
        "frequencia_min_durante_mhz": min(freqs) / 1000 if freqs else None,
        "frequencia_mediana_durante_mhz": float(np.median(freqs)) / 1000 if freqs else None,
        "amostras_em_throttling": sum(bool(b) for b in now) if samples else None,
        "relogio_arm_min_durante_mhz": min(clocks) / 1e6 if clocks else None,
        "relogio_arm_mediano_durante_mhz": float(np.median(clocks)) / 1e6 if clocks else None,
        "potencia_media_durante_w": float(np.mean(power)) if power else None,
        "potencia_max_durante_w": max(power) if power else None,
        "ventoinha_max_durante_rpm": max(fans) if fans else None,
        "pico_memoria_residente_mib": max(rss_peak) / MIB if rss_peak else None,
        "memoria_disponivel_min_sistema_mib": min(available) / MIB if available else None,
        "swap_do_worker_max_mib": max(swap) / MIB if swap else None,
        "mortes_por_falta_de_memoria": max(oom) if oom else None,
        **{f"ocupacao_media_cpu{i}_pct": float(u) for i, u in enumerate(core_mean)},
        **rate_columns(samples),
    }


def rate_columns(  ## Taxas médias entre a primeira e a última amostra: rede (bytes/s por interface) e pressão de CPU, memória e disco do sistema (% do tempo).
    samples: list[dict],
) -> dict:
    if len(samples) < 2:
        return {}
    first, last = samples[0], samples[-1]
    seconds = (last.get("t_ns", 0) - first.get("t_ns", 0)) / 1e9
    if seconds <= 0:
        return {}
    out = {}
    for name in ("cpu", "mem", "io"):
        a, b = first.get(f"sys_{name}_psi_some_us"), last.get(f"sys_{name}_psi_some_us")
        if a is not None and b is not None:
            out[f"pressao_{name}_sistema_pct"] = (b - a) / 1e4 / seconds
    for iface, end in (last.get("net") or {}).items():
        start = (first.get("net") or {}).get(iface)
        if start:
            for key in ("rx_b", "tx_b"):
                out[f"rede_{iface}_{key.removesuffix('_b')}_bytes_s"] = (
                    end[key] - start[key]
                ) / seconds
    return out


TIMELINE_FIELDS = (
    "temp_c",
    "arm_clock_hz",
    "freq_khz",
    "throttled",
    "pmic_power_w",
    "fan_rpm",
    "cg_mem_current_b",
    "proc_rss_b",
    "proc_pss_b",
    "cg_swap_current_b",
    "sys_mem_available_b",
)


def read_samples(  ## As amostras do medidor de uma célula; vazio sem medidor.
    prefix: Path,
) -> list[dict]:
    path = sibling(prefix, ".resources.ndjson")
    if not path.exists():
        return []
    lines = (json.loads(line) for line in path.read_text().splitlines() if line.strip())
    return [s for s in lines if s.get("type") == "sample"]


def timeline(  ## Por segundo de medição: as chamadas que terminaram nele (quantas, p50, p95, média) e a amostra do medidor mais próxima do fim dele.
    prefix: Path, durations_us: np.ndarray, t0_ns: int
) -> list[dict]:
    # as chamadas rodam uma atrás da outra; o laço entre elas custa menos de 1 µs
    second = (np.cumsum(durations_us) // 1e6).astype(int)
    samples = read_samples(prefix)
    times = np.array([s["t_ns"] for s in samples])
    rows = []
    for chunk_idx in np.split(np.arange(len(second)), np.flatnonzero(np.diff(second)) + 1):
        chunk = durations_us[chunk_idx]
        sec = int(second[chunk_idx[0]])
        row = {
            "segundo": sec,
            "chamadas": len(chunk),
            "p50_us": float(np.percentile(chunk, 50)),
            "p95_us": float(np.percentile(chunk, 95)),
            "media_us": float(chunk.mean()),
        }
        if samples:
            nearest = samples[int(np.argmin(np.abs(times - (t0_ns + (sec + 1) * 10**9))))]
            row |= {key: nearest.get(key) for key in TIMELINE_FIELDS}
            cores = nearest.get("cpu_core_util_pct") or []
            row |= {f"ocupacao_cpu{i}_pct": u for i, u in enumerate(cores)}
        rows.append(row)
    return rows


def condition_resources(  ## O medidor agregado numa condição: mediana do pico de memória e do PSS, temperatura máxima, frequência mínima e amostras em throttling.
    processes: list[dict],
) -> dict:
    def present(key: str) -> list:  ## Os valores presentes de uma coluna nos processos.
        return [p[key] for p in processes if p.get(key) is not None]

    peak, pss = present("pico_memoria_cgroup_mib"), present("pss_max_mib")
    temps, freqs = present("temperatura_max_durante_c"), present("frequencia_min_durante_mhz")
    throttled = present("amostras_em_throttling")
    clocks, power = present("relogio_arm_min_durante_mhz"), present("potencia_media_durante_w")
    rss, oom = present("pico_memoria_residente_mib"), present("mortes_por_falta_de_memoria")
    return {
        "pico_memoria_cgroup_mib_mediana": float(np.median(peak)) if peak else None,
        "pss_max_mib_mediana": float(np.median(pss)) if pss else None,
        "temperatura_max_durante_c": max(temps) if temps else None,
        "frequencia_min_durante_mhz": min(freqs) if freqs else None,
        "amostras_em_throttling_total": sum(throttled) if throttled else None,
        "relogio_arm_min_durante_mhz": min(clocks) if clocks else None,
        "potencia_media_durante_w_mediana": float(np.median(power)) if power else None,
        "pico_memoria_residente_mib_max": max(rss) if rss else None,
        "mortes_por_falta_de_memoria_total": sum(oom) if oom else None,
    }


def response_columns(  ## As mesmas três medidas do descarte, como colunas de resposta: faltas maiores, cobertura do medidor e throttling durante a célula.
    record: dict,
) -> dict:
    b = throttled_bits(record["before"]["throttled"])
    a = throttled_bits(record["after"]["throttled"])
    throttling = (
        None if a is None else bool(a & THROTTLING_NOW or (a & ~(b or 0)) & THROTTLING_OCCURRED)
    )
    result = record.get("result") or {}
    return {
        "faltas_de_pagina_maiores": result.get("faltas_de_pagina_maiores"),
        "cobertura_do_medidor": record.get("cobertura_do_medidor"),
        "throttling_durante": throttling,
    }


def make_judge(  ## O juiz do executor para uma célula: aplica as regras de descarte do regime dela.
    baseline: bool, out_dir: Path, interval_s: float = 1.0
) -> Callable[[dict], tuple[bool, str]]:
    def judge(record: dict) -> tuple[bool, str]:  ## Válida se nenhuma regra do regime se aplica.
        coverage = sampler_coverage(record, out_dir / record["label"], interval_s)
        record["cobertura_do_medidor"] = coverage
        result = record.get("result") or {}
        reasons = discard_reasons(
            record["before"]["throttled"],
            record["after"]["throttled"],
            result.get("faltas_de_pagina_maiores"),
            coverage,
            baseline,
        )
        return not reasons, "; ".join(reasons)

    return judge


def already_valid(  ## Se a célula já tem registro válido (então não se sobe estressor para ela).
    out_dir: Path, cell: Cell
) -> dict | None:
    done = sibling(out_dir / cell.label, ".cell.json")
    if not done.exists():
        return None
    record = json.loads(done.read_text())
    return record if record["ok"] and record["valid"] else None


def cool_down(  ## Espera a temperatura do chip cair até `target_c`, por no máximo `max_wait_s`; devolve a espera e a temperatura no fim. Sem sensor, não espera.
    target_c: float,
    max_wait_s: float,
    poll_s: float = 5.0,
    read: Callable[[], dict] = read_sensors,
) -> dict:
    start = time.monotonic()
    temp = read()["temp_c"]
    while temp is not None and temp > target_c and time.monotonic() - start + poll_s <= max_wait_s:
        time.sleep(poll_s)
        temp = read()["temp_c"]
    return {
        "espera_resfriamento_s": round(time.monotonic() - start, 1),
        "temperatura_apos_espera_c": temp,
    }


def run_matrix_cell(  ## Roda uma célula com os estressores do nível em volta e grava no registro quem estava vivo no fim e a taxa MQTT obtida; com `cooling`, espera o chip esfriar antes de subir os estressores.
    matrix_cell: MatrixCell,
    out_dir: Path,
    *,
    stress: dict,
    scope: bool = True,
    cooling: dict | None = None,
    sampler_cpu: str | None = None,
) -> dict:
    level = LEVELS_BY_NAME[matrix_cell.level]
    stressors = Stressors(level, out_dir / "estressores", **stress)
    judge = make_judge(matrix_cell.baseline, out_dir)
    waited = cool_down(**cooling) if cooling else {}
    with stressors:
        record = run_cell(
            matrix_cell.cell, out_dir, scope=scope, sampler_cpu=sampler_cpu, judge=judge
        )
        alive = stressors.alive()
        expected = [name for name, _ in stressors.processes]
    extra = stress_record(stressors, alive) | {"estressores": expected}
    record |= {"nivel": level.name, "perfil": matrix_cell.profile} | extra | waited
    dead = sorted(set(expected) - set(alive))
    if dead and record["valid"]:
        record |= {"valid": False, "motivo": f"estressor saiu durante a célula: {dead}"}
    sibling(out_dir / matrix_cell.cell.label, ".cell.json").write_text(
        json.dumps(record, indent=1)
    )
    return record


def run_matrix(  ## Roda as células na ordem do plano; as que falharem ou forem descartadas são refeitas uma vez, no fim.
    cells: Sequence[MatrixCell],
    out_dir: Path,
    *,
    stress: dict | None = None,
    scope: bool = True,
    cooling: dict | None = None,
    sampler_cpu: str | None = None,
) -> list[dict]:
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "ordem.json").write_text(json.dumps([c.cell.label for c in cells], indent=1))
    plataforma = out_dir / "plataforma.json"
    if not plataforma.exists():
        plataforma.write_text(json.dumps(platform_meta(), indent=1))
    records = {}
    for attempt in (1, 2):
        for number, matrix_cell in enumerate(cells, 1):
            name = matrix_cell.cell.label
            if attempt == 2 and records.get(name, {}).get("ok") and records[name]["valid"]:
                continue
            record = already_valid(out_dir, matrix_cell.cell) or run_matrix_cell(
                matrix_cell,
                out_dir,
                stress=stress or {},
                scope=scope,
                cooling=cooling,
                sampler_cpu=sampler_cpu,
            )
            records[name] = record
            flag = (
                "ok"
                if record["ok"] and record["valid"]
                else f"DESCARTADA ({record['motivo'] or 'falhou'})"
            )
            temp = record["after"]["temp_c"]
            print(
                f"[{attempt}:{number}/{len(cells)}] {name} {flag} {record['seconds']} s {temp} °C",
                flush=True,
            )
    return list(records.values())


def canary_durations(  ## `calls` chamadas de cada canário (CPU e memória), cronometradas uma a uma, em µs.
    calls: int, buffer: np.ndarray
) -> dict[str, list[float]]:
    out = {"cpu_us": [], "mem_us": []}
    for _ in range(calls):
        start = time.perf_counter_ns()
        cpu_canary(100_000)
        out["cpu_us"].append((time.perf_counter_ns() - start) / 1e3)
        start = time.perf_counter_ns()
        mem_canary(buffer, 20)
        out["mem_us"].append((time.perf_counter_ns() - start) / 1e3)
    return out


def major_faults(  ## As faltas de página maiores do próprio processo até agora.
) -> int:
    return resource.getrusage(resource.RUSAGE_SELF).ru_majflt


def stressed_latency(  ## Carrega, aquece, roda os canários, cronometra as chamadas (contando as faltas maiores do laço) e roda os canários de novo.
    config_dir: Path,
    batch_size: int,
    n_calls: int,
    warmup: int,
    canary_calls: int,
    predictor: str = "pipeline",
) -> tuple[np.ndarray, dict]:
    X = np.load(config_dir / "X_test.npy")
    buffer = canary_buffer(CANARY_MIB)
    with threadpool_limits(1):
        predict = load_predict(config_dir, predictor)
        for batch in make_batches(X, batch_size, warmup):
            predict(batch)
        before = canary_durations(canary_calls, buffer)
        faults = major_faults()
        started = time.monotonic_ns()
        durations, cpu_ns = timed_calls(predict, make_batches(X, batch_size, n_calls))
        finished = time.monotonic_ns()
        faults = major_faults() - faults
        after = canary_durations(canary_calls, buffer)
        info = threadpool_info()
    return durations[None, :], {
        "batch_size": batch_size,
        "preditor": predictor,
        "t0_ns": started,
        "t1_ns": finished,
        "cpu_ns": cpu_ns,
        "faltas_de_pagina_maiores": faults,
        "canario": {
            "cpu_antes_us": before["cpu_us"],
            "mem_antes_us": before["mem_us"],
            "cpu_depois_us": after["cpu_us"],
            "mem_depois_us": after["mem_us"],
        },
        "threadpool_info": info,
    }


def capacity_in_process(  ## A varredura de taxa em processo: carrega, aquece e mede cada taxa numa janela, com uma pausa entre as janelas.
    config_dir: Path,
    grid: list[float],
    window_s: float,
    refine_steps: int,
    arrivals: str,
    predictor: str = "pipeline",
) -> dict:
    X = np.load(config_dir / "X_test.npy")
    with threadpool_limits(1):
        predict = load_predict(config_dir, predictor)
        for batch in make_batches(X, 1, 200):
            predict(batch)

        def measure(rate: float) -> dict:  ## Uma janela e a pausa depois dela.
            row = measure_in_process(predict, X, rate, window_s, arrivals)
            time.sleep(1.0)
            return row

        rows = sweep(measure, grid, refine_steps)
    return {
        "preditor": predictor,
        "janela_s": window_s,
        "chegadas": arrivals,
        "taxas": rows,
        "capacidade_rps": capacity(rows),
    }


def capacity_http(  ## A varredura de taxa via HTTP: sobe um servidor novo, aquece com pedidos um a um e mede cada taxa com conexões persistentes.
    bundle: Path,
    model: str,
    port: int,
    server_cpu: str | None,
    client_cpu: str | None,
    connections: int,
    grid: list[float],
    window_s: float,
    refine_steps: int,
    arrivals: str,
) -> dict:
    X = np.load(bundle / "configs" / model / "X_test.npy").astype("<f8")
    headers = {
        "Content-Type": "application/octet-stream",
        "X-Rows": "1",
        "X-Cols": str(X.shape[1]),
    }
    request = http_request("/predict", X[:1].tobytes(), headers)
    server = start_server(bundle, model, port, server_cpu)
    if client_cpu:
        os.sched_setaffinity(0, {int(client_cpu)})
    try:
        conn, meta, threads = connect_and_check(port, server)
        for i in range(200):
            conn.request(
                "POST", "/predict", body=X[i % len(X) : i % len(X) + 1].tobytes(), headers=headers
            )
            conn.getresponse().read()
        conn.close()

        def measure(
            rate: float,
        ) -> dict:  ## Uma janela e a pausa para o servidor terminar o que ficou em andamento.
            row = measure_http(port, request, rate, window_s, connections, arrivals)
            time.sleep(2.0)
            return row

        rows = sweep(measure, grid, refine_steps)
    finally:
        stop_server(server)
    return {
        "janela_s": window_s,
        "chegadas": arrivals,
        "conexoes": connections,
        "threads": threads,
        "versions": meta["versions"],
        "taxas": rows,
        "capacidade_rps": capacity(rows),
    }


def child_main(  ## O ponto de entrada do filho de uma célula: mede e grava `<prefixo>.npy` (se houver durações) e `<prefixo>.result.json`.
    args: argparse.Namespace,
) -> None:
    prefix = Path(args.out)
    prefix.parent.mkdir(parents=True, exist_ok=True)
    if args.kind == "latency":
        durations, result = stressed_latency(
            Path(args.config_dir),
            args.batch_size,
            args.n_calls,
            args.warmup,
            args.canary_calls,
            args.predictor,
        )
        np.save(sibling(prefix, ".npy"), durations)
    elif args.kind == "canary":
        result = {"canario": canary_durations(args.calls, canary_buffer(CANARY_MIB))}
    else:
        grid = rate_grid(args.rate_min, args.rate_max, args.rate_points)
        common = (grid, args.window, args.refine_steps, args.arrivals)
        if args.kind == "capacity-in-process":
            result = capacity_in_process(Path(args.config_dir), *common, args.predictor)
        else:
            result = capacity_http(
                Path(args.bundle),
                args.model,
                args.port,
                args.server_cpu,
                args.client_cpu,
                args.connections,
                *common,
            )
    result["pid"] = os.getpid()
    sibling(prefix, ".result.json").write_text(json.dumps(result, indent=1))


def check_manipulation(  ## A verificação de manipulação de um canário: ordem relaxada (tolerância de 2%) até o penúltimo nível; o último acima do penúltimo e pelo menos 10% acima do primeiro.
    medians: Sequence[float],
    tolerance: float = MANIPULATION_TOLERANCE,
    min_top: float = MANIPULATION_MIN_TOP,
) -> dict:
    v = list(medians)
    relaxed = all(v[k] <= v[k + 1] * (1 + tolerance) for k in range(len(v) - 2))
    top_above = v[-1] > v[-2]
    clearly = v[-1] >= v[0] * min_top
    return {
        "ordem_relaxada": relaxed,
        "ultimo_acima_do_penultimo": top_above,
        "ultimo_claramente_acima_do_primeiro": clearly,
        "razoes": [x / v[0] for x in v],
    }


def manipulation_verdict(  ## Passa se a ordem relaxada vale nos dois canários e algum deles tem o último nível acima do penúltimo e claramente acima do primeiro.
    checks: dict[str, dict],
) -> bool:
    relaxed = all(c["ordem_relaxada"] for c in checks.values())
    top = any(
        c["ultimo_acima_do_penultimo"] and c["ultimo_claramente_acima_do_primeiro"]
        for c in checks.values()
    )
    return relaxed and top


def analyze_manipulation(  ## A mediana de cada canário por nível (todas as chamadas dos processos válidos), as razões contra o nível sem carga e o veredito; grava o json da verificação.
    directory: Path, order: Sequence[str] = MANIPULATION_ORDER
) -> dict:
    cells = load_cells(directory / MANIPULATION, f"{MANIPULATION}__")
    calls: dict[str, dict[str, list[float]]] = {}
    for name, cell in cells.items():
        level = name.split("__")[1]
        for canary, values in cell["result"]["canario"].items():
            calls.setdefault(level, {}).setdefault(canary, []).extend(values)
    medians = {
        level: {canary: float(np.median(v)) for canary, v in by_canary.items()}
        for level, by_canary in calls.items()
    }
    missing = [level for level in order if level not in medians]
    summary = {"medianas_us": medians, "ordem_verificada": list(order), "faltam": missing}
    if missing:
        summary["passou"] = False
    else:
        checks = {
            canary: check_manipulation([medians[level][canary] for level in order])
            for canary in ("cpu_us", "mem_us")
        }
        summary |= {"verificacoes": checks, "passou": manipulation_verdict(checks)}
    (directory / CHECK_FILE).write_text(json.dumps(summary, indent=1))
    return summary


def canary_median(  ## A mediana das chamadas de um canário (antes e depois do laço) numa célula de latência.
    cell: dict, canary: str
) -> float:
    result = cell["result"]["canario"]
    return float(np.median(result[f"{canary}_antes_us"] + result[f"{canary}_depois_us"]))


def all_records(  ## Todos os registros de uma parte, válidos ou não (`<rótulo>.cell.json`; os de antes de refazer ficam em `.invalida.json`).
    directory: Path,
) -> list[dict]:
    return [json.loads(p.read_text()) for p in sorted(Path(directory).glob("*.cell.json"))]


def ratio_interval(  ## A razão p95(célula) / p95(referência) com IC95% por bootstrap de dois níveis independente nos dois grupos.
    reps: np.ndarray, base: np.ndarray, block: int, n_boot: int, seed: int = SEED
) -> tuple[float, float, float]:
    ratio = float(np.percentile(reps, 95) / np.percentile(base, 95))
    cell = bootstrap_stats(reps, block, n_boot, seed + 1)[:, 1]
    reference = bootstrap_stats(base, block, n_boot, seed)[:, 1]
    low, high = np.percentile(cell / reference, [2.5, 97.5])
    return ratio, float(low), float(high)


def analyze_latency_part(  ## Por configuração e condição (nível, perfil, lote): IC do p50, p95, p99 e média, a degradação contra a referência sem carga e sem limite do mesmo lote, os canários e as colunas de resposta; uma linha por processo; e a linha do tempo por segundo de cada processo.
    directory: Path, part: str, block: int = BLOCK, n_boot: int = 2000
) -> tuple[list[dict], list[dict], list[dict]]:
    part_dir = directory / part
    cells = load_cells(part_dir, f"{part}__")
    records = all_records(part_dir)
    groups: dict[tuple, list[tuple[dict, dict]]] = {}
    processes, timelines = [], []
    for name, cell in sorted(cells.items()):
        info = parse_label(name)
        key = (info["configuracao"], info["nivel"], info["perfil"], info["lote"])
        groups.setdefault(key, []).append((info, cell))
        durations = cell["durations_us"][0]
        if "t0_ns" in cell["result"]:
            timelines += [
                {"rotulo": name} | info | row
                for row in timeline(part_dir / name, durations, cell["result"]["t0_ns"])
            ]
        p50, p95, p99 = np.percentile(durations, [50, 95, 99])
        processes.append(
            {"rotulo": name}
            | info
            | {
                "chamadas": len(durations),
                "p50_us": p50,
                "p95_us": p95,
                "p99_us": p99,
                "media_us": durations.mean(),
                "canario_cpu_mediana_us": canary_median(cell, "cpu"),
                "canario_mem_mediana_us": canary_median(cell, "mem"),
                "temperatura_antes_c": cell["before"]["temp_c"],
                "temperatura_depois_c": cell["after"]["temp_c"],
                "throttled_antes": cell["before"]["throttled"],
                "throttled_depois": cell["after"]["throttled"],
                "taxa_mqtt_obtida_msg_s": cell.get("publicador", {}).get("taxa_obtida_msg_s"),
                "segundos": cell["seconds"],
            }
            | response_columns(cell)
            | resource_summary(part_dir / name)
        )
    failed: dict[tuple, int] = {}
    for record in records:
        if not record["ok"]:
            info = parse_label(record["label"])
            key = (info["configuracao"], info["nivel"], info["perfil"], info["lote"])
            failed[key] = failed.get(key, 0) + 1
    rows = []
    for key, members in groups.items():
        config, level, profile, batch = key
        reps = np.array([cell["durations_us"][0] for _, cell in members])
        line = {
            "configuracao": config,
            "nivel": level,
            "perfil": profile,
            "lote": batch,
            "processos": len(members),
            "processos_que_nao_terminaram": failed.get(key, 0),
            "chamadas_por_processo": reps.shape[1],
            "bloco": block,
        }
        if len(members) >= 2:
            report = interval_report(reps, block, n_boot)
            for stat in STATS:
                line[f"{stat}_us"] = report["estimativa"][stat]
                line[f"{stat}_ic95_inferior_us"] = report["inf"][stat]
                line[f"{stat}_ic95_superior_us"] = report["sup"][stat]
                line[f"{stat}_meia_largura_pct"] = report["meia_largura_pct"][stat]
            line["limite_meia_largura_p95_pct"] = LIMIT_PCT
            line["p95_dentro_do_limite"] = report["meia_largura_pct"]["p95"] <= LIMIT_PCT
        base_key = (config, BASELINE_LEVEL, BASELINE_PROFILE, batch)
        base = groups.get(base_key)
        if base and len(base) >= 2 and len(members) >= 2 and (batch == 1 or part != BATCH_SWEEP):
            base_reps = np.array([cell["durations_us"][0] for _, cell in base])
            ratio, low, high = ratio_interval(reps, base_reps, block, n_boot)
            line |= {
                "degradacao_p95": ratio,
                "degradacao_p95_ic95_inferior": low,
                "degradacao_p95_ic95_superior": high,
            }
            for canary in ("cpu", "mem"):
                here = np.median([canary_median(c, canary) for _, c in members])
                there = np.median([canary_median(c, canary) for _, c in base])
                line[f"canario_{canary}_razao"] = float(here / there)
        own = [
            p for p in processes if (p["configuracao"], p["nivel"], p["perfil"], p["lote"]) == key
        ]
        temps = [p["temperatura_antes_c"] for p in own if p["temperatura_antes_c"] is not None]
        line |= {
            "temperatura_antes_min_c": min(temps, default=None),
            "temperatura_antes_max_c": max(temps, default=None),
            "faltas_de_pagina_maiores_total": sum(p["faltas_de_pagina_maiores"] or 0 for p in own),
            "processos_com_throttling": sum(bool(p["throttling_durante"]) for p in own),
        }
        line |= condition_resources(own)
        rows.append(line)
    return rows, processes, timelines


def thermal_drift(  ## A regressão do log da mediana de cada canário contra a ordem de execução (por 100 células) e a temperatura inicial, com efeito fixo por condição; coeficientes com IC95%.
    processes: list[dict], starts: dict[str, float]
) -> list[dict]:
    rows = [p for p in processes if p["temperatura_antes_c"] is not None]
    if len(rows) < 5:
        return []
    order = np.argsort(np.argsort([starts.get(p["rotulo"], 0.0) for p in rows])) / 100
    keys = [(p["parte"], p["nivel"], p["perfil"], p["lote"], p["configuracao"]) for p in rows]
    conditions = sorted(set(keys))
    dummies = np.array([[float(k == c) for c in conditions[1:]] for k in keys])
    dummies = dummies.reshape(len(rows), len(conditions) - 1)
    temps = np.array([p["temperatura_antes_c"] for p in rows], dtype=float)
    design = np.column_stack([np.ones(len(rows)), order, temps, dummies])
    out = []
    for canary in ("cpu", "mem"):
        y = np.log([p[f"canario_{canary}_mediana_us"] for p in rows])
        coef, *_ = np.linalg.lstsq(design, y, rcond=None)
        dof = len(y) - np.linalg.matrix_rank(design)
        if dof <= 0:
            continue
        resid = y - design @ coef
        cov = resid @ resid / dof * np.linalg.pinv(design.T @ design)
        crit = stats.t.ppf(0.975, dof)
        for index, term in (
            (1, "ordem_de_execucao_por_100_celulas"),
            (2, "temperatura_inicial_por_grau_c"),
        ):
            se = float(np.sqrt(cov[index, index]))
            out.append(
                {
                    "canario": canary,
                    "termo": term,
                    "efeito_no_log": float(coef[index]),
                    "ic95_inferior": float(coef[index] - crit * se),
                    "ic95_superior": float(coef[index] + crit * se),
                    "efeito_pct": float(100 * np.expm1(coef[index])),
                    "celulas": len(y),
                    "condicoes": len(conditions),
                }
            )
    return out


def analyze_capacity_part(  ## A curva de cada processo (uma linha por taxa) e, por configuração, a capacidade mediana, mínima e máxima entre processos, contra a meta e a faixa das outras convenções de janela.
    directory: Path, part: str
) -> tuple[list[dict], list[dict]]:
    cells = load_cells(directory / part, f"{part}__")
    curve, by_config = [], {}
    for name, cell in sorted(cells.items()):
        _, config, process = name.split("__")
        result = cell["result"]
        for row in result["taxas"]:
            curve.append({"configuracao": config, "processo": process} | row)
        by_config.setdefault(config, []).append(result["capacidade_rps"])
    low, high = CAPACITY_TARGET_RANGE_PPS
    rows = []
    for config, values in by_config.items():
        known = [v for v in values if v is not None]
        median = float(np.median(known)) if known else None
        rows.append(
            {
                "configuracao": config,
                "processos": len(values),
                "capacidade_mediana_rps": median,
                "capacidade_minima_rps": min(known, default=None),
                "capacidade_maxima_rps": max(known, default=None),
                "meta_pps": CAPACITY_TARGET_PPS,
                "faixa_da_meta_inferior_pps": low,
                "faixa_da_meta_superior_pps": high,
                "capacidade_sobre_meta": None if median is None else median / CAPACITY_TARGET_PPS,
            }
        )
    return rows, curve


def analyze(  ## Analisa as partes que existirem em `directory`, grava os CSVs e o `resumo.json` e devolve o resumo.
    directory: Path, block: int = BLOCK, n_boot: int = 2000
) -> dict:
    directory = Path(directory)
    summary = {}
    if (directory / MANIPULATION).is_dir():
        summary[MANIPULATION] = analyze_manipulation(directory)
    drift_rows, starts = [], {}
    for part in LATENCY_PARTS:
        if not (directory / part).is_dir():
            continue
        rows, processes, timelines = analyze_latency_part(directory, part, block, n_boot)
        write_csv(directory / f"{part}_por_condicao.csv", rows)
        write_csv(directory / f"{part}_por_processo.csv", processes)
        write_csv(directory / f"{part}_linha_do_tempo.csv", timelines)
        summary[part] = {"por_condicao": rows}
        if part != BATCH_SWEEP:
            starts |= {r["label"]: r.get("started", 0.0) for r in all_records(directory / part)}
            drift_rows += processes
    drift = thermal_drift(drift_rows, starts)
    if drift:
        write_csv(directory / "deriva_termica.csv", drift)
        summary["deriva_termica"] = drift
    for part in CAPACITY_PARTS:
        if not (directory / part).is_dir():
            continue
        rows, curve = analyze_capacity_part(directory, part)
        write_csv(directory / f"{part}_por_configuracao.csv", rows)
        write_csv(directory / f"{part}_curva.csv", curve)
        summary[part] = {"por_configuracao": rows}
    (directory / "resumo.json").write_text(json.dumps(summary, indent=1, default=str))
    return summary


def summary_lines(  ## Uma linha legível por resultado.
    summary: dict,
) -> list[str]:
    lines = []
    check = summary.get(MANIPULATION)
    if check:
        lines.append(f"{MANIPULATION} | passou = {check['passou']} | faltam {check['faltam']}")
    for part in (LOAD_LEVELS, DEVICE_PROFILES, BATCH_SWEEP):
        for r in summary.get(part, {}).get("por_condicao", []):
            if "p95_us" not in r:
                continue
            ratio = r.get("degradacao_p95")
            lines.append(
                f"{part} | {r['configuracao']} | {r['nivel']} | {r['perfil']} | lote {r['lote']}"
                f" | p95 {r['p95_us']:.1f} µs (meia-largura {r['p95_meia_largura_pct']:.2f}%)"
                + ("" if ratio is None else f" | degradação {ratio:.3f}")
            )
    for part in CAPACITY_PARTS:
        for r in summary.get(part, {}).get("por_configuracao", []):
            lines.append(
                f"{part} | {r['configuracao']} | capacidade mediana {r['capacidade_mediana_rps']} req/s"
                f" (meta {r['meta_pps']:.0f})"
            )
    return lines


def delegated_controllers(  ## Os controladores do cgroup que o systemd do usuário delega aos escopos.
) -> set[str]:
    uid = os.getuid()
    path = Path(
        f"/sys/fs/cgroup/user.slice/user-{uid}.slice/user@{uid}.service/cgroup.controllers"
    )
    try:
        return set(path.read_text().split())
    except OSError:
        return set()


def claim_predictor(  ## Recusa misturar preditores numa pasta: as células válidas de um seriam reaproveitadas pelo outro. Só o direto deixa marca.
    part_dir: Path, predictor: str
) -> None:
    marker = part_dir / PREDICTOR_FILE
    measured = part_dir.is_dir() and any(part_dir.glob("*.cell.json"))
    before = marker.read_text().strip() if marker.exists() else ("pipeline" if measured else None)
    if before not in (None, predictor):
        sys.exit(f"{part_dir} já tem células do preditor {before}; use outra pasta (--out)")
    if predictor != "pipeline":
        part_dir.mkdir(parents=True, exist_ok=True)
        marker.write_text(predictor + "\n")


def preflight(  ## Recusa começar sem as ferramentas dos níveis, sem o controlador `cpu` para as cotas ou sem a verificação de manipulação aprovada.
    cells: Sequence[MatrixCell], out: Path, *, need_check: bool
) -> None:
    missing = missing_tools([LEVELS_BY_NAME[c.level] for c in cells])
    if missing:
        sys.exit(f"faltam ferramentas no PATH: {missing} (sudo apt install stress-ng mosquitto)")
    quotas = any("CPUQuota" in p for c in cells for p in c.cell.properties)
    if quotas and "cpu" not in delegated_controllers():
        sys.exit("o controlador cpu não está delegado ao usuário; as cotas de CPU não valeriam")
    if need_check:
        path = out / CHECK_FILE
        if not path.exists() or not json.loads(path.read_text()).get("passou"):
            sys.exit(
                f"a verificação de manipulação não passou ou não existe ({path}); a matriz não começa"
            )


def add_capacity_options(  ## As opções da varredura de taxa.
    parser: argparse.ArgumentParser,
) -> None:
    parser.add_argument("--window", type=float, default=10.0, help="segundos por taxa")
    parser.add_argument("--rate-min", type=float, default=10.0)
    parser.add_argument("--rate-max", type=float, default=20_000.0)
    parser.add_argument("--rate-points", type=int, default=12)
    parser.add_argument("--refine-steps", type=int, default=5)
    parser.add_argument("--arrivals", choices=["constante", "poisson"], default="constante")


def build_parser(  ## O parser de `python -m edge_bench.matrix`.
) -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="python -m edge_bench.matrix")
    sub = parser.add_subparsers(dest="command", required=True)
    parts = {
        "verificacao-de-manipulacao": CHECK_PROCESSES,
        "niveis-de-carga": PROCESSES,
        "perfis-de-dispositivo": PROCESSES,
        "lotes-sem-carga": PROCESSES,
        "capacidade-em-processo": CAPACITY_PROCESSES,
        "capacidade-http-loopback": CAPACITY_PROCESSES,
    }
    for name, processes in parts.items():
        run = sub.add_parser(name)
        run.add_argument("--bundle", type=Path, default=DEFAULT_BUNDLE)
        run.add_argument("--out", type=Path, default=DEFAULT_OUT)
        run.add_argument("--config", action="append", help="repetível; padrão: as 7 LowVariance")
        run.add_argument("--processes", type=int, default=processes)
        run.add_argument("--worker-cpus", default="2", help="núcleo do worker ou do servidor")
        run.add_argument("--stress-cpus", default=STRESS_CPUS)
        run.add_argument("--mqtt-port", type=int, default=MQTT_PORT)
        run.add_argument(
            "--settle",
            type=float,
            default=SETTLE_S,
            help="segundos para os estressores assentarem",
        )
        run.add_argument(
            "--no-scope", action="store_true", help="sem systemd-run (só fora do rasp)"
        )
        run.add_argument("--skip-platform-check", action="store_true")
        run.add_argument("--no-analyze", action="store_true", help="só mede; `analyze` no PC")
        run.add_argument(
            "--cool-to",
            type=float,
            help="antes de cada célula, esperar a temperatura cair até este valor (°C); padrão: sem espera",
        )
        run.add_argument(
            "--cool-max-wait", type=float, default=600.0, help="espera máxima por célula (s)"
        )
    for name in ("niveis-de-carga", "perfis-de-dispositivo"):
        sub.choices[name].add_argument("--n-calls", type=int, default=10_000)
        sub.choices[name].add_argument("--warmup", type=int, default=200)
        sub.choices[name].add_argument("--skip-manipulation-check", action="store_true")
        sub.choices[name].add_argument(
            "--sampler",
            action="store_true",
            help="liga o medidor (memória, temperatura e frequência a cada 1 s) em cada célula",
        )
        sub.choices[name].add_argument(
            "--sampler-cpu",
            default="1",
            help="núcleo do medidor, fora do worker e dos estressores",
        )
        sub.choices[name].add_argument(
            "--batch",
            type=int,
            action="append",
            choices=list(ALL_BATCH_CALLS),
            help="repetível; padrão: só 1 (B = 1 usa --n-calls e --warmup)",
        )
    sub.choices["verificacao-de-manipulacao"].add_argument(
        "--calls", type=int, default=CHECK_CANARY_CALLS
    )
    sub.choices["niveis-de-carga"].add_argument(
        "--level", action="append", choices=list(LEVELS_BY_NAME)
    )
    sub.choices["perfis-de-dispositivo"].add_argument(
        "--profile", action="append", choices=list(PROFILES_BY_NAME)
    )
    for name in ("capacidade-em-processo", "capacidade-http-loopback"):
        add_capacity_options(sub.choices[name])
    for name in ("lotes-sem-carga", "capacidade-em-processo"):
        sub.choices[name].add_argument(
            "--predictor",
            choices=PREDICTORS,
            default="pipeline",
            help="direto: árvore ou LDA sem o scikit-learn na chamada (conferido contra o Pipeline)",
        )
    sub.choices["lotes-sem-carga"].add_argument(
        "--batch",
        type=int,
        action="append",
        choices=list(ALL_BATCH_CALLS),
        help="repetível; padrão: 32, 1024 e 18925",
    )
    sub.choices["capacidade-http-loopback"].add_argument("--client-cpu", default="3")
    sub.choices["capacidade-http-loopback"].add_argument("--port", type=int, default=8769)
    sub.choices["capacidade-http-loopback"].add_argument("--connections", type=int, default=32)
    analysis = sub.add_parser("analyze")
    analysis.add_argument("--out", type=Path, default=DEFAULT_OUT)
    analysis.add_argument("--block", type=int, default=BLOCK)
    analysis.add_argument("--n-boot", type=int, default=2000)
    child = sub.add_parser("child")
    child.add_argument(
        "kind", choices=["latency", "canary", "capacity-in-process", "capacity-http"]
    )
    child.add_argument("--out", type=Path, required=True)
    child.add_argument("--config-dir")
    child.add_argument("--batch-size", type=int, default=1)
    child.add_argument("--n-calls", type=int, default=10_000)
    child.add_argument("--warmup", type=int, default=200)
    child.add_argument("--canary-calls", type=int, default=CELL_CANARY_CALLS)
    child.add_argument("--calls", type=int, default=CHECK_CANARY_CALLS)
    child.add_argument("--bundle")
    child.add_argument("--model")
    child.add_argument("--port", type=int, default=8769)
    child.add_argument("--predictor", choices=PREDICTORS, default="pipeline")
    child.add_argument("--connections", type=int, default=32)
    child.add_argument("--server-cpu")
    child.add_argument("--client-cpu")
    add_capacity_options(child)
    return parser


def plan_for(  ## O plano e a pasta da parte pedida na linha de comando.
    args: argparse.Namespace,
) -> tuple[str, list[MatrixCell]]:
    configs = args.config or CONFIGS
    configs_dir = args.bundle / "configs"
    common = {"processes": args.processes}
    sweep_options = {}
    if args.command.startswith("capacidade"):
        sweep_options = {
            "window_s": args.window,
            "rate_min": args.rate_min,
            "rate_max": args.rate_max,
            "rate_points": args.rate_points,
            "refine_steps": args.refine_steps,
            "arrivals": args.arrivals,
        }
    if args.command == "verificacao-de-manipulacao":
        return MANIPULATION, plan_manipulation_check(
            calls=args.calls, cpus=args.worker_cpus, **common
        )
    if args.command == "niveis-de-carga":
        levels = args.level or tuple(level.name for level in LEVELS)
        return LOAD_LEVELS, plan_load_levels(
            configs_dir,
            configs,
            levels,
            n_calls=args.n_calls,
            warmup=args.warmup,
            cpus=args.worker_cpus,
            sampler=args.sampler,
            batches=args.batch or (1,),
            **common,
        )
    if args.command == "perfis-de-dispositivo":
        profiles = args.profile or tuple(profile.name for profile in PROFILES)
        return DEVICE_PROFILES, plan_device_profiles(
            configs_dir,
            configs,
            profiles,
            n_calls=args.n_calls,
            warmup=args.warmup,
            cpus=args.worker_cpus,
            sampler=args.sampler,
            batches=args.batch or (1,),
            **common,
        )
    if args.command == "lotes-sem-carga":
        batches = {b: ALL_BATCH_CALLS[b] for b in args.batch} if args.batch else BATCH_CALLS
        return BATCH_SWEEP, plan_batch_sweep(
            configs_dir,
            configs,
            batches,
            cpus=args.worker_cpus,
            predictor=args.predictor,
            **common,
        )
    if args.command == "capacidade-em-processo":
        return CAPACITY_IN_PROCESS, plan_capacity_in_process(
            configs_dir,
            configs,
            cpus=args.worker_cpus,
            predictor=args.predictor,
            **common,
            **sweep_options,
        )
    return CAPACITY_HTTP, plan_capacity_http(
        args.bundle,
        configs,
        server_cpu=args.worker_cpus,
        client_cpu=args.client_cpu,
        port=args.port,
        connections=args.connections,
        **common,
        **sweep_options,
    )


def main(  ## `python -m edge_bench.matrix <parte>|analyze`: mede uma parte no rasp ou analisa no PC; `child` é o filho de uma célula.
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
        part, cells = plan_for(args)
        need_check = part in (LOAD_LEVELS, DEVICE_PROFILES) and not args.skip_manipulation_check
        preflight(cells, args.out, need_check=need_check)
        claim_predictor(args.out / part, getattr(args, "predictor", "pipeline"))
        stress = {"cpus": args.stress_cpus, "mqtt_port": args.mqtt_port, "settle_s": args.settle}
        cooling = (
            None
            if args.cool_to is None
            else {"target_c": args.cool_to, "max_wait_s": args.cool_max_wait}
        )
        sampler_cpu = args.sampler_cpu if getattr(args, "sampler", False) else None
        run_matrix(
            cells,
            args.out / part,
            stress=stress,
            scope=not args.no_scope,
            cooling=cooling,
            sampler_cpu=sampler_cpu,
        )
        if part == MANIPULATION:
            check = analyze_manipulation(args.out)
            print(f"verificação de manipulação: passou = {check['passou']}")
            if not check["passou"]:
                sys.exit(1)
        if args.no_analyze:
            return
        summary = analyze(args.out)
    for line in summary_lines(summary):
        print(line)


if __name__ == "__main__":
    main()
