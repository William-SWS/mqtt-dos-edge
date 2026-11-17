import json
from pathlib import Path
import socket

import numpy as np
import pytest

from edge_bench.isolated_round import (
    CONFIGS,
    HTTP,
    IN_PROCESS,
    MEMORY,
    MODULE,
    NULL,
    analyze,
    analyze_latency,
    analyze_memory,
    plan_http,
    plan_in_process,
    plan_memory,
)
from edge_bench.metrics import CgroupError, CgroupV2
from edge_bench.validation import MIB, run_plan
from test_validation import fake_cell

TREE = "LowVariance__DecisionTree"
SENSORS = {"temp_c": 60.0, "freq_khz": 1_800_000, "throttled": "0x0"}


def sensed_cell(  ## Uma célula pronta com os sensores e o tempo que o `run_cell` grava.
    directory: Path, label: str, durations_us: np.ndarray | None = None, result: dict | None = None
) -> None:
    extra = {"before": SENSORS, "after": SENSORS, "seconds": 1.0}
    if durations_us is None:
        directory.mkdir(parents=True, exist_ok=True)
        record = {"label": label, "ok": True, "valid": True, "result": result} | extra
        (directory / f"{label}.cell.json").write_text(json.dumps(record))
    else:
        fake_cell(directory, label, durations_us, result, **extra)


def free_port() -> int:  ## Uma porta TCP livre no loopback.
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def test_plans_cover_every_configuration_with_descriptive_labels(tmp_path: Path):
    in_process = plan_in_process(tmp_path)
    assert len(in_process) == len(CONFIGS) * 6 == 42
    assert in_process == plan_in_process(tmp_path)
    assert [c.label for c in in_process] != sorted(c.label for c in in_process)
    assert "latencia_em_processo__LowVariance-RandomForest__processo03" in {
        c.label for c in in_process
    }
    assert all(c.cpus == "2" and not c.sampler for c in in_process)

    http = plan_http(tmp_path / "bundle")
    assert len(http) == 42 and all(c.cpus == "2,3" and c.module == MODULE for c in http)
    child = http[0].child
    assert child[child.index("--server-cpu") + 1] == "2"
    assert child[child.index("--client-cpu") + 1] == "3"

    memory = plan_memory(tmp_path)
    assert len(memory) == 48 and all(c.sampler for c in memory)
    nulls = [c for c in memory if f"__{NULL}__" in c.label]
    assert len(nulls) == 6 and all("--null" in c.child for c in nulls)


def test_analyze_latency_checks_the_half_width_against_the_limit(tmp_path: Path):
    rng = np.random.default_rng(0)
    for i in range(1, 7):
        sensed_cell(
            tmp_path / IN_PROCESS,
            f"{IN_PROCESS}__estavel__processo{i:02d}",
            1000 + rng.normal(0, 5, 3000),
        )
        sensed_cell(
            tmp_path / IN_PROCESS,
            f"{IN_PROCESS}__instavel__processo{i:02d}",
            rng.lognormal(7, 0.8, 3000) * (1 + 0.3 * i),
        )
    configs, processes = analyze_latency(tmp_path, IN_PROCESS, block=10, n_boot=100)
    rows = {r["configuracao"]: r for r in configs}
    assert rows["estavel"]["p95_dentro_do_limite"]
    assert not rows["instavel"]["p95_dentro_do_limite"]
    for r in configs:
        assert r["processos"] == 6 and r["bloco"] == 10
        assert r["p95_ic95_inferior_us"] <= r["p95_us"] <= r["p95_ic95_superior_us"]
    assert len(processes) == 12 and processes[0]["temperatura_antes_c"] == 60.0


def test_analyze_memory_subtracts_the_null_median_and_checks_the_sampled_peak(tmp_path: Path):
    for i, (pss, peak) in enumerate([(80, 90), (82, 92), (81, 91)], 1):
        sensed_cell(
            tmp_path / MEMORY,
            f"{MEMORY}__{NULL}__processo{i:02d}",
            result={
                "pss_b": pss * MIB,
                "uss_b": 70 * MIB,
                "maxrss_b": 95 * MIB,
                "peak_b": peak * MIB,
                "reset_ok": True,
                "t0_ns": 10,
                "t1_ns": 20,
            },
        )
    name = f"{MEMORY}__LowVariance-RandomForest__processo01"
    sensed_cell(
        tmp_path / MEMORY,
        name,
        result={
            "pss_b": 85 * MIB,
            "uss_b": 75 * MIB,
            "maxrss_b": 99 * MIB,
            "peak_b": 100 * MIB,
            "reset_ok": True,
            "t0_ns": 10,
            "t1_ns": 20,
        },
    )
    samples = [(5, 120), (12, 95), (18, 98), (25, 130)]
    (tmp_path / MEMORY / f"{name}.resources.ndjson").write_text(
        "\n".join(
            json.dumps({"type": "sample", "t_ns": t, "cg_mem_current_b": mib * MIB})
            for t, mib in samples
        )
    )
    configs, processes = analyze_memory(tmp_path)
    forest = next(p for p in processes if p["configuracao"] == "LowVariance-RandomForest")
    assert forest["delta_pss_mib"] == pytest.approx(85 - 81)
    assert forest["delta_pico_mib"] == pytest.approx(100 - 91)
    assert forest["amostras_na_janela"] == 2 and forest["maximo_amostrado_mib"] == 98
    assert forest["lacuna_pico_amostrado_pct"] == pytest.approx(2.0)
    null = next(r for r in configs if r["configuracao"] == NULL)
    assert null["pss_mib_amplitude"] == pytest.approx(2.0)
    assert null["delta_pss_mib_mediana"] == pytest.approx(0.0)


def test_in_process_round_end_to_end(config_dir: Path, tmp_path: Path):
    out = tmp_path / "rodada"
    cells = plan_in_process(
        config_dir.parent, (TREE,), processes=3, n_calls=40, warmup=5, cpus=None
    )
    records = run_plan(cells, out / IN_PROCESS, scope=False, sampler_cpu=None)
    assert len(records) == 3 and all(r["ok"] and r["valid"] for r in records)
    summary = analyze(out, block=10, n_boot=50)
    (row,) = summary[IN_PROCESS]["por_configuracao"]
    assert row["configuracao"] == "LowVariance-DecisionTree" and row["processos"] == 3
    assert row["chamadas_por_processo"] == 40
    assert (out / f"{IN_PROCESS}_por_configuracao.csv").exists()
    assert (out / f"{IN_PROCESS}_por_processo.csv").exists()


def test_http_round_end_to_end_checks_the_predictions(bundle_dir: Path, tmp_path: Path):
    out = tmp_path / "rodada"
    cells = plan_http(
        bundle_dir,
        (TREE,),
        processes=2,
        n_calls=30,
        warmup=5,
        server_cpu=None,
        client_cpu=None,
        port=free_port(),
    )
    records = run_plan(cells, out / HTTP, scope=False, sampler_cpu=None)
    assert all(r["ok"] and r["valid"] for r in records), [r["label"] for r in records]
    assert records[0]["result"]["threads"] in ([], [1])
    assert np.load(out / HTTP / f"{records[0]['label']}.npy").shape == (1, 30)
    summary = analyze(out, block=10, n_boot=50)
    assert summary[HTTP]["por_configuracao"][0]["processos"] == 2


def test_memory_child_resets_the_peak_and_reads_pss(config_dir: Path, tmp_path: Path):
    try:
        CgroupV2().close()
    except CgroupError as error:
        pytest.skip(f"sem controlador memory neste cgroup: {error}")
    cells = plan_memory(config_dir.parent, (TREE,), processes=1, n_calls=20, warmup=5, cpus=None)
    cells = [
        c._replace(sampler=False) for c in cells
    ]  # sem escopo, o medidor não teria o que seguir
    records = run_plan(cells, tmp_path / MEMORY, scope=False, sampler_cpu=None)
    assert all(r["ok"] for r in records)
    for record in records:
        assert record["result"]["pss_b"] > 0 and record["result"]["peak_b"] > 0
