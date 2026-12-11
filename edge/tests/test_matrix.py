import json
import os
from pathlib import Path

import numpy as np
import pytest

from edge_bench.isolated_round import CONFIGS
from edge_bench.matrix import (
    BATCH_SWEEP,
    CAPACITY_HTTP,
    CAPACITY_IN_PROCESS,
    CHECK_FILE,
    LOAD_LEVELS,
    MANIPULATION,
    MatrixCell,
    analyze,
    analyze_manipulation,
    build_parser,
    check_manipulation,
    condition_resources,
    cool_down,
    discard_reasons,
    manipulation_verdict,
    parse_label,
    plan_batch_sweep,
    plan_capacity_http,
    plan_capacity_in_process,
    plan_device_profiles,
    plan_load_levels,
    plan_manipulation_check,
    preflight,
    resource_summary,
    run_matrix,
    thermal_drift,
    timeline,
)
from edge_bench.stress import (
    BASELINE_LEVEL,
    BASELINE_PROFILE,
    LEVELS,
    LEVELS_BY_NAME,
    MANIPULATION_ORDER,
    PROFILES,
    PROFILES_BY_NAME,
    Level,
    Stressors,
    missing_tools,
    scope_properties,
)
from test_isolated_round import free_port
from test_validation import fake_cell

TREE = "LowVariance__DecisionTree"
SENSORS = {"temp_c": 60.0, "freq_khz": 1_800_000, "throttled": "0x0"}


def canary_result(  ## O resultado de uma célula de latência com os canários em torno de `cpu` e `mem` µs.
    cpu: float, mem: float, faults: int = 0
) -> dict:
    return {
        "faltas_de_pagina_maiores": faults,
        "canario": {
            "cpu_antes_us": [cpu] * 5,
            "mem_antes_us": [mem] * 5,
            "cpu_depois_us": [cpu] * 5,
            "mem_depois_us": [mem] * 5,
        },
    }


def test_levels_are_declared_once():
    names = [level.name for level in LEVELS]
    assert len(names) == len(set(names)) == 8
    assert names[0] == BASELINE_LEVEL and LEVELS_BY_NAME[BASELINE_LEVEL] == Level(BASELINE_LEVEL)
    rates = sorted(level.mqtt_rate for level in LEVELS if level.mqtt_rate)
    assert rates == [130, 2000]
    assert set(MANIPULATION_ORDER) <= set(names) and MANIPULATION_ORDER[0] == BASELINE_LEVEL
    assert all(level.mqtt_rate is None for level in LEVELS if level.name in MANIPULATION_ORDER)
    assert PROFILES[0].name == BASELINE_PROFILE and len(PROFILES) == 4
    assert len(PROFILES_BY_NAME) == 4
    assert scope_properties(PROFILES_BY_NAME[BASELINE_PROFILE]) == ()
    assert scope_properties(PROFILES[3]) == ("CPUQuota=20%", "MemoryMax=256M")
    assert scope_properties(PROFILES[1]) == ("MemoryMax=1024M",)
    assert missing_tools([LEVELS_BY_NAME[BASELINE_LEVEL]]) == []


def test_manipulation_check_relaxed_order():
    passing = check_manipulation([100, 99, 101, 103, 130])
    assert passing["ordem_relaxada"] and passing["ultimo_claramente_acima_do_primeiro"]
    assert passing["razoes"][-1] == pytest.approx(1.3)
    flat = check_manipulation([100, 100, 100, 100, 100.5])
    assert flat["ordem_relaxada"] and not flat["ultimo_claramente_acima_do_primeiro"]
    inverted = check_manipulation([100, 120, 100, 100, 130])
    assert not inverted["ordem_relaxada"]
    top_not_above = check_manipulation([100, 105, 110, 140, 135])
    assert not top_not_above["ultimo_acima_do_penultimo"]
    assert manipulation_verdict({"cpu_us": flat, "mem_us": passing})
    assert not manipulation_verdict({"cpu_us": flat, "mem_us": flat})
    assert not manipulation_verdict({"cpu_us": inverted, "mem_us": passing})
    assert not manipulation_verdict({"cpu_us": flat, "mem_us": top_not_above})


def test_matrix_batch_sweep_only_without_load(tmp_path: Path):
    plans = [
        plan_load_levels(tmp_path),
        plan_device_profiles(tmp_path),
        plan_batch_sweep(tmp_path),
    ]
    load, profiles, batches = plans
    assert len(load) == len(CONFIGS) * len(LEVELS) * 6
    assert len(profiles) == len(CONFIGS) * len(PROFILES) * 6
    assert len(batches) == len(CONFIGS) * 3 * 6
    for cell in (c for plan in plans for c in plan):
        info = parse_label(cell.cell.label)
        assert (info["nivel"], info["perfil"]) == (cell.level, cell.profile)
        if info["lote"] != 1:
            assert cell.baseline
    assert {parse_label(c.cell.label)["lote"] for c in load + profiles} == {1}
    assert {parse_label(c.cell.label)["lote"] for c in batches} == {32, 1024, 18925}
    assert all(c.profile == BASELINE_PROFILE for c in load)
    assert all(c.level == BASELINE_LEVEL for c in profiles + batches)
    quota = [c for c in profiles if c.profile == "um-quinto-de-nucleo-256-mib"]
    assert quota[0].cell.properties == ("CPUQuota=20%", "MemoryMax=256M")
    assert load == plan_load_levels(tmp_path)
    check = plan_manipulation_check()
    assert len(check) == len(LEVELS) * 3 and all(c.cell.child[0] == "canary" for c in check)
    every = (1, 32, 1024, 18925)
    load_batches = plan_load_levels(tmp_path, (TREE,), batches=every)
    profile_batches = plan_device_profiles(tmp_path, (TREE,), batches=every, n_calls=500)
    assert len(load_batches) == len(LEVELS) * 4 * 6
    assert len(profile_batches) == len(PROFILES) * 4 * 6
    calls = {
        parse_label(c.cell.label)["lote"]: c.cell.child[c.cell.child.index("--n-calls") + 1]
        for c in profile_batches
    }
    assert calls == {1: "500", 32: "2000", 1024: "200", 18925: "20"}
    args = build_parser().parse_args(["niveis-de-carga", "--batch", "1", "--batch", "1024"])
    assert args.batch == [1, 1024]
    capacity = plan_capacity_in_process(tmp_path) + plan_capacity_http(tmp_path)
    assert all(c.baseline for c in capacity) and len(capacity) == 2 * len(CONFIGS) * 3


def test_discard_rules_depend_on_regime():
    clean = ("0x0", "0x0", 0, None)
    assert discard_reasons(*clean, baseline=True) == []
    assert discard_reasons(*clean, baseline=False) == []
    undervoltage = ("0x0", "0x10000", 0, None)
    assert discard_reasons(*undervoltage, baseline=True)
    assert discard_reasons(*undervoltage, baseline=False)
    assert discard_reasons("0x0", "0x1", 0, None, baseline=False)
    for regime_only in [
        ("0x0", "0x0", 3, None),
        ("0x0", "0x0", 0, 0.8),
        ("0x0", "0x20000", 0, None),
        ("0x0", "0x4", 0, None),
    ]:
        assert discard_reasons(*regime_only, baseline=True), regime_only
        assert discard_reasons(*regime_only, baseline=False) == [], regime_only
    assert discard_reasons("0x20000", "0x20000", 0, None, baseline=True) == []
    assert discard_reasons(None, None, 0, 0.95, baseline=True) == []


def write_latency_part(  ## Uma parte de latência falsa: referência e um nível duas vezes mais lento, com canários e horários.
    directory: Path, part: str, level: str, factor: float, canary_factor: float
) -> None:
    rng = np.random.default_rng(0)
    started = 0.0
    for name, f, c in ((BASELINE_LEVEL, 1.0, 1.0), (level, factor, canary_factor)):
        for i in range(1, 4):
            label = f"{part}__LowVariance-DecisionTree__{name}__{BASELINE_PROFILE}__lote1__processo{i:02d}"
            durations = rng.normal(100 * f, 3 * f, 600)
            started += 10
            sensors = SENSORS | {"temp_c": 60.0 + started / 10}
            fake_cell(
                directory / part,
                label,
                durations,
                canary_result(1000 * c * (1 + started / 1e4), 500 * c),
                before=sensors,
                after=sensors,
                seconds=1.0,
                started=started,
            )


def test_analysis_reports_degradation_canaries_and_thermal_drift(tmp_path: Path):
    write_latency_part(tmp_path, LOAD_LEVELS, "cpu-dois-nucleos-100pct", 2.0, 1.5)
    summary = analyze(tmp_path, block=29, n_boot=200)
    rows = {r["nivel"]: r for r in summary[LOAD_LEVELS]["por_condicao"]}
    stressed = rows["cpu-dois-nucleos-100pct"]
    assert stressed["degradacao_p95"] == pytest.approx(2.0, rel=0.05)
    assert (
        stressed["degradacao_p95_ic95_inferior"] < 2.0 < stressed["degradacao_p95_ic95_superior"]
    )
    assert stressed["canario_cpu_razao"] == pytest.approx(1.5, rel=0.02)
    assert rows[BASELINE_LEVEL]["degradacao_p95"] == pytest.approx(1.0)
    assert (tmp_path / f"{LOAD_LEVELS}_por_condicao.csv").exists()
    assert (tmp_path / f"{LOAD_LEVELS}_por_processo.csv").exists()
    drift = {(d["canario"], d["termo"]): d for d in summary["deriva_termica"]}
    assert set(drift) == {
        (c, t)
        for c in ("cpu", "mem")
        for t in ("ordem_de_execucao_por_100_celulas", "temperatura_inicial_por_grau_c")
    }
    assert (tmp_path / "deriva_termica.csv").exists()


def test_thermal_drift_recovers_a_temperature_effect():
    rng = np.random.default_rng(1)
    processes = []
    for i in range(60):
        temp = rng.uniform(55, 75)
        level = "a" if i % 2 else "b"
        base = 1000 if level == "a" else 2000
        value = base * np.exp(0.01 * (temp - 60)) * np.exp(rng.normal(0, 0.001))
        processes.append(
            {
                "rotulo": f"x{i}",
                "parte": LOAD_LEVELS,
                "configuracao": "c",
                "nivel": level,
                "perfil": BASELINE_PROFILE,
                "lote": 1,
                "temperatura_antes_c": temp,
                "canario_cpu_mediana_us": value,
                "canario_mem_mediana_us": value,
            }
        )
    drift = thermal_drift(processes, {f"x{i}": float(rng.permutation(60)[0]) for i in range(60)})
    temp = next(
        d
        for d in drift
        if d["canario"] == "cpu" and d["termo"] == "temperatura_inicial_por_grau_c"
    )
    assert temp["efeito_no_log"] == pytest.approx(0.01, abs=0.001)
    assert temp["ic95_inferior"] < 0.01 < temp["ic95_superior"]


def test_manipulation_analysis_and_preflight(tmp_path: Path):
    medians = dict(zip(MANIPULATION_ORDER, [100, 101, 102, 103, 150], strict=True))
    for level, value in medians.items():
        for i in (1, 2):
            fake_cell(
                tmp_path / MANIPULATION,
                f"{MANIPULATION}__{level}__processo{i:02d}",
                np.zeros(1),
                {"canario": {"cpu_us": [value] * 10, "mem_us": [value] * 10}},
            )
    check = analyze_manipulation(tmp_path)
    assert check["passou"] and check["faltam"] == []
    assert json.loads((tmp_path / CHECK_FILE).read_text())["passou"]
    cells = plan_load_levels(tmp_path, (TREE,), (BASELINE_LEVEL,), processes=1)
    preflight(cells, tmp_path, need_check=True)
    (tmp_path / CHECK_FILE).write_text(json.dumps({"passou": False}))
    with pytest.raises(SystemExit):
        preflight(cells, tmp_path, need_check=True)
    with pytest.raises(SystemExit):
        preflight(cells, tmp_path / "vazio", need_check=True)


def fake_stress_ng(  ## Um `stress-ng` falso no PATH: dorme (ou sai logo, se `dies`).
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, dies: bool = False
) -> None:
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    script = bin_dir / "stress-ng"
    script.write_text("#!/bin/sh\nexit 3\n" if dies else "#!/bin/sh\nexec sleep 600\n")
    script.chmod(0o755)
    monkeypatch.setenv("PATH", f"{bin_dir}:{os.environ['PATH']}")


def test_stressors_start_check_and_stop(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    fake_stress_ng(tmp_path, monkeypatch)
    level = Level("teste", ("--cpu", "1"))
    with Stressors(level, tmp_path / "estressores", cpus="0", settle_s=0.2) as stressors:
        assert stressors.alive() == ["stress-ng"]
        process = stressors.processes[0][1]
    assert process.poll() is not None


def test_stressor_that_dies_refuses_the_cell(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    fake_stress_ng(tmp_path, monkeypatch, dies=True)
    level = Level("teste", ("--cpu", "1"))
    stressors = Stressors(level, tmp_path / "e", cpus="0", settle_s=0.3)
    with pytest.raises(RuntimeError, match="estressor saiu"):
        stressors.__enter__()


def test_load_levels_part_end_to_end(config_dir: Path, tmp_path: Path):
    cells = plan_load_levels(
        config_dir.parent, (TREE,), (BASELINE_LEVEL,), processes=2, n_calls=60, warmup=5
    )
    cells = [MatrixCell(c.cell._replace(child=[*c.cell.child[:-1], "2"]), c.level) for c in cells]
    out = tmp_path / "matriz" / LOAD_LEVELS
    records = run_matrix(cells, out, scope=False)
    assert all(r["ok"] and r["valid"] for r in records), records
    record = records[0]
    assert record["nivel"] == BASELINE_LEVEL and record["estressores"] == []
    assert record["result"]["faltas_de_pagina_maiores"] == 0
    assert len(record["result"]["canario"]["cpu_antes_us"]) == 2
    assert np.load(out / f"{record['label']}.npy").shape == (1, 60)
    summary = analyze(tmp_path / "matriz", n_boot=100)
    row = summary[LOAD_LEVELS]["por_condicao"][0]
    assert row["processos"] == 2 and row["degradacao_p95"] == pytest.approx(1.0)


def test_batch_and_capacity_parts_end_to_end(config_dir: Path, tmp_path: Path):
    out = tmp_path / "matriz"
    batches = plan_batch_sweep(config_dir.parent, (TREE,), {32: (20, 2)}, processes=1)
    assert all(r["ok"] for r in run_matrix(batches, out / BATCH_SWEEP, scope=False))
    capacity = plan_capacity_in_process(
        config_dir.parent,
        (TREE,),
        processes=1,
        window_s=0.3,
        rate_min=10,
        rate_max=40,
        rate_points=2,
        refine_steps=0,
    )
    records = run_matrix(capacity, out / CAPACITY_IN_PROCESS, scope=False)
    assert records[0]["ok"], records
    assert records[0]["result"]["capacidade_rps"] == pytest.approx(40)
    summary = analyze(out, n_boot=50)
    assert summary[CAPACITY_IN_PROCESS]["por_configuracao"][0]["meta_pps"] == 2035
    assert (out / f"{CAPACITY_IN_PROCESS}_curva.csv").exists()
    assert summary[BATCH_SWEEP]["por_condicao"][0]["lote"] == 32


def test_capacity_http_part_end_to_end(bundle_dir: Path, tmp_path: Path):
    cells = plan_capacity_http(
        bundle_dir,
        (TREE,),
        processes=1,
        server_cpu=None,
        client_cpu=None,
        port=free_port(),
        connections=4,
        window_s=0.5,
        rate_min=5,
        rate_max=20,
        rate_points=2,
        refine_steps=0,
    )
    records = run_matrix(cells, tmp_path / CAPACITY_HTTP, scope=False)
    assert records[0]["ok"], records
    result = records[0]["result"]
    assert result["capacidade_rps"] == pytest.approx(20) and result["threads"] in ([], [1])
    assert all(row["status_http"] == [200] for row in result["taxas"])


def test_cool_down_waits_until_the_target_or_the_limit():
    temps = iter([72.0, 68.0, 64.0, 60.0])
    waited = cool_down(65.0, 60.0, poll_s=0.0, read=lambda: {"temp_c": next(temps)})
    assert waited["temperatura_apos_espera_c"] == 64.0

    hot = cool_down(65.0, 0.0, poll_s=0.0, read=lambda: {"temp_c": 80.0})
    assert hot["temperatura_apos_espera_c"] == 80.0 and hot["espera_resfriamento_s"] < 1

    assert (
        cool_down(65.0, 60.0, read=lambda: {"temp_c": None})["temperatura_apos_espera_c"] is None
    )


def test_sampler_is_off_by_default_and_reaches_the_cells():
    levels = plan_load_levels(Path("configs"), (TREE,), (BASELINE_LEVEL,), processes=1)
    profiles = plan_device_profiles(Path("configs"), (TREE,), processes=1)
    assert not any(c.cell.sampler for c in levels + profiles)
    on = plan_device_profiles(Path("configs"), (TREE,), processes=1, sampler=True)
    assert all(c.cell.sampler for c in on)
    assert [c.cell.child for c in on] == [c.cell.child for c in profiles]

    parser = build_parser()
    default = parser.parse_args(["perfis-de-dispositivo"])
    assert default.sampler is False
    chosen = parser.parse_args(["niveis-de-carga", "--sampler"])
    assert chosen.sampler is True and chosen.sampler_cpu == "1"


def test_resource_summary_reads_the_sampler(tmp_path: Path):
    prefix = tmp_path / "celula"
    assert set(resource_summary(prefix).values()) == {None}
    samples = [
        {"type": "meta"},
        {"type": "sample", "cg_peak_b": 100 * 2**20, "proc_pss_b": 80 * 2**20, "temp_c": 70.0,
         "freq_khz": 1_800_000, "throttled": "0xe0000"},
        {"type": "sample", "cg_peak_b": 120 * 2**20, "proc_pss_b": 90 * 2**20, "temp_c": 81.0,
         "freq_khz": 1_500_000, "throttled": "0xe0008"},
        {"type": "end"},
    ]  # fmt: skip
    (tmp_path / "celula.resources.ndjson").write_text("\n".join(json.dumps(x) for x in samples))
    summary = resource_summary(prefix)
    assert summary["amostras_do_medidor"] == 2
    assert summary["pico_memoria_cgroup_mib"] == 120 and summary["pss_max_mib"] == 90
    assert summary["temperatura_max_durante_c"] == 81.0
    assert summary["frequencia_min_durante_mhz"] == 1500
    assert summary["amostras_em_throttling"] == 1
    assert summary["relogio_arm_min_durante_mhz"] is None

    rows = [summary, resource_summary(tmp_path / "sem_medidor")]
    condition = condition_resources(rows)
    assert condition["pico_memoria_cgroup_mib_mediana"] == 120
    assert condition["amostras_em_throttling_total"] == 1
    assert set(condition_resources([rows[1]]).values()) == {None}


def test_board_columns_rates_and_timeline(tmp_path: Path):
    prefix = tmp_path / "celula"
    base = {"type": "sample", "temp_c": 50.0, "arm_clock_hz": 2_400_000_000, "pmic_power_w": 4.0,
            "fan_rpm": 2500, "proc_rss_peak_b": 100 * 2**20, "sys_mem_available_b": 6000 * 2**20,
            "cg_swap_current_b": 0, "cg_oom_kills": 0}  # fmt: skip
    samples = [
        base | {"t_ns": 1_000_000_000, "cpu_core_util_pct": [10.0, 0.0, 100.0, 50.0],
                "sys_mem_psi_some_us": 0, "net": {"lo": {"rx_b": 0, "tx_b": 0}}},
        base | {"t_ns": 3_000_000_000, "cpu_core_util_pct": [30.0, 0.0, 100.0, 50.0],
                "pmic_power_w": 6.0, "temp_c": 60.0, "sys_mem_psi_some_us": 200_000,
                "net": {"lo": {"rx_b": 2000, "tx_b": 1000}}},
    ]  # fmt: skip
    (tmp_path / "celula.resources.ndjson").write_text("\n".join(json.dumps(x) for x in samples))
    summary = resource_summary(prefix)
    assert summary["relogio_arm_min_durante_mhz"] == 2400
    assert summary["potencia_media_durante_w"] == pytest.approx(5.0)
    assert summary["ocupacao_media_cpu0_pct"] == pytest.approx(20.0)
    assert summary["pressao_mem_sistema_pct"] == pytest.approx(10.0)
    assert summary["rede_lo_rx_bytes_s"] == pytest.approx(1000.0)
    assert summary["mortes_por_falta_de_memoria"] == 0

    durations_us = np.array([600_000.0, 600_000.0, 300_000.0, 900_000.0])
    rows = timeline(prefix, durations_us, t0_ns=0)
    assert [r["segundo"] for r in rows] == [0, 1, 2]
    assert [r["chamadas"] for r in rows] == [1, 2, 1]
    assert rows[0]["temp_c"] == 50.0 and rows[2]["temp_c"] == 60.0
    assert rows[1]["ocupacao_cpu2_pct"] == 100.0
    assert timeline(tmp_path / "sem_medidor", durations_us, 0)[0].keys() == {
        "segundo",
        "chamadas",
        "p50_us",
        "p95_us",
        "media_us",
    }


def test_batches_under_load_have_their_own_reference(config_dir: Path, tmp_path: Path):
    cells = plan_load_levels(
        config_dir.parent, (TREE,), (BASELINE_LEVEL,), processes=2, n_calls=40, warmup=5,
        batches=(1, 32),
    )  # fmt: skip
    cells = [
        MatrixCell(c.cell._replace(child=[*c.cell.child[:-1], "2"]), c.level)
        if "--canary-calls" in c.cell.child[-2:]
        else c
        for c in cells
    ]
    out = tmp_path / "matriz"
    assert all(r["ok"] and r["valid"] for r in run_matrix(cells, out / LOAD_LEVELS, scope=False))
    summary = analyze(out, n_boot=50)
    rows = {r["lote"]: r for r in summary[LOAD_LEVELS]["por_condicao"]}
    assert rows[32]["degradacao_p95"] == pytest.approx(1.0)
    assert rows[1]["degradacao_p95"] == pytest.approx(1.0)
    assert (out / f"{LOAD_LEVELS}_linha_do_tempo.csv").exists()
