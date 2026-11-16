import csv
import json
from pathlib import Path

import numpy as np
import pytest
from sklearn.svm import SVC

from conftest import write_config
from edge_bench import validation
from edge_bench.validation import (
    SVM,
    TREE,
    acf_summary,
    analyze,
    autocorrelation,
    calibrate,
    decide_observer_cost,
    decide_peak_reset,
    decide_same_vs_new_process,
    decide_sampled_vs_counter_peak,
    decide_svm_threads,
    interval_report,
    plan_ci_repetitions,
    plan_observer_cost,
    plan_same_vs_new_process,
    plan_sampled_vs_counter_peak,
    plan_svm_threads,
    run_plan,
    t_interval,
    threads_effective,
    throttled_status,
)

MIB = 2**20


def ar1(  ## Uma série AR(1) com autocorrelação `phi` e média 100.
    phi: float, n: int, seed: int = 0
) -> np.ndarray:
    rng = np.random.default_rng(seed)
    noise = rng.normal(size=n)
    x = np.empty(n)
    x[0] = noise[0]
    for i in range(1, n):
        x[i] = phi * x[i - 1] + noise[i]
    return 100 + x


def fake_cell(  ## Grava uma célula pronta (json e npy) como o `run_cell` deixaria, para testar a análise sem rodar processos.
    directory: Path, label: str, durations_us: np.ndarray, result: dict | None = None, **extra
) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    np.save(directory / f"{label}.npy", (np.atleast_2d(durations_us) * 1e3).astype("int64"))
    record = {"label": label, "ok": True, "valid": True, "result": result or {}} | extra
    (directory / f"{label}.cell.json").write_text(json.dumps(record))


def test_autocorrelation_recovers_phi():
    acf = autocorrelation(ar1(0.6, 20_000), 3)
    assert acf[0] == pytest.approx(1)
    assert acf[1] == pytest.approx(0.6, abs=0.05)
    assert acf[2] == pytest.approx(0.36, abs=0.06)


def test_acf_summary_white_noise_and_correlated():
    rng = np.random.default_rng(0)
    white = acf_summary(rng.normal(size=(4, 4000)))
    assert white["l_acf"] == 10
    assert white["n_efetivo"] == pytest.approx(4000, rel=0.2)
    correlated = acf_summary(np.array([ar1(0.9, 4000, seed) for seed in range(4)]))
    assert correlated["lag1"] == pytest.approx(0.9, abs=0.05)
    assert correlated["l_acf"] > 10
    assert correlated["n_efetivo"] < 0.1 * 4000


def test_t_interval_matches_formula():
    low, high = t_interval([10.0, 12.0, 11.0, 13.0])
    assert (low + high) / 2 == pytest.approx(11.5)
    assert high - low == pytest.approx(2 * 3.1824 * np.std([10, 12, 11, 13], ddof=1) / 2, rel=1e-3)


def test_interval_report_brackets_estimate_and_p95_is_a_union():
    rng = np.random.default_rng(1)
    reps = 100 + rng.lognormal(sigma=0.3, size=(5, 1000)) + np.arange(5)[:, None]
    report = interval_report(reps, 20, n_boot=300)
    for name in ("p50", "p95", "p99", "media"):
        assert report["inf"][name] <= report["estimativa"][name] <= report["sup"][name]
    t_low, t_high = t_interval(np.percentile(reps, 95, axis=1))
    assert report["inf"]["p95"] <= t_low and report["sup"]["p95"] >= t_high
    assert report == interval_report(reps, 20, n_boot=300)


def test_calibrate_finds_minimal_r_or_reports_unattainable():
    rng = np.random.default_rng(2)
    reps = 100 + rng.lognormal(sigma=0.2, size=(6, 1000))
    options = {"grid": (10, 25), "sizes": (3, 6), "n_boot": 100, "n_boot_subset": 50}
    loose = calibrate(reps, limit_pct=50, **options)
    assert loose["R_minimo"] == 3 and loose["atinge_limite"]
    assert loose["bloco_usado"] >= loose["acf"]["l_acf"]
    assert [row["R"] for row in loose["por_R"]] == [3, 6]
    assert loose["por_R"][0]["subconjuntos"] == 20
    tight = calibrate(reps, limit_pct=1e-6, **options)
    assert tight["R_minimo"] is None and not tight["atinge_limite"]
    assert (
        tight["por_R"][1]["meia_largura_media_pct"] < tight["por_R"][0]["meia_largura_media_pct"]
    )


def test_decide_same_vs_new_process():
    forced = decide_same_vs_new_process([106, 107, 105], [100, 100, 101])
    assert forced["obrigatorio"] and forced["diferenca_relativa"] == pytest.approx(0.06)
    assert not decide_same_vs_new_process([102, 101], [100, 100])["obrigatorio"]


def v2_pairs(extra_us: float, blocks: int = 8):
    rng = np.random.default_rng(3)
    without = [3000 + rng.normal(0, 50, 2000) for _ in range(blocks)]
    return [w + extra_us for w in without], without


def test_decide_observer_cost_fuses_only_when_the_interval_fits_the_limit():
    assert decide_observer_cost(*v2_pairs(0.0))["veredito"] == "fundir"
    far = decide_observer_cost(*v2_pairs(200.0))
    assert far["veredito"] == "separar" and far["limite_us"] == pytest.approx(
        0.02 * far["p95_sem_us"]
    )
    assert far["delta_us"] == pytest.approx(200, abs=1)


def test_decide_observer_cost_point_inside_but_interval_outside_is_inconclusive():
    rng = np.random.default_rng(4)
    without = [3000 + rng.normal(0, 50, 2000) for _ in range(6)]
    jitter = [60 + 80 * (i % 2 * 2 - 1) for i in range(6)]
    with_ = [w + j for w, j in zip(without, jitter, strict=True)]
    result = decide_observer_cost(with_, without)
    assert result["delta_us"] <= result["limite_us"] < result["ic_sup_us"]
    assert result["veredito"] == "inconclusivo"


def test_decide_sampled_vs_counter_peak_uses_the_worst_valid_run():
    ok = {"pico_b": 100 * MIB, "maximo_amostrado_b": 99 * MIB, "amostras": 40}
    short = {"pico_b": 100 * MIB, "maximo_amostrado_b": 10 * MIB, "amostras": 5}
    assert decide_sampled_vs_counter_peak([dict(ok), dict(short)])["veredito"] == "amostra_vale"
    low = {"pico_b": 100 * MIB, "maximo_amostrado_b": 90 * MIB, "amostras": 40}
    verdict = decide_sampled_vs_counter_peak([dict(ok), dict(low)])
    assert verdict["veredito"] == "so_contadores" and verdict["maior_lacuna"] == pytest.approx(0.1)
    assert decide_sampled_vs_counter_peak([dict(short)])["veredito"] == "invalida"


def v4_readings(**changes) -> dict:
    base = {
        "resettable": True,
        "r0_b": 90 * MIB,
        "p1_b": 190 * MIB,
        "c2_b": 92 * MIB,
        "p2_b": 93 * MIB,
        "p3_b": 123 * MIB,
    }
    return base | changes


def test_decide_peak_reset_passes_and_detects_each_failure():
    assert decide_peak_reset(v4_readings())["passou"]
    assert not decide_peak_reset({"resettable": False})["passou"]
    shadowed = decide_peak_reset(v4_readings(p2_b=190 * MIB, p3_b=190 * MIB))
    assert not shadowed["passou"] and not shadowed["checks"]["reset_zera"]
    blind = decide_peak_reset(v4_readings(p1_b=95 * MIB))
    assert not blind["checks"]["conta_a_alocacao"]


def test_decide_svm_threads_threshold_and_effective_threads():
    p50 = {
        (1, 1): [100, 101],
        (1, 4): [101, 102],
        (1024, 1): [1000, 1001],
        (1024, 4): [1010, 1020],
    }
    quiet = decide_svm_threads(p50, p50)
    assert not quiet["entra_no_subexperimento"]
    p50[1024, 4] = [700, 710]
    assert decide_svm_threads(p50, p50)["entra_no_subexperimento"]
    assert threads_effective([{"num_threads": 1}, {"num_threads": 1}], 1)
    assert not threads_effective([{"num_threads": 4}], 1)
    assert threads_effective([{"num_threads": 4}, {"num_threads": 1}], 4)
    assert not threads_effective([], 4)


def test_throttled_status():
    assert throttled_status("0x0", "0x0") == (True, "")
    assert throttled_status(None, "0x0")[0]
    assert not throttled_status("0x0", "0x50005")[0]
    assert not throttled_status("0x50000", "0x50004")[0]
    assert throttled_status("0x50000", "0x50000")[0]
    assert not throttled_status("0x10000", "0x10001")[0]


def test_plans_are_deterministic_and_balanced(tmp_path: Path):
    first = plan_same_vs_new_process(tmp_path, rounds=2)
    assert [c.label for c in first] == [
        c.label for c in plan_same_vs_new_process(tmp_path, rounds=2)
    ]
    assert len(first) == 2 * 2 * 6
    forest_round_1 = [
        c.label for c in first if "RandomForest" in c.label and "__rodada1__" in c.label
    ]
    assert (
        sum(label.endswith("mesmo") for label in forest_round_1) == 1 and len(forest_round_1) == 6
    )
    assert all(
        "--loops" in c.child
        and c.child[c.child.index("--loops") + 1] == ("5" if c.label.endswith("mesmo") else "1")
        for c in first
    )

    blocks = plan_observer_cost(tmp_path, blocks=10)
    assert len(blocks) == 20
    for i in range(0, 20, 2):
        arms = {blocks[i].label.split("__")[-1], blocks[i + 1].label.split("__")[-1]}
        assert arms == {"com_medidor", "sem_medidor"}
        assert blocks[i].label.split("__")[1] == blocks[i + 1].label.split("__")[1]
    assert [c.sampler for c in blocks] == [c.label.endswith("com_medidor") for c in blocks]
    assert not all(c.label.endswith("com_medidor") for c in blocks[::2])

    threads_cells = plan_svm_threads(tmp_path)
    assert (
        len(threads_cells) == 20
        and {c.threads for c in threads_cells} == {1, 4}
        and {c.cpus for c in threads_cells} == {"0-3"}
    )
    assert sum("--threads" in c.child and c.child[-1] == "4" for c in threads_cells) == 10

    assert all(c.sampler for c in plan_sampled_vs_counter_peak(tmp_path))
    labels = [c.label for c in plan_ci_repetitions(tmp_path, processes=3, first=11)]
    assert labels == [
        f"repeticoes_para_ic__{name}__processo{i}"
        for name in ("LowVariance-DecisionTree", "LowVariance-RandomForest")
        for i in (11, 12, 13)
    ]


def test_analyze_observer_cost_pairs_blocks_and_writes_the_tables(tmp_path: Path):
    rng = np.random.default_rng(5)
    for block in (1, 2, 3):
        for arm, extra in (("com_medidor", 0.0), ("sem_medidor", 0.0)):
            fake_cell(
                tmp_path,
                f"custo_do_medidor__bloco{block:02d}__{arm}",
                3000 + extra + rng.normal(0, 50, 1500),
            )
    fake_cell(tmp_path, "custo_do_medidor__bloco04__com_medidor", 3000 + rng.normal(0, 50, 1500))
    summary = analyze(tmp_path)
    assert summary["custo_do_medidor"]["blocos"] == 3
    rows = list(csv.DictReader((tmp_path / "decisions.csv").open(encoding="utf-8")))
    assert [r["experimento"] for r in rows] == ["Custo do medidor de memória"]
    assert json.loads((tmp_path / "resumo.json").read_text())["custo_do_medidor"]["blocos"] == 3


def test_analyze_sampled_vs_counter_peak_uses_samples_inside_the_burst_window(tmp_path: Path):
    result = {"reset_ok": True, "peak_b": 120 * MIB, "t0_ns": 1000, "t1_ns": 5000}
    fake_cell(tmp_path, "pico_amostrado_vs_contador__processo1", np.ones(10), result)
    samples = [
        {"type": "meta"},
        {"type": "sample", "t_ns": 500, "cg_mem_current_b": 999 * MIB},
        *[
            {"type": "sample", "t_ns": 1000 + 100 * i, "cg_mem_current_b": 110 * MIB}
            for i in range(40)
        ],
        {"type": "sample", "t_ns": 6000, "cg_mem_current_b": 999 * MIB},
        {"type": "end"},
    ]
    (tmp_path / "pico_amostrado_vs_contador__processo1.resources.ndjson").write_text(
        "\n".join(json.dumps(s) for s in samples)
    )
    summary = analyze(tmp_path)
    run = summary["pico_amostrado_vs_contador"]["processos"][0]
    assert run["amostras"] == 40 and run["maximo_amostrado_b"] == 110 * MIB
    assert summary["pico_amostrado_vs_contador"]["maior_lacuna"] == pytest.approx(10 / 120)
    assert summary["pico_amostrado_vs_contador"]["veredito"] == "so_contadores"


def test_run_plan_same_vs_new_process_end_to_end(config_dir: Path, tmp_path: Path):
    out = tmp_path / "validation"
    cells = plan_same_vs_new_process(
        config_dir.parent, (TREE,), n_calls=30, warmup=5, rounds=1, same_loops=2, cpus=None
    )
    records = run_plan(cells, out, scope=False, sampler_cpu=None)
    assert len(records) == 3 and all(r["ok"] and r["valid"] for r in records)
    same = next(r for r in records if r["label"].endswith("mesmo"))
    assert np.load(out / f"{same['label']}.npy").shape == (2, 30)
    assert same["result"]["threadpool_info"] is not None
    assert json.loads((out / "ordem.json").read_text()) == [c.label for c in cells]
    again = run_plan(cells, out, scope=False, sampler_cpu=None)
    assert [r["seconds"] for r in again] == [r["seconds"] for r in records]
    summary = analyze(out)
    assert set(summary["mesmo_vs_novo_processo"]) == {"LowVariance-DecisionTree"}
    assert len(summary["mesmo_vs_novo_processo"]["LowVariance-DecisionTree"]["p95_novo"]) == 2


def test_run_plan_svm_threads_runs_with_one_and_four_threads(tmp_path: Path):
    write_config(tmp_path / "configs" / SVM, model=SVC())
    cells = plan_svm_threads(
        tmp_path / "configs", reps=1, calls={1: (20, 5), 32: (5, 2)}, cpus=None
    )
    out = tmp_path / "validation"
    records = run_plan(cells, out, scope=False, sampler_cpu=None)
    assert len(records) == 4 and all(r["ok"] for r in records)
    summary = analyze(out)
    assert summary["svm_1_vs_4_threads"]["invalidas"] == []
    assert set(summary["svm_1_vs_4_threads"]["por_lote"]) == {"1", "32"}


def test_failed_cell_is_marked_and_not_counted(tmp_path: Path):
    cell = validation.Cell(
        "mesmo_vs_novo_processo__x__rodada1__mesmo",
        ["loops", "--config-dir", str(tmp_path / "ausente")],
    )
    record = validation.run_cell(cell, tmp_path / "out", scope=False, sampler_cpu=None)
    assert not record["ok"] and record["result"] is None
    assert validation.load_cells(tmp_path / "out", "mesmo_vs_novo_processo__") == {}


def test_analyze_ci_repetitions_groups_by_configuration(tmp_path: Path):
    rng = np.random.default_rng(6)
    for name, scale in (("LowVariance-DecisionTree", 0.1), ("LowVariance-RandomForest", 0.5)):
        for i in range(1, 5):
            fake_cell(
                tmp_path,
                f"repeticoes_para_ic__{name}__processo{i:02d}",
                100 + rng.lognormal(sigma=scale, size=600),
            )
    result = validation.analyze_ci_repetitions(
        tmp_path, grid=(10, 25), sizes=(3, 4), n_boot=50, n_boot_subset=20
    )
    assert set(result) == {"LowVariance-DecisionTree", "LowVariance-RandomForest"}
    assert result["LowVariance-DecisionTree"]["R"] == 4
