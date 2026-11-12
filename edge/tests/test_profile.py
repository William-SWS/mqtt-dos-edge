import json
import os
from pathlib import Path
import sys
import tempfile
import time
import tomllib

import joblib
import numpy as np
import pytest
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC

from conftest import write_config
from edge_bench import profile
from edge_bench.profile import (
    find_n_support,
    main,
    make_batches,
    parse_smaps_rollup,
    profile_config,
    read_environment,
    read_memory,
    save_durations,
    summarize,
    timed_calls,
)

LOCK_FILE = Path(__file__).resolve().parents[2] / "uv.lock"
TRAINING_ONLY = {"optuna", "matplotlib", "seaborn", "pandas"}
FAST = {"batch_sizes": (1, 32), "n_calls": 30, "warmup": 5}
SMAPS = """\
55d1c1a00000-7ffd7ebbb000 ---p 00000000 00:00 0                          [rollup]
Rss:                1000 kB
Pss:                 600 kB
Private_Clean:       100 kB
Private_Dirty:       300 kB
"""


def locked_closure(  ## Todos os pacotes de que `name` depende, direta ou indiretamente, segundo o uv.lock.
    lock: dict, name: str
) -> set[str]:
    graph = {
        package["name"]: [dep["name"] for dep in package.get("dependencies", [])]
        for package in lock["package"]
    }
    seen, pending = set(), [name]
    while pending:
        current = pending.pop()
        if current not in seen:
            seen.add(current)
            pending.extend(graph[current])
    return seen - {name}


def test_edge_bench_has_no_training_deps():
    lock = tomllib.loads(LOCK_FILE.read_text())

    runtime = locked_closure(lock, "edge-bench")

    assert {"numpy", "scikit-learn"} <= runtime
    assert not runtime & TRAINING_ONLY


class OpenRecorder:  ## Guarda os caminhos abertos enquanto `paths` é uma lista; o gancho de auditoria não sai depois de instalado.
    def __init__(self):
        self.paths = None
        sys.addaudithook(self)

    def __call__(self, event, args):
        if self.paths is not None and event == "open":
            self.paths.append(str(args[0]))


RECORDER = OpenRecorder()


class Bomb:  ## Ao ser carregado, mata o processo na hora, sem exceção e sem limpeza.
    def __reduce__(self):
        return (os._exit, (9,))


class Sleeper:  ## Ao ser carregado, dorme mais do que qualquer prazo dos testes.
    def __reduce__(self):
        return (time.sleep, (60,))


def test_parse_smaps_rollup_reads_kilobytes_as_bytes_and_skips_the_header():
    fields = parse_smaps_rollup(SMAPS)

    assert fields == {
        "Rss": 1000 * 1024,
        "Pss": 600 * 1024,
        "Private_Clean": 100 * 1024,
        "Private_Dirty": 300 * 1024,
    }


def test_read_memory_takes_pss_and_adds_the_private_pages_for_uss(tmp_path):
    smaps = tmp_path / "smaps_rollup"
    smaps.write_text(SMAPS)

    memory = read_memory(smaps)

    assert memory["pss_b"] == 600 * 1024
    assert memory["uss_b"] == 400 * 1024
    assert memory["maxrss_b"] > 0


def test_make_batches_walks_through_the_rows_and_refuses_a_batch_larger_than_the_data():
    X = np.arange(20, dtype="float64").reshape(10, 2)

    batches = make_batches(X, 4, 5)

    assert [batch[0, 0] for batch in batches] == [0, 8, 2, 10, 4]
    assert all(batch.shape == (4, 2) for batch in batches)
    with pytest.raises(ValueError, match="só há 10"):
        make_batches(X, 11, 1)


def test_summarize_reports_percentiles_and_cpu_per_record():
    durations = np.arange(1, 101, dtype="int64")

    summary = summarize(durations, cpu_ns=2000, batch_size=4)

    assert summary == {"p50_ns": 50, "p95_ns": 95, "p99_ns": 99, "cpu_ns_per_record": 5.0}


def test_no_proc_reads_inside_timed_region():
    batches = make_batches(np.zeros((50, 4)), 1, 20)

    RECORDER.paths = []
    timed_calls(lambda batch: batch.sum(), batches)
    inside, RECORDER.paths = RECORDER.paths, []
    read_memory()
    after, RECORDER.paths = RECORDER.paths, None

    assert not [path for path in inside if path.startswith("/proc")]
    assert "/proc/self/smaps_rollup" in after


def test_find_n_support_looks_inside_nested_estimators():
    X, y = np.random.default_rng(0).normal(size=(60, 3)), np.arange(60) % 2
    svm = SVC().fit(X, y)

    assert find_n_support([("model", svm)]) == int(svm.n_support_.sum())
    assert find_n_support(RandomForestClassifier(n_estimators=2)) is None


def test_threads_are_limited_to_one(tmp_path):
    forest = RandomForestClassifier(n_estimators=5, n_jobs=4, random_state=0)
    write_config(tmp_path / "config", model=forest)
    before = dict(os.environ)

    result = profile_config(tmp_path / "config", **FAST)

    assert result["status"] == "ok"
    assert result["threadpool_info"]
    assert {library["num_threads"] for library in result["threadpool_info"]} == {1}
    assert set(result["thread_variables"].values()) == {"1"}
    assert result["n_jobs"] == {"model__n_jobs": 1}
    assert dict(os.environ) == before


def test_profile_runs_in_a_new_process_started_with_spawn(config_dir):
    result = profile_config(config_dir, **FAST)

    assert result["start_method"] == "spawn"
    assert result["pid"] != os.getpid()
    assert result["ppid"] == os.getpid()


def test_delta_pss_uses_null_model(config_dir, monkeypatch):
    calls = []

    def fake(config_dir, *, null, **options):
        calls.append(null)
        return {"status": "ok", "pss_b": 1_000 if null else 1_700, "by_batch": {}}

    monkeypatch.setattr(profile, "spawn_measurement", fake)

    result = profile.profile_config(config_dir)

    assert calls == [False, True]
    assert result["null_pss_b"] == 1_000
    assert result["delta_pss_b"] == 700


def test_null_model_reports_zero_delta_and_no_model_size(config_dir):
    result = profile_config(config_dir, null_model=True, **FAST)

    assert result["null_model"] is True
    assert result["delta_pss_b"] == 0
    assert result["model_size_disk_b"] == 0
    assert result["n_support"] is None


def test_profile_output_fields(config_dir):
    result = profile_config(config_dir, **FAST)

    for field in ("maxrss_b", "pss_b", "uss_b", "delta_pss_b", "model_size_disk_b"):
        assert isinstance(result[field], int), field
    assert result["model_size_disk_b"] == (config_dir / "pipeline.joblib").stat().st_size
    assert set(result["by_batch"]) == {"1", "32"}
    for batch in result["by_batch"].values():
        assert batch["p50_ns"] <= batch["p95_ns"] <= batch["p99_ns"]
        assert batch["cpu_ns_per_record"] > 0
    assert result["gpu_backend"] == "none"
    assert result["n_support"] is None
    assert isinstance(result["threadpool_info"], list)


def test_measure_keeps_every_timed_duration_in_call_order(config_dir):
    result = profile.measure(config_dir, False, (1, 32), n_calls=40, warmup=3)

    assert set(result["durations_ns"]) == {"1", "32"}
    for durations in result["durations_ns"].values():
        assert durations.dtype == np.int64
        assert durations.shape == (40,)
        assert (durations > 0).all()
    assert result["by_batch"]["1"]["p95_ns"] == int(np.percentile(result["durations_ns"]["1"], 95))


def test_save_durations_writes_one_file_per_batch_and_repetition_keeping_the_order(tmp_path):
    durations = {"1": np.array([5, 3, 9], dtype="int64"), "32": np.array([7, 7], dtype="int64")}

    paths = save_durations(durations, tmp_path / "config", repetition=3)

    assert [path.name for path in paths] == ["latency_B1_rep03.npy", "latency_B32_rep03.npy"]
    assert np.load(paths[0]).tolist() == [5, 3, 9]
    assert np.load(paths[1]).tolist() == [7, 7]


def test_profile_writes_raw_durations_of_each_repetition_and_keeps_the_result_small(
    config_dir, tmp_path
):
    result = profile_config(config_dir, repeats=2, durations_dir=tmp_path / "durations", **FAST)

    files = sorted(path.name for path in (tmp_path / "durations" / config_dir.name).iterdir())
    assert files == [
        "latency_B1_rep00.npy",
        "latency_B1_rep01.npy",
        "latency_B32_rep00.npy",
        "latency_B32_rep01.npy",
    ]
    first = np.load(tmp_path / "durations" / config_dir.name / "latency_B1_rep00.npy")
    assert first.shape == (FAST["n_calls"],)
    assert "durations_ns" not in result
    assert result["repeats"] == 2
    assert [set(one) for one in result["repetitions"]] == [{"1", "32"}] * 2


def test_each_repetition_runs_in_its_own_new_process(config_dir, monkeypatch):
    pids = iter([101, 102, 103, 104])
    calls = []

    def fake(config_dir, *, null, **options):
        calls.append(null)
        return {"status": "ok", "pss_b": 1_000, "pid": next(pids), "by_batch": {}}

    monkeypatch.setattr(profile, "spawn_measurement", fake)

    result = profile.profile_config(config_dir, repeats=3)

    assert calls == [False, False, False, True]
    assert result["pid"] == 101
    assert len(result["repetitions"]) == 3


def test_a_repetition_that_fails_is_reported_instead_of_a_partial_result(config_dir, monkeypatch):
    answers = iter([{"status": "ok", "by_batch": {}}, {"status": "crashed", "exitcode": 9}])
    monkeypatch.setattr(profile, "spawn_measurement", lambda *args, **options: next(answers))

    result = profile.profile_config(config_dir, repeats=2)

    assert result == {"status": "crashed", "exitcode": 9}


def test_the_null_model_does_not_write_durations(config_dir, tmp_path):
    profile_config(config_dir, null_model=True, durations_dir=tmp_path / "durations", **FAST)

    assert not (tmp_path / "durations").exists()


def test_profile_needs_at_least_one_repetition(config_dir):
    with pytest.raises(ValueError, match="repeats"):
        profile_config(config_dir, repeats=0, **FAST)


def test_child_crash_is_reported_not_hung(tmp_path, monkeypatch):
    scratch = tmp_path / "scratch"
    scratch.mkdir()
    monkeypatch.setenv("TMPDIR", str(scratch))
    monkeypatch.setattr(tempfile, "tempdir", None)
    write_config(tmp_path / "config")
    joblib.dump(Bomb(), tmp_path / "config" / "pipeline.joblib")

    started = time.monotonic()
    result = profile_config(tmp_path / "config", timeout_s=120, **FAST)

    assert result["status"] == "crashed"
    assert result["exitcode"] == 9
    assert time.monotonic() - started < 60
    assert list(scratch.iterdir()) == []


def test_child_that_outlives_the_deadline_is_killed_and_reported(tmp_path):
    write_config(tmp_path / "config")
    joblib.dump(Sleeper(), tmp_path / "config" / "pipeline.joblib")

    result = profile_config(tmp_path / "config", timeout_s=5, **FAST)

    assert result["status"] == "timeout"


def test_main_prints_one_summary_line_per_configuration(config_dir, capsys):
    main([str(config_dir), "--n-calls", "20", "--warmup", "2", "--batch-sizes", "1", "32"])

    (line,) = capsys.readouterr().out.strip().splitlines()
    assert line.startswith(f"{config_dir.name} | disco ")
    assert "ΔPSS" in line and "B=1: p95" in line and "B=32: p95" in line


def test_main_accepts_repeats_and_a_folder_for_the_durations(config_dir, tmp_path, capsys):
    folder = tmp_path / "durations"

    main(
        [str(config_dir), "--n-calls", "20", "--warmup", "2", "--batch-sizes", "1"]
        + ["--repeats", "2", "--durations-dir", str(folder)]
    )

    assert capsys.readouterr().out.startswith(config_dir.name)
    assert sorted(path.name for path in (folder / config_dir.name).iterdir()) == [
        "latency_B1_rep00.npy",
        "latency_B1_rep01.npy",
    ]


def test_every_repetition_keeps_its_memory_and_its_own_delta_pss(config_dir, monkeypatch):
    pss = iter([1_500, 1_600, 1_700])

    def fake(config_dir, *, null, **options):
        return {
            "status": "ok",
            "pss_b": 1_000 if null else next(pss),
            "by_batch": {},
            "durations_ns": {"1": np.arange(3)},
        }

    monkeypatch.setattr(profile, "spawn_measurement", fake)

    result = profile.profile_config(config_dir, repeats=3)

    assert [one["pss_b"] for one in result["measurements"]] == [1_500, 1_600, 1_700]
    assert [one["delta_pss_b"] for one in result["measurements"]] == [500, 600, 700]
    assert "durations_ns" not in result["null_measurement"]
    assert all("durations_ns" not in one for one in result["measurements"])


def test_main_writes_one_json_line_per_configuration(config_dir, tmp_path):
    target = tmp_path / "saida" / "profile.jsonl"

    main(
        [str(config_dir), str(config_dir), "--n-calls", "20", "--warmup", "2"]
        + ["--batch-sizes", "1", "--repeats", "2", "--json-out", str(target)]
    )

    lines = [json.loads(line) for line in target.read_text().splitlines()]
    assert len(lines) == 2
    assert lines[0]["status"] == "ok"
    assert [one["pss_b"] > 0 for one in lines[0]["measurements"]] == [True, True]
    assert set(lines[0]["environment_before"]) == {"temp_c", "governor", "freq_khz"}
    assert lines[0]["finished_at"]


def test_main_refuses_to_overwrite_the_json_file_before_measuring(config_dir, tmp_path):
    target = tmp_path / "profile.jsonl"
    target.write_text("antigo\n")

    with pytest.raises(SystemExit):
        main([str(config_dir), "--json-out", str(target)])

    assert target.read_text() == "antigo\n"


def test_read_environment_reads_the_files_and_tolerates_missing_ones(tmp_path):
    thermal = tmp_path / "temp"
    thermal.write_text("58300\n")
    cpufreq = tmp_path / "cpufreq"
    cpufreq.mkdir()
    (cpufreq / "scaling_governor").write_text("ondemand\n")

    assert read_environment(thermal, cpufreq) == {
        "temp_c": 58.3,
        "governor": "ondemand",
        "freq_khz": None,
    }
