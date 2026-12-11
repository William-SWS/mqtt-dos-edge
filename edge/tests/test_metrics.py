import csv
import json
from pathlib import Path

import pytest

from edge_bench import metrics, sampler
from edge_bench.metrics import (
    CgroupError,
    CgroupV2,
    core_util_pct,
    kernel_at_least,
    max_core_util_pct,
    parse_flat_keyed,
    parse_net_dev,
    parse_pmic,
    parse_pressure,
    platform_meta,
    read_board,
    read_core_ticks,
    read_process,
)

PID = 4242
PMIC = (
    "     3V7_WL_SW_A current(0)=0.50000000A\n"
    "       VDD_CORE_A current(1)=2.00000000A\n"
    "     3V7_WL_SW_V volt(8)=1.00000000V\n"
    "       VDD_CORE_V volt(9)=0.80000000V\n"
    "         EXT5V_V volt(24)=5.10000000V\n"
)
DICTIONARY = Path(__file__).resolve().parents[1] / "metrics_dictionary.csv"
STAT = (
    "4242 (uvicorn (worker)) S 1 4242 4242 0 -1 4194304 1500 0 3 0 70 20 0 0 20 0 1 0 100 1000 200"
)
CPU_STAT = (
    "usage_usec 500\nuser_usec 300\nsystem_usec 200\n"
    "nr_periods 0\nnr_throttled 2\nthrottled_usec 0\n"
)


def make_tree(  ## Um /proc, um /sys e um /sys/fs/cgroup simulados, com o worker num escopo e o amostrador em outro.
    tmp_path: Path, *, controllers: str = "cpu memory pids"
) -> tuple[Path, Path, Path]:
    root, proc, sys_root = tmp_path / "cgroup", tmp_path / "proc", tmp_path / "sys"
    scope = root / "user.slice/run-x.scope"
    scope.mkdir(parents=True)
    (scope / "cgroup.controllers").write_text(controllers + "\n")
    (scope / "memory.stat").write_text("anon 1000\nfile 2000\nkernel 5\n")
    (scope / "memory.current").write_text("4096\n")
    (scope / "memory.peak").write_text("8192\n")
    (scope / "cpu.stat").write_text(CPU_STAT)
    (scope / "cpu.pressure").write_text(
        "some avg10=0.00 avg60=0.00 avg300=0.00 total=123\n"
        "full avg10=0.00 avg60=0.00 avg300=0.00 total=7\n"
    )
    (root / "user.slice/session-1.scope").mkdir()
    (root / "user.slice/session-1.scope/cgroup.controllers").write_text("cpu memory\n")
    for who, cgroup in ((str(PID), "run-x.scope"), ("self", "session-1.scope")):
        (proc / who).mkdir(parents=True)
        (proc / who / "cgroup").write_text(f"0::/user.slice/{cgroup}\n")
    (proc / str(PID) / "stat").write_text(STAT)
    (proc / str(PID) / "smaps_rollup").write_text("Rss:  900 kB\nPss:  600 kB\n")
    (proc / str(PID) / "status").write_text(
        "Name:\tpython\nVmHWM:\t  2000 kB\nVmRSS:\t  1500 kB\n"
        "voluntary_ctxt_switches:\t7\nnonvoluntary_ctxt_switches:\t3\n"
    )
    (proc / "meminfo").write_text(
        "MemTotal:  8000 kB\nMemAvailable:  6000 kB\nSwapTotal:  2000 kB\nSwapFree:  1500 kB\n"
    )
    (proc / "loadavg").write_text("1.25 0.80 0.40 2/300 4242\n")
    (proc / "net").mkdir()
    (proc / "net/dev").write_text(
        "Inter-|   Receive                            |  Transmit\n"
        " face |bytes    packets errs drop fifo frame compressed multicast|bytes    packets\n"
        "    lo:     100      2    0    0    0     0          0         0      100      2"
        "    0    0    0     0       0          0\n"
    )
    (proc / "pressure").mkdir()
    (proc / "pressure/cpu").write_text("some avg10=1.00 avg60=0.50 avg300=0.10 total=999\n")
    (proc / "stat").write_text(
        "cpu  400 0 200 3200 40 0 20 0 0 0\n"
        "cpu0 100 0 50 800 10 0 5 0 0 0\ncpu1 300 0 150 2400 30 0 15 0 0 0\n"
    )
    (proc / "interrupts").write_text("           CPU0  CPU1\n 35:  10  20  GIC  eth0\n")
    (proc / "irq/35").mkdir(parents=True)
    (proc / "irq/35/smp_affinity_list").write_text("0\n")
    cpufreq = sys_root / "devices/system/cpu/cpu0/cpufreq"
    cpufreq.mkdir(parents=True)
    (cpufreq / "scaling_governor").write_text("performance\n")
    (cpufreq / "scaling_cur_freq").write_text("1800000\n")
    (sys_root / "class/thermal/thermal_zone0").mkdir(parents=True)
    (sys_root / "class/thermal/thermal_zone0/temp").write_text("55000\n")
    return root, proc, sys_root


def test_cgroup_path_from_proc_self(tmp_path):
    root, proc, _ = make_tree(tmp_path)
    cgroup = CgroupV2(proc / str(PID) / "cgroup", root)
    assert cgroup.directory == root / "user.slice/run-x.scope"
    assert cgroup.source == str(proc / str(PID) / "cgroup")


def test_cgroup_fails_loudly_without_the_memory_controller(tmp_path):
    root, proc, _ = make_tree(tmp_path, controllers="cpu pids")
    with pytest.raises(CgroupError, match="memory"):
        CgroupV2(proc / str(PID) / "cgroup", root)


def test_cgroup_fails_loudly_without_cgroup_v2(tmp_path):
    root, proc, _ = make_tree(tmp_path)
    (proc / str(PID) / "cgroup").write_text("4:memory:/old\n1:name=systemd:/old\n")
    with pytest.raises(CgroupError, match="cgroup v2"):
        CgroupV2(proc / str(PID) / "cgroup", root)


class FakePeakFile:  ## O memory.peak: lê o último valor e, ao receber uma escrita, volta ao uso atual.
    opened = 0

    def __init__(self, *args, **options):
        type(self).opened += 1
        self.value, self.writes, self.reads = 8192, [], 0

    def write(self, data):
        self.writes.append(data)
        self.value = 100

    def seek(self, offset):
        pass

    def read(self):
        self.reads += 1
        return f"{self.value}\n".encode()

    def close(self):
        pass


def test_peak_reset_reads_same_fd(tmp_path, monkeypatch):
    root, proc, _ = make_tree(tmp_path)
    FakePeakFile.opened = 0
    monkeypatch.setattr(metrics, "open", FakePeakFile, raising=False)
    cgroup = CgroupV2(proc / str(PID) / "cgroup", root, kernel="6.12.34")
    assert cgroup.peak_resettable
    assert cgroup.read_peak() == 8192  # antes do reset, lê o arquivo
    assert cgroup.reset_peak() and cgroup.read_peak() == 100
    assert cgroup.reset_peak() and cgroup.read_peak() == 100
    assert FakePeakFile.opened == 1
    assert cgroup._peak.writes == [b"reset", b"reset"]
    assert cgroup._peak.reads == 2


def test_peak_is_not_resettable_below_kernel_6_12(tmp_path, monkeypatch):
    root, proc, _ = make_tree(tmp_path)
    FakePeakFile.opened = 0
    monkeypatch.setattr(metrics, "open", FakePeakFile, raising=False)
    cgroup = CgroupV2(proc / str(PID) / "cgroup", root, kernel="6.6.51+rpt-rpi-v8")
    assert cgroup.peak_resettable is False
    assert cgroup.reset_peak() is False
    assert FakePeakFile.opened == 0
    assert cgroup.read_peak() == 8192


def test_kernel_version_comparison():
    assert kernel_at_least("6.12.0", (6, 12)) and kernel_at_least("7.3.3-1-cachyos", (6, 12))
    assert not kernel_at_least("6.6.51+rpt-rpi-v8", (6, 12))
    assert not kernel_at_least("desconhecido", (6, 12))


def test_snapshot_fields(tmp_path):
    root, proc, _ = make_tree(tmp_path)
    snapshot = CgroupV2(proc / str(PID) / "cgroup", root).snapshot(proc)
    assert snapshot == {
        "cg_anon_b": 1000,
        "cg_file_b": 2000,
        "cg_mem_current_b": 4096,
        "cg_peak_b": 8192,
        "cg_cpu_usage_us": 500,
        "cg_cpu_user_us": 300,
        "cg_cpu_system_us": 200,
        "cg_nr_throttled": 2,
        "cg_throttled_us": 0,
        "cg_swap_current_b": None,
        "cg_mem_max_events": None,
        "cg_oom_kills": None,
        "cg_cpu_psi_some_us": 123,
        "cg_mem_psi_some_us": None,
        "cg_io_psi_some_us": None,
        "sys_cpu_psi_some_us": 999,
        "sys_mem_psi_some_us": None,
        "sys_io_psi_some_us": None,
    }


def test_snapshot_marks_what_the_system_does_not_expose(tmp_path):
    root, proc, _ = make_tree(tmp_path)
    (root / "user.slice/run-x.scope/cpu.pressure").unlink()
    (proc / "pressure/cpu").unlink()
    snapshot = CgroupV2(proc / str(PID) / "cgroup", root).snapshot(proc)
    assert snapshot["cg_cpu_psi_some_us"] is None and snapshot["sys_cpu_psi_some_us"] is None
    assert snapshot["cg_anon_b"] == 1000


def test_parsers_read_the_kernel_formats():
    assert parse_flat_keyed("anon 5\nfile 7\nnome sem número\n") == {"anon": 5, "file": 7}
    text = "some avg10=1.50 avg60=0.00 avg300=0.00 total=42\nfull avg10=0.00 avg60=0.00 avg300=0.00 total=0"
    assert parse_pressure(text)["some"] == {"avg10": 1.5, "avg60": 0.0, "avg300": 0.0, "total": 42}
    assert set(parse_pressure(text)) == {"some", "full"}


def test_process_stat_survives_a_name_with_spaces_and_parentheses(tmp_path):
    _, proc, _ = make_tree(tmp_path)
    assert read_process(PID, proc) == {
        "proc_minflt": 1500,
        "proc_majflt": 3,
        "proc_utime_ticks": 70,
        "proc_stime_ticks": 20,
        "proc_pss_b": 600 * 1024,
        "proc_rss_b": 1500 * 1024,
        "proc_rss_peak_b": 2000 * 1024,
        "proc_voluntary_switches": 7,
        "proc_involuntary_switches": 3,
    }


def test_board_reads_memory_load_network_fan_and_pmic(tmp_path, monkeypatch):
    _, proc, sys_root = make_tree(tmp_path)
    fan = sys_root / "class/hwmon/hwmon2"
    fan.mkdir(parents=True)
    (fan / "fan1_input").write_text("2582\n")
    (fan / "pwm1").write_text("75\n")
    monkeypatch.setattr(metrics, "vcgencmd", lambda *a: "1500016128")
    monkeypatch.setattr(metrics, "vcgencmd_raw", lambda *a: PMIC)
    board = read_board(sys_root, proc)
    assert board == {
        "arm_clock_hz": 1500016128,
        "fan_rpm": 2582,
        "fan_pwm": 75,
        "pmic_power_w": pytest.approx(0.5 * 1.0 + 2.0 * 0.8),
        "sys_mem_available_b": 6000 * 1024,
        "sys_swap_used_b": 500 * 1024,
        "sys_load_1m": 1.25,
        "net": {"lo": {"rx_b": 100, "rx_pkts": 2, "tx_b": 100, "tx_pkts": 2}},
    }


def test_board_without_sources_is_empty(tmp_path, monkeypatch):
    monkeypatch.setattr(metrics, "vcgencmd", lambda *a: None)
    monkeypatch.setattr(metrics, "vcgencmd_raw", lambda *a: None)
    board = read_board(tmp_path / "sys", tmp_path / "proc")
    assert board == dict.fromkeys(board, None) | {"net": {}}
    assert parse_pmic("nada") is None and parse_net_dev(None) == {}


def test_process_that_exited_raises_os_error(tmp_path):
    _, proc, _ = make_tree(tmp_path)
    with pytest.raises(OSError):
        read_process(PID + 1, proc)


def test_core_utilization_is_the_busiest_core(tmp_path):
    _, proc, _ = make_tree(tmp_path)
    before = read_core_ticks(proc)
    assert before == [(155, 965), (465, 2895)]
    after = [(155 + 5, 965 + 10), (465 + 20, 2895 + 100)]
    assert max_core_util_pct(before, after) == pytest.approx(50.0)
    assert max_core_util_pct(before, before) is None
    assert core_util_pct(before, after) == [pytest.approx(50.0), pytest.approx(20.0)]


def test_run_meta_has_governor_and_irq(tmp_path):
    _, proc, sys_root = make_tree(tmp_path)
    meta = platform_meta(sys_root, proc)
    assert meta["cpu_governor"] == {"cpu0": "performance"}
    assert meta["irq_affinity"] == {"eth0": {"35": "0"}}
    assert meta["gpu_backend"] == "none" and meta["page_size_b"] > 0
    assert meta["board_model"] is None and meta["mem_total_b"] == 8000 * 1024


def run_sampler(  ## Roda o amostrador sobre a árvore simulada e devolve as linhas gravadas.
    tmp_path: Path, **options
) -> list[dict]:
    root, proc, sys_root = make_tree(tmp_path)
    out = tmp_path / "resources.ndjson"
    sampler.run(
        PID,
        out,
        0.01,
        proc_root=proc,
        sys_root=sys_root,
        cgroup_root=root,
        kernel="6.12.0",
        **options,
    )
    return [json.loads(line) for line in out.read_text().splitlines()]


def test_sampler_writes_a_header_samples_and_an_end(tmp_path):
    lines = run_sampler(tmp_path, max_samples=3)
    assert [line["type"] for line in lines] == ["meta", "sample", "sample", "sample", "end"]
    header, first, second, *_, end = lines
    assert header["pid"] == PID and header["peak_resettable"] is True
    assert header["cgroup_path"].endswith("user.slice/run-x.scope")
    assert first["cg_anon_b"] == 1000 and first["proc_majflt"] == 3 and first["temp_c"] == 55.0
    assert first["cpu_core_util_max_pct"] is None
    assert first["tick"] == 0 and second["tick"] >= 1
    assert end == {"type": "end", "reason": "max_samples", "samples": 3}


def test_sampler_stops_when_the_worker_exits(tmp_path, monkeypatch):
    answers = iter([{"proc_minflt": 1}, FileNotFoundError("sumiu")])

    def fake(pid, proc_root):
        answer = next(answers)
        if isinstance(answer, Exception):
            raise answer
        return answer

    monkeypatch.setattr(sampler, "read_process", fake)
    lines = run_sampler(tmp_path)
    assert lines[-1] == {"type": "end", "reason": "worker_exited", "samples": 1}


def test_sampler_refuses_to_share_the_workers_cgroup(tmp_path):
    root, proc, sys_root = make_tree(tmp_path)
    (proc / "self/cgroup").write_text("0::/user.slice/run-x.scope\n")
    with pytest.raises(CgroupError, match="mesmo cgroup"):
        sampler.run(
            PID, tmp_path / "x.ndjson", 0.01, proc_root=proc, sys_root=sys_root, cgroup_root=root
        )
    assert not (tmp_path / "x.ndjson").exists()


def test_sampler_never_overwrites_an_existing_log(tmp_path):
    root, proc, sys_root = make_tree(tmp_path)
    out = tmp_path / "resources.ndjson"
    out.write_text("antes\n")
    with pytest.raises(FileExistsError):
        sampler.run(PID, out, 0.01, proc_root=proc, sys_root=sys_root, cgroup_root=root)
    assert out.read_text() == "antes\n"


def test_every_logged_field_is_in_dictionary(tmp_path):
    with DICTIONARY.open(newline="", encoding="utf-8") as file:
        documented = {row["campo"] for row in csv.DictReader(file)}
    logged = {key for line in run_sampler(tmp_path, max_samples=2) for key in line}
    assert logged - documented == set()
