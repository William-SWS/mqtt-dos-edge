## Leituras de cgroup v2, de /proc e de sensores: o que o amostrador grava e o que a plataforma registra.

import os
from pathlib import Path
import platform
import re
import subprocess

CGROUP_ROOT = Path("/sys/fs/cgroup")
PEAK_RESET_KERNEL = (6, 12)
NETWORK_DEVICE = re.compile(r"^(eth|en|wl)\w*$")
PSI_FIELD = re.compile(r"(\w+)=([\d.]+)")
PSS_LINE = re.compile(r"^Pss:\s+(\d+) kB", re.MULTILINE)
CORE_LINE = re.compile(r"cpu\d+")
PMIC_LINE = re.compile(r"^\s*(\S+)_([AV]) \w+\(\d+\)=([\d.]+)[AV]\s*$", re.MULTILINE)
STATUS_FIELDS = {
    "VmRSS": "proc_rss_b",
    "VmHWM": "proc_rss_peak_b",
    "voluntary_ctxt_switches": "proc_voluntary_switches",
    "nonvoluntary_ctxt_switches": "proc_involuntary_switches",
}


def read_text(  ## O texto do arquivo, ou `None` se ele não existe ou não pode ser lido.
    path: Path,
) -> str | None:
    try:
        return path.read_text()
    except OSError:
        return None


def kernel_at_least(  ## Se o kernel (como em `platform.release()`) é pelo menos a versão mínima (maior, menor).
    release: str, minimum: tuple[int, int]
) -> bool:
    match = re.match(r"(\d+)\.(\d+)", release)
    return match is not None and (int(match[1]), int(match[2])) >= minimum


def parse_flat_keyed(  ## Os pares "chave número" de `memory.stat` e `cpu.stat`.
    text: str,
) -> dict[str, int]:
    pairs = (line.split() for line in text.splitlines())
    return {p[0]: int(p[1]) for p in pairs if len(p) == 2 and p[1].lstrip("-").isdigit()}


def parse_pressure(  ## Cada linha de um arquivo de pressão (some, full) em avg10, avg60, avg300 e total.
    text: str,
) -> dict[str, dict[str, float]]:
    pressure = {}
    for line in text.splitlines():
        kind, _, rest = line.partition(" ")
        pressure[kind] = {name: float(value) for name, value in PSI_FIELD.findall(rest)}
    return pressure


def pressure_some_us(  ## O tempo total, em microssegundos, em que alguma tarefa esperou; `None` sem o arquivo.
    text: str | None,
) -> int | None:
    some = None if text is None else parse_pressure(text).get("some")
    return None if some is None else int(some["total"])


def cgroup_directory(  ## O diretório do cgroup v2 que `proc_cgroup` (a linha "0::") aponta, sem conferir se ele existe.
    proc_cgroup: Path, root: Path = CGROUP_ROOT
) -> Path:
    text = read_text(proc_cgroup)
    if text is None:
        raise CgroupError(f"não consegui ler {proc_cgroup}")
    paths = [line.split(":", 2)[2] for line in text.splitlines() if line.startswith("0::")]
    if not paths:
        raise CgroupError(f"{proc_cgroup} não tem a linha '0::': o sistema não usa cgroup v2")
    return root / paths[0].strip().lstrip("/")


class CgroupError(RuntimeError):  ## Por que o cgroup do worker não serve para medir.
    pass


class CgroupV2:  ## O cgroup v2 de um processo: as leituras do worker e o pico de memória, que zera pelo mesmo descritor.
    def __init__(  ## Resolve o diretório pelo arquivo `cgroup` do processo e recusa se o controlador `memory` não estiver ativo.
        self,
        proc_cgroup: Path = Path("/proc/self/cgroup"),
        root: Path = CGROUP_ROOT,
        kernel: str | None = None,
    ) -> None:
        self.source = str(proc_cgroup)
        self.directory = cgroup_directory(proc_cgroup, root)
        controllers = read_text(self.directory / "cgroup.controllers")
        if controllers is None:
            raise CgroupError(f"{self.directory} não existe ou não é um cgroup v2")
        if "memory" not in controllers.split():
            raise CgroupError(
                f"o controlador memory não está ativo em {self.directory} "
                f"(ativos: {controllers.split()}); no Raspberry Pi OS, acrescente "
                "`cgroup_enable=memory cgroup_memory=1` ao /boot/firmware/cmdline.txt e reinicie"
            )
        self.peak_resettable = kernel_at_least(kernel or platform.release(), PEAK_RESET_KERNEL)
        self._peak = None

    def reset_peak(  ## Zera o pico pelo único descritor de `memory.peak`; sem suporte do kernel, devolve `False` e não escreve.
        self,
    ) -> bool:
        if not self.peak_resettable:
            return False
        if self._peak is None:
            self._peak = open(self.directory / "memory.peak", "r+b", buffering=0)  # noqa: SIM115 (o descritor fica aberto)
        self._peak.write(b"reset")
        return True

    def read_peak(  ## O pico em bytes, lido pelo descritor aberto no reset, se houver; senão, pelo arquivo.
        self,
    ) -> int | None:
        if self._peak is not None:
            self._peak.seek(0)
            return int(self._peak.read())
        text = read_text(self.directory / "memory.peak")
        return None if text is None else int(text)

    def close(  ## Fecha o descritor do pico, se foi aberto.
        self,
    ) -> None:
        if self._peak is not None:
            self._peak.close()
            self._peak = None

    def snapshot(  ## Uma leitura de `memory.stat`, `cpu.stat`, `cpu.pressure` e, se existir, `/proc/pressure/cpu`; o que falta vira `None`.
        self, proc_root: Path = Path("/proc")
    ) -> dict[str, int | None]:
        memory = parse_flat_keyed(read_text(self.directory / "memory.stat") or "")
        cpu = parse_flat_keyed(read_text(self.directory / "cpu.stat") or "")
        current = read_text(self.directory / "memory.current")
        swap = read_text(self.directory / "memory.swap.current")
        events = parse_flat_keyed(read_text(self.directory / "memory.events") or "")
        return {
            "cg_anon_b": memory.get("anon"),
            "cg_file_b": memory.get("file"),
            "cg_mem_current_b": None if current is None else int(current),
            "cg_peak_b": self.read_peak(),
            "cg_cpu_usage_us": cpu.get("usage_usec"),
            "cg_cpu_user_us": cpu.get("user_usec"),
            "cg_cpu_system_us": cpu.get("system_usec"),
            "cg_nr_throttled": cpu.get("nr_throttled"),
            "cg_throttled_us": cpu.get("throttled_usec"),
            "cg_swap_current_b": None if swap is None else int(swap),
            "cg_mem_max_events": events.get("max"),
            "cg_oom_kills": events.get("oom_kill"),
            "cg_cpu_psi_some_us": pressure_some_us(read_text(self.directory / "cpu.pressure")),
            "cg_mem_psi_some_us": pressure_some_us(read_text(self.directory / "memory.pressure")),
            "cg_io_psi_some_us": pressure_some_us(read_text(self.directory / "io.pressure")),
            "sys_cpu_psi_some_us": pressure_some_us(read_text(proc_root / "pressure/cpu")),
            "sys_mem_psi_some_us": pressure_some_us(read_text(proc_root / "pressure/memory")),
            "sys_io_psi_some_us": pressure_some_us(read_text(proc_root / "pressure/io")),
        }


def read_governor(  ## O governor de cada CPU, lido do sysfs; vazio se a máquina não expõe o cpufreq.
    sys_root: Path = Path("/sys"),
) -> dict[str, str]:
    files = sorted((sys_root / "devices/system/cpu").glob("cpu[0-9]*/cpufreq/scaling_governor"))
    return {file.parts[-3]: file.read_text().strip() for file in files}


def read_irq_affinity(  ## A afinidade (lista de CPUs) de cada IRQ das placas de rede, lida do /proc.
    proc_root: Path = Path("/proc"),
) -> dict[str, dict[str, str | None]]:
    try:
        lines = (proc_root / "interrupts").read_text().splitlines()[1:]
    except OSError:
        return {}
    affinity: dict[str, dict[str, str | None]] = {}
    for line in lines:
        fields = line.split()
        irq = fields[0].rstrip(":") if fields else ""
        if irq.isdigit() and NETWORK_DEVICE.match(fields[-1]):
            file = proc_root / "irq" / irq / "smp_affinity_list"
            affinity.setdefault(fields[-1], {})[irq] = (
                file.read_text().strip() if file.exists() else None
            )
    return affinity


def vcgencmd(  ## A saída de `vcgencmd <argumentos>` sem o prefixo "nome="; `None` se o comando não existe ou falha.
    *arguments: str,
) -> str | None:
    command = ["vcgencmd", *arguments]
    try:
        done = subprocess.run(command, capture_output=True, text=True, timeout=2, check=True)
    except (OSError, subprocess.SubprocessError):
        return None
    return done.stdout.strip().partition("=")[2] or None


def read_sensors(  ## A temperatura do chip, a frequência da CPU 0 e o `throttled` (por exemplo "0x0") neste instante; `None` onde falta a fonte.
    sys_root: Path = Path("/sys"),
) -> dict[str, float | int | str | None]:
    temp = read_text(sys_root / "class/thermal/thermal_zone0/temp")
    freq = read_text(sys_root / "devices/system/cpu/cpu0/cpufreq/scaling_cur_freq")
    return {
        "temp_c": None if temp is None else int(temp) / 1000,
        "freq_khz": None if freq is None else int(freq),
        "throttled": vcgencmd("get_throttled"),
    }


def read_process(  ## As faltas de página, a CPU e o PSS de um processo, lidos de `/proc/<pid>`; levanta `OSError` se ele já saiu.
    pid: int, proc_root: Path = Path("/proc")
) -> dict[str, int | None]:
    stat = (proc_root / str(pid) / "stat").read_text()
    rest = stat[stat.rindex(")") + 2 :].split()
    smaps = (proc_root / str(pid) / "smaps_rollup").read_text()
    pss = PSS_LINE.search(smaps)
    status = parse_status(read_text(proc_root / str(pid) / "status") or "")
    return {
        "proc_minflt": int(rest[7]),
        "proc_majflt": int(rest[9]),
        "proc_utime_ticks": int(rest[11]),
        "proc_stime_ticks": int(rest[12]),
        "proc_pss_b": None if pss is None else int(pss[1]) * 1024,
        **{name: status.get(field) for field, name in STATUS_FIELDS.items()},
    }


def parse_status(  ## Os campos numéricos de `/proc/<pid>/status` e de `/proc/meminfo`; os em kB viram bytes.
    text: str,
) -> dict[str, int]:
    out = {}
    for line in text.splitlines():
        key, _, rest = line.partition(":")
        value = rest.split()
        if value and value[0].isdigit():
            out[key] = int(value[0]) * (1024 if value[1:] == ["kB"] else 1)
    return out


def read_core_ticks(  ## Os ticks ocupados e totais de cada núcleo, de `/proc/stat`.
    proc_root: Path = Path("/proc"),
) -> list[tuple[int, int]]:
    cores = []
    for line in (proc_root / "stat").read_text().splitlines():
        name, *values = line.split()
        if CORE_LINE.fullmatch(name):
            ticks = [int(value) for value in values[:8]]
            cores.append((sum(ticks) - ticks[3] - ticks[4], sum(ticks)))
    return cores


def core_util_pct(  ## A ocupação, em %, de cada núcleo de uma leitura de `read_core_ticks` para a outra; None no núcleo que não andou.
    before: list[tuple[int, int]], after: list[tuple[int, int]]
) -> list[float | None]:
    return [
        100 * (busy1 - busy0) / (total1 - total0) if total1 > total0 else None
        for (busy0, total0), (busy1, total1) in zip(before, after, strict=False)
    ]


def max_core_util_pct(  ## A maior ocupação, em %, entre os núcleos que andaram de uma leitura de `read_core_ticks` para a outra.
    before: list[tuple[int, int]], after: list[tuple[int, int]]
) -> float | None:
    shares = [share for share in core_util_pct(before, after) if share is not None]
    return max(shares) if shares else None


def parse_pmic(  ## A potência somada dos trilhos do PMIC (corrente × tensão de cada trilho com as duas leituras), em W; None sem leituras.
    text: str | None,
) -> float | None:
    readings: dict[str, dict[str, float]] = {}
    for rail, kind, value in PMIC_LINE.findall(text or ""):
        readings.setdefault(rail, {})[kind] = float(value)
    watts = [r["A"] * r["V"] for r in readings.values() if "A" in r and "V" in r]
    return sum(watts) if watts else None


def parse_net_dev(  ## Bytes e pacotes recebidos e enviados de cada interface, de `/proc/net/dev`.
    text: str | None,
) -> dict[str, dict[str, int]]:
    out = {}
    for line in (text or "").splitlines()[2:]:
        name, _, rest = line.partition(":")
        values = rest.split()
        if len(values) >= 10:
            out[name.strip()] = {
                "rx_b": int(values[0]),
                "rx_pkts": int(values[1]),
                "tx_b": int(values[8]),
                "tx_pkts": int(values[9]),
            }
    return out


def vcgencmd_raw(  ## A saída inteira de `vcgencmd <argumentos>`; `None` se o comando não existe ou falha.
    *arguments: str,
) -> str | None:
    try:
        done = subprocess.run(
            ["vcgencmd", *arguments], capture_output=True, text=True, timeout=2, check=True
        )
    except (OSError, subprocess.SubprocessError):
        return None
    return done.stdout


def read_board(  ## O resto da placa neste instante: relógio real do ARM, ventoinha, potência do PMIC, memória livre e swap do sistema, carga e rede.
    sys_root: Path = Path("/sys"), proc_root: Path = Path("/proc")
) -> dict:
    clock = vcgencmd("measure_clock", "arm")
    fans = sorted((sys_root / "class/hwmon").glob("hwmon*/fan1_input"))
    fan_rpm = read_text(fans[0]) if fans else None
    fan_pwm = read_text(fans[0].with_name("pwm1")) if fans else None
    memory = parse_status(read_text(proc_root / "meminfo") or "")
    swap = (
        memory["SwapTotal"] - memory["SwapFree"]
        if {"SwapTotal", "SwapFree"} <= memory.keys()
        else None
    )
    load = (read_text(proc_root / "loadavg") or "").split()
    return {
        "arm_clock_hz": None if clock is None else int(clock),
        "fan_rpm": None if fan_rpm is None else int(fan_rpm),
        "fan_pwm": None if fan_pwm is None else int(fan_pwm),
        "pmic_power_w": parse_pmic(vcgencmd_raw("pmic_read_adc")),
        "sys_mem_available_b": memory.get("MemAvailable"),
        "sys_swap_used_b": swap,
        "sys_load_1m": float(load[0]) if load else None,
        "net": parse_net_dev(read_text(proc_root / "net/dev")),
    }


def platform_meta(  ## O que a plataforma é e como está controlada: kernel, página, governor, IRQs e a divisão de memória da GPU.
    sys_root: Path = Path("/sys"), proc_root: Path = Path("/proc")
) -> dict:
    gpu = vcgencmd("get_mem", "gpu")
    model = read_text(proc_root / "device-tree/model")
    return {
        "board_model": None if model is None else model.strip("\x00\n"),
        "mem_total_b": parse_status(read_text(proc_root / "meminfo") or "").get("MemTotal"),
        "kernel": platform.release(),
        "machine": platform.machine(),
        "page_size_b": os.sysconf("SC_PAGE_SIZE"),
        "gpu_backend": "none",
        "gpu_mem_split_mb": None if gpu is None else int(gpu.rstrip("M")),
        "cpu_governor": read_governor(sys_root),
        "irq_affinity": read_irq_affinity(proc_root),
    }
