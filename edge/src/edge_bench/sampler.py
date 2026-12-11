## O amostrador: um processo à parte que lê o cgroup e o /proc do worker a cada intervalo e grava uma linha NDJSON por amostra.

import argparse
from datetime import datetime
import json
from pathlib import Path
import signal
import sys
import time

from edge_bench.metrics import (
    CGROUP_ROOT,
    CgroupError,
    CgroupV2,
    cgroup_directory,
    core_util_pct,
    max_core_util_pct,
    platform_meta,
    read_board,
    read_core_ticks,
    read_process,
    read_sensors,
)


def sample(  ## Uma linha de amostra: o tick, os relógios, o cgroup, o worker, os sensores, a placa e a ocupação de cada núcleo.
    cgroup: CgroupV2,
    pid: int,
    tick: int,
    before: list[tuple[int, int]] | None,
    *,
    proc_root: Path,
    sys_root: Path,
) -> tuple[dict, list[tuple[int, int]]]:
    ticks = read_core_ticks(proc_root)
    record = {
        "type": "sample",
        "tick": tick,
        "t_ns": time.monotonic_ns(),
        "wall": datetime.now().astimezone().isoformat(timespec="milliseconds"),
        **cgroup.snapshot(proc_root),
        **read_process(pid, proc_root),
        **read_sensors(sys_root),
        **read_board(sys_root, proc_root),
        "cpu_core_util_max_pct": None if before is None else max_core_util_pct(before, ticks),
        "cpu_core_util_pct": None if before is None else core_util_pct(before, ticks),
    }
    return record, ticks


def run(  ## Amostra o worker até ele sair, até `max_samples` ou até o sinal de parada; devolve quantas amostras gravou.
    pid: int,
    out: Path,
    interval_s: float,
    *,
    proc_root: Path = Path("/proc"),
    sys_root: Path = Path("/sys"),
    cgroup_root: Path = CGROUP_ROOT,
    kernel: str | None = None,
    max_samples: int | None = None,
) -> int:
    cgroup = CgroupV2(proc_root / str(pid) / "cgroup", cgroup_root, kernel)
    if cgroup_directory(proc_root / "self" / "cgroup", cgroup_root) == cgroup.directory:
        raise CgroupError(
            "o amostrador está no mesmo cgroup do worker; rode-o fora do escopo dele"
        )
    header = {
        "type": "meta",
        "pid": pid,
        "interval_s": interval_s,
        "cgroup_source": cgroup.source,
        "cgroup_path": str(cgroup.directory),
        "peak_resettable": cgroup.peak_resettable,
        **platform_meta(sys_root, proc_root),
    }
    reason, count, before = "max_samples", 0, None
    with out.open("x", encoding="utf-8") as file:
        file.write(json.dumps(header) + "\n")
        start = time.monotonic()
        try:
            while max_samples is None or count < max_samples:
                tick = int((time.monotonic() - start) / interval_s)
                try:
                    record, before = sample(
                        cgroup, pid, tick, before, proc_root=proc_root, sys_root=sys_root
                    )
                except OSError:
                    reason = "worker_exited"
                    break
                file.write(json.dumps(record) + "\n")
                file.flush()
                count += 1
                time.sleep(max(0.0, start + (tick + 1) * interval_s - time.monotonic()))
        except KeyboardInterrupt:
            reason = "stopped"
        file.write(json.dumps({"type": "end", "reason": reason, "samples": count}) + "\n")
    cgroup.close()
    return count


def stop(  ## Trata o primeiro SIGTERM como parada limpa e ignora os seguintes (o `uv` repassa o sinal e ele pode chegar duas vezes).
    signum: int, frame
) -> None:
    signal.signal(signal.SIGTERM, signal.SIG_IGN)
    raise KeyboardInterrupt


def main(  ## `python -m edge_bench.sampler --pid PID --out ARQUIVO`: grava as amostras até o worker sair ou o sinal de parada.
    argv: list[str] | None = None,
) -> None:
    parser = argparse.ArgumentParser(prog="python -m edge_bench.sampler")
    parser.add_argument("--pid", type=int, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--interval", type=float, default=1.0)
    args = parser.parse_args(argv)
    if args.out.exists():
        parser.error(f"{args.out} já existe; use outro nome para não sobrescrever")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    signal.signal(signal.SIGTERM, stop)
    try:
        count = run(args.pid, args.out, args.interval)
    except CgroupError as error:
        sys.exit(f"amostrador: {error}")
    print(f"{count} amostras em {args.out}", flush=True)


if __name__ == "__main__":
    main()
