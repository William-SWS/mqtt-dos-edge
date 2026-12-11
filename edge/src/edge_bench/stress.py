## Níveis de carga concorrente e perfis de dispositivo, declarados uma única vez, e os estressores que sobem em volta de uma célula: stress-ng, broker mosquitto e um publicador MQTT em taxa fixa.

import argparse
import json
import os
from pathlib import Path
import shutil
import signal
import socket
import subprocess
import sys
import time
from typing import NamedTuple, Self

STRESS_CPUS = "0,3"
MQTT_PORT = 18830
MQTT_TOPIC = "sensores/medicao"
MQTT_PAYLOAD_BYTES = 64
SETTLE_S = 5.0
CPU_FULL = ("--cpu", "2", "--cpu-load", "100")
MEMORY_HELD = ("--vm", "1", "--vm-bytes", "1536M", "--vm-hang", "0")
MOST_MEMORY_HELD = ("--vm", "1", "--vm-bytes", "6144M", "--vm-hang", "0")
BANDWIDTH_AND_CARD = ("--stream", "1", "--hdd", "1", "--hdd-bytes", "256M")


class Level(
    NamedTuple
):  ## Um nível de carga concorrente: os argumentos do stress-ng (vazio = nada) e a taxa de publicações MQTT (None = sem broker).
    name: str
    stress_ng: tuple[str, ...] = ()
    mqtt_rate: int | None = None


class Profile(
    NamedTuple
):  ## Um perfil de dispositivo: a cota de CPU (% de um núcleo) e o teto de memória do escopo do worker; None = sem limite.
    name: str
    cpu_quota_pct: int | None = None
    memory_max_mib: int | None = None


BASELINE_LEVEL = "sem-carga"
BASELINE_PROFILE = "sem-limite"
LEVELS = (
    Level(BASELINE_LEVEL),
    Level("cpu-dois-nucleos-50pct", ("--cpu", "2", "--cpu-load", "50")),
    Level("cpu-dois-nucleos-100pct", CPU_FULL),
    Level("cpu-100pct-e-mqtt-130-msg-s", CPU_FULL, 130),
    Level("cpu-100pct-e-mqtt-2000-msg-s", CPU_FULL, 2000),
    Level("cpu-100pct-e-1536-mib-ocupados", CPU_FULL + MEMORY_HELD),
    Level("cpu-100pct-e-6144-mib-ocupados", CPU_FULL + MOST_MEMORY_HELD),
    Level("cpu-ram-banda-de-memoria-e-cartao", CPU_FULL + MEMORY_HELD + BANDWIDTH_AND_CARD),
)
MANIPULATION_ORDER = (
    BASELINE_LEVEL,
    "cpu-dois-nucleos-50pct",
    "cpu-dois-nucleos-100pct",
    "cpu-100pct-e-1536-mib-ocupados",
    "cpu-ram-banda-de-memoria-e-cartao",
)
PROFILES = (
    Profile(BASELINE_PROFILE),
    Profile("um-nucleo-1024-mib", None, 1024),
    Profile("meio-nucleo-512-mib", 50, 512),
    Profile("um-quinto-de-nucleo-256-mib", 20, 256),
)
LEVELS_BY_NAME = {level.name: level for level in LEVELS}
PROFILES_BY_NAME = {profile.name: profile for profile in PROFILES}


def scope_properties(  ## As propriedades do `systemd-run` que impõem o perfil ao escopo do worker.
    profile: Profile,
) -> tuple[str, ...]:
    properties = []
    if profile.cpu_quota_pct is not None:
        properties.append(f"CPUQuota={profile.cpu_quota_pct}%")
    if profile.memory_max_mib is not None:
        properties.append(f"MemoryMax={profile.memory_max_mib}M")
    return tuple(properties)


def missing_tools(  ## As ferramentas que os níveis pedidos usam e não estão no PATH.
    levels: list[Level],
) -> list[str]:
    needed = set()
    for level in levels:
        if level.stress_ng:
            needed.add("stress-ng")
        if level.mqtt_rate:
            needed.add("mosquitto")
    return sorted(tool for tool in needed if shutil.which(tool) is None)


def remaining_length(  ## O campo "remaining length" do MQTT: 7 bits por byte, o bit alto diz que há mais.
    n: int,
) -> bytes:
    out = bytearray()
    while True:
        n, digit = divmod(n, 128)
        out.append(digit | (0x80 if n else 0))
        if not n:
            return bytes(out)


def mqtt_string(  ## Uma string MQTT: tamanho em 2 bytes e o texto em UTF-8.
    text: str,
) -> bytes:
    data = text.encode()
    return len(data).to_bytes(2, "big") + data


def connect_packet(  ## O CONNECT do MQTT 3.1.1 com sessão limpa e sem usuário.
    client_id: str, keepalive_s: int = 60
) -> bytes:
    body = mqtt_string("MQTT") + bytes([4, 0x02]) + keepalive_s.to_bytes(2, "big")
    body += mqtt_string(client_id)
    return bytes([0x10]) + remaining_length(len(body)) + body


def publish_packet(  ## Um PUBLISH com QoS 0 (sem confirmação do broker).
    topic: str, payload: bytes
) -> bytes:
    body = mqtt_string(topic) + payload
    return bytes([0x30]) + remaining_length(len(body)) + body


def publish_at_rate(  ## Publica em loop aberto, na taxa pedida, até `duration_s` ou até o sinal de parada; devolve quantas publicou e o atraso.
    port: int,
    rate: float,
    duration_s: float | None = None,
    payload_bytes: int = MQTT_PAYLOAD_BYTES,
    host: str = "127.0.0.1",
) -> dict:
    stopping = []
    signal.signal(signal.SIGTERM, lambda *_: stopping.append(True))
    conn = socket.create_connection((host, port), timeout=10)
    conn.sendall(connect_packet(f"carga-{os.getpid()}"))
    ack = conn.recv(4)
    if len(ack) < 4 or ack[0] != 0x20 or ack[3] != 0:
        raise RuntimeError(f"o broker recusou a conexão: {ack!r}")
    packet = publish_packet(MQTT_TOPIC, bytes(payload_bytes))
    interval = 1 / rate
    start = time.perf_counter()
    sent, worst_lag = 0, 0.0
    while not stopping:
        due = start + sent * interval
        now = time.perf_counter()
        if duration_s is not None and due - start >= duration_s:
            break
        if due > now:
            time.sleep(due - now)
        else:
            worst_lag = max(worst_lag, now - due)
        conn.sendall(packet)
        sent += 1
    elapsed = time.perf_counter() - start
    conn.close()
    return {
        "taxa_pedida_msg_s": rate,
        "publicadas": sent,
        "segundos": elapsed,
        "taxa_obtida_msg_s": sent / elapsed if elapsed else 0.0,
        "maior_atraso_s": worst_lag,
    }


class Stressors:  ## Sobe os estressores de um nível (nos núcleos de estresse), espera assentarem e derruba tudo na saída.
    def __init__(  ## `workdir` recebe os logs e o arquivo temporário do teste de cartão.
        self,
        level: Level,
        workdir: Path,
        *,
        cpus: str = STRESS_CPUS,
        mqtt_port: int = MQTT_PORT,
        settle_s: float = SETTLE_S,
    ):
        self.level, self.workdir, self.cpus = level, Path(workdir).resolve(), cpus
        self.mqtt_port, self.settle_s = mqtt_port, settle_s
        self.processes: list[tuple[str, subprocess.Popen]] = []
        self.publisher_stats = self.workdir / "publicador.json"

    def start(  ## Lança um processo nos núcleos de estresse, com a saída num log.
        self, name: str, command: list[str]
    ) -> None:
        log = (self.workdir / f"{name}.log").open("w")
        process = subprocess.Popen(
            ["taskset", "-c", self.cpus, *command], stdout=log, stderr=log, cwd=self.workdir
        )
        self.processes.append((name, process))

    def __enter__(  ## Sobe stress-ng, broker e publicador (os que o nível pede) e confere que continuam vivos depois de assentar.
        self,
    ) -> Self:
        self.workdir.mkdir(parents=True, exist_ok=True)
        self.publisher_stats.unlink(missing_ok=True)
        if self.level.stress_ng:
            self.start(
                "stress-ng",
                ["stress-ng", *self.level.stress_ng, "--temp-path", str(self.workdir), "--quiet"],
            )
        if self.level.mqtt_rate:
            self.start("mosquitto", ["mosquitto", "-p", str(self.mqtt_port)])
            time.sleep(1.0)
            self.start(
                "publicador",
                [
                    sys.executable, "-m", "edge_bench.stress", "publish",
                    "--port", str(self.mqtt_port), "--rate", str(self.level.mqtt_rate),
                    "--out", str(self.publisher_stats),
                ],
            )  # fmt: skip
        if self.processes:
            time.sleep(self.settle_s)
        dead = [name for name, process in self.processes if process.poll() is not None]
        if dead:
            self.stop()
            raise RuntimeError(f"estressor saiu antes da célula: {dead}; veja {self.workdir}")
        return self

    def alive(  ## Os estressores que ainda rodam, por nome.
        self,
    ) -> list[str]:
        return [name for name, process in self.processes if process.poll() is None]

    def stop(  ## Derruba na ordem inversa (o publicador antes do broker), com SIGTERM e, se preciso, SIGKILL.
        self,
    ) -> None:
        for _, process in reversed(self.processes):
            if process.poll() is None:
                process.terminate()
                try:
                    process.wait(30)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait()
        self.processes = []

    def __exit__(self, *exc) -> None:  ## Derruba tudo, mesmo se a célula falhou.
        self.stop()


def stress_record(  ## O que fica no registro da célula sobre os estressores: quem estava vivo no fim e a taxa MQTT obtida.
    stressors: Stressors, alive_at_end: list[str]
) -> dict:
    expected = [name for name, _ in stressors.processes]
    record = {"estressores": expected, "estressores_vivos_no_fim": alive_at_end}
    if stressors.publisher_stats.exists():
        record["publicador"] = json.loads(stressors.publisher_stats.read_text())
    return record


def main(  ## `python -m edge_bench.stress publish`: o publicador MQTT em taxa fixa (o orquestrador o lança nos núcleos de estresse).
    argv: list[str] | None = None,
) -> None:
    parser = argparse.ArgumentParser(prog="python -m edge_bench.stress")
    sub = parser.add_subparsers(dest="command", required=True)
    publish = sub.add_parser("publish")
    publish.add_argument("--port", type=int, default=MQTT_PORT)
    publish.add_argument("--rate", type=float, required=True)
    publish.add_argument("--duration", type=float)
    publish.add_argument("--payload-bytes", type=int, default=MQTT_PAYLOAD_BYTES)
    publish.add_argument("--out", type=Path)
    args = parser.parse_args(argv)
    stats = publish_at_rate(args.port, args.rate, args.duration, args.payload_bytes)
    if args.out:
        args.out.write_text(json.dumps(stats, indent=1))
    print(json.dumps(stats))


if __name__ == "__main__":
    main()
