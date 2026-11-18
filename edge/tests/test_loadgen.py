import asyncio
import socket
import threading
import time

import numpy as np
import pytest

from edge_bench.loadgen import (
    arrival_times,
    capacity,
    http_request,
    is_stable,
    measure_http,
    measure_in_process,
    queue_growth,
    rate_grid,
    sweep,
)
from edge_bench.stress import connect_packet, publish_at_rate, publish_packet, remaining_length


def single_server(  ## As conclusões de uma fila com um servidor de tempo fixo `service_s` e as chegadas dadas.
    scheduled: np.ndarray, service_s: float
) -> np.ndarray:
    completed = np.empty(len(scheduled))
    free = 0.0
    for i, arrival in enumerate(scheduled):
        free = max(free, arrival) + service_s
        completed[i] = free
    return completed


def window(  ## Uma janela simulada: chegadas na taxa, serviço fixo e o que passou do fim sem conclusão.
    rate: float, service_s: float, duration_s: float = 10.0
) -> tuple[np.ndarray, np.ndarray]:
    scheduled = arrival_times(rate, duration_s)
    completed = single_server(scheduled, service_s)
    completed[completed > duration_s] = np.inf
    return scheduled, completed


def test_arrival_times_constant_and_poisson():
    constant = arrival_times(100, 2.0)
    assert len(constant) == 200 and np.allclose(np.diff(constant), 0.01)
    poisson = arrival_times(1000, 5.0, "poisson")
    assert poisson[0] == 0 and poisson[-1] < 5.0
    assert len(poisson) == pytest.approx(5000, rel=0.05)
    assert np.array_equal(poisson, arrival_times(1000, 5.0, "poisson"))
    with pytest.raises(ValueError):
        arrival_times(10, 1, "rajada")
    grid = rate_grid(10, 1000, 3)
    assert grid == pytest.approx([10, 100, 1000])


def test_queue_grows_only_above_the_service_rate():
    below = window(400, 0.002)
    above = window(600, 0.002)
    assert queue_growth(*below, 10.0) == pytest.approx(0, abs=1)
    growth = queue_growth(*above, 10.0)
    assert growth == pytest.approx((600 - 500) * 9, rel=0.05)
    assert is_stable(queue_growth(*below, 10.0), len(below[0]))
    assert not is_stable(growth, len(above[0]))
    assert is_stable(4.0, 10) and not is_stable(6.0, 10)


def test_capacity_is_highest_rate_with_stable_queue():
    rows = [
        {"taxa_pedida_rps": r, "fila_estavel": s}
        for r, s in [(10, True), (100, True), (1000, False), (500, True), (2000, True)]
    ]
    assert capacity(rows) == 500
    assert capacity([{"taxa_pedida_rps": 10, "fila_estavel": False}]) is None

    calls = []

    def measure(rate: float) -> dict:
        calls.append(rate)
        return {"taxa_pedida_rps": rate, "fila_estavel": rate <= 700}

    found = sweep(measure, rate_grid(10, 100_000, 5), refine_steps=6)
    assert 100_000 not in calls
    assert capacity(found) == pytest.approx(700, rel=0.15)
    assert capacity(found) <= 700
    assert [r["etapa"] for r in found].count("refino") == 6


def test_in_process_window_with_a_fixed_service_time():
    X = np.zeros((10, 2))

    def predict(batch: np.ndarray) -> None:
        time.sleep(0.004)

    slow = measure_in_process(predict, X, 100, 1.0)
    assert slow["fila_estavel"] and slow["concluidos"] == slow["chegadas"] == 100
    assert slow["resposta_p50_ms"] == pytest.approx(4, abs=2)
    fast = measure_in_process(predict, X, 1000, 1.0)
    assert not fast["fila_estavel"]
    assert fast["vazao_rps"] < 260


def slow_http_server(  ## Um servidor HTTP mínimo num fio à parte: um pedido por vez, `service_s` por pedido, corpo de 1 byte.
    service_s: float,
) -> tuple[int, threading.Event]:
    ready, stop = threading.Event(), threading.Event()
    port = []

    async def serve() -> None:
        lock = asyncio.Lock()

        async def handle(reader, writer) -> None:
            try:
                while True:
                    head = await reader.readuntil(b"\r\n\r\n")
                    length = next(
                        int(line.split(b":")[1])
                        for line in head.split(b"\r\n")
                        if line.lower().startswith(b"content-length")
                    )
                    await reader.readexactly(length)
                    async with lock:
                        time.sleep(service_s)  # noqa: ASYNC251 (serializa como o worker)
                    writer.write(b"HTTP/1.1 200 OK\r\nContent-Length: 1\r\n\r\n\x00")
                    await writer.drain()
            except (asyncio.IncompleteReadError, ConnectionError):
                writer.close()

        server = await asyncio.start_server(handle, "127.0.0.1", 0)
        port.append(server.sockets[0].getsockname()[1])
        ready.set()
        while not stop.is_set():
            await asyncio.sleep(0.05)
        server.close()

    threading.Thread(target=asyncio.run, args=(serve(),), daemon=True).start()
    ready.wait(5)
    return port[0], stop


def test_http_window_against_a_slow_server():
    port, stop = slow_http_server(0.005)
    request = http_request("/predict", b"\x00" * 8, {"X-Rows": "1"})
    assert request.startswith(b"POST /predict HTTP/1.1\r\n") and b"Content-Length: 8" in request
    try:
        light = measure_http(port, request, 50, 1.0, connections=4)
        heavy = measure_http(port, request, 1000, 1.0, connections=4)
    finally:
        stop.set()
    assert light["fila_estavel"] and light["status_http"] == [200]
    assert light["concluidos"] >= 48
    assert not heavy["fila_estavel"]
    assert heavy["vazao_rps"] < 260


def test_mqtt_packets_and_publisher_rate():
    assert remaining_length(0) == b"\x00"
    assert remaining_length(127) == b"\x7f"
    assert remaining_length(128) == b"\x80\x01"
    assert remaining_length(16_383) == b"\xff\x7f"
    connect = connect_packet("x")
    assert connect[0] == 0x10 and connect[2:8] == b"\x00\x04MQTT"
    publish = publish_packet("t", b"ab")
    assert publish == b"\x30\x05\x00\x01tab"

    listener = socket.create_server(("127.0.0.1", 0))
    port = listener.getsockname()[1]
    received = []

    def broker() -> None:
        conn, _ = listener.accept()
        conn.recv(64)
        conn.sendall(b"\x20\x02\x00\x00")
        data = b""
        while chunk := conn.recv(65536):
            data += chunk
        received.append(data)
        conn.close()

    thread = threading.Thread(target=broker, daemon=True)
    thread.start()
    stats = publish_at_rate(port, 200, duration_s=0.5, payload_bytes=8)
    thread.join(5)
    listener.close()
    assert stats["publicadas"] == 100
    assert stats["taxa_obtida_msg_s"] == pytest.approx(200, rel=0.1)
    packet = publish_packet("sensores/medicao", bytes(8))
    assert received[0] == packet * 100
