## Gerador de carga em loop aberto: as chegadas seguem um relógio fixo e não esperam a resposta anterior; a fila mostra se o worker acompanha a taxa, e a capacidade é a maior taxa sem crescimento de fila.

import asyncio
from collections.abc import Callable
import time

import numpy as np

CAPACITY_TARGET_PPS = 2035.0
CAPACITY_TARGET_RANGE_PPS = (1611.0, 2761.0)
GROWTH_FRACTION = 0.01
GROWTH_FLOOR = 5.0
SKIP_FRACTION = 0.1
GRID_STEP_S = 0.05
SPIN_BELOW_S = 0.002


def arrival_times(  ## Os instantes de chegada (s, a partir de 0) de uma janela: espaçamento fixo, ou exponencial com semente.
    rate: float, duration_s: float, kind: str = "constante", seed: int = 42
) -> np.ndarray:
    n = int(np.floor(rate * duration_s))
    if kind == "constante":
        return np.arange(n) / rate
    if kind == "poisson":
        gaps = np.random.default_rng(seed).exponential(1 / rate, int(n * 1.2) + 10)
        times = np.cumsum(gaps) - gaps[0]
        return times[times < duration_s]
    raise ValueError(f"tipo de chegada desconhecido: {kind}")


def rate_grid(  ## Uma grade geométrica de taxas, de `low` a `high`, com `points` pontos.
    low: float, high: float, points: int
) -> list[float]:
    return [float(r) for r in np.geomspace(low, high, points)]


def queue_lengths(  ## O tamanho da fila (chegados e não concluídos) em cada instante de `grid`; não concluído = `inf`.
    scheduled: np.ndarray, completed: np.ndarray, grid: np.ndarray
) -> np.ndarray:
    arrived = np.searchsorted(np.sort(scheduled), grid, side="right")
    done = np.searchsorted(np.sort(completed), grid, side="right")
    return arrived - done


def queue_growth(  ## Quanto a fila cresceu na janela: a inclinação da reta ajustada ao tamanho da fila, vezes a duração, sem o começo da janela.
    scheduled: np.ndarray,
    completed: np.ndarray,
    duration_s: float,
    skip_fraction: float = SKIP_FRACTION,
    step_s: float = GRID_STEP_S,
) -> float:
    start = skip_fraction * duration_s
    grid = np.arange(start, duration_s + step_s / 2, step_s)
    if len(grid) < 2:
        return 0.0
    slope = np.polyfit(grid, queue_lengths(scheduled, completed, grid), 1)[0]
    return float(slope * (duration_s - start))


def is_stable(  ## A fila não cresce se o crescimento cabe em máx(1% das chegadas da janela, 5 pedidos).
    growth: float, arrivals: int
) -> bool:
    return growth <= max(GROWTH_FRACTION * arrivals, GROWTH_FLOOR)


def window_summary(  ## O resumo de uma janela: chegadas, concluídos, vazão, crescimento da fila, estabilidade e os percentis do tempo de resposta (espera + serviço).
    rate: float, scheduled: np.ndarray, completed: np.ndarray, duration_s: float, **extra
) -> dict:
    finished = np.isfinite(completed)
    response_ms = (completed[finished] - scheduled[finished]) * 1e3
    growth = queue_growth(scheduled, completed, duration_s)
    p50, p95, p99 = np.percentile(response_ms, [50, 95, 99]) if finished.any() else [np.nan] * 3
    return {
        "taxa_pedida_rps": rate,
        "chegadas": len(scheduled),
        "concluidos": int(finished.sum()),
        "vazao_rps": float(finished.sum() / duration_s),
        "crescimento_da_fila": growth,
        "fila_estavel": is_stable(growth, len(scheduled)),
        "resposta_p50_ms": float(p50),
        "resposta_p95_ms": float(p95),
        "resposta_p99_ms": float(p99),
    } | extra


def capacity(  ## A maior taxa da varredura com fila estável e todas as taxas menores também estáveis; None se a menor já cresce.
    rows: list[dict],
) -> float | None:
    best = None
    for row in sorted(rows, key=lambda r: r["taxa_pedida_rps"]):
        if not row["fila_estavel"]:
            break
        best = row["taxa_pedida_rps"]
    return best


def sweep(  ## Varre a grade em ordem crescente, para depois de `stop_after` taxas instáveis seguidas e refina por bisseção geométrica entre a última estável e a primeira instável.
    measure: Callable[[float], dict],
    grid: list[float],
    refine_steps: int = 5,
    stop_after: int = 2,
) -> list[dict]:
    rows, unstable = [], 0
    for rate in sorted(grid):
        rows.append(measure(rate) | {"etapa": "grade"})
        unstable = 0 if rows[-1]["fila_estavel"] else unstable + 1
        if unstable >= stop_after:
            break
    for _ in range(refine_steps):
        low = capacity(rows)
        above = [r["taxa_pedida_rps"] for r in rows if low is None or r["taxa_pedida_rps"] > low]
        if low is None or not above:
            break
        rate = float(np.sqrt(low * min(above)))
        rows.append(measure(rate) | {"etapa": "refino"})
    return rows


def wait_until(  ## Espera até o instante `due` do `perf_counter`: dorme quando falta muito e gira no fim, para não perder a hora.
    due: float,
) -> None:
    while True:
        left = due - time.perf_counter()
        if left <= 0:
            return
        if left > SPIN_BELOW_S:
            time.sleep(left - SPIN_BELOW_S)


def in_process_window(  ## Uma janela em processo: cada pedido começa na sua hora ou logo que o anterior termina; o que não começou até o fim da janela fica sem conclusão.
    predict: Callable[[np.ndarray], object],
    X: np.ndarray,
    scheduled: np.ndarray,
    duration_s: float,
) -> np.ndarray:
    completed = np.full(len(scheduled), np.inf)
    start = time.perf_counter()
    for i, due in enumerate(scheduled):
        if time.perf_counter() - start >= duration_s:
            break
        wait_until(start + due)
        row = i % len(X)
        predict(X[row : row + 1])
        completed[i] = time.perf_counter() - start
    return completed


def measure_in_process(  ## Mede uma taxa em processo e devolve o resumo da janela.
    predict: Callable[[np.ndarray], object],
    X: np.ndarray,
    rate: float,
    duration_s: float,
    kind: str = "constante",
) -> dict:
    scheduled = arrival_times(rate, duration_s, kind)
    completed = in_process_window(predict, X, scheduled, duration_s)
    return window_summary(rate, scheduled, completed, duration_s)


def http_request(  ## Os bytes de um POST HTTP/1.1 com corpo binário e cabeçalhos extras, conexão persistente.
    path: str, body: bytes, headers: dict[str, str]
) -> bytes:
    lines = [f"POST {path} HTTP/1.1", "Host: 127.0.0.1", f"Content-Length: {len(body)}"]
    lines += [f"{name}: {value}" for name, value in headers.items()]
    return ("\r\n".join(lines) + "\r\n\r\n").encode() + body


async def read_response(  ## Lê uma resposta HTTP/1.1 com `Content-Length`; devolve o status e o corpo.
    reader: asyncio.StreamReader,
) -> tuple[int, bytes]:
    head = await reader.readuntil(b"\r\n\r\n")
    lines = head.decode("latin-1").split("\r\n")
    status = int(lines[0].split()[1])
    length = 0
    for line in lines[1:]:
        name, _, value = line.partition(":")
        if name.strip().lower() == "content-length":
            length = int(value)
    return status, await reader.readexactly(length)


async def http_window(  ## Uma janela via HTTP: o despachante solta cada pedido na sua hora para `connections` conexões persistentes; a fila do cliente conta como fila.
    port: int,
    request: bytes,
    scheduled: np.ndarray,
    duration_s: float,
    connections: int = 32,
) -> tuple[np.ndarray, np.ndarray, set[int]]:
    completed = np.full(len(scheduled), np.inf)
    released = np.full(len(scheduled), np.inf)
    statuses: set[int] = set()
    pending: asyncio.Queue[int] = asyncio.Queue()
    start = time.perf_counter()

    async def worker() -> (
        None
    ):  ## Uma conexão: pega o próximo pedido liberado, envia e espera a resposta.
        reader, writer = await asyncio.open_connection("127.0.0.1", port)
        try:
            while True:
                i = await pending.get()
                writer.write(request)
                await writer.drain()
                status, _ = await read_response(reader)
                completed[i] = time.perf_counter() - start
                statuses.add(status)
        finally:
            writer.close()

    async def dispatch() -> (
        None
    ):  ## Libera cada pedido na sua hora; atrasado, libera assim que acorda.
        for i, due in enumerate(scheduled):
            left = start + due - time.perf_counter()
            if left > 0:
                await asyncio.sleep(left)
            released[i] = time.perf_counter() - start
            pending.put_nowait(i)

    tasks = [asyncio.create_task(worker()) for _ in range(connections)]
    tasks.append(asyncio.create_task(dispatch()))
    await asyncio.sleep(max(0.0, start + duration_s - time.perf_counter()))
    for task in tasks:
        task.cancel()
    await asyncio.gather(*tasks, return_exceptions=True)
    completed[completed > duration_s] = np.inf
    return completed, released, statuses


def measure_http(  ## Mede uma taxa via HTTP e devolve o resumo da janela, com o atraso do despachante (p99 e máximo) e os status recebidos.
    port: int,
    request: bytes,
    rate: float,
    duration_s: float,
    connections: int = 32,
    kind: str = "constante",
) -> dict:
    scheduled = arrival_times(rate, duration_s, kind)
    completed, released, statuses = asyncio.run(
        http_window(port, request, scheduled, duration_s, connections)
    )
    lag_ms = (released[np.isfinite(released)] - scheduled[np.isfinite(released)]) * 1e3
    return window_summary(
        rate,
        scheduled,
        completed,
        duration_s,
        atraso_do_cliente_p99_ms=float(np.percentile(lag_ms, 99)) if len(lag_ms) else np.nan,
        atraso_do_cliente_max_ms=float(lag_ms.max()) if len(lag_ms) else np.nan,
        status_http=sorted(statuses),
    )
