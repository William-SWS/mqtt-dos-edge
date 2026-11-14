## Calcula, a partir dos dados brutos do SLA via HTTP, os CSVs agregados e os ICs (bootstrap em blocos, semente 42).

import csv
import json
import re
from pathlib import Path

import numpy as np
from scipy import stats

AQUI = Path(__file__).parent
RAIZ = AQUI.parents[1] / "outputs" / "paper_protocol" / "device" / "sla_http"  ## dados brutos (não versionados)
EM_PROCESSO = AQUI.parent / "bateria-ref-2026-11-12" / "dados" / "ref_latencias_agregado_ic.csv"
SAIDA = AQUI / "dados"
NB = 2000
SLA_MS = 10.0
MODELOS = ["DecisionTree", "LDA", "GaussianNB", "QDA", "GradientBoosting", "SVM", "RandomForest"]
ENDPOINTS = ["ping", "predict", "predict_json"]


def acf_lags(x, maxlag):  ## Autocorrelação até `maxlag`, por FFT.
    x = x - x.mean()
    n = len(x)
    f = np.fft.rfft(x, 2 * n)
    a = np.fft.irfft(f * np.conj(f))[: maxlag + 1]
    return a / a[0]


def block_len(reps):  ## Comprimento do bloco: primeiro lag em que a autocorrelação média cai abaixo de 2/√n (entre 10 e n/10).
    R, n = reps.shape
    cap = max(10, n // 10)
    a = np.mean([acf_lags(r, cap) for r in reps], axis=0)
    k = next((i for i in range(1, cap + 1) if a[i] < 2 / np.sqrt(n)), cap)
    return int(min(max(k, 10), cap))


def boot(reps, l, seed=42):  ## Bootstrap de dois níveis (repetições; blocos circulares de chamadas): IC de 95% do p95 e do p99.
    rng = np.random.default_rng(seed)
    R, n = reps.shape
    m = -(-n // l)
    ar = np.arange(l)
    res = np.empty((NB, 2))
    for i in range(NB):
        idx = rng.integers(0, R, R)
        pos = ((rng.integers(0, n, (R, m))[:, :, None] + ar) % n).reshape(R, m * l)[:, :n]
        res[i] = np.percentile(reps[idx[:, None], pos], [95, 99])
    return np.percentile(res, [2.5, 97.5], axis=0)  # [[lo95, lo99], [hi95, hi99]]


def lag1(x):  ## Autocorrelação de lag 1.
    x = x - x.mean()
    return float((x[:-1] * x[1:]).sum() / (x * x).sum())


def t_interval(values):  ## IC-t de 95% da média das repetições.
    v = np.asarray(values)
    half = stats.t.ppf(0.975, len(v) - 1) * v.std(ddof=1) / np.sqrt(len(v))
    return v.mean() - half, v.mean() + half


def load(model, name):  ## Durações (ms) de todas as repetições de um endpoint: matriz repetições × chamadas.
    files = sorted((RAIZ / f"LowVariance__{model}").glob(f"{name}_rep*.npy"))
    return np.array([np.load(f) for f in files], dtype=float) / 1e6


def in_process_p50():  ## p50 em processo (ms) de B = 1 da bateria de 12/11, por modelo.
    rows = csv.DictReader(EM_PROCESSO.open())
    return {r["configuracao"].split("__")[-1]: float(r["p50_us"]) / 1e3
            for r in rows if r["B"] == "1" and r["configuracao"].startswith("LowVariance__")}


SAIDA.mkdir(exist_ok=True)
base = in_process_p50()
latency, decomposition, drift = [], [], []
medians = {}
for model in MODELOS:
    for name in ENDPOINTS:
        reps = load(model, name)
        R, n = reps.shape
        p50, p95, p99 = np.percentile(reps.ravel(), [50, 95, 99])
        (lo95, lo99), (hi95, hi99) = boot(reps, block_len(reps))
        t_lo, t_hi = t_interval([np.percentile(r, 95) for r in reps])
        p95_lo, p95_hi = min(lo95, t_lo), max(hi95, t_hi)  # união do bootstrap com o IC-t (decisão 164)
        medians[model, name] = p50
        latency.append([model, name, R, n, round(p50, 3), round(p95, 3), round(p95_lo, 3), round(p95_hi, 3),
                        round(p99, 3), round(lo99, 3), round(hi99, 3), round(np.mean([lag1(r) for r in reps]), 3)])
        if name == "predict":
            verdict = "passa" if p95_hi <= SLA_MS else "falha" if p95_lo > SLA_MS else "inconclusivo"
            decomposition.append([model, verdict])
        per_rep = [round(float(np.percentile(r, 95)), 3) for r in reps]
        drift.append([model, name, *per_rep])

verdicts = dict(decomposition)
rows = []
for model in MODELOS:
    ping, pred, js = (medians[model, e] for e in ENDPOINTS)
    rows.append([model, round(ping, 3), round(pred, 3), round(pred - ping, 3), round(base[model], 3),
                 round((pred - ping) / base[model], 3), round(js - pred, 3), verdicts[model]])

# canários: p50 antes e depois, por execução
canary = []
for model in MODELOS:
    for kind in ("cpu", "mem"):
        folder = RAIZ / f"LowVariance__{model}"
        for fb, fa in zip(sorted(folder.glob(f"canary_{kind}_before_rep*.npy")),
                          sorted(folder.glob(f"canary_{kind}_after_rep*.npy"))):
            canary.append([model, kind, round(np.median(np.load(fb)) / 1e6, 3), round(np.median(np.load(fa)) / 1e6, 3)])

# ambiente por execução: hora, temperatura e `throttled` do log (o script lê antes de subir o servidor e depois de
# derrubá-lo, como na bateria de 12/11) e temperatura da janela de medição (o cliente lê logo antes e logo depois)
log_runs, atual = {}, None
for linha in (RAIZ.parent / "sla_http.log").read_text().splitlines():
    a = re.match(r"antes: (\S+) temp=([\d.]+)'C throttled=(\S+) (\S+) rep(\d+)", linha)
    if a:
        atual = [a[1], float(a[2]), a[3], a[4].split("__")[-1], int(a[5])]
        continue
    d = re.match(r"depois: (\S+) temp=([\d.]+)'C throttled=(\S+)", linha)
    if d and atual:
        log_runs[atual[3], atual[4]] = [atual[0], atual[1], d[1], float(d[2]), atual[2], d[3]]
        atual = None
env = []
for f in sorted(RAIZ.glob("*/rep*.json")):
    d = json.loads(f.read_text())
    modelo = d["model"].split("__")[-1]
    env.append([modelo, d["rep"], *log_runs[modelo, d["rep"]], int(d["environment_before"]["temp_mC"]) / 1000,
                int(d["environment_after"]["temp_mC"]) / 1000, d["environment_after"]["freq_kHz"],
                d["environment_after"]["governor"], d["threads"][0]])


def write(name, header, data):  ## Grava um CSV em `dados/`.
    with open(SAIDA / name, "w", newline="") as file:
        csv.writer(file).writerows([header, *data])


write("sla_latencias_agregado_ic.csv",
      ["modelo", "endpoint", "repeticoes", "n_por_repeticao", "p50_ms", "p95_ms", "p95_ic_inf_ms", "p95_ic_sup_ms",
       "p99_ms", "p99_ic_inf_ms", "p99_ic_sup_ms", "autocorrelacao_lag1_media"], latency)
write("sla_decomposicao.csv",
      ["modelo", "ping_p50_ms", "predict_p50_ms", "predict_menos_ping_ms", "em_processo_p50_ms",
       "razao_predict_menos_ping_sobre_em_processo", "json_menos_predict_ms", "veredito_sla"], rows)
write("sla_p95_por_repeticao.csv", ["modelo", "endpoint", "rep1", "rep2", "rep3", "rep4", "rep5"], drift)
write("sla_canarios.csv", ["modelo", "canario", "p50_antes_ms", "p50_depois_ms"], canary)
write("sla_execucoes.csv",
      ["modelo", "rep", "hora_inicio", "temp_inicio_C", "hora_fim", "temp_fim_C", "throttled_inicio", "throttled_fim",
       "temp_janela_antes_C", "temp_janela_depois_C", "freq_kHz", "governor", "threads"], env)
print("ok")
