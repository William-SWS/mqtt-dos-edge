import csv
import json
import re
import shutil
import sys
from pathlib import Path

import numpy as np

AQUI = Path(__file__).parent
root = AQUI.parents[1] / "outputs" / "paper_protocol" / "device"  ## dados brutos (não versionados)
out = root / "csv"
MiB = 2 ** 20
NB = 2000

def acf_lags(x, maxlag):  ## Autocorrelação até `maxlag`, por FFT.
    x = x - x.mean(); n = len(x)
    f = np.fft.rfft(x, 2 * n); a = np.fft.irfft(f * np.conj(f))[: maxlag + 1]
    return a / a[0]

def block_len(reps):  ## Comprimento do bloco: primeiro lag em que a autocorrelação média cai abaixo de 2/√n (entre 10 e n/10).
    R, n = reps.shape
    cap = max(10, n // 10)
    a = np.mean([acf_lags(r, cap) for r in reps], axis=0)
    thr = 2 / np.sqrt(n)
    k = next((i for i in range(1, cap + 1) if a[i] < thr), cap)
    return int(min(max(k, 10), cap))

def boot(reps, l, seed=42):  ## Bootstrap de dois níveis (repetições; blocos circulares de chamadas): IC de 95% do p95 e do p99 agregados.
    rng = np.random.default_rng(seed)
    R, n = reps.shape; m = -(-n // l); ar = np.arange(l)
    res = np.empty((NB, 2))
    for i in range(NB):
        idx = rng.integers(0, R, R)
        pos = ((rng.integers(0, n, (R, m))[:, :, None] + ar) % n).reshape(R, m * l)[:, :n]
        res[i] = np.percentile(reps[idx[:, None], pos], [95, 99])
    return np.percentile(res, [2.5, 97.5], axis=0)  # [[lo95, lo99],[hi95, hi99]]

def lag1(x):  ## Autocorrelação de lag 1.
    x = x - x.mean(); return float((x[:-1] * x[1:]).sum() / (x * x).sum())

def temp_info(label):  ## Hora, temperatura e `throttled` antes e depois de uma execução.
    t = (root / f"temp_ref_{label}.txt").read_text()
    a = re.search(r"antes: (\S+) temp=([\d.]+)'C throttled=(\S+)", t)
    d = re.search(r"depois: (\S+) temp=([\d.]+)'C throttled=(\S+)", t)
    return a.groups(), d.groups()

def minutes(h0, h1):  ## Minutos entre duas horas HH:MM:SS.
    f = lambda s: sum(int(v) * w for v, w in zip(s.split(":"), (3600, 60, 1)))
    d = f(h1) - f(h0)
    return round((d + 86400 if d < 0 else d) / 60, 1)

runs, rep_rows, mem_rows, agg_rows = [], [], [], []
groups = {}  # (config, grupo, B) -> list of arrays por repetição
for jf in sorted(root.glob("profile_ref_*.jsonl")):
    label = jf.name[len("profile_ref_"):-len(".jsonl")]
    r = json.loads(jf.read_text().splitlines()[0])
    cfg = r["config"]; (ha, ta, tha), (hd, td, thd) = temp_info(label)
    env0, env1 = r["environment_before"], r["environment_after"]
    base = root / f"durations_ref_{label}" / cfg
    Bs = sorted({int(p.name.split("_B")[1].split("_")[0]) for p in base.glob("latency_B*_rep*.npy")})
    runs.append([label, cfg, r["selector"], r["model"], "/".join(map(str, Bs)), r["n_calls"], r["warmup"], r["repeats"], ha, ta, hd, td,
                 tha, thd, env0["governor"], env0["freq_khz"], env1["freq_khz"], minutes(ha, hd), round(r["model_size_disk_b"] / 1024, 1)])
    grupo = "SVM_B1024" if label.startswith("LowVariance__SVM_B1024") else label
    nm = r["null_measurement"]
    for k, m in enumerate(r["measurements"]):
        mem_rows.append([label, cfg, k, round(m["pss_b"] / MiB, 2), round(m["uss_b"] / MiB, 2), round(m["maxrss_b"] / MiB, 2),
                         round(m["delta_pss_b"] / MiB, 2), round(nm["pss_b"] / MiB, 2), round(nm["uss_b"] / MiB, 2),
                         round((m["uss_b"] - nm["uss_b"]) / MiB, 2)])
    for B in Bs:
        files = sorted(base.glob(f"latency_B{B}_rep*.npy"))
        arrs = [np.load(f).astype(float) / 1e3 for f in files]  # µs
        for k, x in enumerate(arrs):
            p50, p95, p99 = np.percentile(x, [50, 95, 99])
            rep_rows.append([label, cfg, B, k, len(x), round(x.mean(), 1), round(p50, 1), round(p95, 1), round(p99, 1),
                             round(x.max(), 1), round(x.std(), 1), round(lag1(x), 3)])
        groups.setdefault((cfg, grupo, B), []).extend(arrs)

# agregado e IC
tab = []
for (cfg, grupo, B), arrs in sorted(groups.items(), key=lambda kv: (kv[0][1], kv[0][2])):
    reps = np.array(arrs); R, n = reps.shape
    pooled = reps.ravel()
    p50, p95, p99 = np.percentile(pooled, [50, 95, 99])
    rho = float(np.mean([lag1(x) for x in reps])); neff = n * (1 - rho) / (1 + rho)
    l = block_len(reps)
    ics = {}
    for mult in (1, 2, 4):
        lo, hi = boot(reps, min(l * mult, n), seed=42); ics[mult] = (lo, hi)
    pp95 = [np.percentile(x, 95) for x in reps]; pp99 = [np.percentile(x, 99) for x in reps]
    tail = int((pooled > p99).sum())
    sens = max(abs(ics[m][0][i] - ics[1][0][i]) / (ics[1][1][i] - ics[1][0][i] + 1e-9) for m in (2, 4) for i in (0, 1))
    agg_rows.append([cfg, grupo, B, R, n, round(p50, 1), round(p95, 1), round(ics[1][0][0], 1), round(ics[1][1][0], 1),
                     round(p99, 1), round(ics[1][0][1], 1), round(ics[1][1][1], 1), l, round(rho, 3), round(neff),
                     tail, round(100 * np.std(pp95, ddof=1) / np.mean(pp95), 2), round(100 * np.std(pp99, ddof=1) / np.mean(pp99), 2),
                     "poucos_processos" if R < 8 else "",
                     round(ics[2][0][0], 1), round(ics[2][1][0], 1), round(ics[2][0][1], 1), round(ics[2][1][1], 1),
                     round(ics[4][0][0], 1), round(ics[4][1][0], 1), round(ics[4][0][1], 1), round(ics[4][1][1], 1)])
    print("ok", grupo, B, file=sys.stderr)

def write(name, header, rows):  ## Grava um CSV em `outputs/.../csv` e uma cópia em `dados/`.
    with open(out / name, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f); w.writerow(header); w.writerows(rows)
    (AQUI / "dados").mkdir(exist_ok=True)
    shutil.copy(out / name, AQUI / "dados" / name)

write("ref_execucoes.csv", ["rotulo", "configuracao", "seletor", "modelo", "lotes", "n_chamadas", "aquecimento", "repeticoes", "hora_antes",
                            "temp_antes_C", "hora_depois", "temp_depois_C", "throttled_antes", "throttled_depois", "governor",
                            "freq_antes_kHz", "freq_depois_kHz", "duracao_min", "disco_KiB"], runs)
write("ref_latencias_por_repeticao.csv", ["rotulo", "configuracao", "B", "repeticao", "n_chamadas", "media_us", "p50_us", "p95_us", "p99_us",
                                          "max_us", "desvio_padrao_us", "autocorrelacao_lag1"], rep_rows)
write("ref_memoria_por_repeticao.csv", ["rotulo", "configuracao", "repeticao", "pss_MiB", "uss_MiB", "maxrss_MiB", "delta_pss_MiB",
                                        "pss_modelo_nulo_MiB", "uss_modelo_nulo_MiB", "delta_uss_MiB"], mem_rows)
write("ref_latencias_agregado_ic.csv", ["configuracao", "grupo", "B", "repeticoes", "n_por_repeticao", "p50_us", "p95_us", "p95_ic_inf_us",
                                        "p95_ic_sup_us", "p99_us", "p99_ic_inf_us", "p99_ic_sup_us", "bloco_l", "autocorrelacao_lag1_media",
                                        "n_efetivo_por_repeticao", "pontos_acima_p99", "cv_p95_entre_repeticoes_pct",
                                        "cv_p99_entre_repeticoes_pct", "aviso", "p95_ic_inf_2l", "p95_ic_sup_2l", "p99_ic_inf_2l",
                                        "p99_ic_sup_2l", "p95_ic_inf_4l", "p95_ic_sup_4l", "p99_ic_inf_4l", "p99_ic_sup_4l"], agg_rows)
print("escrito")
