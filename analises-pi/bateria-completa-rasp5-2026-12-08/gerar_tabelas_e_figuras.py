## Bateria completa de inferência no rasp 5 (08/12 a 09/12) e a comparação com as baterias de estresse do rasp 4
## (02/12 e 03/12) e com a varredura de lote do rasp 4 (24/11). Grava `dados/`, `tabelas.md` (pt) e `figuras/`
## (tabelas em PNG e figuras, en). Lê `outputs/paper_protocol/device/bateria_completa_rasp5/` (rode antes o `analyze`
## da matriz e o da validação) e os `dados/` versionados das análises do rasp 4.
## Uso: uv run python analises-pi/bateria-completa-rasp5-2026-12-08/gerar_tabelas_e_figuras.py

import importlib.util
import json
import shutil
import textwrap
from datetime import datetime
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

AQUI = Path(__file__).parent
RAIZ = AQUI.parents[1]
BATERIA = RAIZ / "outputs/paper_protocol/device/bateria_completa_rasp5"
NIVEIS4 = RAIZ / "analises-pi/estresse-nucleos-0-e-3-2026-12-02/dados"
PERFIS4 = RAIZ / "analises-pi/estresse-perfis-cota-de-cpu-e-teto-de-ram-2026-12-03/dados"
LOTES4 = RAIZ / "analises-pi/lotes-e-capacidade-sem-estresse-2026-11-24/dados"
DADOS, FIGURAS = AQUI / "dados", AQUI / "figuras"
_spec = importlib.util.spec_from_file_location(  ## formatação e tabelas em PNG da análise dos níveis do rasp 4
    "niveis", RAIZ / "analises-pi/estresse-nucleos-0-e-3-2026-12-02/gerar_tabelas_e_figuras.py"
)
niveis = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(niveis)
num, markdown, png, MODELOS, NOME = niveis.num, niveis.markdown, niveis.png, niveis.MODELOS, niveis.NOME
LOTES = (1, 32, 1024, 18925)
NIVEIS = {  ## nível na matriz → (rótulo pt, rótulo en)
    "sem-carga": ("sem carga", "no load"),
    "cpu-dois-nucleos-50pct": ("CPU 2 núcleos a 50%", "CPU 2 cores 50%"),
    "cpu-dois-nucleos-100pct": ("CPU 2 núcleos a 100%", "CPU 2 cores 100%"),
    "cpu-100pct-e-mqtt-130-msg-s": ("CPU 100% + MQTT 130 msg/s", "CPU 100% + MQTT 130 msg/s"),
    "cpu-100pct-e-mqtt-2000-msg-s": ("CPU 100% + MQTT 2.000 msg/s", "CPU 100% + MQTT 2,000 msg/s"),
    "cpu-100pct-e-1536-mib-ocupados": ("CPU 100% + 1.536 MiB ocupados", "CPU 100% + 1,536 MiB held"),
    "cpu-100pct-e-6144-mib-ocupados": ("CPU 100% + 6.144 MiB ocupados", "CPU 100% + 6,144 MiB held"),
    "cpu-ram-banda-de-memoria-e-cartao": (
        "CPU 100% + banda de memória e cartão SD", "CPU 100% + memory bandwidth and SD card"
    ),
}  # fmt: skip
PERFIS = {  ## perfil na matriz → (rótulo pt, rótulo en, cota de CPU em fração de um núcleo)
    "sem-limite": ("sem limite", "no limit", 1.0),
    "um-nucleo-1024-mib": ("1 núcleo e 1.024 MiB", "1 core, 1,024 MiB", 1.0),
    "meio-nucleo-512-mib": ("meio núcleo e 512 MiB", "half a core, 512 MiB", 0.5),
    "um-quinto-de-nucleo-256-mib": ("um quinto de núcleo e 256 MiB", "a fifth of a core, 256 MiB", 0.2),
}
COR4, COR5 = "#F28C38", "#3AA0FC"
CORES = dict(zip(MODELOS, plt.get_cmap("tab10").colors, strict=False))


def ler(caminho: Path) -> pd.DataFrame:  ## CSV do `analyze` com a coluna de modelo curta.
    df = pd.read_csv(caminho)
    df["modelo"] = df["configuracao"].str.split("-", n=1).str[1]
    return df


def rotulo(chave: str, lingua: str) -> str:  ## Nome do nível ou do perfil na língua da tabela.
    par = NIVEIS.get(chave) or PERFIS[chave]
    return par[0] if lingua == "pt" else par[1]


def faixa(s: pd.Series, casas: int, lingua: str, sufixo: str = "") -> str:  ## "mín – máx" ou um valor só.
    lo, hi = num(s.min(), casas, lingua), num(s.max(), casas, lingua)
    return (lo if lo == hi else f"{lo} – {hi}") + sufixo


def celulas5() -> pd.DataFrame:  ## Uma linha por célula do rasp 5: parte, condição, início, espera e temperaturas.
    linhas = []
    for parte in ("niveis_de_carga", "perfis_de_dispositivo"):
        for f in sorted((BATERIA / parte).glob("*.cell.json")):
            c = json.loads(f.read_text())
            linhas.append(
                {
                    "rotulo": c["label"], "parte": parte, "nivel": c["nivel"], "perfil": c["perfil"],
                    "valida": c["valid"], "inicio": datetime.fromtimestamp(c["started"]),
                    "duracao_s": c["seconds"], "espera_resfriamento_s": c.get("espera_resfriamento_s") or 0.0,
                    "temperatura_antes_c": c["before"]["temp_c"], "temperatura_depois_c": c["after"]["temp_c"],
                    "throttled_depois": c["after"]["throttled"],
                }  # fmt: skip
            )
    return pd.DataFrame(linhas)


def tabela_modelos(p5: pd.DataFrame, p4: pd.DataFrame, lingua: str) -> pd.DataFrame:  ## Latência por chamada, 1 pacote, sem limite: rasp 4 × rasp 5.
    a = p4[(p4.perfil == "sem-limite") & (p4.lote == 1)].set_index("modelo")
    b = p5[(p5.perfil == "sem-limite") & (p5.lote == 1)].set_index("modelo")
    pt = lingua == "pt"
    linhas = []
    for m in MODELOS:
        linhas.append(
            {
                "Modelo" if pt else "Model": NOME[m],
                ("média rasp 4 (µs)" if pt else "mean Pi 4 (µs)"): num(a.media_us[m], 0, lingua),
                ("média rasp 5 (µs)" if pt else "mean Pi 5 (µs)"): num(b.media_us[m], 0, lingua),
                ("p95 rasp 4 (µs)" if pt else "p95 Pi 4 (µs)"): num(a.p95_us[m], 0, lingua),
                ("p95 rasp 5 (µs)" if pt else "p95 Pi 5 (µs)"): num(b.p95_us[m], 0, lingua),
                ("meia-largura do IC do p95 rasp 5" if pt else "p95 CI half-width Pi 5"): num(
                    b.p95_meia_largura_pct[m], 1, lingua
                ) + "%",
                ("rasp 5 mais rápido (média)" if pt else "Pi 5 speed-up (mean)"): num(
                    a.media_us[m] / b.media_us[m], 1, lingua
                ) + "×",
                ("rasp 5 mais rápido (p95)" if pt else "Pi 5 speed-up (p95)"): num(
                    a.p95_us[m] / b.p95_us[m], 1, lingua
                ) + "×",
            }  # fmt: skip
        )
    return pd.DataFrame(linhas)


def tabela_niveis(n5: pd.DataFrame, n4: pd.DataFrame, pp5: pd.DataFrame, pp4: pd.DataFrame, lingua: str) -> pd.DataFrame:  ## Níveis de carga com 1 pacote: degradação, canário e calor, rasp 4 × rasp 5.
    pt = lingua == "pt"
    linhas = []
    for nivel in NIVEIS:
        a, b = n4[(n4.nivel == nivel) & (n4.lote == 1)], n5[(n5.nivel == nivel) & (n5.lote == 1)]
        qa, qb = pp4[pp4.nivel == nivel], pp5[(pp5.nivel == nivel) & (pp5.lote == 1)]
        sem = "—"
        linhas.append(
            {
                "Nível" if pt else "Level": rotulo(nivel, lingua),
                ("degradação do p95, rasp 4" if pt else "p95 degradation, Pi 4"): (
                    faixa(a.degradacao_p95, 2, lingua, "×") if len(a) else sem
                ),
                ("degradação do p95, rasp 5" if pt else "p95 degradation, Pi 5"): faixa(b.degradacao_p95, 2, lingua, "×"),
                ("canário de memória, rasp 4" if pt else "memory canary, Pi 4"): (
                    num(a.canario_mem_razao.median(), 2, lingua) if len(a) else sem
                ),
                ("canário de memória, rasp 5" if pt else "memory canary, Pi 5"): num(b.canario_mem_razao.median(), 2, lingua),
                ("temperatura no fim, rasp 4 (°C)" if pt else "end temperature, Pi 4 (°C)"): (
                    faixa(qa.temperatura_depois_c, 1, lingua) if len(qa) else sem
                ),
                ("temperatura no fim, rasp 5 (°C)" if pt else "end temperature, Pi 5 (°C)"): faixa(qb.temperatura_depois_c, 1, lingua),
                ("células > 80 °C, rasp 4" if pt else "cells > 80 °C, Pi 4"): (
                    f"{(qa.temperatura_depois_c > 80).sum()}/{len(qa)}" if len(qa) else sem
                ),
                ("células > 80 °C, rasp 5" if pt else "cells > 80 °C, Pi 5"): f"{(qb.temperatura_depois_c > 80).sum()}/{len(qb)}",
            }  # fmt: skip
        )
    return pd.DataFrame(linhas)


def tabela_perfis(p5: pd.DataFrame, p4: pd.DataFrame, lingua: str) -> pd.DataFrame:  ## Perfis com 1 pacote: média, p95 e memória, rasp 4 × rasp 5.
    pt = lingua == "pt"
    linhas = []
    for perfil in PERFIS:
        a, b = p4[(p4.perfil == perfil) & (p4.lote == 1)], p5[(p5.perfil == perfil) & (p5.lote == 1)]
        ra = a.set_index("modelo").media_us / p4[(p4.perfil == "sem-limite") & (p4.lote == 1)].set_index("modelo").media_us
        rb = b.set_index("modelo").media_us / p5[(p5.perfil == "sem-limite") & (p5.lote == 1)].set_index("modelo").media_us
        arv4, arv5 = a.set_index("modelo").p95_us["DecisionTree"], b.set_index("modelo").p95_us["DecisionTree"]
        linhas.append(
            {
                "Perfil" if pt else "Profile": rotulo(perfil, lingua),
                ("média ÷ sem limite, rasp 4" if pt else "mean ÷ no limit, Pi 4"): faixa(ra, 2, lingua, "×"),
                ("média ÷ sem limite, rasp 5" if pt else "mean ÷ no limit, Pi 5"): faixa(rb, 2, lingua, "×"),
                ("degradação do p95, rasp 4" if pt else "p95 degradation, Pi 4"): faixa(a.degradacao_p95, 1, lingua, "×"),
                ("degradação do p95, rasp 5" if pt else "p95 degradation, Pi 5"): faixa(b.degradacao_p95, 1, lingua, "×"),
                ("p95 da árvore, rasp 4 (ms)" if pt else "tree p95, Pi 4 (ms)"): num(arv4 / 1000, 2, lingua),
                ("p95 da árvore, rasp 5 (ms)" if pt else "tree p95, Pi 5 (ms)"): num(arv5 / 1000, 2, lingua),
                ("p99 da árvore, rasp 4 (ms)" if pt else "tree p99, Pi 4 (ms)"): num(
                    a.set_index("modelo").p99_us["DecisionTree"] / 1000, 2, lingua
                ),
                ("p99 da árvore, rasp 5 (ms)" if pt else "tree p99, Pi 5 (ms)"): num(
                    b.set_index("modelo").p99_us["DecisionTree"] / 1000, 2, lingua
                ),
                ("pico de memória do cgroup, rasp 4 (MiB)" if pt else "cgroup memory peak, Pi 4 (MiB)"): faixa(
                    a.pico_memoria_cgroup_mib_mediana, 0, lingua
                ),
                ("pico de memória do cgroup, rasp 5 (MiB)" if pt else "cgroup memory peak, Pi 5 (MiB)"): faixa(
                    b.pico_memoria_cgroup_mib_mediana, 0, lingua
                ),
            }  # fmt: skip
        )
    return pd.DataFrame(linhas)


def tabela_lotes(p5: pd.DataFrame, l4: pd.DataFrame, p4: pd.DataFrame, lingua: str) -> pd.DataFrame:  ## Tempo por chamada e por pacote em cada lote, sem limite: rasp 4 × rasp 5.
    pt = lingua == "pt"
    a = pd.concat([l4, p4[(p4.perfil == "sem-limite") & (p4.lote == 1)]]).set_index(["modelo", "lote"]).media_us
    b = p5[p5.perfil == "sem-limite"].set_index(["modelo", "lote"]).media_us
    linhas = []
    for m in MODELOS:
        for lote in LOTES:
            linhas.append(
                {
                    "Modelo" if pt else "Model": NOME[m],
                    ("pacotes por chamada" if pt else "packets per call"): num(lote, 0, lingua),
                    ("média por chamada, rasp 4 (ms)" if pt else "mean per call, Pi 4 (ms)"): num(a[m, lote] / 1000, 2, lingua),
                    ("média por chamada, rasp 5 (ms)" if pt else "mean per call, Pi 5 (ms)"): num(b[m, lote] / 1000, 2, lingua),
                    ("por pacote, rasp 5 (µs)" if pt else "per packet, Pi 5 (µs)"): num(b[m, lote] / lote, 2, lingua),
                    ("rasp 5 mais rápido" if pt else "Pi 5 speed-up"): num(a[m, lote] / b[m, lote], 1, lingua) + "×",
                }  # fmt: skip
            )
    return pd.DataFrame(linhas)


def tabela_lotes_sob_estresse(n5: pd.DataFrame, p5: pd.DataFrame, lingua: str) -> pd.DataFrame:  ## Rasp 5: degradação do p95 por lote em cada nível e perfil (faixa entre os 7 modelos).
    pt = lingua == "pt"
    linhas = []
    for parte, df, chave in (("nivel", n5, "nivel"), ("perfil", p5, "perfil")):
        for c in (NIVEIS if parte == "nivel" else PERFIS):
            if c in ("sem-carga", "sem-limite"):
                continue
            linha = {"Condição" if pt else "Condition": rotulo(c, lingua)}
            for lote in LOTES:
                linha[(f"lote {num(lote, 0, lingua)}" if pt else f"batch {num(lote, 0, lingua)}")] = faixa(
                    df[(df[chave] == c) & (df.lote == lote)].degradacao_p95, 2, lingua, "×"
                )
            linhas.append(linha)
    return pd.DataFrame(linhas)


def tabela_recursos(pp5: pd.DataFrame, rp5: pd.DataFrame, lingua: str) -> pd.DataFrame:  ## Rasp 5, 1 pacote: calor, ventoinha, energia, CPU por núcleo, pressão, rede e memória (medianas entre células).
    pt = lingua == "pt"
    linhas = []
    for chave, df in [(n, pp5[pp5.nivel == n]) for n in NIVEIS] + [
        (p, rp5[rp5.perfil == p]) for p in PERFIS if p != "sem-limite"
    ]:
        d = df[df.lote == 1]
        linhas.append(
            {
                "Condição" if pt else "Condition": rotulo(chave, lingua),
                ("temperatura máx. (°C)" if pt else "max temperature (°C)"): num(d.temperatura_max_durante_c.max(), 1, lingua),
                ("ventoinha máx. (rpm)" if pt else "max fan (rpm)"): num(d.ventoinha_max_durante_rpm.max(), 0, lingua),
                ("potência média (W)" if pt else "mean power (W)"): num(d.potencia_media_durante_w.median(), 2, lingua),
                ("relógio mín. (MHz)" if pt else "min clock (MHz)"): num(d.relogio_arm_min_durante_mhz.min(), 0, lingua),
                ("ocupação núcleos 0/2/3 (%)" if pt else "core 0/2/3 busy (%)"): "/".join(
                    num(d[f"ocupacao_media_cpu{i}_pct"].median(), 0, lingua) for i in (0, 2, 3)
                ),
                ("pressão de CPU (%)" if pt else "CPU pressure (%)"): num(d.pressao_cpu_sistema_pct.median(), 1, lingua),
                ("pressão de E/S (%)" if pt else "I/O pressure (%)"): num(d.pressao_io_sistema_pct.median(), 1, lingua),
                ("rede local lo (kB/s)" if pt else "loopback lo (kB/s)"): num(d.rede_lo_rx_bytes_s.median() / 1000, 1, lingua),
                ("RAM livre mín. (MiB)" if pt else "min free RAM (MiB)"): num(d.memoria_disponivel_min_sistema_mib.min(), 0, lingua),
                ("pico residente do worker (MiB)" if pt else "worker resident peak (MiB)"): num(
                    d.pico_memoria_residente_mib.max(), 0, lingua
                ),
            }  # fmt: skip
        )
    return pd.DataFrame(linhas)


def tabela_validade(n5, p5, cel, resumo_medidor, manip, deriva, lingua) -> pd.DataFrame:  ## Conferências de que a bateria mediu o que devia.
    pt = lingua == "pt"
    todas = pd.concat([n5, p5])
    lote1 = todas[todas.lote == 1]
    m = resumo_medidor["custo_do_medidor"]
    temp = deriva[(deriva.termo == "temperatura_inicial_por_grau_c")].set_index("canario").efeito_pct
    linhas = [
        (("células medidas e válidas" if pt else "cells measured and valid"),
         f"{cel.valida.sum()}/{len(cel)}"),
        (("células com throttling durante a medição" if pt else "cells with throttling while measuring"),
         f"{(cel.throttled_depois != '0x0').sum()}"),
        (("custo do medidor no p95 da árvore" if pt else "observer cost on the tree p95"),
         f"{num(m['delta_us'], 2, lingua)} µs [{num(m['ic_inf_us'], 2, lingua)}; {num(m['ic_sup_us'], 2, lingua)}]"),
        (("verificação de manipulação" if pt else "manipulation check"),
         ("passou" if pt else "passed") if manip["passou"] else ("falhou" if pt else "failed")),
        (("canário de memória no pior nível" if pt else "memory canary at the worst level"),
         num(manip["verificacoes"]["mem_us"]["razoes"][-1], 2, lingua) + "×"),
        (("deriva por grau de temperatura inicial (canário de CPU)" if pt else "drift per °C of start temperature (CPU canary)"),
         num(temp["cpu"], 3, lingua) + "%"),
        (("condições com meia-largura do p95 ≤ 2%, lote 1" if pt else "conditions with p95 half-width ≤ 2%, batch 1"),
         f"{(lote1.p95_meia_largura_pct <= 2).sum()}/{len(lote1)}"),
        (("condições com meia-largura do p95 ≤ 5%, todos os lotes" if pt else "conditions with p95 half-width ≤ 5%, all batches"),
         f"{(todas.p95_meia_largura_pct <= 5).sum()}/{len(todas)}"),
        (("espera de resfriamento total" if pt else "total cooling wait"),
         f"{num(cel.espera_resfriamento_s.sum() / 60, 0, lingua)} min"),
    ]  # fmt: skip
    return pd.DataFrame(linhas, columns=["Conferência" if pt else "Check", "Resultado" if pt else "Result"])


def tabela_sessoes(cel5, pp4, rp4, lingua) -> pd.DataFrame:  ## As duas sessões lado a lado: tamanho, duração, espera de resfriamento e calor.
    pt = lingua == "pt"
    c4 = pd.read_csv(NIVEIS4 / "condicoes_por_celula.csv", parse_dates=["inicio"])
    m4 = pd.read_csv(PERFIS4 / "medidor_por_celula.csv", parse_dates=["inicio"])
    t4 = pd.concat([pp4.temperatura_depois_c, rp4.temperatura_depois_c])
    lim4 = c4.throttled_depois.map(niveis.limite_termico_ativo).sum()
    h = lambda df: (df.inicio.max() - df.inicio.min()).total_seconds() / 3600 + df.duracao_s.iloc[-1] / 3600
    linhas = [
        (("células (níveis + perfis)" if pt else "cells (levels + profiles)"), f"{len(c4)} + {len(m4)}",
         f"{(cel5.parte == 'niveis_de_carga').sum()} + {(cel5.parte == 'perfis_de_dispositivo').sum()}"),
        (("pacotes por chamada" if pt else "packets per call"), "1", "1, 32, 1.024, 18.925" if pt else "1, 32, 1,024, 18,925"),
        (("medidor por segundo" if pt else "per-second sampler"), ("só nos perfis" if pt else "profiles only"), ("em todas as células" if pt else "every cell")),
        (("duração (h)" if pt else "duration (h)"),
         f"{num(h(c4), 1, lingua)} + {num(h(m4), 1, lingua)}",
         num(h(cel5.sort_values("inicio")), 1, lingua) + (" (etapas alternadas)" if pt else " (interleaved stages)")),
        (("espera de resfriamento nos níveis (min)" if pt else "cooling wait in the load levels (min)"),
         num(c4.espera_resfriamento_s.sum() / 60, 0, lingua),
         num(cel5[cel5.parte == "niveis_de_carga"].espera_resfriamento_s.sum() / 60, 0, lingua)),
        (("temperatura no fim das células (°C)" if pt else "end-of-cell temperature (°C)"), faixa(t4, 1, lingua), faixa(cel5.temperatura_depois_c, 1, lingua)),
        (("células acima de 80 °C no fim" if pt else "cells above 80 °C at the end"), f"{(t4 > 80).sum()}", f"{(cel5.temperatura_depois_c > 80).sum()}"),
        (("células com limite térmico ativo no fim" if pt else "cells with active thermal cap at the end"), f"{lim4}", f"{(cel5.throttled_depois != '0x0').sum()}"),
    ]  # fmt: skip
    return pd.DataFrame(linhas, columns=["Item", "rasp 4" if pt else "Pi 4", "rasp 5" if pt else "Pi 5"])


ESCURO4, ESCURO5 = "#B4560F", "#1665B0"
NOME_CURTO = {m: NOME[m].replace(" ", "\n", 1) if len(NOME[m]) > 8 else NOME[m] for m in MODELOS}
LARGURA = 8.0  ## polegadas: a figura entra no relatório com ~6,25 pol., então as fontes encolhem só ~20%


def valor(v: float) -> str:  ## Número com 3 algarismos significativos e separador de milhar (en).
    if v >= 1000:
        return f"{v:,.0f}"
    return f"{v:#.3g}" if v < 100 else f"{v:.0f}"


def quadro(ax, texto: str, onde: str = "upper left") -> None:  ## Caixa branca com os valores exatos dentro do gráfico.
    x, ha = (0.01, "left") if "left" in onde else (0.99, "right")
    y, va = (0.97, "top") if "upper" in onde else (0.03, "bottom")
    ax.text(x, y, texto, transform=ax.transAxes, ha=ha, va=va, fontsize=8.5,
            bbox={"boxstyle": "round,pad=0.3", "facecolor": "white", "alpha": 0.9, "edgecolor": "#BBBBBB"})  # fmt: skip


def figura_modelos(p5, p4) -> None:  ## Média e p95 por modelo, 1 pacote, sem limite: rasp 4 × rasp 5, com o valor sobre cada barra.
    a = p4[(p4.perfil == "sem-limite") & (p4.lote == 1)].set_index("modelo").loc[list(MODELOS)]
    b = p5[(p5.perfil == "sem-limite") & (p5.lote == 1)].set_index("modelo").loc[list(MODELOS)]
    x = np.arange(len(MODELOS))
    fig, eixos = plt.subplots(2, 1, figsize=(LARGURA, 8.6))
    for ax, col, titulo in ((eixos[0], "media_us", "Mean per call"), (eixos[1], "p95_us", "p95 per call")):
        va, vb = a[col] / 1000, b[col] / 1000
        ax.bar(x - 0.2, va, 0.4, color=COR4, label="Raspberry Pi 4 (Cortex-A72, 1.8 GHz)")
        ax.bar(x + 0.2, vb, 0.4, color=COR5, label="Raspberry Pi 5 (Cortex-A76, 2.4 GHz, fan)")
        for i in range(len(MODELOS)):
            ax.text(i - 0.2, va.iloc[i] * 1.07, valor(va.iloc[i]), ha="center", va="bottom", fontsize=9, color=ESCURO4)
            ax.text(i + 0.2, vb.iloc[i] * 1.07, valor(vb.iloc[i]), ha="center", va="bottom", fontsize=9, color=ESCURO5)
        ax.set_yscale("log")
        ax.set_ylim(0.25, 60)
        ax.set_xticks(x, [f"{NOME_CURTO[m]}\n{va.iloc[i] / vb.iloc[i]:.1f}× faster" for i, m in enumerate(MODELOS)],
                      fontsize=8.5)  # fmt: skip
        ax.set_ylabel("ms (log scale)", fontsize=9)
        ax.set_title(titulo + " (1 packet, no load, no limit)", fontsize=11)
        ax.grid(axis="y", alpha=0.3)
    eixos[0].legend(fontsize=9, loc="upper left")
    fig.text(0.5, -0.01, "Number above each bar: measured value in ms. Below each model: how many times the Pi 5 is faster.",
             ha="center", fontsize=9)  # fmt: skip
    fig.tight_layout()
    fig.savefig(FIGURAS / "latencia-por-modelo-rasp4-e-rasp5.png", dpi=200, bbox_inches="tight")
    plt.close(fig)


def figura_degradacao(df5, df4, chave, ordem, nome, titulo) -> None:  ## Degradação do p95 e IC95% de cada modelo em cada condição, mapa com os valores: rasp 4 em cima, rasp 5 embaixo.
    def tabela(df, coluna):  ## condição × modelo, 1 pacote
        d = df[df.lote == 1]
        return d.pivot(index=chave, columns="modelo", values=coluna).reindex(index=ordem, columns=list(MODELOS))

    def x(v):  ## 2 casas abaixo de 10, 1 acima
        return f"{v:.2f}" if v < 10 else f"{v:.1f}"

    alto = max(np.nanmax(tabela(df, "degradacao_p95").values) for df in (df4, df5))
    norma = matplotlib.colors.LogNorm(vmin=1, vmax=max(alto, 2))
    cmap = plt.get_cmap("YlOrRd").copy()
    cmap.set_bad("#EEEEEE")
    fig, eixos = plt.subplots(2, 1, figsize=(LARGURA, 0.62 * 2 * len(ordem) + 2.4), sharex=True, constrained_layout=True)
    for ax, df, rot in ((eixos[0], df4, "Raspberry Pi 4"), (eixos[1], df5, "Raspberry Pi 5")):
        v, lo, hi = tabela(df, "degradacao_p95"), tabela(df, "degradacao_p95_ic95_inferior"), tabela(df, "degradacao_p95_ic95_superior")
        im = ax.imshow(v.clip(lower=1).values.astype(float), cmap=cmap, norm=norma, aspect="auto")
        for i in range(len(ordem)):
            for j in range(len(MODELOS)):
                if np.isnan(v.iat[i, j]):
                    ax.text(j, i, "not\nmeasured", ha="center", va="center", fontsize=7.5, color="#777777")
                    continue
                cor = "white" if norma(max(v.iat[i, j], 1)) > 0.6 else "black"
                ax.text(j, i - 0.16, x(v.iat[i, j]) + "×", ha="center", va="center", fontsize=9.5, fontweight="bold", color=cor)
                ax.text(j, i + 0.24, f"{x(lo.iat[i, j])}–{x(hi.iat[i, j])}", ha="center", va="center", fontsize=7.5, color=cor)
        ax.set_yticks(range(len(ordem)), ["\n".join(textwrap.wrap(rotulo(c, "en"), 18)) for c in ordem], fontsize=8.5)
        ax.set_title(rot, fontsize=10.5, fontweight="bold")
        ax.tick_params(length=0)
    eixos[1].set_xticks(range(len(MODELOS)), [NOME_CURTO[m] for m in MODELOS], fontsize=8.5)
    barra = fig.colorbar(im, ax=list(eixos), shrink=0.6, pad=0.01)
    marcas = [m for m in ((1, 2, 5, 10, 20, 50, 100) if norma.vmax > 20 else (1, 1.5, 2, 3, 5)) if m <= norma.vmax]
    barra.set_ticks(marcas, labels=[f"{m:g}×" for m in marcas])
    barra.minorticks_off()
    barra.set_label("p95 degradation (log scale)", fontsize=9)
    fig.suptitle(titulo + "\nbold: p95 ÷ p95 of the reference of the same batch; below it: 95% CI", fontsize=10)
    fig.savefig(FIGURAS / nome, dpi=200, bbox_inches="tight")
    plt.close(fig)


def figura_lotes(p5, l4, p4) -> None:  ## Tempo por pacote em função do lote, um painel por modelo, com o valor de cada ponto: rasp 4 × rasp 5.
    a = pd.concat([l4, p4[(p4.perfil == "sem-limite") & (p4.lote == 1)]])
    b = p5[p5.perfil == "sem-limite"]
    fig, eixos = plt.subplots(4, 2, figsize=(LARGURA, 11))
    for ax, m in zip(eixos.flat, MODELOS, strict=False):
        ys = []
        for df, cor, escuro, rot, va, fator in ((a, COR4, ESCURO4, "Raspberry Pi 4", "bottom", 1.3),
                                                 (b, COR5, ESCURO5, "Raspberry Pi 5", "top", 0.77)):  # fmt: skip
            s = df[df.modelo == m].sort_values("lote")
            y = (s.media_us / s.lote).to_numpy()
            ys += list(y)
            ax.plot(s.lote, y, "-o", ms=3.5, color=cor, label=rot)
            for xx, yy in zip(s.lote, y, strict=True):
                if xx == 1:  ## primeiro ponto: rótulo à esquerda, longe da linha que desce
                    ax.text(0.7, yy, valor(yy), ha="right", va="center", fontsize=8.5, color=escuro)
                else:
                    ax.text(xx, yy * fator, valor(yy), ha="center", va=va, fontsize=8.5, color=escuro)
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlim(0.03, 80000)
        ax.set_ylim(min(ys) / 5, max(ys) * 5)
        ax.set_xticks(LOTES, ["1", "32", "1,024", "18,925"], fontsize=8.5)
        ax.minorticks_off()
        ax.tick_params(axis="y", labelsize=8)
        ax.set_title(NOME[m], fontsize=10)
        ax.grid(alpha=0.3)
    for ax in eixos[:, 0]:
        ax.set_ylabel("µs per packet (log)", fontsize=8.5)
    for ax in eixos[-1]:
        ax.set_xlabel("packets per call (log scale)", fontsize=8.5)
    eixos[2, 1].set_xlabel("packets per call (log scale)", fontsize=8.5)
    ultimo = eixos.flat[-1]
    ultimo.axis("off")
    ultimo.legend(*eixos.flat[0].get_legend_handles_labels(), loc="upper center", fontsize=10, frameon=False)
    ultimo.text(0.5, 0.35, "Numbers: mean µs per packet\n(mean per call ÷ packets per call),\nno load, no limit",
                ha="center", va="center", fontsize=9.5, transform=ultimo.transAxes)  # fmt: skip
    fig.suptitle("Cost per packet by batch size", fontsize=11)
    fig.tight_layout()
    fig.savefig(FIGURAS / "custo-por-pacote-por-lote-rasp4-e-rasp5.png", dpi=200, bbox_inches="tight")
    plt.close(fig)


def figura_temperaturas(pp5, pp4, rp5, rp4) -> None:  ## Temperatura no fim de cada célula, por condição: rasp 4 × rasp 5, com a mediana sobre cada caixa.
    ordem = list(NIVEIS) + [p for p in PERFIS if p != "sem-limite"]
    fig, ax = plt.subplots(figsize=(LARGURA, 5.4))
    for k, c in enumerate(ordem):
        q4 = pp4[pp4.nivel == c] if c in NIVEIS else rp4[rp4.perfil == c]
        q5 = pp5[pp5.nivel == c] if c in NIVEIS else rp5[rp5.perfil == c]
        for desloc, q, cor, escuro in ((-0.21, q4, COR4, ESCURO4), (0.21, q5, COR5, ESCURO5)):
            if len(q):
                t = q.temperatura_depois_c
                ax.boxplot(t, positions=[k + desloc], widths=0.36, patch_artist=True,
                           boxprops={"facecolor": cor, "alpha": 0.7}, medianprops={"color": "black"},
                           flierprops={"ms": 2})  # fmt: skip
                ax.text(k + desloc, t.max() + 0.6, f"{t.median():.1f}", ha="center", va="bottom", fontsize=8,
                        color=escuro, rotation=90)  # fmt: skip
    ax.axhline(80, color="#D62728", ls="--", lw=1)
    ax.text(len(ordem) - 0.5, 80.6, "80 °C: firmware starts capping the clock", color="#D62728", fontsize=8.5, ha="right")
    ax.set_ylim(None, 93)
    ax.set_xticks(range(len(ordem)), [rotulo(c, "en") for c in ordem], rotation=35, ha="right", fontsize=8.5)
    ax.set_ylabel("temperature at the end of the cell (°C)", fontsize=9)
    ax.set_title("End-of-cell temperature by condition\n(orange: Pi 4, 1 packet; blue: Pi 5, all batches; "
                 "number above each box: median in °C)", fontsize=10)  # fmt: skip
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(FIGURAS / "temperatura-no-fim-das-celulas-rasp4-e-rasp5.png", dpi=200, bbox_inches="tight")
    plt.close(fig)


def figura_sessao(cel5) -> None:  ## Temperatura no começo e no fim de cada célula ao longo das duas sessões, com mediana e máximo.
    c4 = pd.read_csv(NIVEIS4 / "condicoes_por_celula.csv", parse_dates=["inicio"])
    fig, eixos = plt.subplots(2, 1, figsize=(LARGURA, 6.6), sharey=True)
    for ax, df, cor, titulo, onde in (
        (eixos[0], c4, COR4, "Pi 4, load levels (02/12), 1 packet", "lower left"),
        (eixos[1], cel5, COR5, "Pi 5, complete battery (08–09/12), all batches", "upper left"),
    ):
        h = (df.inicio - df.inicio.min()).dt.total_seconds() / 3600
        ax.scatter(h, df.temperatura_antes_c, s=3, color="grey", label="start of cell (after the cooling wait)")
        ax.scatter(h, df.temperatura_depois_c, s=3, color=cor, label="end of cell")
        ax.axhline(80, color="#D62728", ls="--", lw=1)
        fim, ini = df.temperatura_depois_c, df.temperatura_antes_c
        quadro(ax, f"{len(df):,} cells\nend of cell: median {fim.median():.1f} °C, max {fim.max():.1f} °C\n"
                   f"start of cell: median {ini.median():.1f} °C\ncells ending above 80 °C: {(fim > 80).sum()}", onde)  # fmt: skip
        ax.set_title(titulo, fontsize=10)
        ax.set_ylabel("°C")
        ax.set_ylim(25, 92)
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8, loc="lower right", markerscale=3)
    eixos[1].set_xlabel("hours since the start of the session")
    fig.tight_layout()
    fig.savefig(FIGURAS / "temperatura-ao-longo-da-sessao-rasp4-e-rasp5.png", dpi=200, bbox_inches="tight")
    plt.close(fig)


def figura_sessao_por_segundo(tl, cel5, cond_arvore) -> None:  ## Rasp 5: temperatura, ventoinha e potência a cada segundo da sessão e o p95 da árvore em cada célula, com medianas.
    inicio = cel5.set_index("rotulo").inicio
    d = tl.assign(t=tl.rotulo.map(inicio) + pd.to_timedelta(tl.segundo, unit="s")).dropna(subset=["t"])
    t0 = cel5.inicio.min()
    h = (d.t - t0).dt.total_seconds() / 3600
    fig, eixos = plt.subplots(4, 1, figsize=(LARGURA, 10.5), sharex=True)
    for ax, col, rot, cor, unidade, casas in (
        (eixos[1], "temp_c", "temperature (°C)", "#D62728", "°C", 1),
        (eixos[2], "fan_rpm", "fan (rpm)", "grey", "rpm", 0),
        (eixos[3], "pmic_power_w", "board power (W)", COR5, "W", 2),
    ):
        s = d[col].dropna()
        ax.scatter(h, d[col], s=0.4, color=cor, alpha=0.5)
        ax.set_ylabel(rot, fontsize=9)
        ax.grid(alpha=0.3)
        quadro(ax, f"min {s.min():,.{casas}f} · median {s.median():,.{casas}f} · max {s.max():,.{casas}f} {unidade}",
               "upper right")  # fmt: skip
    a = cond_arvore.assign(h=(cond_arvore.rotulo.map(inicio) - t0).dt.total_seconds() / 3600)
    cores = plt.get_cmap("tab20").colors
    ordem = list(NIVEIS) + list(PERFIS)
    for k, c in enumerate(ordem):
        g = a[a.condicao == c]
        if len(g):
            eixos[0].scatter(g.h, g.p95_us, s=8, color=cores[k % 20], label=f"{rotulo(c, 'en')}: {g.p95_us.median():,.0f} µs")
    eixos[0].set_yscale("log")
    eixos[0].set_ylabel("tree p95 per cell (µs)\n1 packet per call", fontsize=9)
    eixos[0].grid(alpha=0.3)
    for parte, g in cel5.groupby("parte"):
        for _, r in g.groupby((g.sort_values("inicio").inicio.diff() > pd.Timedelta(minutes=10)).cumsum()):
            for ax in eixos:
                ax.axvspan((r.inicio.min() - t0).total_seconds() / 3600, (r.inicio.max() - t0).total_seconds() / 3600,
                           color="#FFF2CC" if parte == "niveis_de_carga" else "#E8F1FB", zorder=0)  # fmt: skip
    eixos[0].set_title("Pi 5 complete battery over time (yellow: load levels; blue: device profiles)", fontsize=10)
    eixos[-1].set_xlabel("hours since the start of the session")
    fig.legend(*eixos[0].get_legend_handles_labels(), loc="upper center", bbox_to_anchor=(0.5, 0.0), ncol=2, fontsize=8,
               title="tree p95 per cell, median by condition", title_fontsize=8.5, markerscale=1.5)  # fmt: skip
    fig.tight_layout()
    fig.savefig(FIGURAS / "linha-do-tempo-da-sessao-rasp5.png", dpi=200, bbox_inches="tight")
    plt.close(fig)


def figura_linha_do_tempo(tl, chave, condicoes, lote, nome, titulo, modelo="DecisionTree") -> None:  ## Rasp 5: p95, temperatura, ventoinha e potência a cada segundo de uma célula por condição, com as medianas na legenda.
    d = tl[(tl.modelo == modelo) & (tl.lote == lote) & (tl.processo == "processo01")]
    fig, eixos = plt.subplots(4, 1, figsize=(LARGURA, 9), sharex=True)
    campos = (
        ("p95_us", "p95 of the calls\nfinished in the second (µs)"),
        ("temp_c", "temperature (°C)"),
        ("fan_rpm", "fan (rpm)"),
        ("pmic_power_w", "board power (W)"),
    )
    cores = plt.get_cmap("tab10").colors
    for k, c in enumerate(condicoes):
        s = d[d[chave] == c].sort_values("segundo")
        med = s[[col for col, _ in campos]].median()
        rot = (f"{rotulo(c, 'en')}: p95 {med.p95_us / 1000:,.0f} ms · {med.temp_c:.1f} °C · "
               f"{med.fan_rpm:,.0f} rpm · {med.pmic_power_w:.2f} W")  # fmt: skip
        for ax, (col, rot_eixo) in zip(eixos, campos, strict=True):
            ax.plot(s.segundo, s[col], color=cores[k], lw=1.1, label=rot)
            ax.set_ylabel(rot_eixo, fontsize=9)
            ax.grid(alpha=0.3)
    eixos[0].set_yscale("log")
    eixos[-1].set_xlabel("second inside the cell")
    eixos[0].set_title(titulo, fontsize=10)
    fig.legend(*eixos[0].get_legend_handles_labels(), loc="upper center", bbox_to_anchor=(0.5, 0.0), ncol=1, fontsize=8.5,
               title="medians over the cell", title_fontsize=9)  # fmt: skip
    fig.tight_layout()
    fig.savefig(FIGURAS / nome, dpi=200, bbox_inches="tight")
    plt.close(fig)


def figura_energia(pp5, rp5) -> None:  ## Rasp 5: potência média da placa por condição (1 pacote), com o valor sobre cada barra.
    ordem = list(NIVEIS) + [p for p in PERFIS if p != "sem-limite"]
    pot = [(pp5[(pp5.nivel == c) & (pp5.lote == 1)] if c in NIVEIS else rp5[(rp5.perfil == c) & (rp5.lote == 1)])
           .potencia_media_durante_w.median() for c in ordem]  # fmt: skip
    fig, ax = plt.subplots(figsize=(LARGURA, 4.4))
    ax.bar(range(len(ordem)), pot, color=COR5)
    for i, v in enumerate(pot):
        ax.text(i, v + 0.05, f"{v:.2f}", ha="center", fontsize=9)
    ax.set_ylim(0, max(pot) * 1.12)
    ax.set_xticks(range(len(ordem)), [rotulo(c, "en") for c in ordem], rotation=35, ha="right", fontsize=8.5)
    ax.set_ylabel("median board power (W)", fontsize=9)
    ax.set_title("Pi 5 board power while measuring\n(PMIC, 1 packet per call, median of cells)", fontsize=10)
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(FIGURAS / "potencia-da-placa-por-condicao-rasp5.png", dpi=200, bbox_inches="tight")
    plt.close(fig)


def figura_memoria(p5, p4, pp5) -> None:  ## Pico de memória por modelo: cgroup no rasp 4 e no rasp 5, residente no rasp 5, por lote, com o valor sobre cada barra.
    a = p4[(p4.perfil == "sem-limite") & (p4.lote == 1)].set_index("modelo").loc[list(MODELOS)]
    b = p5[(p5.perfil == "sem-limite") & (p5.lote == 1)].set_index("modelo").loc[list(MODELOS)]
    x = np.arange(len(MODELOS))
    fig, eixos = plt.subplots(2, 1, figsize=(LARGURA, 8.6))
    for desloc, s, cor, escuro, rot in ((-0.2, a, COR4, ESCURO4, "Pi 4 (4 GB, 4 KiB pages)"),
                                        (0.2, b, COR5, ESCURO5, "Pi 5 (8 GB, 16 KiB pages)")):  # fmt: skip
        v = s.pico_memoria_cgroup_mib_mediana
        eixos[0].bar(x + desloc, v, 0.4, color=cor, label=rot)
        for i, vv in enumerate(v):
            eixos[0].text(i + desloc, vv + 2, f"{vv:.1f}", ha="center", va="bottom", fontsize=8.5, color=escuro)
    eixos[0].set_ylim(0, 175)
    eixos[0].set_ylabel("cgroup memory peak (MiB)", fontsize=9)
    eixos[0].set_title("Memory peak, 1 packet, no limit (median of processes)", fontsize=10)
    eixos[0].legend(fontsize=8.5, loc="lower right")
    topo = 0
    for k, lote in enumerate(LOTES):
        s = pp5[(pp5.lote == lote) & (pp5.perfil == "sem-limite") & (pp5.nivel == "sem-carga")].groupby("modelo").pico_memoria_residente_mib.max().reindex(list(MODELOS))
        eixos[1].bar(x + (k - 1.5) * 0.2, s, 0.2, label=f"{lote:,} packet" + ("s" if lote > 1 else ""))
        for i, vv in enumerate(s):
            eixos[1].text(i + (k - 1.5) * 0.2, vv + 0.3, f"{vv:.1f}", ha="center", va="bottom", fontsize=7.5, rotation=90)
        topo = max(topo, s.max())
    eixos[1].set_ylim(180, topo + 10)
    eixos[1].set_ylabel("worker resident peak (MiB)", fontsize=9)
    eixos[1].set_title("Pi 5 resident peak by batch (no load, max of processes)", fontsize=10)
    eixos[1].legend(fontsize=8, ncol=4, loc="upper left")
    for ax in eixos:
        ax.set_xticks(x, [NOME_CURTO[m] for m in MODELOS], fontsize=8.5)
        ax.grid(axis="y", alpha=0.3)
    fig.text(0.5, -0.01, "Number above each bar: memory peak in MiB.", ha="center", fontsize=9)
    fig.tight_layout()
    fig.savefig(FIGURAS / "pico-de-memoria-por-modelo-rasp4-e-rasp5.png", dpi=200, bbox_inches="tight")
    plt.close(fig)


def main() -> None:  ## Gera dados, tabelas e figuras da bateria do rasp 5 e a comparação com o rasp 4.
    DADOS.mkdir(parents=True, exist_ok=True)
    FIGURAS.mkdir(parents=True, exist_ok=True)
    for f in ("niveis_de_carga_por_condicao.csv", "perfis_de_dispositivo_por_condicao.csv",
              "niveis_de_carga_por_processo.csv", "perfis_de_dispositivo_por_processo.csv",
              "niveis_de_carga_linha_do_tempo.csv", "perfis_de_dispositivo_linha_do_tempo.csv",
              "deriva_termica.csv", "verificacao_de_manipulacao.json"):  # fmt: skip
        shutil.copy(BATERIA / f, DADOS / f)
    shutil.copy(BATERIA / "custo_do_medidor/resumo.json", DADOS / "custo_do_medidor_resumo.json")
    n5, p5 = ler(BATERIA / "niveis_de_carga_por_condicao.csv"), ler(BATERIA / "perfis_de_dispositivo_por_condicao.csv")
    pp5, rp5 = ler(BATERIA / "niveis_de_carga_por_processo.csv"), ler(BATERIA / "perfis_de_dispositivo_por_processo.csv")
    n4, p4 = ler(NIVEIS4 / "niveis_de_carga_por_condicao.csv"), ler(PERFIS4 / "perfis_de_dispositivo_por_condicao.csv")
    pp4, rp4 = ler(NIVEIS4 / "niveis_de_carga_por_processo.csv"), ler(PERFIS4 / "perfis_de_dispositivo_por_processo.csv")
    l4 = ler(LOTES4 / "lotes_sem_carga_por_condicao.csv")
    tl5 = pd.concat([ler(BATERIA / "niveis_de_carga_linha_do_tempo.csv"), ler(BATERIA / "perfis_de_dispositivo_linha_do_tempo.csv")])
    cel5 = celulas5()
    cel5.to_csv(DADOS / "celulas.csv", index=False)
    resumo_medidor = json.loads((BATERIA / "custo_do_medidor/resumo.json").read_text())
    manip = json.loads((BATERIA / "verificacao_de_manipulacao.json").read_text())
    deriva = pd.read_csv(BATERIA / "deriva_termica.csv")

    tabelas = {
        "sessoes-rasp4-e-rasp5": ("As duas baterias lado a lado", lambda lg: tabela_sessoes(cel5, pp4, rp4, lg)),
        "latencia-por-modelo-rasp4-e-rasp5": ("Latência por chamada, 1 pacote, sem carga e sem limite", lambda lg: tabela_modelos(p5, p4, lg)),
        "niveis-de-carga-rasp4-e-rasp5": ("Níveis de carga nos núcleos 0 e 3, 1 pacote", lambda lg: tabela_niveis(n5, n4, pp5, pp4, lg)),
        "perfis-de-dispositivo-rasp4-e-rasp5": ("Perfis de dispositivo (cota de CPU e teto de RAM), 1 pacote", lambda lg: tabela_perfis(p5, p4, lg)),
        "custo-por-lote-rasp4-e-rasp5": ("Tempo por chamada e por pacote em cada lote, sem carga", lambda lg: tabela_lotes(p5, l4, p4, lg)),
        "degradacao-por-lote-sob-estresse-rasp5": ("Rasp 5: degradação do p95 por lote em cada condição (faixa entre os 7 modelos)", lambda lg: tabela_lotes_sob_estresse(n5, p5, lg)),
        "recursos-por-condicao-rasp5": ("Rasp 5: recursos medidos a cada segundo, 1 pacote", lambda lg: tabela_recursos(pp5, rp5, lg)),
        "validade-da-bateria-rasp5": ("Rasp 5: conferências da bateria", lambda lg: tabela_validade(n5, p5, cel5, resumo_medidor, manip, deriva, lg)),
    }  # fmt: skip
    texto = ["# Bateria completa de inferência no rasp 5 e comparação com o rasp 4\n",
             "Gerado por `gerar_tabelas_e_figuras.py`. Cada tabela também está em `figuras/tabela-<nome>.png` (en).\n"]  # fmt: skip
    for nome, (titulo, f) in tabelas.items():
        texto += [f"## {titulo}\n", markdown(f("pt")) + "\n"]
        png(f("en"), FIGURAS / f"tabela-{nome}.png")
    (AQUI / "tabelas.md").write_text("\n".join(texto))

    figura_modelos(p5, p4)
    figura_degradacao(n5, n4, "nivel", list(NIVEIS)[1:], "degradacao-do-p95-por-nivel-rasp4-e-rasp5.png",
                      "p95 degradation by load level on cores 0 and 3, 1 packet per call")  # fmt: skip
    figura_degradacao(p5, p4, "perfil", [p for p in PERFIS if p != "sem-limite"],
                      "degradacao-do-p95-por-perfil-rasp4-e-rasp5.png",
                      "p95 degradation by device profile (CPU quota and RAM cap), 1 packet per call")  # fmt: skip
    figura_lotes(p5, l4, p4)
    figura_temperaturas(pp5, pp4, rp5, rp4)
    figura_sessao(cel5)
    arvore = pd.concat([pp5.assign(condicao=pp5.nivel), rp5.assign(condicao=rp5.perfil)])
    arvore = arvore[(arvore.modelo == "DecisionTree") & (arvore.lote == 1)]
    figura_sessao_por_segundo(tl5, cel5, arvore)
    figura_linha_do_tempo(tl5[tl5.parte == "niveis_de_carga"], "nivel", list(NIVEIS), 18925,
                          "linha-do-tempo-svm-lote-18925-niveis-de-carga-rasp5.png",
                          "Pi 5, SVM, 18,925 packets per call (about 50 s per cell), first process of each load level",
                          modelo="SVM")  # fmt: skip
    figura_linha_do_tempo(tl5[tl5.parte == "perfis_de_dispositivo"], "perfil", list(PERFIS), 18925,
                          "linha-do-tempo-svm-lote-18925-perfis-rasp5.png",
                          "Pi 5, SVM, 18,925 packets per call, first process of each device profile", modelo="SVM")  # fmt: skip
    figura_energia(pp5, rp5)
    figura_memoria(p5, p4, pd.concat([pp5, rp5]))


if __name__ == "__main__":
    main()
