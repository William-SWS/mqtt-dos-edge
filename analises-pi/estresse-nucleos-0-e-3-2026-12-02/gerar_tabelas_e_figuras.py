## Estresse no rasp com carga nos núcleos 0 e 3 (o modelo mede no núcleo 2): cada nível de carga contra o sem carga
## da mesma sessão. Uma subpasta por nível, com `tabelas.md` (pt) e `figuras/` (tabelas em PNG e figuras, en).
## Lê `outputs/paper_protocol/device/matriz_de_estresse_com_resfriamento/` (rode antes o `analyze` da matriz).
## Uso: uv run python analises-pi/estresse-nucleos-0-e-3-2026-12-02/gerar_tabelas_e_figuras.py [nível ...]

import json
import shutil
import sys
from datetime import datetime
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

AQUI = Path(__file__).parent
RAIZ = AQUI.parents[1]
MATRIZ = RAIZ / "outputs/paper_protocol/device/matriz_de_estresse_com_resfriamento"
DADOS = AQUI / "dados"
REFERENCIA = "sem-carga"
NIVEIS = (
    "cpu-dois-nucleos-50pct",
    "cpu-dois-nucleos-100pct",
    "cpu-100pct-e-mqtt-130-msg-s",
    "cpu-100pct-e-mqtt-2000-msg-s",
    "cpu-100pct-e-1536-mib-ocupados",
    "cpu-ram-banda-de-memoria-e-cartao",
)
MODELOS = ("DecisionTree", "LDA", "GradientBoosting", "GaussianNB", "QDA", "SVM", "RandomForest")
NOME = {
    "DecisionTree": "Decision tree",
    "LDA": "LDA",
    "GradientBoosting": "Gradient boosting",
    "GaussianNB": "Gaussian naive Bayes",
    "QDA": "QDA",
    "SVM": "SVM",
    "RandomForest": "Random forest",
}
PASTA = {  ## nível na matriz → subpasta, dizendo o que foi estressado
    "cpu-dois-nucleos-50pct": "cpu-2-nucleos-50pct",
    "cpu-dois-nucleos-100pct": "cpu-2-nucleos-100pct",
    "cpu-100pct-e-mqtt-130-msg-s": "cpu-2-nucleos-100pct-e-mqtt-130-msg-por-s",
    "cpu-100pct-e-mqtt-2000-msg-s": "cpu-2-nucleos-100pct-e-mqtt-2000-msg-por-s",
    "cpu-100pct-e-1536-mib-ocupados": "cpu-2-nucleos-100pct-e-1536-mib-de-ram-ocupados",
    "cpu-ram-banda-de-memoria-e-cartao": "cpu-2-nucleos-100pct-ram-banda-de-memoria-e-cartao-sd",
}
LIMITE_TERMICO_C = 80.0  ## a partir daqui o firmware do rasp reduz a frequência


def num(v: float, casas: int = 0, lingua: str = "pt") -> str:  ## Número com milhar e decimal da língua.
    s = f"{v:,.{casas}f}"
    return s.replace(",", "X").replace(".", ",").replace("X", ".") if lingua == "pt" else s


def modelo_de(rotulo: str) -> str:  ## "LowVariance-DecisionTree" → "DecisionTree".
    return rotulo.split("-", 1)[1]


def celulas() -> pd.DataFrame:  ## Uma linha por célula válida: condições antes e depois, espera e CPU obtida.
    linhas = []
    for f in sorted((MATRIZ / "niveis_de_carga").glob("*.cell.json")):
        c = json.loads(f.read_text())
        if not c["valid"]:
            continue
        r = c["result"]
        linhas.append(
            {
                "modelo": c["label"].split("__")[1].split("-", 1)[1],
                "nivel": c["nivel"],
                "processo": int(c["label"].rsplit("processo", 1)[1]),
                "inicio": datetime.fromtimestamp(c["started"]),
                "duracao_s": c["seconds"],
                "espera_resfriamento_s": c.get("espera_resfriamento_s"),
                "temperatura_antes_c": c["before"]["temp_c"],
                "temperatura_depois_c": c["after"]["temp_c"],
                "frequencia_antes_mhz": c["before"]["freq_khz"] / 1000,
                "frequencia_depois_mhz": c["after"]["freq_khz"] / 1000,
                "throttled_antes": c["before"]["throttled"],
                "throttled_depois": c["after"]["throttled"],
                "cpu_obtida_pct": 100 * r["cpu_ns"] / (r["t1_ns"] - r["t0_ns"]),
                "faltas_de_pagina_maiores": r["faltas_de_pagina_maiores"],
            }
        )
    return pd.DataFrame(linhas)


def condicoes() -> pd.DataFrame:  ## O CSV por condição do `analyze`, com a coluna de modelo curta.
    df = pd.read_csv(MATRIZ / "niveis_de_carga_por_condicao.csv")
    df["modelo"] = df["configuracao"].map(modelo_de)
    return df


def ic(v, lo, hi, casas, lingua) -> str:  ## "valor [inf; sup]".
    sep = "; " if lingua == "pt" else ", "
    return f"{num(v, casas, lingua)} [{num(lo, casas, lingua)}{sep}{num(hi, casas, lingua)}]"


def tabela_latencia(cond: pd.DataFrame, nivel: str, lingua: str) -> pd.DataFrame:
    pt = lingua == "pt"
    linhas = []
    for m in MODELOS:
        ref = cond[(cond.modelo == m) & (cond.nivel == REFERENCIA)].iloc[0]
        x = cond[(cond.modelo == m) & (cond.nivel == nivel)].iloc[0]
        linhas.append(
            {
                "Modelo" if pt else "Model": NOME[m],
                "p50 sem carga (µs)" if pt else "p50 no load (µs)": num(ref.p50_us, 0, lingua),
                "p50 com carga (µs)" if pt else "p50 loaded (µs)": num(x.p50_us, 0, lingua),
                "p95 sem carga (µs)" if pt else "p95 no load (µs)": num(ref.p95_us, 0, lingua),
                "p95 com carga (µs) [IC95%]" if pt else "p95 loaded (µs) [95% CI]": ic(
                    x.p95_us, x.p95_ic95_inferior_us, x.p95_ic95_superior_us, 0, lingua
                ),
                "média com carga ÷ sem carga" if pt else "mean loaded ÷ no load": num(
                    x.media_us / ref.media_us, 3, lingua
                ),
                "degradação do p95 [IC95%]" if pt else "p95 degradation [95% CI]": ic(
                    x.degradacao_p95,
                    x.degradacao_p95_ic95_inferior,
                    x.degradacao_p95_ic95_superior,
                    3,
                    lingua,
                ),
            }
        )
    return pd.DataFrame(linhas)


def faixa(s: pd.Series, casas: int, lingua: str) -> str:  ## "mín – máx".
    return f"{num(s.min(), casas, lingua)} – {num(s.max(), casas, lingua)}"


def tabela_condicoes(cel: pd.DataFrame, cond: pd.DataFrame, nivel: str, lingua: str) -> pd.DataFrame:
    pt = lingua == "pt"
    linhas = []
    for m in MODELOS:
        c = cel[(cel.modelo == m) & (cel.nivel == nivel)]
        x = cond[(cond.modelo == m) & (cond.nivel == nivel)].iloc[0]
        freq = pd.concat([c.frequencia_antes_mhz, c.frequencia_depois_mhz])
        linhas.append(
            {
                "Modelo" if pt else "Model": NOME[m],
                "temperatura antes (°C)" if pt else "temperature before (°C)": faixa(
                    c.temperatura_antes_c, 1, lingua
                ),
                "temperatura depois (°C)" if pt else "temperature after (°C)": faixa(
                    c.temperatura_depois_c, 1, lingua
                ),
                "frequência antes e depois (MHz)" if pt else "frequency before and after (MHz)": faixa(
                    freq, 0, lingua
                ),
                "espera de resfriamento, mediana (s)" if pt else "cooling wait, median (s)": num(
                    c.espera_resfriamento_s.median(), 0, lingua
                ),
                "CPU obtida na medição (%)" if pt else "CPU obtained while timing (%)": faixa(
                    c.cpu_obtida_pct, 1, lingua
                ),
                "canário de CPU (× sem carga)" if pt else "CPU canary (× no load)": num(
                    x.canario_cpu_razao, 3, lingua
                ),
                "canário de memória (× sem carga)" if pt else "memory canary (× no load)": num(
                    x.canario_mem_razao, 3, lingua
                ),
                "faltas de página maiores" if pt else "major page faults": int(
                    c.faltas_de_pagina_maiores.sum()
                ),
            }
        )
    return pd.DataFrame(linhas)


def markdown(df: pd.DataFrame) -> str:  ## DataFrame de textos em tabela Markdown.
    cab = "| " + " | ".join(df.columns) + " |\n|" + "---|" * len(df.columns) + "\n"
    return cab + "\n".join("| " + " | ".join(str(v) for v in r) + " |" for r in df.values)


def png(df: pd.DataFrame, caminho: Path) -> None:  ## Tabela em PNG: cabeçalho cinza, linhas alternadas.
    fig, ax = plt.subplots(figsize=(6, 0.32 * (len(df) + 1.6)))
    ax.axis("off")
    tab = ax.table(cellText=df.values, colLabels=list(df.columns), loc="center", cellLoc="center")
    tab.auto_set_font_size(False)
    tab.set_fontsize(10)
    tab.auto_set_column_width(list(range(len(df.columns))))
    altura = 1 / (len(df) + 1.6)
    for (linha, _), celula in tab.get_celld().items():
        celula.set_height(altura * (1.6 if linha == 0 else 1))
        if linha == 0:
            celula.set_facecolor("#E6E6E6")
            celula.set_text_props(fontweight="bold")
        elif linha % 2 == 0:
            celula.set_facecolor("#F4F4F4")
    fig.savefig(caminho, dpi=200, bbox_inches="tight")
    plt.close(fig)


def figura_temperatura(cel: pd.DataFrame, nivel: str, figuras: Path) -> None:  ## Temperatura no começo e no fim de cada célula ao longo da sessão.
    fig, ax = plt.subplots(figsize=(10, 4.2))
    for destaque, cor, rotulo, z in (
        (False, "#BBBBBB", "other levels", 1),
        (True, "#1F77B4", nivel, 3),
    ):
        c = cel[(cel.nivel == nivel) == destaque]
        ax.vlines(c.inicio, c.temperatura_antes_c, c.temperatura_depois_c, color=cor, lw=1.2, zorder=z)
        ax.scatter(c.inicio, c.temperatura_depois_c, s=10, color=cor, zorder=z, label=f"{rotulo} (end of cell)")
    ref = cel[cel.nivel == REFERENCIA]
    ax.scatter(ref.inicio, ref.temperatura_depois_c, s=14, marker="s", color="#2CA02C", zorder=2, label="no load (end of cell)")
    ax.axhline(LIMITE_TERMICO_C, color="#D62728", ls="--", lw=1)
    ax.text(cel.inicio.min(), LIMITE_TERMICO_C + 0.4, "80 °C: firmware starts capping the frequency", color="#D62728", fontsize=8)
    ax.set_ylabel("SoC temperature (°C)")
    ax.set_xlabel("cell start (local time)")
    ax.set_title(f"Temperature at the start and end of each cell: {nivel} highlighted")
    ax.legend(fontsize=8, loc="lower right")
    ax.grid(alpha=0.3)
    fig.autofmt_xdate()
    fig.savefig(figuras / "temperatura-ao-longo-da-sessao.png", dpi=200, bbox_inches="tight")
    plt.close(fig)


def figura_degradacao(cond: pd.DataFrame, nivel: str, figuras: Path) -> None:  ## Degradação do p95 por modelo, com IC95%.
    x = cond[cond.nivel == nivel].set_index("modelo").loc[list(MODELOS)]
    fig, ax = plt.subplots(figsize=(7, 3.6))
    y = np.arange(len(MODELOS))[::-1]
    erro = [x.degradacao_p95 - x.degradacao_p95_ic95_inferior, x.degradacao_p95_ic95_superior - x.degradacao_p95]
    ax.errorbar(x.degradacao_p95, y, xerr=erro, fmt="o", color="#1F77B4", capsize=3)
    ax.axvline(1, color="#555555", lw=1)
    ax.set_yticks(y, [NOME[m] for m in MODELOS])
    ax.set_xlabel("p95 with load ÷ p95 without load (95% CI)")
    ax.set_title(f"p95 latency degradation, one packet per call: {nivel}")
    ax.grid(axis="x", alpha=0.3)
    fig.savefig(figuras / "degradacao-do-p95-por-modelo.png", dpi=200, bbox_inches="tight")
    plt.close(fig)


def limite_termico_ativo(throttled: str) -> bool:  ## Bits 0–3 do `get_throttled`: limite acontecendo na leitura (os bits 16–19 ficam presos até o reboot).
    return int(throttled, 16) & 0xF != 0


def tabela_resumo(cel: pd.DataFrame, cond: pd.DataFrame, lingua: str) -> pd.DataFrame:  ## Uma linha por nível: faixas entre os 7 modelos.
    pt = lingua == "pt"
    linhas = []
    for nivel in (REFERENCIA, *NIVEIS):
        x = cond[cond.nivel == nivel].set_index("modelo").loc[list(MODELOS)]
        ref = cond[cond.nivel == REFERENCIA].set_index("modelo").loc[list(MODELOS)]
        c = cel[cel.nivel == nivel]
        quente = int((c.temperatura_depois_c > LIMITE_TERMICO_C).sum())
        ativo = int(c.throttled_depois.map(limite_termico_ativo).sum())
        linhas.append(
            {
                "Nível" if pt else "Load level": PASTA.get(nivel, nivel),
                "média ÷ sem carga" if pt else "mean ÷ no load": faixa(x.media_us / ref.media_us, 2, lingua),
                "degradação do p95" if pt else "p95 degradation": faixa(x.degradacao_p95, 2, lingua),
                "p95 da árvore (ms)" if pt else "decision tree p95 (ms)": num(x.p95_us["DecisionTree"] / 1000, 2, lingua),
                "p95 do random forest (ms)" if pt else "random forest p95 (ms)": num(x.p95_us["RandomForest"] / 1000, 1, lingua),
                "canário de CPU" if pt else "CPU canary": faixa(x.canario_cpu_razao, 2, lingua),
                "canário de memória" if pt else "memory canary": faixa(x.canario_mem_razao, 2, lingua),
                "temperatura no fim (°C)" if pt else "temperature at end (°C)": faixa(c.temperatura_depois_c, 1, lingua),
                "células acima de 80 °C no fim" if pt else "cells above 80 °C at end": f"{quente}/{len(c)}",
                "células com limite térmico ativo no fim" if pt else "cells with thermal limit active at end": f"{ativo}/{len(c)}",
            }
        )
    return pd.DataFrame(linhas)


def figura_resumo(cond: pd.DataFrame, figuras: Path) -> None:  ## Degradação do p95 (IC95%) de cada modelo em cada nível.
    fig, ax = plt.subplots(figsize=(9, 4.6))
    y = np.arange(len(NIVEIS))[::-1]
    cores = plt.cm.tab10(np.arange(len(MODELOS)))
    for k, (m, cor) in enumerate(zip(MODELOS, cores)):
        x = cond[cond.modelo == m].set_index("nivel").loc[list(NIVEIS)]
        erro = [x.degradacao_p95 - x.degradacao_p95_ic95_inferior, x.degradacao_p95_ic95_superior - x.degradacao_p95]
        ax.errorbar(x.degradacao_p95, y + (k - 3) * 0.1, xerr=erro, fmt="o", ms=4, color=cor, capsize=2, label=NOME[m])
    ax.axvline(1, color="#555555", lw=1)
    ax.set_xscale("log")
    ax.set_yticks(y, [PASTA[n] for n in NIVEIS])
    ax.set_xlabel("p95 with load ÷ p95 without load (95% CI, log scale)")
    ax.set_title("p95 latency degradation by load level on cores 0 and 3, one packet per call")
    ax.legend(fontsize=8, loc="upper left", bbox_to_anchor=(1.02, 1))
    ax.grid(axis="x", alpha=0.3, which="both")
    fig.savefig(figuras / "degradacao-do-p95-por-nivel.png", dpi=200, bbox_inches="tight")
    plt.close(fig)


def resumo(cel: pd.DataFrame, cond: pd.DataFrame) -> None:  ## `tabelas.md` e figuras da raiz: todos os níveis lado a lado.
    figuras = AQUI / "figuras"
    figuras.mkdir(exist_ok=True)
    png(tabela_resumo(cel, cond, "en"), figuras / "tabela-resumo-dos-niveis.png")
    figura_resumo(cond, figuras)
    (AQUI / "tabelas.md").write_text(
        "# Resumo: todos os níveis de carga contra o sem carga (rasp, 2026-12-02)\n\n"
        f"Processos por condição: {int(cond.processos.min())} a {int(cond.processos.max())}. Faixas entre os 7 "
        "modelos. Temperatura e limite térmico lidos só no começo e no fim de cada célula (sem medidor por "
        "segundo). Detalhe por modelo na subpasta de cada nível. Gerado por `gerar_tabelas_e_figuras.py`.\n\n"
        + markdown(tabela_resumo(cel, cond, "pt"))
        + "\n"
    )


def main() -> None:  ## Gera dados, tabelas e figuras dos níveis pedidos (padrão: todos os que existirem).
    DADOS.mkdir(exist_ok=True)
    cel, cond = celulas(), condicoes()
    pedidos = sys.argv[1:] or [n for n in NIVEIS if n in set(cond.nivel)]
    for nome in ("niveis_de_carga_por_condicao.csv", "niveis_de_carga_por_processo.csv", "deriva_termica.csv"):
        shutil.copy(MATRIZ / nome, DADOS / nome)
    cel.to_csv(DADOS / "condicoes_por_celula.csv", index=False)
    for nivel in pedidos:
        pasta = AQUI / PASTA[nivel]
        figuras = pasta / "figuras"
        figuras.mkdir(parents=True, exist_ok=True)
        partes = [
            f"# {PASTA[nivel]}: contra o sem carga (rasp, 2026-12-02)\n",
            f"Nível na matriz: `{nivel}`. Processos por condição: {int(cond.processos.min())} a "
            f"{int(cond.processos.max())}. Gerado por `../gerar_tabelas_e_figuras.py`.\n",
        ]
        for tipo, fazer in (
            ("latencia", lambda lingua: tabela_latencia(cond, nivel, lingua)),
            ("condicoes", lambda lingua: tabela_condicoes(cel, cond, nivel, lingua)),
        ):
            png(fazer("en"), figuras / f"tabela-{tipo}.png")
            titulo = "Latência por chamada (1 pacote)" if tipo == "latencia" else "Condições das células"
            partes.append(f"## {titulo}\n\n{markdown(fazer('pt'))}\n")
        figura_temperatura(cel, nivel, figuras)
        figura_degradacao(cond, nivel, figuras)
        (pasta / "tabelas.md").write_text("\n".join(partes))
    if set(NIVEIS) <= set(cond.nivel):
        resumo(cel, cond)


if __name__ == "__main__":
    main()
