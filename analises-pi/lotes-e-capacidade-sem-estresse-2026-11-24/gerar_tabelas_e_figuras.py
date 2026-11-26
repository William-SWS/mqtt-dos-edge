## Varredura de lote e capacidade em processo, sem estresse, no rasp (2026-11-24): tabelas em Markdown e em PNG e
## figuras (texto em inglês). Lê a análise de `outputs/paper_protocol/device/lotes_e_capacidade_sem_estresse/` e a
## latência com 1 pacote por chamada da rodada final. Grava `dados/`, `tabelas.md` e `figuras/`. Uso:
## uv run python analises-pi/lotes-e-capacidade-sem-estresse-2026-11-24/gerar_tabelas_e_figuras.py

import math
import shutil
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

AQUI = Path(__file__).parent
RAIZ = AQUI.parents[1]
BRUTOS = RAIZ / "outputs/paper_protocol/device/lotes_e_capacidade_sem_estresse"
RODADA = RAIZ / "analises-pi/rodada-final-sem-estresse-2026-11-15/dados"
DADOS, FIGURAS = AQUI / "dados", AQUI / "figuras"
ATAQUE, FAIXA = (
    2035.0,
    (1611.0, 2761.0),
)  ## pacotes/s: p99 da taxa por segundo na captura e a faixa (decisão 92)
LOTES = (1, 32, 1024, 18925)
MODELOS = ("DecisionTree", "LDA", "GradientBoosting", "GaussianNB", "QDA", "SVM", "RandomForest")
NOME_EM_INGLES = {
    "DecisionTree": "Decision tree",
    "LDA": "LDA",
    "GradientBoosting": "Gradient boosting",
    "GaussianNB": "Gaussian naive Bayes",
    "QDA": "QDA",
    "SVM": "SVM",
    "RandomForest": "Random forest",
}
COR = {  ## Okabe-Ito
    "DecisionTree": "#E69F00",
    "LDA": "#0072B2",
    "GradientBoosting": "#009E73",
    "GaussianNB": "#56B4E9",
    "QDA": "#CC79A7",
    "SVM": "#D55E00",
    "RandomForest": "#000000",
}
MARCA = dict(zip(MODELOS, "osD^vPX", strict=True))
CABECALHO = """# Tabelas: varredura de lote e capacidade em processo, sem estresse (rasp, 2026-11-24)

Geradas por `gerar_tabelas_e_figuras.py` a partir de `dados/`. Cada tabela também está em PNG (texto em inglês) em
`figuras/`. B = pacotes por chamada. B = 1 vem da rodada final de 15/11 (6 processos × 10.000 chamadas; 10 processos no
random forest); os outros lotes, da varredura de 24/11 (6 processos novos por condição). IC95% por bootstrap de dois
níveis (processos e blocos de 29 chamadas). Definições no `README.md`.
"""
COPIAR = (
    "lotes_sem_carga_por_condicao.csv",
    "lotes_sem_carga_por_processo.csv",
    "capacidade_em_processo_por_configuracao.csv",
    "capacidade_em_processo_curva.csv",
)


def num(
    v: float, casas: int, lingua: str
) -> str:  ## Número com milhar e decimais; em pt, ponto e vírgula trocados.
    texto = f"{v:,.{casas}f}"
    return texto.translate(str.maketrans(",.", ".,")) if lingua == "pt" else texto


def modelo(df: pd.DataFrame) -> pd.Series:  ## O nome curto do modelo, na ordem das outras pastas.
    return pd.Categorical(df.configuracao.str.removeprefix("LowVariance-"), MODELOS, ordered=True)


def latencias() -> (
    pd.DataFrame
):  ## Uma linha por modelo e lote: B = 1 da rodada final, os outros da varredura.
    um = pd.read_csv(RODADA / "latencia_em_processo_por_configuracao.csv").assign(lote=1)
    df = pd.concat(
        [um, pd.read_csv(BRUTOS / "lotes_sem_carga_por_condicao.csv")], ignore_index=True
    )
    df["modelo"] = modelo(df)
    df["vazao_pps"] = df.lote / df.media_us * 1e6
    df["vazao_ic95_inferior_pps"] = df.lote / df.media_ic95_superior_us * 1e6
    df["vazao_ic95_superior_pps"] = df.lote / df.media_ic95_inferior_us * 1e6
    df["custo_por_pacote_us"] = df.media_us / df.lote
    df["vazao_sobre_ataque"] = df.vazao_pps / ATAQUE
    df["fila_estavel_no_ataque"] = df.vazao_pps > ATAQUE
    cruza = (df.vazao_ic95_inferior_pps < ATAQUE) & (ATAQUE < df.vazao_ic95_superior_pps)
    assert not cruza.any(), f"IC da vazão cruza 2.035 pacotes/s: {df[cruza].configuracao.tolist()}"
    alarme = (df.lote / ATAQUE + df.p95_us / 1e6) * 1e3
    df["tempo_ate_o_alarme_pior_caso_ms"] = alarme.where(df.fila_estavel_no_ataque)
    arvore = df[df.modelo == "DecisionTree"].set_index("lote").media_us
    df["custo_sobre_arvore"] = df.media_us / df.lote.map(arvore)
    assert len(df) == len(MODELOS) * len(LOTES)
    return df.sort_values(["modelo", "lote"]).reset_index(drop=True)


def menor_janela(
    lat: pd.DataFrame,
) -> pd.DataFrame:  ## O menor lote que acompanha o ataque, pela reta da latência média entre os dois lotes medidos que cercam a travessia.
    linhas = []
    for m, g in lat.groupby("modelo", observed=True):
        g = g.sort_values("lote")
        pares = [
            (a, b)
            for (_, a), (_, b) in zip(g.iloc[:-1].iterrows(), g.iloc[1:].iterrows(), strict=True)
            if a.vazao_pps < ATAQUE <= b.vazao_pps
        ]
        assert len(pares) == 1, m
        a, b = pares[0]
        inclinacao = (b.media_us - a.media_us) / (b.lote - a.lote) / 1e6  ## s por pacote a mais
        fixo = a.media_us / 1e6 - inclinacao * a.lote  ## s por chamada, sem pacote
        lote = math.ceil(ATAQUE * fixo / (1 - ATAQUE * inclinacao))
        latencia = fixo + inclinacao * lote
        linhas.append(
            {
                "modelo": m,
                "lote_abaixo": int(a.lote),
                "lote_acima": int(b.lote),
                "custo_fixo_por_chamada_us": fixo * 1e6,
                "custo_por_pacote_a_mais_us": inclinacao * 1e6,
                "menor_lote_estimado": lote,
                "tempo_ate_o_alarme_pior_caso_ms": (lote / ATAQUE + latencia) * 1e3,
                "ocupacao_do_nucleo": latencia / (lote / ATAQUE),
            }
        )
    return pd.DataFrame(linhas)


def capacidade(
    lat: pd.DataFrame,
) -> pd.DataFrame:  ## A capacidade medida ao lado da prevista pela latência média com 1 pacote (fila com chegadas fixas: 1 / tempo médio de serviço).
    cap = pd.read_csv(BRUTOS / "capacidade_em_processo_por_configuracao.csv")
    cap["modelo"] = modelo(cap)
    um = lat[lat.lote == 1].set_index("modelo")
    cap["prevista_pela_latencia_media_rps"] = cap.modelo.map(1e6 / um.media_us).astype(float)
    cap["diferenca_pct"] = 100 * (
        cap.capacidade_mediana_rps / cap.prevista_pela_latencia_media_rps - 1
    )
    return cap.sort_values("modelo").reset_index(drop=True)


## As tabelas: cada função devolve a mesma tabela em pt (Markdown) ou en (PNG).


def tabela_latencia(lat: pd.DataFrame, lingua: str) -> pd.DataFrame:
    t = (lambda pt, en: pt) if lingua == "pt" else (lambda pt, en: en)
    return pd.DataFrame(
        {
            t("Modelo", "Model"): lat.modelo.astype(str)
            if lingua == "pt"
            else lat.modelo.map(NOME_EM_INGLES),
            t("Pacotes por chamada", "Packets per call"): lat.lote.map(
                lambda b: num(b, 0, lingua)
            ),
            t("Processos × chamadas", "Processes × calls"): [
                f"{p} × {num(c, 0, lingua)}"
                for p, c in zip(lat.processos, lat.chamadas_por_processo, strict=True)
            ],
            t("Média (µs) [IC95%]", "Mean µs [95% CI]"): [
                f"{num(r.media_us, 0, lingua)} [{num(r.media_ic95_inferior_us, 0, lingua)}; "
                f"{num(r.media_ic95_superior_us, 0, lingua)}]"
                for r in lat.itertuples()
            ],
            t("p95 (µs) [IC95%]", "p95 µs [95% CI]"): [
                f"{num(r.p95_us, 0, lingua)} [{num(r.p95_ic95_inferior_us, 0, lingua)}; "
                f"{num(r.p95_ic95_superior_us, 0, lingua)}]"
                for r in lat.itertuples()
            ],
            t("Meia-largura do p95", "p95 CI half-width"): lat.p95_meia_largura_pct.map(
                lambda v: f"±{num(v, 2, lingua)}%"
            ),
            t("Custo por pacote (µs)", "Cost per packet µs"): lat.custo_por_pacote_us.map(
                lambda v: num(v, 1 if v >= 10 else 2, lingua)
            ),
        }
    )


def largura(
    lat: pd.DataFrame, coluna: str, formato, lingua: str, titulo: tuple
) -> pd.DataFrame:  ## Modelo nas linhas, lote nas colunas.
    larga = lat.pivot(index="modelo", columns="lote", values=coluna)
    saida = pd.DataFrame(
        {
            titulo[lingua == "en"]: [
                m if lingua == "pt" else NOME_EM_INGLES[m] for m in larga.index.astype(str)
            ]
        }
    )
    for b in LOTES:
        rotulo = f"B = {num(b, 0, lingua)}"
        saida[rotulo] = [formato(v, m) for m, v in zip(larga.index, larga[b], strict=True)]
    return saida


def tabela_vazao(lat, lingua):
    def formato(v, m):
        return f"{num(v, 0, lingua)} ({num(v / ATAQUE, 2, lingua)}×)"

    return largura(lat, "vazao_pps", formato, lingua, ("Modelo", "Model"))


def tabela_alarme(lat, lingua):
    cresce = "fila cresce" if lingua == "pt" else "queue grows"

    def formato(v, m):
        return cresce if pd.isna(v) else num(v, 1, lingua)

    return largura(lat, "tempo_ate_o_alarme_pior_caso_ms", formato, lingua, ("Modelo", "Model"))


def tabela_relativa(lat, lingua):
    def formato(v, m):
        return f"{num(v, 2, lingua)}×"

    return largura(lat, "custo_sobre_arvore", formato, lingua, ("Modelo", "Model"))


def tabela_menor_janela(jan: pd.DataFrame, lingua: str) -> pd.DataFrame:
    t = (lambda pt, en: pt) if lingua == "pt" else (lambda pt, en: en)
    return pd.DataFrame(
        {
            t("Modelo", "Model"): jan.modelo.astype(str)
            if lingua == "pt"
            else jan.modelo.map(NOME_EM_INGLES),
            t("Lotes medidos que cercam", "Measured batches around it"): [
                f"{num(a, 0, lingua)} → {num(b, 0, lingua)}"
                for a, b in zip(jan.lote_abaixo, jan.lote_acima, strict=True)
            ],
            t(
                "Custo fixo por chamada (µs)", "Fixed cost per call µs"
            ): jan.custo_fixo_por_chamada_us.map(lambda v: num(v, 0, lingua)),
            t(
                "Custo por pacote a mais (µs)", "Cost per extra packet µs"
            ): jan.custo_por_pacote_a_mais_us.map(lambda v: num(v, 1, lingua)),
            t("Menor lote (estimado)", "Smallest batch (estimated)"): jan.menor_lote_estimado.map(
                lambda v: num(v, 0, lingua)
            ),
            t(
                "Tempo até o alarme, pior caso (ms)", "Worst-case time to alarm ms"
            ): jan.tempo_ate_o_alarme_pior_caso_ms.map(lambda v: num(v, 1, lingua)),
        }
    )


def tabela_capacidade(cap: pd.DataFrame, lingua: str) -> pd.DataFrame:
    t = (lambda pt, en: pt) if lingua == "pt" else (lambda pt, en: en)
    return pd.DataFrame(
        {
            t("Modelo", "Model"): cap.modelo.astype(str)
            if lingua == "pt"
            else cap.modelo.map(NOME_EM_INGLES),
            t("Processos", "Processes"): cap.processos,
            t(
                "Capacidade (pacotes/s), mediana", "Capacity (packets/s), median"
            ): cap.capacidade_mediana_rps.map(lambda v: num(v, 0, lingua)),
            t("Mínima – máxima", "Min – max"): [
                f"{num(a, 0, lingua)} – {num(b, 0, lingua)}"
                for a, b in zip(cap.capacidade_minima_rps, cap.capacidade_maxima_rps, strict=True)
            ],
            t(
                "1 / latência média com 1 pacote", "1 / mean latency, 1 packet"
            ): cap.prevista_pela_latencia_media_rps.map(lambda v: num(v, 0, lingua)),
            t("Diferença", "Difference"): cap.diferenca_pct.map(lambda v: f"{num(v, 1, lingua)}%"),
            t("Capacidade ÷ 2.035", "Capacity ÷ 2,035"): cap.capacidade_sobre_meta.map(
                lambda v: f"{num(v, 3, lingua)}×"
            ),
        }
    )


def tabela_condicoes(
    lat: pd.DataFrame, lingua: str
) -> pd.DataFrame:  ## Só a varredura de 24/11: precisão do IC e sensores.
    t = (lambda pt, en: pt) if lingua == "pt" else (lambda pt, en: en)
    v = lat[lat.lote > 1]
    sim, nao = t("sim", "yes"), t("não", "no")
    return pd.DataFrame(
        {
            t("Modelo", "Model"): v.modelo.astype(str)
            if lingua == "pt"
            else v.modelo.map(NOME_EM_INGLES),
            t("Pacotes por chamada", "Packets per call"): v.lote.map(lambda b: num(b, 0, lingua)),
            t("Meia-largura do p95", "p95 CI half-width"): v.p95_meia_largura_pct.map(
                lambda x: f"±{num(x, 2, lingua)}%"
            ),
            t("p95 dentro de 1%", "p95 within 1%"): v.p95_dentro_do_limite.map(
                {True: sim, False: nao}
            ),
            t("Meia-largura da média", "Mean CI half-width"): v.media_meia_largura_pct.map(
                lambda x: f"±{num(x, 2, lingua)}%"
            ),
            t("Temperatura antes (°C)", "Temperature before °C"): [
                f"{num(a, 1, lingua)} – {num(b, 1, lingua)}"
                for a, b in zip(v.temperatura_antes_min_c, v.temperatura_antes_max_c, strict=True)
            ],
            t(
                "Processos com throttling", "Processes with throttling"
            ): v.processos_com_throttling.astype(int),
            t(
                "Faltas de página maiores", "Major page faults"
            ): v.faltas_de_pagina_maiores_total.astype(int),
        }
    )


def markdown(df: pd.DataFrame) -> str:  ## DataFrame de textos em tabela Markdown.
    cab = "| " + " | ".join(df.columns) + " |\n|" + "---|" * len(df.columns) + "\n"
    return cab + "\n".join("| " + " | ".join(str(v) for v in r) + " |" for r in df.values)


def png(
    df: pd.DataFrame, caminho: Path, grupo=None
) -> None:  ## Tabela em PNG: cabeçalho cinza, faixas alternadas por grupo.
    fig, ax = plt.subplots(figsize=(6, 0.32 * (len(df) + 1.6)))
    ax.axis("off")
    t = ax.table(cellText=df.values, colLabels=list(df.columns), loc="center", cellLoc="center")
    t.auto_set_font_size(False)
    t.set_fontsize(10)
    t.auto_set_column_width(list(range(len(df.columns))))
    altura = 1 / (len(df) + 1.6)
    grupo = range(len(df)) if grupo is None else grupo
    for (linha, _), celula in t.get_celld().items():
        celula.set_height(altura * (1.6 if linha == 0 else 1))
        if linha == 0:
            celula.set_facecolor("#E6E6E6")
            celula.set_text_props(fontweight="bold")
        elif list(grupo)[linha - 1] % 2:
            celula.set_facecolor("#F4F4F4")
    fig.savefig(caminho, dpi=200, bbox_inches="tight")
    plt.close(fig)


def eixo_dos_lotes(ax) -> None:  ## Eixo x em log com os quatro lotes medidos.
    ax.set_xscale("log")
    ax.set_xticks(LOTES, [f"{b:,}" for b in LOTES])
    ax.minorticks_off()
    ax.set_xlabel("Packets per call (batch size B)")


def faixa_do_ataque(
    ax, vertical: bool = False
) -> None:  ## O p99 da taxa por segundo na captura e a faixa em volta.
    if vertical:
        ax.axvspan(*FAIXA, color="#999999", alpha=0.18, lw=0)
        ax.axvline(
            ATAQUE,
            color="black",
            ls="--",
            lw=1,
            label="p99 of the per-second rate in the capture (2,035 packets/s)",
        )
    else:
        ax.axhspan(*FAIXA, color="#999999", alpha=0.18, lw=0)
        ax.axhline(
            ATAQUE,
            color="black",
            ls="--",
            lw=1,
            label="p99 of the per-second rate in the capture (2,035 packets/s)",
        )


def figura_vazao(
    lat: pd.DataFrame,
) -> None:  ## Vazão (pacotes/s) por lote, com o IC da média, contra a taxa do ataque.
    fig, ax = plt.subplots(figsize=(8, 5))
    faixa_do_ataque(ax)
    for m in MODELOS:
        g = lat[lat.modelo == m]
        erro = [g.vazao_pps - g.vazao_ic95_inferior_pps, g.vazao_ic95_superior_pps - g.vazao_pps]
        ax.errorbar(
            g.lote, g.vazao_pps, yerr=erro, color=COR[m], marker=MARCA[m], ms=6, lw=1.4,
            capsize=3, label=NOME_EM_INGLES[m],
        )  # fmt: skip
    eixo_dos_lotes(ax)
    ax.set_yscale("log")
    ax.set_ylabel("Throughput (packets/s) = B / mean latency per call")
    ax.grid(True, which="major", alpha=0.3)
    ax.legend(fontsize=8, loc="upper left")
    fig.tight_layout()
    fig.savefig(FIGURAS / "vazao-por-pacotes-por-chamada.png", dpi=200)
    plt.close(fig)


def figura_alarme(
    lat: pd.DataFrame, jan: pd.DataFrame
) -> None:  ## Tempo até o alarme no pior caso, só onde a fila fica estável; o menor lote estimado em marcador vazio.
    fig, ax = plt.subplots(figsize=(8, 5))
    for m in MODELOS:
        g = lat[(lat.modelo == m) & lat.fila_estavel_no_ataque]
        j = jan[jan.modelo == m].iloc[0]
        x = [j.menor_lote_estimado, *g.lote]
        y = [j.tempo_ate_o_alarme_pior_caso_ms, *g.tempo_ate_o_alarme_pior_caso_ms]
        ax.plot(x, y, color=COR[m], lw=1.4, label=NOME_EM_INGLES[m])
        ax.plot(
            g.lote, g.tempo_ate_o_alarme_pior_caso_ms, color=COR[m], marker=MARCA[m], ls="", ms=6
        )
        ax.plot(x[0], y[0], color=COR[m], marker=MARCA[m], ls="", ms=7, mfc="white")
    ax.plot(
        [],
        [],
        color="gray",
        marker="o",
        ls="",
        mfc="white",
        label="Smallest batch that sustains 2,035 packets/s (estimated)",
    )
    ax.set_xscale("log")
    ax.set_xticks([4, 10, 32, 100, 1024, 18925], ["4", "10", "32", "100", "1,024", "18,925"])
    ax.minorticks_off()
    ax.set_xlabel("Packets per call (batch size B)")
    ax.set_yscale("log")
    ax.set_ylabel(
        "Worst-case time to alarm at 2,035 packets/s (ms)\n= B / 2,035 + p95 latency of the call"
    )
    ax.grid(True, which="major", alpha=0.3)
    ax.legend(fontsize=8, loc="upper left")
    fig.tight_layout()
    fig.savefig(FIGURAS / "tempo-ate-o-alarme-por-pacotes-por-chamada.png", dpi=200)
    plt.close(fig)


def figura_capacidade(
    cap: pd.DataFrame,
) -> None:  ## A varredura de taxa: vazão obtida e p95 do tempo de resposta por taxa pedida, um pacote por pedido.
    curva = pd.read_csv(BRUTOS / "capacidade_em_processo_curva.csv")
    curva["modelo"] = modelo(curva)
    fig, (esq, dir_) = plt.subplots(1, 2, figsize=(12, 4.8))
    for ax in (esq, dir_):
        faixa_do_ataque(ax, vertical=True)
    limite = curva.taxa_pedida_rps.max() * 1.3
    esq.plot(
        [8, limite], [8, limite], color="gray", ls=":", lw=1, label="Throughput = offered rate"
    )
    for m in cap.modelo:
        g = curva[curva.modelo == m].sort_values("taxa_pedida_rps")
        for i, (_, p) in enumerate(g.groupby("processo")):
            rotulo = NOME_EM_INGLES[m] if i == 0 else None
            for ax, y in ((esq, "vazao_rps"), (dir_, "resposta_p95_ms")):
                ax.plot(
                    p.taxa_pedida_rps,
                    p[y],
                    color=COR[m],
                    marker=MARCA[m],
                    ms=4,
                    lw=0.9,
                    alpha=0.8,
                    label=rotulo,
                )
        mediana = cap[cap.modelo == m].capacidade_mediana_rps.iloc[0]
        esq.axhline(mediana, color=COR[m], lw=0.8, ls="-.", alpha=0.7)
    for ax in (esq, dir_):
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlabel("Offered rate (packets/s, one packet per request)")
        ax.grid(True, which="major", alpha=0.3)
    esq.set_ylabel("Achieved throughput (packets/s)")
    dir_.set_ylabel("p95 response time (ms) = queue wait + service")
    esq.legend(fontsize=8, loc="upper left")
    fig.tight_layout()
    fig.savefig(FIGURAS / "capacidade-em-processo-varredura-de-taxa.png", dpi=200)
    plt.close(fig)


def main() -> None:  ## Copia os dados agregados, grava as tabelas e as figuras.
    DADOS.mkdir(exist_ok=True)
    FIGURAS.mkdir(exist_ok=True)
    for nome in COPIAR:
        shutil.copy(BRUTOS / nome, DADOS / nome)
    lat = latencias()
    jan = menor_janela(lat)
    cap = capacidade(lat)
    lat.to_csv(DADOS / "latencia_vazao_e_alarme_por_lote.csv", index=False)
    jan.to_csv(DADOS / "menor_lote_que_acompanha_o_ataque.csv", index=False)
    cap.to_csv(DADOS / "capacidade_medida_e_prevista.csv", index=False)
    grupo_lat = lat.modelo.cat.codes.to_numpy()
    tabelas = [  ## (título, arquivo do PNG, função, dados, grupo de faixas)
        ("Latência por chamada e custo por pacote", "latencia-por-chamada-e-custo-por-pacote",
         tabela_latencia, lat, grupo_lat),
        ("Vazão (pacotes/s) e razão sobre o p99 da taxa por segundo na captura (2.035)", "vazao-por-pacotes-por-chamada",
         tabela_vazao, lat, None),
        ("Tempo até o alarme no pior caso, a 2.035 pacotes/s (ms)", "tempo-ate-o-alarme-por-pacotes-por-chamada",
         tabela_alarme, lat, None),
        ("Menor lote que sustenta 2.035 pacotes/s (estimado)", "menor-lote-que-acompanha-o-ataque",
         tabela_menor_janela, jan, None),
        ("Custo por chamada relativo à árvore de decisão", "custo-relativo-a-arvore-de-decisao",
         tabela_relativa, lat, None),
        ("Capacidade em processo, um pacote por pedido", "capacidade-em-processo",
         tabela_capacidade, cap, None),
        ("Precisão do IC e condições da varredura de 24/11", "precisao-e-condicoes-da-varredura-de-lote",
         tabela_condicoes, lat, lat[lat.lote > 1].modelo.cat.codes.to_numpy()),
    ]  # fmt: skip
    partes = [CABECALHO]
    for titulo, arquivo, funcao, dados, grupo in tabelas:
        partes += [
            f"## {titulo}\n",
            f"![{titulo}](figuras/tabela-{arquivo}.png)\n",
            markdown(funcao(dados, "pt")) + "\n",
        ]
        png(funcao(dados, "en"), FIGURAS / f"tabela-{arquivo}.png", grupo)
    (AQUI / "tabelas.md").write_text("\n".join(partes))
    figura_vazao(lat)
    figura_alarme(lat, jan)
    figura_capacidade(cap)


if __name__ == "__main__":
    main()
