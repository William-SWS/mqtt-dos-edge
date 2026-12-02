## Preditor direto (os 7 modelos sem o scikit-learn na chamada) contra o Pipeline, no rasp, sem estresse: tabelas em
## Markdown e em PNG e figuras (texto em inglês). Preditor direto: rodadas de 2026-11-26 (árvore e LDA; depois GaussianNB,
## QDA, GB e RF; o SVM só com 1 e 32 pacotes). Pipeline: B = 1 da rodada final de 15/11 e os outros lotes e a capacidade
## da rodada de 24/11 com o complemento de 26/11. Grava `dados/`, `tabelas.md` e `figuras/`. Uso:
## uv run python analises-pi/preditor-direto-sem-estresse-2026-11-26/gerar_tabelas_e_figuras.py

import shutil
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

AQUI = Path(__file__).parent
RAIZ = AQUI.parents[1]
DEVICE = RAIZ / "outputs/paper_protocol/device"
DIRETO = {  ## pasta bruta → prefixo dos CSVs copiados para `dados/`
    "preditor_direto_sem_estresse": "preditor_direto_arvore_e_lda",
    "preditor_direto_cinco_modelos_sem_estresse": "preditor_direto_cinco_modelos",
    "preditor_direto_svm_lotes_pequenos_sem_estresse": "preditor_direto_svm_lotes_pequenos",
}
PIPELINE_LOTES = DEVICE / "lotes_e_capacidade_sem_estresse"
PIPELINE_UM_PACOTE = RAIZ / "analises-pi/rodada-final-sem-estresse-2026-11-15/dados"
DADOS, FIGURAS = AQUI / "dados", AQUI / "figuras"
TAXA, FAIXA = 2035.0, (1611.0, 2761.0)  ## pacotes/s: p99 da taxa por segundo na captura e a faixa (decisões 92 e 103)
LOTES = (1, 32, 1024, 18925)
MODELOS = ("DecisionTree", "LDA", "GradientBoosting", "GaussianNB", "QDA", "SVM", "RandomForest")
PREDITORES = ("pipeline", "direto")
NOME = {
    "DecisionTree": "Decision tree",
    "LDA": "LDA",
    "GradientBoosting": "Gradient boosting",
    "GaussianNB": "Gaussian naive Bayes",
    "QDA": "QDA",
    "SVM": "SVM",
    "RandomForest": "Random forest",
}
COR = {  ## Okabe-Ito, as mesmas cores da pasta de 24/11
    "DecisionTree": "#E69F00",
    "LDA": "#0072B2",
    "GradientBoosting": "#009E73",
    "GaussianNB": "#56B4E9",
    "QDA": "#CC79A7",
    "SVM": "#D55E00",
    "RandomForest": "#000000",
}
MARCA = dict(zip(MODELOS, "osD^vPX", strict=True))
PREDITOR_PT = {"pipeline": "Pipeline", "direto": "direto"}
PREDITOR_EN = {"pipeline": "scikit-learn Pipeline", "direto": "Direct predictor"}
NAO_MEDIDO = "—"
CABECALHO = """# Tabelas: preditor direto contra o Pipeline, sem estresse (rasp)

Geradas por `gerar_tabelas_e_figuras.py`. Cada tabela também está em PNG (texto em inglês) em `figuras/`. B = pacotes
por chamada. **Preditor direto:** rodadas de 2026-11-26 (6 processos por lote, 3 por capacidade; o SVM direto só com
B = 1 e 32). **Pipeline:** B = 1 da rodada final de 15/11; os outros lotes e a capacidade das rodadas de 24/11 e 26/11
(6 ou 30 processos por lote; ver a coluna de processos). IC95% por bootstrap de dois níveis (processos e blocos de 29
chamadas). As predições do preditor direto são idênticas às do Pipeline nas 18.925 linhas do teste, conferidas no
início de cada processo. "—" = não medido. Definições no `README.md`.
"""


def num(v: float, casas: int, lingua: str) -> str:  ## Número com milhar e decimais; em pt, ponto e vírgula trocados.
    texto = f"{v:,.{casas}f}"
    return texto.translate(str.maketrans(",.", ".,")) if lingua == "pt" else texto


def com_modelo(
    df: pd.DataFrame, preditor: str
) -> pd.DataFrame:  ## Nome curto do modelo e o preditor; só os 7 LowVariance.
    df = df.assign(modelo=df.configuracao.str.removeprefix("LowVariance-"), preditor=preditor)
    return df[df.modelo.isin(MODELOS)]


def diretos(arquivo: str) -> pd.DataFrame:  ## O mesmo CSV das pastas do preditor direto que o tiverem, juntos.
    partes = [pd.read_csv(DEVICE / d / arquivo) for d in DIRETO if (DEVICE / d / arquivo).exists()]
    return com_modelo(pd.concat(partes, ignore_index=True), "direto")


def ordenado(
    df: pd.DataFrame, *chaves: str
) -> pd.DataFrame:  ## Modelo e preditor como categorias, na ordem das outras pastas.
    df = df.assign(
        modelo=pd.Categorical(df.modelo, MODELOS, ordered=True),
        preditor=pd.Categorical(df.preditor, PREDITORES, ordered=True),
    )
    return df.sort_values(["modelo", "preditor", *chaves]).reset_index(drop=True)


def latencias() -> pd.DataFrame:  ## Uma linha por modelo, lote e preditor medidos, com vazão e tempo até o alarme.
    pipeline = pd.concat(
        [
            pd.read_csv(PIPELINE_UM_PACOTE / "latencia_em_processo_por_configuracao.csv").assign(lote=1),
            pd.read_csv(PIPELINE_LOTES / "lotes_sem_carga_por_condicao.csv"),
        ]
    )
    df = pd.concat([com_modelo(pipeline, "pipeline"), diretos("lotes_sem_carga_por_condicao.csv")], ignore_index=True)
    assert not df.duplicated(["modelo", "preditor", "lote"]).any()
    assert len(df) == 2 * len(MODELOS) * len(LOTES) - 2  ## o SVM direto não tem 1.024 nem 18.925
    df["vazao_pps"] = df.lote / df.media_us * 1e6
    df["vazao_ic95_inferior_pps"] = df.lote / df.media_ic95_superior_us * 1e6
    df["vazao_ic95_superior_pps"] = df.lote / df.media_ic95_inferior_us * 1e6
    df["custo_por_pacote_us"] = df.media_us / df.lote
    df["sustenta_2035"] = df.vazao_pps > TAXA
    cruza = (df.vazao_ic95_inferior_pps < TAXA) & (TAXA < df.vazao_ic95_superior_pps)
    assert not cruza.any(), f"IC da vazão cruza 2.035 pacotes/s: {df[cruza][['modelo', 'preditor', 'lote']]}"
    alarme = (df.lote / TAXA + df.p95_us / 1e6) * 1e3
    df["tempo_ate_o_alarme_pior_caso_ms"] = alarme.where(df.sustenta_2035)
    pipe = df[df.preditor == "pipeline"].set_index(["modelo", "lote"]).media_us
    df["pipeline_sobre_direto"] = [
        pipe[(m, b)] / v if p == "direto" else np.nan
        for m, b, p, v in zip(df.modelo, df.lote, df.preditor, df.media_us, strict=True)
    ]
    return ordenado(df, "lote")


def capacidades(
    lat: pd.DataFrame,
) -> pd.DataFrame:  ## A capacidade medida de cada preditor, ao lado de 1 ÷ latência média com 1 pacote.
    cap = pd.concat(
        [
            com_modelo(pd.read_csv(PIPELINE_LOTES / "capacidade_em_processo_por_configuracao.csv"), "pipeline"),
            diretos("capacidade_em_processo_por_configuracao.csv"),
        ],
        ignore_index=True,
    )
    assert len(cap) == 2 * len(MODELOS)
    um = lat[lat.lote == 1].set_index(["modelo", "preditor"]).media_us
    cap["um_sobre_latencia_media_rps"] = [1e6 / um[(m, p)] for m, p in zip(cap.modelo, cap.preditor, strict=True)]
    cap["diferenca_pct"] = 100 * (cap.capacidade_mediana_rps / cap.um_sobre_latencia_media_rps - 1)
    capacidade = cap.set_index(["modelo", "preditor"]).capacidade_mediana_rps
    cap["direto_sobre_pipeline"] = [
        capacidade[(m, "direto")] / capacidade[(m, "pipeline")] if p == "direto" else np.nan
        for m, p in zip(cap.modelo, cap.preditor, strict=True)
    ]
    return ordenado(cap)


def t(lingua: str):  ## Escolhe o texto em pt ou en.
    return (lambda pt, en: pt) if lingua == "pt" else (lambda pt, en: en)


def rotulos(df: pd.DataFrame, lingua: str) -> dict:  ## As colunas de modelo e preditor no idioma pedido.
    tr = t(lingua)
    return {
        tr("Modelo", "Model"): df.modelo.astype(str) if lingua == "pt" else df.modelo.astype(str).map(NOME),
        tr("Preditor", "Predictor"): df.preditor.astype(str).map(PREDITOR_PT if lingua == "pt" else PREDITOR_EN),
    }


def ic(v, lo, hi, casas, lingua) -> str:  ## "valor [inf; sup]".
    return f"{num(v, casas, lingua)} [{num(lo, casas, lingua)}; {num(hi, casas, lingua)}]"


def tabela_latencia(lat: pd.DataFrame, lingua: str) -> pd.DataFrame:
    tr = t(lingua)
    casas = [1 if v < 1000 else 0 for v in lat.media_us]
    return pd.DataFrame(
        {
            **rotulos(lat, lingua),
            tr("Pacotes por chamada", "Packets per call"): lat.lote.map(lambda b: num(b, 0, lingua)),
            tr("Processos", "Processes"): lat.processos.astype(int),
            tr("Média (µs) [IC95%]", "Mean µs [95% CI]"): [
                ic(r.media_us, r.media_ic95_inferior_us, r.media_ic95_superior_us, c, lingua)
                for r, c in zip(lat.itertuples(), casas, strict=True)
            ],
            tr("p95 (µs) [IC95%]", "p95 µs [95% CI]"): [
                ic(r.p95_us, r.p95_ic95_inferior_us, r.p95_ic95_superior_us, c, lingua)
                for r, c in zip(lat.itertuples(), casas, strict=True)
            ],
            tr("Pipeline ÷ direto (média)", "Pipeline ÷ direct (mean)"): [
                NAO_MEDIDO if pd.isna(v) else f"{num(v, 2, lingua)}×" for v in lat.pipeline_sobre_direto
            ],
        }
    )


def larga(
    lat: pd.DataFrame, coluna: str, formato, lingua: str
) -> pd.DataFrame:  ## Modelo e preditor nas linhas, lote nas colunas; "—" onde não foi medido.
    textos = lat.assign(texto=[formato(v) for v in lat[coluna]])
    linhas = textos.pivot(index=["modelo", "preditor"], columns="lote", values="texto")
    linhas = linhas.reindex(pd.MultiIndex.from_product([MODELOS, PREDITORES], names=["modelo", "preditor"]))
    saida = pd.DataFrame(rotulos(linhas.index.to_frame(index=False), lingua))
    for b in LOTES:
        saida[f"B = {num(b, 0, lingua)}"] = linhas[b].fillna(NAO_MEDIDO).to_list()
    return saida


def tabela_vazao(lat, lingua):
    return larga(lat, "vazao_pps", lambda v: f"{num(v, 0, lingua)} ({num(v / TAXA, 2, lingua)}×)", lingua)


def tabela_alarme(lat, lingua):
    cresce = "fila cresce" if lingua == "pt" else "queue grows"
    return larga(
        lat,
        "tempo_ate_o_alarme_pior_caso_ms",
        lambda v: cresce if pd.isna(v) else num(v, 2 if v < 10 else 1, lingua),
        lingua,
    )


def tabela_capacidade(cap: pd.DataFrame, lingua: str) -> pd.DataFrame:
    tr = t(lingua)
    return pd.DataFrame(
        {
            **rotulos(cap, lingua),
            tr("Processos", "Processes"): cap.processos,
            tr("Capacidade (pacotes/s), mediana", "Capacity (packets/s), median"): cap.capacidade_mediana_rps.map(
                lambda v: num(v, 0, lingua)
            ),
            tr("Mínima – máxima", "Min – max"): [
                f"{num(a, 0, lingua)} – {num(b, 0, lingua)}"
                for a, b in zip(cap.capacidade_minima_rps, cap.capacidade_maxima_rps, strict=True)
            ],
            tr("1 ÷ latência média com 1 pacote", "1 / mean latency, 1 packet"): cap.um_sobre_latencia_media_rps.map(
                lambda v: num(v, 0, lingua)
            ),
            tr("Diferença", "Difference"): cap.diferenca_pct.map(lambda v: f"{num(v, 1, lingua)}%"),
            tr("Capacidade ÷ 2.035", "Capacity ÷ 2,035"): cap.capacidade_sobre_meta.map(
                lambda v: f"{num(v, 2, lingua)}×"
            ),
            tr("Direto ÷ Pipeline", "Direct ÷ Pipeline"): [
                NAO_MEDIDO if pd.isna(v) else f"{num(v, 1, lingua)}×" for v in cap.direto_sobre_pipeline
            ],
        }
    )


def tabela_condicoes(
    lat: pd.DataFrame, lingua: str
) -> pd.DataFrame:  ## Só as rodadas do preditor direto: precisão do IC e sensores.
    tr = t(lingua)
    v = lat[lat.preditor == "direto"]
    sim, nao = tr("sim", "yes"), tr("não", "no")
    return pd.DataFrame(
        {
            tr("Modelo", "Model"): v.modelo.astype(str) if lingua == "pt" else v.modelo.astype(str).map(NOME),
            tr("Pacotes por chamada", "Packets per call"): v.lote.map(lambda b: num(b, 0, lingua)),
            tr("Processos × chamadas", "Processes × calls"): [
                f"{p} × {num(c, 0, lingua)}" for p, c in zip(v.processos, v.chamadas_por_processo, strict=True)
            ],
            tr("Meia-largura do p95", "p95 CI half-width"): v.p95_meia_largura_pct.map(
                lambda x: f"±{num(x, 2, lingua)}%"
            ),
            tr("p95 dentro de 1%", "p95 within 1%"): v.p95_dentro_do_limite.map({True: sim, False: nao}),
            tr("Meia-largura da média", "Mean CI half-width"): v.media_meia_largura_pct.map(
                lambda x: f"±{num(x, 2, lingua)}%"
            ),
            tr("Temperatura antes (°C)", "Temperature before °C"): [
                f"{num(a, 1, lingua)} – {num(b, 1, lingua)}"
                for a, b in zip(v.temperatura_antes_min_c, v.temperatura_antes_max_c, strict=True)
            ],
            tr("Processos com throttling", "Processes with throttling"): v.processos_com_throttling.astype(int),
            tr("Faltas de página maiores", "Major page faults"): v.faltas_de_pagina_maiores_total.astype(int),
        }
    )


def markdown(df: pd.DataFrame) -> str:  ## DataFrame de textos em tabela Markdown.
    cab = "| " + " | ".join(df.columns) + " |\n|" + "---|" * len(df.columns) + "\n"
    return cab + "\n".join("| " + " | ".join(str(v) for v in r) + " |" for r in df.values)


def png(
    df: pd.DataFrame, caminho: Path, grupo
) -> None:  ## Tabela em PNG: cabeçalho cinza, faixas alternadas por grupo.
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
        elif grupo[linha - 1] % 2:
            celula.set_facecolor("#F4F4F4")
    fig.savefig(caminho, dpi=200, bbox_inches="tight")
    plt.close(fig)


def faixa_da_taxa(
    ax, vertical: bool = False, rotulo: bool = True
) -> None:  ## O p99 da taxa por segundo na captura e a faixa em volta.
    texto = "p99 of the per-second rate in the capture (2,035 packets/s)" if rotulo else None
    if vertical:
        ax.axvspan(*FAIXA, color="#999999", alpha=0.18, lw=0)
        ax.axvline(TAXA, color="black", ls=":", lw=1.2, label=texto)
    else:
        ax.axhspan(*FAIXA, color="#999999", alpha=0.18, lw=0)
        ax.axhline(TAXA, color="black", ls=":", lw=1.2, label=texto)


def figura_por_lote(
    lat: pd.DataFrame, coluna: str, ylabel: str, arquivo: str, taxa: bool
) -> None:  ## Uma medida por lote: um painel por preditor, uma linha por modelo, mesmo eixo y.
    fig, paineis = plt.subplots(1, 2, figsize=(13, 5), sharey=True)
    for ax, p in zip(paineis, PREDITORES, strict=True):
        if taxa:
            faixa_da_taxa(ax)
        for m in MODELOS:
            g = lat[(lat.modelo == m) & (lat.preditor == p)]
            ax.plot(g.lote, g[coluna], color=COR[m], marker=MARCA[m], ms=6, lw=1.5, label=NOME[m])
        ax.set_xscale("log")
        ax.set_xticks(LOTES, [f"{b:,}" for b in LOTES])
        ax.minorticks_off()
        ax.set_xlabel("Packets per call (batch size B)")
        ax.set_yscale("log")
        ax.set_title(PREDITOR_EN[p])
        ax.grid(True, which="major", alpha=0.3)
    paineis[0].set_ylabel(ylabel)
    paineis[1].legend(fontsize=8, loc="best")
    fig.tight_layout()
    fig.savefig(FIGURAS / arquivo, dpi=200)
    plt.close(fig)


def figura_capacidade_por_modelo(
    cap: pd.DataFrame,
) -> None:  ## Capacidade com 1 pacote por pedido, Pipeline e direto lado a lado, contra 2.035.
    fig, ax = plt.subplots(figsize=(10, 5))
    x = np.arange(len(MODELOS))
    faixa_da_taxa(ax)
    for i, (p, cor) in enumerate((("pipeline", "#BBBBBB"), ("direto", "#0072B2"))):
        valores = cap[cap.preditor == p].set_index("modelo").capacidade_mediana_rps.reindex(MODELOS)
        barras = ax.bar(x + (i - 0.5) * 0.38, valores, 0.38, color=cor, edgecolor="black", label=PREDITOR_EN[p])
        ax.bar_label(barras, labels=[f"{v:,.0f}" for v in valores], fontsize=7.5, padding=2)
    ax.set_xticks(x, [NOME[m] for m in MODELOS], rotation=15)
    ax.set_yscale("log")
    ax.set_ylabel("Capacity (packets/s), one packet per request\nmedian of 3 processes")
    ax.grid(True, axis="y", which="major", alpha=0.3)
    ax.legend(fontsize=8, loc="upper right")
    fig.tight_layout()
    fig.savefig(FIGURAS / "capacidade-por-modelo-pipeline-contra-preditor-direto.png", dpi=200)
    plt.close(fig)


def figura_varredura() -> (
    None
):  ## A varredura de taxa: um painel por preditor (linhas) e por medida (colunas); um processo por curva.
    curva = pd.concat(
        [
            com_modelo(pd.read_csv(PIPELINE_LOTES / "capacidade_em_processo_curva.csv"), "pipeline"),
            diretos("capacidade_em_processo_curva.csv"),
        ]
    )
    fig, paineis = plt.subplots(2, 2, figsize=(13, 9), sharex=True)
    topo = curva.taxa_pedida_rps.max() * 1.3
    for linha, p in enumerate(PREDITORES):
        vazao, resposta = paineis[linha]
        for ax in (vazao, resposta):
            faixa_da_taxa(ax, vertical=True, rotulo=linha == 0)
        vazao.plot(
            [8, topo],
            [8, topo],
            color="gray",
            ls=(0, (1, 3)),
            lw=1,
            label="Throughput = offered rate" if linha == 0 else None,
        )
        for m in MODELOS:
            g = curva[(curva.modelo == m) & (curva.preditor == p)]
            for i, (_, proc) in enumerate(g.groupby("processo")):
                proc = proc.sort_values("taxa_pedida_rps")
                rotulo = NOME[m] if i == 0 and linha == 0 else None
                for ax, y in ((vazao, "vazao_rps"), (resposta, "resposta_p95_ms")):
                    ax.plot(
                        proc.taxa_pedida_rps,
                        proc[y],
                        color=COR[m],
                        marker=MARCA[m],
                        ms=3,
                        lw=0.8,
                        alpha=0.8,
                        label=rotulo,
                    )
        vazao.set_ylabel(f"{PREDITOR_EN[p]}\nAchieved throughput (packets/s)")
        resposta.set_ylabel("p95 response time (ms) = queue wait + service")
        for ax in (vazao, resposta):
            ax.set_xscale("log")
            ax.set_yscale("log")
            ax.grid(True, which="major", alpha=0.3)
    for ax in paineis[1]:
        ax.set_xlabel("Offered rate (packets/s, one packet per request)")
    paineis[0][0].legend(fontsize=7, loc="upper left")
    fig.tight_layout()
    fig.savefig(FIGURAS / "capacidade-em-processo-pipeline-contra-preditor-direto.png", dpi=200)
    plt.close(fig)


def main() -> None:  ## Copia os dados das rodadas do preditor direto, grava as tabelas e as figuras.
    DADOS.mkdir(exist_ok=True)
    FIGURAS.mkdir(exist_ok=True)
    for pasta, prefixo in DIRETO.items():
        for arquivo in sorted((DEVICE / pasta).glob("*_por_*.csv")) + sorted((DEVICE / pasta).glob("*_curva.csv")):
            shutil.copy(arquivo, DADOS / f"{prefixo}_{arquivo.name}")
    lat = latencias()
    cap = capacidades(lat)
    lat.to_csv(DADOS / "latencia_vazao_e_alarme_pipeline_e_direto.csv", index=False)
    cap.to_csv(DADOS / "capacidade_pipeline_e_direto.csv", index=False)
    duplas = lambda df: (df.modelo.cat.codes * 2 + df.preditor.cat.codes).to_numpy()  # noqa: E731
    por_modelo = lambda df: df.modelo.cat.codes.to_numpy()  # noqa: E731
    largas = np.arange(len(MODELOS) * len(PREDITORES)) // len(PREDITORES)
    diretas = lat[lat.preditor == "direto"]
    tabelas = [  ## (título, arquivo do PNG, função, dados, grupo das faixas)
        ("Latência por chamada, Pipeline contra preditor direto", "latencia-por-chamada-pipeline-contra-preditor-direto",
         tabela_latencia, lat, duplas(lat)),
        ("Vazão (pacotes/s) e razão sobre o p99 da taxa por segundo na captura (2.035)",
         "vazao-pipeline-contra-preditor-direto", tabela_vazao, lat, largas),
        ("Tempo até o alarme no pior caso, a 2.035 pacotes/s (ms)",
         "tempo-ate-o-alarme-pipeline-contra-preditor-direto", tabela_alarme, lat, largas),
        ("Capacidade em processo, um pacote por pedido", "capacidade-pipeline-contra-preditor-direto",
         tabela_capacidade, cap, por_modelo(cap)),
        ("Precisão do IC e condições das rodadas do preditor direto (26/11)",
         "precisao-e-condicoes-do-preditor-direto", tabela_condicoes, lat, por_modelo(diretas)),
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
    figura_por_lote(
        lat, "media_us", "Mean latency per call (µs)", "latencia-por-chamada-pipeline-contra-preditor-direto.png", False
    )
    figura_por_lote(
        lat,
        "vazao_pps",
        "Throughput (packets/s) = B / mean latency per call",
        "vazao-pipeline-contra-preditor-direto.png",
        True,
    )
    figura_capacidade_por_modelo(cap)
    figura_varredura()


if __name__ == "__main__":
    main()
