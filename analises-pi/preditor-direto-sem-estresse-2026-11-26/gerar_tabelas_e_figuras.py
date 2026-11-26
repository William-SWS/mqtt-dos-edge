## Preditor direto (árvore de decisão e LDA sem o scikit-learn na chamada) contra o Pipeline, no rasp, sem estresse:
## tabelas em Markdown e em PNG e figuras (texto em inglês). Preditor direto: rodada de 2026-11-26
## (`outputs/paper_protocol/device/preditor_direto_sem_estresse/`). Pipeline: B = 1 da rodada final de 15/11 e os
## outros lotes e a capacidade da rodada de 24/11. Grava `dados/`, `tabelas.md` e `figuras/`. Uso:
## uv run python analises-pi/preditor-direto-sem-estresse-2026-11-26/gerar_tabelas_e_figuras.py

import shutil
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

AQUI = Path(__file__).parent
RAIZ = AQUI.parents[1]
DIRETO = RAIZ / "outputs/paper_protocol/device/preditor_direto_sem_estresse"
LOTES_PIPELINE = RAIZ / "analises-pi/lotes-e-capacidade-sem-estresse-2026-11-24/dados"
UM_PACOTE_PIPELINE = RAIZ / "analises-pi/rodada-final-sem-estresse-2026-11-15/dados"
DADOS, FIGURAS = AQUI / "dados", AQUI / "figuras"
TAXA, FAIXA = (
    2035.0,
    (1611.0, 2761.0),
)  ## pacotes/s: p99 da taxa por segundo na captura e a faixa (decisões 92 e 103)
LOTES = (1, 32, 1024, 18925)
MODELOS = ("DecisionTree", "LDA")
PREDITORES = ("pipeline", "direto")
NOME = {"DecisionTree": "Decision tree", "LDA": "LDA"}
PREDITOR_EN = {"pipeline": "scikit-learn Pipeline", "direto": "Direct predictor"}
COR = {"DecisionTree": "#E69F00", "LDA": "#0072B2"}
LINHA = {"pipeline": "--", "direto": "-"}
MARCA = {"pipeline": "o", "direto": "s"}
COPIAR = (
    "lotes_sem_carga_por_condicao.csv",
    "lotes_sem_carga_por_processo.csv",
    "capacidade_em_processo_por_configuracao.csv",
    "capacidade_em_processo_curva.csv",
)
CABECALHO = """# Tabelas: preditor direto contra o Pipeline, sem estresse (rasp)

Geradas por `gerar_tabelas_e_figuras.py`. Cada tabela também está em PNG (texto em inglês) em `figuras/`. B = pacotes
por chamada. **Preditor direto:** rodada de 2026-11-26 (6 processos por lote, 3 por capacidade). **Pipeline:** B = 1 da
rodada final de 15/11 e os outros lotes e a capacidade da rodada de 24/11 (outras sessões). IC95% por bootstrap de dois
níveis (processos e blocos de 29 chamadas). As predições do preditor direto são idênticas às do Pipeline nas 18.925
linhas do teste, conferidas no início de cada processo. Definições no `README.md`.
"""


def num(
    v: float, casas: int, lingua: str
) -> str:  ## Número com milhar e decimais; em pt, ponto e vírgula trocados.
    texto = f"{v:,.{casas}f}"
    return texto.translate(str.maketrans(",.", ".,")) if lingua == "pt" else texto


def com_modelo(
    df: pd.DataFrame, preditor: str
) -> pd.DataFrame:  ## Nome curto do modelo e o preditor; só árvore e LDA.
    df = df.assign(modelo=df.configuracao.str.removeprefix("LowVariance-"), preditor=preditor)
    return df[df.modelo.isin(MODELOS)]


def latencias() -> (
    pd.DataFrame
):  ## Uma linha por modelo, lote e preditor, com vazão e tempo até o alarme.
    pipeline = pd.concat(
        [
            pd.read_csv(UM_PACOTE_PIPELINE / "latencia_em_processo_por_configuracao.csv").assign(
                lote=1
            ),
            pd.read_csv(LOTES_PIPELINE / "lotes_sem_carga_por_condicao.csv"),
        ]
    )
    df = pd.concat(
        [
            com_modelo(pipeline, "pipeline"),
            com_modelo(pd.read_csv(DIRETO / "lotes_sem_carga_por_condicao.csv"), "direto"),
        ],
        ignore_index=True,
    )
    df["vazao_pps"] = df.lote / df.media_us * 1e6
    df["vazao_ic95_inferior_pps"] = df.lote / df.media_ic95_superior_us * 1e6
    df["vazao_ic95_superior_pps"] = df.lote / df.media_ic95_inferior_us * 1e6
    df["custo_por_pacote_us"] = df.media_us / df.lote
    df["sustenta_2035"] = df.vazao_pps > TAXA
    cruza = (df.vazao_ic95_inferior_pps < TAXA) & (TAXA < df.vazao_ic95_superior_pps)
    assert not cruza.any(), "IC da vazão cruza 2.035 pacotes/s"
    alarme = (df.lote / TAXA + df.p95_us / 1e6) * 1e3
    df["tempo_ate_o_alarme_pior_caso_ms"] = alarme.where(df.sustenta_2035)
    pipe = df[df.preditor == "pipeline"].set_index(["modelo", "lote"]).media_us
    df["pipeline_sobre_direto"] = [
        pipe[(m, b)] / v if p == "direto" else 1.0
        for m, b, p, v in zip(df.modelo, df.lote, df.preditor, df.media_us, strict=True)
    ]
    assert len(df) == len(MODELOS) * len(LOTES) * len(PREDITORES)
    df["modelo"] = pd.Categorical(df.modelo, MODELOS, ordered=True)
    df["preditor"] = pd.Categorical(df.preditor, PREDITORES, ordered=True)
    return df.sort_values(["modelo", "preditor", "lote"]).reset_index(drop=True)


def capacidades(
    lat: pd.DataFrame,
) -> (
    pd.DataFrame
):  ## A capacidade medida de cada preditor, ao lado de 1 ÷ latência média com 1 pacote.
    cap = pd.concat(
        [
            com_modelo(
                pd.read_csv(LOTES_PIPELINE / "capacidade_em_processo_por_configuracao.csv"),
                "pipeline",
            ),
            com_modelo(
                pd.read_csv(DIRETO / "capacidade_em_processo_por_configuracao.csv"), "direto"
            ),
        ],
        ignore_index=True,
    )
    um = lat[lat.lote == 1].set_index(["modelo", "preditor"]).media_us
    cap["um_sobre_latencia_media_rps"] = [
        1e6 / um[(m, p)] for m, p in zip(cap.modelo, cap.preditor, strict=True)
    ]
    cap["diferenca_pct"] = 100 * (cap.capacidade_mediana_rps / cap.um_sobre_latencia_media_rps - 1)
    cap["modelo"] = pd.Categorical(cap.modelo, MODELOS, ordered=True)
    cap["preditor"] = pd.Categorical(cap.preditor, PREDITORES, ordered=True)
    return cap.sort_values(["modelo", "preditor"]).reset_index(drop=True)


def t(lingua: str):  ## Escolhe o texto em pt ou en.
    return (lambda pt, en: pt) if lingua == "pt" else (lambda pt, en: en)


def rotulos(
    df: pd.DataFrame, lingua: str
) -> dict:  ## As colunas de modelo e preditor no idioma pedido.
    tr = t(lingua)
    return {
        tr("Modelo", "Model"): df.modelo.astype(str) if lingua == "pt" else df.modelo.map(NOME),
        tr("Preditor", "Predictor"): df.preditor.astype(str).map(
            {"pipeline": "Pipeline", "direto": "direto"} if lingua == "pt" else PREDITOR_EN
        ),
    }


def ic(v, lo, hi, casas, lingua) -> str:  ## "valor [inf; sup]".
    return f"{num(v, casas, lingua)} [{num(lo, casas, lingua)}; {num(hi, casas, lingua)}]"


def tabela_latencia(lat: pd.DataFrame, lingua: str) -> pd.DataFrame:
    tr = t(lingua)
    casas = [1 if v < 1000 else 0 for v in lat.media_us]
    return pd.DataFrame(
        {
            **rotulos(lat, lingua),
            tr("Pacotes por chamada", "Packets per call"): lat.lote.map(
                lambda b: num(b, 0, lingua)
            ),
            tr("Média (µs) [IC95%]", "Mean µs [95% CI]"): [
                ic(r.media_us, r.media_ic95_inferior_us, r.media_ic95_superior_us, c, lingua)
                for r, c in zip(lat.itertuples(), casas, strict=True)
            ],
            tr("p95 (µs) [IC95%]", "p95 µs [95% CI]"): [
                ic(r.p95_us, r.p95_ic95_inferior_us, r.p95_ic95_superior_us, c, lingua)
                for r, c in zip(lat.itertuples(), casas, strict=True)
            ],
            tr("Pipeline ÷ direto (média)", "Pipeline ÷ direct (mean)"): [
                "—" if p == "pipeline" else f"{num(v, 2, lingua)}×"
                for p, v in zip(lat.preditor, lat.pipeline_sobre_direto, strict=True)
            ],
        }
    )


def larga(
    lat: pd.DataFrame, coluna: str, formato, lingua: str
) -> pd.DataFrame:  ## Modelo e preditor nas linhas, lote nas colunas.
    linhas = lat.pivot_table(
        index=["modelo", "preditor"], columns="lote", values=coluna, observed=True, dropna=False
    )
    base = linhas.index.to_frame(index=False)
    saida = pd.DataFrame(rotulos(base, lingua))
    for b in LOTES:
        saida[f"B = {num(b, 0, lingua)}"] = [formato(v) for v in linhas[b]]
    return saida


def tabela_vazao(lat, lingua):
    return larga(
        lat, "vazao_pps", lambda v: f"{num(v, 0, lingua)} ({num(v / TAXA, 2, lingua)}×)", lingua
    )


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
            tr(
                "Capacidade (pacotes/s), mediana", "Capacity (packets/s), median"
            ): cap.capacidade_mediana_rps.map(lambda v: num(v, 0, lingua)),
            tr("Mínima – máxima", "Min – max"): [
                f"{num(a, 0, lingua)} – {num(b, 0, lingua)}"
                for a, b in zip(cap.capacidade_minima_rps, cap.capacidade_maxima_rps, strict=True)
            ],
            tr(
                "1 ÷ latência média com 1 pacote", "1 / mean latency, 1 packet"
            ): cap.um_sobre_latencia_media_rps.map(lambda v: num(v, 0, lingua)),
            tr("Diferença", "Difference"): cap.diferenca_pct.map(
                lambda v: f"{num(v, 1, lingua)}%"
            ),
            tr("Capacidade ÷ 2.035", "Capacity ÷ 2,035"): cap.capacidade_sobre_meta.map(
                lambda v: f"{num(v, 2, lingua)}×"
            ),
        }
    )


def tabela_condicoes(
    lat: pd.DataFrame, lingua: str
) -> pd.DataFrame:  ## Só a rodada do preditor direto: precisão do IC e sensores.
    tr = t(lingua)
    v = lat[lat.preditor == "direto"]
    sim, nao = tr("sim", "yes"), tr("não", "no")
    return pd.DataFrame(
        {
            tr("Modelo", "Model"): v.modelo.astype(str) if lingua == "pt" else v.modelo.map(NOME),
            tr("Pacotes por chamada", "Packets per call"): v.lote.map(lambda b: num(b, 0, lingua)),
            tr("Processos × chamadas", "Processes × calls"): [
                f"{p} × {num(c, 0, lingua)}"
                for p, c in zip(v.processos, v.chamadas_por_processo, strict=True)
            ],
            tr("Meia-largura do p95", "p95 CI half-width"): v.p95_meia_largura_pct.map(
                lambda x: f"±{num(x, 2, lingua)}%"
            ),
            tr("p95 dentro de 1%", "p95 within 1%"): v.p95_dentro_do_limite.map(
                {True: sim, False: nao}
            ),
            tr("Meia-largura da média", "Mean CI half-width"): v.media_meia_largura_pct.map(
                lambda x: f"±{num(x, 2, lingua)}%"
            ),
            tr("Temperatura antes (°C)", "Temperature before °C"): [
                f"{num(a, 1, lingua)} – {num(b, 1, lingua)}"
                for a, b in zip(v.temperatura_antes_min_c, v.temperatura_antes_max_c, strict=True)
            ],
            tr(
                "Processos com throttling", "Processes with throttling"
            ): v.processos_com_throttling.astype(int),
            tr(
                "Faltas de página maiores", "Major page faults"
            ): v.faltas_de_pagina_maiores_total.astype(int),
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
    ax, vertical: bool = False
) -> None:  ## O p99 da taxa por segundo na captura e a faixa em volta.
    rotulo = "p99 of the per-second rate in the capture (2,035 packets/s)"
    if vertical:
        ax.axvspan(*FAIXA, color="#999999", alpha=0.18, lw=0)
        ax.axvline(TAXA, color="black", ls=":", lw=1.2, label=rotulo)
    else:
        ax.axhspan(*FAIXA, color="#999999", alpha=0.18, lw=0)
        ax.axhline(TAXA, color="black", ls=":", lw=1.2, label=rotulo)


def eixo_dos_lotes(ax) -> None:  ## Eixo x em log com os quatro lotes medidos.
    ax.set_xscale("log")
    ax.set_xticks(LOTES, [f"{b:,}" for b in LOTES])
    ax.minorticks_off()
    ax.set_xlabel("Packets per call (batch size B)")


def figura_por_lote(
    lat: pd.DataFrame, coluna: str, ylabel: str, arquivo: str, taxa: bool
) -> None:  ## Uma medida por lote: uma linha por modelo e preditor.
    fig, ax = plt.subplots(figsize=(8, 5))
    if taxa:
        faixa_da_taxa(ax)
    for m in MODELOS:
        for p in PREDITORES:
            g = lat[(lat.modelo == m) & (lat.preditor == p)]
            ax.plot(
                g.lote, g[coluna], color=COR[m], ls=LINHA[p], marker=MARCA[p], ms=6, lw=1.5,
                label=f"{NOME[m]}, {PREDITOR_EN[p]}",
            )  # fmt: skip
    eixo_dos_lotes(ax)
    ax.set_yscale("log")
    ax.set_ylabel(ylabel)
    ax.grid(True, which="major", alpha=0.3)
    ax.legend(fontsize=8, loc="best")
    fig.tight_layout()
    fig.savefig(FIGURAS / arquivo, dpi=200)
    plt.close(fig)


def figura_capacidade() -> (
    None
):  ## A varredura de taxa dos dois preditores: vazão obtida e p95 do tempo de resposta, um pacote por pedido.
    curva = pd.concat(
        [
            com_modelo(
                pd.read_csv(LOTES_PIPELINE / "capacidade_em_processo_curva.csv"), "pipeline"
            ),
            com_modelo(pd.read_csv(DIRETO / "capacidade_em_processo_curva.csv"), "direto"),
        ]
    )
    fig, (esq, dir_) = plt.subplots(1, 2, figsize=(12, 4.8))
    for ax in (esq, dir_):
        faixa_da_taxa(ax, vertical=True)
    topo = curva.taxa_pedida_rps.max() * 1.3
    esq.plot(
        [8, topo], [8, topo], color="gray", ls=(0, (1, 3)), lw=1, label="Throughput = offered rate"
    )
    for m in MODELOS:
        for p in PREDITORES:
            g = curva[(curva.modelo == m) & (curva.preditor == p)]
            for i, (_, proc) in enumerate(g.groupby("processo")):
                proc = proc.sort_values("taxa_pedida_rps")
                rotulo = f"{NOME[m]}, {PREDITOR_EN[p]}" if i == 0 else None
                for ax, y in ((esq, "vazao_rps"), (dir_, "resposta_p95_ms")):
                    ax.plot(
                        proc.taxa_pedida_rps, proc[y], color=COR[m], ls=LINHA[p], marker=MARCA[p],
                        ms=3.5, lw=0.9, alpha=0.8, label=rotulo,
                    )  # fmt: skip
    for ax in (esq, dir_):
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlabel("Offered rate (packets/s, one packet per request)")
        ax.grid(True, which="major", alpha=0.3)
    esq.set_ylabel("Achieved throughput (packets/s)")
    dir_.set_ylabel("p95 response time (ms) = queue wait + service")
    esq.legend(fontsize=7.5, loc="upper left")
    fig.tight_layout()
    fig.savefig(FIGURAS / "capacidade-em-processo-pipeline-contra-preditor-direto.png", dpi=200)
    plt.close(fig)


def main() -> None:  ## Copia os dados do preditor direto, grava as tabelas e as figuras.
    DADOS.mkdir(exist_ok=True)
    FIGURAS.mkdir(exist_ok=True)
    for nome in COPIAR:
        shutil.copy(DIRETO / nome, DADOS / f"preditor_direto_{nome}")
    lat = latencias()
    cap = capacidades(lat)
    lat.to_csv(DADOS / "latencia_vazao_e_alarme_pipeline_e_direto.csv", index=False)
    cap.to_csv(DADOS / "capacidade_pipeline_e_direto.csv", index=False)
    duplas = lambda df: (df.modelo.cat.codes * 2 + df.preditor.cat.codes).to_numpy()  # noqa: E731
    linhas_largas = pd.DataFrame(
        [(m, p) for m in MODELOS for p in PREDITORES], columns=["modelo", "preditor"]
    ).pipe(
        lambda d: d.assign(
            modelo=pd.Categorical(d.modelo, MODELOS),
            preditor=pd.Categorical(d.preditor, PREDITORES),
        )
    )
    tabelas = [  ## (título, arquivo do PNG, função, dados, grupo das faixas)
        ("Latência por chamada, Pipeline contra preditor direto", "latencia-por-chamada-pipeline-contra-preditor-direto",
         tabela_latencia, lat, duplas(lat)),
        ("Vazão (pacotes/s) e razão sobre o p99 da taxa por segundo na captura (2.035)",
         "vazao-pipeline-contra-preditor-direto", tabela_vazao, lat, duplas(linhas_largas)),
        ("Tempo até o alarme no pior caso, a 2.035 pacotes/s (ms)",
         "tempo-ate-o-alarme-pipeline-contra-preditor-direto", tabela_alarme, lat, duplas(linhas_largas)),
        ("Capacidade em processo, um pacote por pedido", "capacidade-pipeline-contra-preditor-direto",
         tabela_capacidade, cap, duplas(cap)),
        ("Precisão do IC e condições da rodada do preditor direto (26/11)",
         "precisao-e-condicoes-do-preditor-direto", tabela_condicoes, lat,
         lat[lat.preditor == "direto"].modelo.cat.codes.to_numpy()),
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
        lat,
        "media_us",
        "Mean latency per call (µs)",
        "latencia-por-chamada-pipeline-contra-preditor-direto.png",
        False,
    )
    figura_por_lote(
        lat, "vazao_pps", "Throughput (packets/s) = B / mean latency per call",
        "vazao-pipeline-contra-preditor-direto.png", True,
    )  # fmt: skip
    figura_capacidade()


if __name__ == "__main__":
    main()
