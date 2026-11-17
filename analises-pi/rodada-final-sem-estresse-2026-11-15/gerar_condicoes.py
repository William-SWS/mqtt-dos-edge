## Condições da rodada final: temperatura de cada processo (antes, depois e, na memória, durante as chamadas) e pico de memória.
## Grava `dados/condicoes_por_processo.csv`, `dados/condicoes_por_modelo.csv`, `condicoes.md` e a figura 2.
## Uso: uv run python analises-pi/rodada-final-sem-estresse-2026-11-15/gerar_condicoes.py

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from edge_bench.isolated_round import HTTP, IN_PROCESS, MEMORY, NULL, by_process
from edge_bench.validation import read_samples, sibling

AQUI = Path(__file__).parent
RAIZ = AQUI.parents[1]
BRUTOS = RAIZ / "outputs/paper_protocol/device/rodada_final_sem_estresse"
DADOS, FIGURAS = AQUI / "dados", AQUI / "figuras"
MODELOS = ("DecisionTree", "LDA", "GradientBoosting", "GaussianNB", "QDA", "SVM", "RandomForest")
PARTES = {  ## parte → (nome em pt, nome em inglês, cor Okabe-Ito)
    IN_PROCESS: ("latência em processo", "In-process latency", "#0072B2"),
    HTTP: ("latência via HTTP em loopback", "HTTP-over-loopback latency", "#E69F00"),
    MEMORY: ("memória", "Memory", "#009E73"),
}
NOME_EM_INGLES = {
    "DecisionTree": "Decision tree",
    "LDA": "LDA",
    "GradientBoosting": "Gradient boosting",
    "GaussianNB": "Gaussian naive Bayes",
    "QDA": "QDA",
    "SVM": "SVM",
    "RandomForest": "Random forest",
    NULL: "Null model",
}
PRETO, CINZA = "#000000", "#999999"


def por_processo():  ## Uma linha por processo das três partes; na memória, a temperatura amostrada dentro da janela das chamadas.
    memoria = pd.read_csv(DADOS / "memoria_por_processo.csv").set_index(
        ["configuracao", "processo"]
    )
    linhas = []
    for parte in PARTES:
        for config, processo, cell in by_process(BRUTOS, parte):
            linha = {
                "parte": parte,
                "modelo": config.split("-", 1)[1] if config != NULL else NULL,
                "processo": processo,
                "temperatura_antes_c": cell["before"]["temp_c"],
                "temperatura_depois_c": cell["after"]["temp_c"],
                "throttled_depois": cell["after"]["throttled"],
                "segundos": cell["seconds"],
            }
            if parte == MEMORY:
                r = cell["result"]
                amostras = read_samples(
                    sibling(
                        BRUTOS / MEMORY / f"{MEMORY}__{config}__{processo}", ".resources.ndjson"
                    )
                )
                durante = [
                    s["temp_c"]
                    for s in amostras
                    if r["t0_ns"] <= s["t_ns"] <= r["t1_ns"] and s["temp_c"] is not None
                ]
                m = memoria.loc[(config, processo)]
                linha |= {
                    "temperatura_durante_min_c": min(durante),
                    "temperatura_durante_max_c": max(durante),
                    "amostras_de_temperatura_durante": len(durante),
                    "pico_contador_mib": m["pico_contador_mib"],
                    "delta_pico_mib": m["delta_pico_mib"],
                }
            linhas.append(linha)
    tabela = pd.DataFrame(linhas)
    tabela["subida_c"] = tabela["temperatura_depois_c"] - tabela["temperatura_antes_c"]
    return tabela


def por_modelo(processos):  ## Mínimo, mediana e máximo por parte e modelo.
    colunas = {
        "temperatura_antes_c": ["min", "median", "max"],
        "temperatura_depois_c": ["min", "median", "max"],
        "subida_c": ["min", "median", "max"],
        "temperatura_durante_min_c": ["min"],
        "temperatura_durante_max_c": ["max"],
        "pico_contador_mib": ["min", "median", "max"],
        "delta_pico_mib": ["median"],
    }
    ordem = {m: i for i, m in enumerate((*MODELOS, NULL))}
    processos = processos.sort_values(["parte", "modelo"], key=lambda c: c.map(ordem).fillna(c))
    tabela = processos.groupby(["parte", "modelo"], sort=False).agg(colunas)
    tabela.columns = [f"{c}_{a.replace('median', 'mediana')}" for c, a in tabela.columns]
    tabela.insert(0, "processos", processos.groupby(["parte", "modelo"], sort=False).size())
    tabela["throttled_sempre_0x0"] = processos.groupby(["parte", "modelo"], sort=False)[
        "throttled_depois"
    ].apply(lambda t: bool((t == "0x0").all()))
    return tabela.reset_index()


def figura(
    processos, modelos
):  ## (a) temperatura de cada processo, por parte e modelo; (b) pico do contador de cada processo.
    ordem = [m for m in (*MODELOS, NULL) if m in set(processos["modelo"])]
    fig, (ax_t, ax_p) = plt.subplots(
        1, 2, figsize=(14, 6.5), gridspec_kw={"width_ratios": [1.6, 1]}, sharey=True
    )
    for k, (parte, (_, rotulo, cor)) in enumerate(PARTES.items()):
        dados = processos[processos["parte"] == parte]
        for i, m in enumerate(ordem):
            linhas = dados[dados["modelo"] == m]
            if linhas.empty:
                continue
            y = i + (k - 1) * 0.25
            baixo = linhas[["temperatura_antes_c", "temperatura_depois_c"]].min().min()
            alto = linhas[["temperatura_antes_c", "temperatura_depois_c"]].max().max()
            if parte == MEMORY:
                baixo = min(baixo, linhas["temperatura_durante_min_c"].min())
                alto = max(alto, linhas["temperatura_durante_max_c"].max())
            ax_t.plot([baixo, alto], [y, y], color=cor, linewidth=2.5, solid_capstyle="butt")
            ax_t.text(alto + 0.3, y, f"{baixo:.1f}–{alto:.1f} °C", va="center", fontsize=7)
        ax_t.plot([], [], color=cor, linewidth=2.5, label=rotulo)
    ax_t.set_xlabel("Board temperature across all processes, min to max (°C)")
    ax_t.legend(loc="lower left", fontsize=8)
    ax_t.grid(axis="x", alpha=0.3)
    ax_t.set_xlim(right=ax_t.get_xlim()[1] + 2)
    memoria = modelos[modelos["parte"] == MEMORY].set_index("modelo")
    for i, m in enumerate(ordem):
        r = memoria.loc[m]
        ax_p.barh(i, r["pico_contador_mib_mediana"], color="#009E73", height=0.5)
        ax_p.plot(
            [r["pico_contador_mib_min"], r["pico_contador_mib_max"]], [i, i], color=PRETO, lw=1
        )
        ax_p.text(
            r["pico_contador_mib_max"] + 0.3,
            i,
            f"{r['pico_contador_mib_mediana']:.2f} MiB (Δ {r['delta_pico_mib_mediana']:+.2f} MiB)",
            va="center",
            fontsize=7,
        )
    ax_p.set_xlim(75, 99)
    ax_p.set_xlabel(
        "Peak memory of the process, kernel counter (MiB);\nmedian, min–max and Δ vs null"
    )
    ax_p.grid(axis="x", alpha=0.3)
    ax_t.set_yticks(range(len(ordem)), [NOME_EM_INGLES[m] for m in ordem])
    ax_t.invert_yaxis()
    for ax, letra in ((ax_t, "(a)"), (ax_p, "(b)")):
        ax.text(-0.02, 1.02, letra, transform=ax.transAxes, fontsize=10, fontweight="bold")
    fig.tight_layout()
    fig.savefig(FIGURAS / "2-temperatura-e-pico-de-memoria.png", dpi=300)
    plt.close(fig)


def markdown(modelos):  ## `condicoes.md` com a tabela por parte e modelo.
    linhas = ["# Condições da rodada final: temperatura e pico de memória", ""]
    for parte, (nome, _, _) in PARTES.items():
        t = modelos[modelos["parte"] == parte]
        linhas += [f"## {nome[0].upper()}{nome[1:]}", ""]
        cabecalho = "| Modelo | Processos | Antes (°C) mín / med / máx | Depois (°C) mín / med / máx | Subida (°C) mín / med / máx |"
        if parte == MEMORY:
            cabecalho += " Durante as chamadas (°C) | Pico (MiB) mín / med / máx | Δpico (MiB) |"
        linhas += [cabecalho, "|" + "---|" * (cabecalho.count("|") - 1)]
        for r in t.itertuples():
            linha = (
                f"| {r.modelo} | {r.processos} "
                f"| {r.temperatura_antes_c_min:.1f} / {r.temperatura_antes_c_mediana:.1f} / {r.temperatura_antes_c_max:.1f} "
                f"| {r.temperatura_depois_c_min:.1f} / {r.temperatura_depois_c_mediana:.1f} / {r.temperatura_depois_c_max:.1f} "
                f"| {r.subida_c_min:+.1f} / {r.subida_c_mediana:+.1f} / {r.subida_c_max:+.1f} |"
            )
            if parte == MEMORY:
                linha += (
                    f" {r.temperatura_durante_min_c_min:.1f} a {r.temperatura_durante_max_c_max:.1f} "
                    f"| {r.pico_contador_mib_min:.2f} / {r.pico_contador_mib_mediana:.2f} / {r.pico_contador_mib_max:.2f} "
                    f"| {r.delta_pico_mib_mediana:+.2f} |"
                )
            linhas.append(linha.replace(".", ",").replace("-0,0 ", "+0,0 "))  ## decimal em pt-BR
        linhas.append("")
    linhas.append(
        "`throttled` ficou `0x0` em todos os processos."
        if modelos["throttled_sempre_0x0"].all()
        else "Há processo com `throttled` diferente de `0x0`: ver `dados/condicoes_por_processo.csv`."
    )
    (AQUI / "condicoes.md").write_text("\n".join(linhas) + "\n", encoding="utf-8")


def main():
    processos = por_processo()
    modelos = por_modelo(processos)
    processos.to_csv(DADOS / "condicoes_por_processo.csv", index=False, float_format="%.6f")
    modelos.to_csv(DADOS / "condicoes_por_modelo.csv", index=False, float_format="%.6f")
    figura(processos, modelos)
    markdown(modelos)


if __name__ == "__main__":
    main()
