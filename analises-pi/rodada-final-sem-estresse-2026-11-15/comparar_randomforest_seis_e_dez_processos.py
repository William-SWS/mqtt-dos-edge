## RandomForest em processo: o IC95% do p95 com os 6 processos do plano e com os 10 da decisão 189, pelo mesmo
## bootstrap da rodada (dois níveis, blocos de 29 chamadas, 2.000 reamostragens, semente fixa). Mostra quanto os 4
## processos extras, coletados depois de ver o dado, mudaram a estimativa. Grava
## `dados/randomforest_seis_contra_dez_processos.csv`, `randomforest_seis_contra_dez_processos.md` e o PNG em
## `figuras/`. Uso:
## uv run python analises-pi/rodada-final-sem-estresse-2026-11-15/comparar_randomforest_seis_e_dez_processos.py

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from edge_bench.isolated_round import IN_PROCESS, by_process
from edge_bench.validation import interval_report

AQUI = Path(__file__).parent
BRUTOS = AQUI.parents[1] / "outputs/paper_protocol/device/rodada_final_sem_estresse"
CONFIG, BLOCO = "LowVariance-RandomForest", 29


def linhas() -> pd.DataFrame:  ## Uma linha para R = 6 (processos 01 a 06) e outra para R = 10.
    duracoes = [
        c["durations_us"][0] for cfg, _, c in by_process(BRUTOS, IN_PROCESS) if cfg == CONFIG
    ]
    assert len(duracoes) == 10
    saida = []
    for r in (6, 10):
        rel = interval_report(np.vstack(duracoes[:r]), BLOCO)
        saida.append(
            {
                "processos": r,
                "p95_us": rel["estimativa"]["p95"],
                "p95_ic95_inferior_us": rel["inf"]["p95"],
                "p95_ic95_superior_us": rel["sup"]["p95"],
                "p95_meia_largura_pct": rel["meia_largura_pct"]["p95"],
                "media_us": rel["estimativa"]["media"],
                "media_meia_largura_pct": rel["meia_largura_pct"]["media"],
            }
        )
    df = pd.DataFrame(saida)
    df["p95_diferenca_contra_seis_processos_pct"] = 100 * (df.p95_us / df.p95_us.iloc[0] - 1)
    return df


def br(v: float, casas: int) -> str:  ## Número em pt-BR.
    return f"{v:,.{casas}f}".translate(str.maketrans(",.", ".,"))


def main() -> None:  ## Grava o CSV, a tabela em Markdown e em PNG.
    df = linhas()
    df.to_csv(AQUI / "dados/randomforest_seis_contra_dez_processos.csv", index=False)
    pt = pd.DataFrame(
        {
            "Processos": df.processos,
            "p95 (µs) [IC95%]": [
                f"{br(r.p95_us, 1)} [{br(r.p95_ic95_inferior_us, 1)}; {br(r.p95_ic95_superior_us, 1)}]"
                for r in df.itertuples()
            ],
            "Meia-largura do p95": df.p95_meia_largura_pct.map(lambda v: f"±{br(v, 2)}%"),
            "Média (µs)": df.media_us.map(lambda v: br(v, 1)),
            "p95 contra R = 6": df.p95_diferenca_contra_seis_processos_pct.map(
                lambda v: f"{br(v, 2)}%"
            ),
        }
    )
    cab = "| " + " | ".join(pt.columns) + " |\n|" + "---|" * len(pt.columns) + "\n"
    corpo = "\n".join("| " + " | ".join(map(str, r)) + " |" for r in pt.values)
    (AQUI / "randomforest_seis_contra_dez_processos.md").write_text(
        "# RandomForest em processo: 6 contra 10 processos\n\n"
        "Gerada por `comparar_randomforest_seis_e_dez_processos.py`. Mesmo bootstrap da rodada (dois níveis, blocos de "
        "29 chamadas, 2.000 reamostragens; no p95, a união com o IC-t dos p95 por processo). R = 6 são os processos 01 "
        "a 06 do plano; R = 10 soma os 07 a 10, coletados pela decisão 189 depois de ver a meia-largura de 1,14%.\n\n"
        "![RandomForest: 6 contra 10 processos](figuras/tabela-randomforest-seis-contra-dez-processos.png)\n\n"
        + cab
        + corpo
        + "\n"
    )
    en = pd.DataFrame(
        {
            "Processes": df.processos,
            "p95 µs [95% CI]": [
                f"{r.p95_us:,.1f} [{r.p95_ic95_inferior_us:,.1f}; {r.p95_ic95_superior_us:,.1f}]"
                for r in df.itertuples()
            ],
            "p95 CI half-width": df.p95_meia_largura_pct.map(lambda v: f"±{v:.2f}%"),
            "Mean µs": df.media_us.map(lambda v: f"{v:,.1f}"),
            "p95 vs R = 6": df.p95_diferenca_contra_seis_processos_pct.map(lambda v: f"{v:+.2f}%"),
        }
    )
    fig, ax = plt.subplots(figsize=(6, 0.32 * 3.6))
    ax.axis("off")
    t = ax.table(cellText=en.values, colLabels=list(en.columns), loc="center", cellLoc="center")
    t.auto_set_font_size(False)
    t.set_fontsize(10)
    t.auto_set_column_width(list(range(len(en.columns))))
    for (linha, _), celula in t.get_celld().items():
        celula.set_height(1 / 3.6 * (1.6 if linha == 0 else 1))
        if linha == 0:
            celula.set_facecolor("#E6E6E6")
            celula.set_text_props(fontweight="bold")
    fig.savefig(
        AQUI / "figuras/tabela-randomforest-seis-contra-dez-processos.png",
        dpi=200,
        bbox_inches="tight",
    )
    plt.close(fig)


if __name__ == "__main__":
    main()
