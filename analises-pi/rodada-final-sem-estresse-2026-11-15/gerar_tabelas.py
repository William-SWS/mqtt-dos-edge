## Lê os CSVs da análise da rodada final sem estresse e grava `dados/`, `tabelas.md` e a figura da tabela de resultados.
## Uso: uv run python analises-pi/rodada-final-sem-estresse-2026-11-15/gerar_tabelas.py

import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

AQUI = Path(__file__).parent
RAIZ = AQUI.parents[1]
BRUTOS = RAIZ / "outputs/paper_protocol/device/rodada_final_sem_estresse"
DADOS, FIGURAS = AQUI / "dados", AQUI / "figuras"
PARTES = ("latencia_em_processo", "latencia_http_loopback", "memoria")
NOME_EM_INGLES = {
    "DecisionTree": "Decision tree",
    "LDA": "LDA",
    "GradientBoosting": "Gradient boosting",
    "GaussianNB": "Gaussian naive Bayes",
    "QDA": "QDA",
    "SVM": "SVM",
    "RandomForest": "Random forest",
}

## Paleta Okabe-Ito.
AZUL, CELESTE, PRETO = "#0072B2", "#56B4E9", "#000000"


def ler(  ## Lê um CSV como lista de dicionários.
    caminho: Path,
) -> list[dict]:
    with caminho.open(encoding="utf-8") as f:
        return list(csv.DictReader(f))


def gravar(  ## Grava as linhas num CSV com o cabeçalho da primeira.
    caminho: Path, linhas: list[dict]
) -> None:
    with caminho.open("w", newline="", encoding="utf-8") as f:
        escritor = csv.DictWriter(f, fieldnames=list(linhas[0]))
        escritor.writeheader()
        escritor.writerows(linhas)


def arredondado(  ## A linha com os números fracionários em 6 casas decimais e o resto como veio.
    linha: dict,
) -> dict:
    def um(valor: str) -> str:
        try:
            return valor if valor.lstrip("-").isdigit() else f"{float(valor):.6f}"
        except ValueError:
            return valor

    return {chave: um(valor) for chave, valor in linha.items()}


def por_modelo(  ## Uma linha por modelo, juntando as três partes, na ordem do p95 em processo.
) -> list[dict]:
    em_processo = {r["configuracao"]: r for r in ler(DADOS / "latencia_em_processo_por_configuracao.csv")}
    http = {r["configuracao"]: r for r in ler(DADOS / "latencia_http_loopback_por_configuracao.csv")}
    memoria = {r["configuracao"]: r for r in ler(DADOS / "memoria_por_configuracao.csv")}
    linhas = []
    for config in sorted(em_processo, key=lambda c: float(em_processo[c]["p95_us"])):
        p, h, m = em_processo[config], http[config], memoria[config]
        linhas.append(
            {
                "configuracao": config,
                "modelo": config.split("-", 1)[1],
                "processos_em_processo": p["processos"],
                "p95_em_processo_us": p["p95_us"],
                "p95_em_processo_ic95_inferior_us": p["p95_ic95_inferior_us"],
                "p95_em_processo_ic95_superior_us": p["p95_ic95_superior_us"],
                "p95_em_processo_meia_largura_pct": p["p95_meia_largura_pct"],
                "processos_http": h["processos"],
                "p95_http_loopback_us": h["p95_us"],
                "p95_http_loopback_ic95_inferior_us": h["p95_ic95_inferior_us"],
                "p95_http_loopback_ic95_superior_us": h["p95_ic95_superior_us"],
                "p95_http_loopback_meia_largura_pct": h["p95_meia_largura_pct"],
                "acrescimo_do_servico_http_no_p95_us": float(h["p95_us"]) - float(p["p95_us"]),
                "delta_pss_mib": m["delta_pss_mib_mediana"],
                "amplitude_pss_entre_processos_mib": m["pss_mib_amplitude"],
                "pico_de_memoria_mib": m["pico_contador_mib_mediana"],
            }
        )
    return linhas


def figura_da_tabela(  ## A tabela de resultados como figura (texto em inglês, sem título interno, 300 dpi).
    linhas: list[dict],
) -> None:
    def faixa(r: dict, parte: str) -> str:
        return (
            f"{float(r[f'p95_{parte}_us']):,.0f}\n"
            f"[{float(r[f'p95_{parte}_ic95_inferior_us']):,.0f}; "
            f"{float(r[f'p95_{parte}_ic95_superior_us']):,.0f}]\n"
            f"±{float(r[f'p95_{parte}_meia_largura_pct']):.2f}%"
        )

    cabecalho = [
        "Model",
        "In-process\np95 (µs)\n[95% CI]",
        "HTTP loopback\np95 (µs)\n[95% CI]",
        "HTTP service\nadds to\np95 (µs)",
        "Memory above\nthe null\nmodel (MiB)",
        "Memory\npeak\n(MiB)",
    ]
    corpo = []
    for r in linhas:
        nome = NOME_EM_INGLES[r["modelo"]]
        if r["processos_em_processo"] != r["processos_http"]:
            nome += f"\n({r['processos_em_processo']} processes\nin-process)"
        corpo.append(
            [
                nome,
                faixa(r, "em_processo"),
                faixa(r, "http_loopback"),
                f"+{float(r['acrescimo_do_servico_http_no_p95_us']):,.0f}",
                f"{float(r['delta_pss_mib']):.2f}",
                f"{float(r['pico_de_memoria_mib']):.2f}",
            ]
        )
    fig, ax = plt.subplots(figsize=(7.4, 0.8 * (len(corpo) + 1) + 0.6))
    ax.axis("off")
    tabela = ax.table(
        cellText=corpo,
        colLabels=cabecalho,
        cellLoc="center",
        loc="center",
        colWidths=[0.2, 0.19, 0.19, 0.14, 0.15, 0.13],
    )
    tabela.auto_set_font_size(False)
    tabela.set_fontsize(7)
    tabela.scale(1, 3.6)
    for (linha, _), celula in tabela.get_celld().items():
        celula.set_edgecolor("white")
        if linha == 0:
            celula.set_facecolor(AZUL)
            celula.get_text().set_color("white")
            celula.get_text().set_fontweight("bold")
        else:
            celula.set_facecolor(CELESTE + "33" if linha % 2 else "white")
            celula.get_text().set_color(PRETO)
    ax.text(
        0,
        -0.02,
        "Rows ordered by in-process p95. 1 row per call; 10,000 calls per process;\n6 processes per"
        " model (random forest in-process: 10). ± = half-width of the 95% confidence\ninterval, in % of"
        " the p95. Memory: median over 6 processes; spread between processes ≤ 0.06 MiB.",
        transform=ax.transAxes,
        fontsize=6.5,
        va="top",
    )
    FIGURAS.mkdir(exist_ok=True)
    fig.savefig(FIGURAS / "1-tabela-de-resultados.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def tabelas_md(  ## As tabelas em pt-BR, com os mesmos números da figura.
    linhas: list[dict],
) -> str:
    def n(valor, casas: int = 0) -> str:
        return f"{float(valor):,.{casas}f}".replace(",", "X").replace(".", ",").replace("X", ".")

    texto = [
        "# Tabelas da rodada final sem estresse",
        "",
        "Geradas por `gerar_tabelas.py` a partir de `dados/`. Latência: p95 em µs, IC95% entre colchetes e",
        "meia-largura em % do p95. Memória: mediana de 6 processos.",
        "",
        "## Latência (p95) e memória por modelo",
        "",
        "| Modelo | Processos (em processo / HTTP) | p95 em processo | p95 via HTTP em loopback | Acréscimo do serviço HTTP | ΔPSS (MiB) | Pico (MiB) |",
        "|---|---|---|---|---|---|---|",
    ]
    for r in linhas:
        em = (
            f"{n(r['p95_em_processo_us'])} [{n(r['p95_em_processo_ic95_inferior_us'])}; "
            f"{n(r['p95_em_processo_ic95_superior_us'])}] ±{n(r['p95_em_processo_meia_largura_pct'], 2)}%"
        )
        hl = (
            f"{n(r['p95_http_loopback_us'])} [{n(r['p95_http_loopback_ic95_inferior_us'])}; "
            f"{n(r['p95_http_loopback_ic95_superior_us'])}] ±{n(r['p95_http_loopback_meia_largura_pct'], 2)}%"
        )
        texto.append(
            f"| {r['modelo']} | {r['processos_em_processo']} / {r['processos_http']} | {em} | {hl} "
            f"| +{n(r['acrescimo_do_servico_http_no_p95_us'])} µs | {n(r['delta_pss_mib'], 2)} "
            f"| {n(r['pico_de_memoria_mib'], 2)} |"
        )
    texto += [
        "",
        "## p50, p99 e média (µs), com a meia-largura do IC95%",
        "",
        "| Modelo | Medição | p50 | p99 | Média |",
        "|---|---|---|---|---|",
    ]
    for parte, nome in (("latencia_em_processo", "em processo"), ("latencia_http_loopback", "via HTTP")):
        for r in sorted(ler(DADOS / f"{parte}_por_configuracao.csv"), key=lambda r: float(r["p95_us"])):
            celulas = [
                f"{n(r[f'{s}_us'])} ±{n(r[f'{s}_meia_largura_pct'], 2)}%" for s in ("p50", "p99", "media")
            ]
            texto.append(f"| {r['configuracao'].split('-', 1)[1]} | {nome} | " + " | ".join(celulas) + " |")
    return "\n".join(texto) + "\n"


def main() -> None:  ## Copia os CSVs agregados para `dados/`, junta a tabela por modelo e grava a figura e o `tabelas.md`.
    DADOS.mkdir(exist_ok=True)
    for parte in PARTES:
        for sufixo in ("por_configuracao", "por_processo"):
            nome = f"{parte}_{sufixo}.csv"
            gravar(DADOS / nome, [arredondado(r) for r in ler(BRUTOS / nome)])
    linhas = por_modelo()
    gravar(DADOS / "resultados_por_modelo.csv", [arredondado({k: str(v) for k, v in r.items()}) for r in linhas])
    figura_da_tabela(linhas)
    (AQUI / "tabelas.md").write_text(tabelas_md(linhas), encoding="utf-8")


if __name__ == "__main__":
    main()
