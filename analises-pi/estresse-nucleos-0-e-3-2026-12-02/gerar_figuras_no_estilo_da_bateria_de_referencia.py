## Figuras das baterias de estresse no mesmo estilo das da bateria de referência (analises-pi/bateria-ref-2026-11-12):
## p50, p95 e p99 com IC95% (referência contra a condição), temperatura no começo e no fim de cada célula, p95 por
## rodada com a temperatura no início, e autocorrelação de lag 1 das durações. Sem a figura do custo fixo e por
## registro: o estresse só mediu 1 pacote por chamada. Lê outputs/paper_protocol/device/matriz_de_estresse_com_resfriamento/.
## Uso: uv run python analises-pi/estresse-nucleos-0-e-3-2026-12-02/gerar_figuras_no_estilo_da_bateria_de_referencia.py

import json
from datetime import datetime
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.ticker import FuncFormatter, LogLocator, NullFormatter

RAIZ = Path(__file__).parents[2]
MATRIZ = RAIZ / "outputs/paper_protocol/device/matriz_de_estresse_com_resfriamento"
AZUL, VERMELHO, VERDE, LARANJA, PRETO, CINZA = "#0072B2", "#D55E00", "#009E73", "#E69F00", "#000000", "#BBBBBB"
ROSA, CELESTE = "#CC79A7", "#56B4E9"
MODELOS = ("DecisionTree", "LDA", "GradientBoosting", "GaussianNB", "QDA", "SVM", "RandomForest")
COR = dict(zip(MODELOS, (AZUL, VERMELHO, VERDE, LARANJA, ROSA, CELESTE, PRETO)))
FORMA = dict(zip(MODELOS, ("o", "s", "^", "D", "v", "P", "X")))
BATERIAS = {  ## parte da matriz → (coluna da condição, referência, {condição: (subpasta, rótulo em inglês)}, pasta de saída)
    "niveis_de_carga": (
        "nivel",
        "sem-carga",
        {
            "cpu-dois-nucleos-50pct": ("cpu-2-nucleos-50pct", "CPU 2 cores 50%"),
            "cpu-dois-nucleos-100pct": ("cpu-2-nucleos-100pct", "CPU 2 cores 100%"),
            "cpu-100pct-e-mqtt-130-msg-s": ("cpu-2-nucleos-100pct-e-mqtt-130-msg-por-s", "+ MQTT 130 msg/s"),
            "cpu-100pct-e-mqtt-2000-msg-s": ("cpu-2-nucleos-100pct-e-mqtt-2000-msg-por-s", "+ MQTT 2000 msg/s"),
            "cpu-100pct-e-1536-mib-ocupados": ("cpu-2-nucleos-100pct-e-1536-mib-de-ram-ocupados", "+ 1536 MiB RAM held"),
            "cpu-ram-banda-de-memoria-e-cartao": (
                "cpu-2-nucleos-100pct-ram-banda-de-memoria-e-cartao-sd",
                "+ memory bandwidth and SD card",
            ),
        },
        RAIZ / "analises-pi/estresse-nucleos-0-e-3-2026-12-02",
    ),
    "perfis_de_dispositivo": (
        "perfil",
        "sem-limite",
        {
            "um-nucleo-1024-mib": ("1-nucleo-e-1024-mib", "1 core, 1024 MiB"),
            "meio-nucleo-512-mib": ("meio-nucleo-e-512-mib", "half a core, 512 MiB"),
            "um-quinto-de-nucleo-256-mib": ("um-quinto-de-nucleo-e-256-mib", "a fifth of a core, 256 MiB"),
        },
        RAIZ / "analises-pi/estresse-perfis-cota-de-cpu-e-teto-de-ram-2026-12-03",
    ),
}
ROTULO_REFERENCIA = {"sem-carga": "no load", "sem-limite": "no limit"}

plt.rcParams.update(
    {
        "figure.facecolor": "white",
        "savefig.facecolor": "white",
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Liberation Sans", "DejaVu Sans"],
        "font.size": 8,
        "xtick.labelsize": 7.5,
        "ytick.labelsize": 7.5,
        "legend.fontsize": 7.5,
        "axes.linewidth": 0.6,
        "axes.spines.top": False,
        "axes.spines.right": False,
    }
)


def mm(largura, altura):  ## Tamanho da figura em polegadas, a partir de milímetros.
    return (largura / 25.4, altura / 25.4)


def eixo_y(ax, rotulos, mostrar=True):  ## Eixo categórico, de cima para baixo.
    if mostrar:
        ax.set_yticks(range(len(rotulos)), rotulos)
    ax.set_ylim(len(rotulos) - 0.5, -0.5)
    ax.tick_params(axis="y", length=0, labelleft=mostrar)
    ax.spines["left"].set_visible(False)


def eixo_log(ax, rotulo):  ## Eixo x em escala log com rótulos legíveis.
    ax.set_xscale("log")
    ax.xaxis.set_major_locator(LogLocator(subs=(1, 2, 5)))
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
    ax.xaxis.set_minor_formatter(NullFormatter())
    ax.set_xlabel(rotulo)
    ax.grid(axis="x", color="#E6E6E6", lw=0.4)
    ax.set_axisbelow(True)


def painel(ax, letra, texto=""):  ## Letra do painel, no canto superior esquerdo.
    ax.text(0, 1.04, f"({letra}) {texto}".rstrip(), transform=ax.transAxes, fontsize=8.5, fontweight="bold")


def texto_linhas(ax, linhas, cabecalho):  ## Coluna de números exatos, alinhada ao gráfico vizinho.
    ax.set_xlim(0, 1)
    for i, s in enumerate(linhas):
        ax.text(0, i, s, ha="left", va="center", family="monospace", fontsize=6.4)
    ax.set_title(cabecalho, loc="left", family="monospace", fontsize=6.4, fontweight="bold", pad=3)
    ax.axis("off")


def marcador(forma, cor, rotulo):  ## Entrada de legenda para um ponto.
    return Line2D([], [], marker=forma, color=cor, ls="", ms=5, label=rotulo)


def salvar(fig, caminho):  ## PNG de 300 dpi.
    caminho.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(caminho, dpi=300)
    plt.close(fig)
    print("ok", caminho.relative_to(RAIZ))


def modelo(configuracao):  ## "LowVariance-DecisionTree" → "DecisionTree".
    return configuracao.split("-", 1)[1]


def celulas(parte):  ## Uma linha por célula válida: condição, modelo, rodada, horários e temperaturas.
    linhas = []
    for f in sorted((MATRIZ / parte).glob("*.cell.json")):
        c = json.loads(f.read_text())
        if not c["valid"]:
            continue
        _, config, nivel, perfil, _, processo = c["label"].split("__")
        linhas.append(
            {
                "nivel": nivel,
                "perfil": perfil,
                "modelo": modelo(config),
                "rodada": int(processo.removeprefix("processo")),
                "inicio": datetime.fromtimestamp(c["started"]),
                "fim": datetime.fromtimestamp(c["started"] + c["seconds"]),
                "temperatura_antes_c": c["before"]["temp_c"],
                "temperatura_depois_c": c["after"]["temp_c"],
                "npy": f.with_name(f.name.removesuffix(".cell.json") + ".npy"),
            }
        )
    return pd.DataFrame(linhas)


def fig_latencia(cond, chave, ref, condicao, rotulo, destino):  ## p50, p95 e p99 com IC95%: (a) referência, (b) condição.
    ordem = cond[cond[chave] == ref].set_index("modelo").p95_us.sort_values().index
    fig, axs = plt.subplots(2, 2, figsize=mm(235, 150), sharey="row", width_ratios=[1, 1.2], layout="constrained")
    marcas = {"p50": (AZUL, "o", -0.24), "p95": (VERMELHO, "s", 0.0), "p99": (VERDE, "^", 0.24)}
    cab = f"ms; [ ] = 95% CI (bootstrap)\n{'p50':>7}{'p95':>8} {'95% CI':^17}{'p99':>8} {'95% CI':^17}"
    for (ax, tx), (letra, nome, titulo) in zip(axs, (("a", ref, ROTULO_REFERENCIA[ref]), ("b", condicao, rotulo))):
        x = cond[cond[chave] == nome].set_index("modelo").loc[ordem]
        linhas = []
        for i, (_, r) in enumerate(x.iterrows()):
            for q, (cor, _, d) in marcas.items():
                if q != "p50":
                    ax.hlines(i + d, r[f"{q}_ic95_inferior_us"] / 1e3, r[f"{q}_ic95_superior_us"] / 1e3, color=cor, lw=1.4)
            for q, (cor, forma, d) in marcas.items():
                ax.plot(r[f"{q}_us"] / 1e3, i + d, forma, color=cor, ms=4, mec="white", mew=0.5)
            linhas.append(
                f"{r.p50_us / 1e3:7.2f}{r.p95_us / 1e3:8.2f} [{r.p95_ic95_inferior_us / 1e3:7.2f};{r.p95_ic95_superior_us / 1e3:7.2f}]"
                f"{r.p99_us / 1e3:8.2f} [{r.p99_ic95_inferior_us / 1e3:7.2f};{r.p99_ic95_superior_us / 1e3:7.2f}]"
            )
        eixo_y(ax, list(ordem))
        eixo_log(ax, "Time per call (ms)")
        painel(ax, letra, f"{titulo}, B = 1")
        texto_linhas(tx, linhas, cab)
    fig.legend(handles=[marcador(f, c, q) for q, (c, f, _) in marcas.items()], loc="outside lower center", ncol=3, frameon=False)
    salvar(fig, destino / "latencia-p50-p95-p99-com-ic.png")


def fig_temperatura(cel, chave, ref, condicao, rotulo, destino):  ## Temperatura no começo e no fim de cada célula (referência em cinza).
    fig, ax = plt.subplots(figsize=mm(310, 95), layout="constrained")
    for nome, destaque in ((ref, False), (condicao, True)):
        for _, c in cel[cel[chave] == nome].iterrows():
            cor = COR[c.modelo] if destaque else CINZA
            ax.plot([c.inicio, c.fim], [c.temperatura_antes_c, c.temperatura_depois_c], color=cor, lw=1.4,
                    marker=FORMA[c.modelo] if destaque else "o", ms=3, markevery=[1], zorder=3 if destaque else 1)
    ax.axhline(80, color=PRETO, lw=0.8, ls=(0, (4, 3)))
    ax.set_ylabel("Temperature (°C)")
    ax.set_xlabel("Time of day (start to end of each cell)")
    ax.grid(axis="y", color="#E6E6E6", lw=0.4)
    painel(ax, "a", rotulo)
    fig.autofmt_xdate()
    legenda = [marcador(FORMA[m], COR[m], m) for m in MODELOS]
    legenda += [Line2D([], [], color=CINZA, lw=1.4, label=ROTULO_REFERENCIA[ref]),
                Line2D([], [], color=PRETO, lw=0.8, ls=(0, (4, 3)), label="80 °C")]
    fig.legend(handles=legenda, loc="outside lower center", ncol=9, frameon=False)
    salvar(fig, destino / "temperatura-no-inicio-e-no-fim-de-cada-celula.png")


def fig_rodadas(proc, cel, chave, condicao, rotulo, destino):  ## p95 por rodada contra a rodada 1 (a), temperatura no início (b) e tabelas.
    p = proc[proc[chave] == condicao].pivot(index="modelo", columns="rodada", values="p95_us").loc[list(MODELOS)] / 1e3
    t = cel[cel[chave] == condicao].groupby("rodada").temperatura_antes_c
    rodadas = list(p.columns)
    fig = plt.figure(figsize=mm(200, 170), layout="constrained")
    sub = fig.subfigures(2, 1, height_ratios=[1.2, 1])
    ax1, ax2 = sub[0].subplots(1, 2)
    for m in MODELOS:
        v = p.loc[m].to_numpy()
        ax1.plot(rodadas, 100 * (v / v[0] - 1), FORMA[m] + "-", color=COR[m], ms=4, mec="white", mew=0.5, lw=0.9)
    ax1.axhline(0, color=CINZA, lw=0.8)
    ax1.set_xticks(rodadas)
    ax1.set_xlabel("Round (process)")
    ax1.set_ylabel("Change in p95 vs. round 1 (%)")
    ax1.grid(axis="y", color="#E6E6E6", lw=0.4)
    painel(ax1, "a", rotulo)
    for r in rodadas:
        ax2.plot([r] * len(t.get_group(r)), t.get_group(r), "o", color=CINZA, ms=3)
        ax2.hlines(t.get_group(r).median(), r - 0.2, r + 0.2, color=PRETO, lw=2)
    ax2.set_xticks(rodadas)
    ax2.set_xlabel("Round (process)")
    ax2.set_ylabel("Temperature at cell start (°C)")
    ax2.grid(axis="y", color="#E6E6E6", lw=0.4)
    painel(ax2, "b")
    at1, at2 = sub[1].subplots(2, 1, height_ratios=[len(MODELOS) + 1, 4])
    for ax_t, linhas, celulas_tab, titulo in (
        (at1, list(MODELOS), [[f"{v:.2f} ({100 * (v / p.loc[m].iloc[0] - 1):+.1f}%)" for v in p.loc[m]] for m in MODELOS],
         "p95 per round, ms (change vs. round 1)"),
        (at2, ["Median (°C)", "Min (°C)", "Max (°C)"],
         [[f"{f(t.get_group(r)):.1f}" for r in rodadas] for f in (np.median, np.min, np.max)], "Temperature at cell start, by round"),
    ):
        ax_t.axis("off")
        ax_t.set_title(titulo, loc="left", fontsize=7.5, pad=2)
        tab = ax_t.table(cellText=celulas_tab, rowLabels=linhas, colLabels=[f"Round {r}" for r in rodadas], bbox=[0, 0, 1, 0.86], cellLoc="center")
        tab.auto_set_font_size(False)
        tab.set_fontsize(6.8)
    fig.legend(handles=[marcador(FORMA[m], COR[m], m) for m in MODELOS], loc="outside lower center", ncol=7, frameon=False)
    salvar(fig, destino / "p95-por-rodada-e-temperatura-no-inicio.png")


def lag1(caminho):  ## Autocorrelação de lag 1 das durações de um processo.
    x = np.load(caminho).ravel().astype(float)
    x -= x.mean()
    return float(np.dot(x[:-1], x[1:]) / np.dot(x, x))


def fig_autocorrelacao(cel, chave, ref, condicoes, destino):  ## Autocorrelação de lag 1 por modelo e condição (média dos processos).
    nomes = [ref, *condicoes]
    rotulos = [ROTULO_REFERENCIA[ref], *(r for _, r in condicoes.values())]
    cores = [PRETO, AZUL, VERMELHO, VERDE, LARANJA, ROSA, CELESTE]
    formas = ["o", "s", "^", "D", "v", "P", "X"]
    cel = cel[cel[chave].isin(nomes)].assign(lag1=lambda d: d.npy.map(lag1))
    media = cel.groupby(["modelo", chave]).lag1.mean().unstack()[nomes]
    ordem = media[ref].sort_values(ascending=False).index
    fig, (ax, tx) = plt.subplots(1, 2, figsize=mm(250, 95), sharey=True, width_ratios=[1, 0.8], layout="constrained")
    passo = 0.6 / max(len(nomes) - 1, 1)
    for i, m in enumerate(ordem):
        for k, n in enumerate(nomes):
            ax.plot(media.loc[m, n], i - 0.3 + k * passo, formas[k], color=cores[k], ms=4, mec="white", mew=0.5)
    eixo_y(ax, list(ordem))
    ax.set_xlabel("Lag-1 autocorrelation")
    ax.grid(axis="x", color="#E6E6E6", lw=0.4)
    curtos = [f"C{k}" for k in range(len(nomes))]
    texto_linhas(tx, ["".join(f"{media.loc[m, n]:7.3f}" for n in nomes) for m in ordem],
                 "mean over processes\n" + "".join(f"{c:>7}" for c in curtos))
    legenda = [marcador(formas[k], cores[k], f"C{k}: {rotulos[k]}") for k in range(len(nomes))]
    fig.legend(handles=legenda, loc="outside lower center", ncol=4, frameon=False)
    salvar(fig, destino / "figuras" / "autocorrelacao-lag-1.png")


def main() -> None:  ## Gera as figuras das duas baterias.
    for parte, (chave, ref, condicoes, saida) in BATERIAS.items():
        cond = pd.read_csv(MATRIZ / f"{parte}_por_condicao.csv").assign(modelo=lambda d: d.configuracao.map(modelo))
        proc = pd.read_csv(MATRIZ / f"{parte}_por_processo.csv").assign(
            modelo=lambda d: d.configuracao.map(modelo), rodada=lambda d: d.processo.str.removeprefix("processo").astype(int)
        )
        cel = celulas(parte)
        for condicao, (pasta, rotulo) in condicoes.items():
            destino = saida / pasta / "figuras"
            fig_latencia(cond, chave, ref, condicao, rotulo, destino)
            fig_temperatura(cel, chave, ref, condicao, rotulo, destino)
            fig_rodadas(proc, cel, chave, condicao, rotulo, destino)
        fig_autocorrelacao(cel, chave, ref, condicoes, saida)


if __name__ == "__main__":
    main()
