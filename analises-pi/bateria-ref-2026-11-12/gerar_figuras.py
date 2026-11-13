import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import FixedLocator, FuncFormatter, NullLocator

AQUI = Path(__file__).parent
DADOS = AQUI / "dados"
FIGURAS = AQUI / "figuras"
FIGURAS.mkdir(exist_ok=True)

## Paleta Okabe-Ito (segura para daltonismo); cada série também tem forma de marcador própria.
AZUL, VERMELHO, VERDE, LARANJA, PRETO, CINZA = "#0072B2", "#D55E00", "#009E73", "#E69F00", "#000000", "#BBBBBB"
T975 = {2: 4.303, 4: 2.776, 9: 2.262}  ## quantil t de 97,5% com R-1 graus de liberdade

plt.rcParams.update(
    {
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "savefig.facecolor": "white",
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Liberation Sans", "DejaVu Sans"],
        "font.size": 8,
        "axes.labelsize": 8,
        "xtick.labelsize": 7.5,
        "ytick.labelsize": 7.5,
        "legend.fontsize": 7.5,
        "axes.linewidth": 0.6,
        "xtick.major.width": 0.6,
        "ytick.major.width": 0.6,
        "xtick.major.size": 2.5,
        "ytick.major.size": 2.5,
        "lines.linewidth": 1.1,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "axes.spines.top": False,
        "axes.spines.right": False,
    }
)


def ler(nome):  ## Lê um CSV da pasta de dados como lista de dicionários.
    with open(DADOS / nome, encoding="utf-8") as f:
        return list(csv.DictReader(f))


def pt(x, casas=1):  ## Número com vírgula decimal.
    return f"{x:.{casas}f}".replace(".", ",")


def fmt_eixo(valor, _pos=None):  ## Rótulo de eixo com ponto decimal (as figuras estão em inglês).
    return f"{valor:g}"


def pt_nome(nome):  ## Nome em português, para o tabelas.md (os rótulos das figuras estão em inglês).
    return nome.replace("Tree (start)", "Árvore (início)").replace("Tree (end)", "Árvore (fim)").replace("Tree", "Árvore")


def mm(largura, altura):  ## Tamanho da figura em polegadas, a partir de milímetros.
    return (largura / 25.4, altura / 25.4)


AGG = {(r["grupo"], int(r["B"])): r for r in ler("ref_latencias_agregado_ic.csv")}
POR_REP = ler("ref_latencias_por_repeticao.csv")
EXEC = {r["rotulo"]: r for r in ler("ref_execucoes.csv")}
MEM = ler("ref_memoria_por_repeticao.csv")

CONFIGS = [
    ("controle_inicio", "Tree (start)"),
    ("controle_fim", "Tree (end)"),
    ("LowVariance__LDA", "LDA"),
    ("LowVariance__GaussianNB", "GaussianNB"),
    ("LowVariance__QDA", "QDA"),
    ("LowVariance__GradientBoosting", "GradientBoosting"),
    ("MutualInformation-k5__GradientBoosting", "GradientBoosting, k = 5"),
    ("MutualInformation-k8__GradientBoosting", "GradientBoosting, k = 8"),
    ("SVM", "SVM"),
    ("LowVariance__RandomForest", "RandomForest"),
    ("MutualInformation-k5__RandomForest", "RandomForest, k = 5"),
    ("MutualInformation-k8__RandomForest", "RandomForest, k = 8"),
]
NOME = dict(CONFIGS) | {"LowVariance__SVM_B1": "SVM", "SVM_B1024": "SVM"}


def chave(grupo, lote):  ## O SVM foi medido em execuções separadas por lote.
    if grupo == "SVM":
        return "LowVariance__SVM_B1" if lote == 1 else "SVM_B1024"
    return grupo


def num(linha, coluna):  ## Valor numérico de uma coluna do CSV.
    return float(linha[coluna])


def valores_por_repeticao(grupo, lote, coluna):  ## A estatística de cada repetição de um grupo.
    if grupo == "SVM_B1024":
        casa = lambda r: r["rotulo"].startswith("LowVariance__SVM_B1024")
    else:
        casa = lambda r: r["rotulo"] == grupo
    return [num(r, coluna) for r in POR_REP if casa(r) and int(r["B"]) == lote]


def meia_largura_t(grupo, lote, coluna):  ## Meia-largura do IC-t das repetições (em µs).
    v = np.array(valores_por_repeticao(grupo, lote, coluna))
    return T975[len(v) - 1] * v.std(ddof=1) / np.sqrt(len(v))


def faixa_p95(grupo, lote):  ## União do IC bootstrap e do IC-t das repetições, em µs.
    r = AGG[(grupo, lote)]
    est, lo, hi = num(r, "p95_us"), num(r, "p95_ic_inf_us"), num(r, "p95_ic_sup_us")
    hw = meia_largura_t(grupo, lote, "p95_us")
    return min(lo, est - hw), max(hi, est + hw)


def eixo_x(ax, rotulo, escala=None, limites=None, ticks=None):  ## Eixo de leitura com rótulo e unidade.
    if escala:
        ax.set_xscale(escala)
    if limites:
        ax.set_xlim(*limites)
    if ticks:
        ax.xaxis.set_major_locator(FixedLocator(ticks))
        ax.xaxis.set_major_formatter(FuncFormatter(fmt_eixo))
        ax.xaxis.set_minor_locator(NullLocator())
    ax.set_xlabel(rotulo)
    ax.grid(axis="x", color="#E6E6E6", lw=0.4)
    ax.set_axisbelow(True)


def eixo_y(ax, rotulos, mostrar=True):  ## Eixo categórico, de cima para baixo.
    if mostrar:
        ax.set_yticks(range(len(rotulos)), rotulos)
    ax.set_ylim(len(rotulos) - 0.5, -0.5)
    ax.tick_params(axis="y", length=0, labelleft=mostrar)
    ax.spines["left"].set_visible(False)


def painel(ax, letra, texto=""):  ## Letra do painel, no canto superior esquerdo.
    ax.text(0, 1.04, f"({letra}) {texto}".rstrip(), transform=ax.transAxes, fontsize=8.5, fontweight="bold")


def salvar(fig, nome):  ## Grava PDF (vetorial) e PNG (300 dpi) com fundo branco.
    for ext, kw in (("pdf", {}), ("png", {"dpi": 300})):
        fig.savefig(FIGURAS / f"{nome}.{ext}", **kw)
    plt.close(fig)
    print("ok", nome)


def marcador(forma, cor, rotulo):  ## Entrada de legenda para um ponto.
    return Line2D([], [], marker=forma, color=cor, ls="", ms=5, label=rotulo)


def fig_latencia():  ## Figura 1: p50, p95 e p99 por configuração, em B = 1 e B = 1024.
    ordem = sorted(CONFIGS, key=lambda c: num(AGG[(chave(c[0], 1), 1)], "p95_us"))
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=mm(180, 112), sharey=True, layout="constrained")
    marcas = {"p50": (AZUL, "o", -0.24), "p95": (VERMELHO, "s", 0.0), "p99": (VERDE, "^", 0.24)}
    for ax, lote in ((ax1, 1), (ax2, 1024)):
        for i, (g, _) in enumerate(ordem):
            r = AGG[(chave(g, lote), lote)]
            lo95, hi95 = faixa_p95(chave(g, lote), lote)
            ax.hlines(i, lo95 / 1e3, hi95 / 1e3, color=VERMELHO, lw=1.4)
            ax.hlines(i + 0.24, num(r, "p99_ic_inf_us") / 1e3, num(r, "p99_ic_sup_us") / 1e3, color=VERDE, lw=1.4)
            for q, (cor, forma, desloc) in marcas.items():
                ax.plot(num(r, f"{q}_us") / 1e3, i + desloc, forma, color=cor, ms=4, mec="white", mew=0.5)
        eixo_y(ax, [n for _, n in ordem], mostrar=(ax is ax1))
        painel(ax, "a" if lote == 1 else "b", f"B = {lote}")
    eixo_x(ax1, "Time per call (ms)", "log", (3, 40), [3, 5, 10, 20, 40])
    eixo_x(ax2, "Time per call (ms)", "log", (4, 600), [5, 10, 50, 100, 500])
    ax1.axvline(10, color=PRETO, lw=0.8, ls=(0, (4, 3)))
    legenda = [marcador(f, c, q) for q, (c, f, _) in marcas.items()]
    legenda.append(Line2D([], [], color=PRETO, lw=0.8, ls=(0, (4, 3)), label="10 ms"))
    fig.legend(handles=legenda, loc="outside lower center", ncol=4, frameon=False)
    salvar(fig, "fig1-latencia")


def custos():  ## Custo fixo (a) e por registro (b) de cada modelo LowVariance, pelas medianas.
    modelos = [("controle_inicio", "Tree"), ("LowVariance__LDA", "LDA"), ("LowVariance__GaussianNB", "GaussianNB"),
               ("LowVariance__QDA", "QDA"), ("LowVariance__GradientBoosting", "GradientBoosting"),
               ("LowVariance__RandomForest", "RandomForest"), ("SVM", "SVM")]
    linhas = []
    for g, nome in modelos:
        t1 = num(AGG[(chave(g, 1), 1)], "p50_us")
        t2 = num(AGG[(chave(g, 1024), 1024)], "p50_us")
        b = (t2 - t1) / 1023
        linhas.append((nome, t1 - b, b, 1024 / t2 * 1e6))
    return sorted(linhas, key=lambda x: x[1])


def fig_custo():  ## Figura 2: custo fixo por chamada e custo por registro.
    linhas = custos()
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=mm(180, 62), sharey=True, layout="constrained")
    y = np.arange(len(linhas))
    ax1.plot([x[1] / 1e3 for x in linhas], y, "o", color=AZUL, ms=5)
    ax2.plot([x[2] for x in linhas], y, "o", color=AZUL, ms=5)
    eixo_y(ax1, [x[0] for x in linhas])
    eixo_y(ax2, [x[0] for x in linhas], mostrar=False)
    eixo_x(ax1, "Fixed cost per call (ms)", None, (0, 25), [0, 5, 10, 15, 20, 25])
    eixo_x(ax2, "Cost per additional record (µs)", "log", (0.8, 600), [1, 10, 100])
    painel(ax1, "a")
    painel(ax2, "b")
    salvar(fig, "fig2-custo")


def fig_memoria():  ## Figura 3: ΔPSS (a) e memória total e pico (b).
    grupos = [("Tree", ["controle_inicio", "controle_fim"]), ("LDA", ["LowVariance__LDA"]),
              ("GaussianNB", ["LowVariance__GaussianNB"]), ("QDA", ["LowVariance__QDA"]),
              ("SVM, B = 1", ["LowVariance__SVM_B1"]),
              ("SVM, B = 1024", ["LowVariance__SVM_B1024_a", "LowVariance__SVM_B1024_b"]),
              ("GradientBoosting", ["LowVariance__GradientBoosting"]),
              ("GradientBoosting, k = 5", ["MutualInformation-k5__GradientBoosting"]),
              ("GradientBoosting, k = 8", ["MutualInformation-k8__GradientBoosting"]),
              ("RandomForest", ["LowVariance__RandomForest"]),
              ("RandomForest, k = 5", ["MutualInformation-k5__RandomForest"]),
              ("RandomForest, k = 8", ["MutualInformation-k8__RandomForest"])]
    linhas = []
    for nome, rots in grupos:
        rs = [r for r in MEM if r["rotulo"] in rots]
        linhas.append((nome, np.mean([num(r, "delta_pss_MiB") for r in rs]), np.mean([num(r, "pss_MiB") for r in rs]),
                       np.mean([num(r, "maxrss_MiB") for r in rs]), np.mean([num(r, "pss_modelo_nulo_MiB") for r in rs])))
    linhas.sort(key=lambda x: x[1])
    nulo = float(np.mean([x[4] for x in linhas]))
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=mm(180, 92), sharey=True, layout="constrained")
    y = np.arange(len(linhas))
    ax1.axvspan(-0.45, 0.45, color=CINZA, alpha=0.6, lw=0)
    ax1.barh(y, [x[1] for x in linhas], height=0.55, color=AZUL)
    for i, x in enumerate(linhas):
        ax2.hlines(i, x[2], x[3], color=CINZA, lw=2, zorder=1)
        ax2.plot(x[2], i, "o", color=AZUL, ms=4.5, zorder=2)
        ax2.plot(x[3], i, "s", color=VERMELHO, ms=4.5, zorder=2)
    ax2.axvline(nulo, color=PRETO, lw=0.8, ls=(0, (4, 3)))
    eixo_y(ax1, [x[0] for x in linhas])
    eixo_y(ax2, [x[0] for x in linhas], mostrar=False)
    eixo_x(ax1, "ΔPSS (MiB)", None, (-1, 14), [0, 2, 4, 6, 8, 10, 12, 14])
    eixo_x(ax2, "Process memory (MiB)", None, (92, 136), [95, 105, 115, 125, 135])
    painel(ax1, "a")
    painel(ax2, "b")
    legenda = [Patch(color=CINZA, alpha=0.6, label="Null-model variation"), marcador("o", AZUL, "PSS"),
               marcador("s", VERMELHO, "Peak (maxrss)"), Line2D([], [], color=PRETO, lw=0.8, ls=(0, (4, 3)), label="Null model")]
    fig.legend(handles=legenda, loc="outside lower center", ncol=4, frameon=False)
    salvar(fig, "fig3-memoria")


def hora(texto):  ## Horas decimais desde a meia-noite.
    h, m, s = (int(v) for v in texto.split(":"))
    return h + m / 60 + s / 3600


def grupo_execucao(rotulo):  ## Rótulo e cor do grupo de uma execução, para a linha do tempo.
    if rotulo.startswith("controle"):
        return "Tree (control)", PRETO, "o"
    if "SVM" in rotulo:
        return "SVM", VERMELHO, "s"
    if "RandomForest" in rotulo:
        return "RandomForest", VERDE, "^"
    if "GradientBoosting" in rotulo:
        return "GradientBoosting", LARANJA, "D"
    return "LDA, GaussianNB, QDA", AZUL, "v"


def fig_temperatura():  ## Figura 4: temperatura ao longo da bateria (a) e deriva dos controles da árvore (b).
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=mm(180, 112), height_ratios=[2.2, 1], layout="constrained")
    vistos = {}
    for rot, r in EXEC.items():
        nome, cor, forma = grupo_execucao(rot)
        vistos[nome] = (cor, forma)
        x0, x1 = hora(r["hora_antes"]), hora(r["hora_depois"])
        ax1.plot([x0, x1], [num(r, "temp_antes_C"), num(r, "temp_depois_C")], color=cor, lw=1.6, marker=forma,
                 ms=3.5, markevery=[1], solid_capstyle="round")
    ax1.axhline(80, color=PRETO, lw=0.8, ls=(0, (4, 3)))
    ax1.set_xlim(18.8, 21.1)
    ax1.set_ylim(45, 85)
    ax1.xaxis.set_major_locator(FixedLocator([19, 19.5, 20, 20.5, 21]))
    ax1.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{int(v)}:{int(round((v % 1) * 60)):02d}"))
    ax1.set_xlabel("Time of day")
    ax1.set_ylabel("Temperature (°C)")
    ax1.grid(axis="y", color="#E6E6E6", lw=0.4)
    painel(ax1, "a")
    itens = []
    for lote in (1, 1024):
        for q in ("p50", "p95"):
            a = num(AGG[("controle_inicio", lote)], f"{q}_us")
            b = num(AGG[("controle_fim", lote)], f"{q}_us")
            itens.append((f"{q}, B = {lote}", (b / a - 1) * 100))
    ax2.barh(range(4), [i[1] for i in itens], height=0.55, color=AZUL)
    eixo_y(ax2, [i[0] for i in itens])
    eixo_x(ax2, "Latency change, start to end of run (%)", None, (0, 3), [0, 0.5, 1, 1.5, 2, 2.5, 3])
    painel(ax2, "b")
    legenda = [marcador(f, c, n) for n, (c, f) in vistos.items()]
    legenda.append(Line2D([], [], color=PRETO, lw=0.8, ls=(0, (4, 3)), label="80 °C"))
    fig.legend(handles=legenda, loc="outside lower center", ncol=3, frameon=False)
    salvar(fig, "fig4-temperatura")


def fig_autocorrelacao():  ## Figura 5: autocorrelação de lag 1 por configuração e lote.
    ordem = sorted(CONFIGS, key=lambda c: -num(AGG[(chave(c[0], 1), 1)], "autocorrelacao_lag1_media"))
    fig, ax = plt.subplots(figsize=mm(120, 88), layout="constrained")
    for i, (g, _) in enumerate(ordem):
        for lote, cor, forma, d in ((1, AZUL, "o", -0.14), (1024, VERMELHO, "s", 0.14)):
            ax.plot(num(AGG[(chave(g, lote), lote)], "autocorrelacao_lag1_media"), i + d, forma, color=cor, ms=4.5,
                    mec="white", mew=0.5)
    eixo_y(ax, [n for _, n in ordem])
    eixo_x(ax, "Lag-1 autocorrelation", None, (0, 0.7), [0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7])
    fig.legend(handles=[marcador("o", AZUL, "B = 1"), marcador("s", VERMELHO, "B = 1024")],
               loc="outside lower center", ncol=2, frameon=False)
    salvar(fig, "fig5-autocorrelacao")


def fig_svm_repeticoes():  ## Figura 6: as 10 repetições do SVM em B = 1024, nas duas metades.
    x = np.arange(1, 11)
    fig, ax = plt.subplots(figsize=mm(120, 72), layout="constrained")
    for q, cor, forma in (("p50", AZUL, "o"), ("p95", VERMELHO, "s"), ("p99", VERDE, "^")):
        ax.plot(x, np.array(valores_por_repeticao("SVM_B1024", 1024, f"{q}_us")) / 1e3, color=cor, marker=forma, ms=4)
    ax.axvline(5.5, color=PRETO, lw=0.8, ls=(0, (4, 3)))
    ax.set_xticks(x)
    ax.set_xlim(0.6, 10.4)
    ax.set_ylim(318, 331)
    ax.set_xlabel("Repetition")
    ax.set_ylabel("Time per call (ms)")
    ax.yaxis.set_major_formatter(FuncFormatter(fmt_eixo))
    ax.grid(axis="y", color="#E6E6E6", lw=0.4)
    legenda = [marcador("o", AZUL, "p50"), marcador("s", VERMELHO, "p95"), marcador("^", VERDE, "p99"),
               Line2D([], [], color=PRETO, lw=0.8, ls=(0, (4, 3)), label="5-min rest")]
    fig.legend(handles=legenda, loc="outside lower center", ncol=4, frameon=False)
    salvar(fig, "fig6-svm-repeticoes")


def razoes():  ## Razão IC-t ÷ IC bootstrap (meias-larguras) de p95 e p99, por configuração e lote.
    linhas = []
    for (g, lote), r in AGG.items():
        razao = []
        for q in ("p95", "p99"):
            boot = (num(r, f"{q}_ic_sup_us") - num(r, f"{q}_ic_inf_us")) / 2
            razao.append(meia_largura_t(g, lote, f"{q}_us") / boot)
        linhas.append((f"{NOME[g]}, B = {lote}", razao[0], razao[1]))
    return sorted(linhas, key=lambda x: x[1])


def fig_qualidade_ic():  ## Figura 7: o IC bootstrap do p95 comparado ao IC-t das repetições.
    linhas = razoes()
    fig, ax = plt.subplots(figsize=mm(130, 150), layout="constrained")
    for i, (_, r95, r99) in enumerate(linhas):
        ax.plot(r95, i - 0.14, "o", color=AZUL, ms=4, mec="white", mew=0.5)
        ax.plot(r99, i + 0.14, "s", color=VERMELHO, ms=4, mec="white", mew=0.5)
    ax.axvline(1, color=PRETO, lw=0.8, ls=(0, (4, 3)))
    eixo_y(ax, [x[0] for x in linhas])
    eixo_x(ax, "Half-width ratio (t-interval ÷ bootstrap)", None, (0, 2.4), [0, 0.5, 1, 1.5, 2])
    legenda = [marcador("o", AZUL, "p95"), marcador("s", VERMELHO, "p99"),
               Line2D([], [], color=PRETO, lw=0.8, ls=(0, (4, 3)), label="Ratio = 1")]
    fig.legend(handles=legenda, loc="outside lower center", ncol=3, frameon=False)
    salvar(fig, "fig7-qualidade-ic")


def tabelas():  ## Valores numéricos das figuras, em Markdown (as figuras não trazem rótulos de valor).
    ordem = sorted(CONFIGS, key=lambda c: num(AGG[(chave(c[0], 1), 1)], "p95_us"))
    ms = lambda x: pt(x / 1e3, 2)
    sai = ["# Valores das figuras\n", "Tempos em ms, memória em MiB. IC de 95%: no p95, a união do IC bootstrap e do IC-t das "
           "repetições; no p99, o IC bootstrap em blocos.\n"]
    for lote in (1, 1024):
        sai += [f"\n## Latência por chamada, B = {lote} (figura 1)\n", "| Configuração | p50 | p95 [IC] | p99 [IC] | Repetições |",
                "|---|---|---|---|---|"]
        for g, nome in ordem:
            r = AGG[(chave(g, lote), lote)]
            lo, hi = faixa_p95(chave(g, lote), lote)
            sai.append(f"| {pt_nome(nome)} | {ms(num(r, 'p50_us'))} | {ms(num(r, 'p95_us'))} [{ms(lo)}; {ms(hi)}] | "
                       f"{ms(num(r, 'p99_us'))} [{ms(num(r, 'p99_ic_inf_us'))}; {ms(num(r, 'p99_ic_sup_us'))}] | "
                       f"{r['repeticoes']} × {r['n_por_repeticao']} |")
    sai += ["\n## Custo fixo e por registro (figura 2)\n", "| Modelo | Custo fixo (ms) | Custo por registro (µs) | Registros/s em B = 1024 |",
            "|---|---|---|---|"]
    for nome, a, b, vaz in sorted(custos(), key=lambda x: x[1]):
        sai.append(f"| {pt_nome(nome)} | {pt(a / 1e3, 1)} | {pt(b, 1)} | {pt(vaz, 0)} |")
    sai += ["\n## Memória (figura 3)\n", "| Configuração | ΔPSS | PSS | Pico (maxrss) |", "|---|---|---|---|"]
    grupos = {n: [r for r in MEM if r["rotulo"] == k] for k, n in
              [("controle_inicio", "Árvore (início)"), ("controle_fim", "Árvore (fim)"), ("LowVariance__LDA", "LDA"),
               ("LowVariance__GaussianNB", "GaussianNB"), ("LowVariance__QDA", "QDA"),
               ("LowVariance__SVM_B1", "SVM, B = 1"), ("LowVariance__SVM_B1024_a", "SVM, B = 1024 (a)"),
               ("LowVariance__SVM_B1024_b", "SVM, B = 1024 (b)"),
               ("LowVariance__GradientBoosting", "GradientBoosting"),
               ("MutualInformation-k5__GradientBoosting", "GradientBoosting, k = 5"),
               ("MutualInformation-k8__GradientBoosting", "GradientBoosting, k = 8"),
               ("LowVariance__RandomForest", "RandomForest"), ("MutualInformation-k5__RandomForest", "RandomForest, k = 5"),
               ("MutualInformation-k8__RandomForest", "RandomForest, k = 8")]}
    for nome, rs in grupos.items():
        m = lambda c: np.mean([num(r, c) for r in rs])
        sai.append(f"| {pt_nome(nome)} | {pt(m('delta_pss_MiB'), 2)} | {pt(m('pss_MiB'), 1)} | {pt(m('maxrss_MiB'), 1)} |")
    sai += ["\n## Execuções e temperatura (figura 4)\n", "| Execução | Início | Fim | Duração (min) | Temperatura (°C) | throttled |",
            "|---|---|---|---|---|---|"]
    for r in EXEC.values():
        sai.append(f"| {r['rotulo']} | {r['hora_antes']} | {r['hora_depois']} | {pt(num(r, 'duracao_min'), 1)} | "
                   f"{pt(num(r, 'temp_antes_C'), 1)} → {pt(num(r, 'temp_depois_C'), 1)} | {r['throttled_depois']} |")
    sai += ["\n## Autocorrelação, n efetivo e razão dos ICs (figuras 5 e 7)\n",
            "| Configuração | ρ (B = 1) | n efetivo (B = 1) | ρ (B = 1024) | IC-t ÷ bootstrap, p95 (B = 1 / B = 1024) |", "|---|---|---|---|---|"]
    rz = {n: (a, b) for n, a, b in razoes()}
    for g, nome in ordem:
        r1, r2 = AGG[(chave(g, 1), 1)], AGG[(chave(g, 1024), 1024)]
        sai.append(f"| {pt_nome(nome)} | {pt(num(r1, 'autocorrelacao_lag1_media'), 2)} | {pt(num(r1, 'n_efetivo_por_repeticao'), 0)} | "
                   f"{pt(num(r2, 'autocorrelacao_lag1_media'), 2)} | {pt(rz[f'{NOME[chave(g, 1)]}, B = 1'][0], 1)} / "
                   f"{pt(rz[f'{NOME[chave(g, 1024)]}, B = 1024'][0], 1)} |")
    (AQUI / "tabelas.md").write_text("\n".join(sai) + "\n", encoding="utf-8")
    print("ok tabelas.md")


fig_latencia()
fig_custo()
fig_memoria()
fig_temperatura()
fig_autocorrelacao()
fig_svm_repeticoes()
fig_qualidade_ic()
tabelas()
