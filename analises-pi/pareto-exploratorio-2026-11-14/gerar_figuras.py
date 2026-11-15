## Gera as figuras e o `tabelas.md` do Pareto exploratório (MCC × p95 × ΔPSS) a partir dos CSVs de `dados/`.

import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.ticker import FixedLocator, FuncFormatter, NullLocator

AQUI = Path(__file__).parent
DADOS = AQUI / "dados"
FIGURAS = AQUI / "figuras"
FIGURAS.mkdir(exist_ok=True)

## Paleta Okabe-Ito. Na fronteira: losango laranja; dominado: círculo azul (como nos gráficos do legacy).
AZUL, LARANJA, PRETO, CINZA, CINZA_ESC = "#0072B2", "#E69F00", "#000000", "#BBBBBB", "#666666"
SLA_MS = 10.0
VARIANTES = {
    "http": {
        "arquivo": "pareto_http.csv",
        "latencia": "p95 of /predict via HTTP loopback, B = 1 (ms)",
        "curta": "p95 HTTP (ms)",
        "xlim": (6, 32), "ticks": [6, 8, 10, 15, 20, 30], "sla": True,
    },
    "inproc": {
        "arquivo": "pareto_inproc.csv",
        "latencia": "p95 of predict in process, B = 1 (ms)",
        "curta": "p95 in-process (ms)",
        "xlim": (3, 30), "ticks": [3, 4, 5, 7, 10, 15, 20, 30], "sla": False,
    },
}

plt.rcParams.update({
    "figure.facecolor": "white", "axes.facecolor": "white", "savefig.facecolor": "white",
    "font.family": "sans-serif", "font.sans-serif": ["Arial", "Liberation Sans", "DejaVu Sans"],
    "font.size": 8, "axes.labelsize": 8, "xtick.labelsize": 7.5, "ytick.labelsize": 7.5, "legend.fontsize": 7.5,
    "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6,
    "xtick.major.size": 2.5, "ytick.major.size": 2.5, "lines.linewidth": 1.1,
    "pdf.fonttype": 42, "ps.fonttype": 42, "axes.spines.top": False, "axes.spines.right": False,
})


def ler(variante):  ## As linhas de uma variante, com os números e as marcas já convertidos, em ordem crescente de p95.
    linhas = []
    with open(DADOS / VARIANTES[variante]["arquivo"], encoding="utf-8") as f:
        for r in csv.DictReader(f):
            for chave, valor in r.items():
                if chave not in ("config", "label", "sla_http", "dominated_by"):
                    r[chave] = valor == "True" if valor in ("True", "False") else float(valor)
            linhas.append(r)
    return sorted(linhas, key=lambda r: r["p95_ms"])


def pt(x, casas=2):  ## Número com vírgula decimal (usado no tabelas.md).
    return f"{x:.{casas}f}".replace(".", ",")


def mm(largura, altura):  ## Tamanho da figura em polegadas, a partir de milímetros.
    return (largura / 25.4, altura / 25.4)


def salvar(fig, nome):  ## Grava o PNG (300 dpi) com fundo branco; o PDF não é versionado.
    fig.savefig(FIGURAS / f"{nome}.png", dpi=300)
    plt.close(fig)
    print("ok", nome)


def painel(ax, letra):  ## Letra do painel, no canto superior esquerdo.
    ax.text(0, 1.04, f"({letra})", transform=ax.transAxes, fontsize=8.5, fontweight="bold")


def eixo_log(ax, v, eixo="x"):  ## Eixo logarítmico da latência, com os ticks escritos.
    getattr(ax, f"set_{eixo}scale")("log")
    getattr(ax, f"set_{eixo}lim")(*v["xlim"])
    axis = getattr(ax, f"{eixo}axis")
    axis.set_major_locator(FixedLocator(v["ticks"]))
    axis.set_major_formatter(FuncFormatter(lambda valor, _: f"{valor:g}"))
    axis.set_minor_locator(NullLocator())


def rotular(ax, pontos, preferencia=None):  ## Escreve o rótulo de cada ponto na primeira posição livre ao redor dele (os ângulos preferidos do modelo vêm antes), com uma linha-guia fina.
    ax.figure.canvas.draw()
    renderer = ax.figure.canvas.get_renderer()
    marcas = [ax.transData.transform((x, y)) for x, y, _ in pontos]
    caixas_marcas = [(px - 7, py - 7, px + 7, py + 7) for px, py in marcas]
    colocados = []
    area = ax.get_window_extent(renderer)
    for indice, (x, y, texto) in enumerate(pontos):
        ocupados = colocados + [c for k, c in enumerate(caixas_marcas) if k != indice]
        escolhido = None
        preferidos = (preferencia or {}).get(texto.split(chr(10))[0], ())
        padrao = (45, 135, 315, 225, 90, 270, 0, 180, 20, 160, 200, 340)
        ## Primeiro a direção preferida do modelo, em todas as distâncias; depois as demais direções, da mais perto para a mais longe.
        candidatos = [(d, a) for a in preferidos for d in (16, 28, 44, 62)] + [(d, a) for d in (16, 28, 44, 62) for a in padrao]
        for distancia, angulo in candidatos:
            dx, dy = distancia * np.cos(np.radians(angulo)), distancia * np.sin(np.radians(angulo))
            ha = "left" if dx > 4 else "right" if dx < -4 else "center"
            va = "bottom" if dy > 4 else "top" if dy < -4 else "center"
            prova = ax.annotate(texto, (x, y), xytext=(dx, dy), textcoords="offset points", ha=ha, va=va, fontsize=5.8)
            caixa = prova.get_window_extent(renderer).expanded(1.12, 1.2)
            prova.remove()
            dentro = area.x0 <= caixa.x0 and caixa.x1 <= area.x1 and area.y0 <= caixa.y0 and caixa.y1 <= area.y1
            livre = not any(caixa.x0 < o[2] and o[0] < caixa.x1 and caixa.y0 < o[3] and o[1] < caixa.y1 for o in ocupados)
            if dentro and livre:
                escolhido = (dx, dy, ha, va, caixa)
                break
        if escolhido is None:
            raise RuntimeError(f"sem lugar para o rótulo de {texto!r}; aumente a figura")
        dx, dy, ha, va, caixa = escolhido
        ax.annotate(
            texto, (x, y), xytext=(dx, dy), textcoords="offset points", ha=ha, va=va, fontsize=5.8,
            arrowprops={"arrowstyle": "-", "lw": 0.4, "color": CINZA_ESC, "shrinkA": 0, "shrinkB": 3},
            bbox={"boxstyle": "round,pad=0.18", "fc": "white", "ec": "#999999", "lw": 0.4}, zorder=5)
        colocados.append((caixa.x0, caixa.y0, caixa.x1, caixa.y1))


def pontos(ax, linhas, x, y, xerr, yerr):  ## Barras de IC (cinza) e os marcadores: losango laranja na fronteira, círculo azul fora.
    for r in linhas:
        ax.errorbar(r[x], r[y], xerr=[[r[x] - r[xerr[0]]], [r[xerr[1]] - r[x]]], yerr=[[r[y] - r[yerr[0]]], [r[yerr[1]] - r[y]]] if yerr else None,
                    fmt="none", ecolor=CINZA, elinewidth=0.8, capsize=2, capthick=0.6, zorder=2)
        ax.plot(r[x], r[y], marker="D" if r["point"] else "o", ms=6 if r["point"] else 5.5,
                mfc=LARANJA if r["point"] else AZUL, mec=PRETO, mew=0.4, ls="", zorder=3)


def legenda_marcas(ax, onde="center", ancora=(0.5, 0.62)):  ## Legenda dos marcadores, dentro de uma área vazia do painel.
    itens = [
        Line2D([], [], marker="D", color=PRETO, mfc=LARANJA, mew=0.4, ls="", ms=6, label="on the frontier (3 axes, point estimates)"),
        Line2D([], [], marker="o", color=PRETO, mfc=AZUL, mew=0.4, ls="", ms=5.5, label="dominated"),
        Line2D([], [], color=CINZA, lw=0.8, label="95% CI (MCC, p95); min to max (ΔPSS)"),
    ]
    ax.legend(handles=itens, loc=onde, bbox_to_anchor=ancora, frameon=True, framealpha=1, edgecolor="#999999", fancybox=False, borderpad=0.5, handlelength=1.4, fontsize=6.6)


def tabela(ax, linhas, v):  ## Os números exatos de cada modelo, em colunas de fonte monoespaçada alinhadas à esquerda.
    larguras = (17, 24, 33, 25, 12)
    cabecalho = ("Model", "MCC [95% CI]", v["curta"] + " [95% CI]", "ΔPSS MiB [min, max]", "SLA (HTTP)", "On frontier")
    ax.set_xlim(0, 1)
    ax.set_ylim(len(linhas) + 0.4, -1.1)
    ax.axis("off")
    ax.text(0, -1, "".join(f"{c:<{w}}" for c, w in zip(cabecalho, larguras)) + cabecalho[-1], family="monospace", fontsize=6.6, fontweight="bold", va="center")
    traducao = {"passa": "pass", "falha": "fail", "n/a": "n/a"}
    for i, r in enumerate(linhas):
        quem = "yes" if r["point"] else f"no, dominated by {r['dominated_by'].replace(';', ', ')}"
        campos = (r["label"], f"{r['mcc']:.4f} [{r['mcc_low']:.3f}, {r['mcc_high']:.3f}]",
                  f"{r['p95_ms']:.2f} [{r['p95_low_ms']:.2f}, {r['p95_high_ms']:.2f}]",
                  f"{r['dpss_mib']:.2f} [{r['dpss_min_mib']:.2f}, {r['dpss_max_mib']:.2f}]", traducao[r["sla_http"]])
        ax.text(0, i, "".join(f"{c:<{w}}" for c, w in zip(campos, larguras)) + quem, family="monospace", fontsize=6.6, va="center")


def fig_projecoes(variante):  ## Três projeções dos três eixos (a fronteira é a mesma nas três) e a tabela de números.
    v, linhas = VARIANTES[variante], ler(variante)
    fig = plt.figure(figsize=mm(280, 178))
    grade = fig.add_gridspec(2, 3, height_ratios=[1, 0.36], left=0.055, right=0.99, top=0.95, bottom=0.03, wspace=0.2, hspace=0.3)
    a, b, c = (fig.add_subplot(grade[0, i]) for i in range(3))
    for ax in (a, b, c):
        ax.grid(color="#E6E6E6", lw=0.4)
        ax.set_axisbelow(True)
    pontos(a, linhas, "p95_ms", "mcc", ("p95_low_ms", "p95_high_ms"), ("mcc_low", "mcc_high"))
    pontos(b, linhas, "dpss_mib", "mcc", ("dpss_min_mib", "dpss_max_mib"), ("mcc_low", "mcc_high"))
    pontos(c, linhas, "p95_ms", "dpss_mib", ("p95_low_ms", "p95_high_ms"), ("dpss_min_mib", "dpss_max_mib"))
    eixo_log(a, v)
    eixo_log(c, v)
    a.set_ylim(0.68, 0.99)
    b.set_ylim(0.68, 0.99)
    b.set_xlim(-1.4, 13.5)
    c.set_ylim(-1.5, 13.5)
    a.set_xlabel(v["latencia"])
    a.set_ylabel("MCC on the test set")
    b.set_xlabel("ΔPSS vs null model (MiB)")
    b.set_ylabel("MCC on the test set")
    c.set_xlabel(v["latencia"])
    c.set_ylabel("ΔPSS vs null model (MiB)")
    if v["sla"]:
        for ax in (a, c):
            ax.axvline(SLA_MS, color=PRETO, lw=0.8, ls="--", zorder=1)
        a.text(SLA_MS * 1.02, 0.683, "10 ms (SLA)", fontsize=6.5, va="bottom")
    for ax, letra in ((a, "a"), (b, "b"), (c, "c")):
        painel(ax, letra)
    rotular(a, [(r["p95_ms"], r["mcc"], f"{r['label']}\n({r['p95_ms']:.2f} ms; {r['mcc']:.4f})") for r in linhas])
    rotular(b, [(r["dpss_mib"], r["mcc"], f"{r['label']}\n({r['dpss_mib']:.2f} MiB; {r['mcc']:.4f})") for r in linhas])
    rotular(c, [(r["p95_ms"], r["dpss_mib"], f"{r['label']}\n({r['p95_ms']:.2f} ms; {r['dpss_mib']:.2f} MiB)") for r in linhas])
    legenda_marcas(c)
    tabela(fig.add_subplot(grade[1, :]), linhas, v)
    salvar(fig, f"fig1-pareto-{variante}")


## Os três painéis da figura 1, cada um numa imagem: eixos, intervalos, o terceiro eixo (escondido) e o nome do arquivo.
PAINEIS = {
    "a": {"pref": {"LDA": (270, 315), "QDA": (135, 90), "GaussianNB": (315, 270), "SVM": (45, 0)}, "x": "p95_ms", "xe": ("p95_low_ms", "p95_high_ms"), "y": "mcc", "ye": ("mcc_low", "mcc_high"), "oculto": "dpss_mib", "arquivo": "fig1a-mcc-por-latencia"},
    "b": {"pref": {"LDA": (135, 90), "SVM": (90, 135), "QDA": (0, 45), "GaussianNB": (270, 315)}, "x": "dpss_mib", "xe": ("dpss_min_mib", "dpss_max_mib"), "y": "mcc", "ye": ("mcc_low", "mcc_high"), "oculto": "p95_ms", "arquivo": "fig1b-mcc-por-memoria"},
    "c": {"pref": {"QDA": (135, 90, 180), "GaussianNB": (270, 225, 315), "SVM": (0, 45), "LDA": (270, 225, 315)}, "x": "p95_ms", "xe": ("p95_low_ms", "p95_high_ms"), "y": "dpss_mib", "ye": ("dpss_min_mib", "dpss_max_mib"), "oculto": "mcc", "arquivo": "fig1c-memoria-por-latencia"},
}


def celula(r, chave, v):  ## Um número do eixo com o seu intervalo (se houver), no formato da tabela.
    if chave == "p95_ms":
        return f"{r['p95_ms']:.2f} [{r['p95_low_ms']:.2f}, {r['p95_high_ms']:.2f}]"
    if chave == "mcc":
        return f"{r['mcc']:.4f} [{r['mcc_low']:.3f}, {r['mcc_high']:.3f}]"
    return f"{r['dpss_mib']:.2f} [{r['dpss_min_mib']:.2f}, {r['dpss_max_mib']:.2f}]"


def fig_painel(variante, qual):  ## Um painel da figura 1 sozinho, maior, com a tabela dos dois eixos e do terceiro (escondido) embaixo.
    v, linhas, d = VARIANTES[variante], ler(variante), PAINEIS[qual]
    fig = plt.figure(figsize=mm(190, 190))
    grade = fig.add_gridspec(2, 1, height_ratios=[1, 0.4], left=0.09, right=0.98, top=0.97, bottom=0.03, hspace=0.3)
    ax = fig.add_subplot(grade[0])
    ax.grid(color="#E6E6E6", lw=0.4)
    ax.set_axisbelow(True)
    pontos(ax, linhas, d["x"], d["y"], d["xe"], d["ye"])
    nomes = {"p95_ms": v["latencia"], "mcc": "MCC on the test set", "dpss_mib": "ΔPSS vs null model (MiB)"}
    unidade = {"p95_ms": "ms", "dpss_mib": "MiB"}
    if d["x"] == "p95_ms":
        eixo_log(ax, v)
    else:
        ax.set_xlim(-1.4, 13.5)
    ax.set_ylim(*((0.68, 0.99) if d["y"] == "mcc" else (-1.5, 13.5)))
    ax.set_xlabel(nomes[d["x"]])
    ax.set_ylabel(nomes[d["y"]])
    if v["sla"] and d["x"] == "p95_ms":
        ax.axvline(SLA_MS, color=PRETO, lw=0.8, ls="--", zorder=1)
        ax.text(SLA_MS * 1.02, ax.get_ylim()[0] + 0.015 * (ax.get_ylim()[1] - ax.get_ylim()[0]), "10 ms (SLA)", fontsize=6.5, va="bottom")

    def texto(r, chave):  ## O valor de um eixo com a unidade, para o rótulo do ponto.
        return f"{r[chave]:.4f}" if chave == "mcc" else f"{r[chave]:.2f} {unidade[chave]}"

    rotular(ax, [(r[d["x"]], r[d["y"]], f"{r['label']}\n({texto(r, d['x'])}; {texto(r, d['y'])})") for r in linhas], d["pref"])
    legenda_marcas(ax, *(("center", (0.5, 0.62)) if qual == "c" else ("lower right", (1, 0))))
    colunas = {"p95_ms": "p95 (ms) [95% CI]", "mcc": "MCC [95% CI]", "dpss_mib": "ΔPSS MiB [min, max]"}
    larguras = (17, 24, 23, 24)
    cabecalho = ("Model", colunas[d["x"]], colunas[d["y"]], colunas[d["oculto"]] + " *")
    tab = fig.add_subplot(grade[1])
    tab.set_xlim(0, 1)
    tab.set_ylim(len(linhas) + 1.2, -1.1)
    tab.axis("off")
    tab.text(0, -1, "".join(f"{c:<{w}}" for c, w in zip(cabecalho, larguras)) + "On frontier", family="monospace", fontsize=6.0, fontweight="bold", va="center")
    for i, r in enumerate(linhas):
        campos = (r["label"], celula(r, d["x"], v), celula(r, d["y"], v), celula(r, d["oculto"], v))
        quem = "yes" if r["point"] else f"dominated by {r['dominated_by'].replace(';', ', ')}"
        tab.text(0, i, "".join(f"{c:<{w}}" for c, w in zip(campos, larguras)) + quem, family="monospace", fontsize=6.0, va="center")
    tab.text(0, len(linhas) + 0.5, "* third axis, not plotted; the frontier is computed on the three axes together.", family="monospace", fontsize=5.6, va="center", color=CINZA_ESC)
    sufixo = "" if qual == "b" else f"-{variante}"
    salvar(fig, f"{d['arquivo']}{sufixo}")


def fig_intervalos(variante):  ## Cada eixo com o seu intervalo, e quatro leituras da fronteira: ponto, ε, possível e certa.
    v, linhas = VARIANTES[variante], ler(variante)
    n = len(linhas)
    fig = plt.figure(figsize=mm(285, 95))
    grade = fig.add_gridspec(1, 4, width_ratios=[1, 1, 1, 4.2], left=0.1, right=0.995, top=0.9, bottom=0.2, wspace=0.14)
    eixos = [fig.add_subplot(grade[0, i]) for i in range(3)]
    nomes = [r["label"] for r in linhas]
    for k, (ax, (centro, baixo, alto), rotulo) in enumerate(zip(
            eixos,
            (("mcc", "mcc_low", "mcc_high"), ("p95_ms", "p95_low_ms", "p95_high_ms"), ("dpss_mib", "dpss_min_mib", "dpss_max_mib")),
            ("MCC on the test set", v["curta"], "ΔPSS vs null model (MiB)"))):
        for i, r in enumerate(linhas):
            ax.plot([r[baixo], r[alto]], [i, i], color=CINZA_ESC, lw=1.0, zorder=2, solid_capstyle="butt")
            for ponta in (baixo, alto):
                ax.plot([r[ponta]] * 2, [i - 0.17, i + 0.17], color=CINZA_ESC, lw=0.8, zorder=2)
            ax.plot(r[centro], i, marker="D" if r["point"] else "o", ms=6 if r["point"] else 5.5, mec=PRETO, mew=0.5,
                    mfc=AZUL if not r["point"] else (LARANJA if r["certain"] else "white"), ls="", zorder=3)
        ax.set_ylim(n - 0.5, -0.5)
        ax.set_yticks(range(n), nomes if k == 0 else [])
        ax.tick_params(axis="y", length=0)
        ax.spines["left"].set_visible(False)
        ax.grid(axis="x", color="#E6E6E6", lw=0.4)
        ax.set_axisbelow(True)
        ax.set_xlabel(rotulo)
        painel(ax, "abc"[k])
    eixo_log(eixos[1], v)
    eixos[2].set_xlim(-1, 13)
    if v["sla"]:
        eixos[1].axvline(SLA_MS, color=PRETO, lw=0.8, ls="--", zorder=1)
    ax = fig.add_subplot(grade[0, 3])
    ax.set_xlim(0, 1)
    ax.set_ylim(n - 0.5, -0.5)
    ax.axis("off")
    larguras = (22, 29, 23, 7, 5, 6)
    cabecalho = ("MCC [95% CI]", v["curta"] + " [95% CI]", "ΔPSS MiB [min, max]", "Point", "Eps", "Poss", "Cert")
    ax.set_title("".join(f"{c:<{w}}" for c, w in zip(cabecalho, larguras)) + cabecalho[-1],
                 loc="left", family="monospace", fontsize=6.2, fontweight="bold", pad=3)
    sim = lambda marcado: "yes" if marcado else "no"
    for i, r in enumerate(linhas):
        campos = (f"{r['mcc']:.4f} [{r['mcc_low']:.3f}, {r['mcc_high']:.3f}]",
                  f"{r['p95_ms']:.2f} [{r['p95_low_ms']:.2f}, {r['p95_high_ms']:.2f}]",
                  f"{r['dpss_mib']:.2f} [{r['dpss_min_mib']:.2f}, {r['dpss_max_mib']:.2f}]",
                  sim(r["point"]), sim(r["eps_not_dominated"]), sim(r["possible"]))
        ax.text(0, i, "".join(f"{c:<{w}}" for c, w in zip(campos, larguras)) + sim(r["certain"]), ha="left", va="center", family="monospace", fontsize=6.2)
    itens = [
        Line2D([], [], marker="D", color=PRETO, mfc=LARANJA, mew=0.5, ls="", ms=6, label="on the frontier in every case (Cert = yes)"),
        Line2D([], [], marker="D", color=PRETO, mfc="white", mew=0.5, ls="", ms=6, label="on the frontier at the point estimates only"),
        Line2D([], [], marker="o", color=PRETO, mfc=AZUL, mew=0.5, ls="", ms=5.5, label="dominated"),
        Line2D([], [], color=CINZA_ESC, lw=1.0, label="95% CI (MCC, p95); min to max (ΔPSS)"),
    ]
    fig.legend(handles=itens, loc="lower left", bbox_to_anchor=(0.06, 0.0), frameon=False, ncol=4, handlelength=1.4, columnspacing=1.6)
    salvar(fig, f"fig2-intervalos-{variante}")


def escrever_tabelas():  ## `tabelas.md`: os mesmos números das figuras, em pt-BR.
    texto = ["# Tabelas do Pareto exploratório (valores de cada figura)\n"]
    for variante, titulo in (("http", "Latência via HTTP (bateria do SLA de 13/11), 7 modelos"), ("inproc", "Latência em processo (bateria de 12/11), 7 modelos")):
        linhas = ler(variante)
        texto.append(f"\n## {titulo}\n")
        texto.append("| Modelo | MCC [IC 95%] | p95 (ms) [IC 95%] | ΔPSS (MiB) [mín, máx] | SLA (HTTP) | Fronteira (pontual) | ε (não dominado) | Possível | Certa | Dominado por |")
        texto.append("|---|---|---|---|---|---|---|---|---|---|")
        for r in linhas:
            sn = lambda marcado: "sim" if marcado else "não"
            texto.append(
                f"| {r['label']} | {pt(r['mcc'], 4)} [{pt(r['mcc_low'], 3)}; {pt(r['mcc_high'], 3)}] "
                f"| {pt(r['p95_ms'])} [{pt(r['p95_low_ms'])}; {pt(r['p95_high_ms'])}] "
                f"| {pt(r['dpss_mib'])} [{pt(r['dpss_min_mib'])}; {pt(r['dpss_max_mib'])}] | {r['sla_http']} "
                f"| {sn(r['point'])} | {sn(r['eps_not_dominated'])} | {sn(r['possible'])} | {sn(r['certain'])} | {r['dominated_by'].replace(';', ', ') or '-'} |")
    (AQUI / "tabelas.md").write_text("\n".join(texto) + "\n", encoding="utf-8")
    print("ok tabelas.md")


if __name__ == "__main__":
    for variante in VARIANTES:
        fig_projecoes(variante)
        fig_intervalos(variante)
        for qual in ("a", "b", "c"):
            if qual != "b" or variante == "http":  # o painel b não depende da latência: sai uma vez só
                fig_painel(variante, qual)
    escrever_tabelas()
