## Gera as figuras e o `tabelas.md` do SLA via HTTP a partir dos CSVs agregados em `dados/`.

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

## Paleta Okabe-Ito (segura para daltonismo); cada série também tem forma de marcador própria.
AZUL, VERMELHO, VERDE, LARANJA, ROSA, CELESTE, PRETO, CINZA = (
    "#0072B2", "#D55E00", "#009E73", "#E69F00", "#CC79A7", "#56B4E9", "#000000", "#BBBBBB")
SLA_MS = 10.0

plt.rcParams.update({
    "figure.facecolor": "white", "axes.facecolor": "white", "savefig.facecolor": "white",
    "font.family": "sans-serif", "font.sans-serif": ["Arial", "Liberation Sans", "DejaVu Sans"],
    "font.size": 8, "axes.labelsize": 8, "xtick.labelsize": 7.5, "ytick.labelsize": 7.5, "legend.fontsize": 7.5,
    "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6,
    "xtick.major.size": 2.5, "ytick.major.size": 2.5, "lines.linewidth": 1.1,
    "pdf.fonttype": 42, "ps.fonttype": 42, "axes.spines.top": False, "axes.spines.right": False,
})


def ler(nome):  ## Lê um CSV da pasta de dados como lista de dicionários.
    with open(DADOS / nome, encoding="utf-8") as f:
        return list(csv.DictReader(f))


def pt(x, casas=2):  ## Número com vírgula decimal.
    return f"{x:.{casas}f}".replace(".", ",")


def fmt_eixo(valor, _pos=None):  ## Rótulo de eixo com ponto decimal (as figuras estão em inglês).
    return f"{valor:g}"


def mm(largura, altura):  ## Tamanho da figura em polegadas, a partir de milímetros.
    return (largura / 25.4, altura / 25.4)


LAT = {(r["modelo"], r["endpoint"]): {k: v for k, v in r.items()} for r in ler("sla_latencias_agregado_ic.csv")}
DEC = {r["modelo"]: r for r in ler("sla_decomposicao.csv")}
REP = {(r["modelo"], r["endpoint"]): [float(r[f"rep{i}"]) for i in range(1, 6)] for r in ler("sla_p95_por_repeticao.csv")}
CANARIOS = ler("sla_canarios.csv")
EXEC = ler("sla_execucoes.csv")
ORDEM = sorted({m for m, _ in LAT}, key=lambda m: float(LAT[m, "predict"]["p95_ms"]))
MARCAS = dict(zip(ORDEM, "os^DvPX"))
CORES = dict(zip(ORDEM, [AZUL, VERMELHO, VERDE, LARANJA, ROSA, CELESTE, PRETO]))


def num(m, e, coluna):  ## Valor numérico de uma coluna da tabela de latências.
    return float(LAT[m, e][coluna])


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


def eixo_y(ax, rotulos):  ## Eixo categórico, de cima para baixo.
    ax.set_yticks(range(len(rotulos)), rotulos)
    ax.set_ylim(len(rotulos) - 0.5, -0.5)
    ax.tick_params(axis="y", length=0)
    ax.spines["left"].set_visible(False)


def painel(ax, letra):  ## Letra do painel, no canto superior esquerdo.
    ax.text(0, 1.04, f"({letra})", transform=ax.transAxes, fontsize=8.5, fontweight="bold")


def texto_linhas(ax, linhas, cabecalho):  ## Coluna de números exatos, uma linha por categoria, alinhada ao gráfico vizinho (mesmo eixo y).
    ax.set_xlim(0, 1)
    for i, s in enumerate(linhas):
        ax.text(0, i, s, ha="left", va="center", family="monospace", fontsize=6.4)
    ax.set_title(cabecalho, loc="left", family="monospace", fontsize=6.4, fontweight="bold", pad=3)
    ax.axis("off")


def limite(ax):  ## Linha tracejada do limite de 10 ms.
    ax.axvline(SLA_MS, color=PRETO, lw=0.8, ls="--")


def salvar(fig, nome):  ## Grava PDF (vetorial) e PNG (300 dpi) com fundo branco.
    for ext, kw in (("pdf", {}), ("png", {"dpi": 300})):
        fig.savefig(FIGURAS / f"{nome}.{ext}", **kw)
    plt.close(fig)
    print("ok", nome)


def marcador(forma, cor, rotulo):  ## Entrada de legenda para um ponto.
    return Line2D([], [], marker=forma, color=cor, ls="", ms=5, label=rotulo)


def fig_sla():  ## Figura 1: p50, p95 e p99 do /predict (a) e zoom do p95 de /predict e /predict-json (b), com os valores exatos ao lado.
    fig, axs = plt.subplots(2, 2, figsize=mm(225, 150), sharey="row", width_ratios=[1, 1.15], layout="constrained")
    (ax1, tx1), (ax2, tx2) = axs
    marcas = {"p50": (AZUL, "o", -0.24), "p95": (VERMELHO, "s", 0.0), "p99": (VERDE, "^", 0.24)}
    linhas = []
    for i, m in enumerate(ORDEM):
        ax1.hlines(i, num(m, "predict", "p95_ic_inf_ms"), num(m, "predict", "p95_ic_sup_ms"), color=VERMELHO, lw=1.4)
        ax1.hlines(i + 0.24, num(m, "predict", "p99_ic_inf_ms"), num(m, "predict", "p99_ic_sup_ms"), color=VERDE, lw=1.4)
        for q, (cor, forma, desloc) in marcas.items():
            ax1.plot(num(m, "predict", f"{q}_ms"), i + desloc, forma, color=cor, ms=4, mec="white", mew=0.5)
        linhas.append(f"{num(m, 'predict', 'p50_ms'):7.2f}{num(m, 'predict', 'p95_ms'):8.2f} "
                      f"[{num(m, 'predict', 'p95_ic_inf_ms'):7.2f};{num(m, 'predict', 'p95_ic_sup_ms'):7.2f}]"
                      f"{num(m, 'predict', 'p99_ms'):8.2f} "
                      f"[{num(m, 'predict', 'p99_ic_inf_ms'):7.2f};{num(m, 'predict', 'p99_ic_sup_ms'):7.2f}]")
    limite(ax1)
    eixo_y(ax1, ORDEM)
    eixo_x(ax1, "Time per request (ms)", "log", (5, 40), [5, 7, 10, 15, 20, 30])
    ax1.legend(handles=[marcador(f, c, q) for q, (c, f, _) in marcas.items()], loc="upper right", frameon=False)
    painel(ax1, "a")
    texto_linhas(tx1, linhas, f"/predict, ms; [ ] = 95% CI (p95: bootstrap ∪ t-interval)\n"
                              f"{'p50':>7}{'p95':>8} {'95% CI':^17}{'p99':>8} {'95% CI':^17}")
    perto = [m for m in ORDEM if num(m, "predict", "p95_ms") < 15]
    linhas = []
    for i, m in enumerate(perto):
        partes = []
        for e, cor, forma, desloc in (("predict", VERMELHO, "s", -0.15), ("predict_json", AZUL, "o", 0.15)):
            ax2.hlines(i + desloc, num(m, e, "p95_ic_inf_ms"), num(m, e, "p95_ic_sup_ms"), color=cor, lw=1.4)
            ax2.plot(num(m, e, "p95_ms"), i + desloc, forma, color=cor, ms=4, mec="white", mew=0.5)
            partes.append(f"{num(m, e, 'p95_ms'):7.2f} [{num(m, e, 'p95_ic_inf_ms'):6.2f};{num(m, e, 'p95_ic_sup_ms'):6.2f}]")
        linhas.append("   ".join(partes))
    limite(ax2)
    eixo_y(ax2, perto)
    eixo_x(ax2, "p95 time per request (ms)", limites=(6.5, 11), ticks=[7, 8, 9, 10, 11])
    ax2.legend(handles=[marcador("s", VERMELHO, "/predict (binary)"), marcador("o", AZUL, "/predict-json")],
               loc="lower left", frameon=False)
    painel(ax2, "b")
    texto_linhas(tx2, linhas, f"p95, ms; [ ] = 95% CI\n{'/predict':>7} {'95% CI':^15}   {'/predict-json':>7} {'95% CI':^15}")
    salvar(fig, "fig1-sla")


def fig_decomposicao():  ## Figura 2: de onde vem o p50 do /predict: piso do HTTP, modelo em processo e resto, com os valores exatos ao lado.
    fig, (ax, tx) = plt.subplots(1, 2, figsize=mm(190, 75), sharey=True, width_ratios=[1, 0.55], layout="constrained")
    partes = [("HTTP floor (/ping)", CINZA, lambda d: float(d["ping_p50_ms"])),
              ("Model in process", AZUL, lambda d: float(d["em_processo_p50_ms"])),
              ("Remainder", LARANJA, lambda d: float(d["predict_p50_ms"]) - float(d["ping_p50_ms"]) - float(d["em_processo_p50_ms"]))]
    esquerda = np.zeros(len(ORDEM))
    for nome, cor, f in partes:
        v = np.array([f(DEC[m]) for m in ORDEM])
        ax.barh(range(len(ORDEM)), v, left=esquerda, color=cor, height=0.62, label=nome)
        esquerda += v
    limite(ax)
    eixo_y(ax, ORDEM)
    eixo_x(ax, "Median time per request (ms)", limites=(0, 28), ticks=[0, 5, 10, 15, 20, 25])
    ax.legend(loc="upper right", frameon=False)
    linhas = []
    for m in ORDEM:
        d = DEC[m]
        ping, proc, tot = float(d["ping_p50_ms"]), float(d["em_processo_p50_ms"]), float(d["predict_p50_ms"])
        linhas.append(f"{ping:6.2f}{proc:8.2f}{tot - ping - proc:7.2f}{tot:9.2f}")
    texto_linhas(tx, linhas, f"p50, ms\n{'/ping':>6}{'model':>8}{'rest':>7}{'total':>9}")
    salvar(fig, "fig2-decomposicao")


def fig_deriva():  ## Figura 3: variação do p95 do /predict entre rodadas (a) e temperatura no início (b), com as tabelas dos valores.
    fig = plt.figure(figsize=mm(200, 170), layout="constrained")
    gs = fig.add_gridspec(3, 2, height_ratios=[2.2, 1.5, 0.75])
    ax1, ax2 = fig.add_subplot(gs[0, 0]), fig.add_subplot(gs[0, 1])
    at1, at2 = fig.add_subplot(gs[1, :]), fig.add_subplot(gs[2, :])
    rodadas = np.arange(1, 6)
    ax1.axhline(0, color=CINZA, lw=0.6)
    for m in ORDEM:
        v = np.array(REP[m, "predict"])
        ax1.plot(rodadas, 100 * (v / v[0] - 1), MARCAS[m] + "-", color=CORES[m], ms=4, mec="white", mew=0.5, lw=0.9)
    ax1.set_xticks(rodadas)
    ax1.set_xlabel("Round")
    ax1.set_ylabel("Change in p95 vs. round 1 (%)")
    painel(ax1, "a")
    estat = []
    for r in rodadas:
        t = [float(x["temp_inicio_C"]) for x in EXEC if int(x["rep"]) == r]
        estat.append((np.median(t), min(t), max(t)))
        ax2.plot([r] * len(t), t, "o", color=CINZA, ms=3.2, mec="white", mew=0.4)
        ax2.plot(r, np.median(t), "_", color=PRETO, ms=14, mew=1.6)
    ax2.set_xticks(rodadas)
    ax2.set_xlabel("Round")
    ax2.set_ylabel("Temperature at run start (°C)")
    painel(ax2, "b")
    for ax in (ax1, ax2):
        ax.grid(axis="y", color="#E6E6E6", lw=0.4)
        ax.set_axisbelow(True)
    celulas = []
    for m in ORDEM:
        v = REP[m, "predict"]
        celulas.append([f"{x:.2f} ({100 * (x / v[0] - 1):+.1f}%)" for x in v])
    for ax_t, cel, linhas, cols in ((at1, celulas, ORDEM, [f"Round {r}" for r in rodadas]),
                                    (at2, [[f"{e[k]:.1f}" for e in estat] for k in range(3)],
                                     ["Median (°C)", "Min (°C)", "Max (°C)"], [f"Round {r}" for r in rodadas])):
        ax_t.axis("off")
        tab = ax_t.table(cellText=cel, rowLabels=linhas, colLabels=cols, loc="center", cellLoc="center")
        tab.auto_set_font_size(False)
        tab.set_fontsize(7)
        tab.scale(1, 1.25)
    at1.set_title("p95 of /predict by round, ms (change vs. round 1)", fontsize=7.5, loc="left", pad=14)
    at2.set_title("Temperature at run start, by round", fontsize=7.5, loc="left", pad=14)
    fig.legend(handles=[marcador(MARCAS[m], CORES[m], m) for m in ORDEM], loc="outside lower center", ncol=7,
               frameon=False, columnspacing=1.0, handletextpad=0.2)
    salvar(fig, "fig3-deriva")


def hora(texto):  ## Horas decimais desde a meia-noite.
    h, m, s = (int(v) for v in texto.split(":"))
    return h + m / 60 + s / 3600


def fig_temperatura():  ## Figura 4: temperatura de cada uma das 35 execuções ao longo da bateria, com a temperatura final de cada uma.
    fig, ax = plt.subplots(figsize=mm(300, 95), layout="constrained")
    for k, r in enumerate(sorted(EXEC, key=lambda r: r["hora_inicio"])):
        m = r["modelo"]
        t1 = float(r["temp_fim_C"])
        ax.plot([hora(r["hora_inicio"]), hora(r["hora_fim"])], [float(r["temp_inicio_C"]), t1],
                color=CORES[m], lw=1.6, marker=MARCAS[m], ms=3.5, markevery=[1], solid_capstyle="round")
        ax.annotate(f"{t1:.1f}", (hora(r["hora_fim"]), t1), xytext=(0, 4 + 6 * (k % 3)), textcoords="offset points",
                    ha="center", fontsize=5.6)
    ax.axhline(80, color=PRETO, lw=0.8, ls=(0, (4, 3)))
    ax.set_xlim(18.4, 19.55)
    ax.set_ylim(45, 85)
    ax.xaxis.set_major_locator(FixedLocator([18.5, 18.75, 19, 19.25, 19.5]))
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{int(v)}:{int(round((v % 1) * 60)):02d}"))
    ax.set_xlabel("Time of day")
    ax.set_ylabel("Temperature (°C)")
    ax.grid(axis="y", color="#E6E6E6", lw=0.4)
    legenda = [marcador(MARCAS[m], CORES[m], m) for m in ORDEM]
    legenda.append(Line2D([], [], color=PRETO, lw=0.8, ls=(0, (4, 3)), label="80 °C"))
    fig.legend(handles=legenda, loc="outside lower center", ncol=8, frameon=False)
    salvar(fig, "fig4-temperatura")


def fig_temperatura_valores():  ## Figura 5 (complementar à 4): hora e temperatura exatas do início e do fim de cada execução.
    pos = {(r["modelo"], int(r["rep"])): r for r in EXEC}
    temp = np.array([[float(pos[m, k]["temp_inicio_C"]) for k in range(1, 6)] for m in ORDEM])
    cmap = matplotlib.colors.LinearSegmentedColormap.from_list("claro", plt.get_cmap("YlOrRd")(np.linspace(0, 0.65, 256)))
    fig, ax = plt.subplots(figsize=mm(180, 105), layout="constrained")
    im = ax.imshow(temp, cmap=cmap, vmin=50, vmax=75, aspect="auto")
    for i, m in enumerate(ORDEM):
        for j in range(5):
            r = pos[m, j + 1]
            ax.text(j, i, f"{float(r['temp_inicio_C']):.1f} → {float(r['temp_fim_C']):.1f} °C\n{r['hora_inicio']}–{r['hora_fim']}",
                    ha="center", va="center", fontsize=6.6, linespacing=1.5)
    ax.set_xticks(range(5), ["Round 1", "Round 2\n(reversed)", "Round 3", "Round 4\n(reversed)", "Round 5"])
    ax.set_yticks(range(7), ORDEM)
    ax.tick_params(length=0)
    for lado in ax.spines.values():
        lado.set_visible(False)
    ax.set_xticks(np.arange(-0.5, 5, 1), minor=True)
    ax.set_yticks(np.arange(-0.5, 7, 1), minor=True)
    ax.grid(which="minor", color="white", lw=1.2)
    ax.tick_params(which="minor", length=0)
    fig.colorbar(im, ax=ax, label="Temperature at run start (°C)", shrink=0.8)
    salvar(fig, "fig5-temperatura-valores")


def escrever_tabelas():  ## Grava o `tabelas.md` com os valores das figuras.
    L = ["# Valores das figuras", "",
         "Tempos em ms. IC de 95%: no p95, a união do IC bootstrap em blocos e do IC-t das repetições; no p99, o IC "
         "bootstrap. 5 repetições × 2.000 chamadas por modelo e endpoint. Latência **em loopback**, B = 1.", ""]

    def veredito(m):
        return DEC[m]["veredito_sla"]

    L += ["## Veredito do SLA, `/predict` (figura 1)", "",
          "| Modelo | p50 | p95 [IC] | p99 [IC] | Distância do p95 ao limite | Veredito pela regra | Leitura |", "|---|---|---|---|---|---|---|"]
    for m in ORDEM:
        d = (num(m, "predict", "p95_ms") - SLA_MS) / SLA_MS * 100
        leitura = "firme" if abs(d) >= 10 else "no limite"
        L.append(f"| {m} | {pt(num(m, 'predict', 'p50_ms'))} | {pt(num(m, 'predict', 'p95_ms'))} "
                 f"[{pt(num(m, 'predict', 'p95_ic_inf_ms'))}; {pt(num(m, 'predict', 'p95_ic_sup_ms'))}] | "
                 f"{pt(num(m, 'predict', 'p99_ms'))} [{pt(num(m, 'predict', 'p99_ic_inf_ms'))}; {pt(num(m, 'predict', 'p99_ic_sup_ms'))}] | "
                 f"{pt(d, 1)}% | {veredito(m)} | {leitura} |")
    L += ["", "A coluna \"Leitura\" é interpretação, não regra pré-registrada: \"firme\" = o p95 está a 10% ou mais do limite; "
          "qualquer corte entre 5% e 22% separa os mesmos grupos.", "",
          "## `/predict-json` (figura 1b)", "", "| Modelo | p95 [IC] | JSON − binário, p50 |", "|---|---|---|"]
    for m in ORDEM:
        L.append(f"| {m} | {pt(num(m, 'predict_json', 'p95_ms'))} [{pt(num(m, 'predict_json', 'p95_ic_inf_ms'))}; "
                 f"{pt(num(m, 'predict_json', 'p95_ic_sup_ms'))}] | {pt(float(DEC[m]['json_menos_predict_ms']))} |")
    L += ["", "## Decomposição do p50 (figura 2)", "",
          "| Modelo | `/ping` | Modelo em processo (bateria de 12/11) | Resto | `/predict` |", "|---|---|---|---|---|"]
    for m in ORDEM:
        d = DEC[m]
        resto = float(d["predict_p50_ms"]) - float(d["ping_p50_ms"]) - float(d["em_processo_p50_ms"])
        L.append(f"| {m} | {pt(float(d['ping_p50_ms']))} | {pt(float(d['em_processo_p50_ms']))} | {pt(resto)} | {pt(float(d['predict_p50_ms']))} |")
    L += ["", "O p50 em processo vem de outra bateria (outro dia, núcleos não fixados).", "",
          "## p95 do `/predict` por rodada e temperatura (figura 3)", "",
          "| Modelo | Rodada 1 | 2 | 3 | 4 | 5 | Variação 1 → 5 |", "|---|---|---|---|---|---|---|"]
    for m in ORDEM:
        v = REP[m, "predict"]
        L.append(f"| {m} | " + " | ".join(pt(x) for x in v) + f" | {pt(100 * (v[4] / v[0] - 1), 1)}% |")
    temps = [np.median([float(x["temp_inicio_C"]) for x in EXEC if int(x["rep"]) == r]) for r in range(1, 6)]
    L += ["", "Mediana da temperatura antes de cada execução, por rodada (°C): " + "; ".join(pt(t, 1) for t in temps) + ".", "",
          "## Canários (p50, ms)", "", "| Canário | Antes (mediana das 35 execuções) | Depois | Maior razão depois/antes |", "|---|---|---|---|"]
    for nome in ("cpu", "mem"):
        linhas = [r for r in CANARIOS if r["canario"] == nome]
        a = [float(r["p50_antes_ms"]) for r in linhas]
        d = [float(r["p50_depois_ms"]) for r in linhas]
        L.append(f"| {nome} | {pt(np.median(a))} | {pt(np.median(d))} | {pt(max(y / x for x, y in zip(a, d)), 3)} |")
    L += ["", "## Hora e temperatura de cada execução (figuras 4 e 5)", "",
          "Temperatura lida pelo `vcgencmd` antes de subir o servidor e depois de derrubá-lo (como na bateria de 12/11); "
          "`throttled` nas duas leituras.", "",
          "| Rodada | Modelo | Início | °C | Fim | °C | Subida | `throttled` |", "|---|---|---|---|---|---|---|---|"]
    for r in sorted(EXEC, key=lambda r: r["hora_inicio"]):
        t0, t1 = float(r["temp_inicio_C"]), float(r["temp_fim_C"])
        L.append(f"| {r['rep']} | {r['modelo']} | {r['hora_inicio']} | {pt(t0, 1)} | {r['hora_fim']} | {pt(t1, 1)} | "
                 f"{pt(t1 - t0, 1)} | {r['throttled_inicio']} → {r['throttled_fim']} |")
    (AQUI / "tabelas.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("ok tabelas.md")


fig_sla()
fig_decomposicao()
fig_deriva()
fig_temperatura()
fig_temperatura_valores()
escrever_tabelas()
