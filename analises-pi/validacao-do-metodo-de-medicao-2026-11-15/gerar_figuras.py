## Gera as figuras (PNG, 300 dpi, texto em inglês, sem título interno) e o `tabelas.md` a partir dos CSVs de `dados/`.
## Uso: uv run python analises-pi/validacao-do-metodo-de-medicao-2026-11-15/gerar_figuras.py

import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

AQUI = Path(__file__).parent
DADOS = AQUI / "dados"
FIGURAS = AQUI / "figuras"
FIGURAS.mkdir(exist_ok=True)

## Paleta Okabe-Ito.
AZUL, LARANJA, VERMELHO, VERDE, CELESTE, CINZA, PRETO = (
    "#0072B2", "#E69F00", "#D55E00", "#009E73", "#56B4E9", "#999999", "#000000",
)  # fmt: skip
ARVORE, FLORESTA = "LowVariance-DecisionTree", "LowVariance-RandomForest"
NOME_CURTO = {ARVORE: "Decision tree", FLORESTA: "Random forest"}

plt.rcParams.update({
    "figure.facecolor": "white", "axes.facecolor": "white", "savefig.facecolor": "white",
    "font.family": "sans-serif", "font.sans-serif": ["Arial", "Liberation Sans", "DejaVu Sans"],
    "font.size": 8.5, "axes.labelsize": 8.5, "xtick.labelsize": 8, "ytick.labelsize": 8,
    "legend.fontsize": 8, "axes.linewidth": 0.6, "axes.spines.top": False, "axes.spines.right": False,
})  # fmt: skip


def ler(nome):  ## Lê um CSV de `dados/` como lista de dicionários.
    with open(DADOS / nome, encoding="utf-8") as f:
        return list(csv.DictReader(f))


def salvar(fig, nome):  ## Salva a figura em PNG de 300 dpi e a fecha.
    fig.savefig(FIGURAS / nome, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print("figura", nome)


def pt(x, casas=2, sinal=False):  ## Número com vírgula decimal, para o `tabelas.md`.
    return f"{x:+.{casas}f}".replace(".", ",") if sinal else f"{x:.{casas}f}".replace(".", ",")


def en(x, casas=2, sinal=False):  ## Número com ponto decimal, para as figuras.
    return f"{x:+.{casas}f}" if sinal else f"{x:.{casas}f}"


def pontos(ax, x, ys, cor, largura=0.12, seed=1):  ## Pontos de um grupo com um pequeno espalhamento horizontal fixo.
    jitter = np.random.default_rng(seed).uniform(-largura, largura, len(ys))
    ax.scatter(x + jitter, ys, s=22, color=cor, alpha=0.85, edgecolor="white", linewidth=0.4, zorder=3)


def mediana(ax, x, ys, texto, cor=PRETO, dx=0.42):  ## Traço da mediana com o valor exato escrito ao lado (esquerda no grupo 0, direita nos demais).
    m = float(np.median(ys))
    ax.hlines(m, x - 0.3, x + 0.3, color=cor, linewidth=1.6, zorder=4)
    if texto:
        esquerda = x == 0
        ax.text(x - dx if esquerda else x + dx, m, texto, va="center", ha="right" if esquerda else "left", fontsize=8, color=cor)
    return m


def fig_mesmo_processo_vs_novo():  ## Figura 1: o p95 por unidade, mesmo processo contra processo novo, nos dois modelos.
    linhas = ler("mesmo-processo-vs-processo-novo.csv")
    fig, eixos = plt.subplots(1, 2, figsize=(9.6, 3.9))
    for ax, modelo, fator, unidade in zip(eixos, (ARVORE, FLORESTA), (1, 1000), ("µs", "ms")):
        med = {}
        for i, (grupo, cor) in enumerate((("mesmo processo", AZUL), ("processo novo", LARANJA))):
            ys = [float(r["p95_us"]) / fator for r in linhas if r["modelo"] == modelo and r["grupo"] == grupo]
            pontos(ax, i, ys, cor, seed=i)
            med[grupo] = mediana(ax, i, ys, f"median {en(np.median(ys), 3 if fator == 1000 else 1)} {unidade}\n(n = {len(ys)})", cor)
        d = 100 * (med["mesmo processo"] - med["processo novo"]) / med["processo novo"]
        ax.set_xlim(-1.45, 2.05)
        ax.set_xticks([0, 1], ["same process\n(5 loops in 1 process)", "new process\n(1 loop per process)"])
        ax.set_ylabel(f"p95 latency of one unit ({unidade})")
        ax.set_title(f"{NOME_CURTO[modelo]}: difference {en(d, 2, True)}% (limit ±5%)", fontsize=8.5, loc="left")
    fig.tight_layout()
    salvar(fig, "1-mesmo-processo-vs-processo-novo.png")


def fig_custo_do_medidor():  ## Figura 2: o p95 pareado com e sem o medidor de memória e a diferença por percentil.
    linhas = ler("custo-do-medidor-de-memoria.csv")
    fig, (a, b) = plt.subplots(1, 2, figsize=(9.6, 3.9), gridspec_kw={"width_ratios": [1.2, 1]})
    for r in linhas:
        a.plot([0, 1], [float(r["p95_sem_us"]), float(r["p95_com_us"])], color=CINZA, linewidth=0.8, zorder=2)
    pontos(a, 0, [float(r["p95_sem_us"]) for r in linhas], AZUL, 0.0)
    pontos(a, 1, [float(r["p95_com_us"]) for r in linhas], LARANJA, 0.0)
    m_sem = mediana(a, 0, [float(r["p95_sem_us"]) for r in linhas], "", AZUL)
    m_com = mediana(a, 1, [float(r["p95_com_us"]) for r in linhas], "", LARANJA)
    a.text(-0.34, m_sem, f"median {en(m_sem, 1)} µs", va="center", ha="right", fontsize=8, color=AZUL)
    a.text(1.34, m_com, f"median {en(m_com, 1)} µs", va="center", fontsize=8, color=LARANJA)
    a.set_xlim(-1.5, 2.2)
    a.set_xticks([0, 1], ["memory sampler off", "memory sampler on"])
    a.set_ylabel("p95 latency of one process (µs)")
    a.set_ylim(3560, 3860)
    a.text(0.02, 0.97, "each gray line = one block (a pair of processes)", transform=a.transAxes, fontsize=7.5, va="top")
    diffs = {q: float(np.median([float(r[f"p{q}_com_us"]) - float(r[f"p{q}_sem_us"]) for r in linhas])) for q in (50, 95, 99)}
    barras = b.bar(["p50", "p95", "p99"], list(diffs.values()), color=[CELESTE, LARANJA, VERMELHO], width=0.55, zorder=3)
    for barra, v in zip(barras, diffs.values()):
        b.text(barra.get_x() + barra.get_width() / 2, v + (45 if v < 73 and v > 30 else 15), f"{en(v, 1, True)} µs", ha="center", fontsize=8.5)
    b.axhline(73.19, color=PRETO, linestyle="--", linewidth=0.9, label="limit on the p95 difference: 73.2 µs")
    b.legend(loc="upper left", frameon=False)
    b.set_ylabel("median paired difference, sampler on − off (µs)")
    b.set_ylim(0, 980)
    fig.tight_layout()
    salvar(fig, "2-custo-do-medidor-de-memoria.png")


def fig_pico_amostrado_vs_contador():  ## Figura 3: por processo, a primeira amostra, o máximo amostrado e o pico do contador (MiB).
    linhas = ler("pico-amostrado-vs-contador.csv")
    fig, ax = plt.subplots(figsize=(7.4, 3.9))
    series = (
        ("first_sample", "first sample of the window", CELESTE, "o", -0.18),
        ("maximo_amostrado_mib", "largest sampled value", AZUL, "s", 0.0),
        ("pico_do_contador_mib", "system peak counter", LARANJA, "D", 0.18),
    )  # fmt: skip
    for chave, rotulo, cor, marcador, dx in series:
        coluna = "primeira_amostra_mib" if chave == "first_sample" else chave
        ys = [float(r[coluna]) for r in linhas]
        ax.scatter(np.arange(3) + dx, ys, s=46, color=cor, marker=marcador, label=rotulo, zorder=3, edgecolor="white", linewidth=0.5)
        for i, y in enumerate(ys):
            ax.text(i + dx, y + (0.02 if chave != "maximo_amostrado_mib" else -0.045), en(y, 3), ha="center", fontsize=7.5, color=cor)
    for i, r in enumerate(linhas):
        ax.text(i, 90.0, f"gap {en(float(r['lacuna_pct']), 2)}%\n{r['amostras']} samples", ha="center", fontsize=7.5)
    ax.set_xticks(range(3), [r["processo"].replace("processo", "process") for r in linhas])
    ax.set_ylabel("memory of the worker cgroup (MiB)")
    ax.set_ylim(89.94, 90.62)
    ax.set_xlim(-0.5, 2.5)
    ax.legend(loc="upper left", frameon=False, ncol=1)
    fig.tight_layout()
    salvar(fig, "3-pico-amostrado-vs-contador.png")


def fig_zerar_contador():  ## Figura 4: as leituras da célula que aloca, zera e aloca de novo (MiB).
    linhas = ler("zerar-contador-de-pico.csv")
    ingles = [
        "1. memory before allocating (reference)",
        "2. peak after allocating 100 MiB",
        "3. current memory after freeing and resetting",
        "4. peak right after the reset",
        "5. peak after allocating 30 MiB more",
        "6. peak read by a new descriptor (not reset)",
    ]
    cores = [CINZA, LARANJA, CINZA, AZUL, AZUL, VERMELHO]
    valores = [float(r["valor_mib"]) for r in linhas]
    fig, ax = plt.subplots(figsize=(8.4, 3.9))
    barras = ax.barh(range(6), valores, color=cores, height=0.62, zorder=3)
    for barra, v in zip(barras, valores):
        ax.text(v + 2, barra.get_y() + barra.get_height() / 2, f"{en(v, 1)} MiB", va="center", fontsize=8.5)
    ax.set_yticks(range(6), ingles)
    ax.invert_yaxis()
    ax.set_xlim(0, 235)
    ax.set_xlabel("memory of the worker cgroup (MiB)")
    fig.tight_layout()
    salvar(fig, "4-zerar-contador-de-pico.png")


def fig_svm_threads():  ## Figura 5: o p50 de cada processo do SVM com 1 e 4 threads, nos dois tamanhos de lote.
    linhas = ler("svm-1-vs-4-threads.csv")
    fig, eixos = plt.subplots(1, 2, figsize=(9.6, 3.9))
    for ax, lote, fator, unidade in zip(eixos, ("1", "1024"), (1000, 1000), ("ms", "ms")):
        med = {}
        for i, (th, cor) in enumerate((("1", AZUL), ("4", LARANJA))):
            ys = [float(r["p50_us"]) / fator for r in linhas if r["lote_linhas_por_chamada"] == lote and r["threads"] == th]
            pontos(ax, i, ys, cor, seed=i)
            med[th] = mediana(ax, i, ys, f"median {en(np.median(ys), 3)} {unidade}\n(n = {len(ys)})", cor)
        d = 100 * (med["4"] - med["1"]) / med["1"]
        ax.set_xlim(-1.45, 2.05)
        ax.set_xticks([0, 1], ["1 thread", "4 threads"])
        ax.set_ylabel(f"p50 latency of one process ({unidade})")
        rotulo = "1 row per call" if lote == "1" else "1,024 rows per call"
        ax.set_title(f"{rotulo}: difference {en(d, 2, True)}% (limit ±5%)", fontsize=8.5, loc="left")
    fig.tight_layout()
    salvar(fig, "5-svm-1-vs-4-threads.png")


def fig_repeticoes_necessarias():  ## Figura 6: a meia-largura do IC do p95 por número de processos, com o limite de 1,0%.
    linhas = ler("repeticoes-necessarias-para-o-ic.csv")
    fig, eixos = plt.subplots(1, 2, figsize=(9.8, 4.0), sharey=True)
    for ax, modelo in zip(eixos, (ARVORE, FLORESTA)):
        sub = [r for r in linhas if r["modelo"] == modelo]
        x = [int(r["processos_R"]) for r in sub]
        media = [float(r["meia_largura_media_pct"]) for r in sub]
        pior = [float(r["meia_largura_pior_pct"]) for r in sub]
        ax.plot(x, media, "-o", color=AZUL, label="mean over subsets (decides)", zorder=3)
        ax.plot(x, pior, "--s", color=VERMELHO, label="worst subset", zorder=3)
        ## Deslocamento (dx, dy, alinhamento) dos rótulos que, na posição padrão, esbarrariam numa linha ou noutro rótulo.
        azul = {(ARVORE, 3): (0.3, -0.04, "left"), (FLORESTA, 3): (0, -0.2, "center")}
        verm = {(ARVORE, 4): (0.3, -0.04, "left"), (FLORESTA, 4): (0, 0.13, "center")}
        for xi, m, p in zip(x, media, pior):
            dx, dy, al = azul.get((modelo, xi), (0, -0.17, "center"))
            ax.text(xi + dx, m + dy, en(m, 3), ha=al, fontsize=7.5, color=AZUL)
            if xi != 10:
                dx, dy, al = verm.get((modelo, xi), (0, 0.1, "center"))
                ax.text(xi + dx, p + dy, en(p, 2), ha=al, fontsize=7.5, color=VERMELHO)
        ax.axhline(1.0, color=PRETO, linewidth=0.9)
        ax.text(10.3, 1.04, "limit 1.0%", ha="right", fontsize=8)
        ax.set_xticks(x)
        ax.set_xlabel("number of processes (R) used for the interval")
        ax.set_ylim(0, 3.6)
        ax.set_title(NOME_CURTO[modelo], fontsize=8.5, loc="left")
    eixos[0].set_ylabel("half-width of the p95 interval (% of the p95)")
    eixos[0].legend(loc="upper right", frameon=False)
    fig.tight_layout()
    salvar(fig, "6-repeticoes-necessarias-para-o-ic.png")


def fig_p95_por_processo():  ## Figura 7: o p95 de cada processo da calibração, árvore e RandomForest (escala logarítmica).
    linhas = ler("p95-por-processo.csv")
    fig, ax = plt.subplots(figsize=(6.4, 4.0))
    for i, (modelo, cor) in enumerate(((ARVORE, AZUL), (FLORESTA, VERMELHO))):
        ys = [float(r["p95_ms"]) for r in linhas if r["modelo"] == modelo]
        pontos(ax, i, ys, cor, seed=i)
        mediana(ax, i, ys, f"median {en(np.median(ys), 2)} ms\n(n = {len(ys)})", cor)
    ax.set_yscale("log")
    ax.set_yticks([3, 5, 10, 20, 30], ["3", "5", "10", "20", "30"])
    ax.minorticks_off()
    ax.set_ylim(2.8, 32)
    ax.set_xlim(-1.45, 2.05)
    ax.set_xticks([0, 1], ["Decision tree", "Random forest"])
    ax.set_ylabel("p95 latency of one process, in process (ms)")
    fig.tight_layout()
    salvar(fig, "7-p95-por-processo.png")


def tabelas():  ## Escreve o `tabelas.md` com os mesmos números das figuras (pt-BR).
    out = ["# Tabelas da validação do método de medição (2026-11-15)\n"]
    out.append("Gerado por `gerar_figuras.py` a partir de `dados/`. Tempos em µs, salvo onde estiver dito.\n")
    dec = ler("decisoes.csv")
    out.append("## 1. Decisões (uma linha por experimento e modelo)\n")
    out.append("| Experimento | Modelo / caso | O que se mediu | Valor | Limite | Veredito | Efeito no protocolo |")
    out.append("|---|---|---|---|---|---|---|")
    for r in dec:
        campos = [r[k].replace("|", "\\|") for k in ("experimento", "configuracao", "o_que_se_mediu", "valor", "limite", "veredito", "efeito_no_protocolo")]
        out.append("| " + " | ".join(campos) + " |")

    out.append("\n## 2. Mesmo processo × processo novo: p95 por unidade (µs)\n")
    out.append("| Modelo | Grupo | n | Mediana | Mínimo | Máximo |")
    out.append("|---|---|---|---|---|---|")
    por = ler("mesmo-processo-vs-processo-novo.csv")
    for modelo in (ARVORE, FLORESTA):
        for grupo in ("mesmo processo", "processo novo"):
            ys = [float(r["p95_us"]) for r in por if r["modelo"] == modelo and r["grupo"] == grupo]
            out.append(f"| {modelo} | {grupo} | {len(ys)} | {pt(np.median(ys), 1)} | {pt(min(ys), 1)} | {pt(max(ys), 1)} |")

    out.append("\n## 3. Custo do medidor de memória: p95 por bloco (µs)\n")
    out.append("| Bloco | p95 sem medidor | p95 com medidor | Diferença |")
    out.append("|---|---|---|---|")
    for r in ler("custo-do-medidor-de-memoria.csv"):
        a, b = float(r["p95_sem_us"]), float(r["p95_com_us"])
        out.append(f"| {r['bloco']} | {pt(a, 1)} | {pt(b, 1)} | {pt(b - a, 1, True)} |")

    out.append("\n## 4. Pico de memória: amostrado × contador (MiB)\n")
    out.append("| Processo | Primeira amostra | Máximo amostrado | Pico do contador | Diferença | Amostras |")
    out.append("|---|---|---|---|---|---|")
    for r in ler("pico-amostrado-vs-contador.csv"):
        out.append(f"| {r['processo']} | {pt(float(r['primeira_amostra_mib']), 3)} | {pt(float(r['maximo_amostrado_mib']), 3)} | {pt(float(r['pico_do_contador_mib']), 3)} | {pt(float(r['lacuna_pct']), 2)}% | {r['amostras']} |")

    out.append("\n## 5. Zerar o contador de pico (MiB)\n")
    out.append("| Leitura | Valor |")
    out.append("|---|---|")
    for r in ler("zerar-contador-de-pico.csv"):
        out.append(f"| {r['leitura']} | {pt(float(r['valor_mib']), 1)} |")

    out.append("\n## 6. SVM com 1 × 4 threads (ms)\n")
    out.append("| Linhas por chamada | Threads | n | Mediana do p50 | Mediana do p95 |")
    out.append("|---|---|---|---|---|")
    svm = ler("svm-1-vs-4-threads.csv")
    for lote in ("1", "1024"):
        for th in ("1", "4"):
            sub = [r for r in svm if r["lote_linhas_por_chamada"] == lote and r["threads"] == th]
            p50 = np.median([float(r["p50_us"]) for r in sub]) / 1000
            p95 = np.median([float(r["p95_us"]) for r in sub]) / 1000
            out.append(f"| {lote} | {th} | {len(sub)} | {pt(p50, 3)} | {pt(p95, 3)} |")

    out.append("\n## 7. Repetições necessárias para o intervalo de confiança\n")
    out.append("Meia-largura do IC 95% do p95, em % do p95. Limite: 1,0%. A decisão usa a **média**.\n")
    out.append("| Modelo | Processos (R) | Subconjuntos | Meia-largura média | Meia-largura do pior |")
    out.append("|---|---|---|---|---|")
    for r in ler("repeticoes-necessarias-para-o-ic.csv"):
        out.append(f"| {r['modelo']} | {r['processos_R']} | {r['subconjuntos']} | {pt(float(r['meia_largura_media_pct']), 3)}% | {pt(float(r['meia_largura_pior_pct']), 3)}% |")

    out.append("\n## 8. p95 por processo (ms, em processo)\n")
    out.append("| Modelo | n | Mediana | Mínimo | Máximo |")
    out.append("|---|---|---|---|---|")
    p95 = ler("p95-por-processo.csv")
    for modelo in (ARVORE, FLORESTA):
        ys = [float(r["p95_ms"]) for r in p95 if r["modelo"] == modelo]
        out.append(f"| {modelo} | {len(ys)} | {pt(np.median(ys), 2)} | {pt(min(ys), 2)} | {pt(max(ys), 2)} |")

    out.append("\n## 9. Condições da bateria\n")
    out.append("| Experimento | Células válidas | Temperatura mín. (°C) | Temperatura máx. (°C) | Minutos somados |")
    out.append("|---|---|---|---|---|")
    for r in ler("condicoes-da-bateria.csv"):
        out.append(f"| {r['experimento']} | {r['celulas_validas']} | {pt(float(r['temp_min_c']), 1)} | {pt(float(r['temp_max_c']), 1)} | {pt(float(r['minutos_somados']), 1)} |")
    (AQUI / "tabelas.md").write_text("\n".join(out) + "\n", encoding="utf-8")
    print("tabelas.md")


if __name__ == "__main__":
    fig_mesmo_processo_vs_novo()
    fig_custo_do_medidor()
    fig_pico_amostrado_vs_contador()
    fig_zerar_contador()
    fig_svm_threads()
    fig_repeticoes_necessarias()
    fig_p95_por_processo()
    tabelas()
