## Pareto final dos 7 modelos LowVariance: MCC no teste × p95 (em processo ou via HTTP em loopback) × ΔPSS.
## Grava `dados/`, `tabelas.md` e as figuras. Uso: uv run python analises-pi/pareto-final-2026-11-16/gerar_pareto.py

from pathlib import Path

import matplotlib
import matplotlib.ticker

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from edge_bench.isolated_round import HTTP, IN_PROCESS, NULL, by_process
from edge_bench.validation import bootstrap_stats
from mqtt_dos.analysis import flow_bootstrap
from mqtt_dos.artifacts import CODES
from mqtt_dos.data import POSITIVE_CLASS, load_raw
from mqtt_dos.flows import flow_key
from mqtt_dos.pareto import (
    frontier_probability,
    hypervolume,
    mcc_replicates,
    pareto_mask,
    practical_ties,
)

AQUI = Path(__file__).parent
RAIZ = AQUI.parents[1]
RUN = RAIZ / "outputs/paper_protocol"
BRUTOS = RUN / "device/rodada_final_sem_estresse"
RODADA = RAIZ / "analises-pi/rodada-final-sem-estresse-2026-11-15/dados"
DADOS, FIGURAS = AQUI / "dados", AQUI / "figuras"
MODELOS = ("DecisionTree", "LDA", "GradientBoosting", "GaussianNB", "QDA", "SVM", "RandomForest")
NOME_EM_INGLES = {
    "DecisionTree": "Decision tree",
    "LDA": "LDA",
    "GradientBoosting": "Gradient boosting",
    "GaussianNB": "Gaussian naive Bayes",
    "QDA": "QDA",
    "SVM": "SVM",
    "RandomForest": "Random forest",
}
VERSOES = {  ## parte da rodada → (nome da versão, rótulo em inglês)
    IN_PROCESS: ("em_processo", "in-process"),
    HTTP: ("http_loopback", "HTTP over loopback"),
}
EIXOS = {"maximize": ["mcc"], "minimize": ["p95_us", "delta_pss_mib"]}
MARGENS = {"mcc": (0.0, 0.005), "p95_us": (0.05, 5.0), "delta_pss_mib": (0.05, 1.0)}
N_REPLICAS, SEMENTE, BLOCO = 1000, 42, 29
ORCAMENTO_MIB = 512.0
LARANJA, AZUL, CINZA, PRETO = "#E69F00", "#0072B2", "#999999", "#000000"  ## Okabe-Ito
DESLOCAMENTO = {  ## posição do rótulo de cada ponto, em pontos de tela a partir do marcador
    "DecisionTree": (-60, 55),
    "GradientBoosting": (95, 55),
    "LDA": (-100, -60),
    "GaussianNB": (-80, -230),
    "QDA": (110, -300),
    "SVM": (70, 90),
    "RandomForest": (-110, -60),
}
TICKS_MS = (3, 4, 5, 6, 8, 10, 15, 20, 30)


def qualidade():  ## MCC e IC por fluxo do teste (do run) e, para o bootstrap, o rótulo, as predições e o fluxo de cada linha.
    teste = pd.read_csv(RUN / "test.csv").query("selector == 'LowVariance'").set_index("model")
    teste = teste.loc[list(MODELOS)]
    configs = [RUN / "configs" / f"LowVariance__{m}" for m in MODELOS]
    linhas = np.load(configs[0] / "test_index.npy")
    dos = CODES[POSITIVE_CLASS]
    is_dos = np.load(configs[0] / "y_test.npy") == dos
    previsto = np.stack([np.load(c / "y_pred_expected.npy") == dos for c in configs])
    fluxos = flow_key(load_raw()).iloc[linhas].to_numpy()
    for modelo, p in zip(
        MODELOS, previsto, strict=True
    ):  ## confere o IC do run com as mesmas linhas
        ic = flow_bootstrap(is_dos, p, fluxos, n_boot=2000, seed=SEMENTE)["mcc"]
        assert np.allclose(ic, teste.loc[modelo, ["mcc_low", "mcc_high"]].to_numpy(float))
    return teste, is_dos, previsto, fluxos


def latencias(
    parte,
):  ## As durações (processos × chamadas, µs) de cada modelo numa parte da rodada.
    reps = {}
    for config, _, cell in by_process(BRUTOS, parte):
        reps.setdefault(config.split("-", 1)[1], []).append(cell["durations_us"][0])
    return {m: np.array(reps[m]) for m in MODELOS}


def replicas_de_memoria(
    processos, rng
):  ## ΔPSS por réplica: mediana dos processos sorteados do modelo menos a do nulo.
    pss = processos.groupby("configuracao")["pss_mib"].apply(np.array)

    def mediana_sorteada(v):
        return np.median(v[rng.integers(len(v), size=(N_REPLICAS, len(v)))], axis=1)

    nulo = mediana_sorteada(pss[NULL])
    return np.column_stack([mediana_sorteada(pss[f"LowVariance-{m}"]) - nulo for m in MODELOS])


def figura(  ## MCC × p95 com IC, ΔPSS no tamanho do marcador, rótulos com seta e a regra "é MQTT"; a tabela vai em outra imagem.
    tabela, regra, rotulo, caminho
):
    fig, ax = plt.subplots(figsize=(15, 8.5))
    for modelo, r in tabela.iterrows():
        x, y = r["p95_us"] / 1e3, r["mcc"]
        ax.errorbar(
            x,
            y,
            xerr=[
                [(r["p95_us"] - r["p95_low_us"]) / 1e3],
                [(r["p95_high_us"] - r["p95_us"]) / 1e3],
            ],
            yerr=[[y - r["mcc_low"]], [r["mcc_high"] - y]],
            fmt="none",
            ecolor=CINZA,
            elinewidth=1,
            capsize=3,
            zorder=1,
        )
        ax.scatter(
            x,
            y,
            s=90 + 40 * max(r["delta_pss_mib"], 0),
            marker="D" if r["frontier"] else "o",
            color=LARANJA if r["frontier"] else AZUL,
            edgecolor=PRETO,
            linewidth=0.8,
            zorder=3,
        )
        ax.annotate(
            f"{NOME_EM_INGLES[modelo]}\n({x:.2f} ms; MCC {y:.3f})\nP(frontier) = {r['p_frontier']:.3f}",
            (x, y),
            xytext=DESLOCAMENTO[modelo],
            textcoords="offset points",
            ha="center",
            va="center",
            fontsize=9.5,
            bbox={"boxstyle": "round,pad=0.35", "fc": "white", "ec": PRETO, "lw": 0.8},
            arrowprops={"arrowstyle": "-", "color": PRETO, "lw": 0.8, "shrinkB": 7},
            zorder=4,
        )
    ax.axhline(regra, color=PRETO, linestyle="--", linewidth=1, zorder=0)
    ax.text(
        0.99,
        regra,
        f'"is MQTT" rule, MCC = {regra:.4f}',
        transform=ax.get_yaxis_transform(),
        ha="right",
        va="bottom",
        fontsize=9,
    )
    ax.set_xscale("log")
    ax.set_xlim(2.4, 30)
    ax.set_ylim(0.58, 1.03)
    ax.set_xticks([t for t in TICKS_MS if t < ax.get_xlim()[1]], minor=False)
    ax.set_xticks([], minor=True)
    ax.xaxis.set_major_formatter(matplotlib.ticker.FormatStrFormatter("%g"))
    ax.set_title(
        f"Empirical Pareto frontier: detection quality vs. p95 latency ({rotulo})", fontsize=15
    )
    ax.set_xlabel("p95 latency, batch of 1 (ms, log scale)", fontsize=12)
    ax.set_ylabel("MCC on the test set (95% CI, whole-flow bootstrap)", fontsize=12)
    ax.scatter(
        [], [], s=110, marker="D", color=LARANJA, edgecolor=PRETO, label="Pareto frontier (3 axes)"
    )
    ax.scatter([], [], s=90, marker="o", color=AZUL, edgecolor=PRETO, label="Dominated")
    for mib in (1, 5, 10):
        ax.scatter(
            [], [], s=90 + 40 * mib, color="white", edgecolor=PRETO, label=f"ΔPSS {mib} MiB"
        )
    ax.legend(loc="lower right", fontsize=9, labelspacing=1.3, borderpad=0.9)
    ax.grid(alpha=0.3, which="both")
    fig.tight_layout()
    fig.savefig(caminho, dpi=200)
    plt.close(fig)


def figura_tabela(  ## Os valores da figura, em imagem própria; as linhas da fronteira ficam em laranja claro.
    tabela, rotulo, caminho
):
    fig, ax = plt.subplots(figsize=(15, 4.2))
    ax.axis("off")
    celulas = [
        [
            NOME_EM_INGLES[m],
            f"{r['mcc']:.4f} [{r['mcc_low']:.4f}; {r['mcc_high']:.4f}]",
            f"{r['p95_us']:,.1f} [{r['p95_low_us']:,.1f}; {r['p95_high_us']:,.1f}]",
            f"{r['delta_pss_mib']:.2f}",
            "yes" if r["frontier"] else "no",
            f"{r['p_frontier']:.3f}",
            ", ".join(NOME_EM_INGLES[n] for n in r["eps_dominated_by"].split(", ") if n) or "-",
        ]
        for m, r in tabela.iterrows()
    ]
    t = ax.table(
        cellText=celulas,
        colLabels=[
            "Model",
            "MCC [95% CI]",
            f"p95 µs [95% CI], {rotulo}",
            "ΔPSS MiB",
            "Frontier",
            "P(frontier)",
            "ε-dominated by",
        ],
        colWidths=[0.15, 0.2, 0.24, 0.07, 0.07, 0.08, 0.19],
        loc="center",
        cellLoc="center",
    )
    t.auto_set_font_size(False)
    t.set_fontsize(10)
    t.scale(1, 1.8)
    for (linha, _), celula in t.get_celld().items():
        if linha == 0:
            celula.set_facecolor("#E6E6E6")
            celula.set_text_props(fontweight="bold")
        elif tabela["frontier"].iloc[linha - 1]:
            celula.set_facecolor("#FBE8C2")
    fig.tight_layout()
    fig.savefig(caminho, dpi=200)
    plt.close(fig)


def main():
    DADOS.mkdir(exist_ok=True)
    FIGURAS.mkdir(exist_ok=True)
    teste, is_dos, previsto, fluxos = qualidade()
    regra = float((teste["mcc"] - teste["delta_mcc_vs_rule"]).iloc[0])
    memoria = pd.read_csv(RODADA / "memoria_por_configuracao.csv").set_index("configuracao")
    processos = pd.read_csv(RODADA / "memoria_por_processo.csv")
    pss_nulo = float(memoria.loc[NULL, "pss_mib_mediana"])
    rng = np.random.default_rng(SEMENTE)
    replicas_mcc = mcc_replicates(is_dos, previsto, fluxos, n_boot=N_REPLICAS, seed=SEMENTE)
    replicas_mem = replicas_de_memoria(processos, rng)
    hipervolumes, saidas = [], {}
    for parte, (versao, rotulo) in VERSOES.items():
        por_config = pd.read_csv(RODADA / f"{parte}_por_configuracao.csv")
        por_config["model"] = por_config["configuracao"].str.split("-", n=1).str[1]
        lat = por_config.set_index("model").loc[list(MODELOS)]
        reps = latencias(parte)
        tabela = pd.DataFrame(
            {
                "n_eff_test_flows": teste["n_eff"],
                "mcc": teste["mcc"],
                "mcc_low": teste["mcc_low"],
                "mcc_high": teste["mcc_high"],
                "p95_us": lat["p95_us"],
                "p95_low_us": lat["p95_ic95_inferior_us"],
                "p95_high_us": lat["p95_ic95_superior_us"],
                "processes": lat["processos"],
                "delta_pss_mib": [
                    memoria.loc[f"LowVariance-{m}", "delta_pss_mib_mediana"] for m in MODELOS
                ],
            },
            index=pd.Index(MODELOS, name="model"),
        )
        for m in MODELOS:  ## o p95 dos dados brutos tem de bater com o da rodada
            assert np.isclose(np.percentile(reps[m], 95), tabela.loc[m, "p95_us"])
        replicas_lat = np.column_stack(
            [
                bootstrap_stats(reps[m], BLOCO, N_REPLICAS, SEMENTE + i)[:, 1]
                for i, m in enumerate(MODELOS)
            ]
        )
        tabela["frontier"] = pareto_mask(tabela, **EIXOS)
        tabela["p_frontier"] = frontier_probability(
            {"mcc": replicas_mcc, "p95_us": replicas_lat, "delta_pss_mib": replicas_mem}, **EIXOS
        )
        tabela["robust_frontier"] = tabela["p_frontier"] >= 0.5
        tabela = tabela.join(practical_ties(tabela, eps=MARGENS, **EIXOS))
        ideal = {"mcc": 1.0, "p95_us": 0.0, "delta_pss_mib": 0.0}
        referencia = {
            "mcc": regra,
            "p95_us": float(tabela["p95_us"].max()),
            "delta_pss_mib": ORCAMENTO_MIB - pss_nulo,
        }
        total = hypervolume(tabela, ideal=ideal, reference=referencia)
        tabela["hypervolume_contribution"] = [  ## o corte em 0 tira o −1e-17 do arredondamento
            max(0.0, total - hypervolume(tabela.drop(index=m), ideal=ideal, reference=referencia))
            for m in MODELOS
        ]
        hipervolumes.append(
            {"latency": versao, "hypervolume": total}
            | {f"reference_{k}": v for k, v in referencia.items()}
            | {f"ideal_{k}": v for k, v in ideal.items()}
        )
        tabela.to_csv(DADOS / f"pareto_{versao}.csv", float_format="%.6f")
        nome = f"mcc-por-latencia-{versao.replace('_', '-')}"
        figura(tabela, regra, rotulo, FIGURAS / f"{nome}.png")
        figura_tabela(tabela, rotulo, FIGURAS / f"tabela-de-valores-do-grafico-{nome}.png")
        saidas[versao] = tabela
    pd.DataFrame(hipervolumes).to_csv(DADOS / "hipervolume.csv", index=False, float_format="%.6f")
    escrever_tabelas(saidas, hipervolumes, regra, float(teste["n_eff"].iloc[0]))


def escrever_tabelas(
    saidas, hipervolumes, regra, n_eff
):  ## `tabelas.md` em pt-BR com os valores exatos.
    nomes = {"em_processo": "em processo", "http_loopback": "via HTTP em loopback"}
    linhas = [
        "# Pareto final: tabelas",
        "",
        f'Teste: n efetivo de Kish = {n_eff:.2f} fluxos. MCC da regra "é MQTT" no teste = {regra:.4f}.',
        f"P(fronteira): {N_REPLICAS} réplicas conjuntas, semente {SEMENTE}.",
        "",
    ]
    for versao, tabela in saidas.items():
        linhas += [
            f"## Latência {nomes[versao]}",
            "",
            (
                "| Modelo | MCC [IC95%] | p95 µs [IC95%] | ΔPSS MiB | Fronteira | P(fronteira) | "
                "ε-dominado por | Empata com | Contribuição ao hipervolume |"
            ),
            "|---|---|---|---|---|---|---|---|---|",
        ]
        for m, r in tabela.iterrows():
            linhas.append(
                f"| {m} | {r['mcc']:.4f} [{r['mcc_low']:.4f}; {r['mcc_high']:.4f}] "
                f"| {r['p95_us']:.1f} [{r['p95_low_us']:.1f}; {r['p95_high_us']:.1f}] "
                f"| {r['delta_pss_mib']:.2f} | {'sim' if r['frontier'] else 'não'} "
                f"| {r['p_frontier']:.3f} | {r['eps_dominated_by'] or '—'} "
                f"| {r['tied_with'] or '—'} | {r['hypervolume_contribution']:.6f} |"
            )
        linhas.append("")
    linhas += ["## Hipervolume", "", "| Latência | Hipervolume | Referência de latência (µs) |"]
    linhas.append("|---|---|---|")
    for h in hipervolumes:
        linhas.append(
            f"| {nomes[h['latency']]} | {h['hypervolume']:.6f} | {h['reference_p95_us']:.1f} |"
        )
    referencia_mem = hipervolumes[0]["reference_delta_pss_mib"]
    linhas += ["", f"Referência de memória: ΔPSS = {referencia_mem:.2f} MiB.", ""]
    (AQUI / "tabelas.md").write_text("\n".join(linhas), encoding="utf-8")


if __name__ == "__main__":
    main()
