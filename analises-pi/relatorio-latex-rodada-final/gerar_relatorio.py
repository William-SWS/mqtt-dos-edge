import inspect
import json
import re
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from edge_bench.isolated_round import analyze
from mqtt_dos.choice import choose_selector
from scipy import stats

AQUI = Path(__file__).resolve().parent
RAIZ = AQUI.parents[1]
RUN = RAIZ / "outputs/paper_protocol"
CHOICE = RUN / "choice"
BRUTO = RUN / "device/rodada_final_sem_estresse"
RODADA = RAIZ / "analises-pi/rodada-final-sem-estresse-2026-11-15/dados"
PARETO = RAIZ / "analises-pi/pareto-final-2026-11-16/dados"
VALIDACAO = RAIZ / "analises-pi/validacao-do-metodo-de-medicao-2026-11-15/dados"
FIGURAS = AQUI / "figuras"
TABELAS = AQUI / "tabelas"

ORDEM = ["DecisionTree", "LDA", "GradientBoosting", "GaussianNB", "QDA", "SVM", "RandomForest"]
EN = {
    "DecisionTree": "Decision tree",
    "LDA": "LDA",
    "GradientBoosting": "Gradient boosting",
    "GaussianNB": "Gaussian naive Bayes",
    "QDA": "QDA",
    "SVM": "SVM",
    "RandomForest": "Random forest",
}
SELETORES = ["LowVariance", "ANOVA", "MutualInformation", "Lasso", "LinearSVC", "ExtraTrees"]
SEL_EN = {
    "LowVariance": "Low variance",
    "ANOVA": "ANOVA",
    "MutualInformation": "Mutual information",
    "Lasso": "Lasso",
    "LinearSVC": "Linear SVC",
    "ExtraTrees": "Extra trees",
}
ARVORES = ["DecisionTree", "RandomForest", "GradientBoosting"]
PRETO, LARANJA, CEU, VERDE, AMARELO, AZUL, VERMELHAO, ROXO = (
    "#000000", "#E69F00", "#56B4E9", "#009E73", "#F0E442", "#0072B2", "#D55E00", "#CC79A7"
)
COR_SELETOR = dict(zip(SELETORES, [LARANJA, AZUL, VERDE, VERMELHAO, ROXO, CEU]))
plt.rcParams.update({"figure.dpi": 200, "savefig.dpi": 200, "font.size": 9, "axes.grid": True,
                     "grid.alpha": 0.3, "axes.axisbelow": True})
VALORES: dict[str, str] = {}


def br(x: float, casas: int = 2, sinal: bool = False) -> str:  ## Número em pt-BR para LaTeX (vírgula decimal, ponto de milhar).
    s = f"{x:+,.{casas}f}" if sinal else f"{x:,.{casas}f}"
    s = s.replace(",", "X").replace(".", ",").replace("X", ".")
    return s.replace("-", r"\textminus{}")


def ic(v: float, lo: float, hi: float, casas: int = 2) -> str:  ## "valor [inferior; superior]".
    return f"{br(v, casas)} [{br(lo, casas)}; {br(hi, casas)}]"


def valor(nome: str, texto) -> None:  ## Registra um número citado no texto como macro LaTeX.
    assert nome.isalpha(), nome
    VALORES[nome] = str(texto)


def tabela(nome: str, colunas: str, cabecalho: list[str], linhas: list[list[str]], tamanho=r"\small") -> None:  ## Grava um tabular booktabs.
    cabecalho = [rf"\makecell{{{h}}}" if r"\\" in h else h for h in cabecalho]
    corpo = [tamanho, r"\setlength{\tabcolsep}{4pt}", r"\begin{adjustbox}{max width=\linewidth}",
             rf"\begin{{tabular}}{{{colunas}}}", r"\toprule", " & ".join(cabecalho) + r" \\", r"\midrule"]
    corpo += [(r"\midrule" if linha == ["--"] else " & ".join(linha) + r" \\") for linha in linhas]
    corpo += [r"\bottomrule", r"\end{tabular}", r"\end{adjustbox}"]
    (TABELAS / f"{nome}.tex").write_text("\n".join(corpo) + "\n")


def salvar(fig, nome: str) -> None:  ## Grava a figura em PNG, 200 dpi.
    fig.savefig(FIGURAS / f"{nome}.png", bbox_inches="tight")
    plt.close(fig)


def rotulo_em_caixa(ax, texto, xy, xytext) -> None:  ## Rótulo em caixa com seta, como no Pareto final.
    ax.annotate(texto, xy, xytext=xytext, textcoords="offset points", fontsize=7, va="center",
                bbox={"boxstyle": "round,pad=0.3", "fc": "white", "ec": PRETO, "lw": 0.6},
                arrowprops={"arrowstyle": "-", "color": PRETO, "lw": 0.6}, zorder=5)


def modelo_de(config: str) -> str:  ## "LowVariance-SVM" -> "SVM".
    return config.split("-", 1)[1] if config.startswith("LowVariance-") else config


# ---------------------------------------------------------------- cenário e protocolo
def cenario() -> pd.DataFrame:  ## Partes do split, classes do teste e qualidade dos 7 modelos.
    manifest = json.loads((RUN / "manifest.json").read_text())
    partes = manifest["parts"]
    nomes = {"tune": "Ajuste", "validation": "Validação", "test": "Teste"}
    total = sum(p["rows"] for p in partes.values())
    tabela("particoes", "lrrrr", ["Parte", "Pacotes", "\\% dos pacotes", "Fluxos", "Fluxos efetivos (Kish)"],
           [[nomes[k], br(p["rows"], 0), br(100 * p["rows"] / total, 1), br(p["flows"], 0),
             br(p["n_eff"], 1)] for k, p in partes.items()])
    valor("nTotalPacotes", br(total, 0))
    valor("nTestePacotes", br(partes["test"]["rows"], 0))
    valor("nTesteFluxos", br(partes["test"]["flows"], 0))
    valor("nTesteEfetivo", br(partes["test"]["n_eff"], 2))
    valor("nValidacaoEfetivo", br(partes["validation"]["n_eff"], 1))
    valor("kLowVariance", manifest["k_low_variance"])
    campos = manifest["features_by_selector"]["LowVariance"]
    assert len(campos) == manifest["k_low_variance"]
    valor("camposLowVariance", ", ".join(rf"\texttt{{{c.replace('_', chr(92) + '_')}}}" for c in campos))
    valor("nModelos", len(manifest["config"]["models"]))
    valor("nSeletores", len(manifest["config"]["selectors"]))
    valor("nTrials", manifest["config"]["n_trials"])
    valor("nDobras", manifest["config"]["cv_folds"])
    valor("nBootSeletor", br(inspect.signature(choose_selector).parameters["n_boot"].default, 0))
    valor("versaoSklearn", manifest["versions"]["scikit-learn"])

    teste = pd.read_csv(RUN / "test.csv")
    teste = teste[teste.selector == "LowVariance"].set_index("model").loc[ORDEM]
    positivos = (teste.fn / (1 - teste.recall_dos)).round().astype(int)
    negativos = (teste.fp / teste.fpr_normal).round().astype(int)
    assert positivos.nunique() == 1 and negativos.nunique() == 1
    assert positivos.iloc[0] + negativos.iloc[0] == teste.n.iloc[0]
    valor("nTesteDoS", br(positivos.iloc[0], 0))
    valor("nTesteNormal", br(negativos.iloc[0], 0))
    valor("pctTesteDoS", br(100 * positivos.iloc[0] / teste.n.iloc[0], 1))
    regra = pd.read_csv(PARETO / "hipervolume.csv").reference_mcc.iloc[0]
    valor("mccRegraMQTT", br(regra, 4))
    return teste, regra


def qualidade(teste: pd.DataFrame, regra: float) -> None:  ## Tabela e figuras de qualidade no teste.
    linhas = [[m, ic(r.mcc, r.mcc_low, r.mcc_high, 4), ic(r.f1_macro, r.f1_macro_low, r.f1_macro_high, 4),
               br(100 * r.recall_dos, 2), br(100 * r.fpr_normal, 2), br(r.fp, 0), br(r.fn, 0),
               br(100 * r.accuracy, 2)] for m, r in teste.iterrows()]
    tabela("qualidade-no-teste", "lllrrrrr",
           ["Modelo", "MCC [IC95\\%]", "F1 macro [IC95\\%]", "Recall\\\\DoS (\\%)", "FPR\\\\(\\%)", "FP", "FN",
            "Acurácia\\\\(\\%)"], linhas, r"\footnotesize")
    melhor = teste.mcc.idxmax()
    valor("mccMelhorModelo", melhor)
    valor("mccMelhor", br(teste.mcc.max(), 4))
    valor("mccArvore", br(teste.loc["DecisionTree", "mcc"], 4))
    valor("mccMinimo", br(teste.mcc.min(), 4))
    meia = (teste.mcc_high - teste.mcc_low) / 2
    valor("mccMeiaLarguraMin", br(meia.min(), 2))
    valor("mccMeiaLarguraMax", br(meia.max(), 2))
    valor("fnArvoresMax", br(teste.loc[ARVORES, "fn"].max(), 0))
    valor("fnOutrosMin", br(teste.drop(ARVORES).fn.min(), 0))
    valor("fpGaussianNB", br(teste.loc["GaussianNB", "fp"], 0))

    fig, eixos = plt.subplots(1, 2, figsize=(9, 3.4), sharey=True)
    y = np.arange(len(ORDEM))[::-1]
    for ax, col, titulo in [(eixos[0], "mcc", "MCC"), (eixos[1], "f1_macro", "Macro F1")]:
        v, lo, hi = teste[col], teste[f"{col}_low"], teste[f"{col}_high"]
        ax.errorbar(v, y, xerr=[v - lo, hi - v], fmt="o", color=AZUL, ecolor="grey", capsize=3)
        for yi, vi, hii in zip(y, v, hi):
            ax.text(hii + 0.004, yi, f"{vi:.3f}", va="center", fontsize=7)
        ax.set_xlabel(f"Test-set {titulo} with 95% CI (whole-flow bootstrap)")
        ax.set_xlim(lo.min() - 0.02, 1.02)
    eixos[0].axvline(regra, ls="--", color=VERMELHAO, lw=1)
    eixos[0].text(regra, len(ORDEM) - 0.4, ' "is MQTT" rule', color=VERMELHAO, fontsize=7, ha="left")
    eixos[0].set_yticks(y, [EN[m] for m in ORDEM])
    eixos[0].set_ylim(-0.6, len(ORDEM) - 0.2)
    salvar(fig, "mcc-e-f1-macro-no-teste-por-modelo")

    fig, eixos = plt.subplots(1, 2, figsize=(9, 3.2), sharey=True)
    for ax, col, cor, titulo, taxa in [
        (eixos[0], "fp", LARANJA, "False positives (normal packets flagged as DoS)", "fpr_normal"),
        (eixos[1], "fn", AZUL, "False negatives (DoS packets missed)", "recall_dos"),
    ]:
        ax.barh(y, teste[col], color=cor)
        for yi, (m, r) in zip(y, teste.iterrows()):
            extra = f"FPR {100 * r[taxa]:.2f}%" if col == "fp" else f"recall {100 * r[taxa]:.2f}%"
            ax.text(r[col] + teste[col].max() * 0.02, yi, f"{int(r[col])} ({extra})", va="center", fontsize=7)
        ax.set_xlim(0, teste[col].max() * 1.55)
        ax.set_xlabel(f"{titulo}, test set")
    eixos[0].set_yticks(y, [EN[m] for m in ORDEM])
    salvar(fig, "falsos-positivos-e-falsos-negativos-no-teste-por-modelo")


# ---------------------------------------------------------------- seletor
def decomposicao(mcc: pd.DataFrame) -> dict[str, float]:  ## Mesma partição de somas de quadrados do run.
    v = mcc.to_numpy()
    media = v.mean()
    total = ((v - media) ** 2).sum()
    modelo = v.shape[0] * ((v.mean(axis=0) - media) ** 2).sum()
    seletor = v.shape[1] * ((v.mean(axis=1) - media) ** 2).sum()
    return {"model": modelo / total, "selector": seletor / total, "interaction": 1 - (modelo + seletor) / total}


def seletor() -> None:  ## Tabelas e figuras da escolha do seletor (validação e confirmação no teste).
    sc = pd.read_csv(CHOICE / "selector_choice.csv")
    escolhidos = sc[sc.chosen]
    assert set(escolhidos.selector) == {"LowVariance"} and len(escolhidos) == 7
    assert set(escolhidos.reason) == {"não usa o rótulo"}
    valor("nFamiliasLowVariance", len(escolhidos))

    mcc = sc.pivot(index="selector", columns="model", values="mcc").loc[SELETORES, ORDEM]
    arquivo = json.loads((CHOICE / "variance_decomposition.json").read_text())
    todos = decomposicao(mcc)
    assert all(abs(todos[k] - arquivo[k]) < 1e-9 for k in arquivo), (todos, arquivo)
    arvores = decomposicao(mcc[ARVORES])
    for k, nome in [("model", "Modelo"), ("selector", "Seletor"), ("interaction", "Interacao")]:
        valor(f"var{nome}", br(100 * arquivo[k], 2))
        valor(f"varArvores{nome}", br(100 * arvores[k], 1))

    anova = sc[(sc.selector == "ANOVA") & sc.model.isin(ARVORES)]
    valor("anovaDeltaMin", br(-anova.delta_vs_best.max(), 3))
    valor("anovaDeltaMax", br(-anova.delta_vs_best.min(), 3))
    valor("anovaPiorMin", br(anova.p_worse.min(), 2))
    valor("anovaPiorMax", br(anova.p_worse.max(), 2))
    outros = sc[(sc.selector != "ANOVA") & sc.model.isin(ARVORES)]
    amplitude = outros.groupby("model").mcc.agg(lambda s: s.max() - s.min()).max()
    valor("outrosArvoresAmplitude", br(amplitude, 4))
    fora = sc[~sc.equivalent]
    valor("nForaEquivalencia", len(fora))
    valor("foraEquivalencia", "; ".join(f"{r.selector} com {r.model}" for r in fora.itertuples()))
    valor("nTamanhosDistintos", sc.n_features.nunique())

    custo = sc.drop_duplicates("selector").set_index("selector").loc[SELETORES]
    equivalentes = sc.groupby("selector").equivalent.sum()
    linhas = [[s, "não" if not r.uses_label else "sim", str(r.n_features), str(r.n_mqtt_dissector),
               str(r.n_stateful), br(r.nogueira, 3), br(r.jaccard_min, 3), "sim" if r.unstable else "não",
               f"{equivalentes[s]} de 7", str(int(sc[sc.selector == s].chosen.sum()))]
              for s, r in custo.iterrows()]
    tabela("seletores-criterios-da-regra", "lcccccccrc",
           ["Seletor", "Usa\\\\rótulo", "Campos", "Dissector\\\\MQTT", "Estado", "Nogueira", "Jaccard\\\\mínimo",
            "Instável", "Equivalente", "Escolhido"], linhas, r"\footnotesize")
    valor("nogueiraANOVA", br(custo.loc["ANOVA", "nogueira"], 3))
    valor("nogueiraMI", br(custo.loc["MutualInformation", "nogueira"], 3))
    valor("nogueiraLasso", br(custo.loc["Lasso", "nogueira"], 3))
    valor("jaccardLasso", br(custo.loc["Lasso", "jaccard_min"], 3))
    valor("estadoLowVariance", custo.loc["LowVariance", "n_stateful"])
    valor("limiteInstavel", br(0.8, 1))

    me = pd.read_csv(CHOICE / "model_equivalence.csv").set_index("model")
    tabela("equivalencia-dos-modelos-na-validacao", "lrrrrc",
           ["Modelo (LowVariance)", "MCC validação", "$\\Delta$ ao melhor", "P(pior)", "P(ROPE)", "Equivalente"],
           [[m, br(r.mcc, 4), br(r.delta_vs_best, 4, True), br(r.p_worse, 3), br(r.p_rope, 3),
             "sim" if r.equivalent else "não"] for m, r in me.iterrows()])
    finalistas = me[me.equivalent].index.tolist()
    valor("finalistas", " e ".join(finalistas))
    valor("mccValFinalista", br(me.mcc.max(), 4))
    valor("arvoreDeltaVal", br(-me.loc["DecisionTree", "delta_vs_best"], 4))
    valor("arvorePiorVal", br(me.loc["DecisionTree", "p_worse"], 3))

    orc = pd.read_csv(CHOICE / "budget.csv")
    orc = orc[orc.picked]
    tabela("orcamento-reduzido", "lrlrrrrrc",
           ["Modelo", "k", "Seletor\\\\(CV)", "MCC\\\\CV", "MCC\\\\validação", "$\\Delta$ à\\\\finalista", "P(pior)",
            "P(ROPE)", "Candidata"],
           [[r.model, str(r.k), r.selector, br(r.cv_mcc, 4), br(r.mcc_validation, 4),
             br(r.delta_vs_finalist, 4, True), br(r.p_worse, 3), br(r.p_rope, 3),
             "sim" if r.candidate_for_device else "não"] for r in orc.itertuples()], r"\footnotesize")
    k3 = orc[orc.k == 3]
    valor("orcKtresDeltaMin", br(-k3.delta_vs_finalist.max(), 3))
    valor("orcKtresDeltaMax", br(-k3.delta_vs_finalist.min(), 3))

    sens = pd.read_csv(CHOICE / "sensitivity.csv")
    vitorias = sens[sens.wins].model.value_counts()
    valor("sensSementes", sens.seed.nunique())
    valor("sensVitoriasRF", vitorias.get("RandomForest", 0))
    valor("sensVitoriasGB", vitorias.get("GradientBoosting", 0))
    pv = sens.pivot(index="seed", columns="model", values="mcc")
    tabela("sensibilidade-a-sementes", "crrl", ["Semente do split", "MCC GradientBoosting", "MCC RandomForest",
                                                 "Maior MCC"],
           [[str(s), br(r.GradientBoosting, 4), br(r.RandomForest, 4),
             sens[(sens.seed == s) & sens.wins].model.iloc[0]] for s, r in pv.iterrows()])

    tc = pd.read_csv(CHOICE / "test_confirmation.csv")
    tabela("confirmacao-no-teste", "llrlrrrcc",
           ["Nível", "Candidata", "$\\Delta$MCC", "IC95\\%", "P(pior)", "McNemar\\\\$p$", "Holm\\\\$p$",
            "Equivalente\\\\no teste", "Diverge"],
           [[r.nível, r.selector if r.nível == "seletor" else r.model, br(r.delta, 4, True), f"[{br(r.low, 4)}; {br(r.high, 4)}]",
             br(r.p_worse, 3), f"{r.mcnemar_p:.1e}".replace(".", ",").replace("-", r"\textminus{}"),
             f"{r.holm_p:.1e}".replace(".", ",").replace("-", r"\textminus{}"),
             "sim" if r.test_equivalent else "não", "sim" if r.diverges else "não"]
            for r in tc.itertuples()], r"\footnotesize")
    valor("nConfirmacoes", len(tc))
    valor("nConcordam", int((~tc.diverges).sum()))
    div = tc[tc.diverges].iloc[0]
    valor("divergeSeletor", div.selector)
    valor("divergePior", br(div.p_worse, 4))
    valor("divergeHolm", br(div.holm_p, 4))
    valor("divergeLow", br(div.low, 4))
    valor("divergeHigh", br(div.high, 4))

    # figura: MCC de validação por seletor e modelo
    fig, ax = plt.subplots(figsize=(8, 3.4))
    im = ax.imshow(mcc.to_numpy(), cmap="cividis", aspect="auto")
    for i in range(mcc.shape[0]):
        for j in range(mcc.shape[1]):
            v = mcc.iat[i, j]
            ax.text(j, i, f"{v:.4f}", ha="center", va="center", fontsize=7,
                    color="white" if v < mcc.to_numpy().mean() else "black")
    ax.set_xticks(range(len(ORDEM)), [EN[m] for m in ORDEM], rotation=20, ha="right")
    ax.set_yticks(range(len(SELETORES)), [SEL_EN[s] for s in SELETORES])
    ax.grid(False)
    fig.colorbar(im, ax=ax, label="Validation MCC")
    salvar(fig, "mcc-na-validacao-por-seletor-e-modelo")

    # figura: decomposição
    fig, ax = plt.subplots(figsize=(8, 1.9))
    grupos = [("All 7 models (42 configurations)", arquivo), ("Tree models only (18 configurations)", arvores)]
    for i, (rot, d) in enumerate(grupos):
        esquerda = 0
        for k, cor, en in [("model", AZUL, "model"), ("selector", LARANJA, "selector"),
                           ("interaction", CEU, "interaction")]:
            ax.barh(i, d[k] * 100, left=esquerda, color=cor, label=en if i == 0 else None)
            if d[k] > 0.15:
                ax.text(esquerda + d[k] * 50, i, f"{en} {100 * d[k]:.1f}%", ha="center", va="center",
                        fontsize=7, color="white" if cor == AZUL else "black")
            esquerda += d[k] * 100
        pequenos = [(k, f"{en} {100 * d[k]:.2f}%") for k, en in [("model", "model"), ("selector", "selector"),
                                                                  ("interaction", "interaction")] if d[k] <= 0.15]
        if pequenos and pequenos[0][0] == "model":
            rotulo_em_caixa(ax, pequenos.pop(0)[1], (d["model"] * 50, i), (20, 14))
        if pequenos:
            rotulo_em_caixa(ax, "; ".join(t for _, t in pequenos), (99.5, i), (-150, 14))
    ax.set_yticks([0, 1], [g[0] for g in grupos])
    ax.set_ylim(-0.6, 1.6)
    ax.set_xlim(0, 100)
    ax.set_xlabel("Share of the sum of squares of validation MCC (%)")
    ax.legend(loc="lower left", bbox_to_anchor=(0, 1.0), ncol=3, fontsize=7, frameon=False)
    salvar(fig, "variancia-do-mcc-explicada-por-modelo-e-seletor")

    # figura: Δ ao melhor seletor do mesmo modelo
    fig, ax = plt.subplots(figsize=(8, 4))
    y = np.arange(len(ORDEM))[::-1]
    ax.axvspan(-0.005, 0.005, color="grey", alpha=0.15, label="ROPE ±0.005")
    for k, s in enumerate(SELETORES):
        d = sc[sc.selector == s].set_index("model").loc[ORDEM]
        yy = y + (k - 2.5) * 0.12
        for yi, r in zip(yy, d.itertuples()):
            ax.scatter(r.delta_vs_best, yi, s=28, marker="o" if r.equivalent else "X",
                       color=COR_SELETOR[s], edgecolor=PRETO if s == "LowVariance" else "none", lw=0.8)
        ax.scatter([], [], color=COR_SELETOR[s], label=SEL_EN[s])
    ax.scatter([], [], marker="X", color="grey", label="not equivalent (P(worse) > 0.05)")
    ax.set_yticks(y, [EN[m] for m in ORDEM])
    ax.set_xlabel("Validation MCC minus the best selector for the same model")
    ax.legend(fontsize=7, loc="upper left", bbox_to_anchor=(1.01, 1))
    salvar(fig, "diferenca-de-mcc-para-o-melhor-seletor-de-cada-modelo")

    # figura: estabilidade
    fig, ax = plt.subplots(figsize=(8, 2.8))
    x = np.arange(len(SELETORES))
    for dx, col, cor, en in [(-0.2, "nogueira", AZUL, "Nogueira index"), (0.2, "jaccard_min", LARANJA,
                                                                          "minimum Jaccard vs full set")]:
        ax.bar(x + dx, custo[col], width=0.4, color=cor, label=en)
        for xi, v in zip(x + dx, custo[col]):
            ax.text(xi, v + 0.01, f"{v:.3f}", ha="center", fontsize=7)
    ax.axhline(0.8, ls="--", color=VERMELHAO, lw=1, label="instability threshold (minimum Jaccard 0.8)")
    ax.set_xticks(x, [SEL_EN[s] for s in SELETORES])
    ax.set_ylim(0, 1.12)
    ax.set_ylabel("Selection stability (5 folds of the tuning part)")
    ax.legend(fontsize=7, loc="lower right")
    salvar(fig, "estabilidade-da-selecao-por-seletor")

    # figura: confirmação no teste
    fig, eixos = plt.subplots(1, 2, figsize=(9.5, 3.2), gridspec_kw={"wspace": 0.55})
    for ax, nivel, titulo in [(eixos[0], "seletor", "Other selectors with gradient boosting\n"
                               "vs low variance + gradient boosting"),
                              (eixos[1], "família", "Other models with low variance\n"
                               "vs low variance + gradient boosting")]:
        d = tc[tc["nível"] == nivel].reset_index(drop=True)
        yy = np.arange(len(d))[::-1]
        ax.axvspan(-0.005, 0.005, color="grey", alpha=0.15)
        ax.axvline(0, color=PRETO, lw=0.6)
        for yi, r in zip(yy, d.itertuples()):
            cor = VERMELHAO if r.diverges else (VERDE if r.test_equivalent else AZUL)
            ax.errorbar(r.delta, yi, xerr=[[r.delta - r.low], [r.high - r.delta]], fmt="o", color=cor,
                        capsize=3)
        rot = [SEL_EN[s] if nivel == "seletor" else EN[m] for s, m in zip(d.selector, d.model)]
        ax.set_yticks(yy, rot)
        ax.set_title(titulo, fontsize=8)
        ax.set_xlabel("Test-set ΔMCC with 95% CI (whole-flow bootstrap)")
    for cor, en in [(VERDE, "equivalent on test"), (AZUL, "not equivalent on test"),
                    (VERMELHAO, "verdict differs from validation")]:
        eixos[0].errorbar([], [], xerr=[], fmt="o", color=cor, label=en)
    eixos[0].legend(fontsize=6.5, loc="lower left")
    salvar(fig, "confirmacao-no-teste-diferencas-de-mcc")


# ---------------------------------------------------------------- condições da rodada
def condicoes() -> None:  ## Constantes da rodada lidas dos arquivos brutos.
    for parte in ["latencia_em_processo", "latencia_http_loopback", "memoria"]:
        celulas = [json.loads(p.read_text()) for p in sorted((BRUTO / parte).glob("*.cell.json"))]
        aquec = {c["child"][c["child"].index("--warmup") + 1] for c in celulas if "--warmup" in c["child"]}
        chamadas = {c["child"][c["child"].index("--n-calls") + 1] for c in celulas if "--n-calls" in c["child"]}
        threads = {c["threads"] for c in celulas}
        assert threads == {1}, (parte, threads)
        assert all(c["valid"] for c in celulas)
        nome = {"latencia_em_processo": "Proc", "latencia_http_loopback": "Http", "memoria": "Mem"}[parte]
        if aquec:
            assert len(aquec) == 1, aquec
            valor(f"aquecimento{nome}", br(int(aquec.pop()), 0))
        if chamadas:
            assert len(chamadas) == 1, chamadas
            valor(f"chamadas{nome}", br(int(chamadas.pop()), 0))
        valor(f"celulas{nome}", len(celulas))
    cond = pd.read_csv(RODADA / "condicoes_por_processo.csv")
    assert (cond.throttled_depois == "0x0").all()
    valor("nCelulas", len(cond))
    lat = cond[cond.parte != "memoria"]
    valor("tempLatMin", br(min(lat.temperatura_antes_c.min(), lat.temperatura_depois_c.min()), 1))
    valor("tempLatMax", br(max(lat.temperatura_antes_c.max(), lat.temperatura_depois_c.max()), 1))
    mem = cond[cond.parte == "memoria"]
    valor("tempMemMin", br(mem.temperatura_durante_min_c.min(), 1))
    valor("tempMemMax", br(mem.temperatura_durante_max_c.max(), 1))
    valor("subidaMax", br(cond.subida_c.max(), 1))
    valor("amostrasTempMin", int(mem.amostras_de_temperatura_durante.min()))
    valor("amostrasTempMax", int(mem.amostras_de_temperatura_durante.max()))
    valor("nBootLatencia", br(inspect.signature(analyze).parameters["n_boot"].default, 0))
    proc = pd.read_csv(RODADA / "latencia_em_processo_por_configuracao.csv")
    assert proc.bloco.nunique() == 1
    valor("bloco", proc.bloco.iloc[0])
    valor("processosRF", proc.set_index("configuracao").loc["LowVariance-RandomForest", "processos"])
    host = (BRUTO / "host.txt").read_text().split()
    valor("kernel", next(t for t in host if re.match(r"\d+\.\d+\.\d+", t)).replace("_", r"\_"))


# ---------------------------------------------------------------- latência
def latencia() -> None:  ## Tabelas e figuras de p50, p95, p99 e média com IC95%.
    dados = {}
    for parte, nome in [("latencia_em_processo", "em processo"), ("latencia_http_loopback", "via HTTP")]:
        d = pd.read_csv(RODADA / f"{parte}_por_configuracao.csv")
        d.index = d.configuracao.map(modelo_de)
        d = d.loc[ORDEM]
        dados[parte] = d
        tabela(f"{parte.replace('_', '-')}", "lcllll",
               ["Modelo", "R", "p50 [IC95\\%]", "p95 [IC95\\%]", "p99 [IC95\\%]", "Média [IC95\\%]"],
               [[m, str(r.processos)] + [ic(r[f"{q}_us"], r[f"{q}_ic95_inferior_us"], r[f"{q}_ic95_superior_us"], 0)
                                         for q in ["p50", "p95", "p99", "media"]] for m, r in d.iterrows()],
               r"\footnotesize")
    proc, http = dados["latencia_em_processo"], dados["latencia_http_loopback"]
    acr = {q: http[f"{q}_us"] - proc[f"{q}_us"] for q in ["p50", "p95", "p99", "media"]}
    tabela("acrescimo-do-servico-http", "lrrrrrr",
           ["Modelo", "$\\Delta$p50", "$\\Delta$p95", "$\\Delta$p99", "$\\Delta$média", "$\\Delta$p95 / p95\\\\em processo",
            "Meia-largura do p95\\\\(processo / HTTP)"],
           [[m, br(acr["p50"][m], 0), br(acr["p95"][m], 0), br(acr["p99"][m], 0), br(acr["media"][m], 0),
             f"{br(100 * acr['p95'][m] / proc.loc[m, 'p95_us'], 0)}\\%",
             f"{br(proc.loc[m, 'p95_meia_largura_pct'], 2)}\\% / {br(http.loc[m, 'p95_meia_largura_pct'], 2)}\\%"]
            for m in ORDEM], r"\footnotesize")
    valor("acrescimoMin", br(acr["p95"].min() / 1000, 2))
    valor("acrescimoMax", br(acr["p95"].max() / 1000, 2))
    meias = pd.concat([proc.p95_meia_largura_pct, http.p95_meia_largura_pct])
    limite = pd.concat([proc, http]).limite_meia_largura_p95_pct
    assert limite.nunique() == 1 and (meias <= limite.iloc[0]).all()
    valor("limiteMeiaLargura", br(limite.iloc[0], 1))
    valor("meiaLarguraMin", br(meias.min(), 2))
    valor("meiaLarguraMax", br(meias.max(), 2))
    p99 = pd.concat([proc.p99_meia_largura_pct, http.p99_meia_largura_pct])
    valor("meiaLarguraPnoveMin", br(p99.min(), 1))
    valor("meiaLarguraPnoveMax", br(p99.max(), 1))
    valor("razaoRFArvore", br(proc.loc["RandomForest", "p95_us"] / proc.loc["DecisionTree", "p95_us"], 1))
    valor("ldaGbDiferenca", br(100 * (proc.loc["GradientBoosting", "p95_us"] / proc.loc["LDA", "p95_us"] - 1), 1))
    assert proc.loc["LDA", "p95_ic95_superior_us"] < proc.loc["GradientBoosting", "p95_ic95_inferior_us"]
    assert http.loc["GradientBoosting", "p95_ic95_inferior_us"] < http.loc["LDA", "p95_ic95_superior_us"]
    valor("pArvoreProc", br(proc.loc["DecisionTree", "p95_us"] / 1000, 2))
    valor("pRFProc", br(proc.loc["RandomForest", "p95_us"] / 1000, 2))

    y = np.arange(len(ORDEM))[::-1]
    fig, eixos = plt.subplots(1, 2, figsize=(9.5, 3.6), sharey=True, gridspec_kw={"width_ratios": [2, 1]})
    for dy, d, cor, en in [(0.18, proc, AZUL, "in-process"), (-0.18, http, LARANJA, "HTTP over loopback")]:
        v = d.p95_us / 1000
        lo, hi = d.p95_ic95_inferior_us / 1000, d.p95_ic95_superior_us / 1000
        eixos[0].barh(y + dy, v, height=0.36, color=cor, label=en, xerr=[v - lo, hi - v], ecolor=PRETO,
                      capsize=2)
        for yi, vi in zip(y + dy, v):
            eixos[0].text(vi + 0.4, yi, f"{vi:.2f}", va="center", fontsize=6.5)
    eixos[0].set_xlabel("p95 latency, one row per call (ms), with 95% CI")
    eixos[0].legend(fontsize=7, loc="upper right")
    eixos[0].set_xlim(0, http.p95_us.max() / 1000 * 1.15)
    a = acr["p95"].loc[ORDEM] / 1000
    eixos[1].barh(y, a, color=CEU)
    for yi, vi in zip(y, a):
        eixos[1].text(vi + 0.05, yi, f"{vi:.2f}", va="center", fontsize=7)
    eixos[1].set_xlim(0, a.max() * 1.3)
    eixos[1].set_xlabel("Added by the HTTP service (ms):\np95 over loopback minus p95 in-process")
    eixos[0].set_yticks(y, [EN[m] for m in ORDEM])
    salvar(fig, "p95-em-processo-e-via-http-loopback-por-modelo")

    fig, eixos = plt.subplots(1, 2, figsize=(9.5, 3.8), sharey=True)
    for ax, d, titulo in [(eixos[0], proc, "In-process"), (eixos[1], http, "HTTP over loopback")]:
        for dy, q, cor, en in [(0.22, "p50", AZUL, "p50"), (0, "p95", LARANJA, "p95"),
                               (-0.22, "p99", VERMELHAO, "p99")]:
            v = d[f"{q}_us"] / 1000
            lo, hi = d[f"{q}_ic95_inferior_us"] / 1000, d[f"{q}_ic95_superior_us"] / 1000
            ax.errorbar(v, y + dy, xerr=[v - lo, hi - v], fmt="o", ms=3.5, color=cor, capsize=2, label=en)
        ax.set_xscale("log")
        ax.set_xticks([3, 4, 5, 7, 10, 15, 20, 30], ["3", "4", "5", "7", "10", "15", "20", "30"])
        ax.minorticks_off()
        ax.set_title(titulo, fontsize=9)
        ax.set_xlabel("Latency per call, one row (ms, log scale), with 95% CI")
    eixos[0].legend(fontsize=7, loc="upper right")
    eixos[0].set_yticks(y, [EN[m] for m in ORDEM])
    salvar(fig, "p50-p95-e-p99-por-modelo")


# ---------------------------------------------------------------- memória
def ic_t(x: np.ndarray) -> tuple[float, float, float]:  ## Média e IC95% t de Student.
    m, se = x.mean(), x.std(ddof=1) / np.sqrt(len(x))
    q = stats.t.ppf(0.975, len(x) - 1)
    return m, m - q * se, m + q * se


def ic_welch(a: np.ndarray, b: np.ndarray) -> tuple[float, float, float]:  ## Diferença de médias e IC95% de Welch.
    va, vb = a.var(ddof=1) / len(a), b.var(ddof=1) / len(b)
    se = np.sqrt(va + vb)
    gl = (va + vb) ** 2 / (va**2 / (len(a) - 1) + vb**2 / (len(b) - 1))
    d = a.mean() - b.mean()
    q = stats.t.ppf(0.975, gl)
    return d, d - q * se, d + q * se


def memoria() -> None:  ## PSS, USS, ΔPSS, pico e Δpico com IC95% sobre os 6 processos.
    mp = pd.read_csv(RODADA / "memoria_por_processo.csv")
    mp["modelo"] = mp.configuracao.map(modelo_de)
    nulo = mp[mp.modelo == "modelo-nulo"]
    n = mp.groupby("modelo").size()
    assert n.nunique() == 1
    valor("processosMemoria", n.iloc[0])
    assert mp.pico_zerado.all()
    linhas, res = [], {}
    for m in ORDEM + ["modelo-nulo"]:
        g = mp[mp.modelo == m]
        pss, uss, pico = ic_t(g.pss_mib.to_numpy()), ic_t(g.uss_mib.to_numpy()), ic_t(g.pico_contador_mib.to_numpy())
        if m == "modelo-nulo":
            dpss = dpico = None
        else:
            dpss = ic_welch(g.pss_mib.to_numpy(), nulo.pss_mib.to_numpy())
            dpico = ic_welch(g.pico_contador_mib.to_numpy(), nulo.pico_contador_mib.to_numpy())
            res[m] = (dpss, dpico, pico)
        linhas.append([m.replace("modelo-nulo", "modelo nulo"), ic(*pss), ic(*uss),
                       ic(*dpss) if dpss else "---", ic(*pico), ic(*dpico) if dpico else "---"])
    tabela("memoria-por-modelo", "llllll",
           ["Modelo", "PSS", "USS", "$\\Delta$PSS", "Pico (\\texttt{memory.peak})", "$\\Delta$pico"],
           linhas, r"\footnotesize")
    mc = pd.read_csv(RODADA / "memoria_por_configuracao.csv")
    mc.index = mc.configuracao.map(modelo_de)
    gap = max(abs(res[m][0][0] - mc.loc[m, "delta_pss_mib_mediana"]) for m in ORDEM)
    valor("diferencaMediaMediana", br(gap, 3))
    valor("deltaPssRF", br(res["RandomForest"][0][0], 2))
    valor("deltaPssGB", br(res["GradientBoosting"][0][0], 2))
    valor("deltaPicoRF", br(res["RandomForest"][1][0], 2))
    valor("deltaPicoGB", br(res["GradientBoosting"][1][0], 2))
    amp = mp.groupby("modelo").pss_mib.agg(lambda s: s.max() - s.min())
    valor("amplitudePssMin", br(amp.min(), 2))
    valor("amplitudePssMax", br(amp.max(), 2))
    valor("lacunaMax", br(mc.maior_lacuna_pico_amostrado_pct.max(), 2))
    pequenos = [m for m in ORDEM if res[m][0][1] < 0 < res[m][0][2]]
    valor("pssZeroNoIC", ", ".join(pequenos) if pequenos else "nenhum")

    y = np.arange(len(ORDEM))[::-1]
    fig, eixos = plt.subplots(1, 2, figsize=(9.5, 3.4), sharey=True)
    for ax, k, cor, titulo in [(eixos[0], 0, VERDE, "ΔPSS vs null model (MiB)"),
                               (eixos[1], 1, ROXO, "Δ peak memory vs null model (MiB)")]:
        v = np.array([res[m][k][0] for m in ORDEM])
        lo = np.array([res[m][k][1] for m in ORDEM])
        hi = np.array([res[m][k][2] for m in ORDEM])
        ax.barh(y, v, color=cor, xerr=[v - lo, hi - v], ecolor=PRETO, capsize=2)
        ax.axvline(0, color=PRETO, lw=0.6)
        for yi, m, vi, hii in zip(y, ORDEM, v, hi):
            extra = f" (peak {res[m][2][0]:.2f} MiB)" if k == 1 else ""
            ax.text(max(vi, hii, 0) + 0.2, yi, f"{vi:+.2f}{extra}", va="center", fontsize=7)
        ax.set_xlim(min(lo.min(), 0) - 0.5, hi.max() * 1.45)
        ax.set_xlabel(f"{titulo}\nmean of {n.iloc[0]} processes, Welch 95% CI")
    eixos[0].set_yticks(y, [EN[m] for m in ORDEM])
    salvar(fig, "acrescimo-de-memoria-pss-e-pico-por-modelo")


# ---------------------------------------------------------------- temperatura
def temperatura() -> None:  ## Tabela e figura da temperatura antes, depois e durante.
    cond = pd.read_csv(RODADA / "condicoes_por_processo.csv")
    partes = [("latencia_em_processo", "In-process latency"), ("latencia_http_loopback", "HTTP-over-loopback latency"),
              ("memoria", "Memory")]

    def faixa(s: pd.Series) -> str:
        return f"{br(s.median(), 1)} ({br(s.min(), 1)}--{br(s.max(), 1)})"

    linhas = []
    for m in ORDEM + ["modelo-nulo"]:
        linha = [m.replace("modelo-nulo", "modelo nulo")]
        for parte, _ in partes:
            g = cond[(cond.parte == parte) & (cond.modelo == m)]
            if g.empty:
                linha += ["---", "---"]
                continue
            linha += [faixa(g.temperatura_antes_c), faixa(g.temperatura_depois_c)]
        g = cond[(cond.parte == "memoria") & (cond.modelo == m)]
        linha.append(f"{br(g.temperatura_durante_min_c.min(), 1)}--{br(g.temperatura_durante_max_c.max(), 1)}")
        linhas.append(linha)
    tabela("temperatura-por-modelo", "lccccccc",
           ["", "\\multicolumn{2}{c}{Latência em processo}", "\\multicolumn{2}{c}{Latência via HTTP}",
            "\\multicolumn{3}{c}{Memória}"], [], r"\scriptsize")
    corpo = (TABELAS / "temperatura-por-modelo.tex").read_text().splitlines()
    sub = " & ".join(["Modelo", "Antes", "Depois", "Antes", "Depois", "Antes", "Depois", "Durante (mín--máx)"])
    corpo = corpo[:6] + [r"\cmidrule(lr){2-3}\cmidrule(lr){4-5}\cmidrule(lr){6-8}", sub + r" \\", r"\midrule"] + [
        " & ".join(linha) + r" \\" for linha in linhas] + corpo[7:]
    (TABELAS / "temperatura-por-modelo.tex").write_text("\n".join(corpo) + "\n")

    fig, eixos = plt.subplots(1, 3, figsize=(10, 4), sharey=True, sharex=True)
    modelos = ORDEM + ["modelo-nulo"]
    y = np.arange(len(modelos))[::-1]
    for ax, (parte, titulo) in zip(eixos, partes):
        for yi, m in zip(y, modelos):
            g = cond[(cond.parte == parte) & (cond.modelo == m)].reset_index(drop=True)
            for k, r in g.iterrows():
                yy = yi + (k - (len(g) - 1) / 2) * 0.07
                if parte == "memoria":
                    ax.plot([r.temperatura_durante_min_c, r.temperatura_durante_max_c], [yy, yy], color=VERDE,
                            lw=2.5, alpha=0.5, solid_capstyle="butt")
                ax.plot([r.temperatura_antes_c, r.temperatura_depois_c], [yy, yy], color="grey", lw=0.6)
                ax.scatter(r.temperatura_antes_c, yy, s=9, color=AZUL, zorder=3)
                ax.scatter(r.temperatura_depois_c, yy, s=11, marker="^", color=LARANJA, zorder=3)
        ax.set_title(titulo, fontsize=9)
        ax.set_xlabel("Board temperature (°C)")
    eixos[0].scatter([], [], s=9, color=AZUL, label="before each process")
    eixos[0].scatter([], [], s=11, marker="^", color=LARANJA, label="after each process")
    eixos[2].plot([], [], color=VERDE, lw=2.5, alpha=0.5, label="during the calls\n(sampled every second)")
    eixos[0].legend(fontsize=7, loc="lower left")
    eixos[2].legend(fontsize=7, loc="lower left")
    eixos[0].set_yticks(y, [EN.get(m, "Null model") for m in modelos])
    salvar(fig, "temperatura-antes-e-depois-de-cada-processo")


# ---------------------------------------------------------------- CPU
def cpu() -> None:  ## Resumo do uso de CPU amostrado a cada segundo na parte de memória.
    linhas_por_modelo = {}
    for arq in sorted((BRUTO / "memoria").glob("*.resources.ndjson")):
        registros = [json.loads(linha) for linha in arq.read_text().splitlines()]
        amostras = [r for r in registros if r["type"] == "sample"]
        assert amostras[0]["cpu_core_util_max_pct"] is None
        amostras = amostras[1:]  # a primeira amostra vem vazia: não há leitura anterior para comparar
        nucleo = np.array([a["cpu_core_util_max_pct"] for a in amostras], dtype=float)
        cg = np.array([(b["cg_cpu_usage_us"] - a["cg_cpu_usage_us"]) / ((b["t_ns"] - a["t_ns"]) / 1e3) * 100
                       for a, b in zip(amostras, amostras[1:])])
        modelo = modelo_de(arq.name.split("__")[1])
        linhas_por_modelo.setdefault(modelo, []).append(
            (len(nucleo), nucleo.max(), np.median(nucleo), nucleo.min(), np.median(cg), cg.min(), cg.max()))
    linhas, saturado = [], True
    for m in ORDEM + ["modelo-nulo"]:
        v = np.array(linhas_por_modelo[m])
        saturado &= bool((v[:, 3] == 100).all())
        linhas.append([m.replace("modelo-nulo", "modelo nulo"), str(len(v)), str(int(v[:, 0].sum())),
                       br(v[:, 1].max(), 1), br(np.median(v[:, 2]), 1), br(v[:, 3].min(), 1),
                       f"{br(v[:, 4].min(), 2)}--{br(v[:, 4].max(), 2)}"])
    tabela("cpu-na-parte-de-memoria", "lrrrrrc",
           ["Modelo", "Processos", "Amostras", "Núcleo mais\\\\ocupado: pico", "Núcleo:\\\\mediana", "Núcleo:\\\\mínimo",
            "CPU do cgroup\\\\(\\% de 1 núcleo)"], linhas, r"\footnotesize")
    valor("cpuSaturada", "sim" if saturado else "não")
    assert saturado, "a interpretação do texto assume saturação"
    todas = np.concatenate([np.array(v)[:, 4] for v in linhas_por_modelo.values()])
    valor("cgroupMin", br(todas.min(), 2))
    valor("cgroupMax", br(todas.max(), 2))


# ---------------------------------------------------------------- Pareto
def pareto() -> None:  ## Tabela do Pareto nas duas versões da latência.
    a = pd.read_csv(PARETO / "pareto_em_processo.csv").set_index("model").loc[ORDEM]
    b = pd.read_csv(PARETO / "pareto_http_loopback.csv").set_index("model").loc[ORDEM]
    assert (a.frontier == b.frontier).all() and (a.p_frontier == b.p_frontier).all()

    def eps(s):
        return "---" if pd.isna(s) else s

    tabela("pareto", "lccllrr",
           ["Modelo", "Fronteira", "P(fronteira)", "Robusto\\\\(P $\\geq$ 0,5)", "$\\varepsilon$-dominado por",
            "Contribuição ao HV\\\\em processo", "Contribuição ao HV\\\\via HTTP"],
           [[m, "sim" if r.frontier else "não", br(r.p_frontier, 3), "sim" if r.robust_frontier else "não",
             eps(r.eps_dominated_by), br(r.hypervolume_contribution, 4), br(b.loc[m, "hypervolume_contribution"], 4)]
            for m, r in a.iterrows()], r"\footnotesize")
    hv = pd.read_csv(PARETO / "hipervolume.csv").set_index("latency")
    valor("hvProc", br(hv.loc["em_processo", "hypervolume"], 4))
    valor("hvHttp", br(hv.loc["http_loopback", "hypervolume"], 4))
    valor("hvRefMemoria", br(hv.loc["em_processo", "reference_delta_pss_mib"], 2))
    valor("nRobustos", int(a.robust_frontier.sum()))
    valor("robustos", ", ".join(a.index[a.robust_frontier]))
    valor("epsFronteira", ", ".join(a.index[a.eps_frontier]))
    valor("pFronteiraRF", br(a.loc["RandomForest", "p_frontier"], 3))
    valor("nEffPareto", br(a.n_eff_test_flows.iloc[0], 2))


# ---------------------------------------------------------------- validação do método
def validacao() -> None:  ## Tabela-resumo dos seis experimentos de validação.
    d = pd.read_csv(VALIDACAO / "decisoes.csv")
    virgula = lambda s: re.sub(r"(\d)\.(\d)", r"\1,\2", str(s)).replace("%", r"\%")  # noqa: E731
    larguras = ["3.0cm", "2.6cm", "4.0cm", "2.4cm", "2.4cm"]
    colunas = "".join(rf">{{\raggedright\arraybackslash}}p{{{w}}}" for w in larguras) + "r"
    tabela("validacao-do-metodo", colunas,
           ["Experimento", "Configuração", "Valor medido", "Limite", "Veredito", "n"],
           [[virgula(r.experimento), virgula(r.configuracao), virgula(r.valor),
             virgula(r.limite).replace("<=", r"$\leq$"), virgula(r.veredito).replace("_", " "), str(r.n)]
            for r in d.itertuples()], r"\scriptsize")
    cond = pd.read_csv(VALIDACAO / "condicoes-da-bateria.csv")
    valor("validacaoCelulas", int(cond.celulas_validas.sum()))
    rep = pd.read_csv(VALIDACAO / "repeticoes-necessarias-para-o-ic.csv")
    arv = rep[rep.modelo == "LowVariance-DecisionTree"].set_index("processos_R")
    valor("repArvoreSeisMedia", br(arv.loc[6, "meia_largura_media_pct"], 2))
    valor("repArvoreSeisPior", br(arv.loc[6, "meia_largura_pior_pct"], 2))
    valor("repArvoreCincoPior", br(arv.loc[5, "meia_largura_pior_pct"], 2))
    pico = pd.read_csv(VALIDACAO / "pico-amostrado-vs-contador.csv")
    valor("lacunaValidacao", br(pico.lacuna_pct.max(), 2))
    custo = pd.read_csv(VALIDACAO / "custo-do-medidor-de-memoria.csv")
    dp99 = (custo.p99_com_us - custo.p99_sem_us).median()
    valor("custoMedidorPnove", br(dp99, 1))


def main() -> None:  ## Gera figuras, tabelas e valores.tex.
    FIGURAS.mkdir(exist_ok=True)
    TABELAS.mkdir(exist_ok=True)
    teste, regra = cenario()
    qualidade(teste, regra)
    seletor()
    condicoes()
    latencia()
    memoria()
    temperatura()
    cpu()
    pareto()
    validacao()
    texto = "% gerado por gerar_relatorio.py; não edite à mão\n" + "".join(
        f"\\newcommand{{\\{k}}}{{{v}}}\n" for k, v in VALORES.items())
    (AQUI / "valores.tex").write_text(texto)
    print(f"{len(VALORES)} valores, {len(list(TABELAS.glob('*.tex')))} tabelas, "
          f"{len(list(FIGURAS.glob('*.png')))} figuras")


if __name__ == "__main__":
    main()
