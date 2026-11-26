## Hiperparâmetros escolhidos pelo Optuna para as 11 configurações levadas ao rasp, com o espaço de busca.
## Lê os manifestos de `outputs/paper_protocol/pi/configs/`, o `grid.csv` e o registro dos modelos.
## Grava `dados/hiperparametros.csv`, `tabelas.md` e as mesmas tabelas em PNG (texto em inglês) em
## `figuras/`. Uso:
## uv run python analises-pi/hiperparametros-dos-modelos-no-rasp/gerar_tabelas.py

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from mqtt_dos.registry import SPECS

AQUI = Path(__file__).parent
RUN = AQUI.parents[1] / "outputs/paper_protocol"
MODELOS = ("LDA", "QDA", "GaussianNB", "DecisionTree", "RandomForest", "GradientBoosting", "SVM")
ESPACO = {spec.name: spec.search_space for spec in SPECS}
PREPARO = {spec.name: spec for spec in SPECS}
NAO_SORTEADO = "— (não sorteado)"


def espaco(regra: tuple, so_com: str = "só com") -> str:  ## A faixa de busca, legível.
    tipo, *args = regra
    if tipo == "categorical":
        texto = "{" + ", ".join(str(v) for v in args[0]) + "}"
        if len(args) == 1:
            return texto
        return texto + f" ({so_com} " + ", ".join(f"{k} = {v}" for k, v in args[1].items()) + ")"
    escala = " (log)" if tipo == "log_float" else ""
    return f"{tipo.removeprefix('log_')} [{args[0]:g}; {args[1]:g}]{escala}"


def valor(v) -> str:  ## O valor escolhido: inteiros e textos como estão; reais com 4 algarismos.
    return f"{v:.4g}" if isinstance(v, float) else str(v)


def linhas() -> pd.DataFrame:  ## Uma linha por configuração e hiperparâmetro.
    grid = pd.read_csv(RUN / "grid.csv").set_index(["selector", "model"])
    saida = []
    for pasta in sorted((RUN / "pi/configs").iterdir()):
        m = json.loads((pasta / "config_manifest.json").read_text())
        origem = "grid (Optuna)" if "k" not in m else "reaproveitado de LowVariance"
        cv_mcc = grid.loc[("LowVariance", m["model"]), "cv_mcc"]
        for nome, regra in ESPACO[m["model"]].items():
            saida.append(
                {
                    "configuracao": pasta.name,
                    "seletor": m["selector"],
                    "modelo": m["model"],
                    "k_campos": len(m["features"]),
                    "hiperparametro": nome,
                    "espaco_de_busca": espaco(regra),
                    "valor_escolhido": m["best_params"].get(nome, NAO_SORTEADO),
                    "origem": origem,
                    "mcc_cv_do_optuna": cv_mcc,
                    "mcc_validacao": m["validation_mcc"],
                }
            )
    return pd.DataFrame(saida)


def tabela(df: pd.DataFrame, colunas: dict[str, str]) -> str:  ## DataFrame em tabela Markdown.
    df = df[list(colunas)].rename(columns=colunas)
    cab = "| " + " | ".join(df.columns) + " |\n|" + "---|" * len(df.columns) + "\n"
    return cab + "\n".join("| " + " | ".join(valor(v) for v in r) + " |" for r in df.values)


def main() -> None:  ## Grava o CSV e as tabelas.
    df = linhas()
    (AQUI / "dados").mkdir(exist_ok=True)
    df.to_csv(AQUI / "dados/hiperparametros.csv", index=False)
    manifesto = json.loads((RUN / "manifest.json").read_text())["config"]
    df["mcc_validacao"] = df.mcc_validacao.map("{:.4f}".format)
    df["modelo"] = pd.Categorical(df.modelo, MODELOS, ordered=True)
    principais = df[df.seletor == "LowVariance"].sort_values("modelo", kind="stable")
    sorteados = principais[principais.valor_escolhido != NAO_SORTEADO]
    orcamento = df[df.seletor != "LowVariance"]
    partes = [
        "# Hiperparâmetros dos modelos levados ao rasp\n",
        f"Run `{manifesto['run_name']}`. Optuna com TPE (semente {manifesto['random_state']}), "
        f"{manifesto['n_trials']} tentativas por configuração, objetivo = MCC médio em "
        f"{manifesto['cv_folds']} dobras da parte de ajuste, sem partir fluxos. "
        f"Subamostra de treino: {manifesto['tune_subsample']}. Depois do estudo, o Pipeline é "
        "reajustado na parte de ajuste inteira com os melhores valores.\n",
        "## Os 7 modelos LowVariance (11 campos)\n",
    ]
    for modelo in MODELOS:
        bloco = principais[principais.modelo == modelo]
        spec = PREPARO[modelo]
        partes.append(
            f"### {modelo}\n\nMCC médio da CV no Optuna: {bloco.mcc_cv_do_optuna.iloc[0]:.4f}; "
            f"MCC na validação: {bloco.mcc_validacao.iloc[0]}. "
            f"Escala: {'sim' if spec.needs_scaling else 'não'}; "
            f"calibração: {'sim' if spec.needs_calibration else 'não'}.\n"
        )
        partes.append(
            tabela(
                bloco,
                {
                    "hiperparametro": "Hiperparâmetro",
                    "espaco_de_busca": "Espaço de busca",
                    "valor_escolhido": "Valor escolhido",
                },
            )
            + "\n"
        )
    partes += [
        "## Resumo em uma tabela\n",
        tabela(
            sorteados.assign(
                par=sorteados.hiperparametro + " = " + sorteados.valor_escolhido.map(valor)
            )
            .groupby("modelo", sort=False, observed=True)
            .agg(par=("par", "; ".join), mcc_validacao=("mcc_validacao", "first"))
            .reset_index(),
            {"modelo": "Modelo", "par": "Hiperparâmetros escolhidos", "mcc_validacao": "MCC val."},
        )
        + "\n",
        "## Configurações de orçamento (MutualInformation com k reduzido)\n",
        "Não passaram por um Optuna próprio: usam os hiperparâmetros do mesmo modelo com o seletor "
        "finalista (LowVariance) e só trocam os campos de entrada.\n",
        tabela(
            orcamento.groupby("configuracao", sort=False)
            .agg(
                k_campos=("k_campos", "first"),
                par=(
                    "valor_escolhido",
                    lambda s: "; ".join(
                        f"{h} = {valor(v)}"
                        for h, v in zip(orcamento.loc[s.index, "hiperparametro"], s, strict=True)
                    ),
                ),
                mcc_validacao=("mcc_validacao", "first"),
            )
            .reset_index(),
            {
                "configuracao": "Configuração",
                "k_campos": "Campos",
                "par": "Hiperparâmetros",
                "mcc_validacao": "MCC val.",
            },
        )
        + "\n",
    ]
    (AQUI / "tabelas.md").write_text("\n".join(partes))
    figuras(principais, sorteados, orcamento)


def png(df: pd.DataFrame, caminho: Path, grupo=None) -> None:  ## Tabela em PNG.
    texto = [[valor(v) for v in r] for r in df.values]
    alturas = [max(c.count("\n") for c in r) + 1 for r in texto]
    fig, ax = plt.subplots(figsize=(6, 0.32 * (sum(alturas) + 1.4)))
    ax.axis("off")
    t = ax.table(
        cellText=texto,
        colLabels=list(df.columns),
        loc="center",
        cellLoc="center",
    )
    t.auto_set_font_size(False)
    t.set_fontsize(10)
    t.auto_set_column_width(list(range(len(df.columns))))
    unidade = 1 / (sum(alturas) + 1.4)
    for (linha, _), celula in t.get_celld().items():
        celula.set_height(unidade * (1.4 if linha == 0 else alturas[linha - 1]))
        if linha == 0:
            celula.set_facecolor("#E6E6E6")
            celula.set_text_props(fontweight="bold")
        elif grupo is not None and grupo[linha - 1] % 2:
            celula.set_facecolor("#F4F4F4")
    fig.savefig(caminho, dpi=200, bbox_inches="tight")
    plt.close(fig)


def figuras(principais, sorteados, orcamento) -> None:  ## As tabelas do Markdown, em PNG.
    pasta = AQUI / "figuras"
    pasta.mkdir(exist_ok=True)
    primeira = ~principais.modelo.duplicated()
    png(
        pd.DataFrame(
            {
                "Model": principais.modelo.astype(str).where(primeira, ""),
                "Hyperparameter": principais.hiperparametro,
                "Search space": [
                    espaco(ESPACO[m][h], "only if")
                    for m, h in zip(principais.modelo, principais.hiperparametro, strict=True)
                ],
                "Chosen value": principais.valor_escolhido.replace(
                    NAO_SORTEADO, "— (not sampled)"
                ),
                "Validation MCC": principais.mcc_validacao.where(primeira, ""),
            }
        ),
        pasta / "tabela-hiperparametros-dos-7-modelos-lowvariance.png",
        grupo=primeira.cumsum().to_numpy() - 1,
    )
    juntar = lambda b: "\n".join(  # noqa: E731
        f"{h} = {valor(v)}" for h, v in zip(b.hiperparametro, b.valor_escolhido, strict=True)
    )
    resumo = [
        (str(m), juntar(b), b.mcc_validacao.iloc[0])
        for m, b in sorteados.groupby("modelo", sort=False, observed=True)
    ]
    png(
        pd.DataFrame(resumo, columns=["Model", "Chosen hyperparameters", "Validation MCC"]),
        pasta / "tabela-resumo-hiperparametros-dos-7-modelos-lowvariance.png",
        grupo=list(range(len(resumo))),
    )
    budget = [
        (c, b.k_campos.iloc[0], juntar(b), b.mcc_validacao.iloc[0])
        for c, b in orcamento.groupby("configuracao", sort=False)
    ]
    png(
        pd.DataFrame(
            budget,
            columns=[
                "Configuration",
                "Input fields",
                "Hyperparameters (from LowVariance)",
                "Validation MCC",
            ],
        ),
        pasta / "tabela-hiperparametros-das-configuracoes-de-orcamento.png",
        grupo=list(range(len(budget))),
    )


if __name__ == "__main__":
    main()
