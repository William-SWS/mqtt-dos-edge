## Estresse no rasp, perfis de dispositivo: o worker preso a uma cota de CPU e a um teto de RAM pelo cgroup, sem carga
## nos outros núcleos, com o medidor ligado (uma amostra por segundo). Cada perfil contra o sem limite da mesma parte.
## Uma subpasta por perfil, com `tabelas.md` (pt) e `figuras/` (tabelas em PNG e figuras, en); na raiz, as figuras
## que comparam os perfis. Lê `outputs/paper_protocol/device/matriz_de_estresse_com_resfriamento/` (rode antes o
## `analyze` da matriz). Uso: uv run python analises-pi/estresse-perfis-cota-de-cpu-e-teto-de-ram-2026-12-03/gerar_tabelas_e_figuras.py

import importlib.util
import json
import shutil
from datetime import datetime
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

AQUI = Path(__file__).parent
RAIZ = AQUI.parents[1]
PARTE = RAIZ / "outputs/paper_protocol/device/matriz_de_estresse_com_resfriamento/perfis_de_dispositivo"
DADOS, FIGURAS = AQUI / "dados", AQUI / "figuras"
_spec = importlib.util.spec_from_file_location(  ## as funções de tabela da análise dos níveis de carga
    "niveis", RAIZ / "analises-pi/estresse-nucleos-0-e-3-2026-12-02/gerar_tabelas_e_figuras.py"
)
niveis = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(niveis)
num, ic, markdown, png, MODELOS, NOME = (
    niveis.num, niveis.ic, niveis.markdown, niveis.png, niveis.MODELOS, niveis.NOME
)  # fmt: skip
REFERENCIA = "sem-limite"
PERFIS = {  ## perfil na matriz → (subpasta, cota de CPU em fração de um núcleo, teto de RAM em MiB, rótulo em inglês)
    "um-nucleo-1024-mib": ("1-nucleo-e-1024-mib", 1.0, 1024, "1 core, 1024 MiB"),
    "meio-nucleo-512-mib": ("meio-nucleo-e-512-mib", 0.5, 512, "half a core, 512 MiB"),
    "um-quinto-de-nucleo-256-mib": ("um-quinto-de-nucleo-e-256-mib", 0.2, 256, "a fifth of a core, 256 MiB"),
}
ROTULO = {REFERENCIA: "no limit"} | {p: v[3] for p, v in PERFIS.items()}
MIB = 2**20


def amostras(rotulo: str) -> pd.DataFrame:  ## As amostras do medidor de uma célula, com o instante de cada uma.
    linhas = [json.loads(x) for x in (PARTE / f"{rotulo}.resources.ndjson").read_text().splitlines() if x]
    df = pd.DataFrame([x for x in linhas if x.get("type") == "sample"])
    df["instante"] = pd.to_datetime(df["wall"])
    return df


def celulas() -> pd.DataFrame:  ## Uma linha por célula válida: perfil, modelo, processo e o resumo do medidor.
    linhas = []
    for f in sorted(PARTE.glob("*.cell.json")):
        c = json.loads(f.read_text())
        if not c["valid"]:
            continue
        a = amostras(c["label"])
        linhas.append(
            {
                "rotulo": c["label"],
                "modelo": c["label"].split("__")[1].split("-", 1)[1],
                "perfil": c["perfil"],
                "inicio": datetime.fromtimestamp(c["started"]),
                "duracao_s": c["seconds"],
                "amostras": len(a),
                "pico_memoria_cgroup_mib": a.cg_peak_b.max() / MIB,
                "pss_max_mib": a.proc_pss_b.max() / MIB,
                "temperatura_min_c": a.temp_c.min(),
                "temperatura_max_c": a.temp_c.max(),
                "frequencia_min_mhz": a.freq_khz.min() / 1000,
                "frequencia_mediana_mhz": a.freq_khz.median() / 1000,
                "amostras_em_throttling": int(
                    sum(bool(int(t, 16) & 0xE) for t in a.throttled.dropna())
                ),
                "pausas_por_cota_de_cpu": int(a.cg_nr_throttled.fillna(0).max()),  # escopo novo por célula: o contador começa em 0
            }
        )
    return pd.DataFrame(linhas)


def condicoes() -> pd.DataFrame:  ## O CSV por condição do `analyze`, com a coluna de modelo curta.
    df = pd.read_csv(PARTE.parent / "perfis_de_dispositivo_por_condicao.csv")
    df["modelo"] = df["configuracao"].str.split("-", n=1).str[1]
    return df


def tabela_latencia(cond: pd.DataFrame, perfil: str, lingua: str) -> pd.DataFrame:
    pt = lingua == "pt"
    linhas = []
    for m in MODELOS:
        ref = cond[(cond.modelo == m) & (cond.perfil == REFERENCIA)].iloc[0]
        x = cond[(cond.modelo == m) & (cond.perfil == perfil)].iloc[0]
        linhas.append(
            {
                "Modelo" if pt else "Model": NOME[m],
                "p50 sem limite (µs)" if pt else "p50 no limit (µs)": num(ref.p50_us, 0, lingua),
                "p50 no perfil (µs)" if pt else "p50 profile (µs)": num(x.p50_us, 0, lingua),
                "média no perfil (µs)" if pt else "mean profile (µs)": num(x.media_us, 0, lingua),
                "média ÷ sem limite" if pt else "mean ÷ no limit": num(x.media_us / ref.media_us, 2, lingua),
                "p95 no perfil (µs) [IC95%]" if pt else "p95 profile (µs) [95% CI]": ic(
                    x.p95_us, x.p95_ic95_inferior_us, x.p95_ic95_superior_us, 0, lingua
                ),
                "degradação do p95 [IC95%]" if pt else "p95 degradation [95% CI]": ic(
                    x.degradacao_p95, x.degradacao_p95_ic95_inferior, x.degradacao_p95_ic95_superior, 2, lingua
                ),
            }
        )
    return pd.DataFrame(linhas)


def faixa(s: pd.Series, casas: int, lingua: str) -> str:  ## "mín – máx".
    return f"{num(s.min(), casas, lingua)} – {num(s.max(), casas, lingua)}"


def tabela_recursos(cel: pd.DataFrame, perfil: str, lingua: str) -> pd.DataFrame:
    pt = lingua == "pt"
    teto = PERFIS.get(perfil, (None, None, None))[2]
    linhas = []
    for m in MODELOS:
        c = cel[(cel.modelo == m) & (cel.perfil == perfil)]
        linhas.append(
            {
                "Modelo" if pt else "Model": NOME[m],
                "pico de memória, cgroup (MiB)" if pt else "memory peak, cgroup (MiB)": faixa(
                    c.pico_memoria_cgroup_mib, 0, lingua
                ),
                "PSS máximo (MiB)" if pt else "max PSS (MiB)": faixa(c.pss_max_mib, 0, lingua),
                "pico ÷ teto de RAM" if pt else "peak ÷ RAM cap": "—"
                if teto is None
                else num(c.pico_memoria_cgroup_mib.max() / teto, 2, lingua),
                "temperatura durante (°C)" if pt else "temperature during (°C)": faixa(
                    pd.concat([c.temperatura_min_c, c.temperatura_max_c]), 1, lingua
                ),
                "frequência durante (MHz)" if pt else "frequency during (MHz)": faixa(
                    pd.concat([c.frequencia_min_mhz, c.frequencia_mediana_mhz]), 0, lingua
                ),
                "amostras em throttling" if pt else "samples throttling": int(c.amostras_em_throttling.sum()),
                "pausas por cota, mediana por célula" if pt else "quota pauses, median per cell": num(
                    c.pausas_por_cota_de_cpu.median(), 0, lingua
                ),
            }
        )
    return pd.DataFrame(linhas)


def figura_series(cel: pd.DataFrame, perfil: str, figuras: Path) -> None:  ## Temperatura e frequência a cada segundo, células do perfil destacadas.
    fig, (a1, a2) = plt.subplots(2, 1, figsize=(10, 5.5), sharex=True)
    for _, c in cel.iterrows():
        a = amostras(c.rotulo)
        destaque = c.perfil == perfil
        cor, lw, z = ("#1F77B4", 0.9, 3) if destaque else ("#CCCCCC", 0.6, 1)
        a1.plot(a.instante, a.temp_c, color=cor, lw=lw, zorder=z)
        a2.plot(a.instante, a.freq_khz / 1000, color=cor, lw=lw, zorder=z)
    a1.axhline(80, color="#D62728", ls="--", lw=1)
    a1.text(cel.inicio.min(), 80.4, "80 °C: firmware starts capping the frequency", color="#D62728", fontsize=8)
    a1.set_ylabel("SoC temperature (°C)")
    a2.set_ylabel("CPU frequency (MHz)")
    a2.set_ylim(0, 2000)
    a1.set_title(f"Every second of every cell: {ROTULO[perfil]} in blue, other profiles in gray")
    for a in (a1, a2):
        a.grid(alpha=0.3)
    fig.autofmt_xdate()
    fig.savefig(figuras / "temperatura-e-frequencia-a-cada-segundo.png", dpi=200, bbox_inches="tight")
    plt.close(fig)


def figura_distribuicao(perfil: str, figuras: Path) -> None:  ## Distribuição das 10.000 chamadas da árvore: sem limite contra o perfil.
    fig, ax = plt.subplots(figsize=(7, 3.6))
    for nome, cor in ((REFERENCIA, "#2CA02C"), (perfil, "#1F77B4")):
        arquivos = sorted(PARTE.glob(f"*DecisionTree__sem-carga__{nome}__lote1__processo*.npy"))
        us = np.concatenate([np.load(f).ravel() / 1e3 for f in arquivos])
        ax.ecdf(us, color=cor, label=f"{ROTULO[nome]} ({len(arquivos)} processes)")
    ax.set_xscale("log")
    ax.set_xlabel("latency per call, one packet (µs, log scale)")
    ax.set_ylabel("fraction of calls")
    ax.axhline(0.95, color="#555555", lw=0.8, ls=":")
    ax.set_title(f"Decision tree: where the calls fall, {ROTULO[perfil]}")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)
    fig.savefig(figuras / "distribuicao-das-chamadas-da-arvore.png", dpi=200, bbox_inches="tight")
    plt.close(fig)


def figura_comparativa(cond: pd.DataFrame, cel: pd.DataFrame) -> None:  ## Média, p95 e pico de memória por modelo nos 4 perfis.
    perfis = [REFERENCIA, *PERFIS]
    cores = ["#2CA02C", "#1F77B4", "#FF7F0E", "#D62728"]
    fig, eixos = plt.subplots(1, 3, figsize=(14, 4.2))
    y = np.arange(len(MODELOS))
    largura = 0.2
    for k, (p, cor) in enumerate(zip(perfis, cores)):
        x = cond[cond.perfil == p].set_index("modelo").loc[list(MODELOS)]
        pico = cel[cel.perfil == p].groupby("modelo").pico_memoria_cgroup_mib.median().loc[list(MODELOS)]
        for eixo, valores in zip(eixos, (x.media_us / 1000, x.p95_us / 1000, pico)):
            eixo.barh(y + (k - 1.5) * largura, valores, height=largura, color=cor, label=ROTULO[p])
    for eixo, titulo in zip(
        eixos, ("mean latency per call (ms)", "p95 latency per call (ms)", "memory peak, cgroup (MiB)")
    ):
        eixo.set_yticks(y, [NOME[m] for m in MODELOS])
        eixo.invert_yaxis()
        eixo.set_title(titulo)
        eixo.grid(axis="x", alpha=0.3)
    eixos[0].set_xscale("log")
    eixos[1].set_xscale("log")
    eixos[2].legend(fontsize=8, loc="upper left", bbox_to_anchor=(1.02, 1))
    fig.suptitle("Device profiles (CPU quota and RAM cap on the worker), one packet per call")
    fig.tight_layout()
    fig.savefig(FIGURAS / "media-p95-e-pico-de-memoria-por-perfil.png", dpi=200, bbox_inches="tight")
    plt.close(fig)


def tabela_resumo(cond: pd.DataFrame, cel: pd.DataFrame, lingua: str) -> pd.DataFrame:  ## Uma linha por perfil: faixas entre os 7 modelos.
    pt = lingua == "pt"
    faixa = niveis.faixa
    ref = cond[cond.perfil == REFERENCIA].set_index("modelo").loc[list(MODELOS)]
    linhas = []
    for perfil in (REFERENCIA, *PERFIS):
        x = cond[cond.perfil == perfil].set_index("modelo").loc[list(MODELOS)]
        c = cel[cel.perfil == perfil]
        sem_rf = x.drop(index="RandomForest")
        teto = PERFIS[perfil][2] if perfil in PERFIS else None
        linhas.append(
            {
                "Perfil" if pt else "Profile": PERFIS[perfil][0] if perfil in PERFIS else "sem-limite-referencia",
                "média ÷ sem limite" if pt else "mean ÷ no limit": faixa(x.media_us / ref.media_us, 2, lingua),
                "p50 ÷ sem limite" if pt else "p50 ÷ no limit": faixa(x.p50_us / ref.p50_us, 2, lingua),
                "p95, 6 modelos sem o random forest (ms)" if pt else "p95, 6 models without random forest (ms)": faixa(sem_rf.p95_us / 1000, 1, lingua),
                "p95 do random forest (ms)" if pt else "random forest p95 (ms)": num(x.p95_us["RandomForest"] / 1000, 1, lingua),
                "degradação do p95" if pt else "p95 degradation": faixa(x.degradacao_p95, 2, lingua),
                "pico de memória, cgroup (MiB)" if pt else "memory peak, cgroup (MiB)": faixa(c.pico_memoria_cgroup_mib, 0, lingua),
                "PSS máximo (MiB)" if pt else "max PSS (MiB)": faixa(c.pss_max_mib, 0, lingua),
                "pico ÷ teto de RAM" if pt else "peak ÷ RAM cap": "—" if teto is None else faixa(c.pico_memoria_cgroup_mib / teto, 2, lingua),
                "temperatura durante (°C)" if pt else "temperature during (°C)": f"{num(c.temperatura_min_c.min(), 1, lingua)} – {num(c.temperatura_max_c.max(), 1, lingua)}",
                "frequência mínima (MHz)" if pt else "minimum frequency (MHz)": num(c.frequencia_min_mhz.min(), 0, lingua),
                "amostras em throttling" if pt else "samples throttling": f"{int(c.amostras_em_throttling.sum())}/{int(c.amostras.sum())}",
            }
        )
    return pd.DataFrame(linhas)


def main() -> None:  ## Gera dados, tabelas e figuras de cada perfil e a comparação entre eles.
    DADOS.mkdir(exist_ok=True)
    FIGURAS.mkdir(exist_ok=True)
    cel, cond = celulas(), condicoes()
    for nome in ("perfis_de_dispositivo_por_condicao.csv", "perfis_de_dispositivo_por_processo.csv"):
        shutil.copy(PARTE.parent / nome, DADOS / nome)
    cel.to_csv(DADOS / "medidor_por_celula.csv", index=False)
    figura_comparativa(cond, cel)
    png(tabela_resumo(cond, cel, "en"), FIGURAS / "tabela-resumo-dos-perfis.png")
    (AQUI / "tabelas.md").write_text(
        "# Resumo: perfis de dispositivo contra o sem limite (rasp, 2026-12-03)\n\n"
        f"Processos por condição: {int(cond.processos.min())}. Faixas entre os 7 modelos. Medidor ligado (uma "
        "amostra por segundo de memória, temperatura, frequência e `get_throttled`). Sem carga nos outros núcleos. "
        "Detalhe por modelo na subpasta de cada perfil. Gerado por `gerar_tabelas_e_figuras.py`.\n\n"
        + markdown(tabela_resumo(cond, cel, "pt"))
        + "\n"
    )
    referencia = AQUI / "sem-limite-referencia"
    (referencia / "figuras").mkdir(parents=True, exist_ok=True)
    png(tabela_recursos(cel, REFERENCIA, "en"), referencia / "figuras" / "tabela-recursos.png")
    (referencia / "tabelas.md").write_text(
        "# Sem limite (a referência dos perfis), rasp, 2026-12-03\n\n## Recursos medidos a cada segundo\n\n"
        + markdown(tabela_recursos(cel, REFERENCIA, "pt"))
        + "\n"
    )
    for perfil, (pasta_nome, *_) in PERFIS.items():
        pasta = AQUI / pasta_nome
        figuras = pasta / "figuras"
        figuras.mkdir(parents=True, exist_ok=True)
        partes = [
            f"# {pasta_nome}: contra o sem limite (rasp, 2026-12-03)\n",
            f"Perfil na matriz: `{perfil}`. Processos por condição: {int(cond.processos.min())}. "
            "Gerado por `../gerar_tabelas_e_figuras.py`.\n",
        ]
        for tipo, titulo, fazer in (
            ("latencia", "Latência por chamada (1 pacote)", tabela_latencia),
            ("recursos", "Recursos medidos a cada segundo", None),
        ):
            gerar = (lambda lingua: fazer(cond, perfil, lingua)) if fazer else (
                lambda lingua: tabela_recursos(cel, perfil, lingua)
            )
            png(gerar("en"), figuras / f"tabela-{tipo}.png")
            partes.append(f"## {titulo}\n\n{markdown(gerar('pt'))}\n")
        figura_series(cel, perfil, figuras)
        figura_distribuicao(perfil, figuras)
        (pasta / "tabelas.md").write_text("\n".join(partes))


if __name__ == "__main__":
    main()
