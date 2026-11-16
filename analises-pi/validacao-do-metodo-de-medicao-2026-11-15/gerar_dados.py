## Lê as células da validação do método de medição (rodada no rasp em 2026-11-15) e grava os CSVs de `dados/`.
## Uso: uv run python analises-pi/validacao-do-metodo-de-medicao-2026-11-15/gerar_dados.py [PASTA_DA_VALIDACAO]

import csv
import json
import sys
from pathlib import Path

import numpy as np
from edge_bench.validation import load_cells, p95_of_rows

AQUI = Path(__file__).parent
RAIZ = AQUI.parents[1]
DADOS = AQUI / "dados"
DADOS.mkdir(exist_ok=True)
ORIGEM = Path(sys.argv[1]) if len(sys.argv) > 1 else RAIZ / "outputs/paper_protocol/device/validation"
MIB = 1024 * 1024

## Nome de cada experimento, por extenso, ligado ao prefixo dos arquivos brutos (rótulos antigos: v1__, v2__, v3__, v4, v5__, cal__).
NOMES = {
    "mesmo_vs_novo_processo__": "Mesmo processo × processo novo",
    "custo_do_medidor__": "Custo do medidor de memória sobre a latência",
    "pico_amostrado_vs_contador__": "Pico de memória: máximo amostrado × contador do sistema",
    "zerar_contador_de_pico": "Zerar o contador de pico de memória",
    "svm_1_vs_4_threads__": "SVM com 1 × 4 threads",
    "repeticoes_para_ic__": "Repetições necessárias para o intervalo de confiança",
}


def gravar(nome, cabecalho, linhas):  ## Grava um CSV em `dados/`.
    with open(DADOS / nome, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(cabecalho)
        w.writerows(linhas)
    print("gravado", nome, len(linhas), "linhas")


def mesmo_processo_vs_novo():  ## O p95 de cada unidade (laço do mesmo processo ou processo novo), por modelo.
    linhas = []
    for rotulo, c in load_cells(ORIGEM, "mesmo_vs_novo_processo__").items():
        _, modelo, rodada, tipo = rotulo.split("__")
        grupo = "mesmo processo" if tipo == "mesmo" else "processo novo"
        for i, p95 in enumerate(p95_of_rows(c["durations_us"]), 1):
            unidade = f"{rodada}, laço {i}" if tipo == "mesmo" else f"{rodada}, {tipo}"
            linhas.append([modelo, grupo, unidade, round(p95, 3)])
    gravar("mesmo-processo-vs-processo-novo.csv", ["modelo", "grupo", "unidade", "p95_us"], linhas)


def custo_do_medidor():  ## O p95, o p50 e o p99 de cada bloco, com e sem o medidor de memória ligado.
    blocos = {}
    for rotulo, c in load_cells(ORIGEM, "custo_do_medidor__").items():
        _, bloco, braco = rotulo.split("__")
        braco = braco.removesuffix("_medidor")
        blocos.setdefault(bloco, {})[braco] = c["durations_us"][0]
    linhas = []
    for bloco, b in sorted(blocos.items()):
        if {"com", "sem"} <= b.keys():
            linha = [bloco]
            for q in (50, 95, 99):
                linha += [round(float(np.percentile(b["sem"], q)), 3), round(float(np.percentile(b["com"], q)), 3)]
            linhas.append(linha)
    cab = ["bloco", "p50_sem_us", "p50_com_us", "p95_sem_us", "p95_com_us", "p99_sem_us", "p99_com_us"]
    gravar("custo-do-medidor-de-memoria.csv", cab, linhas)


def pico_amostrado_vs_contador(resumo):  ## Por processo: primeira amostra, máximo amostrado e pico do contador, em MiB.
    linhas = []
    for p in resumo["pico_amostrado_vs_contador"]["processos"]:
        linhas.append(
            [
                p["rotulo"].replace("pico_amostrado_vs_contador__processo", "processo "),
                round(p["primeira_amostra_b"] / MIB, 3),
                round(p["maximo_amostrado_b"] / MIB, 3),
                round(p["pico_b"] / MIB, 3),
                round(100 * p["lacuna"], 3),
                p["amostras"],
            ]
        )
    cab = ["processo", "primeira_amostra_mib", "maximo_amostrado_mib", "pico_do_contador_mib", "lacuna_pct", "amostras"]
    gravar("pico-amostrado-vs-contador.csv", cab, linhas)


def zerar_contador(resumo):  ## As cinco leituras da célula que aloca 100 MiB, zera o pico e aloca 30 MiB.
    r = resumo["zerar_contador_de_pico"]["leituras"]
    leituras = [
        ("1. memória antes de alocar (referência)", r["r0_b"]),
        ("2. pico depois de alocar 100 MiB", r["p1_b"]),
        ("3. memória atual depois de liberar e zerar", r["c2_b"]),
        ("4. pico logo depois de zerar", r["p2_b"]),
        ("5. pico depois de alocar mais 30 MiB", r["p3_b"]),
        ("6. pico lido por um descritor novo (não zerado)", r["pico_por_descritor_novo_b"]),
    ]
    gravar("zerar-contador-de-pico.csv", ["leitura", "valor_mib"], [[n, round(v / MIB, 3)] for n, v in leituras])


def svm_threads():  ## O p50 e o p95 de cada processo do SVM, por tamanho de lote e número de threads.
    linhas = []
    for rotulo, c in load_cells(ORIGEM, "svm_1_vs_4_threads__").items():
        _, lote, threads, rep = rotulo.split("__")
        linha = c["durations_us"][0]
        linhas.append(
            [int(lote.removeprefix("lote")), int(threads.removeprefix("threads")), int(rep.removeprefix("rep")),
             round(float(np.percentile(linha, 50)), 3), round(float(np.percentile(linha, 95)), 3)]
        )  # fmt: skip
    gravar("svm-1-vs-4-threads.csv", ["lote_linhas_por_chamada", "threads", "repeticao", "p50_us", "p95_us"], sorted(linhas))


def repeticoes_necessarias(resumo):  ## A meia-largura do IC do p95 (média e pior caso) por número de processos, por modelo.
    linhas = []
    for modelo, c in resumo["calibracao"].items():
        for r in c["por_R"]:
            linhas.append(
                [modelo, r["R"], r["subconjuntos"], round(r["meia_largura_media_pct"], 3), round(r["meia_largura_max_pct"], 3)]
            )
    cab = ["modelo", "processos_R", "subconjuntos", "meia_largura_media_pct", "meia_largura_pior_pct"]
    gravar("repeticoes-necessarias-para-o-ic.csv", cab, linhas)


def p95_por_processo():  ## O p95 de cada processo da calibração (10 chamadas de 10.000 por modelo), em ms.
    linhas = []
    for rotulo, c in load_cells(ORIGEM, "repeticoes_para_ic__").items():
        _, modelo, n = rotulo.split("__")
        linhas.append([modelo, int(n.removeprefix("processo")), round(float(np.percentile(c["durations_us"][0], 95)) / 1000, 4)])
    gravar("p95-por-processo.csv", ["modelo", "processo", "p95_ms"], sorted(linhas))


def condicoes():  ## Quantas células cada experimento teve, a temperatura e o `throttled` de todas.
    resumo_linhas, temps, throttled = [], [], set()
    grupos = NOMES
    for prefixo, nome in grupos.items():
        cells = load_cells(ORIGEM, prefixo)
        t = [x for c in cells.values() for x in (c["before"]["temp_c"], c["after"]["temp_c"])]
        s = [c["seconds"] for c in cells.values()]
        for c in cells.values():
            throttled |= {c["before"]["throttled"], c["after"]["throttled"]}
        temps += t
        resumo_linhas.append([nome, len(cells), round(min(t), 1), round(max(t), 1), round(sum(s) / 60, 1)])
    gravar("condicoes-da-bateria.csv", ["experimento", "celulas_validas", "temp_min_c", "temp_max_c", "minutos_somados"], resumo_linhas)
    print("temperatura geral", min(temps), max(temps), "throttled vistos", sorted(throttled))


def decisoes():  ## A tabela de decisões, com o nome por extenso de cada experimento.
    with open(ORIGEM / "decisions.csv", encoding="utf-8") as f:
        linhas = list(csv.DictReader(f))
    saida = [[r["experimento"], r["configuracao"], r["estatistica"], r["valor"], r["limite"], r["veredito"], r["efeito_no_protocolo"], r["n"]] for r in linhas]
    cab = ["experimento", "configuracao", "o_que_se_mediu", "valor", "limite", "veredito", "efeito_no_protocolo", "n"]
    gravar("decisoes.csv", cab, saida)


if __name__ == "__main__":
    resumo = json.loads((ORIGEM / "resumo.json").read_text())
    mesmo_processo_vs_novo()
    custo_do_medidor()
    pico_amostrado_vs_contador(resumo)
    zerar_contador(resumo)
    svm_threads()
    repeticoes_necessarias(resumo)
    p95_por_processo()
    condicoes()
    decisoes()
