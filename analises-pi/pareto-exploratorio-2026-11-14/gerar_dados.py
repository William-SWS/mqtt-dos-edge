## Junta MCC (teste), latência e ΔPSS de cada configuração e calcula a fronteira de Pareto exploratória (3 eixos).

import csv
from pathlib import Path

AQUI = Path(__file__).parent
RAIZ = AQUI.parents[1]
DADOS = AQUI / "dados"
DADOS.mkdir(exist_ok=True)
BATERIA = RAIZ / "analises-pi/bateria-ref-2026-11-12/dados"
SLA = RAIZ / "analises-pi/sla-http-2026-11-12/dados"
TESTE = RAIZ / "outputs/paper_protocol/test.csv"

## Margens da ε-dominância (relativa, absoluta): MCC ±0,005; latência máx(5%, 5 µs); ΔPSS máx(5%, 64 KiB).
MARGENS = ((0.0, 0.005), (0.05, 0.005), (0.05, 64 / 1024))


def ler(caminho):  ## Lê um CSV como lista de dicionários.
    with open(caminho, encoding="utf-8") as f:
        return list(csv.DictReader(f))


def vetor(mcc, lat, mem):  ## Os três eixos todos para minimizar: (-MCC, latência, ΔPSS).
    return (-mcc, lat, mem)


def domina(a, b):  ## Dominância estrita: a não é pior em nenhum eixo e é melhor em algum.
    return all(x <= y for x, y in zip(a, b)) and any(x < y for x, y in zip(a, b))


def domina_eps(a, b):  ## ε-dominância: a não é pior por mais que a margem em eixo nenhum e é melhor por mais que a margem em algum.
    pior = melhor = False
    for x, y, (rel, absoluta) in zip(a, b, MARGENS):
        tolerancia = max(rel * max(abs(x), abs(y)), absoluta)
        pior |= x - y > tolerancia
        melhor |= y - x > tolerancia
    return melhor and not pior


def fronteira(pontos, regra=domina):  ## Para cada ponto, os índices de quem o domina (lista vazia = está na fronteira).
    return [[j for j, outro in enumerate(pontos) if j != i and regra(outro, p)] for i, p in enumerate(pontos)]


def autoteste():  ## Casos conhecidos da dominância e da margem; falha alto se a lógica quebrar.
    assert domina(vetor(0.9, 1, 1), vetor(0.8, 2, 2)) and not domina(vetor(0.9, 1, 1), vetor(0.9, 1, 1))
    assert not domina(vetor(0.9, 1, 3), vetor(0.8, 2, 2))
    assert fronteira([vetor(0.9, 1, 1), vetor(0.8, 2, 2), vetor(0.95, 3, 1)]) == [[], [0], []]
    assert not domina_eps(vetor(0.9, 10, 1.0), vetor(0.898, 10.4, 1.01))
    assert domina_eps(vetor(0.9, 10, 1.0), vetor(0.88, 10.4, 1.01))


def memoria(config):  ## ΔPSS (média, mínimo e máximo entre repetições); o SVM usa o processo só de B = 1.
    linhas = [r for r in ler(BATERIA / "ref_memoria_por_repeticao.csv") if r["configuracao"] == config]
    if config == "LowVariance__SVM":
        linhas = [r for r in linhas if r["rotulo"].endswith("_B1")]
    valores = [float(r["delta_pss_MiB"]) for r in linhas]
    return sum(valores) / len(valores), min(valores), max(valores)


def latencia_processo(config):  ## p95 em processo, B = 1 (ms); a árvore tem dois controles, e fica a média com a união dos ICs.
    linhas = [r for r in ler(BATERIA / "ref_latencias_agregado_ic.csv") if r["configuracao"] == config and r["B"] == "1"]
    p95 = [float(r["p95_us"]) / 1000 for r in linhas]
    return sum(p95) / len(p95), min(float(r["p95_ic_inf_us"]) for r in linhas) / 1000, max(float(r["p95_ic_sup_us"]) for r in linhas) / 1000


def latencia_http(config):  ## p95 do /predict via HTTP em loopback, B = 1 (ms), com o IC exploratório.
    modelo = config.split("__")[1]
    r = next(r for r in ler(SLA / "sla_latencias_agregado_ic.csv") if r["modelo"] == modelo and r["endpoint"] == "predict")
    return float(r["p95_ms"]), float(r["p95_ic_inf_ms"]), float(r["p95_ic_sup_ms"])


def montar(variante, configs):  ## As linhas de uma variante, já com as quatro leituras da fronteira (ponto, ε, possível e certa).
    teste = {f"{r['selector']}__{r['model']}": r for r in ler(TESTE)}
    veredito = {r["modelo"]: r["veredito_sla"] for r in ler(SLA / "sla_decomposicao.csv")}
    linhas = []
    for config in configs:
        t = teste[config]
        lat = latencia_http(config) if variante == "http" else latencia_processo(config)
        mem = memoria(config)
        linhas.append({
            "config": config, "label": config.split("__")[1],
            "mcc": float(t["mcc"]), "mcc_low": float(t["mcc_low"]), "mcc_high": float(t["mcc_high"]),
            "p95_ms": lat[0], "p95_low_ms": lat[1], "p95_high_ms": lat[2],
            "dpss_mib": mem[0], "dpss_min_mib": mem[1], "dpss_max_mib": mem[2],
            "sla_http": veredito[config.split("__")[1]],
        })
    centro = [vetor(l["mcc"], l["p95_ms"], l["dpss_mib"]) for l in linhas]
    melhor = [vetor(l["mcc_high"], l["p95_low_ms"], l["dpss_min_mib"]) for l in linhas]
    pior = [vetor(l["mcc_low"], l["p95_high_ms"], l["dpss_max_mib"]) for l in linhas]
    por_ponto, por_eps = fronteira(centro), fronteira(centro, domina_eps)
    for i, linha in enumerate(linhas):
        outros = [j for j in range(len(linhas)) if j != i]
        linha["point"] = not por_ponto[i]
        linha["eps_not_dominated"] = not por_eps[i]
        ## Possível: nem o pior caso de ninguém domina o melhor caso dele. Certo: nem o melhor caso de ninguém domina o pior caso dele.
        linha["possible"] = not any(domina(pior[j], melhor[i]) for j in outros)
        linha["certain"] = not any(domina(melhor[j], pior[i]) for j in outros)
        assert linha["possible"] or not linha["certain"]
        linha["dominated_by"] = ";".join(linhas[j]["label"] for j in por_ponto[i])
    return linhas


def gravar(nome, linhas):  ## Grava as linhas de uma variante em `dados/`.
    with open(DADOS / nome, "w", newline="", encoding="utf-8") as f:
        escritor = csv.DictWriter(f, fieldnames=list(linhas[0]))
        escritor.writeheader()
        escritor.writerows(linhas)
    print("ok", nome, len(linhas), "configurações")


if __name__ == "__main__":
    autoteste()
    sete = [f"LowVariance__{m}" for m in ("DecisionTree", "LDA", "GaussianNB", "QDA", "GradientBoosting", "SVM", "RandomForest")]
    gravar("pareto_http.csv", montar("http", sete))
    gravar("pareto_inproc.csv", montar("inproc", sete))
