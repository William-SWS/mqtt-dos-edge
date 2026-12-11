# Estresse por perfil de dispositivo: cota de CPU e teto de RAM (rasp, 2026-12-03)

Os 7 modelos (seletor LowVariance, Pipeline do scikit-learn, 1 pacote por chamada, latência em processo) medidos no
núcleo 2 com o processo preso a uma **cota de CPU** e a um **teto de RAM** pelo cgroup (`systemd-run --user --scope`,
`CPUQuota` e `MemoryMax`), sem carga nos outros núcleos. Cada perfil é comparado com o **sem limite** da mesma sessão.
6 processos novos por condição, 10.000 chamadas por processo, ordem sorteada, espera de resfriamento antes de cada
célula. **Medidor ligado** (decisão 202): uma amostra por segundo do pico de memória do cgroup, PSS, temperatura,
frequência e `get_throttled`, no núcleo 1; custa ~1,2% no p95 (validação de 15/11). **Análise adicional, leitura post
hoc**; a entrada do estresse no artigo ainda não foi decidida (decisão 197). Sessão de 02/12 22:13 a 03/12 09:00, 168
células, nenhuma descartada, nenhum processo encerrado por falta de memória.

- Resumo de todos os perfis: `tabelas.md` e `figuras/tabela-resumo-dos-perfis.png`;
  `figuras/media-p95-e-pico-de-memoria-por-perfil.png` (média, p95 e pico de memória, modelo a modelo).
- Detalhe por modelo: uma subpasta por perfil, com `tabelas.md` e `figuras/` (tabelas em PNG, temperatura e frequência
  a cada segundo, distribuição das chamadas da árvore); `sem-limite-referencia/` traz os recursos da referência.
- Figuras no estilo da bateria de referência (`../estresse-nucleos-0-e-3-2026-12-02/gerar_figuras_no_estilo_da_bateria_de_referencia.py`, gera as duas baterias):
  em cada subpasta, `latencia-p50-p95-p99-com-ic.png` (referência × condição), `temperatura-no-inicio-e-no-fim-de-cada-celula.png`
  e `p95-por-rodada-e-temperatura-no-inicio.png`; na raiz, `figuras/autocorrelacao-lag-1.png`. Sem a figura de custo fixo e por
  registro (a + b·B): o estresse só mediu 1 pacote por chamada.
- Dados: `dados/` (por condição, por processo e o resumo do medidor por célula). Brutos em
  `outputs/paper_protocol/device/matriz_de_estresse_com_resfriamento/perfis_de_dispositivo/` (não versionado).

```bash
uv run --package edge-bench python -m edge_bench.matrix analyze --out outputs/paper_protocol/device/matriz_de_estresse_com_resfriamento
uv run python analises-pi/estresse-perfis-cota-de-cpu-e-teto-de-ram-2026-12-03/gerar_tabelas_e_figuras.py
```

## Perfis

| Subpasta | Cota de CPU | Teto de RAM |
|---|---|---|
| `1-nucleo-e-1024-mib` | sem cota (1 núcleo, como a referência) | 1.024 MiB |
| `meio-nucleo-e-512-mib` | 50% de um núcleo | 512 MiB |
| `um-quinto-de-nucleo-e-256-mib` | 20% de um núcleo | 256 MiB |

## Resultados

- **1 núcleo e 1.024 MiB = sem limite** (média e p95 dentro de ±1%).
- **A média cresce na proporção da cota:** 2,00× a 2,03× com meio núcleo, 5,03× a 5,11× com um quinto.
- **A mediana não muda, a cauda sim.** A cota é imposta em janelas de 100 ms (escalonador CFS): o processo roda até
  gastar a cota e fica parado o resto da janela. As chamadas que caem na pausa esperam ~50 ms (meio núcleo) ou ~80 ms
  (um quinto). p95 de 53 a 58 ms com meio núcleo e de 84 a 89 ms com um quinto (random forest 76 e 185 ms).
  Na árvore com um quinto, ~82% das chamadas saem em ~3,6 ms e ~18% em ~85 ms
  (`um-quinto-de-nucleo-e-256-mib/figuras/distribuicao-das-chamadas-da-arvore.png`).
- Por isso a degradação do p95 é **maior nos modelos rápidos** (árvore 14,4× e 22,8×) que no random forest (3,2× e
  7,7×): o p95 passa a ser o tempo da pausa, não o do modelo. O random forest com um quinto é o único caso em que a
  mediana muda (104 ms): uma chamada dele (~23 ms) não cabe nos 20 ms de CPU de cada janela.
- **Memória igual em todos os perfis:** pico do cgroup de 111 a 113 MiB (random forest 119), PSS máximo de 129 a 131
  MiB (random forest 138). Com 256 MiB, o pico ocupa 43% a 47% do teto. A maior parte é o interpretador com o
  scikit-learn carregado; os modelos diferem em poucos MiB.
- **Sem efeito térmico:** temperatura de 53,6 a 72,5 °C, 1.800 MHz e **zero amostras com throttling** em 33.670
  amostras por segundo. Os perfis medem o efeito puro da cota.
- A árvore é a mais barata em todos os perfis.
- Capacidade estimada da árvore por 1 ÷ média (não medida em fila): ~278 pacotes/s sem limite, ~139 com meio núcleo e
  ~55 com um quinto.

## Limitações

- A cota imita um aparelho que roda e para. Um processador de fato mais lento teria média parecida, mas não a cauda em
  degraus de 50 a 80 ms.
- A capacidade com cota é estimativa por proporção, não medida com fila.
- Só o Pipeline; o preditor direto não foi medido com cota.
