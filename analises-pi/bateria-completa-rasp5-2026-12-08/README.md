# Bateria completa de inferência no rasp 5 e comparação com o rasp 4 (2026-12-08)

Os 7 modelos (seletor LowVariance, Pipeline do scikit-learn, latência em processo no núcleo 2) medidos no Raspberry Pi
5 (8 GB, Cortex-A76 a 2,4 GHz, ventoinha) em 8 níveis de carga nos núcleos 0 e 3 e 4 perfis de dispositivo (cota de
CPU e teto de RAM pelo cgroup), com lotes de 1, 32, 1.024 e 18.925 pacotes por chamada, 6 processos novos por
condição e o medidor por segundo ligado em todas as células (temperatura, relógio real, ventoinha, potência do PMIC,
memória, ocupação por núcleo, pressão e rede). Decisão 203; entrada 15 do `SCRIPTS_PI.md`. Sessão de 08/12 11:37 a
09/12 00:55, 2.016 células de medição, todas válidas. **Análise adicional, leitura post hoc**, como as baterias de
estresse do rasp 4.

- Relatório completo: `relatorio-bateria-completa-rasp5.docx` e `.pdf` (WordCraft, template de relatório livre), escrito na primeira pessoa do singular, com a seção "Termos usados neste relatório" (glossário para quem não acompanhou o projeto).
- Tabelas: `tabelas.md` (pt) e `figuras/tabela-*.png` (en); a Tabela 2 do relatório também sai em português, pronta para compartilhar, em `figuras/tabela-2-latencia-por-modelo-rasp4-e-rasp5-em-portugues.png`.
- Figuras: `figuras/` (en), desenhadas na largura do relatório e todas com os valores medidos escritos no próprio gráfico (rótulos nas barras e nos pontos, mapas de calor com o valor e o IC em cada célula, quadros com mínimo, mediana e máximo nas séries no tempo).
- Dados: `dados/` (por condição, por processo, linha do tempo por segundo, células, deriva térmica, manipulação e
  custo do medidor). Brutos em `outputs/paper_protocol/device/bateria_completa_rasp5/` (não versionado).
- Comparação com o rasp 4: dados versionados de `../estresse-nucleos-0-e-3-2026-12-02/`,
  `../estresse-perfis-cota-de-cpu-e-teto-de-ram-2026-12-03/` e `../lotes-e-capacidade-sem-estresse-2026-11-24/`.

```bash
uv run --package edge-bench python -m edge_bench.matrix analyze --out outputs/paper_protocol/device/bateria_completa_rasp5
uv run --package edge-bench python -m edge_bench.validation analyze --out outputs/paper_protocol/device/bateria_completa_rasp5/custo_do_medidor
uv run python analises-pi/bateria-completa-rasp5-2026-12-08/gerar_tabelas_e_figuras.py
uv run python analises-pi/bateria-completa-rasp5-2026-12-08/gerar_relatorio.py   # precisa do WordCraft (Flatpak) e do template
```

## Resultados

- **Rasp 5 de 4× a 8× mais rápido** com 1 pacote: árvore 3,59 → 0,435 ms (8,3×), random forest 22,9 → 5,77 ms
  (4,0×). Com 18.925 pacotes o ganho cai para 2,2× a 4,0×; o SVM para de ganhar com lote a partir de 32 pacotes
  (~140 µs por pacote).
- **Sem efeito térmico:** máximo de 68,3 °C, `throttled` 0x0 em todas as células, relógio real em 2.400 MHz. Espera de
  resfriamento nos níveis: 21 min (rasp 4: 716 min, 86 células acima de 80 °C e 43 com limite térmico ativo).
- **Vizinhos custam pouco:** CPU a 100% nos núcleos 0 e 3, p95 +1% a +3% (rasp 4: +14% a +17%); MQTT a 2.000 msg/s,
  +4% a +8% (rasp 4: +25% a +33%); 6.144 MiB ocupados, sem efeito, sem swap. Pior caso (banda de memória e cartão
  SD): p95 2,2× a 3,8× (rasp 4: 4,9× a 6,7×), com o mesmo canário de memória (1,66× × 1,67×).
- **Cota de CPU:** a média segue a cota (2× e 5×), mas com chamadas de ~0,4 ms as pausas de 50 a 80 ms atingem menos
  de 5% das chamadas nos modelos rápidos: o p95 da árvore sobe no máximo 6% e o atraso vai para o p99 (80,7 ms com
  um quinto de núcleo). Naive Bayes, QDA e SVM (~1 ms) chegam a 61× a 75× no p95.
- **Memória:** pico do cgroup de 142 a 150 MiB (rasp 4: 111 a 119), provavelmente pelas páginas de 16 KiB do kernel do
  rasp 5 (rasp 4: 4 KiB); residente de 192 a 207 MiB. **Potência:** 1,8 a 4,7 W (mediana), picos de 6,3 W.

## Limitações

- Comparação entre placas com protocolos parecidos, não idênticos: o rasp 4 mediu os níveis sem medidor por segundo
  e os lotes com 30 processos; o rasp 5 mediu tudo com medidor e 6 processos.
- Parte das condições de 1.024 pacotes com cota tem meia-largura do p95 acima de 100% (200 chamadas e pausas de cota).
- Células curtas (~5 s) têm poucas amostras do medidor; cobertura mínima de 58%.
- A cota imita um aparelho que roda e para, não um processador mais lento; o MQTT foi gerado no próprio rasp.
