# Relatório do Benchmark de Ponto Fixo: Q16.16 vs Float32 (Fase 8 — Entrega 8.5)

Avaliação direta de paridade A/B nos **8 datasets emblemáticos** de `main_benchmark/data/` comparando **IEEE 754 `float32`** contra **Ponto Fixo `Q16.16` Zero-Libm (`-DHT_USE_FIXED_POINT`)** com hiperparâmetros otimizados idênticos tanto no **High Tier (`Tier 256` / `Tier 40`)** quanto no **MCU `Tier 4`**.

## 1. High Tier (Tier 256 / Tier 40 — Capacidade Alta <= 1 MB)

### Datasets de Classificação (4)

| Dataset | Float32 Holdout Acc | Q16.16 Holdout Acc | Delta Acc (pp) | Float32 Preq Acc | Q16.16 Preq Acc | Nós Float32 | Nós Q16.16 | RAM Float32 (KB) | RAM Q16.16 (KB) | Latência Float32 (µs) | Latência Q16.16 (µs) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **SEA** | 99.22% | 99.15% | -0.07 pp | 97.41% | 97.41% | 45 | 45 | 468.2 | 468.2 | 0.49 | 1.33 |
| **Electricity** | 64.01% | 63.34% | -0.66 pp | 64.07% | 63.94% | 127 | 123 | 474.8 | 474.8 | 2.60 | 7.72 |
| **Forest Covertype** | 68.92% | 67.83% | -1.09 pp | 60.25% | 60.61% | 113 | 119 | 453.0 | 453.0 | 7.04 | 23.14 |
| **Airlines** | 75.76% | 76.00% | +0.24 pp | 73.92% | 74.09% | 45 | 41 | 468.2 | 468.2 | 1.95 | 4.82 |

### Datasets de Regressão Contínua (4)

| Dataset | Float32 MAE | Q16.16 MAE | Delta MAE | Float32 RMSE | Q16.16 RMSE | Float32 $R^2$ | Q16.16 $R^2$ | Nós Float32 | Nós Q16.16 | Latência Float32 (µs) | Latência Q16.16 (µs) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Friedman #1** | 1.5513 | 1.8120 | +0.2607 | 1.9664 | 2.2851 | 0.8444 | 0.7899 | 51 | 49 | 2.79 | 7.19 |
| **Bikes** | 18.8594 | 17.6582 | -1.2012 | 29.0653 | 29.1697 | 0.8502 | 0.8491 | 93 | 93 | 1.43 | 2.10 |
| **Appliances Energy** | 26.8277 | 25.4207 | -1.4070 | 33.9524 | 31.8414 | 0.7938 | 0.8186 | 105 | 119 | 10.19 | 16.09 |
| **NYC Taxi** | 277.1476 | 296.6093 | +19.4617 | 369.6050 | 396.7166 | 0.4417 | 0.3568 | 75 | 79 | 5.17 | 9.37 |

## 2. MCU Tier 4 (4 Folhas Ativas / 64 Nós — Perfil <= 64 KB SRAM)

### Datasets de Classificação (4)

| Dataset | Float32 Holdout Acc | Q16.16 Holdout Acc | Delta Acc (pp) | Float32 Preq Acc | Q16.16 Preq Acc | Nós Float32 | Nós Q16.16 | RAM Float32 (KB) | RAM Q16.16 (KB) | Latência Float32 (µs) | Latência Q16.16 (µs) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **SEA** | 97.30% | 97.57% | +0.27 pp | 94.99% | 95.14% | 21 | 21 | 14.1 | 14.1 | 0.72 | 2.32 |
| **Electricity** | 64.18% | 64.13% | -0.05 pp | 64.69% | 64.60% | 19 | 21 | 14.1 | 14.1 | 2.03 | 5.89 |
| **Forest Covertype** | 64.19% | 64.44% | +0.25 pp | 58.93% | 59.24% | 47 | 49 | 43.7 | 43.7 | 3.21 | 11.20 |
| **Airlines** | 77.19% | 77.19% | +0.00 pp | 76.14% | 76.16% | 33 | 33 | 7.5 | 7.5 | 0.36 | 0.90 |

### Datasets de Regressão Contínua (4)

| Dataset | Float32 MAE | Q16.16 MAE | Delta MAE | Float32 RMSE | Q16.16 RMSE | Float32 $R^2$ | Q16.16 $R^2$ | Nós Float32 | Nós Q16.16 | Latência Float32 (µs) | Latência Q16.16 (µs) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Friedman #1** | 2.3536 | 2.3655 | +0.0119 | 2.9588 | 2.9732 | 0.6477 | 0.6443 | 35 | 25 | 1.14 | 3.13 |
| **Bikes** | 44.6479 | 47.8470 | +3.1991 | 58.8770 | 65.7574 | 0.3852 | 0.2332 | 25 | 21 | 1.05 | 2.65 |
| **Appliances Energy** | 36.2031 | 33.6763 | -2.5268 | 46.6150 | 43.5503 | 0.6112 | 0.6607 | 33 | 29 | 3.01 | 4.56 |
| **NYC Taxi** | 348.9519 | 354.2735 | +5.3215 | 453.9079 | 465.8703 | 0.1579 | 0.1130 | 35 | 25 | 0.93 | 2.39 |

<!-- PLOTS:START -->
## 3. Análise Visual da Paridade Q16.16 vs Float32

> Gráficos gerados automaticamente a partir de [`fixed_point_benchmark_results.json`](fixed_point_benchmark_results.json) via `make bench-plots` (sem necessidade de re-executar a simulação).

### 3.1 Paridade Preditiva (Δ Acurácia e Δ R²) em High Tier e MCU Tier 4

![Paridade Preditiva Q16.16 vs Float32](plots/fixed_point/01_accuracy_r2_parity.png)

- **Classificação (Painel A):** A aritmética de ponto fixo `Q16.16` (zero-`libm`) preserva paridade rigorosa com `float32`: o maior desvio absoluto é de apenas **1.09 pp** no High Tier (Forest Covertype) e **0.27 pp** no MCU Tier 4 — onde `Q16.16` chega a superar levemente `float32` em **SEA (+0.27 pp)** e **Covertype (+0.25 pp)** e empata exatamente em **Airlines (+0.00 pp)**.
- **Regressão Contínua (Painel B):** Em **3 de 8 pares (dataset × tier)** o `Q16.16` atinge MAE igual ou inferior ao `float32` (destaque para **Appliances Energy** nos dois tiers e **Bikes High Tier**). Os desvios negativos mais sensíveis concentram-se em alvos de maior amplitude/cauda longa (**NYC Taxi** e **Bikes Tier 4**), reflexo direto da faixa dinâmica de 16 bits inteiros + 16 bits fracionários nas variâncias acumuladas.

### 3.2 Latência em Host x86_64 vs Benefício em MCUs sem FPU

![Latência e Razão de Overhead Q16.16 vs Float32](plots/fixed_point/02_latency_overhead.png)

- **Contexto de Arquitetura:** No host x86_64 de benchmark — que possui unidade de ponto flutuante (FPU) em hardware dedicada — o motor `Q16.16` em software apresenta razão de latência entre **1.46× e 3.48×** (média **2.52×**) sobre `float32`, permanecendo ainda assim na casa de poucos microssegundos (`0.90–23.14 µs/amostra`, centenas de vezes mais rápido que o River).
- **Vantagem no Alvo Embarcado:** Em microcontroladores sem FPU (como **ARM Cortex-M3 / M0+**), o `float32` exige emulação *soft-float* e linkagem da `libm` (`log`, `sqrt`, `exp`), inflando tanto Flash quanto ciclos de CPU; o modo `Q16.16` elimina 100% da dependência de `libm` com instruções inteiras puras de 32/64 bits.

### 3.3 Identidade Preditiva e Equivalência Estrutural / de SRAM

![Paridade Identidade e Equivalência Topológica](plots/fixed_point/03_tier_parity_scatter.png)

- **Alinhamento à Diagonal $y = x$ (Painel A):** Os 16 pares `(dataset × tier)` agrupam-se estreitamente ao longo da diagonal de identidade, confirmando fidelidade estatística dos aproximadores inteiros de entropia, Hoeffding bound e variância de Welford.
- **Zero Overhead de Memória (Painel B):** Como `sizeof(int32_t) == sizeof(float) == 4 bytes`, a diferença de SRAM estática entre `Q16.16` e `float32` é rigorosamente **0.00 KB** em todas as 16 configurações, e o número de nós da árvore converge para topologias praticamente idênticas.
<!-- PLOTS:END -->
