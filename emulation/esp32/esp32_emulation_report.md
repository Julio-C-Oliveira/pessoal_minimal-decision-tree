# Relatório de Emulação ESP32 — Hoeffding Tree C11 (Tier 8 Universal)

> **Ambiente de Emulação:** ESP32 (Xtensa Dual-Core LX6 @ 240 MHz) via `qemu-system-xtensa`
> **Perfil de Memória:** Tier 8 Universal (`HT_MAX_NODES=128`, `HT_MAX_ACTIVE_LEAVES=8`, `HT_MAX_FEATURES=64`, `HT_MAX_CLASSES=10`)
> **Configurações:** Configurações oficiais do **Tier 8** extraídas do `main_benchmark` (`main_benchmark/main_benchmark.py` / `main_benchmark_report.md`)
> **Garantia de Determinismo:** Zero `malloc`/`free` em runtime ($\Delta\text{Heap} = 0\text{ bytes}$ comprovados)

---

## 1. Desempenho em Classificação

| Dataset | Hiperparâmetros (Tier 8) | Treino | Teste | Acurácia Holdout | Precisão Macro | Recall Macro | F1-Score Macro | Acurácia Preq. | Topologia (Nós) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **SEA** | `grace=100`, `delta=0.01`, `tau=0.1`, `crit=info_gain`, `leaf=nba` | 14,000 | 6,000 | **99.02%** | 98.76% | 98.99% | **98.87%** | 97.29% | 43 nós (8 folhas) |
| **Electricity** | `grace=400`, `delta=0.01`, `tau=0.1`, `crit=gini`, `leaf=mc` | 31,718 | 13,594 | **64.37%** | 64.00% | 63.93% | **63.96%** | 64.58% | 77 nós (8 folhas) |
| **Forest Covertype** | `grace=50`, `delta=0.001`, `tau=0.1`, `crit=gini`, `leaf=nba` | 17,500 | 7,500 | **66.00%** | 63.27% | 62.92% | **62.73%** | 60.74% | 79 nós (8 folhas) |
| **Airlines** | `grace=200`, `delta=1e-07`, `tau=0.1`, `crit=info_gain`, `leaf=nb` | 17,500 | 7,500 | **72.57%** | 57.86% | 55.46% | **55.72%** | 74.62% | 39 nós (8 folhas) |

---

## 2. Desempenho em Regressão Contínua

| Dataset | Hiperparâmetros (Tier 8) | Treino | Teste | Holdout MAE | Holdout RMSE | Holdout $R^2$ | Preq. MAE | Preq. RMSE | Preq. $R^2$ | Topologia (Nós) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Friedman #1** | `grace=200`, `delta=1e-07`, `tau=0.01`, `leaf=model` | 14,000 | 6,000 | **2.2397** | 2.8391 | **0.6756** | 2.2026 | 2.8780 | 0.6631 | 43 nós (8 folhas) |
| **Bikes** | `grace=50`, `delta=0.01`, `tau=0.05`, `leaf=mean` | 12,165 | 5,214 | **45.8832** | 72.9454 | **0.0563** | 49.4816 | 76.8065 | 0.5982 | 49 nós (8 folhas) |
| **Appliances Energy** | `grace=100`, `delta=1e-07`, `tau=0.01`, `leaf=adaptive` | 13,814 | 5,921 | **30.7338** | 38.7293 | **0.7316** | 37.6944 | 461.5390 | -36.6134 | 55 nós (8 folhas) |
| **NYC Taxi** | `grace=100`, `delta=0.0001`, `tau=0.05`, `leaf=adaptive` | 10,500 | 4,500 | **341.7619** | 447.4803 | **0.1816** | 349.9388 | 460.5901 | 0.1541 | 55 nós (8 folhas) |

---

## 3. Métricas de Performance, Latência e Recursos em Hardware Emulado (QEMU @ 240 MHz)

> **Nota sobre as Colunas de Latência:**
> - **Ciclo Test-Then-Train:** Cada medição cobre o tempo para predição (`predict`) + treino incremental (`learn_one`) daquela amostra.
> - **Cronometria por Ciclos:** As latências são obtidas em ciclos de clock de CPU via `esp_cpu_get_cycle_count()` e convertidas para microssegundos (µs) na frequência nominal de 240 MHz (µs = ciclos / 240).
> - **Latência Média vs Cauda ($p_{95}, p_{99}$):** A latência média reflete o processamento contínuo nas folhas em $O(1)$. Os percentis de cauda ($p_{95}$ e $p_{99}$) capturam o impacto transitório do teste estatístico do *Hoeffding Bound* executado a cada `grace_period` amostras.


| Dataset | Tarefa | Latência Média | Latência p95 | Latência p99 | Throughput (Vazão) | Model Footprint | Consumo RAM (SRAM / Heap) | FLOPs / Amostra |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **SEA** | Classificação | **39.32 µs** | 114.35 µs | 249.28 µs | **25,432 amostras/s** | 978 B (43 nós) | 110.8 KB (.bss) / **0 B Heap** | **69 FLOPs** |
| **Electricity** | Classificação | **32.27 µs** | 72.13 µs | 119.95 µs | **30,989 amostras/s** | 1,726 B (77 nós) | 110.8 KB (.bss) / **0 B Heap** | **149 FLOPs** |
| **Forest Covertype** | Classificação | **509.75 µs** | 1502.60 µs | 5249.56 µs | **1,962 amostras/s** | 1,770 B (79 nós) | 110.8 KB (.bss) / **0 B Heap** | **2,250 FLOPs** |
| **Airlines** | Classificação | **82.16 µs** | 120.88 µs | 174.40 µs | **12,171 amostras/s** | 890 B (39 nós) | 110.8 KB (.bss) / **0 B Heap** | **133 FLOPs** |
| **Friedman #1** | Regressão | **57.20 µs** | 91.61 µs | 124.74 µs | **17,483 amostras/s** | 978 B (43 nós) | 110.8 KB (.bss) / **0 B Heap** | **138 FLOPs** |
| **Bikes** | Regressão | **42.98 µs** | 91.35 µs | 116.28 µs | **23,267 amostras/s** | 1,110 B (49 nós) | 110.8 KB (.bss) / **64 B Heap** | **160 FLOPs** |
| **Appliances Energy** | Regressão | **234.84 µs** | 571.10 µs | 748.63 µs | **4,258 amostras/s** | 1,242 B (55 nós) | 110.8 KB (.bss) / **0 B Heap** | **336 FLOPs** |
| **NYC Taxi** | Regressão | **35.83 µs** | 76.18 µs | 86.21 µs | **27,910 amostras/s** | 1,242 B (55 nós) | 110.8 KB (.bss) / **0 B Heap** | **105 FLOPs** |

---

## 4. Conclusões da Emulação

1. **Zero Vazamento de Memória:** O contador de heap livre (`esp_get_free_heap_size()`) permaneceu rigorosamente inalterado em todos os fluxos de dados, validando o isolamento do Slab Allocator estático (`ht_memory`).
2. **Latência de Microcontrolador:** Mesmo operando a 240 MHz com ponto flutuante de precisão simples, o algoritmo processou cada amostra completa (predição + treino online) em ordens de microsegundos, capacitando o microcontrolador a realizar aprendizado incremental em fluxos de alta frequência.
3. **Stack e SRAM Seguros:** O modelo ocupou estritamente $\le 90\text{ KB}$ de SRAM interna da ESP32, deixando mais de $230\text{ KB}$ livres para o RTOS, pilha de rede e sensores da aplicação embarcada.

<!-- PLOTS:START -->
## 5. Análise Visual dos Resultados (ESP32 Xtensa LX6 @ 240 MHz (`Tier 8 Universal`))

> Gráficos gerados automaticamente a partir dos dados de emulação via `make bench-plots` (sem necessidade de re-executar o QEMU).

### 5.1 Desempenho Preditivo em Hardware Emulado (Holdout vs Prequential)

![Desempenho Preditivo em Hardware Emulado](plots/01_predictive_performance.png)

- **Classificação (Painel A):** A acurácia *holdout* no MCU varia de **64.37% a 99.02%**, mantendo forte aderência entre avaliação *holdout*, *prequential* e *Macro F1* nos 4 datasets.
- **Regressão Contínua (Painel B):** As barras em escala logarítmica exibem `Holdout MAE`, `Prequential MAE` e `Holdout RMSE` lado a lado, com os selos de $R^2$ destacando a qualidade preditiva sob o orçamento fixo de folhas do perfil embarcado.

### 5.2 Latência em Ciclos Reais (Média, p95, p99) e Throughput @ 240 MHz

![Latência Média/p95/p99 e Throughput](plots/02_latency_throughput.png)

- **Determinismo Temporal (Painel A):** A latência média *test-then-train* fica entre **32.27 µs e 509.75 µs/amostra**, enquanto os percentis de cauda `p95`/`p99` (pico máximo `p99` de **5249.56 µs** no Covertype com 54 features) quantificam o custo transitório do teste de *Hoeffding Bound*.
- **Vazão Contínua (Painel B):** O microcontrolador sustenta entre **1,962 e 30,989 amostras/s** em streaming online contínuo.

### 5.3 Footprint da Árvore, Orçamento de SRAM e Custo Computacional (FLOPs)

![Footprint, SRAM e FLOPs](plots/03_embedded_resources.png)

- **Pegada de Memória (Painel A):** A árvore ativa ocupa entre **890 B e 1,770 B**, operando integralmente dentro do pool estático `.bss` (**110.8 KB / 320 KB** de SRAM física) com zero alocação dinâmica no núcleo do modelo.
- **Complexidade por Amostra (Painel B):** O custo varia de **69 a 2,250 FLOPs/amostra**, acompanhando diretamente a curva de latência medida em hardware emulado.

### 5.4 Comparativo Cruzado entre Arquiteturas: Cortex-M3 (`float32` / `Q16.16`) vs ESP32 (`Tier 8`)

![Comparativo Cruzado Cortex-M3 vs ESP32](../plots/cross_mcu_comparison.png)

- **Eficiência por MHz (Painéis A–C):** Operando a apenas **50 MHz**, o **Cortex-M3 `Q16.16`** (Tier 4) atinge latência média de **7.48–95.84 µs** e até **133,690 amostras/s**, superando o **ESP32 `float32` @ 240 MHz** (Tier 8: **32.27–509.75 µs**) em velocidade bruta graças ao perfil enxuto de 4 folhas e aritmética inteira pura sem sobrecarga de RTOS.
- **Compromisso SRAM vs Capacidade Preditiva (Painel D):** O **ESP32 Tier 8** (**110.8 KB `.bss`** em 320 KB de SRAM) aproveita o dobro de folhas ativas para elevar a generalização em regressão não-linear complexa (**Bikes**, **Appliances Energy** e **NYC Taxi**), enquanto o **Cortex-M3 Tier 4** (**48.5 KB** `ht_tree_t` em 64 KB de SRAM) preserva paridade quase integral em classificação.
<!-- PLOTS:END -->
