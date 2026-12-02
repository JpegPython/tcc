# Plano experimental

**Pergunta central:** quanto de qualidade na classificação de doenças em folhas se perde (ou não) ao trocar modelos caros (Red AI) por modelos baratos (Green AI / WNN), e onde está o **ponto ótimo entre custo e qualidade**?

Todos os experimentos rodam em **GPU**, no DGX-1 da UFF (Tesla P100). As execuções que entram nos resultados usam GPU exclusiva e reservada, com `--tag final`. As demais (testes, ajustes) usam as GPUs compartilhadas com `--tag debug` (ver [dgx.md](dgx.md)).

---

## Visão geral

```mermaid
flowchart LR
    F1[Fase 1<br/>Varredura ampla<br/>todos os modelos, protocolo fixo] --> F2[Fase 2<br/>Fronteira de Pareto<br/>escolha dos candidatos]
    F2 --> F3[Fase 3<br/>Fine-tuning dos candidatos<br/>custo × qualidade]
    F3 --> F4[Fase 4<br/>Avaliação final<br/>teste + laboratório → campo]
```

---

## Fase 1: Varredura ampla (baseline)

Treinar **todos os modelos**, fortes e fracos, com **o mesmo protocolo**, para que a diferença entre eles venha só da arquitetura.

| Item | Valor |
|---|---|
| Modelos | VGG16, ResNet50, ResNet18 (Red AI) · MobileNetV3-Large, MobileNetV2, MobileNetV3-Small, SqueezeNet 1.1 (Green AI) · WiSARD (WNN, script próprio) |
| Datasets | PlantVillage, PlantDoc, FieldPlant, Cassava |
| Protocolo | Pré-treino ImageNet, fine-tuning completo, 224px, AdamW lr 1e-4, batch 32, até 20 épocas, *early stopping* com paciência 5 no F1 de validação |
| Divisão | 70/15/15 estratificado (ou a divisão oficial do dataset) |
| Repetições | 3 seeds (`--seed 1 2 3`) → média ± desvio |
| Hardware | GPU 3 da DGX (a única exclusiva), sempre a mesma |
| Leitura de dados | `--workers 8` fixo em **todas** as execuções finais. Com 4, a GPU ficava esperando as imagens; o nº de workers muda tempo e energia, então precisa ser igual para todos os modelos |

Um dataset por vez, em segundo plano, no horário reservado:

```bash
bash scripts/dgx.sh -d f1-plantdoc 3 bash -c 'for s in 1 2 3; do bash scripts/run_all.sh data/plantdoc --seed $s --tag final --workers 8; done'
```

**Total:** (7 CNNs + WiSARD) × 4 datasets × 3 seeds = **96 execuções**. O `run_all.sh` já inclui a WiSARD, na configuração padrão (32px, RGB, termômetro de 8 bits, tuplas de 16 bits).

### Fase 3 para a WiSARD

A WiSARD não tem taxa de aprendizado nem épocas. As "alavancas" dela são outras:

| Alavanca | Valores sugeridos |
|---|---|
| `--tuple-size` | 8 / 12 / 16 / 24 / 32 |
| `--img-size` | 32 / 48 / 64 |
| `--color` | rgb / hsv |
| `--therm-bits` | 4 / 8 / 16 |

Cada execução da WiSARD custa segundos, então uma grade maior ainda sai mais barata que uma única época de VGG. Mesmo assim, as regras da busca valem igual: escolher pela validação e somar a energia da busca.

---

## Fase 2: Fronteira de Pareto e escolha dos candidatos

```bash
python src/analyze.py --tag final
```

Para cada dataset, o script gera o gráfico **qualidade × custo** e marca a **fronteira de Pareto**: as configurações em que nenhuma outra é ao mesmo tempo mais barata e melhor.

**Candidatos à fase 3:** os modelos da fronteira, mais os que ficam a até 2 pontos de F1 dela. Espera-se 2 a 4 modelos por dataset.

### Métricas de custo (medidas na GPU)

| Métrica | Coluna | Papel |
|---|---|---|
| **Energia de treino** | `train_energy_kwh` | **Custo principal** (Green AI) |
| Energia de treino líquida | `train_net_energy_kwh` | Mesma coisa, sem o consumo ocioso e sem o piso estimado de CPU/RAM. **Melhor para comparar modelos entre si** |
| Energia por imagem (inferência) | `test_energy_per_image_j` / `test_net_energy_per_image_j` | Custo de uso por diagnóstico, em joules |
| Tempo de treino | `train_time_s` | Custo de desenvolvimento |
| Energia de inferência | `test_energy_kwh` | Custo de uso |
| Latência por imagem | `latency_ms_bs1` | Custo de uso |
| Parâmetros, MACs, tamanho (MB) | `params_total`, `macs`, `model_size_mb` | Intrínsecos, independem do hardware |
| Latência em CPU | `cpu_latency_ms` | Complementar: indica viabilidade em aparelho sem GPU |

---

## Fase 3: Fine-tuning rumo ao ótimo

> **Cancelada em 19/11/2026.** A busca rodou de 18/11 18:04 a 19/11 ~14:10, com a GPU 3 dividida com outro usuário durante quase todo o período. Em 104 dos 108 jobs, o consumo ocioso da GPU ficou em 94–178 W, contra ~31–45 W de uma P100 parada. Por isso a energia e o tempo desses jobs não são confiáveis. As linhas foram marcadas como `descartado` no `summary.csv`, e os resultados finais do TCC são os da fase 1. O fine-tuning fica como trabalho futuro. O registro abaixo foi mantido como documentação do que foi planejado.

Ajustar os candidatos atuando sobre as "alavancas" que mexem no custo e na qualidade. Tudo é automatizado por [src/tune.py](../src/tune.py).

### Candidatos (definidos pela análise da fase 1, em 18/11/2026)

| Dataset | CNNs candidatas | Motivo |
|---|---|---|
| PlantDoc | MobileNetV2, MobileNetV3-Large, ResNet18 | a 2–4 pontos de F1 do melhor (ResNet50), com ~50% da energia |
| FieldPlant (≥ 30 imagens/classe) | ResNet18, MobileNetV2, MobileNetV3-Large | idem |
| Cassava | MobileNetV2, MobileNetV3-Large, MobileNetV3-Small | a 3–6 pontos do melhor (VGG16), com 8–18% da energia |
| PlantVillage | — | CNNs saturadas (todas ≥ 0,97 de F1) |
| **Todos os 4** | **WiSARD** | F1 de 0,08 a 0,54 na configuração padrão: o principal alvo |

### Grade

| Família | Alavanca | Valores |
|---|---|---|
| CNN | Resolução (`--img-size`) | 224 / 160 / 128 px |
| CNN | Backbone e taxa de aprendizado | completo com lr 1e-4 ou 3e-4; **congelado** com lr 1e-3 (adequado quando só a última camada treina) |
| CNN | Épocas | até **30** em todas as configurações da fase 3 (na fase 1, MobileNetV2 e SqueezeNet bateram no teto de 20) |
| WiSARD | Tupla (`--tuple-size`) | 8 / 12 / 16 / 24 bits (16 decorava: bleaching sempre 0) |
| WiSARD | Cor (`--color`) | RGB / HSV |
| WiSARD | Resolução (`--img-size`) | 32 / 64 px |

**Tamanho:** 9 pares dataset-CNN × 9 configurações + 4 datasets × 16 da WiSARD = **145 execuções na busca**, mais a confirmação.

*(Extensões, se houver tempo: destilação, com a melhor Red AI ensinando uma Green AI, e quantização INT8 pós-treino.)*

### Como rodar (GPU 3 reservada)

```bash
bash scripts/dgx.sh -d f3-busca 3 python src/tune.py search
```

```bash
bash scripts/dgx.sh -d f3-confirma 3 python src/tune.py confirm
```

```bash
bash scripts/dgx.sh cpu python src/tune.py report
```

- **`search`:** a grade, com **uma seed** (seed 1, tag `tuning`). Retoma de onde parou: execuções que já estão no `summary.csv` são puladas. `--dry-run` só lista; `--only wnn` / `--datasets plantdoc` limitam.
- **`confirm`:** para cada candidato, escolhe **pela validação** duas vencedoras e roda cada uma com **3 seeds** (tag `final`), para entrar na análise ao lado da fase 1:
  - **melhor:** maior F1 de validação;
  - **barata:** menor energia líquida de treino entre as que ficam a até 2 pontos da melhor (o critério do sweet spot).

  A configuração original da fase 1 também concorre; se ela vencer, nada roda de novo.
- **`report`:** custo total da busca e tabela das vencedoras.

### Regras para a busca não virar Red AI

1. **Escolher pela validação, nunca pelo teste.** O `tune.py confirm` usa só `val_f1_macro`. O conjunto de teste só entra na análise final.
2. **A busca também custa energia.** Todas as execuções de ajuste usam `--tag tuning`, e o `tune.py report` soma a energia. Ela é relatada junto com o resultado, porque o custo de encontrar o modelo faz parte do custo dele (princípio de Schwartz et al., *Green AI*).
3. **Orçamento fixo.** A grade foi definida antes, com 9 configurações por CNN e 16 pela WiSARD. Nada de Optuna ou AutoML, que multiplicariam o custo.
4. **Tudo na GPU 3.** Assim a energia da busca também é válida, e não é preciso repetir as finalistas para medir o custo.

---

## Critério de ótimo ("sweet spot")

Definido **antes** de ver os resultados, para não ser ajustado aos números:

> Entre todas as configurações, o sweet spot é **a de menor energia de treino entre as que ficam a até 2 pontos de F1 macro da melhor**.

```bash
python src/analyze.py --tag final --sweet-cost train_energy_kwh --tolerance 0.02
```

- **Por que F1 macro:** os datasets são desbalanceados, e uma doença rara importa tanto quanto uma comum.
- **Por que 2 pontos:** é uma perda pequena para o uso prático e costuma ficar próxima da variação entre seeds. Vale reportar também a sensibilidade com 1 e 5 pontos.
- **Por que energia de treino:** é o custo central da Green AI e o que mais pesa para uma universidade sem infraestrutura. Como análise complementar, repita com `--sweet-cost latency_ms_bs1` (custo de uso).

---

## Fase 4: Avaliação final

1. **Teste:** os sweet spots e o melhor Red AI de cada dataset, avaliados no conjunto de teste (3 seeds).
2. **Laboratório → campo:** treinar no PlantVillage (fotos de laboratório) e testar no PlantDoc (fotos de campo), nas classes em comum. Isso mostra se o modelo serve para o agricultor ou só funciona no laboratório. *(Precisa de um mapeamento de classes entre os datasets; a fazer.)*
3. **Resultado principal do TCC:** uma tabela e um gráfico por dataset, do tipo "o modelo X atinge Y% da qualidade do melhor Red AI com Z% da energia".

---

## Rastreamento das execuções

| Tag | Uso | Onde | Entra nos resultados? |
|---|---|---|---|
| `debug` | testes, depuração | GPU compartilhada | Não |
| `tuning` | fase 3 (busca) | Compartilhada ou exclusiva | Só a soma de energia da busca |
| `final` | fases 1 e 4 | **GPU exclusiva** | **Sim** |

---

## Cronograma de execução

*Proposto em 17/11/2026. Ajustar quando o prazo de entrega do TCC estiver definido.*

### Calibração (testes curtos em GPU compartilhada, 17/11/2026)

| Teste | Tempo | Energia | Observação |
|---|---|---|---|
| MobileNetV3-Small, PlantDoc, 1 época, `--workers 4` | 30 s | 0,0005 kWh (~60 W médios) | GPU esperando a leitura das imagens grandes do PlantDoc |
| VGG16, PlantVillage, 1 época, `--workers 8` | 2,2 min | 0,0093 kWh (~254 W médios) | GPU a pleno; pior caso da fase 1 |
| WiSARD, PlantDoc (treino completo) | ~6 s | 0,0002 kWh | inclui carregar e binarizar as imagens |
| Consumo ocioso | — | 56–58 W (GPU: 43,9 W) | P100 totalmente parada: ~31–33 W; sobe para ~44 W só com o modelo carregado |

### Orçamento de GPU

A GPU 3 é o recurso escasso: a única exclusiva, disputada pela comunidade.

| Fase | Onde | Horas (estimadas) |
|---|---|---|
| 1. Varredura ampla | **GPU 3, com reserva** | **~15–25 h** (teto com 20 épocas; o *early stopping* deve reduzir) |
| 3a. Busca de ajustes (só qualidade) | GPUs 0–2 compartilhadas | ~10–20 h, sem reserva |
| 3b. Finalistas, medindo a energia | **GPU 3, com reserva** | **~6–10 h** |
| 4. Teste final e laboratório → campo | **GPU 3, com reserva** | **~3–5 h** |
| **Total na GPU 3** | | **~25–40 h** (13 a 20 blocos de 2h) |

Estimativa da fase 1 por dataset (3 seeds × 8 modelos, até 20 épocas, mais ~1,5 min de medição por execução):

| Dataset | Treino | 1 época dos 7 CNNs (estimada) | Fase 1 completa |
|---|---|---|---|
| PlantDoc | 2,0 mil (fotos grandes) | ~2 min | ~2–3 h |
| FieldPlant | 6,0 mil (recortes grandes) | ~4–5 min | ~4–5 h |
| PlantVillage | 14,4 mil (256 px) | ~7 min | ~7–8 h |
| Cassava | 15,0 mil (800 px) | ~8–9 min | ~8–9 h |

**Recalibrar depois do PlantDoc:** ele é curto e roda primeiro justamente para medir o tempo real e corrigir as estimativas dos outros datasets.

### Semana a semana

| Semana | Atividades | GPU 3 |
|---|---|---|
| **1** (17–23/11) | **Decisões com o orientador:** FieldPlant (classes ≥ 30 imagens e/ou teste de campo), teste oficial do PlantDoc, critério do sweet spot (energia bruta ou líquida). **Fase 1 do PlantDoc** (calibração) e recálculo dos tempos. Implementar a decisão do FieldPlant. | ~4 h |
| **2** (24–30/11) | **Fase 1:** PlantVillage e Cassava, cada um numa noite. Começar a escrever a metodologia. | ~16 h (2 noites) |
| **3** (01–07/12) | **Fase 1:** FieldPlant. **Fase 2:** `analyze.py`, fronteira de Pareto, escolha de 2 a 4 candidatos por dataset. **Fase 3a:** busca em GPUs compartilhadas (`--tag tuning`), incluindo a grade da WiSARD. | ~5 h |
| **4** (08–14/12) | **Fase 3b:** finalistas de novo na GPU 3 para medir a energia. Recalcular o sweet spot. | ~6–10 h |
| **5** (15–21/12) | **Fase 4:** teste final e laboratório → campo. Gráficos e tabelas finais. | ~3–5 h |
| **Folga** (22/12 →) | Repetir o que falhar e escrever os resultados. | — |

### Regras práticas

- **Treinos longos à noite ou no fim de semana:** um bloco de 8 h (ex.: 22h–06h) cabe a fase 1 de um dataset, com menos disputa pela máquina.
- **Reservar com antecedência:** a planilha usa uma janela de ~7 dias. No começo de cada semana, reserve os blocos da seguinte.
- **Liberar o que sobrar:** terminou antes? Apague o seu nome dos blocos restantes.
- **Conferir nos primeiros minutos:** `docker logs -f <nome>` logo após iniciar, para pegar erros antes de gastar a reserva.
- **Antes de cada fase:** `df -h ~` (o disco é compartilhado) e `nvidia-smi` (GPU 3 sem processos de outros).

### Riscos

| Risco | Plano B |
|---|---|
| GPU 3 reservada por outra pessoa por semanas | Acurácia nas GPUs compartilhadas; energia de algumas épocas na GPU 3, extrapolada para o total (declarar na metodologia) |
| Decisões do orientador atrasam | FieldPlant espera; PlantDoc, PlantVillage e Cassava não dependem delas |
| Disco `/home` cheio | Pesos não são salvos por padrão; conferir `df -h ~` e avisar no Discord |
| Execução falha no meio | `run_all.sh` segue para o próximo modelo; refazer só o que faltou, com o mesmo `--seed` |
