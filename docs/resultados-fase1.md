# Resultados da fase 1: varredura ampla (baseline)

Este documento traz os resultados finais do TCC. A fase 3 (fine-tuning) foi cancelada em 19/11/2026; o motivo está em [plano-experimental.md](plano-experimental.md#fase-3-fine-tuning-rumo-ao-ótimo).

Números gerados por `python src/analyze.py --sweet-cost train_net_energy_kwh` a partir de `results/summary.csv` (execuções com tag `final`). Os valores são médias de 3 seeds. A tabela completa, com o desvio padrão, está em `results/analysis/pareto.csv`.

## Protocolo

- **Hardware:** NVIDIA Tesla P100-SXM2 16 GB (DGX-1 da UFF), GPU 3 exclusiva. Energia da GPU medida por amostragem NVML a cada 0,5 s; CPU e RAM medidas pelo CodeCarbon. Emissões calculadas com a intensidade de carbono do Brasil (~98 gCO₂/kWh).
- **Energia líquida:** energia bruta menos o consumo ocioso (medido por 30 s antes de cada execução) multiplicado pela duração. O ocioso médio foi de **57,1 W** (45,1 W só da GPU).
- **CNNs:**
  - pré-treinadas no ImageNet, com ajuste completo do modelo;
  - imagens de 224 px, AdamW com lr 1e-4, batch 32;
  - até 20 épocas, com parada antecipada pelo F1 macro de validação (paciência 5).
- **WiSARD:**
  - imagens de 32 px, cores RGB;
  - codificação termômetro de 8 bits por quantis;
  - tuplas de 16 bits, com o bleaching escolhido na validação.
- **Divisão dos dados:**
  - 70/15/15 estratificada;
  - o PlantDoc mantém o teste oficial;
  - no FieldPlant, os recortes foram divididos por foto e só entraram as classes com pelo menos 30 imagens (17 classes);
  - imagens duplicadas entre partições foram removidas, mantendo a cópia do teste.
- **Total:** 96 execuções (4 datasets × 8 modelos × 3 seeds). Somaram **16,3 h** de treino, **3,24 kWh** e **318 gCO₂eq**.

## Modelos

| Família | Modelos |
|---|---|
| Red AI (CNN robusta) | VGG16, ResNet50, ResNet18 |
| Green AI (CNN leve) | MobileNetV2, MobileNetV3-Large, MobileNetV3-Small, SqueezeNet 1.1 |
| WNN (sem pesos) | WiSARD (n=16, termômetro 8 bits, RGB, 32 px) |

## Resultados por dataset

Colunas:
- **F1:** F1 macro no teste.
- **E. líq.:** energia de treino líquida, em kWh.
- **E. bruta:** energia de treino bruta, em kWh.
- **Tempo:** tempo de treino, em s.
- **J/img:** energia de inferência por imagem na GPU.
- **CPU:** latência em CPU por imagem, em ms.
- **GPU:** latência na GPU com batch 1, em ms.
- **MB:** tamanho do modelo.

### PlantVillage (fotos de laboratório, 15 classes)

| Modelo | Família | F1 | E. líq. | E. bruta | Tempo | J/img | CPU | GPU | MB |
|---|---|---|---|---|---|---|---|---|---|
| VGG16 | red | **0,996** | 0,1428 | 0,1822 | 2491 | 0,706 | 400,5 | 4,60 | 512,4 |
| ResNet50 | red | 0,995 | 0,0712 | 0,0941 | 1338 | 0,397 | 122,9 | 6,61 | 90,1 |
| ResNet18 | red | 0,992 | 0,0209 | 0,0279 | 413 | 0,139 | 58,7 | 2,85 | 42,7 |
| MobileNetV3-L | green | 0,992 | 0,0176 | 0,0245 | 452 | 0,109 | 16,6 | 7,10 | 16,3 |
| MobileNetV2 | green | 0,991 | 0,0217 | 0,0307 | 545 | 0,133 | 19,7 | 6,45 | 8,8 |
| **MobileNetV3-S** ★ | green | 0,990 | **0,0081** | 0,0124 | 265 | 0,057 | 9,0 | 6,94 | 6,0 |
| SqueezeNet 1.1 | green | 0,972 | 0,0140 | 0,0191 | 343 | 0,083 | 20,3 | 2,58 | 2,8 |
| WiSARD | wnn | 0,535 | 0,00002 | 0,0001 | 8 | 0,028 | 5,0 | 2,55 | 105,0 |

### PlantDoc (fotos de campo, 27 classes)

| Modelo | Família | F1 | E. líq. | E. bruta | Tempo | J/img | CPU | GPU | MB |
|---|---|---|---|---|---|---|---|---|---|
| ResNet50 | red | **0,654** | 0,0092 | 0,0127 | 207 | 1,029 | 123,3 | 7,74 | 90,2 |
| **MobileNetV2** ★ | green | 0,638 | **0,0045** | 0,0072 | 177 | 0,676 | 19,0 | 5,80 | 8,8 |
| MobileNetV3-L | green | 0,622 | 0,0041 | 0,0070 | 184 | 0,660 | 16,6 | 6,90 | 16,4 |
| ResNet18 | red | 0,612 | 0,0036 | 0,0061 | 152 | 0,681 | 57,9 | 2,85 | 42,8 |
| VGG16 | red | 0,594 | 0,0199 | 0,0258 | 381 | 1,253 | 415,9 | 4,57 | 512,6 |
| MobileNetV3-S | green | 0,534 | 0,0025 | 0,0052 | 180 | 0,578 | 8,2 | 5,72 | 6,0 |
| SqueezeNet 1.1 | green | 0,495 | 0,0029 | 0,0055 | 178 | 0,632 | 20,2 | 2,37 | 2,8 |
| WiSARD | wnn | 0,080 | 0,00004 | 0,0002 | 8 | 0,294 | 6,6 | 4,49 | 30,4 |

### FieldPlant (recortes de campo, 17 classes com ≥ 30 imagens)

| Modelo | Família | F1 | E. líq. | E. bruta | Tempo | J/img | CPU | GPU | MB |
|---|---|---|---|---|---|---|---|---|---|
| **ResNet50** ★ | red | **0,863** | 0,0392 | 0,0576 | 1092 | 1,041 | 123,3 | 7,65 | 90,1 |
| ResNet18 | red | 0,839 | 0,0162 | 0,0320 | 943 | 0,882 | 58,1 | 2,57 | 42,7 |
| MobileNetV2 | green | 0,837 | 0,0208 | 0,0396 | 1147 | 0,852 | 19,6 | 6,42 | 8,8 |
| MobileNetV3-L | green | 0,826 | 0,0137 | 0,0279 | 863 | 0,824 | 16,2 | 6,85 | 16,3 |
| MobileNetV3-S | green | 0,806 | 0,0103 | 0,0262 | 951 | 0,778 | 8,3 | 5,77 | 6,0 |
| VGG16 | red | 0,795 | 0,0559 | 0,0725 | 1080 | 1,349 | 413,3 | 4,58 | 512,4 |
| SqueezeNet 1.1 | green | 0,758 | 0,0164 | 0,0336 | 1154 | 0,821 | 20,4 | 2,62 | 2,8 |
| WiSARD | wnn | 0,125 | 0,0004 | 0,0013 | 66 | 0,673 | 5,8 | 3,57 | 72,4 |

### Cassava (fotos de campo, 5 classes)

| Modelo | Família | F1 | E. líq. | E. bruta | Tempo | J/img | CPU | GPU | MB |
|---|---|---|---|---|---|---|---|---|---|
| VGG16 | red | **0,767** | 0,1186 | 0,1507 | 2044 | 0,727 | 403,1 | 4,58 | 512,3 |
| **ResNet50** ★ | red | 0,758 | 0,0448 | 0,0587 | 822 | 0,424 | 124,5 | 7,07 | 90,0 |
| MobileNetV2 | green | 0,730 | 0,0196 | 0,0273 | 482 | 0,173 | 19,6 | 6,38 | 8,7 |
| MobileNetV3-L | green | 0,729 | 0,0149 | 0,0206 | 381 | 0,166 | 16,2 | 6,82 | 16,2 |
| ResNet18 | red | 0,721 | 0,0258 | 0,0342 | 506 | 0,195 | 56,8 | 2,53 | 42,7 |
| MobileNetV3-S | green | 0,703 | 0,0079 | 0,0125 | 285 | 0,121 | 8,7 | 6,51 | 5,9 |
| SqueezeNet 1.1 | green | 0,698 | 0,0166 | 0,0232 | 442 | 0,153 | 20,1 | 2,59 | 2,8 |
| WiSARD | wnn | 0,161 | 0,00007 | 0,0003 | 13 | 0,058 | 2,2 | 1,08 | 115,3 |

★ = sweet spot: entre os modelos com F1 até 2 pontos abaixo do melhor, o de menor energia de treino líquida.

## Sweet spot

| Dataset | Tolerância de 2 pontos | Tolerância de 5 pontos |
|---|---|---|
| PlantVillage | MobileNetV3-S | MobileNetV3-S |
| PlantDoc | MobileNetV2 | ResNet18 |
| FieldPlant | ResNet50 | MobileNetV3-L |
| Cassava | ResNet50 | MobileNetV3-L |

### Melhor CNN leve × melhor Red AI (energia de treino líquida)

| Dataset | Modelo leve | % do F1 do melhor | % da energia do melhor |
|---|---|---|---|
| PlantVillage | MobileNetV3-S | 99,4% | 5,7% |
| PlantDoc | MobileNetV2 | 97,6% | 48,9% |
| FieldPlant | MobileNetV2 | 97,0% | 53,0% |
| FieldPlant | MobileNetV3-L | 95,8% | 34,9% |
| Cassava | MobileNetV2 | 95,2% | 16,5% |
| Cassava | MobileNetV3-L | 95,1% | 12,5% |

## Conclusões

1. **Em fotos de laboratório, a Red AI não compensa.** No PlantVillage, todos os modelos ficam acima de 0,97 de F1. A MobileNetV3-S fica a 0,6 ponto do VGG16 gastando 5,7% da energia de treino.
2. **Em fotos de campo, a qualidade cai e a diferença entre modelos aparece.** O F1 cai para 0,65–0,86. As MobileNets chegam a 95–98% do melhor modelo com 12–53% da energia. Com tolerância de 2 pontos, o sweet spot ainda é a ResNet50 no FieldPlant e no Cassava. Com 5 pontos, passa a ser a MobileNetV3-L. A tolerância depende do uso: quanto um diagnóstico errado custa ao agricultor.
3. **Modelos dominados** (outro modelo é ao mesmo tempo mais barato e melhor):
   - O **VGG16** é dominado no PlantDoc e no FieldPlant. É sempre o mais caro: 1,4–2,6× a energia líquida da ResNet50, 512 MB de tamanho e ~400 ms em CPU.
   - A **SqueezeNet** é dominada pela MobileNetV3-S nos 4 datasets. O tamanho é pequeno (2,8 MB), mas o F1 fica abaixo.
4. **A vantagem das MobileNets aparece na CPU, não na GPU.**
   - Na GPU com batch 1, elas não são mais rápidas (5,7–7,1 ms) do que a ResNet18 e a SqueezeNet (~2,5 ms), porque as convoluções depthwise aproveitam mal a GPU.
   - Em CPU, o cenário de um celular ou PC barato, a MobileNetV3-S leva **~8–9 ms por imagem**, contra **~400 ms do VGG16**: cerca de 46× mais rápida. O tamanho é de 6 MB contra 512 MB.
   - Ela também tem a menor energia de inferência por imagem entre as CNNs em todos os datasets.
5. **A WiSARD é o limite inferior de custo, mas não é viável sem ajuste.**
   - Treina em segundos, gastando 0,1–2% da energia das CNNs.
   - O F1 é baixo: 0,54 no PlantVillage e 0,08–0,16 em campo.
   - O bleaching escolhido foi 0 no PlantVillage, no PlantDoc e no FieldPlant: com tuplas de 16 bits, as RAMs memorizam os padrões de treino em vez de generalizar. No Cassava foi 256: o modelo só conta endereços muito frequentes e passa a prever quase sempre a classe majoritária.
   - O modelo ficou grande (30–115 MB) por armazenar as RAMs como chaves int64 esparsas.

### Recomendação para o cenário-alvo (pequeno e médio agricultor)

- **MobileNetV3-Large** como padrão: com tolerância de 5 pontos, é o sweet spot em 2 dos 3 datasets de campo. Roda em CPU em ~16 ms e tem 16 MB.
- **MobileNetV3-Small** para aparelhos mais limitados: ~8 ms em CPU e 6 MB, perdendo 6–12 pontos de F1 em campo.
- **Treinar continua barato com qualquer CNN leve:** entre 0,003 e 0,04 kWh por modelo na P100, ou seja, menos de 4 gCO₂eq.

## Gráficos

Os gráficos ficam em `results/analysis/<dataset>_<custo>.png` e mostram a fronteira de Pareto e o sweet spot. Os mais relevantes para o texto:

- `<dataset>_train_net_energy_kwh.png`: qualidade × energia de treino líquida;
- `<dataset>_cpu_latency_ms.png`: qualidade × latência em CPU (o cenário de campo);
- `<dataset>_test_energy_per_image_j.png`: qualidade × energia de inferência.

Em pontos muito próximos, os rótulos podem se sobrepor.

## Pendências (com o orientador)

- Tolerância do sweet spot: 2 ou 5 pontos.
- Energia bruta ou líquida para o sweet spot (recomendação: líquida, por isolar o custo do modelo do custo da máquina parada).
- FieldPlant: manter só as classes com ≥ 30 imagens e/ou usar como teste de laboratório → campo.
- Fase 4: avaliação laboratório → campo, com mapeamento de classes entre datasets.
