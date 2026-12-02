# 5. EXPERIMENTOS E RESULTADOS

Esta seção descreve o ambiente experimental e apresenta os resultados das 96 execuções. A ordem é a seguinte: primeiro a qualidade dos modelos, depois o custo de treinamento e de inferência e, por fim, o compromisso entre os dois, com a escolha do *sweet spot* em cada conjunto de dados. A WiSARD é analisada separadamente, e a seção termina com a discussão dos resultados e das limitações do estudo.

Todos os valores são médias das três execuções (sementes 1, 2 e 3), com o desvio padrão indicado por ±. Os resultados por execução estão no repositório do trabalho.

## 5.1. CONFIGURAÇÃO DO AMBIENTE

Os experimentos foram executados no servidor NVIDIA DGX-1 do Instituto de Computação da UFF. A configuração utilizada foi:

- **GPU:** uma NVIDIA Tesla P100-SXM2 de 16 GB (arquitetura Pascal, 3.584 núcleos CUDA), em regime exclusivo, reservada pela escala de uso do laboratório;
- **CPU:** dois processadores Intel Xeon E5-2698 v4 (2,2 GHz, 20 núcleos cada);
- **Memória RAM:** 512 GB.

O código foi executado em um contêiner Docker com:
- Python, PyTorch 2.4.1 e torchvision (CUDA 11.8 e cuDNN 9), sobre o *driver* NVIDIA 465.19.01;
- scikit-learn, para as métricas de qualidade;
- thop, para a contagem de MACs;
- CodeCarbon, para a medição de energia de CPU e RAM. **[conferir versões de Python e CodeCarbon]**

Os modelos CNN vêm da biblioteca torchvision, e a WiSARD foi implementada pelo autor em PyTorch. O código, os scripts de preparação dos dados e os resultados de cada execução estão disponíveis no repositório público do trabalho.¹

> ¹ Nota de rodapé: ⟨link do repositório no GitHub⟩ **[preencher]**

**Ajuste na medição de energia da GPU.** Nas GPUs Pascal, como a P100, o contador de energia acumulada da NVML não está disponível. Por isso, o CodeCarbon registrou consumo zero para a GPU. Para contornar a limitação, a potência da GPU foi amostrada diretamente pela NVML a cada 0,5 segundo e integrada no tempo (Seção 4.5). Antes dos experimentos, as leituras foram conferidas com a ferramenta `nvidia-smi` e coincidiram.

**Controle da ocupação da GPU.** A potência ociosa medida antes de cada execução teve média de **57,1 W** no total e de **45,1 W** só na GPU, variando de 41,4 a 49,4 W. Esses valores são compatíveis com uma P100 sem carga, o que confirma que nenhuma das 96 execuções foi afetada por outro processo na GPU.

**Visão geral.** As 96 execuções somaram:

| | Treino | Energia de treino | Emissões |
|---|---|---|---|
| Total | **16,3 h** | **3,24 kWh** | **318 g CO₂eq** |
| CNNs robustas (VGG16, ResNet50, ResNet18) | 9,6 h | 2,26 kWh (70%) | |
| CNNs leves (MobileNets e SqueezeNet) | 6,7 h | 0,97 kWh (30%) | |
| WiSARD | 5 min | 0,006 kWh (0,2%) | |

## 5.2. RESULTADOS DE QUALIDADE

A Tabela 3 apresenta o F1 macro e a acurácia no conjunto de teste.

> **Tabela 3** · legenda acima da tabela
>
> *Tabela 3 – F1 macro (média ± desvio padrão entre três execuções) e acurácia no conjunto de teste. Em negrito, o melhor F1 macro de cada conjunto. Fonte: o autor.*

| Modelo | PlantVillage F1 | Acurácia | PlantDoc F1 | Acurácia | FieldPlant F1 | Acurácia | Cassava F1 | Acurácia |
|---|---|---|---|---|---|---|---|---|
| VGG16 | **0,996 ± 0,001** | 0,996 | 0,594 ± 0,005 | 0,596 | 0,795 ± 0,057 | 0,893 | **0,767 ± 0,013** | 0,871 |
| ResNet50 | 0,995 ± 0,002 | 0,996 | **0,654 ± 0,014** | 0,661 | **0,863 ± 0,008** | 0,928 | 0,758 ± 0,006 | 0,863 |
| ResNet18 | 0,992 ± 0,004 | 0,992 | 0,612 ± 0,014 | 0,620 | 0,839 ± 0,006 | 0,913 | 0,721 ± 0,016 | 0,842 |
| MobileNetV2 | 0,991 ± 0,006 | 0,990 | 0,638 ± 0,012 | 0,650 | 0,837 ± 0,009 | 0,912 | 0,730 ± 0,013 | 0,848 |
| MobileNetV3-L | 0,992 ± 0,005 | 0,992 | 0,622 ± 0,002 | 0,633 | 0,826 ± 0,024 | 0,905 | 0,729 ± 0,014 | 0,848 |
| MobileNetV3-S | 0,990 ± 0,002 | 0,990 | 0,534 ± 0,012 | 0,544 | 0,806 ± 0,051 | 0,891 | 0,703 ± 0,017 | 0,832 |
| SqueezeNet 1.1 | 0,972 ± 0,006 | 0,974 | 0,495 ± 0,025 | 0,503 | 0,758 ± 0,009 | 0,868 | 0,698 ± 0,013 | 0,833 |
| WiSARD | 0,535 ± 0,013 | 0,659 | 0,080 ± 0,004 | 0,129 | 0,125 ± 0,001 | 0,531 | 0,161 ± 0,003 | 0,604 |

**Laboratório × campo.** No PlantVillage, todas as CNNs superam 0,97 de F1 macro, e as seis melhores ficam a menos de 0,6 ponto umas das outras. Com fotos padronizadas, o problema está praticamente resolvido por qualquer CNN pré-treinada, e a escolha do modelo quase não afeta a qualidade. Nos conjuntos de campo, o F1 macro cai para 0,65–0,86 no melhor modelo, e a diferença entre as arquiteturas passa a ser relevante. O PlantDoc foi o mais difícil: tem poucas imagens por classe (cerca de 70 no treino), 27 classes visualmente parecidas e fotos muito heterogêneas.

**Red AI × Green AI.** O melhor resultado em cada conjunto veio de uma CNN robusta: VGG16 no PlantVillage e no Cassava, ResNet50 no PlantDoc e no FieldPlant. A vantagem, porém, é pequena. A melhor CNN leve fica a:

- 0,4 ponto no PlantVillage (MobileNetV3-L);
- 1,6 ponto no PlantDoc (MobileNetV2);
- 2,6 pontos no FieldPlant (MobileNetV2);
- 3,7 pontos no Cassava (MobileNetV2).

O tamanho do modelo também não garante qualidade. O VGG16, o maior de todos, ficou entre os piores no PlantDoc (0,594) e no FieldPlant (0,795), abaixo da MobileNetV2 e da MobileNetV3-Large nesses dois conjuntos.

**Estabilidade.** Na maioria dos casos, o desvio padrão entre as sementes ficou abaixo de 0,025. As exceções foram o VGG16 (±0,057) e a MobileNetV3-Small (±0,051) no FieldPlant, cujos resultados variaram bastante de uma execução para outra. Para esses dois modelos, a média é menos representativa.

**Acurácia × F1 macro.** Nos conjuntos desbalanceados, a acurácia é sistematicamente maior que o F1 macro: de 7 a 11 pontos no FieldPlant e de 10 a 13 pontos no Cassava, para as CNNs. Isso indica que os erros se concentram nas classes menos frequentes, o que justifica o uso do F1 macro como métrica principal.

## 5.3. RESULTADOS DE CUSTO

### 5.3.1. Custo de treinamento

> **Tabela 4** · legenda acima da tabela
>
> *Tabela 4 – Energia de treino líquida (kWh) e tempo de treino (min) por modelo e conjunto de dados (média de três execuções). Fonte: o autor.*

| Modelo | PlantVillage kWh | min | PlantDoc kWh | min | FieldPlant kWh | min | Cassava kWh | min |
|---|---|---|---|---|---|---|---|---|
| VGG16 | 0,1428 | 41,5 | 0,0199 | 6,4 | 0,0559 | 18,0 | 0,1186 | 34,1 |
| ResNet50 | 0,0712 | 22,3 | 0,0092 | 3,4 | 0,0392 | 18,2 | 0,0447 | 13,7 |
| ResNet18 | 0,0209 | 6,9 | 0,0036 | 2,5 | 0,0162 | 15,7 | 0,0258 | 8,4 |
| MobileNetV2 | 0,0217 | 9,1 | 0,0045 | 3,0 | 0,0208 | 19,1 | 0,0196 | 8,0 |
| MobileNetV3-L | 0,0176 | 7,5 | 0,0041 | 3,1 | 0,0137 | 14,4 | 0,0149 | 6,3 |
| MobileNetV3-S | 0,0081 | 4,4 | 0,0025 | 3,0 | 0,0103 | 15,9 | 0,0079 | 4,8 |
| SqueezeNet 1.1 | 0,0140 | 5,7 | 0,0029 | 3,0 | 0,0164 | 19,2 | 0,0166 | 7,4 |
| WiSARD | 0,00002 | 0,1 | 0,00004 | 0,1 | 0,0004 | 1,1 | 0,00007 | 0,2 |

Nos conjuntos maiores, PlantVillage e Cassava, o custo acompanha o tamanho do modelo:

- o VGG16 consumiu de 15 a 18 vezes mais energia que a MobileNetV3-Small;
- a ResNet50 consumiu de 2 a 4 vezes mais que a MobileNetV2 e a MobileNetV3-Large.

O VGG16 foi o modelo mais caro em todos os conjuntos.

**Energia, e não tempo, como medida de custo.** No PlantDoc e no FieldPlant, o tempo de treino foi parecido entre as CNNs (cerca de 3 minutos no PlantDoc, exceto o VGG16, e de 14 a 19 minutos no FieldPlant), mas a energia não. No FieldPlant, por exemplo, a potência média da GPU durante o treino foi de 198 W no VGG16 e de apenas 56 W na MobileNetV3-Small. Nesses conjuntos, de imagens pequenas ou em pouca quantidade, o gargalo do treino é a leitura e a preparação das imagens na CPU, e não o cálculo na GPU. Os modelos leves deixam a GPU ociosa parte do tempo e, por isso, consomem menos energia no mesmo intervalo. Esse resultado mostra que **o tempo de treino não é uma medida confiável de custo**, e reforça a escolha da energia medida como métrica principal.

**Parada antecipada.** O número médio de épocas executadas variou de 10 a 20, e vários modelos pararam antes do limite. Isso reduziu o custo sem prejudicar a qualidade, porque os pesos restaurados são sempre os da melhor época na validação.

### 5.3.2. Custo de inferência

As medidas de inferência dependem pouco do conjunto de dados, já que a arquitetura é a mesma e muda apenas a última camada. A Tabela 5 apresenta as médias por modelo.

> **Tabela 5** · legenda acima da tabela
>
> *Tabela 5 – Parâmetros, MACs por imagem, tamanho do modelo e latência por imagem (lote 1) em GPU e em CPU com um núcleo (média dos quatro conjuntos). Fonte: o autor.*

| Modelo | Parâmetros (milhões) | MACs (bilhões) | Tamanho (MB) | Latência GPU (ms) | Latência CPU (ms) |
|---|---|---|---|---|---|
| VGG16 | 134,3 | 15,47 | 512,4 | 4,6 | 408 |
| ResNet50 | 23,5 | 4,13 | 90,1 | 7,3 | 123 |
| ResNet18 | 11,2 | 1,82 | 42,7 | 2,7 | 58 |
| MobileNetV2 | 2,2 | 0,33 | 8,8 | 6,3 | 19,5 |
| MobileNetV3-L | 4,2 | 0,23 | 16,3 | 6,9 | 16,4 |
| MobileNetV3-S | 1,5 | 0,06 | 6,0 | 6,2 | 8,6 |
| SqueezeNet 1.1 | 0,7 | 0,26 | 2,8 | 2,5 | 20,2 |
| WiSARD | — ² | — | 30–115 | 1,1–4,5 | 2,2–6,6 |

> ² A WiSARD não tem pesos. Ela ocupou de 2,6 a 10,1 milhões de posições de memória, conforme o conjunto de dados.

**Em CPU,** cenário que aproxima o uso em um dispositivo sem GPU, a diferença entre os modelos é grande e acompanha o número de MACs. A MobileNetV3-Small classificou uma imagem em **8,6 ms**, contra **408 ms do VGG16**: cerca de **47 vezes mais rápida**, com um modelo 85 vezes menor. A MobileNetV3-Large, com 16,4 ms, foi 7,5 vezes mais rápida que a ResNet50.

**Em GPU,** a situação se inverte. As MobileNets (6,2–6,9 ms) foram **mais lentas** que o VGG16 (4,6 ms), a ResNet18 (2,7 ms) e a SqueezeNet (2,5 ms). Com uma imagem por vez, o tempo na GPU é dominado pelo número de camadas executadas em sequência, e não pelo número de operações. As convoluções separáveis em profundidade das MobileNets fazem poucas operações por camada e aproveitam mal o paralelismo da GPU (Seção 2.2.5). Portanto, **a vantagem das CNNs leves aparece no hardware do produtor (CPU), e não no do laboratório (GPU)**.

**Energia por imagem.** A energia de inferência por imagem na GPU (Figura 7) também favoreceu as CNNs leves. A MobileNetV3-Small teve a menor energia por imagem entre as CNNs em todos os conjuntos.

> **Figura 7** · arquivo: `figuras/fig_f1_energia_inferencia.png` (pode ir para o Apêndice C, se faltar espaço)
>
> ![Figura 7](../figuras/fig_f1_energia_inferencia.png)
>
> *Figura 7 – F1 macro no teste × energia de inferência por imagem na GPU, por conjunto de dados. Fonte: o autor.*

## 5.4. COMPROMISSO ENTRE QUALIDADE E CUSTO

As Figuras 8 e 9 mostram o F1 macro de cada modelo em função da energia de treino líquida e da latência em CPU, respectivamente. Em cada painel, estão destacados a fronteira de Pareto, a faixa de tolerância de 2 pontos e o modelo de menor custo dentro dela.

> **Figura 8** · arquivo: `figuras/fig_f1_energia_treino.png`
>
> ![Figura 8](../figuras/fig_f1_energia_treino.png)
>
> *Figura 8 – F1 macro no teste × energia de treino líquida, por conjunto de dados. A linha tracejada é a fronteira de Pareto; a faixa sombreada indica F1 até 2 pontos abaixo do melhor; o círculo marca o sweet spot. As barras verticais indicam o desvio padrão entre as sementes. A WiSARD está fora da escala e seus valores constam na nota da figura. Fonte: o autor.*

> **Figura 9** · arquivo: `figuras/fig_f1_latencia_cpu.png`
>
> ![Figura 9](../figuras/fig_f1_latencia_cpu.png)
>
> *Figura 9 – F1 macro no teste × latência em CPU por imagem, por conjunto de dados. O círculo marca o modelo de menor latência com F1 até 2 pontos abaixo do melhor. Fonte: o autor.*

**Modelos dominados.** Alguns modelos não deveriam ser escolhidos em nenhuma situação, porque outro é ao mesmo tempo melhor e mais barato em energia de treino:

- **SqueezeNet**, dominada pela MobileNetV3-Small nos quatro conjuntos: apesar de ser o menor modelo em megabytes, teve F1 inferior e gastou mais energia;
- **VGG16**, dominado no PlantDoc e no FieldPlant;
- **ResNet18**, dominada pela MobileNetV2 no Cassava;
- **MobileNetV2**, dominada pela MobileNetV3-Large no PlantVillage e pela ResNet18 no FieldPlant.

**Sweet spot.** A Tabela 6 resume a escolha para as duas tolerâncias.

> **Tabela 6** · legenda acima da tabela
>
> *Tabela 6 – Sweet spot (menor energia de treino líquida com F1 macro até 2 ou 5 pontos abaixo do melhor) e modelo de menor latência em CPU nas mesmas condições. Fonte: o autor.*

| Conjunto | Melhor F1 | Sweet spot, tolerância de 2 pontos | Sweet spot, tolerância de 5 pontos | Menor latência em CPU, tolerância de 5 pontos |
|---|---|---|---|---|
| PlantVillage | VGG16 (0,996) | MobileNetV3-S | MobileNetV3-S | MobileNetV3-S |
| PlantDoc | ResNet50 (0,654) | MobileNetV2 | ResNet18 | MobileNetV3-L |
| FieldPlant | ResNet50 (0,863) | ResNet50 | MobileNetV3-L | MobileNetV3-L |
| Cassava | VGG16 (0,767) | ResNet50 | MobileNetV3-L | MobileNetV3-L |

Com tolerância de 2 pontos, o *sweet spot* foi uma CNN leve no PlantVillage e no PlantDoc, e a ResNet50 no FieldPlant e no Cassava. Nesses dois conjuntos, nenhuma CNN leve chegou a 2 pontos do melhor. Com tolerância de 5 pontos, a escolha passa para uma CNN leve em três dos quatro conjuntos, e a **MobileNetV3-Large** aparece como a opção mais equilibrada nos conjuntos de campo, sobretudo quando o critério é a latência em CPU.

A Tabela 7 quantifica a troca entre a melhor CNN leve e o melhor modelo de cada conjunto.

> **Tabela 7** · legenda acima da tabela
>
> *Tabela 7 – Qualidade e energia de treino das CNNs leves em relação ao melhor modelo do conjunto (100%). Fonte: o autor.*

| Conjunto | CNN leve | F1 relativo | Energia de treino relativa | Latência em CPU relativa |
|---|---|---|---|---|
| PlantVillage | MobileNetV3-S | 99,4% | 5,7% | 2,3% |
| PlantDoc | MobileNetV2 | 97,6% | 48,9% | 15,4% |
| FieldPlant | MobileNetV2 | 97,0% | 53,0% | 15,9% |
| FieldPlant | MobileNetV3-L | 95,8% | 34,9% | 13,2% |
| Cassava | MobileNetV2 | 95,2% | 16,5% | 4,9% |
| Cassava | MobileNetV3-L | 95,1% | 12,5% | 4,0% |

Em síntese, as CNNs leves mantiveram de **95% a 99%** da qualidade do melhor modelo. Para isso, gastaram de **6% a 53%** da energia de treino e de **2% a 16%** do tempo de inferência em CPU.

## 5.5. DESEMPENHO DA WISARD

A WiSARD teve o menor custo de todos os modelos. Seu treino levou de 8 segundos a pouco mais de 1 minuto, com energia líquida de 0,2% a 4% da CNN mais barata, e a latência em CPU ficou entre 2 e 7 ms. A qualidade, porém, ficou muito abaixo das CNNs:

- 0,535 de F1 macro no PlantVillage;
- de 0,08 a 0,16 nos conjuntos de campo.

**Classe majoritária no Cassava.** No Cassava, a WiSARD teve acurácia de 0,604 e F1 macro de apenas 0,161. Como cerca de 61% das imagens desse conjunto pertencem a uma única classe (mosaico da mandioca), o modelo praticamente aprendeu a prever sempre essa classe. Esse caso ilustra bem por que a acurácia sozinha é enganosa em conjuntos desbalanceados.

**Bleaching.** O limiar de *bleaching* escolhido na validação foi:
- **0** no PlantVillage, no PlantDoc e no FieldPlant: o modelo considera qualquer endereço visto ao menos uma vez. Com tuplas de 16 bits, cada RAM tem 65.536 endereços possíveis, e a rede tende a memorizar os padrões do treino em vez de generalizar;
- **256** no Cassava: com tantas imagens da classe majoritária, apenas os endereços mais frequentes são considerados, o que reforça a tendência a prever essa classe.

**Causas prováveis.** Três fatores explicam o desempenho:
1. **Resolução de 32 × 32 pixels:** as lesões, que muitas vezes ocupam poucos pixels na imagem original, praticamente desaparecem;
2. **Comparação posição a posição:** a WiSARD compara os bits em posições fixas da imagem. Em fotos de campo, a mesma lesão aparece em posições, escalas e fundos diferentes, e o modelo não tem a invariância a deslocamentos que as convoluções dão às CNNs (Seções 2.2.1 e 2.3);
3. **Configuração única:** foi testada uma única configuração de hiperparâmetros (tupla, número de bits, resolução).

Esses resultados são coerentes com os de Magalhães (2025): com a WiSARD aplicada diretamente aos pixels do CIFAR-10, a melhor acurácia foi de 44%, enquanto a abordagem híbrida, com características extraídas por uma CNN, chegou a 89,6%.

**Tamanho.** O tamanho da WiSARD (30–115 MB) foi maior que o das CNNs leves. Isso decorre da implementação: cada endereço visto é armazenado como uma chave de 64 bits com um contador. Portanto, nesta forma, a WiSARD tem treino e inferência muito baratos, mas não é compacta para armazenamento. Isso contrasta com a viabilidade em hardware embarcado mostrada por De Lello et al. (2020) para sinais elétricos, cujos padrões são muito mais simples que imagens de campo.

## 5.6. DISCUSSÃO

**Para que serve um modelo maior?** Nos dados de laboratório, a resposta é clara: não compensa. A MobileNetV3-Small atingiu 99,4% do F1 do VGG16 com 5,7% da energia de treino e 2% do tempo de inferência em CPU. Nos dados de campo, os modelos robustos ainda trazem algum ganho de qualidade, de 1,6 a 3,7 pontos de F1 sobre a melhor CNN leve. Esse ganho custa de 2 a 8 vezes mais energia de treino e de 6 a 25 vezes mais tempo de inferência em CPU. Se essa troca vale a pena depende da aplicação. Para uma ferramenta de apoio ao diagnóstico no campo, em que a decisão final pode ser confirmada por um técnico, uma perda de poucos pontos tende a ser aceitável diante da possibilidade de rodar o modelo em um celular comum.

**Onde está o custo.** Os resultados mostram que a escolha de um modelo "verde" depende de onde ele será executado. Na GPU do laboratório, as MobileNets não foram mais rápidas que as CNNs robustas por imagem. Na CPU, que representa o dispositivo do produtor, elas foram até 47 vezes mais rápidas. Uma avaliação feita apenas em GPU levaria à conclusão equivocada de que a arquitetura pouco importa para o custo de uso.

**Relação com a Green AI.** Na comparação entre a melhor CNN robusta e a melhor CNN leve de cada conjunto, a diferença de qualidade foi pequena perto da diferença de custo, que chega a uma ordem de grandeza. Esse padrão é o que Schwartz et al. (2020) apontam como motivação da *Green AI*: o custo extra de modelos maiores raramente se traduz em ganho proporcional de qualidade. Por essa razão, eficiência e qualidade devem ser relatadas em conjunto.

**Limitações.**
1. **Hiperparâmetros fixos.** Todas as CNNs usaram os mesmos hiperparâmetros, sem ajuste individual. Uma busca de hiperparâmetros (resolução de entrada, taxa de aprendizado, congelamento de camadas) chegou a ser iniciada, mas foi interrompida: a GPU reservada passou a ser compartilhada com outro usuário, e o consumo ocioso medido (94–178 W) mostrou que a energia dessas execuções não era confiável. Os resultados dessa busca foram descartados.
2. **Latência em CPU como aproximação.** A latência em CPU foi medida em um núcleo de um processador de servidor, e não em um celular. Os valores absolutos em um dispositivo móvel tendem a ser maiores, mas a ordem entre os modelos e as razões entre eles devem se manter.
3. **Energia de CPU e RAM estimada.** As parcelas de CPU e RAM foram estimadas pelo CodeCarbon, e não medidas por sensores. Elas representaram de 9% a 44% da energia de treino (mediana de 20%), com maior peso nos modelos leves, que ocupam menos a GPU. A parcela da GPU, que é medida, domina nos modelos robustos (85% a 87% em média).
4. **Hardware antigo.** Os valores absolutos de energia e tempo são específicos da P100. A comparação relativa entre modelos é o resultado mais transferível.
5. **Conjuntos de dados.** O PlantDoc tem um conjunto de teste pequeno, com 236 imagens. No FieldPlant, foram mantidas apenas as classes com pelo menos 30 imagens.
6. **Uma configuração de WiSARD.** A WiSARD foi avaliada em uma única configuração, aplicada diretamente aos pixels.

---

## Referências novas desta seção

- DE LELLO, G. C.; CALDEIRA, J. F.; AREDES, M.; FRANÇA, F. M. G.; LIMA, P. M. V. Weightless neural networks applied to nonintrusive load monitoring. In: IEEE INTERNATIONAL PARALLEL AND DISTRIBUTED PROCESSING SYMPOSIUM WORKSHOPS (IPDPSW), 2020. DOI: 10.1109/IPDPSW50202.2020.00143.
- MAGALHÃES, M. S. R. P. *Classificação de imagens com Redes Neurais sem Peso*. Trabalho de Conclusão de Curso (Bacharelado em Ciência da Computação) — Universidade Federal Fluminense, Niterói, 2025.
- SCHWARTZ, R.; DODGE, J.; SMITH, N. A.; ETZIONI, O. Green AI. *Communications of the ACM*, v. 63, n. 12, p. 54–63, 2020. **[conferir]**
