# 4. METODOLOGIA

A metodologia deste trabalho busca comparar, sob um mesmo protocolo, a qualidade e o custo computacional de modelos de alto custo (*Red AI*), de baixo custo (*Green AI*) e de uma rede neural sem peso, na classificação de doenças em folhas de plantas. O processo foi dividido em quatro etapas:

1. seleção e organização de quatro conjuntos de dados públicos, um de laboratório e três de campo;
2. tratamento dos dados, com a divisão em treino, validação e teste e o pré-processamento específico de cada família de modelos;
3. treinamento dos modelos de classificação: sete CNNs pré-treinadas e a WiSARD, cada um repetido com três sementes aleatórias;
4. avaliação dos modelos por métricas de qualidade e de custo, e análise do compromisso entre elas por meio da fronteira de Pareto.

## 4.1. CONJUNTOS DE DADOS

Foram usados quatro conjuntos de dados públicos de imagens de folhas saudáveis e doentes. Eles foram escolhidos para cobrir dois cenários: o **de laboratório**, com fotos padronizadas, e o **de campo**, com fotos tiradas em condições reais de cultivo. O segundo é o que interessa ao produtor rural. A Tabela 2 resume os conjuntos, e a Figura 6 mostra exemplos de cada um.

**PlantVillage** (HUGHES; SALATHÉ, 2015). É o conjunto de referência mais usado na área. Suas fotos foram tiradas em laboratório: uma folha destacada da planta sobre fundo uniforme, com iluminação controlada. Foi usado o subconjunto com 15 classes de pimentão, batata e tomate, sendo 12 de doenças e 3 de folhas saudáveis.

**PlantDoc** (SINGH et al., 2020). Reúne imagens obtidas na internet de 13 espécies, em 27 classes, sendo 17 de doenças e 10 de folhas saudáveis. As fotos têm fundos variados, várias folhas por imagem, iluminação e resolução heterogêneas. O conjunto foi criado justamente para avaliar modelos fora do laboratório e tem uma divisão oficial de teste, que foi mantida.

**FieldPlant** (MOUPOJOU et al., 2023). Contém 5.156 fotos tiradas em plantações de mandioca, milho e tomate em Camarões, com cada folha anotada por uma caixa delimitadora (*bounding box*) e uma classe. Como este trabalho trata de classificação, cada folha anotada foi recortada como uma imagem independente (Seção 4.2).

**Cassava Leaf Disease** (MWEBAZE et al., 2019). Fotos de folhas de mandioca tiradas por agricultores com celulares em plantações de Uganda, divulgadas em uma competição do Kaggle. São quatro doenças e folhas saudáveis. As classes são desbalanceadas: cerca de 61% das imagens são de mosaico da mandioca.

> **Tabela 2** · pronta (legenda acima da tabela)
>
> *Tabela 2 – Conjuntos de dados utilizados, após o tratamento descrito na Seção 4.2. Fonte: o autor.*

| Conjunto | Cenário | Espécies | Classes | Imagens | Treino | Validação | Teste |
|---|---|---|---|---|---|---|---|
| PlantVillage | Laboratório | 3 | 15 | 20.624 | 14.436 | 3.094 | 3.094 |
| PlantDoc | Campo (internet) | 13 | 27 | 2.540 | 1.958 | 346 | 236 (oficial) |
| FieldPlant | Campo (plantações) | 3 | 17 | 8.443 recortes | 5.911 | 1.251 | 1.281 |
| Cassava | Campo (agricultores) | 1 | 5 | 21.397 | 14.977 | 3.210 | 3.210 |

> **Figura 6** · arquivo: `figuras/fig_exemplos_datasets.png` (a gerar na DGX)
>
> *Figura 6 – Exemplos de imagens de cada conjunto de dados: PlantVillage (laboratório), PlantDoc, FieldPlant e Cassava (campo). Fonte: Hughes e Salathé (2015), Singh et al. (2020), Moupojou et al. (2023) e Mwebaze et al. (2019).*

## 4.2. TRATAMENTO DOS DADOS

**Organização.** Todos os conjuntos foram convertidos para o mesmo formato, com uma pasta por classe e nomes de classe padronizados (por exemplo, `tomato_late_blight`). Assim, os mesmos scripts de treino e avaliação servem a todos os modelos.

**Recorte das folhas do FieldPlant.** Cada caixa delimitadora foi recortada com uma margem de 5% em cada lado, para preservar a borda da folha. Recortes com lado menor que 32 pixels foram descartados. Para evitar vazamento de informação, a divisão foi feita **por foto, e não por recorte**: todas as folhas de uma mesma foto ficam no mesmo conjunto. Ela foi estratificada pela classe predominante de cada foto, na proporção 70/15/15. Dos 8.577 recortes obtidos, em 27 classes, foram mantidas apenas as **17 classes com pelo menos 30 imagens**. As demais tinham de 1 a 29 exemplos, número insuficiente para treinar e avaliar com confiabilidade.

**Remoção de duplicatas.** Foi verificado, por *hash* MD5 do conteúdo, se havia imagens idênticas em conjuntos diferentes. Elas apareceram no PlantVillage (14 cópias) e no PlantDoc (12 cópias). Uma imagem repetida no treino e no teste infla artificialmente a qualidade medida. Por isso, manteve-se uma única cópia de cada imagem, preferindo a do conjunto de teste, para não alterar o teste oficial do PlantDoc.

**Divisão em treino, validação e teste.** O PlantVillage e o Cassava não têm divisão oficial. Eles foram divididos de forma **estratificada por classe** em 70% para treino, 15% para validação e 15% para teste. No PlantDoc, o teste oficial foi mantido, e 15% do treino oficial foram separados para validação. O FieldPlant usou a divisão por foto descrita acima.

A divisão aleatória usa a mesma semente do treinamento. Nas três repetições de cada experimento, portanto, a partição do PlantVillage e do Cassava (e a validação do PlantDoc) muda de uma semente para outra. Para uma mesma semente, porém, ela é **idêntica para todos os modelos**. Assim, a comparação entre modelos é sempre feita sobre as mesmas imagens, e a variação entre as sementes reflete tanto a aleatoriedade do treino quanto a da partição dos dados.

**Pré-processamento das CNNs.** As imagens foram redimensionadas para 224 × 224 pixels, o tamanho usado no pré-treinamento no ImageNet, e normalizadas com a média e o desvio padrão desse conjunto.

No **treino**, foi aplicado aumento de dados (*data augmentation*):
- recorte aleatório redimensionado, mantendo de 70% a 100% da área;
- espelhamento horizontal e vertical;
- pequenas variações de brilho, contraste e saturação (±20%).

Na **validação e no teste**, as imagens foram apenas redimensionadas e recortadas no centro, sem nenhum aumento.

**Pré-processamento da WiSARD.** As imagens foram redimensionadas para 32 × 32 pixels, mantendo os três canais RGB, e binarizadas com o termômetro distribuído de 8 bits (Seção 2.3). Os limiares de cada canal foram calculados **apenas com o conjunto de treino**, a partir de uma amostra de até 2 milhões de pixels, e reutilizados na validação e no teste. Cada imagem resulta em 32 × 32 × 3 × 8 = 24.576 bits de entrada. A resolução reduzida segue a prática da literatura de redes sem peso para imagens (MAGALHÃES, 2025) e mantém o número de bits e o consumo de memória viáveis.

## 4.3. MODELOS DE CLASSIFICAÇÃO

**CNNs.** Foram avaliadas sete arquiteturas convolucionais, agrupadas em duas famílias (Seção 2.2.5):

| Família | Arquiteturas |
|---|---|
| *Red AI* (robustas) | VGG16, ResNet50, ResNet18 |
| *Green AI* (leves) | MobileNetV2, MobileNetV3-Large, MobileNetV3-Small, SqueezeNet 1.1 |

Todas foram carregadas com os pesos pré-treinados no ImageNet, disponíveis na biblioteca torchvision. A última camada de classificação foi substituída por uma nova, com um neurônio por classe do conjunto de dados, e toda a rede foi ajustada (*fine-tuning* completo). Para que a comparação fosse justa, **todas as CNNs foram treinadas com os mesmos hiperparâmetros**, sem ajuste individual:

| Hiperparâmetro | Valor |
|---|---|
| Otimizador | AdamW |
| Taxa de aprendizado inicial | 1 × 10⁻⁴, com decaimento por cosseno |
| Decaimento de pesos | 1 × 10⁻⁴ |
| Tamanho do lote | 32 |
| Função de perda | Entropia cruzada |
| Épocas | Até 20 |

O treinamento usou **parada antecipada** (*early stopping*): ao final de cada época, o modelo foi avaliado na validação. O treino era interrompido após 5 épocas sem melhora do F1 macro de validação, e os pesos da melhor época eram restaurados para o teste. Além de evitar o sobreajuste, a parada antecipada reduz o custo dos modelos que convergem rápido. Isso é relevante numa comparação de custo.

**WiSARD.** Foi usada uma implementação própria da WiSARD em PyTorch, executada na mesma GPU das CNNs. Assim, o hardware e a medição de custo são os mesmos para todos os modelos. Para economizar memória, as RAMs foram implementadas de forma esparsa: cada uma armazena apenas os endereços vistos no treino, cada endereço com um contador de acessos (SANTIAGO et al., 2020).

A configuração adotada foi:
- tuplas de 16 bits, o que resulta em 1.536 RAMs por discriminador;
- mapeamento pseudoaleatório dos bits de entrada, definido pela semente.

O treino foi feito em uma única passagem sobre o conjunto de treino. O *bleaching* foi escolhido no conjunto de validação, pelo maior F1 macro, entre limiares fixos (0, 1, 2, 3, 4, 6, 8, 12, …) e a variante dinâmica, que aumenta o limiar até desfazer o empate.

**Repetições.** Cada combinação de modelo e conjunto de dados foi executada **três vezes**, com as sementes 1, 2 e 3. São 4 conjuntos × 8 modelos × 3 sementes = **96 execuções**. Os resultados são apresentados como a média das três execuções, e a variabilidade é indicada pelo desvio padrão.

## 4.4. MÉTRICAS DE QUALIDADE

As métricas de qualidade foram calculadas no conjunto de teste, que não participa de nenhuma decisão de treino. Para cada classe *c*, considera-se:
- **verdadeiros positivos (VP):** imagens da classe *c* classificadas como *c*;
- **falsos positivos (FP):** imagens de outras classes classificadas como *c*;
- **falsos negativos (FN):** imagens da classe *c* classificadas como outra classe.

A partir delas:

- **Acurácia:** fração de imagens classificadas corretamente, sobre todo o conjunto de teste:

  Acurácia = (nº de acertos) / (nº total de imagens)

- **Precisão** da classe *c*: das imagens que o modelo atribuiu a *c*, quantas eram de fato *c*:

  Precisão_c = VP / (VP + FP)

- **Revocação** (*recall*) da classe *c*: das imagens que eram de *c*, quantas o modelo encontrou:

  Revocação_c = VP / (VP + FN)

- **F1** da classe *c*: média harmônica entre precisão e revocação. Só é alto quando as duas são altas:

  F1_c = 2 × (Precisão_c × Revocação_c) / (Precisão_c + Revocação_c)

- **F1 macro:** média aritmética simples do F1 de todas as *K* classes:

  F1_macro = (1/K) × Σ F1_c

O **F1 macro é a métrica principal de qualidade** deste trabalho. Os conjuntos de campo são desbalanceados, e o F1 macro dá o mesmo peso a todas as classes. Com isso, um modelo que acerta apenas as classes mais frequentes é penalizado, ainda que tenha acurácia alta. Esse é justamente o tipo de erro mais prejudicial ao produtor, pois uma doença rara não seria reconhecida. A acurácia também é relatada, por ser a métrica mais usada na literatura.

## 4.5. MÉTRICAS DE CUSTO

O custo foi avaliado sob duas perspectivas (Seção 2.5.1):

- o **custo de treinamento**, pago por quem desenvolve o modelo;
- o **custo de inferência**, pago a cada uso.

**Energia e emissões.** A energia de cada fase (treinamento e teste) foi medida em quilowatts-hora (kWh), somando três componentes:

- **GPU:** potência instantânea lida pela interface NVML (NVIDIA, 2024) a cada 0,5 segundo, integrada no tempo pela regra do trapézio. Esse procedimento foi necessário porque, na GPU utilizada, o contador de energia acumulada da NVML não está disponível, e a biblioteca CodeCarbon registra consumo zero para a GPU (Seção 5.1).
- **CPU e memória RAM:** estimadas pelo CodeCarbon (COURTY et al., 2024) no modo de rastreamento por processo.
- **Emissões de CO₂ equivalente:** a energia total multiplicada pela intensidade de carbono da matriz elétrica brasileira fornecida pelo CodeCarbon, de aproximadamente 98 g CO₂eq/kWh.

**Energia líquida.** Antes de cada execução, a potência da máquina sem carga foi medida por 30 segundos. A energia líquida desconta da energia total o consumo ocioso no mesmo intervalo (Seção 2.5.2):

*E_líquida = E_total − P_ociosa × Δt*

Ela isola o custo atribuível ao modelo, e não à máquina ligada, e é a **métrica principal de custo de treinamento**. A energia total (bruta) também é registrada, por representar o custo real pago na conta de energia. A medição do consumo ocioso serviu ainda como **controle de qualidade**: uma P100 sem carga consome de 31 a 45 W, e um valor ocioso muito acima disso indica que outro processo estava usando a GPU. Execuções nessa situação são descartadas.

**Custo de inferência.** Foram medidas quatro grandezas:

- **Energia por imagem (J):** o conjunto de teste inteiro foi classificado repetidamente por pelo menos 30 segundos, para que houvesse leituras de potência suficientes. A energia foi então normalizada por passada e por imagem.
- **Latência em GPU (ms):** tempo médio para classificar uma imagem por vez (lote de tamanho 1), após 10 execuções de aquecimento, calculado sobre 100 execuções.
- **Latência em CPU (ms):** o mesmo procedimento, com o modelo copiado para a CPU e restrito a **um único núcleo**, usando 3 execuções de aquecimento e 20 cronometradas. Essa medida aproxima o uso em um dispositivo sem GPU, como um celular ou um computador simples, que é o cenário do produtor rural. Nas CNNs, o tempo cronometrado é só a passagem pela rede. Na WiSARD, inclui a binarização da imagem.
- **Tamanho do modelo (MB):** tamanho do arquivo com os parâmetros do modelo treinado. Na WiSARD, é o tamanho das RAMs armazenadas.

**Medidas intrínsecas.** Também foram registrados:
- o número de **parâmetros** de cada CNN;
- o número de **MACs** (multiplicações-acumulações) por imagem, obtido com a biblioteca thop.

Essas medidas independem do hardware. Na WiSARD, que não tem pesos, registra-se o número de posições de memória ocupadas, e os MACs não se aplicam.

## 4.6. CRITÉRIO DE ESCOLHA DO SWEET SPOT

Para cada conjunto de dados, os modelos foram comparados no plano qualidade × custo, com o F1 macro médio no eixo vertical e a energia de treino líquida média no eixo horizontal. Foram identificados:

- os modelos **dominados**: existe outro modelo com F1 macro maior ou igual e custo menor ou igual;
- a **fronteira de Pareto**: o conjunto dos modelos não dominados (Seção 2.5.3).

A escolha de um único modelo, o *sweet spot*, segue o critério:

1. identifica-se o maior F1 macro obtido no conjunto de dados;
2. selecionam-se os modelos com F1 macro de até **2 pontos percentuais** abaixo desse valor;
3. entre eles, escolhe-se o de **menor energia de treino líquida**.

A tolerância de 2 pontos representa a perda de qualidade considerada aceitável em troca de economia. Como esse valor depende da aplicação, a análise também é repetida com uma tolerância de **5 pontos**, para verificar a sensibilidade da escolha. A mesma análise é feita com a latência em CPU e a energia de inferência no lugar da energia de treino, o que permite avaliar o modelo mais adequado para o uso em campo.

---

## Referências novas desta seção

**[conferir]** = escrita de memória; verifique no original antes de usar.

- COURTY, B. et al. *mlco2/codecarbon*. Zenodo, 2024. **[conferir versão e DOI]**
- HUGHES, D. P.; SALATHÉ, M. An open access repository of images on plant health to enable the development of mobile disease diagnostics. arXiv:1511.08060, 2015. **[conferir]**
- MAGALHÃES, M. S. R. P. *Classificação de imagens com Redes Neurais sem Peso*. Trabalho de Conclusão de Curso (Bacharelado em Ciência da Computação) — Universidade Federal Fluminense, Niterói, 2025.
- MOUPOJOU, E. et al. FieldPlant: a dataset of field plant images for plant disease detection and classification with deep learning. *IEEE Access*, v. 11, p. 35398–35410, 2023. **[conferir]**
- MWEBAZE, E. et al. iCassava 2019 fine-grained visual categorization challenge. arXiv:1908.02900, 2019. **[conferir]**
- NVIDIA. *NVML API Reference Guide*. 2024. Disponível em: <https://docs.nvidia.com/deploy/nvml-api/>. **[conferir]**
- SANTIAGO, L. et al. Weightless neural networks as memory segmented bloom filters. *Neurocomputing*, v. 416, p. 292–304, 2020.
- SINGH, D. et al. PlantDoc: a dataset for visual plant disease detection. In: ACM INDIA JOINT INTERNATIONAL CONFERENCE ON DATA SCIENCE AND MANAGEMENT OF DATA (CoDS-COMAD), 2020. p. 249–253. **[conferir]**
