# Estrutura do TCC

Este esqueleto segue o modelo de artigo do IC-UFF (`ModeloTCC_Artigo_CC_Latex`) e a organização dos três TCCs de referência:

- Marina Piragibe (2025), *Classificação de imagens com Redes Neurais sem Peso*;
- Nicole Suet (2025), *Exploração de codificações sensíveis à localidade em modelos de redes neurais sem peso*;
- Maximilian da Costa Jr. (2026), *Avaliação de extratores de características para reconhecimento de íris com multi-index hashing*.

Os três usam a mesma sequência de seções: Introdução → Referencial Teórico → Trabalhos Relacionados (a Nicole não tem essa seção) → Metodologia → Experimentos e Resultados → Conclusão. Todos têm entre 28 e 36 páginas.

## Elementos fixos do modelo

| Elemento | Observação |
|---|---|
| Capa e folha de aprovação | Nome, título, Niterói, ano; banca com orientador e dois membros |
| Ficha catalográfica | Gerada em <https://bibliotecas.uff.br/bee/fichacatalografica> |
| Título em português e em inglês | Logo abaixo, autor e orientador com nota de rodapé (e-mail id.uff) |
| Resumo e Abstract | Parágrafo único com objetivo, método, resultados e conclusão; palavras-chave em seguida |
| "Aprovado em" e "Versão Final em" | Abaixo do abstract |
| Seções numeradas | Em maiúsculas (`1. INTRODUÇÃO`), subseções `2.1.`, `2.1.1.` |
| Citações | ABNT NBR 10520, sistema autor-data: "(SCHWARTZ et al., 2020)" ou "Schwartz et al. (2020)" |
| Tabelas | Legenda **acima**, sem fundos coloridos, sem mais casas decimais do que a precisão permite |
| Figuras | Legenda **abaixo**, com a fonte |
| **Declaração de considerações éticas** | Nova no modelo; os três TCCs de referência não têm. Ver a nota no fim |
| **Declaração de uso de IA generativa** | Nova no modelo; obrigatória. Ver a nota no fim |
| Referências | Só as obras citadas, ordem alfabética, ABNT NBR 6023 |
| Apêndice A (figuras) e Apêndice B (tabelas) | Listas de ilustrações e de tabelas |
| Agradecimentos | Opcional, no fim |

## Esqueleto proposto

Título: *Energy-Accuracy Trade-off Analysis for Plant Leaf Disease Classification*. A versão em português ainda precisa ser definida, por exemplo *Análise do compromisso entre energia e acurácia na classificação de doenças em folhas de plantas*.

### 1. INTRODUÇÃO

Rascunho pronto em [introducao.md](introducao.md). Segue a estrutura da Marina: parágrafos de contexto, problema e lacuna, objetivo, lista numerada de contribuições e um parágrafo final de organização.

### 2. REFERENCIAL TEÓRICO

Coluna "Base": **M** = adaptar o texto e as referências da Marina; **N** = escrever do zero.

| Seção | Conteúdo | Base | Referências principais |
|---|---|---|---|
| 2.1. VISÃO COMPUTACIONAL E CLASSIFICAÇÃO DE IMAGENS | Definição e fluxo (aquisição → pré-processamento → características → classificação), descritores manuais → CNNs, dimensionalidade, treino/validação/teste | M (2.1 + 2.2, sem FV/VLAD/StrideHD) | AGRAWAL et al., 2024; LAAD; MAURYA; SAIYED, 2024; WU et al., 2025; LU, 2007; SORZANO; VARGAS; MONTANO, 2014 |
| 2.2. REDES NEURAIS CONVOLUCIONAIS | Histórico (LeNet → AlexNet), extração de características + classificação | M (2.3) | LECUN et al., 1998; KRIZHEVSKY; SUTSKEVER; HINTON, 2012; GU et al., 2018 |
| 2.2.1. Camadas Convolucionais | Kernel, padding, stride, mapa de características | M | idem |
| 2.2.2. Camada de Agrupamento | Max e average pooling | M | idem |
| 2.2.3. Camada Totalmente Conectada | Classificador final | M | idem |
| 2.2.4. Transferência de Aprendizado | Pesos do ImageNet, troca da última camada, ajuste fino | N | Pesquisar uma referência de *transfer learning* |
| 2.2.5. Arquiteturas Avaliadas | VGG16, ResNet18/50 (Red AI); MobileNetV2/V3, SqueezeNet (Green AI): convolução *depthwise separable*, *inverted residuals*, módulo *fire* | N | SIMONYAN; ZISSERMAN, 2015; HE et al., 2016; SANDLER et al., 2018; HOWARD et al., 2019; IANDOLA et al., 2016 |
| 2.3. REDES NEURAIS SEM PESO | RAMs, discriminadores, binarização, termômetro linear × **distribuído** (o usado aqui), uso de memória, tabelas hash | M (2.4) | ALEKSANDER et al., 2009; BACELLAR et al., 2022; LUDERMIR; OLIVEIRA, 1994; SANTIAGO et al., 2020 |
| 2.4. MODELO WISARD | Tuplas, mapeamento aleatório, treino em uma passada, pontuação, *bleaching* | M (2.5) | ALEKSANDER; THOMAS; BOWDEN, 1984; CARVALHO et al., 2013; CARNEIRO et al., 2019 (A2) |
| 2.5. GREEN AI E CUSTO COMPUTACIONAL | Red AI × Green AI, por que medir energia e emissões, intensidade de carbono, consumo ocioso, fronteira de Pareto | N | SCHWARTZ et al., 2020; STRUBELL; GANESH; McCALLUM, 2019; documentação do CodeCarbon; XIE et al., 2019 |

Da Marina **não** entram FV, VLAD e Stride HD (2.2.1–2.2.3) nem o CIFAR-10.

### 3. TRABALHOS RELACIONADOS

O modelo pede que a seção comece pela **metodologia de busca**: bases consultadas (IEEE Xplore, Google Scholar), termos ("plant disease classification", "lightweight CNN", "Green AI", "WiSARD image") e período. Depois, um parágrafo por trabalho com o propósito, os pontos fortes e as limitações.

| Trabalho | Por que entra |
|---|---|
| MOHANTY; HUGHES; SALATHÉ, 2016 | CNN no PlantVillage com mais de 99%; marco da área, mas só em laboratório |
| SINGH et al., 2020 (PlantDoc) | Mostra a queda de desempenho em imagens de campo |
| MOUPOJOU et al., 2023 (FieldPlant) | Dataset de campo com anotações por folha |
| MWEBAZE et al., 2019 (Cassava) | Desafio com fotos de agricultores |
| DE LELLO et al., 2020 (A1) | WiSARD embarcada em hardware IoT barato |
| PEREIRA; FARIAS; ARAUJO, 2025 | WiSARD × YOLO com CodeCarbon (custo × qualidade) |
| COSTA, 2019 | CNN + WiSARD em imagens reais |
| Um ou dois trabalhos com MobileNet ou modelos leves em doenças de plantas | Para mostrar que já se usa CNN leve, mas sem medir energia; ainda falta pesquisar |

A seção termina dizendo qual lacuna este trabalho cobre: comparar, no mesmo protocolo e com energia medida, CNNs robustas, CNNs leves e WiSARD em imagens de campo.

### 4. METODOLOGIA

Primeiro parágrafo com as etapas, como na Marina: (i) seleção dos dados; (ii) pré-processamento; (iii) modelos; (iv) avaliação de qualidade e de custo.

| Seção | Conteúdo | Fonte no repositório |
|---|---|---|
| 4.1. CONJUNTOS DE DADOS | Os 4 datasets: origem, nº de classes e de imagens, laboratório × campo, figura com exemplos | README, `data/*/stats.json` |
| 4.2. TRATAMENTO DOS DADOS | Divisão 70/15/15 estratificada (PlantDoc com teste oficial), recortes do FieldPlant divididos por foto, filtro de classes com ≥ 30 imagens, remoção de duplicatas, 224 px nas CNNs e 32 px na WiSARD | `scripts/prepare_datasets.py`, `check_datasets.py` |
| 4.3. MODELOS DE CLASSIFICAÇÃO | As 7 CNNs pré-treinadas no ImageNet com ajuste completo; WiSARD com termômetro distribuído de 8 bits, tupla 16, RGB e *bleaching* escolhido na validação | `src/train.py`, `src/train_wnn.py` |
| 4.4. MÉTRICAS DE QUALIDADE | Acurácia, precisão, recall, F1 por classe e F1 macro (com as fórmulas); justificativa do F1 macro pelo desbalanceamento | `docs/resultados-fase1.md` |
| 4.5. MÉTRICAS DE CUSTO | Energia de treino (bruta e líquida), emissões, energia por imagem, latência em GPU e em CPU, tamanho, parâmetros; consumo ocioso | `src/common.py` |
| 4.6. CRITÉRIO DE ESCOLHA (SWEET SPOT) | Fronteira de Pareto e regra da tolerância (2 ou 5 pontos de F1) | `src/analyze.py`, `docs/plano-experimental.md` |

### 5. EXPERIMENTOS E RESULTADOS

| Seção | Conteúdo |
|---|---|
| 5.1. CONFIGURAÇÃO DO AMBIENTE | DGX-1 da UFF, Tesla P100 16 GB, Intel Xeon E5-2698 v4, Docker com PyTorch 2.4.1, CodeCarbon + amostragem NVML a 0,5 s; hiperparâmetros (AdamW, lr 1e-4, batch 32, até 20 épocas, paciência 5); 3 seeds; repositório no GitHub (nota de rodapé) |
| 5.2. RESULTADOS DE QUALIDADE | Tabela de F1 macro ± desvio e acurácia por dataset e modelo (aba Resumo) |
| 5.3. RESULTADOS DE CUSTO | Tabela de energia, tempo, emissões, latência em CPU e GPU e tamanho |
| 5.4. COMPROMISSO ENERGIA × QUALIDADE | Gráficos de Pareto, sweet spot com 2 e 5 pontos, tabela "% do F1 × % da energia" |
| 5.5. DESEMPENHO DA WISARD | Classe majoritária no Cassava, efeito dos 32 px, *bleaching* = 0, comparação com A1 e com a Marina |
| 5.6. DISCUSSÃO | Laboratório × campo, latência em CPU como argumento de campo, modelos dominados, limitações (fase 3 cancelada, CPU como aproximação, CPU e RAM estimadas) |

### 6. CONCLUSÃO

Um parágrafo para cada: retomada do objetivo, principais resultados, limitações, trabalhos futuros (abordagem híbrida CNN + WiSARD, latência em celular, termômetro linear e mais bits, fine-tuning em GPU exclusiva, outras WNNs como DWN e ULEEN).

### Declarações, referências e apêndices

- **Declaração de considerações éticas:** o trabalho não envolve seres humanos nem dados pessoais; usa datasets públicos com licença de pesquisa. Citar o impacto ambiental medido (318 gCO₂eq no total) e o uso responsável da GPU compartilhada.
- **Declaração de uso de IA generativa:** o modelo exige indicar etapa, ferramenta e versão, e finalidade. Declare o uso de assistentes de IA na escrita de código, na análise e na revisão do texto, conforme o que de fato for usado.
- **Referências, Apêndice A (figuras), Apêndice B (tabelas), Agradecimentos.**
- Apêndice C opcional: tabela completa por seed ou os hiperparâmetros.

## Figuras e tabelas

A numeração segue a ordem em que cada item aparece no texto. Os arquivos ficam em `figuras/` e são gerados por `python scripts/make_figures.py`. No LaTeX, a legenda da figura vai **abaixo** dela e a da tabela vai **acima**, sempre com a fonte, e todo item precisa ser citado no texto.

| Nº | Seção | Arquivo | Legenda (rascunho) | Situação |
|---|---|---|---|---|
| Figura 1 | 2.2 | — (terceiros) | Arquitetura geral de uma CNN. Fonte: (AGRAWAL et al., 2024) | A obter, a mesma usada pela Marina |
| Figura 2 | 2.2.5 | `fig_conv_separavel.png` | Convolução comum × separável em profundidade, com o custo de cada uma. Fonte: o autor, a partir de Howard et al. (2017) | Pronta |
| Tabela 1 | 2.2.5 | — | Arquiteturas avaliadas: família, ano, parâmetros, MACs e tamanho. Fonte: o autor | A montar a partir do `summary.csv` |
| Figura 3 | 2.3 | `fig_termometro.png` | Termômetro linear × distribuído (distribuição ilustrativa). Fonte: o autor | Pronta |
| Figura 4 | 2.4 | `fig_wisard.png` | Funcionamento da WiSARD (2 classes, 16 bits, tuplas de 4). Fonte: o autor | Pronta |
| Figura 5 | 2.5.3 | `fig_pareto_exemplo.png` | Dominância, fronteira de Pareto e sweet spot (dados ilustrativos). Fonte: o autor | Pronta |
| Figura 6 | 4.1 | `fig_exemplos_datasets.png` | Exemplos de imagens de cada conjunto de dados (laboratório × campo). Fonte: os datasets citados | A gerar na DGX, onde estão as imagens |
| Tabela 2 | 4.1 | — | Conjuntos de dados: cenário, espécies, classes, imagens e divisão treino/validação/teste | Pronta, em `docs/metodologia.md` |
| Tabela 3 | 5.2 | — | F1 macro ± desvio e acurácia por modelo e conjunto | Pronta, em `docs/experimentos-resultados.md` |
| Tabela 4 | 5.3.1 | — | Energia de treino líquida e tempo de treino por modelo e conjunto | Pronta |
| Tabela 5 | 5.3.2 | — | Parâmetros, MACs, tamanho, latência em GPU e em CPU por modelo | Pronta |
| Figura 7 | 5.3.2 | `fig_f1_energia_inferencia.png` | F1 macro × energia de inferência por imagem. Fonte: o autor | Pronta (pode ir para o Apêndice C) |
| Figura 8 | 5.4 | `fig_f1_energia_treino.png` | F1 macro × energia de treino líquida, com fronteira de Pareto e sweet spot. Fonte: o autor | Pronta |
| Figura 9 | 5.4 | `fig_f1_latencia_cpu.png` | F1 macro × latência em CPU. Fonte: o autor | Pronta |
| Tabela 6 | 5.4 | — | Sweet spot com tolerância de 2 e 5 pontos e menor latência em CPU | Pronta |
| Tabela 7 | 5.4 | — | F1, energia e latência em CPU das CNNs leves em relação ao melhor modelo | Pronta |
