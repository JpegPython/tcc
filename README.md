# Energy-Accuracy Trade-off Analysis for Plant Leaf Disease Classification

> Trabalho de Conclusão de Curso (TCC)

**Palavras-chave:** Green AI · WNN · CNN · Image Classification · Deep Learning · Computer Vision

---

## Resumo

Este trabalho usa os indicadores e hiperparâmetros de diversos modelos de redes neurais, de dois paradigmas diferentes (**Red AI** vs **Green AI**), para fazer uma avaliação qualitativa e quantitativa. O foco principal está no **custo computacional/energético**, na **acurácia** e em outras métricas relevantes.

O projeto vai treinar e ajustar modelos de classificação de imagens em duas frentes:

- **Red AI**: modelos mais robustos e caros, que buscam a maior acurácia possível sem se preocupar com o custo.
- **Green AI**: modelos mais baratos e sustentáveis, que tratam a eficiência como uma métrica de primeira classe.

O objetivo é encontrar o **"sweet spot"** entre esses dois paradigmas opostos da Inteligência Artificial, propor alternativas e medir até onde se chega com menos poder computacional.

Os dados são imagens de folhas de plantas **saudáveis e doentes**, fotografadas em diferentes ambientes (**em campo / in loco** e **em laboratório**).

## Motivação

Uma das principais motivações é **democratizar o acesso a modelos de Inteligência Artificial** para quem hoje não tem acesso a eles:

- o **pequeno e médio produtor rural brasileiro**;
- a **universidade brasileira**, que muitas vezes não tem infraestrutura para treinar modelos estado da arte.

Assim, esta análise pode trazer contribuições tanto para a academia quanto para a sociedade civil brasileira.

### Objetivos específicos

1. Identificar como cada dataset se comporta em cada rede, tendo em vista um problema real da pequena e média agricultura no Brasil.
2. Comparar as redes (**WNN × CNN**) quanto à qualidade (acurácia e demais métricas), ao tempo de treino e inferência e, principalmente, ao **consumo energético**.
3. Diminuir a dependência da academia em relação a modelos estado da arte, que são difíceis e caros de treinar.
4. Mostrar que existe um modelo **barato e viável de colocar em uso**, capaz de rodar no hardware que o pequeno e médio produtor já tem ou consegue comprar.

## Cenário-alvo: quem vai usar o modelo

O objetivo final não é o modelo mais preciso possível, mas o **melhor modelo que cabe na realidade do campo**:

| Restrição no campo | O que isso exige do modelo |
|---|---|
| Sem GPU: celular Android de entrada, notebook antigo, Raspberry Pi | Inferência rápida **em CPU**, com poucos núcleos |
| Internet fraca ou inexistente na lavoura | Rodar **offline**, no próprio aparelho |
| Download por conexão ruim, pouco armazenamento | **Modelo pequeno** (poucos MB) |
| Aparelho com pouca memória | **Pouca RAM** na inferência |
| Fotos tiradas no campo, não em laboratório | **Generalizar de laboratório para campo** |
| Pragas e doenças regionais que o dataset não cobre | Poder **retreinar ou atualizar sem GPU** (ponto forte da WiSARD, que treina numa única passada) |

Por isso há **dois ambientes de medição**, com papéis diferentes:

- **DGX-1 da UFF (laboratório):** treina todos os modelos em condições controladas e mede o **custo de treino** (tempo, energia, CO₂). Esse é o custo da universidade ou do desenvolvedor, pago uma vez.
- **Hardware barato (campo):** mede o **custo de uso**, pago a cada diagnóstico pelo agricultor. É o que decide se a solução é viável: latência em CPU, RAM, tamanho do modelo e energia por diagnóstico.

## Metodologia (proposta)

```mermaid
flowchart LR
    D[Datasets<br/>lab + campo] --> P[Pré-processamento<br/>e split]
    P --> R[Red AI<br/>CNNs robustas]
    P --> G[Green AI<br/>CNNs leves / WNN]
    R --> T[Treino na DGX-1<br/>custo de treino]
    G --> T
    T --> C[Inferência em CPU barata<br/>custo de uso no campo]
    T --> Q[Qualidade<br/>acurácia, F1, lab → campo]
    C --> A[Fronteira custo × qualidade<br/>sweet spot]
    Q --> A
```

### Métricas a coletar

| Categoria | Métricas |
|---|---|
| Qualidade | Acurácia, precisão, recall, F1-score, matriz de confusão |
| Generalização | Treinar em laboratório (PlantVillage) e testar em campo (PlantDoc/FieldPlant) |
| **Custo de uso (campo)** | Latência por imagem em CPU (1–4 threads), RAM máxima, tamanho do modelo em MB, energia por diagnóstico |
| Custo de treino (DGX) | Tempo, energia (kWh) e CO₂eq via [CodeCarbon](https://github.com/mlco2/codecarbon); nº de parâmetros e MACs |
| Acessibilidade do treino | Se o modelo pode ser treinado ou ajustado sem GPU (notebook comum, Colab gratuito) e em quanto tempo |

### Técnicas "baratas" a avaliar

- **Transfer learning com backbone congelado** (`--freeze-backbone`): treina só a última camada, o que é viável até em CPU.
- **Quantização INT8** e exportação para **ONNX / TFLite**: reduz o tamanho do modelo cerca de 4× e acelera em CPU e celular.
- **Resolução menor** (ex.: 128px em vez de 224px): verificar quanto se perde de acurácia.
- **WiSARD**: treino e inferência só com operações de memória, sem ponto flutuante.

O "sweet spot" é o modelo na **fronteira de Pareto**: aquele em que nenhum outro é ao mesmo tempo mais barato de usar e mais preciso.

## Modelos

### CNNs (baseline / Red AI → leves)

| Modelo | Perfil |
|---|---|
| **VGG** | Pesado, muitos parâmetros (Red AI) |
| **ResNet** | Profundo, robusto (Red AI) |
| **MobileNet** | Leve, pensado para dispositivos móveis (Green AI) |
| **SqueezeNet** | Muito compacto (Green AI) |

### Green AI / WNN

- **Weightless Neural Networks (WNN)**, ou redes neurais sem pesos: em vez de pesos sinápticos ajustados por *backpropagation*, os neurônios são **memórias RAM** endereçadas por tuplas de bits da entrada binarizada. O treino é feito em **uma única passada** (escrita nas RAMs) e a inferência se resume a consultas em tabela. Isso torna as WNNs candidatas naturais à Green AI: treino muito barato, sem GPU obrigatória e com hardware simples.
  - Modelo de referência: **WiSARD** (Wilkie, Stonham & Aleksander), com variantes como *bleaching* e ClusWiSARD.
  - Etapa-chave: a **binarização** das imagens (limiar, termômetro etc.) tem impacto direto na acurácia.
- *Weight Agnostic Neural Networks (WANN)*: conceito diferente (redes cuja arquitetura resolve a tarefa com pesos compartilhados aleatórios). Fica como leitura complementar: [Google Research](https://research.google/blog/exploring-weight-agnostic-neural-networks/)

## Datasets

| Dataset | Ambiente | Link |
|---|---|---|
| PlantVillage (PlantDisease) | Laboratório | [kaggle.com/datasets/emmarex/plantdisease](https://www.kaggle.com/datasets/emmarex/plantdisease) |
| PlantDoc | Campo | [kaggle.com/datasets/abdulhasibuddin/plant-doc-dataset](https://www.kaggle.com/datasets/abdulhasibuddin/plant-doc-dataset) |
| FieldPlant | Campo | [kaggle.com/datasets/bloox2/fieldplant](https://www.kaggle.com/datasets/bloox2/fieldplant) |
| Cassava Leaf Disease | Campo | [kaggle.com/code/ihelon/cassava-leaf-disease-exploratory-data-analysis](https://www.kaggle.com/code/ihelon/cassava-leaf-disease-exploratory-data-analysis) |

## Referências base

- **A1**: DE LELLO, G. C.; CALDEIRA, J. F.; AREDES, M.; FRANÇA, F. M. G.; LIMA, P. M. V. *Weightless Neural Networks Applied to Nonintrusive Load Monitoring*. IEEE IPDPSW, 2020. DOI 10.1109/IPDPSW50202.2020.00143. <https://ieeexplore.ieee.org/abstract/document/9150325>
- **A2**: CARNEIRO, H. C. C.; PEDREIRA, C. E.; FRANÇA, F. M. G.; LIMA, P. M. V. *The Exact VC Dimension of the WiSARD n-Tuple Classifier*. Neural Computation, v. 31, n. 1, p. 176–207, 2019. DOI 10.1162/neco_a_01149. <https://ieeexplore.ieee.org/document/8850525>
- Schwartz, R. et al. *Green AI* (2019), artigo que cunhou os termos Red AI / Green AI.
- Aleksander, I.; Thomas, W.; Bowden, P. *WISARD: a radical step forward in image recognition* (1984), origem da WiSARD.
- Gaier, A.; Ha, D. *Weight Agnostic Neural Networks* (2019), leitura complementar.

## Anotações / próximos passos

- [ ] Revisão bibliográfica: survey/review de Machine Learning aplicado ao agro
- [ ] Avaliar LSTM / BiLSTM como alternativa ou complemento
- [x] Integrar o **CodeCarbon** (Python) ao pipeline de treino para medir energia e emissões
- [x] Definir o hardware de treino: GPU exclusiva do DGX-1 para as execuções finais (ver [docs/dgx.md](docs/dgx.md))
- [ ] Definir o **hardware de campo** de referência (ex.: celular Android de entrada, Raspberry Pi, notebook antigo) e o que for possível testar de verdade
- [ ] Script de benchmark de **inferência em CPU** (latência, RAM, tamanho, energia por diagnóstico)
- [ ] Quantização INT8 + exportação ONNX/TFLite
- [x] Script da **WiSARD** (`src/train_wnn.py`)
- [ ] Definir protocolo de treino (épocas, *early stopping*, *transfer learning* vs. do zero)
- [ ] Levantar o preço dos dispositivos-alvo para estimar o custo total para o produtor (R$)

## Infraestrutura

Os experimentos serão executados no **NVIDIA DGX-1 da UFF**, em containers Docker. Hoje ele tem 4 GPUs ativas (das 8 originais do DGX-1): Tesla P100 SXM2 (arquitetura Pascal, 3.584 núcleos CUDA e 16 GB HBM2 com ~720 GB/s por GPU). O passo a passo de acesso, uso das GPUs e transferência de arquivos está em [docs/dgx.md](docs/dgx.md).

## Plano experimental

Vários modelos, fortes e fracos, são treinados em GPU sob o mesmo protocolo. Depois vem a análise da fronteira custo × qualidade e o fine-tuning dos candidatos até o sweet spot. Fases, critério de ótimo e regras em [docs/plano-experimental.md](docs/plano-experimental.md).

```bash
python src/analyze.py --tag final
```

Esse comando gera `results/analysis/`: gráficos qualidade × custo com a fronteira de Pareto e o sweet spot, mais o `pareto.csv`.

## Como rodar os experimentos

O treino das CNNs está em [src/train.py](src/train.py). O CodeCarbon mede separadamente a fase de **treino** e a de **inferência (teste)**.

```bash
pip install -r requirements.txt
```

```bash
python src/train.py --data-dir data/plantvillage --model mobilenet_v3_small
```

Para rodar todos os modelos em sequência (dentro do container na DGX):

```bash
bash scripts/run_all.sh data/plantvillage --epochs 30
```

**Formato dos dados:** o layout é de pastas por classe, `data/<dataset>/<classe>/*.jpg`, dividido automaticamente em 70/15/15 estratificado. Também funciona com `data/<dataset>/{train,val,test}/<classe>/*.jpg`; o que faltar é separado do `train`.

### Preparar os datasets

Rode na DGX, na raiz do projeto. É preciso um token do Kaggle em `~/.kaggle/kaggle.json`, e o Cassava exige aceitar as regras da competição no site (instruções no topo do script de download).

```bash
bash scripts/download_datasets.sh
```

```bash
python scripts/prepare_datasets.py all
```

| Dataset | Bruto (`raw/`) | Preparado (`data/`) |
|---|---|---|
| PlantVillage | pastas por classe, aninhadas | `data/plantvillage/<classe>/`, divisão 70/15/15 no treino |
| PlantDoc | `train/`, `test/` | mantém a divisão oficial; a validação sai do `train` |
| Cassava | `train_images/` + `train.csv` | `data/cassava/<classe>/`, com nomes vindos do `label_num_to_disease_map.json` |
| FieldPlant | fotos + *bounding boxes* (COCO, YOLO ou VOC, detectado sozinho) | **cada folha anotada é recortada** (margem de 5%, descarta lado < 32px). Mantém a divisão do dataset ou divide **por foto** |

- **Nomes de classe normalizados:** `Tomato___Late_blight` vira `tomato_late_blight`, para os nomes baterem entre treino e teste.
- **Imagens ligadas por hard link:** não ocupam espaço extra. Os recortes do FieldPlant são arquivos novos.
- **Relatório:** cada dataset ganha um `stats.json` com a contagem por classe e split. O script também avisa de classes ausentes num split ou com menos de 20 imagens.

**Opções úteis:**

| Flag | Efeito |
|---|---|
| `--model` | `vgg16`, `resnet50`, `resnet18`, `mobilenet_v2`, `mobilenet_v3_large`, `mobilenet_v3_small`, `squeezenet1_1` |
| `--no-pretrained` | treina do zero (sem pesos da ImageNet) |
| `--freeze-backbone` | treina só a última camada (bem mais barato) |
| `--epochs`, `--patience` | nº máximo de épocas e *early stopping* pelo F1 de validação |
| `--country` | país da matriz elétrica para o CO₂ (padrão `BRA`) |
| `--tag` | `debug` (padrão) ou `final`. Só execuções `final`, em GPU exclusiva da DGX, entram na análise |
| `--gpu-mem-fraction` | limita a memória de GPU (ex.: `0.35` nas GPUs compartilhadas 0–2) |
| `--save-model` | guarda os pesos treinados. Por padrão, **não** guarda: o tamanho é medido e o arquivo apagado, porque o disco da DGX é compartilhado e está cheio |
| `--idle-seconds` | mede o consumo parado por N s antes do treino (padrão 30; `0` desliga), para calcular a energia **líquida** |
| `--min-test-seconds` | repete a inferência até somar N s (padrão 30), com leitura de potência a cada 1 s, para a energia por imagem ser confiável |

**Saídas** em `results/<run_id>/`:

| Arquivo | Conteúdo |
|---|---|
| `config.json` | hiperparâmetros, GPU, tamanho dos conjuntos |
| `metrics.json` | acurácia, precisão, recall, F1 (macro/weighted), parâmetros, MACs, tamanho em MB, latência, consumo ocioso, tempo/energia/CO₂ de treino e teste (brutos e líquidos) |
| `history.csv` | loss/acurácia por época |
| `confusion_matrix.csv` | matriz de confusão do teste |
| `emissions.csv` | log bruto do CodeCarbon |
| `best.pt` | pesos do melhor modelo |

Cada execução também acrescenta uma linha em **`results/summary.csv`**, a tabela consolidada para a análise comparativa Red AI × Green AI.

A parte comum (dados, medição com CodeCarbon, métricas e registro) está em [src/common.py](src/common.py) e é usada pelos dois scripts de treino. Por isso CNNs e WNN são medidas exatamente do mesmo jeito.

### WiSARD (WNN)

O script [src/train_wnn.py](src/train_wnn.py) é uma implementação própria, vetorizada em PyTorch, que roda em **GPU** (ou CPU). Os dados e as saídas têm o mesmo formato do `train.py`, e cada execução também entra no `summary.csv`.

```bash
python src/train_wnn.py --data-dir data/plantvillage --tag final
```

| Flag | Padrão | Efeito |
|---|---|---|
| `--img-size` | 32 | lado da imagem redimensionada. O nº de bits cresce com o quadrado |
| `--color` | `rgb` | `rgb`, `hsv` ou `gray`. A cor é importante para doenças: amarelamento, manchas |
| `--therm-bits` | 8 | bits do termômetro por canal: quanto mais bits, maior a resolução de intensidade |
| `--therm-kind` | `distributive` | limiares nos quantis do treino (`distributive`) ou igualmente espaçados (`linear`) |
| `--tuple-size` | 16 | bits de endereço por RAM (n). Maior n = mais discriminativo, mas generaliza menos |
| `--bleaching` | `auto` | `auto` escolhe o limiar na validação, entre valores fixos e o `dynamic` |

**Como funciona o treino:** carregar e binarizar as imagens, escrever nas RAMs numa única passada e escolher o *bleaching* na validação. Tudo isso é medido pelo CodeCarbon como fase de treino, de forma equivalente às épocas das CNNs.

**Equivalências no `summary.csv`:** `params_total` = posições de memória ocupadas nas RAMs; `macs` = vazio, porque a WiSARD não faz multiplicações.

**Validação da implementação:** 95–96% de acurácia no conjunto de dígitos do scikit-learn, compatível com a literatura.

## Estrutura do repositório

```
TCC/
├── README.md
├── requirements.txt
├── data/              # datasets (não versionados)
├── notebooks/         # EDA e análise dos resultados
├── src/
│   ├── common.py      # dados, CodeCarbon, métricas, summary.csv (compartilhado)
│   ├── train.py       # treino/avaliação das CNNs
│   ├── train_wnn.py   # treino/avaliação da WiSARD (WNN), em GPU ou CPU
│   └── analyze.py     # fronteira de Pareto custo × qualidade e sweet spot
├── raw/               # downloads brutos do Kaggle (não versionados)
├── Dockerfile         # imagem do projeto para a DGX (P100 / CUDA 11.8)
├── scripts/
│   ├── dgx.sh                # atalho para docker run (GPU, usuário, volumes)
│   ├── download_datasets.sh  # baixa os 4 datasets do Kaggle
│   ├── prepare_datasets.py   # converte para pastas por classe
│   └── run_all.sh            # roda as 7 CNNs + WiSARD em sequência
├── results/           # saídas de cada execução + summary.csv
└── docs/
    └── dgx.md         # acesso e uso da DGX
```
