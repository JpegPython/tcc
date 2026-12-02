# 2. REFERENCIAL TEÓRICO

Esta seção apresenta os fundamentos teóricos do trabalho. Ela cobre a visão computacional e a classificação de imagens, as redes neurais convolucionais e as arquiteturas avaliadas, as redes neurais sem peso e o modelo WiSARD, e os conceitos de *Green AI* e de medição de custo computacional usados na análise.

## 2.1. VISÃO COMPUTACIONAL E CLASSIFICAÇÃO DE IMAGENS

A Visão Computacional é a área da Inteligência Artificial que estuda técnicas para extrair informação de imagens e vídeos e, a partir dela, tomar decisões ou gerar descrições do conteúdo visual (AGRAWAL et al., 2024). Suas aplicações vão do reconhecimento facial e da condução autônoma ao diagnóstico por imagem e, no contexto deste trabalho, à identificação de doenças em plantas (WU et al., 2025).

Um sistema de visão computacional costuma seguir quatro etapas:

1. aquisição das imagens;
2. pré-processamento, como redimensionamento, normalização e filtragem;
3. extração de características, isto é, a obtenção de uma representação numérica do conteúdo relevante;
4. reconhecimento ou classificação, a partir dessa representação.

Uma das tarefas centrais da área é a **classificação de imagens**: atribuir a cada imagem de entrada um rótulo, ou classe, dentre um conjunto predefinido (LU, 2007). Neste trabalho, as classes são combinações de espécie de planta e condição da folha, como "tomate, requeima" ou "milho, saudável".

Durante muito tempo, a extração de características dependeu de técnicas projetadas manualmente: detecção de bordas, limiarização e descritores locais como SIFT, HOG e SURF. Essas abordagens funcionam bem em cenários controlados, mas têm dificuldade de generalizar quando as imagens variam muito em iluminação, fundo, escala e posição do objeto (LAAD; MAURYA; SAIYED, 2024).

Um desafio central é transformar a imagem, que tem alta dimensionalidade, em uma representação compacta e discriminativa. Uma imagem colorida de 224 × 224 pixels já tem mais de 150 mil valores. Reduzir a dimensionalidade, por exemplo diminuindo a resolução, barateia o processamento, mas pode descartar informação necessária para distinguir as classes (SORZANO; VARGAS; MONTANO, 2014). Esse equilíbrio é especialmente delicado no diagnóstico de doenças, em que a diferença entre duas classes pode estar em lesões pequenas na superfície da folha.

As redes neurais convolucionais (*Convolutional Neural Networks*, CNNs) mudaram esse quadro ao aprender as características diretamente a partir dos dados (LECUN et al., 1998). Desde então, tornaram-se o estado da arte em classificação de imagens (AGRAWAL et al., 2024).

Os classificadores aprendem de forma supervisionada e passam por duas etapas:

- **Treinamento:** o modelo é ajustado a partir de imagens com rótulos conhecidos.
- **Inferência:** o modelo treinado atribui rótulos a imagens novas.

Para medir a generalização de forma honesta, os dados são separados em três conjuntos disjuntos:

- **treino:** usado para ajustar o modelo;
- **validação:** usado para escolher configurações e decidir quando interromper o treinamento;
- **teste:** usado apenas uma vez, ao final, para estimar o desempenho em dados nunca vistos.

## 2.2. REDES NEURAIS CONVOLUCIONAIS

As CNNs são arquiteturas de aprendizado profundo projetadas para dados com estrutura espacial, como imagens. Diferentemente das abordagens com características manuais, elas aprendem a extrair as características durante o próprio treinamento (GU et al., 2018).

A primeira CNN moderna, a LeNet-5, foi proposta para reconhecimento de dígitos manuscritos (LECUN et al., 1998). O uso dessas redes se popularizou com a AlexNet (KRIZHEVSKY; SUTSKEVER; HINTON, 2012), que venceu a competição de classificação do ImageNet usando uma rede mais profunda, funções de ativação ReLU e treinamento em GPUs. A partir dela surgiram arquiteturas como VGG, ResNet, Inception e, mais recentemente, famílias voltadas à eficiência, como MobileNet e SqueezeNet.

Uma CNN tem duas partes (GU et al., 2018), ilustradas na Figura 1:

- **Extração de características:** camadas de convolução e de agrupamento (*pooling*) transformam a imagem em mapas de características cada vez mais abstratos.
- **Classificação:** camadas totalmente conectadas associam essas características a uma classe.

> **Figura 1** · arquivo: **a obter** (figura de terceiros)
>
> *Figura 1 – Arquitetura geral de uma rede neural convolucional, com as etapas de extração de características e de classificação. Fonte: (AGRAWAL et al., 2024).*
>
> Usar a mesma figura citada pela Marina, com a fonte original.

### 2.2.1. Camadas Convolucionais

Na camada convolucional, um filtro (*kernel*), isto é, uma pequena matriz de pesos aprendidos, percorre a imagem de entrada. Em cada posição, o filtro calcula o produto escalar com a região sob ele, e o conjunto desses valores forma um mapa de características (*feature map*). Cada filtro aprende a responder a um padrão: nas primeiras camadas, bordas e texturas; nas camadas mais profundas, formas e estruturas mais complexas, como o contorno de uma lesão.

Dois hiperparâmetros controlam essa operação:

- **Passo (*stride*):** quantos pixels o filtro avança a cada deslocamento. Controla a resolução espacial da saída.
- **Preenchimento (*padding*):** bordas artificiais adicionadas à entrada, para preservar a informação das extremidades e controlar o tamanho do mapa resultante.

Como o mesmo filtro é aplicado em todas as posições, a convolução compartilha pesos ao longo da imagem. Isso reduz muito o número de parâmetros e faz com que um padrão seja reconhecido onde quer que apareça na imagem. Essa propriedade é importante em fotos de campo, em que a lesão pode estar em qualquer ponto da folha.

### 2.2.2. Camada de Agrupamento

A camada de agrupamento (*pooling*) reduz a dimensão espacial dos mapas de características. Uma janela de tamanho N × N desliza sobre o mapa, e os valores dentro dela são condensados em um único número. As operações mais comuns são:

- **max pooling:** fica com o maior valor da janela;
- **average pooling:** fica com a média dos valores.

O resultado é um mapa menor que preserva as respostas mais relevantes. Isso diminui o custo das camadas seguintes e torna a rede mais tolerante a pequenos deslocamentos na imagem.

### 2.2.3. Camada Totalmente Conectada

Ao final da rede, os mapas de características são achatados em um vetor, ou resumidos por um agrupamento global, e passados a uma ou mais camadas totalmente conectadas (*fully connected*). A última delas tem um neurônio por classe, e a função *softmax* transforma suas saídas em probabilidades. Durante o treinamento, todos os pesos da rede são ajustados por retropropagação do gradiente, de modo a minimizar uma função de perda, em geral a entropia cruzada.

### 2.2.4. Transferência de Aprendizado

Treinar uma CNN profunda do zero exige grandes volumes de imagens rotuladas e muito processamento. A transferência de aprendizado (*transfer learning*) contorna essa limitação: a rede começa com pesos já treinados em um conjunto grande e genérico, tipicamente o ImageNet, com cerca de 1,2 milhão de imagens em 1.000 classes (DENG et al., 2009). Depois, ela é ajustada para a nova tarefa (PAN; YANG, 2010).

A técnica funciona porque as características aprendidas nas primeiras camadas, como bordas, cores e texturas, são úteis para quase qualquer problema visual (YOSINSKI et al., 2014). Na prática:

1. substitui-se a última camada totalmente conectada por uma nova, com um neurônio por classe da tarefa;
2. a rede é treinada novamente com uma taxa de aprendizado pequena. Isso pode ser feito de duas formas:
   - **ajuste fino (*fine-tuning*):** todos os pesos são atualizados;
   - **backbone congelado:** apenas a nova camada é treinada.

Neste trabalho, todas as CNNs partem dos pesos do ImageNet e passam por ajuste fino completo. Além de melhorar a qualidade com conjuntos de dados pequenos, como os de doenças de plantas, a transferência de aprendizado **reduz o custo do treinamento**: a rede converge em poucas épocas, em vez de centenas. Isso a torna, por si só, uma prática alinhada à *Green AI*.

### 2.2.5. Arquiteturas Avaliadas

As arquiteturas deste trabalho foram escolhidas para representar dois extremos de custo computacional. As CNNs robustas, aqui associadas à *Red AI*, priorizam a qualidade; as CNNs leves, associadas à *Green AI*, foram projetadas para dispositivos com poucos recursos.

**VGG16.** Proposta por Simonyan e Zisserman (2015), a VGG empilha camadas convolucionais com filtros pequenos (3 × 3) para construir uma rede profunda e uniforme. A variante VGG16 tem 16 camadas com pesos e cerca de 138 milhões de parâmetros, a maior parte nas camadas totalmente conectadas finais. É uma arquitetura simples e de boa qualidade, mas é a mais cara deste estudo em memória, energia e tempo de inferência.

**ResNet18 e ResNet50.** As redes residuais (HE et al., 2016) resolveram a dificuldade de treinar redes muito profundas: à medida que se acrescentam camadas, o gradiente se degrada e a qualidade piora. A solução foram as **conexões residuais** (*skip connections*), que somam a entrada de um bloco à sua saída. Assim, o bloco aprende apenas a diferença (o resíduo) em relação à identidade.

| | ResNet18 | ResNet50 |
|---|---|---|
| Blocos | Básicos, com duas convoluções 3 × 3 | De gargalo (*bottleneck*): convoluções 1 × 1, 3 × 3 e 1 × 1 |
| Parâmetros | ~11 milhões | ~23 milhões |

**MobileNetV2.** As MobileNets foram projetadas para dispositivos móveis e se baseiam na **convolução separável em profundidade** (*depthwise separable convolution*) (HOWARD et al., 2017). Ela divide a convolução comum em duas etapas (Figura 2):

- uma convolução espacial aplicada a cada canal separadamente (*depthwise*);
- uma convolução 1 × 1 que combina os canais (*pointwise*).

Com filtros 3 × 3, isso reduz o número de operações em cerca de 8 a 9 vezes, com pouca perda de qualidade. A MobileNetV2 (SANDLER et al., 2018) acrescenta os **resíduos invertidos** (*inverted residuals*): blocos que expandem os canais, aplicam a convolução *depthwise* e depois os comprimem de novo em um gargalo linear. A rede tem cerca de 2,2 milhões de parâmetros.

> **Figura 2** · arquivo: `figuras/fig_conv_separavel.png`
>
> ![Figura 2](../figuras/fig_conv_separavel.png)
>
> *Figura 2 – Convolução comum (a) e convolução separável em profundidade (b), com o custo em número de multiplicações de cada uma. Fonte: o autor, a partir de Howard et al. (2017).*

**MobileNetV3 (Large e Small).** A MobileNetV3 (HOWARD et al., 2019) foi obtida por **busca automática de arquitetura** (*neural architecture search*) voltada à latência em celulares. Ela incorpora:

- módulos de atenção do tipo *squeeze-and-excitation*;
- a função de ativação *hard-swish*, mais barata de calcular.

São duas variantes: a Large, com ~4,2 milhões de parâmetros, voltada a maior qualidade; e a Small, com ~1,5 milhão, voltada a dispositivos mais limitados.

**SqueezeNet 1.1.** A SqueezeNet (IANDOLA et al., 2016) foi projetada para atingir a qualidade da AlexNet com **50 vezes menos parâmetros**. Ela usa **módulos *fire***:

1. uma camada de compressão (*squeeze*) com filtros 1 × 1, que reduz os canais;
2. uma camada de expansão (*expand*) que combina filtros 1 × 1 e 3 × 3.

Com cerca de 0,7 milhão de parâmetros e menos de 3 MB, é o menor modelo convolucional deste estudo.

Um ponto importante para a análise é que **menos parâmetros não significa automaticamente menor latência**. As convoluções *depthwise* das MobileNets fazem poucas operações aritméticas, mas aproveitam mal o paralelismo massivo das GPUs. Por isso, o ganho dessas arquiteturas tende a aparecer principalmente em processadores de uso geral (CPUs), como os de celulares e computadores simples (HOWARD et al., 2019).

> **Tabela 1** · a montar (legenda **acima** da tabela)
>
> *Tabela 1 – Arquiteturas convolucionais avaliadas: família, ano de publicação, número de parâmetros, MACs por imagem e tamanho do modelo. Fonte: o autor.*
>
> Valores de parâmetros, MACs e tamanho: colunas `params_total`, `macs` e `model_size_mb` do `results/summary.csv` (ou aba Resumo da planilha).

## 2.3. REDES NEURAIS SEM PESO

As redes neurais sem peso (*Weightless Neural Networks*, WNNs) são modelos de aprendizado de máquina baseados em memória. Em vez de neurônios com pesos ajustados por gradiente, elas usam memórias de acesso aleatório (*Random Access Memory*, RAM) como neurônios. Cada RAM armazena diretamente os padrões vistos durante o treinamento, endereçados pelos próprios bits da entrada (ALEKSANDER et al., 2009; LUDERMIR; OLIVEIRA, 1994).

Como os endereços das memórias são binários, essas redes só processam entradas compostas de zeros e uns. A **binarização** dos dados é, portanto, uma etapa essencial, e influencia diretamente a qualidade do modelo (BACELLAR et al., 2022). A conversão binária direta é inadequada para valores contínuos: os números 7 (`0111`) e 8 (`1000`) são vizinhos, mas não têm nenhum bit em comum. Por isso, a técnica mais usada é a **codificação termômetro**. Nela, um valor é representado por uma sequência de bits que "acendem" em ordem à medida que o valor cresce, e valores próximos compartilham a maior parte dos bits.

Na codificação termômetro com *b* bits, cada valor *x* é comparado a *b* limiares *t₁ < t₂ < … < t_b*, e o bit *i* vale 1 quando *x > tᵢ*. Os limiares podem ser definidos de duas formas, comparadas na Figura 3:

- **Termômetro linear:** os limiares são igualmente espaçados no intervalo dos dados. Para pixels entre 0 e 255 e 8 bits, por exemplo, ficam em aproximadamente 28, 57, 85, …, 228.
- **Termômetro distribuído:** os limiares são definidos pelos quantis da distribuição dos dados de treino, de modo que cada bit seja ativado em aproximadamente a mesma fração das amostras (BACELLAR et al., 2022). Em imagens de folhas, os valores de cada canal de cor concentram-se em faixas estreitas, com muito verde, por exemplo. Nesses casos, o termômetro distribuído coloca a resolução onde os dados realmente estão, enquanto o linear desperdiçaria bits quase sempre iguais a 0 ou a 1.

Este trabalho usa o **termômetro distribuído de 8 bits**, calculado separadamente para cada canal de cor (R, G e B).

> **Figura 3** · arquivo: `figuras/fig_termometro.png`
>
> ![Figura 3](../figuras/fig_termometro.png)
>
> *Figura 3 – Posição dos 8 limiares do termômetro linear (a) e do termômetro distribuído (b) sobre a distribuição dos valores de um canal de cor, com a fração de pixels que ativa cada bit (distribuição ilustrativa). Fonte: o autor.*

O treinamento das WNNs não usa gradiente nem retropropagação. Cada exemplo é apresentado uma única vez, e as posições de memória correspondentes são marcadas. Isso torna o treinamento muito rápido e viável em processadores simples, sem GPU (LUDERMIR; OLIVEIRA, 1994). Essas características colocam as WNNs como candidatas naturais à *Green AI* e a aplicações com restrição de hardware, como internet das coisas e computação de borda (SUSSKIND et al., 2023).

O custo de memória, por outro lado, pode ser alto. Uma RAM endereçada por *n* bits tem 2ⁿ posições. Esse problema é atenuado armazenando apenas os endereços efetivamente vistos no treino, com tabelas *hash* ou estruturas esparsas, sem prejuízo para a classificação (SANTIAGO et al., 2020). Outra limitação é a generalização: como o modelo compara padrões binários posição a posição, entradas muito diferentes das memorizadas, por exemplo com o objeto deslocado na imagem, tendem a ser mal classificadas (LUDERMIR; OLIVEIRA, 1994).

## 2.4. MODELO WISARD

A WiSARD (*Wilkie, Stonham and Aleksander's Recognition Device*) é o modelo de rede neural sem peso mais conhecido. Foi proposta na década de 1980 para reconhecimento de imagens (ALEKSANDER; THOMAS; BOWDEN, 1984).

**Estrutura.** A entrada binarizada, com *N* bits, é dividida em tuplas de *n* bits. A atribuição dos bits às tuplas é definida por um **mapeamento pseudoaleatório**, fixado antes do treino e o mesmo para toda a rede. Cada tupla endereça uma RAM. O conjunto de *N/n* RAMs dedicado a uma classe forma um **discriminador**, e a rede tem um discriminador por classe (SANTIAGO et al., 2020). A Figura 4 ilustra o processo.

**Treinamento.** Para cada imagem de treino, apenas o discriminador da classe correta é atualizado: cada RAM marca a posição endereçada pela sua tupla. O treinamento exige uma única passagem pelos dados.

**Classificação.** A imagem de teste é binarizada da mesma forma e apresentada a todos os discriminadores. A pontuação de um discriminador é o número de RAMs cuja posição endereçada foi marcada no treino, e a classe prevista é a do discriminador com maior pontuação.

> **Figura 4** · arquivo: `figuras/fig_wisard.png`
>
> ![Figura 4](../figuras/fig_wisard.png)
>
> *Figura 4 – Funcionamento da WiSARD com duas classes, entrada de 16 bits e tuplas de 4 bits: os bits da entrada formam os endereços das RAMs de cada discriminador, e a classe escolhida é a de maior soma. Fonte: o autor.*

**Saturação e *bleaching*.** Com muitos exemplos de treino, as RAMs de todos os discriminadores tendem a ficar com quase todas as posições marcadas. Os discriminadores passam então a ter pontuações parecidas, e surgem empates. O *bleaching* trata esse problema (GRIECO et al., 2010; CARVALHO et al., 2013):

1. as posições de memória passam a guardar **contadores** de acesso, em vez de um único bit;
2. na classificação, só contam as posições acessadas pelo menos *β* vezes no treino;
3. o limiar *β* é aumentado até que o empate seja desfeito, ou escolhido no conjunto de validação.

O *bleaching* não reduz a capacidade de generalização do modelo: Carneiro et al. (2019) mostraram que a dimensão VC da WiSARD básica, igual a N(2ⁿ − 1) + 1 para *N* RAMs com tuplas de *n* bits, é a mesma com e sem *bleaching*.

**Hiperparâmetros.** O tamanho da tupla *n* controla o equilíbrio entre memorização e generalização:

- **Tuplas pequenas:** cada RAM tem poucas posições, que ficam rapidamente saturadas.
- **Tuplas grandes:** o modelo distingue melhor os padrões, mas cada endereço é visto menos vezes. A rede tende a memorizar o treino e a exigir mais memória.

O número de bits do termômetro e a resolução da imagem de entrada também afetam diretamente a qualidade e o custo.

Neste trabalho, a WiSARD é aplicada diretamente aos pixels da imagem redimensionada para 32 × 32, com termômetro distribuído de 8 bits, tuplas de 16 bits e *bleaching* escolhido na validação. A versão adotada é a WiSARD "pura", sem extração prévia de características por CNN. Ela serve como **limite inferior de custo** na comparação com as CNNs.

## 2.5. GREEN AI E CUSTO COMPUTACIONAL

### 2.5.1. Red AI e Green AI

Os avanços recentes em aprendizado profundo foram acompanhados de um crescimento acelerado do custo computacional. Schwartz et al. (2020) chamam de ***Red AI*** a pesquisa que busca melhorar a qualidade dos modelos com, essencialmente, mais dados, modelos maiores e mais processamento, frequentemente sem relatar esse custo. Os autores destacam três consequências:

- o impacto ambiental, pelo consumo de energia e as emissões de carbono associadas;
- a exclusão de pesquisadores e instituições sem acesso a grande infraestrutura;
- a dificuldade de reproduzir os resultados.

Em contraposição, propõem a ***Green AI***: tratar a eficiência como critério de avaliação ao lado da qualidade e relatar sistematicamente o custo dos experimentos.

Strubell, Ganesh e McCallum (2019) estimaram que treinar certos modelos de linguagem pode emitir tanto CO₂ quanto vários carros ao longo de sua vida útil. Isso chamou a atenção da comunidade para o custo ambiental do aprendizado de máquina. Desde então, foram propostas ferramentas e protocolos para medir e relatar esse custo (LACOSTE et al., 2019; HENDERSON et al., 2020).

O custo de um modelo tem duas componentes, que interessam a públicos diferentes:

- **Custo de treinamento:** pago uma vez, ou a cada novo treino, por quem desenvolve o modelo. Importa, por exemplo, a laboratórios e universidades com pouca infraestrutura.
- **Custo de inferência:** pago a cada uso do modelo. Importa a quem o utiliza no dia a dia, como o produtor rural que classifica fotos de folhas no celular. Nesse caso, a latência, o tamanho do modelo e a capacidade de rodar sem GPU são determinantes (XIE et al., 2019).

### 2.5.2. Medição de Energia e Emissões

A energia consumida por um treinamento é a integral da potência ao longo do tempo, *E = ∫ P(t) dt*. Na prática, ela é estimada pela soma das leituras de potência multiplicadas pelo intervalo entre elas. As emissões de carbono são obtidas multiplicando a energia pela **intensidade de carbono** da matriz elétrica local, em gramas de CO₂ equivalente por kWh. No Brasil, por causa da grande participação de fontes renováveis, ela é bem menor que a média mundial.

A biblioteca CodeCarbon (COURTY et al., 2024) automatiza essa medição. Ela soma o consumo da GPU, obtido pela interface NVML da NVIDIA, ao da CPU e da memória RAM, e converte o total em emissões de acordo com o país. Em GPUs mais antigas, porém, o contador de energia acumulada da NVML não está disponível. Nesse caso, a energia da GPU pode ser obtida por amostragem periódica da potência instantânea, que também é fornecida pela NVML (NVIDIA, 2024).

Parte da energia medida não se deve ao modelo, e sim à máquina ligada. Uma GPU parada ainda consome dezenas de watts. Para isolar o custo atribuível ao treinamento, define-se a **energia líquida** como a energia total menos o consumo ocioso no mesmo intervalo:

*E_líquida = E_total − P_ociosa × Δt*

onde *P_ociosa* é a potência medida com a máquina sem carga e *Δt* é a duração do treinamento.

### 2.5.3. Compromisso entre Qualidade e Custo

Comparar modelos por qualidade e por custo ao mesmo tempo é um problema de **otimização multiobjetivo**: deseja-se maximizar a qualidade e minimizar o custo, objetivos em geral conflitantes. Diz-se que um modelo A **domina** um modelo B quando A tem qualidade maior ou igual e custo menor ou igual a B, com pelo menos uma das desigualdades estrita. Os modelos não dominados por nenhum outro formam a **fronteira de Pareto**: o conjunto das melhores escolhas possíveis, em que só é possível ganhar qualidade pagando mais custo (Figura 5).

> **Figura 5** · arquivo: `figuras/fig_pareto_exemplo.png`
>
> ![Figura 5](../figuras/fig_pareto_exemplo.png)
>
> *Figura 5 – Dominância, fronteira de Pareto e escolha do sweet spot com tolerância de 2 pontos de F1 (dados ilustrativos). Fonte: o autor.*

A fronteira mostra as opções, mas não escolhe uma. Para isso, este trabalho adota o critério do ***sweet spot***, cujos detalhes ficam na Seção 4: entre os modelos cuja qualidade está a até uma tolerância do melhor resultado, escolhe-se o de menor custo. Assim, a perda de qualidade aceitável é definida explicitamente, de acordo com a aplicação.

---

## Referências desta seção

As obras da Marina foram mantidas como ela citou. As novas estão marcadas com **[conferir]**: foram escritas de memória e precisam ser verificadas no original (ano, volume, páginas) antes de entrar no texto final.

- AGRAWAL, P. et al. Advancements in computer vision: a comprehensive review. In: 2024 INTERNATIONAL CONFERENCE ON INNOVATIONS AND CHALLENGES IN EMERGING TECHNOLOGIES (ICICET). 2024. p. 1–6.
- ALEKSANDER, I. et al. A brief introduction to weightless neural systems. In: EUROPEAN SYMPOSIUM ON ARTIFICIAL NEURAL NETWORKS (ESANN), 2009.
- ALEKSANDER, I.; THOMAS, W.; BOWDEN, P. WISARD·a radical step forward in image recognition. *Sensor Review*, v. 4, n. 3, p. 120–124, 1984. DOI: 10.1108/eb007637.
- BACELLAR, A. et al. Distributive thermometer: a new unary encoding for weightless neural networks. In: ESANN, 2022. p. 31–36.
- CARNEIRO, H. C. C.; PEDREIRA, C. E.; FRANÇA, F. M. G.; LIMA, P. M. V. The exact VC dimension of the WiSARD n-tuple classifier. *Neural Computation*, v. 31, n. 1, p. 176–207, 2019. DOI: 10.1162/neco_a_01149.
- CARVALHO, D. et al. B-bleaching: agile overtraining avoidance in the WiSARD weightless neural classifier. In: ESANN, 2013.
- COURTY, B. et al. *mlco2/codecarbon*. Zenodo, 2024. **[conferir versão e DOI]**
- DENG, J. et al. ImageNet: a large-scale hierarchical image database. In: IEEE CONFERENCE ON COMPUTER VISION AND PATTERN RECOGNITION (CVPR), 2009. p. 248–255. **[conferir]**
- GRIECO, B. P. A.; LIMA, P. M. V.; DE GREGORIO, M.; FRANÇA, F. M. G. Producing pattern examples from "mental" images. *Neurocomputing*, v. 73, n. 7–9, p. 1057–1064, 2010. **[conferir]**
- GU, J. et al. Recent advances in convolutional neural networks. *Pattern Recognition*, v. 77, p. 354–377, 2018.
- HE, K.; ZHANG, X.; REN, S.; SUN, J. Deep residual learning for image recognition. In: CVPR, 2016. p. 770–778. **[conferir]**
- HENDERSON, P. et al. Towards the systematic reporting of the energy and carbon footprints of machine learning. *Journal of Machine Learning Research*, v. 21, n. 248, p. 1–43, 2020. **[conferir]**
- HOWARD, A. G. et al. MobileNets: efficient convolutional neural networks for mobile vision applications. arXiv:1704.04861, 2017. **[conferir]**
- HOWARD, A. et al. Searching for MobileNetV3. In: IEEE/CVF INTERNATIONAL CONFERENCE ON COMPUTER VISION (ICCV), 2019. p. 1314–1324. **[conferir]**
- IANDOLA, F. N. et al. SqueezeNet: AlexNet-level accuracy with 50x fewer parameters and <0.5MB model size. arXiv:1602.07360, 2016. **[conferir]**
- KRIZHEVSKY, A.; SUTSKEVER, I.; HINTON, G. E. ImageNet classification with deep convolutional neural networks. In: NIPS, 2012. p. 1097–1105.
- LAAD, M.; MAURYA, R.; SAIYED, N. Unveiling the vision: a comprehensive review of computer vision in AI and ML. In: ADICS, 2024. p. 1–6.
- LACOSTE, A. et al. Quantifying the carbon emissions of machine learning. arXiv:1910.09700, 2019. **[conferir]**
- LECUN, Y. et al. Gradient-based learning applied to document recognition. *Proceedings of the IEEE*, v. 86, n. 11, p. 2278–2324, 1998.
- LU, D. A survey of image classification methods and techniques for improving classification performance. *International Journal of Remote Sensing*, v. 28, p. 823–870, 2007.
- LUDERMIR, T. B.; OLIVEIRA, W. R. de. Weightless neural models. *Computer Standards & Interfaces*, v. 16, n. 3, p. 253–263, 1994.
- NVIDIA. *NVML API Reference Guide*. 2024. Disponível em: <https://docs.nvidia.com/deploy/nvml-api/>. **[conferir]**
- PAN, S. J.; YANG, Q. A survey on transfer learning. *IEEE Transactions on Knowledge and Data Engineering*, v. 22, n. 10, p. 1345–1359, 2010. **[conferir]**
- SANDLER, M. et al. MobileNetV2: inverted residuals and linear bottlenecks. In: CVPR, 2018. p. 4510–4520. **[conferir]**
- SANTIAGO, L. et al. Weightless neural networks as memory segmented bloom filters. *Neurocomputing*, v. 416, p. 292–304, 2020.
- SCHWARTZ, R.; DODGE, J.; SMITH, N. A.; ETZIONI, O. Green AI. *Communications of the ACM*, v. 63, n. 12, p. 54–63, 2020. **[conferir]**
- SIMONYAN, K.; ZISSERMAN, A. Very deep convolutional networks for large-scale image recognition. In: INTERNATIONAL CONFERENCE ON LEARNING REPRESENTATIONS (ICLR), 2015. **[conferir]**
- SORZANO, C. O. S.; VARGAS, J.; MONTANO, A. P. A survey of dimensionality reduction techniques. arXiv:1403.2877, 2014.
- STRUBELL, E.; GANESH, A.; McCALLUM, A. Energy and policy considerations for deep learning in NLP. In: ANNUAL MEETING OF THE ASSOCIATION FOR COMPUTATIONAL LINGUISTICS (ACL), 2019. p. 3645–3650. **[conferir]**
- SUSSKIND, Z. et al. Weightless neural networks for efficient edge inference. In: PACT '22, 2023. p. 279–290.
- WU, P. et al. A review on research and application of AI-based image analysis in the field of computer vision. *IEEE Access*, v. 13, p. 76684–76702, 2025.
- XIE, R. et al. Energy efficiency enhancement for CNN-based deep mobile sensing. *IEEE Wireless Communications*, v. 26, n. 3, p. 161–167, 2019.
- YOSINSKI, J. et al. How transferable are features in deep neural networks? In: NIPS, 2014. p. 3320–3328. **[conferir]**
