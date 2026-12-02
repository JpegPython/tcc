# 6. CONCLUSÃO

Este trabalho comparou modelos de alto custo computacional (*Red AI*) e de baixo custo (*Green AI*) na classificação de doenças em folhas de plantas, com o objetivo de identificar o melhor equilíbrio entre qualidade e custo. Foram avaliadas:

- três CNNs robustas: VGG16, ResNet50 e ResNet18;
- quatro CNNs leves: MobileNetV2, MobileNetV3-Large, MobileNetV3-Small e SqueezeNet 1.1;
- uma rede neural sem peso: a WiSARD.

A avaliação usou um conjunto de dados de laboratório (PlantVillage) e três de campo (PlantDoc, FieldPlant e Cassava), em 96 execuções sob o mesmo protocolo. Além do F1 macro, foram medidos a energia de treino e de inferência, as emissões de CO₂, a latência em GPU e em CPU e o tamanho dos modelos. A energia da GPU foi medida por amostragem direta da potência, e o consumo ocioso foi descontado para isolar o custo atribuível a cada modelo.

Os resultados mostram que, em imagens de laboratório, modelos maiores não compensam: a MobileNetV3-Small atingiu 99,4% do F1 macro do VGG16 com 5,7% da energia de treino. Nas imagens de campo, que representam o uso real pelo produtor, as CNNs robustas ainda obtiveram os melhores resultados, mas com vantagem pequena. As CNNs leves alcançaram de 95% a 98% do F1 macro do melhor modelo, gastando de 12% a 53% da energia de treino e de 4% a 16% do tempo de inferência em CPU. Com tolerância de 2 pontos de F1, o *sweet spot* foi uma CNN leve em dois dos quatro conjuntos. Com tolerância de 5 pontos, passou a ser uma CNN leve em três deles, com destaque para a MobileNetV3-Large nos conjuntos de campo.

A análise também revelou que **o custo depende de onde o modelo é executado**. Na GPU, as MobileNets não foram mais rápidas que as CNNs robustas por imagem. Em CPU, que aproxima o hardware disponível ao pequeno e médio produtor, chegaram a ser 47 vezes mais rápidas que o VGG16. Esse ganho só aparece quando a avaliação considera o cenário de uso, e não apenas o do laboratório. Do mesmo modo, o tempo de treino se mostrou uma medida pouco confiável de custo, porque modelos com tempos semelhantes consumiram energias muito diferentes. A SqueezeNet e o VGG16 foram dominados, isto é, outro modelo foi ao mesmo tempo melhor e mais barato, em vários conjuntos.

A WiSARD teve o menor custo de todos os modelos, com treino de segundos e menos de 4% da energia da CNN mais barata. Sua qualidade, porém, foi insuficiente nas imagens de campo, com F1 macro entre 0,08 e 0,16. Esse resultado indica que, aplicada diretamente aos pixels em baixa resolução, a WiSARD não é competitiva para o diagnóstico de doenças em fotos reais, embora continue promissora como componente de baixo custo.

O trabalho tem limitações:

- **Hiperparâmetros fixos.** Todas as CNNs foram treinadas com os mesmos hiperparâmetros. A busca de hiperparâmetros planejada foi interrompida porque a GPU passou a ser compartilhada, o que invalidaria as medições de energia.
- **Latência em CPU aproximada.** A latência foi medida em um núcleo de um processador de servidor, e não em um dispositivo móvel.
- **Energia de CPU e RAM estimada.** Essas parcelas foram estimadas pelo CodeCarbon, e não medidas por sensores.
- **Uma configuração de WiSARD.** A WiSARD foi avaliada em uma única configuração.
- **Valores absolutos.** Os valores de energia e tempo são específicos da GPU utilizada. A comparação relativa entre os modelos é o resultado mais geral.

Como trabalhos futuros, propõe-se:

1. **Ajuste de hiperparâmetros em GPU exclusiva**, variando a resolução de entrada, a taxa de aprendizado e o congelamento de camadas, para verificar se as CNNs leves fecham a distância para as robustas nos conjuntos de campo.
2. **Medição de latência e energia em dispositivos reais**, como celulares de baixo custo, incluindo técnicas de compressão como quantização e poda.
3. **Abordagem híbrida**, com uma CNN leve como extratora de características e a WiSARD como classificadora, unindo a robustez das convoluções ao treino quase instantâneo das redes sem peso (MAGALHÃES, 2025).
4. **Outras configurações e modelos de redes sem peso**, como o termômetro linear, mais bits por canal e modelos como DWN e ULEEN.
5. **Avaliação laboratório → campo**, treinando com imagens de laboratório e testando com imagens de campo das mesmas culturas, para medir a capacidade de generalização exigida no uso real.

Em síntese, os resultados indicam que **modelos *Green AI* são uma alternativa viável** para levar o diagnóstico de doenças de plantas ao pequeno e médio produtor rural: eles preservam quase toda a qualidade dos modelos mais caros, exigem uma fração da energia para serem treinados e podem ser executados em hardware simples, sem GPU. Ao medir e relatar o custo ao lado da qualidade, este trabalho reforça que a escolha de um modelo deve considerar não apenas quanto ele acerta, mas também quanto custa treiná-lo e usá-lo, e quem pode arcar com esse custo.

---

## Referência desta seção

- MAGALHÃES, M. S. R. P. *Classificação de imagens com Redes Neurais sem Peso*. Trabalho de Conclusão de Curso (Bacharelado em Ciência da Computação) — Universidade Federal Fluminense, Niterói, 2025.
