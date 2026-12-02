# 3. TRABALHOS RELACIONADOS

> **Atenção, autor:** o parágrafo abaixo descreve a busca de forma genérica. Ajuste as bases, os termos e o período ao que você realmente usou. O modelo do IC exige que essa descrição seja fiel.

A busca por trabalhos relacionados foi feita nas bases IEEE Xplore, ScienceDirect e Google Scholar e no repositório institucional da UFF, com publicações de 2015 a 2025. Foram usadas combinações dos termos *plant disease classification*, *leaf disease*, *deep learning*, *lightweight CNN*, *MobileNet*, *Green AI*, *energy consumption*, *weightless neural network* e *WiSARD*. Foram selecionados trabalhos que tratam de pelo menos um dos três eixos deste estudo:

- a classificação de doenças de plantas com CNNs;
- o uso de modelos leves ou a medição de custo computacional;
- as redes neurais sem peso.

Mohanty, Hughes e Salathé (2016) foram dos primeiros a aplicar CNNs ao diagnóstico de doenças de plantas em larga escala. Eles treinaram a AlexNet e a GoogLeNet no PlantVillage, com 38 classes, e alcançaram 99,35% de acurácia com transferência de aprendizado. O trabalho mostrou a viabilidade da abordagem e popularizou o conjunto de dados. Os próprios autores, porém, observaram que a acurácia caía para cerca de 31% quando o modelo era testado em imagens obtidas fora das condições controladas do laboratório. Essa limitação motiva a avaliação em imagens de campo feita no presente trabalho. O estudo também não considera o custo computacional dos modelos. **[conferir os percentuais no artigo]**

Singh et al. (2020) propuseram o PlantDoc justamente para enfrentar essa limitação. É um conjunto com 2.598 imagens de campo, em 27 classes de 13 espécies, coletadas na internet e anotadas manualmente. Os autores mostraram que modelos treinados apenas com imagens de laboratório têm desempenho baixo em fotos reais, e que o treino com o PlantDoc melhora a acurácia de classificação em até 31%. A principal contribuição é o conjunto de dados. A comparação de modelos se limita à qualidade, sem considerar custo, e a acurácia obtida em campo (abaixo de 70%) evidencia a dificuldade do problema. **[conferir os números no artigo]**

Too et al. (2019) compararam o ajuste fino de várias arquiteturas no PlantVillage: VGG16, Inception V4, ResNet com 50, 101 e 152 camadas, e DenseNet-121. A DenseNet-121 obteve a maior acurácia (99,75%) com um número de parâmetros bem menor que o das demais. Os autores mostraram que uma arquitetura mais compacta pode superar redes maiores, ponto central também neste trabalho. A comparação, no entanto, usa apenas imagens de laboratório, em que todos os modelos se aproximam de 100%, e mede o custo somente pelo número de parâmetros e pelo tempo, sem considerar o consumo de energia. **[conferir]**

Kamal et al. (2019) avaliaram arquiteturas baseadas em convoluções separáveis em profundidade, derivadas da MobileNet, para a classificação de doenças de plantas. Elas obtiveram acurácia próxima à de redes convencionais com uma fração dos parâmetros e das operações. O trabalho reforça o potencial das CNNs leves para dispositivos móveis no campo, mas também foi avaliado apenas no PlantVillage. Além disso, ele estima a eficiência pelo número de parâmetros e de operações, sem medir latência em hardware de baixo custo nem energia. **[conferir]**

De Lello et al. (2020) aplicaram a WiSARD ao monitoramento não intrusivo de cargas elétricas, isto é, à estimativa do consumo de cada aparelho de uma residência a partir de uma única medição. Por operar apenas com somas e comparações, a WiSARD foi considerada viável para execução em medidores inteligentes de baixo custo, com bons resultados no conjunto brasileiro BRAD. O trabalho evidencia a vocação das redes sem peso para hardware simples, alinhada à *Green AI*. Os sinais tratados, porém, são séries elétricas, muito mais simples que imagens, e não há comparação com CNNs.

Em conjunto, esses trabalhos mostram que as CNNs são eficazes no diagnóstico de doenças de plantas, que imagens de campo são bem mais difíceis que as de laboratório, que arquiteturas compactas podem competir com redes maiores e que as redes sem peso são uma alternativa de baixo custo. Nenhum deles, porém, compara sob o mesmo protocolo CNNs robustas, CNNs leves e uma rede sem peso em imagens de campo de doenças de plantas, **medindo a energia** de treino e de inferência e a latência em CPU. O presente trabalho busca preencher essa lacuna.

---

## Referências desta seção

**[conferir]** = escrita de memória; verifique título, veículo, volume e páginas no original.

- DE LELLO, G. C.; CALDEIRA, J. F.; AREDES, M.; FRANÇA, F. M. G.; LIMA, P. M. V. Weightless neural networks applied to nonintrusive load monitoring. In: IEEE INTERNATIONAL PARALLEL AND DISTRIBUTED PROCESSING SYMPOSIUM WORKSHOPS (IPDPSW), 2020. DOI: 10.1109/IPDPSW50202.2020.00143.
- KAMAL, K. C.; YIN, Z.; WU, M.; WU, Z. Depthwise separable convolution architectures for plant disease classification. *Computers and Electronics in Agriculture*, v. 165, 104948, 2019. **[conferir]**
- MOHANTY, S. P.; HUGHES, D. P.; SALATHÉ, M. Using deep learning for image-based plant disease detection. *Frontiers in Plant Science*, v. 7, 1419, 2016. **[conferir]**
- SINGH, D. et al. PlantDoc: a dataset for visual plant disease detection. In: ACM INDIA JOINT INTERNATIONAL CONFERENCE ON DATA SCIENCE AND MANAGEMENT OF DATA (CoDS-COMAD), 2020. p. 249–253. **[conferir]**
- TOO, E. C.; YUJIAN, L.; NJUKI, S.; YINGCHUN, L. A comparative study of fine-tuning deep learning models for plant disease identification. *Computers and Electronics in Agriculture*, v. 161, p. 272–279, 2019. **[conferir]**
