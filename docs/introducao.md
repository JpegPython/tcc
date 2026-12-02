> **Título do TCC:** Energy-Accuracy Trade-off Analysis for Plant Leaf Disease Classification

# 1 Introdução

As doenças de plantas estão entre as principais causas de perda na produção agrícola. Estimativas globais apontam perdas de cerca de 10% a 40% nas principais culturas alimentares por patógenos e pragas (SAVARY et al., 2019). Quanto mais cedo a doença é diagnosticada, menor o dano. Esse diagnóstico, porém, depende em geral de especialistas, que nem sempre estão disponíveis no campo. No Brasil, a questão é especialmente relevante para a agricultura familiar, que responde por cerca de 77% dos estabelecimentos agropecuários do país (IBGE, 2019). A maioria desses produtores não tem acesso regular a assistência técnica nem a infraestrutura computacional.

Nos últimos anos, as redes neurais convolucionais (CNNs) passaram a ser a principal ferramenta para classificar doenças a partir de imagens de folhas. Mohanty, Hughes e Salathé (2016) obtiveram acurácia acima de 99% no PlantVillage, um conjunto de fotos tiradas em laboratório, com fundo uniforme. O desempenho, no entanto, cai bastante quando os modelos são aplicados a imagens de campo, com fundo complexo, iluminação variável e várias folhas na mesma foto. Esse foi o motivo para a criação de conjuntos de dados como o PlantDoc (SINGH et al., 2020), o FieldPlant (MOUPOJOU et al., 2023) e o Cassava Leaf Disease (MWEBAZE et al., 2019).

Os avanços em qualidade vieram acompanhados de um custo computacional crescente. Modelos maiores exigem GPUs, mais energia e mais tempo de treino. Schwartz et al. (2020) chamam essa tendência de *Red AI*, em que a qualidade é buscada praticamente a qualquer custo. Em contraposição, propõem a *Green AI*, que trata a eficiência como critério de avaliação ao lado da qualidade, e defendem que os trabalhos relatem o custo computacional de seus modelos. Para o pequeno e médio produtor rural, esse custo é uma barreira concreta: o modelo precisa rodar em hardware barato, como um celular ou um computador simples, muitas vezes sem conexão estável com a internet. A mesma restrição vale para universidades e grupos de pesquisa com pouca infraestrutura, que não conseguem treinar modelos de grande porte.

Há duas formas de reduzir esse custo. A primeira são as CNNs leves, como as famílias MobileNet (SANDLER et al., 2018; HOWARD et al., 2019) e SqueezeNet (IANDOLA et al., 2016), projetadas para dispositivos móveis. A segunda são as redes neurais sem peso (*weightless neural networks*), em especial a WiSARD (ALEKSANDER; THOMAS; BOWDEN, 1984). A WiSARD aprende em uma única passada pelos dados e opera apenas com somas e comparações sobre memórias RAM, sem multiplicações de ponto flutuante. De Lello et al. (2020) mostraram que um modelo WiSARD pode ser embarcado em medidores de energia IoT de baixo custo para monitoramento não intrusivo de cargas elétricas. Carneiro et al. (2019) calcularam a dimensão VC exata da WiSARD e mostraram que a técnica de *bleaching* evita a saturação das memórias sem prejudicar a capacidade de generalização do modelo. Esses trabalhos, contudo, tratam de sinais elétricos e de propriedades teóricas. Até onde se sabe, não há uma comparação, sob o mesmo protocolo e com medição de energia, entre CNNs robustas, CNNs leves e redes sem peso na classificação de imagens de doenças em plantas.

O objetivo geral deste trabalho é comparar modelos de alto custo computacional (*Red AI*) e de baixo custo (*Green AI*) na classificação de doenças em folhas de plantas, buscando o ponto de equilíbrio (*sweet spot*) entre qualidade e custo.

Os objetivos específicos são:

1. avaliar, sob o mesmo protocolo, CNNs robustas (VGG16, ResNet50 e ResNet18), CNNs leves (MobileNetV2, MobileNetV3-Large, MobileNetV3-Small e SqueezeNet 1.1) e uma rede neural sem peso (WiSARD), em imagens de laboratório e de campo;
2. medir, para cada modelo, o consumo de energia e as emissões de CO₂ no treino, a energia por imagem na inferência, a latência em GPU e em CPU e o tamanho do modelo;
3. identificar, por meio da fronteira de Pareto, os modelos com o melhor equilíbrio entre qualidade e custo em cada conjunto de dados;
4. discutir a viabilidade desses modelos em hardware de baixo custo, no cenário do pequeno e médio produtor rural.

As principais contribuições deste trabalho são apresentadas a seguir:

- uma comparação de qualidade e custo energético entre oito modelos de três famílias (CNNs robustas, CNNs leves e WiSARD), em quatro conjuntos de dados públicos (PlantVillage, PlantDoc, FieldPlant e Cassava), com 96 execuções e três sementes aleatórias por configuração;
- um protocolo de medição de energia em GPU que funciona em hardware antigo, sem suporte ao contador de energia usado por ferramentas como o CodeCarbon. Ele inclui a subtração do consumo ocioso para isolar o custo do modelo;
- evidências de que, em imagens de campo, CNNs leves alcançam de 95% a 98% da qualidade do melhor modelo *Red AI* com uma fração da energia de treino, e são dezenas de vezes mais rápidas em CPU;
- uma avaliação dos limites da WiSARD na classificação de imagens de plantas, em relação às CNNs;
- código aberto e reprodutível para todos os experimentos.

O artigo é organizado da seguinte maneira: a Seção 2 apresenta o referencial teórico sobre visão computacional, redes neurais convolucionais, redes neurais sem peso e *Green AI*; a Seção 3 discute os trabalhos relacionados; a Seção 4 descreve a metodologia, incluindo os conjuntos de dados, os modelos e as métricas de qualidade e de custo; a Seção 5 apresenta o ambiente experimental e discute os resultados; e a Seção 6 traz a conclusão e as perspectivas de trabalhos futuros.

---

## Referências citadas (conferir antes de usar)

- ALEKSANDER, I.; THOMAS, W. V.; BOWDEN, P. A. WISARD: a radical step forward in image recognition. *Sensor Review*, v. 4, n. 3, p. 120–124, 1984.
- CARNEIRO, H. C. C.; PEDREIRA, C. E.; FRANÇA, F. M. G.; LIMA, P. M. V. The exact VC dimension of the WiSARD n-tuple classifier. *Neural Computation*, v. 31, n. 1, p. 176–207, 2019. DOI: 10.1162/neco_a_01149.
- DE LELLO, G. C.; CALDEIRA, J. F.; AREDES, M.; FRANÇA, F. M. G.; LIMA, P. M. V. Weightless neural networks applied to nonintrusive load monitoring. In: IEEE INTERNATIONAL PARALLEL AND DISTRIBUTED PROCESSING SYMPOSIUM WORKSHOPS (IPDPSW), 2020, New Orleans. DOI: 10.1109/IPDPSW50202.2020.00143.
- HOWARD, A. et al. Searching for MobileNetV3. In: IEEE/CVF INTERNATIONAL CONFERENCE ON COMPUTER VISION (ICCV), 2019.
- IANDOLA, F. N. et al. SqueezeNet: AlexNet-level accuracy with 50x fewer parameters and <0.5MB model size. arXiv:1602.07360, 2016.
- IBGE. *Censo Agropecuário 2017: resultados definitivos*. Rio de Janeiro: IBGE, 2019.
- MOHANTY, S. P.; HUGHES, D. P.; SALATHÉ, M. Using deep learning for image-based plant disease detection. *Frontiers in Plant Science*, v. 7, 1419, 2016.
- MOUPOJOU, E. et al. FieldPlant: a dataset of field plant images for plant disease detection and classification with deep learning. *IEEE Access*, v. 11, 2023.
- MWEBAZE, E. et al. iCassava 2019 fine-grained visual categorization challenge. arXiv:1908.02900, 2019.
- SANDLER, M. et al. MobileNetV2: inverted residuals and linear bottlenecks. In: IEEE/CVF CONFERENCE ON COMPUTER VISION AND PATTERN RECOGNITION (CVPR), 2018.
- SAVARY, S. et al. The global burden of pathogens and pests on major food crops. *Nature Ecology & Evolution*, v. 3, p. 430–439, 2019.
- SCHWARTZ, R.; DODGE, J.; SMITH, N. A.; ETZIONI, O. Green AI. *Communications of the ACM*, v. 63, n. 12, p. 54–63, 2020.
- SINGH, D. et al. PlantDoc: a dataset for visual plant disease detection. In: ACM IKDD CoDS AND COMAD, 2020.
