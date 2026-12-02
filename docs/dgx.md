# Guia de acesso e uso da DGX (UFF)

Passo a passo para acessar a DGX, rodar os experimentos do TCC em containers Docker com GPU e transferir arquivos entre a máquina local e o servidor.

> ⚠️ **Nunca versione a senha.** Ela foi enviada por e-mail e deve ficar fora do repositório (gerenciador de senhas, por exemplo). Nesta versão pública, o IP, o hostname e o usuário foram trocados por `<IP_DA_DGX>`, `<hostname>` e `<usuario>`; os valores reais ficam em `docs/dgx.local.md`, que não é versionado.

---

## 0. Dados de acesso

| Item | Valor |
|---|---|
| Host | `<IP_DA_DGX>` (hostname `<hostname>`) |
| Usuário | `<usuario>` |
| Senha | enviada por e-mail (**não anotar aqui**) |
| Fingerprint da chave (ssh-ed25519) | `Nhnw87NxsdewdjeTRGGPDlFWbV1qcsXhmf7Xvn5szAQ` |
| Fingerprint alternativo | `+Nc9GPJEjIJSzEO9xwPSMPSrW1HX5EjHhZjMUTDKbT8` |
| GPUs | `0`–`2` de uso compartilhado; `3`–`7` exclusivas, com reserva (ver seção 2) |
| Servidor | **NVIDIA DGX-1** (versão com P100, arquitetura Pascal) |
| GPU | **4 ativas (0–3)**, das 8 originais do DGX-1: Tesla P100-SXM2, 16 GB HBM2 cada, interligadas por NVLink |
| Driver NVIDIA | **465.19.01** (CUDA nativo até 11.3), conferido em 27/09/2026 |

### Hardware do DGX-1 (P100): especificações de referência da NVIDIA

| Componente | Especificação | Por que importa para o TCC |
|---|---|---|
| GPU | 4× Tesla P100 SXM2 16 GB ativas (Pascal, *compute capability* 6.0) | Todas iguais, então resultados em GPUs diferentes são comparáveis. Só a 3 é exclusiva: é o recurso escasso para as medições finais |
| Núcleos CUDA | 3.584 por GPU | Dado citado pela UFF |
| Banda de memória | ~720 GB/s por GPU (HBM2; a NVIDIA especifica 732 GB/s) | Modelos leves (MobileNet, SqueezeNet) tendem a ser limitados por memória/IO, não por FLOPs, então a latência não cai na mesma proporção dos MACs |
| Desempenho por GPU | ~10,6 TFLOPS FP32 / ~21,2 TFLOPS FP16 | **Sem Tensor Cores**: o `--amp` ajuda pouco |
| TDP por GPU | 300 W (ociosa ≈ 30–35 W) | Referência para as medições do CodeCarbon |
| CPU | 2× Intel Xeon E5-2698 v4 (20 núcleos cada) | Relevante para a WiSARD, que roda em CPU. Dentro do container o CodeCarbon geralmente não acessa os sensores de energia da CPU (RAPL) e **estima pelo TDP**. Confira o log e registre na metodologia |
| RAM | 512 GB | Dá para carregar datasets inteiros em memória |

> Confirme o que está instalado com `nvidia-smi` e `lscpu` no host. Máquinas assim às vezes passam por upgrades.

> ⚠️ **Em 27/09/2026 o `nvidia-smi` mostra só 4 GPUs (0–3)**, como dizia o e-mail de 2021. A planilha ainda trata as GPUs 3–7 como exclusivas, então, na prática, **a única GPU exclusiva que existe é a 3**. Confirme no Discord se a regra continua valendo.

**Canais da comunidade DGX-UFF**

- 📅 Planilha de reserva de GPUs: <https://docs.google.com/spreadsheets/d/1ipCQbzy35BUo-n1ivwWIGfQjTfNbo91YKSla6OItG-Y/edit?usp=sharing>
- 💬 Discord DGX-UFF: <https://discord.gg/eXvV4mbe6J>

---

## ▶ Do zero ao primeiro experimento (checklist)

| # | Onde | Passo | Comando / ação |
|---|---|---|---|
| 1 | e-mail | Pegar a senha da conta `<usuario>` | segundo e-mail do administrador |
| 2 | PowerShell | Primeiro acesso, conferindo o fingerprint | `ssh -o ServerAliveInterval=30 <usuario>@<IP_DA_DGX>` |
| 3 | DGX | *(recomendado)* Trocar a senha provisória | `passwd` |
| 4 | Discord | Entrar no DGX-UFF e confirmar: só existem as GPUs 0–3? A 3 continua sendo a exclusiva, com reserva? | <https://discord.gg/eXvV4mbe6J> |
| 5 | DGX | Ver driver, GPUs, CPU e RAM | `nvidia-smi` · `lscpu` · `free -h` |
| 6 | PowerShell | Enviar o projeto | `scp -r D:\dev\TCC <usuario>@<IP_DA_DGX>:~/tcc` |
| 7 | DGX | Construir a imagem do projeto (seção 4) | `cd ~/tcc && docker build -t tcc .` |
| 8 | DGX | Testar a compatibilidade com a P100 | `bash scripts/dgx.sh 1 python -c "import torch; print(torch.cuda.get_device_name(0), torch.cuda.get_arch_list())"` |
| 9 | kaggle.com | Criar o token e aceitar as regras do Cassava | ver o topo de `scripts/download_datasets.sh` |
| 10 | DGX | Instalar o token | `mkdir -p ~/.kaggle && mv kaggle.json ~/.kaggle/ && chmod 600 ~/.kaggle/kaggle.json` |
| 11 | DGX | Baixar e preparar os dados (um por vez, com trava de espaço) | `bash scripts/dgx.sh -d download cpu bash scripts/download_datasets.sh` e acompanhar com `docker logs -f download` |
| 12 | DGX | **Teste curto** em GPU compartilhada | `bash scripts/dgx.sh 1 python src/train.py --data-dir data/plantdoc --model mobilenet_v3_small --epochs 1 --gpu-mem-fraction 0.35` |
| 13 | DGX | Conferir o teste: `gpu_energy_kwh` > 0 com `gpu_energy_source` = `nvml_power_sampling`, e o tempo da época | `cat results/*/metrics.json` |
| 14 | planilha | Reservar a GPU exclusiva (3), com o tamanho calculado pelo passo 13 | planilha de escala |
| 15 | DGX | Fase 1 | `bash scripts/dgx.sh -d fase1-pv 3 bash scripts/run_all.sh data/plantvillage --seed 1 --tag final` |

### ⚠️ Disco compartilhado quase cheio

Em 27/09/2026, o `/home` (6,9 TB, compartilhado por todos) estava **100% ocupado, com só 55 GB livres**. Se ele encher, os treinos de **todos** os usuários falham. Cuidados já embutidos no projeto:
- **Download com trava:** o `download_datasets.sh` baixa um dataset por vez, prepara, apaga o bruto e **aborta** se sobrarem menos de 20 GB (`MIN_FREE_GB`).
- **Checkpoints desligados:** os scripts de treino **não guardam os pesos** por padrão (`--save-model` para guardar). Só as 12 execuções de VGG16 somariam ~6 GB.
- **Hábito:** confira `df -h ~` antes de cada bateria e `du -sh ~/tcc/*` para ver o que é seu.

Vale avisar no Discord que o disco está em 100% e perguntar se existe outra área para dados (por exemplo, `/raid` ou `/scratch`).

**Se o passo 8 falhar** (driver 465.19.01, que reporta CUDA 11.3):
- *"unsatisfied condition: cuda>=…"*: o `Dockerfile` já desliga essa verificação. Confira se a imagem foi reconstruída.
- *"driver too old"* ou *"no kernel image is available"*: use o plano B, PyTorch 1.12 com CUDA 11.3, nativo do driver:
  ```bash
  docker build --build-arg BASE=pytorch/pytorch:1.12.1-cuda11.3-cudnn8-runtime -t tcc .
  ```

Em qualquer caso, me mande a saída do `nvidia-smi`.

### `scripts/dgx.sh`: atalho para o `docker run`

```bash
bash scripts/dgx.sh <gpu|cpu> <comando>
```

```bash
bash scripts/dgx.sh -d <nome> <gpu|cpu> <comando>
```

A primeira forma é interativa e remove o container ao sair. A segunda roda em segundo plano; acompanhe com `docker logs -f <nome>`. O atalho:
- deixa só a GPU pedida visível;
- **roda com o seu usuário** (sem isso, os arquivos em `results/` ficariam como root e você não conseguiria apagá-los);
- monta o projeto em `/workspace` e o token do Kaggle só para leitura;
- avisa se a GPU é compartilhada ou exclusiva.

---

## 1. Conectar na DGX

### Opção A: terminal (Linux / macOS / Windows 10+)

O Windows 10/11 já vem com o OpenSSH, então o mesmo comando funciona no PowerShell:

```bash
ssh -o ServerAliveInterval=30 <usuario>@<IP_DA_DGX>
```

- Na **primeira conexão**, confira se o fingerprint exibido é o da tabela acima antes de aceitar (`yes`).
- `ServerAliveInterval=30` evita que a conexão caia por inatividade.

### Opção B: PuTTY (Windows)

1. Baixe e instale o PuTTY a partir de <https://www.chiark.greenend.org.uk/~sgtatham/putty/latest.html>. O primeiro instalador MSI, *Windows Installer* 64-bit x86, costuma servir.
2. Em **Host Name (or IP address)**, digite `<IP_DA_DGX>` e clique em **Open**.
3. Confirme o fingerprint `ssh-ed25519` (`Nhnw87Nx…`).
4. `login as:` → `<usuario>`, depois a senha.

---

## 2. Antes de rodar: regras de uso das GPUs

A planilha de escala define dois regimes:

| GPUs | Regime | Reserva | Limite |
|---|---|---|---|
| **0, 1, 2** | Uso comum, compartilhado | Não precisa | Até ~35–40% de uso da GPU e ~35–40% da memória |
| **3** *(a planilha diz 3 a 7, mas só existem 0–3)* | Uso massivo e exclusivo (treinos longos) | Obrigatória na planilha, com o **seu usuário do Discord** | Pode usar ~100%, mas só no horário reservado |

**Como reservar (GPU 3)**

- A planilha tem uma coluna por **bloco de 2h** (00h, 02h, …, 22h) e uma linha por GPU.
- Escreva o seu usuário do Discord nas células dos blocos desejados.
- Mantenha uma janela de ~7 dias à frente. Adicione dias novos à direita e **oculte, sem apagar,** os dias passados.
- Não exagere na alocação e respeite os horários. Se alguém estiver usando uma GPU sem reserva, avise no Discord (`@everyone`).

**Antes de iniciar um processo**, confira se a GPU está livre:

```bash
nvidia-smi --query-gpu=index,name,utilization.gpu,memory.used,memory.total,power.draw --format=csv
```

### Qual GPU usar em cada etapa do TCC

| Etapa | GPU | Por quê |
|---|---|---|
| Setup, testes, debug, subconjuntos pequenos | 0–2 (sem reserva) | Barato e imediato. Use `--gpu-mem-fraction 0.35` e batch menor |
| WNN (WiSARD), que roda basicamente em CPU | nenhuma / 0–2 | Não justifica reservar GPU exclusiva |
| **Experimentos finais (os que entram no TCC)** | **3, com reserva** | **Obrigatório para a medição de energia** (ver abaixo) |

> ⚠️ **Energia só vale em GPU exclusiva.** O CodeCarbon lê a potência da *placa inteira* via NVML. Numa GPU compartilhada (0–2), o consumo de outras pessoas entra na sua medição e invalida a comparação Red AI × Green AI. Rode os experimentos finais só em GPU reservada, com `--tag final`, e use `--tag debug` (o padrão) no resto. No `summary.csv`, filtre `tag == final`.

---

## 3. Preparar diretórios de resultados

Tudo o que for gerado dentro do container **some quando ele for finalizado**, exceto o que estiver em um diretório mapeado com `-v`.

```bash
mkdir -p ~/resultados
```

Sugestão de organização para o TCC:

```
~/tcc/
├── data/        # datasets (PlantVillage, PlantDoc, FieldPlant, Cassava)
├── src/         # código de treino/avaliação
└── resultados/  # métricas, checkpoints, logs do CodeCarbon
```

---

## 4. Imagens Docker

Liste as imagens já disponíveis na sua conta:

```bash
docker images
```

Se a imagem não existir, o `docker run` baixa automaticamente no primeiro uso.

> 💡 O exemplo original usa `nvidia/cuda:11.1.1-devel`, que é só CUDA, sem PyTorch/TensorFlow. Para o TCC é mais prático usar uma imagem que já tenha o framework, como as do NGC (`nvcr.io/nvidia/pytorch:<tag>`) ou `pytorch/pytorch:<tag>`.

### ⚠️ Escolher a imagem: P100 (Pascal) + driver do servidor

Duas restrições definem quais versões de PyTorch funcionam:

1. **Driver do host.** O `nvidia-smi` mostra a versão no topo. Em 2021 era o `450.36.06`; **em 27/09/2026 é o `465.19.01`** (CUDA 11.3). Portanto a imagem padrão (CUDA 11.8) serve, e o plano B é a PyTorch 1.12 com CUDA 11.3 (ver o `Dockerfile`).
   | Driver no host | Builds de PyTorch que devem funcionar |
   |---|---|
   | ≥ 525 | CUDA 12.x (ex.: `cu121`, `cu124`, `cu126`) |
   | ≥ 450.80 | CUDA 11.x (ex.: `cu118`) |
   | 450.36 (o de 2021) | só imagens com CUDA 11.0. Peça atualização do driver ao administrador |
2. **Suporte à Pascal.** Versões muito novas do CUDA (12.8+/13) e do PyTorch estão deixando de suportar GPUs Pascal (sm_60). Prefira builds `cu118` ou `cu126` a menos que confirme o suporte.

O script do TCC requer **PyTorch ≥ 2.0** e **Python ≥ 3.8**.

**O projeto já traz um `Dockerfile`** com a base `pytorch/pytorch:2.4.1-cuda11.8-cudnn9-runtime`, a opção mais compatível com a P100: funciona com driver ≥ 450.80 e mantém suporte a Pascal. Ele instala o resto das dependências (CodeCarbon, pandas, Kaggle CLI etc.):

```bash
docker build -t tcc .
```

Com driver ≥ 525, também serve uma base CUDA 12.x (até 12.6):

```bash
docker build --build-arg BASE=pytorch/pytorch:2.4.1-cuda12.4-cudnn9-runtime -t tcc .
```

**Teste rápido de compatibilidade** (dentro do container):

```bash
python -c "import torch; print(torch.__version__, torch.version.cuda, torch.cuda.is_available(), torch.cuda.get_device_name(0), torch.cuda.get_arch_list()); print(torch.randn(2,2,device='cuda') @ torch.randn(2,2,device='cuda'))"
```

Se aparecer `sm_60` na lista de arquiteturas e a multiplicação rodar sem erro, a imagem serve.

---

## 5. Rodar um container

### 5.1 Modo interativo (exploração, debug)

```bash
docker run -itd --gpus '"device=2"' --rm --shm-size=1g \
  -v ~/resultados:/resultados \
  nvidia/cuda:11.1.1-devel bash
```

| Flag | Significado |
|---|---|
| `-itd` | interativo + terminal, mas inicia **desconectado** (*detached*) |
| `--gpus '"device=2"'` | usa só a GPU 2 (0–2 compartilhadas; 3 só no horário reservado). Dentro do container ela aparece como GPU `0` |
| `--rm` | remove o container ao finalizar |
| `--shm-size=1g` | memória compartilhada, necessária para DataLoaders com vários *workers* (aumente se der erro) |
| `-v ~/resultados:/resultados` | mapeia a pasta do host para dentro do container |

O comando imprime um **hash** que identifica o container. Para acompanhar:

```bash
docker ps
```

> 💡 Adicione `--name tcc-mobilenet` (por exemplo) para não precisar decorar o hash.

### 5.2 Entrar no container

```bash
docker attach 3892cc0b57df   # ou o --name escolhido
```

⚠️ O terminal **parece travado**. Aperte **Enter duas vezes** e o prompt `root@<id>:/#` aparece.

Dentro do container você é `root`. Para conferir a GPU alocada:

```bash
nvidia-smi
```

### 5.3 Sair sem matar o container (detach)

Pressione **`Ctrl+P`** e depois **`Ctrl+Q`**. Aparece `read escape sequence` e você volta para o host. O container continua rodando, e dá para até deslogar da DGX e voltar depois com `docker attach`.

### 5.4 Finalizar o container

```bash
exit
```

Com `--rm`, o container é removido. Apenas o que está em `/resultados` (mapeado) permanece.

### 5.5 (Sugestão) Rodar treino direto, sem modo interativo

Para experimentos longos, é mais seguro lançar o script diretamente e acompanhar pelos logs:

```bash
docker run -d --name tcc-resnet --gpus '"device=3"' --shm-size=8g \
  -v ~/tcc:/workspace -w /workspace \
  <imagem-pytorch> python src/train.py --data-dir data/plantvillage --model resnet50 --tag final
```

Nesse exemplo a GPU 3 é exclusiva e precisa estar reservada no horário. Numa GPU compartilhada (0–2), troque por `--gpus '"device=1"'` e acrescente `--gpu-mem-fraction 0.35`, deixando o `--tag` no padrão (`debug`).

```bash
docker logs -f tcc-resnet
```

Aqui não se usa `--rm`, para que os logs continuem disponíveis mesmo depois de o treino terminar. Remova o container manualmente com `docker rm tcc-resnet`.

---

## 6. Transferir arquivos

### Opção A: `scp` (Linux / macOS / PowerShell)

Enviar da máquina local para a DGX:

```bash
scp arquivo_local.txt <usuario>@<IP_DA_DGX>:~
```

Enviar uma pasta inteira (ex.: um dataset):

```bash
scp -r ./data <usuario>@<IP_DA_DGX>:~/tcc/
```

Baixar da DGX para o diretório atual (`.`):

```bash
scp <usuario>@<IP_DA_DGX>:~/resultados/arquivo_remoto.txt .
```

### Opção B: WinSCP (Windows, interface gráfica)

1. Baixe em <https://winscp.net/eng/download.php> e instale com as opções padrão.
2. Preencha **Host** `<IP_DA_DGX>`, **Usuário** `<usuario>` e **Senha** (a mesma do SSH), depois clique em **Login**.
3. Na primeira vez, confirme o fingerprint `Nhnw87Nx…`.
4. A tela fica dividida: à **esquerda** a máquina local, à **direita** a DGX. Arraste arquivos ou pastas para copiar.

> 💡 Datasets do Kaggle podem ser baixados **direto na DGX** com a CLI do Kaggle (`pip install kaggle` + token em `~/.kaggle/kaggle.json`), o que evita subir gigabytes pela sua conexão.

---

## 7. Fluxo resumido de um experimento

```mermaid
flowchart TD
    A[Reservar GPU na planilha] --> B[ssh na DGX]
    B --> C[nvidia-smi: GPU livre?]
    C -- não --> A
    C -- sim --> D[Enviar código/dados<br/>scp / WinSCP / kaggle CLI]
    D --> E[docker run com --gpus e -v]
    E --> F[Treino + CodeCarbon]
    F --> G[Resultados em ~/resultados]
    G --> H[Baixar resultados<br/>scp / WinSCP]
    H --> I[Terminou antes? Apague seu nome<br/>dos blocos restantes na planilha]
```

### Checklist

- [ ] Experimento final? GPU 3 reservada na planilha. Debug? GPU 0–2 com `--gpu-mem-fraction 0.35`
- [ ] `nvidia-smi` confirma que a GPU está livre
- [ ] Código e dados atualizados na DGX
- [ ] Container com `--gpus '"device=N"'` da GPU certa
- [ ] Volume `-v` mapeado para salvar resultados
- [ ] `--tag final` só em GPU exclusiva
- [ ] Resultados baixados para a máquina local
- [ ] Container finalizado; blocos não usados liberados na planilha

---

## 8. Planejamento do uso de recursos

### Como a DGX tem sido usada (planilha, jul/2023 → jan/2026)

| Período | Ocupação das GPUs exclusivas (3–7, segundo a planilha) |
|---|---|
| 2º sem. 2023 | ~95% (praticamente lotada) |
| 1º sem. 2024 | ~75% |
| 2º sem. 2024 | ~60% |
| 1º sem. 2025 | ~25% |
| 2º sem. 2025 | ~15–30% (poucos usuários) |
| jan/2026 | ~60% (quatro GPUs presas numa mesma reserva de ~3 semanas) |

- As reservas costumam ser **longas**: mediana de ~7–8 dias seguidos, chegando a 3 semanas.
- A disponibilidade **oscila muito**. Há meses quase livres e semanas com uma única GPU exclusiva sobrando, e a demanda tende a subir perto de prazos de TCC, dissertação e artigos.
- ⚠️ O CSV analisado vai só até **31/01/2026**. Veja a planilha online para a situação atual.

### Estratégia sugerida

1. **Fase de preparação (GPUs 0–2, sem reserva):** montar o ambiente Docker, baixar os datasets, testar o pipeline com subconjuntos e medir **quanto tempo leva uma época** de cada modelo. Essa medida define o tamanho das reservas.
2. **Estimar o orçamento:** `épocas × tempo/época × modelos × datasets × seeds`. Na P100, a expectativa é de minutos por época nos datasets maiores (PlantVillage e Cassava, ~20 mil imagens) e segundos nos menores (PlantDoc). Dá algumas horas por dataset para as 7 CNNs. **Calibre com a medição da fase 1.**
3. **Reservar blocos curtos e objetivos** (ex.: 12–24h por dataset), em vez de semanas. Isso respeita a regra de não exagerar e fica mais fácil de encaixar.
4. **Rodar tudo que é final na mesma GPU exclusiva** (a GPU 3) com `scripts/run_all.sh`, para reduzir a variação entre as placas.
5. **WNN/WiSARD:** roda basicamente em CPU, então não precisa de GPU exclusiva. Documente na metodologia que CNNs e WNNs foram medidas no mesmo servidor, e registre também a energia de CPU.
6. **Repetições:** para ter média e desvio padrão, rode cada configuração final com 3 seeds (`--seed 1`, `2`, `3`) e inclua isso no orçamento.

### Observações para a metodologia

- **Comparação justa:** todas as execuções finais em P100 exclusiva, com o mesmo protocolo de treino.
- **CodeCarbon em container:** a GPU é medida via NVML (placa inteira) e CPU/RAM no modo `process`. Registre isso na metodologia.
- **Consumo ocioso (automático):** os scripts medem 30 s parados antes do treino (`--idle-seconds`) e gravam a energia bruta e a **líquida** (bruta − ociosa × duração). Isso desconta o consumo parado da P100 (~30–35 W) e também o piso que o CodeCarbon **estima** para CPU e RAM quando não consegue ler os sensores, o que acontece no container: nos testes deram ~50 W de CPU e 10 W de RAM mesmo com o processo dormindo. Esse piso é igual para todos os modelos e esconde a diferença entre eles. Reporte as duas energias e use a líquida para comparar modelos.
- **Energia da GPU (P100):** o CodeCarbon atual mede a GPU pelo contador acumulado de energia do NVML, que **não existe na P100** (só a partir da Volta). Na DGX ele registra 0 kWh de GPU, com erros `NVMLError_NotSupported`. Por isso os scripts medem a GPU com um amostrador próprio (`GpuPowerSampler`, em `src/common.py`), que lê a potência instantânea (`nvmlDeviceGetPowerUsage`, o "Pwr:Usage" do `nvidia-smi`) a cada 0,5 s e integra no tempo. O CodeCarbon continua medindo CPU e RAM e fornece o fator de carbono. ⚠️ O `emissions.csv` bruto do CodeCarbon continua com GPU = 0. Os valores corretos estão em `metrics.json` e no `summary.csv` (coluna `gpu_energy_source = nvml_power_sampling`). Isso precisa entrar na metodologia do TCC.
- **Energia de inferência:** a fase de teste lê a potência a cada 1 s e repete a inferência até somar 30 s (`--min-test-seconds`). Sem isso, um modelo leve termina o teste em poucos segundos, com uma ou nenhuma leitura. A acurácia vem da primeira passada; a energia é dada por imagem (`test_energy_per_image_j`).
- **Rastreabilidade:** anote data, horário e GPU física de cada bateria. Dentro do container a GPU aparece como `0`, então o índice real só é visível no host.

---

## Referência rápida

| Ação | Comando |
|---|---|
| Conectar | `ssh -o ServerAliveInterval=30 <usuario>@<IP_DA_DGX>` |
| Ver GPUs | `nvidia-smi` |
| Listar imagens | `docker images` |
| Listar containers ativos | `docker ps` |
| Entrar no container | `docker attach <id>` + Enter 2× |
| Sair sem finalizar | `Ctrl+P`, `Ctrl+Q` |
| Finalizar | `exit` |
| Logs de um container | `docker logs -f <nome>` |
| Upload | `scp arquivo <usuario>@<IP_DA_DGX>:~` |
| Download | `scp <usuario>@<IP_DA_DGX>:~/arquivo .` |
