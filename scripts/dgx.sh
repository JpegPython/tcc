#!/usr/bin/env bash
# Roda um comando dentro do container do TCC, na DGX, com os parâmetros certos.
#
# Uso (na raiz do projeto, na DGX):
#   bash scripts/dgx.sh <gpu|cpu> <comando...>             interativo, remove ao sair
#   bash scripts/dgx.sh -d <nome> <gpu|cpu> <comando...>   em segundo plano (treinos longos)
#
# Exemplos:
#   bash scripts/dgx.sh cpu bash scripts/download_datasets.sh
#   bash scripts/dgx.sh 1 python src/train.py --data-dir data/plantdoc --model mobilenet_v3_small --epochs 1 --gpu-mem-fraction 0.35
#   bash scripts/dgx.sh -d fase1-pv 3 bash scripts/run_all.sh data/plantvillage --seed 1 --tag final
#   docker logs -f fase1-pv
#
# O que ele garante:
#   - só a GPU pedida fica visível (dentro do container ela aparece como GPU 0);
#   - os arquivos criados em results/ e data/ ficam com o SEU usuário no host
#     (no Docker rootless da DGX, o "root" do container É o seu usuário; em
#     Docker comum, roda com --user para não criar arquivos de root);
#   - o projeto inteiro fica montado em /workspace (código, dados, resultados);
#   - o token do Kaggle (~/.kaggle) é montado só para leitura.

set -euo pipefail

if [[ "${1:-}" == "-d" ]]; then
  MODE=(-d --name "$2")   # sem --rm: os logs continuam em `docker logs` após terminar
  shift 2
else
  MODE=(-it --rm)
fi

TARGET="${1:?informe a GPU (0-7) ou 'cpu'}"
shift
[[ $# -gt 0 ]] || { echo "informe o comando a rodar" >&2; exit 1; }

GPU_ARGS=()
if [[ "$TARGET" != "cpu" ]]; then
  GPU_ARGS=(--gpus "\"device=$TARGET\"")
  if (( TARGET <= 2 )); then
    echo "Aviso: GPU $TARGET é compartilhada (0-2): use --gpu-mem-fraction 0.35 e --tag debug." >&2
  else
    echo "Aviso: GPU $TARGET é a exclusiva: confirme a sua reserva na planilha." >&2
  fi
fi

KAGGLE_ARGS=()
[[ -d "$HOME/.kaggle" ]] && KAGGLE_ARGS=(-v "$HOME/.kaggle:/kaggle:ro")

# Docker rootless (o caso da DGX): o uid 0 do container é mapeado para o SEU
# usuário no host, então NÃO se usa --user. Com --user, o processo viraria um
# subuid sem nome no host, sem acesso aos seus arquivos (ex.: o token do Kaggle)
# e criando arquivos que você não consegue apagar. Em Docker comum (daemon como
# root), --user evita arquivos de root no projeto.
USER_ARGS=()
if ! docker info --format '{{.SecurityOptions}}' 2>/dev/null | grep -q rootless; then
  USER_ARGS=(--user "$(id -u):$(id -g)")
fi

exec docker run "${MODE[@]}" ${GPU_ARGS[@]+"${GPU_ARGS[@]}"} \
  --shm-size=8g \
  ${USER_ARGS[@]+"${USER_ARGS[@]}"} \
  -v "$PWD:/workspace" \
  ${KAGGLE_ARGS[@]+"${KAGGLE_ARGS[@]}"} \
  "${IMAGE:-tcc}" "$@"
