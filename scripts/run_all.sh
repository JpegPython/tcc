#!/usr/bin/env bash
# Roda todos os modelos (7 CNNs + WiSARD) sobre um dataset, em sequência, na mesma GPU.
#
# Uso (dentro do container):
#   bash scripts/run_all.sh data/plantvillage [argumentos extras do train.py]
#
# Exemplo:
#   bash scripts/run_all.sh data/plantdoc --epochs 30 --batch-size 64

set -euo pipefail

DATA_DIR="${1:?informe a pasta do dataset}"
shift

MODELS=(
  vgg16
  resnet50
  resnet18
  mobilenet_v3_large
  mobilenet_v2
  mobilenet_v3_small
  squeezenet1_1
)

for model in "${MODELS[@]}"; do
  echo "=================== $model ==================="
  python src/train.py --data-dir "$DATA_DIR" --model "$model" "$@" \
    || echo "!!! $model falhou, seguindo para o próximo"
done

echo "=================== wisard ==================="
# Configuração padrão da WiSARD (a busca de tuple-size/resolução/cor é feita na fase 3).
# Repassa só os argumentos que o train_wnn.py entende.
WNN_ARGS=()
while [[ $# -gt 0 ]]; do
  case "$1" in
    --seed|--tag|--output-dir|--country|--gpu-mem-fraction|--cpu-threads|--dataset-name|--idle-seconds|--min-test-seconds|--min-class-images)
      WNN_ARGS+=("$1" "$2"); shift 2 ;;
    --save-model)
      WNN_ARGS+=("$1"); shift ;;
    *) shift ;;
  esac
done
python src/train_wnn.py --data-dir "$DATA_DIR" ${WNN_ARGS[@]+"${WNN_ARGS[@]}"} \
  || echo "!!! wisard falhou"

echo "Resumo em results/summary.csv"
