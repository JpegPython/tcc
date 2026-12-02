#!/usr/bin/env bash
# Baixa, prepara e limpa os datasets, UM POR VEZ, com trava de espaço em disco.
# Rode na DGX, na raiz do projeto, de preferência pelo container:
#   bash scripts/dgx.sh -d download cpu bash scripts/download_datasets.sh
#
# ⚠️ O /home da DGX é compartilhado e estava 100% cheio (55 GB livres em 27/09/2026).
# Se o disco encher, os treinos de TODOS os usuários falham. Por isso:
#   - antes de cada dataset, confere o espaço livre e ABORTA se, depois do
#     download, sobrarem menos de MIN_FREE_GB (padrão 20 GB);
#   - logo após preparar, apaga o bruto em raw/ (as imagens em data/ são hard
#     links, então continuam existindo). Use KEEP_RAW=1 para manter o bruto.
#
# Pré-requisitos (uma vez só):
#   1. Token do Kaggle (kaggle.com → Settings → API → Create New Token):
#      - formato novo (KGAT_...): salvo em ~/.kaggle/access_token, com chmod 600;
#      - formato antigo: ~/.kaggle/kaggle.json, com chmod 600.
#   2. Cassava é uma COMPETIÇÃO: aceite as regras antes em
#      https://www.kaggle.com/competitions/cassava-leaf-disease-classification/rules
#
# Uso:
#   bash scripts/download_datasets.sh              # todos
#   bash scripts/download_datasets.sh plantdoc     # só um

set -euo pipefail

# Token novo do Kaggle (KGAT_...): o dgx.sh monta ~/.kaggle em /kaggle, mas o
# cliente procura ~/.kaggle (que no container é /workspace/.kaggle). Exportamos
# só dentro deste processo; passar com `docker run -e` deixaria o token visível
# no `docker inspect` para outros usuários da DGX.
TOKEN_FILE="${KAGGLE_CONFIG_DIR:-$HOME/.kaggle}/access_token"
if [[ -z "${KAGGLE_API_TOKEN:-}" && -f "$TOKEN_FILE" ]]; then
  KAGGLE_API_TOKEN="$(tr -d '[:space:]' < "$TOKEN_FILE")"
  export KAGGLE_API_TOKEN
fi

MIN_FREE_GB="${MIN_FREE_GB:-20}"

# Pico estimado de uso em disco de cada download (zip + extração), em GB
# (medido na DGX em 17/11/2026: plantvillage 0,66 GB, plantdoc 0,88 GB, fieldplant 5,5 GB zipados)
declare -A PEAK_GB=([plantvillage]=2 [plantdoc]=3 [fieldplant]=12 [cassava]=9)

free_gb() { df -BG --output=avail . | tail -1 | tr -dc '0-9'; }

check_space() {  # nome
  local free need
  free=$(free_gb)
  need=$(( PEAK_GB[$1] + MIN_FREE_GB ))
  echo "espaço livre: ${free} GB | necessário para $1: ~${PEAK_GB[$1]} GB + margem de ${MIN_FREE_GB} GB"
  if (( free < need )); then
    echo "!!! ABORTANDO $1: sobrariam menos de ${MIN_FREE_GB} GB no disco compartilhado." >&2
    echo "    Libere espaço, peça ao administrador outro disco, ou rode com MIN_FREE_GB menor (com cuidado)." >&2
    exit 1
  fi
}

finish() {  # nome: prepara e apaga o bruto
  python scripts/prepare_datasets.py "$1"
  if [[ "${KEEP_RAW:-0}" != 1 ]]; then
    rm -rf "raw/$1"
    echo "bruto raw/$1 apagado (data/$1 continua com as imagens)"
  fi
  echo "espaço livre agora: $(free_gb) GB"
}

download_dataset() {  # nome, slug do kaggle
  echo; echo "=== $1 ($2) ==="
  check_space "$1"
  mkdir -p "raw/$1"
  kaggle datasets download -d "$2" -p "raw/$1" --unzip
  finish "$1"
}

download_cassava() {
  echo; echo "=== cassava (competição) ==="
  check_space cassava
  mkdir -p raw/cassava
  kaggle competitions download -c cassava-leaf-disease-classification -p raw/cassava
  unzip -q -n raw/cassava/cassava-leaf-disease-classification.zip -d raw/cassava \
    -x "train_tfrecords/*" "test_tfrecords/*"   # tfrecords não são usados
  rm -f raw/cassava/cassava-leaf-disease-classification.zip
  finish cassava
}

TARGET="${1:-all}"
# do menor para o maior: se o espaço acabar, os pequenos já estão prontos
[[ "$TARGET" == all || "$TARGET" == plantvillage ]] && download_dataset plantvillage emmarex/plantdisease
[[ "$TARGET" == all || "$TARGET" == plantdoc ]]     && download_dataset plantdoc abdulhasibuddin/plant-doc-dataset
[[ "$TARGET" == all || "$TARGET" == fieldplant ]]   && download_dataset fieldplant bloox2/fieldplant
[[ "$TARGET" == all || "$TARGET" == cassava ]]      && download_cassava

echo
echo "Pronto. Espaço livre final: $(free_gb) GB. Resumo por classe em data/<dataset>/stats.json"
