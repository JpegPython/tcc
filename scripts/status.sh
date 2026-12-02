#!/usr/bin/env bash
# Mostra o andamento dos experimentos na DGX. Rode no host (fora do container),
# na raiz do projeto:
#   bash scripts/status.sh            # container "fase1"
#   bash scripts/status.sh fase3      # outro container
#   watch -n 60 bash scripts/status.sh   # atualiza a cada minuto (Ctrl+C sai)

NAME="${1:-fase1}"
cd "$(dirname "$0")/.." || exit 1
SUMMARY=results/summary.csv
PER_DATASET=24   # 8 modelos x 3 seeds

echo "=== container '$NAME' ==="
STATUS=$(docker ps -a --filter "name=^${NAME}$" --format '{{.Status}}')
if [[ -z "$STATUS" ]]; then
  echo "  não encontrado (nunca iniciado, ou já removido com docker rm)"
else
  echo "  $STATUS"
  [[ "$STATUS" == Exited* ]] && echo "  -> terminou. 'Exited (0)' = sem erro; outro código = veja o log inteiro"
fi

if [[ -n "$STATUS" ]]; then
  echo; echo "=== agora (últimas linhas do log) ==="
  docker logs --tail 40 "$NAME" 2>&1 | grep -v "^\[codecarbon" \
    | grep -E "^=+ |^\[|época|bleaching escolhido|teste:|falhou|Error|Traceback" | tail -6 | sed 's/^/  /'
fi

echo; echo "=== execuções concluídas (tag final) ==="
if [[ -f "$SUMMARY" ]]; then
  awk -F, -v per="$PER_DATASET" '
    NR == 1 { for (i = 1; i <= NF; i++) { if ($i == "tag") t = i; if ($i == "dataset") d = i; if ($i == "train_time_s") s = i }; next }
    t && $t == "final" { n[$d]++; secs[$d] += $s; total++ }
    END {
      if (!total) { print "  nenhuma ainda"; exit }
      for (k in n) printf "  %-20s %3d / %d   (treino somado: %.1f h)\n", k, n[k], per, secs[k] / 3600
      printf "  %-20s %3d\n", "TOTAL", total
    }' "$SUMMARY"
  echo "  última: $(tail -1 "$SUMMARY" | cut -d, -f1)"
else
  echo "  results/summary.csv ainda não existe (nenhuma execução terminou)"
fi

echo; echo "=== GPUs (índice, uso, memória, potência) ==="
nvidia-smi --query-gpu=index,utilization.gpu,memory.used,power.draw --format=csv,noheader | sed 's/^/  /'

echo; echo "=== disco ==="
df -h ~ | tail -1 | awk '{print "  livre: " $4 " de " $2 " (" $5 " usado)"}'
