#!/bin/bash
# Sweep the 9 missing SSL baselines on the eye benchmark to match dermatology coverage.
# 9 methods × 3 settings × 3 seeds = 81 runs, 4 GPU parallel.

set -uo pipefail
# Activate your conda env before running this script (e.g., )

cd "$(cd "$(dirname "$0")/.." && pwd)"

METHODS=(pseudo_label pi_model mean_teacher vat uda flexmatch freematch openmatch realistic)
SETTINGS=(none amdnet23 odir)
SEEDS=(42 1 2)

GPU_COUNT=4
declare -A GPU_PIDS
RUN_LIST=()
for m in "${METHODS[@]}"; do
  for s in "${SETTINGS[@]}"; do
    for sd in "${SEEDS[@]}"; do
      OUT="runs/ssl_${m}_eye_n100_${s}_s${sd}"
      if [ -f "${OUT}/test.json" ]; then
        echo "skip ${OUT} (already exists)"
        continue
      fi
      RUN_LIST+=("${m}|${s}|${sd}")
    done
  done
done

echo "Total runs to launch: ${#RUN_LIST[@]}"

next_gpu() {
  while true; do
    for g in 0 1 2 3; do
      pid=${GPU_PIDS[$g]:-}
      if [ -z "$pid" ] || ! kill -0 "$pid" 2>/dev/null; then
        echo "$g"
        return
      fi
    done
    sleep 30
  done
}

for entry in "${RUN_LIST[@]}"; do
  IFS='|' read -r m s sd <<< "$entry"
  G=$(next_gpu)
  OUT="runs/ssl_${m}_eye_n100_${s}_s${sd}"
  LOG="runs/eye_sweep_${m}_${s}_s${sd}.log"
  echo "[GPU $G] launching $m / $s / s$sd"
  CUDA_VISIBLE_DEVICES=$G nohup python src/run_ssl.py \
    --method "$m" --split "eye_n100_${s}" --seed "$sd" \
    --backbone retfound --gpu 0 \
    --out_dir "$OUT" \
    > "$LOG" 2>&1 &
  GPU_PIDS[$G]=$!
  sleep 5
done

# Wait for last batch
for g in 0 1 2 3; do
  pid=${GPU_PIDS[$g]:-}
  if [ -n "$pid" ]; then wait "$pid" 2>/dev/null || true; fi
done
echo "all done"
