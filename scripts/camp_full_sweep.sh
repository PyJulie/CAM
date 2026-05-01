#!/usr/bin/env bash
# CAM++ (proto_fallback only) on all 9 settings × 3 seeds = 27 runs.
set -euo pipefail
REPO="$(cd "$(dirname "$0")/.." && pwd)"
# Activate your conda env before running this script (e.g., )

cd ${REPO}

SPLITS=(n200_r0.250_none n200_r0.250_derm7pt n200_r0.250_pad_ufes_20 n200_r0.250_dermnet n100_r0.250_dermnet n500_r0.250_dermnet n200_r0.000_dermnet n200_r0.100_dermnet n200_r0.498_dermnet)
SEEDS=(42 1 2)
GPUS=(4 5 6 7)

JOBS=()
for sp in "${SPLITS[@]}"; do
  for sd in "${SEEDS[@]}"; do
    JOBS+=("${sp}|${sd}")
  done
done

run() {
    local gpu=$1; local sp=$2; local sd=$3
    local out=${REPO}/runs/ssl_cam_plus_${sp}_s${sd}
    local log=${REPO}/runs/ssl_cam_plus_${sp}_s${sd}.log
    [ -f ${out}/test.json ] && { echo "[skip] ${sp} s${sd}"; return; }
    mkdir -p ${out}
    CUDA_VISIBLE_DEVICES=${gpu} nohup python src/run_ssl.py \
        --method cam_plus --split ${sp} --out_dir ${out} \
        --camp_proto \
        --total_iters 5000 --warmup_iters 500 --val_every 500 \
        --bs_labeled 16 --mu 4 --num_workers 6 --seed ${sd} \
        > ${log} 2>&1 &
}

i=0
while [ $i -lt ${#JOBS[@]} ]; do
    for g in "${GPUS[@]}"; do
        [ $i -ge ${#JOBS[@]} ] && break
        IFS='|' read -r sp sd <<< "${JOBS[$i]}"
        echo "[launch] gpu${g}  ${sp}  s${sd}"
        run $g $sp $sd
        sleep 3
        i=$((i+1))
    done
    wait
    echo "=== wave done (i=$i) ==="
done
echo "=== ALL DONE ==="
