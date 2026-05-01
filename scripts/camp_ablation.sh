#!/usr/bin/env bash
# CAM++ ablation at anchor: 5 configs × 3 seeds = 15 runs.
set -euo pipefail
REPO="$(cd "$(dirname "$0")/.." && pwd)"
SPLIT=n200_r0.250_dermnet
# Activate your conda env before running this script (e.g., )

cd ${REPO}

run () {
    local gpu=$1; local tag=$2; local seed=$3; shift 3
    local out=${REPO}/runs/camp_${tag}_s${seed}
    local log=${REPO}/runs/camp_${tag}_s${seed}.log
    [ -f ${out}/test.json ] && { echo "[skip] ${tag} s${seed}"; return; }
    mkdir -p ${out}
    echo "[launch] gpu${gpu}  ${tag}  s${seed}  $*"
    CUDA_VISIBLE_DEVICES=${gpu} nohup python src/run_ssl.py \
        --method cam_plus --split ${SPLIT} --out_dir ${out} \
        --total_iters 5000 --warmup_iters 500 --val_every 500 \
        --bs_labeled 16 --mu 4 --num_workers 6 --seed ${seed} "$@" \
        > ${log} 2>&1 &
}

# 5 configs (tag, args)
declare -A CFG
CFG[base]=""
CFG[proto]="--camp_proto"
CFG[dyn]="--camp_dyn"
CFG[rec]="--camp_rec 1.0"
CFG[all]="--camp_proto --camp_dyn --camp_rec 1.0"

# launch in waves of 4 GPUs
JOBS=()
for tag in base proto dyn rec all; do
    for seed in 42 1 2; do
        JOBS+=("${tag}|${seed}|${CFG[$tag]}")
    done
done
GPUS=(4 5 6 7)
i=0
while [ $i -lt ${#JOBS[@]} ]; do
    PIDS=()
    for g in "${GPUS[@]}"; do
        [ $i -ge ${#JOBS[@]} ] && break
        IFS='|' read -r tag seed extra <<< "${JOBS[$i]}"
        run $g $tag $seed $extra
        sleep 3
        PIDS+=($!)
        i=$((i+1))
    done
    wait
    echo "=== wave done ==="
done
echo "=== ALL DONE ==="
