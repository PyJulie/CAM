#!/usr/bin/env bash
# CheXpert lab=200 sweep: 6 methods x 3 seeds = 18 runs.
# Methods: cam, fixmatch, supervised (vanilla) + openmatch, ussl4mic, realistic_ssl (OOD-aware).
# Smaller batch (bs=16, mu=4) — multiple users on cluster.
set -u
cd "$(cd "$(dirname "$0")/.." && pwd)"
source ~/anaconda3/etc/profile.d/conda.sh

mkdir -p runs/chex_lab200

ARGS="--labeled_n 200 --total_iters 4000 --warmup_iters 200 --val_every 500 --bs_labeled 16 --mu 4 --num_workers 6"

# 7 GPUs available, 18 runs → distribute as queues per GPU
queue() {
    local gpu=$1; shift
    {
        for spec in "$@"; do
            method=${spec%%:*}; seed=${spec##*:}
            tag="${method}_s${seed}"
            CUDA_VISIBLE_DEVICES=$gpu python src/run_chexpert.py \
                --method "$method" --seed "$seed" \
                --out_dir "runs/chex_lab200/${tag}" $ARGS \
                > "runs/chex_lab200/${tag}.log" 2>&1
        done
    } &
    echo "queue gpu=$gpu pid=$! tasks=$@"
}

# Heavy methods (openmatch, ussl4mic, realistic_ssl) get 1 each (3 seeds each)
queue 0  openmatch:42      openmatch:43      openmatch:44
queue 1  ussl4mic:42       ussl4mic:43       ussl4mic:44
queue 2  realistic_ssl:42  realistic_ssl:43  realistic_ssl:44

# Light methods packed
queue 3  cam:42       cam:43       cam:44
queue 4  fixmatch:42  fixmatch:43  fixmatch:44

# Supervised: very fast (~10 min each), pack on one GPU
queue 5  supervised:42 supervised:43 supervised:44

sleep 8
nvidia-smi --query-gpu=index,memory.used --format=csv,noheader
