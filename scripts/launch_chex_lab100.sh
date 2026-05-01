#!/usr/bin/env bash
# CheXpert POC labeled_n=100 sweep: 3 methods x 3 seeds = 9 runs.
set -u
cd "$(cd "$(dirname "$0")/.." && pwd)"
source ~/anaconda3/etc/profile.d/conda.sh

mkdir -p runs/chex_lab100

# Shorter run since labeled set is much smaller (overfits faster).
ARGS="--labeled_n 100 --total_iters 4000 --warmup_iters 200 --val_every 500 --num_workers 6"

launch() {
    local gpu=$1; local method=$2; local seed=$3; local tag=$4
    CUDA_VISIBLE_DEVICES=$gpu nohup python src/run_chexpert.py \
        --method "$method" --seed "$seed" \
        --out_dir "runs/chex_lab100/${tag}" $ARGS \
        > "runs/chex_lab100/${tag}.log" 2>&1 &
    echo "launched gpu=$gpu method=$method seed=$seed tag=$tag pid=$!"
    sleep 4
}

# Allocation: 7 SSL runs on GPUs 0-5 + 7, supervised x3 sequential on... well
# we have 8 GPUs. Use 0,1,2 for cam, 3,4,5 for fixmatch, 7 for supervised seq.
launch 0 cam      42 cam_s42
launch 1 cam      43 cam_s43
launch 2 cam      44 cam_s44
launch 3 fixmatch 42 fixmatch_s42
launch 4 fixmatch 43 fixmatch_s43
launch 5 fixmatch 44 fixmatch_s44

# Supervised: short, sequential on GPU 7
{
    cd "$(cd "$(dirname "$0")/.." && pwd)"
    for seed in 42 43 44; do
        CUDA_VISIBLE_DEVICES=7 python src/run_chexpert.py \
            --method supervised --seed "$seed" \
            --out_dir "runs/chex_lab100/supervised_s${seed}" $ARGS
    done
} > runs/chex_lab100/supervised_all.log 2>&1 &
echo "launched gpu=7 supervised x3 sequential pid=$!"

sleep 8
nvidia-smi --query-gpu=index,memory.used --format=csv,noheader
