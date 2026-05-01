#!/usr/bin/env bash
# Supervised-only baseline at anchor setting: LoRA vs full-FT comparison.
# Run from repo root: bash scripts/run_supervised_baseline.sh [lora|full]
#
# This mirrors PanDerm's official finetune_train.sh (same bs / lr / schedule /
# augmentations), only swapping:
#   - model: PanDerm_Base_FT (ViT-B) instead of Large
#   - nb_classes: 4 (our known-class test set)
#   - csv_path / root_path: our exported anchor split
#   - seed: 42
#   - lora_rank: 0 (full-FT) or 8 (LoRA)

set -euo pipefail

MODE="${1:-full}"           # full | lora
SPLIT="${2:-n200_r0.250_dermnet}"
SEED="${3:-42}"
GPU="${GPU:-0}"

REPO_ROOT="$(cd "$(dirname "$0")/.." && pwd)"
CKPT="${REPO_ROOT}/checkpoints/panderm_base.pth"
CSV="${REPO_ROOT}/data/csv/${SPLIT}.csv"
ROOT="${REPO_ROOT}/datasets/"
OUT="${REPO_ROOT}/runs/baseline_${MODE}_${SPLIT}_s${SEED}"

if [[ "$MODE" == "lora" ]]; then
    LORA_RANK=8
else
    LORA_RANK=0
fi

mkdir -p "${OUT}"
cd "${REPO_ROOT}/third_party/PanDerm/classification"

export WANDB_MODE=disabled
CUDA_VISIBLE_DEVICES="${GPU}" python run_class_finetuning.py \
    --model PanDerm_Base_FT \
    --pretrained_checkpoint "${CKPT}" \
    --nb_classes 4 \
    --batch_size 128 \
    --lr 5e-4 \
    --update_freq 1 \
    --warmup_epochs 10 \
    --epochs 50 --layer_decay 0.65 --drop_path 0.2 \
    --weight_decay 0.05 --mixup 0.8 --cutmix 1.0 \
    --weights \
    --monitor acc \
    --sin_pos_emb \
    --no_auto_resume \
    --exp_name "UniSSL_${MODE}_${SPLIT}" \
    --imagenet_default_mean_and_std \
    --wandb_name "UniSSL_${MODE}_${SPLIT}_s${SEED}" \
    --output_dir "${OUT}" \
    --csv_path "${CSV}" \
    --root_path "${ROOT}" \
    --seed "${SEED}" \
    --lora_rank "${LORA_RANK}" \
    --TTA
