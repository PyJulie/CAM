#!/bin/bash
# Robust 4-GPU rotating sweep using bash built-in `wait -n`.
# No PID tracking — `wait -n` blocks until any child finishes, eliminating
# stale-PID race conditions that caused multiple runs to land on GPU 0.

set -uo pipefail
source /home/julie/anaconda3/etc/profile.d/conda.sh
conda activate unissl
cd /mnt/sdc/julie/projects/UniSSL

# All 14 eye methods at consistent bs=16 mu=2 (RetFound ViT-L 24GB constraint).
# Old runs (with possibly different bs) are moved to runs_eye_backup/.
EYE_METHODS=(supervised pseudo_label pi_model mean_teacher vat uda mixmatch
             fixmatch flexmatch freematch openmatch ussl4mic realistic
             cam openssc)
EYE_SETTINGS=(none amdnet23 odir)
SKIN_SETTINGS=(n100_r0.250_dermnet n200_r0.000_dermnet n200_r0.100_dermnet \
               n200_r0.250_derm7pt n200_r0.250_dermnet n200_r0.250_none \
               n200_r0.250_pad_ufes_20 n200_r0.498_dermnet n500_r0.250_dermnet)
SEEDS=(42 1 2)

# ---- Build queue: list of "modal|method|setting|seed" entries
QUEUE=()
for m in "${EYE_METHODS[@]}"; do
  for s in "${EYE_SETTINGS[@]}"; do
    for sd in "${SEEDS[@]}"; do
      OUT="runs/ssl_${m}_eye_n100_${s}_s${sd}"
      [ -f "${OUT}/test.json" ] && continue
      QUEUE+=("eye|${m}|${s}|${sd}")
    done
  done
done
for s in "${SKIN_SETTINGS[@]}"; do
  for sd in "${SEEDS[@]}"; do
    OUT="runs/ssl_openssc_${s}_s${sd}"
    [ -f "${OUT}/test.json" ] && continue
    QUEUE+=("skin|openssc|${s}|${sd}")
  done
done
# (openssc on eye is included in EYE_METHODS above)
TOTAL=${#QUEUE[@]}
echo "Total runs to launch: $TOTAL"
echo "Slots: 4 (GPU 0,1,2,3)"

# Round-robin GPU pool
GPUS=(0 1 2 3)
SLOT_GPU=()  # slot index -> gpu id; we recycle as wait -n returns

run_one() {
  local entry="$1" gpu="$2"
  IFS='|' read -r modal m s sd <<< "$entry"
  if [ "$modal" = "skin" ]; then
    OUT="runs/ssl_${m}_${s}_s${sd}"
    LOG="runs/sweep_${m}_${s}_s${sd}.log"
    SPLIT="$s"; BB="panderm"
    # Skin baselines (cam, fixmatch, etc.) were trained with bs_labeled=16, mu=4
    # (unlabeled batch = 64). Match this exactly for OpenSSC apples-to-apples.
    EXTRA_ARGS=(--bs_labeled 16 --mu 4 --num_classes 4)
  else
    OUT="runs/ssl_${m}_eye_n100_${s}_s${sd}"
    LOG="runs/sweep_${m}_eye_${s}_s${sd}.log"
    SPLIT="eye_n100_${s}"; BB="retfound"
    # RetFound ViT-L is ~3x bigger; default 32+128 batch OOMs on a 24 GiB GPU
    # for methods that single-pass the whole batch (pseudo_label, etc.).
    # Halve labeled batch to keep total batch tractable.
    # Even bs=16 mu=2 fragments toward OOM at 5000 iters with cat-into-one-forward
    # methods (pseudo_label/pi_model/fixmatch). Use bs=8 mu=2 for full safety.
    EXTRA_ARGS=(--bs_labeled 8 --mu 2 --num_classes 5)
  fi
  echo "[GPU $gpu] $entry -> $OUT"
  CUDA_VISIBLE_DEVICES="$gpu" \
  PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
  python src/run_ssl.py \
      --method "$m" --split "$SPLIT" --seed "$sd" \
      --backbone "$BB" --gpu 0 \
      --out_dir "$OUT" \
      --cam_alpha 0.75 \
      "${EXTRA_ARGS[@]}" \
      > "$LOG" 2>&1
}

# Initial fill: launch one job per GPU as background children
i=0
declare -A PID_TO_GPU
for gpu in "${GPUS[@]}"; do
  if [ $i -ge $TOTAL ]; then break; fi
  run_one "${QUEUE[$i]}" "$gpu" &
  PID_TO_GPU[$!]=$gpu
  i=$((i+1))
  sleep 8   # stagger CUDA init
done

# Drain: every time a child exits, launch the next queue entry on its freed GPU
while [ $i -lt $TOTAL ]; do
  wait -n
  done_pid=$!  # last completed; we don't actually need this
  # Find which GPU just freed up: scan PID_TO_GPU for not-alive PIDs
  freed_gpu=""
  for pid in "${!PID_TO_GPU[@]}"; do
    if ! kill -0 "$pid" 2>/dev/null; then
      freed_gpu="${PID_TO_GPU[$pid]}"
      unset 'PID_TO_GPU[$pid]'
      break
    fi
  done
  if [ -z "$freed_gpu" ]; then
    # Shouldn't happen, but safety: spin until something frees
    sleep 10; continue
  fi
  run_one "${QUEUE[$i]}" "$freed_gpu" &
  PID_TO_GPU[$!]=$freed_gpu
  i=$((i+1))
  sleep 4
done

# Wait for all remaining
wait
echo "ALL DONE ($TOTAL runs)"
