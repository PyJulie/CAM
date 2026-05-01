# Universal Semi-Supervised Medical Image Classification under Distribution Shift

Official code for *"Universal Semi-Supervised Medical Image Classification under Distribution Shift"* — proposing **Confidence-Aware Mixup (CAM)**, a minimal universal-SSL method that combines a max-entropy soft target with standard MixUp, with no auxiliary OOD detector, no prototype memory, and no contrastive head.

This release contains everything needed to reproduce the paper's results: training, test evaluation, and dataset preprocessing. Hyperparameter-search scripts and post-hoc analysis are not included.

---

## Contents

```
src/                            Core library
├── run_ssl.py                  Single-label SSL entry (skin / eye)
├── run_chexpert.py             Multi-label CheXpert SSL entry
├── ssl_train.py                Generic SSL training loop with eval
├── ssl_data.py                 Skin/eye loaders (universal-SSL split)
├── chexpert_data.py            CheXpert multi-label loader (U-Ignore)
├── chexpert_methods.py         Multi-label SSL adaptations
├── ssl_methods/                27 method implementations
│   ├── cam.py                  Confidence-Aware Mixup (ours)
│   ├── cam_plus.py             CAM with prototype-distance fallback
│   ├── supervised.py           Labeled-only baseline
│   ├── supervised_mixup.py / supervised_cutmix.py / supervised_fmix.py /
│   │   supervised_manifold_mixup.py        Labeled-only MixUp variants
│   ├── raw_softmax_mixup.py    Labeled × unlabeled MixUp, raw-softmax target
│   ├── pseudo_label.py, pi_model.py, mean_teacher.py, vat.py, mixmatch.py,
│   │   uda.py, fixmatch.py, flexmatch.py, freematch.py,
│   │   iomatch.py, openmatch.py, ussl4mic.py, openssc.py,
│   │   realistic_aaai25.py
│   │                                       14 published SSL baselines
│   ├── ccc.py, dpso.py, oan.py, recaux.py  Auxiliary-mechanism counterparts
│   └── base.py                             Method ABC + SSLBatch dataclass
├── retfound_backbone.py        RetFound DINOv2 ViT-L loader
├── lora_utils.py               LoRA wrappers (optional)
└── fix_derm7pt_paths.py        Data-path repair utility (preprocessing)

scripts/                        Training drivers used in the paper.
├── camp_full_sweep.sh          Skin sweep across 9 settings × 3 seeds
├── camp_ablation.sh            Skin counterpart-mechanism ablation
├── sweep_eye_baselines.sh      Ophthalmology baselines (4-GPU rotation)
├── sweep_v2.sh                 Combined eye + OpenSSC sweep (4-GPU rotation)
├── launch_chex_lab100.sh       CheXpert n=100
├── launch_chex_lab200.sh       CheXpert n=200
├── run_supervised_baseline.sh  Strong supervised baseline (PanDerm finetune)
└── sweep.py                    GPU-queue orchestrator (helper)

configs/datasets.yaml           Dataset roots and label maps
data/build_splits.py            Generate skin splits
data/build_eye_splits.py        Generate eye splits
data/csv/                       Source label CSVs (per-image train/val/test)
```

---

## Setup

### Conda environment

```bash
conda create -n unissl python=3.10 -y
conda activate unissl
pip install -r requirements.txt
```

### Foundation backbones

Place pretrained checkpoints under `checkpoints/`:

| Backbone        | Required for | Source |
|-----------------|--------------|--------|
| PanDerm Base ViT-B/16 | dermatology | https://github.com/SiyuanYan1/PanDerm |
| RetFound DINOv2-MEH ViT-L | ophthalmology | https://github.com/rmaphoh/RETFound_MAE |
| ImageNet ViT-B/16 (torchvision) | CheXpert | downloaded automatically |

Place them as `checkpoints/panderm_base.pth` and `checkpoints/RETFound_dinov2_meh.pth`. Override paths in `configs/datasets.yaml` if you put them elsewhere.

### Datasets

Datasets must be downloaded separately under `datasets/` (skin/eye) and a path of your choice for CheXpert.

#### Dermatology (5 datasets)

| Dataset | Role | Download |
|---------|------|----------|
| **ISIC-2019** | labeled + ID unlabeled | https://challenge.isic-archive.com/data/#2019 (Training_Input + Test_Input) |
| **Derm7pt** | OOD external pool A | http://derm.cs.sfu.ca/ (request access) |
| **PAD-UFES-20** | OOD external pool B | https://data.mendeley.com/datasets/zr7vgbcyr2/1 |
| **DermNet** | OOD external pool C | https://www.kaggle.com/datasets/shubhamgoel27/dermnet (mirror; original at https://dermnetnz.org) |

After downloading, place under `datasets/`:
```
datasets/
├── isic2019/
│   ├── ISIC_2019_Training_Input/    *.jpg
│   ├── ISIC_2019_Training_GroundTruth.csv
│   └── ISIC_2019_Test_Input/        *.jpg
├── derm7pt/                         (Derm7pt directory tree)
├── pad_ufes_20/                     (PAD-UFES-20 imgs_part_*)
└── dermnet/                         (DermNet train/test class subdirs)
```

If Derm7pt's image filenames don't match its CSV, run `python src/fix_derm7pt_paths.py` once.

#### Ophthalmology (3 datasets)

| Dataset | Role | Download |
|---------|------|----------|
| **APTOS-2019** | labeled + ID unlabeled | https://www.kaggle.com/c/aptos2019-blindness-detection/data |
| **AMDNet23** | OOD external pool A | https://amd.grand-challenge.org/ (challenge data) |
| **ODIR** | OOD external pool B | https://odir2019.grand-challenge.org/ |

```
datasets_eye/
├── aptos2019/
│   ├── train/{anodr,bmilddr,cmoderatedr,dseveredr,eproliferativedr}/*.png
│   ├── val/...
│   └── test/...
├── amdnet23/{train,valid,AMD_Grading}/...
└── odir/...
```

#### CheXpert

Download CheXpert v1.0-small (small version, 11GB) from https://stanfordmlgroup.github.io/competitions/chexpert/ (registration required). Set `CHEXPERT_ROOT` env var to its location:

```bash
export CHEXPERT_ROOT=/path/to/CheXpert-v1.0-small
```

---

## Reproduction

### Step 1: Generate splits

```bash
python data/build_splits.py        # writes data/splits/*.json (9 skin settings)
python data/build_eye_splits.py    # writes data/splits_eye/*.json (3 eye settings)
```

The split JSONs pin exact training/val/test partitions used in the paper.

### Step 2: Train all methods

The full paper requires:
- **Dermatology**: 9 settings × 19 methods × 3 seeds = 513 runs (~25 min each on a single 4090 GPU; ~3.5 days serially or ~1 day with 4-GPU parallel)
- **Ophthalmology**: 3 settings × 13 methods × 3 seeds = 117 runs (~25 min each)
- **CheXpert**: 2 budgets × 5 methods × 3 seeds = 30 runs (~30 min each, larger images)

Sweep launchers (4-GPU parallel rotation):

```bash
# Dermatology
bash scripts/camp_full_sweep.sh         # main skin sweep
bash scripts/camp_ablation.sh           # counterpart-mechanism ablation rows

# Ophthalmology
bash scripts/sweep_eye_baselines.sh     # baseline coverage
bash scripts/sweep_v2.sh                # extended sweep (incl. OpenSSC)

# CheXpert (set CHEXPERT_ROOT first)
bash scripts/launch_chex_lab100.sh
bash scripts/launch_chex_lab200.sh

# Strong supervised reference (single setting)
bash scripts/run_supervised_baseline.sh full n200_r0.250_dermnet 42
```

Each launcher writes per-run output to `runs/<run_name>/{best.pth, history.json, test.json, train.log}`.

### Step 3: Test-set evaluation

`test.json` (test BAcc / Acc / F1 / AUC) is written automatically at the end
of each training run; this is the data plotted in the paper tables.

### Step 4: Single-method quick run

To train one method on one setting at one seed (~25 min on a single GPU):

```bash
python src/run_ssl.py \
    --method cam \
    --split n200_r0.250_dermnet \
    --seed 42 \
    --backbone panderm \
    --out_dir runs/ssl_cam_n200_r0.250_dermnet_s42 \
    --gpu 0
```

For CheXpert:

```bash
python src/run_chexpert.py \
    --method cam --labeled_n 200 --seed 42 \
    --out_dir runs/chex_lab200/cam_s42 \
    --total_iters 4000 --gpu 0
```

---

## CAM in 20 lines

```python
# Soft target from weak augmentation, no gradient
with torch.no_grad():
    p_w = softmax(model(x_u_weak))
    rho = p_w.max(dim=-1).values
    w   = ((rho - 1/C) / (1 - 1/C)).clamp(0, 1)
    y_tilde = w[:, None] * one_hot(p_w.argmax(-1), C) + (1 - w)[:, None] * (1.0/C)

# Standard MixUp with the soft target as the unlabeled side
lam = max(Beta(alpha, alpha), 1 - Beta(alpha, alpha))   # keep labeled dominant
x_mix = lam * x_l + (1 - lam) * x_u_strong
y_mix = lam * one_hot(y_l, C) + (1 - lam) * y_tilde

logits = model(x_mix)
loss   = ce_loss(model(x_l), y_l) + lambda_u * cross_entropy_soft(logits, y_mix)
```

Two SSL hyperparameters: MixUp `alpha=0.75` and unlabeled-loss weight `lambda_u=1.0` (single-label) / `lambda_u=2.0` (multi-label CheXpert, to match per-cell BCE gradient scale).

---

## Baseline implementations

All 13 published SSL baselines are reimplemented in `src/ssl_methods/` to share the same training loop and data preprocessing as CAM, ensuring apples-to-apples comparison. Original references and reference implementations:

| Method | Paper | Reference implementation |
|--------|-------|--------------------------|
| Pseudo-Label | Lee, ICMLW 2013 | (no canonical repo) |
| Π-Model | Laine & Aila, ICLR 2017 | https://github.com/CuriousAI/temporal-ensembling |
| Mean Teacher | Tarvainen & Valpola, NeurIPS 2017 | https://github.com/CuriousAI/mean-teacher |
| VAT | Miyato et al., TPAMI 2018 | https://github.com/takerum/vat_tf |
| MixMatch | Berthelot et al., NeurIPS 2019 | https://github.com/google-research/mixmatch |
| UDA | Xie et al., NeurIPS 2020 | https://github.com/google-research/uda |
| FixMatch | Sohn et al., NeurIPS 2020 | https://github.com/google-research/fixmatch |
| FlexMatch | Zhang et al., NeurIPS 2021 | https://github.com/TorchSSL/TorchSSL |
| FreeMatch | Wang et al., ICLR 2023 | https://github.com/microsoft/Semi-supervised-learning |
| OpenMatch | Saito et al., NeurIPS 2021 | https://github.com/VisionLearningGroup/OP_Match |
| IOMatch | Li et al., ICCV 2023 | https://github.com/nukezil/IOMatch |
| USSL4MIC | Ju et al., MICCAI 2024 | https://github.com/lieju/USSL4MIC |
| RealisticSSL | Li & Ju et al., AAAI 2025 | (paper supplement) |

MixUp variants used in the ablation:

| Method | Paper |
|--------|-------|
| MixUp | Zhang et al., ICLR 2018 |
| CutMix | Yun et al., ICCV 2019 |
| ManifoldMixUp | Verma et al., ICML 2019 |
| FMix | Harris et al., arXiv 2020 |

---

## License

MIT (see `LICENSE`).

## Citation

```bibtex
% TODO: arXiv id once paper is up
```
