# We use the Car dataset as an example. You are free to change the dataset name and class number for other datasets.
# export DATASET="car"
# export CLASS_NUMBER=196
# export DATASET="pet" 
# export CLASS_NUMBER=37
# export DATASET="aircraft"
# export CLASS_NUMBER=100
export DATASET="cub"
export CLASS_NUMBER=200

export N_WORKERS=1 # 8 by default, you can change it according to your GPU memory size. For example, if you have 4 GPUs, you can set N_WORKERS=4.

## 5shot
### get inversion pool
python get_inversion.py \
    --datasets=$DATASET \
    --shot='5shot' \
    --n_workers=$N_WORKERS \

### inversion interpolation
python interpolation_le.py \
    --strength=0.3 \
    --datasets=$DATASET \
    --shot='5shot' \
    --n_workers=$N_WORKERS \

### train classifier
#### resnet50
CUDA_VISIBLE_DEVICES=0 torchrun --nproc_per_node=$N_WORKERS train_classifier.py \
    --pretrained \
    --arch="resnet50" \
    --epochs=128 \
    --batch_size=256 \
    --lr=0.1 \
    --size=224 \
    --seed=2020 \
    --syn_p=0.5 \
    --resize=256 \
    --syn_dir="syn/${DATASET}/5shot/ours_0.3_5.0" \
    --datasets=$DATASET \
    --num_class=$CLASS_NUMBER \

#### vit-b/16
CUDA_VISIBLE_DEVICES=0 torchrun --nproc_per_node=$N_WORKERS train_classifier.py \
    --pretrained \
    --arch="vit_b_16" \
    --epochs=100 \
    --batch_size=32 \
    --lr=1e-3 \
    --size=384 \
    --seed=2020 \
    --syn_p=0.5 \
    --resize=440 \
    --syn_dir="syn/${DATASET}/5shot/ours_0.3_5.0" \
    --datasets=$DATASET \
    --num_class=$CLASS_NUMBER \


## 10shot
### get inversion pool
python get_inversion.py \
    --datasets=$DATASET \
    --shot='10shot' \

### inversion interpolation
python interpolation_le.py \
    --strength=0.1 \
    --datasets=$DATASET \
    --shot='10shot' \

### train classifier
#### resnet50
CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 torchrun --nproc_per_node=8 train_classifier.py \
    --pretrained \
    --arch="resnet50" \
    --epochs=128 \
    --batch_size=256 \
    --lr=0.1 \
    --size=224 \
    --seed=2020 \
    --syn_p=0.5 \
    --resize=256 \
    --syn_dir="syn/${DATASET}/10shot/ours_0.1_5.0" \
    --datasets=$DATASET \
    --num_class=$CLASS_NUMBER \

#### vit-b/16
CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 torchrun --nproc_per_node=8 train_classifier.py \
    --pretrained \
    --arch="vit_b_16" \
    --epochs=100 \
    --batch_size=32 \
    --lr=1e-3 \
    --size=384 \
    --seed=2020 \
    --syn_p=0.5 \
    --resize=440 \
    --syn_dir="syn/${DATASET}/10shot/ours_0.1_5.0" \
    --datasets=$DATASET \
    --num_class=$CLASS_NUMBER \

# CutMix
CUDA_VISIBLE_DEVICES=0 torchrun --nproc_per_node=$N_WORKERS train_classifier.py \
    --pretrained \
    --arch="resnet50" \
    --epochs=128 \
    --batch_size=256 \
    --lr=0.1 \
    --size=224 \
    --seed=2020 \
    --syn_p=0.5 \
    --resize=256 \
    --syn_dir="syn/${DATASET}/5shot/none \
    --datasets=$DATASET \
    --num_class=$CLASS_NUMBER \
    --use_cutmix \
    --mixup_probability=1.0 \


CUDA_VISIBLE_DEVICES=0 torchrun --nproc_per_node=$N_WORKERS train_classifier.py \
    --pretrained \
    --arch="vit_b_16" \
    --epochs=100 \
    --batch_size=32 \
    --lr=1e-3 \
    --size=384 \
    --seed=2020 \
    --syn_p=0 \
    --resize=440 \
    --syn_dir="syn/${DATASET}/5shot/none" \
    --datasets=$DATASET \
    --num_class=$CLASS_NUMBER \
    --use_cutmix \
    --mixup_probability=1.0

# Mixup
CUDA_VISIBLE_DEVICES=0 torchrun --nproc_per_node=$N_WORKERS train_classifier.py \
    --pretrained \
    --arch="resnet50" \
    --epochs=128 \
    --batch_size=256 \
    --lr=0.1 \
    --size=224 \
    --seed=2020 \
    --syn_p=0.5 \
    --resize=256 \
    --syn_dir="syn/${DATASET}/5shot/none" \
    --datasets=$DATASET \
    --num_class=$CLASS_NUMBER \
    --use_mixup \
    --mixup_probability=1.0 \

CUDA_VISIBLE_DEVICES=0 torchrun --nproc_per_node=$N_WORKERS train_classifier.py \
    --pretrained \
    --arch="vit_b_16" \
    --epochs=100 \
    --batch_size=32 \
    --lr=1e-3 \
    --size=384 \
    --seed=2020 \
    --syn_p=0 \
    --resize=440 \
    --syn_dir="syn/${DATASET}/5shot/none" \
    --datasets=$DATASET \
    --num_class=$CLASS_NUMBER \
    --use_mixup \
    --mixup_probability=1.0 \

## DINOv2 Deduplication (5shot)
### 1. Dry-run similarity diagnostics & threshold sweep (no files written)
python deduplicate.py \
    --datasets=$DATASET \
    --shot='5shot' \
    --syn_dir="syn/${DATASET}/5shot/ours_0.3_5.0" \
    --dry_run

### 2. Deduplicate synthetic images with DINOv2
python deduplicate.py \
    --datasets=$DATASET \
    --shot='5shot' \
    --syn_dir="syn/${DATASET}/5shot/ours_0.3_5.0" \
    --out_dir="syn/${DATASET}/5shot/ours_0.3_5.0_dedup_0.88" \
    --tau_real=0.90 \
    --tau_syn=0.88 \
    --min_keep=5 \
    --stats_file="dedup_stats/${DATASET}_5shot_dedup_0.88.json"

### 3. (Optional) Random-matched pool-size control
python deduplicate.py \
    --datasets=$DATASET \
    --shot='5shot' \
    --syn_dir="syn/${DATASET}/5shot/ours_0.3_5.0" \
    --out_dir="syn/${DATASET}/5shot/ours_0.3_5.0_randmatch_0.88" \
    --random_match_stats="dedup_stats/${DATASET}_5shot_dedup_0.88.json"

### 4. Train classifier on deduplicated synthetic images (resnet50 / vit-b/16)
CUDA_VISIBLE_DEVICES=0 torchrun --nproc_per_node=$N_WORKERS train_classifier.py \
    --pretrained \
    --arch="resnet50" \
    --epochs=128 \
    --batch_size=256 \
    --lr=0.1 \
    --size=224 \
    --seed=2020 \
    --syn_p=0.5 \
    --resize=256 \
    --syn_dir="syn/${DATASET}/5shot/ours_0.3_5.0_dedup_0.88" \
    --datasets=$DATASET \
    --num_class=$CLASS_NUMBER \

CUDA_VISIBLE_DEVICES=0 torchrun --nproc_per_node=$N_WORKERS train_classifier.py \
    --pretrained \
    --arch="vit_b_16" \
    --epochs=100 \
    --batch_size=32 \
    --lr=1e-3 \
    --size=384 \
    --seed=2020 \
    --syn_p=0.5 \
    --resize=440 \
    --syn_dir="syn/${DATASET}/5shot/ours_0.3_5.0_dedup_0.88" \
    --datasets=$DATASET \
    --num_class=$CLASS_NUMBER \