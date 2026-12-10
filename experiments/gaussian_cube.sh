#!/bin/bash
set -euo pipefail

cd "$(dirname "$0")/.."

# Shared settings for all ShapeNet scene-count experiments.
export GPU_IDS=1 MASTER_PORT=29524
export EVAL_SAMPLE_COUNT=4 EMA_ENABLED=True EMA_DECAY=0.99
export COORDINATE_MODE=morton_rank FLOW_COUPLING=morton RANDOM_ROTATE=False
export MODEL_OUTPUT_TYPE=x PREDICTION_TYPE=v
export USE_WANDB=True CACHE_DATASET_ON_GPU=True GPU_CACHE_HEADROOM_GIB=2

# All scene-count experiments share statistics from the full training split.
# Uncomment one block to run it; evaluation uses the first training scene by default.

# Generate dataset-wide statistics once before any of the runs below.
GS_DATASET_ROOT=${GS_DATASET_ROOT:-/project/ricky/shapenet-sr-data-default-4096}
RESOLUTION=${RESOLUTION:-128}
GS_COUNT=${GS_COUNT:-4096}
GS_STATISTICS_PATH=${GS_STATISTICS_PATH:-${GS_DATASET_ROOT}/shapenet/${RESOLUTION}/grid_statistics.json}
export GS_DATASET_ROOT RESOLUTION GS_COUNT GS_STATISTICS_PATH
if [[ ! -f "${GS_STATISTICS_PATH}" ]]; then
    python DataGenerator/preprocess_shapenet.py --gs-dataset-root "${GS_DATASET_ROOT}" --resolution "${RESOLUTION}" \
        --grid-statistics-only --grid-gs-count "${GS_COUNT}" --grid-statistics-output "${GS_STATISTICS_PATH}"
fi

# TRAIN_SCENE_COUNT=1 EPOCHS=64000 DIT_PATCH_SIZE=32 DIT_SIZE=B BATCH_SIZE=32 GRAD_ACCUM_STEPS=1 \
# OUTPUT_DIR=/project2/ricky/outputs/$(date +%m%d)/shapenet_gaussian_cube_B_1_scenes_ema_p32_morton \
# bash scripts/train-gaussian-cube-on-shapenet.sh

# TRAIN_SCENE_COUNT=10 EPOCHS=32000 DIT_PATCH_SIZE=32 DIT_SIZE=B BATCH_SIZE=32 GRAD_ACCUM_STEPS=1 \
# OUTPUT_DIR=/project2/ricky/outputs/$(date +%m%d)/shapenet_gaussian_cube_B_10_scenes_ema_p32_morton \
# bash scripts/train-gaussian-cube-on-shapenet.sh

# TRAIN_SCENE_COUNT=100 EPOCHS=25600 DIT_PATCH_SIZE=32 DIT_SIZE=B BATCH_SIZE=256 GRAD_ACCUM_STEPS=1 \
# OUTPUT_DIR=/project2/ricky/outputs/$(date +%m%d)/shapenet_gaussian_cube_B_100_scenes_ema_p32_morton \
# bash scripts/train-gaussian-cube-on-shapenet.sh

TRAIN_SCENE_COUNT=1000 EPOCHS=51200 DIT_PATCH_SIZE=32 DIT_SIZE=B BATCH_SIZE=512 GRAD_ACCUM_STEPS=2 \
OUTPUT_DIR=/project2/ricky/outputs/$(date +%m%d)/shapenet_gaussian_cube_B_1000_scenes_ema_p32_morton \
bash scripts/train-gaussian-cube-on-shapenet.sh
