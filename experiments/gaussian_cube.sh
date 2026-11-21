#!/bin/bash
set -euo pipefail

cd "$(dirname "$0")/.."

# Shared settings for all ShapeNet scene-count experiments.
export GPU_IDS=1 MASTER_PORT=29524
export EVAL_SAMPLE_COUNT=4 EMA_ENABLED=True EMA_DECAY=0.99
export COORDINATE_MODE=morton_rank FLOW_COUPLING=morton RANDOM_ROTATE=False
export MODEL_OUTPUT_TYPE=x PREDICTION_TYPE=v
export USE_WANDB=True CACHE_DATASET_ON_GPU=True GPU_CACHE_HEADROOM_GIB=2

# Each run needs statistics computed from the same selected training scenes.
# Uncomment one block to run it; evaluation uses the first training scene by default.

# python DataGenerator/preprocess_shapenet.py --gs-dataset-root /project/ricky/shapenet-sr-data-default-4096 --grid-statistics-only --grid-scene-count 1 \
#   --grid-statistics-output outputs/gaussian_cube/grid_statistics_1.json
# TRAIN_SCENE_COUNT=1 EPOCHS=64000 DIT_PATCH_SIZE=32 DIT_SIZE=B BATCH_SIZE=32 GRAD_ACCUM_STEPS=1 \
# GS_STATISTICS_PATH=outputs/gaussian_cube/grid_statistics_1.json \
# OUTPUT_DIR=/project2/ricky/outputs/$(date +%m%d)/shapenet_gaussian_cube_B_1_scenes_ema_p32_morton \
# bash scripts/train-gaussian-cube-on-shapenet.sh

# python DataGenerator/preprocess_shapenet.py --gs-dataset-root /project/ricky/shapenet-sr-data-default-4096 --grid-statistics-only --grid-scene-count 10 \
#   --grid-statistics-output outputs/gaussian_cube/grid_statistics_10.json
# TRAIN_SCENE_COUNT=10 EPOCHS=32000 DIT_PATCH_SIZE=32 DIT_SIZE=B BATCH_SIZE=32 GRAD_ACCUM_STEPS=1 \
# GS_STATISTICS_PATH=outputs/gaussian_cube/grid_statistics_10.json \
# OUTPUT_DIR=/project2/ricky/outputs/$(date +%m%d)/shapenet_gaussian_cube_B_10_scenes_ema_p32_morton \
# bash scripts/train-gaussian-cube-on-shapenet.sh

# python DataGenerator/preprocess_shapenet.py --gs-dataset-root /project/ricky/shapenet-sr-data-default-4096 --grid-statistics-only --grid-scene-count 100 \
#   --grid-statistics-output outputs/gaussian_cube/grid_statistics_100.json
# TRAIN_SCENE_COUNT=100 EPOCHS=25600 DIT_PATCH_SIZE=32 DIT_SIZE=B BATCH_SIZE=256 GRAD_ACCUM_STEPS=1 \
# GS_STATISTICS_PATH=outputs/gaussian_cube/grid_statistics_100.json \
# OUTPUT_DIR=/project2/ricky/outputs/$(date +%m%d)/shapenet_gaussian_cube_B_100_scenes_ema_p32_morton \
# bash scripts/train-gaussian-cube-on-shapenet.sh

# Generate the 1,000-scene statistics if they are not already available.
if [[ ! -f outputs/gaussian_cube/grid_statistics_1000.json ]]; then
    python DataGenerator/preprocess_shapenet.py --gs-dataset-root /project/ricky/shapenet-sr-data-default-4096 --grid-statistics-only --grid-scene-count 1000 \
        --grid-statistics-output outputs/gaussian_cube/grid_statistics_1000.json
fi
TRAIN_SCENE_COUNT=1000 EPOCHS=51200 DIT_PATCH_SIZE=32 DIT_SIZE=B BATCH_SIZE=512 GRAD_ACCUM_STEPS=2 \
GS_STATISTICS_PATH=outputs/gaussian_cube/grid_statistics_1000.json \
OUTPUT_DIR=/project2/ricky/outputs/$(date +%m%d)/shapenet_gaussian_cube_B_1000_scenes_ema_p32_morton \
bash scripts/train-gaussian-cube-on-shapenet.sh
