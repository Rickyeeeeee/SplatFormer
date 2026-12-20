#!/bin/bash
set -euo pipefail

cd "$(dirname "$0")/.."

# Shared settings for all ShapeNet scene-count experiments.
export GPU_IDS=2 MASTER_PORT=29525
export EVAL_SAMPLE_COUNT=4 EMA_ENABLED=True EMA_DECAY=0.99
export COORDINATE_MODE=morton_rank FLOW_COUPLING=morton RANDOM_ROTATE=False
export MODEL_OUTPUT_TYPE=x PREDICTION_TYPE=v
export USE_WANDB=True CACHE_DATASET_ON_GPU=True GPU_CACHE_HEADROOM_GIB=2

# Grid statistics must include all selected training scenes.
# Uncomment one block to run it; evaluation uses the first training scene by default.

# TRAIN_SCENE_COUNT=1 EPOCHS=64000 DIT_PATCH_SIZE=32 DIT_SIZE=B BATCH_SIZE=64 GRAD_ACCUM_STEPS=1 \
# GS_STATISTICS_PATH=/project/ricky/shapenet-sr-data-default-4096/shapenet/128/grid_statistics.json \
# OUTPUT_DIR=/project2/ricky/outputs/$(date +%m%d)/shapenet_gaussian_cube_B_1_scenes_ema_p32_morton \
# bash scripts/train-gaussian-cube-on-shapenet.sh

# One-scene positional encoding ablations use the existing dataset-wide grid statistics.
# All p8 runs use the same patch size for comparison. Set the 1,000-scene run below
# to comments when running one of these blocks.

export EVAL_INTERVAL=100
export SAVE_INTERVAL=100

# 1211 1 scene overfitting
# # No patch RoPE, with per-Gaussian Morton-rank encoding.
# TRAIN_SCENE_COUNT=1 EPOCHS=64000 DIT_PATCH_SIZE=8 DIT_SIZE=B BATCH_SIZE=64 GRAD_ACCUM_STEPS=1 \
# DIT_PATCH_ROPE=False DIT_PATCH_ROPE_MODE=index DIT_MORTON_RANK_ENCODING=True \
# GS_STATISTICS_PATH=/project/ricky/shapenet-sr-data-default-4096/shapenet/128/grid_statistics.json \
# OUTPUT_DIR=/project2/ricky/outputs/$(date +%m%d)/gaussian_cube_B_1_p8_rope_none_rank_on \
# bash scripts/train-gaussian-cube-on-shapenet.sh

# # No patch RoPE, without per-Gaussian Morton-rank encoding.
# TRAIN_SCENE_COUNT=1 EPOCHS=64000 DIT_PATCH_SIZE=8 DIT_SIZE=B BATCH_SIZE=64 GRAD_ACCUM_STEPS=1 \
# DIT_PATCH_ROPE=False DIT_PATCH_ROPE_MODE=index DIT_MORTON_RANK_ENCODING=False \
# GS_STATISTICS_PATH=/project/ricky/shapenet-sr-data-default-4096/shapenet/128/grid_statistics.json \
# OUTPUT_DIR=/project2/ricky/outputs/$(date +%m%d)/gaussian_cube_B_1_p8_rope_none_rank_off \
# bash scripts/train-gaussian-cube-on-shapenet.sh

# # Patch-index RoPE, with per-Gaussian Morton-rank encoding.
# TRAIN_SCENE_COUNT=1 EPOCHS=64000 DIT_PATCH_SIZE=8 DIT_SIZE=B BATCH_SIZE=64 GRAD_ACCUM_STEPS=1 \
# DIT_PATCH_ROPE=True DIT_PATCH_ROPE_MODE=index DIT_MORTON_RANK_ENCODING=True \
# GS_STATISTICS_PATH=/project/ricky/shapenet-sr-data-default-4096/shapenet/128/grid_statistics.json \
# OUTPUT_DIR=/project2/ricky/outputs/$(date +%m%d)/gaussian_cube_B_1_p8_rope_index_rank_on \
# bash scripts/train-gaussian-cube-on-shapenet.sh

# # Patch-index RoPE, without per-Gaussian Morton-rank encoding.
# TRAIN_SCENE_COUNT=1 EPOCHS=64000 DIT_PATCH_SIZE=8 DIT_SIZE=B BATCH_SIZE=64 GRAD_ACCUM_STEPS=1 \
# DIT_PATCH_ROPE=True DIT_PATCH_ROPE_MODE=index DIT_MORTON_RANK_ENCODING=False \
# GS_STATISTICS_PATH=/project/ricky/shapenet-sr-data-default-4096/shapenet/128/grid_statistics.json \
# OUTPUT_DIR=/project2/ricky/outputs/$(date +%m%d)/gaussian_cube_B_1_p8_rope_index_rank_off \
# bash scripts/train-gaussian-cube-on-shapenet.sh

# # 2x2x2 voxel RoPE, with per-Gaussian Morton-rank encoding.
# TRAIN_SCENE_COUNT=1 EPOCHS=64000 DIT_PATCH_SIZE=8 DIT_SIZE=B BATCH_SIZE=64 GRAD_ACCUM_STEPS=1 \
# DIT_PATCH_ROPE=True DIT_PATCH_ROPE_MODE=voxel DIT_MORTON_RANK_ENCODING=True \
# GS_STATISTICS_PATH=/project/ricky/shapenet-sr-data-default-4096/shapenet/128/grid_statistics.json \
# OUTPUT_DIR=/project2/ricky/outputs/$(date +%m%d)/gaussian_cube_B_1_p8_rope_voxel_rank_on \
# bash scripts/train-gaussian-cube-on-shapenet.sh

# # 2x2x2 voxel RoPE, without per-Gaussian Morton-rank encoding.
# TRAIN_SCENE_COUNT=1 EPOCHS=64000 DIT_PATCH_SIZE=8 DIT_SIZE=B BATCH_SIZE=64 GRAD_ACCUM_STEPS=1 \
# DIT_PATCH_ROPE=True DIT_PATCH_ROPE_MODE=voxel DIT_MORTON_RANK_ENCODING=False \
# GS_STATISTICS_PATH=/project/ricky/shapenet-sr-data-default-4096/shapenet/128/grid_statistics.json \
# OUTPUT_DIR=/project2/ricky/outputs/$(date +%m%d)/gaussian_cube_B_1_p8_rope_voxel_rank_off \
# bash scripts/train-gaussian-cube-on-shapenet.sh

# # 4x4x4 voxel RoPE, with per-Gaussian Morton-rank encoding.
# TRAIN_SCENE_COUNT=1 EPOCHS=64000 DIT_PATCH_SIZE=64 DIT_SIZE=B BATCH_SIZE=64 GRAD_ACCUM_STEPS=1 \
# DIT_PATCH_ROPE=True DIT_PATCH_ROPE_MODE=voxel DIT_MORTON_RANK_ENCODING=True \
# GS_STATISTICS_PATH=/project/ricky/shapenet-sr-data-default-4096/shapenet/128/grid_statistics.json \
# OUTPUT_DIR=/project2/ricky/outputs/$(date +%m%d)/gaussian_cube_B_1_p64_rope_voxel_rank_on \
# bash scripts/train-gaussian-cube-on-shapenet.sh

# # 4x4x4 voxel RoPE, without per-Gaussian Morton-rank encoding.
# TRAIN_SCENE_COUNT=1 EPOCHS=64000 DIT_PATCH_SIZE=64 DIT_SIZE=B BATCH_SIZE=64 GRAD_ACCUM_STEPS=1 \
# DIT_PATCH_ROPE=True DIT_PATCH_ROPE_MODE=voxel DIT_MORTON_RANK_ENCODING=False \
# GS_STATISTICS_PATH=/project/ricky/shapenet-sr-data-default-4096/shapenet/128/grid_statistics.json \
# OUTPUT_DIR=/project2/ricky/outputs/$(date +%m%d)/gaussian_cube_B_1_p64_rope_voxel_rank_off \
# bash scripts/train-gaussian-cube-on-shapenet.sh

# 1211
# 100-scene ablations use the same p8 model and dataset-wide grid statistics.
# Comment out the active one-scene runs above before enabling these blocks.

# # Patch-index RoPE, without per-Gaussian Morton-rank encoding.
# TRAIN_SCENE_COUNT=100 EPOCHS=12800 DIT_PATCH_SIZE=64 DIT_SIZE=B BATCH_SIZE=128 GRAD_ACCUM_STEPS=1 \
# DIT_PATCH_ROPE=True DIT_PATCH_ROPE_MODE=index DIT_MORTON_RANK_ENCODING=False EVAL_INTERVAL=1000 SAVE_INTERVAL=1000 \
# GS_STATISTICS_PATH=/project/ricky/shapenet-sr-data-default-4096/shapenet/128/grid_statistics.json \
# OUTPUT_DIR=/project2/ricky/outputs/$(date +%m%d)/gaussian_cube_B_100_p64_rope_index_rank_off \
# bash scripts/train-gaussian-cube-on-shapenet.sh

# # No patch RoPE, with per-Gaussian Morton-rank encoding.
# TRAIN_SCENE_COUNT=100 EPOCHS=12800 DIT_PATCH_SIZE=64 DIT_SIZE=B BATCH_SIZE=128 GRAD_ACCUM_STEPS=1 \
# DIT_PATCH_ROPE=False DIT_PATCH_ROPE_MODE=index DIT_MORTON_RANK_ENCODING=True EVAL_INTERVAL=1000 SAVE_INTERVAL=1000 \
# GS_STATISTICS_PATH=/project/ricky/shapenet-sr-data-default-4096/shapenet/128/grid_statistics.json \
# OUTPUT_DIR=/project2/ricky/outputs/$(date +%m%d)/gaussian_cube_B_100_p64_rope_none_rank_on \
# bash scripts/train-gaussian-cube-on-shapenet.sh

# # 2x2x2 voxel RoPE, without per-Gaussian Morton-rank encoding.
# TRAIN_SCENE_COUNT=100 EPOCHS=12800 DIT_PATCH_SIZE=64 DIT_SIZE=B BATCH_SIZE=128 GRAD_ACCUM_STEPS=1 \
# DIT_PATCH_ROPE=True DIT_PATCH_ROPE_MODE=voxel DIT_MORTON_RANK_ENCODING=False EVAL_INTERVAL=1000 SAVE_INTERVAL=1000 \
# GS_STATISTICS_PATH=/project/ricky/shapenet-sr-data-default-4096/shapenet/128/grid_statistics.json \
# OUTPUT_DIR=/project2/ricky/outputs/$(date +%m%d)/gaussian_cube_B_100_p64_rope_voxel_rank_off \
# bash scripts/train-gaussian-cube-on-shapenet.sh

TRAIN_SCENE_COUNT=1000 EPOCHS=51200 DIT_PATCH_SIZE=64 DIT_SIZE=B BATCH_SIZE=512 GRAD_ACCUM_STEPS=1 \
DIT_PATCH_ROPE=True DIT_PATCH_ROPE_MODE=voxel DIT_MORTON_RANK_ENCODING=False EVAL_INTERVAL=1000 SAVE_INTERVAL=1000 \
GS_STATISTICS_PATH=/project/ricky/shapenet-sr-data-default-4096/shapenet/128/grid_statistics.json \
OUTPUT_DIR=/project2/ricky/outputs/$(date +%m%d)/gaussian_cube_B_1000_p64_rope_voxel_rank_off \
bash scripts/train-gaussian-cube-on-shapenet.sh

