#!/bin/bash
set -euo pipefail

cd "$(dirname "$0")/.."

# Shared settings for all scene-count experiments.
export GPU_IDS=2 BATCH_SIZE=32 GRAD_ACCUM_STEPS=1 EVAL_SAMPLE_COUNT=8 
export MASTER_PORT=29525
export EMA_ENABLED=True EMA_DECAY=0.99
export COORDINATE_MODE=morton_rank FLOW_COUPLING=morton RANDOM_ROTATE=False
export MODEL_OUTPUT_TYPE=x PREDICTION_TYPE=x
export USE_WANDB=True 
export CACHE_DATASET_ON_GPU=True GPU_CACHE_HEADROOM_GIB=2

# Evaluation defaults to the first selected training scene; set EVAL_SCENE_NAME for a test scene.
# Optional render-supervised run: one cached training view per scene and update.
# TRAIN_SCENE_COUNT=100 EPOCHS=25600 RENDER_L1_WEIGHT=10 RENDER_LPIPS_WEIGHT=10 RENDER_WARMUP_STEPS=50000 \
# OUTPUT_DIR=/project2/ricky/outputs/$(date +%m%d)/shapenet_noise_to_gs_render_supervision \
# bash scripts/train-noise-to-gs-on-shapenet.sh

# Train on the first scene in the training list.
# TRAIN_SCENE_COUNT=1 EPOCHS=64000 \
# OUTPUT_DIR=/project2/ricky/outputs/$(date +%m%d)/shapenet_noise_to_gs_1_scenes_ema \
# bash scripts/train-noise-to-gs-on-shapenet.sh

# Train on the first 10 scenes in the training list.
# TRAIN_SCENE_COUNT=10 EPOCHS=32000 \
# OUTPUT_DIR=/project2/ricky/outputs/$(date +%m%d)/shapenet_noise_to_gs_10_scenes_ema \
# bash scripts/train-noise-to-gs-on-shapenet.sh

# Train on the first scene in the training list.
# TRAIN_SCENE_COUNT=1 EPOCHS=64000 \
# OUTPUT_DIR=/project2/ricky/outputs/$(date +%m%d)/shapenet_noise_to_gs_1_scenes_ema_bottleneck \
# bash scripts/train-noise-to-gs-on-shapenet.sh

# Train on the first 10 scenes in the training list.
# TRAIN_SCENE_COUNT=10 EPOCHS=32000 \
# OUTPUT_DIR=/project2/ricky/outputs/$(date +%m%d)/shapenet_noise_to_gs_10_scenes_ema_bottleneck \
# bash scripts/train-noise-to-gs-on-shapenet.sh

# Patch size overfitting
# Train on the first 1 scenes in the training list.
# TRAIN_SCENE_COUNT=1 EPOCHS=32000 DIT_PATCH_SIZE=1 \
# OUTPUT_DIR=/project2/ricky/outputs/$(date +%m%d)/shapenet_noise_to_gs_1_scenes_ema_p1 \
# bash scripts/train-noise-to-gs-on-shapenet.sh

# TRAIN_SCENE_COUNT=1 EPOCHS=32000 DIT_PATCH_SIZE=2 \
# OUTPUT_DIR=/project2/ricky/outputs/$(date +%m%d)/shapenet_noise_to_gs_1_scenes_ema_p2 \
# bash scripts/train-noise-to-gs-on-shapenet.sh

# TRAIN_SCENE_COUNT=1 EPOCHS=32000 DIT_PATCH_SIZE=4 \
# OUTPUT_DIR=/project2/ricky/outputs/$(date +%m%d)/shapenet_noise_to_gs_1_scenes_ema_p4 \
# bash scripts/train-noise-to-gs-on-shapenet.sh

# TRAIN_SCENE_COUNT=1 EPOCHS=32000 DIT_PATCH_SIZE=8 \
# OUTPUT_DIR=/project2/ricky/outputs/$(date +%m%d)/shapenet_noise_to_gs_1_scenes_ema_p8 \
# bash scripts/train-noise-to-gs-on-shapenet.sh

# TRAIN_SCENE_COUNT=1 EPOCHS=32000 DIT_PATCH_SIZE=16 \
# OUTPUT_DIR=/project2/ricky/outputs/$(date +%m%d)/shapenet_noise_to_gs_1_scenes_ema_p16 \
# bash scripts/train-noise-to-gs-on-shapenet.sh

# Patch size overfitting: 10 scenes
# TRAIN_SCENE_COUNT=10 EPOCHS=32000 DIT_PATCH_SIZE=1 BATCH_SIZE=32 \
# OUTPUT_DIR=/project2/ricky/outputs/$(date +%m%d)/shapenet_noise_to_gs_10_scenes_ema_p1 \
# bash scripts/train-noise-to-gs-on-shapenet.sh

# TRAIN_SCENE_COUNT=10 EPOCHS=32000 D/shapenet.sh

# TRAIN_SCENE_COUNT=10 EPOCHS=64000 DIT_PATCH_SIZE=16 BATCH_SIZE=128 \
# OUTPUT_DIR=/project2/ricky/outputs/$(date +%m%d)/shapenet_noise_to_gs_10_scenes_ema_p16 \
# bash scripts/train-noise-to-gs-on-shapenet.sh

# Patch size overfitting: 100 scenes
# TRAIN_SCENE_COUNT=100 EPOCHS=32000 DIT_PATCH_SIZE=1 BATCH_SIZE=32 \
# OUTPUT_DIR=/project2/ricky/outputs/$(date +%m%d)/shapenet_noise_to_gs_100_scenes_ema_p1 \
# bash scripts/train-noise-to-gs-on-shapenet.sh

# TRAIN_SCENE_COUNT=100 EPOCHS=12800 DIT_PATCH_SIZE=4 BATCH_SIZE=128 \
# OUTPUT_DIR=/project2/ricky/outputs/$(date +%m%d)/shapenet_noise_to_gs_100_scenes_ema_p4 \
# bash scripts/train-noise-to-gs-on-shapenet.sh

# TRAIN_SCENE_COUNT=100 EPOCHS=12800 DIT_PATCH_SIZE=16 BATCH_SIZE=128 FLOW_COUPLING=morton DIT_SIZE=B \
# OUTPUT_DIR=/project2/ricky/outputs/$(date +%m%d)/shapenet_noise_to_gs_B_100_scenes_ema_p16 \
# bash scripts/train-noise-to-gs-on-shapenet.sh

# TRAIN_SCENE_COUNT=100 EPOCHS=25600 DIT_PATCH_SIZE=32 BATCH_SIZE=256 FLOW_COUPLING=morton DIT_SIZE=B \
# OUTPUT_DIR=/project2/ricky/outputs/$(date +%m%d)/shapenet_noise_to_gs_B_100_scenes_ema_p32 \
# bash scripts/train-noise-to-gs-on-shapenet.sh

# TRAIN_SCENE_COUNT=100 EPOCHS=12800 DIT_PATCH_SIZE=8 BATCH_SIZE=128 FLOW_COUPLING=morton DIT_SIZE=B \
# OUTPUT_DIR=/project2/ricky/outputs/$(date +%m%d)/shapenet_noise_to_gs_B_100_scenes_ema_p8 \
# bash scripts/train-noise-to-gs-on-shapenet.sh

# TRAIN_SCENE_COUNT=100 EPOCHS=25600 DIT_PATCH_SIZE=32 BATCH_SIZE=256 FLOW_COUPLING=morton DIT_SIZE=B \
# GS_FOURIER_INPUT_FEATURES="['means','scales']" GS_FOURIER_NUM_FREQUENCIES="{'means': 6, 'scales': 6}" \
# GS_FOURIER_INCLUDE_RAW=True GS_FOURIER_LOG_SAMPLING=True GS_FOURIER_MAX_FREQUENCY_LOG2='{}' \
# OUTPUT_DIR=/project2/ricky/outputs/$(date +%m%d)/shapenet_noise_to_gs_B_100_scenes_ema_p32_fourier \
# bash scripts/train-noise-to-gs-on-shapenet.sh

# TRAIN_SCENE_COUNT=100 EPOCHS=25600 DIT_PATCH_SIZE=32 BATCH_SIZE=256 FLOW_COUPLING=morton DIT_SIZE=B \
# PREDICTION_TYPE=v \
# OUTPUT_DIR=/project2/ricky/outputs/$(date +%m%d)/shapenet_noise_to_gs_B_100_scenes_ema_p32_vloss \
# bash scripts/train-noise-to-gs-on-shapenet.sh

# TRAIN_SCENE_COUNT=100 EPOCHS=25600 DIT_PATCH_SIZE=32 BATCH_SIZE=256 FLOW_COUPLING=random DIT_SIZE=B \
# PREDICTION_TYPE=v \
# OUTPUT_DIR=/project2/ricky/outputs/$(date +%m%d)/shapenet_noise_to_gs_B_100_scenes_ema_p32_random_rope \
# bash scripts/train-noise-to-gs-on-shapenet.sh

# TRAIN_SCENE_COUNT=1000 EPOCHS=25600 DIT_PATCH_SIZE=32 BATCH_SIZE=256 GRAD_ACCUM_STEPS=1 DIT_SIZE=B \
# PREDICTION_TYPE=v FLOW_COUPLING=random \
# OUTPUT_DIR=/project2/ricky/outputs/$(date +%m%d)/shapenet_noise_to_gs_B_1000_scenes_ema_p32_random_rope \
# bash scripts/train-noise-to-gs-on-shapenet.sh

# TRAIN_SCENE_COUNT=1000 EPOCHS=51200 DIT_PATCH_SIZE=32 BATCH_SIZE=512 GRAD_ACCUM_STEPS=2 DIT_SIZE=B \
# PREDICTION_TYPE=v FLOW_COUPLING=morton \
# OUTPUT_DIR=/project2/ricky/outputs/$(date +%m%d)/shapenet_noise_to_gs_B_1000_scenes_ema_p32_mortan \
# bash scripts/train-noise-to-gs-on-shapenet.sh

# TRAIN_SCENE_COUNT=1000 EPOCHS=12800 DIT_PATCH_SIZE=32 BATCH_SIZE=128 FLOW_COUPLING=morton DIT_SIZE=B \
# GS_FOURIER_INPUT_FEATURES="['means','scales']" GS_FOURIER_NUM_FREQUENCIES="{'means': 6, 'scales': 6}" \
# GS_FOURIER_INCLUDE_RAW=True GS_FOURIER_LOG_SAMPLING=True GS_FOURIER_MAX_FREQUENCY_LOG2='{}' \
# OUTPUT_DIR=/project2/ricky/outputs/$(date +%m%d)/shapenet_noise_to_gs_B_1000_scenes_ema_p32_fourier \
# bash scripts/train-noise-to-gs-on-shapenet.sh

# TRAIN_SCENE_COUNT=100 EPOCHS=25600 DIT_PATCH_SIZE=16 BATCH_SIZE=256 FLOW_COUPLING=morton \
# OUTPUT_DIR=/project2/ricky/outputs/$(date +%m%d)/shapenet_noise_to_gs_100_scenes_ema_p16 \
# bash scripts/train-noise-to-gs-on-shapenet.sh

# TRAIN_SCENE_COUNT=100 EPOCHS=25600 DIT_PATCH_SIZE=32 BATCH_SIZE=256 FLOW_COUPLING=morton \
# OUTPUT_DIR=/project2/ricky/outputs/$(date +%m%d)/shapenet_noise_to_gs_100_scenes_ema_p32 \
# bash scripts/train-noise-to-gs-on-shapenet.sh


# Train on the first 10 scenes in the training list.
# TRAIN_SCENE_COUNT=10 EPOCHS=32000 DIT_PATCH_SIZE=4 \
# OUTPUT_DIR=/project2/ricky/outputs/$(date +%m%d)/shapenet_noise_to_gs_10_scenes_ema_p4 \
# bash scripts/train-noise-to-gs-on-shapenet.sh

# Train on the first 100 scenes in the training list.
# TRAIN_SCENE_COUNT=100 EPOCHS=32000 BATCH_SIZE=128 GRAD_ACCUM_STEPS=4 \
# OUTPUT_DIR=/project2/ricky/outputs/$(date +%m%d)/shapenet_noise_to_gs_100_scenes_ema \
# bash scripts/train-noise-to-gs-on-shapenet.sh

# Train on the first 100 scenes in the training list.
# TRAIN_SCENE_COUNT=1000 EPOCHS=3200 BATCH_SIZE=128 GRAD_ACCUM_STEPS=4 \
# OUTPUT_DIR=/project2/ricky/outputs/$(date +%m%d)/shapenet_noise_to_gs_1000_scenes_ema \
# bash scripts/train-noise-to-gs-on-shapenet.sh

# 1208 Render Loss Experiments
# TRAIN_SCENE_COUNT=1 EPOCHS=128000 DIT_PATCH_SIZE=32 BATCH_SIZE=128 GRAD_ACCUM_STEPS=1 DIT_SIZE=B \
# PREDICTION_TYPE=v FLOW_COUPLING=random \
# RENDER_L1_WEIGHT=1 RENDER_LPIPS_WEIGHT=1 RENDER_WARMUP_STEPS=100 \
# EVAL_INTERVAL=100 \
# SAVE_INTERVAL=100 \
# OUTPUT_DIR=/project2/ricky/outputs/$(date +%m%d)/shapenet_noise_to_gs_B_1_scenes_ema_p32_render \
# bash scripts/train-noise-to-gs-on-shapenet.sh

# TRAIN_SCENE_COUNT=1 EPOCHS=128000 DIT_PATCH_SIZE=32 BATCH_SIZE=128 GRAD_ACCUM_STEPS=1 DIT_SIZE=B \
# PREDICTION_TYPE=v FLOW_COUPLING=random \
# RENDER_L1_WEIGHT=10 RENDER_LPIPS_WEIGHT=10 RENDER_WARMUP_STEPS=100 \
# EVAL_INTERVAL=100 \
# SAVE_INTERVAL=100 \
# OUTPUT_DIR=/project2/ricky/outputs/$(date +%m%d)/shapenet_noise_to_gs_B_1_scenes_ema_p32_render_10 \
# bash scripts/train-noise-to-gs-on-shapenet.sh

# TRAIN_SCENE_COUNT=1 EPOCHS=128000 DIT_PATCH_SIZE=32 BATCH_SIZE=128 GRAD_ACCUM_STEPS=1 DIT_SIZE=B \
# PREDICTION_TYPE=v FLOW_COUPLING=random \
# RENDER_L1_WEIGHT=100 RENDER_LPIPS_WEIGHT=100 RENDER_WARMUP_STEPS=100 \
# EVAL_INTERVAL=100 \
# SAVE_INTERVAL=100 \
# OUTPUT_DIR=/project2/ricky/outputs/$(date +%m%d)/shapenet_noise_to_gs_B_1_scenes_ema_p32_render_100 \
# bash scripts/train-noise-to-gs-on-shapenet.sh

# Render loss experiments
# TRAIN_SCENE_COUNT=1 EPOCHS=128000 DIT_PATCH_SIZE=32 BATCH_SIZE=128 GRAD_ACCUM_STEPS=1 DIT_SIZE=B \
# PREDICTION_TYPE=v FLOW_COUPLING=random \
# OUTPUT_DIR=/project2/ricky/outputs/$(date +%m%d)/shapenet_noise_to_gs_B_1_scenes_ema_p32 \
# bash scripts/train-noise-to-gs-on-shapenet.sh

# TRAIN_SCENE_COUNT=10 EPOCHS=25600 DIT_PATCH_SIZE=32 BATCH_SIZE=256 GRAD_ACCUM_STEPS=1 DIT_SIZE=B \
# PREDICTION_TYPE=v FLOW_COUPLING=random \
# RENDER_L1_WEIGHT=10 RENDER_LPIPS_WEIGHT=10 RENDER_WARMUP_STEPS=500 \
# OUTPUT_DIR=/project2/ricky/outputs/$(date +%m%d)/shapenet_noise_to_gs_B_10_scenes_ema_p32_render \
# bash scripts/train-noise-to-gs-on-shapenet.sh

# TRAIN_SCENE_COUNT=100 EPOCHS=25600 DIT_PATCH_SIZE=32 BATCH_SIZE=256 GRAD_ACCUM_STEPS=1 DIT_SIZE=B \
# PREDICTION_TYPE=v FLOW_COUPLING=random \
# RENDER_L1_WEIGHT=10 RENDER_LPIPS_WEIGHT=10 RENDER_WARMUP_STEPS=5000 \
# OUTPUT_DIR=/project2/ricky/outputs/$(date +%m%d)/shapenet_noise_to_gs_B_100_scenes_ema_p32_render \
# bash scripts/train-noise-to-gs-on-shapenet.sh

# TRAIN_SCENE_COUNT=1000 EPOCHS=51200 DIT_PATCH_SIZE=32 BATCH_SIZE=512 GRAD_ACCUM_STEPS=1 DIT_SIZE=B \
# PREDICTION_TYPE=v FLOW_COUPLING=random \
# RENDER_L1_WEIGHT=10 RENDER_LPIPS_WEIGHT=10 RENDER_WARMUP_STEPS=50000 \
# OUTPUT_DIR=/project2/ricky/outputs/$(date +%m%d)/shapenet_noise_to_gs_B_1000_scenes_ema_p32_render \
# bash scripts/train-noise-to-gs-on-shapenet.sh

# 1209 Post Activation Experiments
# TRAIN_SCENE_COUNT=1 EPOCHS=128000 DIT_PATCH_SIZE=32 BATCH_SIZE=128 GRAD_ACCUM_STEPS=1 DIT_SIZE=B \
# PREDICTION_TYPE=v FLOW_COUPLING=random \
# OUTPUT_DIR=/project2/ricky/outputs/$(date +%m%d)/shapenet_noise_to_gs_B_1_scene_post \
# bash scripts/train-noise-to-gs-on-shapenet.sh

# TRAIN_SCENE_COUNT=10 EPOCHS=25600 DIT_PATCH_SIZE=32 BATCH_SIZE=256 GRAD_ACCUM_STEPS=1 DIT_SIZE=B \
# PREDICTION_TYPE=v FLOW_COUPLING=random \
# OUTPUT_DIR=/project2/ricky/outputs/$(date +%m%d)/shapenet_noise_to_gs_B_10_scenes_post \
# bash scripts/train-noise-to-gs-on-shapenet.sh

# TRAIN_SCENE_COUNT=100 EPOCHS=25600 DIT_PATCH_SIZE=32 BATCH_SIZE=256 GRAD_ACCUM_STEPS=1 DIT_SIZE=B \
# PREDICTION_TYPE=v FLOW_COUPLING=random \
# OUTPUT_DIR=/project2/ricky/outputs/$(date +%m%d)/shapenet_noise_to_gs_B_100_scenes_post \
# bash scripts/train-noise-to-gs-on-shapenet.sh

# TRAIN_SCENE_COUNT=1000 EPOCHS=51200 DIT_PATCH_SIZE=32 BATCH_SIZE=512 GRAD_ACCUM_STEPS=1 DIT_SIZE=B \
# PREDICTION_TYPE=v FLOW_COUPLING=random \
# OUTPUT_DIR=/project2/ricky/outputs/$(date +%m%d)/shapenet_noise_to_gs_B_1000_scenes_post \
# bash scripts/train-noise-to-gs-on-shapenet.sh

# TRAIN_SCENE_COUNT=1000 EPOCHS=51200 DIT_PATCH_SIZE=32 BATCH_SIZE=512 GRAD_ACCUM_STEPS=1 DIT_SIZE=S \
# PREDICTION_TYPE=v FLOW_COUPLING=random \
# OUTPUT_DIR=/project2/ricky/outputs/$(date +%m%d)/shapenet_noise_to_gs_B_1000_scenes_S \
# bash scripts/train-noise-to-gs-on-shapenet.sh

TRAIN_SCENE_COUNT=1000 EPOCHS=12800 DIT_PATCH_SIZE=32 BATCH_SIZE=128 GRAD_ACCUM_STEPS=1 DIT_SIZE=B \
PREDICTION_TYPE=v FLOW_COUPLING=random \
RENDER_L1_WEIGHT=10 RENDER_LPIPS_WEIGHT=10 RENDER_WARMUP_STEPS=20000 \
OUTPUT_DIR=/project2/ricky/outputs/$(date +%m%d)/shapenet_noise_to_gs_S_1000_scenes_render \
bash scripts/train-noise-to-gs-on-shapenet.sh

# TRAIN_SCENE_COUNT=1000 EPOCHS=51200 DIT_PATCH_SIZE=32 BATCH_SIZE=512 GRAD_ACCUM_STEPS=1 DIT_SIZE=S \
# PREDICTION_TYPE=v FLOW_COUPLING=random \
# OUTPUT_DIR=/project2/ricky/outputs/$(date +%m%d)/shapenet_gaussian_cube_S_1000_scenes \
# bash scripts/train-gaussian-cube-on-shapenet.sh
