#!/bin/bash
set -euo pipefail

# Example: GPU_IDS=0,1 EVAL_SCENE_NAME=<test-scene-id> bash scripts/train-gaussian-cube-on-shapenet.sh
GPU_IDS=${GPU_IDS:-2}
IFS=',' read -r -a gpu_ids <<< "${GPU_IDS}"
NGPUS=${NGPUS:-${#gpu_ids[@]}}
MASTER_PORT=${MASTER_PORT:-29521}
NUM_WORKERS=${NUM_WORKERS:-1}
PREFETCH_FACTOR=${PREFETCH_FACTOR:-1}
PIN_MEMORY=${PIN_MEMORY:-true}
CACHE_DATASET_ON_GPU=${CACHE_DATASET_ON_GPU:-true}
GPU_CACHE_HEADROOM_GIB=${GPU_CACHE_HEADROOM_GIB:-4}
BATCH_SIZE=${BATCH_SIZE:-512}
COORDINATE_MODE=${COORDINATE_MODE:-morton_rank}
case "${COORDINATE_MODE}" in
    morton_rank) ;;
    *) echo "COORDINATE_MODE must be morton_rank" >&2; exit 2 ;;
esac
GRAD_ACCUM_STEPS=${GRAD_ACCUM_STEPS:-2}
GS_COUNT=${GS_COUNT:-4096}
TRAIN_SCENE_COUNT=${TRAIN_SCENE_COUNT:-1000}
RESOLUTION=${RESOLUTION:-128}
DIT_PATCH_ROPE=${DIT_PATCH_ROPE:-True}
# Voxel mode uses cubic patch sizes such as 8 (2x2x2) or 64 (4x4x4).
DIT_PATCH_ROPE_MODE=${DIT_PATCH_ROPE_MODE:-index}
DIT_MORTON_RANK_ENCODING=${DIT_MORTON_RANK_ENCODING:-True}
DIT_PATCH_SIZE=${DIT_PATCH_SIZE:-32}
DIT_SIZE=${DIT_SIZE:-B}
case "${DIT_SIZE}" in
    S|B|L) ;;
    *) echo "DIT_SIZE must be S, B, or L" >&2; exit 2 ;;
esac
EPOCHS=${EPOCHS:-51200}
EVAL_SAMPLE_COUNT=${EVAL_SAMPLE_COUNT:-4}
EVAL_INTERVAL=${EVAL_INTERVAL:-1000}
SAVE_INTERVAL=${SAVE_INTERVAL:-1000}
LOG_INTERVAL=${LOG_INTERVAL:-20}
EMA_ENABLED=${EMA_ENABLED:-True}
EMA_DECAY=${EMA_DECAY:-0.99}
FLOW_STEPS=${FLOW_STEPS:-50}
FLOW_COUPLING=${FLOW_COUPLING:-morton}
MODEL_OUTPUT_TYPE=${MODEL_OUTPUT_TYPE:-x}
PREDICTION_TYPE=${PREDICTION_TYPE:-v}
LR_WARMUP_STEPS=${LR_WARMUP_STEPS:-0}
LR_WARMUP_START_FACTOR=${LR_WARMUP_START_FACTOR:-0.03333333333333333}
EVAL_NOISE_SEED=${EVAL_NOISE_SEED:-0}
RANDOM_ROTATE=${RANDOM_ROTATE:-False}
USE_WANDB=${USE_WANDB:-true}
WANDB_PROJECT=${WANDB_PROJECT:-noise-to-gs}
DATASET_ROOT=${DATASET_ROOT:-/project/ricky/shapenet-sr-data}
GS_DATASET_ROOT=${GS_DATASET_ROOT:-/project/ricky/shapenet-sr-data-default-4096}
TRAIN_SCENE_LIST=${TRAIN_SCENE_LIST:-${GS_DATASET_ROOT}/shapenet/${RESOLUTION}/train_scenes.csv}
TEST_SCENE_LIST=${TEST_SCENE_LIST:-${GS_DATASET_ROOT}/shapenet/${RESOLUTION}/test_scenes.csv}
TRAIN_SPLAT_DIR=${TRAIN_SPLAT_DIR:-${GS_DATASET_ROOT}/shapenet/${RESOLUTION}/gsplat}
TEST_SPLAT_DIR=${TEST_SPLAT_DIR:-${GS_DATASET_ROOT}/shapenet/${RESOLUTION}/gsplat}
GS_STATISTICS_MODE=${GS_STATISTICS_MODE:-global}
case "${GS_STATISTICS_MODE}" in
    global) default_statistics_path=outputs/gaussian_cube/grid_statistics_1000.json; statistics_suffix= ;;
    per_slot) default_statistics_path=${GS_DATASET_ROOT}/shapenet/${RESOLUTION}/grid_statistics_per_slot.json; statistics_suffix=_per_slot ;;
    *) echo "GS_STATISTICS_MODE must be global or per_slot" >&2; exit 2 ;;
esac
GS_STATISTICS_PATH=${GS_STATISTICS_PATH:-${default_statistics_path}}
OUTPUT_DIR=${OUTPUT_DIR:-/project2/ricky/outputs/gaussian_cube_shapenet_${RESOLUTION}_n${GS_COUNT}_patch${DIT_PATCH_SIZE}${statistics_suffix}}
eval_args=()
if [[ -n "${EVAL_SCENE_NAME:-}" ]]; then
    eval_args=("--eval_scene_name=${EVAL_SCENE_NAME}")
fi
init_args=()
if [[ -n "${INIT_CHECKPOINT:-}" ]]; then
    init_args=("--init_checkpoint=${INIT_CHECKPOINT}")
fi
experiment_gin_args=()
for parameter in fourier_input_features fourier_num_frequencies fourier_include_raw fourier_log_sampling fourier_max_frequency_log2; do
    env_name=GS_${parameter^^}
    value=${!env_name:-}
    if [[ -n "${value}" ]]; then
        experiment_gin_args+=("--gin_param=GaussianDiTPredictor.${parameter}=${value}")
    fi
done
if [[ -n "${GS_FEATURE_LOSS_WEIGHTS:-}" ]]; then
    experiment_gin_args+=("--gin_param=flow_matching.feature_loss_weights=${GS_FEATURE_LOSS_WEIGHTS}")
fi

export CUDA_VISIBLE_DEVICES="${GPU_IDS}"
torchrun --nnodes=1 --nproc_per_node="${NGPUS}" --rdzv-endpoint="localhost:${MASTER_PORT}" \
    train-gaussian-cube.py \
    --output_dir="${OUTPUT_DIR}" \
    --train_splat_dir="${TRAIN_SPLAT_DIR}" \
    --test_splat_dir="${TEST_SPLAT_DIR}" \
    "${eval_args[@]}" \
    --gs_count="${GS_COUNT}" \
    --train_scene_count="${TRAIN_SCENE_COUNT}" \
    --epochs="${EPOCHS}" \
    --eval_sample_count="${EVAL_SAMPLE_COUNT}" \
    --batch_size="${BATCH_SIZE}" \
    --grad_accum_steps="${GRAD_ACCUM_STEPS}" \
    --num_workers="${NUM_WORKERS}" \
    --prefetch_factor="${PREFETCH_FACTOR}" \
    --pin_memory="${PIN_MEMORY}" \
    --cache_dataset_on_gpu="${CACHE_DATASET_ON_GPU}" \
    --gpu_cache_headroom_gib="${GPU_CACHE_HEADROOM_GIB}" \
    --use_wandb="${USE_WANDB}" \
    --wandb_project="${WANDB_PROJECT}" \
    "${init_args[@]}" \
    --gin_file=configs/model/dit_gaussian.gin \
    --gin_file="configs/model/dit_${DIT_SIZE}.gin" \
    --gin_file=configs/dataset/shapenet-sr.gin \
    --gin_file=configs/train/gaussian_cube.gin \
    --gin_param="dataset_root='${DATASET_ROOT}'" \
    --gin_param="shapenet_gs_root='${GS_DATASET_ROOT}'" \
    --gin_param="train_scene_list='${TRAIN_SCENE_LIST}'" \
    --gin_param="test_scene_list='${TEST_SCENE_LIST}'" \
    --gin_param="SplatFactoSRDataset.src_resolution=${RESOLUTION}" \
    --gin_param="SplatFactoSRDataset.tgt_resolution=${RESOLUTION}" \
    --gin_param="SplatFactoSRDataset.max_gs_num=${GS_COUNT}" \
    --gin_param="GaussianDiTPredictor.max_gaussians=${GS_COUNT}" \
    --gin_param="GaussianDiTPredictor.coordinate_mode='${COORDINATE_MODE}'" \
    --gin_param="GaussianDiT.patch_size=${DIT_PATCH_SIZE}" \
    --gin_param="GaussianDiT.patch_rope=${DIT_PATCH_ROPE}" \
    --gin_param="GaussianDiT.patch_rope_mode='${DIT_PATCH_ROPE_MODE}'" \
    --gin_param="GaussianDiT.morton_rank_encoding=${DIT_MORTON_RANK_ENCODING}" \
    --gin_param="flow_matching.gs_statistics_path='${GS_STATISTICS_PATH}'" \
    --gin_param="flow_matching.flow_steps=${FLOW_STEPS}" \
    --gin_param="flow_matching.coupling='${FLOW_COUPLING}'" \
    --gin_param="flow_matching.model_output_type='${MODEL_OUTPUT_TYPE}'" \
    --gin_param="flow_matching.prediction_type='${PREDICTION_TYPE}'" \
    --gin_param="flow_matching.eval_noise_seed=${EVAL_NOISE_SEED}" \
    --gin_param="training_augmentation.random_rotate=${RANDOM_ROTATE}" \
    --gin_param="training.eval_interval=${EVAL_INTERVAL}" \
    --gin_param="training.save_interval=${SAVE_INTERVAL}" \
    --gin_param="training.log_interval=${LOG_INTERVAL}" \
    --gin_param="training.ema_enabled=${EMA_ENABLED}" \
    --gin_param="training.statistics_mode='${GS_STATISTICS_MODE}'" \
    --gin_param="training.ema_decay=${EMA_DECAY}" \
    --gin_param="train2D/build_scheduler.warmup_step=${LR_WARMUP_STEPS}" \
    --gin_param="train2D/build_scheduler.warmup_start_factor=${LR_WARMUP_START_FACTOR}" \
    "${experiment_gin_args[@]}" \
    "$@"
