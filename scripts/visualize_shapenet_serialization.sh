#!/bin/bash
set -euo pipefail

cd "$(dirname "$0")/.."

PYTHON_BIN=${PYTHON_BIN:-python}
DATASET_ROOT=${DATASET_ROOT:-/project/ricky/shapenet-sr-data}
GS_DATASET_ROOT=${GS_DATASET_ROOT:-/project/ricky/shapenet-sr-data-default-4096}
RESOLUTION=${RESOLUTION:-128}
GS_COUNT=${GS_COUNT:-4096}
TRAIN_SCENE_LIST=${TRAIN_SCENE_LIST:-${GS_DATASET_ROOT}/shapenet/${RESOLUTION}/train_scenes.csv}
TEST_SCENE_LIST=${TEST_SCENE_LIST:-${GS_DATASET_ROOT}/shapenet/${RESOLUTION}/test_scenes.csv}
SPLAT_DIR=${SPLAT_DIR:-${GS_DATASET_ROOT}/shapenet/${RESOLUTION}/gsplat}
SPLIT=${SPLIT:-train}
SCENE_NAME=${SCENE_NAME:-}
HOST=${HOST:-127.0.0.1}
PORT=${PORT:-8085}

exec "${PYTHON_BIN}" scripts/visualize_shapenet_serialization.py \
    --splat_dir="${SPLAT_DIR}" --scene_name="${SCENE_NAME}" --split="${SPLIT}" \
    --gs_count="${GS_COUNT}" --host="${HOST}" --port="${PORT}" \
    --gin_param="dataset_root='${DATASET_ROOT}'" \
    --gin_param="shapenet_gs_root='${GS_DATASET_ROOT}'" \
    --gin_param="train_scene_list='${TRAIN_SCENE_LIST}'" \
    --gin_param="test_scene_list='${TEST_SCENE_LIST}'" \
    --gin_param="SplatFactoSRDataset.src_resolution=${RESOLUTION}" \
    --gin_param="SplatFactoSRDataset.tgt_resolution=${RESOLUTION}" \
    "$@"
