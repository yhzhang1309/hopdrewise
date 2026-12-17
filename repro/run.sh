#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export HOPD_HOME="$PWD/harness" HOPD_VENV="$PWD/.venv" HOPD_VERL_HOME="$PWD/verl"
export HOPD_SCRATCH="$PWD/work" MODEL_ROOT="$PWD/models" HOPD_ENV_SCRIPT=""
export HOPD_LOG_DIR="$PWD/work/logs" HOPD_DATA_ROOT="$PWD/work/data"
export HOPD_PAPER=1 MOPD_MAX_ROWS=2048 STEPS="${STEPS:-80}"
export TEST_FREQ="${TEST_FREQ:-$STEPS}" SAVE_FREQ="${SAVE_FREQ:-20}"
export VAL_SETS=all VAL_BEFORE_TRAIN=False TRAIN_BSZ=2 STUDENT_GPUS=1
export TEACHER_GPU_UTIL=0.28 STUDENT_GPU_UTIL=0.20
export HOPD_SKIP_IMPORT_CHECK=1 HOPD_SKIP_FILTER=1
export SKIP_INSTALL=1 HF_HUB_OFFLINE=1 WANDB_MODE=disabled RAY_USAGE_STATS_ENABLED=0 VLLM_NO_USAGE_STATS=1
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=2
export CUDA_VISIBLE_DEVICES=0,2,3
export VLLM_ATTENTION_BACKEND=FLASH_ATTN VLLM_USE_FLASHINFER_SAMPLER=0
export RAY_DEDUP_LOGS=0 RAY_TMPDIR="$PWD/work"
export HF_HOME="$PWD/work/hf" XDG_CACHE_HOME="$PWD/work/cache"
export RAY_JOB_TMP=$(mktemp -d /tmp/hopd-ray.XXXXXXXX)
export SAVE_DIR="${SAVE_DIR:-$PWD/work/checkpoints/$(date +%Y%m%d-%H%M%S)}"
source .venv/bin/activate
python adapt.py
bash work/local.sh
