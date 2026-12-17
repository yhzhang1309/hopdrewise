#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
mkdir -p work/full-gpu3
exec 9>work/full-gpu3/job.lock
flock -n 9 || { echo 'A full training run is already active'; exit 1; }
echo $$ > work/full-gpu3/pid
export CUDA_VISIBLE_DEVICES=3 CUDA_DEVICE_ORDER=PCI_BUS_ID
export HOPD_SINGLE_GPU=1 HOPD_TEACHERS_SHARE_GPU=1 MOPD_FULL=1
export HOPD_HOME="$PWD/harness" HOPD_VENV="$PWD/.venv" HOPD_VERL_HOME="$PWD/verl"
export HOPD_SCRATCH="$PWD/work" MODEL_ROOT="$PWD/models" HOPD_ENV_SCRIPT=""
export HOPD_LOG_DIR="${HOPD_LOG_DIR:-$PWD/work/full-gpu3}" HOPD_DATA_ROOT="$PWD/work/data"
export SAVE_DIR="$HOPD_LOG_DIR/checkpoints" RESUME_MODE=auto
unset STEPS
export HOPD_PAPER=1 MOPD_MAX_ROWS=0 TEST_FREQ=100000 SAVE_FREQ=50
export VAL_SETS=all VAL_BEFORE_TRAIN=False TRAIN_BSZ=2 STUDENT_GPUS=1
export TEACHER_GPU_UTIL=0.175 STUDENT_GPU_UTIL=0.16
export HOPD_SKIP_IMPORT_CHECK=1 HOPD_SKIP_FILTER=1
export SKIP_INSTALL=1 HF_HUB_OFFLINE=1 WANDB_MODE=disabled RAY_USAGE_STATS_ENABLED=0 VLLM_NO_USAGE_STATS=1
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=2
export VLLM_ATTENTION_BACKEND=FLASH_ATTN VLLM_USE_FLASHINFER_SAMPLER=0
export RAY_DEDUP_LOGS=0 RAY_TMPDIR="$PWD/work"
export HF_HOME="$PWD/work/hf" XDG_CACHE_HOME="$PWD/work/cache"
export RAY_JOB_TMP=$(mktemp -d /tmp/hopd-full.XXXXXXXX)
source .venv/bin/activate
python adapt.py
python single_gpu.py
python -c 'import torch; assert torch.cuda.device_count()==1; print(torch.cuda.get_device_properties(0),flush=True)'
exec bash work/full.sh
