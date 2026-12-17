#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
mkdir -p work/full-gpu23
exec 9>work/full-gpu23/job.lock
flock -n 9 || { echo 'A full training run is already active'; exit 1; }
echo $$ > work/full-gpu23/pid
export CUDA_VISIBLE_DEVICES=2,3 CUDA_DEVICE_ORDER=PCI_BUS_ID
export HOPD_SINGLE_GPU=0 HOPD_DUAL_GPU=1 HOPD_TEACHERS_SHARE_GPU=1 MOPD_FULL=1
export HOPD_HOME="$PWD/harness" HOPD_VENV="$PWD/.venv" HOPD_VERL_HOME="$PWD/verl"
export HOPD_SCRATCH="$PWD/work" MODEL_ROOT="$PWD/models" HOPD_ENV_SCRIPT=""
export HOPD_LOG_DIR="$PWD/work/full-gpu23" HOPD_DATA_ROOT="$PWD/work/data"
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
bash -n work/full23.sh
CUDA_VISIBLE_DEVICES="" python check_positions.py
# Ray may place the student on either card. Leave headroom for Adam.
while true; do
    if info=$(nvidia-smi -i 2,3 --query-gpu=index,memory.free --format=csv,noheader,nounits); then
        printf '%s %s\n' "$(date -u +%FT%TZ)" "$(echo "$info" | tr '\n' ' ')" > "$HOPD_LOG_DIR/availability"
        if awk -F, '$2 >= 57344 {ok[$1]=1} END {exit !(ok[2] && ok[3])}' <<<"$info"; then
            break
        fi
    fi
    sleep 60
done
echo "Starting training $(date -u)"
python - <<'CHECK'
import torch, subprocess
actual = [str(torch.cuda.get_device_properties(i).uuid) for i in range(torch.cuda.device_count())]
expected = subprocess.check_output(["nvidia-smi","-i","2,3","--query-gpu=uuid","--format=csv,noheader"],text=True).replace("GPU-","").split()
assert len(actual)==2 and set(actual)==set(expected), (actual,expected)
print(actual)
CHECK
exec bash work/full23.sh
