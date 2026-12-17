#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export HOPD_HOME="$PWD/harness" HOPD_VENV="$PWD/.venv" HOPD_VERL_HOME="$PWD/verl"
export HOPD_SCRATCH="$PWD/work" MODEL_ROOT="$PWD/models" HOPD_ENV_SCRIPT=""
export HOPD_LOG_DIR="$PWD/work/lora13" HOPD_DATA_ROOT="$PWD/work/data"
mkdir -p "$HOPD_LOG_DIR"
exec 9>"$HOPD_LOG_DIR/job.lock"
flock -n 9 || exit 1
echo $$ > "$HOPD_LOG_DIR/pid"
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1,3
export HOPD_SINGLE_GPU=0 HOPD_DUAL_GPU=1 HOPD_TEACHERS_SHARE_GPU=1 MOPD_FULL=1 HOPD_LORA_ONLY=1
export SAVE_DIR="$HOPD_LOG_DIR/checkpoints" RESUME_MODE=auto
unset STEPS HOPD_HANDOVER HOPD_REPAIRED_RUN RESUME_FROM_PATH
export HOPD_PAPER=1 MOPD_MAX_ROWS=0 TEST_FREQ=100000 SAVE_FREQ=50
export VAL_SETS=all VAL_BEFORE_TRAIN=False TRAIN_BSZ=2 STUDENT_GPUS=1
export TEACHER_GPU_UTIL=0.175 STUDENT_GPU_UTIL=0.19
export HOPD_SKIP_IMPORT_CHECK=1 HOPD_SKIP_FILTER=1
export SKIP_INSTALL=1 HF_HUB_OFFLINE=1 WANDB_MODE=disabled RAY_USAGE_STATS_ENABLED=0 VLLM_NO_USAGE_STATS=1
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=2
export VLLM_ATTENTION_BACKEND=FLASH_ATTN VLLM_USE_FLASHINFER_SAMPLER=0
export RAY_DEDUP_LOGS=0 RAY_TMPDIR="$PWD/work"
export HF_HOME="$PWD/work/hf" XDG_CACHE_HOME="$PWD/work/cache"
source .venv/bin/activate
while true; do
    if nvidia-smi -i 1,3 --query-gpu=index,memory.free --format=csv,noheader,nounits > "$HOPD_LOG_DIR/availability.tmp"; then
        mv "$HOPD_LOG_DIR/availability.tmp" "$HOPD_LOG_DIR/availability"
        if awk -F, '$2+0>=49152 {ok[$1]=1} END {exit !(ok[1] && ok[3])}' "$HOPD_LOG_DIR/availability"; then
            break
        fi
    fi
    sleep 30
done
echo "GPU 1 and 3 ready at $(date -u)"
python adapt.py
python single_gpu.py
python - <<'PY'
from pathlib import Path
s=Path("work/full23.sh").read_text()
s=s.replace('python "$HOPD_HOME/../fix_training.py"','python "$HOPD_HOME/../setup_lora.py"')
args = ["actor_rollout_ref.model.lora_rank=16", "actor_rollout_ref.model.lora_alpha=32",
        "actor_rollout_ref.model.target_modules=[q_proj,k_proj,v_proj,o_proj,gate_proj,up_proj,down_proj]",
        "actor_rollout_ref.rollout.load_format=auto"]
s=s.replace("    actor_rollout_ref.model.path=", "".join("    "+a+" "+chr(92)+"\n" for a in args)+"    actor_rollout_ref.model.path=")
s=s.replace("LR=1e-6","LR=1e-5")
assert "lora_rank=16" in s and "setup_lora.py" in s
Path("work/lora13/train.sh").write_text(s)
PY
python - <<'PY'
import subprocess,torch
actual = [str(torch.cuda.get_device_properties(i).uuid) for i in range(torch.cuda.device_count())]
expected = subprocess.check_output(["nvidia-smi","-i","1,3","--query-gpu=uuid","--format=csv,noheader"],text=True).replace("GPU-","").split()
assert len(actual)==2 and set(actual)==set(expected), (actual,expected)
print("LoRA GPU UUIDs",actual,flush=True)
PY
launch_training() {
    export RAY_JOB_TMP=$(mktemp -d /tmp/hopd-lora.XXXXXXXX)
    bash "$HOPD_LOG_DIR/train.sh"
}
if [[ ! -e "$SAVE_DIR/latest_checkpointed_iteration.txt" ]]; then
    export HOPD_VERIFY_RESUME=1
    launch_training
    [[ $(cat "$SAVE_DIR/latest_checkpointed_iteration.txt") == 2 ]]
    sleep 12
fi
export HOPD_VERIFY_RESUME=0
launch_training
