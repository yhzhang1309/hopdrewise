#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
job="$PWD/work/full-gpu23"
export HOPD_REPAIRED_RUN=1
test -s "$job/checkpoints/latest_checkpointed_iteration.txt"
export HOPD_LOG_DIR="$job" SAVE_DIR="$job/checkpoints"
# Continue with the same global batch and scheduler while GPU 2 is busy.
if (( $(nvidia-smi -i 2 --query-gpu=memory.free --format=csv,noheader,nounits) < 57344 )); then
    (
        exec 8>"$job/job.lock"
        flock -n 8 || exit 1
        echo "$BASHPID" > "$job/pid"
        export HOPD_HANDOVER=1 HOPD_DUAL_GPU=0
        free=$(nvidia-smi -i 3 --query-gpu=memory.free --format=csv,noheader,nounits)
        (( free >= 76000 )) || exit 1
        exec bash ./full_gpu3.sh
    )
    step=$(cat "$SAVE_DIR/latest_checkpointed_iteration.txt")
    (( step < 27420 )) || exit 0
fi
exec bash ./full_gpu23.sh
