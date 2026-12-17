"""Read progress of the full training run without starting CUDA or Ray."""

import fcntl
import json
import math
import statistics
from collections import deque
from pathlib import Path

work = Path(__file__).resolve().parent / "work"
job = work / ("full-gpu23" if (work / "full-gpu23/pid").exists() else "full-gpu3")
if (work / "lora13/job.lock").exists():
    job = work / "lora13"
with (job / "job.lock").open() as handle:
    try:
        fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        print("Launcher inactive")
    except BlockingIOError:
        print("Launcher running, PID", (job / "pid").read_text().strip())
if (job / "availability").exists() and not (job / "mopd_latest").exists():
    print(
        "Waiting for GPU memory, index and free MiB:",
        (job / "availability").read_text().strip(),
    )
    raise SystemExit(0)
ckpt = job / "checkpoints/latest_checkpointed_iteration.txt"
print("Saved step:", ckpt.read_text().strip() if ckpt.exists() else "none")
run = (job / "mopd_latest").resolve()
print(run)
metrics = run / "metrics.jsonl"
if not metrics.exists():
    raise SystemExit("No metrics yet. Check console.log")
with metrics.open() as f:
    recent = [json.loads(line) for line in deque(f, maxlen=51) if line.endswith("\n")]
if not recent:
    raise SystemExit("Waiting for first complete step")
last = recent[-1]
step = last["step"]
total = 54840 // 2
print(f"Step {step}/{total} ({step / total:.3%}), {step * 2} samples")
for key in (
    "actor/loss",
    "actor/grad_norm",
    "actor/entropy",
    "actor/distillation/student_mass",
    "actor/distillation/teacher_mass",
):
    values = [row["data"][key] for row in recent]
    if not all(math.isfinite(v) for v in values):
        print("Nonfinite metric:", key)
    print(f"{key} {values[-1]:.5f}")
times = [row["data"]["timing_s/step"] for row in recent if row["step"] > 1][-50:]
if times:
    sec = statistics.mean(times)
    print(
        f"Recent mean {sec:.1f} s/step, rough remaining training time {(total - step) * sec / 86400:.1f} days"
    )
for k, v in last["data"].items():
    if k.startswith("val-core/") and k.endswith("/acc/mean@1"):
        print(k, v)
