"""Adapt the pinned launch script for three Ray bundles on one or two physical GPUs."""

import os
from pathlib import Path

src = Path("work/local.sh").read_text()


def replace(old, new):
    global src
    assert src.count(old) == 1, old
    src = src.replace(old, new)


dual = os.getenv("HOPD_DUAL_GPU") == "1"
if not dual:
    replace(
        "export VERL_TEACHER_POOL_GPU_FRACTION=0.5",
        "export VERL_TEACHER_POOL_GPU_FRACTION=0.25",
    )
    replace("RAY_GPUS=$((STUDENT_GPUS + 1))", "RAY_GPUS=1")
replace(
    "    ray_kwargs.ray_init.num_cpus=16",
    f"    +ray_kwargs.ray_init.num_gpus={2 if dual else 1} "
    + chr(92)
    + "\n    ray_kwargs.ray_init.num_cpus=16",
)
replace(
    "teacher_models.text.inference.max_model_len=$MAX_NUM_TOKENS",
    "teacher_models.text.inference.max_model_len=8192",
)
replace(
    "    data.filter_overlong_prompts_workers=1",
    "    data.filter_overlong_prompts_workers=6",
)
# The original launcher repeats the overlay copy. Patch only after the last copy.
replace(
    "# Post-val Adam OOM",
    """python - <<'PATCH'
import os
from pathlib import Path
path = Path("verl/verl/single_controller/ray/base.py")
code = path.read_text()
old = 'teacher_fraction if resource_pool_name == "teacher_pool" else 1.0'
new = 'teacher_fraction if resource_pool_name == "teacher_pool" else (0.5 if resource_pool_name == "global_pool" and os.getenv("HOPD_SINGLE_GPU") == "1" else 1.0)'
assert code.count(old) == 1
path.write_text(code.replace(old, new))
PATCH
# Post-val Adam OOM""",
)


for key, cache in [("vl", 1610612736), ("text", 3221225472)]:
    prefix = f"    +distillation.teacher_models.{key}.inference."
    arg = prefix + "name=vllm"
    continuation = " " + chr(92) + "\n"
    replace(
        arg,
        continuation.join(
            [
                arg,
                prefix + "max_num_seqs=2",
                prefix + "engine_kwargs.vllm.kv_cache_memory_bytes=" + str(cache),
            ]
        ),
    )
Path("work/full23.sh" if dual else "work/full.sh").write_text(src)
