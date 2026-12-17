"""Prepare the pinned third-party sources for an isolated, local Ray job."""

import shutil
import subprocess
from pathlib import Path

root = Path(__file__).resolve().parent
exp = root / "harness/experiments/mopd"
for repo, sha in [
    ("harness", "540452aed4040772b7d9e0103f27ae122b062e58"),
    ("verl", "7796dd9a170095aa75d760ac467bf7b2343b8c45"),
]:
    assert (
        subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=root / repo, text=True
        ).strip()
        == sha
    )
shutil.copytree(exp / "verl_overlay/verl", root / "verl/verl", dirs_exist_ok=True)
setup = root / "verl/setup.py"
setup.write_text(setup.read_text().replace("numpy<2.0.0", "numpy==2.2.6"))
data = exp / "make_routed_parquet.py"
data.write_text(
    data.read_text().replace(
        "    df = pd.read_parquet(src)\n",
        """    if args.max_rows and args.max_rows > 0:
        import pyarrow.parquet as pq
        with pq.ParquetFile(src) as pf:
            df = next(pf.iter_batches(batch_size=args.max_rows)).to_pandas()
    else:
        df = pd.read_parquet(src)  # full dataset
""",
    )
)
s = (exp / "run_ls6.sh").read_text()


def cut(start, end, replacement):
    global s
    i = s.index(start)
    s = s[:i] + replacement + s[s.index(end, i) :]


cut("cleanup() {", "# Nested veRL", "")
s = s.replace("trap - EXIT\ncleanup\n", "")
cut(
    "unset RAY_ADDRESS",
    "MAX_NUM_TOKENS=",
    """unset RAY_ADDRESS
if [[ "${PREPARE_ONLY:-0}" == "1" ]]; then exit 0; fi
""",
)
s = s.replace('="Qwen/Qwen3', '="$MODEL_ROOT/Qwen3')
s = s.replace(
    "    data.train_files=",
    """    ray_kwargs.ray_init.num_cpus=16 \\
    +ray_kwargs.ray_init.address=local \\
    +ray_kwargs.ray_init._temp_dir=$RAY_JOB_TMP \\
    +ray_kwargs.ray_init.include_dashboard=False \\
    +ray_kwargs.ray_init.object_store_memory=8589934592 \\
    data.train_files=""",
)
s = s.replace("export RAY_memory_monitor_refresh_ms=0", "").replace(
    "export RAY_memory_usage_threshold=0.99", ""
)
s = s.replace("export OMP_NUM_THREADS=8", "export OMP_NUM_THREADS=2")
s = s.replace(
    "    trainer.save_freq=",
    "    trainer.max_actor_ckpt_to_keep=2 " + chr(92) + "\n    trainer.save_freq=",
)
s = s.replace("# Post-val Adam OOM", 'python "$HOPD_HOME/../fix_training.py"\n# Post-val Adam OOM')
(root / "work/local.sh").write_text(s)

# Avoid -inf - -inf in padded slots and an all-masked log_softmax.
loss = root / "verl/verl/trainer/distillation/fsdp/losses.py"
code = loss.read_text()
for tensor in ("student_on_omega", "teacher_logprobs.float()"):
    code = code.replace(
        f'F.log_softmax({tensor}.masked_fill(~valid, float("-inf")), dim=-1)',
        f"F.log_softmax({tensor}.masked_fill(~valid, torch.finfo(torch.float32).min), dim=-1).masked_fill(~valid, 0.0)",
    )
loss.write_text(code)

# MathVision includes a metadata field missing from the other two sets.
code = data.read_text()
if "setdefault('reason_effort'" not in code:
    data.write_text(
        code.replace(
            "    _write_parquet(df, out)",
            """    if args.eval:
        for meta in df['extra_info']:
            meta.setdefault('reason_effort', '')
    _write_parquet(df, out)""",
        )
    )

# M-RoPE rows have shape [4, tokens]. With equal lengths PyTorch infers
# the wrong packed dimension. Specify it whenever we rebuild position_ids.
utils = root / "verl/verl/utils/tensordict_utils.py"
code = utils.read_text()
if "def pack_batch_rows(" not in code:
    code += """

def pack_batch_rows(key, rows):
    if key == "position_ids" and rows[0].ndim == 2:
        lengths = [row.size(1) for row in rows]
        offsets = torch.tensor([0, *lengths], device=rows[0].device).cumsum(0)
        return torch.nested.nested_tensor_from_jagged(
            torch.cat(rows, dim=1), offsets=offsets, jagged_dim=2
        )
    return torch.nested.as_nested_tensor(list(rows), layout=torch.jagged)
"""
    for expr in (
        "tensors[i * chunk_size : (i + 1) * chunk_size]",
        "[tensor_lst[idx] for idx in indices]",
    ):
        before = f"torch.nested.as_nested_tensor(\n                {expr}, layout=torch.jagged\n            )"
        if expr.startswith("["):
            before = before.replace("\n", "\n    ")
        assert before in code, expr
        code = code.replace(before, f"pack_batch_rows(key, {expr})")
    utils.write_text(code)
padding = root / "verl/verl/workers/utils/padding.py"
padding.write_text(
    padding.read_text().replace(
        "torch.nested.as_nested_tensor(position_ids_list, layout=torch.jagged)",
        'tu.pack_batch_rows("position_ids", position_ids_list)',
    )
)
