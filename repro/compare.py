"""Compare the local run against the pinned 3592945 metrics."""

import json
import math
import statistics
import sys
from pathlib import Path

root = Path(__file__).resolve().parent
run = Path(sys.argv[1]) if len(sys.argv) > 1 else root / "work/logs/mopd_latest"
reference = root / "harness/experiments/mopd/runs/mopd_3592945/cluster/metrics.jsonl"


def rows(file):
    return [json.loads(line) for line in file.read_text().splitlines() if line.strip()]


metrics = rows(run / "metrics.jsonl")
baseline = rows(reference)
assert [m["step"] for m in metrics] == list(range(1, len(metrics) + 1))
samples = [s for m in metrics for s in rows(run / "rollouts" / f"{m['step']}.jsonl")]
assert len(samples) == 2 * len(metrics)
print(f"{len(metrics)}/80 steps, {len(samples)} rollouts")
for key in (
    "actor/loss",
    "actor/grad_norm",
    "actor/distillation/teacher_mass",
    "timing_s/step",
):
    vals = [m["data"][key] for m in metrics]
    assert all(math.isfinite(v) for v in vals)
    print(
        f"{key}: first {vals[0]:.6f}, last {vals[-1]:.6f}, mean {statistics.mean(vals):.6f}"
    )
for key in ("used_text_prompt", "alpha_vl", "omega_k"):
    print(f"{key}: {statistics.mean(s[key] for s in samples):.6f}")


def accuracies(log):
    sizes = {"MathVista": 200, "MathVerse": 200, "MathVision": 304}
    result = {}
    for name in sizes:
        result[name] = next(
            v
            for k, v in log[-1]["data"].items()
            if k.startswith("val-core/") and name in k and k.endswith("/acc/mean@1")
        )
    result["Weighted"] = sum(result[name] * n for name, n in sizes.items()) / sum(
        sizes.values()
    )
    return result


if len(metrics) == 80:
    print("Dataset    Local   Reference   Delta (pp)")
    scores, ref = accuracies(metrics), accuracies(baseline)
    for name, a in scores.items():
        print(f"{name:10} {a:7.2%} {ref[name]:10.2%} {100 * (a - ref[name]):+8.2f}")

fallback = [
    s["step"]
    for s in samples
    if not all(math.isfinite(s[k]) for k in ("H_vl", "H_text"))
]
print(
    f"Dual teacher scores: {len(samples) - len(fallback)}/{len(samples)}. Single teacher steps: {fallback}"
)
