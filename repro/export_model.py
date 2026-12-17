"""Export the single-rank FSDP actor for Transformers inference."""

import argparse
import shutil
from pathlib import Path

import torch
from safetensors.torch import save_file
from transformers import AutoConfig, Qwen3VLForConditionalGeneration

parser = argparse.ArgumentParser()
parser.add_argument("checkpoint", type=Path, help="global_step_80 directory")
parser.add_argument("destination", type=Path)
args = parser.parse_args()
src = args.checkpoint / "actor"
cfg = AutoConfig.from_pretrained(src / "huggingface", local_files_only=True)
with torch.device("meta"):
    model = Qwen3VLForConditionalGeneration(cfg)
state = torch.load(
    src / "model_world_size_1_rank_0.pt",
    map_location="cpu",
    weights_only=True,
    mmap=True,
)
expected = model.state_dict()
assert state.keys() == expected.keys(), state.keys() ^ expected.keys()
weights = {}
for key, t in state.items():
    assert t.shape == expected[key].shape and torch.isfinite(t).all(), key
    weights[key] = t.to(torch.bfloat16, copy=True).contiguous()
shutil.copytree(src / "huggingface", args.destination)
save_file(weights, args.destination / "model.safetensors", metadata={"format": "pt"})
print(f"Exported {len(weights)} BF16 tensors to {args.destination}")
