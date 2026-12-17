"""Compare the same checkpoint's predictions with full and truncated attention."""

import io
import json
from pathlib import Path

import pyarrow.parquet as pq
import torch
from PIL import Image
from transformers import AutoProcessor, Qwen3VLForConditionalGeneration

job = Path("work/full-gpu23")
actor = job / "checkpoints/global_step_250/actor"
processor = AutoProcessor.from_pretrained("models/Qwen3-VL-2B-Instruct")
model = (
    Qwen3VLForConditionalGeneration.from_pretrained(
        "models/Qwen3-VL-2B-Instruct", dtype=torch.bfloat16, attn_implementation="sdpa"
    )
    .eval()
    .cuda()
)
state = torch.load(
    actor / "model_world_size_1_rank_0.pt",
    weights_only=True,
    map_location="cpu",
    mmap=True,
)
print(model.load_state_dict(state, strict=True))
traces = [
    json.loads(
        (job / "mopd_20261216_062140/rollouts" / f"{i}.jsonl")
        .read_text()
        .splitlines()[0]
    )
    for i in [1, 100, 200, 250]
]
pf = pq.ParquetFile("work/data/mopd/train_routed_mix.parquet")
for group in range(pf.num_row_groups):
    prompts = pf.read_row_group(group, columns=["prompt"]).to_pylist()
    for i, entry in enumerate(prompts):
        q = entry["prompt"][0]["content"].replace("<image>", "").strip()
        hit = next(
            (
                r
                for r in traces
                if q
                == r["input"]
                .removeprefix("user\n")
                .removesuffix("\nassistant\n")
                .strip()
            ),
            None,
        )
        if not hit:
            continue
        traces.remove(hit)
        im = Image.open(
            io.BytesIO(
                pf.read_row_group(group, columns=["images"])[0][i].as_py()[0]["bytes"]
            )
        ).convert("RGB")
        chat = [
            {
                "role": "user",
                "content": [
                    {"type": "image", "image": im},
                    {"type": "text", "text": q},
                ],
            }
        ]
        inputs = processor.apply_chat_template(
            chat,
            add_generation_prompt=True,
            tokenize=True,
            return_dict=True,
            return_tensors="pt",
            max_pixels=262144,
        ).to("cuda")
        ans = processor.tokenizer.encode(hit["output"], add_special_tokens=False)[:128]
        ids = torch.tensor([ans], device="cuda")
        inputs["input_ids"] = torch.cat((inputs["input_ids"], ids), dim=1)
        inputs["attention_mask"] = torch.ones_like(inputs.input_ids)
        with torch.inference_mode():
            pos, _ = model.model.get_rope_index(
                inputs.input_ids,
                inputs.image_grid_thw,
                attention_mask=inputs.attention_mask,
            )
            for mode in ("full", "legacy"):
                if mode == "legacy":
                    inputs.attention_mask[:, 128:] = 0
                logits = (
                    model(**inputs, position_ids=pos, logits_to_keep=len(ans) + 1)
                    .logits[0, :-1]
                    .float()
                )
                lp = logits.log_softmax(-1)
                print(
                    hit["step"],
                    inputs.input_ids.size(1),
                    mode,
                    "NLL",
                    round(torch.nn.functional.cross_entropy(logits, ids[0]).item(), 3),
                    "entropy",
                    round(-(lp.exp() * lp).sum(-1).mean().item(), 3),
                )
    if not traces:
        break
print("unmatched", len(traces))
