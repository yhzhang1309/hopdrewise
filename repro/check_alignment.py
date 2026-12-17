"""Regression tests on actual Qwen token IDs and the fork's teacher tables."""

from types import SimpleNamespace

import torch
from transformers import AutoProcessor
from verl.experimental.teacher_loop.teacher_manager import (
    AsyncTeacherLLMServerManager,
    mix_teacher_union_logprobs,
)
from verl.trainer.distillation.fsdp.losses import reverse_kl_on_omega
from vllm import SamplingParams
from vllm.tokenizers.hf import get_cached_tokenizer

proc = AutoProcessor.from_pretrained("models/Qwen3-VL-2B-Instruct")
tokens = [
    s
    for s in proc.tokenizer.all_special_tokens
    if s.startswith(("<|vision_", "<|image_pad", "<|video_pad"))
]
params = SamplingParams(bad_words=tokens)
params.update_from_tokenizer(get_cached_tokenizer(proc.tokenizer))
assert [151655] in params.bad_words_token_ids and [151656] in params.bad_words_token_ids
assert [proc.tokenizer.eos_token_id] not in params.bad_words_token_ids
manager = SimpleNamespace(
    distillation_loss_config=SimpleNamespace(log_prob_min_clamp=-10.0)
)
for p, t, r in [(7, 2, 1), (4, 9, 3), (9, 4, 3)]:
    ids = torch.arange(t + r)[:, None]
    aligned, _ = AsyncTeacherLLMServerManager._align_text_tables(
        manager, ids, torch.zeros_like(ids, dtype=torch.float), p + r, p, t
    )
    assert aligned[p - 1 : -1, 0].tolist() == list(range(t - 1, t + r - 1))
    assert aligned[-1, 0] == -1
vl = torch.tensor([[0, 1]])
tx = torch.tensor([[1, 2]])
ids, lp, stats = mix_teacher_union_logprobs(
    vl, torch.zeros_like(vl).float(), tx, torch.zeros_like(tx).float(), temperature=0.5
)
assert stats["alpha_vl"] == 0.5
x = torch.tensor([[0.0, 1.0, 2.0, -2.0]], requires_grad=True)
kl = reverse_kl_on_omega(x, ids, lp, -10.0)[0].sum()
q = x[0, :3].softmax(0)
reference = (q * (q.log() - torch.tensor([0.25, 0.5, 0.25]).log())).sum()
torch.testing.assert_close(kl, reference)
torch.testing.assert_close(
    torch.autograd.grad(kl, x)[0], torch.autograd.grad(reference, x)[0]
)
print("Visual exclusions, first/last response logits, union KL and gradient passed")
