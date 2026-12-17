"""Exercise the fork's padded union KL with and without probability clipping."""

import torch
from verl.trainer.distillation.fsdp.losses import reverse_kl_on_omega

for floor in (None, -10.0):
    x = torch.randn(2, 7, requires_grad=True)
    ids = torch.tensor([[1, 4, -1], [-1, -1, -1]])
    lp = torch.tensor([[-0.4, -1.1, -10], [-10, -10, -10]])
    kl = reverse_kl_on_omega(x, ids, lp, floor)[0]
    q = x[0, [1, 4]].log_softmax(-1)
    p = lp[0, :2].log_softmax(-1)
    torch.testing.assert_close(kl[0], (q.exp() * (q - p)).sum())
    assert kl[1] == 0
    kl.sum().backward()
    assert x.grad.isfinite().all() and x.grad[1].abs().sum() == 0
print("padded reverse KL and gradients OK")
