"""Regression test for the equal-length M-RoPE batch at step 105."""

import torch
from tensordict import TensorDict
from verl.utils import tensordict_utils as tu
from verl.utils.seqlen_balancing import rearrange_micro_batches
from verl.workers.utils.padding import left_right_2_no_padding

for lengths in ([380, 380], [379, 380], [380]):
    n = len(lengths)
    pos = torch.arange(n * 4 * 380).reshape(n, 4, 380)
    mask = torch.arange(380)[None, :] < torch.tensor(lengths)[:, None]
    batch = TensorDict(
        {
            "position_ids": pos,
            "input_ids": pos[:, 0],
            "attention_mask": mask.long(),
            "response_mask": mask[:, :128],
        },
        batch_size=[n],
    )
    batch = left_right_2_no_padding(batch)
    tu.maybe_fix_3d_position_ids(batch)
    for budget in (380, 2176):
        parts, groups = rearrange_micro_batches(batch, max_token_len=budget)
        for part, group in zip(parts, groups, strict=True):
            for row, idx in zip(part["position_ids"].unbind(), group, strict=True):
                torch.testing.assert_close(row, pos[idx, :, : lengths[idx]])
    selected = tu.index_select_tensor_dict(batch, list(reversed(range(n))))
    for part in [selected, *tu.chunk_tensordict(selected, n)]:
        tu.maybe_fix_3d_position_ids(part)
        ids = part["position_ids"]
        assert (
            ids.offsets().diff().tolist() == part["input_ids"].offsets().diff().tolist()
        )
        padded = torch.nested.to_padded_tensor(ids, 0, output_size=(len(part), 4, 380))
        for i, row in enumerate(ids.unbind()):
            torch.testing.assert_close(row, padded[i, :, : row.size(1)])
    for i, row in enumerate(selected["position_ids"].unbind()):
        torch.testing.assert_close(row, pos[n - 1 - i, :, : lengths[n - 1 - i]])
    print("OK", lengths)
