"""Patch the pinned veRL checkout after installing its paper overlays."""

from pathlib import Path

root = Path(__file__).resolve().parent / "verl/verl"


def edit(file, old, new):
    path = root / file
    text = path.read_text()
    if new in text:
        return
    if text.count(old) != 1:
        raise RuntimeError(f"Unexpected source in {file}: {old[:80]}")
    path.write_text(text.replace(old, new))


fsdp = "workers/engine/fsdp/transformer_impl.py"
path = root / fsdp
code = path.read_text()
if (
    "attention_mask_list = [torch.ones_like(t, dtype=torch.int32) for t in loss_mask]"
    in code
):
    start = code.index(
        "                attention_mask_list = [torch.ones_like(t, dtype=torch.int32) for t in loss_mask]"
    )
    end = code.index("                model_inputs = {", start)
    edit(
        fsdp,
        code[start:end],
        """                # After unpadding, attention covers prompt AND response.
                # The response-only loss mask cannot determine input lengths.
                attention_mask = (
                    torch.arange(input_ids.shape[1], device=input_ids.device)[None, :]
                    < seq_len_effective[:, None]
                ).int()

""",
    )
    edit(
        fsdp,
        '                loss_mask = micro_batch["loss_mask"]\n',
        "                # Derive valid input lengths from nested input_ids.\n",
    )

teacher = "experimental/teacher_loop/teacher_manager.py"
edit(
    teacher,
    """        resp_src = text_prompt_len
        resp_dst = max(prompt_len, 0)
        n = min(student_len - resp_dst, text_ids.shape[0] - resp_src)""",
    """        # vLLM extraction drops the leading None and pads a dummy final row.
        # Logits at prompt_len - 1 predict the first response token.
        resp_src = max(text_prompt_len - 1, 0)
        resp_dst = max(prompt_len - 1, 0)
        n = min(student_len - 1 - resp_dst, text_ids.shape[0] - 1 - resp_src)""",
)

# Never generate visual placeholders in a text answer. Keep visual prompt IDs intact.
agent = "experimental/agent_loop/agent_loop.py"
edit(
    agent,
    "        # override sampling params for validation",
    """        if self.processor is not None and hasattr(self.processor, "image_token_id"):
            sampling_params["bad_words"] = [
                token for token in ("<|vision_start|>", "<|vision_end|>", "<|vision_pad|>",
                                    "<|image_pad|>", "<|video_pad|>")
                if token in self.tokenizer.all_special_tokens
            ]
        # override sampling params for validation""",
)
edit(
    agent,
    "        if image_grid_thw is not None:\n            images_seqlens =",
    """        if image_grid_thw is not None:
            image_id = self.processor.image_token_id
            merge = self.processor.image_processor.merge_size
            expected = int((image_grid_thw.prod(-1) // (merge * merge)).sum())
            observed = output.prompt_ids.count(image_id)
            generated = output.response_ids.count(image_id)
            if observed != expected or generated:
                raise ValueError(f"Image token alignment: prompt={observed}, features={expected}, response={generated}")
            images_seqlens =""",
)

# Preserve probability normalization even with the configured log floor.
losses = "trainer/distillation/fsdp/losses.py"
edit(
    losses,
    """        log_q = log_q.clamp_min(log_prob_min_clamp)
        log_p = log_p.clamp_min(log_prob_min_clamp)""",
    """        def normalized_floor(log_probs):
            floored = log_probs.clamp_min(log_prob_min_clamp)
            floored = floored.masked_fill(~valid, torch.finfo(floored.dtype).min)
            return F.log_softmax(floored, dim=-1).masked_fill(~valid, 0.0)
        log_q = normalized_floor(log_q)
        log_p = normalized_floor(log_p)""",
)

# During a temporary single-card recovery, hand over only at a completed save.
edit(
    "trainer/ppo/ray_trainer.py",
    "                logger.log(data=metrics, step=self.global_steps)\n\n                progress_bar.update(1)",
    """                logger.log(data=metrics, step=self.global_steps)

                if (not is_last_step and os.environ.get("HOPD_HANDOVER") == "1"
                        and self.global_steps % self.config.trainer.save_freq == 0):
                    import subprocess
                    try:
                        free = subprocess.check_output(
                            ["nvidia-smi", "-i", "2", "--query-gpu=memory.free",
                             "--format=csv,noheader,nounits"], timeout=10, text=True)
                        if int(free.strip()) >= 57344:
                            print(f"Dual GPU handover at {self.global_steps}", flush=True)
                            progress_bar.close()
                            return
                    except (OSError, ValueError, subprocess.SubprocessError) as exc:
                        print(f"GPU availability check failed: {exc}", flush=True)
                progress_bar.update(1)""",
)

# Restore retention bookkeeping across the single-to-dual GPU handover.
edit(
    "utils/checkpoint/fsdp_checkpoint_manager.py",
    "            self.ensure_checkpoint_capacity(max_ckpt_to_keep)",
    """            if not self.previous_saved_paths and os.getenv("HOPD_REPAIRED_RUN") == "1":
                from pathlib import Path
                base = Path(local_path).parent.parent
                self.previous_saved_paths = [
                    str(base / f"global_step_{s}" / "actor")
                    for s in range(300, global_step, 50)
                    if (base / f"global_step_{s}" / "actor" / "fsdp_config.json").is_file()
                ]
            self.ensure_checkpoint_capacity(max_ckpt_to_keep)""",
)
