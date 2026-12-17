"""Prepare the two-GPU LoRA experiment after applying veRL overlays."""
from pathlib import Path
from fix_training import edit

engine = "workers/engine/fsdp/transformer_impl.py"
edit(engine, "            module = get_peft_model(module, LoraConfig(**lora_config))", '''            module = get_peft_model(module, LoraConfig(**lora_config))
            if os.getenv("HOPD_LORA_ONLY") == "1":
                trainable = [(n, p) for n, p in module.named_parameters() if p.requires_grad]
                if not trainable or any(".lora_" not in n or ".language_model." not in n for n,p in trainable):
                    raise ValueError("Expected only language model LoRA weights to be trainable")
                module.print_trainable_parameters()
                print("LoRA trainable tensors", len(trainable), flush=True)'''.replace('os.getenv','__import__("os").getenv'))

manager = "utils/checkpoint/fsdp_checkpoint_manager.py"
edit(manager,"                    torch.save(model_state_dict, model_path)",'''                    if os.getenv("HOPD_LORA_ONLY") == "1":
                        from safetensors.torch import save_file
                        assert self.world_size == 1
                        adapter = os.path.join(local_path, "adapter")
                        os.makedirs(adapter, exist_ok=True)
                        weights = {k.replace(".default.weight", ".weight"): v.detach().cpu().contiguous().clone()
                                   for k, v in model_state_dict.items() if ".lora_" in k}
                        if not weights or not all(torch.isfinite(v).all() for v in weights.values()):
                            raise ValueError("Missing or nonfinite LoRA weights")
                        config = self.model._fsdp_wrapped_module.peft_config["default"]
                        config.save_pretrained(adapter)
                        model_path = os.path.join(adapter, "adapter_model.safetensors")
                        save_file(weights, model_path, metadata={"format": "pt"})
                    else:
                        torch.save(model_state_dict, model_path)''')
edit(manager,'''                local_model_path = copy_to_local(remote_model_path)
                model_state_dict = torch.load(local_model_path, weights_only=False)''','''                if os.getenv("HOPD_LORA_ONLY") == "1":
                    from safetensors.torch import load_file
                    assert self.world_size == 1
                    remote_model_path = os.path.join(local_path, "adapter", "adapter_model.safetensors")
                    local_model_path = remote_model_path
                    weights = load_file(local_model_path)
                    model_state_dict = self.model.state_dict()
                    keys = {k.replace(".default.weight", ".weight"): k
                            for k in model_state_dict if ".lora_" in k}
                    if not keys or keys.keys() != weights.keys():
                        raise ValueError("Adapter keys differ from this LoRA model")
                    model_state_dict.update({keys[k]: v for k,v in weights.items()})
                else:
                    local_model_path = copy_to_local(remote_model_path)
                    model_state_dict = torch.load(local_model_path, weights_only=False)''')

trainer="trainer/ppo/ray_trainer.py"
edit(trainer, "                            or self.global_steps % self.config.trainer.save_freq == 0",'''                            or (os.getenv("HOPD_LORA_ONLY") == "1" and self.global_steps == 2)
                            or self.global_steps % self.config.trainer.save_freq == 0''')
edit(trainer,"                progress_bar.update(1)", """                progress_bar.update(1)
                if self.global_steps == 2 and os.environ.get("HOPD_VERIFY_RESUME") == "1":
                    print("LoRA checkpoint written, returning for resume verification", flush=True)
                    progress_bar.close()
                    return""")
