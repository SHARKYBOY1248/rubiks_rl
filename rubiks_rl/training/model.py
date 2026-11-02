"""Loading the policy (optionally with LoRA) and accessing the frozen reference model."""

from __future__ import annotations

from contextlib import contextmanager

import torch


def resolve_device(name: str) -> torch.device:
    if name != "auto":
        return torch.device(name)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def resolve_dtype(name: str, device: torch.device) -> torch.dtype:
    if name == "auto":
        return torch.bfloat16 if device.type == "cuda" else torch.float32
    return getattr(torch, name)


def load_policy(cfg, device: torch.device):
    """Returns (model, ref_model, tokenizer). With LoRA, ref_model is None and the
    reference is the same model with its adapter disabled."""
    from transformers import AutoModelForCausalLM, AutoTokenizer

    dtype = resolve_dtype(cfg.dtype, device)
    tokenizer = AutoTokenizer.from_pretrained(cfg.model_name)
    model = AutoModelForCausalLM.from_pretrained(cfg.model_name, dtype=dtype).to(device)
    ref_model = None
    if cfg.use_lora:
        from peft import LoraConfig, PeftModel, get_peft_model
        if cfg.init_adapter:
            model = PeftModel.from_pretrained(model, cfg.init_adapter, is_trainable=True)
        else:
            lora = LoraConfig(r=cfg.lora_rank, lora_alpha=cfg.lora_alpha, lora_dropout=0.0,
                              target_modules=cfg.lora_target_modules, task_type="CAUSAL_LM")
            model = get_peft_model(model, lora)
    else:
        ref_model = AutoModelForCausalLM.from_pretrained(cfg.model_name, dtype=dtype).to(device)
        ref_model.eval().requires_grad_(False)
    if cfg.gradient_checkpointing:
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    return model, ref_model, tokenizer


@contextmanager
def reference(model, ref_model):
    """The frozen reference policy: a separate model, or the LoRA model with its adapter off."""
    if ref_model is not None:
        yield ref_model
    else:
        with model.disable_adapter():
            yield model
