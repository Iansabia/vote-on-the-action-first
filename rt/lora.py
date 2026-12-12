"""Minimal LoRA for Alpamayo 1.5's language model (no peft; runs on CUDA and MPS).
add_lora(model) wraps the q/k/v/o and gate/up/down projections of every text layer with trainable
low-rank adapters; everything else stays frozen. The vision tower and the action expert are untouched.
set_lora(model, False) turns the adapters off (e.g. a frozen-prefix pass on the Mac).
Saved files hold only the adapter tensors plus their settings, so load_lora rebuilds them itself."""
import math

import torch
from torch import nn

TARGETS = ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj")


class LoRALinear(nn.Module):
    def __init__(self, base: nn.Linear, r: int, alpha: float):
        super().__init__()
        self.base, self.r, self.scale, self.on = base, r, alpha / r, True
        dev = base.weight.device
        self.lora_A = nn.Parameter(torch.empty(r, base.in_features, device=dev, dtype=torch.float32))
        self.lora_B = nn.Parameter(torch.zeros(base.out_features, r, device=dev, dtype=torch.float32))
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))  # B = 0, so training starts at the base model

    @property
    def weight(self):
        return self.base.weight

    @property
    def bias(self):
        return self.base.bias

    def forward(self, x):
        y = self.base(x)
        if not self.on:
            return y
        return y + ((x.float() @ self.lora_A.t()) @ self.lora_B.t() * self.scale).to(y.dtype)


def text_model(model):
    return model.vlm.model.language_model


def add_lora(model, r=32, alpha=64, targets=TARGETS):
    for p in model.parameters():
        p.requires_grad_(False)
    n = 0
    for _, mod in list(text_model(model).named_modules()):
        for name, child in list(mod.named_children()):
            if name in targets and isinstance(child, nn.Linear):
                setattr(mod, name, LoRALinear(child, r, alpha))
                n += 1
    model._lora_cfg = {"r": r, "alpha": alpha, "targets": list(targets)}
    return n


def lora_params(model):
    return [p for n, p in model.named_parameters() if "lora_" in n]


def set_lora(model, on: bool):
    for m in text_model(model).modules():
        if isinstance(m, LoRALinear):
            m.on = on


def save_lora(model, path, extra=None):
    sd = {k: v.detach().cpu() for k, v in model.state_dict().items() if "lora_" in k}
    torch.save({"cfg": model._lora_cfg, "state": sd, "extra": extra or {}}, path)


def load_lora(model, path):
    ck = torch.load(path, map_location="cpu", weights_only=False)
    if not hasattr(model, "_lora_cfg"):
        add_lora(model, **ck["cfg"])
    missing, unexpected = model.load_state_dict(ck["state"], strict=False)
    bad = [k for k in missing if "lora_" in k] + list(unexpected)
    assert not bad, f"LoRA keys did not match: {bad[:5]}"
    print(f"loaded LoRA {path} ({len(ck['state'])} tensors, r={ck['cfg']['r']})", flush=True)
    return ck.get("extra", {})
