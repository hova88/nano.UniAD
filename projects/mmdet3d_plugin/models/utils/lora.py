import torch
import torch.nn as nn
import torch.nn.functional as F


class LoRALinear(nn.Module):
    """Lightweight LoRA adapter wrapping a frozen nn.Linear."""

    def __init__(self, base: nn.Linear, rank=8, alpha=16.0, dropout=0.0):
        super().__init__()
        if not isinstance(base, nn.Linear):
            raise TypeError(f'LoRALinear expects nn.Linear, got {type(base)}')
        self.base = base
        self.rank = rank
        self.alpha = alpha
        self.scale = alpha / rank
        self.lora_enabled = True

        in_features = base.in_features
        out_features = base.out_features
        self.lora_A = nn.Parameter(torch.zeros(rank, in_features))
        self.lora_B = nn.Parameter(torch.zeros(out_features, rank))
        nn.init.kaiming_uniform_(self.lora_A, a=5 ** 0.5)
        nn.init.normal_(self.lora_B, std=1e-3)

        self.dropout = nn.Dropout(dropout) if dropout > 0 else nn.Identity()

        for param in self.base.parameters():
            param.requires_grad = False

    @property
    def weight(self):
        return self.base.weight

    @property
    def bias(self):
        return self.base.bias

    @property
    def in_features(self):
        return self.base.in_features

    @property
    def out_features(self):
        return self.base.out_features

    def set_lora_enabled(self, enabled: bool):
        self.lora_enabled = enabled

    def forward(self, x):
        out = self.base(x)
        if self.lora_enabled:
            lora_out = self.dropout(x) @ self.lora_A.t() @ self.lora_B.t()
            out = out + self.scale * lora_out
        return out


def _replace_linear(parent, name, linear, rank, alpha, dropout):
    lora = LoRALinear(linear, rank=rank, alpha=alpha, dropout=dropout)
    setattr(parent, name, lora)
    return lora


def apply_lora_to_planning_head(head, rank=8, alpha=16.0, dropout=0.0):
    """Apply LoRA to selected planning-head linear layers."""
    lora_modules = []

    if isinstance(head.mlp_fuser[0], nn.Linear):
        lora = _replace_linear(head.mlp_fuser, '0', head.mlp_fuser[0], rank, alpha, dropout)
        lora_modules.append(lora)

    for layer in head.attn_module.layers:
        for attr in ('linear1', 'linear2'):
            linear = getattr(layer, attr)
            if isinstance(linear, nn.Linear):
                lora = _replace_linear(layer, attr, linear, rank, alpha, dropout)
                lora_modules.append(lora)
        for attn_name in ('self_attn', 'multihead_attn'):
            attn = getattr(layer, attn_name, None)
            if attn is not None and isinstance(attn.out_proj, nn.Linear):
                lora = _replace_linear(attn, 'out_proj', attn.out_proj, rank, alpha, dropout)
                lora_modules.append(lora)

    for idx, module in enumerate(head.reg_branch):
        if isinstance(module, nn.Linear):
            lora = _replace_linear(head.reg_branch, str(idx), module, rank, alpha, dropout)
            lora_modules.append(lora)

    head._lora_modules = lora_modules
    return lora_modules


def set_planning_head_lora_enabled(head, enabled: bool):
    modules = getattr(head, '_lora_modules', None)
    if modules is None:
        return
    for module in modules:
        module.set_lora_enabled(enabled)


def iter_planning_head_lora_parameters(head):
    modules = getattr(head, '_lora_modules', None)
    if modules is None:
        return []
    params = []
    for module in modules:
        params.extend([module.lora_A, module.lora_B])
    return params
