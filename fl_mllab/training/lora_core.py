"""Pure torch LoRA algebra and serial cross-silo engine (no transformers import)."""
import copy
import hashlib
import math
import time
from dataclasses import asdict, dataclass

import torch
from torch import nn
from torch.nn import functional as F


def seed_of(*parts):
    return int.from_bytes(hashlib.sha256('/'.join(map(str, parts)).encode()).digest()[:8], 'little') % (2**63 - 1)


def cpu_tree(x):
    if torch.is_tensor(x):
        return x.detach().cpu().clone()
    if isinstance(x, dict):
        return {k: cpu_tree(v) for k, v in x.items()}
    if isinstance(x, (tuple, list)):
        return type(x)(cpu_tree(v) for v in x)
    return copy.deepcopy(x)


class LoRALinear(nn.Module):
    def __init__(self, base, rank, seed, fixed_a=False, exact=False, in_dim=None, out_dim=None):
        super().__init__()
        self.base = base.requires_grad_(False)
        self.rank, self.seed = rank, seed
        self.A = nn.Parameter(torch.empty(rank, in_dim or base.in_features, device=base.weight.device, dtype=torch.float32),
                              requires_grad=not fixed_a)
        self.B = nn.Parameter(torch.zeros(out_dim or base.out_features, rank, device=base.weight.device, dtype=torch.float32))
        self.register_buffer('delta', torch.zeros_like(base.weight, dtype=torch.float32) if exact else None)
        self.reset_adapter()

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

    @torch.no_grad()
    def reset_adapter(self):
        # CPU generation is stable across GPU models. alpha/r=1.
        g = torch.Generator(device='cpu').manual_seed(self.seed)
        a = torch.empty(self.A.shape, dtype=torch.float32)
        nn.init.kaiming_uniform_(a, a=math.sqrt(5), generator=g)
        self.A.copy_(a)
        self.B.zero_()

    def forward(self, x):
        if self.delta is not None:
            base = F.linear(x, self.base.weight, self.base.bias)
            # Neither autocast nor a bf16 output sum may erase a sub-ULP delta.
            # Keep this local projection's residual path and accumulation in fp32.
            with torch.autocast(device_type=x.device.type, enabled=False):
                xf = x.float()
                update = F.linear(F.linear(xf[..., :self.A.shape[1]], self.A), self.B)
                if update.shape[-1] != self.base.out_features:
                    update = F.pad(update, (0, self.base.out_features-update.shape[-1]))
                return base.float() + F.linear(xf, self.delta) + update
        # Autocast performs device dtype conversion while master factors remain fp32.
        update = F.linear(F.linear(x[..., :self.A.shape[1]], self.A), self.B)
        if update.shape[-1] != self.base.out_features:
            update = F.pad(update, (0, self.base.out_features-update.shape[-1]))
        return F.linear(x, self.base.weight, self.base.bias) + update


def attach_lora(model, rank, seed=0, fixed_a=False, exact=False, flux=False, expect_sd=False):
    model.requires_grad_(False)
    targets = []
    for name, mod in list(model.named_modules()):
        sd = ('transformer_blocks.' in name and ('.attn1.' in name or '.attn2.' in name)
              and name.endswith(('to_q', 'to_k', 'to_v', 'to_out.0')))
        fx = flux and '.attn.' in name and name.endswith(('to_q', 'to_k', 'to_v', 'to_out.0',
                                    'add_q_proj', 'add_k_proj', 'add_v_proj', 'to_add_out', 'to_qkv_mlp_proj', 'to_out'))
        if isinstance(mod, nn.Linear) and (fx if flux else sd):
            parent_path, key = name.rsplit('.', 1)
            parent = model.get_submodule(parent_path)
            in_dim = parent.inner_dim if flux and key == 'to_out' and hasattr(parent, 'mlp_hidden_dim') else None
            out_dim = 3*parent.inner_dim if flux and key == 'to_qkv_mlp_proj' else None
            layer = LoRALinear(mod, rank, seed_of(seed, name), fixed_a, exact, in_dim, out_dim)
            setattr(parent, key, layer)
            targets.append((name, layer.A.shape[1], layer.B.shape[0]))
    if not targets:
        raise ValueError('no attention projection targets found')
    coefficient = sum(i + o for _, i, o in targets)
    if expect_sd and (len(targets) != 128 or coefficient != 199296):
        raise ValueError(f'SD1.4 projection contract mismatch: {len(targets)=}, {coefficient=}')
    return {'targets': targets, 'coefficient': coefficient, 'rank': rank,
            'adapter_parameters': coefficient * rank}


def layers(model):
    return {n: m for n, m in model.named_modules() if isinstance(m, LoRALinear)}


def adapter(model):
    return {n + '.' + k: getattr(m, k).detach().clone() for n, m in layers(model).items() for k in ('A', 'B')}


def trainable(model):
    return {n: p for n, p in model.named_parameters() if p.requires_grad}


def lora_gradient_rms(model):
    """Global per-factor, per-element RMS; frozen is distinct from a zero gradient."""
    projections = list(layers(model).values())
    if not projections:
        raise ValueError('gradient RMS needs LoRA layers')
    result = {}
    for factor in ('A', 'B'):
        params = [getattr(m, factor) for m in projections]
        active = [p for p in params if p.requires_grad]
        count = sum(p.numel() for p in active)
        sums = []
        for p in active:
            if p.grad is None:
                raise FloatingPointError('missing LoRA '+factor+' gradient')
            # One scalar transfer per factor, not one transfer per projection.
            sums.append(p.grad.detach().double().square().sum())
        value = float(torch.stack(sums).sum().cpu()) if sums else None
        if value is not None and not math.isfinite(value):
            raise FloatingPointError('nonfinite LoRA '+factor+' gradient')
        result[factor] = {'rms': math.sqrt(value/count) if count else None,
                          'trainable_elements': count, 'total_elements': sum(p.numel() for p in params)}
    return result


@torch.no_grad()
def set_adapter(model, state):
    current = adapter(model)
    if set(current) != set(state):
        raise ValueError('adapter keys mismatch')
    for n, m in layers(model).items():
        for k in ('A', 'B'):
            value = state[n + '.' + k]
            if value.shape != getattr(m, k).shape or not torch.isfinite(value).all():
                raise ValueError('adapter shape/nonfinite')
            getattr(m, k).copy_(value)


def average(states, weights=None):
    weights = weights if weights is not None else [1 / len(states)] * len(states)
    if len(weights) != len(states) or abs(sum(weights) - 1) > 1e-7:
        raise ValueError('invalid aggregation weights')
    return {k: sum(s[k] * w for s, w in zip(states, weights)) for k in states[0]}


@torch.no_grad()
def merge_exact(model, states):
    for name, m in layers(model).items():
        if m.delta is None:
            raise ValueError('exact aggregation needs fp32 delta buffers')
        # Product/accumulation in master fp32, never merge into frozen bf16 base.
        with torch.autocast(device_type=m.delta.device.type, enabled=False):
            m.delta.add_(sum(s[name + '.B'].to(m.delta) @ s[name + '.A'].to(m.delta)
                             for s in states) / len(states))
        m.reset_adapter()


@torch.no_grad()
def merge_fedex(model, states):
    """FedEx Eq.(11)-(14): retain mean factors and accumulate only their residual."""
    if not states:
        raise ValueError('FedEx needs client states')
    # Master factors and products are fp32 even when called under autocast.
    for name, m in layers(model).items():
        if m.delta is None:
            raise ValueError('FedEx requires fp32 delta buffers')
        with torch.autocast(device_type=m.A.device.type, enabled=False):
            aa = [s[name+'.A'].to(m.A) for s in states]
            bb = [s[name+'.B'].to(m.B) for s in states]
            a, b = sum(aa)/len(states), sum(bb)/len(states)
            if not torch.isfinite(a).all() or not torch.isfinite(b).all():
                raise FloatingPointError('nonfinite FedEx factors')
            if len(states) > 1:
                error = sum(bk @ ak for bk, ak in zip(bb, aa))/len(states) - b @ a
                if not torch.isfinite(error).all():
                    raise FloatingPointError('nonfinite FedEx residual')
                m.delta.add_(error)
            if not torch.isfinite(m.delta).all():
                raise FloatingPointError('nonfinite FedEx accumulated delta')
            m.A.copy_(a)
            m.B.copy_(b)


