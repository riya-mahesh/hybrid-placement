"""Shared attention kernels: RoPE, linear-attention feature maps, softmax and linear attention.

Linear attention is computed in its *parallel* (masked quadratic) form:
    o_t = sum_{i<=t} phi(q_t)·phi(k_i) v_i / sum_{i<=t} phi(q_t)·phi(k_i)
This is mathematically identical to the recurrent form S_t = S_{t-1} + phi(k_t) v_t^T,
but simpler and fast on GPUs at the sequence lengths used here. We care about *quality*
of placements, not wall-clock speed, so this is fine for the experiments.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


def rotate_half(x):
    x1, x2 = x.chunk(2, dim=-1)
    return torch.cat((-x2, x1), dim=-1)


def apply_rope(x, cos, sin):
    """x: (B, H, T, D); cos/sin: (B or 1, T, D)."""
    return x * cos.unsqueeze(1) + rotate_half(x) * sin.unsqueeze(1)


class RotaryCache(nn.Module):
    def __init__(self, dim, base=10000.0):
        super().__init__()
        inv = 1.0 / (base ** (torch.arange(0, dim, 2).float() / dim))
        self.register_buffer("inv_freq", inv, persistent=False)

    def forward(self, T, device, dtype):
        t = torch.arange(T, device=device, dtype=torch.float32)
        f = torch.outer(t, self.inv_freq.to(device))
        emb = torch.cat([f, f], dim=-1)
        return emb.cos()[None].to(dtype), emb.sin()[None].to(dtype)


class FeatureMap(nn.Module):
    """Per-head feature map phi for linear attention.

    kind='hedgehog': phi(x) = [softmax(xW + b), softmax(-(xW + b))]  (Hedgehog, 2402.04347), W init = I
    kind='elu':      phi(x) = elu(x) + 1                                (Katharopoulos et al.)
    """

    def __init__(self, n_heads, head_dim, kind="hedgehog"):
        super().__init__()
        self.kind = kind
        if kind == "hedgehog":
            self.weight = nn.Parameter(torch.eye(head_dim).repeat(n_heads, 1, 1))
            self.bias = nn.Parameter(torch.zeros(n_heads, 1, head_dim))
        elif kind != "elu":
            raise ValueError(kind)

    def forward(self, x):  # (B, H, T, D) -> (B, H, T, F)
        x = x.float()
        if self.kind == "elu":
            return F.elu(x) + 1.0
        z = torch.einsum("bhtd,hde->bhte", x, self.weight.float()) + self.bias.float()
        return torch.cat([torch.softmax(z, -1), torch.softmax(-z, -1)], dim=-1)


def causal_allowed(T, device):
    return torch.ones(T, T, dtype=torch.bool, device=device).tril()


def softmax_attn(q, k, v, allowed=None, return_probs=False):
    """allowed: bool mask broadcastable to (B, H, Tq, Tk), True = may attend. None = causal."""
    if not return_probs:
        if allowed is None:
            return F.scaled_dot_product_attention(q, k, v, is_causal=True), None
        return F.scaled_dot_product_attention(q, k, v, attn_mask=allowed), None
    if allowed is None:
        allowed = causal_allowed(q.shape[-2], q.device)
    s = (q.float() @ k.float().transpose(-1, -2)) * q.shape[-1] ** -0.5
    s = s.masked_fill(~allowed, float("-inf"))
    p = s.softmax(-1)
    return (p @ v.float()).to(v.dtype), p


def linear_attn(qf, kf, v, allowed, eps=1e-6):
    """qf, kf: feature-mapped queries/keys (B, H, T, F); allowed: bool (.., Tq, Tk)."""
    a = (qf.float() @ kf.float().transpose(-1, -2)) * allowed
    out = (a @ v.float()) / (a.sum(-1, keepdim=True) + eps)
    return out.to(v.dtype)
