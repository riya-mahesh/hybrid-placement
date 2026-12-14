"""Small hybrid language model for the synthetic experiments.

Every head computes BOTH a softmax-attention output and a linear-attention output from the
same q, k, v, and mixes them with its gate g: o = g * softmax + (1 - g) * linear.
Branches whose gates are all exactly 0 (or 1) in a layer are skipped.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

from hp.attention import (FeatureMap, RotaryCache, apply_rope, causal_allowed,
                          linear_attn, softmax_attn)
from hp.gates import GateController


class Block(nn.Module):
    def __init__(self, d, H, fmap, idx):
        super().__init__()
        self.H, self.D, self.idx = H, d // H, idx
        self.ln1 = nn.LayerNorm(d)
        self.qkv = nn.Linear(d, 3 * d, bias=False)
        self.o = nn.Linear(d, d, bias=False)
        self.fq = FeatureMap(H, self.D, fmap)
        self.fk = FeatureMap(H, self.D, fmap)
        self.ln2 = nn.LayerNorm(d)
        self.mlp = nn.Sequential(nn.Linear(d, 4 * d), nn.GELU(), nn.Linear(4 * d, d))

    def attn(self, x, cos, sin, g, st):
        B, T, _ = x.shape
        q, k, v = self.qkv(x).view(B, T, 3, self.H, self.D).permute(2, 0, 3, 1, 4)
        q, k = apply_rope(q, cos, sin), apply_rope(k, cos, sin)
        need_soft = bool((g > 0).any()) or st["transfer"]
        need_lin = bool((g < 1).any()) or st["transfer"]
        o = 0.0
        gh = g.view(1, self.H, 1, 1).to(v.dtype)
        if need_soft:
            o_s, p = softmax_attn(q, k, v, None, return_probs=st["collect"])
            if st["collect"]:
                st["probs"][self.idx] = p
            o = o + gh * o_s
        if need_lin:
            o_l = linear_attn(self.fq(q), self.fk(k), v, st["allowed"])
            o = o + (1 - gh) * o_l
        if st["transfer"]:
            st["transfer_losses"].append(F.mse_loss(o_l.float(), o_s.detach().float()))
        return self.o(o.transpose(1, 2).reshape(B, T, -1))

    def forward(self, x, cos, sin, g, st):
        x = x + self.attn(self.ln1(x), cos, sin, g, st)
        return x + self.mlp(self.ln2(x))


class HybridLM(nn.Module):
    def __init__(self, vocab=8192, d_model=256, n_layers=8, n_heads=8, fmap="hedgehog",
                 granularity="head"):
        super().__init__()
        self.cfg = dict(vocab=vocab, d_model=d_model, n_layers=n_layers, n_heads=n_heads,
                        fmap=fmap, granularity=granularity)
        self.emb = nn.Embedding(vocab, d_model)
        self.blocks = nn.ModuleList(Block(d_model, n_heads, fmap, i) for i in range(n_layers))
        self.ln_f = nn.LayerNorm(d_model)
        self.head = nn.Linear(d_model, vocab, bias=False)
        self.rope = RotaryCache(d_model // n_heads)
        self.gates = GateController(n_layers, n_heads, granularity)
        self.apply(self._init)
        # runtime state shared with blocks
        self.st = dict(transfer=False, collect=False, probs={}, transfer_losses=[], allowed=None)

    @staticmethod
    def _init(m):
        if isinstance(m, (nn.Linear, nn.Embedding)):
            nn.init.normal_(m.weight, std=0.02)
            if getattr(m, "bias", None) is not None:
                nn.init.zeros_(m.bias)

    def forward(self, x):
        B, T = x.shape
        g = self.gates.sample()
        h = self.emb(x)
        cos, sin = self.rope(T, x.device, h.dtype)
        self.st["allowed"] = causal_allowed(T, x.device)
        self.st["transfer_losses"] = []
        for i, blk in enumerate(self.blocks):
            h = blk(h, cos, sin, g[i], self.st)
        return self.head(self.ln_f(h))

    def weight_params(self):
        return [p for n, p in self.named_parameters() if not n.startswith("gates.")]

    def fmap_params(self):
        return [p for n, p in self.named_parameters() if ".fq." in n or ".fk." in n]


def save_ckpt(model, path, **extra):
    torch.save({"cfg": model.cfg, "state": model.state_dict(), **extra}, path)


def load_ckpt(path, device="cpu"):
    ck = torch.load(path, map_location=device, weights_only=False)
    m = HybridLM(**ck["cfg"]).to(device)
    m.load_state_dict(ck["state"])
    return m
