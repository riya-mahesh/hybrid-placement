"""Gate controller: decides, per layer and head, how much of the softmax branch is used.

Final output of a head = g * softmax_attention + (1 - g) * linear_attention.

Modes
  fixed  : g is a fixed 0/1 mask (hand-designed or selected placement)
  hc     : g is a hard-concrete gate (Louizos et al., 1712.01312) with a learnable log_alpha;
           a budget penalty pushes the expected number of open gates to B
  nested : hard-concrete gates, but each step a budget b is sampled from `budgets` and only
           the top-b gates (ranked by log_alpha) may be open, so one model serves all budgets

Granularity
  head  : one gate per (layer, head)
  layer : one gate per layer, shared by its heads (budgets must be multiples of n_heads)
"""
import math
from contextlib import contextmanager

import torch
import torch.nn as nn


class GateController(nn.Module):
    def __init__(self, n_layers, n_heads, granularity="head", mode="fixed", mask=None,
                 init_log_alpha=2.0, beta=2 / 3, l=-0.1, r=1.1, budgets=None):
        super().__init__()
        assert granularity in ("head", "layer")
        self.L, self.H = n_layers, n_heads
        self.granularity = granularity
        self.mode = mode
        self.beta, self.l, self.r = beta, l, r
        shape = (n_layers, n_heads if granularity == "head" else 1)
        self.log_alpha = nn.Parameter(torch.full(shape, float(init_log_alpha)))
        m = torch.ones(n_layers, n_heads) if mask is None else torch.as_tensor(mask).float()
        self.register_buffer("mask", m)
        self.budgets = list(budgets or [])
        self.cur_budget = None
        self._override = None
        self._g = None

    # ---- configuration -------------------------------------------------------------
    def set_fixed(self, mask):
        self.mode = "fixed"
        self.mask.copy_(torch.as_tensor(mask, dtype=self.mask.dtype, device=self.mask.device))

    def set_learned(self, mode="hc", init_log_alpha=None, budgets=None):
        assert mode in ("hc", "nested")
        self.mode = mode
        if init_log_alpha is not None:
            with torch.no_grad():
                self.log_alpha.fill_(float(init_log_alpha))
        if budgets is not None:
            self.budgets = list(budgets)

    @contextmanager
    def override(self, g):
        """Temporarily force gate values, e.g. all ones = the original softmax teacher."""
        prev = self._override
        self._override = torch.as_tensor(g, dtype=torch.float32, device=self.mask.device).expand(self.L, self.H)
        try:
            yield
        finally:
            self._override = prev

    # ---- gate values ---------------------------------------------------------------
    def _full(self, x):
        return x.expand(self.L, self.H)

    def _hc(self):
        if self.training:
            u = torch.rand_like(self.log_alpha).clamp(1e-6, 1 - 1e-6)
            s = torch.sigmoid((u.log() - (1 - u).log() + self.log_alpha) / self.beta)
        else:
            s = torch.sigmoid(self.log_alpha)
        return (s * (self.r - self.l) + self.l).clamp(0.0, 1.0)

    def sample(self):
        """Call once per forward pass; every layer then reads the same sample."""
        if self._override is not None:
            g = self._override
        elif self.mode == "fixed":
            g = self.mask
        elif self.mode == "hc":
            g = self._full(self._hc())
        elif self.mode == "nested":
            b = self.cur_budget if self.cur_budget is not None else max(self.budgets)
            g = self._full(self._hc()) * self.topk_mask(b)
        else:
            raise ValueError(self.mode)
        self._g = g
        return g

    def layer_gate(self, i):
        if self._g is None:
            self.sample()
        return self._g[i]

    # ---- budget --------------------------------------------------------------------
    def expected_open(self):
        """Expected number of open heads, E[L0] (differentiable)."""
        p = torch.sigmoid(self.log_alpha - self.beta * math.log(-self.l / self.r))
        return self._full(p).sum()

    def penalty(self, budget):
        """Hinge penalty relu(E[open] - budget) / (L*H): pushes gates closed only while more than
        `budget` are expected open, and is bounded in [0, 1] so it stays on the scale of the task
        loss. Which gates close is decided by the task gradient (important heads resist)."""
        return torch.relu(self.expected_open() - budget) / (self.L * self.H)

    def scores(self):
        return self._full(self.log_alpha.detach()).clone()

    def topk_mask(self, b):
        sc = self.log_alpha.detach()
        m = torch.zeros(self.L, self.H, device=sc.device)
        if self.granularity == "layer":
            k = max(1, b // self.H)
            idx = sc[:, 0].topk(k).indices
            m[idx] = 1.0
        else:
            idx = sc.flatten().topk(b).indices
            m.view(-1)[idx] = 1.0
        return m
