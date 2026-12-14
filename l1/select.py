"""Placement-selection baselines for the conversion setting (Stage 3).

All methods start from the *converted base*: the trained softmax teacher plus feature maps
trained (attention transfer) so every head has a usable linear branch. Scores are computed on
a held-out SELECTION set (SELECT_SEED), never on the test set.

Methods (re-implemented in the spirit of the papers, not official code):
  random        random B heads (or B/H layers with --granularity layer)
  evenly        evenly spaced layers ("every Nth layer")
  head_sens     ablation: make ONE head linear, measure KL to teacher; keep the B most damaging
  kl_layer      KL-guided layer selection (2512.20569-style): make one LAYER linear, keep the
                B/H most damaging layers
  retrieval     retrieval-head score (2404.15574 / DuoAttention-style): teacher attention mass
                from each query to its matching key/value in the context; keep the top B
  postnas       PostNAS-like (2508.15884): train a supernet where a random set of B/H layers is
                softmax each step (MLPs frozen), then evaluate layer subsets, keep the best
The learned-gate methods (hc_head, nested) are run with l1.train --placement gated.
"""
import argparse
import itertools
import random

import torch

from hp.placement import evenly_spaced, random_placement, save_mask, topk_from_scores
from l1.common import autocast, train_loop
from l1.data import MQAR, SELECT_SEED, make_gen
from l1.model import load_ckpt
from l1.train import get_args as train_args


def get_args():
    p = argparse.ArgumentParser()
    p.add_argument("--base", required=True)
    p.add_argument("--method", required=True,
                   choices=["random", "evenly", "head_sens", "kl_layer", "retrieval", "postnas"])
    p.add_argument("--budget", type=int, required=True)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", required=True, help="output mask .json")
    p.add_argument("--n_select", type=int, default=512)
    p.add_argument("--bs", type=int, default=64)
    p.add_argument("--num_kv", type=int, default=64)
    p.add_argument("--seq_len", type=int, default=512)
    p.add_argument("--postnas_steps", type=int, default=4000)
    p.add_argument("--postnas_max_combos", type=int, default=200)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    return p.parse_args()


class SelectSet:
    """Fixed selection batches with cached teacher logits at labelled positions."""

    def __init__(self, model, mqar, a):
        gen = make_gen(SELECT_SEED, a.device)
        self.device = a.device
        self.batches = []
        with torch.no_grad(), model.gates.override(1.0):
            model.eval()
            for _ in range(max(1, a.n_select // a.bs)):
                x, y = mqar.sample(a.bs, a.seq_len, gen, a.device)
                with autocast(a.device):
                    t = model(x)
                self.batches.append((x, y, t[y != -100].float()))

    @torch.no_grad()
    def kl(self, model, gates):
        model.eval()
        tot = 0.0
        with model.gates.override(gates):
            for x, y, t in self.batches:
                with autocast(self.device):
                    s = model(x)
                s = torch.log_softmax(s[y != -100].float(), -1)
                tl = torch.log_softmax(t, -1)
                tot += (tl.exp() * (tl - s)).sum(-1).mean().item()
        return tot / len(self.batches)


def head_sens(model, ss, L, H):
    sc = torch.zeros(L, H)
    for l in range(L):
        for h in range(H):
            g = torch.ones(L, H)
            g[l, h] = 0.0
            sc[l, h] = ss.kl(model, g)
    return sc


def kl_layer(model, ss, L, H):
    sc = torch.zeros(L, H)
    for l in range(L):
        g = torch.ones(L, H)
        g[l] = 0.0
        sc[l] = ss.kl(model, g)
    return sc


@torch.no_grad()
def retrieval(model, mqar, a, L, H):
    """Mean attention prob from each query-key position to its matching key + value."""
    model.eval()
    K = mqar.num_kv
    gen = make_gen(SELECT_SEED, a.device)
    sc = torch.zeros(L, H)
    n = 0
    for _ in range(max(1, a.n_select // a.bs)):
        x, y = mqar.sample(a.bs, a.seq_len, gen, a.device)
        model.st["collect"], model.st["probs"] = True, {}
        with model.gates.override(1.0):
            model(x)
        model.st["collect"] = False
        bi, qpos = (y != -100).nonzero(as_tuple=True)
        qkey = x[bi, qpos]
        ctx_keys = x[bi, 0:2 * K:2]                       # (Q, K)
        i = (ctx_keys == qkey[:, None]).float().argmax(1)  # matching pair index
        for l in range(L):
            p = model.st["probs"][l]                       # (B, H, T, T)
            mass = p[bi, :, qpos, 2 * i] + p[bi, :, qpos, 2 * i + 1]   # (Q, H)
            sc[l] += mass.sum(0).cpu()
        n += len(bi)
        model.st["probs"] = {}
    return sc / n


def postnas(model, mqar, a, L, H, k, ss):
    import copy
    teacher = copy.deepcopy(model)
    teacher.gates.set_fixed(torch.ones(L, H))
    teacher.eval().requires_grad_(False)
    rng = random.Random(a.seed)

    def hook(step, m):
        g = torch.zeros(L, H)
        g[rng.sample(range(L), k)] = 1.0
        m.gates.set_fixed(g.to(a.device))

    ta = train_args(["--out", "/tmp/unused", "--seed", str(a.seed), "--num_kv", str(a.num_kv),
                     "--seq_len", str(a.seq_len), "--steps", str(a.postnas_steps)])
    # PostNAS freezes MLPs and trains attention (incl. linear feature maps)
    params = [p for n, p in model.named_parameters()
              if any(s in n for s in (".qkv.", ".o.", ".fq.", ".fk."))]
    train_loop(model, ta, {"mqar": mqar}, a.device, teacher=teacher, params=params,
               step_hook=hook, tag="[postnas supernet]")
    combos = list(itertools.combinations(range(L), k))
    if len(combos) > a.postnas_max_combos:
        combos = rng.sample(combos, a.postnas_max_combos)
    sc = torch.full((L, H), -1e9)
    best, best_kl = None, float("inf")
    for c in combos:
        g = torch.zeros(L, H)
        g[list(c)] = 1.0
        kl = ss.kl(model, g)
        if kl < best_kl:
            best, best_kl = g, kl
    print(f"postnas best subset KL {best_kl:.4f}")
    return best


def main():
    a = get_args()
    torch.manual_seed(a.seed)
    model = load_ckpt(a.base, a.device)
    L, H = model.cfg["n_layers"], model.cfg["n_heads"]
    B = a.budget
    mqar = MQAR(model.cfg["vocab"], a.num_kv)
    layer_methods = ("kl_layer", "postnas")
    gran = "layer" if a.method in layer_methods else "head"
    if gran == "layer" and B % H:
        raise SystemExit(f"{a.method} needs budget divisible by {H}")
    scores = None
    if a.method == "random":
        mask = random_placement(L, H, B, a.seed)
    elif a.method == "evenly":
        mask = evenly_spaced(L, H, B)
    elif a.method == "retrieval":
        scores = retrieval(model, mqar, a, L, H)
        mask = topk_from_scores(scores, B)
    else:
        ss = SelectSet(model, mqar, a)
        if a.method == "head_sens":
            scores = head_sens(model, ss, L, H)
            mask = topk_from_scores(scores, B)
        elif a.method == "kl_layer":
            scores = kl_layer(model, ss, L, H)
            mask = topk_from_scores(scores, B, "layer")
        elif a.method == "postnas":
            mask = postnas(model, mqar, a, L, H, B // H, ss)
    save_mask(a.out, mask, method=a.method, budget=B, seed=a.seed,
              scores=None if scores is None else scores.tolist())
    print(a.method, "B", B, "selected", mask.nonzero().tolist())


if __name__ == "__main__":
    main()
