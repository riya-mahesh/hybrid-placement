"""Hand-designed placements, top-B selection from scores, and mask file I/O.

A placement is an (L, H) 0/1 mask: 1 = softmax attention head, 0 = linear head.
"""
import json
import os

import torch


def evenly_spaced(L, H, B):
    """'Every Nth layer' rule. B >= H: B//H full layers evenly spread (+ remainder heads in the
    unused layer closest to the middle). B < H: the first B heads of the middle layer."""
    m = torch.zeros(L, H)
    k = B // H
    layers = [int((i + 0.5) * L / k) for i in range(k)] if k > 0 else []
    for li in layers:
        m[li] = 1.0
    rem = B - k * H
    if rem:
        free = [i for i in range(L) if i not in layers]
        mid = min(free, key=lambda i: abs(i - (L - 1) / 2))
        m[mid, :rem] = 1.0
    return m


def random_placement(L, H, B, seed, granularity="head"):
    g = torch.Generator().manual_seed(seed)
    m = torch.zeros(L, H)
    if granularity == "layer":
        m[torch.randperm(L, generator=g)[: max(1, B // H)]] = 1.0
    else:
        m.view(-1)[torch.randperm(L * H, generator=g)[:B]] = 1.0
    return m


def topk_from_scores(scores, B, granularity="head"):
    """scores: (L, H) higher = more important to keep as softmax."""
    scores = torch.as_tensor(scores).float()
    L, H = scores.shape
    m = torch.zeros(L, H)
    if granularity == "layer":
        m[scores.mean(1).topk(max(1, B // H)).indices] = 1.0
    else:
        m.view(-1)[scores.flatten().topk(B).indices] = 1.0
    return m


def save_mask(path, mask, **meta):
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    mask = torch.as_tensor(mask).cpu()
    with open(path, "w") as f:
        json.dump({"mask": mask.int().tolist(), "n_softmax": int(mask.sum()), **meta}, f, indent=1)


def load_mask(path):
    with open(path) as f:
        return torch.tensor(json.load(f)["mask"]).float()
