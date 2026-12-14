"""Aggregate Level-1 results.

Outputs (in --root/analysis/):
  runs.csv       one row per (run, budget)
  summary.csv/md grouped by (group, method, budget): n seeds, median/mean accuracy, success rate
                 (acc >= --success_acc), median acc at 2x length, median KL, KL-success rate
  overlap.md     how consistent placements are across seeds and how much methods agree
  heatmap_*.png  fraction of seeds in which each head was chosen as softmax

Groups
  scratch        trained from scratch (s0 floors/ceilings, s1 fixed rules, s2 learned gates)
  s3b:convert    learned-gate conversion runs, scored right after rounding
  s3c:convert    placement fine-tuned from the converted base with KL to the teacher
  s3c:retrain    placement retrained from scratch with the mask fixed (variant C)
"""
import argparse
import csv
import glob
import itertools
import json
import os
import statistics as st
from collections import defaultdict

p = argparse.ArgumentParser()
p.add_argument("--root", default="runs/l1")
p.add_argument("--success_acc", type=float, default=0.9)
p.add_argument("--success_kl", type=float, default=0.05)
a = p.parse_args()
out_dir = os.path.join(a.root, "analysis")
os.makedirs(out_dir, exist_ok=True)

rows = []
for f in glob.glob(f"{a.root}/**/results.json", recursive=True):
    if "/calib/" in f:
        continue
    r = json.load(open(f))
    m = r["meta"]
    stage = m["stage"]
    group = "scratch" if stage in ("s0", "s1", "s2", "tune") else f"{stage}:{m['setting']}"
    if stage == "s3a":
        continue
    for b, met in r["by_budget"].items():
        rows.append(dict(group=group, method=m["method"], budget=int(b), seed=m["seed"],
                         acc=met["acc"], acc_2x=met.get("acc_2x"), kl=met.get("kl"),
                         markov_ce=met.get("markov_ce"), path=os.path.dirname(f),
                         placement=r["args"]["placement"],
                         before_round=(r.get("before_round") or {}).get("acc")))

if not rows:
    raise SystemExit("no results found")
with open(os.path.join(out_dir, "runs.csv"), "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
    w.writeheader()
    w.writerows(rows)


def med(xs):
    xs = [x for x in xs if x is not None]
    return st.median(xs) if xs else None


def fmt(x, nd=3):
    return "-" if x is None else f"{x:.{nd}f}"


groups = defaultdict(list)
for r in rows:
    groups[(r["group"], r["method"], r["budget"])].append(r)
summary = []
for (g, m, b), rs in sorted(groups.items(), key=lambda kv: (kv[0][0], kv[0][2], kv[0][1])):
    accs = [r["acc"] for r in rs]
    kls = [r["kl"] for r in rs if r["kl"] is not None]
    summary.append(dict(group=g, method=m, budget=b, n=len(rs), acc_median=med(accs),
                        acc_mean=st.mean(accs),
                        success=sum(x >= a.success_acc for x in accs) / len(accs),
                        acc_2x_median=med([r["acc_2x"] for r in rs]),
                        kl_median=med(kls) if kls else None,
                        kl_success=(sum(k < a.success_kl for k in kls) / len(kls)) if kls else None,
                        before_round_median=med([r["before_round"] for r in rs])))
with open(os.path.join(out_dir, "summary.csv"), "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(summary[0].keys()))
    w.writeheader()
    w.writerows(summary)

lines = ["| group | method | B | n | acc median | success | acc mean | acc 2x median | KL median | KL ok | acc before rounding |",
         "|---|---|---|---|---|---|---|---|---|---|---|"]
for s in summary:
    lines.append(f"| {s['group']} | {s['method']} | {s['budget']} | {s['n']} | {fmt(s['acc_median'])} | "
                 f"{fmt(s['success'], 2)} | {fmt(s['acc_mean'])} | {fmt(s['acc_2x_median'])} | "
                 f"{fmt(s['kl_median'], 4)} | {fmt(s['kl_success'], 2)} | {fmt(s['before_round_median'])} |")
md = "\n".join(lines)
open(os.path.join(out_dir, "summary.md"), "w").write(md + "\n")
print(md)

# ---- placements: heatmaps and overlap ------------------------------------------------------
masks = defaultdict(lambda: defaultdict(dict))   # method -> budget -> seed -> set of (l, h)
shape = None
for r in rows:
    if r["group"] == "s3c:convert" and r["placement"].startswith("file:"):
        mk = json.load(open(r["placement"][5:]))["mask"]
        shape = (len(mk), len(mk[0]))
        masks[r["method"]][r["budget"]][r["seed"]] = {(i, j) for i, row in enumerate(mk)
                                                      for j, v in enumerate(row) if v}


def jacc(x, y):
    return len(x & y) / max(1, len(x | y))


ov = ["## Consistency across seeds (mean pairwise Jaccard)", "", "| method | B | Jaccard |", "|---|---|---|"]
for m, byb in sorted(masks.items()):
    for b, bys in sorted(byb.items()):
        pairs = list(itertools.combinations(bys.values(), 2))
        if pairs:
            ov.append(f"| {m} | {b} | {st.mean(jacc(x, y) for x, y in pairs):.2f} |")
ov += ["", "## Agreement with hc_head (same seed's converted base, mean Jaccard)", "",
       "| method | B | Jaccard vs hc_head |", "|---|---|---|"]
for m, byb in sorted(masks.items()):
    if m == "hc_head":
        continue
    for b, bys in sorted(byb.items()):
        ref = masks.get("hc_head", {}).get(b, {})
        common = [s for s in bys if s in ref]
        if common:
            ov.append(f"| {m} | {b} | {st.mean(jacc(bys[s], ref[s]) for s in common):.2f} |")
ov.append("\nNote: from-scratch gate runs (*_scratch) use a different model than the teacher of the "
          "same seed, so low agreement with hc_head is expected; compare their consistency instead.")
open(os.path.join(out_dir, "overlap.md"), "w").write("\n".join(ov) + "\n")
print("\n".join(ov))

try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np
    for m, byb in masks.items():
        for b, bys in byb.items():
            freq = np.zeros(shape)
            for sel in bys.values():
                for i, j in sel:
                    freq[i, j] += 1
            freq /= max(1, len(bys))
            fig, ax = plt.subplots(figsize=(4, 4))
            im = ax.imshow(freq, vmin=0, vmax=1, cmap="Blues")
            ax.set_xlabel("head")
            ax.set_ylabel("layer")
            ax.set_title(f"{m}, B={b}: share of seeds choosing softmax", fontsize=9)
            fig.colorbar(im, ax=ax, fraction=0.046)
            fig.tight_layout()
            fig.savefig(os.path.join(out_dir, f"heatmap_{m}_B{b}.png"), dpi=120)
            plt.close(fig)
except ImportError:
    print("matplotlib not installed: skipping heatmaps")
print(f"\nwrote {out_dir}")
