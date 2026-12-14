"""Aggregate Level-2 evaluations (runs/l2/eval/*.json) into a per-method table (median over seeds)."""
import argparse
import csv
import glob
import json
import os
import re
import statistics as st
from collections import defaultdict

p = argparse.ArgumentParser()
p.add_argument("--root", default="runs/l2")
a = p.parse_args()
PREF = ["acc_norm,none", "acc,none", "contains,none", "exact_match,none", "f1,none"]


def main_metric(d):
    for k in PREF:
        if k in d and isinstance(d[k], (int, float)):
            return d[k]
    return None


rows = []
for f in sorted(glob.glob(f"{a.root}/eval/*.json")):
    r = json.load(open(f))
    name = os.path.basename(f)[:-5]
    m = re.match(r"(.+)_B(\d+)_seed(\d+)$", name)
    method, budget, seed = (m.group(1), int(m.group(2)), int(m.group(3))) if m else (name, r.get("n_softmax"), 0)
    row = {"method": method, "budget": budget, "seed": seed, "val_kl": r.get("val_kl")}
    for k, v in r.get("passkey", {}).items():
        if "@" not in k:
            row[f"passkey_{k}"] = v
    for group, res in (r.get("lm_eval") or {}).items():
        if "error" in res:
            continue
        for task, d in res.items():
            if group == "mmlu" and task != "mmlu":
                continue
            val = main_metric(d)
            if val is not None:
                row[task] = val
    rows.append(row)
if not rows:
    raise SystemExit("no eval files")

cols = sorted({k for r in rows for k in r} - {"method", "budget", "seed"},
              key=lambda c: (not c.startswith("val"), not c.startswith("passkey"), c))
out = os.path.join(a.root, "analysis")
os.makedirs(out, exist_ok=True)
with open(f"{out}/runs.csv", "w", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=["method", "budget", "seed"] + cols)
    w.writeheader()
    w.writerows(rows)

g = defaultdict(list)
for r in rows:
    g[(r["budget"] or 0, r["method"])].append(r)
lines = ["| method | B | n | " + " | ".join(cols) + " |", "|" + "---|" * (len(cols) + 3)]
for (b, m), rs in sorted(g.items()):
    cells = []
    for c in cols:
        xs = [r[c] for r in rs if r.get(c) is not None]
        cells.append(f"{st.median(xs):.4f}" if c == "val_kl" and xs else (f"{st.median(xs):.3f}" if xs else "-"))
    lines.append(f"| {m} | {b} | {len(rs)} | " + " | ".join(cells) + " |")
md = "\n".join(lines)
open(f"{out}/summary.md", "w").write(md + "\n")
print(md)
