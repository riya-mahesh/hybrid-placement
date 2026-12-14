"""Write Level-2 job lists into jobs/l2_<stage>.txt.

  l2_a  converted base per seed (attention transfer)
  l2_b  selection: score methods + hc_head (gated) + nested (gated, all budgets)   (after l2_a)
  l2_c  LoRA fine-tune of every placement with KL to the teacher, + all-linear     (after l2_b)
  l2_d  evaluation: every fine-tuned run, the teacher, all-linear without tuning   (after l2_c)

Budgets are numbers of softmax heads. Qwen2.5-0.5B has 24 layers x 14 heads = 336 heads, so
28 = 2 layers' worth, 56 = 4 layers' worth. Layer methods need multiples of 14.
Note: Qwen2.5 uses grouped-query attention (7 query heads per KV head), so head-level placements
only shrink the KV cache when all heads of a group go linear. Report this when comparing.
"""
import argparse
import os

p = argparse.ArgumentParser()
p.add_argument("--root", default="runs/l2")
p.add_argument("--jobs_dir", default="jobs")
p.add_argument("--model", default="Qwen/Qwen2.5-0.5B")
p.add_argument("--n_heads", type=int, default=14)
p.add_argument("--seeds", type=int, default=3)
p.add_argument("--budgets", default="28,56")
p.add_argument("--nested_budgets", default="28,56,84")
p.add_argument("--steps", type=int, default=2000)
p.add_argument("--transfer_steps", type=int, default=1000)
p.add_argument("--common", default="--seq_len 1024 --batch 2 --accum 4 --grad_ckpt")  # fits A100 40GB
p.add_argument("--eval_args", default="--mmlu")
a = p.parse_args()

R, M, C = a.root, a.model, a.common
RUN = f"python -m l2.run"
EV = f"python -m l2.evaluate --model {M}"
BUD = [int(b) for b in a.budgets.split(",")]
NB = [int(b) for b in a.nested_budgets.split(",")]
jobs = {k: [] for k in ("l2_a", "l2_b", "l2_c", "l2_d")}
masks = {}

for s in range(a.seeds):
    base = f"{R}/base/seed{s}/hp.pt"
    jobs["l2_a"].append(f"{RUN} transfer --model {M} --out {R}/base/seed{s} --seed {s} "
                        f"--transfer_steps {a.transfer_steps} {C}")
    for b in BUD:
        methods = ["random", "evenly", "head_sens", "retrieval"]
        if b % a.n_heads == 0:
            methods += ["kl_layer", "postnas"]
        for m in methods:
            path = f"{R}/masks/{m}_B{b}_seed{s}.json"
            extra = f"--steps {a.steps}" if m == "postnas" else ""
            jobs["l2_b"].append(f"{RUN} select --model {M} --base_hp {base} --method {m} --budget {b} "
                                f"--seed {s} --out {path} {extra} {C}")
            masks[(m, b, s)] = path
        out = f"{R}/gated/hc_head/B{b}/seed{s}"
        jobs["l2_b"].append(f"{RUN} train --model {M} --base_hp {base} --placement gated --budget {b} "
                            f"--seed {s} --steps {a.steps} --out {out} {C}")
        masks[("hc_head", b, s)] = f"{out}/mask.json"
    out = f"{R}/gated/nested/seed{s}"
    jobs["l2_b"].append(f"{RUN} train --model {M} --base_hp {base} --placement gated --gate_mode nested "
                        f"--budgets {a.nested_budgets} --budget {max(NB)} --seed {s} --steps {a.steps} --out {out} {C}")
    for b in BUD:
        masks[("nested", b, s)] = f"{out}/mask_B{b}.json"
    ft = f"{R}/ft/all_linear/B0/seed{s}"
    jobs["l2_c"].append(f"{RUN} train --model {M} --base_hp {base} --placement all_linear --seed {s} "
                        f"--steps {a.steps} --out {ft} {C}")
    jobs["l2_d"].append(f"{EV} --run {ft} --out {R}/eval/all_linear_B0_seed{s}.json {a.eval_args}")
    jobs["l2_d"].append(f"{EV} --hp {base} --all_linear --out {R}/eval/all_linear_noft_B0_seed{s}.json {a.eval_args}")

for (m, b, s), path in masks.items():
    base = f"{R}/base/seed{s}/hp.pt"
    ft = f"{R}/ft/{m}/B{b}/seed{s}"
    jobs["l2_c"].append(f"{RUN} train --model {M} --base_hp {base} --placement file:{path} --seed {s} "
                        f"--steps {a.steps} --out {ft} {C}")
    jobs["l2_d"].append(f"{EV} --run {ft} --out {R}/eval/{m}_B{b}_seed{s}.json {a.eval_args}")
jobs["l2_d"].append(f"{EV} --teacher --out {R}/eval/teacher.json {a.eval_args}")

os.makedirs(a.jobs_dir, exist_ok=True)
for k, v in jobs.items():
    with open(os.path.join(a.jobs_dir, f"{k}.txt"), "w") as f:
        f.write("\n".join(v) + "\n")
    print(f"{k:5s} {len(v):4d} runs -> {a.jobs_dir}/{k}.txt")
