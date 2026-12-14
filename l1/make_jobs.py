"""Write one command per line for every Level-1 run, grouped by stage into jobs/l1_<stage>.txt.

Stages and dependencies (slurm/submit_l1.sh chains them):
  calib  difficulty check: all-softmax vs all-linear at several num_kv     (run first, by hand)
  tune   gate lr x penalty sweep for variants A/B at the smallest budget  (run second, by hand;
         then pass the chosen values via --common "... --gate_lr X --lam Y")
  s0     teachers (all-softmax, saved) + all-linear from scratch
  s1     fixed placements from scratch: evenly, random                        (independent)
  s2     learned gates from scratch: A (gates from step 0), B (softmax warm-up
         + transfer, then gates), N (nested budgets)                          (independent)
  s3a    converted base per seed: teacher + attention-transferred feature maps  (after s0)
  s3b    selection in the conversion setting: score methods + hc_head + nested_conv (after s3a)
  s3c    evaluate every placement two ways:                                  (after s2, s3b)
           convert  - start from the base, fine-tune with KL to the teacher
           retrain  - train from scratch with the placement fixed (variant C)
"""
import argparse
import os

p = argparse.ArgumentParser()
p.add_argument("--root", default="runs/l1")
p.add_argument("--jobs_dir", default="jobs")
p.add_argument("--seeds", type=int, default=5)
p.add_argument("--budgets", default="4,8")
p.add_argument("--nested_budgets", default="4,8,16")
p.add_argument("--steps", type=int, default=20000)
p.add_argument("--conv_steps", type=int, default=4000)
p.add_argument("--transfer_steps", type=int, default=2000)
p.add_argument("--n_layers", type=int, default=8)
p.add_argument("--n_heads", type=int, default=8)
p.add_argument("--common", default="--num_kv 64 --seq_len 512 --task mqar",
               help="args passed to every run (task difficulty, model size, ...)")
a = p.parse_args()

R = a.root
S = range(a.seeds)
BUD = [int(b) for b in a.budgets.split(",")]
NBUD = [int(b) for b in a.nested_budgets.split(",")]
H = a.n_heads
T = "python -m l1.train"
SEL = "python -m l1.select"
C = f"{a.common} --n_layers {a.n_layers} --n_heads {H}"
SC = a.common.replace("--task mqar", "").replace("--task mix", "")   # select.py has no --task
post = a.steps // 10
jobs = {k: [] for k in ["calib", "tune", "s0", "s1", "s2", "s3a", "s3b", "s3c"]}
CONV_GATE = "--gate_lr 5e-3"   # shorter conversion runs -> faster gates


def tr(out, *args, stage, method, setting="scratch", seed=0, common=C):
    return (f"{T} --out {out} --stage {stage} --method {method} --setting {setting} "
            f"--seed {seed} {common} " + " ".join(args))


# ---- calib --------------------------------------------------------------------------------
for kv in (64, 128, 256):
    c = C.replace("--num_kv 64", f"--num_kv {kv}")
    sl = max(512, 4 * kv)
    c = c.replace("--seq_len 512", f"--seq_len {sl}")
    for pl in ("all_softmax", "all_linear"):
        for lr in ("3e-4", "1e-3"):   # MQAR learning is a sudden transition and lr-sensitive
            jobs["calib"].append(tr(f"{R}/calib/kv{kv}/{pl}_lr{lr}", f"--placement {pl} --steps {a.steps} --lr {lr}",
                                    stage="calib", method=f"{pl}_lr{lr}", common=c))

# ---- tune: gate learning rate x penalty weight, hardest budget, seed 0 --------------------
for glr in ("1e-3", "3e-3", "1e-2"):
    for lam in ("0.3", "1", "3"):
        for v, extra in (("gatedA", ""), ("gatedB", "--warmup_frac 0.2 --aux_transfer 1.0")):
            jobs["tune"].append(tr(f"{R}/tune/{v}/glr{glr}_lam{lam}",
                                   f"--placement gated --budget {min(BUD)} --steps {a.steps} --post_round_steps {post} "
                                   f"--gate_lr {glr} --lam {lam} {extra}", stage="tune", method=f"{v}_glr{glr}_lam{lam}"))

# ---- s0 -----------------------------------------------------------------------------------
for s in S:
    jobs["s0"].append(tr(f"{R}/s0/teacher/seed{s}", f"--placement all_softmax --steps {a.steps} --save_ckpt",
                         stage="s0", method="all_softmax", seed=s))
    jobs["s0"].append(tr(f"{R}/s0/all_linear/seed{s}", f"--placement all_linear --steps {a.steps}",
                         stage="s0", method="all_linear", seed=s))

# ---- s1 -----------------------------------------------------------------------------------
for s in S:
    for b in BUD:
        for m in ("evenly", "random"):
            jobs["s1"].append(tr(f"{R}/s1/{m}/B{b}/seed{s}", f"--placement {m} --budget {b} --steps {a.steps}",
                                 stage="s1", method=m, seed=s))

# ---- s2 -----------------------------------------------------------------------------------
gated_scratch = {}   # method -> budget -> seed -> mask path
for s in S:
    for b in BUD:
        out = f"{R}/s2/gatedA/B{b}/seed{s}"
        jobs["s2"].append(tr(out, f"--placement gated --budget {b} --steps {a.steps} --post_round_steps {post}",
                             stage="s2", method="gatedA", seed=s))
        gated_scratch.setdefault("gatedA", {}).setdefault(b, {})[s] = f"{out}/mask.json"
        out = f"{R}/s2/gatedB/B{b}/seed{s}"
        jobs["s2"].append(tr(out, f"--placement gated --budget {b} --steps {a.steps} --post_round_steps {post} "
                                  f"--warmup_frac 0.2 --aux_transfer 1.0", stage="s2", method="gatedB", seed=s))
        gated_scratch.setdefault("gatedB", {}).setdefault(b, {})[s] = f"{out}/mask.json"
    out = f"{R}/s2/nested/seed{s}"
    jobs["s2"].append(tr(out, f"--placement gated --gate_mode nested --budgets {a.nested_budgets} "
                              f"--budget {max(NBUD)} --steps {a.steps} --post_round_steps {post}",
                         stage="s2", method="nested", seed=s))
    for b in BUD:
        gated_scratch.setdefault("nested", {}).setdefault(b, {})[s] = f"{out}/mask_B{b}.json"

# ---- s3a ----------------------------------------------------------------------------------
base = {s: f"{R}/s3/base/seed{s}/model.pt" for s in S}
for s in S:
    jobs["s3a"].append(tr(f"{R}/s3/base/seed{s}",
                          f"--init_from {R}/s0/teacher/seed{s}/model.pt --placement all_softmax --steps 0 "
                          f"--attn_transfer_steps {a.transfer_steps} --save_ckpt",
                          stage="s3a", method="base", setting="convert", seed=s))

# ---- s3b ----------------------------------------------------------------------------------
conv_masks = {}  # method -> budget -> seed -> path
for s in S:
    for b in BUD:
        methods = ["random", "evenly", "head_sens", "retrieval"]
        if b % H == 0:
            methods += ["kl_layer", "postnas"]
        for m in methods:
            path = f"{R}/s3/masks/{m}_B{b}_seed{s}.json"
            jobs["s3b"].append(f"{SEL} --base {base[s]} --method {m} --budget {b} --seed {s} "
                               f"--out {path} --postnas_steps {a.conv_steps} {SC}")
            conv_masks.setdefault(m, {}).setdefault(b, {})[s] = path
        out = f"{R}/s3/gated/hc_head/B{b}/seed{s}"
        jobs["s3b"].append(tr(out, f"--init_from {base[s]} --teacher {base[s]} --placement gated --budget {b} "
                                   f"--steps {a.conv_steps} {CONV_GATE}", stage="s3b", method="hc_head",
                              setting="convert", seed=s))
        conv_masks.setdefault("hc_head", {}).setdefault(b, {})[s] = f"{out}/mask.json"
    out = f"{R}/s3/gated/nested_conv/seed{s}"
    jobs["s3b"].append(tr(out, f"--init_from {base[s]} --teacher {base[s]} --placement gated --gate_mode nested "
                               f"--budgets {a.nested_budgets} --budget {max(NBUD)} --steps {a.conv_steps} {CONV_GATE}",
                          stage="s3b", method="nested_conv", setting="convert", seed=s))
    for b in BUD:
        conv_masks.setdefault("nested_conv", {}).setdefault(b, {})[s] = f"{out}/mask_B{b}.json"

# ---- s3c ----------------------------------------------------------------------------------
for s in S:
    jobs["s3c"].append(tr(f"{R}/s3/convert/all_linear/B0/seed{s}",
                          f"--init_from {base[s]} --teacher {base[s]} --placement all_linear --steps {a.conv_steps}",
                          stage="s3c", method="all_linear", setting="convert", seed=s))
all_masks = {**conv_masks, **{f"{k}_scratch": v for k, v in gated_scratch.items()}}
for m, byb in all_masks.items():
    for b, bys in byb.items():
        for s, path in bys.items():
            jobs["s3c"].append(tr(f"{R}/s3/convert/{m}/B{b}/seed{s}",
                                  f"--init_from {base[s]} --teacher {base[s]} --placement file:{path} "
                                  f"--steps {a.conv_steps}", stage="s3c", method=m, setting="convert", seed=s))
            if m not in ("random", "evenly"):   # s1 already trains these from scratch
                jobs["s3c"].append(tr(f"{R}/s3/retrain/{m}/B{b}/seed{s}",
                                      f"--placement file:{path} --steps {a.steps}",
                                      stage="s3c", method=m, setting="retrain", seed=s))

os.makedirs(a.jobs_dir, exist_ok=True)
for k, v in jobs.items():
    with open(os.path.join(a.jobs_dir, f"l1_{k}.txt"), "w") as f:
        f.write("\n".join(v) + "\n")
    print(f"{k:6s} {len(v):4d} runs -> {a.jobs_dir}/l1_{k}.txt")
