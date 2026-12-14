"""Train one Level-1 model.

Placements (--placement):
  all_softmax | all_linear      ceiling / floor
  evenly | random               hand-designed and chance placements at budget --budget
  file:<mask.json>              a placement chosen elsewhere (selection method or gated run)
  gated                         learn the placement with gates (--gate_mode hc | nested)

From scratch (default) the loss is next-token CE. With --teacher (and usually --init_from the
converted base) the loss is KL to the teacher: the conversion setting from the friend's study.

Examples
  # teacher
  python -m l1.train --placement all_softmax --save_ckpt --out runs/x/teacher
  # variant A: gates from step 0, budget 4
  python -m l1.train --placement gated --budget 4 --out runs/x/gatedA
  # variant B: softmax warm-up + transfer, then gates
  python -m l1.train --placement gated --budget 4 --warmup_frac 0.2 --aux_transfer 1 --out ...
  # converted base: train feature maps to imitate the teacher's softmax heads
  python -m l1.train --init_from teacher/model.pt --placement all_softmax --steps 0 \
         --attn_transfer_steps 2000 --save_ckpt --out runs/x/base
  # hc_head (ConSA-like) conversion
  python -m l1.train --init_from base/model.pt --teacher base/model.pt --placement gated ...
"""
import argparse
import copy
import json
import os
import random
import time

import torch

from hp.gates import GateController
from hp.placement import evenly_spaced, load_mask, random_placement, save_mask
from l1.common import autocast, full_eval, train_loop
from l1.data import MQAR, Markov, make_gen
from l1.model import HybridLM, load_ckpt, save_ckpt


def get_args(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--out", required=True)
    p.add_argument("--seed", type=int, default=0)
    # bookkeeping (copied into results.json for analysis)
    p.add_argument("--stage", default="")
    p.add_argument("--method", default="")
    p.add_argument("--setting", default="scratch", help="scratch | convert")
    # task
    p.add_argument("--task", default="mqar", choices=["mqar", "mix"])
    p.add_argument("--vocab", type=int, default=8192)
    p.add_argument("--num_kv", type=int, default=64)
    p.add_argument("--seq_len", type=int, default=512)
    # model
    p.add_argument("--d_model", type=int, default=256)
    p.add_argument("--n_layers", type=int, default=8)
    p.add_argument("--n_heads", type=int, default=8)
    p.add_argument("--fmap", default="hedgehog", choices=["hedgehog", "elu"])
    p.add_argument("--init_from", default="")
    p.add_argument("--teacher", default="")
    # placement
    p.add_argument("--placement", default="all_softmax")
    p.add_argument("--budget", type=int, default=4, help="number of softmax heads")
    p.add_argument("--granularity", default="head", choices=["head", "layer"])
    p.add_argument("--gate_mode", default="hc", choices=["hc", "nested"])
    p.add_argument("--budgets", default="4,8,16", help="nested mode budgets")
    p.add_argument("--init_log_alpha", type=float, default=2.0)
    p.add_argument("--lam", type=float, default=1.0)
    p.add_argument("--gate_lr", type=float, default=2e-3)
    p.add_argument("--warmup_frac", type=float, default=0.0)
    p.add_argument("--aux_transfer", type=float, default=0.0)
    p.add_argument("--freeze_weights", action="store_true")
    p.add_argument("--post_round_steps", type=int, default=0)
    # optimisation
    p.add_argument("--steps", type=int, default=20000)
    p.add_argument("--batch", type=int, default=64)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--weight_decay", type=float, default=0.1)
    p.add_argument("--grad_clip", type=float, default=1.0)
    p.add_argument("--attn_transfer_steps", type=int, default=0)
    p.add_argument("--transfer_lr", type=float, default=3e-3)
    # eval
    p.add_argument("--eval_every", type=int, default=1000)
    p.add_argument("--n_monitor", type=int, default=256)
    p.add_argument("--n_test", type=int, default=2000)
    p.add_argument("--eval_bs", type=int, default=64)
    p.add_argument("--save_ckpt", action="store_true")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    return p.parse_args(argv)


def build_tasks(a):
    t = {"mqar": MQAR(a.vocab, a.num_kv)}
    if a.task == "mix":
        t["markov"] = Markov(a.vocab, n_states=min(512, a.vocab - 1), seed=0)
    return t


def attention_transfer(model, a, tasks, device, log):
    """Hedgehog/LoLCATs stage 1: train only the feature maps so each head's linear output
    imitates its softmax output (all other weights frozen)."""
    params = model.fmap_params()
    opt = torch.optim.Adam(params, lr=a.transfer_lr)
    gen = make_gen(a.seed * 31 + 5, device)
    model.train()
    for step in range(a.attn_transfer_steps):
        x, _ = tasks["mqar"].sample(a.batch, a.seq_len, gen, device)
        model.st["transfer"] = True
        with model.gates.override(1.0), autocast(device):
            model(x)
            loss = torch.stack(model.st["transfer_losses"]).mean()
        model.st["transfer"] = False
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        if (step + 1) % a.eval_every == 0 or step == a.attn_transfer_steps - 1:
            log(f"[transfer] step {step+1} mse {loss.item():.5f}")


def main(argv=None):
    a = get_args(argv)
    os.makedirs(a.out, exist_ok=True)
    if os.path.exists(os.path.join(a.out, "results.json")):
        print("results.json exists, skipping", a.out)
        return
    torch.manual_seed(a.seed)
    random.seed(a.seed)
    device = a.device
    logf = open(os.path.join(a.out, "log.txt"), "a")

    def log(s):
        print(s, flush=True)
        logf.write(s + "\n")
        logf.flush()

    t0 = time.time()
    tasks = build_tasks(a)
    if a.init_from:
        model = load_ckpt(a.init_from, device)
    else:
        model = HybridLM(a.vocab, a.d_model, a.n_layers, a.n_heads, a.fmap, a.granularity).to(device)
    L, H = model.cfg["n_layers"], model.cfg["n_heads"]
    if model.gates.granularity != a.granularity:
        model.gates = GateController(L, H, a.granularity).to(device)
        model.cfg["granularity"] = a.granularity

    teacher = None
    if a.teacher:
        teacher = load_ckpt(a.teacher, device)
        teacher.gates.set_fixed(torch.ones(L, H))
        teacher.eval().requires_grad_(False)

    budgets = [int(b) for b in a.budgets.split(",")]
    gated = a.placement == "gated"
    if a.placement == "all_softmax":
        mask, a.budget = torch.ones(L, H), L * H
    elif a.placement == "all_linear":
        mask, a.budget = torch.zeros(L, H), 0
    elif a.placement == "evenly":
        mask = evenly_spaced(L, H, a.budget)
    elif a.placement == "random":
        mask = random_placement(L, H, a.budget, seed=a.seed, granularity=a.granularity)
    elif a.placement.startswith("file:"):
        mask = load_mask(a.placement[5:])
        a.budget = int(mask.sum())
    elif gated:
        mask = None
        model.gates.set_learned(a.gate_mode, a.init_log_alpha, budgets)
    else:
        raise ValueError(a.placement)
    if mask is not None:
        model.gates.set_fixed(mask.to(device))

    if a.attn_transfer_steps > 0:
        attention_transfer(model, a, tasks, device, log)

    hist = train_loop(model, a, tasks, device, teacher=teacher, gated=gated, log=log,
                      tag=f"[{a.method or a.placement}]")

    res = {"meta": dict(stage=a.stage, method=a.method or a.placement, setting=a.setting,
                        budget=a.budget, seed=a.seed, granularity=a.granularity),
           "args": vars(a), "history": hist, "by_budget": {}}
    if not gated:
        m = full_eval(model, tasks, a, device, teacher)
        res["by_budget"][str(a.budget)] = m
        save_mask(os.path.join(a.out, "mask.json"), model.gates.mask, method=res["meta"]["method"])
        log(f"final {m}")
    else:
        res["before_round"] = full_eval(model, tasks, a, device, teacher)
        log(f"before rounding {res['before_round']}")
        res["after_round"], res["after_round_ft"] = {}, {}
        res["gate_scores"] = model.gates.scores().cpu().tolist()
        round_budgets = budgets if a.gate_mode == "nested" else [a.budget]
        for b in round_budgets:
            m = model.gates.topk_mask(b)
            save_mask(os.path.join(a.out, f"mask_B{b}.json"), m, method=res["meta"]["method"], budget=b)
            if b == a.budget or len(round_budgets) == 1:
                save_mask(os.path.join(a.out, "mask.json"), m, method=res["meta"]["method"], budget=b)
            snap = copy.deepcopy(model.state_dict())
            mode = model.gates.mode
            model.gates.set_fixed(m)
            res["after_round"][str(b)] = full_eval(model, tasks, a, device, teacher)
            final = res["after_round"][str(b)]
            if a.post_round_steps > 0:
                train_loop(model, a, tasks, device, teacher=teacher, steps=a.post_round_steps,
                           log=log, tag=f"[post-round B={b}]")
                res["after_round_ft"][str(b)] = full_eval(model, tasks, a, device, teacher)
                final = res["after_round_ft"][str(b)]
            res["by_budget"][str(b)] = final
            log(f"B={b} after rounding {res['after_round'][str(b)]}"
                + (f" | after fine-tune {final}" if a.post_round_steps > 0 else ""))
            model.load_state_dict(snap)
            model.gates.mode = mode
    res["minutes"] = (time.time() - t0) / 60
    if a.save_ckpt:
        save_ckpt(model, os.path.join(a.out, "model.pt"))
    with open(os.path.join(a.out, "results.json"), "w") as f:
        json.dump(res, f, indent=1)
    log(f"done in {res['minutes']:.1f} min")


if __name__ == "__main__":
    main()
