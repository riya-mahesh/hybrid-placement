"""Level 2: placement selection when converting a pretrained model (default Qwen2.5-0.5B).

Pipeline (see l2/make_jobs.py):
  prefetch  download model + data, cache tokenized chunks              (login node, once)
  transfer  LoLCATs stage 1: train feature maps so each linear head imitates its softmax head
            (base weights frozen). Saves <out>/hp.pt                    -> the "converted base"
  select    score-based placement: random | evenly | head_sens | kl_layer | retrieval | postnas
  train     fine-tune a placement with LoRA (+ feature maps) and KL to the teacher:
              --placement file:<mask.json> | all_linear | all_softmax
              --placement gated [--gate_mode hc|nested]  (hc_head / nested: learns the mask)

The teacher is the same network with LoRA disabled and all gates = 1 (exactly the original).
"""
import argparse
import contextlib
import itertools
import json
import os
import random
import time

import torch
import torch.nn.functional as F

from hp.placement import evenly_spaced, load_mask, random_placement, save_mask, topk_from_scores
from l2.data import ChunkLoader, packed_chunks, passkey_set
from l2.hybrid_hf import base_model_of, hp_params, load_hp, patch_model, save_hp


def get_args(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("cmd", choices=["prefetch", "transfer", "select", "train"])
    p.add_argument("--model", default="Qwen/Qwen2.5-0.5B")
    p.add_argument("--out", default="")
    p.add_argument("--base_hp", default="", help="hp.pt from the transfer step")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--data", default="alpaca", choices=["alpaca", "fineweb"])
    p.add_argument("--data_cache", default=os.environ.get("HP_DATA_CACHE", "data_cache"))
    p.add_argument("--seq_len", type=int, default=1024)
    p.add_argument("--batch", type=int, default=4)
    p.add_argument("--accum", type=int, default=2)
    p.add_argument("--fmap", default="hedgehog", choices=["hedgehog", "elu"])
    p.add_argument("--granularity", default="head", choices=["head", "layer"])
    # transfer
    p.add_argument("--transfer_steps", type=int, default=1000)
    p.add_argument("--transfer_lr", type=float, default=1e-2)
    # select
    p.add_argument("--method", default="")
    p.add_argument("--budget", type=int, default=56)
    p.add_argument("--n_select_batches", type=int, default=8)
    p.add_argument("--postnas_max_combos", type=int, default=64)
    # train
    p.add_argument("--placement", default="")
    p.add_argument("--gate_mode", default="hc", choices=["hc", "nested"])
    p.add_argument("--budgets", default="28,56,84")
    p.add_argument("--lam", type=float, default=1.0)
    p.add_argument("--gate_lr", type=float, default=1e-2)
    p.add_argument("--init_log_alpha", type=float, default=2.0)
    p.add_argument("--steps", type=int, default=2000)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--lora_r", type=int, default=8)
    p.add_argument("--loss", default="kl", choices=["kl", "ce", "kl+ce"])
    p.add_argument("--log_every", type=int, default=50)
    p.add_argument("--grad_ckpt", action="store_true")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    return p.parse_args(argv)


# ---------------------------------------------------------------------------------------------
def load_model(a, hp_path=""):
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(a.model)
    model = AutoModelForCausalLM.from_pretrained(a.model, torch_dtype=torch.float32,
                                                 attn_implementation="sdpa").to(a.device)
    ctrl = patch_model(model, a.fmap, a.granularity)
    model.requires_grad_(False)
    if hp_path:
        load_hp(model, hp_path)
    return model, tok, ctrl


def autocast(device):
    return torch.autocast("cuda", dtype=torch.bfloat16) if device.startswith("cuda") else contextlib.nullcontext()


def get_chunks(a, tok, split):
    os.makedirs(a.data_cache, exist_ok=True)
    name = f"{a.model.replace('/', '_')}_{a.data}_{a.seq_len}_{split}.pt"
    path = os.path.join(a.data_cache, name)
    if not os.path.exists(path):
        torch.save(packed_chunks(tok, a.data, a.seq_len, split), path)
    return torch.load(path)


def kl_loss(s_logits, t_logits, chunk=256):
    """Mean token-level KL(teacher || student); chunked over positions to save memory."""
    s_logits, t_logits = s_logits.flatten(0, 1), t_logits.flatten(0, 1)
    tot = 0.0
    for i in range(0, s_logits.shape[0], chunk):
        s = F.log_softmax(s_logits[i:i + chunk].float(), -1)
        t = F.log_softmax(t_logits[i:i + chunk].float(), -1)
        tot = tot + (t.exp() * (t - s)).sum()
    return tot / s_logits.shape[0]


@contextlib.contextmanager
def teacher_mode(model, ctrl):
    """Original model: LoRA off, all gates 1."""
    ctx = model.disable_adapter() if hasattr(model, "disable_adapter") else contextlib.nullcontext()
    with ctx, ctrl.override(1.0):
        yield


@torch.no_grad()
def val_kl(model, ctrl, batches, device, gates=None):
    model.eval()
    tot = 0.0
    for x in batches:
        x = x.to(device)
        with autocast(device):
            with teacher_mode(model, ctrl):
                t = model(input_ids=x).logits
            with (ctrl.override(gates) if gates is not None else contextlib.nullcontext()):
                s = model(input_ids=x).logits
        tot += kl_loss(s, t).item()
    return tot / len(batches)


# ---------------------------------------------------------------------------------------------
def cmd_prefetch(a):
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(a.model)
    AutoModelForCausalLM.from_pretrained(a.model)
    for split in ("train", "val"):
        c = get_chunks(a, tok, split)
        print(split, tuple(c.shape))


def cmd_transfer(a):
    model, tok, ctrl = load_model(a)
    params = hp_params(model, ("fmap",))
    for p_ in params:
        p_.requires_grad_(True)
    opt = torch.optim.Adam(params, lr=a.transfer_lr)
    loader = ChunkLoader(get_chunks(a, tok, "train"), a.batch, a.seed)
    st = base_model_of(model).hp_state
    model.train()
    for step in range(a.transfer_steps):
        x = next(loader).to(a.device)
        st["transfer"] = True
        with ctrl.override(1.0), autocast(a.device):
            model(input_ids=x)
            loss = torch.stack(st["transfer_losses"]).mean()
        st["transfer"] = False
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        if (step + 1) % a.log_every == 0:
            print(f"[transfer] {step+1}/{a.transfer_steps} mse {loss.item():.5f}", flush=True)
    os.makedirs(a.out, exist_ok=True)
    save_hp(model, os.path.join(a.out, "hp.pt"))
    # quick sanity number: KL of the all-linear model before any fine-tuning
    vb = list(get_chunks(a, tok, "val")[: a.n_select_batches * a.batch].split(a.batch))
    kl_lin = val_kl(model, ctrl, vb, a.device, gates=0.0)
    json.dump({"all_linear_kl_after_transfer": kl_lin}, open(os.path.join(a.out, "transfer.json"), "w"))
    print("all-linear KL after transfer:", kl_lin)


def cmd_select(a):
    model, tok, ctrl = load_model(a, a.base_hp)
    L, H = ctrl.L, ctrl.H
    B = a.budget
    vb = list(get_chunks(a, tok, "val")[: a.n_select_batches * a.batch].split(a.batch))
    scores, mask = None, None
    if a.method in ("kl_layer", "postnas") and B % H:
        raise SystemExit(f"{a.method} needs a budget divisible by {H}")
    if a.method == "random":
        mask = random_placement(L, H, B, a.seed)
    elif a.method == "evenly":
        mask = evenly_spaced(L, H, B)
    elif a.method == "head_sens":
        scores = torch.zeros(L, H)
        model.eval()
        with torch.no_grad():
            for x in vb:
                x = x.to(a.device)
                with autocast(a.device), teacher_mode(model, ctrl):
                    t = model(input_ids=x).logits
                for l in range(L):
                    for h in range(H):
                        g = torch.ones(L, H)
                        g[l, h] = 0
                        with autocast(a.device), ctrl.override(g):
                            s = model(input_ids=x).logits
                        scores[l, h] += kl_loss(s, t).item()
                print("head_sens batch done", flush=True)
        mask = topk_from_scores(scores, B)
    elif a.method == "kl_layer":
        scores = torch.zeros(L, H)
        for l in range(L):
            g = torch.ones(L, H)
            g[l] = 0
            scores[l] = val_kl(model, ctrl, vb, a.device, g)
        mask = topk_from_scores(scores, B, "layer")
    elif a.method == "retrieval":
        st = base_model_of(model).hp_state
        scores = torch.zeros(L, H)
        model.eval()
        for (n, d, ids, key, (s0, s1)) in passkey_set(tok, lengths=(1024, 2048), n_per=4, seed=123):
            x = torch.tensor([ids], device=a.device)
            st["collect"], st["probs"] = True, {}
            with torch.no_grad(), autocast(a.device), ctrl.override(1.0):
                model(input_ids=x)
            st["collect"] = False
            for l in range(L):
                scores[l] += st["probs"][l][0, :, s0:s1].sum(-1).cpu()
        mask = topk_from_scores(scores, B)
    elif a.method == "postnas":
        mask = postnas(a, model, tok, ctrl, vb)
    else:
        raise ValueError(a.method)
    save_mask(a.out, mask, method=a.method, budget=B, seed=a.seed,
              scores=None if scores is None else scores.tolist())
    print(a.method, "selected", int(mask.sum()), "heads; layers:", sorted(set(mask.nonzero()[:, 0].tolist())))


def postnas(a, model, tok, ctrl, vb):
    L, H = ctrl.L, ctrl.H
    k = a.budget // H
    rng = random.Random(a.seed)

    def hook(step, m):
        g = torch.zeros(L, H)
        g[rng.sample(range(L), k)] = 1
        ctrl.set_fixed(g.to(a.device))

    model = add_lora(a, model, mlp=False)
    train(a, model, tok, ctrl, gated=False, step_hook=hook, tag="[postnas supernet]")
    combos = list(itertools.combinations(range(L), k))
    if len(combos) > a.postnas_max_combos:
        combos = rng.sample(combos, a.postnas_max_combos)
    best, best_kl = None, float("inf")
    for c in combos:
        g = torch.zeros(L, H)
        g[list(c)] = 1
        kl = val_kl(model, ctrl, vb[:2], a.device, g)
        if kl < best_kl:
            best, best_kl = g, kl
    print("postnas best", sorted(best.nonzero()[:, 0].unique().tolist()), "KL", best_kl)
    return best


# ---------------------------------------------------------------------------------------------
def add_lora(a, model, mlp=False):
    from peft import LoraConfig, get_peft_model
    targets = ["q_proj", "k_proj", "v_proj", "o_proj"] + (["gate_proj", "up_proj", "down_proj"] if mlp else [])
    cfg = LoraConfig(r=a.lora_r, lora_alpha=2 * a.lora_r, lora_dropout=0.0, target_modules=targets)
    return get_peft_model(model, cfg)


def train(a, model, tok, ctrl, gated, step_hook=None, tag=""):
    params = [p_ for n, p_ in model.named_parameters() if "lora_" in n] + hp_params(model, ("fmap",))
    for p_ in params:
        p_.requires_grad_(True)
    groups = [{"params": params, "lr": a.lr}]
    if gated:
        ctrl.log_alpha.requires_grad_(True)
        groups.append({"params": [ctrl.log_alpha], "lr": a.gate_lr})
    opt = torch.optim.AdamW(groups, weight_decay=0.0)
    for g_ in opt.param_groups:
        g_["base"] = g_["lr"]
    if a.grad_ckpt:
        base_model_of(model).gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    loader = ChunkLoader(get_chunks(a, tok, "train"), a.batch, a.seed)
    rng = random.Random(a.seed)
    hist = []
    model.train()
    t0 = time.time()
    for step in range(a.steps):
        lr_scale = min(1.0, (step + 1) / max(1, a.steps // 20))
        for g_ in opt.param_groups:
            g_["lr"] = g_["base"] * lr_scale
        if step_hook:
            step_hook(step, model)
        opt.zero_grad(set_to_none=True)
        for _ in range(a.accum):
            if gated and ctrl.mode == "nested":
                ctrl.cur_budget = rng.choice(ctrl.budgets)
            x = next(loader).to(a.device)
            with autocast(a.device):
                with torch.no_grad(), teacher_mode(model, ctrl):   # teacher BEFORE student (see hybrid_hf)
                    t = model(input_ids=x).logits
                out = model(input_ids=x, labels=x if "ce" in a.loss else None)
                loss = 0.0
                if "kl" in a.loss:
                    loss = loss + kl_loss(out.logits, t)
                if "ce" in a.loss:
                    loss = loss + out.loss
                if gated:
                    target = max(ctrl.budgets) if ctrl.mode == "nested" else a.budget
                    loss = loss + a.lam * ctrl.penalty(target)
            (loss / a.accum).backward()
        torch.nn.utils.clip_grad_norm_([p_ for g_ in groups for p_ in g_["params"]], 1.0)
        opt.step()
        if (step + 1) % a.log_every == 0:
            rec = {"step": step + 1, "loss": loss.item(), "min": (time.time() - t0) / 60}
            if gated:
                rec["expected_open"] = ctrl.expected_open().item()
            hist.append(rec)
            print(tag, rec, flush=True)
    return hist


def cmd_train(a):
    model, tok, ctrl = load_model(a, a.base_hp)
    L, H = ctrl.L, ctrl.H
    gated = a.placement == "gated"
    budgets = [int(b) for b in a.budgets.split(",")]
    if a.placement == "all_linear":
        ctrl.set_fixed(torch.zeros(L, H))
    elif a.placement == "all_softmax":
        ctrl.set_fixed(torch.ones(L, H))
    elif a.placement.startswith("file:"):
        ctrl.set_fixed(load_mask(a.placement[5:]).to(a.device))
    elif gated:
        ctrl.set_learned(a.gate_mode, a.init_log_alpha, budgets)
    else:
        raise ValueError(a.placement)
    model = add_lora(a, model)
    os.makedirs(a.out, exist_ok=True)
    hist = train(a, model, tok, ctrl, gated, tag=f"[{a.placement}]")
    vb = list(get_chunks(a, tok, "val")[: a.n_select_batches * a.batch].split(a.batch))
    res = {"args": vars(a), "history": hist}
    if gated:
        for b in (budgets if a.gate_mode == "nested" else [a.budget]):
            m = ctrl.topk_mask(b)
            save_mask(os.path.join(a.out, f"mask_B{b}.json"), m, method=f"{a.gate_mode}_gated", budget=b,
                      scores=ctrl.scores().cpu().tolist())
            if b == a.budget or a.gate_mode == "hc":
                save_mask(os.path.join(a.out, "mask.json"), m, method=f"{a.gate_mode}_gated", budget=b)
            res[f"val_kl_rounded_B{b}"] = val_kl(model, ctrl, vb, a.device, m)
        ctrl.eval()
        res["val_kl_soft_gates"] = val_kl(model, ctrl, vb, a.device)
    else:
        res["val_kl"] = val_kl(model, ctrl, vb, a.device)
        save_mask(os.path.join(a.out, "mask.json"), ctrl.mask, method=a.placement)
    model.save_pretrained(os.path.join(a.out, "lora"))
    save_hp(model, os.path.join(a.out, "hp.pt"))
    json.dump(res, open(os.path.join(a.out, "train.json"), "w"), indent=1)
    print({k: v for k, v in res.items() if k.startswith("val_kl")})


def main(argv=None):
    a = get_args(argv)
    torch.manual_seed(a.seed)
    {"prefetch": cmd_prefetch, "transfer": cmd_transfer, "select": cmd_select, "train": cmd_train}[a.cmd](a)


if __name__ == "__main__":
    main()
