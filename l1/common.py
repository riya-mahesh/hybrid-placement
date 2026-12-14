"""Training loop and evaluation shared by l1.train and l1.select."""
import contextlib
import math
import random

import torch
import torch.nn.functional as F

from l1.data import SELECT_SEED, TEST_SEED, make_gen

MONITOR_SEED = SELECT_SEED + 7   # small set for curves during training (not the test set)


def autocast(device):
    if device.startswith("cuda"):
        return torch.autocast("cuda", dtype=torch.bfloat16)
    return contextlib.nullcontext()


def get_batch(tasks, B, T, gen, device):
    """Returns (x, y). With a Markov task present, half the batch is Markov."""
    mqar, markov = tasks["mqar"], tasks.get("markov")
    if markov is None:
        return mqar.sample(B, T, gen, device)
    x1, y1 = mqar.sample(B - B // 2, T, gen, device)
    x2, y2 = markov.sample(B // 2, T, gen, device)
    return torch.cat([x1, x2]), torch.cat([y1, y2])


def kl_to_teacher(logits, t_logits, y):
    """KL(teacher || student) averaged over labelled positions."""
    m = y != -100
    s = F.log_softmax(logits[m].float(), -1)
    t = F.log_softmax(t_logits[m].float(), -1)
    return (t.exp() * (t - s)).sum(-1).mean()


def task_loss(logits, y, t_logits=None):
    if t_logits is None:
        return F.cross_entropy(logits.flatten(0, 1).float(), y.flatten(), ignore_index=-100)
    return kl_to_teacher(logits, t_logits, y)


def lr_at(step, total, base, warmup_frac=0.02, final_frac=0.1):
    w = max(1, int(total * warmup_frac))
    if step < w:
        return base * (step + 1) / w
    p = (step - w) / max(1, total - w)
    return base * (final_frac + (1 - final_frac) * 0.5 * (1 + math.cos(math.pi * p)))


@torch.no_grad()
def evaluate(model, tasks, T, n, bs, seed, device, teacher=None):
    was = model.training
    model.eval()
    gen = make_gen(seed, device)
    correct = total = 0
    kl_sum = kl_n = 0.0
    for _ in range(max(1, n // bs)):
        x, y = tasks["mqar"].sample(bs, T, gen, device)
        with autocast(device):
            logits = model(x)
            t_logits = teacher(x) if teacher is not None else None
        m = y != -100
        correct += (logits.argmax(-1)[m] == y[m]).sum().item()
        total += m.sum().item()
        if teacher is not None:
            kl_sum += kl_to_teacher(logits, t_logits, y).item()
            kl_n += 1
    out = {"acc": correct / max(total, 1)}
    if teacher is not None:
        out["kl"] = kl_sum / max(kl_n, 1)
    if tasks.get("markov") is not None:
        ce = 0.0
        nb = max(1, n // (4 * bs))
        for _ in range(nb):
            x, y = tasks["markov"].sample(bs, T, gen, device)
            with autocast(device):
                ce += F.cross_entropy(model(x).flatten(0, 1).float(), y.flatten()).item()
        out["markov_ce"] = ce / nb
        out["markov_ce_optimal"] = tasks["markov"].entropy_rate
    model.train(was)
    return out


def full_eval(model, tasks, a, device, teacher=None):
    """Final metrics on the fixed TEST set, at the training length and at 2x length."""
    res = evaluate(model, tasks, a.seq_len, a.n_test, a.eval_bs, TEST_SEED, device, teacher)
    res2 = evaluate(model, tasks, 2 * a.seq_len, a.n_test, max(1, a.eval_bs // 2),
                    TEST_SEED + 1, device, teacher)
    res["acc_2x"] = res2["acc"]
    if "kl" in res2:
        res["kl_2x"] = res2["kl"]
    return res


def train_loop(model, a, tasks, device, teacher=None, steps=None, gated=False, params=None,
               step_hook=None, log=print, tag=""):
    """Train `model` for `steps` steps.

    a.lr / a.gate_lr         learning rates for weights / gate log_alphas
    a.lam, a.budget          budget penalty weight and target (gated runs)
    a.warmup_frac            fraction of steps run as all-softmax before gates switch on
    a.aux_transfer           weight of an auxiliary loss training linear branches to imitate
                             softmax outputs (applied during the softmax warm-up)
    a.freeze_weights         train only the gates
    teacher                  if given, loss = KL to teacher at labelled positions; else CE
    """
    steps = a.steps if steps is None else steps
    if steps <= 0:
        return []
    gen = make_gen(a.seed * 7919 + 17, device)
    rng = random.Random(a.seed)
    if params is None:
        params = [] if a.freeze_weights else model.weight_params()
    groups = []
    if params:
        groups.append({"params": params, "lr": a.lr, "weight_decay": a.weight_decay, "base": a.lr})
    if gated:
        groups.append({"params": [model.gates.log_alpha], "lr": a.gate_lr, "weight_decay": 0.0,
                       "base": a.gate_lr})
    opt = torch.optim.AdamW(groups, betas=(0.9, 0.95))
    warm = int(steps * a.warmup_frac) if gated else 0
    hist = []
    model.train()
    for step in range(steps):
        if step_hook is not None:
            step_hook(step, model)
        for gp in opt.param_groups:
            gp["lr"] = lr_at(step, steps, gp["base"])
        if gated and model.gates.mode == "nested":
            model.gates.cur_budget = rng.choice(model.gates.budgets)
        in_warm = step < warm
        x, y = get_batch(tasks, a.batch, a.seq_len, gen, device)
        ctx = model.gates.override(1.0) if (gated and in_warm) else contextlib.nullcontext()
        model.st["transfer"] = a.aux_transfer > 0 and in_warm
        with ctx, autocast(device):
            t_logits = None
            if teacher is not None:
                with torch.no_grad():
                    t_logits = teacher(x)
            logits = model(x)
            loss = task_loss(logits, y, t_logits)
            if model.st["transfer"]:
                loss = loss + a.aux_transfer * torch.stack(model.st["transfer_losses"]).mean()
            pen = None
            if gated and not in_warm:
                target = max(model.gates.budgets) if model.gates.mode == "nested" else a.budget
                pen = model.gates.penalty(target)
                loss = loss + a.lam * pen
        model.st["transfer"] = False
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_([p for g in groups for p in g["params"]], a.grad_clip)
        opt.step()
        if (step + 1) % a.eval_every == 0 or step == steps - 1:
            ev = evaluate(model, tasks, a.seq_len, a.n_monitor, a.eval_bs, MONITOR_SEED, device, teacher)
            rec = {"step": step + 1, "loss": loss.item(), **ev}
            if gated:
                rec["expected_open"] = model.gates.expected_open().item()
                rec["log_alpha"] = model.gates.scores().cpu().tolist()
            hist.append(rec)
            log(f"{tag} step {step+1}/{steps} loss {loss.item():.4f} acc {ev['acc']:.3f}"
                + (f" kl {ev['kl']:.4f}" if "kl" in ev else "")
                + (f" E[open] {rec['expected_open']:.1f}" if gated else ""))
    return hist
