"""Evaluate a Level-2 model.

  --run DIR     a directory written by `l2.run train` (lora/, hp.pt, mask.json)
  --teacher     the original model (all softmax), for the ceiling row
  --hp FILE --all_linear   the transferred base with every head linear and no fine-tuning

Metrics
  val_kl        KL to the original model on held-out conversion data
  passkey       needle-in-a-haystack accuracy by context length and depth
  lm-eval       general tasks (default 0-shot: piqa, arc_easy, arc_challenge, hellaswag,
                winogrande), MMLU 5-shot (--mmlu), recall-heavy tasks (--recall_tasks).
                Check task names with `lm_eval --tasks list` for your lm-eval version.
"""
import argparse
import json
import os
from collections import defaultdict

import torch

from hp.placement import load_mask
from l2 import run as R
from l2.data import passkey_set


def get_args():
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="Qwen/Qwen2.5-0.5B")
    p.add_argument("--run", default="")
    p.add_argument("--teacher", action="store_true")
    p.add_argument("--hp", default="")
    p.add_argument("--all_linear", action="store_true")
    p.add_argument("--out", required=True)
    p.add_argument("--data", default="alpaca")
    p.add_argument("--data_cache", default=os.environ.get("HP_DATA_CACHE", "data_cache"))
    p.add_argument("--seq_len", type=int, default=1024)
    p.add_argument("--general_tasks", default="piqa,arc_easy,arc_challenge,hellaswag,winogrande")
    p.add_argument("--mmlu", action="store_true")
    p.add_argument("--recall_tasks", default="swde,fda,squad_completion")
    p.add_argument("--passkey_lengths", default="1024,2048,4096")
    p.add_argument("--passkey_n", type=int, default=10)
    p.add_argument("--batch_size", type=int, default=8)
    p.add_argument("--limit", type=float, default=None, help="lm-eval limit (for quick tests)")
    p.add_argument("--skip_lm_eval", action="store_true")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    return p.parse_args()


@torch.no_grad()
def passkey_eval(model, tok, lengths, n, device):
    model.eval()
    by = defaultdict(list)
    for L, d, ids, key, _ in passkey_set(tok, lengths=lengths, n_per=n, seed=7):
        x = torch.tensor([ids], device=device)
        with R.autocast(device):
            out = model.generate(input_ids=x, attention_mask=torch.ones_like(x), max_new_tokens=8,
                                 do_sample=False, use_cache=True, pad_token_id=tok.eos_token_id)
        ok = key in tok.decode(out[0, x.shape[1]:])
        by[L].append(ok)
        by[f"{L}@{d}"].append(ok)
    return {str(k): sum(v) / len(v) for k, v in by.items()}


def main():
    a = get_args()
    ra = R.get_args(["select", "--model", a.model, "--data", a.data, "--data_cache", a.data_cache,
                     "--seq_len", str(a.seq_len), "--device", a.device, "--batch", "4"])
    hp = os.path.join(a.run, "hp.pt") if a.run else a.hp
    model, tok, ctrl = R.load_model(ra, hp)
    L, H = ctrl.L, ctrl.H
    res = {"run": a.run, "teacher": a.teacher, "all_linear": a.all_linear}
    if a.run:
        mask = load_mask(os.path.join(a.run, "mask.json")).to(a.device)
        ctrl.set_fixed(mask)
        res["n_softmax"] = int(mask.sum())
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, os.path.join(a.run, "lora"))
    elif a.all_linear:
        ctrl.set_fixed(torch.zeros(L, H))
        res["n_softmax"] = 0
    else:
        ctrl.set_fixed(torch.ones(L, H))
        res["n_softmax"] = L * H
    vb = list(R.get_chunks(ra, tok, "val")[:32].split(4))
    res["val_kl"] = R.val_kl(model, ctrl, vb, a.device)
    print("val_kl", res["val_kl"], flush=True)
    if hasattr(model, "merge_and_unload"):
        model = model.merge_and_unload()
    model.eval()

    res["passkey"] = passkey_eval(model, tok, [int(x) for x in a.passkey_lengths.split(",")],
                                  a.passkey_n, a.device)
    print("passkey", {k: v for k, v in res["passkey"].items() if "@" not in k}, flush=True)

    if not a.skip_lm_eval:
        from lm_eval import simple_evaluate
        from lm_eval.models.huggingface import HFLM
        lm = HFLM(pretrained=model, tokenizer=tok, batch_size=a.batch_size)
        groups = [("general", a.general_tasks, 0), ("recall", a.recall_tasks, 0)]
        if a.mmlu:
            groups.append(("mmlu", "mmlu", 5))
        res["lm_eval"] = {}
        for name, tasks, fs in groups:
            if not tasks:
                continue
            try:
                with R.autocast(a.device):
                    r = simple_evaluate(model=lm, tasks=tasks.split(","), num_fewshot=fs, limit=a.limit)
                res["lm_eval"][name] = r["results"]
            except Exception as e:     # unknown task names, download failures, ...
                res["lm_eval"][name] = {"error": repr(e)}
                print(f"lm-eval group {name} failed: {e!r}", flush=True)
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    json.dump(res, open(a.out, "w"), indent=1)
    print("wrote", a.out)


if __name__ == "__main__":
    main()
