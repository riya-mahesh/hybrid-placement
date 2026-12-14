"""Correctness checks for the HF hybrid patch on a tiny random Qwen2 (CPU, no downloads).

1. gates = 1  -> logits identical to the unpatched model (plain, left-padded batch)
2. gates = 1  -> greedy generation with KV cache identical to the unpatched model
3. gates = 0  -> runs, differs from the teacher; linear branch also works with the cache
4. attention transfer loss decreases; save_hp / load_hp round-trip
5. LoRA wrapping, teacher_mode (adapters off + gates 1) reproduces the original logits
6. hard-concrete gates receive gradients through the patched layers
"""
import copy
import os
import sys
import tempfile

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from transformers import Qwen2Config, Qwen2ForCausalLM  # noqa: E402

from l2.hybrid_hf import hp_params, load_hp, patch_model, save_hp  # noqa: E402
from l2.run import kl_loss, teacher_mode  # noqa: E402

torch.manual_seed(0)
cfg = Qwen2Config(vocab_size=200, hidden_size=64, intermediate_size=128, num_hidden_layers=3,
                  num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=256)
cfg._attn_implementation = "sdpa"
ref = Qwen2ForCausalLM(cfg).eval()
model = copy.deepcopy(ref)
ctrl = patch_model(model, "hedgehog")
model.eval()
L, H = 3, 4

x = torch.randint(0, 200, (2, 40))
with torch.no_grad():
    a = ref(input_ids=x).logits
    ctrl.set_fixed(torch.ones(L, H))
    b = model(input_ids=x).logits
print("1a max |diff| gates=1:", (a - b).abs().max().item())
assert torch.allclose(a, b, atol=1e-4)

am = torch.ones(2, 40, dtype=torch.long)
am[0, :7] = 0  # left padding on the first row
with torch.no_grad():
    a = ref(input_ids=x, attention_mask=am).logits
    b = model(input_ids=x, attention_mask=am).logits
d = (a - b)[am.bool()].abs().max().item()
print("1b max |diff| with padding:", d)
assert d < 1e-4 and torch.isfinite(b).all()

with torch.no_grad():
    ga = ref.generate(input_ids=x[:, :20], max_new_tokens=10, do_sample=False, use_cache=True, pad_token_id=0)
    gb = model.generate(input_ids=x[:, :20], max_new_tokens=10, do_sample=False, use_cache=True, pad_token_id=0)
    gc = model.generate(input_ids=x[:, :20], max_new_tokens=10, do_sample=False, use_cache=False, pad_token_id=0)
print("2 generation equal (cache / no cache):", torch.equal(ga, gb), torch.equal(ga, gc))
assert torch.equal(ga, gb) and torch.equal(ga, gc)

with torch.no_grad():
    ctrl.set_fixed(torch.zeros(L, H))
    lin = model(input_ids=x).logits
    g1 = model.generate(input_ids=x[:, :20], max_new_tokens=6, do_sample=False, use_cache=True, pad_token_id=0)
    g2 = model.generate(input_ids=x[:, :20], max_new_tokens=6, do_sample=False, use_cache=False, pad_token_id=0)
print("3 all-linear differs from teacher:", (lin - a).abs().max().item() > 1e-3,
      "| cached == uncached generation:", torch.equal(g1, g2))
assert torch.equal(g1, g2)

# 4. attention transfer
model.train()
ps = hp_params(model, ("fmap",))
for p in ps:
    p.requires_grad_(True)
opt = torch.optim.Adam(ps, lr=1e-2)
st = model.hp_state
losses = []
for i in range(60):
    st["transfer"] = True
    with ctrl.override(1.0):
        model(input_ids=torch.randint(0, 200, (4, 48)))
        loss = torch.stack(st["transfer_losses"]).mean()
    st["transfer"] = False
    opt.zero_grad()
    loss.backward()
    opt.step()
    losses.append(loss.item())
print(f"4 transfer mse {losses[0]:.5f} -> {losses[-1]:.5f}")
assert losses[-1] < losses[0]
tmp = tempfile.mkdtemp()
save_hp(model, os.path.join(tmp, "hp.pt"))
m2 = copy.deepcopy(ref)
c2 = patch_model(m2)
load_hp(m2, os.path.join(tmp, "hp.pt"))
c2.set_fixed(torch.zeros(L, H))
ctrl.set_fixed(torch.zeros(L, H))
model.eval()
m2.eval()
with torch.no_grad():
    assert torch.allclose(model(input_ids=x).logits, m2(input_ids=x).logits, atol=1e-5)
print("4 save/load hp round-trip OK")

# 5. LoRA + teacher mode
from peft import LoraConfig, get_peft_model  # noqa: E402
pm = get_peft_model(m2, LoraConfig(r=4, lora_alpha=8, target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
                                   init_lora_weights=False))
with torch.no_grad(), teacher_mode(pm, c2):
    t = pm(input_ids=x).logits
with torch.no_grad():
    a = ref(input_ids=x).logits
print("5 teacher_mode == original:", (t - a).abs().max().item())
assert torch.allclose(t, a, atol=1e-4)

# 6. gates get gradients
c2.set_learned("hc", 1.0)
c2.log_alpha.requires_grad_(True)
pm.train()
out = pm(input_ids=x).logits
loss = kl_loss(out, a) + 0.1 * c2.penalty(4)
loss.backward()
print("6 grad on log_alpha:", c2.log_alpha.grad.abs().sum().item())
assert c2.log_alpha.grad.abs().sum() > 0
print("SMOKE L2 OK")
