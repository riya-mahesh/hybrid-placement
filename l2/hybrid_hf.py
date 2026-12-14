"""Turn a pretrained Hugging Face decoder (Qwen2 / Llama family) into a gated hybrid.

Each layer's self_attn is replaced by HybridAttention, which keeps the original q/k/v/o
projections (so LoRA can target them by name) and adds per-head feature maps for a linear
branch. Output per head = g * softmax_attention + (1 - g) * linear_attention, with g from a
shared GateController (hp.gates). With all gates = 1 the model is exactly the original model,
so the same object (with LoRA adapters disabled) also serves as the teacher.

KV cache: supported for correctness (lm-eval generation passes use_cache=True), by storing full
k/v in the HF cache and running both branches over it. The linear branch is evaluated in its
parallel form over the cache, so this measures quality, not the speed of a real recurrent cache.

Tested against transformers 4.57 (Qwen2). Other versions may change the attention call.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

from hp.attention import FeatureMap, apply_rope, linear_attn
from hp.gates import GateController


def _allowed_from_mask(mask, B, Tq, Tk, device):
    """Return bool (B or 1, 1, Tq, Tk): True = query may attend to key (includes causality and
    padding). Each query may always attend to itself so padded rows never become NaN."""
    if mask is None:
        q_pos = torch.arange(Tq, device=device)[:, None] + (Tk - Tq)
        allowed = (torch.arange(Tk, device=device)[None, :] <= q_pos)[None, None]
    else:
        if mask.dim() == 2:   # (B, Tk) padding mask
            q_pos = torch.arange(Tq, device=device)[:, None] + (Tk - Tq)
            causal = torch.arange(Tk, device=device)[None, :] <= q_pos
            allowed = causal[None, None] & mask[:, None, None, :].bool()
        elif mask.dtype == torch.bool:
            allowed = mask
        else:
            allowed = mask > torch.finfo(mask.dtype).min / 2
        allowed = allowed[..., -Tq:, -Tk:]
    self_pos = torch.zeros(Tq, Tk, dtype=torch.bool, device=device)
    self_pos[torch.arange(Tq, device=device), torch.arange(Tq, device=device) + (Tk - Tq)] = True
    return allowed | self_pos


class HybridAttention(nn.Module):
    def __init__(self, orig, layer_idx, controller, state, fmap="hedgehog"):
        super().__init__()
        cfg = orig.config
        self.config = cfg
        self.layer_idx = layer_idx
        self.head_dim = getattr(orig, "head_dim", cfg.hidden_size // cfg.num_attention_heads)
        self.n_heads = cfg.num_attention_heads
        self.n_kv = cfg.num_key_value_heads
        self.q_proj, self.k_proj, self.v_proj, self.o_proj = orig.q_proj, orig.k_proj, orig.v_proj, orig.o_proj
        self.fq = FeatureMap(self.n_heads, self.head_dim, fmap)
        self.fk = FeatureMap(self.n_heads, self.head_dim, fmap)
        # plain attributes (not submodules): shared across layers
        object.__setattr__(self, "_ctrl", controller)
        object.__setattr__(self, "_st", state)

    def forward(self, hidden_states, position_embeddings=None, attention_mask=None,
                past_key_values=None, cache_position=None, **kwargs):
        if past_key_values is None:
            past_key_values = kwargs.get("past_key_value")
        B, T, _ = hidden_states.shape
        q = self.q_proj(hidden_states).view(B, T, -1, self.head_dim).transpose(1, 2)
        k = self.k_proj(hidden_states).view(B, T, -1, self.head_dim).transpose(1, 2)
        v = self.v_proj(hidden_states).view(B, T, -1, self.head_dim).transpose(1, 2)
        cos, sin = position_embeddings
        q, k = apply_rope(q, cos, sin), apply_rope(k, cos, sin)
        if past_key_values is not None:
            k, v = past_key_values.update(k, v, self.layer_idx,
                                          {"sin": sin, "cos": cos, "cache_position": cache_position})
        rep = self.n_heads // self.n_kv
        if rep > 1:
            k, v = k.repeat_interleave(rep, 1), v.repeat_interleave(rep, 1)
        Tk = k.shape[-2]
        allowed = _allowed_from_mask(attention_mask, B, T, Tk, q.device)

        st, g = self._st, self._ctrl.layer_gate(self.layer_idx)
        need_soft = bool((g > 0).any()) or st["transfer"] or st["collect"]
        need_lin = bool((g < 1).any()) or st["transfer"]
        gh = g.view(1, self.n_heads, 1, 1).to(v.dtype)
        o = 0.0
        if need_soft:
            if st["collect"]:
                s = (q.float() @ k.float().transpose(-1, -2)) * self.head_dim ** -0.5
                p = s.masked_fill(~allowed, float("-inf")).softmax(-1)
                st["probs"][self.layer_idx] = p[:, :, -1, :].detach()     # last query row only
                o_s = (p @ v.float()).to(v.dtype)
            else:
                o_s = F.scaled_dot_product_attention(q, k, v, attn_mask=allowed)
            o = o + gh * o_s
        if need_lin:
            o_l = linear_attn(self.fq(q), self.fk(k), v, allowed)
            o = o + (1 - gh) * o_l
        if st["transfer"]:
            st["transfer_losses"].append(F.mse_loss(o_l.float(), o_s.detach().float()))
        o = o.transpose(1, 2).reshape(B, T, -1)
        return self.o_proj(o), None


def base_model_of(model):
    """Unwrap a peft model to the underlying *ForCausalLM."""
    return model.get_base_model() if hasattr(model, "get_base_model") else model


def decoder_layers(model):
    return base_model_of(model).model.layers


def patch_model(model, fmap="hedgehog", granularity="head"):
    """Replace every self_attn with HybridAttention. Returns the GateController."""
    cfg = model.config
    L, H = cfg.num_hidden_layers, cfg.num_attention_heads
    ctrl = GateController(L, H, granularity).to(next(model.parameters()).device)
    state = dict(transfer=False, collect=False, probs={}, transfer_losses=[])
    for i, layer in enumerate(model.model.layers):
        layer.self_attn = HybridAttention(layer.self_attn, i, ctrl, state, fmap).to(
            next(layer.parameters()).device)
    model.hp_gates = ctrl
    object.__setattr__(model, "hp_state", state)

    def pre_hook(module, args):
        ctrl.sample()
        state["transfer_losses"] = []

    model.model.register_forward_pre_hook(pre_hook)
    model.config.use_cache = False
    return ctrl


def hp_params(model, which=("fmap",)):
    out = []
    for n, p in model.named_parameters():
        if "fmap" in which and (".fq." in n or ".fk." in n):
            out.append(p)
        if "gates" in which and "hp_gates" in n:
            out.append(p)
    return out


def save_hp(model, path):
    """Save feature maps + gate controller (everything we add on top of the base model)."""
    layers = decoder_layers(model)
    sd = {f"{i}.{n}": t.detach().cpu() for i, l in enumerate(layers)
          for n, t in list(l.self_attn.fq.state_dict(prefix="fq.").items())
          + list(l.self_attn.fk.state_dict(prefix="fk.").items())}
    ctrl = base_model_of(model).hp_gates
    torch.save({"fmaps": sd, "gates": {k: v.cpu() for k, v in ctrl.state_dict().items()},
                "gate_mode": ctrl.mode, "granularity": ctrl.granularity}, path)


def load_hp(model, path, load_gates=False):
    ck = torch.load(path, map_location="cpu", weights_only=False)
    for i, l in enumerate(decoder_layers(model)):
        a = l.self_attn
        a.fq.load_state_dict({k[len(f"{i}.fq."):]: v for k, v in ck["fmaps"].items()
                              if k.startswith(f"{i}.fq.")})
        a.fk.load_state_dict({k[len(f"{i}.fk."):]: v for k, v in ck["fmaps"].items()
                              if k.startswith(f"{i}.fk.")})
    if load_gates:
        base_model_of(model).hp_gates.load_state_dict(ck["gates"])
    return ck
