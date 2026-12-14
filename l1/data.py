"""Synthetic tasks.

MQAR (multi-query associative recall, Zoology 2312.04927 style):
    [k1 v1 k2 v2 ... kK vK] [0 0 .. kq 0 .. 0 0 .. kq' 0 ..]
    Keys come from [1, V/2), values from [V/2, V). Every key is queried once, at a random slot
    after the key-value block. The label at a query-key position is its value (next-token
    prediction); all other labels are -100. Token 0 is filler. Answers are never shown after
    the query, so the task cannot be solved by eliminating already-answered values.

Markov LM (secondary task): sequences from a fixed sparse random Markov chain. Linear attention
handles it easily; it checks that placements chosen for recall don't hurt local modelling.
Labels are the next token at every position.

Fixed seeds keep evaluation sets identical across runs:
    TEST_SEED  - final test set, never used for selection
    SELECT_SEED - held-out set used by selection methods (no test leakage)
"""
import torch

TEST_SEED = 1_000_003
SELECT_SEED = 2_000_003


class MQAR:
    def __init__(self, vocab=8192, num_kv=64):
        self.vocab = vocab
        self.num_kv = num_kv
        self.n_keys = vocab // 2 - 1          # keys in [1, V/2)
        self.val_offset = vocab // 2          # values in [V/2, V)
        self.n_vals = vocab - vocab // 2

    def sample(self, B, T, gen, device):
        K = self.num_kv
        n_slots = (T - 2 * K) // 2
        assert n_slots >= K, f"seq_len {T} too short for {K} key-value pairs"
        keys = torch.rand(B, self.n_keys, generator=gen, device=device).argsort(-1)[:, :K] + 1
        vals = torch.randint(0, self.n_vals, (B, K), generator=gen, device=device) + self.val_offset
        x = torch.zeros(B, T, dtype=torch.long, device=device)
        y = torch.full((B, T), -100, dtype=torch.long, device=device)
        x[:, 0:2 * K:2] = keys
        x[:, 1:2 * K:2] = vals
        slots = torch.rand(B, n_slots, generator=gen, device=device).argsort(-1)[:, :K]
        pos = 2 * K + 2 * slots
        x.scatter_(1, pos, keys)
        # The value is NOT written after the query key: otherwise answered values are visible
        # and a model can score ~H_K/K (0.34 for K=8) by elimination without any recall.
        y.scatter_(1, pos, vals)
        return x, y

    def kv_positions(self):
        """Positions of the i-th key and value in the context block (for retrieval scores)."""
        K = self.num_kv
        return torch.arange(0, 2 * K, 2), torch.arange(1, 2 * K, 2)


class Markov:
    def __init__(self, vocab=8192, n_states=512, branching=8, seed=0):
        g = torch.Generator().manual_seed(seed)
        self.n_states, self.offset = n_states, 1
        P = torch.zeros(n_states, n_states)
        for s in range(n_states):
            nxt = torch.randperm(n_states, generator=g)[:branching]
            w = torch._standard_gamma(torch.ones(branching))  # Dirichlet(1)
            P[s, nxt] = w / w.sum()
        self.P = P
        stat = torch.full((n_states,), 1.0 / n_states)
        for _ in range(200):
            stat = stat @ P
        ent = -(P.clamp_min(1e-12).log() * P).sum(1)
        self.entropy_rate = float((stat * ent).sum())   # best achievable CE (nats)
        self._pool = {}

    def _generate(self, N, T, gen):
        x = torch.zeros(N, T, dtype=torch.long)
        x[:, 0] = torch.randint(0, self.n_states, (N,), generator=gen)
        for t in range(1, T):
            x[:, t] = torch.multinomial(self.P[x[:, t - 1]], 1, generator=gen).squeeze(1)
        return x + self.offset

    def sample(self, B, T, gen, device, pool_size=8192):
        if T not in self._pool:
            self._pool[T] = self._generate(pool_size, T + 1, torch.Generator().manual_seed(T))
        idx = torch.randint(0, self._pool[T].shape[0], (B,), generator=gen, device=device).cpu()
        seq = self._pool[T][idx].to(device)
        return seq[:, :-1], seq[:, 1:]


def make_gen(seed, device):
    return torch.Generator(device=device).manual_seed(seed)
