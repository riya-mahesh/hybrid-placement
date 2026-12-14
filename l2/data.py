"""Level-2 data.

Conversion data: Alpaca-cleaned (as in LoLCATs) or a FineWeb-Edu sample, packed into
fixed-length chunks. The last `val_frac` of documents is held out for selection/KL evaluation.

Passkey retrieval (needle in a haystack): a random 5-digit key hidden at some depth inside
filler text; the model must repeat it. Cheap, exact long-context recall test.
"""
import random

import torch

ALPACA = "yahma/alpaca-cleaned"
FINEWEB = ("HuggingFaceFW/fineweb-edu", "sample-10BT")


def _alpaca_texts():
    from datasets import load_dataset
    ds = load_dataset(ALPACA, split="train")
    for ex in ds:
        inp = f"\n\n### Input:\n{ex['input']}" if ex["input"] else ""
        yield f"### Instruction:\n{ex['instruction']}{inp}\n\n### Response:\n{ex['output']}"


def _fineweb_texts(n_docs):
    from datasets import load_dataset
    ds = load_dataset(FINEWEB[0], name=FINEWEB[1], split="train", streaming=True)
    for i, ex in enumerate(ds):
        if i >= n_docs:
            break
        yield ex["text"]


def packed_chunks(tokenizer, source="alpaca", seq_len=1024, split="train", val_frac=0.02,
                  max_tokens=None, fineweb_docs=200_000):
    texts = list(_alpaca_texts() if source == "alpaca" else _fineweb_texts(fineweb_docs))
    n_val = max(1, int(len(texts) * val_frac))
    texts = texts[-n_val:] if split == "val" else texts[:-n_val]
    eos = tokenizer.eos_token_id
    buf, chunks = [], []
    for t in texts:
        buf.extend(tokenizer(t, add_special_tokens=False)["input_ids"] + [eos])
        while len(buf) >= seq_len:
            chunks.append(buf[:seq_len])
            buf = buf[seq_len:]
            if max_tokens and len(chunks) * seq_len >= max_tokens:
                return torch.tensor(chunks)
    return torch.tensor(chunks)


class ChunkLoader:
    def __init__(self, chunks, batch, seed):
        self.chunks, self.batch = chunks, batch
        self.g = torch.Generator().manual_seed(seed)

    def __next__(self):
        idx = torch.randint(0, len(self.chunks), (self.batch,), generator=self.g)
        return self.chunks[idx]


FILLER = ("The grass is green. The sky is blue. The sun is yellow. Here we go. "
          "There and back again. ")


def passkey_example(tokenizer, n_tokens, depth, rng):
    """Returns (input_ids list, key string, (start, end) token span of the key in the prompt)."""
    key = str(rng.randint(10000, 99999))
    needle = f" The pass key is {key}. Remember it. {key} is the pass key. "
    question = " What is the pass key? The pass key is"
    filler_ids = tokenizer(FILLER, add_special_tokens=False)["input_ids"]
    needle_ids = tokenizer(needle, add_special_tokens=False)["input_ids"]
    q_ids = tokenizer(question, add_special_tokens=False)["input_ids"]
    n_fill = max(0, n_tokens - len(needle_ids) - len(q_ids))
    fill = (filler_ids * (n_fill // len(filler_ids) + 1))[:n_fill]
    cut = int(len(fill) * depth)
    ids = fill[:cut] + needle_ids + fill[cut:] + q_ids
    key_ids = tokenizer(f" {key}", add_special_tokens=False)["input_ids"]
    # locate the first occurrence of the key's tokens inside the needle
    start = cut
    for j in range(cut, cut + len(needle_ids) - len(key_ids) + 1):
        if ids[j:j + len(key_ids)] == key_ids:
            start = j
            break
    return ids, key, (start, start + len(key_ids))


def passkey_set(tokenizer, lengths=(1024, 2048, 4096), depths=(0.1, 0.3, 0.5, 0.7, 0.9), n_per=10, seed=0):
    rng = random.Random(seed)
    return [(L, d, *passkey_example(tokenizer, L, d, rng)) for L in lengths for d in depths for _ in range(n_per)]
