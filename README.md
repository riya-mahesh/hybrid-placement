# Learned softmax/linear placement in hybrid models

Question: can a model learn *which* attention heads (or layers) should stay softmax and which can
become linear attention, and does a learned placement beat hand-designed and score-based ones?

Every head computes both branches from the same q, k, v and mixes them with a gate g:
`out = g · softmax_attention + (1 − g) · linear_attention`. A placement is the final 0/1 mask.

```
hp/          shared: attention kernels + feature maps, gate controller, placement helpers
l1/          Level 1: synthetic MQAR, small models trained from scratch or converted
l2/          Level 2: converting a pretrained model (Qwen2.5-0.5B) LoLCATs-style
slurm/       SLURM array scripts (A100), chained by dependencies
tests/       CPU smoke tests (run before using the cluster)
```

## Setup on NYU HPC

```bash
# on a login node, in /scratch/$USER
git clone <this repo> hybrid-placement   # or rsync it from your laptop
cd hybrid-placement
# create an env (conda on scratch, or a Singularity overlay; see slurm/env.sh)
pip install -r requirements.txt
# edit slurm/env.sh: account (or export SBATCH_ACCOUNT=...), env activation, cache paths
bash tests/smoke_l1.sh && python tests/smoke_l2.py      # quick CPU checks
python -m l2.run prefetch                                # download Qwen2.5-0.5B + Alpaca, cache tokens
```

## Level 1: synthetic (MQAR), 8 layers × 8 heads = 64 heads

Run in this order. Each step's results are in `runs/l1/...`, and logs are in `logs/`.

1. **Calibrate difficulty** (6 runs). Make sure all-linear clearly fails while all-softmax succeeds:
   ```bash
   python -m l1.make_jobs && slurm/submit.sh jobs/l1_calib.txt 3
   ```
   Check `runs/l1/calib/kv*/*/results.json` and pick the `num_kv` and learning rate where
   softmax is above 0.95 and linear is below 0.5. MQAR is learned in a sudden jump after a
   plateau, and the jump depends on the learning rate: in a CPU test, softmax went from 0.27 to
   1.00 around step 5k at lr 1e-3 but never left 0.27 at lr 3e-3. If softmax hasn't learned,
   raise `--steps` before concluding anything.
2. **Tune the gates** (18 runs, budget 4, seed 0): gate learning rate × penalty weight for
   variants A and B.
   ```bash
   slurm/submit.sh jobs/l1_tune.txt 3
   python -m l1.analyze --root runs/l1     # look at the tune rows + log.txt E[open] curves
   ```
   Pick the setting where E[open] reaches the budget about halfway through training and accuracy
   after rounding is highest.
3. **Main pipeline** (about 310 runs, chained automatically):
   ```bash
   COMMON="--num_kv 64 --seq_len 512 --task mqar --gate_lr 3e-3 --lam 1" PER_GPU=3 slurm/submit_l1.sh
   python -m l1.analyze --root runs/l1     # when all jobs finish
   ```

| Stage | What runs | Count (5 seeds) |
|---|---|---|
| s0 | teachers (all-softmax) and all-linear, from scratch | 10 |
| s1 | evenly spaced and random placements, from scratch, B=4, 8 | 20 |
| s2 | learned gates from scratch: A (gates from step 0), B (softmax warm-up + transfer), nested | 25 |
| s3a | converted base: teacher + feature maps trained to imitate each softmax head | 5 |
| s3b | selection on the base: random, evenly, head_sens, retrieval, kl_layer, postnas, hc_head, nested_conv | 65 |
| s3c | every placement **fine-tuned from the base with KL** (convert) and **retrained from scratch** (retrain = variant C) | 185 |

Outputs of `l1.analyze` (in `runs/l1/analysis/`):
- `summary.md`: per group, method and budget, the median accuracy, **success rate** (accuracy ≥ 0.9), accuracy at 2× length, KL to teacher, and accuracy before rounding
- `overlap.md`: placement consistency across seeds, and agreement with hc_head
- `heatmap_*.png`: which heads each method picks

Rough compute: a 20k-step run is about 10–25 min on an A100. With 3 runs per GPU, the whole
pipeline is about 30–60 GPU-hours.

## Level 2: converting Qwen2.5-0.5B (24 layers × 14 heads = 336 heads)

Follows LoLCATs: (1) attention transfer, i.e. train feature maps so linear heads imitate softmax
heads; (2) LoRA fine-tuning with KL to the original model on Alpaca. The teacher is the same
network with LoRA off and all gates at 1, which matches the original model exactly (tested).

```bash
slurm/submit_l2.sh --seeds 3 --budgets 28,56     # 28 / 56 heads = 2 / 4 layers' worth
python -m l2.analyze --root runs/l2
```

| Stage | What runs |
|---|---|
| l2_a | converted base per seed (attention transfer, 1000 steps) |
| l2_b | selection: random, evenly, head_sens, retrieval (passkey), kl_layer, postnas, hc_head (gated), nested (gated) |
| l2_c | LoRA + feature-map fine-tune of every placement (2000 steps × 8k tokens = 16M tokens) |
| l2_d | evaluation: val KL, passkey retrieval at 1k/2k/4k, lm-eval (PIQA, ARC-e/c, HellaSwag, WinoGrande, MMLU 5-shot, SWDE/FDA/SQuAD-completion) |

Check the recall task names against your lm-eval version (`lm_eval --tasks list`). If a group
fails, its error is recorded in the eval JSON and the rest still runs.

## Things to know

- **Linear attention is computed in parallel form** (masked φ(q)φ(k)ᵀ), which is equivalent to
  the recurrence. This measures placement *quality*, not speed.
- **Gate penalty:** `relu(E[open] − B) / (L·H)`. It pushes gates closed only while more than B
  are expected open, and the task loss decides which ones resist. After training, the top-B
  gates are kept (rounding), and accuracy is reported before and after rounding.
- **No test leakage:** selection methods score on a separate SELECT set. Training curves use a
  third set, and the TEST set is fixed across all runs.
- **Baselines are re-implemented in the spirit of the papers**, not official code: ConSA
  (hc_head), KL-guided layer selection, PostNAS (supernet with frozen MLPs, then a subset
  search), retrieval heads, ablation (head_sens).
- **GQA (Level 2):** Qwen2.5 shares one KV head across 7 query heads. A head-level placement
  only shrinks the KV cache when a whole group is linear. Layer-level placements always do.
- **Seeds and success rate:** at small budgets, results tend to be all-or-nothing, so compare
  success rates and medians, not means.
