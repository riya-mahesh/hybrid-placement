#!/usr/bin/env bash
# Tiny end-to-end run of every Level-1 code path (CPU, ~2-4 min). Run from the repo root.
set -euo pipefail
R=${1:-/tmp/hp_smoke_l1}
rm -rf "$R"
C="--vocab 256 --d_model 32 --n_layers 2 --n_heads 4 --num_kv 8 --seq_len 64 --batch 16 --eval_every 10 --n_test 64 --n_monitor 32 --eval_bs 16 --device cpu"
S="--num_kv 8 --seq_len 64 --n_select 32 --bs 16 --device cpu --postnas_steps 20"
T="${PY:-python} -m l1.train"
$T --out $R/s0/teacher/seed0 --stage s0 --method all_softmax --placement all_softmax --steps 40 --save_ckpt $C
$T --out $R/s0/all_linear/seed0 --stage s0 --method all_linear --placement all_linear --steps 20 $C
$T --out $R/s0/all_linear_mix/seed0 --stage s0 --method all_linear_mix --placement all_linear --steps 20 --task mix $C
$T --out $R/s1/evenly/B2/seed0 --stage s1 --method evenly --placement evenly --budget 2 --steps 20 $C
$T --out $R/s2/gatedA/B2/seed0 --stage s2 --method gatedA --placement gated --budget 2 --steps 30 --post_round_steps 10 $C
$T --out $R/s2/gatedB/B2/seed0 --stage s2 --method gatedB --placement gated --budget 2 --steps 30 --warmup_frac 0.3 --aux_transfer 1 $C
$T --out $R/s2/nested/seed0 --stage s2 --method nested --placement gated --gate_mode nested --budgets 2,4 --budget 4 --steps 30 $C
$T --out $R/s2/gated_layer/B4/seed0 --stage s2 --method gated_layer --placement gated --granularity layer --budget 4 --steps 20 $C
$T --out $R/s3/base/seed0 --stage s3a --method base --setting convert --init_from $R/s0/teacher/seed0/model.pt --placement all_softmax --steps 0 --attn_transfer_steps 20 --save_ckpt $C
B=$R/s3/base/seed0/model.pt
for m in random evenly head_sens retrieval; do
  ${PY:-python} -m l1.select --base $B --method $m --budget 2 --out $R/s3/masks/${m}_B2_seed0.json $S
done
for m in kl_layer postnas; do
  ${PY:-python} -m l1.select --base $B --method $m --budget 4 --out $R/s3/masks/${m}_B4_seed0.json $S
done
$T --out $R/s3/gated/hc_head/B2/seed0 --stage s3b --method hc_head --setting convert --init_from $B --teacher $B --placement gated --budget 2 --steps 20 $C
for m in head_sens hc_head; do
  P=$R/s3/masks/${m}_B2_seed0.json; [ $m = hc_head ] && P=$R/s3/gated/hc_head/B2/seed0/mask.json
  $T --out $R/s3/convert/$m/B2/seed0 --stage s3c --method $m --setting convert --init_from $B --teacher $B --placement file:$P --steps 20 $C
  $T --out $R/s3/retrain/$m/B2/seed0 --stage s3c --method $m --setting retrain --placement file:$P --steps 20 $C
done
$T --out $R/s3/convert/kl_layer/B4/seed0 --stage s3c --method kl_layer --setting convert --init_from $B --teacher $B --placement file:$R/s3/masks/kl_layer_B4_seed0.json --steps 20 $C
${PY:-python} -m l1.analyze --root $R
${PY:-python} -m l1.make_jobs --root runs/l1 --jobs_dir $R/jobs
echo "SMOKE L1 OK"
