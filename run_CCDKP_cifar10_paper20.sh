#!/usr/bin/env bash
# CIFAR-10: 4 paper Table-1 alpha levels x 5 predeclared seeds, 2 comparison arms.
# Compares: matched FedBEns Kronecker vs CCDKP Kronecker-anchored pair reconstruction.
# Data-free-at-server paired protocol. The paper did not disclose numeric seeds.
set -euo pipefail
cd "$(dirname "$0")"
for name in main_CCDKP_v03b.py main_CCDKP_v04.py make_pair_packet_only.py run_CCDKP_kron_sweep.py; do
  [[ -s "$name" ]] || { echo "ERROR missing $PWD/$name" >&2; exit 2; }
done
DEVICE="${DEVICE:-cuda}"
PARTITION_SEED="${PARTITION_SEED:-3}"
EVAL_BS="${EVAL_BS:-128}"
SEEDS=( ${SEEDS:-42 123 2026 1000 2025} )
ALPHAS=( ${ALPHAS:-0.05 0.1 0.2 0.4} )
ROOT="$PWD/results_CCDKP_paper20"
OLD="$PWD/results_CCDKP_fair50"
mkdir -p "$ROOT"

for alpha in "${ALPHAS[@]}"; do
  for seed in "${SEEDS[@]}"; do
    tag="cifar10_a${alpha}_s${seed}_p${PARTITION_SEED}"
    if [[ "$alpha" == "0.1" && "$seed" == "42" && "$PARTITION_SEED" == "3" \
       && -s "$OLD/v03b/$tag/posterior_cache.pt" \
       && -s "$OLD/v04b/$tag/pair_packet.json" ]]; then
      runroot="$OLD"   # Reuse the already-validated seed-42, alpha-0.1 run.
      echo "[REUSE ORIGINAL FAIR50] $tag"
    else
      runroot="$ROOT"
    fi
    a="$runroot/v03b/$tag"
    b="$runroot/v04b/$tag"
    k="$runroot/kron_refit/$tag"
    cache="$a/posterior_cache.pt"
    packet="$b/pair_packet.json"
    mkdir -p "$a" "$b" "$k"
    echo "=============================================================="
    echo "RUN alpha=$alpha seed=$seed partition_seed=$PARTITION_SEED"
    echo "=============================================================="

    if [[ ! -s "$cache" ]]; then
      echo "[STEP 1/3] Train 25 local experts and create V03B cache"
      python -u main_CCDKP_v03b.py \
        --dataset CIFAR10 --model CNN --num_clients 5 --num_rounds 1 \
        --seed "$seed" --partition-seed "$PARTITION_SEED" --alpha "$alpha" \
        --n_mixtures 5 --local_ens 1 --local_epochs 50 \
        --temperature 0.1 --weights False --val_at_server False \
        --device "$DEVICE" --bs 64 --eval-bs "$EVAL_BS" \
        --posterior-steps 300 --posterior-lr 0.001 --prior-var 0.1 \
        --preserve-strength 0.5 --delta-clip 2.0 --support-tau 20 \
        --cal-fraction 0.10 --cal-min-class 20 --cal-min-positive 2 \
        --cal-seed 1729 --arms fedbens support \
        --cache "$cache" --output "$a" 2>&1 | tee "$a/train.log"
    else
      echo "[SKIP V03B] existing $cache"
    fi

    if [[ ! -s "$packet" ]]; then
      echo "[STEP 2/3] Generate local holdout pair packet (no intermediate test evaluation)"
      python -u make_pair_packet_only.py \
        --dataset CIFAR10 --model CNN --num_clients 5 --num_rounds 1 \
        --seed "$seed" --partition-seed "$PARTITION_SEED" --alpha "$alpha" \
        --n_mixtures 5 --local_ens 1 --local_epochs 50 \
        --temperature 0.1 --weights False --val_at_server False \
        --device "$DEVICE" --eval-bs "$EVAL_BS" \
        --posterior-steps 300 --posterior-lr 0.001 --prior-var 0.1 \
        --preserve-strength 0.5 --delta-clip 2.0 --support-tau 20 \
        --cal-fraction 0.10 --cal-min-class 20 --cal-min-positive 2 \
        --cal-seed 1729 --pair-min-positive 20 --pair-tau 20 \
        --expert-budget 5 --pair-strength 0.35 --pair-anchor 1.0 \
        --pair-edge-scale 1.0 \
        --cache "$cache" --pair-packet "$packet" --output "$b" \
        2>&1 | tee "$b/pair.log"
    else
      echo "[SKIP V04B] existing $packet"
    fi

    if [[ -s "$k/metrics.csv" ]]; then
      echo "[SKIP KRON] existing $k/metrics.csv"
      continue
    fi
    if [[ -s "$k/kron_mode_vectors.pt" ]]; then
      extra=(--eval-only)
      echo "[STEP 3/3] Reuse saved Kronecker modes; compare two arms"
    else
      extra=()
      echo "[STEP 3/3] Refit Kronecker factors, optimize modes, compare two arms"
    fi
    python -u run_CCDKP_kron_sweep.py \
      --cache "$cache" --pair-packet "$packet" --output "$k" \
      --alpha "$alpha" --seed "$seed" --partition-seed "$PARTITION_SEED" \
      --steps 300 --eval-bs "$EVAL_BS" --device "$DEVICE" "${extra[@]}" \
      2>&1 | tee "$k/run.log"
  done
done
python summarize_CCDKP_paper20.py --root "$ROOT" --old "$OLD" \
  --partition-seed "$PARTITION_SEED" --seeds "${SEEDS[@]}" --alphas "${ALPHAS[@]}"
echo "[FINISHED] Aggregates in $ROOT"
