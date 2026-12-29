#!/usr/bin/env bash
# CIFAR100: same 4 alpha x 5 seeds, 5 clients x 5 experts as verified CIFAR10 paper20.
# 3 paired arms: FedBEns Kron / Support-Kron / BCGR (CCDKP) graph reconstruction.
# Only change in calibration threshold: pair-min-positive 20 -> 5 for 100 classes.
set -euo pipefail
cd "$(dirname "$0")"
for f in main_CCDKP_v03b.py main_CCDKP_v04.py make_pair_packet_only.py run_BCGR_cifar100_kron.py make_pair_packet_cifar100_fast.py summarize_BCGR_cifar100_paper20.py; do
  [[ -s "$f" ]] || { echo "[ERROR] missing $PWD/$f" >&2; exit 2; }
done
DEVICE="${DEVICE:-cuda}"
PARTITION_SEED="${PARTITION_SEED:-3}"
EVAL_BS="${EVAL_BS:-128}"
SEEDS=( ${SEEDS:-42 123 2026 1000 2025} )
ALPHAS=( ${ALPHAS:-0.05 0.1 0.2 0.4} )
ROOT="${ROOT:-$PWD/results_BCGR_cifar100_paper20}"
mkdir -p "$ROOT"
if [[ "$DEVICE" == cuda* ]]; then
  python -c 'import torch; assert torch.cuda.is_available(), "CUDA is unavailable"'
fi
python -c 'from laplace import Laplace; import numpy,torch,torchvision; print("[PREFLIGHT] dependencies OK")'

for alpha in "${ALPHAS[@]}"; do
  for seed in "${SEEDS[@]}"; do
    tag="cifar100_a${alpha}_s${seed}_p${PARTITION_SEED}"
    a="$ROOT/v03b/$tag"
    b="$ROOT/v04b/$tag"
    k="$ROOT/kron_refit/$tag"
    cache="$a/posterior_cache.pt"
    packet="$b/pair_packet.json"
    mkdir -p "$a" "$b" "$k"
    echo '=============================================================='
    echo "RUN CIFAR100 alpha=$alpha seed=$seed partition_seed=$PARTITION_SEED"
    echo '=============================================================='

    if [[ ! -s "$cache" ]]; then
      echo '[STEP 1/3] Train 25 local experts + independent holdout + diagonal cache'
      python -u main_CCDKP_v03b.py \
        --dataset CIFAR100 --model CNN --num_clients 5 --num_rounds 1 \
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
      echo "[SKIP V03B] $cache"
    fi

    if [[ ! -s "$packet" ]]; then
      echo '[STEP 2/3] Generate faster local-only class-pair evidence (100 classes)'
      python -u make_pair_packet_cifar100_fast.py \
        --dataset CIFAR100 --model CNN --num_clients 5 --num_rounds 1 \
        --seed "$seed" --partition-seed "$PARTITION_SEED" --alpha "$alpha" \
        --n_mixtures 5 --local_ens 1 --local_epochs 50 \
        --temperature 0.1 --weights False --val_at_server False \
        --device "$DEVICE" --eval-bs "$EVAL_BS" \
        --posterior-steps 300 --posterior-lr 0.001 --prior-var 0.1 \
        --preserve-strength 0.5 --delta-clip 2.0 --support-tau 20 \
        --cal-fraction 0.10 --cal-min-class 20 --cal-min-positive 2 \
        --cal-seed 1729 --pair-min-positive 5 --pair-tau 20 \
        --expert-budget 5 --pair-strength 0.35 --pair-anchor 1.0 \
        --pair-edge-scale 1.0 \
        --cache "$cache" --pair-packet "$packet" --output "$b" \
        2>&1 | tee "$b/pair.log"
    else
      echo "[SKIP PACKET] $packet"
    fi

    if [[ -s "$k/metrics.csv" ]]; then
      if python - "$k/metrics.csv" <<'PY'
import csv,sys
with open(sys.argv[1], newline='') as f: rows={r['arm'] for r in csv.DictReader(f)}
sys.exit(0 if {'fedbens_kron','support_kron','ccdkp'}.issubset(rows) else 1)
PY
      then
        echo "[SKIP KRON] existing complete three-arm $k/metrics.csv"
        continue
      else
        echo "[ERROR] invalid/incomplete $k/metrics.csv; manual check required" >&2
        exit 2
      fi
    fi
    if [[ -s "$k/kron_mode_vectors.pt" ]]; then
      extra=(--eval-only)
      echo '[STEP 3/3] Reuse existing verified Kron modes; evaluate 3 arms'
    else
      extra=()
      echo '[STEP 3/3] Refit 25 Kron factors + 5 modes (300 steps) + evaluate 3 arms'
    fi
    python -u run_BCGR_cifar100_kron.py \
      --cache "$cache" --pair-packet "$packet" --output "$k" \
      --alpha "$alpha" --seed "$seed" --partition-seed "$PARTITION_SEED" \
      --steps 300 --eval-bs "$EVAL_BS" --device "$DEVICE" "${extra[@]}" \
      2>&1 | tee "$k/run.log"
  done
done
python summarize_BCGR_cifar100_paper20.py --root "$ROOT" --partition-seed "$PARTITION_SEED" --seeds "${SEEDS[@]}" --alphas "${ALPHAS[@]}"
echo "[FINISHED] All output in $ROOT"
