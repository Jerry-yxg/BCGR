# BCGR | Bayesian Class-pair Graph Reconstruction

BCGR is a one-shot federated learning method for classification under label skew. A client may have enough examples to distinguish some classes but little evidence for others. BCGR uses local calibration data to identify which class pairs each expert can distinguish in both directions. A graph Laplacian system then turns the experts’ pairwise corrections into one set of class scores per input.

This guide covers two CIFAR-10 experiments. **Start with the 10-client run** to reproduce the full method, including client-posterior-guided checkpoint selection. Some filenames and result keys retain the earlier project name `CCDKP`.

## Reference results

Test accuracy (%) is reported as the mean ± sample standard deviation over five training seeds. Each row uses the same local experts, data split and global checkpoints across its prediction methods.

| Clients | Dirichlet α | Checkpoint selection | FedBEns-Kron reference | Class support | BCGR |
| ---: | ---: | --- | ---: | ---: | ---: |
| 10 | 0.30 | Client-Score | 60.59 ± 0.64 | 67.38 ± 0.42 | **69.83 ± 0.36** |
| 5 | 0.05 | Global posterior objective | 47.82 ± 1.86 | — | **63.98 ± 1.13** |

For 10 clients, BCGR improves accuracy by **9.24 percentage points** over the matched Bayesian reference. Of that gain, **2.45 percentage points** come from adding graph reconstruction to class support. Both comparisons hold checkpoint selection fixed. The 5-client runner reports only the reference and BCGR.

## How BCGR works

1. **Local training and calibration.** Each client reserves about 10% of each eligible class before training five CNN experts. Classes with fewer than 20 examples stay entirely in training. The client records class counts and tests both directions of each class pair on held-out examples.
2. **Bayesian reference.** The simulation fits Kronecker-factored Laplace approximations on the local training splits and searches for five global posterior modes. With Client-Score, each trajectory retains the checkpoint that minimizes the sum of negative log client mixture densities. The five selected models provide the reference prediction.
3. **Class support and graph reconstruction.** Training counts determine how much each expert can adjust the reference for a given class. An expert contributes to a class pair only if both classes have at least 20 calibration examples and both directional comparisons pass the reliability check. BCGR weights contributions separately for each pair and reconciles them through a regularized graph Laplacian solve.

The code simulates clients and the server in one process. Training and calibration examples are used only in the simulated client steps. Server aggregation uses a single round of client submissions and requires no public, validation or synthetic samples. Test labels are used only for evaluation.

## Setup

Use Linux, Bash, Git and a CUDA-capable GPU. Start in the repository root containing `requirements.txt` and `One_shot_FL/`. The dependency file pins PyTorch 2.5.1, torchvision 0.20.1 and laplace-torch 0.2.2.2.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
cd One_shot_FL
export CUDA_VISIBLE_DEVICES=0
python - <<'PY'
import torch, torchvision, train_model
from laplace import Laplace
from algs.ultils_mixtures_kron import MixtureModel_kron_nb
assert torch.cuda.is_available(), "CUDA is unavailable"
print(torch.__version__, torchvision.__version__, torch.cuda.get_device_name(0))
PY
```

Torchvision downloads CIFAR-10 to `One_shot_FL/data/cifar10/` on first use. For offline runs, place the extracted `cifar-10-batches-py/` directory there in advance.

## Reproduce a run

Run the blocks below in the same Bash session from `One_shot_FL/`. The function trains the experts, builds the class-pair statistics and runs the appropriate Kronecker evaluation. No pretrained weights or external cache files are required.

```bash
run_bcgr_cifar10() (
  set -euo pipefail
  local k="${1:?Specify 10 or 5}" seed="${2:-42}" alpha runner
  local -a extra=()
  case "$k" in
    10) alpha=0.3
        runner=run_BCGR_clients_kron_client_score.py
        extra=(--dataset CIFAR10 --num-clients 10) ;;
    5)  alpha=0.05
        runner=run_CCDKP_kron_sweep.py ;;
    *)  echo "Choose 10 or 5 clients." >&2; return 2 ;;
  esac

  local dir="runs/cifar10_k${k}_a${alpha}_s${seed}_p3"
  local cache="$dir/local/posterior_cache.pt" packet="$dir/pair_packet.json"
  mkdir -p "$dir/local" "$dir/kron"
  local -a shared=(
    --dataset CIFAR10 --model CNN --num_clients "$k" --num_rounds 1
    --alpha "$alpha" --seed "$seed" --partition-seed 3
    --n_mixtures 5 --local_ens 1 --local_epochs 50
    --temperature 0.1 --prior-var 0.1 --weights False --val_at_server False
    --posterior-steps 300 --posterior-lr 0.001
    --preserve-strength 0.5 --delta-clip 2.0 --support-tau 20
    --cal-fraction 0.10 --cal-min-class 20 --cal-min-positive 2 --cal-seed 1729
    --device cuda:0 --eval-bs 128 --cache "$cache"
  )

  if [[ ! -s "$cache" ]]; then
    python -u main_CCDKP_v03b.py "${shared[@]}" --bs 64 \
      --arms fedbens support --output "$dir/local" 2>&1 | tee "$dir/train.log"
  fi

  python -u make_pair_packet_only.py "${shared[@]}" \
    --pair-min-positive 20 --pair-tau 20 --expert-budget 5 \
    --pair-strength 0.35 --pair-anchor 1.0 --pair-edge-scale 1.0 \
    --pair-packet "$packet" --output "$dir" 2>&1 | tee "$dir/pair.log"

  if [[ -s "$dir/kron/kron_mode_vectors.pt" ]]; then
    extra+=(--eval-only)
  fi
  python -u "$runner" "${extra[@]}" --alpha "$alpha" --seed "$seed" \
    --partition-seed 3 --cache "$cache" --pair-packet "$packet" \
    --steps 300 --eval-bs 128 --device cuda:0 --output "$dir/kron" \
    2>&1 | tee -a "$dir/kron.log"
)
```

### Start with one seed

```bash
run_bcgr_cifar10 10 42
cat runs/cifar10_k10_a0.3_s42_p3/kron/metrics.csv
```

The archived seed-42 run evaluated 10,000 test images. Use these values to check a single run before comparing five-seed averages.

| CSV key | Prediction | Accuracy (%) | NLL |
| --- | --- | ---: | ---: |
| `client_score_kron` | Bayesian reference | 59.53 | 1.1718 |
| `client_score_support` | Reference with class support | 66.77 | 1.0054 |
| `client_score_bcgr` | Full BCGR | **69.56** | **0.9295** |

For the 5-client comparison, run `run_bcgr_cifar10 5 42`. Its reference and BCGR rows are named `fedbens_kron` and `ccdkp`. The archived seed-42 accuracies are 45.92% and 62.97%, respectively.

### Reproduce the five-seed table

The partition seed stays fixed at 3. The loop varies the training seed and reuses any completed modes from the single-seed example.

```bash
(
  set -e
  for k in 10 5; do
    for seed in 42 123 2026 1000 2025; do
      run_bcgr_cifar10 "$k" "$seed"
    done
  done
)
```

Compute the mean and sample standard deviation from the final CSV files.

```bash
python - <<'PY'
import csv
from pathlib import Path
from statistics import mean, stdev

for k, alpha in [(10, "0.3"), (5, "0.05")]:
    keys = ("client_score_kron", "client_score_support", "client_score_bcgr") \
        if k == 10 else ("fedbens_kron", "ccdkp")
    scores = {key: [] for key in keys}
    for seed in [42, 123, 2026, 1000, 2025]:
        path = Path(f"runs/cifar10_k{k}_a{alpha}_s{seed}_p3/kron/metrics.csv")
        with path.open(newline="") as f:
            rows = {r["arm"]: r for r in csv.DictReader(f)}
        for key in keys:
            assert int(rows[key]["num_samples"]) == 10000, path
            scores[key].append(float(rows[key]["accuracy"]))
    for key, values in scores.items():
        print(f"K={k}  {key:22s}  {mean(values):.2f} ± {stdev(values):.2f}%")
PY
```

## Interpreting differences

- **Check the output directory.** Read `kron/metrics.csv` or `kron/summary.json`. The earlier `local/metrics.csv` reports a diagonal Laplace evaluation. The final runner refits Kronecker curvature while keeping the trained expert weights fixed.
- **Check the selection rule.** For 10 clients, `kron/optimization_checkpoints.json` records the selected step for each mode. The 5-client experiment uses the global objective. A run with server validation follows a different protocol from either row above.
- **Keep each run together.** The pair packet is tied to the exact posterior cache. Repeating a command validates the packet and reuses saved modes for evaluation. After changing the split, model or hyperparameters, use a fresh output directory.

## Source guide

All paths below are relative to `One_shot_FL/`.

| Component | Files |
| --- | --- |
| Data, models and training | `data.py`, `models.py`, `train_model.py`, `main_CCDKP_v03b.py` |
| Local holdout and pair statistics | `algs/ccdkp_calibration.py`, `main_CCDKP_v04.py`, `make_pair_packet_only.py` |
| Bayesian prediction and class support | `algs/ccdkp.py`, `algs/utils_mixtures.py`, `algs/ultils_mixtures_kron.py`, `utils/compute_accuracy.py` |
| Pair reliability and graph reconstruction | `algs/ccdkp_pairwise.py`, `algs/ccdkp_factorial.py` |
| 10-client and 5-client experiments | `run_BCGR_clients_kron_client_score.py`, `run_CCDKP_kron_sweep.py` |

## Acknowledgments

This implementation builds on the code for *FedBEns: One-Shot Federated Learning based on Bayesian Ensemble*, which also credits *FedFisher: Leveraging Fisher Information for One-Shot Federated Learning*.
