#!/usr/bin/env python3
"""Paired Kronecker curvature refit from CCDKP v03b diagonal trained expert means.

This is a controlled curvature-refit experiment, NOT an exact reproduction of
FedBEns original full-data/with-server-validation setting. No local SGD reruns.
Data/holdout, expert weights, pair evidence, training seed are frozen.
Kron modes are fitted without any server validation samples.
Do not use the test labels to tune options.
"""
from __future__ import annotations
import argparse
import csv
import hashlib
import json
import math
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from main_CCDKP_v03b import seed_everything, test_only_dataset
from algs.ccdkp import CCDKPPredictor, restore_model, expert_summary_from_jsonable
from algs.ccdkp_calibration import stratified_local_holdout
from algs.ccdkp_factorial import make_factorial_plan
from algs.ccdkp_pairwise import PairEvidence, PairwiseReconstructor
from algs.ultils_mixtures_kron import MixtureModel_kron_nb
from models import get_model


def fingerprint(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for block in iter(lambda: f.read(4 * 1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def read_and_verify(cache_path, packet_path, expected_alpha, expected_seed, expected_partition_seed):
    cache = torch.load(cache_path, map_location='cpu', weights_only=True)
    if cache.get('schema_version') != 3:
        raise ValueError('Expected CCDKP v03b schema 3 cache')
    cfg = cache['configuration']
    required = {
        'dataset': 'CIFAR100', 'model': 'CNN', 'num_clients': 5,
        'n_mixtures': 5, 'local_ens': 1, 'alpha': expected_alpha,
        'seed': expected_seed, 'partition_seed': expected_partition_seed, 'local_epochs': 50,
        'temperature': 0.1, 'prior_var': 0.1,
        'cal_fraction': 0.1, 'cal_seed': 1729,
        'cal_min_class': 20, 'cal_min_positive': 2,
        'val_at_server': False, 'weights': False,
    }
    for key, wanted in required.items():
        got = cfg.get(key)
        if isinstance(wanted, float):
            ok = isinstance(got, (int, float)) and math.isclose(got, wanted, abs_tol=1e-10, rel_tol=1e-9)
        else:
            ok = got == wanted
        if not ok:
            raise ValueError(f'Incompatible cache {key}={got!r}, required {wanted!r}')
    if len(cache['flat_vectors']) != 25 or len(cache['mode_vectors']) != 5 or len(cache['flat_precision']) != 25:
        raise ValueError('Expected 25 expert vectors, 25 diag precisions, 5 existing diag modes')
    packet = json.loads(packet_path.read_text(encoding='utf-8'))
    sha = fingerprint(cache_path)
    if (packet.get('v') != 4 or packet.get('cache_sha256') != sha
        or packet.get('min_positive') != 5 or packet.get('tau') != 20):
        raise ValueError('Pair packet is not matched to the exact v03b cache')
    evidences = [PairEvidence.from_dict(x) for x in packet['evidence']]
    if len(evidences) != 25:
        raise ValueError('Expected 25 local pair evidence packets')
    for idx, e in enumerate(evidences):
        if (e.client_id, e.component_id) != (idx // 5, idx % 5):
            raise ValueError(f'Incorrect expert ordering in pair packet at {idx}')
    return cache, cfg, sha, evidences


def checked_client_train_sets(cfg, cache):
    # The actual train split is reconstructed CLIENT-SIDE using the existing seed.
    # Validation/test data are deliberately excluded from curvature estimation.
    from data import get_dataset
    seed_everything(cfg['partition_seed'])
    client_sets, unused_global_train, unused_test, _ = get_dataset(
        cfg['dataset'], cfg['num_clients'], 100, cfg['alpha'], True)
    del unused_global_train, unused_test
    train_sets = []
    for k, data in enumerate(client_sets):
        train_ds, cal_ds = stratified_local_holdout(
            data, cfg['cal_fraction'], seed=cfg['cal_seed'] + 10007 * k,
            min_class_size=cfg['cal_min_class'],
            min_cal_positive=cfg['cal_min_positive'])
        train_counts = torch.bincount(
            torch.as_tensor([int(y) for _, y in train_ds]), minlength=100).tolist()
        cal_counts = torch.bincount(
            torch.as_tensor([int(y) for _, y in cal_ds]), minlength=100).tolist()
        expected_train = [int(v) for v in cache['summaries'][k * 5]['counts']]
        expected_cal = [int(v) for v in cache['calibration_evidence'][k * 5]['positive']]
        if train_counts != expected_train or cal_counts != expected_cal:
            raise RuntimeError('Client split mismatch: refusing to refit on nonidentical data')
        train_sets.append(train_ds)
        print(f'[DATA] client {k}: fit_train={len(train_ds)} independent_cal_excluded={len(cal_ds)}', flush=True)
    return train_sets


def fit_and_aggregate(cache, cfg, train_sets, device, out, steps, source_sha):
    # Original FedBEns Kronecker implementation uses hessian_structure="kron",
    # prior_precision=1/cov, temperature=T, and la.fit(local_train_loader).
    from laplace import Laplace
    template = get_model('CNN', 100, bias=False, use_pretrained=False).to(device)
    experts = []
    las = []
    try:
        for k, train_ds in enumerate(train_sets):
            loader = DataLoader(train_ds, batch_size=64, shuffle=False)
            for j in range(5):
                idx = k * 5 + j
                net = restore_model(template, cache['flat_vectors'][idx], device)
                net.eval()
                la = Laplace(net, 'classification', subset_of_weights='all',
                             hessian_structure='kron', prior_mean=0,
                             prior_precision=1.0 / cfg['prior_var'],
                             temperature=cfg['temperature'])
                print(f'[KRON-FIT] expert {idx + 1}/25 client={k} component={j} start', flush=True)
                la.fit(loader)
                # Check that re-fitting did not touch saved/local posterior means.
                with torch.no_grad():
                    got = torch.nn.utils.parameters_to_vector(net.parameters()).detach().cpu()
                    expected = cache['flat_vectors'][idx].detach().cpu()
                    if not torch.equal(got, expected):
                        raise RuntimeError('Laplace fit modified a cached expert mean')
                experts.append(net)
                las.append(la)
                print(f'[KRON-FIT] expert {idx + 1}/25 complete', flush=True)
        print('[KRON] All 25 curvature approximations fitted on ORIGINAL local train subsets', flush=True)
        device_obj = torch.device(device)
        prior_mean = torch.zeros_like(cache['flat_vectors'][0], device=device_obj)
        prior_cov = torch.full_like(prior_mean, cfg['prior_var'])
        weights = torch.full((25,), -math.log(5), device=device_obj)
        means = [v.detach().clone().to(device_obj) for v in cache['flat_vectors']]
        # Unmodified original FedBEns Kronecker posterior density implementation.
        posterior = MixtureModel_kron_nb(
            means, las, experts, device, weights, prior_mean, prior_cov,
            5, 5, False)
        starts = [torch.stack([means[5*k+j] for k in range(5)]).median(dim=0).values
                  for j in range(5)]
        modes = []
        # Explicit data-free optimisation: do NOT call the official optimize(),
        # which accesses dataset_val even when val_at_server=False.
        for mode, start in enumerate(starts):
            x = start.detach().clone().requires_grad_(True)
            optimizer = torch.optim.Adam([x], lr=0.001)
            best_loss = float('inf')
            best_params = x.detach().clone()
            for step in range(steps):
                optimizer.zero_grad(set_to_none=True)
                loss = posterior.negative_log_posterior(x)
                if not bool(torch.isfinite(loss)):
                    raise RuntimeError(f'Nonfinite Kron objective at mode={mode}, step={step}')
                value = float(loss.detach())
                loss.backward()
                torch.nn.utils.clip_grad_norm_([x], max_norm=1.0)
                optimizer.step()
                # Match the original no-validation Kronecker checkpoint convention:
                # keep the post-update vector at the best pre-update objective.
                if value < best_loss:
                    best_loss = value
                    best_params = x.detach().clone()
                if step in (0, steps - 1) or (step + 1) % 50 == 0:
                    print(f'[KRON-OPT] mode={mode} step={step+1}/{steps} objective={value:.3f}', flush=True)
            modes.append(best_params.detach().cpu())
            print(f'[KRON-MODE] {mode} best_objective={best_loss:.3f}', flush=True)
        result_path = out / 'kron_mode_vectors.pt'
        torch.save({'source_cache_sha256': source_sha,
                    'steps': steps, 'learning_rate': 0.001,
                    'curvature': 'kron', 'no_server_validation': True,
                    'mode_vectors': modes}, result_path)
        print(f'[SAVED] {result_path}', flush=True)
        return modes
    finally:
        # fit state is intentionally not kept on disk: it may contain per-client internals.
        del las, experts


def evaluate_kron(cache, cfg, modes, evidences, device, out, bs, source_sha):
    """Evaluate exactly two reported arms, never select parameters on test data."""
    from torch.utils.data import DataLoader
    template = get_model('CNN', 100, bias=False, use_pretrained=False).to(device)
    baseline = [restore_model(template, v, device) for v in modes]
    local = [restore_model(template, v, device) for v in cache['flat_vectors']]
    summaries = [expert_summary_from_jsonable(s) for s in cache['summaries']]
    predictor = CCDKPPredictor(
        baseline, local, cache['flat_precision'], summaries,
        num_classes=100, preserve_strength=cfg['preserve_strength'],
        delta_clip=cfg['delta_clip'], support_tau=cfg['support_tau'])
    plan = make_factorial_plan(evidences, 100, budget=5)
    solver = PairwiseReconstructor(
        100, plan.weights['all_reliability_weighted'],
        reference_strength=1.0, pair_strength=0.35,
        correction_clip=cfg['delta_clip'], edge_scale=1.0)
    # Equivalent vectorised pairwise calculation; avoids 4,950 tiny CUDA calls / batch.
    pair_i, pair_j = zip(*solver.pairs)
    pair_i = torch.as_tensor(pair_i, device=device, dtype=torch.long)
    pair_j = torch.as_tensor(pair_j, device=device, dtype=torch.long)
    pair_w = solver.weights.to(device)
    pair_op = solver.operator.to(device)
    def fast_pair_probs(ref, logits):
        margin = (logits[:, :, pair_i] - logits[:, :, pair_j]
                  - (ref[:, pair_i] - ref[:, pair_j])[None, :, :])
        margin = margin.clamp(-solver.correction_clip, solver.correction_clip)
        edge_delta = (pair_w[:, None, :] * margin).sum(0)
        return (ref + solver.pair_strength * (edge_delta @ pair_op.T)).softmax(-1)
    test_set = test_only_dataset('CIFAR100')
    totals = {key: {'correct': 0, 'nll_sum': 0.0, 'n': 0}
              for key in ('fedbens_kron', 'support_kron', 'ccdkp')}
    n_both = n_better = n_worse = pair_new_correct = pair_new_wrong = 0
    with torch.no_grad():
        for x, y in DataLoader(test_set, batch_size=bs, shuffle=False):
            y = y.cpu().long()
            core = predictor.probabilities(x, arms=('fedbens', 'support'))
            anchor = core['support'].clamp_min(1e-12).log()
            xdev = x.to(predictor.device)
            expert_logits = torch.stack([model(xdev).detach()
                                         for model in predictor.experts])
            probs = {
                'fedbens_kron': core['fedbens'],
                'support_kron': core['support'],
                'ccdkp': fast_pair_probs(anchor, expert_logits),
            }
            masks = {}
            for key, pr in probs.items():
                pr = pr.detach().cpu().clamp_min(1e-12)
                good = pr.argmax(dim=1) == y
                masks[key] = good
                totals[key]['correct'] += int(good.sum())
                totals[key]['nll_sum'] += float(-pr.log().gather(1, y[:,None]).sum())
                totals[key]['n'] += len(y)
            a, b = masks['fedbens_kron'], masks['ccdkp']
            n_both += int((a & b).sum())
            n_better += int((~a & b).sum())
            n_worse += int((a & ~b).sum())
            sp, cp = masks['support_kron'], masks['ccdkp']
            pair_new_correct += int((~sp & cp).sum())
            pair_new_wrong += int((sp & ~cp).sum())
    metrics = {key: {'accuracy': 100*r['correct']/r['n'],
                     'nll': r['nll_sum']/r['n'], 'num_samples': r['n']}
               for key, r in totals.items()}
    gain = metrics['ccdkp']['accuracy'] - metrics['fedbens_kron']['accuracy']
    for key, r in metrics.items():
        print(f'[FINAL] {key:16} Acc={r["accuracy"]:.3f}% '
              f'NLL={r["nll"]:.4f}', flush=True)
    print(f'[FINAL] CCDKP_gain_vs_Kron={gain:+.3f}pp '
          f'CCDKP_new_correct={n_better} CCDKP_new_wrong={n_worse}', flush=True)
    print(f'[PAIR-GAIN] CCDKP_vs_Support={metrics["ccdkp"]["accuracy"]-metrics["support_kron"]["accuracy"]:+.3f}pp, new_correct={pair_new_correct}, new_wrong={pair_new_wrong}', flush=True)
    with (out/'metrics.csv').open('w', newline='', encoding='utf8') as f:
        w = csv.writer(f)
        w.writerow(['arm', 'accuracy', 'nll', 'num_samples', 'gain_vs_fedbens_kron_pp', 'gain_vs_support_kron_pp'])
        for key, r in metrics.items():
            w.writerow([key, r['accuracy'], r['nll'], r['num_samples'],
                        r['accuracy']-metrics['fedbens_kron']['accuracy'],
                        r['accuracy']-metrics['support_kron']['accuracy']])
    (out/'summary.json').write_text(json.dumps({
        'metrics': metrics,
        'gain_vs_fedbens_kron_pp': gain,
        'ccdkp_new_correct': n_better,
        'ccdkp_new_wrong': n_worse,
        'pair_new_correct': pair_new_correct, 'pair_new_wrong': pair_new_wrong,
        'pair_gain_vs_support_pp': metrics['ccdkp']['accuracy']-metrics['support_kron']['accuracy'],
        'cache_sha256': source_sha,
        'alpha': cfg['alpha'], 'seed': cfg['seed'],
        'partition_seed': cfg['partition_seed'],
        'setting': 'CIFAR100_same_local_experts_kron_refit_no_server_validation',
        'comparison': ['fedbens_kron', 'support_kron', 'ccdkp'],
        'note': ('CIFAR100 100 classes; pair min positive=5 (predeclared). Client calibration held out before local training. '
                 'Kronecker curvatures refitted on local training subsets. '
                 'CCDKP uses local class-pair calibration packet; '
                 'local class-support precision uses diagonal cache. '
                 'Not the official with-server-validation paper protocol.')
    }, indent=2), encoding='utf8')
    print('[DONE] Two-arm Kronecker paired results:', out, flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--cache', type=Path, required=True)
    p.add_argument('--alpha', type=float, required=True)
    p.add_argument('--seed', type=int, required=True)
    p.add_argument('--partition-seed', type=int, default=3)
    p.add_argument('--pair-packet', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--device', default='cuda')
    p.add_argument('--eval-bs', type=int, default=128)
    p.add_argument('--steps', type=int, default=300)
    p.add_argument('--eval-only', action='store_true', help='Evaluate already-computed Kronecker modes')
    args = p.parse_args()
    if args.steps < 1 or args.eval_bs < 1:
        p.error('steps/eval-bs must be positive')
    args.output.mkdir(parents=True, exist_ok=True)
    cache, cfg, sha, evidence = read_and_verify(args.cache, args.pair_packet, args.alpha, args.seed, args.partition_seed)
    mode_path = args.output / 'kron_mode_vectors.pt'
    if args.eval_only:
        state = torch.load(mode_path, map_location='cpu', weights_only=True)
        if (state.get('source_cache_sha256') != sha or state.get('curvature') != 'kron'
            or state.get('steps') != args.steps):
            raise RuntimeError('Kron mode provenance/config mismatch')
        modes = state['mode_vectors']
        print('[REUSE] existing Kron modes; no refit or optimisation', flush=True)
    else:
        if mode_path.exists():
            raise RuntimeError('Existing Kron mode output found. Use --eval-only or a new --output.')
        train_sets = checked_client_train_sets(cfg, cache)
        modes = fit_and_aggregate(cache, cfg, train_sets, args.device, args.output, args.steps, sha)
        del train_sets
    evaluate_kron(cache, cfg, modes, evidence, args.device, args.output, args.eval_bs, sha)
