"""OOD detection with the CNNs of train_cnn_emnist.py, using GradNorm (Huang et al.,
"On the Importance of Gradients for Detecting Distributional Shifts in the Wild")
and the MSP / ODIN / Energy baselines.

In-distribution: the 200,000 held-out EMNIST test digits of each model's own split.
Out-of-distribution, selectable with --ood_sets (default: all):
    letters (EMNIST letters), CIFAR10 (gray 28x28), SVHN (gray 28x28), noise (uniform).

Scores are "higher = more in-distribution" for every method (as in test_ood.py), so the
metrics come from utils.test_utils.get_measures (AUROC, AUPR-In, AUPR-Out, FPR95).

  python test_cnn_ood.py                        # all methods, all seeds found in --ckpt_dir
  python test_cnn_ood.py --scores GradNorm --seeds 0 1 2
  python test_cnn_ood.py --ood_sets SVHN letters   # only these OOD sets
"""
import argparse
import glob
import json
import os
import re
import time

import numpy as np
import torch
import torch.nn.functional as F

from utils.emnist_ood_data import (load_digit_pool, split_indices, load_letters,
                                   load_cifar_gray, load_svhn_gray, make_noise, to_input)
from utils.small_cnn import SmallCNN
from utils.test_utils import get_measures

METHODS = ['MSP', 'ODIN', 'Energy', 'GradNorm']
METRICS = ['AUROC', 'AUPR-In', 'AUPR-Out', 'FPR95']
OOD_SETS = ['letters', 'CIFAR10', 'SVHN', 'noise']


@torch.no_grad()
def score_msp(model, x, dev):
    return F.softmax(model(x.to(dev)), dim=1).max(1)[0].cpu().numpy()


@torch.no_grad()
def score_energy(model, x, dev, T):
    return (T * torch.logsumexp(model(x.to(dev)) / T, dim=1)).cpu().numpy()


def score_odin(model, x, dev, T, eps):
    x = x.to(dev).clone().requires_grad_(True)
    out = model(x)
    loss = F.cross_entropy(out / T, out.argmax(1).detach())
    loss.backward()
    grad = (x.grad >= 0).float().sub(0.5).mul(2)        # sign of the gradient in {-1, +1}
    with torch.no_grad():
        out = model(x.detach() - eps * grad) / T
        return F.softmax(out, dim=1).max(1)[0].cpu().numpy()


@torch.no_grad()
def score_gradnorm(model, x, dev, T):
    """L1 norm of the gradient of  sum_c -log softmax(z/T)_c  w.r.t. the weight of the last
    layer (the loss GradNorm uses: KL to a uniform target, up to a constant), per sample.

    For a dense layer z = W h + b the gradient is the outer product dz h^T with
    dz_c = (C * p_c - 1) / T, so its L1 norm is ||dz||_1 * ||h||_1; exact, and batched.
    check_gradnorm() compares this with autograd.
    """
    h = model.features(x.to(dev))
    p = F.softmax(model.fc(h) / T, dim=1)
    dz = (p.shape[1] * p - 1.0) / T
    return (dz.abs().sum(1) * h.abs().sum(1)).cpu().numpy()


def check_gradnorm(model, x, dev, T):
    """Autograd reference (one sample at a time, like test_ood.py with batch 1)."""
    ref = []
    logsoftmax = torch.nn.LogSoftmax(dim=-1)
    for i in range(len(x)):
        model.zero_grad()
        out = model(x[i:i + 1].to(dev)) / T
        loss = torch.mean(torch.sum(-torch.ones_like(out) * logsoftmax(out), dim=-1))
        loss.backward()
        ref.append(model.fc.weight.grad.abs().sum().item())
    fast = score_gradnorm(model, x, dev, T)
    err = np.max(np.abs(fast - np.array(ref)) / np.abs(ref))
    print(f'GradNorm check: max relative difference to autograd {err:.2e} (should be ~1e-6)')
    assert err < 1e-3, 'analytic GradNorm does not match autograd'


def compute_scores(method, model, x_u8, dev, args, bs=2048):
    out = []
    for i in range(0, len(x_u8), bs):
        xb = to_input(x_u8[i:i + bs])
        if method == 'MSP':
            out.append(score_msp(model, xb, dev))
        elif method == 'ODIN':
            out.append(score_odin(model, xb, dev, args.temperature_odin, args.epsilon_odin))
        elif method == 'Energy':
            out.append(score_energy(model, xb, dev, args.temperature_energy))
        else:
            out.append(score_gradnorm(model, xb, dev, args.temperature_gradnorm))
    return np.concatenate(out)


def seeds_in_dir(d):
    return sorted(int(re.search(r'seed(\d+)', f).group(1)) for f in glob.glob(os.path.join(d, 'cnn_seed*.pth')))


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--emnist_root', default='dataset/id_data/EMNIST')
    p.add_argument('--cifar_root', default='dataset/ood_data/CIFAR10')
    p.add_argument('--svhn_root', default='dataset/ood_data/SVHN')
    p.add_argument('--ood_sets', nargs='+', choices=OOD_SETS, default=OOD_SETS,
                   help='OOD sets to test against (only the chosen ones are loaded/downloaded)')
    p.add_argument('--ckpt_dir', default='checkpoints/emnist_cnn')
    p.add_argument('--seeds', type=int, nargs='*', default=None, help='default: every checkpoint found')
    p.add_argument('--scores', nargs='+', choices=METHODS, default=METHODS)
    p.add_argument('--n_id', type=int, default=0, help='limit the ID test set (0 = all 200,000)')
    p.add_argument('--temperature_odin', type=float, default=1000)
    p.add_argument('--epsilon_odin', type=float, default=0.0)
    p.add_argument('--temperature_energy', type=float, default=1)
    p.add_argument('--temperature_gradnorm', type=float, default=1)
    p.add_argument('--out', default='checkpoints/test_log/emnist_cnn_ood.json')
    p.add_argument('--verify', action='store_true', help='check analytic GradNorm against autograd first')
    args = p.parse_args()

    dev = 'cuda' if torch.cuda.is_available() else 'cpu'
    seeds = args.seeds if args.seeds else seeds_in_dir(args.ckpt_dir)
    assert seeds, f'no cnn_seed*.pth in {args.ckpt_dir}; run train_cnn_emnist.py first'

    x, y = load_digit_pool(args.emnist_root)
    loaders = {'letters': lambda: load_letters(args.emnist_root),
               'CIFAR10': lambda: load_cifar_gray(args.cifar_root),
               'SVHN': lambda: load_svhn_gray(args.svhn_root),
               'noise': make_noise}
    ood = {name: loaders[name]() for name in args.ood_sets}
    print({k: len(v) for k, v in ood.items()}, flush=True)

    results = {}          # results[ood][method][metric] -> list over seeds
    for seed in seeds:
        model = SmallCNN(10).to(dev)
        model.load_state_dict(torch.load(os.path.join(args.ckpt_dir, f'cnn_seed{seed}.pth'),
                                         map_location=dev)['model'])
        model.eval()
        te = split_indices(len(x), seed)[2]
        if args.n_id:
            te = te[:args.n_id]
        x_id = x[te]
        if args.verify and seed == seeds[0]:
            check_gradnorm(model, to_input(x_id[:50]), dev, args.temperature_gradnorm)

        t0 = time.time()
        for m in args.scores:
            s_in = compute_scores(m, model, x_id, dev, args)
            for name, x_ood in ood.items():
                s_out = compute_scores(m, model, x_ood, dev, args)
                vals = get_measures(s_in.reshape(-1, 1), s_out.reshape(-1, 1))
                for k, v in zip(METRICS, vals):
                    results.setdefault(name, {}).setdefault(m, {}).setdefault(k, []).append(float(v))
            print(f'seed {seed} {m}: ' + '  '.join(
                f'{n} AUROC {results[n][m]["AUROC"][-1] * 100:.2f}' for n in ood), flush=True)
        print(f'seed {seed} done in {time.time() - t0:.0f}s', flush=True)

    # summary: mean +- standard deviation of the mean over models, in percent
    n = len(seeds)
    print(f'\n===== EMNIST digits (ID) vs OOD, {n} CNN(s), seeds {seeds}; mean (std of mean), % =====')
    for name in ood:
        print(f'\n--- OOD set: {name} ---')
        print(f'{"method":10s}' + ''.join(f'{k:>18s}' for k in METRICS))
        for m in args.scores:
            row = f'{m:10s}'
            for k in METRICS:
                v = np.array(results[name][m][k]) * 100
                sem = v.std(ddof=1) / np.sqrt(n) if n > 1 else float('nan')
                row += f'{v.mean():>11.2f} ({sem:5.2f})'
            print(row)

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, 'w') as f:
        json.dump({'seeds': seeds, 'results': results}, f, indent=1)
    print(f'\nsaved {args.out}')


if __name__ == '__main__':
    main()
