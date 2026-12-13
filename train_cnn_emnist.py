"""Train the CNNs of Oberdiek et al. (arXiv:1805.08440) on EMNIST digits.

Each model (seed) gets its own random 60,000 / 20,000 / 200,000 split of the 280,000
digits and its own initialisation, as in the paper (10 CNNs). Training: SGD, batch 256,
momentum 0.9, cross-entropy, L2 1e-3, learning rate 0.1 divided by 10 whenever the
validation accuracy stagnates, down to 0.001.

Writes checkpoints/emnist_cnn/cnn_seed{S}.pth (best validation accuracy).

  python train_cnn_emnist.py                    # 10 models
  python train_cnn_emnist.py --n_models 1       # quick test
"""
import argparse
import os

import torch
import torch.nn as nn

from utils.emnist_ood_data import load_digit_pool, split_indices, to_input
from utils.small_cnn import SmallCNN


@torch.no_grad()
def accuracy(model, x_u8, y, dev, bs=4096):
    model.eval()
    correct = 0
    for i in range(0, len(x_u8), bs):
        pred = model(to_input(x_u8[i:i + bs]).to(dev)).argmax(1).cpu()
        correct += (pred == y[i:i + bs]).sum().item()
    return correct / len(x_u8)


def train_one(seed, x, y, args, dev):
    tr, va, te = split_indices(len(x), seed)
    xtr, ytr = x[tr], y[tr]
    xva, yva = x[va], y[va]

    torch.manual_seed(seed)
    model = SmallCNN(10).to(dev)
    opt = torch.optim.SGD(model.parameters(), lr=args.lr, momentum=0.9, weight_decay=args.wd)
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(
        opt, mode='max', factor=0.1, patience=args.patience, min_lr=args.min_lr)
    crit = nn.CrossEntropyLoss()
    out = os.path.join(args.out_dir, f'cnn_seed{seed}.pth')

    best = -1.0
    for ep in range(args.epochs):
        model.train()
        perm = torch.randperm(len(xtr))
        for i in range(0, len(perm), args.batch):
            b = perm[i:i + args.batch]
            inp, tgt = to_input(xtr[b]).to(dev), ytr[b].to(dev)
            opt.zero_grad()
            crit(model(inp), tgt).backward()
            if args.clip > 0:
                nn.utils.clip_grad_norm_(model.parameters(), args.clip)
            opt.step()
        acc = accuracy(model, xva, yva, dev)
        sched.step(acc)
        print(f'seed {seed} epoch {ep + 1}/{args.epochs} val acc {acc:.4f} '
              f'lr {opt.param_groups[0]["lr"]:g}', flush=True)
        if acc > best:
            best = acc
            torch.save({'model': model.state_dict(), 'seed': seed, 'val_acc': acc}, out)

    model.load_state_dict(torch.load(out)['model'])
    test_acc = accuracy(model, x[te], y[te], dev)
    print(f'seed {seed} DONE best val acc {best:.4f}  test acc ({len(te)} digits) {test_acc:.4f}',
          flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--emnist_root', default='dataset/id_data/EMNIST')
    p.add_argument('--out_dir', default='checkpoints/emnist_cnn')
    p.add_argument('--n_models', type=int, default=10)
    p.add_argument('--first_seed', type=int, default=0)
    p.add_argument('--epochs', type=int, default=40)
    p.add_argument('--batch', type=int, default=256)
    p.add_argument('--lr', type=float, default=0.1)
    p.add_argument('--min_lr', type=float, default=0.001)
    p.add_argument('--wd', type=float, default=1e-3, help='L2 regularisation')
    p.add_argument('--patience', type=int, default=2, help='epochs without val gain before lr/10')
    p.add_argument('--clip', type=float, default=1.0,
                   help='gradient-norm clipping, 0 = off. Without it lr 0.1 + momentum 0.9 diverged in tests.')
    args = p.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    dev = 'cuda' if torch.cuda.is_available() else 'cpu'
    x, y = load_digit_pool(args.emnist_root)
    print(f'{len(x)} EMNIST digits, device {dev}', flush=True)
    for seed in range(args.first_seed, args.first_seed + args.n_models):
        train_one(seed, x, y, args, dev)


if __name__ == '__main__':
    main()
