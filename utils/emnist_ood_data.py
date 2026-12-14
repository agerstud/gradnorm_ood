"""Data for the EMNIST-digits OOD experiments of Oberdiek et al. (arXiv:1805.08440).

In-distribution : EMNIST digits (28x28 gray). The 280,000 digits are pooled and
                  split per seed into 60,000 train / 20,000 validation / 200,000 test.
Out-of-dist.    : EMNIST letters, CIFAR10 (gray, 28x28), SVHN (gray, 28x28) and uniform noise,
                  20,000 images each.

Everything is returned as uint8 tensors [N, 28, 28]; call to_input() to get the
network input. All sets are small, so they are held in memory (no DataLoader).
"""
import numpy as np
import torch
import torch.nn.functional as F
import torchvision as tv

N_TRAIN, N_VAL = 60000, 20000   # the remaining 200,000 digits are the test set
N_OOD = 20000


def _load_emnist(root, split, train):
    ds = tv.datasets.EMNIST(root, split=split, train=train, download=True)
    # raw EMNIST images are transposed relative to MNIST; transpose so they are upright
    return ds.data.transpose(1, 2).contiguous(), ds.targets.clone()


def load_digit_pool(root):
    """All 280,000 EMNIST digits as (images uint8 [N,28,28], labels int64 [N])."""
    xa, ya = _load_emnist(root, 'digits', True)
    xb, yb = _load_emnist(root, 'digits', False)
    return torch.cat([xa, xb]), torch.cat([ya, yb])


def split_indices(n, seed):
    """Train/val/test index split of the digit pool; depends only on the seed."""
    perm = torch.randperm(n, generator=torch.Generator().manual_seed(seed))
    return perm[:N_TRAIN], perm[N_TRAIN:N_TRAIN + N_VAL], perm[N_TRAIN + N_VAL:]


def load_letters(root, n=N_OOD):
    x, _ = _load_emnist(root, 'letters', False)   # 20,800 test letters
    return x[:n]


def load_cifar_gray(root, n=N_OOD, seed=0):
    """CIFAR10 images as gray scale, coarsened to 28x28 (n random images of the 60,000)."""
    d = [tv.datasets.CIFAR10(root, train=t, download=True) for t in (True, False)]
    x = np.concatenate([d[0].data, d[1].data])                       # [60000,32,32,3] uint8
    idx = np.random.RandomState(seed).permutation(len(x))[:n]
    x = torch.from_numpy(x[idx]).float()
    gray = x @ torch.tensor([0.299, 0.587, 0.114])                   # ITU-R 601 luma, like PIL 'L'
    gray = F.interpolate(gray[:, None], size=(28, 28), mode='bilinear',
                         align_corners=False, antialias=True)[:, 0]
    return gray.round().clamp(0, 255).to(torch.uint8)


def load_svhn_gray(root, n=N_OOD, seed=0):
    """SVHN test images (26,032) as gray scale, coarsened to 28x28 (n random images)."""
    ds = tv.datasets.SVHN(root, split='test', download=True)
    x = torch.from_numpy(ds.data).float()                            # [N,3,32,32] (channels first)
    idx = np.random.RandomState(seed).permutation(len(x))[:n]
    gray = torch.einsum('nchw,c->nhw', x[idx], torch.tensor([0.299, 0.587, 0.114]))
    gray = F.interpolate(gray[:, None], size=(28, 28), mode='bilinear',
                         align_corners=False, antialias=True)[:, 0]
    return gray.round().clamp(0, 255).to(torch.uint8)


def make_noise(n=N_OOD, seed=0):
    """Uncorrelated noise, uniformly distributed over the 256 gray levels."""
    g = torch.Generator().manual_seed(seed)
    return torch.randint(0, 256, (n, 28, 28), generator=g, dtype=torch.uint8)


def to_input(x_u8):
    """uint8 [N,28,28] -> float [N,1,28,28] in [-1, 1]."""
    return (x_u8.float().div(255.0) - 0.5).div(0.5).unsqueeze(1)
