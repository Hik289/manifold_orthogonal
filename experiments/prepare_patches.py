"""Natural-image patches for density estimation (as in Zoran & Weiss, 2011): random 8x8 grayscale patches of the
CIFAR-10 images, uniformly dequantized, scaled to [0,1], with the patch mean (DC component) removed.
The 63-dimensional DC-free coordinates use a fixed orthonormal (Helmert) basis.
usage: python experiments/prepare_patches.py <cifar-10-batches-py dir> data/patches/cifar8.npz
(experiments/prepare_data.py calls it after downloading CIFAR-10)"""
import os, pickle, sys
import numpy as np


def load_batches(root, names):
    X = []
    for n in names:
        with open(os.path.join(root, n), 'rb') as f:
            d = pickle.load(f, encoding='latin1')
        X.append(d['data'].reshape(-1, 3, 32, 32).astype(np.float64))
    X = np.concatenate(X)
    return 0.299 * X[:, 0] + 0.587 * X[:, 1] + 0.114 * X[:, 2]


def helmert(n):
    H = np.zeros((n - 1, n))
    for k in range(1, n):
        H[k - 1, :k] = 1.0
        H[k - 1, k] = -k
        H[k - 1] /= np.sqrt(k * (k + 1))
    return H  # rows orthonormal, orthogonal to the constant vector


def patches(imgs, n, rng, p=8):
    idx = rng.randint(0, len(imgs), n)
    r = rng.randint(0, 32 - p + 1, n)
    c = rng.randint(0, 32 - p + 1, n)
    P = np.stack([imgs[i, a:a + p, b:b + p] for i, a, b in zip(idx, r, c)]).reshape(n, -1)
    P = (P + rng.rand(*P.shape)) / 256.0
    return P


if __name__ == '__main__':
    root, out = sys.argv[1], sys.argv[2]
    rng = np.random.RandomState(0)
    tr = load_batches(root, [f'data_batch_{i}' for i in range(1, 6)])
    te = load_batches(root, ['test_batch'])
    H = helmert(64)
    Ptr = patches(tr, 40000, rng) @ H.T
    Pte = patches(te, 10000, rng) @ H.T
    os.makedirs(os.path.dirname(out), exist_ok=True)
    np.savez_compressed(out, Xtr=Ptr.astype(np.float32), Xte=Pte.astype(np.float32))
    ev = np.sort(np.linalg.eigvalsh(np.cov(Ptr.T)))[::-1]
    print('saved', Ptr.shape, Pte.shape, 'eig ratio %.1e' % (ev[0] / ev[-1]))
