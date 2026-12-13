"""Data sets: tabular data, images projected by PCA, natural-image patches and synthetic Gaussians.
Files are read from $PIVOT_DATA (default: data/ at the root of the repository)."""
import os
import numpy as np
import torch

ROOT = os.environ.get('PIVOT_DATA', os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), 'data'))


def _split(n, seed, n_train, n_val, n_test):
    r = np.random.RandomState(seed)
    p = r.permutation(n)
    n_test = min(n_test, n // 5)
    n_val = min(n_val, n // 5)
    te, va = p[:n_test], p[n_test:n_test + n_val]
    tr = p[n_test + n_val:n_test + n_val + n_train]
    return tr, va, te


def load_tabular(name, n_train=2000, n_val=1000, n_test=2000, seed=0, max_dim=None, density=False, min_eig=1e-4,
                 dequant=0.0):
    """Standardized features.  density=True applies the usual density-estimation clean-up (as for the MAF
    benchmarks): drop features with fewer than 100 distinct values and project out directions whose variance is below
    min_eig times the largest one (exact collinearities).  dequant > 0 also removes repeated rows and adds Gaussian
    noise of that standard deviation to the standardized features: repeated values are point masses, on which the
    likelihood of a Gaussian mixture is unbounded.  The remaining correlations, i.e. the anisotropy, are kept."""
    z = np.load(os.path.join(ROOT, 'tabular', name + '.npz'), allow_pickle=True)
    X, y, kind = z['X'].astype(np.float64), z['y'], str(z['kind'])
    if density:  # MiniBooNE marks missing measurements with -999 (removed as in the MAF benchmark)
        ok = ~(X <= -900).any(1)
        X, y = X[ok], y[ok]
    keep = X.std(0) > 1e-8
    if density:
        keep &= np.array([len(np.unique(X[:20000, j])) >= 100 for j in range(X.shape[1])])
    X = X[:, keep]
    if dequant > 0:  # repeated rows would let a component sit on a point: keep the first copy of every row
        _, first = np.unique(X, axis=0, return_index=True)
        first = np.sort(first)
        X, y = X[first], y[first]
    tr, va, te = _split(len(X), seed, n_train, n_val, n_test)
    mu, sd = X[tr].mean(0), X[tr].std(0) + 1e-8
    X = (X - mu) / sd
    if dequant > 0:  # point masses of repeated values make the likelihood unbounded: dequantize every feature
        X = X + dequant * np.random.RandomState(seed + 7).randn(*X.shape)
    if density:
        C = np.cov(X[tr].T)
        w, V = np.linalg.eigh(C)
        ok = w > min_eig * w.max()
        if not ok.all():
            X = X @ V[:, ok]
    if max_dim is not None and X.shape[1] > max_dim:
        U, S, Vt = np.linalg.svd(X[tr], full_matrices=False)
        X = X @ Vt[:max_dim].T
        X = X / X[tr].std(0).mean()
    if kind == 'reg':
        y = y.astype(np.float64)
        ym, ys = y[tr].mean(), y[tr].std() + 1e-12
        y = (y - ym) / ys
    else:
        _, y = np.unique(y, return_inverse=True)
    f = lambda a: torch.tensor(a, dtype=torch.float32)
    g = (lambda a: torch.tensor(a, dtype=torch.float32)) if kind == 'reg' else (lambda a: torch.tensor(a, dtype=torch.long))
    return dict(Xtr=f(X[tr]), ytr=g(y[tr]), Xva=f(X[va]), yva=g(y[va]), Xte=f(X[te]), yte=g(y[te]), kind=kind,
                name=name, d=X.shape[1])


def load_images_pca(name, d=30, n_train=10000, n_val=2000, n_test=10000, seed=0, whiten=False, density=False, **kw):
    z = np.load(os.path.join(ROOT, 'images', name + '.npz'))
    r0 = np.random.RandomState(seed + 99)
    deq = (lambda A: A + r0.rand(*A.shape)) if density else (lambda A: A)   # uniform dequantization
    Xtr_all = deq(z['Xtr'].reshape(len(z['Xtr']), -1).astype(np.float64)) / 256.0
    Xte_all = deq(z['Xte'].reshape(len(z['Xte']), -1).astype(np.float64)) / 256.0
    ytr_all, yte_all = z['ytr'].astype(np.int64), z['yte'].astype(np.int64)
    r = np.random.RandomState(seed)
    p = r.permutation(len(Xtr_all))
    va, tr = p[:n_val], p[n_val:n_val + n_train]
    te = r.permutation(len(Xte_all))[:n_test]
    m = Xtr_all[tr].mean(0)
    U, S, Vt = np.linalg.svd(Xtr_all[tr] - m, full_matrices=False)
    P = Vt[:d].T
    proj = lambda A: (A - m) @ P
    Xtr, Xva, Xte = proj(Xtr_all[tr]), proj(Xtr_all[va]), proj(Xte_all[te])
    sc = Xtr.std(0).mean()
    if whiten:
        sc = Xtr.std(0)
    f = lambda a: torch.tensor(a / sc, dtype=torch.float32)
    h = lambda a: torch.tensor(a, dtype=torch.long)
    return dict(Xtr=f(Xtr), ytr=h(ytr_all[tr]), Xva=f(Xva), yva=h(ytr_all[va]), Xte=f(Xte), yte=h(yte_all[te]),
                kind='cls', name=f'{name}-pca{d}', d=d)


def load_synth(name, n_train=2000, n_val=1000, n_test=2000, seed=0, **kw):
    """synth:<d>:<spread>  one Gaussian with log standard deviations evenly spread over [-spread/2, spread/2]
    and Haar-random principal axes (the data seed is fixed; 'seed' only changes nothing here)."""
    _, d, spread = name.split(':')
    d, spread = int(d), float(spread)
    g = torch.Generator().manual_seed(12345 + d)
    A = torch.randn(d, d, generator=g, dtype=torch.float64)
    Q, Rr = torch.linalg.qr(A)
    Q = Q * torch.sign(torch.diagonal(Rr))
    s = torch.linspace(-spread / 2, spread / 2, d, dtype=torch.float64)
    n = n_train + n_val + n_test
    X = (torch.randn(n, d, generator=g, dtype=torch.float64) * s.exp()) @ Q.T
    X = X.float()
    z = torch.zeros(n, dtype=torch.long)
    return dict(Xtr=X[:n_train], ytr=z[:n_train], Xva=X[n_train:n_train + n_val], yva=z[n_train:n_train + n_val],
                Xte=X[n_train + n_val:], yte=z[n_train + n_val:], kind='cls', name=name, d=d)


def load_patches(name, n_train=20000, n_val=2000, n_test=5000, seed=0, **kw):
    """8x8 natural-image patches without their DC component (63 dims), one global scale (anisotropy kept)."""
    z = np.load(os.path.join(ROOT, 'patches', name + '.npz'))
    Xa, Xt = z['Xtr'].astype(np.float64), z['Xte'].astype(np.float64)
    r = np.random.RandomState(seed)
    p = r.permutation(len(Xa))
    va, tr = p[:n_val], p[n_val:n_val + n_train]
    te = r.permutation(len(Xt))[:n_test]
    m = Xa[tr].mean(0)
    sc = (Xa[tr] - m).std(0).mean()
    f = lambda A: torch.tensor((A - m) / sc, dtype=torch.float32)
    z0 = lambda k: torch.zeros(k, dtype=torch.long)
    return dict(Xtr=f(Xa[tr]), ytr=z0(len(tr)), Xva=f(Xa[va]), yva=z0(len(va)), Xte=f(Xt[te]), yte=z0(len(te)),
                kind='cls', name=name, d=Xa.shape[1])


def load(name, **kw):
    if name.startswith('cifar8'):
        for k in ('density', 'max_dim', 'd', 'whiten'):
            kw.pop(k, None)
        return load_patches(name, **kw)
    if name.startswith('synth'):
        return load_synth(name, **kw)
    if name in ('mnist', 'fmnist', 'kmnist'):
        return load_images_pca(name, **kw)
    kw.pop('whiten', None)
    kw.pop('d', None)
    return load_tabular(name, **kw)
