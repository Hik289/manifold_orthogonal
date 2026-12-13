"""Second moments of minibatch gradients of a fitted Gaussian mixture, in four coordinate systems at the same point.

The mixture is fitted by EM (full covariances). At the fitted parameters we draw M minibatches of size B, compute the
gradient of the mean negative log-likelihood, express it in
    se    : standard-error coordinates (xi, zeta, phi) of PIVOT
    body  : Euclidean location, log-scales, body-frame rotation coordinates omega (Adam on rotation coordinates of the
            frame R, as Adam-Cayley at its reference point)
    chol  : Euclidean location, Cholesky factor of the precision with log-diagonal (Adam-Cholesky)
and record E[g^2] per coordinate. Output: JSON with, per system, the log10 second moments of every coordinate
(grouped by component and block) and their spread within each component.
usage: python experiments/gradient_noise.py --data MiniBooNE --K 8 --out out.json
"""
import argparse, json, math
import numpy as np
import torch
from pivot.data import load

torch.set_default_dtype(torch.float64)


def em(X, K, iters, seed=0, reg=1e-6):
    n, d = X.shape
    g = torch.Generator().manual_seed(seed)
    mu = X[torch.randperm(n, generator=g)[:K]].clone()
    for _ in range(20):  # k-means start
        lab = torch.cdist(X, mu).argmin(1)
        mu = torch.stack([X[lab == k].mean(0) if (lab == k).any() else mu[k] for k in range(K)])
    S = torch.stack([torch.cov(X[lab == k].T) + reg * torch.eye(d) if (lab == k).sum() > d else torch.cov(X.T)
                     for k in range(K)])
    pi = torch.full((K,), 1.0 / K)
    for _ in range(iters):
        L = torch.linalg.cholesky(S)
        diff = X[:, None, :] - mu[None]
        z = torch.linalg.solve_triangular(L[None].expand(n, K, d, d), diff.unsqueeze(-1), upper=False).squeeze(-1)
        logp = -0.5 * (z ** 2).sum(-1) - torch.log(torch.diagonal(L, dim1=-2, dim2=-1)).sum(-1) \
            - 0.5 * d * math.log(2 * math.pi) + torch.log(pi)
        r = torch.softmax(logp, 1)
        Nk = r.sum(0) + 1e-12
        pi = Nk / n
        mu = (r.T @ X) / Nk[:, None]
        diff = X[:, None, :] - mu[None]
        S = torch.einsum('nk,nki,nkj->kij', r, diff, diff) / Nk[:, None, None] + reg * torch.eye(d)
    return pi, mu, S


def nll_from(mu, S, logpi, X):
    L = torch.linalg.cholesky(S)
    n, d = X.shape
    K = mu.shape[0]
    diff = X[:, None, :] - mu[None]
    z = torch.linalg.solve_triangular(L[None].expand(n, K, d, d), diff.unsqueeze(-1), upper=False).squeeze(-1)
    logp = -0.5 * (z ** 2).sum(-1) - torch.log(torch.diagonal(L, dim1=-2, dim2=-1)).sum(-1) \
        - 0.5 * d * math.log(2 * math.pi) + logpi
    return -torch.logsumexp(logp, 1).mean()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--data', default='MiniBooNE')
    ap.add_argument('--K', type=int, default=8)
    ap.add_argument('--n_train', type=int, default=10000)
    ap.add_argument('--em_iters', type=int, default=200)
    ap.add_argument('--B', type=int, default=512)
    ap.add_argument('--M', type=int, default=200)
    ap.add_argument('--c0', type=float, default=0.1)
    ap.add_argument('--out', required=True)
    a = ap.parse_args()
    torch.manual_seed(0)
    if a.data.startswith('synth'):
        D = load(a.data, n_train=a.n_train, n_val=100, n_test=100)
    else:
        D = load(a.data, n_train=a.n_train, n_val=2000, n_test=5000, density=True, dequant=0.01) if a.data != 'cifar8' else \
            load(a.data, n_train=a.n_train, n_val=100, n_test=100)
    X = D['Xtr'].double()
    n, d = X.shape
    pi, mu, S = em(X, a.K, a.em_iters)
    lam, R = torch.linalg.eigh(S)  # S = R diag(lam) R^T
    det = torch.linalg.det(R)
    R[det < 0, :, 0] *= -1
    s = 0.5 * torch.log(lam)
    K = a.K
    I, J = torch.triu_indices(d, d, 1)
    c = torch.sqrt(4 * torch.sinh(s[:, I] - s[:, J]) ** 2 + a.c0 ** 2)
    Lp = torch.linalg.cholesky(torch.linalg.inv(S))  # precision Cholesky
    tri = torch.tril_indices(d, d, -1)
    acc = {k: None for k in ('se', 'body', 'chol')}
    for m in range(a.M):
        idx = torch.randint(0, n, (a.B,))
        Xb = X[idx]
        # principal-axis parameters
        mu_ = mu.clone().requires_grad_(True)
        R_ = R.clone().requires_grad_(True)
        s_ = s.clone().requires_grad_(True)
        Sg = R_ @ torch.diag_embed(torch.exp(2 * s_)) @ R_.transpose(-1, -2)
        f = nll_from(mu_, Sg, torch.log(pi), Xb)
        gmu, GR, gs = torch.autograd.grad(f, [mu_, R_, s_])
        M_ = R.transpose(-1, -2) @ GR
        gw = M_[:, I, J] - M_[:, J, I]
        se = torch.cat([torch.exp(s) * (R.transpose(-1, -2) @ gmu.unsqueeze(-1)).squeeze(-1), gs / math.sqrt(2), gw / c], 1)
        body = torch.cat([gmu, gs, gw], 1)
        # Cholesky of the precision, log-diagonal
        ud = torch.log(torch.diagonal(Lp, dim1=-2, dim2=-1)).clone().requires_grad_(True)
        uo = Lp[:, tri[0], tri[1]].clone().requires_grad_(True)
        mu2 = mu.clone().requires_grad_(True)
        Lm = torch.diag_embed(ud.exp()) + torch.zeros(K, d, d).index_put((torch.arange(K)[:, None], tri[0][None], tri[1][None]), uo)
        Sc = torch.linalg.inv(Lm @ Lm.transpose(-1, -2))
        Sc = 0.5 * (Sc + Sc.transpose(-1, -2))
        f2 = nll_from(mu2, Sc, torch.log(pi), Xb)
        gmu2, gud, guo = torch.autograd.grad(f2, [mu2, ud, uo])
        chol = torch.cat([gmu2, gud, guo], 1)
        for k, g in (('se', se), ('body', body), ('chol', chol)):
            acc[k] = g ** 2 if acc[k] is None else acc[k] + g ** 2
    out = dict(args=vars(a), d=d, pi=pi.tolist(), log_std_spread=(s.max(1).values - s.min(1).values).tolist())
    blocks = dict(se=[('loc', 0, d), ('scale', d, 2 * d), ('rot', 2 * d, None)],
                  body=[('loc', 0, d), ('scale', d, 2 * d), ('rot', 2 * d, None)],
                  chol=[('loc', 0, d), ('scale', d, 2 * d), ('rot', 2 * d, None)])
    for k, v in acc.items():
        lv = torch.log10(v / a.M)
        rec = dict(log10=lv.tolist(), range_within=(lv.max(1).values - lv.min(1).values).tolist(),
                   std_within=lv.std(1).tolist())
        for nm, a0, a1 in blocks[k]:
            blk = lv[:, a0:a1]
            rec[nm] = dict(median=blk.median().item(), q05=torch.quantile(blk.flatten(), 0.05).item(),
                           q95=torch.quantile(blk.flatten(), 0.95).item())
        # the white prediction for se coordinates: log10(pi_k / B)
        out[k] = rec
    out['white_prediction'] = torch.log10(pi / a.B).tolist()
    json.dump(out, open(a.out, 'w'))
    for k in ('se', 'body', 'chol'):
        print(k, 'median range within a component (decades): %.2f' % float(np.median(out[k]['range_within'])),
              ' std: %.2f' % float(np.median(out[k]['std_within'])))


if __name__ == '__main__':
    main()
