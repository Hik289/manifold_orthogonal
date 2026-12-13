"""EM reference for the mixture densities: the closed-form maximum-likelihood algorithm, on the same splits and with the
same k-means start as the gradient methods (full batch, float64). Records validation and test NLL after every
iteration and the test NLL at the iteration with the best validation NLL.
usage: python experiments/em_reference.py --data superconduct --K 8 --n_train 10000 --n_val 2000 --n_test 5000 --out em.json
"""
import argparse, json, math, os, time
import torch
from pivot.data import load
from pivot.models import kmeans

torch.set_default_dtype(torch.float64)
LOG2PI = math.log(2 * math.pi)


def logpdf(X, pi, mu, S):
    L = torch.linalg.cholesky(S)
    n, d = X.shape
    K = mu.shape[0]
    diff = (X[:, None, :] - mu[None]).permute(1, 2, 0)  # K, d, n
    z = torch.linalg.solve_triangular(L, diff, upper=False)  # K, d, n
    lp = -0.5 * (z ** 2).sum(1).T - torch.log(torch.diagonal(L, dim1=-2, dim2=-1)).sum(-1)[None] \
        - 0.5 * d * LOG2PI + torch.log(pi)[None]
    return lp  # n, K


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--data', required=True)
    ap.add_argument('--K', type=int, default=8)
    ap.add_argument('--n_train', type=int, default=10000)
    ap.add_argument('--n_val', type=int, default=2000)
    ap.add_argument('--n_test', type=int, default=5000)
    ap.add_argument('--iters', type=int, default=500)
    ap.add_argument('--reg', type=float, default=1e-6)
    ap.add_argument('--threads', type=int, default=1)
    ap.add_argument('--dequant', type=float, default=0.01)
    ap.add_argument('--out', required=True)
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    torch.manual_seed(0)
    kw = dict(n_train=a.n_train, n_val=a.n_val, n_test=a.n_test, seed=0)
    if not a.data.startswith('synth') and not a.data.startswith('cifar8'):
        kw['density'] = True
        kw['dequant'] = a.dequant
    D = load(a.data, **kw)
    X, Xva, Xte = D['Xtr'].double(), D['Xva'].double(), D['Xte'].double()
    n, d = X.shape
    mu, lab = kmeans(D['Xtr'], a.K, seed=0)
    mu = mu.double()
    S = []
    for k in range(a.K):
        Z = X[lab == k]
        Z = Z - Z.mean(0) if Z.shape[0] > 1 else X - X.mean(0)
        S.append(Z.T @ Z / max(Z.shape[0], 1) + 1e-3 * torch.eye(d))
    S = torch.stack(S)
    pi = torch.stack([(lab == k).double().mean() for k in range(a.K)]).clamp_min(1e-3)
    pi = pi / pi.sum()
    hist, best, t0 = [], None, time.time()
    for it in range(1, a.iters + 1):
        lp = logpdf(X, pi, mu, S)
        r = torch.softmax(lp, 1)
        Nk = r.sum(0) + 1e-10
        pi = Nk / n
        mu = (r.T @ X) / Nk[:, None]
        diff = X[:, None, :] - mu[None]
        S = torch.einsum('nk,nki,nkj->kij', r, diff, diff) / Nk[:, None, None] + a.reg * torch.eye(d)
        tr = -torch.logsumexp(logpdf(X, pi, mu, S), 1).mean().item()
        va = -torch.logsumexp(logpdf(Xva, pi, mu, S), 1).mean().item()
        te = -torch.logsumexp(logpdf(Xte, pi, mu, S), 1).mean().item()
        hist.append(dict(it=it, train=tr, val=va, test=te))
        if best is None or va < best['val']:
            best = dict(it=it, train=tr, val=va, test=te)
        if it > 20 and abs(hist[-2]['train'] - tr) < 1e-7 * max(1.0, abs(tr)):
            break
    out = dict(args=vars(a), data=D['name'], d=d, hist=hist, best=best, final=hist[-1], time=time.time() - t0)
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    json.dump(out, open(a.out, 'w'))
    print(D['name'], d, 'best', best, 'final', hist[-1], '%.0fs' % out['time'])


if __name__ == '__main__':
    main()
