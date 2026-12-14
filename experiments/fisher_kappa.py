"""Numbers for tab:theory: one Gaussian in d=32, log-scales equally spaced on [-3, 3], random axes.
For each coordinate system: Fisher information F, Adam's noise-regime condition number kappa_A, the mean KL of a
random step of +-eta per coordinate relative to PIVOT (tr F / D), and the floor ratio of thm:main-floor.
writes results/fisher_kappa.json
"""
import json, math, os
import torch

torch.set_default_dtype(torch.float64)
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def setup(d=32, S=6.0, seed=0):
    g = torch.Generator().manual_seed(seed)
    Q, Rr = torch.linalg.qr(torch.randn(d, d, generator=g))
    Q = Q * torch.sign(torch.diagonal(Rr))
    if torch.linalg.det(Q) < 0:
        Q[:, 0] = -Q[:, 0]
    s = torch.linspace(S / 2, -S / 2, d)
    return Q, s


def fisher_from(Jm, JS, Sig):
    """F = Jm^T Sig^-1 Jm + 1/2 JS^T (Sig^-1 kron Sig^-1) JS, with JS of shape (d, d, D)."""
    Si = torch.linalg.inv(Sig)
    d = Sig.shape[0]
    A = JS.reshape(d * d, -1)
    K = torch.kron(Si, Si)
    return Jm.T @ Si @ Jm + 0.5 * A.T @ K @ A


def kappa_A(F, P=None):
    """condition number of P^-1/2 F P^-1/2 with P = diag(F)^1/2 (Adam in the noise regime) unless given."""
    if P is None:
        P = torch.diagonal(F).sqrt()
    W = P.rsqrt()
    ev = torch.linalg.eigvalsh(W[:, None] * F * W[None, :])
    return float(ev.max() / ev.min())


def main():
    d, S = 32, 6.0
    Q, s = setup(d, S)
    Sig = Q @ torch.diag(torch.exp(2 * s)) @ Q.T
    I, J = torch.triu_indices(d, d, 1)
    D = d * (d + 3) // 2
    out = {}

    # Cholesky factor of the precision, log-diagonal (adam_chol / sgd_chol)
    P = torch.linalg.inv(Sig)
    U = torch.linalg.cholesky(P)
    tri = torch.tril_indices(d, d, -1)
    th0 = torch.cat([torch.zeros(d), torch.log(torch.diagonal(U)), U[tri[0], tri[1]]])

    def sig_chol(th):
        Um = torch.diag(torch.exp(th[d:2 * d])).index_put((tri[0], tri[1]), th[2 * d:])
        return torch.linalg.inv(Um @ Um.T)

    JS = torch.autograd.functional.jacobian(sig_chol, th0)
    Jm = torch.cat([torch.eye(d), torch.zeros(d, D - d)], 1)
    F_ch = fisher_from(Jm, JS, Sig)

    # body frame (adam_cayley): Euclidean mu, log-scales s, body-frame turns omega
    rot = 4 * torch.sinh(s[I] - s[J]) ** 2
    F_fr = torch.block_diag(torch.linalg.inv(Sig), 2 * torch.eye(d), torch.diag(rot))

    # standard-error coordinates (PIVOT), c0 = 0 and c0 = 0.1
    F_se = torch.eye(D)
    c0 = 0.1
    F_se01 = torch.diag(torch.cat([torch.ones(2 * d), rot / (rot + c0 ** 2)]))

    def floor_ratio(F):
        f = torch.diagonal(F)
        return float((f / f.min()).sqrt().mean())

    out['Adam, Cholesky'] = dict(kappaA=kappa_A(F_ch), trF_over_D=float(torch.trace(F_ch) / D))
    out['Adam, fixed frame'] = dict(kappaA=kappa_A(F_fr), trF_over_D=float(torch.trace(F_fr) / D),
                                     floor=floor_ratio(torch.diag(rot)))
    # Riemannian Adam: per-coordinate second moments for mu and s, one scalar for all turns
    Pv = torch.cat([torch.diagonal(F_fr)[:2 * d].sqrt(), rot.sum().sqrt().expand(len(rot))])
    out['Riemannian Adam'] = dict(kappaA=kappa_A(F_fr, Pv), trF_over_D=float(torch.trace(F_fr) / D),
                                  kappa_rot=float(rot.max() / rot.min()))
    out['PIVOT'] = dict(kappaA=kappa_A(F_se), kappaA_c01=kappa_A(F_se01), trF_over_D=1.0,
                        trF_over_D_c01=float(torch.trace(F_se01) / D))
    out['bounds'] = dict(sinh_ratio=float(math.sinh(S) / math.sinh(S / (d - 1))),
                         sinh2_ratio=float((math.sinh(S) / math.sinh(S / (d - 1))) ** 2),
                         kappa_Sigma=float(math.exp(2 * S)), D=D)
    os.makedirs(os.path.join(ROOT, 'results'), exist_ok=True)
    json.dump(out, open(os.path.join(ROOT, 'results', 'fisher_kappa.json'), 'w'), indent=1)
    for k, v in out.items():
        print(k, {a: ('%.3g' % b) for a, b in v.items()})


def kappa_curve(d=32, spreads=None, c0=0.1):
    """kappa_A of every coordinate system against the spread S of the log-scales (d = 32, random axes);
    writes out/kappa_curve.json for fig_mech.py"""
    import numpy as np
    spreads = list(np.linspace(0.5, 8.0, 16)) if spreads is None else spreads
    I, J = torch.triu_indices(d, d, 1)
    D = d * (d + 3) // 2
    tri = torch.tril_indices(d, d, -1)
    res = {k: [] for k in ('adam_chol', 'adam_cayley', 'radam', 'pivot')}
    for S in spreads:
        Q, s = setup(d, S)
        Sig = Q @ torch.diag(torch.exp(2 * s)) @ Q.T
        P = torch.linalg.inv(Sig)
        U = torch.linalg.cholesky(P)
        th0 = torch.cat([torch.zeros(d), torch.log(torch.diagonal(U)), U[tri[0], tri[1]]])

        def sig_chol(th):
            Um = torch.diag(torch.exp(th[d:2 * d])).index_put((tri[0], tri[1]), th[2 * d:])
            return torch.linalg.inv(Um @ Um.T)

        JS = torch.autograd.functional.jacobian(sig_chol, th0)
        Jm = torch.cat([torch.eye(d), torch.zeros(d, D - d)], 1)
        F_ch = fisher_from(Jm, JS, Sig)
        rot = 4 * torch.sinh(s[I] - s[J]) ** 2
        F_fr = torch.block_diag(torch.linalg.inv(Sig), 2 * torch.eye(d), torch.diag(rot))
        Pv = torch.cat([torch.diagonal(F_fr)[:2 * d].sqrt(), rot.sum().sqrt().expand(len(rot))])
        F_se = torch.diag(torch.cat([torch.ones(2 * d), rot / (rot + c0 ** 2)]))
        res['adam_chol'].append(kappa_A(F_ch))
        res['adam_cayley'].append(kappa_A(F_fr))
        res['radam'].append(kappa_A(F_fr, Pv))
        res['pivot'].append(kappa_A(F_se))
    out = dict(S=[float(x) for x in spreads], d=d, c0=c0, kappa=res)
    os.makedirs(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'out'), exist_ok=True)
    json.dump(out, open(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'out', 'kappa_curve.json'), 'w'),
              indent=1)
    return out


if __name__ == '__main__':
    import sys
    if 'curve' in sys.argv:
        o = kappa_curve()
        for k, v in o['kappa'].items():
            print(k, ' '.join('%.3g' % x for x in v))
    else:
        main()
