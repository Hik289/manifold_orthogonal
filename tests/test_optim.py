"""PIVOT steps: bounded length in standard errors, equivariance, and training of a Gaussian mixture."""
import math
import torch
from pivot import PIVOT, RiemannianAdamSO, GaussMix
from pivot.optim import pair_index

torch.set_default_dtype(torch.float64)


def rotation(d, g):
    Q, Rr = torch.linalg.qr(torch.randn(d, d, generator=g))
    Q = Q * torch.sign(torch.diagonal(Rr))
    if torch.linalg.det(Q) < 0:
        Q[:, 0] = -Q[:, 0]
    return Q


def nll(mu, R, s, X):
    """negative log-likelihood of K Gaussians with equal weights; mu (K,d), R (K,d,d), s (K,d)"""
    z = torch.exp(-s)[None] * torch.einsum('nkd,kde->nke', X[:, None] - mu[None], R)
    lp = -0.5 * (z * z).sum(-1) - s.sum(-1)[None] - 0.5 * X.shape[1] * math.log(2 * math.pi)
    return -torch.logsumexp(lp - math.log(mu.shape[0]), 1).mean()


def run(mu, R, s, X, batches, steps, **kw):
    mu, R, s = (t.clone().requires_grad_(True) for t in (mu, R, s))
    opt = PIVOT([dict(mu=mu, R=R, s=s)], **kw)
    for k in range(steps):
        opt.zero_grad()
        nll(mu, R, s, X[batches[k]]).backward()
        opt.step()
    return mu.detach(), R.detach(), s.detach()


def test_first_step_moves_each_coordinate_by_lr():
    g = torch.Generator().manual_seed(0)
    K, d, lr, c0 = 2, 5, 1e-2, 0.1
    mu = torch.randn(K, d, generator=g)
    R = torch.stack([rotation(d, g) for _ in range(K)])
    s = 0.8 * torch.randn(K, d, generator=g)
    X = 2 * torch.randn(256, d, generator=g)
    mu1, R1, s1 = run(mu, R, s, X, [torch.arange(256)], 1, lr=lr, c0=c0)
    I, J = pair_index(d)
    for k in range(K):
        dxi = torch.exp(-s[k]) * (R[k].T @ (mu1[k] - mu[k]))
        dze = math.sqrt(2) * (s1[k] - s[k])
        Q = R[k].T @ R1[k]
        Om = 2 * (Q - torch.eye(d)) @ torch.linalg.inv(Q + torch.eye(d))      # inverse Cayley map
        c = torch.sqrt(4 * torch.sinh(s[k, I] - s[k, J]) ** 2 + c0 ** 2)
        dphi = c * Om[I, J]
        du = torch.cat([dxi, dze, dphi]).abs()
        assert du.max() <= lr * (1 + 1e-6)
        assert (du > 0.99 * lr).float().mean() > 0.95      # Adam's first step is a sign step


def test_equivariance_under_similarities_and_signed_permutations():
    g = torch.Generator().manual_seed(1)
    K, d, n, steps = 2, 4, 300, 30
    mu = torch.randn(K, d, generator=g)
    R = torch.stack([rotation(d, g) for _ in range(K)])
    s = 0.5 * torch.randn(K, d, generator=g)
    X = torch.randn(n, d, generator=g) * torch.exp(torch.linspace(-1, 1, d))
    batches = [torch.randperm(n, generator=g)[:64] for _ in range(steps)]
    a, b, Q = 2.5, torch.randn(d, generator=g), rotation(d, g)
    perm = torch.tensor([2, 0, 3, 1])
    P = torch.zeros(d, d)
    P[perm, torch.arange(d)] = torch.tensor([1.0, -1.0, 1.0, 1.0])
    if torch.linalg.det(Q @ P) < 0:
        P[:, 0] = -P[:, 0]
    absP = P.abs()

    def tau(mu, R, s):
        return a * mu @ Q.T + b, Q[None] @ R @ P[None], s @ absP + math.log(a)

    for c0 in (0.0, 0.1):
        th = run(mu, R, s, X, batches, steps, lr=3e-2, c0=c0)
        th2 = run(*tau(mu, R, s), a * X @ Q.T + b, batches, steps, lr=3e-2, c0=c0)
        for x, y in zip(tau(*th), th2):
            assert torch.allclose(x, y, atol=1e-9)


def test_pivot_and_riemannian_adam_fit_a_mixture():
    torch.set_default_dtype(torch.float32)
    try:
        g = torch.Generator().manual_seed(2)
        d, n = 6, 2000
        A = torch.stack([rotation(d, g).float() * torch.exp(torch.linspace(-1.5, 1.5, d)) for _ in range(2)])
        X = torch.cat([torch.randn(n // 2, d, generator=g) @ A[0].T + 3, torch.randn(n // 2, d, generator=g) @ A[1].T - 3])
        y = torch.zeros(n, dtype=torch.long)
        for make in (lambda P: PIVOT([P.pivot_group()], lr=3e-2), lambda P: RiemannianAdamSO([P.pivot_group()], lr=3e-2)):
            torch.manual_seed(0)
            model = GaussMix(X, y, 1, 2, 'pa')
            opts = [make(model.prims), torch.optim.Adam(model.other_params(), lr=3e-2)]
            first = model.loss(X, y).item()
            for _ in range(150):
                for o in opts:
                    o.zero_grad()
                model.loss(X, y).backward()
                for o in opts:
                    o.step()
            R = model.prims.R.detach()
            assert model.loss(X, y).item() < first - 1.0
            assert torch.allclose(R @ R.transpose(-1, -2), torch.eye(d).expand_as(R), atol=1e-4)
    finally:
        torch.set_default_dtype(torch.float64)
