"""Standard-error coordinates of a Gaussian: chart gradient, Fisher information, scores and the cost of a turn."""
import math
import torch
from pivot.optim import cayley, pair_index, skew_from_pairs

torch.set_default_dtype(torch.float64)


def random_gaussian(d, seed=0, spread=3.0):
    g = torch.Generator().manual_seed(seed)
    Q, Rr = torch.linalg.qr(torch.randn(d, d, generator=g))
    Q = Q * torch.sign(torch.diagonal(Rr))
    if torch.linalg.det(Q) < 0:
        Q[:, 0] = -Q[:, 0]
    s = torch.linspace(-spread / 2, spread / 2, d)[torch.randperm(d, generator=g)]
    mu = torch.randn(d, generator=g)
    return mu, Q, s, g


def weights(s, c0):
    I, J = pair_index(s.shape[0])
    return torch.sqrt(4 * torch.sinh(s[I] - s[J]) ** 2 + c0 ** 2), I, J


def step_map(mu, R, s, u, c0):
    """the step map Theta_theta(u) of standard-error coordinates u = (xi, zeta, phi)"""
    d = s.shape[0]
    c, I, J = weights(s, c0)
    xi, ze, ph = u[:d], u[d:2 * d], u[2 * d:]
    Om = skew_from_pairs((ph / c)[None], d, I, J)[0]
    return mu + R @ (torch.exp(s) * xi), R @ cayley(Om[None])[0], s + ze / math.sqrt(2)


def covariance(R, s):
    return R @ torch.diag(torch.exp(2 * s)) @ R.T


def kl(mu0, S0, mu1, S1):
    d = mu0.shape[0]
    S1i = torch.linalg.inv(S1)
    dm = mu1 - mu0
    return 0.5 * (torch.trace(S1i @ S0) + dm @ S1i @ dm - d + torch.logdet(S1) - torch.logdet(S0))


def nll(mu, R, s, X):
    z = torch.exp(-s) * ((X - mu) @ R)
    return (0.5 * (z * z).sum(1) + s.sum()).mean() + 0.5 * X.shape[1] * math.log(2 * math.pi)


def test_chart_gradient_equals_autograd():
    d, c0 = 5, 0.1
    mu, R, s, g = random_gaussian(d)
    X = torch.randn(64, d, generator=g) * 2.0
    mu_, R_, s_ = (t.clone().requires_grad_(True) for t in (mu, R, s))
    nll(mu_, R_, s_, X).backward()
    c, I, J = weights(s, c0)
    M = R.T @ R_.grad
    gamma = torch.cat([torch.exp(s) * (R.T @ mu_.grad), s_.grad / math.sqrt(2), (M[I, J] - M[J, I]) / c])
    D = d * (d + 3) // 2
    u = torch.zeros(D, requires_grad=True)
    nll(*step_map(mu, R, s, u, c0), X).backward()
    assert torch.allclose(u.grad, gamma, atol=1e-10)


def test_fisher_is_identity():
    d = 4
    mu, R, s, _ = random_gaussian(d, seed=1)
    S0 = covariance(R, s)
    D = d * (d + 3) // 2

    def f(u):
        m1, R1, s1 = step_map(mu, R, s, u, 0.0)
        return kl(mu, S0, m1, covariance(R1, s1))

    H = torch.autograd.functional.hessian(f, torch.zeros(D))
    assert torch.allclose(H, torch.eye(D), atol=1e-8)


def test_scores_are_white():
    d, n = 3, 200000
    mu, R, s, g = random_gaussian(d, seed=2)
    I, J = pair_index(d)
    z = torch.randn(n, d, generator=g)
    score = torch.cat([z, (z * z - 1) / math.sqrt(2), -torch.sign(s[I] - s[J]) * z[:, I] * z[:, J]], 1)
    # the closed form is the gradient of log N(x) in standard-error coordinates (c0 = 0)
    x = mu + (torch.exp(s) * z[0]) @ R.T
    u = torch.zeros(d * (d + 3) // 2, requires_grad=True)
    (-nll(*step_map(mu, R, s, u, 0.0), x[None])).backward()
    assert torch.allclose(u.grad, score[0], atol=1e-10)
    C = score.T @ score / n
    assert torch.allclose(C, torch.eye(score.shape[1]), atol=0.03)


def test_turn_cost_closed_form():
    for D_, a in [(2.0, 0.1), (0.3, 0.49), (1.0, 1.2)]:
        s = torch.tensor([D_ / 2, -D_ / 2])
        R0 = torch.eye(2)
        Rt = torch.tensor([[math.cos(a), -math.sin(a)], [math.sin(a), math.cos(a)]])
        val = kl(torch.zeros(2), covariance(R0, s), torch.zeros(2), covariance(Rt, s))
        assert abs(val.item() - 2 * math.sinh(D_) ** 2 * math.sin(a) ** 2) < 1e-10
