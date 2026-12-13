"""Fit a mixture of three elongated Gaussians in 8 dimensions with PIVOT and with Adam on a Cholesky factor.
Runs on a CPU in a few seconds:  python examples/quickstart.py"""
import math
import torch
from pivot import PIVOT, GaussMix

torch.manual_seed(0)
d, K, n = 8, 3, 6000


def rotation(d):
    Q, R = torch.linalg.qr(torch.randn(d, d))
    return Q * torch.sign(torch.diagonal(R))


# three components with standard deviations from e^-2 to e^2 along random axes
means = 4 * torch.randn(K, d)
A = [rotation(d) * torch.exp(torch.linspace(-2, 2, d)) for _ in range(K)]
lab = torch.randint(0, K, (2 * n,))
X = torch.stack([A[k] @ torch.randn(d) + means[k] for k in lab.tolist()])
Xtr, Xte = X[:n], X[n:]
y = torch.zeros(n, dtype=torch.long)


def fit(method, lr, epochs=60, bs=256):
    torch.manual_seed(1)
    model = GaussMix(Xtr, y, 1, K, 'pa' if method == 'pivot' else 'chol')
    if method == 'pivot':   # the Gaussian parameters in standard-error units
        opts = [PIVOT([model.prims.pivot_group()], lr=lr)]
    else:                   # Adam on the location and the Cholesky factor of the precision
        opts = [torch.optim.Adam(model.prims.parameters(), lr=lr)]
    opts.append(torch.optim.Adam(model.other_params(), lr=lr))      # mixture weights
    steps, t = epochs * math.ceil(n / bs), 0
    for ep in range(1, epochs + 1):
        for idx in torch.randperm(n).split(bs):
            for o in opts:
                for g in o.param_groups:
                    g['lr'] = lr * 0.5 * (1 + math.cos(math.pi * t / steps))   # cosine schedule
                o.zero_grad()
            model.loss(Xtr[idx], y[idx]).backward()
            for o in opts:
                o.step()
            t += 1
        if ep % 20 == 0:
            nll = model.evaluate(Xtr, y, Xte, torch.zeros(len(Xte), dtype=torch.long))['nll']
            print(f'{method:>9s}  epoch {ep:3d}  test NLL {nll:7.3f} nats')
    return nll


if __name__ == '__main__':
    a = fit('adam_chol', 1e-2)
    b = fit('pivot', 1e-2)
    print(f'test NLL: Adam on a Cholesky factor {a:.3f}, PIVOT {b:.3f} nats')
