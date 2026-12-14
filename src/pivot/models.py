"""Mixtures of full-covariance Gaussians: density models and mixture classifiers."""
import math
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from .prims import Prims, haar_so

LOG2PI = math.log(2 * math.pi)


def kmeans(X, K, iters=50, seed=0):
    g = torch.Generator().manual_seed(seed)
    C = X[torch.randperm(X.shape[0], generator=g)[:K]].clone()
    for _ in range(iters):
        lab = torch.cdist(X, C).argmin(1)
        for k in range(K):
            if (lab == k).any():
                C[k] = X[lab == k].mean(0)
    lab = torch.cdist(X, C).argmin(1)
    return C, lab


def init_shapes(X, lab, K, mode, floor=1e-3):
    """Initial axes and log standard deviations of K primitives fitted to the clusters of X."""
    d = X.shape[1]
    R0, s0 = [], []
    for k in range(K):
        Z = X[lab == k]
        if Z.shape[0] < 2:
            Z = X
        Z = Z - Z.mean(0)
        C = Z.T @ Z / Z.shape[0] + floor * torch.eye(d)
        if mode == 'pca':
            w, V = torch.linalg.eigh(C)
            if torch.linalg.det(V) < 0:
                V[:, 0] = -V[:, 0]
            R0.append(V)
            s0.append(0.5 * w.log())
        else:  # isotropic: same total variance, identity axes
            R0.append(torch.eye(d))
            s0.append(torch.full((d,), 0.5 * math.log(C.trace().item() / d)))
    return torch.stack(R0), torch.stack(s0)


# ----------------------------------------------------------------------------------------------
class GaussMix(nn.Module):
    """Mixture of K full-covariance Gaussians per class.  classes=1: density model; classes>1: classifier
    trained discriminatively on log p(y|x) (no closed-form M-step)."""

    def __init__(self, X, y, classes, Kc, param, init='iso', seed=0):
        super().__init__()
        d = X.shape[1]
        self.C, self.Kc, self.d = classes, Kc, d
        mus, Rs, ss = [], [], []
        for c in range(classes):
            Xc = X[y == c] if classes > 1 else X
            mu, lab = kmeans(Xc, Kc, seed=seed + c)
            R0, s0 = init_shapes(Xc, lab, Kc, init)
            mus.append(mu)
            Rs.append(R0)
            ss.append(s0)
        mu0, R0, s0 = torch.cat(mus), torch.cat(Rs), torch.cat(ss)
        if init == 'iso' and param in ('pa', 'cayley'):
            g = torch.Generator().manual_seed(seed)
            R0 = haar_so(classes * Kc, d, g)
            s0 = s0 + 1e-3 * torch.randn(s0.shape, generator=g)
        self.prims = Prims(classes * Kc, d, param, s0, R0, mu0)
        self.mix = nn.Parameter(torch.zeros(classes, Kc))
        self.prior = nn.Parameter(torch.zeros(classes))

    def other_params(self):
        return [self.mix, self.prior]

    def comp_logpdf(self, x):
        y = self.prims.whiten(x[:, None, :] - self.prims.mu[None])
        return -0.5 * (y * y).sum(-1) - 0.5 * self.prims.logdet()[None] - 0.5 * self.d * LOG2PI

    def class_scores(self, x):
        lp = self.comp_logpdf(x).view(-1, self.C, self.Kc) + torch.log_softmax(self.mix, 1)[None]
        return torch.logsumexp(lp, -1) + torch.log_softmax(self.prior, 0)[None]

    alpha = 0.0     # hybrid classifier: weight of the generative term log p(x, y) per dimension (0: discriminative)

    def loss(self, X, y):
        s = self.class_scores(X)
        if self.C == 1:
            return -s[:, 0].mean()
        ce = F.cross_entropy(s, y)
        if self.alpha > 0:
            return ce - (self.alpha / self.d) * s.gather(1, y[:, None]).mean()
        return ce

    @torch.no_grad()
    def evaluate(self, X, y, Xs, ys):
        s = self.class_scores(Xs)
        if self.C == 1:
            return dict(nll=-s[:, 0].mean().item(), bpd=(-s[:, 0].mean().item()) / (self.d * math.log(2)))
        return dict(err=(s.argmax(1) != ys).float().mean().item(), nll=F.cross_entropy(s, ys).item())
