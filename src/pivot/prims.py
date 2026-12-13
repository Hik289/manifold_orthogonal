"""Batched anisotropic Gaussian primitives in several parametrizations.

A primitive k has an optional location mu_k and a positive-definite shape S_k (covariance or inverse metric):
    'pa'     : S_k = R_k diag(exp(2 s_k)) R_k^T, R_k a leaf on SO(d)                 (PIVOT, Riemannian Adam)
    'cayley' : R_k = cay(skew(a_k)) R0_k, a_k free (static trivialization)           (Adam on rotation coordinates)
    'chol'   : S_k^{-1} = U_k U_k^T, U_k lower triangular with log-diagonal          (Adam on a Cholesky factor)
whiten(diff) returns y with |y|^2 = diff^T S^{-1} diff; logdet() returns log det S.
"""
import math
import torch
import torch.nn as nn
from .optim import pair_index, skew_from_pairs, cayley


def haar_so(K, d, gen=None, dtype=torch.float32):
    A = torch.randn(K, d, d, generator=gen, dtype=dtype)
    Q, Rr = torch.linalg.qr(A)
    Q = Q * torch.sign(torch.diagonal(Rr, dim1=-2, dim2=-1)).unsqueeze(-2)
    det = torch.linalg.det(Q)
    Q[det < 0, :, 0] *= -1
    return Q


class Prims(nn.Module):
    def __init__(self, K, d, param, s0, R0=None, mu0=None):
        super().__init__()
        self.K, self.d, self.param = K, d, param
        R0 = torch.eye(d).expand(K, d, d).clone() if R0 is None else R0.clone()
        self.mu = nn.Parameter(mu0.clone()) if mu0 is not None else None
        I, J = pair_index(d)
        self.register_buffer('I', I)
        self.register_buffer('J', J)
        if param == 'pa':
            self.R = nn.Parameter(R0)
            self.s = nn.Parameter(s0.clone())
        elif param == 'cayley':
            self.register_buffer('R0', R0)
            self.a = nn.Parameter(torch.zeros(K, I.numel()))
            self.s = nn.Parameter(s0.clone())
        elif param == 'ard':
            self.s = nn.Parameter(s0.clone())
        elif param in ('chol', 'lin'):
            # S^{-1} = R diag(e^{-2s}) R^T
            Pm = R0 @ torch.diag_embed(torch.exp(-2 * s0)) @ R0.transpose(-1, -2)
            if param == 'chol':
                U = torch.linalg.cholesky(Pm)
                tril = torch.tril_indices(d, d, -1)
                self.register_buffer('ti', tril[0])
                self.register_buffer('tj', tril[1])
                self.ud = nn.Parameter(torch.log(torch.diagonal(U, dim1=-2, dim2=-1)))
                self.uo = nn.Parameter(U[:, tril[0], tril[1]].clone())
            else:
                # A with A^T A = Pm: A = diag(e^{-s}) R^T
                self.A = nn.Parameter(torch.exp(-s0).unsqueeze(-1) * R0.transpose(-1, -2))
        else:
            raise ValueError(param)

    # ---------------------------------------------------------------
    def axes(self):
        if self.param == 'pa':
            return self.R
        if self.param == 'cayley':
            return cayley(skew_from_pairs(self.a, self.d, self.I, self.J)) @ self.R0
        raise ValueError(self.param)

    def factor(self):
        """W (K,d,d) with |W^T diff|^2 = diff^T S^{-1} diff, i.e. S^{-1} = W W^T."""
        if self.param in ('pa', 'cayley'):
            return self.axes() * torch.exp(-self.s).unsqueeze(-2)
        if self.param == 'ard':
            return torch.diag_embed(torch.exp(-self.s))
        if self.param == 'chol':
            U = torch.diag_embed(self.ud.exp())
            idx = torch.arange(self.K, device=U.device)[:, None]
            return U.index_put((idx, self.ti[None], self.tj[None]), self.uo)
        if self.param == 'lin':
            return self.A.transpose(-1, -2)

    def whiten(self, diff):
        """diff (..., K, d) -> y (..., K, d)."""
        W = self.factor()
        return torch.einsum('...kd,kde->...ke', diff, W)

    def transform(self, x, k=0):
        """x (n,d) -> x W_k (for a single metric primitive)."""
        return x @ self.factor()[k]

    def logdet(self):
        """log det S_k (K,)."""
        if self.param in ('pa', 'cayley', 'ard'):
            return 2 * self.s.sum(-1)
        if self.param == 'chol':
            return -2 * self.ud.sum(-1)
        if self.param == 'lin':
            return -2 * torch.linalg.slogdet(self.A)[1]

    def shape_params(self):
        """Parameters that describe the shapes (and locations), for the optimizer split."""
        out = []
        for n, p in self.named_parameters():
            out.append(p)
        return out

    def pivot_group(self):
        assert self.param == 'pa'
        return dict(mu=self.mu, R=self.R, s=self.s)

    def log_std_spread(self):
        """max - min of the log standard deviations of each primitive (anisotropy), averaged."""
        with torch.no_grad():
            if self.param in ('pa', 'cayley', 'ard'):
                s = self.s
            else:
                try:
                    W = self.factor().double()
                    ev = torch.linalg.eigvalsh(W @ W.transpose(-1, -2))
                    s = -0.5 * ev.clamp_min(1e-30).log()
                except Exception:
                    return float('nan')
            return (s.max(-1).values - s.min(-1).values).mean().item()
