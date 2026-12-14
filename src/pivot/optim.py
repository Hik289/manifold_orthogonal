"""Optimizers for anisotropic Gaussian primitives in principal-axis form.

A primitive k has a location mu_k in R^d, principal axes R_k in SO(d) (columns) and log standard deviations
s_k in R^d, so that Sigma_k = R_k diag(exp(2 s_k)) R_k^T.  Tensors are batched: mu (K,d), R (K,d,d), s (K,d).

PIVOT runs Adam in the Fisher-orthonormal frame of the Gaussian family read off the principal axes:
    location   xi   = exp(-s) * (R^T dmu)
    log-scale  zeta = sqrt(2) * ds
    rotation   phi_ij = 2|sinh(s_i - s_j)| * omega_ij ,  dR = R Omega (body frame), i < j
In these coordinates the Fisher information of N(mu, Sigma) is the identity, so one Adam step moves every
coordinate by about one standard error.  The rotation weight vanishes for round primitives, where the
rotation is not identified; it is floored smoothly by c0.
"""
import math
import torch


def pair_index(d, device=None):
    iu = torch.triu_indices(d, d, 1, device=device)
    return iu[0], iu[1]


def skew_from_pairs(w, d, I, J):
    """w (K,P) -> skew (K,d,d) with Omega[I,J] = w, Omega[J,I] = -w."""
    K = w.shape[0]
    Om = w.new_zeros(K, d, d)
    Om[:, I, J] = w
    Om[:, J, I] = -w
    return Om


def cayley(Om):
    d = Om.shape[-1]
    eye = torch.eye(d, dtype=Om.dtype, device=Om.device).expand_as(Om)
    return torch.linalg.solve(eye - 0.5 * Om, eye + 0.5 * Om)


def _polar_fallback(R):
    """Polar factor in double precision, for when LAPACK's SVD fails to converge on a nearly orthogonal R (all singular
    values close to one): first a double-precision SVD, then Q = R (R^T R)^(-1/2) through the eigenvectors of R^T R."""
    R64 = R.double()
    try:
        U, _, Vh = torch.linalg.svd(R64)
        return (U @ Vh).to(R.dtype)
    except RuntimeError:
        lam, V = torch.linalg.eigh(R64.transpose(-1, -2) @ R64)
        return (R64 @ (V * lam.clamp_min(1e-300).rsqrt().unsqueeze(-2)) @ V.transpose(-1, -2)).to(R.dtype)


def reorthonormalize(R):
    """Nearest rotation (polar factor) of each R; keeps det = +1."""
    try:
        U, _, Vh = torch.linalg.svd(R)
    except RuntimeError:     # rare non-convergence of the float32 SVD; the result is the same polar factor
        U, Vh = None, None
    if U is None:
        Q = _polar_fallback(R)
        det = torch.linalg.det(Q)
        if (det < 0).any():   # cannot happen for a rotation drifted by rounding; kept for safety
            Q = Q.clone()
            Q[det < 0, :, -1] *= -1
        return Q
    Q = U @ Vh
    det = torch.linalg.det(Q)
    if (det < 0).any():
        U = U.clone()
        U[det < 0, :, -1] *= -1
        Q = U @ Vh
    return Q


class _AdamState:
    def __init__(self):
        self.m = None
        self.v = None


class PIVOT(torch.optim.Optimizer):
    """Adam in standard-error units of the principal axes.

    groups: list of dicts with keys 'mu', 'R', 's' (leaf tensors; 'mu' may be None) and optional lr.
    Other parameters (weights, colours, mixture logits) go to a separate Adam.
    """

    def __init__(self, prims, lr=1e-2, betas=(0.9, 0.999), eps=1e-8, c0=0.1, rot_lr_mult=1.0,
                 loc_chart=True, rot_chart=True, transport=True, max_angle=1.0, reortho_every=50,
                 adam_norm=True):
        defaults = dict(lr=lr, betas=betas, eps=eps, c0=c0, rot_lr_mult=rot_lr_mult)
        params = []
        for g in prims:
            for k in ('mu', 'R', 's'):
                if g.get(k) is not None:
                    params.append(g[k])
        super().__init__([dict(params=params)], defaults)
        self.prims = prims
        self.lr, self.b1, self.b2, self.eps, self.c0 = lr, betas[0], betas[1], eps, c0
        self.rot_lr_mult = rot_lr_mult
        self.loc_chart, self.rot_chart, self.transport = loc_chart, rot_chart, transport
        self.max_angle, self.reortho_every, self.adam_norm = max_angle, reortho_every, adam_norm
        self.t = 0
        self.st = [dict() for _ in prims]
        self.n_cap, self.n_turn, self.max_turn = 0, 0, 0.0  # how often the turn cap binds
        # bound C_beta on every entry of Adam's direction; the location direction is clipped at it, because the
        # transport of its second moment to a turned frame can push the ratio above it (Appendix D of the paper)
        b1, b2 = betas
        self.c_beta = (1 - b1) / math.sqrt((1 - b2) * (1 - b1 * b1 / b2)) if b1 * b1 < b2 else float('inf')
        self.n_clip, self.n_loc, self.max_loc = 0, 0, 0.0  # how often the location clip binds

    def _adam(self, st, key, g):
        if key not in st:
            st[key] = [torch.zeros_like(g), torch.zeros_like(g)]
        m, v = st[key]
        m.mul_(self.b1).add_(g, alpha=1 - self.b1)
        v.mul_(self.b2).addcmul_(g, g, value=1 - self.b2)
        if not self.adam_norm:  # plain (natural-gradient) SGD with momentum in the chart
            return m / (1 - self.b1 ** self.t)
        mh = m / (1 - self.b1 ** self.t)
        vh = v / (1 - self.b2 ** self.t)
        return mh / (vh.sqrt() + self.eps)

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()
        self.t += 1
        lr = self.param_groups[0]['lr']
        for g, st in zip(self.prims, self.st):
            mu, R, s = g.get('mu'), g['R'], g['s']
            K, d = s.shape
            if 'I' not in st:
                st['I'], st['J'] = pair_index(d, s.device)
            I, J = st['I'], st['J']
            es = s.exp()
            # ---- chart gradients
            gs = s.grad if s.grad is not None else torch.zeros_like(s)
            gz = gs / math.sqrt(2.0)
            if R.grad is not None:
                M = R.transpose(-1, -2) @ R.grad
                gw = M[:, I, J] - M[:, J, I]
            else:
                gw = s.new_zeros(K, I.numel())
            if self.rot_chart:
                c = 2.0 * torch.sinh(s[:, I] - s[:, J]).abs()
                c = torch.sqrt(c * c + self.c0 ** 2)
            else:
                c = torch.ones_like(gw)
            gphi = gw / c
            if mu is not None and mu.grad is not None:
                Rg = (R.transpose(-1, -2) @ mu.grad.unsqueeze(-1)).squeeze(-1)
                gxi = es * Rg if self.loc_chart else mu.grad
            else:
                gxi = None
            # ---- Adam in the chart
            dz = -lr * self._adam(st, 'z', gz)
            dphi = -lr * self.rot_lr_mult * self._adam(st, 'phi', gphi)
            if gxi is not None:
                dir_xi = self._adam(st, 'xi', gxi)
                if self.adam_norm:
                    a_xi = dir_xi.abs()
                    self.n_loc += a_xi.numel()
                    self.max_loc = max(self.max_loc, float(a_xi.max()))
                    self.n_clip += int((a_xi > self.c_beta).sum())
                    dir_xi = dir_xi.clamp(-self.c_beta, self.c_beta)
                dxi = -lr * dir_xi
            else:
                dxi = None
            # ---- map back to the manifold
            if dxi is not None:
                if self.loc_chart:
                    step_mu = (R @ (es * dxi).unsqueeze(-1)).squeeze(-1)
                else:
                    step_mu = dxi
                mu.add_(step_mu)
            w = dphi / c
            if w.numel():
                aw = w.abs()
                self.n_turn += aw.numel()
                self.max_turn = max(self.max_turn, float(aw.max()))
                if self.max_angle is not None:
                    self.n_cap += int((aw > self.max_angle).sum())
            if self.max_angle is not None:
                w = w.clamp(-self.max_angle, self.max_angle)
            Q = cayley(skew_from_pairs(w, d, I, J))
            s_new = s + dz / math.sqrt(2.0)
            if self.transport and gxi is not None and self.loc_chart:
                m, v = st['xi']
                es_new = s_new.exp()
                QT = Q.transpose(-1, -2)
                m.copy_(es_new * (QT @ (m / es).unsqueeze(-1)).squeeze(-1))
                v.copy_(es_new ** 2 * ((QT * QT) @ (v / es ** 2).unsqueeze(-1)).squeeze(-1))
            R.copy_(R @ Q)
            s.copy_(s_new)
            if self.reortho_every and self.t % self.reortho_every == 0:
                R.copy_(reorthonormalize(R))
        return loss


class RiemannianAdamSO(torch.optim.Optimizer):
    """Riemannian Adam (Becigneul & Ganea style) for R in SO(d) with one scalar second moment per primitive;
    ambient first moment transported by projection; Cayley-like retraction via QR.  mu and s use Adam."""

    def __init__(self, prims, lr=1e-2, betas=(0.9, 0.999), eps=1e-8, reortho_every=1):
        params = []
        for g in prims:
            for k in ('mu', 'R', 's'):
                if g.get(k) is not None:
                    params.append(g[k])
        super().__init__([dict(params=params)], dict(lr=lr))
        self.prims, self.b1, self.b2, self.eps = prims, betas[0], betas[1], eps
        self.t = 0
        self.st = [dict() for _ in prims]

    @torch.no_grad()
    def step(self, closure=None):
        self.t += 1
        lr = self.param_groups[0]['lr']
        b1, b2, t = self.b1, self.b2, self.t
        for g, st in zip(self.prims, self.st):
            R = g['R']
            # Riemannian gradient on SO(d) with the embedded metric: R skew(R^T G)
            M = R.transpose(-1, -2) @ R.grad
            A = 0.5 * (M - M.transpose(-1, -2))
            if 'm' not in st:
                st['m'] = torch.zeros_like(A)
                st['v'] = torch.zeros(A.shape[0], device=A.device, dtype=A.dtype)
            m, v = st['m'], st['v']
            m.mul_(b1).add_(A, alpha=1 - b1)  # body-frame storage = parallel transport for bi-invariant metric
            v.mul_(b2).add_((A * A).sum((-1, -2)), alpha=1 - b2)
            mh = m / (1 - b1 ** t)
            vh = v / (1 - b2 ** t)
            Om = -lr * mh / (vh.sqrt() + self.eps)[:, None, None]
            R.copy_(R @ cayley(Om))
            for k in ('mu', 's'):
                p = g.get(k)
                if p is None or p.grad is None:
                    continue
                if k not in st:
                    st[k] = [torch.zeros_like(p), torch.zeros_like(p)]
                mm, vv = st[k]
                mm.mul_(b1).add_(p.grad, alpha=1 - b1)
                vv.mul_(b2).addcmul_(p.grad, p.grad, value=1 - b2)
                p.add_(-lr * (mm / (1 - b1 ** t)) / ((vv / (1 - b2 ** t)).sqrt() + self.eps))
            if t % 50 == 0:
                R.copy_(reorthonormalize(R))
        return None
