"""Train one model with one optimizer and write a JSON record.

python -m pivot.train --task gmm --data MiniBooNE --K 8 --method pivot --lr 1e-2 --epochs 2000 --out run.json
tasks:   gmm (mixture density) | dgmm (mixture classifier, one mixture per class)
methods: pivot | adam_chol | adam_cayley | radam | sgd_chol | pivot_noloc | pivot_norot | pivot_notr | fisher
"""
import argparse, json, math, os, time
import torch
from .data import load
from .models import GaussMix
from .optim import PIVOT, RiemannianAdamSO

PARAM = {'adam_chol': 'chol', 'adam_cayley': 'cayley', 'sgd_chol': 'chol', 'radam': 'pa', 'pivot': 'pa',
         'pivot_noloc': 'pa', 'pivot_norot': 'pa', 'pivot_notr': 'pa', 'fisher': 'pa'}
# primary metric (lower is better) per task
PRIMARY = {'dgmm': 'err', 'gmm': 'nll'}


def build(a, D):
    param = PARAM[a.method]
    X, y, d = D['Xtr'], D['ytr'], D['d']
    if a.task in ('dgmm', 'gmm'):
        C = int(y.max().item()) + 1 if a.task == 'dgmm' else 1
        m = GaussMix(X, y, C, a.K, param, init=a.init, seed=a.seed)
        m.alpha = a.alpha
        return m
    raise ValueError(a.task)


@torch.no_grad()
def canon(model):
    """parametrization-free state of a mixture: means, precisions and weights"""
    if not isinstance(model, GaussMix):
        return None
    W = model.prims.factor()
    return dict(mu=model.prims.mu.detach().clone(), P=(W @ W.transpose(-1, -2)).detach().double(),
                mix=model.mix.detach().clone(), prior=model.prior.detach().clone())


@torch.no_grad()
def restart(model, c):
    """re-initialize a mixture of any parametrization at the state c written by canon()"""
    from .prims import Prims
    lam, V = torch.linalg.eigh(c['P'])
    V[torch.linalg.det(V) < 0, :, 0] *= -1
    s0, R0 = (-0.5 * lam.log()).float(), V.float()
    old = model.prims
    model.prims = Prims(old.K, old.d, old.param, s0, R0, c['mu'].float())
    model.mix.copy_(c['mix'])
    model.prior.copy_(c['prior'])


def geometry(model):
    if hasattr(model, 'prims') and model.prims is not None:
        return model.prims
    return None


def make_opts(a, model):
    P = geometry(model)
    others = list(model.other_params())
    lr_o = a.lr if a.lr_other is None else a.lr_other
    if a.method.startswith('pivot') or a.method == 'fisher':
        kw = dict(lr=a.lr, c0=a.c0, betas=(a.b1, a.b2))
        if a.method == 'pivot_noloc':
            kw['loc_chart'] = False
        if a.method == 'pivot_norot':
            kw['rot_chart'] = False
        if a.method == 'pivot_notr':
            kw['transport'] = False
        if a.method == 'fisher':
            kw['adam_norm'] = False
        opts = [PIVOT([P.pivot_group()], **kw)]
    elif a.method == 'radam':
        opts = [RiemannianAdamSO([P.pivot_group()], lr=a.lr, betas=(a.b1, a.b2))]
    elif a.method == 'sgd_chol':
        opts = [torch.optim.SGD(list(P.parameters()), lr=a.lr, momentum=0.9, nesterov=True)]
    else:
        if P is not None:
            geo = list(P.parameters())
        else:
            ids = {id(p) for p in others}
            geo = [p for p in model.parameters() if id(p) not in ids]
        opts = [torch.optim.Adam(geo, lr=a.lr, betas=(a.b1, a.b2))]
    if others:
        opts.append(torch.optim.Adam(others, lr=lr_o))
    return opts


def _q(x):
    x = torch.log10(x.detach().double().clamp_min(1e-30)).flatten()
    q = torch.quantile(x, torch.tensor([0.05, 0.5, 0.95], dtype=torch.float64)).tolist()
    return dict(q05=q[0], q50=q[1], q95=q[2], n=int(x.numel()))


def vstats(a, model, opts):
    """Spread of Adam's second moments over the coordinates of the Gaussian parameters, per block and per component
    (log10 units), in the coordinates that each optimizer uses."""
    P = geometry(model)
    out = {}
    o = opts[0]
    if a.method.startswith('pivot') or a.method == 'fisher':
        st = o.st[0]
        blocks = {'loc': st.get('xi'), 'scale': st.get('z'), 'rot': st.get('phi')}
        blocks = {k: v[1] for k, v in blocks.items() if v is not None}
    elif a.method == 'radam':
        st = o.st[0]
        blocks = {'loc': st['mu'][1] if 'mu' in st else None, 'scale': st['s'][1], 'rot': st['v']}
        blocks = {k: v for k, v in blocks.items() if v is not None}
    elif P is not None and isinstance(o, torch.optim.Adam):
        names = {'mu': 'loc', 's': 'scale', 'a': 'rot', 'ud': 'scale', 'uo': 'rot'}
        blocks = {}
        for nm, prm in P.named_parameters():
            stt = o.state.get(prm, {})
            if 'exp_avg_sq' in stt and nm in names:
                blocks[names[nm]] = stt['exp_avg_sq']
    else:
        return None
    for k, v in blocks.items():
        out[k] = _q(v)
    allv = torch.cat([v.reshape(v.shape[0], -1) for v in blocks.values() if v.dim() >= 2 and v.shape[0] == P.K], 1) \
        if P is not None else None
    if allv is not None and allv.shape[1] > 1:
        lv = torch.log10(allv.double().clamp_min(1e-30))
        out['within_component_range'] = (lv.max(1).values - lv.min(1).values).median().item()
        out['within_component_std'] = lv.std(1).median().item()
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--task', required=True)
    ap.add_argument('--data', required=True)
    ap.add_argument('--method', required=True)
    ap.add_argument('--lr', type=float, default=1e-2)
    ap.add_argument('--lr_other', type=float, default=None)
    ap.add_argument('--epochs', type=int, default=2000)
    ap.add_argument('--bs', type=int, default=0, help='0 = full batch')
    ap.add_argument('--K', type=int, default=4)
    ap.add_argument('--alpha', type=float, default=0.0, help='dgmm: weight of the generative term per dimension')
    ap.add_argument('--init', default='iso')
    ap.add_argument('--c0', type=float, default=0.1)
    ap.add_argument('--b1', type=float, default=0.9)
    ap.add_argument('--b2', type=float, default=0.999)
    ap.add_argument('--n_train', type=int, default=2000)
    ap.add_argument('--n_val', type=int, default=1000)
    ap.add_argument('--n_test', type=int, default=2000)
    ap.add_argument('--pca', type=int, default=30)
    ap.add_argument('--max_dim', type=int, default=None)
    ap.add_argument('--density', type=int, default=None, help='density clean-up of the data (default: on for gmm)')
    ap.add_argument('--sched', default='cos')
    ap.add_argument('--eval_every', type=int, default=20)
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--threads', type=int, default=1)
    ap.add_argument('--device', default='cpu')
    ap.add_argument('--vstats', type=int, default=0)
    ap.add_argument('--iid', type=int, default=0, help='1: minibatches drawn with replacement (i.i.d. noise)')
    ap.add_argument('--dequant', type=float, default=None,
                    help='std of the Gaussian dequantization of standardized tabular features (default 0.01 for gmm)')
    ap.add_argument('--ckpt_epochs', default='', help='comma-separated epochs at which to save model and optimizer')
    ap.add_argument('--init_from', default='', help='start a mixture from the means, covariances and weights stored in a '
                                                    'checkpoint of any method (written by --ckpt_epochs)')
    ap.add_argument('--out', required=True)
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    torch.manual_seed(a.seed)
    kw = dict(n_train=a.n_train, n_val=a.n_val, n_test=a.n_test, seed=a.seed)
    if a.data in ('mnist', 'fmnist', 'kmnist'):
        kw['d'] = a.pca
    elif not a.data.startswith('synth'):
        kw['max_dim'] = a.max_dim
    if not a.data.startswith('synth'):
        kw['density'] = bool(a.density) if a.density is not None else (a.task == 'gmm')
    if a.dequant is None:
        a.dequant = 0.01 if a.task == 'gmm' else 0.0
    if a.dequant > 0 and not a.data.startswith(('synth', 'cifar8', 'mnist', 'fmnist', 'kmnist')):
        kw['dequant'] = a.dequant
    D = load(a.data, **kw)
    model = build(a, D)
    if a.init_from:
        restart(model, torch.load(a.init_from, weights_only=False)['canon'])
    opts = make_opts(a, model)
    base = [[pg['lr'] for pg in o.param_groups] for o in opts]
    Xtr, ytr = D['Xtr'], D['ytr']
    n = Xtr.shape[0]
    bs = n if a.bs <= 0 else a.bs
    nb = math.ceil(n / bs)
    total = a.epochs * nb
    hist, t, t0 = [], 0, time.time()
    best, best_ep, best_rec = float('inf'), -1, None
    prim = PRIMARY[a.task]
    diverged, step_error = False, None
    for ep in range(1, a.epochs + 1):
        perm = torch.randperm(n) if bs < n else torch.arange(n)
        run_loss = 0.0
        for b in range(nb):
            idx = torch.randint(0, n, (bs,)) if a.iid else perm[b * bs:(b + 1) * bs]
            f = 0.5 * (1 + math.cos(math.pi * t / total)) if a.sched == 'cos' else 1.0
            for o, bl in zip(opts, base):
                for pg, lr0 in zip(o.param_groups, bl):
                    pg['lr'] = lr0 * f
                o.zero_grad(set_to_none=True)
            try:
                loss = model.loss(Xtr[idx], ytr[idx])
            except Exception as e:  # e.g. a Cholesky failure after divergence
                diverged = True
                break
            if not torch.isfinite(loss):
                diverged = True
                break
            loss.backward()
            try:
                for o in opts:
                    o.step()
            except Exception as e:  # recorded as a divergence, with the message
                diverged, step_error = True, repr(e)
                break
            run_loss += loss.item()
            t += 1
        if diverged:
            break
        if ep % a.eval_every == 0 or ep == a.epochs or ep == 1:
            model.eval()
            try:
                va = model.evaluate(Xtr, ytr, D['Xva'], D['yva'])
                te = model.evaluate(Xtr, ytr, D['Xte'], D['yte'])
            except Exception:
                diverged = True
                break
            g = geometry(model)
            spread = g.log_std_spread() if g is not None else float('nan')
            rec = dict(ep=ep, train_loss=run_loss / nb, val=va, test=te, spread=spread, time=time.time() - t0)
            hist.append(rec)
            if a.ckpt_epochs and ep in [int(e) for e in a.ckpt_epochs.split(',')]:
                ck = dict(model=model.state_dict(), ep=ep, lr_factor=f, canon=canon(model))
                if isinstance(opts[0], PIVOT):
                    ck['pivot_state'] = opts[0].st
                    ck['turn_cap'] = (opts[0].n_cap, opts[0].n_turn, opts[0].max_turn)
                torch.save(ck, a.out.replace('.json', '_ep%d.pt' % ep))
            if va[prim] < best:
                best, best_ep, best_rec = va[prim], ep, rec
            model.train()
    out = dict(args=vars(a), hist=hist, best_ep=best_ep, best=best_rec, final=hist[-1] if hist else None,
               diverged=diverged, n_train=n, d=D['d'], data=D['name'], time=time.time() - t0)
    if step_error:
        out['step_error'] = step_error
    if isinstance(opts[0], PIVOT):
        o = opts[0]
        out['turn_cap'] = dict(n_cap=o.n_cap, n_turn=o.n_turn, max_turn=o.max_turn)
        if hasattr(o, 'n_clip'):
            out['loc_clip'] = dict(n_clip=o.n_clip, n_loc=o.n_loc, max_loc=o.max_loc, c_beta=o.c_beta)
    if a.vstats and not diverged:
        try:
            out['vstats'] = vstats(a, model, opts)
        except Exception as e:
            out['vstats'] = dict(error=str(e))
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    tmp = a.out + '.tmp'
    with open(tmp, 'w') as fh:
        json.dump(out, fh)
    os.replace(tmp, a.out)


if __name__ == '__main__':
    main()
