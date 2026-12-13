"""Time per optimizer step of a mixture of K = 8 Gaussians (forward, backward and step) on one CPU thread.
usage: python experiments/bench.py --out results/bench.json"""
import argparse, json, os, time
import torch
from pivot import PIVOT, RiemannianAdamSO, GaussMix

METHODS = {'adam_chol': 'chol', 'sgd_chol': 'chol', 'adam_cayley': 'cayley', 'radam': 'pa', 'pivot': 'pa'}


def optimizers(method, model, lr=1e-2):
    P = model.prims
    if method == 'pivot':
        o = PIVOT([P.pivot_group()], lr=lr)
    elif method == 'radam':
        o = RiemannianAdamSO([P.pivot_group()], lr=lr)
    elif method == 'sgd_chol':
        o = torch.optim.SGD(P.parameters(), lr=lr, momentum=0.9, nesterov=True)
    else:
        o = torch.optim.Adam(P.parameters(), lr=lr)
    return [o, torch.optim.Adam(model.other_params(), lr=lr)]


def setup(method, d, K=8, n=4096):
    torch.manual_seed(0)
    X = torch.randn(n, d) * torch.exp(torch.linspace(-2, 2, d))
    y = torch.zeros(n, dtype=torch.long)
    model = GaussMix(X, y, 1, K, METHODS[method])
    return model, optimizers(method, model), X, y


def block(state, bs=512, steps=50):
    model, opts, X, y = state
    idx = [torch.randint(0, len(X), (bs,)) for _ in range(steps)]
    t0 = time.perf_counter()
    for k in range(steps):
        for o in opts:
            o.zero_grad()
        model.loss(X[idx[k]], y[idx[k]]).backward()
        for o in opts:
            o.step()
    return 1e3 * (time.perf_counter() - t0) / steps


def time_steps(d, repeats=7):
    """milliseconds per step; methods interleaved, fastest of several blocks (robust to a busy machine)"""
    states = {m: setup(m, d) for m in METHODS}
    for m in METHODS:
        block(states[m], steps=10)                       # warm-up
    best = {m: float('inf') for m in METHODS}
    for _ in range(repeats):
        for m in METHODS:
            best[m] = min(best[m], block(states[m]))
    return best


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--dims', default='16,32,64')
    ap.add_argument('--out', default='results/bench.json')
    a = ap.parse_args()
    torch.set_num_threads(1)
    out = {}
    for d in [int(x) for x in a.dims.split(',')]:
        out[d] = time_steps(d)
        print('d=%d  ' % d + '  '.join('%s %.2f ms' % (m, t) for m, t in out[d].items()), flush=True)
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    json.dump(out, open(a.out, 'w'), indent=1)
