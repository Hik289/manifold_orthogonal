"""Result tables of the paper, recomputed from the run records in results/.

For every grid, data set and method, the step size is selected on validation data: the run with the lowest
validation value at the epoch of its best validation value. The test value at that epoch is reported. There is one
run per configuration.

usage: python experiments/summarize.py                 # every table, as Markdown, on stdout
       python experiments/summarize.py --out tables.md  # ... written to a file
"""
import argparse
import glob
import json
import math
import os
import statistics

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES = os.path.join(ROOT, 'results')
NAME = {'pivot': 'PIVOT', 'adam_chol': 'Adam-Chol', 'adam_cayley': 'Adam-Frame', 'radam': 'RAdam',
        'sgd_chol': 'SGD-Chol'}
DISPLAY = {'cifar8': 'CIFAR-10 patches', 'superconduct': 'Superconduct', 'MiniBooNE': 'MiniBooNE', 'higgs': 'Higgs',
           'cpu_act': 'CPU activity', 'house_16H': 'House 16H', 'eye_movements': 'Eye movements',
           'MiamiHousing2016': 'Miami housing', 'MagicTelescope': 'Magic telescope', 'mnist': 'MNIST',
           'fmnist': 'Fashion-MNIST', 'kmnist': 'Kuzushiji-MNIST'}
DENS = ['superconduct', 'cifar8', 'MiniBooNE', 'higgs', 'cpu_act', 'house_16H', 'eye_movements',
        'MiamiHousing2016', 'MagicTelescope']
CLS = ['mnist', 'fmnist', 'kmnist', 'MiniBooNE', 'higgs', 'eye_movements', 'MagicTelescope']
BASE = ['sgd_chol', 'radam', 'adam_cayley', 'adam_chol']      # baselines of the density table
CLS_BASE = ['radam', 'adam_cayley', 'adam_chol']               # baselines of the classifier table
ABL = [('pivot_noloc', 'Euclidean location'), ('pivot_norot', 'unweighted turns'), ('pivot_notr', 'no transport'),
       ('pivot-c0.01', 'c₀ = 0.01'), ('pivot-c01', 'c₀ = 1'), ('fisher', 'natural gradient')]
ABL_DS = [('superconduct', 'density', 'nll'), ('MiniBooNE', 'density', 'nll'), ('cifar8', 'density', 'nll'),
          ('mnist', 'classifiers', 'err')]
DASH = '—'


# ---------------------------------------------------------------------------------------------- records and selection
def load(grid, ds):
    rs = []
    for f in sorted(glob.glob(os.path.join(RES, grid, ds, '*.json'))):
        r = json.load(open(f))
        r['_name'] = os.path.basename(f)[:-5]
        rs.append(r)
    return rs


def variant(r):
    """method of a run, with the c0 variants of the ablation grid: 'pivot-c0.01_lr1e-2' -> 'pivot-c0.01'"""
    return r['_name'].rsplit('_lr', 1)[0]


def select(rs, metric, lrs=None):
    """per method: the run with the lowest validation value at its best validation epoch"""
    best = {}
    for r in rs:
        if r.get('best') is None or '_from_' in r['_name']:
            continue
        if lrs is not None and not any(abs(r['args']['lr'] - x) < 1e-12 for x in lrs):
            continue
        v = variant(r)
        key = (r['best']['val'][metric], r['best']['val']['nll'])  # ties in the error: lower validation NLL
        if v not in best or key < (best[v]['best']['val'][metric], best[v]['best']['val']['nll']):
            best[v] = r
    return best


def test(r, metric):
    return r['best']['test'][metric]


def first_epoch(r, target, metric='nll'):
    """first evaluated epoch at which the validation value is at most target"""
    return next((h['ep'] for h in r['hist'] if h['val'][metric] <= target), None)


def speedup(rb, rp, metric='nll'):
    """epochs the baseline needs to reach its best validation value / epochs PIVOT needs to reach that value"""
    ep = first_epoch(rp, rb['best']['val'][metric], metric)
    return None if ep is None else rb['best_ep'] / max(ep, 1)


def minus(text):
    """typographic minus sign"""
    return text.replace('-', '\u2212')


def f2(x, nd=2):
    if x is None or not math.isfinite(x):
        return DASH
    return minus(('%.' + str(nd) + 'f') % x)


def table(head, align, rows):
    out = ['| ' + ' | '.join(head) + ' |', '|' + '|'.join(':--' if a == 'l' else '--:' for a in align) + '|']
    out += ['| ' + ' | '.join(r) + ' |' for r in rows]
    return '\n'.join(out)


def bold_best(cells, vals, nd=2):
    """bold every value that equals the best one as displayed"""
    best = f2(min(vals), nd)
    return ['**%s**' % c if c == best else c for c in cells]


# ---------------------------------------------------------------------------------------------------- the tables
def synthetic():
    """one Gaussian with random axes and log-scales equally spaced over [-S/2, S/2]"""
    ref = json.load(open(os.path.join(RES, 'synthetic_mle.json')))
    methods = ['adam_chol', 'adam_cayley', 'radam', 'pivot']
    rows, worst = [], {}
    for d in (8, 32):
        for s in (2, 4, 6, 8):
            tag = 'd%d_s%d' % (d, s)
            sel = select(load('synthetic', tag), 'nll')
            if not all(m in sel for m in methods):
                continue
            mle = ref['synthetic/' + tag]
            cells = []
            for m in methods:
                r = sel[m]
                ex = test(r, 'nll') - mle['test']
                ep = next((h['ep'] for h in r['hist'] if h['val']['nll'] - mle['val'] < 0.01), None)
                worst[m] = max(worst.get(m, -1), ex)
                c = ('< 0.001' if ex < 1e-3 else '%.3f' % ex) + ' · ' + (DASH if ep is None else str(ep))
                cells.append('**%s**' % c if m == 'pivot' else c)
            rows.append([str(d), str(s)] + cells)
    md = table(['d', 'Spread S'] + [NAME[m] for m in methods], 'lr' + 'r' * len(methods), rows)
    return md, worst


def density():
    em_dir = os.path.join(RES, 'em_reference')
    rows, info = [], {}
    for ds in DENS:
        sel = select(load('density', ds), 'nll')
        if not all(m in sel for m in BASE + ['pivot']):
            continue
        vals = [test(sel[m], 'nll') for m in BASE + ['pivot']]
        cells = bold_best([f2(v) for v in vals], vals)
        mb = min(BASE, key=lambda m: test(sel[m], 'nll'))
        gain = test(sel[mb], 'nll') - test(sel['pivot'], 'nll')
        sp = speedup(sel[mb], sel['pivot'])
        emf = os.path.join(em_dir, ds + '.json')
        em = json.load(open(emf))['best']['test'] if os.path.exists(emf) else None
        rows.append([DISPLAY[ds], str(sel['pivot']['d'])] + cells +
                    [minus('%+.2f' % gain), DASH if sp is None else ('%.0f×' % sp if sp >= 10 else '%.1f×' % sp), f2(em)])
        # validation NLL at epoch 100, and how soon PIVOT reaches the best value of each Adam baseline
        at100 = {m: next((h['val']['nll'] for h in sel[m]['hist'] if h['ep'] == 100), math.inf)
                 for m in BASE + ['pivot']}
        info[ds] = dict(gain=gain, speedup=sp, best_baseline=mb, lead100=min(at100, key=at100.get) == 'pivot',
                        reach=[first_epoch(sel['pivot'], sel[m]['best']['val']['nll']) for m in CLS_BASE],
                        best_eps=[sel[m]['best_ep'] for m in BASE])
    md = table(['Data set', 'd'] + [NAME[m] for m in BASE + ['pivot']] + ['Gain', 'Speed-up', 'EM'],
               'lr' + 'r' * 8, rows)
    return md, info


def classifiers():
    rows, rels = [], {}
    for ds in CLS:
        sel = select(load('classifiers', ds), 'err')
        if not all(m in sel for m in CLS_BASE + ['pivot']):
            continue
        vals = [100 * test(sel[m], 'err') for m in CLS_BASE + ['pivot']]
        cells = bold_best([f2(v) for v in vals], vals)
        bo = min(vals[:-1])
        rel = 100 * (bo - vals[-1]) / bo
        rels[ds] = rel
        rows.append([DISPLAY[ds]] + cells + [minus('%+.1f %%' % rel)])
    md = table(['Data set'] + [NAME[m] for m in CLS_BASE + ['pivot']] + ['Rel.'], 'l' + 'r' * 5, rows)
    return md, rels


def ablations():
    base = {}
    for ds, grid, metric in ABL_DS:
        sel = select(load(grid, ds), metric)  # the run of PIVOT in the main tables
        base[ds] = sel.get('pivot')
    if not any(base.values()):
        return None

    def cell(ds, metric, r):
        if r is None:
            return DASH
        return f2(100 * test(r, metric)) + ' %' if metric == 'err' else f2(test(r, metric))
    rows = [['**PIVOT**'] + ['**%s**' % cell(ds, m, base[ds]) for ds, _, m in ABL_DS]]
    n = 0
    for v, label in ABL:
        cells = []
        for ds, grid, metric in ABL_DS:
            r = select(load('density_ablation', ds), metric).get(v)
            if r is None or base[ds] is None:
                cells.append(DASH)
                continue
            n += 1
            if metric == 'err':
                cells.append(minus('%+.1f %%' % (100 * (test(r, metric) - test(base[ds], metric))
                                                  / test(base[ds], metric))))
            else:
                cells.append(minus('%+.2f' % (test(r, metric) - test(base[ds], metric))))
        rows.append([label] + cells)
    if n == 0:
        return None
    return table(['Variant'] + [DISPLAY[ds] for ds, _, _ in ABL_DS], 'l' + 'r' * len(ABL_DS), rows)


def constant_lr():
    """noise floor: mean excess test NLL over the maximum-likelihood fit in the last 500 epochs"""
    mle = json.load(open(os.path.join(RES, 'synthetic_mle.json')))['constant_lr/d32_s6']['test']
    B, D = 256, 560
    methods = ['adam_chol', 'adam_cayley', 'radam', 'pivot']
    fl = {}
    for grid in ('constant_lr', 'constant_lr_iid'):
        for r in load(grid, 'd32_s6'):
            ex = [h['test']['nll'] - mle for h in r['hist']][-50:]
            fl[(grid, variant(r), r['args']['lr'])] = statistics.mean(ex)
    if not fl:
        return None, {}
    lrs = sorted({k[2] for k in fl})
    rows = []
    for lr in lrs:
        cells = [f2(fl.get(('constant_lr', m, lr)), 4) for m in methods]
        cells.append(f2(fl.get(('constant_lr_iid', 'pivot', lr)), 4))
        th = lr / (2 * math.sqrt(B)) * D / (2 - lr * math.sqrt(B)) if lr * math.sqrt(B) < 2 else None
        cells.append(f2(th, 4) if ('constant_lr_iid', 'pivot', lr) in fl else DASH)
        rows.append(['%g' % lr] + cells)
    md = table(['Step size'] + [NAME[m] for m in methods] + ['PIVOT, i.i.d.', 'Theory, i.i.d.'], 'l' + 'r' * 6, rows)
    return md, fl


def restarts():
    """each method restarted from the state of the other at epoch 200 or 500 (fresh optimizer and schedule)"""
    rows = []
    for ds in ('eye_movements', 'MiamiHousing2016'):
        rs = {r['_name']: r for r in load('restarts', ds)}
        chol = next((r for n, r in rs.items() if n.startswith('adam_chol_lr') and '_from_' not in n), None)
        piv = next((r for n, r in rs.items() if n.startswith('pivot_lr') and '_from_' not in n), None)
        if chol is None or piv is None:
            continue
        target = chol['best']['val']['nll']
        order = [(chol, 'Adam-Chol', DASH), (piv, 'PIVOT', DASH)]
        for n in sorted(rs):
            if '_from_' in n:
                who, start = n.split('_from_')
                m = who.rsplit('_lr', 1)[0]
                src, ep = start[:-3], start[-3:]
                order.append((rs[n], NAME[m], '%s, epoch %s' % (NAME[src], ep)))
        for i, (r, who, start) in enumerate(order):
            reach = first_epoch(r, target)
            rows.append([DISPLAY[ds] if i == 0 else '', who, start, '%g' % r['args']['lr'],
                         f2(r['best']['val']['nll'], 3), f2(r['best']['test']['nll'], 3),
                         DASH if reach is None else str(reach)])
    if not rows:
        return None
    return table(['Data set', 'Method', 'Restarted from', 'Step size', 'Val. NLL', 'Test NLL', 'Reach'],
                 'lllrrrr', rows)


def markdown():
    parts = []
    md, _ = synthetic()
    parts += ['### One Gaussian', 'Excess test NLL over the maximum-likelihood fit (nats) · first epoch within 0.01 nats '
              'of the fit on validation data.', md]
    md, _ = density()
    parts += ['### Mixture densities', 'Test NLL (nats). Gain: best baseline minus PIVOT. Speed-up: epochs the best '
              'baseline needs to reach its best validation NLL over the epochs PIVOT needs to reach it. EM: expectation '
              'maximization from the same start.', md]
    md, _ = classifiers()
    parts += ['### Mixture classifiers', 'Test error (%). Rel.: reduction of the error of the best baseline by PIVOT.',
              md]
    md = ablations()
    if md:
        parts += ['### Ablations', 'First row: test NLL (test error for MNIST) of PIVOT. Other rows: change when one '
                  'part is replaced. Every variant selects its step size from {0.01, 0.03, 0.1}, unweighted turns also '
                  'from 0.003 (and 0.001 on CIFAR-10 patches), the natural gradient from nine values between 0.001 '
                  'and 10, with the mixture weights at step size 0.1 above 0.1.', md]
    md, _ = constant_lr()
    if md:
        parts += ['### Constant step sizes', 'One Gaussian in d = 32 with log-scales spread over [−3, 3]: mean excess '
                  'test NLL over the maximum-likelihood fit in the last 500 of 2000 epochs, minibatches reshuffled '
                  'every epoch (first four columns) or drawn i.i.d.', md]
    md = restarts()
    if md:
        parts += ['### Restarts', 'Each method restarted from the state of the other with a fresh optimizer and '
                  'schedule: on Eye movements at the selected step sizes, on Miami housing at step size 0.03, where '
                  'PIVOT also ends in a worse basin (at its selected step size 0.1 it has the lowest validation NLL '
                  'there). Reach: first epoch after the restart at which the validation NLL is at most the best value '
                  'of Adam-Chol.', md]
    return '\n\n'.join(parts) + '\n'


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--out', default=None)
    a = ap.parse_args()
    text = markdown()
    if a.out:
        open(a.out, 'w').write(text)
    else:
        print(text)
