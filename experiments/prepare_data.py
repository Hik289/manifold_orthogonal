"""Download the data sets of the paper and store them as .npz files under $PIVOT_DATA (default: data/).

tabular/<name>.npz : X (n, d), y (n,), kind in {reg, cls}; numerical features of the OpenML data set, rows with
                     missing values dropped (mixture densities and mixture classifiers)
images/<name>.npz  : Xtr, ytr, Xte, yte, uint8 images of MNIST, Fashion-MNIST and Kuzushiji-MNIST (classifiers)
patches/cifar8.npz : 8x8 grayscale patches of CIFAR-10 without their mean, 63 dimensions (mixture density)
The synthetic Gaussians are generated when they are loaded and need no download.
usage: python experiments/prepare_data.py [tabular] [images] [patches]
"""
import os, subprocess, sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.environ.get('PIVOT_DATA', os.path.join(os.path.dirname(HERE), 'data'))
CACHE = os.path.join(ROOT, 'cache')

# name -> OpenML id, kind
OPENML = {
    'superconduct': (43174, 'reg'),
    'cpu_act': (197, 'reg'),
    'house_16H': (574, 'reg'),
    'MiamiHousing2016': (43093, 'reg'),
    'MiniBooNE': (41150, 'cls'),
    'higgs': (23512, 'cls'),
    'MagicTelescope': (1120, 'cls'),
    'eye_movements': (1044, 'cls'),
}


def tabular():
    from sklearn.datasets import fetch_openml
    os.makedirs(os.path.join(ROOT, 'tabular'), exist_ok=True)
    for name, (did, kind) in OPENML.items():
        out = os.path.join(ROOT, 'tabular', name + '.npz')
        if os.path.exists(out):
            print(name, 'exists')
            continue
        d = fetch_openml(data_id=did, as_frame=True, data_home=CACHE, parser='auto')
        X = d.data.select_dtypes(include=[np.number]).to_numpy(dtype=np.float64)
        if kind == 'reg':
            y = np.asarray(d.target, dtype=np.float64)
        else:
            _, y = np.unique(np.asarray(d.target).astype(str), return_inverse=True)
        ok = np.isfinite(X).all(1) & (np.isfinite(y) if kind == 'reg' else True)
        X, y = X[ok], y[ok]
        X = X[:, X.std(0) > 0]
        np.savez_compressed(out, X=X, y=y, kind=kind)
        print(name, X.shape, kind, flush=True)


def images():
    import torchvision.datasets as V
    os.makedirs(os.path.join(ROOT, 'images'), exist_ok=True)
    for name, cls in [('mnist', V.MNIST), ('fmnist', V.FashionMNIST), ('kmnist', V.KMNIST)]:
        out = os.path.join(ROOT, 'images', name + '.npz')
        if os.path.exists(out):
            print(name, 'exists')
            continue
        tr = cls(os.path.join(CACHE, name), train=True, download=True)
        te = cls(os.path.join(CACHE, name), train=False, download=True)
        np.savez_compressed(out, Xtr=tr.data.numpy(), ytr=tr.targets.numpy(), Xte=te.data.numpy(),
                            yte=te.targets.numpy())
        print(name, tuple(tr.data.shape), tuple(te.data.shape), flush=True)


def patches():
    import torchvision.datasets as V
    out = os.path.join(ROOT, 'patches', 'cifar8.npz')
    if os.path.exists(out):
        print('cifar8 exists')
        return
    V.CIFAR10(os.path.join(CACHE, 'cifar10'), train=True, download=True)
    src = os.path.join(CACHE, 'cifar10', 'cifar-10-batches-py')
    subprocess.run([sys.executable, os.path.join(HERE, 'prepare_patches.py'), src, out], check=True)


if __name__ == '__main__':
    what = sys.argv[1:] or ['tabular', 'images', 'patches']
    for w in what:
        {'tabular': tabular, 'images': images, 'patches': patches}[w]()
