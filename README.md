<div align="center">

<h1>PIVOT: Adaptive Optimization of Principal Axes<br>in Standard-Error Units</h1>

<p>
  <b>Anonymous Authors</b><br>
  <i>Under review at ICML 2027</i>
</p>

<p>
  <a href="#installation"><img alt="Python 3.9+" src="https://img.shields.io/badge/Python-3.9%2B-3776AB?logo=python&logoColor=white"></a>
  <a href="#installation"><img alt="PyTorch 2.0+" src="https://img.shields.io/badge/PyTorch-2.0%2B-EE4C2C?logo=pytorch&logoColor=white"></a>
  <a href="https://github.com/Hik289/manifold_orthogonal/actions/workflows/ci.yml"><img alt="Tests" src="https://github.com/Hik289/manifold_orthogonal/actions/workflows/ci.yml/badge.svg"></a>
  <a href="LICENSE"><img alt="License: MIT" src="https://img.shields.io/badge/License-MIT-6e7781"></a>
  <a href="#theory"><img alt="Theory: 200-page appendix" src="https://img.shields.io/badge/Theory-full%20proofs-1f77b4"></a>
</p>

<p>
  <a href="#overview"><b>Overview</b></a> &nbsp;·&nbsp;
  <a href="#method"><b>Method</b></a> &nbsp;·&nbsp;
  <a href="#theory"><b>Theory</b></a> &nbsp;·&nbsp;
  <a href="#results"><b>Results</b></a> &nbsp;·&nbsp;
  <a href="#getting-started"><b>Getting Started</b></a> &nbsp;·&nbsp;
  <a href="#reproducing-the-paper"><b>Reproduction</b></a> &nbsp;·&nbsp;
  <a href="#citation"><b>Citation</b></a>
</p>

</div>

<p align="center">
  <img src="assets/pivot_overview.png" width="100%" alt="Three panels. (1) An elongated and a nearly round Gaussian with their principal axes; a shaded wedge shows one standard error of the angle of the axes from 20 draws: plus or minus 2 degrees for the elongated Gaussian and plus or minus 43 degrees for the nearly round one. The standard errors from n draws are sigma_i over root n for a location, one over root 2n for a log-scale and one over 2 root n sinh Delta for an angle. (2) Heat maps of the Fisher information of a Gaussian in three dimensions: dense, spanning three decades, with Adam's condition number 8367, in the coordinates of a Cholesky factor; the identity, with condition number 1, in standard-error coordinates. (3) Excess validation negative log-likelihood of one Gaussian in 32 dimensions with log-scale spread 8 over 2000 epochs: PIVOT reaches the maximum-likelihood fit within about 150 epochs, while Adam on a Cholesky factor, Adam on a fixed frame and Riemannian Adam end 2 to 6 nats above it.">
</p>
<p align="center"><sub><b>Figure 1. PIVOT at a glance.</b> <b>(1)</b> From <i>n</i> draws, the angle between two principal axes is known to ±1/(2√<i>n</i> sinh Δ) radians, where Δ is the gap between their log standard deviations: precisely for an elongated Gaussian, hardly at all for a round one. <b>(2)</b> Measured in these standard errors, the Fisher information of a Gaussian is the identity; in the coordinates of a Cholesky factor it spans orders of magnitude. <b>(3)</b> Adam in standard-error units (PIVOT) fits one Gaussian in 32 dimensions in a fraction of the epochs that Adam needs in the usual coordinates, and ends at the maximum-likelihood fit.</sub></p>

> **TL;DR.** PIVOT runs Adam on the location, the principal axes and the log-scales of every Gaussian component,
> with every coordinate measured in its own standard error. In these units the Fisher information is the identity
> and the gradient noise is white, so Adam's second moments turn its step into a natural-gradient step, every step
> moves the Gaussian by a bounded Kullback–Leibler divergence, and the iterates commute with rotations, rescalings,
> translations and relabellings of the axes of the data.

## Overview

Gaussian components with full covariances are the building blocks of mixture densities, mixture classifiers,
radial basis networks, Gaussian splats and full-covariance variational posteriors. When such a model is trained by
minibatch gradients, its components are trained by Adam on a parametrization of the covariance: a Cholesky factor,
or a rotation and log-scales. A coordinate of such a parametrization has no fixed statistical meaning. Turning a
Gaussian whose axes have standard deviations in the ratio 20 : 1 by 0.01 radians changes it by 2·10⁻² nats, while the
same turn of two nearly equal axes changes it by 2·10⁻⁶ nats. Adam gives both turns the same step.

Classical statistics knows the right unit for every parameter of a Gaussian: its standard error. From *n* draws, a
location along axis *i* is known to σᵢ/√*n*, a log-scale to 1/√(2*n*), and the angle between axes *i* and *j* to
1/(2√*n* |sinh(sᵢ − sⱼ)|). **PIVOT** measures every coordinate of a step in these units, runs Adam there and maps the
step back to the location, the axes and the log-scales.

- **Natural gradient from Adam.** In standard-error coordinates the Fisher information is the identity and the score
  of every observation has identity covariance, so Adam's second moments are one scalar and its step is a natural
  gradient step, at the cost of Adam.
- **Bounded steps.** A step of size η moves every coordinate by at most C<sub>β</sub>η standard errors, and the
  Gaussian by at most ½DC<sub>β</sub>²η² nats, whatever its shape and whatever the units of the data.
- **Equivariance.** The iterates commute with rotations, rescalings, translations and signed permutations of the
  axes, so the units and the orientation of the data do not matter.
- **Drop-in.** `PIVOT` is a `torch.optim.Optimizer` for parameters `(mu, R, s)` with
  Σ = R diag(e<sup>2s</sup>) Rᵀ; any other parameter goes to the optimizer of your choice. A step costs O(d³) per
  component, as for any method that keeps the axes on SO(d).

<!-- RESULTS-SUMMARY -->

## Method

**Standard-error coordinates.** A Gaussian component has a location $`\mu\in\mathbb R^d`$, principal axes
$`R\in\mathrm{SO}(d)`$ and log standard deviations $`s\in\mathbb R^d`$, with
$`\Sigma=R\,\mathrm{diag}(e^{2s})R^\top`$. A tangent vector $`(\delta\mu,R\Omega,\delta s)`$, with $`\Omega`$ skew,
has the standard-error coordinates

```math
\xi=e^{-s}\odot R^\top\delta\mu,\qquad \zeta=\sqrt2\,\delta s,\qquad
\varphi_{ij}=c_{ij}\,\Omega_{ij},\quad c_{ij}=\sqrt{4\sinh^2(s_i-s_j)+c_0^2},\quad i<j,
```

in which the Fisher information is $`\Vert\xi\Vert^2+\Vert\zeta\Vert^2+\Vert\varphi\Vert^2`$ for $`c_0=0`$. The floor
$`c_0=0.1`$ caps the turn rate of nearly equal axes, whose angle the data do not identify.

**One iteration.** Backpropagation gives $`g_\mu`$, $`G_R`$ and $`g_s`$. With $`M=R^\top G_R`$, PIVOT forms the
gradient in standard-error units, takes an Adam step there and maps it back:

```math
\begin{aligned}
\text{gradient}\qquad & \gamma=\bigl(e^{s}\odot R^\top g_\mu,\;\; g_s/\sqrt2,\;\; (M_{ij}-M_{ji})/c_{ij}\bigr)\\[3pt]
\text{Adam}\qquad & \delta u=(\delta\xi,\delta\zeta,\delta\varphi)=-\eta\,\hat m/(\sqrt{\hat v}+\epsilon)\\[3pt]
\text{step}\qquad & \mu\leftarrow\mu+R\,(e^{s}\odot\delta\xi),\qquad s\leftarrow s+\delta\zeta/\sqrt2,\qquad
R\leftarrow R\,\mathrm{cay}(\Omega),\quad \Omega_{ij}=\delta\varphi_{ij}/c_{ij}\\[3pt]
\text{transport}\qquad & m_\xi\leftarrow e^{s'}\odot Q^\top(e^{-s}\odot m_\xi),\qquad
v_\xi\leftarrow e^{2s'}\odot(Q\circ Q)^\top(e^{-2s}\odot v_\xi),\qquad Q=\mathrm{cay}(\Omega)
\end{aligned}
```

The moments of the location are carried to the turned and rescaled frame; those of the log-scales and of the turns
need no correction. A turn is capped at one radian per step and the axes are re-orthonormalized every 50 steps.

**Baselines.** `python -m pivot.train --method ...` implements every method of the paper on the same models:
`adam_chol` (Adam on a Cholesky factor of the precision), `sgd_chol` (SGD with Nesterov momentum on the same
factor), `adam_cayley` (Adam on the entries of a skew matrix that turns a fixed frame), `radam` (Riemannian Adam on
SO(d) with one second moment per rotation) and `pivot`, as well as the ablations `pivot_noloc`, `pivot_norot`,
`pivot_notr` and `fisher` (natural-gradient SGD with momentum in the same coordinates).

## Theory

Every statement is proved in the appendix of the paper. The table compares the coordinate systems of the
experiments, all trained by Adam. The row for d = 32 is for one Gaussian with log-scales equally spaced on [−3, 3]
and random axes, where κ(Σ) = 1.6·10⁵.

| | Adam, Cholesky | Adam, fixed frame | Riemannian Adam | **PIVOT** |
| :-- | :-: | :-: | :-: | :-: |
| Fisher information | dense | Σ⁻¹, 2I, 4 sinh²Δᵢⱼ | Σ⁻¹, 2I, 4 sinh²Δᵢⱼ | **I** |
| Condition number of Adam's step, κ<sub>A</sub> | ≈ κ(Σ) | ≥ sinh Δ / sinh δ | ≥ sinh²Δ / sinh²δ | **1** |
| κ<sub>A</sub> for d = 32 | 1.9·10⁵ | 9.8·10⁵ | 1.1·10⁶ | **1** |
| KL of one step grows with | the units of the data | Σᵢ﹤ⱼ sinh²Δᵢⱼ | sinh²Δ | **nothing** (≤ ½DC<sub>β</sub>²η²) |
| Commutes with | translations | translations | translations | **similarities, signed permutations** |

<sub>Δ and δ are the largest and smallest gaps between log-scales; D = d(d+3)/2 is the number of parameters of one
Gaussian and C<sub>β</sub> = (1−β₁)/√((1−β₂)(1−β₁²/β₂)) bounds the entries of an Adam direction.</sub>

- **White scores.** At the data-generating Gaussian, the score of one observation in standard-error coordinates is
  $`(z,(z\odot z-\mathbf 1)/\sqrt2,(-\mathrm{sign}(\Delta_{ij})z_iz_j)_{i<j})`$ with $`z`$ standard normal: its
  covariance is the identity, which also gives the classical asymptotic law of sample eigenvectors.
- **Mixtures.** For a mixture, the Fisher block of components *k* and *l* differs from
  $`\pi_k I`$ (or 0) by at most a constant times $`\sqrt{\pi_k\pi_l}(\epsilon_k\epsilon_l)^{1/4}`$, where
  $`\epsilon_k`$ is the overlap of component *k* with the others.
- **Noise at matched speed.** In the linear model near a minimizer, at the same slowest contraction rate, Adam in
  coordinates with Fisher diagonal F leaves a stationary excess loss larger than PIVOT's by the factor
  $`\frac1D\sum_i\sqrt{F_{ii}/\min_jF_{jj}}`$: 66 for the rotations of the Gaussian above.
- **Convergence.** Under smoothness of the loss in the chart of every step and bounded gradient noise, PIVOT reaches
  stationarity at the rate $`O(\log T/\sqrt T)`$ of Adam.

## Results

Every model is trained once for 2000 epochs; the learning rate of every method is selected from four values on
validation data, and test values are read at the epoch of the best validation value.

### One Gaussian

One Gaussian in d = 32 with random axes and log-scales equally spaced over [−S/2, S/2], fitted to 2000 draws.
Each cell gives the excess test NLL over the maximum-likelihood fit (nats) and the first epoch at which the
validation NLL is within 0.01 nats of the fit (— : not within 2000 epochs).

| Spread S of the log-scales | Adam, Cholesky | Adam, fixed frame | Riemannian Adam | **PIVOT** |
|:--|--:|--:|--:|--:|
| 2 | < 0.001 · 1250 | < 0.001 · 1050 | 0.002 · 1200 | **< 0.001 · 50** |
| 4 | < 0.001 · 1050 | 0.029 · — | 0.030 · — | **< 0.001 · 150** |
| 6 | 0.002 · 2000 | 0.213 · — | 0.527 · — | **< 0.001 · 150** |
| 8 | 2.142 · — | 2.866 · — | 5.531 · — | **< 0.001 · 150** |

PIVOT selects the same learning rate at every spread and reaches the fit by epoch 150; the baselines slow down as
the spread grows, as the condition numbers in the theory table predict.

<!-- RESULTS -->

## Getting Started

### Installation

```bash
git clone https://github.com/Hik289/manifold_orthogonal.git
cd manifold_orthogonal
python -m venv .venv && source .venv/bin/activate
python -m pip install -e ".[experiments,test]"
```

`pip install -e .` alone installs the optimizer with its two dependencies, PyTorch and NumPy. The `experiments`
extra adds scikit-learn, pandas and torchvision for the data.

### Quick start

PIVOT optimizes Gaussian components stored as leaf tensors `mu` (K, d), `R` (K, d, d) with orthonormal columns of
determinant one, and `s` (K, d), with Σₖ = Rₖ diag(e<sup>2sₖ</sup>) Rₖᵀ. Build the covariance from them in the
forward pass and pass them to `PIVOT` as one group; every other parameter goes to another optimizer.
[`examples/quickstart.py`](examples/quickstart.py) fits a mixture of three elongated Gaussians in eight dimensions in a
few seconds on a CPU.

```python
import math, torch
from pivot import PIVOT

K, d = 8, 16
mu = torch.randn(K, d).requires_grad_()                                       # locations
R = torch.linalg.qr(torch.randn(K, d, d))[0]                                  # principal axes
R[torch.linalg.det(R) < 0, :, 0] *= -1                                        # ... in SO(d)
R.requires_grad_()
s = torch.zeros(K, d, requires_grad=True)                                     # log standard deviations
logits = torch.zeros(K, requires_grad=True)                                   # mixture weights

def nll(x):                                                                   # mixture of K Gaussians
    z = torch.exp(-s) * torch.einsum('nkd,kde->nke', x[:, None] - mu, R)      # whitened coordinates
    lp = -0.5 * (z * z).sum(-1) - s.sum(-1) - 0.5 * d * math.log(2 * math.pi)
    return -torch.logsumexp(lp + torch.log_softmax(logits, 0), 1).mean()

opt = PIVOT([dict(mu=mu, R=R, s=s)], lr=1e-2)                                 # Gaussians, in standard errors
opt_w = torch.optim.Adam([logits], lr=1e-2)                                   # everything else
for x in loader:
    opt.zero_grad(); opt_w.zero_grad()
    nll(x).backward()
    opt.step(); opt_w.step()
```

The package also provides the models of the paper: `pivot.GaussMix(X, y, classes, K, 'pa')` is a mixture density
(`classes=1`) or a mixture classifier, and `model.prims.pivot_group()` returns its group for PIVOT. The command
`python -m pivot.train --task gmm --data MiniBooNE --K 8 --method pivot --lr 1e-2 --out run.json` trains one model and
writes its learning curves.

### Tests

```bash
python -m pytest tests -q
```

The 7 tests run in a few seconds on a CPU. They check that

- the closed-form gradient in standard-error units equals the autograd gradient through the step map;
- the Hessian of the Kullback–Leibler divergence in standard-error coordinates is the identity;
- the closed-form score has identity covariance and equals the autograd score;
- a planar turn by angle *a* costs exactly 2 sinh²Δ sin²*a* nats;
- the first step of PIVOT moves every coordinate by the step size in standard errors;
- PIVOT commutes with a rotation, a rescaling and a translation of the data combined with a signed permutation of the
  axes, for c₀ = 0 and c₀ = 0.1;
- PIVOT and Riemannian Adam fit a mixture and keep the axes orthonormal.

## Reproducing the Paper

```bash
python experiments/prepare_data.py          # OpenML and torchvision data sets -> data/
bash scripts/reproduce_synthetic.sh         # one Gaussian: 128 runs
bash scripts/reproduce_density.sh           # mixture densities: 180 + 56 runs, EM reference
bash scripts/reproduce_classifiers.sh       # mixture classifiers: 112 runs
bash scripts/reproduce_mechanism.sh         # constant step sizes, gradient noise, condition numbers, cost
python experiments/summarize.py             # every result table, recomputed from results/
```

Every run is one line of a job list in [`experiments/jobs/`](experiments/jobs), of the form
`results/<grid>/<data>/<run>.json <arguments of pivot.train>`. [`experiments/run_jobs.py`](experiments/run_jobs.py)
runs a list with `WORKERS` single-threaded CPU processes (8 by default) from the root of the repository and skips
every run whose record exists, so an interrupted grid resumes where it stopped.

| Experiment | Job list | Runs | Grid |
| :-- | :-- | --: | :-- |
| One Gaussian | `synthetic.txt` | 128 | d ∈ {8, 32} × spread ∈ {2, 4, 6, 8} × 4 methods × 4 step sizes |
| Mixture densities | `density.txt` | 180 | 9 data sets × 5 methods × 4 step sizes |
| Ablations | `density_ablation.txt` | 56 | 4 data sets × 7 variants |
| Mixture classifiers | `classifiers.txt` | 112 | 7 data sets × 4 methods × 4 step sizes |
| Constant step sizes | `constant_lr*.txt` | 48 | 4 methods × 6 step sizes, reshuffled and i.i.d. minibatches |

- **Records.** [`results/`](results) holds the JSON record of every run: its arguments, its learning curves every 20
  epochs (10 for constant step sizes), the epoch of the best validation value and diagnostics such as the spread of
  the log-scales and how often the turn cap binds. `experiments/summarize.py` applies the selection rule of the paper
  (step size and epoch on validation data) to these records.
- **Data.** The data sets are downloaded by `experiments/prepare_data.py` and are not tracked (see
  [`data/DATA_INSTRUCTIONS.md`](data/DATA_INSTRUCTIONS.md)).

## Repository Structure

```text
.
├── src/pivot/
│   ├── optim.py           # PIVOT and Riemannian Adam on SO(d); Cayley map, re-orthonormalization
│   ├── prims.py           # Gaussian components in principal-axis, fixed-frame and Cholesky form
│   ├── models.py          # mixture densities and mixture classifiers, k-means starts
│   ├── data.py            # data loaders and preprocessing, synthetic Gaussians
│   └── train.py           # training entry point (python -m pivot.train)
├── experiments/
│   ├── jobs/              # job lists of every grid in the paper
│   ├── run_jobs.py        # parallel CPU runner, resumable
│   ├── prepare_data.py    # downloads the data sets
│   ├── em_reference.py    # EM on the same splits and starts
│   ├── gradient_noise.py  # second moments of minibatch gradients in three coordinate systems
│   ├── fisher_kappa.py    # condition numbers of Adam's step
│   ├── bench.py           # cost per step
│   └── summarize.py       # result tables from the records in results/
├── results/               # one JSON record per run
├── scripts/               # reproduction entry points
├── examples/quickstart.py
├── tests/
├── assets/                # README figures
├── data/DATA_INSTRUCTIONS.md
├── pyproject.toml
└── requirements.txt
```

## Citation

If you find PIVOT useful in your research, please cite:

```bibtex
@misc{pivot2027,
  title  = {{PIVOT}: Adaptive Optimization of Principal Axes in Standard-Error Units},
  author = {{Anonymous Authors}},
  year   = {2027},
  note   = {Under review at the International Conference on Machine Learning (ICML)}
}
```

## License

This repository is released under the [MIT License](LICENSE).
