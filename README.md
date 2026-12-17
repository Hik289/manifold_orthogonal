<div align="center">

<h1>PIVOT: Adaptive Optimization of Principal Axes in Standard-Error Units</h1>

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
  <img src="assets/pivot_overview.png" width="100%" alt="A blue bowl, the hyperboloid formed by the planar Gaussians with a fixed mean and determinant under the Fisher metric dℓ² = dΔ² + 4 sinh²(Δ) dα², between two insets. On the bowl, two purple arrows stand for the same step |δφ12|: the one at the rim is labelled smaller turn, the one near the bottom larger turn, and a dashed orange arc along the rim marks the excess turn. Left inset: one and the same angle spans a short arc where the gap between the log-scales is small and a long arc where it is large, since c12 = 2 sinh Δ and |δℓ| = c12 |δα|. Below it, the step of Adam in standard-error units: M = RᵀG_R, γ_φ,12 = (M12 − M21)/c12 and δφ12 = −η Adam(γ_φ,12). Right inset: the Cayley rotation on the unit circle, with ω = δφ12/c12, R′ = R cay(Ω) and α − α′ = 2 arctan(ω/2); the line from −r1 to the tip of ω meets the circle at the new axis r1′.">
</p>
<p align="center"><sub><b>Figure 1. PIVOT measures a turn by how far it moves the Gaussian, not by its angle.</b> Planar Gaussians with a given mean and determinant form a hyperboloid ℍ under the Fisher metric. Height shows the gap Δ between the log-scales, direction the angle α of the axes; the round Gaussian is at the bottom. <i>Left:</i> a turn by δα covers a length c<sub>12</sub>|δα| that grows with the gap. <i>Centre, not to scale:</i> PIVOT sets this length, so a step δφ<sub>12</sub> (purple) is a larger turn near the bottom than near the rim, where an equal turn would overshoot (orange). <i>Right:</i> the Cayley map makes ω = δφ<sub>12</sub>/c<sub>12</sub> an exact rotation; the line from −r<sub>1</sub> to the tip of ω meets the circle at the new axis r<sub>1</sub>′.</sub></p>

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

### Results at a glance

- **One Gaussian.** PIVOT ends within 0.001 nats of the maximum-likelihood fit at every spread of the log-scales, in 8 and in 32 dimensions; the best baseline, Adam-Chol, ends up to 2.14 nats above it.
- **Noise.** At a constant step size of 10⁻³, PIVOT settles 0.0008 nats above the fit and Adam on a Cholesky factor 0.065 nats above it, 77 times higher; with i.i.d. minibatches the floor of PIVOT is 0.0089 nats, where the theory predicts 0.0088.
- **Mixture densities.** PIVOT has the lowest validation NLL of all methods at epoch 100 on 7 of 9 data sets and reaches the final NLL of the best baseline up to 98 times sooner. Its final test NLL is the best or within 0.05 nats of the best on 8 of 9 data sets; on Eye movements it ends in a worse local optimum, which it avoids when restarted from the state of Adam after 200 epochs (below).
- **Mixture classifiers.** PIVOT has the lowest test error on 4 of 7 data sets, at most 2.7 % above the best baseline on the others and 4.7 % below it on MiniBooNE; the conditional likelihood does not see the directions that standard-error units whiten, as the theory predicts.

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
need no correction. Each entry of the location direction is clipped at $C_\beta=(1-\beta_1)/\sqrt{(1-\beta_2)(1-\beta_1^2/\beta_2)}$
(7.27 for the default betas), the bound that Adam's direction obeys in fixed coordinates. A turn is capped at one radian
per step, and the axes are re-orthonormalized every 50 steps. Both act rarely: the cap only at the largest learning rate
and the clip only in the classifiers and on CIFAR-10 patches, each on fewer than one coordinate in 10,000.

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
| Fisher information | dense blocks | Σ⁻¹, 2I, 4 sinh²Δᵢⱼ | Σ⁻¹, 2I, 4 sinh²Δᵢⱼ | **I** |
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
  $`\pi_k I`$ (or 0) by at most $`\sqrt{15\,\pi_k\pi_l}\,(\epsilon_k\epsilon_l)^{1/4}`$ in operator norm, where
  $`\epsilon_k`$ is the overlap of component *k* with the others.
- **Noise at matched speed.** In the linear model near a minimizer, at the same slowest contraction rate, Adam in
  coordinates with Fisher diagonal F leaves a stationary excess loss larger than PIVOT's by the factor
  $`\frac1D\sum_i\sqrt{F_{ii}/\min_jF_{jj}}`$: 66 for the rotations of the Gaussian above.
- **Efficiency.** With steps $`1/(k\sqrt B)`$, the iterate of PIVOT in the same linear model is exactly the
  maximum-likelihood estimate from the $`kB`$ draws it has seen; Adam in coordinates with diagonal F needs more than
  $`(1+\bar r(F))/4`$ times as many draws for the same accuracy, where $`\bar r(F)`$ is the factor above (16.7 for the
  rotations of the Gaussian above).
- **Data that are not Gaussian.** Under an elliptical law with kurtosis parameter $`\kappa_e`$ (for example a
  multivariate *t* law), the Gaussian loss keeps its optimum and its curvature, and the gradient noise keeps one scale per
  block: $`1`$, $`1+\tfrac32\kappa_e`$ and $`1+\kappa_e`$ for locations, log-scales and turns.
- **Classifiers see less.** For a mixture classifier, the Fisher information of the conditional likelihood is dominated by
  that of the joint likelihood and has rank at most $`(K-1)(D+1)`$, so no coordinates make its noise white.
- **Convergence.** Under smoothness of the loss in the chart of every step and bounded gradient noise, PIVOT reaches
  stationarity at the rate $`O(\log T/\sqrt T)`$ of Adam.

## Results

Every model is trained once for 2000 epochs; the learning rate of every method is selected from four values on
validation data, and test values are read at the epoch of the best validation value.

<p align="center">
  <img src="assets/pivot_results.png" width="100%" alt="Three panels. (1) One Gaussian in 32 dimensions: excess test negative log-likelihood over the maximum-likelihood fit against the spread of the log-scales; PIVOT stays within 0.001 nats at every spread while the baselines rise to several nats. (2) Excess test NLL at a constant learning rate against the learning rate: PIVOT settles up to 77 times closer to the fit than Adam on a Cholesky factor, and its floor with i.i.d. minibatches lies on the line that the theory predicts. (3) Validation NLL of a mixture of eight Gaussians on 8 by 8 patches of CIFAR-10 images (63 dimensions) over 2000 epochs: PIVOT falls below the EM reference within about 60 epochs and reaches the final value of Adam on a Cholesky factor 33 times sooner.">
</p>
<p align="center"><sub><b>Figure 2. Results.</b> <b>(1)</b> One Gaussian in 32 dimensions: excess test NLL over the maximum-likelihood fit against the spread of the log-scales. <b>(2)</b> Constant learning rates: the noise floor of every method; hollow, PIVOT with i.i.d. minibatches, on the dotted floor that the theory predicts. <b>(3)</b> Validation NLL of a mixture of eight Gaussians on CIFAR-10 patches; dotted, EM from the same start.</sub></p>

### One Gaussian

Excess test NLL over the maximum-likelihood fit (nats) · first epoch within 0.01 nats of the fit on validation data.

| d | Spread S | Adam-Chol | Adam-Frame | RAdam | PIVOT |
|:--|--:|--:|--:|--:|--:|
| 8 | 2 | < 0.001 · 50 | < 0.001 · 1050 | 0.005 · 50 | **< 0.001 · 50** |
| 8 | 4 | < 0.001 · 350 | < 0.001 · 600 | < 0.001 · 400 | **< 0.001 · 50** |
| 8 | 6 | 0.015 · — | < 0.001 · 1350 | < 0.001 · 1600 | **< 0.001 · 50** |
| 8 | 8 | 1.052 · — | 0.032 · — | 0.500 · — | **< 0.001 · 50** |
| 32 | 2 | < 0.001 · 1250 | < 0.001 · 1050 | 0.002 · 1200 | **< 0.001 · 50** |
| 32 | 4 | < 0.001 · 1050 | 0.029 · — | 0.030 · — | **< 0.001 · 150** |
| 32 | 6 | 0.002 · 2000 | 0.213 · — | 0.527 · — | **< 0.001 · 150** |
| 32 | 8 | 2.142 · — | 2.866 · — | 5.531 · — | **< 0.001 · 150** |

### Mixture densities

Test NLL (nats). Gain: best baseline minus PIVOT. Speed-up: epochs the best baseline needs to reach its best validation NLL over the epochs PIVOT needs to reach it. EM: expectation maximization from the same start.

| Data set | d | SGD-Chol | RAdam | Adam-Frame | Adam-Chol | PIVOT | Gain | Speed-up | EM |
|:--|--:|--:|--:|--:|--:|--:|--:|--:|--:|
| Superconduct | 64 | −31.51 | −43.02 | −42.42 | −41.85 | **−43.37** | +0.34 | 1.6× | −38.38 |
| CIFAR-10 patches | 63 | 17.22 | 17.09 | 15.41 | 15.23 | **14.91** | +0.33 | 33× | 15.20 |
| MiniBooNE | 50 | 27.90 | **27.76** | 27.86 | 28.01 | 27.77 | −0.01 | 11× | 28.83 |
| Higgs | 24 | 26.70 | **26.60** | 26.70 | 26.64 | 26.62 | −0.02 | — | 26.66 |
| CPU activity | 21 | −2.77 | **−4.49** | −4.47 | −4.48 | −4.46 | −0.03 | — | −3.73 |
| House 16H | 16 | 5.26 | 5.06 | 5.00 | 5.01 | **4.45** | +0.55 | 98× | 4.54 |
| Eye movements | 15 | 5.69 | 3.42 | **2.74** | 2.82 | 3.20 | −0.46 | — | 3.64 |
| Miami housing | 12 | 2.63 | 1.31 | 0.96 | **0.69** | 0.74 | −0.05 | 1.6× | 1.21 |
| Magic telescope | 10 | 6.32 | 6.26 | 6.27 | 6.30 | **6.23** | +0.03 | — | 6.36 |

### Mixture classifiers

Test error (%). Rel.: reduction of the error of the best baseline by PIVOT.

| Data set | RAdam | Adam-Frame | Adam-Chol | PIVOT | Rel. |
|:--|--:|--:|--:|--:|--:|
| MNIST | **3.31** | 3.39 | 3.52 | 3.40 | −2.7 % |
| Fashion-MNIST | 16.09 | 16.10 | 16.03 | **15.77** | +1.6 % |
| Kuzushiji-MNIST | 13.03 | 13.48 | **12.58** | 12.81 | −1.8 % |
| MiniBooNE | 6.59 | 6.43 | 6.65 | **6.13** | +4.7 % |
| Higgs | **30.42** | 31.31 | 30.59 | 30.65 | −0.8 % |
| Eye movements | 50.80 | 50.53 | 52.45 | **50.34** | +0.4 % |
| Magic telescope | 12.62 | 12.59 | 13.17 | **12.22** | +2.9 % |

### Ablations

First row: test NLL (test error for MNIST) of PIVOT. Other rows: change when one part is replaced. Every variant selects its step size from {0.01, 0.03, 0.1}, unweighted turns also from 0.003 (and 0.001 on CIFAR-10 patches), the natural gradient from nine values between 0.001 and 10, with the mixture weights at step size 0.1 above 0.1.

| Variant | Superconduct | MiniBooNE | CIFAR-10 patches | MNIST |
|:--|--:|--:|--:|--:|
| **PIVOT** | **−43.37** | **27.77** | **14.91** | **3.40 %** |
| Euclidean location | −0.25 | −0.01 | +0.01 | +3.2 % |
| unweighted turns | −0.46 | −0.02 | +0.15 | −6.5 % |
| no transport | −0.21 | −0.01 | +0.02 | +9.1 % |
| c₀ = 0.01 | −0.44 | +0.00 | +0.01 | +6.2 % |
| c₀ = 1 | −0.24 | −0.01 | +0.01 | −5.9 % |
| natural gradient | −0.71 | +0.19 | +0.01 | −7.4 % |

### Constant step sizes

One Gaussian in d = 32 with log-scales spread over [−3, 3]: mean excess test NLL over the maximum-likelihood fit in the last 500 of 2000 epochs, minibatches reshuffled every epoch (first four columns) or drawn i.i.d.

| Step size | Adam-Chol | Adam-Frame | RAdam | PIVOT | PIVOT, i.i.d. | Theory, i.i.d. |
|:--|--:|--:|--:|--:|--:|--:|
| 0.001 | 0.0649 | 0.2978 | — | 0.0008 | 0.0089 | 0.0088 |
| 0.002 | 0.0926 | 0.4469 | — | 0.0038 | 0.0176 | 0.0178 |
| 0.003 | — | — | 0.5174 | — | — | — |
| 0.005 | 0.2393 | 1.1085 | — | 0.0275 | 0.0432 | 0.0456 |
| 0.01 | 0.4716 | 1.6904 | 0.2910 | 0.0681 | 0.0843 | 0.0951 |
| 0.02 | 0.9353 | 3.0650 | 0.3973 | 0.1495 | 0.1639 | 0.2083 |
| 0.05 | 2.5638 | 6.2060 | 0.8408 | 0.3861 | 0.3776 | 0.7292 |
| 0.1 | — | — | 1.6591 | — | — | — |
| 0.2 | — | — | 4.0850 | — | — | — |

### Restarts

Each method restarted from the state of the other with a fresh optimizer and schedule: on Eye movements at the selected step sizes, on Miami housing at step size 0.03, where PIVOT also ends in a worse basin (at its selected step size 0.1 it has the lowest validation NLL there). Reach: first epoch after the restart at which the validation NLL is at most the best value of Adam-Chol.

| Data set | Method | Restarted from | Step size | Val. NLL | Test NLL | Reach |
|:--|:--|:--|--:|--:|--:|--:|
| Eye movements | Adam-Chol | — | 0.01 | 2.147 | 2.817 | 1900 |
|  | PIVOT | — | 0.03 | 2.667 | 3.196 | — |
|  | Adam-Frame | PIVOT, epoch 200 | 0.03 | 3.703 | 4.402 | — |
|  | Adam-Chol | PIVOT, epoch 200 | 0.01 | 2.677 | 3.201 | — |
|  | PIVOT | Adam-Chol, epoch 200 | 0.03 | 2.055 | 2.749 | 20 |
|  | PIVOT | Adam-Chol, epoch 500 | 0.03 | 2.053 | 2.742 | 20 |
| Miami housing | Adam-Chol | — | 0.03 | 1.056 | 0.731 | 1800 |
|  | PIVOT | — | 0.03 | 1.351 | 1.093 | — |
|  | Adam-Chol | PIVOT, epoch 200 | 0.03 | 1.358 | 1.091 | — |
|  | PIVOT | Adam-Chol, epoch 200 | 0.03 | 1.047 | 0.714 | 120 |
|  | PIVOT | Adam-Chol, epoch 500 | 0.03 | 1.048 | 0.717 | 120 |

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
bash scripts/reproduce_density.sh           # mixture densities: 180 + 105 runs, restarts, EM reference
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
| Ablations | `density_ablation.txt` | 101 | 4 data sets × 5 variants × 3 step sizes; unweighted turns also at 0.003 (and 0.001 on CIFAR-10 patches); the natural gradient at 9 step sizes from 0.001 to 10 |
| Location check | `density_ablation_location.txt` | 4 | Euclidean location on the 2 data sets of the restarts |
| Restarts | `restarts_source.txt`, `restarts.txt` | 4 + 7 | each method restarted from the state of the other |
| Mixture classifiers | `classifiers.txt` | 112 | 7 data sets × 4 methods × 4 step sizes |
| Constant step sizes | `constant_lr*.txt` | 48 | 4 methods × 6 step sizes, reshuffled and i.i.d. minibatches |

- **Records.** [`results/`](results) holds the JSON record of every run: its arguments, its learning curves every 20
  epochs (10 for constant step sizes), the epoch of the best validation value and diagnostics such as the spread of
  the log-scales and how often the turn cap and the location clip bind. `experiments/summarize.py` applies the selection rule of the paper
  (step size and epoch on validation data; a tie in the error goes to the lower validation NLL) to these records.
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
