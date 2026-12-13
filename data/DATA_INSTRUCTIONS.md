# Data

`python experiments/prepare_data.py` downloads every data set of the paper and stores it as an `.npz` file under
`data/` (or under `$PIVOT_DATA` if it is set). The tabular data sets come from OpenML through scikit-learn; only
numerical features are kept and rows with missing values are dropped. The image data sets come from torchvision.
The synthetic Gaussians are generated when they are loaded and need no download.

| Data set | Source | Used for |
| :-- | :-- | :-- |
| Superconduct | OpenML 43174 | mixture density |
| CPU activity | OpenML 197 | mixture density |
| House-16H | OpenML 574 | mixture density |
| Miami housing 2016 | OpenML 43093 | mixture density |
| MiniBooNE | OpenML 41150 | mixture density, mixture classifier |
| Higgs | OpenML 23512 | mixture density, mixture classifier |
| Magic telescope | OpenML 1120 | mixture density, mixture classifier |
| Eye movements | OpenML 1044 | mixture density, mixture classifier |
| CIFAR-10, 8x8 patches | torchvision | mixture density |
| MNIST, Fashion-MNIST, Kuzushiji-MNIST | torchvision | mixture classifier (PCA to 40 dimensions) |

Loading applies the preprocessing of the paper (`src/pivot/data.py`): features are standardized on the training
split. For density estimation, features with fewer than 100 distinct values and exactly collinear directions are
removed, repeated rows are dropped and every feature receives Gaussian noise with standard deviation 0.01, since
repeated values are point masses on which the likelihood of a Gaussian mixture is unbounded. CIFAR-10 patches are
8x8 grayscale crops with uniform dequantization and without their mean (63 dimensions); images are dequantized
uniformly and projected on their first 40 principal components.
