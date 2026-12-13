"""PIVOT: Adam in standard-error units of the principal axes of Gaussian components."""
from .optim import PIVOT, RiemannianAdamSO, cayley, reorthonormalize
from .prims import Prims
from .models import GaussMix, kmeans

__all__ = ['PIVOT', 'RiemannianAdamSO', 'Prims', 'GaussMix', 'kmeans', 'cayley', 'reorthonormalize']
__version__ = '1.0.0'
