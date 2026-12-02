"""Ordinal gradient surgery for multi-objective minimization."""
from .core import aggregate, clip, StepInfo
from .optimizer import OrdiGrad

__version__ = '0.1.0'
__all__ = ['aggregate', 'clip', 'StepInfo', 'OrdiGrad']
