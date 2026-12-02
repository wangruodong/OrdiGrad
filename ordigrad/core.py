"""The recursive gradient operator in OrdiGrad, Algorithm 1 (minimization)."""
from dataclasses import dataclass
from typing import Sequence
import torch


@dataclass(frozen=True)
class StepInfo:
    """Zero-based task indices in the original priority order."""
    active: tuple[int, ...]
    protected: tuple[int, ...]
    order: tuple[int, ...]
    norms: torch.Tensor
    thresholds: torch.Tensor


def _validate_vector(x: torch.Tensor) -> None:
    if not isinstance(x, torch.Tensor) or x.ndim != 1 or x.numel() == 0:
        raise ValueError("expected a nonempty, flat gradient tensor")
    if x.layout != torch.strided or x.dtype not in (torch.float32, torch.float64):
        raise ValueError("use dense float32 or float64 gradients")
    if not bool(torch.isfinite(x).all()):
        raise ValueError("gradients must be finite")


@torch.no_grad()
def clip(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """Project a onto {x: <x,b> >= 0}; zero b leaves a unchanged."""
    _validate_vector(a)
    _validate_vector(b)
    if a.shape != b.shape or a.device != b.device or a.dtype != b.dtype:
        raise ValueError("gradient shape, device and dtype must match")
    return _clip(a, b)


def _clip(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    # Scaling b before normalizing avoids squaring a tiny or huge raw norm.
    # No epsilon is added to a nonzero denominator.
    scale = b.abs().amax()
    if bool(scale == 0):
        return a.clone()
    u = b / scale
    u = u / torch.linalg.vector_norm(u)
    out = a - torch.minimum(torch.dot(a, u), a.new_zeros(())) * u
    if not bool(torch.isfinite(out).all()):
        raise FloatingPointError("nonfinite clipping result; rescale or use float64")
    return out


@torch.no_grad()
def aggregate(gradients: Sequence[torch.Tensor], tau: float | Sequence[float] | torch.Tensor,
              *, return_info: bool = False):
    """Compute d_t from raw task gradients, ordered highest priority first.

    tau is a nonnegative scalar or one threshold per original task. Supply the
    current tau on each call for a time-dependent schedule. No state is retained.
    Returns a new detached vector, optionally paired with StepInfo.
    """
    gs = tuple(gradients)
    if not gs:
        raise ValueError("at least one task gradient is required")
    for g in gs:
        _validate_vector(g)
        if g.shape != gs[0].shape or g.device != gs[0].device or g.dtype != gs[0].dtype:
            raise ValueError("all task gradients must share shape, device and dtype")
    thresholds = torch.as_tensor(tau, device=gs[0].device, dtype=gs[0].dtype).detach()
    if thresholds.ndim == 0:
        thresholds = thresholds.expand(len(gs))
    if thresholds.shape != (len(gs),) or not bool(torch.isfinite(thresholds).all()) or bool((thresholds < 0).any()):
        raise ValueError("tau must be finite and nonnegative, scalar or length m")
    # Stable norm: avoid squaring extremely small or large raw components.
    def stable_norm(g):
        scale = g.abs().amax()
        safe_scale = torch.where(scale == 0, torch.ones_like(scale), scale)
        return scale * torch.linalg.vector_norm(g / safe_scale)

    norms = torch.stack([stable_norm(g) for g in gs])
    if not bool(torch.isfinite(norms).all()):
        raise FloatingPointError("gradient norm overflow; rescale or use float64")
    mask = (norms <= thresholds).tolist()
    active = tuple(i for i, p in enumerate(mask) if not p)
    protected = tuple(i for i, p in enumerate(mask) if p)
    order = active + protected
    direction = gs[order[-1]].detach().clone()
    for i in reversed(order[:-1]):
        direction = _clip(gs[i], direction)
    if return_info:
        return direction, StepInfo(active, protected, order, norms, thresholds.clone())
    return direction
