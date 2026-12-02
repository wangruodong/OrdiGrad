"""Thin adapter for torch.optim; not a replacement optimizer."""
from typing import Sequence
import torch
from .core import aggregate


class OrdiGrad:
    """Wrap an optimizer over one explicit parameter block.

    Use a separate optimizer for task-specific heads if desired. All parameters
    in this adapter must be trainable, dense, and on the same device/dtype.
    Missing per-task gradients are represented by zeros in the common space.
    """
    def __init__(self, optimizer: torch.optim.Optimizer, tau):
        self.optimizer = optimizer
        self.tau = tau

    def zero_grad(self, set_to_none: bool = True):
        self.optimizer.zero_grad(set_to_none=set_to_none)

    def _parameters(self):
        ps = [p for group in self.optimizer.param_groups for p in group['params'] if p.requires_grad]
        if not ps or len({id(p) for p in ps}) != len(ps):
            raise ValueError("expected nonempty unique trainable optimizer parameters")
        if any(p.device != ps[0].device or p.dtype != ps[0].dtype or p.layout != torch.strided for p in ps):
            raise ValueError("parameters must share device and dtype and be dense")
        if ps[0].dtype not in (torch.float32, torch.float64):
            raise ValueError("adapter requires float32 or float64 parameters")
        return ps

    def backward(self, losses: Sequence[torch.Tensor], *, tau=None, retain_graph: bool = False):
        """Overwrite wrapped .grad fields; does not step or accumulate gradients.

        Losses must be scalar differentiable minimization objectives. A parameter
        unused by every objective keeps grad=None. Returns StepInfo diagnostics.
        """
        ps = self._parameters()
        losses = tuple(losses)
        if not losses or any(not isinstance(x, torch.Tensor) or x.ndim != 0 or not x.requires_grad for x in losses):
            raise ValueError("provide a nonempty sequence of differentiable scalar losses")
        if any(not bool(torch.isfinite(x.detach())) for x in losses):
            raise ValueError("losses must be finite")
        vectors = []
        used = [False] * len(ps)
        for i, loss in enumerate(losses):
            grads = torch.autograd.grad(loss, ps, allow_unused=True,
                                        retain_graph=retain_graph or i < len(losses)-1)
            parts = []
            for j, (p, g) in enumerate(zip(ps, grads)):
                if g is not None:
                    if g.layout != torch.strided:
                        raise ValueError("sparse gradients are not supported")
                    used[j] = True
                parts.append((torch.zeros_like(p) if g is None else g.detach()).reshape(-1))
            vectors.append(torch.cat(parts))
        direction, info = aggregate(vectors, self.tau if tau is None else tau, return_info=True)
        with torch.no_grad():
            start = 0
            for p, has_grad in zip(ps, used):
                end = start + p.numel()
                p.grad = direction[start:end].reshape_as(p).clone() if has_grad else None
                start = end
        return info

    def step(self):
        return self.optimizer.step()
