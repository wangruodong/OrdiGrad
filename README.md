# OrdiGrad

**Ordinal Gradient Surgery for Multi-Objective Optimization with Ordinal Preferences**

PyTorch reference implementation of the OrdiGrad gradient-level operator. Given an ordinal ranking of minimization objectives, OrdiGrad combines sequential unilateral gradient clipping with stationarity-triggered dynamic reordering. The method changes gradient aggregation rather than the model architecture or task loss definitions.

> **Pre-release review (v0.1.0).** This independent reference implementation is based on the revised manuscript's Algorithm 1. It is not yet verified against the original experiment scripts. The proposed MIT license and paper metadata must be confirmed by the authors before public release. The examples below are illustrative, not reproduced paper benchmarks.

## Installation

Python 3.10+ and PyTorch 2.0+ are the intended requirements. From this repository's root:

```bash
python -m pip install -e .
```

For development/tests:

```bash
python -m pip install -e '.[test]'
python -m pytest -q
```

See [PyTorch installation instructions](https://pytorch.org/get-started/locally/) for a platform-appropriate CPU or CUDA build. The repository is not published on PyPI.

## Usage

### Optimizer adapter

```python
import torch
from ordigrad import OrdiGrad

model = torch.nn.Linear(4, 1)
optimizer = OrdiGrad(torch.optim.SGD(model.parameters(), lr=0.01),
                     tau=[0.01, 0.01])
x = torch.randn(16, 4)
y1, y2 = torch.randn(16, 1), torch.randn(16, 1)
optimizer.zero_grad()
y = model(x)
losses = [(y - y1).square().mean(), (y - y2).square().mean()]
# Highest original priority first. Both losses are minimized.
info = optimizer.backward(losses)
optimizer.step()
print(info.order, info.protected)  # zero-based indices
```

The adapter computes separate task gradients at the same parameter values, writes the resulting direction to `.grad`, and delegates parameter updates to the base optimizer. Use `optimizer.optimizer` to access its state_dict, scheduler, or parameter groups. `backward()` overwrites gradients; it does not accumulate across batches. For rewards to maximize, use differentiable negative-reward objectives. For policy gradients, provide correctly constructed task losses or externally estimated minimization gradients.

### Gradient-level API

```python
from ordigrad import aggregate
import torch

g1 = torch.tensor([1., 2.])
g2 = torch.tensor([-1., 0.])
d, info = aggregate([g1, g2], tau=0.01, return_info=True)
```

Supply a scalar threshold or one threshold per task in the original priority order. To implement a schedule, pass its current value as `tau` on every call (`optimizer.backward(losses, tau=current_tau)` for the adapter). There is no undocumented threshold default or normalization. The threshold depends on the gradient scale; document the objective scaling and parameter block used for norm computation. `tau=0` only marks exactly zero-norm tasks as protected, subject to numerical precision. Task ordering is a ranking, not a set of scalarization weights.

## Algorithm

Let the raw task gradients be $a_i=\nabla f_i(\theta_t)$, ordered from highest to lowest original priority. For nonnegative switching thresholds $\tau_{i,t}$, define

$$P_t=\{i:\|a_i\|_2\le\tau_{i,t}\},\qquad A_t=[m]\setminus P_t.$$

The effective order is $\pi_t=A_t^\uparrow\oplus P_t^\uparrow$; each subset retains its original order. Recompute the partition every iteration, so protected tasks can reactivate. Every task participates, including protected tasks.

For $b\ne0$, define

$$\operatorname{Clip}(a\mid b)=a-\frac{\min(0,a^\top b)}{\|b\|_2^2}b.$$

For $b=0$, return $a$. Initialize $g_m=a_{\pi_t(m)}$, then compute

$$g_j=\operatorname{Clip}(a_{\pi_t(j)}\mid g_{j+1}),\quad j=m-1,\ldots,1;\qquad d_t=g_1.$$

The plain gradient update is $\theta_{t+1}=\theta_t-\eta_t d_t$. The implementation uses a normalized projection vector for numerical stability (algebraically equivalent in exact arithmetic), not an additive epsilon in the denominator. There are exactly $m-1$ recursive clipping calls, with $O(md)$ post-gradient arithmetic for $d$ parameters. This excludes the computation and storage of per-task gradients ($O(md)$ storage).

### Guarantees and limitations

In exact arithmetic, for the leading effective task $k=\pi_t(1)$, $a_k^\top d_t=\|d_t\|^2$ and $\|d_t\|\le\|a_k\|$. For a protected task $i$, $[-a_i^\top d_t]_+\le\tau_{i,t}\|d_t\|$. These are gradient-direction statements, not a guarantee that every raw task gradient has a nonnegative inner product with the final direction. Finite-step objective change also depends on smoothness and step size. Antiparallel gradients may yield a zero direction without individual stationarity. OrdiGrad does not compute exact lexicographic optima or project onto the intersection of all task half-spaces. No final feasibility correction is included.

Adam, momentum, weight decay and unequal learning rates may transform the direction before applying it; the above identities refer to the computed direction, not necessarily the realized parameter displacement. Plain SGD without momentum or weight decay and with a common learning rate corresponds to Algorithm 1's update.

## Examples

```bash
python examples/toy.py
python examples/multitask.py
```

- `toy.py`: deterministic two-objective quadratic example with effective-order diagnostics.
- `multitask.py`: synthetic shared encoder with task-specific heads. Surgery is applied to shared parameters only; heads receive ordinary gradients as an explicitly separate integration choice.

## Paper experiments and reproducibility

The manuscript studies synthetic optimization, MultiFashion image classification, multilingual ASR and safety/helpfulness RLHF. This release candidate contains the core operator and standalone examples only. Original datasets, training configurations, preprocessing, seed lists, checkpoints and experiment scripts are not included or claimed to be reproduced. Exact replication requires auditing the original training code and documenting its threshold schedule, parameter scope, scaling, optimizer, baselines and evaluation protocol.

OrdiGrad is designed as a gradient-level plug-in; architecture-specific integration and interactions with task weighting must be specified. If upstream weighting changes task losses, it also changes the gradients and possibly threshold tests. Baselines should be independently tuned under a comparable protocol, and OrdiGrad should inherit the corresponding training settings as appropriate rather than receive a privileged tuning budget. Switching thresholds remain algorithm settings.

## Implementation notes

- Dense float32/float64 tensors on a common device; CUDA is intended but not tested in this release candidate. No sparse, AMP, distributed, or higher-order differentiation support is claimed.
- Flatten over a consistent parameter block. The adapter treats per-task unused parameters as zeros and leaves parameters unused by every objective at `grad=None`.
- For task-specific heads, choose and document whether to aggregate over all parameters or only shared parameters. Separate head updates are not part of Algorithm 1.
- Numerical results can depend on finite precision and loss scaling. Exact mathematical identities are tested with tolerances.
- No objective values, permanent stage counter, averaging of recursive vectors, or extra intersection projection enters the core algorithm.

## Reference

Provisional bibliographic metadata from the revised manuscript; verify final proceedings year, DOI, and paper URL before release.

```bibtex
@inproceedings{zhou2027ordigrad,
  title  = {OrdiGrad: Ordinal Gradient Surgery for Multi-Objective Optimization with Ordinal Preferences},
  author = {Zhou, Shiji and Wang, Ruodong and Lyu, Kunlin and Zhang, Lei and Sun, Yifan},
  year   = {2027}
}
```

## License

Proposed MIT license; confirm authorization from the copyright holders before making the repository public.
