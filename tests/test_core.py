import pytest
import torch
from ordigrad import aggregate, clip


def v(*x):
    return torch.tensor(x, dtype=torch.float64)


def test_clip_conflict():
    assert torch.allclose(clip(v(-2, 3), v(1, 0)), v(0, 3))


def test_clip_aligned_and_zero():
    assert torch.equal(clip(v(2, 3), v(1, 0)), v(2, 3))
    assert torch.equal(clip(v(2, 3), v(0, 0)), v(2, 3))
    assert torch.equal(clip(v(-2, 3), v(1e-200, 0)), v(0, 3))


def test_recursive_not_all_raw_constraints():
    # g3=(1,0), processed g2=(0,1); d=(-1,1) conflicts with raw g3.
    gs = [v(-1, 1), v(-1, 1), v(1, 0)]
    d = aggregate(gs, 0.)
    assert torch.allclose(d, v(-1, 1))
    assert torch.dot(gs[2], d) < 0
    assert torch.allclose(torch.dot(gs[0], d), d.square().sum())


def test_switch_reactivation_and_noncontiguous_sets():
    gs = [v(.1, 0), v(1, 1), v(0, .1), v(1, 2)]
    _, info = aggregate(gs, .1, return_info=True)
    assert info.protected == (0, 2)
    assert info.order == (1, 3, 0, 2)
    gs[0] = v(.2, 0)
    _, info = aggregate(gs, .1, return_info=True)
    assert info.order == (0, 1, 3, 2)


def test_all_protected_and_single_task():
    gs = [v(.1, 0), v(0, .1)]
    d, info = aggregate(gs, 1., return_info=True)
    assert info.active == () and info.order == (0, 1)
    assert torch.equal(d, gs[0])
    assert torch.equal(aggregate([gs[0]], 0.), gs[0])


def test_antiparallel_stall():
    assert torch.equal(aggregate([v(1, 0), v(-1, 0)], 0.), v(0, 0))


@pytest.mark.parametrize('m', [2, 3, 4, 5, 10])
def test_theory_invariants(m):
    gen = torch.Generator().manual_seed(42+m)
    for _ in range(25):
        gs = list(torch.randn(m, 11, generator=gen, dtype=torch.float64))
        tau = torch.linspace(0, 4, m, dtype=torch.float64)
        d, info = aggregate(gs, tau, return_info=True)
        g = gs[info.order[0]]
        assert torch.allclose(g @ d, d @ d, atol=1e-10, rtol=1e-10)
        assert d.norm() <= g.norm() + 1e-10
        for i in info.protected:
            assert torch.clamp(-(gs[i] @ d), min=0) <= tau[i] * d.norm() + 1e-10


@pytest.mark.parametrize('tau', [-1., float('nan'), [1., 2., 3.]])
def test_bad_thresholds(tau):
    with pytest.raises(ValueError):
        aggregate([v(1, 0), v(0, 1)], tau)


def test_does_not_mutate_inputs():
    g = v(1, 0).requires_grad_()
    d = aggregate([g, v(-1, 0)], 0.)
    assert torch.equal(g, v(1, 0)) and not d.requires_grad


def test_against_direct_reference():
    gen = torch.Generator().manual_seed(8)
    for _ in range(40):
        gs = list(torch.randn(5, 7, generator=gen, dtype=torch.float64))
        ts = [1., 2., 3., 2., 1.]
        p = [i for i in range(5) if gs[i].norm() <= ts[i]]
        order = [i for i in range(5) if i not in p] + p
        h = gs[order[-1]].clone()
        for i in order[-2::-1]:
            a = gs[i]
            h = a - min(0., float(a @ h)) / float(h @ h) * h if h.norm() > 0 else a.clone()
        assert torch.allclose(aggregate(gs, ts), h, atol=1e-12, rtol=1e-12)


def test_tiny_nonzero_gradient_stays_active_at_zero_tau():
    _, info = aggregate([v(1e-200, 0), v(0, 0)], 0., return_info=True)
    assert info.active == (0,) and info.protected == (1,)
