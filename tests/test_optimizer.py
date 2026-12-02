import torch
from ordigrad import OrdiGrad, aggregate


def test_sgd_matches_direction_and_unused_parameters():
    p = torch.nn.Parameter(torch.tensor([1., 2.], dtype=torch.float64))
    q = torch.nn.Parameter(torch.tensor([3.], dtype=torch.float64))
    r = torch.nn.Parameter(torch.tensor([4.], dtype=torch.float64))
    opt = OrdiGrad(torch.optim.SGD([p, q, r], lr=.1), 0.)
    old = torch.cat([p.detach(), q.detach(), r.detach()])
    losses = [p.square().sum(), -p[0]+q.sum()]
    d = aggregate([torch.tensor([2.,4.,0.,0.], dtype=p.dtype), torch.tensor([-1.,0.,1.,0.], dtype=p.dtype)], 0.)
    opt.zero_grad()
    opt.backward(losses)
    assert r.grad is None
    assert torch.allclose(torch.cat([p.grad, q.grad]), d[:3])
    opt.step()
    assert torch.allclose(torch.cat([p.detach(), q.detach(), r.detach()]), old - .1*d)


def test_shared_graph_and_adam():
    p = torch.nn.Parameter(torch.tensor([1., 2.]))
    opt = OrdiGrad(torch.optim.Adam([p], lr=.01), .1)
    x = p.square()
    opt.zero_grad()
    info = opt.backward([x.sum(), x[0]])
    assert info.order == (0, 1)
    opt.step()
    assert torch.isfinite(p).all()


def test_tau_override():
    p = torch.nn.Parameter(torch.tensor([1., 2.]))
    opt = OrdiGrad(torch.optim.SGD([p], lr=.1), 0.)
    info = opt.backward([p[0]*.1, p[1]], tau=[.1, .1])
    assert info.order == (1, 0)
