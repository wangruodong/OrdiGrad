"""Deterministic illustrative two-objective optimization; not a paper benchmark."""
import torch
from ordigrad import OrdiGrad


def main():
    x = torch.nn.Parameter(torch.tensor([2., 2.], dtype=torch.float64))
    opt = OrdiGrad(torch.optim.SGD([x], lr=0.1), tau=[0.5, 0.2])
    for t in range(40):
        opt.zero_grad()
        losses = [0.5 * x.square().sum(), 0.5 * (x - x.new_tensor([0.1, 1.])).square().sum()]
        info = opt.backward(losses)
        opt.step()
        if t % 10 == 0 or t == 39:
            print(f"step={t:02d} losses={[round(v.item(), 5) for v in losses]} order={info.order} protected={info.protected}")
    print('final x:', x.detach().tolist())


if __name__ == '__main__':
    main()
