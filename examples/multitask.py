"""Synthetic MTL: surgery on a shared encoder; ordinary head-specific updates."""
import torch
from torch import nn
from ordigrad import OrdiGrad


def main():
    torch.manual_seed(7)
    x = torch.randn(64, 4)
    targets = [x[:, :1] + x[:, 1:2], x[:, 2:3] - x[:, 3:4]]
    encoder = nn.Sequential(nn.Linear(4, 8), nn.Tanh())
    heads = nn.ModuleList([nn.Linear(8, 1), nn.Linear(8, 1)])
    shared = OrdiGrad(torch.optim.SGD(encoder.parameters(), lr=0.03), tau=0.05)
    private = torch.optim.SGD(heads.parameters(), lr=0.03)
    for t in range(30):
        shared.zero_grad()
        private.zero_grad()
        z = encoder(x)
        losses = [nn.functional.mse_loss(head(z), target) for head, target in zip(heads, targets)]
        # Head updates are an explicit integration choice, not Algorithm 1.
        # Compute before the shared graph is freed; only request head parameters.
        ps = list(heads.parameters())
        head_grads = torch.autograd.grad(sum(losses), ps, retain_graph=True)
        info = shared.backward(losses)
        for p, g in zip(ps, head_grads):
            p.grad = g.detach()
        shared.step()
        private.step()
        if t in (0, 29):
            print(f"step={t} losses={[round(v.item(), 5) for v in losses]} order={info.order}")


if __name__ == '__main__':
    main()
