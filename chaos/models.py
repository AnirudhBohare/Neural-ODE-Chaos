"""Two models of equal size, plus training.

NeuralODE learns a velocity dx/dt and integrates it.
StepMap (the baseline) learns the jump from one sample to the next.
Both accept an optional system parameter (rho) as a fourth input.
"""

import numpy as np
import torch
import torch.nn as nn

from .system import DT, rk4


def mlp(n_in, hidden=64):
    return nn.Sequential(
        nn.Linear(n_in, hidden), nn.Tanh(),
        nn.Linear(hidden, hidden), nn.Tanh(),
        nn.Linear(hidden, hidden), nn.Tanh(),
        nn.Linear(hidden, 3),
    )


class Model(nn.Module):
    def __init__(self, data, with_rho=False):
        """data: (steps, n_traj, 3), used only to set normalisation constants."""
        super().__init__()
        self.register_buffer("mean", data.mean((0, 1)))
        self.register_buffer("std", data.std((0, 1)))
        self.register_buffer("dstd", (data[1:] - data[:-1]).std((0, 1)))
        self.net = mlp(4 if with_rho else 3)

    def _net(self, x, rho):
        h = (x - self.mean) / self.std
        if rho is not None:
            r = (torch.as_tensor(rho, dtype=x.dtype) - 36.0) / 10.0
            h = torch.cat([h, r.expand(*x.shape[:-1], 1)], dim=-1)
        return self.net(h)


class NeuralODE(Model):
    def field(self, x, rho=None):
        return self._net(x, rho) * self.dstd / DT

    def step(self, x, rho=None, dt=DT):
        return rk4(lambda s: self.field(s, rho), x, dt)


class StepMap(Model):
    def step(self, x, rho=None):
        return x + self._net(x, rho) * self.dstd


def train(model, data, rho=None, iters=4000, window=20, batch=128, lr=1e-2, seed=0, log=False):
    """Fit on random short windows. data: (steps, n_traj, 3); rho: (n_traj,) or None."""
    gen = torch.Generator().manual_seed(seed)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, iters, eta_min=lr / 100)
    steps, n_traj, _ = data.shape
    offsets = torch.arange(window + 1)[:, None]
    losses = []
    for it in range(1, iters + 1):
        j = torch.randint(0, n_traj, (batch,), generator=gen)
        i = torch.randint(0, steps - window, (batch,), generator=gen)
        target = data[i + offsets, j]
        r = None if rho is None else rho[j][:, None]
        x, preds = target[0], []
        for _ in range(window):
            x = model.step(x, r)
            preds.append(x)
        loss = (((torch.stack(preds) - target[1:]) / model.std) ** 2).mean()
        opt.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
        losses.append(loss.item())
        if log and it % 500 == 0:
            print(f"  iter {it}  loss {np.mean(losses[-100:]):.2e}", flush=True)
    return losses
