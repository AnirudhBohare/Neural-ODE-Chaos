"""
Phase 1: Neural ODE on the Lorenz attractor.

A small network learns dx/dt = f(x) from trajectory data only. It is trained
on short windows and evaluated on trajectories it has never seen.
"""

import argparse
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
from torchdiffeq import odeint, odeint_adjoint

DT = 0.02
LYAPUNOV = 0.906  # largest Lyapunov exponent of the standard Lorenz system
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def lorenz(t, s, sigma=10.0, rho=28.0, beta=8 / 3):
    x, y, z = s[..., 0], s[..., 1], s[..., 2]
    return torch.stack([sigma * (y - x), x * (rho - z) - y, x * y - beta * z], dim=-1)


def make_data(n_traj, steps, seed, warmup_steps=250):
    """Return (steps, n_traj, 3) trajectories that start on the attractor."""
    gen = torch.Generator().manual_seed(seed)
    x0 = (torch.randn(n_traj, 3, generator=gen) * 5.0).to(device)
    t = torch.arange(warmup_steps + steps, device=device) * DT
    with torch.no_grad():
        traj = odeint(lorenz, x0, t, method="rk4")
    return traj[warmup_steps:]


class ODEFunc(nn.Module):
    """Learned vector field. Normalisation constants are saved with the model."""

    def __init__(self, mean, std, dstd, hidden=64):
        super().__init__()
        self.register_buffer("mean", mean)
        self.register_buffer("std", std)    # typical size of the state
        self.register_buffer("dstd", dstd)  # typical size of its derivative
        self.net = nn.Sequential(
            nn.Linear(3, hidden), nn.Tanh(),
            nn.Linear(hidden, hidden), nn.Tanh(),
            nn.Linear(hidden, hidden), nn.Tanh(),
            nn.Linear(hidden, 3),
        )

    def forward(self, t, x):
        return self.net((x - self.mean) / self.std) * self.dstd


def train(func, data, iters, window, batch, lr):
    """Fit on random short windows, each with its own start point."""
    opt = torch.optim.Adam(func.parameters(), lr=lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, iters, eta_min=lr * 0.01)
    steps, n_traj, _ = data.shape
    t = torch.arange(window, device=device) * DT  # Lorenz has no explicit time dependence
    offsets = torch.arange(window, device=device)[:, None]
    losses, t0 = [], time.time()

    for it in range(1, iters + 1):
        traj = torch.randint(0, n_traj, (batch,), device=device)
        start = torch.randint(0, steps - window, (batch,), device=device)
        target = data[start + offsets, traj]  # (window, batch, 3)

        pred = odeint_adjoint(func, target[0], t, method="rk4",
                              adjoint_params=tuple(func.parameters()))
        loss = (((pred - target) / func.std) ** 2).mean()

        opt.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(func.parameters(), 1.0)
        opt.step()
        sched.step()
        losses.append(loss.item())

        if it % 250 == 0:
            print(f"iter {it:5d}  loss {np.mean(losses[-100:]):.3e}  "
                  f"{time.time() - t0:6.0f}s", flush=True)
    return losses


def evaluate(func, test, threshold=0.4):
    """Metrics on unseen trajectories of shape (steps, n, 3)."""
    t = torch.arange(test.shape[0], device=device) * DT
    with torch.no_grad():
        pred = odeint(func, test[0], t, method="rk4")
        f_true, f_pred = lorenz(None, test), func(None, test)
    field_err = ((f_pred - f_true).norm() / f_true.norm()).item()

    # Error relative to the spread of the attractor; "valid time" ends when it passes threshold.
    err = (pred - test).norm(dim=-1) / func.std.norm()  # (steps, n)
    valid = []
    for e in err.T:
        bad = torch.nonzero(e > threshold)
        valid.append((bad[0].item() if len(bad) else len(e)) * DT)
    short_mse = ((pred[:50] - test[:50]) ** 2).mean().item()
    return pred, field_err, np.array(valid), short_mse


def plot(test, pred, losses, valid, path):
    test, pred = test.cpu().numpy(), pred.cpu().numpy()
    t = np.arange(len(test)) * DT
    i = int(np.argsort(valid)[len(valid) // 2])  # a typical case, not the best one

    fig = plt.figure(figsize=(18, 10))
    ax = fig.add_subplot(2, 3, 1)
    ax.semilogy(losses, lw=0.8)
    ax.set(title="Training loss (normalised)", xlabel="iteration")

    ax = fig.add_subplot(2, 3, 2)
    ax.plot(t[:200], test[:200, i, 0], label="true")
    ax.plot(t[:200], pred[:200, i, 0], "--", label="predicted")
    ax.set(title="Short horizon, unseen trajectory", xlabel="time", ylabel="x")
    ax.legend()

    ax = fig.add_subplot(2, 3, 3)
    ax.plot(t, test[:, i, 0], label="true")
    ax.plot(t, pred[:, i, 0], "--", label="predicted")
    ax.set(title="Long horizon: chaos takes over", xlabel="time", ylabel="x")

    for k, (data, title) in enumerate([(test, "True attractor"), (pred, "Learned attractor")]):
        ax = fig.add_subplot(2, 3, 4 + k, projection="3d")
        for j in range(min(5, data.shape[1])):
            ax.plot(*data[:, j].T, lw=0.4)
        ax.set_title(title)

    ax = fig.add_subplot(2, 3, 6)
    ax.semilogy(t, np.median(np.linalg.norm(pred - test, axis=-1), axis=1))
    ax.axvline(1 / LYAPUNOV, color="k", ls=":", label="1 Lyapunov time")
    ax.axvline(valid.mean(), color="r", ls="--", label="mean valid time")
    ax.set(title="Median error over unseen trajectories", xlabel="time")
    ax.legend()

    fig.tight_layout()
    fig.savefig(path, dpi=130)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--iters", type=int, default=6000)
    p.add_argument("--window", type=int, default=20)
    p.add_argument("--batch", type=int, default=128)
    p.add_argument("--lr", type=float, default=1e-2)
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()

    torch.manual_seed(args.seed)
    train_data = make_data(n_traj=50, steps=500, seed=1)
    test_data = make_data(n_traj=20, steps=1000, seed=2)

    func = ODEFunc(train_data.mean((0, 1)), train_data.std((0, 1)),
                   (train_data[1:] - train_data[:-1]).std((0, 1)) / DT).to(device)

    losses = train(func, train_data, args.iters, args.window, args.batch, args.lr)
    torch.save(func.state_dict(), "model_phase1.pt")

    pred, field_err, valid, short_mse = evaluate(func, test_data)
    print(f"Unseen data: vector field relative error {field_err:.2%}")
    print(f"Unseen data: MSE over first 1 time unit {short_mse:.4g}")
    print(f"Unseen data: valid time {valid.mean():.2f} "
          f"(= {valid.mean() * LYAPUNOV:.2f} Lyapunov times), "
          f"range {valid.min():.2f} to {valid.max():.2f}")
    plot(test_data, pred, losses, valid, "phase1_results.png")
