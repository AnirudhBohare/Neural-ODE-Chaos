"""The true Lorenz system and data generation."""

import torch

SIGMA, BETA = 10.0, 8 / 3
DT = 0.02


def lorenz(s, rho=28.0):
    x, y, z = s[..., 0], s[..., 1], s[..., 2]
    return torch.stack([SIGMA * (y - x), x * (rho - z) - y, x * y - BETA * z], dim=-1)


def rk4(f, x, dt):
    k1 = f(x)
    k2 = f(x + 0.5 * dt * k1)
    k3 = f(x + 0.5 * dt * k2)
    k4 = f(x + dt * k3)
    return x + dt / 6 * (k1 + 2 * k2 + 2 * k3 + k4)


def true_step(x, dt=DT, rho=28.0, substeps=4):
    """Accurate step: finer than the step the models use, so they cannot copy the solver."""
    for _ in range(substeps):
        x = rk4(lambda s: lorenz(s, rho), x, dt / substeps)
    return x


def rollout(step, x0, steps):
    """Apply `step` repeatedly. Returns (steps, batch, 3) including x0."""
    out = [x0]
    for _ in range(steps - 1):
        out.append(step(out[-1]))
    return torch.stack(out)


def make_data(n_traj, steps, seed, rho=28.0, dt=DT, warmup=500):
    """Trajectories of shape (steps, n_traj, 3), recorded after a warm-up."""
    gen = torch.Generator().manual_seed(seed)
    x = torch.randn(n_traj, 3, generator=gen, dtype=torch.float64) * 5
    x[:, 2] += rho - 1
    with torch.no_grad():
        for _ in range(warmup):
            x = true_step(x, dt, rho)
        return rollout(lambda s: true_step(s, dt, rho), x, steps).float()
