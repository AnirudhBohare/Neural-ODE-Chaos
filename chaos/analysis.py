"""Ways to ask what a model has learned.

Each takes a `step` function (state -> state one DT later), so the same code
measures the true system and both models.
"""

import numpy as np
import torch
from torch.func import jacrev, vmap

from .system import DT, rollout

LAMBDA_1 = 0.906  # largest Lyapunov exponent of the true system at rho = 28


def valid_time(step, test, threshold=0.4):
    """Forecast length, in Lyapunov times, before the error passes the threshold."""
    with torch.no_grad():
        pred = rollout(step, test[0], len(test))
    scale = test.std((0, 1)).norm()
    bad = ~((pred - test).norm(dim=-1) / scale <= threshold)  # NaN counts as bad
    first = torch.where(bad.any(0), bad.int().argmax(0), len(test))
    return (first.float() * DT * LAMBDA_1).numpy()


def long_run(step, x0, steps=5000, discard=500):
    """A long free run; returns points of shape (N, 3)."""
    with torch.no_grad():
        return rollout(step, x0, steps)[discard:].reshape(-1, 3)


def climate_error(a, b):
    """Mean 1-D Wasserstein distance between two clouds, in units of the std of b."""
    q = np.linspace(0.005, 0.995, 200)
    a, b = a.numpy(), b.numpy()
    if not np.isfinite(a).all():
        return float("inf")
    return float(np.mean([np.abs(np.quantile(a[:, k], q) - np.quantile(b[:, k], q)).mean()
                          / b[:, k].std() for k in range(3)]))


def lyapunov_spectrum(step, x0, steps=3000, discard=500, dt=DT):
    """All three exponents, by pushing tangent vectors through the step and re-orthogonalising."""
    jac = vmap(jacrev(lambda x: step(x[None])[0]))
    x = x0.clone()
    q = torch.eye(3).expand(len(x), 3, 3).clone()
    total = torch.zeros(len(x), 3, dtype=torch.float64)
    with torch.no_grad():
        for n in range(steps + discard):
            j = jac(x)
            x = step(x)
            q, r = torch.linalg.qr(j @ q)
            if n >= discard:
                total += torch.log(torch.diagonal(r, dim1=1, dim2=2).abs().double())
    return (total / (steps * dt)).mean(0).numpy()


def fixed_points(field, seeds, iters=40):
    """Newton's method on the velocity field. Returns [(point, eigenvalues)]."""
    jac = vmap(jacrev(lambda x: field(x[None])[0]))
    x = seeds.double().float()
    for _ in range(iters):
        with torch.no_grad():
            delta = torch.linalg.solve(jac(x), field(x)[..., None])[..., 0]
            x = x - delta.clamp(-5, 5)
    with torch.no_grad():
        ok = field(x).norm(dim=-1) < 1e-2
    found = []
    for p in x[ok]:
        if p.abs().max() < 60 and all((p - f).norm() > 0.5 for f, _ in found):
            with torch.no_grad():
                eig = torch.linalg.eigvals(jac(p[None]))[0].numpy()
            found.append((p, eig[np.argsort(-eig.real)]))
    return sorted(found, key=lambda f: float(f[0][0]))
