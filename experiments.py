"""Run every experiment:  python experiments.py  (CPU, resumes where it stopped)."""

import argparse
import itertools
import json
import os
from multiprocessing import Pool

import numpy as np
import torch

from chaos.analysis import (climate_error, fixed_points, long_run, lyapunov_spectrum,
                            valid_time)
from chaos.models import NeuralODE, StepMap, train
from chaos.system import DT, make_data, true_step

KINDS = {"ode": NeuralODE, "map": StepMap}
SEEDS = (0, 1, 2)
TRAIN_RHOS = (28, 32, 36, 40, 44)
SWEEP = tuple(range(15, 61))


def forecast_job(kind, noise, window, seed, iters):
    """Train at rho = 28 on (optionally noisy) data, test against clean data."""
    torch.manual_seed(seed)
    data = make_data(50, 500, seed=1)
    gen = torch.Generator().manual_seed(100 + seed)
    data = data + noise * data.std((0, 1)) * torch.randn(data.shape, generator=gen)
    model = KINDS[kind](data)
    train(model, data, iters=iters, window=window, seed=seed)
    torch.save(model.state_dict(), f"results/models/{kind}_n{noise}_w{window}_s{seed}.pt")

    test = make_data(32, 1000, seed=2)
    truth = long_run(true_step, make_data(8, 2, seed=3)[0])
    cloud = long_run(model.step, test[0, :8])
    vt = valid_time(model.step, test)
    out = dict(kind=kind, noise=noise, window=window, seed=seed,
               valid_median=float(np.median(vt)),
               valid_q25=float(np.quantile(vt, 0.25)),
               valid_q75=float(np.quantile(vt, 0.75)),
               climate=climate_error(cloud, truth))
    if noise == 0 and window == 20:
        out["lyapunov"] = lyapunov_spectrum(model.step, test[0, :8]).tolist()
        if kind == "ode":
            field = model.field
        else:
            def field(x):
                return (model.step(x) - x) / DT
        points = []
        for p, eig in fixed_points(field, test[0]):
            if kind == "map":  # convert to continuous-time rates
                eig = np.log(1 + eig.astype(complex) * DT) / DT
            points.append(dict(x=p.tolist(), re=eig.real.tolist(), im=eig.imag.tolist()))
        out["fixed_points"] = points
    return out


def rho_data():
    data = torch.cat([make_data(10, 500, seed=10 + r, rho=r) for r in TRAIN_RHOS], dim=1)
    rho = torch.tensor(TRAIN_RHOS, dtype=torch.float32).repeat_interleave(10)
    return data, rho


def lambda_and_peaks(step, x0):
    """Largest Lyapunov exponent and the successive maxima of z on the long-run behaviour."""
    lam = float(lyapunov_spectrum(step, x0, steps=2000, discard=1000)[0])
    z = long_run(step, x0[:1], steps=4000, discard=2000)[:, 2].numpy()
    peaks = z[1:-1][(z[1:-1] > z[:-2]) & (z[1:-1] >= z[2:])]
    if len(peaks) == 0:  # settled to a point
        peaks = z[-1:]
    return lam, peaks[:80].tolist()


def rho_job(kind, seed, iters):
    """One model, trained at five values of rho, asked about values it never saw."""
    torch.manual_seed(seed)
    data, rho = rho_data()
    model = KINDS[kind](data, with_rho=True)
    train(model, data, rho=rho, iters=iters, window=20, seed=seed)
    torch.save(model.state_dict(), f"results/models/rho_{kind}_s{seed}.pt")
    rows = []
    for r in SWEEP:
        x0 = make_data(6, 2, seed=500 + r, rho=r)[0]
        lam, peaks = lambda_and_peaks(lambda x: model.step(x, float(r)), x0)
        rows.append(dict(rho=r, lam=lam, peaks=peaks))
    return dict(kind=kind, seed=seed, sweep=rows)


def truth_job():
    rows = []
    for r in SWEEP:
        x0 = make_data(6, 2, seed=500 + r, rho=r)[0]
        lam, peaks = lambda_and_peaks(lambda x: true_step(x, rho=r), x0)
        rows.append(dict(rho=r, lam=lam, peaks=peaks))
    truth = long_run(true_step, make_data(8, 2, seed=3)[0])
    other = long_run(true_step, make_data(8, 2, seed=4)[0])
    x0 = make_data(8, 2, seed=2)[0]
    return dict(sweep=rows, climate=climate_error(other, truth),
                lyapunov=lyapunov_spectrum(true_step, x0).tolist())


def run(job):
    name, fn, args = job
    path = f"results/{name}.json"
    if not os.path.exists(path):
        torch.set_num_threads(1)
        out = fn(*args)
        with open(path, "w") as f:
            json.dump(out, f)
    print("done", name, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--iters", type=int, default=4000)
    p.add_argument("--workers", type=int, default=2)
    a = p.parse_args()
    os.makedirs("results/models", exist_ok=True)

    jobs = [("truth", truth_job, ())]
    for kind, noise, window, seed in itertools.product(KINDS, (0, 0.01, 0.05), (20, 1), SEEDS):
        jobs.append((f"forecast_{kind}_n{noise}_w{window}_s{seed}", forecast_job,
                     (kind, noise, window, seed, a.iters)))
    jobs += [(f"rho_{k}_s{s}", rho_job, (k, s, a.iters)) for k in KINDS for s in SEEDS]
    with Pool(a.workers) as pool:
        pool.map(run, jobs, chunksize=1)
    print("ALL DONE")
