"""Turn results/*.json into the figures and the summary table."""

import glob
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from chaos.analysis import long_run
from chaos.models import NeuralODE
from chaos.system import make_data, true_step

NAMES = {"ode": "Neural ODE", "map": "Step map (baseline)"}
COLORS = {"ode": "C0", "map": "C1"}


def load(pattern):
    return [json.load(open(p)) for p in sorted(glob.glob(f"results/{pattern}.json"))]


def summary():
    rows = load("forecast_*")
    truth = load("truth")[0]
    out = {"true_vs_true_climate": truth["climate"], "true_lyapunov": truth["lyapunov"], "runs": []}
    for kind in NAMES:
        for noise in (0, 0.01, 0.05):
            for window in (1, 20):
                g = [r for r in rows if (r["kind"], r["noise"], r["window"]) == (kind, noise, window)]
                entry = dict(kind=kind, noise=noise, window=window, seeds=len(g))
                for key in ("valid_median", "climate"):
                    v = [r[key] for r in g]
                    entry[key] = [float(np.median(v)), float(min(v)), float(max(v))]
                if "lyapunov" in g[0]:
                    entry["lyapunov_mean"] = np.mean([r["lyapunov"] for r in g], axis=0).tolist()
                    entry["lyapunov_std"] = np.std([r["lyapunov"] for r in g], axis=0).tolist()
                    entry["fixed_points"] = [r["fixed_points"] for r in g]
                out["runs"].append(entry)
    rho_rows = []
    for r in load("rho_*"):
        for part, keep in (("trained_range", lambda v: 28 <= v <= 44),
                           ("below", lambda v: v < 28), ("above", lambda v: v > 44)):
            err = [abs(a["lam"] - b["lam"]) for a, b in zip(r["sweep"], truth["sweep"]) if keep(a["rho"])]
            rho_rows.append(dict(kind=r["kind"], seed=r["seed"], range=part,
                                 mean_abs_lambda_error=float(np.mean(err))))
    out["rho"] = rho_rows
    json.dump(out, open("results/summary.json", "w"), indent=1)
    return out


def attractor_figure():
    """Clean data, seed 0: does a long free run have the right shape?"""
    data = make_data(50, 500, seed=1)
    model = NeuralODE(data)
    model.load_state_dict(torch.load("results/models/ode_n0_w20_s0.pt"))
    x0 = make_data(1, 2, seed=3)[0]
    fig = plt.figure(figsize=(10, 4.5))
    for k, (step, title) in enumerate([(true_step, "True system"), (model.step, "Neural ODE, free run")]):
        ax = fig.add_subplot(1, 2, k + 1, projection="3d")
        ax.plot(*long_run(step, x0).numpy().T, lw=0.35, color="C7" if k == 0 else "C0")
        ax.set_title(title)
    fig.tight_layout()
    fig.savefig("assets/attractor.png", dpi=130)


def forecast_figure(s):
    fig, axes = plt.subplots(2, 3, figsize=(12, 6.5), sharex=True, sharey="row")
    for c, noise in enumerate((0, 0.01, 0.05)):
        for row, key in enumerate(("valid_median", "climate")):
            ax = axes[row, c]
            for k, kind in enumerate(NAMES):
                g = [r for r in s["runs"] if r["kind"] == kind and r["noise"] == noise]
                mid = np.array([r[key][0] for r in g])
                err = np.array([[r[key][0] - r[key][1] for r in g], [r[key][2] - r[key][0] for r in g]])
                ax.bar(np.arange(2) + (k - 0.5) * 0.38, mid, 0.36, yerr=err,
                       color=COLORS[kind], label=NAMES[kind], capsize=3)
            ax.set_xticks([0, 1], ["1 step", "20 steps"])
            if row == 0:
                ax.set_title(f"{noise:.0%} noise")
            else:
                ax.set_yscale("log")
                ax.axhline(s["true_vs_true_climate"], color="k", ls=":", lw=1)
                ax.set_xlabel("training window")
    axes[0, 0].set_ylabel("forecast length\n(Lyapunov times, higher is better)")
    axes[1, 0].set_ylabel("long-run statistics error\n(lower is better)")
    axes[0, 0].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig("assets/forecast.png", dpi=130)


def rho_figure():
    truth = load("truth")[0]["sweep"]
    fig, axes = plt.subplots(3, 1, figsize=(10, 10), sharex=True)
    model_runs = load("rho_ode_*")
    for ax, sweep, title in ((axes[0], truth, "True system"),
                             (axes[1], model_runs[0]["sweep"], "Neural ODE (seed 0)")):
        for row in sweep:
            ax.plot([row["rho"]] * len(row["peaks"]), row["peaks"], ".", ms=1.5, color="k")
        ax.set(ylabel="peaks of z", title=title)
    rhos = [r["rho"] for r in truth]
    axes[2].plot(rhos, [r["lam"] for r in truth], "k", lw=2, label="True")
    for kind in NAMES:
        lam = np.array([[x["lam"] for x in r["sweep"]] for r in load(f"rho_{kind}_*")])
        axes[2].plot(rhos, np.median(lam, 0), color=COLORS[kind], label=NAMES[kind])
        axes[2].fill_between(rhos, lam.min(0), lam.max(0), color=COLORS[kind], alpha=0.2)
    axes[2].axhline(0, color="gray", lw=0.7)
    axes[2].set(xlabel="rho", ylabel="largest Lyapunov exponent", ylim=(-1.5, 2.5))
    axes[2].legend()
    for ax in axes:
        for r in (28, 32, 36, 40, 44):
            ax.axvline(r, color="C2", lw=0.8, alpha=0.4)
    fig.tight_layout()
    fig.savefig("assets/unseen_rho.png", dpi=130)


if __name__ == "__main__":
    s = summary()
    attractor_figure()
    forecast_figure(s)
    rho_figure()
    for r in s["runs"]:
        print(r["kind"], r["noise"], r["window"], "valid", np.round(r["valid_median"], 2),
              "climate", np.round(r["climate"], 3), np.round(r.get("lyapunov_mean", []), 3))
    print("true climate floor", s["true_vs_true_climate"], "true lyap", np.round(s["true_lyapunov"], 3))
    for r in s["rho"]:
        print(r)
