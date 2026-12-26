"""The measuring tools must give textbook answers on the true system."""

import numpy as np
import torch

from chaos.analysis import fixed_points, lyapunov_spectrum, valid_time
from chaos.system import BETA, lorenz, make_data, true_step


def test_lyapunov_spectrum_matches_literature():
    x0 = make_data(8, 2, seed=0)[0]
    spec = lyapunov_spectrum(true_step, x0, steps=2000)
    assert abs(spec[0] - 0.906) < 0.08
    assert abs(spec[1]) < 0.05
    assert abs(spec.sum() + (10 + 1 + BETA)) < 0.1  # equals the divergence of the field


def test_fixed_points():
    found = fixed_points(lorenz, make_data(40, 2, seed=1)[0])
    c = np.sqrt(BETA * 27)
    for point in ([-c, -c, 27], [c, c, 27]):
        assert any(np.allclose(p.numpy(), point, atol=1e-2) for p, _ in found)


def test_truth_forecasts_itself():
    test = make_data(4, 200, seed=3)
    assert np.all(valid_time(true_step, test) > 3.5)
