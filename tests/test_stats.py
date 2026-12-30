"""Checks of the error analysis with a process whose correlations are known."""

import numpy as np
import pytest
from scipy.signal import lfilter

from pathria16 import stats


def ar1(alpha, m, rng):
    """s_k = alpha s_{k-1} + (1 - alpha) r_k, started in the stationary state."""
    sd = np.sqrt((1 - alpha) / (1 + alpha))
    r = rng.standard_normal(m)
    return lfilter([1 - alpha], [1, -alpha], r, zi=[alpha * sd * rng.standard_normal()])[0]


def test_autocorrelation_agrees_with_the_direct_sum():
    a = ar1(0.8, 500, np.random.default_rng(1))
    d = a - a.mean()
    direct = [np.mean(d[: 500 - t] * d[t:]) / np.mean(d * d) for t in range(20)]
    assert stats.autocorrelation(a, 19) == pytest.approx(direct, rel=1e-10)


@pytest.mark.parametrize("alpha", [0.0, 0.5, 0.9])
def test_correlation_time(alpha):
    a = ar1(alpha, 400_000, np.random.default_rng(2))
    assert stats.correlation_time(a) == pytest.approx(alpha / (1 - alpha), rel=0.05, abs=0.02)


def test_error_bars_cover_the_true_mean():
    """The mean of many runs has to scatter by the quoted error."""
    rng = np.random.default_rng(3)
    pulls = []
    for _ in range(300):
        mean, err, _ = stats.mean_error(ar1(0.9, 20_000, rng))
        pulls.append(mean / err)
    assert np.std(pulls) == pytest.approx(1.0, abs=0.12)


def test_jackknife_reproduces_the_error_of_a_mean():
    a = np.random.default_rng(4).standard_normal(64_000)
    value, err = stats.jackknife(np.mean, a, n_blocks=64)
    assert value == pytest.approx(a.mean())
    assert err == pytest.approx(1 / np.sqrt(a.size), rel=0.3)


def test_bad_input_is_rejected():
    with pytest.raises(ValueError):
        stats.autocorrelation(np.ones(100), 10)
    with pytest.raises(ValueError):
        stats.jackknife(np.mean, np.arange(10.0), n_blocks=8)
