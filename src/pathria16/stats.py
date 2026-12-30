"""Averages and uncertainties of correlated time series.

Notation follows Section 16.1 of Pathria & Beale: the correlation time is
tau = sum_{t>0} phi(t), so a run of M samples contains M / (2 tau + 1)
independent ones, equation (16.1.2b).
"""

import numpy as np


def autocorrelation(series, t_max):
    """Normalised autocorrelation phi(t), t = 0..t_max, of equation (16.1.3a).

    The global mean is subtracted and each lag is averaged over the M - t
    available pairs. The products are evaluated with a zero-padded FFT.
    """
    a = np.asarray(series, dtype=float)
    if a.ndim != 1:
        raise ValueError("series must be one-dimensional")
    m = a.size
    if not 0 < t_max < m:
        raise ValueError("t_max must lie between 1 and len(series) - 1")
    a = a - a.mean()
    if np.all(a == 0.0):
        raise ValueError("a constant series has no autocorrelation function")
    n_fft = 2 ** int(np.ceil(np.log2(2 * m)))
    f = np.fft.rfft(a, n_fft)
    acov = np.fft.irfft(f * np.conj(f), n_fft)[: t_max + 1]
    acov /= m - np.arange(t_max + 1)
    return acov / acov[0]


def correlation_time(series, window=6.0):
    """Correlation time tau, equation (16.1.3b), with a self-consistent cut-off.

    Summing phi(t) over all lags only adds noise, so the sum stops at the first
    W that satisfies W >= window * (tau(W) + 1/2) (Madras & Sokal, 1988).
    """
    m = len(series)
    phi = autocorrelation(series, max(1, m // 2))
    tau = np.cumsum(phi[1:])
    lags = np.arange(1, tau.size + 1)
    ok = np.nonzero(lags >= window * (tau + 0.5))[0]
    if ok.size == 0:
        raise RuntimeError("series too short to estimate its correlation time")
    return max(float(tau[ok[0]]), 0.0)


def mean_error(series):
    """Return (mean, standard error, tau) of a correlated series, eq. (16.1.2)."""
    a = np.asarray(series, dtype=float)
    tau = correlation_time(a)
    return a.mean(), np.sqrt(a.var() * (2.0 * tau + 1.0) / a.size), tau


def jackknife(estimator, *series, n_blocks=32):
    """Block-jackknife value and error of estimator(*series).

    Meant for quantities that are not simple averages, such as a specific heat
    obtained from energy fluctuations. The blocks have to be longer than the
    correlation time, which is for the caller to check.
    """
    data = [np.asarray(s, dtype=float) for s in series]
    length = data[0].shape[0]
    if any(s.shape[0] != length for s in data):
        raise ValueError("all the series must have the same length")
    size = length // n_blocks
    if size < 2:
        raise ValueError("not enough samples for the requested number of blocks")
    data = [s[: size * n_blocks] for s in data]
    leave_one_out = []
    for b in range(n_blocks):
        keep = np.ones(size * n_blocks, dtype=bool)
        keep[b * size : (b + 1) * size] = False
        leave_one_out.append(estimator(*(s[keep] for s in data)))
    leave_one_out = np.array(leave_one_out)
    spread = leave_one_out - leave_one_out.mean(axis=0)
    error = np.sqrt((n_blocks - 1) / n_blocks * np.sum(spread**2, axis=0))
    return estimator(*data), error


def reduced_chi2(measured, expected, error):
    """Chi-squared per point of a comparison without fitted parameters."""
    pull = (np.asarray(measured) - np.asarray(expected)) / np.asarray(error)
    return float(np.mean(pull**2))
