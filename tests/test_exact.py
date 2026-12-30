"""Checks of the reference solutions against independent calculations."""

import itertools

import numpy as np
import pytest
from scipy.integrate import quad

from pathria16 import exact

TEMPERATURES = [1.2, 2.0, exact.ISING_TC, 2.6, 5.0]


def enumerate_ising(n, m):
    """Energies (in units of J) of all the states of a periodic n x m lattice."""
    energies = []
    for state in itertools.product([-1, 1], repeat=n * m):
        s = np.array(state).reshape(n, m)
        energies.append(-np.sum(s * (np.roll(s, 1, 0) + np.roll(s, 1, 1))))
    return np.array(energies)


def thermal(energies, t, n_sites):
    w = np.exp(-(energies - energies.min()) / t)
    w /= w.sum()
    u = np.sum(w * energies)
    return u / n_sites, (np.sum(w * energies**2) - u**2) / t**2 / n_sites


@pytest.fixture(scope="module")
def energies_4x4():
    return enumerate_ising(4, 4)


@pytest.mark.parametrize("t", TEMPERATURES)
def test_kaufman_matches_enumeration(energies_4x4, t):
    assert exact.kaufman(t, 4, 4) == pytest.approx(thermal(energies_4x4, t, 16), rel=1e-9)


def test_kaufman_rectangular_lattice():
    e = enumerate_ising(4, 3)
    assert exact.kaufman(2.3, 4, 3) == pytest.approx(thermal(e, 2.3, 12), rel=1e-9)


def test_density_of_states_4x4(energies_4x4):
    g = exact.ising_density_of_states(4, 4)
    counts = [int(np.sum(energies_4x4 == -32 + 4 * q)) for q in range(17)]
    assert g == counts


def test_density_of_states_32x32_matches_the_book():
    """Coefficients printed in eqs. (13.4.60) and (13.4.61)."""
    g = exact.ising_density_of_states(32, 32)
    assert g[:11] == [
        2, 0, 2048, 4096, 1057792, 4218880, 371621888, 2191790080,
        100903637504, 768629792768, 22748079183872,
    ]  # fmt: skip
    assert str(g[512]).startswith("6342873169001916568766443273025000331593063")
    assert str(g[512]).endswith("317229362316")
    assert len(str(g[512])) == 307


def test_density_of_states_and_kaufman_agree():
    n = 16
    g = exact.ising_density_of_states(n, n)
    q = np.arange(n * n + 1)
    log_g = np.array([float(np.log(float(x))) if x else -np.inf for x in g])
    t = 2.3
    w = log_g - 4 * q / t
    p = np.exp(w - w.max())
    p /= p.sum()
    e = -2.0 * n * n + 4 * q
    u = np.sum(p * e)
    c = (np.sum(p * e**2) - u**2) / t**2
    assert exact.kaufman(t, n, n) == pytest.approx((u / n**2, c / n**2), rel=1e-9)


def test_onsager_is_the_limit_of_kaufman():
    for t in (1.8, 3.0):
        assert exact.onsager(t) == pytest.approx(exact.kaufman(t, 128, 128), rel=1e-6)
    # u(Tc) = -sqrt(2) J, approached from both sides
    for shift in (-1e-9, -1e-12, 1e-12, 1e-9):
        u, c = exact.onsager(exact.ISING_TC * (1 + shift))
        assert u == pytest.approx(-np.sqrt(2), abs=1e-6)
        assert np.isfinite(c)


@pytest.mark.parametrize("t", [0.6, 1.0, 3.0])
def test_ising_ring_matches_enumeration(t):
    n = 10
    states = np.array(list(itertools.product([-1, 1], repeat=n)))
    e = -np.sum(states * np.roll(states, 1, axis=1), axis=1).astype(float)
    assert exact.ising_chain(t, n) == pytest.approx(thermal(e, t, n), rel=1e-10)
    w = np.exp(-(e - e.min()) / t)
    for r in (1, 3, 5):
        g = np.sum(w * states[:, 0] * states[:, r]) / w.sum()
        assert exact.ising_chain_g(r, t, n) == pytest.approx(g, rel=1e-10)


def test_xy_chain_specific_heat_is_the_derivative_of_the_energy():
    t, h = 0.7, 1e-5
    slope = (exact.xy_chain(t + h)[0] - exact.xy_chain(t - h)[0]) / (2 * h)
    assert exact.xy_chain(t)[1] == pytest.approx(slope, rel=1e-6)
    assert exact.xy_chain(1e-3)[1] == pytest.approx(0.5, abs=1e-3)


def test_xy_ring_three_spins_by_quadrature():
    t, n = 0.8, 3
    a = np.linspace(0, 2 * np.pi, 400, endpoint=False)
    x, y = np.meshgrid(a, a)
    w = np.exp((np.cos(x) + np.cos(y) + np.cos(x - y)) / t)
    assert exact.xy_chain_g(1, t, n)[0] == pytest.approx(np.sum(w * np.cos(x)) / w.sum(), rel=1e-10)


def test_hard_rod_g_normalisation_and_contact_value():
    n, length, d = 12, 16.0, 1.0
    area = quad(lambda x: float(exact.hard_rod_g(np.array([x]), n, length, d)[0]), d, length - d,
                limit=400, points=[2.0, 3.0, 13.0, 14.0])[0]  # fmt: skip
    assert area * n / length == pytest.approx(n - 1, rel=1e-6)
    contact = exact.hard_rod_g(np.array([d]), n, length, d)[0]
    assert 1 + n * d / length * contact == pytest.approx(exact.hard_rod_pressure(n, length, d))


def test_hard_disk_references_are_consistent():
    rho, z = exact.KOLAFA_ROTTNER[:, 0], exact.KOLAFA_ROTTNER[:, 1]
    eta = np.pi * rho / 4
    # the truncated series is only accurate at the lower densities
    assert exact.hard_disk_virial(eta[0]) == pytest.approx(z[0], rel=1e-4)
    assert np.all(np.abs(exact.henderson(eta) / z - 1) < 0.025)
    # second virial coefficient, B_2 n = 2 eta
    assert (exact.henderson(1e-6) - 1) / 1e-6 == pytest.approx(2.0, abs=1e-4)
