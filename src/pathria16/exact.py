"""Exact and reference results used to check the simulations.

Equation numbers refer to Pathria & Beale, Statistical Mechanics, 3rd ed.
Units: k = 1, and J = 1 for the lattice models (so K = J/kT = 1/T).
"""

from math import lgamma

import gmpy2
import numpy as np
from scipy.integrate import quad
from scipy.special import ellipk, ive

ISING_TC = 2.0 / np.log(1.0 + np.sqrt(2.0))

# Reduced virial coefficients of hard disks, B_k / B_2^(k-1), k = 2..10.
# B_3 and B_4 are exact, the rest are from Clisby & McCoy, J. Stat. Phys. 122, 15 (2006).
HARD_DISK_VIRIALS = (
    1.0,
    4.0 / 3.0 - np.sqrt(3.0) / np.pi,
    0.53223180,
    0.33355604,
    0.1988425,
    0.1148728,
    0.0649930,
    0.0362193,
    0.0199537,
)

# Hard-disk fluid, molecular dynamics: (n D^2, P/nkT, uncertainty).
# Kolafa & Rottner, Mol. Phys. 104, 3435 (2006), Table 1.
KOLAFA_ROTTNER = np.array(
    [
        (0.40, 2.1514393, 0.0000052),
        (0.45, 2.4276680, 0.0000065),
        (0.50, 2.7601235, 0.0000079),
        (0.55, 3.1647878, 0.0000098),
        (0.60, 3.663691, 0.000012),
        (0.65, 4.287926, 0.000015),
        (0.70, 5.082362, 0.000019),
        (0.75, 6.113391, 0.000026),
        (0.80, 7.476491, 0.000036),
        (0.83, 8.494891, 0.000050),
    ]
)


# --- hard particles -------------------------------------------------------


def hard_rod_g(x, n_rods, length, diameter):
    """Pair correlation function of N hard rods on a ring, eqs. (13.1.6)-(13.1.7)."""
    x = np.asarray(x, dtype=float)
    free = length - n_rods * diameter
    if free <= 0:
        raise ValueError("the rods do not fit in the ring")
    g = np.zeros_like(x)
    for j in range(1, n_rods):
        left = x - j * diameter
        right = length - x - (n_rods - j) * diameter
        inside = (left >= 0) & (right >= 0)
        log_c = lgamma(n_rods) - lgamma(j) - lgamma(n_rods - j)
        g[inside] += (
            np.exp(log_c)
            * (left[inside] / free) ** (j - 1)
            * (right[inside] / free) ** (n_rods - 1 - j)
        )
    return g * length / (n_rods * free)


def hard_rod_pressure(n_rods, length, diameter):
    """P/nkT from Z_N = L (L - N D)^(N-1) / N!, eq. (13.1.2)."""
    return 1.0 + (n_rods - 1) * diameter / (length - n_rods * diameter)


def henderson(eta):
    """Hard-disk equation of state of Henderson, Mol. Phys. 30, 971 (1975)."""
    return (1.0 + eta**2 / 8.0) / (1.0 - eta) ** 2


def hard_disk_virial(eta):
    """Hard-disk P/nkT from the virial series up to B_10, with B_2 n = 2 eta."""
    x = 2.0 * np.asarray(eta, dtype=float)
    return 1.0 + sum(b * x ** (i + 1) for i, b in enumerate(HARD_DISK_VIRIALS))


# --- one-dimensional lattice models ---------------------------------------


def ising_chain(temperature, n_spins=None):
    """Energy and specific heat per spin of the Ising chain in zero field.

    With n_spins=None these are eqs. (13.2.15)-(13.2.16). Otherwise the result
    is that of a periodic ring, from Q_N = (2 cosh K)^N + (2 sinh K)^N.
    """
    k = 1.0 / np.asarray(temperature, dtype=float)
    t = np.tanh(k)
    if n_spins is None:
        return -t, k**2 * (1.0 - t**2)
    n = n_spins
    p = t**n
    u = -(t + t ** (n - 1)) / (1.0 + p)
    # <E^2>/N: a given bond paired with itself and with the N - 1 others
    e2 = (1.0 + p + (n - 1) * (t**2 + t ** (n - 2))) / (1.0 + p)
    return u, k**2 * (e2 - n * u**2)


def ising_chain_g(r, temperature, n_spins=None):
    """<s_i s_{i+r}> of the Ising chain, eq. (13.2.32), or of a periodic ring."""
    t = np.tanh(1.0 / temperature)
    r = np.asarray(r)
    if n_spins is None:
        return t**r
    return (t**r + t ** (n_spins - r)) / (1.0 + t**n_spins)


def xy_chain(temperature):
    """u, c and kT*chi per spin of the infinite XY chain (n = 2, Section 13.3).

    chi is the response along one axis, kT chi = <M_x^2>/N = <M^2>/(2N).
    """
    k = 1.0 / np.asarray(temperature, dtype=float)
    a = ive(1, k) / ive(0, k)
    return -a, k**2 * (1.0 - a / k - a**2), 0.5 * (1.0 + a) / (1.0 - a)


def xy_chain_g(r, temperature, n_spins=None):
    """<cos(theta_i - theta_{i+r})>: eq. (13.3.16) with n = 2, or a periodic ring.

    The ring uses the eigenvalues I_m(K) of the transfer matrix, m = 0, +-1, ...
    """
    k = 1.0 / temperature
    r = np.asarray(r)
    if n_spins is None:
        return (ive(1, k) / ive(0, k)) ** r
    m = np.arange(-60, 61)
    lam = ive(np.abs(m), k) / ive(0, k)
    lam_up = ive(np.abs(m + 1), k) / ive(0, k)
    z = np.sum(lam**n_spins)
    return np.array([np.sum(lam ** (n_spins - q) * lam_up**q) / z for q in np.atleast_1d(r)])


# --- two-dimensional Ising model ------------------------------------------


def onsager(temperature):
    """Energy and specific heat per spin of the infinite square lattice."""

    def energy(k):
        kappa = 2.0 * np.sinh(2 * k) / np.cosh(2 * k) ** 2
        # ellipk takes the parameter m = kappa^2
        return -(1.0 / np.tanh(2 * k)) * (
            1.0 + 2.0 / np.pi * (2.0 * np.tanh(2 * k) ** 2 - 1.0) * ellipk(kappa**2)
        )

    def one(t):
        k = 1.0 / t
        q = 2.0 * np.sinh(2 * k) / np.cosh(2 * k) ** 2
        qp = 2.0 * np.tanh(2 * k) ** 2 - 1.0
        ell_e = quad(lambda p: np.sqrt(1 - (q * np.sin(p)) ** 2), 0, np.pi / 2)[0]
        c = (
            2.0
            / np.pi
            * (k / np.tanh(2 * k)) ** 2
            * (2 * ellipk(q**2) - 2 * ell_e - (1 - qp) * (np.pi / 2 + qp * ellipk(q**2)))
        )
        return energy(k), c

    u, c = np.vectorize(one)(np.asarray(temperature, dtype=float))
    return u[()], c[()]


def kaufman(temperature, n, m):
    """Energy and specific heat per spin of a periodic n x m Ising lattice.

    Evaluates eqs. (13.4.50)-(13.4.51) and their first two K derivatives in
    closed form. Everything is scaled by exp(log_scale) to avoid overflow.
    """

    def one(t):
        k = 1.0 / t
        s, c = np.sinh(2 * k), np.cosh(2 * k)
        q = np.arange(2 * n)
        ch = c * c / s - np.cos(np.pi * q / n)
        d1 = 2 * c * (1 - 1 / s**2)
        d2 = 4 * s - 4 / s + 8 * c * c / s**3
        gam = np.empty(2 * n)
        g1 = np.empty(2 * n)
        g2 = np.empty(2 * n)
        gam[1:] = np.arccosh(ch[1:])
        sh = np.sinh(gam[1:])
        g1[1:] = d1 / sh
        g2[1:] = (d2 - ch[1:] * g1[1:] ** 2) / sh
        gam[0] = 2 * k + np.log(np.tanh(k))
        g1[0] = 2 + 2 / s
        g2[0] = -4 * c / s**2

        a, a1, a2 = 0.5 * m * gam, 0.5 * m * g1, 0.5 * m * g2
        # each factor is e^{|a|} f(a), f = 1 +- e^{-2|a|}
        e = np.exp(-2 * np.abs(a))
        sgn = np.where(a >= 0, 1.0, -1.0)
        cosh, sinh = 1 + e, sgn * (1 - e)

        def product(idx, f, fp):
            """Value, first and second K derivatives of prod_q 2f(a_q), scaled."""
            val, der, der2 = 1.0, 0.0, 0.0
            for i in idx:
                f0 = f[i]
                f1 = a1[i] * fp[i]
                f2 = a2[i] * fp[i] + a1[i] ** 2 * f[i]
                val, der, der2 = (
                    val * f0,
                    der * f0 + val * f1,
                    der2 * f0 + 2 * der * f1 + val * f2,
                )
            return np.array([val, der, der2])

        odd, even = np.arange(1, 2 * n, 2), np.arange(0, 2 * n, 2)
        s_odd, s_even = np.abs(a[odd]).sum(), np.abs(a[even]).sum()
        top = max(s_odd, s_even)
        y = np.exp(s_odd - top) * (product(odd, cosh, sinh) + product(odd, sinh, cosh))
        y += np.exp(s_even - top) * (product(even, cosh, sinh) + product(even, sinh, cosh))
        r1, r2 = y[1] / y[0], y[2] / y[0]
        nm = n * m
        u = -(c / s + r1 / nm)
        heat = k**2 * (-2.0 / s**2 + (r2 - r1**2) / nm)
        return u, heat

    u, c = np.vectorize(one)(np.asarray(temperature, dtype=float))
    return u[()], c[()]


def ising_density_of_states(n, m):
    """Exact number of states g_q with energy E = -2nm + 4q, q = 0..nm (n even).

    Beale, Phys. Rev. Lett. 76, 78 (1996). Instead of expanding eqs. (13.4.56)-
    (13.4.59) symbolically, the polynomial in y = x^2 is evaluated at the
    (nm+1)-th roots of unity with enough digits and Fourier-inverted. Returns
    Python integers.
    """
    if n % 2 or m % 2:
        raise ValueError("n and m must be even")
    nm = n * m
    size = nm + 1
    with gmpy2.context(gmpy2.get_context(), precision=nm + 128):
        pi = gmpy2.const_pi()
        root = [
            gmpy2.mpc(gmpy2.cos(2 * pi * k / size), gmpy2.sin(2 * pi * k / size))
            for k in range(size)
        ]
        cos_q = [gmpy2.cos(pi * q / n) for q in range(n)]

        def partition(k):
            x = gmpy2.mpc(gmpy2.cos(pi * k / size), gmpy2.sin(pi * k / size))
            beta = 2 * x * (1 - x * x)
            base = (1 + x * x) ** 2
            beta_m = beta**m
            z = [gmpy2.mpc(1) for _ in range(4)]
            for q in range(1, n):
                alpha = base - beta * cos_q[q]
                r = gmpy2.sqrt(alpha * alpha - beta * beta)
                poly = ((alpha + r) ** m + (alpha - r) ** m) / 2
                pair = 0 if q % 2 else 2
                z[pair] *= (poly + beta_m) / 2 ** (m - 1)
                z[pair + 1] *= (poly - beta_m) / 2 ** (m - 1)
            lo, lo2 = (1 - x) ** m, (x * (1 + x)) ** m
            hi, hi2 = (1 + x) ** m, (x * (1 - x)) ** m
            z[2] *= (lo + lo2) * (hi + hi2)
            z[3] *= (lo - lo2) * (hi - hi2)
            return sum(z) / 2

        # Z at conjugate points is conjugate, so half of them are enough
        half = [partition(k) for k in range(size // 2 + 1)]
        g = []
        for q in range(nm // 2 + 1):
            total = half[0].real
            for k in range(1, size // 2 + 1):
                w = root[(k * q) % size]
                total += 2 * (half[k].real * w.real + half[k].imag * w.imag)
            total /= size
            nearest = gmpy2.rint(total)
            if abs(total - nearest) > 1e-6:
                raise ArithmeticError("not enough precision for integer coefficients")
            g.append(int(nearest))
    g = g + g[: nm - nm // 2][::-1]  # g_q = g_{nm-q} for even n and m
    if sum(g) != 2**nm:
        raise ArithmeticError("the density of states does not add up to 2^(nm)")
    return g
