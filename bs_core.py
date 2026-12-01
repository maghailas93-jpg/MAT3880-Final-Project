"""Core numerics for the MAT 3880 Black-Scholes project (European call, no dividends).

Kept separate from app.py so the same functions can be reused in a Jupyter notebook.
Convention: tau = T - t is time remaining (years); V(S, tau).
"""
import numpy as np
from scipy.linalg import solve_banded
from scipy.integrate import trapezoid
from scipy.stats import norm


def bs_call(S, K, tau, r, sigma):
    """Closed-form Black-Scholes European call (trusted formula used for checks)."""
    S = np.asarray(S, dtype=float)
    if tau <= 0:
        return np.maximum(S - K, 0.0)
    S_safe = np.maximum(S, 1e-12)
    sq = sigma * np.sqrt(tau)
    d1 = (np.log(S_safe / K) + (r + 0.5 * sigma**2) * tau) / sq
    d2 = d1 - sq
    return S_safe * norm.cdf(d1) - K * np.exp(-r * tau) * norm.cdf(d2)


def bs_vega(S, K, tau, r, sigma):
    """dC/dsigma = S * phi(d1) * sqrt(tau)."""
    S_safe = np.maximum(np.asarray(S, dtype=float), 1e-12)
    sq = sigma * np.sqrt(tau)
    d1 = (np.log(S_safe / K) + (r + 0.5 * sigma**2) * tau) / sq
    return S_safe * norm.pdf(d1) * np.sqrt(tau)


def fd_call(K, r, sigma, tau, Smax, M, Nt):
    """Implicit (backward Euler) finite differences for the Black-Scholes PDE.

    PDE in time-remaining form:  V_tau = 0.5 sigma^2 S^2 V_SS + r S V_S - r V
    Grid: S_i = i*dS, i = 0..M (dS = Smax/M); Nt equal time steps of size dt = tau/Nt.
    Space: central differences. Boundaries: V(0,tau) = 0;
    V(Smax,tau) = Smax - K exp(-r tau). Initial data (tau = 0): max(S - K, 0).
    Returns (S grid, V at time remaining tau).
    """
    dS, dt = Smax / M, tau / Nt
    S = np.linspace(0.0, Smax, M + 1)
    i = np.arange(1, M)
    a = 0.5 * sigma**2 * S[i] ** 2 / dS**2
    b = r * S[i] / (2 * dS)
    lo = np.zeros(M + 1)
    di = np.ones(M + 1)
    up = np.zeros(M + 1)
    lo[i] = -dt * (a - b)
    di[i] = 1 + dt * (2 * a + r)
    up[i] = -dt * (a + b)
    ab = np.zeros((3, M + 1))
    ab[0, 1:] = up[:M]      # superdiagonal
    ab[1, :] = di           # diagonal
    ab[2, :M] = lo[1:]      # subdiagonal
    V = np.maximum(S - K, 0.0)
    for n in range(1, Nt + 1):
        rhs = V.copy()
        rhs[0] = 0.0
        rhs[M] = Smax - K * np.exp(-r * n * dt)
        V = solve_banded((1, 1), ab, rhs)
    return S, V


def heat_kernel_call(S, K, tau, r, sigma, n=40001):
    """Price via the transformed heat equation u_tau = D u_yy.

    D = sigma^2/2, a = r - D, y = ln(S/K) + a*tau, u(y,tau) = integral G(y-z,tau) g(K e^z) dz,
    G = exp(-(y-z)^2/(4 D tau)) / sqrt(4 pi D tau); recover V = exp(-r tau) u(y,tau).
    The payoff g(K e^z) = K*max(e^z - 1, 0) vanishes for z < 0, so integrate z in [0, z_max].
    """
    D = 0.5 * sigma**2
    a = r - D
    out = []
    for s in np.atleast_1d(S):
        y = np.log(s / K) + a * tau
        z_max = max(y, 0.0) + 12.0 * np.sqrt(2.0 * D * tau)
        z = np.linspace(0.0, z_max, n)
        G = np.exp(-((y - z) ** 2) / (4.0 * D * tau)) / np.sqrt(4.0 * np.pi * D * tau)
        u = trapezoid(G * K * np.maximum(np.exp(z) - 1.0, 0.0), z)
        out.append(np.exp(-r * tau) * u)
    return np.array(out)
