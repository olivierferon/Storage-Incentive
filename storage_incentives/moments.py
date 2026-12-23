"""Exact first and second moments under a linear feedback policy.

Under q = g0(t) + g(t).theta, the state theta = (X, L) is a linear Gaussian
process. Mean mu and covariance P solve

    mu' = f0 + F mu,        P' = F P + P F' + diag(sigma_X^2, sigma_L^2),

so every expected cash flow (quadratic in theta) is known exactly, without
Monte Carlo noise. This is used for the capacity calibration and for
expected profits, energies and price statistics.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.stats import norm

from .model import MarketModel, Preferences, StorageModel
from .problems import AffineField, ContractFeedback


@dataclass
class Moments:
    times: np.ndarray
    mean: np.ndarray   # (N, 2)
    cov: np.ndarray    # (N, 2, 2)


def closed_loop_moments(market: MarketModel, storage: StorageModel, policy: AffineField,
                        x0: float | None = None, l0: float | None = None,
                        stationary_start: bool = False, mean0=None, cov0=None) -> Moments:
    t = policy.times
    N = t.size
    x0 = float(market.m(0.0)) if x0 is None else x0
    l0 = float(storage.reference.lbar(0.0)) if l0 is None else l0
    mean = np.zeros((N, 2))
    cov = np.zeros((N, 2, 2))
    mean[0] = [x0, l0]
    if stationary_start:
        cov[0, 0, 0] = market.stationary_std() ** 2
    if mean0 is not None:
        mean[0] = mean0
    if cov0 is not None:
        cov[0] = cov0
    D = np.diag([market.sigma_X ** 2, storage.sigma_L ** 2])
    kap = market.kappa

    def rhs(tt, mu, P, g0, g):
        F = np.array([[-kap, 0.0], [g[0], g[1]]])
        f0 = np.array([market.drift_const(tt), g0])
        return f0 + F @ mu, F @ P + P @ F.T + D

    for n in range(N - 1):
        h = t[n + 1] - t[n]
        g0, g = policy.c0[n], policy.c[n]           # constant on the step
        mu, P = mean[n], cov[n]
        a = rhs(t[n], mu, P, g0, g)
        b = rhs(t[n] + h / 2, mu + h / 2 * a[0], P + h / 2 * a[1], g0, g)
        c = rhs(t[n] + h / 2, mu + h / 2 * b[0], P + h / 2 * b[1], g0, g)
        d = rhs(t[n + 1], mu + h * c[0], P + h * c[1], g0, g)
        mean[n + 1] = mu + h / 6 * (a[0] + 2 * b[0] + 2 * c[0] + d[0])
        Pn = P + h / 6 * (a[1] + 2 * b[1] + 2 * c[1] + d[1])
        cov[n + 1] = 0.5 * (Pn + Pn.T)
    return Moments(t, mean, cov)


def periodic_moments(market: MarketModel, storage: StorageModel, policy: AffineField,
                     tol: float = 1e-10, max_iter: int = 5000) -> Moments:
    """Moments of theta = (X, L) in the periodic regime on one period.

    The one-period maps are affine: mean(P) = M mean(0) + m and
    cov(P) = M cov(0) M' + C, with M the transition matrix of the closed
    loop. They are solved exactly (linear system and discrete Lyapunov
    equation) rather than by iteration. Requires a stable closed loop
    (spectral radius of M < 1), which holds when nu > 0.
    """
    from scipy.linalg import solve_discrete_lyapunov
    z = np.zeros(2)
    base = closed_loop_moments(market, storage, policy, mean0=z, cov0=np.zeros((2, 2)))
    m, C = base.mean[-1], base.cov[-1]
    M = np.empty((2, 2))
    for j in range(2):
        e = np.zeros(2)
        e[j] = 1.0
        M[:, j] = closed_loop_moments(market, storage, policy, mean0=e,
                                      cov0=np.zeros((2, 2))).mean[-1] - m
    rho = float(np.max(np.abs(np.linalg.eigvals(M))))
    if rho >= 1.0:
        raise ValueError(f"closed loop not stable over one period (spectral radius {rho:.4f})")
    mean0 = np.linalg.solve(np.eye(2) - M, m)
    cov0 = solve_discrete_lyapunov(M, C)
    return closed_loop_moments(market, storage, policy, mean0=mean0, cov0=0.5 * (cov0 + cov0.T))


def _affine_mean_var(u0, u, mom: Moments):
    m = u0 + np.einsum("nj,nj->n", u, mom.mean)
    v = np.einsum("ni,nij,nj->n", u, mom.cov, u)
    return m, np.maximum(v, 0.0)


def _e_prod(u0, u, v0, v, mom: Moments):
    mu_u = u0 + np.einsum("nj,nj->n", u, mom.mean)
    mu_v = v0 + np.einsum("nj,nj->n", v, mom.mean)
    return mu_u * mu_v + np.einsum("ni,nij,nj->n", u, mom.cov, v)


def _positive_part_mean(m, sd):
    sd = np.maximum(sd, 1e-300)
    z = np.clip(m / sd, -40.0, 40.0)
    return m * norm.cdf(z) + sd * norm.pdf(z)


def _rates(market, storage, prefs, mom: Moments, t, g0, g, qb, contract_coefs=None):
    """Expected instantaneous rates at the moments ``mom`` (already sliced)."""
    n = t.size
    e_x = np.tile([1.0, 0.0], (n, 1))
    e_l = np.tile([0.0, 1.0], (n, 1))
    zero = np.zeros(n)
    lb = storage.reference.lbar(t)
    al, be = market.alpha, market.beta
    s0, s = al + be * g0, be * e_x + be * g                         # price S
    E_qS = _e_prod(g0, g, s0, s, mom)
    E_dev = _e_prod(g0 - qb, g, g0 - qb, g, mom)
    E_soc = _e_prod(-lb, e_l, -lb, e_l, mom)
    E_S, V_S = _affine_mean_var(s0, s, mom)
    E_q, V_q = _affine_mean_var(g0, g, mom)
    E_L, V_L = _affine_mean_var(zero, e_l, mom)
    E_S0, V_S0 = _affine_mean_var(al + zero, be * e_x, mom)
    out = {"E_F": E_qS + storage.gamma * E_dev + 0.5 * storage.nu * E_soc, "E_qS": E_qS,
           "E_S": E_S, "V_S": V_S, "E_S2": E_S ** 2 + V_S, "E_q": E_q, "sd_q": np.sqrt(V_q),
           "E_L": E_L, "sd_L": np.sqrt(V_L), "E_S0": E_S0, "V_S0": V_S0}
    out["q_plus"] = _positive_part_mean(E_q, out["sd_q"])
    out["q_minus"] = _positive_part_mean(-E_q, out["sd_q"])
    # E[u+ S] for jointly Gaussian (u, S): E[S] E[u+] + Cov(u, S) Phi(E[u]/sd(u))
    cov_qS = np.einsum("ni,nij,nj->n", g, mom.cov, s)
    sdq = np.maximum(out["sd_q"], 1e-12)
    from scipy.stats import norm as _norm
    out["charge_cost"] = E_S * out["q_plus"] + cov_qS * _norm.cdf(np.clip(E_q / sdq, -40, 40))
    if contract_coefs is not None:
        z0, zc, l0_, lc = contract_coefs
        E_Z2 = _e_prod(z0, zc, z0, zc, mom)
        E_L2 = _e_prod(l0_, lc, l0_, lc, mom)
        out["premium"] = 0.5 * prefs.eta_A * (market.sigma_X ** 2 * E_Z2 + storage.sigma_L ** 2 * E_L2)
    return out


def expected_metrics(market: MarketModel, storage: StorageModel, prefs: Preferences,
                     policy: AffineField, mom: Moments, window: tuple[int, int],
                     contract: ContractFeedback | None = None, z: float = 1.6448536) -> dict:
    """Expected daily quantities over the steps [i_a, i_b).

    On each step the feedback coefficients are those of the step (as in the
    moment ODE), the reference qbar is taken inside the step, and time
    integrals use the trapezoidal rule (second order, no bias from the
    discontinuities of qbar at the hour boundaries).
    """
    i_a, i_b = window
    times = mom.times
    dt = times[i_a + 1:i_b + 1] - times[i_a:i_b]
    g0, g = policy.c0[i_a:i_b], policy.c[i_a:i_b]
    eps = 1e-9
    cc = None
    if contract is not None:
        cc = (contract.Z.c0[i_a:i_b], contract.Z.c[i_a:i_b],
              contract.Lam.c0[i_a:i_b], contract.Lam.c[i_a:i_b])
    tl, tr = times[i_a:i_b], times[i_a + 1:i_b + 1]
    left = _rates(market, storage, prefs, Moments(tl, mom.mean[i_a:i_b], mom.cov[i_a:i_b]),
                  tl, g0, g, storage.reference.qbar(tl + eps), cc)
    right = _rates(market, storage, prefs, Moments(tr, mom.mean[i_a + 1:i_b + 1], mom.cov[i_a + 1:i_b + 1]),
                   tr, g0, g, storage.reference.qbar(tr - eps), cc)
    integ = lambda key: float(np.sum(0.5 * dt * (left[key] + right[key])))
    avg = lambda key: integ(key) / float(np.sum(dt))
    mean_S, mean_S2 = avg("E_S"), avg("E_S2")
    mean_S0 = avg("E_S0")
    mean_S02 = float(np.sum(0.5 * dt * (left["E_S0"] ** 2 + left["V_S0"] + right["E_S0"] ** 2
                                        + right["V_S0"]))) / float(np.sum(dt))
    E_L, sd_L, E_q, sd_q = left["E_L"], left["sd_L"], left["E_q"], left["sd_q"]
    out = {
        "expected_profit": -integ("E_F"),                        # kEUR/day
        "expected_market_revenue": -integ("E_qS"),
        "expected_principal_cost": prefs.delta * integ("E_S2"),
        "charged_energy": integ("q_plus"),                       # GWh/day
        "charging_cost": integ("charge_cost"),                   # kEUR/day, E[int u+ S dt]
        "discharged_energy": integ("q_minus"),
        "soc_band": float(np.max(E_L + z * sd_L) - np.min(E_L - z * sd_L)),
        "soc_mean_range": float(np.ptp(E_L)),
        "power_q95": float(np.max(np.abs(E_q) + z * sd_q)),
        "price_mean": mean_S,
        "price_std_total": float(np.sqrt(max(mean_S2 - mean_S ** 2, 0.0))),
        "price_std_no_storage": float(np.sqrt(max(mean_S02 - mean_S0 ** 2, 0.0))),
        "profiles": {"t": tl, "E_q": E_q, "sd_q": sd_q, "E_L": E_L, "sd_L": sd_L,
                     "E_S": left["E_S"], "sd_S": np.sqrt(left["V_S"]), "E_S_no_storage": left["E_S0"]},
    }
    if contract is not None:
        # E[dY]/dt = E[F] + risk premium (the -H + Z b + Lambda q terms cancel)
        out["expected_transfer_increment"] = integ("E_F") + integ("premium")
    return out
