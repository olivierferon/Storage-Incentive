"""Monte Carlo simulation of demand, storage policies and contracts.

The OU part is simulated with its exact Gaussian transition. The contract
uses the *realised* increments dX and dL (Ito left-point rule), so the same
Brownian motions drive the state and the contract by construction.
"""

from __future__ import annotations

import numpy as np
from scipy.special import logsumexp

from .model import MarketModel, Preferences, StorageModel
from .problems import AffineField, ContractFeedback


def certainty_equivalent(wealth: np.ndarray, eta: float) -> float:
    """CE = -(1/eta) log E[exp(-eta W)], computed with logsumexp."""
    w = np.asarray(wealth, dtype=float).ravel()
    if w.size == 0 or not np.all(np.isfinite(w)):
        raise ValueError("wealth must be non-empty and finite.")
    return float(-(logsumexp(-eta * w) - np.log(w.size)) / eta)


def simulate_demand(market: MarketModel, times: np.ndarray, n_paths: int,
                    rng: np.random.Generator, stationary_start: bool = False) -> np.ndarray:
    """X = m(t) + E, E exact OU. Returns array (n_paths, N)."""
    dt = np.diff(times)
    E = np.empty((n_paths, times.size))
    E[:, 0] = rng.standard_normal(n_paths) * market.stationary_std() if stationary_start else 0.0
    phi = np.exp(-market.kappa * dt)
    sd = market.sigma_X * np.sqrt((1 - phi ** 2) / (2 * market.kappa))
    for n in range(times.size - 1):
        E[:, n + 1] = phi[n] * E[:, n] + sd[n] * rng.standard_normal(n_paths)
    return market.m(times)[None, :] + E


def simulate_policy(market: MarketModel, storage: StorageModel, prefs: Preferences,
                    policy: AffineField, X: np.ndarray, rng: np.random.Generator,
                    l0: float | None = None, contract: ContractFeedback | None = None,
                    Y0: float = 0.0) -> dict:
    """Simulate q = g0 + g.(X, L) on the paths X.

    Returns per-step arrays (left-point): q, L, S, agent running cost F,
    principal running cost delta S^2 and, with a contract, Y.
    """
    times = policy.times
    n_paths, N = X.shape
    dt = np.diff(times)
    ref = storage.reference
    qb = ref.qbar(times + 1e-9)
    lb = ref.lbar(times)
    L = np.empty((n_paths, N))
    q = np.empty((n_paths, N))
    L[:, 0] = ref.lbar(0.0) if l0 is None else l0
    Y = None
    if contract is not None:
        Y = np.empty((n_paths, N))
        Y[:, 0] = Y0
        G = market.beta + storage.gamma
        m_t = market.m(times)
        decay = np.exp(-market.kappa * dt)
    dWL = rng.standard_normal((n_paths, N - 1))
    for n in range(N):
        theta = np.column_stack([X[:, n], L[:, n]])
        q[:, n] = policy(n, theta)
        if n == N - 1:
            break
        L[:, n + 1] = L[:, n] + q[:, n] * dt[n] + storage.sigma_L * np.sqrt(dt[n]) * dWL[:, n]
        if contract is not None:
            Z = contract.Z(n, theta)
            Lam = contract.Lam(n, theta)
            phi = market.alpha + market.beta * X[:, n] - 2 * storage.gamma * qb[n]
            # dY = [1/2 eta_A (s_X^2 Z^2 + s_L^2 Lam^2) - H] dt + Z dX + Lam dL.
            # The term -Z b_X dt of -H is combined with Z dX into
            # Z (dX - E_n[dX]), E_n[dX] being the exact conditional mean of
            # the OU transition: Y - int F is then an exact discrete martingale
            # (up to the risk premium), which removes an O(dt) bias.
            H_wo_z = (-0.5 * storage.nu * (L[:, n] - lb[n]) ** 2
                      - storage.gamma * qb[n] ** 2 + (Lam - phi) ** 2 / (4 * G))
            drift = 0.5 * prefs.eta_A * (market.sigma_X ** 2 * Z ** 2
                                         + storage.sigma_L ** 2 * Lam ** 2) - H_wo_z
            dX = X[:, n + 1] - X[:, n]
            cond_mean_dX = (m_t[n + 1] - m_t[n]) + (decay[n] - 1.0) * (X[:, n] - m_t[n])
            Y[:, n + 1] = (Y[:, n] + drift * dt[n] + Z * (dX - cond_mean_dX)
                           + Lam * (L[:, n + 1] - L[:, n]))
    S = market.alpha + market.beta * (X + q)
    F = q * S + storage.gamma * (q - qb) ** 2 + 0.5 * storage.nu * (L - lb) ** 2
    return {"q": q, "L": L, "S": S, "F": F, "principal_rate": prefs.delta * S ** 2, "Y": Y,
            "dt": np.r_[dt, 0.0]}


def window_sum(rate: np.ndarray, dt: np.ndarray, window: tuple[int, int]) -> np.ndarray:
    """Left-point integral of a (n_paths, N) rate over indices [i_a, i_b)."""
    i_a, i_b = window
    return np.sum(rate[:, i_a:i_b] * dt[None, i_a:i_b], axis=1)
