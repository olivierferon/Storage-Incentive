"""Coefficients of the four quadratic HJB equations used in the study.

1. Agent alone (merchant storage, no contract)          -> Appendix B
2. Principal with optimal contract (Principal-Agent)    -> eq. (46)
3. Principal without storage (nominal cost)             -> eq. (42)
4. Principal facing a given linear storage policy       -> policy evaluation
   (e.g. merchant storage with a lump-sum subsidy)

All share theta = (x, l) and the drift of x:  m'(t) + kappa (m(t) - x).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .model import MarketModel, Preferences, StorageModel
from .riccati import Coefficients, QuadraticSolution, radon_existence_check

_EPS_T = 1e-9


def _Gamma(market: MarketModel, storage: StorageModel) -> float:
    return market.beta + storage.gamma


# ---------------------------------------------------------------------------
# Principal-Agent constants (Section 2.3 / Appendix)
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class PAConstants:
    Gamma: float
    Delta: float
    C1: float
    C2: float
    C3: float
    q: float
    a: float
    s: float
    eta_bar: float

    @classmethod
    def compute(cls, market: MarketModel, storage: StorageModel, prefs: Preferences):
        al, be = market.alpha, market.beta
        G = _Gamma(market, storage)
        dl, sL2 = prefs.delta, storage.sigma_L ** 2
        Delta = (prefs.eta_A + prefs.eta_P) * sL2 + 1 / (2 * G) + dl * be ** 2 / (2 * G ** 2)
        C1 = be * (1 - be / (2 * G))
        C2 = 1 / (2 * G) + prefs.eta_P * sL2
        C3 = 2 * dl - dl ** 2 * be ** 2 / (Delta * G ** 2)
        q = be ** 2 / (2 * G) - C1 ** 2 * C3
        a = -be / (2 * G) - dl * be * C1 * C2 / (Delta * G)
        s = -prefs.eta_P * sL2 + C2 ** 2 / Delta
        return cls(G, Delta, C1, C2, C3, q, a, s, prefs.eta_bar)

    def C0(self, market: MarketModel, storage: StorageModel, t):
        qb = storage.reference.qbar(t)
        return market.alpha - market.beta * (market.alpha - 2 * storage.gamma * qb) / (2 * self.Gamma)


# ---------------------------------------------------------------------------
# 1. Agent alone
# ---------------------------------------------------------------------------

def agent_merchant_coefficients(market: MarketModel, storage: StorageModel, eta_A: float):
    G = _Gamma(market, storage)
    be, ga, nu = market.beta, storage.gamma, storage.nu
    sX2, sL2 = market.sigma_X ** 2, storage.sigma_L ** 2
    sA = 1 / (2 * G) - eta_A * sL2
    if sA <= 0:
        raise ValueError("Sufficient condition 1/(2 Gamma) - eta_A sigma_L^2 > 0 fails.")
    Q = np.diag([be ** 2 / (2 * G), -nu])
    F = np.array([[-market.kappa, 0.0], [-be / (2 * G), 0.0]])
    S = np.diag([-eta_A * sX2, sA])
    Sig = np.diag([sX2, sL2])

    def coef(t):
        t = np.atleast_1d(t)
        qb, lb = storage.reference.qbar(t), storage.reference.lbar(t)
        ab = market.alpha - 2 * ga * qb
        a0 = ab ** 2 / (4 * G) - ga * qb ** 2 - 0.5 * nu * lb ** 2
        b = np.stack([be * ab / (2 * G), nu * lb], axis=-1)
        c = np.stack([market.drift_const(t), -ab / (2 * G)], axis=-1)
        return Coefficients.build(t.size, 2, a0=a0, b=b, Q=Q, c=c, F=F, S=S, Sigma=Sig)

    coef.constant_matrices = (Q, F, S)
    return coef


# ---------------------------------------------------------------------------
# 2. Principal with optimal contract
# ---------------------------------------------------------------------------

def principal_agent_coefficients(market: MarketModel, storage: StorageModel, prefs: Preferences):
    K = PAConstants.compute(market, storage, prefs)
    ga, nu, be, dl = storage.gamma, storage.nu, market.beta, prefs.delta
    sX2, sL2 = market.sigma_X ** 2, storage.sigma_L ** 2
    if K.s <= 0:
        raise ValueError(f"Condition s > 0 fails (s = {K.s:.3g}).")
    Q = np.diag([K.q, -nu])
    F = np.array([[-market.kappa, 0.0], [K.a, 0.0]])
    S = np.diag([-K.eta_bar * sX2, K.s])
    Sig = np.diag([sX2, sL2])

    def coef(t):
        t = np.atleast_1d(t)
        qb, lb = storage.reference.qbar(t), storage.reference.lbar(t)
        ab = market.alpha - 2 * ga * qb
        C0 = K.C0(market, storage, t)
        a0 = -0.5 * K.C3 * C0 ** 2 - ga * qb ** 2 - 0.5 * nu * lb ** 2 + ab ** 2 / (4 * K.Gamma)
        b = np.stack([be * ab / (2 * K.Gamma) - C0 * K.C1 * K.C3, nu * lb], axis=-1)
        c = np.stack([market.drift_const(t),
                      -ab / (2 * K.Gamma) - dl * be * C0 * K.C2 / (K.Delta * K.Gamma)], axis=-1)
        return Coefficients.build(t.size, 2, a0=a0, b=b, Q=Q, c=c, F=F, S=S, Sigma=Sig)

    coef.constant_matrices = (Q, F, S)
    coef.constants = K
    return coef


# ---------------------------------------------------------------------------
# 3. Principal without storage
# ---------------------------------------------------------------------------

def principal_nominal_coefficients(market: MarketModel, prefs: Preferences, risk_eta: float | None = None):
    """No storage. risk_eta: risk aversion applied to X-risk (default eta_P;
    eta_bar gives the Principal's value when X-risk is optimally shared with the Agent)."""
    al, be, dl = market.alpha, market.beta, prefs.delta
    risk_eta = prefs.eta_P if risk_eta is None else risk_eta
    sX2 = market.sigma_X ** 2
    Q = np.diag([-2 * dl * be ** 2, 0.0])
    F = np.array([[-market.kappa, 0.0], [0.0, 0.0]])
    S = np.diag([-risk_eta * sX2, 0.0])
    Sig = np.diag([sX2, 0.0])

    def coef(t):
        t = np.atleast_1d(t)
        c = np.stack([market.drift_const(t), np.zeros(t.size)], axis=-1)
        b = np.array([-2 * dl * al * be, 0.0])
        return Coefficients.build(t.size, 2, a0=-dl * al ** 2, b=b, Q=Q, c=c, F=F, S=S, Sigma=Sig)

    return coef


# ---------------------------------------------------------------------------
# Linear feedbacks
# ---------------------------------------------------------------------------

@dataclass
class AffineField:
    """f(t_i, theta) = c0[i] + c[i] . theta on the grid ``times``."""

    times: np.ndarray
    c0: np.ndarray   # (N,)
    c: np.ndarray    # (N, 2)

    def __call__(self, i, theta):
        return self.c0[i] + np.asarray(theta) @ self.c[i]

    def interp(self, t):
        t = np.atleast_1d(np.asarray(t, dtype=float))
        # piecewise constant on [t_i, t_{i+1}) : consistent with left-point use
        idx = np.clip(np.searchsorted(self.times, t, side="right") - 1, 0, self.times.size - 1)
        return self.c0[idx], self.c[idx]


def merchant_feedback(sol: QuadraticSolution, market: MarketModel, storage: StorageModel):
    """q* = (u_l - alpha - beta x + 2 gamma qbar) / (2 Gamma)."""
    G = _Gamma(market, storage)
    qb = storage.reference.qbar(sol.times + _EPS_T)
    g0 = (sol.K1[:, 1] - market.alpha + 2 * storage.gamma * qb) / (2 * G)
    g = np.stack([sol.K2[:, 1, 0] - market.beta, sol.K2[:, 1, 1]], axis=-1) / (2 * G)
    return AffineField(sol.times, g0, g)


@dataclass
class ContractFeedback:
    q: AffineField
    Z: AffineField
    Lam: AffineField


def contract_feedback(sol: QuadraticSolution, market: MarketModel, storage: StorageModel,
                      prefs: Preferences) -> ContractFeedback:
    """Optimal (Z, Lambda) of the Principal and induced storage decision."""
    K = PAConstants.compute(market, storage, prefs)
    t = sol.times + _EPS_T
    be, dl = market.beta, prefs.delta
    qb = storage.reference.qbar(t)
    C0 = K.C0(market, storage, t)
    w = prefs.eta_P / (prefs.eta_A + prefs.eta_P)
    Z = AffineField(sol.times, w * sol.K1[:, 0], w * sol.K2[:, 0, :])
    lam0 = (K.C2 * sol.K1[:, 1] - dl * be * C0 / K.Gamma) / K.Delta
    lam = np.stack([K.C2 * sol.K2[:, 1, 0] - dl * be * K.C1 / K.Gamma,
                    K.C2 * sol.K2[:, 1, 1]], axis=-1) / K.Delta
    g0 = (lam0 - market.alpha + 2 * storage.gamma * qb) / (2 * K.Gamma)
    g = np.stack([lam[:, 0] - be, lam[:, 1]], axis=-1) / (2 * K.Gamma)
    return ContractFeedback(q=AffineField(sol.times, g0, g), Z=Z,
                            Lam=AffineField(sol.times, lam0, lam))


# ---------------------------------------------------------------------------
# 4. Principal facing a given linear policy
# ---------------------------------------------------------------------------

def principal_under_policy_coefficients(market: MarketModel, storage: StorageModel,
                                        prefs: Preferences, policy: AffineField):
    """CE of -int delta S^2 dt when q = g0 + g.theta (no transfer)."""
    al, be, dl = market.alpha, market.beta, prefs.delta
    sX2, sL2 = market.sigma_X ** 2, storage.sigma_L ** 2
    Sig = np.diag([sX2, sL2])

    def coef(t):
        t = np.atleast_1d(t)
        g0, g = policy.interp(t)
        s0 = al + be * g0
        s = np.stack([be + be * g[:, 0], be * g[:, 1]], axis=-1)
        a0 = -dl * s0 ** 2
        b = -2 * dl * s0[:, None] * s
        Q = -2 * dl * s[:, :, None] * s[:, None, :]
        c = np.stack([market.drift_const(t), g0], axis=-1)
        F = np.zeros((t.size, 2, 2))
        F[:, 0, 0] = -market.kappa
        F[:, 1, :] = g
        return Coefficients.build(t.size, 2, a0=a0, b=b, Q=Q, c=c, F=F,
                                  S=-prefs.eta_P * Sig, Sigma=Sig)

    return coef


# ---------------------------------------------------------------------------
# Diagnostics for Proposition 2 / 3
# ---------------------------------------------------------------------------

def existence_diagnostics(market: MarketModel, storage: StorageModel, prefs: Preferences,
                          T: float) -> dict:
    K = PAConstants.compute(market, storage, prefs)
    G = K.Gamma
    out = {
        "Gamma": G, "Delta": K.Delta, "C1": K.C1, "C2": K.C2, "C3": K.C3,
        "q": K.q, "a": K.a, "s": K.s, "eta_bar": K.eta_bar,
        "4*delta*gamma": 4 * prefs.delta * storage.gamma,
        "s_agent": 1 / (2 * G) - prefs.eta_A * storage.sigma_L ** 2,
    }
    # Blow-up of the uncoupled x-x Riccati component occurs only if
    # kappa^2 + q eta_bar sigma_X^2 < 0 (heuristic scalar bound).
    out["kappa2_plus_q_etabar_sigX2"] = market.kappa ** 2 + K.q * K.eta_bar * market.sigma_X ** 2
    Qp, Fp, Sp = principal_agent_coefficients(market, storage, prefs).constant_matrices
    Qa, Fa, Sa = agent_merchant_coefficients(market, storage, prefs.eta_A).constant_matrices
    out["radon_principal"] = radon_existence_check(Qp, Fp, Sp, T)
    out["radon_agent"] = radon_existence_check(Qa, Fa, Sa, T)
    return out
