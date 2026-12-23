"""Generic solver for semilinear HJB equations with quadratic solutions.

Equation (d = dimension of theta):

    0 = d_t u + a0 + b.theta + 1/2 theta'Q theta
          + (c + F theta).Du + 1/2 Du'S Du + 1/2 Tr(Sigma D^2 u),
    u(T, .) = 0,

F is the drift matrix (the paper writes theta'A Du, i.e. F = A').
With u = K0 + K1.theta + 1/2 theta'K2 theta:

    K2' + Q + F'K2 + K2 F + K2 S K2 = 0,
    K1' + b + K2 c + (F' + K2 S) K1 = 0,
    K0' + a0 + c.K1 + 1/2 K1'S K1 + 1/2 Tr(Sigma K2) = 0,

all with zero terminal condition. Integration: classical RK4 backward on the
simulation grid. Coefficients are evaluated just inside each step so that
the piecewise-constant reference policy qbar is integrated exactly.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import numpy as np
from scipy.linalg import expm


class RiccatiBlowUp(RuntimeError):
    """Raised when the matrix Riccati equation explodes on [0, T]."""


@dataclass
class Coefficients:
    """Arrays over n time points: a0 (n,), b, c (n,d), Q, F, S, Sigma (n,d,d)."""

    a0: np.ndarray
    b: np.ndarray
    Q: np.ndarray
    c: np.ndarray
    F: np.ndarray
    S: np.ndarray
    Sigma: np.ndarray

    @classmethod
    def build(cls, n: int, d: int, **kw) -> "Coefficients":
        shapes = {"a0": (n,), "b": (n, d), "c": (n, d),
                  "Q": (n, d, d), "F": (n, d, d), "S": (n, d, d), "Sigma": (n, d, d)}
        out = {}
        for key, shape in shapes.items():
            val = np.asarray(kw.get(key, 0.0), dtype=float)
            out[key] = np.array(np.broadcast_to(val, shape), dtype=float)
        return cls(**out)


CoefficientFn = Callable[[np.ndarray], Coefficients]


@dataclass
class QuadraticSolution:
    times: np.ndarray
    K0: np.ndarray   # (N,)
    K1: np.ndarray   # (N, d)
    K2: np.ndarray   # (N, d, d)

    def value(self, i: int, theta: np.ndarray) -> float:
        theta = np.asarray(theta, dtype=float)
        return float(self.K0[i] + self.K1[i] @ theta + 0.5 * theta @ self.K2[i] @ theta)

    def gradient(self, i: int, theta: np.ndarray) -> np.ndarray:
        """Du at time index i; theta may have shape (d,) or (n_paths, d)."""
        return self.K1[i] + np.asarray(theta) @ self.K2[i].T

    def interp(self, t):
        """Linear interpolation of (K0, K1, K2) at arbitrary times."""
        t = np.atleast_1d(np.asarray(t, dtype=float))
        K0 = np.interp(t, self.times, self.K0)
        d = self.K1.shape[1]
        K1 = np.stack([np.interp(t, self.times, self.K1[:, j]) for j in range(d)], axis=-1)
        K2 = np.empty((t.size, d, d))
        for i in range(d):
            for j in range(d):
                K2[:, i, j] = np.interp(t, self.times, self.K2[:, i, j])
        return K0, K1, K2

    def daily_value(self, i_start: int, i_end: int) -> float:
        """Stationary value of one period: K0(t_a) - K0(t_b).

        Exact for the ergodic daily certainty equivalent when (K1, K2) are
        periodic, which is checked by ``periodicity_error``.
        """
        return float(self.K0[i_start] - self.K0[i_end])

    def expected_value(self, i: int, mean: np.ndarray, cov: np.ndarray) -> float:
        """E[u(t_i, theta)] for theta ~ N(mean, cov)."""
        return float(self.K0[i] + self.K1[i] @ mean
                     + 0.5 * (mean @ self.K2[i] @ mean + np.sum(self.K2[i] * cov)))

    def daily_value_from_moments(self, i_start: int, i_end: int, moments) -> float:
        """E[u(t_a, theta_a)] - E[u(t_b, theta_b)] under the closed-loop law.

        For small risk aversion this equals the expected cash flow of the
        period (dynamic programming identity) and, unlike K0(t_a) - K0(t_b),
        it does not require (K1, K2) to be exactly periodic.
        """
        return (self.expected_value(i_start, moments.mean[i_start], moments.cov[i_start])
                - self.expected_value(i_end, moments.mean[i_end], moments.cov[i_end]))

    def periodicity_error(self, i_start: int, i_end: int) -> float:
        """Largest relative change of a K1 or K2 entry over one period."""
        a = np.r_[self.K1[i_start].ravel(), self.K2[i_start].ravel()]
        b = np.r_[self.K1[i_end].ravel(), self.K2[i_end].ravel()]
        return float(np.max(np.abs(a - b) / np.maximum(np.abs(a), 1e-8)))


def _rhs(K1, K2, a0, b, Q, c, F, S, Sig):
    KS = K2 @ S
    dK2 = -(Q + F.T @ K2 + K2 @ F + KS @ K2)
    dK1 = -(b + K2 @ c + F.T @ K1 + KS @ K1)
    dK0 = -(a0 + c @ K1 + 0.5 * K1 @ S @ K1 + 0.5 * np.sum(Sig * K2))
    return dK0, dK1, dK2


def solve_quadratic_hjb(coef_fn: CoefficientFn, times: np.ndarray,
                        blowup_threshold: float = 1e12, terminal=None) -> QuadraticSolution:
    """Backward RK4. ``terminal`` = (K0(T), K1(T), K2(T)); default zero, i.e. u(T,.) = 0."""
    times = np.asarray(times, dtype=float)
    if times.ndim != 1 or times.size < 2 or np.any(np.diff(times) <= 0):
        raise ValueError("times must be strictly increasing with >= 2 points.")
    N = times.size
    eps = 1e-9 * np.min(np.diff(times))
    CL = coef_fn(times[:-1] + eps)                 # left end of each step
    CM = coef_fn(0.5 * (times[:-1] + times[1:]))   # midpoint
    CR = coef_fn(times[1:] - eps)                  # right end of each step
    d = CL.b.shape[1]

    K0 = np.zeros(N)
    K1 = np.zeros((N, d))
    K2 = np.zeros((N, d, d))
    if terminal is None:
        k0, k1, k2 = 0.0, np.zeros(d), np.zeros((d, d))
    else:
        k0 = float(terminal[0])
        k1 = np.array(terminal[1], dtype=float).reshape(d)
        k2 = np.array(terminal[2], dtype=float).reshape(d, d)
    K0[-1], K1[-1], K2[-1] = k0, k1, k2

    def pick(C, n):
        return C.a0[n], C.b[n], C.Q[n], C.c[n], C.F[n], C.S[n], C.Sigma[n]

    for n in range(N - 2, -1, -1):
        h = times[n + 1] - times[n]
        cR, cM, cL = pick(CR, n), pick(CM, n), pick(CL, n)
        # Backward integration: y(t_n) = y(t_{n+1}) - integral of y'.
        a = _rhs(k1, k2, *cR)
        b_ = _rhs(k1 - 0.5 * h * a[1], k2 - 0.5 * h * a[2], *cM)
        c_ = _rhs(k1 - 0.5 * h * b_[1], k2 - 0.5 * h * b_[2], *cM)
        e = _rhs(k1 - h * c_[1], k2 - h * c_[2], *cL)
        k0 = k0 - h / 6.0 * (a[0] + 2 * b_[0] + 2 * c_[0] + e[0])
        k1 = k1 - h / 6.0 * (a[1] + 2 * b_[1] + 2 * c_[1] + e[1])
        k2 = k2 - h / 6.0 * (a[2] + 2 * b_[2] + 2 * c_[2] + e[2])
        k2 = 0.5 * (k2 + k2.T)
        if not np.all(np.isfinite(k2)) or np.max(np.abs(k2)) > blowup_threshold:
            raise RiccatiBlowUp(f"Riccati solution explodes near t = {times[n]:.3f} h.")
        K0[n], K1[n], K2[n] = k0, k1, k2
    return QuadraticSolution(times=times, K0=K0, K1=K1, K2=K2)


# ---------------------------------------------------------------------------
# Periodic (stationary) solution
# ---------------------------------------------------------------------------

@dataclass
class PeriodicInfo:
    iterations: int
    residual: float        # max relative change of (K1, K2) at t = 0 over the last sweep
    converged: bool


def solve_periodic_hjb(coef_fn: CoefficientFn, times: np.ndarray, tol: float = 1e-10,
                       max_iter: int = 2000, blowup_threshold: float = 1e12):
    """Periodic solution of the quadratic HJB on one period [0, P].

    The terminal condition is the continuation value of the next period:
    (K1, K2)(P) = (K1, K2)(0). It is obtained as the fixed point of the
    one-period backward map (value iteration, one period per sweep); once
    K2 has converged, K1 is solved exactly (its equation is linear:
    K1(0) = Phi K1(P) + psi, so K1(0) = (I - Phi)^{-1} psi).

    K0 is normalised by K0(P) = 0, so K0(0) is the daily certainty
    equivalent 'per period' up to the change of K1.theta + 1/2 theta'K2 theta,
    which vanishes in expectation under the periodic law of theta (use
    ``daily_value_from_moments`` with periodic moments).
    The coefficients must be P-periodic (they are here: profile and
    reference policy have period 24 h).
    """
    times = np.asarray(times, dtype=float)
    probe = coef_fn(times[:1])
    d = probe.b.shape[1]
    K1T, K2T = np.zeros(d), np.zeros((d, d))
    res, it = np.inf, 0
    for it in range(1, max_iter + 1):
        sol = solve_quadratic_hjb(coef_fn, times, blowup_threshold, (0.0, K1T, K2T))
        new2 = sol.K2[0]
        res2 = float(np.max(np.abs(new2 - K2T)) / max(np.max(np.abs(new2)), 1e-300))
        K2T, K1T = 0.5 * (new2 + new2.T), sol.K1[0]
        if res2 < tol:
            break
    # Exact K1: affine one-period map K1(0) = Phi K1(P) + psi, with K2 now periodic.
    base = solve_quadratic_hjb(coef_fn, times, blowup_threshold, (0.0, np.zeros(d), K2T))
    psi = base.K1[0]
    Phi = np.empty((d, d))
    for j in range(d):
        e = np.zeros(d)
        e[j] = 1.0
        Phi[:, j] = solve_quadratic_hjb(coef_fn, times, blowup_threshold, (0.0, e, K2T)).K1[0] - psi
    # lstsq: directions absent from the problem (e.g. L in the no-storage
    # benchmark) give a singular I - Phi; the minimum-norm solution sets them to 0.
    K1T = np.linalg.lstsq(np.eye(d) - Phi, psi, rcond=None)[0]
    sol = solve_quadratic_hjb(coef_fn, times, blowup_threshold, (0.0, K1T, K2T))
    res = sol.periodicity_error(0, times.size - 1)
    return sol, PeriodicInfo(it, res, res < 1e-6)


# ---------------------------------------------------------------------------
# Radon's lemma: existence check for constant (Q, F, S)
# ---------------------------------------------------------------------------

def radon_existence_check(Q: np.ndarray, F: np.ndarray, S: np.ndarray, T: float,
                          points_per_chunk: int = 50) -> dict:
    """Check whether K2' + Q + F'K2 + K2F + K2SK2 = 0, K2(T)=0 exists on [0,T].

    Radon's lemma (A = F' in the paper's notation): with
    H = [[A', S], [-Q, -A]] and W' = H W, K2 = W2 W1^{-1} as long as
    det W1 != 0. Note that A' + S K2(t) is time dependent, so W1 is *not*
    a plain matrix exponential; we use the exact
    W(t) = expm(-H (t_k - t)) [I; K2(t_k)] on successive chunks [t_{k-1}, t_k]
    (re-normalised at each chunk, otherwise expm overflows for long T).
    """
    A = F.T
    d = Q.shape[0]
    H = np.block([[A.T, S], [-Q, -A]])
    lam = max(np.max(np.abs(np.linalg.eigvals(H))), 1e-12)
    chunk = min(T, 2.0 / lam)
    K = np.zeros((d, d))
    tau_done, min_det = 0.0, np.inf
    while tau_done < T - 1e-12:
        h = min(chunk, T - tau_done)
        W0 = np.vstack([np.eye(d), K])
        dets = []
        for s_ in np.linspace(0, h, points_per_chunk + 1)[1:]:
            W = expm(-H * s_) @ W0
            dets.append(np.linalg.det(W[:d]))
        dets = np.array(dets)
        min_det = min(min_det, float(np.min(np.abs(dets))))
        if np.any(dets <= 0):
            return {"exists": False, "first_blowup_time_before_T": float(tau_done + h),
                    "eigenvalues_H": np.linalg.eigvals(H)}
        K = W[d:] @ np.linalg.inv(W[:d])
        K = 0.5 * (K + K.T)
        tau_done += h
    return {"exists": True, "first_blowup_time_before_T": None, "K2_at_0": K,
            "min_chunk_det": min_det, "eigenvalues_H": np.linalg.eigvals(H)}
