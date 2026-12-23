"""Numerical checks. Run with `python tests/test_all.py` (or pytest)."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402

from storage_incentives import (DUCK_CURVE_GW, MarketModel, PeriodicProfile, Preferences,  # noqa: E402
                                ReferencePolicy, StorageModel, TimeGrid, solve_quadratic_hjb)
from storage_incentives.calibration import calibrate, synthetic_market_data  # noqa: E402
from storage_incentives.experiments import StudyConfig, evaluate_storage, mc_validation  # noqa: E402
from storage_incentives.moments import closed_loop_moments, expected_metrics  # noqa: E402
from storage_incentives.problems import (PAConstants, agent_merchant_coefficients,  # noqa: E402
                                         merchant_feedback)
from storage_incentives.riccati import Coefficients, radon_existence_check  # noqa: E402
from storage_incentives.simulation import simulate_demand, simulate_policy, window_sum  # noqa: E402


def _setup(gamma=0.5, nu=2.0):
    prof = PeriodicProfile.from_raw(DUCK_CURVE_GW)
    mk = MarketModel(21.4, 1.83, 0.17, 1.44, prof)
    ref = ReferencePolicy.from_profile(prof, 2, 8.0, 5.0, "path")
    return mk, StorageModel(gamma, nu, 0.01, ref), Preferences(1e-6, 1e-5, 0.36)


def test_scalar_riccati_against_solve_ivp():
    # k' + q + 2 f k + s k^2 = 0, k(T)=0, embedded in d=2
    from scipy.integrate import solve_ivp
    q, f, s, T = 1.3, -0.4, -0.7, 5.0
    coef = lambda t: Coefficients.build(np.size(t), 2, Q=np.diag([q, 0.0]),
                                        F=np.diag([f, 0.0]), S=np.diag([s, 0.0]))
    t = np.linspace(0, T, 501)
    sol = solve_quadratic_hjb(coef, t)
    ref = solve_ivp(lambda _, k: -(q + 2 * f * k + s * k ** 2), (T, 0), [0.0],
                    rtol=1e-12, atol=1e-12, dense_output=True)
    assert np.max(np.abs(sol.K2[:, 0, 0] - ref.sol(t)[0])) < 1e-8


def test_radon_matches_rk4():
    mk, st, pr = _setup()
    coef = agent_merchant_coefficients(mk, st, pr.eta_A)
    Q, F, S = coef.constant_matrices
    from scipy.linalg import expm
    T = 48.0
    H = np.block([[F, S], [-Q, -F.T]])
    W = expm(-H * T) @ np.vstack([np.eye(2), np.zeros((2, 2))])
    K2_radon = W[2:] @ np.linalg.inv(W[:2])
    sol = solve_quadratic_hjb(coef, np.linspace(0, T, 48 * 12 + 1))
    assert np.allclose(sol.K2[0], K2_radon, rtol=1e-5, atol=1e-6)
    assert radon_existence_check(Q, F, S, T)["exists"]


def test_limit_condition_4_delta_gamma():
    # sigma_L = 0: q > 0  <=>  4 delta gamma < 1
    for gamma in (0.3, 0.69, 0.7, 2.0):
        mk, _, pr = _setup()
        st = StorageModel(gamma, 1.0, 0.0)
        K = PAConstants.compute(mk, st, pr)
        assert (K.q > 0) == (4 * pr.delta * gamma < 1)


def test_calibration_recovers_ou():
    df, cost = synthetic_market_data("2018-01-01", "2020-01-01", seed=11)
    c = calibrate(df, cost, mode="global", price_method="pooled", delta="imbalance")
    cw = calibrate(df, mode="global")              # within-day slope, delta = 1/(2 beta)
    assert abs(cw.beta / 1.83 - 1) < 0.05
    assert abs(cw.delta - 0.5 / cw.beta) < 1e-12
    assert abs(c.kappa / 0.17 - 1) < 0.12
    assert abs(c.sigma_X / 1.44 - 1) < 0.05
    assert abs(c.beta / 1.83 - 1) < 0.05
    assert abs(c.delta / 0.36 - 1) < 0.05


def test_moments_match_monte_carlo():
    mk, st, pr = _setup()
    grid = TimeGrid(n_days=4, steps_per_hour=12, eval_day=2)
    sol = solve_quadratic_hjb(agent_merchant_coefficients(mk, st, pr.eta_A), grid.times)
    fb = merchant_feedback(sol, mk, st)
    em = expected_metrics(mk, st, pr, fb, closed_loop_moments(mk, st, fb), grid.eval_bounds)
    X = simulate_demand(mk, grid.times, 20000, np.random.default_rng(0))
    sim = simulate_policy(mk, st, pr, fb, X, np.random.default_rng(1))
    w = -window_sum(sim["F"], sim["dt"], grid.eval_bounds)
    assert abs(w.mean() - em["expected_profit"]) < 4 * w.std() / np.sqrt(w.size) + 1e-2 * abs(w.mean())


def test_hjb_vs_monte_carlo_and_contract():
    mk, st, pr = _setup()
    grid = TimeGrid(n_days=2, steps_per_hour=30, eval_day=0)
    v = mc_validation(mk, pr, st, grid, n_paths=20000, Y0=500.0)
    assert abs(v["agent_merchant_MC"] - v["agent_merchant_HJB"]) < 0.02 * abs(v["agent_merchant_HJB"]) + 4 * v["agent_merchant_se"]
    assert abs(v["agent_contract_MC"] - v["agent_contract_target"]) < 4 * v["agent_contract_se"]
    assert abs(v["principal_contract_MC"] - v["principal_contract_HJB"]) < 4 * v["principal_contract_se"] + 1e-3 * abs(v["principal_contract_HJB"])


def test_contract_dominates_subsidy():
    mk, st, pr = _setup()
    r = evaluate_storage(mk, pr, st, StudyConfig())
    assert r["surplus_check"] > -1e-6 * abs(r["v_con"])
    assert r["gain_contract"] >= r["gain_subsidy"] - 1e-6 * abs(r["v_con"])
    assert r["periodicity_error"] < 1e-2
    assert abs(r["check_expected_profit_vs_value_agent"]) < 5e-3 * abs(r["CE_agent_merchant"])


def test_periodic_solution_matches_long_horizon():
    """Periodic fixed point = middle day of a long horizon; exact periodicity."""
    from dataclasses import replace as _rep
    mk, st, pr = _setup()
    cfg = StudyConfig()
    long_ = evaluate_storage(mk, pr, st, _rep(cfg, grid=TimeGrid(10, 12, 5)))
    per = evaluate_storage(mk, pr, st, _rep(cfg, horizon="periodic"))
    assert per["periodicity_error"] < 1e-8
    for k in ("CE_agent_merchant", "v_nom", "v_merch", "v_con", "discharged_merchant", "soc_band_merchant"):
        assert abs(per[k] - long_[k]) < 1e-4 * max(1.0, abs(long_[k])), (k, per[k], long_[k])


def test_capacity_cost_and_losses():
    """Annualised capacity cost and loss cost (E[u+ S]) against Monte Carlo."""
    from storage_incentives.costs import StorageCost, capital_recovery_factor
    c = StorageCost(capex_eur_per_kwh=100.0, wacc=0.0, life_years=10.0, fom_share=0.0)
    assert abs(c.annual_cost_per_mw(2.0) - 20.0) < 1e-12          # 200 kEUR/MW over 10 years
    assert abs(capital_recovery_factor(0.07, 15) - 0.109795) < 1e-5
    rng = np.random.default_rng(0)
    m = np.array([0.3, 1.0]); P = np.array([[1.0, 0.6], [0.6, 2.0]])
    smp = rng.multivariate_normal(m, P, 2_000_000)
    from scipy.stats import norm
    exact = m[1] * (m[0] * norm.cdf(m[0]) + norm.pdf(m[0])) + P[0, 1] * norm.cdf(m[0])
    mc = np.mean(np.maximum(smp[:, 0], 0) * smp[:, 1])
    assert abs(exact - mc) < 5e-3


if __name__ == "__main__":
    tests = [(k, v) for k, v in dict(globals()).items() if k.startswith("test_")]
    failed = 0
    for name, fn in tests:
        try:
            fn()
            print(f"PASS {name}")
        except Exception as exc:  # noqa: BLE001
            failed += 1
            print(f"FAIL {name}: {exc!r}")
    sys.exit(failed)
