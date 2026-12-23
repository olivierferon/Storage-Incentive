"""End-to-end study: merchant storage vs subsidy vs optimal contract.

For a given storage (gamma, nu, reference policy) we compute, in the
stationary daily regime, all quantities per day (kEUR/day):

    CE_A      certainty equivalent of the merchant Agent (no contract)
    v_nom     Principal's CE without storage
    v_rs      Principal's CE without storage, X-risk optimally shared
    v_merch   Principal's CE with merchant storage (no transfer)
    v_con     Principal's CE with the optimal contract, *before* paying Y0
    K         capacity cost of the storage (annualised capex + fixed O&M)
    loss_mer, loss_con   round-trip losses (1/eta - 1) E[int u+ S dt]

Options for the Principal (relative to 'no storage'):

    subsidy  : lump sum max(K + loss_mer - CE_A, 0), merchant operation
    contract : optimal contract guaranteeing Y0 to the Agent, with
               Y0 = max(K + loss_con, CE_A - loss_mer + loss_con)
               (the Agent covers its costs and can always stay merchant)

The contract gain is also reported net of the pure risk-sharing gain
v_rs - v_nom, which does not require storage. Break-even capacity costs
(the largest annualised capacity cost the Principal is willing to fund)
are given in kEUR/MW/year and compared with StorageCost presets.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace

import numpy as np
import pandas as pd
from scipy.optimize import brentq

from .model import MarketModel, Preferences, ReferencePolicy, StorageModel, TimeGrid
from .costs import COST_CENTRAL, StorageCost
from .moments import closed_loop_moments, expected_metrics, periodic_moments
from .problems import (
    agent_merchant_coefficients, contract_feedback, existence_diagnostics, merchant_feedback,
    principal_agent_coefficients, principal_nominal_coefficients,
    principal_under_policy_coefficients,
)
from .riccati import solve_periodic_hjb, solve_quadratic_hjb
from .simulation import certainty_equivalent, simulate_demand, simulate_policy, window_sum


@dataclass(frozen=True)
class StudyConfig:
    grid: TimeGrid = field(default_factory=lambda: TimeGrid(n_days=6, steps_per_hour=12, eval_day=3))
    calib_grid: TimeGrid = field(default_factory=lambda: TimeGrid(n_days=5, steps_per_hour=6, eval_day=2))
    sigma_L: float = 0.01
    eta_A: float = 1e-6
    eta_P: float = 1e-5
    duration_h: float = 2.0          # energy / power ratio of the storage
    ref_hours: int | None = None     # length of charge/discharge windows (default: duration)
    ref_depth: float = 0.8           # fraction of E cycled by the reference policy
    soc_mode: str = "path"           # "path" (used in the paper) or "constant"
    gamma: float | None = 0.5        # None -> calibrated on the power target (may be unreachable)
    cost: StorageCost = field(default_factory=lambda: COST_CENTRAL)
    band_z: float = 1.6448536        # 90% two-sided band
    horizon: str = "periodic"        # "long": several days, middle day evaluated;
                                     # "periodic": exact 24h-periodic solution (continuation value)
    include_losses: bool = False     # deduct round-trip losses from the performance measures


class _Solver:
    """Chooses between the long-horizon and the periodic formulation."""

    def __init__(self, grid: TimeGrid, horizon: str):
        if horizon not in ("long", "periodic"):
            raise ValueError("horizon must be 'long' or 'periodic'")
        self.horizon = horizon
        self.grid = grid if horizon == "long" else TimeGrid(1, grid.steps_per_hour, 0)
        self.t = self.grid.times
        self.window = self.grid.eval_bounds
        self.info = []

    def hjb(self, coefs):
        if self.horizon == "long":
            return solve_quadratic_hjb(coefs, self.t)
        sol, info = solve_periodic_hjb(coefs, self.t)
        self.info.append(info)
        return sol

    def moments(self, market, storage, policy):
        if self.horizon == "long":
            return closed_loop_moments(market, storage, policy)
        return periodic_moments(market, storage, policy)


def reference_for(market: MarketModel, energy: float, cfg: StudyConfig) -> ReferencePolicy:
    n = cfg.ref_hours or max(1, int(round(cfg.duration_h)))
    return ReferencePolicy.from_profile(market.profile, n, cfg.ref_depth * energy,
                                        soc_mid=0.5 * energy, soc_mode=cfg.soc_mode)


def _merchant_stats(market, storage, prefs, grid, horizon="long"):
    sv = _Solver(grid, horizon)
    sol = sv.hjb(agent_merchant_coefficients(market, storage, prefs.eta_A))
    fb = merchant_feedback(sol, market, storage)
    mom = sv.moments(market, storage, fb)
    return expected_metrics(market, storage, prefs, fb, mom, sv.window)


def calibrate_penalties(market: MarketModel, prefs: Preferences, energy: float,
                        cfg: StudyConfig, n_iter: int = 4, tol: float = 1e-3):
    """Find (gamma, nu) such that SoC band = energy (and power = energy/duration)."""
    ref = reference_for(market, energy, cfg)
    power = energy / cfg.duration_h
    gamma = cfg.gamma if cfg.gamma is not None else market.beta
    nu = 1.0

    def band(log_nu, g):
        st = StorageModel(g, float(np.exp(log_nu)), cfg.sigma_L, ref)
        return _merchant_stats(market, st, prefs, cfg.calib_grid, cfg.horizon)["soc_band"] - energy

    def pw(log_g, n_):
        st = StorageModel(float(np.exp(log_g)), n_, cfg.sigma_L, ref)
        return _merchant_stats(market, st, prefs, cfg.calib_grid, cfg.horizon)["power_q95"] - power

    def root(f, x0, *args, step=np.log(3.0), max_expand=25):
        """Decreasing f: expand a bracket around x0 geometrically, then Brent."""
        f0 = f(x0, *args)
        direction = 1.0 if f0 > 0 else -1.0     # f decreasing in x
        lo = hi = x0
        f_lo = f_hi = f0
        for _ in range(max_expand):
            x_new = hi + direction * step if direction > 0 else lo + direction * step
            f_new = f(x_new, *args)
            if direction > 0:
                lo, f_lo, hi, f_hi = hi, f_hi, x_new, f_new
            else:
                hi, f_hi, lo, f_lo = lo, f_lo, x_new, f_new
            if np.sign(f_lo) != np.sign(f_hi):
                return brentq(f, lo, hi, args=args, xtol=1e-4)
        raise ValueError("Target not bracketed: capacity/power target unreachable "
                         "(or the time step is too coarse for very large penalties).")

    for _ in range(n_iter):
        nu_old, g_old = nu, gamma
        nu = float(np.exp(root(band, np.log(nu), gamma)))
        if cfg.gamma is not None:
            break
        gamma = float(np.exp(root(pw, np.log(gamma), nu)))
        if abs(nu / nu_old - 1) < tol and abs(gamma / g_old - 1) < tol:
            break
    return StorageModel(gamma, nu, cfg.sigma_L, ref)


def evaluate_storage(market: MarketModel, prefs: Preferences, storage: StorageModel,
                     cfg: StudyConfig) -> dict:
    sv = _Solver(cfg.grid, cfg.horizon)
    ia, ib = sv.window

    solA = sv.hjb(agent_merchant_coefficients(market, storage, prefs.eta_A))
    fbA = merchant_feedback(solA, market, storage)
    momA = sv.moments(market, storage, fbA)
    emA = expected_metrics(market, storage, prefs, fbA, momA, (ia, ib))

    solN = sv.hjb(principal_nominal_coefficients(market, prefs))
    eta_bar = prefs.eta_A * prefs.eta_P / (prefs.eta_A + prefs.eta_P)
    solRS = sv.hjb(principal_nominal_coefficients(market, prefs, risk_eta=eta_bar))
    solM = sv.hjb(principal_under_policy_coefficients(market, storage, prefs, fbA))
    solP = sv.hjb(principal_agent_coefficients(market, storage, prefs))
    cf = contract_feedback(solP, market, storage, prefs)
    momC = sv.moments(market, storage, cf.q)
    emC = expected_metrics(market, storage, prefs, cf.q, momC, (ia, ib), contract=cf)

    # Daily values in the stationary regime (dynamic-programming identity).
    CE_A = solA.daily_value_from_moments(ia, ib, momA)
    v_nom = solN.daily_value_from_moments(ia, ib, momA)      # only X moments matter
    v_rs = solRS.daily_value_from_moments(ia, ib, momA)      # no storage, X-risk shared
    v_merch = solM.daily_value_from_moments(ia, ib, momA)
    v_con = solP.daily_value_from_moments(ia, ib, momC)
    E = storage.reference.soc_mid * 2
    D = max(emA["discharged_energy"], 1e-12)
    power_mw = 1000.0 * E / cfg.duration_h
    to_annual = 365.0 / power_mw                           # kEUR/day -> kEUR/MW/year
    K = cfg.cost.daily_capacity_cost(E, cfg.duration_h)
    #loss_mer = cfg.cost.loss_factor() * emA["charging_cost"]
    #loss_con = cfg.cost.loss_factor() * emC["charging_cost"]
    loss_mer_info = cfg.cost.loss_factor() * emA["charging_cost"]   # always computed, for information
    loss_con_info = cfg.cost.loss_factor() * emC["charging_cost"]
    loss_mer = loss_mer_info if cfg.include_losses else 0.0
    loss_con = loss_con_info if cfg.include_losses else 0.0
    subsidy = max(K + loss_mer - CE_A, 0.0)
    Y0 = max(K + loss_con, CE_A - loss_mer + loss_con)
    out = {
        "energy_capacity": E, "power_mw": power_mw, "gamma": storage.gamma, "nu": storage.nu,
        "soc_band_merchant": emA["soc_band"], "power_q95_merchant": emA["power_q95"],
        "discharged_merchant": emA["discharged_energy"], "discharged_contract": emC["discharged_energy"],
        "cycles_per_day_merchant": emA["discharged_energy"] / E,
        "soc_band_contract": emC["soc_band"], "power_q95_contract": emC["power_q95"],
        "CE_agent_merchant": CE_A, "expected_profit_merchant": emA["expected_profit"],
        "loss_merchant": loss_mer, "loss_contract": loss_con,
        "agent_gain_eur_per_mwh": CE_A / D,
        "agent_net_eur_per_mwh": (CE_A - loss_mer) / D,
        "agent_net_keur_per_mw_year": (CE_A - loss_mer) * to_annual,
        "capacity_cost_daily": K, "capacity_cost_keur_per_mw_year": K * to_annual,
        "capacity_cost_eur_per_mwh": K / D, "cost_label": cfg.cost.label,
        "R": K, "Y0": Y0,
        "v_nom": v_nom, "v_merch": v_merch, "v_con": v_con,
        "v_rs": v_rs, "gain_risk_sharing": v_rs - v_nom,
        # losses are borne by the Agent (they enter its participation constraint);
        # the extra generation they require is not represented in v (no losses in dL)
        "gain_merchant_free": v_merch - v_nom,
        "gain_subsidy": v_merch - subsidy - v_nom, "subsidy": subsidy,
        "gain_contract": v_con - Y0 - v_nom,
        "gain_contract_ex_rs": v_con - Y0 - v_rs,
        # largest annualised capacity cost worth funding (kEUR/MW/year)
        "breakeven_subsidy_keur_per_mw_year": (v_merch - v_nom + CE_A - loss_mer) * to_annual,
        "breakeven_contract_keur_per_mw_year": (v_con - v_rs - loss_con) * to_annual,
        "breakeven_contract_incl_rs_keur_per_mw_year": (v_con - v_nom - loss_con) * to_annual,
        # same, per MWh discharged under merchant operation (EUR/MWh)
        "breakeven_subsidy_eur_per_mwh": (v_merch - v_nom + CE_A - loss_mer) / D,
        "breakeven_contract_eur_per_mwh": (v_con - v_rs - loss_con) / D,
        "expected_transfer_contract": Y0 + emC["expected_transfer_increment"],
        "surplus_check": v_con - (v_merch + CE_A),     # should be >= 0
        "price_std_no_storage": emA["price_std_no_storage"],
        "price_std_merchant": emA["price_std_total"], "price_std_contract": emC["price_std_total"],
        "periodicity_error": max(s.periodicity_error(ia, ib) for s in (solA, solN, solM, solP)),
        "check_K0_vs_moments_agent": solA.daily_value(ia, ib) - CE_A,
        "check_expected_profit_vs_value_agent": emA["expected_profit"] - CE_A,
        "_profiles": {"merchant": emA["profiles"], "contract": emC["profiles"]},
        "loss_merchant_info_keur_per_mw_year": loss_mer_info * to_annual,
        "loss_contract_info_keur_per_mw_year": loss_con_info * to_annual,
    }
    return out


def capacity_sweep(market: MarketModel, prefs: Preferences, capacities, cfg: StudyConfig,
                   verbose: bool = True) -> pd.DataFrame:
    rows = []
    for E in capacities:
        st = calibrate_penalties(market, prefs, float(E), cfg)
        res = evaluate_storage(market, prefs, st, cfg)
        res.pop("_profiles")
        rows.append(res)
        if verbose:
            print(f"E={E:6.1f} GWh  gamma={st.gamma:8.3g}  nu={st.nu:8.3g}  "
                  f"agent={res['agent_gain_eur_per_mwh']:7.1f} EUR/MWh  "
                  f"gain subsidy={res['gain_subsidy']:9.1f}  contract={res['gain_contract']:9.1f} kEUR/day")
    return pd.DataFrame(rows)


def mc_validation(market: MarketModel, prefs: Preferences, storage: StorageModel,
                  grid: TimeGrid, n_paths: int = 20000, seed: int = 0, Y0: float = 0.0) -> dict:
    """Monte Carlo checks on the full horizon from a deterministic start.

    - merchant Agent: MC certainty equivalent vs u_A(0, theta0),
    - contract: Agent CE = Y0 and Principal CE = -Y0 + u_P(0, theta0).
    """
    t = grid.times
    full = (0, t.size - 1)
    solA = solve_quadratic_hjb(agent_merchant_coefficients(market, storage, prefs.eta_A), t)
    solP = solve_quadratic_hjb(principal_agent_coefficients(market, storage, prefs), t)
    fbA = merchant_feedback(solA, market, storage)
    cf = contract_feedback(solP, market, storage, prefs)
    X = simulate_demand(market, t, n_paths, np.random.default_rng(seed))
    th0 = np.array([market.m(0.0), storage.reference.lbar(0.0)])

    simA = simulate_policy(market, storage, prefs, fbA, X, np.random.default_rng(seed + 1))
    WA = -window_sum(simA["F"], simA["dt"], full)
    simC = simulate_policy(market, storage, prefs, cf.q, X, np.random.default_rng(seed + 1),
                           contract=cf, Y0=Y0)
    WAc = simC["Y"][:, -1] - window_sum(simC["F"], simC["dt"], full)
    WPc = -simC["Y"][:, -1] - window_sum(simC["principal_rate"], simC["dt"], full)
    se = lambda w: float(np.std(w) / np.sqrt(w.size))
    return {
        "agent_merchant_MC": certainty_equivalent(WA, prefs.eta_A), "agent_merchant_se": se(WA),
        "agent_merchant_HJB": solA.value(0, th0),
        "agent_contract_MC": certainty_equivalent(WAc, prefs.eta_A), "agent_contract_se": se(WAc),
        "agent_contract_target": Y0,
        "principal_contract_MC": certainty_equivalent(WPc, prefs.eta_P), "principal_contract_se": se(WPc),
        "principal_contract_HJB": -Y0 + solP.value(0, th0),
        "sim": {"merchant": simA, "contract": simC, "X": X},
    }


def diagnostics(market, prefs, storage, cfg: StudyConfig) -> dict:
    return existence_diagnostics(market, storage, prefs, cfg.grid.T)
