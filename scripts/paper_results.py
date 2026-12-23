"""Numerical results and figures of the paper.

From a terminal, at the root of the repository:
    python scripts/paper_results.py
    python scripts/paper_results.py --stages figures,duckfig     # redraw some figures only
From Spyder: open this file and press F5 (Run); the PARAMETERS block below is then used.
Paths are relative to the root of the repository, whatever the working directory.

Stages (later stages reuse the files written by "windows"):
    windows      calibration on the four history windows and capacity sweeps
                 -> calibration_<window>.json, calibrations.csv, results.csv
    sensitivity  sensitivity analysis, reference window          -> sensitivity.csv
    figures      Fig. 1 (profiles) and Fig. 2 (break-even costs)  -> figures/fig_profiles.pdf, fig_breakeven.pdf
    duckfig      Fig. 3 (operation and prices, duck curve)        -> figures/fig_duck_operation.pdf,
                                                                     duck_operation_prices.csv
    sizing       Fig. 4 (sizing), fine capacity grid              -> sizing_<scenario>.csv, sizing_summary.csv,
                                                                     figures/fig_sizing.pdf
The tables of the paper are then written by scripts/make_tables.py.
"""

from __future__ import annotations

import argparse
import os
import sys
from dataclasses import replace
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

# =============================================================================
# PARAMETERS (used when the script is run without command-line arguments, e.g. Spyder F5)
# =============================================================================
MARKET_FILE = "data/Data_France_Load_2016_2025.csv"
OUTDIR = "results"
STAGES = "windows,sensitivity,figures,duckfig,sizing"   # full run (about one hour)
SHOW_FIGURES = False                                     # True: also display the figures
# =============================================================================

if not SHOW_FIGURES:
    matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

try:
    ROOT = Path(__file__).resolve().parents[1]
except NameError:          # Spyder, run cell by cell
    ROOT = Path.cwd()
os.chdir(ROOT)
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from storage_incentives.calibration import CalibrationResult, calibrate, read_market_csv  # noqa: E402
from storage_incentives.costs import COST_PRESETS  # noqa: E402
from storage_incentives.experiments import (StudyConfig, calibrate_penalties, capacity_sweep,  # noqa: E402
                                            evaluate_storage)
from storage_incentives.model import Preferences  # noqa: E402
from storage_incentives.presets import duck_market  # noqa: E402

WINDOWS = {
    "2017-2019": ("2017-01-01", "2019-12-31"),
    "2021-2022": ("2021-01-01", "2022-12-31"),
    "2023-2025": ("2023-01-01", "2025-09-30"),
    "2016-2025": ("2016-10-01", "2025-09-30"),
}
REFERENCE = "2023-2025"
CAPS = [2.5, 5, 7.5, 10, 15, 20, 25]                     # energy capacities of the sweeps (GWh)
ETA_A, ETA_P, SIGMA_L = 1e-6, 1e-7, 0.01                 # risk aversions (1/kEUR), SoC noise (GWh/sqrt(h))
SIZING_CAPS = {"historical": [0.5, 1, 1.5, 2, 2.5, 3, 4, 5, 6, 7.5, 9, 10, 12.5, 15, 17.5, 20, 22.5, 25],
               "duck": [0.5, 1, 2, 2.5, 3, 5, 7.5, 10, 12.5, 15, 17.5, 20, 22.5, 25, 30, 35, 40, 50, 60, 70,
                        80, 100]}
DUCK_CAPS = (15.0, 30.0)                                 # capacities shown in Fig. 3
SCENARIOS = (("historical", "(a) Historical profile"), ("duck", "(b) Duck-curve profile"))

plt.rcParams.update({"font.size": 8, "axes.labelsize": 8, "legend.fontsize": 6.5, "xtick.labelsize": 7,
                     "ytick.labelsize": 7, "lines.linewidth": 1.1, "font.family": "serif"})
W1, W2 = 3.5, 7.2      # one and two columns (inches)


def market(cal, scen):
    """Market model of a scenario: historical profile of the window, or duck curve."""
    mk = cal.market_model()
    return mk if scen == "historical" else duck_market(mk)


def _save(fig, path):
    """Save as PDF (for the paper) and PNG (quick look)."""
    path = Path(path)
    fig.savefig(path)
    fig.savefig(path.with_suffix(".png"), dpi=150)
    print(f"  figure saved: {path}")
    if not SHOW_FIGURES:
        plt.close(fig)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--market", default=MARKET_FILE)
    p.add_argument("--outdir", default=OUTDIR)
    p.add_argument("--stages", default=STAGES, help="comma-separated subset of: "
                   "windows, sensitivity, figures, duckfig, sizing")
    a, _ = p.parse_known_args()
    stages = {x.strip() for x in a.stages.split(",") if x.strip()}
    out = Path(a.outdir)
    (out / "figures").mkdir(parents=True, exist_ok=True)
    print(f"Outputs written in {out.resolve()}")
    # include_losses=True: round-trip losses deducted from margins and break-even costs
    cfg = StudyConfig(sigma_L=SIGMA_L, eta_A=ETA_A, eta_P=ETA_P, include_losses=True)

    if "windows" in stages:
        cals, res = windows(a.market, cfg, out)
    else:
        needed = [out / f"calibration_{n}.json" for n in WINDOWS] + [out / "results.csv"]
        missing = [f.name for f in needed if not f.exists()]
        if missing:
            raise FileNotFoundError(f"Missing in {out.resolve()}: {missing}. Run the stage 'windows' first.")
        cals = {n: CalibrationResult.from_json(out / f"calibration_{n}.json") for n in WINDOWS}
        res = pd.read_csv(out / "results.csv")

    if "sensitivity" in stages:
        sensitivity(cals, cfg, out)
    if "figures" in stages:
        figures(cals, res, cfg, out / "figures")
    if "duckfig" in stages:
        duck_operation_figure(cals, cfg, out)
    if "sizing" in stages:
        sizing(cals, cfg, out)
    print("done")
    if SHOW_FIGURES:
        plt.show()


def windows(market_file, cfg, out):
    """Calibration on each window and capacity sweeps (Tables 1 and 4, Fig. 2)."""
    raw = read_market_csv(market_file)
    cals, rows = {}, []
    for name, (s, e) in WINDOWS.items():
        cal = calibrate(raw, start=s, end=e)
        cals[name] = cal
        cal.to_json(out / f"calibration_{name}.json")
        prefs = Preferences(ETA_A, ETA_P, cal.delta)
        for scen, _ in SCENARIOS:
            df = capacity_sweep(market(cal, scen), prefs, CAPS, cfg, verbose=False)
            df.insert(0, "scenario", scen)
            df.insert(0, "window", name)
            rows.append(df)
            print(name, scen, "done", flush=True)
    res = pd.concat(rows, ignore_index=True)
    res.to_csv(out / "results.csv", index=False)

    crow = []
    for name, cal in cals.items():
        pr, ou = cal.details["price"], cal.details["ou"]
        duck = market(cal, "duck")
        pd_ = duck.alpha + duck.beta * duck.m(np.linspace(0, 24, 289))
        crow.append({"window": name, "start": cal.details["window"]["start"], "end": cal.details["window"]["end"],
                     "hours": cal.details["window"]["n_obs"], "alpha": cal.alpha, "beta": cal.beta,
                     "beta_ci_low": pr["ci"][0], "beta_ci_high": pr["ci"][1], "r2": pr["r2"],
                     "kappa": cal.kappa, "kappa_ci": ou.get("kappa_ci"), "sigma_X": cal.sigma_X,
                     "delta": cal.delta, "mean_price": pr["mean_price"], "mean_X": pr["mean_X"],
                     "amp_X": float(cal.profile.hourly.max() - cal.profile.hourly.min()),
                     "amp_price_obs": pr["price_profile_amplitude_observed"],
                     "amp_price_model": pr["price_profile_amplitude_implied"],
                     "tb2_obs": pr["mean_daily_tb2_hourly_observed"],
                     "std_E_emp": ou["empirical_std_E"], "std_E_model": ou["model_stationary_std"],
                     "duck_price_min": float(pd_.min()), "duck_price_max": float(pd_.max())})
    pd.DataFrame(crow).to_csv(out / "calibrations.csv", index=False)
    return cals, res


def sensitivity(cals, cfg, out):
    """Sensitivity analysis, reference window (Table 5)."""
    cal = cals[REFERENCE]
    cases = {"baseline": ({}, {}), "gamma=0.25": ({"gamma": 0.25}, {}), "gamma=1": ({"gamma": 1.0}, {}),
             "duration 4h": ({"duration_h": 4.0}, {}), "efficiency 0.80": ({}, {"efficiency": 0.80}),
             "efficiency 0.92": ({}, {"efficiency": 0.92}), "risk aversion x100": ({}, {"eta": 100.0})}
    srows = []
    for cname, (ckw, other) in cases.items():
        c2 = replace(cfg, **ckw)
        if "efficiency" in other:
            c2 = replace(c2, cost=cfg.cost.with_(efficiency=other["efficiency"]))
        f = other.get("eta", 1.0)
        pr2 = Preferences(ETA_A * f, ETA_P * f, cal.delta)
        for scen, _ in SCENARIOS:
            for E in (5.0, 15.0):
                st = calibrate_penalties(market(cal, scen), pr2, E, c2)
                r = evaluate_storage(market(cal, scen), pr2, st, c2)
                k = 1.0 / c2.duration_h              # per kWh of energy capacity, comparable across durations
                srows.append({"case": cname, "scenario": scen, "E": E,
                              "merchant_net_eur_per_kwh_year": r["agent_net_keur_per_mw_year"] * k,
                              "breakeven_sub_eur_per_kwh_year": r["breakeven_subsidy_keur_per_mw_year"] * k,
                              "breakeven_con_eur_per_kwh_year": r["breakeven_contract_incl_rs_keur_per_mw_year"] * k,
                              "cost_central_eur_per_kwh_year": c2.cost.annual_cost_per_mw(c2.duration_h) * k,
                              "risk_sharing_keur_day": r["gain_risk_sharing"]})
        print("sensitivity", cname, flush=True)
    pd.DataFrame(srows).to_csv(out / "sensitivity.csv", index=False)


def figures(cals, res, cfg, fdir):
    """Fig. 1 (residual-demand profiles) and Fig. 2 (break-even capacity costs)."""
    cal = cals[REFERENCE]
    hist, duck = market(cal, "historical"), market(cal, "duck")
    t = np.linspace(0, 24, 481)
    fig, ax = plt.subplots(figsize=(W1, 2.1))
    ax.plot(t, hist.m(t), "k-", label=f"Historical ({REFERENCE.replace('-', '–')})")
    ax.plot(t, duck.m(t), "k--", label="Duck-curve scenario")
    ax.set(xlabel="Hour of day", ylabel="$m(t)$ (GW)", xlim=(0, 24), xticks=range(0, 25, 4))
    ax.grid(alpha=0.3)
    ax.legend(loc="lower left", frameon=False)
    ax2 = ax.twinx()
    lo, hi = ax.get_ylim()
    ax2.set_ylim(hist.alpha + hist.beta * lo, hist.alpha + hist.beta * hi)
    ax2.set_ylabel(r"$\alpha+\beta\,m(t)$ (€/MWh)")
    fig.tight_layout()
    _save(fig, fdir / "fig_profiles.pdf")

    # The contract and the subsidy are almost indistinguishable (their difference is given in
    # Table 4), so the subsidy is drawn for the reference window only.
    band = {c.label: c.annual_cost_per_mw(cfg.duration_h) for c in COST_PRESETS.values()}
    fig, axs = plt.subplots(1, 2, figsize=(W2, 2.8))
    styles = {"2017-2019": "C0", "2021-2022": "C3", "2023-2025": "k", "2016-2025": "C2"}
    for ax, (scen, title) in zip(axs, SCENARIOS):
        sub = res[res.scenario == scen]
        for w, g in sub.groupby("window", sort=False):
            ax.plot(g.energy_capacity, g.breakeven_contract_incl_rs_keur_per_mw_year, "-o", color=styles[w], ms=2.5,
                    lw=1.6 if w == REFERENCE else 1.0, label=f"contract, {w.replace('-', '–')}")
            if w == REFERENCE:
                ax.plot(g.energy_capacity, g.breakeven_subsidy_keur_per_mw_year, "--", color=styles[w], lw=1.0,
                        label=f"subsidy, {w.replace('-', '–')}")
        for lab, v in band.items():
            ax.axhline(v, color="grey", ls=":", lw=0.8)
            ax.text(25.4, v, rf"$c_{{\rm cap}}^{{\rm {lab}}}$", va="center", fontsize=6, color="black")
        ax.set(title=title, xlabel="Energy capacity $E$ (GWh)", xlim=(1.5, 28.5))
        ax.set_ylim(bottom=0)
        ax.title.set_size(8)
        ax.grid(alpha=0.3)
    axs[0].set_ylabel("Break-even capacity cost (k€/MW/year)")
    h, l = axs[0].get_legend_handles_labels()
    fig.legend(h, l, frameon=False, ncol=5, loc="lower center", bbox_to_anchor=(0.5, 0.0))
    fig.tight_layout(rect=(0, 0.09, 1, 1))
    _save(fig, fdir / "fig_breakeven.pdf")


def duck_operation_figure(cals, cfg, out):
    """Fig. 3: duck-curve scenario, reference window.
    (a) expected storage power and (b) expected state of charge with its 90% band, 15 GWh;
    (c) expected price profile without storage and with 15 and 30 GWh of storage.
    Merchant operation (also the operation under a lump-sum subsidy): dashed; optimal contract: solid."""
    cal = cals[REFERENCE]
    prefs = Preferences(ETA_A, ETA_P, cal.delta)
    duck = market(cal, "duck")
    runs = {}
    for E in DUCK_CAPS:
        st = calibrate_penalties(duck, prefs, E, cfg)
        runs[E] = (st, evaluate_storage(duck, prefs, st, cfg))
        print(f"duckfig E={E}", flush=True)
    st, r = runs[DUCK_CAPS[0]]
    P = r["_profiles"]
    tt = P["merchant"]["t"]
    ls = {"merchant": "--", "contract": "-"}
    fig, axs = plt.subplots(1, 3, figsize=(W2, 2.6))
    # (a) power
    ax = axs[0]
    ax.step(tt, st.reference.qbar(tt + 1e-9), color="0.5", ls=":", where="post")
    for key in ("merchant", "contract"):
        ax.plot(tt, P[key]["E_q"], color="C0", ls=ls[key])
    ax.axhline(0, color="0.7", lw=0.5)
    ax.set(ylabel=r"$\mathbb{E}[u_t]$ (GW)", title=f"(a) Storage power, {DUCK_CAPS[0]:g} GWh")
    # (b) state of charge, with the 90% band
    ax = axs[1]
    for key in ("merchant", "contract"):
        m_, s_ = P[key]["E_L"], P[key]["sd_L"]
        ax.plot(tt, m_, color="C0", ls=ls[key])
        ax.fill_between(tt, m_ - 1.645 * s_, m_ + 1.645 * s_, color="C0",
                        alpha=0.08 if key == "merchant" else 0.16, lw=0)
    ax.plot(tt, st.reference.lbar(tt), color="0.5", ls=":")
    ax.set(ylabel=r"$\mathbb{E}[L_t]$ (GWh)", title=f"(b) State of charge, {DUCK_CAPS[0]:g} GWh")
    # (c) prices
    ax = axs[2]
    s0 = P["merchant"]["E_S_no_storage"]
    ax.plot(tt, s0, color="0.5", lw=1.4)
    rows = [{"case": "no storage", "E": 0.0, "min": float(s0.min()), "max": float(s0.max()),
             "range": float(np.ptp(s0))}]
    for E, c in zip(DUCK_CAPS, ("C0", "C3")):
        PP = runs[E][1]["_profiles"]
        for key in ("merchant", "contract"):
            sp = PP[key]["E_S"]
            ax.plot(PP[key]["t"], sp, color=c, ls=ls[key], lw=1.0)
            rows.append({"case": key, "E": E, "min": float(sp.min()), "max": float(sp.max()),
                         "range": float(np.ptp(sp))})
    ax.set(ylabel="Expected price (€/MWh)", title="(c) Expected price")
    for ax in axs:
        ax.set(xlabel="Hour of day", xlim=(0, 24), xticks=range(0, 25, 4))
        ax.title.set_size(8)
        ax.grid(alpha=0.3)
    h = [plt.Line2D([], [], color="k", ls="--"), plt.Line2D([], [], color="k", ls="-"),
         plt.Line2D([], [], color="0.5", ls=":"), plt.Line2D([], [], color="0.5", lw=1.4),
         plt.Line2D([], [], color="C0"), plt.Line2D([], [], color="C3")]
    l = ["merchant / lump-sum subsidy", "optimal contract", "reference strategy",
         "no storage", f"{DUCK_CAPS[0]:g} GWh", f"{DUCK_CAPS[1]:g} GWh (panel c)"]
    fig.legend(h, l, frameon=False, ncol=3, loc="lower center", bbox_to_anchor=(0.5, 0.0))
    fig.tight_layout(rect=(0, 0.17, 1, 1))
    _save(fig, out / "figures" / "fig_duck_operation.pdf")
    df = pd.DataFrame(rows)
    df.to_csv(out / "duck_operation_prices.csv", index=False)
    print(df.round(1).to_string(index=False))


def sizing(cals, cfg, out):
    """Fig. 4: value and cost of storage for the Principal vs capacity, reference window,
    fine capacity grid. Resumable: one CSV per scenario, completed if interrupted."""
    cal = cals[REFERENCE]
    prefs = Preferences(ETA_A, ETA_P, cal.delta)
    for scen, _ in SCENARIOS:
        f = out / f"sizing_{scen}.csv"
        done = pd.read_csv(f) if f.exists() else pd.DataFrame()
        todo = [E for E in SIZING_CAPS[scen] if done.empty or E not in set(done.energy_capacity)]
        mk = market(cal, scen)
        for E in todo:
            st = calibrate_penalties(mk, prefs, E, cfg)
            r = evaluate_storage(mk, prefs, st, cfg)
            row = pd.DataFrame([{k: v for k, v in r.items() if np.isscalar(v)}])
            done = pd.concat([done, row], ignore_index=True).sort_values("energy_capacity")
            done.to_csv(f, index=False)
            print(f"sizing {scen} E={E}", flush=True)
    sizing_figure(out)


def sizing_figure(out):
    """Annual value of storage for the Principal (contract, subsidy) and annual cost of the
    incentive, max(c_cap, merchant margin) times the power (eqs. 42 and 44), in MEUR/year."""
    band = {c.label: c.annual_cost_per_mw(2.0) for c in COST_PRESETS.values()}
    fig, axs = plt.subplots(1, 2, figsize=(W2, 3.1))
    summary = []
    for ax, (scen, title) in zip(axs, SCENARIOS):
        d = pd.read_csv(out / f"sizing_{scen}.csv").sort_values("energy_capacity")
        E, P = d.energy_capacity.to_numpy(), d.power_mw.to_numpy()
        margin = d.agent_net_keur_per_mw_year.to_numpy()
        v_con = d.breakeven_contract_incl_rs_keur_per_mw_year.to_numpy() * P / 1000.0  # MEUR/year
        v_sub = d.breakeven_subsidy_keur_per_mw_year.to_numpy() * P / 1000.0
        ax.plot(E, v_con, "-", color="C3", lw=1.5, label="Principal, optimal contract")
        ax.plot(E, v_sub, "--", color="C0", lw=1.2, label="Principal, lump-sum subsidy")
        ax.plot(E, margin * P / 1000.0, ":", color="k", lw=1.2, label="Agent, merchant margin")
        ytop = max(v_con.max(), v_sub.max()) * 1.3
        Ef = np.linspace(0, E.max(), 400)
        for lab, c in band.items():
            # the Agent can always invest and remain a merchant: the incentive costs max(c_cap, margin)
            pay = np.maximum(c, margin) * P / 1000.0
            pay_f = np.maximum(c, np.interp(Ef, E, margin)) * Ef / 2.0   # fine grid, power = E / 2 h
            ax.plot(Ef, pay_f, color="k" if lab == "central" else "0.6", lw=1.6, zorder=1)
            k = np.where(pay_f <= ytop * 0.85)[0][-1]
            ax.text(Ef[k], pay_f[k], rf"  $c_{{\rm cap}}^{{\rm {lab}}}$", fontsize=6, va="center", ha="left")
            net, net_s = v_con - pay, v_sub - pay
            i, j = int(np.argmax(net)), int(np.argmax(net_s))
            summary.append({"scenario": scen, "cost": lab, "optimal_E": E[i], "max_net_value_MEUR": net[i],
                            "crossing_E": _crossing(E, net),
                            "optimal_E_subsidy": E[j], "max_net_value_subsidy_MEUR": net_s[j]})
            if lab == "central" and net[i] > 0:
                ax.plot([E[i], E[i]], [pay[i], v_con[i]], color="C3", lw=0.8)
                ax.plot(E[i], v_con[i], "o", color="C3", ms=3.5)
        ax.set(title=title, xlabel="Energy capacity $E$ (GWh)", xlim=(0, E.max() * 1.1))
        ax.set_ylim(bottom=0, top=ytop)
        ax.title.set_size(8)
        ax.grid(alpha=0.3)
    axs[0].set_ylabel("Value (M€/year)")
    h, l = axs[1].get_legend_handles_labels()
    h += [plt.Line2D([], [], color="k", lw=1.6), plt.Line2D([], [], color="0.6", lw=1.6)]
    l += ["cost for the Principal, central", "cost for the Principal, low and high"]
    fig.legend(h, l, frameon=False, ncol=2, loc="lower center", bbox_to_anchor=(0.5, 0.0))
    fig.tight_layout(rect=(0, 0.17, 1, 1))
    _save(fig, out / "figures" / "fig_sizing.pdf")
    s = pd.DataFrame(summary)
    s.to_csv(out / "sizing_summary.csv", index=False)
    print(s.round(2).to_string(index=False))


def _crossing(E, net):
    """Largest capacity with a non-negative net value (linear interpolation)."""
    pos = np.where(net >= 0)[0]
    if len(pos) == 0:
        return 0.0
    i = pos[-1]
    if i == len(E) - 1:
        return float("inf")
    return float(E[i] + net[i] * (E[i + 1] - E[i]) / (net[i] - net[i + 1]))


if __name__ == "__main__":
    main()
