"""LaTeX bodies of the result tables of the paper, from the CSV files written by paper_results.py.

    python scripts/make_tables.py [folder]          (default folder: results)

Writes in the folder, and prints:
    table_calibration.tex    Table 1, calibration on the history windows      (tab:calibration)
    table_results.tex        Table 4, results for the reference window          (tab:results)
    table_sensitivity.tex    Table 5, sensitivity analysis                      (tab:sensitivity)
Each file contains only the tabular environment; caption and label are in the paper.
Tables 2 (storage costs) and 3 (fixed parameters) are inputs: see storage_incentives/costs.py and
the constants of scripts/paper_results.py.

Units: kEUR/MW/year (Table 4); EUR per kWh of energy capacity and per year (Table 5).
Notation of the paper: tilde v_a^mer = merchant margin net of losses; tilde v_p^sub = merchant margin
+ system value (break-even cost of the lump-sum subsidy); tilde v_p^inc = break-even cost of the
optimal contract, risk sharing included.
"""

import sys
from pathlib import Path

import pandas as pd

REFERENCE = "2023-2025"
CAPS = [2.5, 5, 10, 25]          # capacities shown in Table 4 (GWh)
E_SENS = 5.0                     # capacity of Table 5 (GWh)

try:
    ROOT = Path(__file__).resolve().parents[1]
except NameError:
    ROOT = Path.cwd()
FOLDER = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "results"


def fmt(x, nd=1):
    s = f"{x:.{nd}f}"
    if s.startswith("-") and float(s) == 0:
        s = s[1:]
    return f"${s}$" if s.startswith("-") else s


# ---------------------------------------------------------------- Table 1
def table_calibration():
    c = pd.read_csv(FOLDER / "calibrations.csv")
    lines = [r"\begin{tabular}{lcccccc}", r"\toprule",
             r"Window & $\beta$ & $\kappa$ & $\sigma_X$ & Mean price & Profile 1h-spread data/model "
             r"& Average 2h-spread\\",
             r"& (\eur/MWh)/GW & h$^{-1}$ & GW\,h$^{-1/2}$ & \eur/MWh & \eur/MWh & \eur/MWh\\", r"\midrule"]
    for _, r in c.iterrows():
        cells = [r.window.replace("-", "--"),
                 f"{r.beta:.2f} \\ ({r.beta_ci_low:.2f}; {r.beta_ci_high:.2f})", f"{r.kappa:.3f}",
                 f"{r.sigma_X:.2f}", f"{r.mean_price:.0f}", f"{r.amp_price_obs:.0f} / {r.amp_price_model:.0f}",
                 f"{r.tb2_obs:.0f}"]
        if r.window == REFERENCE:
            cells = [f"{{\\bf {x}}}" for x in cells]
        lines.append(" & ".join(cells) + r"\\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    return "\n".join(lines)


# ---------------------------------------------------------------- Table 4
def load_results():
    d = pd.read_csv(FOLDER / "results.csv")
    d = d[(d.window == REFERENCE) & d.energy_capacity.isin(CAPS)]
    d = d.set_index(["scenario", "energy_capacity"]).sort_index()
    d = d.loc[[(s, E) for s in ("historical", "duck") for E in CAPS]]
    k = 365.0 / d.power_mw                      # kEUR/day for the fleet -> kEUR/MW/year
    q = pd.DataFrame(index=d.index)
    q["margin"] = d.agent_net_keur_per_mw_year
    q["sysval"] = (d.v_merch - d.v_nom) * k
    q["c_sub"] = d.breakeven_subsidy_keur_per_mw_year
    q["c_inc"] = d.breakeven_contract_incl_rs_keur_per_mw_year
    q["rs"] = (d.v_rs - d.v_nom) * k
    q["steering"] = q.c_inc - q.c_sub - q.rs    # decomposition (45)
    E = d.index.get_level_values("energy_capacity")
    q["cyc_mer"] = d.discharged_merchant / E
    q["cyc_con"] = d.discharged_contract / E
    return q


def _row(name, v):
    return name + " & " + " & ".join(fmt(x) for x in v) + r"\\"


def table_results(q):
    n = len(CAPS)
    caps = " & ".join(f"{E:g}" for E in CAPS)
    t = [r"\begin{tabular}{l" + "r" * (2 * n) + "}", r"\toprule",
         rf"& \multicolumn{{{n}}}{{c}}{{Historical profile}} & \multicolumn{{{n}}}{{c}}{{Duck curve}}\\",
         rf"\cmidrule(lr){{2-{n + 1}}}\cmidrule(lr){{{n + 2}-{2 * n + 1}}}",
         rf"Energy capacity $E$ (GWh) & {caps} & {caps}\\", r"\midrule",
         _row(r"Merchant margin, $\tilde v_a^{\rm mer}(E)$", q.margin),
         _row(r"\quad + System value, $v_p^{\rm mer}(E)-v_p^{\rm nom}$", q.sysval),
         r"\midrule",
         _row(r"Break-even cost of lump-sum subsidy, $\tilde v_p^{\rm sub}(E)$", q.c_sub),
         _row(r"\quad + Steering", q.steering),
         _row(r"\quad + Risk sharing", q.rs),
         r"\midrule",
         _row(r"Break-even cost of incentive contract, $\tilde v_p^{\rm inc}(E)$", q.c_inc),
         r"\midrule",
         _row("Full cycles per day, merchant", q.cyc_mer),
         _row("Full cycles per day, contract", q.cyc_con),
         r"\bottomrule", r"\end{tabular}"]
    return "\n".join(t)


# ---------------------------------------------------------------- Table 5
CASES = [("baseline", "Baseline"), ("gamma=0.25", r"Cost of operation $\gamma=0.25$"),
         ("gamma=1", r"Cost of operation $\gamma=1$"), ("duration 4h", r"Duration 4~h"),
         ("efficiency 0.80", r"Efficiency $\rho=0.80$"), ("efficiency 0.92", r"Efficiency $\rho=0.92$"),
         ("risk aversion x100", r"Risk aversions $\eta_a=10^{-4}$, $\eta_p=10^{-5}$")]


def table_sensitivity():
    s = pd.read_csv(FOLDER / "sensitivity.csv")
    s = s[s.E == E_SENS].set_index(["case", "scenario"])
    lines = [r"\begin{tabular}{lcc}", r"\toprule", r"Case & Historical & Duck curve\\", r"\midrule"]
    for key, name in CASES:
        cells = [f"{fmt(s.loc[(key, sc)].breakeven_sub_eur_per_kwh_year)} / "
                 f"{fmt(s.loc[(key, sc)].breakeven_con_eur_per_kwh_year)}" for sc in ("historical", "duck")]
        lines.append(f"{name} & {cells[0]} & {cells[1]}" + r"\\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    return "\n".join(lines)


if __name__ == "__main__":
    q = load_results()
    gap = (q.margin + q.sysval - q.c_sub).abs().max()
    if gap > 1e-6:
        print(f"WARNING: merchant margin + system value differs from the subsidy break-even by {gap:.3g}")
    tables = {"table_calibration": table_calibration(), "table_results": table_results(q)}
    if (FOLDER / "sensitivity.csv").exists():
        tables["table_sensitivity"] = table_sensitivity()
    for name, body in tables.items():
        (FOLDER / f"{name}.tex").write_text(body + "\n")
        print(f"% ---- {name}.tex\n{body}\n")
