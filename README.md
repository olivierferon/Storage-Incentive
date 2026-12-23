# Optimal incentives for energy storage devices — replication code

Code and data reproducing all the numerical results (Section 6) of

> R. Aïd, O. Féron, N. Touzi, *Optimal incentives for energy storage devices*, submitted to *Energy Economics*.

The paper studies a continuous-time Principal–Agent model in which a system regulator (the Principal)
contracts with a storage operator (the Agent). The code calibrates the model on French market data,
solves the Riccati equations of the Agent without incentive and of the Principal under the optimal
contract, in the stationary 24-hour periodic regime, and compares the optimal contract with a lump-sum
subsidy over a range of storage capacities.

## Quick start
First download the data and build the file `data/Data_France_Load_2016_2025.csv` (see Data below).

Requirements: Python ≥ 3.10 and the packages listed in `requirements.txt`.

```bash
pip install -r requirements.txt
python reproduce.py
```

`reproduce.py` runs the numerical study (`scripts/paper_results.py`, about 10 minutes on a laptop) and
then writes the LaTeX tables (`scripts/make_tables.py`). All outputs are written in `results/`.
The folder `results/` of the repository contains the outputs of this command, as used in the paper.

The unit tests (numerical checks of the Riccati solver, of the exact Gaussian moments against Monte Carlo
simulations, etc.) are run with

```bash
python tests/test_all.py
```

The scripts can also be run from Spyder (open the file, then press F5); the parameters are at the top of
`scripts/paper_results.py`.

## Correspondence with the paper

| Paper | Output in `results/` | Produced by |
|---|---|---|
| Table 1 (calibration) | `table_calibration.tex`, `calibrations.csv`, `calibration_<window>.json` | `paper_results.py` (stage `windows`), `make_tables.py` |
| Table 2 (storage costs) | input: `storage_incentives/costs.py` | — |
| Table 3 (fixed parameters) | input: constants at the top of `scripts/paper_results.py` | — |
| Table 4 (results, reference window) | `table_results.tex`, `results.csv` | stage `windows`, `make_tables.py` |
| Table 5 (sensitivity analysis) | `table_sensitivity.tex`, `sensitivity.csv` | stage `sensitivity`, `make_tables.py` |
| Fig. 1 (residual-demand profiles) | `figures/fig_profiles.pdf` | stage `figures` |
| Fig. 2 (break-even capacity costs) | `figures/fig_breakeven.pdf` | stage `figures` |
| Fig. 3 (operation and prices, duck curve) | `figures/fig_duck_operation.pdf`, `duck_operation_prices.csv` | stage `duckfig` |
| Fig. 4 (sizing) | `figures/fig_sizing.pdf`, `sizing_<scenario>.csv`, `sizing_summary.csv` | stage `sizing` |

A subset of stages can be rerun, e.g. `python scripts/paper_results.py --stages figures,duckfig`; the
stages other than `windows` reuse the files written by `windows`.

## Data

The data are not included in this repository: the day-ahead prices published on the ENTSO-E
Transparency Platform are owned by the power exchanges and cannot be redistributed. All series are
available free of charge (after registration) on the
[ENTSO-E Transparency Platform](https://transparency.entsoe.eu), for the bidding zone France,
from 1 October 2016 to 30 September 2025:

- Day-ahead prices (Transparency Regulation, Art. 12.1.D);
- Actual total load (Art. 6.1.A);
- Actual generation per production type (Art. 16.1.B&C).

The scripts expect one hourly CSV file, `data/Data_France_Load_2016_2025.csv`, built from these series
(series published at a finer resolution are averaged over each hour). Its format is described in
`data/README.md`.

The outputs of the study are provided in `results/`, so that all the numbers of the paper can be
checked without the data.

## Code structure

```
reproduce.py                 runs the whole study, then writes the tables
scripts/
  paper_results.py           numerical results and figures of the paper
  make_tables.py             LaTeX tables from the CSV outputs
storage_incentives/          Python package
  calibration.py             data loading, price curve, deseasonalisation, Ornstein-Uhlenbeck estimation
  seasonality.py             periodic profile m(t), duck-curve profile
  presets.py                 duck-curve market model
  model.py                   market, storage, reference strategy, preferences, time grid
  costs.py                   capacity cost and round-trip losses
  riccati.py                 Riccati / quadratic HJB solver (RK4), periodic solution, existence check
  problems.py                coefficients of the Agent's and Principal's problems, feedback controls
  moments.py                 exact Gaussian moments of the closed-loop state, expected metrics
  simulation.py              Monte Carlo simulation (used by the tests)
  experiments.py             calibration of the capacity penalty, evaluation, capacity sweeps
tests/test_all.py            numerical checks
```

## Model and numerical method (summary)

- Residual demand: X = load − (run-of-river + solar + wind + biomass + waste), in GW,
  dX = κ(μ(t) − X)dt + σ_X dW, where μ is such that X − m(t) is a centred Ornstein–Uhlenbeck process
  and m is a 24-hour periodic profile.
- State of charge dL = u dt + σ_L dW^L; price P = α + β(X + u).
- Agent's running cost: uP + γ(u − ū(t))² + ν/2 (L − ℓ̄(t))², where ū is the reference strategy
  (charge 0.8E during the D = 2 hours with the lowest m(t), discharge during the 2 hours with the
  highest) and ℓ̄ its state-of-charge path, centred at E/2. For each capacity E, ν is calibrated so that
  the envelope of the 5% and 95% quantiles of the state of charge without incentive equals E.
- Principal's running cost: δP², with δ = 1/(2β).
- Stationary regime: the Riccati equations are solved over one day with the continuation value of the
  next day as terminal condition (fixed point); the law of the closed-loop state is the periodic Gaussian
  law, computed exactly (linear dynamics and discrete Lyapunov equation).
- Round-trip losses (1/ρ − 1)·E[∫ u⁺ P dt] are computed in closed form from this law and deducted from
  all margins and break-even costs.

Units: time in hours, power in GW, energy in GWh, prices in EUR/MWh, money in kEUR
(1 GW × 1 EUR/MWh × 1 h = 1 kEUR). Results are reported in kEUR per MW of power and per year.

## Software

Tested with Python 3.13, numpy 2.5, scipy 1.18, pandas 3.0 and matplotlib 3.11.

## Citation

See `CITATION.cff`, or cite the paper above.

## License

The code is released under the MIT License (`LICENSE`). The data are ENTSO-E data, subject to the terms
of use of the ENTSO-E Transparency Platform.
