"""Numerical toolkit for 'Optimal incentives for energy storage devices'.

Units used everywhere
---------------------
time t          : hours (t = 0 is local midnight)
X, q            : GW
L               : GWh
S (price)       : EUR/MWh
money           : kEUR   (GW x EUR/MWh = kEUR/h, hence kEUR/GWh = EUR/MWh)
alpha           : EUR/MWh
beta, gamma     : EUR/MWh per GW
nu              : kEUR / (GWh^2 h)
delta           : kEUR / ((EUR/MWh)^2 h)
kappa           : 1/h
sigma_X         : GW / sqrt(h)
sigma_L         : GWh / sqrt(h)
eta_A, eta_P    : 1/kEUR
"""

from .seasonality import PeriodicProfile, DUCK_CURVE_GW
from .model import MarketModel, ReferencePolicy, StorageModel, Preferences, TimeGrid
from .riccati import QuadraticSolution, RiccatiBlowUp, solve_quadratic_hjb
from .problems import (
    agent_merchant_coefficients,
    principal_agent_coefficients,
    principal_nominal_coefficients,
    principal_under_policy_coefficients,
    merchant_feedback,
    contract_feedback,
    existence_diagnostics,
)
from .moments import closed_loop_moments, expected_metrics
from .simulation import simulate_demand, simulate_policy, certainty_equivalent

__all__ = [name for name in dir() if not name.startswith("_")]
