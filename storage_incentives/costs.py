"""Investment cost of storage, expressed per unit of capacity.

The model pays the energy bought for charging through u*P, so the cost
that must be covered on top is the *capacity* cost (capex, fixed O&M),
plus round-trip losses, which the model does not represent (dL = u dt):
the Agent buys u+/eta for every u+ actually stored, i.e. an extra
(1/eta - 1) * E[u+ P] per day.

Units: capex in EUR/kWh of energy capacity, annual costs in kEUR/MW/year
(MW of power, i.e. energy capacity / duration).
"""

from __future__ import annotations

from dataclasses import dataclass, replace


def capital_recovery_factor(rate: float, years: float) -> float:
    if rate == 0:
        return 1.0 / years
    f = (1.0 + rate) ** years
    return rate * f / (f - 1.0)


@dataclass(frozen=True)
class StorageCost:
    capex_eur_per_kwh: float = 125.0   # all-in (equipment, installation, connection)
    wacc: float = 0.07
    life_years: float = 15.0
    fom_share: float = 0.025           # fixed O&M per year, share of capex
    efficiency: float = 0.87           # round-trip (AC-AC)
    label: str = "central"

    def annual_cost_per_mw(self, duration_h: float) -> float:
        """kEUR per MW of power per year."""
        capex_keur_per_mw = self.capex_eur_per_kwh * duration_h    # EUR/kWh * kWh/kW = kEUR/MW
        return capex_keur_per_mw * (capital_recovery_factor(self.wacc, self.life_years) + self.fom_share)

    def daily_capacity_cost(self, energy_gwh: float, duration_h: float) -> float:
        """kEUR/day for a storage of `energy_gwh` GWh and `duration_h` hours."""
        power_mw = 1000.0 * energy_gwh / duration_h
        return self.annual_cost_per_mw(duration_h) * power_mw / 365.0

    def loss_factor(self) -> float:
        return 1.0 / self.efficiency - 1.0

    def with_(self, **kw) -> "StorageCost":
        return replace(self, **kw)


# Ranges consistent with 2025 estimates for 2-hour Li-ion systems in Europe
# (all-in capex ~90-160 EUR/kWh, WACC 5-9 %); see the paper for sources.
COST_LOW = StorageCost(capex_eur_per_kwh=90.0, wacc=0.05, life_years=20.0, fom_share=0.02, label="low")
COST_CENTRAL = StorageCost()
COST_HIGH = StorageCost(capex_eur_per_kwh=160.0, wacc=0.09, life_years=12.0, fom_share=0.03, label="high")
COST_PRESETS = {c.label: c for c in (COST_LOW, COST_CENTRAL, COST_HIGH)}
