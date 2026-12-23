"""Duck-curve market model used in the paper."""

from __future__ import annotations

from .model import MarketModel
from .seasonality import DUCK_CURVE_GW, PeriodicProfile


def duck_market(base: MarketModel, price_range=None) -> MarketModel:
    """Market model with the duck-curve profile m(t) and the parameters
    (alpha, beta, kappa, sigma_X) of ``base`` (a calibrated market model).

    With price_range=None (as in the paper), the calibrated (alpha, beta) are kept, so that
    the price impact of storage is unchanged. Otherwise (alpha, beta) are rescaled so that
    alpha + beta m(t) spans price_range.
    """
    mk = MarketModel(base.alpha, base.beta, base.kappa, base.sigma_X, PeriodicProfile.from_raw(DUCK_CURVE_GW))
    return mk if price_range is None else mk.with_price_range(*price_range)
