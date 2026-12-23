"""Deterministic intraday component m(t) = F0 + mu(t) of residual demand."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy.interpolate import CubicSpline

# Duck-curve residual demand profile (GW, hours 0..23), French power system around 2035
# (RTE, Bilan previsionnel 2025-2035, Fig. 20, trajectory R3, shifted by +4.5 GW; Section 6.1 of the paper).
DUCK_CURVE_GW = np.array(
    [31.4, 31.3, 30.3, 30.3, 31.8, 35.1, 39.2, 41.1, 39.2, 33.7, 26.9, 22.9,
     19.0, 15.2, 16.0, 18.3, 22.9, 29.4, 36.4, 39.4, 38.5, 37.1, 37.0, 35.1],
    dtype=float,
)
# Earlier stylized profile (not used in the paper).
DUCK_CURVE_STYLIZED_GW = np.array(
    [37, 37, 35.5, 35, 36, 40, 45, 48, 46, 41, 34, 29,
     26, 20.5, 21, 23, 29, 34, 39, 44, 47.8, 47, 44, 41],
    dtype=float,
)


@dataclass(frozen=True)
class PeriodicProfile:
    """24-hour periodic profile m(t) = level + mu(t), with mu centred.

    ``hourly[h]`` is the average of the centred profile over the hour
    [h, h+1). The periodic cubic spline interpolates it at the centre of the
    hour, t = h + knot_offset (0.5 by default).
    """

    level: float
    hourly: np.ndarray
    knot_offset: float = 0.5
    _spline: CubicSpline = field(init=False, repr=False, compare=False)
    _dspline: object = field(init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        values = np.asarray(self.hourly, dtype=float)
        if values.shape != (24,):
            raise ValueError("hourly must contain 24 values.")
        values = values - values.mean()
        object.__setattr__(self, "hourly", values)
        knots = self.knot_offset + np.arange(25, dtype=float)
        spline = CubicSpline(knots, np.r_[values, values[0]], bc_type="periodic")
        object.__setattr__(self, "_spline", spline)
        object.__setattr__(self, "_dspline", spline.derivative())

    @classmethod
    def from_raw(cls, raw_hourly, knot_offset: float = 0.5) -> "PeriodicProfile":
        raw = np.asarray(raw_hourly, dtype=float)
        return cls(level=float(raw.mean()), hourly=raw - raw.mean(), knot_offset=knot_offset)

    def _wrap(self, t):
        t = np.asarray(t, dtype=float)
        return self.knot_offset + np.mod(t - self.knot_offset, 24.0)

    def mu(self, t):
        """Centred intraday shape mu(t) (GW)."""
        return self._spline(self._wrap(t))

    def m(self, t):
        """Mean residual demand m(t) = F0 + mu(t) (GW)."""
        return self.level + self.mu(t)

    def dm(self, t):
        """Time derivative m'(t) (GW/h)."""
        return self._dspline(self._wrap(t))

    def to_dict(self) -> dict:
        return {"level": float(self.level), "hourly": self.hourly.tolist(),
                "knot_offset": self.knot_offset}

    @classmethod
    def from_dict(cls, d: dict) -> "PeriodicProfile":
        return cls(level=d["level"], hourly=np.asarray(d["hourly"]),
                   knot_offset=d.get("knot_offset", 0.5))
