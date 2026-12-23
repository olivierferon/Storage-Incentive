"""Calibration on historical French data.

Pipeline (Section 6.1 of the paper):

1. Residual demand X = load - (run-of-river + solar + wind + biomass + waste), in GW.
2. Price curve S = alpha + beta X + eps (OLS, 95% CI).
3. Deseasonalisation of X in *local time* (Europe/Paris), working days:
       mode "daily_mean": X = F_d + mu(h) + E   (F_d = mean of day d; as in
                           the original code, removes day-to-day level shocks)
       mode "global"    : X = F0  + mu(h) + E   (level shocks stay in E)
   mu is a centred 24-h periodic cubic spline through the hourly means.
4. OU on E: exact AR(1) discretisation without intercept on genuinely
   consecutive observations (optionally restricted to the same day):
       E_{t+dt} = phi E_t + eps,  kappa = -log(phi)/dt,
       sigma_X^2 = Var(eps) 2 kappa / (1 - phi^2).
5. delta: daily TSO cost (kEUR) = delta0 + delta * int_day S_t^2 dt.
"""

from __future__ import annotations

import json
import re
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

from .model import MarketModel
from .seasonality import PeriodicProfile

DEFAULT_PRODUCTION_COLUMNS = (
    "fr_hydro run-of-river and poundage",
    "fr_solar",
    "fr_wind offshore",
    "fr_wind onshore",
    "fr_biomass",
    "fr_waste",
)


# ---------------------------------------------------------------------------
# Small statistics helpers (no statsmodels dependency)
# ---------------------------------------------------------------------------

def ols(y: np.ndarray, x: np.ndarray, intercept: bool = True, level: float = 0.95) -> dict:
    y = np.asarray(y, dtype=float)
    x = np.asarray(x, dtype=float)
    x2 = x[:, None] if x.ndim == 1 else x
    Xd = np.column_stack([np.ones(len(y)), x2]) if intercept else x2
    coef, *_ = np.linalg.lstsq(Xd, y, rcond=None)
    resid = y - Xd @ coef
    n, k = Xd.shape
    s2 = resid @ resid / (n - k)
    cov = s2 * np.linalg.inv(Xd.T @ Xd)
    se = np.sqrt(np.diag(cov))
    tq = stats.t.ppf(0.5 + level / 2, n - k)
    tss = np.sum((y - y.mean()) ** 2) if intercept else np.sum(y ** 2)
    return {"coef": coef, "se": se, "ci": np.column_stack([coef - tq * se, coef + tq * se]),
            "r2": 1 - resid @ resid / tss, "resid": resid, "n": n}


# ---------------------------------------------------------------------------
# Data preparation
# ---------------------------------------------------------------------------

def parse_dates(values, utc: bool = True) -> pd.Series:
    """Parse timestamps written either in ISO format ('2016-10-01 00:00:00') or
    day-first ('01/10/2016 00:00', as in French Excel exports). Naive
    timestamps are taken as UTC."""
    v = pd.Series(values)
    if pd.api.types.is_datetime64_any_dtype(v):
        return pd.to_datetime(v, utc=utc)
    sample = v.dropna().astype(str).head(50)
    if sample.str.match(r"^\d{1,2}/\d{1,2}/\d{4}").all():
        for fmt in ("%d/%m/%Y %H:%M", "%d/%m/%Y %H:%M:%S", "%d/%m/%Y"):
            try:
                return pd.to_datetime(v, format=fmt, utc=utc)
            except (ValueError, TypeError):
                pass
        return pd.to_datetime(v, dayfirst=True, format="mixed", utc=utc)
    try:
        return pd.to_datetime(v, format="ISO8601", utc=utc)
    except (ValueError, TypeError):
        return pd.to_datetime(v, format="mixed", utc=utc)


def read_market_csv(path, **kwargs) -> pd.DataFrame:
    """Read a market CSV whatever its separator (',' or ';') and decimal mark.

    The separator is detected from the header line; a decimal comma is used
    when the separator is ';' and numbers are written with commas.
    """
    with open(path, "r", encoding=kwargs.pop("encoding", "utf-8-sig")) as f:
        header = f.readline()
        line = f.readline()
    sep = ";" if header.count(";") > header.count(",") else ","
    decimal = "," if sep == ";" and re.search(r"\d,\d", line) else "."
    return pd.read_csv(path, sep=sep, decimal=decimal, encoding="utf-8-sig", **kwargs)


def build_residual_demand(df: pd.DataFrame, date_col: str = "date", price_col: str = "fr_price",
                          load_col: str = "fr_load",
                          production_cols=DEFAULT_PRODUCTION_COLUMNS,
                          optional_cols=("fr_wind offshore",), mw_to_gw: float = 1e-3) -> pd.DataFrame:
    """Return a clean frame with columns time (UTC), X (GW), S (EUR/MWh).

    Timestamps without time zone are taken as UTC (ENTSO-E exports).
    Column-name variants are accepted (e.g. '... and pondage' / '... and poundage').
    """
    aliases = {"fr_hydro run-of-river and pondage": "fr_hydro run-of-river and poundage"}
    df = df.rename(columns={k: v for k, v in aliases.items() if k in df.columns and v not in df.columns})
    missing = {date_col, price_col, load_col, *production_cols} - set(df.columns)
    missing -= set(optional_cols)
    if missing:
        raise ValueError(f"Missing columns: {sorted(missing)}")
    out = pd.DataFrame({"time": pd.DatetimeIndex(parse_dates(df[date_col]))})
    out["S"] = pd.to_numeric(df[price_col], errors="coerce")
    prod = 0.0
    for col in production_cols:
        if col in df.columns:
            v = pd.to_numeric(df[col], errors="coerce")
            prod = prod + (v.fillna(0.0) if col in optional_cols else v)
    out["X"] = (pd.to_numeric(df[load_col], errors="coerce") - prod) * mw_to_gw
    out = (out.dropna().sort_values("time").drop_duplicates("time").reset_index(drop=True))
    if len(out) < 100:
        raise ValueError("Not enough clean observations.")
    return out


def infer_dt_hours(times: pd.Series) -> float:
    gaps = times.diff().dropna() / pd.Timedelta(hours=1)
    gaps = gaps[gaps > 0]
    return float(gaps.median())


def fit_price_curve(data: pd.DataFrame, start=None, end=None, robust: bool = False) -> dict:
    """OLS of S on X. ``start``/``end`` restrict the sample (e.g. drop 2022).

    robust=True uses a Huber M-estimator (IRLS) to limit the influence of
    price spikes; CIs are then only indicative.
    """
    d = data
    if start is not None:
        d = d[d["time"] >= pd.Timestamp(start, tz="UTC")]
    if end is not None:
        d = d[d["time"] < pd.Timestamp(end, tz="UTC")]
    res = ols(d["S"].to_numpy(), d["X"].to_numpy())
    if robust:
        x, y = d["X"].to_numpy(), d["S"].to_numpy()
        w = np.ones_like(y)
        for _ in range(50):
            sw = np.sqrt(w)
            coef, *_ = np.linalg.lstsq(np.column_stack([sw, sw * x]), sw * y, rcond=None)
            r = y - coef[0] - coef[1] * x
            scale = 1.4826 * np.median(np.abs(r - np.median(r)))
            u = np.abs(r) / (1.345 * scale)
            w = np.where(u <= 1, 1.0, 1.0 / u)
        # weighted least squares at the final Huber weights (indicative CIs)
        res = ols(sw * y, np.column_stack([sw, sw * x]), intercept=False)
    return {"alpha": float(res["coef"][0]), "beta": float(res["coef"][1]),
            "ci": np.asarray(res["ci"]).tolist(), "r2": float(res["r2"]), "n": int(len(d))}


def restrict(data: pd.DataFrame, start=None, end=None, tz: str = "Europe/Paris") -> pd.DataFrame:
    """Keep observations with local date in [start, end] (inclusive, 'YYYY-MM-DD')."""
    d = data
    loc = d["time"].dt.tz_convert(tz).dt.tz_localize(None)
    mask = np.ones(len(d), dtype=bool)
    if start is not None:
        mask &= (loc >= pd.Timestamp(start)).to_numpy()
    if end is not None:
        mask &= (loc < pd.Timestamp(end) + pd.Timedelta(days=1)).to_numpy()
    return d[mask].reset_index(drop=True)


def fit_price_curve_within(data: pd.DataFrame, tz: str = "Europe/Paris",
                           working_days_only: bool = True, min_day_coverage: float = 0.9) -> dict:
    """Within-day slope of the price curve.

    Regresses S_t - mean_day(S) on X_t - mean_day(X) (day fixed effects), which
    is the slope consistent with a residual demand deseasonalised by its daily
    mean: it captures how prices move with residual demand *within* a day,
    and not the level differences between days or years (fuel prices, crisis).
    alpha is then set so that alpha + beta * mean(X) = mean(S) on the sample.
    Also returns diagnostics: amplitude of the mean hourly price profile and
    mean daily top-2/bottom-2 hourly spread, observed vs implied by beta.
    """
    d = data.copy()
    d["local"] = d["time"].dt.tz_convert(tz)
    d["day"] = d["local"].dt.normalize()
    if working_days_only:
        d = d[d["local"].dt.weekday < 5]
    dt = infer_dt_hours(data["time"])
    cnt = d.groupby("day")["X"].transform("size")
    d = d[cnt >= min_day_coverage * 24.0 / dt].copy()
    sd = d["S"] - d.groupby("day")["S"].transform("mean")
    xd = d["X"] - d.groupby("day")["X"].transform("mean")
    res = ols(sd.to_numpy(), xd.to_numpy(), intercept=False)
    beta = float(res["coef"][0])
    alpha = float(d["S"].mean() - beta * d["X"].mean())
    hour = d["local"].dt.hour
    prof_S = d.groupby(hour)["S"].mean()
    prof_X = d.groupby(hour)["X"].mean()
    tb2 = d.groupby("day")["S"].apply(lambda s: s.nlargest(2).mean() - s.nsmallest(2).mean()).mean()
    return {"alpha": alpha, "beta": beta, "ci": np.asarray(res["ci"]).reshape(-1, 2)[0].tolist(),
            "r2": float(res["r2"]), "n": int(len(d)), "method": "within-day",
            "mean_price": float(d["S"].mean()), "mean_X": float(d["X"].mean()),
            "price_profile_amplitude_observed": float(prof_S.max() - prof_S.min()),
            "price_profile_amplitude_implied": float(beta * (prof_X.max() - prof_X.min())),
            "mean_daily_tb2_hourly_observed": float(tb2)}


# ---------------------------------------------------------------------------
# Deseasonalisation and OU
# ---------------------------------------------------------------------------

def deseasonalize(data: pd.DataFrame, tz: str = "Europe/Paris", working_days_only: bool = True,
                  mode: str = "daily_mean", months=None, timestamp_is_interval_start: bool = True,
                  min_day_coverage: float = 0.9, exclude_dates=()) -> dict:
    """Estimate m(t) = F0 + mu(t) and the residual E (see module docstring)."""
    if mode not in ("daily_mean", "global"):
        raise ValueError("mode must be 'daily_mean' or 'global'.")
    dt = infer_dt_hours(data["time"])
    d = data.copy()
    d["local"] = d["time"].dt.tz_convert(tz)
    d["day"] = d["local"].dt.normalize()
    if working_days_only:
        d = d[d["local"].dt.weekday < 5]
    if months is not None:
        d = d[d["local"].dt.month.isin(list(months))]
    if len(exclude_dates):
        excl = pd.to_datetime(list(exclude_dates)).tz_localize(tz).normalize()
        d = d[~d["day"].isin(excl)]
    counts = d.groupby("day")["X"].transform("size")
    d = d[counts >= min_day_coverage * 24.0 / dt].copy()
    if d.empty:
        raise ValueError("No data left after filtering.")

    d["F_d"] = d.groupby("day")["X"].transform("mean")
    F0 = float(d.groupby("day")["F_d"].first().mean())
    base = d["F_d"] if mode == "daily_mean" else F0
    d["hour"] = d["local"].dt.hour
    hourly = (d["X"] - base).groupby(d["hour"]).mean().reindex(range(24))
    if hourly.isna().any():
        raise ValueError(f"Missing hours: {hourly[hourly.isna()].index.tolist()}")
    offset = 0.5 if timestamp_is_interval_start else 0.5 - dt
    profile = PeriodicProfile(level=F0, hourly=hourly.to_numpy(), knot_offset=offset)
    local_hour = (d["local"].dt.hour + d["local"].dt.minute / 60 + d["local"].dt.second / 3600).to_numpy()
    # each observation represents an interval: evaluate mu at its centre
    centre_shift = 0.5 * dt if timestamp_is_interval_start else -0.5 * dt
    mu_obs = profile.mu(local_hour + centre_shift)
    base_arr = d["F_d"].to_numpy() if mode == "daily_mean" else F0
    d["E"] = d["X"].to_numpy() - base_arr - mu_obs
    daily_levels = d.groupby("day")["F_d"].first()
    return {"profile": profile, "frame": d[["time", "local", "day", "X", "E"]].reset_index(drop=True),
            "dt_hours": dt, "mode": mode, "daily_level_std": float(daily_levels.std()),
            "n_days": int(daily_levels.size)}


def fit_ou(frame: pd.DataFrame, dt_hours: float, within_day: bool = True, level: float = 0.95) -> dict:
    """Exact-discretisation AR(1) on consecutive observations of E."""
    f = frame.sort_values("time").reset_index(drop=True)
    gap = (f["time"].diff() / pd.Timedelta(hours=1)).to_numpy()[1:]
    ok = np.isclose(gap, dt_hours)
    if within_day:
        ok &= (f["day"].to_numpy()[1:] == f["day"].to_numpy()[:-1])
    E = f["E"].to_numpy()
    e0, e1 = E[:-1][ok], E[1:][ok]
    if e0.size < 10:
        raise ValueError("Not enough consecutive pairs for the OU fit.")
    res = ols(e1, e0, intercept=False, level=level)
    phi, se_phi = float(res["coef"][0]), float(res["se"][0])
    if not 0 < phi < 1:
        raise ValueError(f"AR(1) coefficient outside (0,1): {phi:.4g}")
    kappa = -np.log(phi) / dt_hours
    v_eps = float(np.mean(res["resid"] ** 2))
    sigma = np.sqrt(v_eps * 2 * kappa / (1 - phi ** 2))
    # Delta method for kappa; sigma CI from a parametric bootstrap on phi.
    z = stats.norm.ppf(0.5 + level / 2)
    se_kappa = se_phi / (phi * dt_hours)
    phis = np.clip(phi + se_phi * np.array([-z, z]), 1e-12, 1 - 1e-12)
    kap_b = -np.log(phis) / dt_hours
    sig_b = np.sqrt(v_eps * 2 * kap_b / (1 - phis ** 2))
    return {"kappa": float(kappa), "sigma_X": float(sigma), "phi": phi,
            "kappa_ci": [float(kappa - z * se_kappa), float(kappa + z * se_kappa)],
            "sigma_X_ci": sorted(map(float, sig_b)),
            "half_life_h": float(np.log(2) / kappa), "n_pairs": int(e0.size),
            "empirical_std_E": float(np.std(E)),
            "model_stationary_std": float(sigma / np.sqrt(2 * kappa))}


# ---------------------------------------------------------------------------
# Principal cost parameter delta
# ---------------------------------------------------------------------------

def imbalance_cost(volume, price_up, price_down, convention: str = "paper"):
    """Imbalance cost rate, eq. (40).

    convention="paper": C = -v P_u 1{v<0} + v P_d 1{v>0} (both directions
    counted as costs).
    convention="cash":  C = -v P_u 1{v<0} - v P_d 1{v>0} (selling surplus at
    P_d is a revenue for the TSO).
    """
    v = np.asarray(volume, dtype=float)
    pu, pd_ = np.asarray(price_up, dtype=float), np.asarray(price_down, dtype=float)
    sign = 1.0 if convention == "paper" else -1.0
    return np.where(v < 0, -v * pu, 0.0) + np.where(v > 0, sign * v * pd_, 0.0)


def daily_cost_from_imbalance(df: pd.DataFrame, *, date_col: str = "date",
                              volume_col: str = "fr_totalimbalancevolume",
                              short_price_col: str = "fr_negativeimbalanceprice",
                              long_price_col: str = "fr_positiveimbalanceprice",
                              convention: str = "paper", tz: str = "Europe/Paris",
                              min_coverage: float = 0.9) -> pd.DataFrame:
    """Daily TSO imbalance cost (kEUR) from ENTSO-E style imbalance data.

    Volumes in MW (mean power over each step), prices in EUR/MWh.
    v < 0 (system short) is priced at ``short_price_col`` (P_u in eq. 40),
    v > 0 (system long) at ``long_price_col`` (P_d). Cost per step =
    C * dt / 1000 kEUR. Incomplete local days are dropped.
    Returns columns date (local day, tz-aware), cost (kEUR), n.
    """
    d = pd.DataFrame({"time": pd.DatetimeIndex(parse_dates(df[date_col])),
                      "v": pd.to_numeric(df[volume_col], errors="coerce"),
                      "pu": pd.to_numeric(df[short_price_col], errors="coerce"),
                      "pd": pd.to_numeric(df[long_price_col], errors="coerce")})
    d = d.dropna().sort_values("time").drop_duplicates("time")
    dt = infer_dt_hours(d["time"])
    d["C"] = imbalance_cost(d["v"], d["pu"], d["pd"], convention) * dt / 1000.0
    d["date"] = d["time"].dt.tz_convert(tz).dt.normalize()
    g = d.groupby("date").agg(cost=("C", "sum"), n=("C", "size")).reset_index()
    return g[g["n"] >= min_coverage * 24.0 / dt].reset_index(drop=True)


def daily_integral(data: pd.DataFrame, column: str, dt_hours: float, tz: str = "Europe/Paris",
                   power: int = 2) -> pd.DataFrame:
    d = data.copy()
    d["day"] = d["time"].dt.tz_convert(tz).dt.normalize()
    g = d.groupby("day")
    out = pd.DataFrame({"integral": g[column].apply(lambda s: np.sum(s.to_numpy() ** power) * dt_hours),
                        "count": g.size()})
    # keep complete days only (23/25 h DST days are kept if complete)
    return out[out["count"] >= 23.0 / dt_hours].reset_index()


def fit_delta(data: pd.DataFrame, cost_daily: pd.DataFrame, dt_hours: float,
              tz: str = "Europe/Paris", cost_col: str = "cost", date_col: str = "date") -> dict:
    """Regress daily TSO cost (kEUR) on int_day S^2 dt (NOT on X^2).

    The cost column is 'cost' (or 'Cout')."""
    if cost_col not in cost_daily.columns and "Cout" in cost_daily.columns:
        cost_col = "Cout"
    c = cost_daily[[date_col, cost_col]].copy()
    c["day"] = pd.to_datetime(c[date_col])
    c["day"] = (c["day"].dt.tz_localize(tz) if c["day"].dt.tz is None
                else c["day"].dt.tz_convert(tz)).dt.normalize()
    c[cost_col] = pd.to_numeric(c[cost_col], errors="coerce")
    c = c.dropna().groupby("day", as_index=False)[cost_col].sum()
    s2 = daily_integral(data, "S", dt_hours, tz)
    m = c.merge(s2, on="day", how="inner", validate="one_to_one")
    if len(m) < 10:
        raise ValueError("Not enough matched days for the delta regression.")
    res = ols(m[cost_col].to_numpy(), m["integral"].to_numpy())
    return {"delta": float(res["coef"][1]), "delta0": float(res["coef"][0]),
            "ci": np.asarray(res["ci"]).tolist(), "r2": float(res["r2"]), "n_days": int(len(m))}


def read_pre_csv(file_path) -> pd.DataFrame:
    """Legacy semicolon-separated PRE file (imbalance volumes and prices)."""
    file_path = Path(file_path)
    for enc in ("utf-8-sig", "latin-1"):
        try:
            df = pd.read_csv(file_path, sep=";", encoding=enc)
            break
        except UnicodeDecodeError:
            continue
    cols = ["date", "heure_fin", "Desequilibre", "Tendance", "PREP", "PREN"]
    if len(df.columns) != len(cols):
        raise ValueError(f"Unexpected columns in {file_path}: {list(df.columns)}")
    df.columns = cols
    return df


# ---------------------------------------------------------------------------
# Result container
# ---------------------------------------------------------------------------

@dataclass
class CalibrationResult:
    alpha: float
    beta: float
    kappa: float
    sigma_X: float
    delta: float
    profile: PeriodicProfile
    details: dict = field(default_factory=dict)

    def market_model(self) -> MarketModel:
        return MarketModel(self.alpha, self.beta, self.kappa, self.sigma_X, self.profile)

    def to_json(self, path) -> None:
        d = {k: v for k, v in asdict(self).items() if k not in ("profile", "details")}
        d["profile"] = self.profile.to_dict()
        d["details"] = _jsonable(self.details)
        Path(path).write_text(json.dumps(d, indent=2))

    @classmethod
    def from_json(cls, path) -> "CalibrationResult":
        d = json.loads(Path(path).read_text())
        d["profile"] = PeriodicProfile.from_dict(d["profile"])
        return cls(**d)


def _jsonable(o):
    if isinstance(o, dict):
        return {k: _jsonable(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_jsonable(v) for v in o]
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, (np.floating, np.integer)):
        return o.item()
    if isinstance(o, (PeriodicProfile, pd.DataFrame)):
        return None
    return o


def calibrate(market_df: pd.DataFrame, cost_daily: pd.DataFrame | None = None, *,
              tz: str = "Europe/Paris", mode: str = "daily_mean", within_day: bool | None = None,
              start=None, end=None, price_method: str = "within",
              price_start=None, price_end=None, robust_price: bool = False,
              months=None, delta: str | float = "welfare") -> CalibrationResult:
    """Calibrate the market model on [start, end] (local dates, inclusive).

    price_method: "within" (default) = within-day slope (fit_price_curve_within),
                  "pooled" = OLS of S on X over the window (price_start/price_end
                  can further restrict it), optionally robust.
    delta: "welfare" -> 1/(2 beta) (production cost), a number, or "imbalance"
           (regression on the daily costs in cost_daily).
    """
    data = restrict(build_residual_demand(market_df), start, end, tz)
    if price_method == "within":
        price = fit_price_curve_within(data, tz=tz)
    elif price_method == "pooled":
        price = fit_price_curve(data, price_start, price_end, robust=robust_price)
        price["method"] = "pooled"
    else:
        raise ValueError("price_method must be 'within' or 'pooled'")
    des = deseasonalize(data, tz=tz, mode=mode, months=months)
    if within_day is None:
        within_day = (mode == "daily_mean")
    ou = fit_ou(des["frame"], des["dt_hours"], within_day=within_day)
    if delta == "welfare":
        dres, dval = {"method": "welfare: 1/(2 beta)"}, 0.5 / price["beta"]
    elif delta == "imbalance":
        if cost_daily is None:
            raise ValueError("delta='imbalance' requires cost_daily")
        dres = fit_delta(data, cost_daily, des["dt_hours"], tz=tz)
        dval = dres["delta"]
    else:
        dres, dval = {"method": "given"}, float(delta)
    loc = data["time"].dt.tz_convert(tz)
    details = {"window": {"start": str(loc.min().date()), "end": str(loc.max().date()),
                          "n_obs": int(len(data))},
               "price": price, "ou": ou, "delta": dres,
               "deseasonalisation": {k: des[k] for k in ("dt_hours", "mode", "daily_level_std", "n_days")}}
    return CalibrationResult(price["alpha"], price["beta"], ou["kappa"], ou["sigma_X"], dval,
                             des["profile"], details)


# ---------------------------------------------------------------------------
# Synthetic data (for tests and for running the pipeline without data)
# ---------------------------------------------------------------------------

def synthetic_market_data(start="2018-01-01", end="2021-01-01", *, kappa=0.17, sigma_X=1.44,
                          alpha=21.4, beta=1.83, price_noise=15.0, delta=0.36,
                          daily_level_std=0.0, profile: PeriodicProfile | None = None,
                          tz="Europe/Paris", seed=0):
    """Hourly synthetic data in the column format of the original code.

    Returns (market_df, cost_daily). The intraday shape is defined in local
    time, the OU residual has the given (kappa, sigma_X).
    """
    rng = np.random.default_rng(seed)
    t = pd.date_range(start, end, freq="h", tz="UTC", inclusive="left")
    if profile is None:
        raw = np.array([52, 50, 48, 47, 47, 49, 54, 60, 63, 63, 62, 61,
                        60, 58, 56, 55, 55, 57, 61, 63, 62, 59, 56, 54], float)
        profile = PeriodicProfile.from_raw(raw)
    local = t.tz_convert(tz)
    # value representative of the interval [t, t + 1h): evaluate at its centre
    hour = (local.hour + local.minute / 60).to_numpy(float) + 0.5
    day = local.normalize()
    _, day_idx = np.unique(day, return_inverse=True)
    lev = profile.level + daily_level_std * rng.standard_normal(day_idx.max() + 1)[day_idx]
    phi = np.exp(-kappa)
    sd = sigma_X * np.sqrt((1 - phi ** 2) / (2 * kappa))
    E = np.empty(t.size)
    E[0] = rng.standard_normal() * sigma_X / np.sqrt(2 * kappa)
    eps = rng.standard_normal(t.size)
    for n in range(1, t.size):
        E[n] = phi * E[n - 1] + sd * eps[n]
    X = lev + profile.mu(hour) + E
    S = alpha + beta * X + price_noise * rng.standard_t(4, size=t.size)
    ren = np.abs(10 + 3 * rng.standard_normal(t.size))
    df = pd.DataFrame({"date": t, "fr_price": S, "fr_load": 1000 * (X + ren),
                       "fr_hydro run-of-river and poundage": 1000 * ren * 0.4,
                       "fr_solar": 1000 * ren * 0.2, "fr_wind offshore": 0.0,
                       "fr_wind onshore": 1000 * ren * 0.3, "fr_biomass": 1000 * ren * 0.05,
                       "fr_waste": 1000 * ren * 0.05})
    s2 = pd.Series(S ** 2, index=day).groupby(level=0).sum()
    cost = 500 + delta * s2.to_numpy() + 2000 * rng.standard_normal(s2.size)
    cost_daily = pd.DataFrame({"date": s2.index.tz_localize(None), "cost": cost})
    return df, cost_daily
