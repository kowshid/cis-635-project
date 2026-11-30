"""Quiet Parks recommender: every rule that decides a recommendation.

Notebook 02 backtests this exact file (it writes an identical copy from a
%%writefile cell; run scripts/sync_notebook.py after changing this file), and
the website's site/engine.js is a line-by-line JavaScript port that
tests/test_site.py checks against it on the same data.

Calendar: every year is mapped to 365 days (Feb 29 is folded into Feb 28),
so day-of-year (doy) 0 is Jan 1 and 364 is Dec 31. A trip of `days` days
(1-7, default 7) that starts on doy d covers days d .. d + days - 1; a trip
that starts in late December runs into January of the next year.

Weather rule for one past year and one trip window (daily station data):
  comfortable days = days whose high is between high_min_f and high_max_f
  rainy days       = days with precipitation >= rain_day_in
  snowy days       = days with snowfall >= snow_day_in
  The window "meets the limits" that year if comfortable days >= min_comfy_days,
  rainy days <= max_rainy_days and snowy days <= max_snowy_days (the day limits
  are capped at the trip length). Counts are scaled to the trip length when a
  day is missing; a year counts only when at least 5/7 of the trip's days
  (rounded up) have data. Snow is ignored for stations that do not measure it.
  p_meet = share of past years in which the window met the limits.

Crowd rule: notebook 02 forecasts a smooth daily crowd curve for each park and
year (monthly NPS counts turned into days). A window's crowd level is its mean
daily level as a percent of the park's busiest window of the same length that
year, so 100 means peak season and 30 means 30% of peak.

Ranking ("filter, then sort by crowds"): a window qualifies when the park is
open on every day of the trip, at least MIN_YEARS past years have data, and
p_meet >= reliability. Qualifying windows are sorted from quietest to busiest
and recommended trips do not overlap. When nothing qualifies, the closest
windows (highest p_meet) are shown instead, with the limit they missed most
often.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, replace
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pandas as pd

WINDOW = 7              # default and longest trip (days)
MIN_TRIP_DAYS = 1
N_DAYS = 365
MONTH_DAYS = np.array([31, 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31])
MONTH_START = np.concatenate([[0], np.cumsum(MONTH_DAYS)[:-1]])
DAY_MONTH = np.repeat(np.arange(12), MONTH_DAYS)   # month index (0-11) of each doy
MIN_VALID_DAYS = 5      # a past year's 7-day window counts if >= 5 of its 7 days have data
MIN_YEARS = 10          # a window needs >= 10 counted past years to qualify
SMOOTH_ITERATIONS = 40  # passes of the mean-preserving smoother (monthly -> daily)
QUIET_PCT = 50          # "quiet" week in the backtest: crowd <= 50% of peak
EPS = 1e-6

# Encoding of weather.npz (written by notebook 02)
TMAX_OFFSET = 60        # uint8 value = round(daily high in F) + 60, so -60 F .. 194 F
PRCP_SCALE = 100        # uint16 value = round(precipitation in inches * 100)
SNOW_SCALE = 10         # uint8 value = round(snowfall in inches * 10), capped at 254
MISSING_U8 = 255
MISSING_U16 = 65535

LIMIT_NAMES = {"fail_temp": "temperature", "fail_rain": "rain", "fail_snow": "snow"}


def min_valid_days(days: int) -> int:
    """Days with data a past year's window needs: 5/7 of the trip, rounded up (5 of 7, 3 of 3, 1 of 1)."""
    return -(-MIN_VALID_DAYS * int(days) // WINDOW)


# ---------------------------------------------------------------- calendar

def doy_of(d: date) -> int:
    """Day of year in the 365-day calendar (Feb 29 -> Feb 28)."""
    month, day = d.month, d.day
    if month == 2 and day == 29:
        day = 28
    return int(MONTH_START[month - 1] + day - 1)


def date_of(year: int, doy: int) -> date:
    """Calendar date of a 365-day doy in a given year."""
    doy = int(doy) % N_DAYS
    month = int(DAY_MONTH[doy])
    return date(int(year), month + 1, int(doy - MONTH_START[month] + 1))


def window_dates(year: int, doy: int, days: int = WINDOW) -> tuple[date, date]:
    """First and last date of the trip that starts on doy."""
    start = date_of(year, doy)
    return start, start + timedelta(days=int(days) - 1)


def window_label(year: int, doy: int, days: int = WINDOW) -> str:
    start, end = window_dates(year, doy, days)
    if days == 1:
        return f"{start:%a %b %d, %Y}"
    return f"{start:%a %b %d} - {end:%a %b %d, %Y}"


# ---------------------------------------------------------------- weather

def encode_weather(tmax_f, prcp_in, snow_in):
    """Float arrays (NaN = missing) -> compact unsigned integers for weather.npz."""
    tmax_f, prcp_in, snow_in = (np.asarray(a, dtype=float) for a in (tmax_f, prcp_in, snow_in))
    t = np.where(np.isnan(tmax_f), MISSING_U8, np.clip(np.rint(tmax_f) + TMAX_OFFSET, 0, 254)).astype(np.uint8)
    p = np.where(np.isnan(prcp_in), MISSING_U16, np.clip(np.rint(prcp_in * PRCP_SCALE), 0, 65534)).astype(np.uint16)
    s = np.where(np.isnan(snow_in), MISSING_U8, np.clip(np.rint(snow_in * SNOW_SCALE), 0, 254)).astype(np.uint8)
    return t, p, s


def decode_weather(t, p, s):
    """Inverse of encode_weather: float32 arrays with NaN for missing days."""
    tmax = np.where(t == MISSING_U8, np.nan, t.astype(np.float32) - TMAX_OFFSET).astype(np.float32)
    prcp = np.where(p == MISSING_U16, np.nan, p.astype(np.float32) / PRCP_SCALE).astype(np.float32)
    snow = np.where(s == MISSING_U8, np.nan, s.astype(np.float32) / SNOW_SCALE).astype(np.float32)
    return tmax, prcp, snow


@dataclass(frozen=True)
class Comfort:
    """The user's trip length and definition of comfortable weather."""
    high_min_f: float = 50.0
    high_max_f: float = 70.0
    min_comfy_days: int = 5
    max_rainy_days: int = 2
    max_snowy_days: int = 0
    rain_day_in: float = 0.10
    snow_day_in: float = 1.0
    reliability: float = 0.50
    trip_days: int = WINDOW

    def validated(self) -> "Comfort":
        lo, hi = sorted((float(self.high_min_f), float(self.high_max_f)))
        days = int(np.clip(self.trip_days, MIN_TRIP_DAYS, WINDOW))
        return replace(self, high_min_f=lo, high_max_f=hi, trip_days=days,
                       min_comfy_days=int(np.clip(self.min_comfy_days, 0, days)),
                       max_rainy_days=int(np.clip(self.max_rainy_days, 0, days)),
                       max_snowy_days=int(np.clip(self.max_snowy_days, 0, days)),
                       rain_day_in=max(float(self.rain_day_in), 0.01),
                       snow_day_in=max(float(self.snow_day_in), 0.1),
                       reliability=float(np.clip(self.reliability, 0.0, 1.0)))


class WeatherStore:
    """Daily highs, precipitation and snowfall for every station, as
    (station, year, 365) float32 arrays with NaN for missing days."""

    def __init__(self, station_ids, years, tmax, prcp, snow, start_years=None):
        self.station_ids = [str(s) for s in station_ids]
        self.index = {s: i for i, s in enumerate(self.station_ids)}
        self.years = np.asarray(years, dtype=int)
        if np.any(np.diff(self.years) != 1):
            raise ValueError("weather years must be consecutive")
        self.tmax = np.asarray(tmax, dtype=np.float32)
        self.prcp = np.asarray(prcp, dtype=np.float32)
        self.snow = np.asarray(snow, dtype=np.float32)
        self.start_years = np.asarray(self.years if start_years is None else start_years, dtype=int)
        # a station "measures snow" if at least half of its days have a snowfall value
        self.has_snow = (~np.isnan(self.snow)).reshape(len(self.station_ids), -1).mean(axis=1) >= 0.5

    @classmethod
    def load(cls, path, start_years=None):
        z = np.load(path, allow_pickle=False)
        tmax, prcp, snow = decode_weather(z["tmax"], z["prcp"], z["snow"])
        return cls(z["station_ids"], z["years"], tmax, prcp, snow, start_years=start_years)

    def window_stats(self, station_id, comfort: Comfort, start_years=None, doys=None, per_year=False) -> dict:
        """Weather statistics of trip windows (comfort.trip_days long) for one station.

        Returns arrays over `doys` (default: all 365 start days): n_years,
        p_meet, fail_temp, fail_rain, fail_snow (shares of counted years),
        mean_high (F), mean_rainy_days and mean_snowy_days. With per_year=True
        also the (year, doy) matrices `passed` and `counted`."""
        comfort = comfort.validated()
        days, need = comfort.trip_days, min_valid_days(comfort.trip_days)
        s = self.index[str(station_id)]
        years = self.start_years if start_years is None else np.asarray(start_years, dtype=int)
        years = years[(years >= self.years[0]) & (years <= self.years[-1])]
        doys = np.arange(N_DAYS) if doys is None else np.atleast_1d(np.asarray(doys, dtype=int))
        t, p, sn = self.tmax[s].ravel(), self.prcp[s].ravel(), self.snow[s].ravel()
        idx = (years - self.years[0])[:, None] * N_DAYS + doys[None, :]
        inside = idx + days <= t.size
        idx = np.where(inside, idx, 0)

        def window_sum(values):
            c = np.concatenate([[0.0], np.cumsum(values, dtype=float)])
            return c[idx + days] - c[idx]

        vt, vp, vs = ~np.isnan(t), ~np.isnan(p), ~np.isnan(sn)
        with np.errstate(invalid="ignore"):
            comfy = vt & (t >= comfort.high_min_f - EPS) & (t <= comfort.high_max_f + EPS)
            rainy = vp & (p >= comfort.rain_day_in - EPS)
            snowy = vs & (sn >= comfort.snow_day_in - EPS)
        n_t, n_p, n_s = window_sum(vt), window_sum(vp), window_sum(vs)
        with np.errstate(invalid="ignore", divide="ignore"):
            comfy_days = days * window_sum(comfy) / n_t
            rainy_days = days * window_sum(rainy) / n_p
            snowy_days = days * window_sum(snowy) / n_s
            high = window_sum(np.where(vt, t, 0.0)) / n_t

        counted = inside & (n_t >= need) & (n_p >= need)
        snow_known = inside & (n_s >= need) & bool(self.has_snow[s])
        pass_t = comfy_days >= comfort.min_comfy_days - EPS
        pass_r = rainy_days <= comfort.max_rainy_days + EPS
        pass_s = ~snow_known | (snowy_days <= comfort.max_snowy_days + EPS)
        passed = counted & pass_t & pass_r & pass_s

        n_years = counted.sum(axis=0)
        with np.errstate(invalid="ignore", divide="ignore"):
            share = lambda m: np.where(n_years > 0, (counted & m).sum(axis=0) / n_years, np.nan)
            n_snow = (counted & snow_known).sum(axis=0)
            out = {
                "doy": doys,
                "n_years": n_years,
                "p_meet": share(passed),
                "fail_temp": share(~pass_t),
                "fail_rain": share(~pass_r),
                "fail_snow": share(~pass_s),
                "mean_high": np.where(n_years > 0, np.where(counted, high, 0).sum(axis=0) / n_years, np.nan),
                "mean_rainy_days": np.where(n_years > 0, np.where(counted, rainy_days, 0).sum(axis=0) / n_years, np.nan),
                "mean_snowy_days": np.where(n_snow > 0, np.where(counted & snow_known, snowy_days, 0).sum(axis=0) / n_snow, np.nan),
                "snow_data": bool(self.has_snow[s]),
            }
        if per_year:
            out.update(years=years, passed=passed, counted=counted)
        return out


# ---------------------------------------------------------------- crowds

def month_means(daily):
    """(..., 365) daily values -> (..., 12) monthly means."""
    daily = np.asarray(daily, dtype=float)
    return np.add.reduceat(daily, MONTH_START, axis=-1) / MONTH_DAYS


def monthly_to_daily(month_level, n_iter: int = SMOOTH_ITERATIONS):
    """Turn monthly mean daily levels into a smooth daily curve.

    month_level: (..., 12) mean daily level of each month, 0 for a closed month.
    Each pass smooths with a 3-day moving average (wrapping around the year),
    keeps closed months at 0 and rescales every open month so its mean stays
    exactly the monthly value (a mean-preserving smoother in the spirit of
    Rymes and Myers, 2001). Returns (..., 365) values >= 0."""
    lvl = np.asarray(month_level, dtype=float)
    shape = lvl.shape[:-1]
    lvl = np.nan_to_num(lvl.reshape(-1, 12), nan=0.0).clip(min=0.0)
    closed_day = (lvl <= 0)[:, DAY_MONTH]
    x = lvl[:, DAY_MONTH].copy()
    for _ in range(n_iter):
        x = (np.roll(x, 1, axis=1) + x + np.roll(x, -1, axis=1)) / 3.0
        x[closed_day] = 0.0
        current = month_means(x)
        with np.errstate(invalid="ignore", divide="ignore"):
            factor = np.where(current > 0, lvl / current, 0.0)
        x *= factor[:, DAY_MONTH]
    return x.reshape(*shape, N_DAYS)


def window_crowd(curve, open_day, days: int = WINDOW):
    """Crowd level of every trip window of `days` days (start doy 0..364,
    wrapping into the next year).

    Returns (pct, open_win, mean): pct = window mean as % of the busiest open
    window of the same length, open_win = park open on every day of the window,
    mean = raw window mean."""
    days = int(days)
    curve = np.asarray(curve, dtype=float)
    open_day = np.asarray(open_day, dtype=bool)
    ext = np.concatenate([curve, curve[:days - 1]])
    c = np.concatenate([[0.0], np.cumsum(ext)])
    mean = (c[days:] - c[:-days]) / days
    ext_open = np.concatenate([open_day, open_day[:days - 1]]).astype(int)
    o = np.concatenate([[0], np.cumsum(ext_open)])
    open_win = (o[days:] - o[:-days]) == days
    peak = mean[open_win].max() if open_win.any() else np.nan
    with np.errstate(invalid="ignore", divide="ignore"):
        pct = 100.0 * mean / peak
    return pct, open_win, mean


# ---------------------------------------------------------------- ranking

def circular_gap(a: int, b: int) -> int:
    d = abs(int(a) - int(b)) % N_DAYS
    return min(d, N_DAYS - d)


def pick_non_overlapping(doys_in_order, n: int, gap: int = WINDOW) -> list[int]:
    """Greedily keep doys (in the given order) that are >= gap days apart."""
    chosen = []
    for d in doys_in_order:
        if all(circular_gap(d, c) >= gap for c in chosen):
            chosen.append(int(d))
            if len(chosen) == n:
                break
    return chosen


def missed_limit(row) -> str:
    """Name of the limit a window missed most often in past years."""
    shares = {LIMIT_NAMES[k]: row[k] for k in LIMIT_NAMES if pd.notna(row.get(k))}
    if not shares or max(shares.values()) <= 0:
        return ""
    return max(shares, key=shares.get)


def week_table(crowd_pct, open_win, stats: dict) -> pd.DataFrame:
    """One row per start doy with the crowd and weather statistics."""
    doys = np.asarray(stats["doy"])
    df = pd.DataFrame({k: v for k, v in stats.items() if k not in ("snow_data", "years", "passed", "counted")})
    df["crowd_pct"] = np.asarray(crowd_pct)[doys]
    df["open"] = np.asarray(open_win)[doys]
    df["snow_data"] = stats["snow_data"]
    return df


def qualifies(df: pd.DataFrame, comfort: Comfort):
    """(eligible, passing) masks: eligible = open, enough years, known crowd."""
    eligible = df["open"] & (df["n_years"] >= MIN_YEARS) & np.isfinite(df["crowd_pct"])
    passing = eligible & (df["p_meet"] >= comfort.validated().reliability - EPS)
    return eligible, passing


def best_weeks(crowd_pct, open_win, stats: dict, comfort: Comfort, n: int = 5):
    """Filter, then sort by crowds. Returns (status, rows) where status is
    "match" (rows meet the limits) or "closest" (nothing met them; rows are
    the windows that came closest) or "none" (park never open). crowd_pct and
    open_win must be for windows of comfort.trip_days days."""
    days = comfort.validated().trip_days
    df = week_table(crowd_pct, open_win, stats)
    eligible, passing = qualifies(df, comfort)
    if passing.any():
        status = "match"
        cand = df[passing].sort_values(["crowd_pct", "p_meet", "doy"], ascending=[True, False, True])
    elif eligible.any():
        status = "closest"
        cand = df[eligible].sort_values(["p_meet", "crowd_pct", "doy"], ascending=[False, True, True])
    else:
        return "none", df.iloc[0:0].assign(missed="")
    picks = pick_non_overlapping(cand["doy"].to_numpy(), n, gap=days)
    rows = cand.set_index("doy", drop=False).loc[picks].reset_index(drop=True)
    rows["missed"] = rows.apply(missed_limit, axis=1)
    return status, rows


# ---------------------------------------------------------------- data facade

class Recommender:
    """Loads the files notebook 02 writes (data/) and answers both questions."""

    def __init__(self, data_dir):
        data_dir = Path(data_dir)
        self.meta = json.loads((data_dir / "meta.json").read_text())
        self.weather = WeatherStore.load(data_dir / "weather.npz", start_years=self.meta.get("weather_start_years"))
        z = np.load(data_dir / "crowd.npz", allow_pickle=False)
        units = [str(u) for u in z["unit_codes"]]
        self.years = [int(y) for y in z["years"]]
        self.crowd = z["crowd"].astype(np.float32)
        self.open_day = z["open_day"].astype(bool)
        self.curve_mean = self.crowd.mean(axis=2)
        self._windows = {}

        parks = pd.read_csv(data_dir / "parks.csv", dtype={"unit_code": str, "station_id": str})
        parks = parks[parks["unit_code"].isin(units) & parks["station_id"].isin(self.weather.index)]
        self.parks = parks.sort_values("park_name").reset_index(drop=True)
        self.row = {u: i for i, u in enumerate(units)}

    # -- helpers
    def windows(self, i: int, j: int, days: int = WINDOW):
        """(pct, open_win, mean) of park row i, forecast year index j, for trips of `days` days (cached)."""
        key = (i, j, int(days))
        if key not in self._windows:
            pct, open_win, mean = window_crowd(self.crowd[i, j], self.open_day[i], days)
            self._windows[key] = (pct.astype(np.float32), open_win, mean.astype(np.float32))
        return self._windows[key]

    def year_index(self, year: int) -> int:
        return int(np.clip(int(year) - self.years[0], 0, len(self.years) - 1))

    def park(self, unit_code: str) -> pd.Series:
        return self.parks.loc[self.parks["unit_code"] == unit_code].iloc[0]

    def regions(self) -> list[str]:
        return sorted(self.parks["region"].dropna().unique())

    def unit_types(self) -> list[str]:
        return sorted(self.parks["unit_type"].dropna().unique())

    def filter_parks(self, region=None, unit_types=None) -> pd.DataFrame:
        p = self.parks
        if region and region != "All regions":
            p = p[p["region"] == region]
        if unit_types:
            p = p[p["unit_type"].isin(unit_types)]
        return p

    def visitors_per_day(self, unit_code: str, year: int, doys, days: int = WINDOW) -> np.ndarray:
        i, j = self.row[unit_code], self.year_index(year)
        base = float(self.park(unit_code).get("daily_visits", np.nan))
        mean = self.windows(i, j, days)[2]
        with np.errstate(invalid="ignore", divide="ignore"):
            return base * mean[np.asarray(doys)] / self.curve_mean[i, j]

    # -- question 1: best trips for one park in one year
    def weeks_for_park(self, unit_code: str, year: int, comfort: Comfort, n: int = 5):
        """Returns (status, best rows, full-year table)."""
        days = comfort.validated().trip_days
        i, j = self.row[unit_code], self.year_index(year)
        park = self.park(unit_code)
        pct, open_win, _ = self.windows(i, j, days)
        stats = self.weather.window_stats(park["station_id"], comfort)
        status, rows = best_weeks(pct, open_win, stats, comfort, n=n)
        year_table = week_table(pct, open_win, stats)
        if len(rows):
            rows["visitors_per_day"] = self.visitors_per_day(unit_code, year, rows["doy"], days)
        return status, rows, year_table

    # -- question 2: best parks for one trip
    def parks_for_dates(self, start: date, comfort: Comfort, region=None, unit_types=None):
        """Returns (matches, closest): parks whose window meets the limits,
        sorted by crowd, and open parks that came closest (by p_meet)."""
        days = comfort.validated().trip_days
        doy, j = doy_of(start), self.year_index(start.year)
        records = []
        for _, park in self.filter_parks(region, unit_types).iterrows():
            i = self.row[park["unit_code"]]
            pct, open_win, _ = self.windows(i, j, days)
            stats = self.weather.window_stats(park["station_id"], comfort, doys=[doy])
            row = {k: (v[0] if isinstance(v, np.ndarray) else v) for k, v in stats.items()}
            row.update(unit_code=park["unit_code"], park_name=park["park_name"], state=park.get("state", ""),
                       unit_type=park["unit_type"], region=park["region"], lat=park["lat"], lon=park["lon"],
                       crowd_pct=float(pct[doy]), open=bool(open_win[doy]),
                       visitors_per_day=float(self.visitors_per_day(park["unit_code"], start.year, [doy], days)[0]))
            records.append(row)
        df = pd.DataFrame(records)
        if df.empty:
            return df, df
        eligible, passing = qualifies(df, comfort)
        matches = df[passing].sort_values(["crowd_pct", "p_meet"], ascending=[True, False])
        closest = df[eligible & ~passing].sort_values(["p_meet", "crowd_pct"], ascending=[False, True])
        closest = closest.assign(missed=closest.apply(missed_limit, axis=1)) if len(closest) else closest.assign(missed="")
        return matches.reset_index(drop=True), closest.reset_index(drop=True)
