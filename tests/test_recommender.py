from datetime import date

import numpy as np
import pytest

import recommender as r


def one_station(tmax, prcp=None, snow=None, years=None):
    """WeatherStore for one station with constant-shape arrays (years, 365)."""
    years = np.arange(1990, 1990 + tmax.shape[0]) if years is None else years
    prcp = np.zeros_like(tmax) if prcp is None else prcp
    snow = np.zeros_like(tmax) if snow is None else snow
    return r.WeatherStore(["S"], years, tmax[None], prcp[None], snow[None])


def test_calendar_roundtrip_and_leap_day():
    assert r.doy_of(date(2027, 1, 1)) == 0
    assert r.doy_of(date(2027, 12, 31)) == 364
    assert r.doy_of(date(2028, 2, 29)) == r.doy_of(date(2028, 2, 28))
    for d in range(r.N_DAYS):
        assert r.doy_of(r.date_of(2027, d)) == d
    start, end = r.window_dates(2027, 362)
    assert (end - start).days == 6 and end.year == 2028


def test_encode_decode_roundtrip_keeps_missing():
    t = np.array([[-20.4, 55.6, np.nan, 130.0]])
    p = np.array([[0.0, 0.104, np.nan, 3.0]])
    s = np.array([[np.nan, 1.04, 0.0, 30.0]])
    dt, dp, ds = r.decode_weather(*r.encode_weather(t, p, s))
    assert np.isnan(dt[0, 2]) and np.isnan(dp[0, 2]) and np.isnan(ds[0, 0])
    assert dt[0, 1] == 56 and abs(dp[0, 1] - 0.10) < 1e-6 and abs(ds[0, 1] - 1.0) < 1e-6
    assert ds[0, 3] == pytest.approx(25.4)            # snowfall is capped at 25.4 in


def test_smoother_preserves_monthly_means_and_closures():
    lvl = np.array([0, 0, 1, 3, 6, 10, 12, 11, 7, 3, 0.5, 0], dtype=float)
    daily = r.monthly_to_daily(lvl)
    assert np.allclose(r.month_means(daily), lvl)
    assert (daily >= 0).all()
    assert (daily[r.DAY_MONTH == 0] == 0).all() and (daily[r.DAY_MONTH == 11] == 0).all()
    jumps = np.abs(np.diff(daily[r.DAY_MONTH < 10]))
    assert jumps.max() < 1.0                          # smooth: no monthly steps


def test_window_crowd_peak_is_100_and_wraps():
    curve = np.ones(r.N_DAYS)
    curve[200:207] = 5.0
    pct, open_win, _ = r.window_crowd(curve, np.ones(r.N_DAYS, bool))
    assert pct[200] == pytest.approx(100.0)
    assert np.nanmin(pct) == pytest.approx(20.0)
    open_day = np.ones(r.N_DAYS, bool)
    open_day[2] = False
    _, open_win, _ = r.window_crowd(curve, open_day)
    assert not open_win[362] and not open_win[2] and open_win[3]   # window from Dec 29 covers Jan 3


def test_weather_window_rules():
    tmax = np.full((30, r.N_DAYS), 60.0, dtype=np.float32)
    prcp = np.zeros_like(tmax)
    prcp[:, ::7] = 0.5                                 # about one rainy day per week
    w = one_station(tmax, prcp)
    st = w.window_stats("S", r.Comfort())
    assert st["n_years"][0] == 30 and st["p_meet"][0] == 1.0
    assert st["mean_rainy_days"][0] == pytest.approx(1.0)
    st = w.window_stats("S", r.Comfort(max_rainy_days=0))
    assert st["p_meet"][0] == 0.0 and st["fail_rain"][0] == 1.0
    st = w.window_stats("S", r.Comfort(high_min_f=65, high_max_f=80))
    assert st["p_meet"][0] == 0.0 and st["fail_temp"][0] == 1.0
    st = w.window_stats("S", r.Comfort(), doys=[10], start_years=[1990, 1991])
    assert st["n_years"][0] == 2


def test_last_window_needs_next_year_and_missing_days():
    tmax = np.full((3, r.N_DAYS), 60.0, dtype=np.float32)
    tmax[1, 100:103] = np.nan                          # 3 missing days: window not counted
    w = one_station(tmax)
    st = w.window_stats("S", r.Comfort())
    assert st["n_years"][364] == 2                     # last year's Dec 31 window has no next year
    assert st["n_years"][100] == 2
    assert st["n_years"][95] == 3                      # 2 missing days in the window: still counted


def test_snow_limit_ignored_without_snow_data():
    tmax = np.full((20, r.N_DAYS), 60.0, dtype=np.float32)
    snow = np.full_like(tmax, 5.0)
    assert one_station(tmax, snow=snow).window_stats("S", r.Comfort())["p_meet"][0] == 0.0
    no_snow = one_station(tmax, snow=np.full_like(tmax, np.nan))
    st = no_snow.window_stats("S", r.Comfort())
    assert st["p_meet"][0] == 1.0 and not st["snow_data"]


def test_best_weeks_filters_then_sorts_by_crowd():
    curve = 1 + np.sin(2 * np.pi * (np.arange(r.N_DAYS) - 100) / r.N_DAYS)
    pct, open_win, _ = r.window_crowd(curve, np.ones(r.N_DAYS, bool))
    tmax = np.full((30, r.N_DAYS), 90.0, dtype=np.float32)
    tmax[:, 150:250] = 60.0                            # comfortable only in late May - early Sep
    stats = one_station(tmax).window_stats("S", r.Comfort())
    status, rows = r.best_weeks(pct, open_win, stats, r.Comfort(), n=5)
    assert status == "match" and len(rows) == 5
    assert (rows["p_meet"] >= 0.5).all()
    assert rows["doy"].between(150 - 2, 249 - 4).all()  # >= 5 of the 7 days inside the comfortable period
    assert list(rows["crowd_pct"]) == sorted(rows["crowd_pct"])
    doys = rows["doy"].tolist()
    assert all(r.circular_gap(a, b) >= 7 for i, a in enumerate(doys) for b in doys[i + 1:])


def test_best_weeks_fallback_and_closed_park():
    curve = np.ones(r.N_DAYS)
    open_day = np.ones(r.N_DAYS, bool)
    open_day[:120] = False
    pct, open_win, _ = r.window_crowd(curve, open_day)
    stats = one_station(np.full((30, r.N_DAYS), 95.0, dtype=np.float32)).window_stats("S", r.Comfort())
    status, rows = r.best_weeks(pct, open_win, stats, r.Comfort())
    assert status == "closest" and (rows["doy"] >= 120).all() and (rows["missed"] == "temperature").all()
    status, rows = r.best_weeks(pct, np.zeros(r.N_DAYS, bool), stats, r.Comfort())
    assert status == "none" and rows.empty


def test_comfort_validation():
    c = r.Comfort(high_min_f=80, high_max_f=60, max_rainy_days=12, reliability=1.5).validated()
    assert (c.high_min_f, c.high_max_f, c.max_rainy_days, c.reliability) == (60, 80, 7, 1.0)


def test_trip_length_rules():
    assert [r.min_valid_days(d) for d in range(1, 8)] == [1, 2, 3, 3, 4, 5, 5]
    c = r.Comfort(trip_days=3, min_comfy_days=5, max_rainy_days=4, max_snowy_days=9).validated()
    assert (c.trip_days, c.min_comfy_days, c.max_rainy_days, c.max_snowy_days) == (3, 3, 3, 3)
    assert r.Comfort(trip_days=0).validated().trip_days == 1 and r.Comfort(trip_days=12).validated().trip_days == 7
    assert r.window_label(2027, 155, 1) == "Sat Jun 05, 2027"
    assert r.window_label(2027, 155, 3) == "Sat Jun 05 - Mon Jun 07, 2027"


def test_short_trip_windows():
    curve = np.ones(r.N_DAYS)
    curve[100] = 8.0                                    # one very busy day
    pct, open_win, _ = r.window_crowd(curve, np.ones(r.N_DAYS, bool), days=1)
    assert pct[100] == pytest.approx(100.0) and pct[101] == pytest.approx(12.5)
    pct3, _, _ = r.window_crowd(curve, np.ones(r.N_DAYS, bool), days=3)
    assert pct3[98] == pytest.approx(100.0) and pct3[101] == pytest.approx(30.0)
    tmax = np.full((30, r.N_DAYS), 60.0, dtype=np.float32)
    prcp = np.zeros_like(tmax)
    prcp[:, 200] = 1.0                                  # rain on one day each year
    w = one_station(tmax, prcp)
    st = w.window_stats("S", r.Comfort(trip_days=1, max_rainy_days=0))
    assert st["p_meet"][200] == 0.0 and st["p_meet"][199] == 1.0 and st["p_meet"][201] == 1.0
    st = w.window_stats("S", r.Comfort(trip_days=3, max_rainy_days=0))
    assert list(st["p_meet"][197:202]) == [1.0, 0.0, 0.0, 0.0, 1.0]
    tmax[3, 50:52] = np.nan                             # 2 of 3 days missing: that year is not counted
    st = one_station(tmax).window_stats("S", r.Comfort(trip_days=3), doys=[50])
    assert st["n_years"][0] == 29


def test_short_trips_do_not_overlap():
    curve = 1 + np.sin(2 * np.pi * np.arange(r.N_DAYS) / r.N_DAYS)
    pct, open_win, _ = r.window_crowd(curve, np.ones(r.N_DAYS, bool), days=2)
    stats = one_station(np.full((30, r.N_DAYS), 60.0, dtype=np.float32)).window_stats("S", r.Comfort(trip_days=2))
    status, rows = r.best_weeks(pct, open_win, stats, r.Comfort(trip_days=2), n=5)
    doys = rows["doy"].tolist()
    assert status == "match" and len(doys) == 5
    assert all(r.circular_gap(a, b) >= 2 for i, a in enumerate(doys) for b in doys[i + 1:])
    assert max(r.circular_gap(a, b) for i, a in enumerate(doys) for b in doys[i + 1:]) < 14   # packed, not 7 apart
