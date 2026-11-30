"""Small synthetic data folder in the format notebook 02 writes, for tests."""

import json
from pathlib import Path

import numpy as np
import pandas as pd

import recommender as r

REGIONS = ["Intermountain", "Midwest", "Northeast", "Pacific West", "Southeast"]


def make_data_dir(path, n_parks=10, seed=0) -> Path:
    rng = np.random.default_rng(seed)
    path = Path(path)
    path.mkdir(parents=True, exist_ok=True)
    years = np.arange(1979, 2026)
    start_years = [int(y) for y in years if y <= 2019 or y >= 2023]
    units = ["YELL"] + [f"P{i:03d}" for i in range(1, n_parks)]
    stations = [f"USC00{i:06d}" for i in range(n_parks)]
    lat = np.linspace(28, 47, n_parks)

    doy = np.arange(r.N_DAYS)
    tmax = np.empty((n_parks, len(years), r.N_DAYS), dtype=np.float32)
    for i in range(n_parks):
        mean = 85 - 1.2 * (lat[i] - 25)
        amp = 8 + 0.8 * (lat[i] - 25)
        tmax[i] = mean - amp * np.cos(2 * np.pi * (doy - 20) / 365) + rng.normal(0, 6, (len(years), r.N_DAYS))
    wet = rng.random(tmax.shape) < 0.25
    prcp = np.where(wet, rng.exponential(0.3, tmax.shape), 0.0).astype(np.float32)
    snow = np.where(wet & (tmax < 34), prcp * 10, 0.0).astype(np.float32)
    snow[-1] = np.nan                                        # last station measures no snow
    tmax[rng.random(tmax.shape) < 0.02] = np.nan
    t, p, s = r.encode_weather(tmax, prcp, snow)
    np.savez_compressed(path / "weather.npz", station_ids=np.array(stations), years=years, tmax=t, prcp=p, snow=s)

    forecast_years = np.arange(2026, 2032)
    month_level = np.empty((n_parks, 12))
    closed = np.zeros((n_parks, 12), dtype=bool)
    for i in range(n_parks):
        a = (lat[i] - 28) / 19
        month_level[i] = np.exp(1.5 * a * np.cos(2 * np.pi * (np.arange(12) - 6) / 12))
        if lat[i] > 43:
            closed[i, [0, 1, 11]] = True
    month_level[closed] = 0
    curves = r.monthly_to_daily(month_level)
    curves = curves / curves.max(axis=1, keepdims=True)
    crowd = np.repeat(curves[:, None, :], len(forecast_years), axis=1).astype(np.float16)
    open_day = (~closed)[:, r.DAY_MONTH]
    np.savez_compressed(path / "crowd.npz", unit_codes=np.array(units), years=forecast_years, crowd=crowd, open_day=open_day)

    pd.DataFrame({
        "unit_code": units, "park_name": ["Yellowstone National Park"] + [f"Test Park {i}" for i in range(1, n_parks)],
        "unit_type": ["National Park" if i % 2 == 0 else "National Monument" for i in range(n_parks)],
        "region": [REGIONS[i % len(REGIONS)] for i in range(n_parks)], "state": ["WY"] + ["UT"] * (n_parks - 1),
        "lat": lat, "lon": np.linspace(-120, -75, n_parks), "cluster_name": "C1: Summer peak (Jul, 15%)",
        "daily_visits": rng.uniform(50, 20000, n_parks).round(1), "history_years": 40, "limited_history": False,
        "station_id": stations, "station_name": [f"STATION {i}" for i in range(n_parks)],
        "distance_mi": rng.uniform(1, 25, n_parks), "station_elev_ft": rng.uniform(0, 7000, n_parks),
    }).to_csv(path / "parks.csv", index=False)

    meta = {"built_utc": "test", "visit_years": start_years, "weather_start_years": start_years,
            "forecast_years": forecast_years.tolist(), "crowd_model": "test", "test_years": [2015, 2016],
            "backtest": {"Recommender (ML crowd forecast)": {"actual crowd (% of peak)": 30.0, "weather met": 0.6, "good week": 0.5}}}
    (path / "meta.json").write_text(json.dumps(meta))
    return path
