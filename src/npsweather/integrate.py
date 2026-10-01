"""Build the analysis tables.

parks       one row per park unit: name, designation, region, coordinates,
            matched station, match quality, and visitation-data summary
park_month  one row per (unit_code, year, month): visitation outcome, status
            and event flags, key park attributes, and the matched station's
            weather for that month

Weather-model sample (flag `model_sample` on park_month; nothing is deleted):
  1. park has a good station match (within GOOD_MATCH_KM, enough coverage)
  2. park open that month (positive recreation visits)
  3. outside the COVID period and federal shutdowns
  4. complete core weather that month; months with missing weather are
     dropped, not imputed
Parks and months outside the sample stay in the tables for descriptive
analysis and seasonality clustering.
"""
from __future__ import annotations

import json
import logging

import pandas as pd

from . import config, regions, weather_monthly

log = logging.getLogger(__name__)

COORD_KEEP = ["unit_code", "park_name", "designation", "states", "latitude", "longitude", "coord_source"]
MATCH_KEEP = [
    "unit_code", "station_id", "station_name", "station_state", "station_elev_m",
    "distance_km", "coverage", "match_quality",
]
PARK_ID_COLS = [
    "unit_code", "park_name", "designation", "region", "primary_state", "states", "multi_state",
    "latitude", "longitude", "coord_source",
]
PANEL_PARK_COLS = [
    "unit_code", "park_name", "designation", "region", "primary_state", "multi_state",
    "latitude", "longitude", "station_id", "distance_km", "coverage", "match_quality",
    "weather_eligible",
]


def build_parks(units: pd.DataFrame, coords: pd.DataFrame, match: pd.DataFrame) -> pd.DataFrame:
    """Park-level table: identity, region, station match, visitation summary."""
    attrs = coords[[c for c in COORD_KEEP if c in coords.columns]].merge(
        match[[c for c in MATCH_KEEP if c in match.columns]], on="unit_code", how="left"
    )
    attrs = regions.assign_regions(attrs)
    attrs["weather_eligible"] = attrs["match_quality"].eq("good")
    summary = units.drop(columns=[c for c in units.columns if c != "unit_code" and c in attrs.columns])
    parks = attrs.merge(summary, on="unit_code", how="left")
    ordered = [c for c in PARK_ID_COLS if c in parks.columns]
    return parks[ordered + [c for c in parks.columns if c not in ordered]].sort_values("unit_code").reset_index(drop=True)


def _sample_rules() -> list[tuple[str, callable]]:
    """Ordered rules defining the weather-model sample (label, row filter)."""
    return [
        (
            f"park has a good station match (<= {config.GOOD_MATCH_KM:.0f} km, "
            f">= {config.MIN_STATION_MONTH_COVERAGE:.0%} monthly coverage)",
            lambda pm: pm["weather_eligible"],
        ),
        ("park open that month (positive recreation visits)", lambda pm: pm["status"].eq("positive")),
        ("outside COVID period and federal shutdowns", lambda pm: ~pm["covid_period"] & pm["shutdown_days"].eq(0)),
        ("complete weather that month (missing months dropped)", lambda pm: pm["weather_complete"]),
    ]


def model_sample_mask(pm: pd.DataFrame) -> pd.Series:
    """True for rows that pass every sample rule."""
    mask = pd.Series(True, index=pm.index)
    for _, rule in _sample_rules():
        mask &= rule(pm)
    return mask


def attrition_table(pm: pd.DataFrame) -> pd.DataFrame:
    """Rows and parks remaining after each sample rule, applied in order."""
    mask = pd.Series(True, index=pm.index)
    rows = [{"step": "all park-months", "rows": len(pm), "parks": pm["unit_code"].nunique(), "dropped": 0}]
    for label, rule in _sample_rules():
        kept = mask & rule(pm)
        rows.append(
            {
                "step": label,
                "rows": int(kept.sum()),
                "parks": int(pm.loc[kept, "unit_code"].nunique()),
                "dropped": int(mask.sum() - kept.sum()),
            }
        )
        mask = kept
    return pd.DataFrame(rows)


def build_park_month(visits: pd.DataFrame, parks: pd.DataFrame) -> pd.DataFrame:
    """Visitation panel joined to park attributes and matched-station weather."""
    station_ids = parks["station_id"].dropna().unique().tolist()
    frames = [weather_monthly.monthly_for_station(s) for s in station_ids]
    weather = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame(
        columns=["station_id", "year", "month", *weather_monthly.CORE_MONTHLY]
    )
    weather = weather.drop(columns=["days_in_month"], errors="ignore")

    pm = (
        visits.merge(parks[[c for c in PANEL_PARK_COLS if c in parks.columns]], on="unit_code", how="left")
        .merge(weather, on=["station_id", "year", "month"], how="left")
    )
    pm["weather_eligible"] = pm["weather_eligible"].eq(True)
    pm["weather_complete"] = pm[weather_monthly.CORE_MONTHLY].notna().all(axis=1)
    pm["model_sample"] = model_sample_mask(pm)
    return pm.sort_values(["unit_code", "date"]).reset_index(drop=True)


def quality_report(pm: pd.DataFrame, parks: pd.DataFrame) -> dict:
    """Headline data-quality numbers for the report and check-ins."""
    dist_q = parks["distance_km"].quantile([0.5, 0.9, 0.99]).round(1)
    positive = pm["status"].eq("positive")
    eligible_open = positive & pm["weather_eligible"]
    report = {
        "study_period": f"{config.STUDY_START_YEAR}-{config.STUDY_END_YEAR}",
        "units_with_visitation": int(len(parks)),
        "units_with_coordinates": int(parks["latitude"].notna().sum()),
        "weather_eligible_parks": int(parks["weather_eligible"].sum()),
        "match_quality": {k: int(v) for k, v in parks["match_quality"].value_counts().items()},
        "units_by_region": {k: int(v) for k, v in parks["region"].value_counts().items()},
        "station_distance_km_quantiles": {f"q{int(q * 100)}": float(v) for q, v in dist_q.items()},
        "park_months": int(len(pm)),
        "status_counts": {k: int(v) for k, v in pm["status"].value_counts().items()},
        "share_rows_weather_complete": round(float(pm["weather_complete"].mean()), 4),
        "share_eligible_open_rows_weather_complete": round(float(pm.loc[eligible_open, "weather_complete"].mean()), 4)
        if eligible_open.any() else None,
        "covid_period_rows": int(pm["covid_period"].sum()),
        "shutdown_affected_rows": int((pm["shutdown_days"] > 0).sum()),
        "model_sample_rows": int(pm["model_sample"].sum()),
        "model_sample_parks": int(pm.loc[pm["model_sample"], "unit_code"].nunique()),
    }
    config.QUALITY_REPORT_FILE.parent.mkdir(parents=True, exist_ok=True)
    config.QUALITY_REPORT_FILE.write_text(json.dumps(report, indent=2))
    return report