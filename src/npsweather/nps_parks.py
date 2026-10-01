"""Park names, designations, states, and coordinates.

Main source is the NPS Data API (one record per park code). Visitation unit
codes the API doesn't know are filled from manual/park_coords_override.csv,
whose non-empty fields replace the API values:

    unit_code, park_name, designation, states, latitude, longitude, note

Units still lacking coordinates are written to reports/park_coords_missing.csv.

Source order for the API records:
  1. data/raw/nps/nps_api_parks.json     local cache from an earlier run
  2. the live API                        when NPS_API_KEY is set
  3. manual/nps_api_parks_snapshot.json  committed copy, so the Colab notebook
                                         runs for anyone without a key
"""
from __future__ import annotations

import json
import logging
import os

import pandas as pd

from . import config
from .io_utils import get_session

log = logging.getLogger(__name__)

API_FIELDS = ("parkCode", "fullName", "designation", "states", "latitude", "longitude")
SNAPSHOT_FILE = config.MANUAL_DIR / "nps_api_parks_snapshot.json"
OVERRIDE_FIELDS = ["park_name", "designation", "states", "latitude", "longitude"]
COORD_COLUMNS = ["unit_code", "park_name", "designation", "states", "latitude", "longitude", "coord_source"]


def _clean_text(s: pd.Series) -> pd.Series:
    """Strip strings; empty strings and non-strings become None."""
    return s.map(lambda v: (v.strip() or None) if isinstance(v, str) else None)


def _fetch_from_api(key: str) -> list[dict]:
    records, start, session = [], 0, get_session()
    while True:
        resp = session.get(
            config.NPS_API_PARKS_URL,
            params={"limit": 500, "start": start},
            headers={"X-Api-Key": key},  # header, so the key never appears in URLs/logs
            timeout=config.HTTP_TIMEOUT,
        )
        resp.raise_for_status()
        payload = resp.json()
        batch = payload.get("data", [])
        records.extend({f: p.get(f) for f in API_FIELDS} for p in batch)
        start += len(batch)
        total = int(payload.get("total") or 0)
        if not batch or start >= total:
            return records


def fetch_nps_api_parks(refresh: bool = False) -> pd.DataFrame:
    """All parks from the NPS API (cache -> live API -> committed snapshot)."""
    cache = config.NPS_API_CACHE_FILE
    key = os.environ.get("NPS_API_KEY", "").strip()

    if cache.exists() and not refresh:
        records = json.loads(cache.read_text())
    elif key:
        records = _fetch_from_api(key)
        cache.parent.mkdir(parents=True, exist_ok=True)
        cache.write_text(json.dumps(records, indent=1))
        log.info("NPS API: cached %d parks to %s", len(records), cache)
    elif SNAPSHOT_FILE.exists():
        log.info("NPS_API_KEY not set; using committed snapshot %s", SNAPSHOT_FILE)
        records = json.loads(SNAPSHOT_FILE.read_text())
    else:
        raise RuntimeError(
            "NPS_API_KEY is not set and no snapshot exists. Get a free key at "
            f"{config.NPS_API_SIGNUP_URL} and put it in .env (local) or Colab "
            f"Secrets, or commit a snapshot to {SNAPSHOT_FILE}."
        )

    api = pd.DataFrame.from_records(records, columns=list(API_FIELDS)).rename(
        columns={"parkCode": "unit_code", "fullName": "park_name"}
    )
    for col in ("unit_code", "park_name", "designation", "states"):
        api[col] = _clean_text(api[col])
    api["unit_code"] = api["unit_code"].str.upper()
    for col in ("latitude", "longitude"):
        api[col] = pd.to_numeric(api[col], errors="coerce")
    return api.dropna(subset=["unit_code"]).drop_duplicates("unit_code")


def load_overrides() -> pd.DataFrame:
    """Manual corrections; missing columns and empty cells are allowed."""
    cols = ["unit_code", *OVERRIDE_FIELDS, "note"]
    path = config.COORDS_OVERRIDE_FILE
    if not path.exists():
        return pd.DataFrame(columns=cols)
    ov = pd.read_csv(path, dtype=str, keep_default_na=False).reindex(columns=cols)
    for col in ("unit_code", "park_name", "designation", "states", "note"):
        ov[col] = _clean_text(ov[col])
    ov["unit_code"] = ov["unit_code"].str.upper()
    for col in ("latitude", "longitude"):
        ov[col] = pd.to_numeric(ov[col], errors="coerce")
    return ov.dropna(subset=["unit_code"]).drop_duplicates("unit_code", keep="last")


def build_park_coords(units: pd.DataFrame, refresh: bool = False) -> pd.DataFrame:
    """One row per visitation unit: name, designation, states, coordinates, source."""
    api = fetch_nps_api_parks(refresh)
    coords = units[["unit_code"]].merge(api, on="unit_code", how="left")

    # Names/types in the visitation file (not present in Main_Data.csv) take priority.
    if "park_name" in units.columns:
        coords["park_name"] = units["park_name"].reset_index(drop=True).fillna(coords["park_name"])
    if "park_type" in units.columns:
        coords["designation"] = units["park_type"].reset_index(drop=True).fillna(coords["designation"])

    has_point = coords["latitude"].notna() & coords["longitude"].notna()
    coords["coord_source"] = has_point.map({True: "nps_api", False: None})

    ov = load_overrides()
    ov = ov[ov["unit_code"].isin(coords["unit_code"])].set_index("unit_code")
    if len(ov):
        codes = coords["unit_code"]
        for field in OVERRIDE_FIELDS:
            new = codes.map(ov[field])
            coords[field] = new.where(new.notna(), coords[field])
        manual_point = codes.map(ov["latitude"]).notna() & codes.map(ov["longitude"]).notna()
        coords.loc[manual_point, "coord_source"] = "manual"
        log.info("Applied %d manual overrides (%d with coordinates)", len(ov), int(manual_point.sum()))

    missing = coords[coords["latitude"].isna() | coords["longitude"].isna()]
    config.REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    template = missing[["unit_code", *OVERRIDE_FIELDS]].assign(note="")
    template.to_csv(config.MISSING_COORDS_FILE, index=False)
    if len(missing):
        log.warning(
            "%d of %d units have no coordinates (listed in %s). They will be "
            "excluded from the weather join unless added to %s.",
            len(missing), len(coords), config.MISSING_COORDS_FILE, config.COORDS_OVERRIDE_FILE,
        )
    return coords[COORD_COLUMNS]