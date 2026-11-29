"""Turn data/ (written by notebook 07) into the static website's data files.

The website (site/) runs entirely in the visitor's browser, so this script
packs what it needs into a few compressed binary files plus manifest.json:

  site/data/manifest.json   parks, years, settings, backtest summary, file list
  site/data/tmax.bin.gz     daily highs, uint8 (as in weather.npz)
  site/data/prcp.bin.gz     daily precipitation, uint16 little-endian
  site/data/snow.bin.gz     daily snowfall, uint8
  site/data/crowd.bin.gz    daily crowd curves, float16 little-endian
  site/data/open.bin.gz     open days per park, uint8

Usage:  python scripts/build_site.py            (reads data/, writes site/data/)
        python scripts/build_site.py --data DIR --out DIR
"""

import argparse
import gzip
import hashlib
import json
import math
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
import recommender as r  # noqa: E402

PARK_FIELDS = ["unit_code", "park_name", "unit_type", "region", "state", "lat", "lon", "cluster_name", "daily_visits",
               "history_years", "limited_history", "station_id", "station_name", "distance_mi"]


def clean(value):
    """JSON-safe value: NaN -> None, numpy scalars -> Python."""
    if isinstance(value, np.generic):
        value = value.item()
    if isinstance(value, float) and math.isnan(value):
        return None
    return value


def write_gz(path: Path, array: np.ndarray) -> str:
    raw = np.ascontiguousarray(array).tobytes()
    path.write_bytes(gzip.compress(raw, compresslevel=9, mtime=0))
    return hashlib.sha256(raw).hexdigest()[:10]


def build(data_dir: Path, out_dir: Path) -> dict:
    data_dir, out_dir = Path(data_dir), Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    rec = r.Recommender(data_dir)
    weather = np.load(data_dir / "weather.npz", allow_pickle=False)
    crowd = np.load(data_dir / "crowd.npz", allow_pickle=False)
    station_ids = [str(s) for s in weather["station_ids"]]
    units = [str(u) for u in crowd["unit_codes"]]

    parks = []
    for _, p in rec.parks.iterrows():
        row = {k: clean(p.get(k)) for k in PARK_FIELDS}
        row["crowd_index"] = units.index(p["unit_code"])
        row["station_index"] = station_ids.index(str(p["station_id"]))
        parks.append(row)

    arrays = {
        "tmax": weather["tmax"].astype(np.uint8),
        "prcp": weather["prcp"].astype("<u2"),
        "snow": weather["snow"].astype(np.uint8),
        "crowd": crowd["crowd"].astype("<f2").view("<u2"),
        "open": crowd["open_day"].astype(np.uint8),
    }
    files = {}
    for name, arr in arrays.items():
        digest = write_gz(out_dir / f"{name}.bin.gz", arr)
        files[name] = f"{name}.bin.gz?v={digest}"

    meta = json.loads(json.dumps(rec.meta), parse_constant=lambda _: None)
    manifest = {
        "meta": meta,
        "forecast_years": [int(y) for y in rec.years],
        "weather": {"station_ids": station_ids, "years": [int(y) for y in weather["years"]],
                    "start_years": [int(y) for y in rec.weather.start_years],
                    "has_snow": [int(x) for x in rec.weather.has_snow]},
        "crowd": {"n_parks": len(units), "n_years": len(rec.years)},
        "parks": parks,
        "files": files,
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, allow_nan=False, separators=(",", ":")))
    return manifest


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--data", default=str(REPO / "data"))
    ap.add_argument("--out", default=str(REPO / "site" / "data"))
    args = ap.parse_args()
    manifest = build(Path(args.data), Path(args.out))
    total = sum(f.stat().st_size for f in Path(args.out).iterdir())
    print(f"Wrote {args.out}: {len(manifest['parks'])} parks, {len(manifest['weather']['station_ids'])} stations, "
          f"{total / 1e6:.1f} MB")


if __name__ == "__main__":
    main()
