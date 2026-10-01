"""Derive an NPS region for each park from its state(s).

Uses the seven legacy NPS regions, assigned by state. This is an
approximation: a few units near Washington, DC that sit in MD, VA, or WV
(administered by National Capital) map to Northeast here.

Multi-state parks take the region that most of their states belong to. A tie
(e.g. Lake Mead: AZ, NV) is broken by the state of the matched weather
station when it is one of the park's states, otherwise by the first listed
state.
"""
from __future__ import annotations

from collections import Counter

import pandas as pd

NPS_REGION_BY_STATE: dict[str, str] = {
    "AK": "Alaska",
    **dict.fromkeys(["CA", "HI", "ID", "NV", "OR", "WA", "AS", "GU", "MP"], "Pacific West"),
    **dict.fromkeys(["AZ", "CO", "MT", "NM", "OK", "TX", "UT", "WY"], "Intermountain"),
    **dict.fromkeys(["AR", "IA", "IL", "IN", "KS", "MI", "MN", "MO", "ND", "NE", "OH", "SD", "WI"], "Midwest"),
    **dict.fromkeys(["AL", "FL", "GA", "KY", "LA", "MS", "NC", "PR", "SC", "TN", "VI"], "Southeast"),
    **dict.fromkeys(["CT", "DE", "MA", "MD", "ME", "NH", "NJ", "NY", "PA", "RI", "VA", "VT", "WV"], "Northeast"),
    "DC": "National Capital",
}


def parse_states(value) -> list[str]:
    """'ID,MT,WY' -> ['ID', 'MT', 'WY']; anything non-string -> []."""
    if not isinstance(value, str):
        return []
    return [part.strip().upper() for part in value.split(",") if part.strip()]


def primary_state(states, hint=None) -> str | None:
    """The state that represents a park for region assignment."""
    listed = [s for s in parse_states(states) if s in NPS_REGION_BY_STATE]
    if not listed:
        return None
    counts = Counter(NPS_REGION_BY_STATE[s] for s in listed)
    top = max(counts.values())
    candidates = [s for s in listed if counts[NPS_REGION_BY_STATE[s]] == top]
    if isinstance(hint, str) and hint.upper() in candidates:
        return hint.upper()
    return candidates[0]


def assign_regions(df: pd.DataFrame, states_col: str = "states", hint_col: str = "station_state") -> pd.DataFrame:
    """Add primary_state, region, and multi_state columns."""
    out = df.copy()
    hints = out[hint_col] if hint_col in out.columns else pd.Series(None, index=out.index, dtype=object)
    out["primary_state"] = [primary_state(s, h) for s, h in zip(out[states_col], hints)]
    out["region"] = out["primary_state"].map(NPS_REGION_BY_STATE)
    out["multi_state"] = [len(parse_states(s)) > 1 for s in out[states_col]]
    return out