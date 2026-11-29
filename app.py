"""Quiet Parks: find weeks with comfortable weather and fewer visitors at
U.S. National Park Service sites.

Two questions:
  1. Best weeks for one park in a chosen year.
  2. Best parks in a region for a 7-day trip that starts on a chosen date.

All rules live in recommender.py; the data files in data/ are written by
notebooks 06 and 07 (see README.md).
"""

from __future__ import annotations

import os
from datetime import date, datetime, timedelta
from pathlib import Path

import gradio as gr
import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

import recommender as r

DATA_DIR = Path(os.environ.get("QUIET_PARKS_DATA", Path(__file__).resolve().parent / "data"))
REC = r.Recommender(DATA_DIR)
META = REC.meta
ALL_REGIONS = "All regions"
TODAY = date.today()
YEARS = [y for y in REC.years if y >= TODAY.year] or list(REC.years)
DEFAULT_YEAR = TODAY.year + 1 if TODAY.year + 1 in YEARS else YEARS[0]
DEFAULT_REGION = "Intermountain" if "Intermountain" in REC.regions() else REC.regions()[0]
DEFAULT_START = date(DEFAULT_YEAR, 6, 5)
COLUMN_HELP = ("<small>**Crowds**: the trip's crowd level as a percent of the park's busiest week. "
               "**Visitors/day**: estimate from recent annual visits. **High**: typical daily high. "
               "**Rain / Snow days**: typical number of rainy or snowy days in the 7 days. "
               "**Years OK**: share of past years in which the trip met all your limits. "
               "**Usual miss**: the limit missed most often in the other years.</small>")
WEEK_WIDTHS = ["4%", "25%", "9%", "11%", "8%", "8%", "8%", "13%", "14%"]
PARK_WIDTHS = ["4%", "22%", "6%", "13%", "8%", "10%", "7%", "7%", "7%", "8%", "8%"]


# ---------------------------------------------------------------- helpers

def make_comfort(high_min, high_max, max_rainy, max_snowy, min_comfy, reliability_pct, rain_in, snow_in) -> r.Comfort:
    return r.Comfort(high_min_f=high_min, high_max_f=high_max, max_rainy_days=int(max_rainy), max_snowy_days=int(max_snowy),
                     min_comfy_days=int(min_comfy), reliability=float(reliability_pct) / 100.0,
                     rain_day_in=float(rain_in or 0.1), snow_day_in=float(snow_in or 1.0)).validated()


def fmt_visitors(x) -> str:
    """Two significant digits: 11485 -> '11,000', 312 -> '310', 45 -> '45'."""
    if x is None or not np.isfinite(x) or x <= 0:
        return "n/a"
    if x < 100:
        return f"{x:.0f}"
    step = 10 ** (int(np.floor(np.log10(x))) - 1)
    return f"{round(x / step) * step:,.0f}"


def fmt_num(x, nd=1) -> str:
    return "n/a" if x is None or not np.isfinite(x) else f"{x:.{nd}f}"


def park_label(row) -> str:
    return f"{row['park_name']} ({row['state']})"


def park_choices(region, unit_types):
    parks = REC.filter_parks(region, unit_types)
    return [(park_label(row), row["unit_code"]) for _, row in parks.iterrows()]


def parse_start(value) -> date | None:
    if value is None or value == "":
        return None
    if isinstance(value, datetime):
        return value.date()
    if isinstance(value, date):
        return value
    if isinstance(value, (int, float)):
        return datetime.fromtimestamp(float(value)).date()
    try:
        return datetime.strptime(str(value)[:10], "%Y-%m-%d").date()
    except ValueError:
        return None


def limits_text(c: r.Comfort) -> str:
    return (f"highs of {c.high_min_f:.0f}-{c.high_max_f:.0f} F on at least {c.min_comfy_days} of 7 days, "
            f"at most {c.max_rainy_days} rainy day(s) (>= {c.rain_day_in:.2f} in) and "
            f"at most {c.max_snowy_days} snowy day(s) (>= {c.snow_day_in:.1f} in), "
            f"in at least {c.reliability:.0%} of past years")


def weeks_frame(rows: pd.DataFrame, year: int, status: str) -> pd.DataFrame:
    if rows.empty:
        return pd.DataFrame(columns=["Trip (7 days)"])
    out = pd.DataFrame({
        "#": range(1, len(rows) + 1),
        "Trip (7 days)": [r.window_label(year, d) for d in rows["doy"]],
        "Crowds": [f"{x:.0f}%" for x in rows["crowd_pct"]],
        "Visitors/day": [fmt_visitors(x) for x in rows.get("visitors_per_day", pd.Series(np.nan, index=rows.index))],
        "High (F)": [fmt_num(x, 0) for x in rows["mean_high"]],
        "Rain days": [fmt_num(x) for x in rows["mean_rainy_days"]],
        "Snow days": [fmt_num(x) if sd else "no data" for x, sd in zip(rows["mean_snowy_days"], rows["snow_data"])],
        "Years OK": [f"{p:.0%} of {n}" for p, n in zip(rows["p_meet"], rows["n_years"])],
    })
    out["Usual miss"] = rows["missed"].replace({"": "-", "temperature": "temp"}).to_numpy()
    return out


def parks_frame(df: pd.DataFrame) -> pd.DataFrame:
    if df.empty:
        return pd.DataFrame(columns=["Park"])
    out = pd.DataFrame({
        "#": range(1, len(df) + 1),
        "Park": df["park_name"].to_numpy(),
        "State": df["state"].to_numpy(),
        "Type": df["unit_type"].str.replace("National ", "Natl. ", regex=False).to_numpy(),
        "Crowds": [f"{x:.0f}%" for x in df["crowd_pct"]],
        "Visitors/day": [fmt_visitors(x) for x in df["visitors_per_day"]],
        "High (F)": [fmt_num(x, 0) for x in df["mean_high"]],
        "Rain days": [fmt_num(x) for x in df["mean_rainy_days"]],
        "Snow days": [fmt_num(x) if sd else "no data" for x, sd in zip(df["mean_snowy_days"], df["snow_data"])],
        "Years OK": [f"{p:.0%} of {n}" for p, n in zip(df["p_meet"], df["n_years"])],
    })
    missed = df["missed"] if "missed" in df else df.apply(r.missed_limit, axis=1)
    out["Usual miss"] = missed.replace({"": "-", "temperature": "temp"}).to_numpy()
    return out


# ---------------------------------------------------------------- figures

def year_figure(year_table: pd.DataFrame, rows: pd.DataFrame, year: int, comfort: r.Comfort, title: str):
    t = year_table.sort_values("doy")
    x = [r.date_of(year, d) for d in t["doy"]]
    open_ok = t["open"].to_numpy()
    crowd = np.where(open_ok, t["crowd_pct"], np.nan)
    pmeet = np.where(open_ok & (t["n_years"] >= r.MIN_YEARS), 100 * t["p_meet"], np.nan)
    fig = make_subplots(rows=2, cols=1, shared_xaxes=True, vertical_spacing=0.08, row_heights=[0.55, 0.45],
                        subplot_titles=("Crowd level of a 7-day trip starting that day (% of peak week; gray = closed)",
                                        "Share of past years the trip met your weather limits (%)"))
    fig.add_trace(go.Scatter(x=x, y=crowd, mode="lines", line=dict(color="#b03a2e", width=2), name="crowds",
                             hovertemplate="%{x|%b %d}: %{y:.0f}% of peak<extra></extra>"), row=1, col=1)
    fig.add_trace(go.Scatter(x=x, y=pmeet, mode="lines", fill="tozeroy", line=dict(color="#1e8449", width=1.5), name="weather",
                             hovertemplate="%{x|%b %d}: %{y:.0f}% of years<extra></extra>"), row=2, col=1)
    fig.add_hline(y=100 * comfort.reliability, line=dict(color="black", dash="dash", width=1), row=2, col=1)
    closed = ~open_ok
    if closed.any():
        fig.add_trace(go.Scatter(x=x, y=np.where(closed, 100, np.nan), mode="lines", line=dict(color="lightgray", width=8),
                                 name="closed", hoverinfo="skip"), row=1, col=1)
    for k, d in enumerate(rows["doy"] if len(rows) else [], start=1):
        start, end = r.window_dates(year, d)
        for row in (1, 2):
            fig.add_vrect(x0=start, x1=end + timedelta(days=1), fillcolor="#2e86c1", opacity=0.18, line_width=0, row=row, col=1)
        fig.add_annotation(x=start + timedelta(days=3), y=105, text=str(k), showarrow=False, row=1, col=1,
                           font=dict(color="#1b4f72", size=12))
    fig.update_yaxes(range=[0, 112], row=1, col=1)
    fig.update_yaxes(range=[0, 102], row=2, col=1)
    fig.update_xaxes(dtick="M1", tickformat="%b", row=2, col=1)
    fig.update_layout(height=520, margin=dict(l=40, r=20, t=70, b=30), showlegend=False, title=title,
                      plot_bgcolor="white", hovermode="x unified")
    fig.update_xaxes(gridcolor="#eeeeee")
    fig.update_yaxes(gridcolor="#eeeeee")
    return fig


def map_figure(matches: pd.DataFrame, closest: pd.DataFrame, title: str):
    fig = go.Figure()
    layers = [(closest, "came closest", "#e67e22", 9), (matches, "meets your limits", "#1e8449", 12)]
    for df, name, color, size in layers:
        if df.empty:
            continue
        text = [f"{p} ({s})<br>crowds {c:.0f}% of peak<br>met limits in {m:.0%} of years"
                for p, s, c, m in zip(df["park_name"], df["state"], df["crowd_pct"], df["p_meet"])]
        fig.add_trace(go.Scattergeo(lat=df["lat"], lon=df["lon"], text=text, hoverinfo="text", name=name, mode="markers",
                                    marker=dict(size=size, color=color, line=dict(width=1, color="white"))))
    if not fig.data:
        fig.add_trace(go.Scattergeo(lat=[39.5], lon=[-98.35], mode="markers", marker=dict(size=1, opacity=0), hoverinfo="skip"))
    shown = pd.concat([matches, closest])
    lat = shown["lat"] if len(shown) else pd.Series([24.0, 50.0])
    lon = shown["lon"] if len(shown) else pd.Series([-125.0, -66.0])
    pad_lat = max(2.0, 0.15 * (lat.max() - lat.min()))
    pad_lon = max(3.0, 0.15 * (lon.max() - lon.min()))
    fig.update_geos(projection_type="natural earth", showsubunits=True, subunitcolor="#bbbbbb", showcountries=True,
                    showland=True, landcolor="#f7f7f2", showlakes=True, lakecolor="#dfefff",
                    lataxis_range=[lat.min() - pad_lat, lat.max() + pad_lat],
                    lonaxis_range=[lon.min() - pad_lon, lon.max() + pad_lon])
    fig.update_layout(height=480, margin=dict(l=0, r=0, t=70, b=0), title=title,
                      legend=dict(orientation="h", yanchor="bottom", y=1.0, xanchor="right", x=1.0))
    return fig


# ---------------------------------------------------------------- handlers

def update_parks(region, unit_types, current):
    choices = park_choices(region, unit_types)
    values = [v for _, v in choices]
    value = current if current in values else (values[0] if values else None)
    return gr.Dropdown(choices=choices, value=value)


def find_weeks(unit, year, high_min, high_max, max_rainy, max_snowy, min_comfy, reliability, rain_in, snow_in):
    if not unit:
        return "Choose a park first.", pd.DataFrame(), None
    comfort = make_comfort(high_min, high_max, max_rainy, max_snowy, min_comfy, reliability, rain_in, snow_in)
    year = int(year)
    status, rows, year_table = REC.weeks_for_park(unit, year, comfort, n=5)
    park = REC.park(unit)
    lines = [f"### {park['park_name']}, {park['state']} ({park['unit_type']}, {park['region']})"]
    info = [f"Weather from station {park['station_name']} ({park['distance_mi']:.0f} mi away)"]
    if isinstance(park.get("cluster_name"), str):
        info.append(f"seasonal type: {park['cluster_name'].split(': ', 1)[-1]}")
    if bool(park.get("limited_history", False)):
        info.append(f"only {int(park['history_years'])} years of visit data, so crowd estimates are rough")
    lines.append("; ".join(info) + ".")
    if status == "match":
        lines.append(f"**Best weeks in {year}**, quietest first. Each met your limits ({limits_text(comfort)}).")
    elif status == "closest":
        lines.append(f"**No week in {year} met your limits** ({limits_text(comfort)}). These came closest; "
                     "try widening the temperature range, allowing more rainy days or lowering the share of years.")
    else:
        lines.append("This park has no week that is open on all 7 days in the data.")
    if not bool(year_table["snow_data"].iloc[0]):
        lines.append("_This station does not record snowfall, so the snow limit is not applied._")
    fig = year_figure(year_table, rows, year, comfort, f"{park['park_name']}: {year}")
    return "\n\n".join(lines), weeks_frame(rows, year, status), fig


def find_parks(region, unit_types, start_value, high_min, high_max, max_rainy, max_snowy, min_comfy, reliability, rain_in, snow_in):
    start = parse_start(start_value)
    if start is None:
        return "Pick a start date.", pd.DataFrame(), pd.DataFrame(), None
    comfort = make_comfort(high_min, high_max, max_rainy, max_snowy, min_comfy, reliability, rain_in, snow_in)
    matches, closest = REC.parks_for_dates(start, comfort, region, unit_types)
    trip = r.window_label(start.year, r.doy_of(start))
    where = region if region and region != ALL_REGIONS else "all regions"
    lines = [f"### Trip: {trip} ({where})"]
    if start.year not in REC.years:
        nearest = REC.years[REC.year_index(start.year)]
        lines.append(f"_Crowd forecasts cover {REC.years[0]}-{REC.years[-1]}; the {nearest} forecast is used._")
    if len(matches):
        lines.append(f"**{len(matches)} park(s) met your limits** ({limits_text(comfort)}), quietest first.")
    else:
        lines.append(f"**No open park met your limits** ({limits_text(comfort)}). The closest ones are listed below.")
    n_closed = len(REC.filter_parks(region, unit_types)) - len(matches) - len(closest)
    if n_closed > 0:
        lines.append(f"{n_closed} park(s) are closed that week or have too little data.")
    fig = map_figure(matches, closest.head(15), trip)
    return "\n\n".join(lines), parks_frame(matches), parks_frame(closest.head(15)), fig


def about_markdown() -> str:
    bt = META.get("backtest", {})
    rows = ["| Strategy | Actual crowds (% of peak) | Weather met | Good weeks |", "|---|---|---|---|"]
    for name, m in bt.items():
        rows.append(f"| {name} | {m['actual crowd (% of peak)']:.0f}% | {m['weather met']:.0%} | {m['good week']:.0%} |")
    table = "\n".join(rows) if bt else "_Backtest results are not available in this build._"
    visit_years = META.get("visit_years", [])
    span = f"{visit_years[0]}-2019 and 2023-{visit_years[-1]}" if visit_years else "the study years"
    return f"""
## How it works

**Crowds.** The National Park Service counts recreation visits per park per month. For each park, the app forecasts the
seasonal pattern of visits for the chosen year from {span} (COVID years 2020-2022 and outlier months left out), with the
model chosen in notebook 07: **{META.get('crowd_model', 'n/a')}**. Monthly forecasts are turned into a smooth daily curve
that keeps every month's total. A trip's crowd level is its average daily level as a percent of the park's busiest week,
so 100% is peak season and 30% means about a third of peak-season crowds. Estimated visitors per day scale each park's
recent annual visits by that curve.

**Weather.** Every park is matched to a NOAA weather station within 25 miles. For a 7-day trip, the app checks every
past year: did the daily high stay in your range on enough days, and were there no more rainy or snowy days than you
allow? The share of past years that met all your limits is the trip's weather score.

**Ranking.** Trips are kept when the park is open all 7 days and the weather score reaches your threshold; they are
then sorted from quietest to busiest. If nothing qualifies, the trips that came closest are shown with the limit they
missed most often.

## Does it work? A backtest

For every park and each test year ({', '.join(str(y) for y in META.get('test_years', []))}), the recommender was run
using only data from before that year, then its 3 weeks were checked against what actually happened that year.
"Good week" = park open, weather within the default limits, and crowds at most 50% of peak.

{table}

## Limits of the data

- Visits are counted per month, so daily crowds are smoothed estimates: weekends and holidays are not modeled.
- A station up to 25 miles away can be warmer or less snowy than a park's high country.
- Forecasts describe a park's usual seasonal pattern, not one-off events, closures or construction. Check
  [nps.gov](https://www.nps.gov) for current conditions before you go.

## Data

- NPS Visitor Use Statistics (monthly recreation visits), CC0 1.0.
- NOAA GHCN-Daily station records, U.S. public domain.
- NPS Data API (park names, coordinates).

Built {META.get('built_utc', 'n/a')} UTC for the CIS 635 Data Mining project.
"""


# ---------------------------------------------------------------- layout

def build_demo() -> gr.Blocks:
    with gr.Blocks(title="Quiet Parks") as demo:
        gr.Markdown("# Quiet Parks\nFind weeks with comfortable weather and fewer visitors at U.S. National Park Service sites.")
        with gr.Row():
            with gr.Column(scale=1, min_width=260):
                gr.Markdown("### Your comfortable weather")
                high_min = gr.Slider(0, 110, value=50, step=1, label="Lowest comfortable daily high (F)")
                high_max = gr.Slider(0, 120, value=70, step=1, label="Highest comfortable daily high (F)")
                max_rainy = gr.Slider(0, 7, value=2, step=1, label="Most rainy days in the 7 days")
                max_snowy = gr.Slider(0, 7, value=0, step=1, label="Most snowy days in the 7 days")
                with gr.Accordion("More settings", open=False):
                    min_comfy = gr.Slider(1, 7, value=5, step=1, label="Days with a comfortable high needed (of 7)")
                    reliability = gr.Slider(10, 100, value=50, step=5, label="Must meet the limits in at least this % of past years")
                    rain_in = gr.Number(value=0.10, precision=2, minimum=0.01, label="Rainy day: precipitation of at least (in)")
                    snow_in = gr.Number(value=1.0, precision=1, minimum=0.1, label="Snowy day: snowfall of at least (in)")
                comfort_inputs = [high_min, high_max, max_rainy, max_snowy, min_comfy, reliability, rain_in, snow_in]

            with gr.Column(scale=3):
                with gr.Tab("Best weeks for a park"):
                    with gr.Row():
                        region1 = gr.Dropdown(REC.regions(), value=DEFAULT_REGION, label="Region")
                        types1 = gr.Dropdown(REC.unit_types(), value=[], multiselect=True, label="Park types (empty = all)")
                    with gr.Row():
                        choices = park_choices(DEFAULT_REGION, [])
                        default_park = "YELL" if any(v == "YELL" for _, v in choices) else (choices[0][1] if choices else None)
                        park = gr.Dropdown(choices, value=default_park, label="Park", scale=3)
                        year = gr.Dropdown(YEARS, value=DEFAULT_YEAR, label="Year", scale=1)
                    go1 = gr.Button("Find the best weeks", variant="primary")
                    summary1 = gr.Markdown()
                    weeks_out = gr.Dataframe(interactive=False, wrap=True, label="Recommended weeks", column_widths=WEEK_WIDTHS)
                    gr.Markdown(COLUMN_HELP)
                    plot1 = gr.Plot(label="The whole year")

                with gr.Tab("Best parks for my dates"):
                    with gr.Row():
                        region2 = gr.Dropdown([ALL_REGIONS] + REC.regions(), value=DEFAULT_REGION, label="Region")
                        types2 = gr.Dropdown(REC.unit_types(), value=[], multiselect=True, label="Park types (empty = all)")
                        start = gr.DateTime(value=DEFAULT_START.isoformat(), include_time=False, type="string",
                                            label="Trip start (the trip lasts 7 days)")
                    go2 = gr.Button("Find the best parks", variant="primary")
                    summary2 = gr.Markdown()
                    parks_out = gr.Dataframe(interactive=False, wrap=True, label="Parks that meet your limits (quietest first)",
                                             column_widths=PARK_WIDTHS)
                    gr.Markdown(COLUMN_HELP)
                    map_out = gr.Plot(label="Map")
                    closest_out = gr.Dataframe(interactive=False, wrap=True, label="Open parks that came closest",
                                               column_widths=PARK_WIDTHS)

                with gr.Tab("How it works"):
                    gr.Markdown(about_markdown())

        region1.change(update_parks, [region1, types1, park], park)
        types1.change(update_parks, [region1, types1, park], park)
        go1.click(find_weeks, [park, year] + comfort_inputs, [summary1, weeks_out, plot1])
        go2.click(find_parks, [region2, types2, start] + comfort_inputs, [summary2, parks_out, closest_out, map_out])
        demo.load(find_weeks, [park, year] + comfort_inputs, [summary1, weeks_out, plot1])
    return demo


demo = build_demo()

if __name__ == "__main__":
    demo.launch(theme=gr.themes.Soft())
