// Park Visit Recommender web page: loads the data files, wires the controls and draws
// the tables and charts. All recommendation rules are in engine.js.
import { Engine, DEFAULT_COMFORT, MIN_YEARS, validated, doyOf, windowLabel, windowDates, dateOf, isoDate } from "./engine.js";

const $ = (id) => document.getElementById(id);
const DATA_DIR = "data/";
const ALL_REGIONS = "All regions";
const COMFORT_IDS = ["trip_days", "high_min_f", "high_max_f", "max_rainy_days", "max_snowy_days", "min_comfy_days",
  "reliability", "rain_day_in", "snow_day_in"];
const DAY_LIMIT_IDS = ["min_comfy_days", "max_rainy_days", "max_snowy_days"];   // capped at the trip length
const DEFAULT_INPUTS = { ...DEFAULT_COMFORT, reliability: 50, rain_day_in: "0.10", snow_day_in: "0.1", trip_days: 7 };
const TODAY = new Date();
let engine = null;
let activeTab = "weeks";

// ------------------------------------------------------------ loading

async function fetchBytes(path) {
  const res = await fetch(DATA_DIR + path);
  if (!res.ok) throw new Error(`${path}: HTTP ${res.status}`);
  let buf = await res.arrayBuffer();
  const head = new Uint8Array(buf, 0, Math.min(2, buf.byteLength));
  if (head[0] === 0x1f && head[1] === 0x8b) {          // gzip (unless the server already unpacked it)
    const stream = new Blob([buf]).stream().pipeThrough(new DecompressionStream("gzip"));
    buf = await new Response(stream).arrayBuffer();
  }
  return buf;
}

async function loadEngine() {
  const res = await fetch(DATA_DIR + "manifest.json");
  if (!res.ok) throw new Error(`manifest.json: HTTP ${res.status}`);
  const manifest = await res.json();
  const names = ["tmax", "prcp", "snow", "crowd", "open"];
  let done = 0;
  const bufs = await Promise.all(names.map(async (name) => {
    const buf = await fetchBytes(manifest.files[name]);
    done += 1;
    $("loading-text").textContent = `Loading data (${done} of ${names.length} files)...`;
    return buf;
  }));
  $("loading-text").textContent = "Preparing crowd curves...";
  await new Promise((resolve) => setTimeout(resolve, 0));
  return new Engine(manifest, {
    tmax: new Uint8Array(bufs[0]), prcp: new Uint16Array(bufs[1]), snow: new Uint8Array(bufs[2]),
    crowd: new Uint16Array(bufs[3]), open: new Uint8Array(bufs[4]),
  });
}

// ------------------------------------------------------------ formatting

const esc = (s) => String(s ?? "").replace(/[&<>"']/g, (ch) => `&#${ch.charCodeAt(0)};`);
const fmtNum = (x, nd = 1) => (Number.isFinite(x) ? x.toFixed(nd) : "n/a");

function fmtVisitors(x) {
  if (!Number.isFinite(x) || x <= 0) return "n/a";
  if (x < 100) return x.toFixed(0);
  const step = 10 ** (Math.floor(Math.log10(x)) - 1);
  return (Math.round(x / step) * step).toLocaleString("en-US");
}

const pct = (x) => `${Math.round(100 * x)}%`;
const missLabel = (m) => ({ "": "-", temperature: "temp" }[m] ?? m);

function readComfort() {
  const v = Object.fromEntries(COMFORT_IDS.map((id) => [id, Number($(id).value)]));
  v.reliability /= 100;
  return validated(v);
}

const daysText = (n) => `${n} day${n === 1 ? "" : "s"}`;
const tripText = (n) => `${n}-day trip`;

function limitsText(c) {
  return `highs of ${c.high_min_f}-${c.high_max_f} F on at least ${c.min_comfy_days} of ${daysText(c.trip_days)}, `
    + `at most ${c.max_rainy_days} rainy day(s) (>= ${c.rain_day_in.toFixed(2)} in) and `
    + `at most ${c.max_snowy_days} snowy day(s) (>= ${c.snow_day_in.toFixed(1)} in), `
    + `in at least ${pct(c.reliability)} of past years`;
}

function table(columns, rows) {
  if (!rows.length) return "";
  const head = columns.map(([label]) => `<th>${esc(label)}</th>`).join("");
  const body = rows.map((r, i) => `<tr>${columns.map(([, f, cls]) => `<td${cls ? ` class="${cls}"` : ""}>${esc(f(r, i))}</td>`).join("")}</tr>`).join("");
  return `<table><thead><tr>${head}</tr></thead><tbody>${body}</tbody></table>`;
}

const snowCell = (r) => (r.snow_data ? fmtNum(r.mean_snowy_days) : "no data");
const yearsCell = (r) => `${pct(r.p_meet)} of ${r.n_years}`;

// ------------------------------------------------------------ question 1

function weekColumns(year, days) {
  return [
    ["#", (r, i) => i + 1, "num"],
    [`Trip (${daysText(days)})`, (r) => windowLabel(year, r.doy, days), "wide"],
    ["Crowds", (r) => `${Math.round(r.crowd_pct)}%`, "num"],
    ["Visitors/day", (r) => fmtVisitors(r.visitors_per_day), "num"],
    ["High (F)", (r) => fmtNum(r.mean_high, 0), "num"],
    ["Rain days", (r) => fmtNum(r.mean_rainy_days), "num"],
    ["Snow days", snowCell, "num"],
  ];
}

function runWeeks() {
  const unit = $("w-park").value;
  if (!unit) { $("w-summary").innerHTML = "<p>Choose a park.</p>"; return; }
  const year = Number($("w-year").value);
  const comfort = readComfort();
  const park = engine.byUnit.get(unit);
  const res = engine.weeksForPark(unit, year, comfort, 5);

  const info = [`Weather from station ${esc(park.station_name)} (${Math.round(park.distance_mi)} mi away)`];
  if (park.cluster_name) info.push(`seasonal type: ${esc(String(park.cluster_name).split(": ").pop())}`);
  if (park.limited_history) info.push(`only ${park.history_years} years of visit data, so crowd estimates are rough`);
  let msg;
  const trip = tripText(comfort.trip_days);
  if (res.status === "match") msg = `<b>Best ${trip}s in ${year}</b>, quietest first. Each met your limits (${limitsText(comfort)}).`;
  else if (res.status === "closest") msg = `<b>No ${trip} in ${year} met your limits</b> (${limitsText(comfort)}). These came closest; try a wider temperature range, more rainy days or a lower share of years.`;
  else msg = `This park has no ${trip} with the park open every day in the data.`;
  const snowNote = res.table.length && !res.table[0].snow_data
    ? "<p class=\"note\">This station does not record snowfall, so the snow limit is not applied.</p>" : "";
  $("w-summary").innerHTML = `<h3>${esc(park.park_name)}, ${esc(park.state)}</h3>`
    + `<p class="sub">${esc(park.unit_type)}, ${esc(park.region)}. ${info.join("; ")}.</p><p>${msg}</p>${snowNote}`;
  $("w-table").innerHTML = table(weekColumns(year, comfort.trip_days), res.rows);
  drawYear(res, year, comfort, park);
}

function drawYear(res, year, comfort, park) {
  if (!window.Plotly) { $("w-chart").innerHTML = "<p class=\"note\">Charts could not be loaded.</p>"; return; }
  const t = res.table;
  const x = t.map((r) => isoDate(dateOf(year, r.doy)));
  const crowd = t.map((r) => (r.open ? r.crowd_pct : null));
  const weather = t.map((r) => (r.open && r.n_years >= MIN_YEARS ? 100 * r.p_meet : null));
  const closed = t.map((r) => (r.open ? null : 100));
  const shapes = [];
  const notes = [
    { text: `Crowd level of a ${tripText(comfort.trip_days)} starting that day (% of the busiest ${daysText(comfort.trip_days)}; gray = closed)`, xref: "paper", yref: "paper", x: 0, y: 1.06, showarrow: false, xanchor: "left", font: { size: 13 } },
    { text: "Share of past years the trip met your weather limits (%)", xref: "paper", yref: "paper", x: 0, y: 0.43, showarrow: false, xanchor: "left", font: { size: 13 } },
  ];
  const picks = res.rows.map((r, k) => {
    const [start, end] = windowDates(year, r.doy, comfort.trip_days);
    return { rank: k + 1, start, stop: new Date(end.getTime() + 86400000) };
  });
  picks.forEach((p) => shapes.push({ type: "rect", xref: "x", yref: "paper", x0: isoDate(p.start), x1: isoDate(p.stop),
    y0: 0, y1: 1, fillcolor: "#2e86c1", opacity: 0.16, line: { width: 0 } }));
  // one rank label per group of nearby trips ("1, 3, 4"), so short trips' labels do not overlap
  const groups = [];
  [...picks].sort((a, b) => a.start - b.start).forEach((p) => {
    const g = groups[groups.length - 1];
    if (g && p.start - g.last < 12 * 86400000) { g.items.push(p); g.last = p.stop; } else groups.push({ items: [p], last: p.stop });
  });
  groups.forEach((g) => {
    const mid = (g.items[0].start.getTime() + g.last.getTime()) / 2;
    notes.push({ text: g.items.map((p) => p.rank).sort((a, b) => a - b).join(", "), xref: "x", yref: "y",
      x: isoDate(new Date(mid)), y: 106, showarrow: false, font: { color: "#1b4f72", size: 13 } });
  });
  shapes.push({ type: "line", xref: "paper", yref: "y2", x0: 0, x1: 1, y0: 100 * comfort.reliability, y1: 100 * comfort.reliability,
    line: { color: "#333", dash: "dash", width: 1 } });
  const data = [
    { x, y: closed, mode: "lines", line: { color: "#cccccc", width: 8 }, hoverinfo: "skip", xaxis: "x", yaxis: "y" },
    { x, y: crowd, mode: "lines", line: { color: "#b03a2e", width: 2 }, name: "crowds", xaxis: "x", yaxis: "y",
      hovertemplate: "%{x|%b %d}: %{y:.0f}% of peak<extra></extra>" },
    { x, y: weather, mode: "lines", fill: "tozeroy", line: { color: "#1e8449", width: 1.5 }, name: "weather", xaxis: "x2", yaxis: "y2",
      hovertemplate: "%{x|%b %d}: met limits in %{y:.0f}% of years<extra></extra>" },
  ];
  const layout = {
    title: { text: `${park.park_name}: ${year}`, x: 0, font: { size: 15 } }, autosize: true, showlegend: false,
    margin: { l: 45, r: 15, t: 70, b: 35 }, plot_bgcolor: "white", hovermode: "x unified",
    xaxis: { anchor: "y", showticklabels: false, gridcolor: "#eee" },
    xaxis2: { anchor: "y2", matches: "x", tickformat: "%b", dtick: "M1", gridcolor: "#eee" },
    yaxis: { domain: [0.5, 1], range: [0, 112], gridcolor: "#eee" },
    yaxis2: { domain: [0, 0.38], range: [0, 102], gridcolor: "#eee" },
    shapes, annotations: notes,
  };
  window.Plotly.react("w-chart", data, layout, { responsive: true, displayModeBar: false });
}

// ------------------------------------------------------------ question 2

function parkColumns(withMiss) {
  const cols = [
    ["#", (r, i) => i + 1, "num"],
    ["Park", (r) => r.park_name, "wide"],
    ["State", (r) => r.state],
    ["Type", (r) => String(r.unit_type).replace("National ", "Natl. "), "nw"],
    ["Crowds", (r) => `${Math.round(r.crowd_pct)}%`, "num"],
    ["Visitors/day", (r) => fmtVisitors(r.visitors_per_day), "num"],
    ["High (F)", (r) => fmtNum(r.mean_high, 0), "num"],
    ["Rain days", (r) => fmtNum(r.mean_rainy_days), "num"],
    ["Snow days", snowCell, "num"],
  ];
  return cols;
}

function runParks() {
  const value = $("p-start").value;
  if (!/^\d{4}-\d{2}-\d{2}$/.test(value)) { $("p-summary").innerHTML = "<p>Pick a start date.</p>"; return; }
  const [y, m, d] = value.split("-").map(Number);
  const comfort = readComfort();
  const region = $("p-region").value;
  const types = checkedTypes("p-types");
  const res = engine.parksForDates(y, m, d, comfort, region, types);
  const trip = windowLabel(y, doyOf(y, m, d), comfort.trip_days);
  const where = region === ALL_REGIONS ? "all regions" : region;
  const parts = [`<h3>Trip: ${esc(trip)} (${esc(where)})</h3>`];
  if (!engine.years.includes(y)) {
    const nearest = engine.years[engine.yearIndex(y)];
    parts.push(`<p class="note">Crowd forecasts cover ${engine.years[0]}-${engine.years[engine.years.length - 1]}; the ${nearest} forecast is used.</p>`);
  }
  parts.push(res.matches.length
    ? `<p><b>${res.matches.length} park(s) met your limits</b> (${limitsText(comfort)}), quietest first.</p>`
    : `<p><b>No open park met your limits</b> (${limitsText(comfort)}). The closest ones are listed below.</p>`);
  const closedCount = res.total - res.matches.length - res.closest.length;
  if (closedCount > 0) parts.push(`<p class="sub">${closedCount} park(s) are closed that week or have too little data.</p>`);
  $("p-summary").innerHTML = parts.join("");
  $("p-table").innerHTML = table(parkColumns(false), res.matches);
  const closest = res.closest.slice(0, 15);
  $("p-closest-title").hidden = closest.length === 0;
  $("p-closest").innerHTML = table(parkColumns(true), closest);
  drawMap(res.matches, closest, trip);
}

function drawMap(matches, closest, title) {
  if (!window.Plotly) { $("p-map").innerHTML = "<p class=\"note\">The map could not be loaded.</p>"; return; }
  const layer = (rows, name, color, size) => ({
    type: "scattergeo", mode: "markers", name, lat: rows.map((r) => r.lat), lon: rows.map((r) => r.lon),
    text: rows.map((r) => `${r.park_name} (${r.state})<br>crowds ${Math.round(r.crowd_pct)}% of peak<br>met limits in ${pct(r.p_meet)} of years`),
    hoverinfo: "text", marker: { size, color, line: { width: 1, color: "white" } },
  });
  const shown = [...closest, ...matches];
  const lats = shown.length ? shown.map((r) => r.lat) : [24, 50];
  const lons = shown.length ? shown.map((r) => r.lon) : [-125, -66];
  const padLat = Math.max(2, 0.15 * (Math.max(...lats) - Math.min(...lats)));
  const padLon = Math.max(3, 0.15 * (Math.max(...lons) - Math.min(...lons)));
  const data = [layer(closest, "came closest", "#e67e22", 9), layer(matches, "meets your limits", "#1e8449", 12)];
  const layout = {
    title: { text: title, x: 0, font: { size: 15 } }, autosize: true, margin: { l: 0, r: 0, t: 60, b: 0 },
    legend: { orientation: "h", x: 1, xanchor: "right", y: 1.0, yanchor: "bottom" },
    geo: {
      projection: { type: "natural earth" }, showland: true, landcolor: "#f7f7f2", showlakes: true, lakecolor: "#dfefff",
      showcountries: true, showsubunits: true, subunitcolor: "#bbbbbb",
      lataxis: { range: [Math.min(...lats) - padLat, Math.max(...lats) + padLat] },
      lonaxis: { range: [Math.min(...lons) - padLon, Math.max(...lons) + padLon] },
    },
  };
  window.Plotly.react("p-map", data, layout, { responsive: true, displayModeBar: false });
}

// ------------------------------------------------------------ about

function renderAbout() {
  const meta = engine.meta || {};
  const bt = meta.backtest || {};
  const rows = Object.entries(bt).map(([name, m]) => `<tr><td>${esc(name)}</td><td class="num">${Math.round(m["actual crowd (% of peak)"])}%</td>`
    + `<td class="num">${pct(m["weather met"])}</td><td class="num">${pct(m["good week"])}</td></tr>`).join("");
  const btTable = rows
    ? `<table><thead><tr><th>Strategy</th><th>Actual crowds (% of peak)</th><th>Weather met</th><th>Good weeks</th></tr></thead><tbody>${rows}</tbody></table>`
    : "<p>Backtest results are not available in this build.</p>";
  const vy = meta.visit_years || [];
  const span = vy.length ? `${vy[0]}-2019 and 2023-${vy[vy.length - 1]}` : "the study years";
  $("about").innerHTML = `
    <h2>How it works</h2>
    <p><b>Crowds.</b> The National Park Service counts recreation visits per park per month. For each park, the app
    forecasts the seasonal pattern of visits for the chosen year from ${span} (COVID years 2020-2022 and outlier months
    left out), with the model chosen in notebook 02: <b>${esc(meta.crowd_model || "n/a")}</b>. Monthly forecasts are
    turned into a smooth daily curve that keeps every month's total. A trip's crowd level is its average daily level as a
    percent of the park's busiest stretch of the same length, so 100% is peak season and 30% means about a third of
    peak-season crowds.
    Estimated visitors per day scale each park's recent annual visits by that curve.</p>
    <p><b>Weather.</b> Every park is matched to a NOAA weather station within 25 miles. For a trip of 1 to 7 days, the
    app checks every past year: did the daily high stay in your range on enough days, and were there no more rainy or
    snowy days than you allow? The share of past years that met all your limits is the trip's weather score.</p>
    <p><b>Ranking.</b> Trips are kept when the park is open every day of the trip and the weather score reaches your
    threshold; they are then sorted from quietest to busiest, without overlapping. If nothing qualifies, the trips
    that came closest are shown instead.</p>
    <h2>Does it work? A backtest</h2>
    <p>For every park and each test year (${(meta.test_years || []).join(", ")}), the recommender was run using only data
    from before that year, then its 3 best 7-day trips were checked against what actually happened that year. "Good week" = park
    open, weather within the default limits, and crowds at most 50% of peak.</p>
    ${btTable}
    <p class="sub">Everything runs in your browser; nothing you enter is sent anywhere. Data built ${esc(meta.built_utc || "")} UTC.</p>`;
}

// ------------------------------------------------------------ controls

function fillSelect(sel, options, value) {
  sel.innerHTML = options.map(([v, label]) => `<option value="${esc(v)}">${esc(label)}</option>`).join("");
  if (value !== undefined && options.some(([v]) => String(v) === String(value))) sel.value = String(value);
}

function fillTypes(containerId, countId, onChange) {
  const box = $(containerId);
  box.innerHTML = engine.unitTypes().map((t) => `<label><input type="checkbox" value="${esc(t)}"> ${esc(t)}</label>`).join("");
  box.addEventListener("change", () => {
    const n = checkedTypes(containerId).length;
    $(countId).textContent = n ? `${n} selected` : "all";
    onChange();
  });
}

function checkedTypes(containerId) {
  return [...$(containerId).querySelectorAll("input:checked")].map((el) => el.value);
}

function updateParkList() {
  const current = $("w-park").value || "YELL";
  const parks = engine.filterParks($("w-region").value, checkedTypes("w-types"));
  fillSelect($("w-park"), parks.map((p) => [p.unit_code, `${p.park_name} (${p.state})`]),
    parks.some((p) => p.unit_code === current) ? current : parks[0]?.unit_code);
}

function capDayLimits() {
  const days = Number($("trip_days").value);
  DAY_LIMIT_IDS.forEach((id) => {
    const el = $(id);
    if (el.dataset.wanted === undefined) el.dataset.wanted = el.value;   // remember the value before any cap
    const wanted = Number(el.dataset.wanted);
    el.max = String(days);
    el.value = String(Math.min(wanted, days));
    const box = $(`${id}-out`);
    if (box) box.max = String(days);
  });
}

function showOutputs() {
  COMFORT_IDS.forEach((id) => {
    const out = $(`${id}-out`);
    if (out) out.value = $(id).value;
  });
}

// A number typed in the box next to a slider is applied on Enter (or when the box loses focus):
// it is rounded to the slider's step, kept within the slider's range, and then handled like a slider move.
function commitTyped(id) {
  const box = $(`${id}-out`);
  const el = $(id);
  const v = Number(box.value);
  if (box.value.trim() === "" || !Number.isFinite(v)) { box.value = el.value; return; }
  const min = Number(el.min), max = Number(el.max), step = Number(el.step) || 1;
  const snapped = min + Math.round((v - min) / step) * step;
  el.value = String(Math.min(max, Math.max(min, snapped)));
  el.dispatchEvent(new Event("input"));
}

function rerun() {
  if (activeTab === "weeks") runWeeks();
  else if (activeTab === "parks") runParks();
}

function selectTab(name) {
  activeTab = name;
  for (const t of ["weeks", "parks", "about"]) {
    $(`tab-${t}`).setAttribute("aria-selected", String(t === name));
    $(`view-${t}`).hidden = t !== name;
  }
  rerun();
  if (window.Plotly) window.dispatchEvent(new Event("resize"));
}

function setup() {
  const regions = engine.regions();
  const defaultRegion = regions.includes("Intermountain") ? "Intermountain" : regions[0];
  fillSelect($("w-region"), regions.map((r) => [r, r]), defaultRegion);
  fillSelect($("p-region"), [[ALL_REGIONS, ALL_REGIONS], ...regions.map((r) => [r, r])], defaultRegion);
  const thisYear = TODAY.getFullYear();
  const years = engine.years.filter((y) => y >= thisYear);
  const yearList = years.length ? years : engine.years;
  fillSelect($("w-year"), yearList.map((y) => [y, y]), yearList.includes(thisYear + 1) ? thisYear + 1 : yearList[0]);
  $("p-start").value = `${yearList.includes(thisYear + 1) ? thisYear + 1 : yearList[0]}-06-05`;
  fillTypes("w-types", "w-types-count", () => { updateParkList(); runWeeks(); });
  fillTypes("p-types", "p-types-count", runParks);
  updateParkList();

  let timer = null;
  const debounced = () => { clearTimeout(timer); timer = setTimeout(rerun, 150); };
  COMFORT_IDS.forEach((id) => $(id).addEventListener("input", () => {
    if (DAY_LIMIT_IDS.includes(id)) $(id).dataset.wanted = $(id).value;
    if (id === "trip_days") capDayLimits();
    showOutputs();
    debounced();
  }));
  COMFORT_IDS.forEach((id) => {
    const box = $(`${id}-out`);
    if (!box || box.tagName !== "INPUT") return;
    box.addEventListener("keydown", (e) => {
      if (e.key === "Enter") { e.preventDefault(); commitTyped(id); }
    });
    box.addEventListener("change", () => commitTyped(id));
  });
  $("reset").addEventListener("click", () => {
    DAY_LIMIT_IDS.forEach((id) => { delete $(id).dataset.wanted; $(id).max = "7"; });
    Object.entries(DEFAULT_INPUTS).forEach(([id, v]) => { $(id).value = v; });
    showOutputs();
    rerun();
  });
  $("w-region").addEventListener("change", () => { updateParkList(); runWeeks(); });
  $("w-park").addEventListener("change", runWeeks);
  $("w-year").addEventListener("change", runWeeks);
  $("w-go").addEventListener("click", runWeeks);
  $("p-region").addEventListener("change", runParks);
  $("p-start").addEventListener("change", runParks);
  $("p-go").addEventListener("click", runParks);
  for (const t of ["weeks", "parks", "about"]) $(`tab-${t}`).addEventListener("click", () => selectTab(t));
  showOutputs();
  renderAbout();
}

async function main() {
  try {
    engine = await loadEngine();
  } catch (err) {
    $("loading").innerHTML = `<p class="error">Could not load the data: ${esc(err.message)}. Please reload the page.</p>`;
    return;
  }
  $("loading").hidden = true;
  $("app").hidden = false;
  setup();
  runWeeks();
}

main();