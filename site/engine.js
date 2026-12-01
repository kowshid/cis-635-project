// Park Visit Recommender engine: the recommender rules of recommender.py, ported to
// JavaScript so the whole app runs in the visitor's browser (a free static
// Hugging Face Space needs no server).
//
// Every rule follows recommender.py line by line, and tests/test_site.py runs
// both versions on the same data and fails if any recommendation differs.
// See recommender.py for the description of the rules.

export const WINDOW = 7;            // default and longest trip (days)
export const MIN_TRIP_DAYS = 1;
export const N_DAYS = 365;
export const MONTH_DAYS = [31, 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31];
export const MONTH_START = MONTH_DAYS.map((_, i) => MONTH_DAYS.slice(0, i).reduce((a, b) => a + b, 0));
export const MIN_VALID_DAYS = 5;    // a past year's 7-day window counts if >= 5 of its 7 days have data
export const MIN_YEARS = 10;
export const EPS = 1e-6;
const TMAX_OFFSET = 60;
const PRCP_SCALE = 100;
const SNOW_SCALE = 10;
const MISSING_U8 = 255;
const MISSING_U16 = 65535;
const LIMITS = [["fail_temp", "temperature"], ["fail_rain", "rain"], ["fail_snow", "snow"]];
const DAY_NAMES = ["Sun", "Mon", "Tue", "Wed", "Thu", "Fri", "Sat"];
const MONTH_NAMES = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"];

// Days with data a past year's window needs: 5/7 of the trip, rounded up (5 of 7, 3 of 3, 1 of 1).
export function minValidDays(days) {
  return Math.ceil((MIN_VALID_DAYS * days) / WINDOW);
}

// ------------------------------------------------------------ calendar

export function doyOf(year, month, day) {
  if (month === 2 && day === 29) day = 28;
  return MONTH_START[month - 1] + day - 1;
}

export function dateOf(year, doy) {
  doy = ((Math.trunc(doy) % N_DAYS) + N_DAYS) % N_DAYS;
  let m = 0;
  while (m < 11 && doy >= MONTH_START[m + 1]) m += 1;
  return new Date(Date.UTC(year, m, doy - MONTH_START[m] + 1));
}

export function windowDates(year, doy, days = WINDOW) {
  const start = dateOf(year, doy);
  return [start, new Date(start.getTime() + (days - 1) * 86400000)];
}

const pad2 = (x) => String(x).padStart(2, "0");
const shortDate = (d) => `${DAY_NAMES[d.getUTCDay()]} ${MONTH_NAMES[d.getUTCMonth()]} ${pad2(d.getUTCDate())}`;

export function windowLabel(year, doy, days = WINDOW) {
  const [start, end] = windowDates(year, doy, days);
  if (days === 1) return `${shortDate(start)}, ${start.getUTCFullYear()}`;
  return `${shortDate(start)} - ${shortDate(end)}, ${end.getUTCFullYear()}`;
}

export function isoDate(d) {
  return `${d.getUTCFullYear()}-${pad2(d.getUTCMonth() + 1)}-${pad2(d.getUTCDate())}`;
}

// ------------------------------------------------------------ data decoding

export function float16ToFloat32(bits) {
  const out = new Float32Array(bits.length);
  for (let i = 0; i < bits.length; i += 1) {
    const h = bits[i];
    const sign = h & 0x8000 ? -1 : 1;
    const e = (h >> 10) & 0x1f;
    const f = h & 0x3ff;
    if (e === 0) out[i] = sign * 2 ** -14 * (f / 1024);
    else if (e === 31) out[i] = f ? NaN : sign * Infinity;
    else out[i] = sign * 2 ** (e - 15) * (1 + f / 1024);
  }
  return out;
}

function decodeWeather(t, p, s) {
  const tmax = new Float32Array(t.length);
  const prcp = new Float32Array(p.length);
  const snow = new Float32Array(s.length);
  for (let i = 0; i < t.length; i += 1) {
    tmax[i] = t[i] === MISSING_U8 ? NaN : t[i] - TMAX_OFFSET;
    prcp[i] = p[i] === MISSING_U16 ? NaN : Math.fround(p[i] / PRCP_SCALE);
    snow[i] = s[i] === MISSING_U8 ? NaN : Math.fround(s[i] / SNOW_SCALE);
  }
  return { tmax, prcp, snow };
}

// ------------------------------------------------------------ comfort

export const DEFAULT_COMFORT = {
  high_min_f: 50, high_max_f: 70, min_comfy_days: 5, max_rainy_days: 2, max_snowy_days: 0,
  rain_day_in: 0.1, snow_day_in: 0.1, reliability: 0.5, trip_days: WINDOW,
};

const clip = (x, lo, hi) => Math.min(Math.max(x, lo), hi);

export function validated(c) {
  const lo = Math.min(Number(c.high_min_f), Number(c.high_max_f));
  const hi = Math.max(Number(c.high_min_f), Number(c.high_max_f));
  const days = Math.trunc(clip(Number(c.trip_days ?? WINDOW), MIN_TRIP_DAYS, WINDOW));
  return {
    high_min_f: lo, high_max_f: hi, trip_days: days,
    min_comfy_days: Math.trunc(clip(Number(c.min_comfy_days), 0, days)),
    max_rainy_days: Math.trunc(clip(Number(c.max_rainy_days), 0, days)),
    max_snowy_days: Math.trunc(clip(Number(c.max_snowy_days), 0, days)),
    rain_day_in: Math.max(Number(c.rain_day_in), 0.01),
    snow_day_in: Math.max(Number(c.snow_day_in), 0.1),
    reliability: clip(Number(c.reliability), 0, 1),
  };
}

// ------------------------------------------------------------ crowds

export function windowCrowd(curve, openDay, days = WINDOW) {
  const n = N_DAYS;
  const c = new Float64Array(n + days);
  const o = new Int32Array(n + days);
  for (let i = 0; i < n + days - 1; i += 1) {
    c[i + 1] = c[i] + curve[i % n];
    o[i + 1] = o[i] + (openDay[i % n] ? 1 : 0);
  }
  const mean = new Float64Array(n);
  const openWin = new Uint8Array(n);
  let peak = -Infinity;
  for (let d = 0; d < n; d += 1) {
    mean[d] = (c[d + days] - c[d]) / days;
    openWin[d] = o[d + days] - o[d] === days ? 1 : 0;
    if (openWin[d] && mean[d] > peak) peak = mean[d];
  }
  if (peak === -Infinity) peak = NaN;
  const pct = new Float32Array(n);
  for (let d = 0; d < n; d += 1) pct[d] = Math.fround((100 * mean[d]) / peak);
  return { pct, openWin, mean };
}

// ------------------------------------------------------------ ranking

export function circularGap(a, b) {
  const d = Math.abs(a - b) % N_DAYS;
  return Math.min(d, N_DAYS - d);
}

export function pickNonOverlapping(doys, n, gap = WINDOW) {
  const chosen = [];
  for (const d of doys) {
    if (chosen.every((c) => circularGap(d, c) >= gap)) {
      chosen.push(d);
      if (chosen.length === n) break;
    }
  }
  return chosen;
}

export function missedLimit(row) {
  let best = "";
  let bestShare = 0;
  for (const [key, name] of LIMITS) {
    const v = row[key];
    if (Number.isFinite(v) && v > bestShare) {
      best = name;
      bestShare = v;
    }
  }
  return best;
}

function isEligible(row) {
  return row.open && row.n_years >= MIN_YEARS && Number.isFinite(row.crowd_pct);
}

function byKeys(keys) {
  // keys: [[field, +1 ascending | -1 descending], ...]; Array.sort is stable
  return (a, b) => {
    for (const [k, dir] of keys) {
      if (a[k] < b[k]) return -dir;
      if (a[k] > b[k]) return dir;
    }
    return 0;
  };
}

export function weekTable(crowdPct, openWin, stats) {
  return stats.doy.map((doy, i) => ({
    doy,
    n_years: stats.n_years[i], p_meet: stats.p_meet[i],
    fail_temp: stats.fail_temp[i], fail_rain: stats.fail_rain[i], fail_snow: stats.fail_snow[i],
    mean_high: stats.mean_high[i], mean_rainy_days: stats.mean_rainy_days[i], mean_snowy_days: stats.mean_snowy_days[i],
    crowd_pct: crowdPct[doy], open: Boolean(openWin[doy]), snow_data: stats.snow_data,
  }));
}

export function bestWeeks(crowdPct, openWin, stats, comfort, n = 5) {
  const c = validated(comfort);
  const table = weekTable(crowdPct, openWin, stats);
  const eligible = table.filter(isEligible);
  const passing = eligible.filter((r) => r.p_meet >= c.reliability - EPS);
  let status;
  let cand;
  if (passing.length) {
    status = "match";
    cand = passing.sort(byKeys([["crowd_pct", 1], ["p_meet", -1], ["doy", 1]]));
  } else if (eligible.length) {
    status = "closest";
    cand = eligible.sort(byKeys([["p_meet", -1], ["crowd_pct", 1], ["doy", 1]]));
  } else {
    return { status: "none", rows: [], table };
  }
  const byDoy = new Map(cand.map((r) => [r.doy, r]));
  const rows = pickNonOverlapping(cand.map((r) => r.doy), n, c.trip_days).map((d) => ({ ...byDoy.get(d), missed: missedLimit(byDoy.get(d)) }));
  return { status, rows, table };
}

// ------------------------------------------------------------ engine

export class Engine {
  // manifest: parsed manifest.json (written by scripts/build_site.py)
  // bins: { tmax: Uint8Array, prcp: Uint16Array, snow: Uint8Array, crowd: Uint16Array (float16 bits), open: Uint8Array }
  constructor(manifest, bins) {
    this.manifest = manifest;
    this.meta = manifest.meta;
    this.parks = manifest.parks;
    this.byUnit = new Map(this.parks.map((p) => [p.unit_code, p]));
    this.years = manifest.forecast_years;
    const w = manifest.weather;
    this.firstYear = w.years[0];
    this.nWeatherYears = w.years.length;
    this.startYears = w.start_years;
    this.hasSnow = w.has_snow;
    this.stationLength = this.nWeatherYears * N_DAYS;
    Object.assign(this, decodeWeather(bins.tmax, bins.prcp, bins.snow));

    this.crowd = float16ToFloat32(bins.crowd);
    this.open = bins.open;
    this.cache = new Map();
  }

  // Crowd windows { pct, openWin, mean } of park row i, forecast year index j, trips of `days` days (cached)
  windows(i, j, days = WINDOW) {
    const key = `${i}:${j}:${days}`;
    if (!this.cache.has(key)) {
      const off = (i * this.years.length + j) * N_DAYS;
      const curve = this.crowd.subarray(off, off + N_DAYS);
      const res = windowCrowd(curve, this.open.subarray(i * N_DAYS, (i + 1) * N_DAYS), days);
      res.curveMean = curve.reduce((a, b) => a + b, 0) / N_DAYS;
      this.cache.set(key, res);
    }
    return this.cache.get(key);
  }

  yearIndex(year) {
    return clip(Math.trunc(year) - this.years[0], 0, this.years.length - 1);
  }

  regions() {
    return [...new Set(this.parks.map((p) => p.region))].sort();
  }

  unitTypes() {
    return [...new Set(this.parks.map((p) => p.unit_type))].sort();
  }

  filterParks(region, unitTypes) {
    return this.parks.filter((p) => (!region || region === "All regions" || p.region === region)
      && (!unitTypes || !unitTypes.length || unitTypes.includes(p.unit_type)));
  }

  visitorsPerDay(park, year, doy, days = WINDOW) {
    const w = this.windows(park.crowd_index, this.yearIndex(year), days);
    return (park.daily_visits * w.mean[doy]) / w.curveMean;
  }

  windowStats(stationIndex, comfort, startYears = null, doys = null) {
    const c = validated(comfort);
    const W = c.trip_days;
    const need = minValidDays(W);
    const first = this.firstYear;
    const last = first + this.nWeatherYears - 1;
    const years = (startYears || this.startYears).filter((y) => y >= first && y <= last);
    const days = doys || Array.from({ length: N_DAYS }, (_, d) => d);
    const L = this.stationLength;
    const base = stationIndex * L;
    const hasSnow = Boolean(this.hasSnow[stationIndex]);

    const cvt = new Float64Array(L + 1); const cvp = new Float64Array(L + 1); const cvs = new Float64Array(L + 1);
    const cct = new Float64Array(L + 1); const ccp = new Float64Array(L + 1); const ccs = new Float64Array(L + 1);
    const cht = new Float64Array(L + 1);
    for (let k = 0; k < L; k += 1) {
      const t = this.tmax[base + k]; const p = this.prcp[base + k]; const s = this.snow[base + k];
      const vt = !Number.isNaN(t); const vp = !Number.isNaN(p); const vs = !Number.isNaN(s);
      cvt[k + 1] = cvt[k] + (vt ? 1 : 0);
      cvp[k + 1] = cvp[k] + (vp ? 1 : 0);
      cvs[k + 1] = cvs[k] + (vs ? 1 : 0);
      cct[k + 1] = cct[k] + (vt && t >= c.high_min_f - EPS && t <= c.high_max_f + EPS ? 1 : 0);
      ccp[k + 1] = ccp[k] + (vp && p >= c.rain_day_in - EPS ? 1 : 0);
      ccs[k + 1] = ccs[k] + (vs && s >= c.snow_day_in - EPS ? 1 : 0);
      cht[k + 1] = cht[k] + (vt ? t : 0);
    }

    const m = days.length;
    const out = {
      doy: days, n_years: new Array(m).fill(0), p_meet: [], fail_temp: [], fail_rain: [], fail_snow: [],
      mean_high: [], mean_rainy_days: [], mean_snowy_days: [], snow_data: hasSnow,
    };
    const nPass = new Array(m).fill(0); const fT = new Array(m).fill(0); const fR = new Array(m).fill(0);
    const fS = new Array(m).fill(0); const sHigh = new Array(m).fill(0); const sRain = new Array(m).fill(0);
    const sSnow = new Array(m).fill(0); const nSnow = new Array(m).fill(0);
    for (const y of years) {
      const row = (y - first) * N_DAYS;
      for (let i = 0; i < m; i += 1) {
        let idx = row + days[i];
        const inside = idx + W <= L;
        if (!inside) idx = 0;
        const e = idx + W;
        const nt = cvt[e] - cvt[idx]; const np = cvp[e] - cvp[idx]; const ns = cvs[e] - cvs[idx];
        const comfyDays = (W * (cct[e] - cct[idx])) / nt;
        const rainyDays = (W * (ccp[e] - ccp[idx])) / np;
        const snowyDays = (W * (ccs[e] - ccs[idx])) / ns;
        const high = (cht[e] - cht[idx]) / nt;
        const counted = inside && nt >= need && np >= need;
        if (!counted) continue;
        const snowKnown = ns >= need && hasSnow;
        const passT = comfyDays >= c.min_comfy_days - EPS;
        const passR = rainyDays <= c.max_rainy_days + EPS;
        const passS = !snowKnown || snowyDays <= c.max_snowy_days + EPS;
        out.n_years[i] += 1;
        if (passT && passR && passS) nPass[i] += 1;
        if (!passT) fT[i] += 1;
        if (!passR) fR[i] += 1;
        if (!passS) fS[i] += 1;
        sHigh[i] += high;
        sRain[i] += rainyDays;
        if (snowKnown) { sSnow[i] += snowyDays; nSnow[i] += 1; }
      }
    }
    for (let i = 0; i < m; i += 1) {
      const n = out.n_years[i];
      out.p_meet.push(n > 0 ? nPass[i] / n : NaN);
      out.fail_temp.push(n > 0 ? fT[i] / n : NaN);
      out.fail_rain.push(n > 0 ? fR[i] / n : NaN);
      out.fail_snow.push(n > 0 ? fS[i] / n : NaN);
      out.mean_high.push(n > 0 ? sHigh[i] / n : NaN);
      out.mean_rainy_days.push(n > 0 ? sRain[i] / n : NaN);
      out.mean_snowy_days.push(nSnow[i] > 0 ? sSnow[i] / nSnow[i] : NaN);
    }
    return out;
  }

  // question 1: best trips for one park in one year
  weeksForPark(unitCode, year, comfort, n = 5) {
    const days = validated(comfort).trip_days;
    const park = this.byUnit.get(unitCode);
    const w = this.windows(park.crowd_index, this.yearIndex(year), days);
    const stats = this.windowStats(park.station_index, comfort);
    const res = bestWeeks(w.pct, w.openWin, stats, comfort, n);
    res.rows.forEach((r) => { r.visitors_per_day = this.visitorsPerDay(park, year, r.doy, days); });
    return res;
  }

  // question 2: best parks for one trip starting on year-month-day
  parksForDates(year, month, day, comfort, region = null, unitTypes = null) {
    const c = validated(comfort);
    const doy = doyOf(year, month, day);
    const j = this.yearIndex(year);
    const rows = this.filterParks(region, unitTypes).map((park) => {
      const s = this.windowStats(park.station_index, comfort, null, [doy]);
      const w = this.windows(park.crowd_index, j, c.trip_days);
      return {
        unit_code: park.unit_code, park_name: park.park_name, state: park.state, unit_type: park.unit_type,
        region: park.region, lat: park.lat, lon: park.lon,
        n_years: s.n_years[0], p_meet: s.p_meet[0], fail_temp: s.fail_temp[0], fail_rain: s.fail_rain[0],
        fail_snow: s.fail_snow[0], mean_high: s.mean_high[0], mean_rainy_days: s.mean_rainy_days[0],
        mean_snowy_days: s.mean_snowy_days[0], snow_data: s.snow_data,
        crowd_pct: w.pct[doy], open: Boolean(w.openWin[doy]),
        visitors_per_day: this.visitorsPerDay(park, year, doy, c.trip_days),
      };
    });
    const eligible = rows.filter(isEligible);
    const matches = eligible.filter((r) => r.p_meet >= c.reliability - EPS)
      .sort(byKeys([["crowd_pct", 1], ["p_meet", -1]]));
    const closest = eligible.filter((r) => !(r.p_meet >= c.reliability - EPS))
      .sort(byKeys([["p_meet", -1], ["crowd_pct", 1]]))
      .map((r) => ({ ...r, missed: missedLimit(r) }));
    return { matches, closest, total: rows.length };
  }
}
