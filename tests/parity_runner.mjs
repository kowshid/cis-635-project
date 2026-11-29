// Runs the browser engine (site/engine.js) in Node on built site data and
// prints its answers as JSON, for tests/test_site.py to compare with Python.
// Usage: node tests/parity_runner.mjs SITE_DATA_DIR QUERIES_JSON
import { readFileSync } from "node:fs";
import { gunzipSync } from "node:zlib";
import { join } from "node:path";
import { pathToFileURL, fileURLToPath } from "node:url";

const [dataDir, queriesPath] = process.argv.slice(2);
const here = fileURLToPath(new URL(".", import.meta.url));
const { Engine } = await import(pathToFileURL(join(here, "..", "site", "engine.js")).href);

const manifest = JSON.parse(readFileSync(join(dataDir, "manifest.json"), "utf8"));
const load = (name, Type) => {
  const buf = gunzipSync(readFileSync(join(dataDir, `${name}.bin.gz`)));
  return new Type(buf.buffer, buf.byteOffset, buf.byteLength / Type.BYTES_PER_ELEMENT);
};
const engine = new Engine(manifest, {
  tmax: load("tmax", Uint8Array), prcp: load("prcp", Uint16Array), snow: load("snow", Uint8Array),
  crowd: load("crowd", Uint16Array), open: load("open", Uint8Array),
});

const queries = JSON.parse(readFileSync(queriesPath, "utf8"));
const num = (x) => (Number.isFinite(x) ? x : null);
const out = queries.map((q) => {
  if (q.kind === "weeks") {
    const res = engine.weeksForPark(q.unit, q.year, q.comfort, 5);
    return {
      status: res.status,
      rows: res.rows.map((r) => ({ doy: r.doy, crowd_pct: num(r.crowd_pct), p_meet: num(r.p_meet), n_years: r.n_years,
        mean_high: num(r.mean_high), mean_rainy_days: num(r.mean_rainy_days), mean_snowy_days: num(r.mean_snowy_days),
        missed: r.missed, visitors_per_day: num(r.visitors_per_day) })),
      p_meet_all: res.table.map((r) => num(r.p_meet)),
    };
  }
  const res = engine.parksForDates(q.year, q.month, q.day, q.comfort, q.region, q.types);
  return {
    matches: res.matches.map((r) => r.unit_code),
    closest: res.closest.map((r) => r.unit_code),
    missed: res.closest.map((r) => r.missed),
    crowd: res.matches.map((r) => num(r.crowd_pct)),
  };
});
process.stdout.write(JSON.stringify(out));
