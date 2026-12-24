import test from "node:test";
import assert from "node:assert/strict";
import { createRequire } from "node:module";
import { readFile } from "node:fs/promises";
import { createServer } from "node:http";
import { once } from "node:events";
const require = createRequire(import.meta.url);
const {
  TRAJECTORY_SCHEMA, LIMITS, losslessJson, exactJson, parseTrajectories,
  seriesFor, observationStatus, measureDescription, exactTickIndex, chartModel, nearestPoint, createLocalLoader,
} = require("../public/trajectories.js");

// These are exact JSON numeric tokens. Two distinct seeds deliberately
// collapse if their identities are first converted to JavaScript Number.
const A = 9007199254740992n;
const B = 9007199254740993n;
const C = 18446744073709551615n;
const DIGEST = "a".repeat(64);
const definitions = {
  population: { basis: "complete: committed live population", units: "organisms" },
  trail_energy: { basis: "complete: committed trail-carrier energy holdings; undefined when unavailable", units: "ecological energy" },
  field_gini: { basis: "sampled: field energy density averaged over recorded render-epoch texel blocks", units: "dimensionless" },
  region_live: { basis: "complete: committed raw state in the declared periodic disk; field cells selected by their centres", units: "organisms" },
};
const cumulativeBasis = "complete: cumulative sum of recorded contiguous metric-window totals from tick 0 through the observed tick";
const cumulativeUnits = {
  cumulative_births: "births",
  cumulative_deaths: "deaths",
  cumulative_attempted_births: "viable birth attempts",
  cumulative_refused_births: "capacity-refused births",
  cumulative_emission_paid: "ecological energy",
  cumulative_uptake_granted: "ecological energy",
  cumulative_injected: "ecological energy",
  cumulative_removed: "ecological energy",
  cumulative_dissipated: "ecological energy",
};
for (const [name, units] of Object.entries(cumulativeUnits)) definitions[name] = { basis: cumulativeBasis, units };

function encode(value) {
  if (typeof value === "bigint") return String(value);
  if (value === null || typeof value !== "object") return JSON.stringify(value);
  if (Array.isArray(value)) return "[" + value.map(encode).join(",") + "]";
  return "{" + Object.entries(value).map(([key, item]) => JSON.stringify(key) + ":" + encode(item)).join(",") + "}";
}

function stream(records) { return records.map(encode).join("\n") + "\n"; }
function kind(records, record) { return records.filter(row => row.record === record); }
function firstPoint(records) { return kind(records, "point")[0]; }

function fixture(measures = ["population", "trail_energy"], perSeed = false) {
  const start = {
    schema: TRAJECTORY_SCHEMA, record: "start", experiment: DIGEST, name: "Local recovery",
    control: "baseline", ticks: 7n, metrics_every: 2n,
    seeds: { discovery: [A, B, C], held_out: [7n] },
    conditions: [
      { name: "baseline", ablation: null, set: {} },
      { name: "treated", ablation: null, set: { "world.side": "16.0" },
        interventions: [{ kind: "shift-source", tick: 3n, source: 0n, displacement: [-2, 1] }] },
      { name: "not-yet-run", ablation: null, set: {} },
    ],
    measures, definitions: measures.map(name => ({ name, ...definitions[name] })),
    alignment: "union of recorded committed ticks; exact seed pairs; no interpolation",
    history: "all validated historical observations, regardless of final run status",
    ...(perSeed ? { per_seed: true } : {}),
  };
  if (measures.some(name => name.startsWith("region_"))) start.measurement_region = { center: [2, 3], radius: 4 };
  const sources = [
    { condition: "baseline", split: "discovery", seed: A, ticks: [2n, 4n, 6n, 7n] },
    { condition: "baseline", split: "discovery", seed: B, ticks: [2n, 4n, 6n, 7n] },
    { condition: "treated", split: "discovery", seed: A, ticks: [2n, 4n, 5n], status: "capacity-paused" },
    { condition: "treated", split: "discovery", seed: B, ticks: [2n, 4n, 6n, 7n] },
    { condition: "baseline", split: "held-out", seed: 7n, ticks: [2n, 7n] },
    { condition: "treated", split: "held-out", seed: 7n, ticks: [2n, 7n], status: "error" },
  ];
  const sampled = measures.includes("field_gini");
  const runs = sources.map((source, ordinal) => ({
    schema: TRAJECTORY_SCHEMA, record: "run", ordinal: BigInt(ordinal),
    condition: source.condition, split: source.split, seed: source.seed,
    status: source.status || "reached", final_tick: source.status === "error" ? 0n : source.ticks.at(-1),
    digest: source.status === "error" ? null : DIGEST, config_hash: DIGEST, records_sha256: DIGEST,
    samples: BigInt(source.ticks.length), first_tick: source.ticks[0], last_tick: source.ticks.at(-1),
    ...(sampled ? { first_epoch: 10n, last_epoch: 10n + 2n * BigInt(source.ticks.length - 1) } : {}),
  }));
  const value = (source, tick, measure) => {
    if (measure.startsWith("cumulative_")) {
      if (measure === "cumulative_removed" || measure === "cumulative_refused_births") return 0;
      // Every seed's total grows; losing the high-total A seed from the
      // paired cohort still makes the aggregate mean decrease.
      return (source.seed === A ? 100 : 0) + Number(tick) * (source.condition === "baseline" ? 1 : 2);
    }
    if (measure === "trail_energy") {
      if (tick === 4n || (source.seed === A && tick === 2n) || tick === 6n) return null;
      return 0;
    }
    if (measure === "field_gini") return source.condition === "baseline" ? -5e-16 : -2e-16;
    return source.condition === "baseline" ? 10 : tick === 7n ? 0 : 8;
  };
  const points = [];
  for (const split of ["discovery", "held-out"]) {
    const seeds = start.seeds[split === "held-out" ? "held_out" : split];
    const ticks = [...new Set(sources.filter(source => source.split === split).flatMap(source => source.ticks))].sort((a, b) => a < b ? -1 : 1);
    for (const tick of ticks) {
      for (const measure of measures) {
        const point = {
          schema: TRAJECTORY_SCHEMA, record: "point", condition: "treated", control: "baseline", split, tick, measure,
          basis: definitions[measure].basis, n: 0n, control_mean: null, condition_mean: null,
          delta_mean: null, delta_min: null, delta_max: null,
          paired_seeds: [], unpaired_seeds: [], undefined_seeds: [],
          ...(perSeed ? { seed_values: [] } : {}),
        };
        const controls = [], treatments = [], deltas = [];
        for (const seed of seeds) {
          const control = sources.find(source => source.condition === "baseline" && source.split === split && source.seed === seed && source.ticks.includes(tick));
          const treatment = sources.find(source => source.condition === "treated" && source.split === split && source.seed === seed && source.ticks.includes(tick));
          const a = control ? value(control, tick, measure) : null;
          const b = treatment ? value(treatment, tick, measure) : null;
          if (perSeed) point.seed_values.push({ seed, control: a, condition: b,
            control_observed: Boolean(control), condition_observed: Boolean(treatment),
            delta: a !== null && b !== null ? b - a : null });
          if (!control || !treatment) { point.unpaired_seeds.push(seed); continue; }
          if (a === null || b === null) { point.undefined_seeds.push(seed); continue; }
          point.paired_seeds.push(seed);
          controls.push(a); treatments.push(b); deltas.push(b - a);
        }
        point.n = BigInt(controls.length);
        if (controls.length) {
          const mean = values => values.reduce((sum, value) => sum + value, 0) / values.length;
          Object.assign(point, {
            control_mean: mean(controls), condition_mean: mean(treatments), delta_mean: mean(deltas),
            delta_min: Math.min(...deltas), delta_max: Math.max(...deltas),
          });
        }
        points.push(point);
      }
    }
  }
  return [start, ...runs, ...points, { schema: TRAJECTORY_SCHEMA, record: "end", comparisons: 2n, points: BigInt(points.length) }];
}

test("lossless JSON retains adjacent large u64 identities and ordinary strings", () => {
  const value = losslessJson('{"seeds":[9007199254740992,9007199254740993,18446744073709551615],"text":"seed 9007199254740993 \\"quoted\\"","zero":-0,"real":-2.5e-3}');
  assert.deepEqual(value.seeds, [A, B, C]);
  assert.equal(Number(A), Number(B));
  assert.equal(value.text, 'seed 9007199254740993 "quoted"');
  assert.equal(Object.is(value.zero, -0), true);
  assert.equal(value.real, -0.0025);
  assert.match(exactJson(value), /18446744073709551615/);
});

test("lossless JSON refuses duplicate keys, invalid syntax, excessive nesting and nonfinite values", () => {
  for (const input of ['{"x":1,"x":2}', "[1,]", '{"x":}', "01", "1e400", '"bad\ntext"', '{"a":1}true', "[[".repeat(20) + "0" + "]]".repeat(20)]) {
    assert.throws(() => losslessJson(input));
  }
  assert.equal(Object.getPrototypeOf(losslessJson('{"__proto__":{"x":1}}')), null);
});

test("imports exact seeds, both splits, controls and intervention protocols", () => {
  const report = parseTrajectories(stream(fixture()));
  assert.deepEqual(report.header.seeds.discovery, [String(A), String(B), String(C)]);
  assert.equal(report.groups.length, 2);
  assert.equal(report.pointCount, 14);
  assert.equal(report.runs.length, 6);
  assert.equal(report.header.conditions[1].interventions[0].tick, 3n);
  assert.equal(seriesFor(report, "treated", "discovery", "population")[0].n, 2);
  assert.deepEqual(seriesFor(report, "treated", "held-out", "population").map(point => point.tick), [2n, 7n]);
  assert.deepEqual(seriesFor(report, "not-yet-run", "discovery", "population"), []);
});

test("keeps missing, undefined and zero distinct at exact observed ticks", () => {
  const report = parseTrajectories(stream(fixture()));
  const population = seriesFor(report, "treated", "discovery", "population");
  assert.deepEqual(population.map(point => point.tick), [2n, 4n, 5n, 6n, 7n]);
  assert.deepEqual(population[2].unpaired_seeds, [String(A), String(B), String(C)]);
  assert.equal(population[2].condition_mean, null);
  assert.equal(population[4].condition_mean, 0);
  assert.equal(population[4].delta_mean, -10);
  const trails = seriesFor(report, "treated", "discovery", "trail_energy");
  assert.deepEqual(trails[0].undefined_seeds, [String(A)]);
  assert.deepEqual(trails[0].paired_seeds, [String(B)]);
  assert.equal(trails[0].delta_mean, 0);
  assert.equal(trails[1].n, 0);
  assert.equal(trails[1].delta_mean, null);
});

test("individual seed histories preserve exact identities, one-sided observations and changing aggregate membership", () => {
  const report = parseTrajectories(stream(fixture(["population", "trail_energy"], true)));
  assert.equal(report.header.per_seed, true);
  assert.equal(report.seedValueCount, 34);
  const aggregate = seriesFor(report, "treated", "discovery", "population");
  const individual = seriesFor(report, "treated", "discovery", "population", String(A));
  assert.deepEqual(individual.map(point => point.tick), [2n, 4n, 5n, 6n, 7n]);
  assert.deepEqual(individual.map(point => [point.control_mean, point.condition_mean, point.delta_mean]), [
    [10, 8, -2], [10, 8, -2], [null, 8, null], [10, null, null], [10, null, null],
  ]);
  assert.equal(aggregate.at(-1).condition_mean, 0);
  assert.equal(individual.at(-1).condition_mean, null);
  assert.deepEqual({ ...individual[2].seed_value }, { seed: String(A), control: null, condition: 8,
    control_observed: false, condition_observed: true, delta: null });
  const adjacent = seriesFor(report, "treated", "discovery", "population", String(B));
  assert.equal(adjacent[3].condition_mean, 8);
  assert.equal(adjacent.at(-1).condition_mean, 0);
  const absent = seriesFor(report, "treated", "discovery", "population", String(C));
  assert.ok(absent.every(point => !point.seed_value.control_observed && !point.seed_value.condition_observed));
  assert.ok(absent.every(point => point.control_mean === null && point.condition_mean === null));
  assert.throws(() => seriesFor(report, "treated", "held-out", "population", String(A)), /outside this split/);
  assert.deepEqual(seriesFor(report, "not-yet-run", "discovery", "population", String(A)), []);
});

test("individual charts retain one-sided values and distinguish undefined measurements from missing observations", () => {
  const report = parseTrajectories(stream(fixture(["population", "trail_energy"], true)));
  const points = seriesFor(report, "treated", "discovery", "population", String(A));
  const model = chartModel(points);
  assert.equal(model.points[2].control, null);
  assert.equal(model.points[2].condition, 1);
  assert.equal(model.points[2].delta, null);
  assert.equal(model.points[3].control, 0);
  assert.equal(model.points[3].condition, null);
  const trail = seriesFor(report, "treated", "discovery", "trail_energy", String(A));
  assert.deepEqual({ ...trail[0].seed_value }, { seed: String(A), control: null, condition: null,
    control_observed: true, condition_observed: true, delta: null });
  assert.deepEqual({ ...trail[2].seed_value }, { seed: String(A), control: null, condition: 0,
    control_observed: false, condition_observed: true, delta: null });
  assert.equal(chartModel(trail).points[2].condition, 0.5);
  assert.equal(observationStatus(null, true), "Observed; value undefined");
  assert.equal(observationStatus(null, false), "No observation at this tick");
  assert.equal(observationStatus(0, true), "Observed; value defined");
});

test("aggregate-only exports remain available without inventing individual seed values", () => {
  const records = fixture();
  const report = parseTrajectories(stream(records));
  assert.equal(Object.hasOwn(report.header, "per_seed"), false);
  assert.equal(report.seedValueCount, 0);
  assert.equal(seriesFor(report, "treated", "discovery", "population")[0].n, 2);
  assert.throws(() => seriesFor(report, "treated", "discovery", "population", String(A)), /no individual seed values/);
  firstPoint(records).seed_values = [];
  assert.throws(() => parseTrajectories(stream(records)), /export declaration/);
  const partial = fixture(["population"], true);
  delete firstPoint(partial).seed_values;
  assert.throws(() => parseTrajectories(stream(partial)), /Per-seed values/);
});

test("individual rows refuse malformed identities, flags, missing values and contradictory seed coverage", () => {
  const changes = [
    point => { point.seed_values.pop(); },
    point => { point.seed_values.reverse(); },
    point => { point.seed_values[0].seed = B; },
    point => { point.seed_values[0].control_observed = 1; },
    point => { point.seed_values[0].condition_observed = false; },
    point => { delete point.seed_values[0].control; },
    point => { point.seed_values[0].delta = null; },
    point => { point.seed_values[0].delta = 3; },
    point => { point.seed_values[2].delta = 0; },
    point => { point.seed_values[2].control_observed = true; },
    point => { point.seed_values[0].control = null; point.seed_values[0].delta = null; },
  ];
  for (const change of changes) {
    const records = fixture(["population"], true);
    change(firstPoint(records));
    assert.throws(() => parseTrajectories(stream(records)));
  }
  const flag = fixture(["population"], true);
  flag[0].per_seed = "true";
  assert.throws(() => parseTrajectories(stream(flag)), /per_seed must be/);
});

test("individual observations must reproduce aggregates and the exact recorded history count", () => {
  for (const key of ["control_mean", "condition_mean", "delta_mean", "delta_min", "delta_max"]) {
    const records = fixture(["population"], true);
    const point = firstPoint(records);
    point.seed_values[1].condition = 9;
    point.seed_values[1].delta = -1;
    point.condition_mean = 8.5;
    point.delta_mean = -1.5;
    point.delta_max = -1;
    point[key] += 0.25;
    assert.throws(() => parseTrajectories(stream(records)), /Per-seed/);
  }
  const count = fixture(["population"], true);
  const run = kind(count, "run").find(run => run.condition === "baseline" && run.seed === A);
  run.samples = 3n;
  assert.throws(() => parseTrajectories(stream(count)), /Per-seed observations disagree with the run sample count/);
  const missingEndpoint = fixture(["population"], true);
  for (const point of kind(missingEndpoint, "point")) if (point.tick === 2n) point.tick = 3n;
  assert.throws(() => parseTrajectories(stream(missingEndpoint)), /omits a run's first or last observed tick/);
  const observations = fixture(["population", "trail_energy"], true);
  const later = kind(observations, "point").find(point => point.tick === 5n && point.measure === "trail_energy");
  Object.assign(later.seed_values[0], { condition_observed: false, condition: null });
  // Tick 5 is the treatment's last observed tick, so this contradicts its
  // endpoint before it could hide the side that owns an unpaired sample.
  assert.throws(() => parseTrajectories(stream(observations)), /recorded endpoint/);
  const inconsistentMeasures = fixture(["population", "trail_energy"], true);
  const interior = kind(inconsistentMeasures, "point").find(point => point.tick === 5n && point.measure === "trail_energy");
  Object.assign(interior.seed_values[1], { control_observed: true, control: 0 });
  // B is unpaired either way and tick 5 is interior to both of B's histories.
  // Presence of its control observation still cannot depend on the measure.
  assert.throws(() => parseTrajectories(stream(inconsistentMeasures)), /flags change between measures/);
});

test("individual differences preserve native separate mean accumulation", () => {
  const records = fixture(["population"], true);
  const point = firstPoint(records);
  Object.assign(point.seed_values[0], { control: 1e16, condition: 1e16, delta: 0 });
  Object.assign(point.seed_values[1], { control: 1, condition: 2, delta: 1 });
  Object.assign(point, { control_mean: 5e15, condition_mean: 5e15 + 1, delta_mean: 0.5, delta_min: 0, delta_max: 1 });
  assert.notEqual(point.condition_mean - point.control_mean, point.delta_mean);
  const parsed = parseTrajectories(stream(records));
  assert.equal(seriesFor(parsed, "treated", "discovery", "population")[0].delta_mean, 0.5);
  assert.equal(seriesFor(parsed, "treated", "discovery", "population", String(B))[0].delta_mean, 1);
});

test("individual histories preserve adjacent u64 ticks and failed held-out observations", () => {
  const records = fixture(["population"], true);
  const offset = C - 7n;
  records[0].ticks = C;
  for (const row of kind(records, "run")) {
    row.first_tick += offset;
    row.last_tick += offset;
    if (row.final_tick !== 0n) row.final_tick += offset;
  }
  for (const point of kind(records, "point")) point.tick += offset;
  const report = parseTrajectories(stream(records));
  const individual = seriesFor(report, "treated", "discovery", "population", String(B));
  assert.equal(exactTickIndex(individual, String(C - 1n)), 3);
  assert.deepEqual(chartModel(individual).points.map(point => point.x), [0, 0.4, 0.6, 0.8, 1]);
  const heldOut = seriesFor(report, "treated", "held-out", "population", "7");
  assert.equal(heldOut.at(-1).tick, C);
  assert.equal(heldOut.at(-1).seed_value.condition_observed, true);
  assert.equal(heldOut.at(-1).condition_mean, 0);
  assert.equal(report.runs.at(-1).status, "error");
  assert.equal(report.runs.at(-1).final_tick, 0n);
});

test("individual cumulative trajectories never turn unavailable samples into zero", () => {
  const report = parseTrajectories(stream(fixture(["cumulative_births", "cumulative_removed"], true)));
  const totals = seriesFor(report, "treated", "discovery", "cumulative_births", String(A));
  assert.deepEqual(totals.map(point => point.control_mean), [102, 104, null, 106, 107]);
  assert.deepEqual(totals.map(point => point.condition_mean), [104, 108, 110, null, null]);
  const zero = seriesFor(report, "treated", "discovery", "cumulative_removed", String(A));
  assert.equal(zero[0].delta_mean, 0);
  assert.equal(zero[2].control_mean, null);
  assert.equal(zero[2].condition_mean, 0);
  const malformed = fixture(["cumulative_births"], true);
  const oneSided = kind(malformed, "point").find(point => point.tick === 6n);
  oneSided.seed_values[0].control = null;
  assert.throws(() => parseTrajectories(stream(malformed)), /observed cumulative total/);
  oneSided.seed_values[0].control = -1;
  assert.throws(() => parseTrajectories(stream(malformed)), /observed cumulative total/);
});

test("retains history after capacity pauses, failures and errors with final tick zero", () => {
  const records = fixture();
  const runs = kind(records, "run");
  runs[3].status = "failed";
  const report = parseTrajectories(stream(records));
  assert.equal(report.runs[2].status, "capacity-paused");
  assert.equal(report.runs[3].status, "failed");
  assert.equal(report.runs[5].final_tick, 0n);
  assert.equal(report.runs[5].last_tick, 7n);
  assert.equal(seriesFor(report, "treated", "held-out", "population").at(-1).n, 1);
});

test("counts comparisons with no observations using cataloged treatment splits", () => {
  const records = fixture();
  const heldTreatment = kind(records, "run").at(-1);
  Object.assign(heldTreatment, { samples: 0n, first_tick: null, last_tick: null });
  const filtered = records.filter(row => !(row.split === "held-out" && (row.record === "point" || row.condition === "baseline")));
  filtered.at(-1).points = BigInt(kind(filtered, "point").length);
  const report = parseTrajectories(stream(filtered));
  assert.equal(report.groups.length, 2);
  assert.deepEqual(report.groups[1].ticks, []);
  assert.deepEqual(seriesFor(report, "treated", "held-out", "population"), []);
});

test("accepts signed sampled diagnostics and checks their epoch metadata", () => {
  const records = fixture(["field_gini"]);
  const report = parseTrajectories(stream(records));
  assert.equal(report.header.definitions[0].units, "dimensionless");
  assert.equal(seriesFor(report, "treated", "discovery", "field_gini")[0].control_mean, -5e-16);
  delete kind(records, "run")[0].last_epoch;
  assert.throws(() => parseTrajectories(stream(records)), /epoch/i);
});

test("opens all cumulative measures with their tick-zero basis and native units", () => {
  const names = Object.keys(cumulativeUnits);
  const report = parseTrajectories(stream(fixture(names)));
  assert.equal(report.pointCount, 7 * names.length);
  assert.deepEqual(report.header.measures, names);
  for (const definition of report.header.definitions) {
    assert.equal(definition.basis, cumulativeBasis);
    assert.equal(definition.units, cumulativeUnits[definition.name]);
    const description = measureDescription(definition);
    assert.ok(description.includes(cumulativeBasis));
    assert.ok(description.includes("Units: " + cumulativeUnits[definition.name]));
    assert.match(description, /totals from tick 0/);
    assert.match(description, /not instantaneous values or per-window amounts/);
    assert.match(description, /Paired means can decrease when the seed cohort changes/);
  }
  assert.ok(report.runs.every(run => !Object.hasOwn(run, "first_epoch")));
  assert.equal(measureDescription({ name: "population", ...definitions.population }),
    "complete: committed live population · Units: organisms");
});

test("cumulative means retain changing paired cohorts, exact gaps and separate held-out history", () => {
  const report = parseTrajectories(stream(fixture(["cumulative_births", "cumulative_dissipated"])));
  for (const name of ["cumulative_births", "cumulative_dissipated"]) {
    const points = seriesFor(report, "treated", "discovery", name);
    assert.deepEqual(points.map(point => point.tick), [2n, 4n, 5n, 6n, 7n]);
    assert.deepEqual(points.map(point => point.control_mean), [52, 54, null, 6, 7]);
    assert.deepEqual(points.map(point => point.condition_mean), [54, 58, null, 12, 14]);
    assert.deepEqual(points.map(point => point.delta_mean), [2, 4, null, 6, 7]);
    assert.deepEqual(points[1].paired_seeds, [String(A), String(B)]);
    assert.deepEqual(points[3].paired_seeds, [String(B)]);
    assert.deepEqual(points[3].unpaired_seeds, [String(A), String(C)]);
    const heldOut = seriesFor(report, "treated", "held-out", name);
    assert.deepEqual(heldOut.map(point => point.condition_mean), [4, 14]);
    assert.ok(heldOut.every(point => point.n === 1));
    assert.equal(chartModel(points).points[2].condition, null);
  }
  assert.equal(report.runs.at(-1).status, "error");
  assert.equal(report.runs.at(-1).final_tick, 0n);
});

test("cumulative zero is defined, signed paired differences are valid, undefined totals are refused", () => {
  const zeroReport = parseTrajectories(stream(fixture(["cumulative_refused_births", "cumulative_removed"])));
  for (const measure of zeroReport.header.measures) {
    const points = seriesFor(zeroReport, "treated", "discovery", measure);
    assert.equal(points[0].control_mean, 0);
    assert.equal(points[0].condition_mean, 0);
    assert.equal(points[0].delta_mean, 0);
    assert.deepEqual(points[0].undefined_seeds, []);
    assert.equal(chartModel(points).points[0].control, 0.5);
  }
  const negativeDifference = fixture(["cumulative_births"]);
  Object.assign(firstPoint(negativeDifference), {
    control_mean: 10, condition_mean: 0, delta_mean: -10, delta_min: -10, delta_max: -10,
  });
  assert.equal(parseTrajectories(stream(negativeDifference)).groups[0].measures.get("cumulative_births")[0].delta_mean, -10);
  const unavailable = fixture(["cumulative_births"]);
  Object.assign(firstPoint(unavailable), { paired_seeds: [A], undefined_seeds: [B], n: 1n });
  assert.throws(() => parseTrajectories(stream(unavailable)), /cumulative prefix is always defined/);
  const negativeTotal = fixture(["cumulative_emission_paid"]);
  firstPoint(negativeTotal).control_mean = -1;
  assert.throws(() => parseTrajectories(stream(negativeTotal)), /totals cannot be negative/);
});

test("cumulative additions preserve instantaneous, regional and sampled measure compatibility", () => {
  const records = fixture(["population", "trail_energy", "field_gini", "region_live", "cumulative_uptake_granted"]);
  const report = parseTrajectories(stream(records));
  assert.equal(seriesFor(report, "treated", "discovery", "population").at(-1).condition_mean, 0);
  assert.equal(seriesFor(report, "treated", "discovery", "trail_energy")[1].condition_mean, null);
  assert.equal(seriesFor(report, "treated", "discovery", "field_gini")[0].control_mean, -5e-16);
  assert.equal(seriesFor(report, "treated", "discovery", "cumulative_uptake_granted")[0].condition_mean, 54);
  assert.equal(report.header.measurement_region.radius, 4);
  assert.ok(report.runs.every(run => Object.hasOwn(run, "first_epoch")));
  delete kind(records, "run")[0].first_epoch;
  assert.throws(() => parseTrajectories(stream(records)), /epoch/i);
});


test("regional measures require a disk; global-only output may also retain it", () => {
  const regional = fixture(["region_live"]);
  const report = parseTrajectories(stream(regional));
  assert.deepEqual(report.header.measurement_region.center, [2, 3]);
  assert.equal(report.header.measurement_region.radius, 4);
  delete regional[0].measurement_region;
  assert.throws(() => parseTrajectories(stream(regional)), /disk/);
  const global = fixture();
  global[0].measurement_region = { center: [0, 0], radius: 1 };
  assert.equal(parseTrajectories(stream(global)).header.measurement_region.radius, 1);
});

test("refuses incomplete output, a second start, trailing records and wrong counts", () => {
  const valid = fixture();
  assert.throws(() => parseTrajectories(stream(valid.slice(0, -1))), /Incomplete/);
  assert.throws(() => parseTrajectories(stream(valid.slice(1))), /start record/);
  assert.throws(() => parseTrajectories(stream([valid[0], ...valid])), /start record/);
  assert.throws(() => parseTrajectories(stream([...valid, valid.at(-1)])), /after the end/);
  for (const field of ["points", "comparisons"]) {
    const records = fixture();
    records.at(-1)[field]++;
    assert.throws(() => parseTrajectories(stream(records)), /count/);
  }
});

test("refuses missing measures, repeated ticks, reordered groups and late run records", () => {
  const missing = fixture();
  missing.splice(missing.indexOf(firstPoint(missing)) + 1, 1);
  missing.at(-1).points--;
  assert.throws(() => parseTrajectories(stream(missing)), /measure/);
  const repeated = fixture();
  kind(repeated, "point")[2].tick = 2n;
  assert.throws(() => parseTrajectories(stream(repeated)), /increase/);
  const reordered = fixture();
  const points = kind(reordered, "point");
  const start = reordered.indexOf(points[0]);
  reordered.splice(start, points.length, ...points.slice(-4), ...points.slice(0, -4));
  assert.throws(() => parseTrajectories(stream(reordered)), /order/);
  const late = fixture();
  const [run] = late.splice(1, 1);
  late.splice(late.length - 1, 0, run);
  assert.throws(() => parseTrajectories(stream(late)), /history|precede/);
});

test("refuses contradictory seed partitions and count/null/range claims", () => {
  const mutations = [
    records => { firstPoint(records).n = 1n; },
    records => { firstPoint(records).paired_seeds = [A, A]; },
    records => { firstPoint(records).paired_seeds = [B, A]; },
    records => { firstPoint(records).unpaired_seeds = []; },
    records => { firstPoint(records).unpaired_seeds = [99n]; },
    records => { firstPoint(records).control_mean = null; },
    records => { firstPoint(records).delta_min = 4; },
    records => { firstPoint(records).delta_mean = 100; },
    records => { kind(records, "point")[4].delta_mean = 0; },
  ];
  for (const mutate of mutations) {
    const records = fixture();
    mutate(records);
    assert.throws(() => parseTrajectories(stream(records)));
  }
});

test("unpaired coverage cannot contradict both runs' observed endpoint ticks", () => {
  const records = fixture(["population"]);
  const point = kind(records, "point").find(point => point.split === "held-out" && point.tick === 2n);
  Object.assign(point, { n: 0n, paired_seeds: [], unpaired_seeds: [7n],
    control_mean: null, condition_mean: null, delta_mean: null, delta_min: null, delta_max: null });
  assert.throws(() => parseTrajectories(stream(records)), /endpoint|unpaired/i);
});

test("refuses malformed identities, metadata, units, disk and intervention fields", () => {
  const mutations = [
    records => { records[0].schema = "other.v1"; },
    records => { records[0].experiment = "invalid"; },
    records => { records[0].metrics_every = 0n; },
    records => { records[0].seeds.discovery[0] = C + 1n; },
    records => { records[0].seeds.discovery[0] = String(A); },
    records => { records[0].seeds.held_out = [A]; },
    records => { records[0].conditions[1].name = "baseline"; },
    records => { records[0].definitions[0].units = null; },
    records => { firstPoint(records).basis = "complete: invented"; },
    records => { records[0].measurement_region = { center: [-1, 0], radius: 1 }; },
    records => { records[0].conditions[1].interventions[0].tick = -1n; },
    records => { records[0].conditions[1].interventions[0].displacement = [1]; },
    records => { records[0].conditions[1].set["world.side"] = 16n; },
  ];
  for (const mutate of mutations) {
    const records = fixture();
    mutate(records);
    assert.throws(() => parseTrajectories(stream(records)));
  }
});

test("validates run membership, status, hashes, ordinals and observation counts", () => {
  const mutations = [
    records => { kind(records, "run")[1].seed = A; },
    records => { kind(records, "run")[1].ordinal = 0n; },
    records => { kind(records, "run")[0].status = "extinct"; },
    records => { kind(records, "run")[0].digest = null; },
    records => { kind(records, "run")[0].final_tick = 6n; },
    records => { kind(records, "run")[0].records_sha256 = "bad"; },
    records => { kind(records, "run")[0].config_hash = ""; },
    records => { kind(records, "run")[0].samples = 2n; },
    records => { kind(records, "run")[0].samples = 6n; },
    records => { kind(records, "run")[0].first_tick = null; },
    records => { kind(records, "run")[0].first_tick = 1n; },
  ];
  for (const mutate of mutations) {
    const records = fixture();
    mutate(records);
    assert.throws(() => parseTrajectories(stream(records)));
  }
});

test("does not require separately accumulated means to subtract bit for bit", () => {
  const records = fixture(["population"]);
  const point = firstPoint(records);
  point.control_mean = 1e16;
  point.condition_mean = 1e16;
  point.delta_mean = 0.5;
  point.delta_min = 0;
  point.delta_max = 1;
  const parsed = parseTrajectories(stream(records));
  assert.equal(parsed.groups[0].measures.get("population")[0].delta_mean, 0.5);
});

test("exact tick selection and chart positions retain adjacent large u64 ticks", () => {
  const records = fixture();
  const offset = C - 7n;
  records[0].ticks = C;
  for (const row of kind(records, "run")) {
    row.first_tick += offset;
    row.last_tick += offset;
    if (row.final_tick !== 0n) row.final_tick += offset;
  }
  for (const point of kind(records, "point")) point.tick += offset;
  const points = seriesFor(parseTrajectories(stream(records)), "treated", "discovery", "population");
  const model = chartModel(points);
  assert.deepEqual(model.points.map(point => point.x), [0, 0.4, 0.6, 0.8, 1]);
  assert.equal(exactTickIndex(points, String(C - 1n)), 3);
  assert.equal(exactTickIndex(points, String(C - 4n)), -1);
  assert.equal(exactTickIndex(points, String(C + 1n)), -1);
  assert.equal(exactTickIndex(points, "2.0"), -1);
  assert.equal(nearestPoint(model.points, 0.6), 2);
  assert.equal(nearestPoint(model.points, -10), 0);
  assert.equal(nearestPoint(model.points, 10), 4);
});

test("chart normalization handles signed floating extremes, constant zero and null gaps", () => {
  const point = (tick, a, b, delta, min = delta, max = delta) => ({
    tick, control_mean: a, condition_mean: b, delta_mean: delta, delta_min: min, delta_max: max,
  });
  const maximum = Number.MAX_VALUE;
  const model = chartModel([
    point(1n, -maximum, maximum, 0, -maximum, maximum),
    point(2n, null, null, null),
    point(3n, maximum, -maximum, Number.MIN_VALUE, -maximum, maximum),
  ]);
  assert.deepEqual(model.points[1], { x: 0.5, control: null, condition: null, delta: null, low: null, high: null });
  assert.equal(model.points[0].control, 1);
  assert.equal(model.points[0].condition, 0);
  for (const values of model.points) for (const value of Object.values(values)) assert.ok(value === null || Number.isFinite(value));
  const zero = chartModel([point(5n, 0, 0, 0)]);
  assert.deepEqual(zero.points[0], { x: 0.5, control: 0.5, condition: 0.5, delta: 0.5, low: 0.5, high: 0.5 });
  assert.equal(chartModel([point(5n, null, null, null)]).means, null);
  assert.equal(chartModel([]).deltas, null);
  assert.equal(nearestPoint([], 0.5), -1);
});

test("keeps treatment groups and their point-specific control cohorts independent", () => {
  const records = fixture();
  const header = records[0];
  header.conditions.push({ name: "second", ablation: null, set: {} });
  const runs = kind(records, "run");
  const secondRun = { ...runs[3], ordinal: 6n, condition: "second" };
  const original = kind(records, "point");
  const secondPoints = original.filter(point => point.split === "discovery" && point.tick !== 5n).map(point => {
    const undefinedValue = point.measure === "trail_energy" && (point.tick === 4n || point.tick === 6n);
    const control = point.measure === "population" ? 12 : 0;
    const treatment = point.measure === "population" ? 20 : 0;
    return { ...point, condition: "second", paired_seeds: undefinedValue ? [] : [B],
      unpaired_seeds: [A, C], undefined_seeds: undefinedValue ? [B] : [], n: undefinedValue ? 0n : 1n,
      control_mean: undefinedValue ? null : control, condition_mean: undefinedValue ? null : treatment,
      delta_mean: undefinedValue ? null : treatment - control, delta_min: undefinedValue ? null : treatment - control,
      delta_max: undefinedValue ? null : treatment - control };
  });
  const allPoints = [...original.filter(point => point.split === "discovery"), ...secondPoints,
    ...original.filter(point => point.split === "held-out")];
  const report = parseTrajectories(stream([header, ...runs, secondRun, ...allPoints,
    { schema: TRAJECTORY_SCHEMA, record: "end", comparisons: 3n, points: BigInt(allPoints.length) }]));
  assert.deepEqual(report.groups.map(group => [group.condition, group.split]), [
    ["treated", "discovery"], ["second", "discovery"], ["treated", "held-out"],
  ]);
  const first = seriesFor(report, "treated", "discovery", "population")[0];
  const second = seriesFor(report, "second", "discovery", "population")[0];
  assert.equal(first.control_mean, 10);
  assert.equal(second.control_mean, 12);
  assert.equal(second.condition_mean, 20);
  assert.equal(second.n, 1);
  assert.deepEqual(seriesFor(report, "second", "held-out", "population"), []);
});

function localFile(records, name = "local.ndjson") {
  const text = stream(records);
  return { name, size: Buffer.byteLength(text), text: async () => text };
}

test("local loader validates before replacement and keeps the previous report on errors", async () => {
  const states = [];
  const loader = createLocalLoader(state => states.push(state));
  assert.equal(await loader.load(localFile(fixture())), true);
  const previous = loader.state.report;
  assert.equal(await loader.load(localFile(fixture().slice(0, -1), "truncated.ndjson")), false);
  assert.equal(loader.state.report, previous);
  assert.equal(loader.state.filename, "local.ndjson");
  assert.match(loader.state.error, /Incomplete/);
  assert.equal(loader.state.busy, false);
  assert.ok(states.some(state => state.busy));
  assert.equal(await loader.load({ name: "unreadable", size: 4, text: async () => { throw new Error("Read failed"); } }), false);
  assert.equal(loader.state.report, previous);
});

test("oversized files are refused before reading and concurrent loads keep the latest selection", async () => {
  const loader = createLocalLoader();
  let read = false;
  assert.equal(await loader.load({ size: LIMITS.fileBytes + 1, text: async () => { read = true; return ""; } }), false);
  assert.equal(read, false);
  let release;
  const delayed = { size: 1, name: "old.ndjson", text: () => new Promise(resolve => { release = resolve; }) };
  const pending = loader.load(delayed);
  const latest = fixture();
  latest[0].name = "Latest selection";
  assert.equal(await loader.load(localFile(latest, "latest.ndjson")), true);
  release(stream(fixture()));
  assert.equal(await pending, false);
  assert.equal(loader.state.filename, "latest.ndjson");
  assert.equal(loader.state.report.header.name, "Latest selection");
});

test("bounded input rejects oversized lines, too many seeds and too many points", () => {
  assert.throws(() => parseTrajectories('"' + "x".repeat(LIMITS.lineBytes) + '"'), /Record exceeds/);
  const seeds = fixture();
  seeds[0].seeds.discovery = Array.from({ length: LIMITS.seeds + 1 }, (_, index) => BigInt(index));
  assert.throws(() => parseTrajectories(stream(seeds)), /limit/);
  // Keep each row short enough to exercise the point limit before the file limit.
  const records = fixture(["population"]);
  records[0].seeds = { discovery: [A], held_out: [] };
  records[0].ticks = BigInt(LIMITS.points + 1);
  const runs = kind(records, "run").filter(run => run.split === "discovery" && run.seed === A);
  for (const run of runs) Object.assign(run, {
    status: "reached", final_tick: records[0].ticks, samples: records[0].ticks, first_tick: 1n, last_tick: records[0].ticks,
  });
  const point = { ...firstPoint(records), paired_seeds: [A], unpaired_seeds: [], n: 1n };
  const many = [records[0], ...runs, ...Array.from({ length: LIMITS.points + 1 }, (_, index) => ({ ...point, tick: BigInt(index + 1) })),
    { schema: TRAJECTORY_SCHEMA, record: "end", comparisons: 1n, points: BigInt(LIMITS.points + 1) }];
  assert.throws(() => parseTrajectories(stream(many)), /Point count exceeds/);
});

test("individual rows have a total memory bound independent of point count", () => {
  const records = fixture(["population"], true);
  const seeds = [A, ...Array.from({ length: 999 }, (_, index) => BigInt(index))];
  const count = Math.floor(LIMITS.seedValues / seeds.length) + 1;
  const ticks = BigInt(count);
  Object.assign(records[0], { seeds: { discovery: seeds, held_out: [] }, ticks });
  const runs = kind(records, "run").filter(run => run.split === "discovery" && run.seed === A);
  for (const run of runs) Object.assign(run, { status: "reached", final_tick: ticks, samples: ticks, first_tick: 1n, last_tick: ticks });
  const point = { ...firstPoint(records), n: 1n, paired_seeds: [A], unpaired_seeds: seeds.slice(1), undefined_seeds: [],
    seed_values: seeds.map(seed => ({ seed, control: seed === A ? 10 : null, condition: seed === A ? 8 : null,
      control_observed: seed === A, condition_observed: seed === A, delta: seed === A ? -2 : null })) };
  const text = stream([records[0], ...runs,
    ...Array.from({ length: count }, (_, index) => ({ ...point, tick: BigInt(index + 1) })),
    { schema: TRAJECTORY_SCHEMA, record: "end", comparisons: 1n, points: ticks }]);
  assert.ok(Buffer.byteLength(text) < LIMITS.fileBytes);
  assert.ok(count < LIMITS.points);
  assert.throws(() => parseTrajectories(text), /Per-seed observation count exceeds/);
});

test("browser selects exact seed histories, retains one-sided observations, and falls back for older exports", async t => {
  let chromium;
  try {
    ({ chromium } = require("playwright"));
  } catch {
    t.skip("Playwright is not installed; the browser event check needs an existing Chromium installation.");
    return;
  }
  let browser;
  try {
    browser = await chromium.launch({ headless: true, executablePath: process.env.FLIFE_CHROMIUM_EXECUTABLE });
  } catch (error) {
    if (process.env.FLIFE_CHROMIUM_EXECUTABLE) throw error;
    t.skip("Chromium is not installed; the browser event check was not run.");
    return;
  }
  t.after(() => browser.close());
  const files = new Map(await Promise.all(["trajectories.html", "trajectories.js"].map(async name => [
    "/" + name, await readFile(new URL("../public/" + name, import.meta.url)),
  ])));
  const server = createServer((request, response) => {
    const bytes = files.get(request.url);
    response.writeHead(bytes ? 200 : 404, { "Content-Type": request.url?.endsWith(".js") ? "text/javascript" : "text/html" });
    response.end(bytes);
  });
  server.listen(0, "127.0.0.1");
  await once(server, "listening");
  t.after(() => new Promise(resolve => server.close(resolve)));
  const page = await browser.newPage();
  const errors = [];
  page.on("pageerror", error => errors.push(error.message));
  await page.goto("http://127.0.0.1:" + server.address().port + "/trajectories.html");
  const upload = async records => {
    await page.locator("#trajectory-file").setInputFiles({ name: "recovery.ndjson", mimeType: "application/x-ndjson", buffer: Buffer.from(stream(records)) });
    await page.waitForFunction(() => document.getElementById("load-status").textContent.startsWith("Opened "));
  };
  await upload(fixture(["population", "trail_energy"], true));
  await page.locator("#seed").selectOption(String(A));
  assert.match(await page.locator("#runs-caption").textContent(), new RegExp(String(A)));
  assert.equal(await page.locator("#run-rows tr").count(), 2);
  await page.locator("#tick-input").fill("5");
  await page.locator("#tick-form button").click();
  assert.deepEqual(await page.locator("#point-values td").allTextContents(), [
    "No observation at this tick", "8", "Undefined (requires two defined values)",
  ]);
  // Tick 5 is three fifths along the [2, 7] interval. Its treatment marker
  // must actually be painted, even though there is no paired difference.
  const colours = await page.locator("#means-chart").evaluate(canvas => {
    const width = Math.max(canvas.clientWidth, 280);
    const density = canvas.width / width;
    const x = (82 + 0.6 * (width - 102)) * density;
    const pixels = canvas.getContext("2d").getImageData(Math.floor(x - 5 * density), 0, Math.ceil(10 * density), canvas.height).data;
    let control = 0, treatment = 0;
    for (let i = 0; i < pixels.length; i += 4) {
      if (pixels[i] === 118 && pixels[i + 1] === 227 && pixels[i + 2] === 155) control++;
      if (pixels[i] === 244 && pixels[i + 1] === 184 && pixels[i + 2] === 102) treatment++;
    }
    return { control, treatment };
  });
  assert.equal(colours.control, 0);
  assert.ok(colours.treatment > 0);
  assert.match(await page.locator("#value-kind").textContent(), new RegExp(String(A)));
  assert.match(await page.locator("#chart-note").textContent(), /this seed's actual observations/);
  await page.locator("#measure").selectOption("trail_energy");
  assert.equal(await page.locator("#tick-input").inputValue(), "5");
  assert.deepEqual(await page.locator("#point-values td").allTextContents(), [
    "No observation at this tick", "0", "Undefined (requires two defined values)",
  ]);
  await page.locator("#tick-input").fill("2");
  await page.locator("#tick-form button").click();
  assert.deepEqual(await page.locator("#point-values td").allTextContents(), [
    "Observed; value undefined", "Observed; value undefined", "Undefined (requires two defined values)",
  ]);
  await page.locator("#seed").selectOption(String(B));
  assert.deepEqual(await page.locator("#point-values td").allTextContents(), ["0", "0", "0"]);
  await page.locator("#split").selectOption("held-out");
  assert.equal(await page.locator("#seed").inputValue(), "");
  await page.locator("#seed").selectOption("7");
  assert.match(await page.locator("#run-rows").textContent(), /error/);
  await upload(fixture());
  assert.equal(await page.locator("#seed").isDisabled(), true);
  assert.equal(await page.locator("#seed").inputValue(), "");
  assert.match(await page.locator("#seed-status").textContent(), /aggregate statistics only/);
  assert.equal(await page.locator("#point-values tr").count(), 5);
  assert.deepEqual(errors, []);
});

