import assert from "node:assert/strict";
import { createHash } from "node:crypto";
import { mkdtemp, mkdir, readFile, rm, writeFile } from "node:fs/promises";
import { createServer } from "node:http";
import { once } from "node:events";
import { createRequire } from "node:module";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { test } from "node:test";
import viewer from "../public/recording.js";

const { openRecording, verifiedPng } = viewer;
// Independently encoded 1×1 RGBA image; the browser tests also decode its pixels.
const png = Buffer.from("iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR4nGMoezz7PwAGuwL0CS5HWAAAAABJRU5ErkJggg==", "base64");
const hash = (bytes) => createHash("sha256").update(bytes).digest("hex");
const frame = { frame: 7, tick: 100, wall_seconds: 1, file: "frame-000000.png", sha256: hash(png), slots: 0 };
const next = { ...frame, frame: 10, file: "frame-000001.png", wall_seconds: 2, slots: 3 };
const manifest = { schema: "frankenlife.export.v1", mode: "live-capture", name: "Cinema",
  config_hash: "b".repeat(64), digest: "a".repeat(64), end_tick: 110, frames: [frame, next] };

function selection(record, ...files) {
  return [new File([JSON.stringify(record)], "manifest.json"), ...files];
}

test("opens both native modes without video, keeping repeated ticks and the independent replay end", async () => {
  for (const mode of ["simulation-time", "live-capture"]) {
    const record = { ...manifest, mode, frames: [frame, { ...next, tick: mode === "simulation-time" ? 102 : 100 }] };
    const { manifest: opened, readFile } = await openRecording(selection(record,
      new File([png], frame.file), new File([png], next.file)));
    assert.deepEqual(opened, record);
    assert.deepEqual(Buffer.from(await (await verifiedPng(frame, await readFile(frame.file))).arrayBuffer()), png);
  }
});

test("rejects missing, nested or redirected frames and unsupported manifests", async () => {
  const first = new File([png], frame.file);
  const nested = Object.assign(new File([png], next.file), { webkitRelativePath: "export/other/" + next.file });
  await assert.rejects(openRecording(selection(manifest, first, nested)), /Missing frame-000001/);
  for (const change of [{ file: "../" + frame.file }, { tick: 111 }, { tick: 2 ** 53 }, { sha256: "?" }]) {
    await assert.rejects(openRecording(selection({ ...manifest, frames: [{ ...frame, ...change }] }, first)), /Invalid frame/);
  }
  await assert.rejects(openRecording(selection({ ...manifest, schema: "frankenlife.timeline.v1" })), /Cinema export/);
  await assert.rejects(openRecording(selection({ ...manifest, frames: [] })), /no frames/);
});

test("opens a headless simulation-time recording and verifies its historical first frame", async () => {
  const record = { ...manifest, schema: "frankenlife.render-recording.v1", mode: "simulation-time",
    frames: [{ ...frame, file: "recording-000000.png", frame: 0, live: 4, wall_seconds: 0 },
      { ...next, file: "recording-000001.png", frame: 1, live: 0, tick: 108, wall_seconds: 1 / 60 }] };
  const selected = record.frames.map((row) => new File([png], row.file));
  // Ordinary CLI renders can coexist with a recording in the same folder.
  selected.push(new File(["new render"], frame.file));
  const opened = await openRecording(selection(record, ...selected));
  assert.deepEqual(opened.manifest, record);
  const first = opened.manifest.frames[0];
  assert.deepEqual(Buffer.from(await (await verifiedPng(first, await opened.readFile(first.file))).arrayBuffer()), png);
  await assert.rejects(openRecording(selection({ ...record, mode: "live-capture" }, ...selected)), /Cinema export/);
  await assert.rejects(openRecording(selection({ ...record, frames: [{ ...record.frames[0], live: -1 }] }, ...selected)), /Invalid frame/);
});

test("refuses bytes changed since export and non-PNG data even under a matching digest", async () => {
  const damaged = new File(["other bytes"], frame.file);
  await assert.rejects(verifiedPng(frame, damaged), /SHA-256/);
  await assert.rejects(verifiedPng({ ...frame, sha256: hash("other bytes") }, damaged), /not a PNG/);
});

test("inspection zoom bounds the viewport on all image edges and fit restores the full frame", () => {
  assert.deepEqual(viewer.inspectionView(0, 1, 0), { zoom: 1, x: 0.5, y: 0.5 });
  assert.deepEqual(viewer.inspectionView(16, -1, 2), { zoom: 8, x: 1 / 16, y: 15 / 16 });
  const focused = viewer.inspectionView(4, 0.8, 0.25);
  assert.deepEqual(focused, { zoom: 4, x: 0.8, y: 0.25 });
  assert.deepEqual(viewer.inspectionView(2, focused.x, focused.y), { zoom: 2, x: 0.75, y: 0.25 });
});

test("playback catches up to the recorded clock and keeps the last equal-time frame", () => {
  const frames = [80, 80.125, 80.125, 80.25, 85].map((wall_seconds) => ({ wall_seconds }));
  assert.equal(viewer.frameDue(frames, 0, 80.124), 0);
  assert.equal(viewer.frameDue(frames, 0, 80.125), 2);
  assert.equal(viewer.frameDue(frames, 0, 84.99), 3);
  assert.equal(viewer.frameDue(frames, 3, 84.99), 3);
  assert.equal(viewer.frameDue(frames, 3, 100), 4);
});

test("Studio interventions match the exact timeline bytes and first frame after publication", async () => {
  const command = { command: 1, tick: 99, published: 100, energy: "4000000000000000",
    intervention: { kind: "introduce-organisms", count: 1, cell: [8, 8], energy: "4000000000000000" } };
  const closing = { record: "end", tick: manifest.end_tick, digest: manifest.digest, applied: [command] };
  const text = [JSON.stringify({ record: "header", schema: "frankenlife.timeline.v1" }),
    JSON.stringify({ record: "draw", tick: 100, frame: 0 }), JSON.stringify(closing), ""].join("\r\n");
  const file = new File([text], "session.jsonl");
  const source = { ...manifest, commands: 1, timeline_sha256: hash(text) };
  assert.deepEqual(await viewer.timelineCommands(file, source), [command]);
  await assert.rejects(viewer.timelineCommands(new File([text + "\n"], file.name), source), /SHA-256/);
  await assert.rejects(viewer.timelineCommands(file, { ...source, end_tick: 111 }), /closing state/);
  const frames = [98, 100, 100, 104, 106].map(tick => ({ tick }));
  assert.equal(viewer.interventionFrame(frames, command.published), 1);
  assert.equal(viewer.interventionFrame(frames, 101), 3);
  assert.equal(viewer.interventionFrame(frames, 106), 4);
  for (const tick of [97, 107]) assert.equal(viewer.interventionFrame(frames, tick), -1);
});

test("headless recordings retain exact native command IDs and unsampled tail events", async () => {
  const row = { ...frame, file: "recording-000000.png" };
  const image = new File([png], row.file);
  const command = { command: "18446744073709551615", tick: 108, published: 109,
    energy: 1, intervention: { kind: "inject-energy", cell: [0, 0], amount: 1 } };
  const record = { ...manifest, mode: "simulation-time", schema: "frankenlife.render-recording.v1",
    start_tick: 100, applied: [command], frames: [row] };
  const { manifest: opened } = await openRecording(selection(record, image));
  assert.equal(opened.applied[0].command, command.command);
  assert.equal(viewer.interventionFrame(opened.frames, command.published), -1);
  for (const changes of [{ published: 112 }, { command: "18446744073709551616" },
    { command: 2 ** 53 }, { tick: 98, published: 99 }, { energy: null }, { intervention: {} }]) {
    await assert.rejects(openRecording(selection({ ...record, applied: [{ ...command, ...changes }] }, image)), /Invalid applied/);
  }
  assert.deepEqual((await openRecording(selection({ ...record, applied: [] }, image))).manifest.applied, []);
});

test("comparison aligns shared simulation ticks across different starts, strides and playback clocks", () => {
  const recording = (ticks, fps) => ({ mode: "simulation-time", seconds_per_tick: 1 / 128,
    frames: ticks.map((tick, index) => ({ tick, frame: index, wall_seconds: index / fps })) });
  const left = recording([4, 6, 8, 10, 12, 14, 16], 24);
  const right = recording([1, 4, 7, 10, 13, 16, 19], 60);
  const aligned = viewer.alignRecordings(left, right);
  assert.deepEqual(aligned.primary, [left.frames[0], left.frames[3], left.frames[6]]);
  assert.deepEqual(aligned.comparison, [right.frames[1], right.frames[3], right.frames[5]]);
  assert.equal(viewer.frameDue(aligned.primary, 0, 3 / 24), 1);
});

test("comparison refuses incompatible clocks, ambiguous ticks, and disjoint recordings", () => {
  const first = { mode: "simulation-time", seconds_per_tick: 1 / 128, frames: [{ tick: 5 }] };
  assert.deepEqual(viewer.alignRecordings(first, first).primary, first.frames);
  for (const [change, error] of [
    [{ mode: "live-capture" }, /simulation-time/],
    [{ seconds_per_tick: 1 / 64 }, /tick duration/],
    [{ frames: [{ tick: 5 }, { tick: 5 }] }, /one sample/],
    [{ frames: [{ tick: 4 }, { tick: 6 }] }, /no sampled tick/],
  ]) {
    assert.throws(() => viewer.alignRecordings(first, { ...first, ...change }), error);
  }
});

test("pairs native measurements by final world identity and exact tick, including reversed folders", () => {
  const control = { ...manifest, seconds_per_tick: 1 / 128, end_tick: 10 };
  const treatment = { ...control, digest: "c".repeat(64) };
  const source = recording => ({ end_digest: recording.digest, config_hash: recording.config_hash });
  const counts = n => ({ live: n, lineages_alive: n, neural_parameters: n });
  const energy = n => ({ organisms: n, field: n, injected: n, dissipated: n });
  const sample = tick => ({ tick, control: { counts: counts(3), energy: energy(0.25) },
    treatment: { counts: counts(2), energy: energy(0.5) },
    count_difference: counts(-1), energy_difference: energy(0.25) });
  const report = { record: "comparison", schema: "frankenlife.branch-comparison.v1", at: 4,
    until: 10, timestep: [1, 128], control: source(control), treatment: source(treatment), samples: [sample(4), sample(10)] };
  const matched = viewer.matchComparison(report, treatment, control);
  assert.equal(matched.firstIsControl, false);
  assert.equal(matched.samples.get(10).count_difference.live, -1);
  assert.equal(matched.samples.has(6), false);
  assert.throws(() => viewer.matchComparison(report, control, { ...treatment, end_tick: 12 }), /digests differ/);
  assert.throws(() => viewer.matchComparison(report, control, { ...treatment, digest: "d".repeat(64) }), /digests differ/);
  assert.throws(() => viewer.matchComparison({ ...report, treatment: report.control }, control, control), /distinguish/);
  assert.throws(() => viewer.matchComparison({ ...report, samples: [sample(4), sample(4)] }, control, treatment), /repeated/);
  const bad = sample(10);
  bad.count_difference.live = 1;
  assert.throws(() => viewer.matchComparison({ ...report, samples: [sample(4), bad] }, control, treatment), /measurement/);

  const paired = structuredClone(report);
  for (const row of paired.samples) {
    row.control.energy.field_carriers = { nutrient: 0.125, trail: 0.125 };
    row.treatment.energy.field_carriers = { nutrient: 0.5, trail: 0 };
    row.energy_difference.field_carriers = { nutrient: 0.375, trail: -0.125 };
  }
  const carrierNames = record => viewer.matchComparison(record, control, treatment).metrics
    .filter(([group]) => group === "field_carriers").map(([, key]) => key);
  assert.deepEqual(carrierNames(report), []);
  assert.deepEqual(carrierNames(paired), ["nutrient", "trail"]);
  const last = paired.samples.at(-1);
  last.energy_difference.field_carriers.trail = 0;
  assert.throws(() => carrierNames(paired), /measurement/);
  for (const energy of [last.control.energy, last.treatment.energy, last.energy_difference]) energy.field_carriers.trail = null;
  assert.throws(() => carrierNames(paired), /change across samples/);
  const single = paired.samples[0];
  for (const energy of [single.control.energy, single.treatment.energy, single.energy_difference]) energy.field_carriers.trail = null;
  assert.deepEqual(carrierNames(paired), ["nutrient"]);
  delete single.energy_difference.field_carriers.trail;
  assert.throws(() => carrierNames(paired), /Inconsistent field carriers/);
});

function regionalComparison() {
  const control = { ...manifest, seconds_per_tick: 1 / 128, end_tick: 10 };
  const treatment = { ...control, digest: "c".repeat(64) };
  const source = recording => ({ end_digest: recording.digest, config_hash: recording.config_hash });
  const samples = [4, 10].map(tick => ({ tick,
    control: { counts: { live: 8, lineages_alive: 4, neural_parameters: 79904 },
      energy: { organisms: 8, field: 16, injected: 100, dissipated: 76 } },
    treatment: { counts: { live: 6, lineages_alive: 3, neural_parameters: 59928 },
      energy: { organisms: 6, field: 18, injected: 100, dissipated: 76 } },
    count_difference: { live: -2, lineages_alive: -1, neural_parameters: -19976 },
    energy_difference: { organisms: -2, field: 2, injected: 0, dissipated: 0 },
  }));
  const report = { record: "comparison", schema: "frankenlife.branch-comparison.v1", at: 4,
    until: 10, timestep: [1, 128], control: source(control), treatment: source(treatment), samples,
    region: { center: [0.5, 0.5], radius: 2, samples: [
      { tick: 4,
        control: { organisms: 3, lineages: 2, cells: 4, organism_energy: 1.5, field_energy: 6, total_energy: 7.5 },
        treatment: { organisms: 1, lineages: 1, cells: 4, organism_energy: 0.5, field_energy: 2, total_energy: 2.5 },
        difference: { organisms: -2, lineages: -1, cells: 0, organism_energy: -1, field_energy: -4, total_energy: -5 },
      },
      { tick: 10,
        control: { organisms: 2, lineages: 1, cells: 4, organism_energy: 1, field_energy: 4, total_energy: 5 },
        treatment: { organisms: 2, lineages: 2, cells: 4, organism_energy: 1, field_energy: 5, total_energy: 6 },
        difference: { organisms: 0, lineages: 1, cells: 0, organism_energy: 0, field_energy: 1, total_energy: 1 },
      },
    ] },
  };
  return { control, treatment, report };
}

test("regional comparisons keep exact local measurements separate from whole-world totals", () => {
  const { control, treatment, report } = regionalComparison();
  const matched = viewer.matchComparison(report, treatment, control);
  assert.equal(matched.firstIsControl, false);
  assert.deepEqual(matched.region.center, [0.5, 0.5]);
  assert.equal(matched.region.radius, 2);
  assert.deepEqual([...matched.region.samples.keys()], [4, 10]);
  assert.equal(matched.region.samples.has(7), false);
  const first = matched.region.samples.get(4), last = matched.region.samples.get(10);
  assert.deepEqual(viewer.regionalValues(first, "counts", "organisms"), [3, 1, -2]);
  assert.deepEqual(viewer.regionalValues(first, "counts", "lineages"), [2, 1, -1]);
  assert.deepEqual(viewer.regionalValues(first, "counts", "cells"), [4, 4, 0]);
  assert.deepEqual(viewer.regionalValues(first, "energy", "organism_energy"), [1.5, 0.5, -1]);
  assert.deepEqual(viewer.regionalValues(first, "energy", "field_energy"), [6, 2, -4]);
  assert.deepEqual(viewer.regionalValues(first, "energy", "total_energy"), [7.5, 2.5, -5]);
  assert.deepEqual(viewer.regionalValues(last, "energy", "total_energy"), [5, 6, 1]);
  assert.equal(matched.samples.get(4).control.energy.field, 16);
  assert.equal(matched.region.metrics.length, 6);
  assert.equal(viewer.matchComparison({ ...report, region: undefined }, control, treatment).region, undefined);
  assert.equal(viewer.matchComparison({ ...report, region: null }, control, treatment).region, undefined);
});

test("regional carrier measurements distinguish absent data, unavailable trails and measured zero", () => {
  const { control, treatment, report } = regionalComparison();
  const [first, last] = report.region.samples;
  first.control.field_carriers = { nutrient: 4, trail: 2 };
  first.treatment.field_carriers = { nutrient: 2, trail: 0 };
  first.difference.field_carriers = { nutrient: -2, trail: -2 };
  last.control.field_carriers = { nutrient: 4, trail: 0 };
  last.treatment.field_carriers = { nutrient: 3, trail: 2 };
  last.difference.field_carriers = { nutrient: -1, trail: 2 };
  const match = () => viewer.matchComparison(report, control, treatment).region;
  const names = () => match().metrics.filter(([group]) => group === "field_carriers").map(([, key]) => key);
  assert.deepEqual(names(), ["nutrient", "trail"]);
  assert.deepEqual(viewer.regionalValues(match().samples.get(4), "field_carriers", "trail"), [2, 0, -2]);
  assert.deepEqual(viewer.regionalValues(match().samples.get(10), "field_carriers", "nutrient"), [4, 3, -1]);
  first.difference.field_carriers.trail = 2;
  assert.throws(match, /regional measurement/);
  first.difference.field_carriers.trail = -2;
  for (const side of [last.control, last.treatment, last.difference]) {
    side.field_carriers = { nutrient: side.field_energy, trail: null };
  }
  assert.throws(match, /Regional field carriers change/);
  for (const side of [first.control, first.treatment, first.difference]) {
    side.field_carriers = { nutrient: side.field_energy, trail: null };
  }
  assert.deepEqual(names(), ["nutrient"]);
  delete first.difference.field_carriers.trail;
  assert.throws(match, /Inconsistent field carriers/);
});

test("regional reports refuse invalid disks, incomplete or shifted samples, and invalid signed measurements", () => {
  for (const center of [[0.5], [0.5, 0.5, 0.5], [-1, 0.5], [NaN, 0.5]]) {
    const { control, treatment, report } = regionalComparison();
    report.region.center = center;
    assert.throws(() => viewer.matchComparison(report, control, treatment), /invalid region/);
  }
  for (const radius of [0, -2, Infinity, "2"]) {
    const { control, treatment, report } = regionalComparison();
    report.region.radius = radius;
    assert.throws(() => viewer.matchComparison(report, control, treatment), /invalid region/);
  }
  for (const change of [
    region => region.samples.pop(),
    region => { region.samples = [region.samples[1], region.samples[0]]; },
    region => { region.samples[1].tick = 4; },
    region => { region.samples[1].tick = 9; },
    region => { region.samples[0] = null; },
  ]) {
    const { control, treatment, report } = regionalComparison();
    change(report.region);
    assert.throws(() => viewer.matchComparison(report, control, treatment), /regional samples|Regional samples/);
  }
  for (const change of [
    sample => { sample.control.organisms = 1.5; },
    sample => { sample.treatment.lineages = -1; },
    sample => { sample.control.cells = 2 ** 53; },
    sample => { sample.treatment.organism_energy = null; },
    sample => { sample.control.field_energy = -1; },
    sample => { sample.treatment.total_energy = Infinity; },
    sample => { sample.difference.organisms = 2; },
    sample => { sample.difference.total_energy = 0; },
    sample => { delete sample.difference; },
  ]) {
    const { control, treatment, report } = regionalComparison();
    change(report.region.samples[0]);
    assert.throws(() => viewer.matchComparison(report, control, treatment), /regional measurement/);
  }
});

test("regional observations refuse impossible holdings, count subsets and changing disk coverage", () => {
  for (const change of [
    samples => {
      samples[0].control.total_energy = 50;
      samples[0].treatment.total_energy = 60;
      samples[0].difference.total_energy = 10;
    },
    samples => {
      samples[0].control.organisms = 100;
      samples[0].treatment.organisms = 101;
      samples[0].difference.organisms = 1;
    },
    samples => {
      samples[0].control.organisms = 7;
      samples[0].control.lineages = 5;
      samples[0].difference.organisms = -6;
      samples[0].difference.lineages = -4;
    },
    samples => {
      samples[0].control.lineages = 4;
      samples[0].difference.lineages = -3;
    },
    samples => {
      samples[0].treatment.cells = 5;
      samples[0].difference.cells = 1;
    },
    samples => {
      samples[1].control.cells = 5;
      samples[1].treatment.cells = 5;
    },
  ]) {
    const { control, treatment, report } = regionalComparison();
    change(report.region.samples);
    assert.throws(() => viewer.matchComparison(report, control, treatment), /Inconsistent regional holdings/);
  }
});

test("regional carrier availability agrees with explicit whole-world declarations", () => {
  const { control, treatment, report } = regionalComparison();
  const match = () => viewer.matchComparison(report, control, treatment);
  for (const row of report.samples) {
    for (const side of [row.control.energy, row.treatment.energy, row.energy_difference]) {
      side.field_carriers = { nutrient: side.field, trail: null };
    }
  }
  // Older regional rows without carrier measurements remain usable.
  assert.equal(match().region.metrics.length, 6);
  for (const row of report.region.samples) {
    for (const side of [row.control, row.treatment, row.difference]) {
      side.field_carriers = { nutrient: side.field_energy, trail: null };
    }
  }
  assert.equal(match().region.metrics.length, 7);
  for (const row of report.region.samples) {
    for (const side of [row.control, row.treatment, row.difference]) side.field_carriers.trail = 0;
  }
  assert.throws(match, /Regional field carriers differ from the whole world/);
  for (const row of report.samples) {
    for (const side of [row.control.energy, row.treatment.energy, row.energy_difference]) side.field_carriers.trail = 0;
  }
  assert.equal(match().region.metrics.length, 8);
  for (const row of report.region.samples) {
    for (const side of [row.control, row.treatment, row.difference]) side.field_carriers.trail = null;
  }
  assert.throws(match, /Regional field carriers differ from the whole world/);
});

test("regional carrier totals preserve native summation roundoff", () => {
  const { control, treatment, report } = regionalComparison();
  const large = 2 ** 54;
  // Three cells with nutrient [2^54, 1, 1], trail [1, 1, 1]. Summing
  // nutrient then trail per cell loses each 1; summing carriers separately
  // retains trail=3. Both totals are valid native measurements.
  for (const sample of report.samples) {
    for (const side of [sample.control, sample.treatment]) {
      side.energy.field = large;
      side.energy.field_carriers = { nutrient: large, trail: 3 };
    }
    sample.energy_difference.field = 0;
    sample.energy_difference.field_carriers = { nutrient: 0, trail: 0 };
  }
  for (const sample of report.region.samples) {
    for (const side of [sample.control, sample.treatment]) {
      side.cells = 3;
      side.field_energy = side.total_energy = large;
      side.field_carriers = { nutrient: large, trail: 3 };
    }
    sample.difference.field_energy = sample.difference.total_energy = 0;
    sample.difference.field_carriers = { nutrient: 0, trail: 0 };
  }
  const matched = viewer.matchComparison(report, control, treatment);
  const sample = matched.region.samples.get(4);
  assert.equal(sample.control.field_energy, large);
  assert.notEqual(sample.control.field_carriers.nutrient + sample.control.field_carriers.trail, large);
  assert.deepEqual(viewer.regionalValues(sample, "energy", "total_energy"), [large, large, 0]);
  assert.equal(sample.difference.organism_energy, -1);
});

test("measurement histories plot only observed ticks and keep scientific roles under reversed folders", () => {
  const { control, treatment, report } = regionalComparison();
  report.samples.splice(1, 0, { ...structuredClone(report.samples[0]), tick: 7 });
  report.region.samples.splice(1, 0, { ...structuredClone(report.region.samples[0]), tick: 7 });
  const matched = viewer.matchComparison(report, treatment, control);
  const frames = [4, 6, 10].map(tick => ({ tick }));
  const history = viewer.measurementHistory(matched, "region", "counts.organisms", frames);
  assert.deepEqual(history.samples.map(({ tick, control, treatment, difference, frame, x }) =>
    [tick, control, treatment, difference, frame, x]), [
    [4, 3, 1, -2, 0, 0], [7, 3, 1, -2, -1, 0.5], [10, 2, 2, 0, 2, 1],
  ]);
  assert.equal(history.minimum, 0);
  assert.equal(history.maximum, 3);
  assert.equal(history.samples[0].controlY, 0);
  assert.equal(history.samples[0].treatmentY, 1 - 1 / 3);
  assert.deepEqual(history.samples.map(sample => sample.tick), [4, 7, 10]);
  const whole = viewer.measurementHistory(matched, "world", "counts.live", frames);
  assert.deepEqual(whole.samples.map(sample => [sample.control, sample.treatment]), [[8, 6], [8, 6], [8, 6]]);
  assert.throws(() => viewer.measurementHistory(matched, "world", "field_carriers.trail", frames), /not available/);
});

test("a single measured zero and finite extreme holdings have finite chart coordinates", () => {
  const { control, treatment, report } = regionalComparison();
  report.at = 10;
  report.samples = [report.samples[1]];
  delete report.region;
  for (const side of [report.samples[0].control.counts, report.samples[0].treatment.counts,
    report.samples[0].count_difference]) side.live = 0;
  const match = () => viewer.matchComparison(report, control, treatment);
  let history = viewer.measurementHistory(match(), "world", "counts.live", [{ tick: 10 }]);
  assert.deepEqual([history.from, history.until, history.minimum, history.maximum], [10, 10, 0, 1]);
  assert.deepEqual(history.samples.map(({ x, controlY, treatmentY, frame }) => [x, controlY, treatmentY, frame]),
    [[0.5, 1, 1, 0]]);
  for (const energy of [Number.MAX_VALUE, -Number.MAX_VALUE, Number.MIN_VALUE]) {
    report.samples[0].control.energy.field = report.samples[0].treatment.energy.field = energy;
    report.samples[0].energy_difference.field = 0;
    history = viewer.measurementHistory(match(), "world", "energy.field", []);
    for (const y of [history.samples[0].controlY, history.samples[0].treatmentY]) {
      assert.ok(Number.isFinite(y) && y >= 0 && y <= 1);
    }
    assert.equal(history.samples[0].frame, -1);
  }
  assert.throws(() => viewer.measurementHistory(match(), "region", "counts.organisms", []), /not available/);
});

test("measurement histories distinguish unavailable trails from an enabled carrier measuring zero", () => {
  const { control, treatment, report } = regionalComparison();
  for (const sample of report.samples) {
    for (const side of [sample.control.energy, sample.treatment.energy, sample.energy_difference]) {
      side.field_carriers = { nutrient: side.field, trail: null };
    }
  }
  const history = () => viewer.measurementHistory(viewer.matchComparison(report, control, treatment),
    "world", "field_carriers.trail", [{ tick: 10 }]);
  assert.throws(history, /not available/);
  for (const sample of report.samples) {
    for (const side of [sample.control.energy, sample.treatment.energy, sample.energy_difference]) side.field_carriers.trail = 0;
  }
  assert.deepEqual(history().samples.map(sample => [sample.control, sample.treatment, sample.difference]), [[0, 0, 0], [0, 0, 0]]);
});

test("comparison interventions retain session-local duplicate IDs and use shared post-publication frames", () => {
  const command = (published, id = "7") => ({ command: id, tick: published - 1, published });
  const primary = [command(4), command(13, "8")];
  const treatment = [command(7), command(4, "9")];
  const choices = viewer.comparisonInterventions([primary, treatment], [4, 6, 10].map(tick => ({ tick })));
  assert.deepEqual(choices.map(({ side, key, command, frame }) => [side, key, command.command, frame]), [
    [0, "0:0", "7", 0], [1, "1:1", "9", 0], [1, "1:0", "7", 2], [0, "0:1", "8", -1],
  ]);
  assert.deepEqual(viewer.comparisonInterventions([undefined, treatment], []).map(choice => choice.frame), [-1, -1]);
  assert.deepEqual(viewer.comparisonInterventions([primary, undefined], [{ tick: 4 }]).map(choice => choice.side), [0, 0]);
});

// Optional real-browser coverage; the dependency-free data tests above always
// run. Use an existing Playwright installation (also resolved through NODE_PATH).
async function recordingPage(t) {
  let chromium;
  try {
    ({ chromium } = createRequire(import.meta.url)("playwright"));
  } catch (error) {
    if (error.code !== "MODULE_NOT_FOUND") throw error;
    t.skip("Playwright is not installed; browser event checks require an existing Chromium installation.");
    return;
  }
  const [html, script] = await Promise.all([
    readFile(new URL("../public/recording.html", import.meta.url)),
    readFile(new URL("../public/recording.js", import.meta.url)),
  ]);
  const server = createServer((request, response) => {
    const javascript = request.url === "/recording.js";
    response.setHeader("Content-Type", javascript ? "application/javascript" : "text/html");
    response.end(javascript ? script : html);
  });
  server.listen(0, "127.0.0.1");
  await once(server, "listening");
  t.after(() => new Promise(resolve => server.close(resolve)));
  let browser;
  try {
    browser = await chromium.launch({ headless: true, executablePath: process.env.FLIFE_CHROMIUM_EXECUTABLE });
  } catch (error) {
    if (process.env.FLIFE_CHROMIUM_EXECUTABLE || !error.message.includes("Executable doesn't exist")) throw error;
    t.skip("Playwright's Chromium binary is not installed; browser event checks were not run.");
    return;
  }
  t.after(() => browser.close());
  const page = await browser.newPage();
  const errors = [];
  page.on("pageerror", error => errors.push(error.message));
  t.after(() => assert.deepEqual(errors, []));
  await page.goto("http://127.0.0.1:" + server.address().port + "/recording.html");
  return page;
}

async function recordingFolders(t, records) {
  const root = await mkdtemp(join(tmpdir(), "flife-comparison-"));
  t.after(() => rm(root, { recursive: true, force: true }));
  const folders = [];
  for (const [index, record] of records.entries()) {
    const folder = join(root, String(index));
    await mkdir(folder);
    await writeFile(join(folder, "manifest.json"), JSON.stringify(record));
    for (const sample of record.frames) await writeFile(join(folder, sample.file), png);
    folders.push(folder);
  }
  return folders;
}

function browserRecording(base, name, ticks, applied = []) {
  return { ...base, schema: "frankenlife.render-recording.v1", mode: "simulation-time", name,
    start_tick: ticks[0], applied, frames: ticks.map((tick, index) => ({ ...frame, frame: index, tick,
      wall_seconds: index / 60, file: "recording-" + String(index).padStart(6, "0") + ".png" })) };
}

const jsonUpload = (name, value) => ({ name, mimeType: "application/json", buffer: Buffer.from(JSON.stringify(value)) });

async function displayedTick(page, tick) {
  await page.waitForFunction(value => {
    const images = [...document.querySelectorAll(".picture img")];
    return images.length > 0 && images.every(image => image.alt.endsWith(" at tick " + value));
  }, tick);
}

test("browser charts measured recovery, navigates exact shared frames, and labels both branches' interventions", async t => {
  const page = await recordingPage(t);
  if (!page) return;
  const { control, treatment, report } = regionalComparison();
  report.samples.splice(1, 0, { ...structuredClone(report.samples[0]), tick: 7 });
  report.region.samples.splice(1, 0, { ...structuredClone(report.region.samples[0]), tick: 7 });
  const command = published => ({ command: "1", tick: published - 1, published, energy: 1,
    intervention: { kind: "inject-energy" } });
  const records = [browserRecording(control, "Control world", [4, 6, 8, 10], [command(6)]),
    browserRecording(treatment, "Treatment world", [4, 6, 9, 10], [command(7)])];
  const folders = await recordingFolders(t, records);
  await page.locator("#folder").setInputFiles(folders[0]);
  await displayedTick(page, 4);
  await page.locator("#comparison-folder").setInputFiles(folders[1]);
  await page.waitForFunction(() => document.querySelectorAll(".picture img").length === 2);
  await page.locator("#metrics-file").setInputFiles(jsonUpload("comparison.json", report));
  await page.locator("#metrics-panel > summary").click();
  await page.waitForFunction(() => !document.getElementById("measurement-history").hidden);
  assert.equal(await page.locator("#measurement-chart .sample").count(), 3);
  assert.equal(await page.locator('#measurement-chart [data-tick="6"]').count(), 0);
  assert.match(await page.locator("#measurement-availability").textContent(), /not recorded/);
  assert.equal(await page.locator('#measurement-kind option[value="field_carriers.trail"]').count(), 0);
  await page.locator("#measurement-scope").selectOption("region");
  assert.equal(await page.locator("#measurement-kind").inputValue(), "counts.organisms");
  assert.equal(await page.locator('#measurement-chart [data-tick="4"] .control-point').getAttribute("cy"), "24");
  // Hand answer: (1 - 1/3) * 210 + 24 - 4 = 160 SVG pixels.
  assert.ok(Math.abs(Number(await page.locator('#measurement-chart [data-tick="4"] .treatment-point').getAttribute("y")) - 160) < 1e-9);
  await page.locator("#measurement-sample").selectOption("1");
  assert.match(await page.locator("#measurement-values").textContent(), /Tick 7 · control 3 · treatment 1/);
  assert.match(await page.locator("#measurement-values").textContent(), /No shared recorded frame/);
  assert.equal(await page.locator("#show-measurement").isDisabled(), true);
  assert.equal(await page.locator("#tick").inputValue(), "4");
  await page.locator('#measurement-chart [data-tick="10"] .treatment-point').click();
  await displayedTick(page, 10);
  assert.equal(await page.locator("#measurement-chart .current").getAttribute("data-tick"), "10");
  const point = page.locator('#measurement-chart [data-tick="10"]');
  await point.focus();
  await point.press("Home");
  await page.keyboard.press("Enter");
  await displayedTick(page, 4);
  await page.keyboard.press("ArrowRight");
  await page.keyboard.press("Enter");
  assert.equal(await page.locator("#tick").inputValue(), "4");
  assert.match(await page.locator("#measurement-values").textContent(), /Tick 7/);

  await page.locator("#timeline-panel > summary").click();
  const choices = await page.locator("#intervention option").allTextContents();
  assert.equal(choices.length, 2);
  assert.match(choices[0], /^Control · Control world.*#1/);
  assert.match(choices[1], /^Treatment · Treatment world.*#1/);
  await page.locator("#intervention").selectOption("1:0");
  assert.equal(await page.locator("#show-intervention").textContent(), "Show tick 10");
  await page.locator("#show-intervention").click();
  await displayedTick(page, 10);
  await page.locator("#intervention").selectOption("0:0");
  await page.locator("#show-intervention").click();
  await displayedTick(page, 6);
  assert.match(await page.locator("#measurement-position").textContent(), /no measurement at this tick/);
  assert.match(await page.locator("#metrics").textContent(), /No paired measurements at tick 6/);
  const invalid = structuredClone(report);
  invalid.region.samples[0].difference.organisms = 8;
  await page.locator("#metrics-file").setInputFiles(jsonUpload("invalid.json", invalid));
  await page.waitForFunction(() => document.getElementById("metrics-status").textContent.includes("Cannot load report"));
  assert.equal(await page.locator("#measurement-chart .sample").count(), 3);
  assert.equal(await page.locator("#measurement-scope").inputValue(), "region");
  await page.locator("#comparison-picker > summary").click();
  await page.locator("#remove-comparison").click();
  await displayedTick(page, 6);
  assert.equal(await page.locator("#metrics-panel").isHidden(), true);
  assert.equal(await page.locator("#measurement-chart .sample").count(), 0);
  assert.equal(await page.locator("#intervention option").count(), 1);

  // Folder order changes presentation roles, never the scientific series.
  await page.locator("#folder").setInputFiles(folders[1]);
  await displayedTick(page, 4);
  await page.locator("#comparison-folder").setInputFiles(folders[0]);
  await page.waitForFunction(() => document.querySelectorAll(".picture img").length === 2);
  await page.locator("#metrics-file").setInputFiles(jsonUpload("comparison.json", report));
  await page.waitForFunction(() => document.getElementById("primary-name").textContent.startsWith("Treatment"));
  assert.match(await page.locator('#intervention option[value="0:0"]').textContent(), /^Treatment/);
  assert.match(await page.locator('#intervention option[value="1:0"]').textContent(), /^Control/);
  assert.match(await page.locator("#measurement-values").textContent(), /control 3 · treatment 1/);
});

test("browser verifies both Studio timelines independently and ignores a replaced recording's delayed timeline", async t => {
  const page = await recordingPage(t);
  if (!page) return;
  const { control, treatment, report } = regionalComparison();
  const command = (id, published) => ({ command: id, tick: published - 1, published,
    energy: "3ff0000000000000", intervention: { kind: "inject-energy" } });
  const make = (base, name, applied) => {
    const text = JSON.stringify({ record: "end", tick: 10, digest: base.digest, applied }) + "\n";
    const record = browserRecording(base, name, [4, 6, 8, 10]);
    record.schema = "frankenlife.export.v1";
    record.timeline_schema = "frankenlife.timeline.v1";
    record.timeline_sha256 = hash(text);
    record.commands = applied.length;
    record.frames = record.frames.map((frame, index) => ({ ...frame, file: "frame-" + String(index).padStart(6, "0") + ".png" }));
    return { record, upload: { name: name + ".jsonl", mimeType: "application/x-ndjson", buffer: Buffer.from(text) } };
  };
  const primary = make(control, "Control", [command(7, 6)]);
  const secondary = make(treatment, "Treatment", [command(7, 8)]);
  const replacement = make({ ...treatment, digest: "d".repeat(64) }, "Replacement", [command(9, 10)]);
  const folders = await recordingFolders(t, [primary.record, secondary.record, replacement.record]);
  await page.locator("#folder").setInputFiles(folders[0]);
  await displayedTick(page, 4);
  await page.locator("#comparison-folder").setInputFiles(folders[1]);
  await page.waitForFunction(() => document.querySelectorAll(".picture img").length === 2);
  await page.locator("#metrics-file").setInputFiles(jsonUpload("comparison.json", report));
  await page.waitForFunction(() => document.getElementById("primary-name").textContent.startsWith("Control"));
  await page.locator("#timeline-file").setInputFiles(primary.upload);
  await page.waitForFunction(() => document.getElementById("intervention").length === 1);
  await page.locator("#comparison-timeline-file").setInputFiles(primary.upload);
  await page.waitForFunction(() => document.getElementById("comparison-timeline-status").textContent.includes("SHA-256"));
  assert.equal(await page.locator("#intervention option").count(), 1);
  await page.locator("#comparison-timeline-file").setInputFiles(secondary.upload);
  await page.waitForFunction(() => document.getElementById("intervention").length === 2);
  assert.match(await page.locator('#intervention option[value="0:0"]').textContent(), /^Control.*#7/);
  assert.match(await page.locator('#intervention option[value="1:0"]').textContent(), /^Treatment.*#7/);
  await page.locator("#timeline-panel > summary").click();
  await page.locator("#intervention").selectOption("1:0");
  await page.locator("#show-intervention").click();
  await displayedTick(page, 8);

  // Delay only the real selected file's read; its bytes and hash are unchanged.
  await page.evaluate(() => {
    const read = File.prototype.arrayBuffer;
    File.prototype.arrayBuffer = function () {
      if (this.name !== "delayed.jsonl") return read.call(this);
      return new Promise(resolve => { window.releaseTimeline = async () => resolve(await read.call(this)); });
    };
  });
  await page.locator("#comparison-timeline-file").setInputFiles({ ...secondary.upload, name: "delayed.jsonl" });
  await page.waitForFunction(() => typeof window.releaseTimeline === "function");
  await page.locator("#comparison-folder").setInputFiles(folders[2]);
  await page.waitForFunction(() => document.getElementById("comparison-name").textContent.includes("Replacement"));
  await page.locator("#comparison-timeline-file").setInputFiles(replacement.upload);
  await page.waitForFunction(() => document.getElementById("comparison-timeline-status").textContent.includes("Replacement.jsonl"));
  await page.evaluate(async () => { await window.releaseTimeline(); });
  // The valid replacement and the first recording's previously loaded commands survive.
  await page.waitForFunction(() => document.getElementById("intervention").length === 2);
  assert.match(await page.locator('#intervention option[value="0:0"]').textContent(), /^First · Control.*#7/);
  assert.match(await page.locator('#intervention option[value="1:0"]').textContent(), /^Second · Replacement.*#9/);
  assert.match(await page.locator("#comparison-timeline-status").textContent(), /Replacement.jsonl/);
  assert.equal(await page.locator("#measurement-history").isHidden(), true);
});

test("browser handles a single sample, unavailable regions and absent versus zero trail measurements", async t => {
  const page = await recordingPage(t);
  if (!page) return;
  const { control, treatment, report } = regionalComparison();
  report.at = 10;
  report.samples = [report.samples[1]];
  delete report.region;
  for (const side of [report.samples[0].control.energy, report.samples[0].treatment.energy,
    report.samples[0].energy_difference]) side.field_carriers = { nutrient: side.field, trail: null };
  const folders = await recordingFolders(t, [browserRecording(control, "Control", [10]), browserRecording(treatment, "Treatment", [10])]);
  await page.locator("#folder").setInputFiles(folders[0]);
  await displayedTick(page, 10);
  await page.locator("#comparison-folder").setInputFiles(folders[1]);
  await page.waitForFunction(() => document.querySelectorAll(".picture img").length === 2);
  await page.locator("#metrics-file").setInputFiles(jsonUpload("single.json", report));
  await page.locator("#metrics-panel > summary").click();
  await page.waitForFunction(() => !document.getElementById("measurement-history").hidden);
  assert.equal(await page.locator('#measurement-scope option[value="region"]').isDisabled(), true);
  assert.equal(await page.locator("#measurement-chart .sample").count(), 1);
  assert.match(await page.locator("#measurement-note").textContent(), /^1 measured tick/);
  assert.match(await page.locator("#measurement-availability").textContent(), /Trail carrier unavailable/);
  assert.equal(await page.locator('#measurement-kind option[value="field_carriers.trail"]').count(), 0);
  for (const side of [report.samples[0].control.energy, report.samples[0].treatment.energy,
    report.samples[0].energy_difference]) side.field_carriers.trail = 0;
  await page.locator("#metrics-file").setInputFiles(jsonUpload("zero.json", report));
  await page.waitForFunction(() => document.getElementById("metrics-status").textContent.startsWith("zero.json"));
  await page.locator("#measurement-kind").selectOption("field_carriers.trail");
  assert.match(await page.locator("#measurement-values").textContent(), /control 0 · treatment 0 · treatment − control 0/);
  assert.equal(await page.locator("#measurement-chart .control-point").getAttribute("cx"), "386");
  assert.equal(await page.locator("#measurement-chart .control-point").getAttribute("cy"), "234");
  assert.equal(await page.locator("#show-measurement").isDisabled(), false);
});

test("seeks by tick in a long directory export using only the manifest and requested PNGs", async t => {
  const dir = await mkdtemp(join(tmpdir(), "flife-viewer-"));
  t.after(() => rm(dir, { recursive: true, force: true }));
  const frames = Array.from({ length: 32_768 }, (_, index) => ({
    ...frame, frame: index, tick: 20 + 4 * index, wall_seconds: index / 60,
    file: "frame-" + String(index).padStart(6, "0") + ".png",
  }));
  const record = { ...manifest, mode: "simulation-time", frames, end_tick: frames.at(-1).tick };
  const target = 30_000;
  await writeFile(join(dir, "manifest.json"), JSON.stringify(record));
  await writeFile(join(dir, frames[target].file), png);
  const reads = [];
  const directory = {
    async getFileHandle(name) {
      reads.push(name);
      return { async getFile() {
        try {
          return new File([await readFile(join(dir, name))], name);
        } catch (error) {
          if (error.code === "ENOENT") throw new DOMException("No such file", "NotFoundError");
          throw error;
        }
      } };
    },
  };
  const opened = await openRecording(directory);
  assert.deepEqual(reads, ["manifest.json"]);
  const sample = opened.manifest.frames[viewer.frameAtTick(opened.manifest.frames, frames[target].tick - 1)];
  assert.equal(sample.tick, frames[target].tick);
  const image = await verifiedPng(sample, await opened.readFile(sample.file));
  assert.deepEqual(Buffer.from(await image.arrayBuffer()), png);
  assert.deepEqual(reads, ["manifest.json", sample.file]);

  await writeFile(join(dir, sample.file), "changed");
  await assert.rejects(async () => verifiedPng(sample, await opened.readFile(sample.file)), /SHA-256/);
  await assert.rejects(opened.readFile(frames[target + 1].file), /Missing frame-030001.png/);
  assert.deepEqual(reads, ["manifest.json", sample.file, sample.file, frames[target + 1].file]);

  reads.length = 0;
  await writeFile(join(dir, "manifest.json"), JSON.stringify({
    ...record, frames: [{ ...frame, file: "../outside.png" }],
  }));
  await assert.rejects(openRecording(directory), /Invalid frame record/);
  assert.deepEqual(reads, ["manifest.json"]);
});

test("tick seek selects the earliest matching sample in the active clip", () => {
  const frames = [95, 99, 99, 103, 109].map(tick => ({ tick }));
  assert.equal(viewer.frameAtTick(frames, 95), 0);
  assert.equal(viewer.frameAtTick(frames, 99), 1);
  assert.equal(viewer.frameAtTick(frames, 100), 3);
  assert.equal(viewer.frameAtTick(frames, 109), 4);
  for (const invalid of [94, 110, -1, 2 ** 53, 99.5, NaN]) {
    assert.equal(viewer.frameAtTick(frames, invalid), -1);
  }
  const make = ticks => ({ mode: "simulation-time", seconds_per_tick: 1, frames: ticks.map(tick => ({ tick })) });
  const aligned = viewer.alignRecordings(make([4, 6, 8, 10, 12]), make([4, 7, 10, 13]));
  assert.equal(aligned.primary[viewer.frameAtTick(aligned.primary, 6)].tick, 10);
});
