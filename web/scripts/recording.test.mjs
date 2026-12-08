import assert from "node:assert/strict";
import { createHash } from "node:crypto";
import { mkdtemp, readFile, rm, writeFile } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { test } from "node:test";
import viewer from "../public/recording.js";

const { openRecording, verifiedPng } = viewer;
const png = Buffer.from("iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mP8/x8AAusB9Y9Zl1sAAAAASUVORK5CYII=", "base64");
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
