// Classic script so the same two files open directly from an offline package.
"use strict";

const isDigest = (value) => typeof value === "string" && /^[0-9a-f]{64}$/.test(value);
const isCount = (value) => Number.isSafeInteger(value) && value >= 0;

// Local file inputs enumerate the entire folder. Directory handles let us read
// a long export by name, without touching PNGs or walking unrelated subfolders.
async function openRecording(selection) {
  if (typeof selection.getFileHandle === "function") {
    async function readFile(name) {
      try {
        const handle = await selection.getFileHandle(name);
        return await handle.getFile();
      } catch (error) {
        if (error.name === "NotFoundError") throw new Error("Missing " + name + " in this export.");
        throw error;
      }
    }
    return { manifest: await readManifest(await readFile("manifest.json")), readFile };
  }
  const files = new Map();
  for (const file of selection) {
    // Directory pickers include descendants. Only the selected root is the export.
    if (file.webkitRelativePath && file.webkitRelativePath.split("/").length !== 2) continue;
    if (files.has(file.name)) throw new Error("Select the contents of one export folder.");
    files.set(file.name, file);
  }
  const manifestFile = files.get("manifest.json");
  if (!manifestFile) throw new Error("This folder has no manifest.json.");
  return { manifest: await readManifest(manifestFile, name => files.has(name)), readFile: name => files.get(name) };
}

async function readManifest(manifestFile, hasFile) {
  const manifest = JSON.parse(await manifestFile.text());
  const studio = manifest?.schema === "frankenlife.export.v1" &&
    ["live-capture", "simulation-time"].includes(manifest.mode);
  const headless = manifest?.schema === "frankenlife.render-recording.v1" && manifest.mode === "simulation-time";
  if (!studio && !headless) {
    throw new Error("Choose a FrankenLife Studio Cinema export or a flife render --recording folder.");
  }
  if (!Array.isArray(manifest.frames) || !manifest.frames.length) throw new Error("This export contains no frames.");
  if (typeof manifest.name !== "string" || !isCount(manifest.end_tick) ||
      !isDigest(manifest.config_hash) || !isDigest(manifest.digest)) {
    throw new Error("The export has invalid run provenance or an unsupported tick.");
  }
  let lastTime = 0;
  let lastTick = 0;
  const prefix = headless ? "recording-" : "frame-";
  for (const [index, frame] of manifest.frames.entries()) {
    const name = prefix + String(index).padStart(6, "0") + ".png";
    if (!frame || frame.file !== name || !isDigest(frame.sha256) ||
        !isCount(frame.frame) || !isCount(frame.tick) || frame.tick < lastTick || frame.tick > manifest.end_tick ||
        (frame.live != null && !isCount(frame.live)) ||
        !Number.isFinite(frame.wall_seconds) || frame.wall_seconds < lastTime) {
      throw new Error("Invalid frame record at index " + index + ".");
    }
    if (hasFile && !hasFile(name)) throw new Error("Missing " + name + " in this export.");
    lastTick = frame.tick;
    lastTime = frame.wall_seconds;
  }
  if (headless && manifest.applied !== undefined) {
    if (!isCount(manifest.start_tick) || manifest.start_tick > manifest.end_tick || !Array.isArray(manifest.applied)) {
      throw new Error("Invalid applied intervention interval.");
    }
    for (const command of manifest.applied) {
      validateCommand(command, manifest.end_tick);
      if (command.published < manifest.start_tick || !Number.isFinite(command.energy)) {
        throw new Error("Invalid applied intervention in this recording.");
      }
    }
  }
  return manifest;
}

async function sha256(bytes) {
  const sum = new Uint8Array(await crypto.subtle.digest("SHA-256", bytes));
  return Array.from(sum, (byte) => byte.toString(16).padStart(2, "0")).join("");
}

async function verifiedPng(frame, file) {
  const bytes = new Uint8Array(await file.arrayBuffer());
  if (await sha256(bytes) !== frame.sha256) throw new Error(frame.file + " differs from its recorded SHA-256.");
  const signature = [137, 80, 78, 71, 13, 10, 26, 10];
  if (!signature.every((byte, i) => bytes[i] === byte)) throw new Error(frame.file + " is not a PNG.");
  return new Blob([bytes], { type: "image/png" });
}

function validateCommand(command, endTick) {
  const id = command?.command;
  const decimalId = typeof id === "string" && /^(0|[1-9][0-9]{0,19})$/.test(id) &&
    (id.length < 20 || id <= "18446744073709551615");
  if ((!decimalId && !isCount(id)) || !isCount(command.tick) || !isCount(command.published) ||
      command.published < command.tick || command.published > endTick || typeof command.intervention?.kind !== "string") {
    throw new Error("Invalid applied intervention in this recording.");
  }
}

// The command book in the final JSONL record includes commands
// applied before the Studio closed, even if no status notification was drawn.
async function timelineCommands(file, manifest) {
  const bytes = new Uint8Array(await file.arrayBuffer());
  if (await sha256(bytes) !== manifest.timeline_sha256) throw new Error("Timeline SHA-256 differs from this export.");
  // Decode only the end record: a long session can have many camera and draw records.
  let end = bytes.length;
  while (end && [9, 10, 13, 32].includes(bytes[end - 1])) end--;
  const start = bytes.lastIndexOf(10, end - 1) + 1;
  const book = JSON.parse(new TextDecoder().decode(bytes.subarray(start, end)));
  if (book?.record !== "end" || book.tick !== manifest.end_tick || book.digest !== manifest.digest ||
      !Array.isArray(book.applied) || book.applied.length !== manifest.commands) {
    throw new Error("Timeline closing state differs from this export.");
  }
  for (const command of book.applied) {
    validateCommand(command, book.tick);
  }
  return book.applied;
}

// First sample at or after a committed tick, including the first duplicate in
// a live capture. An out-of-clip tick has no corresponding displayed frame.
function frameAtTick(frames, tick) {
  if (!isCount(tick) || !frames.length || tick < frames[0].tick || tick > frames[frames.length - 1].tick) return -1;
  let low = 0, high = frames.length - 1;
  while (low < high) {
    const middle = low + Math.floor((high - low) / 2);
    if (frames[middle].tick < tick) low = middle + 1;
    else high = middle;
  }
  return low;
}

// The inspection center is a fraction of the decoded frame, independent of
// display size or capture camera. Keep the entire viewport over recorded pixels.
const MAX_ZOOM = 8;
function inspectionView(zoom, x = 0.5, y = 0.5) {
  zoom = Math.min(MAX_ZOOM, Math.max(1, zoom));
  const half = 0.5 / zoom;
  const clamp = (center) => Math.min(1 - half, Math.max(half, center));
  return { zoom, x: clamp(x), y: clamp(y) };
}

// Return the latest frame due on the recorded clock. Decoding a large PNG
// can span several presentation times, including equal-time live captures.
function frameDue(frames, current, wallSeconds) {
  let low = current + 1, high = frames.length;
  while (low < high) {
    const middle = low + Math.floor((high - low) / 2);
    if (frames[middle].wall_seconds <= wallSeconds) low = middle + 1;
    else high = middle;
  }
  return low - 1;
}

// A simulation-time export samples committed ticks. Match the exact boundaries
// even when the exports start at different ticks or sample at different strides.
function alignRecordings(first, second) {
  if (first.mode !== "simulation-time" || second.mode !== "simulation-time") {
    throw new Error("Comparison requires two simulation-time exports.");
  }
  if (!Number.isFinite(first.seconds_per_tick) || first.seconds_per_tick <= 0 ||
      first.seconds_per_tick !== second.seconds_per_tick) {
    throw new Error("The recordings need the same positive tick duration.");
  }
  for (const { frames } of [first, second]) {
    if (frames.some((frame, i) => i > 0 && frame.tick <= frames[i - 1].tick)) {
      throw new Error("Comparison requires one sample per recorded tick.");
    }
  }
  const primary = [], comparison = [];
  let i = 0, j = 0;
  while (i < first.frames.length && j < second.frames.length) {
    const left = first.frames[i], right = second.frames[j];
    if (left.tick < right.tick) i++;
    else if (right.tick < left.tick) j++;
    else {
      primary.push(left);
      comparison.push(right);
      i++;
      j++;
    }
  }
  if (!primary.length) throw new Error("The recordings have no sampled tick in common.");
  return { primary, comparison };
}

const metrics = [
  ["counts", "live", "Living organisms"], ["counts", "lineages_alive", "Living lineages"],
  ["counts", "neural_parameters", "Controller parameters"], ["energy", "organisms", "Organism energy"],
  ["energy", "field", "Field energy"], ["energy", "injected", "Cumulative energy injected"],
  ["energy", "dissipated", "Cumulative energy dissipated"],
];
const regionalMetrics = [
  ["counts", "organisms", "Living organisms"], ["counts", "lineages", "Living lineages"],
  ["counts", "cells", "Field cells"], ["energy", "organism_energy", "Organism energy"],
  ["energy", "field_energy", "Field energy"], ["energy", "total_energy", "Total energy"],
];

// New native reports split the existing field total into carrier holdings.
// Native one-carrier reports record trail as null. Zero is a measurement.
function carrierMetrics(tick, observations) {
  const sides = observations.map(energy => energy?.field_carriers);
  if (sides.every(side => side === undefined)) return [];
  if (sides.some(side => !side || typeof side !== "object" || !Object.hasOwn(side, "trail")) ||
      sides.some(side => (side.trail != null) !== (sides[0].trail != null))) {
    throw new Error("Inconsistent field carriers at tick " + tick + ".");
  }
  const measured = [["field_carriers", "nutrient", "Nutrient carrier energy"]];
  if (sides[0].trail != null) measured.push(["field_carriers", "trail", "Trail carrier energy"]);
  return measured;
}

function metricValues(sample, group, key) {
  if (group === "field_carriers") {
    return [sample.control.energy, sample.treatment.energy, sample.energy_difference]
      .map(energy => energy.field_carriers[key]);
  }
  const delta = group === "counts" ? sample.count_difference : sample.energy_difference;
  return [sample.control?.[group]?.[key], sample.treatment?.[group]?.[key], delta?.[key]];
}

function regionalValues(sample, group, key) {
  return [sample.control, sample.treatment, sample.difference]
    .map(side => group === "field_carriers" ? side?.field_carriers?.[key] : side?.[key]);
}

// The native comparison measures one periodic disk at every whole-world
// sample. Keep those observations separate from totals and never interpolate
// an unsampled tick or substitute a whole-world holding for a regional one.
function matchRegion(region, worldSamples) {
  if (region == null) return undefined;
  if (!Array.isArray(region.center) || region.center.length !== 2 ||
      !region.center.every(value => Number.isFinite(value) && value >= 0) ||
      !Number.isFinite(region.radius) || region.radius <= 0 ||
      !Array.isArray(region.samples) || region.samples.length !== worldSamples.length) {
    throw new Error("The report has an invalid region or incomplete regional samples.");
  }
  const samples = new Map();
  const cells = region.samples[0]?.control?.cells;
  let recordedMetrics;
  for (const [i, sample] of region.samples.entries()) {
    if (sample?.tick !== worldSamples[i].tick) {
      throw new Error("Regional samples do not align with the whole-world ticks.");
    }
    const carriers = carrierMetrics(sample.tick, [sample.control, sample.treatment, sample.difference]);
    if (!recordedMetrics) recordedMetrics = regionalMetrics.concat(carriers);
    if (recordedMetrics.length !== regionalMetrics.length + carriers.length) {
      throw new Error("Regional field carriers change across samples.");
    }
    for (const [group, key] of recordedMetrics) {
      const [left, right, difference] = regionalValues(sample, group, key);
      const valid = group === "counts" ? isCount : value => Number.isFinite(value) && value >= 0;
      if (!valid(left) || !valid(right) || !Number.isFinite(difference) || right - left !== difference) {
        throw new Error("Invalid regional measurement at tick " + sample.tick + ".");
      }
    }
    for (const role of ["control", "treatment"]) {
      const side = sample[role], whole = worldSamples[i][role];
      if (side.total_energy !== side.organism_energy + side.field_energy ||
          side.organisms > whole.counts.live || side.lineages > whole.counts.lineages_alive ||
          side.lineages > side.organisms || side.cells !== cells) {
        throw new Error("Inconsistent regional holdings at tick " + sample.tick + ".");
      }
      // Older reports may omit either carrier breakdown. An explicit null
      // means this world has no trail carrier, wherever the disk is placed.
      if (side.field_carriers && whole.energy.field_carriers &&
          (side.field_carriers.trail != null) !== (whole.energy.field_carriers.trail != null)) {
        throw new Error("Regional field carriers differ from the whole world at tick " + sample.tick + ".");
      }
    }
    samples.set(sample.tick, sample);
  }
  return { center: region.center, radius: region.radius, samples, metrics: recordedMetrics };
}

// Native comparisons identify both scientific trajectories at their final tick.
// Configuration hashes alone are shared by many sibling branches.
function matchComparison(report, first, second) {
  if (report?.schema !== "frankenlife.branch-comparison.v1" || report.record !== "comparison" ||
      !Array.isArray(report.timestep) || report.timestep.length !== 2 ||
      !report.timestep.every(n => isCount(n) && n > 0) ||
      report.timestep[0] / report.timestep[1] !== first.seconds_per_tick ||
      first.seconds_per_tick !== second.seconds_per_tick ||
      !isCount(report.at) || !isCount(report.until) || report.at > report.until ||
      !Array.isArray(report.samples) || !report.samples.length || report.samples.length > 4096) {
    throw new Error("Choose a native branch comparison with the recordings’ simulation clock.");
  }
  const matches = (source, recording) => source && report.until === recording.end_tick &&
    isDigest(source.end_digest) && source.end_digest === recording.digest &&
    source.config_hash === recording.config_hash &&
    (recording.run?.tick !== report.at || recording.run.digest === source.start_digest);
  const forward = matches(report.control, first) && matches(report.treatment, second);
  const reversed = matches(report.control, second) && matches(report.treatment, first);
  if (!forward && !reversed) throw new Error("The configurations, final tick or world digests differ from these recordings.");
  if (forward && reversed) throw new Error("The recorded states do not distinguish control from treatment.");
  const samples = new Map();
  let previous = -1;
  let recordedMetrics;
  for (const sample of report.samples) {
    if (!isCount(sample?.tick) || sample.tick < report.at || sample.tick > report.until || sample.tick <= previous) {
      throw new Error("The report has invalid or repeated sample ticks.");
    }
    const carriers = carrierMetrics(sample.tick, [sample.control?.energy, sample.treatment?.energy, sample.energy_difference]);
    if (!recordedMetrics) recordedMetrics = metrics.concat(carriers);
    if (recordedMetrics.length !== metrics.length + carriers.length) throw new Error("Field carriers change across samples.");
    for (const [group, key] of recordedMetrics) {
      const [left, right, difference] = metricValues(sample, group, key);
      const valid = group === "counts" ? isCount : Number.isFinite;
      if (!valid(left) || !valid(right) || !Number.isFinite(difference) || right - left !== difference) {
        throw new Error("Invalid paired measurement at tick " + sample.tick + ".");
      }
    }
    previous = sample.tick;
    samples.set(sample.tick, sample);
  }
  if (!samples.has(report.at) || !samples.has(report.until)) throw new Error("The report is missing an interval endpoint.");
  return { samples, metrics: recordedMetrics, firstIsControl: forward, region: matchRegion(report.region, report.samples) };
}

// Only validated native observations enter a history. Plot coordinates do not
// create observations, and a measurement can open only an exactly shared frame.
function measurementHistory(report, scope, measurement, frames) {
  const region = scope === "region";
  const source = region ? report.region : report;
  const definition = source?.metrics.find(([group, key]) => group + "." + key === measurement);
  if (!definition) throw new Error("This measurement is not available in the selected scope.");
  const [group, key, label] = definition;
  const values = region ? regionalValues : metricValues;
  const samples = Array.from(source.samples.values(), sample => {
    const [control, treatment, difference] = values(sample, group, key);
    const at = frameAtTick(frames, sample.tick);
    return { tick: sample.tick, control, treatment, difference,
      frame: at >= 0 && frames[at].tick === sample.tick ? at : -1 };
  });
  let minimum = 0, maximum = 0;
  for (const { control, treatment } of samples) {
    minimum = Math.min(minimum, control, treatment);
    maximum = Math.max(maximum, control, treatment);
  }
  if (minimum === maximum) maximum = 1;
  // Normalize before subtracting so finite endpoints cannot overflow a span.
  const scale = Math.max(Math.abs(minimum), Math.abs(maximum));
  const low = minimum / scale, span = maximum / scale - low;
  const from = samples[0].tick, until = samples[samples.length - 1].tick;
  for (const sample of samples) {
    sample.x = from === until ? 0.5 : (sample.tick - from) / (until - from);
    sample.controlY = 1 - (sample.control / scale - low) / span;
    sample.treatmentY = 1 - (sample.treatment / scale - low) / span;
  }
  return { label, samples, minimum, maximum, from, until };
}

// Command identities belong to a recording/session, not to the comparison.
// Retain both commands when sibling branches use the same command number.
function comparisonInterventions(lists, frames) {
  return lists.flatMap((commands, side) => (commands ?? []).map((command, index) => ({
    command, side, key: side + ":" + index, frame: frameAtTick(frames, command.published),
  }))).sort((a, b) => a.command.published - b.command.published || a.side - b.side);
}

function startViewer() {
  const byId = (id) => document.getElementById(id);
  const folder = byId("folder"), seek = byId("seek"), play = byId("play");
  const picture = byId("picture"), readout = byId("readout"), status = byId("status");
  const comparisonFolder = byId("comparison-folder"), otherPicture = byId("comparison-picture");
  const tickInput = byId("tick"), tickMessage = byId("tick-message");
  const otherReadout = byId("comparison-readout");
  let recording, other, frames = [], peers = [], displayedUrls = [], index = 0;
  let folderVersion = 0, reportVersion = 0, pairedReport, shownTick;
  const timelineVersions = [0, 0], commandLists = [undefined, undefined];
  let interventions = [];
  let version = 0, loading = false, timer, playing = false, playOrigin = 0;
  let history, historyIndex = 0, historyGroups = [], highlightedSample;

  let view = inspectionView(1), drag;

  function showView(next) {
    view = next;
    const { zoom, x, y } = view;
    for (const pane of [picture, otherPicture]) {
      const image = pane.firstElementChild;
      if (image) {
        image.style.transform = `translate(${(0.5 - x * zoom) * 100}%, ${(0.5 - y * zoom) * 100}%) scale(${zoom})`;
      }
      pane.classList.toggle("zoomed", zoom > 1);
    }
    byId("magnification").textContent = zoom + "×";
    byId("zoom-in").disabled = zoom === MAX_ZOOM;
    byId("zoom-out").disabled = byId("fit").disabled = zoom === 1;
  }

  function pan(dx, dy) {
    showView(inspectionView(view.zoom, view.x + dx / view.zoom, view.y + dy / view.zoom));
  }

  byId("zoom-in").onclick = () => showView(inspectionView(view.zoom * 2, view.x, view.y));
  byId("zoom-out").onclick = () => showView(inspectionView(view.zoom / 2, view.x, view.y));
  byId("fit").onclick = () => showView(inspectionView(1));
  for (const pane of [picture, otherPicture]) {
    pane.onkeydown = (event) => {
      const direction = { ArrowLeft: [-1, 0], ArrowRight: [1, 0], ArrowUp: [0, -1], ArrowDown: [0, 1] }[event.key];
      if (direction && view.zoom > 1 && !event.altKey && !event.ctrlKey && !event.metaKey) {
        event.preventDefault();
        pan(direction[0] / 4, direction[1] / 4);
      }
    };
    pane.onpointerdown = (event) => {
      if (view.zoom === 1 || !event.isPrimary || event.button !== 0) return;
      pane.setPointerCapture(event.pointerId);
      drag = { id: event.pointerId, x: event.clientX, y: event.clientY };
    };
    pane.onpointermove = (event) => {
      if (drag?.id !== event.pointerId) return;
      const bounds = pane.getBoundingClientRect();
      if (bounds.width && bounds.height) {
        pan((drag.x - event.clientX) / bounds.width, (drag.y - event.clientY) / bounds.height);
      }
      drag.x = event.clientX;
      drag.y = event.clientY;
    };
    pane.onlostpointercapture = () => { drag = undefined; };
  }

  function describe(list, pairs) {
    list.replaceChildren();
    for (const [label, value] of pairs) {
      if (value == null) continue;
      const box = document.createElement("div");
      const term = document.createElement("dt"), definition = document.createElement("dd");
      term.textContent = label;
      definition.textContent = value;
      box.append(term, definition);
      list.append(box);
    }
  }

  function measurementTable(title, sample, definitions, values) {
    const table = document.createElement("table");
    table.createCaption().textContent = title;
    const header = table.createTHead().insertRow();
    for (const label of ["Measurement", "Control", "Treatment", "Treatment − control"]) {
      const th = document.createElement("th");
      th.scope = "col";
      th.textContent = label;
      header.append(th);
    }
    const body = table.createTBody();
    for (const [group, key, label] of definitions) {
      const row = body.insertRow();
      const th = document.createElement("th");
      th.scope = "row";
      th.textContent = label;
      row.append(th);
      for (const value of values(sample, group, key)) {
        row.insertCell().textContent = String(value);
      }
    }
    return table;
  }

  function showHistoryPosition() {
    highlightedSample?.classList.remove("current");
    highlightedSample = undefined;
    const at = history?.samples.findIndex(sample => sample.tick === shownTick) ?? -1;
    if (at >= 0) {
      highlightedSample = historyGroups[at];
      highlightedSample.classList.add("current");
    }
    byId("measurement-position").textContent = shownTick === undefined ? "" :
      "Displayed tick " + shownTick + (at < 0 ? " · no measurement at this tick." : " · its measured points are outlined.");
  }

  function selectHistorySample(at, focus = false) {
    if (!history?.samples[at]) return;
    historyGroups[historyIndex]?.setAttribute("tabindex", "-1");
    historyIndex = at;
    historyGroups[at].setAttribute("tabindex", "0");
    if (focus) historyGroups[at].focus();
    byId("measurement-sample").value = String(at);
    const sample = history.samples[at];
    byId("measurement-values").textContent = "Tick " + sample.tick + " · control " + sample.control +
      " · treatment " + sample.treatment + " · treatment − control " + sample.difference + "." +
      (sample.frame < 0 ? " No shared recorded frame at this measured tick." : "");
    byId("show-measurement").disabled = sample.frame < 0;
  }

  function showMeasuredFrame() {
    const sample = history?.samples[historyIndex];
    if (sample?.frame >= 0) { pause(); choose(sample.frame); }
  }

  function drawHistory() {
    if (!pairedReport) return;
    const oldTick = history?.samples[historyIndex]?.tick;
    const scope = byId("measurement-scope").value;
    history = measurementHistory(pairedReport, scope, byId("measurement-kind").value, frames);
    historyGroups = [];
    const area = byId("measurement-chart");
    area.replaceChildren();
    const svgElement = (tag, attributes = {}, text) => {
      const element = document.createElementNS("http://www.w3.org/2000/svg", tag);
      for (const [name, value] of Object.entries(attributes)) element.setAttribute(name, String(value));
      if (text !== undefined) element.textContent = text;
      return element;
    };
    const svg = svgElement("svg", { viewBox: "0 0 720 290", role: "group",
      "aria-label": (scope === "region" ? "Selected region" : "Whole world") + ": " + history.label,
      "aria-describedby": "measurement-note" });
    svg.append(svgElement("line", { x1: 76, x2: 696, y1: 234, y2: 234, class: "axis" }),
      svgElement("line", { x1: 76, x2: 76, y1: 24, y2: 234, class: "axis" }));
    const axisValue = value => String(value).length > 10 ? value.toPrecision(4) : String(value);
    svg.append(svgElement("text", { x: 68, y: 28, "text-anchor": "end" }, axisValue(history.maximum)),
      svgElement("text", { x: 68, y: 238, "text-anchor": "end" }, axisValue(history.minimum)),
      svgElement("text", { x: 76, y: 260 }, history.from),
      svgElement("text", { x: 696, y: 260, "text-anchor": "end" }, history.until),
      svgElement("text", { x: 386, y: 282, "text-anchor": "middle" }, "Simulation tick"));
    const select = byId("measurement-sample");
    select.replaceChildren();
    for (const [index, sample] of history.samples.entries()) {
      const x = 76 + sample.x * 620;
      const controlY = 24 + sample.controlY * 210, treatmentY = 24 + sample.treatmentY * 210;
      const label = "Tick " + sample.tick + ": control " + sample.control + ", treatment " + sample.treatment +
        ", difference " + sample.difference + (sample.frame < 0 ? ". No shared recorded frame." : ". Show recorded frame.");
      const point = svgElement("g", { role: "button", tabindex: "-1", "aria-label": label,
        "data-tick": sample.tick, "data-shared-frame": sample.frame >= 0, class: "sample" });
      point.append(svgElement("title", {}, label),
        svgElement("circle", { cx: x, cy: controlY, r: 12, class: "hit" }),
        svgElement("circle", { cx: x, cy: treatmentY, r: 12, class: "hit" }),
        svgElement("circle", { cx: x, cy: controlY, r: 5, class: "control-point" }),
        svgElement("rect", { x: x - 4, y: treatmentY - 4, width: 8, height: 8, class: "treatment-point" }));
      point.onclick = () => { selectHistorySample(index); showMeasuredFrame(); };
      point.onkeydown = event => {
        const target = { ArrowLeft: index - 1, ArrowRight: index + 1, Home: 0, End: history.samples.length - 1 }[event.key];
        if (target !== undefined) {
          event.preventDefault();
          selectHistorySample(Math.max(0, Math.min(history.samples.length - 1, target)), true);
        } else if (event.key === "Enter" || event.key === " ") {
          event.preventDefault();
          selectHistorySample(index);
          showMeasuredFrame();
        }
      };
      historyGroups.push(point);
      svg.append(point);
      select.add(new Option("Tick " + sample.tick + (sample.frame < 0 ? " · no shared frame" : ""), String(index)));
    }
    area.append(svg);
    const selected = history.samples.findIndex(sample => sample.tick === (oldTick ?? shownTick));
    selectHistorySample(selected < 0 ? 0 : selected);
    byId("measurement-note").textContent = history.samples.length + " measured " +
      (history.samples.length === 1 ? "tick. " : "ticks. ") +
      "Circles are control; squares are treatment. Only recorded observations are plotted; nothing is estimated between them. " +
      "Choose a point to show its shared frame. Use left/right arrows, Home/End, then Enter on the chart, or select a measured tick below.";
    const first = (scope === "region" ? pairedReport.region : pairedReport).samples.values().next().value;
    const carriers = scope === "region" ? first.control.field_carriers : first.control.energy.field_carriers;
    byId("measurement-availability").textContent = !carriers ? "Separate carrier measurements were not recorded." :
      carriers.trail == null ? "Trail carrier unavailable in these worlds; it is not plotted as zero." :
        "Nutrient and trail carrier measurements are available, including measured zero.";
    showHistoryPosition();
  }

  function configureHistory() {
    byId("measurement-history").hidden = !pairedReport;
    if (!pairedReport) {
      history = undefined;
      historyGroups = [];
      byId("measurement-chart").replaceChildren();
      return;
    }
    const scope = byId("measurement-scope");
    scope.options[1].disabled = !pairedReport.region;
    if (!pairedReport.region) scope.value = "world";
    const source = scope.value === "region" ? pairedReport.region : pairedReport;
    const select = byId("measurement-kind"), previous = select.value;
    const label = select.selectedOptions[0]?.textContent;
    select.replaceChildren();
    for (const [group, key, name] of source.metrics) select.add(new Option(name, group + "." + key));
    const same = Array.from(select.options).find(option => option.value === previous || option.textContent === label);
    if (same) select.value = same.value;
    drawHistory();
  }

  byId("measurement-scope").onchange = configureHistory;
  byId("measurement-kind").onchange = drawHistory;
  byId("measurement-sample").onchange = event => selectHistorySample(event.currentTarget.selectedIndex);
  byId("show-measurement").onclick = showMeasuredFrame;

  function showMetrics() {
    const area = byId("metrics");
    area.replaceChildren();
    showHistoryPosition();
    if (!pairedReport || shownTick === undefined) return;
    const sample = pairedReport.samples.get(shownTick);
    if (!sample) {
      area.textContent = "No paired measurements at tick " + shownTick + ".";
      return;
    }
    area.append(measurementTable("Whole world at tick " + shownTick, sample, pairedReport.metrics, metricValues));
    const region = pairedReport.region;
    if (region) {
      const description = document.createElement("p");
      description.textContent = "Periodic disk centered at (" + region.center.join(", ") +
        "), radius " + region.radius + " world units.";
      area.append(description, measurementTable("Selected region at tick " + shownTick,
        region.samples.get(shownTick), region.metrics, regionalValues));
    }
  }

  function clearFrame() {
    shownTick = undefined;
    showMetrics();
    picture.replaceChildren();
    readout.replaceChildren();
    otherPicture.replaceChildren();
    otherReadout.replaceChildren();
    for (const url of displayedUrls) URL.revokeObjectURL(url);
    displayedUrls = [];
  }

  function pause() {
    clearTimeout(timer);
    playing = false;
    play.textContent = "Play";
  }

  function schedule() {
    if (!playing) return;
    if (index === frames.length - 1) { pause(); return; }
    const delay = playOrigin + frames[index + 1].wall_seconds * 1000 - performance.now();
    // setTimeout accepts signed 32-bit milliseconds. Recheck the clock
    // after early or throttled callbacks as well as after a long hold.
    timer = setTimeout(() => {
      if (!playing) return;
      const next = frameDue(frames, index, (performance.now() - playOrigin) / 1000);
      if (next === index) schedule();
      else choose(next);
    }, Math.max(0, Math.min(2 ** 31 - 1, Math.ceil(delay))));
  }

  // Only one file is hashed and decoded at a time. While that runs, scrubs
  // and folder changes supersede the pending display, including its readout.
  async function display() {
    if (loading) return;
    loading = true;
    try {
      while (recording) {
        const request = version;
        const sides = [[recording, frames[index], picture, readout]];
        if (other) sides.push([other, peers[index], otherPicture, otherReadout]);
        const urls = [], images = [];
        try {
          for (const [source, frame] of sides) {
            const file = await source.readFile(frame.file);
            if (version !== request) break;
            const blob = await verifiedPng(frame, file);
            if (version !== request) break;
            const url = URL.createObjectURL(blob);
            urls.push(url);
            const image = new Image();
            image.draggable = false;
            image.alt = source.manifest.name + " at tick " + frame.tick;
            image.src = url;
            await image.decode();
            if (version !== request) break;
            images.push(image);
          }
          if (version !== request) continue;
          // Publish together: a damaged second frame must never appear beside
          // a verified first frame from a different tick.
          clearFrame();
          sides.forEach(([, frame, pane, details], i) => {
            pane.append(images[i]);
            describe(details, [
              ["Frame", frame.frame], ["Tick", frame.tick], ["Simulation seconds", frame.sim_seconds],
              ["Living organisms", frame.live],
              ["Organism mapping", frame.mapping], ["Field mapping", frame.field_mapping],
              ["Camera center", frame.camera_center?.join(", ")], ["Camera zoom", frame.camera_zoom],
            ]);
          });
          shownTick = sides[0][1].tick;
          showMetrics();
          displayedUrls = urls.splice(0);
          showView(view);
          status.textContent = "";
          schedule();
        } catch (error) {
          if (request !== version) continue;
          pause();
          clearFrame();
          status.textContent = "Cannot show frame. " + error.message;
        } finally {
          for (const url of urls) URL.revokeObjectURL(url);
        }
        break;
      }
    } finally {
      loading = false;
    }
  }

  function choose(to, requestedTick) {
    index = to;
    tickInput.value = String(frames[to].tick);
    tickMessage.textContent = requestedTick !== undefined && requestedTick !== frames[to].tick
      ? "Tick " + requestedTick + " was not sampled. The next recorded tick is " + frames[to].tick + "."
      : "";
    seek.value = String(to);
    seek.setAttribute("aria-valuetext", "Frame " + frames[to].frame + ", tick " + frames[to].tick);
    byId("previous").disabled = to === 0;
    byId("next").disabled = to === frames.length - 1;
    version++;
    display();
  }

  function provenance(list, manifest, label) {
    describe(list, [
      ["Recording", label], ["Model", manifest.model], ["Configuration SHA-256", manifest.config_hash],
      ["Seconds per tick", manifest.seconds_per_tick], ["Run end tick", manifest.end_tick], ["Run end digest", manifest.digest],
    ]);
  }

  function sourceLabel(side) {
    const source = side === 0 ? recording : other;
    if (!source) return "";
    const roles = pairedReport ? (pairedReport.firstIsControl ? ["Control", "Treatment"] : ["Treatment", "Control"]) :
      ["First", "Second"];
    return (other ? roles[side] + " · " : "") + source.manifest.name;
  }

  function labelRecordings() {
    for (const [side, [name, details]] of [
      ["primary-name", "provenance"], ["comparison-name", "comparison-provenance"],
    ].entries()) {
      const source = side === 0 ? recording : other;
      if (!source) continue;
      byId(name).textContent = sourceLabel(side);
      provenance(byId(details), source.manifest, other ? sourceLabel(side) : undefined);
    }
    byId("timeline-label").textContent = "Studio timeline for " + sourceLabel(0);
    byId("comparison-timeline-label").textContent = "Studio timeline for " + sourceLabel(1);
    listInterventions();
  }

  function selectIntervention() {
    const selected = interventions[byId("intervention").selectedIndex];
    const at = selected?.frame ?? -1;
    const jump = byId("show-intervention");
    jump.disabled = at < 0;
    if (!selected) return;
    jump.textContent = at < 0 ? "Outside displayed interval" : "Show tick " + frames[at].tick;
  }

  function listInterventions() {
    const select = byId("intervention");
    const previous = select.value;
    select.replaceChildren();
    interventions = comparisonInterventions(commandLists, frames);
    for (const { command, side, key } of interventions) {
      select.add(new Option(sourceLabel(side) + " · " + command.intervention.kind.replaceAll("-", " ") +
        " #" + command.command + " · boundary " + command.tick + " → published tick " + command.published, key));
    }
    if (interventions.some(choice => choice.key === previous)) select.value = previous;
    byId("event-controls").hidden = select.length === 0;
    byId("intervention-status").textContent = commandLists.some(commands => commands !== undefined)
      ? interventions.filter(choice => choice.frame >= 0).length + " of " + interventions.length +
        " loaded interventions in the displayed tick interval. Command numbers belong to their own recording."
      : "";
    selectIntervention();
  }

  function setComparison(next, aligned, tick) {
    pause();
    clearFrame();
    other = next;
    timelineVersions[1]++;
    commandLists[1] = next?.manifest.schema === "frankenlife.render-recording.v1" ? next.manifest.applied : undefined;
    byId("comparison-timeline-status").textContent = "";
    reportVersion++;
    pairedReport = undefined;
    configureHistory();
    byId("metrics-panel").hidden = !next;
    byId("metrics-status").textContent = "";
    frames = next ? aligned.primary : recording.manifest.frames;
    peers = next ? aligned.comparison : [];
    const paired = Boolean(next);
    byId("panels").classList.toggle("paired", paired);
    byId("primary-name").hidden = byId("comparison-panel").hidden = byId("remove-comparison").hidden = !paired;
    byId("name").textContent = paired ? "Recording comparison" : recording.manifest.name;
    byId("summary").textContent = paired ? frames.length + " shared ticks · playback uses the first recording’s clock" :
      recording.manifest.mode + " · " + frames.length + " recorded frames";
    if (!paired) byId("comparison-provenance").replaceChildren();
    byId("comparison-status").textContent = "";
    byId("comparison-picker").hidden = recording.manifest.mode !== "simulation-time";
    seek.max = String(frames.length - 1);
    play.disabled = seek.disabled = frames.length === 1;
    byId("timeline-picker").hidden = recording.manifest.timeline_schema !== "frankenlife.timeline.v1" ||
      !isDigest(recording.manifest.timeline_sha256);
    byId("comparison-timeline-picker").hidden = !next || next.manifest.timeline_schema !== "frankenlife.timeline.v1" ||
      !isDigest(next.manifest.timeline_sha256);
    byId("timeline-panel").hidden = byId("timeline-picker").hidden && byId("comparison-timeline-picker").hidden &&
      commandLists.every(commands => commands === undefined);
    labelRecordings();
    const first = frames[0].tick, last = frames[frames.length - 1].tick;
    tickInput.min = String(first);
    tickInput.max = String(last);
    choose(frameAtTick(frames, Math.min(last, Math.max(first, tick))));
  }

  // File inputs also work when the directory-handle API is absent or denied.
  function bindFolder(input, button, feedback, open) {
    const fallback = input.closest("label");
    input.onchange = () => {
      if (!input.files.length) return;
      const files = Array.from(input.files);
      input.value = "";
      open(files);
    };
    if (typeof window.showDirectoryPicker !== "function") return;
    button.hidden = false;
    fallback.hidden = true;
    button.onclick = async () => {
      const current = folderVersion;
      try {
        const directory = await window.showDirectoryPicker({ mode: "read" });
        if (current === folderVersion) open(directory);
      } catch (error) {
        if (current === folderVersion && error.name !== "AbortError") {
          fallback.hidden = false;
          feedback.textContent = "Directory access is unavailable. Choose the export with the file input.";
        }
      }
    };
  }

  bindFolder(folder, byId("open-folder"), status, async selected => {
    const request = ++folderVersion;
    version++;
    pause();
    clearFrame();
    recording = other = undefined;
    for (const side of [0, 1]) {
      commandLists[side] = undefined;
      timelineVersions[side]++;
    }
    byId("timeline-status").textContent = "";
    drag = undefined;
    showView(inspectionView(1));
    byId("recording").hidden = true;
    status.textContent = "Opening recording…";
    try {
      if (!globalThis.crypto?.subtle) throw new Error("Use HTTPS or open the packaged viewer locally to verify frame hashes.");
      const result = await openRecording(selected);
      if (request !== folderVersion) return;
      recording = result;
      if (result.manifest.schema === "frankenlife.render-recording.v1") commandLists[0] = result.manifest.applied;
      byId("recording").hidden = false;
      setComparison(undefined, undefined, result.manifest.frames[0].tick);
    } catch (error) {
      if (request === folderVersion) status.textContent = "Cannot open recording. " + error.message;
    }
  });

  for (const [side, id] of ["timeline-file", "comparison-timeline-file"].entries()) {
    byId(id).onchange = async event => {
      const input = event.currentTarget, file = input.files[0];
      const source = side === 0 ? recording : other;
      if (!file || !source) return;
      input.value = "";
      const request = ++timelineVersions[side];
      const feedback = byId(side === 0 ? "timeline-status" : "comparison-timeline-status");
      const current = () => request === timelineVersions[side] && source === (side === 0 ? recording : other);
      try {
        const applied = await timelineCommands(file, source.manifest);
        if (!current()) return;
        commandLists[side] = applied;
        feedback.textContent = file.name + " · " + applied.length + " verified interventions.";
        listInterventions();
      } catch (error) {
        if (current()) {
          feedback.textContent = "Cannot load timeline. " + error.message +
            (commandLists[side] ? " The previous timeline is still displayed." : "");
        }
      }
    };
  }
  byId("intervention").onchange = selectIntervention;
  byId("show-intervention").onclick = () => {
    const at = interventions[byId("intervention").selectedIndex]?.frame ?? -1;
    if (at >= 0) { pause(); choose(at); }
  };

  bindFolder(comparisonFolder, byId("open-comparison"), byId("comparison-status"), async selected => {
    if (!recording) return;
    const request = ++folderVersion;
    pause();
    byId("comparison-status").textContent = "Opening comparison…";
    try {
      const result = await openRecording(selected);
      if (request !== folderVersion) return;
      const aligned = alignRecordings(recording.manifest, result.manifest);
      setComparison(result, aligned, frames[index].tick);
    } catch (error) {
      if (request === folderVersion) byId("comparison-status").textContent = "Cannot compare. " + error.message;
    }
  });

  byId("metrics-file").onchange = async event => {
    const input = event.currentTarget, file = input.files[0];
    if (!file || !other) return;
    const request = ++reportVersion;
    const pair = folderVersion;
    input.value = "";
    try {
      const data = JSON.parse(await file.text());
      if (request !== reportVersion || pair !== folderVersion) return;
      const result = matchComparison(data, recording.manifest, other.manifest);
      pairedReport = result;
      labelRecordings();
      configureHistory();
      byId("metrics-status").textContent = file.name + " · " + result.samples.size + " measured ticks";
      showMetrics();
    } catch (error) {
      if (request === reportVersion && pair === folderVersion) {
        byId("metrics-status").textContent = "Cannot load report. " + error.message +
          (pairedReport ? " The prior report is still displayed." : "");
      }
    }
  };

  byId("remove-comparison").onclick = () => {
    folderVersion++;
    setComparison(undefined, undefined, frames[index].tick);
  };
  tickInput.onfocus = pause;
  byId("tick-form").onsubmit = event => {
    event.preventDefault();
    const tick = tickInput.valueAsNumber;
    const to = frameAtTick(frames, tick);
    if (to >= 0) { pause(); choose(to, tick); }
  };
  seek.oninput = () => { pause(); choose(Number(seek.value)); };
  byId("previous").onclick = () => { pause(); choose(index - 1); };
  byId("next").onclick = () => { pause(); choose(index + 1); };
  play.onclick = () => {
    if (playing) { pause(); return; }
    const from = index === frames.length - 1 ? 0 : index;
    playing = true;
    play.textContent = "Pause";
    playOrigin = performance.now() - frames[from].wall_seconds * 1000;
    if (from === index && displayedUrls.length && !loading) schedule();
    else choose(from);
  };
  document.addEventListener("visibilitychange", () => { if (document.hidden) pause(); });
}

if (typeof document !== "undefined") startViewer();
if (typeof module !== "undefined") module.exports = { openRecording, verifiedPng, timelineCommands, frameAtTick, interventionFrame: frameAtTick, inspectionView, frameDue, alignRecordings, matchComparison, regionalValues, measurementHistory, comparisonInterventions };
