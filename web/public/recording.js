// Classic script so the same two files open directly from an offline package.
"use strict";

const isDigest = (value) => typeof value === "string" && /^[0-9a-f]{64}$/.test(value);
const isCount = (value) => Number.isSafeInteger(value) && value >= 0;

async function openRecording(selection) {
  const files = new Map();
  for (const file of selection) {
    // Directory pickers include descendants. Only the selected root is the export.
    if (file.webkitRelativePath && file.webkitRelativePath.split("/").length !== 2) continue;
    if (files.has(file.name)) throw new Error("Select the contents of one export folder.");
    files.set(file.name, file);
  }
  const manifestFile = files.get("manifest.json");
  if (!manifestFile) throw new Error("This folder has no manifest.json.");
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
    if (!files.has(name)) throw new Error("Missing " + name + " in this export.");
    lastTick = frame.tick;
    lastTime = frame.wall_seconds;
  }
  return { manifest, files };
}

async function verifiedPng(frame, file) {
  const bytes = new Uint8Array(await file.arrayBuffer());
  const sum = new Uint8Array(await crypto.subtle.digest("SHA-256", bytes));
  const hex = Array.from(sum, (byte) => byte.toString(16).padStart(2, "0")).join("");
  if (hex !== frame.sha256) throw new Error(frame.file + " differs from its recorded SHA-256.");
  const signature = [137, 80, 78, 71, 13, 10, 26, 10];
  if (!signature.every((byte, i) => bytes[i] === byte)) throw new Error(frame.file + " is not a PNG.");
  return new Blob([bytes], { type: "image/png" });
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

function startViewer() {
  const byId = (id) => document.getElementById(id);
  const folder = byId("folder"), seek = byId("seek"), play = byId("play");
  const picture = byId("picture"), readout = byId("readout"), status = byId("status");
  const comparisonFolder = byId("comparison-folder"), otherPicture = byId("comparison-picture");
  const otherReadout = byId("comparison-readout");
  let recording, other, frames = [], peers = [], displayedUrls = [], index = 0;
  let folderVersion = 0;
  let version = 0, loading = false, timer, playing = false, playOrigin = 0;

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

  function clearFrame() {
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
            const blob = await verifiedPng(frame, source.files.get(frame.file));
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

  function choose(to) {
    index = to;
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

  function setComparison(next, aligned, tick) {
    pause();
    clearFrame();
    other = next;
    frames = next ? aligned.primary : recording.manifest.frames;
    peers = next ? aligned.comparison : [];
    const paired = Boolean(next);
    byId("panels").classList.toggle("paired", paired);
    byId("primary-name").hidden = byId("comparison-panel").hidden = byId("remove-comparison").hidden = !paired;
    byId("primary-name").textContent = "First · " + recording.manifest.name;
    byId("name").textContent = paired ? "Recording comparison" : recording.manifest.name;
    byId("summary").textContent = paired ? frames.length + " shared ticks · playback uses the first recording’s clock" :
      recording.manifest.mode + " · " + frames.length + " recorded frames";
    provenance(byId("provenance"), recording.manifest, paired ? byId("primary-name").textContent : undefined);
    if (paired) {
      byId("comparison-name").textContent = "Second · " + next.manifest.name;
      provenance(byId("comparison-provenance"), next.manifest, byId("comparison-name").textContent);
    } else {
      byId("comparison-provenance").replaceChildren();
    }
    byId("comparison-status").textContent = "";
    byId("comparison-picker").hidden = recording.manifest.mode !== "simulation-time";
    seek.max = String(frames.length - 1);
    play.disabled = seek.disabled = frames.length === 1;
    const at = frames.findIndex(frame => frame.tick >= tick);
    choose(at < 0 ? frames.length - 1 : at);
  }

  folder.onchange = async () => {
    if (!folder.files.length) return;
    const request = ++folderVersion;
    version++;
    const selected = Array.from(folder.files);
    folder.value = "";
    pause();
    clearFrame();
    recording = other = undefined;
    drag = undefined;
    showView(inspectionView(1));
    byId("recording").hidden = true;
    status.textContent = "Opening recording…";
    try {
      if (!globalThis.crypto?.subtle) throw new Error("Use HTTPS or open the packaged viewer locally to verify frame hashes.");
      const result = await openRecording(selected);
      if (request !== folderVersion) return;
      recording = result;
      byId("recording").hidden = false;
      setComparison(undefined, undefined, result.manifest.frames[0].tick);
    } catch (error) {
      if (request === folderVersion) status.textContent = "Cannot open recording. " + error.message;
    }
  };

  comparisonFolder.onchange = async () => {
    if (!recording || !comparisonFolder.files.length) return;
    const request = ++folderVersion;
    const selected = Array.from(comparisonFolder.files);
    comparisonFolder.value = "";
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
  };

  byId("remove-comparison").onclick = () => {
    folderVersion++;
    setComparison(undefined, undefined, frames[index].tick);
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
if (typeof module !== "undefined") module.exports = { openRecording, verifiedPng, inspectionView, frameDue, alignRecordings };
