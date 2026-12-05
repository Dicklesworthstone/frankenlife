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

function startViewer() {
  const byId = (id) => document.getElementById(id);
  const folder = byId("folder"), seek = byId("seek"), play = byId("play");
  const picture = byId("picture"), readout = byId("readout"), status = byId("status");
  let recording, displayedUrl, index = 0;
  let version = 0, loading = false, timer, playing = false, playOrigin = 0;

  let view = inspectionView(1), drag;

  function showView(next) {
    view = next;
    const { zoom, x, y } = view;
    const image = picture.firstElementChild;
    if (image) {
      image.style.transform = `translate(${(0.5 - x * zoom) * 100}%, ${(0.5 - y * zoom) * 100}%) scale(${zoom})`;
    }
    picture.classList.toggle("zoomed", zoom > 1);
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
  picture.onkeydown = (event) => {
    const direction = { ArrowLeft: [-1, 0], ArrowRight: [1, 0], ArrowUp: [0, -1], ArrowDown: [0, 1] }[event.key];
    if (direction && view.zoom > 1 && !event.altKey && !event.ctrlKey && !event.metaKey) {
      event.preventDefault();
      pan(direction[0] / 4, direction[1] / 4);
    }
  };
  picture.onpointerdown = (event) => {
    if (view.zoom === 1 || !event.isPrimary || event.button !== 0) return;
    picture.setPointerCapture(event.pointerId);
    drag = { id: event.pointerId, x: event.clientX, y: event.clientY };
  };
  picture.onpointermove = (event) => {
    if (drag?.id !== event.pointerId) return;
    const bounds = picture.getBoundingClientRect();
    if (bounds.width && bounds.height) {
      pan((drag.x - event.clientX) / bounds.width, (drag.y - event.clientY) / bounds.height);
    }
    drag.x = event.clientX;
    drag.y = event.clientY;
  };
  picture.onlostpointercapture = () => { drag = undefined; };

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
    if (displayedUrl) URL.revokeObjectURL(displayedUrl);
    displayedUrl = undefined;
  }

  function pause() {
    clearTimeout(timer);
    playing = false;
    play.textContent = "Play";
  }

  function schedule() {
    if (!playing) return;
    const frames = recording.manifest.frames;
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
        const frames = recording.manifest.frames, frame = frames[index];
        let url;
        try {
          const blob = await verifiedPng(frame, recording.files.get(frame.file));
          if (request !== version) continue;
          url = URL.createObjectURL(blob);
          const image = new Image();
          image.draggable = false;
          image.alt = "Recorded world at tick " + frame.tick;
          image.src = url;
          await image.decode();
          if (request !== version) continue;
          clearFrame();
          picture.append(image);
          showView(view);
          displayedUrl = url;
          url = undefined;
          describe(readout, [
            ["Frame", frame.frame], ["Tick", frame.tick], ["Simulation seconds", frame.sim_seconds],
            ["Living organisms", frame.live],
            ["Organism mapping", frame.mapping], ["Field mapping", frame.field_mapping],
            ["Camera center", frame.camera_center?.join(", ")], ["Camera zoom", frame.camera_zoom],
          ]);
          status.textContent = "";
          schedule();
        } catch (error) {
          if (request !== version) continue;
          pause();
          clearFrame();
          status.textContent = "Cannot show frame. " + error.message;
        } finally {
          if (url) URL.revokeObjectURL(url);
        }
        break;
      }
    } finally {
      loading = false;
    }
  }

  function choose(to) {
    const frames = recording.manifest.frames;
    index = to;
    seek.value = String(to);
    seek.setAttribute("aria-valuetext", "Frame " + frames[to].frame + ", tick " + frames[to].tick);
    byId("previous").disabled = to === 0;
    byId("next").disabled = to === frames.length - 1;
    version++;
    display();
  }

  folder.onchange = async () => {
    const request = ++version;
    const selected = Array.from(folder.files);
    folder.value = "";
    pause();
    clearFrame();
    recording = undefined;
    drag = undefined;
    showView(inspectionView(1));
    byId("recording").hidden = true;
    status.textContent = "Opening recording…";
    try {
      if (!globalThis.crypto?.subtle) throw new Error("Use HTTPS or open the packaged viewer locally to verify frame hashes.");
      const result = await openRecording(selected);
      if (request !== version) return;
      recording = result;
      const manifest = result.manifest;
      byId("name").textContent = manifest.name;
      byId("summary").textContent = manifest.mode + " · " + manifest.frames.length + " recorded frames";
      describe(byId("provenance"), [
        ["Model", manifest.model], ["Configuration SHA-256", manifest.config_hash],
        ["Run end tick", manifest.end_tick], ["Run end digest", manifest.digest],
      ]);
      seek.max = String(manifest.frames.length - 1);
      play.disabled = seek.disabled = manifest.frames.length === 1;
      byId("recording").hidden = false;
      choose(0);
    } catch (error) {
      if (request === version) status.textContent = "Cannot open recording. " + error.message;
    }
  };
  seek.oninput = () => { pause(); choose(Number(seek.value)); };
  byId("previous").onclick = () => { pause(); choose(index - 1); };
  byId("next").onclick = () => { pause(); choose(index + 1); };
  play.onclick = () => {
    if (playing) { pause(); return; }
    const frames = recording.manifest.frames;
    const from = index === frames.length - 1 ? 0 : index;
    playing = true;
    play.textContent = "Pause";
    playOrigin = performance.now() - frames[from].wall_seconds * 1000;
    if (from === index && displayedUrl && !loading) schedule();
    else choose(from);
  };
  document.addEventListener("visibilitychange", () => { if (document.hidden) pause(); });
}

if (typeof document !== "undefined") startViewer();
if (typeof module !== "undefined") module.exports = { openRecording, verifiedPng, inspectionView, frameDue };
