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
  if (manifest?.schema !== "frankenlife.export.v1" ||
      !["live-capture", "simulation-time"].includes(manifest.mode)) {
    throw new Error("Choose a FrankenLife Studio Cinema export.");
  }
  if (!Array.isArray(manifest.frames) || !manifest.frames.length) throw new Error("This export contains no frames.");
  if (typeof manifest.name !== "string" || !isCount(manifest.end_tick) ||
      !isDigest(manifest.config_hash) || !isDigest(manifest.digest)) {
    throw new Error("The export has invalid run provenance or an unsupported tick.");
  }
  let lastTime = 0;
  let lastTick = 0;
  for (const [index, frame] of manifest.frames.entries()) {
    const name = "frame-" + String(index).padStart(6, "0") + ".png";
    if (!frame || frame.file !== name || !isDigest(frame.sha256) ||
        !isCount(frame.frame) || !isCount(frame.tick) || frame.tick < lastTick || frame.tick > manifest.end_tick ||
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

function startViewer() {
  const byId = (id) => document.getElementById(id);
  const folder = byId("folder"), seek = byId("seek"), play = byId("play");
  const picture = byId("picture"), readout = byId("readout"), status = byId("status");
  let recording, displayedUrl, index = 0;
  let version = 0, loading = false, timer, playing = false, playOrigin = 0;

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
          image.alt = "Recorded world at tick " + frame.tick;
          image.src = url;
          await image.decode();
          if (request !== version) continue;
          clearFrame();
          picture.append(image);
          displayedUrl = url;
          url = undefined;
          describe(readout, [
            ["Frame", frame.frame], ["Tick", frame.tick], ["Simulation seconds", frame.sim_seconds],
            ["Organism mapping", frame.mapping], ["Field mapping", frame.field_mapping],
            ["Camera center", frame.camera_center?.join(", ")], ["Camera zoom", frame.camera_zoom],
          ]);
          status.textContent = "";
          if (playing && index < frames.length - 1) {
            const due = playOrigin + frames[index + 1].wall_seconds * 1000;
            timer = setTimeout(() => choose(index + 1), Math.max(0, due - performance.now()));
          } else {
            pause();
          }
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
        ["Replay end tick", manifest.end_tick], ["Replay end digest", manifest.digest],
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
    choose(from);
  };
  document.addEventListener("visibilitychange", () => { if (document.hidden) pause(); });
}

if (typeof document !== "undefined") startViewer();
if (typeof module !== "undefined") module.exports = { openRecording, verifiedPng };
