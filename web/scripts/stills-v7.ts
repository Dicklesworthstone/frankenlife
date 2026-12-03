// Render curated 1440x1440 Version 7 ("Overdamped Equivariant Particle-NCA") stills
// from evolved Checkpoint v10 (`FLV7FILE`) snapshots using Apple Silicon Metal 3.0
// (`flife v7 render-epoch`, INV-09 pure read-only).
//
// Reads a JSON spec file describing each still (checkpoint path, camera center/zoom,
// render style/color/exposure, caption, group), renders PNG -> high-quality JPEG
// (`-q:v 2`) inside `--work`, and only when `--publish true` is passed copies the
// SHA-256-named JPEGs into `web/public/media/` and emits `web/lib/v7-stills.json`.
// This guarantees `web/public/media/` never receives uninspected preview files.

import { spawnSync } from "node:child_process";
import { createHash } from "node:crypto";
import { copyFileSync, mkdirSync, readFileSync, statSync, writeFileSync } from "node:fs";
import { join, resolve } from "node:path";
import { fileURLToPath } from "node:url";

import { ASSET_LIMIT } from "./media-options";

const WEB = fileURLToPath(new URL("..", import.meta.url));
const REPO = resolve(WEB, "..");
const PUBLIC_MEDIA = join(WEB, "public", "media");

function run(cmd: string, args: string[], cwd = REPO): string {
  const res = spawnSync(cmd, args, {
    cwd,
    encoding: "utf8",
    maxBuffer: 1 << 27,
    stdio: ["ignore", "pipe", "inherit"],
  });
  if (res.error) throw new Error(`${cmd}: ${res.error.message}`);
  if (res.status !== 0) throw new Error(`${cmd} ${args.join(" ")} exited with ${res.status}`);
  return res.stdout ?? "";
}

function sha256File(path: string): string {
  return createHash("sha256").update(readFileSync(path)).digest("hex");
}

function parseArgs(argv: readonly string[]): Record<string, string> {
  const out: Record<string, string> = {};
  for (let i = 0; i < argv.length; i += 2) {
    const k = argv[i];
    const v = argv[i + 1];
    if (!k?.startsWith("--") || v === undefined) throw new Error(`bad args near ${k}`);
    out[k.slice(2)] = v;
  }
  return out;
}

type StillSpec = {
  id: string;
  group: "flagship" | "g9";
  label: string;
  caption: string;
  preset: string;
  model: string;
  seed: number;
  grid: number;
  ckpt: string;
  center: [number, number];
  zoom: number;
  style: string;
  color: string;
  exposure: number;
  size?: number;
  command: string;
};

type SpecFile = {
  report: string;
  hardware?: string;
  stills: StillSpec[];
};

const args = parseArgs(process.argv.slice(2));
const specPath = resolve(args.spec ?? (() => { throw new Error("--spec required"); })());
const work = resolve(args.work ?? (() => { throw new Error("--work required"); })());
const defaultTargetDir = process.env.CARGO_TARGET_DIR ?? join(REPO, "target");
const flife = resolve(args.flife ?? join(defaultTargetDir, "release", "flife"));
const publish = args.publish === "true";
const revision = args.revision ?? run("git", ["rev-parse", "HEAD"]).trim();

const spec = JSON.parse(readFileSync(specPath, "utf8")) as SpecFile;
const hardware = spec.hardware ?? "Apple M5 Ultra Metal 3.0";

mkdirSync(work, { recursive: true });
mkdirSync(PUBLIC_MEDIA, { recursive: true });

const emitted = [];
for (const entry of spec.stills) {
  const sz = entry.size ?? 1440;
  const pngTmp = join(work, `${entry.id}.png`);
  const jpgTmp = join(work, `${entry.id}.jpg`);

  const outText = run(flife, [
    "v7",
    "render-epoch",
    resolve(entry.ckpt),
    "--out",
    pngTmp,
    "--size",
    String(sz),
    "--center",
    `${entry.center[0]},${entry.center[1]}`,
    "--zoom",
    String(entry.zoom),
    "--style",
    entry.style,
    "--color",
    entry.color,
    "--exposure",
    String(entry.exposure),
  ]);
  const rec = JSON.parse(outText.trim().split("\n").pop() ?? "{}") as {
    tick?: number;
    live?: number;
    population?: number;
  };
  const tick = Number(rec.tick ?? 0);
  const live = Number(rec.live ?? rec.population ?? 0);

  run("ffmpeg", ["-y", "-loglevel", "warning", "-i", pngTmp, "-q:v", "2", jpgTmp]);
  const sha = sha256File(jpgTmp);
  const bytes = statSync(jpgTmp).size;
  if (bytes > ASSET_LIMIT) throw new Error(`${entry.id} exceeds 25 MiB: ${bytes}`);
  const fileName = `${entry.id}-${sha.slice(0, 12)}.jpg`;
  if (publish) copyFileSync(jpgTmp, join(PUBLIC_MEDIA, fileName));

  emitted.push({
    id: entry.id,
    group: entry.group,
    label: entry.label,
    caption: entry.caption,
    preset: entry.preset,
    model: entry.model,
    seed: entry.seed,
    grid: entry.grid,
    tick,
    live,
    zoom: entry.zoom,
    hardware,
    command: entry.command,
    width: sz,
    height: sz,
    src: `/media/${fileName}`,
    sha256: sha,
    bytes,
  });
  console.error(
    `[stills-v7] ${entry.id}: tick=${tick} live=${live} zoom=${entry.zoom}x bytes=${(bytes / 1e3).toFixed(0)}KB (${fileName})`,
  );
}

const manifest = {
  schema: "frankenlife.website-v7-stills.v1",
  revision,
  jpeg: ["-q:v", "2"],
  report: spec.report,
  stills: emitted,
};

const outManifest = publish ? join(WEB, "lib", "v7-stills.json") : join(work, "v7-stills.manifest.json");
writeFileSync(outManifest, `${JSON.stringify(manifest, null, 2)}\n`);
console.error(`[stills-v7] DONE (publish=${publish}): ${emitted.length} stills -> ${outManifest}`);
