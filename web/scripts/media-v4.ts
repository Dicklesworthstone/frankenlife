// Produce a cinema-grade 4K60 + 1080p60 website film from an evolved Version 4
// Checkpoint v6 (`FLV4CK06`) + `.v4epoch` sequence:
// - Either steps N ticks locally on Apple Metal (`flife v4 run --backend metal`) OR
//   ingests a pre-captured Dual-4090 CUDA `.v4epoch` directory + start/end checkpoints
//   (`--epochs-dir` + `--out-ckpt` + `--skip-sim true`).
// - Verifies authoritative opening & closing SHA-256 digests via `flife v4 parity`.
// - Runs `director.ts` on a 256x256 whole-world preview with a LONG zoomed-out 1x
//   opening dwell (45% of the film!) before smoothstep-eased macro zooms down to
//   microscopic Voronoi polygonal tissue resolution.
// - Renders all frames in parallel at 2160x2160 via `flife v4 batch-render --style multiscale --camera`.
// - Encodes BT.709 H.264 4K60 desktop + 1080p60 mobile MP4s into `web/media-r2/`,
//   writes AVIF/JPEG posters + 1200x630 social card into `web/public/media/`, and
//   emits `web/lib/films/<id>.json`.

import { spawnSync } from "node:child_process";
import { createHash } from "node:crypto";
import { copyFileSync, existsSync, mkdirSync, readFileSync, statSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join, resolve } from "node:path";
import { fileURLToPath } from "node:url";

import {
  type CameraKey,
  DIRECTOR_RULE,
  type DirectorOptions,
  activities,
  cardFrame,
  direct,
  luminance,
} from "./director";
import {
  ASSET_LIMIT,
  SOCIAL_CROP_VF,
  buildPosterAvifArgs,
  buildWebEncodeArgs,
} from "./media-options";

const WEB = fileURLToPath(new URL("..", import.meta.url));
const REPO = resolve(WEB, "..");
const PUBLIC_MEDIA = join(WEB, "public", "media");
const FILM_STORE = join(WEB, "media-r2");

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

const args = parseArgs(process.argv.slice(2));
const filmId = args.film ?? (() => { throw new Error("--film required"); })();
const defaultTargetDir = process.env.CARGO_TARGET_DIR ?? join(REPO, "target");
const flife = resolve(args.flife ?? join(defaultTargetDir, "release", "flife"));
const inCkpt = resolve(args["in-ckpt"] ?? (() => { throw new Error("--in-ckpt required"); })());
const configRel = args.config ?? (() => { throw new Error("--config required (repo-relative TOML path)"); })();
const work = resolve(args.work ?? join(tmpdir(), "frankenlife-v4-films", filmId));
const ticks = Number(args.ticks ?? "4500");
const every = Number(args.every ?? "3");
const size = Number(args.size ?? "2160");
const smallSize = Number(args.small ?? "1080");
const fps = Number(args.fps ?? "60");
const crf = Number(args.crf ?? "29");
const smallCrf = Number(args["small-crf"] ?? "25");
const aura = args.aura ?? "0.0";
const style = args.style ?? "multiscale";
const zooms = (args.zooms ?? "4.5,14.0").split(",").map(Number);
const openFrac = Number(args["open-frac"] ?? "0.45");
const threads = args.threads ?? "28";
const skipSim = args["skip-sim"] === "true";
const controllers = args.controllers ?? (skipSim ? "cuda" : "metal");

mkdirSync(work, { recursive: true });
mkdirSync(PUBLIC_MEDIA, { recursive: true });
mkdirSync(FILM_STORE, { recursive: true });

const epochsDir = resolve(args["epochs-dir"] ?? join(work, "epochs"));
const previewDir = join(work, "preview");
const framesDir = join(work, "frames_4k");
const outCkpt = resolve(args["out-ckpt"] ?? join(work, "end.ckpt"));
const framesJsonPath = join(work, "frames_4k.json");
const previewJsonPath = join(work, "preview.json");
const cameraPathFile = join(work, "camera_v4.json");

const configFull = join(REPO, configRel);
const configText = readFileSync(configFull, "utf8");
const parsedCfg = Bun.TOML.parse(configText) as Record<string, unknown>;
const worldCfg = parsedCfg.world as Record<string, number>;
const popCfg = parsedCfg.population as Record<string, number>;
const extent: [number, number] = [Number(worldCfg.width), Number(worldCfg.height)];

const valJson = JSON.parse(run(flife, ["validate", configFull]).trim().split("\n").pop() ?? "{}");
const configHash: string = String(valJson.config_hash ?? sha256File(configFull));

// 1. Step locally on Apple Metal unless pre-captured CUDA epochs + end ckpt are provided
if (!skipSim || !existsSync(outCkpt)) {
  console.error(`[media-v4:${filmId}] Stepping ${ticks} ticks (every ${every}) on Apple Metal -> ${epochsDir}`);
  mkdirSync(epochsDir, { recursive: true });
  run(flife, [
    "v4",
    "run",
    inCkpt,
    "--backend",
    "metal",
    "--ticks",
    String(ticks),
    "--every",
    "1000",
    "--epoch-dir",
    epochsDir,
    "--render-every",
    String(every),
    "--out-ckpt",
    outCkpt,
  ]);
}

// Authoritative SHA-256 digests of start & end checkpoints via `flife v4 parity`
const parityRaw = run(flife, ["v4", "parity", inCkpt, outCkpt]).trim().split("\n").pop() ?? "{}";
const parity = JSON.parse(parityRaw) as {
  tick_a: number;
  tick_b: number;
  digest_a: string;
  digest_b: string;
};
const stripPrefix = (d: string) => d.replace(/^sha256:/, "");
const fromDigest = stripPrefix(parity.digest_a);
const toDigest = stripPrefix(parity.digest_b);
console.error(
  `[media-v4:${filmId}] Verified digests: tick ${parity.tick_a} (${fromDigest.slice(0, 12)}) -> tick ${parity.tick_b} (${toDigest.slice(0, 12)})`,
);

// 2. Render fast 256x256 whole-world preview frames for `director.ts`
console.error(`[media-v4:${filmId}] Rendering 256x256 whole-world preview (${threads} threads)`);
run(flife, [
  "v4",
  "batch-render",
  epochsDir,
  "--out-dir",
  previewDir,
  "--size",
  "256",
  "--zoom",
  "1.0",
  "--style",
  style,
  "--aura",
  "0.0",
  "--threads",
  threads,
  "--frames-json",
  previewJsonPath,
]);

type FrameRec = { frame: number; tick: number; live: number; center: [number, number]; zoom: number };
const previewMeta = JSON.parse(readFileSync(previewJsonPath, "utf8")) as FrameRec[];
const frameCount = previewMeta.length;
if (frameCount === 0) throw new Error(`no frames rendered from ${epochsDir}`);
const frameTicks = previewMeta.map((r) => r.tick);
console.error(`[media-v4:${filmId}] Running director.ts activity tracker across ${frameCount} preview frames`);

const lumMaps = previewMeta.map((r) => luminance(join(previewDir, `frame_${String(r.frame).padStart(6, "0")}.png`)));
const actMaps = activities(lumMaps);

// Long opening dwell (45% of film!) on the zoomed-out 1x whole world, followed by
// smoothstep-eased macro zooms into the highest-activity emergent colonies, then return to 1x!
const dirOptions: DirectorOptions = {
  opening: Math.round(frameCount * openFrac),
  transition: Math.round(frameCount * 0.05),
  dwell: Math.round(frameCount * 0.14),
  closing: Math.round(frameCount * 0.09),
  zooms,
};
const directorKeysDown: CameraKey[] = direct(frameTicks, actMaps, extent, dirOptions);
// Convert director's image-top-down Y coordinate to cellular.rs's world-bottom-up Y coordinate
const cameraKeysV4: CameraKey[] = directorKeysDown.map((k) => ({
  tick: k.tick,
  center: [Number(k.center[0].toFixed(4)), Number((extent[1] - k.center[1]).toFixed(4))],
  zoom: Number(k.zoom.toFixed(4)),
}));
writeFileSync(cameraPathFile, `${JSON.stringify({ keys: cameraKeysV4 }, null, 2)}\n`);
console.error(`[media-v4:${filmId}] Camera keys (${cameraKeysV4.length}): ${JSON.stringify(cameraKeysV4)}`);

// 3. Render full 2160x2160 Voronoi cellular frames along the smoothstep camera path
console.error(`[media-v4:${filmId}] Rendering ${frameCount} frames at ${size}x${size} (${threads} threads)`);
run(flife, [
  "v4",
  "batch-render",
  epochsDir,
  "--out-dir",
  framesDir,
  "--size",
  String(size),
  "--style",
  style,
  "--aura",
  aura,
  "--camera",
  cameraPathFile,
  "--threads",
  threads,
  "--frames-json",
  framesJsonPath,
]);
const frameMeta = JSON.parse(readFileSync(framesJsonPath, "utf8")) as FrameRec[];

// 4. Encode 4K60 web MP4 + 1080p60 mobile MP4 (BT.709 +faststart + 1s GOP)
const pattern = join(framesDir, "frame_%06d.png");
const desktopEncode = buildWebEncodeArgs(crf, fps);
const desktopTmp = join(work, `${filmId}-desktop.mp4`);
console.error(`[media-v4:${filmId}] Encoding ${size}x${size}@${fps}fps web MP4 (CRF ${crf})`);
run("ffmpeg", ["-y", "-loglevel", "warning", "-framerate", String(fps), "-i", pattern, ...desktopEncode, desktopTmp]);

const desktopSha = sha256File(desktopTmp);
const desktopBytes = statSync(desktopTmp).size;
const desktopName = `${filmId}-${desktopSha.slice(0, 12)}.mp4`;
copyFileSync(desktopTmp, join(FILM_STORE, desktopName));

const smallEncode = buildWebEncodeArgs(smallCrf, fps, [smallSize, smallSize]);
const smallTmp = join(work, `${filmId}-small.mp4`);
console.error(`[media-v4:${filmId}] Encoding ${smallSize}x${smallSize}@${fps}fps mobile MP4 (CRF ${smallCrf})`);
run("ffmpeg", ["-y", "-loglevel", "warning", "-framerate", String(fps), "-i", pattern, ...smallEncode, smallTmp]);

const smallSha = sha256File(smallTmp);
const smallBytes = statSync(smallTmp).size;
const smallName = `${filmId}-small-${smallSha.slice(0, 12)}.mp4`;
copyFileSync(smallTmp, join(FILM_STORE, smallName));

// 5. Posters (JPEG + desktop AVIF + mobile AVIF) & 1200x630 social card
const posterSrcPng = join(framesDir, "frame_000000.png");
const posterJpgTmp = join(work, `${filmId}-poster.jpg`);
run("ffmpeg", ["-y", "-loglevel", "error", "-i", posterSrcPng, "-q:v", "2", posterJpgTmp]);
const posterSha = sha256File(posterJpgTmp);
const posterBytes = statSync(posterJpgTmp).size;
const posterName = `${filmId}-poster-${posterSha.slice(0, 12)}.jpg`;
copyFileSync(posterJpgTmp, join(PUBLIC_MEDIA, posterName));

const desktopAvifArgs = buildPosterAvifArgs([size, size]);
const desktopAvifTmp = join(work, `${filmId}-poster.avif`);
run("ffmpeg", ["-y", "-loglevel", "error", "-i", posterJpgTmp, ...desktopAvifArgs, desktopAvifTmp]);
const desktopAvifSha = sha256File(desktopAvifTmp);
const desktopAvifBytes = statSync(desktopAvifTmp).size;
const desktopAvifName = `${filmId}-poster-${desktopAvifSha.slice(0, 12)}.avif`;
copyFileSync(desktopAvifTmp, join(PUBLIC_MEDIA, desktopAvifName));

const smallAvifArgs = buildPosterAvifArgs([smallSize, smallSize]);
const smallAvifTmp = join(work, `${filmId}-poster-small.avif`);
run("ffmpeg", ["-y", "-loglevel", "error", "-i", posterJpgTmp, ...smallAvifArgs, smallAvifTmp]);
const smallAvifSha = sha256File(smallAvifTmp);
const smallAvifBytes = statSync(smallAvifTmp).size;
const smallAvifName = `${filmId}-poster-small-${smallAvifSha.slice(0, 12)}.avif`;
copyFileSync(smallAvifTmp, join(PUBLIC_MEDIA, smallAvifName));

const socialIdx = cardFrame(cameraKeysV4, frameTicks);
const socialSrcPng = join(framesDir, `frame_${String(socialIdx).padStart(6, "0")}.png`);
const socialTmp = join(work, `${filmId}-social.jpg`);
run("ffmpeg", ["-y", "-loglevel", "error", "-i", socialSrcPng, "-vf", SOCIAL_CROP_VF, "-q:v", "3", socialTmp]);
const socialSha = sha256File(socialTmp);
const socialBytes = statSync(socialTmp).size;
const socialName = `${filmId}-social-${socialSha.slice(0, 12)}.jpg`;
copyFileSync(socialTmp, join(PUBLIC_MEDIA, socialName));

if (
  posterBytes > ASSET_LIMIT ||
  desktopAvifBytes > ASSET_LIMIT ||
  smallAvifBytes > ASSET_LIMIT ||
  socialBytes > ASSET_LIMIT
) {
  throw new Error(`static asset exceeds Cloudflare 25 MiB limit`);
}

const revision = run("git", ["rev-parse", "HEAD"]).trim();
const flifeSha = sha256File(flife);

const manifest = {
  schema: "frankenlife.website-media.v1",
  id: filmId,
  video: {
    src: `/media/${desktopName}`,
    sha256: desktopSha,
    bytes: desktopBytes,
    width: size,
    height: size,
    fps,
    frames: frameCount,
    encode: desktopEncode,
    small: {
      src: `/media/${smallName}`,
      sha256: smallSha,
      bytes: smallBytes,
      width: smallSize,
      height: smallSize,
      encode: smallEncode,
    },
  },
  poster: {
    src: `/media/${posterName}`,
    sha256: posterSha,
    bytes: posterBytes,
    frame: 0,
    avif: {
      src: `/media/${desktopAvifName}`,
      sha256: desktopAvifSha,
      bytes: desktopAvifBytes,
      width: size,
      height: size,
      encode: desktopAvifArgs,
    },
    small: {
      src: `/media/${smallAvifName}`,
      sha256: smallAvifSha,
      bytes: smallAvifBytes,
      width: smallSize,
      height: smallSize,
      encode: smallAvifArgs,
    },
  },
  social: {
    src: `/media/${socialName}`,
    sha256: socialSha,
    bytes: socialBytes,
    width: 1200,
    height: 630,
    frame: socialIdx,
  },
  world: {
    preset: configRel,
    name: String(parsedCfg.name),
    config_hash: configHash,
    seed: Number(parsedCfg.seed),
    founders: Number(popCfg.initial_count),
    grid: [Number(worldCfg.grid_width), Number(worldCfg.grid_height)],
    torus: extent,
    timestep: [Number(worldCfg.tick_numerator), Number(worldCfg.tick_denominator)],
    model: String(parsedCfg.model),
    from: { tick: parity.tick_a, digest: fromDigest },
    ticks: frameMeta.map((r) => r.tick),
    live: frameMeta.map((r) => r.live),
    every,
    to: { tick: parity.tick_b, digest: toDigest },
  },
  render: {
    command: `flife v4 batch-render EPOCHS --out-dir FRAMES --size ${size} --style ${style} --aura ${aura} --camera CAMERA`,
    camera: {
      rule: DIRECTOR_RULE,
      options: dirOptions,
      keys: cameraKeysV4,
    },
    zoom: frameMeta.map((r) => Number(r.zoom.toFixed(4))),
    mapping: "expressed-v4",
    meaning: "expressed tissue: 4D clonal epigenetic chemistry c_eff(h) on S³, multiscale Voronoi cells",
    look: style,
    field_mapping: "pitch-black-void",
    controllers,
    revision,
    flife_sha256: flifeSha,
  },
};

const manifestOut = join(WEB, "lib", "films", `${filmId}.json`);
writeFileSync(manifestOut, `${JSON.stringify(manifest, null, 2)}\n`);
console.error(
  `[media-v4:${filmId}] DONE -> ${manifestOut}\n` +
    `  4K60 MP4: ${(desktopBytes / 1024 / 1024).toFixed(1)} MiB (${desktopName})\n` +
    `  1080p60 MP4: ${(smallBytes / 1024 / 1024).toFixed(1)} MiB (${smallName}) (${((smallBytes / desktopBytes) * 100).toFixed(1)}%)\n` +
    `  Posters: JPG ${(posterBytes / 1024).toFixed(0)} KiB | AVIF ${(desktopAvifBytes / 1024).toFixed(0)} KiB | Mobile AVIF ${(smallAvifBytes / 1024).toFixed(0)} KiB | Social ${(socialBytes / 1024).toFixed(0)} KiB`,
);
