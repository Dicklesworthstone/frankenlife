// Produce a cinema-grade 4K60 + 1080p60 website film from an evolved Version 7
// ("Overdamped Equivariant Particle-NCA") Checkpoint v10 (`FLV7FILE`):
// - Records authoritative opening (`from.tick`) & closing (`to.tick`) SHA-256 digests
//   via `flife v7 score` and `flife v7 run --backend metal`.
// - Builds a smoothstep-eased 4-act BBC-documentary camera path:
//     Act 1: Hero darkfield macro (~3.0x–3.2x) right on the most active living organ
//     Act 2: Deep organic Voronoi cellular microscope dive (~24x–28x)
//     Act 3: Full-world 1.0x darkfield ecosystem overview
//     Act 4: Return glide to hero macro (~3.0x–3.2x)
// - Streams 2160x2160 GPU-native Metal 3.0 frames directly via `flife v7 batch-render`
//   into a high-bitrate archival intermediate MP4 (CRF 14, zero 25 GB PNG bloat).
// - Encodes BT.709 H.264 4K60 desktop + 1080p60 mobile web MP4s (`buildWebEncodeArgs`:
//   `+faststart`, `yuv420p`, 1-second GOP) into `web/media-r2/`.
// - Renders exact frame-0 lossless 2160x2160 poster (`flife v7 render-epoch`) -> JPEG +
//   desktop/mobile AVIFs (`buildPosterAvifArgs`), plus 1200x630 social card from peak
//   close-up, into `web/public/media/`, and emits `web/lib/films/<id>.json`.

import { spawnSync } from "node:child_process";
import { createHash } from "node:crypto";
import { copyFileSync, existsSync, mkdirSync, readFileSync, statSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join, resolve } from "node:path";
import { fileURLToPath } from "node:url";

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
const work = resolve(args.work ?? join(tmpdir(), "frankenlife-v7-films", filmId));
const frames = Number(args.frames ?? "1500");
const every = Number(args.every ?? "2");
const size = Number(args.size ?? "2160");
const smallSize = Number(args.small ?? "1080");
const fps = Number(args.fps ?? "60");
const crf = Number(args.crf ?? "23");
const smallCrf = Number(args["small-crf"] ?? "25");
const style = args.style ?? "auto";
const colorMode = args.color ?? "bioelectric";
const exposure = args.exposure ?? "1.30";
const heroZoom = Number(args["hero-zoom"] ?? "3.2");
const closeZoom = Number(args["close-zoom"] ?? "26.0");
const socialFrac = Number(args["social-frac"] ?? "0.38");
const skipRender = args["skip-render"] === "true";
const publish = args.publish === "true";
const focusOverride = args.focus ? args.focus.split(",").map(Number) : null;
const closeFocusOverride = args["close-focus"] ? args["close-focus"].split(",").map(Number) : null;
const focus2Override = args.focus2 ? args.focus2.split(",").map(Number) : null;
const revision = args.revision ?? run("git", ["rev-parse", "HEAD"]).trim();

const totalStepTicks = Math.max(frames - 1, 0) * every;

mkdirSync(work, { recursive: true });
mkdirSync(PUBLIC_MEDIA, { recursive: true });
mkdirSync(FILM_STORE, { recursive: true });

const endCkpt = resolve(args["out-ckpt"] ?? join(work, "end.flv7"));
const masterMp4 = join(work, `${filmId}-master-crf14.mp4`);
const framesJsonPath = join(work, "frames_4k.json");
const cameraPathFile = join(work, "camera_v7.json");

const configFull = join(REPO, configRel);
const configText = readFileSync(configFull, "utf8");
const parsedCfg = Bun.TOML.parse(configText) as Record<string, unknown>;
const worldCfg = parsedCfg.world as Record<string, number>;
const popCfg = parsedCfg.population as Record<string, number>;
const extent: [number, number] = [Number(worldCfg.width), Number(worldCfg.height)];

const valJson = JSON.parse(run(flife, ["validate", configFull]).trim().split("\n").pop() ?? "{}");
const configHash: string = String(valJson.config_hash ?? sha256File(configFull));

// 1. Score opening checkpoint & advance exact closing checkpoint for authoritative SHA-256 digests
type V7ScoreOut = {
  tick: number;
  digest: string;
  top_bodies: { size: number; com: [number, number]; com_speed: number }[];
};
const scoreA = JSON.parse(run(flife, ["v7", "score", inCkpt]).trim().split("\n").pop() ?? "{}") as V7ScoreOut;
if (!existsSync(endCkpt)) {
  console.error(`[media-v7:${filmId}] Advancing exact closing checkpoint (${totalStepTicks} ticks) -> ${endCkpt}`);
  run(flife, [
    "v7",
    "run",
    inCkpt,
    "--backend",
    "metal",
    "--ticks",
    String(totalStepTicks),
    "--every",
    String(Math.max(totalStepTicks, 1)),
    "--out-ckpt",
    endCkpt,
  ]);
}
const scoreB = JSON.parse(run(flife, ["v7", "score", endCkpt]).trim().split("\n").pop() ?? "{}") as V7ScoreOut;
const stripPrefix = (d: string) => d.replace(/^sha256:/, "");
const fromDigest = stripPrefix(scoreA.digest);
const toDigest = stripPrefix(scoreB.digest);
const t0 = scoreA.tick;
const t1 = scoreB.tick;
const span = Math.max(t1 - t0, 1);
console.error(
  `[media-v7:${filmId}] Verified digests: tick ${t0} (${fromDigest.slice(0, 12)}) -> tick ${t1} (${toDigest.slice(0, 12)})`,
);

// 2. Build 4-act BBC-documentary camera path: Hero Darkfield -> Organic Voronoi Microscope -> Wide 1x -> Hero Glide
const worldCenter: [number, number] = [extent[0] * 0.5, extent[1] * 0.5];
const primaryBody = scoreA.top_bodies[0]?.com ?? worldCenter;
const secondaryBody = scoreB.top_bodies[0]?.com ?? scoreA.top_bodies[1]?.com ?? primaryBody;
const focus1: [number, number] =
  focusOverride && focusOverride.length === 2 && Number.isFinite(focusOverride[0]) && Number.isFinite(focusOverride[1])
    ? [focusOverride[0]!, focusOverride[1]!]
    : primaryBody;
const closeFocus: [number, number] =
  closeFocusOverride &&
  closeFocusOverride.length === 2 &&
  Number.isFinite(closeFocusOverride[0]) &&
  Number.isFinite(closeFocusOverride[1])
    ? [closeFocusOverride[0]!, closeFocusOverride[1]!]
    : focus1;
const focus2: [number, number] =
  focus2Override && focus2Override.length === 2 && Number.isFinite(focus2Override[0]) && Number.isFinite(focus2Override[1])
    ? [focus2Override[0]!, focus2Override[1]!]
    : secondaryBody;

const roundPt = (p: [number, number]): [number, number] => [Number(p[0].toFixed(4)), Number(p[1].toFixed(4))];
const atFrac = (f: number) => t0 + Math.round(span * f);

const cameraKeys = [
  { tick: t0, center: roundPt(focus1), zoom: Number(heroZoom.toFixed(4)) },
  { tick: atFrac(0.16), center: roundPt(focus1), zoom: Number(heroZoom.toFixed(4)) },
  { tick: atFrac(0.25), center: roundPt(closeFocus), zoom: Number(closeZoom.toFixed(4)) },
  { tick: atFrac(0.50), center: roundPt(closeFocus), zoom: Number(closeZoom.toFixed(4)) },
  { tick: atFrac(0.60), center: roundPt(worldCenter), zoom: 1.0 },
  { tick: atFrac(0.81), center: roundPt(worldCenter), zoom: 1.0 },
  { tick: atFrac(0.90), center: roundPt(focus2), zoom: Number(heroZoom.toFixed(4)) },
  { tick: t1, center: roundPt(focus2), zoom: Number(heroZoom.toFixed(4)) },
];
writeFileSync(cameraPathFile, `${JSON.stringify({ keys: cameraKeys }, null, 2)}\n`);
console.error(`[media-v7:${filmId}] Camera keys (${cameraKeys.length}): ${JSON.stringify(cameraKeys)}`);

// 3. Render full 2160x2160 GPU-resident frames directly on Apple Metal -> archival master MP4 (CRF 14)
if (!skipRender || !existsSync(masterMp4) || !existsSync(framesJsonPath)) {
  console.error(
    `[media-v7:${filmId}] GPU-rendering ${frames} frames (every ${every} ticks) at ${size}x${size} (${style}, color=${colorMode}, exp=${exposure})`,
  );
  run(flife, [
    "v7",
    "batch-render",
    inCkpt,
    "--frames",
    String(frames),
    "--every",
    String(every),
    "--fps",
    String(fps),
    "--size",
    String(size),
    "--style",
    style,
    "--color",
    colorMode,
    "--exposure",
    exposure,
    "--camera",
    cameraPathFile,
    "--video",
    masterMp4,
    "--crf",
    "14",
    "--frames-json",
    framesJsonPath,
  ]);
}

type FrameRec = { frame: number; tick: number; live: number; center: [number, number]; zoom: number };
const frameMeta = JSON.parse(readFileSync(framesJsonPath, "utf8")) as FrameRec[];
const frameCount = frameMeta.length;
if (frameCount === 0) throw new Error(`no frames rendered into ${framesJsonPath}`);
console.error(`[media-v7:${filmId}] Rendered ${frameCount} frames (${frameMeta[0]?.tick}..${frameMeta[frameCount - 1]?.tick})`);

// 4. Encode BT.709 H.264 4K60 web MP4 + 1080p60 mobile MP4 (+faststart + 1s GOP)
const desktopEncode = buildWebEncodeArgs(crf, fps);
const desktopTmp = join(work, `${filmId}-desktop.mp4`);
console.error(`[media-v7:${filmId}] Encoding ${size}x${size}@${fps}fps web MP4 (CRF ${crf})`);
run("ffmpeg", ["-y", "-loglevel", "warning", "-i", masterMp4, ...desktopEncode, desktopTmp]);

const desktopSha = sha256File(desktopTmp);
const desktopBytes = statSync(desktopTmp).size;
const desktopName = `${filmId}-${desktopSha.slice(0, 12)}.mp4`;
if (publish) copyFileSync(desktopTmp, join(FILM_STORE, desktopName));

const smallEncode = buildWebEncodeArgs(smallCrf, fps, [smallSize, smallSize]);
const smallTmp = join(work, `${filmId}-small.mp4`);
console.error(`[media-v7:${filmId}] Encoding ${smallSize}x${smallSize}@${fps}fps mobile MP4 (CRF ${smallCrf})`);
run("ffmpeg", ["-y", "-loglevel", "warning", "-i", masterMp4, ...smallEncode, smallTmp]);

const smallSha = sha256File(smallTmp);
const smallBytes = statSync(smallTmp).size;
const smallName = `${filmId}-small-${smallSha.slice(0, 12)}.mp4`;
if (publish) copyFileSync(smallTmp, join(FILM_STORE, smallName));

// 5. Exact frame-0 lossless poster (JPEG + desktop AVIF + mobile AVIF) & peak-closeup 1200x630 social card
const posterPngTmp = join(work, `${filmId}-poster.png`);
run(flife, [
  "v7",
  "render-epoch",
  inCkpt,
  "--out",
  posterPngTmp,
  "--size",
  String(size),
  "--center",
  `${focus1[0]},${focus1[1]}`,
  "--zoom",
  String(heroZoom),
  "--style",
  style,
  "--color",
  colorMode,
  "--exposure",
  exposure,
]);
const posterJpgTmp = join(work, `${filmId}-poster.jpg`);
run("ffmpeg", ["-y", "-loglevel", "warning", "-i", posterPngTmp, "-q:v", "2", posterJpgTmp]);
const posterSha = sha256File(posterJpgTmp);
const posterBytes = statSync(posterJpgTmp).size;
if (posterBytes > ASSET_LIMIT) throw new Error(`poster exceeds 25 MiB: ${posterBytes}`);
const posterName = `${filmId}-poster-${posterSha.slice(0, 12)}.jpg`;
if (publish) copyFileSync(posterJpgTmp, join(PUBLIC_MEDIA, posterName));

const desktopAvifArgs = buildPosterAvifArgs([size, size]);
const desktopAvifTmp = join(work, `${filmId}-poster.avif`);
run("ffmpeg", ["-y", "-loglevel", "warning", "-i", posterJpgTmp, ...desktopAvifArgs, desktopAvifTmp]);
const desktopAvifSha = sha256File(desktopAvifTmp);
const desktopAvifBytes = statSync(desktopAvifTmp).size;
const desktopAvifName = `${filmId}-poster-${desktopAvifSha.slice(0, 12)}.avif`;
if (publish) copyFileSync(desktopAvifTmp, join(PUBLIC_MEDIA, desktopAvifName));

const smallAvifArgs = buildPosterAvifArgs([smallSize, smallSize]);
const smallAvifTmp = join(work, `${filmId}-poster-small.avif`);
run("ffmpeg", ["-y", "-loglevel", "warning", "-i", posterJpgTmp, ...smallAvifArgs, smallAvifTmp]);
const smallAvifSha = sha256File(smallAvifTmp);
const smallAvifBytes = statSync(smallAvifTmp).size;
const smallAvifName = `${filmId}-poster-small-${smallAvifSha.slice(0, 12)}.avif`;
if (publish) copyFileSync(smallAvifTmp, join(PUBLIC_MEDIA, smallAvifName));

const socialFrameIdx = Math.max(0, Math.min(frameCount - 1, Math.round(frameCount * socialFrac)));
const socialTimeSec = (socialFrameIdx / fps).toFixed(4);
const socialTmp = join(work, `${filmId}-social.jpg`);
if (socialFrameIdx === 0) {
  run("ffmpeg", [
    "-y",
    "-loglevel",
    "warning",
    "-i",
    posterPngTmp,
    "-frames:v",
    "1",
    "-vf",
    SOCIAL_CROP_VF,
    "-q:v",
    "3",
    socialTmp,
  ]);
} else {
  run("ffmpeg", [
    "-y",
    "-loglevel",
    "warning",
    "-ss",
    socialTimeSec,
    "-i",
    masterMp4,
    "-frames:v",
    "1",
    "-vf",
    SOCIAL_CROP_VF,
    "-q:v",
    "3",
    socialTmp,
  ]);
}
const socialSha = sha256File(socialTmp);
const socialBytes = statSync(socialTmp).size;
const socialName = `${filmId}-social-${socialSha.slice(0, 12)}.jpg`;
if (publish) copyFileSync(socialTmp, join(PUBLIC_MEDIA, socialName));

// 6. Emit FilmManifest JSON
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
    frame: socialFrameIdx,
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
    from: { tick: t0, digest: fromDigest },
    ticks: frameMeta.map((r) => r.tick),
    live: frameMeta.map((r) => r.live),
    every,
    to: { tick: t1, digest: toDigest },
  },
  render: {
    command: `flife v7 batch-render RUN/ckpt.flv7 --frames ${frames} --every ${every} --fps ${fps} --size ${size} --style ${style} --color ${colorMode} --exposure ${exposure} --camera CAMERA --video OUT.mp4`,
    camera: {
      rule: "v7-four-act-excitable-v1",
      options: {
        opening: Math.round(frameCount * 0.16),
        transition: Math.round(frameCount * 0.09),
        dwell: Math.round(frameCount * 0.25),
        closing: Math.round(frameCount * 0.10),
        zooms: [heroZoom, closeZoom, 1.0],
      },
      keys: cameraKeys,
    },
    zoom: frameMeta.map((r) => Number(r.zoom.toFixed(4))),
    mapping: "darkfield-voronoi-v7",
    meaning: "Bioelectric & genome: hue encodes heritable lineage identity modulated by live 4D excitable state",
    look:
      style === "auto"
        ? "GPU darkfield bioluminescence (1x–3.5x) transitioning into organic stained-glass Voronoi microscopy (24x–28x) on pitch-black #000000"
        : `GPU-native V7 ${style} rendering on pitch-black #000000 darkfield`,
    field_mapping: "none",
    controllers: "metal",
    revision,
    flife_sha256: flifeSha,
  },
};

const manifestPath = publish ? join(WEB, "lib", "films", `${filmId}.json`) : join(work, `${filmId}.manifest.json`);
writeFileSync(manifestPath, `${JSON.stringify(manifest, null, 2)}\n`);
console.error(
  `[media-v7:${filmId}] DONE (publish=${publish})! desktop=${(desktopBytes / 1e6).toFixed(2)}MB mobile=${(smallBytes / 1e6).toFixed(2)}MB (${((100 * smallBytes) / desktopBytes).toFixed(1)}%) poster=${(posterBytes / 1e3).toFixed(0)}KB avif=${(desktopAvifBytes / 1e3).toFixed(0)}KB smallAvif=${(smallAvifBytes / 1e3).toFixed(0)}KB -> ${manifestPath}`,
);
