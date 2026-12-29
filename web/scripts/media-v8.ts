// Make a website film of a Version 8 (`field-ecology-v8`) world straight from its preset:
//
//   bun scripts/media-v8.ts --film v8-tissue --config presets/tissue-lamps-v8.toml \
//     --flife ../target/release/flife --work WORK --from 400 --to 3600
//
// `--seed 709` runs the preset from another seed, and `--set v8.spawns_per_tick=0` changes one of its settings, as
// `flife v8 run` does; the manifest then names them and the hash of the settings with them.
//
// `flife v8 run` grows the world to tick `--from` and saves a checkpoint. From there one run draws the whole torus,
// still, every `--every` ticks (`--zoom 3 --center 392,188` holds one closer view of it instead, named in grid cells);
// its frames go through a named pipe into one ffmpeg that writes the 2160² film and the
// 1080² phone encode, so no master file is kept. Another run of the same ticks draws lossless pictures every
// `--pictures` ticks: the poster (the film's first frame), the social card and the last frame. V8 has no world digest
// on the command line, so the manifest names the first and last frames by their pictures' SHA-256.
//
// These runs follow one another, never side by side: a large world holds 10 to 20 GB.
// Everything lands in `--work`, except the saved world (4 to 6 GB) when `--checkpoint` names another place for it: it
// carries its own checksum, which flife checks when it opens it. `--publish true` also copies the files into media-r2/
// and public/media/ and writes lib/films/<id>.json.

import { spawn, spawnSync } from "node:child_process";
import { createHash } from "node:crypto";
import { copyFileSync, existsSync, mkdirSync, readFileSync, statSync, writeFileSync } from "node:fs";
import { join, resolve } from "node:path";
import { fileURLToPath } from "node:url";

import { ASSET_LIMIT, POSTER_AVIF_CRF, SOCIAL_CROP_VF, buildPosterAvifArgs, buildWebEncodeArgs } from "./media-options";

const WEB = fileURLToPath(new URL("..", import.meta.url));
const REPO = resolve(WEB, "..");

function run(cmd: string, args: string[]): string {
  const res = spawnSync(cmd, args, { cwd: REPO, encoding: "utf8", maxBuffer: 1 << 28, stdio: ["ignore", "pipe", "inherit"] });
  if (res.error) throw new Error(`${cmd}: ${res.error.message}`);
  if (res.status !== 0) throw new Error(`${cmd} ${args.join(" ")} exited with ${res.status}`);
  return res.stdout ?? "";
}

/** Start `cmd`; its promise holds what it printed once it ends well. */
function start(cmd: string, args: string[]): Promise<string> {
  const child = spawn(cmd, args, { cwd: REPO, stdio: ["ignore", "pipe", "inherit"] });
  let out = "";
  child.stdout.setEncoding("utf8").on("data", (text: string) => (out += text));
  return new Promise((done, fail) => {
    child.on("error", fail);
    child.on("close", (code) => (code === 0 ? done(out) : fail(new Error(`${cmd} ${args[0]} exited with ${code}`))));
  });
}

const sha256 = (path: string) => createHash("sha256").update(readFileSync(path)).digest("hex");

const options = new Map<string, string>();
for (let i = 2; i < process.argv.length; i += 2) {
  const [key, value] = [process.argv[i], process.argv[i + 1]];
  if (!key?.startsWith("--") || value === undefined) throw new Error(`expected --name value pairs near ${key}`);
  options.set(key.slice(2), value);
}
const need = (name: string): string => {
  const value = options.get(name);
  if (!value) throw new Error(`--${name} is required`);
  return value;
};
const number = (name: string, otherwise: number) => Number(options.get(name) ?? otherwise);

const film = need("film");
const config = need("config");
const flife = resolve(need("flife"));
const work = resolve(need("work"));
const from = number("from", 0);
const to = Number(need("to"));
const every = number("every", 2);
const pictures = number("pictures", 400);
const socialTick = number("social", to - pictures);
const size = number("size", 2160);
const small = number("small", 1080);
const fps = number("fps", 60);
const crf = number("crf", 30);
const smallCrf = number("small-crf", 26);
// The poster's JPEG (ffmpeg's -q:v, lower is finer) is for browsers without AVIF; the site's stills share 150 MiB.
const posterQuality = number("poster-q", 2);
const posterCrf = number("poster-crf", POSTER_AVIF_CRF);
// One view for the whole film: the whole torus, or `--zoom` times closer round the grid cell `--center`.
const zoom = number("zoom", 1);
const center = options.get("center")?.split(",").map(Number);
if (!(zoom >= 1)) throw new Error("--zoom is 1 (the whole torus) or more");
if (zoom > 1 !== (center !== undefined)) throw new Error("a zoom above 1 needs --center X,Y, and --center needs such a zoom");
if (center && (center.length !== 2 || !center.every(Number.isFinite))) throw new Error("--center is X,Y in grid cells");
const publish = options.get("publish") === "true";
const revision = options.get("revision") ?? run("git", ["rev-parse", "HEAD"]).trim();
for (const tick of [from, socialTick, to]) {
  if (tick % pictures !== 0 || tick % every !== 0) throw new Error(`tick ${tick} is not drawn every ${pictures} and ${every} ticks`);
}

mkdirSync(work, { recursive: true });
const world = Bun.TOML.parse(readFileSync(join(REPO, config), "utf8")) as Record<string, Record<string, number>>;
const { world: space, population } = world;
if (!space || !population) throw new Error(`${config} has no [world] or [population]`);
// The settings as run: the preset, or a copy of it in `--work` with the other seed and setting, which only names their hash.
const seed = options.get("seed");
const set = options.get("set");
if (seed !== undefined && !/^\d+$/.test(seed)) throw new Error("--seed is a whole number");
if (set !== undefined && !/^[a-z0-9_.]+=[0-9.e-]+$/.test(set)) throw new Error("--set is one setting and its number, such as v8.spawns_per_tick=0");
let settings = config;
if (seed !== undefined || set !== undefined) {
  let text = readFileSync(join(REPO, config), "utf8");
  for (const [key, value] of [["seed", seed], [set?.split("=")[0]?.split(".").pop(), set?.split("=")[1]]]) {
    if (key === undefined || value === undefined) continue;
    const line = new RegExp(`^${key} = [0-9.e-]+$`, "gm");
    if (text.match(line)?.length !== 1) throw new Error(`${config} does not name its ${key} on one line`);
    text = text.replace(line, `${key} = ${value}`);
  }
  settings = join(work, "config.toml");
  writeFileSync(settings, text);
}
const validated = JSON.parse(run(flife, ["validate", settings]).trim()) as { config_hash: string; name: string; model: string; seed: number };

type Count = { tick: number; population: number; refused: number };
const view = center ? ["--zoom", String(zoom), "--center", center.join(",")] : [];
const frame = ["--width", String(size), "--height", String(size), ...view];
const named = (directory: string, tick: number) => join(work, directory, `t${String(tick).padStart(7, "0")}.png`);
const picture = (tick: number) => named("pictures", tick);

// 1. Grow the world to the film's first tick once and keep it; the pictures and the film both go on from there.
const checkpoint = resolve(options.get("checkpoint") ?? join(work, "from.flv8"));
const grown = join(work, "from.json");
const grow = ["v8", "run", config, ...(seed === undefined ? [] : ["--seed", seed]), ...(set === undefined ? [] : ["--set", set]), "--backend", "metal", "--ticks", String(from)];
if (!existsSync(grown)) {
  const printed = run(flife, [...grow, ...frame, "--pictures", join(work, "grown"), "--checkpoint", checkpoint]);
  writeFileSync(grown, printed.trim().split("\n").pop() ?? "");
}
const first = JSON.parse(readFileSync(grown, "utf8")) as Count;
if (first.tick !== from) throw new Error(`the world was grown to tick ${first.tick}, not ${from}`);
const draw = ["v8", "run", checkpoint, "--backend", "metal", "--ticks", String(to - from), ...frame];

// 2. Lossless pictures of the same ticks.
if (![from, socialTick, to].every((tick) => existsSync(picture(tick)))) {
  run(flife, [...draw, "--frame-every", String(pictures), "--pictures", join(work, "pictures")]);
}
// A reopened world holds the same organisms in the same places. Only their colours differ at first: flife draws a
// slow average of each one's colour (2% a tick), which a checkpoint does not keep.
const pixels = (path: string): Buffer => {
  const res = spawnSync("ffmpeg", ["-loglevel", "error", "-i", path, "-f", "rawvideo", "-pix_fmt", "rgb24", "-"], { maxBuffer: 1 << 28 });
  if (res.status !== 0 || res.stdout.length !== size * size * 3) throw new Error(`cannot read ${path}`);
  return res.stdout;
};
const [reopened, original] = [pixels(picture(from)), pixels(named("grown", from))];
let moved = 0;
for (let at = 0; at < original.length; at += 3) {
  const lit = (image: Buffer) => image[at] || image[at + 1] || image[at + 2];
  if (!lit(reopened) !== !lit(original)) moved += 1;
}
if (moved > size * size * 1e-4) throw new Error(`${checkpoint} is another world: ${moved} pixels are lit in only one picture of tick ${from}`);

// 3. The film: flife's encoder writes a near-lossless stream into the pipe, and one ffmpeg reads it.
const counts = join(work, "counts.ndjson");
const large = join(work, `${film}.mp4`);
const phone = join(work, `${film}-small.mp4`);
const encode = buildWebEncodeArgs(crf, fps);
const smallEncode = buildWebEncodeArgs(smallCrf, fps, [small, small]);
if (!existsSync(large) || !existsSync(phone) || !existsSync(counts)) {
  const pipe = join(work, "frames.mkv");
  if (!existsSync(pipe)) run("mkfifo", [pipe]);
  const reader = start("ffmpeg", ["-y", "-loglevel", "error", "-i", pipe, ...encode, large, ...smallEncode, phone]);
  const writer = start(flife, [...draw, "--every", String(every), "--frame-every", String(every), "--fps", String(fps), "--crf", "10", "--video", pipe]);
  const [, printed] = await Promise.all([reader, writer]);
  writeFileSync(counts, printed);
}
// A run reports nothing for the tick it starts at, and counts its refusals from there.
const reports = readFileSync(counts, "utf8").trim().split("\n").map((line) => JSON.parse(line) as Count);
const shown = [first, ...reports];
const frames = (to - from) / every + 1;
if (shown.length !== frames) throw new Error(`${shown.length} counts for ${frames} frames`);
const refused = first.refused + (reports.at(-1)?.refused ?? 0);
if (refused !== 0) throw new Error(`${refused} births refused: the pool's limit shaped this world`);
const drawn = (path: string) =>
  Number(run("ffprobe", ["-v", "error", "-select_streams", "v", "-show_entries", "stream=nb_frames", "-of", "csv=p=0", path]).trim());
for (const path of [large, phone]) if (drawn(path) !== frames) throw new Error(`${path} has ${drawn(path)} frames, not ${frames}`);

// 4. The poster, its AVIFs and the social card.
const poster = join(work, "poster.jpg");
run("ffmpeg", ["-y", "-loglevel", "error", "-i", picture(from), "-q:v", String(posterQuality), poster]);
const avifArgs = buildPosterAvifArgs([size, size], posterCrf);
const avif = join(work, "poster.avif");
run("ffmpeg", ["-y", "-loglevel", "error", "-i", poster, ...avifArgs, avif]);
const smallAvifArgs = buildPosterAvifArgs([small, small]);
const smallAvif = join(work, "poster-small.avif");
run("ffmpeg", ["-y", "-loglevel", "error", "-i", poster, ...smallAvifArgs, smallAvif]);
const social = join(work, "social.jpg");
run("ffmpeg", ["-y", "-loglevel", "error", "-i", picture(socialTick), "-frames:v", "1", "-vf", SOCIAL_CROP_VF, "-q:v", "3", social]);

/** Name a file by its hash, as every file on the site is, and publish it when asked. */
function placed(path: string, stem: string, extension: string, directory: string) {
  const hash = sha256(path);
  const bytes = statSync(path).size;
  const name = `${stem}-${hash.slice(0, 12)}.${extension}`;
  if (directory !== "media-r2" && bytes > ASSET_LIMIT) throw new Error(`${name} is over 25 MiB`);
  if (publish) copyFileSync(path, join(WEB, directory, name));
  return { src: `/media/${name}`, sha256: hash, bytes };
}
const PUBLIC = join("public", "media");

const manifest = {
  schema: "frankenlife.website-media.v1",
  id: film,
  video: {
    ...placed(large, film, "mp4", "media-r2"),
    width: size,
    height: size,
    fps,
    frames,
    encode,
    small: { ...placed(phone, `${film}-small`, "mp4", "media-r2"), width: small, height: small, encode: smallEncode },
  },
  poster: {
    ...placed(poster, `${film}-poster`, "jpg", PUBLIC),
    frame: 0,
    avif: { ...placed(avif, `${film}-poster`, "avif", PUBLIC), width: size, height: size, encode: avifArgs },
    small: { ...placed(smallAvif, `${film}-poster-small`, "avif", PUBLIC), width: small, height: small, encode: smallAvifArgs },
  },
  social: { ...placed(social, `${film}-social`, "jpg", PUBLIC), width: 1200, height: 630, frame: (socialTick - from) / every },
  world: {
    preset: config,
    name: validated.name,
    config_hash: validated.config_hash,
    seed: validated.seed,
    ...(set === undefined ? {} : { set }),
    founders: population.initial_count,
    grid: [space.grid_width, space.grid_height],
    torus: [space.width, space.height],
    timestep: [space.tick_numerator, space.tick_denominator],
    model: validated.model,
    from: { tick: from, picture: sha256(picture(from)) },
    ticks: shown.map((report) => report.tick),
    live: shown.map((report) => report.population),
    every,
    to: { tick: to, picture: sha256(picture(to)) },
  },
  render: {
    command:
      `flife ${grow.join(" ")} --checkpoint FROM.flv8 && ` +
      `flife ${draw.map((arg) => (arg === checkpoint ? "FROM.flv8" : arg)).join(" ")} --frame-every ${every} --fps ${fps} --video OUT.mp4`,
    // One key is a view held for the whole film (media.ts --camera fixed records it the same way).
    ...(center
      ? {
          camera: {
            rule: "one view chosen by hand, held for the whole film",
            options: { opening: 0, transition: 0, dwell: 0, closing: 0, zooms: [zoom] },
            keys: [{ tick: from, center, zoom }],
          },
          zoom: shown.map(() => zoom),
        }
      : { camera: null }),
    mapping: "channel-voronoi-v8",
    meaning: "the energy each gives back: hue from the kinds of energy an organism returns to the field, and from its push genes",
    look: "flat",
    field_mapping: "none",
    controllers: "metal",
    revision,
    flife_sha256: sha256(flife),
  },
};
const path = publish ? join(WEB, "lib", "films", `${film}.json`) : join(work, `${film}.manifest.json`);
writeFileSync(path, `${JSON.stringify(manifest, null, 2)}\n`);
const mb = (bytes: number) => `${(bytes / 1e6).toFixed(1)} MB`;
console.error(
  `${film}: ${frames} frames, ${mb(manifest.video.bytes)}, phone ${mb(manifest.video.small.bytes)}, poster AVIF ` +
    `${mb(manifest.poster.avif.bytes)} / ${mb(manifest.poster.small.bytes)}, live ${shown[0]?.population} to ${shown.at(-1)?.population} -> ${path}`,
);
