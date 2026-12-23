// Render the Version 8 chapter's stills, each by the one `flife v8 run` command its record names:
//
//   bun scripts/stills-v8.ts --flife ../target/release/flife --work WORK [--publish true]
//
// The worlds run one at a time (the large ones hold 20 GB each). A still already in `--work` is not drawn again.
// `--publish true` copies the JPEGs into public/media/, named by their SHA-256, and writes lib/v8-stills.json.

import { spawnSync } from "node:child_process";
import { createHash } from "node:crypto";
import { copyFileSync, existsSync, mkdirSync, readFileSync, statSync, writeFileSync } from "node:fs";
import { join, resolve } from "node:path";
import { fileURLToPath } from "node:url";

import { ASSET_LIMIT } from "./media-options";

const WEB = fileURLToPath(new URL("..", import.meta.url));
const REPO = resolve(WEB, "..");
const SIZE = 1440;
const JPEG = ["-q:v", "3"];

type Spec = {
  id: string;
  group: "flagship" | "control";
  label: string;
  caption: string;
  preset: string;
  seed: number;
  ticks: number;
  /** A control's registered model, set in place of the preset's. */
  model?: string;
  zoom?: number;
  center?: [number, number];
};

const TISSUE = "presets/tissue-lamps-v8.toml";
const SPECS: Spec[] = [
  {
    id: "v8-tissue-wide",
    group: "flagship",
    label: "Tissue world, all of it",
    caption: "The film's world at tick 3,000: joined bodies of uneven shape, some with cores and holes, and black gaps between them.",
    preset: TISSUE,
    seed: 55,
    ticks: 3000,
  },
  {
    id: "v8-tissue-organ",
    group: "flagship",
    label: "A body with parts, 5×",
    caption: "The same world and tick, five times closer: an orange lobe inside a yellow-green body, beside a rimmed inner chamber.",
    preset: TISSUE,
    seed: 55,
    ticks: 3000,
    zoom: 5,
    center: [415, 262],
  },
  {
    id: "v8-tissue-veins",
    group: "flagship",
    label: "A net of veins, 5×",
    caption: "Seed 71 at tick 3,000, five times closer: a pink body stretched into thin veins around open holes.",
    preset: TISSUE,
    seed: 71,
    ticks: 3000,
    zoom: 5,
    center: [650, 815],
  },
  {
    id: "v8-tissue-scroll",
    group: "flagship",
    label: "A scroll, 4×",
    caption: "Seed 71 at tick 3,000, four times closer: a magenta band curling through a blue body.",
    preset: TISSUE,
    seed: 71,
    ticks: 3000,
    zoom: 4,
    center: [470, 440],
  },
  {
    id: "v8-tissue-cells",
    group: "flagship",
    label: "Single organisms, 24×",
    caption: "Seed 71 at tick 3,000, 24 times closer, on the vein net: each bead is one organism with its own network.",
    preset: TISSUE,
    seed: 71,
    ticks: 3000,
    zoom: 24,
    center: [655, 822],
  },
  {
    id: "v8-ctrl-no-heredity",
    group: "control",
    label: "Offspring get random genomes",
    caption: "The film's world, lamps and seed, but no child inherits anything: a grey dust, thicker under the lamps.",
    preset: TISSUE,
    seed: 55,
    ticks: 3000,
    model: "field-ecology-v8-fresh-offspring",
  },
  {
    id: "v8-ctrl-no-push",
    group: "control",
    label: "Energy cannot push",
    caption: "The film's world, lamps and seed, but gradients of energy move nobody: small solid lumps, one colour each.",
    preset: TISSUE,
    seed: 55,
    ticks: 3000,
    model: "field-ecology-v8-no-push",
  },
  {
    id: "v8-foam",
    group: "flagship",
    label: "Even light",
    caption: "foam-uniform-v8 at tick 4,000: light falls on every cell alike, so no outline comes from a lamp. Large bodies packed edge to edge, a red and blue spiral, and an orange web full of holes.",
    preset: "presets/foam-uniform-v8.toml",
    seed: 33,
    ticks: 4000,
  },
  {
    id: "v8-bodies",
    group: "flagship",
    label: "Drifting patches of light",
    caption: "bodies-patches-v8 at tick 3,000: small patches of light drift, and mostly separate round bodies live in them, many with a shell, a web or a nucleus and a trail behind.",
    preset: "presets/bodies-patches-v8.toml",
    seed: 9775,
    ticks: 3000,
  },
];

function run(cmd: string, args: string[]): string {
  const res = spawnSync(cmd, args, { cwd: REPO, encoding: "utf8", maxBuffer: 1 << 26, stdio: ["ignore", "pipe", "inherit"] });
  if (res.error) throw new Error(`${cmd}: ${res.error.message}`);
  if (res.status !== 0) throw new Error(`${cmd} ${args.join(" ")} exited with ${res.status}`);
  return res.stdout ?? "";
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
const flife = resolve(need("flife"));
const work = resolve(need("work"));
const publish = options.get("publish") === "true";
const revision = options.get("revision") ?? run("git", ["rev-parse", "HEAD"]).trim();

const stills = SPECS.map((spec) => {
  const preset = Bun.TOML.parse(readFileSync(join(REPO, spec.preset), "utf8")) as { seed: number; model: string; world: { grid_width: number } };
  const args = ["v8", "run", spec.preset, "--backend", "metal"];
  if (spec.seed !== preset.seed) args.push("--seed", String(spec.seed));
  if (spec.model) args.push("--set", `model="${spec.model}"`);
  args.push("--ticks", String(spec.ticks), "--width", String(SIZE), "--height", String(SIZE));
  if (spec.zoom) args.push("--zoom", String(spec.zoom));
  if (spec.center) args.push("--center", spec.center.join(","));

  const at = join(work, spec.id);
  mkdirSync(at, { recursive: true });
  const report = join(at, "report.json");
  const png = join(at, `t${String(spec.ticks).padStart(7, "0")}.png`);
  if (!existsSync(report) || !existsSync(png)) {
    console.error(`${spec.id}: flife ${args.join(" ")}`);
    writeFileSync(report, run(flife, [...args, "--pictures", at]).trim().split("\n").pop() ?? "");
  }
  const counts = JSON.parse(readFileSync(report, "utf8")) as { tick: number; population: number; refused: number; empty_share: number };
  if (counts.tick !== spec.ticks || counts.refused !== 0) throw new Error(`${spec.id}: tick ${counts.tick}, ${counts.refused} births refused`);
  const jpeg = join(at, `${spec.id}.jpg`);
  run("ffmpeg", ["-y", "-loglevel", "error", "-i", png, ...JPEG, jpeg]);
  const hash = sha256(jpeg);
  const bytes = statSync(jpeg).size;
  if (bytes > ASSET_LIMIT) throw new Error(`${spec.id} is over 25 MiB`);
  const name = `${spec.id}-${hash.slice(0, 12)}.jpg`;
  if (publish) copyFileSync(jpeg, join(WEB, "public", "media", name));
  return {
    id: spec.id,
    group: spec.group,
    label: spec.label,
    caption: spec.caption,
    preset: spec.preset,
    model: spec.model ?? preset.model,
    seed: spec.seed,
    grid: preset.world.grid_width,
    tick: counts.tick,
    live: counts.population,
    empty: Number(counts.empty_share.toFixed(4)),
    zoom: spec.zoom ?? 1,
    hardware: "Apple M5 Ultra, Metal",
    command: `flife ${args.map((arg) => (arg.includes('"') ? `'${arg}'` : arg)).join(" ")} --pictures OUT`,
    width: SIZE,
    height: SIZE,
    src: `/media/${name}`,
    sha256: hash,
    bytes,
  };
});

const manifest = {
  schema: "frankenlife.website-v8-stills.v1",
  revision,
  flife_sha256: sha256(flife),
  jpeg: JPEG,
  report: "README.md, FieldEcologyV8",
  stills,
};
const path = publish ? join(WEB, "lib", "v8-stills.json") : join(work, "v8-stills.json");
writeFileSync(path, `${JSON.stringify(manifest, null, 2)}\n`);
console.error(`${stills.length} stills -> ${path}`);
