// Render the Version 8 chapter's stills, each by the `flife v8 run` command its record names:
//
//   bun scripts/stills-v8.ts --flife ../target/release/flife --work WORK [--only ID,ID] [--starts DIR] [--publish true]
//
// The worlds run one at a time (the large ones hold 10 to 20 GB each, and more for a moment when reopened). Stills of
// one world at one tick share a run: it saves a checkpoint SETTLE ticks early (or at `saved`), and each view runs those
// last ticks again. A still already in `--work` is not drawn again. `--only` draws the stills named and keeps the published record
// of the others; a still drawn by another `flife` than the rest names its own. `--publish true` copies the JPEGs into
// public/media/, named by their SHA-256, and writes lib/v8-stills.json.

import { spawnSync } from "node:child_process";
import { createHash } from "node:crypto";
import { copyFileSync, existsSync, mkdirSync, readFileSync, statSync, writeFileSync } from "node:fs";
import { join, resolve } from "node:path";
import { fileURLToPath } from "node:url";

import { ASSET_LIMIT } from "./media-options";

const WEB = fileURLToPath(new URL("..", import.meta.url));
const REPO = resolve(WEB, "..");
const SIZE = 1440;
// flife draws a slow average of each organism's colour (2% a tick), which a checkpoint does not keep. After 400 ticks,
// 0.03% of the colour a reopened world starts with is left.
const SETTLE = 400;
// Finer settings look the same at 2x here, and all the site's static media share 150 MiB. A still encoded with another
// setting says so in the record.
const JPEG = ["-q:v", "5"];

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
  /** One setting of the preset changed (`--set`), such as `v8.spawns_per_tick=0`. The record and the page name it. */
  set?: string;
  /** A family taken out of the world at a tick (`flife v8 knockout`), before it runs on to `ticks`. The caption says so. */
  knockout?: { tick: number; lineage: number };
  /**
   * An experiment on organisms written by hand, not a world grown from `preset`, which only gave it its constants: its
   * saved start, a file in `--starts` known by its SHA-256, runs on to `ticks`. The caption says so.
   */
  start?: { file: string; sha256: string; tick: number; grid: number };
  /** The tick its shared world is saved at, when that is earlier than SETTLE ticks before `ticks`. */
  saved?: number;
  zoom?: number;
  center?: [number, number];
};

const TISSUE = "presets/tissue-lamps-v8.toml";
const MOSAIC = "presets/mosaic-uniform-v8.toml";
const LAMPS = "presets/mosaic-lamps-v8.toml";
const ORGANS = "presets/organs-lamps-v8.toml";
const COMB = "presets/honeycomb-lamps-v8.toml";
const ANATOMY = "presets/anatomy-lamps-v8.toml";
const SPECS: Spec[] = [
  {
    id: "v8-outline-body",
    group: "flagship",
    label: "A drawn outline, 4.7×",
    caption: "Seed 755 without newcomers at tick 8,000, 4.7 times closer: a pale green line, double in places, runs along the right side and the bottom of a violet and blue body. A yellow-green body with small rings joins it on the left, and a blue one lies below.",
    preset: ANATOMY,
    set: "v8.spawns_per_tick=0",
    seed: 755,
    ticks: 8000,
    zoom: 4.7,
    center: [906, 215],
  },
  {
    id: "v8-islands-body",
    group: "flagship",
    label: "Islands in a green body, 5×",
    caption: "Seed 753 without newcomers at tick 8,000, five times closer: two islands lie in a dense green body, each behind a black gap. The upper one is turquoise with a thin purple coat round most of it, the lower one bright green. Below them the body turns yellow-green, with smaller holes.",
    preset: ANATOMY,
    set: "v8.spawns_per_tick=0",
    seed: 753,
    ticks: 8000,
    zoom: 5,
    center: [270, 540],
  },
  {
    id: "v8-chambers-body",
    group: "flagship",
    label: "Chambers in one body, 5.4×",
    caption: "Seed 709 at tick 9,600, 5.4 times closer: a yellow family stands in thin walls round purple and green chambers, and a pale green crescent lines the right side of the largest. At tick 4,800 this was a plain yellow ball with a few small holes.",
    preset: ANATOMY,
    seed: 709,
    ticks: 9600,
    zoom: 5.4,
    center: [712, 155],
  },
  {
    id: "v8-patchwork-body",
    group: "flagship",
    label: "Bodies packed together, 4.4×",
    caption: "Seed 705 at tick 8,000, 4.4 times closer: two purple bodies lie in green walls beside an orange ring, with a red shell below and a violet band at the right.",
    preset: ANATOMY,
    seed: 705,
    ticks: 8000,
    zoom: 4.4,
    center: [272, 625],
  },
  {
    id: "v8-skin-body",
    group: "flagship",
    label: "A skin round a body, 5×",
    caption: "Seed 728 at tick 8,000, five times closer: a thin magenta skin runs most of the way round a wide, sparse yellow body, and a second magenta line walls in a brighter yellow organ inside it.",
    preset: ANATOMY,
    seed: 728,
    ticks: 8000,
    zoom: 5,
    center: [790, 206],
  },
  {
    id: "v8-capsule-body",
    group: "flagship",
    label: "A capsule with contents, 5.4×",
    caption: "Seed 746 at tick 8,000, 5.4 times closer: a red coat, thick below and thin above, closes round a green filling with bright red islands, and a red strand reaches up into the middle.",
    preset: ANATOMY,
    seed: 746,
    ticks: 8000,
    zoom: 5.4,
    center: [784, 899],
  },
  {
    id: "v8-coats-body",
    group: "flagship",
    label: "Coats round a lobed core, 4.7×",
    caption: "Seed 723 at tick 8,000, 4.7 times closer: a broad yellow coat and a teal one curve round the left side of a lobed yellow core, which a thin pink line edges above and below.",
    preset: ANATOMY,
    seed: 723,
    ticks: 8000,
    zoom: 4.7,
    center: [571, 859],
  },
  {
    id: "v8-anatomy-body",
    group: "flagship",
    label: "A body with chambers, 3×",
    caption: "Seed 216 at tick 32,000, three times closer: green and magenta families stand round a row of dark chambers. At the lower right a yellow crescent closes a second, olive body, which holds a small magenta ring.",
    preset: ANATOMY,
    seed: 216,
    ticks: 32000,
    saved: 24000,
    zoom: 3,
    center: [180, 745],
  },
  {
    id: "v8-anatomy-rim",
    group: "flagship",
    label: "A rimmed body, 6×",
    caption: "The same world and tick, six times closer, on another body: red veins cross it between dark chambers and cyan masses, and a looser orange layer surrounds them up to a clear outer edge.",
    preset: ANATOMY,
    seed: 216,
    ticks: 32000,
    saved: 24000,
    zoom: 6,
    center: [586, 288],
  },
  {
    id: "v8-organs-body",
    group: "flagship",
    label: "A body with parts, 3×",
    caption: "Seed 207 at tick 32,000, three times closer: green, purple and dark red parts lie side by side inside one rounded body, and a blue band folds over its right side.",
    preset: ORGANS,
    seed: 207,
    ticks: 32000,
    zoom: 3,
    center: [512, 180],
  },
  {
    id: "v8-organs-chamber",
    group: "flagship",
    label: "A crescent round a chamber, 4×",
    caption: "The same world and tick, four times closer: a lilac crescent wraps a duller body, and a small ring-shaped gap in it holds a bright centre.",
    preset: ORGANS,
    seed: 207,
    ticks: 32000,
    zoom: 4,
    center: [435, 799],
  },
  {
    id: "v8-organs-cells",
    group: "flagship",
    label: "Single organisms, 20×",
    caption: "The same world and tick, twenty times closer, where the first body's green and red parts face the blue band across a dark gap. The blue organisms crowd into a line along it. Each bead is one organism with its own network.",
    preset: ORGANS,
    seed: 207,
    ticks: 32000,
    zoom: 20,
    center: [645, 171],
  },
  {
    id: "v8-organs-seed",
    group: "flagship",
    label: "Another seed, all of it",
    caption: "Seed 206 at tick 24,000: bodies of many colours, among them a pale green one with dark holes at the bottom and a green one with a red cap at the left.",
    preset: ORGANS,
    seed: 206,
    ticks: 24000,
  },
  {
    id: "v8-honeycomb-walls",
    group: "flagship",
    label: "A honeycomb, 3×",
    caption: "Seed 342 at tick 16,000, three times closer: green walls a few organisms wide stand round about a dozen dark chambers, with dark blue organisms inside. The cyan and orange body at the right is not part of it.",
    preset: COMB,
    seed: 342,
    ticks: 16000,
    zoom: 3,
    center: [392, 188],
  },
  {
    id: "v8-honeycomb-holes",
    group: "flagship",
    label: "The same place, 4,000 ticks earlier, 3×",
    caption: "The same view at tick 12,000: one broad green body, with the first few small holes near its middle.",
    preset: COMB,
    seed: 342,
    ticks: 12000,
    zoom: 3,
    center: [392, 188],
  },
  {
    id: "v8-honeycomb-without",
    group: "control",
    label: "The same place without the nine blue organisms, 3×",
    caption: "An experiment, not a world left to itself: the nine dark blue organisms were taken out at tick 12,000. At tick 16,000 the green family has one large gap with a green core in it, and no honeycomb.",
    preset: COMB,
    seed: 342,
    ticks: 16000,
    knockout: { tick: 12000, lineage: 529404 },
    zoom: 3,
    center: [392, 188],
  },
  {
    id: "v8-wall-rare",
    group: "control",
    label: "A thin wall, 1.5% of births mutate",
    caption: "Two families written by hand under one still lamp, 24,000 ticks after mutation was switched on. 1.5% of births mutate, and the orange family still stands as a thin line round the pink body.",
    preset: ANATOMY,
    seed: 216,
    ticks: 44000,
    start: { file: "new-rare-start-s10.flv8", sha256: "4fe838ec6f7e311399e66868eb73dba0d692f5239bd9260b8af03f50f1e1b54c", tick: 20000, grid: 256 },
    zoom: 1.4,
  },
  {
    id: "v8-wall-common",
    group: "control",
    label: "The same start, 9% of births mutate",
    caption: "The same two families from the same saved moment, equally long, with the newest world's 9% of births mutating: the orange family is a wide haze, and its line is gone.",
    preset: ANATOMY,
    seed: 216,
    ticks: 44000,
    start: { file: "new-base-start-s10.flv8", sha256: "4e0f0758dc8d132cae892ebd79d0d3f2298c20bd29f161aa80b587d22e69ff49", tick: 20000, grid: 256 },
    zoom: 1.4,
  },
  {
    id: "v8-lamps-wide",
    group: "flagship",
    label: "Slow world under drifting lamps, all of it",
    caption: "Seed 203 at tick 32,000: dozens of separate bodies of many colours on black, among them a layered blue, pink and red one at the top right.",
    preset: LAMPS,
    seed: 203,
    ticks: 32000,
  },
  {
    id: "v8-lamps-body",
    group: "flagship",
    label: "The layered body, 4×",
    caption: "The same world and tick, four times closer: a pink outer layer, a blue layer curving inside it, and a red centre with a small dark core of its own.",
    preset: LAMPS,
    seed: 203,
    ticks: 32000,
    zoom: 4,
    center: [826, 200],
  },
  {
    id: "v8-lamps-cells",
    group: "flagship",
    label: "Single organisms, 20×",
    caption: "The same world and tick, twenty times closer, at that body's lower edge: blue, brown and pink organisms keep to separate layers, with a dark gap along part of the join. Each bead is one organism with its own network.",
    preset: LAMPS,
    seed: 203,
    ticks: 32000,
    zoom: 20,
    center: [826, 272],
  },
  {
    id: "v8-lamps-seed",
    group: "flagship",
    label: "Another seed, all of it",
    caption: "Seed 202 at tick 24,000, with more black between its bodies: a folded red one at the right edge and a yellow-green one near the middle.",
    preset: LAMPS,
    seed: 202,
    ticks: 24000,
  },
  {
    id: "v8-mosaic-wide",
    group: "flagship",
    label: "Slow world, all of it",
    caption: "Seed 107 at tick 48,000: a coiled green body with a red band inside the coil, set in pocketed tissue, beside a bright sheet full of holes and a dense blue body.",
    preset: MOSAIC,
    seed: 107,
    ticks: 48000,
  },
  {
    id: "v8-mosaic-holes",
    group: "flagship",
    label: "The sheet with holes, 3×",
    caption: "The same world and tick, three times closer: thin bridges between dark holes, and a rim where the sheet meets its neighbours.",
    preset: MOSAIC,
    seed: 107,
    ticks: 48000,
    zoom: 3,
    center: [796, 588],
  },
  {
    id: "v8-mosaic-cells",
    group: "flagship",
    label: "Single organisms, 20×",
    caption: "The same world and tick, twenty times closer, on that sheet: each bead is one organism with its own network, and the bridge on the left is one or two of them wide.",
    preset: MOSAIC,
    seed: 107,
    ticks: 48000,
    zoom: 20,
    center: [752, 566],
  },
  {
    id: "v8-mosaic-net",
    group: "flagship",
    label: "Another seed, all of it",
    caption: "Seed 112 at tick 56,000, first run after the settings were fixed: a large purple body with an orange core, wrapped in fine nets.",
    preset: MOSAIC,
    seed: 112,
    ticks: 56000,
  },
  {
    id: "v8-mosaic-net-close",
    group: "flagship",
    label: "Its net, 4×",
    caption: "Seed 112 at tick 56,000, four times closer: a net of fine strands around open holes, beside an orange body.",
    preset: MOSAIC,
    seed: 112,
    ticks: 56000,
    zoom: 4,
    center: [150, 370],
  },
  {
    id: "v8-tissue-wide",
    group: "flagship",
    label: "Tissue world, all of it",
    caption: "The tissue film's world at tick 3,000: joined bodies of uneven shape, some with cores and holes, and black gaps between them.",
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
    caption: "The tissue film's world, lamps and seed, but no child inherits anything: a grey dust, thicker under the lamps.",
    preset: TISSUE,
    seed: 55,
    ticks: 3000,
    model: "field-ecology-v8-fresh-offspring",
  },
  {
    id: "v8-ctrl-no-push",
    group: "control",
    label: "Energy cannot push",
    caption: "The tissue film's world, lamps and seed, but gradients of energy move nobody: small solid lumps, one colour each.",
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

const PUBLISHED = join(WEB, "lib", "v8-stills.json");
const only = options.get("only")?.split(",");
for (const id of only ?? []) if (!SPECS.some((spec) => spec.id === id)) throw new Error(`no still is called ${id}`);
const wanted = (spec: Spec) => !only || only.includes(spec.id);
const world = (spec: Spec) => [spec.preset, spec.model ?? "", ...(spec.set ? [spec.set] : []), spec.seed, spec.ticks, JSON.stringify(spec.knockout ?? ""), spec.start?.sha256 ?? ""].join("|");
const picture = (directory: string, tick: number) => join(directory, `t${String(tick).padStart(7, "0")}.png`);
const quoted = (args: string[]) => args.map((arg) => (arg.includes('"') ? `'${arg}'` : arg)).join(" ");
const kept = only
  ? (JSON.parse(readFileSync(PUBLISHED, "utf8")) as {
      revision: string;
      flife_sha256: string;
      jpeg: string[];
      stills: { id: string; preset_revision?: string; jpeg?: string[] }[];
    })
  : undefined;
// The record's `revision` is one commit for the whole set, and most presets are newer than it. So each still also
// names the last commit that changed its own preset.
const presetRevision = (spec: Spec) => run("git", ["log", "-1", "--format=%H", "--", spec.preset]).trim();
const flifeSha = sha256(flife);
const setSha = kept?.flife_sha256 ?? flifeSha;
const encodedAs = (setting: string[]) => (setting.join(" ") === JPEG.join(" ") ? {} : { jpeg: setting });

const stills = SPECS.map((spec) => {
  if (!wanted(spec)) {
    const still = kept?.stills.find(({ id }) => id === spec.id);
    if (!still) throw new Error(`${spec.id} was never published: name it in --only`);
    const preset_revision = still.preset_revision ?? presetRevision(spec);
    const { jpeg = kept?.jpeg ?? JPEG, ...rest } = still;
    return { ...rest, label: spec.label, caption: spec.caption, preset_revision, ...encodedAs(jpeg) };
  }
  const preset = Bun.TOML.parse(readFileSync(join(REPO, spec.preset), "utf8")) as { seed: number; model: string; world: { grid_width: number } };
  const founding = ["v8", "run", spec.preset, "--backend", "metal"];
  if (spec.seed !== preset.seed) founding.push("--seed", String(spec.seed));
  if (spec.model) founding.push("--set", `model="${spec.model}"`);
  if (spec.set) founding.push("--set", spec.set);
  const from = spec.saved ?? spec.ticks - SETTLE;
  if (from > spec.ticks - SETTLE) throw new Error(`${spec.id}: a reopened world runs ${SETTLE} ticks or more before its picture`);
  const shares = spec.saved !== undefined || SPECS.some((other) => other !== spec && wanted(other) && world(other) === world(spec));
  const view = ["--width", String(SIZE), "--height", String(SIZE)];
  if (spec.zoom) view.push("--zoom", String(spec.zoom));
  if (spec.center) view.push("--center", spec.center.join(","));
  const args = [...founding, "--ticks", String(spec.ticks), ...view];
  const early = [...founding, "--ticks", String(from)];
  const settle = ["--backend", "metal", "--ticks", String(spec.ticks - from), ...view];
  const { knockout, start } = spec;
  if (start && (knockout || shares || spec.ticks - start.tick < SETTLE)) throw new Error(`${spec.id}: a hand-made start runs alone, for ${SETTLE} ticks or more`);
  const handmade = start ? ["--backend", "metal", "--ticks", String(spec.ticks - start.tick), ...view] : [];
  if (knockout && (shares || spec.ticks - knockout.tick < SETTLE)) throw new Error(`${spec.id}: a knockout runs alone, for ${SETTLE} ticks or more`);
  const grown = knockout ? [...founding, "--ticks", String(knockout.tick)] : [];
  const cut = knockout ? ["--lineage", String(knockout.lineage)] : [];
  const rest = knockout ? ["--backend", "metal", "--ticks", String(spec.ticks - knockout.tick), ...view] : [];

  const at = join(work, spec.id);
  mkdirSync(at, { recursive: true });
  const report = join(at, "report.json");
  const png = picture(at, spec.ticks);
  if (!existsSync(report) || !existsSync(png)) {
    console.error(`${spec.id}: flife ${start ? ["v8", "run", start.file, ...handmade].join(" ") : args.join(" ")}${knockout ? ` without family ${knockout.lineage} from tick ${knockout.tick}` : ""}`);
    const last = (printed: string) => printed.trim().split("\n").pop() ?? "";
    if (start) {
      const file = join(resolve(need("starts")), start.file);
      if (sha256(file) !== start.sha256) throw new Error(`${spec.id}: ${file} is not the start its record names`);
      writeFileSync(report, last(run(flife, ["v8", "run", file, ...handmade, "--pictures", at])));
    } else if (knockout) {
      const [saved, without] = [join(at, "saved.flv8"), join(at, "without.flv8")];
      const before = JSON.parse(last(run(flife, [...grown, "--checkpoint", saved]))) as { refused: number };
      run(flife, ["v8", "knockout", saved, ...cut, "--checkpoint", without]);
      const after = JSON.parse(last(run(flife, ["v8", "run", without, ...rest, "--pictures", at]))) as { refused: number };
      writeFileSync(report, JSON.stringify({ ...after, refused: before.refused + after.refused }));
    } else if (!shares) {
      writeFileSync(report, last(run(flife, [...args, "--pictures", at])));
    } else {
      const shared = join(work, `world-${createHash("sha256").update(world(spec)).digest("hex").slice(0, 12)}`);
      const checkpoint = join(shared, "world.flv8");
      const counted = join(shared, "report.json");
      if (!existsSync(counted)) {
        mkdirSync(shared, { recursive: true });
        writeFileSync(counted, last(run(flife, [...early, "--checkpoint", checkpoint])));
      }
      const before = JSON.parse(readFileSync(counted, "utf8")) as { refused: number };
      const after = JSON.parse(last(run(flife, ["v8", "run", checkpoint, ...settle, "--pictures", at]))) as { refused: number };
      writeFileSync(report, JSON.stringify({ ...after, refused: before.refused + after.refused }));
    }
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
    preset_revision: presetRevision(spec),
    model: spec.model ?? preset.model,
    ...(spec.set ? { set: spec.set } : {}),
    seed: spec.seed,
    grid: start?.grid ?? preset.world.grid_width,
    tick: counts.tick,
    live: counts.population,
    empty: Number(counts.empty_share.toFixed(4)),
    zoom: spec.zoom ?? 1,
    hardware: "Apple M5 Ultra, Metal",
    ...(flifeSha === setSha ? {} : { flife_sha256: flifeSha }),
    ...(start ? { handmade: { start_sha256: start.sha256, start_tick: start.tick } } : {}),
    command: start
      ? `flife v8 run START.flv8 ${quoted(handmade)} --pictures OUT`
      : knockout
      ? `flife ${quoted(grown)} --checkpoint WORLD.flv8 && flife v8 knockout WORLD.flv8 ${cut.join(" ")} --checkpoint WITHOUT.flv8 && flife v8 run WITHOUT.flv8 ${quoted(rest)} --pictures OUT`
      : shares
        ? `flife ${quoted(early)} --checkpoint WORLD.flv8 && flife v8 run WORLD.flv8 ${quoted(settle)} --pictures OUT`
        : `flife ${quoted(args)} --pictures OUT`,
    width: SIZE,
    height: SIZE,
    src: `/media/${name}`,
    sha256: hash,
    bytes,
  };
});

const manifest = {
  schema: "frankenlife.website-v8-stills.v1",
  revision: kept?.revision ?? revision,
  flife_sha256: setSha,
  jpeg: JPEG,
  report: "README.md, FieldEcologyV8",
  stills,
};
const path = publish ? PUBLISHED : join(work, "v8-stills.json");
writeFileSync(path, `${JSON.stringify(manifest, null, 2)}\n`);
console.error(`${stills.length} stills -> ${path}`);
