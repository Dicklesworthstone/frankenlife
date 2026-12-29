// Every film's world is a committed configuration: its preset, or, for a world
// with no preset, the file lib/content.ts filmNotes[id].config names (under
// experiments/). That file must describe the manifest's world (its name, model
// and seed), and the words beside the film must agree with it: a population
// ceiling the words name is the file's, and every frame sits at it; a film
// that names one v2 mechanism switches on exactly that one. The files sit at
// the repository root; a remote runner that syncs only web/ lacks them, and
// says so here.

import { describe, expect, test } from "bun:test";
import { existsSync, readFileSync } from "node:fs";
import { join } from "node:path";

import { chapters, filmFacts, filmNotes } from "@/lib/content";
import { type FilmManifest, films } from "@/lib/media";

const REPO = join(import.meta.dir, "..", "..");
const hasRepo = existsSync(join(REPO, "presets")) && existsSync(join(REPO, "experiments", "website-films"));

// The [v2.*] table that switches each mechanism on (crates/flife-core/src/v2.rs reads these tables).
const TABLE: Record<string, string> = { "vascular-field": "vascular", "pcp-polarity": "polarity" };

type Toml = { [key: string]: unknown };

/** The committed configuration a film's world ran. */
const configPath = (film: FilmManifest): string | undefined => film.world.preset ?? filmNotes[film.id]?.config;

/** The [v2.*] tables a configuration switches on, by name. */
function enabledV2(config: Toml): string[] {
  const on: string[] = [];
  for (const [name, table] of Object.entries((config.v2 ?? {}) as Toml)) {
    if (table && typeof table === "object" && (table as Toml).enabled === true) on.push(name);
  }
  return on;
}

/** The ceiling a sentence names ("population ceiling of 262,144"), if it names one. */
function namedCeiling(words: string): number | undefined {
  const found = /population ceiling of ([\d,]+)/.exec(words);
  return found?.[1] ? Number(found[1].replaceAll(",", "")) : undefined;
}

describe("film configurations", () => {
  test("every film names its configuration; v2 mechanism films name a known mechanism", () => {
    for (const film of films) {
      expect(configPath(film)).toBeDefined();
      if (
        !film.world.preset &&
        !film.world.model?.startsWith("field-ecology-v3") &&
        !film.world.model?.startsWith("field-ecology-v4") &&
        !film.world.model?.startsWith("field-ecology-v5") &&
        !film.world.model?.startsWith("field-ecology-v6") &&
        !film.world.model?.startsWith("field-ecology-v7") &&
        !film.world.model?.startsWith("field-ecology-v8")
      ) {
        expect(TABLE[filmNotes[film.id]?.mechanism ?? ""]).toBeDefined();
      }
    }
  });

  test.skipIf(!hasRepo)("each configuration is the manifest's world, as the words say (needs ../presets, ../experiments)", () => {
    for (const film of films) {
      const note = filmNotes[film.id];
      const config = Bun.TOML.parse(readFileSync(join(REPO, configPath(film) ?? ""), "utf8")) as Toml;
      expect(config.name).toBe(film.world.name);
      expect(config.model).toBe(film.world.model);
      // A V8 film may run its preset from another seed, which its command then names.
      const seed = /^flife v8 run \S+ --seed (\d+) /.exec(film.render.command)?.[1];
      expect(seed === undefined ? config.seed : Number(seed)).toBe(film.world.seed);

      const ceiling = (config.population as Toml).maximum_count as number;
      const named = namedCeiling(note?.line ?? "");
      if (named !== undefined) {
        expect(named).toBe(ceiling);
        expect(film.world.live.filter((count) => count !== ceiling)).toEqual([]);
      } else {
        expect(film.world.live.every((count) => count > 0 && count <= ceiling)).toBe(true);
      }

      const on = enabledV2(config);
      if (note?.mechanism) expect(on).toEqual([TABLE[note.mechanism] ?? "a mechanism the test knows"]);
      else if (film.world.model?.startsWith("field-ecology-v2")) expect(on).toEqual([]);
    }
  });

  test("the v2 films are the confluent world over the same ticks, drawn the same way, as the films' tile says", () => {
    const confluent = films.find((film) => film.id === "confluent");
    expect(confluent).toBeDefined();
    if (!confluent) return;
    const { from, to, every, seed, founders, grid, torus } = confluent.world;
    expect(filmFacts.tiles.some((tile) => tile.body.includes("regrow the confluent world from tick 0 with one mechanism on"))).toBe(true);
    for (const film of films.filter((each) => filmNotes[each.id]?.mechanism)) {
      expect([film.world.from.tick, film.world.to.tick, film.world.every]).toEqual([from.tick, to.tick, every]);
      expect([film.world.seed, film.world.founders, film.world.grid, film.world.torus]).toEqual([seed, founders, grid, torus]);
      expect(film.render.command).toBe(confluent.render.command);
      expect(film.render.camera?.options.zooms).toEqual(confluent.render.camera?.options.zooms);
    }
  });

  test("confluent v1/v2 films hold the 262,144 ceiling while v3, v4, v5, v6, v7 and v8 films self-regulate below their cap", () => {
    expect(films.filter((film) => filmNotes[film.id]?.mechanism).length).toBe(2);
    expect(films.filter((film) => film.world.model?.startsWith("field-ecology-v3")).length).toBe(2);
    expect(films.filter((film) => film.world.model?.startsWith("field-ecology-v4")).length).toBe(3);
    expect(films.filter((film) => film.world.model?.startsWith("field-ecology-v5")).length).toBe(3);
    expect(films.filter((film) => film.world.model?.startsWith("field-ecology-v6")).length).toBe(3);
    expect(films.filter((film) => film.world.model?.startsWith("field-ecology-v7")).length).toBe(3);
    expect(films.filter((film) => film.world.model?.startsWith("field-ecology-v8")).length).toBe(9);
    for (const film of films) {
      if (film.id === "v8-honeycomb") {
        // A quarter of the other V8 films' area, with its own ceiling (presets/honeycomb-lamps-v8.toml).
        expect(film.world.live.every((count) => count > 50_000 && count < 393_216)).toBe(true);
      } else if (film.world.model?.startsWith("field-ecology-v8")) {
        expect(film.world.live.every((count) => count > 100_000 && count < 3_145_728)).toBe(true);
      } else if (film.world.model?.startsWith("field-ecology-v7")) {
        expect(film.world.live.every((count) => count > 60_000 && count < 320_000)).toBe(true);
      } else if (film.world.model?.startsWith("field-ecology-v6")) {
        expect(film.world.live.every((count) => count > 30_000 && count < 160_000)).toBe(true);
      } else if (film.world.model?.startsWith("field-ecology-v5")) {
        expect(film.world.live.every((count) => count > 90_000 && count < 262_144)).toBe(true);
      } else if (film.world.model?.startsWith("field-ecology-v4")) {
        expect(film.world.live.every((count) => count > 50_000 && count < 524_288)).toBe(true);
      } else if (film.world.model?.startsWith("field-ecology-v3")) {
        expect(film.world.live.every((count) => count > 100_000 && count < 400_000)).toBe(true);
      } else {
        expect(film.world.live.filter((count) => count !== filmFacts.ceiling)).toEqual([]);
      }
    }
  });

  test("every film's pre-colon colour label fits the OpenGraph badge and every phone dock label stays compact", () => {
    for (const film of films) {
      expect(film.render.meaning.includes(":")).toBe(true);
      const shortColour = film.render.meaning.split(":")[0]?.trim() ?? "";
      expect(shortColour.length).toBeGreaterThan(0);
      expect(shortColour.length).toBeLessThanOrEqual(32);
    }
    for (const chapter of chapters) {
      expect(chapter.short.length).toBeGreaterThan(0);
      expect(chapter.short.length).toBeLessThanOrEqual(6);
    }
  });
});
