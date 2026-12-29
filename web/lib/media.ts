// The films' manifests (lib/films/<id>.json, each written by `bun run media`,
// scripts/media.ts, and listed in lib/films/index.ts) and the stills'
// (lib/stills.json, written by scripts/stills.ts), all committed. The files
// they name are outside git. Each film's video is one MP4 in the R2 bucket
// that worker.ts serves at /media/ (scripts/upload-media.ts puts it there from
// web/media-r2/). The posters, cards and stills are static assets in
// public/media/, and `bun run build` refuses to build unless each one is there
// with its manifest's SHA-256 (scripts/check-media.ts).

import controlsManifest from "./controls.json";
import { FILM_MANIFESTS } from "./films";
import stillsManifest from "./stills.json";
import v3StillsManifest from "./v3-stills.json";
import v4StillsManifest from "./v4-stills.json";
import v5StillsManifest from "./v5-stills.json";
import v6StillsManifest from "./v6-stills.json";
import v7StillsManifest from "./v7-stills.json";
import v8StillsManifest from "./v8-stills.json";

export const MEDIA_SCHEMA = "frankenlife.website-media.v1";

export type MediaFile = {
  /** Its path on the site, under /media/, named by its SHA-256. */
  src: string;
  sha256: string;
  bytes: number;
};

export type MasterVideo = {
  /** Path outside the site (never uploaded) where the archival MP4, at a lower CRF than the web's, was written. */
  path: string;
  sha256: string;
  bytes: number;
  crf: number;
  encode: string[];
};

export type SmallVideo = MediaFile & {
  width: number;
  height: number;
  /** The ffmpeg arguments that encoded it from the film's PNG frames. */
  encode: string[];
};

export type PosterAvif = MediaFile & {
  width: number;
  height: number;
  /** The ffmpeg arguments that made it from the poster JPEG (scripts/media-options.ts, buildPosterAvifArgs). */
  encode: string[];
};

export type FilmManifest = {
  schema: typeof MEDIA_SCHEMA;
  /** The film's id: lib/films/<id>.json, and the prefix of its files (scripts/media.ts --film). */
  id: string;
  /** The whole film as one MP4, served from R2 (worker.ts). */
  video: MediaFile & {
    width: number;
    height: number;
    fps: number;
    frames: number;
    /** The ffmpeg arguments that encoded it from flife's PNG frames. */
    encode: string[];
    /** The optional archival master of the same frames (scripts/media.ts --master-out), kept off the site. */
    master?: MasterVideo;
    /**
     * The same frames scaled down for a phone (scripts/media.ts --small), at its own CRF (--small-crf, in its
     * `encode`): what a narrow screen plays (components/film.tsx, PHONE), about half the bytes. Served from R2
     * like the film.
     */
    small?: SmallVideo;
  };
  poster: MediaFile & {
    frame: number;
    /**
     * The poster as an AVIF at the film's size, about a fifth of the JPEG's bytes (scripts/media.ts): what a page
     * shows until the film's first frame (components/film.tsx). The JPEG stays, for a browser without AVIF and for
     * the figures that magnify it (v8-mosaic's and v8-lamps' are 1600², to leave room in the static-media budget).
     */
    avif?: PosterAvif;
    /**
     * The poster at the phone encode's size, as an AVIF (scripts/media.ts, with `--small`): what a narrow screen
     * shows instead (PHONE). The 2160² JPEG is about 3 MB, which a phone on a slow network took past 16 s to
     * fetch, after the video's own first frame.
     */
    small?: PosterAvif;
  };
  /** The social card: a 1200 × 630 crop of film frame `frame` (scripts/media.ts). */
  social: MediaFile & { width: number; height: number; frame: number };
  world: {
    /** The repository preset whose configuration hash the run has. */
    preset: string | null;
    name: string;
    config_hash: string;
    seed: number;
    founders: number;
    grid: [number, number];
    /** The torus's extent in world units (the run's [world] width and height). */
    torus: [number, number];
    timestep: [number, number];
    /** The registered model the world runs (flife-core's registry). */
    model?: string;
    /**
     * The committed world the film starts from, by tick and digest. `flife v8` prints no digest, so a V8 film names
     * the SHA-256 of the lossless picture flife drew of that tick instead (scripts/media-v8.ts).
     */
    from: { tick: number; digest?: string; picture?: string };
    /** Each frame's tick and live organisms, in order. */
    ticks: number[];
    live: number[];
    every: number;
    /** The committed world at the last frame, named the same way. */
    to: { tick: number; digest?: string; picture?: string };
  };
  render: {
    /** The command, with the run directory as RUN and the frames as FRAMES. */
    command: string;
    /** Founding-only `field-ecology-v2` CLI feature flags (`--disable`/`--enable`/`--v1-compat`), if any. */
    features?: string[];
    /**
     * The camera path the film follows (CAMERA in the command), the rule
     * that chose it from a whole-world preview, and that rule's timings;
     * absent for a film of the whole torus.
     */
    camera?: {
      rule: string;
      options: { opening: number; transition: number; dwell: number; closing: number; zooms: number[] };
      keys: { tick: number; center: [number, number]; zoom: number }[];
    } | null;
    /** Each frame's zoom, as flife render recorded its view (1 is the whole torus). */
    zoom?: number[];
    mapping: string;
    meaning: string;
    look: string;
    /** `energy`, `composition`, `component-C`, `trail-carrier`, `vascular-conductance`, or `none` when hidden. */
    field_mapping: string;
    controllers: string;
    /** The commit the flife binary was built from: HEAD of a clean tree, or `--revision` (scripts/source-revision.ts). */
    revision: string;
    flife_sha256: string;
  };
};

/** Every film the page shows, in lib/films/index.ts's order; the first is the hero's opening film. */
export const films: FilmManifest[] = FILM_MANIFESTS;

/** The lead film, which the hero opens on and the share card is cut from. */
export const film: FilmManifest = (() => {
  const lead = films[0];
  if (!lead) throw new Error("lib/films/index.ts lists no film");
  return lead;
})();

/** A film by id; the page names only films lib/films/index.ts lists. */
export function filmById(id: string): FilmManifest {
  const found = films.find((entry) => entry.id === id);
  if (!found) throw new Error(`no film ${id} in lib/films/index.ts`);
  return found;
}

export const CONTROLS_SCHEMA = "frankenlife.website-controls.v1";

/** One still: a world drawn by `flife render` at the controls' tick, the whole torus. */
export type ControlStill = MediaFile & {
  /** `confluent` (the film's world), `chemistry-only` or `fresh-offspring`. */
  id: string;
  label: string;
  /** The registered model the world runs. */
  model: string;
  /** What the control takes away, in words; null for the film's world. */
  removed: string | null;
  /** The condition's rule, in words (crates/flife-cli/src/experiment.rs; flife-engine's world.rs). */
  rule: string;
  config_hash: string;
  /** Whether the still is byte for byte the film's poster, and so served as it. */
  poster: boolean;
  width: number;
  height: number;
  tick: number;
  /** Organisms alive at `tick`, as flife render recorded the frame. */
  live: number;
  /** The world's SHA-256 digest at `tick`: the render's end record. */
  digest: string;
  controllers: string;
  /** The showcase trial this run repeats, as experiments/showcase records it. */
  record: { trial: string; live: number; digest: string; distance: number; by_eye: string };
};

export type ControlsManifest = {
  schema: typeof CONTROLS_SCHEMA;
  /** The film's preset; each control is it with only `change` (and its name) altered. */
  preset: string;
  seed: number;
  tick: number;
  change: string;
  /** The torus in world units, each still showing all of it. */
  torus: [number, number];
  /** An organism's body diameter in world units (the preset's [contact] diameter). */
  body_diameter: number;
  /** The population ceiling, the same in every condition. */
  ceiling: number;
  render: { command: string; jpeg: string[]; mapping: string; meaning: string; look: string; field_mapping: string };
  record: { json: string; readme: string; rule: string };
  flife_sha256: string;
  flife_version: string;
  /** `git rev-parse HEAD` when it ran, and the paths under crates/ and presets/ then uncommitted. */
  revision: string;
  uncommitted: string[];
  host: string;
  date: string;
  stills: ControlStill[];
};

// A JSON import types each array as a list, not a pair; scripts/controls.ts writes the shape above.
export const controls = controlsManifest as unknown as ControlsManifest;

/**
 * Every file the films and the still sets serve as static assets from public/media/ (each film's poster, its
 * poster AVIFs, and its social card, and the stills), deduplicated by path. The films' videos are in R2 instead
 * (`filmVideos`).
 */
export function collectStaticMedia(
  filmManifests: readonly FilmManifest[],
  stillSets: readonly { stills: readonly MediaFile[] }[],
): MediaFile[] {
  return [
    ...new Map(
      [
        ...filmManifests.flatMap((filmManifest) => [
          filmManifest.poster,
          ...(filmManifest.poster.avif ? [filmManifest.poster.avif] : []),
          ...(filmManifest.poster.small ? [filmManifest.poster.small] : []),
          filmManifest.social,
        ]),
        ...stillSets.flatMap((set) => set.stills),
      ].map((file) => [file.src, file]),
    ).values(),
  ];
}

/** One v2 still (scripts/stills.ts): a world from a v2 preset or one of its controls, drawn at the Stage-2 tick. */
export type V2Still = MediaFile & {
  id: string;
  set: "v2-controls" | "v2-views";
  bundle: "tissue" | "supercolony";
  condition: "treatment" | "v1-compat" | "fresh-offspring";
  label: string;
  caption: string;
  preset: string;
  model: string;
  seed: number;
  config_hash: string;
  features: string[];
  width: number;
  height: number;
  tick: number;
  live: number;
  digest: string;
  view: { center: [number, number]; zoom: number };
  command: string;
  meaning: string;
  /** The Stage-2 record this world's digest and live count equal, when the script was given the summary. */
  stage2: { bundle: string; condition: string; seed: number; live: number } | null;
};

export type StillsManifest = {
  schema: "frankenlife.website-stills.v1";
  tick: number;
  jpeg: string[];
  stage2: string | null;
  flife_sha256: string;
  /** The commit the flife binary was built from (scripts/source-revision.ts). */
  revision: string;
  stills: V2Still[];
};

/** The v2 stills (lib/stills.json, written by scripts/stills.ts). */
export const stills = stillsManifest as unknown as StillsManifest;

/** One Version 3 / V3.1 still: a real Voronoi cellular render of a committed `.v3epoch` snapshot. */
export type V3Still = MediaFile & {
  id: string;
  group: "flagship" | "g9";
  label: string;
  caption: string;
  preset: string;
  model: string;
  seed: number;
  grid: number;
  tick: number;
  live: number;
  zoom: number;
  hardware: string;
  command: string;
  width: number;
  height: number;
};

export type V3StillsManifest = {
  schema: "frankenlife.website-v3-stills.v1";
  revision: string;
  jpeg: string[];
  report: string;
  stills: V3Still[];
};

/** The Version 3 / V3.1 stills (lib/v3-stills.json). */
export const v3Stills = v3StillsManifest as unknown as V3StillsManifest;

/** The Version 4 stills (lib/v4-stills.json). */
export const v4Stills = v4StillsManifest as unknown as { schema: string; stills: V3Still[] };

/** The Version 5 stills (lib/v5-stills.json). */
export const v5Stills = v5StillsManifest as unknown as { schema: string; stills: V3Still[] };

/** The Version 6 stills (lib/v6-stills.json). */
export const v6Stills = v6StillsManifest as unknown as { schema: string; stills: V3Still[] };

/** The Version 7 stills (lib/v7-stills.json). */
export const v7Stills = v7StillsManifest as unknown as { schema: string; stills: V3Still[] };

/** One Version 8 still (scripts/stills-v8.ts): a world grown from its preset and drawn by the one command it names. */
export type V8Still = Omit<V3Still, "group"> & {
  group: "flagship" | "control";
  /** The share of the field's cells with no organism in them. */
  empty: number;
  /** One setting of `preset` changed for this world, as `flife --set` takes it. */
  set?: string;
  /** An experiment on organisms written by hand: the saved world its command starts from. `preset` only gave it its constants. */
  handmade?: { start_sha256: string; start_tick: number };
};

/** The Version 8 stills (lib/v8-stills.json). */
export const v8Stills = v8StillsManifest as unknown as { schema: string; revision: string; stills: V8Still[] };

/** Every static file the site serves from /media/ (public/media/), once each, as the manifests name them. */
export const staticMedia: MediaFile[] = collectStaticMedia(films, [
  controls,
  stills,
  v3Stills,
  v4Stills,
  v5Stills,
  v6Stills,
  v7Stills,
  v8Stills,
]);

/** A film's videos: the film, then its phone encode if it has one, each as the site names it. */
export function videosOf(filmManifest: FilmManifest): MediaFile[] {
  const { video } = filmManifest;
  const files = [{ src: video.src, sha256: video.sha256, bytes: video.bytes }];
  if (video.small) files.push({ src: video.small.src, sha256: video.small.sha256, bytes: video.small.bytes });
  return files;
}

/** Every film's videos, served from R2 at their `src` (worker.ts). */
export const filmVideos: MediaFile[] = films.flatMap(videosOf);
