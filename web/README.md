# FrankenLife website

The project's page: Next.js 16 as a static export, served by Cloudflare as Workers static assets behind a
small Worker that streams the films from R2 (`wrangler.jsonc`, `worker.ts`). It shows twenty-six films rendered by
`flife` from committed worlds, from the v1 confluent world to field-ecology-v8's slow worlds, with a readout of each
frame's tick and live organisms taken from flife's own records. The Rust workspace does not
build or read this directory (`.rchignore` keeps it out of remote builds too).

Every word and figure outside the explainers is in `lib/content.ts`. Each one is stated by the
repository (README.md, the plan, the crates' CONTRACT.md files, experiments/fl048 and
experiments/showcase, experiments/v2-emergence) or recorded in a manifest (`lib/films/<id>.json`,
`lib/controls.json`, `lib/stills.json`); `branchObservation` is the
one figure the page observed itself, with its date, host and binary. Change the page's claims when the
repository's change.

## The page's design

The page is twelve chapters, defined by `chapters` in `lib/content.ts`: the world, why it is different, how
it works, one each for versions 2 to 8, what it can show, and how to use it. The header's chapter links (a bottom
dock below 1,024 px, where they do not fit beside the name), each
chapter's index and every section's number ("03.2") come from that list, so adding a section there is
enough to number and link it. `components/section.tsx` has the two section layouts: `wide`, where an
explainer gets the full width under its heading, and `split`, a sticky heading beside lists and prose.

The look is a specimen under an instrument, always dark, in the FrankenSuite's green. The film is the
hero's picture, not a decoration. Each chapter wears one colour of the film's lineage palette
(`lib/palette.ts`) as `--chapter`, the way the film colours each founder's descendants. Corner ticks
(`Reticle` in `components/franken.tsx`) frame anything that is a specimen or a figure. Surfaces are
`panel`s; blurred glass is kept for the floating header and dock. Lists are ruled rather than boxed.
`app/globals.css` holds the tokens, the display sizes and the muted text tone, which is raised from
Tailwind's slate-500 to meet WCAG AA contrast (4.5:1) on every panel, not only the ink; SVG labels take
the same grey as `TONE.muted`, and the film's violet takes `VIOLET_TEXT` as words (`lib/palette.ts`).
Something dimmed to show what is not chosen keeps its words at 4.5:1: an arrow can fade, its label only
to 0.7, and a key outside the chosen group loses its colour, not its legibility. A box that scrolls
sideways with nothing focusable in it takes `tabIndex={0}`, so a keyboard can scroll it, and a control's
accessible name contains the words it shows, so a voice command finds it. axe-core 4.14 found no
violations on 2026-11-25 at 320, 390 and 1,440 px, in every tab, view and opened `<details>`; measured
from pixels (axe leaves text over gradients and other text undecided), every line of text met AA at 390
and 1,440 px in 81 states, apart from disabled controls and the keyboard picture's dead keys. Every
control is at least 24 px square on a phone (WCAG 2.5.8; axe ships the rule off, so run it by name):
below 640 px the Studio's keyboard splits in two halves, which is what keeps its keys wide enough.
With WCAG 1.4.12's text spacing forced on (letters 0.12em, words 0.16em, lines 1.5), no text overlaps
or is cut off at 390, 768 or 1,440 px, so a label wraps rather than truncating with an ellipsis, and a
heading's long word may break; at 320 px only the life cycle's "Sense" and "Divide" reach past the ring's
drawing, by 5 and 7 px. Anything that moves by itself for more than five seconds has a control that
stops it (the films, the life cycle, the brain's flowing connections), and stands still under reduced
motion. Whatever pointing shows, the keyboard reaches too (the weight grid steps by arrow keys), and
nothing is said only in a hover title. The focus ring is one unlayered rule in `app/globals.css`, so no
utility removes it (forced colours keep outlines and drop box-shadow rings); a control that fills an
overflow-hidden frame takes `focus-inset`, which draws it inside. Tabbing through every stop at 390 and
1,440 px (239 and 265) and shooting each focused and unfocused, every one changes visibly.

## The explainers

`components/explain/` shows what the project does rather than only saying it. Each figure wears a badge
(`DemoFrame`'s `basis`) that says what it is, so none is mistaken for a run:

| Badge | Meaning | Figures |
|---|---|---|
| The rule, computed here | The model's rule recomputed in the browser on hand-sized numbers, beside its plausible wrong version; it starts at an Appendix C fixture's numbers and says when the answer matches the plan's; also the deterministic `field-ecology-v2` ABI & CLI toggle calculator | `fixture-bench.tsx` (C.1, C.3, C.2, C.9, C.11, C.15, C.5), `v2-explorer.tsx` |
| Derived · arithmetic, not a benchmark | Arithmetic from stated assumptions | `scale.tsx` (README "Why the scale is hard") |
| From the record | Figures an experiment or contract records | inside `weights.tsx` and `scale.tsx` |
| Diagram · not simulation output | How the software is organised | `life-cycle.tsx`, `brain.tsx`, `weights.tsx` (seeded illustrative weights), `tick-pipeline.tsx`, `branches.tsx` (toy digests), `studio-keys.tsx`, the zoom ladder's last two rungs |
| Rendered by flife · not drawn | Pixels `flife render` drew from a committed world; a manifest says how | the film, the zoom ladder's first three rungs (`zoom-ladder.tsx`, the film's poster and social card), `controls-trio.tsx` |
| A toy in your browser · not FrankenLife | A small simulation written for the page, with four of the model's kinds of rule at toy scale; not FrankenLife's code, and nothing it shows is a result | `miniature.tsx` |

Each figure's caption names the plan section, the crate file that implements the rule and, for the
fixtures, the Rust test that checks the same answer. The pure arithmetic is in `fixture-math.ts`,
`scale-math.ts`, `brain-math.ts`, `tick-machine.ts`, `branch-model.ts`, `zoom-ladder-geometry.ts` and
`miniature-engine.ts`, and `bun test` checks it against the plan's stated answers (typed in separately,
never computed by the code under test). The toy world uses only `+ − × ÷` and rounding down, which every
browser computes to the same bit, so a seed replays to the same digest anywhere; its uptake is the same
largest-remainder rule as fixture C.1, and a test holds the two to each other. The
Studio's keys come from `crates/flife-studio/src/controls.rs`; change `studio-keymap.ts` when they do.
Animations stop off screen and never run for a reader who asks for less motion.

Bun only:

```bash
cd web
bun install
bun run dev          # http://localhost:3000 with the posters and stills in public/media/; no film plays (they are in R2)
bun run preview      # build, then the Worker locally (wrangler dev), with the films from the real R2 bucket
bun run typecheck
bun test             # worker.ts's byte serving and share-image type, the director's camera and card frame,
                     # the controls' manifest against the record, the explainers' arithmetic against the
                     # plan's fixtures, the toy world's determinism
bun run build        # refuses unless public/media/ holds exactly the manifest's files
bun run upload-media # put each film's MP4 from media-r2/ into the R2 bucket frankenlife-media
bun run deploy       # build, upload-media, `wrangler deploy`, then check the live films' bytes (needs `wrangler login`)
```

## Local recording comparisons

`public/recording.html` and `public/recording.js` also run directly from the offline package. Open two
simulation-time recording folders to align playback at their shared sampled ticks. **Paired measurements**
accepts a JSON report from `flife compare` whose final tick, configuration hashes and scientific digests
match the recordings. Folder order does not change which values are control or treatment.

Reports made with `--region X,Y,RADIUS` add a separate periodic-disk table beside the whole-world
measurements: organism, lineage and field-cell counts; organism, field and total energy; and nutrient
and trail carrier energy when recorded. The disk's centre and radius are shown in world units.
Measurements appear only at exact report ticks. Incomplete or misaligned regional samples and invalid
signed differences are refused. Older reports without regional or carrier measurements remain usable;
an unavailable trail is never displayed as measured zero.

**Measurements over time** plots the report's actual observations as control circles and treatment squares.
Choose a measurement and either the whole world or the selected region to follow a perturbation's recovery
across the interval. The chart does not estimate intermediate values. The outlined points identify the
displayed tick when that tick was measured; the exact selected values and treatment-minus-control difference
remain available below the chart. A measured tick without a frame shared by both recordings is still shown,
but cannot seek to a different tick in its place. Choose a point, use the chart's left/right arrows and
Home/End followed by Enter, or use **Measured tick** and **Show recorded frame**.

**Jump to an intervention** includes both recordings' applied commands. Headless recordings carry these
commands in their manifests; Studio recordings each accept their own SHA-256-verified timeline. Labels
identify first/second recordings and become control/treatment after a matching report is loaded. Command
numbers are local to each recording, so identical numbers in sibling branches remain separate events.
An intervention opens the first shared frame at or after its publication tick within the displayed interval.
Replacing or removing a comparison discards its timeline and measurements while retaining the first
recording's verified commands.

`node --test web/scripts/recording.test.mjs` from the repository root exercises the local recording path,
including chart coordinates, exact shared-frame selection, carrier availability and session-local commands.
The same command also runs real-browser file-input, keyboard, chart and independent-timeline regressions
when Playwright and Chromium are already installed. Otherwise those browser cases explicitly skip.
`FLIFE_CHROMIUM_EXECUTABLE` can select an existing Chromium executable, and Node's `NODE_PATH` can locate an
existing Playwright installation; neither is a production dependency of the local viewer.

## Local experiment recovery

`public/trajectories.html` and `public/trajectories.js` open native `frankenlife.trajectories.v1` NDJSON
directly in the browser, including from the offline package. Generate a stream with:

```sh
flife trajectories runs/repair --measure region_live,region_lineages_alive,region_total_energy > recovery.ndjson
flife trajectories runs/repair --measure cumulative_births,cumulative_deaths,cumulative_emission_paid,cumulative_uptake_granted > recovery-processes.ndjson
flife trajectories runs/repair --per-seed --measure population,cumulative_births,cumulative_deaths > seed-recovery.ndjson
```

Regional selections require an experiment recorded with `regional_metrics = true`; omit `--measure` for
the original whole-world measures. Open `trajectories.html`, choose the file, then select a condition,
seed split and measurement. Discovery and held-out evidence stay separate. The page shows recorded
control/treatment means and paired treatment-minus-control differences at the actual observed ticks.
Each tick uses its own usable paired cohort; coverage can change as runs end or observations become
unavailable. Difference ranges are the minimum and maximum across usable pairs, not confidence intervals.

With `--per-seed`, the Seed selector also opens an individual control/treatment history. Each side is
plotted independently: a treatment observation remains visible when its control has no sample, and
vice versa. The selected tick distinguishes no observation from an observed but undefined measure,
and shows a difference only when both values exist. This makes outlying responses and changes in the
aggregate cohort inspectable without averaging them away. Old exports remain usable in aggregate mode;
the page explains how to export individual values instead of inferring them from the means.

Cumulative measures show totals recorded from tick zero through each observed tick: births, deaths,
viable and capacity-refused birth attempts, paid emission, uptake grants, external injection/removal
and dissipation. Their displayed basis distinguishes them from current holdings or rates. Each seed's
native exporter accumulates its own contiguous windows before pairing, including when the two runs
have different observation windows.

The selected observation exposes exact values, units, measurement basis and its paired, unpaired and
undefined seed lists. Unavailable values remain undefined and real zero remains zero. Run endings stay
visible alongside earlier observations, including failures and capacity pauses. Regional streams identify
their periodic measurement disk. Seed identities retain their exact unsigned 64-bit values.

The reader requires a complete stream and checks its declared counts and the fields used by the viewer
before replacing the current experiment. Files are read locally with explicit size and observation
limits; there is no upload or server dependency. The page does not interpolate missing observations.
Detailed imports additionally check the declared seed order, observation flags, per-seed differences,
aggregate consistency, exact run sample counts and endpoint coverage. Observation presence must agree
across measures at the same tick. At most 100,000 individual seed rows are retained, alongside the
existing 32 MiB file and 50,000 measurement-point limits; export fewer measures for larger experiments.

Run `node --test web/scripts/trajectories.test.mjs` for the stream, grouping, coverage and chart regressions.

## The films

The videos, posters and social cards stay out of git, like every FrankenLife recording (AGENTS.md). Each
film has a committed manifest, `lib/films/<id>.json`, written by `bun run media --film <id>`; it names
each file by its SHA-256 and records how it was made: the world (preset, configuration hash, seed, torus,
the starting tick and digest), every frame's tick and live count, the render command, flife's revision and
binary hash, and the ffmpeg arguments. `lib/films/index.ts` lists the films the page shows, in the hero's
order; the first, now Version 8's `v8-anatomy`, opens the page and the share card is cut from it. The explainers
(the zoom ladder, the controls) are cut from the v1 confluent film; `confluent-veins` (vascular-field) and
`confluent-polarity` (pcp-polarity) are its world with one v2 mechanism on; versions 3 to 7 have two or three
films each, made by their own `scripts/media-v3.ts` to `media-v7.ts`. A world without a preset names its committed configuration in `lib/content.ts`
(`filmNotes`), and `lib/film-configs.test.ts` checks that configuration against the manifest. To add a film,
list its manifest in `lib/films/index.ts` and move the files of any film it replaces from `public/media` to
`media-retired/`.

Until a film's first frame, the page shows its poster as an AVIF: 1080² on a phone, which plays the 1080²
encode (`poster.small`, about 250 KB), and the film's own size elsewhere (`poster.avif`, about 650 KB),
against the 2160² JPEG's 1 to 4 MB, which stays for a browser without AVIF and for the figures that zoom into it
(`buildPosterAvifArgs` in `scripts/media-options.ts`, which `scripts/media.ts` runs). Under Lighthouse's
mobile throttling the JPEG took more than 16 s on a phone, and the page's largest paint waited 10 s for the
video. A picture under the video chooses the poster, since a video's own poster attribute names one file for
every screen, and the video waits for it (`preload="none"` until then): streaming at once, it slowed the
poster by about 1.3 s. Nothing below the hero loads with the page (checked at 390, 768, 1,024, 1,440 and
1,920 px). `loading="lazy"` was not enough for that: Chrome fetches a lazy image well before it is on screen,
and on desktops the zoom ladder's 3 MB JPEG and its 444 KB card came with the page, so the ladder shows the
hero's AVIF until it is on screen and loads them then. An image that is also a CSS background (the controls'
loupe) waits for its lazy `<img>`. Measured on frankenlife.org on 2026-11-26, cold, three or four runs
each: the largest paint (the poster) now comes at 3.8 s on a 390 px phone under that throttling (10.1 s
before), and at 1.1–1.2 s on a 1,024 or 1,440 px desktop over 10 Mbps with 40 ms round trips (3.0–3.1 s
at 1,440 before; 1.5–1.8 s with the AVIF poster while the ladder's JPEG still came with the page).
Safari's and Firefox's engines behave the same, checked on the live site in headless WebKit (Playwright
1.65.1's build 2388) and Firefox 159 (its build 1572) at 390 and 1,440 px:
- with the MP4 held back, the poster shows under the video, which is transparent until its first frame;
- the film plays once its data comes;
- a pause pressed before the poster arrives stays;
- under reduced motion it loads its first frame without playing;
- the ladder swaps to its JPEG once it is on screen.

Playwright's Firefox has no phone emulation, so there 390 px is only a narrow window; the phone poster and
encode were still the ones chosen, since the page picks them by the viewport's size. Firefox did not start
the ladder's lazy image before it neared the screen. Scrolled through a screen at a time at both widths,
the whole page logged no errors in either engine, did not overflow sideways, and left the same elements
hidden in both. At 390 px Firefox counted 7 more of the ladder's hidden network lines; it measures them as
larger boxes.

Three v2 films of denser worlds (`presets/morphogenesis-tissue-v2-dense.toml`,
`presets/supercolony-v2-dense.toml`, rendered 2026-11-24) were taken down the same day: in motion they
shimmer and are hard to read, nothing like the confluent film. `experiments/website-films/README.md`
records them. Before rendering a film, render a few dozen consecutive frames small and look at them in
motion beside the confluent film's; run one render at a time, since three 2160 × 2160 renders of 524,288
organisms at once exhausted the machine's memory.

The confluent film (`lib/films/confluent.json`) was made this way:

```bash
# From the repository root: the confluent preset run to tick 2,400, where its trial was scored,
# kept in RUN (about 20 minutes on 14 workers of an M5 Ultra).
cargo build --release -p flife-cli
target/release/flife run presets/confluent-world.toml --ticks 2400 --cpu-workers 14 --run-dir RUN

# From web/: 401 frames from tick 2,400 to 5,600, one every 8 ticks, 1080 × 1080, each organism drawn as a
# lit sphere at its body's size and coloured by founder lineage, without the field. Paths are relative
# to where you run it; keep WORK (several hundred MB of PNGs) outside the repository.
bun run media --film confluent --flife ../target/release/flife --run-dir ../RUN --work WORK \
  --ticks 3200 --every 8 --field none --look sphere --color lineage --zooms 1.6,3,2.2,5,2.6 --cpu-workers 24

# 4K at 60 fps (`bun run media:4k60` sets --ticks 3200 --every 2: 1,601 frames from tick 2,400 to
# 5,600, 26.7 s, 2160 × 2160, CRF 30, one MP4 per film into media-r2/ for R2, and --small 1080
# --small-crf 26, the same frames at 1080 × 1080 for phones; later flags win, so --width 3840
# --height 2160 gives 16:9, with a 1920 × 1080 phone encode). --master-out adds an archival encode at CRF 16:
bun run media:4k60 -- --film confluent --flife ../target/release/flife --run-dir ../RUN --work WORK-4K60 \
  --field none --look sphere --color lineage-energy \
  --zooms 1.6,3,2.2,5,2.6 --master-out ../exports/film-4k60-master.mp4 --cpu-workers 24

# The two v2 films: the confluent world as field-ecology-v2 with one mechanism on, at the engine's
# defaults, from the configurations committed in experiments/website-films/ (its README, round 3,
# says how they were chosen). From the repository root, run each to tick 2,400 (10 to 20 minutes;
# a run or render of this world peaks near 19 GiB, so run one at a time):
target/release/flife run experiments/website-films/confluent-veins.toml --ticks 2400 --cpu-workers 14 --run-dir RUN-VEINS
# Then from web/, the confluent film's recipe. Each was first rendered whole at 1080 and looked at
# shot by shot; the 4K pass took that pass's preview with --preview-from, which gives the same camera:
bun run media:4k60 -- --film confluent-veins --flife ../target/release/flife --run-dir ../RUN-VEINS --work WORK-VEINS \
  --field none --look sphere --color lineage-energy \
  --zooms 1.6,3,2.2,5,2.6 --master-out ../exports/confluent-veins-4k60-master.mp4 --cpu-workers 14
# confluent-polarity: the same, from experiments/website-films/confluent-polarity.toml.

# Widescreen 16:9 4K60 from a fresh field-ecology-v2 preset with V2-16 overlays and founding toggles:
bun run media:4k60 -- --film colony-wide --flife ../target/release/flife --config ../presets/supercolony-v2.toml --work WORK-V2 \
  --width 3840 --height 2160 \
  --field vascular-conductance --look glow --color lineage \
  --disable oases --master-out ../exports/supercolony-4k60-master.mp4
```

Without `--cpu-workers`, both renders run on the preset's `[execution] cpu_workers`, one thread for the
showcase presets. No result depends on the count.

`scripts/media.ts` accepts either `--run-dir DIR` (resuming from its newest checkpoint, matching `flife render --run-dir`)
or `--config PATH` (founding a fresh configuration). Founding-only `field-ecology-v2` toggles (`--disable`, `--enable`,
`--v1-compat`, validated against the 21 canonical slugs plus `all-v2`, `bundle-a`, `bundle-b`) are passed in exact CLI
order with `--config` and refused with `--run-dir` per `INV-14`. Both `--size S` (square) and independent `--width W
--height H` (e.g. `2160 × 2160` or `3840 × 2160`, even integers for 4:2:0) are supported alongside arbitrary positive
`--fps` (including `--fps 60`). Each film is one MP4, `<id>-<hash>.mp4`, encoded at its CRF alone with a
keyframe every second so a seek lands quickly, written to `media-r2/` (outside git) and served from R2 by
`worker.ts`; Cloudflare's 25 MiB limit applies only to static assets, which the films no longer are.
`--small HEIGHT` also encodes the same frames scaled to that height, `<id>-small-<hash>.mp4`, at
`--small-crf` (default `--crf`): the player's `<source media>` gives it to screens at most 640 CSS pixels
wide or tall (`components/film.tsx`, `PHONE`). That is phones either way up, since the 4K film's H.264
level 5.2 is more than some phones decode (the 1080 encode is level 4.2) and an upright phone would
scale most of its pixels away, and short windows, where the hero film is drawn small. At 1080, CRF 30
smeared single bodies that the 4K encode keeps when scaled down; CRF 26 matched it, at about 56% of the
4K film's bytes. `--master-out PATH` (outside `public/media/`) also encodes one archival MP4 from the
same PNG frames.

`presets/confluent-world.toml` was chosen by outer searches and by eye, under the registered contact model;
`../experiments/showcase/README.md` states how (stages C and E).

The camera (`--camera auto`, the default) is chosen from the run itself: `scripts/media.ts` first renders the
same ticks small, as raw dots, and `scripts/director.ts` reads those frames' pixels to find where the organisms
are changing most, then writes the path that `flife render --camera` follows. The film opens on the whole
torus for 35% of its length, so the world can be seen evolving before the first zoom, and closes on it for
at least 10%; in between it eases into the most active region of each shot. Each shot spans 51–102 world
units on any torus of 128 units or more: the zooms are written for a 256-unit torus and scaled to the
run's, never below 1.25. The rule is stated in
`director.ts` and recorded in the manifest with every key. The camera is presentation only, and the script
checks that the preview and the film end on the same world digest. `--camera none` films the whole torus, and
`--camera fixed --zooms Z` holds the torus centre at zoom Z for the whole film, with no preview.
`--field energy|composition|component-C|trail-carrier|vascular-conductance|none`, `--look glow|raw|sphere`
and `--color lineage|lineage-energy|affinity|energy|generation|motion|topology|cell-state|polarity` choose
how the frames are drawn; `--zooms` lists the shots' zooms on the run's torus instead.

The manifest names the commit `--flife` was built from. By default that is HEAD, and `scripts/media.ts`
refuses a dirty `crates/`, `presets/`, `Cargo.toml` or `Cargo.lock`. A binary built earlier is named with
`--revision COMMIT`: an ancestor of HEAD whose `presets/` equal the working tree's, since the configurations
are read from there (`scripts/source-revision.ts`); the working tree's Rust sources may then differ, as
they are not what runs. It renders into `--work`. Run it again with the same `--work` to re-encode the finished
frames without rendering them, for example at another `--crf`. The poster, card and stills are copied into
`public/media/` and the video into `media-r2/`, each under a content-hashed name. The frames
are reproducible on any machine; the video's bytes only for the same frames, arguments, ffmpeg build and
thread count (x264 is deterministic unless told otherwise, but its thread count, by default set from the
machine's cores, shapes the stream), so re-encoding on this machine gives the same names, and another machine
may give new ones. The script never deletes anything, so move the
previous render's files out of `public/media/` before building; `bun run build` names any it finds.

The same configuration, seed and starting checkpoint give the same frames on any machine. The world's
digest at the last frame is in the manifest (`world.to.digest`) and in the render's `end` record.

## The Version 8 film and stills

`flife v8 run` draws its own frames, so a Version 8 film needs no run directory. `scripts/media-v8.ts` grows the
preset's world to the film's first tick and saves a checkpoint there. One run from that checkpoint passes the frames
through a named pipe to one ffmpeg, which writes the 2160² film and the 1080² phone encode; no master file is kept. A
second run of the same ticks draws lossless pictures. V8 prints no world digest, so the manifest names the first and
last frames by those pictures' SHA-256. The script refuses a world in which any birth was refused for lack of room,
one whose frame and count totals differ, and a reopened world whose organisms are not where they were. The camera is
still and shows the whole torus, or with `--zoom N --center X,Y` one closer view of it.

A checkpoint does not keep the slow average that `flife` draws as each organism's colour, so the colours of a reopened
world differ slightly for its first few hundred ticks. `scripts/stills-v8.ts` therefore saves a world 400 ticks early
(or at the tick its `saved` names) and runs the rest for every view. It draws the chapter's twenty-nine stills, each
with the command its record in `lib/v8-stills.json` names. Those drawn later than the first set, by a newer `flife`,
give its SHA-256 in their records. On 2026-12-28 the nine oldest were drawn again with that `flife` and came out byte
for byte as published, then went from -q:v 3 to ffmpeg's -q:v 5 like all the others, which looks the same at twice their
size and keeps the static files under their limit. A still encoded again leaves its old file in `public/media`: move
that to `media-retired/` too.

```bash
# From the repository root; WORK outside git. These worlds take 10 to 20 GB of memory, and up to 31 GB for a moment when
# a checkpoint is opened, so run one at a time.
bun web/scripts/media-v8.ts --film v8-anatomy --config presets/anatomy-lamps-v8.toml \
  --flife target/release/flife --work WORK-ANATOMY --from 24000 --to 36000 --every 5 --social 32000 --crf 34 \
  --small-crf 28 --poster-q 11 --poster-crf 48    # 166 MB and 74 MB; 17 minutes after 8 to grow the world
bun web/scripts/media-v8.ts --film v8-whorl --config presets/anatomy-lamps-v8.toml --seed 778 --set v8.spawns_per_tick=0 \
  --flife target/release/flife --work WORK-WHORL --from 2000 --to 8800 --every 2 --zoom 5 --center 318,10 \
  --social 6000 --crf 33 --small-crf 30 --poster-q 5    # 238 MB and 109 MB
bun web/scripts/media-v8.ts --film v8-chambers --config presets/anatomy-lamps-v8.toml --seed 709 \
  --flife target/release/flife --work WORK-CHAMBERS --from 4800 --to 11600 --every 2 --zoom 5.4 --center 712,155 \
  --social 10000 --crf 33 --small-crf 30 --poster-q 5    # 255 MB and 117 MB; 23 minutes
bun web/scripts/media-v8.ts --film v8-patchwork --config presets/anatomy-lamps-v8.toml --seed 705 \
  --flife target/release/flife --work WORK-PATCHWORK --from 4400 --to 12000 --every 2 --zoom 4.4 --center 272,625 \
  --social 8000 --crf 33 --small-crf 30 --poster-q 5    # 253 MB and 104 MB
bun web/scripts/media-v8.ts --film v8-organs --config presets/organs-lamps-v8.toml \
  --flife target/release/flife --work WORK-ORGANS --from 24000 --to 36000 --every 5 --social 26400 --crf 34 \
  --small-crf 28 --poster-q 11 --poster-crf 48    # 196 MB and 90 MB
bun web/scripts/media-v8.ts --film v8-honeycomb --config presets/honeycomb-lamps-v8.toml \
  --flife target/release/flife --work WORK-HONEYCOMB --from 10800 --to 16800 --every 2 --zoom 3 --center 392,188 \
  --social 16000 --poster-q 6    # the small world: 3 GB of memory, 145 MB and 79 MB
bun web/scripts/media-v8.ts --film v8-lamps --config presets/mosaic-lamps-v8.toml \
  --flife target/release/flife --work WORK-LAMPS --from 24000 --to 36000 --every 5 --social 32000 --crf 34 \
  --small-crf 28 --poster-q 6 --poster-crf 48
bun web/scripts/media-v8.ts --film v8-mosaic --config presets/mosaic-uniform-v8.toml \
  --flife target/release/flife --work WORK-SLOW --from 40000 --to 52000 --every 5 --social 48000 --crf 34 \
  --small-crf 28 --poster-q 6 --poster-crf 48    # dense frames: at the defaults, its files break the site's size limits
bun web/scripts/media-v8.ts --film v8-tissue --config presets/tissue-lamps-v8.toml \
  --flife target/release/flife --work WORK --from 400 --to 3600 --social 2800 --crf 34
# CRF 34 gives 111 MB (33 Mbit/s); the default 30 gave 314 MB (94 Mbit/s), more than any other film here.
# On 2026-12-24 the JPEG posters of every film but `v8-mosaic` and `confluent` were encoded again from the published
# JPEGs with ffmpeg's -q:v 5, so that the static files stay under their limit. `media.ts` still writes -q:v 3.
bun web/scripts/stills-v8.ts --flife target/release/flife --work WORK-STILLS
# Look at what is in WORK, then run the same line again with --publish true: it reuses the finished files.
```

## The share images

`app/opengraph-image.tsx` (1200 × 630) and `app/twitter-image.tsx` (1200 × 600) are drawn at build time by
`lib/og-card.tsx` with `next/og`. Their picture is the social card: a 1200 × 630 crop of the middle frame of
the film's closest shot (`cardFrame` in `scripts/director.ts`; the manifest's `social.frame`), darkened
beside the words. The organism count and the caption's world and tick come from the manifest. The build
fetches the card's fonts (Inter, JetBrains Mono) from Google Fonts, as `next/font` does, and encodes the
card as a JPEG (about 180 KB for this film) with ffmpeg, since a PNG of the frame is over 2 MB, more than
some link previewers fetch. Next.js links both from the page's metadata with a hash, so `app/layout.tsx`
names no image itself. The hash is of the route's source, not the picture, so a new film keeps the same
URL: a platform that cached the old card shows it until its own refresh tool fetches it again.

## Cloudflare

`bun run deploy` uploads `out/` as the Worker's static assets, served at https://frankenlife.org, and each
film's MP4 and its phone encode to the R2 bucket `frankenlife-media` (binding `MEDIA`, keys
`media/<id>-<hash>.mp4` and `media/<id>-small-<hash>.mp4`), skipping a video the site already serves. `worker.ts` serves `/media/*.mp4` from R2: the whole file, or for a Range
request only the bytes asked for as a 206 (Safari plays no video without it), sized from the manifests; a
name R2 does not hold gets the site's 404 page, uncached, and a film whose size in R2 differs from its
manifest's, or an R2 failure, a 503. `bun run upload-media --check` then checks each live film: whole (its
size, and R2's ETag against the MD5 of the copy in `media-r2/`) and its first and last bytes, asking again
for a minute if an edge is slow to answer. Uploads go through `wrangler r2 object put`, one PUT of at most
300 MiB per film; the build refuses a larger film (`scripts/media-verify.ts`). The static export
writes the share images without an extension, so the Worker gives them their type, `image/jpeg`
(`lib/share.ts`). It also sends www.frankenlife.org to frankenlife.org; every other request goes to the
static assets unchanged. Both names are custom domains on the Worker
(`wrangler.jsonc`), so `wrangler deploy` attaches them and their certificates.
`public/_headers` makes the media and Next's hashed build output immutable. The site's address is
`siteConfig.url` in `lib/content.ts`; Open Graph and the sitemap use it.

## The controls

`components/explain/controls-trio.tsx` shows the film's world beside its model's two controls (plan §5.4)
at tick 2,400, the tick the showcase scored: `field-ecology-v1-contact-chemistry-only`, whose networks run
and are charged but whose actions decode from an all-zero output, and
`field-ecology-v1-contact-fresh-offspring`, whose newborns get a founder's genome instead of their
parent's. Each is `presets/confluent-world.toml` with only its `model` (and `name`) changed, run from
tick 0 inside `flife render` and drawn as the film is: at the film's square size (1080 × 1080, or
2160 × 2160 with `--size 2160` / `bun run controls:4k`), the whole torus, no field, the sphere
look, lineage lit by energy. `lib/controls.json` is their committed manifest; the stills live in
`public/media/` beside the film, outside git, and `bun run build` checks them the same way.

```bash
# From web/; WORK outside the repository. About 13 minutes for each full world on 8 workers of an
# M5 Ultra (two at once), under a minute for the inheritance control.
bun scripts/controls.ts --flife ../target/release/flife --work WORK --cpu-workers 8

# Matching 4K (2160 × 2160) stills beside a 2160 × 2160 `media:4k60` film (reuses the 4K poster byte for byte):
bun run controls:4k -- --flife ../target/release/flife --work WORK-4K --cpu-workers 8
```

The script refuses unless each world's digest and live count at tick 2,400 equal the ones
`experiments/showcase/confluent.json` records for the trial it repeats (`w80-o25`, `cw-chem`,
`cw-fresh`), and the full world's equals the film's starting digest: each still is the recorded run,
drawn. The film's world, drawn and encoded as the poster was, is the poster byte for byte, so the
manifest names the poster rather than a copy. The record's distances and the README's words for each
frame ("### Controls" in `experiments/showcase/README.md`) are copied with their source.
`scripts/controls.test.ts` checks the manifest against the record.

## The v2 stills

The Version 2 chapter shows ten stills, all 2160 × 2160, drawn at tick 2,048, the tick the V2-17 Stage-2
campaign scored (`experiments/v2-emergence/README.md`). `scripts/stills.ts` renders them and writes their
committed manifest, `lib/stills.json`:

- `v2-controls`: each v2 preset as committed beside two controls, the same preset with every v2 mechanism
  off (`--v1-compat`) and with inheritance removed (model `field-ecology-v2-fresh-offspring`), the whole
  torus, glow look, founder lineage lit by energy over the field's energy.
- `v2-views`: the four read-only v2 views, polarity and cell state of the tissue (zoomed 3× on islands
  chosen by eye from the whole-torus still; the script records each centre), trail carrier and vascular
  conductance of the supercolony (the whole torus).

```bash
# From the repository root; WORK outside the repository. About a minute a world on 12 workers.
bun web/scripts/stills.ts --flife target/release/flife --work WORK --cpu-workers 12 \
  --stage2 PATH/stage2_summary_FINAL_104.json
```

Each world runs from tick 0 inside `flife render`. With `--stage2` (the campaign's summary, kept outside
git), the script refuses unless each world's digest and live count equal those the summary records for
the same preset, condition and seed 42, and the manifest says so. `--only ID,ID` renders some stills
again and keeps the others' entries; `--revision` is as for `scripts/media.ts`.
