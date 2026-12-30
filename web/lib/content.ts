// Every word and number on the site outside the explainers (components/explain/,
// whose figures cite their sources in their own captions). Each figure here is
// one the repository itself states (README.md, the plan, the crates'
// CONTRACT.md files, experiments/fl048, experiments/showcase and
// experiments/v2-emergence), one a film's or still's manifest records
// (lib/films/*.json, lib/stills.json), or, in `branchObservation`, one
// this page observed and dates; none is a target dressed as a result.

import { filmById } from "@/lib/media";

// Chapter 1 zooms into the confluent film; its organisms on its first frame, from flife render's record of that frame.
const filmAlive = (filmById("confluent").world.live[0] ?? 0).toLocaleString("en-US");

// The Version 8 films' organisms alive at their first and last frames, from their manifests.
const v8Joined = filmById("v8-joined").world;
const v8JoinedFirst = v8Joined.live[0] ?? 0;
const v8JoinedLast = v8Joined.live.at(-1) ?? 0;
const v8Anatomy = filmById("v8-anatomy").world;
const v8AnatomyFirst = v8Anatomy.live[0] ?? 0;
const v8AnatomyLast = v8Anatomy.live.at(-1) ?? 0;
const v8Whorl = filmById("v8-whorl").world;
const v8WhorlFirst = v8Whorl.live[0] ?? 0;
const v8WhorlLast = v8Whorl.live.at(-1) ?? 0;
const v8Chambers = filmById("v8-chambers").world;
const v8ChambersFirst = v8Chambers.live[0] ?? 0;
const v8ChambersLast = v8Chambers.live.at(-1) ?? 0;
const v8Comb = filmById("v8-honeycomb").world;
const v8CombFirst = v8Comb.live[0] ?? 0;
const v8CombLast = v8Comb.live.at(-1) ?? 0;
const v8Organs = filmById("v8-organs").world;
const v8OrgansFirst = v8Organs.live[0] ?? 0;
const v8OrgansLast = v8Organs.live.at(-1) ?? 0;
const v8Drift = filmById("v8-lamps").world;
const v8DriftFirst = v8Drift.live[0] ?? 0;
const v8DriftLast = v8Drift.live.at(-1) ?? 0;
const v8Slow = filmById("v8-mosaic").world;
const v8SlowFirst = v8Slow.live[0] ?? 0;
const v8SlowLast = v8Slow.live.at(-1) ?? 0;
const v8Film = filmById("v8-tissue").world;
const v8First = v8Film.live[0] ?? 0;
const v8Last = v8Film.live.at(-1) ?? 0;
const million = (count: number) => `${(count / 1e6).toFixed(1)}M`;

export const siteConfig = {
  name: "FrankenLife",
  // Where Cloudflare serves the site: wrangler.jsonc's custom domain (www. redirects here).
  url: "https://frankenlife.org",
  title: "FrankenLife: artificial life you can watch, replay and check",
  description:
    "A real-time artificial-life laboratory in memory-safe Rust. Organisms with their own heritable neural networks feed, signal, move, split and die through one shared energy field, and every committed tick is deterministic to the bit.",
  github: "https://github.com/Dicklesworthstone/frankenlife",
  plan: "https://github.com/Dicklesworthstone/frankenlife/blob/main/COMPREHENSIVE_PLAN_FOR_THE_DESIGN_OF_FRANKENLIFE.md",
  readme: "https://github.com/Dicklesworthstone/frankenlife#readme",
  fl048: "https://github.com/Dicklesworthstone/frankenlife/blob/main/experiments/fl048/README.md",
  showcase: "https://github.com/Dicklesworthstone/frankenlife/blob/main/experiments/showcase/README.md",
  v2Report: "https://github.com/Dicklesworthstone/frankenlife/blob/main/experiments/v2-emergence/README.md",
  v3Report: "https://github.com/Dicklesworthstone/frankenlife/blob/main/experiments/v3_emergence/README.md",
  v4Report: "https://github.com/Dicklesworthstone/frankenlife/blob/main/experiments/v4_emergence/README.md",
  v7Report: "https://github.com/Dicklesworthstone/frankenlife/blob/main/experiments/v7_emergence/README.md",
  v8Report: "https://github.com/Dicklesworthstone/frankenlife#modular-extension-fieldecologyv8",
  websiteFilms: "https://github.com/Dicklesworthstone/frankenlife/blob/main/experiments/website-films/README.md",
  license: "https://github.com/Dicklesworthstone/frankenlife/blob/main/LICENSE",
  agents: "https://github.com/Dicklesworthstone/frankenlife/blob/main/AGENTS.md",
};

// What the films show, in four tiles (the manifests in lib/films/, experiments/showcase/README.md,
// experiments/website-films/README.md, web/scripts/director.ts). lib/film-configs.test.ts checks the
// ceiling against every film's frames. How the worlds were chosen is in those READMEs (siteConfig links).
export const filmFacts = {
  ceiling: 262_144,
  tiles: [
    {
      value: `38k – ${million(v8Last)}`,
      label: "independent brains live",
      body: `V8's newest world goes from ${v8JoinedFirst.toLocaleString("en-US")} to ${v8JoinedLast.toLocaleString("en-US")} organisms in its film, the cores-and-shells world before it from ${v8AnatomyFirst.toLocaleString("en-US")} to ${v8AnatomyLast.toLocaleString("en-US")}, the many-part world from ${v8OrgansFirst.toLocaleString("en-US")} to ${v8OrgansLast.toLocaleString("en-US")}, the drifting-lamps world from ${v8DriftFirst.toLocaleString("en-US")} to ${v8DriftLast.toLocaleString("en-US")}, the slow world in even light from ${v8SlowFirst.toLocaleString("en-US")} to ${v8SlowLast.toLocaleString("en-US")} and its broad-lamp world from ${v8First.toLocaleString("en-US")} to ${v8Last.toLocaleString("en-US")}, all on 1,024² cells with no birth refused. Its honeycomb film watches part of a world a quarter that size, with ${v8CombFirst.toLocaleString("en-US")} at the start and ${v8CombLast.toLocaleString("en-US")} at the end. ` +"The three rebuilt V7 3D cellular Particle-NCA films evolve 100,000 ticks (273–485 generations, 0 refused births) at 88k–113k independent brains on 512² cell resolution; V6 runs 39k–50k deformable cells; V5 holds 106k–137k; V4 holds 90k–203k; V3.1 holds 122k–128k; v1/v2 run at their 262,144 ceiling.",
    },
    {
      value: "3D Voronoi · glow",
      label: "darkfield & cellular microscopy",
      body: "V8 draws each organism as a disc, cut where a neighbour is nearer and coloured by the energy it gives back. V7 transitions smoothly from silky 1× darkfield bioluminescence into directional-lit 3D specular beveled-Voronoi cellular microscopy (2.8×–18×) with pixel-exact SDF granite arches; V6 renders Power-Diagram Voronoi; V5 draws articulated filaments; V4 draws Voronoi tissues; v1/v2 colour founder lineage lit by energy.",
    },
    {
      value: "Real rules",
      label: "across twenty-six films",
      body: "V8 has no contact forces: organisms meet only through 32 kinds of energy. V7 pairs overdamped Stokes-flow adhesion with cadherin receptor saturation, nematic membrane tension, clonal somatic mitosis, cyclic RPS predation on S³, and 32→16→16 SO(2)-equivariant brains—backed by 100% head-to-head Darwinian tournaments; V6–V3 test continuum, articulated, cadherin & pure-field laws; the v2 films regrow the confluent world from tick 0 with one mechanism on, veins or polarity.",
    },
    {
      value: "From the run",
      label: "macro, microscope & wide",
      body: "V8 never moves the camera: six of its films keep the whole world in view, and three hold one close-up each, at 3×, 5× and 5.4×. V7 & V6 open directly at 2.8×–3.0× 3D living macro before diving to 10×–18× Voronoi microscopy and pulling back to 1× full ecosystems; V1–V5 open at 1× before easing into close-ups, all tracked from committed epochs.",
    },
  ],
};

/**
 * What each film is, for its tab and the line beneath it (lib/films/index.ts
 * lists the films; each manifest records how it was made). A world with no
 * preset names the committed configuration it ran (`config`, whose
 * config_hash is the manifest's) and, for single-switch v2 films, the
 * mechanism it switches on.
 */
export const filmNotes: Record<
  string,
  { tab: string; chip: string; title: string; line: string; config?: string; mechanism?: string }
> = {
  "v8-joined": {
    tab: "V8 · Grown together",
    chip: "v8 · newest world 1024²",
    title: "V8 slow world under wide dim lamps, as many kinds of body grow into one another",
    line: `field-ecology-v8 on 1,024 × 1,024 cells under 32 wide, dim lamps that drift, ticks ${v8Joined.from.tick.toLocaleString("en-US")} to ${v8Joined.to.tick.toLocaleString("en-US")}: ${v8JoinedFirst.toLocaleString("en-US")} organisms at the start and ${v8JoinedLast.toLocaleString("en-US")} at the end, with no birth refused. The rules are those of the cores-and-shells world, with 45 settings that a search moved together. A few small bodies float in the black and grow until they touch. Near the middle a gold body with a red core lies among violet and magenta wraps, inside an olive shell; at the lower left a red web closes round a green body. In the second half plain yellow and olive domes and fog cover more of the world. Seed 3006 was picked by Claude from ten on which two blind Claude judges had preferred this world's pictures to the older world's, on 8 and on all 10 of them. No person has judged it. A colour shows which kinds of energy an organism gives back, not its family.`,
  },
  "v8-anatomy": {
    tab: "V8 · Cores and shells",
    chip: "v8 · small lamps 1024²",
    title: "V8 slow world under small bright lamps, as bodies open round cores and chambers",
    line: `field-ecology-v8 on 1,024 × 1,024 cells under 44 small bright lamps that drift, ticks ${v8Anatomy.from.tick.toLocaleString("en-US")} to ${v8Anatomy.to.tick.toLocaleString("en-US")}: ${v8AnatomyFirst.toLocaleString("en-US")} organisms at the start and ${v8AnatomyLast.toLocaleString("en-US")} at the end, with no birth refused. The rules are those of the many-part bodies, with 21 constants moved at once by a search at full size. At the lower left a magenta body opens round dark chambers, a green family spreads through it as a sheet full of holes, and by the end only threads of the sheet are left. Near the middle a bright cyan mass opens round two chambers. Seed 216 was chosen: two blind Claude judges ranked it first of five. A colour shows which kinds of energy an organism gives back, not its family.`,
  },
  "v8-whorl": {
    tab: "V8 · Bodies in bodies",
    chip: "v8 · picked seed, 5×",
    title: "V8 small bright lamps, five times closer, as bodies wrap round bodies",
    line: `field-ecology-v8 on 1,024 × 1,024 cells, seen five times closer, ticks ${v8Whorl.from.tick.toLocaleString("en-US")} to ${v8Whorl.to.tick.toLocaleString("en-US")}: ${v8WhorlFirst.toLocaleString("en-US")} organisms in the whole world at the start and ${v8WhorlLast.toLocaleString("en-US")} at the end, with no birth refused. The settings are those of the cores-and-shells world, except that no random newcomers arrive; the seed differs too. At first two round bodies with tangled cores float in the black, one mostly orange, one green. They run into each other, and many small bodies crowd the view. By tick 5,800 a green core lies in a blue crescent, with thin yellow and olive coats on one side and a red and orange flank on the other. Then teal and crimson spread through it, and a second body in yellow and green coats grows in from the left. By the end the nest has come apart, and a magenta band bends round a green core. Seed 778 was picked: a program that learned to grade as blind Claude judges do found this spot among 308 saved pictures of 96 worlds, and two more blind judges marked it first of 20 pictures. No person has judged it. A colour shows which kinds of energy an organism gives back, not its family.`,
  },
  "v8-chambers": {
    tab: "V8 · Chambers grow",
    chip: "v8 · picked seed, 5.4×",
    title: "V8 small bright lamps, 5.4 times closer, as a plain body fills with chambers",
    line: `field-ecology-v8 on 1,024 × 1,024 cells, seen 5.4 times closer, ticks ${v8Chambers.from.tick.toLocaleString("en-US")} to ${v8Chambers.to.tick.toLocaleString("en-US")}: ${v8ChambersFirst.toLocaleString("en-US")} organisms in the whole world at the start and ${v8ChambersLast.toLocaleString("en-US")} at the end, with no birth refused. The settings are those of the cores-and-shells world; only the seed differs. A plain yellow body opens a few small holes. Purple organisms fill them, and by tick 8,400 the yellow stands in thin walls round purple chambers. Later a green body and a pale green crescent lie inside the outer wall, and at the end the walls are coming apart. Seed 709 was picked: two blind Claude judges ranked it first of 30 worlds, and both named this spot. A colour shows which kinds of energy an organism gives back, not its family.`,
  },
  "v8-organs": {
    tab: "V8 · Many-part bodies",
    chip: "v8 · found by search 1024²",
    title: "V8 slow world under fewer, slower lamps, as bodies grow parts",
    line: `field-ecology-v8 on 1,024 × 1,024 cells under 44 broad lamps that drift very slowly, ticks ${v8Organs.from.tick.toLocaleString("en-US")} to ${v8Organs.to.tick.toLocaleString("en-US")}: ${v8OrgansFirst.toLocaleString("en-US")} organisms at the start and ${v8OrgansLast.toLocaleString("en-US")} at the end, with no birth refused. The rules are those of the drifting-lamps world, with twelve constants that an automatic search found. An orange body is hollowed out from inside, a lilac disc opens round a small chamber, and one body holds green, purple and red parts side by side. Seed 207 was chosen: two blind Claude judges ranked it first of four. A colour shows which kinds of energy an organism gives back, not its family.`,
  },
  "v8-honeycomb": {
    tab: "V8 · Walled chambers",
    chip: "v8 · picked seed 512²",
    title: "V8 small world, three times closer, as scavengers hollow a body into chambers",
    line: `field-ecology-v8 on 512 × 512 cells, seen three times closer, ticks ${v8Comb.from.tick.toLocaleString("en-US")} to ${v8Comb.to.tick.toLocaleString("en-US")}: ${v8CombFirst.toLocaleString("en-US")} organisms in the whole world at the start and ${v8CombLast.toLocaleString("en-US")} at the end, with no birth refused. The settings are those of the many-part bodies, on a quarter of the area. Holes open in a green body until about a dozen chambers with thin walls are left. The dark blue family inside them feeds on what the green gives back. Nothing draws a wall: with the nine blue organisms taken out at tick 12,000, one large gap opened and no honeycomb formed. Seed 342 was picked: two blind Claude judges ranked it first of 16 worlds for such walls, and by tick 36,000 the chambers are gone. A colour shows which kinds of energy an organism gives back, not its family.`,
  },
  "v8-lamps": {
    tab: "V8 · Drifting lamps",
    chip: "v8 · lamp drift 1024²",
    title: "V8 slow world under drifting lamps, as its bodies form and change",
    line: `field-ecology-v8 on 1,024 × 1,024 cells under 96 broad lamps that drift slowly, ticks ${v8Drift.from.tick.toLocaleString("en-US")} to ${v8Drift.to.tick.toLocaleString("en-US")}: ${v8DriftFirst.toLocaleString("en-US")} organisms at the start and ${v8DriftLast.toLocaleString("en-US")} at the end, with no birth refused. The lamps feed different places in turn, and separate bodies grow, change shape and dissolve. A solid red body opens into a net of strands and closes again, and an orange net of veins grows into lobes. Seed 203 and the stretch were chosen: of three new seeds, two passed the mark set beforehand, and this is one of them. A colour shows which kinds of energy an organism gives back, not its family.`,
  },
  "v8-mosaic": {
    tab: "V8 · Slow world",
    chip: "v8 · slow lives 1024²",
    title: "V8 slow world, as a coiled body grows",
    line: `field-ecology-v8 on 1,024 × 1,024 cells under even, dim light, ticks ${v8Slow.from.tick.toLocaleString("en-US")} to ${v8Slow.to.tick.toLocaleString("en-US")}: ${v8SlowFirst.toLocaleString("en-US")} organisms at the start and ${v8SlowLast.toLocaleString("en-US")} at the end, with no birth refused. Feeding, spending and ageing run 16 times slower than in the tissue world. A green body starts inside pocketed tissue, grows a rim and coils, beside a bright sheet full of holes. The stretch was chosen: the world is almost empty until tick 20,000 and grows plainer after the film ends. A colour shows which kinds of energy an organism gives back, not its family.`,
  },
  "v8-tissue": {
    tab: "V8 · Tissue",
    chip: "v8 · pure field 1024²",
    title: "V8 tissue world, from its first bodies to joined tissues",
    line: `field-ecology-v8 on 1,024 × 1,024 cells under 96 broad lamps that stand still, ticks ${v8Film.from.tick.toLocaleString("en-US")} to ${v8Film.to.tick.toLocaleString("en-US")}: ${v8First.toLocaleString("en-US")} organisms become ${v8Last.toLocaleString("en-US")}, with no birth refused. No force acts between them; they meet only through 32 kinds of energy. Small shelled bodies grow, run into one another and join into tissues with cores, veins and holes. A colour shows which kinds of energy an organism gives back, not its family.`,
  },
  "v7-baffles": {
    tab: "V7 · Baffles",
    chip: "v7 · 100k baffles 512²",
    title: "V7 overdamped 3D cellular coral & analytical SDF granite arches",
    line: "field-ecology-v7 evolved 100,000 ticks (273 mean / 320 max generations, 8.59M births, 0 refused, H = 0.999 clade balance, 558 enclosed lumens, 50.7% dark ocean, 0.894 laminar velocity coherence) across a 512×512 cell-resolution arena of smooth SDF granite arches: 88,178 independent 820-param F16 brains crushing t=0 founders 100.0% (110,171 vs 0) and t=50k ancestors 60.9% in head-to-head Darwinian tournaments. 25 s @ 60 fps (3 ticks/frame): opens at 2.8× on a 6,054-cell turquoise brain-coral reef hunted by crimson predators before diving to 12× directional-lit 3D cellular microscopy, pulling back to 1.0× darkfield, and gliding along the left granite arch.",
  },
  "v7-neural-kimchi": {
    tab: "V7 · Ocean",
    chip: "v7 · 104k ocean 512²",
    title: "V7 open-ocean coral labyrinths & 18× gliding multicellular worms",
    line: "field-ecology-v7 evolved 100,000 ticks across an open periodic 512×512 cell-resolution ocean fed by 14 drifting currents (104,277 independent brains, 312 mean / 405 max gens, 8.79M births, 0 refused, 41.1% thin membranes, 13.9% enclosed lumens, food alignment +0.212, mean speed 1.69 wu/s, M = 78.8, A = 89.0): crushes t=0 founders 100.0%, paired frozen brains 100.0% (101,535 vs 0), and t=50k ancestors 90.6% head-to-head while zero-heredity fresh-offspring goes 100% EXTINCT. Opens at 2.8× 3D Voronoi coral tapestry before 18× gliding worm & rosette microscopy and 1.0× ocean overview.",
  },
  "v7-sunlight-garden": {
    tab: "V7 · Sunlight",
    chip: "v7 · 100k sunlit 512²",
    title: "V7 sunlit coral canopy, segmented worms & pitch-black abyss",
    line: "field-ecology-v7 evolved 100,000 ticks (485 mean / 517 max generations, 14.24M births, 0 refused, 88.8 tps on M5 Ultra Metal) under Beer-Lambert top-down sunlight and downward gravity: 113,392 independent brains assembling 31,553-cell turquoise brain-coral and royal-violet vacuole leviathans over 63.3% pitch-black abyssal void (clonal_state_std = 0.415, 77.1% predators / 85.2% sharers), crushing t=0 founders 95.3% (68,452 vs 3,804). Opens at 3.0× sunlit 3D reef canopy before 18× swimming segmented caterpillar & rosette microscopy and 1.0× water column.",
  },
  "v6-chambers": {
    tab: "V6 · Chambers",
    chip: "v6 · 200k voronoi 640²",
    title: "V6 continuum protoplasm & 2×2 speciation chambers",
    line: "field-ecology-v6 evolved 200,000 ticks (347 mean generations, max 422, 0 refused births, 98.2% somatic multicellular births, kinship 0.834, score 89.4 PASS_LIFELIKE) across four Neumann chambers linked by 14-cell doorway slits: 48,944 live cells with Power-Diagram weighted-Voronoi deformable membranes, orthogonal M_for black moats (moat contrast 0.57, void 0.50), 2.95× Kleiber size polymorphism, and coupled 2D viscous fluid (u_rms 7.23). Opens directly at 2.8× hero macro before diving to 9.8× Voronoi microscopy and pulling back to 1.0× full chambers.",
  },
  "v6-sunlight-garden": {
    tab: "V6 · Sunlight",
    chip: "v6 · 240k swimmers 704²",
    title: "V6 benthic sunlight canopy & armored dermal swimmers",
    line: "field-ecology-v6 evolved 240,000 ticks (391 mean generations, max 443, 0 refused births, 99.5% somatic multicellularity, kinship 0.952, score 81.3 / peak 85.4) under top-down canopy sunlight and gravity: 49,817 live cells forming golden-amber armored boulder caps over electric sapphire-violet swimming bodies cruising at 3.62 wu/s (velocity alignment 0.993, 7.1× faster than zero-heredity fresh-offspring confetti and 9.2× more biomass than frozen random brains). Opens at 3.0× canopy macro before 10× Voronoi close-up and 1.0× full water column.",
  },
  "v6-protoplasm": {
    tab: "V6 · Protoplasm",
    chip: "v6 · 240k ocean 640²",
    title: "V6 open-ocean protoplasm amoebas & chemical plumes",
    line: "field-ecology-v6 evolved 240,000 ticks (322 mean generations, max 360, 0 refused births, 99.4% somatic multicellularity, kinship 0.999, PASS_LIFELIKE at tick 200k) across an open periodic 640×640 ocean: 38,895 live cells sustaining 54.2× more biomass and 110× higher energy capture than paired frozen random brains, actively extending orchid-magenta, gold, and emerald Voronoi tentacles over translucent chemical plumes. Opens at 3.0× macro before 9.8× Voronoi microscopy and 1.0× full ocean.",
  },
  "v5-genesis": {
    tab: "V5 · Genesis",
    chip: "v5 · 125k biomorphs 768²",
    title: "V5 articulated biomorphs & branching neural reefs",
    line: "field-ecology-v5 evolved 100,000 ticks on Apple M5 Ultra Metal (445 tps, 0 refused births) across a 768×768 open ocean fed by 16 drifting nutrient pockets: 123k–130k independent brains (96.5% multicellular, 14,227 bonded bodies, 2,164 large bodies, gen 161–198, COM speed 1.78 wu/s) self-organizing into luminous branching colonies and undulating whip swimmers. Opens 5.7 s at 1× before easing into 5× and 18× darkfield microscope zooms.",
  },
  "v5-pelagic": {
    tab: "V5 · Pelagic",
    chip: "v5 · 108k swimmers 768²",
    title: "V5 gravity-stratified pelagic siphonophores",
    line: "field-ecology-v5 evolved 100,000 ticks under downward gravity (g = 2.8) and Beer-Lambert top-down sunlight (420 tps, 0 refused births): 106k–108k live cells across 27,363 free-swimming articulated bodies (100% slender chains & whips, COM speed 2.16 wu/s, gen 228–356, organ differentiation up to 0.222, 3,352 predation/tick) propelled by resistive-force-theory bending waves. Dwells 5.4 s on the stratified ocean before 5× and 19× zooms.",
  },
  "v5-chambers": {
    tab: "V5 · Chambers",
    chip: "v5 · 2×2 speciation 768²",
    title: "V5 allopatric chambers & hollow-ring swimmers",
    line: "field-ecology-v5 evolved 100,000 ticks inside four Neumann chambers joined by 18-cell doorway slits (431 tps, 0 refused births): 130k–137k live cells across 17,351 bonded bodies (96.4% multicellular, 2,140 large bodies, gen 120–204) diverging into magenta, emerald, indigo and opalescent-lilac room biomes with closed hollow rings and worms actively migrating through corridors. Opens 5.7 s at 1× before 5× and 18× zooms.",
  },
  "v4-genesis": {
    tab: "V4 · Genesis",
    chip: "v4 · 194k tissue 512²",
    title: "V4 multicellular morphogenesis & bioelectric organs",
    line: "field-ecology-v4 evolved 40,000 ticks from 48 founders on a 512×512 ocean with clonal-ECM + Steinberg differential adhesion, Nissen PCP polarity, and passive gap-junction bioelectric h diffusion: 172k–203k live cells (99.8% clustered, 8.0 mean speed, 0.806 clonal divergence, 123k gap-junction ATP & 2,193 predation flow, 0 refused births) flowing into golden-emerald continents, royal-violet arches, and hollow organs. Dwells 10.5 s at 1× before easing into 4.5× and 12.5× 3D darkfield microscope zooms.",
  },
  "v4-predation": {
    tab: "V4 · Predation",
    chip: "v4 · 167k hunters 512²",
    title: "V4 contact predation & armored dermal arms race",
    line: "field-ecology-v4 caught at the climax of a Lotka-Volterra predator-prey arms race (ticks 20,000–24,500, 64 founders, 0 refused births): 90k–168k fast-swimming cells (8.4–10.1 mean speed, 7,147 contact predation flow/tick, 0.75 clonal divergence) where sapphire-steel armored tissues, golden reefs, and crimson-magenta contact hunters carve pitch-black moats in real time. Dwells 10.5 s on the full ocean before zooming to 4.5× and 12.5×.",
  },
  "v4-chambers": {
    tab: "V4 · Chambers",
    chip: "v4 · 3×3 speciation",
    title: "V4 architectural chambers & slit-squeezing speciation",
    line: "field-ecology-v4 across 9 impermeable Neumann chambers linked by 9-cell doorway slits (ticks 40,000–44,500, 54 founders, 0 refused births): 177k–187k live cells (99.8% clustered, 8.4 mean speed, 0.802 clonal divergence, 21 surviving species) evolving iridescent pearl-white hollow-chambered bodies, deep crimson-magenta hunters, and emerald tissues that visibly squeeze through corridors between rooms. Dwells 10.5 s on all 9 chambers before 4.5× and 12.5× zooms.",
  },
  "v3-membranes": {
    tab: "V3 · Core-Shell",
    chip: "v3.1 · damped 512²",
    title: "V3.1 core-shell biosphere",
    config: "experiments/website-films/v3-membranes.toml",
    line: "field-ecology-v3 with zero pairwise contact forces (INV-08): ~122,000 independent F16 skip-recurrent brains evolving on a 512² 21-plane field (damped viscous fluid, Weber-Fechner 4-octave morphogens, clonal fidelity, tight junctions and strict symplectic trophics). Dwells 10.7 s on the whole world before easing into 3.5× and 6× Voronoi cellular close-ups.",
  },
  "v3-chambers": {
    tab: "V3 · Chambers",
    chip: "v3.1 · vortices 512²",
    title: "V3.1 allopatric vortex chambers",
    config: "experiments/website-films/v3-chambers.toml",
    line: "field-ecology-v3 in 16 Neumann slit chambers under divergence-free MAC-projected fluid and downward gravity: ~128,000 organisms forming distinct room biomes linked by doorway shear jets. Dwells 10.7 s on all 16 chambers before zooming to 3.5× and 6×.",
  },
  confluent: {
    tab: "Confluent",
    chip: "v1 · contact",
    title: "Confluent world",
    line: "field-ecology-v1-contact at its population ceiling of 262,144, drawn as spheres coloured by lineage and lit by their own energy. No v2 mechanism is on.",
  },
  // The ceiling and the one mechanism are checked against each config by lib/film-configs.test.ts.
  "confluent-veins": {
    tab: "Veins",
    chip: "v2 · vascular-field",
    title: "Confluent world, with veins",
    config: "experiments/website-films/confluent-veins.toml",
    mechanism: "vascular-field",
    line: "field-ecology-v2 with one mechanism on, vascular-field: faces of the field that keep carrying energy widen and the rest shrink back. The confluent world's founders, seed and food, grown from tick 0, at the population ceiling of 262,144 in every frame and drawn the same way.",
  },
  "confluent-polarity": {
    tab: "Polarity",
    chip: "v2 · pcp-polarity",
    title: "Confluent world, with polarity",
    config: "experiments/website-films/confluent-polarity.toml",
    mechanism: "pcp-polarity",
    line: "field-ecology-v2 with one mechanism on, pcp-polarity: each body's polarity turns toward its neighbours' and the local gradient, and daughters land beside the parent. The confluent world's founders, seed and food, grown from tick 0, at the population ceiling of 262,144 in every frame and drawn the same way.",
  },
};

/**
 * The page's chapters, in order. Each wears one colour of the film's
 * lineage palette (`LINEAGE[colour]`, lib/palette.ts), as the film colours each
 * founder's descendants; `short` is the phone dock's label.
 */
export type Chapter = {
  id: string;
  number: string;
  short: string;
  label: string;
  title: string;
  thesis: string;
  colour: number;
  sections: { id: string; label: string }[];
};

export const chapters: Chapter[] = [
  {
    id: "world",
    number: "01",
    short: "World",
    label: "The world",
    title: "Every speck is an [individual].",
    thesis:
      `${filmAlive} organisms at once, each with a body, an energy budget and its own neural network. Zoom in to one.`,
    colour: 0,
    sections: [
      { id: "zoom", label: "From the world to one brain" },
      { id: "what", label: "One tick in a life" },
      { id: "alive", label: "A toy world to run" },
    ],
  },
  {
    id: "different",
    number: "02",
    short: "Rules",
    label: "Why it is different",
    title: "The structure is [earned].",
    thesis:
      "Artificial-life imagery is easy to fake. FrankenLife forbids the shortcuts, and its controls show the structure vanish when a cause is removed.",
    colour: 5,
    sections: [
      { id: "different", label: "Four forbidden shortcuts" },
      { id: "controls", label: "Remove a cause" },
      { id: "film", label: "What the films are" },
    ],
  },
  {
    id: "machinery",
    number: "03",
    short: "How",
    label: "How it works",
    title: "The [machinery].",
    thesis:
      "Independent brains, an explicit model with one energy ledger, rules pinned by answers you can compute by hand, and a tick that is published whole or not at all.",
    colour: 3,
    sections: [
      { id: "brains", label: "Independent brains" },
      { id: "world", label: "The model" },
      { id: "rules", label: "Check it by hand" },
      { id: "tick", label: "One tick" },
    ],
  },
  {
    id: "v2",
    number: "04",
    short: "V2",
    label: "Version 2",
    title: "Tissue and [supercolonies].",
    thesis:
      "21 mechanisms, each a switch. Two presets combine them into a tissue and a supercolony; 104 runs measured each one's removal.",
    colour: 1,
    sections: [
      { id: "bundles", label: "Two worlds" },
      { id: "tissue", label: "The tissue" },
      { id: "supercolony", label: "The supercolony" },
      { id: "shared", label: "The other switches" },
      { id: "ablations", label: "Take one away" },
      { id: "configure", label: "Compose your own" },
      { id: "unshown", label: "Not shown yet" },
    ],
  },
  {
    id: "v3",
    number: "05",
    short: "V3",
    label: "Version 3",
    title: "Pure-field [morphogenesis].",
    thesis:
      "Zero pairwise contact forces. A 21-plane field of energy, 4-octave morphogens and viscous fluid running across CPU, Apple Metal and RTX 4090 CUDA, with every V3.1 mechanism built as a modular Option A / Option B switch.",
    colour: 2,
    sections: [
      { id: "v3-worlds", label: "Two 512² flagships" },
      { id: "v3-physics", label: "Six modular switches" },
      { id: "v3-controls", label: "Remove one mechanism" },
      { id: "v3-hardware", label: "Metal vs CUDA, honestly" },
    ],
  },
  {
    id: "v4",
    number: "06",
    short: "V4",
    label: "Version 4",
    title: "Multicellular [biophysics], alive.",
    thesis:
      "Selective cadherin adhesion, tight-junction osmotic sealing, Ruelle-stable incompressibility, Kelvin-Voigt viscoelasticity, gap-junction ATP & bioelectric conduction, contact phagocytosis + armor and clonal organ differentiation across Reference CPU, Apple M5 Ultra Metal and Dual RTX 4090 CUDA.",
    colour: 10,
    sections: [
      { id: "v4-worlds", label: "100k–395k flagships" },
      { id: "v4-physics", label: "Seven physical laws" },
      { id: "v4-controls", label: "Ablations & 3-seed G9" },
      { id: "v4-hardware", label: "Parity, speed & residuals" },
    ],
  },
  {
    id: "v5",
    number: "07",
    short: "V5",
    label: "Version 5",
    title: "Articulated [biomorphs] & swimming brains.",
    thesis:
      "Zero unbonded glue: finite-valence (0–4) persistent cytoskeletal bonds, resistive-force-theory bending muscles, 3-octave far-field vision, clonal somatic fidelity and Michod Pareto specialization evolving 100,000 ticks on Apple Metal at 420–685 ticks/s.",
    colour: 0,
    sections: [
      { id: "v5-worlds", label: "Three 100k flagships" },
      { id: "v5-physics", label: "Six biophysical fixes" },
      { id: "v5-controls", label: "Paired Brenner ablations" },
      { id: "v5-hardware", label: "Metal speed & residuals" },
    ],
  },
  {
    id: "v6",
    number: "08",
    short: "V6",
    label: "Version 6",
    title: "Continuum [protoplasm], evolved 240k ticks.",
    thesis:
      "True Power-Diagram weighted-Voronoi deformable tissues, orthogonal zero-self-collapse chemical moats, invasion-proof cooperative biofilm multicellularity, Kleiber size polymorphism (up to 3.07×) and coupled 2D viscous fluid—evolving 322–391 generations on Apple M5 Ultra Metal with +9× to +54× biomass over frozen random brains.",
    colour: 9,
    sections: [
      { id: "v6-worlds", label: "200k–240k flagships" },
      { id: "v6-physics", label: "Six continuum laws" },
      { id: "v6-controls", label: "Darwinian proof vs controls" },
      { id: "v6-hardware", label: "Parity, speed & residuals" },
    ],
  },
  {
    id: "v7",
    number: "09",
    short: "V7",
    label: "Version 7",
    title: "Overdamped [3D cellular] Particle-NCA.",
    thesis:
      "88k–113k independent 820-param SO(2)-equivariant F16 brains on a cell-resolution 512² field with overdamped Stokes-flow equilibrium, cadherin saturation, nematic membranes, cyclic RPS predation, and 3D specular beveled-Voronoi microscopy—beating frozen brains 100.0% to 0.0% head-to-head.",
    colour: 7,
    sections: [
      { id: "v7-worlds", label: "100k flagships & 3D cells" },
      { id: "v7-physics", label: "Six cellular laws" },
      { id: "v7-controls", label: "Tournaments & controls" },
      { id: "v7-hardware", label: "Metal speed & residuals" },
    ],
  },
  {
    id: "v8",
    number: "10",
    short: "V8",
    label: "Version 8",
    title: "Tissues from a [pure field].",
    thesis:
      "No rule here lets one organism push, bite or stick to another. They meet only through 32 kinds of energy, and with inherited diets, pushes and networks they grow joined tissues, vein nets and bodies inside bodies.",
    colour: 6,
    sections: [
      { id: "v8-worlds", label: "What grows" },
      { id: "v8-rules", label: "Five rules" },
      { id: "v8-controls", label: "Take a cause away" },
      { id: "v8-limits", label: "What it does not show" },
    ],
  },
  {
    id: "evidence",
    number: "11",
    short: "Proof",
    label: "Evidence",
    title: "Claims, [kept apart].",
    thesis:
      "Replays that land on the same digest, experiments declared before they ran, the scale in arithmetic, and what is not done.",
    colour: 4,
    sections: [
      { id: "replay", label: "Rewind and branch" },
      { id: "science", label: "What the experiments found" },
      { id: "scale", label: "Why the scale is hard" },
      { id: "status", label: "Honest status" },
    ],
  },
  {
    id: "lab",
    number: "12",
    short: "Lab",
    label: "Use it",
    title: "Your [laboratory].",
    thesis:
      "Thirty-six worlds to open across v1 through v8, a native Studio to watch and touch them, and a command line that records everything.",
    colour: 2,
    sections: [
      { id: "worlds", label: "Thirty-six worlds" },
      { id: "studio", label: "Studio and command line" },
      { id: "stack", label: "The Franken stack" },
      { id: "try", label: "Run it yourself" },
    ],
  },
];

export type LifeStep = {
  id: string;
  name: string;
  /** Who acts: the shared field, or one organism. */
  actor: "field" | "organism";
  /** Where it happens in the ordered tick (README "One tick"). */
  phases: string;
  body: string;
  /** Where on this page the rule behind it can be checked. */
  link?: { href: string; label: string };
};

// One organism's life, in the order the tick runs it (README "How the world works", plan §4–§8).
export const lifeCycle: LifeStep[] = [
  {
    id: "sources",
    name: "Sources",
    actor: "field",
    phases: "phase 2",
    body: "Seeded Gaussian patches drift across the torus on smooth paths. Each injects a fixed power per simulated second, with a fixed chemical direction. Apart from a researcher's brush, they are the only food that enters the world.",
  },
  {
    id: "field",
    name: "Field",
    actor: "field",
    phases: "phases 2 and 9",
    body: "Every cell holds energy and a 32-channel signed chemical signature that can never exceed it. One positive stencil spreads both, so energy is conserved before its declared decay.",
    link: { href: "#rules", label: "Signals cannot counterfeit food (C.3)" },
  },
  {
    id: "sense",
    name: "Sense",
    actor: "organism",
    phases: "phases 3–4",
    body: "Each organism reads energy, the 32 chemical channels and their gradients at its own inherited sensing scale, plus its own energy, age, velocity and recent change: 104 numbers.",
    link: { href: "#brains", label: "The 104 inputs" },
  },
  {
    id: "decide",
    name: "Decide",
    actor: "organism",
    phases: "phase 4",
    body: "Its own network, whose weights no other organism shares, turns those 104 numbers into 36: when to split, how much to give a child, whether to emit, what chemistry and how much.",
    link: { href: "#brains", label: "Every organism, its own brain" },
  },
  {
    id: "feed",
    name: "Feed",
    actor: "organism",
    phases: "phases 5–6",
    body: "It draws on the cells beneath it, and a contended cell shares in proportion. Its inherited affinity decides whether each packet feeds or poisons it.",
    link: { href: "#rules", label: "Who eats, by hand (C.1, C.9)" },
  },
  {
    id: "move",
    name: "Move",
    actor: "organism",
    phases: "phase 7",
    body: "No network output moves it. Inherited responses to the field's gradients accelerate it, drag slows it, and moving costs energy in proportion to speed squared.",
  },
  {
    id: "emit",
    name: "Emit",
    actor: "organism",
    phases: "phase 7, sensed after phase 9",
    body: "It can pay energy to write the chemistry its network chose into the field. Neighbours sense it on the next tick, and the field never receives more than was paid, so no loop can amplify energy.",
  },
  {
    id: "divide",
    name: "Divide",
    actor: "organism",
    phases: "phases 7–8",
    body: "A split costs energy and makes a child with a mutated copy of the parent's genome. Identity, genome, slot and energy transfer commit together, or nothing happens.",
    link: { href: "#rules", label: "A birth is a transaction (C.5)" },
  },
  {
    id: "die",
    name: "Die",
    actor: "organism",
    phases: "phase 8, returned in 9",
    body: "An organism with zero energy dies; the check runs after every stage. Part of what it held returns to the field as food and chemistry.",
  },
];

// README TL;DR: "A shared-weight network, an unaccounted energy source, a cull that keeps the screen
// attractive, or a renderer benchmarked with inference switched off can each produce a gorgeous video
// of nothing evolving." Each shortcut beside the rule that forbids it.
export const shortcuts = [
  {
    shortcut: "One network, copied",
    temptation: "Hundreds of thousands of organisms that are really one shared policy: cheap, fast and smooth.",
    rule: "Every organism carries its own weights. Organisms with the same topology are batched to share a kernel and a memory layout but no parameters, and a rare topology gets a correct fallback that runs the same controller.",
    refs: ["INV-13", "plan §6.5"],
  },
  {
    shortcut: "Energy from nowhere",
    temptation: "A world that thrives on food nobody paid for, or an overspent cell quietly zeroed.",
    rule: "An energy ledger closes on every committed tick: total energy changes only by injection, removal and dissipation, within a declared residual. No correction may add energy to make it balance.",
    refs: ["INV-03", "plan §4.4"],
  },
  {
    shortcut: "A quiet cull",
    temptation: "Ugly regions removed, an extinct world reseeded, an aesthetic score steering selection.",
    rule: "No hidden culling, no reseeding after extinction and no aesthetic fitness inside the world. A capacity limit is explicit and recorded, and failed and extinct runs are kept.",
    refs: ["INV-12", "plan §7.5, §15.5"],
  },
  {
    shortcut: "A renderer with no brains",
    temptation: "A smooth frame rate from a world that is not thinking, or one that skips ticks under load.",
    rule: "The Studio reports committed ticks per second and simulated time apart from frames per second. The engine never skips ticks, enlarges Δt or lowers neural cadence under load while keeping the model's name.",
    refs: ["plan §12.2", "§22.5"],
  },
];

// README TL;DR: what exists, and what FrankenLife composes. Each line says what the other work shows,
// in the README's words; none of it claims what that work lacks.
export const priorWork = [
  { name: "Neural cellular automata", shows: "learn one shared local rule" },
  { name: "Lenia, Flow-Lenia, Particle Lenia", shows: "show what continuous local rules, mass conservation and interactive exploration can do" },
  { name: "ScriptBots-style simulators", shows: "give agents direct interactions and pluggable brains" },
  { name: "Neural-Kimchi-4B", shows: "shows the target look at the target scale" },
];

export const composes = [
  { title: "An independent heritable brain for every organism", body: "Weights start random and change only by inherited mutation. Nothing is trained by gradient." },
  { title: "Field-only interaction under an energy ledger", body: "Organisms touch each other only by eating and writing the shared field, and the books balance every tick." },
  { title: "A deterministic tick that survives cancellation and crashes", body: "Checkpoint, kill, resume and branch: the same commands reach the same world, bit for bit." },
  { title: "Live, inspectable, recordable animation of that same state", body: "FrankenManim draws committed epochs. Watching, zooming or recording never changes the world." },
];

// What this page observed when it checked its own branch commands: the reference preset kept for 512 ticks,
// stepped 64, branched as a control and with one energy brush, all three resumed to tick 1,024. Run on
// 2026-11-21 with the flife-studio target's release `flife` (built from the working tree on 2026-11-20,
// SHA-256 a159e6bf…), controllers on Metal, 8 CPU workers.
export const branchObservation = {
  date: "2026-11-21",
  host: "Apple M5 Ultra, macOS 27.0.1",
  binary: "a159e6bfbf1e8b8e",
  tick: 1024,
  from: 576,
  brush: "256 energy at cell (64, 64), tick 640",
  digests: [
    { name: "The parent, resumed", digest: "2ade32c2f3e74f6f54181019774181e2aa0857bd79bd6c5a6f774f85e46a8183", same: true },
    { name: "Control branch", digest: "2ade32c2f3e74f6f54181019774181e2aa0857bd79bd6c5a6f774f85e46a8183", same: true },
    { name: "Brushed branch", digest: "0d910c5d40a76a1511bcef2eafccdf7bb748a60460fb81519aa4d91f785d8cc7", same: false },
  ],
};

export type Stat = { value: string; label: string; note: string };

export const heroStats: Stat[] = [
  {
    value: "9,988",
    label: "parameters per brain",
    note: "The default network, 104 → 64 → 32 → 36. No two organisms share one.",
  },
  {
    value: "21",
    label: "v2 mechanisms, each a switch",
    note: "Set when a world is founded. All off, a v2 run is v1 bit for bit; 104 of 104 Stage-2 runs balanced their ledger to 10⁻⁸.",
  },
  {
    value: "Bit for bit",
    label: "CPU = Metal",
    note: "Controllers, field, sensing and uptake on the Mac's GPU reach the CPU reference's world exactly.",
  },
  {
    value: "≈10/s",
    label: "ticks, 100k organisms",
    note: "The Desktop ecology world on 16 workers of an M5 Ultra. Measured, not a passed gate.",
  },
];

export const worldModel = [
  {
    name: "World",
    body: "A two-dimensional periodic torus. Organisms have continuous positions; the field is a regular grid.",
  },
  {
    name: "Field",
    body: "Each cell holds energy and a 32-component signed chemical moment. One positive five-point stencil diffuses both, conserving energy before declared decay.",
  },
  {
    name: "Sources",
    body: "Seeded Gaussian patches drift across the torus on smooth paths, each injecting a fixed power with a fixed chemical direction per simulated second.",
  },
  {
    name: "Sensing",
    body: "Energy, 32 composition values and their gradients at a heritable sensing scale, plus the organism's own energy, age, velocity and recent energy change: 104 inputs.",
  },
  {
    name: "Brain",
    body: "Dense tanh networks with a linear output layer. Offspring can move between catalog topologies of 1,164 to 29,316 parameters.",
  },
  {
    name: "Decisions",
    body: "36 baseline outputs: a reproduction hazard, a child's energy share, an emission gate, a 32-dimensional emission direction and a spending rate, with no motor output on v1 (modular field-ecology-v2 appends optional SO(2) motor, budding, EMT and recurrent channels; §04.6).",
  },
  {
    name: "Uptake",
    body: "A two-pass demand and grant step. A contended cell grants in whole quanta, so no cell is overdrawn and thread order never decides who eats.",
  },
  {
    name: "Chemistry",
    body: "A heritable affinity decides whether each granted packet feeds or poisons. Toxicity is clipped to the energy the organism actually holds.",
  },
  {
    name: "Motion",
    body: "Heritable responses to gradients give an acceleration; drag is integrated exactly, and movement costs energy in proportion to speed squared.",
  },
  {
    name: "Emission",
    body: "An organism can pay energy to deposit chemistry at an efficiency of at most one. Deposits are first sensed on the next tick, so no loop can amplify energy.",
  },
  {
    name: "Reproduction",
    body: "A split makes a mutated child. Identity, genome, slot and energy transfer commit together, or nothing happens.",
  },
  {
    name: "Death",
    body: "An organism with zero energy dies; the check runs after every stage. Part of the residue returns to the field.",
  },
];

export const tickPhases = [
  "Admit commands at their recorded tick boundary",
  "Transport the field and inject sources into one immutable observation field",
  "Build the sensing pyramid and spatial bins",
  "Sense and evaluate due controllers, all from the same epoch",
  "Resolve uptake demand into cell grants",
  "Settle useful gain, toxicity and maintenance",
  "Propose affordable motion, then emission, then reproduction",
  "Resolve capacity, construct births and collect deaths, in stable identity order",
  "Reduce deposits and recycling into the next field",
  "Validate the invariants and publish state, events and accounting together",
];

// Modular `field-ecology-v2` feature registry (crates/flife-core/src/v2.rs, V2Feature::ALL;
// `flife --list-features`). Every `field-ecology-v1*` config omits `[v2]` so v1 hashes,
// descriptors and checkpoints stay byte-identical.
export type V2FeatureEntry = {
  slug: string;
  bundleA: boolean;
  bundleB: boolean;
  boundary: "pure-field" | "mode-dependent" | "contact" | "presentation";
  abi: string;
  summary: string;
};

export const v2Features: V2FeatureEntry[] = [
  {
    slug: "oases",
    bundleA: false,
    bundleB: true,
    boundary: "pure-field",
    abi: "none",
    summary: "Sixteen food sources bloom and fade on staggered phases of a 24 s cycle; total power is constant.",
  },
  {
    slug: "senescence",
    bundleA: true,
    bundleB: true,
    boundary: "pure-field",
    abi: "none",
    summary: "Upkeep grows with the square of age, up to 64× the young rate; a cost, never a dice roll.",
  },
  {
    slug: "surplus-emission",
    bundleA: true,
    bundleB: true,
    boundary: "pure-field",
    abi: "none",
    summary: "Emission spends only the energy above a 0.45 floor, so no organism signals itself to death.",
  },
  {
    slug: "excitable-relay",
    bundleA: false,
    bundleB: true,
    boundary: "pure-field",
    abi: "none",
    summary: "Emission comes only in bursts, when a recovering readiness passes one half.",
  },
  {
    slug: "wake-offset",
    bundleA: true,
    bundleB: true,
    boundary: "pure-field",
    abi: "+1 action (neural pump mode)",
    summary: "Deposits land a little behind the emitter's motion, or on the side its polarity points.",
  },
  {
    slug: "so2-motor",
    bundleA: true,
    bundleB: true,
    boundary: "pure-field",
    abi: "+4 actions",
    summary: "Four outputs steer along food and chemical gradients, around contours and along the heading.",
  },
  {
    slug: "so2-budding",
    bundleA: false,
    bundleB: true,
    boundary: "pure-field",
    abi: "+2 actions",
    summary: "Two outputs bias where, relative to the energy gradient, a daughter is placed.",
  },
  {
    slug: "hippo-crowding",
    bundleA: true,
    bundleB: false,
    boundary: "mode-dependent",
    abi: "+1 sensor (if exposed)",
    summary: "Division stops as neighbours crowd in: the birth gate reaches zero at four.",
  },
  {
    slug: "pcp-polarity",
    bundleA: true,
    bundleB: false,
    boundary: "contact",
    abi: "none",
    summary: "Each body keeps a polarity that aligns with its neighbours; daughters are placed beside it.",
  },
  {
    slug: "emt-gate",
    bundleA: false,
    bundleB: false,
    boundary: "contact",
    abi: "+1 action",
    summary: "One output scales the organism's own adhesion, so a cell can leave its tissue.",
  },
  {
    slug: "tight-junctions",
    bundleA: true,
    bundleB: true,
    boundary: "pure-field",
    abi: "none",
    summary: "Occupied field cells let chemistry through more slowly: 48% with one organism, 32% with two.",
  },
  {
    slug: "lysis-recycling",
    bundleA: true,
    bundleB: true,
    boundary: "pure-field",
    abi: "none",
    summary: "Below 0.10 energy an organism lyses; about half its energy returns, carrying the opposite of its diet.",
  },
  {
    slug: "symplectic-waste",
    bundleA: true,
    bundleB: true,
    boundary: "pure-field",
    abi: "none",
    summary: "45% of unconverted food returns as a byproduct turned a right angle from the eater's own diet.",
  },
  {
    slug: "epigenetic-recurrence",
    bundleA: true,
    bundleB: false,
    boundary: "pure-field",
    abi: "+S sensors, +2S raw outputs",
    summary: "Two inherited state values, rewritten slowly by the network; the first turns the diet.",
  },
  {
    slug: "notch-delta",
    bundleA: true,
    bundleB: false,
    boundary: "contact",
    abi: "+1 sensor (neighbor-mean mode)",
    summary: "A sense of the kin-weighted mean of the neighbours' first state value.",
  },
  {
    slug: "trophallaxis",
    bundleA: true,
    bundleB: false,
    boundary: "contact",
    abi: "none",
    summary: "Touching kin pass energy from richer to poorer, in exact quanta, losing 5% of each transfer.",
  },
  {
    slug: "cadherin-4d",
    bundleA: true,
    bundleB: false,
    boundary: "contact",
    abi: "none",
    summary: "An inherited 4-D tag decides who sticks to whom, separately from diet.",
  },
  {
    slug: "velocity-alignment",
    bundleA: false,
    bundleB: false,
    boundary: "contact",
    abi: "none",
    summary: "Each body's velocity is pulled toward its kin neighbours' mean; it never speeds anyone up.",
  },
  {
    slug: "vascular-field",
    bundleA: false,
    bundleB: true,
    boundary: "pure-field",
    abi: "none",
    summary: "Field faces widen where energy keeps flowing and shrink back where it stops: self-carved veins.",
  },
  {
    slug: "dual-carrier-trails",
    bundleA: false,
    bundleB: true,
    boundary: "pure-field",
    abi: "+4 sensors, 34 field planes",
    summary: "A fifth of emission goes into a second carrier no one can eat: a slow trail with 4 new senses.",
  },
  {
    slug: "v2-visual-mappings",
    bundleA: true,
    bundleB: true,
    boundary: "presentation",
    abi: "none (INV-09 read-only)",
    summary: "Four read-only views: cell state, polarity, trail carrier and vascular conductance.",
  },
];

/** The two v2 presets, side by side (presets/*.toml; `flife validate`; experiments/v2-emergence/README.md). */
export const v2Bundles = [
  {
    id: "tissue",
    name: "Tissue",
    tag: "Bundle A",
    preset: "presets/morphogenesis-tissue-v2.toml",
    facts: ["10,954 founders", "14 switches on", "bodies 0.25 units across that push and stick", "108 inputs → 44 outputs"],
    picture:
      "Cells stop dividing in a crowd, orient, stick to cells with matching tags and pass food to kin. The preset grows porous islands, often several lineages side by side.",
    measured: [
      { label: "Alive at tick 2,048", value: "15,446", note: "mean of 4 seeds" },
      { label: "Close neighbours", value: "½", note: "as many as with v2 off: 2.0 against 3.6; 4/4" },
      { label: "Energy passed to kin", value: "79,910", note: "units per run, in every window" },
    ],
    // One of this preset's mechanisms, switched on alone in the confluent world (filmNotes, filmFacts).
    // The film's is at the engine's defaults; this preset starts bodies more strongly polarised (0.88, not 0.3).
    film: "confluent-polarity",
    filmLine: "One of the films at the top of the page switches on polarity, one of this preset's mechanisms, alone in the confluent world, at the engine's default settings rather than this preset's.",
  },
  {
    id: "supercolony",
    name: "Supercolony",
    tag: "Bundle B",
    preset: "presets/supercolony-v2.toml",
    facts: ["16,384 founders", "11 switches on", "points: nothing pushes or pulls (INV-08)", "108 inputs → 40 outputs"],
    picture:
      "Compact, moving colonies with well-fed, brightly lit rims, between food sources that bloom and fade. All they share passes through the field: bursts of emission, slow trails and the veins that flow carves in it.",
    measured: [
      { label: "Alive at tick 2,048", value: "21,308", note: "mean of 4 seeds" },
      { label: "Alignment from veins", value: "+50%", note: "0.378 against 0.252 without; 4/4" },
      { label: "Alive from bursts", value: "+58%", note: "against no relay; 4/4" },
    ],
    // The film's veins are at the engine's defaults; this preset saturates the flux later (0.25, not 0.1).
    film: "confluent-veins",
    filmLine: "One of the films at the top of the page switches on veins, one of this preset's mechanisms, alone in the confluent world, at the engine's default settings rather than this preset's.",
  },
] as const;

/**
 * Stage-2 ablations: mean live count at tick 2,048 over 4 seeds, per condition
 * (experiments/v2-emergence/README.md §4.1, §4.2). `kind` says what changed.
 */
export type AblationRow = { condition: string; live: number; kind: "treatment" | "control" | "minus" | "plus"; note?: string };

export const v2Ablations: { bundle: string; preset: string; rows: AblationRow[] }[] = [
  {
    bundle: "Tissue (Bundle A)",
    preset: "morphogenesis-tissue-v2",
    rows: [
      { condition: "as committed", live: 15446, kind: "treatment" },
      { condition: "every v2 feature off", live: 34489, kind: "control", note: "packed slabs, 1.8× the close neighbours per cell" },
      { condition: "decisions removed", live: 27603, kind: "control", note: "less coherent on all 4 seeds" },
      { condition: "networks cannot evolve", live: 15186, kind: "control" },
      { condition: "inheritance removed", live: 36, kind: "control", note: "429× fewer" },
      { condition: "− cadherin-4d", live: 13950, kind: "minus" },
      { condition: "− pcp-polarity", live: 15708, kind: "minus" },
      { condition: "− symplectic-waste", live: 16695, kind: "minus" },
      { condition: "− trophallaxis", live: 15579, kind: "minus" },
      { condition: "− epigenetic state and notch", live: 15286, kind: "minus" },
      { condition: "− notch-delta", live: 15725, kind: "minus" },
      { condition: "− lysis-recycling", live: 15591, kind: "minus" },
      { condition: "+ velocity-alignment", live: 9574, kind: "plus", note: "streams together, 38% fewer alive" },
    ],
  },
  {
    bundle: "Supercolony (Bundle B)",
    preset: "supercolony-v2",
    rows: [
      { condition: "as committed", live: 21308, kind: "treatment" },
      { condition: "every v2 feature off", live: 21075, kind: "control", note: "colonies without lit rims, and neither trails nor veins" },
      { condition: "decisions removed", live: 20436, kind: "control", note: "no trails at all" },
      { condition: "networks cannot evolve", live: 19942, kind: "control", note: "evolving ones keep 10% more on held-out seeds" },
      { condition: "inheritance removed", live: 317, kind: "control", note: "67× fewer" },
      { condition: "− vascular-field", live: 20113, kind: "minus", note: "alignment falls by a third" },
      { condition: "− dual-carrier-trails", live: 25695, kind: "minus", note: "trails cost 17%" },
      { condition: "− excitable-relay", live: 13458, kind: "minus" },
      { condition: "− oases", live: 32517, kind: "minus", note: "more alive, less structure" },
      { condition: "− so2-motor", live: 19034, kind: "minus" },
      { condition: "− lysis-recycling", live: 22047, kind: "minus" },
      { condition: "− tight-junctions", live: 21050, kind: "minus" },
      { condition: "+ so2-budding, symplectic-waste", live: 18420, kind: "plus" },
    ],
  },
];

/** What the v2 report says is not shown, or costs (experiments/v2-emergence/README.md §4.4). */
export const v2Residuals = [
  {
    title: "No separate cell types yet",
    body: "Clones vary in their memory state, but at 2,048 ticks it barely tracks how crowded a cell is (r = +0.069). Distinct core and sheath cells would need |r| above 0.3, which longer runs may or may not reach.",
  },
  {
    title: "Sharing food does not raise the count",
    body: "Kin pass 79,910 units of energy per run, yet without trophallaxis as many are alive (15,579 against 15,446). Each transfer loses 5%.",
  },
  {
    title: "Organisms without decisions do well in the tissue",
    body: "With every network output zeroed, 27,603 are alive against 15,446: they spend nothing on emission or steering, and kin feed them. They are less coherent on every alignment measure, on all 4 seeds, and a little more crowded (1.2× the close neighbours per cell).",
  },
  {
    title: "Smoother gliders align more",
    body: "In the supercolony, worlds without bursts or trails align more at short range than the committed preset (0.493 to 0.672 against 0.378). Within the committed dynamics, veins and oases raise alignment.",
  },
  {
    title: "Trails cost a sixth of the colony",
    body: "A fifth of emission goes into an uneatable carrier; without it 25,695 are alive against 21,308.",
  },
  {
    title: "Not yet rerun on the new tissue",
    body: "The lesion assay (H4), which removes a disc of organisms and compares the wound's edge with the interior, ran on an earlier, confluent version of the tissue, not on these islands.",
  },
];

export type GateState = "built" | "partial" | "open";

export const gates: { id: string; name: string; state: GateState; detail: string }[] = [
  {
    id: "G0",
    name: "The stack composes",
    state: "built",
    detail: "One lockset; every probe matches its oracle on macOS arm64 and Linux x86-64.",
  },
  {
    id: "G1",
    name: "Hand fixtures and arithmetic",
    state: "built",
    detail: "Fixtures pinned bit for bit; world digests identical on both hosts.",
  },
  {
    id: "G2",
    name: "A first world lives, renders and pauses",
    state: "built",
    detail: "The 4,096-organism preset breeds, mutates and dies, live in a native Metal window.",
  },
  {
    id: "G3",
    name: "Checkpoint replay and crash recovery",
    state: "built",
    detail: "A run killed at any step of a checkpoint or command resumes to the uninterrupted world.",
  },
  {
    id: "G4",
    name: "CPU and Metal parity",
    state: "built",
    detail: "Controllers, field, sensing and uptake on Metal, each bit for bit the CPU reference's.",
  },
  {
    id: "G5",
    name: "Visual review",
    state: "partial",
    detail: "Passed by Claude's review on the owner's delegation, from the whole torus to 32×, with one limit: density bins do not refine with zoom.",
  },
  {
    id: "G6",
    name: "30 fps with p95 input latency ≤ 100 ms",
    state: "partial",
    detail: "The small profile: 30 fps at 1080p and 4K, p95 under 50 ms, on an M5 Ultra. The 25k and 100k profiles are not yet verified.",
  },
  {
    id: "G7",
    name: "400,000 organisms at 30 ticks/s",
    state: "open",
    detail: "Not reached. The 100,000-organism Desktop world steps at 23 to 24 ticks/s on an M5 Ultra, with a quarter of the organisms G7 asks for.",
  },
  {
    id: "G8",
    name: "Eight-hour endurance",
    state: "open",
    detail: "Not run.",
  },
  {
    id: "G9",
    name: "Research claims",
    state: "partial",
    detail: "Five declared hypotheses tested with held-out seeds (below); the release's claims are not yet made.",
  },
  {
    id: "G10",
    name: "Export alignment",
    state: "partial",
    detail: "Built: 1080p and 4K export on Metal, sampled on simulation time along a camera path, its timeline and provenance checked before a file is written (six tests). Open until FL-050 closes.",
  },
];

export type Verdict = "met" | "narrow" | "not";

/**
 * One measure, seed by seed: on `k` of `n` paired seeds the effect went the
 * stated way, in the discovery split and in the held-out split
 * (experiments/fl048/README.md).
 */
export type SeedStrip = { measure: string; discovery: [number, number]; heldOut: [number, number] };

export const hypotheses: {
  id: string;
  name: string;
  verdict: Verdict;
  label: string;
  result: string;
  strips: SeedStrip[];
}[] = [
  {
    id: "H1",
    name: "Persistent heterogeneous colonies",
    verdict: "met",
    label: "Met · a low bar",
    result: "Every run that reached tick 8,192 ended with clustered, spatially autocorrelated colonies: 32 of 32 in E2, 16 of 16 E1 controls, and 112 of 112 runs across every ablation. The bar is low: the criterion is clustering at one sample, not colonies persisting through time, and it is met without controllers, emission or inheritance.",
    strips: [{ measure: "E1 control meets the colony criterion", discovery: [8, 8], heldOut: [8, 8] }],
  },
  {
    id: "H2",
    name: "Controllers add behaviour beyond chemistry",
    verdict: "not",
    label: "Not supported",
    result: "Zeroing the controllers' decisions leaves more organisms alive, but that ablation also stops emission, and removing emission alone has the same effect. Compared with no-emission (post hoc), the decisions' own effect is inconsistent on every measure.",
    strips: [
      { measure: "Chemistry-only: more alive than control", discovery: [8, 8], heldOut: [7, 8] },
      { measure: "Post hoc, chemistry-only against no-emission: more alive", discovery: [5, 8], heldOut: [4, 8] },
    ],
  },
  {
    id: "H3",
    name: "Paid emission supports niche construction",
    verdict: "narrow",
    label: "Met narrowly",
    result: "Emission evens the field (Gini about 1.5% lower) but leaves how organisms cluster unchanged, and costs population. That is environment modification; niche construction is not demonstrated.",
    strips: [
      { measure: "Field Gini lower with emission", discovery: [6, 8], heldOut: [7, 8] },
      { measure: "Organism Morisita higher without emission", discovery: [4, 8], heldOut: [4, 8] },
    ],
  },
  {
    id: "H4",
    name: "Visual structures are functional",
    verdict: "narrow",
    label: "Rule met · not established",
    result: "Removing a colony's boundary changed the field over the colony more than removing its interior, as declared. Post hoc, 85–98% of that effect is the emptied disk refilling. A functional boundary is not established.",
    strips: [
      { measure: "Field over the colony: boundary effect largest", discovery: [3, 4], heldOut: [3, 4] },
      { measure: "Survival: boundary-specific", discovery: [1, 4], heldOut: [1, 4] },
    ],
  },
  {
    id: "H5",
    name: "Architecture variation affects ecology",
    verdict: "not",
    label: "Not supported",
    result: "Fixing every organism's topology raised the final population on the discovery seeds and lowered it on the held-out seeds: the effect reverses.",
    strips: [{ measure: "Fixed topology: more alive than control", discovery: [7, 8], heldOut: [2, 8] }],
  },
];

// FL-048's inheritance control, the record's "strongest result in E1" (experiments/fl048/README.md).
export const inheritance = {
  title: "Selection acts on inherited variation.",
  body: "Give every newborn the genome a founder would have drawn at its identity, with the default topology and no mutation, instead of its parent's mutated copy; it keeps its parent's lineage. The world then holds about half the organisms, and far more founder lineages survive side by side, because no lineage carries a heritable advantage.",
  figures: [
    { value: "−2,407", label: "organisms alive at the end", note: "discovery; −2,524 held out" },
    { value: "+113.8", label: "founder lineages alive", note: "discovery; +110.9 held out" },
    { value: "0.0078", label: "exact sign-flip p", note: "each, 8 of 8 seeds in both splits" },
  ],
  strips: [
    { measure: "Fewer alive without inheritance", discovery: [8, 8], heldOut: [8, 8] },
    { measure: "More founder lineages alive without inheritance", discovery: [8, 8], heldOut: [8, 8] },
  ] satisfies SeedStrip[],
  scope: "reference-small-world, 4,096 founders, 64 simulated seconds, 8 discovery and 8 held-out seeds, paired against the control.",
};

// The presets (presets/*.toml; README "Planned command surface"). `kind` says how each was chosen:
// a profile's world is declared by its experiment; the search worlds were picked by an outer search whose
// procedure experiments/showcase/README.md states; the two v2 presets are authored Stage-2 presets verified
// across 104 runs in V2-17 (experiments/v2-emergence/README.md), with observed gains and honest residuals stated.
export const presets: {
  file: string;
  model: string;
  founders: number;
  ceiling: number;
  grid: number;
  torus: number;
  dt: string;
  kind: "profile" | "search" | "v2" | "v3" | "v4" | "v5" | "v6" | "v7" | "v8";
  chosen: string;
  body: string;
  /** A separately named preset that is this one with one change (lib/presets.test.ts checks which). */
  variant?: { file: string; body: string };
}[] = [
  {
    file: "reference-small-world",
    model: "field-ecology-v1",
    founders: 4096,
    ceiling: 16384,
    grid: 128,
    torus: 128,
    dt: "1/128",
    kind: "profile",
    chosen: "Reference profile · FL-015",
    body: "Unfed founders starve and fed lineages breed. Its digest is pinned at tick 1,024.",
  },
  {
    file: "interactive-world",
    model: "field-ecology-v1",
    founders: 25000,
    ceiling: 40000,
    grid: 256,
    torus: 256,
    dt: "1/128",
    kind: "profile",
    chosen: "Interactive profile · FL-034 E1",
    body: "Source power chosen by a declared experiment. Populations settle at about 22,000 to 25,000 after an early bottleneck.",
  },
  {
    file: "desktop-world",
    model: "field-ecology-v1",
    founders: 100000,
    ceiling: 160000,
    grid: 512,
    torus: 512,
    dt: "1/128",
    kind: "profile",
    chosen: "Desktop profile · FL-034 E2",
    body: "F16 weights; settles at 91,664 to 99,361 alive. 23 to 24 ticks a second on an M5 Ultra with Metal controllers.",
    variant: {
      file: "desktop-multirate-4t",
      body: "this world with each controller run every fourth tick: a separate profile, never counted toward G7.",
    },
  },
  {
    file: "showcase-world",
    model: "field-ecology-v1",
    founders: 43816,
    ceiling: 240000,
    grid: 256,
    torus: 256,
    dt: "1/32",
    kind: "search",
    chosen: "Showcase",
    body: "Membranes, rings and crescents, which inherited chemistry makes without the networks.",
  },
  {
    file: "colony-world",
    model: "field-ecology-v1",
    founders: 43816,
    ceiling: 177536,
    grid: 256,
    torus: 256,
    dt: "1/32",
    kind: "search",
    chosen: "Showcase",
    body: "Discrete colonies on a black field, held at a declared population ceiling.",
  },
  {
    file: "tissue-world",
    model: "field-ecology-v1",
    founders: 10954,
    ceiling: 177536,
    grid: 128,
    torus: 128,
    dt: "1/32",
    kind: "search",
    chosen: "Showcase",
    body: "Lineages paint their surroundings with their own chemistry: membranes, voids and mesh walls, 110,000–170,000 strong.",
  },
  {
    file: "contact-world",
    model: "field-ecology-v1-contact",
    founders: 10954,
    ceiling: 177536,
    grid: 128,
    torus: 128,
    dt: "1/32",
    kind: "search",
    chosen: "Showcase · bodies",
    body: "tissue-world with bodies that push apart and pull alike chemistry together: membranes, rings and foam.",
  },
  {
    file: "confluent-world",
    model: "field-ecology-v1-contact",
    founders: 10954,
    ceiling: 262144,
    grid: 320,
    torus: 80,
    dt: "1/32",
    kind: "search",
    chosen: "Showcase · the confluent film",
    body: "contact-world on a field four times finer, fed to its ceiling: domains of labyrinth, foam and packed spheres.",
  },
  {
    file: "morphogenesis-tissue-v2",
    model: "field-ecology-v2 · Bundle A (contact)",
    founders: 10954,
    ceiling: 262144,
    grid: 320,
    torus: 80,
    dt: "1/32",
    kind: "v2",
    chosen: "V2-17 verified · 52 Stage-2 runs",
    body: "Bodies that touch, 14 mechanisms: crowding stops division, polarity orients, tags decide who sticks, kin share food.",
  },
  {
    file: "supercolony-v2",
    model: "field-ecology-v2 · Bundle B (INV-08 pure field)",
    founders: 16384,
    ceiling: 262144,
    grid: 320,
    torus: 80,
    dt: "1/32",
    kind: "v2",
    chosen: "V2-17 verified · 52 Stage-2 runs",
    body: "No forces between organisms, 11 mechanisms: blooming oases, bursting emitters, trails and veins the field carves for itself.",
  },
  {
    file: "biosphere-v3",
    model: "field-ecology-v3 · V3.1 damped membranes (INV-08)",
    founders: 32768,
    ceiling: 262144,
    grid: 256,
    torus: 256,
    dt: "1/32",
    kind: "v3",
    chosen: "V3.1 · hollow membranes",
    body: "21-plane pure field with damped fluid, Weber-Fechner 4-octave morphogens, clonal fidelity, tight junctions and strict symplectic trophics.",
  },
  {
    file: "chambers-v3",
    model: "field-ecology-v3 · V3.1 4×4 vortex chambers (INV-08)",
    founders: 32768,
    ceiling: 262144,
    grid: 256,
    torus: 256,
    dt: "1/32",
    kind: "v3",
    chosen: "V3.1 · allopatric vortices",
    body: "Sixteen Neumann chambers with doorway slits, gentle gravity and MAC-projected incompressible fluid for distinct room biomes and shear jets.",
  },
  {
    file: "multicellular-colonies-v3",
    model: "field-ecology-v3 · V3.1 damped chambers (INV-08)",
    founders: 32768,
    ceiling: 262144,
    grid: 256,
    torus: 256,
    dt: "1/32",
    kind: "v3",
    chosen: "V3.1 · chamber colonies",
    body: "4×4 slit chambers paired with momentum-damped fluid for cohesive free-swimming colonies competing across doorway bottlenecks.",
  },
  {
    file: "fluid-membranes-v3",
    model: "field-ecology-v3 · V3.1 walled vortex dish (INV-08)",
    founders: 32768,
    ceiling: 262144,
    grid: 256,
    torus: 256,
    dt: "1/32",
    kind: "v3",
    chosen: "V3.1 · vortex swimmers",
    body: "High-coupling incompressible fluid inside a walled dish with gentle Beer-Lambert shading to elicit layered macro-swimmers and dipole wakes.",
  },
  {
    file: "giant-3m-v3",
    model: "field-ecology-v3 · V3.1 512² GPU scale (INV-08)",
    founders: 65536,
    ceiling: 2000000,
    grid: 512,
    torus: 512,
    dt: "1/32",
    kind: "v3",
    chosen: "V3.1 · 512² flagship",
    body: "Compact H=16 independent skip-recurrent brains (2,692 F16 weights) on a 512² field: 122,000+ core-shell organisms at 305–350 ticks/s on RTX 4090.",
  },
  {
    file: "genesis-v4",
    model: "field-ecology-v4 · obligate multicellularity (plan §5.4)",
    founders: 48,
    ceiling: 393216,
    grid: 256,
    torus: 512,
    dt: "1/32",
    kind: "v4",
    chosen: "V4 · 40k clonal GRN",
    body: "Canonical multicellular biophysics on a 512×512 ocean with clonal-ECM + Steinberg differential adhesion, Nissen PCP polarity, and gap-junction bioelectric h diffusion: 172k–203k live cells (99.8% clustered, 8.05 mean speed, 0.806 clonal divergence, 123k gap ATP and 2,193 predation flow) at ~395 tps on M5 Ultra Metal.",
  },
  {
    file: "predation-rings-v4",
    model: "field-ecology-v4 · contact predation arms race",
    founders: 64,
    ceiling: 393216,
    grid: 256,
    torus: 512,
    dt: "1/32",
    kind: "v4",
    chosen: "V4 · Lotka-Volterra hunters",
    body: "Heightened contact phagocytosis (bite rate 48/s) and armored dermis tradeoffs on a 512×512 ocean: 90k–168k fast-swimming cells (8.4–10.1 mean speed, 7,147 predation flow/tick, 0.75 clonal divergence) driving multi-species Lotka-Volterra pursuit cycles.",
  },
  {
    file: "chambers-v4",
    model: "field-ecology-v4 · 3×3 walled speciation",
    founders: 54,
    ceiling: 393216,
    grid: 256,
    torus: 512,
    dt: "1/32",
    kind: "v4",
    chosen: "V4 · 3×3 allopatric rooms",
    body: "Nine impermeable Neumann rooms linked by 9-cell doorway slits: 177k–187k live cells (99.8% clustered, 8.38 mean speed, 0.802 clonal divergence, 21 surviving species) evolving distinct opalescent-pearl, magenta, and chartreuse faunas that squeeze through corridors.",
  },
  {
    file: "matchboard-giant-v4",
    model: "field-ecology-v4 · 1024×1024 giant biosphere",
    founders: 4096,
    ceiling: 1048576,
    grid: 512,
    torus: 1024,
    dt: "1/32",
    kind: "v4",
    chosen: "V4 · 395k giant ocean",
    body: "1024×1024 open ocean (512² 7-plane field) hosting 395,162 live independent cellular brains (peak 468,968 across 194 lineages, 99.6% clustered, 0 refused births) at 271 tps on Apple M5 Ultra Metal and 165 tps on 1× RTX 4090.",
  },
  {
    file: "genesis-v5",
    model: "field-ecology-v5 · articulated biomorphs",
    founders: 1024,
    ceiling: 262144,
    grid: 384,
    torus: 768,
    dt: "1/24",
    kind: "v5",
    chosen: "V5 · 100k open ocean",
    body: "Zero unbonded glue: finite-valence (0–4) persistent cytoskeletal bonds, resistive-force-theory muscles, 3-octave far-field vision, clonal somatic fidelity and Michod Pareto roles across 16 drifting nutrient pockets (125k cells, 14.2k bodies, gen 161–198, 445 tps Metal).",
  },
  {
    file: "pelagic-v5",
    model: "field-ecology-v5 · pelagic gravity swimmers",
    founders: 1024,
    ceiling: 262144,
    grid: 384,
    torus: 768,
    dt: "1/24",
    kind: "v5",
    chosen: "V5 · 100k siphonophores",
    body: "Downward gravity (g = 2.8) + Beer-Lambert sunlit surface drives 108k cells across 27,363 slender swimming bodies (100% articulated chains, 2.16 wu/s COM speed, gen 228–356, organ differentiation up to 0.222) at 420 tps on M5 Ultra Metal.",
  },
  {
    file: "chambers-v5",
    model: "field-ecology-v5 · 2×2 allopatric chambers",
    founders: 1024,
    ceiling: 262144,
    grid: 384,
    torus: 768,
    dt: "1/24",
    kind: "v5",
    chosen: "V5 · 100k walled rooms",
    body: "Four impermeable Neumann chambers joined by 18-cell doorway slits: 133k cells across 17,351 bonded bodies (96.4% multicellular, 2,140 large bodies, gen 120–204) evolving distinct magenta, emerald, indigo and opal room faunas with closed swimming rings.",
  },
  {
    file: "kimchi-moats-v6",
    model: "field-ecology-v6 · 2×2 chambers & black moats",
    founders: 20000,
    ceiling: 160000,
    grid: 256,
    torus: 640,
    dt: "1/20",
    kind: "v6",
    chosen: "V6 · 200k PASS_LIFELIKE",
    body: "Power-Diagram Voronoi tissues inside 2×2 doorway chambers with orthogonal M_for black moats (moat 0.57, void 0.50), Kleiber 2.95× size polymorphism, radial layering 0.56 and coupled 2D viscous fluid (u_rms 7.23): score 89.4 PASS_LIFELIKE over 347 generations (48.9k cells, 0 refused births).",
  },
  {
    file: "sunlight-garden-v6",
    model: "field-ecology-v6 · benthic sunlit swimmers",
    founders: 20000,
    ceiling: 160000,
    grid: 256,
    torus: 704,
    dt: "1/20",
    kind: "v6",
    chosen: "V6 · 240k canopy swimmers",
    body: "Top-down canopy sunlight + gravity over a 704×704 benthic column: 49.8k cells evolved 391 generations (max 443, 99.5% somatic multicellularity) into golden-capped electric sapphire swimmers cruising at 3.62 wu/s (+9.2× biomass & +23.6× capture vs frozen random brains).",
  },
  {
    file: "protoplasm-v6",
    model: "field-ecology-v6 · open-ocean protoplasm",
    founders: 20000,
    ceiling: 160000,
    grid: 256,
    torus: 640,
    dt: "1/20",
    kind: "v6",
    chosen: "V6 · 240k open amoebas",
    body: "Open periodic 640×640 ocean fed by four drifting broad plumes: 38.9k cells evolved 322 generations (kinship 0.999, 99.4% somatic multicellularity, PASS_LIFELIKE at tick 200k) sustaining +54.2× biomass and +110× energy capture over paired frozen random brains.",
  },
  {
    file: "baffles-ecosystem-v7",
    model: "field-ecology-v7 · SDF granite arches & 3D coral",
    founders: 110000,
    ceiling: 320000,
    grid: 512,
    torus: 512,
    dt: "1/20",
    kind: "v7",
    chosen: "V7 · 100% t0→100k · H=0.999",
    body: "Cell-resolution 512² arena with analytical SDF granite arches, overdamped Stokes-flow adhesion, cadherin saturation and cyclic RPS predation: 88.2k independent 820-param F16 brains evolved 273 gens (8.59M births, 0 refused, 100% t0→100k & 60.9% 50k→100k wins) into turquoise brain coral hunted by crimson predators.",
  },
  {
    file: "neural-kimchi-v7",
    model: "field-ecology-v7 · open 512² darkfield ocean",
    founders: 110000,
    ceiling: 320000,
    grid: 512,
    torus: 512,
    dt: "1/20",
    kind: "v7",
    chosen: "V7 · 100% vs frozen brains",
    body: "Cell-resolution 512² periodic ocean with 14 drifting currents and two-scale morphogens: 104.3k brains evolved 312 gens into 41.1% thin coral membranes and gliding worms (M=78.8, A=89.0, +0.212 chemotaxis), beating frozen brains 100.0% (101.5k vs 0) and t=50k ancestors 90.6%.",
  },
  {
    file: "sunlight-garden-v7",
    model: "field-ecology-v7 · benthic sunlit canopy",
    founders: 110000,
    ceiling: 320000,
    grid: 512,
    torus: 512,
    dt: "1/20",
    kind: "v7",
    chosen: "V7 · 485 gens · 95.3% win",
    body: "Top-down Beer-Lambert canopy shading (0.24) and downward gravity (0.26) on 512²: 113.4k brains evolved 485 gens (14.2M births, 0 refused) into turquoise brain-coral and violet vacuole leviathans plus segmented swimming caterpillars over 63.3% dark abyssal void.",
  },
  {
    file: "joined-lamps-v8",
    model: "field-ecology-v8 · slow lives, wide dim lamps",
    founders: 262144,
    ceiling: 3145728,
    grid: 1024,
    torus: 1024,
    dt: "1/1",
    kind: "v8",
    chosen: "V8 · the newest world, on film",
    body: "The cores-and-chambers world with 46 constants changed at once by a search: fewer, wider and dimmer lamps, light in 6 kinds of energy, slower movement and fewer newcomers. Large bodies of many kinds grow into one another: 1,232,899 organisms at tick 8,000 on seed 3006. It takes about 21 GB of memory and 4 minutes to reach.",
  },
  {
    file: "anatomy-lamps-v8",
    model: "field-ecology-v8 · slow lives, small bright lamps",
    founders: 262144,
    ceiling: 1572864,
    grid: 1024,
    torus: 1024,
    dt: "1/1",
    kind: "v8",
    chosen: "V8 · cores and chambers, on film",
    body: "The many-part world with 21 constants moved at once by a search at full size: small bright lamps, faster eating and ageing, children nearer their parents and more newcomers. More of its bodies hold a core in a cavity, shells inside shells and thin crescents: 1,056,312 organisms at tick 24,000 on seed 216. It takes 10 GB of memory and about 8 minutes to reach.",
  },
  {
    file: "organs-lamps-v8",
    model: "field-ecology-v8 · slow lives, fewer and slower lamps",
    founders: 262144,
    ceiling: 1572864,
    grid: 1024,
    torus: 1024,
    dt: "1/1",
    kind: "v8",
    chosen: "V8 · many-part bodies, on film",
    body: "The drifting-lamps world with twelve constants moved at once, as an automatic search found them: fewer and slower lamps, children nearer their parents, fewer newcomers and later division. More of its bodies hold parts of different colours: 711,547 organisms at tick 40,000 on seed 207. It takes 10 GB of memory.",
  },
  {
    file: "honeycomb-lamps-v8",
    model: "field-ecology-v8 · the many-part world, a quarter of the area",
    founders: 65536,
    ceiling: 393216,
    grid: 512,
    torus: 512,
    dt: "1/1",
    kind: "v8",
    chosen: "V8 · a picked seed, on film",
    body: "The settings of organs-lamps-v8 on a quarter of the area, at the one seed that built a honeycomb: by tick 16,000 a green body is about a dozen chambers with thin walls, and scavengers live inside them. By tick 36,000 they are gone. It takes about 3 GB of memory and a minute to reach.",
  },
  {
    file: "mosaic-lamps-v8",
    model: "field-ecology-v8 · slow lives, drifting lamps",
    founders: 262144,
    ceiling: 1572864,
    grid: 1024,
    torus: 1024,
    dt: "1/1",
    kind: "v8",
    chosen: "V8 · drifting lamps, on film",
    body: "The slow world's rules under 96 broad lamps that drift about 0.4 of its width in 40,000 ticks. It fills with separate bodies of many colours on black, with walls, layers and cores: 912,558 organisms at tick 40,000 on seed 203. It takes 10 GB of memory.",
  },
  {
    file: "mosaic-uniform-v8",
    model: "field-ecology-v8 · slow lives, even light",
    founders: 524288,
    ceiling: 1572864,
    grid: 1024,
    torus: 1024,
    dt: "1/1",
    kind: "v8",
    chosen: "V8 · even light, on film",
    body: "Feeding, spending and ageing run 16 times slower than under the broad lamps, and every cell gets the same dim light. Almost empty until tick 20,000, richest from about 40,000: 487,202 organisms at tick 48,000, in coiled and walled bodies, pocketed tissue and nets. It takes 10 GB of memory.",
  },
  {
    file: "tissue-lamps-v8",
    model: "field-ecology-v8 · broad still lamps",
    founders: 2560000,
    ceiling: 3145728,
    grid: 1024,
    torus: 1024,
    dt: "1/1",
    kind: "v8",
    chosen: "V8 · broad lamps, on film",
    body: "Under 96 broad lamps that stand still, 1.3 to 1.5 million organisms at tick 3,000 over three seeds, in joined tissues with cores, veins and holes. It takes 20 GB of memory.",
  },
  {
    file: "foam-uniform-v8",
    model: "field-ecology-v8 · even light",
    founders: 640000,
    ceiling: 1572864,
    grid: 512,
    torus: 512,
    dt: "1/1",
    kind: "v8",
    chosen: "V8 · no lamps at all",
    body: "Light falls on every cell alike, so no outline comes from a lamp: rimmed bodies, nested chambers and scrolls packed side by side. 339,000 to 379,000 organisms at tick 4,000 over three seeds.",
  },
  {
    file: "bodies-patches-v8",
    model: "field-ecology-v8 · drifting patches",
    founders: 640000,
    ceiling: 1572864,
    grid: 512,
    torus: 512,
    dt: "1/1",
    kind: "v8",
    chosen: "V8 · separate bodies",
    body: "Small patches of light drift, and each keeps a separate body with a cage, a shell or a nucleus. Their motion draws the tails. 289,000 to 363,000 organisms at tick 3,000 over three seeds.",
  },
  {
    file: "bodies-patches-large-v8",
    model: "field-ecology-v8 · drifting patches",
    founders: 2560000,
    ceiling: 3145728,
    grid: 1024,
    torus: 1024,
    dt: "1/1",
    kind: "v8",
    chosen: "V8 · four times the area",
    body: "The same drifting patches on 1,024² cells: 1.2 to 1.3 million organisms at tick 3,000 over three seeds, and the same kinds of body in each.",
  },
];

// Version 3 / V3.1 empirical data (experiments/v3_emergence/README.md).
export const v3Flagships = [
  {
    id: "membranes-512",
    film: "v3-membranes",
    filmLine: "4K60 film (ticks 100,000 → 103,200): 10.7 s on the full 512² ocean, then 3.5× and 6× close-ups.",
    tag: "V3.1 · fluid=damped · open 512²",
    name: "Core-shell biosphere",
    preset: "presets/giant-3m-v3.toml",
    wideStillId: "v3-membranes-512-wide",
    macroStillId: "v3-membranes-512-zoom",
    picture:
      "Dozens of discrete, free-swimming multi-species core-shell bodies (amber shells enclosing violet nuclei, cobalt rings around chartreuse cores) and a ~150-cell hollow-lumen sac across ~80% dark ocean. A 6-frame motion strip (ticks 100,000 → 101,500) confirms coherent swimming, pseudopod extension and symbiotic merging.",
    facts: ["Zero pairwise forces (INV-08)", "2,692 F16 weights / brain", "Weber-Fechner 4-octave sensing", "Clonal fidelity + tight junctions"],
    measured: [
      { label: "Alive at 100k", value: "122,000", note: "0 capacity-refused births" },
      { label: "Epi variance", value: "0.271", note: "climbed from 0.149 at 10k" },
      { label: "RMS vorticity", value: "0.445", note: "peaked at 0.546; 224–328 tps" },
    ],
  },
  {
    id: "chambers-512",
    film: "v3-chambers",
    filmLine: "4K60 film (ticks 100,000 → 103,200): 10.7 s on all 16 chambers, then 3.5× and 6× doorway jets.",
    tag: "V3.1 · fluid=project · 4×4 grid 512²",
    name: "Allopatric vortex chambers",
    preset: "presets/chambers-v3.toml",
    wideStillId: "v3-chambers-512-wide",
    macroStillId: "v3-chambers-512-coral",
    picture:
      "Sixteen semi-isolated 128×128 rooms joined by doorway slits under divergence-free MAC-projected fluid and downward gravity. Each chamber evolves a distinct biome — a hollow magenta dome, branching mint-white coral filaments, cobalt-silver medusae — coupled by doorway shear jets.",
    facts: ["Divergence-free fluid (div u = 0)", "Neumann zero-flux walls + slits", "Gentle shading α = 0.18", "Strict symplectic trophics"],
    measured: [
      { label: "Alive at 100k", value: "128,460", note: "0 capacity-refused births" },
      { label: "RMS vorticity", value: "0.476", note: "peaked at 0.506; 2.3× V3.0 chambers" },
      { label: "Epi variance", value: "0.269", note: "305–350 tps on 1× RTX 4090" },
    ],
  },
];

export type V3Mechanism = {
  id: string;
  name: string;
  key: string;
  optionA: { value: string; label: string; effect: string };
  optionB: { value: string; label: string; effect: string };
  rule: string;
};

export const v3Mechanisms: V3Mechanism[] = [
  {
    id: "fluid",
    name: "2D viscous fluid",
    key: "fluid",
    optionA: { value: "damped", label: "Damped film", effect: "Momentum-damped compressible 2D flow unlocks free-swimming hollow membranes and core-shell bodies." },
    optionB: { value: "project", label: "MAC incompressible", effect: "Red-Black pressure projection enforces div(u) = 0 for vortex dipole wakes and chamber gyres." },
    rule: "Organisms exchange momentum with the fluid via Newton's 3rd-law propulsion recoil; zero pairwise particle forces.",
  },
  {
    id: "morph-sense",
    name: "4-octave morphogen sensing",
    key: "morph-sense",
    optionA: { value: "weber-fechner", label: "Weber-Fechner fold-change", effect: "ln(1 + s/s₀) and SO(2)-clamped L_k ∇ln(s_k + s₀) stay sensitive across 5 decades and 4 length octaves." },
    optionB: { value: "michaelis", label: "Michaelis saturation", effect: "Legacy s/(s + s₀) derivative collapses 100–10,000× on dense colonies (-53% biomass in A/B control)." },
    rule: "Paid via Flow::Signaling on every tick; morphogens diffuse at 4 octaves (L ≈ 1.2, 3.8, 12.1, 33.3 cells) without counterfeiting food.",
  },
  {
    id: "fidelity",
    name: "Clonal somatic fidelity",
    key: "fidelity",
    optionA: { value: "tight", label: "Clonal (p = 0.05 / 0.01)", effect: "Isolated LaneKind::Attempt RNG preserves coherent monochrome multi-cell tissues while allowing speciation." },
    optionB: { value: "drift", label: "Drift (p = 1.0 / 1.0)", effect: "Mutating every birth crosses the Eigen error threshold, cutting biomass 26% and scrambling bodies into confetti." },
    rule: "Exact clone copies inherit weights and chemistry intact unless the deterministic attempt lane fires a germline mutation.",
  },
  {
    id: "trophics",
    name: "Symplectic trophics & lysis",
    key: "trophics",
    optionA: { value: "strict", label: "Strict + symplectic lysis", effect: "Lysis deposits J·a (zero self-toxicity); polarized symbiotic chemistry yields up to 2.86× more energy than neutral light." },
    optionB: { value: "legacy", label: "Legacy broad uptake", effect: "Easy raw-sunlight harvesting fills the ocean with biome-locked slabs instead of core-shell cross-feeding." },
    rule: "Unconverted uptake returns to the field along the 90°-orthogonal symplectic partner J·a with exact INV-03 conservation.",
  },
  {
    id: "junctions",
    name: "Tight-junction permeability",
    key: "junctions",
    optionA: { value: "2.5", label: "Sealed compartments (κ = 2.5)", effect: "Symmetric harmonic face conductance φ(ρ) = 0.04 + 0.96/(1 + κρ) traps conserved nutrients inside membranes." },
    optionB: { value: "off", label: "Open diffusion (κ = 0)", effect: "Conserved nutrients leak freely across dense cell walls (-6.2% biomass in matched control)." },
    rule: "Doubly-stochastic face weights on conserved planes (e, m₀..m₇) guarantee exact INV-01/INV-02/INV-03 with zero extra CFL substeps.",
  },
  {
    id: "pressure",
    name: "Monolayer steric EOS",
    key: "pressure",
    optionA: { value: "cubic", label: "Cubic hard-core (rest 1.0)", effect: "Zero repulsion below ρ ≤ 1.0 lets cells pack into thin 1–3 cell membranes while resisting stacking above ρ > 1.0." },
    optionB: { value: "quadratic", label: "Quadratic EOS", effect: "Softer density response widens thin filaments into thicker sheets." },
    rule: "O(N) CIC density field computes continuum pressure P(ρ) and -∇P purely on the grid — never O(N²) particle-particle pairs.",
  },
];

export type V3ControlRow = {
  id: string;
  label: string;
  switchSpec: string;
  kind: "treatment" | "control" | "ablation";
  live: number;
  orgEnergy: number;
  fieldEnergy: number;
  rmsVort: number;
  epiVar: number;
  stillId?: string;
  note: string;
};

export const v3Controls: V3ControlRow[] = [
  {
    id: "treatment",
    label: "Full V3.1 treatment",
    switchSpec: "all V3.1 Option A",
    kind: "treatment",
    live: 43654,
    orgEnergy: 156376,
    fieldEnergy: 203595,
    rmsVort: 0.469,
    epiVar: 0.239,
    stillId: "v3-g9-treatment",
    note: "Branching hollow-lumen membranes & core-shell bodies in ~70% dark ocean",
  },
  {
    id: "chem-only",
    label: "Chemistry-only (G9)",
    switchSpec: "--ab model=field-ecology-v3-chemistry-only",
    kind: "control",
    live: 21634,
    orgEnergy: 77697,
    fieldEnergy: 715004,
    rmsVort: 0.0,
    epiVar: 0.000019,
    stillId: "v3-g9-chem-only",
    note: "-50% pop, 3.5× worse harvesting, 0.000 vorticity — static founder streaks",
  },
  {
    id: "fresh",
    label: "Fresh offspring (G9)",
    switchSpec: "--ab model=field-ecology-v3-fresh-offspring",
    kind: "control",
    live: 0,
    orgEnergy: 0,
    fieldEnergy: 1038615,
    rmsVort: 0.0,
    epiVar: 0.0,
    note: "Total extinction — inherited neural weights are strictly required to live",
  },
  {
    id: "michaelis",
    label: "Michaelis sensing",
    switchSpec: "--ab morph-sense=michaelis",
    kind: "ablation",
    live: 21463,
    orgEnergy: 73516,
    fieldEnergy: 623909,
    rmsVort: 0.275,
    epiVar: 0.181,
    stillId: "v3-g9-michaelis",
    note: "-51% pop, -53% biomass, -41% vorticity — membrane web collapses to small dots",
  },
  {
    id: "drift",
    label: "Drift mutations",
    switchSpec: "--ab fidelity=drift",
    kind: "ablation",
    live: 33129,
    orgEnergy: 115560,
    fieldEnergy: 325025,
    rmsVort: 0.473,
    epiVar: 0.459,
    stillId: "v3-g9-drift",
    note: "-24% pop, -26% biomass — Eigen error-threshold meltdown restores rainbow confetti",
  },
  {
    id: "no-junctions",
    label: "No tight junctions",
    switchSpec: "--ab junctions=off",
    kind: "ablation",
    live: 43302,
    orgEnergy: 146689,
    fieldEnergy: 204915,
    rmsVort: 0.526,
    epiVar: 0.225,
    note: "-6.2% organism biomass without conserved-plane compartment sealing",
  },
  {
    id: "legacy-trophics",
    label: "Legacy trophics",
    switchSpec: "--ab trophics=legacy",
    kind: "ablation",
    live: 64396,
    orgEnergy: 221621,
    fieldEnergy: 26942,
    rmsVort: 0.51,
    epiVar: 0.204,
    note: "Easy neutral light replaces sparse core-shell symbiosis with dense biome slabs",
  },
];

export const v3Hardware = [
  {
    scale: "256² · ~42k–44k orgs (H=24, 3,628 F16 params)",
    metal: "141–166 tps",
    cuda: "475–556 tps",
    ratio: "~3.4×",
    note: "V3.0 matched ~44k scale; V3.1 (~32k–44k) hits 512–724 tps on 1× 4090",
  },
  {
    scale: "256² · 100,000 orgs (H=24, 3,628 F16 params)",
    metal: "76.4–110.9 tps",
    cuda: "303.4 tps",
    ratio: "~2.7–4.0×",
    note: "Exceeds 60 FPS locally on M5 Ultra; 606+ tps across 2× 4090",
  },
  {
    scale: "512² · ~122k–128k orgs (H=16, 2,692 F16 params)",
    metal: "—",
    cuda: "305–350 tps",
    ratio: "—",
    note: "100,000-tick V3.1 flagships finish in ~5.5 min per GPU",
  },
  {
    scale: "512² · 400,000 orgs (H=16, 2,692 F16 params)",
    metal: "22.3 tps",
    cuda: "109.2 tps",
    ratio: "~4.9×",
    note: "M5 Ultra wins single-world RAM (256 GiB vs 24.6 GiB/4090)",
  },
];

export const v3Residuals = [
  {
    title: "Multi-ring concentric bullseyes are not routine yet",
    body: "V3.1 produces core-shell bodies, hollow sacs, layered swimmers and 1-cell tendrils, but does not yet routinely self-assemble multi-ring concentric 1-cell circular membranes separated by wide circular moats like Fraser Price's 1M–3M-organism videos.",
  },
  {
    title: "Scale and evolutionary horizon gap remains",
    body: "The longest V3.1 flagships ran 122k–128k organisms on 512² for 100,000 ticks (~5.5 min on RTX 4090), still an order of magnitude smaller and shorter than multi-hour 1M–3M-organism runs.",
  },
  {
    title: "Tight-knot packing vs filament width tradeoff",
    body: "Under cubic rest_density = 1.0, thin filaments stay crisp while dense core knots occasionally show multi-way Voronoi overlaps; increasing steric repulsion separates knots cleanly but widens filaments back into carpets.",
  },
  {
    title: "Live Studio viewport wired on Apple Metal; offline Voronoi remains richer",
    body: "Apple Metal and NVIDIA CUDA execute V3.1 end-to-end with Gate G4 parity (exact birth/population match, 4.3e-9 to 1.8e-5 energy parity), and flife-studio now opens every V3 preset and Checkpoint v4 live on Apple Metal or CPU with live field/vorticity/barrier toggles while offline 4K60 Voronoi cinema export runs via flife v3 batch-render.",
  },
];

// Version 4 (`field-ecology-v4`) empirical data (experiments/v4_emergence/README.md).
export type V4Mechanism = {
  id: string;
  name: string;
  key: string;
  optionA: { value: string; label: string; effect: string };
  optionB: { value: string; label: string; effect: string };
  rule: string;
};

export const v4Mechanisms: V4Mechanism[] = [
  {
    id: "adhesion",
    name: "Cadherin adhesion & sealing",
    key: "adhesion",
    optionA: {
      value: "on",
      label: "First-shell JKR + sealing",
      effect: "Selective homotypic & heterotypic cadherin bonding (r_adh = 1.52 d₀) plus tight-junction osmotic sealing: 99.4%–99.8% obligate multicellularity and pitch-black void.",
    },
    optionB: {
      value: "off",
      label: "No adhesion (extinct)",
      effect: "Disabling cadherin bonding & membrane sealing causes 100% extinction (0 alive by tick 25k) because solitary cells cannot survive ambient ocean depletion.",
    },
    rule: "Ruelle-stable nonlinear hard-core repulsion + strictly first-shell attraction (r_adh < √3 d₀) obeys exact Newton's 3rd law (< 1e-10 residual) with zero second-shell collapse.",
  },
  {
    id: "gap",
    name: "Gap-junction ATP & signaling",
    key: "gap",
    optionA: {
      value: "on",
      label: "Vascular ATP + bioelectric h",
      effect: "Passive Fickian ATP sharing (Transfer::Trophallaxis) and bioelectric h coupling drive coordinated tissue motility (0.63 vs 0.17 speed) and multi-organ patterning.",
    },
    optionB: {
      value: "off",
      label: "No gap junctions (biofilm)",
      effect: "Removing gap junctions eliminates intercellular coordination, bloating the biosphere into stagnant, 3.6× slower biofilm mats (249k cells, Δc = 0.249 vs 0.425).",
    },
    rule: "Exact two-pass conservative donor-capped transfer across cadherin-bonded neighbors: zero overdraft (INV-05), exact INV-03 closure.",
  },
  {
    id: "predation",
    name: "Contact phagocytosis & armor",
    key: "predation",
    optionA: {
      value: "on",
      label: "MHC phagocytosis + armor",
      effect: "Genetic MHC self/non-self recognition (dot(c_base_i, c_base_j)) prevents autoimmune organ cannibalism while driving active predatory arms races (380 E/tick @ 100k).",
    },
    optionB: {
      value: "off",
      label: "No contact predation",
      effect: "Disabling phagocytosis drops predation to 0, relaxes mean bite (0.34 → 0.214) and armor (0.34 → 0.241), and lowers clonal divergence (0.323 vs 0.425).",
    },
    rule: "Two-pass victim-capped extraction splits stolen ATP into predator assimilation + local detritus (Transfer::LyticRelease); armor & bite pay quadratic maintenance and uptake penalties.",
  },
  {
    id: "epi",
    name: "Clonal gene regulation",
    key: "epi",
    optionA: {
      value: "on",
      label: "Dynamic c_eff(h) + E_reg",
      effect: "Each cell evolves E_reg[4×4] so c_eff = norm(c_base + α·E_reg·h) differentiates genetically uniform clones into distinct internal & epidermal organs (‖Δc‖ = 0.744–0.897).",
    },
    optionB: {
      value: "off",
      label: "Static genome c_base",
      effect: "Locking expressed chemistry to c_base zeros clonal differentiation (Δc = 0) and scent signaling, cutting contact predation 4.3× (15.4 vs 66.3) and motility 22%.",
    },
    rule: "Steinberg differential adhesion reads expressed c_eff(h) for tissue-layer sorting while MHC predation reads inherited c_base so sister organs never eat each other.",
  },
  {
    id: "pcp",
    name: "Nissen PCP wedge polarity",
    key: "pcp",
    optionA: {
      value: "off",
      label: "Isotropic solid tissues",
      effect: "Isotropic mesenchymal cadherins pull clusters into thick, multi-hundred-cell solid polygonal organisms with internal cavities and smooth swimming (0.63–0.78 speed).",
    },
    optionB: {
      value: "on",
      label: "Apical-basal PCP sheets",
      effect: "Enabling lateral-wedge PCP anisotropy polarizes tissues into 1.43× faster (0.90) predatory ribbons & crests with 2.67× higher contact predation (177.1 vs 66.3).",
    },
    rule: "Symmetric pairwise PCP torque aligns neighboring polarity vectors without violating Newton's 3rd law on linear momentum.",
  },
  {
    id: "hippo",
    name: "Hippo-YAP contact mitosis",
    key: "hippo",
    optionA: {
      value: "2.8",
      label: "Contact-inhibited growth",
      effect: "Outer skin cells divide briskly while crowded hexagonal interiors throttle smoothly, growing 1,024 founders into discrete 100–2,000-cell organisms without wall-to-wall mats.",
    },
    optionB: {
      value: "4.6",
      label: "Relaxed crowding ceiling",
      effect: "Raising the Hippo contact ceiling allows denser interior proliferation and larger colonial sheets before metabolic limits cap body radius.",
    },
    rule: "Births are atomic transactions (INV-06) with semantic Philox addressing (INV-11); capacity limits record every refusal visibly (INV-12; 0 refused across all V4 runs).",
  },
  {
    id: "visc",
    name: "Kelvin-Voigt viscoelasticity",
    key: "visc",
    optionA: {
      value: "4.0",
      label: "Courant-stable tissue (4.0)",
      effect: "Velocity coupling strictly inside explicit-Euler hexagonal stability (k_visc·Z·Δt < 1): silky-smooth solid-body gliding with zero checkerboard lattice jitter.",
    },
    optionB: {
      value: "1.5",
      label: "Soft fluid tissue (1.5)",
      effect: "Lower internal viscosity increases cell-cell sliding and shear rearrangement under active actomyosin contraction and crawling.",
    },
    rule: "Pairwise relative-velocity damping transfers equal-and-opposite impulse between bonded cells; active thrust, contraction & shear pay paid mechanical work.",
  },
];

export type V4ControlRow = {
  id: string;
  label: string;
  switchSpec: string;
  kind: "treatment" | "control" | "ablation";
  live: number;
  orgEnergy: number;
  predationFlow: number;
  meanSpeed: number;
  epiDiv: number;
  stillId?: string;
  note: string;
};

export const v4Controls: V4ControlRow[] = [
  {
    id: "c01",
    label: "Full V4 multicellular",
    switchSpec: "presets/genesis-v4.toml (all laws on)",
    kind: "treatment",
    live: 129552,
    orgEnergy: 228242,
    predationFlow: 66.3,
    meanSpeed: 0.63,
    epiDiv: 0.425,
    stillId: "v4-ab-full",
    note: "99.81% clustered, 770.2 gap ATP flow, 17.0 scent signaling — grows to 380.2 predation & 0.744 Δc by tick 100k",
  },
  {
    id: "c02",
    label: "Nissen PCP polarity ON",
    switchSpec: "--ab pcp=on",
    kind: "ablation",
    live: 129685,
    orgEnergy: 288572,
    predationFlow: 177.1,
    meanSpeed: 0.90,
    epiDiv: 0.370,
    stillId: "v4-ab-pcp",
    note: "Apical-basal wedge polarity drives 1.43× faster polarized ribbons and 2.67× higher contact predation",
  },
  {
    id: "c03",
    label: "No gap junctions",
    switchSpec: "--ab gap=off",
    kind: "ablation",
    live: 249224,
    orgEnergy: 580235,
    predationFlow: 29.4,
    meanSpeed: 0.17,
    epiDiv: 0.249,
    stillId: "v4-ab-nogap",
    note: "Zero vascular ATP or bioelectric h conduction: collapses into stagnant 3.6× slower wall-to-wall biofilm mats",
  },
  {
    id: "c04",
    label: "Static epigenetics",
    switchSpec: "--ab epi=off",
    kind: "ablation",
    live: 173399,
    orgEnergy: 285272,
    predationFlow: 15.4,
    meanSpeed: 0.49,
    epiDiv: 0.0,
    note: "Locking c_eff = c_base zeros organ differentiation (Δc = 0) and scent signaling, cutting predation 4.3×",
  },
  {
    id: "c05",
    label: "No contact predation",
    switchSpec: "--ab predation=off",
    kind: "ablation",
    live: 160784,
    orgEnergy: 377799,
    predationFlow: 0.0,
    meanSpeed: 0.59,
    epiDiv: 0.323,
    note: "Zero phagocytosis relaxes evolved bite (0.214) and armor (0.241) and lowers clonal divergence 24%",
  },
  {
    id: "c06",
    label: "Chemistry-only (G9)",
    switchSpec: "--model field-ecology-v4-chemistry-only",
    kind: "control",
    live: 56210,
    orgEnergy: 102877,
    predationFlow: 4.3,
    meanSpeed: 0.10,
    epiDiv: 0.0,
    note: "Zeroed neural controllers: −57% pop, 6.4× slower, −15× predation, 0 signaling and ~0 clonal differentiation",
  },
  {
    id: "c07",
    label: "Fixed controller (G9)",
    switchSpec: "--model field-ecology-v4-fixed-controller",
    kind: "control",
    live: 47044,
    orgEnergy: 116089,
    predationFlow: 3.7,
    meanSpeed: 0.13,
    epiDiv: 0.041,
    stillId: "v4-ab-fixed",
    note: "Frozen neural weights (traits still evolve): −64% pop, 4.8× slower, −18× predation, −10× clonal divergence",
  },
  {
    id: "c08",
    label: "No cadherin adhesion",
    switchSpec: "--ab adhesion=off",
    kind: "ablation",
    live: 0,
    orgEnergy: 0,
    predationFlow: 0.0,
    meanSpeed: 0.0,
    epiDiv: 0.0,
    note: "Total extinction (0 alive by tick 25k) — proves obligate multicellularity in the lean Tilman R* ocean",
  },
  {
    id: "c09",
    label: "Fresh offspring (G9)",
    switchSpec: "--model field-ecology-v4-fresh-offspring",
    kind: "control",
    live: 0,
    orgEnergy: 0,
    predationFlow: 0.0,
    meanSpeed: 0.0,
    epiDiv: 0.0,
    note: "Total extinction (0 alive) — breaking clonal genome heredity destroys cadherin/MHC tissue coherence",
  },
];

export const v4G9Ensemble = [
  {
    model: "Full V4 (field-ecology-v4)",
    meanPop: "132,435",
    meanSpeedPred: "0.630 spd · 60.1 pred",
    meanEpiDiv: "0.406",
    note: "Seeds 401/402/403: 129,552 · 127,596 · 140,156 alive (99.8% clustered); wins 3/3 seeds on every metric",
  },
  {
    model: "Fixed controller (frozen neural W)",
    meanPop: "49,293 (−62.8%)",
    meanSpeedPred: "0.158 spd · 3.5 pred",
    meanEpiDiv: "0.041 (−10×)",
    note: "Seeds 401/402/403: 47,044 · 51,255 · 49,579 alive; loses 3/3 seeds (−2.7× pop, −4.0× speed, −17× predation)",
  },
  {
    model: "Chemistry-only (brains zeroed)",
    meanPop: "52,828 (−60.1%)",
    meanSpeedPred: "0.099 spd · 4.2 pred",
    meanEpiDiv: "0.00002",
    note: "Seeds 401/402/403: 56,210 · 50,034 · 52,240 alive; loses 3/3 seeds (−2.5× pop, −6.4× speed, 0 signaling)",
  },
  {
    model: "Fresh offspring (no heredity)",
    meanPop: "0 (−100%)",
    meanSpeedPred: "0.000 spd · 0.0 pred",
    meanEpiDiv: "0.000",
    note: "Total extinction — clonal heredity of genomes and MHC/cadherin identity is strictly necessary for survival",
  },
];

export const v4Hardware = [
  {
    scale: "512×512 · 113k–122k live cells (256² field)",
    metal: "378.8 tps",
    cuda1: "451.4 tps",
    cuda2: "903 tps (2 runs)",
    note: "Reference CPU runs 2.31 tps (5.0e-11 INV-03 residual); Metal is 164× CPU, 1× 4090 is 195× CPU",
  },
  {
    scale: "512×512 · 50k cells (fixed / sparse)",
    metal: "—",
    cuda1: "711 – 795 tps",
    cuda2: "1,500+ tps (2 runs)",
    note: "50,000-tick controlled ablations complete in ~65–110 seconds per world on Dual RTX 4090s",
  },
  {
    scale: "1024×1024 Giant · 395k live cells (512² field)",
    metal: "270.7 tps",
    cuda1: "165.2 tps",
    cuda2: "330 tps (2 runs)",
    note: "Apple M5 Ultra Metal (after 256-thread atomic reduction) beats 1× RTX 4090 by 1.64× at 395k cells (peak 469k)",
  },
  {
    scale: "4K60 Cinema export (1,501 frames, 2160²)",
    metal: "~3.5 min / film",
    cuda1: "3-way Gate G4",
    cuda2: "5–55 ppb parity",
    note: "Evolved 100k ticks on RTX 4090 CUDA, filmed 4,500 ticks on Apple M5 Ultra Metal, rendered on 28 CPU threads",
  },
];

export const v4Residuals = [
  {
    title: "Explicit lifting of baseline pure-field INV-08 (plan §5.4)",
    body: "Unlike v1–V3.1 (strictly zero pairwise forces), V4 explicitly activates plan §5.4's multicellular contact model variant—short-range first-shell cadherin adhesion, Ruelle-stable hard-core repulsion, gap junctions and contact phagocytosis—while keeping exact INV-01–INV-07 energy conservation and < 1e-10 Newton's-3rd-law momentum conservation.",
  },
  {
    title: "Scale and multi-hour horizon gap to Neural-Kimchi-4B remains",
    body: "V4 reaches 395,162–468,968 live independent cellular brains on 1024×1024 over 60k–100k ticks, roughly 3×–6× smaller in cell count and 10×–20× shorter in evolutionary horizon than Fraser Price's multi-hour runs; longer multi-million-tick evolutions remain to be explored.",
  },
  {
    title: "Compact 752-parameter brains trade depth for 400k+ scale",
    body: "Each V4 cell carries a lean 28 → 16 → 16 + E_reg[4×4] recurrent brain (752 F16 params) so 400,000+ independent controllers stay within L2/unified-memory bandwidth at 270–450 tps; deeper per-cell architectures and topology mutations (FL-043) are follow-on work.",
  },
  {
    title: "Interactive Studio V4 viewport renders live on macOS Metal",
    body: "flife-studio now binds both V3 and V4 directly on Apple Metal with multiscale Voronoi rendering and live color-mode toggles (key 4 for trophic armor/bite), while offline 4K60 cinema export runs through flife v4 batch-render.",
  },
];

// Version 5 (`field-ecology-v5`) empirical data (Round-3 100k Metal runs & paired 60k Brenner ablations).
export type V5Mechanism = {
  id: string;
  name: string;
  key: string;
  optionA: { value: string; label: string; effect: string };
  optionB: { value: string; label: string; effect: string };
  rule: string;
};

export const v5Mechanisms: V5Mechanism[] = [
  {
    id: "bonds",
    name: "Finite-valence cytoskeletal bonds",
    key: "bonds",
    optionA: {
      value: "on",
      label: "0–4 explicit springs + bending",
      effect: "Zero unbonded glue: explicit symmetric Hooke springs, Kelvin-Voigt damping and exact Lagrangian angular bending stiffness build articulated worms, rings and branched reefs (90%–96.5% multicellular, +67% biomass vs unbonded).",
    },
    optionB: {
      value: "off",
      label: "No cytoskeletal bonds",
      effect: "Disabling bonds collapses the world to solitary dust (0% multicellular, 0 cohesive COM swimming, 0 organ differentiation) and destroys 36% of population and 40% of living biomass.",
    },
    rule: "Unbonded neighbors only experience short-range steric repulsion; bonded pairs obey exact Newton's 3rd law (< 1e-11 residual) across stretch, damping and 3-body bending torques.",
  },
  {
    id: "rft",
    name: "Resistive-force-theory swimming",
    key: "mechanics.anisotropic_drag_ratio",
    optionA: {
      value: "2.2",
      label: "Cox slender-body (2.2×)",
      effect: "Smooth Cox slipstream drag (sphere → blunt tip → streamlined interior spine) lets active neural bending muscles propel multi-segment swimmers with zero thruster cheats (0.713 vs 0.000 wu in unit proof; 2.16 wu/s COM in pelagic).",
    },
    optionB: {
      value: "1.0",
      label: "Isotropic Stokes drag (1.0×)",
      effect: "Removing perpendicular-to-parallel drag anisotropy prevents undulating flagellar/serpent waves from generating net forward thrust, grounding articulated chains into stationary wiggling.",
    },
    rule: "Bond-count-smooth Cox drag eliminates 2-cell dumbbell exploits while preserving exact viscous dissipation accounting on every tick.",
  },
  {
    id: "far-vision",
    name: "3-octave far-field vision pyramid",
    key: "far_vision",
    optionA: {
      value: "on",
      label: "L0 + L1 + L2 mipmap vision",
      effect: "Each cell senses local field (L0) plus smoothed mid-range (L1, ~10 wu) and far-field (L2, ~24 wu) food, scent and biomass gradients: drives 1.73× faster COM swimming (1.55 vs 0.90) and 1.77× deeper organ differentiation.",
    },
    optionB: {
      value: "off",
      label: "Local L0 sensing only",
      effect: "Blinding L1/L2 far-field vision slashes cohesive COM speed 42%, organ differentiation 44%, branching 6× and evolutionary turnover 21% over 60,000 matched ticks.",
    },
    rule: "Two separable binomial downsample passes build L1/L2 density pyramids once per tick on GPU before neural inference reads them in heading-relative body frame.",
  },
  {
    id: "fidelity",
    name: "Somatic vs germline fidelity",
    key: "mutation.somatic_weight_probability",
    optionA: {
      value: "0.001",
      label: "Clonal somatic (0.001)",
      effect: "Birth-bonded somatic mitoses copy the genome at high fidelity so a multicellular animal stays genetically clonal (enabling organ division of labor) while unbonded germline spores mutate 4.5× faster with rare 3× macro-jumps.",
    },
    optionB: {
      value: "0.015",
      label: "Noisy somatic (0.015)",
      effect: "High somatic mutation scrambles neural controllers inside growing bodies, eroding coordinated muscle waves and clonal MHC identity.",
    },
    rule: "Somatic bonds form at mitosis only when the parent still has valence < 4 and neural bud-adhesion gate opens; every birth commits atomically (INV-06).",
  },
  {
    id: "predation",
    name: "Anchored Pareto trophics",
    key: "predation",
    optionA: {
      value: "on",
      label: "Michod Pareto + leverage",
      effect: "Convex specialization (w·√w) across [grazer, hunter, armor] plus anchored mechanical bite leverage (0.30 + 0.35·min(bonds,2)) drives clonal hunter-head / grazer-body organs (organ diff up to 0.222, 3,352 pred/tick in pelagic).",
    },
    optionB: {
      value: "off",
      label: "Grazers only (no predation)",
      effect: "Disabling contact predation removes hunter-prey selection pressure and collapses trophic arms races to pure nutrient grazing.",
    },
    rule: "Shared INV-05 single-spend donor cap (avail_for_pred = max(0, 0.98·E − vascular_out)) guarantees simultaneous vascular ATP sharing and predation can never create energy.",
  },
  {
    id: "gravity",
    name: "Pelagic gravity & Beer-Lambert light",
    key: "mechanics.gravity",
    optionA: {
      value: "0.0",
      label: "Zero-G pocket ocean",
      effect: "Drifting C.17 normalized nutrient pockets across open water or Neumann chambers elicit radial branching reefs, hollow swimming rings and allopatric room biomes.",
    },
    optionB: {
      value: "2.8",
      label: "Pelagic gravity + canopy",
      effect: "Downward gravity (g = 2.8) + top-down Beer-Lambert sunlight with biomass shading (α = 0.28) selects 100%-chain slender swimmers racing vertically between sunlit blooms and abyssal hunting zones.",
    },
    rule: "C.17 exact per-source energy normalization ensures identical total power P·Δt per tick regardless of grid size or local shading.",
  },
];

export type V5ControlRow = {
  id: string;
  label: string;
  switchSpec: string;
  kind: "treatment" | "control" | "ablation";
  live: number;
  orgEnergy: number;
  comSpeed: number;
  organDiff: number;
  predationFlow: number;
  meanGen: number;
  stillId: string;
  note: string;
};

export const v5Controls: V5ControlRow[] = [
  {
    id: "v5-c01",
    label: "Full V5 biomorphs",
    switchSpec: "presets/genesis-v5.toml (all laws on)",
    kind: "treatment",
    live: 60702,
    orgEnergy: 275405,
    comSpeed: 1.548,
    organDiff: 0.073,
    predationFlow: 161.4,
    meanGen: 94.4,
    stillId: "v5-ab-full",
    note: "96.3% multicellular (6,068 bodies, max 4,962 cells, 26.7% branching), 1.55 wu/s COM speed, 0.073 organ diff, 0 refused births",
  },
  {
    id: "v5-c02",
    label: "Fixed controller (H2 control)",
    switchSpec: "--model field-ecology-v5-fixed-controller",
    kind: "control",
    live: 59595,
    orgEnergy: 283545,
    comSpeed: 0.367,
    organDiff: 0.035,
    predationFlow: 24.6,
    meanGen: 70.9,
    stillId: "v5-ab-fixed",
    note: "Frozen neural weights (traits still evolve): −76% COM speed (4.2× slower!), −52% organ diff, −85% predation, 35× smaller max body (143)",
  },
  {
    id: "v5-c03",
    label: "No cytoskeletal bonds",
    switchSpec: "--ab bonds=off",
    kind: "ablation",
    live: 38754,
    orgEnergy: 165267,
    comSpeed: 0.0,
    organDiff: 0.0,
    predationFlow: 1356.7,
    meanGen: 125.0,
    stillId: "v5-ab-nobonds",
    note: "Solitary dust only (0% multicellular, 0 bodies, 0 COM speed, 0 organ diff) with −36% population and −40% total living biomass",
  },
  {
    id: "v5-c04",
    label: "No far-field vision (L0 only)",
    switchSpec: "--ab far_vision=off",
    kind: "ablation",
    live: 60089,
    orgEnergy: 278849,
    comSpeed: 0.897,
    organDiff: 0.041,
    predationFlow: 368.3,
    meanGen: 74.4,
    stillId: "v5-ab-nofar",
    note: "Blinding L1/L2 mipmap vision cuts cohesive COM speed 42%, organ differentiation 44%, branching 6× and evolutionary generation 21%",
  },
];

export const v5Hardware = [
  {
    scale: "768×768 · genesis-v5 (125k live cells, 384² field)",
    metal: "445 tps",
    horizon: "100,000 ticks in 230 s",
    parity: "rel 4.07e-5 (open)",
    note: "14,227 bonded bodies, 2,164 large bodies, gen 161–198, 0 capacity-refused births",
  },
  {
    scale: "768×768 · pelagic-v5 (108k live cells, g = 2.8)",
    metal: "420 tps",
    horizon: "100,000 ticks in 233 s",
    parity: "rel 3.50e-5 (benthic)",
    note: "27,363 slender swimmers (100% chain), 2.16 wu/s COM speed, gen 228–356, 3,352 pred/t",
  },
  {
    scale: "768×768 · chambers-v5 (133k live cells, 2×2 slits)",
    metal: "431 tps",
    horizon: "100,000 ticks in 239 s",
    parity: "rel 4.48e-5 (chambers)",
    note: "17,351 bonded bodies, 2,140 large bodies, 100% GPU bond symmetry, 0 refused births",
  },
  {
    scale: "512×512 · Brenner ablations (~60k live cells)",
    metal: "491 – 714 tps",
    horizon: "60,000 ticks in 83 – 121 s",
    parity: "Metal 3.0 atomic_float",
    note: "Replacing CAS loops with hardware atomic_float + simd_sum delivered a 22× GPU speedup",
  },
];

export const v5Residuals = [
  {
    title: "Multi-seed Gate G9 ensemble is single-seed so far",
    body: "The paired 60,000-tick Brenner causal ablations (full vs fixed-controller vs no-bonds vs no-far-vision) show huge effect sizes on seed 50501 (4.2× COM speed, −40% biomass, −42% vision speed), but a held-out 8-seed statistical ensemble matching FL-048 has not been run yet.",
  },
  {
    title: "Explicit lifting of pure-field INV-08 for cytoskeletal bonds",
    body: "Like V4, V5 operates under plan §5.4's multicellular contact variant—replacing V4's unbonded cadherin glue with finite-valence (0–4) persistent cytoskeletal bonds and steric exclusion while keeping exact INV-01–INV-07 energy and Newton's-3rd-law momentum conservation.",
  },
  {
    title: "Apple Silicon Metal 3.0 & live Studio wired; NVIDIA CUDA next",
    body: "V5 runs end-to-end on Reference CPU (F64) and Apple Silicon Metal 3.0 with verified Gate G4 parity across all three layouts (3.5e-5–4.5e-5 energy parity) and opens live in flife-studio on Metal or CPU; an NVIDIA CUDA backend remains follow-on work.",
  },
  {
    title: "880-parameter compact brains and 100k-tick horizon",
    body: "Each V5 cell runs an independent 36 → 16 → 16 + E_reg[4×4] controller (880 F16 weights) over 100,000 ticks (~120–356 generations); deeper recurrent brains, multi-million-tick runs and higher-valence organ skeletons are natural next experiments.",
  },
];

export type V6Mechanism = {
  id: string;
  key: string;
  name: string;
  optionA: { label: string; value: string; summary: string };
  optionB: { label: string; value: string; summary: string };
};

export const v6Mechanisms: V6Mechanism[] = [
  {
    id: "moats",
    key: "chem_force",
    name: "Orthogonal M_for Black Moats",
    optionA: {
      label: "Active (44)",
      value: "44.0",
      summary: "Projects out self-scent M_for = M − max(b·M, 0)b: identically zero self-collapse while carving crisp pitch-black moats between rival lineages.",
    },
    optionB: {
      label: "Off (0)",
      value: "0.0",
      summary: "Disables long-range chemomechanical exclusion forces, allowing distinct clades to collide directly without territorial moats.",
    },
  },
  {
    id: "adhesion",
    key: "adh_kin",
    name: "Dual-Layer Steinberg Cohesion",
    optionA: {
      label: "Cohesive (36)",
      value: "36.0",
      summary: "Genetic kinship (base_chem) binds differentiated tissues firmly together while expressed chemistry sorts interior cores from dermal armor.",
    },
    optionB: {
      label: "Loose (12)",
      value: "12.0",
      summary: "Weakens intercellular adhesion into smaller, rapidly budding swarms instead of 1,500–10,000-cell viscoelastic macro-organisms.",
    },
  },
  {
    id: "polymorphism",
    key: "r_max",
    name: "Kleiber Size Polymorphism",
    optionA: {
      label: "3× Boulders (2.9)",
      value: "2.9",
      summary: "Linear Kleiber maintenance (0.5 + 0.5·r/r0) lets giant armored dermal boulder-cells coexist permanently beside fine interior nuclei (p95/p05 up to 3.07×).",
    },
    optionB: {
      label: "Uniform (1.3)",
      value: "1.3",
      summary: "Caps cellular growth remodeling near baseline radius so armored dermal plates and micro-nuclei cannot diverge in scale.",
    },
  },
  {
    id: "visco",
    key: "visco",
    name: "Semi-Implicit Kelvin-Voigt Shear",
    optionA: {
      label: "Laminar (12)",
      value: "12.0",
      summary: "Unconditionally stable exponential neighbor velocity blending eliminates high-frequency particle jitter (velocity alignment 0.96–0.995).",
    },
    optionB: {
      label: "Inviscid (0)",
      value: "0.0",
      summary: "Removes tissue shear viscosity so contacting cells slide freely without cohesive protoplasmic momentum transfer.",
    },
  },
  {
    id: "predation",
    key: "bite_rate",
    name: "Armored Contact Engulfment",
    optionA: {
      label: "Predation (6.5)",
      value: "6.5",
      summary: "Strict INV-05 scaled contact engulfment gated by MHC kin mismatch rewards outer armored dermal cells and active hunting arms.",
    },
    optionB: {
      label: "Grazers Only (0)",
      value: "0.0",
      summary: "Turns off contact predation so all selection operates purely through ambient/organic nutrient competition and chemical moats.",
    },
  },
  {
    id: "fluid",
    key: "fluid_coupling",
    name: "Coupled 2D Viscous Fluid",
    optionA: {
      label: "Coupled (0.85)",
      value: "0.85",
      summary: "Active cell thrust drives a conserved 2D viscous velocity field (u_rms 3.9–7.2) that advects nutrients and chemical wakes through chamber slits.",
    },
    optionB: {
      label: "Static Medium (0)",
      value: "0.0",
      summary: "Decouples swimming impulse from the background fluid medium so transport relies purely on isotropic five-point diffusion.",
    },
  },
];

export type V6ControlRow = {
  id: string;
  stillId: string;
  label: string;
  kind: "treatment" | "fresh" | "fixed";
  model: string;
  live: number;
  eff: number;
  comSpeed: number;
  kinship: number;
  score: number;
  verdict: string;
  note: string;
};

export const v6Controls: V6ControlRow[] = [
  {
    id: "sunlight-evolved",
    stillId: "v6-ctrl-evolved",
    label: "Full V6 Neural Evolution (240k ticks)",
    kind: "treatment",
    model: "field-ecology-v6",
    live: 49817,
    eff: 0.849,
    comSpeed: 3.62,
    kinship: 0.952,
    score: 81.3,
    verdict: "391 gens · peak 85.4 · 9.2× biomass vs fixed",
    note: "Golden-capped electric sapphire clonal swimmers; 99.5% somatic multicellular births, 0 refused births, alignment 0.993.",
  },
  {
    id: "sunlight-fresh",
    stillId: "v6-ctrl-fresh",
    label: "Fresh Offspring Control (No Heredity)",
    kind: "fresh",
    model: "field-ecology-v6-fresh-offspring",
    live: 21100,
    eff: 0.591,
    comSpeed: 0.51,
    kinship: 0.113,
    score: 55.6,
    verdict: "RANDOM_CONFETTI_FOAM · 7.1× slower drift",
    note: "Exact same t=0 digest 396eff99: every child redraws random founder genes, collapsing into static rainbow confetti mush with flat 0.51 wu/s drift.",
  },
  {
    id: "sunlight-fixed",
    stillId: "v6-ctrl-fixed",
    label: "Fixed Controller Control (Frozen Brains)",
    kind: "fixed",
    model: "field-ecology-v6-fixed-controller",
    live: 5417,
    eff: 0.036,
    comSpeed: 2.22,
    kinship: 1.0,
    score: 67.2,
    verdict: "TOO_SPARSE · −89% biomass · −96% capture",
    note: "Exact same t=0 digest 396eff99 with neural weight mutation disabled: 98.8% barren ocean (and in protoplasm-v6 collapses 54.2× to 718 dying cells).",
  },
];

export const v6Trajectory = [
  { tick: "0", gen: "0", pop: "20,000", bwSz: "5", rPoly: "1.96×", layer: "0.00", score: "19.0", flag: "Random founders" },
  { tick: "40k", gen: "136.8", pop: "55,602", bwSz: "612", rPoly: "2.03×", layer: "0.35", score: "81.0", flag: "Early chambers" },
  { tick: "100k", gen: "239.1", pop: "52,448", bwSz: "1,771", rPoly: "2.37×", layer: "0.43", score: "86.3", flag: "Size + armor climb" },
  { tick: "120k", gen: "259.3", pop: "50,515", bwSz: "1,949", rPoly: "2.82×", layer: "0.49", score: "87.0", flag: "PASS_LIFELIKE" },
  { tick: "160k", gen: "287.1", pop: "56,911", bwSz: "1,202", rPoly: "3.07×", layer: "0.52", score: "89.7", flag: "PASS_LIFELIKE (peak)" },
  { tick: "200k", gen: "346.9", pop: "48,944", bwSz: "1,456", rPoly: "2.95×", layer: "0.56", score: "89.4", flag: "PASS_LIFELIKE" },
];

export const v6Hardware = [
  {
    scale: "640×640 · kimchi-moats-v6 (48.9k cells, 2×2 chambers)",
    metal: "264 – 365 tps",
    horizon: "200,000 ticks in 667 s",
    parity: "pop 444=444 · tot_rel 1.03e-5",
    note: "Score 89.4 PASS_LIFELIKE (peak 89.7), 347 gens, r95/05 2.95×, layering 0.56, moat 0.57, 0 refused births",
  },
  {
    scale: "704×704 · sunlight-garden-v6 (49.8k cells, benthic)",
    metal: "191 – 317 tps",
    horizon: "240,000 ticks in 988 s",
    parity: "pop 452=452 · tot_rel 1.35e-5",
    note: "391 gens (max 443), COM speed 3.62 wu/s (A3=100), +9.2× biomass & +23.6× capture vs frozen random brains",
  },
  {
    scale: "640×640 · protoplasm-v6 (38.9k cells, open plumes)",
    metal: "279 – 442 tps",
    horizon: "240,000 ticks in 702 s",
    parity: "pop 465=465 · tot_rel 9.77e-6",
    note: "322 gens, kinship 0.999, 99.4% somatic multicellularity, +54.2× biomass & +110× capture vs frozen brains",
  },
  {
    scale: "Power-Diagram 4K60 parallel render (2160², 32 threads)",
    metal: "901 frames in ~350 s",
    horizon: "15.0 s @ 60 fps (4K + 1080p)",
    parity: "INV-09 pure read-only",
    note: "Exact Laguerre/Voronoi cellular deformation with smin rounded corners, zero ball-and-stick lines",
  },
];

export const v6Residuals = [
  {
    title: "Paired causal proof is measured on two ecosystems (2 seeds); 8-seed Gate G9 ensemble next",
    body: "Both sunlight-garden-v6 (+9.2× biomass, +23.6× capture vs fixed-controller; +7.1× swimming speed vs fresh-offspring) and protoplasm-v6 (+54.2× biomass, +110× capture vs fixed-controller; +6.7× speed vs fresh-offspring) show dramatic single-seed causal gains from identical t=0 digests, while a preregistered multi-seed ensemble remains follow-on work.",
  },
  {
    title: "Cooperative biofilm ESS requires high solitary exposure cost",
    body: "Running 240,000 ticks exposed a real evolutionary-stability failure under low basal cost (0.55/s): unicellular adhesion=0 cheaters inevitably invaded after ~100k ticks. Enforcing kin-epithelium shielding (basal 1.65/s) + cooperative extracellular digestion (16% solitary vs 100% at ≥3 kin contacts) locked somatic multicellularity at 97.4%–99.6% permanently.",
  },
  {
    title: "Multicellular contact forces lift pure-field INV-08 explicitly",
    body: "V6 uses soft Hertzian steric exclusion, dual-layer Steinberg adhesion, semi-implicit Kelvin-Voigt shear, gap-junction ATP conductance and armored engulfment (plan §5.4 multicellular variant) while preserving exact INV-01–INV-07 energy and Newton's-3rd-law momentum conservation.",
  },
  {
    title: "Apple Silicon Metal 3.0 & live Studio wired; CUDA & GPU Power-Diagram viewport next",
    body: "V6 runs end-to-end on Reference CPU (F64) and Apple Metal 3.0 with exact population parity across all three layouts (465=465, 452=452, 444=444; tot_rel 9.8e-6–1.4e-5) and opens live in flife-studio with per-cell dynamic radii; CUDA kernels and a GPU-native live Power-Diagram Voronoi viewport shader remain follow-on work.",
  },
];

export type V7Mechanism = {
  id: string;
  key: string;
  name: string;
  optionA: { label: string; value: string; summary: string };
  optionB: { label: string; value: string; summary: string };
};

export const v7Mechanisms: V7Mechanism[] = [
  {
    id: "adhesion",
    key: "adhesion",
    name: "Cadherin-Saturated Stokes Adhesion",
    optionA: {
      label: "Active (7.8)",
      value: "7.8",
      summary: "True overdamped Stokes-flow equilibrium (k·Δt = 0.45, zero boiling) with cadherin receptor saturation and osmotic sealing: binds clonal cells into laminar sheets without solid-marble collapse.",
    },
    optionB: {
      label: "Off (0)",
      value: "0.0",
      summary: "Disables kin cadherin adhesion so cells cannot form osmotically sealed multicellular sheets or coherent tissues.",
    },
  },
  {
    id: "aniso",
    key: "aniso",
    name: "Nematic Membrane Tension (cos 2φ)",
    optionA: {
      label: "Active (6.2)",
      value: "6.2",
      summary: "Multiplicative cos(2φ) planar-polarity shaping along each cell's tangent opens hollow dark vacuoles, segmented swimming worms, and branching brain-coral labyrinths.",
    },
    optionB: {
      label: "Isotropic (0)",
      value: "0.0",
      summary: "Removes planar-polarity anisotropy so attractive adhesion acts isotropically in all directions around every cell.",
    },
  },
  {
    id: "particle-life",
    key: "k_pl",
    name: "Asymmetric Particle-Life (4×4 K_i)",
    optionA: {
      label: "Active (2.6)",
      value: "2.6",
      summary: "Degree-normalized (1/√n) heritable non-reciprocal 4×4 coupling K_i drives chase/flee frontier motility and multi-species sorting alongside neural steering.",
    },
    optionB: {
      label: "Off (0)",
      value: "0.0",
      summary: "Disables asymmetric particle-life interactions, leaving only overdamped steric exclusion, cadherin adhesion, and active neural thrust.",
    },
  },
  {
    id: "bioelectric",
    key: "excite",
    name: "Bioelectric Gap-Junction Organ Waves",
    optionA: {
      label: "Coupled (on)",
      value: "on",
      summary: "Blends each cell's 4D excitable state with local kin neighbors (0.72 neural drive + 0.28 gap coupling), turning clonal tissues into differentiated multi-cell organs (std 0.16–0.42).",
    },
    optionB: {
      label: "Off (off)",
      value: "off",
      summary: "Freezes excitable state dynamics at static genetic identity g_i, suppressing bioelectric waves and clonal organ differentiation.",
    },
  },
  {
    id: "predation",
    key: "bite_rate",
    name: "Cyclic RPS Predation on S³",
    optionA: {
      label: "Predators (18)",
      value: "18.0",
      summary: "Unconditional victim-push cyclic Rock-Paper-Scissors contact engulfment on S³ sustains 58%–77% active trophic arms races and rich corpse detritus recycling (2.8× uptake) with exact INV-03/INV-05.",
    },
    optionB: {
      label: "Grazers Only (0)",
      value: "0.0",
      summary: "Disables contact engulfment so selection operates purely via drifting nutrient currents, junctional sealing, and vascular cooperation.",
    },
  },
  {
    id: "sharing",
    key: "share",
    name: "Unconditional-Push Vascular Sharing",
    optionA: {
      label: "Active (16)",
      value: "16.0",
      summary: "Two-pass donor-pushed vascular ATP transport across kin contacts (exact INV-03/INV-05 even at 120 cells/bin) feeds interior reef cells up to 85.2% active sharing in sunlit canopies.",
    },
    optionB: {
      label: "Off (0)",
      value: "0.0",
      summary: "Turns off intercellular ATP sharing so buried interior cells cannot receive vascular nutrients from feeding margins.",
    },
  },
];

export type V7ControlRow = {
  id: string;
  stillId: string;
  label: string;
  kind: "treatment" | "fixed" | "fresh";
  model: string;
  live: number;
  thinMembrane: number;
  meanSpeed: number;
  foodAlign: number;
  clonalStd: number;
  score: number;
  verdict: string;
  note: string;
};

export const v7Controls: V7ControlRow[] = [
  {
    id: "kimchi-evolved",
    stillId: "v7-ctrl-evolved",
    label: "Full V7 Neural Evolution (100k · 312 gens)",
    kind: "treatment",
    model: "field-ecology-v7",
    live: 104277,
    thinMembrane: 0.411,
    meanSpeed: 1.69,
    foodAlign: 0.212,
    clonalStd: 0.161,
    score: 63.6,
    verdict: "100.0% vs frozen brains (101,535 vs 0) · 6.3× thin membrane",
    note: "Full independent 800-weight neural evolution + K_i + g_i on 512²: evolves 41.1% thin coral membranes (M = 78.8, A = 89.0), 4.1× stronger food chemotaxis (+0.212), 2.8× faster speed, and beats t=50k ancestors 90.6%.",
  },
  {
    id: "kimchi-fixed",
    stillId: "v7-ctrl-fixed",
    label: "Fixed Controller Control (Frozen Brains)",
    kind: "fixed",
    model: "field-ecology-v7-fixed-controller",
    live: 91941,
    thinMembrane: 0.065,
    meanSpeed: 0.61,
    foodAlign: 0.051,
    clonalStd: 0.073,
    score: 31.0,
    verdict: "LOSES 0.0% vs 100.0% to Full V7 · 88.6% solid jammed blobs · −32.6 score",
    note: "Identical 512² seed 77001 with all 800 neural weights frozen (g_i & K_i still free for 202 gens): collapses visually into monochrome slow blobs (0.61 wu/s, 6.5% thin membrane, M = 14.3) and is wiped out 0 vs 101,535 by Full V7.",
  },
  {
    id: "kimchi-fresh",
    stillId: "v7-ctrl-fresh",
    label: "Fresh Offspring Control (No Heredity)",
    kind: "fresh",
    model: "field-ecology-v7-fresh-offspring",
    live: 0,
    thinMembrane: 0.0,
    meanSpeed: 0.0,
    foodAlign: 0.0,
    clonalStd: 0.0,
    score: 0.0,
    verdict: "TOTAL EXTINCTION (0 alive after 306,485 births · 0 auto-reseed)",
    note: "Identical 512² seed 77001 with zero heritability: all 275,570 units of field energy sit untouched on an empty ocean, proving heritable clonal kin recognition & adhesion are physically required to survive junctional-sealing thermodynamics.",
  },
];

export const v7Tournaments = [
  {
    matchup: "Full V7 vs Frozen Brains (neural-kimchi)",
    span: "fixed-ctrl 100k (202g) → full V7 100k (312g)",
    share: "100.0%",
    cells: "101,535 vs 0",
    verdict: "DARWINIAN_DOMINANCE",
    note: "Isolates neural weight evolution specifically (both cohorts evolved g_i & K_i 100k ticks)",
  },
  {
    matchup: "Stone Baffles (founders → evolved)",
    span: "t=0 (0g) → t=100k (273g)",
    share: "100.0%",
    cells: "110,171 vs 0",
    verdict: "DARWINIAN_DOMINANCE",
    note: "Evolved baffle reefs completely displace naive random founders in neutral 15k-tick combat",
  },
  {
    matchup: "Open Ocean (founders → evolved)",
    span: "t=0 (0g) → t=100k (312g)",
    share: "100.0%",
    cells: "104,221 vs 0",
    verdict: "DARWINIAN_DOMINANCE",
    note: "Complete competitive sweep over naive tick-0 founders with 0 capacity-refused births",
  },
  {
    matchup: "Sunlight Garden (founders → evolved)",
    span: "t=0 (0g) → t=100k (485g)",
    share: "95.3%",
    cells: "68,452 vs 3,804",
    verdict: "DARWINIAN_DOMINANCE",
    note: "Overwhelming biomass dominance by evolved sunlit canopy genomes over founders",
  },
  {
    matchup: "Open Ocean (mid → late climb)",
    span: "t=50k (179g) → t=100k (312g)",
    share: "90.6%",
    cells: "102,476 vs 10,833",
    verdict: "DARWINIAN_DOMINANCE",
    note: "Continuous open-ended adaptation past gen 179: late brains crush already-evolved 50k brains 9.5:1",
  },
  {
    matchup: "Stone Baffles (mid → late climb)",
    span: "t=50k (146g) → t=100k (273g)",
    share: "60.9%",
    cells: "63,596 vs 42,589",
    verdict: "DARWINIAN_ADVANTAGE",
    note: "Sustained late-stage fitness climb across balanced multi-clade baffle niches (H = 0.999)",
  },
  {
    matchup: "Sunlight Garden 50k → 100k (honest plateau)",
    span: "t=50k (221g) → t=100k (485g)",
    share: "49.0%",
    cells: "48,517 vs 43,847",
    verdict: "NEUTRAL_OR_DRIFT",
    note: "Canopy reef already converges by gen 221 under intense top-down sunlight (52.5% pop share / 49.0% biomass)",
  },
];

export const v7Trajectory = [
  { tick: "25k", gen: "70.3", pop: "90,353", entropy: "0.77", trophic: "78% · 82%", morph: "11.5", score: "43.7", flag: "Early baffle colonization" },
  { tick: "50k", gen: "146.2", pop: "99,024", entropy: "0.83", trophic: "79% · 82%", morph: "28.2", score: "47.5", flag: "9,985-cell reef assembly" },
  { tick: "75k", gen: "202.1", pop: "89,642", entropy: "1.00", trophic: "53% · 52%", morph: "34.5", score: "53.0", flag: "Balanced two-clade RPS · 0.909 coh" },
  { tick: "100k", gen: "273.4", pop: "88,178", entropy: "1.00", trophic: "59% · 44%", morph: "42.5", score: "59.1", flag: "6,054-cell coral reef · 100% vs t=0" },
];

export const v7Hardware = [
  {
    scale: "512×512 · baffles-ecosystem-v7 (88k–99k brains, SDF arches)",
    metal: "174.7 tps",
    horizon: "100,000 ticks in 573 s",
    parity: "Gate G4 PASS (baffles)",
    note: "273 gens (8.59M births, 0 refused), H = 0.999, 100% t0→100k & 60.9% 50k→100k wins",
  },
  {
    scale: "512×512 · neural-kimchi-v7 (79k–119k brains, open ocean)",
    metal: "154.0 tps",
    horizon: "100,000 ticks in 649 s",
    parity: "Gate G4 PASS (open + chambers)",
    note: "312 gens (8.79M births, 0 refused), 41.1% thin membrane, 100% vs frozen brains, 90.6% 50k→100k",
  },
  {
    scale: "512×512 · sunlight-garden-v7 (80k–114k brains, benthic)",
    metal: "88.8 tps",
    horizon: "100,000 ticks in 1,126 s",
    parity: "Gate G4 PASS (benthic)",
    note: "485 gens (14.24M births, 0 refused), 31.6k canopy reef, 95.3% t0→100k dominance",
  },
  {
    scale: "512×512 · fixed-controller + 120-cell/bin INV-03 + 4K60 render",
    metal: "212.9 tps",
    horizon: "4K60 1,500 frames in ~3 min",
    parity: "120-cell/bin INV-03 PASS",
    note: "Exact Checkpoint v10 roundtrip across 4 layouts + GPU-native 3D specular beveled-Voronoi renderer",
  },
];

export const v7Residuals = [
  {
    title: "Single-seed paired causal campaign so far; multi-seed Gate G9 ensemble next",
    body: "The three 100k 512² flagships and paired fresh-offspring / fixed-controller controls establish dramatic single-seed effects (100.0% neural win over frozen brains, total EXTINCT without heredity, 90.6% / 60.9% mid-to-late climb, 0 refused births), while a preregistered 8-seed held-out ensemble remains follow-on work.",
  },
  {
    title: "Sunlight 50k → 100k plateau & open-ocean lineage coalescence",
    body: "Under intense top-down sunlight, sunlight-garden-v7 reaches its dominant canopy architecture by tick 50k (gen 221), giving an honest 49.0% biomass / 52.5% population NEUTRAL_OR_DRIFT tie from 50k→100k after crushing founders 95.3%. Meanwhile periodic neural-kimchi-v7 coalesces to one hyper-competitive lineage (H = 0.0, still winning 90.6% from 50k→100k), whereas SDF stone baffles sustain balanced two-clade coexistence (H = 0.999) past 273 generations.",
  },
  {
    title: "Explicit plan §5.4 lifting of pure-field INV-08 for overdamped cellular contact",
    body: "V7 combines a cell-resolution 512² 6-plane conserved field (E_amb, E_org, M_0..M_3) with overdamped short-range cadherin/nematic/particle-life interactions (r_int = 4.8 wu) and unconditional-push vascular/RPS transfers while preserving strict INV-01–INV-07 and INV-09–INV-15.",
  },
  {
    title: "Apple Silicon Metal 3.0 primary backend; NVIDIA CUDA port next",
    body: "V7 runs end-to-end on Reference CPU (F64) and Apple Silicon Metal 3.0 with verified Gate G4 parity across all four layouts (open, benthic, chambers, baffles) and GPU-native 4K60 3D cellular rendering; an NVIDIA CUDA backend remains follow-on work.",
  },
];

// Version 8 (README "FieldEcologyV8"; the figures of the film's world are its stills', lib/v8-stills.json).
export const v8Rules = [
  {
    name: "Many kinds of energy",
    body: "The field holds 32 kinds of energy, and each spreads and fades at its own rate. In the filmed worlds, light feeds 16 of them, or only 6 in the newest. The others reach the field only through what organisms give back.",
  },
  {
    name: "An inherited diet",
    body: "Each organism inherits which kinds feed it and how fast it eats them. One that eats many kinds gets less of each, and thin food is hard to eat, so a crowd that lives on its own leavings outlasts a lone organism.",
  },
  {
    name: "An inherited push",
    body: "It also inherits which kinds draw it in and which drive it off. Those pushes along the gradients around it move it, with drag and a small random jitter. No rule names another organism.",
  },
  {
    name: "Its own network",
    body: "104 inputs, 16 recurrent units and 68 outputs decide when it divides and which kinds of energy it gives back. With its diet and pushes that makes 3,192 inherited values. A quarter of births change some of them, or one in fifteen in the newest world.",
  },
  {
    name: "Leavings and newcomers",
    body: "Most of what an organism spends returns to the field, 81% to 88% in the filmed worlds, so neighbours live on one another's leavings. Each tick also adds newcomers with random genomes, up to 19 in the slow worlds and 256 in the fast one under still lamps, and almost all of their lines die out.",
  },
];

/** The controls on eight of V8's worlds, seed by seed (README "FieldEcologyV8"). */
export const v8Controls = [
  { world: "Slow lives, wide dim lamps", preset: "joined-lamps-v8", tick: 8000, seeds: [3006], full: ["1,233k"], fresh: ["119k"], noPush: ["274k"] },
  { world: "Slow lives, small bright lamps", preset: "anatomy-lamps-v8", tick: 24000, seeds: [216], full: ["1,056k"], fresh: ["263k"], noPush: ["198k"] },
  { world: "Slow lives, fewer and slower lamps", preset: "organs-lamps-v8", tick: 24000, seeds: [207], full: ["547k"], fresh: ["42k"], noPush: ["85k"] },
  { world: "Slow lives, drifting lamps", preset: "mosaic-lamps-v8", tick: 24000, seeds: [201], full: ["467k"], fresh: ["58k"], noPush: ["84k"] },
  { world: "Slow lives, even light", preset: "mosaic-uniform-v8", tick: 28000, seeds: [112], full: ["1,264k"], fresh: ["24k"], noPush: ["26k"] },
  { world: "Drifting patches", preset: "bodies-patches-v8", tick: 3000, seeds: [9775, 22, 33], full: ["289k", "306k", "363k"], fresh: ["30k", "42k", "50k"], noPush: ["20k", "43k", "44k"] },
  { world: "Even light", preset: "foam-uniform-v8", tick: 4000, seeds: [22, 33, 44], full: ["378k", "379k", "339k"], fresh: ["22k", "25k", "23k"], noPush: ["173k", "227k", "202k"] },
  { world: "Broad lamps", preset: "tissue-lamps-v8", tick: 3000, seeds: [55], full: ["1,323k"], fresh: ["145k"], noPush: ["689k"] },
];

export const v8Limits = [
  {
    title: "The settings were picked by eye",
    body: "The constants began as random draws, and Claude chose among the pictures. The slow world's rest on seeds 102, 104, 107, 108 and 110, and its film shows seed 107; seed 112 first ran afterwards and grew the same kinds of body. The broad-lamp world's rest on seeds 22, 33 and 44, and seeds 55 and 71 first ran afterwards. The drifting lamps were picked on seeds 22, 101, 102, 105 and 112. No person has reviewed any of them yet.",
  },
  {
    title: "The three newest worlds came from searches",
    body: "Each search changed the constants of the best world so far, and its favourites then met that world on seeds neither had run, ranked by two blind Claude judges. The many-part world won all 16 pairs on seeds 204 to 207. The cores-and-chambers world won 24.5 of 25 on seeds 215 to 219, where 23 were needed; two other favourites failed, and so did the winner of an earlier search on small worlds. The newest won 8 and 10 of 10 on seeds 3001 to 3010, where 8 from each judge were needed. Its search had gone astray by the end, chasing the taste of the program that scored it, so its last settings count as failed and an earlier round's were tested. Its picture and film here show seed 3006, picked by Claude from those ten. The other films show seeds 207 and 216, the judges' first choices, and, close up, seed 709, picked as the best of 30 worlds, and seed 778, picked from 308 pictures of 96 worlds.",
  },
  {
    title: "The counts include organisms no picture shows",
    body: "Nothing limits how many organisms stand on one grid cell, and a picture draws a pile as one dot. In the cores-and-chambers world on seed 216, 37.5% of them stood ten or more to a cell at tick 24,000, and one cell held 15,639. In the newest world on seed 3006 it was 25% at tick 8,000, and in the many-part world on seed 207 11%.",
  },
  {
    title: "Two worlds can fill up",
    body: "Both are tested for 24,000 ticks. Of the cores-and-chambers world, two seeds ran on to tick 48,000: seed 216 stayed healthy, and seed 221 reached the population ceiling before tick 28,000, where one family then held about half of it. The newest world was full by tick 9,000 under that same ceiling, so its own is twice as high. Seeds 3001 to 3003 then levelled off near 2 million organisms, with no birth refused, but broad plain domes and fog cover more of them at tick 24,000 than at 8,000.",
  },
  {
    title: "One seed in three failed",
    body: "For the slow world under drifting lamps, a pass mark was written down before three seeds ran for the first time. Seeds 202 and 203 passed. In seed 201 one family spread from tick 24,000 and held 63% of all organisms by tick 40,000, so it failed.",
  },
  {
    title: "The slow world in even light never settles",
    body: "Its numbers boom and crash. After tick 32,000, seed 112 held anywhere from 227,000 to 1.17 million organisms, and one family at times holds up to 72% of them. The film shows a chosen stretch of seed 107; by tick 56,000 one family holds 69% there and the picture is plainer.",
  },
  {
    title: "Lamps place the bodies",
    body: "The lamps are an input we choose, not something the world grew. In the five large worlds with lamps, they decide where life can feed and why a body's outer edge fades. With the lamps of the cores-and-chambers world, organisms cover 73% of a typical lamp's disc and 14% of the same disc put down at random. The walls, veins and holes are finer than any lamp, and the controls grow none of them under the same lamps. The slow world in even light has no lamps.",
  },
  {
    title: "The honeycomb is one world",
    body: "Two blind Claude judges ranked it first of 16. The other seven seeds with its settings grew smaller patches of thin walls or none. Nine organisms of one family cause its walls: counted at tick 16,000, the world left alone had 11 chambers, the world without those nine had 1, and six worlds without nine random neighbours had 4 to 9. Put into four new worlds, the two families built one walled body between them.",
  },
  {
    title: "Many edges are still soft",
    body: "The films that inspired the project show thin, sharp walls. Most edges here are soft bands, some bodies are broad plain clouds, and fewer sizes of structure sit inside one another.",
  },
  {
    title: "Large worlds ran on Metal alone",
    body: "The CPU reference and Metal agree bit for bit on the small worlds the tests run. The worlds shown here are too large for that check, and at this size each control has run on one seed.",
  },
];

// Plan §22.1 / README "Milestones and gates": evidence gates, not calendar promises.
export const milestones = [
  { id: "M0", name: "Compatible foundation", deliverable: "Runtime, typed arrays, an independent-network batch and a FrankenManim frame in one program", gates: ["G0"] },
  { id: "M1", name: "First living world", deliverable: "4,096 organisms with independent genomes, the ledger, reproduction, mutation and death, live", gates: ["G1", "G2"] },
  { id: "M2", name: "Usable laboratory", deliverable: "A polished 25k profile, inspector, interventions, checkpoint, resume, branches, recording", gates: ["G3", "G5", "G6"] },
  { id: "M3", name: "Qualified acceleration", deliverable: "CPU/Metal parity, persistent buffers, fused population inference, variable topology", gates: ["G4"] },
  { id: "M4", name: "Screenshot-scale world", deliverable: "400k independent networks near 10k parameters on a 1024² field, interactive, honest clocks", gates: ["G7", "G8"] },
  { id: "M5", name: "Scientific and visual release", deliverable: "A seed gallery, ablations, experiment reports, reliable Cinema export", gates: ["G9", "G10"] },
  { id: "M6", name: "Additional model families", deliverable: "field-ecology-v2 (21 switches), v3 / V3.1 (pure-field fluid), v4 (cadherin tissues), v5 (finite-valence biomorphs), v6 (Power-Diagram Voronoi protoplasm), rebuilt field-ecology-v7 (512² cell-resolution overdamped Stokes-flow Particle-NCA: 88k–113k independent 820-param SO(2)-equivariant F16 brains, cadherin receptor saturation, nematic membranes, cyclic RPS predation on S³, analytical SDF granite arches & directional-lit 3D specular beveled-Voronoi microscopy — 100k Metal evolutions beating frozen brains 100.0% to 0.0% head-to-head while zero-heredity controls go extinct), and field-ecology-v8 (a strictly pure field again: 32 kinds of energy, inherited diets, pushes and networks, and more than a million organisms on 1,024² cells)", gates: [] },
];

export const stack = [
  {
    name: "Asupersync",
    href: "https://github.com/Dicklesworthstone/asupersync",
    role: "Owns the session, cancellation, bounded queues and control lanes. 400,000 organisms never become 400,000 tasks.",
  },
  {
    name: "FrankenTorch",
    href: "https://github.com/Dicklesworthstone/frankentorch",
    role: "Typed tensors, the CPU reference, independent-network population kernels and the Metal gateway.",
  },
  {
    name: "FrankenNumPy",
    href: "https://github.com/Dicklesworthstone/franken_numpy",
    role: "Typed host arrays, layouts and the NumPy-exact Philox random streams every draw is named by.",
  },
  {
    name: "FrankenManim",
    href: "https://github.com/Dicklesworthstone/franken_manim",
    role: "The animation system: cameras, bulk particle and field primitives, overlays, timeline and export.",
  },
  {
    name: "FrankenSQLite",
    href: "https://github.com/Dicklesworthstone/frankensqlite",
    role: "The run catalog, command journal and experiment catalog. Never per-particle rows.",
  },
];

export const commands = [
  {
    comment: "What this machine and build can run, by running it",
    command: "cargo run --release -p flife-cli -- capabilities",
  },
  {
    comment: "1,024 ticks of the 4,096-organism reference world, headless",
    command:
      "cargo run --release -p flife-cli -- run presets/reference-small-world.toml --ticks 1024 --every 128 --metrics-every 128",
  },
  {
    comment: "The same world as PNG frames and an MP4",
    command:
      "cargo run --release -p flife-cli -- render presets/reference-small-world.toml --ticks 2560 --every 4 --width 1080 --height 1080 --out frames --video world.mp4",
  },
  {
    comment: "Live in the native Studio (macOS)",
    command: "cargo run --release -p flife-studio -- presets/reference-small-world.toml --width 960 --height 540",
  },
  {
    comment: "The confluent world in the Studio, from its 10,954 founders to the 262,144 ceiling, drawn as its film draws it",
    command:
      "cargo run --release -p flife-studio -- presets/confluent-world.toml --color lineage-energy --look sphere --no-field",
  },
  {
    comment: "A kept run, a step past its newest durable tick, a control branch and a branch with an energy brush",
    command: [
      "cargo run --release -p flife-cli -- run presets/reference-small-world.toml --ticks 512 --run-dir my-run",
      "cargo run --release -p flife-cli -- step my-run --ticks 64",
      "cargo run --release -p flife-cli -- branch my-run control",
      "cargo run --release -p flife-cli -- branch my-run brushed --inject 640:64,64:256",
    ].join("\n"),
  },
  {
    comment: "Resume all three to tick 1,024 and compare their last records' digests: the control's is the parent's",
    command:
      "for run in my-run control brushed; do cargo run --release -q -p flife-cli -- resume $run --until 1024 | tail -1; done",
  },
  {
    comment: "List the 21 field-ecology-v2 mechanisms, which bundle turns each on, and what each adds to the brain",
    command: "cargo run --release -p flife-cli -- --list-features",
  },
  {
    comment: "Found a v2 world with one mechanism removed, or with every one off (switches are fixed at founding; resume refuses them)",
    command: [
      "cargo run --release -p flife-cli -- validate presets/supercolony-v2.toml",
      "cargo run --release -p flife-cli -- run presets/supercolony-v2.toml --ticks 2048 --disable vascular-field",
      "cargo run --release -p flife-cli -- run presets/morphogenesis-tissue-v2.toml --ticks 2048 --v1-compat",
    ].join("\n"),
  },
  {
    comment: "The supercolony preset: run to tick 2,048 (its digest is Stage-2's 3041ca43…), then draw its veins",
    command: [
      "cargo run --release -p flife-cli -- run presets/supercolony-v2.toml --ticks 2048 --run-dir colony",
      "cargo run --release -p flife-cli -- render --run-dir colony --ticks 3200 --every 4 --width 2160 --height 2160 --field-mapping vascular-conductance --out veins",
    ].join("\n"),
  },
  {
    comment: "Watch the tissue live in the Studio, coloured by polarity (key 9) or memory state (key 8)",
    command: "cargo run --release -p flife-studio -- presets/morphogenesis-tissue-v2.toml --look sphere --no-field",
  },
  {
    comment: "Run Version 3.1 hollow-membrane or 4×4 vortex-chamber worlds on Apple Metal, mixing any Option A / Option B switch",
    command: [
      "cargo run --release -p flife-cli -- v3 run presets/biosphere-v3.toml --backend metal --ticks 20000 --epoch-dir v3-out --render-every 5000",
      "cargo run --release -p flife-cli -- v3 run presets/chambers-v3.toml --backend metal --ab fluid=project --ab morph-sense=weber-fechner --ticks 20000",
    ].join("\n"),
  },
  {
    comment: "Render a Voronoi cellular still or fluid vorticity diagnostic map from any Version 3 .v3epoch snapshot",
    command: [
      "cargo run --release -p flife-cli -- v3 render-epoch v3-out/epoch_020000.v3epoch --out v3-wide.png --size 2048 --style cellular --aura 0.04",
      "cargo run --release -p flife-cli -- v3 render-epoch v3-out/epoch_020000.v3epoch --out v3-vort.png --size 1024 --style vorticity",
    ].join("\n"),
  },
  {
    comment: "Run Version 4 multicellular biophysics (cadherin adhesion, gap junctions, contact predation & clonal GRN) on Apple Metal or CPU, flipping any --ab switch",
    command: [
      "cargo run --release -p flife-cli -- v4 run presets/genesis-v4.toml --backend metal --ticks 50000 --out-ckpt gen_50k.ckpt",
      "cargo run --release -p flife-cli -- v4 render-epoch gen_50k.ckpt --out v4-expressed.png --size 2048 --zoom 14 --style multiscale",
      "cargo run --release -p flife-cli -- v4 render-epoch gen_50k.ckpt --out v4-genome.png --size 2048 --zoom 14 --style multiscale --color genome",
    ].join("\n"),
  },
  {
    comment: "Verify 3-way Gate G4 cross-backend parity on Version 4 (Reference CPU vs Apple Metal or Checkpoint v6 handoff to NVIDIA RTX 4090 CUDA)",
    command: [
      "cargo run --release -p flife-cli -- v4 init-ckpt presets/genesis-v4.toml --out genesis_t0.ckpt --seed 401",
      "cargo run --release -p flife-cli -- v4 parity cpu_end.ckpt metal_end.ckpt",
    ].join("\n"),
  },
  {
    comment: "Run Version 5 articulated biomorphs (cytoskeletal bonds, RFT swimming muscles, 3-octave vision & Pareto roles) on Apple Metal or CPU",
    command: [
      "cargo run --release -p flife-cli -- v5 run presets/pelagic-v5.toml --backend metal --ticks 100000 --out-ckpt pelagic_100k.fl5",
      "cargo run --release -p flife-cli -- v5 stats pelagic_100k.fl5",
      "cargo run --release -p flife-cli -- v5 render-epoch pelagic_100k.fl5 --out v5-role.png --size 2048 --zoom 22 --color role",
    ].join("\n"),
  },
  {
    comment: "Run paired Version 5 Brenner ablations (frozen neural weights, no bonds, or no far-field vision) from an identical seed",
    command: [
      "cargo run --release -p flife-cli -- v5 run presets/genesis-v5.toml --backend metal --model field-ecology-v5-fixed-controller --ticks 60000",
      "cargo run --release -p flife-cli -- v5 run presets/genesis-v5.toml --backend metal --ab bonds=off --ticks 60000",
      "cargo run --release -p flife-cli -- v5 run presets/genesis-v5.toml --backend metal --ab far_vision=off --ticks 60000",
    ].join("\n"),
  },
  {
    comment: "Run Version 6 Continuum Protoplasm (Power-Diagram Voronoi tissues, orthogonal M_for moats & cooperative biofilm ESS) on Apple Metal and score emergence",
    command: [
      "cargo run --release -p flife-cli -- v6 run presets/kimchi-moats-v6.toml --backend metal --ticks 200000 --out-ckpt chambers_200k.flv6",
      "cargo run --release -p flife-cli -- v6 score chambers_200k.flv6",
      "cargo run --release -p flife-cli -- v6 render-epoch chambers_200k.flv6 --out v6-voronoi.png --size 2160 --zoom 10.5 --style protoplasm",
    ].join("\n"),
  },
  {
    comment: "Launch Version 7 512² overdamped 3D cellular Particle-NCA live in Studio (GPU-native darkfield → 3D specular beveled-Voronoi as you zoom), run on Apple Metal, compete checkpoints in a Darwinian tournament, or export 4K stills",
    command: [
      "cargo run --release -p flife-studio -- presets/baffles-ecosystem-v7.toml",
      "cargo run --release -p flife-cli -- v7 run presets/baffles-ecosystem-v7.toml --backend metal --ticks 100000 --out-ckpt baffles_100k.flv7",
      "cargo run --release -p flife-cli -- v7 tournament baffles_t0.flv7 baffles_100k.flv7 --ticks 15000 --sample 20000",
      "cargo run --release -p flife-cli -- v7 render-epoch baffles_100k.flv7 --out v7-voronoi.png --size 2160 --center 505,315 --zoom 18 --style organic-voronoi",
    ].join("\n"),
  },
  {
    comment: "Grow the slow Version 8 world and draw it every 4,000 ticks (10 GB of memory), then the tissue world (20 GB), film the smaller world of drifting patches, or take heredity away from it",
    command: [
      "cargo run --release -p flife-cli -- v8 run presets/mosaic-uniform-v8.toml --backend metal --ticks 48000 --frame-every 4000 --width 1800 --height 1800 --pictures slow",
      "cargo run --release -p flife-cli -- v8 run presets/tissue-lamps-v8.toml --backend metal --ticks 3000 --width 1800 --height 1800 --pictures tissue",
      "cargo run --release -p flife-cli -- v8 run presets/bodies-patches-v8.toml --backend metal --ticks 6000 --frame-every 5 --video patches.mp4",
      `cargo run --release -p flife-cli -- v8 run presets/bodies-patches-v8.toml --backend metal --set 'model="field-ecology-v8-fresh-offspring"' --ticks 3000 --pictures no-heredity`,
    ].join("\n"),
  },
  {
    comment: "Render 4K at 60 fps (2160 × 2160 square or 3840 × 2160 widescreen) from a kept run, or export a Studio timeline in 4K Cinema mode",
    command: [
      "cargo run --release -p flife-cli -- render --run-dir my-run --ticks 2400 --every 4 --width 2160 --height 2160 --fps 60 --out frames --video world-4k60.mp4",
      "cargo run --release -p flife-studio -- presets/confluent-world.toml --export timeline.ndjson --out cinema-4k60 --export-size 4k --export-fps 60 --export-mp4",
    ].join("\n"),
  },
];

// The flife binary's subcommands (crates/flife-cli/src/main.rs; README "Planned command surface").
export const cliSurface = [
  { name: "--list-features", body: "Print all 21 field-ecology-v2 feature slugs, bundle defaults, INV-08 status and ABI impact" },
  { name: "validate", body: "Range-check a configuration (with optional V2 founding toggles) and report memory admission" },
  { name: "capabilities", body: "Run each controller route against the reference: what this machine can run" },
  { name: "run", body: "A headless run; with --run-dir, durable, journaled and checkpointed" },
  { name: "resume", body: "Continue a run directory from its newest checkpoint that restores (refuses V2 toggles, INV-14)" },
  { name: "step", body: "Advance a run past its newest durable tick, its journal replayed first (refuses V2 toggles, INV-14)" },
  { name: "branch", body: "Control and intervention branches from one checkpoint" },
  { name: "inspect", body: "A run's committed world at a checkpoint: every organism and cell, weights included" },
  { name: "experiment", body: "Seed ensembles, sweeps and ablations against a control, every run cataloged" },
  { name: "analyze", body: "Experiments' effects pooled by condition, refused unless comparable" },
  { name: "discover", body: "A pinned discovery: reference, selection, thumbnail, world export, local package" },
  { name: "transplant", body: "Graft a discovered package into a host world, as a new run that resumes" },
  { name: "render", body: "Frames and MP4 through FrankenManim (including 4K60 and V2 overlays), from a config or kept run" },
  { name: "v3", body: "Run, initialize Checkpoint v4, mix --ab Option A/B switches and render Voronoi cellular stills for field-ecology-v3 on CPU, Metal and CUDA" },
  { name: "v4", body: "Run, initialize Checkpoint v6, check 3-way Gate G4 parity, mix biophysical --ab switches and render multiscale Voronoi / genome / trophic stills for field-ecology-v4 on CPU, Apple Metal and Dual RTX 4090 CUDA" },
  { name: "v5", body: "Run, initialize Checkpoint v7 (FLV5CK07), inspect connected-body stats, run paired --ab ablations and render darkfield expressed / genome / Pareto-role stills and 4K60 films for field-ecology-v5 on Reference CPU and Apple Metal 3.0" },
  { name: "v6", body: "Run, initialize Checkpoint v8 (FLV6CK08), compute the deterministic kinship-gated 5-axis Darwinian emergence scorecard, mix --ab switches, and batch-render Power-Diagram weighted-Voronoi 4K60 films & stills for field-ecology-v6 on Reference CPU and Apple Metal 3.0" },
  { name: "v7", body: "Run, initialize Checkpoint v10 (FLV7FILE), score emergence, compete checkpoints in head-to-head Darwinian tournaments, mix --ab switches, and GPU-render darkfield / 3D specular beveled-Voronoi / Gate G5 raw 4K60 films & stills for field-ecology-v7 on Reference CPU and Apple Metal 3.0" },
  { name: "v8", body: "Grow a field-ecology-v8 world on the CPU reference or Metal, keeping its counts, pictures, film or checkpoint, or search random sets of constants around a preset's" },
];

export const inspiration =
  "Inspired by Fraser Price's Neural-Kimchi-4B. FrankenLife is an original rule set, not affiliated with it and claiming no numerical parity.";
