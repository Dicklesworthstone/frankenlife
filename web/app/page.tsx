import {
  ArrowDown,
  ArrowRight,
  Ban,
  CircleCheck,
  CircleDashed,
  CircleDot,
  Equal,
  EqualNot,
  ExternalLink,
  Map as MapIcon,
  ShieldCheck,
  Terminal,
} from "lucide-react";
import type { CSSProperties } from "react";

import { CopyCommand } from "@/components/copy-command";
import { BrainAnatomy } from "@/components/explain/brain";
import { BranchDiagram } from "@/components/explain/branches";
import { ControlsTrio } from "@/components/explain/controls-trio";
import { FixtureBench } from "@/components/explain/fixture-bench";
import { LifeCycle } from "@/components/explain/life-cycle";
import { Miniature } from "@/components/explain/miniature";
import { ScaleCalculator } from "@/components/explain/scale";
import { StudioKeys } from "@/components/explain/studio-keys";
import { TickPipeline } from "@/components/explain/tick-pipeline";
import { MechanismStory, SharedRules } from "@/components/explain/v2-atlas";
import { V2Explorer } from "@/components/explain/v2-explorer";
import { IndependentWeights } from "@/components/explain/weights";
import { ZoomLadder } from "@/components/explain/zoom-ladder";
import { FilmFacts } from "@/components/film-facts";
import { FilmRecords } from "@/components/film-records";
import { FilmReel } from "@/components/film-reel";
import { GreenTitle, MicroLabel, Reticle } from "@/components/franken";
import { Reveal } from "@/components/reveal";
import { RevealController } from "@/components/reveal-controller";
import { SEED_TONES, SeedStrips } from "@/components/seed-strip";
import { ChapterBlock, Section } from "@/components/section";
import { SiteHeader } from "@/components/site-header";
import { SkipOffscreen } from "@/components/skip-offscreen";
import { BundlePanels, Residuals, TakeOneAway } from "@/components/v2-sections";
import { V3ControlStrip, V3FlagshipPanels, V3HardwareAndResiduals, V3Switchboard } from "@/components/v3-sections";
import { V4CausalStrip, V4FlagshipPanels, V4HardwareAndResiduals, V4Switchboard } from "@/components/v4-sections";
import { V5CausalStrip, V5FlagshipPanels, V5HardwareAndResiduals, V5Switchboard } from "@/components/v5-sections";
import { V6CausalStrip, V6FlagshipPanels, V6HardwareAndResiduals, V6Switchboard } from "@/components/v6-sections";
import {
  V7CausalAndTournamentStrip,
  V7FlagshipPanels,
  V7HardwareAndResiduals,
  V7Switchboard,
} from "@/components/v7-sections";
import { V8ControlsStrip, V8Limits, V8Rules, V8Worlds } from "@/components/v8-sections";
import {
  branchObservation,
  type Chapter,
  chapters,
  cliSurface,
  commands,
  composes,
  gates,
  type GateState,
  heroStats,
  hypotheses,
  inheritance,
  inspiration,
  milestones,
  presets,
  priorWork,
  shortcuts,
  siteConfig,
  stack,
  type Verdict,
  worldModel,
} from "@/lib/content";
import { film } from "@/lib/media";
import { cn, grouped } from "@/lib/utils";

const { video } = film;

const gateStyle: Record<GateState, { label: string; className: string; Icon: typeof CircleCheck }> = {
  built: { label: "Built and tested", className: "text-green-300 border-green-500/30 bg-green-500/10", Icon: CircleCheck },
  partial: { label: "Partial", className: "text-amber-200 border-amber-400/30 bg-amber-400/10", Icon: CircleDot },
  open: { label: "Not yet", className: "text-slate-300 border-white/15 bg-white/5", Icon: CircleDashed },
};

const verdictStyle: Record<Verdict, string> = {
  met: "text-green-300 border-green-500/30 bg-green-500/10",
  narrow: "text-amber-200 border-amber-400/30 bg-amber-400/10",
  not: "text-rose-200 border-rose-400/30 bg-rose-400/10",
};

const gateById = new Map(gates.map((gate) => [gate.id, gate]));

/** A chapter by id; the page names only chapters lib/content.ts defines. */
function chapter(id: string): Chapter {
  const found = chapters.find((entry) => entry.id === id);
  if (!found) throw new Error(`no chapter ${id}`);
  return found;
}

/** A section's number within its chapter, "03.2", from the chapter's own list. */
function index(chapterId: string, sectionId: string): string {
  const owner = chapter(chapterId);
  const at = owner.sections.findIndex((section) => section.id === sectionId);
  if (at < 0) throw new Error(`chapter ${chapterId} has no section ${sectionId}`);
  return `${owner.number}.${at + 1}`;
}

const link = "text-green-300 underline decoration-green-300/30 underline-offset-4 transition-colors hover:decoration-green-300";

/** Run it yourself: the commands shown open; the rest fold away. */
const FIRST_COMMANDS = 4;

/** The hero's index of what the page shows, each a jump to it. */
const heroChips = [
  { label: "V8 pure-field tissues", href: "#ch-v8" },
  { label: "V7 3D cellular Particle-NCA", href: "#ch-v7" },
  { label: "V6 continuum protoplasm", href: "#ch-v6" },
  { label: "V5 neural biomorphs", href: "#ch-v5" },
  { label: "One brain per organism", href: "#brains" },
  { label: "One shared field", href: "#world" },
  { label: "Replay and branch", href: "#replay" },
  { label: "21 v2 switches", href: "#ch-v2" },
  { label: "V3 pure-field morphogenesis", href: "#ch-v3" },
  { label: "V4 multicellular biophysics", href: "#ch-v4" },
  { label: "Controls that remove a cause", href: "#controls" },
];

export default function Home() {
  return (
    <>
      <SiteHeader />
      <RevealController />
      <SkipOffscreen />
      <main id="main" className="relative isolate">
        <span id="top" aria-hidden="true" className="absolute top-0" />

        {/* Hero: the specimen first. On a phone the film is the first thing on screen; on a wide screen it
            fills the right of the first view, feathered into the dark, with the words on the left. */}
        <section data-hero aria-labelledby="hero-heading" className="relative isolate overflow-hidden">
          <div aria-hidden="true" className="field-light absolute inset-0 -z-10" />
          <div aria-hidden="true" className="lattice absolute inset-0 -z-10" />
          <div className="mx-auto grid max-w-[100rem] grid-cols-1 lg:min-h-[100svh] lg:grid-cols-[minmax(0,0.92fr)_minmax(0,1.08fr)] lg:items-center">
            <div
              className="rise-in relative order-1 pt-[4.25rem] [--rise-delay:80ms] lg:order-2 lg:pt-24 lg:pr-8 lg:pb-8 xl:pr-12"
              style={{ "--film-aspect": video.width / video.height } as CSSProperties}
            >
              <FilmReel
                feather
                idPrefix="hero"
                className="mx-auto w-full lg:max-w-[min(100%,calc((100svh-13.5rem)*var(--film-aspect)))]"
              />
            </div>
            <div className="rise-in relative z-10 order-2 px-5 pt-9 pb-14 sm:px-8 lg:order-1 lg:py-24 lg:pr-4 lg:pl-12 xl:pl-20">
              <p className="flex items-center gap-3">
                <span aria-hidden="true" className="sphere h-3 w-3 [--sphere:#4ade80]" />
                <span className="font-mono text-[11px] font-medium tracking-[0.22em] text-green-300/90 uppercase">
                  Artificial life · Rust · bit-exact
                </span>
              </p>
              <h1 id="hero-heading" className="display-1 mt-6 text-white">
                <GreenTitle lit text="Evolution, [bit for bit]." />
              </h1>
              <p className="lede mt-7 max-w-[36rem]">
                Every organism here has its own heritable neural network. They feed, move, split and die through one
                shared field, nothing is scripted or trained, and every replay reaches the same world bit for bit.
              </p>
              <ul className="mt-6 flex max-w-[36rem] flex-wrap gap-2 font-mono text-[11px] text-slate-300">
                {heroChips.map((chip) => (
                  <li key={chip.label}>
                    <a
                      href={chip.href}
                      className="inline-flex min-h-8 items-center gap-1.5 rounded-full border border-white/10 bg-black/30 px-3 transition-colors hover:border-green-400/50 hover:text-green-200"
                    >
                      <span aria-hidden="true" className="h-1.5 w-1.5 rounded-full bg-green-400" />
                      {chip.label}
                    </a>
                  </li>
                ))}
              </ul>
              <div className="mt-9 flex flex-wrap gap-3">
                <a
                  href="#zoom"
                  className="inline-flex min-h-12 items-center gap-2 rounded-2xl bg-green-500 px-5 text-[15px] font-extrabold text-black shadow-[0_0_40px_-10px_rgba(34,197,94,0.8)] transition-colors hover:bg-green-400"
                >
                  Zoom into one organism <ArrowDown className="h-4 w-4" aria-hidden="true" />
                </a>
                <a
                  href="#alive"
                  className="inline-flex min-h-12 items-center gap-2 rounded-2xl border border-white/15 bg-white/[0.02] px-5 text-[15px] font-bold text-white transition-colors hover:border-green-400/50 hover:text-green-300"
                >
                  Run a world yourself
                </a>
              </div>
              <p className="mt-6 text-sm text-slate-500">
                Open source on{" "}
                <a className={link} href={siteConfig.github}>
                  GitHub
                </a>
                .
              </p>
            </div>
          </div>
        </section>

        {/* The specification strip: four facts, each with its own qualification. */}
        <section aria-label="In four figures" className="relative border-y border-white/[0.06] bg-black/20">
          <dl className="mx-auto grid max-w-7xl grid-cols-2 lg:grid-cols-4">
            {heroStats.map((stat, at) => (
              <div
                key={stat.label}
                className={cn(
                  "min-w-0 border-white/[0.06] px-5 py-7 sm:px-7 lg:py-9",
                  at % 2 === 1 && "border-l",
                  at >= 2 && "border-t lg:border-t-0",
                  at === 2 && "lg:border-l",
                )}
              >
                <dt className="font-mono text-[10px] font-medium tracking-[0.18em] text-green-300/80 uppercase">{stat.label}</dt>
                <dd className="mt-2">
                  <span className="block text-[1.7rem] font-extrabold tracking-[-0.035em] text-white tabular-nums sm:text-[2.1rem]">
                    {stat.value}
                  </span>
                  <span className="mt-2 block text-[13px] leading-snug text-slate-400">{stat.note}</span>
                </dd>
              </div>
            ))}
          </dl>
        </section>

        {/* ─── 01 · The world ─────────────────────────────────────────── */}
        <ChapterBlock chapter={chapter("world")}>
          <section id="zoom" aria-label="From the world to one brain" className="relative mx-auto max-w-7xl px-4 py-14 sm:px-6 md:py-20">
            <ZoomLadder index={index("world", "zoom")} />
          </section>

          <Section
            id="what"
            index={index("world", "what")}
            layout="wide"
            eyebrow="One organism, one tick"
            title="A life in [nine] steps."
            kicker="Sense, decide, feed, move, emit, divide, die: one organism's turn, in the shared field."
          >
            <Reveal>
              <LifeCycle />
            </Reveal>
          </Section>

          <Section
            id="alive"
            index={index("world", "alive")}
            layout="wide"
            eyebrow="A toy world, live"
            title="Run a small world [yourself]."
            kicker="A toy world in your browser, about a thousand organisms under four of the rules. Select one, brush energy in, replay from the seed."
          >
            <Reveal>
              <Miniature />
            </Reveal>
          </Section>
        </ChapterBlock>

        {/* ─── 02 · Why it is different ───────────────────────────────── */}
        <ChapterBlock chapter={chapter("different")}>
          <Section
            id="different"
            index={index("different", "different")}
            eyebrow="Four shortcuts"
            title="Each one, [forbidden]."
            kicker="Each can make a gorgeous video of nothing evolving. The rules forbid all four; the tests enforce them."
          >
            <Reveal>
              <div className="panel overflow-hidden rounded-[1.75rem]">
                <div className="hidden grid-cols-[minmax(0,0.9fr)_minmax(0,1.1fr)] border-b border-white/[0.06] md:grid">
                  <p className="flex items-center gap-2 px-7 py-4">
                    <Ban className="h-3.5 w-3.5 text-rose-300/80" aria-hidden="true" />
                    <MicroLabel className="text-rose-300/80">The shortcut</MicroLabel>
                  </p>
                  <p className="flex items-center gap-2 border-l border-white/[0.06] px-7 py-4">
                    <ShieldCheck className="h-3.5 w-3.5 text-green-400" aria-hidden="true" />
                    <MicroLabel>FrankenLife&apos;s rule</MicroLabel>
                  </p>
                </div>
                <ol className="ruled">
                  {shortcuts.map((entry, at) => (
                    <li key={entry.shortcut} className="grid grid-cols-1 md:grid-cols-[minmax(0,0.9fr)_minmax(0,1.1fr)]">
                      <div className="px-6 pt-6 pb-3 sm:px-7 md:py-7">
                        <p className="font-mono text-[11px] text-rose-300/70 tabular-nums">
                          0{at + 1}
                          <span className="md:hidden"> · the shortcut</span>
                        </p>
                        <h4 className="mt-2 text-lg text-slate-200 line-through decoration-rose-400/70 decoration-2">
                          {entry.shortcut}
                        </h4>
                        <p className="mt-1.5 text-sm leading-relaxed text-slate-400">{entry.temptation}</p>
                      </div>
                      <div className="bg-green-500/[0.025] px-6 pt-3 pb-6 sm:px-7 md:border-l md:border-white/[0.06] md:py-7">
                        <p className="mb-2 flex items-center gap-2 md:hidden">
                          <ShieldCheck className="h-3.5 w-3.5 text-green-400" aria-hidden="true" />
                          <MicroLabel>The rule</MicroLabel>
                        </p>
                        <p className="text-[15px] leading-relaxed text-slate-200">{entry.rule}</p>
                        <p className="mt-3 flex flex-wrap gap-1.5">
                          {entry.refs.map((ref) => (
                            <span
                              key={ref}
                              className="rounded-md border border-white/10 bg-black/30 px-2 py-0.5 font-mono text-[11px] text-slate-400"
                            >
                              {ref}
                            </span>
                          ))}
                        </p>
                      </div>
                    </li>
                  ))}
                </ol>
              </div>
            </Reveal>

            {/* What the field already has, beside the four things FrankenLife puts together at once. */}
            <Reveal className="mt-5">
              <div className="panel relative rounded-[1.75rem] p-6 sm:p-8">
                <Reticle inset={9} size={12} />
                <MicroLabel>Four things at once</MicroLabel>
                <ol className="mt-5 grid grid-cols-1 gap-3 sm:grid-cols-2 xl:grid-cols-4">
                  {composes.map((entry, at) => (
                    <li key={entry.title} className="rounded-2xl border border-white/[0.08] bg-black/25 p-4">
                      <span className="flex h-7 w-7 items-center justify-center rounded-lg border border-green-500/30 bg-green-500/10 font-mono text-xs font-bold text-green-300">
                        {at + 1}
                      </span>
                      <p className="mt-3 text-[15px] leading-snug font-bold text-white">{entry.title}</p>
                      <p className="mt-1.5 text-[13px] leading-snug text-slate-400">{entry.body}</p>
                    </li>
                  ))}
                </ol>
                {/* What each shows is set out in words: a hover title never reached a phone or the keyboard. */}
                <div className="mt-5 border-t border-white/[0.06] pt-4">
                  <p className="text-xs text-slate-500">Related work</p>
                  <ul className="mt-2 grid grid-cols-1 gap-x-6 gap-y-1.5 text-xs leading-snug text-slate-400 md:grid-cols-2">
                    {priorWork.map((entry) => (
                      <li key={entry.name}>
                        <span className="font-mono text-[11px] text-slate-200">{entry.name}</span> {entry.shows}.
                      </li>
                    ))}
                  </ul>
                </div>
              </div>
            </Reveal>
          </Section>

          <Section
            id="controls"
            index={index("different", "controls")}
            layout="wide"
            eyebrow="The model and its controls"
            title="Remove a cause, lose the [structure]."
            kicker="Without the networks' emission the tissue becomes a haze; without inheritance the world dwindles to scatter."
          >
            <Reveal>
              <ControlsTrio />
            </Reveal>
          </Section>

          <Section
            id="film"
            index={index("different", "film")}
            layout="wide"
            eyebrow="Provenance"
            title="What you are [watching]."
            kicker="Every frame is flife's, from the committed world at its tick: v1/v2 replays reach the same digest bit for bit on any machine, V3.1, V4, V5, V6 & V7 pass Gate G4 parity across Reference CPU and GPU backends, and V8's CPU and Metal engines agree bit for bit on the small worlds its tests run."
          >
            <Reveal>
              <FilmFacts />
            </Reveal>
            <Reveal className="mt-5">
              <FilmRecords />
              <a href="/recording.html" className="mt-5 inline-block text-green-300 underline underline-offset-4">
                Open a local Cinema recording
              </a>
              <a href="/trajectories.html" className="mt-5 block text-green-300 underline underline-offset-4">
                Explore experiment recovery across seeds
              </a>
            </Reveal>
          </Section>
        </ChapterBlock>

        {/* ─── 03 · How it works ──────────────────────────────────────── */}
        <ChapterBlock chapter={chapter("machinery")}>
          <Section
            id="brains"
            index={index("machinery", "brains")}
            layout="wide"
            eyebrow="Independent controllers"
            title="Every organism, its [own] brain."
            kicker="Each organism runs its own dense network on what it senses. No two share a parameter, nothing is trained by gradient, and the weights change only when a child inherits a mutated copy."
          >
            <div className="space-y-5">
              <Reveal>
                <BrainAnatomy />
              </Reveal>
              <Reveal>
                <IndependentWeights />
              </Reveal>
            </div>
          </Section>

          <Section
            id="world"
            index={index("machinery", "world")}
            eyebrow="FieldEcologyV1"
            title="The model, [explicitly]."
            kicker="An original, explicit rule set: a periodic field of energy and chemistry, and organisms that can only touch each other through it."
          >
            <Reveal>
              <dl className="panel grid grid-cols-1 overflow-hidden rounded-[1.75rem] sm:grid-cols-2">
                {worldModel.map((part, at) => (
                  <div
                    key={part.name}
                    className={cn(
                      "border-white/[0.06] p-6 sm:p-7",
                      at > 0 && "border-t",
                      at === 1 && "sm:border-t-0",
                      at % 2 === 1 && "sm:border-l",
                    )}
                  >
                    <dt className="font-mono text-xs font-medium tracking-[0.18em] text-[color:var(--chapter)] uppercase">
                      {part.name}
                    </dt>
                    <dd className="mt-2.5 text-[15px] leading-relaxed text-slate-300">{part.body}</dd>
                  </div>
                ))}
              </dl>
            </Reveal>
            <Reveal className="mt-5">
              <div className="panel panel-strong relative rounded-[1.75rem] p-6 sm:p-8">
                <Reticle inset={9} size={12} />
                <MicroLabel>The ledger</MicroLabel>
                {/* Focusable, so a keyboard can scroll it sideways on a phone (axe: scrollable-region-focusable). */}
                <p tabIndex={0} className="mt-5 overflow-x-auto font-mono text-[15px] whitespace-nowrap text-green-100 sm:text-lg">
                  𝓔ₙ₊₁ − 𝓔ₙ = injection − removal − dissipation + numerical residual
                </p>
                <p className="mt-4 text-sm leading-relaxed text-slate-400">
                  𝓔 is the energy in every organism plus the energy in every cell. Emission, absorption and a
                  child&apos;s endowment only move it. No correction may add energy to make the equation balance.
                </p>
              </div>
            </Reveal>
          </Section>

          <Section
            id="rules"
            index={index("machinery", "rules")}
            layout="wide"
            eyebrow="Appendix C, playable"
            title="Check it [by hand]."
            kicker="Each rule has a plausible-looking wrong version, and the plan pins each one with a known answer small enough to compute by hand. Change the numbers and the page recomputes the rule beside its wrong twin."
          >
            <Reveal>
              <FixtureBench />
            </Reveal>
          </Section>

          <Section
            id="tick"
            index={index("machinery", "tick")}
            layout="wide"
            eyebrow="Ten phases"
            title="One [tick]."
            kicker="Each tick is prepared as a candidate against the committed world and published whole, or not at all. Cancel it part way and nothing has changed."
          >
            <Reveal>
              <TickPipeline />
            </Reveal>
          </Section>
        </ChapterBlock>

        {/* ─── 04 · Version 2 ─────────────────────────────────────────── */}
        <ChapterBlock chapter={chapter("v2")}>
          <Section
            id="bundles"
            index={index("v2", "bundles")}
            layout="wide"
            eyebrow="field-ecology-v2 · two presets"
            title="Two new [worlds]."
            kicker="One model, 21 switches set at founding, two presets: a tissue whose bodies touch, and a supercolony where nothing touches. All off, v2 is v1 bit for bit."
          >
            <BundlePanels />
          </Section>

          <Section
            id="tissue"
            index={index("v2", "tissue")}
            layout="wide"
            eyebrow="Bundle A · seven of its own"
            title="How a tissue [forms]."
            kicker="The tissue's seven own mechanisms in six steps, each with its rule on the preset's numbers and what changed without it."
          >
            <Reveal>
              <MechanismStory story="tissue" />
            </Reveal>
          </Section>

          <Section
            id="supercolony"
            index={index("v2", "supercolony")}
            layout="wide"
            eyebrow="Bundle B · nothing touches"
            title="Held together by the [field]."
            kicker="Its organisms are points that never push or pull, so whatever holds a colony together passes through the field."
          >
            <Reveal>
              <MechanismStory story="supercolony" />
            </Reveal>
          </Section>

          <Section
            id="shared"
            index={index("v2", "shared")}
            layout="wide"
            eyebrow="Both presets, or neither"
            title="The other [switches]."
            kicker="On in both worlds: what a body costs to keep, what it may spend, and where its deposits land."
          >
            <Reveal>
              <SharedRules />
            </Reveal>
          </Section>

          <Section
            id="ablations"
            index={index("v2", "ablations")}
            layout="wide"
            eyebrow="Stage-2 · 104 runs"
            title="Take one [away]."
            kicker={
              <>
                13 conditions × 4 seeds (2 held out) × 2 presets, 2,048 ticks each.{" "}
                <a className={link} href={siteConfig.v2Report}>
                  Every run
                </a>
                .
              </>
            }
          >
            <Reveal>
              <TakeOneAway />
            </Reveal>
          </Section>

          <Section
            id="configure"
            index={index("v2", "configure")}
            layout="wide"
            eyebrow="Founding-time switches"
            title="Compose your [own]."
            kicker="Pick switches: see what each adds to every network's inputs and outputs, and the command that founds the world."
          >
            <Reveal>
              <V2Explorer />
            </Reveal>
          </Section>

          <Section
            id="unshown"
            index={index("v2", "unshown")}
            layout="wide"
            eyebrow="Residuals"
            title="What is not [shown] yet."
            kicker="What went against the hypotheses, and what has not been run, from the report's own list."
          >
            <Reveal>
              <Residuals />
            </Reveal>
          </Section>
        </ChapterBlock>

        {/* ─── 05 · Version 3 ─────────────────────────────────────────── */}
        <ChapterBlock chapter={chapter("v3")}>
          <Section
            id="v3-worlds"
            index={index("v3", "v3-worlds")}
            layout="wide"
            eyebrow="field-ecology-v3 · V3.1 · 512² × 100,000 ticks"
            title="Two [pure-field] flagships."
            kicker={
              <>
                Zero pairwise contact forces (INV-08): 122,000–128,460 independent F16 skip-recurrent brains evolving on
                a 21-plane field of energy, 4-octave morphogens and viscous fluid. Toggle wide (1×) vs macro (4×) on
                either world.{" "}
                <a className={link} href={siteConfig.v3Report}>
                  Full V3.1 report
                </a>
                .
              </>
            }
          >
            <V3FlagshipPanels />
          </Section>

          <Section
            id="v3-physics"
            index={index("v3", "v3-physics")}
            layout="wide"
            eyebrow="Modular Option A vs Option B"
            title="Six physical [switches]."
            kicker="Every V3.1 morphogenesis mechanism obeys INV-01–INV-15 strictly and flips independently at founding time via --ab KEY=VALUE. Pick A or B on each axis to compose a reproducible run."
          >
            <Reveal>
              <V3Switchboard />
            </Reveal>
          </Section>

          <Section
            id="v3-controls"
            index={index("v3", "v3-controls")}
            layout="wide"
            eyebrow="Gate G9 & V3.1 A/B · 60,000 ticks"
            title="Remove one [mechanism]."
            kicker="Identical 256² world, seed 2026, 28,000 founders: removing neural heredity causes total extinction (0 alive); removing neural control, Weber-Fechner sensing or clonal fidelity visibly collapses structure and biomass."
          >
            <Reveal>
              <V3ControlStrip />
            </Reveal>
          </Section>

          <Section
            id="v3-hardware"
            index={index("v3", "v3-hardware")}
            layout="wide"
            eyebrow="Apple Metal & RTX 4090 CUDA · Honest residuals"
            title="Measured speed, and what is [not] done."
            kicker="Gate G4 cross-backend parity holds across Reference CPU, Apple M5 Ultra Metal and NVIDIA RTX 4090 CUDA — alongside a plain list of the morphological and scale gaps still remaining."
          >
            <Reveal>
              <V3HardwareAndResiduals />
            </Reveal>
          </Section>
        </ChapterBlock>

        {/* ─── 06 · Version 4 ─────────────────────────────────────────── */}
        <ChapterBlock chapter={chapter("v4")}>
          <Section
            id="v4-worlds"
            index={index("v4", "v4-worlds")}
            layout="wide"
            eyebrow="field-ecology-v4 · 100k ticks · 395k live cells · obligate multicellularity"
            title="Solid living [tissues], gap junctions and predation."
            kicker={
              <>
                100% emergent multicellular biophysics—zero scripted body plans, zero hardcoded rings or organs, exact
                INV-01–INV-07 energy &amp; Newton&apos;s-3rd-law momentum conservation (explicitly lifting pure-field
                INV-08 per plan §5.4 for short-range cadherin contact): selective homotypic/heterotypic adhesion,
                tight-junction osmotic sealing, Ruelle-stable incompressibility, Kelvin-Voigt viscoelasticity,
                conservative gap-junction ATP &amp; bioelectric conduction, contact phagocytosis + armor, and clonal
                epigenetic differentiation (<code>c_eff = norm(c_base + α·E_reg·h)</code>).{" "}
                <a className={link} href={siteConfig.v4Report}>
                  Full Version 4 report
                </a>
                .
              </>
            }
          >
            <V4FlagshipPanels />
          </Section>

          <Section
            id="v4-physics"
            index={index("v4", "v4-physics")}
            layout="wide"
            eyebrow="Modular biophysical switchboard · --ab KEY=VALUE"
            title="Seven physical [laws], switchable at founding."
            kicker="Every V4 biophysical law sits on a founding --ab switchboard so any morphological, vascular, trophic or evolutionary claim can be causally ablated from the exact same tick-0 Checkpoint v6 SHA-256 digest."
          >
            <Reveal>
              <V4Switchboard />
            </Reveal>
          </Section>

          <Section
            id="v4-controls"
            index={index("v4", "v4-controls")}
            layout="wide"
            eyebrow="Matched-seed ablations (50k) & 3-seed Gate G9 ensemble"
            title="Prove every [mechanism] by removing it."
            kicker="Identical tick-0 SHA-256: removing cadherin adhesion or genome heredity causes 100% extinction (0 alive); removing gap junctions turns swimming tissues into stagnant 3.6× slower biofilms; freezing neural weights collapses biomass 2.7×, motility 4.0×, predation 17× and clonal differentiation 10× across 3/3 held-out seeds."
          >
            <Reveal>
              <V4CausalStrip />
            </Reveal>
          </Section>

          <Section
            id="v4-hardware"
            index={index("v4", "v4-hardware")}
            layout="wide"
            eyebrow="Gate G4 parity · M5 Ultra Metal vs RTX 4090 CUDA · Honest residuals"
            title="Measured V4 throughput, and what [still] remains."
            kicker="Reference CPU (F64), Apple M5 Ultra Metal (379 tps @ 113k cells, 271 tps @ 395k cells) and NVIDIA RTX 4090 CUDA (451 tps @ 113k cells) agree to 5–55 ppb Metal↔CUDA relative energy with zero compute-sanitizer errors and 5.0e-11 CPU-resume INV-03 closure."
          >
            <Reveal>
              <V4HardwareAndResiduals />
            </Reveal>
          </Section>
        </ChapterBlock>

        {/* ─── 07 · Version 5 ─────────────────────────────────────────── */}
        <ChapterBlock chapter={chapter("v5")}>
          <Section
            id="v5-worlds"
            index={index("v5", "v5-worlds")}
            layout="wide"
            eyebrow="field-ecology-v5 · 100k ticks · zero unbonded glue · RFT swimming biomorphs"
            title="Articulated [biomorphs], clonal organs and darkfield swarms."
            kicker="Six targeted biophysical fixes over V4: zero unbonded glue, finite-valence (0–4) persistent cytoskeletal bonds with exact Lagrangian bending stiffness, smooth Cox slender-body resistive-force-theory swimming muscles, a 3-octave far-field vision pyramid (L0/L1/L2), high-fidelity somatic vs germline mutation, and Michod Pareto role specialization with strict INV-05 single-spend conservation."
          >
            <V5FlagshipPanels />
          </Section>

          <Section
            id="v5-physics"
            index={index("v5", "v5-physics")}
            layout="wide"
            eyebrow="Modular biophysical switchboard · --ab KEY=VALUE"
            title="Six structural [fixes], switchable at founding."
            kicker="Every V5 structural law flips cleanly via --ab KEY=VALUE from the exact same seed so each emergent capability—articulated skeletons, RFT undulation, far-field navigation, clonal fidelity and Pareto organs—is independently testable."
          >
            <Reveal>
              <V5Switchboard />
            </Reveal>
          </Section>

          <Section
            id="v5-controls"
            index={index("v5", "v5-controls")}
            layout="wide"
            eyebrow="Paired Brenner causal ablations · 60,000 ticks · seed 50501"
            title="Remove neural [evolution], bonds or vision."
            kicker="Four matched runs from identical seed 50501 (0 refused births): freezing neural weights collapses cohesive COM swimming 4.2× and organ differentiation 52%; removing cytoskeletal bonds drops living biomass 40% into solitary dust; blinding far-field L1/L2 vision cuts swimming speed 42% and organ differentiation 44%."
          >
            <Reveal>
              <V5CausalStrip />
            </Reveal>
          </Section>

          <Section
            id="v5-hardware"
            index={index("v5", "v5-hardware")}
            layout="wide"
            eyebrow="Apple M5 Ultra Metal 3.0 · Gate G4 parity · Honest residuals"
            title="420–685 ticks/s on Metal, and what [remains]."
            kicker="Hardware Metal 3.0 atomic_float + simd_sum reductions run 100,000-tick 768×768 evolutions (~108k–133k independent brains) in under 4 minutes while passing Gate G4 CPU↔Metal parity across open, pelagic and chamber layouts—alongside a plain list of open scientific items."
          >
            <Reveal>
              <V5HardwareAndResiduals />
            </Reveal>
          </Section>
        </ChapterBlock>

        {/* ─── 08 · Version 6 ─────────────────────────────────────────── */}
        <ChapterBlock chapter={chapter("v6")}>
          <Section
            id="v6-worlds"
            index={index("v6", "v6-worlds")}
            layout="wide"
            eyebrow="field-ecology-v6 · 200k–240k ticks · Power-Diagram Voronoi · invasion-proof ESS"
            title="Deformable [protoplasm], black moats and 391 generations."
            kicker="Six architectural breakthroughs over V5: exact Power-Diagram weighted-Voronoi deformable cellular rendering (zero ball-and-stick lines), cancellation-free orthogonal M_for exclusion moats, invasion-proof cooperative biofilm multicellularity (97.4%–99.6% somatic births past 240,000 ticks), linear Kleiber size polymorphism (up to 3.07×), semi-implicit Kelvin-Voigt shear viscosity, and a 12-plane coupled 2D viscous fluid medium."
          >
            <V6FlagshipPanels />
          </Section>

          <Section
            id="v6-physics"
            index={index("v6", "v6-physics")}
            layout="wide"
            eyebrow="Modular continuum switchboard · --ab KEY=VALUE"
            title="Six continuum [laws], switchable at founding."
            kicker="Every V6 physical law sits behind a founding --ab switch so moats, dual-layer Steinberg adhesion, Kleiber boulder sizing, shear viscosity, armored predation and 2D fluid coupling can be ablated cleanly on Metal or Reference CPU."
          >
            <Reveal>
              <V6Switchboard />
            </Reveal>
          </Section>

          <Section
            id="v6-controls"
            index={index("v6", "v6-controls")}
            layout="wide"
            eyebrow="Paired 240,000-tick Darwinian proof · identical t=0 SHA-256"
            title="Remove heredity or brain [evolution], watch life collapse."
            kicker="From the exact same tick-0 Checkpoint v8 digest: removing genetic heredity (fresh-offspring) collapses organisms into static random-color confetti foam (kinship 0.113, 7.1× slower drift); freezing neural weights (fixed-controller) cuts living biomass 9.2×–54.2× and energy capture 23.6×–110×."
          >
            <Reveal>
              <V6CausalStrip />
            </Reveal>
          </Section>

          <Section
            id="v6-hardware"
            index={index("v6", "v6-hardware")}
            layout="wide"
            eyebrow="Apple M5 Ultra Metal 3.0 · exact Gate G4 parity · Honest residuals"
            title="Exact CPU=Metal population parity, and what [still] remains."
            kicker="100% GPU-resident Metal 3.0 kernels evolve 200,000–240,000 ticks in 11–16 minutes while matching the F64 Reference CPU to exact population counts across all three layouts (465=465, 452=452, 444=444; tot_rel 9.8e-6–1.4e-5)—alongside an unvarnished list of open scientific items."
          >
            <Reveal>
              <V6HardwareAndResiduals />
            </Reveal>
          </Section>
        </ChapterBlock>

        {/* ─── 09 · Version 7 ─────────────────────────────────────────── */}
        <ChapterBlock chapter={chapter("v7")}>
          <Section
            id="v7-worlds"
            index={index("v7", "v7-worlds")}
            layout="wide"
            eyebrow="field-ecology-v7 · 512² cell-resolution · 100k ticks · 88k–113k independent brains"
            title="Overdamped [3D cellular] Particle-NCA, rebuilt from first principles."
            kicker={
              <>
                Completely rebuilt after our first prototype failed visual review: cell-resolution 512×512 two-scale
                morphogens, analytical SDF granite arches, true overdamped Stokes-flow equilibrium (zero spring boiling),
                cadherin receptor saturation + nematic membrane tension, clonal somatic mitosis from cell #1, junctional-sealing
                thermodynamics, cyclic Rock-Paper-Scissors predation on S³, independent 32 → 16 → 16 SO(2)-equivariant
                F16 brains (820 heritable params/cell), and directional-lit 3D specular beveled-Voronoi cellular microscopy.{" "}
                <a className={link} href={siteConfig.v7Report}>
                  Full Version 7 rebuild report
                </a>
                .
              </>
            }
          >
            <V7FlagshipPanels />
          </Section>

          <Section
            id="v7-physics"
            index={index("v7", "v7-physics")}
            layout="wide"
            eyebrow="Modular overdamped-tissue switchboard · --ab KEY=VALUE"
            title="Six cellular [laws], switchable at founding."
            kicker="Every V7 biophysical law flips cleanly via --ab KEY=VALUE at founding time (refused on sealed Checkpoint v10 resume per INV-14) on Apple Metal 3.0 or the F64 Reference CPU oracle."
          >
            <Reveal>
              <V7Switchboard />
            </Reveal>
          </Section>

          <Section
            id="v7-controls"
            index={index("v7", "v7-controls")}
            layout="wide"
            eyebrow="Paired 100,000-tick causal controls & 20k-vs-20k Darwinian tournaments"
            title="Prove neural [evolution] in open arena combat."
            kicker="From identical 512² seed 77001: removing genetic heredity (fresh-offspring) drives total extinction (0 alive, 0 automatic reseeding); freezing only the 800 neural weights (while leaving g_i & K_i free for 202 gens) collapses tissues into slow 88.6% solid blobs (6.5% vs 41.1% thin membrane, +0.051 vs +0.212 chemotaxis) that lose 0.0% vs 100.0% (0 vs 101,535) head-to-head to Full V7."
          >
            <Reveal>
              <V7CausalAndTournamentStrip />
            </Reveal>
          </Section>

          <Section
            id="v7-hardware"
            index={index("v7", "v7-hardware")}
            layout="wide"
            eyebrow="Apple M5 Ultra Metal 3.0 · Gate G4 across 4 layouts · INV-03 singularity proof"
            title="89–213 tps live at 512² cell resolution, and what [remains]."
            kicker="100% GPU-resident Metal 3.0 kernels plus GPU-native 4K60 3D Voronoi rendering pass Gate G4 CPU↔Metal exact parity across open, benthic, chambers and baffles plus a 120-cell/bin INV-03 singularity regression—alongside an honest list of remaining open items."
          >
            <Reveal>
              <V7HardwareAndResiduals />
            </Reveal>
          </Section>
        </ChapterBlock>

        {/* ─── 10 · Version 8 ─────────────────────────────────────────── */}
        <ChapterBlock chapter={chapter("v8")}>
          <Section
            id="v8-worlds"
            index={index("v8", "v8-worlds")}
            layout="wide"
            eyebrow="field-ecology-v8 · 32 kinds of energy · no contact forces"
            title="Bodies that join into [tissues]."
            kicker={
              <>
                Up to two million organisms on 1,024 × 1,024 cells, each with its own diet, pushes and network. Nothing
                in the rules mentions a body, a wall or a vein. A colour shows which kinds of energy an organism gives
                back, not its family.{" "}
                <a className={link} href={siteConfig.v8Report}>
                  Version 8 in the README
                </a>
                .
              </>
            }
          >
            <V8Worlds />
          </Section>

          <Section
            id="v8-rules"
            index={index("v8", "v8-rules")}
            layout="wide"
            eyebrow="How it works"
            title="Five [rules], and none names a neighbour."
            kicker="An organism reads the field where it stands, eats from it, is pushed along its gradients and writes back into it."
          >
            <Reveal>
              <V8Rules />
            </Reveal>
          </Section>

          <Section
            id="v8-controls"
            index={index("v8", "v8-controls")}
            layout="wide"
            eyebrow="Controls"
            title="Take a cause [away]."
            kicker="Without heredity only dust is left. Without the push there are small lumps at most, and no walls, veins or holes."
          >
            <Reveal>
              <V8ControlsStrip />
            </Reveal>
          </Section>

          <Section
            id="v8-limits"
            index={index("v8", "v8-limits")}
            layout="wide"
            eyebrow="Limits"
            title="What it does [not] show."
            kicker="How the settings were chosen, what the lamps do, and what these worlds still lack."
          >
            <Reveal>
              <V8Limits />
            </Reveal>
          </Section>
        </ChapterBlock>

        {/* ─── 11 · What it can show ──────────────────────────────────── */}
        <ChapterBlock chapter={chapter("evidence")}>
          <Section
            id="replay"
            index={index("evidence", "replay")}
            layout="wide"
            eyebrow="Checkpoints · resume · branches"
            title="Rewind and [branch]."
            kicker="Kill a run and resume it: same world. Branch it: the control matches the parent exactly, so any difference is the intervention's."
          >
            <div className="space-y-5">
              <Reveal>
                <BranchDiagram />
              </Reveal>
              <Reveal>
                <div className="panel panel-strong relative rounded-[1.75rem] p-6 sm:p-8">
                  <Reticle inset={9} size={12} />
                  <div className="flex flex-wrap items-center justify-between gap-3">
                    <MicroLabel>We ran it</MicroLabel>
                    <span className="rounded-full border border-green-500/30 bg-green-500/10 px-2.5 py-0.5 font-mono text-[10px] font-medium tracking-[0.12em] text-green-300 uppercase">
                      Observed · {branchObservation.date}
                    </span>
                  </div>
                  <p className="mt-4 max-w-4xl text-[15px] leading-relaxed text-slate-300">
                    Branched at tick {grouped(branchObservation.from)}, one branch brushed ({branchObservation.brush}),
                    all three run to tick {grouped(branchObservation.tick)}:
                  </p>
                  <ul className="mt-5 space-y-2">
                    {branchObservation.digests.map((entry) => (
                      <li
                        key={entry.name}
                        className={cn(
                          "grid grid-cols-1 items-center gap-x-4 gap-y-1 rounded-xl border px-4 py-3 sm:grid-cols-[10rem_minmax(0,1fr)_auto]",
                          entry.same ? "border-green-500/15 bg-green-500/[0.04]" : "border-rose-400/20 bg-rose-500/[0.05]",
                        )}
                      >
                        <span className="text-sm font-semibold text-white">{entry.name}</span>
                        <code className="min-w-0 font-mono text-xs break-all text-slate-300">{entry.digest}</code>
                        <span
                          className={cn(
                            "inline-flex items-center gap-1.5 justify-self-start text-xs font-bold sm:justify-self-end",
                            entry.same ? "text-green-300" : "text-rose-300",
                          )}
                        >
                          {entry.same ? (
                            <Equal className="h-3.5 w-3.5" aria-hidden="true" />
                          ) : (
                            <EqualNot className="h-3.5 w-3.5" aria-hidden="true" />
                          )}
                          {entry.same ? "the parent's world" : "a different world"}
                        </span>
                      </li>
                    ))}
                  </ul>
                  <p className="mt-4 text-xs leading-relaxed text-slate-500">
                    SHA-256 world digests; {branchObservation.host}, flife {branchObservation.binary}….{" "}
                    <a className={link} href="#try">
                      The commands
                    </a>
                    .
                  </p>
                </div>
              </Reveal>
            </div>
          </Section>

          <Section
            id="science"
            index={index("evidence", "science")}
            layout="wide"
            eyebrow="FL-048 · declared before running"
            title="What the experiments [found]."
            kicker={
              <>
                Rules written before the runs, held-out seeds kept apart, failures kept. One strong result, two
                unsupported.{" "}
                <a className={link} href={siteConfig.fl048}>
                  The record
                </a>
                .
              </>
            }
          >
            <Reveal>
              <div className="panel panel-strong relative overflow-hidden rounded-[1.75rem] p-6 sm:p-9">
                <Reticle inset={9} size={12} />
                <div className="grid grid-cols-1 gap-8 lg:grid-cols-12 lg:gap-12">
                  <div className="lg:col-span-5">
                    <MicroLabel>The inheritance control · the strongest result</MicroLabel>
                    <h4 className="mt-4 text-2xl font-extrabold tracking-[-0.03em] text-white sm:text-[2rem] sm:leading-[1.1]">
                      {inheritance.title}
                    </h4>
                    <p className="mt-4 text-[15px] leading-relaxed text-slate-300">{inheritance.body}</p>
                    <p className="mt-5 inline-flex rounded-full border border-green-500/30 bg-green-500/10 px-3 py-1 font-mono text-[11px] font-medium text-green-300">
                      8 of 8 discovery seeds · 8 of 8 held out
                    </p>
                  </div>
                  <div className="lg:col-span-7">
                    {/* slop-ok(S12-three-cards): the record states three figures for this control; the grid follows the data. */}
                    <dl className="grid grid-cols-1 gap-3 sm:grid-cols-3">
                      {inheritance.figures.map((figure) => (
                        <div key={figure.label} className="flex flex-col rounded-2xl border border-white/[0.08] bg-black/30 p-5">
                          {/* Label first for a screen reader (a group is dt then dd); the figure first on screen. */}
                          <dt className="order-2 mt-2 text-sm text-slate-300">{figure.label}</dt>
                          <dd className="order-1 font-mono text-3xl font-medium tracking-[-0.03em] text-green-200 tabular-nums">
                            {figure.value}
                          </dd>
                          <dd className="order-3 mt-1 text-xs leading-snug text-slate-500">{figure.note}</dd>
                        </div>
                      ))}
                    </dl>
                    <SeedStrips className="mt-6" strips={inheritance.strips} />
                    <p className="mt-5 text-xs leading-relaxed text-slate-500">Against the control, paired by seed: {inheritance.scope}</p>
                  </div>
                </div>
              </div>
            </Reveal>
            <Reveal className="mt-5">
              <ol className="panel ruled overflow-hidden rounded-[1.75rem]">
                {hypotheses.map((hypothesis) => (
                  <li key={hypothesis.id} className="grid grid-cols-1 gap-x-10 gap-y-3 p-6 sm:p-7 lg:grid-cols-12">
                    <div className="lg:col-span-5">
                      <div className="flex flex-wrap items-center gap-3">
                        <span className="font-mono text-sm font-medium text-[color:var(--chapter)]">{hypothesis.id}</span>
                        <span
                          className={cn(
                            "rounded-full border px-2.5 py-0.5 font-mono text-[10px] font-medium tracking-[0.1em] uppercase",
                            verdictStyle[hypothesis.verdict],
                          )}
                        >
                          {hypothesis.label}
                        </span>
                      </div>
                      <h4 className="mt-2.5 text-lg text-white">{hypothesis.name}</h4>
                    </div>
                    <div className="lg:col-span-7">
                      <p className="text-sm leading-relaxed text-slate-400">{hypothesis.result}</p>
                      <SeedStrips className="mt-4" strips={hypothesis.strips} />
                    </div>
                  </li>
                ))}
              </ol>
            </Reveal>
            <p className="mt-4 flex flex-wrap items-center gap-x-5 gap-y-2 text-xs text-slate-500">
              <span>Each dot is one seed on which the measure went the stated way.</span>
              <span className="inline-flex items-center gap-1.5">
                <span className={cn("h-2 w-2 rounded-full", SEED_TONES.both)} /> most seeds of both splits
              </span>
              <span className="inline-flex items-center gap-1.5">
                <span className={cn("h-2 w-2 rounded-full", SEED_TONES.mixed)} /> the splits disagree or split evenly
              </span>
              <span className="inline-flex items-center gap-1.5">
                <span className={cn("h-2 w-2 rounded-full", SEED_TONES.neither)} /> most seeds of neither
              </span>
            </p>
          </Section>

          <Section
            id="scale"
            index={index("evidence", "scale")}
            layout="wide"
            eyebrow="Why the scale is hard"
            title="Four billion [independent] parameters."
            kicker="No two organisms share weights, so each sweep of the brains streams the whole bank from memory. At 400,000 organisms, bandwidth runs out before arithmetic."
          >
            <Reveal>
              <ScaleCalculator />
            </Reveal>
          </Section>

          <Section
            id="status"
            index={index("evidence", "status")}
            eyebrow="Gates G0–G10"
            title="Honest [status]."
            kicker={
              <>
                Foundations built and tested; export built but not yet qualified; full scale and endurance not yet.
                400,000 organisms at 30 ticks a second is a target.{" "}
                <a className={link} href={siteConfig.readme}>
                  The README
                </a>
                .
              </>
            }
          >
            <Reveal>
              <div className="panel rounded-[1.75rem] p-6 sm:p-8">
                <div className="flex items-center gap-2">
                  <MapIcon className="h-4 w-4 text-green-400" aria-hidden="true" />
                  <MicroLabel>Milestones: evidence gates, not dates</MicroLabel>
                </div>
                <ol className="mt-6 space-y-3">
                  {milestones.map((milestone) => (
                    <li
                      key={milestone.id}
                      className="grid grid-cols-[2.5rem_minmax(0,1fr)] items-start gap-x-3 gap-y-1.5 sm:grid-cols-[2.5rem_minmax(0,1fr)_auto]"
                    >
                      <span className="font-mono text-sm font-medium text-[color:var(--chapter)]">{milestone.id}</span>
                      <span className="min-w-0 text-sm">
                        <span className="font-bold text-white">{milestone.name}.</span>{" "}
                        <span className="text-slate-400">{milestone.deliverable}.</span>
                      </span>
                      <span className="col-start-2 flex flex-wrap gap-1 sm:col-start-3">
                        {milestone.gates.length === 0 ? (
                          <span className="rounded-md border border-white/10 px-1.5 py-0.5 font-mono text-[10px] text-slate-500">
                            per extension
                          </span>
                        ) : (
                          milestone.gates.map((id) => {
                            const gate = gateById.get(id);
                            const style = gate ? gateStyle[gate.state] : gateStyle.open;
                            return (
                              <span
                                key={id}
                                title={gate ? `${gate.name}: ${style.label}` : undefined}
                                className={cn("rounded-md border px-1.5 py-0.5 font-mono text-[10px] font-bold", style.className)}
                              >
                                {id}
                              </span>
                            );
                          })
                        )}
                      </span>
                    </li>
                  ))}
                </ol>
              </div>
            </Reveal>
            {/* Every gate as a tile, coloured by its state: the page's status at a glance. */}
            <Reveal className="mt-5">
              <ul className="grid grid-cols-1 gap-3 sm:grid-cols-2 lg:grid-cols-3 xl:grid-cols-4">
                {gates.map((gate) => {
                  const style = gateStyle[gate.state];
                  return (
                    <li key={gate.id} className={cn("flex flex-col rounded-2xl border p-4", style.className)}>
                      <div className="flex items-center justify-between gap-2">
                        <span className="font-mono text-sm font-bold">{gate.id}</span>
                        <span className="inline-flex items-center gap-1 font-mono text-[9.5px] tracking-[0.1em] uppercase">
                          <style.Icon className="h-3 w-3" aria-hidden="true" /> {style.label}
                        </span>
                      </div>
                      <h4 className="mt-2 text-[15px] leading-snug font-bold text-white">{gate.name}</h4>
                      <p className="mt-1 text-[12.5px] leading-snug text-slate-400">{gate.detail}</p>
                    </li>
                  );
                })}
              </ul>
            </Reveal>
          </Section>
        </ChapterBlock>

        {/* ─── 12 · Use it ────────────────────────────────────────────── */}
        <ChapterBlock chapter={chapter("lab")}>
          <Section
            id="worlds"
            index={index("lab", "worlds")}
            layout="wide"
            eyebrow="Presets"
            title="Thirty-five [worlds] to open."
            kicker="Three operating profiles, five showcase worlds, two v2 presets, five V3.1 pure-field presets, four Version 4 presets, three Version 5 biomorph presets, three Version 6 Continuum Protoplasm presets, three Version 7 Overdamped Particle-NCA presets and seven Version 8 pure-field presets, each a file in presets/ that opens live in flife-studio."
          >
            <ul className="grid grid-cols-1 gap-4 md:grid-cols-2 xl:grid-cols-4">
              {presets.map((preset, at) => (
                <li key={preset.file}>
                  <Reveal className="panel lift flex h-full flex-col rounded-[1.5rem] p-5" delay={(at % 4) * 0.05}>
                    <code className="font-mono text-[13px] font-bold text-white">{preset.file}</code>
                    <span
                      className={cn(
                        "mt-2 self-start rounded-full border px-2 py-0.5 font-mono text-[10px] font-medium tracking-[0.08em] uppercase",
                        preset.kind === "profile"
                          ? "border-green-500/30 bg-green-500/10 text-green-300"
                          : preset.kind === "v2"
                            ? "border-cyan-400/30 bg-cyan-400/10 text-cyan-200"
                            : preset.kind === "v3"
                              ? "border-fuchsia-400/30 bg-fuchsia-400/10 text-fuchsia-200"
                              : preset.kind === "v4"
                                ? "border-emerald-400/40 bg-emerald-400/15 text-emerald-200"
                                : preset.kind === "v5"
                                  ? "border-lime-400/50 bg-lime-400/15 text-lime-200"
                                  : preset.kind === "v6"
                                    ? "border-violet-400/50 bg-violet-400/15 text-violet-200"
                                    : preset.kind === "v7"
                                      ? "border-cyan-400/60 bg-cyan-400/15 text-cyan-200"
                                      : preset.kind === "v8"
                                        ? "border-orange-400/60 bg-orange-400/15 text-orange-200"
                                        : "border-amber-400/30 bg-amber-400/10 text-amber-200",
                      )}
                    >
                      {preset.chosen}
                    </span>
                    <p className="mt-3 font-mono text-[11px] text-slate-500">{preset.model}</p>
                    <PopulationBar founders={preset.founders} ceiling={preset.ceiling} />
                    <p className="mt-2 font-mono text-[11px] text-slate-400 tabular-nums">
                      {preset.grid}² field · {preset.torus}-unit torus ·{" "}
                      <span className="whitespace-nowrap">Δt {preset.dt} s</span>
                    </p>
                    <p className="mt-3 text-sm leading-relaxed text-slate-400">{preset.body}</p>
                    {preset.variant ? (
                      <p className="mt-3 border-t border-white/[0.06] pt-3 text-sm leading-relaxed text-slate-400">
                        <code className="font-mono text-[12.5px] whitespace-nowrap text-slate-200">{preset.variant.file}</code>{" "}
                        is {preset.variant.body}
                      </p>
                    ) : null}
                  </Reveal>
                </li>
              ))}
            </ul>
          </Section>

          <Section
            id="studio"
            index={index("lab", "studio")}
            layout="wide"
            eyebrow="Studio and laboratory"
            title="The Studio and the [command line]."
            kicker="Run, pause, step, zoom, inspect, brush and record in the Studio; headless runs, branches and experiments on the command line."
          >
            <div className="space-y-5">
              <Reveal>
                <StudioKeys />
              </Reveal>
              <Reveal>
                <div className="panel rounded-[1.75rem] p-6 sm:p-8">
                  <div className="flex items-center gap-2">
                    <Terminal className="h-4 w-4 text-green-400" aria-hidden="true" />
                    <MicroLabel>The flife command line</MicroLabel>
                  </div>
                  {/* slop-ok(S12-three-cards): a ruled list of every subcommand that wraps to three columns, not three cards. */}
                  <dl className="mt-6 grid grid-cols-1 gap-x-10 gap-y-3.5 md:grid-cols-2 xl:grid-cols-3">
                    {cliSurface.map((entry) => (
                      <div key={entry.name} className="flex gap-3 border-t border-white/[0.05] pt-3.5">
                        <dt className="w-28 shrink-0 font-mono text-sm text-green-300">{entry.name}</dt>
                        <dd className="text-sm leading-snug text-slate-400">{entry.body}</dd>
                      </div>
                    ))}
                  </dl>
                  <p className="mt-6 text-xs leading-relaxed text-slate-500">
                    Every command prints versioned NDJSON with typed errors.
                  </p>
                </div>
              </Reveal>
            </div>
          </Section>

          <Section
            id="stack"
            index={index("lab", "stack")}
            eyebrow="The FrankenSuite"
            title="Built on the [Franken] stack."
            kicker="FrankenLife builds on these five projects, and some of its work lands upstream in them."
          >
            <Reveal>
              <ul className="panel ruled overflow-hidden rounded-[1.75rem]">
                {stack.map((part) => (
                  <li key={part.name}>
                    <a
                      href={part.href}
                      className="group focus-inset grid grid-cols-[minmax(0,1fr)_auto] items-start gap-x-4 gap-y-1 p-5 transition-colors hover:bg-green-500/[0.04] sm:grid-cols-[13rem_minmax(0,1fr)_auto] sm:p-6"
                    >
                      <span className="text-base font-extrabold text-white group-hover:text-green-200">{part.name}</span>
                      <ExternalLink className="h-4 w-4 text-slate-500 group-hover:text-green-300 sm:order-last" aria-hidden="true" />
                      <span className="col-span-2 text-sm leading-relaxed text-slate-400 sm:col-span-1">{part.role}</span>
                    </a>
                  </li>
                ))}
              </ul>
            </Reveal>
          </Section>

          <Section
            id="try"
            index={index("lab", "try")}
            eyebrow="Laboratory mode"
            title="Run it [yourself]."
            kicker="What your machine can run, the 4,096-organism reference world, its frames, and the Studio."
          >
            <div className="space-y-3">
              {commands.slice(0, FIRST_COMMANDS).map((entry) => (
                <Reveal key={entry.command}>
                  <CopyCommand comment={entry.comment} command={entry.command} />
                </Reveal>
              ))}
            </div>
            <details className="group mt-3 rounded-2xl border border-white/[0.08] bg-black/20">
              <summary className="flex min-h-12 cursor-pointer list-none items-center gap-2 px-5 text-sm font-semibold text-slate-300 hover:text-white [&::-webkit-details-marker]:hidden">
                <Terminal className="h-4 w-4 text-green-400" aria-hidden="true" />
                {commands.length - FIRST_COMMANDS} more: branches, v2 worlds, V3.1, V4, V5, V6, V7 &amp; V8 runs, 4K films
                <span aria-hidden="true" className="ml-auto font-mono text-xs text-slate-500 group-open:rotate-45">
                  +
                </span>
              </summary>
              <div className="space-y-3 px-3 pb-3">
                {commands.slice(FIRST_COMMANDS).map((entry) => (
                  <CopyCommand key={entry.command} comment={entry.comment} command={entry.command} />
                ))}
              </div>
            </details>
          </Section>
        </ChapterBlock>
      </main>

      <footer data-outside className="dock-clearance relative isolate overflow-hidden border-t border-white/[0.06]">
        <div aria-hidden="true" className="field-light absolute inset-0 -z-10" />
        <div className="mx-auto max-w-7xl px-4 pt-24 pb-14 sm:px-6 md:pt-32">
          <div className="grid grid-cols-1 gap-12 lg:grid-cols-12">
            <div className="lg:col-span-7">
              <p className="display-2 font-extrabold text-white">
                <GreenTitle text="The code is [open]." />
              </p>
              <p className="mt-6 max-w-2xl text-sm leading-relaxed text-slate-400">
                <span className="font-semibold text-slate-300">Inspiration, not a port.</span> {inspiration}
              </p>
              <a
                href={siteConfig.github}
                className="mt-8 inline-flex min-h-12 items-center gap-2 rounded-2xl bg-green-500 px-5 text-[15px] font-extrabold text-black transition-colors hover:bg-green-400"
              >
                Open the repository <ArrowRight className="h-4 w-4" aria-hidden="true" />
              </a>
            </div>
            <nav aria-label="Project" className="lg:col-span-5">
              <ul className="grid grid-cols-1 gap-2.5 text-sm min-[420px]:grid-cols-2">
                <FooterLink href={siteConfig.github} label="Repository" />
                <FooterLink href={siteConfig.plan} label="The design plan" />
                <FooterLink href={siteConfig.fl048} label="Experiment record" />
                <FooterLink href={siteConfig.showcase} label="The showcase search" />
                <FooterLink href={siteConfig.agents} label="Rules for agents" />
                <FooterLink href={siteConfig.license} label="License (MIT + rider)" />
              </ul>
            </nav>
          </div>
          <p className="mt-16 flex flex-wrap items-center gap-x-6 gap-y-2 border-t border-white/[0.06] pt-6 font-mono text-[11px] text-slate-500">
            <span>{siteConfig.name}</span>
            <span>Every figure names its source</span>
          </p>
        </div>
      </footer>
    </>
  );
}

/** Founders and population ceiling on one logarithmic axis, 1,000 to 4,000,000. */
function PopulationBar({ founders, ceiling }: { founders: number; ceiling: number }) {
  const at = (n: number) => `${(Math.log10(n / 1_000) / Math.log10(4_000)) * 100}%`;
  return (
    <div className="mt-4">
      <div
        className="relative h-2 rounded-full bg-white/[0.05]"
        role="img"
        aria-label={`${grouped(founders)} founders, a ceiling of ${grouped(ceiling)}`}
      >
        <span
          aria-hidden="true"
          className="absolute inset-y-0 rounded-full bg-gradient-to-r from-green-500/70 to-cyan-400/50"
          style={{ left: at(founders), width: `calc(${at(ceiling)} - ${at(founders)})` }}
        />
        <span
          aria-hidden="true"
          className="absolute top-1/2 h-3 w-3 -translate-x-1/2 -translate-y-1/2 rounded-full border-2 border-[#020a02] bg-green-300"
          style={{ left: at(founders) }}
        />
        <span aria-hidden="true" className="absolute top-1/2 h-3 w-[2px] -translate-y-1/2 bg-cyan-200" style={{ left: at(ceiling) }} />
      </div>
      <div className="mt-1.5 flex justify-between font-mono text-[10px] text-slate-500 tabular-nums">
        <span>
          <span className="text-green-300">{grouped(founders)}</span> founders
        </span>
        <span>
          ceiling <span className="text-cyan-200">{grouped(ceiling)}</span>
        </span>
      </div>
    </div>
  );
}

function FooterLink({ href, label }: { href: string; label: string }) {
  return (
    <li>
      <a
        href={href}
        className="flex min-h-12 items-center justify-between gap-2 rounded-xl border border-white/[0.08] bg-white/[0.015] px-4 text-slate-300 transition-colors hover:border-green-400/40 hover:text-green-300"
      >
        {label} <ExternalLink className="h-3.5 w-3.5" aria-hidden="true" />
      </a>
    </li>
  );
}
