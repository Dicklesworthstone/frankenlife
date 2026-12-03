"use client";

// The Version 7 (`field-ecology-v7` — "Excitable Neural Particle-Tissue") chapter's interactive panels:
// - Flagship 120k-tick showcase:
//     Panel 1: Stone Baffles & Organic Voronoi Microscopy (3.0× reef / 26× bioelectric / genome / trophic / velocity / 1× full)
//     Panel 2: Open Ocean, Sunlight Garden & Gate G5 Raw Fields (3.0× ocean / 26× magma / 3.0× canopy / 26× rosettes / raw energy / raw scent)
// - Interactive 6-axis biophysical switchboard composing real `flife v7 run --ab ...` commands.
// - Paired 120,000-tick causal proof (`field-ecology-v7` vs `fixed-controller` vs `fresh-offspring`),
//   longitudinal head-to-head Darwinian tournament matrix (`flife v7 tournament`), and the 0 → 120k emergence climb.
// - Measured Apple M5 Ultra Metal 3.0 throughput (including 400k stress scale), Gate G4 parity across all 4 layouts,
//   the INV-03 120-cell bin-overflow singularity proof, and honest scientific residuals.

import { useState } from "react";

import { CopyCommand } from "@/components/copy-command";
import { Reticle } from "@/components/franken";
import { Reveal } from "@/components/reveal";
import { WatchFilm } from "@/components/watch-film";
import {
  type V7ControlRow,
  filmNotes,
  v7Controls,
  v7Hardware,
  v7Mechanisms,
  v7Residuals,
  v7Tournaments,
  v7Trajectory,
} from "@/lib/content";
import { type V3Still, v7Stills } from "@/lib/media";
import { cn, grouped } from "@/lib/utils";

const v7ById = (id: string): V3Still => {
  const found = v7Stills.stills.find((still) => still.id === id);
  if (!found) throw new Error(`lib/v7-stills.json has no still ${id}`);
  return found;
};

/** Interactive V7 flagship darkfield + organic Voronoi + Gate G5 raw field panels. */
export function V7FlagshipPanels() {
  const [leftView, setLeftView] = useState<
    "macro" | "bio" | "genome" | "trophic" | "vel" | "wide"
  >("macro");
  const [rightView, setRightView] = useState<
    "ocean-macro" | "ocean-micro" | "sun-macro" | "sun-micro" | "raw-energy" | "raw-scent"
  >("ocean-macro");

  const leftStill = v7ById(
    leftView === "macro"
      ? "v7-baffles-macro"
      : leftView === "bio"
        ? "v7-baffles-micro-bio"
        : leftView === "genome"
          ? "v7-baffles-micro-genome"
          : leftView === "trophic"
            ? "v7-baffles-micro-trophic"
            : leftView === "vel"
              ? "v7-baffles-micro-vel"
              : "v7-baffles-wide",
  );
  const rightStill = v7ById(
    rightView === "ocean-macro"
      ? "v7-kimchi-macro"
      : rightView === "ocean-micro"
        ? "v7-kimchi-micro"
        : rightView === "sun-macro"
          ? "v7-sunlight-macro"
          : rightView === "sun-micro"
            ? "v7-sunlight-micro"
            : rightView === "raw-energy"
              ? "v7-raw-energy"
              : "v7-raw-scent",
  );

  return (
    <div className="grid grid-cols-1 gap-5 lg:grid-cols-2">
      {/* Panel 1: Stone Baffles & Organic Voronoi Microscopy */}
      <Reveal delay={0}>
        <article className="panel relative flex h-full flex-col overflow-hidden rounded-[1.75rem]">
          <div className="relative aspect-square overflow-hidden bg-black">
            <a
              href={leftStill.src}
              className="focus-inset block h-full w-full"
              aria-label={`${leftStill.label}, ${grouped(leftStill.live)} alive: open the ${leftStill.width} × ${leftStill.height} still`}
            >
              {/* eslint-disable-next-line @next/next/no-img-element -- static export; manifest verifies SHA-256 */}
              <img
                src={leftStill.src}
                width={leftStill.width}
                height={leftStill.height}
                loading="lazy"
                decoding="async"
                alt={`${leftStill.label}: ${leftStill.caption}`}
                className="h-full w-full object-cover"
              />
            </a>
            <Reticle inset={10} size={14} />
            <span className="pointer-events-none absolute top-3 left-3 rounded-full border border-white/10 bg-black/75 px-2.5 py-1 font-mono text-[10px] font-bold tracking-[0.12em] text-cyan-200 uppercase backdrop-blur-md">
              512² · 100k · 273 gens · 100% vs t=0
            </span>
            <div
              role="group"
              aria-label="V7 Stone Baffles and 3D Cellular Voronoi view"
              className="absolute right-3 bottom-3 left-3 flex flex-wrap justify-end gap-1 rounded-xl border border-white/15 bg-black/80 p-1 backdrop-blur-md sm:top-3 sm:bottom-auto sm:left-auto"
            >
              {(
                [
                  ["macro", "Reef 3×"],
                  ["bio", "3D Cells 18×"],
                  ["genome", "Genome"],
                  ["trophic", "Trophic"],
                  ["vel", "Velocity"],
                  ["wide", "Full 1×"],
                ] as const
              ).map(([mode, text]) => (
                <button
                  key={mode}
                  type="button"
                  aria-pressed={leftView === mode}
                  onClick={() => setLeftView(mode)}
                  className={cn(
                    "min-h-8 rounded-lg px-2 font-mono text-[10px] font-bold transition-colors focus-visible:ring-2 focus-visible:ring-cyan-400 focus-visible:outline-none",
                    leftView === mode
                      ? mode === "bio"
                        ? "bg-cyan-400 text-black"
                        : mode === "genome"
                          ? "bg-fuchsia-400 text-black"
                          : mode === "trophic"
                            ? "bg-emerald-400 text-black"
                            : mode === "vel"
                              ? "bg-amber-400 text-black"
                              : "bg-sky-300 text-black"
                      : "text-slate-300 hover:text-white",
                  )}
                >
                  {text}
                </button>
              ))}
            </div>
            <span className="pointer-events-none absolute bottom-14 left-3 rounded-full border border-white/10 bg-black/75 px-2.5 py-1 font-mono text-[10px] tracking-[0.12em] text-cyan-200 uppercase backdrop-blur-md sm:bottom-3">
              tick {grouped(leftStill.tick)} · {grouped(leftStill.live)} alive · {leftStill.zoom}×
            </span>
          </div>
          <div className="flex flex-1 flex-col p-6 sm:p-7">
            <div className="flex flex-wrap items-baseline justify-between gap-2">
              <h3 className="text-2xl font-extrabold tracking-tight text-white">Stone Baffles &amp; 3D Cellular Voronoi</h3>
              <code className="text-[11px] text-cyan-300/90">presets/baffles-ecosystem-v7.toml</code>
            </div>
            <p className="mt-3 text-[15px] leading-relaxed text-slate-300">
              Over 100,000 ticks (273 mean / 320 max generations, 8.59M births, 0 refused), 88,178 independent
              SO(2)-equivariant Particle-NCA brains colonize smooth analytical SDF granite arches into turquoise-mint
              labyrinthine brain-coral reefs (up to 6,054 cells) hunted by crimson segmented predators alongside
              magenta and gold colonies (H = 0.999 clade balance, 558 lumens, 50.7% dark ocean). Toggle{" "}
              <strong>3D Cells 18×</strong>, <strong>Genome</strong>, <strong>Trophic</strong> and{" "}
              <strong>Velocity</strong> on the exact same microscope frame.
            </p>
            <p className="mt-2 text-[13px] leading-relaxed text-slate-400">{leftStill.caption}</p>
            <ul className="mt-4 flex flex-wrap gap-1.5">
              {[
                "32 → 16 → 16 F16 + 4×4 K_i + g_i (820 params)",
                "Overdamped Stokes flow + cadherin saturation",
                "Directional-lit 3D specular beveled Voronoi",
                "100% t0→100k · 60.9% 50k→100k wins",
              ].map((fact) => (
                <li
                  key={fact}
                  className="rounded-full border border-white/10 bg-white/[0.03] px-2.5 py-1 text-[12px] text-slate-300"
                >
                  {fact}
                </li>
              ))}
            </ul>
            <dl className="mt-5 grid grid-cols-3 gap-3 border-t border-white/[0.06] pt-5">
              <div className="min-w-0">
                <dt className="text-[11px] leading-tight text-slate-500">Evolution</dt>
                <dd className="mt-1 text-2xl font-extrabold tracking-tight text-white tabular-nums">273 gens</dd>
                <dd className="mt-0.5 text-[11px] text-slate-500">max 320 · 8.59M births</dd>
              </div>
              <div className="min-w-0">
                <dt className="text-[11px] leading-tight text-slate-500">Tournaments</dt>
                <dd className="mt-1 text-2xl font-extrabold tracking-tight text-white tabular-nums">100% · 61%</dd>
                <dd className="mt-0.5 text-[11px] text-slate-500">t0→100k · 50k→100k</dd>
              </div>
              <div className="min-w-0">
                <dt className="text-[11px] leading-tight text-slate-500">Laminar flow</dt>
                <dd className="mt-1 text-2xl font-extrabold tracking-tight text-white tabular-nums">0.894</dd>
                <dd className="mt-0.5 text-[11px] text-slate-500">vel coh · H = 0.999</dd>
              </div>
            </dl>
            <div className="mt-auto flex flex-wrap items-center gap-x-4 gap-y-2 pt-6">
              <WatchFilm id="v7-baffles" label={`Watch ${filmNotes["v7-baffles"]?.tab ?? "V7 · Baffles"} (4K60)`} />
              <WatchFilm id="v7-neural-kimchi" label={`Watch ${filmNotes["v7-neural-kimchi"]?.tab ?? "V7 · Ocean"} (4K60)`} />
            </div>
          </div>
        </article>
      </Reveal>

      {/* Panel 2: Open Ocean, Sunlight Garden & Gate G5 Raw Fields */}
      <Reveal delay={0.08}>
        <article className="panel relative flex h-full flex-col overflow-hidden rounded-[1.75rem]">
          <div className="relative aspect-square overflow-hidden bg-black">
            <a
              href={rightStill.src}
              className="focus-inset block h-full w-full"
              aria-label={`${rightStill.label}, ${grouped(rightStill.live)} alive: open the ${rightStill.width} × ${rightStill.height} still`}
            >
              {/* eslint-disable-next-line @next/next/no-img-element -- static export; manifest verifies SHA-256 */}
              <img
                src={rightStill.src}
                width={rightStill.width}
                height={rightStill.height}
                loading="lazy"
                decoding="async"
                alt={`${rightStill.label}: ${rightStill.caption}`}
                className="h-full w-full object-cover"
              />
            </a>
            <Reticle inset={10} size={14} />
            <span className="pointer-events-none absolute top-3 left-3 rounded-full border border-white/10 bg-black/75 px-2.5 py-1 font-mono text-[10px] font-bold tracking-[0.12em] text-cyan-200 uppercase backdrop-blur-md">
              512² · 88k – 113k live brains · 100k ticks
            </span>
            <div
              role="group"
              aria-label="V7 Open Ocean, Sunlight Garden and Gate G5 Raw Field views"
              className="absolute right-3 bottom-3 left-3 flex flex-wrap justify-end gap-1 rounded-xl border border-white/15 bg-black/80 p-1 backdrop-blur-md sm:top-3 sm:bottom-auto sm:left-auto"
            >
              {(
                [
                  ["ocean-macro", "Ocean 3×"],
                  ["ocean-micro", "Labyrinth 18×"],
                  ["sun-macro", "Canopy 3×"],
                  ["sun-micro", "Worms 18×"],
                  ["raw-energy", "Raw Energy"],
                  ["raw-scent", "Raw Scent"],
                ] as const
              ).map(([mode, text]) => (
                <button
                  key={mode}
                  type="button"
                  aria-pressed={rightView === mode}
                  onClick={() => setRightView(mode)}
                  className={cn(
                    "min-h-8 rounded-lg px-2 font-mono text-[10px] font-bold transition-colors focus-visible:ring-2 focus-visible:ring-cyan-400 focus-visible:outline-none",
                    rightView === mode
                      ? mode.startsWith("raw")
                        ? "bg-amber-400 text-black"
                        : mode.startsWith("ocean")
                          ? "bg-fuchsia-400 text-black"
                          : "bg-cyan-400 text-black"
                      : "text-slate-300 hover:text-white",
                  )}
                >
                  {text}
                </button>
              ))}
            </div>
            <span className="pointer-events-none absolute bottom-14 left-3 rounded-full border border-white/10 bg-black/75 px-2.5 py-1 font-mono text-[10px] tracking-[0.12em] text-cyan-200 uppercase backdrop-blur-md sm:bottom-3">
              tick {grouped(rightStill.tick)} · {grouped(rightStill.live)} alive · {rightStill.zoom}×
            </span>
          </div>
          <div className="flex flex-1 flex-col p-6 sm:p-7">
            <div className="flex flex-wrap items-baseline justify-between gap-2">
              <h3 className="text-2xl font-extrabold tracking-tight text-white">Open Ocean, Sunlight &amp; Raw Fields</h3>
              <code className="text-[11px] text-cyan-300/90">neural-kimchi-v7 · sunlight-garden-v7</code>
            </div>
            <p className="mt-3 text-[15px] leading-relaxed text-slate-300">
              In the open 512² cell-resolution ocean, 104,277 independent brains evolve 312 mean / 405 max generations
              into 41.1% thin coral membranes and 16,323-cell multi-colored labyrinths (food alignment +0.212, mean
              speed 1.69 wu/s, M = 78.8, A = 89.0), crushing t=0 founders 100%, frozen brains 100%, and t=50k ancestors
              90.6%. Under Beer-Lambert sunlight and gravity, 113,392 cells evolve 485 mean generations into cyan/violet
              canopy reefs and segmented swimming worms over 63.3% dark abyss. Switch to Gate G5 <strong>Raw Energy</strong>{" "}
              or <strong>Raw Scent</strong> to inspect the conserved 512² field directly.
            </p>
            <p className="mt-2 text-[13px] leading-relaxed text-slate-400">{rightStill.caption}</p>
            <ul className="mt-4 flex flex-wrap gap-1.5">
              {[
                "Two-scale 512² morphogens (1.0 wu/cell)",
                "41.1% thin membranes · 13.9% lumens",
                "485-gen canopy reefs & segmented worms",
                "Gate G5 raw energy & scent inspectable",
              ].map((fact) => (
                <li
                  key={fact}
                  className="rounded-full border border-white/10 bg-white/[0.03] px-2.5 py-1 text-[12px] text-slate-300"
                >
                  {fact}
                </li>
              ))}
            </ul>
            <dl className="mt-5 grid grid-cols-3 gap-3 border-t border-white/[0.06] pt-5">
              <div className="min-w-0">
                <dt className="text-[11px] leading-tight text-slate-500">Ocean vs frozen</dt>
                <dd className="mt-1 text-2xl font-extrabold tracking-tight text-white tabular-nums">100.0%</dd>
                <dd className="mt-0.5 text-[11px] text-slate-500">101.5k vs 0 head-to-head</dd>
              </div>
              <div className="min-w-0">
                <dt className="text-[11px] leading-tight text-slate-500">Ocean 50k→100k</dt>
                <dd className="mt-1 text-2xl font-extrabold tracking-tight text-white tabular-nums">90.6%</dd>
                <dd className="mt-0.5 text-[11px] text-slate-500">102.5k vs 10.8k climb</dd>
              </div>
              <div className="min-w-0">
                <dt className="text-[11px] leading-tight text-slate-500">Metal speed</dt>
                <dd className="mt-1 text-2xl font-extrabold tracking-tight text-white tabular-nums">89–213 tps</dd>
                <dd className="mt-0.5 text-[11px] text-slate-500">512² cell-res · M5 Ultra</dd>
              </div>
            </dl>
            <div className="mt-auto flex flex-wrap items-center gap-x-4 gap-y-2 pt-6">
              <WatchFilm
                id="v7-sunlight-garden"
                label={`Watch ${filmNotes["v7-sunlight-garden"]?.tab ?? "V7 · Sunlight"} (4K60)`}
              />
              <p className="min-w-0 flex-1 basis-52 text-[12px] leading-snug text-slate-500">
                25 s @ 60 fps (3 ticks/frame): opens on 2.8×–3.0× 3D Voronoi macro before diving to 12×–18× cellular microscopy and pulling back to 1.0× darkfield.
              </p>
            </div>
          </div>
        </article>
      </Reveal>
    </div>
  );
}

/** Interactive Option A vs Option B switchboard for V7's 6 core excitable-tissue laws. */
export function V7Switchboard() {
  const [choice, setChoice] = useState<Record<string, "A" | "B">>(() =>
    Object.fromEntries(v7Mechanisms.map((m) => [m.id, "A"])),
  );

  const abFlags = v7Mechanisms
    .map((m) => `--ab ${m.key}=${(choice[m.id] ?? "A") === "A" ? m.optionA.value : m.optionB.value}`)
    .join(" ");
  const cmd = `cargo run --release -p flife-cli -- v7 run presets/baffles-ecosystem-v7.toml --backend metal --ticks 100000 ${abFlags}`;

  return (
    <div className="space-y-5">
      <div className="grid grid-cols-1 gap-4 md:grid-cols-2 xl:grid-cols-3">
        {v7Mechanisms.map((mech) => {
          const picked = choice[mech.id] ?? "A";
          const active = picked === "A" ? mech.optionA : mech.optionB;
          return (
            <div key={mech.id} className="panel flex h-full flex-col rounded-[1.5rem] p-5">
              <div className="flex items-baseline justify-between gap-2">
                <h3 className="text-base font-extrabold text-white">{mech.name}</h3>
                <code className="font-mono text-[11px] text-cyan-300/90">--ab {mech.key}</code>
              </div>
              <div
                role="group"
                aria-label={`${mech.name} Option A or B`}
                className="mt-3 grid grid-cols-2 gap-1 rounded-xl border border-white/10 bg-black/40 p-1"
              >
                {(
                  [
                    ["A", `A · ${mech.optionA.label}`],
                    ["B", `B · ${mech.optionB.label}`],
                  ] as const
                ).map(([opt, label]) => (
                  <button
                    key={opt}
                    type="button"
                    aria-pressed={picked === opt}
                    onClick={() => setChoice((prev) => ({ ...prev, [mech.id]: opt }))}
                    className={cn(
                      "min-h-10 rounded-lg px-2 py-1.5 text-left text-[11.5px] leading-tight font-bold transition-colors focus-visible:ring-2 focus-visible:ring-cyan-400 focus-visible:outline-none",
                      picked === opt
                        ? opt === "A"
                          ? "bg-cyan-400 text-black"
                          : "bg-fuchsia-400 text-black"
                        : "text-slate-300 hover:bg-white/5 hover:text-white",
                    )}
                  >
                    {label}
                  </button>
                ))}
              </div>
              <p className="mt-3 text-[13.5px] leading-relaxed text-slate-200">{active.summary}</p>
            </div>
          );
        })}
      </div>
      <CopyCommand
        comment="Composed from your V7 picks above (runs on --backend metal at 89–213 tps at 512² cell resolution or --backend cpu F64 reference oracle)"
        command={cmd}
      />
    </div>
  );
}

const V7_BAR: Record<V7ControlRow["kind"], string> = {
  treatment: "bg-cyan-400",
  fixed: "bg-amber-400/85",
  fresh: "bg-rose-400/80",
};

/** Paired 120k-tick causal controls, longitudinal head-to-head Darwinian tournament matrix & emergence climb. */
export function V7CausalAndTournamentStrip() {
  return (
    <div className="space-y-6">
      <div className="grid grid-cols-1 gap-4 md:grid-cols-3">
        {v7Controls.map((row) => {
          const still = v7ById(row.stillId);
          return (
            <figure key={row.id} className="panel relative flex h-full flex-col overflow-hidden rounded-[1.5rem]">
              <a
                href={still.src}
                className="focus-inset relative block aspect-square rounded-t-[1.5rem] bg-black"
                aria-label={`${still.label}, ${grouped(still.live)} alive: open the ${still.width} × ${still.height} still`}
              >
                {/* eslint-disable-next-line @next/next/no-img-element -- static export; manifest verifies SHA-256 */}
                <img
                  src={still.src}
                  width={still.width}
                  height={still.height}
                  sizes="(min-width: 768px) 33vw, 100vw"
                  loading="lazy"
                  decoding="async"
                  alt={`${still.label}: ${still.caption}`}
                  className="h-full w-full object-cover"
                />
                <Reticle inset={8} size={12} />
                <span className="absolute right-2.5 bottom-2.5 rounded-full border border-white/10 bg-black/75 px-2.5 py-1 font-mono text-[11px] font-bold text-white tabular-nums backdrop-blur-md">
                  {row.live === 0
                    ? "0 alive · EXTINCT"
                    : `${grouped(row.live)} alive · ${(row.thinMembrane * 100).toFixed(1)}% thin`}
                </span>
              </a>
              <figcaption className="flex flex-1 flex-col p-4">
                <span className="text-[15px] font-bold text-white">{row.label}</span>
                <code className="mt-1 font-mono text-[10.5px] text-cyan-300/85">{row.verdict}</code>
                <p className="mt-2 text-[13px] leading-relaxed text-slate-400">{row.note}</p>
              </figcaption>
            </figure>
          );
        })}
      </div>

      {/* Paired 100k Causal Bars (thin coral membrane fraction + chemotaxis + speed + score) */}
      <figure className="panel rounded-[1.75rem] p-6 sm:p-7">
        <figcaption className="flex flex-wrap items-baseline justify-between gap-2">
          <span className="text-base font-bold text-white">
            Paired 100,000-tick causal controls (neural-kimchi-v7, 512², seed 77001, 0 refused births)
          </span>
          <span className="font-mono text-[10.5px] text-slate-500">
            bars show thin-membrane tissue fraction · Full V7 beats frozen brains 100.0% to 0.0% (101,535 vs 0); zero heredity goes EXTINCT
          </span>
        </figcaption>
        <ul className="mt-5 space-y-3">
          {v7Controls.map((row) => (
            <li
              key={row.id}
              className="grid grid-cols-1 gap-x-4 gap-y-1.5 border-t border-white/[0.05] pt-3 first:border-t-0 first:pt-0 lg:grid-cols-[15rem_minmax(0,1fr)_22rem] lg:items-center"
            >
              <div>
                <span className={cn("text-[13px] leading-snug", row.kind === "treatment" ? "font-bold text-white" : "text-slate-200")}>
                  {row.label}
                </span>
                <div className="font-mono text-[10.5px] text-slate-500">{row.model}</div>
              </div>
              <div className="min-w-0">
                <div className="flex items-center gap-2.5">
                  <span className="relative h-2.5 min-w-0 flex-1 rounded-full bg-white/[0.05]">
                    <span
                      className={cn("absolute inset-y-0 left-0 rounded-full", V7_BAR[row.kind])}
                      style={{
                        width: `${row.thinMembrane === 0 ? 2 : Math.max(6, Math.min(100, row.thinMembrane * 220))}%`,
                      }}
                    />
                  </span>
                  <span className="w-28 shrink-0 text-right font-mono text-xs font-bold text-slate-200 tabular-nums">
                    {row.live === 0 ? "EXTINCT" : `${(row.thinMembrane * 100).toFixed(1)}% thin`}
                  </span>
                </div>
                <p className="mt-1 text-[12px] leading-snug text-slate-400">{row.verdict}</p>
              </div>
              <div className="flex flex-wrap gap-x-3 gap-y-0.5 font-mono text-[11px] text-slate-400 tabular-nums lg:justify-end">
                <span>spd {row.meanSpeed.toFixed(2)}</span>
                <span>tax {row.foodAlign >= 0 ? "+" : ""}{row.foodAlign.toFixed(3)}</span>
                <span>std {row.clonalStd.toFixed(3)}</span>
                <span>score {row.score.toFixed(1)}</span>
              </div>
            </li>
          ))}
        </ul>
      </figure>

      {/* Head-to-head Longitudinal Darwinian Tournament Matrix */}
      <div className="panel rounded-[1.75rem] p-6 sm:p-7">
        <div className="flex flex-wrap items-baseline justify-between gap-2">
          <h3 className="text-base font-bold text-white">
            Head-to-head Darwinian tournaments (`flife v7 tournament`, 20,000 vs 20,000, 15,000 ticks, 0 refused)
          </h3>
          <span className="font-mono text-[10.5px] text-cyan-300/85">
            neutral fresh arena · interleaved positions · identical starting energy · late biomass share
          </span>
        </div>
        <div className="mt-4 overflow-x-auto">
          <table className="w-full min-w-[42rem] border-collapse text-left text-xs">
            <thead>
              <tr className="border-b border-white/10 font-mono text-[10px] tracking-[0.14em] text-slate-500 uppercase">
                <th className="py-2 pr-3 font-medium">Matchup</th>
                <th className="py-2 pr-3 font-medium">Early → Late</th>
                <th className="py-2 pr-3 font-medium">Late biomass</th>
                <th className="py-2 pr-3 font-medium">Final live cells</th>
                <th className="py-2 pr-3 font-medium">Verdict</th>
                <th className="py-2 font-medium">Interpretation</th>
              </tr>
            </thead>
            <tbody className="font-mono tabular-nums">
              {v7Tournaments.map((row) => (
                <tr key={row.matchup} className="border-b border-white/[0.05] last:border-b-0">
                  <td className="py-2.5 pr-3 font-sans font-bold text-white">{row.matchup}</td>
                  <td className="py-2.5 pr-3 text-slate-300">{row.span}</td>
                  <td
                    className={cn(
                      "py-2.5 pr-3 font-bold",
                      row.verdict === "DARWINIAN_DOMINANCE"
                        ? "text-emerald-300"
                        : row.verdict === "DARWINIAN_ADVANTAGE"
                          ? "text-cyan-300"
                          : "text-amber-300",
                    )}
                  >
                    {row.share}
                  </td>
                  <td className="py-2.5 pr-3 text-slate-300">{row.cells}</td>
                  <td className="py-2.5 pr-3 text-cyan-300">{row.verdict}</td>
                  <td className="py-2.5 font-sans text-slate-400">{row.note}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </div>

      {/* Longitudinal climb on baffles-ecosystem-v7 (0 -> 100,000 ticks) */}
      <div className="panel rounded-[1.75rem] p-6 sm:p-7">
        <div className="flex flex-wrap items-baseline justify-between gap-2">
          <h3 className="text-base font-bold text-white">
            Longitudinal emergence trajectory (baffles-ecosystem-v7, 512², ticks 0 → 100,000)
          </h3>
          <span className="font-mono text-[10.5px] text-cyan-300/85">
            8,593,266 births · 0 refused births · Apple M5 Ultra Metal 3.0 (174.7 tps)
          </span>
        </div>
        <div className="mt-4 overflow-x-auto">
          <table className="w-full min-w-[38rem] border-collapse text-left text-xs">
            <thead>
              <tr className="border-b border-white/10 font-mono text-[10px] tracking-[0.14em] text-slate-500 uppercase">
                <th className="py-2 pr-3 font-medium">Tick</th>
                <th className="py-2 pr-3 font-medium">Mean gen</th>
                <th className="py-2 pr-3 font-medium">Alive</th>
                <th className="py-2 pr-3 font-medium">Entropy H</th>
                <th className="py-2 pr-3 font-medium">Pred · Share</th>
                <th className="py-2 pr-3 font-medium">Morph M</th>
                <th className="py-2 pr-3 font-medium">Score</th>
                <th className="py-2 font-medium">Stage</th>
              </tr>
            </thead>
            <tbody className="font-mono tabular-nums">
              {v7Trajectory.map((row) => (
                <tr key={row.tick} className="border-b border-white/[0.05] last:border-b-0">
                  <td className="py-2.5 pr-3 font-bold text-white">{row.tick}</td>
                  <td className="py-2.5 pr-3 text-slate-300">{row.gen}</td>
                  <td className="py-2.5 pr-3 text-slate-300">{row.pop}</td>
                  <td className="py-2.5 pr-3 text-cyan-300">{row.entropy}</td>
                  <td className="py-2.5 pr-3 text-emerald-300">{row.trophic}</td>
                  <td className="py-2.5 pr-3 text-slate-200">{row.morph}</td>
                  <td className="py-2.5 pr-3 font-bold text-cyan-300">{row.score}</td>
                  <td className="py-2.5 font-sans text-slate-400">{row.flag}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </div>
    </div>
  );
}

/** Measured V7 Apple Metal 3.0 throughput, Gate G4 parity across 4 layouts, INV-03 singularity proof & honest residuals. */
export function V7HardwareAndResiduals() {
  return (
    <div className="space-y-6">
      <div className="panel rounded-[1.75rem] p-6 sm:p-7">
        <div className="flex flex-wrap items-baseline justify-between gap-2">
          <h3 className="text-lg font-extrabold text-white">
            Measured Version 7 throughput, Gate G4 parity &amp; INV-03 singularity proof (Apple M5 Ultra)
          </h3>
          <span className="font-mono text-[11px] text-cyan-300/90">
            Gate G4 CPU↔Metal PASS across open / benthic / chambers / baffles · 120-cell bin-overflow INV-03 PASS
          </span>
        </div>
        <div className="mt-4 overflow-x-auto">
          <table className="w-full min-w-[40rem] border-collapse text-left text-sm">
            <thead>
              <tr className="border-b border-white/10 font-mono text-[10.5px] tracking-[0.14em] text-slate-500 uppercase">
                <th className="py-2 pr-4 font-medium">Workload</th>
                <th className="py-2 pr-4 font-medium">Apple M5 Ultra</th>
                <th className="py-2 pr-4 font-medium">Wall horizon</th>
                <th className="py-2 pr-4 font-medium">Verification / contract</th>
                <th className="py-2 font-medium">Observed ecology</th>
              </tr>
            </thead>
            <tbody>
              {v7Hardware.map((row) => (
                <tr key={row.scale} className="border-b border-white/[0.05] last:border-b-0">
                  <td className="py-3 pr-4 font-medium text-white">{row.scale}</td>
                  <td className="py-3 pr-4 font-mono text-xs font-bold text-cyan-300 tabular-nums">{row.metal}</td>
                  <td className="py-3 pr-4 font-mono text-xs text-slate-200 tabular-nums">{row.horizon}</td>
                  <td className="py-3 pr-4 font-mono text-xs text-emerald-300 tabular-nums">{row.parity}</td>
                  <td className="py-3 text-xs text-slate-400">{row.note}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </div>

      <div className="grid grid-cols-1 gap-4 sm:grid-cols-2">
        {v7Residuals.map((item) => (
          <div key={item.title} className="panel rounded-[1.5rem] p-5">
            <p className="font-mono text-[10px] font-bold tracking-[0.16em] text-amber-300/90 uppercase">
              Honest residual
            </p>
            <h4 className="mt-2 text-[15px] font-extrabold text-white">{item.title}</h4>
            <p className="mt-2 text-[13px] leading-relaxed text-slate-400">{item.body}</p>
          </div>
        ))}
      </div>
    </div>
  );
}
