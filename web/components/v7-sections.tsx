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
              860² · 120k · PASS_FRASER_LIFELIKE 71.1
            </span>
            <div
              role="group"
              aria-label="V7 Stone Baffles and Organic Voronoi view"
              className="absolute right-3 bottom-3 left-3 flex flex-wrap justify-end gap-1 rounded-xl border border-white/15 bg-black/80 p-1 backdrop-blur-md sm:top-3 sm:bottom-auto sm:left-auto"
            >
              {(
                [
                  ["macro", "Reef 3×"],
                  ["bio", "Voronoi 26×"],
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
              <h3 className="text-2xl font-extrabold tracking-tight text-white">Stone Baffles &amp; Organic Voronoi</h3>
              <code className="text-[11px] text-cyan-300/90">presets/baffles-ecosystem-v7.toml</code>
            </div>
            <p className="mt-3 text-[15px] leading-relaxed text-slate-300">
              Over 120,000 ticks (222 mean generations, 20.6M births, 0 refused), 185,832 independent excitable neural
              brains colonize curved Neumann stone arches into distinct cyan bowl colonies, emerald coral spires,
              burning tangerine reefs stalked by cobalt predators, and Turing-like magenta labyrinthine tissues. Toggle{" "}
              <strong>Voronoi 26×</strong>, <strong>Genome</strong>, <strong>Trophic</strong> and{" "}
              <strong>Velocity</strong> on the exact same microscope frame.
            </p>
            <p className="mt-2 text-[13px] leading-relaxed text-slate-400">{leftStill.caption}</p>
            <ul className="mt-4 flex flex-wrap gap-1.5">
              {[
                "28 → 12 → 12 F16 + 4×4 K_i (524 params)",
                "Gap-junction bioelectric waves",
                "Perpendicular-bisector Voronoi (0 bowties)",
                "97.8% 40k → 120k tournament win",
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
                <dt className="text-[11px] leading-tight text-slate-500">Scorecard</dt>
                <dd className="mt-1 text-2xl font-extrabold tracking-tight text-white tabular-nums">71.1</dd>
                <dd className="mt-0.5 text-[11px] text-slate-500">M = 90.1 · 222 gens</dd>
              </div>
              <div className="min-w-0">
                <dt className="text-[11px] leading-tight text-slate-500">40k → 120k</dt>
                <dd className="mt-1 text-2xl font-extrabold tracking-tight text-white tabular-nums">97.8%</dd>
                <dd className="mt-0.5 text-[11px] text-slate-500">198k vs 3.8k arena</dd>
              </div>
              <div className="min-w-0">
                <dt className="text-[11px] leading-tight text-slate-500">Trophic balance</dt>
                <dd className="mt-1 text-2xl font-extrabold tracking-tight text-white tabular-nums">42% · 46%</dd>
                <dd className="mt-0.5 text-[11px] text-slate-500">pred · share · H = 0.99</dd>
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
              860² · 133k – 274k live brains
            </span>
            <div
              role="group"
              aria-label="V7 Open Ocean, Sunlight Garden and Gate G5 Raw Field views"
              className="absolute right-3 bottom-3 left-3 flex flex-wrap justify-end gap-1 rounded-xl border border-white/15 bg-black/80 p-1 backdrop-blur-md sm:top-3 sm:bottom-auto sm:left-auto"
            >
              {(
                [
                  ["ocean-macro", "Ocean 3×"],
                  ["ocean-micro", "Magma 26×"],
                  ["sun-macro", "Canopy 3×"],
                  ["sun-micro", "Rosettes 26×"],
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
              In the open 860² ocean, 273,754 independent brains assemble molten amber-gold, crimson, and violet
              continents with concentric bioelectric waves across 48.7% pitch-black sea (97.2%–99.8% Darwinian dominance
              over founders). Under top-down canopy sunlight and gravity, 133,275 cells stratify into three depth zones
              (807 lumens, 8 lineages, 98.4% 40k → 120k dominance). Switch to Gate G5 <strong>Raw Energy</strong> or{" "}
              <strong>Raw Scent</strong> to inspect the conserved 6-plane field directly.
            </p>
            <p className="mt-2 text-[13px] leading-relaxed text-slate-400">{rightStill.caption}</p>
            <ul className="mt-4 flex flex-wrap gap-1.5">
              {[
                "3-octave macro-field sensing",
                "Concentric bioelectric waves",
                "3-zone sunlit stratification (807 lumens)",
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
                <dt className="text-[11px] leading-tight text-slate-500">Sunlight climb</dt>
                <dd className="mt-1 text-2xl font-extrabold tracking-tight text-white tabular-nums">98.4%</dd>
                <dd className="mt-0.5 text-[11px] text-slate-500">40k → 120k · 210 gens</dd>
              </div>
              <div className="min-w-0">
                <dt className="text-[11px] leading-tight text-slate-500">Ocean vs frozen</dt>
                <dd className="mt-1 text-2xl font-extrabold tracking-tight text-white tabular-nums">99.0%</dd>
                <dd className="mt-0.5 text-[11px] text-slate-500">306k vs 2.5k head-to-head</dd>
              </div>
              <div className="min-w-0">
                <dt className="text-[11px] leading-tight text-slate-500">Metal speed</dt>
                <dd className="mt-1 text-2xl font-extrabold tracking-tight text-white tabular-nums">130–367 tps</dd>
                <dd className="mt-0.5 text-[11px] text-slate-500">154.3 tps @ 400k scale</dd>
              </div>
            </dl>
            <div className="mt-auto flex flex-wrap items-center gap-x-4 gap-y-2 pt-6">
              <WatchFilm
                id="v7-sunlight-garden"
                label={`Watch ${filmNotes["v7-sunlight-garden"]?.tab ?? "V7 · Sunlight"} (4K60)`}
              />
              <p className="min-w-0 flex-1 basis-52 text-[12px] leading-snug text-slate-500">
                25 s @ 60 fps (1 tick/frame): opens on 3.0× darkfield macro before diving to 22×–26× stained-glass Voronoi and pulling back to 1.0× wide.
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
  const cmd = `cargo run --release -p flife-cli -- v7 run presets/baffles-ecosystem-v7.toml --backend metal --ticks 120000 ${abFlags}`;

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
        comment="Composed from your V7 picks above (runs on --backend metal at 130–367 tps or --backend cpu F64 reference oracle)"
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
                  share {(row.share * 100).toFixed(1)}% · B = {row.bioelectric.toFixed(1)}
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

      {/* Paired 120k Causal Bars (vascular ATP sharing + bioelectric + body motion) */}
      <figure className="panel rounded-[1.75rem] p-6 sm:p-7">
        <figcaption className="flex flex-wrap items-baseline justify-between gap-2">
          <span className="text-base font-bold text-white">
            Paired 120,000-tick causal controls (neural-kimchi-v7, seed 77001, 0 refused births)
          </span>
          <span className="font-mono text-[10.5px] text-slate-500">
            bars show evolved vascular ATP sharing fraction · Full V7 beats frozen brains 99.0% to 1.0% head-to-head (305,633 vs 2,534)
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
                        width: `${Math.max(4, row.share * 100)}%`,
                      }}
                    />
                  </span>
                  <span className="w-24 shrink-0 text-right font-mono text-xs font-bold text-slate-200 tabular-nums">
                    {(row.share * 100).toFixed(1)}% share
                  </span>
                </div>
                <p className="mt-1 text-[12px] leading-snug text-slate-400">{row.verdict}</p>
              </div>
              <div className="flex flex-wrap gap-x-3 gap-y-0.5 font-mono text-[11px] text-slate-400 tabular-nums lg:justify-end">
                <span>B {row.bioelectric.toFixed(1)}</span>
                <span>com {row.comSpeed.toFixed(2)}</span>
                <span>coh {row.coherence.toFixed(2)}</span>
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
            Head-to-head Darwinian tournaments (`flife v7 tournament`, 8,000 vs 8,000, 6,000 ticks, 0 refused)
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
                      row.verdict === "DARWINIAN_DOMINANCE" ? "text-emerald-300" : "text-amber-300",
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

      {/* Longitudinal climb on baffles-ecosystem-v7 (0 -> 120,000 ticks) */}
      <div className="panel rounded-[1.75rem] p-6 sm:p-7">
        <div className="flex flex-wrap items-baseline justify-between gap-2">
          <h3 className="text-base font-bold text-white">
            Longitudinal emergence trajectory (baffles-ecosystem-v7, ticks 0 → 120,000)
          </h3>
          <span className="font-mono text-[10.5px] text-cyan-300/85">
            20,586,380 births · 0 refused births · Apple M5 Ultra Metal 3.0 (142.7 tps)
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
