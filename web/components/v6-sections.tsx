"use client";

// The Version 6 (`field-ecology-v6` — "Continuum Protoplasm") chapter's interactive panels:
// - Flagship 200k–240k Power-Diagram weighted-Voronoi showcase:
//     Panel 1: 2×2 Chambers & Voronoi Organ Proof (1× rooms / 3.2× macro / 10.5× expressed / genome / layer / size)
//     Panel 2: Sunlight Canopy Swimmers & Open-Ocean Protoplasm (3.4× canopy / 10.5× armor / 1× column / 3.4× ocean / 10.5× amoebas / 1× raw fluid)
// - Interactive 6-axis biophysical switchboard composing real `flife v6 run --ab ...` commands.
// - Paired 240,000-tick Darwinian causal proof (`field-ecology-v6` vs `fresh-offspring` vs `fixed-controller` from identical t=0 SHA-256)
//   plus the longitudinal 0 → 200,000-tick emergence climb table.
// - Measured Apple M5 Ultra Metal 3.0 throughput, exact Gate G4 CPU↔Metal population parity, and honest scientific residuals.

import { useState } from "react";

import { CopyCommand } from "@/components/copy-command";
import { Reticle } from "@/components/franken";
import { Reveal } from "@/components/reveal";
import { WatchFilm } from "@/components/watch-film";
import {
  type V6ControlRow,
  filmNotes,
  v6Controls,
  v6Hardware,
  v6Mechanisms,
  v6Residuals,
  v6Trajectory,
} from "@/lib/content";
import { type V3Still, v6Stills } from "@/lib/media";
import { cn, grouped } from "@/lib/utils";

const v6ById = (id: string): V3Still => {
  const found = v6Stills.stills.find((still) => still.id === id);
  if (!found) throw new Error(`lib/v6-stills.json has no still ${id}`);
  return found;
};

/** Interactive 200k–240k V6 Power-Diagram Voronoi flagship panels. */
export function V6FlagshipPanels() {
  const [leftView, setLeftView] = useState<
    "macro" | "wide" | "expressed" | "genome" | "layer" | "size"
  >("expressed");
  const [rightView, setRightView] = useState<
    "sun-macro" | "sun-micro" | "sun-wide" | "ocean-macro" | "ocean-micro" | "raw-fluid"
  >("sun-macro");

  const leftStill = v6ById(
    leftView === "wide"
      ? "v6-chambers-wide"
      : leftView === "macro"
        ? "v6-chambers-macro"
        : leftView === "expressed"
          ? "v6-chambers-micro-expressed"
          : leftView === "genome"
            ? "v6-chambers-micro-genome"
            : leftView === "layer"
              ? "v6-chambers-micro-layer"
              : "v6-chambers-micro-size",
  );
  const rightStill = v6ById(
    rightView === "sun-macro"
      ? "v6-sunlight-macro"
      : rightView === "sun-micro"
        ? "v6-sunlight-micro"
        : rightView === "sun-wide"
          ? "v6-sunlight-wide"
          : rightView === "ocean-macro"
            ? "v6-protoplasm-macro"
            : rightView === "ocean-micro"
              ? "v6-protoplasm-micro"
              : "v6-raw-fluid",
  );

  return (
    <div className="grid grid-cols-1 gap-5 lg:grid-cols-2">
      {/* Panel 1: 2×2 Chambers & Clonal Power-Diagram Voronoi Organ Proof */}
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
            <span className="pointer-events-none absolute top-3 left-3 rounded-full border border-white/10 bg-black/75 px-2.5 py-1 font-mono text-[10px] font-bold tracking-[0.12em] text-violet-200 uppercase backdrop-blur-md">
              640² · 200k · PASS_LIFELIKE 89.4
            </span>
            <div
              role="group"
              aria-label="V6 Chambers and Voronoi organ diagnostic view"
              className="absolute right-3 bottom-3 left-3 flex flex-wrap justify-end gap-1 rounded-xl border border-white/15 bg-black/80 p-1 backdrop-blur-md sm:top-3 sm:bottom-auto sm:left-auto"
            >
              {(
                [
                  ["expressed", "Expressed"],
                  ["genome", "Genome"],
                  ["layer", "Layer"],
                  ["size", "Size"],
                  ["macro", "3.2×"],
                  ["wide", "Rooms 1×"],
                ] as const
              ).map(([mode, text]) => (
                <button
                  key={mode}
                  type="button"
                  aria-pressed={leftView === mode}
                  onClick={() => setLeftView(mode)}
                  className={cn(
                    "min-h-8 rounded-lg px-2 font-mono text-[10px] font-bold transition-colors focus-visible:ring-2 focus-visible:ring-violet-400 focus-visible:outline-none",
                    leftView === mode
                      ? mode === "expressed"
                        ? "bg-violet-400 text-black"
                        : mode === "genome"
                          ? "bg-fuchsia-400 text-black"
                          : mode === "layer"
                            ? "bg-amber-400 text-black"
                            : mode === "size"
                              ? "bg-emerald-400 text-black"
                              : "bg-cyan-400 text-black"
                      : "text-slate-300 hover:text-white",
                  )}
                >
                  {text}
                </button>
              ))}
            </div>
            <span className="pointer-events-none absolute bottom-14 left-3 rounded-full border border-white/10 bg-black/75 px-2.5 py-1 font-mono text-[10px] tracking-[0.12em] text-violet-200 uppercase backdrop-blur-md sm:bottom-3">
              tick {grouped(leftStill.tick)} · {grouped(leftStill.live)} alive · {leftStill.zoom}×
            </span>
          </div>
          <div className="flex flex-1 flex-col p-6 sm:p-7">
            <div className="flex flex-wrap items-baseline justify-between gap-2">
              <h3 className="text-2xl font-extrabold tracking-tight text-white">2×2 Chambers &amp; Voronoi Organs</h3>
              <code className="text-[11px] text-violet-300/90">presets/kimchi-moats-v6.toml</code>
            </div>
            <p className="mt-3 text-[15px] leading-relaxed text-slate-300">
              Toggle <strong>Expressed</strong>, <strong>Genome</strong>, <strong>Layer</strong> and{" "}
              <strong>Size</strong> on the exact same 10.5× Power-Diagram Weighted-Voronoi frame: ruby, coral and violet
              internal organs differentiate epigenetically inside uniform clonal lineages (kinship 0.834), giant
              armored boulder-cells pack beside fine interior micro-cells (p95/p05 = 2.95×), and orthogonal{" "}
              <code className="text-[13px] text-violet-200">M_for</code> carves pitch-black exclusion moats across all
              four chambers.
            </p>
            <p className="mt-2 text-[13px] leading-relaxed text-slate-400">{leftStill.caption}</p>
            <ul className="mt-4 flex flex-wrap gap-1.5">
              {[
                "40 → 24 → 28 F16 (1,684 params)",
                "Power-Diagram Voronoi (0 lines)",
                "Orthogonal M_for black moats",
                "98.2% somatic multicellular ESS",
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
                <dt className="text-[11px] leading-tight text-slate-500">Emergence score</dt>
                <dd className="mt-1 text-2xl font-extrabold tracking-tight text-white tabular-nums">89.4</dd>
                <dd className="mt-0.5 text-[11px] text-slate-500">peak 89.7 · 347 gens</dd>
              </div>
              <div className="min-w-0">
                <dt className="text-[11px] leading-tight text-slate-500">Size p95/p05</dt>
                <dd className="mt-1 text-2xl font-extrabold tracking-tight text-white tabular-nums">2.95×</dd>
                <dd className="mt-0.5 text-[11px] text-slate-500">layering r = 0.56</dd>
              </div>
              <div className="min-w-0">
                <dt className="text-[11px] leading-tight text-slate-500">Moat · fluid</dt>
                <dd className="mt-1 text-2xl font-extrabold tracking-tight text-white tabular-nums">0.57</dd>
                <dd className="mt-0.5 text-[11px] text-slate-500">u_rms 7.23 · void 50%</dd>
              </div>
            </dl>
            <div className="mt-auto flex flex-wrap items-center gap-x-4 gap-y-2 pt-6">
              <WatchFilm id="v6-chambers" label={`Watch ${filmNotes["v6-chambers"]?.tab ?? "V6 · Chambers"} (4K60)`} />
              <WatchFilm id="v6-protoplasm" label={`Watch ${filmNotes["v6-protoplasm"]?.tab ?? "V6 · Protoplasm"} (4K60)`} />
            </div>
          </div>
        </article>
      </Reveal>

      {/* Panel 2: Sunlight Canopy Swimmers, Open-Ocean Amoebas & Gate G5 Raw Fluid */}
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
            <span className="pointer-events-none absolute top-3 left-3 rounded-full border border-white/10 bg-black/75 px-2.5 py-1 font-mono text-[10px] font-bold tracking-[0.12em] text-violet-200 uppercase backdrop-blur-md">
              704² / 640² · 240k ticks
            </span>
            <div
              role="group"
              aria-label="V6 Sunlight Garden, Open Ocean and Raw Fluid view"
              className="absolute right-3 bottom-3 left-3 flex flex-wrap justify-end gap-1 rounded-xl border border-white/15 bg-black/80 p-1 backdrop-blur-md sm:top-3 sm:bottom-auto sm:left-auto"
            >
              {(
                [
                  ["sun-macro", "Canopy 3.4×"],
                  ["sun-micro", "Armor 10.5×"],
                  ["sun-wide", "Column 1×"],
                  ["ocean-macro", "Ocean 3.4×"],
                  ["ocean-micro", "Amoeba 10.5×"],
                  ["raw-fluid", "Raw Fluid"],
                ] as const
              ).map(([mode, text]) => (
                <button
                  key={mode}
                  type="button"
                  aria-pressed={rightView === mode}
                  onClick={() => setRightView(mode)}
                  className={cn(
                    "min-h-8 rounded-lg px-2 font-mono text-[10px] font-bold transition-colors focus-visible:ring-2 focus-visible:ring-violet-400 focus-visible:outline-none",
                    rightView === mode
                      ? mode === "raw-fluid"
                        ? "bg-amber-400 text-black"
                        : mode.startsWith("ocean")
                          ? "bg-fuchsia-400 text-black"
                          : "bg-violet-400 text-black"
                      : "text-slate-300 hover:text-white",
                  )}
                >
                  {text}
                </button>
              ))}
            </div>
            <span className="pointer-events-none absolute bottom-14 left-3 rounded-full border border-white/10 bg-black/75 px-2.5 py-1 font-mono text-[10px] tracking-[0.12em] text-violet-200 uppercase backdrop-blur-md sm:bottom-3">
              tick {grouped(rightStill.tick)} · {grouped(rightStill.live)} alive · {rightStill.zoom}×
            </span>
          </div>
          <div className="flex flex-1 flex-col p-6 sm:p-7">
            <div className="flex flex-wrap items-baseline justify-between gap-2">
              <h3 className="text-2xl font-extrabold tracking-tight text-white">Sunlight Swimmers &amp; Open Ocean</h3>
              <code className="text-[11px] text-violet-300/90">presets/sunlight-garden-v6.toml</code>
            </div>
            <p className="mt-3 text-[15px] leading-relaxed text-slate-300">
              Over 240,000 ticks (391 mean generations, max 443, 0 refused births), top-down canopy sunlight and gravity
              select for golden-amber armored boulder caps floating atop electric sapphire-violet multi-cellular
              swimmers cruising coherently at 3.62 wu/s (velocity alignment 0.993, 99.5% somatic multicellularity).
              Switch to <strong>Ocean</strong> or Gate G5 <strong>Raw Fluid</strong> to inspect the open-ocean amoebas
              and underlying 2D viscous flow field directly.
            </p>
            <p className="mt-2 text-[13px] leading-relaxed text-slate-400">{rightStill.caption}</p>
            <ul className="mt-4 flex flex-wrap gap-1.5">
              {[
                "COM speed 3.62 wu/s (A3=100)",
                "Kinship 0.952–0.999 clonal bodies",
                "Semi-implicit Kelvin-Voigt shear",
                "Gate G5 raw fluid inspectable",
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
                <dt className="text-[11px] leading-tight text-slate-500">Alive at 240k</dt>
                <dd className="mt-1 text-2xl font-extrabold tracking-tight text-white tabular-nums">38.9k – 49.8k</dd>
                <dd className="mt-0.5 text-[11px] text-slate-500">0 refused births</dd>
              </div>
              <div className="min-w-0">
                <dt className="text-[11px] leading-tight text-slate-500">Active swim</dt>
                <dd className="mt-1 text-2xl font-extrabold tracking-tight text-white tabular-nums">3.62 wu/s</dd>
                <dd className="mt-0.5 text-[11px] text-slate-500">align 0.993 · 7.1× ctrl</dd>
              </div>
              <div className="min-w-0">
                <dt className="text-[11px] leading-tight text-slate-500">vs Frozen brains</dt>
                <dd className="mt-1 text-2xl font-extrabold tracking-tight text-white tabular-nums">+9× – 54×</dd>
                <dd className="mt-0.5 text-[11px] text-slate-500">+24× – 110× capture</dd>
              </div>
            </dl>
            <div className="mt-auto flex flex-wrap items-center gap-x-4 gap-y-2 pt-6">
              <WatchFilm
                id="v6-sunlight-garden"
                label={`Watch ${filmNotes["v6-sunlight-garden"]?.tab ?? "V6 · Sunlight"} (4K60)`}
              />
              <p className="min-w-0 flex-1 basis-52 text-[12px] leading-snug text-slate-500">
                Opens at 3.0× canopy macro before diving to 10× Voronoi dermal armor and pulling back to 1.0× full water column.
              </p>
            </div>
          </div>
        </article>
      </Reveal>
    </div>
  );
}

/** Interactive Option A vs Option B switchboard for V6's 6 core continuum laws. */
export function V6Switchboard() {
  const [choice, setChoice] = useState<Record<string, "A" | "B">>(() =>
    Object.fromEntries(v6Mechanisms.map((m) => [m.id, "A"])),
  );

  const abFlags = v6Mechanisms
    .map((m) => `--ab ${m.key}=${(choice[m.id] ?? "A") === "A" ? m.optionA.value : m.optionB.value}`)
    .join(" ");
  const cmd = `cargo run --release -p flife-cli -- v6 run presets/kimchi-moats-v6.toml --backend metal --ticks 200000 ${abFlags}`;

  return (
    <div className="space-y-5">
      <div className="grid grid-cols-1 gap-4 md:grid-cols-2 xl:grid-cols-3">
        {v6Mechanisms.map((mech) => {
          const picked = choice[mech.id] ?? "A";
          const active = picked === "A" ? mech.optionA : mech.optionB;
          return (
            <div key={mech.id} className="panel flex h-full flex-col rounded-[1.5rem] p-5">
              <div className="flex items-baseline justify-between gap-2">
                <h3 className="text-base font-extrabold text-white">{mech.name}</h3>
                <code className="font-mono text-[11px] text-violet-300/90">--ab {mech.key}</code>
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
                      "min-h-10 rounded-lg px-2 py-1.5 text-left text-[11.5px] leading-tight font-bold transition-colors focus-visible:ring-2 focus-visible:ring-violet-400 focus-visible:outline-none",
                      picked === opt
                        ? opt === "A"
                          ? "bg-violet-400 text-black"
                          : "bg-cyan-400 text-black"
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
        comment="Composed from your V6 picks above (runs on --backend metal at 191–442 tps or --backend cpu reference oracle)"
        command={cmd}
      />
    </div>
  );
}

const V6_BAR: Record<V6ControlRow["kind"], string> = {
  treatment: "bg-violet-400",
  fresh: "bg-amber-400/85",
  fixed: "bg-rose-400/80",
};

/** Paired 240,000-tick Darwinian causal proof (`full` vs `fresh-offspring` vs `fixed-controller`) + longitudinal climb. */
export function V6CausalStrip() {
  const maxLive = Math.max(...v6Controls.map((row) => row.live), 1);

  return (
    <div className="space-y-6">
      <div className="grid grid-cols-1 gap-4 md:grid-cols-3">
        {v6Controls.map((row) => {
          const still = v6ById(row.stillId);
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
                  {grouped(row.live)} alive · score {row.score.toFixed(1)}
                </span>
              </a>
              <figcaption className="flex flex-1 flex-col p-4">
                <span className="text-[15px] font-bold text-white">{row.label}</span>
                <code className="mt-1 font-mono text-[10.5px] text-violet-300/85">{row.verdict}</code>
                <p className="mt-2 text-[13px] leading-relaxed text-slate-400">{row.note}</p>
              </figcaption>
            </figure>
          );
        })}
      </div>

      <figure className="panel rounded-[1.75rem] p-6 sm:p-7">
        <figcaption className="flex flex-wrap items-baseline justify-between gap-2">
          <span className="text-base font-bold text-white">
            Paired Darwinian controls from bit-identical t=0 checkpoint (digest 396eff99…)
          </span>
          <span className="font-mono text-[10.5px] text-slate-500">
            sunlight-garden-v6 (seed 20260603) · bars show surviving living cells · protoplasm-v6 shows +54.2× biomass &amp; +110× capture vs fixed brains
          </span>
        </figcaption>
        <ul className="mt-5 space-y-3">
          {v6Controls.map((row) => (
            <li
              key={row.id}
              className="grid grid-cols-1 gap-x-4 gap-y-1.5 border-t border-white/[0.05] pt-3 first:border-t-0 first:pt-0 lg:grid-cols-[15rem_minmax(0,1fr)_21rem] lg:items-center"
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
                      className={cn("absolute inset-y-0 left-0 rounded-full", V6_BAR[row.kind])}
                      style={{
                        width: `${Math.max(4, (row.live / maxLive) * 100)}%`,
                      }}
                    />
                  </span>
                  <span className="w-24 shrink-0 text-right font-mono text-xs font-bold text-slate-200 tabular-nums">
                    {grouped(row.live)} cells
                  </span>
                </div>
                <p className="mt-1 text-[12px] leading-snug text-slate-400">{row.verdict}</p>
              </div>
              <div className="flex flex-wrap gap-x-3 gap-y-0.5 font-mono text-[11px] text-slate-400 tabular-nums lg:justify-end">
                <span>cap {(row.eff * 100).toFixed(1)}%</span>
                <span>swim {row.comSpeed.toFixed(2)}</span>
                <span>kin {row.kinship.toFixed(3)}</span>
              </div>
            </li>
          ))}
        </ul>
      </figure>

      {/* Longitudinal Darwinian climb on kimchi-moats-v6 (0 -> 200,000 ticks) */}
      <div className="panel rounded-[1.75rem] p-6 sm:p-7">
        <div className="flex flex-wrap items-baseline justify-between gap-2">
          <h3 className="text-base font-bold text-white">
            Longitudinal Darwinian emergence climb (kimchi-moats-v6, ticks 0 → 200,000)
          </h3>
          <span className="font-mono text-[10.5px] text-violet-300/85">
            deterministic kinship-gated 5-axis scorecard (`flife v6 score`) · 0 refused births
          </span>
        </div>
        <div className="mt-4 overflow-x-auto">
          <table className="w-full min-w-[38rem] border-collapse text-left text-xs">
            <thead>
              <tr className="border-b border-white/10 font-mono text-[10px] tracking-[0.14em] text-slate-500 uppercase">
                <th className="py-2 pr-3 font-medium">Tick</th>
                <th className="py-2 pr-3 font-medium">Mean gen</th>
                <th className="py-2 pr-3 font-medium">Alive</th>
                <th className="py-2 pr-3 font-medium">Body-wt size</th>
                <th className="py-2 pr-3 font-medium">Size p95/p05</th>
                <th className="py-2 pr-3 font-medium">Radial layer r</th>
                <th className="py-2 pr-3 font-medium">Score</th>
                <th className="py-2 font-medium">Classification</th>
              </tr>
            </thead>
            <tbody className="font-mono tabular-nums">
              {v6Trajectory.map((row) => (
                <tr key={row.tick} className="border-b border-white/[0.05] last:border-b-0">
                  <td className="py-2.5 pr-3 font-bold text-white">{row.tick}</td>
                  <td className="py-2.5 pr-3 text-slate-300">{row.gen}</td>
                  <td className="py-2.5 pr-3 text-slate-300">{row.pop}</td>
                  <td className="py-2.5 pr-3 text-slate-300">{row.bwSz}</td>
                  <td className="py-2.5 pr-3 text-emerald-300">{row.rPoly}</td>
                  <td className="py-2.5 pr-3 text-cyan-300">{row.layer}</td>
                  <td className="py-2.5 pr-3 font-bold text-violet-300">{row.score}</td>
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

/** Measured V6 Apple Metal 3.0 throughput, exact Gate G4 population parity across all 3 layouts, and honest residuals. */
export function V6HardwareAndResiduals() {
  return (
    <div className="space-y-6">
      <div className="panel rounded-[1.75rem] p-6 sm:p-7">
        <div className="flex flex-wrap items-baseline justify-between gap-2">
          <h3 className="text-lg font-extrabold text-white">
            Measured Version 6 throughput &amp; exact Gate G4 CPU↔Metal parity (Apple M5 Ultra)
          </h3>
          <span className="font-mono text-[11px] text-violet-300/90">
            Exact CPU=Metal population across all 3 layouts (465=465, 452=452, 444=444; tot_rel 9.8e-6–1.4e-5)
          </span>
        </div>
        <div className="mt-4 overflow-x-auto">
          <table className="w-full min-w-[40rem] border-collapse text-left text-sm">
            <thead>
              <tr className="border-b border-white/10 font-mono text-[10.5px] tracking-[0.14em] text-slate-500 uppercase">
                <th className="py-2 pr-4 font-medium">Workload</th>
                <th className="py-2 pr-4 font-medium">Apple M5 Ultra</th>
                <th className="py-2 pr-4 font-medium">Wall horizon</th>
                <th className="py-2 pr-4 font-medium">Gate G4 / contract</th>
                <th className="py-2 font-medium">Observed ecology</th>
              </tr>
            </thead>
            <tbody>
              {v6Hardware.map((row) => (
                <tr key={row.scale} className="border-b border-white/[0.05] last:border-b-0">
                  <td className="py-3 pr-4 font-medium text-white">{row.scale}</td>
                  <td className="py-3 pr-4 font-mono text-xs font-bold text-violet-300 tabular-nums">{row.metal}</td>
                  <td className="py-3 pr-4 font-mono text-xs text-slate-200 tabular-nums">{row.horizon}</td>
                  <td className="py-3 pr-4 font-mono text-xs text-cyan-300 tabular-nums">{row.parity}</td>
                  <td className="py-3 text-xs text-slate-400">{row.note}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </div>

      <div className="grid grid-cols-1 gap-4 sm:grid-cols-2">
        {v6Residuals.map((item) => (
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
