"use client";

// The Version 3 / V3.1 chapter's interactive panels: two 512² 100k-tick flagships
// (with wide vs 4x macro toggles), the 6-mechanism Option A / Option B modular
// switchboard, the 7-condition Gate G9 & A/B causal proof strip, and measured
// Metal vs CUDA hardware throughput beside honest residuals.

import { useState } from "react";

import { CopyCommand } from "@/components/copy-command";
import { Reticle } from "@/components/franken";
import { Reveal } from "@/components/reveal";
import { WatchFilm } from "@/components/watch-film";
import {
  type V3ControlRow,
  filmNotes,
  v3Controls,
  v3Flagships,
  v3Hardware,
  v3Mechanisms,
  v3Residuals,
} from "@/lib/content";
import { type V3Still, v3Stills } from "@/lib/media";
import { cn, grouped } from "@/lib/utils";

const v3ById = (id: string): V3Still => {
  const found = v3Stills.stills.find((still) => still.id === id);
  if (!found) throw new Error(`lib/v3-stills.json has no still ${id}`);
  return found;
};

/** Two 512² 100,000-tick V3.1 flagship runs with live wide (1x) vs macro (4x) image switches. */
export function V3FlagshipPanels() {
  const [views, setViews] = useState<Record<string, "wide" | "macro">>({
    "membranes-512": "wide",
    "chambers-512": "wide",
  });

  return (
    <div className="grid grid-cols-1 gap-5 lg:grid-cols-2">
      {v3Flagships.map((world, at) => {
        const mode = views[world.id] ?? "wide";
        const still = v3ById(mode === "wide" ? world.wideStillId : world.macroStillId);
        return (
          <Reveal key={world.id} delay={at * 0.08}>
            <article className="panel relative flex h-full flex-col overflow-hidden rounded-[1.75rem]">
              <div className="relative aspect-square overflow-hidden bg-black">
                <a
                  href={still.src}
                  className="focus-inset block h-full w-full"
                  aria-label={`${still.label}, ${grouped(still.live)} alive: open the ${still.width} × ${still.height} still`}
                >
                  {/* eslint-disable-next-line @next/next/no-img-element -- static export; manifest verifies SHA-256 */}
                  <img
                    src={still.src}
                    width={still.width}
                    height={still.height}
                    loading="lazy"
                    decoding="async"
                    alt={`${still.label}: ${still.caption}`}
                    className="h-full w-full object-cover"
                  />
                </a>
                <Reticle inset={10} size={14} />
                <span className="pointer-events-none absolute top-3 left-3 rounded-full border border-white/10 bg-black/70 px-2.5 py-1 font-mono text-[10px] font-bold tracking-[0.12em] text-white uppercase backdrop-blur-md">
                  {world.tag}
                </span>
                <div
                  role="group"
                  aria-label={`${world.name} magnification`}
                  className="absolute top-3 right-3 inline-flex rounded-xl border border-white/15 bg-black/75 p-0.5 backdrop-blur-md"
                >
                  {(
                    [
                      ["wide", "1× wide"],
                      ["macro", "4× macro"],
                    ] as const
                  ).map(([nextMode, text]) => (
                    <button
                      key={nextMode}
                      type="button"
                      aria-pressed={mode === nextMode}
                      onClick={() => setViews((prev) => ({ ...prev, [world.id]: nextMode }))}
                      className={cn(
                        "min-h-8 rounded-lg px-2.5 font-mono text-[11px] font-bold transition-colors focus-visible:ring-2 focus-visible:ring-green-400 focus-visible:outline-none",
                        mode === nextMode ? "bg-green-500 text-black" : "text-slate-300 hover:text-white",
                      )}
                    >
                      {text}
                    </button>
                  ))}
                </div>
                <span className="pointer-events-none absolute bottom-3 left-3 rounded-full border border-white/10 bg-black/70 px-2.5 py-1 font-mono text-[10px] tracking-[0.12em] text-green-200 uppercase backdrop-blur-md">
                  tick {grouped(still.tick)} · {grouped(still.live)} alive · {still.zoom}×
                </span>
              </div>
              <div className="flex flex-1 flex-col p-6 sm:p-7">
                <div className="flex flex-wrap items-baseline justify-between gap-2">
                  <h3 className="text-2xl font-extrabold tracking-tight text-white">{world.name}</h3>
                  <code className="text-[11px] text-green-300/80">{world.preset}</code>
                </div>
                <p className="mt-3 text-[15px] leading-relaxed text-slate-300">{world.picture}</p>
                <p className="mt-2 text-[13px] leading-relaxed text-slate-400">{still.caption}</p>
                <ul className="mt-4 flex flex-wrap gap-1.5">
                  {world.facts.map((fact) => (
                    <li
                      key={fact}
                      className="rounded-full border border-white/10 bg-white/[0.03] px-2.5 py-1 text-[12px] text-slate-300"
                    >
                      {fact}
                    </li>
                  ))}
                </ul>
                <p className="mt-5 border-t border-white/[0.06] pt-5 font-mono text-[10px] tracking-[0.16em] text-slate-500 uppercase">
                  Measured on RTX 4090 · Gate G4 parity verified across CPU, Metal &amp; CUDA
                </p>
                <dl className="mt-3 grid grid-cols-3 gap-3">
                  {world.measured.map((stat) => (
                    <div key={stat.label} className="min-w-0">
                      <dt className="text-[11px] leading-tight text-slate-500">{stat.label}</dt>
                      <dd className="mt-1 text-2xl font-extrabold tracking-tight text-white tabular-nums [overflow-wrap:anywhere]">
                        {stat.value}
                      </dd>
                      <dd className="mt-0.5 text-[11px] leading-snug text-slate-500">{stat.note}</dd>
                    </div>
                  ))}
                </dl>
                <div className="mt-auto flex flex-wrap items-center gap-x-4 gap-y-2 pt-6">
                  <WatchFilm
                    id={world.film}
                    label={`Watch ${filmNotes[world.film]?.tab ?? world.name} (4K60)`}
                  />
                  <p className="min-w-0 flex-1 basis-56 text-[12px] leading-snug text-slate-500">{world.filmLine}</p>
                </div>
              </div>
            </article>
          </Reveal>
        );
      })}
    </div>
  );
}

/** Interactive Option A vs Option B switchboard for V3.1's 6 first-principles physics modules. */
export function V3Switchboard() {
  const [choice, setChoice] = useState<Record<string, "A" | "B">>(() =>
    Object.fromEntries(v3Mechanisms.map((m) => [m.id, "A"])),
  );

  const abFlags = v3Mechanisms
    .map((m) => `--ab ${m.key}=${(choice[m.id] ?? "A") === "A" ? m.optionA.value : m.optionB.value}`)
    .join(" ");
  const cmd = `cargo run --release -p flife-cli -- v3 run presets/biosphere-v3.toml --backend metal --ticks 20000 ${abFlags}`;

  return (
    <div className="space-y-5">
      <div className="grid grid-cols-1 gap-4 md:grid-cols-2 xl:grid-cols-3">
        {v3Mechanisms.map((mech) => {
          const picked = choice[mech.id] ?? "A";
          const active = picked === "A" ? mech.optionA : mech.optionB;
          return (
            <div key={mech.id} className="panel flex h-full flex-col rounded-[1.5rem] p-5">
              <div className="flex items-baseline justify-between gap-2">
                <h3 className="text-base font-extrabold text-white">{mech.name}</h3>
                <code className="font-mono text-[11px] text-green-300/85">--ab {mech.key}</code>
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
                      "min-h-10 rounded-lg px-2 py-1.5 text-left text-[11.5px] leading-tight font-bold transition-colors focus-visible:ring-2 focus-visible:ring-green-400 focus-visible:outline-none",
                      picked === opt
                        ? opt === "A"
                          ? "bg-green-500 text-black"
                          : "bg-cyan-400 text-black"
                        : "text-slate-300 hover:bg-white/5 hover:text-white",
                    )}
                  >
                    {label}
                  </button>
                ))}
              </div>
              <p className="mt-3 text-[13.5px] leading-relaxed text-slate-200">{active.effect}</p>
              <p className="mt-auto border-t border-white/[0.06] pt-3 text-[12px] leading-relaxed text-slate-500">
                {mech.rule}
              </p>
            </div>
          );
        })}
      </div>
      <CopyCommand
        comment="Composed from your Option A / Option B picks above (add --backend cpu or hand off via init-ckpt to RTX 4090 CUDA)"
        command={cmd}
      />
    </div>
  );
}

const CONTROL_BAR: Record<V3ControlRow["kind"], string> = {
  treatment: "bg-green-400",
  control: "bg-rose-400/80",
  ablation: "bg-cyan-400/75",
};

/** Four-panel visual causal proof + full 7-condition matched Gate G9 & V3.1 A/B comparison at t = 60,000. */
export function V3ControlStrip() {
  const visualRows = v3Controls.filter((row) => row.stillId);
  const maxLive = Math.max(...v3Controls.map((row) => row.live));

  return (
    <div className="space-y-6">
      <div className="grid grid-cols-1 gap-4 sm:grid-cols-2 xl:grid-cols-4">
        {visualRows.map((row) => {
          const still = v3ById(row.stillId!);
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
                  sizes="(min-width: 1280px) 25vw, (min-width: 640px) 50vw, 100vw"
                  loading="lazy"
                  decoding="async"
                  alt={`${still.label}: ${still.caption}`}
                  className="h-full w-full object-cover"
                />
                <Reticle inset={8} size={12} />
                <span className="absolute right-2.5 bottom-2.5 rounded-full border border-white/10 bg-black/70 px-2.5 py-1 font-mono text-[11px] font-bold text-white tabular-nums backdrop-blur-md">
                  {grouped(still.live)} alive
                </span>
              </a>
              <figcaption className="flex flex-1 flex-col p-4">
                <span className="text-[15px] font-bold text-white">{still.label}</span>
                <code className="mt-1 font-mono text-[10.5px] text-slate-500">{row.switchSpec}</code>
                <p className="mt-2 text-[13px] leading-relaxed text-slate-400">{still.caption}</p>
              </figcaption>
            </figure>
          );
        })}
      </div>

      <figure className="panel rounded-[1.75rem] p-6 sm:p-7">
        <figcaption className="flex flex-wrap items-baseline justify-between gap-2">
          <span className="text-base font-bold text-white">All seven matched V3.1 conditions at tick 60,000</span>
          <span className="font-mono text-[10.5px] text-slate-500">
            256² · 28,000 founders · seed 2026 · 0 capacity-refused births
          </span>
        </figcaption>
        <ul className="mt-5 space-y-3">
          {v3Controls.map((row) => (
            <li
              key={row.id}
              className="grid grid-cols-1 gap-x-4 gap-y-1.5 border-t border-white/[0.05] pt-3 first:border-t-0 first:pt-0 lg:grid-cols-[13rem_minmax(0,1fr)_14rem] lg:items-center"
            >
              <div>
                <span className={cn("text-[13px] leading-snug", row.kind === "treatment" ? "font-bold text-white" : "text-slate-200")}>
                  {row.label}
                </span>
                <div className="font-mono text-[10.5px] text-slate-500">{row.switchSpec}</div>
              </div>
              <div className="min-w-0">
                <div className="flex items-center gap-2.5">
                  <span className="relative h-2.5 min-w-0 flex-1 rounded-full bg-white/[0.05]">
                    <span
                      className={cn("absolute inset-y-0 left-0 rounded-full", CONTROL_BAR[row.kind])}
                      style={{ width: row.live === 0 ? "0.6%" : `${Math.max(1.5, (row.live / maxLive) * 100)}%` }}
                    />
                  </span>
                  <span className="w-16 shrink-0 text-right font-mono text-xs font-bold text-slate-200 tabular-nums">
                    {grouped(row.live)}
                  </span>
                </div>
                <p className="mt-1 text-[12px] leading-snug text-slate-400">{row.note}</p>
              </div>
              <div className="flex flex-wrap gap-x-3 gap-y-0.5 font-mono text-[11px] text-slate-400 tabular-nums lg:justify-end">
                <span>org E {grouped(row.orgEnergy)}</span>
                <span>vort {row.rmsVort.toFixed(3)}</span>
              </div>
            </li>
          ))}
        </ul>
      </figure>
    </div>
  );
}

/** Named-hardware Apple Metal vs RTX 4090 CUDA measurements beside brutally honest V3.1 residuals. */
export function V3HardwareAndResiduals() {
  return (
    <div className="space-y-5">
      <div className="panel overflow-hidden rounded-[1.75rem] p-6 sm:p-8">
        <div className="flex flex-wrap items-baseline justify-between gap-2">
          <h3 className="text-lg font-extrabold text-white">Same rules &amp; precision across CPU, Metal and CUDA</h3>
          <span className="rounded-full border border-green-500/30 bg-green-500/10 px-2.5 py-0.5 font-mono text-[10px] font-medium tracking-[0.12em] text-green-300 uppercase">
            Gate G4 parity verified
          </span>
        </div>
        <p className="mt-2 text-sm leading-relaxed text-slate-400">
          All three backends run the exact same F16 independent-weight ABI and 21-plane F32 field (40-tick V3.1 parity
          with active births: exact population &amp; birth match, 4.3×10⁻⁹ CUDA and 1.8×10⁻⁵ Metal relative energy
          difference; CUDA <code className="text-slate-300">compute-sanitizer --tool memcheck</code>: 0 errors). Full
          <code className="text-slate-300"> eval_interval = 1</code> on every row:
        </p>
        <div className="mt-5 overflow-x-auto">
          <table className="w-full min-w-[36rem] border-collapse text-left text-sm">
            <thead>
              <tr className="border-b border-white/10 font-mono text-[10.5px] tracking-[0.12em] text-slate-500 uppercase">
                <th className="py-2.5 pr-4">World &amp; scale</th>
                <th className="py-2.5 pr-4">Apple M5 Ultra (Metal)</th>
                <th className="py-2.5 pr-4">1× RTX 4090 (CUDA)</th>
                <th className="py-2.5 pr-4">Speedup</th>
                <th className="py-2.5">Notes</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-white/[0.06]">
              {v3Hardware.map((row) => (
                <tr key={row.scale}>
                  <td className="py-3 pr-4 font-medium text-slate-200">{row.scale}</td>
                  <td className="py-3 pr-4 font-mono text-xs text-slate-300 tabular-nums">{row.metal}</td>
                  <td className="py-3 pr-4 font-mono text-xs font-bold text-green-300 tabular-nums">{row.cuda}</td>
                  <td className="py-3 pr-4 font-mono text-xs text-cyan-200 tabular-nums">{row.ratio}</td>
                  <td className="py-3 text-xs text-slate-400">{row.note}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </div>

      <ul className="grid grid-cols-1 gap-x-10 gap-y-6 rounded-[1.75rem] border border-amber-300/15 bg-amber-300/[0.03] p-6 sm:p-8 md:grid-cols-2">
        {v3Residuals.map((item) => (
          <li key={item.title} className="flex gap-3">
            <span aria-hidden="true" className="mt-2 h-1.5 w-1.5 shrink-0 rounded-full bg-amber-300/80" />
            <div>
              <h3 className="text-[15px] font-bold text-amber-100">{item.title}</h3>
              <p className="mt-1 text-[14px] leading-relaxed text-slate-400">{item.body}</p>
            </div>
          </li>
        ))}
      </ul>
    </div>
  );
}
