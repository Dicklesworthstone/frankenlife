"use client";

// The Version 4 (`field-ecology-v4`) chapter's interactive panels:
// - 512² Giant Matchboard evolutionary trajectory (50k -> 100k wavefront -> 200k 5× macro)
//   and 300,000-tick Clonal Epigenetic Differentiation toggle (`expressed a_eff(h)` vs
//   `inherited genome a_base` vs `protease L(x,y)`), plus 4×4 porous chamber rings.
// - Interactive 7-mechanism Option A / Option B V4 modular switchboard composing real CLI commands.
// - Visual 4-panel matched-seed causal strip + full 13-condition Round 1 Option A/B & Gate G9 table
//   + 3-seed held-out Gate G9 statistical ensemble.
// - Measured CPU / Apple Metal / RTX 4090 CUDA throughput, Gate G4 parity, and honest residuals
//   (including the long-horizon frugal-grazer transition and remaining gap to Neural-Kimchi-4B).

import { useState } from "react";

import { CopyCommand } from "@/components/copy-command";
import { Reticle } from "@/components/franken";
import { Reveal } from "@/components/reveal";
import { WatchFilm } from "@/components/watch-film";
import {
  type V4ControlRow,
  filmNotes,
  v4Controls,
  v4G9Ensemble,
  v4Hardware,
  v4Mechanisms,
  v4Residuals,
} from "@/lib/content";
import { type V3Still, v4Stills } from "@/lib/media";
import { cn, grouped } from "@/lib/utils";

const v4ById = (id: string): V3Still => {
  const found = v4Stills.stills.find((still) => still.id === id);
  if (!found) throw new Error(`lib/v4-stills.json has no still ${id}`);
  return found;
};

/** Interactive 512² Giant trajectory + 300k Clonal Differentiation proof (`a_eff` vs `a_base` vs `protease`). */
export function V4FlagshipPanels() {
  const [giantView, setGiantView] = useState<"50k" | "100k" | "200k">("100k");
  const [clonalView, setClonalView] = useState<"expressed" | "genome" | "protease">("expressed");

  const giantStill = v4ById(
    giantView === "50k"
      ? "v4-giant-50k-wide"
      : giantView === "100k"
        ? "v4-giant-100k-wave"
        : "v4-giant-200k-macro",
  );
  const clonalStill = v4ById(
    clonalView === "expressed"
      ? "v4-pred-300k-expressed"
      : clonalView === "genome"
        ? "v4-pred-300k-genome"
        : "v4-pred-50k-protease",
  );

  return (
    <div className="grid grid-cols-1 gap-5 lg:grid-cols-2">
      {/* Panel 1: 512² Giant Matchboard 250,000-tick evolution */}
      <Reveal delay={0}>
        <article className="panel relative flex h-full flex-col overflow-hidden rounded-[1.75rem]">
          <div className="relative aspect-square overflow-hidden bg-black">
            <a
              href={giantStill.src}
              className="focus-inset block h-full w-full"
              aria-label={`${giantStill.label}, ${grouped(giantStill.live)} alive: open the ${giantStill.width} × ${giantStill.height} still`}
            >
              {/* eslint-disable-next-line @next/next/no-img-element -- static export; manifest verifies SHA-256 */}
              <img
                src={giantStill.src}
                width={giantStill.width}
                height={giantStill.height}
                loading="lazy"
                decoding="async"
                alt={`${giantStill.label}: ${giantStill.caption}`}
                className="h-full w-full object-cover"
              />
            </a>
            <Reticle inset={10} size={14} />
            <span className="pointer-events-none absolute top-3 left-3 rounded-full border border-white/10 bg-black/70 px-2.5 py-1 font-mono text-[10px] font-bold tracking-[0.12em] text-white uppercase backdrop-blur-md">
              512² · 250k ticks
            </span>
            <div
              role="group"
              aria-label="512² Giant Matchboard epoch view"
              className="absolute top-3 right-3 inline-flex rounded-xl border border-white/15 bg-black/75 p-0.5 backdrop-blur-md"
            >
              {(
                [
                  ["50k", "50k 1×"],
                  ["100k", "100k wave"],
                  ["200k", "200k 5×"],
                ] as const
              ).map(([mode, text]) => (
                <button
                  key={mode}
                  type="button"
                  aria-pressed={giantView === mode}
                  onClick={() => setGiantView(mode)}
                  className={cn(
                    "min-h-8 rounded-lg px-2.5 font-mono text-[11px] font-bold transition-colors focus-visible:ring-2 focus-visible:ring-green-400 focus-visible:outline-none",
                    giantView === mode ? "bg-green-500 text-black" : "text-slate-300 hover:text-white",
                  )}
                >
                  {text}
                </button>
              ))}
            </div>
            <span className="pointer-events-none absolute bottom-3 left-3 rounded-full border border-white/10 bg-black/70 px-2.5 py-1 font-mono text-[10px] tracking-[0.12em] text-green-200 uppercase backdrop-blur-md">
              tick {grouped(giantStill.tick)} · {grouped(giantStill.live)} alive · {giantStill.zoom}×
            </span>
          </div>
          <div className="flex flex-1 flex-col p-6 sm:p-7">
            <div className="flex flex-wrap items-baseline justify-between gap-2">
              <h3 className="text-2xl font-extrabold tracking-tight text-white">512² Giant Matchboard</h3>
              <code className="text-[11px] text-green-300/80">presets/matchboard-giant-v4.toml</code>
            </div>
            <p className="mt-3 text-[15px] leading-relaxed text-slate-300">
              A 250,000-tick open-ocean evolution on a 512² 24-plane field with 2× C¹ TSC subgrid pure-field sterics
              (INV-08): continent-scale coral archipelagos at 50k, a sweeping cyan-and-gold predatory crest at 100k, and
              199,967 live independent 2-layer brains by tick 250,000.
            </p>
            <p className="mt-2 text-[13px] leading-relaxed text-slate-400">{giantStill.caption}</p>
            <ul className="mt-4 flex flex-wrap gap-1.5">
              {[
                "128 → 32 → 24 → 48 + E_reg (6,184 F16)",
                "2× subgrid C¹ TSC sterics (INV-08)",
                "0 capacity-refused births",
                "104.3 tps @ 200k orgs on 1× 4090",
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
                <dt className="text-[11px] leading-tight text-slate-500">Alive at 250k</dt>
                <dd className="mt-1 text-2xl font-extrabold tracking-tight text-white tabular-nums">199,967</dd>
                <dd className="mt-0.5 text-[11px] text-slate-500">org E 2.6× field E</dd>
              </div>
              <div className="min-w-0">
                <dt className="text-[11px] leading-tight text-slate-500">RMS vorticity</dt>
                <dd className="mt-1 text-2xl font-extrabold tracking-tight text-white tabular-nums">0.763</dd>
                <dd className="mt-0.5 text-[11px] text-slate-500">lytic 308 E/tick</dd>
              </div>
              <div className="min-w-0">
                <dt className="text-[11px] leading-tight text-slate-500">Clonal shift</dt>
                <dd className="mt-1 text-2xl font-extrabold tracking-tight text-white tabular-nums">0.417</dd>
                <dd className="mt-0.5 text-[11px] text-slate-500">mean ‖a_eff − a_base‖</dd>
              </div>
            </dl>
            <div className="mt-auto flex flex-wrap items-center gap-x-4 gap-y-2 pt-6">
              <WatchFilm id="v4-genesis" label={`Watch ${filmNotes["v4-genesis"]?.tab ?? "V4 · Genesis"} (4K60)`} />
              <p className="min-w-0 flex-1 basis-52 text-[12px] leading-snug text-slate-500">
                4K60 open-ocean rings &amp; branching coral with 11.25 s whole-world 1× dwell before 3.6× and 6× macro zooms.
              </p>
            </div>
          </div>
        </article>
      </Reveal>

      {/* Panel 2: 300,000-tick Clonal Epigenetic Differentiation proof */}
      <Reveal delay={0.08}>
        <article className="panel relative flex h-full flex-col overflow-hidden rounded-[1.75rem]">
          <div className="relative aspect-square overflow-hidden bg-black">
            <a
              href={clonalStill.src}
              className="focus-inset block h-full w-full"
              aria-label={`${clonalStill.label}, ${grouped(clonalStill.live)} alive: open the ${clonalStill.width} × ${clonalStill.height} still`}
            >
              {/* eslint-disable-next-line @next/next/no-img-element -- static export; manifest verifies SHA-256 */}
              <img
                src={clonalStill.src}
                width={clonalStill.width}
                height={clonalStill.height}
                loading="lazy"
                decoding="async"
                alt={`${clonalStill.label}: ${clonalStill.caption}`}
                className="h-full w-full object-cover"
              />
            </a>
            <Reticle inset={10} size={14} />
            <span className="pointer-events-none absolute top-3 left-3 rounded-full border border-white/10 bg-black/70 px-2.5 py-1 font-mono text-[10px] font-bold tracking-[0.12em] text-white uppercase backdrop-blur-md">
              Clonal GRN · 300k
            </span>
            <div
              role="group"
              aria-label="Clonal differentiation color view"
              className="absolute top-3 right-3 inline-flex rounded-xl border border-white/15 bg-black/75 p-0.5 backdrop-blur-md"
            >
              {(
                [
                  ["expressed", "Expressed a_eff"],
                  ["genome", "Genome a_base"],
                  ["protease", "Protease L"],
                ] as const
              ).map(([mode, text]) => (
                <button
                  key={mode}
                  type="button"
                  aria-pressed={clonalView === mode}
                  onClick={() => setClonalView(mode)}
                  className={cn(
                    "min-h-8 rounded-lg px-2.5 font-mono text-[11px] font-bold transition-colors focus-visible:ring-2 focus-visible:ring-green-400 focus-visible:outline-none",
                    clonalView === mode
                      ? mode === "expressed"
                        ? "bg-green-500 text-black"
                        : mode === "genome"
                          ? "bg-cyan-400 text-black"
                          : "bg-fuchsia-400 text-black"
                      : "text-slate-300 hover:text-white",
                  )}
                >
                  {text}
                </button>
              ))}
            </div>
            <span className="pointer-events-none absolute bottom-3 left-3 rounded-full border border-white/10 bg-black/70 px-2.5 py-1 font-mono text-[10px] tracking-[0.12em] text-green-200 uppercase backdrop-blur-md">
              tick {grouped(clonalStill.tick)} · {grouped(clonalStill.live)} alive · {clonalStill.zoom}×
            </span>
          </div>
          <div className="flex flex-1 flex-col p-6 sm:p-7">
            <div className="flex flex-wrap items-baseline justify-between gap-2">
              <h3 className="text-2xl font-extrabold tracking-tight text-white">Clonal Differentiation &amp; Protease</h3>
              <code className="text-[11px] text-green-300/80">presets/predation-rings-v4.toml</code>
            </div>
            <p className="mt-3 text-[15px] leading-relaxed text-slate-300">
              Toggle <strong>Expressed a_eff</strong> against <strong>Genome a_base</strong> at identical cell
              coordinates at tick 300,000: genetically solid-violet clones have actively paid ATP (
              <code>Flow::Remodeling</code>) to express deep sapphire-blue chemistry via their evolved{" "}
              <code>E_reg[8×8]</code> regulatory matrix.
            </p>
            <p className="mt-2 text-[13px] leading-relaxed text-slate-400">{clonalStill.caption}</p>
            <ul className="mt-4 flex flex-wrap gap-1.5">
              {[
                "Deep brain: 128 → 48 → 32 → 48 + E_reg (9,408 F16)",
                "a_eff = norm(a_base + α·E_reg·h)",
                "Paid remodeling & protease lysis",
                "396 tps on 1× RTX 4090",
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
                <dt className="text-[11px] leading-tight text-slate-500">‖a_eff − a_base‖</dt>
                <dd className="mt-1 text-2xl font-extrabold tracking-tight text-white tabular-nums">0.487</dd>
                <dd className="mt-0.5 text-[11px] text-slate-500">peaked 0.506 @ 275k</dd>
              </div>
              <div className="min-w-0">
                <dt className="text-[11px] leading-tight text-slate-500">Remodeling</dt>
                <dd className="mt-1 text-2xl font-extrabold tracking-tight text-white tabular-nums">5.1×</dd>
                <dd className="mt-0.5 text-[11px] text-slate-500">0.052 → 0.264 E/tick</dd>
              </div>
              <div className="min-w-0">
                <dt className="text-[11px] leading-tight text-slate-500">Anchor / Imm</dt>
                <dd className="mt-1 text-2xl font-extrabold tracking-tight text-white tabular-nums">0.54 / 0.36</dd>
                <dd className="mt-0.5 text-[11px] text-slate-500">evolved from 0.50 / 0.50</dd>
              </div>
            </dl>
            <div className="mt-auto flex flex-wrap items-center gap-x-4 gap-y-2 pt-6">
              <WatchFilm
                id="v4-predation"
                label={`Watch ${filmNotes["v4-predation"]?.tab ?? "V4 · Predation"} (4K60)`}
              />
              <WatchFilm
                id="v4-chambers"
                label={`Watch ${filmNotes["v4-chambers"]?.tab ?? "V4 · Chambers"} (4K60)`}
              />
            </div>
          </div>
        </article>
      </Reveal>
    </div>
  );
}

/** Interactive Option A vs Option B switchboard for V4's 7 first-principles physics modules. */
export function V4Switchboard() {
  const [choice, setChoice] = useState<Record<string, "A" | "B">>(() =>
    Object.fromEntries(v4Mechanisms.map((m) => [m.id, "A"])),
  );

  const abFlags = v4Mechanisms
    .map((m) => `--ab ${m.key}=${(choice[m.id] ?? "A") === "A" ? m.optionA.value : m.optionB.value}`)
    .join(" ");
  const cmd = `cargo run --release -p flife-cli -- v4 run presets/predation-rings-v4.toml --backend metal --ticks 40000 ${abFlags}`;

  return (
    <div className="space-y-5">
      <div className="grid grid-cols-1 gap-4 md:grid-cols-2 xl:grid-cols-3">
        {v4Mechanisms.map((mech) => {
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
        comment="Composed from your V4 Option A / Option B picks above (supports --backend cpu, --backend metal, or init-ckpt handoff to Dual RTX 4090 CUDA)"
        command={cmd}
      />
    </div>
  );
}

const V4_BAR: Record<V4ControlRow["kind"], string> = {
  treatment: "bg-green-400",
  control: "bg-rose-400/80",
  ablation: "bg-cyan-400/75",
};

/** Visual 4-panel matched-seed A/B & G9 proof + full 13-condition Round 1 table + 3-seed G9 ensemble. */
export function V4CausalStrip() {
  const visualRows = v4Controls.filter((row) => row.stillId);
  const maxProt = Math.max(...v4Controls.map((row) => row.proteaseMass), 1);

  return (
    <div className="space-y-6">
      <div className="grid grid-cols-1 gap-4 sm:grid-cols-2 xl:grid-cols-4">
        {visualRows.map((row) => {
          const still = v4ById(row.stillId!);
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
          <span className="text-base font-bold text-white">
            All thirteen matched V4 Option A/B &amp; Gate G9 conditions at tick 40,000
          </span>
          <span className="font-mono text-[10.5px] text-slate-500">
            256² · 16,384 founders · seed 40902 · identical tick-0 SHA-256 · bars show protease hunting mass
          </span>
        </figcaption>
        <ul className="mt-5 space-y-3">
          {v4Controls.map((row) => (
            <li
              key={row.id}
              className="grid grid-cols-1 gap-x-4 gap-y-1.5 border-t border-white/[0.05] pt-3 first:border-t-0 first:pt-0 lg:grid-cols-[13.5rem_minmax(0,1fr)_16rem] lg:items-center"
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
                      className={cn("absolute inset-y-0 left-0 rounded-full", V4_BAR[row.kind])}
                      style={{
                        width: row.proteaseMass <= 0 ? "0.6%" : `${Math.max(2, (row.proteaseMass / maxProt) * 100)}%`,
                      }}
                    />
                  </span>
                  <span className="w-16 shrink-0 text-right font-mono text-xs font-bold text-slate-200 tabular-nums">
                    L {row.proteaseMass.toFixed(1)}
                  </span>
                </div>
                <p className="mt-1 text-[12px] leading-snug text-slate-400">{row.note}</p>
              </div>
              <div className="flex flex-wrap gap-x-3 gap-y-0.5 font-mono text-[11px] text-slate-400 tabular-nums lg:justify-end">
                <span>pop {grouped(row.live)}</span>
                <span>Δa {row.epiDiv.toFixed(3)}</span>
                <span>vort {row.rmsVort.toFixed(2)}</span>
              </div>
            </li>
          ))}
        </ul>
      </figure>

      {/* Multi-seed Gate G9 Ensemble table */}
      <figure className="panel rounded-[1.75rem] p-6 sm:p-7">
        <figcaption className="flex flex-wrap items-baseline justify-between gap-2">
          <span className="text-base font-bold text-white">
            Gate G9 held-out 3-seed ensemble (calibrated V4, seeds 40902 · 40903 · 40904, tick 30,000)
          </span>
          <span className="font-mono text-[10.5px] text-slate-500">
            12 matched runs · 0 capacity-refused births
          </span>
        </figcaption>
        <div className="mt-4 overflow-x-auto">
          <table className="w-full min-w-[36rem] border-collapse text-left text-sm">
            <thead>
              <tr className="border-b border-white/10 font-mono text-[10.5px] tracking-[0.14em] text-slate-500 uppercase">
                <th className="py-2 pr-4 font-medium">Model variant</th>
                <th className="py-2 pr-4 font-medium">Mean pop (3 seeds)</th>
                <th className="py-2 pr-4 font-medium">Mean org E</th>
                <th className="py-2 pr-4 font-medium">Mean ‖a_eff − a_base‖</th>
                <th className="py-2 font-medium">Seed consistency</th>
              </tr>
            </thead>
            <tbody>
              {v4G9Ensemble.map((row) => (
                <tr key={row.model} className="border-b border-white/[0.05] last:border-b-0">
                  <td className="py-3 pr-4 font-semibold text-white">{row.model}</td>
                  <td className="py-3 pr-4 font-mono text-xs text-green-300 tabular-nums">{row.meanPop}</td>
                  <td className="py-3 pr-4 font-mono text-xs text-slate-200 tabular-nums">{row.meanOrgE}</td>
                  <td className="py-3 pr-4 font-mono text-xs text-cyan-300 tabular-nums">{row.meanEpiDiv}</td>
                  <td className="py-3 text-xs text-slate-400">{row.note}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </figure>
    </div>
  );
}

/** Measured V4 CPU / Metal / RTX 4090 CUDA throughput, Gate G4 parity, and brutally honest V4 residuals. */
export function V4HardwareAndResiduals() {
  const chamberRings = v4ById("v4-chambers-rings");

  return (
    <div className="space-y-6">
      <div className="panel rounded-[1.75rem] p-6 sm:p-7">
        <div className="flex flex-wrap items-baseline justify-between gap-2">
          <h3 className="text-lg font-extrabold text-white">
            Measured Version 4 throughput &amp; Gate G4 parity (Reference CPU · M5 Ultra Metal · RTX 4090 CUDA)
          </h3>
          <span className="font-mono text-[11px] text-green-300/85">
            Gate G4: 1.51e-6 rel energy diff · 0 memcheck errors · 5.1e-10 CPU-resume INV-03
          </span>
        </div>
        <div className="mt-4 overflow-x-auto">
          <table className="w-full min-w-[40rem] border-collapse text-left text-sm">
            <thead>
              <tr className="border-b border-white/10 font-mono text-[10.5px] tracking-[0.14em] text-slate-500 uppercase">
                <th className="py-2 pr-4 font-medium">Workload</th>
                <th className="py-2 pr-4 font-medium">Apple M5 Ultra Metal</th>
                <th className="py-2 pr-4 font-medium">1× RTX 4090 CUDA</th>
                <th className="py-2 pr-4 font-medium">2× RTX 4090 / Parallel</th>
                <th className="py-2 font-medium">Notes</th>
              </tr>
            </thead>
            <tbody>
              {v4Hardware.map((row) => (
                <tr key={row.scale} className="border-b border-white/[0.05] last:border-b-0">
                  <td className="py-3 pr-4 font-medium text-white">{row.scale}</td>
                  <td className="py-3 pr-4 font-mono text-xs text-slate-300 tabular-nums">{row.metal}</td>
                  <td className="py-3 pr-4 font-mono text-xs text-green-300 tabular-nums">{row.cuda1}</td>
                  <td className="py-3 pr-4 font-mono text-xs font-bold text-cyan-300 tabular-nums">{row.cuda2}</td>
                  <td className="py-3 text-xs text-slate-400">{row.note}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </div>

      <div className="grid grid-cols-1 gap-5 lg:grid-cols-[minmax(0,0.42fr)_minmax(0,0.58fr)]">
        <figure className="panel relative flex flex-col overflow-hidden rounded-[1.5rem]">
          <a
            href={chamberRings.src}
            className="focus-inset relative block aspect-square bg-black"
            aria-label={`${chamberRings.label}: open full still`}
          >
            {/* eslint-disable-next-line @next/next/no-img-element -- static export; manifest verifies SHA-256 */}
            <img
              src={chamberRings.src}
              width={chamberRings.width}
              height={chamberRings.height}
              loading="lazy"
              decoding="async"
              alt={`${chamberRings.label}: ${chamberRings.caption}`}
              className="h-full w-full object-cover"
            />
            <Reticle inset={8} size={12} />
            <span className="pointer-events-none absolute bottom-3 left-3 rounded-full border border-white/10 bg-black/70 px-2.5 py-1 font-mono text-[10px] tracking-[0.12em] text-green-200 uppercase backdrop-blur-md">
              tick {grouped(chamberRings.tick)} · {grouped(chamberRings.live)} alive
            </span>
          </a>
          <figcaption className="p-4">
            <span className="text-[14px] font-bold text-white">{chamberRings.label}</span>
            <p className="mt-1.5 text-[12.5px] leading-relaxed text-slate-400">{chamberRings.caption}</p>
          </figcaption>
        </figure>

        <div className="grid grid-cols-1 gap-4 sm:grid-cols-2">
          {v4Residuals.map((item) => (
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
    </div>
  );
}
