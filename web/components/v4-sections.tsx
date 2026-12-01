"use client";

// The Version 4 (`field-ecology-v4`) chapter's interactive panels:
// - 1024×1024 Giant Matchboard trajectory (10k -> 60k 1× -> 60k 8× macro, 395,162 live cells)
//   and 100,000-tick Clonal Epigenetic Differentiation & Trophic Anatomy toggle
//   (`expressed c_eff(h)` vs `inherited genome c_base` vs `trophic armor/bite`), plus 4×4 chambers.
// - Interactive 7-mechanism biophysical switchboard composing real `flife v4 run --ab ...` commands.
// - Visual 4-panel matched-seed causal strip + full 9-condition matched-seed ablation table
//   + 3-seed held-out Gate G9 statistical ensemble (seeds 401, 402, 403).
// - Measured CPU / Apple M5 Ultra Metal / 1× & 2× RTX 4090 CUDA throughput, 3-way Gate G4 parity,
//   and honest scientific residuals.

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

/** Interactive 1024×1024 Giant Matchboard trajectory + 100k Clonal Differentiation & Trophic toggle. */
export function V4FlagshipPanels() {
  const [giantView, setGiantView] = useState<"10k" | "60k" | "macro">("macro");
  const [clonalView, setClonalView] = useState<"expressed" | "genome" | "trophic">("expressed");

  const giantStill = v4ById(
    giantView === "10k"
      ? "v4-giant-10k-wide"
      : giantView === "60k"
        ? "v4-giant-60k-wide"
        : "v4-giant-60k-macro",
  );
  const clonalStill = v4ById(
    clonalView === "expressed"
      ? "v4-clonal-expressed"
      : clonalView === "genome"
        ? "v4-clonal-genome"
        : "v4-clonal-trophic",
  );

  return (
    <div className="grid grid-cols-1 gap-5 lg:grid-cols-2">
      {/* Panel 1: 1024×1024 Giant Matchboard 395,162-cell evolution */}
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
              1024² · 395k cells
            </span>
            <div
              role="group"
              aria-label="1024×1024 Giant Matchboard epoch view"
              className="absolute top-3 right-3 inline-flex rounded-xl border border-white/15 bg-black/75 p-0.5 backdrop-blur-md"
            >
              {(
                [
                  ["10k", "10k 1×"],
                  ["60k", "60k 1×"],
                  ["macro", "60k 8×"],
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
              <h3 className="text-2xl font-extrabold tracking-tight text-white">1024² Giant Matchboard</h3>
              <code className="text-[11px] text-green-300/80">presets/matchboard-giant-v4.toml</code>
            </div>
            <p className="mt-3 text-[15px] leading-relaxed text-slate-300">
              A 60,000-tick open-ocean evolution across a 1024×1024 lean ocean (512² 7-plane field): 4,096 founders
              self-organize into 395,162 live independent cellular brains (peaking at 468,968 across 194 surviving
              lineages, 99.60% obligately multicellular) with zero solitary plankton dust.
            </p>
            <p className="mt-2 text-[13px] leading-relaxed text-slate-400">{giantStill.caption}</p>
            <ul className="mt-4 flex flex-wrap gap-1.5">
              {[
                "28 → 16 → 16 + E_reg (752 F16 / cell)",
                "Ruelle-stable cadherin solids (Newton 3rd law)",
                "0 capacity-refused births",
                "270.7 tps M5 Ultra Metal · 165.2 tps 1× 4090",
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
                <dt className="text-[11px] leading-tight text-slate-500">Alive at 60k</dt>
                <dd className="mt-1 text-2xl font-extrabold tracking-tight text-white tabular-nums">395,162</dd>
                <dd className="mt-0.5 text-[11px] text-slate-500">peak 468,968 · 194 lin</dd>
              </div>
              <div className="min-w-0">
                <dt className="text-[11px] leading-tight text-slate-500">Clustered</dt>
                <dd className="mt-1 text-2xl font-extrabold tracking-tight text-white tabular-nums">99.6%</dd>
                <dd className="mt-0.5 text-[11px] text-slate-500">gap 1,920 · pred 153</dd>
              </div>
              <div className="min-w-0">
                <dt className="text-[11px] leading-tight text-slate-500">Clonal shift</dt>
                <dd className="mt-1 text-2xl font-extrabold tracking-tight text-white tabular-nums">0.599</dd>
                <dd className="mt-0.5 text-[11px] text-slate-500">mean ‖c_eff − c_base‖</dd>
              </div>
            </dl>
            <div className="mt-auto flex flex-wrap items-center gap-x-4 gap-y-2 pt-6">
              <WatchFilm id="v4-genesis" label={`Watch ${filmNotes["v4-genesis"]?.tab ?? "V4 · Genesis"} (4K60)`} />
              <p className="min-w-0 flex-1 basis-52 text-[12px] leading-snug text-slate-500">
                4K60 open-ocean multicellular biosphere with 10.5 s whole-world 1× dwell before 4.5× and 12.5× 3D
                darkfield microscope zooms.
              </p>
            </div>
          </div>
        </article>
      </Reveal>

      {/* Panel 2: 100,000-tick Clonal Epigenetic Differentiation & Trophic Anatomy proof */}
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
              Clonal GRN · 41.8k
            </span>
            <div
              role="group"
              aria-label="Clonal differentiation color view"
              className="absolute top-3 right-3 inline-flex rounded-xl border border-white/15 bg-black/75 p-0.5 backdrop-blur-md"
            >
              {(
                [
                  ["expressed", "Expressed c_eff"],
                  ["genome", "Genome c_base"],
                  ["trophic", "Armor / Bite"],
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
                          : "bg-amber-400 text-black"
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
              <h3 className="text-2xl font-extrabold tracking-tight text-white">Clonal Differentiation &amp; Trophics</h3>
              <code className="text-[11px] text-green-300/80">presets/genesis-v4.toml</code>
            </div>
            <p className="mt-3 text-[15px] leading-relaxed text-slate-300">
              Toggle <strong>Expressed c_eff</strong> against <strong>Genome c_base</strong> and{" "}
              <strong>Armor / Bite</strong> at identical tick-41,800 cell coordinates: one genetically uniform
              ruby-coral clone expresses royal-violet, turquoise, and crimson organs via its evolved{" "}
              <code>E_reg[4×4]</code> matrix and gap-junction bioelectric <code>h</code> diffusion while genetic MHC
              self-recognition prevents autoimmune cannibalism.
            </p>
            <p className="mt-2 text-[13px] leading-relaxed text-slate-400">{clonalStill.caption}</p>
            <ul className="mt-4 flex flex-wrap gap-1.5">
              {[
                "c_eff = norm(c_base + α·E_reg·h)",
                "Genetic MHC self/non-self predation",
                "Gap-junction ATP & bioelectric h",
                "451 tps 1× 4090 · 379 tps M5 Ultra Metal",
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
                <dt className="text-[11px] leading-tight text-slate-500">‖c_eff − c_base‖</dt>
                <dd className="mt-1 text-2xl font-extrabold tracking-tight text-white tabular-nums">0.806</dd>
                <dd className="mt-0.5 text-[11px] text-slate-500">0.802 in chambers</dd>
              </div>
              <div className="min-w-0">
                <dt className="text-[11px] leading-tight text-slate-500">Predation / Gap</dt>
                <dd className="mt-1 text-2xl font-extrabold tracking-tight text-white tabular-nums">2.2k / 123k</dd>
                <dd className="mt-0.5 text-[11px] text-slate-500">conserved E / tick</dd>
              </div>
              <div className="min-w-0">
                <dt className="text-[11px] leading-tight text-slate-500">Clustered</dt>
                <dd className="mt-1 text-2xl font-extrabold tracking-tight text-white tabular-nums">99.8%</dd>
                <dd className="mt-0.5 text-[11px] text-slate-500">mean speed 8.05</dd>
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

/** Interactive Option A vs Option B switchboard for V4's 7 first-principles biophysical laws. */
export function V4Switchboard() {
  const [choice, setChoice] = useState<Record<string, "A" | "B">>(() =>
    Object.fromEntries(v4Mechanisms.map((m) => [m.id, "A"])),
  );

  const abFlags = v4Mechanisms
    .map((m) => `--ab ${m.key}=${(choice[m.id] ?? "A") === "A" ? m.optionA.value : m.optionB.value}`)
    .join(" ");
  const cmd = `cargo run --release -p flife-cli -- v4 run presets/genesis-v4.toml --backend metal --ticks 50000 ${abFlags}`;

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
        comment="Composed from your V4 biophysical picks above (runs on --backend cpu, --backend metal, or Checkpoint v6 handoff to RTX 4090 CUDA)"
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

/** Visual 4-panel matched-seed causal strip + full matched-seed ablation table + 3-seed G9 ensemble. */
export function V4CausalStrip() {
  const visualRows = v4Controls.filter((row) => row.stillId);
  const maxPred = Math.max(...v4Controls.map((row) => row.predationFlow), 1);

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
            Matched-seed causal ablations &amp; Gate G9 controls at tick 50,000
          </span>
          <span className="font-mono text-[10.5px] text-slate-500">
            512×512 · 1,024 founders · seed 401 · identical tick-0 SHA-256 335f5778… · bars show contact predation flow
          </span>
        </figcaption>
        <ul className="mt-5 space-y-3">
          {v4Controls.map((row) => (
            <li
              key={row.id}
              className="grid grid-cols-1 gap-x-4 gap-y-1.5 border-t border-white/[0.05] pt-3 first:border-t-0 first:pt-0 lg:grid-cols-[13.5rem_minmax(0,1fr)_17rem] lg:items-center"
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
                        width: row.predationFlow <= 0 ? "0.6%" : `${Math.max(2, (row.predationFlow / maxPred) * 100)}%`,
                      }}
                    />
                  </span>
                  <span className="w-20 shrink-0 text-right font-mono text-xs font-bold text-slate-200 tabular-nums">
                    pred {row.predationFlow.toFixed(1)}
                  </span>
                </div>
                <p className="mt-1 text-[12px] leading-snug text-slate-400">{row.note}</p>
              </div>
              <div className="flex flex-wrap gap-x-3 gap-y-0.5 font-mono text-[11px] text-slate-400 tabular-nums lg:justify-end">
                <span>pop {grouped(row.live)}</span>
                <span>spd {row.meanSpeed.toFixed(2)}</span>
                <span>Δc {row.epiDiv.toFixed(3)}</span>
              </div>
            </li>
          ))}
        </ul>
      </figure>

      {/* Multi-seed Gate G9 Ensemble table */}
      <figure className="panel rounded-[1.75rem] p-6 sm:p-7">
        <figcaption className="flex flex-wrap items-baseline justify-between gap-2">
          <span className="text-base font-bold text-white">
            Gate G9 held-out 3-seed ensemble (genesis-v4, seeds 401 · 402 · 403, tick 50,000)
          </span>
          <span className="font-mono text-[10.5px] text-slate-500">
            10 matched runs · 0 capacity-refused births · Ecological claim
          </span>
        </figcaption>
        <div className="mt-4 overflow-x-auto">
          <table className="w-full min-w-[38rem] border-collapse text-left text-sm">
            <thead>
              <tr className="border-b border-white/10 font-mono text-[10.5px] tracking-[0.14em] text-slate-500 uppercase">
                <th className="py-2 pr-4 font-medium">Model variant</th>
                <th className="py-2 pr-4 font-medium">Mean pop (3 seeds)</th>
                <th className="py-2 pr-4 font-medium">Mean speed / pred</th>
                <th className="py-2 pr-4 font-medium">Mean ‖c_eff − c_base‖</th>
                <th className="py-2 font-medium">Seed consistency</th>
              </tr>
            </thead>
            <tbody>
              {v4G9Ensemble.map((row) => (
                <tr key={row.model} className="border-b border-white/[0.05] last:border-b-0">
                  <td className="py-3 pr-4 font-semibold text-white">{row.model}</td>
                  <td className="py-3 pr-4 font-mono text-xs text-green-300 tabular-nums">{row.meanPop}</td>
                  <td className="py-3 pr-4 font-mono text-xs text-slate-200 tabular-nums">{row.meanSpeedPred}</td>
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

/** Measured V4 CPU / Metal / RTX 4090 CUDA throughput, Gate G4 parity, and honest residuals. */
export function V4HardwareAndResiduals() {
  const chambersStill = v4ById("v4-chambers-allopatric");

  return (
    <div className="space-y-6">
      <div className="panel rounded-[1.75rem] p-6 sm:p-7">
        <div className="flex flex-wrap items-baseline justify-between gap-2">
          <h3 className="text-lg font-extrabold text-white">
            Measured Version 4 throughput &amp; 3-way Gate G4 parity (CPU · M5 Ultra Metal · RTX 4090 CUDA)
          </h3>
          <span className="font-mono text-[11px] text-green-300/85">
            Gate G4: 5–55 ppb Metal↔CUDA · 1.7e-5 CPU↔GPU · 0 memcheck errors · 5.0e-11 CPU-resume INV-03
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
            href={chambersStill.src}
            className="focus-inset relative block aspect-square bg-black"
            aria-label={`${chambersStill.label}: open full still`}
          >
            {/* eslint-disable-next-line @next/next/no-img-element -- static export; manifest verifies SHA-256 */}
            <img
              src={chambersStill.src}
              width={chambersStill.width}
              height={chambersStill.height}
              loading="lazy"
              decoding="async"
              alt={`${chambersStill.label}: ${chambersStill.caption}`}
              className="h-full w-full object-cover"
            />
            <Reticle inset={8} size={12} />
            <span className="pointer-events-none absolute bottom-3 left-3 rounded-full border border-white/10 bg-black/70 px-2.5 py-1 font-mono text-[10px] tracking-[0.12em] text-green-200 uppercase backdrop-blur-md">
              tick {grouped(chambersStill.tick)} · {grouped(chambersStill.live)} alive · {chambersStill.zoom}×
            </span>
          </a>
          <figcaption className="p-4">
            <span className="text-[14px] font-bold text-white">{chambersStill.label}</span>
            <p className="mt-1.5 text-[12.5px] leading-relaxed text-slate-400">{chambersStill.caption}</p>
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
