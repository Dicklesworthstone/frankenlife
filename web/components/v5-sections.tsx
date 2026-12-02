"use client";

// The Version 5 (`field-ecology-v5`) chapter's interactive panels:
// - Flagship 100k-tick darkfield showcase:
//     Panel 1: Genesis open-ocean biomorphs (1× wide / 14× darkfield reef) + Chambers 2×2 allopatric rooms (1× / 5.5× doorway)
//     Panel 2: Pelagic gravity swimmers & clonal organ proof (1× / 22× expressed c_eff / 22× genome c_base / 22× Pareto role)
// - Interactive 6-axis biophysical switchboard composing real `flife v5 run --ab ...` commands.
// - Paired 60,000-tick Brenner causal ablation strip (`full` vs `fixed-controller` vs `bonds=off` vs `far-vision=off`).
// - Measured Apple M5 Ultra Metal 3.0 throughput, CPU↔Metal Gate G4 parity, and honest scientific residuals.

import { useState } from "react";

import { CopyCommand } from "@/components/copy-command";
import { Reticle } from "@/components/franken";
import { Reveal } from "@/components/reveal";
import { WatchFilm } from "@/components/watch-film";
import {
  type V5ControlRow,
  filmNotes,
  v5Controls,
  v5Hardware,
  v5Mechanisms,
  v5Residuals,
} from "@/lib/content";
import { type V3Still, v5Stills } from "@/lib/media";
import { cn, grouped } from "@/lib/utils";

const v5ById = (id: string): V3Still => {
  const found = v5Stills.stills.find((still) => still.id === id);
  if (!found) throw new Error(`lib/v5-stills.json has no still ${id}`);
  return found;
};

/** Interactive 100,000-tick V5 darkfield flagship panels: Genesis & Chambers + Pelagic clonal organ toggle. */
export function V5FlagshipPanels() {
  const [genesisView, setGenesisView] = useState<"wide" | "macro" | "chambers-wide" | "chambers-door">("wide");
  const [pelagicView, setPelagicView] = useState<"expressed" | "genome" | "role" | "wide">("expressed");

  const leftStill = v5ById(
    genesisView === "wide"
      ? "v5-genesis-wide"
      : genesisView === "macro"
        ? "v5-genesis-macro"
        : genesisView === "chambers-wide"
          ? "v5-chambers-wide"
          : "v5-chambers-corridor",
  );
  const rightStill = v5ById(
    pelagicView === "wide"
      ? "v5-pelagic-wide"
      : pelagicView === "expressed"
        ? "v5-pelagic-micro-expressed"
        : pelagicView === "genome"
          ? "v5-pelagic-micro-genome"
          : "v5-pelagic-micro-role",
  );

  return (
    <div className="grid grid-cols-1 gap-5 lg:grid-cols-2">
      {/* Panel 1: Genesis & Chambers 100k articulated darkfield worlds */}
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
            <span className="pointer-events-none absolute top-3 left-3 rounded-full border border-white/10 bg-black/75 px-2.5 py-1 font-mono text-[10px] font-bold tracking-[0.12em] text-lime-200 uppercase backdrop-blur-md">
              768² · 100k ticks
            </span>
            <div
              role="group"
              aria-label="Genesis and Chambers 100k view"
              className="absolute top-3 right-3 inline-flex rounded-xl border border-white/15 bg-black/75 p-0.5 backdrop-blur-md"
            >
              {(
                [
                  ["wide", "Genesis 1×"],
                  ["macro", "14×"],
                  ["chambers-wide", "Rooms 1×"],
                  ["chambers-door", "Door 5.5×"],
                ] as const
              ).map(([mode, text]) => (
                <button
                  key={mode}
                  type="button"
                  aria-pressed={genesisView === mode}
                  onClick={() => setGenesisView(mode)}
                  className={cn(
                    "min-h-8 rounded-lg px-2 font-mono text-[10.5px] font-bold transition-colors focus-visible:ring-2 focus-visible:ring-lime-400 focus-visible:outline-none",
                    genesisView === mode ? "bg-lime-400 text-black" : "text-slate-300 hover:text-white",
                  )}
                >
                  {text}
                </button>
              ))}
            </div>
            <span className="pointer-events-none absolute bottom-3 left-3 rounded-full border border-white/10 bg-black/75 px-2.5 py-1 font-mono text-[10px] tracking-[0.12em] text-lime-200 uppercase backdrop-blur-md">
              tick {grouped(leftStill.tick)} · {grouped(leftStill.live)} alive · {leftStill.zoom}×
            </span>
          </div>
          <div className="flex flex-1 flex-col p-6 sm:p-7">
            <div className="flex flex-wrap items-baseline justify-between gap-2">
              <h3 className="text-2xl font-extrabold tracking-tight text-white">Genesis Reefs &amp; 2×2 Chambers</h3>
              <code className="text-[11px] text-lime-300/85">presets/genesis-v5.toml</code>
            </div>
            <p className="mt-3 text-[15px] leading-relaxed text-slate-300">
              Zero unbonded glue: every body is held together solely by finite-valence (0–4) symmetric cytoskeletal
              springs, angular bending stiffness and neural muscles. Over 100,000 ticks (161–204 generations, 0 refused
              births), 1,024 founders radiate into 14,227–17,351 articulated swimming colonies, hollow rings and
              doorway-migrating chamber biomes.
            </p>
            <p className="mt-2 text-[13px] leading-relaxed text-slate-400">{leftStill.caption}</p>
            <ul className="mt-4 flex flex-wrap gap-1.5">
              {[
                "36 → 16 → 16 + E_reg (880 F16 / cell)",
                "Zero unbonded glue (0–4 bonds)",
                "L0 + L1 + L2 far-field vision",
                "431–445 tps on M5 Ultra Metal",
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
                <dt className="text-[11px] leading-tight text-slate-500">Alive at 100k</dt>
                <dd className="mt-1 text-2xl font-extrabold tracking-tight text-white tabular-nums">125k – 133k</dd>
                <dd className="mt-0.5 text-[11px] text-slate-500">0 refused births</dd>
              </div>
              <div className="min-w-0">
                <dt className="text-[11px] leading-tight text-slate-500">Bonded bodies</dt>
                <dd className="mt-1 text-2xl font-extrabold tracking-tight text-white tabular-nums">14.2k – 17.4k</dd>
                <dd className="mt-0.5 text-[11px] text-slate-500">96.5% multicellular</dd>
              </div>
              <div className="min-w-0">
                <dt className="text-[11px] leading-tight text-slate-500">COM speed</dt>
                <dd className="mt-1 text-2xl font-extrabold tracking-tight text-white tabular-nums">1.78 wu/s</dd>
                <dd className="mt-0.5 text-[11px] text-slate-500">gen 161–204</dd>
              </div>
            </dl>
            <div className="mt-auto flex flex-wrap items-center gap-x-4 gap-y-2 pt-6">
              <WatchFilm id="v5-genesis" label={`Watch ${filmNotes["v5-genesis"]?.tab ?? "V5 · Genesis"} (4K60)`} />
              <WatchFilm id="v5-chambers" label={`Watch ${filmNotes["v5-chambers"]?.tab ?? "V5 · Chambers"} (4K60)`} />
            </div>
          </div>
        </article>
      </Reveal>

      {/* Panel 2: Pelagic Siphonophores & Clonal Hunter/Grazer Organ Differentiation */}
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
            <span className="pointer-events-none absolute top-3 left-3 rounded-full border border-white/10 bg-black/75 px-2.5 py-1 font-mono text-[10px] font-bold tracking-[0.12em] text-lime-200 uppercase backdrop-blur-md">
              Clonal Animal · 50 cells
            </span>
            <div
              role="group"
              aria-label="Pelagic siphonophore projection view"
              className="absolute top-3 right-3 inline-flex rounded-xl border border-white/15 bg-black/75 p-0.5 backdrop-blur-md"
            >
              {(
                [
                  ["expressed", "Expressed"],
                  ["genome", "Genome"],
                  ["role", "Pareto Role"],
                  ["wide", "1×"],
                ] as const
              ).map(([mode, text]) => (
                <button
                  key={mode}
                  type="button"
                  aria-pressed={pelagicView === mode}
                  onClick={() => setPelagicView(mode)}
                  className={cn(
                    "min-h-8 rounded-lg px-2 font-mono text-[10.5px] font-bold transition-colors focus-visible:ring-2 focus-visible:ring-lime-400 focus-visible:outline-none",
                    pelagicView === mode
                      ? mode === "expressed"
                        ? "bg-lime-400 text-black"
                        : mode === "genome"
                          ? "bg-fuchsia-400 text-black"
                          : mode === "role"
                            ? "bg-amber-400 text-black"
                            : "bg-cyan-400 text-black"
                      : "text-slate-300 hover:text-white",
                  )}
                >
                  {text}
                </button>
              ))}
            </div>
            <span className="pointer-events-none absolute bottom-3 left-3 rounded-full border border-white/10 bg-black/75 px-2.5 py-1 font-mono text-[10px] tracking-[0.12em] text-lime-200 uppercase backdrop-blur-md">
              tick {grouped(rightStill.tick)} · {grouped(rightStill.live)} alive · {rightStill.zoom}×
            </span>
          </div>
          <div className="flex flex-1 flex-col p-6 sm:p-7">
            <div className="flex flex-wrap items-baseline justify-between gap-2">
              <h3 className="text-2xl font-extrabold tracking-tight text-white">Pelagic Swimmers &amp; Clonal Organs</h3>
              <code className="text-[11px] text-lime-300/85">presets/pelagic-v5.toml</code>
            </div>
            <p className="mt-3 text-[15px] leading-relaxed text-slate-300">
              Toggle <strong>Expressed</strong>, <strong>Genome</strong> and <strong>Pareto Role</strong> on the exact
              same 50-cell articulated sea-serpent swimming at 2.71 wu/s (generation 246): genetically it is one uniform
              violet clone, yet gap-junction bioelectric signaling differentiates emerald grazing propulsion segments
              from vermilion-copper predatory contact organs (organ diff 0.222).
            </p>
            <p className="mt-2 text-[13px] leading-relaxed text-slate-400">{rightStill.caption}</p>
            <ul className="mt-4 flex flex-wrap gap-1.5">
              {[
                "Cox slender-body RFT drag",
                "Somatic σ=0.001 vs germline 0.0045",
                "Michod Pareto w·√w roles",
                "Anchored bite + INV-05 cap",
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
                <dt className="text-[11px] leading-tight text-slate-500">Swimmers / chain</dt>
                <dd className="mt-1 text-2xl font-extrabold tracking-tight text-white tabular-nums">27,363</dd>
                <dd className="mt-0.5 text-[11px] text-slate-500">100% slender whips</dd>
              </div>
              <div className="min-w-0">
                <dt className="text-[11px] leading-tight text-slate-500">COM speed</dt>
                <dd className="mt-1 text-2xl font-extrabold tracking-tight text-white tabular-nums">2.16 wu/s</dd>
                <dd className="mt-0.5 text-[11px] text-slate-500">3,352 pred / tick</dd>
              </div>
              <div className="min-w-0">
                <dt className="text-[11px] leading-tight text-slate-500">Organ diff</dt>
                <dd className="mt-1 text-2xl font-extrabold tracking-tight text-white tabular-nums">0.136</dd>
                <dd className="mt-0.5 text-[11px] text-slate-500">up to 0.222 · gen 356</dd>
              </div>
            </dl>
            <div className="mt-auto flex flex-wrap items-center gap-x-4 gap-y-2 pt-6">
              <WatchFilm id="v5-pelagic" label={`Watch ${filmNotes["v5-pelagic"]?.tab ?? "V5 · Pelagic"} (4K60)`} />
              <p className="min-w-0 flex-1 basis-52 text-[12px] leading-snug text-slate-500">
                4K60 gravity-stratified ocean opening at 1× before 5× swarm tracking and 19× undulating siphonophores.
              </p>
            </div>
          </div>
        </article>
      </Reveal>
    </div>
  );
}

/** Interactive Option A vs Option B switchboard for V5's 6 core biophysical mechanisms. */
export function V5Switchboard() {
  const [choice, setChoice] = useState<Record<string, "A" | "B">>(() =>
    Object.fromEntries(v5Mechanisms.map((m) => [m.id, "A"])),
  );

  const abFlags = v5Mechanisms
    .map((m) => `--ab ${m.key}=${(choice[m.id] ?? "A") === "A" ? m.optionA.value : m.optionB.value}`)
    .join(" ");
  const cmd = `cargo run --release -p flife-cli -- v5 run presets/genesis-v5.toml --backend metal --ticks 100000 ${abFlags}`;

  return (
    <div className="space-y-5">
      <div className="grid grid-cols-1 gap-4 md:grid-cols-2 xl:grid-cols-3">
        {v5Mechanisms.map((mech) => {
          const picked = choice[mech.id] ?? "A";
          const active = picked === "A" ? mech.optionA : mech.optionB;
          return (
            <div key={mech.id} className="panel flex h-full flex-col rounded-[1.5rem] p-5">
              <div className="flex items-baseline justify-between gap-2">
                <h3 className="text-base font-extrabold text-white">{mech.name}</h3>
                <code className="font-mono text-[11px] text-lime-300/85">--ab {mech.key}</code>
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
                      "min-h-10 rounded-lg px-2 py-1.5 text-left text-[11.5px] leading-tight font-bold transition-colors focus-visible:ring-2 focus-visible:ring-lime-400 focus-visible:outline-none",
                      picked === opt
                        ? opt === "A"
                          ? "bg-lime-400 text-black"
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
        comment="Composed from your V5 picks above (runs on --backend metal at 420–685 tps or --backend cpu reference oracle)"
        command={cmd}
      />
    </div>
  );
}

const V5_BAR: Record<V5ControlRow["kind"], string> = {
  treatment: "bg-lime-400",
  control: "bg-rose-400/80",
  ablation: "bg-cyan-400/75",
};

/** Paired 60,000-tick Brenner causal ablation 4-panel visual strip & telemetry table. */
export function V5CausalStrip() {
  const maxSpeed = Math.max(...v5Controls.map((row) => row.comSpeed), 0.1);

  return (
    <div className="space-y-6">
      <div className="grid grid-cols-1 gap-4 sm:grid-cols-2 xl:grid-cols-4">
        {v5Controls.map((row) => {
          const still = v5ById(row.stillId);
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
                <span className="absolute right-2.5 bottom-2.5 rounded-full border border-white/10 bg-black/75 px-2.5 py-1 font-mono text-[11px] font-bold text-white tabular-nums backdrop-blur-md">
                  COM {row.comSpeed.toFixed(2)} wu/s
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
            Paired Brenner causal ablations at tick 60,000 (identical seed 50501)
          </span>
          <span className="font-mono text-[10.5px] text-slate-500">
            512×512 · 0 capacity-refused births across all 4 runs · bars show cohesive body COM swimming speed
          </span>
        </figcaption>
        <ul className="mt-5 space-y-3">
          {v5Controls.map((row) => (
            <li
              key={row.id}
              className="grid grid-cols-1 gap-x-4 gap-y-1.5 border-t border-white/[0.05] pt-3 first:border-t-0 first:pt-0 lg:grid-cols-[14rem_minmax(0,1fr)_19rem] lg:items-center"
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
                      className={cn("absolute inset-y-0 left-0 rounded-full", V5_BAR[row.kind])}
                      style={{
                        width: row.comSpeed <= 0 ? "0.6%" : `${Math.max(3, (row.comSpeed / maxSpeed) * 100)}%`,
                      }}
                    />
                  </span>
                  <span className="w-24 shrink-0 text-right font-mono text-xs font-bold text-slate-200 tabular-nums">
                    {row.comSpeed.toFixed(2)} wu/s
                  </span>
                </div>
                <p className="mt-1 text-[12px] leading-snug text-slate-400">{row.note}</p>
              </div>
              <div className="flex flex-wrap gap-x-3 gap-y-0.5 font-mono text-[11px] text-slate-400 tabular-nums lg:justify-end">
                <span>pop {grouped(row.live)}</span>
                <span>orgD {row.organDiff.toFixed(3)}</span>
                <span>gen {row.meanGen.toFixed(1)}</span>
              </div>
            </li>
          ))}
        </ul>
      </figure>
    </div>
  );
}

/** Measured V5 Apple Metal 3.0 throughput, Gate G4 parity across all 3 layouts, and honest residuals. */
export function V5HardwareAndResiduals() {
  return (
    <div className="space-y-6">
      <div className="panel rounded-[1.75rem] p-6 sm:p-7">
        <div className="flex flex-wrap items-baseline justify-between gap-2">
          <h3 className="text-lg font-extrabold text-white">
            Measured Version 5 throughput &amp; Gate G4 CPU↔Metal parity (Apple M5 Ultra)
          </h3>
          <span className="font-mono text-[11px] text-lime-300/85">
            Gate G4: 3.5e-5–4.5e-5 rel E across open / benthic / chambers · 100% bond symmetry · INV-05 single-spend proved
          </span>
        </div>
        <div className="mt-4 overflow-x-auto">
          <table className="w-full min-w-[40rem] border-collapse text-left text-sm">
            <thead>
              <tr className="border-b border-white/10 font-mono text-[10.5px] tracking-[0.14em] text-slate-500 uppercase">
                <th className="py-2 pr-4 font-medium">Workload</th>
                <th className="py-2 pr-4 font-medium">Apple M5 Ultra Metal</th>
                <th className="py-2 pr-4 font-medium">Evolution wall time</th>
                <th className="py-2 pr-4 font-medium">Gate G4 / kernel</th>
                <th className="py-2 font-medium">Observed ecology</th>
              </tr>
            </thead>
            <tbody>
              {v5Hardware.map((row) => (
                <tr key={row.scale} className="border-b border-white/[0.05] last:border-b-0">
                  <td className="py-3 pr-4 font-medium text-white">{row.scale}</td>
                  <td className="py-3 pr-4 font-mono text-xs font-bold text-lime-300 tabular-nums">{row.metal}</td>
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
        {v5Residuals.map((item) => (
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
