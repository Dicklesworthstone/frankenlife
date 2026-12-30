"use client";

// The Version 8 (`field-ecology-v8`) chapter: the worlds it grows, the rules behind them, what each control loses,
// and what is not shown. Every picture and its counts are lib/v8-stills.json's (scripts/stills-v8.ts); the words and
// the controls' seeds are lib/content.ts's (README.md, "FieldEcologyV8").

import { useState } from "react";

import { Reticle } from "@/components/franken";
import { Reveal } from "@/components/reveal";
import { WatchFilm } from "@/components/watch-film";
import { filmNotes, v8Controls, v8Limits, v8Rules } from "@/lib/content";
import { type V8Still, v8Stills } from "@/lib/media";
import { cn, grouped } from "@/lib/utils";

const byId = (id: string): V8Still => {
  const found = v8Stills.stills.find((still) => still.id === id);
  if (!found) throw new Error(`lib/v8-stills.json has no still ${id}`);
  return found;
};
const percent = (share: number) => `${Math.round(share * 100)}%`;

type View = { id: string; text: string };

const PANELS: {
  title: string;
  views: View[];
  label: string;
  body: string;
  /** The films of this panel's worlds. */
  films?: string[];
}[] = [
  {
    title: "Bodies grown together",
    label: "Which picture of the newest world",
    views: [{ id: "v8-joined-world", text: "Whole world" }],
    body: "The newest world, shown whole. A search moved 45 settings of the cores-and-chambers world below together: fewer, wider and dimmer lamps, light in 6 kinds of energy instead of 16, slower movement and fewer newcomers. Large bodies of many kinds grow into one another, some with webs and compartments inside. On ten new seeds, two blind Claude judges preferred its pictures at tick 8,000 to the older world's, one on 8 and one on all 10. They judged whole pictures: its best single pieces are no better, and both said that neither world comes close to the films that inspired the project. It is at its best before tick 10,000; later, broad plain domes and fog cover more of it. Claude picked this seed and moment, and no person has judged them.",
    films: ["v8-joined"],
  },
  {
    title: "Six bodies, close up",
    label: "Which picked body",
    views: [
      { id: "v8-plates-body", text: "Plates 4.6×" },
      { id: "v8-organ-body", text: "Organ 4.6×" },
      { id: "v8-folds-body", text: "Folds 4.6×" },
      { id: "v8-whorl-body", text: "Whorl 5×" },
      { id: "v8-chambers-body", text: "Chambers 5.4×" },
      { id: "v8-outline-body", text: "Outline 4.7×" },
    ],
    body: "The best single bodies so far, each picked from many worlds. The plates, the organ and the folds come from a search that moved 45 settings at once, a little at a time, through 512 worlds. A small program that learned to grade as blind Claude judges do scored each world. Later the search only pleased the program, and its worlds turned to speckle; these three are from before that. Two new judges marked ten of its best places beside the six bodies shown here until then, and these three came out above the average of those six with both. The other three grew from the settings of the cores-and-chambers world below, on seeds picked from dozens. The chambers of seed 709 are more than one stroke of luck: started again from tick 4,000 with new random draws, six times, the same family walled in 4 to 10 chambers each time. No person has judged any of the six, most bodies are plainer, and they are passing arrangements: those followed further had mostly thinned out or turned into something else by tick 12,000.",
    films: ["v8-whorl", "v8-chambers"],
  },
  {
    title: "Cores, shells and chambers",
    label: "Which picture of the cores-and-chambers world",
    views: [
      { id: "v8-anatomy-body", text: "Chambers 3×" },
      { id: "v8-anatomy-rim", text: "Rim 6×" },
    ],
    body: "The world the newest one was made from. An earlier search, at full size, moved 21 constants of the many-part world below at once: lamps less than half as wide and nearly five times as bright, faster eating and ageing, children five times nearer their parents, and more newcomers. More of its bodies hold a core in a cavity, shells inside shells and thin crescents. On five new seeds, two blind Claude judges preferred its picture to the older world's in 24.5 of 25 pairs; no person has judged it. Left running to tick 48,000, seed 216 was still growing new bodies, with 1,418,355 organisms alive. The close-ups are spots picked by eye.",
    films: ["v8-anatomy"],
  },
  {
    title: "Bodies with many parts",
    label: "Which picture of the many-part world",
    views: [
      { id: "v8-organs-body", text: "Body 3×" },
      { id: "v8-organs-chamber", text: "Chamber 4×" },
      { id: "v8-organs-cells", text: "Cells 20×" },
      { id: "v8-organs-seed", text: "Another seed" },
    ],
    body: "The world that search started from. Its rules are those of the drifting-lamps world below, with twelve constants that an earlier search moved together: fewer and slower lamps, children nearer their parents, fewer newcomers, and more energy needed to divide. More of its bodies hold parts of different colours side by side. On four new seeds, two blind Claude judges ranked each of its pictures above every one of the older world's; no person has judged it. The close-ups are spots picked by eye.",
    films: ["v8-organs"],
  },
  {
    title: "Walls made by scavengers",
    label: "Which moment of the honeycomb",
    views: [
      { id: "v8-honeycomb-walls", text: "Tick 16,000" },
      { id: "v8-honeycomb-holes", text: "Tick 12,000" },
      { id: "v8-honeycomb-without", text: "Nine taken out" },
    ],
    body: "The same settings on a quarter of the area, at one picked seed. A green family fills a broad body. A dark blue family, all from one random newcomer, feeds on what the green gives back and is drawn to it, and the green moves away. Holes open and grow until only thin walls are left between them. With the nine blue organisms alive at tick 12,000 taken out, one large gap opened and no honeycomb formed. With nine random neighbours taken out instead, six times, a honeycomb formed every time.",
    films: ["v8-honeycomb"],
  },
  {
    title: "What keeps a thin wall standing",
    label: "Which share of births mutates",
    views: [
      { id: "v8-wall-rare", text: "1.5% mutate" },
      { id: "v8-wall-common", text: "9% mutate" },
    ],
    body: "An experiment with two families written by hand. One forms a round body. The other lives on what the body gives back, is drawn to one kind of it and driven off by another, and so settles in a thin ring. Both pictures start from the same saved moment and differ in one number: how many births mutate. At the 9% of the cores-and-chambers world the ring blurs away; at 1.5% it lasts. Over three starts, each checked six times, a thin wall with at most small gaps stood at 15 of 18 checks against 8. In worlds grown from random genomes the gain is smaller: at full size, blind Claude judges preferred the rarer mutation on 7 of 10 seeds, short of the 9 we had asked for, so that world keeps its 9%.",
  },
  {
    title: "Slow lives, drifting lamps",
    label: "Which picture of the world under drifting lamps",
    views: [
      { id: "v8-lamps-body", text: "Body 4×" },
      { id: "v8-lamps-cells", text: "Cells 20×" },
    ],
    body: "This world keeps the slow lives described below and swaps their even light for 96 broad lamps that drift slowly. Different places can then feed different families, and the feeding places move, so the world fills with separate bodies of many colours on black, with walls, layers and cores. The lamps are far wider than any wall. Under the same lamps, on the one seed tried, the world without inheritance grew only faint dust, and the world without the push only tiny clumps.",
    films: ["v8-lamps"],
  },
  {
    title: "Slow lives, even light",
    label: "Which picture of the slow worlds",
    views: [
      { id: "v8-mosaic-holes", text: "Holes 3×" },
      { id: "v8-mosaic-cells", text: "Cells 20×" },
    ],
    body: "Everything an organism spends, eats and gives back runs 16 times slower, while movement keeps its speed, so organisms have time to sort themselves before they starve or divide. Every cell gets the same dim light, so no outline comes from a lamp. The world stays almost empty for 20,000 ticks, then grows bodies with walls and cores, pocketed tissue and fine nets.",
    films: ["v8-mosaic"],
  },
  {
    title: "Under broad lamps",
    label: "Which picture of the tissue worlds",
    views: [
      { id: "v8-tissue-wide", text: "Whole" },
      { id: "v8-tissue-organ", text: "Body 5×" },
      { id: "v8-tissue-veins", text: "Veins 5×" },
      { id: "v8-tissue-cells", text: "Cells 24×" },
    ],
    body: "Lives here run 16 times faster than in the slow world, under 96 wide lamps that never move. Bodies run into one another, join, and open holes and cavities. The close-ups are spots picked by eye, in two seeds, 55 and 71, that first ran after the settings were chosen.",
    films: ["v8-tissue"],
  },
  {
    title: "Without lamps, and with small ones",
    label: "Which picture of the smaller worlds",
    views: [
      { id: "v8-foam", text: "Even light" },
      { id: "v8-bodies", text: "Small patches" },
    ],
    body: "Two worlds a quarter of the size, on 512 × 512 cells. Even light has no edges to copy, so every outline in it is the organisms' own. Small drifting patches keep most bodies apart.",
  },
];

/** Nine panels, each one still at a time: the picked bodies, the slow worlds and the wall experiment across the page, then the broad-lamp and the smaller worlds. */
export function V8Worlds() {
  const [chosen, setChosen] = useState(PANELS.map((panel) => panel.views[0]?.id ?? ""));
  return (
    <div className="grid grid-cols-1 gap-5 lg:grid-cols-2">
      {PANELS.map((panel, at) => {
        const still = byId(chosen[at] ?? "");
        const lead = at < 7;
        return (
          <Reveal key={panel.title} delay={at * 0.08} className={cn(lead && "lg:col-span-2")}>
            <article className={cn("panel relative flex h-full flex-col overflow-hidden rounded-[1.75rem]", lead && "lg:flex-row")}>
              <a
                href={still.src}
                className={cn(
                  "focus-inset relative block aspect-square overflow-hidden rounded-t-[1.75rem] bg-black",
                  lead && "lg:w-3/5 lg:shrink-0 lg:rounded-l-[1.75rem] lg:rounded-tr-none",
                )}
                aria-label={`${still.label}, ${grouped(still.live)} alive: open the ${still.width} × ${still.height} still`}
              >
                {/* eslint-disable-next-line @next/next/no-img-element -- static export; the manifest names the file */}
                <img
                  key={still.id}
                  src={still.src}
                  width={still.width}
                  height={still.height}
                  sizes="(min-width: 1024px) 50vw, 100vw"
                  loading="lazy"
                  decoding="async"
                  alt={`${still.label}: ${still.caption}`}
                  className="h-full w-full object-cover"
                />
                <Reticle inset={10} size={14} />
                <span className="absolute right-3 bottom-3 rounded-full border border-white/10 bg-black/80 px-2.5 py-1 font-mono text-[11px] font-bold text-white tabular-nums backdrop-blur-md">
                  {grouped(still.live)} alive
                </span>
              </a>
              <div className="flex flex-1 flex-col p-5 sm:p-7">
                <div role="group" aria-label={panel.label} className="flex flex-wrap gap-1.5">
                  {panel.views.map((view) => {
                    const on = view.id === still.id;
                    return (
                      <button
                        key={view.id}
                        type="button"
                        aria-pressed={on}
                        onClick={() => setChosen((prev) => prev.map((id, index) => (index === at ? view.id : id)))}
                        className={cn(
                          "min-h-10 rounded-lg border px-3 text-[12.5px] font-bold transition-colors focus-visible:ring-2 focus-visible:ring-orange-300 focus-visible:outline-none",
                          on
                            ? "border-orange-300 bg-orange-300 text-black"
                            : "border-white/10 text-slate-300 hover:border-white/25 hover:text-white",
                        )}
                      >
                        {view.text}
                      </button>
                    );
                  })}
                </div>
                <h3 className="mt-5 text-2xl font-extrabold tracking-tight text-white">{panel.title}</h3>
                <p className="mt-3 text-[15px] leading-relaxed text-slate-300">{panel.body}</p>
                <p className="mt-3 text-[13.5px] leading-relaxed text-slate-400">{still.caption}</p>
                <p className="mt-3 font-mono text-[11px] leading-relaxed text-slate-500">
                  {still.handmade ? `written by hand · settings of ${still.preset}` : `${still.preset}${still.set ? ` with ${still.set}` : ""} · seed ${still.seed}`} · tick {grouped(still.tick)} ·{" "}
                  {percent(still.empty)} of cells empty
                </p>
                {panel.films ? (
                  <div className="mt-auto flex flex-wrap gap-2 pt-6">
                    {panel.films.map((film) => (
                      <WatchFilm key={film} id={film} label={`Watch ${filmNotes[film]?.tab ?? "V8"} (4K60)`} />
                    ))}
                  </div>
                ) : null}
              </div>
            </article>
          </Reveal>
        );
      })}
    </div>
  );
}

/** The five rules, as a ruled list. */
export function V8Rules() {
  return (
    <ol className="panel ruled overflow-hidden rounded-[1.75rem]">
      {v8Rules.map((rule, at) => (
        <li key={rule.name} className="grid grid-cols-[2rem_minmax(0,1fr)] gap-x-3 gap-y-1 p-5 sm:grid-cols-[2rem_14rem_minmax(0,1fr)] sm:p-6">
          <span aria-hidden="true" className="font-mono text-sm text-[color:var(--chapter)] tabular-nums">
            {at + 1}
          </span>
          <h3 className="text-base font-extrabold text-white">{rule.name}</h3>
          <p className="col-start-2 text-[15px] leading-relaxed text-slate-400 sm:col-start-3">{rule.body}</p>
        </li>
      ))}
    </ol>
  );
}

const CONDITIONS = [
  { id: "v8-tissue-wide", name: "Full rules" },
  { id: "v8-ctrl-no-heredity", name: "Offspring get random genomes" },
  { id: "v8-ctrl-no-push", name: "Energy cannot push" },
] as const;

/** The film's world beside its two controls, then the organisms alive in all three kinds of world, seed by seed. */
export function V8ControlsStrip() {
  return (
    <div className="space-y-5">
      <div className="grid grid-cols-1 gap-4 md:grid-cols-3">
        {CONDITIONS.map(({ id, name }) => {
          const still = byId(id);
          return (
            <figure key={id} className="panel relative h-full overflow-hidden rounded-[1.5rem]">
              <a
                href={still.src}
                className="focus-inset relative block aspect-square rounded-t-[1.5rem] bg-black"
                aria-label={`${name}, ${grouped(still.live)} alive: open the ${still.width} × ${still.height} still`}
              >
                {/* eslint-disable-next-line @next/next/no-img-element -- static export; the manifest names the file */}
                <img
                  src={still.src}
                  width={still.width}
                  height={still.height}
                  sizes="(min-width: 768px) 33vw, 100vw"
                  loading="lazy"
                  decoding="async"
                  alt={`${name}: ${still.caption}`}
                  className="h-full w-full object-cover"
                />
                <Reticle inset={10} size={14} />
                <span className="absolute right-3 bottom-3 rounded-full border border-white/10 bg-black/80 px-2.5 py-1 font-mono text-[11px] font-bold text-white tabular-nums backdrop-blur-md">
                  {grouped(still.live)} alive
                </span>
              </a>
              <figcaption className="p-5">
                <span className="text-base font-bold text-white">{name}</span>
                <p className="mt-1.5 text-[13.5px] leading-relaxed text-slate-400">{still.caption}</p>
              </figcaption>
            </figure>
          );
        })}
      </div>
      <figure className="panel rounded-[1.75rem] p-5 sm:p-7">
        <figcaption>
          <h3 className="text-base font-bold text-white">Organisms alive, seed by seed</h3>
          <p className="mt-1 text-[13.5px] leading-relaxed text-slate-400">
            Every world starts from the same founders as its controls, and no birth was refused for lack of room.
          </p>
        </figcaption>
        {/* Focusable, so a keyboard can scroll the table sideways on a phone (axe: scrollable-region-focusable). */}
        <div tabIndex={0} role="region" aria-label="Organisms alive in each condition" className="mt-4 overflow-x-auto">
          <table className="w-full min-w-[40rem] border-collapse text-left text-[13.5px] tabular-nums">
            <thead>
              <tr className="border-b border-white/10 text-xs text-slate-400">
                <th scope="col" className="py-2 pr-4 font-medium">World</th>
                <th scope="col" className="py-2 pr-4 font-medium">Seeds</th>
                <th scope="col" className="py-2 pr-4 font-medium">Full rules</th>
                <th scope="col" className="py-2 pr-4 font-medium">Random genomes</th>
                <th scope="col" className="py-2 font-medium">No push</th>
              </tr>
            </thead>
            <tbody>
              {v8Controls.map((row) => (
                <tr key={row.preset} className="border-b border-white/[0.05] align-top last:border-b-0">
                  <th scope="row" className="py-3 pr-4 font-bold text-white">
                    {row.world}
                    <span className="block font-mono text-[11px] font-normal text-slate-500">
                      {row.preset}, tick {grouped(row.tick)}
                    </span>
                  </th>
                  <td className="py-3 pr-4 text-slate-400">{row.seeds.join(" / ")}</td>
                  <td className="py-3 pr-4 font-bold text-orange-200">{row.full.join(" / ")}</td>
                  <td className="py-3 pr-4 text-slate-300">{row.fresh.join(" / ")}</td>
                  <td className="py-3 text-slate-300">{row.noPush.join(" / ")}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </figure>
    </div>
  );
}

/** What Version 8 does not show, or still lacks. */
export function V8Limits() {
  return (
    <ul className="grid grid-cols-1 gap-x-10 gap-y-6 rounded-[1.75rem] border border-amber-300/15 bg-amber-300/[0.03] p-6 sm:p-8 md:grid-cols-2">
      {v8Limits.map((item) => (
        <li key={item.title} className="flex gap-3">
          <span aria-hidden="true" className="mt-2 h-1.5 w-1.5 shrink-0 rounded-full bg-amber-300/80" />
          <div>
            <h3 className="text-[15px] font-bold text-amber-100">{item.title}</h3>
            <p className="mt-1 text-[14px] leading-relaxed text-slate-400">{item.body}</p>
          </div>
        </li>
      ))}
    </ul>
  );
}
