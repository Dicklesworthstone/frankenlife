"use client";

import { type KeyboardEvent, useEffect, useRef, useState } from "react";

import { Film } from "@/components/film";
import { WATCH_EVENT } from "@/components/watch-film";
import { filmNotes } from "@/lib/content";
import { type FilmManifest, films } from "@/lib/media";
import { cn } from "@/lib/utils";

export type FilmVersionId = "v8" | "v7" | "v6" | "v5" | "v4" | "v3" | "v2" | "v1";

export type FilmVersionMeta = {
  id: FilmVersionId;
  badge: string;
  label: string;
  accent: string;
  dot: string;
};

export const FILM_VERSIONS: readonly FilmVersionMeta[] = [
  {
    id: "v8",
    badge: "V8",
    label: "Tissues",
    accent: "border-orange-400/75 bg-orange-500/18 text-white shadow-[0_0_28px_-10px_rgba(251,146,60,0.95)]",
    dot: "bg-orange-300",
  },
  {
    id: "v7",
    badge: "V7",
    label: "Cellular 3D",
    accent: "border-cyan-400/80 bg-cyan-500/18 text-white shadow-[0_0_28px_-10px_rgba(34,211,238,0.95)]",
    dot: "bg-cyan-300",
  },
  {
    id: "v6",
    badge: "V6",
    label: "Protoplasm",
    accent: "border-fuchsia-400/75 bg-fuchsia-500/18 text-white shadow-[0_0_26px_-10px_rgba(232,121,249,0.95)]",
    dot: "bg-fuchsia-400",
  },
  {
    id: "v5",
    badge: "V5",
    label: "Biomorphs",
    accent: "border-lime-400/70 bg-lime-500/15 text-white shadow-[0_0_24px_-12px_rgba(163,230,53,0.95)]",
    dot: "bg-lime-400",
  },
  {
    id: "v4",
    badge: "V4",
    label: "Biophysics",
    accent: "border-emerald-400/60 bg-emerald-500/15 text-white shadow-[0_0_24px_-12px_rgba(52,211,153,0.9)]",
    dot: "bg-emerald-400",
  },
  {
    id: "v3",
    badge: "V3",
    label: "Pure-Field",
    accent: "border-cyan-400/60 bg-cyan-500/15 text-white shadow-[0_0_24px_-12px_rgba(34,211,238,0.9)]",
    dot: "bg-cyan-400",
  },
  {
    id: "v2",
    badge: "V2",
    label: "Mechanisms",
    accent: "border-amber-400/60 bg-amber-500/15 text-white shadow-[0_0_24px_-12px_rgba(251,191,36,0.9)]",
    dot: "bg-amber-400",
  },
  {
    id: "v1",
    badge: "V1",
    label: "Baseline",
    accent: "border-green-400/60 bg-green-500/15 text-white shadow-[0_0_24px_-12px_rgba(74,222,128,0.9)]",
    dot: "bg-green-400",
  },
];

/** Map any committed film manifest to its engine version bucket (`v8`..`v1`). */
export function versionOfFilm(entry: FilmManifest): FilmVersionId {
  const model = entry.world.model ?? "";
  if (model.includes("v8") || entry.id.startsWith("v8-")) return "v8";
  if (model.includes("v7") || entry.id.startsWith("v7-")) return "v7";
  if (model.includes("v6") || entry.id.startsWith("v6-")) return "v6";
  if (model.includes("v5") || entry.id.startsWith("v5-")) return "v5";
  if (model.includes("v4") || entry.id.startsWith("v4-")) return "v4";
  if (model.includes("v3") || entry.id.startsWith("v3-")) return "v3";
  if (model.includes("v2") || Boolean(filmNotes[entry.id]?.mechanism)) return "v2";
  return "v1";
}

/** Group `manifests` by version, newest first (`FILM_VERSIONS`), omitting empty versions. */
export function groupFilmsByVersion(
  manifests: readonly FilmManifest[] = films,
): { meta: FilmVersionMeta; films: FilmManifest[] }[] {
  return FILM_VERSIONS.map((meta) => ({
    meta,
    films: manifests.filter((entry) => versionOfFilm(entry) === meta.id),
  })).filter((group) => group.films.length > 0);
}

/**
 * Two-tier version + film switcher for the hero specimen player:
 * 1. An always-visible version bar (`V8` to `V1`; two rows of four on a phone, one
 *    row on a wide screen) with zero horizontal clipping, so every generation of
 *    FrankenLife — including V1 — is one click away on desktop and mobile.
 * 2. A cleanly wrapped film tab bar for the selected version.
 *
 * One `<Film />` player stays mounted at a time (`key={shown.id}`), so only the
 * chosen film streams from R2 and switching starts cleanly at frame 0.
 */
export function FilmReel({
  className,
  feather = false,
  idPrefix,
  initial,
}: {
  className?: string;
  feather?: boolean;
  /** Prefix for the tabs' element ids, unique on the page. */
  idPrefix: string;
  /** The film shown first; the first film lib/films/index.ts lists by default. */
  initial?: string;
}) {
  const groups = groupFilmsByVersion(films);
  const [chosen, setChosen] = useState<string>(initial ?? films[0]?.id ?? "");
  const [lastByVersion, setLastByVersion] = useState<Partial<Record<FilmVersionId, string>>>({});
  const versionButtons = useRef<(HTMLButtonElement | null)[]>([]);
  const filmTabs = useRef<(HTMLButtonElement | null)[]>([]);

  const shown: FilmManifest = films.find((entry) => entry.id === chosen) ?? films[0]!;
  const activeVersion = versionOfFilm(shown);
  const activeGroup = groups.find((group) => group.meta.id === activeVersion) ?? groups[0]!;

  const selectFilm = (entry: FilmManifest) => {
    const version = versionOfFilm(entry);
    setChosen(entry.id);
    setLastByVersion((prev) => ({ ...prev, [version]: entry.id }));
  };

  const selectVersion = (version: FilmVersionId) => {
    const group = groups.find((entry) => entry.meta.id === version);
    if (!group || group.films.length === 0) return;
    const remembered = lastByVersion[version];
    const target = group.films.find((entry) => entry.id === remembered) ?? group.films[0]!;
    selectFilm(target);
  };

  // A "watch" button elsewhere on the page (components/watch-film.tsx) chooses a film here.
  useEffect(() => {
    const onWatch = (event: Event) => {
      const id = (event as CustomEvent<string>).detail;
      const target = films.find((entry) => entry.id === id);
      if (target) {
        setChosen(target.id);
        setLastByVersion((prev) => ({ ...prev, [versionOfFilm(target)]: target.id }));
      }
    };
    window.addEventListener(WATCH_EVENT, onWatch);
    return () => window.removeEventListener(WATCH_EVENT, onWatch);
  }, []);

  const onVersionKey = (event: KeyboardEvent<HTMLButtonElement>, at: number) => {
    const step = event.key === "ArrowRight" ? 1 : event.key === "ArrowLeft" ? -1 : 0;
    const to =
      event.key === "Home" ? 0 : event.key === "End" ? groups.length - 1 : step ? (at + step + groups.length) % groups.length : -1;
    if (to < 0) return;
    event.preventDefault();
    const next = groups[to];
    if (!next) return;
    selectVersion(next.meta.id);
    versionButtons.current[to]?.focus();
  };

  // Arrow keys move along the active version's film tabs (WAI-ARIA tabs with automatic activation).
  const onFilmKey = (event: KeyboardEvent<HTMLButtonElement>, at: number) => {
    const list = activeGroup.films;
    const step = event.key === "ArrowRight" ? 1 : event.key === "ArrowLeft" ? -1 : 0;
    const to =
      event.key === "Home" ? 0 : event.key === "End" ? list.length - 1 : step ? (at + step + list.length) % list.length : -1;
    if (to < 0) return;
    event.preventDefault();
    const next = list[to];
    if (!next) return;
    selectFilm(next);
    filmTabs.current[to]?.focus();
  };

  const note = filmNotes[shown.id];

  return (
    <div className={className}>
      {films.length > 1 ? (
        <div className="mb-3 space-y-2 px-1 lg:mb-4">
          {/* Tier 1: Always-visible Engine Version switcher (V8 to V1) */}
          <div
            role="group"
            aria-label="Choose simulation version"
            className="grid grid-cols-4 gap-1.5 lg:grid-cols-8"
          >
            {groups.map(({ meta, films: versionFilms }, at) => {
              const on = meta.id === activeVersion;
              return (
                <button
                  key={meta.id}
                  ref={(element) => {
                    versionButtons.current[at] = element;
                  }}
                  id={`${idPrefix}-version-${meta.id}`}
                  type="button"
                  aria-pressed={on}
                  aria-label={`${meta.badge}, ${meta.label}, ${versionFilms.length} ${versionFilms.length === 1 ? "film" : "films"}`}
                  onClick={() => selectVersion(meta.id)}
                  onKeyDown={(event) => onVersionKey(event, at)}
                  className={cn(
                    "flex min-h-11 flex-col items-start justify-center rounded-xl border px-2.5 py-1.5 text-left transition-colors focus-visible:ring-2 focus-visible:ring-green-400 focus-visible:outline-none sm:px-3 lg:px-2",
                    on
                      ? meta.accent
                      : "border-white/10 bg-black/45 text-slate-400 hover:border-white/25 hover:text-white",
                  )}
                >
                  <span className="flex w-full items-center justify-between gap-1">
                    <span className="flex items-center gap-1.5 text-[13px] leading-tight font-extrabold tracking-tight">
                      <span
                        aria-hidden="true"
                        className={cn("h-1.5 w-1.5 rounded-full", on ? meta.dot : "bg-slate-600")}
                      />
                      {meta.badge}
                    </span>
                    <span className={cn("font-mono text-[10px] tabular-nums", on ? "text-white/80" : "text-slate-500")}>
                      {versionFilms.length}
                    </span>
                  </span>
                  <span
                    className={cn(
                      // Eight in a row leave room for the word only from about 1,366 px.
                      "mt-0.5 max-w-full truncate font-mono text-[9px] uppercase sm:tracking-[0.1em] lg:hidden min-[85.25rem]:block min-[85.25rem]:tracking-normal",
                      on ? "text-slate-200" : "text-slate-500",
                    )}
                  >
                    {meta.label}
                  </span>
                </button>
              );
            })}
          </div>

          {/* Tier 2: Wrapped film selector for the chosen version (zero horizontal clipping) */}
          <div
            role="tablist"
            aria-label={`${activeGroup.meta.badge} films`}
            className="flex flex-wrap gap-1.5"
          >
            {activeGroup.films.map((entry, at) => {
              const on = entry.id === shown.id;
              const tab = filmNotes[entry.id];
              return (
                <button
                  key={entry.id}
                  ref={(element) => {
                    filmTabs.current[at] = element;
                  }}
                  id={`${idPrefix}-tab-${entry.id}`}
                  type="button"
                  role="tab"
                  aria-selected={on}
                  aria-controls={`${idPrefix}-panel`}
                  tabIndex={on ? 0 : -1}
                  onClick={() => selectFilm(entry)}
                  onKeyDown={(event) => onFilmKey(event, at)}
                  className={cn(
                    // Two in a row on a phone, three beside the hero's words, where a chip then fits on one line.
                    "group flex min-h-10 min-w-0 flex-1 basis-[9.5rem] flex-col items-start justify-center rounded-xl border px-3 py-1.5 text-left transition-colors focus-visible:ring-2 focus-visible:ring-green-400 focus-visible:outline-none lg:basis-[12rem]",
                    on
                      ? "border-green-400/50 bg-green-500/12 text-white"
                      : "border-white/10 bg-black/35 text-slate-400 hover:border-white/25 hover:text-white",
                  )}
                >
                  <span className="text-[12.5px] leading-tight font-bold">{tab?.tab ?? entry.world.name}</span>
                  <span className={cn("font-mono text-[9.5px] tracking-[0.11em] uppercase", on ? "text-green-300" : "text-slate-500")}>
                    {tab?.chip ?? entry.world.model ?? ""}
                  </span>
                </button>
              );
            })}
          </div>
        </div>
      ) : null}
      <div
        id={`${idPrefix}-panel`}
        role={films.length > 1 ? "tabpanel" : undefined}
        aria-labelledby={films.length > 1 ? `${idPrefix}-tab-${shown.id}` : undefined}
      >
        <Film key={shown.id} manifest={shown} feather={feather} />
        {note ? (
          <p className="mt-3 px-1 text-[13px] leading-relaxed text-slate-400 lg:px-2">
            <span className="font-semibold text-slate-200">{note.title}.</span> {note.line}
          </p>
        ) : null}
      </div>
    </div>
  );
}
