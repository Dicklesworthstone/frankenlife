// One film's record, as its manifest (lib/films/<id>.json) states it: the
// world, the film, and the commands that make it again.

import { Terminal } from "lucide-react";

import { CameraTrack } from "@/components/camera-track";
import { MicroLabel, Reticle } from "@/components/franken";
import { filmNotes } from "@/lib/content";
import type { FilmManifest } from "@/lib/media";
import { grouped } from "@/lib/utils";

function Row({ label, value, mono }: { label: string; value: string; mono?: boolean }) {
  return (
    <div className="flex flex-col gap-0.5 py-2 sm:flex-row sm:items-baseline sm:justify-between sm:gap-6">
      <dt className="shrink-0 text-xs text-slate-500">{label}</dt>
      <dd className={mono ? "min-w-0 font-mono text-[12.5px] break-all text-slate-200 sm:text-right" : "min-w-0 text-slate-200 sm:text-right"}>
        {value}
      </dd>
    </div>
  );
}

const mib = (bytes: number) => (bytes / (1024 * 1024)).toFixed(1);

/** The zooms the shots reached, in order (keys hold each zoom twice; the whole torus, 1, is not a shot). */
function shotZooms(keys: { zoom: number }[]): string {
  const zooms: number[] = [];
  for (const { zoom } of keys) if (zoom > 1 && zooms.at(-1) !== zoom) zooms.push(zoom);
  return zooms.map((zoom) => `${zoom}×`).join(", ");
}

/** Build the exact CLI reproduction commands for any V1–V8 film manifest. */
export function reproduceCommands(film: FilmManifest, noteConfig?: string): string[] {
  const { world, render } = film;
  const cfg = world.preset ?? noteConfig ?? "CONFIG";
  const filmTicks = Math.max(world.to.tick - world.from.tick, world.every);
  const isV8 = world.model?.startsWith("field-ecology-v8") ?? false;
  const isV7 = world.model?.startsWith("field-ecology-v7") ?? false;
  const isV6 = world.model?.startsWith("field-ecology-v6") ?? false;
  const isV5 = world.model?.startsWith("field-ecology-v5") ?? false;
  const isV4 = world.model?.startsWith("field-ecology-v4") ?? false;
  const isV3 = world.model?.startsWith("field-ecology-v3") ?? false;
  const lines = ["# flife is `cargo run --release -p flife-cli --` in the repository"];
  if (isV8) {
    // A film that starts late is drawn from a checkpoint at its first tick; an early one is the end of a whole run.
    const commands = render.command.replace("OUT.mp4", "world.mp4").split(" && ");
    const part = commands.length > 1 ? "" : ` from tick ${world.from.tick} on`;
    lines.push(...commands, `# this film is that video${part}, encoded again for the web (web/scripts/media-v8.ts)`);
  } else if (isV7) {
    lines.push(
      `flife v7 run ${cfg} --backend metal --ticks ${world.from.tick} --out-ckpt RUN/ckpt.flv7`,
      render.command.replace("FRAMES", "frames"),
    );
  } else if (isV6) {
    lines.push(
      `flife v6 run ${cfg} --backend metal --ticks ${world.from.tick} --out-ckpt RUN/ckpt.fl6`,
      `flife v6 run RUN/ckpt.fl6 --backend metal --ticks ${filmTicks} --render-every ${world.every} --epoch-dir RUN/epochs`,
      render.command.replace("FRAMES", "frames"),
    );
  } else if (isV5) {
    lines.push(
      `flife v5 run ${cfg} --backend metal --ticks ${world.from.tick} --out-ckpt run.fl5`,
      `flife v5 run run.fl5 --backend metal --ticks ${filmTicks} --render-every ${world.every} --epoch-dir epochs_v5`,
      render.command.replaceAll("EPOCHS", "epochs_v5").replace("FRAMES", "frames"),
    );
  } else if (isV4) {
    lines.push(
      `flife v4 run ${cfg} --backend metal --ticks ${world.from.tick} --out-ckpt run.v6`,
      `flife v4 run run.v6 --backend metal --ticks ${filmTicks} --render-every ${world.every} --epoch-dir epochs_v4`,
      render.command.replaceAll("EPOCHS", "epochs_v4").replace("FRAMES", "frames"),
    );
  } else if (isV3) {
    lines.push(
      `flife v3 run ${cfg} --backend metal --ticks ${world.from.tick} --out-ckpt run.v4`,
      render.command.replaceAll("RUN", "run.v4").replaceAll("EPOCHS", "epochs_v3").replace("FRAMES", "frames"),
    );
  } else {
    lines.push(
      `flife run ${cfg} --ticks ${world.from.tick} --run-dir RUN`,
      render.command.replace("FRAMES", "frames"),
    );
  }
  // A V8 film's one held view is written in its command (--zoom, --center); the others read a camera file.
  if (render.camera && !isV8) {
    lines.push(`# CAMERA: lib/films/${film.id}.json's render.camera keys, as {"keys": [...]}`);
  }
  return lines;
}

export function FilmProvenance({ film }: { film: FilmManifest }) {
  const { world, render, video } = film;
  const note = filmNotes[film.id];
  const seconds = (ticks: number) => (ticks * world.timestep[0]) / world.timestep[1];
  const lowest = Math.min(...world.live);
  const highest = Math.max(...world.live);
  const crfOf = (encode: string[]) => {
    const at = encode.indexOf("-crf");
    return at >= 0 ? encode[at + 1] : undefined;
  };
  const crf = crfOf(video.encode);
  const isV3 = world.model?.startsWith("field-ecology-v3") ?? false;
  const isV4 = world.model?.startsWith("field-ecology-v4") ?? false;
  const isV5 = world.model?.startsWith("field-ecology-v5") ?? false;
  const isV6 = world.model?.startsWith("field-ecology-v6") ?? false;
  const isV7 = world.model?.startsWith("field-ecology-v7") ?? false;
  const isV8 = world.model?.startsWith("field-ecology-v8") ?? false;
  const reproduce = reproduceCommands(film, note?.config);
  /** How a frame's world is named: its digest, or for V8, which prints none, the picture flife drew of it. */
  const mark = world.from.digest ? "digest" : "picture (SHA-256)";

  return (
    <article className="panel relative rounded-[1.75rem] p-6 sm:p-8">
      <Reticle inset={9} size={12} />
      <div className="flex flex-wrap items-baseline justify-between gap-2">
        <h3 className="text-xl font-bold text-white">{note?.title ?? world.name}</h3>
        <span className="font-mono text-[11px] text-green-300/80">{note?.chip ?? world.model}</span>
      </div>
      <div className="mt-4 grid grid-cols-1 gap-x-10 lg:grid-cols-2">
        <div>
          <MicroLabel>The world</MicroLabel>
          <dl className="ruled mt-2 text-sm">
            {world.preset || !note?.config ? (
              <Row label="Preset" value={world.preset ?? world.name} mono />
            ) : (
              <Row label="Configuration" value={note.config} mono />
            )}
            {world.model ? <Row label="Model" value={world.model} mono /> : null}
            {note?.mechanism ? <Row label="v2 mechanism on" value={note.mechanism} mono /> : null}
            <Row label="Seed" value={String(world.seed)} mono />
            <Row label="Founders" value={`${grouped(world.founders)} on a ${world.grid[0]} × ${world.grid[1]} field`} />
            <Row label="Evolved first" value={`${grouped(world.from.tick)} ticks (${seconds(world.from.tick).toFixed(0)} simulated seconds)`} />
            <Row label="Alive in the film" value={lowest === highest ? grouped(lowest) : `${grouped(lowest)} – ${grouped(highest)}`} />
            <Row label={`First ${mark}`} value={world.from.digest ?? world.from.picture ?? ""} mono />
            <Row label={`Last ${mark}`} value={world.to.digest ?? world.to.picture ?? ""} mono />
          </dl>
        </div>
        <div>
          <MicroLabel>The film</MicroLabel>
          <dl className="ruled mt-2 text-sm">
            <Row label="Ticks" value={`${grouped(world.from.tick)} → ${grouped(world.to.tick)}, a frame every ${world.every}`} />
            <Row label="Frames" value={`${grouped(video.frames)} at ${video.fps} fps, ${video.width} × ${video.height}`} />
            <Row
              label="File"
              value={
                `one MP4, ${mib(video.bytes)} MiB, H.264 CRF ${crf}` +
                (video.small
                  ? `; phones play ${video.small.width} × ${video.small.height}, ${mib(video.small.bytes)} MiB, CRF ${crfOf(video.small.encode)}`
                  : "")
              }
            />
            <Row label="Colour" value={render.meaning.split(":")[0]?.trim() || render.mapping} />
            <Row label="Field" value={`${render.field_mapping === "none" ? "not drawn" : render.field_mapping}, ${render.look} look`} />
            <Row label="Camera" value={
                !render.camera
                  ? "the whole torus, still"
                  : render.camera.keys.length === 1
                    ? `held on ${render.camera.keys[0]?.center.join(", ")} at zoom ${render.camera.keys[0]?.zoom}`
                    : `${render.camera.keys.length} keys; centres from the run, zooms ${shotZooms(render.camera.keys)}`
              } />
            <Row label="Revision" value={render.revision.slice(0, 12)} mono />
          </dl>
        </div>
      </div>
      <CameraTrack film={film} />
      <details className="group mt-5 rounded-xl border border-white/[0.06] bg-black/30">
        <summary className="flex min-h-11 cursor-pointer list-none items-center gap-2 px-4 text-sm font-semibold text-slate-300 hover:text-white">
          <Terminal className="h-4 w-4 text-green-400" aria-hidden="true" /> Make it yourself
          <span aria-hidden="true" className="ml-auto font-mono text-xs text-slate-500 group-open:hidden">
            +
          </span>
          <span aria-hidden="true" className="ml-auto hidden font-mono text-xs text-slate-500 group-open:inline">
            −
          </span>
        </summary>
        {/* Focusable, so a keyboard can scroll the long lines sideways (axe: scrollable-region-focusable). */}
        <pre tabIndex={0} className="overflow-x-auto px-4 pb-4 text-[12.5px] leading-relaxed text-green-200">
          <code>{reproduce.join("\n")}</code>
        </pre>
        <p className="px-4 pb-4 text-xs leading-relaxed text-slate-400">
          {isV8 ? (
            <>
              The run went from tick 0 to {grouped(world.to.tick)} on Apple M5 Ultra Metal, with no birth refused for
              lack of room. A second run of the same preset drew the lossless first and last pictures named above. The
              CPU reference and Metal agree bit for bit on the small V8 worlds the tests run; this large one ran on
              Metal alone.
            </>
          ) : isV7 ? (
            <>
              The 100,000-tick Checkpoint v10 (<code>FLV7FILE</code>) and GPU-native 4K60 3D beveled-Voronoi film ran
              end-to-end on Apple M5 Ultra Metal ({render.controllers}, 89–213 ticks/s); Reference CPU (F64) and Apple
              Metal pass Gate G4 parity across all four layouts (open, benthic, chambers, baffles) with zero
              capacity-refused births, while bit-exact digest replay holds on the same GPU route rather than across
              devices over 100k chaotic F32/F16 ticks.
            </>
          ) : isV6 ? (
            <>
              The 240,000-tick Checkpoint v8 (<code>FLV6FILE</code>) and Power-Diagram Voronoi film ran end-to-end on
              Apple M5 Ultra Metal ({render.controllers}); Reference CPU (F64) and Apple Metal pass Gate G4 parity
              across open, benthic &amp; chamber layouts (exact population match, 9.8e-6–1.4e-5 energy parity), while
              bit-exact digest replay holds on the same GPU route rather than across devices over 240k chaotic F32/F16
              ticks.
            </>
          ) : isV5 ? (
            <>
              The 100,000-tick Checkpoint v7 (<code>FLV5CK07</code>) and filmed 3,600-tick window ran end-to-end on
              Apple M5 Ultra Metal ({render.controllers}, 420–685 ticks/s); Reference CPU (F64) and Apple Metal pass
              Gate G4 parity (3.5e-5–4.5e-5 energy parity across open, benthic &amp; chamber layouts, 100% bond
              symmetry, 0 capacity-refused births).
            </>
          ) : isV4 ? (
            <>
              The 100,000-tick Checkpoint v6 (<code>FLV4CK06</code>) evolved on NVIDIA RTX 4090 CUDA and the filmed
              4,500-tick window ran on Apple M5 Ultra Metal ({render.controllers}); Reference CPU, Apple Metal and RTX
              4090 CUDA pass 3-way Gate G4 parity (5–55 ppb Metal↔CUDA energy parity, 0 memcheck errors), while
              bit-exact digest replay holds on the same GPU route rather than across devices over 100k chaotic F32/F16
              ticks.
            </>
          ) : isV3 ? (
            <>
              The 100,000-tick Checkpoint v4 evolved on NVIDIA RTX 4090 CUDA and the filmed window ran on Apple Metal (
              {render.controllers}); CPU, Metal and CUDA pass Gate G4 cross-backend parity, while bit-exact digest replay
              holds on the same GPU route rather than across devices over 100k chaotic F32/F16 ticks.
            </>
          ) : (
            <>Controllers ran on {render.controllers}; no result depends on the route.</>
          )}{" "}
          The PNG frames are flife&apos;s; the page&apos;s video encodes them with flife&apos;s own BT.709 colour chain,
          named by its SHA-256: <code className="break-all text-slate-300">{video.sha256}</code>
          {video.small ? (
            <>
              {" "}
              (on a phone, <code className="break-all text-slate-300">{video.small.sha256}</code>)
            </>
          ) : null}
          .
        </p>
      </details>
    </article>
  );
}
