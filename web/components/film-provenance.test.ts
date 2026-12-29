// Keep FilmProvenance CLI reproduction commands accurate across every V1–V8 film manifest.

import { describe, expect, test } from "bun:test";

import { filmNotes } from "@/lib/content";
import { films } from "@/lib/media";

import { reproduceCommands } from "./film-provenance";

describe("FilmProvenance reproduceCommands", () => {
  test("every V1–V8 film manifest emits its exact generation's CLI run command", () => {
    expect(films.length).toBeGreaterThanOrEqual(18);
    for (const f of films) {
      const cmds = reproduceCommands(f, filmNotes[f.id]?.config);
      expect(cmds.length).toBeGreaterThanOrEqual(3);
      const runLine = cmds[1] ?? "";
      const model = f.world.model ?? "";
      if (model.startsWith("field-ecology-v8")) {
        expect(runLine).toStartWith(`flife v8 run ${f.world.preset} `);
        // A held close-up is in the command itself, so the record needs no camera file.
        const key = f.render.camera?.keys[0];
        if (key) expect(cmds[2]).toContain(`--zoom ${key.zoom} --center ${key.center.join(",")} `);
        if (f.id === "v8-anatomy" || f.id === "v8-whorl" || f.id === "v8-chambers" || f.id === "v8-patchwork" || f.id === "v8-mosaic" || f.id === "v8-lamps" || f.id === "v8-organs" || f.id === "v8-honeycomb") {
          expect(runLine).toEndWith(`--ticks ${f.world.from.tick} --checkpoint FROM.flv8`);
          expect(cmds[2]).toStartWith("flife v8 run FROM.flv8 ");
          expect(cmds[2]).toContain(`--ticks ${f.world.to.tick - f.world.from.tick} `);
          expect(cmds[2]).toContain(`--frame-every ${f.world.every} `);
          expect(cmds[2]).toEndWith("--video world.mp4");
          expect(cmds[3]).toStartWith("# this film is that video, ");
          expect(cmds.length).toBe(4);
        } else {
          expect(runLine).toContain(`--ticks ${f.world.to.tick} `);
          expect(runLine).toEndWith("--video world.mp4");
          expect(cmds[2]).toContain(`from tick ${f.world.from.tick} on`);
        }
      } else if (model.startsWith("field-ecology-v7")) {
        expect(runLine).toStartWith("flife v7 run ");
        expect(runLine).toContain("--out-ckpt RUN/ckpt.flv7");
        expect(cmds[2]).toContain("flife v7 batch-render RUN/ckpt.flv7");
      } else if (model.startsWith("field-ecology-v6")) {
        expect(runLine).toStartWith("flife v6 run ");
        expect(runLine).toContain("--out-ckpt RUN/ckpt.fl6");
        expect(cmds[2]).toContain("flife v6 run RUN/ckpt.fl6");
        expect(cmds[2]).toContain("--epoch-dir RUN/epochs");
        expect(cmds[3]).toContain("flife v6 batch-render RUN/epochs");
      } else if (model.startsWith("field-ecology-v5")) {
        expect(runLine).toStartWith("flife v5 run ");
        expect(cmds[2]).toContain("--epoch-dir epochs_v5");
        expect(cmds[3]).toContain("flife v5 batch-render epochs_v5");
      } else if (model.startsWith("field-ecology-v4")) {
        expect(runLine).toStartWith("flife v4 run ");
        expect(cmds[2]).toContain("--epoch-dir epochs_v4");
        expect(cmds[3]).toContain("flife v4 batch-render epochs_v4");
      } else if (model.startsWith("field-ecology-v3")) {
        expect(runLine).toStartWith("flife v3 run ");
        expect(cmds[2]).toContain("--epoch-dir epochs_v3");
        expect(cmds[2]).not.toContain("EPOCHS");
      } else {
        expect(runLine).toStartWith("flife run ");
      }
    }
  });
});
