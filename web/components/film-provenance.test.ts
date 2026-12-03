// Keep FilmProvenance CLI reproduction commands accurate across every V1–V7 film manifest.

import { describe, expect, test } from "bun:test";

import { filmNotes } from "@/lib/content";
import { films } from "@/lib/media";

import { reproduceCommands } from "./film-provenance";

describe("FilmProvenance reproduceCommands", () => {
  test("every V1–V7 film manifest emits its exact generation's CLI run command", () => {
    expect(films.length).toBeGreaterThanOrEqual(17);
    for (const f of films) {
      const cmds = reproduceCommands(f, filmNotes[f.id]?.config);
      expect(cmds.length).toBeGreaterThanOrEqual(3);
      const runLine = cmds[1] ?? "";
      const model = f.world.model ?? "";
      if (model.startsWith("field-ecology-v7")) {
        expect(runLine).toStartWith("flife v7 run ");
        expect(runLine).toContain("--out-ckpt RUN/ckpt.flv7");
      } else if (model.startsWith("field-ecology-v6")) {
        expect(runLine).toStartWith("flife v6 run ");
        expect(runLine).toContain("--out-ckpt RUN/ckpt.fl6");
      } else if (model.startsWith("field-ecology-v5")) {
        expect(runLine).toStartWith("flife v5 run ");
      } else if (model.startsWith("field-ecology-v4")) {
        expect(runLine).toStartWith("flife v4 run ");
      } else if (model.startsWith("field-ecology-v3")) {
        expect(runLine).toStartWith("flife v3 run ");
      } else {
        expect(runLine).toStartWith("flife run ");
      }
    }
  });
});
