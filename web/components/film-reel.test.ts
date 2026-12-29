import { describe, expect, test } from "bun:test";

import { FILM_VERSIONS, groupFilmsByVersion, versionOfFilm } from "@/components/film-reel";
import { films } from "@/lib/media";

describe("FilmReel version grouping", () => {
  test("groups every committed film into V8, V7, V6, V5, V4, V3, V2, and V1 without losing any film", () => {
    const groups = groupFilmsByVersion(films);
    expect(groups.map((g) => g.meta.id)).toEqual(["v8", "v7", "v6", "v5", "v4", "v3", "v2", "v1"]);
    const flattened = groups.flatMap((g) => g.films.map((f) => f.id));
    expect(flattened.length).toBe(films.length);
    expect(new Set(flattened)).toEqual(new Set(films.map((f) => f.id)));
  });

  test("maps V1 confluent, V2 mechanisms, V3 pure-field, V4 biophysics, V5 biomorphs, V6 protoplasm, V7 cellular 3D, and V8 tissues to their exact versions", () => {
    const byId = new Map(films.map((f) => [f.id, versionOfFilm(f)]));
    expect(byId.get("confluent")).toBe("v1");
    expect(byId.get("confluent-veins")).toBe("v2");
    expect(byId.get("confluent-polarity")).toBe("v2");
    expect(byId.get("v3-membranes")).toBe("v3");
    expect(byId.get("v3-chambers")).toBe("v3");
    expect(byId.get("v4-genesis")).toBe("v4");
    expect(byId.get("v4-predation")).toBe("v4");
    expect(byId.get("v4-chambers")).toBe("v4");
    expect(byId.get("v5-genesis")).toBe("v5");
    expect(byId.get("v5-pelagic")).toBe("v5");
    expect(byId.get("v5-chambers")).toBe("v5");
    expect(byId.get("v6-chambers")).toBe("v6");
    expect(byId.get("v6-sunlight-garden")).toBe("v6");
    expect(byId.get("v6-protoplasm")).toBe("v6");
    expect(byId.get("v7-baffles")).toBe("v7");
    expect(byId.get("v7-neural-kimchi")).toBe("v7");
    expect(byId.get("v7-sunlight-garden")).toBe("v7");
    expect(byId.get("v8-tissue")).toBe("v8");
    expect(byId.get("v8-mosaic")).toBe("v8");
    expect(byId.get("v8-lamps")).toBe("v8");
    expect(byId.get("v8-organs")).toBe("v8");
    expect(byId.get("v8-anatomy")).toBe("v8");
    expect(byId.get("v8-honeycomb")).toBe("v8");
    expect(byId.get("v8-whorl")).toBe("v8");
    expect(byId.get("v8-chambers")).toBe("v8");
    expect(byId.get("v8-patchwork")).toBe("v8");
  });

  test("defines all eight version buckets with V8 leading", () => {
    expect(FILM_VERSIONS.map((v) => v.id)).toEqual(["v8", "v7", "v6", "v5", "v4", "v3", "v2", "v1"]);
  });
});
