// The films the page shows, in order: the hero opens on the first (lib/media.ts
// `film`), and the share card is cut from it. The zoom ladder and the controls
// are the confluent film's (lib/media.ts `filmById`). Each manifest is written
// by `bun run media -- --film <id>` (scripts/media.ts). The two after the
// confluent film are its world as field-ecology-v2 with one mechanism on;
// lib/content.ts `filmNotes` names each one's committed configuration.

import type { FilmManifest } from "@/lib/media";

import confluent from "./confluent.json";
import confluentPolarity from "./confluent-polarity.json";
import confluentVeins from "./confluent-veins.json";
import v3Chambers from "./v3-chambers.json";
import v3Membranes from "./v3-membranes.json";
import v4Chambers from "./v4-chambers.json";
import v4Genesis from "./v4-genesis.json";
import v4Predation from "./v4-predation.json";
import v5Chambers from "./v5-chambers.json";
import v5Genesis from "./v5-genesis.json";
import v5Pelagic from "./v5-pelagic.json";
import v6Chambers from "./v6-chambers.json";
import v6Protoplasm from "./v6-protoplasm.json";
import v6SunlightGarden from "./v6-sunlight-garden.json";
import v7Baffles from "./v7-baffles.json";
import v7NeuralKimchi from "./v7-neural-kimchi.json";
import v7SunlightGarden from "./v7-sunlight-garden.json";
import v8Anatomy from "./v8-anatomy.json";
import v8Chambers from "./v8-chambers.json";
import v8Honeycomb from "./v8-honeycomb.json";
import v8Lamps from "./v8-lamps.json";
import v8Mosaic from "./v8-mosaic.json";
import v8Organs from "./v8-organs.json";
import v8Patchwork from "./v8-patchwork.json";
import v8Tissue from "./v8-tissue.json";
import v8Whorl from "./v8-whorl.json";

// A JSON import types each array as a list, not a pair; scripts/media*.ts write the FilmManifest shape.
export const FILM_MANIFESTS = [
  v8Anatomy,
  v8Whorl,
  v8Chambers,
  v8Patchwork,
  v8Organs,
  v8Honeycomb,
  v8Lamps,
  v8Mosaic,
  v8Tissue,
  v7Baffles,
  v7NeuralKimchi,
  v7SunlightGarden,
  v6Chambers,
  v6SunlightGarden,
  v6Protoplasm,
  v5Genesis,
  v5Pelagic,
  v5Chambers,
  v4Genesis,
  v4Predation,
  v4Chambers,
  v3Membranes,
  v3Chambers,
  confluent,
  confluentVeins,
  confluentPolarity,
] as unknown as FilmManifest[];
