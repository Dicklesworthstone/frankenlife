"use strict";

// Integer tokens are read before conversion: native seeds, ticks and ordinals
// are u64 identities, not JavaScript safe integers. No dependencies or network.
const TRAJECTORY_SCHEMA = "frankenlife.trajectories.v1";
const LIMITS = Object.freeze({
  fileBytes: 32 * 1024 * 1024, lineBytes: 8 * 1024 * 1024,
  points: 50000, seedValues: 100000, seeds: 4096, runs: 8192, conditions: 64,
});
const U64_MAX = 18446744073709551615n;
const SPLITS = ["discovery", "held-out"];
const MEASURE_NAMES = [
  "population", "field_energy", "organism_energy", "live_lineages", "lineage_entropy",
  "mean_speed", "moving_fraction", "occupied_fraction", "organism_morisita",
  "organism_morans_i", "field_gini", "field_morans_i", "field_top_decile_share",
  "nutrient_energy", "trail_energy", "region_live", "region_lineages_alive",
  "region_cells", "region_organism_energy", "region_field_energy",
  "region_nutrient_energy", "region_trail_energy", "region_total_energy",
  "cumulative_births", "cumulative_deaths", "cumulative_attempted_births",
  "cumulative_refused_births", "cumulative_emission_paid", "cumulative_uptake_granted",
  "cumulative_injected", "cumulative_removed", "cumulative_dissipated",
];
const SAMPLED_MEASURES = new Set(MEASURE_NAMES.slice(5, 13));
const AGGREGATES = ["control_mean", "condition_mean", "delta_mean", "delta_min", "delta_max"];

function insist(condition, message) {
  if (!condition) throw new Error(message);
}

function object(value, label) {
  insist(value !== null && typeof value === "object" && !Array.isArray(value), label + " must be an object.");
  return value;
}

function string(value, label, maximum = 2048) {
  insist(typeof value === "string" && value.length > 0 && value.length <= maximum, label + " must be a nonempty bounded string.");
  return value;
}

function u64(value, label) {
  insist(typeof value === "bigint" && value >= 0n && value <= U64_MAX, label + " must be an unsigned 64-bit integer.");
  return value;
}

function finite(value, label) {
  insist(typeof value === "number" || typeof value === "bigint", label + " must be a finite number.");
  const result = Number(value);
  insist(Number.isFinite(result), label + " must be a finite number.");
  return result;
}

function list(value, label, maximum) {
  insist(Array.isArray(value) && value.length <= maximum, label + " must be an array within the viewer limit.");
  return value;
}

function hash(value, label) {
  insist(typeof value === "string" && /^[a-f0-9]{64}$/.test(value), label + " must be a lowercase SHA-256.");
  return value;
}

function losslessJson(text) {
  let at = 0;
  let nodes = 0;
  const whitespace = () => {
    while (at < text.length && (text[at] === " " || text[at] === "\t" || text[at] === "\r" || text[at] === "\n")) at++;
  };
  const quoted = () => {
    const start = at++;
    while (at < text.length) {
      const character = text[at++];
      if (character === '"') return JSON.parse(text.slice(start, at));
      if (character === "\\") at++;
      else insist(character.charCodeAt(0) >= 32, "Invalid JSON string.");
    }
    throw new Error("Unterminated JSON string.");
  };
  const read = depth => {
    insist(depth <= 32 && ++nodes <= 1000000, "JSON record exceeds the nesting or value limit.");
    whitespace();
    const character = text[at];
    if (character === '"') return quoted();
    if (character === "{" || character === "[") {
      const dictionary = character === "{";
      const result = dictionary ? Object.create(null) : [];
      const closing = dictionary ? "}" : "]";
      at++;
      whitespace();
      if (text[at] === closing) { at++; return result; }
      while (at < text.length) {
        whitespace();
        if (dictionary) {
          insist(text[at] === '"', "Expected a JSON object key.");
          const key = quoted();
          insist(!Object.hasOwn(result, key), "Duplicate JSON key: " + key);
          whitespace();
          insist(text[at++] === ":", "Expected a JSON colon.");
          result[key] = read(depth + 1);
        } else {
          result.push(read(depth + 1));
        }
        whitespace();
        if (text[at] === closing) { at++; return result; }
        insist(text[at++] === ",", "Expected a JSON separator.");
      }
      throw new Error("Unterminated JSON container.");
    }
    for (const [literal, value] of [["true", true], ["false", false], ["null", null]]) {
      if (text.startsWith(literal, at)) { at += literal.length; return value; }
    }
    const token = /^-?(?:0|[1-9]\d*)(?:\.\d+)?(?:[eE][+-]?\d+)?/.exec(text.slice(at));
    insist(token && token[0].length <= 64, "Invalid or oversized JSON number.");
    at += token[0].length;
    if (!/[.eE]/.test(token[0]) && token[0] !== "-0") return BigInt(token[0]);
    const value = Number(token[0]);
    insist(Number.isFinite(value), "JSON number is not finite.");
    return value;
  };
  const result = read(0);
  whitespace();
  insist(at === text.length, "Unexpected data after a JSON value.");
  return result;
}

function exactJson(value, depth = 0) {
  if (typeof value === "bigint") return value.toString();
  if (value === null || typeof value !== "object") return JSON.stringify(value);
  const indentation = "  ".repeat(depth + 1);
  const parts = Array.isArray(value)
    ? value.map(item => exactJson(item, depth + 1))
    : Object.entries(value).map(([key, item]) => JSON.stringify(key) + ": " + exactJson(item, depth + 1));
  const brackets = Array.isArray(value) ? ["[", "]"] : ["{", "}"];
  return parts.length ? brackets[0] + "\n" + indentation + parts.join(",\n" + indentation) + "\n" + "  ".repeat(depth) + brackets[1] : brackets.join("");
}

function validateIntervention(command) {
  object(command, "Intervention");
  u64(command.tick, "Intervention tick");
  const kind = string(command.kind, "Intervention kind");
  const cellKinds = ["inject-energy", "inject-material", "introduce-organisms", "introduce-clones"];
  const regionKinds = ["inject-energy-region", "inject-material-region", "inject-trail-region", "remove-field-region", "remove-organisms"];
  insist([...cellKinds, ...regionKinds, "edit-source", "shift-source"].includes(kind), "Unknown intervention kind.");
  const array = (field, length, integer = false) => {
    list(command[field], "Intervention " + field, length);
    insist(command[field].length === length, "Incorrect intervention " + field + " length.");
    command[field].forEach(value => integer
      ? insist(u64(value, field) <= 4294967295n, field + " is outside u32.")
      : finite(value, field));
  };
  if (cellKinds.includes(kind)) array("cell", 2, true);
  if (regionKinds.includes(kind)) { array("center", 2); finite(command.radius, "Intervention radius"); }
  if (kind.startsWith("inject-")) finite(command.amount, "Intervention amount");
  if (["inject-material", "inject-material-region", "edit-source"].includes(kind)) array("direction", 32);
  if (kind === "inject-trail-region") array("direction", 8);
  if (kind === "remove-field-region") {
    insist(["nutrient", "trail"].includes(command.carrier), "Unknown field carrier.");
    finite(command.fraction, "Removal fraction");
  }
  if (kind === "remove-organisms") insist(["remove", "dissipate", "recycle"].includes(command.disposition), "Unknown removal disposition.");
  if (kind === "edit-source" || kind === "shift-source") insist(u64(command.source, "Source index") <= 4294967295n, "Source index is outside u32.");
  if (kind === "edit-source") finite(command.power, "Source power");
  if (kind === "shift-source") array("displacement", 2);
  if (kind === "introduce-organisms" || kind === "introduce-clones") {
    insist(u64(command.count, "Introduction count") <= 4294967295n, "Introduction count is outside u32.");
    finite(command.energy, "Introduction energy");
  }
  if (kind === "introduce-clones") u64(command.donor, "Clone donor");
}

function validateHeader(header) {
  hash(header.experiment, "Experiment identity");
  string(header.name, "Experiment name");
  string(header.control, "Control condition");
  u64(header.ticks, "Requested horizon");
  insist(u64(header.metrics_every, "Metric cadence") > 0n, "Metric cadence must be positive.");
  insist(header.alignment === "union of recorded committed ticks; exact seed pairs; no interpolation", "Unsupported alignment policy.");
  insist(header.history === "all validated historical observations, regardless of final run status", "Unsupported history policy.");
  if (Object.hasOwn(header, "per_seed")) insist(typeof header.per_seed === "boolean", "per_seed must be a boolean.");
  object(header.seeds, "Seed splits");
  const allSeeds = new Set();
  for (const key of ["discovery", "held_out"]) {
    header.seeds[key] = list(header.seeds[key], key + " seeds", LIMITS.seeds).map(value => {
      const seed = u64(value, "Seed").toString();
      insist(!allSeeds.has(seed), "Seed identities are duplicated or the splits overlap.");
      allSeeds.add(seed);
      return seed;
    });
  }
  insist(allSeeds.size > 0 && allSeeds.size <= LIMITS.seeds, "The declared seed count is empty or exceeds the viewer limit.");
  const conditions = new Set();
  list(header.conditions, "Conditions", LIMITS.conditions).forEach(condition => {
    object(condition, "Condition");
    string(condition.name, "Condition name");
    insist(!conditions.has(condition.name), "Condition names must be unique.");
    conditions.add(condition.name);
    insist(condition.ablation === null || typeof condition.ablation === "string", "Condition ablation must be a string or null.");
    object(condition.set, "Condition overrides");
    insist(Object.keys(condition.set).length <= 1024, "Too many condition overrides.");
    for (const [key, value] of Object.entries(condition.set)) { string(key, "Override key"); string(value, "Override value", 16384); }
    if (Object.hasOwn(condition, "v1_compat")) insist(typeof condition.v1_compat === "boolean", "v1_compat must be a boolean.");
    for (const key of ["disable", "enable"]) {
      if (Object.hasOwn(condition, key)) list(condition[key], key, 128).forEach(value => string(value, key));
    }
    if (Object.hasOwn(condition, "interventions")) list(condition.interventions, "Interventions", 4096).forEach(validateIntervention);
  });
  insist(conditions.has(header.control), "The declared control condition is absent.");
  list(header.measures, "Measures", MEASURE_NAMES.length);
  insist(header.measures.length > 0 && new Set(header.measures).size === header.measures.length, "Measures must be nonempty and unique.");
  header.measures.forEach(name => insist(MEASURE_NAMES.includes(name), "Unsupported trajectory measure: " + name));
  list(header.definitions, "Measure definitions", MEASURE_NAMES.length);
  insist(header.definitions.length === header.measures.length, "Measure definitions do not match the selected measures.");
  header.definitions.forEach((definition, index) => {
    object(definition, "Measure definition");
    insist(definition.name === header.measures[index], "Measure definitions are out of order.");
    string(definition.basis, "Measurement basis");
    string(definition.units, "Measurement units");
  });
  if (Object.hasOwn(header, "measurement_region")) {
    const region = object(header.measurement_region, "Measurement region");
    list(region.center, "Region center", 2);
    insist(region.center.length === 2, "Region center must have two coordinates.");
    region.center = region.center.map(value => finite(value, "Region coordinate"));
    region.radius = finite(region.radius, "Region radius");
    insist(region.center.every(value => value >= 0) && region.radius > 0, "Invalid periodic measurement disk.");
  }
  insist(!header.measures.some(name => name.startsWith("region_")) || header.measurement_region, "Regional measures require a measurement disk.");
  return header;
}

function seedList(header, split) {
  insist(SPLITS.includes(split), "Unknown seed split.");
  return header.seeds[split === "held-out" ? "held_out" : split];
}

function runKey(condition, split, seed) { return JSON.stringify([condition, split, seed]); }
function groupKey(condition, split) { return JSON.stringify([condition, split]); }

function validateRun(run, header) {
  u64(run.ordinal, "Run ordinal");
  insist(header.conditions.some(condition => condition.name === run.condition), "Run names an unknown condition.");
  run.seed = u64(run.seed, "Run seed").toString();
  insist(seedList(header, run.split).includes(run.seed), "Run seed is outside its declared split.");
  insist(["reached", "capacity-paused", "failed", "error"].includes(run.status), "Unknown run ending.");
  u64(run.final_tick, "Run final tick");
  u64(run.samples, "Run sample count");
  hash(run.records_sha256, "Source artifact identity");
  if (run.digest !== null) hash(run.digest, "Final state digest");
  if (run.config_hash !== "") hash(run.config_hash, "Configuration identity");
  else insist(run.status === "error" && run.samples === 0n, "Only an early configuration error can have an empty config hash.");
  if (run.status !== "error") {
    insist(run.digest !== null && run.final_tick <= header.ticks, "Run ending contradicts its horizon or digest.");
    insist(run.status !== "reached" || run.final_tick === header.ticks, "A reached run did not reach the requested horizon.");
  }
  if (run.samples === 0n) {
    insist(run.first_tick === null && run.last_tick === null, "A run without samples must have null observed ticks.");
    insist(run.status === "error" || run.final_tick === 0n, "A non-error run is missing its final observation.");
  } else {
    u64(run.first_tick, "First observed tick");
    u64(run.last_tick, "Last observed tick");
    insist(run.first_tick > 0n && run.first_tick <= run.last_tick && run.last_tick <= header.ticks, "Invalid observed tick range.");
    insist((run.samples === 1n) === (run.first_tick === run.last_tick) && run.samples <= run.last_tick - run.first_tick + 1n, "Run sample count contradicts its observed ticks.");
    insist(run.status === "error" || run.last_tick === run.final_tick, "Run final tick does not match its final observation.");
  }
  const sampled = header.measures.some(measure => SAMPLED_MEASURES.has(measure));
  const hasEpochs = Object.hasOwn(run, "first_epoch") || Object.hasOwn(run, "last_epoch");
  insist(hasEpochs === (sampled && run.samples > 0n), "Sampled-source epoch metadata is incomplete or unexpected.");
  if (hasEpochs) {
    u64(run.first_epoch, "First source epoch");
    u64(run.last_epoch, "Last source epoch");
    insist(run.first_epoch <= run.last_epoch && (run.samples === 1n) === (run.first_epoch === run.last_epoch)
      && run.samples <= run.last_epoch - run.first_epoch + 1n, "Source epochs contradict the observation count.");
  }
  return run;
}

function comparisonGroups(header, runs) {
  const groups = [];
  for (const split of SPLITS) {
    for (const condition of header.conditions) {
      if (condition.name === header.control || !runs.some(run => run.condition === condition.name && run.split === split)) continue;
      groups.push({
        condition: condition.name, split, seeds: seedList(header, split),
        ticks: [], measures: new Map(header.measures.map(measure => [measure, []])),
      });
    }
  }
  return groups;
}

// Individual values come from the native reader, never from dividing or
// distributing aggregate statistics. Observation flags distinguish a missing
// exact-tick sample from a recorded metric whose value is undefined.
function validateSeedValues(point, header, group, runs) {
  insist(Object.hasOwn(point, "seed_values") === (header.per_seed === true), "Per-seed values do not match the export declaration.");
  if (!header.per_seed) return;
  list(point.seed_values, "Per-seed values", group.seeds.length);
  insist(point.seed_values.length === group.seeds.length, "Per-seed values must cover the complete declared split.");
  const coverage = Object.fromEntries(["paired_seeds", "unpaired_seeds", "undefined_seeds"].map(key => [key, new Set(point[key])]));
  const means = { control_mean: 0, condition_mean: 0, delta_mean: 0 };
  let count = 0, minimum = Infinity, maximum = -Infinity;
  const mean = (previous, value, n) => {
    const positive = number => number >= 0 && !Object.is(number, -0);
    return positive(previous) === positive(value)
      ? previous + (value - previous) / n
      : previous * (1 - 1 / n) + value / n;
  };
  point.seed_values.forEach((value, index) => {
    object(value, "Per-seed observation");
    value.seed = u64(value.seed, "Observation seed").toString();
    insist(value.seed === group.seeds[index], "Per-seed observations must follow the declared seed order exactly.");
    for (const [role, condition] of [["control", header.control], ["condition", group.condition]]) {
      const observed = value[role + "_observed"];
      insist(typeof observed === "boolean", "Per-seed observation flags must be booleans.");
      if (value[role] !== null) value[role] = finite(value[role], "Per-seed " + role);
      insist(observed || value[role] === null, "An absent observation cannot have a value.");
      const run = runs.get(runKey(condition, group.split, value.seed));
      if (observed) {
        insist(run && run.samples > 0n && run.first_tick <= point.tick && run.last_tick >= point.tick,
          "Per-seed observation has no corresponding run history at this tick.");
        insist(!point.measure.startsWith("cumulative_") || (value[role] !== null && value[role] >= 0),
          "An observed cumulative total must be defined and nonnegative.");
      } else {
        insist(!run || run.samples === 0n || (run.first_tick !== point.tick && run.last_tick !== point.tick),
          "A missing per-seed observation contradicts a run's recorded endpoint.");
      }
    }
    const category = !value.control_observed || !value.condition_observed ? "unpaired_seeds"
      : value.control === null || value.condition === null ? "undefined_seeds" : "paired_seeds";
    insist(coverage[category].has(value.seed), "Per-seed values contradict paired, unpaired or undefined coverage.");
    if (category !== "paired_seeds") {
      insist(value.delta === null, "An incomplete seed pair must have an undefined difference.");
      return;
    }
    value.delta = finite(value.delta, "Per-seed difference");
    insist(value.delta === value.condition - value.control, "Per-seed difference does not equal treatment minus control.");
    count++;
    means.control_mean = mean(means.control_mean, value.control, count);
    means.condition_mean = mean(means.condition_mean, value.condition, count);
    means.delta_mean = mean(means.delta_mean, value.delta, count);
    minimum = Math.min(minimum, value.delta);
    maximum = Math.max(maximum, value.delta);
  });
  insist(count === point.n, "Per-seed paired count disagrees with n.");
  if (count) {
    insist(point.delta_min === minimum && point.delta_max === maximum, "Per-seed differences disagree with the aggregate range.");
    for (const [key, expected] of Object.entries(means)) {
      const scale = Math.max(Math.abs(expected), Math.abs(point[key]), Number.MIN_VALUE);
      insist(Math.abs(expected / scale - point[key] / scale) <= 16 * Number.EPSILON,
        "Per-seed values disagree with " + key + ".");
    }
  }
}

function validatePoint(point, header, group, runs) {
  insist(point.control === header.control, "Point names the wrong control.");
  insist(point.condition === group.condition && point.split === group.split, "Point names an unplanned comparison.");
  u64(point.tick, "Observed tick");
  insist(point.tick > 0n && point.tick <= header.ticks, "Point tick is outside the requested horizon.");
  const definition = header.definitions.find(item => item.name === point.measure);
  insist(definition && point.basis === definition.basis, "Point measure or basis contradicts its definition.");
  insist(u64(point.n, "Paired sample count") <= BigInt(group.seeds.length), "Paired count exceeds the seed split.");
  point.n = Number(point.n);
  const partition = new Set();
  const seedPositions = new Map(group.seeds.map((seed, index) => [seed, index]));
  for (const key of ["paired_seeds", "unpaired_seeds", "undefined_seeds"]) {
    let previous = -1;
    point[key] = list(point[key], key, group.seeds.length).map(value => {
      const seed = u64(value, "Coverage seed").toString();
      const index = seedPositions.get(seed);
      insist(index !== undefined && index > previous && !partition.has(seed), "Seed coverage is duplicated, undeclared or out of declaration order.");
      previous = index;
      partition.add(seed);
      const sides = [header.control, group.condition].map(condition => runs.get(runKey(condition, group.split, seed)));
      if (key !== "unpaired_seeds") {
        for (const run of sides) {
          insist(run && run.samples > 0n && run.first_tick <= point.tick && run.last_tick >= point.tick, "Covered seed has no corresponding run history at this tick.");
        }
      } else {
        insist(!sides.every(run => run && run.samples > 0n && (run.first_tick === point.tick || run.last_tick === point.tick)),
          "Unpaired coverage contradicts both runs' observed endpoint ticks.");
      }
      return seed;
    });
  }
  insist(partition.size === group.seeds.length && point.n === point.paired_seeds.length, "Seed coverage does not partition the full split or match n.");
  const cumulative = point.measure.startsWith("cumulative_");
  insist(!cumulative || point.undefined_seeds.length === 0, "A recorded cumulative prefix is always defined, including zero.");
  for (const key of AGGREGATES) {
    if (point.n === 0) insist(point[key] === null, "A point with no defined pairs must have null aggregates.");
    else point[key] = finite(point[key], key);
  }
  if (point.n > 0) {
    insist(!cumulative || (point.control_mean >= 0 && point.condition_mean >= 0), "Cumulative counts and paid energy totals cannot be negative.");
    const scale = Math.max(Math.abs(point.delta_min), Math.abs(point.delta_max), Math.abs(point.delta_mean), 1);
    const tolerance = 16 * Number.EPSILON;
    insist(point.delta_min <= point.delta_max
      && point.delta_mean / scale >= point.delta_min / scale - tolerance
      && point.delta_mean / scale <= point.delta_max / scale + tolerance, "Paired difference mean is outside its observed range.");
  }
  validateSeedValues(point, header, group, runs);
  return point;
}

// Aggregates cannot reveal every individual interior observation. They can
// establish endpoint presence and a lower bound from explicitly paired ticks.
function validateGroupHistory(group, header, runIndex) {
  const firstMeasure = group.measures.get(header.measures[0]);
  const tickSet = new Set(group.ticks.map(String));
  if (header.per_seed) {
    const observed = new Map(group.seeds.map(seed => [seed, [0n, 0n]]));
    for (const point of firstMeasure) {
      for (const value of point.seed_values) {
        const counts = observed.get(value.seed);
        if (value.control_observed) counts[0]++;
        if (value.condition_observed) counts[1]++;
      }
    }
    for (const seed of group.seeds) {
      for (const [side, condition] of [header.control, group.condition].entries()) {
        const run = runIndex.get(runKey(condition, group.split, seed));
        if (run?.samples > 0n) insist(tickSet.has(String(run.first_tick)) && tickSet.has(String(run.last_tick)),
          "Comparison omits a run's first or last observed tick.");
        insist(observed.get(seed)[side] === (run?.samples ?? 0n), "Per-seed observations disagree with the run sample count.");
      }
    }
    return;
  }
  const together = new Map(group.seeds.map(seed => [seed, new Set()]));
  for (const point of firstMeasure) {
    for (const seed of [...point.paired_seeds, ...point.undefined_seeds]) together.get(seed).add(String(point.tick));
  }
  for (const seed of group.seeds) {
    for (const condition of [header.control, group.condition]) {
      const run = runIndex.get(runKey(condition, group.split, seed));
      if (!run || run.samples === 0n) continue;
      insist(tickSet.has(String(run.first_tick)) && tickSet.has(String(run.last_tick)), "Comparison omits a run's first or last observed tick.");
      const required = new Set([String(run.first_tick), String(run.last_tick), ...together.get(seed)]);
      const possible = group.ticks.filter(tick => tick >= run.first_tick && tick <= run.last_tick).length;
      insist(BigInt(required.size) <= run.samples && run.samples <= BigInt(possible), "Run sample count contradicts comparison coverage.");
    }
  }
}

function parseTrajectories(text) {
  insist(typeof text === "string", "Trajectory input must be text.");
  insist(text.length <= LIMITS.fileBytes && new TextEncoder().encode(text).byteLength <= LIMITS.fileBytes, "Trajectory file exceeds 32 MiB.");
  const rows = text.split("\n");
  let header = null;
  let groups = null;
  let groupIndex = null;
  const runs = [];
  const runIndex = new Map();
  let ended = false;
  let pointCount = 0;
  let seedValueCount = 0;
  let previousGroup = -1;
  let expectedMeasure = 0;
  let previousUnpaired = "";
  let previousObserved = "";
  let end = null;
  for (let line = 0; line < rows.length; line++) {
    const row = rows[line].trim();
    if (row === "") continue;
    try {
      insist(!ended, "There are records after the end marker.");
      insist(row.length <= LIMITS.lineBytes && new TextEncoder().encode(row).byteLength <= LIMITS.lineBytes, "Record exceeds 8 MiB.");
      const record = object(losslessJson(row), "Record");
      insist(record.schema === TRAJECTORY_SCHEMA, "Unsupported trajectory schema.");
      if (record.record === "start") {
        insist(!header, "Duplicate or misplaced start record.");
        header = validateHeader(record);
      } else {
        insist(header, "A start record must come first.");
        if (record.record === "run") {
          insist(!groups, "Run records must precede measurement points.");
          insist(runs.length < LIMITS.runs, "Run count exceeds the viewer limit.");
          const run = validateRun(record, header);
          const key = runKey(run.condition, run.split, run.seed);
          insist(!runIndex.has(key) && (!runs.length || run.ordinal > runs[runs.length - 1].ordinal), "Run identities are duplicated or ordinals are not increasing.");
          runs.push(run);
          runIndex.set(key, run);
        } else {
          if (!groups) {
            groups = comparisonGroups(header, runs);
            groupIndex = new Map(groups.map((group, index) => [groupKey(group.condition, group.split), index]));
            insist(groups.length > 0 && runs.some(run => run.samples > 0n), "Export has no comparison or recorded history.");
          }
          if (record.record === "point") {
            insist(pointCount < LIMITS.points, "Point count exceeds the viewer limit.");
            const index = groupIndex.get(groupKey(record.condition, record.split));
            insist(index !== undefined && index >= previousGroup, "Point comparisons are unplanned or out of order.");
            const group = groups[index];
            if (index !== previousGroup) {
              insist(expectedMeasure === 0, "Comparison ended before all selected measures were present.");
              previousGroup = index;
            }
            insist(record.measure === header.measures[expectedMeasure], "A recorded tick is missing, repeating or reordering a selected measure.");
            if (header.per_seed) {
              seedValueCount += list(record.seed_values, "Per-seed values", group.seeds.length).length;
              insist(seedValueCount <= LIMITS.seedValues, "Per-seed observation count exceeds the viewer limit.");
            }
            const point = validatePoint(record, header, group, runIndex);
            const observed = header.per_seed
              ? point.seed_values.map(value => String(Number(value.control_observed)) + Number(value.condition_observed)).join("") : "";
            if (expectedMeasure === 0) {
              insist(group.ticks.length === 0 || point.tick > group.ticks[group.ticks.length - 1], "Observed ticks must increase.");
              group.ticks.push(point.tick);
              previousUnpaired = point.unpaired_seeds.join(",");
              previousObserved = observed;
            } else {
              insist(point.tick === group.ticks[group.ticks.length - 1], "Selected measures do not share the same recorded ticks.");
              insist(point.unpaired_seeds.join(",") === previousUnpaired, "Missing observation coverage changes between measures at one tick.");
              insist(observed === previousObserved, "Per-seed observation flags change between measures at one tick.");
            }
            group.measures.get(point.measure).push(point);
            expectedMeasure = (expectedMeasure + 1) % header.measures.length;
            pointCount++;
          } else {
            insist(record.record === "end", "Unknown trajectory record kind.");
            insist(expectedMeasure === 0, "Export ended before all selected measures were present.");
            insist(u64(record.points, "End point count") === BigInt(pointCount), "End point count does not match the stream.");
            insist(u64(record.comparisons, "End comparison count") === BigInt(groups.length), "End comparison count does not match cataloged treatment splits.");
            end = record;
            ended = true;
          }
        }
      }
    } catch (error) {
      throw new Error("Line " + (line + 1) + ": " + error.message);
    }
  }
  insist(header && ended, "Incomplete export: both start and end records are required.");
  groups.forEach(group => validateGroupHistory(group, header, runIndex));
  return { header, runs, runIndex, groups, pointCount, seedValueCount, end };
}
function seriesFor(report, condition, split, measure, seed = "") {
  const group = report.groups.find(item => item.condition === condition && item.split === split);
  const points = group ? group.measures.get(measure) || [] : [];
  if (seed === "") return points;
  insist(report.header.per_seed === true, "This export has no individual seed values; export with --per-seed.");
  const index = seedList(report.header, split).indexOf(seed);
  insist(index >= 0, "The selected seed is outside this split.");
  return points.map(point => {
    const value = point.seed_values[index];
    return { ...point, seed_value: value, control_mean: value.control, condition_mean: value.condition,
      delta_mean: value.delta, delta_min: value.delta, delta_max: value.delta };
  });
}

function observationStatus(value, observed) {
  return !observed ? "No observation at this tick" : value === null ? "Observed; value undefined" : "Observed; value defined";
}

function measureDescription(definition) {
  const declared = definition.basis + " · Units: " + definition.units;
  return definition.name.startsWith("cumulative_")
    ? declared + ". These are totals from tick 0, not instantaneous values or per-window amounts. Paired means can decrease when the seed cohort changes."
    : declared;
}

function exactTickIndex(points, value) {
  if (typeof value !== "string" || !/^\d{1,20}$/.test(value)) return -1;
  const target = BigInt(value);
  if (target > U64_MAX) return -1;
  let low = 0;
  let high = points.length;
  while (low < high) {
    const middle = Math.floor((low + high) / 2);
    if (points[middle].tick < target) low = middle + 1;
    else high = middle;
  }
  return low < points.length && points[low].tick === target ? low : -1;
}

function valueDomain(points, keys) {
  let minimum = Infinity;
  let maximum = -Infinity;
  for (const point of points) {
    for (const key of keys) {
      const value = point[key];
      if (value === null) continue;
      minimum = Math.min(minimum, value);
      maximum = Math.max(maximum, value);
    }
  }
  if (minimum === Infinity) return null;
  const scale = Math.max(Math.abs(minimum), Math.abs(maximum), Number.MIN_VALUE);
  const bottom = minimum / scale;
  const span = maximum / scale - bottom;
  return {
    minimum, maximum,
    y: value => value === null ? null : (span === 0 ? 0.5 : 1 - (value / scale - bottom) / span),
  };
}

function chartModel(points) {
  const means = valueDomain(points, ["control_mean", "condition_mean"]);
  const deltas = valueDomain(points, ["delta_min", "delta_max", "delta_mean"]);
  const first = points.length ? points[0].tick : 0n;
  const span = points.length ? points[points.length - 1].tick - first : 0n;
  return {
    means, deltas,
    points: points.map(point => ({
      // Subtract in integer space first, preserving adjacent very large ticks.
      x: span === 0n ? 0.5 : Number(point.tick - first) / Number(span),
      control: means ? means.y(point.control_mean) : null,
      condition: means ? means.y(point.condition_mean) : null,
      delta: deltas ? deltas.y(point.delta_mean) : null,
      low: deltas ? deltas.y(point.delta_min) : null,
      high: deltas ? deltas.y(point.delta_max) : null,
    })),
  };
}

function nearestPoint(coordinates, position) {
  if (!coordinates.length || !Number.isFinite(position)) return -1;
  let low = 0;
  let high = coordinates.length;
  while (low < high) {
    const middle = Math.floor((low + high) / 2);
    if (coordinates[middle].x < position) low = middle + 1;
    else high = middle;
  }
  if (low === 0) return 0;
  if (low === coordinates.length) return low - 1;
  return position - coordinates[low - 1].x <= coordinates[low].x - position ? low - 1 : low;
}

// Failed or superseded reads retain the previous fully validated report.
function createLocalLoader(onState = () => {}) {
  let revision = 0;
  let state = { report: null, filename: "", busy: false, error: null };
  const emit = update => { state = { ...state, ...update }; onState(state); };
  return {
    get state() { return state; },
    async load(file) {
      const ticket = ++revision;
      emit({ busy: true, error: null });
      try {
        insist(file && Number.isSafeInteger(file.size) && file.size > 0 && file.size <= LIMITS.fileBytes, "Choose a nonempty trajectory file of at most 32 MiB.");
        const report = parseTrajectories(await file.text());
        if (ticket !== revision) return false;
        emit({ report, filename: String(file.name || "Local trajectory export"), busy: false, error: null });
        return true;
      } catch (error) {
        if (ticket === revision) emit({ busy: false, error: error.message });
        return false;
      }
    },
  };
}

function formatValue(value, compact = false) {
  if (value === null) return "Undefined (no defined pair)";
  if (Object.is(value, -0)) return "-0";
  return compact && value !== 0 ? value.toPrecision(5) : String(value);
}

function startTrajectoryViewer() {
  const byId = id => document.getElementById(id);
  const ui = Object.fromEntries([
    "trajectory-file", "load-status", "experiment", "experiment-name",
    "experiment-facts", "region", "condition", "split", "measure",
    "seed", "seed-status", "cohort-note", "value-kind", "chart-note", "coverage-help",
    "measure-definition", "series-status", "plots", "means-chart",
    "delta-chart", "point-seek", "previous-point", "next-point",
    "tick-form", "tick-input", "tick-status", "point-status",
    "point-caption", "point-values", "point-coverage", "runs-caption",
    "run-rows", "run-identities", "condition-details", "provenance",
  ].map(id => [id, byId(id)]));
  let report = null;
  let points = [];
  let geometry = chartModel([]);
  let selected = 0;
  const element = (tag, text) => {
    const result = document.createElement(tag);
    if (text !== undefined) result.textContent = String(text);
    return result;
  };
  const facts = (target, entries) => {
    target.replaceChildren(...entries.map(([label, value]) => {
      const item = element("div");
      item.append(element("dt", label), element("dd", value));
      return item;
    }));
  };
  const options = (target, entries) => {
    target.replaceChildren(...entries.map(([value, label]) => {
      const option = element("option", label);
      option.value = value;
      return option;
    }));
  };

  function draw(canvas, delta) {
    const width = Math.max(canvas.clientWidth, 280);
    const height = 272;
    const density = Math.min(window.devicePixelRatio || 1, 3);
    canvas.width = Math.round(width * density);
    canvas.height = Math.round(height * density);
    const context = canvas.getContext("2d");
    if (!context) return;
    context.scale(density, density);
    const left = 82;
    const right = width - 20;
    const top = 25;
    const bottom = height - 46;
    const domain = delta ? geometry.deltas : geometry.means;
    const x = value => left + value * (right - left);
    const y = value => top + value * (bottom - top);
    context.font = "12px system-ui, sans-serif";
    context.fillStyle = "#bacdc2";
    context.strokeStyle = "#496051";
    context.beginPath();
    context.moveTo(left, top);
    context.lineTo(left, bottom);
    context.lineTo(right, bottom);
    context.stroke();
    if (domain) {
      context.textAlign = "right";
      context.fillText(formatValue(domain.maximum, true), left - 8, top + 4, left - 12);
      context.fillText(formatValue(domain.minimum, true), left - 8, bottom + 4, left - 12);
      if (delta && domain.minimum < 0 && domain.maximum > 0) {
        context.setLineDash([3, 4]);
        context.beginPath();
        context.moveTo(left, y(domain.y(0)));
        context.lineTo(right, y(domain.y(0)));
        context.stroke();
        context.setLineDash([]);
      }
    } else {
      context.textAlign = "center";
      context.fillText(delta ? "No defined pairs in this series" : "No defined observations in this series",
        (left + right) / 2, (top + bottom) / 2, right - left);
    }
    if (!points.length) return;
    context.textAlign = "left";
    context.fillText(String(points[0].tick), left, height - 22, (right - left) / 2);
    if (points.length > 1) {
      context.textAlign = "right";
      context.fillText(String(points[points.length - 1].tick), right, height - 22, (right - left) / 2);
    }
    context.textAlign = "center";
    context.fillText("Observed simulation tick", (left + right) / 2, height - 3);
    for (const point of geometry.points) {
      const px = x(point.x);
      if (delta ? point.delta === null : point.control === null && point.condition === null) {
        // No value marker is placed on the numerical axis for an undefined tick.
        context.fillStyle = "#718b7c";
        context.fillRect(px - 1, bottom + 5, 2, 4);
        continue;
      }
      if (delta) {
        context.strokeStyle = "#a9c5ff";
        context.beginPath();
        context.moveTo(px, y(point.high));
        context.lineTo(px, y(point.low));
        context.stroke();
        context.fillStyle = "#a9c5ff";
        context.beginPath();
        context.arc(px, y(point.delta), 2.7, 0, Math.PI * 2);
        context.fill();
      } else {
        if (point.control !== null) {
          context.fillStyle = "#76e39b";
          context.beginPath();
          context.arc(px, y(point.control), 3, 0, Math.PI * 2);
          context.fill();
        }
        if (point.condition !== null) {
          context.fillStyle = "#f4b866";
          context.fillRect(px - 2.6, y(point.condition) - 2.6, 5.2, 5.2);
        }
      }
    }
    const current = geometry.points[selected];
    if (current) {
      context.strokeStyle = "#eff9f4";
      context.setLineDash([2, 3]);
      context.beginPath();
      context.moveTo(x(current.x), top);
      context.lineTo(x(current.x), bottom + 9);
      context.stroke();
      context.setLineDash([]);
    }
  }

  function drawPlots() {
    if (ui.plots.hidden) return;
    draw(ui["means-chart"], false);
    draw(ui["delta-chart"], true);
  }

  function inspect(index) {
    if (!points.length) return;
    selected = Math.max(0, Math.min(points.length - 1, index));
    const point = points[selected];
    const value = point.seed_value;
    const coverage = value
      ? "seed " + value.seed + " · control: " + observationStatus(value.control, value.control_observed)
        + " · treatment: " + observationStatus(value.condition, value.condition_observed)
      : point.n + " paired, " + point.unpaired_seeds.length + " unpaired, " + point.undefined_seeds.length + " undefined seeds";
    ui["point-seek"].value = String(selected);
    ui["point-seek"].setAttribute("aria-valuetext", "Tick " + point.tick + ", " + coverage);
    ui["previous-point"].disabled = selected === 0;
    ui["next-point"].disabled = selected === points.length - 1;
    ui["tick-input"].value = String(point.tick);
    ui["point-status"].textContent = "Tick " + point.tick + " · observation " + (selected + 1) + " of " + points.length
      + " · " + coverage + ".";
    const definition = report.header.definitions.find(item => item.name === point.measure);
    ui["point-caption"].textContent = point.measure + " at tick " + point.tick
      + (value ? " · seed " + value.seed : "") + " · " + definition.units;
    const individualValue = (number, observed) => number === null ? observationStatus(number, observed) : formatValue(number);
    const rows = value ? [
      ["Control value", individualValue(value.control, value.control_observed)],
      ["Treatment value", individualValue(value.condition, value.condition_observed)],
      ["Treatment minus control", value.delta === null ? "Undefined (requires two defined values)" : formatValue(value.delta)],
    ] : [
      ["Control mean", point.control_mean], ["Treatment mean", point.condition_mean],
      ["Mean paired difference", point.delta_mean], ["Minimum paired difference", point.delta_min],
      ["Maximum paired difference", point.delta_max],
    ].map(([label, number]) => [label, formatValue(number)]);
    ui["point-values"].replaceChildren(...rows.map(([label, value]) => {
      const row = element("tr");
      const heading = element("th", label);
      heading.scope = "row";
      row.append(heading, element("td", value));
      return row;
    }));
    facts(ui["point-coverage"], value ? [
      ["Seed", value.seed],
      ["Control", observationStatus(value.control, value.control_observed)],
      ["Treatment", observationStatus(value.condition, value.condition_observed)],
    ] : [
      ["Paired (" + point.n + ")", point.paired_seeds.join(", ") || "None"],
      ["Unpaired (" + point.unpaired_seeds.length + ")", point.unpaired_seeds.join(", ") || "None"],
      ["Undefined (" + point.undefined_seeds.length + ")", point.undefined_seeds.join(", ") || "None"],
    ]);
    drawPlots();
  }

  function renderRunsAndConditions() {
    const condition = ui.condition.value;
    const split = ui.split.value;
    const seeds = ui.seed.value ? [ui.seed.value] : seedList(report.header, split);
    const rows = [];
    const identities = [];
    for (const [role, name] of [["Control", report.header.control], ["Treatment", condition]]) {
      for (const seed of seeds) {
        const run = report.runIndex.get(runKey(name, split, seed));
        const row = element("tr");
        const heading = element("th", role + " / " + seed);
        heading.scope = "row";
        row.append(heading);
        const cells = run
          ? [run.status, run.final_tick, run.samples, run.samples > 0n ? run.first_tick + " – " + run.last_tick : "None"]
          : ["Not cataloged", "—", "—", "None"];
        cells.forEach(value => row.append(element("td", value)));
        rows.push(row);
        if (run) {
          const details = element("details");
          details.append(element("summary", role + " / seed " + seed + " / run " + run.ordinal));
          const list = element("dl");
          list.className = "hash";
          const entries = [
            ["Configuration", run.config_hash || "Unavailable (early error)"],
            ["Final state", run.digest || "Unavailable"], ["Source artifact SHA-256", run.records_sha256],
          ];
          if (Object.hasOwn(run, "first_epoch")) entries.push(["Sampled source epochs", run.first_epoch + " – " + run.last_epoch]);
          facts(list, entries);
          details.append(list);
          identities.push(details);
        }
      }
    }
    ui["run-rows"].replaceChildren(...rows);
    ui["run-identities"].replaceChildren(...identities);
    ui["runs-caption"].textContent = condition + " versus " + report.header.control + " · " + split
      + " · " + (ui.seed.value ? "seed " + ui.seed.value : seeds.length + " declared seeds");
    ui["condition-details"].replaceChildren(...[report.header.control, condition].map(name => {
      const details = element("details");
      details.append(element("summary", (name === report.header.control ? "Control: " : "Treatment: ") + name));
      details.append(element("pre", exactJson(report.header.conditions.find(item => item.name === name))));
      return details;
    }));
  }

  function configureSeeds(reset = false) {
    const previous = reset ? "" : ui.seed.value;
    const available = report.header.per_seed === true;
    const seeds = seedList(report.header, ui.split.value);
    options(ui.seed, [["", "All paired seeds"], ...(available ? seeds.map(seed => [seed, "Seed " + seed]) : [])]);
    if (available && seeds.includes(previous)) ui.seed.value = previous;
    ui.seed.disabled = !available || seeds.length === 0;
    ui["seed-status"].textContent = available
      ? "Individual histories include one-sided and undefined observations. All declared seeds remain selectable, including runs with no observations."
      : "This export contains aggregate statistics only. Add --per-seed to flife trajectories to inspect individual histories.";
  }

  function selectSeries(resetPoint = false) {
    const oldTick = points[selected] ? String(points[selected].tick) : "";
    const condition = ui.condition.value;
    const split = ui.split.value;
    const individual = ui.seed.value !== "";
    points = seriesFor(report, condition, split, ui.measure.value, ui.seed.value);
    geometry = chartModel(points);
    const definition = report.header.definitions.find(item => item.name === ui.measure.value);
    ui["measure-definition"].textContent = measureDescription(definition);
    ui["value-kind"].textContent = individual ? "values for seed " + ui.seed.value : "means";
    ui["means-chart"].setAttribute("aria-label", individual
      ? "Control and treatment observations for seed " + ui.seed.value + ". Either side is shown when its value is defined."
      : "Control and treatment mean observations. Inspect exact values with the recorded tick controls below.");
    ui["delta-chart"].setAttribute("aria-label", individual
      ? "Treatment minus control for seed " + ui.seed.value + ", only where both values are defined."
      : "Mean paired differences with the minimum and maximum observed seed differences. Inspect exact values with the recorded tick controls below.");
    ui["cohort-note"].textContent = individual
      ? "This seed's recorded values stay separate from other runs. Either side remains visible when the other is missing or undefined; their difference needs two defined values. Discovery and held-out results remain separate."
      : "Each mean uses only that tick's paired, defined seeds. The cohort can change across ticks and measures. Discovery and held-out results remain separate.";
    ui["chart-note"].textContent = individual
      ? "Markers are this seed's actual observations. Missing or undefined values leave gaps; zero is plotted. Differences appear only at ticks with both values defined. No values are interpolated. Click either chart or use the controls to inspect a recorded tick."
      : "Markers are actual observations; gaps have no defined pair. Vertical bars show the observed minimum and maximum paired-seed difference, not a confidence interval. Nothing is interpolated or filled with zero. Click either chart or use the controls to inspect a recorded tick.";
    ui["coverage-help"].textContent = individual
      ? "An observed but undefined value is different from a missing observation at this exact tick. Both remain distinct from measured zero."
      : "Paired seeds have both observations and both defined values. Unpaired seeds lack at least one observation at this exact tick. Undefined seeds have both observations but at least one undefined value. Zero is a defined value.";
    const group = report.groups.find(item => item.condition === condition && item.split === split);
    const defined = points.filter(point => individual ? point.seed_value.delta !== null : point.n > 0).length;
    ui["series-status"].textContent = !group
      ? "No cataloged treatment runs for this condition and split. Run coverage is shown below."
      : !points.length
        ? "This comparison has no recorded observations. Its run endings are shown below."
        : points.length + " comparison ticks · " + defined + " with defined pairs · " + (points.length - defined)
          + " without a defined pair. " + (individual ? "One-sided observations stay visible. " : "")
          + (points.length === 1 ? "One observation cannot establish a recovery trend." : "No observations are inferred between ticks.");
    ui.plots.hidden = points.length === 0;
    ui["point-seek"].max = String(Math.max(0, points.length - 1));
    ui["point-seek"].disabled = points.length <= 1;
    ui["tick-status"].textContent = "";
    const matching = resetPoint ? -1 : exactTickIndex(points, oldTick);
    inspect(matching < 0 ? 0 : matching);
  }

  function showReport(next) {
    report = next;
    const header = report.header;
    ui["experiment-name"].textContent = header.name;
    facts(ui["experiment-facts"], [
      ["Control", header.control], ["Requested horizon", header.ticks],
      ["Metric cadence", header.metrics_every + " ticks (partial final windows included)"],
      ["Comparisons", report.groups.length], ["Measurement points", report.pointCount], ["Cataloged runs", report.runs.length],
      ["Individual seed values", header.per_seed ? report.seedValueCount + " declared rows" : "Not included"],
    ]);
    ui.region.textContent = header.measurement_region
      ? "Declared periodic measurement disk: center [" + header.measurement_region.center.join(", ")
        + "], radius " + header.measurement_region.radius + " world units. Regional field cells are selected by their centres."
      : "This export has no declared regional trajectory disk.";
    options(ui.condition, header.conditions.filter(condition => condition.name !== header.control).map(condition => [condition.name, condition.name]));
    options(ui.measure, header.definitions.map(definition => [definition.name, definition.name.replaceAll("_", " ")]));
    const first = report.groups[0];
    ui.condition.value = first.condition;
    ui.split.value = first.split;
    configureSeeds(true);
    facts(ui.provenance, [
      ["Schema", header.schema], ["Experiment design SHA-256", header.experiment],
      ["Alignment", header.alignment], ["Historical observations", header.history],
      ["Discovery seeds", header.seeds.discovery.join(", ") || "None"],
      ["Held-out seeds", header.seeds.held_out.join(", ") || "None"],
    ]);
    ui.experiment.hidden = false;
    selectSeries(true);
    renderRunsAndConditions();
  }

  const loader = createLocalLoader(state => {
    ui["load-status"].textContent = state.busy ? "Reading and checking the local export…"
      : state.error ? state.error + (state.report ? " The previous validated export remains open." : "")
        : "Opened " + state.filename + ": complete stream, counts and coverage checked locally.";
    if (state.report && state.report !== report) showReport(state.report);
  });
  ui["trajectory-file"].addEventListener("change", () => {
    const file = ui["trajectory-file"].files[0];
    if (file) void loader.load(file);
  });
  for (const id of ["condition", "split"]) ui[id].addEventListener("change", () => {
    configureSeeds();
    selectSeries();
    renderRunsAndConditions();
  });
  ui.seed.addEventListener("change", () => {
    selectSeries();
    renderRunsAndConditions();
  });
  ui.measure.addEventListener("change", () => selectSeries());
  ui["point-seek"].addEventListener("input", () => inspect(Number(ui["point-seek"].value)));
  ui["previous-point"].addEventListener("click", () => inspect(selected - 1));
  ui["next-point"].addEventListener("click", () => inspect(selected + 1));
  ui["tick-form"].addEventListener("submit", event => {
    event.preventDefault();
    const index = exactTickIndex(points, ui["tick-input"].value.trim());
    ui["tick-status"].textContent = index < 0 ? "That exact tick was not observed in this comparison. Choose a recorded tick; no interpolation is available." : "";
    if (index >= 0) inspect(index);
  });
  for (const id of ["means-chart", "delta-chart"]) ui[id].addEventListener("click", event => {
    const bounds = ui[id].getBoundingClientRect();
    const width = Math.max(ui[id].clientWidth, 280);
    const position = ((event.clientX - bounds.left) * width / bounds.width - 82) / (width - 102);
    const index = nearestPoint(geometry.points, position);
    if (index >= 0) inspect(index);
  });
  if (typeof ResizeObserver !== "undefined") new ResizeObserver(drawPlots).observe(ui.experiment);
  else window.addEventListener("resize", drawPlots);
}

if (typeof document !== "undefined") startTrajectoryViewer();
if (typeof module !== "undefined") module.exports = {
  TRAJECTORY_SCHEMA, LIMITS, losslessJson, exactJson, parseTrajectories,
  seriesFor, observationStatus, measureDescription, exactTickIndex, chartModel, nearestPoint, createLocalLoader,
};



