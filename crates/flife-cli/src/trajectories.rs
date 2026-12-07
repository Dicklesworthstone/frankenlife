//! Paired recovery trajectories from finalized experiment records.
//!
//! Every cataloged records artifact is hashed and structurally checked before the
//! first callback. Comparisons use exact committed ticks, including valid
//! history from runs that later paused or failed. Missing observations and
//! undefined entropy are reported separately, never filled or interpolated.
//!
//! Only one sample per active run is retained. Readers have bounded buffers
//! and bounded record sizes; neither record histories nor output are collected.

use std::collections::{BTreeMap, BTreeSet};
use std::fs::File;
use std::io::{BufRead, BufReader, Seek};
use std::path::{Path, PathBuf};

use flife_core::{CoreError, Sha256Digest, Sha256Stream};
use flife_store::{CatalogedRun, ExperimentCatalog};
use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::analyze::DesignedCondition;
use crate::experiment::{
    DISCOVERY, EXPERIMENT_CATALOG_FILE, EXPERIMENT_SCHEMA, HELD_OUT, MANIFEST_SCHEMA, RunResult,
    Seeds,
};
use crate::persist::ScheduledCommand;
use crate::{ERROR_SCHEMA, RUN_SCHEMA};

/// Schema shared by every trajectory record.
pub const SCHEMA: &str = "frankenlife.trajectories.v1";
/// Maximum individual NDJSON record, including its terminating newline.
pub const MAX_RECORD_BYTES: usize = 8 * 1024 * 1024;
/// Maximum actual run readers in a single treatment/control comparison.
pub const MAX_COMPARISON_RUNS: usize = 256;
const READER_BYTES: usize = 8 * 1024;
/// Measures taken from complete committed-state metrics, in output order.
pub const MEASURES: [&str; 5] = [
    "population",
    "field_energy",
    "organism_energy",
    "live_lineages",
    "lineage_entropy",
];

/// The provenance and interpretation of an entire trajectory stream.
#[derive(Debug, Clone, Serialize)]
pub struct Start {
    /// The trajectory schema.
    pub schema: &'static str,
    /// SHA-256 of the exact cataloged design.
    pub experiment: String,
    /// The experiment's name.
    pub name: String,
    /// The declared control.
    pub control: String,
    /// Requested horizon, not a claim that every run reached it.
    pub ticks: u64,
    /// Declared metric cadence; final partial windows are also included.
    pub metrics_every: u64,
    /// Discovery and held-out seed lists, in declaration order.
    pub seeds: Seeds,
    /// Resolved treatments, including their ordered intervention protocols.
    pub conditions: Vec<DesignedCondition>,
    /// Complete-state measures in output order; entropy uses nats.
    pub measures: [&'static str; 5],
    /// The exact-tick alignment policy, with no interpolation or zero fill.
    pub alignment: &'static str,
    /// Status filtering policy: valid historical observations remain usable.
    pub history: &'static str,
}

/// One cataloged run's provenance, including runs with no metric samples.
#[derive(Debug, Clone, Serialize)]
pub struct Run {
    /// The trajectory schema.
    pub schema: &'static str,
    /// The stable run ordinal.
    pub ordinal: u64,
    /// Treatment name.
    pub condition: String,
    /// Discovery or held-out split.
    pub split: String,
    /// Paired seed.
    pub seed: u64,
    /// Cataloged ending, never used to discard valid historical samples.
    pub status: String,
    /// Cataloged final tick; error results may report zero after some history.
    pub final_tick: u64,
    /// The final-state digest, when the runner produced one.
    pub digest: Option<String>,
    /// Configuration identity, empty only for an early configuration error.
    pub config_hash: String,
    /// Verified SHA-256 of the source artifact.
    pub records_sha256: String,
    /// Number of metric observations.
    pub samples: u64,
    /// First observed committed tick, absent when there are no samples.
    pub first_tick: Option<u64>,
    /// Last observed committed tick, absent when there are no samples.
    pub last_tick: Option<u64>,
}

/// One measure at one exact committed tick for one treatment and split.
#[derive(Debug, Clone, Serialize)]
pub struct Point {
    /// The trajectory schema.
    pub schema: &'static str,
    /// Treatment name.
    pub condition: String,
    /// Control name.
    pub control: String,
    /// Discovery or held-out split.
    pub split: String,
    /// The observed committed tick.
    pub tick: u64,
    /// One of the complete-state measures.
    pub measure: &'static str,
    /// Number of pairs with both values defined.
    pub n: usize,
    /// Mean control value over precisely these pairs.
    pub control_mean: Option<f64>,
    /// Mean treatment value over precisely these pairs.
    pub condition_mean: Option<f64>,
    /// Mean of treatment minus control, seed by seed.
    pub delta_mean: Option<f64>,
    /// Smallest paired difference.
    pub delta_min: Option<f64>,
    /// Largest paired difference.
    pub delta_max: Option<f64>,
    /// Both observations exist and both values are defined.
    pub paired_seeds: Vec<u64>,
    /// At least one observation is absent at this exact tick.
    pub unpaired_seeds: Vec<u64>,
    /// Both observations exist but at least one value is undefined.
    pub undefined_seeds: Vec<u64>,
}

/// Successful completion of the entire output stream.
#[derive(Debug, Clone, Serialize)]
pub struct End {
    /// The trajectory schema.
    pub schema: &'static str,
    /// Treatment/split comparisons considered, including empty histories.
    pub comparisons: usize,
    /// Number of emitted measure/tick points.
    pub points: u64,
}

/// One NDJSON record from the trajectory reader.
#[derive(Debug, Clone, Serialize)]
#[serde(tag = "record", rename_all = "kebab-case")]
pub enum Record {
    /// Design identity and interpretation.
    Start(Start),
    /// Verified provenance for one cataloged run.
    Run(Run),
    /// Paired descriptive statistics at one committed tick.
    Point(Point),
    /// Counts confirming successful stream completion.
    End(End),
}

#[derive(Deserialize)]
struct Design {
    schema: String,
    name: String,
    ticks: u64,
    metrics_every: u64,
    control: String,
    seeds: Seeds,
    conditions: Vec<DesignedCondition>,
}

struct Source {
    row: CatalogedRun,
    result: RunResult,
    path: PathBuf,
    observations: Observations,
}

#[derive(Clone, Copy, Default)]
struct Observations {
    samples: u64,
    first: Option<u64>,
    last: Option<u64>,
}

#[derive(Clone, Copy)]
struct Sample {
    tick: u64,
    values: [Option<f64>; 5],
}

struct PairPlan {
    seed: u64,
    control: Option<usize>,
    condition: Option<usize>,
}

struct Comparison {
    condition: String,
    split: &'static str,
    pairs: Vec<PairPlan>,
}

fn refused(detail: impl Into<String>) -> CoreError {
    CoreError::StateConflict {
        operation: "read experiment trajectories",
        detail: detail.into(),
    }
}

fn io_error(path: &Path, error: std::io::Error) -> CoreError {
    CoreError::StorageFailed {
        operation: "read experiment trajectories",
        path: path.display().to_string(),
        reason: error.to_string(),
    }
}

fn text<'a>(value: &'a Value, key: &str) -> Result<&'a str, CoreError> {
    value
        .get(key)
        .and_then(Value::as_str)
        .ok_or_else(|| refused(format!("missing or invalid string field {key}")))
}

fn integer(value: &Value, key: &str) -> Result<u64, CoreError> {
    value
        .get(key)
        .and_then(Value::as_u64)
        .ok_or_else(|| refused(format!("missing or invalid unsigned field {key}")))
}

fn object<'a>(value: &'a Value, key: &str) -> Result<&'a Value, CoreError> {
    value
        .get(key)
        .filter(|found| found.is_object())
        .ok_or_else(|| refused(format!("missing or invalid object field {key}")))
}

fn finite(value: &Value, key: &str) -> Result<f64, CoreError> {
    value
        .get(key)
        .and_then(Value::as_f64)
        .filter(|number| number.is_finite() && *number >= 0.0)
        .ok_or_else(|| refused(format!("missing, negative or non-finite measure {key}")))
}

fn parse_sample(record: &Value) -> Result<Sample, CoreError> {
    let population = object(record, "population")?;
    let lineages = object(record, "lineages")?;
    let holdings = object(object(record, "window")?, "holdings")?;
    let live = integer(population, "live")?;
    let alive = integer(lineages, "alive")?;
    if alive > live || (live == 0) != (alive == 0) {
        return Err(refused("live lineage count disagrees with live population"));
    }
    let entropy = match lineages.get("entropy") {
        Some(Value::Null) if live == 0 => None,
        Some(_) if live > 0 => Some(finite(lineages, "entropy")?),
        _ => {
            return Err(refused(
                "lineage entropy must be null exactly when population is zero",
            ));
        }
    };
    Ok(Sample {
        tick: integer(record, "tick")?,
        values: [
            Some(live as f64),
            Some(finite(holdings, "field")?),
            Some(finite(holdings, "organisms")?),
            Some(alive as f64),
            entropy,
        ],
    })
}

/// The line buffer never exceeds MAX_RECORD_BYTES, even for a corrupt file.
struct Records {
    path: PathBuf,
    input: BufReader<File>,
    line: Vec<u8>,
    hash: Sha256Stream,
}

impl Records {
    fn open(path: &Path) -> Result<Self, CoreError> {
        Ok(Self {
            path: path.to_owned(),
            input: BufReader::with_capacity(
                READER_BYTES,
                File::open(path).map_err(|error| io_error(path, error))?,
            ),
            line: Vec::with_capacity(READER_BYTES),
            hash: Sha256Stream::new(),
        })
    }

    fn next(&mut self) -> Result<Option<Value>, CoreError> {
        self.line.clear();
        loop {
            let available = self
                .input
                .fill_buf()
                .map_err(|error| io_error(&self.path, error))?;
            if available.is_empty() {
                break;
            }
            let count = available
                .iter()
                .position(|byte| *byte == b'\n')
                .map_or(available.len(), |offset| offset + 1);
            if count > MAX_RECORD_BYTES - self.line.len() {
                return Err(refused(format!(
                    "{} contains a record exceeding {MAX_RECORD_BYTES} bytes",
                    self.path.display()
                )));
            }
            let complete = available[count - 1] == b'\n';
            self.line.extend_from_slice(&available[..count]);
            self.input.consume(count);
            if complete {
                break;
            }
        }
        if self.line.is_empty() {
            return Ok(None);
        }
        self.hash.update(&self.line);
        serde_json::from_slice(&self.line)
            .map(Some)
            .map_err(|error| {
                refused(format!(
                    "{} has invalid NDJSON: {error}",
                    self.path.display()
                ))
            })
    }

    fn rewind(&mut self) -> Result<(), CoreError> {
        self.input
            .rewind()
            .map_err(|error| io_error(&self.path, error))?;
        self.line.clear();
        self.hash = Sha256Stream::new();
        Ok(())
    }

    fn digest(&mut self) -> String {
        std::mem::replace(&mut self.hash, Sha256Stream::new())
            .finish()
            .to_hex()
    }
}

fn validate_records(
    records: &mut Records,
    row: &CatalogedRun,
    result: &RunResult,
    design: &Design,
) -> Result<Observations, CoreError> {
    let mut observations = Observations::default();
    let mut started = false;
    let mut ended = false;
    let mut errored = false;
    let mut keeps_checkpoints = false;
    let mut last_checkpoint = None;
    while let Some(record) = records.next()? {
        if record.get("record").is_none() && text(&record, "schema")? == ERROR_SCHEMA {
            if errored || ended || row.status != "error" {
                return Err(refused(format!(
                    "run {} has an unexpected error record",
                    row.ordinal
                )));
            }
            text(&record, "kind")?;
            text(&record, "detail")?;
            errored = true;
            continue;
        }
        if text(&record, "schema")? != RUN_SCHEMA {
            return Err(refused(format!(
                "run {} uses an unsupported record schema",
                row.ordinal
            )));
        }
        if ended || errored {
            return Err(refused(format!(
                "run {} has records after its ending",
                row.ordinal
            )));
        }
        match text(&record, "record")? {
            "start" => {
                if started {
                    return Err(refused(format!(
                        "run {} has two start records",
                        row.ordinal
                    )));
                }
                if text(&record, "config_hash")? != row.config_hash
                    || integer(&record, "seed")? != row.seed
                    || integer(&record, "ticks")? != design.ticks
                {
                    return Err(refused(format!(
                        "run {} start disagrees with its catalog",
                        row.ordinal
                    )));
                }
                let metrics = object(&record, "metrics")?;
                if text(metrics, "schema")? != crate::metrics::METRICS_SCHEMA
                    || integer(metrics, "every")? != design.metrics_every
                {
                    return Err(refused(format!(
                        "run {} metrics declaration disagrees with its design",
                        row.ordinal
                    )));
                }
                keeps_checkpoints = record.get("checkpoints").is_some_and(Value::is_object);
                started = true;
            }
            "checkpoint" => {
                let tick = integer(&record, "tick")?;
                let sequence = integer(&record, "sequence")?;
                let digest = text(&record, "sha256")?;
                integer(&record, "epoch")?;
                integer(&record, "bytes")?;
                if !started
                    || !keeps_checkpoints
                    || tick > design.ticks
                    || last_checkpoint.is_some_and(|(previous_tick, previous_sequence)| {
                        tick < previous_tick || sequence <= previous_sequence
                    })
                    || digest.len() != 64
                    || !digest.bytes().all(|byte| {
                        byte.is_ascii_digit() || (b'a'..=b'f').contains(&byte)
                    })
                    || !matches!(
                        text(&record, "mode")?,
                        "pause-and-stream" | "bounded-background"
                    )
                {
                    return Err(refused(format!(
                        "run {} has an invalid checkpoint record",
                        row.ordinal
                    )));
                }
                last_checkpoint = Some((tick, sequence));
            }
            "metrics" => {
                if !started {
                    return Err(refused(format!(
                        "run {} has metrics before its start",
                        row.ordinal
                    )));
                }
                let sample = parse_sample(&record)?;
                let previous = observations.last.unwrap_or(0);
                let window = object(&record, "window")?;
                if sample.tick <= previous
                    || sample.tick > design.ticks
                    || integer(window, "from")? != previous
                    || integer(window, "to")? != sample.tick
                {
                    return Err(refused(format!(
                        "run {} has unordered or inconsistent metric windows at tick {}",
                        row.ordinal, sample.tick
                    )));
                }
                observations.samples += 1;
                observations.first.get_or_insert(sample.tick);
                observations.last = Some(sample.tick);
            }
            "end" => {
                let tick = integer(&record, "tick")?;
                let stop = text(object(&record, "stop")?, "end")?;
                let digest = text(&record, "digest")?;
                if !started
                    || tick > design.ticks
                    || observations.last.is_some_and(|last| last > tick)
                    || last_checkpoint.is_some_and(|(last, _)| last > tick)
                    || !matches!(stop, "reached" | "capacity-paused" | "failed")
                    || (stop == "reached" && tick != design.ticks)
                    || (tick > 0 && observations.last != Some(tick))
                {
                    return Err(refused(format!(
                        "run {} has an inconsistent end record",
                        row.ordinal
                    )));
                }
                if row.status != "error"
                    && (tick != result.tick
                        || Some(digest) != result.digest.as_deref()
                        || stop != result.status)
                {
                    return Err(refused(format!(
                        "run {} end disagrees with its result",
                        row.ordinal
                    )));
                }
                ended = true;
            }
            other => {
                return Err(refused(format!(
                    "run {} has unexpected record kind {other}",
                    row.ordinal
                )));
            }
        }
    }
    if row.status != "error" && (!started || !ended) {
        return Err(refused(format!(
            "run {} is missing its start or end",
            row.ordinal
        )));
    }
    if row.status == "error" && !ended && !errored {
        return Err(refused(format!(
            "run {} has no terminal error or end record",
            row.ordinal
        )));
    }
    let actual = records.digest();
    if actual != row.records_sha256 {
        return Err(refused(format!(
            "run {} records SHA-256 mismatch: catalog {}, file {actual}",
            row.ordinal, row.records_sha256
        )));
    }
    Ok(observations)
}

fn validate_manifest(
    row: &CatalogedRun,
    result: &RunResult,
    identity: &str,
    condition: &DesignedCondition,
) -> Result<(), CoreError> {
    let manifest: Value = serde_json::from_str(&row.manifest).map_err(|error| {
        refused(format!(
            "run {} has an invalid manifest: {error}",
            row.ordinal
        ))
    })?;
    if text(&manifest, "schema")? != MANIFEST_SCHEMA {
        return Err(refused(format!(
            "run {} uses an unsupported manifest schema",
            row.ordinal
        )));
    }
    let declared = object(&manifest, "identity")?;
    if text(declared, "experiment_identity")? != identity
        || integer(declared, "ordinal")? != row.ordinal
        || text(declared, "condition")? != row.condition
        || text(declared, "split")? != row.split
        || integer(declared, "seed")? != row.seed
    {
        return Err(refused(format!(
            "run {} manifest identity disagrees with its catalog",
            row.ordinal
        )));
    }
    let manifest_result: RunResult = serde_json::from_value(
        object(&manifest, "results")?
            .get("result")
            .cloned()
            .ok_or_else(|| refused("manifest is missing its result"))?,
    )
    .map_err(|error| {
        refused(format!(
            "run {} manifest result is invalid: {error}",
            row.ordinal
        ))
    })?;
    if &manifest_result != result {
        return Err(refused(format!(
            "run {} manifest result disagrees with its catalog",
            row.ordinal
        )));
    }
    if let Some(model) = manifest.get("model") {
        if text(model, "config_hash")? != row.config_hash {
            return Err(refused(format!(
                "run {} manifest configuration differs",
                row.ordinal
            )));
        }
    } else if row.status != "error" {
        return Err(refused(format!(
            "run {} manifest has no configuration",
            row.ordinal
        )));
    }
    let protocol = manifest
        .get("provenance")
        .and_then(|provenance| provenance.get("scheduled_interventions"));
    if !condition.interventions.is_empty() || protocol.is_some() {
        let declared: Vec<ScheduledCommand> = serde_json::from_value(
            protocol
                .cloned()
                .ok_or_else(|| refused("manifest omits its scheduled intervention protocol"))?,
        )
        .map_err(|error| refused(format!("invalid manifest intervention protocol: {error}")))?;
        let encode = |value: &[ScheduledCommand]| {
            serde_json::to_string(value)
                .map_err(|error| refused(format!("cannot compare intervention protocols: {error}")))
        };
        if encode(&declared)? != encode(&condition.interventions)? {
            return Err(refused(format!(
                "run {} manifest intervention protocol differs",
                row.ordinal
            )));
        }
    }
    let records_path = format!("runs/run-{:06}.ndjson", row.ordinal);
    let artifacts = manifest
        .get("artifacts")
        .and_then(Value::as_array)
        .ok_or_else(|| refused(format!("run {} has no artifact list", row.ordinal)))?;
    // Retained experiments also declare a world checkpoint. Trajectories
    // consume the records alone, so they do not need that world's files.
    let mut matching = artifacts
        .iter()
        .filter(|artifact| artifact.get("path").and_then(Value::as_str) == Some(records_path.as_str()));
    let artifact = matching.next().ok_or_else(|| {
        refused(format!(
            "run {} does not declare its records artifact",
            row.ordinal
        ))
    })?;
    if matching.next().is_some() || text(artifact, "sha256")? != row.records_sha256 {
        return Err(refused(format!(
            "run {} records artifact disagrees with its catalog",
            row.ordinal
        )));
    }
    Ok(())
}

fn load(directory: &Path) -> Result<(String, Design, Vec<Source>), CoreError> {
    let catalog = ExperimentCatalog::read(&directory.join(EXPERIMENT_CATALOG_FILE))?;
    let json = catalog
        .design()?
        .ok_or_else(|| refused("catalog has no experiment design"))?;
    let identity = Sha256Digest::of(json.as_bytes()).to_hex();
    if catalog.experiment_id()?.as_deref() != Some(identity.as_str()) {
        return Err(refused(
            "catalog identity disagrees with its experiment design",
        ));
    }
    let design: Design = serde_json::from_str(&json)
        .map_err(|error| refused(format!("invalid experiment design: {error}")))?;
    if design.schema != EXPERIMENT_SCHEMA {
        return Err(CoreError::SchemaMismatch {
            expected: EXPERIMENT_SCHEMA.to_owned(),
            found: design.schema,
        });
    }
    if design.metrics_every == 0 {
        return Err(refused(
            "experiment recorded no trajectories: metrics_every is zero",
        ));
    }
    let conditions: BTreeMap<_, _> = design
        .conditions
        .iter()
        .map(|condition| (condition.name.as_str(), condition))
        .collect();
    if conditions.len() != design.conditions.len()
        || !conditions.contains_key(design.control.as_str())
    {
        return Err(refused(
            "experiment condition names are duplicated or its control is absent",
        ));
    }
    let mut seeds = BTreeSet::new();
    if design
        .seeds
        .discovery
        .iter()
        .chain(&design.seeds.held_out)
        .any(|seed| !seeds.insert(*seed))
    {
        return Err(refused(
            "experiment seeds are duplicated or its splits overlap",
        ));
    }
    let mut membership = BTreeSet::new();
    let mut ordinals = BTreeSet::new();
    let mut sources = Vec::new();
    for row in catalog.runs()? {
        let condition = conditions
            .get(row.condition.as_str())
            .ok_or_else(|| refused(format!("run {} has an unknown condition", row.ordinal)))?;
        let split_seeds = match row.split.as_str() {
            DISCOVERY => &design.seeds.discovery,
            HELD_OUT => &design.seeds.held_out,
            _ => {
                return Err(refused(format!(
                    "run {} has an unknown seed split",
                    row.ordinal
                )));
            }
        };
        if !split_seeds.contains(&row.seed)
            || !membership.insert((row.condition.clone(), row.split.clone(), row.seed))
            || !ordinals.insert(row.ordinal)
        {
            return Err(refused(format!(
                "run {} duplicates or contradicts the experiment design",
                row.ordinal
            )));
        }
        let result: RunResult = serde_json::from_str(&row.result).map_err(|error| {
            refused(format!(
                "run {} has an invalid result: {error}",
                row.ordinal
            ))
        })?;
        if row.status != result.status
            || !matches!(
                row.status.as_str(),
                "reached" | "capacity-paused" | "failed" | "error"
            )
            || (row.status != "error" && (result.tick > design.ticks || result.digest.is_none()))
            || (row.status == "reached" && result.tick != design.ticks)
        {
            return Err(refused(format!(
                "run {} has an inconsistent catalog result",
                row.ordinal
            )));
        }
        validate_manifest(&row, &result, &identity, condition)?;
        let path = directory
            .join("runs")
            .join(format!("run-{:06}.ndjson", row.ordinal));
        sources.push(Source {
            row,
            result,
            path,
            observations: Observations::default(),
        });
    }
    sources.sort_by_key(|source| source.row.ordinal);
    Ok((identity, design, sources))
}

fn comparisons(design: &Design, sources: &[Source]) -> Result<Vec<Comparison>, CoreError> {
    let index: BTreeMap<_, _> = sources
        .iter()
        .enumerate()
        .map(|(index, source)| {
            (
                (
                    source.row.condition.as_str(),
                    source.row.split.as_str(),
                    source.row.seed,
                ),
                index,
            )
        })
        .collect();
    let mut comparisons = Vec::new();
    for (split, seeds) in [
        (DISCOVERY, &design.seeds.discovery),
        (HELD_OUT, &design.seeds.held_out),
    ] {
        for condition in &design.conditions {
            if condition.name == design.control
                || !sources.iter().any(|source| {
                    source.row.condition == condition.name && source.row.split == split
                })
            {
                continue;
            }
            let pairs: Vec<_> = seeds
                .iter()
                .map(|&seed| PairPlan {
                    seed,
                    control: index.get(&(design.control.as_str(), split, seed)).copied(),
                    condition: index.get(&(condition.name.as_str(), split, seed)).copied(),
                })
                .collect();
            let readers: usize = pairs
                .iter()
                .map(|pair| {
                    usize::from(pair.control.is_some()) + usize::from(pair.condition.is_some())
                })
                .sum();
            if readers > MAX_COMPARISON_RUNS {
                return Err(refused(format!(
                    "condition {} in {split} needs {readers} run readers; maximum is {MAX_COMPARISON_RUNS}",
                    condition.name
                )));
            }
            comparisons.push(Comparison {
                condition: condition.name.clone(),
                split,
                pairs,
            });
        }
    }
    if comparisons.is_empty() {
        return Err(refused(
            "experiment has no cataloged treatment to compare with its control",
        ));
    }
    Ok(comparisons)
}

struct Cursor {
    records: Records,
    pending: Option<Sample>,
}

impl Cursor {
    fn open(source: &Source, design: &Design) -> Result<Self, CoreError> {
        let mut records = Records::open(&source.path)?;
        // Recheck then rewind this very handle: a replaced path cannot swap in
        // unverified bytes between validation and the bounded comparison.
        validate_records(&mut records, &source.row, &source.result, design)?;
        records.rewind()?;
        let mut cursor = Self {
            records,
            pending: None,
        };
        cursor.advance()?;
        Ok(cursor)
    }

    fn advance(&mut self) -> Result<(), CoreError> {
        self.pending = None;
        while let Some(record) = self.records.next()? {
            if record.get("record").and_then(Value::as_str) == Some("metrics") {
                self.pending = Some(parse_sample(&record)?);
                break;
            }
        }
        Ok(())
    }
}

struct Pair {
    seed: u64,
    control: Option<Cursor>,
    condition: Option<Cursor>,
}

fn observed(cursor: &Option<Cursor>, tick: u64) -> Option<Sample> {
    cursor
        .as_ref()?
        .pending
        .filter(|sample| sample.tick == tick)
}

#[derive(Default)]
struct Statistics {
    n: usize,
    control: f64,
    condition: f64,
    delta: f64,
    min: Option<f64>,
    max: Option<f64>,
}

fn mean(previous: f64, value: f64, n: f64) -> f64 {
    if previous.is_sign_positive() == value.is_sign_positive() {
        previous + (value - previous) / n
    } else {
        // Opposite signs could overflow the subtraction despite a finite
        // mean; a convex weighted sum keeps every intermediate finite.
        previous * (1.0 - 1.0 / n) + value / n
    }
}

impl Statistics {
    fn add(&mut self, control: f64, condition: f64) {
        self.n += 1;
        let n = self.n as f64;
        let delta = condition - control;
        self.control = mean(self.control, control, n);
        self.condition = mean(self.condition, condition, n);
        self.delta = mean(self.delta, delta, n);
        self.min = Some(self.min.map_or(delta, |value| value.min(delta)));
        self.max = Some(self.max.map_or(delta, |value| value.max(delta)));
    }
}

fn compare(
    comparison: &Comparison,
    design: &Design,
    sources: &[Source],
    emit: &mut impl FnMut(&Record) -> Result<(), CoreError>,
) -> Result<u64, CoreError> {
    let mut pairs = Vec::with_capacity(comparison.pairs.len());
    for pair in &comparison.pairs {
        pairs.push(Pair {
            seed: pair.seed,
            control: pair
                .control
                .map(|index| Cursor::open(&sources[index], design))
                .transpose()?,
            condition: pair
                .condition
                .map(|index| Cursor::open(&sources[index], design))
                .transpose()?,
        });
    }
    let mut points = 0;
    loop {
        let tick = pairs
            .iter()
            .flat_map(|pair| [pair.control.as_ref(), pair.condition.as_ref()])
            .flatten()
            .filter_map(|cursor| cursor.pending.map(|sample| sample.tick))
            .min();
        let Some(tick) = tick else { break };
        for (measure_index, &measure) in MEASURES.iter().enumerate() {
            let mut statistics = Statistics::default();
            let mut paired_seeds = Vec::new();
            let mut unpaired_seeds = Vec::new();
            let mut undefined_seeds = Vec::new();
            for pair in &pairs {
                match (
                    observed(&pair.control, tick),
                    observed(&pair.condition, tick),
                ) {
                    (Some(control), Some(condition)) => {
                        match (
                            control.values[measure_index],
                            condition.values[measure_index],
                        ) {
                            (Some(control), Some(condition)) => {
                                statistics.add(control, condition);
                                paired_seeds.push(pair.seed);
                            }
                            _ => undefined_seeds.push(pair.seed),
                        }
                    }
                    _ => unpaired_seeds.push(pair.seed),
                }
            }
            emit(&Record::Point(Point {
                schema: SCHEMA,
                condition: comparison.condition.clone(),
                control: design.control.clone(),
                split: comparison.split.to_owned(),
                tick,
                measure,
                n: statistics.n,
                control_mean: (statistics.n > 0).then_some(statistics.control),
                condition_mean: (statistics.n > 0).then_some(statistics.condition),
                delta_mean: (statistics.n > 0).then_some(statistics.delta),
                delta_min: statistics.min,
                delta_max: statistics.max,
                paired_seeds,
                unpaired_seeds,
                undefined_seeds,
            }))?;
            points += 1;
        }
        for pair in &mut pairs {
            for cursor in [&mut pair.control, &mut pair.condition]
                .into_iter()
                .flatten()
            {
                if cursor.pending.is_some_and(|sample| sample.tick == tick) {
                    cursor.advance()?;
                }
            }
        }
    }
    Ok(points)
}

/// Stream paired trajectories from an existing experiment directory, read-only.
///
/// Validation of all cataloged artifacts and resource limits precedes the first
/// callback. Finalized records are immutable; each active file is also verified
/// and rewound on the same handle before comparison. Callbacks are emitted in
/// design order (discovery before held-out), then increasing tick and measure
/// order. An output error stops the reader immediately; End is emitted only on
/// complete success. No simulation is run, and no source file is written.
///
/// # Errors
///
/// Refuses conflicting metadata, bad checksums or record structure, experiments
/// without metrics, oversized records, excessive active readers, or I/O errors.
/// Propagates the callback's error without continuing output.
pub fn trajectories(
    directory: &Path,
    mut emit: impl FnMut(&Record) -> Result<(), CoreError>,
) -> Result<(), CoreError> {
    let (identity, design, mut sources) = load(directory)?;
    let comparisons = comparisons(&design, &sources)?;
    // Reject oversized comparisons before scanning potentially long files.
    // All metadata, artifacts and observations are still checked before output.
    for source in &mut sources {
        source.observations = validate_records(
            &mut Records::open(&source.path)?,
            &source.row,
            &source.result,
            &design,
        )?;
    }
    if !sources.iter().any(|source| source.observations.samples > 0) {
        return Err(refused(
            "experiment contains no recorded metric observations",
        ));
    }
    emit(&Record::Start(Start {
        schema: SCHEMA,
        experiment: identity,
        name: design.name.clone(),
        control: design.control.clone(),
        ticks: design.ticks,
        metrics_every: design.metrics_every,
        seeds: design.seeds.clone(),
        conditions: design.conditions.clone(),
        measures: MEASURES,
        alignment: "union of recorded committed ticks; exact seed pairs; no interpolation",
        history: "all validated historical observations, regardless of final run status",
    }))?;
    for source in &sources {
        emit(&Record::Run(Run {
            schema: SCHEMA,
            ordinal: source.row.ordinal,
            condition: source.row.condition.clone(),
            split: source.row.split.clone(),
            seed: source.row.seed,
            status: source.row.status.clone(),
            final_tick: source.result.tick,
            digest: source.result.digest.clone(),
            config_hash: source.row.config_hash.clone(),
            records_sha256: source.row.records_sha256.clone(),
            samples: source.observations.samples,
            first_tick: source.observations.first,
            last_tick: source.observations.last,
        }))?;
    }
    let mut points = 0;
    for comparison in &comparisons {
        points += compare(comparison, &design, &sources, &mut emit)?;
    }
    emit(&Record::End(End {
        schema: SCHEMA,
        comparisons: comparisons.len(),
        points,
    }))
}
