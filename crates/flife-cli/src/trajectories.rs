//! Paired recovery trajectories from finalized experiment records.
//!
//! Every cataloged records artifact is hashed and structurally checked before the
//! first callback. Comparisons use exact committed ticks, including valid
//! history from runs that later paused or failed. Missing observations and
//! undefined measures are reported separately, never filled or interpolated.
//! Selected motility, clustering and resource diagnostics come from recorded
//! render epochs, with their sampling basis kept distinct from complete state.
//! Optional per-seed observations retain both sides even when only one was
//! recorded, distinguishing an absent sample from an undefined measure.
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
use crate::compare::RegionObservation;
use crate::discovery::Disk;
use crate::experiment::{
    DISCOVERY, EXPERIMENT_CATALOG_FILE, EXPERIMENT_SCHEMA, HELD_OUT, MANIFEST_SCHEMA, RunResult,
    Seeds, check_transplant_provenance,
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

// Name, sampled group and recorded field.
const SAMPLED_MEASURES: [(&str, &str, &str); 8] = [
    ("mean_speed", "motility", "mean_speed"),
    ("moving_fraction", "motility", "moving"),
    ("occupied_fraction", "dispersion", "occupied"),
    ("organism_morisita", "dispersion", "morisita"),
    ("organism_morans_i", "dispersion", "morans_i"),
    ("field_gini", "resources", "gini"),
    ("field_morans_i", "resources", "morans_i"),
    ("field_top_decile_share", "resources", "top_decile_share"),
];
const CARRIER_MEASURES: [&str; 2] = ["nutrient_energy", "trail_energy"];
const CARRIER_START: usize = MEASURES.len() + SAMPLED_MEASURES.len();
const REGIONAL_MEASURES: [&str; 8] = [
    "region_live",
    "region_lineages_alive",
    "region_cells",
    "region_organism_energy",
    "region_field_energy",
    "region_nutrient_energy",
    "region_trail_energy",
    "region_total_energy",
];
const REGIONAL_START: usize = CARRIER_START + CARRIER_MEASURES.len();
// Name, window group (empty for the window itself) and recorded total. Prefixes
// share the complete interval [0, tick], even when individual windows differ.
const CUMULATIVE_MEASURES: [(&str, &str, &str); 9] = [
    ("cumulative_births", "tally", "births"),
    ("cumulative_deaths", "tally", "deaths"),
    ("cumulative_attempted_births", "", "attempted_births"),
    ("cumulative_refused_births", "tally", "refused_births"),
    ("cumulative_emission_paid", "tally", "emission_paid"),
    ("cumulative_uptake_granted", "uptake", "granted"),
    ("cumulative_injected", "", "injected"),
    ("cumulative_removed", "", "removed"),
    ("cumulative_dissipated", "", "dissipated"),
];
const CUMULATIVE_START: usize = REGIONAL_START + REGIONAL_MEASURES.len();
const CUMULATIVE_COUNTS: usize = 4;
const MEASURE_COUNT: usize = CUMULATIVE_START + CUMULATIVE_MEASURES.len();

/// Measures and detail retained in an exported trajectory stream.
#[derive(Debug, Clone, Default)]
pub struct TrajectoryOptions {
    /// Measure names in output order; an empty selection uses [`MEASURES`].
    pub measures: Vec<String>,
    /// Include each declared seed's exact observations beside the paired
    /// summary. No history or additional run readers are retained.
    pub per_seed: bool,
}

#[expect(
    clippy::trivially_copy_pass_by_ref,
    reason = "serde skip_serializing_if requires &bool"
)]
const fn is_false(value: &bool) -> bool {
    !*value
}

/// Interpretation of a selected trajectory measure.
#[derive(Debug, Clone, Copy, Serialize)]
pub struct MeasureDefinition {
    /// The measure's stable name.
    pub name: &'static str,
    /// Complete state, cumulative windows or the stated render-epoch sampling rule.
    pub basis: &'static str,
    /// Units of each value and paired difference.
    pub units: &'static str,
}

fn definition(index: usize) -> MeasureDefinition {
    if index < MEASURES.len() {
        let (basis, units) = match index {
            0 => ("complete: committed live population", "organisms"),
            1 | 2 => ("complete: committed energy holdings", "ecological energy"),
            3 => ("complete: committed living lineages", "lineages"),
            _ => ("complete: committed lineage shares", "nats"),
        };
        MeasureDefinition {
            name: MEASURES[index],
            basis,
            units,
        }
    } else if index >= CUMULATIVE_START {
        let offset = index - CUMULATIVE_START;
        MeasureDefinition {
            name: CUMULATIVE_MEASURES[offset].0,
            basis: "complete: cumulative sum of recorded contiguous metric-window totals from tick 0 through the observed tick",
            units: match offset {
                0 => "births",
                1 => "deaths",
                2 => "viable birth attempts",
                3 => "capacity-refused births",
                _ => "ecological energy",
            },
        }
    } else if index >= REGIONAL_START {
        let offset = index - REGIONAL_START;
        MeasureDefinition {
            name: REGIONAL_MEASURES[offset],
            basis: if offset == 6 {
                "complete: committed trail-carrier holdings in the declared periodic disk; undefined when unavailable"
            } else {
                "complete: committed raw state in the declared periodic disk; field cells selected by their centres"
            },
            units: match offset {
                0 => "organisms",
                1 => "lineages",
                2 => "field cells",
                _ => "ecological energy",
            },
        }
    } else if index >= CARRIER_START {
        MeasureDefinition {
            name: CARRIER_MEASURES[index - CARRIER_START],
            basis: if index == CARRIER_START {
                "complete: committed nutrient-carrier energy holdings"
            } else {
                "complete: committed trail-carrier energy holdings; undefined when unavailable"
            },
            units: "ecological energy",
        }
    } else {
        let (name, group, field) = SAMPLED_MEASURES[index - MEASURES.len()];
        let basis = match group {
            "motility" => "sampled: F32 velocities from the zero-lag render epoch",
            "dispersion" => "sampled: F32 positions on the recorded periodic bin grid",
            _ => "sampled: field energy density averaged over recorded render-epoch texel blocks",
        };
        MeasureDefinition {
            name,
            basis,
            units: if field == "mean_speed" {
                "world length per simulation-second"
            } else {
                "dimensionless"
            },
        }
    }
}

fn selection(names: &[String]) -> Result<Vec<usize>, CoreError> {
    if names.is_empty() {
        return Ok((0..MEASURES.len()).collect());
    }
    let mut selected = Vec::new();
    for name in names {
        let index = (0..MEASURE_COUNT)
            .find(|&index| definition(index).name == name.as_str())
            .ok_or_else(|| {
                refused(format!(
                    "unknown trajectory measure {name:?}; available: {}",
                    (0..MEASURE_COUNT)
                        .map(|index| definition(index).name)
                        .collect::<Vec<_>>()
                        .join(", ")
                ))
            })?;
        if !selected.contains(&index) {
            selected.push(index);
        }
    }
    Ok(selected)
}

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
    /// Selected measures in output order; the default remains [`MEASURES`].
    pub measures: Vec<&'static str>,
    /// Basis and units in the same order as `measures`.
    pub definitions: Vec<MeasureDefinition>,
    /// Every point includes exact per-seed observations when true. Omitted
    /// for the original aggregate-only output.
    #[serde(skip_serializing_if = "is_false")]
    pub per_seed: bool,
    /// The exact disk sampled at every metric tick, when regional sampling
    /// was declared. Endpoint-only experiments have no regional trajectory.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub measurement_region: Option<Disk>,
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
    /// First verified source epoch when sampled diagnostics are selected.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub first_epoch: Option<u64>,
    /// Last verified source epoch; every intervening epoch advances strictly.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub last_epoch: Option<u64>,
}

/// One declared seed's values at a point's exact committed tick.
#[derive(Debug, Clone, Copy, Serialize)]
pub struct SeedValue {
    /// The full seed identity; never converted to a floating-point number.
    pub seed: u64,
    /// Control value, if the sample exists and this measure is defined.
    pub control: Option<f64>,
    /// Treatment value, if the sample exists and this measure is defined.
    pub condition: Option<f64>,
    /// Treatment minus control, defined only when both values are defined.
    pub delta: Option<f64>,
    /// Whether the control recorded a sample at this exact tick. True with
    /// a null value means the recorded measure is undefined, not missing.
    pub control_observed: bool,
    /// Whether the treatment recorded a sample at this exact tick.
    pub condition_observed: bool,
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
    /// One of the selected measures.
    pub measure: &'static str,
    /// The complete or sampled basis declared in the stream's start.
    pub basis: &'static str,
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
    /// Exact observations in the split's declared seed order, including
    /// unpaired and undefined observations. Present only with `per_seed`.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub seed_values: Option<Vec<SeedValue>>,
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
    #[serde(default)]
    measurement_region: Option<Disk>,
    #[serde(default)]
    regional_metrics: bool,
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
    first_epoch: Option<u64>,
    last_epoch: Option<u64>,
    last_region: Option<RegionObservation<u64>>,
}

#[derive(Clone, Copy)]
struct Sample {
    tick: u64,
    epoch: Option<u64>,
    values: [Option<f64>; MEASURE_COUNT],
    region: Option<RegionObservation<u64>>,
}

#[derive(Default)]
struct Cumulative {
    tick: u64,
    counts: [u64; CUMULATIVE_COUNTS],
    energy: [f64; CUMULATIVE_MEASURES.len() - CUMULATIVE_COUNTS],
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

impl Cumulative {
    fn record(
        &mut self,
        window: &Value,
        tick: u64,
        selected: &[usize],
        values: &mut [Option<f64>; MEASURE_COUNT],
    ) -> Result<(), CoreError> {
        if !selected.iter().any(|&index| index >= CUMULATIVE_START) {
            return Ok(());
        }
        if integer(window, "from")? != self.tick
            || integer(window, "to")? != tick
            || tick <= self.tick
        {
            return Err(refused(format!(
                "cumulative trajectories require contiguous metric windows from tick 0 at tick {tick}"
            )));
        }
        if integer(object(window, "tally")?, "ticks")? != tick - self.tick {
            return Err(refused(format!(
                "cumulative metric window tick count disagrees with its interval at tick {tick}"
            )));
        }
        for &index in selected {
            if index < CUMULATIVE_START {
                continue;
            }
            let offset = index - CUMULATIVE_START;
            let (name, group, field) = CUMULATIVE_MEASURES[offset];
            let source = if group.is_empty() {
                window
            } else {
                object(window, group)?
            };
            let total = if offset < CUMULATIVE_COUNTS {
                self.counts[offset] = self.counts[offset]
                    .checked_add(integer(source, field)?)
                    .ok_or_else(|| refused(format!("{name} overflows u64 at tick {tick}")))?;
                // Keep exact integer accumulation even after the prefix exceeds
                // f64's exact integer range; convert only this observation.
                self.counts[offset] as f64
            } else {
                let energy = &mut self.energy[offset - CUMULATIVE_COUNTS];
                let next = *energy + finite(source, field)?;
                if !next.is_finite() {
                    return Err(refused(format!("{name} overflows f64 at tick {tick}")));
                }
                *energy = next;
                next
            };
            values[index] = Some(total);
        }
        self.tick = tick;
        Ok(())
    }
}

fn sampled_value(sampled: &Value, index: usize, live: u64) -> Result<Option<f64>, CoreError> {
    let (name, group, field) = SAMPLED_MEASURES[index - MEASURES.len()];
    let value = match object(sampled, group)?.get(field) {
        Some(Value::Null) => None,
        Some(value) => Some(
            value
                .as_f64()
                .filter(|number| number.is_finite())
                .ok_or_else(|| refused(format!("invalid sampled measure {name}")))?,
        ),
        None => return Err(refused(format!("missing sampled measure {name}"))),
    };
    let invalid = match field {
        "mean_speed" | "moving" => value.is_none() != (live == 0),
        "morisita" => value.is_none() != (live < 2),
        "occupied" => value.is_none() || (value == Some(0.0)) != (live == 0),
        _ => false,
    };
    if invalid {
        return Err(refused(format!(
            "sampled measure {name} disagrees with the live population"
        )));
    }
    if let Some(number) = value {
        let valid = match field {
            "moving" | "occupied" | "top_decile_share" => (0.0..=1.0).contains(&number),
            // Correlations are signed; the Gini formula can also record a
            // small negative roundoff residue on uniform F32 texels. Preserve
            // either statistic as recorded, leaving room for finite paired
            // subtraction without clipping or inventing a tolerance.
            "gini" | "morans_i" => number.abs() <= f64::MAX / 2.0,
            _ => number >= 0.0,
        };
        if !valid {
            return Err(refused(format!("sampled measure {name} is out of range")));
        }
    }
    Ok(value)
}

fn check_region_declaration(value: &Value, expected: Option<Disk>) -> Result<(), CoreError> {
    let found: Option<Disk> = value
        .get("measurement_region")
        .map(|value| {
            serde_json::from_value(value.clone()).map_err(|error| {
                refused(format!("invalid measurement_region declaration: {error}"))
            })
        })
        .transpose()?;
    let same = match (found, expected) {
        (None, None) => true,
        (Some(found), Some(expected)) => {
            found.radius.to_bits() == expected.radius.to_bits()
                && found
                    .center
                    .into_iter()
                    .zip(expected.center)
                    .all(|(found, expected)| found.to_bits() == expected.to_bits())
        }
        _ => false,
    };
    if !same {
        return Err(refused(
            "measurement_region declaration disagrees with the experiment",
        ));
    }
    Ok(())
}

// Comparing two sums of nonnegative terms must allow their different reduction
// orders. Each order has at most 2*terms+1 additions. The standard gamma_n
// error bound, applied to both sums, allows native interleaved-carrier roundoff
// without rounding a recorded observation or accepting an arbitrary tolerance.
fn matching_nonnegative_sum(interleaved: f64, separated: f64, terms: u64) -> bool {
    if interleaved == separated {
        return true;
    }
    let roundings = (2.0 * terms as f64 + 1.0) * f64::EPSILON;
    if !separated.is_finite() || roundings >= 0.25 {
        return false;
    }
    let gamma = roundings / (1.0 - roundings);
    (interleaved - separated).abs() / interleaved.max(separated) <= 2.0 * gamma / (1.0 - gamma)
}

fn regional_sample(
    record: &Value,
    holdings: &Value,
    live: u64,
    lineages: u64,
    declared: bool,
) -> Result<Option<RegionObservation<u64>>, CoreError> {
    if !declared {
        if record.get("region").is_some() {
            return Err(refused(
                "regional metric payload has no declared regional sampling",
            ));
        }
        return Ok(None);
    }
    let region: RegionObservation<u64> = serde_json::from_value(object(record, "region")?.clone())
        .map_err(|error| refused(format!("invalid regional metric payload: {error}")))?;
    if ![
        region.organism_energy,
        region.field_energy,
        region.field_carriers.nutrient,
        region.total_energy,
    ]
    .into_iter()
    .chain(region.field_carriers.trail)
    .all(|value| value.is_finite() && value >= 0.0)
    {
        return Err(refused(
            "regional metrics have negative or non-finite holdings",
        ));
    }
    if region.lineages > region.organisms
        || region.organisms > live
        || region.lineages > lineages
        || (region.organisms == 0) != (region.lineages == 0)
        || (region.organisms == 0) != (region.organism_energy == 0.0)
        || region.total_energy.to_bits() != (region.organism_energy + region.field_energy).to_bits()
        || (region.cells == 0 && region.field_energy != 0.0)
        || !matching_nonnegative_sum(
            region.field_energy,
            region.field_carriers.nutrient + region.field_carriers.trail.unwrap_or(0.0),
            region.cells,
        )
    {
        return Err(refused(
            "regional metrics have inconsistent counts or energy totals",
        ));
    }
    let whole_organisms = finite(holdings, "organisms")?;
    if region.organism_energy > whole_organisms
        && !matching_nonnegative_sum(region.organism_energy, whole_organisms, live)
    {
        return Err(refused("regional organism energy exceeds the whole world"));
    }
    let whole: crate::metrics::CarrierHoldings =
        serde_json::from_value(object(holdings, "field_carriers")?.clone())
            .map_err(|error| refused(format!("invalid whole-world carrier holdings: {error}")))?;
    if ![whole.nutrient]
        .into_iter()
        .chain(whole.trail)
        .all(|value| value.is_finite() && value >= 0.0)
        || whole.trail.is_some() != region.field_carriers.trail.is_some()
        // Each regional carrier sum is a subsequence of the whole carrier's
        // nonnegative, cell-ordered sum, so it cannot exceed it.
        || region.field_carriers.nutrient > whole.nutrient
        || region
            .field_carriers
            .trail
            .zip(whole.trail)
            .is_some_and(|(region, whole)| region > whole)
    {
        return Err(refused(
            "regional carrier holdings disagree with the whole world",
        ));
    }
    Ok(Some(region))
}

fn parse_sample(
    record: &Value,
    selected: &[usize],
    design: &Design,
    cumulative: &mut Cumulative,
) -> Result<Sample, CoreError> {
    let population = object(record, "population")?;
    let lineages = object(record, "lineages")?;
    let window = object(record, "window")?;
    let holdings = object(window, "holdings")?;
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
    let tick = integer(record, "tick")?;
    let mut values = [None; MEASURE_COUNT];
    values[..MEASURES.len()].copy_from_slice(&[
        Some(live as f64),
        Some(finite(holdings, "field")?),
        Some(finite(holdings, "organisms")?),
        Some(alive as f64),
        entropy,
    ]);
    if selected
        .iter()
        .any(|index| (CARRIER_START..REGIONAL_START).contains(index))
    {
        // Older records have only an aggregate. Refuse a selected breakdown
        // that was never recorded; do not infer zero trails or nutrient totals.
        let carriers = object(holdings, "field_carriers")?;
        values[CARRIER_START] = Some(finite(carriers, "nutrient")?);
        values[CARRIER_START + 1] = match carriers.get("trail") {
            Some(Value::Null) => None,
            Some(_) => Some(finite(carriers, "trail")?),
            None => return Err(refused("missing trail-carrier availability or energy")),
        };
    }
    let is_sampled = |index| (MEASURES.len()..CARRIER_START).contains(&index);
    let epoch = if selected.iter().copied().any(is_sampled) {
        let sampled = object(record, "sampled")?;
        if integer(sampled, "source_tick")? != tick || integer(sampled, "lag")? != 0 {
            return Err(refused(format!(
                "sampled diagnostics at tick {tick} do not come from its exact committed epoch"
            )));
        }
        let epoch = integer(sampled, "epoch")?;
        for &index in selected {
            if is_sampled(index) {
                values[index] = sampled_value(sampled, index, live)?;
            }
        }
        Some(epoch)
    } else {
        None
    };
    let region = regional_sample(record, holdings, live, alive, design.regional_metrics)?;
    if let Some(region) = region {
        values[REGIONAL_START..CUMULATIVE_START].copy_from_slice(&[
            Some(region.organisms as f64),
            Some(region.lineages as f64),
            Some(region.cells as f64),
            Some(region.organism_energy),
            Some(region.field_energy),
            Some(region.field_carriers.nutrient),
            region.field_carriers.trail,
            Some(region.total_energy),
        ]);
    }
    cumulative.record(window, tick, selected, &mut values)?;
    Ok(Sample {
        tick,
        epoch,
        values,
        region,
    })
}

/// The line buffer never exceeds MAX_RECORD_BYTES, even for a corrupt file.
pub(crate) struct Records {
    path: PathBuf,
    input: BufReader<File>,
    line: Vec<u8>,
    hash: Sha256Stream,
}

impl Records {
    pub(crate) fn open(path: &Path) -> Result<Self, CoreError> {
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

    pub(crate) fn next(&mut self) -> Result<Option<Value>, CoreError> {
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

    pub(crate) fn digest(&mut self) -> String {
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
    selected: &[usize],
) -> Result<Observations, CoreError> {
    let mut observations = Observations::default();
    let mut cumulative = Cumulative::default();
    let mut started = false;
    let mut ended = false;
    let mut errored = false;
    let mut keeps_checkpoints = false;
    let mut last_checkpoint = None;
    let mut grid_cells = 0;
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
                check_region_declaration(
                    metrics,
                    design
                        .measurement_region
                        .filter(|_| design.regional_metrics),
                )?;
                if design.regional_metrics {
                    let grid: [u64; 2] = serde_json::from_value(
                        record
                            .get("grid")
                            .cloned()
                            .ok_or_else(|| refused("regional run has no field grid"))?,
                    )
                    .map_err(|error| refused(format!("invalid regional field grid: {error}")))?;
                    grid_cells = grid[0]
                        .checked_mul(grid[1])
                        .filter(|cells| *cells > 0)
                        .ok_or_else(|| refused("regional field grid is empty or overflows"))?;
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
                    || !digest
                        .bytes()
                        .all(|byte| byte.is_ascii_digit() || (b'a'..=b'f').contains(&byte))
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
                let sample = parse_sample(&record, selected, design, &mut cumulative)?;
                if sample
                    .region
                    .is_some_and(|region| region.cells > grid_cells)
                {
                    return Err(refused(format!(
                        "run {} regional field coverage exceeds its recorded grid",
                        row.ordinal
                    )));
                }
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
                if let Some(epoch) = sample.epoch {
                    if observations
                        .last_epoch
                        .is_some_and(|previous| epoch <= previous)
                    {
                        return Err(refused(format!(
                            "run {} sampled source epochs do not advance at tick {}",
                            row.ordinal, sample.tick
                        )));
                    }
                    observations.first_epoch.get_or_insert(epoch);
                    observations.last_epoch = Some(epoch);
                }
                if let (Some(previous), Some(region)) = (observations.last_region, sample.region)
                    && (previous.cells != region.cells
                        || previous.field_carriers.trail.is_some()
                            != region.field_carriers.trail.is_some())
                {
                    return Err(refused(format!(
                        "run {} regional coverage or carrier availability changes at tick {}",
                        row.ordinal, sample.tick
                    )));
                }
                observations.last_region = sample.region;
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
    if design.regional_metrics && row.status != "error" && result.tick > 0 {
        let endpoint = result
            .measures
            .and_then(|measures| measures.region)
            .ok_or_else(|| refused("regional run has no recorded regional endpoint"))?;
        if observations.last_region != Some(endpoint) {
            return Err(refused(format!(
                "run {} final regional sample disagrees with its endpoint",
                row.ordinal
            )));
        }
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
    design: &Design,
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
    check_transplant_provenance(&manifest, condition.transplant.as_ref())
        .map_err(|detail| refused(format!("run {} {detail}", row.ordinal)))?;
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
    let absent_provenance = Value::Null;
    let provenance = manifest.get("provenance").unwrap_or(&absent_provenance);
    check_region_declaration(provenance, design.measurement_region)?;
    let regional_metrics = match provenance.get("regional_metrics") {
        None => false,
        Some(Value::Bool(enabled)) => *enabled,
        Some(_) => return Err(refused("manifest regional_metrics is not a boolean")),
    };
    if regional_metrics != design.regional_metrics {
        return Err(refused(
            "manifest regional sampling disagrees with the experiment",
        ));
    }
    let records_path = format!("runs/run-{:06}.ndjson", row.ordinal);
    let artifacts = manifest
        .get("artifacts")
        .and_then(Value::as_array)
        .ok_or_else(|| refused(format!("run {} has no artifact list", row.ordinal)))?;
    // Retained experiments also declare a world checkpoint. Trajectories
    // consume the records alone, so they do not need that world's files.
    let mut matching = artifacts.iter().filter(|artifact| {
        artifact.get("path").and_then(Value::as_str) == Some(records_path.as_str())
    });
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
    if design.regional_metrics && design.measurement_region.is_none() {
        return Err(refused(
            "regional sampling has no declared measurement_region",
        ));
    }
    if design.measurement_region.is_some_and(|region| {
        !region
            .center
            .into_iter()
            .all(|value| value.is_finite() && value >= 0.0)
            || !region.radius.is_finite()
            || region.radius <= 0.0
    }) {
        return Err(refused("invalid measurement_region in experiment design"));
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
        validate_manifest(&row, &result, &identity, condition, &design)?;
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
    cumulative: Cumulative,
}

impl Cursor {
    fn open(source: &Source, design: &Design, selected: &[usize]) -> Result<Self, CoreError> {
        let mut records = Records::open(&source.path)?;
        // Recheck then rewind this very handle: a replaced path cannot swap in
        // unverified bytes between validation and the bounded comparison.
        validate_records(&mut records, &source.row, &source.result, design, selected)?;
        records.rewind()?;
        let mut cursor = Self {
            records,
            pending: None,
            cumulative: Cumulative::default(),
        };
        cursor.advance(selected, design)?;
        Ok(cursor)
    }

    fn advance(&mut self, selected: &[usize], design: &Design) -> Result<(), CoreError> {
        self.pending = None;
        while let Some(record) = self.records.next()? {
            if record.get("record").and_then(Value::as_str) == Some("metrics") {
                self.pending = Some(parse_sample(
                    &record,
                    selected,
                    design,
                    &mut self.cumulative,
                )?);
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
    selected: &[usize],
    per_seed: bool,
    emit: &mut impl FnMut(&Record) -> Result<(), CoreError>,
) -> Result<u64, CoreError> {
    let mut pairs = Vec::with_capacity(comparison.pairs.len());
    for pair in &comparison.pairs {
        pairs.push(Pair {
            seed: pair.seed,
            control: pair
                .control
                .map(|index| Cursor::open(&sources[index], design, selected))
                .transpose()?,
            condition: pair
                .condition
                .map(|index| Cursor::open(&sources[index], design, selected))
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
        for &measure_index in selected {
            let measure = definition(measure_index);
            let mut statistics = Statistics::default();
            let mut paired_seeds = Vec::new();
            let mut unpaired_seeds = Vec::new();
            let mut undefined_seeds = Vec::new();
            let mut seed_values = per_seed.then(|| Vec::with_capacity(pairs.len()));
            for pair in &pairs {
                let control_sample = observed(&pair.control, tick);
                let condition_sample = observed(&pair.condition, tick);
                let control = control_sample.and_then(|sample| sample.values[measure_index]);
                let condition = condition_sample.and_then(|sample| sample.values[measure_index]);
                if let Some(values) = &mut seed_values {
                    values.push(SeedValue {
                        seed: pair.seed,
                        control,
                        condition,
                        delta: control.zip(condition).map(|(a, b)| b - a),
                        control_observed: control_sample.is_some(),
                        condition_observed: condition_sample.is_some(),
                    });
                }
                if control_sample.is_some() && condition_sample.is_some() {
                    match (control, condition) {
                        (Some(control), Some(condition)) => {
                            statistics.add(control, condition);
                            paired_seeds.push(pair.seed);
                        }
                        _ => undefined_seeds.push(pair.seed),
                    }
                } else {
                    unpaired_seeds.push(pair.seed);
                }
            }
            emit(&Record::Point(Point {
                schema: SCHEMA,
                condition: comparison.condition.clone(),
                control: design.control.clone(),
                split: comparison.split.to_owned(),
                tick,
                measure: measure.name,
                basis: measure.basis,
                n: statistics.n,
                control_mean: (statistics.n > 0).then_some(statistics.control),
                condition_mean: (statistics.n > 0).then_some(statistics.condition),
                delta_mean: (statistics.n > 0).then_some(statistics.delta),
                delta_min: statistics.min,
                delta_max: statistics.max,
                paired_seeds,
                unpaired_seeds,
                undefined_seeds,
                seed_values,
            }))?;
            points += 1;
        }
        for pair in &mut pairs {
            for cursor in [&mut pair.control, &mut pair.condition]
                .into_iter()
                .flatten()
            {
                if cursor.pending.is_some_and(|sample| sample.tick == tick) {
                    cursor.advance(selected, design)?;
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
    emit: impl FnMut(&Record) -> Result<(), CoreError>,
) -> Result<(), CoreError> {
    trajectories_with_measures(directory, &[], emit)
}

/// Stream selected state, cumulative window-total or sampled trajectories.
///
/// An empty selection retains [`trajectories`]' five default measures. Names
/// are emitted in request order, with duplicates removed. Sampled diagnostics
/// require a render epoch at the exact metric tick, zero lag and strictly
/// increasing epoch identities; missing selected fields are refused before
/// output, while a recorded null remains an explicitly undefined observation.
/// Every selected measure declares its basis and units in the start record.
/// Cumulative measures sum complete recorded windows from tick zero, using
/// checked integer counts and finite nonnegative energy totals. Their prefixes
/// remain comparable at an exact tick even when the contributing windows differ.
///
/// # Errors
/// [`trajectories`]' refusals, unknown measure names, or invalid selected
/// sampled values, source epochs or cumulative window totals. Complete-state
/// defaults do not require diagnostics or counters that they do not consume.
pub fn trajectories_with_measures(
    directory: &Path,
    measures: &[String],
    emit: impl FnMut(&Record) -> Result<(), CoreError>,
) -> Result<(), CoreError> {
    trajectories_with_options(
        directory,
        &TrajectoryOptions {
            measures: measures.to_vec(),
            per_seed: false,
        },
        emit,
    )
}

/// Stream selected trajectories with optional exact per-seed observations.
///
/// With [`TrajectoryOptions::per_seed`], every point contains one [`SeedValue`]
/// for each seed in its declared split, in declaration order. An observed flag
/// distinguishes an absent exact-tick sample from a recorded undefined value;
/// either side's defined value is retained even without its counterpart. Paired
/// statistics still use only seeds with both values defined. The extra rows
/// live only until that point's callback returns; histories are never collected.
/// With the default options, the output is identical to [`trajectories`].
///
/// # Errors
/// The same pre-output validation and callback failures as
/// [`trajectories_with_measures`].
pub fn trajectories_with_options(
    directory: &Path,
    options: &TrajectoryOptions,
    mut emit: impl FnMut(&Record) -> Result<(), CoreError>,
) -> Result<(), CoreError> {
    let selected = selection(&options.measures)?;
    let (identity, design, mut sources) = load(directory)?;
    if selected
        .iter()
        .any(|index| (REGIONAL_START..CUMULATIVE_START).contains(index))
        && !design.regional_metrics
    {
        return Err(refused(
            "regional trajectories were not recorded: enable regional_metrics in the experiment specification",
        ));
    }
    let comparisons = comparisons(&design, &sources)?;
    // Reject oversized comparisons before scanning potentially long files.
    // All metadata, artifacts and observations are still checked before output.
    for source in &mut sources {
        source.observations = validate_records(
            &mut Records::open(&source.path)?,
            &source.row,
            &source.result,
            &design,
            &selected,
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
        measures: selected
            .iter()
            .map(|&index| definition(index).name)
            .collect(),
        definitions: selected.iter().map(|&index| definition(index)).collect(),
        per_seed: options.per_seed,
        measurement_region: design
            .measurement_region
            .filter(|_| design.regional_metrics),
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
            first_epoch: source.observations.first_epoch,
            last_epoch: source.observations.last_epoch,
        }))?;
    }
    let mut points = 0;
    for comparison in &comparisons {
        points += compare(
            comparison,
            &design,
            &sources,
            &selected,
            options.per_seed,
            &mut emit,
        )?;
    }
    emit(&Record::End(End {
        schema: SCHEMA,
        comparisons: comparisons.len(),
        points,
    }))
}
