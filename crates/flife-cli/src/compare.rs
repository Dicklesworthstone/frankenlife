//! Read-only, simulation-time-aligned comparisons of related runs
//! (FL-039; plan §14.4, §15.3). Each side is reconstructed independently
//! from its retained command history. Only compact measurements survive
//! between sides: comparing two worlds never holds two genome banks.
//!
//! Differences are treatment minus control. These are observations of one
//! paired experiment, not a statistical effect estimate. Organism IDs are
//! never paired across branches: different birth histories can issue the
//! same numeric ID to different descendants.

use std::num::NonZeroU64;
use std::path::Path;

use flife_core::ids::{LineageId, SessionId};
use flife_core::{CoreError, Sha256Digest, Tick, branch_config_changes};
use flife_engine::{RegionMeasurement, World};
use flife_runtime::Fork;
use flife_store::ChunkStore;
use serde::{Deserialize, Serialize};

use crate::branch::ForkRecord;
use crate::discovery::Disk;
use crate::inspect::InspectedCheckpoint;
use crate::metrics::CarrierHoldings;
use crate::persist::{
    STORE_DIR, StoreDurability, read_config, read_run_catalog, recover_at, run_identity,
};
use crate::run::{CheckpointAt, JournalMarks, SkippedCheckpoint};

/// The branch comparison record's schema.
pub const COMPARISON_SCHEMA: &str = "frankenlife.branch-comparison.v1";
/// Bound on retained comparison rows. Increase the sampling interval for
/// longer trajectories; no scientific ticks are skipped during replay.
pub const MAX_COMPARISON_SAMPLES: u64 = 4096;

/// Exact committed boundaries to compare.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CompareOptions {
    /// First committed tick, at or after both selected sessions' forks.
    pub at: u64,
    /// Last committed tick, included even when not on the sample interval.
    /// `None` compares only `at`.
    pub until: Option<u64>,
    /// Sample every this many ticks relative to `at`.
    pub every: NonZeroU64,
}

impl Default for CompareOptions {
    fn default() -> Self {
        Self {
            at: 0,
            until: None,
            every: NonZeroU64::MIN,
        }
    }
}

/// Exact live-state counts; no genome parameter values are read to compute
/// these measurements.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
pub struct ComparisonCounts<T> {
    /// Live organisms.
    pub live: T,
    /// Live founders, including organisms introduced as founders.
    pub founders_alive: T,
    /// Live organisms with a parent.
    pub descendants_alive: T,
    /// Distinct live founder lineages.
    pub lineages_alive: T,
    /// Highest live generation; zero for an empty world.
    pub max_generation: T,
    /// Logical parameters of the live independent controllers.
    pub neural_parameters: T,
}

impl ComparisonCounts<u64> {
    fn difference(self, control: Self) -> ComparisonCounts<i128> {
        ComparisonCounts {
            live: i128::from(self.live) - i128::from(control.live),
            founders_alive: i128::from(self.founders_alive) - i128::from(control.founders_alive),
            descendants_alive: i128::from(self.descendants_alive)
                - i128::from(control.descendants_alive),
            lineages_alive: i128::from(self.lineages_alive) - i128::from(control.lineages_alive),
            max_generation: i128::from(self.max_generation) - i128::from(control.max_generation),
            neural_parameters: i128::from(self.neural_parameters)
                - i128::from(control.neural_parameters),
        }
    }
}

/// Committed energy holdings and cumulative ledger flows since founding.
/// The shared pre-fork ledger cancels in treatment-minus-control differences.
#[derive(Debug, Clone, Copy, PartialEq, Serialize)]
pub struct ComparisonEnergy {
    /// Energy held in all field carriers.
    pub field: f64,
    /// Separate carrier holdings, or signed differences for a paired result.
    pub field_carriers: CarrierHoldings,
    /// Energy held by live organisms.
    pub organisms: f64,
    /// Field plus organism holdings.
    pub total: f64,
    /// Cumulative declared external injection.
    pub injected: f64,
    /// Cumulative declared external removal.
    pub removed: f64,
    /// Cumulative paid dissipation.
    pub dissipated: f64,
    /// Cumulative signed numerical residual.
    pub residual: f64,
}

fn carrier_difference(
    treatment: CarrierHoldings,
    control: CarrierHoldings,
) -> Result<CarrierHoldings, CoreError> {
    let trail = match (treatment.trail, control.trail) {
        (Some(treatment), Some(control)) => Some(treatment - control),
        (None, None) => None,
        _ => return Err(refused("compared worlds have different field carriers")),
    };
    Ok(CarrierHoldings {
        nutrient: treatment.nutrient - control.nutrient,
        trail,
    })
}

impl ComparisonEnergy {
    fn difference(self, control: Self) -> Result<Self, CoreError> {
        let difference = Self {
            field: self.field - control.field,
            field_carriers: carrier_difference(self.field_carriers, control.field_carriers)?,
            organisms: self.organisms - control.organisms,
            total: self.total - control.total,
            injected: self.injected - control.injected,
            removed: self.removed - control.removed,
            dissipated: self.dissipated - control.dissipated,
            residual: self.residual - control.residual,
        };
        if ![
            difference.field,
            difference.field_carriers.nutrient,
            difference.organisms,
            difference.total,
            difference.injected,
            difference.removed,
            difference.dissipated,
            difference.residual,
        ]
        .into_iter()
        .chain(difference.field_carriers.trail)
        .all(f64::is_finite)
        {
            return Err(CoreError::NumericalInvalid {
                quantity: "branch comparison energy difference",
                detail: "a treatment-minus-control difference is not finite".into(),
            });
        }
        Ok(difference)
    }
}

/// One side's measurements at an exact committed tick.
#[derive(Debug, Clone, Copy, PartialEq, Serialize)]
pub struct ComparisonState {
    /// Exact population and controller counts.
    pub counts: ComparisonCounts<u64>,
    /// Holdings and recorded cumulative energy flows.
    pub energy: ComparisonEnergy,
    /// Whether a recorded numerical fault stopped this world.
    pub faulted: bool,
}

/// One aligned pair, including signed treatment-minus-control differences.
#[derive(Debug, Clone, Copy, PartialEq, Serialize)]
pub struct ComparisonSample {
    /// Both worlds' committed tick.
    pub tick: u64,
    /// Control measurements.
    pub control: ComparisonState,
    /// Treatment measurements.
    pub treatment: ComparisonState,
    /// Exact signed count differences, without conversion to floating point.
    pub count_difference: ComparisonCounts<i128>,
    /// Signed energy differences in ecological energy units.
    pub energy_difference: ComparisonEnergy,
}

/// Holdings in the selected disk. Counts are unsigned on each side and
/// signed in the treatment-minus-control difference.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct RegionObservation<T> {
    /// Live organisms in the disk.
    pub organisms: T,
    /// Distinct live founder lineages represented in the disk.
    pub lineages: T,
    /// Field cells whose centres lie in the disk.
    pub cells: T,
    /// Energy held by the selected organisms.
    pub organism_energy: f64,
    /// Field energy, summed in cell order over all carriers.
    pub field_energy: f64,
    /// Energy summed separately for each field carrier.
    pub field_carriers: CarrierHoldings,
    /// Organism energy plus field energy.
    pub total_energy: f64,
}

impl<T> RegionObservation<T> {
    fn checked(self) -> Result<Self, CoreError> {
        if ![
            self.organism_energy,
            self.field_energy,
            self.field_carriers.nutrient,
            self.total_energy,
        ]
        .into_iter()
        .chain(self.field_carriers.trail)
        .all(f64::is_finite)
        {
            return Err(CoreError::NumericalInvalid {
                quantity: "regional energy",
                detail: "a regional holding or difference is not finite".into(),
            });
        }
        Ok(self)
    }
}

impl RegionObservation<u64> {
    pub(crate) fn measured(region: RegionMeasurement) -> Result<Self, CoreError> {
        Self {
            organisms: region.organisms,
            lineages: region.lineages,
            cells: region.cells,
            organism_energy: region.organism_energy,
            field_energy: region.field_energy,
            field_carriers: region.carrier_energy.into(),
            total_energy: region.organism_energy + region.field_energy,
        }
        .checked()
    }

    fn difference(self, control: Self) -> Result<RegionObservation<i128>, CoreError> {
        RegionObservation {
            organisms: i128::from(self.organisms) - i128::from(control.organisms),
            lineages: i128::from(self.lineages) - i128::from(control.lineages),
            cells: i128::from(self.cells) - i128::from(control.cells),
            organism_energy: self.organism_energy - control.organism_energy,
            field_energy: self.field_energy - control.field_energy,
            field_carriers: carrier_difference(self.field_carriers, control.field_carriers)?,
            total_energy: self.total_energy - control.total_energy,
        }
        .checked()
    }
}

/// One aligned regional observation.
#[derive(Debug, Clone, Copy, PartialEq, Serialize)]
pub struct RegionSample {
    /// Both worlds' committed tick.
    pub tick: u64,
    /// Control holdings in the selected disk.
    pub control: RegionObservation<u64>,
    /// Treatment holdings in the same disk.
    pub treatment: RegionObservation<u64>,
    /// Treatment minus control, in the original count and energy units.
    pub difference: RegionObservation<i128>,
}

/// Measurements of the same periodic disk at each whole-world sample tick.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct RegionComparison {
    /// Disk centre in world coordinates.
    pub center: [f64; 2],
    /// Disk radius in world units.
    pub radius: f64,
    /// Samples in increasing committed tick order.
    pub samples: Vec<RegionSample>,
}

impl RegionComparison {
    fn paired(
        disk: Disk,
        control: Vec<RegionObservation<u64>>,
        treatment: Vec<RegionObservation<u64>>,
        aligned: &[ComparisonSample],
    ) -> Result<Self, CoreError> {
        let mut samples = Vec::new();
        reserve(&mut samples, aligned.len())?;
        for ((control, treatment), sample) in control.into_iter().zip(treatment).zip(aligned) {
            samples.push(RegionSample {
                tick: sample.tick,
                control,
                treatment,
                difference: treatment.difference(control)?,
            });
        }
        Ok(Self {
            center: disk.center,
            radius: disk.radius,
            samples,
        })
    }
}

/// The state and history actually used for one side of a comparison.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct ComparisonSource {
    /// The run's session identity.
    pub session: u64,
    /// This run's registered scientific model, including its control variant.
    pub model: String,
    /// This run's canonical configuration hash, including branch parameters.
    pub config_hash: String,
    /// State checkpoint restored before replay.
    pub checkpoint: Option<InspectedCheckpoint>,
    /// Newest valid checkpoint supplying volatile command history.
    pub history_checkpoint: Option<CheckpointAt>,
    /// Full write-ahead journal watermarks when that is the history source.
    pub journal: Option<JournalMarks>,
    /// Checkpoints passed over during reconstruction.
    pub skipped: Vec<SkippedCheckpoint>,
    /// Scientific state digest at the first compared tick.
    pub start_digest: String,
    /// Scientific state digest at the final compared tick.
    pub end_digest: String,
}

/// Deterministic paired measurements of related runs. Paths, host and
/// wall time are excluded; no saved checkpoint or command is changed.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct Comparison {
    /// `comparison`.
    pub record: &'static str,
    /// [`COMPARISON_SCHEMA`].
    pub schema: &'static str,
    /// The common canonical configuration hash, present only when both
    /// runs use the same parameters. Each source always names its own hash.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub config_hash: Option<String>,
    /// Admitted parameter keys that differ between the selected runs.
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub parameter_changes: Vec<String>,
    /// The shared scientific model, present only when both runs use the
    /// same identity. Each source always names its own model.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub model: Option<String>,
    /// Simulation seconds per tick as an exact rational.
    pub timestep: [u64; 2],
    /// A common ancestor checkpoint: recorded in both lineages, or verified
    /// in the ancestor run's own store for an ancestor/descendant pair.
    pub fork: ForkRecord,
    /// First sample tick.
    pub at: u64,
    /// Final sample tick.
    pub until: u64,
    /// Requested sampling interval, relative to `at`.
    pub every: u64,
    /// Control reconstruction provenance.
    pub control: ComparisonSource,
    /// Treatment reconstruction provenance.
    pub treatment: ComparisonSource,
    /// Aligned samples, increasing in simulation time.
    pub samples: Vec<ComparisonSample>,
    /// The requested disk and its aligned samples, when selected.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub region: Option<RegionComparison>,
}

fn refused(detail: impl Into<String>) -> CoreError {
    CoreError::StateConflict {
        operation: "compare branches",
        detail: detail.into(),
    }
}

fn sample_count(options: CompareOptions) -> Result<usize, CoreError> {
    let until = options.until.unwrap_or(options.at);
    let span = until
        .checked_sub(options.at)
        .ok_or_else(|| refused("the final tick is before the first compared tick"))?;
    let count = (span / options.every.get())
        .checked_add(1)
        .and_then(|count| count.checked_add(u64::from(span % options.every.get() != 0)))
        .ok_or(CoreError::Overflow {
            quantity: "branch comparison samples",
        })?;
    if count > MAX_COMPARISON_SAMPLES {
        return Err(CoreError::BudgetExhausted {
            budget: "branch comparison samples; increase --every",
            required: count,
            available: MAX_COMPARISON_SAMPLES,
        });
    }
    usize::try_from(count).map_err(|_| CoreError::Overflow {
        quantity: "branch comparison samples",
    })
}

fn reserve<T>(values: &mut Vec<T>, count: usize) -> Result<(), CoreError> {
    values
        .try_reserve_exact(count)
        .map_err(|_| CoreError::AllocationFailed {
            buffer: "branch comparison observations",
            bytes: (count as u64).saturating_mul(size_of::<T>() as u64),
        })
}

/// Session IDs alone are not provenance: independently founded runs all
/// use `RUN_SESSION`. An ancestor must still hold the exact checkpoint its
/// descendant records, not merely a checkpoint at the same tick. Verify
/// the container's bytes without restoring or holding another genome bank.
fn verify_ancestor(
    run_dir: &Path,
    revision: Sha256Digest,
    session: SessionId,
    lineage: &[Fork],
    fork: Fork,
) -> Result<(), CoreError> {
    let store_path = run_dir.join(STORE_DIR);
    if !store_path.is_dir() {
        return Err(refused("the ancestor has no saved checkpoint store"));
    }
    let store = ChunkStore::open(store_path, StoreDurability::ProcessCrash)?;
    let sequences = read_run_catalog(run_dir, revision, |actual_session, journal| {
        if actual_session != session || journal.lineage()? != lineage {
            return Err(refused(
                "the ancestor's identity changed while verifying the shared checkpoint",
            ));
        }
        journal.matching_checkpoints(fork.tick, fork.checkpoint)
    })?;
    for sequence in sequences {
        if store.verify(sequence).ok() == Some(fork.checkpoint) {
            return Ok(());
        }
    }
    Err(refused(format!(
        "the ancestor no longer holds a verified shared checkpoint {} at tick {}",
        fork.checkpoint.to_hex(),
        fork.tick.get()
    )))
}

fn common_fork(
    control: &Path,
    treatment: &Path,
    revisions: [Sha256Digest; 2],
    control_session: SessionId,
    treatment_session: SessionId,
    control_lineage: &[Fork],
    treatment_lineage: &[Fork],
) -> Result<Fork, CoreError> {
    if control_session == treatment_session {
        return Err(refused("comparison requires distinct sessions"));
    }
    let shared = control_lineage
        .iter()
        .zip(treatment_lineage)
        .take_while(|(left, right)| left == right)
        .count();
    // A complete lineage prefix plus the next parent identifies a possible
    // ancestor. The exact retained checkpoint establishes that relationship.
    if shared == control_lineage.len()
        && let Some(&fork) = treatment_lineage.get(shared)
        && fork.parent == control_session
    {
        verify_ancestor(
            control,
            revisions[0],
            control_session,
            control_lineage,
            fork,
        )?;
        return Ok(fork);
    }
    if shared == treatment_lineage.len()
        && let Some(&fork) = control_lineage.get(shared)
        && fork.parent == treatment_session
    {
        verify_ancestor(
            treatment,
            revisions[1],
            treatment_session,
            treatment_lineage,
            fork,
        )?;
        return Ok(fork);
    }
    // Siblings and cousins share an exact ancestor checkpoint, even when
    // they subsequently fork at different ticks. Different checkpoints of
    // one parent ID alone are insufficient evidence of a common history.
    if let Some(fork) = shared.checked_sub(1).and_then(|i| control_lineage.get(i)) {
        return Ok(*fork);
    }
    Err(refused(
        "comparison requires a verified ancestor checkpoint or a common recorded fork",
    ))
}

fn measure(world: &World, lineages: &mut Vec<LineageId>) -> Result<ComparisonState, CoreError> {
    lineages.clear();
    reserve(lineages, world.population().len())?;
    let mut founders_alive = 0;
    let mut max_generation = 0;
    for organism in world.population().iter() {
        founders_alive += u64::from(organism.parent.is_none());
        max_generation = max_generation.max(u64::from(organism.generation.get()));
        lineages.push(organism.lineage);
    }
    lineages.sort_unstable();
    lineages.dedup();
    let live = u64::try_from(world.population().len()).map_err(|_| CoreError::Overflow {
        quantity: "compared live population",
    })?;
    let holdings = world.ledger().holdings();
    let ledger = world.ledger().report();
    Ok(ComparisonState {
        counts: ComparisonCounts {
            live,
            founders_alive,
            descendants_alive: live - founders_alive,
            lineages_alive: lineages.len() as u64,
            max_generation,
            neural_parameters: world.quota().logical_bytes() / world.quota().dtype().bytes(),
        },
        energy: ComparisonEnergy {
            field: holdings.field(),
            field_carriers: world.field().carrier_energy().into(),
            organisms: holdings.organisms(),
            total: holdings.total(),
            injected: ledger.injected,
            removed: ledger.removed,
            dissipated: ledger.dissipated,
            residual: ledger.residual,
        },
        faulted: world.fault().is_some(),
    })
}

struct Observations {
    source: ComparisonSource,
    states: Vec<ComparisonState>,
    regions: Vec<RegionObservation<u64>>,
}

fn collect(
    run_dir: &Path,
    options: CompareOptions,
    count: usize,
    revision: Sha256Digest,
    session: SessionId,
    lineage: &[Fork],
    region: Option<Disk>,
) -> Result<Observations, CoreError> {
    let mut run = recover_at(run_dir, options.at)?;
    if run.config.config_hash() != revision
        || run.book.session() != session
        || run.book.lineage() != lineage
    {
        return Err(refused(
            "a branch's identity changed while preparing the comparison",
        ));
    }
    // At peak, both compact series and the output rows can coexist. One
    // population-sized lineage scratch vector is reused; no genomes are copied.
    let mut row_bytes = 2 * size_of::<ComparisonState>() + size_of::<ComparisonSample>();
    if region.is_some() {
        row_bytes += 2 * size_of::<RegionObservation<u64>>() + size_of::<RegionSample>();
    }
    let rows = (count as u64).saturating_mul(row_bytes as u64);
    let scratch = (run.world.population().capacity() as u64)
        .saturating_mul(size_of::<LineageId>() as u64);
    run.world.admit_memory(
        false,
        crate::checkpointing::CHECKPOINT_FIXED_BYTES,
        rows.saturating_add(scratch),
    )?;
    let mut states = Vec::new();
    reserve(&mut states, count)?;
    let mut regions = Vec::new();
    if region.is_some() {
        reserve(&mut regions, count)?;
    }
    let mut lineages = Vec::new();
    let start_digest = run.world.digest().to_hex();
    let until = options.until.unwrap_or(options.at);
    let mut tick = options.at;
    loop {
        run.replay
            .advance_to(&mut run.world, &mut run.book, Tick::new(tick))?;
        states.push(measure(&run.world, &mut lineages)?);
        if let Some(disk) = region {
            let measured = run
                .world
                .measure_region_with_scratch(disk.center, disk.radius, &mut lineages)?;
            regions.push(RegionObservation::measured(measured)?);
        }
        if tick == until {
            break;
        }
        tick += (until - tick).min(options.every.get());
    }
    let end_digest = if options.at == until {
        start_digest.clone()
    } else {
        run.world.digest().to_hex()
    };
    let checkpoint = run
        .from
        .zip(run.from_sha256)
        .map(|(at, digest)| InspectedCheckpoint {
            sequence: at.sequence,
            tick: at.tick,
            sha256: digest.to_hex(),
        });
    Ok(Observations {
        source: ComparisonSource {
            session: session.get(),
            model: run.config.config().model.clone(),
            config_hash: revision.to_hex(),
            checkpoint,
            history_checkpoint: run.history_from,
            journal: run.journal,
            skipped: run.skipped,
            start_digest,
            end_digest,
        },
        states,
        regions,
    })
}

/// Compare sibling or cousin branches, or an ancestor run and its descendant,
/// at exact simulation ticks. Cousins must share an exact recorded fork; an
/// ancestor must retain the verified checkpoint its descendant names. Recorded
/// interventions and cancellations are replayed at their original boundaries.
/// A requested interval beyond the saved history continues each run's known
/// pending commands privately.
/// Compatible parameter and scientific-control branches replay under their
/// own configurations; each side names its model and revision, and the result
/// lists all changed configuration keys.
///
/// The first world is released before loading the second. Saved run files
/// are unchanged. An active writer, incompatible histories, a capacity pause
/// or a numerical fault preventing the requested tick is an error; a partial
/// trajectory is never presented as a complete paired result.
///
/// # Errors
/// Recovery and replay errors; incompatible configurations, sessions that are
/// not provably related and distinct, a target before either session's fork, a reversed
/// interval, more than [`MAX_COMPARISON_SAMPLES`] rows, or insufficient memory.
pub fn compare(
    control: &Path,
    treatment: &Path,
    options: &CompareOptions,
) -> Result<Comparison, CoreError> {
    compare_with_region(control, treatment, options, None)
}

/// Compare related runs as in [`compare`], optionally measuring the same
/// disk on both sides at every requested boundary. Regional measurements
/// use the removal brush's periodic organism and cell-centre geometry.
///
/// # Errors
/// The errors of [`compare`], or the engine's refusal of an invalid disk.
pub fn compare_with_region(
    control: &Path,
    treatment: &Path,
    options: &CompareOptions,
    region: Option<Disk>,
) -> Result<Comparison, CoreError> {
    let count = sample_count(*options)?;
    let config = read_config(control)?;
    let treatment_config = read_config(treatment)?;
    let revision = config.config_hash();
    let treatment_revision = treatment_config.config_hash();
    let parameter_changes = branch_config_changes(&config, &treatment_config)?;
    let (control_session, lineage) = run_identity(control, revision)?;
    let (treatment_session, treatment_lineage) = run_identity(treatment, treatment_revision)?;
    let fork = common_fork(
        control,
        treatment,
        [revision, treatment_revision],
        control_session,
        treatment_session,
        &lineage,
        &treatment_lineage,
    )?;
    let earliest = lineage
        .last()
        .into_iter()
        .chain(treatment_lineage.last())
        .map(|fork| fork.tick.get())
        .max()
        .unwrap_or(fork.tick.get());
    if options.at < earliest {
        return Err(refused(format!(
            "tick {} precedes a selected session's fork at tick {earliest}",
            options.at,
        )));
    }
    let left = collect(
        control,
        *options,
        count,
        revision,
        control_session,
        &lineage,
        region,
    )?;
    let right = collect(
        treatment,
        *options,
        count,
        treatment_revision,
        treatment_session,
        &treatment_lineage,
        region,
    )?;
    let until = options.until.unwrap_or(options.at);
    let mut tick = options.at;
    let mut samples = Vec::new();
    reserve(&mut samples, count)?;
    for (control, treatment) in left.states.into_iter().zip(right.states) {
        samples.push(ComparisonSample {
            tick,
            control,
            treatment,
            count_difference: treatment.counts.difference(control.counts),
            energy_difference: treatment.energy.difference(control.energy)?,
        });
        tick += (until - tick).min(options.every.get());
    }
    let region = region
        .map(|disk| RegionComparison::paired(disk, left.regions, right.regions, &samples))
        .transpose()?;
    let timestep = config.report().timestep;
    Ok(Comparison {
        record: "comparison",
        schema: COMPARISON_SCHEMA,
        config_hash: (revision == treatment_revision).then(|| revision.to_hex()),
        parameter_changes,
        model: (config.config().model == treatment_config.config().model)
            .then(|| config.config().model.clone()),
        timestep: [
            u64::from(timestep.numerator()),
            u64::from(timestep.denominator()),
        ],
        fork: ForkRecord {
            parent: fork.parent.get(),
            admitted: fork.admitted,
            tick: fork.tick.get(),
            sha256: fork.checkpoint.to_hex(),
        },
        at: options.at,
        until,
        every: options.every.get(),
        control: left.source,
        treatment: right.source,
        samples,
        region,
    })
}

