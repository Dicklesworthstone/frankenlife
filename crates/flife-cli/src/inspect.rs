//! Inspection of a run directory's committed state (plan §14.6's
//! `inspect`, §15.1's raw state; FL-048's H1 and H4).
//!
//! [`inspect`] restores the newest valid checkpoint, or reconstructs an
//! exact requested tick from a checkpoint and the recorded command history,
//! and reports its committed world as records:
//! - one [`Inspected`] header: the inspected tick, the source checkpoint
//!   when one was restored, the world's digest, its size
//!   and grid, the live count and the energy the field and the organisms
//!   hold;
//! - one [`InspectedOrganism`] per selected live organism (all by default), in identity order: its
//!   identity, genome, lineage, generation, parent and birth tick, its
//!   position, velocity and energy, its topology and parameter count, its
//!   heritable chemistry (affinity direction, the 33 motion-response
//!   coefficients `χ_e, χ_0..χ_31` and the sensing scale) and its held
//!   controller outputs, when it holds any;
//! - with `field`, one [`InspectedField`]: the energy plane, row-major
//!   (`y` outer, `x` inner), each cell's `f32` widened exactly;
//! - with `weights`, one [`InspectedWeights`] per organism named, in the
//!   order named (plan §14.2's on-demand weight dump): its whole controller,
//!   each layer's `weights[out][in]` and `biases[out]` as stored;
//! - with `ancestry`, one [`InspectedAncestry`] per named live organism:
//!   retained descendant counts and ancestor paths, including their trace
//!   start tick. Missing history is refused, never reconstructed from only
//!   the surviving population or reported as zero descendants.
//!
//! Every number is the committed value: nothing is resampled or summarized.
//! The run directory is checked (its configuration and catalog) before its
//! store is opened, and the store is opened as `flife resume` and `flife
//! branch` open it: as its writer, so a run another process holds is
//! refused and a crashed writer's temporary files are cleared. Nothing
//! else is written.

use std::collections::BTreeSet;
use std::path::Path;

use flife_core::ids::OrganismId;
use flife_core::{CoreError, V2Feature};
use flife_engine::v3_world::{V3_CHECKPOINT_MAGIC, V3World};
use flife_engine::v4_world::{V4_CHECKPOINT_MAGIC, V4World};
use flife_engine::v5_world::{V5_FILE_MAGIC, V5World};
use flife_engine::v6_world::{V6_FILE_MAGIC, V6World};
use flife_engine::v7_world::{V7_FILE_MAGIC, V7World};
use flife_engine::{ControllerWeights, Organism, World};
use flife_genome::{CADHERIN_TERMS, Genome};
use flife_store::{ChunkStore, Durability};
use serde::Serialize;

use crate::persist::{STORE_DIR, read_config, recover_at, run_identity, select_checkpoint};
use crate::v2_diagnostics::{self, V2Diagnostics};

/// The inspection records' schema.
pub const INSPECT_SCHEMA: &str = "frankenlife.inspect.v1";

/// Schema for sealed V3–V7 single-file cellular checkpoint inspection records (`INV-09`).
pub const CELLULAR_INSPECT_SCHEMA: &str = "frankenlife.inspect.cellular.v1";
/// Maximum selected ancestry queries in one inspection. Each path has at
/// most [`flife_engine::ancestry::ANCESTRY_PATH`] ancestors.
pub const MAX_ANCESTRY_QUERIES: usize = 256;

/// What to inspect.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct InspectOptions {
    /// The exact tick to reconstruct using recorded commands and
    /// cancellations; the newest checkpoint that restores if `None`.
    pub at: Option<u64>,
    /// Emit rows for these live identities in ascending order, once each.
    /// `None` includes everyone. An empty selection emits only the header
    /// and explicitly requested field, weight, ancestry or diagnostic records.
    pub organisms: Option<Vec<u64>>,
    /// Whether to report the field's energy plane.
    pub field: bool,
    /// The organisms whose whole controller to report, in this order.
    pub weights: Vec<u64>,
    /// Live organisms whose saved descendant counts and ancestor paths to
    /// report, in this order; at most [`MAX_ANCESTRY_QUERIES`].
    pub ancestry: Vec<u64>,
    /// Whether to compute read-only `V2-10` / `V2-17` periodic tissue geometry
    /// and `so2-motor` neural-agency diagnostics directly from the restored
    /// committed world (`INV-09`).
    pub diagnostics: bool,
    /// Optional explicit body diameter `D` override for periodic geometry
    /// diagnostics (defaults to `[contact] diameter` when configured).
    /// Requires `diagnostics = true`.
    pub diameter: Option<f64>,
}

/// The checkpoint an inspection restored.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct InspectedCheckpoint {
    /// Its sequence number in the store.
    pub sequence: u64,
    /// Its committed tick.
    pub tick: u64,
    /// Its container's SHA-256.
    pub sha256: String,
}

/// The world's extent.
#[derive(Debug, Clone, Copy, PartialEq, Serialize)]
pub struct InspectedExtent {
    /// The world's width in world units.
    pub width: f64,
    /// Its height.
    pub height: f64,
    /// The field grid's cells, `[x, y]`.
    pub cells: [u32; 2],
}

/// The inspection's header record.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct Inspected {
    /// `inspect`.
    pub record: &'static str,
    /// [`INSPECT_SCHEMA`].
    pub schema: &'static str,
    /// The run directory, as given.
    pub run_dir: String,
    /// The committed tick being inspected, including replayed ticks.
    pub tick: u64,
    /// The checkpoint restored before replay; none when reconstruction
    /// starts from the run's founding world.
    pub checkpoint: Option<InspectedCheckpoint>,
    /// The committed world's digest.
    pub digest: String,
    /// The model it runs.
    pub model: String,
    /// Enabled scientific `field-ecology-v2` feature slugs, sorted; omitted
    /// for `field-ecology-v1*` runs.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub v2_features: Option<Vec<&'static str>>,
    /// Whether this run satisfies `INV-08` (purely field-mediated interaction).
    pub inv08_pure_field: bool,
    /// The world's extent and grid.
    pub world: InspectedExtent,
    /// Live organisms.
    pub live: usize,
    /// Energy the field holds.
    pub field_energy: f64,
    /// Complete nutrient and optional trail holdings at the inspected tick.
    pub field_carriers: crate::metrics::CarrierHoldings,
    /// Energy the organisms hold.
    pub organism_energy: f64,
    /// When the saved ancestry trace began, absent for an untraced world.
    /// Counts before this tick cannot be inferred from surviving organisms.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub ancestry_since: Option<u64>,
    /// Local holdings when the caller requested a measurement disk.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub region: Option<InspectedRegion>,
}

/// One local measurement in the committed world named by the inspection header.
#[derive(Debug, Clone, Copy, PartialEq, Serialize)]
pub struct InspectedRegion {
    /// Centre of the periodic disk, in world units.
    pub center: [f64; 2],
    /// Radius of the disk, in world units.
    pub radius: f64,
    /// Local counts and energy, in the same units as branch comparison.
    #[serde(flatten)]
    pub holdings: crate::compare::RegionObservation<u64>,
}

/// Retained genealogy for one selected live organism, at the inspected
/// committed tick. Counts are complete over the declared trace interval;
/// ancestor paths retain live ancestors and dead branching points.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct InspectedAncestry {
    /// `ancestry`.
    pub record: &'static str,
    /// The organism's stable identity.
    pub id: u64,
    /// The committed tick these counts describe.
    pub tick: u64,
    /// The committed tick tracing began. Only births after it are counted.
    pub since: u64,
    /// Children born after `since`.
    pub children_born: u64,
    /// Children still living, including children alive at `since`.
    pub children_living: u64,
    /// Descendants born after `since`.
    pub born: u64,
    /// Living descendants reachable through the retained trace.
    pub living: u64,
    /// Nearest retained ancestors first, bounded by `ANCESTRY_PATH`.
    pub path: Vec<InspectedAncestor>,
    /// Retained ancestors beyond the reported path.
    pub beyond: u64,
}

/// One retained ancestor, including a dead ancestor where surviving lines
/// meet. Dead ancestors with only one surviving line may be pruned.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct InspectedAncestor {
    /// The ancestor's stable organism identity.
    pub organism: u64,
    /// Its generation.
    pub generation: u64,
    /// Its first committed tick.
    pub birth_tick: u64,
    /// Whether the ancestor lives at the inspected tick.
    pub alive: bool,
    /// Its descendants born since tracing began.
    pub born: u64,
    /// Its living descendants.
    pub living: u64,
}

/// One live organism as stored.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct InspectedOrganism {
    /// `organism`.
    pub record: &'static str,
    /// Its stable identity.
    pub id: u64,
    /// Its genome's identity.
    pub genome: u64,
    /// Its founder lineage.
    pub lineage: u64,
    /// Its generation.
    pub generation: u64,
    /// Its parent; none for a founder.
    pub parent: Option<u64>,
    /// The first committed tick it exists in.
    pub birth_tick: u64,
    /// Its wrapped position.
    pub position: [f64; 2],
    /// Its velocity.
    pub velocity: [f64; 2],
    /// Its energy.
    pub energy: f64,
    /// Its topology's index in the catalog.
    pub topology: usize,
    /// Its controller's parameter count.
    pub parameters: usize,
    /// Its genetic affinity direction.
    pub affinity: Vec<f64>,
    /// Its motion-response coefficients: `χ_e` (energy) then `χ_0..χ_31`
    /// (the moment channels), in world-length² per second².
    pub motion_response: Vec<f64>,
    /// Its sensing scale in world units.
    pub sensing_scale: f64,
    /// The raw controller outputs it holds, as stored (36 `f32`s, widened
    /// exactly), and the tick they were evaluated at; none for a newborn
    /// that has not been evaluated yet.
    pub held: Option<InspectedHeld>,
    /// Secretory readiness `r_i ∈ [0, 1]` when `V2-04` `excitable-relay` is
    /// enabled; omitted on `field-ecology-v1*` and whenever `excitable-relay`
    /// is disabled.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub secretory_readiness: Option<f64>,
    /// Apical-basal unit polarity vector `p_i ∈ S^1` when `V2-08`
    /// `pcp-polarity` is enabled; omitted when disabled.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub polarity: Option<[f64; 2]>,
    /// Heritable lateral-belt polarity strength `α_pol ∈ [0, 1]` when `V2-08`
    /// `pcp-polarity` is enabled; omitted when disabled.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub polarity_strength: Option<f64>,
    /// Heritable spontaneous apical wedge curvature `β ∈ [-β_max, β_max]`
    /// when `V2-08` `pcp-polarity` is enabled; omitted when disabled.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub wedge_curvature: Option<f64>,
    /// Bounded epigenetic recurrent state `h ∈ [-1, 1]^S` (including unevaluated
    /// newborns carrying inherited state) when `V2-12` `epigenetic-recurrence`
    /// is enabled; omitted when disabled.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub epigenetic_state: Option<Vec<f64>>,
    /// Effective metabolic affinity `a_eff(h_0)` when `V2-12`
    /// `epigenetic-recurrence` with `affinity_rotation_enabled` is active;
    /// omitted when disabled.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub effective_affinity: Option<Vec<f64>>,
    /// Persisted kin-weighted mean neighbor `h̄_0 ∈ [-1, 1]` when `V2-12`
    /// `notch-delta` is enabled; omitted when disabled.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub last_neighbor_h0: Option<f64>,
    /// Decoupled 4-D unit cadherin adhesion tag `c_i ∈ S^3` when `V2-13`
    /// `cadherin-4d` is enabled; omitted when disabled.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub cadherin_tag: Option<[f64; CADHERIN_TERMS]>,
    /// Heritable cadherin cohesiveness scalar `s_i ∈ [0, 1]` when `V2-13`
    /// `cadherin-4d` is enabled; omitted when disabled.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub cohesiveness: Option<f64>,
}

/// An organism's held controller outputs.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct InspectedHeld {
    /// The tick they were evaluated at.
    pub evaluated_at: u64,
    /// The raw outputs, in the action layout (`flife_neural::actions`).
    pub outputs: Vec<f64>,
    /// The bounded recurrent state carried into the next evaluation, as
    /// stored (`f32` widened exactly), for recurrent controller families
    /// (FL-054); omitted for stateless controllers.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub recurrent_state: Option<Vec<f64>>,
}

/// The field's energy plane (plus optional `field-ecology-v2` trail energy and
/// vascular conductance planes when enabled).
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct InspectedField {
    /// `field`.
    pub record: &'static str,
    /// The grid's cells, `[x, y]`.
    pub cells: [u32; 2],
    /// Each cell's Carrier-0 energy, row-major: cell `(x, y)` at `y · cells_x + x`.
    pub energy: Vec<f64>,
    /// Each cell's Carrier-1 trail energy (`e_1`), row-major, when `V2-15`
    /// (`dual-carrier-trails`) is enabled; omitted on single-carrier runs.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub trail_energy: Option<Vec<f64>>,
    /// Each cell's mean incident vascular edge conductance `g_e`, row-major,
    /// when `V2-14` (`vascular-field`) is enabled; omitted when disabled.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub vascular_conductance: Option<Vec<f64>>,
}

/// One organism's whole controller (plan §14.2's on-demand weight dump):
/// its own genome's parameters as stored, by layer.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct InspectedWeights {
    /// `weights`.
    pub record: &'static str,
    /// Its stable identity.
    pub id: u64,
    /// Its genome's identity.
    pub genome: u64,
    /// Its topology's index in the catalog.
    pub topology: usize,
    /// Its controller's parameter count.
    pub parameters: usize,
    /// The weight dtype its genome stores (`f32` or `f16`); each value
    /// below is one of that dtype's, written as the F32 it widens to
    /// exactly.
    pub dtype: &'static str,
    /// Its layers in evaluation order: the 104 sensor inputs feed the
    /// first, `tanh` follows each hidden layer, and the last gives the 36
    /// raw outputs linearly.
    pub layers: Vec<InspectedLayer>,
}

/// One dense layer, `z = bias + weights · x`, each `f32` as stored.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct InspectedLayer {
    /// Its fan-in.
    pub inputs: usize,
    /// Its fan-out.
    pub outputs: usize,
    /// `weights[out][in]`: one row of `inputs` per output.
    pub weights: Vec<Vec<f32>>,
    /// `biases[out]`.
    pub biases: Vec<f32>,
}

/// Read-only `V2-10` / `V2-17` tissue geometry and `so2-motor` neural-agency
/// diagnostics computed directly from the restored committed world (`INV-09`).
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct InspectedDiagnostics {
    /// `diagnostics`.
    pub record: &'static str,
    /// Periodic tissue geometry and `so2-motor` neural-agency diagnostics.
    #[serde(flatten)]
    pub diagnostics: V2Diagnostics,
}

/// An inspection: the header, the organisms, the field, the controllers, and
/// the diagnostics asked for.
#[derive(Debug, Clone, PartialEq)]
pub struct Inspection {
    /// The header.
    pub inspected: Inspected,
    /// The selected live organisms, in identity order.
    pub organisms: Vec<InspectedOrganism>,
    /// The field's energy plane, with [`InspectOptions::field`].
    pub field: Option<InspectedField>,
    /// The controllers [`InspectOptions::weights`] names, in its order.
    pub weights: Vec<InspectedWeights>,
    /// The saved histories [`InspectOptions::ancestry`] names, in its order.
    pub ancestry: Vec<InspectedAncestry>,
    /// Read-only `V2-10` / `V2-17` diagnostics, with [`InspectOptions::diagnostics`].
    pub diagnostics: Option<InspectedDiagnostics>,
}

fn conflict(detail: String) -> CoreError {
    CoreError::StateConflict {
        operation: "inspect run",
        detail,
    }
}

/// Inspect the run in `run_dir` at the exact tick `options` names, or its
/// newest restorable checkpoint when no tick is requested.
///
/// # Errors
/// As [`read_config`] and the catalog for a directory that holds no run;
/// [`CoreError::NumericalInvalid`] when `options.diameter` is given without
/// `options.diagnostics` or is nonfinite/non-positive;
/// [`CoreError::StateConflict`] when no checkpoint restores and no founding
/// reconstruction is available, another process holds the run, or an
/// organism whose weights are asked for is not in the inspected world;
/// [`recover_at`]'s replay and memory admission errors; the store's errors.
pub fn inspect(run_dir: &Path, options: InspectOptions) -> Result<Inspection, CoreError> {
    inspect_with_region(run_dir, options, None)
}

/// Inspect a saved world and optionally measure a periodic disk at that boundary.
/// The header includes the measurement even when organism rows are suppressed.
///
/// # Errors
/// The recovery and selection errors of [`inspect`], plus memory admission
/// and geometry errors for the requested disk.
pub fn inspect_with_region(
    run_dir: &Path,
    mut options: InspectOptions,
    region: Option<crate::discovery::Disk>,
) -> Result<Inspection, CoreError> {
    if let Some(ids) = &mut options.organisms {
        ids.sort_unstable();
        ids.dedup();
    }
    if options.ancestry.len() > MAX_ANCESTRY_QUERIES {
        return Err(conflict(format!(
            "at most {MAX_ANCESTRY_QUERIES} ancestry queries can be inspected at once"
        )));
    }
    if let Some(diameter) = options.diameter {
        if !options.diagnostics {
            return Err(CoreError::NumericalInvalid {
                quantity: "inspect diameter",
                detail: "body diameter override requires diagnostics = true".to_owned(),
            });
        }
        if !diameter.is_finite() || diameter <= 0.0 {
            return Err(CoreError::NumericalInvalid {
                quantity: "body diameter",
                detail: format!("diameter {diameter} must be finite and positive"),
            });
        }
    }
    if let Some(at) = options.at {
        let historical = recover_at(run_dir, at)?;
        let checkpoint = match (historical.from, historical.from_sha256) {
            (Some(from), Some(sha256)) => Some(InspectedCheckpoint {
                sequence: from.sequence,
                tick: from.tick,
                sha256: sha256.to_hex(),
            }),
            (None, None) => None,
            _ => {
                return Err(conflict(
                    "historical checkpoint identity is incomplete".to_owned(),
                ));
            }
        };
        return of(run_dir, checkpoint, &historical.world, &options, region);
    }
    let config = read_config(run_dir)?;
    let revision = config.config_hash();
    let (session, _) = run_identity(run_dir, revision)?;
    let store = ChunkStore::open(run_dir.join(STORE_DIR), Durability::ProcessCrash)?;
    let recovered = select_checkpoint(&store, None, revision, session)?;
    let Some((sequence, (restored, sha256))) = recovered.latest else {
        return Err(conflict(format!(
            "{} holds no checkpoint that restores",
            run_dir.display()
        )));
    };
    drop(restored.book);
    let world = restored.world;
    // FL-043: admit the restored world against `[execution] maximum_total_bytes`.
    world.admit_memory(false, 0, 0)?;
    let checkpoint = InspectedCheckpoint {
        sequence,
        tick: world.tick().get(),
        sha256: sha256.to_hex(),
    };
    of(run_dir, Some(checkpoint), &world, &options, region)
}

/// `id`'s whole controller in committed `world`.
fn weights(world: &World, id: u64) -> Result<InspectedWeights, CoreError> {
    let dump = world
        .organism_weights(OrganismId::new(id))?
        .ok_or_else(|| {
            conflict(format!(
                "organism {id} is not in the committed world at tick {}",
                world.tick().get()
            ))
        })?;
    InspectedWeights::of(&dump)
}

impl InspectedWeights {
    /// The record of `dump`, its parameters laid out by layer: what
    /// `flife inspect --weights` writes, and the Studio's weight dump
    /// (FL-021) too.
    ///
    /// # Errors
    /// [`CoreError::StateConflict`] when a layer's shape does not lay out
    /// the parameters, which a dump from [`World::organism_weights`] never
    /// has.
    pub fn of(dump: &ControllerWeights) -> Result<Self, CoreError> {
        let id = dump.organism.get();
        let mut layers = Vec::with_capacity(dump.layers.len());
        for (index, shape) in dump.layers.iter().enumerate() {
            let missing = || CoreError::StateConflict {
                operation: "dump organism weights",
                detail: format!("organism {id}'s layer {index} is not in its parameters"),
            };
            let (weights, biases) = dump.layer(index).ok_or_else(missing)?;
            if shape.inputs == 0
                || shape.outputs.checked_mul(shape.inputs) != Some(weights.len())
                || biases.len() != shape.outputs
            {
                return Err(missing());
            }
            layers.push(InspectedLayer {
                inputs: shape.inputs,
                outputs: shape.outputs,
                weights: weights
                    .chunks_exact(shape.inputs)
                    .map(<[f32]>::to_vec)
                    .collect(),
                biases: biases.to_vec(),
            });
        }
        Ok(Self {
            record: "weights",
            id,
            genome: dump.genome.get(),
            topology: dump.topology,
            parameters: dump.parameters.len(),
            dtype: dump.dtype.name(),
            layers,
        })
    }
}

/// The records of committed `world`, restored or replayed from `checkpoint`.
fn of(
    run_dir: &Path,
    checkpoint: Option<InspectedCheckpoint>,
    world: &World,
    options: &InspectOptions,
    disk: Option<crate::discovery::Disk>,
) -> Result<Inspection, CoreError> {
    let region = if let Some(disk) = disk {
        let scratch =
            flife_core::memory::bytes_for::<flife_core::ids::LineageId>(world.population().len());
        world.admit_memory(false, 0, scratch)?;
        let reading = world.measure_region(disk.center, disk.radius)?;
        Some(InspectedRegion {
            center: disk.center,
            radius: disk.radius,
            holdings: crate::compare::RegionObservation::measured(reading)?,
        })
    } else {
        None
    };
    let ancestry_since = world.ancestry_held().map(|held| held.since.get());
    if !options.ancestry.is_empty() && ancestry_since.is_none() {
        return Err(CoreError::MissingCapability {
            capability: "this world has no retained ancestry; begin the run with \
                --trace-ancestry, or enable it on resume/step to trace from that checkpoint"
                .to_owned(),
        });
    }
    let ancestry = options
        .ancestry
        .iter()
        .map(|&id| {
            let descendants = world.descendants(OrganismId::new(id)).ok_or_else(|| {
                conflict(format!(
                    "organism {id} is not in the retained live ancestry at tick {}",
                    world.tick().get()
                ))
            })?;
            Ok(InspectedAncestry {
                record: "ancestry",
                id,
                tick: world.tick().get(),
                since: descendants.since.get(),
                children_born: descendants.children_born,
                children_living: descendants.children_living,
                born: descendants.born,
                living: descendants.living,
                path: descendants
                    .path
                    .iter()
                    .map(|ancestor| InspectedAncestor {
                        organism: ancestor.organism.get(),
                        generation: u64::from(ancestor.generation.get()),
                        birth_tick: ancestor.birth_tick.get(),
                        alive: ancestor.alive,
                        born: ancestor.born,
                        living: ancestor.living,
                    })
                    .collect(),
                beyond: descendants.beyond,
            })
        })
        .collect::<Result<Vec<_>, CoreError>>()?;
    let excitable_active = world
        .config()
        .config()
        .v2
        .as_ref()
        .is_some_and(|v2| v2.is_enabled(V2Feature::ExcitableRelay));
    let polarity_active = world
        .config()
        .config()
        .v2
        .as_ref()
        .is_some_and(|v2| v2.is_enabled(V2Feature::PcpPolarity));
    let cadherin_active = world
        .config()
        .config()
        .v2
        .as_ref()
        .is_some_and(|v2| v2.is_enabled(V2Feature::Cadherin4d));
    let differentiation = world.v2_rules().differentiation();
    let affinity_rotation_active = world.v2_rules().affinity_rotation_enabled();
    let notch_delta_active = world.v2_rules().notch_delta().is_some();
    let population = world.population();
    let record = |organism: Organism, genome: Option<&Genome>| -> Result<_, CoreError> {
        let genome = genome.ok_or_else(|| conflict(format!("{} has no genome", organism.id)))?;
        let epigenetic_state = differentiation.map(|diff| {
            let state = organism.held.recurrent_state();
            if state.is_empty() {
                vec![0.0_f64; diff.state_width]
            } else {
                state.iter().map(|&value| f64::from(value)).collect()
            }
        });
        let effective_affinity = if affinity_rotation_active {
            world
                .effective_affinity(organism.id)?
                .map(|direction| direction.to_vec())
        } else {
            None
        };
        Ok(InspectedOrganism {
            record: "organism",
            id: organism.id.get(),
            genome: organism.genome.get(),
            lineage: organism.lineage.get(),
            generation: u64::from(organism.generation.get()),
            parent: organism.parent.map(|parent| parent.get()),
            birth_tick: organism.birth_tick.get(),
            position: organism.position,
            velocity: organism.velocity,
            energy: organism.energy,
            topology: genome.topology().index(),
            parameters: genome.parameters().len(),
            affinity: genome.traits().affinity().to_vec(),
            motion_response: genome.traits().motion_response().to_vec(),
            sensing_scale: genome.traits().sensing_scale(),
            held: organism
                .held
                .outputs()
                .zip(organism.held.evaluated_at())
                .map(|(outputs, tick)| {
                    let state = organism.held.recurrent_state();
                    InspectedHeld {
                        evaluated_at: tick.get(),
                        outputs: outputs.iter().map(|&value| f64::from(value)).collect(),
                        recurrent_state: (!state.is_empty())
                            .then(|| state.iter().map(|&value| f64::from(value)).collect()),
                    }
                }),
            secretory_readiness: excitable_active.then(|| f64::from(organism.secretory_readiness)),
            polarity: polarity_active.then_some(organism.polarity),
            polarity_strength: polarity_active
                .then(|| genome.traits().polarity_strength())
                .flatten(),
            wedge_curvature: polarity_active
                .then(|| genome.traits().wedge_curvature())
                .flatten(),
            epigenetic_state,
            effective_affinity,
            last_neighbor_h0: notch_delta_active.then(|| f64::from(organism.last_neighbor_h0)),
            cadherin_tag: cadherin_active
                .then(|| genome.traits().cadherin().copied())
                .flatten(),
            cohesiveness: cadherin_active
                .then(|| genome.traits().cohesiveness())
                .flatten(),
        })
    };
    let organisms = match &options.organisms {
        Some(ids) => ids
            .iter()
            .map(|&id| {
                let organism_id = OrganismId::new(id);
                let organism = population.get(organism_id).ok_or_else(|| {
                    conflict(format!(
                        "organism {id} is not in the committed world at tick {}",
                        world.tick().get()
                    ))
                })?;
                record(organism, population.genome(organism_id))
            })
            .collect::<Result<_, _>>()?,
        None => population
            .iter_with_genomes()
            .map(|(organism, genome)| record(organism, genome))
            .collect::<Result<_, _>>()?,
    };
    let state = world.field();
    let grid = state.grid();
    let cells = [grid.cells_x(), grid.cells_y()];
    let carrier_energy = state.carrier_energy();
    let inspected = Inspected {
        record: "inspect",
        schema: INSPECT_SCHEMA,
        run_dir: run_dir.display().to_string(),
        tick: world.tick().get(),
        checkpoint,
        digest: world.digest().to_hex(),
        model: world.config().config().model.clone(),
        v2_features: world.config().enabled_v2_features(),
        inv08_pure_field: world.config().inv08_pure_field(),
        world: InspectedExtent {
            width: grid.world_width(),
            height: grid.world_height(),
            cells,
        },
        live: population.len(),
        field_energy: carrier_energy.total(),
        field_carriers: carrier_energy.into(),
        organism_energy: population.energy_sum_ordered_f64(),
        ancestry_since,
        region,
    };
    let field = options.field.then(|| {
        let trail_energy = state
            .trail_energy()
            .map(|plane| plane.iter().map(|&cell| f64::from(cell)).collect());
        let vascular_conductance = state.vascular_edges().map(|(gx, gy)| {
            let nx = grid.cells_x() as usize;
            let ny = grid.cells_y() as usize;
            let mut out = Vec::with_capacity(nx.saturating_mul(ny));
            for y in 0..ny {
                let south_y = if y == 0 { ny - 1 } else { y - 1 };
                for x in 0..nx {
                    let west_x = if x == 0 { nx - 1 } else { x - 1 };
                    let c = y * nx + x;
                    let west = y * nx + west_x;
                    let south = south_y * nx + x;
                    let mean = 0.25
                        * (f64::from(gx[c])
                            + f64::from(gx[west])
                            + f64::from(gy[c])
                            + f64::from(gy[south]));
                    out.push(mean);
                }
            }
            out
        });
        InspectedField {
            record: "field",
            cells,
            energy: state.energy().iter().map(|&cell| f64::from(cell)).collect(),
            trail_energy,
            vascular_conductance,
        }
    });
    let weights = options
        .weights
        .iter()
        .map(|&id| weights(world, id))
        .collect::<Result<_, _>>()?;
    let diagnostics = if options.diagnostics {
        let geometry = match options.diameter {
            Some(diameter) => Some(v2_diagnostics::geometry_of_world_with_diameter(
                world, diameter,
            )?),
            None => v2_diagnostics::geometry_of_world(world)?,
        };
        let motor_agency = v2_diagnostics::motor_agency_of_world(world)?;
        Some(InspectedDiagnostics {
            record: "diagnostics",
            diagnostics: V2Diagnostics {
                geometry,
                motor_agency,
            },
        })
    } else {
        None
    };
    Ok(Inspection {
        inspected,
        organisms,
        field,
        weights,
        ancestry,
        diagnostics,
    })
}

/// Top-organism summary row emitted by [`inspect_cellular_checkpoint`].
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct CellularInspectedOrganism {
    /// Stable monotonic organism identity (`INV-07`).
    pub id: u64,
    /// Root founder lineage identity.
    pub lineage: u64,
    /// Mitotic generation count.
    pub generation: u32,
    /// Continuous world coordinates `[x, y]`.
    pub position: [f64; 2],
    /// Stored internal energy.
    pub energy: f64,
}

/// On-demand single-organism genome & F16 controller weight dump from a sealed V3–V7 checkpoint (`INV-09`).
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct CellularInspectedWeights {
    /// Record discriminator (`"weights"`).
    pub record: &'static str,
    /// Stable monotonic organism identity.
    pub id: u64,
    /// Root founder lineage identity.
    pub lineage: u64,
    /// Mitotic generation count.
    pub generation: u32,
    /// Number of stored F16 controller parameters.
    pub parameter_count: usize,
    /// Heritable genome traits (e.g. V7 `[gene_id, interact_k]`, V4–V6 `base_chem`, V3 `affinity`).
    pub genome_traits: Vec<f32>,
    /// Exact IEEE binary16 parameter bits.
    pub weights_f16_bits: Vec<u16>,
}

/// Complete read-only inspection output for a sealed V3–V7 checkpoint file (`INV-09`).
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct CellularCheckpointInspection {
    /// Schema name (`CELLULAR_INSPECT_SCHEMA`).
    pub schema: &'static str,
    /// Record discriminator (`"inspected"`).
    pub record: &'static str,
    /// Model identifier from the checkpoint's validated configuration.
    pub model: String,
    /// Sealed checkpoint container format (`"v10-flv7"`, `"v8-flv6"`, `"v7-flv5"`, `"v6-v4"`, `"v4-v3"`).
    pub checkpoint_format: &'static str,
    /// Committed simulation tick.
    pub tick: u64,
    /// World extent `[width, height]`.
    pub world: [f64; 2],
    /// Grid dimensions `[gx, gy]`.
    pub grid: [u32; 2],
    /// Live organism count.
    pub population: usize,
    /// Distinct living lineages.
    pub distinct_lineages: usize,
    /// Maximum mitotic generation among live organisms.
    pub max_generation: u32,
    /// Exact sum of internal energy across all live organisms.
    pub organism_energy: f64,
    /// Exact sum of energy across the field energy plane(s).
    pub field_energy: f64,
    /// Committed world state SHA-256 digest.
    pub digest: String,
    /// Up to 16 highest-energy live organisms (tie-broken by smallest `id`).
    pub top_organisms: Vec<CellularInspectedOrganism>,
    /// Requested organism weight dumps (`--weights <ID>`).
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub weights: Vec<CellularInspectedWeights>,
}

struct CellularOrgSummary {
    distinct_lineages: usize,
    max_generation: u32,
    organism_energy: f64,
    top_organisms: Vec<CellularInspectedOrganism>,
    weights: Vec<CellularInspectedWeights>,
}

fn summarize_cellular_orgs<T>(
    orgs: &[T],
    requested_weights: &[u64],
    mut extract: impl FnMut(&T) -> (u64, u64, u32, [f64; 2], f64),
    mut extract_weights: impl FnMut(&T) -> (Vec<f32>, Vec<u16>),
) -> Result<CellularOrgSummary, CoreError> {
    let mut lineages = BTreeSet::new();
    let mut max_gen = 0_u32;
    let mut org_energy = 0.0_f64;
    let mut rows = Vec::with_capacity(orgs.len());
    for o in orgs {
        let (id, lineage, generation, position, energy) = extract(o);
        lineages.insert(lineage);
        max_gen = max_gen.max(generation);
        org_energy += energy;
        rows.push(CellularInspectedOrganism {
            id,
            lineage,
            generation,
            position,
            energy,
        });
    }
    rows.sort_by(|a, b| {
        match (a.energy.is_finite(), b.energy.is_finite()) {
            (true, false) => std::cmp::Ordering::Less,
            (false, true) => std::cmp::Ordering::Greater,
            _ => b.energy.total_cmp(&a.energy),
        }
        .then_with(|| a.id.cmp(&b.id))
    });
    rows.truncate(16);

    let mut weight_dumps = Vec::with_capacity(requested_weights.len());
    for &wanted_id in requested_weights {
        let mut found = None;
        for o in orgs {
            let (id, lineage, generation, _, _) = extract(o);
            if id == wanted_id {
                let (genome_traits, bits) = extract_weights(o);
                found = Some(CellularInspectedWeights {
                    record: "weights",
                    id,
                    lineage,
                    generation,
                    parameter_count: bits.len(),
                    genome_traits,
                    weights_f16_bits: bits,
                });
                break;
            }
        }
        match found {
            Some(dump) => weight_dumps.push(dump),
            None => {
                return Err(CoreError::StateConflict {
                    operation: "inspect cellular checkpoint weights",
                    detail: format!("organism id {wanted_id} is not alive in this checkpoint"),
                });
            }
        }
    }
    Ok(CellularOrgSummary {
        distinct_lineages: lineages.len(),
        max_generation: max_gen,
        organism_energy: org_energy,
        top_organisms: rows,
        weights: weight_dumps,
    })
}

/// Inspect a sealed single-file V3–V7 checkpoint (`FLV7FILE`, `FLV6FILE`, `FLV5FILE`, `FLV4CK06`,
/// `FLV3CK04`) when `path` is a regular file matching one of those formats (`INV-09`).
///
/// Returns `Ok(None)` for directories or files without a V3–V7 checkpoint magic so standard
/// V1/V2 run-directory [`inspect`] runs unchanged.
///
/// # Errors
/// Returns [`CoreError`] on unsupported inspection flags, corrupted checkpoint data, IO failure,
/// or an unknown organism ID in `options.weights`.
pub fn inspect_cellular_checkpoint(
    path: &Path,
    options: &InspectOptions,
) -> Result<Option<CellularCheckpointInspection>, CoreError> {
    if !path.is_file() {
        return Ok(None);
    }
    let mut magic = [0_u8; 8];
    {
        use std::io::Read as _;
        let mut f = std::fs::File::open(path).map_err(|e| CoreError::StorageFailed {
            operation: "open checkpoint",
            path: path.display().to_string(),
            reason: e.to_string(),
        })?;
        let mut n = 0;
        while n < magic.len() {
            let got = f
                .read(&mut magic[n..])
                .map_err(|e| CoreError::StorageFailed {
                    operation: "read checkpoint header",
                    path: path.display().to_string(),
                    reason: e.to_string(),
                })?;
            if got == 0 {
                return Ok(None);
            }
            n += got;
        }
    }
    let format = if magic == V7_FILE_MAGIC {
        "v10-flv7"
    } else if magic == V6_FILE_MAGIC {
        "v8-flv6"
    } else if magic == V5_FILE_MAGIC {
        "v7-flv5"
    } else if magic == V4_CHECKPOINT_MAGIC {
        "v6-v4"
    } else if magic == V3_CHECKPOINT_MAGIC {
        "v4-v3"
    } else {
        return Ok(None);
    };

    if options.at.is_some()
        || options.field
        || options.diagnostics
        || options.diameter.is_some()
        || !options.ancestry.is_empty()
    {
        return Err(CoreError::StateConflict {
            operation: "inspect cellular checkpoint",
            detail: "single-file V3–V7 checkpoints hold one committed tick and support summary + `--weights <ID>` only (`--at`, `--field`, `--ancestry`, `--diagnostics`, and `--diameter` apply to V1/V2 run directories)"
                .to_owned(),
        });
    }

    let read_full = || {
        std::fs::read(path).map_err(|e| CoreError::StorageFailed {
            operation: "read checkpoint",
            path: path.display().to_string(),
            reason: e.to_string(),
        })
    };

    let req_ids: &[u64] = &options.weights;
    match format {
        "v10-flv7" => {
            let world = V7World::load_checkpoint_file(path)?;
            let cfg = world.validated().config();
            let field_energy = world.field.total_energy();
            let summary = summarize_cellular_orgs(
                world.organisms(),
                req_ids,
                |o| (o.id.get(), o.lineage.get(), o.generation, o.pos, o.energy),
                |o| {
                    let mut traits = Vec::with_capacity(20);
                    traits.extend_from_slice(&o.genome.gene_id);
                    traits.extend_from_slice(&o.genome.interact_k);
                    (traits, o.genome.weights_f16.clone())
                },
            )?;
            Ok(Some(CellularCheckpointInspection {
                schema: CELLULAR_INSPECT_SCHEMA,
                record: "inspected",
                model: cfg.model.clone(),
                checkpoint_format: format,
                tick: world.tick().get(),
                world: [cfg.world.width, cfg.world.height],
                grid: [cfg.world.grid_width, cfg.world.grid_height],
                population: world.organisms().len(),
                distinct_lineages: summary.distinct_lineages,
                max_generation: summary.max_generation,
                organism_energy: summary.organism_energy,
                field_energy,
                digest: world.state_digest().to_string(),
                top_organisms: summary.top_organisms,
                weights: summary.weights,
            }))
        }
        "v8-flv6" => {
            let raw = read_full()?;
            let world = V6World::decode_checkpoint_v8(&raw)?;
            let cfg = world.validated().config();
            let field_energy = world.field.total_conserved_energy();
            let summary = summarize_cellular_orgs(
                world.organisms(),
                req_ids,
                |o| (o.id.get(), o.lineage.get(), o.generation, o.pos, o.energy),
                |o| (o.genome.base_chem.to_vec(), o.genome.weights_f16.clone()),
            )?;
            Ok(Some(CellularCheckpointInspection {
                schema: CELLULAR_INSPECT_SCHEMA,
                record: "inspected",
                model: cfg.model.clone(),
                checkpoint_format: format,
                tick: world.tick().get(),
                world: [cfg.world.width, cfg.world.height],
                grid: [cfg.world.grid_width, cfg.world.grid_height],
                population: world.organisms().len(),
                distinct_lineages: summary.distinct_lineages,
                max_generation: summary.max_generation,
                organism_energy: summary.organism_energy,
                field_energy,
                digest: world.state_digest().to_string(),
                top_organisms: summary.top_organisms,
                weights: summary.weights,
            }))
        }
        "v7-flv5" => {
            let raw = read_full()?;
            let world = V5World::decode_checkpoint_v7(&raw)?;
            let cfg = world.validated().config();
            let field_energy = world.field().total_energy();
            let summary = summarize_cellular_orgs(
                world.organisms(),
                req_ids,
                |o| {
                    (
                        o.id.get(),
                        o.lineage.get(),
                        o.generation,
                        o.position,
                        o.energy,
                    )
                },
                |o| (o.genome.base_chem.to_vec(), o.genome.weights_f16.clone()),
            )?;
            Ok(Some(CellularCheckpointInspection {
                schema: CELLULAR_INSPECT_SCHEMA,
                record: "inspected",
                model: cfg.model.clone(),
                checkpoint_format: format,
                tick: world.tick().get(),
                world: [cfg.world.width, cfg.world.height],
                grid: [cfg.world.grid_width, cfg.world.grid_height],
                population: world.organisms().len(),
                distinct_lineages: summary.distinct_lineages,
                max_generation: summary.max_generation,
                organism_energy: summary.organism_energy,
                field_energy,
                digest: world.state_digest().to_string(),
                top_organisms: summary.top_organisms,
                weights: summary.weights,
            }))
        }
        "v6-v4" => {
            let raw = read_full()?;
            let world = V4World::decode_checkpoint_v6(&raw)?;
            let cfg = world.config().config();
            let field_energy: f64 = world.field().energy().iter().map(|&v| f64::from(v)).sum();
            let summary = summarize_cellular_orgs(
                world.organisms(),
                req_ids,
                |o| (o.id.get(), o.lineage.get(), 0, o.position, o.energy),
                |o| (o.genome.base_chem.to_vec(), o.genome.weights_f16.clone()),
            )?;
            Ok(Some(CellularCheckpointInspection {
                schema: CELLULAR_INSPECT_SCHEMA,
                record: "inspected",
                model: cfg.model.clone(),
                checkpoint_format: format,
                tick: world.tick().get(),
                world: [cfg.world.width, cfg.world.height],
                grid: [cfg.world.grid_width, cfg.world.grid_height],
                population: world.organisms().len(),
                distinct_lineages: summary.distinct_lineages,
                max_generation: summary.max_generation,
                organism_energy: summary.organism_energy,
                field_energy,
                digest: world.state_digest().to_string(),
                top_organisms: summary.top_organisms,
                weights: summary.weights,
            }))
        }
        _ => {
            let raw = read_full()?;
            let world = V3World::decode_checkpoint_v4(&raw)?;
            let cfg = world.config().config();
            let field_energy: f64 = world.field().energy().iter().map(|&v| f64::from(v)).sum();
            let summary = summarize_cellular_orgs(
                world.organisms(),
                req_ids,
                |o| {
                    (
                        o.id.get(),
                        o.lineage.get(),
                        o.generation.get(),
                        o.position,
                        o.energy,
                    )
                },
                |o| {
                    (
                        o.genome.affinity.iter().map(|&v| v as f32).collect(),
                        o.genome.weights_f16.iter().map(|w| w.to_bits()).collect(),
                    )
                },
            )?;
            Ok(Some(CellularCheckpointInspection {
                schema: CELLULAR_INSPECT_SCHEMA,
                record: "inspected",
                model: cfg.model.clone(),
                checkpoint_format: format,
                tick: world.tick().get(),
                world: [cfg.world.width, cfg.world.height],
                grid: [cfg.world.grid_width, cfg.world.grid_height],
                population: world.organisms().len(),
                distinct_lineages: summary.distinct_lineages,
                max_generation: summary.max_generation,
                organism_energy: summary.organism_energy,
                field_energy,
                digest: world.state_digest().to_string(),
                top_organisms: summary.top_organisms,
                weights: summary.weights,
            }))
        }
    }
}

#[cfg(test)]
mod cellular_inspect_tests {
    use std::path::PathBuf;

    use flife_core::RunConfig;

    use super::*;

    #[test]
    fn inspect_cellular_checkpoint_roundtrips_all_five_generations_and_weights() {
        let presets_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../presets");
        let unique = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map_or(0, |d| d.as_nanos());
        let base = std::env::temp_dir().join(format!(
            "flife_cli_inspect_cellular_{}_{}",
            std::process::id(),
            unique
        ));
        std::fs::create_dir_all(&base).expect("mkdir");

        let make_tiny = |file: &str, w: f64| {
            let raw = std::fs::read_to_string(presets_dir.join(file)).expect("read preset");
            let mut cfg = RunConfig::from_toml(&raw).expect("parse preset");
            cfg.world.width = w;
            cfg.world.height = w;
            cfg.world.grid_width = 32;
            cfg.world.grid_height = 32;
            cfg.population.initial_count = 12;
            cfg.population.maximum_count = 64;
            flife_core::validate(cfg).expect("valid tiny preset")
        };

        // V7
        let w7 = V7World::new(make_tiny("baffles-ecosystem-v7.toml", 64.0)).expect("v7");
        let id7 = w7.organisms()[0].id.get();
        let p7 = base.join("test.flv7");
        w7.save_checkpoint_file(&p7).expect("save v7");
        let i7 = inspect_cellular_checkpoint(
            &p7,
            &InspectOptions {
                weights: vec![id7],
                ..InspectOptions::default()
            },
        )
        .expect("inspect v7")
        .expect("detected v7");
        assert_eq!(i7.checkpoint_format, "v10-flv7");
        assert_eq!(i7.population, w7.organisms().len());
        assert_eq!(i7.weights.len(), 1);
        assert_eq!(i7.weights[0].id, id7);
        assert_eq!(i7.weights[0].genome_traits.len(), 20);
        assert!(!i7.weights[0].weights_f16_bits.is_empty());

        // Unsupported flag on single-file checkpoint must be refused explicitly.
        assert!(
            inspect_cellular_checkpoint(
                &p7,
                &InspectOptions {
                    field: true,
                    ..InspectOptions::default()
                },
            )
            .is_err()
        );
        // Unknown organism ID in --weights must be refused explicitly.
        assert!(
            inspect_cellular_checkpoint(
                &p7,
                &InspectOptions {
                    weights: vec![u64::MAX],
                    ..InspectOptions::default()
                },
            )
            .is_err()
        );

        // V6
        let w6 = V6World::new(make_tiny("protoplasm-v6.toml", 64.0)).expect("v6");
        let p6 = base.join("test.flv6");
        std::fs::write(&p6, w6.encode_checkpoint_v8()).expect("save v6");
        let i6 = inspect_cellular_checkpoint(&p6, &InspectOptions::default())
            .expect("inspect v6")
            .expect("detected v6");
        assert_eq!(i6.checkpoint_format, "v8-flv6");
        assert_eq!(i6.population, w6.organisms().len());

        // V5
        let w5 = V5World::new(make_tiny("genesis-v5.toml", 64.0)).expect("v5");
        let p5 = base.join("test.flv5");
        std::fs::write(&p5, w5.encode_checkpoint_v7()).expect("save v5");
        let i5 = inspect_cellular_checkpoint(&p5, &InspectOptions::default())
            .expect("inspect v5")
            .expect("detected v5");
        assert_eq!(i5.checkpoint_format, "v7-flv5");
        assert_eq!(i5.population, w5.organisms().len());

        // V4
        let w4 = V4World::new(make_tiny("genesis-v4.toml", 64.0)).expect("v4");
        let p4 = base.join("test.v6");
        std::fs::write(&p4, w4.encode_checkpoint_v6()).expect("save v4");
        let i4 = inspect_cellular_checkpoint(&p4, &InspectOptions::default())
            .expect("inspect v4")
            .expect("detected v4");
        assert_eq!(i4.checkpoint_format, "v6-v4");
        assert_eq!(i4.population, w4.organisms().len());

        // V3
        let w3 = V3World::new(make_tiny("biosphere-v3.toml", 32.0)).expect("v3");
        let p3 = base.join("test.v4");
        std::fs::write(&p3, w3.encode_checkpoint_v4()).expect("save v3");
        let i3 = inspect_cellular_checkpoint(&p3, &InspectOptions::default())
            .expect("inspect v3")
            .expect("detected v3");
        assert_eq!(i3.checkpoint_format, "v4-v3");
        assert_eq!(i3.population, w3.organisms().len());

        // Directory returns Ok(None) so V1/V2 run-dir inspection runs unchanged.
        assert!(
            inspect_cellular_checkpoint(&base, &InspectOptions::default())
                .expect("dir check")
                .is_none()
        );
    }
}
