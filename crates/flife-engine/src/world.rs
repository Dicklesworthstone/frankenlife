//! The ordered candidate tick and epoch publication (FL-013; plan §8.1–§8.4,
//! §9.4, §9.5, INV-01–INV-08, Appendix C.8).
//!
//! A [`World`] holds one committed state: the tick `n`, the committed field,
//! the live population with its genomes, the source paths, the identity
//! sequences, the genome quota and the energy ledger. [`World::advance`]
//! runs the ordered phases of §8.1 against that state and returns a
//! [`Candidate`] for tick `n + 1`. It reads only committed state. It writes
//! only the spare field buffer, the world's reusable scratch and the
//! candidate's own copies of the small committed records. So the committed
//! state stays authoritative until [`Candidate::publish`]:
//!
//! 1. Commands: none yet. FL-014 admits them at this boundary.
//! 2. Transport the committed field and apply the sources, sampled at
//!    mid-tick, into the spare buffer. That buffer is the tick's one
//!    observation field. Source power and decay are recorded.
//! 3. Build the sensing pyramid on the observation field.
//! 4. Observe every organism at its sensing scale. Evaluate its controller
//!    when it is due (`(n + 1) mod K` equals its phase) or when its held
//!    output is invalid (a newborn's first advance). Decode the held raw
//!    output for this tick.
//! 5. Request uptake and resolve the cell grants on the observation field.
//! 6. Settle chemistry per packet, then maintenance by flow.
//! 7. Motion, then emission, then the reproduction proposal.
//! 8. Clear tiny reservoirs and decide every fate. Stage the births as one
//!    transaction and settle their parents. Collect the deaths and settle
//!    their residuals. Then add the introduced organisms (see
//!    [`intervention`]).
//! 9. Debit the grants, then reduce the emission deposits, then the
//!    recycling deposits, into the next field.
//! 10. Check the next field (INV-01, INV-02), close the tick's ledger and
//!     the run's (INV-03), and check the population's whole commit (INV-01,
//!     INV-06, INV-07).
//!
//! Every organism spends through its own budget and rechecks exhaustion
//! after every stage (§8.2). Organisms interact only through the field
//! (INV-08). Each one reads the shared observation field and its own state.
//! It writes only its own budget, its grants and its deposits. Organisms are
//! visited in identity order, never storage order.
//!
//! **Cancellation and publication (§8.3, C.8).** Dropping a candidate, or
//! [`Candidate::cancel`], discards it. Nothing it staged becomes visible:
//! the committed field, population, quota, identities, paths and ledger are
//! exactly as before. Its staged genomes are freed with it, and their
//! charges never reached the world's quota. [`Candidate::publish`] first
//! commits the population as one checked transaction. Only then does it
//! commit the field, ledger, quota, identities, paths, tick, epoch and event
//! cursor, none of which can fail. A candidate holds the world mutably, so
//! it is the world's only writer, and nothing can change the base it was
//! prepared against (§9.5).
//!
//! **Pausing (§7.5).** Under `pause-before-commit`, a birth the fixed
//! logical quotas cannot cover pauses the tick. [`Advance::Paused`] reports
//! the shortfall and nothing changes. Retrying the unchanged world prepares
//! the same candidate, with the same proposals, randomness and identities.
//!
//! **Numerical faults (§7.6).** Under `stop-and-preserve`, a numerical
//! fault while preparing a candidate stops the run. The committed state is
//! kept bit for bit, the fault is recorded with its input tick, and every
//! later advance is refused.
//!
//! **Operator splitting (§8.4).** The schedule is first-order splitting at
//! the fixed timestep: transport and sources, then exchange, then each
//! organism's ordered stages. Fixed-step reproducibility is not a claim of
//! continuum accuracy.

use std::collections::VecDeque;
use std::num::NonZeroUsize;
use std::ops::Range;

use flife_core::clock::{Tick, TimeStep, age_seconds, stable_phase};
use flife_core::ids::{
    Generation, GenomeId, IdSequence, LineageId, OrganismId, ResourceEpoch, SourceId,
};
use flife_core::ledger::{CompensatedSum, Ledger, LedgerLog, sub_down};
use flife_core::memory::{bytes_for, capacity_bytes, total};
use flife_core::model::{
    FIELD_ECOLOGY_V1, FIELD_ECOLOGY_V1_CHEMISTRY_ONLY, FIELD_ECOLOGY_V1_CONTACT,
    FIELD_ECOLOGY_V1_CONTACT_CHEMISTRY_ONLY, FIELD_ECOLOGY_V1_CONTACT_FRESH_OFFSPRING,
    FIELD_ECOLOGY_V1_CONTACT_INHIBITION, FIELD_ECOLOGY_V1_CONTACT_INHIBITION_CHEMISTRY_ONLY,
    FIELD_ECOLOGY_V1_CONTACT_INHIBITION_FRESH_OFFSPRING, FIELD_ECOLOGY_V1_CONTACT_SORTING,
    FIELD_ECOLOGY_V1_CONTACT_SORTING_CHEMISTRY_ONLY,
    FIELD_ECOLOGY_V1_CONTACT_SORTING_FRESH_OFFSPRING, FIELD_ECOLOGY_V1_FRESH_OFFSPRING,
    FIELD_ECOLOGY_V1_FROZEN_DECISIONS, FIELD_ECOLOGY_V1_SHUFFLED_DECISIONS,
    FIELD_ECOLOGY_V1_SHUFFLED_INHERITANCE, FIELD_ECOLOGY_V1_UNGATED_MOTION, FIELD_ECOLOGY_V2,
    FIELD_ECOLOGY_V2_CHEMISTRY_ONLY, FIELD_ECOLOGY_V2_FIXED_CONTROLLER,
    FIELD_ECOLOGY_V2_FRESH_OFFSPRING, FIELD_ECOLOGY_V2_FROZEN_DECISIONS,
    FIELD_ECOLOGY_V2_SHUFFLED_DECISIONS, FIELD_ECOLOGY_V2_SHUFFLED_INHERITANCE,
};
use flife_core::numerics::sin_cos_turns;
use flife_core::rng::{Address, Lane, LaneKind, SemanticRng, Stream, choose, half_open_unit};
use flife_core::{
    ConfigIssue, CoreError, EnergyBudget, EnergyLedger, Flow, Holdings, LedgerReport,
    ResidualBudget, Sha256Digest, TickClosure, TickLedger, Transfer, ValidatedConfig,
};
use flife_field::settle::MotorSteeringInputs;
use flife_field::{
    Bins, BufferLimits, CARRIER0_MOMENT_CHANNELS, CARRIER1_FIRST_MOMENT_PLANE,
    CARRIER1_MOMENT_CHANNELS, ConeContractionSummary, ConeTolerance, Demand, DepositSummary,
    Deposits, DualRawSample, ExchangeKernel, ExchangeScratch, FieldBackend, FieldGrid, FieldPair,
    FieldState, FieldStepOptions, FieldStepPhase2, FieldStepReport, FieldSummary, FieldWork,
    FluxEdges, GrantPacket, Grants, PyramidView, RawSample, RequestRule, SEEDED_SMOOTH_TORUS_V1,
    SEEDED_UNIT_VECTORS, SeededPath, SensorBackend, SensorPyramid, SensorQuery, SettleBackend,
    Source, SourceKernel, TransportPlan, UptakeBackend, UptakeSummary, UptakeWork,
    advance_field_on, advance_field_v2_on, advance_field_wave2_on,
    apply_deposit_streams_to_carrier_on, apply_deposits_to_carrier_on, apply_grants_on,
    count_cell_occupancy, demand_with_scratch, demands_on, initial_source,
    reduce_dual_carrier_field_on, reduce_field_on, resolve_uptake_on,
    resolve_uptake_packets_with_by_demand_on_workers, state::CHANNELS,
};
use flife_genome::{
    AFFINITY_TERMS, CADHERIN_TERMS, CadherinTraits, CandidateRejection, Genome, GenomeQuota,
    MAXIMUM_CANDIDATES, MutationParameters, MutationRecord, Mutator, ParameterBuffer,
    TopologyCatalog, TopologyId, TraitLimits, Traits, founder_topology, founder_traits_v2,
    grow_founder, initial_scale,
};
use flife_neural::actions::EMISSION_SPEND;
use flife_neural::{
    ACTION_WIDTH, ActionDecoding, ArenaSlot, ControllerBackend, ControllerJob, ControllerScratch,
    DecodedActions, DualObservation, Emission, F16TileScratch, FUSED_CHEMISTRY_CELL_WORDS,
    FUSED_CHEMISTRY_DOT_WORDS, FUSED_CHEMISTRY_SKIP_CELL, FlatControllerJob, FlatOutputs,
    FusedSensorField, Intrinsic, MAX_ACTION_WIDTH, MAX_SENSOR_WIDTH, MAXIMUM_RECURRENT_STATE_WIDTH,
    Observation, RawOutputs, ReferenceController, SENSOR_WIDTH, SensedControllerJob,
    SensedControllerKey, SensedOrganismDynamic, SensorLayout, SensorScales,
    decode_v1_emission_only_f32_finite_into, decode_with_layout,
    decode_with_layout_f32_finite_into, new_f16_tile_scratch, observe_dual_for_controller,
    observe_dual_for_controller_f32_into, observe_dual_gradients_only_into, observe_for_controller,
    observe_for_controller_f32_checked_into, observe_for_controller_f32_into,
    observe_gradients_only_into, update_recurrent_state, widen_slice,
};

use crate::ancestry::{Ancestry, AncestryHeld, Descendants, Followed};
use crate::chemistry::{
    Affinity, Chemistry, Org4Input, UptakeSettlement, blend_lysis_directions, composition,
    corpse_affinity_direction, effective_affinity, symplectic_waste_direction,
};
use crate::contact::{
    ContactRules, ContactV2Buffers, ContactV2Sweep, ContactWork, CrowdingWork, PcpSweepParams,
    TROPHALLAXIS_QUANTUM, TrophallaxisSweepParams, VelocityAlignmentSweepParams,
};
use crate::costs::{MaintenanceBill, MaintenanceCosts, MaintenanceSettlement};
use crate::emission::{
    CachedFootprint, EmissionContext, EmissionPolicy, EmissionSettlement,
    INITIAL_SECRETORY_READINESS,
};
use crate::inspect::{
    Activations, ControllerWeights, ExchangeCell, LocalChemistry, OrganismSnapshot, RECENT_STEPS,
    ReproductionOutcome, Sensed, SourceSnapshot, Transactions,
};
use crate::intervention::{self, AppliedIntervention, FieldCarrier, Intervention};
use crate::lifecycle::{BudgetStage, Death, Fate, Recycling, TinyEnergyPolicy, Vitality};
use crate::measure::{RegionMeasurement, measure};
use crate::motion::{Motion, MotionResponse, MotionSettlement, RESPONSE_TERMS, uptake_ratio};
use crate::population::{
    Arrangement, CheckedTick, DEFAULT_POLARITY, Entrant, HeldOutput, Organism, Population,
};
use crate::reproduction::{
    Birth, BirthContext, BirthIntent, BirthRequest, BirthResolution, Births, CapacityPolicy,
    CapacityShortfall, Identities, Offspring, ParentState, PopulationQuota, RefusedBirth,
    RejectedBirth, Reproduction, ReproductionProposal, hippo_attempt_probability,
    hippo_crowding_sensor, resolve_births_with_wave_preparer,
};

mod admission;
mod checkpoint;
mod crop;
mod graft;
mod settle;
mod v2;

pub use checkpoint::{
    WORLD_CHECKPOINT_CHUNKS, WORLD_CHUNK_VERSION, WORLD_RECURRENT_HELD_VERSION,
    WORLD_V2_CHUNK_VERSION,
};
pub use graft::{Graft, GraftContents};
use settle::{Settle, settle_with};
pub use v2::{
    BuddingRules, CadherinRules, CarrierSpec, CorpseDirection, CrowdingMode, CrowdingRules,
    DifferentiationRules, LysisRules, NotchDeltaMode, NotchDeltaRules, PolarityRules,
    SenescenceRules, StateInheritanceMode, TrophallaxisRules, V2Rules, VelocityAlignmentRules,
    WasteRules,
};

/// The backend this module implements: the scalar CPU reference.
pub const CPU_REFERENCE: &str = "cpu-reference";

/// The determinism class this module implements: one fixed order for every
/// reduction, no worker-order or clock dependence (§16.1).
pub const QUALIFIED_REFERENCE: &str = "qualified-reference";

/// The numerical fault policy this module implements (§7.6).
pub const STOP_AND_PRESERVE: &str = "stop-and-preserve";

/// The research-mode capacity policy (§7.5); `refuse-excess-births-v1`
/// is the exhibition-mode one ([`CapacityPolicy`]).
pub use crate::reproduction::PAUSE_BEFORE_COMMIT;

/// The initial positions this module implements (A.3 item 1).
pub const UNIFORM_POSITIONS: &str = "uniform";

/// The initial velocity this module implements (A.3 item 1).
pub const ZERO_VELOCITY: &str = "zero";

/// The world digest's schema line.
pub const WORLD_DIGEST_SCHEMA: &str = "frankenlife.world-state.v1";

/// The numerical profile a world is checked against (§21.4).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct NumericalProfile {
    /// The ledger's residual budget (INV-03).
    pub residual: ResidualBudget,
    /// The committed field's cone tolerance (INV-02).
    pub cone: ConeTolerance,
}

impl NumericalProfile {
    /// §21.4's initial gate for F32 production: `10⁻⁵` of the scale per tick
    /// and cumulatively, and a cone residual within `10⁻⁵` of the cell's
    /// energy, each above an absolute floor of the smallest normal F32.
    ///
    /// # Errors
    /// None in practice; the constructors validate their constants.
    pub fn reference_f32() -> Result<Self, CoreError> {
        let floor = f64::from(f32::MIN_POSITIVE);
        Ok(Self {
            residual: ResidualBudget::new(floor, 1.0e-5, 1.0e-5)?,
            cone: ConeTolerance::new(floor, 1.0e-5)?,
        })
    }

    /// Plan §11.5 bounded moment-only cone-contraction trigger for this
    /// profile: the same absolute floor as `self.cone` and one-tenth its
    /// relative bound (`(f32::MIN_POSITIVE, 10⁻⁶)` for
    /// [`NumericalProfile::reference_f32`]).
    ///
    /// `self.cone` (`INV-02`, `10⁻⁵`) stays unchanged as the hard Phase 10
    /// failure gate; contraction runs only after `INV-01` and `INV-02` have
    /// already passed and only on cells strictly above this trigger.
    #[must_use]
    pub fn cone_contraction_trigger(&self) -> ConeTolerance {
        let relative = if self.cone.relative() == 1.0e-5 {
            1.0e-6
        } else {
            self.cone.relative() * 0.1
        };
        ConeTolerance::new(self.cone.absolute(), relative).unwrap_or(self.cone)
    }
}

/// A numerical fault that stopped the run under `stop-and-preserve`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct NumericalFault {
    /// The committed input tick of the advance that faulted.
    pub tick: Tick,
    /// The fault.
    pub error: CoreError,
}

/// One birth a published tick committed.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BirthEvent {
    /// The child.
    pub child: OrganismId,
    /// Its reproductive parent, which supplied its energy, placement,
    /// lineage and generation.
    pub parent: OrganismId,
    /// The organism whose genome was mutated to make this child's genome.
    /// May differ from `parent` under shuffled inheritance; `None` for
    /// fresh-offspring. The sealed genome also retains its parent genome ID.
    pub inherited_from: Option<OrganismId>,
    /// The child's genome.
    pub genome: GenomeId,
    /// The child's actual controller topology, after mutation and any
    /// admitted-newborn genome permutation.
    pub topology: TopologyId,
    /// How the genome was made.
    pub record: MutationRecord,
}

/// One organism a published tick introduced (FL-022's seeded or chosen-genome
/// introduction): a founder of its own lineage, generation zero, born at the
/// tick. A clone's donor is recorded in the applied intervention.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct IntroductionEvent {
    /// The organism, also its lineage.
    pub organism: OrganismId,
    /// Its founder genome.
    pub genome: GenomeId,
    /// Its genome's topology.
    pub topology: TopologyId,
}

/// What one candidate tick did. A published tick's report is the tick's
/// state, events and accounting, published together.
#[derive(Debug, Clone, PartialEq)]
pub struct TickReport {
    /// The committed input tick `n`.
    pub from: Tick,
    /// The tick `n + 1` the candidate publishes.
    pub tick: Tick,
    /// The resource epoch the candidate publishes as.
    pub epoch: ResourceEpoch,
    /// The event cursor's range for this tick: deaths in identity order,
    /// then births in identity order, then introductions in identity order.
    pub events: Range<u64>,
    /// Live population at the committed input boundary, before removals, deaths,
    /// births and introductions change the bank.
    pub input_population: usize,
    /// Logical parameters in the input population, independent of canonical dtype.
    pub input_parameters: u64,
    /// Live organisms after the tick.
    pub live: usize,
    /// Controller evaluations, regular and forced.
    pub evaluated: usize,
    /// Canonical parameters in these evaluations, counting each due controller once.
    pub evaluated_parameters: u64,
    /// Organisms that emitted.
    pub emitted: usize,
    /// Viable birth attempts.
    pub attempted: usize,
    /// The births, in identity order.
    pub births: Vec<BirthEvent>,
    /// The organisms introduced at the end of the tick, in identity order
    /// (sealed order, then each introduction's own order), after every
    /// birth.
    pub introductions: Vec<IntroductionEvent>,
    /// Attempts whose every mutation candidate was rejected.
    pub rejected: Vec<RejectedBirth>,
    /// Attempts `refuse-excess-births-v1` refused for capacity, in
    /// identity order; always empty under `pause-before-commit`.
    pub refused: Vec<RefusedBirth>,
    /// The deaths, in identity order.
    pub deaths: Vec<Death>,
    /// The uptake resolution.
    pub uptake: UptakeSummary,
    /// Phase 2's field terms.
    pub field_step: FieldStepReport,
    /// The next field's invariant check (unmasked pre-contraction residual).
    pub field: FieldSummary,
    /// Bounded non-energy-creating moment contraction applied after `INV-01`
    /// and `INV-02` passed (plan §11.5); zero on ticks where no cell exceeded
    /// the contraction trigger.
    pub cone_contraction: ConeContractionSummary,
    /// The tick's closed ledger.
    pub closure: TickClosure,
    /// The run's ledger after the tick.
    pub ledger: LedgerReport,
    /// The interventions applied at this tick's boundary, in their sealed
    /// order (FL-014).
    pub interventions: Vec<AppliedIntervention>,
}

/// The outcome of [`World::advance`].
#[derive(Debug)]
pub enum Advance<'w> {
    /// A complete, checked candidate.
    Ready(Candidate<'w>),
    /// A birth the fixed logical quotas cannot cover paused the tick. Nothing
    /// changed.
    Paused(CapacityShortfall),
}

/// The outcome of [`World::step`].
#[derive(Debug)]
pub enum Stepped {
    /// The tick was published.
    Published(Box<TickReport>),
    /// The tick paused; nothing changed.
    Paused(CapacityShortfall),
}

/// One prepared candidate tick. It holds its world mutably: until it is
/// published or dropped, nothing else can read or write the world.
#[derive(Debug)]
pub struct Candidate<'w> {
    world: &'w mut World,
    staged: Box<Staged>,
}

/// An explicit environment intervention, indexed by stable source identity.
/// Its power is absolute even when the source otherwise follows an oasis
/// schedule. The seeded path and Gaussian support are never changed.
#[derive(Debug, Clone, Copy)]
struct SourceOverride {
    source: SourceId,
    power: f64,
    direction: [f64; CHANNELS],
}

/// A nonzero periodic offset from a source's unmodified seeded path.
/// Entries are ordered by source identity; both coordinates are wrapped.
#[derive(Debug, Clone, Copy)]
struct SourceTranslation {
    source: SourceId,
    offset: [f64; 2],
}

#[derive(Debug)]
struct Staged {
    tick: Tick,
    epoch: ResourceEpoch,
    events: u64,
    checked: CheckedTick,
    births: Vec<Entrant>,
    ledger: EnergyLedger,
    quota: GenomeQuota,
    identities: Identities,
    paths: Vec<SeededPath>,
    source_overrides: Option<Vec<SourceOverride>>,
    source_translations: Option<Vec<SourceTranslation>>,
    /// The watched organism's observation in this step, if it observed.
    sensed: Option<Sensed>,
    /// Its pre-evaluation recurrent internal state on this step, if any.
    sensed_state: Option<[f32; MAXIMUM_RECURRENT_STATE_WIDTH]>,
    /// Its optional `V2-15` dual-carrier trail sensor channels on this step.
    sensed_trail: Option<[f64; 4]>,
    /// Its optional Hippo-YAP crowding sensor `c_den` on this step, if active.
    sensed_crowding: Option<f64>,
    /// Its optional Notch-Delta neighbor mean `h̄_0` on this step, if active.
    sensed_notch_delta: Option<f32>,
    /// The watched organism's transactions in this step, if it settled.
    transactions: Option<Transactions>,
    report: TickReport,
}

enum Prepared {
    Ready(Box<Staged>),
    Paused(CapacityShortfall),
}

impl Candidate<'_> {
    /// What the candidate did and would publish.
    #[must_use]
    pub fn report(&self) -> &TickReport {
        &self.staged.report
    }

    /// The candidate's next field, after grants and deposits.
    #[must_use]
    pub fn field(&self) -> &FieldState {
        self.world.field.next()
    }

    /// The committed tick and epoch it was prepared against.
    #[must_use]
    pub const fn base(&self) -> (Tick, ResourceEpoch) {
        (self.world.tick, self.world.epoch)
    }

    /// Discard the candidate. The committed world stays authoritative.
    pub fn cancel(self) {}

    /// Publish the candidate as the next epoch: the population's whole
    /// commit first, then everything else together.
    ///
    /// # Errors
    /// As [`Population::commit_tick`], which the candidate already passed;
    /// [`CoreError::StateConflict`] when the world traces its ancestry and
    /// the report names an organism its index does not hold as it must
    /// (FL-021). On error nothing is published and the committed world is
    /// unchanged.
    pub fn publish(self) -> Result<TickReport, CoreError> {
        let Self { world, staged } = self;
        let mut staged = *staged;
        if let Some(ancestry) = &world.ancestry {
            ancestry.admits(&staged.report)?;
        }
        let mut released_slots = Vec::new();
        let released = world
            .controllers
            .backend
            .is_some()
            .then_some(&mut released_slots);
        world.population.apply_checked_tick_on(
            staged.checked,
            &world.scratch.survivors,
            &mut staged.births,
            &mut staged.quota,
            released,
            world.scratch.lanes.len(),
        )?;
        world.field.commit();
        world.ledger = staged.ledger;
        world.quota = staged.quota;
        world.identities = staged.identities;
        world.paths = staged.paths;
        if let Some(overrides) = staged.source_overrides {
            world.source_overrides = overrides;
        }
        if let Some(translations) = staged.source_translations {
            world.source_translations = translations;
        }
        world.tick = staged.tick;
        world.epoch = staged.epoch;
        world.events = staged.events;
        if let Some(sensed) = staged.sensed {
            if sensed.evaluated {
                world.watch.evaluated = Some(sensed.clone());
                world.watch.evaluated_state = staged.sensed_state;
                world.watch.evaluated_trail = staged.sensed_trail;
                world.watch.evaluated_crowding = staged.sensed_crowding;
                world.watch.evaluated_notch_delta = staged.sensed_notch_delta;
            }
            world.watch.observed = Some(sensed);
        }
        if let Some(transactions) = staged.transactions {
            let recent = &mut world.watch.recent;
            if recent.len() >= RECENT_STEPS {
                recent.pop_front();
            }
            recent.push_back(transactions);
        }
        if let Some(ancestry) = &mut world.ancestry {
            ancestry.fold(&staged.report);
        }
        // Cache reclamation follows the complete scientific commit. A
        // backend unwind must never pair the new population with the old
        // field, ledger or tick, or prevent the owner receiving its report.
        if !released_slots.is_empty()
            && let Some(backend) = world.controllers.backend.as_mut()
        {
            let mut unusable = false;
            if let Err(failure) = controller_call(&mut unusable, "release controller slots", || {
                backend.release_slots(&released_slots);
                Ok(())
            }) {
                world.controllers.report.failure = Some(failure.to_string());
                world.controllers.backend = None;
            }
        }
        world.scratch.survivors_published = true;
        Ok(staged.report)
    }
}

/// The run-constant operators a configuration declares.
#[derive(Debug)]
struct Rules {
    step: TimeStep,
    grid: FieldGrid,
    exchange: ExchangeKernel,
    max_exchange_cells: usize,
    rng: SemanticRng,
    plan: TransportPlan,
    kernel: SourceKernel,
    chemistry: Chemistry,
    costs: MaintenanceCosts,
    motion: Motion,
    emission: EmissionPolicy,
    reproduction: Reproduction,
    tiny: TinyEnergyPolicy,
    recycling: Recycling,
    decoding: ActionDecoding,
    scales: SensorScales,
    catalog: TopologyCatalog,
    recurrent_state_width: usize,
    limits: TraitLimits,
    mutation: MutationParameters,
    uptake_capacity: f64,
    half_saturation: f64,
    interval: u32,
    maximum_population: u64,
    /// What a birth the fixed logical quotas cannot cover does (§7.5).
    capacity: CapacityPolicy,
    profile: NumericalProfile,
    variant: ModelVariant,
    /// The contact models' bodies (plan §5.4); none under every other.
    contact: Option<ContactRules>,
    /// Modular `field-ecology-v2*` feature rules and sensor/action layouts.
    v2: V2Rules,
    /// Configured `sources.power_per_source`, reused by `V2-02` (`oases`).
    base_source_power: f64,
    initial_scale: f64,
}

/// Which `field-ecology-v1*` or `field-ecology-v2*` model a world runs: the
/// baseline, one of FL-041's ablation models (plan §15.3, §21.6), a motion
/// variant, a contact variant (plan §5.4), or the modular `field-ecology-v2`
/// ecology and its controls (V2-01).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ModelVariant {
    /// `field-ecology-v1`.
    Baseline,
    /// `field-ecology-v1-chemistry-only`: controllers are evaluated and
    /// charged as in the baseline, and their actions decoded from an
    /// all-zero raw output.
    ChemistryOnly,
    /// `field-ecology-v1-frozen-decisions`: keep each organism's first raw
    /// actions while evaluating, charging, and updating recurrent state at
    /// the normal cadence.
    FrozenDecisions,
    /// `field-ecology-v1-shuffled-decisions`: permute raw actions among
    /// the tick's due evaluations while keeping state and costs local.
    ShuffledDecisions,
    /// `field-ecology-v1-fresh-offspring`: a newborn's genome is a
    /// founder's genome drawn at its own identity.
    FreshOffspring,
    /// `field-ecology-v1-shuffled-inheritance`: normally mutated genomes
    /// are permuted among the tick's admitted newborns.
    ShuffledInheritance,
    /// `field-ecology-v1-ungated-motion`: §5.4's response gain `g_u` is 1,
    /// not the tick's uptake ratio.
    UngatedMotion,
    /// `field-ecology-v1-contact`: the baseline with soft-disk contact
    /// ([`crate::contact`]).
    Contact,
    /// `field-ecology-v1-contact-chemistry-only`: contact, with actions
    /// decoded from an all-zero raw output.
    ContactChemistryOnly,
    /// `field-ecology-v1-contact-fresh-offspring`: contact, with a newborn's
    /// genome a founder's drawn at its own identity.
    ContactFreshOffspring,
    /// `field-ecology-v1-contact-inhibition`: contact relaxed in sweeps, and
    /// a body's velocity into the bodies it overlaps removed
    /// ([`crate::contact`]).
    Inhibition,
    /// `field-ecology-v1-contact-inhibition-chemistry-only`: contact
    /// inhibition, with actions decoded from an all-zero raw output.
    InhibitionChemistryOnly,
    /// `field-ecology-v1-contact-inhibition-fresh-offspring`: contact
    /// inhibition, with a newborn's genome a founder's drawn at its own
    /// identity.
    InhibitionFreshOffspring,
    /// `field-ecology-v1-contact-sorting`: contact in which unlike chemistry
    /// repels within adhesion's reach ([`crate::contact`]).
    Sorting,
    /// `field-ecology-v1-contact-sorting-chemistry-only`: sorting, with
    /// actions decoded from an all-zero raw output.
    SortingChemistryOnly,
    /// `field-ecology-v1-contact-sorting-fresh-offspring`: sorting, with a
    /// newborn's genome a founder's drawn at its own identity.
    SortingFreshOffspring,
    /// `field-ecology-v2`: modular emergent ecology (V2-01).
    V2,
    /// `field-ecology-v2-chemistry-only`: v2 with actions decoded from an
    /// all-zero raw output while controllers are still evaluated and charged.
    V2ChemistryOnly,
    /// `field-ecology-v2-fresh-offspring`: v2 with each newborn drawing a
    /// fresh founder genome at its own identity.
    V2FreshOffspring,
    /// `field-ecology-v2-fixed-controller`: v2 with controller weights and
    /// topology frozen across inheritance while traits still mutate.
    V2FixedController,
    /// `field-ecology-v2-frozen-decisions`: v2 with each organism's first
    /// raw actions held for life; recurrent state still evolves normally.
    V2FrozenDecisions,
    /// `field-ecology-v2-shuffled-decisions`: the due cohort's actions are
    /// permuted, with each organism's own recurrent state retained.
    V2ShuffledDecisions,
    /// `field-ecology-v2-shuffled-inheritance`: v2 with the admitted
    /// newborns' normally mutated genomes permuted among them.
    V2ShuffledInheritance,
}

impl ModelVariant {
    /// The variant `model` names.
    ///
    /// # Errors
    /// [`CoreError::UnknownAlgorithm`] for another model.
    pub fn of(model: &str) -> Result<Self, CoreError> {
        match model {
            FIELD_ECOLOGY_V1 => Ok(Self::Baseline),
            FIELD_ECOLOGY_V1_CHEMISTRY_ONLY => Ok(Self::ChemistryOnly),
            FIELD_ECOLOGY_V1_FROZEN_DECISIONS => Ok(Self::FrozenDecisions),
            FIELD_ECOLOGY_V1_SHUFFLED_DECISIONS => Ok(Self::ShuffledDecisions),
            FIELD_ECOLOGY_V1_FRESH_OFFSPRING => Ok(Self::FreshOffspring),
            FIELD_ECOLOGY_V1_SHUFFLED_INHERITANCE => Ok(Self::ShuffledInheritance),
            FIELD_ECOLOGY_V1_UNGATED_MOTION => Ok(Self::UngatedMotion),
            FIELD_ECOLOGY_V1_CONTACT => Ok(Self::Contact),
            FIELD_ECOLOGY_V1_CONTACT_CHEMISTRY_ONLY => Ok(Self::ContactChemistryOnly),
            FIELD_ECOLOGY_V1_CONTACT_FRESH_OFFSPRING => Ok(Self::ContactFreshOffspring),
            FIELD_ECOLOGY_V1_CONTACT_INHIBITION => Ok(Self::Inhibition),
            FIELD_ECOLOGY_V1_CONTACT_INHIBITION_CHEMISTRY_ONLY => Ok(Self::InhibitionChemistryOnly),
            FIELD_ECOLOGY_V1_CONTACT_INHIBITION_FRESH_OFFSPRING => {
                Ok(Self::InhibitionFreshOffspring)
            }
            FIELD_ECOLOGY_V1_CONTACT_SORTING => Ok(Self::Sorting),
            FIELD_ECOLOGY_V1_CONTACT_SORTING_CHEMISTRY_ONLY => Ok(Self::SortingChemistryOnly),
            FIELD_ECOLOGY_V1_CONTACT_SORTING_FRESH_OFFSPRING => Ok(Self::SortingFreshOffspring),
            FIELD_ECOLOGY_V2 => Ok(Self::V2),
            FIELD_ECOLOGY_V2_CHEMISTRY_ONLY => Ok(Self::V2ChemistryOnly),
            FIELD_ECOLOGY_V2_FRESH_OFFSPRING => Ok(Self::V2FreshOffspring),
            FIELD_ECOLOGY_V2_FIXED_CONTROLLER => Ok(Self::V2FixedController),
            FIELD_ECOLOGY_V2_FROZEN_DECISIONS => Ok(Self::V2FrozenDecisions),
            FIELD_ECOLOGY_V2_SHUFFLED_DECISIONS => Ok(Self::V2ShuffledDecisions),
            FIELD_ECOLOGY_V2_SHUFFLED_INHERITANCE => Ok(Self::V2ShuffledInheritance),
            other => Err(CoreError::UnknownAlgorithm {
                role: "model",
                name: other.to_owned(),
            }),
        }
    }
}

impl ModelVariant {
    /// Whether this variant belongs to the `field-ecology-v2*` family.
    #[must_use]
    pub const fn is_v2(self) -> bool {
        matches!(
            self,
            Self::V2
                | Self::V2ChemistryOnly
                | Self::V2FreshOffspring
                | Self::V2FixedController
                | Self::V2FrozenDecisions
                | Self::V2ShuffledDecisions
                | Self::V2ShuffledInheritance
        )
    }

    /// Whether controller weights and topology stay fixed across inheritance
    /// (`field-ecology-v2-fixed-controller`).
    #[must_use]
    pub const fn fixed_controller(self) -> bool {
        matches!(self, Self::V2FixedController)
    }

    /// Whether each organism holds its first evaluated actions for its
    /// lifetime while normal evaluations, costs, and recurrent state updates
    /// continue. This freezes decisions, not inherited controller weights.
    #[must_use]
    pub const fn freezes_decisions(self) -> bool {
        matches!(self, Self::FrozenDecisions | Self::V2FrozenDecisions)
    }

    /// Whether each tick's due cohort receives a single-cycle permutation
    /// of its computed action vectors. Recurrent state and evaluation costs
    /// stay with the organism that computed them.
    #[must_use]
    pub const fn shuffles_decisions(self) -> bool {
        matches!(self, Self::ShuffledDecisions | Self::V2ShuffledDecisions)
    }

    /// Whether actions decode from an all-zero raw output (the
    /// chemistry-only controls).
    #[must_use]
    pub const fn decides_from_zero(self) -> bool {
        matches!(
            self,
            Self::ChemistryOnly
                | Self::ContactChemistryOnly
                | Self::InhibitionChemistryOnly
                | Self::SortingChemistryOnly
                | Self::V2ChemistryOnly
        )
    }

    /// Whether a newborn's genome is drawn fresh (the inheritance controls).
    #[must_use]
    pub const fn fresh_offspring(self) -> bool {
        matches!(
            self,
            Self::FreshOffspring
                | Self::ContactFreshOffspring
                | Self::InhibitionFreshOffspring
                | Self::SortingFreshOffspring
                | Self::V2FreshOffspring
        )
    }

    /// Whether normally mutated genomes are shuffled among the tick's
    /// admitted newborns without changing their reproductive budgets.
    #[must_use]
    pub const fn shuffles_inheritance(self) -> bool {
        matches!(
            self,
            Self::ShuffledInheritance | Self::V2ShuffledInheritance
        )
    }

    /// Whether survivors are displaced by soft-disk contact.
    #[must_use]
    pub const fn contact(self) -> bool {
        matches!(
            self,
            Self::Contact
                | Self::ContactChemistryOnly
                | Self::ContactFreshOffspring
                | Self::Inhibition
                | Self::InhibitionChemistryOnly
                | Self::InhibitionFreshOffspring
                | Self::Sorting
                | Self::SortingChemistryOnly
                | Self::SortingFreshOffspring
        )
    }

    /// Whether contact also removes a body's velocity into the bodies it
    /// overlaps.
    #[must_use]
    pub const fn inhibits(self) -> bool {
        matches!(
            self,
            Self::Inhibition | Self::InhibitionChemistryOnly | Self::InhibitionFreshOffspring
        )
    }
}

impl Rules {
    /// §5.4's response gain `g_u` for a tick whose uptake absorbed
    /// `absorbed`: the uptake ratio `U / (Δt U_max)`, or exactly 1 under
    /// `field-ecology-v1-ungated-motion`.
    #[inline]
    fn response_gain(&self, absorbed: f64) -> Result<f64, CoreError> {
        let ratio = uptake_ratio(absorbed, self.step, self.uptake_capacity)?;
        Ok(if self.variant == ModelVariant::UngatedMotion {
            1.0
        } else {
            ratio
        })
    }

    /// Effective reproduction attempt probability for `organism`, applying
    /// `V2-07` Hippo-YAP local crowding arrest when enabled and returning the
    /// baseline decoded `attempt_probability` bit-identically when disabled.
    #[inline]
    pub(super) fn effective_attempt_probability(
        &self,
        organism: &Working,
        decision: &Decision,
    ) -> Result<f64, CoreError> {
        match self.v2.crowding() {
            None => Ok(decision.actions.attempt_probability),
            Some(crowding) => hippo_attempt_probability(
                decision.actions.attempt_rate,
                self.step,
                organism.local_crowding,
                crowding.arrest_threshold,
            ),
        }
    }

    /// Build the Phase 7 `V2-04` [`EmissionContext`] from `organism`'s held
    /// controller outputs, post-motion kinematics, and excitable state.
    pub(super) fn emission_context(
        &self,
        organism: &Working,
        decision: &Decision,
        position: [f64; 2],
        velocity: [f64; 2],
        from: Tick,
    ) -> Result<EmissionContext, CoreError> {
        let outputs = decision
            .held
            .outputs()
            .ok_or_else(|| CoreError::StateConflict {
                operation: "resolve v2 emission context",
                detail: format!("{} holds no valid output", organism.committed.id),
            })?;
        let raw_spend_logit =
            if self.variant.decides_from_zero() {
                0.0
            } else {
                f64::from(*outputs.get(EMISSION_SPEND).ok_or_else(|| {
                    CoreError::LayoutMismatch {
                        buffer: "held controller output",
                        detail: format!(
                            "output width {} misses emission spend slot {EMISSION_SPEND}",
                            outputs.len()
                        ),
                    }
                })?)
            };
        let raw_pump_logit = self
            .v2
            .actions()
            .wake_pump()
            .map(|slot| {
                if self.variant.decides_from_zero() {
                    Ok(0.0)
                } else {
                    outputs
                        .get(slot)
                        .map(|&value| f64::from(value))
                        .ok_or_else(|| CoreError::LayoutMismatch {
                            buffer: "held controller output",
                            detail: format!(
                                "output width {} misses wake pump slot {slot}",
                                outputs.len()
                            ),
                        })
                }
            })
            .transpose()?;
        Ok(EmissionContext {
            position,
            velocity,
            energy_gradient: decision.gradients[0],
            polarity: self.v2.polarity().map(|_| organism.committed.polarity),
            raw_spend_logit,
            raw_pump_logit,
            tick: from,
            secretory_readiness: organism.secretory_readiness,
            emission_cooldown_deadline: organism.emission_cooldown_deadline,
        })
    }

    fn from_config(config: &ValidatedConfig, profile: NumericalProfile) -> Result<Self, CoreError> {
        let model = config.config();
        let named = |role: &'static str, name: &str, implemented: &str| {
            if name == implemented {
                Ok(())
            } else {
                Err(CoreError::UnknownAlgorithm {
                    role,
                    name: name.to_owned(),
                })
            }
        };
        named("execution.backend", &model.execution.backend, CPU_REFERENCE)?;
        named(
            "execution.determinism",
            &model.execution.determinism,
            QUALIFIED_REFERENCE,
        )?;
        named(
            "death.numerical_fault_policy",
            &model.death.numerical_fault_policy,
            STOP_AND_PRESERVE,
        )?;
        named(
            "population.initial_positions",
            &model.population.initial_positions,
            UNIFORM_POSITIONS,
        )?;
        named(
            "population.initial_velocity",
            &model.population.initial_velocity,
            ZERO_VELOCITY,
        )?;
        named(
            "sources.chemical_directions",
            &model.sources.chemical_directions,
            SEEDED_UNIT_VECTORS,
        )?;
        named("sources.path", &model.sources.path, SEEDED_SMOOTH_TORUS_V1)?;
        if model.population.automatic_reseed {
            return Err(CoreError::MissingCapability {
                capability: "population.automatic_reseed: the baseline never reseeds".into(),
            });
        }
        let chemistry = &model.chemistry;
        let grid = FieldGrid::from_config(config)?;
        let exchange = ExchangeKernel::from_config(config)?;
        let max_exchange_cells = exchange.max_cells(&grid);
        let catalog = TopologyCatalog::from_config(config)?;
        let v2 = V2Rules::from_config(config)?;
        let recurrent_state_width = v2.sensors().recurrent_state_width();
        let step = config.report().timestep;
        let plan = match v2.vascular() {
            Some(vascular) => vascular.transport_plan(&grid, step, model.world.decay_per_second)?,
            None => TransportPlan::from_config(config)?,
        };
        Ok(Self {
            step,
            grid,
            exchange,
            max_exchange_cells,
            rng: SemanticRng::from_config(config)?,
            plan,
            kernel: SourceKernel::from_config(config)?,
            chemistry: Chemistry::from_config(config)?,
            costs: MaintenanceCosts::from_config(config)?,
            motion: Motion::from_config(config)?,
            emission: EmissionPolicy::from_config(config)?,
            reproduction: Reproduction::from_config(config)?,
            tiny: TinyEnergyPolicy::from_config(config)?,
            recycling: Recycling::from_config(config)?,
            decoding: ActionDecoding::from_config(config)?,
            scales: SensorScales::from_config(config)?,
            catalog,
            recurrent_state_width,
            limits: TraitLimits::from_config(config)?,
            mutation: MutationParameters::from_config(config)?,
            uptake_capacity: chemistry.uptake_capacity_per_second,
            half_saturation: chemistry.uptake_half_saturation_density,
            interval: model.controller.evaluation_interval_ticks,
            maximum_population: u64::from(model.population.maximum_count),
            capacity: CapacityPolicy::from_name(&model.population.capacity_policy)?,
            profile,
            variant: ModelVariant::of(&model.model)?,
            contact: contact_rules(config)?,
            v2,
            base_source_power: model.sources.power_per_source,
            initial_scale: initial_scale(config),
        })
    }
}

/// Precomputed Phase-6 chemistry settlement and post-chemistry budget for one organism.
type PrecomputedUptake = (UptakeSettlement, EnergyBudget);

/// Spatial macro-tile order and precomputed Phase-6 chemistry scratch handed to
/// [`settle::settle_with`].
struct SpatialSettle<'a> {
    rows: &'a [u32],
    row_to_spatial: &'a [u32],
    tile_offsets: &'a [usize; SPATIAL_TILES + 1],
    uptake: &'a mut Vec<PrecomputedUptake>,
}

/// Reusable per-tick buffers (§9.4). Publication reads the survivors and
/// deaths. The next candidate can also reuse the validated survivor rows.
#[derive(Debug)]
struct Scratch {
    /// Transport scratch per worker and a support per source.
    field: FieldWork,
    pyramid: SensorPyramid,
    /// The committed rows, in identity order, that phases 3 and 4 read.
    rows: Vec<Organism>,
    /// Phases 3 and 4 decisions, shared across dynamic work-stealing tiles so
    /// `lanes` only hold per-worker scratch. Stored in identity order when
    /// `row_to_spatial` is empty, or in spatial macro-tile order indexed by
    /// `row_to_spatial[row_idx]` on large multi-worker flat-F32 ticks.
    decisions: Vec<Decision>,
    /// Unsaturated Carrier-1 trail energy gradients indexed by `decision_index`
    /// when `dual-carrier-trails` + `so2-motor` + `trail_gradient_gain > 0` are
    /// active; empty (`0` bytes) on all v1 and existing v2 presets.
    trail_gradients: Vec<[f64; 2]>,
    /// Row indices partitioned into 8×8 spatial macro-tiles during large
    /// multi-worker flat-F32 Pass 1/Pass 2 ticks (`capacity >= 8,192` and
    /// `cells >= 32,768`; empty / 0 bytes otherwise).
    spatial_rows: Vec<u32>,
    /// Inverse map `row_idx -> spatial_pos` into `decisions` when spatial
    /// Pass 1/Pass 2 ran on the current tick; empty when `decisions` is in
    /// identity order.
    row_to_spatial: Vec<u32>,
    /// Macro-tile prefix offsets into `spatial_rows` from the last spatial
    /// Pass 1 (`[0; SPATIAL_TILES + 1]` when spatial Pass 1 did not run).
    spatial_tile_offsets: [usize; SPATIAL_TILES + 1],
    /// Precomputed Phase-6 chemistry settlements in spatial macro-tile order
    /// (`spatial_pos -> (UptakeSettlement, EnergyBudget)`), reserved alongside
    /// `spatial_rows` on large worlds (`0` bytes otherwise) so Phase-6
    /// chemistry streams `compositions` inside L2-resident 1 MiB tiles.
    spatial_uptake: Vec<(UptakeSettlement, EnergyBudget)>,
    /// One per CPU worker (`[execution] cpu_workers`).
    lanes: Vec<DecisionLane>,
    /// Pre-reserved dynamic work-stealing settle tiles for large multi-worker
    /// `grid-cic-v1` worlds (`capacity ≥ 24,576`), eliminating per-tick
    /// `LedgerLog` / `Deposits` alloc/free churn and the intermediate tile-to-lane
    /// merge copy. Empty (`0` bytes) on smaller or single-worker worlds.
    settle_tiles: Vec<SettleTileBuf>,
    sampled: Vec<Source>,
    working: Vec<Working>,
    demands: Vec<Demand>,
    grants: Grants,
    /// Each organism's grant packets, grouped by demand in cell order.
    by_demand: Bins,
    /// Deduplicated cell compositions (at most `min(cells, packets)` unique
    /// debited cells per tick, phase 6) indexed by `packet_compositions`.
    compositions: Vec<[f64; CHANNELS]>,
    /// Per-packet index into `compositions` (`4 B` per packet vs `256 B`,
    /// eliminating per-packet broadcast copies in phase 6).
    packet_compositions: Vec<u32>,
    emissions: Deposits,
    /// Carrier-1 trail emissions (`V2-15` `dual-carrier-trails`); `None` (0 bytes)
    /// when disabled.
    trail_emissions: Option<Deposits>,
    /// Obligate symplectic metabolic waste deposits (`V2-11` `symplectic-waste`);
    /// `None` (0 bytes) when disabled. Dedicated stream prevents Trap C
    /// double-deposit conflicts with `emissions`.
    byproducts: Option<Deposits>,
    recycling: Deposits,
    survivors: Vec<Organism>,
    /// The last successful publication wrote the current population's survivor
    /// prefix here. Newborns and introductions follow it in identity order.
    survivors_published: bool,
    /// Compact `f64` survivor energies filled by Phase 8 `BuildTile` so the
    /// canonical compensated organism energy sum scans `8 B/org` in L2 instead
    /// of `424 B/org` across `survivors`.
    survivor_energies: Vec<f64>,
    deaths: Vec<Death>,
    /// The contact models' buffers; empty under every other model.
    contact: ContactWork,
    /// Post-Phase-1 crowding buffers (`V2-07`); empty (0 bytes) when disabled.
    crowding: CrowdingWork,
    /// Scratch for `V2-02` (`oases`) modulated source powers; empty (0 bytes)
    /// when disabled.
    oasis_powers: Vec<f64>,
    /// Scratch positions for `V2-09` (`tight-junctions`) cell occupancy; empty
    /// (0 bytes) when disabled.
    barrier_positions: Vec<[f64; 2]>,
    /// Scratch per-cell occupancy for `V2-09` (`tight-junctions`); empty
    /// (0 bytes) when disabled.
    barrier_occupancy: Vec<u32>,
    /// Precomputed symmetric face conductances for `V2-09` (`tight-junctions`)
    /// and/or `V2-14` (`vascular-field`); `None` (0 bytes) when disabled.
    flux_edges: Option<FluxEdges>,
    /// Precomputed Carrier-1 tight-junction face conductances (`V2-15` + `V2-09`);
    /// `None` (0 bytes) when disabled.
    trail_flux_edges: Option<FluxEdges>,
}

/// Phases 3 and 4 for one organism: what it observed, and its held or newly
/// evaluated controller output decoded into actions.
#[derive(Debug, Clone, Copy)]
struct Decision {
    held: HeldOutput,
    evaluated: bool,
    actions: DecodedActions,
    gradients: [[f64; 2]; RESPONSE_TERMS],
}

impl Decision {
    fn empty() -> Self {
        Self {
            held: HeldOutput::INVALID,
            evaluated: false,
            actions: DecodedActions::default(),
            gradients: [[0.0; 2]; RESPONSE_TERMS],
        }
    }
}

/// Queries sampled per spatial pyramid batch on a decision lane. Sized to
/// match [`PyramidView::sample_batch_each`]'s 512-query L1D block.
const SAMPLE_BATCH: usize = 512;

/// One CPU worker's scratch for phases 3 and 4, and 6 and 7.
#[derive(Debug, Default)]
struct DecisionLane {
    controller: ControllerScratch,
    /// Footprint scratch for phase 5 demand and phase 6/7 deposit computation
    /// under fixed-world exchange kernels (FL-053; empty / 0 bytes under
    /// `grid-cic-v1`).
    exchange: ExchangeScratch,
    /// Legacy batched path's observations of this lane's run.
    observed: Vec<Observation>,
    /// Legacy batched path's unsaturated Carrier-1 trail gradients; empty (`0` bytes)
    /// unless `dual-carrier-trails` + `so2-motor` + `trail_gradient_gain > 0`.
    trail_gradients: Vec<[f64; 2]>,
    /// Expanded controller input vectors for legacy batched runs whose layout
    /// exceeds baseline `SENSOR_WIDTH` (recurrent or v2 extra sensors); empty
    /// (0 bytes) on baseline 104-input worlds.
    controller_inputs: Vec<[f64; MAX_SENSOR_WIDTH]>,
    /// Start index and count of this lane's due jobs inside a legacy batched tick.
    due_offset: usize,
    due_count: usize,
    /// Phases 6 and 7 of this lane's run: one organism's `(granted, comp_idx)`
    /// packet pairs when an exchange footprint exceeds 4 cells, the run's
    /// ledger flows and staged emissions in identity order (empty when large-
    /// world `settle_tiles` owns staging), and the watched organism's
    /// transactions if the run holds it.
    packets: Vec<(f64, u32)>,
    flows: LedgerLog,
    emissions: Deposits,
    /// Dedicated Carrier-1 trail emission staging (`V2-15`); `None` (0 bytes)
    /// when disabled.
    trail_emissions: Option<Deposits>,
    /// Dedicated symplectic metabolic waste staging (`V2-11`); `None` (0 bytes)
    /// when disabled.
    byproducts: Option<Deposits>,
    transactions: Option<Transactions>,
}

/// Minimum live / capacity organism count for dynamic work-stealing settle
/// tiles (`settle_all`), avoiding heterogeneous P/E-core tail stragglers on
/// large multi-worker worlds while keeping `0` bytes on small reference worlds.
const SETTLE_TILE_THRESHOLD: usize = 24_576;

/// Reusable staging buffers for one dynamic work-stealing settle tile.
#[derive(Debug, Default)]
pub(super) struct SettleTileBuf {
    rows: usize,
    flows: LedgerLog,
    emissions: Deposits,
    trail_emissions: Option<Deposits>,
    byproducts: Option<Deposits>,
    transactions: Option<Transactions>,
}

impl SettleTileBuf {
    fn allocated_bytes(&self) -> u64 {
        total([
            self.flows.allocated_bytes(),
            self.emissions.allocated_bytes(),
            self.trail_emissions
                .as_ref()
                .map_or(0, Deposits::allocated_bytes),
            self.byproducts
                .as_ref()
                .map_or(0, Deposits::allocated_bytes),
        ])
    }

    fn fit(&mut self, rows: usize, has_trail: bool, has_byproducts: bool) -> Result<(), CoreError> {
        self.flows.fit_stage123_rows(rows)?;
        self.emissions.fit_staging(rows)?;
        if has_trail {
            let trail = self.trail_emissions.get_or_insert_with(Deposits::new);
            trail.fit_staging(rows)?;
        } else {
            self.trail_emissions = None;
        }
        if has_byproducts {
            let byproducts = self.byproducts.get_or_insert_with(Deposits::new);
            byproducts.fit_staging(rows)?;
        } else {
            self.byproducts = None;
        }
        self.transactions = None;
        self.rows = rows;
        Ok(())
    }

    fn clear(&mut self) {
        self.flows.clear();
        self.emissions.clear();
        if let Some(trail) = self.trail_emissions.as_mut() {
            trail.clear();
        }
        if let Some(byproducts) = self.byproducts.as_mut() {
            byproducts.clear();
        }
        self.transactions = None;
    }
}

/// The most packets one organism's demand is granted: one a footprint
/// cell.
const PACKETS_PER_ORGANISM: usize = 4;

/// What the world's controller backend did, for run records. Not
/// scientific state: no result depends on the backend.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct ControllerReport {
    /// The backend serving the world, or `None` for the reference alone.
    pub backend: Option<String>,
    /// Evaluations the backend returned.
    pub batched: u64,
    /// Evaluations it deferred, which the reference did.
    pub deferred: u64,
    /// Ticks whose phases 3 and 4 the reference redid whole, because the
    /// batched path met an error: the reference reproduces it exactly, or
    /// finds none (an allocation that failed only on the batched path).
    pub reference_ticks: u64,
    /// Why the backend stopped serving the world, if it failed.
    pub failure: Option<String>,
    /// The most bytes the backend has held after a batch, host and device
    /// ([`ControllerBackend::resident_bytes`], FL-043).
    pub resident_peak_bytes: u64,
    /// The device's time on the backend's commands, summed over the
    /// batches it returned, in nanoseconds
    /// ([`ControllerBackend::last_device_nanoseconds`], FL-029): zero for
    /// the reference alone and for a backend that runs on the host.
    pub device_nanoseconds: u64,
}

/// What a world holds on the host, by plan §19.4's terms (FL-043): each
/// buffer's capacity times its element size, in bytes. Genome parameters
/// are apart from it: the genome quota charges them.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct Footprint {
    /// The population (its columns, genome arena and each organism's index
    /// entries and genome header), the sources and their paths.
    pub state: u64,
    /// The committed and candidate fields, the field step's per-worker
    /// transport scratch and source supports, and the sensor pyramid.
    pub field: u64,
    /// The tick's scratch: rows, decision lanes, demands, grants, packets,
    /// deposits, survivors and deaths, and the controller and sensor
    /// backends' vectors.
    pub scratch: u64,
    /// What a step holds only while it runs: birth requests, births and
    /// rejected births with their mutation records, newborn entrants,
    /// events, the report's deaths and the controller batch's jobs.
    pub staging: u64,
}

impl Footprint {
    /// Every term.
    #[must_use]
    pub fn total(&self) -> u64 {
        total([self.state, self.field, self.scratch, self.staging])
    }
}

/// [`Footprint::staging`] per organism the population can hold. Every list
/// a step fills is reserved for its count before it is filled, so each is
/// charged once: per organism, at most one birth request, its place in the
/// resolution order and in a pause's proposal; a place in both the births
/// and the rejected births, since either may take every request; one boxed
/// genome and at most [`MAXIMUM_CANDIDATES`] candidate rejections, as a
/// birth's record or a rejected birth's (a list grown by pushing to at most
/// that many holds no more); one newborn entrant, and one more while an
/// introduction's are staged; one birth or introduction event, one death in
/// the report and one controller job. Retirement staging holds references
/// with geometric spare capacity and two identity/credit lists while growing
/// or trialling an introduction. A list's minimum capacity of a few elements
/// is a constant the reserve covers.
const STAGING_PER_ORGANISM: u64 = {
    bytes_for::<BirthRequest<'static>>(1)
        + bytes_for::<usize>(1)
        + bytes_for::<OrganismId>(1)
        + bytes_for::<Birth>(1)
        + bytes_for::<RejectedBirth>(1)
        + bytes_for::<Genome>(1)
        + bytes_for::<CandidateRejection>(MAXIMUM_CANDIDATES as usize)
        + 2 * bytes_for::<Entrant>(1)
        + bytes_for::<BirthEvent>(1)
        + bytes_for::<IntroductionEvent>(1)
        + bytes_for::<Death>(1)
        + bytes_for::<ControllerJob<'static>>(1)
        + 2 * bytes_for::<&'static Genome>(1)
        + 2 * bytes_for::<(GenomeId, u64)>(1)
};

/// What the world's field backend did, for run records (FL-031). Not
/// scientific state: no result depends on the backend.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct FieldReport {
    /// The backend serving the world, or `None` for the reference alone.
    pub backend: Option<String>,
    /// Field steps (phase 2) the backend computed.
    pub steps: u64,
    /// Steps the reference redid because the backend met an error: the
    /// reference reproduces that error exactly, or finds none.
    pub reference_steps: u64,
    /// Phase 9 reductions the backend computed (FL-032).
    pub reductions: u64,
    /// Reductions the reference computed because the backend met an error,
    /// with the field, grants and deposits as they were.
    pub reference_reductions: u64,
    /// Phase 10 field checks the backend scanned (FL-032).
    pub checks: u64,
    /// Checks the reference made because the backend met an error, gave a
    /// scan that is not the field's, or failed a cell the reference passes.
    pub reference_checks: u64,
    /// Why the backend stopped serving the world, if it failed.
    pub failure: Option<String>,
}

/// The world's field backend.
#[derive(Debug, Default)]
struct Fields {
    backend: Option<Box<dyn FieldBackend>>,
    report: FieldReport,
}

/// What the world's sensor backend did, for run records (FL-031). Not
/// scientific state: no result depends on the backend.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct SensorReport {
    /// The backend serving the world, or `None` for the reference alone.
    pub backend: Option<String>,
    /// Ticks whose phase 3 samples the backend computed.
    pub ticks: u64,
    /// Ticks the reference sampled because the backend met an error: the
    /// reference reproduces that error exactly, or finds none.
    pub reference_ticks: u64,
    /// Why the backend stopped serving the world, if it failed.
    pub failure: Option<String>,
}

/// The world's sensor backend and the tick's queries and samples.
#[derive(Debug, Default)]
struct Sensors {
    backend: Option<Box<dyn SensorBackend>>,
    report: SensorReport,
    queries: Vec<SensorQuery>,
    samples: Vec<RawSample>,
    /// 34-plane dual-carrier samples (`V2-15`); empty (`0 B`) on 33-plane runs.
    dual_samples: Vec<DualRawSample>,
}

/// What the world's uptake backend did, for run records (FL-031). Not
/// scientific state: no result depends on the backend.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct UptakeReport {
    /// The backend serving the world, or `None` for the reference alone.
    pub backend: Option<String>,
    /// Ticks whose phase 5 demands and grants the backend computed.
    pub ticks: u64,
    /// Ticks the reference computed because the backend met an error: the
    /// reference reproduces that error exactly, or finds none.
    pub reference_ticks: u64,
    /// Why the backend stopped serving the world, if it failed.
    pub failure: Option<String>,
}

/// What the world's settle backend did, for run records (FL-032). Not
/// scientific state: no result depends on the backend.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct SettleReport {
    /// The backend serving the world, or `None` for the reference alone.
    pub backend: Option<String>,
    /// Ticks whose phases 6 and 7 the backend computed.
    pub ticks: u64,
    /// Ticks whose phases 6 and 7, or whose births, the reference computed
    /// because the backend met an error, or gave a settlement the host's
    /// replay refused: the reference reproduces any error exactly, or finds
    /// none.
    pub reference_ticks: u64,
    /// Births whose first candidate's parameters the backend mutated.
    pub mutated: u64,
    /// Why the backend stopped serving the world, if it failed.
    pub failure: Option<String>,
}

/// The world's uptake backend and the host's lists for it.
#[derive(Debug, Default)]
struct Uptake {
    backend: Option<Box<dyn UptakeBackend>>,
    report: UptakeReport,
    work: UptakeWork,
}

/// Reusable host scratch for the GPU-resident fused plain-V1 sensing,
/// controller, and chemistry dot-product pipeline.
#[derive(Debug, Default)]
struct FusedScratch {
    keys: Vec<SensedControllerKey>,
    dynamic: Vec<SensedOrganismDynamic>,
    accel: Vec<[f64; 2]>,
    valid: Vec<u8>,
    chem_cells: Vec<u32>,
    chem_grants: Vec<[f64; 4]>,
    chem_dots_words: Vec<u32>,
}

impl FusedScratch {
    fn clear_storage(&mut self) {
        self.keys = Vec::new();
        self.dynamic = Vec::new();
        self.accel = Vec::new();
        self.valid = Vec::new();
        self.chem_cells = Vec::new();
        self.chem_grants = Vec::new();
        self.chem_dots_words = Vec::new();
    }

    fn allocated_bytes(&self) -> u64 {
        total([
            capacity_bytes(&self.keys),
            capacity_bytes(&self.dynamic),
            capacity_bytes(&self.accel),
            capacity_bytes(&self.valid),
            capacity_bytes(&self.chem_cells),
            capacity_bytes(&self.chem_grants),
            capacity_bytes(&self.chem_dots_words),
        ])
    }
}

/// The world's controller backend and its scratch.
#[derive(Debug, Default)]
struct Controllers {
    backend: Option<Box<dyn ControllerBackend>>,
    report: ControllerReport,
    /// Legacy path: one per due evaluation, in identity order.
    outputs: Vec<Option<RawOutputs>>,
    /// Flat F32 path (`supports_flat_f32`): contiguous row-major F32 inputs.
    flat_inputs_f32: Vec<f32>,
    /// Flat F32 path: per-due-job finiteness flags (`1` = finite, `0` = defer).
    flat_inputs_finite: Vec<u8>,
    /// Flat F32 path: contiguous row-major F32 outputs and validity flags.
    flat_outputs: FlatOutputs,
    /// Fused plain-V1 sensor+controller+chemistry scratch.
    fused: FusedScratch,
}

/// The one organism the world records observations and transactions for
/// (FL-021, plan §14.2) and its newest records. It is not scientific
/// state: no digest, checkpoint or report holds it, and every record in it
/// belongs to `organism`.
#[derive(Debug, Default)]
struct Watch {
    organism: Option<OrganismId>,
    /// Its observation in the newest published step it observed in.
    observed: Option<Sensed>,
    /// Its observation in the newest published step it evaluated in.
    evaluated: Option<Sensed>,
    /// Its pre-evaluation recurrent internal state on the newest published
    /// step it evaluated in (`independent-recurrent-mlp-v1`, FL-054).
    evaluated_state: Option<[f32; MAXIMUM_RECURRENT_STATE_WIDTH]>,
    /// Its `V2-15` dual-carrier trail sensor channels on the newest published
    /// step it evaluated in, when `dual-carrier-trails` is active.
    evaluated_trail: Option<[f64; 4]>,
    /// Its Hippo-YAP crowding sensor `c_den` on the newest published step it
    /// evaluated in (`V2-07`, when `expose_sensor` is active).
    evaluated_crowding: Option<f64>,
    /// Its Notch-Delta neighbor mean `h̄_0` on the newest published step it
    /// evaluated in (`V2-12`, when `notch-delta` is active).
    evaluated_notch_delta: Option<f32>,
    /// Its transactions in its last [`RECENT_STEPS`] published steps,
    /// oldest first. Each step's preparation reserves the room, so
    /// publishing never allocates.
    recent: VecDeque<Transactions>,
}

/// The fewest organisms worth handing to another thread.
const MINIMUM_ROWS_PER_LANE: usize = 128;

/// One organism's state during a candidate tick.
///
/// Compact committed organism metadata held inside [`Working`], omitting the
/// 280-byte `HeldOutput` (already stored in `Scratch::decisions` / `rows`) and
/// fields copied into `Working`'s mutable state. Shrinks `Working` by >2.2×
/// and removes 280-byte `_platform_memmove` copies from `GatherTile`.
#[derive(Debug, Clone, Copy)]
struct CommittedRow {
    id: OrganismId,
    genome: GenomeId,
    parent: Option<OrganismId>,
    lineage: LineageId,
    generation: Generation,
    birth_tick: Tick,
    position: [f64; 2],
    energy: f64,
    phase: u32,
    polarity: [f64; 2],
}

impl CommittedRow {
    #[inline]
    const fn from_organism(organism: &Organism) -> Self {
        Self {
            id: organism.id,
            genome: organism.genome,
            parent: organism.parent,
            lineage: organism.lineage,
            generation: organism.generation,
            birth_tick: organism.birth_tick,
            position: organism.position,
            energy: organism.energy,
            phase: organism.phase,
            polarity: organism.polarity,
        }
    }
}

/// Read-only Phase-3/4 outputs (`held`, `evaluated`, `actions`, `gradients` —
/// ~1.2 KiB per organism) stay in `Scratch::decisions[decision_index]` instead
/// of being copied into `Working`, shrinking `Working` by ~2.7× and eliminating
/// random 1.2 KiB gathers from `decisions` during `GatherTile`.
#[derive(Debug, Clone, Copy)]
struct Working {
    /// Its committed metadata at tick `n` (without the 280-byte `HeldOutput`).
    committed: CommittedRow,
    budget: EnergyBudget,
    vitality: Vitality,
    /// Index into `Scratch::decisions` for this organism's read-only `Decision`.
    decision_index: u32,
    /// `V2-03` basal maintenance multiplier (`1.0` when `senescence` is off).
    basal_multiplier: f64,
    /// `V2-07` post-Phase-1 local crowding count `N_loc` (`0` when off).
    local_crowding: u32,
    position: [f64; 2],
    velocity: [f64; 2],
    cooldown_deadline: Tick,
    secretory_readiness: f32,
    emission_cooldown_deadline: Tick,
    emitted: bool,
    /// Whether Phase 7 produced a [`BirthIntent`] for this organism (the
    /// ~192-byte intent itself is returned out-of-band in step-scoped staging
    /// instead of bloating every `Working` row by ~200 B).
    has_intent: bool,
    /// Exact emission payment settled by phase 7 for this organism, summed in
    /// canonical ascending identity order when dual-carrier trails are active
    /// so `Transfer::Emission` is independent of worker count and tiling.
    emission_paid: f64,
    /// Residual energy captured by `V2-11` viability-floor lysis in Phase 8
    /// `clear_tiny`, handed to `Recycling` without `Flow::TinyReservoir`.
    lysed_residual: f64,
}

impl Working {
    /// This organism's read-only Phase-3/4 [`Decision`].
    #[inline]
    fn decision<'a>(&self, decisions: &'a [Decision]) -> &'a Decision {
        &decisions[self.decision_index as usize]
    }
}

/// A committed world and the operators that advance it.
#[derive(Debug)]
pub struct World {
    config: ValidatedConfig,
    rules: Rules,
    tick: Tick,
    epoch: ResourceEpoch,
    events: u64,
    field: FieldPair,
    population: Population,
    sources: Vec<Source>,
    /// Explicit source edits in increasing identity order. Worlds without
    /// edits retain their original digest and checkpoint bytes.
    source_overrides: Vec<SourceOverride>,
    /// Sparse spatial interventions, independent of power/chemistry edits.
    source_translations: Vec<SourceTranslation>,
    /// Per-source heterogeneous Gaussian kernels (`V2-02`, `oases`); empty
    /// (0 bytes) on `v1` or when `oases` is disabled.
    source_kernels: Vec<SourceKernel>,
    paths: Vec<SeededPath>,
    identities: Identities,
    quota: GenomeQuota,
    ledger: EnergyLedger,
    fault: Option<NumericalFault>,
    scratch: Scratch,
    controllers: Controllers,
    fields: Fields,
    sensors: Sensors,
    uptake: Uptake,
    settle: Settle,
    watch: Watch,
    /// The live population's ancestry while the world traces it (FL-021):
    /// not scientific state, like the watch.
    ancestry: Option<Ancestry>,
    /// What the world's restore held beside it (FL-043): the checkpoint
    /// bytes its reader held, and the window its genome stream read through.
    /// Its admission's `restore` phase. Zero for a world founded, cropped or
    /// otherwise built. Not scientific state, like the watch.
    restored: u64,
}

impl World {
    /// Found a world at tick zero as a validated configuration declares it:
    /// the initial field; `population.initial_count` founders with
    /// identities, genomes and lineages `0, 1, …`, uniform positions, zero
    /// velocity and history, the initial energy, birth tick zero, cooldown
    /// deadline `⌈cooldown/Δt⌉`, invalid held outputs and stable phases (A.3
    /// item 1); and the sources at their seeded centers and paths.
    ///
    /// # Errors
    /// [`CoreError::UnknownAlgorithm`] for a backend, determinism class,
    /// fault policy, capacity policy, initialization or source family this
    /// module does not implement; [`CoreError::MissingCapability`] for
    /// automatic reseeding; and the errors of the operators' constructors,
    /// the founders' genomes and the population's admission.
    pub fn found(
        config: &ValidatedConfig,
        arrangement: Arrangement,
        profile: NumericalProfile,
    ) -> Result<Self, CoreError> {
        let workers = workers(config.config().execution.cpu_workers)?;
        Self::found_on(config, arrangement, profile, workers)
    }

    /// [`World::found`] with the founders made on `workers` threads, the
    /// world then using that many as [`World::set_cpu_workers`] leaves it
    /// (FL-034: a hundred thousand founders take seconds on one). No result
    /// depends on the count: identities and genome buffers are issued in
    /// identity order on this thread, every other founder value is a
    /// function of the world seed and the founder's stable identity
    /// ([`flife_genome::founder()`]), the founders are admitted in identity
    /// order, and the error returned is the first in identity order, as a
    /// single thread would report it.
    ///
    /// # Errors
    /// As [`World::found`], and [`World::set_cpu_workers`]'s.
    pub fn found_on(
        config: &ValidatedConfig,
        arrangement: Arrangement,
        profile: NumericalProfile,
        workers: NonZeroUsize,
    ) -> Result<Self, CoreError> {
        let rules = Rules::from_config(config, profile)?;
        let model = config.config();
        let limits = BufferLimits::host();
        let (initial, _) = FieldState::initial(config, &limits)?;
        let mut next = FieldState::zeroed_with_planes(rules.grid, initial.planes(), &limits)?;
        if let Some(vascular) = rules.v2.vascular() {
            next.enable_vascular(vascular.initial_conductance(), &limits)?;
        }
        let field = FieldPair::from_states(initial, next)?;

        let mut quota = GenomeQuota::from_config(config)?;
        let mut identities = Identities {
            organisms: IdSequence::starting_at(0),
            genomes: IdSequence::starting_at(0),
        };
        let mut population = Population::from_config(arrangement, config)?;
        let count =
            usize::try_from(model.population.initial_count).map_err(|_| CoreError::Overflow {
                quantity: "population.initial_count",
            })?;
        let mut entrants = Vec::new();
        entrants
            .try_reserve_exact(count)
            .map_err(|_| CoreError::AllocationFailed {
                buffer: "founders",
                bytes: u64::try_from(count.saturating_mul(size_of::<Entrant>()))
                    .unwrap_or(u64::MAX),
            })?;
        let founding = Founding {
            scale: initial_scale(config),
            energy: model.population.initial_energy,
            cooldown_deadline: Tick::new(0).checked_add(config.report().cooldown_ticks)?,
        };
        let seeds = seeds(&rules, &mut identities, &mut quota, count)?;
        grow_founders(&rules, &founding, seeds, workers, &mut entrants)?;
        population.admit(&mut entrants)?;

        let sources = initial_sources(config, &rules)?;
        let source_kernels = initial_source_kernels(&rules, &sources)?;
        let mut paths = Vec::new();
        for index in 0..model.sources.count {
            let id = SourceId::new(index);
            paths.push(SeededPath::start(
                &rules.rng,
                &rules.grid,
                id,
                model.sources.path_speed,
                config.report().source_segment_ticks,
                rules.step,
            )?);
        }

        let holdings = Holdings::new(field.current().energy_total(), organism_total(&population))?;
        let ledger = EnergyLedger::new(holdings, profile.residual);
        let scratch = Scratch::new(config, &rules, sources.len(), &source_kernels)?;
        let mut world = Self {
            config: config.clone(),
            rules,
            tick: Tick::new(0),
            epoch: ResourceEpoch::new(0),
            events: 0,
            field,
            population,
            sources,
            source_overrides: Vec::new(),
            source_translations: Vec::new(),
            source_kernels,
            paths,
            identities,
            quota,
            ledger,
            fault: None,
            scratch,
            controllers: Controllers::default(),
            fields: Fields::default(),
            sensors: Sensors::default(),
            uptake: Uptake::default(),
            settle: Settle::default(),
            watch: Watch::default(),
            ancestry: None,
            restored: 0,
        };
        if world.cpu_workers() != workers.get() {
            world.set_cpu_workers(workers)?;
        }
        Ok(world)
    }

    /// The committed tick.
    #[must_use]
    pub const fn tick(&self) -> Tick {
        self.tick
    }

    /// The validated effective configuration of this world.
    #[must_use]
    pub const fn config(&self) -> &ValidatedConfig {
        &self.config
    }

    /// Apply admitted parameter or scientific-control changes to a checkpoint before
    /// founding a new branch session. Returns the changed keys in lexical
    /// order; see [`flife_core::branch_config_changes`] for the explicit
    /// compatible model families and [`flife_core::BRANCH_PARAMETER_KEYS`]
    /// for the rate keys.
    ///
    /// Builds every derived rule before publication. No physical state,
    /// genome, identity, held action, recurrent state, source path, ledger,
    /// epoch or event cursor changes. The scientific state digest therefore
    /// stays equal at the fork; the effective configuration hash records
    /// the changed rules, which apply from the next tick. The caller must
    /// bind a new session and command-book revision to this configuration.
    /// Entering frozen-decisions holds the current held raw outputs,
    /// including the neural outputs a chemistry-only world decoded as
    /// zero actions. Invalid outputs get their normal first evaluation.
    /// Leaving frozen or shuffled decisions retains held raw outputs until
    /// the next normal due evaluation. A model change clears only the
    /// observer's cached evaluation trace, whose old-model interpretation
    /// may no longer hold; watching and transaction history continue.
    ///
    /// # Errors
    /// [`CoreError::StateConflict`] for a stopped world or a change outside
    /// the admitted parameter set. Rule-construction errors leave both the
    /// current configuration and rules untouched.
    pub fn reconfigure_branch(
        &mut self,
        config: &ValidatedConfig,
    ) -> Result<Vec<String>, CoreError> {
        if self.fault.is_some() {
            return Err(CoreError::StateConflict {
                operation: "reconfigure branch",
                detail: "a stopped world cannot found a resumable branch".into(),
            });
        }
        let changed = flife_core::branch_config_changes(&self.config, config)?;
        if changed.is_empty() {
            return Ok(changed);
        }
        let rules = Rules::from_config(config, self.rules.profile)?;
        let model_changed = self.config.config().model != config.config().model;
        let config = config.clone();
        self.rules = rules;
        self.config = config;
        if model_changed {
            // An old frozen/permuted action vector is valid inherited
            // state, but is not necessarily the recipient's own output.
            // Do not validate that old trace under the new model. The
            // next due evaluation records its own complete trace again.
            self.watch.evaluated = None;
            self.watch.evaluated_state = None;
            self.watch.evaluated_trail = None;
            self.watch.evaluated_crowding = None;
            self.watch.evaluated_notch_delta = None;
        }
        Ok(changed)
    }

    /// The numerical profile the world is checked against.
    #[must_use]
    pub const fn profile(&self) -> NumericalProfile {
        self.rules.profile
    }

    /// The committed resource epoch: zero at founding, one more at every
    /// publication.
    #[must_use]
    pub const fn epoch(&self) -> ResourceEpoch {
        self.epoch
    }

    /// How many threads the field step and phases 3 and 4 use: `[execution]
    /// cpu_workers` unless [`World::set_cpu_workers`] changed it.
    #[must_use]
    pub fn cpu_workers(&self) -> usize {
        self.scratch.lanes.len()
    }

    /// Use `workers` threads for the field step and phases 3 and 4 from the
    /// next tick. No result depends on the count: field planes are
    /// transported and deposited independently, each organism's decision
    /// reads only committed state, and decisions are gathered in identity
    /// order.
    ///
    /// # Errors
    /// [`CoreError::AllocationFailed`] if the lanes cannot be reserved; the
    /// count is then unchanged.
    pub fn set_cpu_workers(&mut self, workers: NonZeroUsize) -> Result<(), CoreError> {
        let old_workers = NonZeroUsize::new(self.scratch.lanes.len()).unwrap_or(NonZeroUsize::MIN);
        let target = workers.get();
        let legacy_batched = self
            .controllers
            .backend
            .as_deref()
            .is_some_and(|backend| !backend.supports_flat_f32());
        let capacity = capacity_of(&self.rules)?;
        let old_use_tiles = uses_settle_tiles(
            old_workers.get(),
            &self.rules,
            capacity,
            self.settle.backend.is_some(),
        );
        let use_tiles =
            uses_settle_tiles(target, &self.rules, capacity, self.settle.backend.is_some());
        self.scratch.field.set_workers(workers)?;
        let mut added = Vec::new();
        for _ in self.scratch.lanes.len()..target {
            match lane(&self.rules) {
                Ok(entry) => added.push(entry),
                Err(error) => {
                    let _ = self.scratch.field.set_workers(old_workers);
                    return Err(error);
                }
            }
        }
        // When switching onto `settle_tiles`, reserve tiles BEFORE mutating
        // `lanes` so an allocation failure leaves worker count and lanes intact.
        if use_tiles
            && let Err(error) = fit_settle_tiles(
                &mut self.scratch.settle_tiles,
                target,
                &self.rules,
                capacity,
                self.settle.backend.is_some(),
            )
        {
            let _ = self.scratch.field.set_workers(old_workers);
            let _ = fit_settle_tiles(
                &mut self.scratch.settle_tiles,
                old_workers.get(),
                &self.rules,
                capacity,
                self.settle.backend.is_some(),
            );
            return Err(error);
        }
        let lanes = &mut self.scratch.lanes;
        let old_len = lanes.len();
        if target > old_len && lanes.try_reserve_exact(target - old_len).is_err() {
            let _ = self.scratch.field.set_workers(old_workers);
            let _ = fit_settle_tiles(
                &mut self.scratch.settle_tiles,
                old_workers.get(),
                &self.rules,
                capacity,
                self.settle.backend.is_some(),
            );
            return Err(CoreError::AllocationFailed {
                buffer: "decision lanes",
                bytes: bytes_for::<DecisionLane>(target),
            });
        }
        // Hold any trimmed lanes until `fit_lanes` succeeds so an OOM while
        // resizing per-lane buffers restores `lanes`, `field`, and
        // `settle_tiles` without shrinking `lanes` capacity or losing workers.
        let removed = if target < old_len {
            lanes.split_off(target)
        } else {
            lanes.extend(added);
            Vec::new()
        };
        // A lane's share of the rows follows the count (FL-043). Only legacy
        // non-flat-F32 backends use per-lane `observed` / `controller_inputs`.
        if let Err(error) = fit_lanes(lanes, &self.rules, capacity, legacy_batched, !use_tiles) {
            if target < old_len {
                lanes.extend(removed);
            } else {
                lanes.truncate(old_len);
                lanes.shrink_to(old_len);
            }
            let _ = fit_lanes(lanes, &self.rules, capacity, legacy_batched, !old_use_tiles);
            let _ = self.scratch.field.set_workers(old_workers);
            let _ = fit_settle_tiles(
                &mut self.scratch.settle_tiles,
                old_workers.get(),
                &self.rules,
                capacity,
                self.settle.backend.is_some(),
            );
            return Err(error);
        }
        drop(removed);
        lanes.shrink_to(target);
        if !use_tiles {
            fit_settle_tiles(
                &mut self.scratch.settle_tiles,
                target,
                &self.rules,
                capacity,
                self.settle.backend.is_some(),
            )?;
        }
        Ok(())
    }

    /// Evaluate due controllers in one batch on `backend` from the next
    /// tick, or on the reference alone with `None`. No result depends on
    /// it: a backend returns the reference's outputs bit for bit and defers
    /// what it cannot reproduce, and the reference evaluates those
    /// ([`flife_neural::backend`]). A backend that fails is dropped, and
    /// [`World::controller_report`] says why.
    ///
    /// Installing a backend reserves only the batched path's lists it actually
    /// uses for the population's capacity (FL-043): compact flat-F32 buffers
    /// ([`World::flat_f32_batched_bytes`]) when `backend.supports_flat_f32()`,
    /// or legacy `RawOutputs` and per-lane `Observation` buffers
    /// ([`World::batched_bytes`]) otherwise. If the host refuses them, the
    /// backend is not installed, and the report says why.
    pub fn set_controller_backend(&mut self, backend: Option<Box<dyn ControllerBackend>>) {
        let reserved = match backend.as_deref() {
            Some(device) => {
                let flat_f32 = device.supports_flat_f32();
                let fused_sensed = flat_f32
                    && device.supports_fused_sensed_v1()
                    && device.prefers_cpu_overlap()
                    && self.scratch.lanes.len() >= 2
                    && !self.scratch.settle_tiles.is_empty()
                    && self.population.len() >= SPATIAL_PASS1_MIN_ROWS
                    && self.rules.grid.cell_count() >= SPATIAL_PASS1_MIN_CELLS
                    && self.rules.interval == 1
                    && self.rules.v2.feature_bitmask() == 0
                    && self.rules.contact.is_none()
                    && self.rules.recurrent_state_width == 0
                    && !self.rules.variant.decides_from_zero()
                    && matches!(self.rules.exchange, ExchangeKernel::GridCicV1)
                    && grid_supports_fused_sensed(&self.rules.grid, self.scratch.pyramid.levels());
                let fused_chem = fused_sensed && device.supports_fused_chemistry_dots_v1();
                capacity_of(&self.rules)
                    .and_then(|rows| self.reserve_batched(rows, flat_f32, fused_sensed, fused_chem))
            }
            None => {
                self.release_batched();
                Ok(())
            }
        };
        let controllers = &mut self.controllers;
        controllers.report.backend = backend.as_ref().map(|backend| backend.describe());
        controllers.report.failure = None;
        if let Err(error) = reserved {
            controllers.report.failure = Some(error.to_string());
            controllers.backend = None;
            self.release_batched();
            return;
        }
        controllers.backend = backend.map(|mut backend| {
            backend.forget();
            backend
        });
    }

    /// Reserve the batched path's lists for `rows` rows: either compact
    /// flat-F32 staging/output buffers (`flat_f32 == true`, freeing legacy
    /// `outputs` and per-lane `observed` / `controller_inputs`) or legacy
    /// `RawOutputs` + per-lane observations (`flat_f32 == false`, freeing
    /// flat-F32 buffers). Never disturbs lane settle buffers or `settle_tiles`.
    fn reserve_batched(
        &mut self,
        rows: usize,
        flat_f32: bool,
        fused_sensed: bool,
        fused_chem: bool,
    ) -> Result<(), CoreError> {
        if flat_f32 {
            let input_width = self.rules.v2.sensors().input_width();
            let raw_output_width = self.rules.v2.actions().raw_output_width();
            let flat_out = rows
                .checked_mul(raw_output_width)
                .ok_or(CoreError::Overflow {
                    quantity: "flat controller outputs",
                })?;
            let controllers = &mut self.controllers;
            controllers.outputs = Vec::new();
            if fused_sensed {
                controllers.flat_inputs_f32 = Vec::new();
                controllers.flat_inputs_finite = Vec::new();
                fit(
                    &mut controllers.fused.keys,
                    rows,
                    "fused sensed controller keys",
                )?;
                fit(
                    &mut controllers.fused.dynamic,
                    rows,
                    "fused sensed dynamic state",
                )?;
                fit(
                    &mut controllers.fused.accel,
                    rows,
                    "fused sensed accelerations",
                )?;
                fit(
                    &mut controllers.fused.valid,
                    rows,
                    "fused sensed valid flags",
                )?;
                if fused_chem {
                    let cell_words = rows.checked_mul(FUSED_CHEMISTRY_CELL_WORDS).ok_or(
                        CoreError::Overflow {
                            quantity: "fused chemistry cells",
                        },
                    )?;
                    let dot_words =
                        rows.checked_mul(FUSED_CHEMISTRY_DOT_WORDS)
                            .ok_or(CoreError::Overflow {
                                quantity: "fused chemistry dots",
                            })?;
                    fit(
                        &mut controllers.fused.chem_cells,
                        cell_words,
                        "fused chemistry cells",
                    )?;
                    fit(
                        &mut controllers.fused.chem_grants,
                        rows,
                        "fused chemistry grants",
                    )?;
                    fit(
                        &mut controllers.fused.chem_dots_words,
                        dot_words,
                        "fused chemistry dots",
                    )?;
                } else {
                    controllers.fused.chem_cells = Vec::new();
                    controllers.fused.chem_grants = Vec::new();
                    controllers.fused.chem_dots_words = Vec::new();
                }
            } else {
                let flat_in = rows.checked_mul(input_width).ok_or(CoreError::Overflow {
                    quantity: "flat controller inputs",
                })?;
                controllers.fused.clear_storage();
                fit(
                    &mut controllers.flat_inputs_f32,
                    flat_in,
                    "flat controller inputs",
                )?;
                fit(
                    &mut controllers.flat_inputs_finite,
                    rows,
                    "flat controller input flags",
                )?;
            }
            fit(
                &mut controllers.flat_outputs.values,
                flat_out,
                "flat controller outputs",
            )?;
            fit(
                &mut controllers.flat_outputs.valid,
                rows,
                "flat controller valid flags",
            )?;
            controllers.flat_outputs.output_width = 0;
            fit_lane_batched(&mut self.scratch.lanes, &self.rules, rows, false)
        } else {
            let controllers = &mut self.controllers;
            controllers.flat_inputs_f32 = Vec::new();
            controllers.flat_inputs_finite = Vec::new();
            controllers.fused.clear_storage();
            controllers.flat_outputs = FlatOutputs::default();
            fit(&mut controllers.outputs, rows, "controller outputs")?;
            fit_lane_batched(&mut self.scratch.lanes, &self.rules, rows, true)
        }
    }

    /// Release the batched path's lists.
    fn release_batched(&mut self) {
        self.controllers.outputs = Vec::new();
        self.controllers.flat_inputs_f32 = Vec::new();
        self.controllers.flat_inputs_finite = Vec::new();
        self.controllers.fused.clear_storage();
        self.controllers.flat_outputs = FlatOutputs::default();
        for lane in &mut self.scratch.lanes {
            lane.observed = Vec::new();
            lane.controller_inputs = Vec::new();
        }
    }

    /// What the controller backend has done so far.
    #[must_use]
    pub const fn controller_report(&self) -> &ControllerReport {
        &self.controllers.report
    }

    /// Run phase 2 (transport and the external sources) on `backend` from
    /// the next tick, or on the reference alone with `None` (FL-031). No
    /// result depends on it: a backend writes the reference's candidate and
    /// report bit for bit ([`FieldBackend`]), and any error it meets hands
    /// the step to the reference. A backend that fails where the reference
    /// does not is dropped, and [`World::field_report`] says why.
    pub fn set_field_backend(&mut self, backend: Option<Box<dyn FieldBackend>>) {
        let fields = &mut self.fields;
        fields.report.backend = backend.as_ref().map(|backend| backend.describe());
        fields.report.failure = None;
        fields.backend = backend;
    }

    /// What the field backend has done so far.
    #[must_use]
    pub const fn field_report(&self) -> &FieldReport {
        &self.fields.report
    }

    /// Sample phase 3's sensor pyramid on `backend` from the next tick, or
    /// on the reference alone with `None` (FL-031). No result depends on it:
    /// a backend returns the reference's raw samples bit for bit
    /// ([`SensorBackend`]), and any error it meets hands the tick's sampling
    /// to the reference. A backend that fails where the reference does not
    /// is dropped, and [`World::sensor_report`] says why.
    ///
    /// Installing a backend reserves its queries and samples for the
    /// population's capacity (FL-043). If the host refuses them, the backend
    /// is not installed, and the report says why.
    pub fn set_sensor_backend(&mut self, backend: Option<Box<dyn SensorBackend>>) {
        let rows = if backend.is_some() {
            capacity_of(&self.rules)
        } else {
            Ok(0)
        };
        let dual_carrier = self.rules.v2.dual_carrier().is_some();
        let sensors = &mut self.sensors;
        sensors.report.backend = backend.as_ref().map(|backend| backend.describe());
        sensors.report.failure = None;
        let reserved = rows.and_then(|rows| {
            fit(&mut sensors.queries, rows, "sensor queries")?;
            if dual_carrier {
                sensors.samples = Vec::new();
                fit(
                    &mut sensors.dual_samples,
                    rows,
                    "dual-carrier sensor samples",
                )
            } else {
                sensors.dual_samples = Vec::new();
                fit(&mut sensors.samples, rows, "sensor samples")
            }
        });
        if let Err(error) = reserved {
            sensors.report.failure = Some(error.to_string());
            sensors.queries = Vec::new();
            sensors.samples = Vec::new();
            sensors.dual_samples = Vec::new();
            sensors.backend = None;
            return;
        }
        sensors.backend = backend;
    }

    /// What the sensor backend has done so far.
    #[must_use]
    pub const fn sensor_report(&self) -> &SensorReport {
        &self.sensors.report
    }

    /// Compute phase 5's demands and grants on `backend` from the next
    /// tick, or on the reference alone with `None` (FL-031). No result
    /// depends on it: a backend returns the reference's densities, requests,
    /// cell demands and quanta bit for bit ([`UptakeBackend`]), the host
    /// refuses a cell whose quanta do not sum to its grant, and any error
    /// hands the tick's phase 5 to the reference. A backend that fails where
    /// the reference does not is dropped, and [`World::uptake_report`] says
    /// why.
    ///
    /// Installing a backend reserves its lists for the population's
    /// capacity on this grid (FL-043). If the host refuses them, the backend
    /// is not installed, and the report says why.
    pub fn set_uptake_backend(&mut self, backend: Option<Box<dyn UptakeBackend>>) {
        let uptake = &mut self.uptake;
        uptake.report.backend = backend.as_ref().map(|backend| backend.describe());
        uptake.report.failure = None;
        uptake.work = UptakeWork::new();
        uptake.backend = None;
        if backend.is_none() {
            return;
        }
        let grid = &self.rules.grid;
        let reserved = capacity_of(&self.rules).and_then(|rows| {
            let cells = usize::try_from(grid.cell_count()).map_err(|_| CoreError::Overflow {
                quantity: "field cells",
            })?;
            uptake.work.reserve(rows, cells)
        });
        if let Err(error) = reserved {
            uptake.report.failure = Some(error.to_string());
            uptake.work = UptakeWork::new();
            return;
        }
        uptake.backend = backend;
    }

    /// What the uptake backend has done so far.
    #[must_use]
    pub const fn uptake_report(&self) -> &UptakeReport {
        &self.uptake.report
    }

    /// Compute phase 6's chemistry, maintenance, motion and emission on
    /// `backend` from the next tick, or on the reference alone with `None`
    /// (FL-032). No result depends on it: the host composes the backend's
    /// settlements with the reference's own stage order, exhaustion checks,
    /// ledger flows and reproduction proposal, replays every payment on its
    /// own budgets and refuses a settlement that differs from them by a
    /// bit, and stages each deposit's split through its checks
    /// ([`SettleBackend`]). Any error leaves every organism as it was and
    /// hands the tick's phase 6 to the reference. A backend that fails
    /// where the reference does not is dropped, and
    /// [`World::settle_report`] says why.
    ///
    /// Installing a backend reserves the host's lists for the population's
    /// capacity (FL-043). If the host refuses them, the backend is not
    /// installed, and the report says why.
    pub fn set_settle_backend(&mut self, backend: Option<Box<dyn SettleBackend>>) {
        let legacy_batched = self
            .controllers
            .backend
            .as_deref()
            .is_some_and(|ctrl| !ctrl.supports_flat_f32());
        let workers = self.scratch.lanes.len();
        self.settle.report.backend = backend.as_ref().map(|backend| backend.describe());
        self.settle.report.failure = None;
        self.settle.work = settle::SettleWork::default();
        self.settle.backend = None;
        if backend.is_none() {
            if let Ok(capacity) = capacity_of(&self.rules) {
                let use_tiles = uses_settle_tiles(workers, &self.rules, capacity, false);
                if fit_settle_tiles(
                    &mut self.scratch.settle_tiles,
                    workers,
                    &self.rules,
                    capacity,
                    false,
                )
                .is_ok()
                {
                    let _ = fit_lanes(
                        &mut self.scratch.lanes,
                        &self.rules,
                        capacity,
                        legacy_batched,
                        !use_tiles,
                    );
                }
            }
            return;
        }
        let prepared = capacity_of(&self.rules).and_then(|rows| {
            self.settle
                .work
                .reserve(rows, self.rules.v2.needs_motion_v2())?;
            fit_lanes(
                &mut self.scratch.lanes,
                &self.rules,
                rows,
                legacy_batched,
                true,
            )?;
            fit_settle_tiles(
                &mut self.scratch.settle_tiles,
                workers,
                &self.rules,
                rows,
                true,
            )
        });
        if let Err(error) = prepared {
            self.settle.report.failure = Some(error.to_string());
            self.settle.work = settle::SettleWork::default();
            if let Ok(capacity) = capacity_of(&self.rules) {
                let use_tiles = uses_settle_tiles(workers, &self.rules, capacity, false);
                if fit_settle_tiles(
                    &mut self.scratch.settle_tiles,
                    workers,
                    &self.rules,
                    capacity,
                    false,
                )
                .is_ok()
                {
                    let _ = fit_lanes(
                        &mut self.scratch.lanes,
                        &self.rules,
                        capacity,
                        legacy_batched,
                        !use_tiles,
                    );
                }
            }
            return;
        }
        self.settle.backend = backend;
    }

    /// What the settle backend has done so far.
    #[must_use]
    pub const fn settle_report(&self) -> &SettleReport {
        &self.settle.report
    }

    /// The event cursor: births and deaths published so far.
    #[must_use]
    pub const fn events(&self) -> u64 {
        self.events
    }

    /// The timestep.
    #[must_use]
    pub const fn step_size(&self) -> TimeStep {
        self.rules.step
    }

    /// The speed limit (`chemistry.maximum_speed`): no organism moves
    /// farther than `Δt` times it in one tick (§5.4). Render epochs carry it
    /// so a viewer can tell whether a skipped-epoch gap is unambiguous
    /// (§13.5, C.15).
    #[must_use]
    pub const fn maximum_speed(&self) -> f64 {
        self.rules.motion.maximum_speed()
    }

    /// The least energy an organism attempts a birth with
    /// (`reproduction.minimum_parent_energy_before_attempt`). Render epochs
    /// carry it as the scale of the lineage-energy colour mapping (FL-019).
    #[must_use]
    pub const fn minimum_attempt_energy(&self) -> f64 {
        self.rules.reproduction.rules().minimum_attempt_energy
    }

    /// The run's bounds on heritable traits and parameters.
    #[must_use]
    pub const fn trait_limits(&self) -> &TraitLimits {
        &self.rules.limits
    }

    /// The committed field.
    #[must_use]
    pub const fn field(&self) -> &FieldState {
        self.field.current()
    }

    /// The run's organism-field exchange kernel (`grid-cic-v1` or
    /// `fixed-world-gaussian-v1`, FL-053).
    #[must_use]
    pub const fn exchange_kernel(&self) -> ExchangeKernel {
        self.rules.exchange
    }

    /// Recurrent internal state width `S` (`0` for `independent-dense-mlp-v1`,
    /// `1..=16` for `independent-recurrent-mlp-v1` / `epigenetic-recurrence`,
    /// FL-054, V2-01).
    #[must_use]
    pub const fn recurrent_state_width(&self) -> usize {
        self.rules.recurrent_state_width
    }

    /// Resolved `field-ecology-v2` rules and sensor/action ABI layouts (V2-01).
    #[must_use]
    pub const fn v2_rules(&self) -> &V2Rules {
        &self.rules.v2
    }

    /// The live population.
    #[must_use]
    pub const fn population(&self) -> &Population {
        &self.population
    }

    /// Whether `V2-08` (`pcp-polarity`) is active on this world.
    #[must_use]
    pub const fn tracks_polarity(&self) -> bool {
        self.rules.v2.polarity().is_some()
    }

    /// Whether `V2-13` (`cadherin-4d`) is active on this world.
    #[must_use]
    pub const fn tracks_cadherin(&self) -> bool {
        self.rules.v2.cadherin().is_some()
    }

    /// One live organism's decoupled 4-D cadherin traits (`V2-13`), or `None`
    /// when `cadherin-4d` is disabled or `id` is not alive (`INV-09` pure
    /// read-only seam for `flife inspect`).
    #[must_use]
    pub fn cadherin_traits(&self, id: OrganismId) -> Option<CadherinTraits> {
        if !self.tracks_cadherin() {
            return None;
        }
        self.population
            .genome(id)
            .and_then(|genome| genome.traits().cadherin_traits())
    }

    /// Live unit apical-basal polarity vectors `p_i ∈ S^1` in ascending
    /// identity order when `V2-08` (`pcp-polarity`) is active; `None` when
    /// disabled (`INV-09` pure read-only seam for `V2-16` / `Epoch::polarities`).
    #[must_use]
    pub fn polarities(&self) -> Option<Vec<[f64; 2]>> {
        self.rules.v2.polarity().map(|_| {
            self.population
                .iter()
                .map(|organism| organism.polarity)
                .collect()
        })
    }

    /// Live primary recurrent cell states `h_0 ∈ [-1, 1]` in ascending
    /// identity order when recurrent state (`epigenetic-recurrence` or
    /// `independent-recurrent-mlp-v1`) is active (`recurrent_state_width > 0`);
    /// `None` for stateless worlds (`INV-09` pure read-only seam for `V2-16` /
    /// `Epoch::cell_states`).
    #[must_use]
    pub fn cell_states(&self) -> Option<Vec<f32>> {
        (self.rules.recurrent_state_width > 0).then(|| {
            self.population
                .iter()
                .map(|organism| {
                    organism
                        .held
                        .recurrent_state()
                        .first()
                        .copied()
                        .unwrap_or(0.0)
                })
                .collect()
        })
    }

    /// Effective metabolic affinity `a_eff(h_0)` of live organism `id` at the
    /// committed tick (`INV-09` pure read-only seam for `LocalChemistry`,
    /// `flife inspect`, and `ColorMapping::Affinity`), or `None` when `id` is
    /// not alive.
    ///
    /// # Errors
    /// [`CoreError::StateConflict`] if `id`'s genome is missing; otherwise as
    /// [`effective_affinity`].
    pub fn effective_affinity(&self, id: OrganismId) -> Result<Option<[f64; CHANNELS]>, CoreError> {
        let Some(organism) = self.population.get(id) else {
            return Ok(None);
        };
        let genome = self
            .population
            .genome(id)
            .ok_or_else(|| CoreError::StateConflict {
                operation: "effective affinity",
                detail: format!("{id} has no genome"),
            })?;
        let h0 = organism.held.recurrent_state_array()[0];
        effective_affinity(
            genome.traits(),
            h0,
            &self.rules.v2,
            self.rules.chemistry.affinity_norm_limit(),
        )
        .map(Some)
    }

    /// How many controller topologies the run's catalog defines.
    #[must_use]
    pub fn topology_count(&self) -> usize {
        self.rules.catalog.len()
    }

    /// What the world holds on the host now (FL-043, plan §19.4): see
    /// [`Footprint`]. Its staging is zero; a step holds that only while it
    /// runs.
    #[must_use]
    pub fn allocated(&self) -> Footprint {
        Footprint {
            state: self.state_bytes(self.population.allocated_bytes()),
            field: self.field_bytes(),
            scratch: self.scratch_bytes(),
            staging: 0,
        }
    }

    /// What the world holds on the host now with its genomes' parameters:
    /// [`World::allocated`]'s terms and what its genome quota has allocated
    /// (FL-042, FL-043). A world that never steps, such as a transplant's
    /// restored package, holds no more; it is that world's term in
    /// [`World::admit_memory_beside`].
    #[must_use]
    pub fn held_bytes(&self) -> u64 {
        self.allocated()
            .total()
            .saturating_add(self.quota.allocated_bytes())
    }

    /// What this world's restore ([`World::read_checkpoint`]) held beside
    /// it: the bytes its checkpoint reader held (the whole container, or all
    /// but a streamed genome chunk) and the genome stream's window. Zero for
    /// a world founded, cropped or otherwise built (FL-043).
    #[must_use]
    pub const fn restored_bytes(&self) -> u64 {
        self.restored
    }

    /// The most the world holds on the host while its population stays
    /// within its capacity (FL-043, plan §19.4). Its buffers count as they
    /// are reserved: the population's columns, and the tick's per-organism
    /// lists, are reserved for `population.maximum_count` when the world is
    /// founded, its workers set or a backend installed, and filling them
    /// never allocates. The genome arena and each organism's index entries
    /// count at their bounds for a full population of the catalog's members,
    /// and a step's staging at [`Footprint::staging`]'s charge for every
    /// organism.
    #[must_use]
    pub fn footprint(&self) -> Footprint {
        let organisms = self.population.capacity();
        Footprint {
            state: total([
                self.state_bytes(self.population.bound_bytes(self.rules.catalog.len())),
                bytes_for::<SourceOverride>(self.sources.len())
                    .saturating_sub(capacity_bytes(&self.source_overrides)),
                bytes_for::<SourceTranslation>(self.sources.len())
                    .saturating_sub(capacity_bytes(&self.source_translations)),
            ]),
            field: self.field_bytes(),
            scratch: self.scratch_bytes(),
            staging: total([
                (organisms as u64).saturating_mul(STAGING_PER_ORGANISM),
                bytes_for::<SourceOverride>(self.sources.len()),
                bytes_for::<SourceTranslation>(self.sources.len()),
            ]),
        }
    }

    /// What installing a legacy (non-flat-F32) controller backend reserves on
    /// top of [`World::footprint`] (FL-043): its `RawOutputs` list for the
    /// population's capacity, and each lane's `Observation` (plus expanded
    /// input vectors when the controller layout exceeds `SENSOR_WIDTH`) for
    /// the most rows it can take.
    #[must_use]
    pub fn batched_bytes(&self) -> u64 {
        let organisms = self.population.capacity();
        let lanes = self.scratch.lanes.len();
        let rows = lane_rows(organisms, lanes);
        let input_width = self.rules.v2.sensors().input_width();
        let expanded = if input_width > SENSOR_WIDTH {
            bytes_for::<[f64; MAX_SENSOR_WIDTH]>(rows).saturating_mul(lanes as u64)
        } else {
            0
        };
        total([
            bytes_for::<Option<RawOutputs>>(organisms),
            bytes_for::<Observation>(rows).saturating_mul(lanes as u64),
            expanded,
        ])
    }

    /// What installing a flat-F32 controller backend
    /// (`ControllerBackend::supports_flat_f32() == true`, such as `CpuBackend`
    /// or `MetalBackend`) reserves on top of [`World::footprint`] (FL-043):
    /// contiguous F32 inputs, input-finiteness flags, and `FlatOutputs` for
    /// the population's capacity (omitting the unused legacy `RawOutputs` and
    /// per-lane `Observation` buffers).
    #[must_use]
    pub fn flat_f32_batched_bytes(&self) -> u64 {
        let organisms = self.population.capacity();
        let input_width = self.rules.v2.sensors().input_width();
        let raw_output_width = self.rules.v2.actions().raw_output_width();
        total([
            bytes_for::<f32>(organisms.saturating_mul(input_width)),
            bytes_for::<u8>(organisms),
            bytes_for::<f32>(organisms.saturating_mul(raw_output_width)),
            bytes_for::<u8>(organisms),
        ])
    }

    fn state_bytes(&self, population: u64) -> u64 {
        total([
            population,
            capacity_bytes(&self.sources),
            capacity_bytes(&self.source_overrides),
            capacity_bytes(&self.source_translations),
            capacity_bytes(&self.source_kernels),
            capacity_bytes(&self.paths),
            // Reserved whole when tracing begins (FL-021).
            self.ancestry.as_ref().map_or(0, Ancestry::bytes),
        ])
    }

    fn field_bytes(&self) -> u64 {
        total([
            self.field.allocated_bytes(),
            self.scratch.field.allocated_bytes(),
            self.scratch.pyramid.allocated_bytes(),
        ])
    }

    fn scratch_bytes(&self) -> u64 {
        let scratch = &self.scratch;
        let lanes = scratch.lanes.iter().map(|lane| {
            total([
                lane.controller.allocated_bytes(),
                lane.exchange.allocated_bytes(),
                capacity_bytes(&lane.observed),
                capacity_bytes(&lane.trail_gradients),
                capacity_bytes(&lane.controller_inputs),
                capacity_bytes(&lane.packets),
                lane.flows.allocated_bytes(),
                lane.emissions.allocated_bytes(),
                lane.trail_emissions
                    .as_ref()
                    .map_or(0, Deposits::allocated_bytes),
                lane.byproducts
                    .as_ref()
                    .map_or(0, Deposits::allocated_bytes),
            ])
        });
        total(
            [
                capacity_bytes(&scratch.rows),
                capacity_bytes(&scratch.decisions),
                capacity_bytes(&scratch.trail_gradients),
                capacity_bytes(&scratch.spatial_rows),
                capacity_bytes(&scratch.row_to_spatial),
                capacity_bytes(&scratch.spatial_uptake),
                capacity_bytes(&scratch.lanes),
                capacity_bytes(&scratch.settle_tiles),
                capacity_bytes(&scratch.sampled),
                capacity_bytes(&scratch.working),
                capacity_bytes(&scratch.demands),
                scratch.grants.allocated_bytes(),
                scratch.by_demand.allocated_bytes(),
                capacity_bytes(&scratch.compositions),
                capacity_bytes(&scratch.packet_compositions),
                scratch.emissions.allocated_bytes(),
                scratch
                    .trail_emissions
                    .as_ref()
                    .map_or(0, Deposits::allocated_bytes),
                scratch
                    .byproducts
                    .as_ref()
                    .map_or(0, Deposits::allocated_bytes),
                scratch.recycling.allocated_bytes(),
                capacity_bytes(&scratch.survivors),
                capacity_bytes(&scratch.survivor_energies),
                capacity_bytes(&scratch.deaths),
                scratch.contact.allocated_bytes(),
                scratch.crowding.allocated_bytes(),
                capacity_bytes(&scratch.oasis_powers),
                capacity_bytes(&scratch.barrier_positions),
                capacity_bytes(&scratch.barrier_occupancy),
                scratch
                    .flux_edges
                    .as_ref()
                    .map_or(0, FluxEdges::allocated_bytes),
                scratch
                    .trail_flux_edges
                    .as_ref()
                    .map_or(0, FluxEdges::allocated_bytes),
                capacity_bytes(&self.controllers.outputs),
                capacity_bytes(&self.controllers.flat_inputs_f32),
                capacity_bytes(&self.controllers.flat_inputs_finite),
                self.controllers.fused.allocated_bytes(),
                capacity_bytes(&self.controllers.flat_outputs.values),
                capacity_bytes(&self.controllers.flat_outputs.valid),
                capacity_bytes(&self.sensors.queries),
                capacity_bytes(&self.sensors.samples),
                capacity_bytes(&self.sensors.dual_samples),
                self.uptake.work.allocated_bytes(),
                self.settle.work.allocated_bytes(),
            ]
            .into_iter()
            .chain(lanes)
            .chain(
                scratch
                    .settle_tiles
                    .iter()
                    .map(SettleTileBuf::allocated_bytes),
            ),
        )
    }

    /// The seeded source paths at the committed tick's segments, before
    /// any persistent [`World::source_translation`].
    #[must_use]
    pub fn paths(&self) -> &[SeededPath] {
        &self.paths
    }

    /// A source's cumulative path translation, wrapped into the world.
    /// An existing source with no displacement returns `[0, 0]`; an
    /// identity outside this world's source population returns `None`.
    #[must_use]
    pub fn source_translation(&self, source: SourceId) -> Option<[f64; 2]> {
        if usize::try_from(source.get()).ok()? >= self.sources.len() {
            return None;
        }
        Some(
            match self
                .source_translations
                .binary_search_by_key(&source, |entry| entry.source)
            {
                Ok(index) => self.source_translations[index].offset,
                Err(_) => [0.0; 2],
            },
        )
    }

    /// One source's next injection from this committed boundary (plan
    /// §14.3), or `None` for an identity outside the configured source
    /// population. Centre and power are sampled at the next interval's
    /// midpoint, with committed overrides and translations; queued commands
    /// are not applied. The snapshot is fixed-size and changes nothing.
    /// Oasis power normalization visits the source envelopes in identity
    /// order without allocating or copying any source, field or genome bank.
    ///
    /// # Errors
    /// [`CoreError::Overflow`] if the next path segment cannot be sampled;
    /// [`CoreError::NumericalInvalid`] for an invalid sampled centre or
    /// oasis phase, and [`CoreError::StateConflict`] for a missing path.
    pub fn source_snapshot(&self, source: u32) -> Result<Option<SourceSnapshot>, CoreError> {
        let index = usize::try_from(source).unwrap_or(usize::MAX);
        let Some(seeded) = self.sources.get(index) else {
            return Ok(None);
        };
        let path = self
            .paths
            .get(index)
            .ok_or_else(|| CoreError::StateConflict {
                operation: "inspect source",
                detail: format!("missing source path {source}"),
            })?;
        let path = path_at(*path, self.tick, &self.rules)?;
        let segment = path.segment();
        let start = path
            .ordinal()
            .checked_mul(segment.ticks())
            .ok_or(CoreError::Overflow {
                quantity: "source path tick",
            })?;
        let u = segment.mid_tick(self.tick.get() - start)?;
        let mut center = segment.position(&self.rules.grid, u)?;
        if let Ok(index) = self
            .source_translations
            .binary_search_by_key(&seeded.id(), |entry| entry.source)
        {
            center = translate_source_position(
                &self.rules.grid,
                center,
                self.source_translations[index].offset,
            )?;
        }
        let (power, direction) = match self
            .source_overrides
            .binary_search_by_key(&seeded.id(), |entry| entry.source)
        {
            Ok(index) => {
                let edited = &self.source_overrides[index];
                (edited.power, edited.direction)
            }
            Err(_) => {
                let power = match self.rules.v2.oases() {
                    Some(oases) => oases.power_at(
                        self.tick,
                        self.rules.step,
                        self.sources.len(),
                        self.rules.base_source_power,
                        index,
                    )?,
                    None => seeded.power(),
                };
                (power, *seeded.direction())
            }
        };
        Ok(Some(SourceSnapshot {
            source,
            tick: self.tick,
            power,
            direction,
            center,
            sigma: self
                .source_kernels
                .get(index)
                .unwrap_or(&self.rules.kernel)
                .sigma(),
        }))
    }

    /// Per-source heterogeneous kernels (`V2-02` `oases`), empty when disabled.
    #[must_use]
    pub fn source_kernels(&self) -> &[SourceKernel] {
        &self.source_kernels
    }

    /// The identity sequences.
    #[must_use]
    pub const fn identities(&self) -> &Identities {
        &self.identities
    }

    /// The genome quota.
    #[must_use]
    pub const fn quota(&self) -> &GenomeQuota {
        &self.quota
    }

    /// The run's ledger.
    #[must_use]
    pub const fn ledger(&self) -> &EnergyLedger {
        &self.ledger
    }

    /// The fault that stopped the run, if one has.
    #[must_use]
    pub const fn fault(&self) -> Option<&NumericalFault> {
        self.fault.as_ref()
    }

    /// Record `organism`'s observation and transactions in every step from
    /// the next one on, or no organism's (FL-021, plan §14.2): what
    /// [`World::organism_snapshot`] reports as [`Sensed`], [`Activations`]
    /// and [`Transactions`]. Watching another organism drops the records of the
    /// one before; watching the same one again keeps them. It changes no
    /// result of a run: no digest, checkpoint or report holds the records,
    /// and a step reads them from nothing.
    pub fn watch(&mut self, organism: Option<OrganismId>) {
        if self.watch.organism != organism {
            self.watch = Watch {
                organism,
                ..Watch::default()
            };
        }
    }

    /// The organism the world records observations for.
    #[must_use]
    pub const fn watched(&self) -> Option<OrganismId> {
        self.watch.organism
    }

    /// Trace the live population's ancestry from this committed tick on
    /// (FL-021, plan §14.2's Descendants), so that
    /// [`World::organism_snapshot`] carries [`Descendants`]: see
    /// [`crate::ancestry`]. A world traced from its founding counts every
    /// birth; one traced later starts from its live population. Tracing a
    /// world that already traces its ancestry, including one restored from
    /// an ancestry-bearing checkpoint, keeps what it has. It changes
    /// no result of a run: no digest or report holds the index, and a step
    /// reads nothing from it. Checkpoints preserve it as optional observer
    /// state. Its room, reserved now, is part of
    /// [`World::footprint`]'s state, so call it before
    /// [`World::admit_memory`].
    ///
    /// # Errors
    /// [`CoreError::AllocationFailed`] when the index's room cannot be
    /// reserved; the world then traces nothing.
    ///
    /// [`Descendants`]: crate::Descendants
    pub fn trace_ancestry(&mut self) -> Result<(), CoreError> {
        if self.ancestry.is_none() {
            self.ancestry = Some(Ancestry::begin(&self.population, self.tick)?);
        }
        Ok(())
    }

    /// How much of its room the ancestry index holds, while the world
    /// traces its ancestry.
    #[must_use]
    pub fn ancestry_held(&self) -> Option<AncestryHeld> {
        self.ancestry.as_ref().map(Ancestry::held)
    }

    /// Bounded ancestry for one live identity, without reading its genome
    /// or evaluating its controller. Returns `None` when tracing is off or
    /// the identity is no longer alive; [`World::ancestry_held`] distinguishes
    /// those cases. At most [`crate::ANCESTRY_PATH`] ancestors are copied.
    #[must_use]
    pub fn descendants(&self, organism: OrganismId) -> Option<Descendants> {
        self.ancestry.as_ref()?.descendants(organism)
    }

    /// Follow live `organism`'s line of descent from this committed tick
    /// on, or none (plan §2.2, "Follow descendants of a selected
    /// organism"): when the organism that has the line dies, the line
    /// passes to its heir, the descendant alive once that tick's deaths are
    /// all folded, fewest generations below it and then the eldest; with
    /// none alive the line ends (see [`crate::ancestry`]). Following an
    /// organism begins a line from it, even the one that has the line now.
    /// It needs the ancestry index ([`World::trace_ancestry`]). The followed
    /// selection is presentation state: no digest, checkpoint or
    /// report holds it, and a step reads nothing from it.
    ///
    /// # Errors
    /// [`CoreError::StateConflict`] when the world does not trace its
    /// ancestry or its index does not hold `organism` alive; the line
    /// followed before is kept. Following none never fails.
    pub fn follow(&mut self, organism: Option<OrganismId>) -> Result<Option<Followed>, CoreError> {
        match (&mut self.ancestry, organism) {
            (Some(ancestry), _) => ancestry.follow(organism, self.tick),
            (None, None) => Ok(None),
            (None, Some(organism)) => Err(CoreError::StateConflict {
                operation: "follow a line",
                detail: format!(
                    "the world does not trace its ancestry, so {organism}'s line has no heirs"
                ),
            }),
        }
    }

    /// The line of descent the world follows, if any ([`World::follow`]).
    #[must_use]
    pub fn followed(&self) -> Option<Followed> {
        self.ancestry.as_ref().and_then(Ancestry::followed)
    }

    /// The watched organism's transactions in its last [`RECENT_STEPS`]
    /// published steps, oldest first, whether or not it still lives: an
    /// organism that died has the step that exhausted it last. A snapshot
    /// of a live watched organism carries the same records.
    pub fn watched_transactions(
        &self,
    ) -> impl DoubleEndedIterator<Item = &Transactions> + ExactSizeIterator {
        self.watch.recent.iter()
    }

    /// One organism at this committed tick (FL-021, plan §14.2), or `None`
    /// for an identity the population does not hold. It reads the
    /// organism's row and its own genome and changes nothing; see
    /// [`OrganismSnapshot`]. While the world watches it
    /// ([`World::watch`]), the snapshot carries its newest recorded
    /// observation, and the hidden activations of the evaluation its held
    /// output came from when that evaluation's observation was recorded.
    ///
    /// # Errors
    /// [`CoreError::StateConflict`] for a live organism whose genome or
    /// topology is missing, or whose held output the reference controller
    /// does not reproduce from the inputs recorded for it; as [`decode`]
    /// for its held output and as [`ReferenceController::trace`] for the
    /// activations.
    ///
    /// [`ReferenceController::trace`]: flife_neural::ReferenceController::trace
    pub fn organism_snapshot(&self, id: OrganismId) -> Result<Option<OrganismSnapshot>, CoreError> {
        let Some(organism) = self.population.get(id) else {
            return Ok(None);
        };
        let missing = |what: &str| CoreError::StateConflict {
            operation: "inspect organism",
            detail: format!("{id} has no {what}"),
        };
        let genome = self
            .population
            .genome(id)
            .ok_or_else(|| missing("genome"))?;
        let topology = self
            .rules
            .catalog
            .topology(genome.topology())
            .ok_or_else(|| missing("topology in the catalog"))?;
        let decoded = match organism.held.outputs() {
            Some(outputs) => {
                let mut raw = [0.0_f64; MAX_ACTION_WIDTH];
                let slice = raw_outputs(&self.rules, outputs, &mut raw)?;
                Some(decode_with_layout(
                    slice,
                    self.rules.step,
                    &self.rules.decoding,
                    &self.rules.v2.actions(),
                )?)
            }
            None => None,
        };
        let local = local_chemistry(
            &self.rules,
            self.field.current(),
            organism.position,
            genome.traits(),
            organism.held.recurrent_state_array()[0],
        )?;
        let watched = self.watch.organism == Some(id);
        let sensed = self.watch.observed.clone().filter(|_| watched);
        let recorded = self.watch.evaluated.as_ref().filter(|_| watched);
        let activations = match (
            recorded,
            organism.held.evaluated_at(),
            organism.held.outputs(),
        ) {
            (Some(recorded), Some(at), Some(held)) if recorded.tick.next().ok() == Some(at) => {
                let controller = genome.controller(&self.rules.catalog, &self.rules.limits)?;
                let sensors = self.rules.v2.sensors();
                let actions = self.rules.v2.actions();
                let state_width = self.rules.recurrent_state_width;
                let obs_width = sensors.observation_width();
                let input_width = sensors.input_width();
                let mut full_inputs = [0.0_f64; MAX_SENSOR_WIDTH];
                full_inputs[..SENSOR_WIDTH].copy_from_slice(&recorded.observation.inputs);
                if let (Some(start), Some(trail)) =
                    (sensors.dual_carrier_trails(), self.watch.evaluated_trail)
                {
                    full_inputs[start..start + trail.len()].copy_from_slice(&trail);
                }
                if let (Some(slot), Some(c_den)) =
                    (sensors.hippo_crowding(), self.watch.evaluated_crowding)
                {
                    full_inputs[slot] = c_den;
                }
                if let (Some(slot), Some(h_bar)) =
                    (sensors.notch_delta(), self.watch.evaluated_notch_delta)
                {
                    full_inputs[slot] = f64::from(h_bar);
                }
                let prev_state = self
                    .watch
                    .evaluated_state
                    .unwrap_or([0.0_f32; MAXIMUM_RECURRENT_STATE_WIDTH]);
                if state_width > 0 {
                    for (slot, &h) in full_inputs[obs_width..input_width]
                        .iter_mut()
                        .zip(&prev_state[..state_width])
                    {
                        *slot = f64::from(h);
                    }
                }
                let trace = controller.trace_raw(
                    &full_inputs[..input_width],
                    &mut ControllerScratch::default(),
                )?;
                let action_width = actions.action_width();
                let trace_actions = trace.outputs.action_slice(action_width).ok_or_else(|| {
                    CoreError::StateConflict {
                        operation: "inspect organism",
                        detail: format!(
                            "{id}'s reference trace returned {} outputs, expected at least \
                             {action_width}",
                            trace.outputs.len()
                        ),
                    }
                })?;
                let outputs_match = trace_actions
                    .iter()
                    .map(|value| value.to_bits())
                    .eq(held.iter().map(|value| value.to_bits()));
                let state_matches = if state_width > 0 {
                    let tail = trace.outputs.recurrent_tail(action_width).ok_or_else(|| {
                        CoreError::StateConflict {
                            operation: "inspect organism",
                            detail: format!("{id}'s reference trace missed recurrent tail"),
                        }
                    })?;
                    let mut next_state = [0.0_f32; MAXIMUM_RECURRENT_STATE_WIDTH];
                    update_recurrent_state(
                        &prev_state[..state_width],
                        tail,
                        self.rules.v2.epigenetic_gate_bias(),
                        &mut next_state[..state_width],
                    )?;
                    apply_notch_delta_inhibition(
                        &self.rules.v2,
                        self.watch.evaluated_notch_delta.unwrap_or(0.0),
                        &mut next_state[..state_width],
                    );
                    next_state[..state_width]
                        .iter()
                        .map(|value| value.to_bits())
                        .eq(organism
                            .held
                            .recurrent_state()
                            .iter()
                            .map(|value| value.to_bits()))
                } else {
                    true
                };
                // These controls still compute the organism's own evaluation
                // and recurrent state, but apply frozen or permuted actions.
                // The trace describes that computation; `decoded` below
                // describes the selected actions.
                if (!outputs_match
                    && !self.rules.variant.freezes_decisions()
                    && !self.rules.variant.shuffles_decisions())
                    || !state_matches
                {
                    return Err(CoreError::StateConflict {
                        operation: "inspect organism",
                        detail: format!(
                            "{id}'s output held from tick {} is not the reference's on the \
                             inputs recorded for it",
                            at.get()
                        ),
                    });
                }
                Some(Activations {
                    tick: at,
                    hidden: trace.hidden,
                })
            }
            _ => None,
        };
        let effective_affinity = if self.rules.v2.affinity_rotation_enabled() {
            Some(effective_affinity(
                genome.traits(),
                organism.held.recurrent_state_array()[0],
                &self.rules.v2,
                self.rules.chemistry.affinity_norm_limit(),
            )?)
        } else {
            None
        };
        let secretory_readiness = self
            .rules
            .v2
            .emission()
            .excitable
            .is_some()
            .then(|| f64::from(organism.secretory_readiness));
        let last_neighbor_h0 = self
            .rules
            .v2
            .notch_delta()
            .is_some()
            .then(|| f64::from(organism.last_neighbor_h0));
        let transactions = if watched {
            self.watch.recent.iter().copied().collect()
        } else {
            Vec::new()
        };
        Ok(Some(OrganismSnapshot {
            tick: self.tick,
            organism,
            age_ticks: self.tick.get().saturating_sub(organism.birth_tick.get()),
            topology: genome.topology().index(),
            hidden_widths: topology.hidden_widths().to_vec(),
            parameters: genome.parameters().len(),
            traits: *genome.traits(),
            secretory_readiness,
            effective_affinity,
            last_neighbor_h0,
            local,
            decoded,
            sensed,
            activations,
            transactions,
            descendants: self
                .ancestry
                .as_ref()
                .and_then(|ancestry| ancestry.descendants(id)),
        }))
    }

    /// One organism's whole controller at this committed tick (FL-021, plan
    /// §14.2's on-demand weight dump), or `None` for an identity the
    /// population does not hold: its own genome's parameters, copied whole,
    /// and its topology's layer shapes. It copies nothing of any other
    /// organism or genome and changes nothing; see [`ControllerWeights`].
    ///
    /// # Errors
    /// [`CoreError::StateConflict`] for a live organism whose genome or
    /// topology is missing, or whose parameters are not its topology's
    /// count; [`CoreError::AllocationFailed`] when the copy's room cannot be
    /// reserved.
    pub fn organism_weights(&self, id: OrganismId) -> Result<Option<ControllerWeights>, CoreError> {
        let Some(organism) = self.population.get(id) else {
            return Ok(None);
        };
        let conflict = |detail: String| CoreError::StateConflict {
            operation: "dump organism weights",
            detail,
        };
        let genome = self
            .population
            .genome(id)
            .ok_or_else(|| conflict(format!("{id} has no genome")))?;
        let topology = self
            .rules
            .catalog
            .topology(genome.topology())
            .ok_or_else(|| conflict(format!("{id} has no topology in the catalog")))?;
        let parameters = genome.parameters();
        if parameters.len() != topology.parameter_count() {
            return Err(conflict(format!(
                "{id} holds {} parameters for a topology of {}",
                parameters.len(),
                topology.parameter_count()
            )));
        }
        let mut copy = Vec::new();
        copy.try_reserve_exact(parameters.len())
            .map_err(|_| CoreError::AllocationFailed {
                buffer: "dumped controller weights",
                bytes: bytes_for::<f32>(parameters.len()),
            })?;
        // Widening a binary16 to F32 is exact, so the copy is the stored
        // values whatever the dtype.
        copy.extend(parameters.iter());
        Ok(Some(ControllerWeights {
            tick: self.tick,
            organism: id,
            genome: organism.genome,
            topology: genome.topology().index(),
            layers: topology.layers().to_vec(),
            dtype: parameters.dtype(),
            parameters: copy,
        }))
    }

    /// What the disk of `radius` world units about `center` holds in the
    /// committed world (plan §14.3's temporary measurement region): the
    /// organisms a removal of that disk at this boundary would take, their
    /// energy and lineages, and the field cells whose centres lie in it and
    /// their energy, including separate nutrient and optional trail holdings.
    /// See [`crate::measure`]. It changes nothing.
    ///
    /// # Errors
    /// [`CoreError::NumericalInvalid`] for a centre or radius a removal
    /// would refuse (`measurement centre`, `measurement radius`);
    /// [`CoreError::AllocationFailed`] when the lineages' room cannot be
    /// reserved.
    pub fn measure_region(
        &self,
        center: [f64; 2],
        radius: f64,
    ) -> Result<RegionMeasurement, CoreError> {
        self.measure_region_with_scratch(center, radius, &mut Vec::new())
    }

    /// Measure a disk using caller-owned storage for distinct lineages.
    /// With room for the live population, each observation traverses the
    /// organism rows once without allocating. The buffer may be reused
    /// between disks, ticks and worlds.
    ///
    /// # Errors
    /// The same geometry and allocation errors as [`Self::measure_region`].
    pub fn measure_region_with_scratch(
        &self,
        center: [f64; 2],
        radius: f64,
        lineages: &mut Vec<LineageId>,
    ) -> Result<RegionMeasurement, CoreError> {
        measure(
            self.tick,
            &self.rules.grid,
            &self.population,
            self.field.current(),
            center,
            radius,
            lineages,
        )
    }

    /// The committed scientific state: tick, field, population, identity
    /// sequences, genome quota, source paths and ledger holdings. Slots,
    /// the epoch and the event cursor are excluded.
    #[must_use]
    pub fn digest(&self) -> Sha256Digest {
        let mut stream = flife_core::canonical::Sha256Stream::new();
        let mut buf = Vec::with_capacity(4096);
        let flush = |stream: &mut flife_core::canonical::Sha256Stream, buf: &mut Vec<u8>| {
            if !buf.is_empty() {
                stream.update(buf);
                buf.clear();
            }
        };
        buf.extend_from_slice(WORLD_DIGEST_SCHEMA.as_bytes());
        buf.push(b'\n');
        buf.extend_from_slice(&self.tick.get().to_le_bytes());
        for &value in self.field.current().as_slice() {
            buf.extend_from_slice(&value.to_bits().to_le_bytes());
            if buf.len() >= 4096 {
                flush(&mut stream, &mut buf);
            }
        }
        if let Some((gx, gy)) = self.field.current().vascular_edges() {
            for &value in gx.iter().chain(gy.iter()) {
                buf.extend_from_slice(&value.to_bits().to_le_bytes());
                if buf.len() >= 4096 {
                    flush(&mut stream, &mut buf);
                }
            }
        }
        flush(&mut stream, &mut buf);
        buf.extend_from_slice(self.population.digest().as_bytes());
        for next in [
            self.identities.organisms.next_raw(),
            self.identities.genomes.next_raw(),
        ] {
            match next {
                Some(raw) => {
                    buf.push(1);
                    buf.extend_from_slice(&raw.to_le_bytes());
                }
                None => buf.push(0),
            }
        }
        for value in [
            self.quota.logical_bytes(),
            self.quota.allocated_bytes(),
            self.quota.live(),
        ] {
            buf.extend_from_slice(&value.to_le_bytes());
        }
        for path in &self.paths {
            buf.extend_from_slice(&path.source().get().to_le_bytes());
            buf.extend_from_slice(&path.ordinal().to_le_bytes());
            if buf.len() >= 4096 {
                flush(&mut stream, &mut buf);
            }
        }
        if !self.source_kernels.is_empty() {
            buf.extend_from_slice(&(self.source_kernels.len() as u64).to_le_bytes());
            for kernel in &self.source_kernels {
                buf.extend_from_slice(&kernel.sigma().to_bits().to_le_bytes());
                if buf.len() >= 4096 {
                    flush(&mut stream, &mut buf);
                }
            }
        }
        let holdings = self.ledger.holdings();
        if !self.source_overrides.is_empty() {
            buf.extend_from_slice(b"frankenlife.source-overrides.v1\0");
            buf.extend_from_slice(&(self.source_overrides.len() as u64).to_le_bytes());
            for source in &self.source_overrides {
                buf.extend_from_slice(&source.source.get().to_le_bytes());
                buf.extend_from_slice(&source.power.to_bits().to_le_bytes());
                for component in source.direction {
                    buf.extend_from_slice(&component.to_bits().to_le_bytes());
                }
                if buf.len() >= 4096 {
                    flush(&mut stream, &mut buf);
                }
            }
        }
        if !self.source_translations.is_empty() {
            buf.extend_from_slice(b"frankenlife.source-translations.v1\0");
            buf.extend_from_slice(&(self.source_translations.len() as u64).to_le_bytes());
            for source in &self.source_translations {
                buf.extend_from_slice(&source.source.get().to_le_bytes());
                for coordinate in source.offset {
                    buf.extend_from_slice(&coordinate.to_bits().to_le_bytes());
                }
                if buf.len() >= 4096 {
                    flush(&mut stream, &mut buf);
                }
            }
        }
        for value in [holdings.field(), holdings.organisms()] {
            buf.extend_from_slice(&value.to_bits().to_le_bytes());
        }
        flush(&mut stream, &mut buf);
        stream.finish()
    }

    /// Prepare the candidate for the next tick (see the [module
    /// documentation](self)).
    ///
    /// # Errors
    /// [`CoreError::StateConflict`] once the run has stopped; otherwise any
    /// error of the phases. On error nothing committed has changed. A
    /// [`CoreError::NumericalInvalid`] stops the run under
    /// `stop-and-preserve`.
    pub fn advance(&mut self) -> Result<Advance<'_>, CoreError> {
        self.advance_with(&[])
    }

    /// Validate an intervention against this world's grid and stable source
    /// identities before admitting or preparing it. A source edit names an
    /// existing zero-based source; it never creates or reseeds a source.
    ///
    /// # Errors
    /// [`Intervention::check`]'s errors, or [`CoreError::NumericalInvalid`]
    /// when an edit names a source outside `0..sources.count`, or
    /// [`CoreError::MissingCapability`] for a trail intervention without Carrier 1.
    pub fn check_intervention(&self, intervention: &Intervention) -> Result<(), CoreError> {
        intervention.check(self.field.current().grid())?;
        if matches!(
            intervention,
            Intervention::InjectTrailRegion { .. }
                | Intervention::RemoveFieldRegion {
                    carrier: FieldCarrier::Trail,
                    ..
                }
        ) && !self.field.current().is_dual_carrier()
        {
            return Err(CoreError::MissingCapability {
                capability: "trail interventions require a dual-carrier-trails field".into(),
            });
        }
        if let Intervention::EditSource { source, .. } | Intervention::ShiftSource { source, .. } =
            intervention
            && usize::try_from(*source).unwrap_or(usize::MAX) >= self.sources.len()
        {
            return Err(CoreError::NumericalInvalid {
                quantity: "source identity",
                detail: format!("source {source} is outside 0..{}", self.sources.len()),
            });
        }
        Ok(())
    }

    /// Prepare the candidate for the next tick with `interventions`, the
    /// sealed, admission-ordered set effective at the committed tick's
    /// boundary (FL-014). They apply in order with phase 2's external
    /// sources (see [`intervention`]).
    ///
    /// # Errors
    /// As [`World::advance`]. An intervention that fails
    /// [`Intervention::check`] is refused before anything is prepared and
    /// does not stop the run.
    pub fn advance_with(
        &mut self,
        interventions: &[Intervention],
    ) -> Result<Advance<'_>, CoreError> {
        if let Some(fault) = &self.fault {
            return Err(CoreError::StateConflict {
                operation: "advance world",
                detail: format!(
                    "the run stopped under {STOP_AND_PRESERVE} advancing tick {}: {}",
                    fault.tick.get(),
                    fault.error
                ),
            });
        }
        for intervention in interventions {
            self.check_intervention(intervention)?;
        }
        match self.prepare(interventions) {
            Ok(Prepared::Ready(staged)) => Ok(Advance::Ready(Candidate {
                world: self,
                staged,
            })),
            Ok(Prepared::Paused(shortfall)) => Ok(Advance::Paused(shortfall)),
            Err(error) => {
                if matches!(error, CoreError::NumericalInvalid { .. }) {
                    self.fault = Some(NumericalFault {
                        tick: self.tick,
                        error: error.clone(),
                    });
                }
                Err(error)
            }
        }
    }

    /// Advance and publish one tick, or report the pause.
    ///
    /// # Errors
    /// As [`World::advance`] and [`Candidate::publish`].
    pub fn step(&mut self) -> Result<Stepped, CoreError> {
        self.step_with(&[])
    }

    /// Advance with `interventions` and publish one tick, or report the
    /// pause.
    ///
    /// # Errors
    /// As [`World::advance_with`] and [`Candidate::publish`].
    pub fn step_with(&mut self, interventions: &[Intervention]) -> Result<Stepped, CoreError> {
        match self.advance_with(interventions)? {
            Advance::Ready(candidate) => Ok(Stepped::Published(Box::new(candidate.publish()?))),
            Advance::Paused(shortfall) => Ok(Stepped::Paused(shortfall)),
        }
    }

    #[expect(
        clippy::too_many_lines,
        reason = "the ten ordered phases of §8.1 read top to bottom; each stage is its own function"
    )]
    fn prepare(&mut self, interventions: &[Intervention]) -> Result<Prepared, CoreError> {
        let Self {
            rules,
            tick,
            epoch,
            events,
            field,
            population,
            sources,
            source_overrides,
            source_translations,
            source_kernels,
            paths,
            identities,
            quota,
            ledger,
            scratch,
            controllers,
            fields,
            sensors,
            uptake: uptake_state,
            settle: settle_state,
            watch,
            ..
        } = self;
        let Scratch {
            field: field_work,
            pyramid,
            rows,
            decisions,
            trail_gradients,
            spatial_rows,
            row_to_spatial,
            spatial_tile_offsets,
            spatial_uptake,
            lanes,
            settle_tiles,
            sampled,
            working,
            demands,
            grants,
            by_demand,
            compositions,
            packet_compositions,
            emissions,
            trail_emissions,
            byproducts,
            recycling,
            survivors,
            survivors_published,
            survivor_energies,
            deaths,
            contact,
            crowding,
            oasis_powers,
            barrier_positions,
            barrier_occupancy,
            flux_edges,
            trail_flux_edges,
        } = scratch;
        let from = *tick;
        let to = from.next()?;
        let next_epoch =
            ResourceEpoch::new(epoch.get().checked_add(1).ok_or(CoreError::Overflow {
                quantity: "resource epoch",
            })?);
        let step = rules.step;
        recycling.clear();

        // Phase 1 sealed `interventions` at this boundary. The removals take
        // their organisms out here, before anything senses or acts; the
        // field injections and removals apply below, after phase 2's external sources.
        // These are the preceding publication's measured closing holdings.
        // The committed field and population are immutable between ticks;
        // founding, restore, crop and graft establish the same ledger/state
        // agreement. Reuse that validated measurement instead of repeating
        // two ordered reductions before every tick. Phase 10 still measures
        // the complete candidate before publication.
        let opening = ledger.holdings();
        // A published survivor row already contains the next tick's opening
        // state. Take the buffer once, before removal commands can filter it or
        // Phase 8 can overwrite it. A cancel, pause or fault leaves the next
        // attempt on the canonical population gather.
        if std::mem::take(survivors_published) {
            std::mem::swap(rows, survivors);
            rows.extend(population.rows_from(rows.len()));
        } else {
            population.copy_rows_into_on(rows, lanes.len())?;
        }
        let mut tick_ledger = ledger.open(from, opening)?;
        let mut applied = Vec::new();
        let mut removals = Vec::new();
        intervention::remove(
            from,
            interventions,
            &rules.grid,
            rules.exchange,
            population,
            &rules.recycling,
            rows,
            &mut removals,
            recycling,
            &mut tick_ledger,
            &mut applied,
        )?;

        // V2-07: compute local crowding strictly from post-Phase-1 `rows`
        // (after `Intervention::RemoveOrganisms`), so wound-rim cells release
        // on the exact tick of the intervention and `expose_sensor` feeds
        // Phases 3–4 with zero cross-tick state.
        let crowding_counts: &[u32] = if let Some(crowding_rules) = rules.v2.crowding() {
            let positions = crowding.positions_mut();
            positions.clear();
            positions.extend(rows.iter().map(|organism| organism.position));
            match crowding_rules.mode {
                CrowdingMode::LocalNeighbors { radius_world_units } => {
                    let _ = crowding.count_buffered_local_neighbors(
                        &rules.grid,
                        radius_world_units,
                        lanes.len(),
                    )?;
                }
                CrowdingMode::CellOccupancy => {
                    let _ = crowding.count_buffered_cell_occupancy(&rules.grid)?;
                }
            }
            crowding.counts()
        } else {
            crowding.clear();
            &[]
        };

        // V2-09 / V2-14 / V2-15: compute symmetric face conductances strictly
        // from post-Phase-1 `rows` (after `Intervention::RemoveOrganisms`) and
        // committed vascular conductances, before Phase 2 transport.
        let tight_junctions = rules.v2.tight_junctions();
        let vascular = rules.v2.vascular();
        if tight_junctions.is_some() {
            let pos_slice: &[[f64; 2]] = if rules.v2.crowding().is_some() {
                crowding.positions()
            } else {
                barrier_positions.clear();
                barrier_positions.extend(rows.iter().map(|organism| organism.position));
                barrier_positions.as_slice()
            };
            count_cell_occupancy(&rules.grid, pos_slice, barrier_occupancy)?;
        }
        if let (Some(vasc), Some(edges)) = (vascular.as_ref(), flux_edges.as_mut()) {
            let (gx, gy) =
                field
                    .current()
                    .vascular_edges()
                    .ok_or_else(|| CoreError::StateConflict {
                        operation: "prepare vascular edges",
                        detail: "vascular field enabled without edge buffers on FieldState"
                            .to_owned(),
                    })?;
            let barrier_pair = tight_junctions
                .as_ref()
                .map(|tj| (tj, barrier_occupancy.as_slice()));
            vasc.fill_edges(&rules.plan, gx, gy, barrier_pair, edges)?;
        } else if let (Some(barrier), Some(edges)) = (tight_junctions.as_ref(), flux_edges.as_mut())
        {
            barrier.fill_edges(&rules.plan, barrier_occupancy, edges)?;
        }
        if let (Some(barrier), Some(trail_plan), Some(t_edges)) = (
            tight_junctions.as_ref(),
            rules.v2.trail_plan(),
            trail_flux_edges.as_mut(),
        ) {
            barrier.fill_edges(trail_plan, barrier_occupancy, t_edges)?;
        }

        // Phase 2: transport, then the sources sampled at mid-tick, then the
        // injections in their sealed order.
        let next_source_overrides = stage_source_edits(
            source_overrides,
            sources.len(),
            interventions,
            from,
            &mut applied,
        )?;
        let effective_overrides = next_source_overrides
            .as_deref()
            .unwrap_or(source_overrides.as_slice());
        let next_source_translations = stage_source_shifts(
            source_translations,
            sources.len(),
            &rules.grid,
            interventions,
            from,
            &mut applied,
        )?;
        let effective_translations = next_source_translations
            .as_deref()
            .unwrap_or(source_translations.as_slice());
        let mut next_paths = paths.clone();
        sampled.clear();
        for (path, source) in next_paths.iter_mut().zip(sources.iter()) {
            *path = path_at(*path, from, rules)?;
            let segment = path.segment();
            let start = path
                .ordinal()
                .checked_mul(segment.ticks())
                .ok_or(CoreError::Overflow {
                    quantity: "source path tick",
                })?;
            let u = segment.mid_tick(from.get() - start)?;
            sampled.push(source.moved_to(segment.position(&rules.grid, u)?)?);
        }
        for translation in effective_translations {
            let index = usize::try_from(translation.source.get()).unwrap_or(usize::MAX);
            let source = sampled
                .get_mut(index)
                .ok_or_else(|| CoreError::StateConflict {
                    operation: "sample shifted source",
                    detail: format!("missing source {}", translation.source.get()),
                })?;
            *source = source.moved_to(translate_source_position(
                &rules.grid,
                source.center(),
                translation.offset,
            )?)?;
        }
        if let Some(oases) = rules.v2.oases() {
            oases.apply_powers(from, step, rules.base_source_power, sampled, oasis_powers)?;
        }
        // Explicit edits replace the scheduled power, rather than being
        // overwritten by an oasis bloom on this or the next tick.
        for override_ in effective_overrides {
            let index = usize::try_from(override_.source.get()).unwrap_or(usize::MAX);
            let source = sampled
                .get_mut(index)
                .ok_or_else(|| CoreError::StateConflict {
                    operation: "sample edited source",
                    detail: format!("missing source {}", override_.source.get()),
                })?;
            *source = Source::new(
                source.id(),
                source.center(),
                override_.direction,
                override_.power,
            )?;
        }
        let field_phase2 = FieldStepPhase2 {
            source_kernels: (!source_kernels.is_empty()).then_some(source_kernels.as_slice()),
            carrier0_edges: flux_edges.as_ref(),
            vascular: vascular.as_ref(),
            trail_plan: rules.v2.trail_plan(),
            trail_edges: trail_flux_edges.as_ref(),
        };
        let field_step = advance_field_with(
            field,
            rules,
            sampled,
            step,
            field_phase2,
            field_work,
            fields,
        )?;
        tick_ledger.record(Flow::SourcePower, field_step.injected_declared)?;
        tick_ledger.record(Flow::Decay, field_step.transport.decay_removed)?;
        {
            let (_, next) = field.stage();
            intervention::apply(from, interventions, next, &mut tick_ledger, &mut applied)?;
        }
        // The report lists every intervention in its sealed position.
        applied.sort_by_key(|intervention| intervention.position);
        let (_, next) = field.stage();

        // Phases 3 and 4: the pyramid, then every remaining organism's
        // observation and its due or forced evaluation, in identity order.
        // When an off-CPU controller backend (e.g. Metal GPU) runs on >= 2
        // workers and Phase 5 stays on CPU, overlap Phase 5 uptake, Phase 6
        // fused spatial chemistry prepass, eligible Phase 7 Stages 1–3, and
        // (when nothing further reads the pre-debit field) Phase 9
        // `apply_grants_on` behind the GPU controller dispatch inside the
        // single worker budget.
        let has_sensor_backend = sensors.backend.is_some();
        let may_skip_cpu_pyramid = !has_sensor_backend
            && watch.organism.is_none()
            && uptake_state.backend.is_none()
            && settle_state.backend.is_none()
            && lanes.len() >= 2
            && !settle_tiles.is_empty()
            && rows.len() >= SPATIAL_PASS1_MIN_ROWS
            && rules.grid.cell_count() >= SPATIAL_PASS1_MIN_CELLS
            && rules.v2.feature_bitmask() == 0
            && rules.contact.is_none()
            && rules.recurrent_state_width == 0
            && !rules.variant.decides_from_zero()
            && !rules.variant.shuffles_decisions()
            && matches!(rules.exchange, ExchangeKernel::GridCicV1)
            && grid_supports_fused_sensed(&rules.grid, pyramid.levels())
            && controllers
                .backend
                .as_deref()
                .is_some_and(|b| b.supports_fused_sensed_v1() && b.prefers_cpu_overlap());
        let pyramid_workers = field_work.workers();
        let mut pyramid_built = false;
        if !may_skip_cpu_pyramid {
            if sensors
                .backend
                .as_ref()
                .is_none_or(|device| device.accepts_scale_bounded_pyramid())
            {
                let scale = if rows.is_empty() {
                    0.0
                } else {
                    population.maximum_admitted_sensing_scale()
                };
                let _ = pyramid.build_for_scale_on(&*next, pyramid_workers, scale)?;
            } else {
                let _ = pyramid.build_on(&*next, pyramid_workers)?;
            }
            pyramid_built = true;
        }
        let (sampled, sensor_failure) = if has_sensor_backend {
            let view = pyramid.view(&*next)?;
            sample_with(population, rows, &view, &*next, sensors)
        } else {
            (None, None)
        };
        let can_apply_grants = watch.organism.is_none()
            && fields.backend.is_none()
            && !has_sensor_backend
            && settle_state.backend.is_none()
            && rules.v2.sensors().observation_width() == SENSOR_WIDTH
            && rules.recurrent_state_width == 0
            && !rules.variant.decides_from_zero();
        // The shuffled control applies a cohort-wide action barrier before
        // any settlement; backend evaluation itself remains batched.
        let mut overlap = (uptake_state.backend.is_none()
            && lanes.len() >= 2
            && !rules.variant.shuffles_decisions())
        .then(|| OverlapPhase56 {
            demands,
            grants,
            by_demand,
            compositions,
            packet_compositions,
            spatial_uptake,
            working,
            settle_tiles,
            crowding_counts,
            from,
            watch_organism: watch.organism,
            run_fused_chem: settle_state.backend.is_none(),
            can_apply_grants,
            uptake_result: None,
            fused_chem_done: false,
            working_result: None,
            working_spatial: false,
            pre_settled_tiles: 0,
            grants_applied: false,
            fused_flat_held: false,
            fused_accel_prefix: None,
            fully_settled_tiles: 0,
            settled_intents: Vec::new(),
            settled_fates: None,
        });
        let work = decide_with(
            rules,
            population,
            pyramid,
            &mut pyramid_built,
            pyramid_workers,
            next,
            sampled,
            rows,
            crowding_counts,
            [from, to],
            decisions,
            trail_gradients,
            spatial_rows,
            row_to_spatial,
            spatial_tile_offsets,
            lanes,
            controllers,
            overlap.as_mut(),
        )?;
        let (
            precomputed_uptake,
            precomputed_fused_chem,
            precomputed_working,
            precomputed_working_spatial,
            pre_settled_tiles,
            precomputed_grants_applied,
            fused_flat_held,
            precomputed_fully_settled_tiles,
            precomputed_settled_intents,
            precomputed_split_fates,
        ) = match overlap {
            Some(ov) => {
                let valid_spatial = !row_to_spatial.is_empty() && ov.working_spatial;
                let full_tiles = if valid_spatial
                    && settle_state.backend.is_none()
                    && watch.organism.is_none()
                {
                    ov.fully_settled_tiles
                } else {
                    0
                };
                (
                    ov.uptake_result,
                    ov.fused_chem_done && !row_to_spatial.is_empty(),
                    ov.working_result,
                    ov.working_spatial,
                    if valid_spatial {
                        ov.pre_settled_tiles
                    } else {
                        0
                    },
                    ov.grants_applied,
                    ov.fused_flat_held && valid_spatial,
                    full_tiles,
                    if full_tiles > 0 {
                        ov.settled_intents
                    } else {
                        Vec::new()
                    },
                    if full_tiles > 0 {
                        ov.settled_fates
                    } else {
                        None
                    },
                )
            }
            None => (
                None,
                false,
                None,
                false,
                0,
                false,
                false,
                0,
                Vec::new(),
                None,
            ),
        };
        let observed: &FieldState = &*next;
        let (sensed, sensed_state, sensed_trail, sensed_crowding, sensed_notch_delta) =
            match watch.organism {
                Some(id) => {
                    ensure_pyramid(pyramid, &mut pyramid_built, observed, pyramid_workers)?;
                    let view = pyramid.view(observed)?;
                    watched(
                        rules,
                        population,
                        &view,
                        sampled,
                        rows,
                        crowding_counts,
                        id,
                        [from, to],
                    )?
                }
                None => (None, None, None, None, None),
            };
        // The reference sampled the tick without an error, so a backend that
        // met one failed where the reference does not.
        if let Some(failure) = sensor_failure {
            sensors.report.failure = Some(failure);
            sensors.backend = None;
        }
        if decisions.len() != rows.len() {
            return Err(CoreError::StateConflict {
                operation: "gather decisions",
                detail: format!("{} decisions for {} organisms", decisions.len(), rows.len()),
            });
        }
        if u32::try_from(decisions.len()).is_err() {
            return Err(CoreError::Overflow {
                quantity: "decision indices",
            });
        }
        let spatial_decisions = !row_to_spatial.is_empty();
        if spatial_decisions && row_to_spatial.len() != rows.len() {
            return Err(CoreError::StateConflict {
                operation: "gather decisions",
                detail: format!(
                    "{} spatial decision indices for {} organisms",
                    row_to_spatial.len(),
                    rows.len()
                ),
            });
        }
        if rules.variant.shuffles_decisions() {
            let mut cohort = Vec::new();
            shuffle_decisions(
                rules,
                rows,
                row_to_spatial,
                [from, to],
                decisions,
                &mut cohort,
            )?;
        }
        let decision_count = decisions.len();
        let pre_settled_tiles = if precomputed_working_spatial == spatial_decisions
            && let Some(result) = precomputed_working
        {
            result?;
            pre_settled_tiles
        } else {
            gather_working_rows(
                rules,
                rows,
                crowding_counts,
                row_to_spatial,
                from,
                decision_count,
                working,
                lanes.len(),
            )?;
            0
        };

        // Phase 5: requests from the observation field, resolved per cell,
        // on the uptake backend if the world has one (or already completed
        // during the off-CPU controller overlap window).
        let uptake = match precomputed_uptake {
            Some(result) => result?,
            None => uptake_with(
                rules,
                rows,
                observed,
                demands,
                grants,
                by_demand,
                uptake_state,
                lanes,
            )?,
        };
        let granted = grants.packets();

        // Room for the watched organism's transactions, so that publishing
        // them never allocates.
        if watch.organism.is_some() && watch.recent.capacity() < RECENT_STEPS {
            let more = RECENT_STEPS.saturating_sub(watch.recent.len());
            watch
                .recent
                .try_reserve_exact(more)
                .map_err(|_| CoreError::AllocationFailed {
                    buffer: "watched transactions",
                    bytes: u64::try_from(more.saturating_mul(size_of::<Transactions>()))
                        .unwrap_or(u64::MAX),
                })?;
        }
        let mut transactions = None;

        let fused_flat_values: Option<&[f32]> = (fused_flat_held
            && pre_settled_tiles > 0
            && watch.organism.is_none()
            && settle_state.backend.is_none()
            && controllers.flat_outputs.output_width == ACTION_WIDTH
            && controllers.flat_outputs.values.len() == rows.len().saturating_mul(ACTION_WIDTH))
        .then_some(controllers.flat_outputs.values.as_slice());

        // Phases 6 and 7: each organism's ordered budget stages, on the
        // lanes, with phase 6 on the settle backend if the world has one.
        // The tick then takes each lane's ledger flows and staged emissions
        // in lane order: what one thread settling every organism in identity
        // order would have recorded, in its order.
        let (active_settle_tiles, tick_intents, tick_toxicity_lysed) =
            if precomputed_fully_settled_tiles > 0
                && settle_state.backend.is_none()
                && watch.organism.is_none()
            {
                (
                    precomputed_fully_settled_tiles,
                    precomputed_settled_intents,
                    Vec::new(),
                )
            } else {
                settle_with(
                    rules,
                    population,
                    observed,
                    (by_demand, granted, grants.bins()),
                    (compositions, packet_compositions),
                    SpatialSettle {
                        rows: spatial_rows,
                        row_to_spatial,
                        tile_offsets: spatial_tile_offsets,
                        uptake: spatial_uptake,
                    },
                    precomputed_fused_chem,
                    pre_settled_tiles,
                    fused_flat_values,
                    from,
                    watch.organism,
                    decisions,
                    trail_gradients,
                    working,
                    lanes,
                    settle_tiles,
                    settle_state,
                )?
            };
        let mut total_emission_paid = CompensatedSum::ZERO;
        if trail_emissions.is_some() {
            for organism in working.iter() {
                if organism.emission_paid > 0.0 {
                    total_emission_paid.add(organism.emission_paid);
                }
            }
        }
        if active_settle_tiles > 0 || (lanes.len() > 1 && working.len() >= 512) {
            let src_len = if active_settle_tiles > 0 {
                active_settle_tiles
            } else {
                lanes.len()
            };
            let mut lane_emissions: Vec<&mut Deposits> = Vec::with_capacity(src_len);
            let mut lane_trails: Vec<&mut Deposits> = if trail_emissions.is_some() {
                Vec::with_capacity(src_len)
            } else {
                Vec::new()
            };
            let mut lane_byproducts: Vec<&mut Deposits> = if byproducts.is_some() {
                Vec::with_capacity(src_len)
            } else {
                Vec::new()
            };
            let merge_workers = lanes.len();
            let mut lane_flows: Vec<&mut LedgerLog> = Vec::with_capacity(src_len);
            if active_settle_tiles > 0 {
                for tile in &mut settle_tiles[..active_settle_tiles] {
                    lane_emissions.push(&mut tile.emissions);
                    if let Some(src) = tile.trail_emissions.as_mut() {
                        lane_trails.push(src);
                    }
                    if let Some(src) = tile.byproducts.as_mut() {
                        lane_byproducts.push(src);
                    }
                    if let Some(record) = tile.transactions.take() {
                        transactions = Some(record);
                    }
                    lane_flows.push(&mut tile.flows);
                }
            } else {
                for lane in lanes.iter_mut() {
                    lane_emissions.push(&mut lane.emissions);
                    if let Some(src) = lane.trail_emissions.as_mut() {
                        lane_trails.push(src);
                    }
                    if let Some(src) = lane.byproducts.as_mut() {
                        lane_byproducts.push(src);
                    }
                    if let Some(record) = lane.transactions.take() {
                        transactions = Some(record);
                    }
                    lane_flows.push(&mut lane.flows);
                }
            }
            if let Some(mut merge_tasks) =
                emissions.prepare_reset_and_append_tasks(&mut lane_emissions, merge_workers)?
            {
                tick_ledger.replay_logs_with_on(
                    &mut lane_flows,
                    merge_workers,
                    &mut merge_tasks,
                    flife_field::DepositMergeTask::run,
                )?;
            } else {
                tick_ledger.replay_logs_on(&mut lane_flows, merge_workers)?;
            }
            if let Some(dst) = trail_emissions.as_mut() {
                dst.reset_and_append_all_on(&mut lane_trails, merge_workers)?;
            }
            if let Some(dst) = byproducts.as_mut() {
                dst.reset_and_append_all_on(&mut lane_byproducts, merge_workers)?;
            }
        } else {
            emissions.clear();
            if let Some(trail) = trail_emissions.as_mut() {
                trail.clear();
            }
            if let Some(waste) = byproducts.as_mut() {
                waste.clear();
            }
            for lane in lanes.iter_mut() {
                lane.flows.replay(&mut tick_ledger)?;
                emissions.append(&mut lane.emissions)?;
                if let (Some(dst), Some(src)) =
                    (trail_emissions.as_mut(), lane.trail_emissions.as_mut())
                {
                    dst.append(src)?;
                }
                if let (Some(dst), Some(src)) = (byproducts.as_mut(), lane.byproducts.as_mut()) {
                    dst.append(src)?;
                }
                if let Some(record) = lane.transactions.take() {
                    transactions = Some(record);
                }
            }
        }

        // Phase 8: the last stages of organisms that do not reproduce, then
        // the births as one transaction, then the parents' last stages.
        // On parallel worlds (`working.len() >= 1_024 && lanes.len() > 1`),
        // `SplitTile` collects `emitted` and settled fates in one parallel
        // pass over `working`, eliminating redundant serial scans of `working`
        // and a second parallel fate scan.
        // Admission uses the genomes that survive this candidate. Keep the
        // doomed genomes physically charged until publication, but stage
        // their logical credits alongside the already-known population fates.
        let retiring_genome = |id| {
            population
                .genome(id)
                .ok_or_else(|| CoreError::StateConflict {
                    operation: "stage genome retirement",
                    detail: format!("{id} has no committed genome"),
                })
        };
        let mut retiring = Vec::new();
        reserve_for(&mut retiring, removals.len(), "retiring genome references")?;
        for death in &removals {
            retiring.push(retiring_genome(death.id)?);
        }
        struct PrecomputedFates {
            tile_len: usize,
            tile_specs: Vec<(usize, usize, usize)>,
            total_survivors: usize,
            die_list: Vec<(usize, BudgetStage)>,
        }
        let mut live = 0_u64;
        let mut emitted = 0_usize;
        let mut precomputed_fates: Option<PrecomputedFates> = None;
        let mut late_dies = false;
        if let Some(PrecomputedSplitFates {
            tile_len,
            mut tile_specs,
            live_no_tiny,
            emitted: pre_emitted,
            mut total_survivors,
            tiny_indices,
            mut die_list,
        }) = precomputed_split_fates
        {
            live = live_no_tiny;
            emitted = pre_emitted;
            for idx in tiny_indices {
                let organism = &mut working[idx];
                let cleared = clear_tiny(&rules.tiny, organism, &mut tick_ledger)?;
                if let Some(record) = transactions
                    .as_mut()
                    .filter(|_| watch.organism == Some(organism.committed.id))
                {
                    record.tiny = cleared;
                }
                match organism.vitality.fate()? {
                    Fate::Survives => {
                        live += 1;
                        tile_specs[idx / tile_len].2 += 1;
                        total_survivors += 1;
                    }
                    Fate::Dies(stage) => {
                        die_list.push((idx, stage));
                        late_dies = true;
                    }
                }
            }
            reserve_for(&mut retiring, die_list.len(), "retiring genome references")?;
            for &(idx, _) in &die_list {
                retiring.push(retiring_genome(working[idx].committed.id)?);
            }
            precomputed_fates = Some(PrecomputedFates {
                tile_len,
                tile_specs,
                total_survivors,
                die_list,
            });
        } else if working.len() >= 1_024 && lanes.len() > 1 {
            let tiny_threshold = rules.tiny.threshold();
            let tile_count = lanes
                .len()
                .saturating_mul(4)
                .min(256)
                .min(working.len().div_ceil(512))
                .max(1);
            let tile_len = working.len().div_ceil(tile_count);
            struct SplitTile<'a> {
                base: usize,
                chunk: &'a mut [Working],
                live_no_tiny: u64,
                emitted: usize,
                survivors: usize,
                tiny_indices: Vec<usize>,
                dies: Vec<(usize, BudgetStage)>,
            }
            let mut tiles: Vec<SplitTile<'_>> = working
                .chunks_mut(tile_len)
                .enumerate()
                .map(|(idx, chunk)| SplitTile {
                    base: idx * tile_len,
                    chunk,
                    live_no_tiny: 0,
                    emitted: 0,
                    survivors: 0,
                    tiny_indices: Vec::new(),
                    dies: Vec::new(),
                })
                .collect();
            flife_core::pool::try_parallel_tasks(
                lanes.len(),
                "phase 8 split check",
                &mut tiles,
                |_, tile| {
                    let mut count = 0_u64;
                    let mut tile_emitted = 0_usize;
                    let mut tile_survivors = 0_usize;
                    for (offset, organism) in tile.chunk.iter_mut().enumerate() {
                        let idx = tile.base + offset;
                        tile_emitted += usize::from(organism.emitted);
                        if organism.has_intent {
                            count += 1;
                        } else if organism.vitality.is_alive() {
                            organism
                                .vitality
                                .check(BudgetStage::Split, &organism.budget)?;
                            let remaining = organism.budget.remaining();
                            if !organism.budget.is_exhausted() && remaining < tiny_threshold {
                                tile.tiny_indices.push(idx);
                            } else {
                                organism
                                    .vitality
                                    .check(BudgetStage::TinyReservoir, &organism.budget)?;
                                match organism.vitality.fate()? {
                                    Fate::Survives => {
                                        count += 1;
                                        tile_survivors += 1;
                                    }
                                    Fate::Dies(stage) => tile.dies.push((idx, stage)),
                                }
                            }
                        } else {
                            match organism.vitality.fate()? {
                                Fate::Survives => tile_survivors += 1,
                                Fate::Dies(stage) => tile.dies.push((idx, stage)),
                            }
                        }
                    }
                    tile.live_no_tiny = count;
                    tile.emitted = tile_emitted;
                    tile.survivors = tile_survivors;
                    Ok(())
                },
            )?;
            let mut tiny_indices = Vec::new();
            let mut total_survivors = 0_usize;
            let mut die_list: Vec<(usize, BudgetStage)> = Vec::new();
            let mut tile_specs: Vec<(usize, usize, usize)> = Vec::with_capacity(tiles.len());
            for tile in tiles {
                live += tile.live_no_tiny;
                emitted += tile.emitted;
                total_survivors += tile.survivors;
                tile_specs.push((tile.base, tile.chunk.len(), tile.survivors));
                tiny_indices.extend(tile.tiny_indices);
                die_list.extend(tile.dies);
            }
            for idx in tiny_indices {
                let organism = &mut working[idx];
                let cleared = clear_tiny(&rules.tiny, organism, &mut tick_ledger)?;
                if let Some(record) = transactions
                    .as_mut()
                    .filter(|_| watch.organism == Some(organism.committed.id))
                {
                    record.tiny = cleared;
                }
                match organism.vitality.fate()? {
                    Fate::Survives => {
                        live += 1;
                        tile_specs[idx / tile_len].2 += 1;
                        total_survivors += 1;
                    }
                    Fate::Dies(stage) => {
                        die_list.push((idx, stage));
                        late_dies = true;
                    }
                }
            }
            reserve_for(&mut retiring, die_list.len(), "retiring genome references")?;
            for &(idx, _) in &die_list {
                retiring.push(retiring_genome(working[idx].committed.id)?);
            }
            precomputed_fates = Some(PrecomputedFates {
                tile_len,
                tile_specs,
                total_survivors,
                die_list,
            });
        } else {
            for organism in working.iter_mut() {
                if organism.has_intent {
                    live += 1;
                } else if organism.vitality.is_alive() {
                    organism
                        .vitality
                        .check(BudgetStage::Split, &organism.budget)?;
                    let cleared = clear_tiny(&rules.tiny, organism, &mut tick_ledger)?;
                    if let Some(record) = transactions
                        .as_mut()
                        .filter(|_| watch.organism == Some(organism.committed.id))
                    {
                        record.tiny = cleared;
                    }
                    live += u64::from(organism.vitality.is_alive());
                }
                if !organism.vitality.is_alive() {
                    reserve_for(&mut retiring, 1, "retiring genome references")?;
                    retiring.push(retiring_genome(organism.committed.id)?);
                }
            }
        }
        // Row `idx` of `working` is the population's `idx`-th slot in
        // identity order unless phase 1 removed organisms from `rows`
        // (`Intervention::RemoveOrganisms`); then the genome is looked up by
        // identity. Consume `tick_intents` here so its staging is freed before
        // `resolve_births_with_wave_preparer` allocates birth outcomes.
        let ordered_slots = population.ordered_slots();
        let mut intent_indices = Vec::new();
        reserve_for(&mut intent_indices, tick_intents.len(), "birth indices")?;
        let mut requests = Vec::new();
        reserve_for(&mut requests, tick_intents.len(), "birth requests")?;
        let mut watched_intent: Option<BirthIntent> = None;
        for (idx, intent) in tick_intents {
            debug_assert!(working[idx].has_intent);
            debug_assert_eq!(working[idx].committed.id, intent.parent);
            if watch.organism == Some(intent.parent) {
                watched_intent = Some(intent);
            }
            intent_indices.push(idx);
            let genome = ordered_slots
                .get(idx)
                .copied()
                .and_then(|slot| {
                    let s = slot as usize;
                    (population.id_at_slot(s) == Some(intent.parent))
                        .then(|| population.genome_and_arena_at_slot(s).0)
                        .flatten()
                })
                .or_else(|| population.genome(intent.parent))
                .ok_or_else(|| CoreError::StateConflict {
                    operation: "read genome",
                    detail: format!("{} has no genome", intent.parent),
                })?;
            requests.push(BirthRequest { intent, genome });
        }
        let mutator = Mutator::new(rules.rng, rules.mutation, &rules.catalog, rules.limits)?;
        let context = BirthContext {
            rng: &rules.rng,
            grid: &rules.grid,
            reproduction: &rules.reproduction,
            mutator: &mutator,
            offspring: if rules.variant.fresh_offspring() {
                Offspring::Fresh {
                    catalog: &rules.catalog,
                    limits: &rules.limits,
                    initial_scale: rules.initial_scale,
                }
            } else {
                Offspring::Inherited
            },
            capacity: rules.capacity,
        };
        // FL-032 / FL-043: each inherited birth's first candidate mutated on
        // the settle backend in bounded waves (at most 2 MiB of parameter
        // staging per wave), if the world has one.
        let mut wave_mutator = settle::WaveMutator::new(
            settle_state,
            rules,
            &mutator,
            quota.dtype(),
            matches!(context.offspring, Offspring::Inherited),
        );
        let mut next_identities = identities.clone();
        let mut next_quota = quota.try_clone()?;
        next_quota.stage_retirements(&retiring)?;
        retiring.clear();
        let mut births = match resolve_births_with_wave_preparer(
            &context,
            &mut wave_mutator,
            &requests,
            PopulationQuota::new(rules.maximum_population, live)?,
            &mut next_identities,
            &mut next_quota,
            lanes.len(),
        )? {
            BirthResolution::Staged(births) => births,
            BirthResolution::Paused(shortfall) => return Ok(Prepared::Paused(shortfall)),
        };
        if rules.variant.shuffles_inheritance() {
            births.shuffle_inheritance(&rules.rng, from)?;
        }
        let kept = births.settle(&mut tick_ledger, |id| {
            find(working, id).map(|organism| organism.budget)
        })?;
        for (birth, (parent, budget)) in births.born().iter().zip(kept) {
            let index = working
                .binary_search_by_key(&parent, |organism| organism.committed.id)
                .map_err(|_| CoreError::StateConflict {
                    operation: "settle birth",
                    detail: format!("{parent} is not in this tick"),
                })?;
            if let Some(organism) = working.get_mut(index) {
                organism.budget = budget;
                organism.cooldown_deadline = birth.parent_cooldown_deadline;
            }
        }
        if let (Some(record), Some(intent)) = (transactions.as_mut(), watched_intent) {
            record.reproduction = Some(attempted(&births, &intent)?);
        }
        for &idx in &intent_indices {
            let organism = &mut working[idx];
            organism
                .vitality
                .check(BudgetStage::Split, &organism.budget)?;
            let cleared = clear_tiny(&rules.tiny, organism, &mut tick_ledger)?;
            if let Some(record) = transactions
                .as_mut()
                .filter(|_| watch.organism == Some(organism.committed.id))
            {
                record.tiny = cleared;
            }
            if !organism.vitality.is_alive() {
                reserve_for(&mut retiring, 1, "retiring genome references")?;
                retiring.push(retiring_genome(organism.committed.id)?);
            }
            if let Some(ref mut fates) = precomputed_fates {
                match organism.vitality.fate()? {
                    Fate::Survives => {
                        fates.tile_specs[idx / fates.tile_len].2 += 1;
                        fates.total_survivors += 1;
                    }
                    Fate::Dies(stage) => {
                        fates.die_list.push((idx, stage));
                        late_dies = true;
                    }
                }
            }
        }
        // A parent exhausted by its accepted split was conservatively held
        // during birth admission. Its now-certain death also frees logical
        // space for introductions later in this phase.
        next_quota.stage_retirements(&retiring)?;
        drop(retiring);
        if late_dies && let Some(ref mut fates) = precomputed_fates {
            fates.die_list.sort_unstable_by_key(|&(idx, _)| idx);
        }
        if let Some(record) = transactions.as_mut() {
            record.closing = watch
                .organism
                .and_then(|id| find(working, id))
                .map_or(0.0, |organism| organism.budget.remaining());
        }

        // Every fate, in identity order; the deaths' residuals are settled.
        // The deaths are listed as they happened: phase 1's removals first.
        // Preserve `survivors` length on the parallel path so `set_len_reuse`
        // avoids serially zero-filling 42+ MB of `Organism` rows every tick.
        deaths.clear();
        deaths.append(&mut removals);
        let mut organisms = CompensatedSum::ZERO;
        let seconds = step.seconds_per_tick();
        // The contact models displace every survivor from the settled
        // positions, before any moves (crate::contact).
        let contacted = if let Some(bodies) = &rules.contact {
            contact_displacements(
                rules,
                bodies,
                population,
                decisions,
                working,
                contact,
                lanes.len(),
            )?;
            if rules.v2.trophallaxis().is_some()
                && contact.trophallaxis_summary.total_out_quanta > 0
            {
                tick_ledger.transfer(
                    Transfer::Trophallaxis,
                    contact.trophallaxis_summary.debited(),
                    contact.trophallaxis_summary.credited(),
                )?;
            }
            Some(&contact.displacements)
        } else {
            None
        };
        // Under contact inhibition, each survivor's push from the bodies it
        // overlapped; empty otherwise.
        let pressed = contact.pressed.as_slice();
        let next_polarities = if rules.v2.polarity().is_some() && rules.contact.is_some() {
            contact.next_polarities.as_slice()
        } else {
            &[]
        };
        let next_neighbor_h0 = if rules.v2.notch_delta().is_some() && rules.contact.is_some() {
            contact.neighbor_h0.as_slice()
        } else {
            &[]
        };
        let trophallaxis_deltas = if rules.v2.trophallaxis().is_some() && rules.contact.is_some() {
            contact.trophallaxis_delta_quanta.as_slice()
        } else {
            &[]
        };
        let next_velocities = if rules.v2.velocity_alignment().is_some() && rules.contact.is_some()
        {
            contact.next_velocities.as_slice()
        } else {
            &[]
        };
        if let Some(PrecomputedFates {
            tile_specs,
            total_survivors,
            die_list,
            ..
        }) = precomputed_fates
        {
            if total_survivors == 0 {
                survivors.clear();
            } else {
                set_len_reuse(survivors, total_survivors, rows[0]);
                set_len_reuse(survivor_energies, total_survivors, 0.0);
                struct BuildTile<'a> {
                    base: usize,
                    chunk: &'a [Working],
                    out: &'a mut [Organism],
                    energies: &'a mut [f64],
                }
                let mut build_tiles: Vec<BuildTile<'_>> = Vec::with_capacity(tile_specs.len());
                let mut rem_out = survivors.as_mut_slice();
                let mut rem_e = survivor_energies.as_mut_slice();
                for (base, len, surv_count) in tile_specs {
                    let (out_head, out_tail) = rem_out.split_at_mut(surv_count);
                    rem_out = out_tail;
                    let (e_head, e_tail) = rem_e.split_at_mut(surv_count);
                    rem_e = e_tail;
                    if surv_count > 0 {
                        build_tiles.push(BuildTile {
                            base,
                            chunk: &working[base..base + len],
                            out: out_head,
                            energies: e_head,
                        });
                    }
                }
                let inv_seconds = {
                    let bits = seconds.to_bits();
                    let sign = bits >> 63;
                    let exp = (bits >> 52) & 0x7FF;
                    let frac = bits & 0x000F_FFFF_FFFF_FFFF;
                    if sign == 0 && frac == 0 && (1..=2045).contains(&exp) {
                        Some(1.0 / seconds)
                    } else {
                        None
                    }
                };
                let plain_v1_survivors = trophallaxis_deltas.is_empty()
                    && contacted.is_none()
                    && next_velocities.is_empty()
                    && pressed.is_empty()
                    && next_polarities.is_empty()
                    && next_neighbor_h0.is_empty();
                flife_core::pool::try_parallel_tasks(
                    lanes.len(),
                    "phase 8 build survivors",
                    &mut build_tiles,
                    |_, tile| {
                        let mut out_iter = tile.out.iter_mut().zip(tile.energies.iter_mut());
                        if plain_v1_survivors {
                            if let Some(flat_values) = fused_flat_values {
                                let flat_rows = flat_values.as_chunks::<ACTION_WIDTH>().0;
                                if let Some(inv_dt) = inv_seconds {
                                    let chunk = tile.chunk;
                                    let mut idx = 0_usize;
                                    let mut out_idx = 0_usize;
                                    let out_slice = &mut *tile.out;
                                    let energy_slice = &mut *tile.energies;
                                    while idx + 4 <= chunk.len() && out_idx + 4 <= out_slice.len() {
                                        let o0 = &chunk[idx];
                                        let o1 = &chunk[idx + 1];
                                        let o2 = &chunk[idx + 2];
                                        let o3 = &chunk[idx + 3];
                                        let s0 = o0.decision_index as usize;
                                        let s1 = o1.decision_index as usize;
                                        let s2 = o2.decision_index as usize;
                                        let s3 = o3.decision_index as usize;
                                        if o0.vitality.is_alive()
                                            && o1.vitality.is_alive()
                                            && o2.vitality.is_alive()
                                            && o3.vitality.is_alive()
                                            && let (Some(r0), Some(r1), Some(r2), Some(r3)) = (
                                                flat_rows.get(s0),
                                                flat_rows.get(s1),
                                                flat_rows.get(s2),
                                                flat_rows.get(s3),
                                            )
                                        {
                                            // Stage all four 144 B random `flat_rows` gathers
                                            // upfront so DRAM misses overlap before writing
                                            // four `Organism` structs sequentially.
                                            let raw4 = [*r0, *r1, *r2, *r3];
                                            let org4 = [o0, o1, o2, o3];
                                            for k in 0..4 {
                                                let organism = org4[k];
                                                let energy = organism.budget.remaining();
                                                let committed = &organism.committed;
                                                let out = &mut out_slice[out_idx + k];
                                                out.id = committed.id;
                                                out.genome = committed.genome;
                                                out.parent = committed.parent;
                                                out.lineage = committed.lineage;
                                                out.generation = committed.generation;
                                                out.birth_tick = committed.birth_tick;
                                                out.position = organism.position;
                                                out.velocity = organism.velocity;
                                                out.energy = energy;
                                                out.energy_change_rate =
                                                    (energy - committed.energy) * inv_dt;
                                                out.held.write_v1_evaluated_finite(to, &raw4[k]);
                                                out.phase = committed.phase;
                                                out.cooldown_deadline = organism.cooldown_deadline;
                                                out.secretory_readiness =
                                                    organism.secretory_readiness;
                                                out.emission_cooldown_deadline =
                                                    organism.emission_cooldown_deadline;
                                                out.polarity = committed.polarity;
                                                out.last_neighbor_h0 = 0.0;
                                                energy_slice[out_idx + k] = energy;
                                            }
                                            idx += 4;
                                            out_idx += 4;
                                            continue;
                                        }
                                        for organism in &chunk[idx..idx + 4] {
                                            if !organism.vitality.is_alive() {
                                                continue;
                                            }
                                            if out_idx < out_slice.len() {
                                                let energy = organism.budget.remaining();
                                                let committed = &organism.committed;
                                                let s_idx = organism.decision_index as usize;
                                                let raw_arr =
                                                    flat_rows.get(s_idx).ok_or_else(|| {
                                                        CoreError::StateConflict {
                                                            operation: "phase 8 build survivors",
                                                            detail: format!(
                                                                "flat output index {s_idx} out of bounds"
                                                            ),
                                                        }
                                                    })?;
                                                let out = &mut out_slice[out_idx];
                                                out.id = committed.id;
                                                out.genome = committed.genome;
                                                out.parent = committed.parent;
                                                out.lineage = committed.lineage;
                                                out.generation = committed.generation;
                                                out.birth_tick = committed.birth_tick;
                                                out.position = organism.position;
                                                out.velocity = organism.velocity;
                                                out.energy = energy;
                                                out.energy_change_rate =
                                                    (energy - committed.energy) * inv_dt;
                                                out.held.write_v1_evaluated_finite(to, raw_arr);
                                                out.phase = committed.phase;
                                                out.cooldown_deadline = organism.cooldown_deadline;
                                                out.secretory_readiness =
                                                    organism.secretory_readiness;
                                                out.emission_cooldown_deadline =
                                                    organism.emission_cooldown_deadline;
                                                out.polarity = committed.polarity;
                                                out.last_neighbor_h0 = 0.0;
                                                energy_slice[out_idx] = energy;
                                                out_idx += 1;
                                            }
                                        }
                                        idx += 4;
                                    }
                                    for organism in &chunk[idx..] {
                                        if !organism.vitality.is_alive() {
                                            continue;
                                        }
                                        if out_idx < out_slice.len() {
                                            let energy = organism.budget.remaining();
                                            let committed = &organism.committed;
                                            let s_idx = organism.decision_index as usize;
                                            let raw_arr = flat_rows.get(s_idx).ok_or_else(
                                                || CoreError::StateConflict {
                                                    operation: "phase 8 build survivors",
                                                    detail: format!(
                                                        "flat output index {s_idx} out of bounds"
                                                    ),
                                                },
                                            )?;
                                            let out = &mut out_slice[out_idx];
                                            out.id = committed.id;
                                            out.genome = committed.genome;
                                            out.parent = committed.parent;
                                            out.lineage = committed.lineage;
                                            out.generation = committed.generation;
                                            out.birth_tick = committed.birth_tick;
                                            out.position = organism.position;
                                            out.velocity = organism.velocity;
                                            out.energy = energy;
                                            out.energy_change_rate =
                                                (energy - committed.energy) * inv_dt;
                                            out.held.write_v1_evaluated_finite(to, raw_arr);
                                            out.phase = committed.phase;
                                            out.cooldown_deadline = organism.cooldown_deadline;
                                            out.secretory_readiness = organism.secretory_readiness;
                                            out.emission_cooldown_deadline =
                                                organism.emission_cooldown_deadline;
                                            out.polarity = committed.polarity;
                                            out.last_neighbor_h0 = 0.0;
                                            energy_slice[out_idx] = energy;
                                            out_idx += 1;
                                        }
                                    }
                                } else {
                                    for organism in tile.chunk {
                                        if !organism.vitality.is_alive() {
                                            continue;
                                        }
                                        if let Some((out, out_energy)) = out_iter.next() {
                                            let energy = organism.budget.remaining();
                                            let committed = &organism.committed;
                                            let s_idx = organism.decision_index as usize;
                                            let raw_arr = flat_rows.get(s_idx).ok_or_else(
                                                || CoreError::StateConflict {
                                                    operation: "phase 8 build survivors",
                                                    detail: format!(
                                                        "flat output index {s_idx} out of bounds"
                                                    ),
                                                },
                                            )?;
                                            out.id = committed.id;
                                            out.genome = committed.genome;
                                            out.parent = committed.parent;
                                            out.lineage = committed.lineage;
                                            out.generation = committed.generation;
                                            out.birth_tick = committed.birth_tick;
                                            out.position = organism.position;
                                            out.velocity = organism.velocity;
                                            out.energy = energy;
                                            out.energy_change_rate =
                                                (energy - committed.energy) / seconds;
                                            out.held.write_v1_evaluated_finite(to, raw_arr);
                                            out.phase = committed.phase;
                                            out.cooldown_deadline = organism.cooldown_deadline;
                                            out.secretory_readiness = organism.secretory_readiness;
                                            out.emission_cooldown_deadline =
                                                organism.emission_cooldown_deadline;
                                            out.polarity = committed.polarity;
                                            out.last_neighbor_h0 = 0.0;
                                            *out_energy = energy;
                                        }
                                    }
                                }
                            } else if let Some(inv_dt) = inv_seconds {
                                for organism in tile.chunk {
                                    if !organism.vitality.is_alive() {
                                        continue;
                                    }
                                    if let Some((out, out_energy)) = out_iter.next() {
                                        let energy = organism.budget.remaining();
                                        let committed = &organism.committed;
                                        out.id = committed.id;
                                        out.genome = committed.genome;
                                        out.parent = committed.parent;
                                        out.lineage = committed.lineage;
                                        out.generation = committed.generation;
                                        out.birth_tick = committed.birth_tick;
                                        out.position = organism.position;
                                        out.velocity = organism.velocity;
                                        out.energy = energy;
                                        out.energy_change_rate =
                                            (energy - committed.energy) * inv_dt;
                                        out.held
                                            .copy_active_from(&organism.decision(decisions).held);
                                        out.phase = committed.phase;
                                        out.cooldown_deadline = organism.cooldown_deadline;
                                        out.secretory_readiness = organism.secretory_readiness;
                                        out.emission_cooldown_deadline =
                                            organism.emission_cooldown_deadline;
                                        out.polarity = committed.polarity;
                                        out.last_neighbor_h0 = 0.0;
                                        *out_energy = energy;
                                    }
                                }
                            } else {
                                for organism in tile.chunk {
                                    if !organism.vitality.is_alive() {
                                        continue;
                                    }
                                    if let Some((out, out_energy)) = out_iter.next() {
                                        let energy = organism.budget.remaining();
                                        let committed = &organism.committed;
                                        out.id = committed.id;
                                        out.genome = committed.genome;
                                        out.parent = committed.parent;
                                        out.lineage = committed.lineage;
                                        out.generation = committed.generation;
                                        out.birth_tick = committed.birth_tick;
                                        out.position = organism.position;
                                        out.velocity = organism.velocity;
                                        out.energy = energy;
                                        out.energy_change_rate =
                                            (energy - committed.energy) / seconds;
                                        out.held
                                            .copy_active_from(&organism.decision(decisions).held);
                                        out.phase = committed.phase;
                                        out.cooldown_deadline = organism.cooldown_deadline;
                                        out.secretory_readiness = organism.secretory_readiness;
                                        out.emission_cooldown_deadline =
                                            organism.emission_cooldown_deadline;
                                        out.polarity = committed.polarity;
                                        out.last_neighbor_h0 = 0.0;
                                        *out_energy = energy;
                                    }
                                }
                            }
                            return Ok(());
                        }
                        for (offset, organism) in tile.chunk.iter().enumerate() {
                            if !organism.vitality.is_alive() {
                                continue;
                            }
                            let index = tile.base + offset;
                            #[expect(
                                clippy::cast_precision_loss,
                                reason = "signed per-organism quantum delta is exact in f64 for |delta_k| <= 2^53"
                            )]
                            let trophallaxis_delta = trophallaxis_deltas
                                .get(index)
                                .copied()
                                .map_or(0.0, |k| (k as f64) * TROPHALLAXIS_QUANTUM);
                            let energy = if trophallaxis_delta != 0.0 {
                                let updated = organism.budget.remaining() + trophallaxis_delta;
                                if !updated.is_finite() || updated <= 0.0 {
                                    return Err(CoreError::NumericalInvalid {
                                        quantity: "trophallaxis survivor energy",
                                        detail: format!(
                                            "{} post-trophallaxis energy {updated:?} is not finite and positive",
                                            organism.committed.id
                                        ),
                                    });
                                }
                                updated
                            } else {
                                organism.budget.remaining()
                            };
                            let position = match contacted.and_then(|moves| moves.get(index)) {
                                Some(&[dx, dy]) if dx != 0.0 || dy != 0.0 => {
                                    rules.grid.wrap_position([
                                        organism.position[0] + dx,
                                        organism.position[1] + dy,
                                    ])?
                                }
                                _ => organism.position,
                            };
                            let base_velocity = next_velocities
                                .get(index)
                                .copied()
                                .unwrap_or(organism.velocity);
                            let velocity = match (pressed.get(index), &rules.contact) {
                                (Some(&push), Some(bodies)) => {
                                    inhibited(base_velocity, push, bodies.inhibition)
                                }
                                _ => base_velocity,
                            };
                            let polarity = next_polarities
                                .get(index)
                                .copied()
                                .unwrap_or(organism.committed.polarity);
                            let last_neighbor_h0 =
                                next_neighbor_h0.get(index).copied().unwrap_or(0.0);
                            if let Some((out, out_energy)) = out_iter.next() {
                                let committed = &organism.committed;
                                out.id = committed.id;
                                out.genome = committed.genome;
                                out.parent = committed.parent;
                                out.lineage = committed.lineage;
                                out.generation = committed.generation;
                                out.birth_tick = committed.birth_tick;
                                out.position = position;
                                out.velocity = velocity;
                                out.energy = energy;
                                out.energy_change_rate = match inv_seconds {
                                    Some(inv_dt) => (energy - committed.energy) * inv_dt,
                                    None => (energy - committed.energy) / seconds,
                                };
                                if let Some(flat_values) = fused_flat_values {
                                    let s_idx = organism.decision_index as usize;
                                    let raw_arr = flat_values
                                        .get(s_idx * ACTION_WIDTH..(s_idx + 1) * ACTION_WIDTH)
                                        .and_then(|s| s.first_chunk::<ACTION_WIDTH>())
                                        .ok_or_else(|| CoreError::StateConflict {
                                            operation: "phase 8 build survivors",
                                            detail: format!(
                                                "flat output index {s_idx} out of bounds"
                                            ),
                                        })?;
                                    out.held.write_v1_evaluated_finite(to, raw_arr);
                                } else {
                                    out.held
                                        .copy_active_from(&organism.decision(decisions).held);
                                }
                                out.phase = committed.phase;
                                out.cooldown_deadline = organism.cooldown_deadline;
                                out.secretory_readiness = organism.secretory_readiness;
                                out.emission_cooldown_deadline =
                                    organism.emission_cooldown_deadline;
                                out.polarity = polarity;
                                out.last_neighbor_h0 = last_neighbor_h0;
                                *out_energy = energy;
                            }
                        }
                        Ok(())
                    },
                )?;
                for &energy in &survivor_energies[..total_survivors] {
                    organisms.add(energy);
                }
                if !trophallaxis_deltas.is_empty()
                    && let (Some(watched_id), Some(record)) =
                        (watch.organism, transactions.as_mut())
                    && let Ok(index) = working.binary_search_by_key(&watched_id, |o| o.committed.id)
                    && working[index].vitality.is_alive()
                {
                    #[expect(
                        clippy::cast_precision_loss,
                        reason = "signed per-organism quantum delta is exact in f64 for |delta_k| <= 2^53"
                    )]
                    let trophallaxis_delta = trophallaxis_deltas
                        .get(index)
                        .copied()
                        .map_or(0.0, |k| (k as f64) * TROPHALLAXIS_QUANTUM);
                    if trophallaxis_delta != 0.0 {
                        record.trophallaxis_delta = trophallaxis_delta;
                        record.closing = working[index].budget.remaining() + trophallaxis_delta;
                    }
                }
            }
            let mut di = 0_usize;
            let mut ti = 0_usize;
            while di < die_list.len() || ti < tick_toxicity_lysed.len() {
                let next_die = die_list.get(di).map_or(usize::MAX, |&(i, _)| i);
                let next_tox = tick_toxicity_lysed.get(ti).map_or(usize::MAX, |&(i, _)| i);
                let index = next_die.min(next_tox);
                let death_stage = if next_die == index {
                    let stage = die_list[di].1;
                    di += 1;
                    Some(stage)
                } else {
                    None
                };
                let tox_lysed = if next_tox == index {
                    let amount = tick_toxicity_lysed[ti].1;
                    ti += 1;
                    amount
                } else {
                    0.0
                };
                let organism = &working[index];
                // By identity after a removal, as for the births above.
                let genome = ordered_slots
                    .get(index)
                    .copied()
                    .and_then(|slot| {
                        let s = slot as usize;
                        (population.id_at_slot(s) == Some(organism.committed.id))
                            .then(|| population.genome_and_arena_at_slot(s).0)
                            .flatten()
                    })
                    .or_else(|| population.genome(organism.committed.id))
                    .ok_or_else(|| CoreError::StateConflict {
                        operation: "read genome",
                        detail: format!("{} has no genome", organism.committed.id),
                    })?;
                let recurrent_h0 = if fused_flat_values.is_some() {
                    0.0_f32
                } else {
                    organism.decision(decisions).held.recurrent_state_array()[0]
                };
                stage_death_and_lysis(
                    rules,
                    &rows[index],
                    organism,
                    genome,
                    recurrent_h0,
                    to,
                    death_stage,
                    tox_lysed,
                    recycling,
                    &mut tick_ledger,
                    deaths,
                )?;
            }
        } else {
            let mut death_genomes = population.ascending();
            let mut tox_cursor = 0_usize;
            survivors.clear();
            for (index, organism) in working.iter().enumerate() {
                emitted += usize::from(organism.emitted);
                let tox_lysed = if tick_toxicity_lysed
                    .get(tox_cursor)
                    .is_some_and(|&(i, _)| i == index)
                {
                    let amount = tick_toxicity_lysed[tox_cursor].1;
                    tox_cursor += 1;
                    amount
                } else {
                    0.0
                };
                match organism.vitality.fate()? {
                    Fate::Survives => {
                        if tox_lysed > 0.0 {
                            let genome =
                                death_genomes.next(organism.committed.id).0.ok_or_else(|| {
                                    CoreError::StateConflict {
                                        operation: "read genome",
                                        detail: format!("{} has no genome", organism.committed.id),
                                    }
                                })?;
                            let recurrent_h0 = if fused_flat_values.is_some() {
                                0.0_f32
                            } else {
                                organism.decision(decisions).held.recurrent_state_array()[0]
                            };
                            stage_death_and_lysis(
                                rules,
                                &rows[index],
                                organism,
                                genome,
                                recurrent_h0,
                                to,
                                None,
                                tox_lysed,
                                recycling,
                                &mut tick_ledger,
                                deaths,
                            )?;
                        }
                        #[expect(
                            clippy::cast_precision_loss,
                            reason = "signed per-organism quantum delta is exact in f64 for |delta_k| <= 2^53"
                        )]
                        let trophallaxis_delta = trophallaxis_deltas
                            .get(index)
                            .copied()
                            .map_or(0.0, |k| (k as f64) * TROPHALLAXIS_QUANTUM);
                        let energy = if trophallaxis_delta != 0.0 {
                            let updated = organism.budget.remaining() + trophallaxis_delta;
                            if !updated.is_finite() || updated <= 0.0 {
                                return Err(CoreError::NumericalInvalid {
                                    quantity: "trophallaxis survivor energy",
                                    detail: format!(
                                        "{} post-trophallaxis energy {updated:?} is not finite and positive",
                                        organism.committed.id
                                    ),
                                });
                            }
                            updated
                        } else {
                            organism.budget.remaining()
                        };
                        if trophallaxis_delta != 0.0
                            && let Some(record) = transactions
                                .as_mut()
                                .filter(|_| watch.organism == Some(organism.committed.id))
                        {
                            record.trophallaxis_delta = trophallaxis_delta;
                            record.closing = energy;
                        }
                        organisms.add(energy);
                        let position = match contacted.and_then(|moves| moves.get(index)) {
                            Some(&[dx, dy]) if dx != 0.0 || dy != 0.0 => {
                                rules.grid.wrap_position([
                                    organism.position[0] + dx,
                                    organism.position[1] + dy,
                                ])?
                            }
                            _ => organism.position,
                        };
                        let base_velocity = next_velocities
                            .get(index)
                            .copied()
                            .unwrap_or(organism.velocity);
                        let velocity = match (pressed.get(index), &rules.contact) {
                            (Some(&push), Some(bodies)) => {
                                inhibited(base_velocity, push, bodies.inhibition)
                            }
                            _ => base_velocity,
                        };
                        let polarity = next_polarities
                            .get(index)
                            .copied()
                            .unwrap_or(organism.committed.polarity);
                        let last_neighbor_h0 = next_neighbor_h0.get(index).copied().unwrap_or(0.0);
                        let committed = &organism.committed;
                        let held = if let Some(flat_values) = fused_flat_values {
                            let s_idx = organism.decision_index as usize;
                            let raw_arr = flat_values
                                .get(s_idx * ACTION_WIDTH..(s_idx + 1) * ACTION_WIDTH)
                                .and_then(|s| s.first_chunk::<ACTION_WIDTH>())
                                .ok_or_else(|| CoreError::StateConflict {
                                    operation: "phase 8 build survivors",
                                    detail: format!("flat output index {s_idx} out of bounds"),
                                })?;
                            let mut h = HeldOutput::INVALID;
                            h.write_v1_evaluated_finite(to, raw_arr);
                            h
                        } else {
                            organism.decision(decisions).held
                        };
                        survivors.push(Organism {
                            id: committed.id,
                            genome: committed.genome,
                            parent: committed.parent,
                            lineage: committed.lineage,
                            generation: committed.generation,
                            birth_tick: committed.birth_tick,
                            position,
                            velocity,
                            energy,
                            energy_change_rate: (energy - committed.energy) / seconds,
                            held,
                            phase: committed.phase,
                            cooldown_deadline: organism.cooldown_deadline,
                            secretory_readiness: organism.secretory_readiness,
                            emission_cooldown_deadline: organism.emission_cooldown_deadline,
                            polarity,
                            last_neighbor_h0,
                        });
                    }
                    Fate::Dies(stage) => {
                        let genome =
                            death_genomes.next(organism.committed.id).0.ok_or_else(|| {
                                CoreError::StateConflict {
                                    operation: "read genome",
                                    detail: format!("{} has no genome", organism.committed.id),
                                }
                            })?;
                        let recurrent_h0 = if fused_flat_values.is_some() {
                            0.0_f32
                        } else {
                            organism.decision(decisions).held.recurrent_state_array()[0]
                        };
                        stage_death_and_lysis(
                            rules,
                            &rows[index],
                            organism,
                            genome,
                            recurrent_h0,
                            to,
                            Some(stage),
                            tox_lysed,
                            recycling,
                            &mut tick_ledger,
                            deaths,
                        )?;
                    }
                }
            }
        }
        let attempted = requests.len();
        let (born, rejected, refused) = births.into_parts();
        // Room for the births and every introduction in `interventions` that
        // the population bound admits, so appending introductions never grows
        // `entrants` (FL-043) without reserving `maximum_population - survivors`
        // (~240k entries / ~240 MB on 400k worlds) on normal ticks with zero
        // introductions.
        let mut entrants = Vec::new();
        let max_remaining = capacity_of(rules)?.saturating_sub(survivors.len());
        let intro_requested = interventions
            .iter()
            .filter_map(|item| match *item {
                Intervention::IntroduceOrganisms { count, .. }
                | Intervention::IntroduceClones { count, .. } => usize::try_from(count).ok(),
                _ => None,
            })
            .fold(0_usize, usize::saturating_add);
        let entrants_needed = born
            .len()
            .saturating_add(intro_requested)
            .min(max_remaining.max(born.len()));
        reserve_for(&mut entrants, entrants_needed, "entrants")?;
        let mut born_events = Vec::with_capacity(born.len());
        for birth in born {
            let parent = birth.parent;
            let inherited_from = birth.inherited_from;
            let topology = birth.genome.topology();
            let (entrant, record) = Entrant::born(birth);
            organisms.add(entrant.organism.energy);
            born_events.push(BirthEvent {
                child: entrant.organism.id,
                parent,
                inherited_from,
                genome: entrant.organism.genome,
                topology,
                record,
            });
            entrants.push(entrant);
        }
        // The introductions enter after the births, in sealed order, each
        // all or none.
        let first_introduced = entrants.len();
        intervention::introduce(
            from,
            interventions,
            &intervention::Founding {
                rng: &rules.rng,
                grid: &rules.grid,
                catalog: &rules.catalog,
                limits: &rules.limits,
                initial_scale: rules.initial_scale,
                interval: rules.interval,
                cooldown: rules.reproduction.rules().cooldown,
                maximum_population: rules.maximum_population,
                pcp_polarity: rules.v2.polarity().is_some(),
            },
            population,
            survivors.len(),
            &mut next_identities,
            &mut next_quota,
            &mut entrants,
            &mut tick_ledger,
            &mut applied,
        )?;
        let introduced = entrants.get(first_introduced..).unwrap_or(&[]);
        let mut introductions = Vec::with_capacity(introduced.len());
        for entrant in introduced {
            organisms.add(entrant.organism.energy);
            introductions.push(IntroductionEvent {
                organism: entrant.organism.id,
                genome: entrant.organism.genome,
                topology: entrant.genome.topology(),
            });
        }
        applied.sort_by_key(|intervention| intervention.position);

        // Phase 9: the grants' debits, then the paid deposits, recycling, and
        // any non-empty V2-11 byproducts, reduced into the next field. On the
        // CPU path all Carrier-0 deposit streams fuse into one worker-pool
        // dispatch via `apply_deposit_streams_to_carrier_on` (bit-identical
        // sequential per-cell order).
        let (_, next) = field.stage();
        let workers = field_work.workers();
        let mut fused_byproducts: Option<DepositSummary> = None;
        if let Some(trail_deposits) = trail_emissions.as_mut().filter(|_| next.is_dual_carrier()) {
            let (emitted_c0, recycled_summary, emitted_c1) = if fields.backend.is_none() {
                if !precomputed_grants_applied {
                    apply_grants_on(next, grants, workers)?;
                }
                let (emitted_c0, recycled_summary) = if let Some(bp) = byproducts.as_mut()
                    && !bp.is_empty()
                {
                    let mut summaries = [None; 3];
                    apply_deposit_streams_to_carrier_on(
                        next,
                        &mut [emissions, recycling, bp],
                        next.carrier0(),
                        workers,
                        &mut summaries,
                    )?;
                    let [Some(em), Some(rec), Some(bp_summary)] = summaries else {
                        return Err(CoreError::StateConflict {
                            operation: "reduce field deposits",
                            detail: "missing deposit summaries for fused dual-carrier reduction"
                                .to_owned(),
                        });
                    };
                    fused_byproducts = Some(bp_summary);
                    (em, rec)
                } else {
                    let mut summaries = [None; 2];
                    apply_deposit_streams_to_carrier_on(
                        next,
                        &mut [emissions, recycling],
                        next.carrier0(),
                        workers,
                        &mut summaries,
                    )?;
                    let [Some(em), Some(rec)] = summaries else {
                        return Err(CoreError::StateConflict {
                            operation: "reduce field deposits",
                            detail: "missing deposit summaries for Carrier 0 reduction".to_owned(),
                        });
                    };
                    (em, rec)
                };
                let c1 = next.carrier1().ok_or_else(|| CoreError::LayoutMismatch {
                    buffer: "field",
                    detail: "Carrier 1 missing on dual-carrier field".to_owned(),
                })?;
                let emitted_c1 = apply_deposits_to_carrier_on(next, trail_deposits, c1, workers)?;
                (emitted_c0, recycled_summary, emitted_c1)
            } else {
                let ([emitted_c0, recycled_summary], emitted_c1) = reduce_dual_carrier_with(
                    next,
                    grants,
                    [emissions, recycling],
                    trail_deposits,
                    workers,
                    fields,
                )?;
                (emitted_c0, recycled_summary, emitted_c1)
            };
            let debited = total_emission_paid
                .value()
                .max(emitted_c0.paid + emitted_c1.paid);
            let credited = (emitted_c0.applied + emitted_c1.applied).min(debited);
            tick_ledger.transfer(Transfer::Emission, debited, credited)?;
            recycled_summary.record(&mut tick_ledger, Transfer::Recycling)?;
        } else if fields.backend.is_none() {
            if !precomputed_grants_applied {
                apply_grants_on(next, grants, workers)?;
            }
            let (emitted_summary, recycled_summary) = if let Some(bp) = byproducts.as_mut()
                && !bp.is_empty()
            {
                let mut summaries = [None; 3];
                apply_deposit_streams_to_carrier_on(
                    next,
                    &mut [emissions, recycling, bp],
                    next.carrier0(),
                    workers,
                    &mut summaries,
                )?;
                let [Some(em), Some(rec), Some(bp_summary)] = summaries else {
                    return Err(CoreError::StateConflict {
                        operation: "reduce field deposits",
                        detail: "missing deposit summaries for fused reduction".to_owned(),
                    });
                };
                fused_byproducts = Some(bp_summary);
                (em, rec)
            } else {
                let mut summaries = [None; 2];
                apply_deposit_streams_to_carrier_on(
                    next,
                    &mut [emissions, recycling],
                    next.carrier0(),
                    workers,
                    &mut summaries,
                )?;
                let [Some(em), Some(rec)] = summaries else {
                    return Err(CoreError::StateConflict {
                        operation: "reduce field deposits",
                        detail: "missing deposit summaries for emissions and recycling".to_owned(),
                    });
                };
                (em, rec)
            };
            emitted_summary.record(&mut tick_ledger, Transfer::Emission)?;
            recycled_summary.record(&mut tick_ledger, Transfer::Recycling)?;
        } else {
            let mut summaries = [None; 2];
            reduce_field_with(
                next,
                grants,
                &mut [
                    (emissions, CarrierSpec::Carrier0),
                    (recycling, CarrierSpec::Carrier0),
                ],
                &mut summaries,
                workers,
                fields,
            )?;
            let [Some(emitted_summary), Some(recycled_summary)] = summaries else {
                return Err(CoreError::StateConflict {
                    operation: "reduce field deposits",
                    detail: "missing deposit reduction summaries for emissions and recycling"
                        .to_owned(),
                });
            };
            emitted_summary.record(&mut tick_ledger, Transfer::Emission)?;
            recycled_summary.record(&mut tick_ledger, Transfer::Recycling)?;
        }
        if let Some(byproducts) = byproducts.as_mut() {
            let byproduct_summary = if let Some(summary) = fused_byproducts {
                summary
            } else if byproducts.is_empty() {
                DepositSummary::default()
            } else {
                apply_deposits_to_carrier_on(next, byproducts, next.carrier0(), workers)?
            };
            byproduct_summary.record(&mut tick_ledger, Transfer::MetabolicByproduct)?;
        }

        // Phase 10: invariants, accounting and the population's commit. The
        // field's check runs on the field backend if the world has one
        // (FL-032), strictly read-only before any plan §11.5 moment-only
        // contraction so genuine INV-02 violations (> 1e-5) always fail.
        // `field_summary.energy_total` sums `e_0` (+ `e_1`) in exact ascending
        // cell order and plan §11.5 cone contraction never touches energy, so
        // `field_summary.energy_total` is bit-identical to `next.energy_total()`.
        let (field_summary, cone_contraction) = check_field_with(
            next,
            rules.profile.cone,
            rules.profile.cone_contraction_trigger(),
            workers,
            fields,
        )?;
        let closing = Holdings::new(field_summary.energy_total, organisms.value())?;
        let closure = tick_ledger.close(closing)?;
        let mut next_ledger = ledger.clone();
        let cumulative = next_ledger.commit(&closure)?;
        let checked = population.check_tick_staged_on(
            to,
            survivors,
            deaths,
            &entrants,
            &next_quota,
            lanes.len(),
        )?;

        let count =
            u64::try_from(deaths.len() + entrants.len()).map_err(|_| CoreError::Overflow {
                quantity: "event cursor",
            })?;
        let end = events.checked_add(count).ok_or(CoreError::Overflow {
            quantity: "event cursor",
        })?;
        let report = TickReport {
            from,
            tick: to,
            epoch: next_epoch,
            events: *events..end,
            input_population: population.len(),
            input_parameters: quota.logical_bytes() / quota.dtype().bytes(),
            live: survivors.len() + entrants.len(),
            evaluated: work.organisms,
            evaluated_parameters: work.parameters,
            emitted,
            attempted,
            births: born_events,
            introductions,
            rejected,
            refused,
            deaths: deaths.clone(),
            uptake,
            field_step,
            field: field_summary,
            cone_contraction,
            closure,
            ledger: cumulative,
            interventions: applied,
        };
        Ok(Prepared::Ready(Box::new(Staged {
            tick: to,
            epoch: next_epoch,
            events: end,
            checked,
            births: entrants,
            ledger: next_ledger,
            quota: next_quota,
            identities: next_identities,
            paths: next_paths,
            source_overrides: next_source_overrides,
            source_translations: next_source_translations,
            sensed,
            sensed_state,
            sensed_trail,
            sensed_crowding,
            sensed_notch_delta,
            transactions,
            report,
        })))
    }
}

/// Stage the sparse source table only when a boundary edits it. Its capacity
/// is bounded by the number of sources, including when commands repeatedly
/// replace the same source. No committed settings change before publication.
fn stage_source_edits(
    current: &[SourceOverride],
    source_count: usize,
    interventions: &[Intervention],
    tick: Tick,
    applied: &mut Vec<AppliedIntervention>,
) -> Result<Option<Vec<SourceOverride>>, CoreError> {
    if !interventions
        .iter()
        .any(|entry| matches!(entry, Intervention::EditSource { .. }))
    {
        return Ok(None);
    }
    let mut next = Vec::new();
    next.try_reserve_exact(source_count)
        .map_err(|_| CoreError::AllocationFailed {
            buffer: "source overrides",
            bytes: bytes_for::<SourceOverride>(source_count),
        })?;
    next.extend_from_slice(current);
    for (position, intervention) in interventions.iter().enumerate() {
        let Intervention::EditSource {
            source,
            power,
            direction,
        } = *intervention
        else {
            continue;
        };
        let entry = SourceOverride {
            source: SourceId::new(source),
            power,
            direction,
        };
        match next.binary_search_by_key(&source, |entry| entry.source.get()) {
            Ok(index) => next[index] = entry,
            Err(index) => next.insert(index, entry),
        }
        applied.push(AppliedIntervention {
            tick,
            position,
            intervention: *intervention,
            applied: 0.0,
            removed: 0,
            introduced: 0,
        });
    }
    Ok(Some(next))
}

/// Translate two wrapped coordinates, preserving ordinary add-then-wrap
/// arithmetic. The alternate sum only handles extreme finite world sides
/// whose two wrapped coordinates would overflow before wrapping.
fn translate_source_position(
    grid: &FieldGrid,
    position: [f64; 2],
    offset: [f64; 2],
) -> Result<[f64; 2], CoreError> {
    let mut translated = [0.0; 2];
    for (axis, length) in [grid.world_width(), grid.world_height()]
        .into_iter()
        .enumerate()
    {
        let sum = position[axis] + offset[axis];
        translated[axis] = if sum.is_finite() {
            sum
        } else {
            (position[axis] - length) + offset[axis]
        };
    }
    grid.wrap_position(translated)
}

/// Only spatial commands allocate a candidate offset table. Empty offsets
/// are omitted, so a whole-period shift leaves the scientific state alone.
fn stage_source_shifts(
    current: &[SourceTranslation],
    source_count: usize,
    grid: &FieldGrid,
    interventions: &[Intervention],
    tick: Tick,
    applied: &mut Vec<AppliedIntervention>,
) -> Result<Option<Vec<SourceTranslation>>, CoreError> {
    if !interventions
        .iter()
        .any(|entry| matches!(entry, Intervention::ShiftSource { .. }))
    {
        return Ok(None);
    }
    let mut next = Vec::new();
    next.try_reserve_exact(source_count)
        .map_err(|_| CoreError::AllocationFailed {
            buffer: "source translations",
            bytes: bytes_for::<SourceTranslation>(source_count),
        })?;
    next.extend_from_slice(current);
    for (position, intervention) in interventions.iter().enumerate() {
        let Intervention::ShiftSource {
            source,
            displacement,
        } = *intervention
        else {
            continue;
        };
        let at = next.binary_search_by_key(&source, |entry| entry.source.get());
        let previous = match at {
            Ok(index) => next[index].offset,
            Err(_) => [0.0; 2],
        };
        let offset = translate_source_position(grid, previous, grid.wrap_position(displacement)?)?;
        let entry = SourceTranslation {
            source: SourceId::new(source),
            offset,
        };
        match (at, offset == [0.0; 2]) {
            (Ok(index), true) => {
                next.remove(index);
            }
            (Ok(index), false) => next[index] = entry,
            (Err(index), false) => next.insert(index, entry),
            (Err(_), true) => {}
        }
        applied.push(AppliedIntervention {
            tick,
            position,
            intervention: *intervention,
            applied: 0.0,
            removed: 0,
            introduced: 0,
        });
    }
    Ok(Some(next))
}

/// A founder's initial position, uniform on the torus (A.3 item 1): words 0
/// and 1 of `(founders, organism, 0, lane (0, position, 0), 0)` as half-open
/// uniforms, scaled to the world.
///
/// # Errors
/// As [`FieldGrid::wrap_position`], which does not fail for these draws.
pub fn founder_position(
    rng: &SemanticRng,
    grid: &FieldGrid,
    organism: OrganismId,
) -> Result<[f64; 2], CoreError> {
    let [u, v] = founder_draws(rng, organism)?;
    grid.wrap_position([u * grid.world_width(), v * grid.world_height()])
}

/// A founder's initial unit apical-basal polarity vector (`V2-08`,
/// `pcp-polarity`): uniform angle on `[0, 2π)` from word 0 of
/// `(founders, organism, 0, lane (0, direction, 0x0802), 0)` via
/// host-independent [`sin_cos_turns`].
///
/// # Errors
/// [`CoreError::NumericalInvalid`] for a degenerate draw; [`CoreError::Overflow`]
/// for lane construction.
pub fn founder_polarity(rng: &SemanticRng, organism: OrganismId) -> Result<[f64; 2], CoreError> {
    let [word, ..] = rng.block(Address {
        stream: Stream::Founders,
        entity: organism.get(),
        ordinal: 0,
        lane: Lane::new(0, LaneKind::Direction, 0x0802)?,
        draw: 0,
    });
    let (sin, cos) =
        sin_cos_turns(half_open_unit(word)).ok_or_else(|| CoreError::NumericalInvalid {
            quantity: "founder polarity angle",
            detail: format!("word {word:#018x} left the unit interval"),
        })?;
    let norm = cos.hypot(sin);
    if !norm.is_finite() || norm <= 0.0 {
        return Err(CoreError::NumericalInvalid {
            quantity: "founder polarity",
            detail: format!("polarity [{cos:?}, {sin:?}] has nonpositive norm"),
        });
    }
    Ok([cos / norm, sin / norm])
}

/// The two half-open uniforms behind a founder's position: words 0 and 1 of
/// `(founders, organism, 0, lane (0, position, 0), 0)`. An introduced
/// organism scales them into its cell.
///
/// # Errors
/// As [`Lane::new`], which does not fail for this lane.
pub(crate) fn founder_draws(
    rng: &SemanticRng,
    organism: OrganismId,
) -> Result<[f64; 2], CoreError> {
    let [first, second, ..] = rng.block(Address {
        stream: Stream::Founders,
        entity: organism.get(),
        ordinal: 0,
        lane: Lane::new(0, LaneKind::Position, 0)?,
        draw: 0,
    });
    Ok([half_open_unit(first), half_open_unit(second)])
}

/// `path` advanced to the segment that contains `tick`.
fn path_at(mut path: SeededPath, tick: Tick, rules: &Rules) -> Result<SeededPath, CoreError> {
    loop {
        let end = path
            .ordinal()
            .checked_add(1)
            .and_then(|next| next.checked_mul(path.segment().ticks()))
            .ok_or(CoreError::Overflow {
                quantity: "source path tick",
            })?;
        if tick.get() < end {
            return Ok(path);
        }
        path = path.next(&rules.rng, &rules.grid, rules.step)?;
    }
}

/// `Σ E` over the live organisms in identity order, compensated: the
/// organisms' holdings.
/// The configuration's sources at their seeded centers: fixed for the run.
fn initial_sources(config: &ValidatedConfig, rules: &Rules) -> Result<Vec<Source>, CoreError> {
    let model = config.config();
    (0..model.sources.count)
        .map(|index| {
            initial_source(
                &rules.rng,
                &rules.grid,
                SourceId::new(index),
                model.sources.power_per_source,
            )
        })
        .collect()
}

/// Per-source heterogeneous Gaussian kernels when `V2-02` (`oases`) is active;
/// empty (0 bytes) on `v1` or when `oases` is disabled.
fn initial_source_kernels(
    rules: &Rules,
    sources: &[Source],
) -> Result<Vec<SourceKernel>, CoreError> {
    match rules.v2.oases() {
        Some(oases) => oases.seed_kernels(&rules.rng, &rules.kernel, sources),
        None => Ok(Vec::new()),
    }
}

impl Scratch {
    /// Empty scratch for `sources` sources at the configuration's worker
    /// count.
    fn new(
        config: &ValidatedConfig,
        rules: &Rules,
        sources: usize,
        source_kernels: &[SourceKernel],
    ) -> Result<Self, CoreError> {
        let limits = BufferLimits::host();
        let workers_configured = config.config().execution.cpu_workers;
        // Contribution scratch for the largest live population (§9.4): every
        // organism demands, emits and dies at most once per tick, and each
        // touches at most `rules.max_exchange_cells` cells (4 under
        // `grid-cic-v1`, up to 4,096 under `fixed-world-gaussian-v1`).
        let organisms = rules.maximum_population;
        let per_organism =
            u64::try_from(rules.max_exchange_cells).map_err(|_| CoreError::Overflow {
                quantity: "organism packets",
            })?;
        let packets = organisms
            .checked_mul(per_organism)
            .ok_or(CoreError::Overflow {
                quantity: "organism packets",
            })?;
        // Every per-organism list is reserved for the largest population too
        // (FL-043), so the footprint taken now bounds every later tick.
        let rows = capacity_of(rules)?;
        let mut field = FieldWork::for_plans(
            &rules.plan,
            rules.v2.trail_plan(),
            &limits,
            workers(workers_configured)?,
        )?;
        if source_kernels.is_empty() {
            field.reserve_supports(sources, &rules.kernel)?;
        } else {
            field.reserve_supports_for_kernels(source_kernels)?;
        }
        let oasis_powers = if rules.v2.oases().is_some() {
            reserved(sources, "oasis source powers")?
        } else {
            Vec::new()
        };
        let (barrier_positions, barrier_occupancy) = if rules.v2.tight_junctions().is_some() {
            let cells =
                usize::try_from(rules.grid.cell_count()).map_err(|_| CoreError::Overflow {
                    quantity: "grid cells",
                })?;
            let occ_bytes = rules
                .grid
                .cell_count()
                .checked_mul(4)
                .ok_or(CoreError::Overflow {
                    quantity: "cell occupancy scratch bytes",
                })?;
            limits.admit("cell occupancy scratch bytes", occ_bytes)?;
            let mut occupancy = reserved(cells, "cell occupancy scratch")?;
            occupancy.resize(cells, 0);
            let positions = reserved(rows, "tight-junction positions")?;
            (positions, occupancy)
        } else {
            (Vec::new(), Vec::new())
        };
        let flux_edges = if rules.v2.tight_junctions().is_some() || rules.v2.vascular().is_some() {
            Some(FluxEdges::new(&rules.grid, &limits)?)
        } else {
            None
        };
        let trail_flux_edges =
            if rules.v2.dual_carrier().is_some() && rules.v2.tight_junctions().is_some() {
                Some(FluxEdges::new(&rules.grid, &limits)?)
            } else {
                None
            };
        let worker_count = workers(workers_configured)?.get();
        let use_tiles = uses_settle_tiles(worker_count, rules, rows, false);
        let mut settle_tiles = Vec::new();
        fit_settle_tiles(&mut settle_tiles, worker_count, rules, rows, false)?;
        let packet_cap = usize::try_from(packets).map_err(|_| CoreError::Overflow {
            quantity: "organism packets",
        })?;
        let comp_cap = usize::try_from(rules.grid.cell_count().min(packets)).map_err(|_| {
            CoreError::Overflow {
                quantity: "packet compositions",
            }
        })?;
        let uses_spatial_pass1 =
            rows >= SPATIAL_PASS1_MIN_ROWS && rules.grid.cell_count() >= SPATIAL_PASS1_MIN_CELLS;
        let (spatial_rows, row_to_spatial, spatial_uptake) = if uses_spatial_pass1 {
            (
                reserved(rows, "spatial pass1 rows")?,
                reserved(rows, "spatial pass1 map")?,
                reserved(rows, "spatial phase6 uptake")?,
            )
        } else {
            (Vec::new(), Vec::new(), Vec::new())
        };
        Ok(Self {
            field,
            pyramid: SensorPyramid::from_config(config, &limits)?,
            rows: reserved(rows, "organism rows")?,
            decisions: reserved(rows, "decisions")?,
            trail_gradients: if rules.v2.needs_trail_gradient() {
                reserved(rows, "trail gradients")?
            } else {
                Vec::new()
            },
            spatial_rows,
            row_to_spatial,
            spatial_tile_offsets: [0; SPATIAL_TILES + 1],
            spatial_uptake,
            lanes: lanes(worker_count, rules, !use_tiles)?,
            settle_tiles,
            sampled: Vec::with_capacity(sources),
            working: reserved(rows, "working organisms")?,
            demands: reserved(rows, "organism demands")?,
            grants: Grants::with_capacity_for(&rules.grid, organisms, rules.exchange, &limits)?,
            by_demand: Bins::with_capacity("organism packets", organisms, packets, &limits)?,
            compositions: reserved(comp_cap, "packet compositions")?,
            packet_compositions: reserved(packet_cap, "packet composition indices")?,
            emissions: Deposits::with_capacity_for(
                &rules.grid,
                organisms,
                rules.exchange,
                &limits,
            )?,
            trail_emissions: if rules.v2.dual_carrier().is_some() {
                Some(Deposits::with_capacity_for(
                    &rules.grid,
                    organisms,
                    rules.exchange,
                    &limits,
                )?)
            } else {
                None
            },
            byproducts: if rules.v2.waste().is_some() {
                Some(Deposits::with_capacity_for(
                    &rules.grid,
                    organisms,
                    rules.exchange,
                    &limits,
                )?)
            } else {
                None
            },
            recycling: Deposits::with_capacity_for(
                &rules.grid,
                organisms,
                rules.exchange,
                &limits,
            )?,
            survivors: reserved(rows, "survivors")?,
            survivors_published: false,
            survivor_energies: reserved(rows, "survivor energies")?,
            deaths: reserved(rows, "deaths")?,
            contact: match &rules.contact {
                Some(bodies) => ContactWork::with_capacity_v2_features(
                    &rules.grid,
                    bodies,
                    rows,
                    ContactV2Buffers {
                        pcp_polarity: rules.v2.polarity().is_some(),
                        emt_gate: rules.v2.emt_gate() || rules.v2.emt_h1_adhesion_enabled(),
                        notch_delta: rules.v2.notch_delta().is_some(),
                        cadherin: rules.v2.cadherin().is_some(),
                        trophallaxis: rules.v2.trophallaxis().is_some(),
                        velocity_alignment: rules.v2.velocity_alignment().is_some(),
                    },
                )?,
                None => ContactWork::default(),
            },
            crowding: match rules.v2.crowding() {
                Some(crowding) => match crowding.mode {
                    CrowdingMode::LocalNeighbors { radius_world_units } => {
                        CrowdingWork::with_capacity_local_neighbors(
                            &rules.grid,
                            radius_world_units,
                            rows,
                        )?
                    }
                    CrowdingMode::CellOccupancy => {
                        CrowdingWork::with_capacity_cell_occupancy(&rules.grid, rows)?
                    }
                },
                None => CrowdingWork::default(),
            },
            oasis_powers,
            barrier_positions,
            barrier_occupancy,
            flux_edges,
            trail_flux_edges,
        })
    }
}

/// What every founder shares: the initial sensing scale and energy and the
/// cooldown deadline.
struct Founding {
    scale: f64,
    energy: f64,
    cooldown_deadline: Tick,
}

/// One founder before its genome grows ([`seeds`]).
enum Seed {
    /// Its identities and the quota's buffer for its genome.
    Ready {
        organism: OrganismId,
        genome: GenomeId,
        buffer: ParameterBuffer,
    },
    /// An identity could not be issued: the founder fails before it draws
    /// anything.
    Unissued(CoreError),
    /// The catalog has no default topology or the quota refused the buffer:
    /// the founder fails after drawing its traits, as
    /// [`flife_genome::founder()`] does.
    Unallocated {
        organism: OrganismId,
        error: CoreError,
    },
}

/// `count` founders' identities and genome buffers, issued from
/// `identities` and `quota` in identity order on this thread, as
/// [`flife_genome::founder()`] would one by one. The first founder that
/// cannot be issued ends the list.
///
/// # Errors
/// [`CoreError::AllocationFailed`] if the list cannot be reserved.
fn seeds(
    rules: &Rules,
    identities: &mut Identities,
    quota: &mut GenomeQuota,
    count: usize,
) -> Result<Vec<Seed>, CoreError> {
    let member = founder_topology(&rules.catalog);
    let mut seeds = reserved(count, "founder buffers")?;
    for _ in 0..count {
        let issued = identities
            .organisms
            .issue()
            .and_then(|organism| identities.genomes.issue().map(|genome| (organism, genome)));
        let (organism, genome) = match issued {
            Ok(issued) => issued,
            Err(error) => {
                seeds.push(Seed::Unissued(error));
                break;
            }
        };
        match member
            .clone()
            .and_then(|member| quota.allocate(&rules.catalog, member))
        {
            Ok(buffer) => seeds.push(Seed::Ready {
                organism,
                genome,
                buffer,
            }),
            Err(error) => {
                seeds.push(Seed::Unallocated { organism, error });
                break;
            }
        }
    }
    Ok(seeds)
}

/// Grow `seeds` into founders ([`grown`]) on at most `workers` threads,
/// appending them to `entrants` in identity order: this thread and scoped
/// workers it joins before returning, each over a contiguous
/// identity-ordered run, with no more runs than workers or started groups
/// of [`MINIMUM_ROWS_PER_LANE`] seeds (plan §3.4's bounded reference
/// adapter, split as [`in_runs`] splits rows). A run stops at its first
/// failure, and the error returned is the first in identity order. A
/// founding that fails drops its buffers with its quota.
fn grow_founders(
    rules: &Rules,
    founding: &Founding,
    mut seeds: Vec<Seed>,
    workers: NonZeroUsize,
    entrants: &mut Vec<Entrant>,
) -> Result<(), CoreError> {
    let used = workers
        .get()
        .min(seeds.len().div_ceil(MINIMUM_ROWS_PER_LANE))
        .max(1);
    let length = seeds.len().div_ceil(used).max(1);
    let mut runs = reserved(used, "founder runs")?;
    while seeds.len() > length {
        let last = (seeds.len() - 1) / length * length;
        let mut run = reserved(seeds.len() - last, "founder buffers")?;
        run.extend(seeds.drain(last..));
        runs.push(run);
    }
    runs.push(seeds);
    runs.reverse();
    let grow = |run: Vec<Seed>| -> Result<Vec<Entrant>, CoreError> {
        let mut founders = reserved(run.len(), "founders")?;
        for seed in run {
            founders.push(grown(rules, founding, seed)?);
        }
        Ok(founders)
    };
    let grow = &grow;
    let mut runs = runs.into_iter();
    let head = runs.next().unwrap_or_default();
    if used <= 1 {
        entrants.extend(grow(head)?);
        return Ok(());
    }
    let tail_count = runs.len();
    let mut tail_results: Vec<Result<Vec<Entrant>, CoreError>> =
        (0..tail_count).map(|_| Ok(Vec::new())).collect();
    let mut head_result = Ok(Vec::new());
    flife_core::pool::scope_workers(workers.get(), "found", |scope| {
        for (run, slot) in runs.zip(tail_results.iter_mut()) {
            scope.spawn(move || {
                *slot = grow(run);
            });
        }
        head_result = grow(head);
    })?;
    entrants.extend(head_result?);
    for part in tail_results {
        entrants.extend(part?);
    }
    Ok(())
}

/// `seed` grown into a founder: [`flife_genome::founder()`]'s traits and
/// genome in the seed's buffer, then the organism at its seeded position
/// and stable phase, failing where a single thread would.
fn grown(rules: &Rules, founding: &Founding, seed: Seed) -> Result<Entrant, CoreError> {
    let (id, genome_id, buffer) = match seed {
        Seed::Ready {
            organism,
            genome,
            buffer,
        } => (organism, genome, buffer),
        Seed::Unissued(error) => return Err(error),
        Seed::Unallocated { organism, error } => {
            founder_traits_v2(&rules.rng, organism, &rules.limits, founding.scale)?;
            return Err(error);
        }
    };
    let traits = founder_traits_v2(&rules.rng, id, &rules.limits, founding.scale)?;
    let genome = grow_founder(
        &rules.rng,
        id,
        genome_id,
        &rules.catalog,
        buffer,
        traits,
        &rules.limits,
    )
    .map_err(|unsealed| unsealed.error)?;
    let polarity = if rules.v2.polarity().is_some() {
        founder_polarity(&rules.rng, id)?
    } else {
        DEFAULT_POLARITY
    };
    let organism = Organism {
        id,
        genome: genome_id,
        parent: None,
        lineage: LineageId::new(id.get()),
        generation: Generation::FOUNDER,
        birth_tick: Tick::new(0),
        position: founder_position(&rules.rng, &rules.grid, id)?,
        velocity: [0.0, 0.0],
        energy: founding.energy,
        energy_change_rate: 0.0,
        held: HeldOutput::INVALID,
        phase: stable_phase(id, rules.interval)?,
        cooldown_deadline: founding.cooldown_deadline,
        secretory_readiness: INITIAL_SECRETORY_READINESS,
        emission_cooldown_deadline: Tick::new(0),
        polarity,
        last_neighbor_h0: 0.0,
    };
    Ok(Entrant { organism, genome })
}

fn organism_total(population: &Population) -> f64 {
    population.energy_total()
}

/// `[execution] cpu_workers` as a thread count.
fn workers(workers: u32) -> Result<NonZeroUsize, CoreError> {
    usize::try_from(workers)
        .ok()
        .and_then(NonZeroUsize::new)
        .ok_or_else(|| CoreError::NumericalInvalid {
            quantity: "execution.cpu_workers",
            detail: "not a positive thread count".to_owned(),
        })
}

/// `workers` decision lanes, each with its decisions reserved for the most
/// rows it can take and its controller scratch for the catalog's widest
/// member (FL-043).
fn lanes(
    workers: usize,
    rules: &Rules,
    lane_settle_buffers: bool,
) -> Result<Vec<DecisionLane>, CoreError> {
    let workers = workers.max(1);
    let mut lanes = reserved(workers, "decision lanes")?;
    for _ in 0..workers {
        lanes.push(lane(rules)?);
    }
    fit_lanes(
        &mut lanes,
        rules,
        capacity_of(rules)?,
        false,
        lane_settle_buffers,
    )?;
    Ok(lanes)
}

/// An empty decision lane with its controller scratch for the catalog's
/// widest member and its exchange-footprint scratch for the world's kernel.
fn lane(rules: &Rules) -> Result<DecisionLane, CoreError> {
    let widest = rules
        .catalog
        .ids()
        .filter_map(|id| rules.catalog.topology(id))
        .max_by_key(|topology| topology.hidden_widths().iter().copied().max().unwrap_or(0));
    Ok(DecisionLane {
        controller: match widest {
            Some(topology) => ControllerScratch::new(topology)?,
            None => ControllerScratch::default(),
        },
        exchange: ExchangeScratch::for_kernel(rules.exchange, &rules.grid)?,
        ..DecisionLane::default()
    })
}

/// The population's capacity, as a row count.
fn capacity_of(rules: &Rules) -> Result<usize, CoreError> {
    usize::try_from(rules.maximum_population).map_err(|_| CoreError::Overflow {
        quantity: "population.maximum_count",
    })
}

/// The most rows one of `lanes` lanes takes of `organisms` (see
/// [`in_runs`]): an even share, or fewer than [`MINIMUM_ROWS_PER_LANE`]
/// rows on fewer lanes.
fn lane_rows(organisms: usize, lanes: usize) -> usize {
    organisms
        .div_ceil(lanes.max(1))
        .max(MINIMUM_ROWS_PER_LANE)
        .min(organisms)
}

/// Reserve or release only each lane's legacy batched observation buffers
/// (`observed` and `controller_inputs`), leaving its settle buffers intact.
fn fit_lane_batched(
    lanes: &mut [DecisionLane],
    rules: &Rules,
    organisms: usize,
    batched: bool,
) -> Result<(), CoreError> {
    let rows = lane_rows(organisms, lanes.len());
    let needs_expanded = rules.v2.sensors().input_width() > SENSOR_WIDTH;
    for lane in lanes {
        if batched {
            fit(&mut lane.observed, rows, "observations")?;
            if needs_expanded {
                fit(&mut lane.controller_inputs, rows, "controller inputs")?;
            } else {
                lane.controller_inputs = Vec::new();
            }
        } else {
            lane.observed = Vec::new();
            lane.controller_inputs = Vec::new();
        }
    }
    Ok(())
}

/// Reserve each lane's decisions, ledger flows and staged emissions (unless
/// large-world `settle_tiles` owns staging), and with `batched` its
/// observations, for the most rows it can take of `organisms`; without
/// `batched`, release its observations.
fn fit_lanes(
    lanes: &mut [DecisionLane],
    rules: &Rules,
    organisms: usize,
    batched: bool,
    lane_settle_buffers: bool,
) -> Result<(), CoreError> {
    let rows = lane_rows(organisms, lanes.len());
    let packet_cap = if rules.exchange.is_grid_cic() {
        0
    } else {
        rules.max_exchange_cells
    };
    for lane in lanes.iter_mut() {
        fit(&mut lane.packets, packet_cap, "organism packets")?;
        if lane_settle_buffers {
            lane.flows.fit_stage123_rows(rows)?;
            lane.emissions
                .fit_staging_for_kernel(&rules.grid, rows, rules.exchange)?;
            if rules.v2.dual_carrier().is_some() {
                let trail = lane.trail_emissions.get_or_insert_with(Deposits::new);
                trail.fit_staging_for_kernel(&rules.grid, rows, rules.exchange)?;
            } else {
                lane.trail_emissions = None;
            }
            if rules.v2.waste().is_some() {
                let byproducts = lane.byproducts.get_or_insert_with(Deposits::new);
                byproducts.fit_staging_for_kernel(&rules.grid, rows, rules.exchange)?;
            } else {
                lane.byproducts = None;
            }
        } else {
            lane.flows = LedgerLog::default();
            lane.emissions = Deposits::new();
            lane.trail_emissions = None;
            lane.byproducts = None;
        }
        lane.transactions = None;
    }
    fit_lane_batched(lanes, rules, organisms, batched)
}

/// An empty list with room for exactly `count` values.
fn reserved<T>(count: usize, buffer: &'static str) -> Result<Vec<T>, CoreError> {
    let mut vector = Vec::new();
    fit(&mut vector, count, buffer)?;
    Ok(vector)
}

/// Empty `vector` and give it room for `count` values, and no more than it
/// needs: filling it to `count` then never allocates.
fn fit<T>(vector: &mut Vec<T>, count: usize, buffer: &'static str) -> Result<(), CoreError> {
    vector.clear();
    if vector.capacity() > count {
        vector.shrink_to(count);
    }
    vector
        .try_reserve_exact(count)
        .map_err(|_| CoreError::AllocationFailed {
            buffer,
            bytes: bytes_for::<T>(count),
        })
}

/// Phase 2 on the world's field backend if it has one. Any error there
/// hands the step to [`advance_field_on`] / [`advance_field_v2_on`] /
/// [`advance_field_wave2_on`], which reproduces the reference's own error or
/// finds none; with none, the backend failed where the reference does not, and
/// the world stops using it. Either way the step is the reference's.
fn advance_field_with(
    pair: &mut FieldPair,
    rules: &Rules,
    sources: &[Source],
    step: TimeStep,
    phase2: FieldStepPhase2<'_>,
    work: &mut FieldWork,
    fields: &mut Fields,
) -> Result<FieldStepReport, CoreError> {
    let wave1_only = phase2.is_wave1_only()
        && !pair.current().is_dual_carrier()
        && !pair.current().has_vascular();
    let options = FieldStepOptions {
        source_kernels: phase2.source_kernels,
        flux_edges: phase2.carrier0_edges,
    };
    let baseline = wave1_only && options.is_baseline() && rules.v2.oases().is_none();
    let Fields { backend, report } = fields;
    if let Some(device) = backend.as_deref_mut() {
        let attempted = if baseline {
            device.advance(pair, &rules.plan, &rules.kernel, sources, step)
        } else if wave1_only {
            device.advance_v2(pair, &rules.plan, &rules.kernel, sources, step, options)
        } else {
            device.advance_wave2(pair, &rules.plan, &rules.kernel, sources, step, phase2)
        };
        match attempted {
            Ok(stepped) => {
                report.steps = report.steps.saturating_add(1);
                return Ok(stepped);
            }
            Err(error) => {
                report.reference_steps = report.reference_steps.saturating_add(1);
                let stepped = if baseline {
                    advance_field_on(pair, &rules.plan, &rules.kernel, sources, step, work)?
                } else if wave1_only {
                    advance_field_v2_on(
                        pair,
                        &rules.plan,
                        &rules.kernel,
                        sources,
                        step,
                        options,
                        work,
                    )?
                } else {
                    advance_field_wave2_on(
                        pair,
                        &rules.plan,
                        &rules.kernel,
                        sources,
                        step,
                        phase2,
                        work,
                    )?
                };
                report.failure = Some(error.to_string());
                *backend = None;
                return Ok(stepped);
            }
        }
    }
    if baseline {
        advance_field_on(pair, &rules.plan, &rules.kernel, sources, step, work)
    } else if wave1_only {
        advance_field_v2_on(
            pair,
            &rules.plan,
            &rules.kernel,
            sources,
            step,
            options,
            work,
        )
    } else {
        advance_field_wave2_on(
            pair,
            &rules.plan,
            &rules.kernel,
            sources,
            step,
            phase2,
            work,
        )
    }
}

/// Phase 9 on the world's field backend if it has one (FL-032), generalized to
/// arbitrary multi-deposit slices for `field-ecology-v2` (V2-01). When given
/// the baseline 2-stream `Carrier0` pair (`emissions`, `recycling`), it takes
/// the `FieldBackend::reduce` fast path; any error there falls back cleanly to
/// the reference. Multi-stream slices reduce grants once then each deposit
/// stream in fixed slice order.
fn reduce_field_with(
    next: &mut FieldState,
    grants: &mut Grants,
    deposits: &mut [(&mut Deposits, CarrierSpec)],
    out: &mut [Option<DepositSummary>],
    workers: usize,
    fields: &mut Fields,
) -> Result<(), CoreError> {
    if deposits.len() != out.len() {
        return Err(CoreError::LayoutMismatch {
            buffer: "deposit summaries",
            detail: format!(
                "{} deposit streams for {} summary slots",
                deposits.len(),
                out.len()
            ),
        });
    }
    if deposits.len() == 2
        && deposits[0].1 == CarrierSpec::Carrier0
        && deposits[1].1 == CarrierSpec::Carrier0
    {
        let (first, rest) = deposits.split_at_mut(1);
        let emissions = &mut *first[0].0;
        let recycling = &mut *rest[0].0;
        let Fields { backend, report } = fields;
        if let Some(device) = backend.as_deref_mut() {
            match device.reduce(next, grants, [&mut *emissions, &mut *recycling]) {
                Ok([emitted, recycled]) => {
                    report.reductions = report.reductions.saturating_add(1);
                    out[0] = Some(emitted);
                    out[1] = Some(recycled);
                    return Ok(());
                }
                Err(error) => {
                    report.reference_reductions = report.reference_reductions.saturating_add(1);
                    let [emitted, recycled] =
                        reduce_field_on(next, grants, [emissions, recycling], workers)?;
                    out[0] = Some(emitted);
                    out[1] = Some(recycled);
                    report.failure = Some(error.to_string());
                    *backend = None;
                    return Ok(());
                }
            }
        }
        let [emitted, recycled] = reduce_field_on(next, grants, [emissions, recycling], workers)?;
        out[0] = Some(emitted);
        out[1] = Some(recycled);
        return Ok(());
    }
    apply_grants_on(next, grants, workers)?;
    let mut cursor = 0_usize;
    while cursor < deposits.len() {
        let carrier = deposits[cursor].1;
        let layout = match carrier {
            CarrierSpec::Carrier0 => next.carrier0(),
            CarrierSpec::Carrier1 => next.carrier1().ok_or_else(|| CoreError::LayoutMismatch {
                buffer: "field",
                detail: "Carrier1 deposit offered to a 33-plane single-carrier field".to_owned(),
            })?,
        };
        let mut end = cursor + 1;
        while end < deposits.len() && deposits[end].1 == carrier {
            end += 1;
        }
        let mut group: Vec<&mut Deposits> = deposits[cursor..end]
            .iter_mut()
            .map(|(deposit, _)| &mut **deposit)
            .collect();
        apply_deposit_streams_to_carrier_on(
            next,
            &mut group,
            layout,
            workers,
            &mut out[cursor..end],
        )?;
        cursor = end;
    }
    Ok(())
}

/// Phase 9 for a 34-plane dual-carrier field (`V2-15`): debits `grants`
/// strictly from Carrier 0, reduces `carrier0_deposits` (`[emissions_0,
/// recycling]`) into Carrier 0 `(0, 1, 24)`, and reduces `trail_deposits` into
/// Carrier 1 `(25, 26, 8)` on the field backend if present, falling back to
/// [`reduce_dual_carrier_field_on`] cleanly on error.
fn reduce_dual_carrier_with(
    next: &mut FieldState,
    grants: &mut Grants,
    carrier0_deposits: [&mut Deposits; 2],
    trail_deposits: &mut Deposits,
    workers: usize,
    fields: &mut Fields,
) -> Result<([DepositSummary; 2], DepositSummary), CoreError> {
    let [emissions, recycling] = carrier0_deposits;
    let Fields { backend, report } = fields;
    if let Some(device) = backend.as_deref_mut() {
        match device.reduce_dual_carrier(
            next,
            grants,
            [&mut *emissions, &mut *recycling],
            &mut *trail_deposits,
        ) {
            Ok(summaries) => {
                report.reductions = report.reductions.saturating_add(1);
                return Ok(summaries);
            }
            Err(error) => {
                report.reference_reductions = report.reference_reductions.saturating_add(1);
                let summaries = reduce_dual_carrier_field_on(
                    next,
                    grants,
                    [emissions, recycling],
                    trail_deposits,
                    workers,
                )?;
                report.failure = Some(error.to_string());
                *backend = None;
                return Ok(summaries);
            }
        }
    }
    reduce_dual_carrier_field_on(
        next,
        grants,
        [emissions, recycling],
        trail_deposits,
        workers,
    )
}

/// Phase 10's check of the next field (INV-01, INV-02 at `tolerance`), on
/// the world's field backend if it has one (FL-032), else on the field's
/// workers, followed by plan §11.5 bounded moment-only cone contraction on
/// any cell strictly exceeding `trigger`.
///
/// The INV-01/INV-02 check ALWAYS runs strictly read-only first so no
/// operator bug beyond `tolerance` can ever be masked, and `FieldSummary`
/// always reports the unmasked pre-contraction `max_cone_residual`. On CPU,
/// `any_exceeds_trigger` is tracked in the same pass at zero extra memory
/// reads so contraction is skipped completely on ticks where no cell exceeds
/// `trigger`.
fn check_field_with(
    next: &mut FieldState,
    tolerance: ConeTolerance,
    trigger: ConeTolerance,
    workers: usize,
    fields: &mut Fields,
) -> Result<(FieldSummary, ConeContractionSummary), CoreError> {
    let Fields { backend, report } = fields;
    if let Some(device) = backend.as_deref_mut() {
        let failure = match device
            .check(next, tolerance)
            .and_then(|scan| next.summarize_scan(tolerance, &scan))
        {
            Ok(Some(summary)) => {
                report.checks = report.checks.saturating_add(1);
                let contraction = if summary.max_cone_residual > 0.0 {
                    next.contract_cone_on(trigger, workers)?
                } else {
                    ConeContractionSummary::default()
                };
                return Ok((summary, contraction));
            }
            Ok(None) => match next.check_invariants_on(tolerance, workers) {
                Err(error) => {
                    report.checks = report.checks.saturating_add(1);
                    return Err(error);
                }
                Ok(_) => "the backend's check failed a cell the reference passes".to_owned(),
            },
            Err(error) => error.to_string(),
        };
        report.reference_checks = report.reference_checks.saturating_add(1);
        let (summary, any_exceeds_trigger) =
            next.check_invariants_with_trigger_on(tolerance, trigger, workers)?;
        report.failure = Some(failure);
        *backend = None;
        let contraction = if any_exceeds_trigger {
            next.contract_cone_on(trigger, workers)?
        } else {
            ConeContractionSummary::default()
        };
        return Ok((summary, contraction));
    }
    let (summary, any_exceeds_trigger) =
        next.check_invariants_with_trigger_on(tolerance, trigger, workers)?;
    let contraction = if any_exceeds_trigger {
        next.contract_cone_on(trigger, workers)?
    } else {
        ConeContractionSummary::default()
    };
    Ok((summary, contraction))
}

/// Phase 3 raw samples returned by a [`SensorBackend`], matching the field's
/// carrier layout (`33` single-carrier or `34` dual-carrier).
#[derive(Clone, Copy)]
enum Sampled<'a> {
    Single(&'a [RawSample]),
    Dual(&'a [DualRawSample]),
}

/// Phase 3's raw samples on the world's sensor backend, if it has one and
/// it succeeds; `None` leaves each organism's sampling to the reference, in
/// its observation. The second value is the backend's error, if it met one:
/// the caller drops the backend once the reference has sampled the tick
/// without an error.
fn sample_with<'a>(
    population: &Population,
    rows: &[Organism],
    view: &PyramidView<'_>,
    field: &FieldState,
    sensors: &'a mut Sensors,
) -> (Option<Sampled<'a>>, Option<String>) {
    let Sensors {
        backend,
        report,
        queries,
        samples,
        dual_samples,
    } = sensors;
    let Some(device) = backend.as_deref_mut() else {
        return (None, None);
    };
    if field.is_dual_carrier() {
        match sample_dual_on(device, population, rows, view, field, queries, dual_samples) {
            Ok(()) => {
                report.ticks = report.ticks.saturating_add(1);
                (Some(Sampled::Dual(dual_samples.as_slice())), None)
            }
            Err(error) => {
                report.reference_ticks = report.reference_ticks.saturating_add(1);
                (None, Some(error.to_string()))
            }
        }
    } else {
        match sample_on(device, population, rows, view, field, queries, samples) {
            Ok(()) => {
                report.ticks = report.ticks.saturating_add(1);
                (Some(Sampled::Single(samples.as_slice())), None)
            }
            Err(error) => {
                report.reference_ticks = report.reference_ticks.saturating_add(1);
                (None, Some(error.to_string()))
            }
        }
    }
}

/// Every row's query, then the device's samples, one per row.
fn sample_on(
    device: &mut dyn SensorBackend,
    population: &Population,
    rows: &[Organism],
    view: &PyramidView<'_>,
    field: &FieldState,
    queries: &mut Vec<SensorQuery>,
    samples: &mut Vec<RawSample>,
) -> Result<(), CoreError> {
    sensor_queries(population, rows, queries)?;
    samples.clear();
    device.sample(view.pyramid(), field, queries, samples)?;
    check_sensor_batch(samples, rows.len(), |s| s.is_finite() && s.values[0] >= 0.0)
}

/// Every row's query, then the device's 34-plane dual-carrier samples, one per row.
fn sample_dual_on(
    device: &mut dyn SensorBackend,
    population: &Population,
    rows: &[Organism],
    view: &PyramidView<'_>,
    field: &FieldState,
    queries: &mut Vec<SensorQuery>,
    samples: &mut Vec<DualRawSample>,
) -> Result<(), CoreError> {
    sensor_queries(population, rows, queries)?;
    samples.clear();
    device.sample_dual(view.pyramid(), field, queries, samples)?;
    check_sensor_batch(samples, rows.len(), |s| {
        s.is_finite()
            && s.values[0] >= 0.0
            && s.values[flife_field::CARRIER1_ENERGY_PLANE as usize] >= 0.0
    })
}

fn sensor_queries(
    population: &Population,
    rows: &[Organism],
    queries: &mut Vec<SensorQuery>,
) -> Result<(), CoreError> {
    queries.clear();
    reserve_for(queries, rows.len(), "sensor queries")?;
    for organism in rows {
        queries.push(SensorQuery {
            position: organism.position,
            scale: genome_of(population, organism.id)?.traits().sensing_scale(),
        });
    }
    Ok(())
}

fn check_sensor_batch<T>(
    samples: &[T],
    expected: usize,
    valid: impl Fn(&T) -> bool,
) -> Result<(), CoreError> {
    if samples.len() != expected {
        return Err(CoreError::StateConflict {
            operation: "sensor samples",
            detail: format!("{} samples for {expected} organisms", samples.len()),
        });
    }
    if let Some(row) = samples.iter().position(|sample| !valid(sample)) {
        return Err(CoreError::NumericalInvalid {
            quantity: "sensor sample",
            detail: format!("nonfinite component or negative energy density in backend row {row}"),
        });
    }
    Ok(())
}

/// Phase 5 on the world's uptake backend if it has one: every organism's
/// demand at its footprint's density, then the grants. Any error there
/// hands the tick's phase 5 to the reference, which reproduces the
/// reference's own error or finds none; with none, the backend failed where
/// the reference does not, and the world stops using it. Either way the
/// demands and grants are the reference's. The reference's demands are
/// computed on the lanes ([`demands_on_lanes`]).
#[expect(
    clippy::too_many_arguments,
    reason = "private Phase-5 uptake helper taking rules, state, grants, demand bins, backend, and lanes"
)]
fn uptake_with(
    rules: &Rules,
    rows: &[Organism],
    field: &FieldState,
    demands: &mut Vec<Demand>,
    grants: &mut Grants,
    by_demand: &mut Bins,
    uptake: &mut Uptake,
    lanes: &mut [DecisionLane],
) -> Result<UptakeSummary, CoreError> {
    let rule = RequestRule {
        step: rules.step,
        capacity_per_second: rules.uptake_capacity,
        half_saturation_density: rules.half_saturation,
    };
    let requesters = || rows.iter().map(|organism| (organism.id, organism.position));
    let Uptake {
        backend,
        report,
        work,
    } = uptake;
    if let Some(device) = backend.as_deref_mut() {
        let served = if rules.exchange.is_grid_cic() {
            demands_on(device, field, &rule, requesters(), work, demands)
                .and_then(|()| resolve_uptake_on(device, field, demands, work, grants))
        } else {
            Err(CoreError::MissingCapability {
                capability: format!(
                    "an uptake backend under exchange kernel `{}`",
                    rules.exchange.name()
                ),
            })
        };
        match served {
            Ok(summary) => {
                report.ticks = report.ticks.saturating_add(1);
                let granted = grants.packets();
                by_demand.group_on(demands.len(), granted.len(), lanes.len(), |at| {
                    granted.get(at).map_or(usize::MAX, |packet| packet.demand)
                })?;
                return Ok(summary);
            }
            Err(error) => {
                report.reference_ticks = report.reference_ticks.saturating_add(1);
                demands_on_lanes(
                    field,
                    &rule,
                    rules.exchange,
                    rows,
                    demands,
                    lanes,
                    lanes.len(),
                )?;
                let summary = resolve_uptake_packets_with_by_demand_on_workers(
                    field,
                    rules.exchange,
                    demands,
                    grants,
                    by_demand,
                    lanes.len(),
                )?;
                report.failure = Some(error.to_string());
                *backend = None;
                return Ok(summary);
            }
        }
    }
    demands_on_lanes(
        field,
        &rule,
        rules.exchange,
        rows,
        demands,
        lanes,
        lanes.len(),
    )?;
    resolve_uptake_packets_with_by_demand_on_workers(
        field,
        rules.exchange,
        demands,
        grants,
        by_demand,
        lanes.len(),
    )
}

/// Phase 5's demands on the reference, on up to `workers` lanes: `demands`
/// gets each committed organism's identity and position in identity order,
/// then each lane computes a contiguous identity-ordered run of them with
/// [`demand_with_scratch`]. A demand reads only the observed field and
/// committed positions, so the demands are identical at any lane count and
/// independent of Phase 4 decisions, and the error returned is the first in
/// identity order.
fn demands_on_lanes(
    field: &FieldState,
    rule: &RequestRule,
    exchange: ExchangeKernel,
    rows: &[Organism],
    demands: &mut Vec<Demand>,
    lanes: &mut [DecisionLane],
    workers: usize,
) -> Result<(), CoreError> {
    if rows.is_empty() {
        demands.clear();
        return Ok(());
    }
    reserve_for(
        demands,
        rows.len().saturating_sub(demands.len()),
        "organism demands",
    )?;
    let placeholder = Demand {
        organism: rows[0].id,
        position: rows[0].position,
        amount: 0.0,
    };
    set_len_reuse(demands, rows.len(), placeholder);
    let worker_budget = workers.min(lanes.len()).max(1);
    let max_tiles = rows.len().div_ceil(MINIMUM_ROWS_PER_LANE).max(1);
    let tile_count = if worker_budget <= 1 || max_tiles <= 1 {
        1
    } else {
        worker_budget
            .saturating_mul(4)
            .min(64)
            .min(max_tiles)
            .max(worker_budget.min(max_tiles))
    };
    let tile_len = rows.len().div_ceil(tile_count);
    let mut tiles: Vec<(&[Organism], &mut [Demand])> = rows
        .chunks(tile_len)
        .zip(demands.chunks_mut(tile_len))
        .collect();
    let result = flife_core::pool::try_parallel_tasks_with_lanes(
        worker_budget,
        "uptake demands",
        lanes,
        &mut tiles,
        |_, (row_chunk, dem_chunk), lane| {
            for (organism, slot) in row_chunk.iter().zip(dem_chunk.iter_mut()) {
                *slot = demand_with_scratch(
                    field,
                    rule,
                    exchange,
                    organism.id,
                    organism.position,
                    &mut lane.exchange,
                )?;
            }
            Ok(())
        },
    );
    if result.is_err() {
        demands.clear();
    }
    result
}

/// CPU Phase 5 (uptake + demand grouping), optional Phase 6 fused spatial
/// chemistry prepass, Phase 7 `Working` row gathering, eligible Stages 1–3
/// (chemistry, maintenance, motion, and ledger logging), and eligible Phase 9
/// `apply_grants_on` that can overlap behind an off-CPU controller backend
/// (e.g. Metal GPU) because none of them depend on Phase 4 controller outputs.
struct OverlapPhase56<'a> {
    demands: &'a mut Vec<Demand>,
    grants: &'a mut Grants,
    by_demand: &'a mut Bins,
    compositions: &'a mut Vec<[f64; CHANNELS]>,
    packet_compositions: &'a mut Vec<u32>,
    spatial_uptake: &'a mut Vec<(UptakeSettlement, EnergyBudget)>,
    working: &'a mut Vec<Working>,
    settle_tiles: &'a mut Vec<SettleTileBuf>,
    crowding_counts: &'a [u32],
    from: Tick,
    watch_organism: Option<OrganismId>,
    run_fused_chem: bool,
    /// Whether Phase 9 `apply_grants_on` may debit the next field directly
    /// inside the overlap window once `pre_settle_stage123` succeeds (nothing
    /// left in the tick reads the pre-debit field, and any mid-tick controller
    /// failure recovers bit-identically from Pass 1's `flat_inputs_f32`).
    can_apply_grants: bool,
    uptake_result: Option<Result<UptakeSummary, CoreError>>,
    fused_chem_done: bool,
    working_result: Option<Result<(), CoreError>>,
    working_spatial: bool,
    /// Number of `settle_tiles` whose Stages 1–3 (`working` budget/vitality/
    /// velocity/position and `tile.flows`) completed during the overlap window
    /// (`0` if not pre-settled or if any fallback occurred).
    pre_settled_tiles: usize,
    /// Whether `apply_grants_on` already debited `observed` (`field.next`)
    /// during the overlap window.
    grants_applied: bool,
    /// Whether plain-V1 `Pass 2` (`decode controllers spatial`) was deferred to
    /// [`finish_pre_settled_stage45_fused`] and Phase-8 survivor building,
    /// reading each organism's 36-element `f32` outputs directly from
    /// `controllers.flat_outputs.values` (eliminating `decisions` DRAM
    /// round-trips and the Pass-2 parallel barrier).
    fused_flat_held: bool,
    /// When `Some(comp_prefix)`, Pass 1 fused `motion_response · gradients`
    /// and plain-V1 maintenance bill terms (`[ax, ay, sensor_cost,
    /// controller_cost]`, 32 B/org) directly into the unused tail
    /// `compositions[comp_prefix..]` (`0 B` extra memory) instead of writing
    /// 528-byte gradients into `decisions`. Phase 6 fused chemistry uses only
    /// `compositions[..comp_prefix]`, and [`gather_and_pre_settle_stage123_fused`]
    /// consumes the 32-byte metadata in a single pass over `rows`/`working`
    /// with zero `population.genomes` lookups.
    fused_accel_prefix: Option<usize>,
    /// Number of `settle_tiles` whose full Stages 1–5 (including emission and
    /// birth intents) and Phase-8 split/tiny pre-check completed in a single
    /// fused pass over `working` (`0` when Stage 4–5 still runs in `settle_with`).
    fully_settled_tiles: usize,
    /// Ascending-identity birth intents produced when `fully_settled_tiles > 0`.
    settled_intents: Vec<(usize, BirthIntent)>,
    /// Precomputed Phase-8 `SplitTile` output produced when `fully_settled_tiles > 0`.
    settled_fates: Option<PrecomputedSplitFates>,
}

/// Phase-8 split/tiny pre-check output produced either by the fused Stage 1–5
/// GPU-dots pass or by Phase 8's standalone `SplitTile` pass.
struct PrecomputedSplitFates {
    tile_len: usize,
    tile_specs: Vec<(usize, usize, usize)>,
    live_no_tiny: u64,
    emitted: usize,
    total_survivors: usize,
    tiny_indices: Vec<usize>,
    die_list: Vec<(usize, BudgetStage)>,
}

impl OverlapPhase56<'_> {
    /// Clear all speculative overlap outputs before returning a non-mutating
    /// fallback (`Batched::Device` or `Err`) to [`decide_with`].
    fn reset_for_fallback(&mut self) {
        self.uptake_result = None;
        self.fused_chem_done = false;
        self.working_result = None;
        self.working_spatial = false;
        self.pre_settled_tiles = 0;
        self.fused_flat_held = false;
        self.fused_accel_prefix = None;
        self.fully_settled_tiles = 0;
        self.settled_intents.clear();
        self.settled_fates = None;
    }
}

#[expect(
    clippy::too_many_arguments,
    clippy::too_many_lines,
    reason = "initializes Working rows in identity order with spatial or linear decision indices"
)]
fn gather_working_rows(
    rules: &Rules,
    rows: &[Organism],
    crowding_counts: &[u32],
    row_to_spatial: &[u32],
    from: Tick,
    decision_count: usize,
    working: &mut Vec<Working>,
    workers: usize,
) -> Result<(), CoreError> {
    let spatial_decisions = !row_to_spatial.is_empty();
    if spatial_decisions && row_to_spatial.len() != rows.len() {
        return Err(CoreError::StateConflict {
            operation: "gather decisions",
            detail: format!(
                "{} spatial decision indices for {} organisms",
                row_to_spatial.len(),
                rows.len()
            ),
        });
    }
    if u32::try_from(decision_count).is_err() {
        return Err(CoreError::Overflow {
            quantity: "decision indices",
        });
    }
    if rows.len() >= 512 && workers > 1 {
        let placeholder = Working {
            committed: CommittedRow::from_organism(&rows[0]),
            budget: EnergyBudget::new(0.0)?,
            vitality: Vitality::new(),
            decision_index: 0,
            basal_multiplier: 1.0,
            local_crowding: 0,
            position: [0.0, 0.0],
            velocity: [0.0, 0.0],
            cooldown_deadline: Tick::new(0),
            secretory_readiness: 0.0,
            emission_cooldown_deadline: Tick::new(0),
            emitted: false,
            has_intent: false,
            emission_paid: 0.0,
            lysed_residual: 0.0,
        };
        set_len_reuse(working, rows.len(), placeholder);
        let tile_count = workers
            .saturating_mul(4)
            .min(256)
            .min(rows.len().div_ceil(512))
            .max(1);
        let tile_len = rows.len().div_ceil(tile_count);
        struct GatherTile<'a> {
            start: usize,
            rows: &'a [Organism],
            spatial_map: &'a [u32],
            out: &'a mut [Working],
        }
        let mut tiles: Vec<GatherTile<'_>> = rows
            .chunks(tile_len)
            .zip(working.chunks_mut(tile_len))
            .enumerate()
            .map(|(idx, (row_c, out_c))| {
                let start = idx * tile_len;
                let end = start + row_c.len();
                GatherTile {
                    start,
                    rows: row_c,
                    spatial_map: if spatial_decisions {
                        &row_to_spatial[start..end]
                    } else {
                        &[]
                    },
                    out: out_c,
                }
            })
            .collect();
        flife_core::pool::try_parallel_tasks(
            workers,
            "gather decisions",
            &mut tiles,
            |_, tile| {
                let mapped = !tile.spatial_map.is_empty();
                for (i, (organism, slot)) in tile.rows.iter().zip(tile.out.iter_mut()).enumerate() {
                    let dec_idx = if mapped {
                        tile.spatial_map[i]
                    } else {
                        #[expect(
                            clippy::cast_possible_truncation,
                            reason = "decision_count <= u32::MAX checked above"
                        )]
                        {
                            (tile.start + i) as u32
                        }
                    };
                    if (dec_idx as usize) >= decision_count {
                        return Err(CoreError::StateConflict {
                            operation: "gather decisions",
                            detail: format!(
                                "decision index {dec_idx} out of bounds for {decision_count}"
                            ),
                        });
                    }
                    let basal_multiplier =
                        rules
                            .v2
                            .basal_multiplier(organism.birth_tick, from, rules.step)?;
                    let local_crowding = crowding_counts.get(tile.start + i).copied().unwrap_or(0);
                    slot.committed = CommittedRow::from_organism(organism);
                    slot.budget = EnergyBudget::new(organism.energy)?;
                    slot.vitality = Vitality::new();
                    slot.decision_index = dec_idx;
                    slot.basal_multiplier = basal_multiplier;
                    slot.local_crowding = local_crowding;
                    slot.position = organism.position;
                    slot.velocity = organism.velocity;
                    slot.cooldown_deadline = organism.cooldown_deadline;
                    slot.secretory_readiness = organism.secretory_readiness;
                    slot.emission_cooldown_deadline = organism.emission_cooldown_deadline;
                    slot.emitted = false;
                    slot.has_intent = false;
                    slot.emission_paid = 0.0;
                    slot.lysed_residual = 0.0;
                }
                Ok(())
            },
        )?;
    } else {
        working.clear();
        for (row_index, organism) in rows.iter().enumerate() {
            let dec_idx = if spatial_decisions {
                row_to_spatial[row_index]
            } else {
                #[expect(
                    clippy::cast_possible_truncation,
                    reason = "decision_count <= u32::MAX checked above"
                )]
                {
                    row_index as u32
                }
            };
            if (dec_idx as usize) >= decision_count {
                return Err(CoreError::StateConflict {
                    operation: "gather decisions",
                    detail: format!("decision index {dec_idx} out of bounds for {decision_count}"),
                });
            }
            let basal_multiplier =
                rules
                    .v2
                    .basal_multiplier(organism.birth_tick, from, rules.step)?;
            let local_crowding = crowding_counts.get(row_index).copied().unwrap_or(0);
            working.push(Working {
                committed: CommittedRow::from_organism(organism),
                budget: EnergyBudget::new(organism.energy)?,
                vitality: Vitality::new(),
                decision_index: dec_idx,
                basal_multiplier,
                local_crowding,
                position: organism.position,
                velocity: organism.velocity,
                cooldown_deadline: organism.cooldown_deadline,
                secretory_readiness: organism.secretory_readiness,
                emission_cooldown_deadline: organism.emission_cooldown_deadline,
                emitted: false,
                has_intent: false,
                emission_paid: 0.0,
                lysed_residual: 0.0,
            });
        }
    }
    Ok(())
}

fn is_exact_pow2_f64(value: f64) -> bool {
    let bits = value.to_bits();
    let sign = bits >> 63;
    let exp = (bits >> 52) & 0x7FF;
    let frac = bits & 0x000F_FFFF_FFFF_FFFF;
    sign == 0 && frac == 0 && (1..=2045).contains(&exp)
}

fn grid_supports_fused_sensed(grid: &FieldGrid, levels: u32) -> bool {
    if levels >= 31
        || !grid.cells_x().is_multiple_of(1_u32 << levels)
        || !grid.cells_y().is_multiple_of(1_u32 << levels)
    {
        return false;
    }
    let dx = grid.cell_width();
    let dy = grid.cell_height();
    is_exact_pow2_f64(dx) && is_exact_pow2_f64(dy) && is_exact_pow2_f64(dx * dy)
}

fn ensure_pyramid(
    pyramid: &mut SensorPyramid,
    pyramid_built: &mut bool,
    observed: &FieldState,
    workers: usize,
) -> Result<(), CoreError> {
    if !*pyramid_built {
        let _ = pyramid.build_on(observed, workers)?;
        *pyramid_built = true;
    }
    Ok(())
}

/// Read-only Phase 5–6 CPU overlap helper used alongside GPU-resident fused
/// sensing (`finish_staged_fused_sensed_v1`), where `&FieldState` is shared
/// immutably between the off-CPU upload/GPU thread and the CPU worker pool.
#[expect(
    clippy::too_many_arguments,
    reason = "runs Phase 5 uptake and Phase 6 fused chemistry strictly read-only on &FieldState during GPU-resident sensing"
)]
fn run_overlapped_phase56_readonly(
    rules: &Rules,
    population: &Population,
    observed: &FieldState,
    rows: &[Organism],
    spatial_rows: &[u32],
    row_to_spatial: &[u32],
    spatial_tile_offsets: &[usize; SPATIAL_TILES + 1],
    lanes: &mut [DecisionLane],
    cpu_workers: usize,
    demands: &mut Vec<Demand>,
    grants: &mut Grants,
    by_demand: &mut Bins,
    chem_comps: &mut [[f64; CHANNELS]],
    packet_compositions: &mut Vec<u32>,
    spatial_uptake: &mut Vec<(UptakeSettlement, EnergyBudget)>,
    uptake_result: &mut Option<Result<UptakeSummary, CoreError>>,
    fused_chem_done: &mut bool,
) {
    let rule = RequestRule {
        step: rules.step,
        capacity_per_second: rules.uptake_capacity,
        half_saturation_density: rules.half_saturation,
    };
    let uptake_res = demands_on_lanes(
        observed,
        &rule,
        rules.exchange,
        rows,
        demands,
        lanes,
        cpu_workers,
    )
    .and_then(|()| {
        resolve_uptake_packets_with_by_demand_on_workers(
            observed,
            rules.exchange,
            demands,
            grants,
            by_demand,
            cpu_workers,
        )
    });
    let uptake_ok = uptake_res.is_ok();
    *uptake_result = Some(uptake_res);
    if uptake_ok && !row_to_spatial.is_empty() {
        *fused_chem_done = spatial_chemistry_prepass_fused_slice(
            rules,
            population,
            observed,
            (by_demand, grants.packets(), grants.bins()),
            rows.len(),
            cpu_workers,
            spatial_rows,
            row_to_spatial,
            spatial_tile_offsets,
            (chem_comps, packet_compositions),
            spatial_uptake,
        );
    }
}

#[expect(
    clippy::too_many_arguments,
    reason = "runs Phase 5 uptake, Phase 6 fused chemistry, Working gather, eligible Stages 1-3, and eligible Phase 9 apply_grants_on on CPU while off-CPU controllers execute"
)]
fn run_overlapped_phase56(
    rules: &Rules,
    population: &Population,
    observed: &mut FieldState,
    rows: &[Organism],
    decisions: &[Decision],
    spatial_rows: &[u32],
    row_to_spatial: &[u32],
    spatial_tile_offsets: &[usize; SPATIAL_TILES + 1],
    lanes: &mut [DecisionLane],
    cpu_workers: usize,
    ov: &mut OverlapPhase56<'_>,
) {
    let rule = RequestRule {
        step: rules.step,
        capacity_per_second: rules.uptake_capacity,
        half_saturation_density: rules.half_saturation,
    };
    let uptake_res = demands_on_lanes(
        observed,
        &rule,
        rules.exchange,
        rows,
        ov.demands,
        lanes,
        cpu_workers,
    )
    .and_then(|()| {
        resolve_uptake_packets_with_by_demand_on_workers(
            observed,
            rules.exchange,
            ov.demands,
            ov.grants,
            ov.by_demand,
            cpu_workers,
        )
    });
    let uptake_ok = uptake_res.is_ok();
    ov.uptake_result = Some(uptake_res);
    if uptake_ok && ov.run_fused_chem && !row_to_spatial.is_empty() {
        if let Some(comp_prefix) = ov.fused_accel_prefix {
            if comp_prefix <= ov.compositions.len() {
                let (chem_comps, _) = ov.compositions.split_at_mut(comp_prefix);
                ov.fused_chem_done = spatial_chemistry_prepass_fused_slice(
                    rules,
                    population,
                    observed,
                    (ov.by_demand, ov.grants.packets(), ov.grants.bins()),
                    rows.len(),
                    cpu_workers,
                    spatial_rows,
                    row_to_spatial,
                    spatial_tile_offsets,
                    (chem_comps, ov.packet_compositions),
                    ov.spatial_uptake,
                );
            }
        } else {
            ov.fused_chem_done = spatial_chemistry_prepass_fused(
                rules,
                population,
                observed,
                (ov.by_demand, ov.grants.packets(), ov.grants.bins()),
                rows.len(),
                cpu_workers,
                spatial_rows,
                row_to_spatial,
                spatial_tile_offsets,
                (ov.compositions, ov.packet_compositions),
                ov.spatial_uptake,
            );
        }
    }
    let pre_meta: Option<&[[f64; 4]]> = match ov.fused_accel_prefix {
        Some(comp_prefix) => ov
            .compositions
            .get(comp_prefix..)
            .and_then(|tail| tail.as_flattened().as_chunks::<4>().0.get(..rows.len())),
        None => None,
    };
    if let Some(meta) = pre_meta
        && ov.fused_chem_done
        && !row_to_spatial.is_empty()
        && ov.watch_organism.is_none()
        && rules.v2.feature_bitmask() == 0
        && !ov.settle_tiles.is_empty()
        && ov.spatial_uptake.len() == rows.len()
        && row_to_spatial.len() == rows.len()
    {
        match gather_and_pre_settle_stage123_fused(
            rules,
            rows,
            (
                row_to_spatial,
                PrecomputedChemistry::Settled(ov.spatial_uptake.as_slice()),
            ),
            (meta, None),
            ov.working,
            ov.settle_tiles,
            cpu_workers,
        ) {
            Ok(active_tiles) => {
                ov.working_spatial = true;
                ov.working_result = Some(Ok(()));
                ov.pre_settled_tiles = active_tiles;
                if ov.can_apply_grants && active_tiles > 0 {
                    // `apply_grants_on` validates everything before mutating
                    // `observed`; on `Err` nothing is written and Phase 9
                    // reproduces the exact error.
                    ov.grants_applied = apply_grants_on(observed, ov.grants, cpu_workers).is_ok();
                }
            }
            Err(_) => {
                ov.working_spatial = false;
                ov.working_result = None;
                ov.pre_settled_tiles = 0;
            }
        }
        return;
    }
    ov.working_spatial = !row_to_spatial.is_empty();
    ov.working_result = Some(gather_working_rows(
        rules,
        rows,
        ov.crowding_counts,
        row_to_spatial,
        ov.from,
        rows.len(),
        ov.working,
        cpu_workers,
    ));
    if ov.fused_accel_prefix.is_none()
        && ov.fused_chem_done
        && ov.working_spatial
        && matches!(ov.working_result, Some(Ok(())))
        && ov.watch_organism.is_none()
        && rules.v2.motor().is_none()
        && rules.v2.waste().is_none()
        && rules.v2.polarity().is_none()
        && !ov.settle_tiles.is_empty()
        && decisions.len() == rows.len()
        && ov.spatial_uptake.len() == rows.len()
        && row_to_spatial.len() == rows.len()
    {
        match pre_settle_stage123(
            rules,
            population,
            (row_to_spatial, ov.spatial_uptake.as_slice()),
            decisions,
            ov.working.as_mut_slice(),
            ov.settle_tiles,
            cpu_workers,
        ) {
            Ok(active_tiles) => {
                ov.pre_settled_tiles = active_tiles;
                if ov.can_apply_grants && active_tiles > 0 {
                    // `apply_grants_on` validates everything before mutating
                    // `observed`; on `Err` nothing is written and Phase 9
                    // reproduces the exact error.
                    ov.grants_applied = apply_grants_on(observed, ov.grants, cpu_workers).is_ok();
                }
            }
            Err(_) => {
                // Force `World::prepare` to re-initialize `working` cleanly so
                // canonical `settle_all` reproduces the exact lowest-identity
                // error without observing partial overlap mutations.
                ov.pre_settled_tiles = 0;
                ov.working_result = None;
            }
        }
    }
}

/// The watched organism's observation in the step from `from` to `to`,
/// exactly as its decision read it: from the backend's sample for its row
/// when the decisions used the backend's samples, else from the reference
/// pyramid. `None` when it is not among `rows`, which are in identity order.
type WatchedObservation = (
    Option<Sensed>,
    Option<[f32; MAXIMUM_RECURRENT_STATE_WIDTH]>,
    Option<[f64; 4]>,
    Option<f64>,
    Option<f32>,
);

#[expect(
    clippy::too_many_arguments,
    reason = "watched observation mirrors decide_with inputs plus the watched id"
)]
fn watched(
    rules: &Rules,
    population: &Population,
    view: &PyramidView<'_>,
    sampled: Option<Sampled<'_>>,
    rows: &[Organism],
    crowding_counts: &[u32],
    id: OrganismId,
    [from, to]: [Tick; 2],
) -> Result<WatchedObservation, CoreError> {
    let Some((row, organism)) = rows
        .binary_search_by_key(&id, |organism| organism.id)
        .ok()
        .and_then(|row| rows.get(row).map(|organism| (row, organism)))
    else {
        return Ok((None, None, None, None, None));
    };
    let scale = genome_of(population, id)?.traits().sensing_scale();
    let prev_state =
        (rules.recurrent_state_width > 0).then(|| organism.held.recurrent_state_array());
    let c_den = rules
        .v2
        .sensors()
        .hippo_crowding()
        .and_then(|_| crowding_counts.get(row).copied())
        .map(hippo_crowding_sensor);
    let notch_h0 = rules.v2.notch_delta().map(|_| organism.last_neighbor_h0);
    if rules.v2.dual_carrier().is_some() {
        let dual_raw = match sampled {
            Some(Sampled::Dual(samples)) => match samples.get(row) {
                Some(&sample) => sample,
                None => view.sample_dual(organism.position, scale)?,
            },
            _ => view.sample_dual(organism.position, scale)?,
        };
        let dual_obs = encode_dual_for_controller(rules, organism, &dual_raw, from)?;
        return Ok((
            Some(Sensed {
                tick: from,
                scale,
                raw: dual_to_raw_sample(&dual_raw),
                observation: dual_obs.base,
                evaluated: due(rules, organism, to),
            }),
            prev_state,
            Some(dual_obs.trail_inputs),
            c_den,
            notch_h0,
        ));
    }
    let single = match sampled {
        Some(Sampled::Single(samples)) => samples.get(row),
        _ => None,
    };
    let raw = blended(population, view, organism, single)?;
    Ok((
        Some(Sensed {
            tick: from,
            scale,
            // The controller's encoding (2482af0), so the record is the job's
            // inputs bit for bit, not only after their narrowing to F32.
            observation: encode_for_controller(rules, organism, &raw, from)?,
            raw,
            evaluated: due(rules, organism, to),
        }),
        prev_state,
        None,
        c_den,
        notch_h0,
    ))
}

/// Project a 34-plane [`DualRawSample`] into a 33-plane [`RawSample`] for the
/// watched inspector summary (`[R_0, M^(0)_{0..23}, M^(1)_{0..7}]`).
fn dual_to_raw_sample(dual: &DualRawSample) -> RawSample {
    let mut values = [0.0; RESPONSE_TERMS];
    let mut dx = [0.0; RESPONSE_TERMS];
    let mut dy = [0.0; RESPONSE_TERMS];
    let c0_planes = 1 + CARRIER0_MOMENT_CHANNELS as usize;
    let c1_first = CARRIER1_FIRST_MOMENT_PLANE as usize;
    let c1_count = CARRIER1_MOMENT_CHANNELS as usize;
    values[..c0_planes].copy_from_slice(&dual.values[..c0_planes]);
    dx[..c0_planes].copy_from_slice(&dual.dx[..c0_planes]);
    dy[..c0_planes].copy_from_slice(&dual.dy[..c0_planes]);
    values[c0_planes..c0_planes + c1_count]
        .copy_from_slice(&dual.values[c1_first..c1_first + c1_count]);
    dx[c0_planes..c0_planes + c1_count].copy_from_slice(&dual.dx[c1_first..c1_first + c1_count]);
    dy[c0_planes..c0_planes + c1_count].copy_from_slice(&dual.dy[c1_first..c1_first + c1_count]);
    RawSample { values, dx, dy }
}

/// The organism's raw sample at its sensing scale: the backend's `raw` if
/// there is one, else the reference pyramid's.
fn blended(
    population: &Population,
    view: &PyramidView<'_>,
    organism: &Organism,
    raw: Option<&RawSample>,
) -> Result<RawSample, CoreError> {
    let genome = genome_of(population, organism.id)?;
    match raw {
        Some(raw) => Ok(*raw),
        None => view.sample(organism.position, genome.traits().sensing_scale()),
    }
}

/// The observation encoded from the organism's raw sample and its own
/// committed state at `from`, as its controller reads it:
/// [`observe_for_controller`], so the 69 `tanh`-saturated inputs avoid
/// 13-division F64 `expm1_neg` while keeping every bit after the
/// controller's F32 input narrowing (and the F64 gradients identical).
fn encode_for_controller(
    rules: &Rules,
    organism: &Organism,
    raw: &RawSample,
    from: Tick,
) -> Result<Observation, CoreError> {
    let intrinsic = Intrinsic {
        energy: organism.energy,
        age_seconds: age_seconds(organism.birth_tick, from, rules.step)?,
        velocity: organism.velocity,
        energy_change_per_second: organism.energy_change_rate,
    };
    observe_for_controller(raw, &intrinsic, &rules.scales)
}

/// Encode a 34-plane [`DualRawSample`] into a [`DualObservation`] (`V2-15`).
fn encode_dual_for_controller(
    rules: &Rules,
    organism: &Organism,
    raw: &DualRawSample,
    from: Tick,
) -> Result<DualObservation, CoreError> {
    let dual = rules
        .v2
        .dual_carrier()
        .ok_or_else(|| CoreError::StateConflict {
            operation: "encode dual-carrier sensors",
            detail: "dual-carrier encoding invoked without v2.carriers enabled".to_owned(),
        })?;
    let intrinsic = Intrinsic {
        energy: organism.energy,
        age_seconds: age_seconds(organism.birth_tick, from, rules.step)?,
        velocity: organism.velocity,
        energy_change_per_second: organism.energy_change_rate,
    };
    observe_dual_for_controller(
        raw,
        &intrinsic,
        &rules.scales,
        dual.trail_energy_density_scale(),
    )
}

/// Direct F32 sensor encoding into `out_inputs_f32` and `out_gradients` with
/// zero intermediate `[f64; 104]` or 528-byte gradient return copies, returning
/// `Ok(all_f32_finite)` tracked in registers while narrowing `f64 -> f32`.
#[inline]
fn encode_for_controller_f32_checked_into(
    rules: &Rules,
    organism: &Organism,
    raw: &RawSample,
    from: Tick,
    out_inputs_f32: &mut [f32; SENSOR_WIDTH],
    out_gradients: &mut [[f64; 2]; RESPONSE_TERMS],
) -> Result<bool, CoreError> {
    let intrinsic = Intrinsic {
        energy: organism.energy,
        age_seconds: age_seconds(organism.birth_tick, from, rules.step)?,
        velocity: organism.velocity,
        energy_change_per_second: organism.energy_change_rate,
    };
    observe_for_controller_f32_checked_into(
        raw,
        &intrinsic,
        &rules.scales,
        out_inputs_f32,
        out_gradients,
    )
}

/// Fused counterpart to [`encode_for_controller_f32_checked_into`] that takes
/// a pre-extracted [`Intrinsic`] (avoiding a second random read of 448-byte
/// `rows[row_idx]` inside `sample_batch_each`), stages unsaturated gradients
/// in an L1D-local 528-byte buffer (preserving the 2×-unrolled 4-channel/iter
/// NEON `tanh_poly9` loop with all 32 NEON registers free), and immediately
/// reduces `motion_response · gradients` in exact left-to-right 2-wide NEON
/// order, eliminating all 528-byte DRAM writes to `Scratch::decisions`.
#[inline(never)]
fn encode_for_controller_f32_checked_with_accel_into(
    rules: &Rules,
    intrinsic: &Intrinsic,
    raw: &RawSample,
    motion_response: &[f64; RESPONSE_TERMS],
    grads_scratch: &mut [[f64; 2]; RESPONSE_TERMS],
    out_inputs_f32: &mut [f32; SENSOR_WIDTH],
) -> Result<([f64; 2], bool), CoreError> {
    let finite = observe_for_controller_f32_checked_into(
        raw,
        intrinsic,
        &rules.scales,
        out_inputs_f32,
        grads_scratch,
    )?;
    let mut sum = [0.0_f64; 2];
    for (&c, &g) in motion_response
        .as_slice()
        .iter()
        .zip(grads_scratch.as_slice())
    {
        sum = [sum[0] + c * g[0], sum[1] + c * g[1]];
    }
    Ok((sum, finite))
}

/// Direct F32 sensor encoding into `out_inputs_f32` and `out_gradients` with
/// zero intermediate `[f64; 104]` or 528-byte gradient return copies.
#[inline]
fn encode_for_controller_f32_into(
    rules: &Rules,
    organism: &Organism,
    raw: &RawSample,
    from: Tick,
    out_inputs_f32: &mut [f32; SENSOR_WIDTH],
    out_gradients: &mut [[f64; 2]; RESPONSE_TERMS],
) -> Result<(), CoreError> {
    let intrinsic = Intrinsic {
        energy: organism.energy,
        age_seconds: age_seconds(organism.birth_tick, from, rules.step)?,
        velocity: organism.velocity,
        energy_change_per_second: organism.energy_change_rate,
    };
    observe_for_controller_f32_into(
        raw,
        &intrinsic,
        &rules.scales,
        out_inputs_f32,
        out_gradients,
    )
}

/// Direct F32 dual-carrier sensor encoding (`V2-15`) into `out_inputs_f32`,
/// `out_trail_f32`, and `out_gradients`, returning the unsaturated Carrier-1
/// trail energy gradient `[∂_x q_1, ∂_y q_1]`.
#[inline]
fn encode_dual_for_controller_f32_into(
    rules: &Rules,
    organism: &Organism,
    raw: &DualRawSample,
    from: Tick,
    out_inputs_f32: &mut [f32; SENSOR_WIDTH],
    out_trail_f32: &mut [f32; 4],
    out_gradients: &mut [[f64; 2]; RESPONSE_TERMS],
) -> Result<[f64; 2], CoreError> {
    let dual = rules
        .v2
        .dual_carrier()
        .ok_or_else(|| CoreError::StateConflict {
            operation: "encode dual-carrier sensors",
            detail: "dual-carrier encoding invoked without v2.carriers enabled".to_owned(),
        })?;
    let intrinsic = Intrinsic {
        energy: organism.energy,
        age_seconds: age_seconds(organism.birth_tick, from, rules.step)?,
        velocity: organism.velocity,
        energy_change_per_second: organism.energy_change_rate,
    };
    observe_dual_for_controller_f32_into(
        raw,
        &intrinsic,
        &rules.scales,
        dual.trail_energy_density_scale(),
        out_inputs_f32,
        out_trail_f32,
        out_gradients,
    )
}

/// Gradient-only encoding directly into `out_gradients` for an organism whose
/// controller is not due this tick (skips all 69 `tanh` saturations).
#[inline]
fn encode_gradients_only_into(
    rules: &Rules,
    organism: &Organism,
    raw: &RawSample,
    from: Tick,
    out_gradients: &mut [[f64; 2]; RESPONSE_TERMS],
) -> Result<(), CoreError> {
    let intrinsic = Intrinsic {
        energy: organism.energy,
        age_seconds: age_seconds(organism.birth_tick, from, rules.step)?,
        velocity: organism.velocity,
        energy_change_per_second: organism.energy_change_rate,
    };
    observe_gradients_only_into(raw, &intrinsic, &rules.scales, out_gradients)
}

/// Gradient-only dual-carrier encoding (`V2-15`) directly into `out_gradients`
/// for an organism whose controller is not due this tick (skips 71 `tanh`s),
/// returning the unsaturated Carrier-1 trail energy gradient `[∂_x q_1, ∂_y q_1]`.
#[inline]
fn encode_dual_gradients_only_into(
    rules: &Rules,
    organism: &Organism,
    raw: &DualRawSample,
    from: Tick,
    out_gradients: &mut [[f64; 2]; RESPONSE_TERMS],
) -> Result<[f64; 2], CoreError> {
    let dual = rules
        .v2
        .dual_carrier()
        .ok_or_else(|| CoreError::StateConflict {
            operation: "encode dual-carrier sensors",
            detail: "dual-carrier encoding invoked without v2.carriers enabled".to_owned(),
        })?;
    let intrinsic = Intrinsic {
        energy: organism.energy,
        age_seconds: age_seconds(organism.birth_tick, from, rules.step)?,
        velocity: organism.velocity,
        energy_change_per_second: organism.energy_change_rate,
    };
    observe_dual_gradients_only_into(
        raw,
        &intrinsic,
        &rules.scales,
        dual.trail_energy_density_scale(),
        out_gradients,
    )
}

/// Whether the organism evaluates its controller for precomputed
/// `tick_phase = to.get() % u64::from(rules.interval)`.
#[inline]
const fn due_at_phase(tick_phase: u64, organism: &Organism) -> bool {
    (organism.phase as u64) == tick_phase || !organism.held.is_valid()
}

/// Whether the organism evaluates its controller for tick `to`: due on its
/// phase, or forced because it holds no valid output.
#[inline]
const fn due(rules: &Rules, organism: &Organism, to: Tick) -> bool {
    due_at_phase(to.get() % (rules.interval as u64), organism)
}

/// The raw outputs a held output decodes from: the controller's, widened,
/// or zeroed under the chemistry-only variants.
fn raw_outputs<'a>(
    rules: &Rules,
    outputs: &[f32],
    buffer: &'a mut [f64; MAX_ACTION_WIDTH],
) -> Result<&'a [f64], CoreError> {
    let len = outputs.len();
    let dst = buffer
        .get_mut(..len)
        .ok_or_else(|| CoreError::LayoutMismatch {
            buffer: "held controller output",
            detail: format!("output width {len} exceeds maximum {MAX_ACTION_WIDTH}"),
        })?;
    if rules.variant.decides_from_zero() {
        dst.fill(0.0);
    } else {
        widen_slice(outputs, dst)?;
    }
    Ok(dst)
}

/// Decode `held` directly into `out`, avoiding per-organism `f64` widening
/// buffers and 336-byte `DecodedActions` return copies.
#[inline]
fn decode_held_into(
    rules: &Rules,
    organism: &Organism,
    held: &HeldOutput,
    out: &mut DecodedActions,
) -> Result<(), CoreError> {
    const ZERO_OUTPUTS: [f32; MAX_ACTION_WIDTH] = [0.0; MAX_ACTION_WIDTH];
    let outputs = held.outputs().ok_or_else(|| CoreError::StateConflict {
        operation: "decode held output",
        detail: format!("{} holds no valid output", organism.id),
    })?;
    let len = outputs.len();
    if len > MAX_ACTION_WIDTH {
        return Err(CoreError::LayoutMismatch {
            buffer: "held controller output",
            detail: format!("output width {len} exceeds maximum {MAX_ACTION_WIDTH}"),
        });
    }
    let slice = if rules.variant.decides_from_zero() {
        &ZERO_OUTPUTS[..len]
    } else {
        outputs
    };
    decode_with_layout_f32_finite_into(slice, rules.step, &rules.decoding, &rules.v2.actions(), out)
}

/// Decode `held` into [`DecodedActions`] for this tick.
fn decode_held(
    rules: &Rules,
    organism: &Organism,
    held: &HeldOutput,
) -> Result<DecodedActions, CoreError> {
    let mut actions = DecodedActions::default();
    decode_held_into(rules, organism, held, &mut actions)?;
    Ok(actions)
}

/// The rest of phase 4 from `gradients`: the held output, newly evaluated or
/// not, decoded.
fn finish_from_gradients(
    rules: &Rules,
    organism: &Organism,
    held: HeldOutput,
    evaluated: bool,
    gradients: [[f64; 2]; RESPONSE_TERMS],
) -> Result<Decision, CoreError> {
    Ok(Decision {
        held,
        evaluated,
        actions: decode_held(rules, organism, &held)?,
        gradients,
    })
}

/// The rest of phase 4: the held output, newly evaluated or not, decoded.
fn finish(
    rules: &Rules,
    organism: &Organism,
    held: HeldOutput,
    evaluated: bool,
    observation: &Observation,
) -> Result<Decision, CoreError> {
    finish_from_gradients(rules, organism, held, evaluated, observation.gradients)
}

/// Apply the frozen-decisions control only after the computed outputs and
/// recurrent state have been validated. Invalid backend output must still
/// trigger reference recovery, even when its action prefix will be ignored.
/// The new evaluation tick and recurrent state are kept; only valid prior
/// actions survive, so a newborn's first evaluation always supplies its own.
fn retain_frozen_actions(
    rules: &Rules,
    organism: &Organism,
    to: Tick,
    held: &mut HeldOutput,
) -> Result<(), CoreError> {
    if rules.variant.freezes_decisions()
        && let Some(outputs) = organism.held.outputs()
    {
        if rules.recurrent_state_width == 0 {
            held.write_evaluated_slice(to, outputs)?;
        } else {
            let state = held.recurrent_state_array();
            held.write_evaluated_recurrent_slice(
                to,
                outputs,
                &state[..rules.recurrent_state_width],
            )?;
        }
    }
    Ok(())
}

/// Shuffle only newly evaluated actions in stable organism-identity order.
/// The decision array may be spatially ordered; every address and cohort
/// position still comes from `rows`. All controller results have already
/// passed validation and reference recovery before this barrier.
fn shuffle_decisions(
    rules: &Rules,
    rows: &[Organism],
    row_to_spatial: &[u32],
    [from, to]: [Tick; 2],
    decisions: &mut [Decision],
    cohort: &mut Vec<usize>,
) -> Result<(), CoreError> {
    cohort.clear();
    reserve_for(cohort, rows.len(), "shuffled decision cohort")?;
    let decision_index = |row: usize| row_to_spatial.get(row).map_or(row, |&index| index as usize);
    for (row, organism) in rows.iter().enumerate() {
        let decision =
            decisions
                .get(decision_index(row))
                .ok_or_else(|| CoreError::StateConflict {
                    operation: "shuffle decisions",
                    detail: format!("{} has no decision", organism.id),
                })?;
        if decision.evaluated {
            if decision.held.evaluated_at() != Some(to) {
                return Err(CoreError::StateConflict {
                    operation: "shuffle decisions",
                    detail: format!("{} was not evaluated at this boundary", organism.id),
                });
            }
            cohort.push(row);
        }
    }
    if cohort.len() < 2 {
        cohort.clear();
        return Ok(());
    }
    let lane = Lane::new(0, LaneKind::DecisionShuffle, 0)?;
    for i in (1..cohort.len()).rev() {
        let row = cohort[i];
        let word = rules.rng.word0(Address {
            stream: Stream::Controls,
            entity: rows[row].id.get(),
            ordinal: from.get(),
            lane,
            draw: 0,
        });
        let j = choose(word, i).ok_or_else(|| CoreError::StateConflict {
            operation: "shuffle decisions",
            detail: "a nonempty donor prefix could not be selected".to_owned(),
        })?;
        let left = decision_index(row);
        let right = decision_index(cohort[j]);
        let left_held = decisions[left].held;
        let right_held = decisions[right].held;
        replace_held_actions(&mut decisions[left].held, &right_held, to)?;
        replace_held_actions(&mut decisions[right].held, &left_held, to)?;
    }
    for &row in cohort.iter() {
        let decision = &mut decisions[decision_index(row)];
        decode_held_into(rules, &rows[row], &decision.held, &mut decision.actions)?;
    }
    cohort.clear();
    Ok(())
}

/// Replace an action prefix without transferring the donor's recurrent
/// state. The caller supplies the common evaluation boundary of the cohort.
fn replace_held_actions(
    held: &mut HeldOutput,
    donor: &HeldOutput,
    to: Tick,
) -> Result<(), CoreError> {
    let outputs = donor.outputs().ok_or_else(|| CoreError::StateConflict {
        operation: "shuffle decisions",
        detail: "a due donor holds no evaluated actions".to_owned(),
    })?;
    let state_width = held.recurrent_state().len();
    if state_width == 0 {
        held.write_evaluated_slice(to, outputs)
    } else {
        let state = held.recurrent_state_array();
        held.write_evaluated_recurrent_slice(to, outputs, &state[..state_width])
    }
}

/// Populate optional v2 non-recurrent sensor slots (`dual-carrier-trails`,
/// `hippo-crowding` `c_den`, `notch-delta` `h̄_0`) into `expanded` beyond the
/// 104 baseline sensor entries.
fn fill_v2_extra_sensors(
    sensors: SensorLayout,
    trail_inputs: Option<[f64; 4]>,
    local_crowding: Option<u32>,
    notch_delta_h0: Option<f32>,
    expanded: &mut [f64; MAX_SENSOR_WIDTH],
) {
    if let (Some(start), Some(trail)) = (sensors.dual_carrier_trails(), trail_inputs) {
        expanded[start..start + trail.len()].copy_from_slice(&trail);
    }
    if let (Some(slot), Some(n_loc)) = (sensors.hippo_crowding(), local_crowding) {
        expanded[slot] = hippo_crowding_sensor(n_loc);
    }
    if let (Some(slot), Some(h_bar)) = (sensors.notch_delta(), notch_delta_h0) {
        expanded[slot] = f64::from(h_bar);
    }
}

/// Apply `V2-12` (`notch-delta`, `direct-lateral-inhibition-v1`) directly onto
/// post-Phase-4 `next_state[0]` right after `update_recurrent_state`:
/// `h''_0 = clamp(h'_0 - η_ND * last_neighbor_h0, -1, 1)`.
fn apply_notch_delta_inhibition(v2: &V2Rules, last_neighbor_h0: f32, next_state: &mut [f32]) {
    if let Some(nd) = v2.notch_delta()
        && nd.mode == NotchDeltaMode::DirectLateralInhibition
        && nd.inhibition_gain > 0.0
        && let Some(h0) = next_state.first_mut()
    {
        *h0 = (*h0 - (nd.inhibition_gain as f32) * last_neighbor_h0).clamp(-1.0_f32, 1.0_f32);
    }
}

/// Evaluate one due organism's controller on the scalar reference, handling
/// dynamic sensor/action layouts and optional gated recurrent state.
#[expect(
    clippy::too_many_arguments,
    reason = "reference controller evaluation inputs including optional v2 trail and crowding sensors"
)]
fn evaluate_reference_held(
    rules: &Rules,
    genome: &Genome,
    organism: &Organism,
    observation: &Observation,
    trail_inputs: Option<[f64; 4]>,
    local_crowding: Option<u32>,
    to: Tick,
    controller: &mut ControllerScratch,
) -> Result<HeldOutput, CoreError> {
    let eval = genome.controller(&rules.catalog, &rules.limits)?;
    let sensors = rules.v2.sensors();
    let obs_width = sensors.observation_width();
    let state_width = rules.recurrent_state_width;
    let mut expanded_obs = [0.0_f64; MAX_SENSOR_WIDTH];
    let sensor_slice: &[f64] = if obs_width == SENSOR_WIDTH {
        &observation.inputs
    } else {
        expanded_obs[..SENSOR_WIDTH].copy_from_slice(&observation.inputs);
        fill_v2_extra_sensors(
            sensors,
            trail_inputs,
            local_crowding,
            Some(organism.last_neighbor_h0),
            &mut expanded_obs,
        );
        &expanded_obs[..obs_width]
    };
    let mut held = if state_width > 0 {
        let prev_state = organism.held.recurrent_state_array();
        let mut next_state = [0.0_f32; MAXIMUM_RECURRENT_STATE_WIDTH];
        let raw = eval.evaluate_recurrent_slice(
            sensor_slice,
            &prev_state[..state_width],
            rules.v2.epigenetic_gate_bias(),
            controller,
            &mut next_state[..state_width],
        )?;
        apply_notch_delta_inhibition(
            &rules.v2,
            organism.last_neighbor_h0,
            &mut next_state[..state_width],
        );
        HeldOutput::evaluated_recurrent_slice(to, raw.as_slice(), &next_state[..state_width])?
    } else {
        let raw = eval.evaluate_raw(sensor_slice, controller)?;
        HeldOutput::evaluated_slice(to, raw.as_slice())?
    };
    retain_frozen_actions(rules, organism, to, &mut held)?;
    Ok(held)
}

/// Evaluate one deferred flat-F32 controller job on the scalar reference,
/// widening its already-narrowed F32 sensor slice without repeating a
/// `genome_of` lookup.
fn evaluate_reference_held_from_f32(
    rules: &Rules,
    eval: ReferenceController<'_>,
    organism: &Organism,
    inputs_f32: &[f32],
    to: Tick,
    controller: &mut ControllerScratch,
) -> Result<HeldOutput, CoreError> {
    let sensors = rules.v2.sensors();
    let obs_width = sensors.observation_width();
    let state_width = rules.recurrent_state_width;
    if state_width == 0 {
        let raw = eval.evaluate_raw_f32_inputs(&inputs_f32[..obs_width], controller)?;
        let mut held = HeldOutput::evaluated_slice(to, raw.as_slice())?;
        retain_frozen_actions(rules, organism, to, &mut held)?;
        return Ok(held);
    }
    let mut wide_obs = [0.0_f64; MAX_SENSOR_WIDTH];
    for (dst, &src) in wide_obs[..obs_width].iter_mut().zip(inputs_f32) {
        *dst = f64::from(src);
    }
    let prev_state = organism.held.recurrent_state_array();
    let mut next_state = [0.0_f32; MAXIMUM_RECURRENT_STATE_WIDTH];
    let raw = eval.evaluate_recurrent_slice(
        &wide_obs[..obs_width],
        &prev_state[..state_width],
        rules.v2.epigenetic_gate_bias(),
        controller,
        &mut next_state[..state_width],
    )?;
    apply_notch_delta_inhibition(
        &rules.v2,
        organism.last_neighbor_h0,
        &mut next_state[..state_width],
    );
    let mut held =
        HeldOutput::evaluated_recurrent_slice(to, raw.as_slice(), &next_state[..state_width])?;
    retain_frozen_actions(rules, organism, to, &mut held)?;
    Ok(held)
}

/// Write one backend's raw F32 slice directly into `out`, avoiding a 280-byte
/// stack `HeldOutput` temporary and copy in Pass 2 controller decode loops.
#[inline]
fn held_from_raw_slice_into(
    rules: &Rules,
    organism: &Organism,
    to: Tick,
    raw: &[f32],
    out: &mut HeldOutput,
) -> Result<(), CoreError> {
    let actions = rules.v2.actions();
    let action_width = actions.action_width();
    let state_width = rules.recurrent_state_width;
    let action_slice = raw
        .get(..action_width)
        .ok_or_else(|| CoreError::LayoutMismatch {
            buffer: "controller outputs",
            detail: format!(
                "backend returned {} outputs, expected at least {action_width}",
                raw.len()
            ),
        })?;
    if state_width > 0 {
        let tail = raw
            .get(action_width..)
            .ok_or_else(|| CoreError::LayoutMismatch {
                buffer: "controller outputs",
                detail: "backend output missed recurrent tail".to_owned(),
            })?;
        let prev_state = organism.held.recurrent_state_array();
        let mut next_state = [0.0_f32; MAXIMUM_RECURRENT_STATE_WIDTH];
        update_recurrent_state(
            &prev_state[..state_width],
            tail,
            rules.v2.epigenetic_gate_bias(),
            &mut next_state[..state_width],
        )?;
        apply_notch_delta_inhibition(
            &rules.v2,
            organism.last_neighbor_h0,
            &mut next_state[..state_width],
        );
        out.write_evaluated_recurrent_slice(to, action_slice, &next_state[..state_width])?;
    } else {
        out.write_evaluated_slice(to, action_slice)?;
    }
    retain_frozen_actions(rules, organism, to, out)
}

/// Build `HeldOutput` from one backend's raw F32 slice, applying the canonical
/// host `update_recurrent_state` when `state_width > 0`.
fn held_from_raw_slice(
    rules: &Rules,
    organism: &Organism,
    to: Tick,
    raw: &[f32],
) -> Result<HeldOutput, CoreError> {
    let mut held = HeldOutput::INVALID;
    held_from_raw_slice_into(rules, organism, to, raw, &mut held)?;
    Ok(held)
}

/// Build `HeldOutput` from one backend's full `RawOutputs`, applying the
/// canonical host `update_recurrent_state` when `state_width > 0`.
fn held_from_raw(
    rules: &Rules,
    organism: &Organism,
    to: Tick,
    raw: &RawOutputs,
) -> Result<HeldOutput, CoreError> {
    held_from_raw_slice(rules, organism, to, raw.as_slice())
}

/// Phases 3 and 4 for one organism (§8.1) written directly into `out` without
/// intermediate 1,360-byte `Observation` or 1,100-byte `Decision` copies or
/// F32→F64→F32 sensor widening/narrowing round-trips.
#[expect(
    clippy::too_many_arguments,
    reason = "in-place Phase 3-4 reference evaluation avoiding per-organism Observation and Decision copies"
)]
fn decide_from_raw_into(
    rules: &Rules,
    genome: &Genome,
    organism: &Organism,
    raw: &RawSample,
    local_crowding: Option<u32>,
    [from, to]: [Tick; 2],
    controller: &mut ControllerScratch,
    f16_tile: &mut F16TileScratch,
    out: &mut Decision,
) -> Result<(), CoreError> {
    if !due(rules, organism, to) {
        encode_gradients_only_into(rules, organism, raw, from, &mut out.gradients)?;
        out.held.copy_active_from(&organism.held);
        out.evaluated = false;
        return decode_held_into(rules, organism, &organism.held, &mut out.actions);
    }
    let sensors = rules.v2.sensors();
    let obs_width = sensors.observation_width();
    let state_width = rules.recurrent_state_width;
    if obs_width == SENSOR_WIDTH && state_width == 0 {
        let mut inputs_f32 = [0.0_f32; SENSOR_WIDTH];
        encode_for_controller_f32_into(
            rules,
            organism,
            raw,
            from,
            &mut inputs_f32,
            &mut out.gradients,
        )?;
        let eval = genome.controller(&rules.catalog, &rules.limits)?;
        let raw_out = eval.evaluate_raw_f32_inputs_with_tile(&inputs_f32, controller, f16_tile)?;
        held_from_raw_slice_into(rules, organism, to, raw_out.as_slice(), &mut out.held)?;
        out.evaluated = true;
        return decode_held_into(rules, organism, &out.held, &mut out.actions);
    }
    let observation = encode_for_controller(rules, organism, raw, from)?;
    let held = evaluate_reference_held(
        rules,
        genome,
        organism,
        &observation,
        None,
        local_crowding,
        to,
        controller,
    )?;
    out.held.copy_active_from(&held);
    out.evaluated = true;
    out.gradients = observation.gradients;
    decode_held_into(rules, organism, &out.held, &mut out.actions)
}

/// Phases 3 and 4 for one organism on a 34-plane dual-carrier field (`V2-15`).
/// Skips all 71 controller-input `tanh` saturations when not due this tick.
fn decide_from_dual_raw(
    rules: &Rules,
    genome: &Genome,
    organism: &Organism,
    raw: &DualRawSample,
    local_crowding: Option<u32>,
    [from, to]: [Tick; 2],
    controller: &mut ControllerScratch,
) -> Result<(Decision, [f64; 2]), CoreError> {
    if !due(rules, organism, to) {
        let mut gradients = [[0.0; 2]; RESPONSE_TERMS];
        let trail_grad =
            encode_dual_gradients_only_into(rules, organism, raw, from, &mut gradients)?;
        let dec = finish_from_gradients(rules, organism, organism.held, false, gradients)?;
        return Ok((dec, trail_grad));
    }
    let dual_obs = encode_dual_for_controller(rules, organism, raw, from)?;
    let held = evaluate_reference_held(
        rules,
        genome,
        organism,
        &dual_obs.base,
        Some(dual_obs.trail_inputs),
        local_crowding,
        to,
        controller,
    )?;
    let dec = finish(rules, organism, held, true, &dual_obs.base)?;
    Ok((dec, dual_obs.trail_gradient))
}

/// Run `work` over `rows` on at most `lanes.len()` threads: this one and
/// scoped workers it joins before returning. That is plan §3.4's bounded
/// reference adapter, not Asupersync-scheduled parallelism. The rows are
/// split into contiguous identity-ordered runs, the same split for the same
/// row and lane counts, one per lane; `work` gets the index of its run's
/// first row. The error returned is the first in identity order, as a
/// single thread would report it.
fn in_runs<F>(rows: &[Organism], lanes: &mut [DecisionLane], work: &F) -> Result<(), CoreError>
where
    F: Fn(usize, &[Organism], &mut DecisionLane) -> Result<(), CoreError> + Sync,
{
    let worker_budget = lanes.len();
    let used = worker_budget
        .min(rows.len().div_ceil(MINIMUM_ROWS_PER_LANE))
        .max(1);
    let Some((first, others)) = lanes.split_first_mut() else {
        return Err(CoreError::StateConflict {
            operation: "decide",
            detail: "no decision lane".to_owned(),
        });
    };
    if used == 1 {
        return work(0, rows, first);
    }
    let length = rows.len().div_ceil(used);
    let mut runs = rows.chunks(length);
    let head = runs.next().unwrap_or(&[]);
    let tail_count = runs.len();
    let mut tail_results: Vec<Result<(), CoreError>> = (0..tail_count).map(|_| Ok(())).collect();
    let mut head_result = Ok(());
    flife_core::pool::scope_workers(worker_budget, "decide", |scope| {
        for (index, ((run, lane), slot)) in runs
            .zip(others.iter_mut())
            .zip(tail_results.iter_mut())
            .enumerate()
        {
            scope.spawn(move || {
                *slot = work((index + 1) * length, run, lane);
            });
        }
        head_result = work(0, head, first);
    })?;
    head_result?;
    for result in tail_results {
        result?;
    }
    Ok(())
}

/// [`in_runs`] over rows that `work` changes: the same split into
/// contiguous identity-ordered runs, one per lane, each with the index of
/// its first row, returning each lane's output in lane order or the first
/// error in identity order. `operation` names the phase in its own refusals.
fn in_runs_mut<T, R, F>(
    rows: &mut [T],
    lanes: &mut [DecisionLane],
    operation: &'static str,
    work: &F,
) -> Result<Vec<R>, CoreError>
where
    T: Send,
    R: Send,
    F: Fn(usize, &mut [T], &mut DecisionLane) -> Result<R, CoreError> + Sync,
{
    let worker_budget = lanes.len();
    let used = worker_budget
        .min(rows.len().div_ceil(MINIMUM_ROWS_PER_LANE))
        .max(1);
    let Some((first, others)) = lanes.split_first_mut() else {
        return Err(CoreError::StateConflict {
            operation,
            detail: "no lane".to_owned(),
        });
    };
    if used == 1 {
        return Ok(vec![work(0, rows, first)?]);
    }
    let length = rows.len().div_ceil(used);
    let mut runs = rows.chunks_mut(length);
    let head = runs.next().unwrap_or_default();
    let tail_count = runs.len();
    let mut tail_results: Vec<Option<Result<R, CoreError>>> =
        (0..tail_count).map(|_| None).collect();
    let mut head_result: Option<Result<R, CoreError>> = None;
    flife_core::pool::scope_workers(worker_budget, operation, |scope| {
        for (index, ((run, lane), slot)) in runs
            .zip(others.iter_mut())
            .zip(tail_results.iter_mut())
            .enumerate()
        {
            scope.spawn(move || {
                *slot = Some(work((index + 1) * length, run, lane));
            });
        }
        head_result = Some(work(0, head, first));
    })?;
    let mut outputs = Vec::with_capacity(1 + tail_count);
    if let Some(result) = head_result {
        outputs.push(result?);
    }
    for result in tail_results.into_iter().flatten() {
        outputs.push(result?);
    }
    Ok(outputs)
}

/// Target number of dynamic work-stealing settle tiles for `workers` CPU
/// workers (`2..=4` tiles per worker, targeting ~72 tiles to absorb
/// heterogeneous P/E-core stragglers).
fn settle_tile_target(workers: usize) -> usize {
    72_usize
        .div_ceil(workers.max(1))
        .clamp(2, 4)
        .saturating_mul(workers.max(1))
}

/// Whether `(workers, rules, capacity, has_settle_backend)` uses pre-reserved
/// dynamic work-stealing `settle_tiles` instead of per-lane settle buffers.
const fn uses_settle_tiles(
    workers: usize,
    rules: &Rules,
    capacity: usize,
    has_settle_backend: bool,
) -> bool {
    !has_settle_backend
        && workers > 1
        && capacity >= SETTLE_TILE_THRESHOLD
        && matches!(rules.exchange, ExchangeKernel::GridCicV1)
}

/// Reserve or release [`Scratch::settle_tiles`] for `(workers, capacity)` so
/// large multi-worker `grid-cic-v1` worlds (`capacity ≥ 24,576`, CPU settle)
/// settle with zero per-tick allocations and without duplicating per-lane
/// settle staging buffers (FL-043).
fn fit_settle_tiles(
    tiles: &mut Vec<SettleTileBuf>,
    workers: usize,
    rules: &Rules,
    capacity: usize,
    has_settle_backend: bool,
) -> Result<(), CoreError> {
    if !uses_settle_tiles(workers, rules, capacity, has_settle_backend) {
        tiles.clear();
        tiles.shrink_to_fit();
        return Ok(());
    }
    let max_tiles = settle_tile_target(workers)
        .min(capacity.div_ceil(MINIMUM_ROWS_PER_LANE).max(1))
        .max(1);
    let max_sub = capacity.div_ceil(max_tiles).max(MINIMUM_ROWS_PER_LANE);
    let has_trail = rules.v2.dual_carrier().is_some();
    let has_byproducts = rules.v2.waste().is_some();
    tiles.truncate(max_tiles);
    tiles.shrink_to(max_tiles);
    if tiles.len() < max_tiles {
        tiles
            .try_reserve_exact(max_tiles - tiles.len())
            .map_err(|_| CoreError::AllocationFailed {
                buffer: "settle tiles",
                bytes: bytes_for::<SettleTileBuf>(max_tiles),
            })?;
        while tiles.len() < max_tiles {
            tiles.push(SettleTileBuf::default());
        }
    }
    for tile in tiles.iter_mut() {
        tile.fit(max_sub, has_trail, has_byproducts)?;
    }
    Ok(())
}

/// Divide one contiguous moment plane slice by `energies` into L1D-resident
/// `dst`, keeping a single plane active at a time (zero 4 MiB L1D set-conflict
/// aliasing) so LLVM emits 16-byte NEON `ldr q` + `fcvtl`/`fcvtl2` + `fdiv.2d`
/// (`0`-ULP bit-exact `f64::from(m) / e`).
#[inline]
fn divide_plane_contig(src: &[f32], energies: &[f64], dst: &mut [f64]) {
    let (s_q, s_r) = src.as_chunks::<4>();
    let (e_q, e_r) = energies.as_chunks::<4>();
    let (d_q, d_r) = dst.as_chunks_mut::<4>();
    for ((&m, &e), out) in s_q.iter().zip(e_q).zip(d_q) {
        *out = [
            f64::from(m[0]) / e[0],
            f64::from(m[1]) / e[1],
            f64::from(m[2]) / e[2],
            f64::from(m[3]) / e[3],
        ];
    }
    for ((&m, &e), out) in s_r.iter().zip(e_r).zip(d_r) {
        *out = f64::from(m) / e;
    }
}

/// Divide one sparse moment plane by `energies` at `cells` into L1D-resident
/// `dst`, processing four cells per iteration on a single plane (overlapping
/// L2 loads while avoiding 4-way 4 MiB L1D set-conflict aliasing across planes;
/// `0`-ULP bit-exact `f64::from(plane[c & mask]) / e`). Deriving `mask` from
/// `plane.len()` locally lets LLVM prove every masked index is in bounds even
/// when out-of-line.
#[inline]
fn divide_plane_sparse(plane: &[f32], cells: &[usize], energies: &[f64], dst: &mut [f64]) {
    let len = plane.len();
    if !len.is_power_of_two() {
        return;
    }
    let mask = len - 1;
    let (c_q, c_r) = cells.as_chunks::<4>();
    let (e_q, e_r) = energies.as_chunks::<4>();
    let (d_q, d_r) = dst.as_chunks_mut::<4>();
    for ((&c, &e), out) in c_q.iter().zip(e_q).zip(d_q) {
        let m0 = f64::from(plane[c[0] & mask]);
        let m1 = f64::from(plane[c[1] & mask]);
        let m2 = f64::from(plane[c[2] & mask]);
        let m3 = f64::from(plane[c[3] & mask]);
        *out = [m0 / e[0], m1 / e[1], m2 / e[2], m3 / e[3]];
    }
    for ((&c, &e), out) in c_r.iter().zip(e_r).zip(d_r) {
        *out = f64::from(plane[c & mask]) / e;
    }
}

/// Transpose four L1D-resident staged plane vectors (`t0..t3`) into contiguous
/// `dst[..][ch..ch+4]` slices, processing two cells per iteration so LLVM emits
/// 16-byte `ldr q` loads, `zip1.2d`/`zip2.2d` transposes, and `stp q, q` stores.
#[inline]
fn transpose_four_planes_contig(
    ch: usize,
    t0: &[f64],
    t1: &[f64],
    t2: &[f64],
    t3: &[f64],
    dst: &mut [[f64; CHANNELS]],
) {
    let (t0_p, t0_r) = t0.as_chunks::<2>();
    let (t1_p, t1_r) = t1.as_chunks::<2>();
    let (t2_p, t2_r) = t2.as_chunks::<2>();
    let (t3_p, t3_r) = t3.as_chunks::<2>();
    let (d_p, d_r) = dst.as_chunks_mut::<2>();
    for ((((dp, &a0), &a1), &a2), &a3) in d_p.iter_mut().zip(t0_p).zip(t1_p).zip(t2_p).zip(t3_p) {
        let out0 = &mut dp[0][ch..ch + 4];
        out0[0] = a0[0];
        out0[1] = a1[0];
        out0[2] = a2[0];
        out0[3] = a3[0];
        let out1 = &mut dp[1][ch..ch + 4];
        out1[0] = a0[1];
        out1[1] = a1[1];
        out1[2] = a2[1];
        out1[3] = a3[1];
    }
    for ((((out_cell, &v0), &v1), &v2), &v3) in
        d_r.iter_mut().zip(t0_r).zip(t1_r).zip(t2_r).zip(t3_r)
    {
        let out = &mut out_cell[ch..ch + 4];
        out[0] = v0;
        out[1] = v1;
        out[2] = v2;
        out[3] = v3;
    }
}

/// Compute normalized chemical compositions `m / e` for `new_cells` directly
/// into a worker lane's L2-resident `comps_out` slice, staging four moment
/// planes one plane at a time through a 1 KiB L1D buffer (`plane_tmp`) before
/// writing contiguous 32-byte `ch..ch+4` slices into `comps_out`. Processing
/// one plane at a time eliminates 4-way 4 MiB L1D set-conflict aliasing and
/// forces 16-byte `ldr q` loads on contiguous runs while lookahead splitting
/// prevents sparse 1-cell gaps from poisoning following contiguous halo rows.
#[expect(
    clippy::too_many_lines,
    reason = "4-plane contiguous and sparse batched composition kernels"
)]
#[inline(never)]
fn compute_tile_compositions(
    observed: &FieldState,
    new_cells: &[u32],
    comps_out: &mut [[f64; CHANNELS]],
) -> Result<(), CoreError> {
    // 68 cells fits an entire 66-cell `1024²` (`64×64` tile + 2-cell halo) row
    // in a single contiguous 32-plane sweep (eliminating 3× per-row 4 MiB plane
    // jumps and 2-cell remainders) while keeping `plane_tmp` (2.1 KiB) and the
    // active `comps_out` slice (17 KiB) comfortably inside Apple Silicon's L1D.
    const COMP_BATCH: usize = 68;

    let energy_plane = observed.energy();
    let total_cells = energy_plane.len();
    let all_data = observed.as_slice();
    let planes = observed.planes() as usize;
    let active_channels = observed.carrier0_moments_count();
    if !total_cells.is_power_of_two()
        || active_channels > CHANNELS
        || planes < 1 + active_channels
        || all_data.len() != planes.saturating_mul(total_cells)
        || comps_out.len() < new_cells.len()
    {
        return Err(CoreError::LayoutMismatch {
            buffer: "field",
            detail: "fused chemistry tile composition layout mismatch".to_owned(),
        });
    }
    let e_mask = total_cells - 1;
    let mut cells = [0_usize; COMP_BATCH];
    let mut energies = [0.0_f64; COMP_BATCH];
    let mut slots = [0_usize; COMP_BATCH];
    let mut plane_tmp = [[0.0_f64; COMP_BATCH]; 4];
    let n = new_cells.len();
    let quad_channels = (active_channels / 4) * 4;
    let mut i = 0_usize;
    while i < n {
        let batch_start = i;
        let mut batch_count = 0_usize;
        let mut cells_contig = true;
        while i < n && batch_count < COMP_BATCH {
            let cell = new_cells[i] as usize;
            if batch_count > 0 {
                let prev = cells[batch_count - 1];
                if cells_contig {
                    if cell != prev.wrapping_add(1) {
                        // Flush a contiguous run on a row jump, once >= 4 cells
                        // are queued, or when a new >= 4-cell contiguous run
                        // starts at `i` (so a 1-cell gap early in the batch
                        // never poisons the trailing halo run into sparse mode).
                        if batch_count >= 4
                            || cell.wrapping_sub(prev) >= 32
                            || (i + 3 < n && (new_cells[i + 3] as usize) == cell.wrapping_add(3))
                        {
                            break;
                        }
                        cells_contig = false;
                    }
                } else if i + 3 < n && (new_cells[i + 3] as usize) == cell.wrapping_add(3) {
                    break;
                }
            }
            let e = f64::from(energy_plane[cell & e_mask]);
            if e > 0.0 {
                cells[batch_count] = cell;
                energies[batch_count] = e;
                slots[batch_count] = i;
                if active_channels < CHANNELS {
                    comps_out[i][active_channels..].fill(0.0);
                }
                batch_count += 1;
            } else {
                comps_out[i] = [0.0; CHANNELS];
            }
            i += 1;
        }
        if batch_count == 0 {
            continue;
        }
        let slots_contig = i - batch_start == batch_count;
        let c0 = cells[0];
        let contig_in_bounds = cells_contig
            && c0
                .checked_add(batch_count)
                .is_some_and(|end| end <= total_cells);
        let e_slice = &energies[..batch_count];
        let c_slice = &cells[..batch_count];
        let mut ch = 0_usize;
        while ch < quad_channels {
            for (p, tmp_row) in plane_tmp.iter_mut().enumerate() {
                let base = (ch + p + 1) * total_cells;
                let plane = &all_data[base..base + total_cells];
                if contig_in_bounds {
                    divide_plane_contig(
                        &plane[c0..c0 + batch_count],
                        e_slice,
                        &mut tmp_row[..batch_count],
                    );
                } else {
                    divide_plane_sparse(plane, c_slice, e_slice, &mut tmp_row[..batch_count]);
                }
            }
            if slots_contig {
                transpose_four_planes_contig(
                    ch,
                    &plane_tmp[0][..batch_count],
                    &plane_tmp[1][..batch_count],
                    &plane_tmp[2][..batch_count],
                    &plane_tmp[3][..batch_count],
                    &mut comps_out[batch_start..batch_start + batch_count],
                );
            } else {
                for (k, &slot) in slots[..batch_count].iter().enumerate() {
                    let out = &mut comps_out[slot][ch..ch + 4];
                    out[0] = plane_tmp[0][k];
                    out[1] = plane_tmp[1][k];
                    out[2] = plane_tmp[2][k];
                    out[3] = plane_tmp[3][k];
                }
            }
            ch += 4;
        }
        while ch < active_channels {
            let base = (ch + 1) * total_cells;
            let plane = &all_data[base..base + total_cells];
            if slots_contig && contig_in_bounds {
                for ((out_cell, &m), &e) in comps_out[batch_start..batch_start + batch_count]
                    .iter_mut()
                    .zip(&plane[c0..c0 + batch_count])
                    .zip(e_slice)
                {
                    out_cell[ch] = f64::from(m) / e;
                }
            } else if slots_contig {
                for ((out_cell, &cell), &e) in comps_out[batch_start..batch_start + batch_count]
                    .iter_mut()
                    .zip(c_slice)
                    .zip(e_slice)
                {
                    out_cell[ch] = f64::from(plane[cell & e_mask]) / e;
                }
            } else {
                for ((&slot, &cell), &e) in slots[..batch_count].iter().zip(c_slice).zip(e_slice) {
                    comps_out[slot][ch] = f64::from(plane[cell & e_mask]) / e;
                }
            }
            ch += 1;
        }
    }
    Ok(())
}

/// Fused Phase-6 L2-resident tile-local compositions + chemistry pre-pass:
/// eliminates the separate `compositions_into` barrier and 67 MB global DRAM
/// compositions round-trip on multi-worker `grid-cic-v1` worlds.
///
/// Each spatial macro-tile `(tx, ty)` covers a `(tile_w + 2) × (tile_h + 2)`
/// periodic halo of grid cells (`<= 66 × 66 = 4,356` cells on `512²`). Each
/// worker lane carves a disjoint `<= 1.1 MiB` composition slice from
/// `cell_compositions` and two disjoint `halo_cells` `u32` index slices
/// (`halo_to_local`, `tile_cells`) from `packet_compositions` (zero new heap
/// allocations, zero large stack buffers, preserving `World::footprint`
/// exactly). Occupied halo cells are discovered directly from
/// `grants_bins.offsets()` in ascending row-major field order, composed via
/// [`compute_tile_compositions`] directly into L2, and consumed immediately in
/// one pass over the tile's organisms. Returns `true` if `spatial_uptake` is
/// fully populated (skipping `compositions_into`); returns `false` (leaving
/// `spatial_uptake` empty) to fall back cleanly to the canonical
/// `compositions_into` + `settle_all` path.
/// Maximum halo cells per spatial macro-tile for fused Phase-6 tile-local
/// compositions (`66 × 66 = 4,356` on `1024²`).
const MAX_HALO_CELLS: usize = 4_608;

/// Compute `(comp_prefix, meta_slots)` inside `Scratch::compositions` when
/// the unused tail beyond `workers * halo_cells` can store `rows_len`
/// 32-byte `[accel_x, accel_y, sensor_cost, controller_cost]` metadata records
/// (`[f64; 4]`) with zero extra memory.
fn fused_accel_layout(
    rules: &Rules,
    workers: usize,
    rows_len: usize,
    compositions_cap: usize,
    packet_compositions_cap: usize,
) -> Option<(usize, usize)> {
    if workers <= 1 || rows_len == 0 {
        return None;
    }
    let gx = rules.grid.cells_x() as usize;
    let gy = rules.grid.cells_y() as usize;
    let total_cells = gx.checked_mul(gy)?;
    if !gx.is_power_of_two()
        || !gy.is_power_of_two()
        || gx < SPATIAL_NX
        || gy < SPATIAL_NY
        || !total_cells.is_power_of_two()
        || total_cells >= u32::MAX as usize
    {
        return None;
    }
    let halo_cells = (gx / SPATIAL_NX + 2).checked_mul(gy / SPATIAL_NY + 2)?;
    if halo_cells == 0 || halo_cells > MAX_HALO_CELLS {
        return None;
    }
    let comp_prefix = workers.checked_mul(halo_cells)?;
    let total_u32_slots = workers.checked_mul(halo_cells.checked_mul(2)?)?;
    let meta_per_slot = CHANNELS / 4;
    let meta_slots = rows_len.div_ceil(meta_per_slot);
    if comp_prefix.checked_add(meta_slots)? > compositions_cap
        || total_u32_slots > packet_compositions_cap
    {
        return None;
    }
    Some((comp_prefix, meta_slots))
}

#[expect(
    clippy::too_many_arguments,
    reason = "private Phase-6 fused L2-pinned halo-scan compositions and chemistry wrapper"
)]
fn spatial_chemistry_prepass_fused(
    rules: &Rules,
    population: &Population,
    observed: &FieldState,
    grants: (&Bins, &[GrantPacket], &Bins),
    count: usize,
    workers: usize,
    spatial_rows: &[u32],
    row_to_spatial: &[u32],
    spatial_tile_offsets: &[usize; SPATIAL_TILES + 1],
    compositions: (&mut Vec<[f64; CHANNELS]>, &mut Vec<u32>),
    spatial_uptake: &mut Vec<(UptakeSettlement, EnergyBudget)>,
) -> bool {
    let (cell_compositions, packet_compositions) = compositions;
    let grid = observed.grid();
    let gx = grid.cells_x() as usize;
    let gy = grid.cells_y() as usize;
    if workers <= 1
        || !gx.is_power_of_two()
        || !gy.is_power_of_two()
        || gx < SPATIAL_NX
        || gy < SPATIAL_NY
    {
        spatial_uptake.clear();
        return false;
    }
    let halo_cells = (gx / SPATIAL_NX + 2).saturating_mul(gy / SPATIAL_NY + 2);
    let Some(total_comp_slots) = workers.checked_mul(halo_cells) else {
        spatial_uptake.clear();
        return false;
    };
    if halo_cells == 0
        || halo_cells > MAX_HALO_CELLS
        || total_comp_slots > cell_compositions.capacity()
    {
        spatial_uptake.clear();
        return false;
    }
    set_len_reuse(cell_compositions, total_comp_slots, [0.0; CHANNELS]);
    spatial_chemistry_prepass_fused_slice(
        rules,
        population,
        observed,
        grants,
        count,
        workers,
        spatial_rows,
        row_to_spatial,
        spatial_tile_offsets,
        (cell_compositions.as_mut_slice(), packet_compositions),
        spatial_uptake,
    )
}

#[expect(
    clippy::too_many_arguments,
    reason = "private Phase-6 fused L2-pinned halo-scan compositions and chemistry slice wrapper"
)]
fn spatial_chemistry_prepass_fused_slice(
    rules: &Rules,
    population: &Population,
    observed: &FieldState,
    grants: (&Bins, &[GrantPacket], &Bins),
    count: usize,
    workers: usize,
    spatial_rows: &[u32],
    row_to_spatial: &[u32],
    spatial_tile_offsets: &[usize; SPATIAL_TILES + 1],
    compositions: (&mut [[f64; CHANNELS]], &mut Vec<u32>),
    spatial_uptake: &mut Vec<(UptakeSettlement, EnergyBudget)>,
) -> bool {
    if spatial_chemistry_prepass_fused_inner(
        rules,
        population,
        observed,
        grants,
        count,
        workers,
        spatial_rows,
        row_to_spatial,
        spatial_tile_offsets,
        compositions,
        spatial_uptake,
    ) {
        true
    } else {
        spatial_uptake.clear();
        false
    }
}

#[expect(
    clippy::too_many_arguments,
    clippy::too_many_lines,
    reason = "private Phase-6 fused spatial halo-composition + chemistry pre-pass inner body"
)]
fn spatial_chemistry_prepass_fused_inner(
    rules: &Rules,
    population: &Population,
    observed: &FieldState,
    grants: (&Bins, &[GrantPacket], &Bins),
    count: usize,
    workers: usize,
    spatial_rows: &[u32],
    row_to_spatial: &[u32],
    spatial_tile_offsets: &[usize; SPATIAL_TILES + 1],
    compositions: (&mut [[f64; CHANNELS]], &mut Vec<u32>),
    spatial_uptake: &mut Vec<(UptakeSettlement, EnergyBudget)>,
) -> bool {
    let ordered_slots = population.ordered_slots();
    let (by_demand, granted, grants_bins) = grants;
    let (cell_compositions, packet_compositions) = compositions;
    if workers <= 1
        || count == 0
        || row_to_spatial.len() != count
        || spatial_rows.len() != count
        || spatial_tile_offsets[SPATIAL_TILES] != count
        || ordered_slots.len() != count
        || spatial_uptake.capacity() < count
        || rules.v2.affinity_rotation_enabled()
        || rules.limits.affinity_norm() > rules.chemistry.affinity_norm_limit()
        || !rules.exchange.is_grid_cic()
    {
        return false;
    }

    let grid = observed.grid();
    let gx = grid.cells_x() as usize;
    let gy = grid.cells_y() as usize;
    let energy_plane = observed.energy();
    let total_cells = energy_plane.len();
    let all_data = observed.as_slice();
    let planes = observed.planes() as usize;
    let active_channels = observed.carrier0_moments_count();
    let grant_offsets = grants_bins.offsets();
    if !gx.is_power_of_two()
        || !gy.is_power_of_two()
        || gx < SPATIAL_NX
        || gy < SPATIAL_NY
        || gx.checked_mul(gy) != Some(total_cells)
        || !total_cells.is_power_of_two()
        || total_cells >= u32::MAX as usize
        || active_channels > CHANNELS
        || all_data.len() != planes.saturating_mul(total_cells)
        || grants_bins.order().len() != granted.len()
        || grant_offsets.len() != total_cells + 1
    {
        return false;
    }

    let tile_w = gx / SPATIAL_NX;
    let tile_h = gy / SPATIAL_NY;
    let halo_w = tile_w + 2;
    let halo_h = tile_h + 2;
    let halo_cells = halo_w.saturating_mul(halo_h);
    if halo_cells == 0 || halo_cells > MAX_HALO_CELLS {
        return false;
    }

    // Carve per-lane L2 buffers strictly inside already-reserved capacities
    // (zero heap growth).
    let Some(total_comp_slots) = workers.checked_mul(halo_cells) else {
        return false;
    };
    let Some(u32_per_lane) = halo_cells.checked_mul(2) else {
        return false;
    };
    let Some(total_u32_slots) = workers.checked_mul(u32_per_lane) else {
        return false;
    };
    if total_comp_slots > cell_compositions.len()
        || total_u32_slots > packet_compositions.capacity()
    {
        return false;
    }

    let Ok(zero_budget) = EnergyBudget::new(0.0) else {
        return false;
    };
    let placeholder = (
        UptakeSettlement {
            absorbed: 0.0,
            gain: 0.0,
            toxicity: flife_core::ledger::Payment {
                requested: 0.0,
                paid: 0.0,
            },
        },
        zero_budget,
    );
    set_len_reuse(spatial_uptake, count, placeholder);
    set_len_reuse(packet_compositions, total_u32_slots, 0_u32);

    // Keep normal spatial macro-tiles unsplit so each tile's halo cells are
    // composed once, while still splitting extreme hotspot tiles for balance.
    let max_sub_tile = count
        .div_ceil(workers.saturating_mul(2))
        .max(MINIMUM_ROWS_PER_LANE);
    struct FusedChemTile<'a> {
        tx: usize,
        ty: usize,
        row_indices: &'a [u32],
        out: &'a mut [(UptakeSettlement, EnergyBudget)],
    }
    let mut tiles: Vec<FusedChemTile<'_>> = Vec::with_capacity(SPATIAL_TILES);
    let mut rem_out = spatial_uptake.as_mut_slice();
    for t in 0..SPATIAL_TILES {
        let base = spatial_tile_offsets[t];
        let end = spatial_tile_offsets[t + 1];
        let tile_count = end.saturating_sub(base);
        if tile_count == 0 {
            continue;
        }
        let tx = t % SPATIAL_NX;
        let ty = t / SPATIAL_NX;
        let mut off = 0_usize;
        while off < tile_count {
            let sub_len = (tile_count - off).min(max_sub_tile);
            let (out_head, out_tail) = rem_out.split_at_mut(sub_len);
            rem_out = out_tail;
            tiles.push(FusedChemTile {
                tx,
                ty,
                row_indices: &spatial_rows[base + off..base + off + sub_len],
                out: out_head,
            });
            off += sub_len;
        }
    }
    // Schedule the densest macro-tiles first (LPT) so P-cores start on hotspot
    // colonies immediately and E-cores finish lighter tiles without tail wait;
    // every tile writes its own disjoint `out` slice and any error falls back
    // to canonical ascending `settle_all`.
    tiles.sort_unstable_by_key(|tile| std::cmp::Reverse(tile.row_indices.len()));

    struct ChemLane<'a> {
        comps: &'a mut [[f64; CHANNELS]],
        halo_to_local: &'a mut [u32],
        tile_cells: &'a mut [u32],
    }
    let mut chem_lanes: Vec<ChemLane<'_>> = Vec::with_capacity(workers);
    let mut rem_comps = &mut cell_compositions[..total_comp_slots];
    let mut rem_u32 = packet_compositions.as_mut_slice();
    for _ in 0..workers {
        let (comps, next_comps) = rem_comps.split_at_mut(halo_cells);
        rem_comps = next_comps;
        let (lane_u32, next_u32) = rem_u32.split_at_mut(u32_per_lane);
        rem_u32 = next_u32;
        let (halo_to_local, tile_cells) = lane_u32.split_at_mut(halo_cells);
        chem_lanes.push(ChemLane {
            comps,
            halo_to_local,
            tile_cells,
        });
    }

    let x_shift = gx.trailing_zeros();
    let x_mask = gx - 1;
    let y_mask = gy - 1;
    let compact_dense = population.is_compact_dense();

    let ok = flife_core::pool::try_parallel_tasks_with_lanes(
        workers,
        "phase 6 fused spatial chemistry",
        &mut chem_lanes,
        &mut tiles,
        |_, tile, lane| {
            let x0 = (tile.tx * tile_w + gx - 1) & x_mask;
            let y0 = (tile.ty * tile_h + gy - 1) & y_mask;

            // Step 1: Discover all occupied halo cells directly from
            // `grants_bins.offsets()` in ascending row-major order.
            let mut tile_distinct = 0_usize;
            if x0 + halo_w <= gx {
                let halo_to_local = &mut lane.halo_to_local[..halo_cells];
                let tile_cells = &mut lane.tile_cells[..halo_cells];
                for (dy, halo_row) in halo_to_local.chunks_exact_mut(halo_w).enumerate() {
                    let cy = (y0 + dy) & y_mask;
                    let row_start = (cy << x_shift) + x0;
                    let row_offs = &grant_offsets[row_start..row_start + halo_w + 1];
                    for (dx, (slot, pair)) in
                        halo_row.iter_mut().zip(row_offs.windows(2)).enumerate()
                    {
                        let active = pair[0] < pair[1];
                        #[expect(
                            clippy::cast_possible_truncation,
                            reason = "tile_distinct < halo_cells <= MAX_HALO_CELLS <= u32::MAX"
                        )]
                        let local_id = tile_distinct as u32;
                        *slot = if active { local_id } else { u32::MAX };
                        if let Some(cell_dst) = tile_cells.get_mut(tile_distinct) {
                            #[expect(
                                clippy::cast_possible_truncation,
                                reason = "row_start + dx < total_cells < u32::MAX"
                            )]
                            {
                                *cell_dst = (row_start + dx) as u32;
                            }
                        }
                        tile_distinct += usize::from(active);
                    }
                }
            } else {
                let halo_to_local = &mut lane.halo_to_local[..halo_cells];
                let tile_cells = &mut lane.tile_cells[..halo_cells];
                for (dy, halo_row) in halo_to_local.chunks_exact_mut(halo_w).enumerate() {
                    let cy = (y0 + dy) & y_mask;
                    let row_base = cy << x_shift;
                    for (dx, slot) in halo_row.iter_mut().enumerate() {
                        let cx = (x0 + dx) & x_mask;
                        let cell = row_base + cx;
                        let active = grant_offsets[cell] < grant_offsets[cell + 1];
                        #[expect(
                            clippy::cast_possible_truncation,
                            reason = "tile_distinct < halo_cells <= MAX_HALO_CELLS <= u32::MAX"
                        )]
                        let local_id = tile_distinct as u32;
                        *slot = if active { local_id } else { u32::MAX };
                        if let Some(cell_dst) = tile_cells.get_mut(tile_distinct) {
                            #[expect(
                                clippy::cast_possible_truncation,
                                reason = "cell < total_cells < u32::MAX"
                            )]
                            {
                                *cell_dst = cell as u32;
                            }
                        }
                        tile_distinct += usize::from(active);
                    }
                }
            }

            // Step 2: Compute compositions of all occupied halo cells into L2.
            if tile_distinct > 0 {
                compute_tile_compositions(
                    observed,
                    &lane.tile_cells[..tile_distinct],
                    &mut lane.comps[..tile_distinct],
                )?;
            }

            // Step 3: Settle chemistry in pairs of organisms while
            // `lane.comps[..tile_distinct]` stays hot in L2 cache so
            // `dot4_channels_pair` saturates all 4 FP add pipelines.
            let comps_ready = &lane.comps[..tile_distinct];
            let halo_map = &lane.halo_to_local[..halo_cells];
            #[derive(Clone, Copy)]
            struct HaloGeom {
                total_cells: usize,
                x_mask: usize,
                y_mask: usize,
                x_shift: u32,
                x0: usize,
                y0: usize,
                halo_w: usize,
                halo_h: usize,
                tile_distinct: usize,
            }
            struct LoadedOrg<'a> {
                aff: &'a [f64; CHANNELS],
                budget: EnergyBudget,
                pkts: [(f64, u32); PACKETS_PER_ORGANISM],
                n: usize,
            }
            #[cold]
            #[inline(never)]
            fn err_fused_fallback() -> CoreError {
                CoreError::StateConflict {
                    operation: "fused spatial chemistry prepass",
                    detail: String::new(),
                }
            }

            #[cold]
            #[inline(never)]
            fn load_org<'a>(
                row_u32: u32,
                ordered_slots: &[u32],
                population: &'a Population,
                by_demand: &Bins,
                granted: &[GrantPacket],
                halo_map: &[u32],
                geom: HaloGeom,
            ) -> Result<LoadedOrg<'a>, CoreError> {
                let row_idx = row_u32 as usize;
                let phys_slot = ordered_slots[row_idx] as usize;
                let Some((energy, genome)) = population.chemistry_slot_read(phys_slot) else {
                    return Err(err_fused_fallback());
                };
                let bucket = by_demand.bucket(row_idx);
                if bucket.len() > PACKETS_PER_ORGANISM {
                    return Err(err_fused_fallback());
                }
                let mut pkts = [(0.0_f64, 0_u32); PACKETS_PER_ORGANISM];
                let mut n = 0_usize;
                for &at in bucket {
                    let Some(packet) = granted.get(at as usize) else {
                        return Err(err_fused_fallback());
                    };
                    let cell = packet.cell;
                    if cell >= geom.total_cells {
                        return Err(err_fused_fallback());
                    }
                    let dx = (cell & geom.x_mask).wrapping_sub(geom.x0) & geom.x_mask;
                    let dy = (cell >> geom.x_shift).wrapping_sub(geom.y0) & geom.y_mask;
                    if dx >= geom.halo_w || dy >= geom.halo_h {
                        return Err(err_fused_fallback());
                    }
                    let local_idx = halo_map[dy * geom.halo_w + dx];
                    if (local_idx as usize) >= geom.tile_distinct {
                        return Err(err_fused_fallback());
                    }
                    pkts[n] = (packet.granted, local_idx);
                    n += 1;
                }
                let budget = EnergyBudget::new(energy)?;
                Ok(LoadedOrg {
                    aff: genome.traits().affinity(),
                    budget,
                    pkts,
                    n,
                })
            }

            #[inline(always)]
            fn map_halo_comp<'c>(
                cell: usize,
                halo_map: &[u32],
                comps_ready: &'c [[f64; CHANNELS]],
                geom: HaloGeom,
            ) -> Option<&'c [f64; CHANNELS]> {
                if cell >= geom.total_cells {
                    return None;
                }
                let dx = (cell & geom.x_mask).wrapping_sub(geom.x0) & geom.x_mask;
                let dy = (cell >> geom.x_shift).wrapping_sub(geom.y0) & geom.y_mask;
                if dx >= geom.halo_w || dy >= geom.halo_h {
                    return None;
                }
                let local_idx = halo_map[dy * geom.halo_w + dx] as usize;
                comps_ready.get(local_idx)
            }

            #[inline(always)]
            #[expect(
                clippy::too_many_arguments,
                reason = "private 4-packet hot loader taking pre-extracted halo state"
            )]
            fn load_org_4<'a, 'c>(
                row_u32: u32,
                ordered_slots: &[u32],
                compact_dense: bool,
                population: &'a Population,
                by_demand: &Bins,
                granted: &[GrantPacket],
                halo_map: &[u32],
                comps_ready: &'c [[f64; CHANNELS]],
                geom: HaloGeom,
            ) -> Option<Org4Input<'a, 'c>> {
                let row_idx = row_u32 as usize;
                let &[at0, at1, at2, at3] = by_demand.bucket(row_idx) else {
                    return None;
                };
                let phys_slot = if compact_dense {
                    row_idx
                } else {
                    *ordered_slots.get(row_idx)? as usize
                };
                let (energy, genome) = population.chemistry_slot_read(phys_slot)?;
                let p0 = granted.get(at0 as usize)?;
                let p1 = granted.get(at1 as usize)?;
                let p2 = granted.get(at2 as usize)?;
                let p3 = granted.get(at3 as usize)?;
                let c0 = map_halo_comp(p0.cell, halo_map, comps_ready, geom)?;
                let c1 = map_halo_comp(p1.cell, halo_map, comps_ready, geom)?;
                let c2 = map_halo_comp(p2.cell, halo_map, comps_ready, geom)?;
                let c3 = map_halo_comp(p3.cell, halo_map, comps_ready, geom)?;
                let budget = EnergyBudget::new(energy).ok()?;
                Some(Org4Input {
                    aff: genome.traits().affinity(),
                    grants: [p0.granted, p1.granted, p2.granted, p3.granted],
                    comps: [c0, c1, c2, c3],
                    budget,
                })
            }

            let geom = HaloGeom {
                total_cells,
                x_mask,
                y_mask,
                x_shift,
                x0,
                y0,
                halo_w,
                halo_h,
                tile_distinct,
            };

            let (row_triples, row_rem) = tile.row_indices.as_chunks::<3>();
            let (out_triples, out_rem) = tile.out.as_chunks_mut::<3>();
            // Stage 4 triples (12 organisms) of `load_org_4` pointer-chases
            // before executing `settle_triple_4_refs_into` so Apple Silicon's
            // out-of-order window overlaps random `by_demand`/`granted`/`genomes`
            // cache misses across 12 organisms at once.
            let (row_quads, row_triple_rem) = row_triples.as_chunks::<4>();
            let (out_quads, out_triple_rem) = out_triples.as_chunks_mut::<4>();
            for (quad_rows, quad_outs) in row_quads.iter().zip(out_quads.iter_mut()) {
                let loaded: [Option<[Org4Input<'_, '_>; 3]>; 4] = std::array::from_fn(|q| {
                    let [ra, rb, rc] = quad_rows[q];
                    Some([
                        load_org_4(
                            ra,
                            ordered_slots,
                            compact_dense,
                            population,
                            by_demand,
                            granted,
                            halo_map,
                            comps_ready,
                            geom,
                        )?,
                        load_org_4(
                            rb,
                            ordered_slots,
                            compact_dense,
                            population,
                            by_demand,
                            granted,
                            halo_map,
                            comps_ready,
                            geom,
                        )?,
                        load_org_4(
                            rc,
                            ordered_slots,
                            compact_dense,
                            population,
                            by_demand,
                            granted,
                            halo_map,
                            comps_ready,
                            geom,
                        )?,
                    ])
                });
                for ((item, triple_rows), out_triple) in loaded
                    .iter()
                    .zip(quad_rows.iter())
                    .zip(quad_outs.iter_mut())
                {
                    if let Some(inputs) = item {
                        rules
                            .chemistry
                            .settle_triple_4_refs_into(inputs, out_triple)?;
                    } else {
                        for (&row_u32, out_slot) in triple_rows.iter().zip(out_triple.iter_mut()) {
                            let mut org = load_org(
                                row_u32,
                                ordered_slots,
                                population,
                                by_demand,
                                granted,
                                halo_map,
                                geom,
                            )?;
                            let settlement = rules.chemistry.settle_indexed_slice(
                                org.aff,
                                &org.pkts[..org.n],
                                comps_ready,
                                &mut org.budget,
                            )?;
                            *out_slot = (settlement, org.budget);
                        }
                    }
                }
            }
            for (&[row_a, row_b, row_c], out_triple) in
                row_triple_rem.iter().zip(out_triple_rem.iter_mut())
            {
                if let (Some(in_a), Some(in_b), Some(in_c)) = (
                    load_org_4(
                        row_a,
                        ordered_slots,
                        compact_dense,
                        population,
                        by_demand,
                        granted,
                        halo_map,
                        comps_ready,
                        geom,
                    ),
                    load_org_4(
                        row_b,
                        ordered_slots,
                        compact_dense,
                        population,
                        by_demand,
                        granted,
                        halo_map,
                        comps_ready,
                        geom,
                    ),
                    load_org_4(
                        row_c,
                        ordered_slots,
                        compact_dense,
                        population,
                        by_demand,
                        granted,
                        halo_map,
                        comps_ready,
                        geom,
                    ),
                ) {
                    rules
                        .chemistry
                        .settle_triple_4_refs_into(&[in_a, in_b, in_c], out_triple)?;
                } else {
                    for (&row_u32, out_slot) in
                        [row_a, row_b, row_c].iter().zip(out_triple.iter_mut())
                    {
                        let mut org = load_org(
                            row_u32,
                            ordered_slots,
                            population,
                            by_demand,
                            granted,
                            halo_map,
                            geom,
                        )?;
                        let settlement = rules.chemistry.settle_indexed_slice(
                            org.aff,
                            &org.pkts[..org.n],
                            comps_ready,
                            &mut org.budget,
                        )?;
                        *out_slot = (settlement, org.budget);
                    }
                }
            }
            if let (&[row_a, row_b], [out_a, out_b]) = (row_rem, &mut *out_rem)
                && let (Some(in_a), Some(in_b)) = (
                    load_org_4(
                        row_a,
                        ordered_slots,
                        compact_dense,
                        population,
                        by_demand,
                        granted,
                        halo_map,
                        comps_ready,
                        geom,
                    ),
                    load_org_4(
                        row_b,
                        ordered_slots,
                        compact_dense,
                        population,
                        by_demand,
                        granted,
                        halo_map,
                        comps_ready,
                        geom,
                    ),
                )
            {
                rules.chemistry.settle_pair_4_refs_into(
                    in_a.aff,
                    in_a.grants,
                    in_a.comps,
                    in_a.budget,
                    in_b.aff,
                    in_b.grants,
                    in_b.comps,
                    in_b.budget,
                    out_a,
                    out_b,
                )?;
            } else {
                for (&row_u32, out_slot) in row_rem.iter().zip(out_rem.iter_mut()) {
                    let mut org = load_org(
                        row_u32,
                        ordered_slots,
                        population,
                        by_demand,
                        granted,
                        halo_map,
                        geom,
                    )?;
                    let settlement = rules.chemistry.settle_indexed_slice(
                        org.aff,
                        &org.pkts[..org.n],
                        comps_ready,
                        &mut org.budget,
                    )?;
                    *out_slot = (settlement, org.budget);
                }
            }

            Ok(())
        },
    )
    .is_ok();

    if !ok {
        spatial_uptake.clear();
        return false;
    }
    true
}

/// Precompute Phase-6 chemistry settlements in 8×8 spatial macro-tile order
/// reusing Pass 1's `spatial_rows` and `spatial_tile_offsets`. Each tile's
/// deduplicated `compositions` working set is ~1 MiB (L2-resident) instead of
/// randomly striding across the full 67 MiB table in identity order.
///
/// Any error clears `spatial_uptake` so [`settle_all`] executes chemistry in
/// canonical ascending identity order and reports the exact first error.
#[expect(
    clippy::too_many_arguments,
    reason = "private Phase-6 spatial chemistry pre-pass taking the tick's grants, compositions, and spatial buffers"
)]
fn spatial_chemistry_prepass(
    rules: &Rules,
    population: &Population,
    grants: (&Bins, &[GrantPacket], &[[f64; CHANNELS]], &[u32]),
    count: usize,
    workers: usize,
    spatial_rows: &[u32],
    row_to_spatial: &[u32],
    spatial_tile_offsets: &[usize; SPATIAL_TILES + 1],
    spatial_uptake: &mut Vec<(UptakeSettlement, EnergyBudget)>,
) {
    let ordered_slots = population.ordered_slots();
    if workers <= 1
        || count == 0
        || row_to_spatial.len() != count
        || spatial_rows.len() != count
        || spatial_tile_offsets[SPATIAL_TILES] != count
        || ordered_slots.len() != count
        || spatial_uptake.capacity() < count
        || rules.v2.affinity_rotation_enabled()
        || rules.limits.affinity_norm() > rules.chemistry.affinity_norm_limit()
        || !rules.exchange.is_grid_cic()
    {
        spatial_uptake.clear();
        return;
    }
    let Ok(zero_budget) = EnergyBudget::new(0.0) else {
        spatial_uptake.clear();
        return;
    };
    let placeholder = (
        UptakeSettlement {
            absorbed: 0.0,
            gain: 0.0,
            toxicity: flife_core::ledger::Payment {
                requested: 0.0,
                paid: 0.0,
            },
        },
        zero_budget,
    );
    set_len_reuse(spatial_uptake, count, placeholder);

    let (by_demand, granted, compositions, packet_compositions) = grants;
    let max_sub_tile = count
        .div_ceil(workers.saturating_mul(4))
        .max(MINIMUM_ROWS_PER_LANE);
    struct ChemTile<'a> {
        row_indices: &'a [u32],
        out: &'a mut [(UptakeSettlement, EnergyBudget)],
    }
    let mut tiles: Vec<ChemTile<'_>> = Vec::with_capacity(SPATIAL_TILES);
    let mut rem_out = spatial_uptake.as_mut_slice();
    for t in 0..SPATIAL_TILES {
        let base = spatial_tile_offsets[t];
        let end = spatial_tile_offsets[t + 1];
        let tile_count = end.saturating_sub(base);
        if tile_count == 0 {
            continue;
        }
        let mut off = 0_usize;
        while off < tile_count {
            let sub_len = (tile_count - off).min(max_sub_tile);
            let (out_head, out_tail) = rem_out.split_at_mut(sub_len);
            rem_out = out_tail;
            tiles.push(ChemTile {
                row_indices: &spatial_rows[base + off..base + off + sub_len],
                out: out_head,
            });
            off += sub_len;
        }
    }
    let ok = flife_core::pool::try_parallel_tasks(
        workers,
        "phase 6 spatial chemistry",
        &mut tiles,
        |_, tile| {
            let mut stack_packets = [(0.0_f64, 0_u32); PACKETS_PER_ORGANISM];
            for (&row_u32, out_slot) in tile.row_indices.iter().zip(tile.out.iter_mut()) {
                let row_idx = row_u32 as usize;
                let phys_slot = ordered_slots[row_idx] as usize;
                let Some(energy) = population.energy_at_slot(phys_slot) else {
                    return Err(CoreError::StateConflict {
                        operation: "spatial chemistry prepass",
                        detail: format!("slot {phys_slot} missing energy"),
                    });
                };
                if population.id_at_slot(phys_slot).is_none() {
                    return Err(CoreError::StateConflict {
                        operation: "read genome",
                        detail: format!("slot {phys_slot} vacant"),
                    });
                }
                let (genome, _) = population.genome_and_arena_at_slot(phys_slot);
                let genome = genome.ok_or_else(|| CoreError::StateConflict {
                    operation: "read genome",
                    detail: format!("slot {phys_slot} has no genome"),
                })?;
                let bucket = by_demand.bucket(row_idx);
                if bucket.len() > PACKETS_PER_ORGANISM {
                    return Err(CoreError::StateConflict {
                        operation: "spatial chemistry prepass",
                        detail: "bucket exceeded grid-cic packet count".to_owned(),
                    });
                }
                let mut n = 0_usize;
                for &at in bucket {
                    let at = at as usize;
                    if let (Some(packet), Some(&comp_idx)) =
                        (granted.get(at), packet_compositions.get(at))
                    {
                        stack_packets[n] = (packet.granted, comp_idx);
                        n += 1;
                    }
                }
                let mut budget = EnergyBudget::new(energy)?;
                let settlement = rules.chemistry.settle_indexed_slice(
                    genome.traits().affinity(),
                    &stack_packets[..n],
                    compositions,
                    &mut budget,
                )?;
                *out_slot = (settlement, budget);
            }
            Ok(())
        },
    )
    .is_ok();
    if !ok {
        spatial_uptake.clear();
    }
}

/// Compute the canonical tile chunk length and active tile count for
/// `working_len` organisms across `tile_cap` pre-reserved `settle_tiles`.
#[inline]
fn settle_tile_layout(tile_cap: usize, working_len: usize) -> (usize, usize) {
    let tile_count = tile_cap
        .min(working_len.div_ceil(MINIMUM_ROWS_PER_LANE).max(1))
        .max(1);
    let sub_len = working_len.div_ceil(tile_count).max(1);
    let active_tiles = working_len.div_ceil(sub_len);
    (sub_len, active_tiles)
}

/// Pre-settle Phases 6–7 Stages 1–3 (chemistry recording, maintenance, motion,
/// displacement, and `LedgerLog` flows) directly into `working` and
/// `settle_tiles` during the off-CPU controller overlap window.
///
/// Eligible only when neither chemistry (`affinity_rotation`, `waste`) nor
/// motion (`v2.motor`) depends on Phase 4 controller outputs, `watched` is
/// `None`, and `settle_tiles` are already fitted (zero heap allocation). Every
/// tile settles its contiguous identity-ordered run with the exact same
/// arithmetic, rounding, vitality transitions, and `LedgerLog` order as
/// [`settle_stages`].
#[cold]
#[inline(never)]
fn err_pre_settle_slot(id: OrganismId) -> CoreError {
    CoreError::StateConflict {
        operation: "read genome",
        detail: format!("{id} slot mismatch or missing genome"),
    }
}

#[cold]
#[inline(never)]
fn err_pre_settle_decision_index(dec_idx: u32, decision_count: usize) -> CoreError {
    CoreError::StateConflict {
        operation: "gather decisions",
        detail: format!("decision index {dec_idx} out of bounds for {decision_count}"),
    }
}

/// Single-pass plain-V1 fused Working-gather + Stages 1–3 tile kernel: reads
/// `rows` sequentially, consumes 32-byte SLC-resident Pass-1 metadata
/// `[accel_x, accel_y, sensor_cost, controller_cost]` (`meta[s_idx]`) and
/// precomputed `(UptakeSettlement, EnergyBudget)` (`spatial_uptake[s_idx]`),
/// settles Stages 1–3 in registers, and writes each `Working` row exactly once
/// — eliminating the separate `gather_working_rows` pass (160 MB/tick `Working`
/// write+read traffic + barrier) and all 214 MB/tick random `population.genomes`
/// lookups.
/// Precomputed Phase-6 chemistry source consumed by
/// [`gather_and_pre_settle_stage123_fused`]: either CPU-settled
/// `(UptakeSettlement, EnergyBudget)` pairs or GPU-computed exact `a · z_k`
/// dot products settled inline on hardware F64 CPU cores (`tanh_4`).
#[derive(Clone, Copy)]
enum PrecomputedChemistry<'a> {
    Settled(&'a [PrecomputedUptake]),
    GpuDots {
        cells: &'a [u32],
        grants: &'a [[f64; 4]],
        dots_words: &'a [u32],
    },
}

impl PrecomputedChemistry<'_> {
    fn len(self) -> usize {
        match self {
            Self::Settled(s) => s.len(),
            Self::GpuDots { grants, .. } => grants.len(),
        }
    }
}

#[inline(always)]
fn unpack_chem_dots_4(words: &[u32; FUSED_CHEMISTRY_DOT_WORDS]) -> [f64; 4] {
    [
        f64::from_bits(u64::from(words[0]) | (u64::from(words[1]) << 32)),
        f64::from_bits(u64::from(words[2]) | (u64::from(words[3]) << 32)),
        f64::from_bits(u64::from(words[4]) | (u64::from(words[5]) << 32)),
        f64::from_bits(u64::from(words[6]) | (u64::from(words[7]) << 32)),
    ]
}

#[inline(always)]
#[expect(
    clippy::too_many_arguments,
    reason = "inline per-organism Stage 1-3 settlement helper shared by 4-way batched and scalar loops"
)]
fn settle_stage123_one(
    rules: &Rules,
    base_basal: f64,
    committed_org: &Organism,
    dec_idx: u32,
    uptake: UptakeSettlement,
    mut budget: EnergyBudget,
    [sensor_cost, controller_cost]: [f64; 2],
    [ax, ay]: [f64; 2],
    slot: &mut Working,
    flows: &mut LedgerLog,
) -> Result<(), CoreError> {
    let mut vitality = Vitality::new();
    let mut velocity = committed_org.velocity;
    let mut position = committed_org.position;

    if !vitality.check(BudgetStage::Chemistry, &budget)? {
        uptake.record(flows)?;
    } else {
        let maintenance = MaintenanceBill {
            basal: base_basal,
            sensor: sensor_cost,
            controller: controller_cost,
        }
        .settle(&mut budget)?;
        if !vitality.check(BudgetStage::Maintenance, &budget)? {
            uptake.record(flows)?;
            maintenance.record(flows)?;
        } else {
            let ratio = rules.response_gain(uptake.absorbed)?;
            let acceleration = rules.motion.acceleration_from_sum(ratio, [ax, ay])?;
            let proposed = rules.motion.propose(velocity, acceleration)?;
            let moved = rules.motion.settle(proposed, &mut budget)?;
            flows.record_stage123_flows(
                uptake.absorbed,
                uptake.gain,
                uptake.toxicity.paid,
                maintenance.paid.basal,
                maintenance.paid.sensor,
                maintenance.paid.controller,
                moved.cost.paid,
            )?;
            velocity = moved.velocity;
            position = rules.motion.displace(&rules.grid, position, velocity)?;
            let _ = vitality.check(BudgetStage::Motion, &budget)?;
        }
    }

    slot.committed = CommittedRow::from_organism(committed_org);
    slot.budget = budget;
    slot.vitality = vitality;
    slot.decision_index = dec_idx;
    slot.basal_multiplier = 1.0;
    slot.local_crowding = 0;
    slot.position = position;
    slot.velocity = velocity;
    slot.cooldown_deadline = committed_org.cooldown_deadline;
    slot.secretory_readiness = committed_org.secretory_readiness;
    slot.emission_cooldown_deadline = committed_org.emission_cooldown_deadline;
    slot.emitted = false;
    slot.has_intent = false;
    slot.emission_paid = 0.0;
    slot.lysed_residual = 0.0;
    Ok(())
}

/// Out-of-line hot tile runner for the fused Metal `GpuDots + accel_override`
/// path: stages all 5 random gathers (`cells`, `dots`, `grants`, `meta`,
/// `accels`) across 4 organisms upfront so DRAM misses overlap before running
/// NEON `tanh_4` and motion settlement (0-ULP bit-identical order).
#[inline(never)]
#[expect(
    clippy::too_many_arguments,
    reason = "out-of-line 4-way batched GPU-dots Stage 1-3 tile kernel keeping register allocation tight"
)]
fn gather_and_pre_settle_gpu_dots_accel_tile(
    rules: &Rules,
    spatial_slice: &[u32],
    decision_count: usize,
    cell_quads: &[[u32; FUSED_CHEMISTRY_CELL_WORDS]],
    dot_octs: &[[u32; FUSED_CHEMISTRY_DOT_WORDS]],
    grants: &[[f64; 4]],
    meta: &[[f64; 4]],
    accels: &[[f64; 2]],
    base_basal: f64,
    row_run: &[Organism],
    sub_run: &mut [Working],
    buf: &mut SettleTileBuf,
) -> Result<(), CoreError> {
    let (sp_quads, sp_rem) = spatial_slice.as_chunks::<4>();
    let (org_quads, org_rem) = row_run.as_chunks::<4>();
    let (sub_quads, sub_rem) = sub_run.as_chunks_mut::<4>();
    for ((&[d0, d1, d2, d3], org4), sub4) in sp_quads
        .iter()
        .zip(org_quads.iter())
        .zip(sub_quads.iter_mut())
    {
        let s0 = d0 as usize;
        let s1 = d1 as usize;
        let s2 = d2 as usize;
        let s3 = d3 as usize;
        if s0 >= decision_count
            || s1 >= decision_count
            || s2 >= decision_count
            || s3 >= decision_count
        {
            for dec_idx in [d0, d1, d2, d3] {
                if (dec_idx as usize) >= decision_count {
                    return Err(err_pre_settle_decision_index(dec_idx, decision_count));
                }
            }
        }
        let c4 = [
            cell_quads[s0],
            cell_quads[s1],
            cell_quads[s2],
            cell_quads[s3],
        ];
        let dots4 = [
            unpack_chem_dots_4(&dot_octs[s0]),
            unpack_chem_dots_4(&dot_octs[s1]),
            unpack_chem_dots_4(&dot_octs[s2]),
            unpack_chem_dots_4(&dot_octs[s3]),
        ];
        let g4 = [grants[s0], grants[s1], grants[s2], grants[s3]];
        let m4 = [meta[s0], meta[s1], meta[s2], meta[s3]];
        let a4 = [accels[s0], accels[s1], accels[s2], accels[s3]];
        let dec4 = [d0, d1, d2, d3];
        for k in 0..4 {
            let committed_org = &org4[k];
            let mut budget = EnergyBudget::new(committed_org.energy)?;
            let uptake = rules
                .chemistry
                .settle_from_dots_4(dots4[k], g4[k], c4[k], &mut budget)?;
            settle_stage123_one(
                rules,
                base_basal,
                committed_org,
                dec4[k],
                uptake,
                budget,
                [m4[k][2], m4[k][3]],
                a4[k],
                &mut sub4[k],
                &mut buf.flows,
            )?;
        }
    }
    for ((&dec_idx, committed_org), slot) in
        sp_rem.iter().zip(org_rem.iter()).zip(sub_rem.iter_mut())
    {
        let s_idx = dec_idx as usize;
        if s_idx >= decision_count {
            return Err(err_pre_settle_decision_index(dec_idx, decision_count));
        }
        let mut budget = EnergyBudget::new(committed_org.energy)?;
        let uptake = rules.chemistry.settle_from_dots_4(
            unpack_chem_dots_4(&dot_octs[s_idx]),
            grants[s_idx],
            cell_quads[s_idx],
            &mut budget,
        )?;
        let [_, _, sensor_cost, controller_cost] = meta[s_idx];
        settle_stage123_one(
            rules,
            base_basal,
            committed_org,
            dec_idx,
            uptake,
            budget,
            [sensor_cost, controller_cost],
            accels[s_idx],
            slot,
            &mut buf.flows,
        )?;
    }
    Ok(())
}

#[inline(never)]
#[expect(
    clippy::too_many_arguments,
    reason = "out-of-line leaf tile runner keeping IR compact for full callee inlining"
)]
fn gather_and_pre_settle_stage123_fused_tile(
    rules: &Rules,
    row_to_spatial: &[u32],
    chem_source: PrecomputedChemistry<'_>,
    meta: &[[f64; 4]],
    accel_override: Option<&[[f64; 2]]>,
    base_basal: f64,
    start: usize,
    row_run: &[Organism],
    sub_run: &mut [Working],
    buf: &mut SettleTileBuf,
) -> Result<(), CoreError> {
    let decision_count = row_to_spatial.len();
    let spatial_slice = &row_to_spatial[start..start + row_run.len()];
    match (chem_source, accel_override) {
        (
            PrecomputedChemistry::GpuDots {
                cells,
                grants,
                dots_words,
            },
            Some(accels),
        ) => {
            let cell_quads = cells.as_chunks::<FUSED_CHEMISTRY_CELL_WORDS>().0;
            let dot_octs = dots_words.as_chunks::<FUSED_CHEMISTRY_DOT_WORDS>().0;
            gather_and_pre_settle_gpu_dots_accel_tile(
                rules,
                spatial_slice,
                decision_count,
                cell_quads,
                dot_octs,
                grants,
                meta,
                accels,
                base_basal,
                row_run,
                sub_run,
                buf,
            )
        }
        (
            PrecomputedChemistry::GpuDots {
                cells,
                grants,
                dots_words,
            },
            None,
        ) => {
            let cell_quads = cells.as_chunks::<FUSED_CHEMISTRY_CELL_WORDS>().0;
            let dot_octs = dots_words.as_chunks::<FUSED_CHEMISTRY_DOT_WORDS>().0;
            for ((&dec_idx, committed_org), slot) in spatial_slice
                .iter()
                .zip(row_run.iter())
                .zip(sub_run.iter_mut())
            {
                let s_idx = dec_idx as usize;
                if s_idx >= decision_count {
                    return Err(err_pre_settle_decision_index(dec_idx, decision_count));
                }
                let mut budget = EnergyBudget::new(committed_org.energy)?;
                let uptake = rules.chemistry.settle_from_dots_4(
                    unpack_chem_dots_4(&dot_octs[s_idx]),
                    grants[s_idx],
                    cell_quads[s_idx],
                    &mut budget,
                )?;
                let [meta_ax, meta_ay, sensor_cost, controller_cost] = meta[s_idx];
                settle_stage123_one(
                    rules,
                    base_basal,
                    committed_org,
                    dec_idx,
                    uptake,
                    budget,
                    [sensor_cost, controller_cost],
                    [meta_ax, meta_ay],
                    slot,
                    &mut buf.flows,
                )?;
            }
            Ok(())
        }
        (PrecomputedChemistry::Settled(spatial_uptake), Some(accels)) => {
            for ((&dec_idx, committed_org), slot) in spatial_slice
                .iter()
                .zip(row_run.iter())
                .zip(sub_run.iter_mut())
            {
                let s_idx = dec_idx as usize;
                if s_idx >= decision_count {
                    return Err(err_pre_settle_decision_index(dec_idx, decision_count));
                }
                let (uptake, budget) = spatial_uptake[s_idx];
                let [_, _, sensor_cost, controller_cost] = meta[s_idx];
                settle_stage123_one(
                    rules,
                    base_basal,
                    committed_org,
                    dec_idx,
                    uptake,
                    budget,
                    [sensor_cost, controller_cost],
                    accels[s_idx],
                    slot,
                    &mut buf.flows,
                )?;
            }
            Ok(())
        }
        (PrecomputedChemistry::Settled(spatial_uptake), None) => {
            for ((&dec_idx, committed_org), slot) in spatial_slice
                .iter()
                .zip(row_run.iter())
                .zip(sub_run.iter_mut())
            {
                let s_idx = dec_idx as usize;
                if s_idx >= decision_count {
                    return Err(err_pre_settle_decision_index(dec_idx, decision_count));
                }
                let (uptake, budget) = spatial_uptake[s_idx];
                let [meta_ax, meta_ay, sensor_cost, controller_cost] = meta[s_idx];
                settle_stage123_one(
                    rules,
                    base_basal,
                    committed_org,
                    dec_idx,
                    uptake,
                    budget,
                    [sensor_cost, controller_cost],
                    [meta_ax, meta_ay],
                    slot,
                    &mut buf.flows,
                )?;
            }
            Ok(())
        }
    }
}

/// Fused Working-gather + Stages 1–3 overlap runner for plain-V1 all-due
/// worlds whose Pass 1 produced 32-byte `meta` entries in the unused tail of
/// `Scratch::compositions`.
fn gather_and_pre_settle_stage123_fused(
    rules: &Rules,
    rows: &[Organism],
    spatial_precomputed: (&[u32], PrecomputedChemistry<'_>),
    fused_meta: (&[[f64; 4]], Option<&[[f64; 2]]>),
    working: &mut Vec<Working>,
    settle_tiles: &mut [SettleTileBuf],
    workers: usize,
) -> Result<usize, CoreError> {
    let (row_to_spatial, chem_source) = spatial_precomputed;
    let (meta, accel_override) = fused_meta;
    if workers <= 1
        || rows.is_empty()
        || settle_tiles.is_empty()
        || row_to_spatial.len() != rows.len()
        || chem_source.len() != rows.len()
        || meta.len() != rows.len()
        || accel_override.is_some_and(|a| a.len() != rows.len())
        || rules.v2.feature_bitmask() != 0
        || rules.contact.is_some()
        || !matches!(rules.exchange, ExchangeKernel::GridCicV1)
        || u32::try_from(rows.len()).is_err()
    {
        return Err(CoreError::StateConflict {
            operation: "pre-settle stages 1-3",
            detail: "fused pre-settle preconditions not met".to_owned(),
        });
    }
    if let PrecomputedChemistry::GpuDots {
        cells,
        grants,
        dots_words,
    } = chem_source
        && (cells.len() != grants.len().saturating_mul(FUSED_CHEMISTRY_CELL_WORDS)
            || dots_words.len() != grants.len().saturating_mul(FUSED_CHEMISTRY_DOT_WORDS))
    {
        return Err(CoreError::StateConflict {
            operation: "pre-settle stages 1-3",
            detail: "gpu chemistry dots buffer length mismatch".to_owned(),
        });
    }
    let (sub_len, active_tiles) = settle_tile_layout(settle_tiles.len(), rows.len());
    if active_tiles == 0 || active_tiles > settle_tiles.len() {
        return Err(CoreError::StateConflict {
            operation: "pre-settle stages 1-3",
            detail: "pre-settle tile count exceeds pre-reserved tiles".to_owned(),
        });
    }
    for tile in &mut settle_tiles[..active_tiles] {
        if tile.rows < sub_len || tile.trail_emissions.is_some() || tile.byproducts.is_some() {
            return Err(CoreError::StateConflict {
                operation: "pre-settle stages 1-3",
                detail: "settle tile buffer requires resize".to_owned(),
            });
        }
        tile.clear();
    }
    let placeholder = Working {
        committed: CommittedRow::from_organism(&rows[0]),
        budget: EnergyBudget::new(0.0)?,
        vitality: Vitality::new(),
        decision_index: 0,
        basal_multiplier: 1.0,
        local_crowding: 0,
        position: [0.0, 0.0],
        velocity: [0.0, 0.0],
        cooldown_deadline: Tick::new(0),
        secretory_readiness: 0.0,
        emission_cooldown_deadline: Tick::new(0),
        emitted: false,
        has_intent: false,
        emission_paid: 0.0,
        lysed_residual: 0.0,
    };
    set_len_reuse(working, rows.len(), placeholder);
    let base_basal = rules.step.seconds_per_tick() * rules.costs.coefficients().0;
    let mut tasks: Vec<(usize, &[Organism], &mut [Working], &mut SettleTileBuf)> = rows
        .chunks(sub_len)
        .zip(working.chunks_mut(sub_len))
        .zip(settle_tiles[..active_tiles].iter_mut())
        .enumerate()
        .map(|(idx, ((row_run, sub_run), buf))| (idx * sub_len, row_run, sub_run, buf))
        .collect();
    let res = flife_core::pool::try_parallel_tasks(
        workers,
        "pre-settle stages 1-3",
        &mut tasks,
        |_, (start, row_run, sub_run, buf)| {
            gather_and_pre_settle_stage123_fused_tile(
                rules,
                row_to_spatial,
                chem_source,
                meta,
                accel_override,
                base_basal,
                *start,
                row_run,
                sub_run,
                buf,
            )
        },
    );
    res?;
    Ok(active_tiles)
}

/// Out-of-line L1D-hot Stage 4–5 + Phase-8 split/tiny leaf runner operating on
/// a small chunk of `Working` rows (`<= 64` organisms, ~15 KiB) written just
/// beforehand by [`gather_and_pre_settle_gpu_dots_accel_tile`]. Keeping Stage
/// 4–5 separate from Stage 1–3's 4-way gather arrays preserves tight ARM64/x86
/// register allocation and avoids copying 144-byte `flat_rows` entries by value.
#[inline(never)]
#[expect(
    clippy::too_many_arguments,
    reason = "compact L1D-hot Stage 4-5 + split leaf avoiding register spills with Stage 1-3"
)]
fn settle_stage45_and_split_chunk(
    rules: &Rules,
    action_layout: &flife_neural::ActionLayout,
    from: Tick,
    dt: f64,
    min_attempt_energy: f64,
    safe_repro_bounds: bool,
    tiny_threshold: f64,
    chunk_start: usize,
    flat_rows: &[[f32; ACTION_WIDTH]],
    sub_chunk: &mut [Working],
    buf: &mut SettleTileBuf,
    intents: &mut Vec<(usize, BirthIntent)>,
    tiny_indices: &mut Vec<usize>,
    dies: &mut Vec<(usize, BudgetStage)>,
) -> Result<(u64, usize, usize), CoreError> {
    let mut emission_buf = Emission {
        direction: [0.0; CHANNELS],
        spend_fraction: 0.0,
    };
    let mut live_no_tiny = 0_u64;
    let mut chunk_emitted = 0_usize;
    let mut chunk_survivors = 0_usize;

    for (offset, slot) in sub_chunk.iter_mut().enumerate() {
        let s_idx = slot.decision_index as usize;
        let raw_arr = flat_rows
            .get(s_idx)
            .ok_or_else(|| CoreError::StateConflict {
                operation: "settle stages 1-5 fused",
                detail: format!("flat output index {s_idx} out of bounds"),
            })?;
        HeldOutput::check_v1_outputs_finite(raw_arr)?;
        let row_idx = chunk_start + offset;
        if slot.vitality.is_alive() {
            if safe_repro_bounds
                && (from < slot.cooldown_deadline || slot.budget.remaining() < min_attempt_energy)
            {
                if decode_v1_emission_only_f32_finite_into(
                    raw_arr,
                    dt,
                    &rules.decoding,
                    &mut emission_buf,
                )? {
                    let mut em_budget = slot.budget;
                    let emission = rules.emission.emit_v1_grid_cic(
                        &rules.grid,
                        slot.committed.id,
                        slot.position,
                        &emission_buf,
                        &mut em_budget,
                        &mut buf.emissions,
                    )?;
                    if emission.emitted() {
                        slot.budget = em_budget;
                        slot.emission_paid = emission.cost.paid;
                        slot.emitted = true;
                        let _ = slot.vitality.check(BudgetStage::Emission, &slot.budget)?;
                    }
                }
            } else {
                finish_pre_settled_stage45_fused_with_repro(
                    rules,
                    action_layout,
                    from,
                    min_attempt_energy,
                    raw_arr,
                    slot,
                    row_idx,
                    &mut buf.emissions,
                    intents,
                )?;
            }
        }
        chunk_emitted += usize::from(slot.emitted);
        if slot.has_intent {
            live_no_tiny += 1;
        } else if slot.vitality.is_alive() {
            slot.vitality.check(BudgetStage::Split, &slot.budget)?;
            let remaining = slot.budget.remaining();
            if !slot.budget.is_exhausted() && remaining < tiny_threshold {
                tiny_indices.push(row_idx);
            } else {
                slot.vitality
                    .check(BudgetStage::TinyReservoir, &slot.budget)?;
                match slot.vitality.fate()? {
                    Fate::Survives => {
                        live_no_tiny += 1;
                        chunk_survivors += 1;
                    }
                    Fate::Dies(stage) => dies.push((row_idx, stage)),
                }
            }
        } else {
            match slot.vitality.fate()? {
                Fate::Survives => chunk_survivors += 1,
                Fate::Dies(stage) => dies.push((row_idx, stage)),
            }
        }
    }
    Ok((live_no_tiny, chunk_emitted, chunk_survivors))
}

/// Fused tile runner processing each tile in L1D-resident 64-organism mini-stripes
/// (~15 KiB of `Working`): Stage 1–3 via [`gather_and_pre_settle_gpu_dots_accel_tile`]
/// followed immediately on the same L1-hot slice by [`settle_stage45_and_split_chunk`].
#[expect(
    clippy::too_many_arguments,
    reason = "L1D-striped Stage 1-3 + Stage 4-5 + split tile coordinator"
)]
fn gather_and_settle_gpu_dots_stage1to5_split_tile(
    rules: &Rules,
    action_layout: &flife_neural::ActionLayout,
    from: Tick,
    dt: f64,
    base_basal: f64,
    min_attempt_energy: f64,
    safe_repro_bounds: bool,
    tiny_threshold: f64,
    start: usize,
    spatial_slice: &[u32],
    decision_count: usize,
    cell_quads: &[[u32; FUSED_CHEMISTRY_CELL_WORDS]],
    dot_octs: &[[u32; FUSED_CHEMISTRY_DOT_WORDS]],
    grants: &[[f64; 4]],
    meta: &[[f64; 4]],
    accels: &[[f64; 2]],
    flat_rows: &[[f32; ACTION_WIDTH]],
    row_run: &[Organism],
    sub_run: &mut [Working],
    buf: &mut SettleTileBuf,
    intents: &mut Vec<(usize, BirthIntent)>,
    tiny_indices: &mut Vec<usize>,
    dies: &mut Vec<(usize, BudgetStage)>,
) -> Result<(u64, usize, usize), CoreError> {
    const L1_STRIPE: usize = 64;
    let mut live_no_tiny = 0_u64;
    let mut tile_emitted = 0_usize;
    let mut tile_survivors = 0_usize;
    let mut off = 0_usize;
    while off < row_run.len() {
        let end = (off + L1_STRIPE).min(row_run.len());
        gather_and_pre_settle_gpu_dots_accel_tile(
            rules,
            &spatial_slice[off..end],
            decision_count,
            cell_quads,
            dot_octs,
            grants,
            meta,
            accels,
            base_basal,
            &row_run[off..end],
            &mut sub_run[off..end],
            buf,
        )?;
        let (l, e, s) = settle_stage45_and_split_chunk(
            rules,
            action_layout,
            from,
            dt,
            min_attempt_energy,
            safe_repro_bounds,
            tiny_threshold,
            start + off,
            flat_rows,
            &mut sub_run[off..end],
            buf,
            intents,
            tiny_indices,
            dies,
        )?;
        live_no_tiny += l;
        tile_emitted += e;
        tile_survivors += s;
        off = end;
    }
    Ok((live_no_tiny, tile_emitted, tile_survivors))
}

struct FusedSettledStages {
    active_tiles: usize,
    intents: Vec<(usize, BirthIntent)>,
    fates: PrecomputedSplitFates,
}

/// Fused plain-V1 GPU-dots single-pass Working-gather + Stages 1–5 + Phase-8
/// split/tiny pre-check.
#[expect(
    clippy::too_many_arguments,
    clippy::too_many_lines,
    reason = "single-pass fused Stage 1-5 + split orchestration preserving lowest-identity error precedence"
)]
fn gather_and_settle_stage1to5_split_gpu_dots_fused(
    rules: &Rules,
    from: Tick,
    rows: &[Organism],
    row_to_spatial: &[u32],
    chem_cells: &[u32],
    chem_grants: &[[f64; 4]],
    chem_dots_words: &[u32],
    meta: &[[f64; 4]],
    accels: &[[f64; 2]],
    flat_values: &[f32],
    working: &mut Vec<Working>,
    settle_tiles: &mut [SettleTileBuf],
    workers: usize,
) -> Result<FusedSettledStages, CoreError> {
    let n = rows.len();
    if workers <= 1
        || n < 1_024
        || settle_tiles.is_empty()
        || row_to_spatial.len() != n
        || chem_grants.len() != n
        || chem_cells.len() != n.saturating_mul(FUSED_CHEMISTRY_CELL_WORDS)
        || chem_dots_words.len() != n.saturating_mul(FUSED_CHEMISTRY_DOT_WORDS)
        || meta.len() != n
        || accels.len() != n
        || flat_values.len() != n.saturating_mul(ACTION_WIDTH)
        || rules.v2.feature_bitmask() != 0
        || rules.contact.is_some()
        || rules.variant.decides_from_zero()
        || !matches!(rules.exchange, ExchangeKernel::GridCicV1)
        || u32::try_from(n).is_err()
    {
        return Err(CoreError::StateConflict {
            operation: "settle stages 1-5 fused",
            detail: "fused stage 1-5 preconditions not met".to_owned(),
        });
    }
    let (sub_len, active_tiles) = settle_tile_layout(settle_tiles.len(), n);
    if active_tiles == 0 || active_tiles > settle_tiles.len() {
        return Err(CoreError::StateConflict {
            operation: "settle stages 1-5 fused",
            detail: "tile count exceeds pre-reserved tiles".to_owned(),
        });
    }
    for tile in &mut settle_tiles[..active_tiles] {
        if tile.rows < sub_len || tile.trail_emissions.is_some() || tile.byproducts.is_some() {
            return Err(CoreError::StateConflict {
                operation: "settle stages 1-5 fused",
                detail: "settle tile buffer requires resize".to_owned(),
            });
        }
        tile.clear();
    }
    let placeholder = Working {
        committed: CommittedRow::from_organism(&rows[0]),
        budget: EnergyBudget::new(0.0)?,
        vitality: Vitality::new(),
        decision_index: 0,
        basal_multiplier: 1.0,
        local_crowding: 0,
        position: [0.0, 0.0],
        velocity: [0.0, 0.0],
        cooldown_deadline: Tick::new(0),
        secretory_readiness: 0.0,
        emission_cooldown_deadline: Tick::new(0),
        emitted: false,
        has_intent: false,
        emission_paid: 0.0,
        lysed_residual: 0.0,
    };
    set_len_reuse(working, n, placeholder);

    let dt = rules.step.seconds_per_tick();
    let base_basal = dt * rules.costs.coefficients().0;
    let min_attempt_energy = rules.reproduction.rules().minimum_attempt_energy;
    let safe_repro_bounds = rules.decoding.can_omit_reproduction_for_dt(dt);
    let tiny_threshold = rules.tiny.threshold();
    let action_layout = rules.v2.actions();
    let cell_quads = chem_cells.as_chunks::<FUSED_CHEMISTRY_CELL_WORDS>().0;
    let dot_octs = chem_dots_words.as_chunks::<FUSED_CHEMISTRY_DOT_WORDS>().0;
    let flat_rows = flat_values.as_chunks::<ACTION_WIDTH>().0;

    struct FusedTileTask<'a> {
        start: usize,
        row_run: &'a [Organism],
        sub_run: &'a mut [Working],
        buf: &'a mut SettleTileBuf,
        intents: Vec<(usize, BirthIntent)>,
        tiny_indices: Vec<usize>,
        dies: Vec<(usize, BudgetStage)>,
        live_no_tiny: u64,
        emitted: usize,
        survivors: usize,
    }
    let mut tasks: Vec<FusedTileTask<'_>> = rows
        .chunks(sub_len)
        .zip(working.chunks_mut(sub_len))
        .zip(settle_tiles[..active_tiles].iter_mut())
        .enumerate()
        .map(|(idx, ((row_run, sub_run), buf))| FusedTileTask {
            start: idx * sub_len,
            row_run,
            sub_run,
            buf,
            intents: Vec::new(),
            tiny_indices: Vec::new(),
            dies: Vec::new(),
            live_no_tiny: 0,
            emitted: 0,
            survivors: 0,
        })
        .collect();

    let res = flife_core::pool::try_parallel_tasks(
        workers,
        "settle stages 1-5 fused",
        &mut tasks,
        |_, task| {
            let spatial_slice = &row_to_spatial[task.start..task.start + task.row_run.len()];
            let (live_no_tiny, tile_emitted, tile_survivors) =
                gather_and_settle_gpu_dots_stage1to5_split_tile(
                    rules,
                    &action_layout,
                    from,
                    dt,
                    base_basal,
                    min_attempt_energy,
                    safe_repro_bounds,
                    tiny_threshold,
                    task.start,
                    spatial_slice,
                    n,
                    cell_quads,
                    dot_octs,
                    chem_grants,
                    meta,
                    accels,
                    flat_rows,
                    task.row_run,
                    task.sub_run,
                    task.buf,
                    &mut task.intents,
                    &mut task.tiny_indices,
                    &mut task.dies,
                )?;
            task.live_no_tiny = live_no_tiny;
            task.emitted = tile_emitted;
            task.survivors = tile_survivors;
            Ok(())
        },
    );
    if let Err(err) = res {
        // Preserve exact Pass-2-before-Stage-4 canonical lowest-identity error
        // precedence if any raw output was nonfinite.
        for &dec_idx in row_to_spatial {
            if let Some(raw_arr) = flat_rows.get(dec_idx as usize) {
                HeldOutput::check_v1_outputs_finite(raw_arr)?;
            }
        }
        return Err(err);
    }

    let total_intents: usize = tasks.iter().map(|t| t.intents.len()).sum();
    let mut intents = Vec::new();
    reserve_for(&mut intents, total_intents, "birth intents")?;
    let mut tiny_indices = Vec::new();
    let mut die_list = Vec::new();
    let mut tile_specs = Vec::with_capacity(tasks.len());
    let mut live_no_tiny = 0_u64;
    let mut emitted = 0_usize;
    let mut total_survivors = 0_usize;
    for task in tasks {
        intents.extend(task.intents);
        live_no_tiny += task.live_no_tiny;
        emitted += task.emitted;
        total_survivors += task.survivors;
        tile_specs.push((task.start, task.row_run.len(), task.survivors));
        tiny_indices.extend(task.tiny_indices);
        die_list.extend(task.dies);
    }
    Ok(FusedSettledStages {
        active_tiles,
        intents,
        fates: PrecomputedSplitFates {
            tile_len: sub_len,
            tile_specs,
            live_no_tiny,
            emitted,
            total_survivors,
            tiny_indices,
            die_list,
        },
    })
}

/// Legacy Stage 1–3 tile kernel reading full `Decision::gradients` when
/// pre-accumulated metadata was not fused in Pass 1 (for example on
/// multi-rate cadence or V2 worlds).
#[cold]
#[inline(never)]
#[expect(
    clippy::too_many_arguments,
    reason = "out-of-line leaf tile runner keeping IR compact for full callee inlining"
)]
fn pre_settle_stage123_decisions_tile(
    rules: &Rules,
    population: &Population,
    ordered_slots: &[u32],
    row_to_spatial: &[u32],
    spatial_uptake: &[PrecomputedUptake],
    decisions: &[Decision],
    trusted_motion: bool,
    step_seconds: f64,
    base_basal: f64,
    start: usize,
    sub_run: &mut [Working],
    buf: &mut SettleTileBuf,
) -> Result<(), CoreError> {
    for (offset, organism) in sub_run.iter_mut().enumerate() {
        let row_idx = start + offset;
        let phys_slot = ordered_slots[row_idx] as usize;
        let Some((slot_id, genome)) = population.id_and_genome_at_slot(phys_slot) else {
            return Err(err_pre_settle_slot(organism.committed.id));
        };
        if slot_id != organism.committed.id {
            return Err(err_pre_settle_slot(organism.committed.id));
        }
        let traits = genome.traits();
        let parameters = parameter_count(&rules.catalog, genome)?;
        let decision = organism.decision(decisions);
        let (uptake, mut budget) = spatial_uptake[row_to_spatial[row_idx] as usize];
        let mut vitality = organism.vitality;

        if !vitality.check(BudgetStage::Chemistry, &budget)? {
            uptake.record(&mut buf.flows)?;
            organism.budget = budget;
            organism.vitality = vitality;
            continue;
        }

        let maintenance = rules
            .costs
            .bill_with_seconds_and_basal_multiplier(
                step_seconds,
                base_basal,
                traits.sensing_scale(),
                parameters,
                decision.evaluated,
                organism.basal_multiplier,
            )?
            .settle(&mut budget)?;
        if !vitality.check(BudgetStage::Maintenance, &budget)? {
            uptake.record(&mut buf.flows)?;
            maintenance.record(&mut buf.flows)?;
            organism.budget = budget;
            organism.vitality = vitality;
            continue;
        }

        let ratio = rules.response_gain(uptake.absorbed)?;
        let acceleration = if trusted_motion {
            rules
                .motion
                .acceleration_slice(ratio, traits.motion_response(), &decision.gradients)?
        } else {
            let response = MotionResponse::new(*traits.motion_response(), &rules.motion)?;
            rules
                .motion
                .acceleration(ratio, &response, &decision.gradients)?
        };
        let proposed = rules.motion.propose(organism.velocity, acceleration)?;
        let moved = rules.motion.settle(proposed, &mut budget)?;
        buf.flows.record_stage123_flows(
            uptake.absorbed,
            uptake.gain,
            uptake.toxicity.paid,
            maintenance.paid.basal,
            maintenance.paid.sensor,
            maintenance.paid.controller,
            moved.cost.paid,
        )?;
        let velocity = moved.velocity;
        let position = rules
            .motion
            .displace(&rules.grid, organism.position, velocity)?;
        let _ = vitality.check(BudgetStage::Motion, &budget)?;
        organism.budget = budget;
        organism.vitality = vitality;
        organism.velocity = velocity;
        organism.position = position;
    }
    Ok(())
}

fn pre_settle_stage123(
    rules: &Rules,
    population: &Population,
    spatial_precomputed: (&[u32], &[PrecomputedUptake]),
    decisions: &[Decision],
    working: &mut [Working],
    settle_tiles: &mut [SettleTileBuf],
    workers: usize,
) -> Result<usize, CoreError> {
    let (row_to_spatial, spatial_uptake) = spatial_precomputed;
    let ordered_slots = population.ordered_slots();
    if workers <= 1
        || working.is_empty()
        || settle_tiles.is_empty()
        || ordered_slots.len() != working.len()
        || row_to_spatial.len() != working.len()
        || spatial_uptake.len() != working.len()
        || !matches!(rules.exchange, ExchangeKernel::GridCicV1)
    {
        return Err(CoreError::StateConflict {
            operation: "pre-settle stages 1-3",
            detail: "pre-settle preconditions not met".to_owned(),
        });
    }
    let has_trail = rules.v2.dual_carrier().is_some();
    let has_byproducts = rules.v2.waste().is_some();
    let (sub_len, active_tiles) = settle_tile_layout(settle_tiles.len(), working.len());
    if active_tiles == 0 || active_tiles > settle_tiles.len() {
        return Err(CoreError::StateConflict {
            operation: "pre-settle stages 1-3",
            detail: "pre-settle tile count exceeds pre-reserved tiles".to_owned(),
        });
    }
    for tile in &mut settle_tiles[..active_tiles] {
        if tile.rows < sub_len
            || tile.trail_emissions.is_some() != has_trail
            || tile.byproducts.is_some() != has_byproducts
        {
            return Err(CoreError::StateConflict {
                operation: "pre-settle stages 1-3",
                detail: "settle tile buffer requires resize".to_owned(),
            });
        }
        tile.clear();
    }
    let trusted_motion = rules.limits.motion_response_norm() <= rules.motion.response_norm_limit();
    let step_seconds = rules.step.seconds_per_tick();
    let base_basal = step_seconds * rules.costs.coefficients().0;
    let mut tasks: Vec<(usize, &mut [Working], &mut SettleTileBuf)> = working
        .chunks_mut(sub_len)
        .zip(settle_tiles[..active_tiles].iter_mut())
        .enumerate()
        .map(|(idx, (sub_run, buf))| (idx * sub_len, sub_run, buf))
        .collect();
    flife_core::pool::try_parallel_tasks(
        workers,
        "pre-settle stages 1-3",
        &mut tasks,
        |_, (start, sub_run, buf)| {
            pre_settle_stage123_decisions_tile(
                rules,
                population,
                ordered_slots,
                row_to_spatial,
                spatial_uptake,
                decisions,
                trusted_motion,
                step_seconds,
                base_basal,
                *start,
                sub_run,
                buf,
            )
        },
    )?;
    Ok(active_tiles)
}

/// Cold out-of-line V2 / non-`GridCicV1` emission stage for
/// [`finish_pre_settled_stage45`], keeping the baseline V1 loop body compact
/// so `emit_v1_grid_cic` + `ExchangeStencil::at` inline cleanly in registers.
#[cold]
#[inline(never)]
fn finish_pre_settled_v2_emission(
    rules: &Rules,
    organism: &mut Working,
    decision: &Decision,
    from: Tick,
    emissions: &mut Deposits,
    trail_emissions: Option<&mut Deposits>,
    exchange: &mut ExchangeScratch,
) -> Result<bool, CoreError> {
    let mut footprint = CachedFootprint::new();
    let position = organism.position;
    let velocity = organism.velocity;
    let mut budget = organism.budget;
    let (emission, next_readiness, next_cooldown_deadline) = reference_emission(
        rules,
        organism,
        decision,
        position,
        velocity,
        from,
        &mut budget,
        emissions,
        trail_emissions,
        exchange,
        &mut footprint,
    )?;
    organism.budget = budget;
    organism.emission_paid = emission.cost.paid;
    organism.emitted = emission.emitted();
    organism.secretory_readiness = next_readiness;
    organism.emission_cooldown_deadline = next_cooldown_deadline;
    organism
        .vitality
        .check(BudgetStage::Emission, &organism.budget)
}

/// Cold out-of-line reproduction attempt evaluation for
/// [`finish_pre_settled_stage45`] (reached only when an organism is off
/// cooldown and meets `minimum_attempt_energy` or has an out-of-range decoded
/// parameter).
#[cold]
#[inline(never)]
#[expect(
    clippy::too_many_arguments,
    reason = "cold out-of-line reproduction proposal path for finish_pre_settled_stage45"
)]
fn finish_pre_settled_try_reproduce(
    rules: &Rules,
    organism: &mut Working,
    decision: &Decision,
    from: Tick,
    attempt_probability: f64,
    child_fraction: f64,
    row_idx: usize,
    intents: &mut Vec<(usize, BirthIntent)>,
) -> Result<(), CoreError> {
    if rules
        .reproduction
        .attempts(&rules.rng, organism.committed.id, from, attempt_probability)?
    {
        let parent = ParentState {
            id: organism.committed.id,
            lineage: organism.committed.lineage,
            generation: organism.committed.generation,
            position: organism.position,
            cooldown_deadline: organism.cooldown_deadline,
        };
        let proposal =
            rules
                .reproduction
                .attempted(&parent, from, child_fraction, &organism.budget)?;
        if let ReproductionProposal::Intent(intent) = proposal {
            let finalized =
                finalize_birth_intent(rules, organism, decision, None, organism.velocity, intent)?;
            organism.has_intent = true;
            intents.push((row_idx, finalized));
        }
    }
    Ok(())
}

/// One work-stealing Phase 6–7 settle tile task with step-scoped birth intents.
struct SettleTileTask<'a> {
    start: usize,
    run: &'a mut [Working],
    buf: &'a mut SettleTileBuf,
    intents: Vec<(usize, BirthIntent)>,
    toxicity_lysed: Vec<(usize, f64)>,
}

/// Cold out-of-line baseline-V1 reproduction attempt evaluation for
/// [`finish_pre_settled_stage45_fused`] (when `rules.v2.feature_bitmask() == 0`,
/// `finalize_birth_intent` is a no-op so no [`Decision`] lookup is required).
#[cold]
#[inline(never)]
fn finish_pre_settled_try_reproduce_v1(
    rules: &Rules,
    organism: &mut Working,
    from: Tick,
    attempt_probability: f64,
    child_fraction: f64,
    row_idx: usize,
    intents: &mut Vec<(usize, BirthIntent)>,
) -> Result<(), CoreError> {
    if rules
        .reproduction
        .attempts(&rules.rng, organism.committed.id, from, attempt_probability)?
    {
        let parent = ParentState {
            id: organism.committed.id,
            lineage: organism.committed.lineage,
            generation: organism.committed.generation,
            position: organism.position,
            cooldown_deadline: organism.cooldown_deadline,
        };
        let proposal =
            rules
                .reproduction
                .attempted(&parent, from, child_fraction, &organism.budget)?;
        if let ReproductionProposal::Intent(intent) = proposal {
            organism.has_intent = true;
            intents.push((row_idx, intent));
        }
    }
    Ok(())
}

/// Cold out-of-line reproduction-eligible decode + Stages 4–5 path for
/// [`finish_pre_settled_stage45_fused`], keeping `DecodedActions` and full
/// `sigmoid_4` / `expm1_neg_2` reproduction decoding out of the hot loop when
/// an organism is off cooldown and meets `minimum_attempt_energy`.
#[cold]
#[inline(never)]
#[expect(
    clippy::too_many_arguments,
    reason = "cold out-of-line full decode + emit + reproduction proposal for fused Stage 4-5"
)]
fn finish_pre_settled_stage45_fused_with_repro(
    rules: &Rules,
    action_layout: &flife_neural::ActionLayout,
    from: Tick,
    min_attempt_energy: f64,
    decode_src: &[f32; ACTION_WIDTH],
    organism: &mut Working,
    row_idx: usize,
    emissions: &mut Deposits,
    intents: &mut Vec<(usize, BirthIntent)>,
) -> Result<(), CoreError> {
    let mut actions = DecodedActions::default();
    decode_with_layout_f32_finite_into(
        decode_src,
        rules.step,
        &rules.decoding,
        action_layout,
        &mut actions,
    )?;
    if let Some(em) = actions.emission.as_ref() {
        let mut budget = organism.budget;
        let emission = rules.emission.emit_v1_grid_cic(
            &rules.grid,
            organism.committed.id,
            organism.position,
            em,
            &mut budget,
            emissions,
        )?;
        if emission.emitted() {
            organism.budget = budget;
            organism.emission_paid = emission.cost.paid;
            organism.emitted = true;
            if !organism
                .vitality
                .check(BudgetStage::Emission, &organism.budget)?
            {
                return Ok(());
            }
        }
    }
    let attempt_probability = actions.attempt_probability;
    if from >= organism.cooldown_deadline {
        let child_fraction = actions.child_fraction;
        let skip_attempt = organism.budget.remaining() < min_attempt_energy
            && (0.0..=1.0).contains(&attempt_probability)
            && child_fraction > 0.0
            && child_fraction < 1.0;
        if !skip_attempt {
            finish_pre_settled_try_reproduce_v1(
                rules,
                organism,
                from,
                attempt_probability,
                child_fraction,
                row_idx,
                intents,
            )?;
        }
    }
    Ok(())
}

/// Fused plain-V1 Phase-4 decode + Phase-7 Stages 4–5 on `working` and
/// `settle_tiles[..pre_settled_tiles]`: reads each organism's 36-element `f32`
/// raw controller outputs directly from SLC-resident `flat_values` (indexed by
/// `organism.decision_index`), decodes only emission directly into an
/// L1D-local [`Emission`] when reproduction is guaranteed skipped (cooldown or
/// below `minimum_attempt_energy`, zero DRAM round-trip through 486 MB
/// `Scratch::decisions`), and settles emission + reproduction in canonical
/// identity-ordered tiles.
#[expect(
    clippy::too_many_lines,
    reason = "fused V1 decode + Stage 4-5 settle with canonical lowest-identity finiteness error precedence"
)]
fn finish_pre_settled_stage45_fused(
    rules: &Rules,
    from: Tick,
    flat_values: &[f32],
    working: &mut [Working],
    lanes: &mut [DecisionLane],
    settle_tiles: &mut [SettleTileBuf],
    pre_settled_tiles: usize,
) -> Result<(usize, Vec<(usize, BirthIntent)>), CoreError> {
    for lane in lanes.iter_mut() {
        lane.flows.clear();
        lane.emissions.clear();
        if let Some(trail) = lane.trail_emissions.as_mut() {
            trail.clear();
        }
        if let Some(byproducts) = lane.byproducts.as_mut() {
            byproducts.clear();
        }
        lane.transactions = None;
    }
    let (sub_len, active_tiles) = settle_tile_layout(settle_tiles.len(), working.len());
    if active_tiles != pre_settled_tiles || active_tiles > settle_tiles.len() {
        return Err(CoreError::StateConflict {
            operation: "settle stages 4-5 fused",
            detail: format!(
                "pre-settled tile count {pre_settled_tiles} disagrees with layout {active_tiles}"
            ),
        });
    }
    for tile in &mut settle_tiles[..active_tiles] {
        tile.emissions.clear();
        if let Some(trail) = tile.trail_emissions.as_mut() {
            trail.clear();
        }
        if let Some(byproducts) = tile.byproducts.as_mut() {
            byproducts.clear();
        }
        tile.transactions = None;
    }
    let worker_budget = lanes.len();
    let dt = rules.step.seconds_per_tick();
    let min_attempt_energy = rules.reproduction.rules().minimum_attempt_energy;
    let safe_repro_bounds = rules.decoding.can_omit_reproduction_for_dt(dt);
    let decides_from_zero = rules.variant.decides_from_zero();
    let action_layout = rules.v2.actions();
    let mut tasks: Vec<SettleTileTask<'_>> = working
        .chunks_mut(sub_len)
        .zip(settle_tiles[..active_tiles].iter_mut())
        .enumerate()
        .map(|(idx, (run, buf))| SettleTileTask {
            start: idx * sub_len,
            run,
            buf,
            intents: Vec::new(),
            toxicity_lysed: Vec::new(),
        })
        .collect();
    let res = flife_core::pool::try_parallel_tasks(
        worker_budget,
        "settle stages 4-5 fused",
        &mut tasks,
        |_, task| {
            const ZERO_OUTPUTS: [f32; ACTION_WIDTH] = [0.0; ACTION_WIDTH];
            let mut emission_buf = Emission {
                direction: [0.0; CHANNELS],
                spend_fraction: 0.0,
            };
            for (offset, organism) in task.run.iter_mut().enumerate() {
                let s_idx = organism.decision_index as usize;
                let raw_start = s_idx * ACTION_WIDTH;
                let raw_arr = flat_values
                    .get(raw_start..raw_start + ACTION_WIDTH)
                    .and_then(|s| s.first_chunk::<ACTION_WIDTH>())
                    .ok_or_else(|| CoreError::StateConflict {
                        operation: "settle stages 4-5 fused",
                        detail: format!("flat output index {s_idx} out of bounds"),
                    })?;
                HeldOutput::check_v1_outputs_finite(raw_arr)?;
                if !organism.vitality.is_alive() {
                    continue;
                }
                let decode_src: &[f32; ACTION_WIDTH] = if decides_from_zero {
                    &ZERO_OUTPUTS
                } else {
                    raw_arr
                };
                if safe_repro_bounds
                    && (from < organism.cooldown_deadline
                        || organism.budget.remaining() < min_attempt_energy)
                {
                    if decode_v1_emission_only_f32_finite_into(
                        decode_src,
                        dt,
                        &rules.decoding,
                        &mut emission_buf,
                    )? {
                        let mut budget = organism.budget;
                        let emission = rules.emission.emit_v1_grid_cic(
                            &rules.grid,
                            organism.committed.id,
                            organism.position,
                            &emission_buf,
                            &mut budget,
                            &mut task.buf.emissions,
                        )?;
                        if emission.emitted() {
                            organism.budget = budget;
                            organism.emission_paid = emission.cost.paid;
                            organism.emitted = true;
                            let _ = organism
                                .vitality
                                .check(BudgetStage::Emission, &organism.budget)?;
                        }
                    }
                } else {
                    finish_pre_settled_stage45_fused_with_repro(
                        rules,
                        &action_layout,
                        from,
                        min_attempt_energy,
                        decode_src,
                        organism,
                        task.start + offset,
                        &mut task.buf.emissions,
                        &mut task.intents,
                    )?;
                }
            }
            Ok(())
        },
    );
    if let Err(err) = res {
        // Preserve exact Pass-2-before-Stage-4 canonical lowest-identity error
        // precedence if any raw output was nonfinite (unreachable on valid GPU
        // batches where `valid[i] == 1` guarantees finiteness).
        for task in &tasks {
            for organism in task.run.iter() {
                let s_idx = organism.decision_index as usize;
                if let Some(raw_arr) = flat_values
                    .get(s_idx * ACTION_WIDTH..(s_idx + 1) * ACTION_WIDTH)
                    .and_then(|s| s.first_chunk::<ACTION_WIDTH>())
                {
                    HeldOutput::check_v1_outputs_finite(raw_arr)?;
                }
            }
        }
        return Err(err);
    }
    let total_intents: usize = tasks.iter().map(|t| t.intents.len()).sum();
    let mut intents = Vec::new();
    reserve_for(&mut intents, total_intents, "birth intents")?;
    for task in tasks {
        intents.extend(task.intents);
    }
    Ok((active_tiles, intents))
}

/// Complete Phases 6–7 Stages 4–5 (emission and reproduction proposal) on
/// `working` and `settle_tiles[..pre_settled_tiles]` whose Stages 1–3 already
/// finished inside [`pre_settle_stage123`] during the off-CPU GPU overlap.
/// Returns `(active_tiles, intents)` with `intents` in ascending identity order.
fn finish_pre_settled_stage45(
    rules: &Rules,
    from: Tick,
    decisions: &[Decision],
    working: &mut [Working],
    lanes: &mut [DecisionLane],
    settle_tiles: &mut [SettleTileBuf],
    pre_settled_tiles: usize,
) -> Result<(usize, Vec<(usize, BirthIntent)>), CoreError> {
    for lane in lanes.iter_mut() {
        lane.flows.clear();
        lane.emissions.clear();
        if let Some(trail) = lane.trail_emissions.as_mut() {
            trail.clear();
        }
        if let Some(byproducts) = lane.byproducts.as_mut() {
            byproducts.clear();
        }
        lane.transactions = None;
    }
    let (sub_len, active_tiles) = settle_tile_layout(settle_tiles.len(), working.len());
    if active_tiles != pre_settled_tiles || active_tiles > settle_tiles.len() {
        return Err(CoreError::StateConflict {
            operation: "settle stages 4-5",
            detail: format!(
                "pre-settled tile count {pre_settled_tiles} disagrees with layout {active_tiles}"
            ),
        });
    }
    for tile in &mut settle_tiles[..active_tiles] {
        tile.emissions.clear();
        if let Some(trail) = tile.trail_emissions.as_mut() {
            trail.clear();
        }
        if let Some(byproducts) = tile.byproducts.as_mut() {
            byproducts.clear();
        }
        tile.transactions = None;
    }
    let worker_budget = lanes.len();
    let v1_plain_grid_cic = rules.v2.dual_carrier().is_none()
        && !rules.v2.emission().any_enabled()
        && matches!(rules.exchange, ExchangeKernel::GridCicV1);
    let min_attempt_energy = rules.reproduction.rules().minimum_attempt_energy;
    let mut tasks: Vec<SettleTileTask<'_>> = working
        .chunks_mut(sub_len)
        .zip(settle_tiles[..active_tiles].iter_mut())
        .enumerate()
        .map(|(idx, (run, buf))| SettleTileTask {
            start: idx * sub_len,
            run,
            buf,
            intents: Vec::new(),
            toxicity_lysed: Vec::new(),
        })
        .collect();
    flife_core::pool::try_parallel_tasks_with_lanes(
        worker_budget,
        "settle stages 4-5",
        lanes,
        &mut tasks,
        |_, task, lane| {
            let exchange = &mut lane.exchange;
            for (offset, organism) in task.run.iter_mut().enumerate() {
                if !organism.vitality.is_alive() {
                    continue;
                }
                let decision = organism.decision(decisions);
                if v1_plain_grid_cic {
                    if let Some(em) = decision.actions.emission.as_ref() {
                        let mut budget = organism.budget;
                        let emission = rules.emission.emit_v1_grid_cic(
                            &rules.grid,
                            organism.committed.id,
                            organism.position,
                            em,
                            &mut budget,
                            &mut task.buf.emissions,
                        )?;
                        if emission.emitted() {
                            organism.budget = budget;
                            organism.emission_paid = emission.cost.paid;
                            organism.emitted = true;
                            if !organism
                                .vitality
                                .check(BudgetStage::Emission, &organism.budget)?
                            {
                                continue;
                            }
                        }
                    }
                } else if !finish_pre_settled_v2_emission(
                    rules,
                    organism,
                    decision,
                    from,
                    &mut task.buf.emissions,
                    task.buf.trail_emissions.as_mut(),
                    exchange,
                )? {
                    continue;
                }
                let attempt_probability =
                    rules.effective_attempt_probability(organism, decision)?;
                if from >= organism.cooldown_deadline {
                    // `finish_pre_settled_stage45` runs only with `watched.is_none()`,
                    // so `NoAttempt` and `Unviable(BelowAttemptEnergy)` have identical
                    // state transitions; skip the 10-round Philox draw when remaining
                    // energy is strictly below `minimum_attempt_energy` and both
                    // decoded reproduction parameters are valid.
                    let child_fraction = decision.actions.child_fraction;
                    let skip_attempt = organism.budget.remaining() < min_attempt_energy
                        && (0.0..=1.0).contains(&attempt_probability)
                        && child_fraction > 0.0
                        && child_fraction < 1.0;
                    if !skip_attempt {
                        finish_pre_settled_try_reproduce(
                            rules,
                            organism,
                            decision,
                            from,
                            attempt_probability,
                            child_fraction,
                            task.start + offset,
                            &mut task.intents,
                        )?;
                    }
                }
            }
            Ok(())
        },
    )?;
    let total_intents: usize = tasks.iter().map(|t| t.intents.len()).sum();
    let mut intents = Vec::new();
    reserve_for(&mut intents, total_intents, "birth intents")?;
    for task in tasks {
        intents.extend(task.intents);
    }
    Ok((active_tiles, intents))
}

/// Phases 6 and 7 for every working organism, on the lanes (or pre-reserved
/// `settle_tiles` for large multi-worker `grid-cic-v1` worlds): each unit
/// settles a contiguous identity-ordered run and keeps, in identity order, its
/// ledger flows, staged emissions, and watched organism's transactions.
/// Returns the number of populated `settle_tiles` (`0` when results live in
/// `lanes`). The error returned is the first in identity order, as a single
/// thread would report it.
type IndexedBirthIntents = Vec<(usize, BirthIntent)>;
type IndexedToxicityLysed = Vec<(usize, f64)>;

#[expect(
    clippy::too_many_arguments,
    reason = "private phase-6/7 runner receiving the tick's working state and reusable tile buffers"
)]
fn settle_all(
    rules: &Rules,
    population: &Population,
    grants: (&Bins, &[GrantPacket], &[[f64; CHANNELS]], &[u32]),
    spatial_precomputed: (&[u32], &[(UptakeSettlement, EnergyBudget)]),
    from: Tick,
    watched: Option<OrganismId>,
    decisions: &[Decision],
    trail_gradients: &[[f64; 2]],
    working: &mut [Working],
    lanes: &mut [DecisionLane],
    settle_tiles: &mut Vec<SettleTileBuf>,
) -> Result<(usize, IndexedBirthIntents, IndexedToxicityLysed), CoreError> {
    let (by_demand, granted, compositions, packet_compositions) = grants;
    let (row_to_spatial, spatial_uptake) = spatial_precomputed;
    let use_precomputed = !spatial_uptake.is_empty()
        && spatial_uptake.len() == working.len()
        && row_to_spatial.len() == working.len();
    for lane in lanes.iter_mut() {
        lane.flows.clear();
        lane.emissions.clear();
        if let Some(trail) = lane.trail_emissions.as_mut() {
            trail.clear();
        }
        if let Some(byproducts) = lane.byproducts.as_mut() {
            byproducts.clear();
        }
        lane.transactions = None;
    }
    let worker_budget = lanes.len();
    if worker_budget > 1
        && !working.is_empty()
        && !settle_tiles.is_empty()
        && matches!(rules.exchange, ExchangeKernel::GridCicV1)
    {
        let has_trail = rules.v2.dual_carrier().is_some();
        let has_byproducts = rules.v2.waste().is_some();
        let (sub_len, active_tiles) = settle_tile_layout(settle_tiles.len(), working.len());
        if settle_tiles.len() < active_tiles {
            settle_tiles
                .try_reserve_exact(active_tiles - settle_tiles.len())
                .map_err(|_| CoreError::AllocationFailed {
                    buffer: "settle tiles",
                    bytes: bytes_for::<SettleTileBuf>(active_tiles),
                })?;
            while settle_tiles.len() < active_tiles {
                settle_tiles.push(SettleTileBuf::default());
            }
        }
        for tile in &mut settle_tiles[..active_tiles] {
            if tile.rows < sub_len
                || tile.trail_emissions.is_some() != has_trail
                || tile.byproducts.is_some() != has_byproducts
            {
                tile.fit(sub_len, has_trail, has_byproducts)?;
            } else {
                tile.clear();
            }
        }
        let mut tasks: Vec<SettleTileTask<'_>> = working
            .chunks_mut(sub_len)
            .zip(settle_tiles[..active_tiles].iter_mut())
            .enumerate()
            .map(|(idx, (run, buf))| SettleTileTask {
                start: idx * sub_len,
                run,
                buf,
                intents: Vec::new(),
                toxicity_lysed: Vec::new(),
            })
            .collect();
        flife_core::pool::try_parallel_tasks_with_lanes(
            worker_budget,
            "settle",
            lanes,
            &mut tasks,
            |_, task, lane| {
                let DecisionLane {
                    exchange, packets, ..
                } = lane;
                let mut live = task
                    .run
                    .first()
                    .map(|first| population.ascending_from(first.committed.id));
                let mut stack_packets = [(0.0_f64, 0_u32); PACKETS_PER_ORGANISM];
                for (offset, organism) in task.run.iter_mut().enumerate() {
                    let row_idx = task.start + offset;
                    let precomputed_uptake: Option<PrecomputedUptake> =
                        use_precomputed.then(|| spatial_uptake[row_to_spatial[row_idx] as usize]);
                    let packet_slice: &[(f64, u32)] = if precomputed_uptake.is_some() {
                        &[]
                    } else {
                        let bucket = by_demand.bucket(row_idx);
                        if bucket.len() <= PACKETS_PER_ORGANISM {
                            let mut n = 0_usize;
                            for &at in bucket {
                                let at = at as usize;
                                if let (Some(packet), Some(&comp_idx)) =
                                    (granted.get(at), packet_compositions.get(at))
                                {
                                    stack_packets[n] = (packet.granted, comp_idx);
                                    n += 1;
                                }
                            }
                            &stack_packets[..n]
                        } else {
                            packets.clear();
                            for &at in bucket {
                                let at = at as usize;
                                if let (Some(packet), Some(&comp_idx)) =
                                    (granted.get(at), packet_compositions.get(at))
                                {
                                    packets.push((packet.granted, comp_idx));
                                }
                            }
                            packets.as_slice()
                        }
                    };
                    let genome = live
                        .as_mut()
                        .and_then(|walk| walk.next(organism.committed.id).0)
                        .ok_or_else(|| CoreError::StateConflict {
                            operation: "read genome",
                            detail: format!("{} has no genome", organism.committed.id),
                        })?;
                    let decision = organism.decision(decisions);
                    let trail_gradient = trail_gradients
                        .get(organism.decision_index as usize)
                        .copied()
                        .unwrap_or([0.0, 0.0]);
                    let traits = genome.traits();
                    let mut stages = Reference {
                        traits,
                        decision,
                        trail_gradient,
                        parameters: parameter_count(&rules.catalog, genome)?,
                        packets: packet_slice,
                        compositions,
                        precomputed_uptake,
                    };
                    let record = (watched == Some(organism.committed.id))
                        .then_some(&mut task.buf.transactions);
                    let (settled, intent) = settle_stages(
                        rules,
                        organism,
                        decision,
                        traits,
                        &mut stages,
                        from,
                        &mut task.buf.flows,
                        &mut task.buf.emissions,
                        task.buf.trail_emissions.as_mut(),
                        task.buf.byproducts.as_mut(),
                        exchange,
                        record,
                    )?;
                    if settled.toxicity_lysed > 0.0 {
                        task.toxicity_lysed.push((row_idx, settled.toxicity_lysed));
                    }
                    settled.apply(organism);
                    if let Some(intent) = intent {
                        task.intents.push((row_idx, intent));
                    }
                }
                Ok(())
            },
        )?;
        let total_intents: usize = tasks.iter().map(|t| t.intents.len()).sum();
        let total_tox: usize = tasks.iter().map(|t| t.toxicity_lysed.len()).sum();
        let mut intents = Vec::new();
        reserve_for(&mut intents, total_intents, "birth intents")?;
        let mut toxicity_lysed = Vec::new();
        reserve_for(&mut toxicity_lysed, total_tox, "toxicity lysis")?;
        for task in tasks {
            intents.extend(task.intents);
            toxicity_lysed.extend(task.toxicity_lysed);
        }
        return Ok((active_tiles, intents, toxicity_lysed));
    }
    let lane_intents = in_runs_mut(working, lanes, "settle", &|start, run, lane| {
        let DecisionLane {
            exchange,
            packets,
            flows,
            emissions,
            trail_emissions,
            byproducts,
            transactions,
            ..
        } = lane;
        let mut live = run
            .first()
            .map(|first| population.ascending_from(first.committed.id));
        let mut stack_packets = [(0.0_f64, 0_u32); PACKETS_PER_ORGANISM];
        let mut local_intents = Vec::new();
        let mut local_toxicity_lysed = Vec::new();
        for (offset, organism) in run.iter_mut().enumerate() {
            let row_idx = start + offset;
            let precomputed_uptake: Option<PrecomputedUptake> =
                use_precomputed.then(|| spatial_uptake[row_to_spatial[row_idx] as usize]);
            let packet_slice: &[(f64, u32)] = if precomputed_uptake.is_some() {
                &[]
            } else {
                let bucket = by_demand.bucket(row_idx);
                if bucket.len() <= PACKETS_PER_ORGANISM {
                    let mut n = 0_usize;
                    for &at in bucket {
                        let at = at as usize;
                        if let (Some(packet), Some(&comp_idx)) =
                            (granted.get(at), packet_compositions.get(at))
                        {
                            stack_packets[n] = (packet.granted, comp_idx);
                            n += 1;
                        }
                    }
                    &stack_packets[..n]
                } else {
                    packets.clear();
                    for &at in bucket {
                        let at = at as usize;
                        if let (Some(packet), Some(&comp_idx)) =
                            (granted.get(at), packet_compositions.get(at))
                        {
                            packets.push((packet.granted, comp_idx));
                        }
                    }
                    packets.as_slice()
                }
            };
            let genome = live
                .as_mut()
                .and_then(|walk| walk.next(organism.committed.id).0)
                .ok_or_else(|| CoreError::StateConflict {
                    operation: "read genome",
                    detail: format!("{} has no genome", organism.committed.id),
                })?;
            let decision = organism.decision(decisions);
            let trail_gradient = trail_gradients
                .get(organism.decision_index as usize)
                .copied()
                .unwrap_or([0.0, 0.0]);
            let traits = genome.traits();
            let mut stages = Reference {
                traits,
                decision,
                trail_gradient,
                parameters: parameter_count(&rules.catalog, genome)?,
                packets: packet_slice,
                compositions,
                precomputed_uptake,
            };
            let record = (watched == Some(organism.committed.id)).then_some(&mut *transactions);
            let (settled, intent) = settle_stages(
                rules,
                organism,
                decision,
                traits,
                &mut stages,
                from,
                flows,
                emissions,
                trail_emissions.as_mut(),
                byproducts.as_mut(),
                exchange,
                record,
            )?;
            if settled.toxicity_lysed > 0.0 {
                local_toxicity_lysed.push((row_idx, settled.toxicity_lysed));
            }
            settled.apply(organism);
            if let Some(intent) = intent {
                local_intents.push((row_idx, intent));
            }
        }
        Ok((local_intents, local_toxicity_lysed))
    })?;
    let total_intents: usize = lane_intents.iter().map(|(intents, _)| intents.len()).sum();
    let total_tox: usize = lane_intents.iter().map(|(_, tox)| tox.len()).sum();
    let mut intents = Vec::new();
    reserve_for(&mut intents, total_intents, "birth intents")?;
    let mut toxicity_lysed = Vec::new();
    reserve_for(&mut toxicity_lysed, total_tox, "toxicity lysis")?;
    for (local_intents, local_tox) in lane_intents {
        intents.extend(local_intents);
        toxicity_lysed.extend(local_tox);
    }
    Ok((0, intents, toxicity_lysed))
}

/// The fewest unique debited cells a lane takes in [`compositions_into`].
const MINIMUM_CELLS_PER_LANE: usize = 256;

/// Phase 6's deduplicated cell compositions: computes one `[f64; CHANNELS]`
/// composition per unique debited cell into `out` and maps every packet `at`
/// in `granted` to its index in `packet_indices[at]` (`4 B` per packet vs
/// `256 B` broadcast), on at most `lanes` threads. A composition depends only
/// on the observed field and the cell, so tile splitting changes no bit.
#[expect(
    clippy::too_many_lines,
    reason = "deduplicated plane-major cell composition builder with dynamic work-stealing tiles and fallback"
)]
fn compositions_into(
    observed: &FieldState,
    granted: &[GrantPacket],
    grants_bins: &Bins,
    lanes: usize,
    out: &mut Vec<[f64; CHANNELS]>,
    packet_indices: &mut Vec<u32>,
) -> Result<(), CoreError> {
    if granted.is_empty() {
        out.clear();
        packet_indices.clear();
        return Ok(());
    }
    if packet_indices.len() < granted.len() {
        reserve_for(
            packet_indices,
            granted.len() - packet_indices.len(),
            "packet composition indices",
        )?;
        packet_indices.resize(granted.len(), 0);
    }
    let pkt_idx_slice =
        packet_indices
            .get_mut(..granted.len())
            .ok_or_else(|| CoreError::StateConflict {
                operation: "compose packets",
                detail: format!("no room for {} packet composition indices", granted.len()),
            })?;
    let energy_plane = observed.energy();
    let total_cells = energy_plane.len();
    let all_data = observed.as_slice();
    let planes = observed.planes() as usize;
    let active_channels = observed.carrier0_moments_count();
    let planar_ok = all_data.len() == planes.saturating_mul(total_cells);
    let occupied = grants_bins.occupied_buckets();
    let offsets = grants_bins.offsets();

    if planar_ok && grants_bins.order().len() == granted.len() && !occupied.is_empty() {
        let distinct = occupied.len();
        if out.len() < distinct {
            reserve_for(out, distinct - out.len(), "packet compositions")?;
            out.resize(distinct, [0.0; CHANNELS]);
        }
        let comp_slice = out
            .get_mut(..distinct)
            .ok_or_else(|| CoreError::StateConflict {
                operation: "compose packets",
                detail: format!("no room for {distinct} compositions"),
            })?;
        let run_cells = |occ_base: usize,
                         occ_chunk: &[u32],
                         comp_chunk: &mut [[f64; CHANNELS]],
                         pkt_base: usize,
                         pkt_chunk: &mut [u32]|
         -> Result<(), CoreError> {
            // Batch up to 32 distinct nonempty cells and read moment planes
            // plane-by-plane so 512² (1 MiB plane stride) avoids 33-way L1D
            // cache-set conflict misses while writing each cell once.
            const COMP_BATCH: usize = 32;
            let mut cells = [0_usize; COMP_BATCH];
            let mut energies = [0.0_f64; COMP_BATCH];
            let mut slots = [0_usize; COMP_BATCH];
            let mut raw = [0.0_f32; COMP_BATCH];
            let mut quotients = [0.0_f64; COMP_BATCH];
            let mut i = 0_usize;
            let n = occ_chunk.len();
            while i < n {
                let batch_start = i;
                let mut count = 0_usize;
                while i < n && count < COMP_BATCH {
                    let cell = occ_chunk[i] as usize;
                    let &e_raw =
                        energy_plane
                            .get(cell)
                            .ok_or_else(|| CoreError::LayoutMismatch {
                                buffer: "field",
                                detail: format!("cell {cell} is not in this field"),
                            })?;
                    let first = offsets[cell] as usize;
                    let end = offsets[cell + 1] as usize;
                    let comp_id = u32::try_from(occ_base + i).map_err(|_| CoreError::Overflow {
                        quantity: "packet compositions",
                    })?;
                    let pkt_chunk_len = pkt_chunk.len();
                    let range_slice = first
                        .checked_sub(pkt_base)
                        .zip(end.checked_sub(pkt_base))
                        .and_then(|(rel_first, rel_end)| pkt_chunk.get_mut(rel_first..rel_end))
                        .ok_or_else(|| CoreError::StateConflict {
                            operation: "compose packets",
                            detail: format!(
                                "cell {cell} bin range {first}..{end} outside tile slice {pkt_base}..{}",
                                pkt_base + pkt_chunk_len
                            ),
                        })?;
                    range_slice.fill(comp_id);
                    let e = f64::from(e_raw);
                    if e > 0.0 {
                        cells[count] = cell;
                        energies[count] = e;
                        slots[count] = i;
                        if active_channels < CHANNELS {
                            comp_chunk[i][active_channels..].fill(0.0);
                        }
                        count += 1;
                    } else {
                        comp_chunk[i] = [0.0; CHANNELS];
                    }
                    i += 1;
                }
                if count > 0 {
                    let contiguous = i - batch_start == count;
                    for (channel, plane) in all_data[total_cells..]
                        .chunks_exact(total_cells)
                        .enumerate()
                        .take(active_channels)
                    {
                        // Separate power-of-two gather (`raw`) from division
                        // (`quotients`) so LLVM emits bounds-check-free NEON
                        // `fdiv.2d` across the full batch.
                        let plane_len = plane.len();
                        if plane_len.is_power_of_two() {
                            let mask = plane_len - 1;
                            for (dst, &cell) in raw[..count].iter_mut().zip(&cells[..count]) {
                                *dst = plane[cell & mask];
                            }
                        } else {
                            for (dst, &cell) in raw[..count].iter_mut().zip(&cells[..count]) {
                                *dst = plane[cell];
                            }
                        }
                        if count == COMP_BATCH {
                            for ((dst, &m), &energy) in
                                quotients.iter_mut().zip(&raw).zip(&energies)
                            {
                                *dst = f64::from(m) / energy;
                            }
                        } else {
                            for ((dst, &m), &energy) in quotients[..count]
                                .iter_mut()
                                .zip(&raw[..count])
                                .zip(&energies[..count])
                            {
                                *dst = f64::from(m) / energy;
                            }
                        }
                        if contiguous {
                            for (comp, &q) in comp_chunk[batch_start..batch_start + count]
                                .iter_mut()
                                .zip(&quotients[..count])
                            {
                                comp[channel] = q;
                            }
                        } else {
                            for (&slot, &q) in slots[..count].iter().zip(&quotients[..count]) {
                                comp_chunk[slot][channel] = q;
                            }
                        }
                    }
                }
            }
            Ok(())
        };

        let base_used = lanes.min(distinct.div_ceil(MINIMUM_CELLS_PER_LANE)).max(1);
        if base_used == 1 {
            let pkt_base = offsets[occupied[0] as usize] as usize;
            return run_cells(0, occupied, comp_slice, pkt_base, pkt_idx_slice);
        }
        let tile_count = lanes
            .saturating_mul(4)
            .min(64)
            .min(distinct.div_ceil(MINIMUM_CELLS_PER_LANE))
            .max(base_used);
        let tile_len = distinct.div_ceil(tile_count);
        struct CompTile<'a> {
            occ_base: usize,
            occ: &'a [u32],
            comps: &'a mut [[f64; CHANNELS]],
            pkt_base: usize,
            pkt_idx: &'a mut [u32],
        }
        let mut tiles = Vec::with_capacity(tile_count);
        let mut rem_comp = comp_slice;
        let mut rem_pkt = pkt_idx_slice;
        let mut pkt_cursor = 0_usize;
        for (t_idx, occ_chunk) in occupied.chunks(tile_len).enumerate() {
            let (comp_head, comp_tail) = rem_comp.split_at_mut(occ_chunk.len());
            rem_comp = comp_tail;
            let last_cell = *occ_chunk.last().unwrap_or(&0) as usize;
            let pkt_end = offsets[last_cell + 1] as usize;
            let pkt_len = pkt_end.saturating_sub(pkt_cursor);
            let (pkt_head, pkt_tail) = rem_pkt.split_at_mut(pkt_len);
            rem_pkt = pkt_tail;
            tiles.push(CompTile {
                occ_base: t_idx * tile_len,
                occ: occ_chunk,
                comps: comp_head,
                pkt_base: pkt_cursor,
                pkt_idx: pkt_head,
            });
            pkt_cursor = pkt_end;
        }
        return flife_core::pool::try_parallel_tasks(
            lanes,
            "compose packets",
            &mut tiles,
            |_, tile| {
                run_cells(
                    tile.occ_base,
                    tile.occ,
                    tile.comps,
                    tile.pkt_base,
                    tile.pkt_idx,
                )
            },
        );
    }

    // Fallback when field is non-planar or `grants_bins` does not match `granted`.
    out.clear();
    let mut previous_cell: Option<usize> = None;
    let mut current_idx = 0_u32;
    for (packet, idx_slot) in granted.iter().zip(pkt_idx_slice.iter_mut()) {
        if previous_cell != Some(packet.cell) {
            let value = composition(observed, packet.cell)?;
            current_idx = u32::try_from(out.len()).map_err(|_| CoreError::Overflow {
                quantity: "packet compositions",
            })?;
            reserve_for(out, 1, "packet compositions")?;
            out.push(value);
            previous_cell = Some(packet.cell);
        }
        *idx_slot = current_idx;
    }
    Ok(())
}

fn reserve_for<T>(
    vector: &mut Vec<T>,
    count: usize,
    buffer: &'static str,
) -> Result<(), CoreError> {
    vector
        .try_reserve(count)
        .map_err(|_| CoreError::AllocationFailed {
            buffer,
            bytes: u64::try_from(count.saturating_mul(size_of::<T>())).unwrap_or(u64::MAX),
        })
}

/// Scientific work completed, independent of which backend served it.
#[derive(Clone, Copy, Default)]
struct EvaluationWork {
    organisms: usize,
    parameters: u64,
}

impl EvaluationWork {
    fn record(&mut self, evaluated: bool, genome: &Genome) {
        if evaluated {
            self.organisms += 1;
            self.parameters += genome.parameters().len() as u64;
        }
    }

    fn merge(mut self, other: Self) -> Self {
        self.organisms += other.organisms;
        self.parameters += other.parameters;
        self
    }
}

/// Phases 3 and 4 for every row on the reference, each lane's decisions
/// following its run (see [`in_runs`]). An organism's decision reads only
/// committed state, so the split cannot change any result.
#[expect(
    clippy::too_many_arguments,
    reason = "phases 3 and 4 reference runner inputs including post-Phase-1 crowding"
)]
fn decide_all(
    rules: &Rules,
    population: &Population,
    view: &PyramidView<'_>,
    sampled: Option<Sampled<'_>>,
    rows: &[Organism],
    crowding_counts: &[u32],
    ticks: [Tick; 2],
    decisions: &mut Vec<Decision>,
    trail_gradients: &mut Vec<[f64; 2]>,
    lanes: &mut [DecisionLane],
) -> Result<EvaluationWork, CoreError> {
    let dual_carrier = rules.v2.dual_carrier().is_some();
    let capture_trail = rules.v2.needs_trail_gradient();
    if rows.is_empty() {
        decisions.clear();
        trail_gradients.clear();
        return Ok(EvaluationWork::default());
    }
    reserve_for(
        decisions,
        rows.len().saturating_sub(decisions.len()),
        "decisions",
    )?;
    set_len_reuse(decisions, rows.len(), Decision::empty());
    if capture_trail {
        reserve_for(
            trail_gradients,
            rows.len().saturating_sub(trail_gradients.len()),
            "trail gradients",
        )?;
        set_len_reuse(trail_gradients, rows.len(), [0.0, 0.0]);
    } else {
        trail_gradients.clear();
    }
    let worker_budget = lanes.len().max(1);
    let max_tiles = rows.len().div_ceil(MINIMUM_ROWS_PER_LANE).max(1);
    let tile_count = if worker_budget <= 1 || max_tiles <= 1 {
        1
    } else {
        worker_budget
            .saturating_mul(4)
            .min(64)
            .min(max_tiles)
            .max(worker_budget.min(max_tiles))
    };
    let tile_len = rows.len().div_ceil(tile_count);
    struct DecideTile<'a> {
        start: usize,
        run: &'a [Organism],
        dec_out: &'a mut [Decision],
        trail_out: &'a mut [[f64; 2]],
        evaluated: EvaluationWork,
    }
    let mut rem_trail = trail_gradients.as_mut_slice();
    let mut tiles: Vec<DecideTile<'_>> = Vec::with_capacity(tile_count);
    for (idx, (run, dec_out)) in rows
        .chunks(tile_len)
        .zip(decisions.chunks_mut(tile_len))
        .enumerate()
    {
        let trail_out = if rem_trail.is_empty() {
            &mut [][..]
        } else {
            let (my_trail, next_trail) = rem_trail.split_at_mut(run.len());
            rem_trail = next_trail;
            my_trail
        };
        tiles.push(DecideTile {
            start: idx * tile_len,
            run,
            dec_out,
            trail_out,
            evaluated: EvaluationWork::default(),
        });
    }
    flife_core::pool::try_parallel_tasks_with_lanes(
        worker_budget,
        "decide",
        lanes,
        &mut tiles,
        |_, tile, lane| {
            let start = tile.start;
            let run = tile.run;
            let dec_out = &mut *tile.dec_out;
            let trail_out = &mut *tile.trail_out;
            let mut local_eval = EvaluationWork::default();
            let DecisionLane { controller, .. } = lane;
            let mut live = run.first().map(|first| population.ascending_from(first.id));
            if dual_carrier {
                if let Some(Sampled::Dual(samples)) = sampled {
                    for (index, (organism, slot)) in run.iter().zip(dec_out.iter_mut()).enumerate()
                    {
                        let genome = live
                            .as_mut()
                            .and_then(|walk| walk.next(organism.id).0)
                            .ok_or_else(|| CoreError::StateConflict {
                                operation: "read genome",
                                detail: format!("{} has no genome", organism.id),
                            })?;
                        let raw = match samples.get(start + index) {
                            Some(raw) => *raw,
                            None => view
                                .sample_dual(organism.position, genome.traits().sensing_scale())?,
                        };
                        let (dec, trail_grad) = decide_from_dual_raw(
                            rules,
                            genome,
                            organism,
                            &raw,
                            crowding_counts.get(start + index).copied(),
                            ticks,
                            controller,
                        )?;
                        *slot = dec;
                        if let Some(t) = trail_out.get_mut(index) {
                            *t = trail_grad;
                        }
                        local_eval.record(slot.evaluated, genome);
                    }
                    tile.evaluated = local_eval;
                    return Ok(());
                }
                let mut queries = [SensorQuery {
                    position: [0.0, 0.0],
                    scale: 1.0,
                }; SAMPLE_BATCH];
                let mut batch_genomes: [Option<&Genome>; SAMPLE_BATCH] = [None; SAMPLE_BATCH];
                for (chunk_idx, (chunk, dec_chunk)) in run
                    .chunks(SAMPLE_BATCH)
                    .zip(dec_out.chunks_mut(SAMPLE_BATCH))
                    .enumerate()
                {
                    let count = chunk.len();
                    let local_base = chunk_idx * SAMPLE_BATCH;
                    let base = start + local_base;
                    for i in 0..count {
                        let organism = &chunk[i];
                        let genome = live
                            .as_mut()
                            .and_then(|walk| walk.next(organism.id).0)
                            .ok_or_else(|| CoreError::StateConflict {
                                operation: "read genome",
                                detail: format!("{} has no genome", organism.id),
                            })?;
                        batch_genomes[i] = Some(genome);
                        queries[i] = SensorQuery {
                            position: organism.position,
                            scale: genome.traits().sensing_scale(),
                        };
                    }
                    view.sample_dual_batch_each(&queries[..count], |i, raw| {
                        let Some(genome) = batch_genomes[i] else {
                            return Ok(());
                        };
                        let (dec, trail_grad) = decide_from_dual_raw(
                            rules,
                            genome,
                            &chunk[i],
                            raw,
                            crowding_counts.get(base + i).copied(),
                            ticks,
                            controller,
                        )?;
                        local_eval.record(dec.evaluated, genome);
                        dec_chunk[i] = dec;
                        if let Some(t) = trail_out.get_mut(local_base + i) {
                            *t = trail_grad;
                        }
                        Ok(())
                    })?;
                }
                tile.evaluated = local_eval;
                return Ok(());
            }
            let mut f16_tile = new_f16_tile_scratch();
            if let Some(Sampled::Single(samples)) = sampled {
                for (index, (organism, slot)) in run.iter().zip(dec_out.iter_mut()).enumerate() {
                    let genome = live
                        .as_mut()
                        .and_then(|walk| walk.next(organism.id).0)
                        .ok_or_else(|| CoreError::StateConflict {
                            operation: "read genome",
                            detail: format!("{} has no genome", organism.id),
                        })?;
                    let raw = match samples.get(start + index) {
                        Some(raw) => *raw,
                        None => view.sample(organism.position, genome.traits().sensing_scale())?,
                    };
                    decide_from_raw_into(
                        rules,
                        genome,
                        organism,
                        &raw,
                        crowding_counts.get(start + index).copied(),
                        ticks,
                        controller,
                        &mut f16_tile,
                        slot,
                    )?;
                    local_eval.record(slot.evaluated, genome);
                }
                tile.evaluated = local_eval;
                return Ok(());
            }
            let mut queries = [SensorQuery {
                position: [0.0, 0.0],
                scale: 1.0,
            }; SAMPLE_BATCH];
            let mut batch_genomes: [Option<&Genome>; SAMPLE_BATCH] = [None; SAMPLE_BATCH];
            for (chunk_idx, (chunk, dec_chunk)) in run
                .chunks(SAMPLE_BATCH)
                .zip(dec_out.chunks_mut(SAMPLE_BATCH))
                .enumerate()
            {
                let count = chunk.len();
                let base = start + chunk_idx * SAMPLE_BATCH;
                for i in 0..count {
                    let organism = &chunk[i];
                    let genome = live
                        .as_mut()
                        .and_then(|walk| walk.next(organism.id).0)
                        .ok_or_else(|| CoreError::StateConflict {
                            operation: "read genome",
                            detail: format!("{} has no genome", organism.id),
                        })?;
                    batch_genomes[i] = Some(genome);
                    queries[i] = SensorQuery {
                        position: organism.position,
                        scale: genome.traits().sensing_scale(),
                    };
                }
                view.sample_batch_each(&queries[..count], |i, raw| {
                    let Some(genome) = batch_genomes[i] else {
                        return Ok(());
                    };
                    decide_from_raw_into(
                        rules,
                        genome,
                        &chunk[i],
                        raw,
                        crowding_counts.get(base + i).copied(),
                        ticks,
                        controller,
                        &mut f16_tile,
                        &mut dec_chunk[i],
                    )?;
                    local_eval.record(dec_chunk[i].evaluated, genome);
                    Ok(())
                })?;
            }
            tile.evaluated = local_eval;
            Ok(())
        },
    )?;
    Ok(tiles
        .iter()
        .map(|t| t.evaluated)
        .fold(EvaluationWork::default(), EvaluationWork::merge))
}

/// The backend owns only its device state and batch scratch. On unwind the
/// caller discards both the backend and its outputs before using the reference.
fn controller_call<T>(
    unusable: &mut bool,
    operation: &'static str,
    f: impl FnOnce() -> Result<T, CoreError>,
) -> Result<T, CoreError> {
    std::panic::catch_unwind(std::panic::AssertUnwindSafe(f)).map_err(|_| {
        *unusable = true;
        CoreError::StateConflict {
            operation,
            detail: "controller backend panicked".to_owned(),
        }
    })?
}

/// Keep the device failure separate from a failure of the concurrent CPU
/// phases. Only the former may be retried against the captured observations.
#[expect(
    clippy::too_many_arguments,
    reason = "borrowed flat controller ABI and independent overlap work"
)]
fn overlapped_controller_batch(
    unusable: &mut bool,
    device: &mut dyn ControllerBackend,
    jobs: &[FlatControllerJob<'_>],
    input_width: usize,
    inputs: &[f32],
    finite: &[u8],
    outputs: &mut FlatOutputs,
    workers: usize,
    on_cpu: impl FnOnce(usize),
) -> Result<Result<(), CoreError>, CoreError> {
    let staged = match controller_call(unusable, "stage flat controllers", || {
        device.stage_flat_f32(jobs, input_width, inputs, finite, outputs)
    }) {
        Ok(staged) => staged,
        Err(error) => return Ok(Err(error)),
    };
    let (collect, ()) = flife_core::pool::overlap_off_cpu(
        workers,
        "overlap controllers and uptake",
        || {
            controller_call(unusable, "execute flat controllers", || {
                if !staged {
                    device.evaluate_flat_f32(jobs, input_width, inputs, finite, outputs)?;
                    return Ok(false);
                }
                if !device.overlaps_staged_finish()
                    && device.submit_staged_flat_f32(jobs, input_width, inputs)?
                {
                    return Ok(true);
                }
                device.finish_staged_flat_f32(jobs, input_width, inputs, outputs)?;
                Ok(false)
            })
        },
        on_cpu,
    )
    .inspect_err(|_| {
        // Submission may have completed before the CPU phase failed. The
        // backend cannot serve a retry with that batch still pending.
        *unusable = true;
    })?;
    Ok(match collect {
        Ok(true) => controller_call(unusable, "collect staged controllers", || {
            device.collect_staged_flat_f32(jobs, input_width, outputs)
        }),
        Ok(false) => Ok(()),
        Err(error) => Err(error),
    })
}

/// How the batched path ended.
enum Batched {
    /// Every decision is made: `batched` evaluations came from the backend
    /// and `deferred` from the reference, and the backend's device spent
    /// `device_nanoseconds` on them (zero when nothing was due).
    Done {
        batched: u64,
        deferred: u64,
        parameters: u64,
        device_nanoseconds: u64,
    },
    /// The backend failed after overlapped `apply_grants_on` had already
    /// debited `observed`, and Pass 2 recovered every due decision
    /// bit-identically on the CPU reference from Pass 1's `flat_inputs_f32`.
    Recovered {
        failure: CoreError,
        work: EvaluationWork,
    },
    /// Reference replay failed after debit, or a concurrent CPU phase failed
    /// with an unknown partial state. Discard the candidate in either case.
    Fatal(CoreError),
    /// The backend failed.
    Device(CoreError),
}

/// Minimum live organism count and grid cell count to partition flat-F32
/// Pass 1 and Pass 2 into 8×8 spatial macro-tiles so each worker keeps its
/// macro-tile slice in L2 and its 2-row fine strips in L1D instead of
/// randomly thrashing the full multi-plane field.
const SPATIAL_PASS1_MIN_ROWS: usize = 8_192;
const SPATIAL_PASS1_MIN_CELLS: u64 = 32_768;
const SPATIAL_NX: usize = 16;
const SPATIAL_NY: usize = 16;
const SPATIAL_TILES: usize = SPATIAL_NX * SPATIAL_NY;

/// Per-tile counts produced by [`partition_spatial_tiles`].
struct SpatialPartition {
    tile_counts: [usize; SPATIAL_TILES],
    tile_due: [usize; SPATIAL_TILES],
    total_due: usize,
}

/// Partition `rows` into 16×16 spatial macro-tiles (`SPATIAL_TILES = 256`),
/// keeping each tile's `(tile_w + 2) × (tile_h + 2)` halo L2-resident on both
/// `512²` (`34×34 = 1,156` cells) and `1024²` (`66×66 = 4,356 <= 4,608` cells)
/// while minimizing halo redundancy and preserving exact containment inside
/// `PyramidView`'s `8×4` coarse tiles.
/// Populates `spatial_tile_offsets`, `spatial_rows` (tile-grouped row indices),
/// and `row_to_spatial` (identity row -> spatial slot index).
///
/// Returns `Ok(Some(partition))` when every organism's position is finite and
/// inside `[0, width) × [0, height)`, or `Ok(None)` (clearing `row_to_spatial`
/// and zeroing `spatial_tile_offsets`) so callers fall back to the canonical
/// linear path.
fn partition_spatial_tiles(
    rules: &Rules,
    rows: &[Organism],
    to: Tick,
    worker_budget: usize,
    spatial_rows: &mut Vec<u32>,
    row_to_spatial: &mut Vec<u32>,
    spatial_tile_offsets: &mut [usize; SPATIAL_TILES + 1],
) -> Result<Option<SpatialPartition>, CoreError> {
    let width = rules.grid.world_width();
    let height = rules.grid.world_height();
    let inv_w = (SPATIAL_NX as f64) / width;
    let inv_h = (SPATIAL_NY as f64) / height;
    set_len_reuse(row_to_spatial, rows.len(), 0);
    let bin_chunks = worker_budget
        .saturating_mul(2)
        .min(64)
        .min(rows.len().div_ceil(1_024))
        .max(1);
    let bin_len = rows.len().div_ceil(bin_chunks);
    let all_due_interval = rules.interval == 1;
    struct BinTask<'a> {
        rows: &'a [Organism],
        tile_ids: &'a mut [u32],
        counts: [u32; SPATIAL_TILES],
        due: [u32; SPATIAL_TILES],
        ok: bool,
    }
    let mut bin_tasks: Vec<BinTask<'_>> = rows
        .chunks(bin_len)
        .zip(row_to_spatial.chunks_mut(bin_len))
        .map(|(r, t)| BinTask {
            rows: r,
            tile_ids: t,
            counts: [0; SPATIAL_TILES],
            due: [0; SPATIAL_TILES],
            ok: true,
        })
        .collect();
    let tick_phase = to.get() % u64::from(rules.interval);
    flife_core::pool::parallel_tasks(
        worker_budget,
        "spatial pass1 bin",
        &mut bin_tasks,
        |_, task| {
            for (organism, tile_out) in task.rows.iter().zip(task.tile_ids.iter_mut()) {
                let [x, y] = organism.position;
                if !x.is_finite()
                    || !y.is_finite()
                    || x < 0.0
                    || x >= width
                    || y < 0.0
                    || y >= height
                {
                    task.ok = false;
                    return;
                }
                #[expect(
                    clippy::cast_possible_truncation,
                    clippy::cast_sign_loss,
                    reason = "0 <= x < width and 0 <= y < height checked above, clamped to 0..SPATIAL_NX"
                )]
                let tx = ((x * inv_w) as usize).min(SPATIAL_NX - 1);
                #[expect(
                    clippy::cast_possible_truncation,
                    clippy::cast_sign_loss,
                    reason = "0 <= x < width and 0 <= y < height checked above, clamped to 0..SPATIAL_NY"
                )]
                let ty = ((y * inv_h) as usize).min(SPATIAL_NY - 1);
                let tile = ty * SPATIAL_NX + tx;
                #[expect(
                    clippy::cast_possible_truncation,
                    reason = "tile < SPATIAL_TILES (1024) <= u32::MAX"
                )]
                {
                    *tile_out = tile as u32;
                }
                task.counts[tile] += 1;
                if !all_due_interval {
                    task.due[tile] += u32::from(due_at_phase(tick_phase, organism));
                }
            }
        },
    )?;
    if !bin_tasks.iter().all(|task| task.ok) {
        row_to_spatial.clear();
        *spatial_tile_offsets = [0; SPATIAL_TILES + 1];
        return Ok(None);
    }
    let mut tile_counts = [0_usize; SPATIAL_TILES];
    let mut tile_due = [0_usize; SPATIAL_TILES];
    if all_due_interval {
        for task in &bin_tasks {
            for t in 0..SPATIAL_TILES {
                tile_counts[t] += task.counts[t] as usize;
            }
        }
        tile_due = tile_counts;
    } else {
        for task in &bin_tasks {
            for t in 0..SPATIAL_TILES {
                tile_counts[t] += task.counts[t] as usize;
                tile_due[t] += task.due[t] as usize;
            }
        }
    }
    let mut tile_offsets = [0_usize; SPATIAL_TILES + 1];
    let mut total_due = 0_usize;
    for t in 0..SPATIAL_TILES {
        tile_offsets[t + 1] = tile_offsets[t] + tile_counts[t];
        total_due = total_due
            .checked_add(tile_due[t])
            .ok_or(CoreError::Overflow {
                quantity: "due controller jobs",
            })?;
    }
    *spatial_tile_offsets = tile_offsets;
    set_len_reuse(spatial_rows, rows.len(), 0);
    let mut cursor = [0_usize; SPATIAL_TILES];
    cursor.copy_from_slice(&tile_offsets[..SPATIAL_TILES]);
    for (row_idx, slot) in row_to_spatial.iter_mut().enumerate() {
        let tile = *slot as usize;
        let pos = cursor[tile];
        cursor[tile] = pos + 1;
        #[expect(
            clippy::cast_possible_truncation,
            reason = "rows.len() <= u32::MAX checked by caller"
        )]
        {
            spatial_rows[pos] = row_idx as u32;
            *slot = pos as u32;
        }
    }
    Ok(Some(SpatialPartition {
        tile_counts,
        tile_due,
        total_due,
    }))
}

/// Spatial 8×8 macro-tile reference path for large multi-worker CPU-reference
/// worlds (`>= 8,192` organisms, `>= 32,768` cells): keeps every 512-query
/// pyramid chunk inside one coarse macro-tile (activating 2-row L1D strip sort)
/// and populates `spatial_rows` / `row_to_spatial` / `spatial_tile_offsets` so
/// Phase 6 runs [`spatial_chemistry_prepass_fused`] instead of the 67 MB DRAM
/// `compositions_into` barrier.
///
/// Returns `Ok(Some(evaluated))` on success, `Ok(None)` if not eligible or if
/// any organism position is out of bounds, and `Err(_)` on any evaluation error
/// (caller clears `row_to_spatial` and falls back to linear [`decide_all`] to
/// preserve canonical ascending-identity error order).
#[expect(
    clippy::too_many_arguments,
    clippy::too_many_lines,
    reason = "spatial macro-tile Phase 3-4 CPU-reference evaluator with zero-copy F32 decode"
)]
fn decide_all_spatial(
    rules: &Rules,
    population: &Population,
    view: &PyramidView<'_>,
    sampled: Option<Sampled<'_>>,
    rows: &[Organism],
    crowding_counts: &[u32],
    ticks: [Tick; 2],
    decisions: &mut Vec<Decision>,
    trail_gradients: &mut Vec<[f64; 2]>,
    spatial_rows: &mut Vec<u32>,
    row_to_spatial: &mut Vec<u32>,
    spatial_tile_offsets: &mut [usize; SPATIAL_TILES + 1],
    lanes: &mut [DecisionLane],
) -> Result<Option<EvaluationWork>, CoreError> {
    const SAMPLE_BATCH: usize = 512;

    let worker_budget = lanes.len().max(1);
    let ordered_slots = population.ordered_slots();
    if sampled.is_some()
        || worker_budget <= 1
        || rows.len() < SPATIAL_PASS1_MIN_ROWS
        || rules.grid.cell_count() < SPATIAL_PASS1_MIN_CELLS
        || ordered_slots.len() != rows.len()
        || spatial_rows.capacity() < rows.len()
        || row_to_spatial.capacity() < rows.len()
        || u32::try_from(rows.len()).is_err()
    {
        return Ok(None);
    }
    let Some(SpatialPartition { tile_counts, .. }) = partition_spatial_tiles(
        rules,
        rows,
        ticks[1],
        worker_budget,
        spatial_rows,
        row_to_spatial,
        spatial_tile_offsets,
    )?
    else {
        return Ok(None);
    };
    reserve_for(
        decisions,
        rows.len().saturating_sub(decisions.len()),
        "decisions",
    )?;
    set_len_reuse(decisions, rows.len(), Decision::empty());
    if rules.v2.needs_trail_gradient() {
        reserve_for(
            trail_gradients,
            rows.len().saturating_sub(trail_gradients.len()),
            "trail gradients",
        )?;
        set_len_reuse(trail_gradients, rows.len(), [0.0, 0.0]);
    } else {
        trail_gradients.clear();
    }

    let max_sub_tile = rows
        .len()
        .div_ceil(worker_budget.saturating_mul(4))
        .max(MINIMUM_ROWS_PER_LANE);
    struct SpatialRefTile<'a> {
        row_indices: &'a [u32],
        dec_out: &'a mut [Decision],
        trail_out: &'a mut [[f64; 2]],
        evaluated: EvaluationWork,
    }
    let mut tiles: Vec<SpatialRefTile<'_>> = Vec::with_capacity(SPATIAL_TILES);
    let mut rem_dec = decisions.as_mut_slice();
    let mut rem_trail = trail_gradients.as_mut_slice();
    for (t, &count) in tile_counts.iter().enumerate() {
        if count == 0 {
            continue;
        }
        let base = spatial_tile_offsets[t];
        let mut off = 0_usize;
        while off < count {
            let sub_len = (count - off).min(max_sub_tile);
            let (my_dec, next_dec) = rem_dec.split_at_mut(sub_len);
            rem_dec = next_dec;
            let my_trail = if rem_trail.is_empty() {
                &mut [][..]
            } else {
                let (head, tail) = rem_trail.split_at_mut(sub_len);
                rem_trail = tail;
                head
            };
            tiles.push(SpatialRefTile {
                row_indices: &spatial_rows[base + off..base + off + sub_len],
                dec_out: my_dec,
                trail_out: my_trail,
                evaluated: EvaluationWork::default(),
            });
            off += sub_len;
        }
    }

    let dual_carrier = rules.v2.dual_carrier().is_some();
    flife_core::pool::try_parallel_tasks_with_lanes(
        worker_budget,
        "decide spatial reference",
        lanes,
        &mut tiles,
        |_, tile, lane| {
            let DecisionLane { controller, .. } = lane;
            let mut f16_tile = new_f16_tile_scratch();
            let mut local_eval = EvaluationWork::default();
            let mut queries = [SensorQuery {
                position: [0.0, 0.0],
                scale: 1.0,
            }; SAMPLE_BATCH];
            let mut batch_genomes: [Option<&Genome>; SAMPLE_BATCH] = [None; SAMPLE_BATCH];
            for (chunk_idx, (idx_chunk, dec_chunk)) in tile
                .row_indices
                .chunks(SAMPLE_BATCH)
                .zip(tile.dec_out.chunks_mut(SAMPLE_BATCH))
                .enumerate()
            {
                let count = idx_chunk.len();
                let local_base = chunk_idx * SAMPLE_BATCH;
                for i in 0..count {
                    let row_idx = idx_chunk[i] as usize;
                    let organism = &rows[row_idx];
                    let phys_slot = ordered_slots[row_idx] as usize;
                    if population.id_at_slot(phys_slot) != Some(organism.id) {
                        return Err(CoreError::StateConflict {
                            operation: "read genome",
                            detail: format!("{} slot mismatch", organism.id),
                        });
                    }
                    let (genome, _) = population.genome_and_arena_at_slot(phys_slot);
                    let genome = genome.ok_or_else(|| CoreError::StateConflict {
                        operation: "read genome",
                        detail: format!("{} has no genome", organism.id),
                    })?;
                    batch_genomes[i] = Some(genome);
                    queries[i] = SensorQuery {
                        position: organism.position,
                        scale: genome.traits().sensing_scale(),
                    };
                }
                if dual_carrier {
                    view.sample_dual_batch_each(&queries[..count], |i, raw| {
                        let Some(genome) = batch_genomes[i] else {
                            return Ok(());
                        };
                        let row_idx = idx_chunk[i] as usize;
                        let (dec, trail_grad) = decide_from_dual_raw(
                            rules,
                            genome,
                            &rows[row_idx],
                            raw,
                            crowding_counts.get(row_idx).copied(),
                            ticks,
                            controller,
                        )?;
                        local_eval.record(dec.evaluated, genome);
                        dec_chunk[i] = dec;
                        if let Some(t) = tile.trail_out.get_mut(local_base + i) {
                            *t = trail_grad;
                        }
                        Ok(())
                    })?;
                } else {
                    view.sample_batch_each(&queries[..count], |i, raw| {
                        let Some(genome) = batch_genomes[i] else {
                            return Ok(());
                        };
                        let row_idx = idx_chunk[i] as usize;
                        decide_from_raw_into(
                            rules,
                            genome,
                            &rows[row_idx],
                            raw,
                            crowding_counts.get(row_idx).copied(),
                            ticks,
                            controller,
                            &mut f16_tile,
                            &mut dec_chunk[i],
                        )?;
                        local_eval.record(dec_chunk[i].evaluated, genome);
                        Ok(())
                    })?;
                }
            }
            tile.evaluated = local_eval;
            Ok(())
        },
    )?;
    Ok(Some(
        tiles
            .iter()
            .map(|t| t.evaluated)
            .fold(EvaluationWork::default(), EvaluationWork::merge),
    ))
}

/// Phases 3 and 4 for every row, with the due evaluations batched on the
/// world's backend if it has one. Any error on the batched path hands the
/// tick to [`decide_all`], which reproduces the reference's own error (or
/// finds none), so the result is always the reference's.
#[expect(
    clippy::too_many_arguments,
    reason = "phases 3 and 4's inputs, the backend's samples, post-Phase-1 crowding, spatial staging, and the controllers"
)]
fn decide_with(
    rules: &Rules,
    population: &Population,
    pyramid: &mut SensorPyramid,
    pyramid_built: &mut bool,
    pyramid_workers: usize,
    observed: &mut FieldState,
    sampled: Option<Sampled<'_>>,
    rows: &[Organism],
    crowding_counts: &[u32],
    ticks: [Tick; 2],
    decisions: &mut Vec<Decision>,
    trail_gradients: &mut Vec<[f64; 2]>,
    spatial_rows: &mut Vec<u32>,
    row_to_spatial: &mut Vec<u32>,
    spatial_tile_offsets: &mut [usize; SPATIAL_TILES + 1],
    lanes: &mut [DecisionLane],
    controllers: &mut Controllers,
    overlap: Option<&mut OverlapPhase56<'_>>,
) -> Result<EvaluationWork, CoreError> {
    let Controllers {
        backend,
        report,
        outputs,
        flat_inputs_f32,
        flat_inputs_finite,
        flat_outputs,
        fused,
    } = controllers;
    let Some(device) = backend.as_deref_mut() else {
        ensure_pyramid(pyramid, pyramid_built, &*observed, pyramid_workers)?;
        let view = pyramid.view(&*observed)?;
        if let Ok(Some(evaluated)) = decide_all_spatial(
            rules,
            population,
            &view,
            sampled,
            rows,
            crowding_counts,
            ticks,
            decisions,
            trail_gradients,
            spatial_rows,
            row_to_spatial,
            spatial_tile_offsets,
            lanes,
        ) {
            return Ok(evaluated);
        }
        row_to_spatial.clear();
        *spatial_tile_offsets = [0; SPATIAL_TILES + 1];
        return decide_all(
            rules,
            population,
            &view,
            sampled,
            rows,
            crowding_counts,
            ticks,
            decisions,
            trail_gradients,
            lanes,
        );
    };
    let mut unusable = false;
    let decided = if device.supports_flat_f32() {
        decide_batched_flat_f32(
            rules,
            population,
            pyramid,
            pyramid_built,
            pyramid_workers,
            observed,
            sampled,
            rows,
            crowding_counts,
            ticks,
            decisions,
            trail_gradients,
            spatial_rows,
            row_to_spatial,
            spatial_tile_offsets,
            lanes,
            &mut unusable,
            device,
            flat_inputs_f32,
            flat_inputs_finite,
            flat_outputs,
            fused,
            overlap,
        )
    } else {
        row_to_spatial.clear();
        *spatial_tile_offsets = [0; SPATIAL_TILES + 1];
        ensure_pyramid(pyramid, pyramid_built, &*observed, pyramid_workers)?;
        let view = pyramid.view(&*observed)?;
        decide_batched(
            rules,
            population,
            &view,
            sampled,
            rows,
            crowding_counts,
            ticks,
            decisions,
            trail_gradients,
            lanes,
            &mut unusable,
            device,
            outputs,
        )
    };
    if unusable {
        // A panicked or still-pending backend must not receive another call.
        *backend = None;
        if let Ok(Batched::Fatal(error)) = &decided {
            report.failure = Some(error.to_string());
        }
    } else {
        report.resident_peak_bytes = report.resident_peak_bytes.max(device.resident_bytes());
    }
    match decided {
        Ok(Batched::Done {
            batched,
            deferred,
            parameters,
            device_nanoseconds,
        }) => {
            report.batched = report.batched.saturating_add(batched);
            report.deferred = report.deferred.saturating_add(deferred);
            report.device_nanoseconds =
                report.device_nanoseconds.saturating_add(device_nanoseconds);
            let organisms = usize::try_from(batched.saturating_add(deferred)).map_err(|_| {
                CoreError::Overflow {
                    quantity: "evaluated organisms",
                }
            })?;
            Ok(EvaluationWork {
                organisms,
                parameters,
            })
        }
        Ok(Batched::Recovered { failure, work }) => {
            report.failure = Some(failure.to_string());
            *backend = None;
            report.reference_ticks = report.reference_ticks.saturating_add(1);
            Ok(work)
        }
        Ok(Batched::Fatal(error)) => {
            report.reference_ticks = report.reference_ticks.saturating_add(1);
            Err(error)
        }
        Ok(Batched::Device(error)) => {
            report.failure = Some(error.to_string());
            *backend = None;
            report.reference_ticks = report.reference_ticks.saturating_add(1);
            row_to_spatial.clear();
            *spatial_tile_offsets = [0; SPATIAL_TILES + 1];
            ensure_pyramid(pyramid, pyramid_built, &*observed, pyramid_workers)?;
            let view = pyramid.view(&*observed)?;
            decide_all(
                rules,
                population,
                &view,
                sampled,
                rows,
                crowding_counts,
                ticks,
                decisions,
                trail_gradients,
                lanes,
            )
        }
        Err(error) => {
            report.reference_ticks = report.reference_ticks.saturating_add(1);
            row_to_spatial.clear();
            *spatial_tile_offsets = [0; SPATIAL_TILES + 1];
            ensure_pyramid(pyramid, pyramid_built, &*observed, pyramid_workers)?;
            let view = pyramid.view(&*observed)?;
            let evaluated = decide_all(
                rules,
                population,
                &view,
                sampled,
                rows,
                crowding_counts,
                ticks,
                decisions,
                trail_gradients,
                lanes,
            )?;
            // A valid reference tick proves that the failed batched result
            // was a backend fault, not a numerical fault in the world.
            report.failure = Some(error.to_string());
            *backend = None;
            Ok(evaluated)
        }
    }
}

/// One lane's Pass-1 work on the flat-F32 controller path: sample 256-query
/// spatially-grouped batches, encode directly to F32 into the lane's disjoint
/// slice of `in_f32`, build `FlatControllerJob`s in the same ascending walk,
/// and immediately finish non-due organisms' `Decision`s.
#[expect(
    clippy::too_many_arguments,
    clippy::too_many_lines,
    reason = "single-pass lane worker for spatially-grouped sampling, direct F32 sensor encoding, and job construction"
)]
fn pass1_flat_f32<'p>(
    rules: &'p Rules,
    population: &'p Population,
    view: &PyramidView<'_>,
    sampled: Option<Sampled<'_>>,
    crowding_counts: &[u32],
    [from, to]: [Tick; 2],
    start: usize,
    run: &[Organism],
    decisions_out: &mut [Decision],
    trail_out: &mut [[f64; 2]],
    in_f32: &mut [f32],
    in_finite: &mut [u8],
    jobs_out: &mut Vec<FlatControllerJob<'p>>,
) -> Result<u64, CoreError> {
    const FLAT_SAMPLE_BATCH: usize = 512;
    const NOT_DUE: u32 = u32::MAX;

    let sensors = rules.v2.sensors();
    let input_width = sensors.input_width();
    let obs_width = sensors.observation_width();
    let state_width = rules.recurrent_state_width;
    let needs_expanded = input_width > SENSOR_WIDTH;
    let dual_carrier = rules.v2.dual_carrier().is_some();

    let mut live = run.first().map(|first| population.ascending_from(first.id));
    let tick_phase = to.get() % u64::from(rules.interval);
    let mut local_due = 0_usize;

    let finish_due_row = |dst: &mut [f32],
                          finite_slot: &mut u8,
                          row_idx: usize,
                          organism: &Organism,
                          trail_f32: Option<[f32; 4]>| {
        if needs_expanded {
            dst[SENSOR_WIDTH..].fill(0.0);
            if let (Some(slot_idx), Some(trail)) = (sensors.dual_carrier_trails(), trail_f32) {
                dst[slot_idx..slot_idx + trail.len()].copy_from_slice(&trail);
            }
            if let (Some(slot_idx), Some(n_loc)) = (
                sensors.hippo_crowding(),
                crowding_counts.get(row_idx).copied(),
            ) {
                #[expect(
                    clippy::cast_possible_truncation,
                    reason = "matches ReferenceController F32 input narrowing"
                )]
                {
                    dst[slot_idx] = hippo_crowding_sensor(n_loc) as f32;
                }
            }
            if let Some(slot_idx) = sensors.notch_delta() {
                dst[slot_idx] = organism.last_neighbor_h0;
            }
            if state_width > 0 {
                let prev = organism.held.recurrent_state_array();
                dst[obs_width..input_width].copy_from_slice(&prev[..state_width]);
            }
        }
        *finite_slot = u8::from(all_f32_finite(dst));
    };

    let mut parameters = 0_u64;
    let mut build_job = |organism: &Organism,
                         genome: &'p Genome,
                         slot: Option<ArenaSlot>|
     -> Result<FlatControllerJob<'p>, CoreError> {
        let arena_slot = slot.ok_or_else(|| CoreError::StateConflict {
            operation: "controller batch",
            detail: format!("{} holds no arena slot", organism.id),
        })?;
        parameters += genome.parameters().len() as u64;
        Ok(FlatControllerJob {
            genome: organism.genome,
            slot: arena_slot,
            controller: genome.controller(&rules.catalog, &rules.limits)?,
        })
    };

    if dual_carrier {
        if let Some(Sampled::Dual(samples)) = sampled {
            for (index, organism) in run.iter().enumerate() {
                let (genome, slot) = live
                    .as_mut()
                    .map_or((None, None), |walk| walk.next(organism.id));
                let genome = genome.ok_or_else(|| CoreError::StateConflict {
                    operation: "read genome",
                    detail: format!("{} has no genome", organism.id),
                })?;
                let raw = match samples.get(start + index) {
                    Some(raw) => *raw,
                    None => view.sample_dual(organism.position, genome.traits().sensing_scale())?,
                };
                let dec = &mut decisions_out[index];
                if due_at_phase(tick_phase, organism) {
                    let base_off = local_due * input_width;
                    let dst = in_f32
                        .get_mut(base_off..base_off + input_width)
                        .ok_or_else(|| CoreError::StateConflict {
                            operation: "controller batch",
                            detail: "flat input buffer shorter than due count".to_owned(),
                        })?;
                    let base_arr: &mut [f32; SENSOR_WIDTH] = (&mut dst[..SENSOR_WIDTH])
                        .try_into()
                        .map_err(|_| CoreError::StateConflict {
                            operation: "controller batch",
                            detail: "flat input slice narrower than SENSOR_WIDTH".to_owned(),
                        })?;
                    let mut trail_f32 = [0.0_f32; 4];
                    let trail_grad = encode_dual_for_controller_f32_into(
                        rules,
                        organism,
                        &raw,
                        from,
                        base_arr,
                        &mut trail_f32,
                        &mut dec.gradients,
                    )?;
                    if let Some(t) = trail_out.get_mut(index) {
                        *t = trail_grad;
                    }
                    let finite_slot =
                        in_finite
                            .get_mut(local_due)
                            .ok_or_else(|| CoreError::StateConflict {
                                operation: "controller batch",
                                detail: "flat finite flag buffer shorter than due count".to_owned(),
                            })?;
                    finish_due_row(dst, finite_slot, start + index, organism, Some(trail_f32));
                    jobs_out.push(build_job(organism, genome, slot)?);
                    local_due += 1;
                    // Pass 2 overwrites `dec.held` for every evaluated organism.
                    dec.evaluated = true;
                } else {
                    let trail_grad = encode_dual_gradients_only_into(
                        rules,
                        organism,
                        &raw,
                        from,
                        &mut dec.gradients,
                    )?;
                    if let Some(t) = trail_out.get_mut(index) {
                        *t = trail_grad;
                    }
                    dec.held.copy_active_from(&organism.held);
                    dec.evaluated = false;
                    decode_held_into(rules, organism, &organism.held, &mut dec.actions)?;
                }
            }
            return Ok(parameters);
        }
        let mut queries = [SensorQuery {
            position: [0.0, 0.0],
            scale: 1.0,
        }; FLAT_SAMPLE_BATCH];
        let mut batch_meta: [(Option<&'p Genome>, Option<ArenaSlot>, u32); FLAT_SAMPLE_BATCH] =
            [(None, None, NOT_DUE); FLAT_SAMPLE_BATCH];
        let mut chunk_jobs: [Option<FlatControllerJob<'p>>; FLAT_SAMPLE_BATCH] =
            std::array::from_fn(|_| None);
        for (chunk_idx, chunk) in run.chunks(FLAT_SAMPLE_BATCH).enumerate() {
            let count = chunk.len();
            let local_base = chunk_idx * FLAT_SAMPLE_BATCH;
            let base = start + local_base;
            let mut chunk_due = 0_usize;
            for i in 0..count {
                let organism = &chunk[i];
                let (genome, slot) = live
                    .as_mut()
                    .map_or((None, None), |walk| walk.next(organism.id));
                let genome = genome.ok_or_else(|| CoreError::StateConflict {
                    operation: "read genome",
                    detail: format!("{} has no genome", organism.id),
                })?;
                let due_slot = if due_at_phase(tick_phase, organism) {
                    #[expect(
                        clippy::cast_possible_truncation,
                        reason = "chunk_due < FLAT_SAMPLE_BATCH (512) < u32::MAX"
                    )]
                    let d = chunk_due as u32;
                    chunk_due += 1;
                    d
                } else {
                    NOT_DUE
                };
                batch_meta[i] = (Some(genome), slot, due_slot);
                queries[i] = SensorQuery {
                    position: organism.position,
                    scale: genome.traits().sensing_scale(),
                };
            }
            let chunk_in_f32 = in_f32
                .get_mut(local_due * input_width..(local_due + chunk_due) * input_width)
                .ok_or_else(|| CoreError::StateConflict {
                    operation: "controller batch",
                    detail: "flat input buffer shorter than due count".to_owned(),
                })?;
            let chunk_in_fin = in_finite
                .get_mut(local_due..local_due + chunk_due)
                .ok_or_else(|| CoreError::StateConflict {
                    operation: "controller batch",
                    detail: "flat finite flag buffer shorter than due count".to_owned(),
                })?;
            let chunk_dec = decisions_out
                .get_mut(local_base..local_base + count)
                .ok_or_else(|| CoreError::StateConflict {
                    operation: "controller batch",
                    detail: "decision buffer shorter than organism chunk".to_owned(),
                })?;
            view.sample_dual_batch_each(&queries[..count], |i, raw| {
                let (Some(genome), slot, due_slot) = batch_meta[i] else {
                    return Ok(());
                };
                let organism = &chunk[i];
                let dec = &mut chunk_dec[i];
                if due_slot != NOT_DUE {
                    let d = due_slot as usize;
                    let dst = &mut chunk_in_f32[d * input_width..(d + 1) * input_width];
                    let base_arr: &mut [f32; SENSOR_WIDTH] = (&mut dst[..SENSOR_WIDTH])
                        .try_into()
                        .map_err(|_| CoreError::StateConflict {
                            operation: "controller batch",
                            detail: "flat input slice narrower than SENSOR_WIDTH".to_owned(),
                        })?;
                    let mut trail_f32 = [0.0_f32; 4];
                    let trail_grad = encode_dual_for_controller_f32_into(
                        rules,
                        organism,
                        raw,
                        from,
                        base_arr,
                        &mut trail_f32,
                        &mut dec.gradients,
                    )?;
                    if let Some(t) = trail_out.get_mut(local_base + i) {
                        *t = trail_grad;
                    }
                    finish_due_row(
                        dst,
                        &mut chunk_in_fin[d],
                        base + i,
                        organism,
                        Some(trail_f32),
                    );
                    chunk_jobs[d] = Some(build_job(organism, genome, slot)?);
                    // Pass 2 overwrites `dec.held` for every evaluated organism.
                    dec.evaluated = true;
                } else {
                    let trail_grad = encode_dual_gradients_only_into(
                        rules,
                        organism,
                        raw,
                        from,
                        &mut dec.gradients,
                    )?;
                    if let Some(t) = trail_out.get_mut(local_base + i) {
                        *t = trail_grad;
                    }
                    dec.held.copy_active_from(&organism.held);
                    dec.evaluated = false;
                    decode_held_into(rules, organism, &organism.held, &mut dec.actions)?;
                }
                Ok(())
            })?;
            for job in chunk_jobs[..chunk_due].iter_mut() {
                if let Some(job) = job.take() {
                    jobs_out.push(job);
                }
            }
            local_due += chunk_due;
        }
        return Ok(parameters);
    }

    if let Some(Sampled::Single(samples)) = sampled {
        for (index, organism) in run.iter().enumerate() {
            let (genome, slot) = live
                .as_mut()
                .map_or((None, None), |walk| walk.next(organism.id));
            let genome = genome.ok_or_else(|| CoreError::StateConflict {
                operation: "read genome",
                detail: format!("{} has no genome", organism.id),
            })?;
            let raw = match samples.get(start + index) {
                Some(raw) => *raw,
                None => view.sample(organism.position, genome.traits().sensing_scale())?,
            };
            let dec = &mut decisions_out[index];
            if due(rules, organism, to) {
                let base_off = local_due * input_width;
                let dst = in_f32
                    .get_mut(base_off..base_off + input_width)
                    .ok_or_else(|| CoreError::StateConflict {
                        operation: "controller batch",
                        detail: "flat input buffer shorter than due count".to_owned(),
                    })?;
                let base_arr: &mut [f32; SENSOR_WIDTH] = (&mut dst[..SENSOR_WIDTH])
                    .try_into()
                    .map_err(|_| CoreError::StateConflict {
                        operation: "controller batch",
                        detail: "flat input slice narrower than SENSOR_WIDTH".to_owned(),
                    })?;
                encode_for_controller_f32_into(
                    rules,
                    organism,
                    &raw,
                    from,
                    base_arr,
                    &mut dec.gradients,
                )?;
                let finite_slot =
                    in_finite
                        .get_mut(local_due)
                        .ok_or_else(|| CoreError::StateConflict {
                            operation: "controller batch",
                            detail: "flat finite flag buffer shorter than due count".to_owned(),
                        })?;
                finish_due_row(dst, finite_slot, start + index, organism, None);
                jobs_out.push(build_job(organism, genome, slot)?);
                local_due += 1;
                // Pass 2 overwrites `dec.held` for every evaluated organism.
                dec.evaluated = true;
            } else {
                encode_gradients_only_into(rules, organism, &raw, from, &mut dec.gradients)?;
                dec.held = organism.held;
                dec.evaluated = false;
                decode_held_into(rules, organism, &organism.held, &mut dec.actions)?;
            }
        }
        return Ok(parameters);
    }

    let mut queries = [SensorQuery {
        position: [0.0, 0.0],
        scale: 1.0,
    }; FLAT_SAMPLE_BATCH];
    let mut batch_meta: [(Option<&'p Genome>, Option<ArenaSlot>, u32); FLAT_SAMPLE_BATCH] =
        [(None, None, NOT_DUE); FLAT_SAMPLE_BATCH];
    let mut chunk_jobs: [Option<FlatControllerJob<'p>>; FLAT_SAMPLE_BATCH] =
        std::array::from_fn(|_| None);
    for (chunk_idx, chunk) in run.chunks(FLAT_SAMPLE_BATCH).enumerate() {
        let count = chunk.len();
        let local_base = chunk_idx * FLAT_SAMPLE_BATCH;
        let base = start + local_base;
        let mut chunk_due = 0_usize;
        for i in 0..count {
            let organism = &chunk[i];
            let (genome, slot) = live
                .as_mut()
                .map_or((None, None), |walk| walk.next(organism.id));
            let genome = genome.ok_or_else(|| CoreError::StateConflict {
                operation: "read genome",
                detail: format!("{} has no genome", organism.id),
            })?;
            let due_slot = if due_at_phase(tick_phase, organism) {
                #[expect(
                    clippy::cast_possible_truncation,
                    reason = "chunk_due < FLAT_SAMPLE_BATCH (512) < u32::MAX"
                )]
                let d = chunk_due as u32;
                chunk_due += 1;
                d
            } else {
                NOT_DUE
            };
            batch_meta[i] = (Some(genome), slot, due_slot);
            queries[i] = SensorQuery {
                position: organism.position,
                scale: genome.traits().sensing_scale(),
            };
        }
        let chunk_in_f32 = in_f32
            .get_mut(local_due * input_width..(local_due + chunk_due) * input_width)
            .ok_or_else(|| CoreError::StateConflict {
                operation: "controller batch",
                detail: "flat input buffer shorter than due count".to_owned(),
            })?;
        let chunk_in_fin = in_finite
            .get_mut(local_due..local_due + chunk_due)
            .ok_or_else(|| CoreError::StateConflict {
                operation: "controller batch",
                detail: "flat finite flag buffer shorter than due count".to_owned(),
            })?;
        let chunk_dec = decisions_out
            .get_mut(local_base..local_base + count)
            .ok_or_else(|| CoreError::StateConflict {
                operation: "controller batch",
                detail: "decision buffer shorter than organism chunk".to_owned(),
            })?;
        view.sample_batch_each(&queries[..count], |i, raw| {
            let (Some(genome), slot, due_slot) = batch_meta[i] else {
                return Ok(());
            };
            let organism = &chunk[i];
            let dec = &mut chunk_dec[i];
            if due_slot != NOT_DUE {
                let d = due_slot as usize;
                let dst = &mut chunk_in_f32[d * input_width..(d + 1) * input_width];
                let base_arr: &mut [f32; SENSOR_WIDTH] = (&mut dst[..SENSOR_WIDTH])
                    .try_into()
                    .map_err(|_| CoreError::StateConflict {
                        operation: "controller batch",
                        detail: "flat input slice narrower than SENSOR_WIDTH".to_owned(),
                    })?;
                let base_finite = encode_for_controller_f32_checked_into(
                    rules,
                    organism,
                    raw,
                    from,
                    base_arr,
                    &mut dec.gradients,
                )?;
                if needs_expanded {
                    finish_due_row(dst, &mut chunk_in_fin[d], base + i, organism, None);
                } else {
                    chunk_in_fin[d] = u8::from(base_finite);
                }
                chunk_jobs[d] = Some(build_job(organism, genome, slot)?);
                // Pass 2 overwrites `dec.held` for every evaluated organism.
                dec.evaluated = true;
            } else {
                encode_gradients_only_into(rules, organism, raw, from, &mut dec.gradients)?;
                dec.held.copy_active_from(&organism.held);
                dec.evaluated = false;
                decode_held_into(rules, organism, &organism.held, &mut dec.actions)?;
            }
            Ok(())
        })?;
        for job in chunk_jobs[..chunk_due].iter_mut() {
            if let Some(job) = job.take() {
                jobs_out.push(job);
            }
        }
        local_due += chunk_due;
    }
    Ok(parameters)
}

/// Branchless IEEE-754 finiteness check over an F32 slice (`v.is_finite()`
/// iff exponent bits `0x7F80_0000` are not all 1), structured in 4-lane chunks
/// so LLVM emits NEON `and.4s` / `cmeq.4s` / `orr.16b` instead of 104 scalar
/// short-circuiting branches per organism.
#[inline(always)]
fn all_f32_finite(values: &[f32]) -> bool {
    const EXP_MASK: u32 = 0x7F80_0000;
    let mut bad = [0_u32; 4];
    let (chunks, rem) = values.as_chunks::<4>();
    for c in chunks {
        bad[0] |= u32::from((c[0].to_bits() & EXP_MASK) == EXP_MASK);
        bad[1] |= u32::from((c[1].to_bits() & EXP_MASK) == EXP_MASK);
        bad[2] |= u32::from((c[2].to_bits() & EXP_MASK) == EXP_MASK);
        bad[3] |= u32::from((c[3].to_bits() & EXP_MASK) == EXP_MASK);
    }
    let mut any_bad = (bad[0] | bad[1]) | (bad[2] | bad[3]);
    for &v in rem {
        any_bad |= u32::from((v.to_bits() & EXP_MASK) == EXP_MASK);
    }
    any_bad == 0
}

/// Refuse a flat V1 batch that holds a nonfinite value in any row, naming the
/// fault of the lowest organism identity.
///
/// The fused paths leave raw outputs undecoded until settlement, where a bad
/// row can only stop the tick. Checking the batch before it is accepted keeps
/// a backend fault recoverable on the reference, as every decoded path does.
fn check_flat_v1_batch_finite(
    row_to_spatial: &[u32],
    values: &[f32],
    workers: usize,
) -> Result<(), CoreError> {
    const ROWS_PER_TASK: usize = 4_096;
    let mut tasks: Vec<&[f32]> = values.chunks(ROWS_PER_TASK * ACTION_WIDTH).collect();
    let checked = flife_core::pool::try_parallel_tasks(
        workers,
        "check flat controller outputs",
        &mut tasks,
        |_, chunk| {
            for row in chunk.as_chunks::<ACTION_WIDTH>().0 {
                HeldOutput::check_v1_outputs_finite(row)?;
            }
            Ok(())
        },
    );
    if checked.is_err() {
        let rows = values.as_chunks::<ACTION_WIDTH>().0;
        for &index in row_to_spatial {
            if let Some(row) = rows.get(index as usize) {
                HeldOutput::check_v1_outputs_finite(row)?;
            }
        }
    }
    checked
}

/// Spatial-tile counterpart to [`pass1_flat_f32`]: processes organisms belonging
/// to one 8×8 spatial macro-tile (via `row_indices`) with O(1) physical-slot
/// lookup through `population.ordered_slots()`, keeping each 512-query pyramid
/// chunk inside one coarse macro-tile so [`PyramidView::sample_batch_each`]
/// activates fine 2-row strip sorting in L1D/L2.
#[expect(
    clippy::too_many_arguments,
    clippy::too_many_lines,
    reason = "single-pass spatial macro-tile worker for L1D/L2-local sampling, F32 encoding, and job construction"
)]
fn pass1_flat_f32_spatial<'p>(
    rules: &'p Rules,
    population: &'p Population,
    ordered_slots: &[u32],
    view: &PyramidView<'_>,
    rows: &[Organism],
    crowding_counts: &[u32],
    [from, to]: [Tick; 2],
    row_indices: &[u32],
    decisions_out: &mut [Decision],
    trail_out: &mut [[f64; 2]],
    in_f32: &mut [f32],
    in_finite: &mut [u8],
    jobs_out: &mut [FlatControllerJob<'p>],
) -> Result<u64, CoreError> {
    const FLAT_SAMPLE_BATCH: usize = 512;
    const NOT_DUE: u32 = u32::MAX;

    let sensors = rules.v2.sensors();
    let input_width = sensors.input_width();
    let obs_width = sensors.observation_width();
    let state_width = rules.recurrent_state_width;
    let needs_expanded = input_width > SENSOR_WIDTH;
    let dual_carrier = rules.v2.dual_carrier().is_some();

    let tick_phase = to.get() % u64::from(rules.interval);
    let mut local_due = 0_usize;

    let finish_due_row = |dst: &mut [f32],
                          finite_slot: &mut u8,
                          row_idx: usize,
                          organism: &Organism,
                          trail_f32: Option<[f32; 4]>| {
        if needs_expanded {
            dst[SENSOR_WIDTH..].fill(0.0);
            if let (Some(slot_idx), Some(trail)) = (sensors.dual_carrier_trails(), trail_f32) {
                dst[slot_idx..slot_idx + trail.len()].copy_from_slice(&trail);
            }
            if let (Some(slot_idx), Some(n_loc)) = (
                sensors.hippo_crowding(),
                crowding_counts.get(row_idx).copied(),
            ) {
                #[expect(
                    clippy::cast_possible_truncation,
                    reason = "matches ReferenceController F32 input narrowing"
                )]
                {
                    dst[slot_idx] = hippo_crowding_sensor(n_loc) as f32;
                }
            }
            if let Some(slot_idx) = sensors.notch_delta() {
                dst[slot_idx] = organism.last_neighbor_h0;
            }
            if state_width > 0 {
                let prev = organism.held.recurrent_state_array();
                dst[obs_width..input_width].copy_from_slice(&prev[..state_width]);
            }
        }
        *finite_slot = u8::from(all_f32_finite(dst));
    };

    let mut parameters = 0_u64;
    let mut build_job = |organism: &Organism,
                         genome: &'p Genome,
                         slot: Option<ArenaSlot>|
     -> Result<FlatControllerJob<'p>, CoreError> {
        let arena_slot = slot.ok_or_else(|| CoreError::StateConflict {
            operation: "controller batch",
            detail: format!("{} holds no arena slot", organism.id),
        })?;
        parameters += genome.parameters().len() as u64;
        Ok(FlatControllerJob {
            genome: organism.genome,
            slot: arena_slot,
            controller: genome.controller(&rules.catalog, &rules.limits)?,
        })
    };

    let mut queries = [SensorQuery {
        position: [0.0, 0.0],
        scale: 1.0,
    }; FLAT_SAMPLE_BATCH];
    let mut due_slots = [NOT_DUE; FLAT_SAMPLE_BATCH];

    for (chunk_idx, idx_chunk) in row_indices.chunks(FLAT_SAMPLE_BATCH).enumerate() {
        let count = idx_chunk.len();
        let local_base = chunk_idx * FLAT_SAMPLE_BATCH;
        let jobs_rest = jobs_out
            .get_mut(local_due..)
            .ok_or_else(|| CoreError::StateConflict {
                operation: "controller batch",
                detail: "flat job buffer shorter than due count".to_owned(),
            })?;
        let mut chunk_due = 0_usize;
        for i in 0..count {
            let row_idx = idx_chunk[i] as usize;
            let organism = &rows[row_idx];
            let phys_slot = ordered_slots[row_idx] as usize;
            let Some((slot_id, genome, slot)) = population.id_genome_and_arena_at_slot(phys_slot)
            else {
                return Err(CoreError::StateConflict {
                    operation: "read genome",
                    detail: format!("{} slot mismatch or missing genome", organism.id),
                });
            };
            if slot_id != organism.id {
                return Err(CoreError::StateConflict {
                    operation: "read genome",
                    detail: format!("{} slot mismatch", organism.id),
                });
            }
            queries[i] = SensorQuery {
                position: organism.position,
                scale: genome.traits().sensing_scale(),
            };
            let due_slot = if due_at_phase(tick_phase, organism) {
                let job_slot =
                    jobs_rest
                        .get_mut(chunk_due)
                        .ok_or_else(|| CoreError::StateConflict {
                            operation: "controller batch",
                            detail: "flat job buffer shorter than due count".to_owned(),
                        })?;
                *job_slot = build_job(organism, genome, slot)?;
                #[expect(
                    clippy::cast_possible_truncation,
                    reason = "chunk_due < FLAT_SAMPLE_BATCH (512) < u32::MAX"
                )]
                let d = chunk_due as u32;
                chunk_due += 1;
                d
            } else {
                NOT_DUE
            };
            due_slots[i] = due_slot;
        }
        let chunk_in_f32 = in_f32
            .get_mut(local_due * input_width..(local_due + chunk_due) * input_width)
            .ok_or_else(|| CoreError::StateConflict {
                operation: "controller batch",
                detail: "flat input buffer shorter than due count".to_owned(),
            })?;
        let chunk_in_fin = in_finite
            .get_mut(local_due..local_due + chunk_due)
            .ok_or_else(|| CoreError::StateConflict {
                operation: "controller batch",
                detail: "flat finite flag buffer shorter than due count".to_owned(),
            })?;
        let chunk_dec = decisions_out
            .get_mut(local_base..local_base + count)
            .ok_or_else(|| CoreError::StateConflict {
                operation: "controller batch",
                detail: "decision buffer shorter than organism chunk".to_owned(),
            })?;
        if dual_carrier {
            view.sample_dual_batch_each(&queries[..count], |i, raw| {
                let due_slot = due_slots[i];
                let row_idx = idx_chunk[i] as usize;
                let organism = &rows[row_idx];
                let dec = &mut chunk_dec[i];
                if due_slot != NOT_DUE {
                    let d = due_slot as usize;
                    let dst = &mut chunk_in_f32[d * input_width..(d + 1) * input_width];
                    let base_arr: &mut [f32; SENSOR_WIDTH] = (&mut dst[..SENSOR_WIDTH])
                        .try_into()
                        .map_err(|_| CoreError::StateConflict {
                            operation: "controller batch",
                            detail: "flat input slice narrower than SENSOR_WIDTH".to_owned(),
                        })?;
                    let mut trail_f32 = [0.0_f32; 4];
                    let trail_grad = encode_dual_for_controller_f32_into(
                        rules,
                        organism,
                        raw,
                        from,
                        base_arr,
                        &mut trail_f32,
                        &mut dec.gradients,
                    )?;
                    if let Some(t) = trail_out.get_mut(local_base + i) {
                        *t = trail_grad;
                    }
                    finish_due_row(
                        dst,
                        &mut chunk_in_fin[d],
                        row_idx,
                        organism,
                        Some(trail_f32),
                    );
                    // Pass 2 overwrites `dec.held` for every evaluated organism.
                    dec.evaluated = true;
                } else {
                    let trail_grad = encode_dual_gradients_only_into(
                        rules,
                        organism,
                        raw,
                        from,
                        &mut dec.gradients,
                    )?;
                    if let Some(t) = trail_out.get_mut(local_base + i) {
                        *t = trail_grad;
                    }
                    dec.held.copy_active_from(&organism.held);
                    dec.evaluated = false;
                    decode_held_into(rules, organism, &organism.held, &mut dec.actions)?;
                }
                Ok(())
            })?;
        } else {
            view.sample_batch_each(&queries[..count], |i, raw| {
                let due_slot = due_slots[i];
                let row_idx = idx_chunk[i] as usize;
                let organism = &rows[row_idx];
                let dec = &mut chunk_dec[i];
                if due_slot != NOT_DUE {
                    let d = due_slot as usize;
                    let dst = &mut chunk_in_f32[d * input_width..(d + 1) * input_width];
                    let base_arr: &mut [f32; SENSOR_WIDTH] = (&mut dst[..SENSOR_WIDTH])
                        .try_into()
                        .map_err(|_| CoreError::StateConflict {
                            operation: "controller batch",
                            detail: "flat input slice narrower than SENSOR_WIDTH".to_owned(),
                        })?;
                    let base_finite = encode_for_controller_f32_checked_into(
                        rules,
                        organism,
                        raw,
                        from,
                        base_arr,
                        &mut dec.gradients,
                    )?;
                    if needs_expanded {
                        finish_due_row(dst, &mut chunk_in_fin[d], row_idx, organism, None);
                    } else {
                        chunk_in_fin[d] = u8::from(base_finite);
                    }
                    // Pass 2 overwrites `dec.held` for every evaluated organism.
                    dec.evaluated = true;
                } else {
                    encode_gradients_only_into(rules, organism, raw, from, &mut dec.gradients)?;
                    dec.held.copy_active_from(&organism.held);
                    dec.evaluated = false;
                    decode_held_into(rules, organism, &organism.held, &mut dec.actions)?;
                }
                Ok(())
            })?;
        }
        local_due += chunk_due;
    }
    Ok(parameters)
}

const PASS1_FUSED_BATCH: usize = 512;
static PASS1_ZERO_RESPONSE: [f64; RESPONSE_TERMS] = [0.0; RESPONSE_TERMS];

/// Per-worker reusable stack scratch for [`pass1_flat_f32_spatial_fused_accel`],
/// initialized lazily per Rayon work-stealing folder via
/// [`flife_core::pool::try_parallel_tasks_with_init`] instead of probing and
/// zeroing 36 KiB on every one of the 256 spatial macro-tiles.
struct Pass1FusedBuf<'p> {
    queries: [SensorQuery; PASS1_FUSED_BATCH],
    intrinsics: [Intrinsic; PASS1_FUSED_BATCH],
    responses: [&'p [f64; RESPONSE_TERMS]; PASS1_FUSED_BATCH],
    grads_scratch: [[f64; 2]; RESPONSE_TERMS],
}

impl Pass1FusedBuf<'_> {
    fn new() -> Self {
        Self {
            queries: [SensorQuery {
                position: [0.0, 0.0],
                scale: 0.0,
            }; PASS1_FUSED_BATCH],
            intrinsics: [Intrinsic {
                energy: 0.0,
                age_seconds: 0.0,
                velocity: [0.0, 0.0],
                energy_change_per_second: 0.0,
            }; PASS1_FUSED_BATCH],
            responses: [&PASS1_ZERO_RESPONSE; PASS1_FUSED_BATCH],
            grads_scratch: [[0.0_f64; 2]; RESPONSE_TERMS],
        }
    }
}

/// Plain-V1 all-due spatial Pass-1 kernel that fuses `motion_response ·
/// gradients` and maintenance bill terms `[ax, ay, sensor_cost,
/// controller_cost]` directly into 32-byte `meta_out` entries (carved from the
/// unused tail of `Scratch::compositions`), while staging 40-byte [`Intrinsic`]
/// records in the worker-local [`Pass1FusedBuf`] so `sample_batch_each` never
/// re-touches the 179 MB `rows` array and zero bytes of `Scratch::decisions`
/// are touched.
#[expect(
    clippy::too_many_arguments,
    reason = "plain-V1 spatial Pass-1 tile worker taking pre-split output buffers and worker scratch"
)]
fn pass1_flat_f32_spatial_fused_accel<'p>(
    rules: &'p Rules,
    population: &'p Population,
    ordered_slots: &[u32],
    view: &PyramidView<'_>,
    rows: &[Organism],
    from: Tick,
    row_indices: &[u32],
    in_f32: &mut [f32],
    in_finite: &mut [u8],
    jobs_out: &mut [FlatControllerJob<'p>],
    meta_out: &mut [[f64; 4]],
    buf: &mut Pass1FusedBuf<'p>,
) -> Result<u64, CoreError> {
    let step_seconds = rules.step.seconds_per_tick();
    let step_is_unit_pow2 =
        rules.step.numerator() == 1 && rules.step.denominator().is_power_of_two();
    let from_raw = from.get();
    let base_basal = step_seconds * rules.costs.coefficients().0;
    // Reuse one ~60 KiB sampler scratch across all 512-query chunks in this
    // spatial tile (leaf stack frame only, never nested across Rayon splits).
    let mut sample_scratch = flife_field::SampleBatchScratch::new();
    let mut parameters = 0_u64;

    for (chunk_idx, idx_chunk) in row_indices.chunks(PASS1_FUSED_BATCH).enumerate() {
        let count = idx_chunk.len();
        let local_base = chunk_idx * PASS1_FUSED_BATCH;
        let jobs_chunk = jobs_out
            .get_mut(local_base..local_base + count)
            .ok_or_else(|| CoreError::StateConflict {
                operation: "controller batch",
                detail: "flat job buffer shorter than organism chunk".to_owned(),
            })?;
        let chunk_meta = meta_out
            .get_mut(local_base..local_base + count)
            .ok_or_else(|| CoreError::StateConflict {
                operation: "controller batch",
                detail: "fused metadata buffer shorter than organism chunk".to_owned(),
            })?;
        for i in 0..count {
            let row_idx = idx_chunk[i] as usize;
            let organism = &rows[row_idx];
            let phys_slot = ordered_slots[row_idx] as usize;
            let Some((slot_id, genome, slot)) = population.id_genome_and_arena_at_slot(phys_slot)
            else {
                return Err(CoreError::StateConflict {
                    operation: "read genome",
                    detail: format!("{} slot mismatch or missing genome", organism.id),
                });
            };
            if slot_id != organism.id {
                return Err(CoreError::StateConflict {
                    operation: "read genome",
                    detail: format!("{} slot mismatch", organism.id),
                });
            }
            let arena_slot = slot.ok_or_else(|| CoreError::StateConflict {
                operation: "controller batch",
                detail: format!("{} holds no arena slot", organism.id),
            })?;
            parameters += genome.parameters().len() as u64;
            let controller = genome.controller(&rules.catalog, &rules.limits)?;
            let traits = genome.traits();
            let sensing_scale = traits.sensing_scale();
            // Defer maintenance-bill overflow via `NaN` so Stage 2 validates
            // it only if the organism survives Stage 1 chemistry (preserving
            // canonical stage precedence and avoiding needless Phase-3 aborts).
            let (sensor_cost, controller_cost) =
                match u32::try_from(controller.topology().parameter_count())
                    .ok()
                    .and_then(|parameters| {
                        rules
                            .costs
                            .bill_with_seconds_and_basal_multiplier(
                                step_seconds,
                                base_basal,
                                sensing_scale,
                                parameters,
                                true,
                                1.0,
                            )
                            .ok()
                    }) {
                    Some(bill) => (bill.sensor, bill.controller),
                    None => (f64::NAN, f64::NAN),
                };
            buf.queries[i] = SensorQuery {
                position: organism.position,
                scale: sensing_scale,
            };
            let age_secs = if step_is_unit_pow2 && from_raw >= organism.birth_tick.get() {
                ((from_raw - organism.birth_tick.get()) as f64) * step_seconds
            } else {
                age_seconds(organism.birth_tick, from, rules.step)?
            };
            buf.intrinsics[i] = Intrinsic {
                energy: organism.energy,
                age_seconds: age_secs,
                velocity: organism.velocity,
                energy_change_per_second: organism.energy_change_rate,
            };
            buf.responses[i] = traits.motion_response();
            chunk_meta[i][2] = sensor_cost;
            chunk_meta[i][3] = controller_cost;
            jobs_chunk[i] = FlatControllerJob {
                genome: organism.genome,
                slot: arena_slot,
                controller,
            };
        }
        let chunk_in_f32 = in_f32
            .get_mut(local_base * SENSOR_WIDTH..(local_base + count) * SENSOR_WIDTH)
            .ok_or_else(|| CoreError::StateConflict {
                operation: "controller batch",
                detail: "flat input buffer shorter than organism chunk".to_owned(),
            })?;
        let chunk_in_fin = in_finite
            .get_mut(local_base..local_base + count)
            .ok_or_else(|| CoreError::StateConflict {
                operation: "controller batch",
                detail: "flat finite flag buffer shorter than organism chunk".to_owned(),
            })?;
        let Pass1FusedBuf {
            queries,
            intrinsics,
            responses,
            grads_scratch,
        } = buf;
        view.sample_batch_each_with_scratch(&queries[..count], &mut sample_scratch, |i, raw| {
            let dst = &mut chunk_in_f32[i * SENSOR_WIDTH..(i + 1) * SENSOR_WIDTH];
            let base_arr: &mut [f32; SENSOR_WIDTH] =
                dst.try_into().map_err(|_| CoreError::StateConflict {
                    operation: "controller batch",
                    detail: "flat input slice narrower than SENSOR_WIDTH".to_owned(),
                })?;
            let (accel_sum, base_finite) = encode_for_controller_f32_checked_with_accel_into(
                rules,
                &intrinsics[i],
                raw,
                responses[i],
                grads_scratch,
                base_arr,
            )?;
            chunk_in_fin[i] = u8::from(base_finite);
            chunk_meta[i][0] = accel_sum[0];
            chunk_meta[i][1] = accel_sum[1];
            Ok(())
        })?;
    }
    Ok(parameters)
}

struct SpatialSubSpec {
    start: usize,
    len: usize,
    due_offset: usize,
    due_count: usize,
}

/// Lightweight parallel Pass-1 replacement for GPU-resident fused plain-V1
/// sensing (`ControllerBackend::stage_fused_sensed_keys_v1`): packs compact
/// `'static` controller keys, per-tick dynamic state, and precomputed
/// maintenance bill costs without constructing `ReferenceController`, calling
/// `bill_with_seconds_and_basal_multiplier` on the common exponent-1 path, or
/// touching `motion_response` / field planes / `flat_inputs_f32`.
#[expect(
    clippy::too_many_arguments,
    reason = "packs per-tile compact keys, dynamic state, and maintenance costs in one pass"
)]
fn pack_fused_sensed_spatial_tile(
    rules: &Rules,
    population: &Population,
    ordered_slots: &[u32],
    rows: &[Organism],
    from: Tick,
    topo_ctrl_cost: &[f64],
    row_indices: &[u32],
    keys_out: &mut [SensedControllerKey],
    dynamic_out: &mut [SensedOrganismDynamic],
    meta_out: &mut [[f64; 4]],
) -> Result<(), CoreError> {
    let step_seconds = rules.step.seconds_per_tick();
    let step_is_unit_pow2 =
        rules.step.numerator() == 1 && rules.step.denominator().is_power_of_two();
    let from_raw = from.get();
    let (c_basal, c_sensor, s_unit, s_exp, _) = rules.costs.coefficients();
    let base_basal = step_seconds * c_basal;
    let basal_ok = flife_core::numerics::is_finite_nonneg(base_basal);
    let exp_is_one = s_exp.to_bits() == 1.0_f64.to_bits();
    let exp_is_zero = s_exp == 0.0;
    let unit_is_one = s_unit.to_bits() == 1.0_f64.to_bits();
    let compact_dense = population.is_compact_dense();

    for (i, &row_u32) in row_indices.iter().enumerate() {
        let row_idx = row_u32 as usize;
        let organism = &rows[row_idx];
        let phys_slot = if compact_dense {
            row_idx
        } else {
            ordered_slots[row_idx] as usize
        };
        let Some((slot_id, slot, sensing_scale)) =
            population.id_arena_and_sensing_scale_at_slot(phys_slot)
        else {
            return Err(CoreError::StateConflict {
                operation: "read genome",
                detail: format!("{} slot mismatch or missing genome", organism.id),
            });
        };
        if slot_id != organism.id {
            return Err(CoreError::StateConflict {
                operation: "read genome",
                detail: format!("{} slot mismatch", organism.id),
            });
        }
        let arena_slot = slot.ok_or_else(|| CoreError::StateConflict {
            operation: "controller batch",
            detail: format!("{} holds no arena slot", organism.id),
        })?;
        let topo_idx = arena_slot.topology() as usize;
        let (sensor_cost, controller_cost) = if let Some(&ctrl_cost) = topo_ctrl_cost.get(topo_idx)
            && basal_ok
            && ctrl_cost.is_finite()
            && (exp_is_one || exp_is_zero)
            && flife_core::numerics::is_finite_positive(sensing_scale)
        {
            let factor = if exp_is_one {
                if unit_is_one {
                    sensing_scale
                } else {
                    sensing_scale / s_unit
                }
            } else {
                1.0
            };
            let sensor = step_seconds * (c_sensor * factor);
            if factor.is_finite()
                && flife_core::numerics::is_finite_nonneg(sensor)
                && (base_basal + sensor + ctrl_cost).is_finite()
            {
                (sensor, ctrl_cost)
            } else {
                (f64::NAN, f64::NAN)
            }
        } else {
            let Some((_, genome, _)) = population.id_genome_and_arena_at_slot(phys_slot) else {
                return Err(CoreError::StateConflict {
                    operation: "read genome",
                    detail: format!("{} missing genome", organism.id),
                });
            };
            let controller = genome.controller(&rules.catalog, &rules.limits)?;
            match u32::try_from(controller.topology().parameter_count())
                .ok()
                .and_then(|parameters| {
                    rules
                        .costs
                        .bill_with_seconds_and_basal_multiplier(
                            step_seconds,
                            base_basal,
                            sensing_scale,
                            parameters,
                            true,
                            1.0,
                        )
                        .ok()
                }) {
                Some(bill) => (bill.sensor, bill.controller),
                None => (f64::NAN, f64::NAN),
            }
        };
        let age_secs = if step_is_unit_pow2 && from_raw >= organism.birth_tick.get() {
            ((from_raw - organism.birth_tick.get()) as f64) * step_seconds
        } else {
            age_seconds(organism.birth_tick, from, rules.step)?
        };
        keys_out[i] = SensedControllerKey {
            genome: organism.genome,
            slot: arena_slot,
        };
        dynamic_out[i] = SensedOrganismDynamic {
            position: organism.position,
            velocity: organism.velocity,
            energy: organism.energy,
            age_seconds: age_secs,
            energy_change_per_second: organism.energy_change_rate,
        };
        meta_out[i][2] = sensor_cost;
        meta_out[i][3] = controller_cost;
    }
    Ok(())
}

/// Build spatial tile subdivision specs from [`SpatialPartition`] so heavily
/// clustered tiles are split while normal tiles stay whole.
fn build_spatial_sub_specs(
    rules: &Rules,
    rows: &[Organism],
    to: Tick,
    worker_budget: usize,
    spatial_rows: &[u32],
    tile_offsets: &[usize; SPATIAL_TILES + 1],
    partition: &SpatialPartition,
) -> Vec<SpatialSubSpec> {
    let max_sub_tile = rows
        .len()
        .div_ceil(worker_budget.saturating_mul(4))
        .max(MINIMUM_ROWS_PER_LANE);
    let mut sub_specs: Vec<SpatialSubSpec> = Vec::with_capacity(SPATIAL_TILES);
    let mut due_cursor = 0_usize;
    let all_due_interval = rules.interval == 1;
    for t in 0..SPATIAL_TILES {
        let count = partition.tile_counts[t];
        if count == 0 {
            continue;
        }
        let base = tile_offsets[t];
        if count <= max_sub_tile {
            sub_specs.push(SpatialSubSpec {
                start: base,
                len: count,
                due_offset: due_cursor,
                due_count: partition.tile_due[t],
            });
            due_cursor += partition.tile_due[t];
        } else {
            let mut off = 0_usize;
            while off < count {
                let sub_len = (count - off).min(max_sub_tile);
                let sub_due = if all_due_interval {
                    sub_len
                } else {
                    spatial_rows[base + off..base + off + sub_len]
                        .iter()
                        .filter(|&&r| due(rules, &rows[r as usize], to))
                        .count()
                };
                sub_specs.push(SpatialSubSpec {
                    start: base + off,
                    len: sub_len,
                    due_offset: due_cursor,
                    due_count: sub_due,
                });
                due_cursor += sub_due;
                off += sub_len;
            }
        }
    }
    sub_specs
}

/// Pack each spatially-ordered organism's `0..=4` granted packet cell indices
/// (`cells_out`, 4 `u32`/row) and granted energies (`grants_out`, 4 `f64`/row)
/// directly from `by_demand` + `granted` without touching `observed` or
/// `population.genomes`. Returns `false` if any organism has `> 4` packets, an
/// out-of-bounds cell, or a non-finite/negative grant so the caller falls back
/// cleanly to CPU chemistry.
fn pack_fused_chem_cells_spatial(
    spatial_rows: &[u32],
    sub_specs: &[SpatialSubSpec],
    grants_src: (&Bins, &[GrantPacket]),
    total_cells: usize,
    workers: usize,
    cells_out: &mut [u32],
    grants_out: &mut [[f64; 4]],
) -> bool {
    let (by_demand, granted) = grants_src;
    let n = spatial_rows.len();
    if n == 0
        || total_cells >= (u32::MAX as usize)
        || cells_out.len() != n.saturating_mul(FUSED_CHEMISTRY_CELL_WORDS)
        || grants_out.len() != n
    {
        return false;
    }
    struct PackChemTile<'a> {
        row_indices: &'a [u32],
        cells: &'a mut [u32],
        grants: &'a mut [[f64; 4]],
    }
    let mut tiles: Vec<PackChemTile<'_>> = Vec::with_capacity(sub_specs.len());
    let mut rem_cells = cells_out;
    let mut rem_grants = grants_out;
    for spec in sub_specs {
        let Some((my_cells, next_cells)) =
            rem_cells.split_at_mut_checked(spec.len * FUSED_CHEMISTRY_CELL_WORDS)
        else {
            return false;
        };
        rem_cells = next_cells;
        let Some((my_grants, next_grants)) = rem_grants.split_at_mut_checked(spec.len) else {
            return false;
        };
        rem_grants = next_grants;
        tiles.push(PackChemTile {
            row_indices: &spatial_rows[spec.start..spec.start + spec.len],
            cells: my_cells,
            grants: my_grants,
        });
    }
    if !rem_cells.is_empty() || !rem_grants.is_empty() {
        return false;
    }
    #[cold]
    #[inline(never)]
    fn pack_err() -> CoreError {
        CoreError::StateConflict {
            operation: "pack fused chemistry cells",
            detail: String::new(),
        }
    }
    flife_core::pool::try_parallel_tasks(
        workers,
        "pack fused chemistry cells",
        &mut tiles,
        |_, tile| {
            let cells_chunks = tile.cells.as_chunks_mut::<FUSED_CHEMISTRY_CELL_WORDS>().0;
            for ((&row_u32, c_dst), g_dst) in tile
                .row_indices
                .iter()
                .zip(cells_chunks.iter_mut())
                .zip(tile.grants.iter_mut())
            {
                let bucket = by_demand.bucket(row_u32 as usize);
                if let &[at0, at1, at2, at3] = bucket {
                    let Some(p0) = granted.get(at0 as usize) else {
                        return Err(pack_err());
                    };
                    let Some(p1) = granted.get(at1 as usize) else {
                        return Err(pack_err());
                    };
                    let Some(p2) = granted.get(at2 as usize) else {
                        return Err(pack_err());
                    };
                    let Some(p3) = granted.get(at3 as usize) else {
                        return Err(pack_err());
                    };
                    if p0.cell >= total_cells
                        || p1.cell >= total_cells
                        || p2.cell >= total_cells
                        || p3.cell >= total_cells
                        || !flife_core::numerics::is_finite_nonneg(p0.granted)
                        || !flife_core::numerics::is_finite_nonneg(p1.granted)
                        || !flife_core::numerics::is_finite_nonneg(p2.granted)
                        || !flife_core::numerics::is_finite_nonneg(p3.granted)
                    {
                        return Err(pack_err());
                    }
                    #[expect(
                        clippy::cast_possible_truncation,
                        reason = "p.cell < total_cells < u32::MAX verified above"
                    )]
                    {
                        *c_dst = [
                            p0.cell as u32,
                            p1.cell as u32,
                            p2.cell as u32,
                            p3.cell as u32,
                        ];
                    }
                    *g_dst = [p0.granted, p1.granted, p2.granted, p3.granted];
                } else if bucket.len() < 4 {
                    let mut c4 = [FUSED_CHEMISTRY_SKIP_CELL; 4];
                    let mut g4 = [0.0_f64; 4];
                    for (k, &at) in bucket.iter().enumerate() {
                        let Some(p) = granted.get(at as usize) else {
                            return Err(pack_err());
                        };
                        if p.cell >= total_cells
                            || !flife_core::numerics::is_finite_nonneg(p.granted)
                        {
                            return Err(pack_err());
                        }
                        #[expect(
                            clippy::cast_possible_truncation,
                            reason = "p.cell < total_cells < u32::MAX verified above"
                        )]
                        {
                            c4[k] = p.cell as u32;
                        }
                        g4[k] = p.granted;
                    }
                    *c_dst = c4;
                    *g_dst = g4;
                } else {
                    return Err(pack_err());
                }
            }
            Ok(())
        },
    )
    .is_ok()
}

/// Reserve/pack `fused.keys`, `fused.dynamic`, and maintenance-cost metadata
/// (`meta_all` in the unused tail of `ov.compositions`) across `pack_workers`.
#[expect(
    clippy::too_many_arguments,
    reason = "shared fused key/dynamic/cost packer used both overlapped with field upload and directly"
)]
fn pack_fused_sensed_inputs(
    rules: &Rules,
    population: &Population,
    ordered_slots: &[u32],
    rows: &[Organism],
    from: Tick,
    spatial_rows: &[u32],
    sub_specs: &[SpatialSubSpec],
    comp_prefix: usize,
    meta_slots: usize,
    pack_workers: usize,
    flat_inputs_f32: &mut Vec<f32>,
    flat_inputs_finite: &mut Vec<u8>,
    fused: &mut FusedScratch,
    compositions: &mut Vec<[f64; CHANNELS]>,
) -> Result<(), CoreError> {
    let n = rows.len();
    if fused.keys.capacity() < n
        || fused.dynamic.capacity() < n
        || fused.accel.capacity() < n
        || fused.valid.capacity() < n
    {
        *flat_inputs_f32 = Vec::new();
        *flat_inputs_finite = Vec::new();
    }
    let keys_extra = n.saturating_sub(fused.keys.len());
    reserve_for(&mut fused.keys, keys_extra, "fused sensed controller keys")?;
    set_len_reuse(&mut fused.keys, n, SensedControllerKey::default());
    let dyn_extra = n.saturating_sub(fused.dynamic.len());
    reserve_for(&mut fused.dynamic, dyn_extra, "fused sensed dynamic state")?;
    set_len_reuse(&mut fused.dynamic, n, SensedOrganismDynamic::default());
    let accel_extra = n.saturating_sub(fused.accel.len());
    reserve_for(&mut fused.accel, accel_extra, "fused sensed accelerations")?;
    set_len_reuse(&mut fused.accel, n, [0.0, 0.0]);
    let valid_extra = n.saturating_sub(fused.valid.len());
    reserve_for(&mut fused.valid, valid_extra, "fused sensed valid flags")?;
    set_len_reuse(&mut fused.valid, n, 0_u8);

    // Precompute exact per-topology controller maintenance costs once per tick.
    let (_, _, _, _, c_neural) = rules.costs.coefficients();
    let topo_ctrl_cost: Vec<f64> = rules
        .catalog
        .ids()
        .map(|topo_id| {
            rules
                .catalog
                .topology(topo_id)
                .and_then(|topo| u32::try_from(topo.parameter_count()).ok())
                .map_or(f64::NAN, |params| {
                    let cost = c_neural * f64::from(params);
                    if flife_core::numerics::is_finite_nonneg(cost) {
                        cost
                    } else {
                        f64::NAN
                    }
                })
        })
        .collect();

    set_len_reuse(compositions, comp_prefix + meta_slots, [0.0; CHANNELS]);
    let (_, meta_tail) = compositions.split_at_mut(comp_prefix);
    let meta_all = &mut meta_tail.as_flattened_mut().as_chunks_mut::<4>().0[..n];

    struct PackTile<'a> {
        row_indices: &'a [u32],
        keys: &'a mut [SensedControllerKey],
        dynamic: &'a mut [SensedOrganismDynamic],
        meta: &'a mut [[f64; 4]],
    }
    let mut pack_tiles: Vec<PackTile<'_>> = Vec::with_capacity(sub_specs.len());
    let mut rem_keys = fused.keys.as_mut_slice();
    let mut rem_dyn = fused.dynamic.as_mut_slice();
    let mut rem_meta = &mut *meta_all;
    for spec in sub_specs {
        let (my_keys, next_keys) = rem_keys.split_at_mut(spec.len);
        rem_keys = next_keys;
        let (my_dyn, next_dyn) = rem_dyn.split_at_mut(spec.len);
        rem_dyn = next_dyn;
        let (my_meta, next_meta) = rem_meta.split_at_mut(spec.len);
        rem_meta = next_meta;
        pack_tiles.push(PackTile {
            row_indices: &spatial_rows[spec.start..spec.start + spec.len],
            keys: my_keys,
            dynamic: my_dyn,
            meta: my_meta,
        });
    }
    flife_core::pool::try_parallel_tasks(
        pack_workers,
        "pack fused sensed inputs",
        &mut pack_tiles,
        |_, tile| {
            pack_fused_sensed_spatial_tile(
                rules,
                population,
                ordered_slots,
                rows,
                from,
                &topo_ctrl_cost,
                tile.row_indices,
                tile.keys,
                tile.dynamic,
                tile.meta,
            )
        },
    )
}

/// GPU-resident zero-Pass-1 plain-V1 execution path: chains Metal sensor
/// pyramid, bilinear sensing, F32 controller-input encoding, F64 motion
/// acceleration, and controller evaluation inside one command buffer
/// overlapped with read-only CPU Phase 5 uptake (and either GPU chemistry dot
/// products overlapped with Phase 9 `apply_grants_on`, or CPU fused chemistry),
/// skipping CPU `pyramid.build_on`, `flat_inputs_f32`, and per-tick
/// `SensedControllerJob` allocations on steady-state ticks.
///
/// Returns `Ok(None)` when the backend cleanly declines staging (e.g., tight
/// `BackendBudget`), leaving state ready for the Wave-24 CPU Pass-1 fallback.
#[expect(
    clippy::too_many_arguments,
    clippy::too_many_lines,
    reason = "end-to-end zero-Pass-1 fused GPU sensing+controller+chemistry overlap with exact lazy-pyramid deferral recovery"
)]
fn try_decide_fused_sensed_v1(
    rules: &Rules,
    population: &Population,
    ordered_slots: &[u32],
    pyramid: &mut SensorPyramid,
    pyramid_built: &mut bool,
    pyramid_workers: usize,
    observed: &mut FieldState,
    rows: &[Organism],
    [from, to]: [Tick; 2],
    decisions: &mut [Decision],
    spatial_rows: &[u32],
    row_to_spatial: &[u32],
    spatial_tile_offsets: &[usize; SPATIAL_TILES + 1],
    sub_specs: &[SpatialSubSpec],
    comp_prefix: usize,
    meta_slots: usize,
    pre_packed: bool,
    lanes: &mut [DecisionLane],
    device: &mut dyn ControllerBackend,
    flat_inputs_f32: &mut Vec<f32>,
    flat_inputs_finite: &mut Vec<u8>,
    flat_outputs: &mut FlatOutputs,
    fused: &mut FusedScratch,
    ov: &mut OverlapPhase56<'_>,
) -> Result<Option<Batched>, CoreError> {
    let worker_budget = lanes.len().max(1);
    let n = rows.len();

    if !pre_packed {
        pack_fused_sensed_inputs(
            rules,
            population,
            ordered_slots,
            rows,
            from,
            spatial_rows,
            sub_specs,
            comp_prefix,
            meta_slots,
            worker_budget,
            flat_inputs_f32,
            flat_inputs_finite,
            fused,
            ov.compositions,
        )?;
    }

    let topology_parameters: Vec<u64> = rules
        .catalog
        .ids()
        .map(|id| {
            rules
                .catalog
                .topology(id)
                .map_or(0, |topology| topology.parameter_count() as u64)
        })
        .collect();
    let parameters = fused.keys[..n].iter().try_fold(0_u64, |sum, key| {
        topology_parameters
            .get(key.slot.topology() as usize)
            .map(|count| sum + count)
            .ok_or_else(|| CoreError::StateConflict {
                operation: "count evaluated parameters",
                detail: format!("{} has no catalogued topology", key.genome),
            })
    })?;

    let (chem_comps, meta_tail) = ov.compositions.split_at_mut(comp_prefix);
    let meta_all = &mut meta_tail.as_flattened_mut().as_chunks_mut::<4>().0[..n];

    let total_cells = observed.energy().len();
    let use_gpu_chem = device.supports_fused_chemistry_dots_v1()
        && !rules.v2.affinity_rotation_enabled()
        && rules.limits.affinity_norm() <= rules.chemistry.affinity_norm_limit()
        && rules.exchange.is_grid_cic()
        && observed.carrier0_moments_count() == CHANNELS
        && total_cells < (u32::MAX as usize);
    if use_gpu_chem {
        let cell_words = n
            .checked_mul(FUSED_CHEMISTRY_CELL_WORDS)
            .ok_or(CoreError::Overflow {
                quantity: "fused chemistry cells",
            })?;
        let dot_words = n
            .checked_mul(FUSED_CHEMISTRY_DOT_WORDS)
            .ok_or(CoreError::Overflow {
                quantity: "fused chemistry dots",
            })?;
        if fused.chem_cells.capacity() < cell_words
            || fused.chem_grants.capacity() < n
            || fused.chem_dots_words.capacity() < dot_words
        {
            *flat_inputs_f32 = Vec::new();
            *flat_inputs_finite = Vec::new();
        }
        let cells_extra = cell_words.saturating_sub(fused.chem_cells.len());
        reserve_for(&mut fused.chem_cells, cells_extra, "fused chemistry cells")?;
        set_len_reuse(&mut fused.chem_cells, cell_words, FUSED_CHEMISTRY_SKIP_CELL);
        let grants_extra = n.saturating_sub(fused.chem_grants.len());
        reserve_for(
            &mut fused.chem_grants,
            grants_extra,
            "fused chemistry grants",
        )?;
        set_len_reuse(&mut fused.chem_grants, n, [0.0; 4]);
        let dots_extra = dot_words.saturating_sub(fused.chem_dots_words.len());
        reserve_for(
            &mut fused.chem_dots_words,
            dots_extra,
            "fused chemistry dots",
        )?;
        set_len_reuse(&mut fused.chem_dots_words, dot_words, 0_u32);
    }

    let resolve_job = |s_idx: usize| -> Result<SensedControllerJob<'_>, CoreError> {
        let row_idx = spatial_rows[s_idx] as usize;
        let organism = &rows[row_idx];
        let phys_slot = ordered_slots[row_idx] as usize;
        let Some((slot_id, genome, slot)) = population.id_genome_and_arena_at_slot(phys_slot)
        else {
            return Err(CoreError::StateConflict {
                operation: "read genome",
                detail: format!("{} slot mismatch or missing genome", organism.id),
            });
        };
        if slot_id != organism.id {
            return Err(CoreError::StateConflict {
                operation: "read genome",
                detail: format!("{} slot mismatch", organism.id),
            });
        }
        let arena_slot = slot.ok_or_else(|| CoreError::StateConflict {
            operation: "controller batch",
            detail: format!("{} holds no arena slot", organism.id),
        })?;
        let controller = genome.controller(&rules.catalog, &rules.limits)?;
        let traits = genome.traits();
        Ok(SensedControllerJob {
            genome: organism.genome,
            slot: arena_slot,
            controller,
            sensing_scale: traits.sensing_scale(),
            motion_response: traits.motion_response(),
            affinity: traits.affinity(),
        })
    };

    let mut chem_packed_ok = false;
    let eval_res = {
        let observed_ro: &FieldState = &*observed;
        let fused_field = FusedSensorField {
            grid_width: rules.grid.cells_x(),
            grid_height: rules.grid.cells_y(),
            world_width: rules.grid.world_width(),
            world_height: rules.grid.world_height(),
            levels: pyramid.levels(),
            scales: rules.scales,
            field_f32: observed_ro.as_slice(),
        };
        match device.stage_fused_sensed_keys_v1(
            &fused_field,
            fused.keys.as_slice(),
            fused.dynamic.as_slice(),
            flat_outputs,
            &resolve_job,
        ) {
            Ok(false) => return Ok(None),
            Ok(true) => {}
            Err(error) => {
                flat_outputs.clear();
                ov.reset_for_fallback();
                return Ok(Some(Batched::Device(error)));
            }
        }

        let sensed_dyn_ref: &[SensedOrganismDynamic] = fused.dynamic.as_slice();
        let sensed_accel_mut = fused.accel.as_mut_slice();
        let sensed_valid_mut = fused.valid.as_mut_slice();
        let chem_cells_mut = fused.chem_cells.as_mut_slice();
        let chem_grants_mut = fused.chem_grants.as_mut_slice();
        let demands = &mut *ov.demands;
        let grants = &mut *ov.grants;
        let by_demand = &mut *ov.by_demand;
        let packet_compositions = &mut *ov.packet_compositions;
        let spatial_uptake = &mut *ov.spatial_uptake;
        let uptake_result = &mut ov.uptake_result;
        let fused_chem_done = &mut ov.fused_chem_done;

        let (eval_res, ()) = match flife_core::pool::overlap_off_cpu(
            worker_budget,
            "overlap fused sensors+controllers and phase 5-6",
            || {
                device.finish_staged_fused_sensed_keys_v1(
                    &fused_field,
                    sensed_dyn_ref,
                    flat_outputs,
                    sensed_accel_mut,
                    sensed_valid_mut,
                )
            },
            |cpu_workers| {
                if use_gpu_chem {
                    let rule = RequestRule {
                        step: rules.step,
                        capacity_per_second: rules.uptake_capacity,
                        half_saturation_density: rules.half_saturation,
                    };
                    let uptake_res = demands_on_lanes(
                        observed_ro,
                        &rule,
                        rules.exchange,
                        rows,
                        demands,
                        lanes,
                        cpu_workers,
                    )
                    .and_then(|()| {
                        resolve_uptake_packets_with_by_demand_on_workers(
                            observed_ro,
                            rules.exchange,
                            demands,
                            grants,
                            by_demand,
                            cpu_workers,
                        )
                    });
                    let uptake_ok = uptake_res.is_ok();
                    *uptake_result = Some(uptake_res);
                    if uptake_ok && !row_to_spatial.is_empty() {
                        chem_packed_ok = pack_fused_chem_cells_spatial(
                            spatial_rows,
                            sub_specs,
                            (by_demand, grants.packets()),
                            total_cells,
                            cpu_workers,
                            chem_cells_mut,
                            chem_grants_mut,
                        );
                    }
                } else {
                    run_overlapped_phase56_readonly(
                        rules,
                        population,
                        observed_ro,
                        rows,
                        spatial_rows,
                        row_to_spatial,
                        spatial_tile_offsets,
                        lanes,
                        cpu_workers,
                        demands,
                        grants,
                        by_demand,
                        chem_comps,
                        packet_compositions,
                        spatial_uptake,
                        uptake_result,
                        fused_chem_done,
                    );
                }
            },
        ) {
            Ok(pair) => pair,
            Err(error) => {
                flat_outputs.clear();
                ov.reset_for_fallback();
                return Err(error);
            }
        };
        eval_res
    };

    if let Err(error) = eval_res {
        flat_outputs.clear();
        ov.reset_for_fallback();
        return Ok(Some(Batched::Device(error)));
    }
    let mut device_nanoseconds = device.last_device_nanoseconds();
    if flat_outputs.valid.len() != n
        || flat_outputs.output_width != ACTION_WIDTH
        || flat_outputs.values.len() != n.saturating_mul(ACTION_WIDTH)
    {
        let mismatch = CoreError::StateConflict {
            operation: "batch fused controllers",
            detail: format!(
                "backend returned {} valid flags and {} values (width {}), expected {n} x {ACTION_WIDTH}",
                flat_outputs.valid.len(),
                flat_outputs.values.len(),
                flat_outputs.output_width,
            ),
        };
        flat_outputs.clear();
        ov.reset_for_fallback();
        return Ok(Some(Batched::Device(mismatch)));
    }

    if !ov.uptake_result.as_ref().is_some_and(Result::is_ok) {
        ov.reset_for_fallback();
        return Err(CoreError::StateConflict {
            operation: "fused sensed phase 5-6 overlap",
            detail: "overlapped uptake did not complete; retrying canonical decide".to_owned(),
        });
    }

    let sensor_deferred = fused.valid.iter().filter(|&&v| v == 0).count();
    let ctrl_deferred = flat_outputs.valid.iter().filter(|&&v| v == 0).count();
    let dt = rules.step.seconds_per_tick();
    let count_u64 = |value: usize| u64::try_from(value).unwrap_or(u64::MAX);

    // With no deferred row, the paths below may leave the raw outputs undecoded
    // until settlement. `observed` is still untouched here, so a bad batch can
    // be dropped and the tick rerun on the reference.
    if ctrl_deferred == 0
        && rules.decoding.can_decode_v1_finite_f32_for_dt(dt)
        && let Err(error) = check_flat_v1_batch_finite(
            row_to_spatial,
            flat_outputs.values.as_slice(),
            worker_budget,
        )
    {
        flat_outputs.clear();
        ov.reset_for_fallback();
        return Ok(Some(Batched::Device(error)));
    }

    // Steady-state GPU chemistry dots overlapped with Phase 9 `apply_grants_on`
    // (Overlap #3): zero CPU genome/field chemistry reads and zero `spatial_uptake`
    // staging. `observed` is mutated ONLY here after zero sensor/controller
    // deferrals are confirmed.
    if use_gpu_chem
        && chem_packed_ok
        && sensor_deferred == 0
        && ctrl_deferred == 0
        && rules.decoding.can_decode_v1_finite_f32_for_dt(dt)
    {
        let chem_cells_ref = fused.chem_cells.as_slice();
        let chem_dots_mut = fused.chem_dots_words.as_mut_slice();
        let can_apply = ov.can_apply_grants;
        let grants_mut: &mut Grants = ov.grants;
        let mut applied_now = false;
        let (dots_res, ()) = match flife_core::pool::overlap_off_cpu(
            worker_budget,
            "overlap fused chemistry dots and apply_grants",
            || device.run_fused_chemistry_dots_v1(chem_cells_ref, chem_dots_mut),
            |cpu_workers| {
                if can_apply {
                    applied_now = apply_grants_on(observed, grants_mut, cpu_workers).is_ok();
                }
            },
        ) {
            Ok(pair) => pair,
            Err(error) => {
                ov.grants_applied = applied_now;
                if applied_now {
                    return Ok(Some(Batched::Fatal(error)));
                }
                ov.reset_for_fallback();
                return Err(error);
            }
        };
        ov.grants_applied = applied_now;
        match dots_res {
            Ok(true) => {
                device_nanoseconds =
                    device_nanoseconds.saturating_add(device.last_device_nanoseconds());
                let can_fuse_all_stages = ov.run_fused_chem
                    && ov.watch_organism.is_none()
                    && !ov.settle_tiles.is_empty()
                    && n >= 1_024
                    && worker_budget > 1
                    && rules.v2.feature_bitmask() == 0
                    && rules.contact.is_none()
                    && rules.recurrent_state_width == 0
                    && !rules.variant.decides_from_zero()
                    && matches!(rules.exchange, ExchangeKernel::GridCicV1)
                    && flat_outputs.output_width == ACTION_WIDTH
                    && flat_outputs.values.len() == n.saturating_mul(ACTION_WIDTH);
                if can_fuse_all_stages {
                    match gather_and_settle_stage1to5_split_gpu_dots_fused(
                        rules,
                        from,
                        rows,
                        row_to_spatial,
                        fused.chem_cells.as_slice(),
                        fused.chem_grants.as_slice(),
                        fused.chem_dots_words.as_slice(),
                        meta_all,
                        fused.accel.as_slice(),
                        flat_outputs.values.as_slice(),
                        ov.working,
                        ov.settle_tiles,
                        worker_budget,
                    ) {
                        Ok(FusedSettledStages {
                            active_tiles,
                            intents: settled_intents,
                            fates: split_fates,
                        }) if active_tiles > 0 => {
                            ov.fused_chem_done = true;
                            ov.working_spatial = true;
                            ov.working_result = Some(Ok(()));
                            ov.pre_settled_tiles = active_tiles;
                            ov.fully_settled_tiles = active_tiles;
                            ov.settled_intents = settled_intents;
                            ov.settled_fates = Some(split_fates);
                            ov.fused_accel_prefix = Some(comp_prefix);
                            ov.fused_flat_held = true;
                            return Ok(Some(Batched::Done {
                                batched: count_u64(n),
                                deferred: 0,
                                parameters,
                                device_nanoseconds,
                            }));
                        }
                        Ok(_) => {
                            let err = CoreError::StateConflict {
                                operation: "fused sensed settle stages 1-5",
                                detail: "fused settle did not complete; retrying canonical decide"
                                    .to_owned(),
                            };
                            if ov.grants_applied {
                                return Ok(Some(Batched::Fatal(err)));
                            }
                            ov.reset_for_fallback();
                            return Err(err);
                        }
                        Err(err) => {
                            if ov.grants_applied
                                || matches!(err, CoreError::NumericalInvalid { .. })
                            {
                                return Ok(Some(Batched::Fatal(err)));
                            }
                            ov.reset_for_fallback();
                            return Err(err);
                        }
                    }
                }
                match gather_and_pre_settle_stage123_fused(
                    rules,
                    rows,
                    (
                        row_to_spatial,
                        PrecomputedChemistry::GpuDots {
                            cells: fused.chem_cells.as_slice(),
                            grants: fused.chem_grants.as_slice(),
                            dots_words: fused.chem_dots_words.as_slice(),
                        },
                    ),
                    (meta_all, Some(fused.accel.as_slice())),
                    ov.working,
                    ov.settle_tiles,
                    worker_budget,
                ) {
                    Ok(active_tiles) if active_tiles > 0 => {
                        ov.fused_chem_done = true;
                        ov.working_spatial = true;
                        ov.working_result = Some(Ok(()));
                        ov.pre_settled_tiles = active_tiles;
                        ov.fused_accel_prefix = Some(comp_prefix);
                        ov.fused_flat_held = true;
                        return Ok(Some(Batched::Done {
                            batched: count_u64(n),
                            deferred: 0,
                            parameters,
                            device_nanoseconds,
                        }));
                    }
                    Ok(_) => {
                        let err = CoreError::StateConflict {
                            operation: "fused sensed pre-settle stages 1-3",
                            detail: "pre-settle did not complete; retrying canonical decide"
                                .to_owned(),
                        };
                        if ov.grants_applied {
                            return Ok(Some(Batched::Fatal(err)));
                        }
                        ov.reset_for_fallback();
                        return Err(err);
                    }
                    Err(err) => {
                        if ov.grants_applied {
                            return Ok(Some(Batched::Fatal(err)));
                        }
                        ov.reset_for_fallback();
                        return Err(err);
                    }
                }
            }
            Ok(false) => {
                if ov.grants_applied {
                    return Ok(Some(Batched::Fatal(CoreError::StateConflict {
                        operation: "fused chemistry dots",
                        detail: "backend declined fused chemistry after grants were applied"
                            .to_owned(),
                    })));
                }
            }
            Err(error) => {
                if ov.grants_applied {
                    return Ok(Some(Batched::Fatal(error)));
                }
                flat_outputs.clear();
                ov.reset_for_fallback();
                return Ok(Some(Batched::Device(error)));
            }
        }
    }

    // Fallback or non-GPU-chemistry path (`observed` is guaranteed untouched):
    // settle CPU spatial chemistry if it was deferred for GPU dots.
    if use_gpu_chem && !ov.fused_chem_done {
        ov.fused_chem_done = spatial_chemistry_prepass_fused_slice(
            rules,
            population,
            &*observed,
            (ov.by_demand, ov.grants.packets(), ov.grants.bins()),
            n,
            worker_budget,
            spatial_rows,
            row_to_spatial,
            spatial_tile_offsets,
            (chem_comps, ov.packet_compositions),
            ov.spatial_uptake,
        );
    }
    if !ov.fused_chem_done {
        ov.reset_for_fallback();
        return Err(CoreError::StateConflict {
            operation: "fused sensed phase 5-6 overlap",
            detail: "overlapped uptake/chemistry did not complete; retrying canonical decide"
                .to_owned(),
        });
    }

    if sensor_deferred > 0 {
        if let Err(error) = ensure_pyramid(pyramid, pyramid_built, &*observed, pyramid_workers) {
            ov.reset_for_fallback();
            return Err(error);
        }
        let view = match pyramid.view(&*observed) {
            Ok(v) => v,
            Err(error) => {
                ov.reset_for_fallback();
                return Err(error);
            }
        };
        let mut grads_scratch = [[0.0_f64; 2]; RESPONSE_TERMS];
        let mut in_arr = [0.0_f32; SENSOR_WIDTH];
        for (s_idx, &valid) in fused.valid.iter().enumerate() {
            if valid != 0 {
                continue;
            }
            let row_idx = spatial_rows[s_idx] as usize;
            let organism = &rows[row_idx];
            let job = match resolve_job(s_idx) {
                Ok(j) => j,
                Err(error) => {
                    ov.reset_for_fallback();
                    return Err(error);
                }
            };
            let dyn_row = &fused.dynamic[s_idx];
            let raw = match view.sample(organism.position, job.sensing_scale) {
                Ok(r) => r,
                Err(error) => {
                    ov.reset_for_fallback();
                    return Err(error);
                }
            };
            let intrinsic = Intrinsic {
                energy: dyn_row.energy,
                age_seconds: dyn_row.age_seconds,
                velocity: dyn_row.velocity,
                energy_change_per_second: dyn_row.energy_change_per_second,
            };
            let (accel_sum, _) = match encode_for_controller_f32_checked_with_accel_into(
                rules,
                &intrinsic,
                &raw,
                job.motion_response,
                &mut grads_scratch,
                &mut in_arr,
            ) {
                Ok(pair) => pair,
                Err(error) => {
                    ov.reset_for_fallback();
                    return Err(error);
                }
            };
            fused.accel[s_idx] = accel_sum;
        }
    }

    // Pass `fused.accel` directly into `gather_and_pre_settle_stage123_fused`
    // without a separate parallel copy barrier into `meta_all`.
    match gather_and_pre_settle_stage123_fused(
        rules,
        rows,
        (
            row_to_spatial,
            PrecomputedChemistry::Settled(ov.spatial_uptake.as_slice()),
        ),
        (meta_all, Some(fused.accel.as_slice())),
        ov.working,
        ov.settle_tiles,
        worker_budget,
    ) {
        Ok(active_tiles) if active_tiles > 0 => {
            ov.working_spatial = true;
            ov.working_result = Some(Ok(()));
            ov.pre_settled_tiles = active_tiles;
            ov.fused_accel_prefix = Some(comp_prefix);
        }
        Ok(_) | Err(_) => {
            ov.reset_for_fallback();
            return Err(CoreError::StateConflict {
                operation: "fused sensed pre-settle stages 1-3",
                detail: "pre-settle did not complete; retrying canonical decide".to_owned(),
            });
        }
    }

    if ctrl_deferred == 0 && rules.decoding.can_decode_v1_finite_f32_for_dt(dt) {
        ov.fused_flat_held = true;
        return Ok(Some(Batched::Done {
            batched: count_u64(n),
            deferred: 0,
            parameters,
            device_nanoseconds,
        }));
    }

    // Rare deferred controller rows or non-fused decoding: decode `decisions`
    // in parallel, lazily building the CPU pyramid only when `ctrl_deferred > 0`.
    let view_opt = if ctrl_deferred > 0 {
        if let Err(error) = ensure_pyramid(pyramid, pyramid_built, &*observed, pyramid_workers) {
            ov.reset_for_fallback();
            return Err(error);
        }
        match pyramid.view(&*observed) {
            Ok(v) => Some(v),
            Err(error) => {
                ov.reset_for_fallback();
                return Err(error);
            }
        }
    } else {
        None
    };

    let sensed_dyn_ref = fused.dynamic.as_slice();
    let flat_out_ref: &FlatOutputs = flat_outputs;
    struct FusedPass2Tile<'a> {
        row_indices: &'a [u32],
        decisions: &'a mut [Decision],
        start: usize,
    }
    let mut pass2_tiles: Vec<FusedPass2Tile<'_>> = Vec::with_capacity(sub_specs.len());
    let mut rem_dec = decisions;
    for spec in sub_specs {
        let (my_dec, next_dec) = rem_dec.split_at_mut(spec.len);
        rem_dec = next_dec;
        pass2_tiles.push(FusedPass2Tile {
            row_indices: &spatial_rows[spec.start..spec.start + spec.len],
            decisions: my_dec,
            start: spec.start,
        });
    }
    let pass2_res = flife_core::pool::try_parallel_tasks_with_lanes(
        worker_budget,
        "decode fused controllers spatial",
        lanes,
        &mut pass2_tiles,
        |_, tile, lane| {
            let mut grads_scratch = [[0.0_f64; 2]; RESPONSE_TERMS];
            let mut in_arr = [0.0_f32; SENSOR_WIDTH];
            for (offset, (&row_u32, decision)) in tile
                .row_indices
                .iter()
                .zip(tile.decisions.iter_mut())
                .enumerate()
            {
                let s_idx = tile.start + offset;
                let organism = &rows[row_u32 as usize];
                decision.evaluated = true;
                match flat_out_ref.row(s_idx) {
                    Some(raw_slice) => {
                        held_from_raw_slice_into(
                            rules,
                            organism,
                            to,
                            raw_slice,
                            &mut decision.held,
                        )?;
                    }
                    None => {
                        let Some(view) = view_opt.as_ref() else {
                            return Err(CoreError::StateConflict {
                                operation: "decode fused controllers",
                                detail: "missing pyramid view for deferred controller".to_owned(),
                            });
                        };
                        let job = resolve_job(s_idx)?;
                        let dyn_row = &sensed_dyn_ref[s_idx];
                        let raw = view.sample(organism.position, job.sensing_scale)?;
                        let intrinsic = Intrinsic {
                            energy: dyn_row.energy,
                            age_seconds: dyn_row.age_seconds,
                            velocity: dyn_row.velocity,
                            energy_change_per_second: dyn_row.energy_change_per_second,
                        };
                        let _ = encode_for_controller_f32_checked_with_accel_into(
                            rules,
                            &intrinsic,
                            &raw,
                            job.motion_response,
                            &mut grads_scratch,
                            &mut in_arr,
                        )?;
                        decision.held = evaluate_reference_held_from_f32(
                            rules,
                            job.controller,
                            organism,
                            &in_arr,
                            to,
                            &mut lane.controller,
                        )?;
                    }
                }
                decode_held_into(rules, organism, &decision.held, &mut decision.actions)?;
            }
            Ok(())
        },
    );
    if let Err(err) = pass2_res {
        ov.reset_for_fallback();
        return Err(err);
    }
    Ok(Some(Batched::Done {
        batched: count_u64(n.saturating_sub(ctrl_deferred)),
        deferred: count_u64(ctrl_deferred),
        parameters,
        device_nanoseconds,
    }))
}

/// The zero-copy flat-F32 batched path for backends with
/// [`ControllerBackend::supports_flat_f32`]: eliminates intermediate `[f64; 104]`
/// / `[f64; 128]` staging, `Vec<ControllerJob>`, the second `population.ascending`
/// walk, and the `by_row` unpack copy, using dynamic work-stealing tiles across
/// `lanes` to eliminate P-core/E-core tail wait. On large multi-worker worlds
/// (`rows >= 8,192` and `cells >= 32,768` with CPU pyramid sampling), partitions
/// Pass 1 and Pass 2 into 8×8 spatial macro-tiles so each core streams one
/// L2-resident macro-tile and 2-row L1D strips without duplicating `decisions`.
#[expect(
    clippy::too_many_arguments,
    clippy::too_many_lines,
    reason = "phases 3 and 4 flat-F32 fast path across spatial/linear Pass 1, evaluate_flat_f32, and Pass 2"
)]
fn decide_batched_flat_f32(
    rules: &Rules,
    population: &Population,
    pyramid: &mut SensorPyramid,
    pyramid_built: &mut bool,
    pyramid_workers: usize,
    observed: &mut FieldState,
    sampled: Option<Sampled<'_>>,
    rows: &[Organism],
    crowding_counts: &[u32],
    [from, to]: [Tick; 2],
    decisions: &mut Vec<Decision>,
    trail_gradients: &mut Vec<[f64; 2]>,
    spatial_rows: &mut Vec<u32>,
    row_to_spatial: &mut Vec<u32>,
    spatial_tile_offsets: &mut [usize; SPATIAL_TILES + 1],
    lanes: &mut [DecisionLane],
    unusable: &mut bool,
    device: &mut dyn ControllerBackend,
    flat_inputs_f32: &mut Vec<f32>,
    flat_inputs_finite: &mut Vec<u8>,
    flat_outputs: &mut FlatOutputs,
    fused: &mut FusedScratch,
    mut overlap: Option<&mut OverlapPhase56<'_>>,
) -> Result<Batched, CoreError> {
    row_to_spatial.clear();
    *spatial_tile_offsets = [0; SPATIAL_TILES + 1];
    for lane in lanes.iter_mut() {
        lane.due_offset = 0;
        lane.due_count = 0;
    }
    if rows.is_empty() {
        decisions.clear();
        trail_gradients.clear();
        flat_inputs_f32.clear();
        flat_inputs_finite.clear();
        flat_outputs.clear();
        return Ok(Batched::Done {
            batched: 0,
            parameters: 0,
            deferred: 0,
            device_nanoseconds: 0,
        });
    }
    reserve_for(
        decisions,
        rows.len().saturating_sub(decisions.len()),
        "decisions",
    )?;
    set_len_reuse(decisions, rows.len(), Decision::empty());
    if rules.v2.needs_trail_gradient() {
        reserve_for(
            trail_gradients,
            rows.len().saturating_sub(trail_gradients.len()),
            "trail gradients",
        )?;
        set_len_reuse(trail_gradients, rows.len(), [0.0, 0.0]);
    } else {
        trail_gradients.clear();
    }
    let sensors = rules.v2.sensors();
    let actions = rules.v2.actions();
    let input_width = sensors.input_width();
    let raw_output_width = actions.raw_output_width();

    let worker_budget = lanes.len().max(1);
    let ordered_slots = population.ordered_slots();
    let try_spatial = sampled.is_none()
        && worker_budget > 1
        && rows.len() >= SPATIAL_PASS1_MIN_ROWS
        && rules.grid.cell_count() >= SPATIAL_PASS1_MIN_CELLS
        && ordered_slots.len() == rows.len()
        && spatial_rows.capacity() >= rows.len()
        && row_to_spatial.capacity() >= rows.len()
        && u32::try_from(rows.len()).is_ok();

    // On eligible plain-V1 fused GPU worlds (`rules.interval == 1`), overlap
    // the 138 MB `field_f32` host->device copy (`preupload_fused_field_v1`)
    // directly with `partition_spatial_tiles` + `pack_fused_sensed_inputs` so
    // the GPU command buffer launches ~5.5 ms earlier with zero field-copy wait.
    let preupload_cfg = if try_spatial
        && rules.interval == 1
        && device.supports_fused_sensed_v1()
        && device.prefers_cpu_overlap()
        && worker_budget >= 2
        && rules.v2.feature_bitmask() == 0
        && rules.contact.is_none()
        && rules.recurrent_state_width == 0
        && input_width == SENSOR_WIDTH
        && raw_output_width == ACTION_WIDTH
        && !rules.variant.decides_from_zero()
        && matches!(rules.exchange, ExchangeKernel::GridCicV1)
        && grid_supports_fused_sensed(&rules.grid, pyramid.levels())
        && rules.limits.motion_response_norm() <= rules.motion.response_norm_limit()
        && rules.limits.affinity_norm() <= rules.chemistry.affinity_norm_limit()
    {
        overlap.as_deref().and_then(|ov| {
            if ov.watch_organism.is_none() && ov.run_fused_chem && !ov.settle_tiles.is_empty() {
                fused_accel_layout(
                    rules,
                    worker_budget,
                    rows.len(),
                    ov.compositions.capacity(),
                    ov.packet_compositions.capacity(),
                )
            } else {
                None
            }
        })
    } else {
        None
    };

    let (spatial_partition, pre_packed_sub_specs): (
        Option<SpatialPartition>,
        Option<Vec<SpatialSubSpec>>,
    ) = if let (Some((comp_prefix, meta_slots)), Some(ov)) = (preupload_cfg, overlap.as_deref_mut())
    {
        let fused_field = FusedSensorField {
            grid_width: rules.grid.cells_x(),
            grid_height: rules.grid.cells_y(),
            world_width: rules.grid.world_width(),
            world_height: rules.grid.world_height(),
            levels: pyramid.levels(),
            scales: rules.scales,
            field_f32: observed.as_slice(),
        };
        let compositions = &mut *ov.compositions;
        let mut packed: (Option<SpatialPartition>, Option<Vec<SpatialSubSpec>>) = (None, None);
        let (upload_res, cpu_res) = device.preupload_fused_field_with_cpu_v1(
            &fused_field,
            worker_budget,
            &mut |cpu_workers: usize| -> Result<(), CoreError> {
                let Some(part) = partition_spatial_tiles(
                    rules,
                    rows,
                    to,
                    cpu_workers,
                    spatial_rows,
                    row_to_spatial,
                    spatial_tile_offsets,
                )?
                else {
                    packed = (None, None);
                    return Ok(());
                };
                let tile_offsets = *spatial_tile_offsets;
                let sub_specs = build_spatial_sub_specs(
                    rules,
                    rows,
                    to,
                    worker_budget,
                    spatial_rows,
                    &tile_offsets,
                    &part,
                );
                if part.total_due == rows.len() {
                    pack_fused_sensed_inputs(
                        rules,
                        population,
                        ordered_slots,
                        rows,
                        from,
                        spatial_rows,
                        &sub_specs,
                        comp_prefix,
                        meta_slots,
                        cpu_workers,
                        flat_inputs_f32,
                        flat_inputs_finite,
                        fused,
                        compositions,
                    )?;
                    packed = (Some(part), Some(sub_specs));
                } else {
                    packed = (Some(part), None);
                }
                Ok(())
            },
        )?;
        if let Err(error) = upload_res {
            flat_outputs.clear();
            ov.reset_for_fallback();
            return Ok(Batched::Device(error));
        }
        cpu_res?;
        packed
    } else if try_spatial {
        (
            partition_spatial_tiles(
                rules,
                rows,
                to,
                worker_budget,
                spatial_rows,
                row_to_spatial,
                spatial_tile_offsets,
            )?,
            None,
        )
    } else {
        (None, None)
    };

    if let Some(part) = spatial_partition {
        let total_due = part.total_due;
        let tile_offsets = *spatial_tile_offsets;
        let pre_packed = pre_packed_sub_specs.is_some();
        let sub_specs = match pre_packed_sub_specs {
            Some(specs) => specs,
            None => build_spatial_sub_specs(
                rules,
                rows,
                to,
                worker_budget,
                spatial_rows,
                &tile_offsets,
                &part,
            ),
        };

        let all_due = total_due == rows.len();
        let fused_accel_cfg = if all_due
            && device.prefers_cpu_overlap()
            && worker_budget >= 2
            && rules.v2.feature_bitmask() == 0
            && rules.contact.is_none()
            && rules.recurrent_state_width == 0
            && input_width == SENSOR_WIDTH
            && matches!(rules.exchange, ExchangeKernel::GridCicV1)
            && rules.limits.motion_response_norm() <= rules.motion.response_norm_limit()
            && rules.limits.affinity_norm() <= rules.chemistry.affinity_norm_limit()
        {
            overlap.as_deref().and_then(|ov| {
                if ov.watch_organism.is_none() && ov.run_fused_chem && !ov.settle_tiles.is_empty() {
                    fused_accel_layout(
                        rules,
                        worker_budget,
                        rows.len(),
                        ov.compositions.capacity(),
                        ov.packet_compositions.capacity(),
                    )
                } else {
                    None
                }
            })
        } else {
            None
        };

        // Zero-Pass-1 GPU-resident fused plain-V1 sensing + controller path:
        // runs BEFORE reserving/zeroing `flat_inputs_f32` or building the CPU
        // sensor pyramid.
        if let (Some((comp_prefix, meta_slots)), Some(ov)) =
            (fused_accel_cfg, overlap.as_deref_mut())
            && device.supports_fused_sensed_v1()
            && !rules.variant.decides_from_zero()
            && raw_output_width == ACTION_WIDTH
            && grid_supports_fused_sensed(&rules.grid, pyramid.levels())
            && let Some(batched) = try_decide_fused_sensed_v1(
                rules,
                population,
                ordered_slots,
                pyramid,
                pyramid_built,
                pyramid_workers,
                observed,
                rows,
                [from, to],
                decisions.as_mut_slice(),
                spatial_rows,
                row_to_spatial,
                spatial_tile_offsets,
                &sub_specs,
                comp_prefix,
                meta_slots,
                pre_packed,
                lanes,
                device,
                flat_inputs_f32,
                flat_inputs_finite,
                flat_outputs,
                fused,
                ov,
            )?
        {
            return Ok(batched);
        }

        let total_input_elems = total_due
            .checked_mul(input_width)
            .ok_or(CoreError::Overflow {
                quantity: "flat controller inputs",
            })?;
        if flat_inputs_f32.capacity() < total_input_elems {
            fused.clear_storage();
        }
        reserve_for(
            flat_inputs_f32,
            total_input_elems.saturating_sub(flat_inputs_f32.len()),
            "flat controller inputs",
        )?;
        set_len_reuse(flat_inputs_f32, total_input_elems, 0.0_f32);
        reserve_for(
            flat_inputs_finite,
            total_due.saturating_sub(flat_inputs_finite.len()),
            "flat controller input flags",
        )?;
        set_len_reuse(flat_inputs_finite, total_due, 0_u8);

        let mut flat_jobs = Vec::new();
        if total_due > 0 {
            // Find any valid template job so `flat_jobs` can be allocated once
            // and populated directly by each Pass 1 tile without per-tile
            // `Vec<FlatControllerJob>` allocations or a serial `append` copy.
            let mut template = None;
            for &row_u32 in spatial_rows.iter() {
                let row_idx = row_u32 as usize;
                let organism = &rows[row_idx];
                let phys_slot = ordered_slots[row_idx] as usize;
                if let (Some(genome), Some(arena_slot)) =
                    population.genome_and_arena_at_slot(phys_slot)
                    && let Ok(controller) = genome.controller(&rules.catalog, &rules.limits)
                {
                    template = Some(FlatControllerJob {
                        genome: organism.genome,
                        slot: arena_slot,
                        controller,
                    });
                    break;
                }
            }
            if let Some(seed_job) = template {
                reserve_for(&mut flat_jobs, total_due, "controller jobs")?;
                flat_jobs.resize(total_due, seed_job);
            } else {
                // Corrupt state (no valid genome/arena slot anywhere): run
                // Pass 1 on the first tile with an empty slice to surface the
                // exact standard `StateConflict` error.
                if let Some(first_spec) = sub_specs.first() {
                    ensure_pyramid(pyramid, pyramid_built, &*observed, pyramid_workers)?;
                    let view = pyramid.view(&*observed)?;
                    pass1_flat_f32_spatial(
                        rules,
                        population,
                        ordered_slots,
                        &view,
                        rows,
                        crowding_counts,
                        [from, to],
                        &spatial_rows[first_spec.start..first_spec.start + first_spec.len],
                        &mut decisions[..first_spec.len],
                        &mut [],
                        &mut flat_inputs_f32[..first_spec.due_count * input_width],
                        &mut flat_inputs_finite[..first_spec.due_count],
                        &mut [],
                    )?;
                }
                return Err(CoreError::StateConflict {
                    operation: "controller batch",
                    detail: "no valid controller genome available for due organisms".to_owned(),
                });
            }
        }

        let fused_v1_accel = fused_accel_cfg.is_some();

        let parameters: u64 = {
            ensure_pyramid(pyramid, pyramid_built, &*observed, pyramid_workers)?;
            let view = pyramid.view(&*observed)?;
            if let (Some((comp_prefix, meta_slots)), Some(ov)) =
                (fused_accel_cfg, overlap.as_deref_mut())
            {
                set_len_reuse(ov.compositions, comp_prefix + meta_slots, [0.0; CHANNELS]);
                let (_, meta_tail) = ov.compositions.split_at_mut(comp_prefix);
                let meta_all =
                    &mut meta_tail.as_flattened_mut().as_chunks_mut::<4>().0[..rows.len()];
                struct Pass1FusedAccelTile<'a, 'p> {
                    row_indices: &'a [u32],
                    in_f32: &'a mut [f32],
                    in_fin: &'a mut [u8],
                    jobs: &'a mut [FlatControllerJob<'p>],
                    meta: &'a mut [[f64; 4]],
                    parameters: u64,
                }
                let mut tiles: Vec<Pass1FusedAccelTile<'_, '_>> =
                    Vec::with_capacity(sub_specs.len());
                let mut rem_f32 = flat_inputs_f32.as_mut_slice();
                let mut rem_fin = flat_inputs_finite.as_mut_slice();
                let mut rem_jobs = flat_jobs.as_mut_slice();
                let mut rem_meta = meta_all;
                for spec in &sub_specs {
                    let (my_f32, next_f32) = rem_f32.split_at_mut(spec.len * SENSOR_WIDTH);
                    rem_f32 = next_f32;
                    let (my_fin, next_fin) = rem_fin.split_at_mut(spec.len);
                    rem_fin = next_fin;
                    let (my_jobs, next_jobs) = rem_jobs.split_at_mut(spec.len);
                    rem_jobs = next_jobs;
                    let (my_meta, next_meta) = rem_meta.split_at_mut(spec.len);
                    rem_meta = next_meta;
                    tiles.push(Pass1FusedAccelTile {
                        row_indices: &spatial_rows[spec.start..spec.start + spec.len],
                        in_f32: my_f32,
                        in_fin: my_fin,
                        jobs: my_jobs,
                        meta: my_meta,
                        parameters: 0,
                    });
                }
                flife_core::pool::try_parallel_tasks_with_init(
                    worker_budget,
                    "decide spatial fused accel",
                    &mut tiles,
                    Pass1FusedBuf::new,
                    |_, tile, buf| {
                        tile.parameters = pass1_flat_f32_spatial_fused_accel(
                            rules,
                            population,
                            ordered_slots,
                            &view,
                            rows,
                            from,
                            tile.row_indices,
                            tile.in_f32,
                            tile.in_fin,
                            tile.jobs,
                            tile.meta,
                            buf,
                        )?;
                        Ok(())
                    },
                )?;
                ov.fused_accel_prefix = Some(comp_prefix);
                tiles.iter().map(|tile| tile.parameters).sum()
            } else {
                struct Pass1SpatialTile<'a, 'p> {
                    row_indices: &'a [u32],
                    decisions: &'a mut [Decision],
                    trail_out: &'a mut [[f64; 2]],
                    in_f32: &'a mut [f32],
                    in_fin: &'a mut [u8],
                    jobs: &'a mut [FlatControllerJob<'p>],
                    parameters: u64,
                }
                let mut tiles: Vec<Pass1SpatialTile<'_, '_>> = Vec::with_capacity(sub_specs.len());
                let mut rem_dec = decisions.as_mut_slice();
                let mut rem_trail = trail_gradients.as_mut_slice();
                let mut rem_f32 = flat_inputs_f32.as_mut_slice();
                let mut rem_fin = flat_inputs_finite.as_mut_slice();
                let mut rem_jobs = flat_jobs.as_mut_slice();
                for spec in &sub_specs {
                    let (my_dec, next_dec) = rem_dec.split_at_mut(spec.len);
                    rem_dec = next_dec;
                    let my_trail = if rem_trail.is_empty() {
                        &mut [][..]
                    } else {
                        let (head, tail) = rem_trail.split_at_mut(spec.len);
                        rem_trail = tail;
                        head
                    };
                    let (my_f32, next_f32) = rem_f32.split_at_mut(spec.due_count * input_width);
                    rem_f32 = next_f32;
                    let (my_fin, next_fin) = rem_fin.split_at_mut(spec.due_count);
                    rem_fin = next_fin;
                    let (my_jobs, next_jobs) = rem_jobs.split_at_mut(spec.due_count);
                    rem_jobs = next_jobs;
                    tiles.push(Pass1SpatialTile {
                        row_indices: &spatial_rows[spec.start..spec.start + spec.len],
                        decisions: my_dec,
                        trail_out: my_trail,
                        in_f32: my_f32,
                        in_fin: my_fin,
                        jobs: my_jobs,
                        parameters: 0,
                    });
                }
                flife_core::pool::try_parallel_tasks(
                    worker_budget,
                    "decide spatial",
                    &mut tiles,
                    |_, tile| {
                        tile.parameters = pass1_flat_f32_spatial(
                            rules,
                            population,
                            ordered_slots,
                            &view,
                            rows,
                            crowding_counts,
                            [from, to],
                            tile.row_indices,
                            tile.decisions,
                            tile.trail_out,
                            tile.in_f32,
                            tile.in_fin,
                            tile.jobs,
                        )?;
                        Ok(())
                    },
                )?;
                tiles.iter().map(|tile| tile.parameters).sum()
            }
        };

        let mut device_nanoseconds = 0_u64;
        let mut grants_applied = false;
        let mut recovered_failure: Option<CoreError> = None;
        if flat_jobs.is_empty() {
            flat_outputs.clear();
        } else {
            let eval_result = if device.prefers_cpu_overlap()
                && worker_budget >= 2
                && let Some(ov) = overlap.as_deref_mut()
            {
                let overlap_result = overlapped_controller_batch(
                    unusable,
                    device,
                    &flat_jobs,
                    input_width,
                    flat_inputs_f32,
                    flat_inputs_finite,
                    flat_outputs,
                    worker_budget,
                    |cpu_workers| {
                        run_overlapped_phase56(
                            rules,
                            population,
                            observed,
                            rows,
                            decisions.as_slice(),
                            spatial_rows,
                            row_to_spatial,
                            spatial_tile_offsets,
                            lanes,
                            cpu_workers,
                            ov,
                        );
                    },
                );
                grants_applied = ov.grants_applied;
                match overlap_result {
                    Ok(result) => result,
                    Err(error) => return Ok(Batched::Fatal(error)),
                }
            } else {
                controller_call(unusable, "evaluate flat controllers", || {
                    device.evaluate_flat_f32(
                        &flat_jobs,
                        input_width,
                        flat_inputs_f32,
                        flat_inputs_finite,
                        flat_outputs,
                    )
                })
            };
            if let Err(error) = eval_result {
                flat_outputs.clear();
                if grants_applied {
                    recovered_failure = Some(error);
                } else {
                    if let Some(ov) = overlap.as_deref_mut() {
                        ov.reset_for_fallback();
                    }
                    return Ok(Batched::Device(error));
                }
            } else {
                device_nanoseconds = device.last_device_nanoseconds();
                if flat_outputs.valid.len() != flat_jobs.len()
                    || flat_outputs.output_width != raw_output_width
                    || flat_outputs.values.len() != flat_jobs.len().saturating_mul(raw_output_width)
                {
                    let mismatch = CoreError::StateConflict {
                        operation: "batch controllers",
                        detail: format!(
                            "backend returned {} valid flags and {} values (width {}), expected {} x {raw_output_width}",
                            flat_outputs.valid.len(),
                            flat_outputs.values.len(),
                            flat_outputs.output_width,
                            flat_jobs.len(),
                        ),
                    };
                    if grants_applied {
                        flat_outputs.clear();
                        recovered_failure = Some(mismatch);
                    } else {
                        if let Some(ov) = overlap.as_deref_mut() {
                            ov.reset_for_fallback();
                        }
                        return Ok(Batched::Device(mismatch));
                    }
                }
            }

            if fused_v1_accel
                && overlap
                    .as_deref()
                    .is_none_or(|ov| ov.pre_settled_tiles == 0)
            {
                // `pre_settled_tiles == 0` guarantees `grants_applied == false`
                // (`observed` is untouched); retry via canonical `decide_all`
                // so full `decisions[..].gradients` are available for `settle_all`.
                if let Some(ov) = overlap.as_deref_mut() {
                    ov.reset_for_fallback();
                }
                return Err(CoreError::StateConflict {
                    operation: "decide spatial fused accel",
                    detail: "pre-settle did not complete; retrying canonical decide".to_owned(),
                });
            }

            let ov_ready = overlap.as_deref().is_some_and(|ov| {
                ov.pre_settled_tiles > 0
                    && ov.working_spatial
                    && ov.watch_organism.is_none()
                    && ov.run_fused_chem
                    && ov.working_result.as_ref().is_some_and(Result::is_ok)
                    && ov.uptake_result.as_ref().is_some_and(Result::is_ok)
            });
            let dt = rules.step.seconds_per_tick();
            let can_fuse_v1_pass2 = ov_ready
                && recovered_failure.is_none()
                && rules.v2.feature_bitmask() == 0
                && rules.contact.is_none()
                && rules.recurrent_state_width == 0
                && matches!(rules.exchange, ExchangeKernel::GridCicV1)
                && rules.decoding.can_decode_v1_finite_f32_for_dt(dt)
                && raw_output_width == ACTION_WIDTH
                && flat_jobs.len() == rows.len()
                && !row_to_spatial.is_empty()
                && flat_outputs.valid.len() == rows.len()
                && flat_outputs.values.len() == rows.len().saturating_mul(ACTION_WIDTH)
                && flat_outputs.valid.iter().all(|&v| v != 0);
            // A nonfinite batch falls through to the decoding pass below, which
            // finds the same fault and replays the saved inputs on the reference.
            if can_fuse_v1_pass2
                && check_flat_v1_batch_finite(
                    row_to_spatial,
                    flat_outputs.values.as_slice(),
                    worker_budget,
                )
                .is_ok()
            {
                if let Some(ov) = overlap.as_deref_mut() {
                    ov.fused_flat_held = true;
                }
                let count = |value: usize| u64::try_from(value).unwrap_or(u64::MAX);
                return Ok(Batched::Done {
                    batched: count(flat_jobs.len()),
                    deferred: 0,
                    parameters,
                    device_nanoseconds,
                });
            }

            let flat_jobs_slice: &[FlatControllerJob<'_>] = &flat_jobs;
            let flat_in_slice: &[f32] = flat_inputs_f32;
            let flat_out_ref: &FlatOutputs = flat_outputs;
            struct Pass2SpatialTile<'a> {
                row_indices: &'a [u32],
                decisions: &'a mut [Decision],
                due_offset: usize,
                due_count: usize,
            }
            let mut pass2_tiles: Vec<Pass2SpatialTile<'_>> = Vec::with_capacity(sub_specs.len());
            let mut rem_dec = decisions.as_mut_slice();
            for spec in &sub_specs {
                let (my_dec, next_dec) = rem_dec.split_at_mut(spec.len);
                rem_dec = next_dec;
                pass2_tiles.push(Pass2SpatialTile {
                    row_indices: &spatial_rows[spec.start..spec.start + spec.len],
                    decisions: my_dec,
                    due_offset: spec.due_offset,
                    due_count: spec.due_count,
                });
            }
            let pass2_res = flife_core::pool::try_parallel_tasks_with_lanes(
                worker_budget,
                "decode controllers spatial",
                lanes,
                &mut pass2_tiles,
                |_, tile, lane| {
                    if tile.due_count == 0 {
                        return Ok(());
                    }
                    let mut job_idx = tile.due_offset;
                    for (&row_u32, decision) in
                        tile.row_indices.iter().zip(tile.decisions.iter_mut())
                    {
                        if !fused_v1_accel && !decision.evaluated {
                            continue;
                        }
                        if fused_v1_accel {
                            decision.evaluated = true;
                        }
                        let organism = &rows[row_u32 as usize];
                        match flat_out_ref.row(job_idx) {
                            Some(raw_slice) => {
                                held_from_raw_slice_into(
                                    rules,
                                    organism,
                                    to,
                                    raw_slice,
                                    &mut decision.held,
                                )?;
                            }
                            None => {
                                let job = flat_jobs_slice.get(job_idx).ok_or_else(|| {
                                    CoreError::StateConflict {
                                        operation: "batch controllers",
                                        detail: format!("missing deferred job {job_idx}"),
                                    }
                                })?;
                                let start_in = job_idx * input_width;
                                let in_row = flat_in_slice
                                    .get(start_in..start_in + input_width)
                                    .ok_or_else(|| CoreError::StateConflict {
                                        operation: "batch controllers",
                                        detail: format!(
                                            "missing flat inputs for deferred job {job_idx}"
                                        ),
                                    })?;
                                decision.held = evaluate_reference_held_from_f32(
                                    rules,
                                    job.controller,
                                    organism,
                                    in_row,
                                    to,
                                    &mut lane.controller,
                                )?;
                            }
                        }
                        decode_held_into(rules, organism, &decision.held, &mut decision.actions)?;
                        job_idx += 1;
                    }
                    Ok(())
                },
            );
            if let Err(err) = pass2_res {
                if !grants_applied {
                    if let Some(ov) = overlap.as_deref_mut() {
                        ov.reset_for_fallback();
                    }
                    return Err(err);
                }
                // `observed` was already debited during the overlap window.
                // Replay every due job in identity order from Pass 1's saved
                // inputs, ignoring the entire failed backend batch. A true
                // reference fault still stops at its lowest organism identity.
                let mut spatial_to_job = vec![u32::MAX; rows.len()];
                for spec in &sub_specs {
                    let mut job_idx = spec.due_offset;
                    for offset in 0..spec.len {
                        let spatial_idx = spec.start + offset;
                        if fused_v1_accel || decisions[spatial_idx].evaluated {
                            #[expect(
                                clippy::cast_possible_truncation,
                                reason = "job_idx < rows.len() <= u32::MAX"
                            )]
                            {
                                spatial_to_job[spatial_idx] = job_idx as u32;
                            }
                            job_idx += 1;
                        }
                    }
                }
                let scratch = &mut lanes[0].controller;
                for (row_idx, organism) in rows.iter().enumerate() {
                    let spatial_idx = row_to_spatial[row_idx] as usize;
                    let dec = &mut decisions[spatial_idx];
                    if !fused_v1_accel && !dec.evaluated {
                        continue;
                    }
                    let job_idx = spatial_to_job[spatial_idx] as usize;
                    let step_res = (|| -> Result<(), CoreError> {
                        let job = flat_jobs_slice.get(job_idx).ok_or_else(|| {
                            CoreError::StateConflict {
                                operation: "batch controllers",
                                detail: format!("missing reference job {job_idx}"),
                            }
                        })?;
                        let start_in = job_idx * input_width;
                        let in_row = flat_in_slice
                            .get(start_in..start_in + input_width)
                            .ok_or_else(|| CoreError::StateConflict {
                                operation: "batch controllers",
                                detail: format!("missing flat inputs for reference job {job_idx}"),
                            })?;
                        dec.held = evaluate_reference_held_from_f32(
                            rules,
                            job.controller,
                            organism,
                            in_row,
                            to,
                            scratch,
                        )?;
                        decode_held_into(rules, organism, &dec.held, &mut dec.actions)
                    })();
                    if let Err(first_err) = step_res {
                        return Ok(Batched::Fatal(first_err));
                    }
                }
                recovered_failure = Some(err);
            }
        }
        if let Some(failure) = recovered_failure {
            return Ok(Batched::Recovered {
                failure,
                work: EvaluationWork {
                    organisms: flat_jobs.len(),
                    parameters,
                },
            });
        }
        let deferred = flat_outputs.valid.iter().filter(|&&v| v == 0).count();
        let count = |value: usize| u64::try_from(value).unwrap_or(u64::MAX);
        return Ok(Batched::Done {
            batched: count(flat_jobs.len().saturating_sub(deferred)),
            deferred: count(deferred),
            parameters,
            device_nanoseconds,
        });
    }

    let max_tiles = rows.len().div_ceil(MINIMUM_ROWS_PER_LANE).max(1);
    let tile_count = if worker_budget <= 1 || max_tiles <= 1 {
        1
    } else {
        worker_budget
            .saturating_mul(4)
            .min(64)
            .min(max_tiles)
            .max(worker_budget.min(max_tiles))
    };
    let tile_len = rows.len().div_ceil(tile_count);

    let mut tile_due_info: Vec<(usize, usize)> = Vec::with_capacity(tile_count);
    let mut total_due = 0_usize;
    for run in rows.chunks(tile_len) {
        let due_count = run
            .iter()
            .filter(|organism| due(rules, organism, to))
            .count();
        tile_due_info.push((total_due, due_count));
        total_due = total_due
            .checked_add(due_count)
            .ok_or(CoreError::Overflow {
                quantity: "due controller jobs",
            })?;
    }

    let total_input_elems = total_due
        .checked_mul(input_width)
        .ok_or(CoreError::Overflow {
            quantity: "flat controller inputs",
        })?;
    if flat_inputs_f32.capacity() < total_input_elems {
        fused.clear_storage();
    }
    reserve_for(
        flat_inputs_f32,
        total_input_elems.saturating_sub(flat_inputs_f32.len()),
        "flat controller inputs",
    )?;
    set_len_reuse(flat_inputs_f32, total_input_elems, 0.0_f32);
    reserve_for(
        flat_inputs_finite,
        total_due.saturating_sub(flat_inputs_finite.len()),
        "flat controller input flags",
    )?;
    set_len_reuse(flat_inputs_finite, total_due, 0_u8);

    let (flat_jobs, parameters) = {
        ensure_pyramid(pyramid, pyramid_built, &*observed, pyramid_workers)?;
        let view = pyramid.view(&*observed)?;
        if tile_due_info.len() == 1 {
            let mut jobs = Vec::new();
            reserve_for(&mut jobs, total_due, "controller jobs")?;
            let parameters = pass1_flat_f32(
                rules,
                population,
                &view,
                sampled,
                crowding_counts,
                [from, to],
                0,
                rows,
                decisions.as_mut_slice(),
                trail_gradients.as_mut_slice(),
                flat_inputs_f32.as_mut_slice(),
                flat_inputs_finite.as_mut_slice(),
                &mut jobs,
            )?;
            (jobs, parameters)
        } else {
            struct Pass1Tile<'a, 'p> {
                start: usize,
                run: &'a [Organism],
                decisions: &'a mut [Decision],
                trail_out: &'a mut [[f64; 2]],
                in_f32: &'a mut [f32],
                in_fin: &'a mut [u8],
                jobs: Vec<FlatControllerJob<'p>>,
                parameters: u64,
            }
            let mut tiles: Vec<Pass1Tile<'_, '_>> = Vec::with_capacity(tile_due_info.len());
            let mut rem_trail = trail_gradients.as_mut_slice();
            let mut rem_f32 = flat_inputs_f32.as_mut_slice();
            let mut rem_fin = flat_inputs_finite.as_mut_slice();
            for (idx, ((run, dec_slice), &(_, due_count))) in rows
                .chunks(tile_len)
                .zip(decisions.chunks_mut(tile_len))
                .zip(tile_due_info.iter())
                .enumerate()
            {
                let my_trail = if rem_trail.is_empty() {
                    &mut [][..]
                } else {
                    let (head, tail) = rem_trail.split_at_mut(run.len());
                    rem_trail = tail;
                    head
                };
                let (my_f32, next_f32) = rem_f32.split_at_mut(due_count * input_width);
                rem_f32 = next_f32;
                let (my_fin, next_fin) = rem_fin.split_at_mut(due_count);
                rem_fin = next_fin;
                let mut jobs = Vec::new();
                reserve_for(&mut jobs, due_count, "controller jobs")?;
                tiles.push(Pass1Tile {
                    start: idx * tile_len,
                    run,
                    decisions: dec_slice,
                    trail_out: my_trail,
                    in_f32: my_f32,
                    in_fin: my_fin,
                    jobs,
                    parameters: 0,
                });
            }
            flife_core::pool::try_parallel_tasks(
                worker_budget,
                "decide",
                &mut tiles,
                |_, tile| {
                    tile.parameters = pass1_flat_f32(
                        rules,
                        population,
                        &view,
                        sampled,
                        crowding_counts,
                        [from, to],
                        tile.start,
                        tile.run,
                        tile.decisions,
                        tile.trail_out,
                        tile.in_f32,
                        tile.in_fin,
                        &mut tile.jobs,
                    )?;
                    Ok(())
                },
            )?;
            let mut merged = Vec::new();
            reserve_for(&mut merged, total_due, "controller jobs")?;
            let mut parameters = 0;
            for mut tile in tiles {
                parameters += tile.parameters;
                merged.append(&mut tile.jobs);
            }
            (merged, parameters)
        }
    };

    let mut device_nanoseconds = 0_u64;
    if flat_jobs.is_empty() {
        flat_outputs.clear();
    } else {
        let eval_result = if device.prefers_cpu_overlap()
            && worker_budget >= 2
            && let Some(ov) = overlap.as_deref_mut()
        {
            let overlap_result = overlapped_controller_batch(
                unusable,
                device,
                &flat_jobs,
                input_width,
                flat_inputs_f32,
                flat_inputs_finite,
                flat_outputs,
                worker_budget,
                |cpu_workers| {
                    run_overlapped_phase56(
                        rules,
                        population,
                        observed,
                        rows,
                        decisions.as_slice(),
                        spatial_rows,
                        row_to_spatial,
                        spatial_tile_offsets,
                        lanes,
                        cpu_workers,
                        ov,
                    );
                },
            );
            match overlap_result {
                Ok(result) => result,
                Err(error) => return Ok(Batched::Fatal(error)),
            }
        } else {
            controller_call(unusable, "evaluate flat controllers", || {
                device.evaluate_flat_f32(
                    &flat_jobs,
                    input_width,
                    flat_inputs_f32,
                    flat_inputs_finite,
                    flat_outputs,
                )
            })
        };
        if let Err(error) = eval_result {
            flat_outputs.clear();
            if let Some(ov) = overlap.as_deref_mut() {
                ov.reset_for_fallback();
            }
            return Ok(Batched::Device(error));
        }
        device_nanoseconds = device.last_device_nanoseconds();
        if flat_outputs.valid.len() != flat_jobs.len()
            || flat_outputs.output_width != raw_output_width
            || flat_outputs.values.len() != flat_jobs.len().saturating_mul(raw_output_width)
        {
            if let Some(ov) = overlap {
                ov.reset_for_fallback();
            }
            return Ok(Batched::Device(CoreError::StateConflict {
                operation: "batch controllers",
                detail: format!(
                    "backend returned {} valid flags and {} values (width {}), expected {} x {raw_output_width}",
                    flat_outputs.valid.len(),
                    flat_outputs.values.len(),
                    flat_outputs.output_width,
                    flat_jobs.len(),
                ),
            }));
        }

        let flat_jobs_slice: &[FlatControllerJob<'_>] = &flat_jobs;
        let flat_in_slice: &[f32] = flat_inputs_f32;
        let flat_out_ref: &FlatOutputs = flat_outputs;
        struct Pass2Tile<'a> {
            run: &'a [Organism],
            decisions: &'a mut [Decision],
            due_offset: usize,
            due_count: usize,
        }
        let mut pass2_tiles: Vec<Pass2Tile<'_>> = rows
            .chunks(tile_len)
            .zip(decisions.chunks_mut(tile_len))
            .zip(tile_due_info.iter())
            .map(|((run, dec_slice), &(due_offset, due_count))| Pass2Tile {
                run,
                decisions: dec_slice,
                due_offset,
                due_count,
            })
            .collect();
        flife_core::pool::try_parallel_tasks_with_lanes(
            worker_budget,
            "decode controllers",
            lanes,
            &mut pass2_tiles,
            |_, tile, lane| {
                if tile.due_count == 0 {
                    return Ok(());
                }
                let mut job_idx = tile.due_offset;
                for (organism, decision) in tile.run.iter().zip(tile.decisions.iter_mut()) {
                    if !decision.evaluated {
                        continue;
                    }
                    match flat_out_ref.row(job_idx) {
                        Some(raw_slice) => {
                            held_from_raw_slice_into(
                                rules,
                                organism,
                                to,
                                raw_slice,
                                &mut decision.held,
                            )?;
                        }
                        None => {
                            let job = flat_jobs_slice.get(job_idx).ok_or_else(|| {
                                CoreError::StateConflict {
                                    operation: "batch controllers",
                                    detail: format!("missing deferred job {job_idx}"),
                                }
                            })?;
                            let start_in = job_idx * input_width;
                            let in_row = flat_in_slice
                                .get(start_in..start_in + input_width)
                                .ok_or_else(|| CoreError::StateConflict {
                                    operation: "batch controllers",
                                    detail: format!(
                                        "missing flat inputs for deferred job {job_idx}"
                                    ),
                                })?;
                            decision.held = evaluate_reference_held_from_f32(
                                rules,
                                job.controller,
                                organism,
                                in_row,
                                to,
                                &mut lane.controller,
                            )?;
                        }
                    }
                    decode_held_into(rules, organism, &decision.held, &mut decision.actions)?;
                    job_idx += 1;
                }
                Ok(())
            },
        )?;
    }
    let deferred = flat_outputs.valid.iter().filter(|&&v| v == 0).count();
    let count = |value: usize| u64::try_from(value).unwrap_or(u64::MAX);
    Ok(Batched::Done {
        batched: count(flat_jobs.len().saturating_sub(deferred)),
        deferred: count(deferred),
        parameters,
        device_nanoseconds,
    })
}

/// The legacy batched path for backends that do not implement
/// [`ControllerBackend::supports_flat_f32`]: every observation on the lanes,
/// the due evaluations in one call to `device`, then each lane's decisions,
/// indexing `outputs` directly by `lane.due_offset` (no `by_row` copy).
#[expect(
    clippy::too_many_arguments,
    reason = "phase 3 and 4's inputs, crowding counts, and the backend's scratch vector"
)]
fn decide_batched(
    rules: &Rules,
    population: &Population,
    view: &PyramidView<'_>,
    sampled: Option<Sampled<'_>>,
    rows: &[Organism],
    crowding_counts: &[u32],
    [from, to]: [Tick; 2],
    decisions: &mut Vec<Decision>,
    trail_gradients: &mut Vec<[f64; 2]>,
    lanes: &mut [DecisionLane],
    unusable: &mut bool,
    device: &mut dyn ControllerBackend,
    outputs: &mut Vec<Option<RawOutputs>>,
) -> Result<Batched, CoreError> {
    let sensors = rules.v2.sensors();
    let actions = rules.v2.actions();
    let input_width = sensors.input_width();
    let obs_width = sensors.observation_width();
    let state_width = rules.recurrent_state_width;
    let raw_output_width = actions.raw_output_width();
    let needs_expanded = input_width > SENSOR_WIDTH;
    let dual_carrier = rules.v2.dual_carrier().is_some();
    let capture_trail = rules.v2.needs_trail_gradient();

    for lane in lanes.iter_mut() {
        lane.observed.clear();
        lane.trail_gradients.clear();
        lane.controller_inputs.clear();
        lane.due_offset = 0;
        lane.due_count = 0;
    }
    in_runs(rows, lanes, &|start, run, lane| {
        const ZERO_OBS: Observation = Observation {
            inputs: [0.0; SENSOR_WIDTH],
            gradients: [[0.0; 2]; RESPONSE_TERMS],
        };
        let DecisionLane {
            observed,
            trail_gradients: lane_trails,
            controller_inputs,
            ..
        } = lane;
        reserve_for(observed, run.len(), "observations")?;
        if capture_trail {
            reserve_for(lane_trails, run.len(), "trail gradients")?;
        }
        if needs_expanded {
            reserve_for(controller_inputs, run.len(), "controller inputs")?;
        }
        let mut live = run.first().map(|first| population.ascending_from(first.id));
        let build_full = |organism: &Organism,
                          obs: &Observation,
                          trail_inputs: Option<[f64; 4]>,
                          local_crowding: Option<u32>| {
            let mut full = [0.0_f64; MAX_SENSOR_WIDTH];
            full[..SENSOR_WIDTH].copy_from_slice(&obs.inputs);
            fill_v2_extra_sensors(
                sensors,
                trail_inputs,
                local_crowding,
                Some(organism.last_neighbor_h0),
                &mut full,
            );
            if state_width > 0 {
                let prev = organism.held.recurrent_state_array();
                for (slot, &h) in full[obs_width..input_width]
                    .iter_mut()
                    .zip(&prev[..state_width])
                {
                    *slot = f64::from(h);
                }
            }
            full
        };
        if dual_carrier {
            if let Some(Sampled::Dual(samples)) = sampled {
                for (index, organism) in run.iter().enumerate() {
                    let genome = live
                        .as_mut()
                        .and_then(|walk| walk.next(organism.id).0)
                        .ok_or_else(|| CoreError::StateConflict {
                            operation: "read genome",
                            detail: format!("{} has no genome", organism.id),
                        })?;
                    let raw = match samples.get(start + index) {
                        Some(raw) => *raw,
                        None => {
                            view.sample_dual(organism.position, genome.traits().sensing_scale())?
                        }
                    };
                    let dual_obs = encode_dual_for_controller(rules, organism, &raw, from)?;
                    if needs_expanded {
                        controller_inputs.push(build_full(
                            organism,
                            &dual_obs.base,
                            Some(dual_obs.trail_inputs),
                            crowding_counts.get(start + index).copied(),
                        ));
                    }
                    observed.push(dual_obs.base);
                    if capture_trail {
                        lane_trails.push(dual_obs.trail_gradient);
                    }
                }
                return Ok(());
            }
            let mut queries = [SensorQuery {
                position: [0.0, 0.0],
                scale: 1.0,
            }; SAMPLE_BATCH];
            for (chunk_idx, chunk) in run.chunks(SAMPLE_BATCH).enumerate() {
                let count = chunk.len();
                let base = start + chunk_idx * SAMPLE_BATCH;
                for (query, organism) in queries[..count].iter_mut().zip(chunk) {
                    let genome = live
                        .as_mut()
                        .and_then(|walk| walk.next(organism.id).0)
                        .ok_or_else(|| CoreError::StateConflict {
                            operation: "read genome",
                            detail: format!("{} has no genome", organism.id),
                        })?;
                    *query = SensorQuery {
                        position: organism.position,
                        scale: genome.traits().sensing_scale(),
                    };
                }
                let obs_base = observed.len();
                observed.resize(obs_base + count, ZERO_OBS);
                let obs_slice = &mut observed[obs_base..obs_base + count];
                if capture_trail {
                    lane_trails.resize(obs_base + count, [0.0, 0.0]);
                }
                let trail_slice = if capture_trail {
                    &mut lane_trails[obs_base..obs_base + count]
                } else {
                    &mut [][..]
                };
                if needs_expanded {
                    let in_base = controller_inputs.len();
                    controller_inputs.resize(in_base + count, [0.0_f64; MAX_SENSOR_WIDTH]);
                    let in_slice = &mut controller_inputs[in_base..in_base + count];
                    view.sample_dual_batch_each(&queries[..count], |i, raw| {
                        let organism = &chunk[i];
                        let dual_obs = encode_dual_for_controller(rules, organism, raw, from)?;
                        in_slice[i] = build_full(
                            organism,
                            &dual_obs.base,
                            Some(dual_obs.trail_inputs),
                            crowding_counts.get(base + i).copied(),
                        );
                        obs_slice[i] = dual_obs.base;
                        if let Some(t) = trail_slice.get_mut(i) {
                            *t = dual_obs.trail_gradient;
                        }
                        Ok(())
                    })?;
                } else {
                    view.sample_dual_batch_each(&queries[..count], |i, raw| {
                        let dual_obs = encode_dual_for_controller(rules, &chunk[i], raw, from)?;
                        obs_slice[i] = dual_obs.base;
                        if let Some(t) = trail_slice.get_mut(i) {
                            *t = dual_obs.trail_gradient;
                        }
                        Ok(())
                    })?;
                }
            }
            return Ok(());
        }
        if let Some(Sampled::Single(samples)) = sampled {
            for (index, organism) in run.iter().enumerate() {
                let genome = live
                    .as_mut()
                    .and_then(|walk| walk.next(organism.id).0)
                    .ok_or_else(|| CoreError::StateConflict {
                        operation: "read genome",
                        detail: format!("{} has no genome", organism.id),
                    })?;
                let raw = match samples.get(start + index) {
                    Some(raw) => *raw,
                    None => view.sample(organism.position, genome.traits().sensing_scale())?,
                };
                let obs = encode_for_controller(rules, organism, &raw, from)?;
                if needs_expanded {
                    controller_inputs.push(build_full(
                        organism,
                        &obs,
                        None,
                        crowding_counts.get(start + index).copied(),
                    ));
                }
                observed.push(obs);
            }
            return Ok(());
        }
        let mut queries = [SensorQuery {
            position: [0.0, 0.0],
            scale: 1.0,
        }; SAMPLE_BATCH];
        for (chunk_idx, chunk) in run.chunks(SAMPLE_BATCH).enumerate() {
            let count = chunk.len();
            let base = start + chunk_idx * SAMPLE_BATCH;
            for (query, organism) in queries[..count].iter_mut().zip(chunk) {
                let genome = live
                    .as_mut()
                    .and_then(|walk| walk.next(organism.id).0)
                    .ok_or_else(|| CoreError::StateConflict {
                        operation: "read genome",
                        detail: format!("{} has no genome", organism.id),
                    })?;
                *query = SensorQuery {
                    position: organism.position,
                    scale: genome.traits().sensing_scale(),
                };
            }
            let obs_base = observed.len();
            observed.resize(obs_base + count, ZERO_OBS);
            let obs_slice = &mut observed[obs_base..obs_base + count];
            if needs_expanded {
                let in_base = controller_inputs.len();
                controller_inputs.resize(in_base + count, [0.0_f64; MAX_SENSOR_WIDTH]);
                let in_slice = &mut controller_inputs[in_base..in_base + count];
                view.sample_batch_each(&queries[..count], |i, raw| {
                    let organism = &chunk[i];
                    let obs = encode_for_controller(rules, organism, raw, from)?;
                    in_slice[i] =
                        build_full(organism, &obs, None, crowding_counts.get(base + i).copied());
                    obs_slice[i] = obs;
                    Ok(())
                })?;
            } else {
                view.sample_batch_each(&queries[..count], |i, raw| {
                    obs_slice[i] = encode_for_controller(rules, &chunk[i], raw, from)?;
                    Ok(())
                })?;
            }
        }
        Ok(())
    })?;

    let mut cursor = 0_usize;
    let mut due_total = 0_usize;
    for lane in lanes.iter_mut() {
        let len = if needs_expanded {
            lane.controller_inputs.len()
        } else {
            lane.observed.len()
        };
        let slice = rows.get(cursor..cursor + len).unwrap_or(&[]);
        let count = slice
            .iter()
            .filter(|organism| due(rules, organism, to))
            .count();
        lane.due_offset = due_total;
        lane.due_count = count;
        due_total += count;
        cursor += len;
    }

    let mut jobs = Vec::new();
    reserve_for(&mut jobs, rows.len(), "controller jobs")?;
    let mut seen = 0;
    let mut live = population.ascending();
    if needs_expanded {
        let expanded = lanes.iter().flat_map(|lane| lane.controller_inputs.iter());
        for (organism, full) in rows.iter().zip(expanded) {
            seen += 1;
            if due(rules, organism, to) {
                let (genome, slot) = live.next(organism.id);
                jobs.push(ControllerJob {
                    genome: organism.genome,
                    slot: slot.ok_or_else(|| CoreError::StateConflict {
                        operation: "controller batch",
                        detail: format!("{} holds no arena slot", organism.id),
                    })?,
                    controller: genome
                        .ok_or_else(|| CoreError::StateConflict {
                            operation: "read genome",
                            detail: format!("{} has no genome", organism.id),
                        })?
                        .controller(&rules.catalog, &rules.limits)?,
                    inputs: &full[..input_width],
                });
            }
        }
    } else {
        let observed = lanes.iter().flat_map(|lane| lane.observed.iter());
        for (organism, observation) in rows.iter().zip(observed) {
            seen += 1;
            if due(rules, organism, to) {
                let (genome, slot) = live.next(organism.id);
                jobs.push(ControllerJob {
                    genome: organism.genome,
                    slot: slot.ok_or_else(|| CoreError::StateConflict {
                        operation: "controller batch",
                        detail: format!("{} holds no arena slot", organism.id),
                    })?,
                    controller: genome
                        .ok_or_else(|| CoreError::StateConflict {
                            operation: "read genome",
                            detail: format!("{} has no genome", organism.id),
                        })?
                        .controller(&rules.catalog, &rules.limits)?,
                    inputs: &observation.inputs,
                });
            }
        }
    }
    if seen != rows.len() {
        return Err(CoreError::StateConflict {
            operation: "batch observations",
            detail: format!("{seen} observations for {} organisms", rows.len()),
        });
    }
    outputs.clear();
    let mut device_nanoseconds = 0;
    if !jobs.is_empty() {
        if let Err(error) = controller_call(unusable, "evaluate controllers", || {
            device.evaluate(&jobs, outputs)
        }) {
            return Ok(Batched::Device(error));
        }
        device_nanoseconds = device.last_device_nanoseconds();
        if outputs.len() != jobs.len() {
            return Ok(Batched::Device(CoreError::StateConflict {
                operation: "batch controllers",
                detail: format!("{} outputs for {} jobs", outputs.len(), jobs.len()),
            }));
        }
        if let Some(bad) = outputs
            .iter()
            .flatten()
            .find(|raw| raw.len() != raw_output_width)
        {
            return Ok(Batched::Device(CoreError::StateConflict {
                operation: "batch controllers",
                detail: format!(
                    "backend returned {} outputs, expected {raw_output_width}",
                    bad.len()
                ),
            }));
        }
    }
    let parameters = jobs
        .iter()
        .map(|job| job.controller.parameters().len() as u64)
        .sum();
    drop(jobs);

    if rows.is_empty() {
        decisions.clear();
        trail_gradients.clear();
    } else {
        reserve_for(
            decisions,
            rows.len().saturating_sub(decisions.len()),
            "decisions",
        )?;
        set_len_reuse(decisions, rows.len(), Decision::empty());
        trail_gradients.clear();
        if capture_trail {
            reserve_for(trail_gradients, rows.len(), "trail gradients")?;
            for lane in lanes.iter() {
                trail_gradients.extend_from_slice(&lane.trail_gradients);
            }
        }
    }
    let outputs_slice: &[Option<RawOutputs>] = outputs;
    let worker_budget = lanes.len();
    let used = worker_budget
        .min(rows.len().div_ceil(MINIMUM_ROWS_PER_LANE))
        .max(1);
    let run_len = if used == 1 {
        rows.len().max(1)
    } else {
        rows.len().div_ceil(used)
    };
    let mut legacy_tiles: Vec<(usize, &[Organism], &mut [Decision], &mut DecisionLane)> = rows
        .chunks(run_len)
        .zip(decisions.chunks_mut(run_len))
        .zip(lanes.iter_mut())
        .enumerate()
        .map(|(idx, ((run, dec_out), lane))| (idx * run_len, run, dec_out, lane))
        .collect();
    flife_core::pool::try_parallel_tasks(
        worker_budget,
        "decide",
        &mut legacy_tiles,
        |_, (start, run, dec_out, lane)| {
            let start = *start;
            let run = *run;
            let DecisionLane {
                controller,
                observed,
                controller_inputs,
                due_offset,
                ..
            } = *lane;
            let mut live = run.first().map(|first| population.ascending_from(first.id));
            let mut job_idx = *due_offset;
            for (index, ((organism, observation), slot)) in run
                .iter()
                .zip(observed.iter())
                .zip(dec_out.iter_mut())
                .enumerate()
            {
                let evaluated = due(rules, organism, to);
                let held = if evaluated {
                    let raw = outputs_slice.get(job_idx).copied().flatten();
                    job_idx += 1;
                    match raw {
                        Some(raw) => held_from_raw(rules, organism, to, &raw)?,
                        None => {
                            let genome = live
                                .as_mut()
                                .and_then(|walk| walk.next(organism.id).0)
                                .ok_or_else(|| CoreError::StateConflict {
                                    operation: "read genome",
                                    detail: format!("{} has no genome", organism.id),
                                })?;
                            let trail_inputs = sensors.dual_carrier_trails().and_then(|slot| {
                                controller_inputs.get(index).map(|full| {
                                    [full[slot], full[slot + 1], full[slot + 2], full[slot + 3]]
                                })
                            });
                            evaluate_reference_held(
                                rules,
                                genome,
                                organism,
                                observation,
                                trail_inputs,
                                crowding_counts.get(start + index).copied(),
                                to,
                                controller,
                            )?
                        }
                    }
                } else {
                    organism.held
                };
                *slot = finish(rules, organism, held, evaluated, observation)?;
            }
            Ok(())
        },
    )?;
    let deferred = outputs.iter().filter(|output| output.is_none()).count();
    let count = |value: usize| u64::try_from(value).unwrap_or(u64::MAX);
    Ok(Batched::Done {
        batched: count(outputs.len() - deferred),
        deferred: count(deferred),
        parameters,
        device_nanoseconds,
    })
}

fn genome_of(population: &Population, id: OrganismId) -> Result<&Genome, CoreError> {
    population
        .genome(id)
        .ok_or_else(|| CoreError::StateConflict {
            operation: "read genome",
            detail: format!("{id} has no genome"),
        })
}

fn parameter_count(catalog: &TopologyCatalog, genome: &Genome) -> Result<u32, CoreError> {
    let topology =
        catalog
            .topology(genome.topology())
            .ok_or_else(|| CoreError::LayoutMismatch {
                buffer: "genome parameters",
                detail: format!("member {} is not in the catalog", genome.topology().index()),
            })?;
    u32::try_from(topology.parameter_count()).map_err(|_| CoreError::Overflow {
        quantity: "controller parameter count",
    })
}

/// Packet indices grouped by demand, each group in cell order.
fn find(working: &[Working], id: OrganismId) -> Option<&Working> {
    working
        .binary_search_by_key(&id, |organism| organism.committed.id)
        .ok()
        .and_then(|index| working.get(index))
}

/// Stage an organism's Phase-8 death and/or conserved Stage-1 toxicity lysis
/// into `recycling` (at most ONE `Deposits` entry per organism, respecting
/// Trap C) and append any death record to `deaths`.
#[expect(
    clippy::too_many_arguments,
    reason = "Phase-8 recycling helper combining viability-floor corpse lysis and Stage-1 toxicity lysis"
)]
fn stage_death_and_lysis(
    rules: &Rules,
    row: &Organism,
    organism: &Working,
    genome: &Genome,
    recurrent_h0: f32,
    to: Tick,
    death_stage: Option<BudgetStage>,
    toxicity_lysed: f64,
    recycling: &mut Deposits,
    tick_ledger: &mut TickLedger,
    deaths: &mut Vec<Death>,
) -> Result<(), CoreError> {
    let active_ch = rules.v2.active_carrier0_channels();
    let norm_limit = rules.chemistry.affinity_norm_limit();
    if let Some(stage) = death_stage {
        if toxicity_lysed > 0.0 {
            let a_eff = effective_affinity(genome.traits(), recurrent_h0, &rules.v2, norm_limit)?;
            let tox_dir_kind = rules
                .v2
                .lysis()
                .map_or(CorpseDirection::NegatedAffinity, |lysis| {
                    lysis.toxicity_lysis_direction
                });
            let tox_dir = corpse_affinity_direction(&a_eff, tox_dir_kind, active_ch, norm_limit)?;
            if organism.lysed_residual > 0.0 {
                let death =
                    Death::lysed(row, to, organism.position, stage, organism.lysed_residual)?;
                let corpse_dir_kind = rules
                    .v2
                    .lysis()
                    .map_or(CorpseDirection::GeneticAffinity, |lysis| {
                        lysis.corpse_direction
                    });
                let corpse_dir =
                    corpse_affinity_direction(&a_eff, corpse_dir_kind, active_ch, norm_limit)?;
                let corpse_offered = rules.recycling.fraction() * organism.lysed_residual;
                let total_paid = organism.lysed_residual + toxicity_lysed;
                let total_offered = (corpse_offered + toxicity_lysed).min(total_paid);
                let blended = blend_lysis_directions(
                    &corpse_dir,
                    corpse_offered,
                    &tox_dir,
                    toxicity_lysed,
                    norm_limit,
                )?;
                recycling.push_with(
                    &rules.grid,
                    rules.exchange,
                    organism.committed.id,
                    organism.position,
                    total_paid,
                    total_offered,
                    &blended,
                )?;
                deaths.push(death);
            } else {
                let death = Death::exhausted(row, to, organism.position, stage)?;
                recycling.push_with(
                    &rules.grid,
                    rules.exchange,
                    organism.committed.id,
                    organism.position,
                    toxicity_lysed,
                    toxicity_lysed,
                    &tox_dir,
                )?;
                deaths.push(death);
            }
        } else {
            let (death, corpse_dir) = if organism.lysed_residual > 0.0 {
                let death =
                    Death::lysed(row, to, organism.position, stage, organism.lysed_residual)?;
                let direction = rules
                    .v2
                    .lysis()
                    .map_or(CorpseDirection::GeneticAffinity, |lysis| {
                        lysis.corpse_direction
                    });
                let a_eff =
                    effective_affinity(genome.traits(), recurrent_h0, &rules.v2, norm_limit)?;
                let corpse_dir =
                    corpse_affinity_direction(&a_eff, direction, active_ch, norm_limit)?;
                (death, corpse_dir)
            } else {
                let death = Death::exhausted(row, to, organism.position, stage)?;
                (death, *genome.traits().affinity())
            };
            rules
                .recycling
                .settle_with(&rules.grid, rules.exchange, &death, &corpse_dir, recycling)?
                .record(tick_ledger)?;
            deaths.push(death);
        }
    } else if toxicity_lysed > 0.0 {
        let a_eff = effective_affinity(genome.traits(), recurrent_h0, &rules.v2, norm_limit)?;
        let tox_dir_kind = rules
            .v2
            .lysis()
            .map_or(CorpseDirection::NegatedAffinity, |lysis| {
                lysis.toxicity_lysis_direction
            });
        let tox_dir = corpse_affinity_direction(&a_eff, tox_dir_kind, active_ch, norm_limit)?;
        recycling.push_with(
            &rules.grid,
            rules.exchange,
            organism.committed.id,
            organism.committed.position,
            toxicity_lysed,
            toxicity_lysed,
            &tox_dir,
        )?;
    }
    Ok(())
}

/// The tiny-reservoir / viability-floor lysis stage, the last of §8.2.
/// Returns what went to [`Flow::TinyReservoir`] (always `0.0` when `lysis-recycling`
/// diverts the residual into `organism.lysed_residual` for `Transfer::Recycling`).
fn clear_tiny(
    tiny: &TinyEnergyPolicy,
    organism: &mut Working,
    ledger: &mut TickLedger,
) -> Result<f64, CoreError> {
    let cleared = tiny.clear(&mut organism.budget)?;
    let tiny_flow = if tiny.is_lysis() {
        organism.lysed_residual = cleared;
        0.0
    } else {
        if cleared > 0.0 {
            ledger.record(Flow::TinyReservoir, cleared)?;
        }
        cleared
    };
    organism
        .vitality
        .check(BudgetStage::TinyReservoir, &organism.budget)?;
    Ok(tiny_flow)
}

/// [`OrganismSnapshot::local`]: the exchange footprint at `position` on
/// `field`, each footprint cell's efficiency for `traits`' affinity, and
/// A.1's request at the footprint's density, by the functions phase 5 and
/// chemistry use.
///
/// # Errors
/// As [`ExchangeKernel::footprint_into`], [`RequestRule::request`],
/// [`Affinity::new`], [`composition`] and [`Chemistry::efficiency`].
fn local_chemistry(
    rules: &Rules,
    field: &FieldState,
    position: [f64; 2],
    traits: &Traits,
    recurrent_h0: f32,
) -> Result<LocalChemistry, CoreError> {
    let a_eff = effective_affinity(
        traits,
        recurrent_h0,
        &rules.v2,
        rules.chemistry.affinity_norm_limit(),
    )?;
    let affinity = Affinity::new(a_eff, &rules.chemistry)?;
    let mut scratch = ExchangeScratch::new();
    rules
        .exchange
        .footprint_into(field.grid(), position, &mut scratch)?;
    let mut energy_amount = 0.0;
    let mut cells = Vec::with_capacity(scratch.cells().len());
    let (mut gain, mut harm) = (0.0, 0.0);
    for &(cell, weight) in scratch.cells() {
        let efficiency = rules
            .chemistry
            .efficiency(&affinity, &composition(field, cell)?)?;
        let energy =
            field
                .energy()
                .get(cell)
                .copied()
                .ok_or_else(|| CoreError::LayoutMismatch {
                    buffer: "field",
                    detail: format!("exchange cell {cell} is not in this field"),
                })?;
        energy_amount += weight * f64::from(energy);
        gain += weight * efficiency.max(0.0);
        harm += weight * (-efficiency).max(0.0);
        cells.push(ExchangeCell {
            cell,
            weight,
            energy,
            efficiency,
        });
    }
    let density = energy_amount / field.grid().cell_area();
    let rule = RequestRule {
        step: rules.step,
        capacity_per_second: rules.uptake_capacity,
        half_saturation_density: rules.half_saturation,
    };
    let request = rule.request(density)?;
    Ok(LocalChemistry {
        cells,
        density,
        request,
        gain,
        toxicity: rules.chemistry.toxicity_sensitivity() * harm,
    })
}

/// What a viable attempt by the watched organism came to in phase 8.
///
/// # Errors
/// [`CoreError::StateConflict`] if its birth was neither staged, refused
/// nor rejected.
fn attempted(births: &Births, intent: &BirthIntent) -> Result<ReproductionOutcome, CoreError> {
    if let Some(birth) = births
        .born()
        .iter()
        .find(|birth| birth.parent == intent.parent)
    {
        return Ok(ReproductionOutcome::Born {
            child: birth.newborn.id,
            split: birth.split,
        });
    }
    if let Some(refused) = births
        .refused()
        .iter()
        .find(|refused| refused.parent == intent.parent)
    {
        return Ok(ReproductionOutcome::Refused {
            split: intent.split,
            resource: refused.resource,
        });
    }
    births
        .rejected()
        .iter()
        .find(|rejected| rejected.parent == intent.parent)
        .map(|rejected| ReproductionOutcome::Rejected {
            split: intent.split,
            candidates: rejected.candidates.len(),
        })
        .ok_or_else(|| CoreError::StateConflict {
            operation: "record transactions",
            detail: format!(
                "{}'s birth was neither staged, refused nor rejected",
                intent.parent
            ),
        })
}

/// What phases 6 and 7 change of one working organism: its budget and
/// vitality, its velocity and position, whether it emitted, and whether it
/// proposed a birth (the ~192-byte [`BirthIntent`] itself is returned
/// out-of-band alongside [`Settled`]). [`settle_stages`] computes it without
/// writing the row, so a backend's phase 6 writes no row until every
/// organism has settled (FL-032).
#[derive(Debug, Clone, Copy)]
struct Settled {
    budget: EnergyBudget,
    vitality: Vitality,
    velocity: [f64; 2],
    position: [f64; 2],
    secretory_readiness: f32,
    emission_cooldown_deadline: Tick,
    emitted: bool,
    has_intent: bool,
    emission_paid: f64,
    toxicity_lysed: f64,
}

impl Settled {
    /// `organism`'s values before phase 6.
    const fn of(organism: &Working) -> Self {
        Self {
            budget: organism.budget,
            vitality: organism.vitality,
            velocity: organism.velocity,
            position: organism.position,
            secretory_readiness: organism.secretory_readiness,
            emission_cooldown_deadline: organism.emission_cooldown_deadline,
            emitted: organism.emitted,
            has_intent: organism.has_intent,
            emission_paid: organism.emission_paid,
            toxicity_lysed: 0.0,
        }
    }

    /// Write these values to `organism`.
    const fn apply(self, organism: &mut Working) {
        organism.budget = self.budget;
        organism.vitality = self.vitality;
        organism.velocity = self.velocity;
        organism.position = self.position;
        organism.secretory_readiness = self.secretory_readiness;
        organism.emission_cooldown_deadline = self.emission_cooldown_deadline;
        organism.emitted = self.emitted;
        organism.has_intent = self.has_intent;
        organism.emission_paid = self.emission_paid;
    }
}

/// Where phase 6's settlements and phase 7's proposal come from: the
/// reference's operators ([`Reference`]), or a backend's outcomes replayed on
/// the host's budget (`settle::Device`, FL-032). Each stage settles against
/// `budget`, the organism's balance as the earlier stages left it.
trait Stages {
    /// Chemistry: the gain credited and the toxicity paid.
    fn uptake(
        &mut self,
        rules: &Rules,
        organism: &Working,
        budget: &mut EnergyBudget,
    ) -> Result<UptakeSettlement, CoreError>;

    /// Maintenance: the bill paid.
    fn maintenance(
        &mut self,
        rules: &Rules,
        organism: &Working,
        budget: &mut EnergyBudget,
    ) -> Result<MaintenanceSettlement, CoreError>;

    /// Motion: the proposal from the uptake `absorbed`, and its payment.
    fn movement(
        &mut self,
        rules: &Rules,
        organism: &Working,
        absorbed: f64,
        budget: &mut EnergyBudget,
    ) -> Result<MotionSettlement, CoreError>;

    /// The position after `organism` moves at `velocity`.
    fn displace(
        &mut self,
        rules: &Rules,
        organism: &Working,
        velocity: [f64; 2],
    ) -> Result<[f64; 2], CoreError>;

    /// Emission at the post-motion `position` and `velocity`: the payment,
    /// deposit staged in `emissions` (plus `trail_emissions` when `V2-15`
    /// dual-carrier is active), and updated excitable state
    /// `(next_readiness, next_cooldown_deadline)`.
    #[expect(
        clippy::too_many_arguments,
        reason = "Phase 7 emission stage inputs including V2-04 post-motion velocity, tick, and V2-15 trail deposits"
    )]
    fn emission(
        &mut self,
        rules: &Rules,
        organism: &Working,
        position: [f64; 2],
        velocity: [f64; 2],
        from: Tick,
        budget: &mut EnergyBudget,
        emissions: &mut Deposits,
        trail_emissions: Option<&mut Deposits>,
        exchange_scratch: &mut ExchangeScratch,
        footprint: &mut CachedFootprint,
    ) -> Result<(EmissionSettlement, f32, Tick), CoreError>;

    /// Phase 7: `parent`'s reproduction proposal at attempt tick `tick`,
    /// from its post-emission `budget`.
    fn propose(
        &mut self,
        rules: &Rules,
        organism: &Working,
        parent: &ParentState,
        tick: Tick,
        budget: &EnergyBudget,
    ) -> Result<ReproductionProposal, CoreError>;
}

/// The reference's stages for one organism with genome `traits`, a
/// controller of `parameters` weights, and its granted `(amount, comp_idx)`
/// packet pairs referencing the deduplicated per-cell `compositions` table.
struct Reference<'a> {
    traits: &'a Traits,
    decision: &'a Decision,
    trail_gradient: [f64; 2],
    parameters: u32,
    packets: &'a [(f64, u32)],
    compositions: &'a [[f64; CHANNELS]],
    precomputed_uptake: Option<(UptakeSettlement, EnergyBudget)>,
}

impl Stages for Reference<'_> {
    #[inline]
    fn uptake(
        &mut self,
        rules: &Rules,
        _organism: &Working,
        budget: &mut EnergyBudget,
    ) -> Result<UptakeSettlement, CoreError> {
        if let Some((settlement, next_budget)) = self.precomputed_uptake {
            *budget = next_budget;
            return Ok(settlement);
        }
        let h0 = self.decision.held.recurrent_state_array()[0];
        if (!rules.v2.affinity_rotation_enabled() || h0 == 0.0)
            && rules.limits.affinity_norm() <= rules.chemistry.affinity_norm_limit()
        {
            return rules.chemistry.settle_indexed_slice(
                self.traits.affinity(),
                self.packets,
                self.compositions,
                budget,
            );
        }
        let a_eff = effective_affinity(
            self.traits,
            h0,
            &rules.v2,
            rules.chemistry.affinity_norm_limit(),
        )?;
        let affinity = if rules.limits.affinity_norm() <= rules.chemistry.affinity_norm_limit() {
            Affinity::trusted(a_eff)
        } else {
            Affinity::new(a_eff, &rules.chemistry)?
        };
        rules
            .chemistry
            .settle_indexed(&affinity, self.packets, self.compositions, budget)
    }

    fn maintenance(
        &mut self,
        rules: &Rules,
        organism: &Working,
        budget: &mut EnergyBudget,
    ) -> Result<MaintenanceSettlement, CoreError> {
        rules
            .costs
            .bill_with_basal_multiplier(
                rules.step,
                self.traits.sensing_scale(),
                self.parameters,
                self.decision.evaluated,
                organism.basal_multiplier,
            )?
            .settle(budget)
    }

    fn movement(
        &mut self,
        rules: &Rules,
        organism: &Working,
        absorbed: f64,
        budget: &mut EnergyBudget,
    ) -> Result<MotionSettlement, CoreError> {
        let ratio = rules.response_gain(absorbed)?;
        let trusted = rules.limits.motion_response_norm() <= rules.motion.response_norm_limit();
        let acceleration = match (rules.v2.motor(), self.decision.actions.motor) {
            (Some(constants), Some(motor)) => {
                let response = if trusted {
                    MotionResponse::trusted(*self.traits.motion_response())
                } else {
                    MotionResponse::new(*self.traits.motion_response(), &rules.motion)?
                };
                rules.motion.acceleration_v2(
                    ratio,
                    &response,
                    &self.decision.gradients,
                    organism.velocity,
                    budget.remaining(),
                    &constants,
                    MotorSteeringInputs::from(motor),
                    self.trail_gradient,
                )?
            }
            _ if trusted => rules.motion.acceleration_slice(
                ratio,
                self.traits.motion_response(),
                &self.decision.gradients,
            )?,
            _ => {
                let response = MotionResponse::new(*self.traits.motion_response(), &rules.motion)?;
                rules
                    .motion
                    .acceleration(ratio, &response, &self.decision.gradients)?
            }
        };
        let proposed = rules.motion.propose(organism.velocity, acceleration)?;
        rules.motion.settle(proposed, budget)
    }

    fn displace(
        &mut self,
        rules: &Rules,
        organism: &Working,
        velocity: [f64; 2],
    ) -> Result<[f64; 2], CoreError> {
        rules
            .motion
            .displace(&rules.grid, organism.position, velocity)
    }

    fn emission(
        &mut self,
        rules: &Rules,
        organism: &Working,
        position: [f64; 2],
        velocity: [f64; 2],
        from: Tick,
        budget: &mut EnergyBudget,
        emissions: &mut Deposits,
        trail_emissions: Option<&mut Deposits>,
        exchange_scratch: &mut ExchangeScratch,
        footprint: &mut CachedFootprint,
    ) -> Result<(EmissionSettlement, f32, Tick), CoreError> {
        reference_emission(
            rules,
            organism,
            self.decision,
            position,
            velocity,
            from,
            budget,
            emissions,
            trail_emissions,
            exchange_scratch,
            footprint,
        )
    }

    fn propose(
        &mut self,
        rules: &Rules,
        organism: &Working,
        parent: &ParentState,
        tick: Tick,
        budget: &EnergyBudget,
    ) -> Result<ReproductionProposal, CoreError> {
        let attempt_probability = rules.effective_attempt_probability(organism, self.decision)?;
        rules.reproduction.propose_with_probability(
            &rules.rng,
            parent,
            tick,
            attempt_probability,
            self.decision.actions.child_fraction,
            budget,
        )
    }
}

/// Shared reference Phase-7 Stage-4 emission runner called by both
/// [`Reference::emission`] and [`finish_pre_settled_stage45`].
#[inline]
#[expect(
    clippy::too_many_arguments,
    reason = "Phase 7 emission stage inputs including V2-04 post-motion velocity, tick, and V2-15 trail deposits"
)]
fn reference_emission(
    rules: &Rules,
    organism: &Working,
    decision: &Decision,
    position: [f64; 2],
    velocity: [f64; 2],
    from: Tick,
    budget: &mut EnergyBudget,
    emissions: &mut Deposits,
    trail_emissions: Option<&mut Deposits>,
    exchange_scratch: &mut ExchangeScratch,
    footprint: &mut CachedFootprint,
) -> Result<(EmissionSettlement, f32, Tick), CoreError> {
    let recovery_alpha = rules.v2.emission_recovery_alpha();
    if let (Some(dc), Some(trail_deposits)) = (rules.v2.dual_carrier(), trail_emissions) {
        let trail_share = dc.trail_emission_share();
        if !rules.v2.emission().any_enabled() {
            let settlement = rules.emission.emit_dual_with_floor_reusing_footprint(
                &rules.grid,
                rules.exchange,
                organism.committed.id,
                position,
                decision.actions.emission.as_ref(),
                0.0,
                trail_share,
                budget,
                emissions,
                trail_deposits,
                exchange_scratch,
                footprint,
            )?;
            return Ok((
                settlement,
                organism.secretory_readiness,
                organism.emission_cooldown_deadline,
            ));
        }
        let ctx = rules.emission_context(organism, decision, position, velocity, from)?;
        let (settlement, plan) = rules.emission.emit_v2_dual_reusing_footprint(
            &rules.grid,
            rules.exchange,
            rules.step,
            rules.v2.emission(),
            recovery_alpha,
            organism.committed.id,
            decision.actions.emission.as_ref(),
            &ctx,
            trail_share,
            budget,
            emissions,
            trail_deposits,
            exchange_scratch,
            footprint,
        )?;
        return Ok((settlement, plan.next_readiness, plan.next_cooldown_deadline));
    }
    if !rules.v2.emission().any_enabled() {
        let settlement = rules.emission.emit_with_floor_reusing_footprint(
            &rules.grid,
            rules.exchange,
            organism.committed.id,
            position,
            decision.actions.emission.as_ref(),
            0.0,
            budget,
            emissions,
            exchange_scratch,
            footprint,
        )?;
        return Ok((
            settlement,
            organism.secretory_readiness,
            organism.emission_cooldown_deadline,
        ));
    }
    let ctx = rules.emission_context(organism, decision, position, velocity, from)?;
    let (settlement, plan) = rules.emission.emit_v2_reusing_footprint(
        &rules.grid,
        rules.exchange,
        rules.step,
        rules.v2.emission(),
        recovery_alpha,
        organism.committed.id,
        decision.actions.emission.as_ref(),
        &ctx,
        budget,
        emissions,
        exchange_scratch,
        footprint,
    )?;
    Ok((settlement, plan.next_readiness, plan.next_cooldown_deadline))
}

/// Shared V2 birth-intent finalization (epigenetic state, polarity inheritance,
/// lateral mitosis, and budding offset) called by both [`settle_stages`] and
/// [`finish_pre_settled_stage45`].
fn finalize_birth_intent(
    rules: &Rules,
    organism: &Working,
    decision: &Decision,
    traits: Option<&Traits>,
    settled_velocity: [f64; 2],
    mut intent: BirthIntent,
) -> Result<BirthIntent, CoreError> {
    if let Some(diff) = rules.v2.differentiation() {
        let parent_state = decision.held.recurrent_state_array();
        intent.newborn_state = Reproduction::inherit_epigenetic_state(
            &rules.rng,
            intent.parent,
            intent.tick,
            &parent_state[..diff.state_width],
            diff,
        )?;
    }
    if rules.v2.polarity().is_some() {
        intent.newborn_polarity = Some(Reproduction::inherit_polarity(
            &rules.rng,
            intent.parent,
            intent.tick,
            organism.committed.polarity,
        )?);
    }
    let lateral_diameter = rules
        .v2
        .polarity()
        .filter(|pol| pol.oriented_lateral_mitosis)
        .and_then(|_| rules.contact.map(|bodies| bodies.diameter));
    let local_radius = rules.v2.budding().map(|b| b.local_offset_radius);
    if local_radius.is_some() || lateral_diameter.is_some() {
        let (lambda_epi, lateral_offset) = if let Some(diameter) = lateral_diameter {
            let alpha_pol = traits.and_then(Traits::polarity_strength).unwrap_or(0.0);
            let emt_eff = effective_emt_factor(rules, decision);
            let lambda = (alpha_pol * emt_eff.min(1.0)).clamp(0.0, 1.0);
            if lambda > 0.0 {
                let offset = Reproduction::lateral_mitosis_offset(
                    &rules.rng,
                    intent.parent,
                    intent.tick,
                    organism.committed.polarity,
                    diameter,
                    alpha_pol,
                )?;
                (lambda, offset)
            } else {
                (0.0, [0.0, 0.0])
            }
        } else {
            (0.0, [0.0, 0.0])
        };
        if local_radius.is_some() || lambda_epi > 0.0 {
            intent.budding_offset = Some(rules.reproduction.budding_child_offset(
                &rules.rng,
                intent.parent,
                intent.tick,
                local_radius,
                decision.actions.budding,
                decision.gradients[0],
                settled_velocity,
                lambda_epi,
                lateral_offset,
            )?);
        }
    }
    Ok(intent)
}

/// The contact models' `[contact]` table, which `field-ecology-v1-contact*`
/// requires, every other v1 model refuses, and `field-ecology-v2*` admits
/// optionally (validation checks the same rules; this is the engine's own
/// guard).
fn contact_rules(config: &ValidatedConfig) -> Result<Option<ContactRules>, CoreError> {
    let model = &config.config().model;
    let variant = ModelVariant::of(model)?;
    let rules = ContactRules::from_config(config)?;
    if variant.is_v2() {
        return Ok(rules);
    }
    match (variant.contact(), rules) {
        (true, Some(rules)) => Ok(Some(rules)),
        (false, None) => Ok(None),
        (needs, _) => Err(CoreError::InvalidConfig(vec![ConfigIssue {
            path: "contact".into(),
            problem: if needs {
                format!("{model} needs a [contact] table")
            } else {
                format!("[contact] belongs to a contact model, not {model}")
            },
        }])),
    }
}

/// `velocity` without `share` of its component against `push`, the push of
/// the bodies a survivor overlapped (contact inhibition of locomotion,
/// [`crate::contact`]): unchanged for no push or a velocity along it.
fn inhibited(velocity: [f64; 2], push: [f64; 2], share: f64) -> [f64; 2] {
    let length = push[0].hypot(push[1]);
    if !length.is_finite() || length <= 0.0 {
        return velocity;
    }
    let normal = [push[0] / length, push[1] / length];
    let along = velocity[0] * normal[0] + velocity[1] * normal[1];
    if along < 0.0 && share > 0.0 {
        let removed = share * along;
        [
            velocity[0] - removed * normal[0],
            velocity[1] - removed * normal[1],
        ]
    } else {
        velocity
    }
}

/// Combined EMT adhesion multiplier for `decision` (`V2-08` `2 σ(o_adh)`
/// composed multiplicatively with `V2-12` post-Phase-4
/// `m(h_1) = clamp(1 + h_1, 0, 1)`).
fn effective_emt_factor(rules: &Rules, decision: &Decision) -> f64 {
    let base = if rules.v2.emt_gate() {
        2.0 * decision.actions.emt_gate.unwrap_or(0.5)
    } else {
        1.0
    };
    if rules.v2.emt_h1_adhesion_enabled() {
        let h1 = decision.held.recurrent_state_array()[1];
        base * (1.0 + f64::from(h1)).clamp(0.0, 1.0)
    } else {
        base
    }
}

/// Resize `vec` to `len` without zeroing existing elements when shrinking,
/// avoiding redundant single-threaded memsets before workers overwrite `0..len`.
#[inline]
fn set_len_reuse<T: Copy>(vec: &mut Vec<T>, len: usize, fill: T) {
    if vec.len() >= len {
        vec.truncate(len);
    } else {
        vec.resize(len, fill);
    }
}

/// Carve up to `take` elements from the front of a mutable slice without
/// extending the borrow on the slice binding itself (safe for parallel fanout).
#[inline]
fn split_prefix<'a, T>(slice: &mut &'a mut [T], take: usize) -> &'a mut [T] {
    let n = take.min(slice.len());
    let (head, tail) = core::mem::take(slice).split_at_mut(n);
    *slice = tail;
    head
}

/// Disjoint per-worker output slices for parallel [`contact_displacements`]
/// input staging into [`ContactWork`].
struct ContactPrepChunk<'a> {
    pos: &'a mut [[f64; 2]],
    ids: &'a mut [u64],
    alive: &'a mut [bool],
    aff: &'a mut [[f32; AFFINITY_TERMS]],
    pol: &'a mut [[f64; 2]],
    pol_s: &'a mut [f64],
    wedge: &'a mut [f64],
    grad: &'a mut [[f64; 2]],
    emt: &'a mut [f64],
    h0: &'a mut [f32],
    cad_tag: &'a mut [[f64; CADHERIN_TERMS]],
    cad_coh: &'a mut [f64],
    energies: &'a mut [f64],
    vels: &'a mut [[f64; 2]],
}

/// Every working organism's contact displacement into `work`, from the
/// settled positions of those that survive the tick, together with any active
/// `field-ecology-v2` Sweep-1 channels (`V2-08` PCP/EMT, `V2-12` Notch-Delta,
/// `V2-13` cadherin-4d, passive exact-quantum trophallaxis, and dissipative
/// velocity alignment).
#[expect(
    clippy::too_many_lines,
    reason = "parallel contiguous ContactWork input staging across all optional V2 Sweep-1 channels"
)]
fn contact_displacements(
    rules: &Rules,
    bodies: &ContactRules,
    population: &Population,
    decisions: &[Decision],
    working: &[Working],
    work: &mut ContactWork,
    workers: usize,
) -> Result<(), CoreError> {
    let count = working.len();
    let pcp = rules.v2.polarity();
    let needs_emt_factors = rules.v2.emt_gate() || rules.v2.emt_h1_adhesion_enabled();
    let notch_delta = rules.v2.notch_delta().is_some();
    let cadherin = rules.v2.cadherin().is_some();
    let trophallaxis = rules.v2.trophallaxis();
    let velocity_alignment = rules.v2.velocity_alignment();
    let needs_affinities = (bodies.adheres() && !cadherin)
        || (pcp.is_some() && !cadherin)
        || notch_delta
        || trophallaxis.is_some()
        || (velocity_alignment.is_some() && !cadherin);
    let needs_genome = needs_affinities || pcp.is_some() || cadherin;

    work.next_polarities.clear();
    work.neighbor_h0.clear();
    work.trophallaxis_delta_quanta.clear();
    work.next_velocities.clear();

    let prep_used = if count >= 512 && workers > 1 {
        workers.min(count.div_ceil(256)).max(1)
    } else {
        1
    };

    if prep_used == 1 {
        work.positions.clear();
        work.ids.clear();
        work.alive.clear();
        work.affinities.clear();
        work.polarities.clear();
        work.polarity_strengths.clear();
        work.wedge_curvatures.clear();
        work.energy_gradients.clear();
        work.emt_factors.clear();
        work.cell_states_h0.clear();
        work.cadherin_tags.clear();
        work.cadherin_cohesiveness.clear();
        work.energies.clear();
        work.velocities.clear();
        let mut live_genomes = needs_genome.then(|| population.ascending());
        for organism in working {
            work.positions.push(organism.position);
            work.ids.push(organism.committed.id.get());
            work.alive
                .push(matches!(organism.vitality.fate()?, Fate::Survives));
            let genome = if let Some(walk) = live_genomes.as_mut() {
                Some(walk.next(organism.committed.id).0.ok_or_else(|| {
                    CoreError::StateConflict {
                        operation: "read genome",
                        detail: format!("{} has no genome", organism.committed.id),
                    }
                })?)
            } else {
                None
            };
            if needs_affinities && let Some(genome) = genome {
                // CRITICAL V2-12 / V2-13 clonal kin rule: contact kin weighting
                // (and ALWAYS trophallaxis & Notch-Delta) MUST use GENETIC
                // `traits.affinity()`, NEVER rotated `a_eff(h_0)`, so
                // differentiated clonal sisters retain kin signaling and freely
                // pipe metabolic energy inward. `Traits::unit_affinity()` caches
                // the bit-identical normalized F32 vector at genome creation.
                work.affinities.push(*genome.traits().unit_affinity());
            }
            if pcp.is_some() {
                let traits = genome.map(Genome::traits);
                work.polarities.push(organism.committed.polarity);
                work.polarity_strengths
                    .push(traits.and_then(Traits::polarity_strength).unwrap_or(0.0));
                work.wedge_curvatures
                    .push(traits.and_then(Traits::wedge_curvature).unwrap_or(0.0));
                work.energy_gradients
                    .push(organism.decision(decisions).gradients[0]);
            }
            if needs_emt_factors {
                work.emt_factors
                    .push(effective_emt_factor(rules, organism.decision(decisions)));
            }
            if notch_delta {
                work.cell_states_h0
                    .push(organism.decision(decisions).held.recurrent_state_array()[0]);
            }
            if cadherin {
                let cad = genome
                    .and_then(|g| g.traits().cadherin_traits())
                    .ok_or_else(|| CoreError::StateConflict {
                        operation: "contact",
                        detail: format!(
                            "{} is missing cadherin traits while cadherin-4d is enabled",
                            organism.committed.id
                        ),
                    })?;
                work.cadherin_tags.push(*cad.tag());
                work.cadherin_cohesiveness.push(cad.cohesiveness());
            }
            if trophallaxis.is_some() {
                work.energies.push(organism.budget.remaining());
            }
            if velocity_alignment.is_some() {
                work.velocities.push(organism.velocity);
            }
        }
    } else {
        set_len_reuse(&mut work.positions, count, [0.0, 0.0]);
        set_len_reuse(&mut work.ids, count, 0_u64);
        set_len_reuse(&mut work.alive, count, false);
        if needs_affinities {
            set_len_reuse(&mut work.affinities, count, [0.0_f32; AFFINITY_TERMS]);
        } else {
            work.affinities.clear();
        }
        if pcp.is_some() {
            set_len_reuse(&mut work.polarities, count, [1.0, 0.0]);
            set_len_reuse(&mut work.polarity_strengths, count, 0.0);
            set_len_reuse(&mut work.wedge_curvatures, count, 0.0);
            set_len_reuse(&mut work.energy_gradients, count, [0.0, 0.0]);
        } else {
            work.polarities.clear();
            work.polarity_strengths.clear();
            work.wedge_curvatures.clear();
            work.energy_gradients.clear();
        }
        if needs_emt_factors {
            set_len_reuse(&mut work.emt_factors, count, 1.0);
        } else {
            work.emt_factors.clear();
        }
        if notch_delta {
            set_len_reuse(&mut work.cell_states_h0, count, 0.0_f32);
        } else {
            work.cell_states_h0.clear();
        }
        if cadherin {
            set_len_reuse(&mut work.cadherin_tags, count, [0.0_f64; CADHERIN_TERMS]);
            set_len_reuse(&mut work.cadherin_cohesiveness, count, 0.0);
        } else {
            work.cadherin_tags.clear();
            work.cadherin_cohesiveness.clear();
        }
        if trophallaxis.is_some() {
            set_len_reuse(&mut work.energies, count, 0.0);
        } else {
            work.energies.clear();
        }
        if velocity_alignment.is_some() {
            set_len_reuse(&mut work.velocities, count, [0.0, 0.0]);
        } else {
            work.velocities.clear();
        }

        let fill_chunk = |chunk: &[Working], out: ContactPrepChunk<'_>| -> Result<(), CoreError> {
            let mut live_genomes = if needs_genome {
                chunk
                    .first()
                    .map(|first| population.ascending_from(first.committed.id))
            } else {
                None
            };
            for (i, organism) in chunk.iter().enumerate() {
                out.pos[i] = organism.position;
                out.ids[i] = organism.committed.id.get();
                out.alive[i] = matches!(organism.vitality.fate()?, Fate::Survives);
                let genome = if let Some(walk) = live_genomes.as_mut() {
                    Some(walk.next(organism.committed.id).0.ok_or_else(|| {
                        CoreError::StateConflict {
                            operation: "read genome",
                            detail: format!("{} has no genome", organism.committed.id),
                        }
                    })?)
                } else {
                    None
                };
                if needs_affinities && let Some(genome) = genome {
                    out.aff[i] = *genome.traits().unit_affinity();
                }
                if pcp.is_some() {
                    let traits = genome.map(Genome::traits);
                    out.pol[i] = organism.committed.polarity;
                    out.pol_s[i] = traits.and_then(Traits::polarity_strength).unwrap_or(0.0);
                    out.wedge[i] = traits.and_then(Traits::wedge_curvature).unwrap_or(0.0);
                    out.grad[i] = organism.decision(decisions).gradients[0];
                }
                if needs_emt_factors {
                    out.emt[i] = effective_emt_factor(rules, organism.decision(decisions));
                }
                if notch_delta {
                    out.h0[i] = organism.decision(decisions).held.recurrent_state_array()[0];
                }
                if cadherin {
                    let cad = genome
                        .and_then(|g| g.traits().cadherin_traits())
                        .ok_or_else(|| CoreError::StateConflict {
                            operation: "contact",
                            detail: format!(
                                "{} is missing cadherin traits while cadherin-4d is enabled",
                                organism.committed.id
                            ),
                        })?;
                    out.cad_tag[i] = *cad.tag();
                    out.cad_coh[i] = cad.cohesiveness();
                }
                if trophallaxis.is_some() {
                    out.energies[i] = organism.budget.remaining();
                }
                if velocity_alignment.is_some() {
                    out.vels[i] = organism.velocity;
                }
            }
            Ok(())
        };

        let chunk_len = count.div_ceil(prep_used);
        let mut r_pos = work.positions.as_mut_slice();
        let mut r_ids = work.ids.as_mut_slice();
        let mut r_alive = work.alive.as_mut_slice();
        let mut r_aff = work.affinities.as_mut_slice();
        let mut r_pol = work.polarities.as_mut_slice();
        let mut r_pol_s = work.polarity_strengths.as_mut_slice();
        let mut r_wedge = work.wedge_curvatures.as_mut_slice();
        let mut r_grad = work.energy_gradients.as_mut_slice();
        let mut r_emt = work.emt_factors.as_mut_slice();
        let mut r_h0 = work.cell_states_h0.as_mut_slice();
        let mut r_cad_tag = work.cadherin_tags.as_mut_slice();
        let mut r_cad_coh = work.cadherin_cohesiveness.as_mut_slice();
        let mut r_energies = work.energies.as_mut_slice();
        let mut r_vels = work.velocities.as_mut_slice();

        let mut chunks_in = working.chunks(chunk_len);
        let head_in = chunks_in.next().unwrap_or(&[]);
        let take_head = head_in.len();
        let head_out = ContactPrepChunk {
            pos: split_prefix(&mut r_pos, take_head),
            ids: split_prefix(&mut r_ids, take_head),
            alive: split_prefix(&mut r_alive, take_head),
            aff: split_prefix(&mut r_aff, take_head),
            pol: split_prefix(&mut r_pol, take_head),
            pol_s: split_prefix(&mut r_pol_s, take_head),
            wedge: split_prefix(&mut r_wedge, take_head),
            grad: split_prefix(&mut r_grad, take_head),
            emt: split_prefix(&mut r_emt, take_head),
            h0: split_prefix(&mut r_h0, take_head),
            cad_tag: split_prefix(&mut r_cad_tag, take_head),
            cad_coh: split_prefix(&mut r_cad_coh, take_head),
            energies: split_prefix(&mut r_energies, take_head),
            vels: split_prefix(&mut r_vels, take_head),
        };

        let tail_count = chunks_in.len();
        let mut tail_results: Vec<Result<(), CoreError>> =
            (0..tail_count).map(|_| Ok(())).collect();
        let mut head_result = Ok(());
        let fill_chunk = &fill_chunk;
        flife_core::pool::scope_workers(workers, "contact prep", |scope| {
            for (chunk, res_slot) in chunks_in.zip(tail_results.iter_mut()) {
                let take = chunk.len();
                let out = ContactPrepChunk {
                    pos: split_prefix(&mut r_pos, take),
                    ids: split_prefix(&mut r_ids, take),
                    alive: split_prefix(&mut r_alive, take),
                    aff: split_prefix(&mut r_aff, take),
                    pol: split_prefix(&mut r_pol, take),
                    pol_s: split_prefix(&mut r_pol_s, take),
                    wedge: split_prefix(&mut r_wedge, take),
                    grad: split_prefix(&mut r_grad, take),
                    emt: split_prefix(&mut r_emt, take),
                    h0: split_prefix(&mut r_h0, take),
                    cad_tag: split_prefix(&mut r_cad_tag, take),
                    cad_coh: split_prefix(&mut r_cad_coh, take),
                    energies: split_prefix(&mut r_energies, take),
                    vels: split_prefix(&mut r_vels, take),
                };
                scope.spawn(move || {
                    *res_slot = fill_chunk(chunk, out);
                });
            }
            head_result = fill_chunk(head_in, head_out);
        })?;
        head_result?;
        for result in tail_results {
            result?;
        }
    }
    let dt = rules.step.seconds_per_tick();
    let pcp_params = pcp.map(|pol| PcpSweepParams {
        dt,
        torque_mobility: pol.torque_mobility,
        gradient_cue_strength: pol.gradient_cue_strength,
    });
    let trophallaxis_params = trophallaxis.map(|tr| TrophallaxisSweepParams {
        dt,
        conductance_per_second: tr.conductance_per_second,
        transfer_efficiency: tr.transfer_efficiency,
        reserve_energy: tr.reserve_energy,
        maximum_export_fraction: tr.maximum_export_fraction,
        kin_cosine_exponent: tr.kin_cosine_exponent,
        kin_threshold: tr.kin_threshold,
    });
    let velocity_alignment_params = velocity_alignment.map(|va| VelocityAlignmentSweepParams {
        strength: va.strength,
    });
    work.relax_v2_features(
        &rules.grid,
        bodies,
        ContactV2Sweep {
            pcp: pcp_params,
            emt_gate: needs_emt_factors,
            notch_delta,
            cadherin,
            trophallaxis: trophallaxis_params,
            velocity_alignment: velocity_alignment_params,
        },
        workers,
    )
}

/// Phases 6 and 7 for one organism: chemistry, maintenance, motion,
/// emission and the reproduction proposal, rechecking exhaustion after
/// each, with each stage's settlement from `stages`. Once a stage exhausts
/// the organism nothing later pays or acts. For the watched organism,
/// `record` is filled with each stage's settlement as the ledger is given
/// it. The organism's row is read, not written: the caller applies the
/// returned [`Settled`].
#[expect(
    clippy::too_many_arguments,
    reason = "ordered phases 6 and 7 stage runner including optional V2-11 byproducts and V2-15 trail deposits"
)]
fn settle_stages(
    rules: &Rules,
    organism: &Working,
    decision: &Decision,
    traits: &Traits,
    stages: &mut impl Stages,
    from: Tick,
    ledger: &mut impl Ledger,
    emissions: &mut Deposits,
    trail_emissions: Option<&mut Deposits>,
    byproducts: Option<&mut Deposits>,
    exchange_scratch: &mut ExchangeScratch,
    record: Option<&mut Option<Transactions>>,
) -> Result<(Settled, Option<BirthIntent>), CoreError> {
    let mut settled = Settled::of(organism);
    let mut footprint = CachedFootprint::new();
    let opening = settled.budget.remaining();
    let uptake = stages.uptake(rules, organism, &mut settled.budget)?;
    let (toxicity_lysed, toxicity_dissipated) = if let Some(lysis) = rules
        .v2
        .lysis()
        .filter(|lysis| lysis.toxicity_lysis_fraction > 0.0)
        && uptake.toxicity.paid > 0.0
    {
        let lysed =
            (lysis.toxicity_lysis_fraction * uptake.toxicity.paid).min(uptake.toxicity.paid);
        (lysed, uptake.toxicity.paid - lysed)
    } else {
        (0.0, uptake.toxicity.paid)
    };
    settled.toxicity_lysed = toxicity_lysed;
    let mut byproduct_staged = 0.0;
    if let (Some(waste_rule), Some(byproducts)) = (rules.v2.waste(), byproducts) {
        let unconverted = sub_down(uptake.absorbed, uptake.gain).max(0.0);
        let candidate = (waste_rule.byproduct_recycle_fraction * unconverted).min(unconverted);
        let retained_uptake = uptake.absorbed - candidate;
        if candidate > 0.0 && retained_uptake >= uptake.gain {
            let recurrent_h0 = decision.held.recurrent_state_array()[0];
            let a_eff = effective_affinity(
                traits,
                recurrent_h0,
                &rules.v2,
                rules.chemistry.affinity_norm_limit(),
            )?;
            let waste_dir = symplectic_waste_direction(
                &a_eff,
                rules.v2.active_carrier0_channels(),
                rules.chemistry.affinity_norm_limit(),
            )?;
            footprint.push_deposit(
                byproducts,
                &rules.grid,
                rules.exchange,
                organism.committed.id,
                organism.committed.position,
                candidate,
                candidate,
                &waste_dir,
                exchange_scratch,
            )?;
            if retained_uptake != 0.0 || uptake.gain != 0.0 {
                ledger.transfer(Transfer::Uptake, retained_uptake, uptake.gain)?;
            }
            if toxicity_dissipated != 0.0 {
                ledger.record(Flow::Toxicity, toxicity_dissipated)?;
            }
            byproduct_staged = candidate;
        } else {
            if uptake.absorbed != 0.0 || uptake.gain != 0.0 {
                ledger.transfer(Transfer::Uptake, uptake.absorbed, uptake.gain)?;
            }
            if toxicity_dissipated != 0.0 {
                ledger.record(Flow::Toxicity, toxicity_dissipated)?;
            }
        }
    } else if toxicity_lysed > 0.0 {
        if uptake.absorbed != 0.0 || uptake.gain != 0.0 {
            ledger.transfer(Transfer::Uptake, uptake.absorbed, uptake.gain)?;
        }
        if toxicity_dissipated != 0.0 {
            ledger.record(Flow::Toxicity, toxicity_dissipated)?;
        }
    } else {
        uptake.record(ledger)?;
    }
    let absorbed = uptake.absorbed;
    let mut record = record.map(|slot| {
        slot.insert(Transactions {
            tick: from,
            opening,
            uptake,
            byproduct_staged,
            maintenance: None,
            motion: None,
            emission: None,
            reproduction: None,
            tiny: 0.0,
            trophallaxis_delta: 0.0,
            closing: 0.0,
        })
    });
    if !settled
        .vitality
        .check(BudgetStage::Chemistry, &settled.budget)?
    {
        return Ok((settled, None));
    }
    let maintenance = stages.maintenance(rules, organism, &mut settled.budget)?;
    maintenance.record(ledger)?;
    if let Some(record) = record.as_deref_mut() {
        record.maintenance = Some(maintenance);
    }
    if !settled
        .vitality
        .check(BudgetStage::Maintenance, &settled.budget)?
    {
        return Ok((settled, None));
    }

    let moved = stages.movement(rules, organism, absorbed, &mut settled.budget)?;
    if moved.cost.paid != 0.0 {
        ledger.record(Flow::MotionCost, moved.cost.paid)?;
    }
    if let Some(record) = record.as_deref_mut() {
        record.motion = Some(moved);
    }
    settled.velocity = moved.velocity;
    settled.position = stages.displace(rules, organism, moved.velocity)?;
    if !settled
        .vitality
        .check(BudgetStage::Motion, &settled.budget)?
    {
        return Ok((settled, None));
    }

    let (emission, next_readiness, next_cooldown_deadline) = stages.emission(
        rules,
        organism,
        settled.position,
        settled.velocity,
        from,
        &mut settled.budget,
        emissions,
        trail_emissions,
        exchange_scratch,
        &mut footprint,
    )?;
    settled.emission_paid = emission.cost.paid;
    settled.emitted = emission.emitted();
    settled.secretory_readiness = next_readiness;
    settled.emission_cooldown_deadline = next_cooldown_deadline;
    if let Some(record) = record.as_deref_mut() {
        record.emission = Some(emission);
    }
    if !settled
        .vitality
        .check(BudgetStage::Emission, &settled.budget)?
    {
        return Ok((settled, None));
    }

    let parent = ParentState {
        id: organism.committed.id,
        lineage: organism.committed.lineage,
        generation: organism.committed.generation,
        position: settled.position,
        cooldown_deadline: organism.cooldown_deadline,
    };
    let proposal = stages.propose(rules, organism, &parent, from, &settled.budget)?;
    if let Some(record) = record {
        // A viable attempt's outcome is phase 8's.
        record.reproduction = match proposal {
            ReproductionProposal::CoolingDown { deadline } => {
                Some(ReproductionOutcome::CoolingDown { deadline })
            }
            ReproductionProposal::NoAttempt => Some(ReproductionOutcome::NoAttempt),
            ReproductionProposal::Unviable(why) => Some(ReproductionOutcome::Unviable(why)),
            ReproductionProposal::Exhausted | ReproductionProposal::Intent(_) => None,
        };
    }
    let finalized_intent = if let ReproductionProposal::Intent(intent) = proposal {
        let finalized = finalize_birth_intent(
            rules,
            organism,
            decision,
            Some(traits),
            settled.velocity,
            intent,
        )?;
        settled.has_intent = true;
        Some(finalized)
    } else {
        None
    };
    Ok((settled, finalized_intent))
}

#[cfg(test)]
mod tests {
    use super::{Settled, Working, all_f32_finite, compute_tile_compositions};
    use flife_field::state::CHANNELS;
    use flife_field::{BufferLimits, FieldGrid, FieldState};
    use flife_neural::{DecodedActions, Emission};

    #[test]
    fn working_settled_and_emission_layouts_stay_compact() {
        // `Working` and `Settled` must stay compact by keeping `BirthIntent`
        // out-of-band (200 B/organism saved in `Scratch::working`).
        assert!(
            size_of::<Working>() <= 208,
            "Working grew to {} bytes",
            size_of::<Working>()
        );
        assert!(
            size_of::<Settled>() <= 112,
            "Settled grew to {} bytes",
            size_of::<Settled>()
        );
        assert_eq!(
            core::mem::offset_of!(Emission, spend_fraction),
            0,
            "Emission::spend_fraction should sit ahead of direction for cache locality"
        );
        assert_eq!(size_of::<Emission>(), 264);
        assert!(
            core::mem::offset_of!(DecodedActions, emission) <= 32,
            "DecodedActions::emission should share the front cache line with attempt_probability"
        );
    }

    #[test]
    fn published_rows_match_fresh_gathers_across_turnover_and_cancelled_removals() {
        use super::{Advance, Arrangement, Intervention, NumericalProfile, Stepped, World};
        use crate::lifecycle::Disposition;
        use flife_core::{RunConfig, validate};

        let mut config =
            RunConfig::from_toml(include_str!("../../../presets/reference-small-world.toml"))
                .expect("preset");
        config.world.width = 32.0;
        config.world.height = 32.0;
        config.world.grid_width = 32;
        config.world.grid_height = 32;
        config.population.initial_count = 32;
        config.population.maximum_count = 64;
        config.sources.count = 2;
        config.sources.sigma_world_units = 3.0;
        config.controller.evaluation_interval_ticks = 4;
        let config = validate(config).expect("small ecology");
        let profile = NumericalProfile::reference_f32().expect("reference profile");
        for arrangement in [Arrangement::Compact, Arrangement::FreeList] {
            let mut reused = World::found(&config, arrangement, profile).expect("world");
            let mut gathered = World::found(&config, arrangement, profile).expect("world");
            for tick in 0..6 {
                let mut commands = Vec::new();
                if tick == 1 || tick == 3 {
                    let first = reused.population().iter().next().expect("live organism");
                    commands.push(Intervention::RemoveOrganisms {
                        center: first.position,
                        radius: 0.001,
                        disposition: Disposition::Remove,
                    });
                    commands.push(Intervention::IntroduceOrganisms {
                        cell: [4, 5],
                        count: 2,
                        energy: 3.0,
                    });
                }
                if tick == 3 {
                    let before = reused.digest();
                    let Advance::Ready(candidate) =
                        reused.advance_with(&commands).expect("advance")
                    else {
                        panic!("unexpected capacity pause");
                    };
                    candidate.cancel();
                    assert_eq!(reused.digest(), before);
                    commands.clear();
                }
                gathered.scratch.survivors_published = false;
                let Stepped::Published(expected) = gathered.step_with(&commands).expect("gather")
                else {
                    panic!("unexpected capacity pause");
                };
                let Stepped::Published(actual) = reused.step_with(&commands).expect("reuse") else {
                    panic!("unexpected capacity pause");
                };
                assert_eq!(actual, expected);
                assert_eq!(reused.digest(), gathered.digest());
                if tick == 1 {
                    assert!(!actual.deaths.is_empty());
                    assert_eq!(actual.introductions.len(), 2);
                }
            }
        }
    }

    #[test]
    fn all_f32_finite_matches_std_across_special_values_and_lengths() {
        let valid = [
            0.0_f32,
            -0.0_f32,
            1.0,
            -1.0,
            f32::MIN_POSITIVE,
            f32::from_bits(1),           // smallest positive subnormal
            f32::from_bits(0x8000_0001), // smallest negative subnormal
            f32::MAX,
            f32::MIN,
        ];
        let invalid = [
            f32::INFINITY,
            f32::NEG_INFINITY,
            f32::NAN,
            f32::from_bits(0x7F80_0001), // signaling NaN +
            f32::from_bits(0xFF80_0001), // signaling NaN -
            f32::from_bits(0xFFFF_FFFF), // all-ones NaN
        ];
        for len in [0_usize, 1, 2, 3, 4, 5, 7, 8, 104, 107, 128] {
            let mut buf: Vec<f32> = (0..len).map(|i| valid[i % valid.len()]).collect();
            assert!(all_f32_finite(&buf), "len={len} all finite");
            for &bad in &invalid {
                for pos in [0, len / 2, len.saturating_sub(1)] {
                    if pos < len {
                        let prev = buf[pos];
                        buf[pos] = bad;
                        assert!(
                            !all_f32_finite(&buf),
                            "len={len} pos={pos} bad={:#x}",
                            bad.to_bits()
                        );
                        buf[pos] = prev;
                    }
                }
            }
        }
    }

    #[test]
    fn compute_tile_compositions_matches_scalar_across_contig_row_jumps_sparse_and_zero_energy() {
        let grid = FieldGrid::new(64, 64, 64.0, 64.0).expect("grid");
        let limits = BufferLimits::host();

        // Test single-carrier (32 active channels) and dual-carrier (24 active channels).
        for &(planes, expected_active) in &[(33_u32, 32_usize), (34_u32, 24_usize)] {
            let mut field = FieldState::zeroed_with_planes(grid, planes, &limits).expect("field");
            let total_cells = field.energy().len();
            let active = field.carrier0_moments_count();
            assert_eq!(active, expected_active, "planes={planes}");

            // Populate field with varied positive and zero energies and non-trivial moments.
            let mut lcg = 0x1234_5678_9ABC_DEF0_u64;
            let mut next_f32 = || {
                lcg = lcg
                    .wrapping_mul(6_364_136_223_846_793_005)
                    .wrapping_add(1_442_695_040_888_963_407);
                ((lcg >> 40) as f32) / 16_777_216.0
            };
            for c in 0..total_cells {
                let e = if c % 37 == 0 {
                    0.0
                } else {
                    0.01 + next_f32() * 5.0
                };
                field.as_mut_slice()[c] = e;
            }
            for p in 1..planes as usize {
                let base = p * total_cells;
                for c in 0..total_cells {
                    let sign = if (p + c) % 2 == 0 { 1.0 } else { -1.0 };
                    field.as_mut_slice()[base + c] = sign * (next_f32() * 0.25);
                }
            }

            // Build a mixed index sequence exercising:
            //  1) long contiguous rows (34, 65 odd, 66 full 1024² halo row, 70 > COMP_BATCH=32),
            //  2) short contiguous runs (7 cells) followed by row jump (+64),
            //  3) sparse non-contiguous cells with small gaps (2..5 apart),
            //  4) zero-energy cells (c % 37 == 0) interleaved inside contiguous and sparse runs,
            //  5) tail cells near total_cells - 1.
            let mut cells: Vec<u32> = Vec::new();
            // Dense 34-cell row without zeros (avoiding 37*k by starting at 38..72)
            for c in 38..72 {
                cells.push(c);
            }
            // Full 66-cell halo row (256..322, includes zero-energy cells 259 and 296)
            for c in 256..322 {
                cells.push(c);
            }
            // Odd 65-cell contiguous run (512..577)
            for c in 512..577 {
                cells.push(c);
            }
            // 70-cell contiguous run crossing COMP_BATCH=32 -> 32 + 32 + 6 split (1024..1094)
            for c in 1024..1094 {
                cells.push(c);
            }
            // Row jump to row 2 (130..164)
            for c in 130..164 {
                cells.push(c);
            }
            // 7-cell contiguous run then row jump (+64)
            for c in 200..207 {
                cells.push(c);
            }
            // Sparse gaps 2..5 apart (includes multiples of 37 -> zero-energy!)
            let mut cur = 1500_u32;
            for step in 0..45_u32 {
                cells.push(cur);
                cur += 2 + (step % 4);
            }
            // Contiguous run containing a zero-energy cell (74 = 2*37)
            for c in 70..82 {
                cells.push(c);
            }
            // End-of-grid boundary cells
            for c in (total_cells as u32 - 5)..(total_cells as u32) {
                cells.push(c);
            }

            // Pre-poison output buffer to ensure active and inactive channels are written cleanly.
            let mut got = vec![[f64::NAN; CHANNELS]; cells.len()];
            compute_tile_compositions(&field, &cells, &mut got).expect("compute");

            let all = field.as_slice();
            for (idx, &cell_u32) in cells.iter().enumerate() {
                let c = cell_u32 as usize;
                let e = f64::from(all[c]);
                let mut expected = [0.0_f64; CHANNELS];
                if e > 0.0 {
                    for ch in 0..active {
                        expected[ch] = f64::from(all[(ch + 1) * total_cells + c]) / e;
                    }
                }
                for ch in 0..CHANNELS {
                    assert_eq!(
                        got[idx][ch].to_bits(),
                        expected[ch].to_bits(),
                        "planes={planes} idx={idx} cell={c} ch={ch}: got={} expected={}",
                        got[idx][ch],
                        expected[ch]
                    );
                }
            }
        }
    }

    #[test]
    fn fused_v1_pass2_stage45_matches_reference_and_enforces_finiteness() {
        use super::{
            ACTION_WIDTH, Arrangement, ControllerBackend, ControllerJob, ControllerScratch,
            CoreError, FlatControllerJob, FlatOutputs, NumericalProfile, RawOutputs, Stepped,
            ValidatedConfig, World,
        };
        use std::num::NonZeroUsize;

        #[derive(Debug)]
        struct MockOverlapFlatBackend {
            poison_nan: Option<(usize, usize)>,
            defer_row: Option<usize>,
            fail_eval: bool,
        }

        impl ControllerBackend for MockOverlapFlatBackend {
            fn describe(&self) -> String {
                "mock-overlap-flat-f32".to_owned()
            }
            fn resident_bytes(&self) -> u64 {
                0
            }
            fn forget(&mut self) {}
            fn supports_flat_f32(&self) -> bool {
                true
            }
            fn prefers_cpu_overlap(&self) -> bool {
                true
            }
            fn evaluate(
                &mut self,
                _jobs: &[ControllerJob<'_>],
                _outputs: &mut Vec<Option<RawOutputs>>,
            ) -> Result<(), CoreError> {
                Err(CoreError::MissingCapability {
                    capability: "legacy evaluate unused".to_owned(),
                })
            }
            fn evaluate_flat_f32(
                &mut self,
                jobs: &[FlatControllerJob<'_>],
                input_width: usize,
                inputs_f32: &[f32],
                _inputs_finite: &[u8],
                outputs: &mut FlatOutputs,
            ) -> Result<(), CoreError> {
                if self.fail_eval {
                    return Err(CoreError::MissingCapability {
                        capability: "simulated mid-tick device failure".to_owned(),
                    });
                }
                outputs.prepare(jobs.len(), ACTION_WIDTH)?;
                let mut scratch = ControllerScratch::default();
                let mut wide = vec![0.0_f64; input_width];
                for (i, job) in jobs.iter().enumerate() {
                    let row = &inputs_f32[i * input_width..(i + 1) * input_width];
                    for (dst, &v) in wide.iter_mut().zip(row) {
                        *dst = f64::from(v);
                    }
                    let raw = job.controller.evaluate_raw(&wide, &mut scratch)?;
                    outputs.values[i * ACTION_WIDTH..(i + 1) * ACTION_WIDTH]
                        .copy_from_slice(raw.as_slice());
                    outputs.valid[i] = u8::from(self.defer_row != Some(i));
                }
                if let Some((row, col)) = self.poison_nan
                    && row < jobs.len()
                    && col < ACTION_WIDTH
                {
                    outputs.values[row * ACTION_WIDTH + col] = f32::NAN;
                }
                Ok(())
            }
        }

        const PRESET: &str = include_str!("../../../presets/reference-small-world.toml");
        // High maintenance + low founder energy forces Stage 1-3 deaths alongside
        // live emitters while `grid >= 32_768`, `initial_count >= 8_192`, and
        // `maximum_count = 24_576` activate spatial Pass 1 + `pre_settle_stage123`
        // + fused V1 accel + fused V1 Pass-2/Stage 4-5.
        let toml = PRESET
            .replace("width = 128.0", "width = 256.0")
            .replace("grid_width = 128", "grid_width = 256")
            .replace("initial_count = 4096", "initial_count = 8192")
            .replace("maximum_count = 16384", "maximum_count = 24576")
            .replace("initial_energy = 2.0", "initial_energy = 0.05")
            .replace(
                "basal_energy_per_second = 0.8",
                "basal_energy_per_second = 4.0",
            );
        let validated = ValidatedConfig::from_toml(&toml).expect("validate config");
        let profile = NumericalProfile::reference_f32().expect("profile");

        let mut reference =
            World::found(&validated, Arrangement::FreeList, profile).expect("ref world");
        reference
            .set_cpu_workers(NonZeroUsize::new(1).expect("1"))
            .expect("1 worker");

        let mut fused =
            World::found(&validated, Arrangement::FreeList, profile).expect("fused world");
        fused
            .set_cpu_workers(NonZeroUsize::new(4).expect("4"))
            .expect("4 workers");
        fused.set_controller_backend(Some(Box::new(MockOverlapFlatBackend {
            poison_nan: None,
            defer_row: None,
            fail_eval: false,
        })));
        assert!(
            !fused.scratch.settle_tiles.is_empty(),
            "test world must activate settle_tiles for pre_settle_stage123"
        );
        let founded_footprint = fused.allocated();
        // Pre-populate `decisions` to full initial length so step 0 also proves
        // neither Pass 1 nor Pass 2 ever touches `decisions`.
        fused
            .scratch
            .decisions
            .resize(fused.population.len(), super::Decision::empty());

        let mut saw_death = false;
        let mut saw_emission = false;
        let mut fused_steps = 0_usize;
        for step_idx in 0..3 {
            let live_before = fused.population.len();
            // Poison every field of `decisions` so any step that touches
            // `Scratch::decisions` fails immediately.
            for dec in &mut fused.scratch.decisions {
                dec.actions.attempt_probability = f64::NAN;
                dec.gradients = [[f64::NAN; 2]; super::RESPONSE_TERMS];
                dec.evaluated = false;
            }
            let Stepped::Published(ref_rep) = reference.step().expect("ref step") else {
                panic!("ref paused");
            };
            let Stepped::Published(fused_rep) = fused.step().expect("fused step") else {
                panic!("fused paused");
            };
            assert_eq!(
                fused.allocated().scratch,
                founded_footprint.scratch,
                "step {step_idx}: fused accel must not grow Scratch footprint"
            );
            if live_before >= super::SPATIAL_PASS1_MIN_ROWS {
                assert!(
                    fused.scratch.decisions.iter().all(|d| {
                        d.actions.attempt_probability.is_nan()
                            && !d.evaluated
                            && d.gradients[0][0].is_nan()
                            && d.gradients[super::RESPONSE_TERMS - 1][1].is_nan()
                    }),
                    "step {step_idx}: entire Scratch::decisions must remain untouched on fused V1 path"
                );
                fused_steps += 1;
            }
            assert_eq!(
                fused.digest(),
                reference.digest(),
                "step {step_idx}: digest mismatch"
            );
            assert_eq!(fused_rep.deaths, ref_rep.deaths, "step {step_idx}: deaths");
            assert_eq!(
                fused_rep.emitted, ref_rep.emitted,
                "step {step_idx}: emitters"
            );
            assert_eq!(
                fused.population.len(),
                reference.population.len(),
                "step {step_idx}: live count"
            );
            for (f_org, r_org) in fused.population.iter().zip(reference.population.iter()) {
                assert_eq!(
                    f_org.held, r_org.held,
                    "step {step_idx}: held output mismatch for {}",
                    f_org.id
                );
            }
            saw_death |= !fused_rep.deaths.is_empty();
            saw_emission |= fused_rep.emitted > 0;
        }
        assert!(
            fused_steps >= 2,
            "expected at least 2 fused steps, saw {fused_steps}"
        );
        assert!(
            saw_death,
            "expected at least one death to exercise dead-row path"
        );
        assert!(saw_emission, "expected at least one emission");

        // Partial deferral (`valid[row] == 0`) while `fused_v1_accel` skipped
        // writing `decisions[..].evaluated` in Pass 1 must still decode every
        // organism in Pass 2 and match the single-worker reference bit-for-bit.
        let mut defer_ref =
            World::found(&validated, Arrangement::FreeList, profile).expect("defer ref");
        defer_ref
            .set_cpu_workers(NonZeroUsize::new(1).expect("1"))
            .expect("1");
        let mut defer_world =
            World::found(&validated, Arrangement::FreeList, profile).expect("defer world");
        defer_world
            .set_cpu_workers(NonZeroUsize::new(4).expect("4"))
            .expect("4");
        defer_world.set_controller_backend(Some(Box::new(MockOverlapFlatBackend {
            poison_nan: None,
            defer_row: Some(13),
            fail_eval: false,
        })));
        let _ = defer_ref.step().expect("defer ref step");
        let _ = defer_world.step().expect("defer world step");
        assert_eq!(defer_world.digest(), defer_ref.digest());

        // Mid-tick device error under `fused_v1_accel`: both normal V1
        // (`grants_applied == true` -> `Batched::Recovered`) and
        // `field-ecology-v1-chemistry-only` (`grants_applied == false` ->
        // `Batched::Device` + `reset_for_fallback`) must fall back cleanly to
        // reference execution and match 1-worker digests bit-for-bit.
        let mut fail_world =
            World::found(&validated, Arrangement::FreeList, profile).expect("fail world");
        fail_world
            .set_cpu_workers(NonZeroUsize::new(4).expect("4"))
            .expect("4");
        fail_world.set_controller_backend(Some(Box::new(MockOverlapFlatBackend {
            poison_nan: None,
            defer_row: None,
            fail_eval: true,
        })));
        let _ = fail_world.step().expect("fail recover step");
        assert_eq!(fail_world.digest(), defer_ref.digest());
        assert!(fail_world.controller_report().failure.is_some());

        let chem_only_toml = toml.replace(
            "model = \"field-ecology-v1\"",
            "model = \"field-ecology-v1-chemistry-only\"",
        );
        let chem_validated =
            ValidatedConfig::from_toml(&chem_only_toml).expect("validate chemistry-only");
        let mut chem_ref =
            World::found(&chem_validated, Arrangement::FreeList, profile).expect("chem ref");
        chem_ref
            .set_cpu_workers(NonZeroUsize::new(1).expect("1"))
            .expect("1");
        let mut chem_ok =
            World::found(&chem_validated, Arrangement::FreeList, profile).expect("chem ok");
        chem_ok
            .set_cpu_workers(NonZeroUsize::new(4).expect("4"))
            .expect("4");
        chem_ok.set_controller_backend(Some(Box::new(MockOverlapFlatBackend {
            poison_nan: None,
            defer_row: None,
            fail_eval: false,
        })));
        let mut chem_fail =
            World::found(&chem_validated, Arrangement::FreeList, profile).expect("chem fail");
        chem_fail
            .set_cpu_workers(NonZeroUsize::new(4).expect("4"))
            .expect("4");
        chem_fail.set_controller_backend(Some(Box::new(MockOverlapFlatBackend {
            poison_nan: None,
            defer_row: None,
            fail_eval: true,
        })));
        let _ = chem_ref.step().expect("chem ref step");
        let _ = chem_ok.step().expect("chem ok step");
        let _ = chem_fail.step().expect("chem fail step");
        assert_eq!(chem_ok.digest(), chem_ref.digest());
        assert_eq!(chem_fail.digest(), chem_ref.digest());
        assert!(chem_fail.controller_report().failure.is_some());

        // A backend returning `valid = 1` with `NaN` in `values` is a backend
        // fault. Normal V1 finds it after the field was debited and replays the
        // saved inputs; chemistry-only finds it before. Both must publish the
        // reference's tick and report the fault.
        for (config, expected) in [
            (&validated, defer_ref.digest()),
            (&chem_validated, chem_ref.digest()),
        ] {
            let mut fault_world =
                World::found(config, Arrangement::FreeList, profile).expect("fault world");
            fault_world
                .set_cpu_workers(NonZeroUsize::new(4).expect("4"))
                .expect("4 workers");
            fault_world.set_controller_backend(Some(Box::new(MockOverlapFlatBackend {
                poison_nan: Some((5, 17)),
                defer_row: None,
                fail_eval: false,
            })));
            let _ = fault_world.step().expect("recovered step");
            assert_eq!(fault_world.digest(), expected);
            let report = fault_world.controller_report();
            assert_eq!(report.reference_ticks, 1);
            assert!(
                report
                    .failure
                    .as_deref()
                    .is_some_and(|failure| failure.contains("held controller output")),
                "the nonfinite batch must be reported"
            );
        }
    }

    #[test]
    fn fused_gpu_dots_stage1to5_split_matches_reference_and_enforces_finiteness() {
        use super::{
            ACTION_WIDTH, Arrangement, BufferLimits, CHANNELS, ControllerBackend, ControllerJob,
            ControllerScratch, CoreError, FUSED_CHEMISTRY_CELL_WORDS, FUSED_CHEMISTRY_DOT_WORDS,
            FUSED_CHEMISTRY_SKIP_CELL, FieldGrid, FieldState, FlatOutputs, FusedSensorField,
            Intrinsic, NumericalProfile, RawOutputs, SENSOR_WIDTH, SensedControllerJob,
            SensedOrganismDynamic, SensorPyramid, Stepped, ValidatedConfig, World,
            observe_for_controller,
        };
        use flife_field::pyramid::PLANES;
        use std::num::NonZeroUsize;

        use std::sync::{
            Arc,
            atomic::{AtomicUsize, Ordering},
        };

        #[derive(Debug)]
        struct MockFusedGpuDotsBackend {
            staged_field: Vec<f32>,
            staged_cells: usize,
            staged_affinities: Vec<[f64; CHANNELS]>,
            staged_evals: Vec<[f32; ACTION_WIDTH]>,
            staged_accels: Vec<[f64; 2]>,
            poison_nans: Vec<(usize, usize)>,
            dots_calls: Arc<AtomicUsize>,
        }

        impl MockFusedGpuDotsBackend {
            fn new(poison_nans: Vec<(usize, usize)>, dots_calls: Arc<AtomicUsize>) -> Self {
                Self {
                    staged_field: Vec::new(),
                    staged_cells: 0,
                    staged_affinities: Vec::new(),
                    staged_evals: Vec::new(),
                    staged_accels: Vec::new(),
                    poison_nans,
                    dots_calls,
                }
            }
        }

        impl ControllerBackend for MockFusedGpuDotsBackend {
            fn describe(&self) -> String {
                "mock-fused-gpu-dots-v1".to_owned()
            }
            fn resident_bytes(&self) -> u64 {
                0
            }
            fn forget(&mut self) {
                self.staged_field.clear();
                self.staged_affinities.clear();
                self.staged_evals.clear();
                self.staged_accels.clear();
            }
            fn supports_flat_f32(&self) -> bool {
                true
            }
            fn prefers_cpu_overlap(&self) -> bool {
                true
            }
            fn supports_fused_sensed_v1(&self) -> bool {
                true
            }
            fn supports_fused_chemistry_dots_v1(&self) -> bool {
                true
            }
            fn evaluate(
                &mut self,
                _jobs: &[ControllerJob<'_>],
                _outputs: &mut Vec<Option<RawOutputs>>,
            ) -> Result<(), CoreError> {
                Err(CoreError::MissingCapability {
                    capability: "legacy evaluate unused".to_owned(),
                })
            }
            fn evaluate_flat_f32(
                &mut self,
                jobs: &[super::FlatControllerJob<'_>],
                input_width: usize,
                inputs_f32: &[f32],
                _inputs_finite: &[u8],
                outputs: &mut FlatOutputs,
            ) -> Result<(), CoreError> {
                outputs.prepare(jobs.len(), ACTION_WIDTH)?;
                let mut scratch = ControllerScratch::default();
                let mut wide = vec![0.0_f64; input_width];
                for (i, job) in jobs.iter().enumerate() {
                    let row = &inputs_f32[i * input_width..(i + 1) * input_width];
                    for (dst, &v) in wide.iter_mut().zip(row) {
                        *dst = f64::from(v);
                    }
                    let raw = job.controller.evaluate_raw(&wide, &mut scratch)?;
                    outputs.values[i * ACTION_WIDTH..(i + 1) * ACTION_WIDTH]
                        .copy_from_slice(raw.as_slice());
                    outputs.valid[i] = 1;
                }
                Ok(())
            }
            fn stage_fused_sensed_keys_v1<'a>(
                &mut self,
                field: &FusedSensorField<'_>,
                keys: &[super::SensedControllerKey],
                dynamic: &[SensedOrganismDynamic],
                outputs: &mut FlatOutputs,
                resolve_job: &(dyn Fn(usize) -> Result<SensedControllerJob<'a>, CoreError> + Sync),
            ) -> Result<bool, CoreError> {
                outputs.prepare(keys.len(), ACTION_WIDTH)?;
                let gw = usize::try_from(field.grid_width).expect("gw");
                let gh = usize::try_from(field.grid_height).expect("gh");
                let cells = gw * gh;
                let grid = FieldGrid::new(
                    field.grid_width,
                    field.grid_height,
                    field.world_width,
                    field.world_height,
                )
                .expect("grid");
                let limits = BufferLimits::host();
                let mut state = FieldState::zeroed(grid, &limits).expect("field state");
                state
                    .energy_mut()
                    .copy_from_slice(&field.field_f32[..cells]);
                state
                    .moments_mut()
                    .copy_from_slice(&field.field_f32[cells..(CHANNELS + 1) * cells]);
                let mut pyramid = SensorPyramid::new(grid, field.levels, &limits).expect("pyramid");
                pyramid.build(&state).expect("build pyramid");
                let view = pyramid.view(&state).expect("pyramid view");

                self.staged_field.clear();
                self.staged_field.extend_from_slice(field.field_f32);
                self.staged_cells = cells;
                self.staged_affinities.clear();
                self.staged_evals.clear();
                self.staged_accels.clear();

                let mut scratch = ControllerScratch::default();
                let mut wide = [0.0_f64; SENSOR_WIDTH];
                for (i, dyn_row) in dynamic.iter().enumerate() {
                    let job = resolve_job(i)?;
                    let raw = view
                        .sample(dyn_row.position, job.sensing_scale)
                        .expect("sense");
                    let intrinsic = Intrinsic {
                        energy: dyn_row.energy,
                        age_seconds: dyn_row.age_seconds,
                        velocity: dyn_row.velocity,
                        energy_change_per_second: dyn_row.energy_change_per_second,
                    };
                    let obs =
                        observe_for_controller(&raw, &intrinsic, &field.scales).expect("observe");
                    let mut ax = 0.0_f64;
                    let mut ay = 0.0_f64;
                    for p in 0..PLANES {
                        let w = job.motion_response[p];
                        let [gx, gy] = obs.gradients[p];
                        ax += w * gx;
                        ay += w * gy;
                    }
                    self.staged_accels.push([ax, ay]);
                    self.staged_affinities.push(*job.affinity);
                    for (dst, &v) in wide.iter_mut().zip(&obs.inputs) {
                        *dst = f64::from(v as f32);
                    }
                    let raw = job.controller.evaluate_raw(&wide, &mut scratch)?;
                    let mut arr = [0.0_f32; ACTION_WIDTH];
                    arr.copy_from_slice(raw.as_slice());
                    self.staged_evals.push(arr);
                }
                Ok(true)
            }
            fn finish_staged_fused_sensed_keys_v1(
                &mut self,
                _field: &FusedSensorField<'_>,
                _dynamic: &[SensedOrganismDynamic],
                outputs: &mut FlatOutputs,
                accel_out: &mut [[f64; 2]],
                sensor_valid_out: &mut [u8],
            ) -> Result<(), CoreError> {
                let n = self.staged_evals.len();
                for i in 0..n {
                    outputs.values[i * ACTION_WIDTH..(i + 1) * ACTION_WIDTH]
                        .copy_from_slice(&self.staged_evals[i]);
                    outputs.valid[i] = 1;
                    accel_out[i] = self.staged_accels[i];
                    sensor_valid_out[i] = 1;
                }
                for &(row, col) in &self.poison_nans {
                    if row < n && col < ACTION_WIDTH {
                        outputs.values[row * ACTION_WIDTH + col] = f32::NAN;
                    }
                }
                Ok(())
            }
            fn run_fused_chemistry_dots_v1(
                &mut self,
                cells_words: &[u32],
                dots_out_words: &mut [u32],
            ) -> Result<bool, CoreError> {
                let n = self.staged_affinities.len();
                let cells = self.staged_cells;
                for i in 0..n {
                    let aff = &self.staged_affinities[i];
                    for k in 0..FUSED_CHEMISTRY_CELL_WORDS {
                        let cell = cells_words[i * FUSED_CHEMISTRY_CELL_WORDS + k];
                        let dot = if cell == FUSED_CHEMISTRY_SKIP_CELL {
                            0.0_f64
                        } else {
                            let c_idx = cell as usize;
                            let e = f64::from(self.staged_field[c_idx]);
                            if e > 0.0 {
                                let mut acc = 0.0_f64;
                                for ch in 0..CHANNELS {
                                    let m = f64::from(self.staged_field[(ch + 1) * cells + c_idx]);
                                    acc += aff[ch] * (m / e);
                                }
                                acc
                            } else {
                                0.0_f64
                            }
                        };
                        let bits = dot.to_bits();
                        let base = i * FUSED_CHEMISTRY_DOT_WORDS + k * 2;
                        dots_out_words[base] = bits as u32;
                        dots_out_words[base + 1] = (bits >> 32) as u32;
                    }
                }
                self.dots_calls.fetch_add(1, Ordering::Relaxed);
                Ok(true)
            }
        }

        const PRESET: &str = include_str!("../../../presets/reference-small-world.toml");
        // Exercise deaths, tiny reservoirs, emissions, AND births in the same
        // multi-step window on an 8,192-organism world with `settle_tiles` active.
        let toml = PRESET
            .replace("width = 128.0", "width = 256.0")
            .replace("grid_width = 128", "grid_width = 256")
            .replace("initial_count = 4096", "initial_count = 8192")
            .replace("maximum_count = 16384", "maximum_count = 24576")
            .replace("initial_energy = 2.0", "initial_energy = 0.09")
            .replace(
                "basal_energy_per_second = 0.8",
                "basal_energy_per_second = 4.5",
            )
            .replace("birth_energy = 0.05", "birth_energy = 0.002")
            .replace("minimum_child_energy = 0.3", "minimum_child_energy = 0.004")
            .replace(
                "minimum_parent_energy_after_split = 0.3",
                "minimum_parent_energy_after_split = 0.004",
            )
            .replace(
                "minimum_parent_energy_before_attempt = 3.0",
                "minimum_parent_energy_before_attempt = 0.015",
            )
            .replace(
                "maximum_attempt_rate_per_second = 1.0",
                "maximum_attempt_rate_per_second = 32.0",
            )
            .replace("cooldown_seconds = 0.5", "cooldown_seconds = 0.0078125");
        let validated = ValidatedConfig::from_toml(&toml).expect("validate config");
        let profile = NumericalProfile::reference_f32().expect("profile");

        let mut reference =
            World::found(&validated, Arrangement::FreeList, profile).expect("ref world");
        reference
            .set_cpu_workers(NonZeroUsize::new(1).expect("1"))
            .expect("1 worker");

        let mut fused =
            World::found(&validated, Arrangement::FreeList, profile).expect("fused world");
        fused
            .set_cpu_workers(NonZeroUsize::new(4).expect("4"))
            .expect("4 workers");
        let dots_calls = Arc::new(AtomicUsize::new(0));
        fused.set_controller_backend(Some(Box::new(MockFusedGpuDotsBackend::new(
            Vec::new(),
            Arc::clone(&dots_calls),
        ))));
        assert!(
            !fused.scratch.settle_tiles.is_empty(),
            "test world must activate settle_tiles for fused Stage 1-5 + split"
        );
        let founded_scratch = fused.allocated().scratch;

        let mut steady_scratch = None;
        let mut saw_death_fused = false;
        let mut saw_birth_fused = false;
        let mut saw_emission_fused = false;
        let mut expected_fused_steps = 0_usize;
        for step_idx in 0..4 {
            let live_before = fused.population.len();
            let dots_before = dots_calls.load(Ordering::Relaxed);
            let Stepped::Published(ref_rep) = reference.step().expect("ref step") else {
                panic!("ref paused");
            };
            let Stepped::Published(fused_rep) = fused.step().expect("fused step") else {
                panic!("fused paused");
            };
            let used_fused = dots_calls.load(Ordering::Relaxed) > dots_before;
            if live_before >= super::SPATIAL_PASS1_MIN_ROWS {
                assert!(
                    used_fused,
                    "step {step_idx}: live {live_before} >= {} must execute GPU chemistry dots Stage 1-5 + split path",
                    super::SPATIAL_PASS1_MIN_ROWS
                );
                expected_fused_steps += 1;
                saw_death_fused |= !fused_rep.deaths.is_empty();
                saw_birth_fused |= !fused_rep.births.is_empty();
                saw_emission_fused |= fused_rep.emitted > 0;
            }
            let cur_scratch = fused.allocated().scratch;
            assert!(
                cur_scratch <= founded_scratch,
                "step {step_idx}: fused GPU-dots Stage 1-5 + split must not exceed founded Scratch ({cur_scratch} > {founded_scratch})"
            );
            if used_fused {
                if let Some(prev) = steady_scratch {
                    assert_eq!(
                        cur_scratch, prev,
                        "step {step_idx}: steady-state Scratch footprint must not grow"
                    );
                } else {
                    steady_scratch = Some(cur_scratch);
                }
            }
            assert_eq!(
                fused.digest(),
                reference.digest(),
                "step {step_idx}: 0-ULP digest mismatch"
            );
            assert_eq!(fused_rep.deaths, ref_rep.deaths, "step {step_idx}: deaths");
            assert_eq!(
                fused_rep.births.len(),
                ref_rep.births.len(),
                "step {step_idx}: births"
            );
            assert_eq!(
                fused_rep.emitted, ref_rep.emitted,
                "step {step_idx}: emitters"
            );
            assert_eq!(
                fused.population.len(),
                reference.population.len(),
                "step {step_idx}: live count"
            );
        }
        assert!(
            expected_fused_steps >= 2,
            "expected at least 2 fused GPU-dots steps, got {expected_fused_steps}"
        );
        assert_eq!(
            dots_calls.load(Ordering::Relaxed),
            expected_fused_steps,
            "dots_calls must match fused steps"
        );
        assert!(
            saw_death_fused,
            "expected at least one death on fused Stage 1-5 + split"
        );
        assert!(
            saw_birth_fused,
            "expected at least one birth on fused Stage 1-5 + split"
        );
        assert!(
            saw_emission_fused,
            "expected at least one emission on fused Stage 1-5 + split"
        );
        assert_eq!(fused.controller_report().deferred, 0);
        assert_eq!(fused.controller_report().reference_ticks, 0);

        // Nonfinite output in two different tiles is a backend fault, not a
        // fault of the world: the batch is dropped before the field is debited,
        // the reference reruns the tick, and the fault is reported.
        let mut fault_ref =
            World::found(&validated, Arrangement::FreeList, profile).expect("fault ref");
        fault_ref
            .set_cpu_workers(NonZeroUsize::new(1).expect("1"))
            .expect("1 worker");
        let mut fault_world =
            World::found(&validated, Arrangement::FreeList, profile).expect("fault world");
        fault_world
            .set_cpu_workers(NonZeroUsize::new(4).expect("4"))
            .expect("4 workers");
        let before_digest = fault_world.digest();
        let before_tick = fault_world.tick();
        let fault_dots = Arc::new(AtomicUsize::new(0));
        let poisoned = || {
            Box::new(MockFusedGpuDotsBackend::new(
                vec![(3, 19), (4099, 5)],
                Arc::clone(&fault_dots),
            ))
        };
        fault_world.set_controller_backend(Some(poisoned()));
        let super::Advance::Ready(candidate) = fault_world.advance().expect("recovered candidate")
        else {
            panic!("the fault world unexpectedly paused");
        };
        candidate.cancel();
        assert_eq!(fault_world.tick(), before_tick);
        assert_eq!(fault_world.digest(), before_digest);

        fault_world.set_controller_backend(Some(poisoned()));
        let _ = fault_ref.step().expect("fault ref step");
        let _ = fault_world.step().expect("recovered step");
        assert_eq!(fault_world.digest(), fault_ref.digest());
        assert!(
            fault_world
                .controller_report()
                .failure
                .as_deref()
                .is_some_and(|failure| failure.contains("held controller output")),
            "the nonfinite batch must be reported"
        );
        assert_eq!(
            fault_dots.load(Ordering::Relaxed),
            0,
            "a nonfinite batch must be dropped before the overlapped field debit"
        );
    }
}
