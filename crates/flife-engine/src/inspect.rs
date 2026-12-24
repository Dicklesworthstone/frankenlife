//! A bounded snapshot of one organism at a committed tick (FL-021, plan
//! §14.2): what the inspector shows when an organism is selected.
//!
//! [`World::organism_snapshot`](crate::World::organism_snapshot) reads one
//! organism's row, its own genome's heritable traits and parameter count and
//! its topology's shape, and decodes its held controller output as the world
//! decodes it. It reads the committed field only at the organism's exchange
//! footprint, at most four cells, for what chemistry would make of them
//! ([`LocalChemistry`]). It copies no controller parameter and nothing of any other
//! organism or genome, so its cost does not grow with the population or the
//! genome bank, and it changes nothing: the world's digest is the same after
//! it (plan §21.2, INV-09).
//!
//! What an organism sensed and how its controller responded exist only
//! inside a step: the field it observed is the one after that step's
//! transport and sources, which the step's uptake and deposits then change.
//! So the world keeps them for one organism it is told to watch
//! ([`World::watch`](crate::World::watch)): each step records that
//! organism's raw sample and encoded observation, exactly as its decision
//! read them, and publishing the step makes the record visible. A snapshot
//! carries the newest one as [`Sensed`], and, when the world recorded its
//! latest evaluation's observation, the hidden [`Activations`] that
//! evaluation produced. The reference controller evaluated again on those
//! inputs must reproduce the held output and recurrent state bit for bit.
//! The frozen-decisions control keeps its first actions instead, so only
//! recurrent state must match there: activations describe the latest actual
//! computation and `decoded` describes the frozen selected actions. Watching
//! costs one organism's sample a step and changes no result of a run.
//!
//! The watch also keeps what the organism's budget stages paid and received
//! in each of its last [`RECENT_STEPS`] published steps, as
//! [`Transactions`]: the settlements its chemistry, maintenance, motion and
//! emission stages returned, what its reproduction came to, and what the
//! tiny reservoir took. They are the values the ledger was given, copied as
//! they were recorded.
//!
//! A snapshot copies no controller parameter. Its whole controller is
//! dumped on demand ([`World::organism_weights`](crate::World::organism_weights)):
//! [`ControllerWeights`] copies that one organism's parameters, and nothing
//! of any other genome.
//!
//! While the world traces its ancestry
//! ([`World::trace_ancestry`](crate::World::trace_ancestry)), a snapshot
//! carries the organism's [`Descendants`]: its children and descendants,
//! born and alive, and the ancestors its line passes through, read from
//! the world's ancestry index ([`crate::ancestry`]) in one step for each
//! such ancestor, never from the population or the genome bank.

use flife_core::clock::Tick;
use flife_core::ids::{GenomeId, OrganismId};
use flife_field::pyramid::RawSample;
use flife_genome::{CADHERIN_TERMS, CadherinTraits, Traits};
use flife_neural::{DecodedActions, LayerShape, Observation, WeightDtype};

use crate::{
    Capacity, Descendants, EmissionSettlement, MATERIAL_CHANNELS, MaintenanceSettlement,
    MotionSettlement, Organism, Split, Unviable, UptakeSettlement,
};

/// How many published steps of a watched organism's [`Transactions`] the
/// world keeps: one second at the reference profile's 1/128 s tick.
pub const RECENT_STEPS: usize = 128;

/// One source's next injection, read from a committed world (plan §14.3).
///
/// The path and any oasis schedule are sampled at the midpoint of the
/// interval beginning at `tick`, exactly as phase 2 will sample them if no
/// further source command applies. Pending commands are not included.
/// This fixed-size snapshot owns no field, organism or genome data.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SourceSnapshot {
    /// The stable zero-based source identity.
    pub source: u32,
    /// The committed boundary the snapshot was read at.
    pub tick: Tick,
    /// Next injection's total ecological-energy per simulation-second.
    /// Includes oasis modulation unless a committed edit overrides it.
    pub power: f64,
    /// Next injection's chemical direction, with norm at most one.
    pub direction: [f64; MATERIAL_CHANNELS],
    /// Next injection's midpoint centre in wrapped world coordinates,
    /// including every committed path translation.
    pub center: [f64; 2],
    /// This source's Gaussian width in world units, including a
    /// heterogeneous oasis width when enabled.
    pub sigma: f64,
}

/// One organism at a committed tick.
#[derive(Debug, Clone, PartialEq)]
pub struct OrganismSnapshot {
    /// The committed tick it was read at: the world's.
    pub tick: Tick,
    /// Its row: identity, genome, parent, lineage, generation and birth
    /// tick; position, velocity, energy and its energy's change rate over
    /// its last committed tick; its held output, phase and reproduction
    /// cooldown.
    pub organism: Organism,
    /// Ticks from its birth tick to `tick`.
    pub age_ticks: u64,
    /// Its controller topology's index in the catalog.
    pub topology: usize,
    /// That topology's hidden layer widths, in evaluation order.
    pub hidden_widths: Vec<u32>,
    /// Its controller's parameter count; the parameters are not copied.
    pub parameters: usize,
    /// Its heritable affinity direction, motion response and sensing scale.
    pub traits: Traits,
    /// Secretory readiness `r_i ∈ [0, 1]` when `V2-04` `excitable-relay` is
    /// enabled; `None` on `field-ecology-v1*` and whenever `excitable-relay`
    /// is disabled.
    pub secretory_readiness: Option<f64>,
    /// Effective metabolic affinity `a_eff(h_0)` when `V2-12`
    /// `epigenetic-recurrence` with `affinity_rotation_enabled` is active;
    /// `None` otherwise.
    pub effective_affinity: Option<[f64; MATERIAL_CHANNELS]>,
    /// Persisted kin-weighted mean neighbor `h̄_0 ∈ [-1, 1]` when `V2-12`
    /// `notch-delta` is enabled; `None` when disabled.
    pub last_neighbor_h0: Option<f64>,
    /// What the committed field offers it where it stands, for its affinity.
    pub local: LocalChemistry,
    /// Its held controller output, decoded as the world decodes it for the
    /// tick after `tick` unless it is evaluated again; `None` while it holds
    /// no output.
    pub decoded: Option<DecodedActions>,
    /// The newest observation the world recorded for it while watching it,
    /// at or before `tick`; `None` before its first watched step.
    pub sensed: Option<Sensed>,
    /// The hidden activations of its latest controller evaluation, when the
    /// world recorded that observation; `None` otherwise. Under
    /// frozen-decisions these describe the computation whose action outputs
    /// were discarded, not the first evaluation whose actions remain held.
    pub activations: Option<Activations>,
    /// What its budget stages paid and received in each step the world
    /// recorded while watching it, oldest first: at most [`RECENT_STEPS`],
    /// the newest the step to `tick`. Empty before its first watched step.
    pub transactions: Vec<Transactions>,
    /// Its descendants and the ancestors its line passes through, while the
    /// world traces its ancestry ([`crate::World::trace_ancestry`]); `None`
    /// otherwise.
    pub descendants: Option<Descendants>,
}

impl OrganismSnapshot {
    /// Decoupled 4-D cadherin traits (`V2-13` `cadherin-4d`), or `None` when
    /// disabled.
    #[must_use]
    pub const fn cadherin_traits(&self) -> Option<CadherinTraits> {
        self.traits.cadherin_traits()
    }

    /// Decoupled 4-D unit cadherin adhesion tag `c_i` (`V2-13`), or `None`
    /// when `cadherin-4d` is disabled.
    #[must_use]
    pub const fn cadherin_tag(&self) -> Option<[f64; CADHERIN_TERMS]> {
        match self.traits.cadherin() {
            Some(tag) => Some(*tag),
            None => None,
        }
    }

    /// Heritable cadherin cohesiveness scalar `s_i ∈ [0, 1]` (`V2-13`), or
    /// `None` when `cadherin-4d` is disabled.
    #[must_use]
    pub const fn cohesiveness(&self) -> Option<f64> {
        self.traits.cohesiveness()
    }
}

/// What the committed field offers one organism where it stands (plan
/// §14.2's Chemistry): its `grid-cic-v1` exchange footprint on the field at
/// the snapshot's tick, each footprint cell's efficiency for its affinity,
/// and A.1's request at the footprint's density.
///
/// The field is the committed one, which the Studio draws. A step's uptake
/// reads the field after that step's transport and sources, and grants less
/// than the request where organisms contend or quanta round, so this is what
/// the organism's surroundings hold now, not a forecast of its next
/// settlement; [`Transactions`] records those.
#[derive(Debug, Clone, PartialEq)]
pub struct LocalChemistry {
    /// The footprint's cells in ascending index order, each with a positive
    /// weight; the weights sum to one up to F64 rounding.
    pub cells: Vec<ExchangeCell>,
    /// The footprint's energy density `r = Σ_c w_c e_c / (h_x h_y)`.
    pub density: f64,
    /// A.1's request at `r`, `d = Δt U_max r/(K + r)`: what it would ask the
    /// field for in one tick from here.
    pub request: f64,
    /// `Σ_c w_c max(η_c, 0)`: the useful gain per unit of energy taken from
    /// the footprint in proportion to its weights.
    pub gain: f64,
    /// `κ Σ_c w_c max(−η_c, 0)`: the toxicity requested per unit taken in
    /// that proportion.
    pub toxicity: f64,
}

/// One cell of an organism's exchange footprint, as [`LocalChemistry`]
/// reads it.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ExchangeCell {
    /// The cell's index in the field.
    pub cell: usize,
    /// Its weight `w_c` in the footprint.
    pub weight: f64,
    /// Its energy `e_c`.
    pub energy: f32,
    /// `η(z_c) = η_max tanh(k a·z_c − b)` at its composition
    /// `z_c = m_c / e_c`, which is neutral for an empty cell (C.3).
    pub efficiency: f64,
}

/// What one watched organism's budget stages paid and received in one step
/// (plan §14.2's Transactions), in stage order (§8.2). A stage that an
/// earlier stage's exhaustion stopped is `None`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Transactions {
    /// The committed tick the step started from.
    pub tick: Tick,
    /// Its energy when the step started.
    pub opening: f64,
    /// Chemistry: the uptake it absorbed, the gain credited and the
    /// toxicity paid.
    pub uptake: UptakeSettlement,
    /// Energy staged as obligate symplectic metabolic waste (`V2-11`);
    /// zero when `symplectic-waste` is disabled.
    pub byproduct_staged: f64,
    /// Maintenance: basal, sensor and controller costs, requested and paid.
    pub maintenance: Option<MaintenanceSettlement>,
    /// Motion: the proposed and applied velocity and its cost.
    pub motion: Option<MotionSettlement>,
    /// Emission: the budget it spent from, the cost and what it offered the
    /// field.
    pub emission: Option<EmissionSettlement>,
    /// What its reproduction stage came to.
    pub reproduction: Option<ReproductionOutcome>,
    /// What the tiny reservoir took (§8.2's last stage); zero if nothing.
    pub tiny: f64,
    /// Signed net energy change from passive exact-quantum kin trophallaxis
    /// (`V2-13`, `C013`); zero when `trophallaxis` is disabled or no quanta
    /// moved.
    pub trophallaxis_delta: f64,
    /// Its energy when the step ended; zero if the step exhausted it.
    pub closing: f64,
}

/// What a watched organism's reproduction stage came to in one step.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum ReproductionOutcome {
    /// The step's tick was before its cooldown deadline.
    CoolingDown {
        /// The deadline.
        deadline: Tick,
    },
    /// Eligible, but the step's draw made no attempt.
    NoAttempt,
    /// It attempted, but no viable birth fitted its budget.
    Unviable(Unviable),
    /// A child was born: the split the parent paid.
    Born {
        /// The child.
        child: OrganismId,
        /// The energy split.
        split: Split,
    },
    /// Every candidate genome was rejected: no child and no charge.
    Rejected {
        /// The split the attempt proposed.
        split: Split,
        /// How many candidates were rejected.
        candidates: usize,
    },
    /// `refuse-excess-births-v1` refused the birth for capacity: no child
    /// and no charge.
    Refused {
        /// The split the attempt proposed.
        split: Split,
        /// The quota that could not cover it.
        resource: Capacity,
    },
}

/// One watched organism's observation in one step (plan §14.2's Inputs).
#[derive(Debug, Clone, PartialEq)]
pub struct Sensed {
    /// The committed tick the step started from: it observed the field of
    /// the step to the next tick, after that step's transport and sources.
    pub tick: Tick,
    /// Its sensing scale: where on the pyramid its sample blends.
    pub scale: f64,
    /// The blended densities `R, M_0, …, M_31` and their derivatives.
    pub raw: RawSample,
    /// The encoded observation: the 104 inputs in ABI order and the
    /// unsaturated gradients motion follows.
    pub observation: Observation,
    /// Whether it evaluated its controller on it, or held an earlier output.
    pub evaluated: bool,
}

/// One organism's whole controller at a committed tick (plan §14.2: "full
/// weight dumps are on demand"): its own genome's parameters, copied whole,
/// and the layer shapes that lay them out.
#[derive(Debug, Clone, PartialEq)]
pub struct ControllerWeights {
    /// The committed tick it was read at: the world's.
    pub tick: Tick,
    /// The organism.
    pub organism: OrganismId,
    /// Its genome.
    pub genome: GenomeId,
    /// Its controller topology's index in the catalog.
    pub topology: usize,
    /// Its layers in evaluation order, the sensor inputs first and the raw
    /// outputs last: each one's fan-in and fan-out, and where its weights
    /// and biases sit in `parameters`.
    pub layers: Vec<LayerShape>,
    /// The dtype its genome stores: every value of `parameters` is one of
    /// its values, widened exactly to F32.
    pub dtype: WeightDtype,
    /// Every parameter, in the controller's layout: layers in evaluation
    /// order, each `weight[out][in]` row-major followed by `bias[out]`
    /// (torch's `parameters_to_vector` order).
    pub parameters: Vec<f32>,
}

impl ControllerWeights {
    /// Layer `index`'s weights, `weight[out][in]` row-major, and its biases;
    /// `None` past the last layer.
    #[must_use]
    pub fn layer(&self, index: usize) -> Option<(&[f32], &[f32])> {
        let shape = self.layers.get(index)?;
        Some((
            self.parameters.get(shape.weights..shape.biases)?,
            self.parameters.get(shape.biases..shape.end())?,
        ))
    }
}

/// The hidden activations of one evaluation (plan §14.2's Brain).
#[derive(Debug, Clone, PartialEq)]
pub struct Activations {
    /// The evaluation tick: one after the observation's. Frozen-decisions
    /// keeps earlier actions, while this evaluation still updates state.
    pub tick: Tick,
    /// Each hidden layer's activations, in evaluation order.
    pub hidden: Vec<Vec<f32>>,
}
