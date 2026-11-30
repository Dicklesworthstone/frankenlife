//! FL-032's port for a device phase 6 (plan §5.3–§5.6, §8.2, §10.7, §18.2):
//! [`SettleBackend`] and the plain data it takes and gives. flife-engine
//! owns phase 6's rules; a backend cannot depend on the engine, so the port
//! names the rules' constants and each organism's state as numbers.
//!
//! A backend computes three stretches of each organism's phase 6, in order:
//! - [`SettleBackend::chemistry`]: every granted packet's composition and
//!   efficiency, the compensated sums, the gain credited and the toxicity
//!   paid;
//! - [`SettleBackend::motion`]: the exhaustion check after chemistry, the
//!   maintenance bill and its payment, the check after it, the motion
//!   response, its payment and the displacement, and the check after
//!   motion;
//! - [`SettleBackend::emission`]: for an organism alive after motion, its
//!   payment and offer, and its deposit's footprint split;
//! - [`SettleBackend::proposal`]: for an organism alive after emission,
//!   phase 7's reproduction proposal: the cooldown, the attempt's draw and
//!   the energy split;
//! - [`SettleBackend::mutation`]: phase 8's parameter mutation (step 2 of
//!   flife-genome's `Mutator::propose`) for each birth's first candidate,
//!   whose member and unmutated parameters the host chose and mapped.
//!
//! The engine replays every payment on its own budgets with the reference's
//! operations and refuses a backend whose amounts or balances differ from
//! them, records the ledger flows and stages the deposits in identity order,
//! and builds each birth intent from the proposal's split. Any error hands
//! the tick's phases 6 and 7 to the reference. The mutated parameters it
//! takes as given; the reference's mutator makes the rest of each child
//! (traits, the no-op check, the seal, any later candidate), and an error
//! hands the tick's births to the reference.

use flife_core::CoreError;
use flife_core::binary16::F16;

use crate::grid::FieldGrid;
use crate::state::{CHANNELS, FieldState};

/// The constants of `bounded-affinity-v1` the settlement uses (flife-engine's
/// `Chemistry`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ChemistryConstants {
    /// `η_max ∈ (0, 1]`.
    pub maximum_efficiency: f64,
    /// The affinity gain `k ≥ 0`.
    pub gain: f64,
    /// The discrimination threshold `b > 0`.
    pub threshold: f64,
    /// The toxicity sensitivity `κ > 0`.
    pub toxicity_sensitivity: f64,
    /// The affinity norm limit, in `(0, 1]`.
    pub affinity_norm_limit: f64,
}

/// One organism's chemistry: its affinity, its budget at the start of the
/// tick, and its granted packets, `packets` of the call's packet list from
/// `first`, in the order the reference settles them.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ChemistryOrganism {
    /// The heritable affinity direction `a`.
    pub affinity: [f64; CHANNELS],
    /// The budget's balance.
    pub remaining: f64,
    /// Whether the budget is exhausted.
    pub exhausted: bool,
    /// The index of the organism's first packet.
    pub first: usize,
    /// How many packets it was granted.
    pub packets: usize,
}

/// One granted packet: its cell in the observed field and `u_c`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ChemistryPacket {
    /// The cell, row-major as the field numbers them.
    pub cell: usize,
    /// The granted energy.
    pub granted: f64,
}

/// One organism's settlement: flife-engine's `UptakeSettlement` and the
/// budget after it.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ChemistryOutcome {
    /// `U = Σ_c u_c`.
    pub absorbed: f64,
    /// `G = Σ_c max(η_c, 0) u_c`.
    pub gain: f64,
    /// The requested toxicity `κ Σ_c max(−η_c, 0) u_c`.
    pub requested_toxicity: f64,
    /// The toxicity paid.
    pub paid_toxicity: f64,
    /// The budget's balance after the gain and the toxicity.
    pub remaining: f64,
    /// Whether the budget is exhausted after them.
    pub exhausted: bool,
}

/// A motion response's terms: energy first, then the channels
/// (flife-engine's `RESPONSE_TERMS`).
pub const MOTION_TERMS: usize = 1 + CHANNELS;

/// The run's constants maintenance and motion use: flife-engine's
/// `MaintenanceCosts`, `Motion` and `uptake_ratio` arguments, and the
/// torus.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MotionConstants {
    /// `Δt`, the timestep's seconds per tick.
    pub step_seconds: f64,
    /// `costs.basal_energy_per_second`.
    pub basal: f64,
    /// `costs.sensor_energy_per_second_at_unit_scale`.
    pub sensor: f64,
    /// `costs.sensor_unit_scale_world_units`.
    pub sensor_unit_scale: f64,
    /// `costs.sensor_scale_cost_exponent`.
    pub sensor_scale_exponent: f64,
    /// `costs.neural_energy_per_parameter_evaluation`.
    pub neural: f64,
    /// `Motion::decay`, `e^(−γΔt)`.
    pub decay: f64,
    /// `Motion::force_coefficient`.
    pub force_coefficient: f64,
    /// `chemistry.maximum_speed`.
    pub maximum_speed: f64,
    /// `chemistry.maximum_acceleration`.
    pub maximum_acceleration: f64,
    /// `costs.motion_energy_per_speed_squared_second`.
    pub cost: f64,
    /// `chemistry.motion_response_norm_limit`.
    pub response_norm_limit: f64,
    /// `chemistry.uptake_capacity_per_second`.
    pub uptake_capacity: f64,
    /// The torus's width.
    pub world_width: f64,
    /// The torus's height.
    pub world_height: f64,
}

/// One organism as chemistry left it: its budget, what maintenance bills,
/// and what motion reads.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MotionOrganism {
    /// The budget's balance after chemistry.
    pub remaining: f64,
    /// Whether the budget is exhausted after chemistry.
    pub exhausted: bool,
    /// Whether its controller was evaluated this tick.
    pub evaluated: bool,
    /// Its controller's parameter count.
    pub parameters: u32,
    /// Its heritable sensing scale.
    pub sensing_scale: f64,
    /// The uptake chemistry absorbed, `U`.
    pub absorbed: f64,
    /// Its velocity at the start of the tick.
    pub velocity: [f64; 2],
    /// Its position at the start of the tick.
    pub position: [f64; 2],
    /// Its heritable motion response `(χ_e, χ_1, …, χ_32)`.
    pub response: [f64; MOTION_TERMS],
    /// Its sensor gradients, in the response's order.
    pub gradients: [[f64; 2]; MOTION_TERMS],
}

/// Run-constant parameters for `V2-05` (`so2-motor`) neural chemotaxis,
/// chiral contour patrol, energy-scaled guarded heading propulsion,
/// optional free-space 2D steering rudder, ungated chemotaxis floor, and
/// Carrier-1 trail-gradient steering.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct MotorSteeringConstants {
    /// `v2.motor.energy_gradient_gain` (`κ_E ≥ 0`).
    pub energy_gradient_gain: f64,
    /// `v2.motor.chemical_gradient_gain` (`κ_C ≥ 0`).
    pub chemical_gradient_gain: f64,
    /// `v2.motor.chiral_contour_gain` (`κ_⊥ ≥ 0`).
    pub chiral_contour_gain: f64,
    /// `v2.motor.heading_propulsion_fraction` (`a_prop / a_max ∈ [0, 1]`).
    pub heading_propulsion_fraction: f64,
    /// `sensors.internal_energy_scale` (`E_s > 0`).
    pub internal_energy_scale: f64,
    /// `v2.motor.free_steering_fraction` (`a_steer / a_max ∈ [0, 1]`, default `0.0`).
    /// Drives energy-gated perpendicular rudder `h_perp = (-hy, hx)` via `m_perp`.
    pub free_steering_fraction: f64,
    /// `v2.motor.free_chemotaxis_floor` (`∈ [0, 1]`, default `0.0`).
    /// Raises the chemotaxis gate from `uptake_ratio` to
    /// `max(uptake_ratio, floor * energy_gate)` so well-fed organisms can steer
    /// across dark space and recoil from toxins before entering lethal cells.
    pub free_chemotaxis_floor: f64,
    /// `v2.motor.trail_gradient_gain` (`κ_trail ≥ 0`, default `0.0`).
    /// Scales energy-gated Carrier-1 trail-gradient steering `κ_trail * m_c * ∇q_1`.
    pub trail_gradient_gain: f64,
}

/// Per-organism decoded `V2-05` (`so2-motor`) steering controls, each in
/// `(-1, 1)` (or `0.0` when disabled / `chemistry-only`).
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct MotorSteeringInputs {
    /// Energy-gradient modulation `m_e`.
    pub energy_gradient: f64,
    /// Chemical-gradient modulation `m_c`.
    pub chemical_gradient: f64,
    /// Chiral perpendicular contour modulation `m_perp`.
    pub chiral_contour: f64,
    /// Guarded heading propulsion modulation `m_prop`.
    pub heading_propulsion: f64,
}

impl MotorSteeringInputs {
    /// Whether all four steering outputs are zero, engaging the exact `v1`
    /// single-loop acceleration fast-path (0 ulp drift).
    #[must_use]
    pub fn is_zero(&self) -> bool {
        self.energy_gradient == 0.0
            && self.chemical_gradient == 0.0
            && self.chiral_contour == 0.0
            && self.heading_propulsion == 0.0
    }
}

/// Per-organism `field-ecology-v2` motion extensions paired by index with
/// [`MotionOrganism`]: `V2-03` (`senescence`) `basal_multiplier` and `V2-05`
/// (`so2-motor`) decoded [`MotorSteeringInputs`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MotionV2Extras {
    /// `V2-03` (`senescence`) basal maintenance multiplier `m_age ≥ 1.0`
    /// (`1.0` when disabled), applied in exact associativity
    /// `(seconds * constants.basal) * basal_multiplier`.
    pub basal_multiplier: f64,
    /// `V2-05` (`so2-motor`) decoded steering outputs (all zero when disabled
    /// or `chemistry-only`, engaging the exact `v1` fast-path).
    pub motor: MotorSteeringInputs,
    /// Unsaturated Carrier-1 trail energy gradient `[∂_x q_1, ∂_y q_1]` when
    /// `dual-carrier-trails` and `trail_gradient_gain > 0` are active
    /// (`[0.0, 0.0]` otherwise).
    pub trail_gradient: [f64; 2],
}

impl Default for MotionV2Extras {
    fn default() -> Self {
        Self {
            basal_multiplier: 1.0,
            motor: MotorSteeringInputs::default(),
            trail_gradient: [0.0, 0.0],
        }
    }
}

impl MotionV2Extras {
    /// Exact `v1` identity: `basal_multiplier == 1.0` and all motor outputs `0.0`.
    pub const IDENTITY: Self = Self {
        basal_multiplier: 1.0,
        motor: MotorSteeringInputs {
            energy_gradient: 0.0,
            chemical_gradient: 0.0,
            chiral_contour: 0.0,
            heading_propulsion: 0.0,
        },
        trail_gradient: [0.0, 0.0],
    };

    /// Whether this organism's extensions match the exact `v1` identity.
    #[must_use]
    pub fn is_v1_identity(&self) -> bool {
        self.basal_multiplier == 1.0
            && self.motor.is_zero()
            && self.trail_gradient[0] == 0.0
            && self.trail_gradient[1] == 0.0
    }
}

/// The stage whose exhaustion check found the budget exhausted.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ExhaustedAt {
    /// Chemistry, before maintenance or motion ran.
    Chemistry,
    /// Maintenance; motion did not run.
    Maintenance,
    /// Motion.
    Motion,
}

/// Maintenance's settlement: flife-engine's `MaintenanceSettlement`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MaintenanceOutcome {
    /// The bill's total, as requested.
    pub requested: f64,
    /// The total paid.
    pub paid: f64,
    /// The basal share paid.
    pub basal: f64,
    /// The sensor share paid.
    pub sensor: f64,
    /// The controller share paid.
    pub controller: f64,
}

/// Motion's settlement: flife-engine's `MotionSettlement`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MovementOutcome {
    /// The proposed velocity after the speed limit.
    pub proposed: [f64; 2],
    /// The velocity applied.
    pub velocity: [f64; 2],
    /// The motion cost requested.
    pub requested: f64,
    /// The motion cost paid.
    pub paid: f64,
    /// Whether the proposal was unaffordable and scaled down.
    pub scaled: bool,
}

/// One organism after maintenance and motion.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MotionOutcome {
    /// Maintenance's settlement, if it ran.
    pub maintenance: Option<MaintenanceOutcome>,
    /// Motion's settlement, if it ran.
    pub movement: Option<MovementOutcome>,
    /// The velocity after the stages.
    pub velocity: [f64; 2],
    /// The position after the stages.
    pub position: [f64; 2],
    /// The budget's balance after the stages.
    pub remaining: f64,
    /// Whether the budget is exhausted after the stages.
    pub exhausted: bool,
    /// The first exhaustion check that found the budget exhausted.
    pub died: Option<ExhaustedAt>,
}

/// An organism's decoded emission, as plain data: flife-neural's
/// `Emission`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct EmissionAction {
    /// The chemical direction, `||d||₂ ≤ 1` as computed.
    pub direction: [f64; CHANNELS],
    /// The fraction of the energy available at the emission stage to spend.
    pub spend_fraction: f64,
}

/// One organism that reaches emission: alive after motion, so its budget
/// holds energy.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct EmissionOrganism {
    /// The budget's balance after motion, finite and positive.
    pub remaining: f64,
    /// Its position after motion.
    pub position: [f64; 2],
    /// Its decoded emission, if it emits.
    pub emission: Option<EmissionAction>,
}

/// One organism's emission: flife-engine's `EmissionSettlement`, the
/// deposit it staged, and the budget after it.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct EmissionOutcome {
    /// The energy available at the stage.
    pub available: f64,
    /// The payment requested.
    pub requested: f64,
    /// The payment made.
    pub paid: f64,
    /// The offer to the field.
    pub offered: f64,
    /// Whether a deposit was staged (a positive request); its offer may
    /// still be zero.
    pub staged: bool,
    /// The deposit's packets, `(cell, amount)`, in stencil order: the
    /// first [`EmissionOutcome::packet_count`] entries.
    pub packets: [(usize, f64); 4],
    /// How many packets the deposit has.
    pub packet_count: usize,
    /// The budget's balance after the stage.
    pub remaining: f64,
    /// Whether the payment exhausted the budget: the organism dies at
    /// emission.
    pub exhausted: bool,
}

impl EmissionOutcome {
    /// The deposit's packets.
    #[must_use]
    pub fn packets(&self) -> &[(usize, f64)] {
        self.packets
            .get(..self.packet_count)
            .unwrap_or(&self.packets)
    }
}

/// FL-032's port for a device phase 6. Each method must give the
/// reference's values bit for bit (see the module documentation), and on
/// success `out` holds one outcome per organism, in order.
pub trait SettleBackend: std::fmt::Debug + Send {
    /// The backend and its device, for run records.
    fn describe(&self) -> String;

    /// Each organism's chemistry against `observed`, the field its grants
    /// were resolved on.
    ///
    /// # Errors
    /// Any. The world then computes the tick's phase 6 on the reference.
    fn chemistry(
        &mut self,
        observed: &FieldState,
        constants: &ChemistryConstants,
        organisms: &[ChemistryOrganism],
        packets: &[ChemistryPacket],
        out: &mut Vec<ChemistryOutcome>,
    ) -> Result<(), CoreError>;

    /// Each organism's maintenance and motion, with the exhaustion checks
    /// after chemistry, maintenance and motion.
    ///
    /// # Errors
    /// Any. The world then computes the tick's phase 6 on the reference.
    fn motion(
        &mut self,
        constants: &MotionConstants,
        organisms: &[MotionOrganism],
        out: &mut Vec<MotionOutcome>,
    ) -> Result<(), CoreError>;

    /// Maintenance and motion with `field-ecology-v2` extensions (`V2-03`
    /// senescence `basal_multiplier` and `V2-05` `so2-motor` steering).
    ///
    /// Backends that do not override this delegate directly to
    /// [`SettleBackend::motion`] when every organism's [`MotionV2Extras`] is
    /// at the exact `v1` identity, and otherwise return
    /// [`CoreError::MissingCapability`] so the engine falls back cleanly to
    /// the reference without silent divergence.
    ///
    /// # Errors
    /// [`CoreError::LayoutMismatch`] when `extras.len() != organisms.len()`,
    /// [`CoreError::NumericalInvalid`] for an invalid `basal_multiplier`,
    /// [`CoreError::MissingCapability`] when unimplemented for active v2
    /// extensions, or as [`SettleBackend::motion`].
    fn motion_v2(
        &mut self,
        constants: &MotionConstants,
        motor_constants: Option<&MotorSteeringConstants>,
        organisms: &[MotionOrganism],
        extras: &[MotionV2Extras],
        out: &mut Vec<MotionOutcome>,
    ) -> Result<(), CoreError> {
        if organisms.len() != extras.len() {
            return Err(CoreError::LayoutMismatch {
                buffer: "motion v2 extras",
                detail: format!("{} extras for {} organisms", extras.len(), organisms.len()),
            });
        }
        for (index, extra) in extras.iter().enumerate() {
            if !extra.basal_multiplier.is_finite() || extra.basal_multiplier < 1.0 {
                return Err(CoreError::NumericalInvalid {
                    quantity: "motion basal multiplier",
                    detail: format!(
                        "organism {index} basal_multiplier {:?} is not finite and >= 1.0",
                        extra.basal_multiplier
                    ),
                });
            }
        }
        if extras.iter().all(MotionV2Extras::is_v1_identity) {
            return self.motion(constants, organisms, out);
        }
        let _ = motor_constants;
        Err(CoreError::MissingCapability {
            capability: "v2 motion settlement (senescence / so2-motor)".into(),
        })
    }

    /// The emission of each organism alive after motion, on `grid` with
    /// transfer efficiency `efficiency`.
    ///
    /// # Errors
    /// Any. The world then computes the tick's phase 6 on the reference.
    fn emission(
        &mut self,
        grid: &FieldGrid,
        efficiency: f64,
        organisms: &[EmissionOrganism],
        out: &mut Vec<EmissionOutcome>,
    ) -> Result<(), CoreError>;

    /// Emission with a `V2-04` (`surplus-emission`) energy floor: each
    /// organism spends its fraction only out of
    /// `max(available - energy_floor, 0)`.
    ///
    /// When `energy_floor == 0.0`, delegates directly to
    /// [`SettleBackend::emission`] for bit-exact `v1` parity. Backends that do
    /// not override this return [`CoreError::MissingCapability`] for positive
    /// floors so the engine falls back cleanly to the reference.
    ///
    /// # Errors
    /// [`CoreError::NumericalInvalid`] for a negative or nonfinite
    /// `energy_floor`, [`CoreError::MissingCapability`] when unimplemented
    /// for a positive floor, or as [`SettleBackend::emission`].
    fn emission_with_floor(
        &mut self,
        grid: &FieldGrid,
        efficiency: f64,
        energy_floor: f64,
        organisms: &[EmissionOrganism],
        out: &mut Vec<EmissionOutcome>,
    ) -> Result<(), CoreError> {
        if !energy_floor.is_finite() || energy_floor < 0.0 {
            return Err(CoreError::NumericalInvalid {
                quantity: "v2.emission.surplus_floor.energy_floor",
                detail: format!("{energy_floor:?} is not finite and nonnegative"),
            });
        }
        if energy_floor == 0.0 {
            return self.emission(grid, efficiency, organisms, out);
        }
        Err(CoreError::MissingCapability {
            capability: "v2 surplus-emission energy floor".into(),
        })
    }

    /// The reproduction proposal of each organism alive after emission.
    ///
    /// # Errors
    /// Any. The world then computes the tick's phases 6 and 7 on the
    /// reference.
    fn proposal(
        &mut self,
        constants: &ProposalConstants,
        organisms: &[ProposalOrganism],
        out: &mut Vec<ProposalOutcome>,
    ) -> Result<(), CoreError>;

    /// Phase 8's parameter mutation for each birth's candidate: `values`
    /// holds every birth's parameters before mutation, the births' in turn,
    /// and each is mutated in place as flife-genome's `Mutator::propose`
    /// mutates it; `out` gets each birth's counts.
    ///
    /// # Errors
    /// Any. The world then proposes the tick's births on the reference.
    fn mutation(
        &mut self,
        constants: &MutationConstants,
        births: &[MutationBirth],
        values: MutationValues<'_>,
        out: &mut Vec<MutationCounts>,
    ) -> Result<(), CoreError>;
}

/// The seed and rates of phase 8's parameter mutation (flife-genome's
/// `Mutator`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MutationConstants {
    /// The world seed, the key of every random block.
    pub seed: u64,
    /// `mutation.replacement_probability`.
    pub replacement_probability: f64,
    /// `mutation.weight_probability`.
    pub weight_probability: f64,
    /// `mutation.weight_standard_deviation`.
    pub weight_standard_deviation: f64,
}

/// The most dense layers a member has: two hidden and the output.
pub const MUTATION_LAYERS: usize = 3;

/// One dense layer of a member, as flife-neural's `LayerShape` gives it:
/// `weight[o][i]` at `weights + o · inputs + i`, `bias[o]` at
/// `biases + o`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct MutationLayer {
    /// Fan-in.
    pub inputs: usize,
    /// Fan-out.
    pub outputs: usize,
    /// The offset of `weight[0][0]`.
    pub weights: usize,
    /// The offset of `bias[0]`.
    pub biases: usize,
}

/// One birth's candidate: its attempt's address, the candidate, and the
/// member its parameters are laid out as.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MutationBirth {
    /// The parent's identity, the draws' entity.
    pub parent: u64,
    /// The attempt tick, the draws' ordinal.
    pub tick: u64,
    /// The candidate, `0..8`.
    pub candidate: u8,
    /// The member's layers, the first `depth` in order.
    pub layers: [MutationLayer; MUTATION_LAYERS],
    /// How many layers the member has.
    pub depth: usize,
    /// How many parameters it has.
    pub parameters: usize,
}

impl MutationBirth {
    /// The member's layers.
    #[must_use]
    pub fn layers(&self) -> &[MutationLayer] {
        self.layers.get(..self.depth).unwrap_or(&self.layers)
    }
}

/// The parameters a mutation call takes, every birth's in turn, in the
/// genomes' dtype.
#[derive(Debug)]
pub enum MutationValues<'a> {
    /// The reference profile's F32 values.
    F32(&'a mut [f32]),
    /// The compact-F16 profile's binary16 values.
    F16(&'a mut [F16]),
}

/// How many of a birth's parameters were replaced and how many perturbed.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct MutationCounts {
    /// Replaced by the fan-in draw.
    pub replaced: u32,
    /// Perturbed by a normal.
    pub perturbed: u32,
}

/// The constants of phase 7's proposal (flife-engine's `Reproduction`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ProposalConstants {
    /// The world seed, the key of every random block.
    pub seed: u64,
    /// The minimum post-emission energy for an attempt.
    pub minimum_attempt_energy: f64,
    /// `c_b`, the birth cost.
    pub birth_cost: f64,
    /// The minimum child endowment.
    pub minimum_child_energy: f64,
    /// The minimum energy the parent keeps.
    pub minimum_parent_energy: f64,
}

/// One organism's state for its proposal.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ProposalOrganism {
    /// Its stable identity, the draw's entity.
    pub entity: u64,
    /// The attempt tick, the draw's ordinal.
    pub tick: u64,
    /// The first tick at which it may attempt.
    pub cooldown_deadline: u64,
    /// Its post-emission balance.
    pub remaining: f64,
    /// Whether its budget is exhausted.
    pub exhausted: bool,
    /// The decoded probability of one attempt this tick.
    pub attempt_probability: f64,
    /// The decoded child share `β`.
    pub child_fraction: f64,
}

/// One organism's proposal, as flife-engine's `Reproduction::propose`
/// gives it, without the parent's identities the host adds.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum ProposalOutcome {
    /// Its budget is exhausted.
    Exhausted,
    /// The attempt tick is before its cooldown deadline.
    CoolingDown,
    /// Eligible, and the draw made no attempt.
    NoAttempt,
    /// Attempted, with a balance below the attempt minimum.
    BelowAttemptEnergy {
        /// The balance.
        available: f64,
    },
    /// Attempted, with nothing left after the birth cost.
    BirthCostUnaffordable {
        /// The balance.
        available: f64,
    },
    /// Attempted, and the child's share is below its minimum.
    ChildBelowMinimum {
        /// The child's share.
        child: f64,
    },
    /// Attempted, and the parent's share is below its minimum.
    ParentBelowMinimum {
        /// The parent's share.
        parent: f64,
    },
    /// A viable split.
    Viable {
        /// The balance, `+0` for a zero.
        available: f64,
        /// The child's endowment.
        child: f64,
        /// What the parent keeps.
        parent: f64,
    },
}
