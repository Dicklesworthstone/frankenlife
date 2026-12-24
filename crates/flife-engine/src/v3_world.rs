//! Reference CPU engine for `field-ecology-v3` (`V3-07`, `INV-01`..`INV-15`).
//!
//! Authoritative, deterministic, cancel-safe (`C.8`) tick state machine serving
//! as the scalar reference oracle for both Apple Silicon Metal (`V3-09`) and
//! NVIDIA RTX 4090 CUDA (`V3-10`) backends:
//! 1. Phase 1: Barrier-masked zero-flux Neumann diffusion + exact `exp(-lambda dt)`
//!    decay of conserved `(e, m_0..m_7)` and 4-octave morphogens `(s_0..s_7)`;
//!    continuous ambient sunlight inflow (`Flow::SourcePower`); viscous fluid
//!    update (`u_x, u_y`, MAC Red-Black divergence projection, vorticity);
//!    flux-conservative donor-cell upwind advection; `O(N)` CIC steric density
//!    & pressure `P(rho)`; far-octave energy cache.
//! 2. Phase 2: 64-input SO(2) body-frame multi-scale sensing + independent
//!    skip-recurrent F16 controller evaluation (`INV-13`) + bounded epigenetic
//!    state update `h'`.
//! 3. Phase 3: Two-pass demand/grant uptake from immutable observation field
//!    (`INV-04`), modulated by neural harvest throttle.
//! 4. Phase 4: Per-organism single-spend budget settlement (`INV-05`):
//!    8D affinity chemistry + clipped toxicity (`C.2`) + symplectic byproduct;
//!    basal/sensor/controller/senescence maintenance; fluid-coupled affordable
//!    motion with steric `-grad P` + gravity `g` + Newton's 3rd-law fluid recoil
//!    + specular wall reflection; paid morphogen secretion (`Flow::Signaling`)
//!    + conserved & lytic emission at post-motion position (`C.4`); atomic
//!      oriented budding + asymmetric epigenetic stem-cell division (`C.5`);
//!      tiny-energy clearing & genetic-affinity corpse recycling.
//! 5. Phase 5: Strict `INV-01`/`INV-02` cone check + `INV-03` `TickLedger::close`
//!    + atomic publication (`C.8`).

use std::collections::BTreeSet;
use std::f64::consts::TAU;

use flife_core::binary16::F16;
use flife_core::canonical::{Sha256Digest, Sha256Stream};
use flife_core::clock::{Tick, TimeStep, age_seconds, stable_phase};
use flife_core::ids::{Generation, IdSequence, LineageId, OrganismId};
use flife_core::ledger::{
    CompensatedSum, EnergyBudget, EnergyLedger, Flow, Holdings, LedgerState, ResidualBudget,
    TickClosure, TickLedger, Transfer,
};
use flife_core::model::{
    FIELD_ECOLOGY_V3, FIELD_ECOLOGY_V3_CHEMISTRY_ONLY, FIELD_ECOLOGY_V3_FIXED_CONTROLLER,
    FIELD_ECOLOGY_V3_FRESH_OFFSPRING,
};
use flife_core::numerics::{exp_neg, expm1_neg};
use flife_core::rng::{Address, Lane, LaneKind, SemanticRng, Stream, half_open_unit};
use flife_core::v3::{V3Config, WORLD_V3_CHUNK_VERSION};
use flife_core::{CoreError, ValidatedConfig};
use flife_field::footprint::BufferLimits;
use flife_field::invariants::{ConeTolerance, FieldSummary};
use flife_field::v3::{
    V3_MOMENT_COUNT, V3_MORPHOGEN_COUNT, V3_PLANES, V3FieldPair, V3FieldState, V3GrantPacket,
    V3TransportReport, resolve_and_debit_v3_uptake, transport_v3_diffusion_and_decay_with_tj,
};
use flife_field::v3_env::{
    apply_ambient_sunlight, build_environment_barriers, snap_to_fluid_position,
    step_position_with_barriers,
};
use flife_field::v3_fluid::{
    V3FluidReport, V3FluidScratch, advect_v3_scalars_upwind, step_viscous_fluid,
    update_steric_density_and_pressure,
};
use flife_genome::v3_mutation::{V3Genome, founder_v3_genome, mutate_v3_genome};
use flife_neural::controller::update_recurrent_state;
use flife_neural::v3_abi::{
    V3_RAW_OUTPUT_LEN, V3_REC_LEN, V3ActionDecoding, V3OrganismSenseInput, V3SensorScales,
    active_motor_acceleration_v3, decode_v3_actions, observe_v3, symplectic_partner_8,
};
use flife_neural::v3_controller::{SkipRecurrentShape, evaluate_skip_recurrent_f16};

/// Magic prefix of a sealed binary `field-ecology-v3` v4 checkpoint.
pub const V3_CHECKPOINT_MAGIC: [u8; 8] = *b"FLIFEV3\0";

/// Which `field-ecology-v3*` scientific model or control variant a world runs.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum V3ModelVariant {
    /// Full closed-loop `field-ecology-v3`.
    Full,
    /// `field-ecology-v3-chemistry-only`: zero raw controller outputs (H2 control).
    ChemistryOnly,
    /// `field-ecology-v3-fresh-offspring`: founder-drawn newborn genomes (inheritance control).
    FreshOffspring,
    /// `field-ecology-v3-fixed-controller`: frozen controller weights across births.
    FixedController,
}

impl V3ModelVariant {
    /// Resolve the variant from a validated model name.
    ///
    /// # Errors
    /// [`CoreError::UnknownAlgorithm`] if `model` is not a `field-ecology-v3*` model.
    pub fn from_model_name(model: &str) -> Result<Self, CoreError> {
        match model {
            FIELD_ECOLOGY_V3 => Ok(Self::Full),
            FIELD_ECOLOGY_V3_CHEMISTRY_ONLY => Ok(Self::ChemistryOnly),
            FIELD_ECOLOGY_V3_FRESH_OFFSPRING => Ok(Self::FreshOffspring),
            FIELD_ECOLOGY_V3_FIXED_CONTROLLER => Ok(Self::FixedController),
            other => Err(CoreError::UnknownAlgorithm {
                role: "model",
                name: other.to_owned(),
            }),
        }
    }
}

/// One live organism in a [`V3World`].
#[derive(Debug, Clone, PartialEq)]
pub struct V3Organism {
    /// Stable monotonic organism identity (never reused on death, `INV-07`).
    pub id: OrganismId,
    /// Founding lineage identity for evolutionary diversity tracking.
    pub lineage: LineageId,
    /// Ancestral generation count (`0` for founders).
    pub generation: Generation,
    /// Tick at which this organism was born.
    pub birth_tick: Tick,
    /// Earliest tick at which this organism may attempt reproduction.
    pub cooldown_until: Tick,
    /// Stable controller evaluation phase (`id % eval_interval`).
    pub phase: u32,
    /// Wrapped world position `[x, y]` (guaranteed strictly in a fluid cell `B == 0`).
    pub position: [f64; 2],
    /// World velocity `[vx, vy]`.
    pub velocity: [f64; 2],
    /// Continuous body orientation angle `theta in [0, 2*pi)`.
    pub heading: f64,
    /// Internal spendable ecological energy (`E > 0` for every committed organism, `INV-01`).
    pub energy: f64,
    /// Recent energy change rate `(E_now - E_prev) / dt`.
    pub recent_energy_delta: f64,
    /// Held linear raw controller outputs (`52` F32 values).
    pub held_raw: [f32; V3_RAW_OUTPUT_LEN],
    /// Whether `held_raw` is valid (`false` for newborns so they force-evaluate on first tick, `C.13`).
    pub held_valid: bool,
    /// Current 8D bounded recurrent epigenetic state `h in [-1, 1]^8`.
    pub recurrent_state: [f32; V3_REC_LEN],
    /// Independent heritable genome (`INV-13`).
    pub genome: V3Genome,
}

/// Per-tick scientific and ecological report produced by [`V3World::step`].
#[derive(Debug, Clone, PartialEq)]
pub struct V3TickReport {
    /// Committed tick index after advancing.
    pub tick: Tick,
    /// Live population count after commit.
    pub population: u32,
    /// Births committed this tick.
    pub births: u32,
    /// Births refused by population ceiling this tick (`INV-12`).
    pub refused_births_capacity: u32,
    /// Deaths collected this tick.
    pub deaths: u32,
    /// Energy ledger closure verifying `INV-03`.
    pub closure: TickClosure,
    /// Diffusion & decay report.
    pub transport: V3TransportReport,
    /// Viscous fluid & advection report.
    pub fluid: V3FluidReport,
    /// Committed field `INV-01`/`INV-02` summary.
    pub field: FieldSummary,
    /// Distinct surviving founding lineages.
    pub distinct_lineages: u32,
    /// Mean internal organism energy (`0.0` if extinct).
    pub mean_energy: f64,
    /// Total morphogen signal mass across all 8 channels (non-energy diagnostic).
    pub total_morphogen_mass: f64,
    /// Mean variance of recurrent epigenetic state `h` across live organisms.
    pub epigenetic_variance: f64,
    /// Cumulative ambient energy injected this tick.
    pub ambient_injected: f64,
}

/// Complete, authoritative, cancel-safe `field-ecology-v3` simulation world.
#[derive(Debug, Clone)]
pub struct V3World {
    config: ValidatedConfig,
    variant: V3ModelVariant,
    v3: V3Config,
    shape: SkipRecurrentShape,
    scales: V3SensorScales,
    decoding: V3ActionDecoding,
    step_dt: TimeStep,
    tick: Tick,
    field_pair: V3FieldPair,
    obs_field: V3FieldState,
    fluid_scratch: V3FluidScratch,
    organisms: Vec<V3Organism>,
    next_organism_id: IdSequence<OrganismId>,
    next_lineage_id: IdSequence<LineageId>,
    ledger: EnergyLedger,
    // Pre-derived motion & chemistry constants
    drag_decay: f64,
    drag_force_coeff: f64,
    cone_tolerance: ConeTolerance,
    residual_budget: ResidualBudget,
    // Reusable per-tick scratch buffers
    demand_scratch: Vec<f64>,
    grants_scratch: Vec<V3GrantPacket>,
    positions_scratch: Vec<[f64; 2]>,
    requests_scratch: Vec<f64>,
}

impl V3World {
    /// Initialize a deterministic `field-ecology-v3` world from `config`.
    ///
    /// # Errors
    /// [`CoreError`] on invalid model/config, memory limit exhaustion, or
    /// barrier/field initialization failure.
    pub fn new(config: ValidatedConfig) -> Result<Self, CoreError> {
        let variant = V3ModelVariant::from_model_name(&config.config().model)?;
        let v3 = config.config().v3.clone().ok_or_else(|| {
            CoreError::InvalidConfig(vec![flife_core::ConfigIssue {
                path: "v3".to_owned(),
                problem: "missing [v3] configuration on field-ecology-v3 model".to_owned(),
            }])
        })?;

        let hidden = config
            .config()
            .controller
            .hidden_widths
            .first()
            .copied()
            .unwrap_or(24);
        let shape = SkipRecurrentShape::new(hidden, v3.control.skip_enabled)?;
        let grid = V3FieldState::grid_from_v3_config(&config)?;
        let limits = BufferLimits::new(config.config().execution.maximum_total_bytes);
        let mut field_pair = V3FieldPair::zeroed(grid, &limits)?;
        let mut obs_field = V3FieldState::zeroed(grid, &limits)?;

        // Build static impermeable barriers & smooth wall-proximity cache
        let world_seed = config.config().seed;
        build_environment_barriers(field_pair.current_mut(), &v3.environment, world_seed)?;
        obs_field.copy_static_environment_from(field_pair.current());

        // Seed initial uniform field energy in fluid cells
        let initial_field_energy = field_pair
            .current_mut()
            .seed_uniform_energy(config.config().field_initialization.energy_per_cell)?;
        field_pair.current_mut().rebuild_energy_far();

        // Spawn founders deterministically via SemanticRng strictly inside fluid cells
        let pop_cfg = &config.config().population;
        let eval_interval = config.config().controller.evaluation_interval_ticks;
        let rng = SemanticRng::new(world_seed);
        let pos_lane = Lane::new(0, LaneKind::Position, 0)?;
        let dir_lane = Lane::new(0, LaneKind::Direction, 0)?;

        let mut next_organism_id = IdSequence::<OrganismId>::starting_at(1);
        let mut next_lineage_id = IdSequence::<LineageId>::starting_at(1);
        let mut organisms = Vec::with_capacity(pop_cfg.initial_count as usize);
        let mut initial_org_energy = CompensatedSum::ZERO;

        for _ in 0..pop_cfg.initial_count {
            let id = next_organism_id.issue()?;
            let lineage = next_lineage_id.issue()?;
            let p_block = rng.block(Address {
                stream: Stream::Founders,
                entity: id.get(),
                ordinal: 0,
                lane: pos_lane,
                draw: 0,
            });
            let d_block = rng.block(Address {
                stream: Stream::Founders,
                entity: id.get(),
                ordinal: 0,
                lane: dir_lane,
                draw: 0,
            });
            let raw_pos = [
                half_open_unit(p_block[0]) * grid.world_width(),
                half_open_unit(p_block[1]) * grid.world_height(),
            ];
            let pos = snap_to_fluid_position(field_pair.current(), raw_pos)?;
            let heading = half_open_unit(d_block[0]) * TAU;
            let genome = founder_v3_genome(world_seed, id, shape)?;
            let phase = stable_phase(id, eval_interval)?;
            initial_org_energy.add(pop_cfg.initial_energy);

            organisms.push(V3Organism {
                id,
                lineage,
                generation: Generation::FOUNDER,
                birth_tick: Tick::ZERO,
                cooldown_until: Tick::ZERO,
                phase,
                position: pos,
                velocity: [0.0, 0.0],
                heading,
                energy: pop_cfg.initial_energy,
                recent_energy_delta: 0.0,
                held_raw: [0.0; V3_RAW_OUTPUT_LEN],
                held_valid: false,
                recurrent_state: [0.0; V3_REC_LEN],
                genome,
            });
        }

        // Open authoritative energy ledger
        let opening = Holdings::new(initial_field_energy, initial_org_energy.value())?;
        // F32 field diffusion/upwind introduces ~1e-6 relative rounding per tick.
        let residual_budget = ResidualBudget::new(1e-4, 2e-5, 2e-4)?;
        let ledger = EnergyLedger::new(opening, residual_budget);
        let cone_tolerance = ConeTolerance::new(1e-5, 1e-4)?;

        let step_dt = config.report().timestep;
        let dt = step_dt.seconds_per_tick();
        let drag = config.config().chemistry.drag_per_second;
        let drag_decay = exp_neg(drag * dt).ok_or_else(|| CoreError::NumericalInvalid {
            quantity: "v3 drag decay",
            detail: format!("drag*dt = {} out of range", drag * dt),
        })?;
        let drag_force_coeff = if drag == 0.0 {
            dt
        } else {
            expm1_neg(drag * dt).ok_or_else(|| CoreError::NumericalInvalid {
                quantity: "v3 drag force coeff",
                detail: format!("drag*dt = {} out of range", drag * dt),
            })? / drag
        };

        let scales = V3SensorScales::from_config(&config);
        let decoding = V3ActionDecoding::from_config(&config);
        let fluid_scratch = V3FluidScratch::new(field_pair.current().cell_count());

        Ok(Self {
            config,
            variant,
            v3,
            shape,
            scales,
            decoding,
            step_dt,
            tick: Tick::ZERO,
            field_pair,
            obs_field,
            fluid_scratch,
            organisms,
            next_organism_id,
            next_lineage_id,
            ledger,
            drag_decay,
            drag_force_coeff,
            cone_tolerance,
            residual_budget,
            demand_scratch: Vec::new(),
            grants_scratch: Vec::new(),
            positions_scratch: Vec::new(),
            requests_scratch: Vec::new(),
        })
    }

    /// Validated configuration of this world.
    #[must_use]
    pub const fn config(&self) -> &ValidatedConfig {
        &self.config
    }

    /// Active `v3` feature configuration.
    #[must_use]
    pub const fn v3_config(&self) -> &V3Config {
        &self.v3
    }

    /// Active model/control variant.
    #[must_use]
    pub const fn variant(&self) -> V3ModelVariant {
        self.variant
    }

    /// Active controller shape (`I=64, H, O=52, skip_out`).
    #[must_use]
    pub const fn controller_shape(&self) -> SkipRecurrentShape {
        self.shape
    }

    /// Current committed tick index.
    #[must_use]
    pub const fn tick(&self) -> Tick {
        self.tick
    }

    /// Committed 21-plane field state (immutable read-only view, `INV-10`).
    #[must_use]
    pub const fn field(&self) -> &V3FieldState {
        self.field_pair.current()
    }

    /// Committed live organisms in deterministic identity order.
    #[must_use]
    pub fn organisms(&self) -> &[V3Organism] {
        &self.organisms
    }

    /// Next monotonic organism id to be assigned (`INV-07`).
    #[must_use]
    pub const fn next_organism_id_value(&self) -> u64 {
        match self.next_organism_id.next_raw() {
            Some(v) => v,
            None => u64::MAX,
        }
    }

    /// Replace the committed world state from an external GPU backend snapshot
    /// (e.g., Apple Silicon Metal `V3-09`) so it can compute a canonical SHA-256
    /// state digest and encode a sealed Checkpoint v4 (`INV-07`, `INV-10`).
    ///
    /// # Errors
    /// [`CoreError`] if the field length does not match `21 * cells`.
    pub fn restore_from_backend_snapshot(
        &mut self,
        tick: u64,
        next_organism_id: u64,
        field_planes: &[f32],
        organisms: Vec<V3Organism>,
    ) -> Result<(), CoreError> {
        let expected = self.field_pair.current().as_slice().len();
        if field_planes.len() != expected {
            return Err(CoreError::InvalidConfig(vec![flife_core::ConfigIssue {
                path: "backend_snapshot.field".to_owned(),
                problem: format!(
                    "field slice length {} does not match expected {expected}",
                    field_planes.len()
                ),
            }]));
        }
        self.tick = Tick::new(tick);
        self.next_organism_id = IdSequence::starting_at(next_organism_id.max(1));
        let max_lineage = organisms.iter().map(|o| o.lineage.get()).max().unwrap_or(0);
        let cur_next_lin = self.next_lineage_id.next_raw().unwrap_or(1);
        self.next_lineage_id =
            IdSequence::starting_at(cur_next_lin.max(max_lineage.saturating_add(1)));
        self.field_pair
            .current_mut()
            .as_mut_slice()
            .copy_from_slice(field_planes);
        flife_field::v3_env::rebuild_wall_proximity(self.field_pair.current_mut());
        self.field_pair.current_mut().rebuild_energy_far();
        flife_field::v3_fluid::recompute_derived_pressure_and_vorticity(
            self.field_pair.current_mut(),
            &self.v3.pressure,
        );
        self.obs_field
            .copy_static_environment_from(self.field_pair.current());
        self.organisms = organisms;

        // Re-anchor the CPU energy ledger to the exact restored GPU holdings so
        // subsequent CPU steps verify INV-03 from this handoff point without
        // fabricating unmeasured per-tick GPU flows (AGENTS.md Honesty Rule #3).
        let field_e = self.field_pair.current().conserved_energy_total();
        let mut org_e = CompensatedSum::ZERO;
        for org in &self.organisms {
            org_e.add(org.energy);
        }
        let holdings = Holdings::new(field_e, org_e.value())?;
        self.ledger = EnergyLedger::new(holdings, self.residual_budget);
        Ok(())
    }

    /// Committed energy ledger.
    #[must_use]
    pub const fn ledger(&self) -> &EnergyLedger {
        &self.ledger
    }

    /// Advance the world by one ordered scientific tick (`C.8` cancel-safe).
    ///
    /// On any numerical or invariant violation, the committed field, organisms,
    /// identity sequences, and energy ledger remain completely untouched.
    ///
    /// # Errors
    /// [`CoreError`] on any invariant violation (`INV-01`..`INV-05`) or overflow.
    #[expect(
        clippy::too_many_lines,
        reason = "the ordered v3 tick state machine reads clearest as one sequential pipeline"
    )]
    pub fn step(&mut self) -> Result<V3TickReport, CoreError> {
        let cfg = self.config.config();
        let chem = &cfg.chemistry;
        let costs = &cfg.costs;
        let repro = &cfg.reproduction;
        let dt = self.step_dt.seconds_per_tick();
        let next_tick = self.tick.next()?;
        let world_seed = cfg.seed;

        // Opening holdings measured from committed state
        let opening_field_e = self.field_pair.current().conserved_energy_total();
        let mut opening_org_e = CompensatedSum::ZERO;
        for org in &self.organisms {
            opening_org_e.add(org.energy);
        }
        let opening = Holdings::new(opening_field_e, opening_org_e.value())?;
        let mut tick_ledger = TickLedger::open(self.tick, opening, self.residual_budget);

        // -----------------------------------------------------------------
        // Phase 1: Steric density/pressure, tight-junction diffusion/decay,
        //          Beer-Lambert shaded ambient sunlight, fluid & advection
        // -----------------------------------------------------------------
        // Collect committed tick-n positions & compute O(N) CIC density + pressure
        // FIRST so tight-junction permeability and canopy self-shading both observe
        // exact committed tick-n organism density (INV-11, INV-14).
        self.obs_field
            .copy_static_environment_from(self.field_pair.current());
        self.positions_scratch.clear();
        self.positions_scratch.reserve(self.organisms.len());
        for org in &self.organisms {
            self.positions_scratch.push(org.position);
        }
        update_steric_density_and_pressure(
            &mut self.obs_field,
            &self.positions_scratch,
            &self.v3.pressure,
        );

        let morph_params = self.v3.morphogen_channel_params();
        let transport_report = transport_v3_diffusion_and_decay_with_tj(
            self.field_pair.current(),
            &mut self.obs_field,
            cfg.world.diffusion,
            cfg.world.decay_per_second,
            self.v3.pressure.tight_junction_kappa,
            self.v3.morphogens.enabled,
            &morph_params,
            self.step_dt,
        )?;
        if transport_report.conserved_decay_loss > 0.0 {
            tick_ledger.record(Flow::Decay, transport_report.conserved_decay_loss)?;
        }

        let ambient_injected = apply_ambient_sunlight(
            &mut self.obs_field,
            &self.v3.ambient,
            self.tick,
            self.step_dt,
        );
        if ambient_injected > 0.0 {
            tick_ledger.record(Flow::SourcePower, ambient_injected)?;
        }

        // Update 2D viscous fluid velocity from last tick's reaction impulses & project
        let mut fluid_report = step_viscous_fluid(
            &mut self.obs_field,
            &self.v3.fluid,
            self.step_dt,
            &mut self.fluid_scratch,
        )?;
        let adv_substeps = advect_v3_scalars_upwind(
            &mut self.obs_field,
            &self.v3.fluid,
            self.step_dt,
            &mut self.fluid_scratch,
        );
        fluid_report.advection_substeps = adv_substeps;
        self.obs_field.rebuild_energy_far();

        // Prepare spare next_field as exact copy of observation field before uptake debits
        let (_cur_ref, next_field) = self.field_pair.split_mut();
        next_field
            .as_mut_slice()
            .copy_from_slice(self.obs_field.as_slice());
        next_field.copy_static_environment_from(&self.obs_field);
        next_field
            .pressure_mut()
            .copy_from_slice(self.obs_field.pressure());
        next_field
            .vorticity_mut()
            .copy_from_slice(self.obs_field.vorticity());

        // -----------------------------------------------------------------
        // Phase 2: 64-input SO(2) body-frame sensing & independent skip-MLP
        // -----------------------------------------------------------------
        let n_orgs = self.organisms.len();
        let eval_interval = cfg.controller.evaluation_interval_ticks;
        let inv_area = 1.0 / self.obs_field.grid().cell_area();
        let mut observations = Vec::with_capacity(n_orgs);
        let mut decoded_actions = Vec::with_capacity(n_orgs);
        let mut evaluated_flags = Vec::with_capacity(n_orgs);
        let mut next_held_raws = Vec::with_capacity(n_orgs);
        let mut next_rec_states = Vec::with_capacity(n_orgs);
        self.requests_scratch.clear();
        self.requests_scratch.reserve(n_orgs);

        for org in &self.organisms {
            let age_s = age_seconds(org.birth_tick, self.tick, self.step_dt)?;
            let sense_in = V3OrganismSenseInput {
                position: org.position,
                velocity: org.velocity,
                heading: org.heading,
                energy: org.energy,
                age_seconds: age_s,
                energy_change_rate: org.recent_energy_delta,
                affinity: org.genome.affinity,
                recurrent_state: if self.v3.control.recurrent_enabled {
                    org.recurrent_state
                } else {
                    [0.0_f32; V3_REC_LEN]
                },
            };
            let obs = observe_v3(&self.obs_field, &self.scales, &sense_in);

            let due = !org.held_valid
                || ((next_tick.get() % u64::from(eval_interval)) as u32 == org.phase);
            let (raw, rec_next) = if due {
                let raw_out = match self.variant {
                    V3ModelVariant::ChemistryOnly => [0.0_f32; V3_RAW_OUTPUT_LEN],
                    _ => evaluate_skip_recurrent_f16(
                        self.shape,
                        &org.genome.weights_f16,
                        &obs.inputs,
                    )?,
                };
                let mut h_next = if self.v3.control.recurrent_enabled {
                    org.recurrent_state
                } else {
                    [0.0_f32; V3_REC_LEN]
                };
                if self.v3.control.recurrent_enabled {
                    update_recurrent_state(
                        &org.recurrent_state,
                        &raw_out[36..V3_RAW_OUTPUT_LEN],
                        self.v3.control.epigenetic_gate_bias,
                        &mut h_next,
                    )?;
                }
                (raw_out, h_next)
            } else if self.v3.control.recurrent_enabled {
                (org.held_raw, org.recurrent_state)
            } else {
                (org.held_raw, [0.0_f32; V3_REC_LEN])
            };

            let actions = decode_v3_actions(&raw, &self.decoding)?;
            // Saturating Michaelis-Menten uptake request modulated by neural harvest throttle
            let (local_e, _, _) = self.obs_field.sample_plane_with_grad(0, org.position);
            let local_r = (local_e * inv_area).max(0.0);
            let sat = local_r / (local_r + chem.uptake_half_saturation_density);
            let req = chem.uptake_capacity_per_second * dt * actions.uptake_throttle * sat;

            observations.push(obs);
            decoded_actions.push(actions);
            evaluated_flags.push(due);
            next_held_raws.push(raw);
            next_rec_states.push(rec_next);
            self.requests_scratch.push(req);
        }

        // -----------------------------------------------------------------
        // Phase 3: Two-pass demand/grant uptake from immutable obs_field (INV-04)
        // -----------------------------------------------------------------
        let _total_debited = resolve_and_debit_v3_uptake(
            &self.obs_field,
            next_field,
            &self.positions_scratch,
            &self.requests_scratch,
            &mut self.demand_scratch,
            &mut self.grants_scratch,
        );

        // -----------------------------------------------------------------
        // Phase 4: Per-organism ordered budget settlement (INV-05)
        // -----------------------------------------------------------------
        self.fluid_scratch.clear_impulses();
        let mut next_organisms = Vec::with_capacity(n_orgs + 64);
        let mut staged_births: Vec<V3Organism> = Vec::new();
        let mut next_org_id_seq = self.next_organism_id.clone();
        let rng = SemanticRng::new(world_seed);
        let birth_lane = Lane::new(0, LaneKind::Attempt, 0)?;

        let param_cost =
            (self.shape.total_params as f64) * costs.neural_energy_per_parameter_evaluation;
        let base_maint = costs.basal_energy_per_second * dt;
        let sensor_cost = costs.sensor_energy_per_second_at_unit_scale * dt;
        let motion_cost_coeff = costs.motion_energy_per_speed_squared_second * dt;
        let eff_max = chem.maximum_efficiency.clamp(0.0, 1.0);
        let eff_min = (eff_max * 0.15).clamp(0.0, eff_max);
        let eff_neutral = 0.5 * (eff_min + eff_max);
        let cooldown_ticks = self.config.report().cooldown_ticks.get();
        let max_pop = cfg.population.maximum_count as usize;
        let mut live_count_proj = n_orgs;
        let mut births_count = 0_u32;
        let mut refused_births_capacity = 0_u32;
        let mut deaths_count = 0_u32;

        for (i, org) in self.organisms.iter().enumerate() {
            let obs = &observations[i];
            let act = &decoded_actions[i];
            let grant = &self.grants_scratch[i];
            let mut budget = EnergyBudget::new(org.energy)?;

            // 4a. Chemistry settlement (8D affinity gain, toxicity, symplectic byproduct)
            if grant.energy > 0.0 {
                let u = grant.energy;
                let inv_u = 1.0 / u;
                let mut z = [0.0_f64; V3_MOMENT_COUNT];
                let mut z_norm_sq = 0.0_f64;
                let mut align = 0.0_f64;
                for k in 0..V3_MOMENT_COUNT {
                    let zk = (grant.moments[k] * inv_u).clamp(-1.0, 1.0);
                    z[k] = zk;
                    z_norm_sq += zk * zk;
                    align += org.genome.affinity[k] * zk;
                }
                let z_norm = z_norm_sq.sqrt().clamp(0.0, 1.0);
                // Blend neutral autotrophic conversion with polarized affinity-matched conversion
                let cos_a = if z_norm > 1e-12 {
                    (align / z_norm).clamp(-1.0, 1.0)
                } else {
                    0.0
                };
                let (eff_neut_cur, polarized_eff) = if self.v3.trophics.strict_trophics {
                    // Option A: Strict trophic specialization: dilute neutral sunlight yields
                    // 0.35 * eff_max while aligned living/symbiotic/corpse chemistry yields
                    // eff_max * max(0, cos_a)^2 (up to 2.86x richer than raw light!).
                    let pos = cos_a.max(0.0);
                    (0.35 * eff_max, eff_max * pos * pos)
                } else {
                    // Option B (legacy): Broad linear affinity conversion
                    (
                        eff_neutral,
                        eff_min + (eff_max - eff_min) * (0.5 * (1.0 + cos_a)),
                    )
                };
                let eff = ((1.0 - z_norm) * eff_neut_cur + z_norm * polarized_eff).clamp(0.0, 1.0);
                let gain = (u * eff).min(u);
                let unconverted = (u - gain).max(0.0);

                // Symplectic metabolic waste returned cleanly to field (exact conservation!)
                let waste_credited =
                    if self.v3.trophics.symplectic_waste_fraction > 0.0 && unconverted > 0.0 {
                        let waste_want = unconverted * self.v3.trophics.symplectic_waste_fraction;
                        let waste_dir = symplectic_partner_8(&org.genome.affinity);
                        next_field.deposit_conserved_cic(org.position, waste_want, &waste_dir)
                    } else {
                        0.0
                    };

                // Record uptake & byproduct with exact conservation
                let net_uptake_debit = (u - waste_credited).max(gain);
                tick_ledger.transfer(Transfer::Uptake, net_uptake_debit, gain)?;
                if waste_credited > 0.0 {
                    tick_ledger.transfer(
                        Transfer::MetabolicByproduct,
                        waste_credited,
                        waste_credited,
                    )?;
                }
                budget.credit(gain)?;

                // Clipped toxicity (C.2): negative alignment inflicts real metabolic damage
                let tox_mismatch = (-align).max(0.0);
                if chem.toxicity_sensitivity > 0.0 && tox_mismatch > 0.0 {
                    let tox_req = chem.toxicity_sensitivity * u * tox_mismatch;
                    let tox_pay = budget.pay(tox_req)?;
                    if tox_pay.paid > 0.0 {
                        tick_ledger.record(Flow::Toxicity, tox_pay.paid)?;
                    }
                }
            }

            // 4b. Maintenance (basal * senescence, sensor, controller)
            if !budget.is_exhausted() {
                let age_s = age_seconds(org.birth_tick, self.tick, self.step_dt)?;
                let sen_mult = if self.v3.trophics.senescence_scale_seconds > 0.0 {
                    let ratio = age_s / self.v3.trophics.senescence_scale_seconds;
                    (1.0 + ratio * ratio).min(self.v3.trophics.senescence_max_multiplier)
                } else {
                    1.0
                };
                let p_basal = budget.pay(base_maint * sen_mult)?;
                if p_basal.paid > 0.0 {
                    tick_ledger.record(Flow::Maintenance, p_basal.paid)?;
                }
            }
            if !budget.is_exhausted() && sensor_cost > 0.0 {
                let p_sens = budget.pay(sensor_cost)?;
                if p_sens.paid > 0.0 {
                    tick_ledger.record(Flow::SensorCost, p_sens.paid)?;
                }
            }
            if !budget.is_exhausted() && evaluated_flags[i] && param_cost > 0.0 {
                let p_ctrl = budget.pay(param_cost)?;
                if p_ctrl.paid > 0.0 {
                    tick_ledger.record(Flow::ControllerCost, p_ctrl.paid)?;
                }
            }

            // 4c. Fluid-coupled affordable motion + Newton's 3rd-law recoil + wall reflection
            let mut new_pos = org.position;
            let mut new_vel = org.velocity;
            let mut new_heading = org.heading;
            if !budget.is_exhausted() {
                let a_active = active_motor_acceleration_v3(
                    org.heading,
                    obs,
                    act,
                    &self.v3,
                    chem.maximum_acceleration,
                );
                let a_pressure = if self.v3.pressure.enabled {
                    [
                        -self.v3.pressure.force_gain * obs.grad_pressure[0],
                        -self.v3.pressure.force_gain * obs.grad_pressure[1],
                    ]
                } else {
                    [0.0, 0.0]
                };
                let a_gravity = if self.v3.environment.enabled {
                    [self.v3.environment.gravity_x, self.v3.environment.gravity_y]
                } else {
                    [0.0, 0.0]
                };
                let u_fluid = if self.v3.fluid.enabled {
                    obs.fluid_velocity
                } else {
                    [0.0, 0.0]
                };

                let v_rel_0 = [org.velocity[0] - u_fluid[0], org.velocity[1] - u_fluid[1]];
                let mut v_rel = [
                    self.drag_decay * v_rel_0[0]
                        + self.drag_force_coeff * (a_active[0] + a_pressure[0] + a_gravity[0]),
                    self.drag_decay * v_rel_0[1]
                        + self.drag_force_coeff * (a_active[1] + a_pressure[1] + a_gravity[1]),
                ];
                let mut v_prop = [u_fluid[0] + v_rel[0], u_fluid[1] + v_rel[1]];
                let speed = v_prop[0].hypot(v_prop[1]);
                if speed > chem.maximum_speed && speed > 0.0 {
                    let s = chem.maximum_speed / speed;
                    v_prop[0] *= s;
                    v_prop[1] *= s;
                    v_rel = [v_prop[0] - u_fluid[0], v_prop[1] - u_fluid[1]];
                }

                // Affordable motion cost on active/relative kinetic effort (whole v_rel scaled if unaffordable)
                let rel_speed_sq = v_rel[0] * v_rel[0] + v_rel[1] * v_rel[1];
                let cost_req = motion_cost_coeff * rel_speed_sq;
                let mut thrust_afford_scale = 1.0_f64;
                if cost_req > 0.0 {
                    let avail = budget.remaining();
                    if cost_req > avail {
                        let scale = (avail / cost_req).max(0.0).sqrt();
                        v_rel[0] *= scale;
                        v_rel[1] *= scale;
                        v_prop = [u_fluid[0] + v_rel[0], u_fluid[1] + v_rel[1]];
                        thrust_afford_scale = scale;
                    }
                    let pay = budget.pay(cost_req)?;
                    if pay.paid > 0.0 {
                        tick_ledger.record(Flow::MotionCost, pay.paid)?;
                    }
                }

                // Newton's 3rd-law reaction impulse deposited CIC into fluid for next tick!
                if self.v3.fluid.enabled && self.v3.fluid.reaction_coupling > 0.0 {
                    let rc = -self.v3.fluid.reaction_coupling * thrust_afford_scale * dt;
                    self.fluid_scratch.deposit_reaction_impulse(
                        &self.obs_field,
                        org.position,
                        [rc * a_active[0], rc * a_active[1]],
                    );
                }

                // Heading turn + fluid vorticity rotation
                let dtheta = dt
                    * (act.turn_rate_norm * self.v3.control.turn_rate_limit
                        + if self.v3.fluid.enabled {
                            self.v3.fluid.vorticity_turn_coupling * 0.5 * obs.fluid_vorticity
                        } else {
                            0.0
                        });
                new_heading = (org.heading + dtheta).rem_euclid(TAU);

                // Position step with specular reflection off static barriers
                let (stepped_pos, stepped_vel) = step_position_with_barriers(
                    &self.obs_field,
                    org.position,
                    v_prop,
                    dt,
                    self.v3.environment.wall_restitution,
                )?;
                new_pos = stepped_pos;
                new_vel = stepped_vel;
            }

            // 4d. Paid morphogen secretion (Flow::Signaling, zero harvestable energy!)
            if !budget.is_exhausted() && self.v3.morphogens.enabled {
                let m_cfg = &self.v3.morphogens;
                let max_mass_tick = m_cfg.max_secretion_rate_per_second * dt;
                for (k, &rate) in act.morphogen_secretion.iter().enumerate() {
                    if budget.is_exhausted() {
                        break;
                    }
                    if rate <= 0.01 || max_mass_tick <= 0.0 {
                        continue;
                    }
                    let mass_req = rate * max_mass_tick;
                    let cost_req = mass_req * m_cfg.secretion_cost_per_unit;
                    if cost_req > 0.0 {
                        let pay = budget.pay(cost_req)?;
                        let paid = pay.paid;
                        if paid > 0.0 {
                            tick_ledger.record(Flow::Signaling, paid)?;
                            let mass_actual = mass_req * (paid / cost_req);
                            next_field.deposit_morphogen_cic(k, new_pos, mass_actual);
                        }
                    } else {
                        next_field.deposit_morphogen_cic(k, new_pos, mass_req);
                    }
                }
            }

            // 4e. Conserved emission & optional lytic antagonistic emission at post-motion pos (C.4)
            if !budget.is_exhausted()
                && let Some(dir) = act.emission_direction
                && act.emission_spend_fraction > 0.0
            {
                let spend_req = budget.remaining() * act.emission_spend_fraction;
                let pay = budget.pay(spend_req)?;
                let paid = pay.paid;
                if paid > 0.0 {
                    let deposit_want = paid * cfg.emission.transfer_efficiency;
                    let credited = next_field.deposit_conserved_cic(new_pos, deposit_want, &dir);
                    tick_ledger.transfer(Transfer::Emission, paid, credited)?;
                }
            }

            if !budget.is_exhausted()
                && self.v3.trophics.lysis_enabled
                && act.lysis_expression > 0.5
                && self.v3.trophics.lysis_rate_per_second > 0.0
            {
                let strength = (act.lysis_expression - 0.5) * 2.0;
                let frac = expm1_neg(self.v3.trophics.lysis_rate_per_second * strength * dt)
                    .unwrap_or(1.0);
                let spend_req = budget.remaining() * frac;
                let pay = budget.pay(spend_req)?;
                let paid = pay.paid;
                if paid > 0.0 {
                    let (lysis_pos, lysis_dir) = match self.v3.trophics.lysis_mode.as_str() {
                        "symplectic" => {
                            // Option A: Zero self-toxicity (`a . J a == 0`), toxic to `-J a` rivals,
                            // nutritious to `+J a` obligate symbionts!
                            (new_pos, symplectic_partner_8(&org.genome.affinity))
                        }
                        "forward-kin" => {
                            // Option B: Forward-projected kin-safe chemical jet (`+a` ahead of nose):
                            // edible to kin (+1.0), lethal toxin (-1.0) to antipodal prey in front!
                            // Matches Metal & CUDA: if the projected point hits a solid barrier, fall
                            // back to `new_pos` rather than snapping across a 1-cell wall.
                            let jet_raw = [
                                new_pos[0] + 1.4 * new_heading.cos(),
                                new_pos[1] + 1.4 * new_heading.sin(),
                            ];
                            let jet_pos = self
                                .obs_field
                                .grid()
                                .wrap_position(jet_raw)
                                .ok()
                                .filter(|&p| {
                                    !self
                                        .obs_field
                                        .is_solid(flife_field::v3_env::cell_of_position(
                                            &self.obs_field,
                                            p,
                                        ))
                                })
                                .unwrap_or(new_pos);
                            (jet_pos, org.genome.affinity)
                        }
                        _ => {
                            // Legacy `"self-anti"`: antipodal `-a` at `new_pos`
                            let mut anti_dir = [0.0_f64; V3_MOMENT_COUNT];
                            for k in 0..V3_MOMENT_COUNT {
                                anti_dir[k] = -org.genome.affinity[k];
                            }
                            (new_pos, anti_dir)
                        }
                    };
                    let deposit_want = paid * self.v3.trophics.lysis_efficiency;
                    let credited =
                        next_field.deposit_conserved_cic(lysis_pos, deposit_want, &lysis_dir);
                    tick_ledger.transfer(Transfer::Emission, paid, credited)?;
                }
            }

            // 4f. Reproduction proposal: oriented budding + asymmetric epigenetic differentiation
            let mut next_cooldown = org.cooldown_until;
            if !budget.is_exhausted()
                && self.tick >= org.cooldown_until
                && budget.remaining() >= repro.minimum_parent_energy_before_attempt
                && act.birth_probability > 0.0
            {
                let b_words = rng.block(Address {
                    stream: Stream::Birth,
                    entity: org.id.get(),
                    ordinal: self.tick.get(),
                    lane: birth_lane,
                    draw: 0,
                });
                if half_open_unit(b_words[0]) < act.birth_probability {
                    if live_count_proj >= max_pop {
                        refused_births_capacity += 1;
                    } else {
                        let avail_after_cost = budget.remaining() - costs.birth_energy;
                        let child_e = avail_after_cost * act.child_energy_fraction;
                        let parent_after = avail_after_cost - child_e;
                        if avail_after_cost > 0.0
                            && child_e >= repro.minimum_child_energy
                            && parent_after >= repro.minimum_parent_energy_after_split
                        {
                            let child_id = next_org_id_seq.issue()?;
                            let child_genome = match self.variant {
                                V3ModelVariant::FreshOffspring => {
                                    founder_v3_genome(world_seed, child_id, self.shape)?
                                }
                                V3ModelVariant::FixedController => {
                                    mutate_v3_genome(
                                        world_seed,
                                        org.id,
                                        self.tick.get(),
                                        &org.genome,
                                        cfg.mutation.weight_probability,
                                        cfg.mutation.weight_standard_deviation,
                                        &self.v3.mutation,
                                        true,
                                    )?
                                    .0
                                }
                                V3ModelVariant::Full | V3ModelVariant::ChemistryOnly => {
                                    mutate_v3_genome(
                                        world_seed,
                                        org.id,
                                        self.tick.get(),
                                        &org.genome,
                                        cfg.mutation.weight_probability,
                                        cfg.mutation.weight_standard_deviation,
                                        &self.v3.mutation,
                                        false,
                                    )?
                                    .0
                                }
                            };

                            // Charge parent exact birth_energy + child_e (Transfer::ChildEndowment)
                            let total_debit = costs.birth_energy + child_e;
                            let pay = budget.pay(total_debit)?;
                            let paid_total = pay.paid;
                            let actual_child_e = child_e.min(paid_total);
                            tick_ledger.transfer(
                                Transfer::ChildEndowment,
                                paid_total,
                                actual_child_e,
                            )?;

                            // Oriented budding displacement & asymmetric epigenetic state kick
                            // Option A (`oriented_budding = true`): neural-chosen angle relative to heading.
                            // Option B (`oriented_budding = false`): deterministic isotropic uniform angle.
                            let bud_angle = if self.v3.control.oriented_budding {
                                new_heading + act.budding_angle_offset
                            } else {
                                half_open_unit(b_words[1]) * TAU
                            };
                            let r_bud = self.v3.control.budding_offset_radius;
                            let raw_child_pos = [
                                new_pos[0] + r_bud * bud_angle.cos(),
                                new_pos[1] + r_bud * bud_angle.sin(),
                            ];
                            let child_pos = snap_to_fluid_position(&self.obs_field, raw_child_pos)?;

                            let mut child_h = if self.v3.control.recurrent_enabled {
                                next_rec_states[i]
                            } else {
                                [0.0_f32; V3_REC_LEN]
                            };
                            let kick_amp = (act.asymmetric_diff_kick
                                * self.v3.control.asymmetric_division_kick)
                                as f32;
                            if self.v3.control.recurrent_enabled && kick_amp > 0.0 {
                                for (k, hk) in child_h.iter_mut().enumerate() {
                                    *hk = (*hk + kick_amp * org.genome.epigenetic_kick_dir[k])
                                        .clamp(-1.0, 1.0);
                                }
                            }

                            let child_phase = stable_phase(child_id, eval_interval)?;
                            staged_births.push(V3Organism {
                                id: child_id,
                                lineage: org.lineage,
                                generation: org.generation.child()?,
                                birth_tick: next_tick,
                                cooldown_until: Tick::new(
                                    next_tick.get().saturating_add(cooldown_ticks),
                                ),
                                phase: child_phase,
                                position: child_pos,
                                velocity: new_vel,
                                heading: bud_angle.rem_euclid(TAU),
                                energy: actual_child_e,
                                recent_energy_delta: 0.0,
                                held_raw: [0.0; V3_RAW_OUTPUT_LEN],
                                held_valid: false,
                                recurrent_state: child_h,
                                genome: child_genome,
                            });
                            next_cooldown =
                                Tick::new(next_tick.get().saturating_add(cooldown_ticks));
                            live_count_proj += 1;
                            births_count += 1;
                        }
                    }
                }
            }

            // 4g. Tiny-energy policy & death/corpse recycling (INV-01, C.12)
            let rem = budget.remaining();
            let alive = !budget.is_exhausted() && rem > cfg.world.tiny_energy_threshold;
            if alive {
                next_organisms.push(V3Organism {
                    id: org.id,
                    lineage: org.lineage,
                    generation: org.generation,
                    birth_tick: org.birth_tick,
                    cooldown_until: next_cooldown,
                    phase: org.phase,
                    position: new_pos,
                    velocity: new_vel,
                    heading: new_heading,
                    energy: rem,
                    recent_energy_delta: (rem - org.energy) / dt,
                    held_raw: next_held_raws[i],
                    held_valid: true,
                    recurrent_state: next_rec_states[i],
                    genome: org.genome.clone(),
                });
            } else {
                deaths_count += 1;
                live_count_proj = live_count_proj.saturating_sub(1);
                if rem > 0.0 {
                    if rem <= cfg.world.tiny_energy_threshold && !budget.is_exhausted() {
                        tick_ledger.record(Flow::TinyReservoir, rem)?;
                    } else {
                        let rec_want = rem * cfg.death.residual_energy_recycle_fraction;
                        let credited = next_field.deposit_conserved_cic(
                            new_pos,
                            rec_want,
                            &org.genome.affinity,
                        );
                        tick_ledger.transfer(Transfer::Recycling, rem, credited)?;
                    }
                }
            }
        }

        // Append newly born organisms (strictly ascending OrganismId order!)
        next_organisms.extend(staged_births);

        // Fold this tick's Newton's 3rd-law fluid reaction impulses directly into
        // `next_field`'s fluid velocity (masked to fluid cells & clamped to u_max)
        // so zero transient cross-tick state lives outside `V3FieldState`!
        if self.v3.fluid.enabled && self.v3.fluid.reaction_coupling > 0.0 {
            let cells = next_field.cell_count();
            let u_max = self.v3.fluid.max_speed as f32;
            let u_max_sq = u_max * u_max;
            let barrier_start = flife_field::v3::V3_BARRIER_PLANE * cells;
            let ux_start = flife_field::v3::V3_FLUID_UX_PLANE * cells;
            let uy_start = flife_field::v3::V3_FLUID_UY_PLANE * cells;
            let data = next_field.as_mut_slice();
            for idx in 0..cells {
                if data[barrier_start + idx] > 0.5 {
                    continue;
                }
                let mut ux = data[ux_start + idx] + self.fluid_scratch.impulse_x[idx];
                let mut uy = data[uy_start + idx] + self.fluid_scratch.impulse_y[idx];
                let sq = ux * ux + uy * uy;
                if sq > u_max_sq && sq > 0.0 {
                    let s = u_max / sq.sqrt();
                    ux *= s;
                    uy *= s;
                }
                data[ux_start + idx] = ux;
                data[uy_start + idx] = uy;
            }
        }
        self.fluid_scratch.clear_impulses();

        // -----------------------------------------------------------------
        // Phase 5: Field invariants, energy ledger closure, & atomic commit
        // -----------------------------------------------------------------
        next_field.contract_cone_strict();
        let field_summary = next_field.check_invariants(self.cone_tolerance)?;

        let mut closing_org_e = CompensatedSum::ZERO;
        let mut lineages = BTreeSet::new();
        let mut h_sum = [0.0_f64; V3_REC_LEN];
        let mut h_sq = [0.0_f64; V3_REC_LEN];
        for org in &next_organisms {
            if !org.energy.is_finite() || org.energy <= 0.0 {
                return Err(CoreError::NumericalInvalid {
                    quantity: "v3 organism energy (INV-01)",
                    detail: format!(
                        "organism {} committed with energy {}",
                        org.id.get(),
                        org.energy
                    ),
                });
            }
            closing_org_e.add(org.energy);
            lineages.insert(org.lineage.get());
            for k in 0..V3_REC_LEN {
                let v = f64::from(org.recurrent_state[k]);
                h_sum[k] += v;
                h_sq[k] += v * v;
            }
        }
        let closing = Holdings::new(field_summary.energy_total, closing_org_e.value())?;
        let closure = tick_ledger.close(closing)?;

        // Record into cumulative EnergyLedger (validates continuity & cumulative budget!)
        let mut next_ledger = self.ledger.clone();
        next_ledger.commit(&closure)?;

        // Compute diagnostic morphogen mass & epigenetic state variance
        let mut total_morphogen_mass = 0.0_f64;
        for k in 0..V3_MORPHOGEN_COUNT {
            for &v in next_field.morphogen(k) {
                total_morphogen_mass += f64::from(v);
            }
        }
        let pop_len = next_organisms.len();
        let (mean_energy, epigenetic_variance) = if pop_len > 0 {
            let inv_n = 1.0 / (pop_len as f64);
            let mut var_sum = 0.0_f64;
            for k in 0..V3_REC_LEN {
                let mu = h_sum[k] * inv_n;
                var_sum += (h_sq[k] * inv_n - mu * mu).max(0.0);
            }
            (closing_org_e.value() * inv_n, var_sum / (V3_REC_LEN as f64))
        } else {
            (0.0, 0.0)
        };

        // Atomic commit (all fallible checks passed!)
        self.field_pair.publish();
        self.organisms = next_organisms;
        self.next_organism_id = next_org_id_seq;
        self.ledger = next_ledger;
        self.tick = next_tick;

        Ok(V3TickReport {
            tick: self.tick,
            population: pop_len as u32,
            births: births_count,
            refused_births_capacity,
            deaths: deaths_count,
            closure,
            transport: transport_report,
            fluid: fluid_report,
            field: field_summary,
            distinct_lineages: lineages.len() as u32,
            mean_energy,
            total_morphogen_mass,
            epigenetic_variance,
            ambient_injected,
        })
    }

    /// Deterministic SHA-256 digest of the complete committed world state.
    #[must_use]
    pub fn state_digest(&self) -> Sha256Digest {
        let mut h = Sha256Stream::new();
        h.update(b"flife.v3.state.v1");
        h.update(&self.tick.get().to_le_bytes());
        h.update(&(self.organisms.len() as u64).to_le_bytes());
        for &v in self.field().as_slice() {
            let bits = if v == 0.0 { 0_u32 } else { v.to_bits() };
            h.update(&bits.to_le_bytes());
        }
        for org in &self.organisms {
            h.update(&org.id.get().to_le_bytes());
            h.update(&org.lineage.get().to_le_bytes());
            h.update(&org.generation.get().to_le_bytes());
            h.update(&org.position[0].to_bits().to_le_bytes());
            h.update(&org.position[1].to_bits().to_le_bytes());
            h.update(&org.velocity[0].to_bits().to_le_bytes());
            h.update(&org.velocity[1].to_bits().to_le_bytes());
            h.update(&org.heading.to_bits().to_le_bytes());
            h.update(&org.energy.to_bits().to_le_bytes());
            for &s in &org.recurrent_state {
                h.update(&s.to_bits().to_le_bytes());
            }
            for &a in &org.genome.affinity {
                h.update(&a.to_bits().to_le_bytes());
            }
            for &w in &org.genome.weights_f16 {
                h.update(&w.to_bits().to_le_bytes());
            }
        }
        h.finish()
    }

    /// Encode the complete committed `V3World` into a SHA-256-sealed binary
    /// checkpoint v4 payload (`WORLD_V3_CHUNK_VERSION = 4`) for persistence
    /// (`flife-store`) and zero-ambiguity GPU handoff (Metal / Dual-4090 CUDA).
    #[must_use]
    pub fn encode_checkpoint_v4(&self) -> Vec<u8> {
        let toml_bytes = self.config.canonical_toml().into_bytes();
        let field_slice = self.field().as_slice();
        let mut payload = Vec::with_capacity(
            64 + toml_bytes.len() + field_slice.len() * 4 + self.organisms.len() * 8192,
        );
        payload.extend_from_slice(&V3_CHECKPOINT_MAGIC);
        payload.extend_from_slice(&WORLD_V3_CHUNK_VERSION.to_le_bytes());
        payload.extend_from_slice(&(toml_bytes.len() as u32).to_le_bytes());
        payload.extend_from_slice(&toml_bytes);

        payload.extend_from_slice(&self.tick.get().to_le_bytes());
        let write_opt_u64 = |buf: &mut Vec<u8>, opt: Option<u64>| match opt {
            Some(v) => {
                buf.push(1);
                buf.extend_from_slice(&v.to_le_bytes());
            }
            None => {
                buf.push(0);
                buf.extend_from_slice(&0_u64.to_le_bytes());
            }
        };
        write_opt_u64(&mut payload, self.next_organism_id.next_raw());
        write_opt_u64(&mut payload, self.next_lineage_id.next_raw());

        // Ledger state (exact compensated parts + drift fit)
        let lstate = self.ledger.state();
        payload.extend_from_slice(&lstate.initial.field().to_bits().to_le_bytes());
        payload.extend_from_slice(&lstate.initial.organisms().to_bits().to_le_bytes());
        payload.extend_from_slice(&lstate.last.field().to_bits().to_le_bytes());
        payload.extend_from_slice(&lstate.last.organisms().to_bits().to_le_bytes());
        write_opt_u64(&mut payload, lstate.next_tick.map(Tick::get));
        payload.extend_from_slice(&lstate.ticks.to_le_bytes());
        for sum in [
            lstate.injected,
            lstate.removed,
            lstate.dissipated,
            lstate.turnover,
            lstate.residual,
        ] {
            let [a, b] = sum.parts();
            payload.extend_from_slice(&a.to_bits().to_le_bytes());
            payload.extend_from_slice(&b.to_bits().to_le_bytes());
        }
        payload.extend_from_slice(&lstate.largest_tick_residual.to_bits().to_le_bytes());
        for &d in &lstate.drift {
            payload.extend_from_slice(&d.to_bits().to_le_bytes());
        }

        // 21-plane field state
        payload.extend_from_slice(&(field_slice.len() as u64).to_le_bytes());
        for &v in field_slice {
            payload.extend_from_slice(&v.to_bits().to_le_bytes());
        }

        // Live organisms + independent F16 genomes
        payload.extend_from_slice(&(self.organisms.len() as u32).to_le_bytes());
        payload.extend_from_slice(&(self.shape.total_params as u32).to_le_bytes());
        for org in &self.organisms {
            payload.extend_from_slice(&org.id.get().to_le_bytes());
            payload.extend_from_slice(&org.lineage.get().to_le_bytes());
            payload.extend_from_slice(&org.generation.get().to_le_bytes());
            payload.extend_from_slice(&org.birth_tick.get().to_le_bytes());
            payload.extend_from_slice(&org.cooldown_until.get().to_le_bytes());
            payload.extend_from_slice(&org.phase.to_le_bytes());
            payload.push(u8::from(org.held_valid));
            payload.extend_from_slice(&org.position[0].to_bits().to_le_bytes());
            payload.extend_from_slice(&org.position[1].to_bits().to_le_bytes());
            payload.extend_from_slice(&org.velocity[0].to_bits().to_le_bytes());
            payload.extend_from_slice(&org.velocity[1].to_bits().to_le_bytes());
            payload.extend_from_slice(&org.heading.to_bits().to_le_bytes());
            payload.extend_from_slice(&org.energy.to_bits().to_le_bytes());
            payload.extend_from_slice(&org.recent_energy_delta.to_bits().to_le_bytes());
            for &r in &org.held_raw {
                payload.extend_from_slice(&r.to_bits().to_le_bytes());
            }
            for &h in &org.recurrent_state {
                payload.extend_from_slice(&h.to_bits().to_le_bytes());
            }
            for &a in &org.genome.affinity {
                payload.extend_from_slice(&a.to_bits().to_le_bytes());
            }
            for &e in &org.genome.epigenetic_kick_dir {
                payload.extend_from_slice(&e.to_bits().to_le_bytes());
            }
            for &w in &org.genome.weights_f16 {
                payload.extend_from_slice(&w.to_bits().to_le_bytes());
            }
        }

        // Trailing 32-byte SHA-256 seal
        let seal = Sha256Digest::of(&payload);
        payload.extend_from_slice(seal.as_bytes());
        payload
    }

    /// Decode and verify a SHA-256-sealed binary `field-ecology-v3` checkpoint v4.
    ///
    /// # Errors
    /// [`CoreError::IncompatibleCheckpoint`] if magic, version, seal, or lengths
    /// are corrupted or invalid.
    pub fn decode_checkpoint_v4(bytes: &[u8]) -> Result<Self, CoreError> {
        let bad = |msg: &str| CoreError::IncompatibleCheckpoint {
            reason: msg.to_owned(),
        };
        if bytes.len() < 48 {
            return Err(bad("v3 checkpoint truncated"));
        }
        let body_len = bytes.len() - 32;
        let expected_seal = Sha256Digest::of(&bytes[..body_len]);
        if &bytes[body_len..] != expected_seal.as_bytes() {
            return Err(bad("v3 checkpoint SHA-256 seal mismatch"));
        }
        let body = &bytes[..body_len];
        let mut cursor = 0_usize;

        let take = |cur: &mut usize, n: usize| -> Result<&[u8], CoreError> {
            let end = cur
                .checked_add(n)
                .ok_or_else(|| bad("checkpoint overflow"))?;
            if end > body.len() {
                return Err(bad("unexpected EOF in v3 checkpoint"));
            }
            let slice = &body[*cur..end];
            *cur = end;
            Ok(slice)
        };
        let take_u32 = |cur: &mut usize| -> Result<u32, CoreError> {
            let b = take(cur, 4)?;
            Ok(u32::from_le_bytes([b[0], b[1], b[2], b[3]]))
        };
        let take_u64 = |cur: &mut usize| -> Result<u64, CoreError> {
            let b = take(cur, 8)?;
            Ok(u64::from_le_bytes([
                b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7],
            ]))
        };
        let take_f32 =
            |cur: &mut usize| -> Result<f32, CoreError> { Ok(f32::from_bits(take_u32(cur)?)) };
        let take_f64 =
            |cur: &mut usize| -> Result<f64, CoreError> { Ok(f64::from_bits(take_u64(cur)?)) };

        if take(&mut cursor, 8)? != V3_CHECKPOINT_MAGIC {
            return Err(bad("wrong v3 checkpoint magic"));
        }
        let version = take_u32(&mut cursor)?;
        if version != WORLD_V3_CHUNK_VERSION {
            return Err(bad(&format!(
                "unsupported v3 checkpoint version {version} (expected {WORLD_V3_CHUNK_VERSION})"
            )));
        }
        let toml_len = take_u32(&mut cursor)? as usize;
        let toml_str = std::str::from_utf8(take(&mut cursor, toml_len)?)
            .map_err(|_| bad("v3 checkpoint config is not valid UTF-8"))?;
        let config = ValidatedConfig::from_toml(toml_str)?;
        let mut world = Self::new(config)?;

        let take_opt_u64 = |cur: &mut usize| -> Result<Option<u64>, CoreError> {
            let tag = take(cur, 1)?[0];
            let val = take_u64(cur)?;
            Ok(if tag != 0 { Some(val) } else { None })
        };
        let take_sum = |cur: &mut usize| -> Result<CompensatedSum, CoreError> {
            let a = take_f64(cur)?;
            let b = take_f64(cur)?;
            Ok(CompensatedSum::from_parts([a, b]))
        };

        world.tick = Tick::new(take_u64(&mut cursor)?);
        world.next_organism_id = IdSequence::resume(take_opt_u64(&mut cursor)?);
        world.next_lineage_id = IdSequence::resume(take_opt_u64(&mut cursor)?);

        let lstate = LedgerState {
            initial: Holdings::new(take_f64(&mut cursor)?, take_f64(&mut cursor)?)?,
            last: Holdings::new(take_f64(&mut cursor)?, take_f64(&mut cursor)?)?,
            next_tick: take_opt_u64(&mut cursor)?.map(Tick::new),
            ticks: take_u64(&mut cursor)?,
            injected: take_sum(&mut cursor)?,
            removed: take_sum(&mut cursor)?,
            dissipated: take_sum(&mut cursor)?,
            turnover: take_sum(&mut cursor)?,
            residual: take_sum(&mut cursor)?,
            largest_tick_residual: take_f64(&mut cursor)?,
            drift: [
                take_f64(&mut cursor)?,
                take_f64(&mut cursor)?,
                take_f64(&mut cursor)?,
                take_f64(&mut cursor)?,
                take_f64(&mut cursor)?,
            ],
        };
        world.ledger = EnergyLedger::restore(lstate, world.residual_budget)?;

        let expected_field_elems = (world.field().cell_count() * V3_PLANES) as u64;
        let field_elems = take_u64(&mut cursor)?;
        if field_elems != expected_field_elems {
            return Err(bad("v3 checkpoint field length mismatch"));
        }
        for slot in world.field_pair.current_mut().as_mut_slice().iter_mut() {
            *slot = take_f32(&mut cursor)?;
        }
        flife_field::v3_env::rebuild_wall_proximity(world.field_pair.current_mut());
        world.field_pair.current_mut().rebuild_energy_far();
        flife_field::v3_fluid::recompute_derived_pressure_and_vorticity(
            world.field_pair.current_mut(),
            &world.v3.pressure,
        );
        world
            .obs_field
            .copy_static_environment_from(world.field_pair.current());

        let n_orgs = take_u32(&mut cursor)? as usize;
        let total_params = take_u32(&mut cursor)? as usize;
        if total_params != world.shape.total_params {
            return Err(bad("v3 checkpoint genome parameter count mismatch"));
        }
        let mut orgs = Vec::with_capacity(n_orgs);
        for _ in 0..n_orgs {
            let id = OrganismId::new(take_u64(&mut cursor)?);
            let lineage = LineageId::new(take_u64(&mut cursor)?);
            let generation = Generation::new(take_u32(&mut cursor)?);
            let birth_tick = Tick::new(take_u64(&mut cursor)?);
            let cooldown_until = Tick::new(take_u64(&mut cursor)?);
            let phase = take_u32(&mut cursor)?;
            let held_valid = take(&mut cursor, 1)?[0] != 0;
            let position = [take_f64(&mut cursor)?, take_f64(&mut cursor)?];
            let velocity = [take_f64(&mut cursor)?, take_f64(&mut cursor)?];
            let heading = take_f64(&mut cursor)?;
            let energy = take_f64(&mut cursor)?;
            let recent_energy_delta = take_f64(&mut cursor)?;
            let mut held_raw = [0.0_f32; V3_RAW_OUTPUT_LEN];
            for r in &mut held_raw {
                *r = take_f32(&mut cursor)?;
            }
            let mut recurrent_state = [0.0_f32; V3_REC_LEN];
            for h in &mut recurrent_state {
                *h = take_f32(&mut cursor)?;
            }
            let mut affinity = [0.0_f64; V3_MOMENT_COUNT];
            for a in &mut affinity {
                *a = take_f64(&mut cursor)?;
            }
            let mut epigenetic_kick_dir = [0.0_f32; V3_REC_LEN];
            for e in &mut epigenetic_kick_dir {
                *e = take_f32(&mut cursor)?;
            }
            let mut weights_f16 = Vec::with_capacity(total_params);
            for _ in 0..total_params {
                let b = take(&mut cursor, 2)?;
                let bits = u16::from_le_bytes([b[0], b[1]]);
                weights_f16.push(F16::from_bits(bits));
            }
            orgs.push(V3Organism {
                id,
                lineage,
                generation,
                birth_tick,
                cooldown_until,
                phase,
                position,
                velocity,
                heading,
                energy,
                recent_energy_delta,
                held_raw,
                held_valid,
                recurrent_state,
                genome: V3Genome {
                    shape: world.shape,
                    weights_f16,
                    affinity,
                    epigenetic_kick_dir,
                },
            });
        }
        if cursor != body.len() {
            return Err(bad("trailing unread bytes in v3 checkpoint"));
        }
        world.organisms = orgs;
        Ok(world)
    }
}
