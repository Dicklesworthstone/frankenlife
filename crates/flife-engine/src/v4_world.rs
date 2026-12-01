//! Reference CPU engine for `field-ecology-v4` (`V4-04`, `INV-01`..`INV-15`).
//!
//! Authoritative, deterministic, cancel-safe (`C.8`) tick state machine serving
//! as the scalar reference oracle for Apple Silicon Metal (`V4-06`) and NVIDIA
//! RTX 4090 CUDA (`V4-07`) backends:
//! 1. Phase 1: 1x organism & selective tight-junction density, 2x self-subtracted
//!    C1 TSC subgrid pure-field (`INV-08`) OR spatial-hash hard-core sterics;
//!    selective tight-junction conserved diffusion & decay, 8 morphogens, and
//!    short-range protease `L`; Beer-Lambert shaded ambient sunlight; 2D viscous
//!    fluid + flux-conservative upwind advection; far-field energy cache.
//! 2. Phase 2: 128-input SO(2)-equivariant Geometric Spatial Retina (Option A
//!    `geometric` vs Option B `pinhole`), independent 2-hidden-layer F16 brain
//!    (`128 -> H1 -> H2 -> 48` + `E_reg[8x8]`), bounded GRU epigenetic state `h'`,
//!    and clonal expressed 8D chemistry `a_eff(h')` (Option A vs Option B).
//! 3. Phase 3: Two-pass demand/grant uptake from immutable `obs_field` (`INV-04`),
//!    modulated by neural uptake valve.
//! 4. Phase 4: Ordered single-spend per-organism settlement (`INV-05`):
//!    - Expressed 8D chemistry + symplectic byproduct recycling,
//!    - Chemical toxicity + short-range protease damage vs immunity armor,
//!      releasing `lytic_release_fraction` of victim energy directly into conserved
//!      field `e` (`Transfer::LyticRelease`, exact `INV-03`),
//!    - Basal * senescence * quadratic immunity armor maintenance, sensor,
//!      controller, and active epigenetic remodeling (`Flow::Remodeling`),
//!    - Exact exponential overdamped Stokesian mechanics + focal-adhesion anchoring
//!      `gamma_eff = gamma_base * (1 + anchor_gain * anchor^2)` + steric acceleration
//!      + Newton's 3rd-law fluid recoil + barrier reflection,
//!    - Bidirectional paid morphogen secretion AND two-pass enzymatic clearing
//!      (`Flow::Signaling`) + protease nozzle secretion,
//!    - Conserved & neural-directed lytic emission at post-motion position (`C.4`),
//!    - Atomic oriented budding + asymmetric epigenetic division + clonal fidelity (`C.5`),
//!    - Tiny-energy clearing & expressed-chemistry corpse recycling.
//! 5. Phase 5: Two-pass enzymatic morphogen clearing, fluid recoil fold, strict
//!    `INV-01`/`INV-02`/`INV-03` ledger closure, and atomic publication (`C.8`).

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
    FIELD_ECOLOGY_V4, FIELD_ECOLOGY_V4_CHEMISTRY_ONLY, FIELD_ECOLOGY_V4_FIXED_CONTROLLER,
    FIELD_ECOLOGY_V4_FRESH_OFFSPRING,
};
use flife_core::numerics::{exp_neg, expm1_neg};
use flife_core::rng::{Address, Lane, LaneKind, SemanticRng, Stream, half_open_unit};
use flife_core::v4::{V4Config, WORLD_V4_CHUNK_VERSION};
use flife_core::{CoreError, ValidatedConfig};
use flife_field::footprint::BufferLimits;
use flife_field::invariants::{ConeTolerance, FieldSummary};
use flife_field::v4::{
    V4_BARRIER_PLANE, V4_FLUID_UX_PLANE, V4_FLUID_UY_PLANE, V4_MOMENT_COUNT, V4_MORPHOGEN_COUNT,
    V4_PLANES, V4FieldPair, V4FieldState, V4FluidScratch, V4GrantPacket,
    V4MorphogenClearingBuffer, V4TransportReport, advect_v4_scalars_upwind,
    apply_v4_ambient_sunlight, build_v4_environment_barriers, cell_of_v4_position,
    rebuild_v4_wall_proximity, recompute_v4_derived_pressure_and_vorticity,
    resolve_and_debit_v4_uptake, snap_to_v4_fluid_position, step_v4_position_with_barriers,
    step_v4_viscous_fluid, transport_v4_diffusion_and_decay, update_v4_sterics_and_densities,
};
use flife_genome::v4_mutation::{V4Genome, founder_v4_genome, mutate_v4_genome};
use flife_neural::v3_abi::symplectic_partner_8;
use flife_neural::v4_abi::{
    V4_OUTPUT_LEN, V4_REC_LEN, V4ActionDecoding, V4BrainShape, V4OrganismSenseInput,
    V4SensorScales, active_motor_acceleration_v4, compute_v4_expressed_affinity, decode_v4_actions,
    evaluate_v4_brain_f16, observe_v4, update_v4_recurrent_state,
};

/// Magic prefix of a sealed binary `field-ecology-v4` Checkpoint v5 (`FLV4CKPT`).
pub const V4_CHECKPOINT_MAGIC: [u8; 8] = *b"FLV4CKPT";

/// Which `field-ecology-v4*` scientific model or Gate G9 control variant a world runs.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum V4ModelVariant {
    /// Full closed-loop `field-ecology-v4`.
    Full,
    /// `field-ecology-v4-chemistry-only`: zero raw controller outputs (H2 control).
    ChemistryOnly,
    /// `field-ecology-v4-fresh-offspring`: founder-drawn newborn genomes (inheritance control).
    FreshOffspring,
    /// `field-ecology-v4-fixed-controller`: frozen controller weights across births.
    FixedController,
}

impl V4ModelVariant {
    /// Resolve the variant from a validated model name.
    ///
    /// # Errors
    /// [`CoreError::UnknownAlgorithm`] if `model` is not a `field-ecology-v4*` model.
    pub fn from_model_name(model: &str) -> Result<Self, CoreError> {
        match model {
            FIELD_ECOLOGY_V4 => Ok(Self::Full),
            FIELD_ECOLOGY_V4_CHEMISTRY_ONLY => Ok(Self::ChemistryOnly),
            FIELD_ECOLOGY_V4_FRESH_OFFSPRING => Ok(Self::FreshOffspring),
            FIELD_ECOLOGY_V4_FIXED_CONTROLLER => Ok(Self::FixedController),
            other => Err(CoreError::UnknownAlgorithm {
                role: "model",
                name: other.to_owned(),
            }),
        }
    }
}

/// One live organism in a [`V4World`].
#[derive(Debug, Clone, PartialEq)]
pub struct V4Organism {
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
    /// Wrapped world position `[x, y]` (strictly in a fluid cell `B == 0`).
    pub position: [f64; 2],
    /// World velocity `[vx, vy]`.
    pub velocity: [f64; 2],
    /// Continuous body heading `theta in [0, 2*pi)`.
    pub heading: f64,
    /// Internal spendable ecological energy (`E > 0`, `INV-01`).
    pub energy: f64,
    /// Recent energy change rate `(E_now - E_prev) / dt`.
    pub recent_energy_delta: f64,
    /// Held linear raw controller outputs (`48` F32 values).
    pub held_raw: [f32; V4_OUTPUT_LEN],
    /// Whether `held_raw` is valid (`false` for newborns so they force-evaluate on first tick, `C.13`).
    pub held_valid: bool,
    /// Current 8D bounded recurrent epigenetic state `h in [-1, 1]^8`.
    pub recurrent_state: [f32; V4_REC_LEN],
    /// Current expressed 8D unit chemical affinity `a_eff` on `S^7`.
    pub expressed_affinity: [f64; V4_MOMENT_COUNT],
    /// Previous tick's focal-adhesion anchoring activation `[0, 1]`.
    pub prev_anchor: f32,
    /// Previous tick's metabolic immunity armor activation `[0, 1]`.
    pub prev_immunity: f32,
    /// Previous tick's tight-junction expression `[0, 1]`.
    pub prev_tj: f32,
    /// Independent heritable genome (`INV-13`).
    pub genome: V4Genome,
}

/// Per-tick scientific and ecological report produced by [`V4World::step`].
#[derive(Debug, Clone, PartialEq)]
pub struct V4TickReport {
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
    pub transport: V4TransportReport,
    /// Maximum fluid speed after update.
    pub fluid_max_speed: f64,
    /// RMS fluid vorticity.
    pub fluid_rms_vorticity: f64,
    /// Number of upwind advection substeps executed.
    pub fluid_advection_substeps: u32,
    /// Committed field `INV-01`/`INV-02` summary.
    pub field: FieldSummary,
    /// Distinct surviving founding lineages.
    pub distinct_lineages: u32,
    /// Mean internal organism energy (`0.0` if extinct).
    pub mean_energy: f64,
    /// Total morphogen mass across all 8 channels.
    pub total_morphogen_mass: f64,
    /// Total extracellular protease enzyme mass (`Plane 17`).
    pub total_protease_mass: f64,
    /// Mean variance of recurrent epigenetic state `h` across live organisms.
    pub epigenetic_variance: f64,
    /// Mean Euclidean divergence `||a_eff - a_base||_2` across live organisms (clonal differentiation!).
    pub epigenetic_chemistry_divergence: f64,
    /// Total conserved energy released via extracellular lytic digestion this tick (`Transfer::LyticRelease`).
    pub lytic_released_energy: f64,
    /// Total energy dissipated on active epigenetic remodeling this tick (`Flow::Remodeling`).
    pub remodeling_dissipated: f64,
    /// Mean focal-adhesion anchor activation `[0, 1]`.
    pub mean_anchor: f64,
    /// Mean immunity armor expression `[0, 1]`.
    pub mean_immunity: f64,
    /// Mean tight-junction expression `[0, 1]`.
    pub mean_tight_junction: f64,
    /// Ambient sunlight energy injected this tick.
    pub ambient_injected: f64,
}

/// Complete, authoritative, cancel-safe `field-ecology-v4` simulation world.
#[derive(Debug, Clone)]
pub struct V4World {
    config: ValidatedConfig,
    variant: V4ModelVariant,
    v4: V4Config,
    shape: V4BrainShape,
    scales: V4SensorScales,
    decoding: V4ActionDecoding,
    step_dt: TimeStep,
    tick: Tick,
    field_pair: V4FieldPair,
    obs_field: V4FieldState,
    fluid_scratch: V4FluidScratch,
    clearing_buf: V4MorphogenClearingBuffer,
    organisms: Vec<V4Organism>,
    next_organism_id: IdSequence<OrganismId>,
    next_lineage_id: IdSequence<LineageId>,
    ledger: EnergyLedger,
    cone_tolerance: ConeTolerance,
    residual_budget: ResidualBudget,
    // Reusable per-tick scratch buffers
    demand_scratch: Vec<f64>,
    grants_scratch: Vec<V4GrantPacket>,
    positions_scratch: Vec<[f64; 2]>,
    tj_scratch: Vec<f64>,
    requests_scratch: Vec<f64>,
    hardcore_accel_scratch: Vec<[f64; 2]>,
}

impl V4World {
    /// Initialize a deterministic `field-ecology-v4` world from `config`.
    ///
    /// # Errors
    /// [`CoreError`] on invalid model/config, memory limit exhaustion, or barrier failure.
    pub fn new(config: ValidatedConfig) -> Result<Self, CoreError> {
        let variant = V4ModelVariant::from_model_name(&config.config().model)?;
        let v4 = config
            .config()
            .v4
            .clone()
            .ok_or_else(|| {
                CoreError::InvalidConfig(vec![flife_core::ConfigIssue {
                    path: "v4".to_owned(),
                    problem: "missing [v4] configuration on field-ecology-v4 model".to_owned(),
                }])
            })?;

        let shape = V4BrainShape::from_config(&config)?;
        let grid = V4FieldState::grid_from_v4_config(&config)?;
        let limits = BufferLimits::new(config.config().execution.maximum_total_bytes);
        let mut field_pair = V4FieldPair::zeroed(grid, &limits)?;
        let mut obs_field = V4FieldState::zeroed(grid, &limits)?;

        let world_seed = config.config().seed;
        build_v4_environment_barriers(field_pair.current_mut(), &v4.environment, world_seed)?;
        obs_field.copy_static_environment_from(field_pair.current());

        let initial_field_energy = field_pair
            .current_mut()
            .seed_uniform_energy(config.config().field_initialization.energy_per_cell)?;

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
            let pos = snap_to_v4_fluid_position(field_pair.current(), raw_pos)?;
            let heading = half_open_unit(d_block[0]) * TAU;
            let genome = founder_v4_genome(world_seed, id, shape)?;
            let phase = stable_phase(id, eval_interval)?;
            let expressed_affinity = genome.affinity_base; // h == 0 at founding
            initial_org_energy.add(pop_cfg.initial_energy);

            organisms.push(V4Organism {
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
                held_raw: [0.0; V4_OUTPUT_LEN],
                held_valid: false,
                recurrent_state: [0.0; V4_REC_LEN],
                expressed_affinity,
                prev_anchor: 0.0,
                prev_immunity: 0.0,
                prev_tj: 0.5,
                genome,
            });
        }

        let opening = Holdings::new(initial_field_energy, initial_org_energy.value())?;
        let residual_budget = ResidualBudget::new(1e-4, 2e-5, 2e-4)?;
        let ledger = EnergyLedger::new(opening, residual_budget);
        let cone_tolerance = ConeTolerance::new(1e-5, 1e-4)?;
        let step_dt = config.report().timestep;
        let scales = V4SensorScales::from_config(&config);
        let decoding = V4ActionDecoding::from_config(&config);
        let cells = field_pair.current().cell_count();

        Ok(Self {
            config,
            variant,
            v4,
            shape,
            scales,
            decoding,
            step_dt,
            tick: Tick::ZERO,
            field_pair,
            obs_field,
            fluid_scratch: V4FluidScratch::new(cells),
            clearing_buf: V4MorphogenClearingBuffer::new(cells),
            organisms,
            next_organism_id,
            next_lineage_id,
            ledger,
            cone_tolerance,
            residual_budget,
            demand_scratch: Vec::new(),
            grants_scratch: Vec::new(),
            positions_scratch: Vec::new(),
            tj_scratch: Vec::new(),
            requests_scratch: Vec::new(),
            hardcore_accel_scratch: Vec::new(),
        })
    }

    /// Validated configuration of this world.
    #[must_use]
    pub const fn config(&self) -> &ValidatedConfig {
        &self.config
    }

    /// Active `[v4]` configuration.
    #[must_use]
    pub const fn v4_config(&self) -> &V4Config {
        &self.v4
    }

    /// Active model/control variant.
    #[must_use]
    pub const fn variant(&self) -> V4ModelVariant {
        self.variant
    }

    /// Active 2-layer brain shape (`128 -> H1 -> H2 -> 48` + `E_reg[8x8]`).
    #[must_use]
    pub const fn brain_shape(&self) -> V4BrainShape {
        self.shape
    }

    /// Current committed tick index.
    #[must_use]
    pub const fn tick(&self) -> Tick {
        self.tick
    }

    /// Committed 24-plane field state (`INV-10`).
    #[must_use]
    pub const fn field(&self) -> &V4FieldState {
        self.field_pair.current()
    }

    /// Committed live organisms in deterministic identity order.
    #[must_use]
    pub fn organisms(&self) -> &[V4Organism] {
        &self.organisms
    }

    /// Next monotonic organism ID to assign (`INV-07`).
    #[must_use]
    pub const fn next_organism_id_value(&self) -> u64 {
        match self.next_organism_id.next_raw() {
            Some(v) => v,
            None => u64::MAX,
        }
    }

    /// Committed energy ledger.
    #[must_use]
    pub const fn ledger(&self) -> &EnergyLedger {
        &self.ledger
    }

    /// Replace committed state from an external GPU backend snapshot (Metal or CUDA)
    /// so canonical SHA-256 digests and Checkpoint v5 files can be written cleanly.
    ///
    /// # Errors
    /// [`CoreError`] if field length does not match `24 * cells`.
    pub fn restore_from_backend_snapshot(
        &mut self,
        tick: u64,
        next_organism_id: u64,
        field_planes: &[f32],
        organisms: Vec<V4Organism>,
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
        rebuild_v4_wall_proximity(self.field_pair.current_mut());
        let _ = recompute_v4_derived_pressure_and_vorticity(
            self.field_pair.current_mut(),
            &self.v4.sterics,
        )?;
        self.obs_field
            .copy_static_environment_from(self.field_pair.current());
        self.organisms = organisms;

        let field_e = self.field_pair.current().conserved_energy_total();
        let mut org_e = CompensatedSum::ZERO;
        for org in &self.organisms {
            org_e.add(org.energy);
        }
        let holdings = Holdings::new(field_e, org_e.value())?;
        self.ledger = EnergyLedger::new(holdings, self.residual_budget);
        Ok(())
    }

    /// Advance the world by one ordered scientific tick (`C.8` cancel-safe).
    ///
    /// # Errors
    /// [`CoreError`] on any invariant violation (`INV-01`..`INV-05`) or overflow.
    #[expect(
        clippy::too_many_lines,
        reason = "the ordered v4 tick state machine reads clearest as one auditable sequential pipeline"
    )]
    pub fn step(&mut self) -> Result<V4TickReport, CoreError> {
        let cfg = self.config.config();
        let chem = &cfg.chemistry;
        let costs = &cfg.costs;
        let repro = &cfg.reproduction;
        let dt = self.step_dt.seconds_per_tick();
        let next_tick = self.tick.next()?;
        let world_seed = cfg.seed;

        let opening_field_e = self.field_pair.current().conserved_energy_total();
        let mut opening_org_e = CompensatedSum::ZERO;
        for org in &self.organisms {
            opening_org_e.add(org.energy);
        }
        let opening = Holdings::new(opening_field_e, opening_org_e.value())?;
        let mut tick_ledger = TickLedger::open(self.tick, opening, self.residual_budget);

        // -----------------------------------------------------------------
        // Phase 1: Sterics (2x TSC subgrid or hard-core hash), selective TJ
        //          diffusion/decay + protease, sunlight, fluid & advection
        // -----------------------------------------------------------------
        self.obs_field
            .copy_static_environment_from(self.field_pair.current());
        self.positions_scratch.clear();
        self.positions_scratch.reserve(self.organisms.len());
        self.tj_scratch.clear();
        self.tj_scratch.reserve(self.organisms.len());
        for org in &self.organisms {
            self.positions_scratch.push(org.position);
            self.tj_scratch.push(f64::from(org.prev_tj));
        }
        update_v4_sterics_and_densities(
            &mut self.obs_field,
            &self.positions_scratch,
            &self.tj_scratch,
            &self.v4.sterics,
        );

        let hard_core_mode = self.v4.sterics.mode == "hard-core";
        let subgrid_mode = self.v4.sterics.mode == "subgrid-field";
        if hard_core_mode {
            compute_hard_core_excluded_volume(
                self.obs_field.grid().world_width(),
                self.obs_field.grid().world_height(),
                &self.positions_scratch,
                self.v4.sterics.body_radius,
                self.v4.sterics.hard_core_stiffness,
                &mut self.hardcore_accel_scratch,
            );
        } else {
            self.hardcore_accel_scratch.clear();
        }

        let morph_params = self.v4.morphogen_channel_params();
        let transport_report = transport_v4_diffusion_and_decay(
            self.field_pair.current(),
            &mut self.obs_field,
            cfg.world.diffusion,
            cfg.world.decay_per_second,
            self.v4.sterics.tight_junction_kappa,
            self.v4.morphogens.enabled,
            &morph_params,
            self.v4.trophics.protease_enabled,
            self.v4.trophics.protease_diffusion,
            self.v4.trophics.protease_decay_per_second,
            self.step_dt,
        )?;
        if transport_report.conserved_decay_loss > 0.0 {
            tick_ledger.record(Flow::Decay, transport_report.conserved_decay_loss)?;
        }

        let ambient_injected = apply_v4_ambient_sunlight(
            &mut self.obs_field,
            &self.v4.ambient,
            self.tick,
            self.step_dt,
        );
        if ambient_injected > 0.0 {
            tick_ledger.record(Flow::SourcePower, ambient_injected)?;
        }

        let (fluid_max_speed, fluid_rms_vorticity) = step_v4_viscous_fluid(
            &mut self.obs_field,
            &self.v4.fluid,
            self.step_dt,
            &mut self.fluid_scratch,
        )?;
        let fluid_advection_substeps = advect_v4_scalars_upwind(
            &mut self.obs_field,
            &self.v4.fluid,
            self.v4.trophics.protease_enabled,
            self.step_dt,
            &mut self.fluid_scratch,
        );
        self.obs_field.rebuild_energy_far();

        let (_cur_ref, next_field) = self.field_pair.split_mut();
        next_field.as_mut_slice().copy_from_slice(self.obs_field.as_slice());
        next_field.copy_static_environment_from(&self.obs_field);
        next_field.pressure_mut().copy_from_slice(self.obs_field.pressure());
        next_field.vorticity_mut().copy_from_slice(self.obs_field.vorticity());

        // -----------------------------------------------------------------
        // Phase 2: 128-input SO(2) geometric retina & 2-layer F16 brain
        // -----------------------------------------------------------------
        let n_orgs = self.organisms.len();
        let eval_interval = cfg.controller.evaluation_interval_ticks;
        let inv_area = 1.0 / self.obs_field.grid().cell_area();
        let subgrid_cfg = subgrid_mode.then_some(&self.v4.sterics);
        let mut observations = Vec::with_capacity(n_orgs);
        let mut decoded_actions = Vec::with_capacity(n_orgs);
        let mut evaluated_flags = Vec::with_capacity(n_orgs);
        let mut next_held_raws = Vec::with_capacity(n_orgs);
        let mut next_rec_states = Vec::with_capacity(n_orgs);
        let mut next_affinities = Vec::with_capacity(n_orgs);
        self.requests_scratch.clear();
        self.requests_scratch.reserve(n_orgs);

        for org in &self.organisms {
            let age_s = age_seconds(org.birth_tick, self.tick, self.step_dt)?;
            let sense_in = V4OrganismSenseInput {
                position: org.position,
                velocity: org.velocity,
                heading: org.heading,
                energy: org.energy,
                age_seconds: age_s,
                energy_change_rate: org.recent_energy_delta,
                expressed_affinity: org.expressed_affinity,
                recurrent_state: if self.v4.epigenetics.recurrent_enabled {
                    org.recurrent_state
                } else {
                    [0.0_f32; V4_REC_LEN]
                },
                prev_anchor: org.prev_anchor,
                prev_immunity: org.prev_immunity,
            };
            let obs = observe_v4(&self.obs_field, &self.scales, &sense_in, subgrid_cfg);

            let due = !org.held_valid
                || ((next_tick.get() % u64::from(eval_interval)) as u32 == org.phase);
            let raw = if due {
                match self.variant {
                    V4ModelVariant::ChemistryOnly => [0.0_f32; V4_OUTPUT_LEN],
                    _ => evaluate_v4_brain_f16(self.shape, &org.genome.weights_f16, &obs.inputs)?,
                }
            } else {
                org.held_raw
            };
            let actions = decode_v4_actions(&raw, &self.decoding)?;
            let rec_next = if due && self.v4.epigenetics.recurrent_enabled {
                update_v4_recurrent_state(&org.recurrent_state, &actions.h_target, actions.h_gate)
            } else if self.v4.epigenetics.recurrent_enabled {
                org.recurrent_state
            } else {
                [0.0_f32; V4_REC_LEN]
            };
            let aff_next = compute_v4_expressed_affinity(
                &org.genome.affinity_base,
                self.shape,
                &org.genome.weights_f16,
                &rec_next,
                self.v4.epigenetics.metabolic_differentiation,
                self.v4.epigenetics.modulation_strength,
            );

            let local_e = self.obs_field.sample_plane_value(0, org.position);
            let local_r = (local_e * inv_area).max(0.0);
            let sat = local_r / (local_r + chem.uptake_half_saturation_density);
            let req = chem.uptake_capacity_per_second * dt * actions.uptake_valve * sat;

            observations.push(obs);
            decoded_actions.push(actions);
            evaluated_flags.push(due);
            next_held_raws.push(raw);
            next_rec_states.push(rec_next);
            next_affinities.push(aff_next);
            self.requests_scratch.push(req);
        }

        // -----------------------------------------------------------------
        // Phase 3: Two-pass demand/grant uptake from immutable obs_field (INV-04)
        // -----------------------------------------------------------------
        let _total_debited = resolve_and_debit_v4_uptake(
            &self.obs_field,
            next_field,
            &self.positions_scratch,
            &self.requests_scratch,
            &mut self.demand_scratch,
            &mut self.grants_scratch,
        );

        // -----------------------------------------------------------------
        // Phase 4: Ordered single-spend per-organism settlement (INV-05)
        // -----------------------------------------------------------------
        self.fluid_scratch.clear_impulses();
        self.clearing_buf.clear_for(next_field.cell_count());
        let mut next_organisms = Vec::with_capacity(n_orgs + 64);
        let mut staged_births: Vec<V4Organism> = Vec::new();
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
        let mut lytic_released_energy = 0.0_f64;
        let mut remodeling_dissipated = 0.0_f64;

        let overdamped = self.v4.mechanics.mode == "overdamped";
        let base_drag = if overdamped {
            self.v4.mechanics.overdamped_drag_per_second
        } else {
            chem.drag_per_second
        };
        let bidirectional_morphs = self.v4.morphogens.sculpt_mode == "bidirectional";

        for (i, org) in self.organisms.iter().enumerate() {
            let obs = &observations[i];
            let act = &decoded_actions[i];
            let grant = &self.grants_scratch[i];
            let mut budget = EnergyBudget::new(org.energy)?;
            let a_cur = org.expressed_affinity;

            // 4a. Expressed 8D chemistry + symplectic byproduct + extracellular lytic digestion
            let mut chem_tox_req = 0.0_f64;
            if grant.energy > 0.0 {
                let u = grant.energy;
                let inv_u = 1.0 / u;
                let mut z_norm_sq = 0.0_f64;
                let mut align = 0.0_f64;
                for k in 0..V4_MOMENT_COUNT {
                    let zk = (grant.moments[k] * inv_u).clamp(-1.0, 1.0);
                    z_norm_sq += zk * zk;
                    align += a_cur[k] * zk;
                }
                let z_norm = z_norm_sq.sqrt().clamp(0.0, 1.0);
                let cos_a = if z_norm > 1e-12 {
                    (align / z_norm).clamp(-1.0, 1.0)
                } else {
                    0.0
                };
                let (eff_neut_cur, polarized_eff) = if self.v4.trophics.strict_trophics {
                    let pos = cos_a.max(0.0);
                    (0.35 * eff_max, eff_max * pos * pos)
                } else {
                    (eff_neutral, eff_min + (eff_max - eff_min) * (0.5 * (1.0 + cos_a)))
                };
                let eff = ((1.0 - z_norm) * eff_neut_cur + z_norm * polarized_eff).clamp(0.0, 1.0);
                let gain = (u * eff).min(u);
                let unconverted = (u - gain).max(0.0);

                let waste_credited = if self.v4.trophics.symplectic_waste_fraction > 0.0
                    && unconverted > 0.0
                {
                    let waste_want = unconverted * self.v4.trophics.symplectic_waste_fraction;
                    let waste_dir = symplectic_partner_8(&a_cur);
                    next_field.deposit_conserved_cic(org.position, waste_want, &waste_dir)
                } else {
                    0.0
                };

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

                let tox_mismatch = (-align).max(0.0);
                if chem.toxicity_sensitivity > 0.0 && tox_mismatch > 0.0 {
                    let armor = 1.0 - 0.40 * act.immunity;
                    chem_tox_req = chem.toxicity_sensitivity * u * tox_mismatch * armor;
                }
            }

            // Short-range extracellular protease enzyme damage (attenuated by paid immunity armor)
            let prot_dmg_req = if self.v4.trophics.protease_enabled
                && self.v4.trophics.protease_damage_rate > 0.0
                && obs.local_protease > 0.0
            {
                let armor = 1.0 - 0.90 * act.immunity;
                self.v4.trophics.protease_damage_rate * obs.local_protease * armor * dt
            } else {
                0.0
            };

            let total_lytic_req = chem_tox_req + prot_dmg_req;
            if total_lytic_req > 0.0 && !budget.is_exhausted() {
                let dmg_pay = budget.pay(total_lytic_req)?;
                let paid = dmg_pay.paid;
                if paid > 0.0 {
                    if self.v4.trophics.lytic_release_fraction > 0.0 {
                        let release_want = paid * self.v4.trophics.lytic_release_fraction;
                        let purity = self.v4.trophics.lytic_release_purity.clamp(0.0, 1.0);
                        let mut release_dir = [0.0_f64; V4_MOMENT_COUNT];
                        for k in 0..V4_MOMENT_COUNT {
                            release_dir[k] = a_cur[k] * purity;
                        }
                        let credited =
                            next_field.deposit_conserved_cic(org.position, release_want, &release_dir);
                        tick_ledger.transfer(Transfer::LyticRelease, paid, credited)?;
                        lytic_released_energy += credited;
                    } else {
                        tick_ledger.record(Flow::Toxicity, paid)?;
                    }
                }
            }

            // 4b. Maintenance (basal * senescence * quadratic immunity armor, sensor, controller, remodeling)
            if !budget.is_exhausted() {
                let age_s = age_seconds(org.birth_tick, self.tick, self.step_dt)?;
                let sen_mult = if self.v4.trophics.senescence_scale_seconds > 0.0 {
                    let ratio = age_s / self.v4.trophics.senescence_scale_seconds;
                    (1.0 + ratio * ratio).min(self.v4.trophics.senescence_max_multiplier)
                } else {
                    1.0
                };
                let imm_mult =
                    1.0 + self.v4.trophics.immunity_maintenance_cost * act.immunity * act.immunity;
                let p_basal = budget.pay(base_maint * sen_mult * imm_mult)?;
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

            // Epigenetic metabolic remodeling cost (Flow::Remodeling)
            let mut committed_aff = a_cur;
            if !budget.is_exhausted() {
                let target_aff = next_affinities[i];
                let da_sq: f64 = a_cur
                    .iter()
                    .zip(target_aff.iter())
                    .map(|(a, b)| (b - a) * (b - a))
                    .sum();
                if self.v4.epigenetics.metabolic_differentiation
                    && self.v4.epigenetics.remodeling_cost > 0.0
                    && da_sq > 1e-12
                {
                    let rem_req = self.v4.epigenetics.remodeling_cost * da_sq;
                    let pay = budget.pay(rem_req)?;
                    if pay.paid > 0.0 {
                        tick_ledger.record(Flow::Remodeling, pay.paid)?;
                        remodeling_dissipated += pay.paid;
                    }
                    if pay.paid >= rem_req * 0.999_999 {
                        committed_aff = target_aff;
                    } else if rem_req > 0.0 {
                        let frac = (pay.paid / rem_req).clamp(0.0, 1.0);
                        let mut blended = [0.0_f64; V4_MOMENT_COUNT];
                        let mut n2 = 0.0_f64;
                        for k in 0..V4_MOMENT_COUNT {
                            blended[k] = a_cur[k] + frac * (target_aff[k] - a_cur[k]);
                            n2 += blended[k] * blended[k];
                        }
                        let norm = n2.sqrt();
                        if norm > 1e-12 {
                            for c in &mut blended {
                                *c /= norm;
                            }
                            committed_aff = blended;
                        }
                    }
                } else {
                    committed_aff = target_aff;
                }
            }

            // 4c. Overdamped Stokesian mechanics + focal-adhesion anchoring + sterics + fluid
            let mut new_pos = org.position;
            let mut new_vel = org.velocity;
            let mut new_heading = org.heading;
            if !budget.is_exhausted() {
                let a_active = active_motor_acceleration_v4(
                    org.heading,
                    obs,
                    act,
                    &self.v4,
                    chem.maximum_acceleration,
                );
                let a_steric = match self.v4.sterics.mode.as_str() {
                    "subgrid-field" | "coarse-field" => [
                        -self.v4.sterics.force_gain * obs.grad_pressure[0],
                        -self.v4.sterics.force_gain * obs.grad_pressure[1],
                    ],
                    "hard-core" => self
                        .hardcore_accel_scratch
                        .get(i)
                        .copied()
                        .unwrap_or([0.0, 0.0]),
                    _ => [0.0, 0.0],
                };
                let a_gravity = if self.v4.environment.enabled {
                    [self.v4.environment.gravity_x, self.v4.environment.gravity_y]
                } else {
                    [0.0, 0.0]
                };
                let u_fluid = if self.v4.fluid.enabled {
                    obs.fluid_velocity
                } else {
                    [0.0, 0.0]
                };

                // Exact exponential Stokesian drag with controller focal-adhesion anchoring
                let gamma_eff = if overdamped {
                    base_drag * (1.0 + self.v4.mechanics.anchor_drag_gain * act.anchor * act.anchor)
                } else {
                    base_drag
                };
                let drag_decay = if gamma_eff > 0.0 {
                    exp_neg(gamma_eff * dt).unwrap_or(0.0)
                } else {
                    1.0
                };
                let force_coeff = if gamma_eff > 1e-12 {
                    expm1_neg(gamma_eff * dt).unwrap_or(1.0) / gamma_eff
                } else {
                    dt
                };

                let v_rel_0 = [org.velocity[0] - u_fluid[0], org.velocity[1] - u_fluid[1]];
                let mut v_rel = [
                    drag_decay * v_rel_0[0]
                        + force_coeff * (a_active[0] + a_steric[0] + a_gravity[0]),
                    drag_decay * v_rel_0[1]
                        + force_coeff * (a_active[1] + a_steric[1] + a_gravity[1]),
                ];
                let mut v_prop = [u_fluid[0] + v_rel[0], u_fluid[1] + v_rel[1]];
                let speed = v_prop[0].hypot(v_prop[1]);
                if speed > chem.maximum_speed && speed > 0.0 {
                    let s = chem.maximum_speed / speed;
                    v_prop[0] *= s;
                    v_prop[1] *= s;
                    v_rel = [v_prop[0] - u_fluid[0], v_prop[1] - u_fluid[1]];
                }

                // Affordable motion cost on relative kinetic effort (scales whole v_rel if unaffordable)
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

                // Newton's 3rd-law reaction impulse deposited CIC into fluid
                if self.v4.fluid.enabled && self.v4.fluid.reaction_coupling > 0.0 {
                    let rc = -self.v4.fluid.reaction_coupling * thrust_afford_scale * dt;
                    self.fluid_scratch.deposit_reaction_impulse(
                        &self.obs_field,
                        org.position,
                        [rc * a_active[0], rc * a_active[1]],
                    );
                }

                let dtheta = dt
                    * (act.turn_rate_norm * self.v4.control.turn_rate_limit
                        + if self.v4.fluid.enabled {
                            self.v4.fluid.vorticity_turn_coupling * 0.5 * obs.fluid_vorticity
                        } else {
                            0.0
                        });
                new_heading = (org.heading + dtheta).rem_euclid(TAU);

                let (stepped_pos, stepped_vel) = step_v4_position_with_barriers(
                    &self.obs_field,
                    org.position,
                    v_prop,
                    dt,
                    self.v4.environment.wall_restitution,
                )?;
                new_pos = stepped_pos;
                new_vel = stepped_vel;
            }

            // 4d. Bidirectional paid morphogen secretion & order-independent enzymatic clearing
            if !budget.is_exhausted() && self.v4.morphogens.enabled {
                let m_cfg = &self.v4.morphogens;
                let max_mass_tick = m_cfg.max_secretion_rate_per_second * dt;
                let max_clear_tick = m_cfg.max_clear_rate_per_second * dt;
                for (k, &cmd) in act.morphogen_cmd.iter().enumerate() {
                    if budget.is_exhausted() {
                        break;
                    }
                    if cmd > 0.02 && max_mass_tick > 0.0 {
                        let mass_req = cmd * max_mass_tick;
                        let cost_req = mass_req * m_cfg.secretion_cost_per_unit;
                        if cost_req > 0.0 {
                            let pay = budget.pay(cost_req)?;
                            if pay.paid > 0.0 {
                                tick_ledger.record(Flow::Signaling, pay.paid)?;
                                let mass_actual = mass_req * (pay.paid / cost_req);
                                next_field.deposit_morphogen_cic(k, new_pos, mass_actual);
                            }
                        } else {
                            next_field.deposit_morphogen_cic(k, new_pos, mass_req);
                        }
                    } else if cmd < -0.02 && bidirectional_morphs && max_clear_tick > 0.0 {
                        let effort_req = (-cmd) * max_clear_tick;
                        let cost_req = effort_req * m_cfg.clear_cost_per_unit;
                        if cost_req > 0.0 {
                            let pay = budget.pay(cost_req)?;
                            if pay.paid > 0.0 {
                                tick_ledger.record(Flow::Signaling, pay.paid)?;
                                let effort_actual = effort_req * (pay.paid / cost_req);
                                self.clearing_buf.accumulate_cic(
                                    &self.obs_field,
                                    k,
                                    new_pos,
                                    effort_actual,
                                );
                            }
                        } else {
                            self.clearing_buf
                                .accumulate_cic(&self.obs_field, k, new_pos, effort_req);
                        }
                    }
                }
            }

            // Short-range extracellular protease enzyme secretion at forward nozzle
            if !budget.is_exhausted()
                && self.v4.trophics.protease_enabled
                && act.lysis_gate > 0.5
                && self.v4.trophics.protease_max_rate_per_second > 0.0
            {
                let strength = (act.lysis_gate - 0.5) * 2.0;
                let mass_req = strength * self.v4.trophics.protease_max_rate_per_second * dt;
                let cost_req = mass_req * self.v4.trophics.protease_secretion_cost;
                let nozzle_raw = [
                    new_pos[0] + 1.2 * new_heading.cos(),
                    new_pos[1] + 1.2 * new_heading.sin(),
                ];
                let nozzle_pos = self
                    .obs_field
                    .grid()
                    .wrap_position(nozzle_raw)
                    .ok()
                    .filter(|&p| !self.obs_field.is_solid(cell_of_v4_position(&self.obs_field, p)))
                    .unwrap_or(new_pos);
                if cost_req > 0.0 {
                    let pay = budget.pay(cost_req)?;
                    if pay.paid > 0.0 {
                        tick_ledger.record(Flow::Signaling, pay.paid)?;
                        let mass_actual = mass_req * (pay.paid / cost_req);
                        next_field.deposit_protease_cic(nozzle_pos, mass_actual);
                    }
                } else {
                    next_field.deposit_protease_cic(nozzle_pos, mass_req);
                }
            }

            // 4e. Conserved emission + active lytic chemical emission at post-motion pos (C.4)
            if !budget.is_exhausted()
                && let Some(dir) = act.emission_direction
                && act.emission_spend_fraction > 0.0
            {
                let spend_req = budget.remaining() * act.emission_spend_fraction;
                let pay = budget.pay(spend_req)?;
                if pay.paid > 0.0 {
                    let deposit_want = pay.paid * cfg.emission.transfer_efficiency;
                    let credited = next_field.deposit_conserved_cic(new_pos, deposit_want, &dir);
                    tick_ledger.transfer(Transfer::Emission, pay.paid, credited)?;
                }
            }

            if !budget.is_exhausted()
                && self.v4.trophics.lysis_enabled
                && act.lysis_gate > 0.5
                && self.v4.trophics.lysis_rate_per_second > 0.0
            {
                let strength = (act.lysis_gate - 0.5) * 2.0;
                let frac = expm1_neg(self.v4.trophics.lysis_rate_per_second * strength * dt)
                    .unwrap_or(1.0);
                let spend_req = budget.remaining() * frac;
                let pay = budget.pay(spend_req)?;
                if pay.paid > 0.0 {
                    let nozzle_pos = || {
                        let jet_raw = [
                            new_pos[0] + 1.4 * new_heading.cos(),
                            new_pos[1] + 1.4 * new_heading.sin(),
                        ];
                        self.obs_field
                            .grid()
                            .wrap_position(jet_raw)
                            .ok()
                            .filter(|&p| {
                                !self.obs_field.is_solid(cell_of_v4_position(&self.obs_field, p))
                            })
                            .unwrap_or(new_pos)
                    };
                    let (lysis_pos, lysis_dir) = match self.v4.trophics.lysis_mode.as_str() {
                        "neural-directed" => (
                            nozzle_pos(),
                            act.lysis_direction
                                .unwrap_or_else(|| symplectic_partner_8(&committed_aff)),
                        ),
                        "forward-kin" => (nozzle_pos(), committed_aff),
                        _ => (new_pos, symplectic_partner_8(&committed_aff)),
                    };
                    let deposit_want = pay.paid * self.v4.trophics.lysis_efficiency;
                    let credited =
                        next_field.deposit_conserved_cic(lysis_pos, deposit_want, &lysis_dir);
                    tick_ledger.transfer(Transfer::Emission, pay.paid, credited)?;
                }
            }

            // 4f. Reproduction transaction (oriented budding + asymmetric epigenetic kick + clonal fidelity)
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
                                V4ModelVariant::FreshOffspring => {
                                    founder_v4_genome(world_seed, child_id, self.shape)?
                                }
                                V4ModelVariant::FixedController => mutate_v4_genome(
                                    world_seed,
                                    org.id,
                                    self.tick.get(),
                                    &org.genome,
                                    cfg.mutation.weight_probability,
                                    cfg.mutation.weight_standard_deviation,
                                    &self.v4.mutation,
                                    true,
                                )?
                                .0,
                                V4ModelVariant::Full | V4ModelVariant::ChemistryOnly => {
                                    mutate_v4_genome(
                                        world_seed,
                                        org.id,
                                        self.tick.get(),
                                        &org.genome,
                                        cfg.mutation.weight_probability,
                                        cfg.mutation.weight_standard_deviation,
                                        &self.v4.mutation,
                                        false,
                                    )?
                                    .0
                                }
                            };

                            let total_debit = costs.birth_energy + child_e;
                            let pay = budget.pay(total_debit)?;
                            let actual_child_e = child_e.min(pay.paid);
                            tick_ledger.transfer(
                                Transfer::ChildEndowment,
                                pay.paid,
                                actual_child_e,
                            )?;

                            let bud_angle = if self.v4.epigenetics.oriented_budding {
                                new_heading + act.budding_angle_offset
                            } else {
                                half_open_unit(b_words[1]) * TAU
                            };
                            let r_bud = self.v4.epigenetics.budding_offset_radius;
                            let raw_child_pos = [
                                new_pos[0] + r_bud * bud_angle.cos(),
                                new_pos[1] + r_bud * bud_angle.sin(),
                            ];
                            let child_pos = snap_to_v4_fluid_position(&self.obs_field, raw_child_pos)?;

                            let mut child_h = if self.v4.epigenetics.recurrent_enabled {
                                next_rec_states[i]
                            } else {
                                [0.0_f32; V4_REC_LEN]
                            };
                            let kick_amp = (act.asymmetric_epi_kick
                                * self.v4.epigenetics.asymmetric_division_kick)
                                as f32;
                            if self.v4.epigenetics.recurrent_enabled && kick_amp > 0.0 {
                                for (k, hk) in child_h.iter_mut().enumerate() {
                                    *hk = (*hk + kick_amp * org.genome.epigenetic_kick_dir[k])
                                        .clamp(-1.0, 1.0);
                                }
                            }
                            let child_aff = compute_v4_expressed_affinity(
                                &child_genome.affinity_base,
                                self.shape,
                                &child_genome.weights_f16,
                                &child_h,
                                self.v4.epigenetics.metabolic_differentiation,
                                self.v4.epigenetics.modulation_strength,
                            );
                            let child_phase = stable_phase(child_id, eval_interval)?;

                            staged_births.push(V4Organism {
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
                                held_raw: [0.0; V4_OUTPUT_LEN],
                                held_valid: false,
                                recurrent_state: child_h,
                                expressed_affinity: child_aff,
                                prev_anchor: act.anchor as f32,
                                prev_immunity: act.immunity as f32,
                                prev_tj: act.tight_junction as f32,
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

            // 4g. Tiny-energy clearing & death/corpse recycling (INV-01, C.12)
            let rem = budget.remaining();
            let alive = !budget.is_exhausted() && rem > cfg.world.tiny_energy_threshold;
            if alive {
                next_organisms.push(V4Organism {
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
                    expressed_affinity: committed_aff,
                    prev_anchor: act.anchor as f32,
                    prev_immunity: act.immunity as f32,
                    prev_tj: act.tight_junction as f32,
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
                        let credited =
                            next_field.deposit_conserved_cic(new_pos, rec_want, &committed_aff);
                        tick_ledger.transfer(Transfer::Recycling, rem, credited)?;
                    }
                }
            }
        }

        next_organisms.extend(staged_births);

        // 4h. Apply order-independent two-pass enzymatic morphogen clearing & fold fluid impulses
        if self.v4.morphogens.enabled && bidirectional_morphs {
            self.clearing_buf.apply_to_field(next_field);
        }
        if self.v4.fluid.enabled && self.v4.fluid.reaction_coupling > 0.0 {
            let cells = next_field.cell_count();
            let u_max = self.v4.fluid.max_speed as f32;
            let u_max_sq = u_max * u_max;
            let barrier_start = V4_BARRIER_PLANE * cells;
            let ux_start = V4_FLUID_UX_PLANE * cells;
            let uy_start = V4_FLUID_UY_PLANE * cells;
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
        // Phase 5: Field invariants, INV-03 ledger closure & atomic commit
        // -----------------------------------------------------------------
        next_field.contract_cone_strict();
        let field_summary = next_field.check_invariants(self.cone_tolerance)?;

        let mut closing_org_e = CompensatedSum::ZERO;
        let mut lineages = BTreeSet::new();
        let mut h_sum = [0.0_f64; V4_REC_LEN];
        let mut h_sq = [0.0_f64; V4_REC_LEN];
        let mut epi_div_sum = 0.0_f64;
        let mut anchor_sum = 0.0_f64;
        let mut imm_sum = 0.0_f64;
        let mut tj_sum = 0.0_f64;

        for org in &next_organisms {
            if !org.energy.is_finite() || org.energy <= 0.0 {
                return Err(CoreError::NumericalInvalid {
                    quantity: "v4 organism energy (INV-01)",
                    detail: format!("organism {} committed with energy {}", org.id.get(), org.energy),
                });
            }
            closing_org_e.add(org.energy);
            lineages.insert(org.lineage.get());
            for k in 0..V4_REC_LEN {
                let v = f64::from(org.recurrent_state[k]);
                h_sum[k] += v;
                h_sq[k] += v * v;
            }
            let diff_sq: f64 = org
                .expressed_affinity
                .iter()
                .zip(org.genome.affinity_base.iter())
                .map(|(a, b)| (a - b) * (a - b))
                .sum();
            epi_div_sum += diff_sq.sqrt();
            anchor_sum += f64::from(org.prev_anchor);
            imm_sum += f64::from(org.prev_immunity);
            tj_sum += f64::from(org.prev_tj);
        }

        let closing = Holdings::new(field_summary.energy_total, closing_org_e.value())?;
        let closure = tick_ledger.close(closing)?;
        let mut next_ledger = self.ledger.clone();
        next_ledger.commit(&closure)?;

        let mut total_morphogen_mass = 0.0_f64;
        for k in 0..V4_MORPHOGEN_COUNT {
            for &v in next_field.morphogen(k) {
                total_morphogen_mass += f64::from(v);
            }
        }
        let total_protease_mass: f64 = next_field.protease().iter().map(|&v| f64::from(v)).sum();

        let pop_len = next_organisms.len();
        let (mean_energy, epigenetic_variance, epigenetic_chemistry_divergence, mean_anchor, mean_immunity, mean_tight_junction) =
            if pop_len > 0 {
                let inv_n = 1.0 / (pop_len as f64);
                let mut var_sum = 0.0_f64;
                for k in 0..V4_REC_LEN {
                    let mu = h_sum[k] * inv_n;
                    var_sum += (h_sq[k] * inv_n - mu * mu).max(0.0);
                }
                (
                    closing_org_e.value() * inv_n,
                    var_sum / (V4_REC_LEN as f64),
                    epi_div_sum * inv_n,
                    anchor_sum * inv_n,
                    imm_sum * inv_n,
                    tj_sum * inv_n,
                )
            } else {
                (0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
            };

        self.field_pair.publish();
        self.organisms = next_organisms;
        self.next_organism_id = next_org_id_seq;
        self.ledger = next_ledger;
        self.tick = next_tick;

        Ok(V4TickReport {
            tick: self.tick,
            population: pop_len as u32,
            births: births_count,
            refused_births_capacity,
            deaths: deaths_count,
            closure,
            transport: transport_report,
            fluid_max_speed,
            fluid_rms_vorticity,
            fluid_advection_substeps,
            field: field_summary,
            distinct_lineages: lineages.len() as u32,
            mean_energy,
            total_morphogen_mass,
            total_protease_mass,
            epigenetic_variance,
            epigenetic_chemistry_divergence,
            lytic_released_energy,
            remodeling_dissipated,
            mean_anchor,
            mean_immunity,
            mean_tight_junction,
            ambient_injected,
        })
    }

    /// Deterministic SHA-256 digest of the complete committed `V4World` state.
    #[must_use]
    pub fn state_digest(&self) -> Sha256Digest {
        let mut h = Sha256Stream::new();
        h.update(b"flife.v4.state.v1");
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
            h.update(&org.prev_anchor.to_bits().to_le_bytes());
            h.update(&org.prev_immunity.to_bits().to_le_bytes());
            h.update(&org.prev_tj.to_bits().to_le_bytes());
            for &s in &org.recurrent_state {
                h.update(&s.to_bits().to_le_bytes());
            }
            for &a in &org.expressed_affinity {
                h.update(&a.to_bits().to_le_bytes());
            }
            for &a in &org.genome.affinity_base {
                h.update(&a.to_bits().to_le_bytes());
            }
            for &w in &org.genome.weights_f16 {
                h.update(&w.to_bits().to_le_bytes());
            }
        }
        h.finish()
    }

    /// Encode the complete committed `V4World` into a SHA-256-sealed binary
    /// Checkpoint v5 (`FLV4CKPT`, `WORLD_V4_CHUNK_VERSION = 5`).
    #[must_use]
    pub fn encode_checkpoint_v5(&self) -> Vec<u8> {
        let toml_bytes = self.config.canonical_toml().into_bytes();
        let field_slice = self.field().as_slice();
        let mut payload = Vec::with_capacity(
            64 + toml_bytes.len()
                + field_slice.len() * 4
                + self.organisms.len() * (512 + self.shape.total_params * 2),
        );
        payload.extend_from_slice(&V4_CHECKPOINT_MAGIC);
        payload.extend_from_slice(&WORLD_V4_CHUNK_VERSION.to_le_bytes());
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

        // 24-plane field state
        payload.extend_from_slice(&(field_slice.len() as u64).to_le_bytes());
        for &v in field_slice {
            payload.extend_from_slice(&v.to_bits().to_le_bytes());
        }

        // Live organisms + independent 2-layer F16 genomes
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
            payload.extend_from_slice(&org.prev_anchor.to_bits().to_le_bytes());
            payload.extend_from_slice(&org.prev_immunity.to_bits().to_le_bytes());
            payload.extend_from_slice(&org.prev_tj.to_bits().to_le_bytes());
            for &r in &org.held_raw {
                payload.extend_from_slice(&r.to_bits().to_le_bytes());
            }
            for &h in &org.recurrent_state {
                payload.extend_from_slice(&h.to_bits().to_le_bytes());
            }
            for &a in &org.expressed_affinity {
                payload.extend_from_slice(&a.to_bits().to_le_bytes());
            }
            for &a in &org.genome.affinity_base {
                payload.extend_from_slice(&a.to_bits().to_le_bytes());
            }
            for &e in &org.genome.epigenetic_kick_dir {
                payload.extend_from_slice(&e.to_bits().to_le_bytes());
            }
            for &w in &org.genome.weights_f16 {
                payload.extend_from_slice(&w.to_bits().to_le_bytes());
            }
        }

        let seal = Sha256Digest::of(&payload);
        payload.extend_from_slice(seal.as_bytes());
        payload
    }

    /// Decode and verify a SHA-256-sealed binary Checkpoint v5 (`FLV4CKPT`).
    ///
    /// # Errors
    /// [`CoreError::IncompatibleCheckpoint`] if magic, version, seal, or lengths are corrupted.
    pub fn decode_checkpoint_v5(bytes: &[u8]) -> Result<Self, CoreError> {
        let bad = |msg: &str| CoreError::IncompatibleCheckpoint {
            reason: msg.to_owned(),
        };
        if bytes.len() < 48 {
            return Err(bad("v4 checkpoint truncated"));
        }
        let body_len = bytes.len() - 32;
        let expected_seal = Sha256Digest::of(&bytes[..body_len]);
        if &bytes[body_len..] != expected_seal.as_bytes() {
            return Err(bad("v4 checkpoint SHA-256 seal mismatch"));
        }
        let body = &bytes[..body_len];
        let mut cursor = 0_usize;

        let take = |cur: &mut usize, n: usize| -> Result<&[u8], CoreError> {
            let end = cur.checked_add(n).ok_or_else(|| bad("checkpoint overflow"))?;
            if end > body.len() {
                return Err(bad("unexpected EOF in v4 checkpoint"));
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
        let take_f32 = |cur: &mut usize| -> Result<f32, CoreError> {
            Ok(f32::from_bits(take_u32(cur)?))
        };
        let take_f64 = |cur: &mut usize| -> Result<f64, CoreError> {
            Ok(f64::from_bits(take_u64(cur)?))
        };

        if take(&mut cursor, 8)? != V4_CHECKPOINT_MAGIC {
            return Err(bad("wrong v4 checkpoint magic"));
        }
        let version = take_u32(&mut cursor)?;
        if version != WORLD_V4_CHUNK_VERSION {
            return Err(bad(&format!(
                "unsupported v4 checkpoint version {version} (expected {WORLD_V4_CHUNK_VERSION})"
            )));
        }
        let toml_len = take_u32(&mut cursor)? as usize;
        let toml_str = std::str::from_utf8(take(&mut cursor, toml_len)?)
            .map_err(|_| bad("v4 checkpoint config is not valid UTF-8"))?;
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

        let expected_field_elems = (world.field().cell_count() * V4_PLANES) as u64;
        let field_elems = take_u64(&mut cursor)?;
        if field_elems != expected_field_elems {
            return Err(bad("v4 checkpoint field length mismatch"));
        }
        for slot in world.field_pair.current_mut().as_mut_slice().iter_mut() {
            *slot = take_f32(&mut cursor)?;
        }

        let n_orgs = take_u32(&mut cursor)? as usize;
        let total_params = take_u32(&mut cursor)? as usize;
        if total_params != world.shape.total_params {
            return Err(bad("v4 checkpoint genome parameter count mismatch"));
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
            let prev_anchor = take_f32(&mut cursor)?;
            let prev_immunity = take_f32(&mut cursor)?;
            let prev_tj = take_f32(&mut cursor)?;
            let mut held_raw = [0.0_f32; V4_OUTPUT_LEN];
            for r in &mut held_raw {
                *r = take_f32(&mut cursor)?;
            }
            let mut recurrent_state = [0.0_f32; V4_REC_LEN];
            for h in &mut recurrent_state {
                *h = take_f32(&mut cursor)?;
            }
            let mut expressed_affinity = [0.0_f64; V4_MOMENT_COUNT];
            for a in &mut expressed_affinity {
                *a = take_f64(&mut cursor)?;
            }
            let mut affinity_base = [0.0_f64; V4_MOMENT_COUNT];
            for a in &mut affinity_base {
                *a = take_f64(&mut cursor)?;
            }
            let mut epigenetic_kick_dir = [0.0_f32; V4_REC_LEN];
            for e in &mut epigenetic_kick_dir {
                *e = take_f32(&mut cursor)?;
            }
            let mut weights_f16 = Vec::with_capacity(total_params);
            for _ in 0..total_params {
                let b = take(&mut cursor, 2)?;
                let bits = u16::from_le_bytes([b[0], b[1]]);
                weights_f16.push(F16::from_bits(bits));
            }
            orgs.push(V4Organism {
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
                expressed_affinity,
                prev_anchor,
                prev_immunity,
                prev_tj,
                genome: V4Genome {
                    shape: world.shape,
                    weights_f16,
                    affinity_base,
                    epigenetic_kick_dir,
                },
            });
        }
        if cursor != body.len() {
            return Err(bad("trailing unread bytes in v4 checkpoint"));
        }

        // Rebuild derived non-authoritative caches cleanly without mutating the 24 restored planes
        rebuild_v4_wall_proximity(world.field_pair.current_mut());
        let _ = recompute_v4_derived_pressure_and_vorticity(
            world.field_pair.current_mut(),
            &world.v4.sterics,
        )?;
        world
            .obs_field
            .copy_static_environment_from(world.field_pair.current());
        world.organisms = orgs;
        Ok(world)
    }
}

/// Option B (`sterics.mode == "hard-core"`): purely repulsive short-range excluded-volume
/// acceleration computed in `O(N)` via a periodic uniform spatial cell hash.
///
/// Strictly impenetrable matter ONLY: zero attraction, zero adhesion, zero pairwise
/// signaling. Only pairs with `0 < d < 2 * body_radius` experience radial push
/// `stiffness * (1 - d / (2 * body_radius)) * (x_i - x_j) / d`.
fn compute_hard_core_excluded_volume(
    world_w: f64,
    world_h: f64,
    positions: &[[f64; 2]],
    body_radius: f64,
    stiffness: f64,
    out: &mut Vec<[f64; 2]>,
) {
    let n = positions.len();
    out.clear();
    out.resize(n, [0.0, 0.0]);
    if n < 2 || body_radius <= 0.0 || stiffness <= 0.0 {
        return;
    }
    let d_cut = 2.0 * body_radius;
    let d_cut_sq = d_cut * d_cut;
    let nx = ((world_w / d_cut).floor().max(1.0) as usize).min(2048);
    let ny = ((world_h / d_cut).floor().max(1.0) as usize).min(2048);
    let cell_w = world_w / (nx as f64);
    let cell_h = world_h / (ny as f64);
    let n_cells = nx * ny;

    // Deterministic CSR counting sort into uniform periodic spatial cells
    let mut counts = vec![0_usize; n_cells];
    let mut org_cell = Vec::with_capacity(n);
    for &p in positions {
        let cx = ((p[0] / cell_w).floor() as i64).rem_euclid(nx as i64) as usize;
        let cy = ((p[1] / cell_h).floor() as i64).rem_euclid(ny as i64) as usize;
        let c = cy * nx + cx;
        org_cell.push(c);
        counts[c] += 1;
    }
    let mut offsets = vec![0_usize; n_cells + 1];
    for c in 0..n_cells {
        offsets[c + 1] = offsets[c] + counts[c];
    }
    let mut cursor = offsets[..n_cells].to_vec();
    let mut sorted = vec![0_usize; n];
    for (i, &c) in org_cell.iter().enumerate() {
        sorted[cursor[c]] = i;
        cursor[c] += 1;
    }

    let half_w = 0.5 * world_w;
    let half_h = 0.5 * world_h;
    for i in 0..n {
        let pi = positions[i];
        let cx = ((pi[0] / cell_w).floor() as i64).rem_euclid(nx as i64) as isize;
        let cy = ((pi[1] / cell_h).floor() as i64).rem_euclid(ny as i64) as isize;
        let mut ax = 0.0_f64;
        let mut ay = 0.0_f64;
        for dy in -1_isize..=1 {
            let ny_c = (cy + dy).rem_euclid(ny as isize) as usize;
            let row = ny_c * nx;
            for dx in -1_isize..=1 {
                let nx_c = (cx + dx).rem_euclid(nx as isize) as usize;
                let cell = row + nx_c;
                for &j in &sorted[offsets[cell]..offsets[cell + 1]] {
                    if j == i {
                        continue;
                    }
                    let pj = positions[j];
                    let mut rx = pi[0] - pj[0];
                    let mut ry = pi[1] - pj[1];
                    if rx > half_w {
                        rx -= world_w;
                    } else if rx < -half_w {
                        rx += world_w;
                    }
                    if ry > half_h {
                        ry -= world_h;
                    } else if ry < -half_h {
                        ry += world_h;
                    }
                    let d2 = rx * rx + ry * ry;
                    if d2 > 1e-12 && d2 < d_cut_sq {
                        let d = d2.sqrt();
                        let mag = stiffness * (1.0 - d / d_cut) / d;
                        ax += rx * mag;
                        ay += ry * mag;
                    }
                }
            }
        }
        out[i] = [ax, ay];
    }
}
