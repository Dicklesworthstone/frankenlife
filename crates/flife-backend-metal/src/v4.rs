//! 100% GPU-resident Apple Silicon Metal engine for `field-ecology-v4` (`V4-06`).
//!
//! Keeps the entire 24-plane planar field, 2x subgrid C1 TSC steric buffer
//! (`INV-08`), optional GPU spatial-hash hard-core excluded volume (Option B),
//! derived grids, organism SoA state, `O(1)` free-list queues, and independent
//! 2-hidden-layer F16 neural weight bank (`128 -> H1 -> H2 -> 48` + `E_reg[8x8]`)
//! resident on the Metal device across ticks via [`DeviceOwner`]
//! (`#![forbid(unsafe_code)]`).
//!
//! Explicitly returns [`CoreError::MissingCapability`] on non-Metal hosts
//! (plan §18.5: never placeholder success).

use flife_core::binary16::F16;
use flife_core::model::{
    V4_ACTION_WIDTH, V4_FIELD_PLANES, V4_MOMENT_CHANNELS, V4_MORPHOGEN_CHANNELS,
    V4_RECURRENT_WIDTH,
};
use flife_core::v4::V4Config;
use flife_core::{CoreError, ValidatedConfig};
use flife_neural::v4_abi::V4BrainShape;
use ft_kernel_metal::compute::{Grid, MathMode, Pipeline};

use crate::owner::{Binding, Buffer, DeviceOwner, Kernel, Limits, Purpose, metal};

/// Complete `field-ecology-v4` Metal Shading Language kernel source.
pub const V4_METAL_MSL: &str = include_str!("v4_kernels.metal");

const PLANES: usize = V4_FIELD_PLANES as usize;
const MOMENTS: usize = V4_MOMENT_CHANNELS as usize;
const MORPHOGENS: usize = V4_MORPHOGEN_CHANNELS as usize;
const REC_LEN: usize = V4_RECURRENT_WIDTH as usize;
const RAW_OUT_LEN: usize = V4_ACTION_WIDTH as usize;

const PLANE_ENERGY: usize = 0;
const PLANE_MORPH0: usize = 9;
const PLANE_PROTEASE: usize = 17;
const PLANE_TJ_DENSITY: usize = 18;
const PLANE_UX: usize = 20;
const PLANE_BARRIER: usize = 22;
const PLANE_EFAR: usize = 23;

const DER_PRES: usize = 0;
const DER_VORT: usize = 1;
const DER_WPROX: usize = 2;

const FW_TMP0: usize = 0;
const ACC_DEMAND: usize = 0;
const ACC_DEP_E: usize = 2;
const ACC_PLANES: usize = 30;

const ORG_META_STRIDE: usize = 16;
const ORG_STATE_STRIDE: usize = 64;
const ORG_OBS_STRIDE: usize = 160;
const BIRTH_REQ_STRIDE: usize = 28;
const QUEUE_HDR: usize = 24;
const PARAMS_WORDS: usize = 160;

const Q_FREE_TOP: usize = 4;
const Q_NEXT_ID_LO: usize = 5;
const Q_NEXT_ID_HI: usize = 6;
const Q_REFUSED: usize = 7;
const Q_BIRTHS_TOTAL: usize = 8;
const Q_DEATHS_TOTAL: usize = 9;
const Q_SIG_LO: usize = 11;
const Q_SIG_HI: usize = 12;
const Q_REM_LO: usize = 14;
const Q_REM_HI: usize = 15;
const Q_LYT_LO: usize = 17;
const Q_LYT_HI: usize = 18;

const P_ARG0: usize = 140;

const THREADS_1D: usize = 256;
const SIMD_WARPS_PER_TG: usize = 4;
const SIMD_THREADS_PER_TG: usize = SIMD_WARPS_PER_TG * 32;

/// Plain-data `field-ecology-v4` organism row for initial upload & explicit readback.
#[derive(Debug, Clone)]
pub struct V4MetalOrganism {
    /// Stable monotonic identity (`INV-07`).
    pub id: u64,
    /// Founder lineage id.
    pub lineage: u64,
    /// Generation count.
    pub generation: u32,
    /// Birth tick.
    pub birth_tick: u64,
    /// Cooldown expiry tick.
    pub cooldown_until: u64,
    /// Evaluation cadence phase.
    pub phase: u32,
    /// Whether `held_raw` is valid (`false` forces immediate first eval).
    pub held_valid: bool,
    /// World position `[x, y]`.
    pub position: [f64; 2],
    /// World velocity `[vx, vy]`.
    pub velocity: [f64; 2],
    /// Body heading angle in radians.
    pub heading: f64,
    /// Internal ecological energy.
    pub energy: f64,
    /// Recent energy change rate `dE / dt`.
    pub recent_energy_delta: f64,
    /// Held linear raw controller outputs (`48`).
    pub held_raw: [f32; RAW_OUT_LEN],
    /// Recurrent epigenetic state `h[0..8]`.
    pub recurrent_state: [f32; REC_LEN],
    /// Heritable baseline 8D chemical affinity `a_base`.
    pub affinity_base: [f64; MOMENTS],
    /// Current expressed 8D chemical affinity `a_eff`.
    pub expressed_affinity: [f64; MOMENTS],
    /// Heritable 8D asymmetric epigenetic kick direction.
    pub epigenetic_kick_dir: [f32; REC_LEN],
    /// Previous tick's focal-adhesion anchor activation.
    pub prev_anchor: f32,
    /// Previous tick's metabolic immunity armor activation.
    pub prev_immunity: f32,
    /// Previous tick's tight-junction expression.
    pub prev_tj: f32,
    /// Packed F16 independent 2-layer brain weights + `E_reg[8x8]`.
    pub weights_f16: Vec<F16>,
}

/// Summary telemetry snapshot downloaded cleanly on report ticks (does NOT touch weights).
#[derive(Debug, Clone, Copy, Default)]
pub struct V4MetalSummary {
    /// Committed simulation tick.
    pub tick: u64,
    /// Live organism count.
    pub population: u32,
    /// Births committed since last counter clear.
    pub births_window: u64,
    /// Deaths committed since last counter clear.
    pub deaths_window: u64,
    /// Capacity-refused births since last counter clear.
    pub refused_births_window: u64,
    /// Paid `Flow::Signaling` dissipation over window.
    pub signaling_window: f64,
    /// Paid `Flow::Remodeling` dissipation over window.
    pub remodeling_window: f64,
    /// Conserved extracellular lytic release (`Transfer::LyticRelease`) over window.
    pub lytic_released_window: f64,
    /// Total conserved field energy.
    pub field_energy: f64,
    /// Total live organism energy.
    pub organism_energy: f64,
    /// RMS fluid vorticity.
    pub rms_vorticity: f64,
    /// Total morphogen mass across all 8 channels.
    pub total_morphogen_mass: f64,
    /// Total extracellular protease mass (`Plane 17`).
    pub total_protease_mass: f64,
    /// Distinct surviving ancestral lineages.
    pub distinct_lineages: u32,
    /// Mean epigenetic recurrent state variance.
    pub epigenetic_variance: f64,
    /// Mean clonal divergence `||a_eff - a_base||_2`.
    pub epigenetic_chemistry_divergence: f64,
    /// Mean focal-adhesion anchor expression `[0, 1]`.
    pub mean_anchor: f64,
    /// Mean immunity armor expression `[0, 1]`.
    pub mean_immunity: f64,
    /// Mean tight-junction expression `[0, 1]`.
    pub mean_tight_junction: f64,
}

/// Lightweight organism render row downloaded without reading neural weights (`INV-09`).
#[derive(Debug, Clone)]
pub struct V4MetalRenderOrganism {
    /// Stable monotonic organism id (sorted ascending for cross-backend render determinism).
    pub id: u64,
    /// Position `[x, y]`.
    pub position: [f32; 2],
    /// Velocity `[vx, vy]`.
    pub velocity: [f32; 2],
    /// Heading angle (rad).
    pub heading: f32,
    /// Internal energy.
    pub energy: f32,
    /// Baseline genetic affinity `a_base`.
    pub affinity_base: [f32; MOMENTS],
    /// Expressed epigenetic affinity `a_eff`.
    pub expressed_affinity: [f32; MOMENTS],
    /// Recurrent state `h[0..8]`.
    pub recurrent_state: [f32; REC_LEN],
    /// Stable lineage id.
    pub lineage: u64,
}

/// Lightweight render snapshot downloaded without reading multi-GB neural weights.
#[derive(Debug, Clone)]
pub struct V4MetalRenderSnapshot {
    /// Committed tick.
    pub tick: u64,
    /// 24-plane planar field (`24 * cells`).
    pub field: Vec<f32>,
    /// Derived 1x pressure (`cells`).
    pub pressure: Vec<f32>,
    /// Derived vorticity (`cells`).
    pub vorticity: Vec<f32>,
    /// Live organism render rows.
    pub organisms: Vec<V4MetalRenderOrganism>,
}

/// Complete downloaded state for Checkpoint v5 export or Gate G4 parity.
#[derive(Debug, Clone)]
pub struct V4MetalSnapshot {
    /// Committed simulation tick.
    pub tick: u64,
    /// Next monotonic organism id.
    pub next_organism_id: u64,
    /// 24-plane planar field (`24 * cells`).
    pub field: Vec<f32>,
    /// Derived 1x pressure (`cells`).
    pub pressure: Vec<f32>,
    /// Derived vorticity (`cells`).
    pub vorticity: Vec<f32>,
    /// Live organisms sorted by ascending `id`.
    pub organisms: Vec<V4MetalOrganism>,
}

struct Pipelines {
    zero_u32: Pipeline,
    copy_f32: Pipeline,
    build_active: Pipeline,
    scatter_densities: Pipeline,
    density_and_pressure: Pipeline,
    hc_insert: Pipeline,
    hc_force: Pipeline,
    diffuse_planes: Pipeline,
    ambient: Pipeline,
    blur_efar: Pipeline,
    wall_prox: Pipeline,
    clamp_fluid: Pipeline,
    fluid_mac_faces: Pipeline,
    fluid_div: Pipeline,
    fluid_rbgs: Pipeline,
    fluid_project_faces: Pipeline,
    fluid_reconstruct: Pipeline,
    vorticity: Pipeline,
    upwind_advect: Pipeline,
    sense_active: Pipeline,
    mlp_simdgroup: Pipeline,
    scatter_demand: Pipeline,
    uptake_debit: Pipeline,
    settle_active: Pipeline,
    apply_deposits_cone: Pipeline,
    apply_births: Pipeline,
    reclaim_dead: Pipeline,
    finalize_free_top: Pipeline,
}

/// 100% GPU-resident Apple Silicon Metal `field-ecology-v4` engine (`V4-06`).
pub struct MetalV4Engine {
    owner: DeviceOwner,
    pipes: Pipelines,
    config: ValidatedConfig,
    v4: V4Config,
    cells: usize,
    sub_cells: usize,
    hc_cells: usize,
    cap: usize,
    max_births_tick: usize,
    total_params: usize,
    tick: u64,
    base_params: [u32; PARAMS_WORDS],
    param_pool: Vec<Buffer<u32>>,
    // GPU-resident state buffers
    field_cur: Buffer<f32>,
    field_next: Buffer<f32>,
    obs_field: Buffer<f32>,
    derived: Buffer<f32>,
    subgrid_u32: Buffer<u32>,
    hc_head: Buffer<u32>,
    hc_next: Buffer<u32>,
    fluid_work: Buffer<f32>,
    accum: Buffer<u32>,
    org_meta: Buffer<u32>,
    org_state: Buffer<f32>,
    org_held_raw: Buffer<f32>,
    org_obs: Buffer<f32>,
    weights_u32: Buffer<u32>,
    queues: Buffer<u32>,
    birth_reqs: Buffer<u32>,
}

fn diffusion_substeps(hx: f64, hy: f64, diff: f64, dt: f64) -> u32 {
    if diff <= 0.0 || dt <= 0.0 {
        return 1;
    }
    let courant = 2.0 * diff * dt * (1.0 / (hx * hx) + 1.0 / (hy * hy));
    if courant <= 0.90 {
        1
    } else {
        (courant / 0.90).ceil().max(1.0) as u32
    }
}

fn grid_1d(count: usize) -> Grid {
    let groups = count.max(1).div_ceil(THREADS_1D);
    Grid::linear(groups, THREADS_1D)
}

fn grid_simd(items: usize) -> Grid {
    let groups = items.max(1).div_ceil(SIMD_WARPS_PER_TG);
    Grid::linear(groups, SIMD_THREADS_PER_TG)
}

fn set_u64(params: &mut [u32; PARAMS_WORDS], lo_idx: usize, val: u64) {
    params[lo_idx] = (val & 0xffff_ffff) as u32;
    params[lo_idx + 1] = (val >> 32) as u32;
}

fn set_f32(params: &mut [u32; PARAMS_WORDS], idx: usize, val: f64) {
    params[idx] = (val as f32).to_bits();
}

impl MetalV4Engine {
    /// Open Metal on this host and upload an initial `field-ecology-v4` state.
    ///
    /// # Errors
    /// [`CoreError::MissingCapability`] if Metal is unavailable on this host, or
    /// [`CoreError`] on invalid configuration, allocation failure, or shader compile failure.
    #[expect(
        clippy::too_many_lines,
        reason = "packing the complete 160-word V4 ABI parameter table and SoA buffers reads clearest in one sequential setup"
    )]
    pub fn new(
        config: ValidatedConfig,
        initial_tick: u64,
        next_organism_id: u64,
        initial_field: &[f32],
        initial_organisms: &[V4MetalOrganism],
    ) -> Result<Self, CoreError> {
        let Some(v4) = config.config().v4.clone() else {
            return Err(CoreError::InvalidConfig(vec![flife_core::ConfigIssue {
                path: "model".to_owned(),
                problem: "MetalV4Engine requires a field-ecology-v4* configuration".to_owned(),
            }]));
        };
        let shape = V4BrainShape::from_config(&config)?;
        if !shape.total_params.is_multiple_of(2) {
            return Err(CoreError::LayoutMismatch {
                buffer: "metal v4 weights",
                detail: format!(
                    "total_params ({}) must be even for half2 packing",
                    shape.total_params
                ),
            });
        }

        let owner = DeviceOwner::open(Limits::UNBOUNDED)?;
        let library = owner.library(V4_METAL_MSL, MathMode::Safe)?;
        let pipe = |name: &str| library.pipeline(name).map_err(metal);
        let pipes = Pipelines {
            zero_u32: pipe("v4_zero_u32")?,
            copy_f32: pipe("v4_copy_f32")?,
            build_active: pipe("v4_build_active")?,
            scatter_densities: pipe("v4_scatter_densities")?,
            density_and_pressure: pipe("v4_density_and_pressure")?,
            hc_insert: pipe("v4_hc_insert")?,
            hc_force: pipe("v4_hc_force")?,
            diffuse_planes: pipe("v4_diffuse_planes")?,
            ambient: pipe("v4_ambient")?,
            blur_efar: pipe("v4_blur_efar")?,
            wall_prox: pipe("v4_wall_prox")?,
            clamp_fluid: pipe("v4_clamp_fluid")?,
            fluid_mac_faces: pipe("v4_fluid_mac_faces")?,
            fluid_div: pipe("v4_fluid_div")?,
            fluid_rbgs: pipe("v4_fluid_rbgs")?,
            fluid_project_faces: pipe("v4_fluid_project_faces")?,
            fluid_reconstruct: pipe("v4_fluid_reconstruct")?,
            vorticity: pipe("v4_vorticity")?,
            upwind_advect: pipe("v4_upwind_advect")?,
            sense_active: pipe("v4_sense_active")?,
            mlp_simdgroup: pipe("v4_mlp_simdgroup")?,
            scatter_demand: pipe("v4_scatter_demand")?,
            uptake_debit: pipe("v4_uptake_debit")?,
            settle_active: pipe("v4_settle_active")?,
            apply_deposits_cone: pipe("v4_apply_deposits_cone")?,
            apply_births: pipe("v4_apply_births")?,
            reclaim_dead: pipe("v4_reclaim_dead")?,
            finalize_free_top: pipe("v4_finalize_free_top")?,
        };

        let cfg = config.config();
        let gx = cfg.world.grid_width as usize;
        let gy = cfg.world.grid_height as usize;
        let cells = gx.checked_mul(gy).ok_or(CoreError::Overflow {
            quantity: "metal v4 grid cells",
        })?;
        let sub_cells = cells.checked_mul(4).ok_or(CoreError::Overflow {
            quantity: "metal v4 subgrid cells",
        })?;
        if initial_field.len() != PLANES * cells {
            return Err(CoreError::LayoutMismatch {
                buffer: "metal v4 initial field",
                detail: format!(
                    "expected {} floats ({PLANES}*{cells}), got {}",
                    PLANES * cells,
                    initial_field.len()
                ),
            });
        }

        let cap = (cfg.population.maximum_count as usize)
            .max(initial_organisms.len())
            .max(1);
        let max_births_tick = cap.clamp(1, 131_072);
        let total_params = shape.total_params;
        let weight_words_per_org = total_params / 2;

        let d_cut = (2.0 * v4.sterics.body_radius).max(1e-3);
        let hc_nx = ((cfg.world.width / d_cut).floor().max(1.0) as usize).min(1024);
        let hc_ny = ((cfg.world.height / d_cut).floor().max(1.0) as usize).min(1024);
        let hc_cells = if v4.sterics.mode == "hard-core" {
            hc_nx.saturating_mul(hc_ny).max(1)
        } else {
            1
        };

        let dt = config.report().timestep.seconds_per_tick();
        let hx = cfg.world.width / f64::from(cfg.world.grid_width);
        let hy = cfg.world.height / f64::from(cfg.world.grid_height);
        let cooldown_ticks = config.report().cooldown_ticks.get();

        let variant: u32 = match cfg.model.as_str() {
            "field-ecology-v4-chemistry-only" => 1,
            "field-ecology-v4-fixed-controller" => 2,
            "field-ecology-v4-fresh-offspring" => 3,
            _ => 0,
        };
        let mut flags = 0_u32;
        if v4.morphogens.enabled { flags |= 1 << 0; }
        if v4.morphogens.sculpt_mode == "bidirectional" { flags |= 1 << 1; }
        if v4.ambient.enabled { flags |= 1 << 2; }
        if v4.environment.enabled { flags |= 1 << 3; }
        if v4.fluid.enabled { flags |= 1 << 4; }
        if v4.fluid.advect_conserved { flags |= 1 << 5; }
        if v4.fluid.advect_morphogens { flags |= 1 << 6; }
        if v4.retina.mode == "geometric" { flags |= 1 << 7; }
        if v4.mechanics.mode == "overdamped" { flags |= 1 << 8; }
        if v4.sterics.selective_tight_junctions { flags |= 1 << 9; }
        if v4.trophics.lysis_enabled { flags |= 1 << 10; }
        if v4.trophics.protease_enabled { flags |= 1 << 11; }
        if v4.trophics.strict_trophics { flags |= 1 << 12; }
        if v4.epigenetics.recurrent_enabled { flags |= 1 << 13; }
        if v4.epigenetics.metabolic_differentiation { flags |= 1 << 14; }
        if v4.epigenetics.oriented_budding { flags |= 1 << 15; }

        let steric_mode: u32 = match v4.sterics.mode.as_str() {
            "subgrid-field" => 1,
            "hard-core" => 2,
            "coarse-field" => 3,
            _ => 0,
        };
        let steric_eos: u32 = match v4.sterics.eos_mode.as_str() {
            "linear" => 1,
            "cubic" => 3,
            _ => 2,
        };
        let amb_mode: u32 = match v4.ambient.chemical_mode.as_str() {
            "neutral" => 0,
            "bands" => 1,
            "uniform-axis" => 3,
            _ => 2,
        };
        let lysis_mode: u32 = match v4.trophics.lysis_mode.as_str() {
            "neural-directed" => 0,
            "forward-kin" => 2,
            _ => 1,
        };
        let base_drag = if v4.mechanics.mode == "overdamped" {
            v4.mechanics.overdamped_drag_per_second
        } else {
            cfg.chemistry.drag_per_second
        };

        let mut base_params = [0_u32; PARAMS_WORDS];
        base_params[0] = gx as u32;
        base_params[1] = gy as u32;
        base_params[2] = cap as u32;
        base_params[3] = max_births_tick as u32;
        base_params[4] = variant;
        base_params[5] = shape.h1 as u32;
        base_params[6] = shape.h2 as u32;
        base_params[7] = cfg.controller.evaluation_interval_ticks;
        base_params[8] = total_params as u32;
        base_params[9] = shape.b0_offset as u32;
        base_params[10] = shape.w1_offset as u32;
        base_params[11] = shape.b1_offset as u32;
        base_params[12] = shape.w2_offset as u32;
        base_params[13] = shape.b2_offset as u32;
        base_params[14] = shape.ereg_offset as u32;
        base_params[15] = flags;
        base_params[16] = steric_mode;
        base_params[17] = steric_eos;
        base_params[18] = amb_mode;
        base_params[19] = lysis_mode;
        base_params[20] = hc_nx as u32;
        base_params[21] = hc_ny as u32;
        set_u64(&mut base_params, 22, cfg.seed);
        set_u64(&mut base_params, 24, initial_tick);
        set_u64(&mut base_params, 26, initial_tick.saturating_add(1));
        set_u64(&mut base_params, 28, cooldown_ticks);

        set_f32(&mut base_params, 30, cfg.world.width);
        set_f32(&mut base_params, 31, cfg.world.height);
        set_f32(&mut base_params, 32, hx);
        set_f32(&mut base_params, 33, hy);
        set_f32(&mut base_params, 34, dt);
        set_f32(&mut base_params, 35, cfg.world.tiny_energy_threshold);
        set_f32(&mut base_params, 36, cfg.chemistry.uptake_capacity_per_second);
        set_f32(&mut base_params, 37, cfg.chemistry.uptake_half_saturation_density);
        set_f32(&mut base_params, 38, cfg.chemistry.maximum_efficiency);
        set_f32(&mut base_params, 39, cfg.chemistry.toxicity_sensitivity);
        set_f32(&mut base_params, 40, cfg.chemistry.maximum_acceleration);
        set_f32(&mut base_params, 41, cfg.chemistry.maximum_speed);
        set_f32(&mut base_params, 42, base_drag);
        set_f32(&mut base_params, 43, v4.mechanics.anchor_drag_gain);
        set_f32(&mut base_params, 44, v4.mechanics.lateral_thrust_ratio);
        set_f32(&mut base_params, 45, cfg.costs.basal_energy_per_second);
        set_f32(&mut base_params, 46, cfg.costs.sensor_energy_per_second_at_unit_scale);
        set_f32(&mut base_params, 47, cfg.costs.neural_energy_per_parameter_evaluation);
        set_f32(&mut base_params, 48, cfg.costs.motion_energy_per_speed_squared_second);
        set_f32(&mut base_params, 49, cfg.costs.birth_energy);
        set_f32(&mut base_params, 50, cfg.emission.maximum_fractional_rate_per_second);
        set_f32(&mut base_params, 51, cfg.emission.gate_threshold);
        set_f32(&mut base_params, 52, cfg.emission.direction_zero_threshold);
        set_f32(&mut base_params, 53, cfg.emission.transfer_efficiency);
        set_f32(&mut base_params, 54, cfg.reproduction.maximum_attempt_rate_per_second);
        set_f32(&mut base_params, 55, cfg.reproduction.minimum_parent_energy_before_attempt);
        set_f32(&mut base_params, 56, cfg.reproduction.minimum_parent_energy_after_split);
        set_f32(&mut base_params, 57, cfg.reproduction.minimum_child_energy);
        set_f32(&mut base_params, 58, cfg.reproduction.minimum_child_fraction);
        set_f32(&mut base_params, 59, cfg.reproduction.maximum_child_fraction);
        set_f32(&mut base_params, 60, cfg.death.residual_energy_recycle_fraction);

        set_f32(&mut base_params, 61, v4.retina.inner_radius);
        set_f32(&mut base_params, 62, v4.retina.outer_radius);
        set_f32(&mut base_params, 63, v4.retina.energy_scale);
        set_f32(&mut base_params, 64, v4.retina.density_scale);
        set_f32(&mut base_params, 65, v4.retina.pressure_scale);
        set_f32(&mut base_params, 66, v4.retina.protease_scale);
        set_f32(&mut base_params, 67, cfg.sensors.composition_energy_floor_density);
        set_f32(&mut base_params, 68, cfg.sensors.gradient_length_scale_world_units);
        set_f32(&mut base_params, 69, cfg.sensors.internal_energy_scale);
        set_f32(&mut base_params, 70, cfg.sensors.age_scale_seconds);
        set_f32(&mut base_params, 71, cfg.sensors.velocity_scale);
        set_f32(&mut base_params, 72, cfg.sensors.energy_change_scale_per_second);

        set_f32(&mut base_params, 73, v4.sterics.stiffness_kappa);
        set_f32(&mut base_params, 74, v4.sterics.rest_density);
        set_f32(&mut base_params, 75, v4.sterics.max_pressure);
        set_f32(&mut base_params, 76, v4.sterics.force_gain);
        set_f32(&mut base_params, 77, v4.sterics.body_radius);
        set_f32(&mut base_params, 78, v4.sterics.hard_core_stiffness);
        set_f32(&mut base_params, 79, v4.sterics.tight_junction_kappa);

        set_f32(&mut base_params, 80, v4.morphogens.secretion_cost_per_unit);
        set_f32(&mut base_params, 81, v4.morphogens.max_secretion_rate_per_second);
        set_f32(&mut base_params, 82, v4.morphogens.max_clear_rate_per_second);
        set_f32(&mut base_params, 83, v4.morphogens.clear_cost_per_unit);
        set_f32(&mut base_params, 84, v4.morphogens.sensing_scale);
        set_f32(&mut base_params, 85, v4.morphogens.gradient_length_scale);
        let mp = v4.morphogen_channel_params();
        for oct in 0..4 {
            let (d_k, l_k) = mp[oct * 2];
            let len_k = if d_k > 0.0 && l_k > 0.0 {
                (d_k / l_k).sqrt().clamp(0.5, 128.0)
            } else {
                1.0
            };
            set_f32(&mut base_params, 86 + oct, len_k);
        }

        set_f32(&mut base_params, 90, v4.ambient.power_per_area);
        set_f32(&mut base_params, 91, v4.ambient.spatial_gradient_y);
        set_f32(&mut base_params, 92, v4.ambient.wave_amplitude);
        set_f32(&mut base_params, 93, v4.ambient.wave_period_seconds);
        set_f32(&mut base_params, 94, v4.ambient.chemical_purity);
        set_f32(&mut base_params, 95, v4.ambient.canopy_shading);
        set_f32(&mut base_params, 96, v4.environment.wall_restitution);
        set_f32(&mut base_params, 97, v4.environment.gravity_x);
        set_f32(&mut base_params, 98, v4.environment.gravity_y);

        set_f32(&mut base_params, 99, v4.fluid.reaction_coupling);
        set_f32(&mut base_params, 100, v4.fluid.max_speed);
        set_f32(&mut base_params, 101, v4.fluid.vorticity_turn_coupling);

        set_f32(&mut base_params, 102, v4.trophics.lysis_rate_per_second);
        set_f32(&mut base_params, 103, v4.trophics.lysis_efficiency);
        set_f32(&mut base_params, 104, v4.trophics.lytic_release_fraction);
        set_f32(&mut base_params, 105, v4.trophics.lytic_release_purity);
        set_f32(&mut base_params, 106, v4.trophics.protease_max_rate_per_second);
        set_f32(&mut base_params, 107, v4.trophics.protease_secretion_cost);
        set_f32(&mut base_params, 108, v4.trophics.protease_damage_rate);
        set_f32(&mut base_params, 109, v4.trophics.immunity_maintenance_cost);
        set_f32(&mut base_params, 110, v4.trophics.symplectic_waste_fraction);
        set_f32(&mut base_params, 111, v4.trophics.senescence_scale_seconds);
        set_f32(&mut base_params, 112, v4.trophics.senescence_max_multiplier);

        set_f32(&mut base_params, 113, v4.epigenetics.modulation_strength);
        set_f32(&mut base_params, 114, v4.epigenetics.remodeling_cost);
        set_f32(&mut base_params, 115, v4.epigenetics.gate_bias);
        set_f32(&mut base_params, 116, v4.epigenetics.asymmetric_division_kick);
        set_f32(&mut base_params, 117, v4.epigenetics.budding_offset_radius);
        set_f32(&mut base_params, 118, v4.control.thrust_gain);
        set_f32(&mut base_params, 119, v4.control.nutrient_chemotaxis_gain);
        set_f32(&mut base_params, 120, v4.control.morphogen_chemotaxis_gain);
        set_f32(&mut base_params, 121, v4.control.turn_rate_limit);
        set_f32(&mut base_params, 122, v4.control.uptake_valve_floor);

        set_f32(&mut base_params, 123, cfg.mutation.weight_probability);
        set_f32(&mut base_params, 124, cfg.mutation.weight_standard_deviation);
        set_f32(&mut base_params, 125, v4.mutation.genome_mutation_probability);
        set_f32(&mut base_params, 126, v4.mutation.chemistry_mutation_probability);
        set_f32(&mut base_params, 127, v4.mutation.correlated_neuron_probability);
        set_f32(&mut base_params, 128, v4.mutation.correlated_channel_probability);
        set_f32(&mut base_params, 129, v4.mutation.ereg_mutation_probability);
        set_f32(&mut base_params, 130, v4.mutation.correlated_std);
        set_f32(&mut base_params, 131, v4.mutation.chemistry_mutation_std);
        set_f32(&mut base_params, 132, v4.mutation.epigenetic_bias_mutation_std);
        base_params[133] = v4.ambient.bloom_count.min(16);
        set_f32(&mut base_params, 134, v4.ambient.bloom_radius);
        set_f32(&mut base_params, 135, v4.ambient.bloom_speed);
        set_f32(&mut base_params, 136, v4.ambient.bloom_background_fraction);

        // Allocate GPU buffers
        let field_cur = owner.upload(initial_field)?;
        let field_next = owner.upload(initial_field)?;
        let obs_field = owner.upload(initial_field)?;
        let derived = owner.zeroed::<f32>(3 * cells)?;
        let subgrid_u32 = owner.zeroed::<u32>(sub_cells)?;
        let hc_head = owner.zeroed::<u32>(hc_cells)?;
        let hc_next = owner.zeroed::<u32>(cap)?;
        let fluid_work = owner.zeroed::<f32>(13 * cells)?;
        let accum = owner.zeroed::<u32>(ACC_PLANES * cells)?;

        // Pack initial organisms cleanly into SoA host arrays and upload ONCE
        let n_init = initial_organisms.len();
        let mut h_meta = vec![0_u32; cap * ORG_META_STRIDE];
        let mut h_state = vec![0.0_f32; cap * ORG_STATE_STRIDE];
        let mut h_held = vec![0.0_f32; cap * RAW_OUT_LEN];
        let mut h_weights = vec![0_u32; cap * weight_words_per_org];

        for (i, org) in initial_organisms.iter().enumerate() {
            if org.weights_f16.len() != total_params {
                return Err(CoreError::LayoutMismatch {
                    buffer: "metal v4 organism weights",
                    detail: format!(
                        "organism {} expected {total_params} F16 weights, got {}",
                        org.id,
                        org.weights_f16.len()
                    ),
                });
            }
            let m = &mut h_meta[i * ORG_META_STRIDE..(i + 1) * ORG_META_STRIDE];
            m[0] = 1;
            m[1] = (org.id & 0xffff_ffff) as u32;
            m[2] = (org.id >> 32) as u32;
            m[3] = (org.lineage & 0xffff_ffff) as u32;
            m[4] = (org.lineage >> 32) as u32;
            m[5] = org.generation;
            m[6] = (org.birth_tick & 0xffff_ffff) as u32;
            m[7] = (org.birth_tick >> 32) as u32;
            m[8] = (org.cooldown_until & 0xffff_ffff) as u32;
            m[9] = (org.cooldown_until >> 32) as u32;
            m[10] = org.phase;
            m[11] = u32::from(org.held_valid);

            let s = &mut h_state[i * ORG_STATE_STRIDE..(i + 1) * ORG_STATE_STRIDE];
            s[0] = org.position[0] as f32;
            s[1] = org.position[1] as f32;
            s[2] = org.velocity[0] as f32;
            s[3] = org.velocity[1] as f32;
            s[4] = org.heading as f32;
            s[5] = org.energy as f32;
            s[6] = org.recent_energy_delta as f32;
            for k in 0..MOMENTS {
                s[8 + k] = org.affinity_base[k] as f32;
                s[16 + k] = org.expressed_affinity[k] as f32;
                s[56 + k] = org.expressed_affinity[k] as f32;
            }
            s[24..32].copy_from_slice(&org.recurrent_state);
            s[32..40].copy_from_slice(&org.epigenetic_kick_dir);
            s[40] = org.prev_anchor;
            s[41] = org.prev_immunity;
            s[42] = org.prev_tj;
            s[48..56].copy_from_slice(&org.recurrent_state);

            h_held[i * RAW_OUT_LEN..(i + 1) * RAW_OUT_LEN].copy_from_slice(&org.held_raw);

            let dst_w = &mut h_weights[i * weight_words_per_org..(i + 1) * weight_words_per_org];
            for (pair_idx, pair) in org.weights_f16.as_chunks::<2>().0.iter().enumerate() {
                dst_w[pair_idx] =
                    u32::from(pair[0].to_bits()) | (u32::from(pair[1].to_bits()) << 16);
            }
        }

        let mut h_queues = vec![0_u32; QUEUE_HDR + 4 * cap];
        let free_top = cap.saturating_sub(n_init);
        h_queues[Q_FREE_TOP] = free_top as u32;
        h_queues[Q_NEXT_ID_LO] = (next_organism_id & 0xffff_ffff) as u32;
        h_queues[Q_NEXT_ID_HI] = (next_organism_id >> 32) as u32;
        for i in 0..free_top {
            h_queues[QUEUE_HDR + 2 * cap + i] = (cap - 1 - i) as u32;
        }

        let org_meta = owner.upload(&h_meta)?;
        let org_state = owner.upload(&h_state)?;
        let org_held_raw = owner.upload(&h_held)?;
        let org_obs = owner.zeroed::<f32>(cap * ORG_OBS_STRIDE)?;
        let weights_u32 = owner.upload(&h_weights)?;
        let queues = owner.upload(&h_queues)?;
        let birth_reqs = owner.zeroed::<u32>(max_births_tick * BIRTH_REQ_STRIDE)?;

        let mut param_pool = Vec::with_capacity(8);
        for _ in 0..8 {
            param_pool.push(owner.upload(&base_params)?);
        }

        let mut engine = Self {
            owner,
            pipes,
            config,
            v4,
            cells,
            sub_cells,
            hc_cells,
            cap,
            max_births_tick,
            total_params,
            tick: initial_tick,
            base_params,
            param_pool,
            field_cur,
            field_next,
            obs_field,
            derived,
            subgrid_u32,
            hc_head,
            hc_next,
            fluid_work,
            accum,
            org_meta,
            org_state,
            org_held_raw,
            org_obs,
            weights_u32,
            queues,
            birth_reqs,
        };
        engine.rebuild_wall_proximity()?;
        Ok(engine)
    }

    /// Apple Silicon Metal device name.
    #[must_use]
    pub fn device_name(&self) -> String {
        self.owner.device_name()
    }

    /// Current committed tick.
    #[must_use]
    pub const fn tick(&self) -> u64 {
        self.tick
    }

    fn write_params(&mut self, slot: usize, args: &[u32]) -> Result<Buffer<u32>, CoreError> {
        while self.param_pool.len() <= slot {
            self.param_pool.push(self.owner.upload(&self.base_params)?);
        }
        let mut p = self.base_params;
        for (i, &v) in args.iter().enumerate() {
            if P_ARG0 + i < PARAMS_WORDS {
                p[P_ARG0 + i] = v;
            }
        }
        let buf = self.param_pool[slot];
        self.owner.write(buf)?.write(0, &p)?;
        Ok(buf)
    }

    fn rebuild_wall_proximity(&mut self) -> Result<(), CoreError> {
        let cells = self.cells;
        let p_copy = self.write_params(
            0,
            &[
                (PLANE_BARRIER * cells) as u32,
                (DER_WPROX * cells) as u32,
                cells as u32,
            ],
        )?;
        let p_a = self.write_params(1, &[(DER_WPROX * cells) as u32, (FW_TMP0 * cells) as u32])?;
        let p_b = self.write_params(2, &[(FW_TMP0 * cells) as u32, (DER_WPROX * cells) as u32])?;

        let b_copy = [self.field_cur.reads(), self.derived.writes(), p_copy.reads()];
        let b_a = [
            self.derived.reads(),
            self.field_cur.reads(),
            self.fluid_work.writes(),
            p_a.reads(),
        ];
        let b_b = [
            self.fluid_work.reads(),
            self.field_cur.reads(),
            self.derived.writes(),
            p_b.reads(),
        ];

        let mut kernels = Vec::with_capacity(13);
        kernels.push(Kernel {
            pipeline: &self.pipes.copy_f32,
            bindings: &b_copy,
            grid: grid_1d(cells),
        });
        for _ in 0..6 {
            kernels.push(Kernel {
                pipeline: &self.pipes.wall_prox,
                bindings: &b_a,
                grid: grid_1d(cells),
            });
            kernels.push(Kernel {
                pipeline: &self.pipes.wall_prox,
                bindings: &b_b,
                grid: grid_1d(cells),
            });
        }
        self.owner.submit_batch(&kernels)?;
        Ok(())
    }

    /// Reset per-window telemetry accumulators (`births`, `deaths`, `refused`, `signaling`, `remodeling`, `lytic`).
    ///
    /// # Errors
    /// [`CoreError`] if GPU buffer write fails.
    pub fn reset_window_counters(&mut self) -> Result<(), CoreError> {
        let zeros = [0_u32; 12];
        self.owner.write(self.queues)?.write(Q_REFUSED, &zeros)?;
        Ok(())
    }

    /// Advance the 100% GPU-resident `field-ecology-v4` simulation by ONE complete tick
    /// inside a single Metal command buffer (zero mid-tick CPU stalls!).
    ///
    /// # Errors
    /// [`CoreError`] if any Metal dispatch fails.
    #[expect(
        clippy::too_many_lines,
        reason = "single-command-buffer V4 tick dispatch encodes all phases cleanly without stalls"
    )]
    pub fn step_one(&mut self) -> Result<(), CoreError> {
        let cur_tick = self.tick;
        let next_tick = cur_tick.saturating_add(1);
        set_u64(&mut self.base_params, 24, cur_tick);
        set_u64(&mut self.base_params, 26, next_tick);

        let cells = self.cells;
        let sub_cells = self.sub_cells;
        let hc_cells = self.hc_cells;
        let cap = self.cap;
        let dt = self.config.report().timestep.seconds_per_tick();
        let (hx, hy, world_diffusion, world_decay) = {
            let cfg = self.config.config();
            (
                cfg.world.width / f64::from(cfg.world.grid_width),
                cfg.world.height / f64::from(cfg.world.grid_height),
                cfg.world.diffusion,
                cfg.world.decay_per_second,
            )
        };
        let subgrid_mode = self.v4.sterics.mode == "subgrid-field";
        let hard_core_mode = self.v4.sterics.mode == "hard-core";
        let morph_enabled = self.v4.morphogens.enabled;
        let prot_enabled = self.v4.trophics.protease_enabled;
        let fluid_enabled = self.v4.fluid.enabled;

        let mut pslot = 0_usize;
        let mut wp = |engine: &mut Self, args: &[u32]| -> Result<Buffer<u32>, CoreError> {
            let b = engine.write_params(pslot, args)?;
            pslot += 1;
            Ok(b)
        };

        let p_zero_q = wp(self, &[0, 4, 0])?;
        let p_base = wp(self, &[])?;
        let p_cp_bar = wp(self, &[(PLANE_BARRIER * cells) as u32, (PLANE_BARRIER * cells) as u32, cells as u32])?;
        let p_cp_uv = wp(self, &[(PLANE_UX * cells) as u32, (PLANE_UX * cells) as u32, (2 * cells) as u32])?;
        let p_zero_den = wp(self, &[(ACC_DEMAND * cells) as u32, (2 * cells) as u32, 0])?;
        let p_zero_sub = wp(self, &[0, sub_cells as u32, 0])?;
        let p_fill_hc = wp(self, &[0, hc_cells as u32, 0xffff_ffff])?;
        let p_cp_tj = wp(self, &[(PLANE_TJ_DENSITY * cells) as u32, (PLANE_TJ_DENSITY * cells) as u32, cells as u32])?;

        struct DiffPass {
            src_is_cur: bool,
            src_is_fw: bool,
            dst_is_fw: bool,
            p_buf: Buffer<u32>,
            count: usize,
        }
        let mut diff_passes: Vec<DiffPass> = Vec::new();
        let mut schedule_diffuse = |engine: &mut Self,
                                    plane_start: usize,
                                    n_planes: usize,
                                    diff: f64,
                                    decay: f64,
                                    clamp_mode: u32|
         -> Result<(), CoreError> {
            let dec = if decay > 0.0 && dt > 0.0 {
                (-decay * dt).exp() as f32
            } else {
                1.0_f32
            };
            let subs = if diff <= 0.0 {
                1
            } else {
                diffusion_substeps(hx, hy, diff, dt)
            };
            let dts = dt / f64::from(subs);
            let ax = if diff <= 0.0 {
                0.0_f32
            } else {
                (diff * dts / (hx * hx)) as f32
            };
            let ay = if diff <= 0.0 {
                0.0_f32
            } else {
                (diff * dts / (hy * hy)) as f32
            };
            for st in 0..subs {
                let src_is_cur = st == 0;
                let src_is_fw = st > 0 && ((subs - st) % 2 == 1);
                let dst_is_fw = (subs - 1 - st) % 2 == 1;
                let src_off = if src_is_fw {
                    FW_TMP0 * cells
                } else {
                    plane_start * cells
                };
                let dst_off = if dst_is_fw {
                    FW_TMP0 * cells
                } else {
                    plane_start * cells
                };
                let f_dec = if st == subs - 1 { dec } else { 1.0_f32 };
                let p_buf = engine.write_params(
                    pslot,
                    &[
                        src_off as u32,
                        dst_off as u32,
                        n_planes as u32,
                        ax.to_bits(),
                        ay.to_bits(),
                        f_dec.to_bits(),
                        clamp_mode,
                    ],
                )?;
                pslot += 1;
                diff_passes.push(DiffPass {
                    src_is_cur,
                    src_is_fw,
                    dst_is_fw,
                    p_buf,
                    count: n_planes * cells,
                });
            }
            Ok(())
        };

        // 9 conserved planes (e + m_0..m_7) with selective tight-junction permeability
        schedule_diffuse(self, PLANE_ENERGY, 9, world_diffusion, world_decay, 1)?;
        // 4 morphogen octaves (2 planes each)
        let morph_params = self.v4.morphogen_channel_params();
        if morph_enabled {
            for oct in 0..4 {
                let ch0 = oct * 2;
                let (d_k, l_k) = morph_params[ch0];
                schedule_diffuse(self, PLANE_MORPH0 + ch0, 2, d_k, l_k, 2)?;
            }
        }
        // Short-range extracellular protease (Plane 17)
        if prot_enabled {
            schedule_diffuse(
                self,
                PLANE_PROTEASE,
                1,
                self.v4.trophics.protease_diffusion,
                self.v4.trophics.protease_decay_per_second,
                2,
            )?;
        }
        drop(schedule_diffuse);
        if !morph_enabled {
            let p_zero_m = self.write_params(
                pslot,
                &[
                    (PLANE_MORPH0 * cells) as u32,
                    (PLANE_MORPH0 * cells) as u32,
                    MORPHOGENS as u32,
                    0,
                    0,
                    0,
                    2,
                ],
            )?;
            pslot += 1;
            diff_passes.push(DiffPass {
                src_is_cur: true,
                src_is_fw: false,
                dst_is_fw: false,
                p_buf: p_zero_m,
                count: MORPHOGENS * cells,
            });
        }
        if !prot_enabled {
            let p_zero_p = self.write_params(
                pslot,
                &[
                    (PLANE_PROTEASE * cells) as u32,
                    (PLANE_PROTEASE * cells) as u32,
                    1,
                    0,
                    0,
                    0,
                    2,
                ],
            )?;
            pslot += 1;
            diff_passes.push(DiffPass {
                src_is_cur: true,
                src_is_fw: false,
                dst_is_fw: false,
                p_buf: p_zero_p,
                count: cells,
            });
        }

        let p_rb0 = self.write_params(pslot, &[0])?; pslot += 1;
        let p_rb1 = self.write_params(pslot, &[1])?; pslot += 1;

        let f_subs = if fluid_enabled && self.v4.fluid.viscosity > 0.0 {
            diffusion_substeps(hx, hy, self.v4.fluid.viscosity, dt)
        } else {
            1
        };
        let f_dts = dt / f64::from(f_subs);
        let f_ax = if self.v4.fluid.viscosity > 0.0 {
            (self.v4.fluid.viscosity * f_dts / (hx * hx)) as f32
        } else {
            0.0_f32
        };
        let f_ay = if self.v4.fluid.viscosity > 0.0 {
            (self.v4.fluid.viscosity * f_dts / (hy * hy)) as f32
        } else {
            0.0_f32
        };
        let f_dec = if self.v4.fluid.friction_per_second > 0.0 {
            (-self.v4.fluid.friction_per_second * dt).exp() as f32
        } else {
            1.0_f32
        };
        let mut f_diff_p: Vec<(bool, Buffer<u32>)> = Vec::new();
        if fluid_enabled {
            for st in 0..f_subs {
                let dst_is_fw = (st % 2) == 0;
                let src_off = if dst_is_fw {
                    PLANE_UX * cells
                } else {
                    FW_TMP0 * cells
                };
                let dst_off = if dst_is_fw {
                    FW_TMP0 * cells
                } else {
                    PLANE_UX * cells
                };
                let dec_v = if st == f_subs - 1 { f_dec } else { 1.0_f32 };
                let pb = self.write_params(
                    pslot,
                    &[
                        src_off as u32,
                        dst_off as u32,
                        2,
                        f_ax.to_bits(),
                        f_ay.to_bits(),
                        dec_v.to_bits(),
                        0,
                    ],
                )?;
                pslot += 1;
                f_diff_p.push((dst_is_fw, pb));
            }
        }
        let p_cp_fw_uv = self.write_params(
            pslot,
            &[(FW_TMP0 * cells) as u32, (PLANE_UX * cells) as u32, (2 * cells) as u32],
        )?;
        pslot += 1;

        let max_c = self.v4.fluid.max_speed * dt * (1.0 / hx + 1.0 / hy);
        let adv_subs = if max_c > 0.80 {
            (max_c / 0.80).ceil().max(1.0) as u32
        } else {
            1
        };
        let adv_dts = (dt / f64::from(adv_subs)) as f32;
        let p_adv_c = self.write_params(pslot, &[PLANE_ENERGY as u32, 9, adv_dts.to_bits(), 1])?; pslot += 1;
        let p_cp_adv_c = self.write_params(pslot, &[0, (PLANE_ENERGY * cells) as u32, (9 * cells) as u32])?; pslot += 1;
        let adv_m_start = if morph_enabled { PLANE_MORPH0 } else { PLANE_PROTEASE };
        let adv_m_count = (if morph_enabled { MORPHOGENS } else { 0 }) + usize::from(prot_enabled);
        let p_adv_m = self.write_params(pslot, &[adv_m_start as u32, adv_m_count.max(1) as u32, adv_dts.to_bits(), 2])?; pslot += 1;
        let p_cp_adv_m = self.write_params(pslot, &[0, (adv_m_start * cells) as u32, (adv_m_count.max(1) * cells) as u32])?; pslot += 1;

        // 4-pass barrier-masked blur directly from Plane 0 -> Plane 23 (`PLANE_EFAR`) with zero buffer aliasing
        let p_blur_0 = self.write_params(pslot, &[(PLANE_ENERGY * cells) as u32, (FW_TMP0 * cells) as u32])?; pslot += 1;
        let p_blur_a = self.write_params(pslot, &[(PLANE_EFAR * cells) as u32, (FW_TMP0 * cells) as u32])?; pslot += 1;
        let p_blur_b = self.write_params(pslot, &[(FW_TMP0 * cells) as u32, (PLANE_EFAR * cells) as u32])?; pslot += 1;
        let p_cp_obs = self.write_params(pslot, &[0, 0, (PLANES * cells) as u32])?; pslot += 1;
        let p_zero_dem = self.write_params(pslot, &[(ACC_DEMAND * cells) as u32, cells as u32, 0])?; pslot += 1;
        let p_zero_dep = self.write_params(pslot, &[(ACC_DEP_E * cells) as u32, ((ACC_PLANES - ACC_DEP_E) * cells) as u32, 0])?;
        let _ = pslot;

        // Bindings
        let b_zero_q = [self.queues.writes(), p_zero_q.reads()];
        let b_build_act = [self.org_meta.reads(), self.queues.writes(), p_base.reads()];
        let b_cp_bar = [self.field_cur.reads(), self.field_next.writes(), p_cp_bar.reads()];
        let b_cp_uv = [self.field_cur.reads(), self.field_next.writes(), p_cp_uv.reads()];
        let b_zero_den = [self.accum.writes(), p_zero_den.reads()];
        let b_zero_sub = [self.subgrid_u32.writes(), p_zero_sub.reads()];
        let b_scat_den = [
            self.queues.reads(),
            self.org_state.reads(),
            self.field_next.reads(),
            self.accum.writes(),
            self.subgrid_u32.writes(),
            p_base.reads(),
        ];
        let b_pres = [
            self.accum.reads(),
            self.subgrid_u32.reads(),
            self.field_next.writes(),
            self.derived.writes(),
            p_base.reads(),
        ];
        let b_cp_tj = [self.field_next.reads(), self.field_cur.writes(), p_cp_tj.reads()];
        let b_fill_hc = [self.hc_head.writes(), p_fill_hc.reads()];
        let b_hc_ins = [
            self.queues.reads(),
            self.org_state.reads(),
            self.hc_head.writes(),
            self.hc_next.writes(),
            p_base.reads(),
        ];
        let b_hc_frc = [
            self.queues.reads(),
            self.org_state.writes(),
            self.hc_head.reads(),
            self.hc_next.reads(),
            p_base.reads(),
        ];
        let b_amb = [self.field_next.writes(), p_base.reads()];

        let diff_bindings: Vec<[Binding; 4]> = diff_passes
            .iter()
            .map(|dp| {
                let src_b = if dp.src_is_cur {
                    self.field_cur.reads()
                } else if dp.src_is_fw {
                    self.fluid_work.reads()
                } else {
                    self.field_next.reads()
                };
                let dst_b = if dp.dst_is_fw {
                    self.fluid_work.writes()
                } else {
                    self.field_next.writes()
                };
                [src_b, self.field_cur.reads(), dst_b, dp.p_buf.reads()]
            })
            .collect();

        let f_diff_b: Vec<[Binding; 4]> = f_diff_p
            .iter()
            .map(|&(dst_is_fw, pb)| {
                if dst_is_fw {
                    [
                        self.field_next.reads(),
                        self.field_cur.reads(),
                        self.fluid_work.writes(),
                        pb.reads(),
                    ]
                } else {
                    [
                        self.fluid_work.reads(),
                        self.field_cur.reads(),
                        self.field_next.writes(),
                        pb.reads(),
                    ]
                }
            })
            .collect();
        let b_cp_fw_uv = [self.fluid_work.reads(), self.field_next.writes(), p_cp_fw_uv.reads()];
        let b_clamp_f = [self.field_next.writes(), p_base.reads()];
        let b_mac = [self.field_next.reads(), self.fluid_work.writes(), p_base.reads()];
        let b_div = [self.field_next.reads(), self.fluid_work.writes(), p_base.reads()];
        let b_rb0 = [self.field_next.reads(), self.fluid_work.writes(), p_rb0.reads()];
        let b_rb1 = [self.field_next.reads(), self.fluid_work.writes(), p_rb1.reads()];
        let b_proj = [self.field_next.reads(), self.fluid_work.writes(), p_base.reads()];
        let b_rec = [self.fluid_work.reads(), self.field_next.writes(), p_base.reads()];
        let b_vort = [self.field_next.reads(), self.derived.writes(), p_base.reads()];
        let b_adv_c = [self.field_next.reads(), self.fluid_work.writes(), p_adv_c.reads()];
        let b_cp_adv_c = [self.fluid_work.reads(), self.field_next.writes(), p_cp_adv_c.reads()];
        let b_adv_m = [self.field_next.reads(), self.fluid_work.writes(), p_adv_m.reads()];
        let b_cp_adv_m = [self.fluid_work.reads(), self.field_next.writes(), p_cp_adv_m.reads()];

        let b_blur_0 = [
            self.field_next.reads(),
            self.field_cur.reads(),
            self.fluid_work.writes(),
            p_blur_0.reads(),
        ];
        let b_blur_a = [
            self.field_next.reads(),
            self.field_cur.reads(),
            self.fluid_work.writes(),
            p_blur_a.reads(),
        ];
        let b_blur_b = [
            self.fluid_work.reads(),
            self.field_cur.reads(),
            self.field_next.writes(),
            p_blur_b.reads(),
        ];
        let b_cp_obs = [self.field_next.reads(), self.obs_field.writes(), p_cp_obs.reads()];

        let b_sense = [
            self.queues.writes(),
            self.org_meta.writes(),
            self.org_state.writes(),
            self.org_obs.writes(),
            self.obs_field.reads(),
            self.derived.reads(),
            self.subgrid_u32.reads(),
            p_base.reads(),
        ];
        let b_mlp = [
            self.queues.reads(),
            self.org_meta.writes(),
            self.org_state.writes(),
            self.org_obs.reads(),
            self.org_held_raw.writes(),
            self.weights_u32.reads(),
            p_base.reads(),
        ];
        let b_zero_dem = [self.accum.writes(), p_zero_dem.reads()];
        let b_scat_dem = [
            self.queues.reads(),
            self.org_state.writes(),
            self.org_held_raw.reads(),
            self.org_obs.reads(),
            self.obs_field.reads(),
            self.accum.writes(),
            p_base.reads(),
        ];
        let b_uptake = [
            self.obs_field.reads(),
            self.field_next.writes(),
            self.accum.writes(),
            p_base.reads(),
        ];
        let b_zero_dep = [self.accum.writes(), p_zero_dep.reads()];
        let b_settle = [
            self.queues.writes(),
            self.org_meta.writes(),
            self.org_state.writes(),
            self.org_held_raw.reads(),
            self.org_obs.reads(),
            self.obs_field.reads(),
            self.accum.writes(),
            self.birth_reqs.writes(),
            p_base.reads(),
        ];
        let b_apply_dep = [self.accum.reads(), self.field_next.writes(), p_base.reads()];
        let b_births = [
            self.queues.reads(),
            self.birth_reqs.reads(),
            self.org_meta.writes(),
            self.org_state.writes(),
            self.org_held_raw.writes(),
            self.weights_u32.writes(),
            p_base.reads(),
        ];
        let b_reclaim = [self.queues.writes(), p_base.reads()];

        // Encode EVERY V4 phase in ONE single Metal command buffer (ZERO mid-tick CPU stalls!)
        {
            let mut k_all: Vec<Kernel<'_>> = Vec::with_capacity(diff_passes.len() + 96);
            k_all.push(Kernel { pipeline: &self.pipes.zero_u32, bindings: &b_zero_q, grid: grid_1d(4) });
            k_all.push(Kernel { pipeline: &self.pipes.build_active, bindings: &b_build_act, grid: grid_1d(cap) });
            k_all.push(Kernel { pipeline: &self.pipes.copy_f32, bindings: &b_cp_bar, grid: grid_1d(cells) });
            k_all.push(Kernel { pipeline: &self.pipes.copy_f32, bindings: &b_cp_uv, grid: grid_1d(2 * cells) });

            // Phase 1a: 1x rho + selective rho_tj + 2x TSC subgrid (or Option B hard-core spatial hash)
            k_all.push(Kernel { pipeline: &self.pipes.zero_u32, bindings: &b_zero_den, grid: grid_1d(2 * cells) });
            if subgrid_mode {
                k_all.push(Kernel { pipeline: &self.pipes.zero_u32, bindings: &b_zero_sub, grid: grid_1d(sub_cells) });
            }
            k_all.push(Kernel { pipeline: &self.pipes.scatter_densities, bindings: &b_scat_den, grid: grid_1d(cap) });
            k_all.push(Kernel { pipeline: &self.pipes.density_and_pressure, bindings: &b_pres, grid: grid_1d(cells) });
            // Copy selective `rho_tj` into `field_cur[PLANE_TJ_DENSITY]` so diffusion reads it cleanly
            k_all.push(Kernel { pipeline: &self.pipes.copy_f32, bindings: &b_cp_tj, grid: grid_1d(cells) });
            if hard_core_mode {
                k_all.push(Kernel { pipeline: &self.pipes.zero_u32, bindings: &b_fill_hc, grid: grid_1d(hc_cells) });
                k_all.push(Kernel { pipeline: &self.pipes.hc_insert, bindings: &b_hc_ins, grid: grid_1d(cap) });
                k_all.push(Kernel { pipeline: &self.pipes.hc_force, bindings: &b_hc_frc, grid: grid_1d(cap) });
            }

            // Phase 1b: Diffusion & decay (conserved + morphogens + protease) + shaded ambient sunlight
            for (dp, b) in diff_passes.iter().zip(diff_bindings.iter()) {
                k_all.push(Kernel { pipeline: &self.pipes.diffuse_planes, bindings: b, grid: grid_1d(dp.count) });
            }
            k_all.push(Kernel { pipeline: &self.pipes.ambient, bindings: &b_amb, grid: grid_1d(cells) });

            // Viscous fluid & flux-conservative upwind advection
            if fluid_enabled {
                for b in &f_diff_b {
                    k_all.push(Kernel { pipeline: &self.pipes.diffuse_planes, bindings: b, grid: grid_1d(2 * cells) });
                }
                if f_subs % 2 == 1 {
                    k_all.push(Kernel { pipeline: &self.pipes.copy_f32, bindings: &b_cp_fw_uv, grid: grid_1d(2 * cells) });
                }
                k_all.push(Kernel { pipeline: &self.pipes.clamp_fluid, bindings: &b_clamp_f, grid: grid_1d(cells) });
                if self.v4.fluid.projection_sweeps > 0 {
                    k_all.push(Kernel { pipeline: &self.pipes.fluid_mac_faces, bindings: &b_mac, grid: grid_1d(cells) });
                    k_all.push(Kernel { pipeline: &self.pipes.fluid_div, bindings: &b_div, grid: grid_1d(cells) });
                    for _ in 0..self.v4.fluid.projection_sweeps {
                        k_all.push(Kernel { pipeline: &self.pipes.fluid_rbgs, bindings: &b_rb0, grid: grid_1d(cells) });
                        k_all.push(Kernel { pipeline: &self.pipes.fluid_rbgs, bindings: &b_rb1, grid: grid_1d(cells) });
                    }
                    k_all.push(Kernel { pipeline: &self.pipes.fluid_project_faces, bindings: &b_proj, grid: grid_1d(cells) });
                    k_all.push(Kernel { pipeline: &self.pipes.fluid_reconstruct, bindings: &b_rec, grid: grid_1d(cells) });
                }
                k_all.push(Kernel { pipeline: &self.pipes.vorticity, bindings: &b_vort, grid: grid_1d(cells) });
                if self.v4.fluid.advect_conserved {
                    for _ in 0..adv_subs {
                        k_all.push(Kernel { pipeline: &self.pipes.upwind_advect, bindings: &b_adv_c, grid: grid_1d(9 * cells) });
                        k_all.push(Kernel { pipeline: &self.pipes.copy_f32, bindings: &b_cp_adv_c, grid: grid_1d(9 * cells) });
                    }
                }
                if self.v4.fluid.advect_morphogens && adv_m_count > 0 {
                    for _ in 0..adv_subs {
                        k_all.push(Kernel { pipeline: &self.pipes.upwind_advect, bindings: &b_adv_m, grid: grid_1d(adv_m_count * cells) });
                        k_all.push(Kernel { pipeline: &self.pipes.copy_f32, bindings: &b_cp_adv_m, grid: grid_1d(adv_m_count * cells) });
                    }
                }
            } else {
                k_all.push(Kernel { pipeline: &self.pipes.clamp_fluid, bindings: &b_clamp_f, grid: grid_1d(cells) });
                k_all.push(Kernel { pipeline: &self.pipes.vorticity, bindings: &b_vort, grid: grid_1d(cells) });
            }

            // 4-pass barrier-masked e_far (Plane 23) + immutable obs_field snapshot (zero buffer alias!)
            k_all.push(Kernel { pipeline: &self.pipes.blur_efar, bindings: &b_blur_0, grid: grid_1d(cells) });
            k_all.push(Kernel { pipeline: &self.pipes.blur_efar, bindings: &b_blur_b, grid: grid_1d(cells) });
            k_all.push(Kernel { pipeline: &self.pipes.blur_efar, bindings: &b_blur_a, grid: grid_1d(cells) });
            k_all.push(Kernel { pipeline: &self.pipes.blur_efar, bindings: &b_blur_b, grid: grid_1d(cells) });
            k_all.push(Kernel { pipeline: &self.pipes.copy_f32, bindings: &b_cp_obs, grid: grid_1d(PLANES * cells) });

            // Phase 2: 128-input SO(2) Geometric Retina + 2-layer Simdgroup F16 Brain + Demand Scatter
            k_all.push(Kernel { pipeline: &self.pipes.sense_active, bindings: &b_sense, grid: grid_1d(cap) });
            k_all.push(Kernel { pipeline: &self.pipes.mlp_simdgroup, bindings: &b_mlp, grid: grid_simd(cap) });
            k_all.push(Kernel { pipeline: &self.pipes.zero_u32, bindings: &b_zero_dem, grid: grid_1d(cells) });
            k_all.push(Kernel { pipeline: &self.pipes.scatter_demand, bindings: &b_scat_dem, grid: grid_1d(cap) });

            // Phase 3 + 4 + 5: Uptake Debit + Settle + Deposits/Clearing/Cone + Births + Reclaim
            k_all.push(Kernel { pipeline: &self.pipes.uptake_debit, bindings: &b_uptake, grid: grid_1d(cells) });
            k_all.push(Kernel { pipeline: &self.pipes.zero_u32, bindings: &b_zero_dep, grid: grid_1d((ACC_PLANES - ACC_DEP_E) * cells) });
            k_all.push(Kernel { pipeline: &self.pipes.settle_active, bindings: &b_settle, grid: grid_1d(cap) });
            k_all.push(Kernel { pipeline: &self.pipes.apply_deposits_cone, bindings: &b_apply_dep, grid: grid_1d(cells) });
            k_all.push(Kernel { pipeline: &self.pipes.apply_births, bindings: &b_births, grid: grid_simd(self.max_births_tick) });
            k_all.push(Kernel { pipeline: &self.pipes.reclaim_dead, bindings: &b_reclaim, grid: grid_1d(cap) });
            k_all.push(Kernel { pipeline: &self.pipes.finalize_free_top, bindings: &b_reclaim, grid: Grid::linear(1, 1) });

            self.owner.submit_batch(&k_all)?;
        }

        std::mem::swap(&mut self.field_cur, &mut self.field_next);
        self.tick = next_tick;
        Ok(())
    }

    /// Download summary metrics from the GPU on report ticks (does NOT read neural weights!).
    ///
    /// # Errors
    /// [`CoreError`] if GPU readback fails.
    pub fn read_summary(&mut self) -> Result<V4MetalSummary, CoreError> {
        let mut h_q = vec![0_u32; QUEUE_HDR];
        self.owner.read(self.queues, Purpose::Readback)?.read(&mut h_q)?;
        let mut h_field = vec![0.0_f32; PLANES * self.cells];
        self.owner.read(self.field_cur, Purpose::Readback)?.read(&mut h_field)?;
        let mut h_der = vec![0.0_f32; 3 * self.cells];
        self.owner.read(self.derived, Purpose::Readback)?.read(&mut h_der)?;
        let mut h_meta = vec![0_u32; self.cap * ORG_META_STRIDE];
        self.owner.read(self.org_meta, Purpose::Readback)?.read(&mut h_meta)?;
        let mut h_state = vec![0.0_f32; self.cap * ORG_STATE_STRIDE];
        self.owner.read(self.org_state, Purpose::Readback)?.read(&mut h_state)?;

        let mut field_energy = 0.0_f64;
        let mut vort_sq = 0.0_f64;
        let mut fluid_cells = 0_u64;
        let mut morph_mass = 0.0_f64;
        let mut prot_mass = 0.0_f64;
        for idx in 0..self.cells {
            if h_field[PLANE_BARRIER * self.cells + idx] > 0.5 {
                continue;
            }
            fluid_cells += 1;
            field_energy += f64::from(h_field[idx]);
            let v = f64::from(h_der[DER_VORT * self.cells + idx]);
            vort_sq += v * v;
            for k in 0..MORPHOGENS {
                morph_mass += f64::from(h_field[(PLANE_MORPH0 + k) * self.cells + idx]);
            }
            prot_mass += f64::from(h_field[PLANE_PROTEASE * self.cells + idx]);
        }

        let mut pop = 0_u32;
        let mut org_energy = 0.0_f64;
        let mut h_sum = [0.0_f64; REC_LEN];
        let mut h_sq = [0.0_f64; REC_LEN];
        let mut div_sum = 0.0_f64;
        let mut anc_sum = 0.0_f64;
        let mut imm_sum = 0.0_f64;
        let mut tj_sum = 0.0_f64;
        let mut lineages = std::collections::HashSet::<u64>::new();
        for s in 0..self.cap {
            let m = &h_meta[s * ORG_META_STRIDE..(s + 1) * ORG_META_STRIDE];
            if m[0] == 0 {
                continue;
            }
            pop += 1;
            lineages.insert(u64::from(m[3]) | (u64::from(m[4]) << 32));
            let st = &h_state[s * ORG_STATE_STRIDE..(s + 1) * ORG_STATE_STRIDE];
            org_energy += f64::from(st[5]);
            for k in 0..REC_LEN {
                let hv = f64::from(st[24 + k]);
                h_sum[k] += hv;
                h_sq[k] += hv * hv;
            }
            let mut dsq = 0.0_f64;
            for k in 0..MOMENTS {
                let d = f64::from(st[16 + k]) - f64::from(st[8 + k]);
                dsq += d * d;
            }
            div_sum += dsq.sqrt();
            anc_sum += f64::from(st[40]);
            imm_sum += f64::from(st[41]);
            tj_sum += f64::from(st[42]);
        }
        let (epi_var, epi_div, mean_anc, mean_imm, mean_tj) = if pop > 0 {
            let inv_n = 1.0 / f64::from(pop);
            let mut vs = 0.0_f64;
            for k in 0..REC_LEN {
                let mu = h_sum[k] * inv_n;
                vs += (h_sq[k] * inv_n - mu * mu).max(0.0);
            }
            (
                vs / (REC_LEN as f64),
                div_sum * inv_n,
                anc_sum * inv_n,
                imm_sum * inv_n,
                tj_sum * inv_n,
            )
        } else {
            (0.0, 0.0, 0.0, 0.0, 0.0)
        };

        let micro = |lo: usize, hi: usize| -> f64 {
            ((u64::from(h_q[lo]) | (u64::from(h_q[hi]) << 32)) as f64) * 1e-6
        };
        let summary = V4MetalSummary {
            tick: self.tick,
            population: pop,
            births_window: u64::from(h_q[Q_BIRTHS_TOTAL]),
            deaths_window: u64::from(h_q[Q_DEATHS_TOTAL]),
            refused_births_window: u64::from(h_q[Q_REFUSED]),
            signaling_window: micro(Q_SIG_LO, Q_SIG_HI),
            remodeling_window: micro(Q_REM_LO, Q_REM_HI),
            lytic_released_window: micro(Q_LYT_LO, Q_LYT_HI),
            field_energy,
            organism_energy: org_energy,
            rms_vorticity: if fluid_cells > 0 {
                (vort_sq / (fluid_cells as f64)).sqrt()
            } else {
                0.0
            },
            total_morphogen_mass: morph_mass,
            total_protease_mass: prot_mass,
            distinct_lineages: lineages.len() as u32,
            epigenetic_variance: epi_var,
            epigenetic_chemistry_divergence: epi_div,
            mean_anchor: mean_anc,
            mean_immunity: mean_imm,
            mean_tight_junction: mean_tj,
        };
        self.reset_window_counters()?;
        Ok(summary)
    }

    /// Download a lightweight render snapshot without reading neural weights (`INV-09`).
    ///
    /// # Errors
    /// [`CoreError`] if GPU readback fails.
    pub fn download_render_snapshot(&self) -> Result<V4MetalRenderSnapshot, CoreError> {
        let mut h_field = vec![0.0_f32; PLANES * self.cells];
        self.owner.read(self.field_cur, Purpose::Readback)?.read(&mut h_field)?;
        let mut h_der = vec![0.0_f32; 3 * self.cells];
        self.owner.read(self.derived, Purpose::Readback)?.read(&mut h_der)?;
        let mut h_meta = vec![0_u32; self.cap * ORG_META_STRIDE];
        self.owner.read(self.org_meta, Purpose::Readback)?.read(&mut h_meta)?;
        let mut h_state = vec![0.0_f32; self.cap * ORG_STATE_STRIDE];
        self.owner.read(self.org_state, Purpose::Readback)?.read(&mut h_state)?;

        let mut organisms = Vec::new();
        for s in 0..self.cap {
            let m = &h_meta[s * ORG_META_STRIDE..(s + 1) * ORG_META_STRIDE];
            if m[0] == 0 {
                continue;
            }
            let st = &h_state[s * ORG_STATE_STRIDE..(s + 1) * ORG_STATE_STRIDE];
            let mut affinity_base = [0.0_f32; MOMENTS];
            affinity_base.copy_from_slice(&st[8..16]);
            let mut expressed_affinity = [0.0_f32; MOMENTS];
            expressed_affinity.copy_from_slice(&st[16..24]);
            let mut recurrent_state = [0.0_f32; REC_LEN];
            recurrent_state.copy_from_slice(&st[24..32]);
            organisms.push(V4MetalRenderOrganism {
                id: u64::from(m[1]) | (u64::from(m[2]) << 32),
                position: [st[0], st[1]],
                velocity: [st[2], st[3]],
                heading: st[4],
                energy: st[5],
                affinity_base,
                expressed_affinity,
                recurrent_state,
                lineage: u64::from(m[3]) | (u64::from(m[4]) << 32),
            });
        }
        organisms.sort_unstable_by_key(|o| o.id);
        let pressure = h_der[DER_PRES * self.cells..(DER_PRES + 1) * self.cells].to_vec();
        let vorticity = h_der[DER_VORT * self.cells..(DER_VORT + 1) * self.cells].to_vec();
        Ok(V4MetalRenderSnapshot {
            tick: self.tick,
            field: h_field,
            pressure,
            vorticity,
            organisms,
        })
    }

    /// Download the complete committed GPU state for Checkpoint v5 export or Gate G4 parity.
    ///
    /// # Errors
    /// [`CoreError`] if GPU readback fails.
    pub fn download_snapshot(&self) -> Result<V4MetalSnapshot, CoreError> {
        let mut h_q = vec![0_u32; QUEUE_HDR];
        self.owner.read(self.queues, Purpose::Checkpointing)?.read(&mut h_q)?;
        let mut h_field = vec![0.0_f32; PLANES * self.cells];
        self.owner.read(self.field_cur, Purpose::Checkpointing)?.read(&mut h_field)?;
        let mut h_der = vec![0.0_f32; 3 * self.cells];
        self.owner.read(self.derived, Purpose::Checkpointing)?.read(&mut h_der)?;
        let mut h_meta = vec![0_u32; self.cap * ORG_META_STRIDE];
        self.owner.read(self.org_meta, Purpose::Checkpointing)?.read(&mut h_meta)?;
        let mut h_state = vec![0.0_f32; self.cap * ORG_STATE_STRIDE];
        self.owner.read(self.org_state, Purpose::Checkpointing)?.read(&mut h_state)?;
        let mut h_held = vec![0.0_f32; self.cap * RAW_OUT_LEN];
        self.owner.read(self.org_held_raw, Purpose::Checkpointing)?.read(&mut h_held)?;
        let weight_words = self.total_params / 2;
        let mut h_weights = vec![0_u32; self.cap * weight_words];
        self.owner.read(self.weights_u32, Purpose::Checkpointing)?.read(&mut h_weights)?;

        let next_org_id = u64::from(h_q[Q_NEXT_ID_LO]) | (u64::from(h_q[Q_NEXT_ID_HI]) << 32);
        let mut organisms = Vec::new();
        for s in 0..self.cap {
            let m = &h_meta[s * ORG_META_STRIDE..(s + 1) * ORG_META_STRIDE];
            if m[0] == 0 {
                continue;
            }
            let st = &h_state[s * ORG_STATE_STRIDE..(s + 1) * ORG_STATE_STRIDE];
            let mut held_raw = [0.0_f32; RAW_OUT_LEN];
            held_raw.copy_from_slice(&h_held[s * RAW_OUT_LEN..(s + 1) * RAW_OUT_LEN]);
            let mut rec = [0.0_f32; REC_LEN];
            rec.copy_from_slice(&st[24..32]);
            let mut epi_kick = [0.0_f32; REC_LEN];
            epi_kick.copy_from_slice(&st[32..40]);
            let mut affinity_base = [0.0_f64; MOMENTS];
            let mut expressed_affinity = [0.0_f64; MOMENTS];
            for k in 0..MOMENTS {
                affinity_base[k] = f64::from(st[8 + k]);
                expressed_affinity[k] = f64::from(st[16 + k]);
            }
            let mut weights_f16 = Vec::with_capacity(self.total_params);
            for &word in &h_weights[s * weight_words..(s + 1) * weight_words] {
                weights_f16.push(F16::from_bits((word & 0xffff) as u16));
                weights_f16.push(F16::from_bits((word >> 16) as u16));
            }
            organisms.push(V4MetalOrganism {
                id: u64::from(m[1]) | (u64::from(m[2]) << 32),
                lineage: u64::from(m[3]) | (u64::from(m[4]) << 32),
                generation: m[5],
                birth_tick: u64::from(m[6]) | (u64::from(m[7]) << 32),
                cooldown_until: u64::from(m[8]) | (u64::from(m[9]) << 32),
                phase: m[10],
                held_valid: m[11] != 0,
                position: [f64::from(st[0]), f64::from(st[1])],
                velocity: [f64::from(st[2]), f64::from(st[3])],
                heading: f64::from(st[4]),
                energy: f64::from(st[5]),
                recent_energy_delta: f64::from(st[6]),
                held_raw,
                recurrent_state: rec,
                affinity_base,
                expressed_affinity,
                epigenetic_kick_dir: epi_kick,
                prev_anchor: st[40],
                prev_immunity: st[41],
                prev_tj: st[42],
                weights_f16,
            });
        }
        organisms.sort_by_key(|o| o.id);

        let pressure = h_der[DER_PRES * self.cells..(DER_PRES + 1) * self.cells].to_vec();
        let vorticity = h_der[DER_VORT * self.cells..(DER_VORT + 1) * self.cells].to_vec();
        Ok(V4MetalSnapshot {
            tick: self.tick,
            next_organism_id: next_org_id,
            field: h_field,
            pressure,
            vorticity,
            organisms,
        })
    }
}
