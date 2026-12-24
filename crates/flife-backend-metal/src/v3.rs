//! 100% GPU-resident Apple Silicon Metal engine for `field-ecology-v3` (`V3-09`).
//!
//! Keeps the entire 21-plane field, derived grids, organism SoA state, `O(1)`
//! free-list queues, and independent per-organism F16 neural weight bank
//! resident on the Metal device across ticks via [`DeviceOwner`] (`#![forbid(unsafe_code)]`).
//!
//! Explicitly returns [`CoreError::MissingCapability`] on non-Metal hosts
//! (plan §18.5: never placeholder success).

use flife_core::binary16::F16;
use flife_core::model::{
    V3_FIELD_PLANES, V3_MOMENT_CHANNELS, V3_MORPHOGEN_CHANNELS, V3_RAW_OUTPUT_WIDTH,
    V3_RECURRENT_WIDTH, V3_SKIP_OUTPUT_WIDTH,
};
use flife_core::v3::V3Config;
use flife_core::{CoreError, ValidatedConfig};
use ft_kernel_metal::compute::{Grid, MathMode, Pipeline};

use crate::owner::{Binding, Buffer, DeviceOwner, Kernel, Limits, Purpose, metal};

/// Complete `field-ecology-v3` Metal Shading Language kernel source.
pub const V3_METAL_MSL: &str = include_str!("v3_kernels.metal");

const PLANES: usize = V3_FIELD_PLANES as usize;
const MOMENTS: usize = V3_MOMENT_CHANNELS as usize;
const MORPHOGENS: usize = V3_MORPHOGEN_CHANNELS as usize;
const REC_LEN: usize = V3_RECURRENT_WIDTH as usize;
const RAW_OUT_LEN: usize = V3_RAW_OUTPUT_WIDTH as usize;

const PLANE_ENERGY: usize = 0;
const PLANE_MORPH0: usize = 9;
const PLANE_DENSITY: usize = 17;
const PLANE_UX: usize = 18;
const PLANE_BARRIER: usize = 20;

const DER_EFAR: usize = 0;
const DER_PRES: usize = 1;
const DER_VORT: usize = 2;
const DER_WPROX: usize = 3;

const FW_TMP0: usize = 0;
const ACC_DEMAND: usize = 0;
const ACC_DEP_E: usize = 2;

const ORG_META_STRIDE: usize = 16;
const ORG_STATE_STRIDE: usize = 32;
const ORG_OBS_STRIDE: usize = 88;
const BIRTH_REQ_STRIDE: usize = 24;
const QUEUE_HDR: usize = 16;
const PARAMS_WORDS: usize = 128;

const Q_FREE_TOP: usize = 4;
const Q_NEXT_ID_LO: usize = 5;
const Q_NEXT_ID_HI: usize = 6;
const Q_REFUSED: usize = 7;
const Q_BIRTHS_TOTAL: usize = 8;
const Q_DEATHS_TOTAL: usize = 9;
const Q_SIG_LO: usize = 11;
const Q_SIG_HI: usize = 12;

const P_ARG0: usize = 100;

const THREADS_1D: usize = 256;
const SIMD_WARPS_PER_TG: usize = 4;
const SIMD_THREADS_PER_TG: usize = SIMD_WARPS_PER_TG * 32;

/// Plain-data organism row transferred on initial upload and explicit host readback.
#[derive(Debug, Clone)]
pub struct V3MetalOrganism {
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
    /// Held raw controller outputs (`52`).
    pub held_raw: [f32; RAW_OUT_LEN],
    /// Recurrent epigenetic state (`8`).
    pub recurrent_state: [f32; REC_LEN],
    /// Unit 8D conserved chemical affinity.
    pub affinity: [f64; MOMENTS],
    /// Unit 8D asymmetric division kick direction.
    pub epigenetic_kick_dir: [f32; REC_LEN],
    /// Packed F16 independent controller weights.
    pub weights_f16: Vec<F16>,
}

/// Summary telemetry snapshot downloaded cleanly on report ticks.
#[derive(Debug, Clone, Copy, Default)]
pub struct V3MetalSummary {
    /// Current committed tick.
    pub tick: u64,
    /// Live organism count.
    pub population: u32,
    /// Births committed since last counter clear.
    pub births_window: u64,
    /// Deaths committed since last counter clear.
    pub deaths_window: u64,
    /// Capacity-refused birth attempts since last counter clear.
    pub refused_births_window: u64,
    /// Paid `Flow::Signaling` dissipation since last counter clear.
    pub signaling_window: f64,
    /// Total conserved field energy.
    pub field_energy: f64,
    /// Total live organism energy.
    pub organism_energy: f64,
    /// RMS fluid vorticity across fluid cells.
    pub rms_vorticity: f64,
    /// Total morphogen mass across all 8 channels.
    pub total_morphogen_mass: f64,
    /// Distinct surviving ancestral lineages.
    pub distinct_lineages: u32,
    /// Mean epigenetic variance across live population.
    pub epigenetic_variance: f64,
}

/// Lightweight organism projection read back for rendering without touching neural weights.
#[derive(Debug, Clone)]
pub struct V3MetalRenderOrganism {
    /// Stable monotonic organism identity (`INV-07`).
    pub id: u64,
    /// Mitotic generation count.
    pub generation: u32,
    /// Integer age in ticks.
    pub age_ticks: u32,
    /// Position `(x, y)` in world coordinates.
    pub position: [f32; 2],
    /// Velocity `(vx, vy)` in world units/s.
    pub velocity: [f32; 2],
    /// Body heading angle in radians.
    pub heading: f32,
    /// Internal energy.
    pub energy: f32,
    /// Genetic affinity vector (8 channels).
    pub affinity: [f32; MOMENTS],
    /// Epigenetic recurrent memory (8 channels).
    pub recurrent_state: [f32; REC_LEN],
    /// Stable lineage ID.
    pub lineage: u64,
}

/// Lightweight render snapshot downloaded without reading multi-GB neural weights.
#[derive(Debug, Clone)]
pub struct V3MetalRenderSnapshot {
    /// Committed tick.
    pub tick: u64,
    /// 21-plane planar field (`21 * cells`).
    pub field: Vec<f32>,
    /// Derived steric pressure (`cells`).
    pub pressure: Vec<f32>,
    /// Derived vorticity (`cells`).
    pub vorticity: Vec<f32>,
    /// Live organism render rows.
    pub organisms: Vec<V3MetalRenderOrganism>,
}

/// Full downloaded state for Checkpoint v4 export, `V3RenderEpoch`, or Gate G4 parity.
#[derive(Debug, Clone)]
pub struct V3MetalSnapshot {
    /// Committed simulation tick.
    pub tick: u64,
    /// Next monotonic organism id.
    pub next_organism_id: u64,
    /// 21-plane planar field (`21 * cells`).
    pub field: Vec<f32>,
    /// Derived steric pressure (`cells`).
    pub pressure: Vec<f32>,
    /// Derived vorticity (`cells`).
    pub vorticity: Vec<f32>,
    /// Live organisms sorted by ascending `id`.
    pub organisms: Vec<V3MetalOrganism>,
}

struct Pipelines {
    zero_u32: Pipeline,
    copy_f32: Pipeline,
    build_active: Pipeline,
    diffuse_planes: Pipeline,
    ambient: Pipeline,
    blur_efar: Pipeline,
    wall_prox: Pipeline,
    scatter_density: Pipeline,
    density_and_pressure: Pipeline,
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

/// 100% GPU-resident Apple Silicon Metal `field-ecology-v3` engine (`V3-09`).
pub struct MetalV3Engine {
    owner: DeviceOwner,
    pipes: Pipelines,
    config: ValidatedConfig,
    v3: V3Config,
    cells: usize,
    cap: usize,
    max_births_tick: usize,
    total_params: usize,
    tick: u64,
    base_params: [u32; PARAMS_WORDS],
    // Small pool of 128-word dispatch parameter buffers so batched kernels hold distinct transient args
    param_pool: Vec<Buffer<u32>>,
    // GPU-resident state buffers
    field_cur: Buffer<f32>,
    field_next: Buffer<f32>,
    obs_field: Buffer<f32>,
    derived: Buffer<f32>,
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

impl MetalV3Engine {
    /// Open Metal on this host and upload an initial `field-ecology-v3` state.
    ///
    /// # Errors
    /// [`CoreError::MissingCapability`] if Metal is unavailable on this host, or
    /// [`CoreError`] on invalid configuration, allocation failure, or shader compile failure.
    pub fn new(
        config: ValidatedConfig,
        initial_tick: u64,
        next_organism_id: u64,
        initial_field: &[f32],
        initial_organisms: &[V3MetalOrganism],
    ) -> Result<Self, CoreError> {
        let Some(v3) = config.config().v3.clone() else {
            return Err(CoreError::InvalidConfig(vec![flife_core::ConfigIssue {
                path: "model".to_owned(),
                problem: "MetalV3Engine requires a field-ecology-v3* configuration".to_owned(),
            }]));
        };
        let owner = DeviceOwner::open(Limits::UNBOUNDED)?;
        let library = owner.library(V3_METAL_MSL, MathMode::Safe)?;
        let pipe = |name: &str| library.pipeline(name).map_err(metal);
        let pipes = Pipelines {
            zero_u32: pipe("v3_zero_u32")?,
            copy_f32: pipe("v3_copy_f32")?,
            build_active: pipe("v3_build_active")?,
            diffuse_planes: pipe("v3_diffuse_planes")?,
            ambient: pipe("v3_ambient")?,
            blur_efar: pipe("v3_blur_efar")?,
            wall_prox: pipe("v3_wall_prox")?,
            scatter_density: pipe("v3_scatter_density")?,
            density_and_pressure: pipe("v3_density_and_pressure")?,
            clamp_fluid: pipe("v3_clamp_fluid")?,
            fluid_mac_faces: pipe("v3_fluid_mac_faces")?,
            fluid_div: pipe("v3_fluid_div")?,
            fluid_rbgs: pipe("v3_fluid_rbgs")?,
            fluid_project_faces: pipe("v3_fluid_project_faces")?,
            fluid_reconstruct: pipe("v3_fluid_reconstruct")?,
            vorticity: pipe("v3_vorticity")?,
            upwind_advect: pipe("v3_upwind_advect")?,
            sense_active: pipe("v3_sense_active")?,
            mlp_simdgroup: pipe("v3_mlp_simdgroup")?,
            scatter_demand: pipe("v3_scatter_demand")?,
            uptake_debit: pipe("v3_uptake_debit")?,
            settle_active: pipe("v3_settle_active")?,
            apply_deposits_cone: pipe("v3_apply_deposits_cone")?,
            apply_births: pipe("v3_apply_births")?,
            reclaim_dead: pipe("v3_reclaim_dead")?,
            finalize_free_top: pipe("v3_finalize_free_top")?,
        };

        let cfg = config.config();
        let gx = cfg.world.grid_width as usize;
        let gy = cfg.world.grid_height as usize;
        let cells = gx.checked_mul(gy).ok_or(CoreError::Overflow {
            quantity: "metal v3 grid cells",
        })?;
        if initial_field.len() != PLANES * cells {
            return Err(CoreError::LayoutMismatch {
                buffer: "metal v3 initial field",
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
        let hidden = cfg.controller.hidden_widths.first().copied().unwrap_or(24) as usize;
        let skip_out = if v3.control.skip_enabled {
            V3_SKIP_OUTPUT_WIDTH as usize
        } else {
            0
        };
        let b0_off = hidden * 64;
        let w1_off = b0_off + hidden;
        let b1_off = w1_off + RAW_OUT_LEN * hidden;
        let wsk_off = b1_off + RAW_OUT_LEN;
        let total_params = wsk_off + skip_out * 64;
        if !total_params.is_multiple_of(2) {
            return Err(CoreError::LayoutMismatch {
                buffer: "metal v3 weights",
                detail: format!("total_params ({total_params}) must be even for half2 packing"),
            });
        }
        let weight_words_per_org = total_params / 2;

        let dt = config.report().timestep.seconds_per_tick();
        let hx = cfg.world.width / f64::from(cfg.world.grid_width);
        let hy = cfg.world.height / f64::from(cfg.world.grid_height);
        let (drag_decay, drag_force_coeff) = if cfg.chemistry.drag_per_second > 0.0 {
            let gd = cfg.chemistry.drag_per_second * dt;
            ((-gd).exp(), -(-gd).exp_m1() / cfg.chemistry.drag_per_second)
        } else {
            (1.0, dt)
        };
        let cooldown_ticks = config.report().cooldown_ticks.get();

        let variant: u32 = match cfg.model.as_str() {
            "field-ecology-v3-chemistry-only" => 1,
            "field-ecology-v3-fixed-controller" => 2,
            "field-ecology-v3-fresh-offspring" => 3,
            _ => 0,
        };
        let mut flags = 0_u32;
        if v3.morphogens.enabled {
            flags |= 1 << 0;
        }
        if v3.ambient.enabled {
            flags |= 1 << 1;
        }
        if v3.environment.enabled {
            flags |= 1 << 2;
        }
        if v3.pressure.enabled {
            flags |= 1 << 3;
        }
        if v3.fluid.enabled {
            flags |= 1 << 4;
        }
        if v3.fluid.advect_conserved {
            flags |= 1 << 5;
        }
        if v3.fluid.advect_morphogens {
            flags |= 1 << 6;
        }
        if v3.control.recurrent_enabled {
            flags |= 1 << 7;
        }
        if v3.control.oriented_budding {
            flags |= 1 << 8;
        }
        if v3.trophics.lysis_enabled {
            flags |= 1 << 9;
        }
        if v3.morphogens.sensing_mode == "weber-fechner" {
            flags |= 1 << 10;
        }
        if v3.trophics.strict_trophics {
            flags |= 1 << 11;
        }

        let amb_mode: u32 = match v3.ambient.chemical_mode.as_str() {
            "neutral" => 0,
            "bands" => 1,
            "uniform-axis" => 3,
            _ => 2,
        };
        let pres_eos: u32 = match v3.pressure.eos_mode.as_str() {
            "linear" => 1,
            "cubic" => 3,
            _ => 2,
        };
        let lysis_mode: u32 = match v3.trophics.lysis_mode.as_str() {
            "symplectic" => 1,
            "forward-kin" => 2,
            _ => 0,
        };

        let mut base_params = [0_u32; PARAMS_WORDS];
        base_params[0] = gx as u32;
        base_params[1] = gy as u32;
        base_params[2] = cap as u32;
        base_params[3] = max_births_tick as u32;
        base_params[4] = variant;
        base_params[5] = hidden as u32;
        base_params[6] = cfg.controller.evaluation_interval_ticks;
        base_params[7] = total_params as u32;
        base_params[8] = b0_off as u32;
        base_params[9] = w1_off as u32;
        base_params[10] = b1_off as u32;
        base_params[11] = wsk_off as u32;
        base_params[12] = skip_out as u32;
        base_params[13] = flags;
        base_params[14] = amb_mode;
        base_params[15] = pres_eos;
        set_u64(&mut base_params, 16, cfg.seed);
        set_u64(&mut base_params, 18, initial_tick);
        set_u64(&mut base_params, 20, initial_tick.saturating_add(1));
        set_u64(&mut base_params, 22, cooldown_ticks);

        set_f32(&mut base_params, 24, cfg.world.width);
        set_f32(&mut base_params, 25, cfg.world.height);
        set_f32(&mut base_params, 26, hx);
        set_f32(&mut base_params, 27, hy);
        set_f32(&mut base_params, 28, dt);
        set_f32(
            &mut base_params,
            29,
            cfg.chemistry.uptake_capacity_per_second,
        );
        set_f32(
            &mut base_params,
            30,
            cfg.chemistry.uptake_half_saturation_density,
        );
        set_f32(&mut base_params, 31, cfg.chemistry.maximum_efficiency);
        set_f32(&mut base_params, 32, cfg.chemistry.toxicity_sensitivity);
        set_f32(&mut base_params, 33, cfg.chemistry.maximum_acceleration);
        set_f32(&mut base_params, 34, cfg.chemistry.maximum_speed);
        set_f32(&mut base_params, 35, drag_decay);
        set_f32(&mut base_params, 36, drag_force_coeff);
        set_f32(&mut base_params, 37, cfg.costs.basal_energy_per_second);
        set_f32(
            &mut base_params,
            38,
            cfg.costs.sensor_energy_per_second_at_unit_scale,
        );
        set_f32(
            &mut base_params,
            39,
            cfg.costs.neural_energy_per_parameter_evaluation,
        );
        set_f32(
            &mut base_params,
            40,
            cfg.costs.motion_energy_per_speed_squared_second,
        );
        set_f32(&mut base_params, 41, cfg.costs.birth_energy);
        set_f32(
            &mut base_params,
            42,
            cfg.emission.maximum_fractional_rate_per_second,
        );
        set_f32(&mut base_params, 43, cfg.emission.gate_threshold);
        set_f32(&mut base_params, 44, cfg.emission.direction_zero_threshold);
        set_f32(&mut base_params, 45, cfg.emission.transfer_efficiency);
        set_f32(
            &mut base_params,
            46,
            cfg.reproduction.maximum_attempt_rate_per_second,
        );
        set_f32(
            &mut base_params,
            47,
            cfg.reproduction.minimum_parent_energy_before_attempt,
        );
        set_f32(
            &mut base_params,
            48,
            cfg.reproduction.minimum_parent_energy_after_split,
        );
        set_f32(&mut base_params, 49, cfg.reproduction.minimum_child_energy);
        set_f32(
            &mut base_params,
            50,
            cfg.reproduction.minimum_child_fraction,
        );
        set_f32(
            &mut base_params,
            51,
            cfg.reproduction.maximum_child_fraction,
        );
        set_f32(&mut base_params, 52, cfg.sensors.energy_density_scale);
        set_f32(
            &mut base_params,
            53,
            cfg.sensors.composition_energy_floor_density,
        );
        set_f32(
            &mut base_params,
            54,
            cfg.sensors.gradient_length_scale_world_units,
        );
        set_f32(&mut base_params, 55, cfg.sensors.internal_energy_scale);
        set_f32(&mut base_params, 56, cfg.sensors.age_scale_seconds);
        set_f32(&mut base_params, 57, cfg.sensors.velocity_scale);
        set_f32(
            &mut base_params,
            58,
            cfg.sensors.energy_change_scale_per_second,
        );
        set_f32(&mut base_params, 59, cfg.mutation.weight_probability);
        set_f32(&mut base_params, 60, cfg.mutation.weight_standard_deviation);
        set_f32(&mut base_params, 61, v3.morphogens.secretion_cost_per_unit);
        set_f32(
            &mut base_params,
            62,
            v3.morphogens.max_secretion_rate_per_second,
        );
        set_f32(&mut base_params, 63, v3.morphogens.sensing_scale);
        set_f32(&mut base_params, 64, v3.morphogens.gradient_length_scale);
        set_f32(&mut base_params, 65, v3.ambient.power_per_area);
        set_f32(&mut base_params, 66, v3.ambient.spatial_gradient_y);
        set_f32(&mut base_params, 67, v3.ambient.wave_amplitude);
        set_f32(&mut base_params, 68, v3.ambient.wave_period_seconds);
        set_f32(&mut base_params, 69, v3.ambient.chemical_purity);
        set_f32(&mut base_params, 70, v3.environment.wall_restitution);
        set_f32(&mut base_params, 71, v3.environment.gravity_x);
        set_f32(&mut base_params, 72, v3.environment.gravity_y);
        set_f32(&mut base_params, 73, v3.pressure.stiffness_kappa);
        set_f32(&mut base_params, 74, v3.pressure.rest_density);
        set_f32(&mut base_params, 75, v3.pressure.max_pressure);
        set_f32(&mut base_params, 76, v3.pressure.force_gain);
        set_f32(&mut base_params, 77, v3.pressure.density_sensing_scale);
        set_f32(&mut base_params, 78, v3.fluid.reaction_coupling);
        set_f32(&mut base_params, 79, v3.fluid.max_speed);
        set_f32(&mut base_params, 80, v3.fluid.vorticity_turn_coupling);
        set_f32(&mut base_params, 81, v3.control.nutrient_chemotaxis_gain);
        set_f32(&mut base_params, 82, v3.control.morphogen_chemotaxis_gain);
        set_f32(&mut base_params, 83, v3.control.thrust_gain);
        set_f32(&mut base_params, 84, v3.control.turn_rate_limit);
        set_f32(&mut base_params, 85, v3.control.epigenetic_gate_bias);
        set_f32(&mut base_params, 86, v3.control.asymmetric_division_kick);
        set_f32(&mut base_params, 87, v3.control.budding_offset_radius);
        set_f32(&mut base_params, 88, v3.control.uptake_throttle_floor);
        set_f32(
            &mut base_params,
            89,
            v3.mutation.correlated_neuron_probability,
        );
        set_f32(
            &mut base_params,
            90,
            v3.mutation.correlated_channel_probability,
        );
        set_f32(&mut base_params, 91, v3.mutation.skip_reflex_probability);
        set_f32(&mut base_params, 92, v3.mutation.correlated_std);
        set_f32(&mut base_params, 93, v3.mutation.chemistry_mutation_std);
        set_f32(
            &mut base_params,
            94,
            v3.mutation.epigenetic_bias_mutation_std,
        );
        set_f32(&mut base_params, 95, v3.trophics.lysis_rate_per_second);
        set_f32(&mut base_params, 96, v3.trophics.lysis_efficiency);
        set_f32(&mut base_params, 97, v3.trophics.symplectic_waste_fraction);
        set_f32(&mut base_params, 98, v3.trophics.senescence_scale_seconds);
        set_f32(&mut base_params, 99, v3.trophics.senescence_max_multiplier);
        // Slots 100..108 are transient per-dispatch P_ARG0..P_ARG7; V3.1 persistent params live at 108..117.
        base_params[108] = lysis_mode;
        set_f32(&mut base_params, 109, v3.ambient.canopy_shading);
        set_f32(&mut base_params, 110, v3.pressure.tight_junction_kappa);
        set_f32(
            &mut base_params,
            111,
            v3.mutation.genome_mutation_probability,
        );
        set_f32(
            &mut base_params,
            112,
            v3.mutation.chemistry_mutation_probability,
        );
        let mp = v3.morphogen_channel_params();
        for oct in 0..4 {
            let (d_k, l_k) = mp[oct * 2];
            let len_k = if d_k > 0.0 && l_k > 0.0 {
                (d_k / l_k).sqrt().clamp(0.5, 128.0)
            } else {
                1.0
            };
            set_f32(&mut base_params, 113 + oct, len_k);
        }

        // Allocate GPU buffers
        let field_cur = owner.upload(initial_field)?;
        let field_next = owner.upload(initial_field)?;
        let obs_field = owner.upload(initial_field)?;
        let derived = owner.zeroed::<f32>(4 * cells)?;
        let fluid_work = owner.zeroed::<f32>(13 * cells)?;
        let accum = owner.zeroed::<u32>(21 * cells)?;

        // Pack initial organisms cleanly into SoA host arrays and upload ONCE
        let n_init = initial_organisms.len();
        let mut h_meta = vec![0_u32; cap * ORG_META_STRIDE];
        let mut h_state = vec![0.0_f32; cap * ORG_STATE_STRIDE];
        let mut h_held = vec![0.0_f32; cap * RAW_OUT_LEN];
        let mut h_weights = vec![0_u32; cap * weight_words_per_org];

        for (i, org) in initial_organisms.iter().enumerate() {
            if org.weights_f16.len() != total_params {
                return Err(CoreError::LayoutMismatch {
                    buffer: "metal v3 organism weights",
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
                s[8 + k] = org.affinity[k] as f32;
            }
            s[16..24].copy_from_slice(&org.recurrent_state);
            s[24..32].copy_from_slice(&org.epigenetic_kick_dir);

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

        let mut param_pool = Vec::with_capacity(4);
        for _ in 0..4 {
            param_pool.push(owner.upload(&base_params)?);
        }

        let mut engine = Self {
            owner,
            pipes,
            config,
            v3,
            cells,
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

    /// Metal device name reported by Apple Silicon driver.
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

        let b_copy = [
            self.field_cur.reads(),
            self.derived.writes(),
            p_copy.reads(),
        ];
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

    /// Reset per-window telemetry accumulators (`births`, `deaths`, `refused`, `signaling`).
    ///
    /// # Errors
    /// [`CoreError`] if GPU buffer write fails.
    pub fn reset_window_counters(&mut self) -> Result<(), CoreError> {
        let zeros = [0_u32; 6];
        self.owner.write(self.queues)?.write(Q_REFUSED, &zeros)?;
        Ok(())
    }

    /// Advance the 100% GPU-resident `field-ecology-v3` simulation by ONE complete tick!
    ///
    /// # Errors
    /// [`CoreError`] if any Metal dispatch fails.
    pub fn step_one(&mut self) -> Result<(), CoreError> {
        let cur_tick = self.tick;
        let next_tick = cur_tick.saturating_add(1);
        set_u64(&mut self.base_params, 18, cur_tick);
        set_u64(&mut self.base_params, 20, next_tick);

        let cells = self.cells;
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

        // --- Stage 1: Reset per-tick queue counters, build active list, diffuse all planes, ambient, steric density & pressure ---
        let p_zero_q = self.write_params(0, &[0, 4])?; // Q_ACTIVE, Q_DUE, Q_BIRTH, Q_DEAD
        let p_base = self.write_params(1, &[])?;
        let p_cp_bar = self.write_params(
            2,
            &[
                (PLANE_BARRIER * cells) as u32,
                (PLANE_BARRIER * cells) as u32,
                cells as u32,
            ],
        )?;
        let p_cp_uv = self.write_params(
            3,
            &[
                (PLANE_UX * cells) as u32,
                (PLANE_UX * cells) as u32,
                (2 * cells) as u32,
            ],
        )?;
        let p_zero_dem = self.write_params(4, &[(ACC_DEMAND * cells) as u32, cells as u32])?;
        let p_cp_den = self.write_params(
            5,
            &[
                (PLANE_DENSITY * cells) as u32,
                (PLANE_DENSITY * cells) as u32,
                cells as u32,
            ],
        )?;

        // Build diffusion dispatch descriptors dynamically into param_pool slots >= 6
        let mut pslot = 6_usize;
        struct DiffPass {
            src_is_cur: bool,
            src_is_fw: bool,
            dst_is_fw: bool,
            p_buf: Buffer<u32>,
            count: usize,
        }
        let mut diff_passes: Vec<DiffPass> = Vec::new();

        // Helper to schedule batched diffusion for `n_planes` contiguous planes starting at `plane_start`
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

        // 9 conserved planes (e + m_0..m_7)
        schedule_diffuse(self, PLANE_ENERGY, 9, world_diffusion, world_decay, 1)?;
        // 4 morphogen octaves (2 planes each) or zero
        let morph_enabled = self.v3.morphogens.enabled;
        let morph_params = self.v3.morphogen_channel_params();
        if morph_enabled {
            for oct in 0..4 {
                let ch0 = oct * 2;
                let (d_k, l_k) = morph_params[ch0];
                schedule_diffuse(self, PLANE_MORPH0 + ch0, 2, d_k, l_k, 2)?;
            }
        } else {
            let p_zero_m = self.write_params(
                pslot,
                &[
                    (PLANE_MORPH0 * cells) as u32,
                    (PLANE_MORPH0 * cells) as u32,
                    MORPHOGENS as u32,
                    0,
                    0,
                    0, // decay_factor = 0.0 -> zeroes all 8 morphogen planes cleanly!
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
        // Stage 1b + 2 + 3 + 4 + 5 param slots continue from `pslot` so ALL kernels submit in ONE command buffer!
        let mut pslot2 = pslot;
        let p_base2 = self.write_params(pslot2, &[])?;
        pslot2 += 1;
        let p_rb0 = self.write_params(pslot2, &[0])?;
        pslot2 += 1;
        let p_rb1 = self.write_params(pslot2, &[1])?;
        pslot2 += 1;

        // Viscous fluid diffusion (2 planes)
        let fluid_enabled = self.v3.fluid.enabled;
        let f_subs = if fluid_enabled && self.v3.fluid.viscosity > 0.0 {
            diffusion_substeps(hx, hy, self.v3.fluid.viscosity, dt)
        } else {
            1
        };
        let f_dts = dt / f64::from(f_subs);
        let f_ax = if self.v3.fluid.viscosity > 0.0 {
            (self.v3.fluid.viscosity * f_dts / (hx * hx)) as f32
        } else {
            0.0_f32
        };
        let f_ay = if self.v3.fluid.viscosity > 0.0 {
            (self.v3.fluid.viscosity * f_dts / (hy * hy)) as f32
        } else {
            0.0_f32
        };
        let f_dec = if self.v3.fluid.friction_per_second > 0.0 {
            (-self.v3.fluid.friction_per_second * dt).exp() as f32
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
                    pslot2,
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
                pslot2 += 1;
                f_diff_p.push((dst_is_fw, pb));
            }
        }
        let p_cp_fw_uv = self.write_params(
            pslot2,
            &[
                (FW_TMP0 * cells) as u32,
                (PLANE_UX * cells) as u32,
                (2 * cells) as u32,
            ],
        )?;
        pslot2 += 1;

        let max_c = self.v3.fluid.max_speed * dt * (1.0 / hx + 1.0 / hy);
        let adv_subs = if max_c > 0.80 {
            (max_c / 0.80).ceil().max(1.0) as u32
        } else {
            1
        };
        let adv_dts = (dt / f64::from(adv_subs)) as f32;
        let p_adv_c = self.write_params(pslot2, &[PLANE_ENERGY as u32, 9, adv_dts.to_bits(), 1])?;
        pslot2 += 1;
        let p_cp_adv_c = self.write_params(
            pslot2,
            &[0, (PLANE_ENERGY * cells) as u32, (9 * cells) as u32],
        )?;
        pslot2 += 1;
        let p_adv_m = self.write_params(
            pslot2,
            &[PLANE_MORPH0 as u32, MORPHOGENS as u32, adv_dts.to_bits(), 2],
        )?;
        pslot2 += 1;
        let p_cp_adv_m = self.write_params(
            pslot2,
            &[
                0,
                (PLANE_MORPH0 * cells) as u32,
                (MORPHOGENS * cells) as u32,
            ],
        )?;
        pslot2 += 1;

        let p_cp_efar = self.write_params(
            pslot2,
            &[
                (PLANE_ENERGY * cells) as u32,
                (DER_EFAR * cells) as u32,
                cells as u32,
            ],
        )?;
        pslot2 += 1;
        let p_blur_a = self.write_params(
            pslot2,
            &[(DER_EFAR * cells) as u32, (FW_TMP0 * cells) as u32],
        )?;
        pslot2 += 1;
        let p_blur_b = self.write_params(
            pslot2,
            &[(FW_TMP0 * cells) as u32, (DER_EFAR * cells) as u32],
        )?;
        pslot2 += 1;
        let p_cp_obs = self.write_params(pslot2, &[0, 0, (PLANES * cells) as u32])?;
        pslot2 += 1;
        let p_zero_dem2 =
            self.write_params(pslot2, &[(ACC_DEMAND * cells) as u32, cells as u32])?;
        pslot2 += 1;
        let p_zero_dep =
            self.write_params(pslot2, &[(ACC_DEP_E * cells) as u32, (19 * cells) as u32])?;
        let _ = pslot2;

        // Bindings for ALL phases (1a + 1b + 2 + 3 + 4 + 5)
        let b_zero_q = [self.queues.writes(), p_zero_q.reads()];
        let b_build_act = [self.org_meta.reads(), self.queues.writes(), p_base.reads()];
        let b_cp_bar = [
            self.field_cur.reads(),
            self.field_next.writes(),
            p_cp_bar.reads(),
        ];
        let b_cp_uv = [
            self.field_cur.reads(),
            self.field_next.writes(),
            p_cp_uv.reads(),
        ];
        let b_amb = [self.field_next.writes(), p_base.reads()];
        let b_zero_dem = [self.accum.writes(), p_zero_dem.reads()];
        let b_scat_den = [
            self.queues.reads(),
            self.org_state.reads(),
            self.field_next.reads(),
            self.accum.writes(),
            p_base.reads(),
        ];
        let b_pres = [
            self.accum.reads(),
            self.field_next.writes(),
            self.derived.writes(),
            p_base.reads(),
        ];
        let b_cp_den = [
            self.field_next.reads(),
            self.field_cur.writes(),
            p_cp_den.reads(),
        ];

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
        let b_cp_fw_uv = [
            self.fluid_work.reads(),
            self.field_next.writes(),
            p_cp_fw_uv.reads(),
        ];
        let b_clamp_f = [self.field_next.writes(), p_base2.reads()];
        let b_mac = [
            self.field_next.reads(),
            self.fluid_work.writes(),
            p_base2.reads(),
        ];
        let b_div = [
            self.field_next.reads(),
            self.fluid_work.writes(),
            p_base2.reads(),
        ];
        let b_rb0 = [
            self.field_next.reads(),
            self.fluid_work.writes(),
            p_rb0.reads(),
        ];
        let b_rb1 = [
            self.field_next.reads(),
            self.fluid_work.writes(),
            p_rb1.reads(),
        ];
        let b_proj = [
            self.field_next.reads(),
            self.fluid_work.writes(),
            p_base2.reads(),
        ];
        let b_rec = [
            self.fluid_work.reads(),
            self.field_next.writes(),
            p_base2.reads(),
        ];
        let b_vort = [
            self.field_next.reads(),
            self.derived.writes(),
            p_base2.reads(),
        ];
        let b_adv_c = [
            self.field_next.reads(),
            self.fluid_work.writes(),
            p_adv_c.reads(),
        ];
        let b_cp_adv_c = [
            self.fluid_work.reads(),
            self.field_next.writes(),
            p_cp_adv_c.reads(),
        ];
        let b_adv_m = [
            self.field_next.reads(),
            self.fluid_work.writes(),
            p_adv_m.reads(),
        ];
        let b_cp_adv_m = [
            self.fluid_work.reads(),
            self.field_next.writes(),
            p_cp_adv_m.reads(),
        ];

        let b_cp_efar = [
            self.field_next.reads(),
            self.derived.writes(),
            p_cp_efar.reads(),
        ];
        let b_blur_a = [
            self.derived.reads(),
            self.field_next.reads(),
            self.fluid_work.writes(),
            p_blur_a.reads(),
        ];
        let b_blur_b = [
            self.fluid_work.reads(),
            self.field_next.reads(),
            self.derived.writes(),
            p_blur_b.reads(),
        ];
        let b_cp_obs = [
            self.field_next.reads(),
            self.obs_field.writes(),
            p_cp_obs.reads(),
        ];

        let b_sense = [
            self.queues.writes(),
            self.org_meta.writes(),
            self.org_state.reads(),
            self.org_obs.writes(),
            self.obs_field.reads(),
            self.derived.reads(),
            p_base2.reads(),
        ];
        let b_mlp = [
            self.queues.reads(),
            self.org_meta.writes(),
            self.org_state.writes(),
            self.org_obs.reads(),
            self.org_held_raw.writes(),
            self.weights_u32.reads(),
            p_base2.reads(),
        ];
        let b_zero_dem2 = [self.accum.writes(), p_zero_dem2.reads()];
        let b_scat_dem = [
            self.queues.reads(),
            self.org_state.writes(),
            self.org_held_raw.reads(),
            self.org_obs.reads(),
            self.obs_field.reads(),
            self.accum.writes(),
            p_base2.reads(),
        ];
        let b_uptake = [
            self.obs_field.reads(),
            self.field_next.writes(),
            self.accum.writes(),
            p_base2.reads(),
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
            p_base2.reads(),
        ];
        let b_apply_dep = [
            self.accum.reads(),
            self.field_next.writes(),
            p_base2.reads(),
        ];
        let b_births = [
            self.queues.reads(),
            self.birth_reqs.reads(),
            self.org_meta.writes(),
            self.org_state.writes(),
            self.org_held_raw.writes(),
            self.weights_u32.writes(),
            p_base2.reads(),
        ];
        let b_reclaim = [self.queues.writes(), p_base2.reads()];

        // Encode ALL Phases (1a + 1b + 2 + 3 + 4 + 5) IN ONE SINGLE METAL COMMAND BUFFER (ZERO MID-TICK STALLS!)
        {
            let mut k_all: Vec<Kernel<'_>> = Vec::with_capacity(diff_passes.len() + 80);
            k_all.push(Kernel {
                pipeline: &self.pipes.zero_u32,
                bindings: &b_zero_q,
                grid: grid_1d(4),
            });
            k_all.push(Kernel {
                pipeline: &self.pipes.build_active,
                bindings: &b_build_act,
                grid: grid_1d(cap),
            });
            k_all.push(Kernel {
                pipeline: &self.pipes.copy_f32,
                bindings: &b_cp_bar,
                grid: grid_1d(cells),
            });
            k_all.push(Kernel {
                pipeline: &self.pipes.copy_f32,
                bindings: &b_cp_uv,
                grid: grid_1d(2 * cells),
            });
            // Compute exact committed tick-n density & pressure FIRST so both tight-junction
            // diffusion (reading field_cur[PLANE_DENSITY]) and Beer-Lambert canopy self-shading
            // (reading field_next[PLANE_DENSITY]) observe committed tick-n organism density!
            k_all.push(Kernel {
                pipeline: &self.pipes.zero_u32,
                bindings: &b_zero_dem,
                grid: grid_1d(cells),
            });
            k_all.push(Kernel {
                pipeline: &self.pipes.scatter_density,
                bindings: &b_scat_den,
                grid: grid_1d(cap),
            });
            k_all.push(Kernel {
                pipeline: &self.pipes.density_and_pressure,
                bindings: &b_pres,
                grid: grid_1d(cells),
            });
            k_all.push(Kernel {
                pipeline: &self.pipes.copy_f32,
                bindings: &b_cp_den,
                grid: grid_1d(cells),
            });
            for (dp, b) in diff_passes.iter().zip(diff_bindings.iter()) {
                k_all.push(Kernel {
                    pipeline: &self.pipes.diffuse_planes,
                    bindings: b,
                    grid: grid_1d(dp.count),
                });
            }
            k_all.push(Kernel {
                pipeline: &self.pipes.ambient,
                bindings: &b_amb,
                grid: grid_1d(cells),
            });

            if fluid_enabled {
                for b in &f_diff_b {
                    k_all.push(Kernel {
                        pipeline: &self.pipes.diffuse_planes,
                        bindings: b,
                        grid: grid_1d(2 * cells),
                    });
                }
                if f_subs % 2 == 1 {
                    k_all.push(Kernel {
                        pipeline: &self.pipes.copy_f32,
                        bindings: &b_cp_fw_uv,
                        grid: grid_1d(2 * cells),
                    });
                }
                k_all.push(Kernel {
                    pipeline: &self.pipes.clamp_fluid,
                    bindings: &b_clamp_f,
                    grid: grid_1d(cells),
                });
                if self.v3.fluid.projection_sweeps > 0 {
                    k_all.push(Kernel {
                        pipeline: &self.pipes.fluid_mac_faces,
                        bindings: &b_mac,
                        grid: grid_1d(cells),
                    });
                    k_all.push(Kernel {
                        pipeline: &self.pipes.fluid_div,
                        bindings: &b_div,
                        grid: grid_1d(cells),
                    });
                    for _ in 0..self.v3.fluid.projection_sweeps {
                        k_all.push(Kernel {
                            pipeline: &self.pipes.fluid_rbgs,
                            bindings: &b_rb0,
                            grid: grid_1d(cells),
                        });
                        k_all.push(Kernel {
                            pipeline: &self.pipes.fluid_rbgs,
                            bindings: &b_rb1,
                            grid: grid_1d(cells),
                        });
                    }
                    k_all.push(Kernel {
                        pipeline: &self.pipes.fluid_project_faces,
                        bindings: &b_proj,
                        grid: grid_1d(cells),
                    });
                    k_all.push(Kernel {
                        pipeline: &self.pipes.fluid_reconstruct,
                        bindings: &b_rec,
                        grid: grid_1d(cells),
                    });
                }
                k_all.push(Kernel {
                    pipeline: &self.pipes.vorticity,
                    bindings: &b_vort,
                    grid: grid_1d(cells),
                });
                if self.v3.fluid.advect_conserved {
                    for _ in 0..adv_subs {
                        k_all.push(Kernel {
                            pipeline: &self.pipes.upwind_advect,
                            bindings: &b_adv_c,
                            grid: grid_1d(9 * cells),
                        });
                        k_all.push(Kernel {
                            pipeline: &self.pipes.copy_f32,
                            bindings: &b_cp_adv_c,
                            grid: grid_1d(9 * cells),
                        });
                    }
                }
                if self.v3.fluid.advect_morphogens && morph_enabled {
                    for _ in 0..adv_subs {
                        k_all.push(Kernel {
                            pipeline: &self.pipes.upwind_advect,
                            bindings: &b_adv_m,
                            grid: grid_1d(MORPHOGENS * cells),
                        });
                        k_all.push(Kernel {
                            pipeline: &self.pipes.copy_f32,
                            bindings: &b_cp_adv_m,
                            grid: grid_1d(MORPHOGENS * cells),
                        });
                    }
                }
            } else {
                k_all.push(Kernel {
                    pipeline: &self.pipes.clamp_fluid,
                    bindings: &b_clamp_f,
                    grid: grid_1d(cells),
                });
                k_all.push(Kernel {
                    pipeline: &self.pipes.vorticity,
                    bindings: &b_vort,
                    grid: grid_1d(cells),
                });
            }

            // 4-pass energy_far + immutable obs_field snapshot
            k_all.push(Kernel {
                pipeline: &self.pipes.copy_f32,
                bindings: &b_cp_efar,
                grid: grid_1d(cells),
            });
            for _ in 0..2 {
                k_all.push(Kernel {
                    pipeline: &self.pipes.blur_efar,
                    bindings: &b_blur_a,
                    grid: grid_1d(cells),
                });
                k_all.push(Kernel {
                    pipeline: &self.pipes.blur_efar,
                    bindings: &b_blur_b,
                    grid: grid_1d(cells),
                });
            }
            k_all.push(Kernel {
                pipeline: &self.pipes.copy_f32,
                bindings: &b_cp_obs,
                grid: grid_1d(PLANES * cells),
            });

            // Phase 2: Sense + Simdgroup MLP + Demand Scatter
            k_all.push(Kernel {
                pipeline: &self.pipes.sense_active,
                bindings: &b_sense,
                grid: grid_1d(cap),
            });
            k_all.push(Kernel {
                pipeline: &self.pipes.mlp_simdgroup,
                bindings: &b_mlp,
                grid: grid_simd(cap),
            });
            k_all.push(Kernel {
                pipeline: &self.pipes.zero_u32,
                bindings: &b_zero_dem2,
                grid: grid_1d(cells),
            });
            k_all.push(Kernel {
                pipeline: &self.pipes.scatter_demand,
                bindings: &b_scat_dem,
                grid: grid_1d(cap),
            });

            // Phase 3 + 4 + 5: Uptake Debit + Settle + Deposits/Cone + Births + Dead Reclaim
            k_all.push(Kernel {
                pipeline: &self.pipes.uptake_debit,
                bindings: &b_uptake,
                grid: grid_1d(cells),
            });
            k_all.push(Kernel {
                pipeline: &self.pipes.zero_u32,
                bindings: &b_zero_dep,
                grid: grid_1d(19 * cells),
            });
            k_all.push(Kernel {
                pipeline: &self.pipes.settle_active,
                bindings: &b_settle,
                grid: grid_1d(cap),
            });
            k_all.push(Kernel {
                pipeline: &self.pipes.apply_deposits_cone,
                bindings: &b_apply_dep,
                grid: grid_1d(cells),
            });
            k_all.push(Kernel {
                pipeline: &self.pipes.apply_births,
                bindings: &b_births,
                grid: grid_simd(self.max_births_tick),
            });
            k_all.push(Kernel {
                pipeline: &self.pipes.reclaim_dead,
                bindings: &b_reclaim,
                grid: grid_1d(cap),
            });
            k_all.push(Kernel {
                pipeline: &self.pipes.finalize_free_top,
                bindings: &b_reclaim,
                grid: Grid::linear(1, 1),
            });

            self.owner.submit_batch(&k_all)?;
        }

        // O(1) ping-pong field publish!
        std::mem::swap(&mut self.field_cur, &mut self.field_next);
        self.tick = next_tick;
        Ok(())
    }

    /// Download summary metrics from the GPU on report ticks (does NOT read weights!).
    ///
    /// # Errors
    /// [`CoreError`] if GPU readback fails.
    pub fn read_summary(&mut self) -> Result<V3MetalSummary, CoreError> {
        let mut h_q = vec![0_u32; QUEUE_HDR + 4 * self.cap];
        self.owner
            .read(self.queues, Purpose::Readback)?
            .read(&mut h_q)?;
        let mut h_field = vec![0.0_f32; PLANES * self.cells];
        self.owner
            .read(self.field_cur, Purpose::Readback)?
            .read(&mut h_field)?;
        let mut h_der = vec![0.0_f32; 4 * self.cells];
        self.owner
            .read(self.derived, Purpose::Readback)?
            .read(&mut h_der)?;
        let mut h_meta = vec![0_u32; self.cap * ORG_META_STRIDE];
        self.owner
            .read(self.org_meta, Purpose::Readback)?
            .read(&mut h_meta)?;
        let mut h_state = vec![0.0_f32; self.cap * ORG_STATE_STRIDE];
        self.owner
            .read(self.org_state, Purpose::Readback)?
            .read(&mut h_state)?;

        let mut field_energy = 0.0_f64;
        let mut vort_sq = 0.0_f64;
        let mut fluid_cells = 0_u64;
        let mut morph_mass = 0.0_f64;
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
        }

        let mut pop = 0_u32;
        let mut org_energy = 0.0_f64;
        let mut h_sum = [0.0_f64; REC_LEN];
        let mut h_sq = [0.0_f64; REC_LEN];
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
                let hv = f64::from(st[16 + k]);
                h_sum[k] += hv;
                h_sq[k] += hv * hv;
            }
        }
        let epi_var = if pop > 0 {
            let inv_n = 1.0 / f64::from(pop);
            let mut vs = 0.0_f64;
            for k in 0..REC_LEN {
                let mu = h_sum[k] * inv_n;
                vs += (h_sq[k] * inv_n - mu * mu).max(0.0);
            }
            vs / (REC_LEN as f64)
        } else {
            0.0
        };

        let summary = V3MetalSummary {
            tick: self.tick,
            population: pop,
            births_window: u64::from(h_q[Q_BIRTHS_TOTAL]),
            deaths_window: u64::from(h_q[Q_DEATHS_TOTAL]),
            refused_births_window: u64::from(h_q[Q_REFUSED]),
            signaling_window: ((u64::from(h_q[Q_SIG_LO]) | (u64::from(h_q[Q_SIG_HI]) << 32))
                as f64)
                * 1e-6,
            field_energy,
            organism_energy: org_energy,
            rms_vorticity: if fluid_cells > 0 {
                (vort_sq / (fluid_cells as f64)).sqrt()
            } else {
                0.0
            },
            total_morphogen_mass: morph_mass,
            distinct_lineages: lineages.len() as u32,
            epigenetic_variance: epi_var,
        };
        self.reset_window_counters()?;
        Ok(summary)
    }

    /// Download a compact render snapshot WITHOUT touching the neural weight buffer (`INV-09`).
    ///
    /// # Errors
    /// [`CoreError`] if GPU readback fails.
    pub fn download_render_snapshot(&self) -> Result<V3MetalRenderSnapshot, CoreError> {
        let mut h_field = vec![0.0_f32; PLANES * self.cells];
        self.owner
            .read(self.field_cur, Purpose::Readback)?
            .read(&mut h_field)?;
        let mut h_der = vec![0.0_f32; 4 * self.cells];
        self.owner
            .read(self.derived, Purpose::Readback)?
            .read(&mut h_der)?;
        let mut h_meta = vec![0_u32; self.cap * ORG_META_STRIDE];
        self.owner
            .read(self.org_meta, Purpose::Readback)?
            .read(&mut h_meta)?;
        let mut h_state = vec![0.0_f32; self.cap * ORG_STATE_STRIDE];
        self.owner
            .read(self.org_state, Purpose::Readback)?
            .read(&mut h_state)?;

        let mut organisms = Vec::new();
        for s in 0..self.cap {
            let m = &h_meta[s * ORG_META_STRIDE..(s + 1) * ORG_META_STRIDE];
            if m[0] == 0 {
                continue;
            }
            let st = &h_state[s * ORG_STATE_STRIDE..(s + 1) * ORG_STATE_STRIDE];
            let mut affinity = [0.0_f32; MOMENTS];
            affinity.copy_from_slice(&st[8..16]);
            let mut recurrent_state = [0.0_f32; REC_LEN];
            recurrent_state.copy_from_slice(&st[16..24]);
            let birth_tick = u64::from(m[6]) | (u64::from(m[7]) << 32);
            organisms.push(V3MetalRenderOrganism {
                id: u64::from(m[1]) | (u64::from(m[2]) << 32),
                generation: m[5],
                age_ticks: self
                    .tick
                    .saturating_sub(birth_tick)
                    .min(u64::from(u32::MAX)) as u32,
                position: [st[0], st[1]],
                velocity: [st[2], st[3]],
                heading: st[4],
                energy: st[5],
                affinity,
                recurrent_state,
                lineage: u64::from(m[3]) | (u64::from(m[4]) << 32),
            });
        }
        let pressure = h_der[DER_PRES * self.cells..(DER_PRES + 1) * self.cells].to_vec();
        let vorticity = h_der[DER_VORT * self.cells..(DER_VORT + 1) * self.cells].to_vec();
        Ok(V3MetalRenderSnapshot {
            tick: self.tick,
            field: h_field,
            pressure,
            vorticity,
            organisms,
        })
    }

    fn decode_full_organism(
        m: &[u32],
        st: &[f32],
        held_slice: &[f32],
        weights_slice: &[u32],
        total_params: usize,
    ) -> V3MetalOrganism {
        let mut held_raw = [0.0_f32; RAW_OUT_LEN];
        held_raw.copy_from_slice(held_slice);
        let mut rec = [0.0_f32; REC_LEN];
        rec.copy_from_slice(&st[16..24]);
        let mut epi_kick = [0.0_f32; REC_LEN];
        epi_kick.copy_from_slice(&st[24..32]);
        let mut affinity = [0.0_f64; MOMENTS];
        for k in 0..MOMENTS {
            affinity[k] = f64::from(st[8 + k]);
        }
        let mut weights_f16 = Vec::with_capacity(total_params);
        for &word in weights_slice {
            weights_f16.push(F16::from_bits((word & 0xffff) as u16));
            if weights_f16.len() < total_params {
                weights_f16.push(F16::from_bits((word >> 16) as u16));
            }
        }
        V3MetalOrganism {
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
            affinity,
            epigenetic_kick_dir: epi_kick,
            weights_f16,
        }
    }

    /// Pure read-only single-organism full genome & F16 neural weight dump by stable `id` (`INV-09`).
    ///
    /// Skips the 20-plane fluid/morphogen field and derived buffers entirely, skips weights when
    /// `id` is absent, and reads only through the organism's live slot `s` in each organism buffer.
    ///
    /// # Errors
    /// Returns [`CoreError`] on Metal readback failure or overflowing slot offsets.
    pub fn inspect_organism_weights(&self, id: u64) -> Result<Option<V3MetalOrganism>, CoreError> {
        if self.cap == 0 {
            return Ok(None);
        }
        let mut h_meta = vec![0_u32; self.cap * ORG_META_STRIDE];
        self.owner
            .read(self.org_meta, Purpose::Readback)?
            .read(&mut h_meta)?;
        let mut found_slot: Option<usize> = None;
        for s in 0..self.cap {
            let m = &h_meta[s * ORG_META_STRIDE..(s + 1) * ORG_META_STRIDE];
            if m[0] == 0 {
                continue;
            }
            let row_id = u64::from(m[1]) | (u64::from(m[2]) << 32);
            if row_id == id {
                found_slot = Some(s);
                break;
            }
        }
        let Some(s) = found_slot else {
            return Ok(None);
        };
        let slots_needed = s.checked_add(1).ok_or_else(|| CoreError::LayoutMismatch {
            buffer: "v3 metal slot prefix",
            detail: format!("overflowing slot count for slot {s}"),
        })?;
        let state_prefix = slots_needed.checked_mul(ORG_STATE_STRIDE).ok_or_else(|| {
            CoreError::LayoutMismatch {
                buffer: "v3 metal state prefix",
                detail: format!("overflowing state length for slot {s}"),
            }
        })?;
        let held_prefix =
            slots_needed
                .checked_mul(RAW_OUT_LEN)
                .ok_or_else(|| CoreError::LayoutMismatch {
                    buffer: "v3 metal held prefix",
                    detail: format!("overflowing held length for slot {s}"),
                })?;
        let weight_words = self.total_params.div_ceil(2);
        let weights_prefix =
            slots_needed
                .checked_mul(weight_words)
                .ok_or_else(|| CoreError::LayoutMismatch {
                    buffer: "v3 metal weights prefix",
                    detail: format!("overflowing weight length for slot {s}"),
                })?;
        let mut h_state = vec![0.0_f32; state_prefix];
        let mut h_held = vec![0.0_f32; held_prefix];
        let mut h_weights = vec![0_u32; weights_prefix];
        self.owner
            .read(self.org_state, Purpose::Readback)?
            .read(&mut h_state)?;
        self.owner
            .read(self.org_held_raw, Purpose::Readback)?
            .read(&mut h_held)?;
        self.owner
            .read(self.weights_u32, Purpose::Readback)?
            .read(&mut h_weights)?;
        let m = &h_meta[s * ORG_META_STRIDE..(s + 1) * ORG_META_STRIDE];
        let st = &h_state[s * ORG_STATE_STRIDE..(s + 1) * ORG_STATE_STRIDE];
        let held_slice = &h_held[s * RAW_OUT_LEN..(s + 1) * RAW_OUT_LEN];
        let weights_slice = &h_weights[s * weight_words..(s + 1) * weight_words];
        Ok(Some(Self::decode_full_organism(
            m,
            st,
            held_slice,
            weights_slice,
            self.total_params,
        )))
    }

    /// Download the complete committed GPU state (for Checkpoint v4, rendering, or Gate G4 parity).
    ///
    /// # Errors
    /// [`CoreError`] if GPU readback fails.
    pub fn download_snapshot(&self) -> Result<V3MetalSnapshot, CoreError> {
        let mut h_q = vec![0_u32; QUEUE_HDR + 4 * self.cap];
        self.owner
            .read(self.queues, Purpose::Checkpointing)?
            .read(&mut h_q)?;
        let mut h_field = vec![0.0_f32; PLANES * self.cells];
        self.owner
            .read(self.field_cur, Purpose::Checkpointing)?
            .read(&mut h_field)?;
        let mut h_der = vec![0.0_f32; 4 * self.cells];
        self.owner
            .read(self.derived, Purpose::Checkpointing)?
            .read(&mut h_der)?;
        let mut h_meta = vec![0_u32; self.cap * ORG_META_STRIDE];
        self.owner
            .read(self.org_meta, Purpose::Checkpointing)?
            .read(&mut h_meta)?;
        let mut h_state = vec![0.0_f32; self.cap * ORG_STATE_STRIDE];
        self.owner
            .read(self.org_state, Purpose::Checkpointing)?
            .read(&mut h_state)?;
        let mut h_held = vec![0.0_f32; self.cap * RAW_OUT_LEN];
        self.owner
            .read(self.org_held_raw, Purpose::Checkpointing)?
            .read(&mut h_held)?;
        let weight_words = self.total_params.div_ceil(2);
        let mut h_weights = vec![0_u32; self.cap * weight_words];
        self.owner
            .read(self.weights_u32, Purpose::Checkpointing)?
            .read(&mut h_weights)?;

        let next_org_id = u64::from(h_q[Q_NEXT_ID_LO]) | (u64::from(h_q[Q_NEXT_ID_HI]) << 32);
        let mut organisms = Vec::new();
        for s in 0..self.cap {
            let m = &h_meta[s * ORG_META_STRIDE..(s + 1) * ORG_META_STRIDE];
            if m[0] == 0 {
                continue;
            }
            let st = &h_state[s * ORG_STATE_STRIDE..(s + 1) * ORG_STATE_STRIDE];
            let held_slice = &h_held[s * RAW_OUT_LEN..(s + 1) * RAW_OUT_LEN];
            let weights_slice = &h_weights[s * weight_words..(s + 1) * weight_words];
            organisms.push(Self::decode_full_organism(
                m,
                st,
                held_slice,
                weights_slice,
                self.total_params,
            ));
        }
        organisms.sort_by_key(|o| o.id);

        let pressure = h_der[DER_PRES * self.cells..(DER_PRES + 1) * self.cells].to_vec();
        let vorticity = h_der[DER_VORT * self.cells..(DER_VORT + 1) * self.cells].to_vec();
        Ok(V3MetalSnapshot {
            tick: self.tick,
            next_organism_id: next_org_id,
            field: h_field,
            pressure,
            vorticity,
            organisms,
        })
    }
}
