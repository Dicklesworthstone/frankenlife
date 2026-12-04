//! 100% GPU-resident Apple Silicon Metal 3.0 engine & GPU-native renderer for
//! `field-ecology-v7` ("Overdamped Equivariant Particle-NCA", `INV-01`..`INV-07`,
//! `INV-09`..`INV-15`).
//!
//! Designed for `200k–1M+` live independent neural organisms on Apple Silicon:
//! - Lock-free `O(1)` spatial hash linked list (`bin_head` + `org_next`, zero fixed
//!   overflow cap per bin).
//! - Lean 6-plane continuous field (`E_amb`, `E_org`, `C_0..C_3`) with positive
//!   Neumann 5-point diffusion, dynamic oases/plumes/Beer-Lambert sunlight, and
//!   curved Neumann flow baffles.
//! - Compact `32 -> H -> 16` F16 independent controllers (`1,600 B/cell` at `H = 16`)
//!   with 4D excitable bioelectric state and heritable asymmetric `4x4` Particle-Life
//!   interaction matrix `K`.
//! - Multi-tick single-command-buffer batching (`step_n`) for ultra-fast deep
//!   evolutionary horizons (`500k–2M+` ticks).
//! - Built-in `INV-09` pure read-only GPU renderer (darkfield bioluminescent HDR
//!   splatting at `1x–10x`, soft organic non-plastic Voronoi microscopy at `12x–130x`,
//!   and Gate G5 honest raw-energy / raw-scent diagnostics).

use flife_core::model::{
    FIELD_ECOLOGY_V7_CHEMISTRY_ONLY, FIELD_ECOLOGY_V7_FIXED_CONTROLLER,
    FIELD_ECOLOGY_V7_FRESH_OFFSPRING, V7_FIELD_PLANES, V7_STATE_CHANNELS,
};
use flife_core::v7::V7Config;
use flife_core::{CoreError, ValidatedConfig};
use flife_field::grid::FieldGrid;
use flife_field::v7::{V7_PLANE_E_AMB, V7_PLANE_E_ORG};
use flife_neural::v7_abi::{V7_K_LEN, V7_STATE_LEN, V7BrainShape};
use ft_kernel_metal::compute::{Grid, MathMode, Pipeline};

use crate::owner::{Binding, Buffer, DeviceOwner, Kernel, Limits, Purpose, metal};

/// Complete `field-ecology-v7` Metal Shading Language 3.0 simulation + render source.
pub const V7_METAL_MSL: &str = include_str!("v7_kernels.metal");

const PLANES: usize = V7_FIELD_PLANES as usize;
const SCENT: usize = V7_STATE_CHANNELS as usize;

const ORG_F32_STRIDE: usize = 36; // 9 float4s
const META_U32_STRIDE: usize = 12; // 3 uint4s
const P1_F32_STRIDE: usize = 36; // 9 float4s
const P1_U32_STRIDE: usize = 8; // 2 uint4s
const CFG_U_WORDS: usize = 32;
const CFG_F_WORDS: usize = 64;
const QUEUE_WORDS: usize = 16;
const MAX_SOURCES: usize = 64;
const MAX_V7_METAL_HIDDEN: usize = 48;

const CU_N_ORGS: usize = 0;
const CU_TICK_LO: usize = 18;
const CU_TICK_HI: usize = 19;

const Q_FREE_TOP: usize = 0;
const Q_NEXT_CNT: usize = 2;
const Q_NEXT_ID_LO: usize = 3;
const Q_NEXT_ID_HI: usize = 4;
const Q_BIRTHS: usize = 5;
const Q_SOM_BIRTHS: usize = 6;
const Q_DEATHS: usize = 7;
const Q_REFUSED: usize = 8;

const THREADS_1D: usize = 256;

/// Visual rendering mode for `V7MetalWorld::render_frame_rgba8` (`INV-09` pure read-only).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum V7RenderStyle {
    /// Automatic scale-matched darkfield (`1x–10x`) -> organic Voronoi microscopy (`12x+`).
    Auto,
    /// Pitch-black `#000000` darkfield HDR bioluminescent particle splatting.
    Darkfield,
    /// Soft non-plastic subsurface-shaded organic Voronoi cells (deep microscopy).
    OrganicVoronoi,
    /// Gate G5 honest diagnostic view of `E_amb` + `E_org` field planes.
    RawEnergy,
    /// Gate G5 honest diagnostic view of `C_0..C_3` scent planes.
    RawScent,
}

/// Organism color mapping mode for `V7MetalWorld::render_frame_rgba8`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum V7ColorMode {
    /// Combined heritable lineage identity + live excitable bioelectric state `s[0..4]`.
    Bioelectric = 0,
    /// Pure heritable genetic identity `gene_id[0..4]`.
    Genome = 1,
    /// Trophic role: sea-teal grazers, warm-gold gap-junction sharers, crimson predators.
    Trophic = 2,
    /// Instantaneous velocity angle + speed.
    Velocity = 3,
}

/// Plain-data `field-ecology-v7` organism row for GPU upload & Checkpoint v10 readback.
#[derive(Debug, Clone)]
pub struct V7MetalOrganism {
    /// Stable monotonic organism identity (`INV-07`).
    pub id: u64,
    /// Root founder lineage identity (preserved across births; used in tournaments).
    pub lineage: u64,
    /// Mitotic generation count.
    pub generation: u32,
    /// Integer age in ticks.
    pub age_ticks: u32,
    /// Remaining reproduction cooldown in ticks.
    pub cooldown_ticks: u32,
    /// Continuous world coordinates `[x, y]`.
    pub pos: [f64; 2],
    /// Continuous velocity `[vx, vy]`.
    pub vel: [f64; 2],
    /// Heading angle in radians.
    pub heading: f64,
    /// Usable metabolic energy `E > 0`.
    pub energy: f64,
    /// Net energy delta on previous tick.
    pub last_de: f32,
    /// Total interacting neighbor count on previous tick.
    pub last_contacts: u16,
    /// Kin neighbor count on previous tick.
    pub last_kin_contacts: u16,
    /// Last decoded bite effort `[0, 1]`.
    pub last_bite: f32,
    /// Last decoded gap-junction sharing gate `[0, 1]`.
    pub last_share: f32,
    /// 4D live excitable bioelectric state `s[0..4]`.
    pub state: [f32; V7_STATE_LEN],
    /// Previous tick's `state[0..4]` (for exact excitability telemetry).
    pub prev_state: [f32; V7_STATE_LEN],
    /// 4D unit genetic kinship / scent identity `gene_id[0..4]`.
    pub gene_id: [f32; V7_STATE_LEN],
    /// Heritable asymmetric `4x4` Particle-Life interaction matrix `K[0..16]`.
    pub interact_k: [f32; V7_K_LEN],
    /// Packed IEEE binary16 independent controller weights (`32 -> H -> 16`).
    pub weights_f16: Vec<u16>,
}

/// Lightweight scorecard & analysis cell row downloaded without neural weights (`INV-09`).
#[derive(Debug, Clone, Copy)]
pub struct V7MetalRenderCell {
    /// Stable organism identity.
    pub id: u64,
    /// Root founder lineage identity.
    pub lineage: u64,
    /// Mitotic generation count.
    pub generation: u32,
    /// Integer age in ticks.
    pub age_ticks: u32,
    /// Continuous world position `[x, y]`.
    pub pos: [f32; 2],
    /// Continuous velocity `[vx, vy]`.
    pub vel: [f32; 2],
    /// Heading angle in radians.
    pub heading: f32,
    /// Usable metabolic energy.
    pub energy: f32,
    /// Total neighbor contacts.
    pub contacts: u16,
    /// Kin neighbor contacts.
    pub kin_contacts: u16,
    /// Active bite effort `[0, 1]`.
    pub bite: f32,
    /// Active sharing gate `[0, 1]`.
    pub share: f32,
    /// 4D live excitable bioelectric state `s[0..4]`.
    pub state: [f32; V7_STATE_LEN],
    /// Previous tick's `state[0..4]`.
    pub prev_state: [f32; V7_STATE_LEN],
    /// 4D unit genetic kinship identity `gene_id[0..4]`.
    pub gene_id: [f32; V7_STATE_LEN],
}

/// Cumulative run counters read cheaply from GPU `queues`.
#[derive(Debug, Clone, Copy, Default)]
pub struct V7MetalQueueCounters {
    /// Next organism identity counter.
    pub next_organism_id: u64,
    /// Cumulative births since GPU world creation.
    pub births: u64,
    /// Cumulative clonal somatic interior births (`kin_contacts >= 2`).
    pub somatic_births: u64,
    /// Cumulative deaths (lyses).
    pub deaths: u64,
    /// Cumulative capacity-refused births (`INV-12` — must remain `0`).
    pub refused_births: u64,
}

struct V7MetalPipelines {
    zero_tick: Pipeline,
    build_bins_density: Pipeline,
    field_diffuse: Pipeline,
    copy_planes: Pipeline,
    prepare_sources: Pipeline,
    decay_weights: Pipeline,
    sunlight_weights: Pipeline,
    field_inject: Pipeline,
    phase1: Pipeline,
    phase2_ratios: Pipeline,
    phase2b_commit: Pipeline,
    phase3a_pairs: Pipeline,
    phase3b_push: Pipeline,
    phase4_settle: Pipeline,
    apply_acc: Pipeline,
    reclaim_dead: Pipeline,
    finalize_tick: Pipeline,
    clear_bins_only: Pipeline,
    build_bins_only: Pipeline,
    render_clear: Pipeline,
    render_darkfield_splat: Pipeline,
    render_tonemap_darkfield: Pipeline,
    render_organic_voronoi: Pipeline,
    render_raw_field: Pipeline,
}

struct V7DiffGroup {
    substeps: usize,
    spec_u: Buffer<u32>,
    spec_f: Buffer<f32>,
}

struct V7RenderCache {
    width: u32,
    height: u32,
    rcfg_u: Buffer<u32>,
    rcfg_f: Buffer<f32>,
    hdr_buf: Buffer<u32>,
    out_rgba8: Buffer<u32>,
}

/// 100% GPU-resident Apple Silicon Metal 3.0 simulation + render world for `field-ecology-v7`.
pub struct V7MetalWorld {
    owner: DeviceOwner,
    pipes: V7MetalPipelines,
    config: ValidatedConfig,
    v7: V7Config,
    shape: V7BrainShape,
    gx: usize,
    cells: usize,
    n_bins: usize,
    max_pop: usize,
    tick: u64,
    population: usize,
    cfg_u_host: [u32; CFG_U_WORDS],
    cfg_u: Buffer<u32>,
    cfg_f: Buffer<f32>,
    field_cur: Buffer<f32>,
    field_tmp: Buffer<f32>,
    barrier_buf: Buffer<u32>,
    density_buf: Buffer<u32>,
    sources_buf: Buffer<f32>,
    res_weights: Buffer<f32>,
    dem_amb: Buffer<u32>,
    dem_org: Buffer<u32>,
    grant_amb: Buffer<f32>,
    grant_org: Buffer<f32>,
    acc_org: Buffer<u32>,
    acc_scent: Buffer<u32>,
    bin_head: Buffer<u32>,
    org_next: Buffer<u32>,
    org_cur: Buffer<f32>,
    org_nxt: Buffer<f32>,
    meta_cur: Buffer<u32>,
    meta_nxt: Buffer<u32>,
    p1_f32: Buffer<f32>,
    p1_u32: Buffer<u32>,
    recv_e: Buffer<u32>,
    weights_slab: Buffer<u32>,
    free_slots: Buffer<u32>,
    dead_slots: Buffer<u32>,
    queues: Buffer<u32>,
    diff_amb: V7DiffGroup,
    diff_org: V7DiffGroup,
    diff_scent_short: V7DiffGroup,
    diff_scent_long: V7DiffGroup,
    render_cache: Option<V7RenderCache>,
}

impl V7MetalWorld {
    /// Upload an initial or Checkpoint-v9-restored `field-ecology-v7` world onto Apple Metal.
    ///
    /// # Errors
    /// Returns [`CoreError::MissingCapability`] if Metal is unavailable, or layout/allocation errors.
    #[expect(
        clippy::too_many_lines,
        reason = "GPU buffer allocation, upload, and pipeline compilation stay explicit in one constructor"
    )]
    pub fn new(
        config: ValidatedConfig,
        initial_tick: u64,
        next_organism_id: u64,
        initial_planes: &[f32],
        barrier: &[u8],
        initial_organisms: &[V7MetalOrganism],
    ) -> Result<Self, CoreError> {
        let cfg = config.config();
        let v7 = cfg.v7.clone().ok_or_else(|| CoreError::StateConflict {
            operation: "V7MetalWorld::new",
            detail: "configuration does not contain [v7]".into(),
        })?;
        let hidden = cfg.controller.hidden_widths.first().copied().unwrap_or(16);
        let shape = V7BrainShape::new(hidden)?;
        if shape.hidden > MAX_V7_METAL_HIDDEN {
            return Err(CoreError::LayoutMismatch {
                buffer: "metal v7 brain hidden width",
                detail: format!(
                    "hidden width {} exceeds Metal kernel stack limit {MAX_V7_METAL_HIDDEN}",
                    shape.hidden
                ),
            });
        }
        if v7.ecology.source_count as usize > MAX_SOURCES {
            return Err(CoreError::LayoutMismatch {
                buffer: "metal v7 source_count",
                detail: format!(
                    "source_count {} exceeds Metal fixed source table limit {MAX_SOURCES}",
                    v7.ecology.source_count
                ),
            });
        }
        let grid = FieldGrid::new(
            cfg.world.grid_width,
            cfg.world.grid_height,
            cfg.world.width,
            cfg.world.height,
        )?;
        let gx = grid.cells_x() as usize;
        let gy = grid.cells_y() as usize;
        let cells = gx * gy;
        if initial_planes.len() != PLANES * cells {
            return Err(CoreError::LayoutMismatch {
                buffer: "metal v7 initial field",
                detail: format!(
                    "expected {} F32 values ({PLANES} planes x {cells} cells), got {}",
                    PLANES * cells,
                    initial_planes.len()
                ),
            });
        }
        if barrier.len() != cells {
            return Err(CoreError::LayoutMismatch {
                buffer: "metal v7 barrier",
                detail: format!("expected {cells} barrier cells, got {}", barrier.len()),
            });
        }
        let max_pop = usize::try_from(cfg.population.maximum_count).map_err(|_| {
            CoreError::Overflow {
                quantity: "metal v7 maximum_count",
            }
        })?;
        let n_init = initial_organisms.len();
        if n_init > max_pop {
            return Err(CoreError::LayoutMismatch {
                buffer: "metal v7 initial organisms",
                detail: format!("initial count {n_init} exceeds maximum_count {max_pop}"),
            });
        }

        let r0 = v7.physics.cell_radius;
        let r_int = v7.physics.interaction_radius.max(2.0 * r0 + 0.1);
        let bx = ((cfg.world.width / r_int).floor() as usize).clamp(4, 512);
        let by = ((cfg.world.height / r_int).floor() as usize).clamp(4, 512);
        let n_bins = bx * by;

        let dt = config.report().timestep.seconds_per_tick();
        let cooldown_ticks = (cfg.reproduction.cooldown_seconds / dt).round().max(1.0) as u32;
        let clamp_y = v7.field.layout == "benthic";
        let res_mode: u32 = match v7.ecology.resource_mode.as_str() {
            "plumes" => 1,
            "sunlight" => 2,
            "uniform-sparse" => 3,
            _ => 0, // "oases"
        };
        let variant_u: u32 = match cfg.model.as_str() {
            FIELD_ECOLOGY_V7_CHEMISTRY_ONLY => 1,
            FIELD_ECOLOGY_V7_FRESH_OFFSPRING => 2,
            FIELD_ECOLOGY_V7_FIXED_CONTROLLER => 3,
            _ => 0,
        };

        let barrier_u32: Vec<u32> = barrier.iter().map(|&b| u32::from(b != 0)).collect();
        let open_cells = barrier_u32.iter().filter(|&&b| b == 0).count().max(1);

        let owner = DeviceOwner::open(Limits::UNBOUNDED)?;
        let library = owner.library(V7_METAL_MSL, MathMode::Safe)?;
        let pipe = |name: &'static str| -> Result<Pipeline, CoreError> {
            library.pipeline(name).map_err(metal)
        };
        let pipes = V7MetalPipelines {
            zero_tick: pipe("v7_zero_tick")?,
            build_bins_density: pipe("v7_build_bins_and_density")?,
            field_diffuse: pipe("v7_field_diffuse_step")?,
            copy_planes: pipe("v7_copy_planes")?,
            prepare_sources: pipe("v7_prepare_sources")?,
            decay_weights: pipe("v7_decay_and_weights")?,
            sunlight_weights: pipe("v7_sunlight_weights")?,
            field_inject: pipe("v7_field_inject")?,
            phase1: pipe("v7_phase1_sense_brain_demand")?,
            phase2_ratios: pipe("v7_phase2_ratios")?,
            phase2b_commit: pipe("v7_phase2b_commit")?,
            phase3a_pairs: pipe("v7_phase3a_pairs")?,
            phase3b_push: pipe("v7_phase3b_push")?,
            phase4_settle: pipe("v7_phase4_settle")?,
            apply_acc: pipe("v7_apply_acc")?,
            reclaim_dead: pipe("v7_reclaim_dead")?,
            finalize_tick: pipe("v7_finalize_tick")?,
            clear_bins_only: pipe("v7_clear_bins_only")?,
            build_bins_only: pipe("v7_build_bins_only")?,
            render_clear: pipe("v7_render_clear")?,
            render_darkfield_splat: pipe("v7_render_darkfield_splat")?,
            render_tonemap_darkfield: pipe("v7_render_tonemap_darkfield")?,
            render_organic_voronoi: pipe("v7_render_organic_voronoi")?,
            render_raw_field: pipe("v7_render_raw_field")?,
        };

        let mut cfg_u_host = [0_u32; CFG_U_WORDS];
        cfg_u_host[0] = n_init as u32;
        cfg_u_host[1] = max_pop as u32;
        cfg_u_host[2] = gx as u32;
        cfg_u_host[3] = gy as u32;
        cfg_u_host[4] = bx as u32;
        cfg_u_host[5] = by as u32;
        cfg_u_host[6] = shape.hidden as u32;
        cfg_u_host[7] = shape.total_params as u32;
        cfg_u_host[8] = variant_u;
        cfg_u_host[9] = u32::from(v7.physics.particle_life_enabled);
        cfg_u_host[10] = u32::from(v7.physics.excitable_signaling);
        cfg_u_host[11] = u32::from(v7.ecology.predation_enabled);
        cfg_u_host[12] = res_mode;
        cfg_u_host[13] = v7.ecology.source_count.min(MAX_SOURCES as u32);
        cfg_u_host[14] = u32::from(clamp_y);
        cfg_u_host[15] = open_cells as u32;
        cfg_u_host[16] = (cfg.seed & 0xffff_ffff) as u32;
        cfg_u_host[17] = (cfg.seed >> 32) as u32;
        cfg_u_host[18] = (initial_tick & 0xffff_ffff) as u32;
        cfg_u_host[19] = (initial_tick >> 32) as u32;
        let layout_id: u32 = match v7.field.layout.as_str() {
            "chambers" => 1,
            "baffles" => 2,
            _ => 0,
        };
        cfg_u_host[20] = cooldown_ticks;
        cfg_u_host[21] = layout_id;
        cfg_u_host[22] = v7.field.chamber_count_x.max(1);
        cfg_u_host[23] = v7.field.chamber_count_y.max(1);
        cfg_u_host[24] = v7.field.wall_thickness_cells.max(1);
        cfg_u_host[25] = v7.field.slit_width_cells;

        let align_alpha = if v7.physics.polarity_alignment > 0.0 {
            -(-v7.physics.polarity_alignment * dt).exp_m1()
        } else {
            0.0
        };
        let alpha_v = -(-v7.physics.drag_rate * dt).exp_m1();
        let child_frac =
            0.5 * (cfg.reproduction.minimum_child_fraction + cfg.reproduction.maximum_child_fraction);

        let mut cfg_f_host = [0.0_f32; CFG_F_WORDS];
        cfg_f_host[0] = cfg.world.width as f32;
        cfg_f_host[1] = cfg.world.height as f32;
        cfg_f_host[2] = dt as f32;
        cfg_f_host[3] = r0 as f32;
        cfg_f_host[4] = r_int as f32;
        cfg_f_host[5] = v7.physics.repulsion_stiffness as f32;
        cfg_f_host[6] = v7.physics.particle_life_strength as f32;
        cfg_f_host[7] = v7.physics.kin_cohesion_bias as f32;
        cfg_f_host[8] = align_alpha as f32;
        cfg_f_host[9] = alpha_v as f32;
        cfg_f_host[10] = v7.physics.max_acceleration as f32;
        cfg_f_host[11] = v7.physics.max_speed as f32;
        cfg_f_host[12] = v7.physics.turn_rate_limit as f32;
        cfg_f_host[13] = v7.physics.active_work_cost as f32;
        cfg_f_host[14] = v7.physics.state_update_rate as f32;
        cfg_f_host[15] = v7.physics.gravity as f32;
        cfg_f_host[16] = (-v7.field.energy_decay_per_second.max(0.0) * dt).exp() as f32;
        cfg_f_host[17] = (-v7.field.organic_decay_per_second.max(0.0) * dt).exp() as f32;
        cfg_f_host[18] = (-(v7.field.scent_decay_per_second.max(0.0) * 1.40) * dt).exp() as f32;
        cfg_f_host[19] = (v7.field.scent_emit_rate * dt) as f32;
        cfg_f_host[20] = v7.field.scent_force_strength as f32;
        cfg_f_host[21] = v7.ecology.power_per_area as f32;
        cfg_f_host[22] = v7.ecology.source_radius as f32;
        cfg_f_host[23] = v7.ecology.source_speed as f32;
        cfg_f_host[24] = v7.ecology.oasis_period_seconds as f32;
        cfg_f_host[25] = v7.ecology.background_fraction as f32;
        cfg_f_host[26] = v7.ecology.canopy_shading as f32;
        cfg_f_host[27] = cfg.chemistry.uptake_capacity_per_second as f32;
        cfg_f_host[28] = v7.ecology.organic_uptake_multiplier as f32;
        cfg_f_host[29] = v7.ecology.share_conductance as f32;
        cfg_f_host[30] = v7.ecology.max_share_fraction as f32;
        cfg_f_host[31] = v7.ecology.bite_rate_per_second as f32;
        cfg_f_host[32] = v7.ecology.kin_mismatch_threshold as f32;
        cfg_f_host[33] = v7.ecology.predation_efficiency as f32;
        cfg_f_host[34] = v7.ecology.contact_shield_strength as f32;
        cfg_f_host[35] = cfg.costs.basal_energy_per_second as f32;
        cfg_f_host[36] = v7.ecology.senescence_scale_seconds as f32;
        cfg_f_host[37] = v7.ecology.senescence_max_multiplier as f32;
        cfg_f_host[38] = v7.ecology.somatic_weight_probability as f32;
        cfg_f_host[39] = v7.ecology.germline_weight_probability as f32;
        cfg_f_host[40] = v7.ecology.germline_split_probability as f32;
        cfg_f_host[41] = v7.ecology.crossover_probability as f32;
        cfg_f_host[42] = v7.ecology.weight_std as f32;
        cfg_f_host[43] = v7.ecology.interact_k_std as f32;
        cfg_f_host[44] = v7.ecology.gene_id_std as f32;
        cfg_f_host[45] = v7.ecology.asymmetric_state_kick as f32;
        cfg_f_host[46] = cfg.costs.birth_energy as f32;
        cfg_f_host[47] = cfg.reproduction.maximum_attempt_rate_per_second as f32;
        cfg_f_host[48] = cfg.reproduction.minimum_parent_energy_before_attempt as f32;
        cfg_f_host[49] = cfg.reproduction.minimum_child_energy as f32;
        cfg_f_host[50] = cfg.reproduction.minimum_parent_energy_after_split as f32;
        cfg_f_host[51] = child_frac as f32;
        cfg_f_host[52] = cfg.chemistry.uptake_half_saturation_density.max(1e-4) as f32;
        cfg_f_host[53] = (-(v7.field.scent_decay_per_second.max(0.0) * 0.45) * dt).exp() as f32;
        cfg_f_host[54] = v7.physics.adhesion_strength as f32;
        cfg_f_host[55] = v7.physics.aniso_membrane_strength as f32;
        cfg_f_host[56] = v7.physics.chem_taxis_speed as f32;
        cfg_f_host[57] = v7.ecology.surface_crowding_penalty.max(0.0) as f32;
        cfg_f_host[58] = v7.ecology.halo_toxicity_rate.max(0.0) as f32;

        // Pack initial organisms + F16 weights (2 halves per u32)
        let mut h_org = vec![0.0_f32; max_pop * ORG_F32_STRIDE];
        let mut h_meta = vec![0_u32; max_pop * META_U32_STRIDE];
        let words_per_org = shape.total_params.div_ceil(2);
        let mut h_weights = vec![0_u32; max_pop * words_per_org];

        for (i, o) in initial_organisms.iter().enumerate() {
            if o.weights_f16.len() != shape.total_params {
                return Err(CoreError::LayoutMismatch {
                    buffer: "metal v7 organism weights",
                    detail: format!(
                        "organism {i} has {} weights, expected {}",
                        o.weights_f16.len(),
                        shape.total_params
                    ),
                });
            }
            let ob = i * ORG_F32_STRIDE;
            h_org[ob] = o.pos[0] as f32;
            h_org[ob + 1] = o.pos[1] as f32;
            h_org[ob + 2] = o.vel[0] as f32;
            h_org[ob + 3] = o.vel[1] as f32;
            h_org[ob + 4] = o.heading as f32;
            h_org[ob + 5] = o.energy as f32;
            h_org[ob + 6] = o.last_de;
            h_org[ob + 7] = o.last_bite;
            h_org[ob + 8..ob + 12].copy_from_slice(&o.state);
            h_org[ob + 12..ob + 16].copy_from_slice(&o.prev_state);
            h_org[ob + 16..ob + 20].copy_from_slice(&o.gene_id);
            h_org[ob + 20..ob + 36].copy_from_slice(&o.interact_k);

            let mb = i * META_U32_STRIDE;
            h_meta[mb] = (o.id & 0xffff_ffff) as u32;
            h_meta[mb + 1] = (o.id >> 32) as u32;
            h_meta[mb + 2] = (o.lineage & 0xffff_ffff) as u32;
            h_meta[mb + 3] = (o.lineage >> 32) as u32;
            h_meta[mb + 4] = o.generation;
            h_meta[mb + 5] = o.age_ticks;
            h_meta[mb + 6] = o.cooldown_ticks;
            h_meta[mb + 7] = i as u32; // initial gslot == dense index
            h_meta[mb + 8] = u32::from(o.last_contacts);
            h_meta[mb + 9] = u32::from(o.last_kin_contacts);
            h_meta[mb + 10] = o.last_share.to_bits();
            h_meta[mb + 11] = 0;

            let wb = i * words_per_org;
            for k in 0..words_per_org {
                let lo = u32::from(o.weights_f16[k * 2]);
                let hi = o
                    .weights_f16
                    .get(k * 2 + 1)
                    .map_or(0_u32, |&v| u32::from(v));
                h_weights[wb + k] = lo | (hi << 16);
            }
        }

        let free_top = max_pop.saturating_sub(n_init);
        let mut h_free = vec![0_u32; max_pop];
        for (k, slot) in h_free.iter_mut().take(free_top).enumerate() {
            *slot = (max_pop - 1 - k) as u32;
        }
        let mut h_queues = [0_u32; QUEUE_WORDS];
        h_queues[Q_FREE_TOP] = free_top as u32;
        h_queues[Q_NEXT_CNT] = n_init as u32;
        h_queues[Q_NEXT_ID_LO] = (next_organism_id & 0xffff_ffff) as u32;
        h_queues[Q_NEXT_ID_HI] = (next_organism_id >> 32) as u32;

        let dx = cfg.world.width / gx as f64;
        let dy = cfg.world.height / gy as f64;
        let inv_dx2 = 1.0 / (dx * dx);
        let inv_dy2 = 1.0 / (dy * dy);

        let diff_amb = build_v7_diff_group(
            &owner,
            0,
            1,
            v7.field.energy_diffusion.max(0.0),
            dt,
            inv_dx2,
            inv_dy2,
        )?;
        let diff_org = build_v7_diff_group(
            &owner,
            1,
            2,
            (v7.field.energy_diffusion * 0.5).max(0.0),
            dt,
            inv_dx2,
            inv_dy2,
        )?;
        let diff_scent_short = build_v7_diff_group(
            &owner,
            2,
            4,
            (v7.field.scent_diffusion * 0.25).max(0.0),
            dt,
            inv_dx2,
            inv_dy2,
        )?;
        let diff_scent_long = build_v7_diff_group(
            &owner,
            4,
            6,
            (v7.field.scent_diffusion * 2.50).max(0.0),
            dt,
            inv_dx2,
            inv_dy2,
        )?;

        let cfg_u = owner.upload(&cfg_u_host)?;
        let cfg_f = owner.upload(&cfg_f_host)?;
        let field_cur = owner.upload(initial_planes)?;
        let field_tmp = owner.zeroed::<f32>(PLANES * cells)?;
        let barrier_buf = owner.upload(&barrier_u32)?;
        let density_buf = owner.zeroed::<u32>(cells)?;
        let sources_buf = owner.zeroed::<f32>(MAX_SOURCES * 4)?;
        let res_weights = owner.zeroed::<f32>(cells)?;
        let dem_amb = owner.zeroed::<u32>(cells)?;
        let dem_org = owner.zeroed::<u32>(cells)?;
        let grant_amb = owner.zeroed::<f32>(cells)?;
        let grant_org = owner.zeroed::<f32>(cells)?;
        let acc_org = owner.zeroed::<u32>(cells)?;
        let acc_scent = owner.zeroed::<u32>(SCENT * cells)?;
        let bin_head = owner.zeroed::<u32>(n_bins)?;
        let org_next = owner.zeroed::<u32>(max_pop)?;

        let org_cur = owner.upload(&h_org)?;
        let org_nxt = owner.zeroed::<f32>(max_pop * ORG_F32_STRIDE)?;
        let meta_cur = owner.upload(&h_meta)?;
        let meta_nxt = owner.zeroed::<u32>(max_pop * META_U32_STRIDE)?;
        let p1_f32 = owner.zeroed::<f32>(max_pop * P1_F32_STRIDE)?;
        let p1_u32 = owner.zeroed::<u32>(max_pop * P1_U32_STRIDE)?;
        let recv_e = owner.zeroed::<u32>(max_pop)?;
        let weights_slab = owner.upload(&h_weights)?;
        let free_slots = owner.upload(&h_free)?;
        let dead_slots = owner.zeroed::<u32>(max_pop)?;
        let queues = owner.upload(&h_queues)?;

        Ok(Self {
            owner,
            pipes,
            config,
            v7,
            shape,
            gx,
            cells,
            n_bins,
            max_pop,
            tick: initial_tick,
            population: n_init,
            cfg_u_host,
            cfg_u,
            cfg_f,
            field_cur,
            field_tmp,
            barrier_buf,
            density_buf,
            sources_buf,
            res_weights,
            dem_amb,
            dem_org,
            grant_amb,
            grant_org,
            acc_org,
            acc_scent,
            bin_head,
            org_next,
            org_cur,
            org_nxt,
            meta_cur,
            meta_nxt,
            p1_f32,
            p1_u32,
            recv_e,
            weights_slab,
            free_slots,
            dead_slots,
            queues,
            diff_amb,
            diff_org,
            diff_scent_short,
            diff_scent_long,
            render_cache: None,
        })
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

    /// Current live organism count.
    #[must_use]
    pub const fn population(&self) -> usize {
        self.population
    }

    /// Active validated configuration.
    #[must_use]
    pub const fn config(&self) -> &ValidatedConfig {
        &self.config
    }

    /// Active `[v7]` configuration.
    #[must_use]
    pub const fn v7_config(&self) -> &V7Config {
        &self.v7
    }

    /// Advance by exactly `1` tick inside a single Metal command buffer.
    ///
    /// # Errors
    /// Returns [`CoreError`] on Metal submission or readback failure.
    pub fn step(&mut self) -> Result<(), CoreError> {
        self.step_chunk(1)
    }

    /// Advance by `ticks` ticks using high-throughput multi-tick GPU command-buffer batches.
    ///
    /// # Errors
    /// Returns [`CoreError`] on Metal submission or readback failure.
    pub fn step_n(&mut self, ticks: u64) -> Result<(), CoreError> {
        let mut remaining = ticks;
        while remaining > 0 {
            let chunk = remaining.min(32) as usize;
            self.step_chunk(chunk)?;
            remaining -= chunk as u64;
        }
        Ok(())
    }

    #[expect(
        clippy::too_many_lines,
        reason = "single batched Metal command buffer chains all V7 phases cleanly across ticks"
    )]
    fn step_chunk(&mut self, chunk_ticks: usize) -> Result<(), CoreError> {
        if chunk_ticks == 0 {
            return Ok(());
        }
        self.cfg_u_host[CU_N_ORGS] = self.population as u32;
        self.cfg_u_host[CU_TICK_LO] = (self.tick & 0xffff_ffff) as u32;
        self.cfg_u_host[CU_TICK_HI] = (self.tick >> 32) as u32;
        self.owner.write_slice(self.cfg_u, 0, &self.cfg_u_host)?;

        let zero_span = self.cells.max(self.n_bins);
        let g_zero = Grid::linear(zero_span.div_ceil(THREADS_1D), THREADS_1D);
        let g_cells = Grid::linear(self.cells.div_ceil(THREADS_1D), THREADS_1D);
        let g_cols = Grid::linear(self.gx.div_ceil(THREADS_1D), THREADS_1D);

        // Compute an exact mathematical upper bound on population across `chunk_ticks` from
        // `cooldown_ticks` so explosive growth can never under-dispatch organisms or leak slots.
        let dispatch_pop = if chunk_ticks == 1 {
            self.population.max(1)
        } else {
            let interval = (self.cfg_u_host[20] as usize).max(1);
            let max_doublings = (chunk_ticks - 1).div_ceil(interval);
            let upper = if max_doublings >= 30 {
                self.max_pop
            } else {
                self.population
                    .checked_shl(max_doublings as u32)
                    .unwrap_or(self.max_pop)
            };
            upper.min(self.max_pop).max(1)
        };
        let g_orgs = Grid::linear(dispatch_pop.div_ceil(THREADS_1D), THREADS_1D);
        let is_sunlight = self.v7.ecology.resource_mode == "sunlight";
        let needs_sources =
            !is_sunlight && self.v7.ecology.resource_mode != "uniform-sparse" && self.v7.ecology.source_count > 0;

        let mut bindings: Vec<Vec<Binding>> = Vec::with_capacity(chunk_ticks * 22);
        let mut specs: Vec<(&Pipeline, Grid)> = Vec::with_capacity(chunk_ticks * 22);

        let mut cur_org = self.org_cur;
        let mut nxt_org = self.org_nxt;
        let mut cur_meta = self.meta_cur;
        let mut nxt_meta = self.meta_nxt;

        for _ in 0..chunk_ticks {
            // 0. Zero per-tick accumulators, spatial hash heads, density & queues
            bindings.push(vec![
                self.cfg_u.reads(),
                self.bin_head.writes(),
                self.density_buf.writes(),
                self.dem_amb.writes(),
                self.dem_org.writes(),
                self.acc_org.writes(),
                self.acc_scent.writes(),
                self.queues.writes(),
            ]);
            specs.push((&self.pipes.zero_tick, g_zero));

            // 1. Build lock-free spatial hash linked list + cell occupancy density
            if self.population > 0 || chunk_ticks > 1 {
                bindings.push(vec![
                    self.cfg_u.reads(),
                    self.cfg_f.reads(),
                    cur_org.reads(),
                    self.bin_head.writes(),
                    self.org_next.writes(),
                    self.density_buf.writes(),
                ]);
                specs.push((&self.pipes.build_bins_density, g_orgs));
            }

            // 2. Positive Neumann 5-point subcycled diffusion (two morphogen length scales)
            for grp in [
                &self.diff_amb,
                &self.diff_org,
                &self.diff_scent_short,
                &self.diff_scent_long,
            ] {
                for s in 0..grp.substeps {
                    let (src, dst) = if s % 2 == 0 {
                        (self.field_cur, self.field_tmp)
                    } else {
                        (self.field_tmp, self.field_cur)
                    };
                    bindings.push(vec![
                        self.cfg_u.reads(),
                        grp.spec_u.reads(),
                        grp.spec_f.reads(),
                        self.barrier_buf.reads(),
                        src.reads(),
                        dst.writes(),
                    ]);
                    specs.push((&self.pipes.field_diffuse, g_cells));
                }
                if grp.substeps % 2 == 1 {
                    bindings.push(vec![
                        self.cfg_u.reads(),
                        grp.spec_u.reads(),
                        self.field_tmp.reads(),
                        self.field_cur.writes(),
                    ]);
                    specs.push((&self.pipes.copy_planes, g_cells));
                }
            }

            // 3. Dynamic source preparation + decay + resource weights + exact C.17 injection
            if needs_sources {
                bindings.push(vec![
                    self.cfg_u.reads(),
                    self.cfg_f.reads(),
                    self.sources_buf.writes(),
                ]);
                specs.push((&self.pipes.prepare_sources, Grid::linear(1, 1)));
            }

            bindings.push(vec![
                self.cfg_u.reads(),
                self.cfg_f.reads(),
                self.barrier_buf.reads(),
                self.sources_buf.reads(),
                self.field_cur.writes(),
                self.res_weights.writes(),
                self.queues.writes(),
            ]);
            specs.push((&self.pipes.decay_weights, g_cells));

            if is_sunlight {
                bindings.push(vec![
                    self.cfg_u.reads(),
                    self.cfg_f.reads(),
                    self.barrier_buf.reads(),
                    self.density_buf.reads(),
                    self.res_weights.writes(),
                    self.queues.writes(),
                ]);
                specs.push((&self.pipes.sunlight_weights, g_cols));
            }

            bindings.push(vec![
                self.cfg_u.reads(),
                self.cfg_f.reads(),
                self.barrier_buf.reads(),
                self.res_weights.reads(),
                self.queues.reads(),
                self.field_cur.writes(),
            ]);
            specs.push((&self.pipes.field_inject, g_cells));

            // 4. Phase 1: Directional sensing + 32->H->16 F16 brain + uptake demand
            if self.population > 0 || chunk_ticks > 1 {
                bindings.push(vec![
                    self.cfg_u.reads(),
                    self.cfg_f.reads(),
                    self.field_cur.reads(),
                    self.barrier_buf.reads(),
                    self.bin_head.reads(),
                    self.org_next.reads(),
                    cur_org.reads(),
                    cur_meta.reads(),
                    self.weights_slab.reads(),
                    self.p1_f32.writes(),
                    self.p1_u32.writes(),
                    self.dem_amb.writes(),
                    self.dem_org.writes(),
                ]);
                specs.push((&self.pipes.phase1, g_orgs));
            }

            // 5. Phase 2: Exact INV-04 cell grant ratios & field debit
            bindings.push(vec![
                self.cfg_u.reads(),
                self.dem_amb.reads(),
                self.dem_org.reads(),
                self.field_cur.writes(),
                self.grant_amb.writes(),
                self.grant_org.writes(),
            ]);
            specs.push((&self.pipes.phase2_ratios, g_cells));

            if self.population > 0 || chunk_ticks > 1 {
                // 6. Phase 2b: Commit bioelectric state `s`, contacts & granted energy
                bindings.push(vec![
                    self.cfg_u.reads(),
                    self.grant_amb.reads(),
                    self.grant_org.reads(),
                    self.p1_f32.reads(),
                    self.p1_u32.reads(),
                    cur_org.writes(),
                    cur_meta.writes(),
                ]);
                specs.push((&self.pipes.phase2b_commit, g_orgs));

                // 7. Phase 3a: Steric + asymmetric Particle-Life + INV-05 outflow scales
                bindings.push(vec![
                    self.cfg_u.reads(),
                    self.cfg_f.reads(),
                    self.bin_head.reads(),
                    self.org_next.reads(),
                    cur_org.reads(),
                    self.p1_f32.writes(),
                    self.p1_u32.reads(),
                    self.recv_e.writes(),
                ]);
                specs.push((&self.pipes.phase3a_pairs, g_orgs));

                // 7b. Phase 3b: Unconditional exact donor/victim push of scaled transfers (`INV-03`/`INV-05`)
                bindings.push(vec![
                    self.cfg_u.reads(),
                    self.cfg_f.reads(),
                    self.bin_head.reads(),
                    self.org_next.reads(),
                    cur_org.reads(),
                    self.p1_f32.reads(),
                    self.p1_u32.reads(),
                    self.recv_e.writes(),
                ]);
                specs.push((&self.pipes.phase3b_push, g_orgs));

                // 8. Phase 4: O(1) transfer settle, move, scent, lysis, oriented mitosis
                bindings.push(vec![
                    self.cfg_u.reads(),
                    self.cfg_f.reads(),
                    self.barrier_buf.reads(),
                    self.recv_e.reads(),
                    cur_org.reads(),
                    cur_meta.reads(),
                    self.p1_f32.reads(),
                    self.p1_u32.reads(),
                    nxt_org.writes(),
                    nxt_meta.writes(),
                    self.weights_slab.writes(),
                    self.free_slots.reads(),
                    self.dead_slots.writes(),
                    self.acc_org.writes(),
                    self.acc_scent.writes(),
                    self.queues.writes(),
                ]);
                specs.push((&self.pipes.phase4_settle, g_orgs));

                // 9. Apply accumulated organic spills/lyses & scent traces
                bindings.push(vec![
                    self.cfg_u.reads(),
                    self.barrier_buf.reads(),
                    self.acc_org.reads(),
                    self.acc_scent.reads(),
                    self.field_cur.writes(),
                ]);
                specs.push((&self.pipes.apply_acc, g_cells));

                // 10. Reclaim dead genome slots
                bindings.push(vec![
                    self.cfg_u.reads(),
                    self.dead_slots.reads(),
                    self.free_slots.writes(),
                    self.queues.writes(),
                ]);
                specs.push((&self.pipes.reclaim_dead, g_orgs));

                std::mem::swap(&mut cur_org, &mut nxt_org);
                std::mem::swap(&mut cur_meta, &mut nxt_meta);
            }

            // 11. Advance GPU population, monotonic 64-bit ID base & tick inside `cfg_u`/`queues`
            bindings.push(vec![self.cfg_u.writes(), self.queues.writes()]);
            specs.push((&self.pipes.finalize_tick, Grid::linear(1, 1)));
        }

        let kernels: Vec<Kernel<'_>> = specs
            .into_iter()
            .zip(&bindings)
            .map(|((pipeline, grid), b)| Kernel {
                pipeline,
                bindings: b,
                grid,
            })
            .collect();
        let _ = self.owner.submit_batch(&kernels)?;

        self.org_cur = cur_org;
        self.org_nxt = nxt_org;
        self.meta_cur = cur_meta;
        self.meta_nxt = nxt_meta;

        let mut cfg_back = [0_u32; CFG_U_WORDS];
        self.owner
            .read(self.cfg_u, Purpose::Readback)?
            .read(&mut cfg_back)?;
        self.population = (cfg_back[CU_N_ORGS] as usize).min(self.max_pop);
        self.tick += chunk_ticks as u64;
        Ok(())
    }

    /// Render the committed GPU world directly into an `RGBA8` frame (`width * height * 4` bytes)
    /// without reading back organisms or mutating any committed scientific state (`INV-09` pure).
    ///
    /// Preserves square pixels (`view_w / width == view_h / height`) at the requested `zoom`
    /// (`view_w = world_w / zoom`, `view_h = world_h / zoom` when frame and world share aspect),
    /// so widescreen 16:9 Cinema exports never stretch 3D Voronoi cells. For an explicit world
    /// rectangle, call [`Self::render_frame_viewport_rgba8`].
    ///
    /// # Errors
    /// Returns [`CoreError`] on invalid dimensions or Metal dispatch/readback failure.
    #[expect(
        clippy::too_many_arguments,
        reason = "camera, style, color mode, barrier visibility, and HDR exposure stay explicit"
    )]
    pub fn render_frame_rgba8(
        &mut self,
        width: u32,
        height: u32,
        cam_x: f32,
        cam_y: f32,
        zoom: f32,
        style: V7RenderStyle,
        color_mode: V7ColorMode,
        show_barriers: bool,
        exposure: f32,
    ) -> Result<Vec<u8>, CoreError> {
        if width == 0 || height == 0 {
            return Err(CoreError::LayoutMismatch {
                buffer: "v7 render frame",
                detail: "render width and height must be positive".to_owned(),
            });
        }
        let cfg = self.config.config();
        let zoom_safe = if zoom.is_finite() {
            zoom.max(0.25)
        } else {
            1.0
        };
        let ww = cfg.world.width as f32;
        let wh = cfg.world.height as f32;
        let (view_w, view_h) = if width == height && (ww - wh).abs() <= 1e-6 {
            (ww / zoom_safe, wh / zoom_safe)
        } else {
            let base_scale = ((width as f32) / ww).min((height as f32) / wh) * zoom_safe;
            ((width as f32) / base_scale, (height as f32) / base_scale)
        };
        self.render_frame_viewport_rgba8(
            width,
            height,
            cam_x,
            cam_y,
            view_w,
            view_h,
            style,
            color_mode,
            show_barriers,
            exposure,
        )
    }

    /// Render the committed GPU world directly into an `RGBA8` frame covering an explicit
    /// `(view_w, view_h)` world rectangle centered at `(cam_x, cam_y)` (`INV-09` pure).
    ///
    /// Passing `view_w / width == view_h / height` guarantees square, unstretched 3D beveled-Voronoi
    /// cells edge-to-edge across widescreen Studio viewports and non-square worlds.
    ///
    /// # Errors
    /// Returns [`CoreError`] on invalid dimensions/viewport span or Metal dispatch/readback failure.
    #[expect(
        clippy::too_many_arguments,
        reason = "camera, viewport span, style, color mode, barrier visibility, and HDR exposure stay explicit"
    )]
    pub fn render_frame_viewport_rgba8(
        &mut self,
        width: u32,
        height: u32,
        cam_x: f32,
        cam_y: f32,
        view_w: f32,
        view_h: f32,
        style: V7RenderStyle,
        color_mode: V7ColorMode,
        show_barriers: bool,
        exposure: f32,
    ) -> Result<Vec<u8>, CoreError> {
        if width == 0 || height == 0 {
            return Err(CoreError::LayoutMismatch {
                buffer: "v7 render frame",
                detail: "render width and height must be positive".to_owned(),
            });
        }
        if !(cam_x.is_finite() && cam_y.is_finite()) {
            return Err(CoreError::NumericalInvalid {
                quantity: "v7 render camera",
                detail: format!("camera center ({cam_x}, {cam_y}) must be finite"),
            });
        }
        if !(view_w.is_finite() && view_w > 0.0 && view_h.is_finite() && view_h > 0.0) {
            return Err(CoreError::NumericalInvalid {
                quantity: "v7 render viewport",
                detail: format!("viewport span ({view_w}, {view_h}) must be finite and positive"),
            });
        }
        let pixels = (width as usize)
            .checked_mul(height as usize)
            .ok_or(CoreError::Overflow {
                quantity: "v7 render pixels",
            })?;

        let needs_alloc = match &self.render_cache {
            Some(c) => c.width != width || c.height != height,
            None => true,
        };
        if needs_alloc {
            let rcfg_u = self.owner.zeroed::<u32>(8)?;
            let rcfg_f = self.owner.zeroed::<f32>(12)?;
            let hdr_buf = self.owner.zeroed::<u32>(pixels * 4)?;
            let out_rgba8 = self.owner.zeroed::<u32>(pixels)?;
            self.render_cache = Some(V7RenderCache {
                width,
                height,
                rcfg_u,
                rcfg_f,
                hdr_buf,
                out_rgba8,
            });
        }
        let cache = self
            .render_cache
            .as_ref()
            .ok_or_else(|| CoreError::StateConflict {
                operation: "V7MetalWorld::render_frame_viewport_rgba8",
                detail: "render cache missing after initialization".into(),
            })?;

        let cfg = self.config.config();
        let ww = cfg.world.width as f32;
        let wh = cfg.world.height as f32;
        let r0 = self.v7.physics.cell_radius as f32;
        let clamp_y = self.v7.field.layout == "benthic";
        let eff_zoom = (ww / view_w).min(wh / view_h).max(0.25);

        // Scale-matched automatic regime switch: silky darkfield bioluminescence at 1x-4x wide/macro,
        // true 3D directional-lit clipped-sphere Voronoi microscopy once cell radius >= 3.2 screen pixels.
        let px_per_wu = ((width as f32) / view_w).min((height as f32) / view_h);
        let resolved_style = match style {
            V7RenderStyle::Auto => {
                if r0 * px_per_wu >= 3.2 {
                    V7RenderStyle::OrganicVoronoi
                } else {
                    V7RenderStyle::Darkfield
                }
            }
            other => other,
        };
        let style_code: u32 = match resolved_style {
            V7RenderStyle::Auto => 0,
            V7RenderStyle::Darkfield => 1,
            V7RenderStyle::OrganicVoronoi => 2,
            V7RenderStyle::RawEnergy => 3,
            V7RenderStyle::RawScent => 4,
        };

        let rcfg_u_host: [u32; 8] = [
            width,
            height,
            color_mode as u32,
            u32::from(show_barriers),
            style_code,
            0,
            0,
            0,
        ];
        let rcfg_f_host: [f32; 12] = [
            cam_x,
            cam_y,
            eff_zoom,
            exposure.max(0.05),
            ww,
            wh,
            r0,
            if clamp_y { 1.0 } else { 0.0 },
            view_w,
            view_h,
            0.0,
            0.0,
        ];
        self.owner.write_slice(cache.rcfg_u, 0, &rcfg_u_host)?;
        self.owner.write_slice(cache.rcfg_f, 0, &rcfg_f_host)?;

        let g_pixels = Grid::linear(pixels.div_ceil(THREADS_1D), THREADS_1D);
        let g_hdr = Grid::linear((pixels * 4).div_ceil(THREADS_1D), THREADS_1D);
        let g_orgs = Grid::linear(self.population.max(1).div_ceil(THREADS_1D), THREADS_1D);
        let g_bins = Grid::linear(self.n_bins.div_ceil(THREADS_1D), THREADS_1D);

        let mut bindings: Vec<Vec<Binding>> = Vec::with_capacity(4);
        let mut specs: Vec<(&Pipeline, Grid)> = Vec::with_capacity(4);

        match resolved_style {
            V7RenderStyle::Darkfield | V7RenderStyle::Auto => {
                bindings.push(vec![cache.rcfg_u.reads(), cache.hdr_buf.writes()]);
                specs.push((&self.pipes.render_clear, g_hdr));

                if self.population > 0 {
                    bindings.push(vec![
                        self.cfg_u.reads(),
                        cache.rcfg_u.reads(),
                        cache.rcfg_f.reads(),
                        self.org_cur.reads(),
                        self.meta_cur.reads(),
                        cache.hdr_buf.writes(),
                    ]);
                    specs.push((&self.pipes.render_darkfield_splat, g_orgs));
                }

                bindings.push(vec![
                    self.cfg_u.reads(),
                    cache.rcfg_u.reads(),
                    cache.rcfg_f.reads(),
                    self.barrier_buf.reads(),
                    cache.hdr_buf.reads(),
                    cache.out_rgba8.writes(),
                ]);
                specs.push((&self.pipes.render_tonemap_darkfield, g_pixels));
            }
            V7RenderStyle::OrganicVoronoi => {
                // Rebuild scratch spatial hash on committed `org_cur` without touching any sim state
                bindings.push(vec![self.cfg_u.reads(), self.bin_head.writes()]);
                specs.push((&self.pipes.clear_bins_only, g_bins));

                if self.population > 0 {
                    bindings.push(vec![
                        self.cfg_u.reads(),
                        self.cfg_f.reads(),
                        self.org_cur.reads(),
                        self.bin_head.writes(),
                        self.org_next.writes(),
                    ]);
                    specs.push((&self.pipes.build_bins_only, g_orgs));
                }

                bindings.push(vec![
                    self.cfg_u.reads(),
                    cache.rcfg_u.reads(),
                    cache.rcfg_f.reads(),
                    self.barrier_buf.reads(),
                    self.bin_head.reads(),
                    self.org_next.reads(),
                    self.org_cur.reads(),
                    self.meta_cur.reads(),
                    cache.out_rgba8.writes(),
                ]);
                specs.push((&self.pipes.render_organic_voronoi, g_pixels));
            }
            V7RenderStyle::RawEnergy | V7RenderStyle::RawScent => {
                bindings.push(vec![
                    self.cfg_u.reads(),
                    cache.rcfg_u.reads(),
                    cache.rcfg_f.reads(),
                    self.barrier_buf.reads(),
                    self.field_cur.reads(),
                    cache.out_rgba8.writes(),
                ]);
                specs.push((&self.pipes.render_raw_field, g_pixels));
            }
        }

        let kernels: Vec<Kernel<'_>> = specs
            .into_iter()
            .zip(&bindings)
            .map(|((pipeline, grid), b)| Kernel {
                pipeline,
                bindings: b,
                grid,
            })
            .collect();
        let _ = self.owner.submit_batch(&kernels)?;

        let mut packed = vec![0_u32; pixels];
        self.owner
            .read(cache.out_rgba8, Purpose::Readback)?
            .read(&mut packed)?;

        let mut rgba = Vec::with_capacity(pixels * 4);
        for word in packed {
            rgba.extend_from_slice(&word.to_le_bytes());
        }
        Ok(rgba)
    }

    /// Read cumulative birth/death/refused/next_id counters cheaply from GPU.
    ///
    /// # Errors
    /// Returns [`CoreError`] on Metal readback failure.
    pub fn read_counters(&self) -> Result<V7MetalQueueCounters, CoreError> {
        let mut q = [0_u32; QUEUE_WORDS];
        self.owner
            .read(self.queues, Purpose::Readback)?
            .read(&mut q)?;
        let next_id = u64::from(q[Q_NEXT_ID_LO]) | (u64::from(q[Q_NEXT_ID_HI]) << 32);
        Ok(V7MetalQueueCounters {
            next_organism_id: next_id,
            births: u64::from(q[Q_BIRTHS]),
            somatic_births: u64::from(q[Q_SOM_BIRTHS]),
            deaths: u64::from(q[Q_DEATHS]),
            refused_births: u64::from(q[Q_REFUSED]),
        })
    }

    /// Download the committed 6-plane F32 field (`[E_amb, E_org, C_0..C_3]`).
    ///
    /// # Errors
    /// Returns [`CoreError`] on Metal readback failure.
    pub fn snapshot_field(&self) -> Result<Vec<f32>, CoreError> {
        let mut out = vec![0.0_f32; PLANES * self.cells];
        self.owner
            .read(self.field_cur, Purpose::Readback)?
            .read(&mut out)?;
        Ok(out)
    }

    /// Total conserved field energy (`E_amb + E_org`).
    ///
    /// # Errors
    /// Returns [`CoreError`] on Metal readback failure.
    pub fn field_energy(&self) -> Result<f64, CoreError> {
        let planes = self.snapshot_field()?;
        let n = self.cells;
        let mut fe = 0.0_f64;
        for i in 0..n {
            fe += f64::from(planes[V7_PLANE_E_AMB * n + i])
                + f64::from(planes[V7_PLANE_E_ORG * n + i]);
        }
        Ok(fe)
    }

    fn decode_render_cell(h_org: &[f32], h_meta: &[u32], i: usize) -> V7MetalRenderCell {
        let ob = i * ORG_F32_STRIDE;
        let mb = i * META_U32_STRIDE;
        let id = u64::from(h_meta[mb]) | (u64::from(h_meta[mb + 1]) << 32);
        let lineage = u64::from(h_meta[mb + 2]) | (u64::from(h_meta[mb + 3]) << 32);
        let mut state = [0.0_f32; V7_STATE_LEN];
        let mut prev_state = [0.0_f32; V7_STATE_LEN];
        let mut gene_id = [0.0_f32; V7_STATE_LEN];
        state.copy_from_slice(&h_org[ob + 8..ob + 12]);
        prev_state.copy_from_slice(&h_org[ob + 12..ob + 16]);
        gene_id.copy_from_slice(&h_org[ob + 16..ob + 20]);
        V7MetalRenderCell {
            id,
            lineage,
            generation: h_meta[mb + 4],
            age_ticks: h_meta[mb + 5],
            pos: [h_org[ob], h_org[ob + 1]],
            vel: [h_org[ob + 2], h_org[ob + 3]],
            heading: h_org[ob + 4],
            energy: h_org[ob + 5],
            contacts: h_meta[mb + 8].min(u32::from(u16::MAX)) as u16,
            kin_contacts: h_meta[mb + 9].min(u32::from(u16::MAX)) as u16,
            bite: h_org[ob + 7],
            share: f32::from_bits(h_meta[mb + 10]),
            state,
            prev_state,
            gene_id,
        }
    }

    /// Lightweight pure-projection cell download (`INV-09`) skipping the neural weight slab.
    ///
    /// # Errors
    /// Returns [`CoreError`] on Metal readback failure.
    pub fn snapshot_render_cells(&self) -> Result<Vec<V7MetalRenderCell>, CoreError> {
        let n = self.population;
        if n == 0 {
            return Ok(Vec::new());
        }
        let mut h_org = vec![0.0_f32; n * ORG_F32_STRIDE];
        let mut h_meta = vec![0_u32; n * META_U32_STRIDE];
        self.owner
            .read(self.org_cur, Purpose::Readback)?
            .read(&mut h_org)?;
        self.owner
            .read(self.meta_cur, Purpose::Readback)?
            .read(&mut h_meta)?;

        let mut out = Vec::with_capacity(n);
        for i in 0..n {
            out.push(Self::decode_render_cell(&h_org, &h_meta, i));
        }
        Ok(out)
    }

    /// Pure read-only nearest-organism pick at world position `(wx, wy)` within `max_radius` (`INV-09`).
    ///
    /// Uses toroidal distance on X and toroidal (or non-wrapping for `layout == "benthic"`) distance
    /// on Y, breaking exact distance ties deterministically by smallest stable `id`.
    ///
    /// # Errors
    /// Returns [`CoreError`] on non-finite query inputs or Metal readback failure.
    pub fn inspect_nearest_organism(
        &self,
        wx: f32,
        wy: f32,
        max_radius: f32,
    ) -> Result<Option<V7MetalRenderCell>, CoreError> {
        if !wx.is_finite() || !wy.is_finite() || !max_radius.is_finite() || max_radius < 0.0 {
            return Err(CoreError::NumericalInvalid {
                quantity: "v7 inspect query",
                detail: format!(
                    "expected finite (wx, wy) and non-negative finite max_radius, got ({wx}, {wy}, {max_radius})"
                ),
            });
        }
        let n = self.population;
        if n == 0 {
            return Ok(None);
        }
        let mut h_org = vec![0.0_f32; n * ORG_F32_STRIDE];
        let mut h_meta = vec![0_u32; n * META_U32_STRIDE];
        self.owner
            .read(self.org_cur, Purpose::Readback)?
            .read(&mut h_org)?;
        self.owner
            .read(self.meta_cur, Purpose::Readback)?
            .read(&mut h_meta)?;

        let world_w = self.config.config().world.width;
        let world_h = self.config.config().world.height;
        let clamp_y = self.v7.field.layout == "benthic";
        let qx = f64::from(wx).rem_euclid(world_w);
        let qy = if clamp_y {
            f64::from(wy)
        } else {
            f64::from(wy).rem_euclid(world_h)
        };
        let max_r2 = f64::from(max_radius) * f64::from(max_radius);

        let mut best: Option<(usize, f64, u64)> = None;
        for i in 0..n {
            let ob = i * ORG_F32_STRIDE;
            let ox = f64::from(h_org[ob]);
            let oy = f64::from(h_org[ob + 1]);
            if !ox.is_finite() || !oy.is_finite() {
                continue;
            }
            let mut dx = (ox - qx).abs();
            if dx > 0.5 * world_w {
                dx = world_w - dx;
            }
            let mut dy = (oy - qy).abs();
            if !clamp_y && dy > 0.5 * world_h {
                dy = world_h - dy;
            }
            let d2 = dx * dx + dy * dy;
            if d2 <= max_r2 {
                let mb = i * META_U32_STRIDE;
                let id = u64::from(h_meta[mb]) | (u64::from(h_meta[mb + 1]) << 32);
                let replace = match best {
                    None => true,
                    Some((_, best_d2, best_id)) => d2 < best_d2 || (d2 == best_d2 && id < best_id),
                };
                if replace {
                    best = Some((i, d2, id));
                }
            }
        }
        Ok(best.map(|(i, _, _)| Self::decode_render_cell(&h_org, &h_meta, i)))
    }

    /// Pure read-only lookup of a live organism by stable `id` (`INV-07`, `INV-09`).
    ///
    /// When `id` is no longer live and `fallback_lineage` is `Some(lineage)`, hands off to the
    /// highest-energy living member of that lineage (breaking ties by smallest `id`) and returns
    /// `Ok(Some((cell, true)))`; exact matches return `Ok(Some((cell, false)))`.
    ///
    /// # Errors
    /// Returns [`CoreError`] on Metal readback failure.
    pub fn inspect_organism_by_id(
        &self,
        id: u64,
        fallback_lineage: Option<u64>,
    ) -> Result<Option<(V7MetalRenderCell, bool)>, CoreError> {
        let n = self.population;
        if n == 0 {
            return Ok(None);
        }
        let mut h_org = vec![0.0_f32; n * ORG_F32_STRIDE];
        let mut h_meta = vec![0_u32; n * META_U32_STRIDE];
        self.owner
            .read(self.org_cur, Purpose::Readback)?
            .read(&mut h_org)?;
        self.owner
            .read(self.meta_cur, Purpose::Readback)?
            .read(&mut h_meta)?;

        let mut best_heir: Option<(usize, f32, u64)> = None;
        for i in 0..n {
            let mb = i * META_U32_STRIDE;
            let row_id = u64::from(h_meta[mb]) | (u64::from(h_meta[mb + 1]) << 32);
            if row_id == id {
                return Ok(Some((Self::decode_render_cell(&h_org, &h_meta, i), false)));
            }
            if let Some(target_lin) = fallback_lineage {
                let row_lin = u64::from(h_meta[mb + 2]) | (u64::from(h_meta[mb + 3]) << 32);
                if row_lin == target_lin {
                    let energy = h_org[i * ORG_F32_STRIDE + 5];
                    if !energy.is_finite() {
                        continue;
                    }
                    let replace = match best_heir {
                        None => true,
                        Some((_, best_e, best_id)) => {
                            energy > best_e || (energy == best_e && row_id < best_id)
                        }
                    };
                    if replace {
                        best_heir = Some((i, energy, row_id));
                    }
                }
            }
        }
        Ok(best_heir.map(|(i, _, _)| (Self::decode_render_cell(&h_org, &h_meta, i), true)))
    }

    fn decode_full_organism(
        h_org: &[f32],
        h_meta: &[u32],
        h_weights: &[u32],
        i: usize,
        gslot_offset_words: usize,
        total_params: usize,
    ) -> V7MetalOrganism {
        let ob = i * ORG_F32_STRIDE;
        let mb = i * META_U32_STRIDE;
        let id = u64::from(h_meta[mb]) | (u64::from(h_meta[mb + 1]) << 32);
        let lineage = u64::from(h_meta[mb + 2]) | (u64::from(h_meta[mb + 3]) << 32);
        let words_per_org = total_params.div_ceil(2);

        let mut state = [0.0_f32; V7_STATE_LEN];
        let mut prev_state = [0.0_f32; V7_STATE_LEN];
        let mut gene_id = [0.0_f32; V7_STATE_LEN];
        let mut interact_k = [0.0_f32; V7_K_LEN];
        state.copy_from_slice(&h_org[ob + 8..ob + 12]);
        prev_state.copy_from_slice(&h_org[ob + 12..ob + 16]);
        gene_id.copy_from_slice(&h_org[ob + 16..ob + 20]);
        interact_k.copy_from_slice(&h_org[ob + 20..ob + 36]);

        let mut weights_f16 = Vec::with_capacity(total_params);
        for k in 0..words_per_org {
            let word = h_weights[gslot_offset_words + k];
            weights_f16.push((word & 0xffff) as u16);
            if weights_f16.len() < total_params {
                weights_f16.push((word >> 16) as u16);
            }
        }

        V7MetalOrganism {
            id,
            lineage,
            generation: h_meta[mb + 4],
            age_ticks: h_meta[mb + 5],
            cooldown_ticks: h_meta[mb + 6],
            pos: [f64::from(h_org[ob]), f64::from(h_org[ob + 1])],
            vel: [f64::from(h_org[ob + 2]), f64::from(h_org[ob + 3])],
            heading: f64::from(h_org[ob + 4]),
            energy: f64::from(h_org[ob + 5]),
            last_de: h_org[ob + 6],
            last_contacts: h_meta[mb + 8].min(u32::from(u16::MAX)) as u16,
            last_kin_contacts: h_meta[mb + 9].min(u32::from(u16::MAX)) as u16,
            last_bite: h_org[ob + 7],
            last_share: f32::from_bits(h_meta[mb + 10]),
            state,
            prev_state,
            gene_id,
            interact_k,
            weights_f16,
        }
    }

    /// Pure read-only single-organism full genome & F16 neural weight dump by stable `id` (`INV-09`).
    ///
    /// Reads only through the target organism's weight-slab slot rather than forcing a full-slab
    /// checkpoint download when `gslot < max_pop - 1`, and skips the weight slab entirely if `id`
    /// is not currently alive.
    ///
    /// # Errors
    /// Returns [`CoreError`] on Metal readback failure or out-of-range weight slot.
    pub fn inspect_organism_weights(&self, id: u64) -> Result<Option<V7MetalOrganism>, CoreError> {
        let n = self.population;
        if n == 0 {
            return Ok(None);
        }
        let mut h_meta = vec![0_u32; n * META_U32_STRIDE];
        self.owner
            .read(self.meta_cur, Purpose::Readback)?
            .read(&mut h_meta)?;
        let mut found: Option<(usize, usize)> = None;
        for i in 0..n {
            let mb = i * META_U32_STRIDE;
            let row_id = u64::from(h_meta[mb]) | (u64::from(h_meta[mb + 1]) << 32);
            if row_id == id {
                let gslot = h_meta[mb + 7] as usize;
                if gslot >= self.max_pop {
                    return Err(CoreError::LayoutMismatch {
                        buffer: "v7 metal weight slot",
                        detail: format!("gslot {gslot} out of range for max_pop {}", self.max_pop),
                    });
                }
                found = Some((i, gslot));
                break;
            }
        }
        let Some((i, gslot)) = found else {
            return Ok(None);
        };
        let mut h_org = vec![0.0_f32; n * ORG_F32_STRIDE];
        self.owner
            .read(self.org_cur, Purpose::Readback)?
            .read(&mut h_org)?;
        let words_per_org = self.shape.total_params.div_ceil(2);
        let prefix_words = gslot
            .checked_add(1)
            .and_then(|slots| slots.checked_mul(words_per_org))
            .ok_or_else(|| CoreError::LayoutMismatch {
                buffer: "v7 metal weights prefix",
                detail: format!("overflowing word count for gslot {gslot}"),
            })?;
        let mut h_weights = vec![0_u32; prefix_words];
        self.owner
            .read(self.weights_slab, Purpose::Readback)?
            .read(&mut h_weights)?;
        Ok(Some(Self::decode_full_organism(
            &h_org,
            &h_meta,
            &h_weights,
            i,
            gslot * words_per_org,
            self.shape.total_params,
        )))
    }

    /// Download full state (`planes`, `next_organism_id`, all `V7MetalOrganism`s with F16 weights)
    /// for Checkpoint v10 persistence or Gate G4 CPU parity verification.
    ///
    /// # Errors
    /// Returns [`CoreError`] on Metal readback failure.
    pub fn snapshot_full(&self) -> Result<(Vec<f32>, u64, Vec<V7MetalOrganism>), CoreError> {
        let planes = self.snapshot_field()?;
        let counters = self.read_counters()?;
        let n = self.population;
        if n == 0 {
            return Ok((planes, counters.next_organism_id, Vec::new()));
        }

        let mut h_org = vec![0.0_f32; n * ORG_F32_STRIDE];
        let mut h_meta = vec![0_u32; n * META_U32_STRIDE];
        let words_per_org = self.shape.total_params.div_ceil(2);
        let mut h_weights = vec![0_u32; self.max_pop * words_per_org];

        self.owner
            .read(self.org_cur, Purpose::Readback)?
            .read(&mut h_org)?;
        self.owner
            .read(self.meta_cur, Purpose::Readback)?
            .read(&mut h_meta)?;
        self.owner
            .read(self.weights_slab, Purpose::Readback)?
            .read(&mut h_weights)?;

        let mut orgs = Vec::with_capacity(n);
        for i in 0..n {
            let mb = i * META_U32_STRIDE;
            let gslot = h_meta[mb + 7] as usize;
            if gslot >= self.max_pop {
                return Err(CoreError::LayoutMismatch {
                    buffer: "v7 metal weight slot",
                    detail: format!("gslot {gslot} out of range for max_pop {}", self.max_pop),
                });
            }
            orgs.push(Self::decode_full_organism(
                &h_org,
                &h_meta,
                &h_weights,
                i,
                gslot * words_per_org,
                self.shape.total_params,
            ));
        }

        Ok((planes, counters.next_organism_id, orgs))
    }
}

fn build_v7_diff_group(
    owner: &DeviceOwner,
    p_start: u32,
    p_end: u32,
    diff: f64,
    dt: f64,
    inv_dx2: f64,
    inv_dy2: f64,
) -> Result<V7DiffGroup, CoreError> {
    let (substeps, rx, ry) = if diff <= 0.0 || dt <= 0.0 {
        (0_usize, 0.0_f32, 0.0_f32)
    } else {
        let rx_full = diff * dt * inv_dx2;
        let ry_full = diff * dt * inv_dy2;
        let max_sum = 2.0 * (rx_full + ry_full);
        let subs = if max_sum > 0.45 {
            ((max_sum / 0.45).ceil() as usize).clamp(1, 32)
        } else {
            1
        };
        (
            subs,
            (rx_full / (subs as f64)) as f32,
            (ry_full / (subs as f64)) as f32,
        )
    };
    let spec_u = owner.upload(&[p_start, p_end])?;
    let spec_f = owner.upload(&[rx, ry])?;
    Ok(V7DiffGroup {
        substeps,
        spec_u,
        spec_f,
    })
}
