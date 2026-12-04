//! 100% GPU-resident Apple Silicon Metal 3.0 engine for `field-ecology-v6`
//! ("Continuum Protoplasm", `INV-01`..`INV-07`, `INV-09`..`INV-15`).
//!
//! Keeps the 12-plane coupled fluid/chemical/energy field, 3-level vision pyramid
//! (`L0/L1/L2`), uniform spatial hash (`MAX_BIN_CELLS = 64`), variable-radius
//! organism SoA double buffers, race-free `O(1)` genome free-list, and
//! independent `40 -> H -> 28` F16 neural weight slab resident on Apple Silicon
//! Metal via [`DeviceOwner`] (`#![forbid(unsafe_code)]`). Supports multi-tick
//! single-command-buffer batching for ultra-fast deep evolutionary horizons.

use flife_core::model::{
    FIELD_ECOLOGY_V6_CHEMISTRY_ONLY, FIELD_ECOLOGY_V6_FIXED_CONTROLLER,
    FIELD_ECOLOGY_V6_FRESH_OFFSPRING, V6_CHEM_CHANNELS, V6_FIELD_PLANES, V6_RECURRENT_WIDTH,
};
use flife_core::v6::V6Config;
use flife_core::{CoreError, ValidatedConfig};
use flife_field::grid::FieldGrid;
use flife_field::v6::{V6_PLANE_E_AMB, V6_PLANE_E_ORG, V6_PLANE_UX, V6_PLANE_UY, V6_VISION_PLANES};
use flife_neural::v6_abi::V6BrainShape;
use ft_kernel_metal::compute::{Grid, MathMode, Pipeline};

use crate::owner::{Binding, Buffer, DeviceOwner, Kernel, Limits, Purpose, metal};

/// Complete `field-ecology-v6` Metal Shading Language 3.0 kernel source.
pub const V6_METAL_MSL: &str = include_str!("v6_kernels.metal");

const PLANES: usize = V6_FIELD_PLANES as usize;
const CHEM: usize = V6_CHEM_CHANNELS as usize;
const REC_LEN: usize = V6_RECURRENT_WIDTH as usize;

const ORG_F32_STRIDE: usize = 52; // 13 float4s
const META_U32_STRIDE: usize = 12; // 3 uint4s
const P1_F32_STRIDE: usize = 80; // 20 float4s
const P1_U32_STRIDE: usize = 8; // 2 uint4s
const CFG_U_WORDS: usize = 32;
const CFG_F_WORDS: usize = 72;
const QUEUE_WORDS: usize = 16;

const CU_N_ORGS: usize = 0;
const CU_TICK_LO: usize = 20;
const CU_TICK_HI: usize = 21;

const Q_FREE_TOP: usize = 0;
const Q_NEXT_CNT: usize = 2;
const Q_NEXT_ID_LO: usize = 3;
const Q_NEXT_ID_HI: usize = 4;
const Q_BIRTHS: usize = 5;
const Q_SOM_BIRTHS: usize = 6;
const Q_DEATHS: usize = 7;
const Q_REFUSED: usize = 8;

const THREADS_1D: usize = 256;

/// Plain-data `field-ecology-v6` organism row for GPU upload & full Checkpoint v8 readback.
#[derive(Debug, Clone)]
pub struct V6MetalOrganism {
    /// Stable monotonic organism identity (`INV-07`).
    pub id: u64,
    /// Root founder lineage identity.
    pub lineage: u64,
    /// Mitotic generation count.
    pub generation: u32,
    /// Integer age in ticks.
    pub age_ticks: u32,
    /// Cooldown ticks remaining.
    pub cooldown_ticks: u32,
    /// Continuous world position `[x, y]`.
    pub pos: [f64; 2],
    /// Continuous velocity `[vx, vy]`.
    pub vel: [f64; 2],
    /// Heading angle in radians.
    pub heading: f64,
    /// Dynamic continuous cell radius.
    pub radius: f64,
    /// Free internal ATP energy `E > 0`.
    pub energy: f64,
    /// Conserved structural biomass `E_struct >= 0`.
    pub struct_energy: f64,
    /// Last tick energy delta.
    pub last_de: f32,
    /// Last contact count.
    pub last_contacts: u16,
    /// Last armor effort `[0, 1]`.
    pub last_armor: f32,
    /// Last bite effort `[0, 1]`.
    pub last_bite: f32,
    /// 8D recurrent bioelectric state `h[0..8]`.
    pub h: [f32; REC_LEN],
    /// 8D expressed chemistry `c_eff[0..8]`.
    pub expressed_chem: [f32; CHEM],
    /// 8D genetic baseline chemistry `c_base[0..8]`.
    pub base_chem: [f32; CHEM],
    /// 8D heritable chemical receptor / cross-feeding affinity `affinity[0..8]`.
    pub affinity: [f32; CHEM],
    /// Baseline size preference logit gene.
    pub base_radius_gene: f32,
    /// 8D heritable asymmetric division kick.
    pub epigenetic_kick: [f32; REC_LEN],
    /// Packed IEEE binary16 independent brain weights (`40 -> H -> 28`).
    pub weights_f16: Vec<u16>,
}

/// Lightweight render & scorecard cell row downloaded without reading neural weights (`INV-09`).
#[derive(Debug, Clone, Copy)]
pub struct V6MetalRenderCell {
    /// Stable organism identity.
    pub id: u64,
    /// Root founder lineage identity.
    pub lineage: u64,
    /// Mitotic generation.
    pub generation: u32,
    /// Integer age in ticks.
    pub age_ticks: u32,
    /// Continuous world position `[x, y]`.
    pub pos: [f32; 2],
    /// Continuous velocity `[vx, vy]`.
    pub vel: [f32; 2],
    /// Body heading angle in radians.
    pub heading: f32,
    /// Dynamic continuous cell radius.
    pub radius: f32,
    /// Free internal ATP energy `E > 0`.
    pub energy: f32,
    /// Conserved structural biomass `E_struct >= 0`.
    pub struct_energy: f32,
    /// Touching neighbor contact count.
    pub contacts: u16,
    /// Active armor investment `[0, 1]`.
    pub armor: f32,
    /// Active bite / engulfment effort `[0, 1]`.
    pub bite: f32,
    /// 8D expressed chemistry `c_eff[0..8]`.
    pub expressed_chem: [f32; CHEM],
    /// 8D genetic baseline chemistry `c_base[0..8]`.
    pub base_chem: [f32; CHEM],
    /// 8D chemical receptor affinity `affinity[0..8]`.
    pub affinity: [f32; CHEM],
}

/// Cumulative run counters read cheaply from GPU `queues`.
#[derive(Debug, Clone, Copy, Default)]
pub struct V6MetalQueueCounters {
    /// Next organism identity counter.
    pub next_organism_id: u64,
    /// Cumulative births since GPU world creation.
    pub births: u64,
    /// Cumulative somatic interior births (`contacts >= 2`).
    pub somatic_births: u64,
    /// Cumulative deaths.
    pub deaths: u64,
    /// Cumulative capacity-refused births (`INV-12` — must remain `0`!).
    pub refused_births: u64,
}

struct V6MetalPipelines {
    zero_tick: Pipeline,
    density_bins: Pipeline,
    field_advect: Pipeline,
    field_diffuse: Pipeline,
    copy_planes: Pipeline,
    decay_weights: Pipeline,
    sunlight_weights: Pipeline,
    field_inject: Pipeline,
    pyr_l1: Pipeline,
    pyr_l2: Pipeline,
    phase1: Pipeline,
    phase2_ratios: Pipeline,
    phase2b_commit: Pipeline,
    phase3a_pairs: Pipeline,
    phase4_settle: Pipeline,
    apply_acc: Pipeline,
    reclaim_dead: Pipeline,
    finalize_tick: Pipeline,
}

struct V6DiffGroup {
    substeps: usize,
    spec_u: Buffer<u32>,
    spec_f: Buffer<f32>,
}

/// 100% GPU-resident Apple Silicon Metal 3.0 simulation world for `field-ecology-v6`.
pub struct V6MetalWorld {
    owner: DeviceOwner,
    pipes: V6MetalPipelines,
    config: ValidatedConfig,
    v6: V6Config,
    shape: V6BrainShape,
    gx: usize,
    cells: usize,
    n_bins: usize,
    l1_cells: usize,
    l2_cells: usize,
    max_pop: usize,
    tick: u64,
    population: usize,
    cfg_u_host: [u32; CFG_U_WORDS],
    cfg_u: Buffer<u32>,
    cfg_f: Buffer<f32>,
    field_cur: Buffer<f32>,
    field_work: Buffer<f32>,
    field_tmp: Buffer<f32>,
    barrier_buf: Buffer<u32>,
    density_buf: Buffer<u32>,
    mip_l1: Buffer<f32>,
    mip_l2: Buffer<f32>,
    dem_amb: Buffer<u32>,
    dem_org: Buffer<u32>,
    grant_amb: Buffer<f32>,
    grant_org: Buffer<f32>,
    acc_e_org: Buffer<u32>,
    acc_chem: Buffer<u32>,
    acc_u: Buffer<u32>,
    res_weights: Buffer<f32>,
    bin_counts: Buffer<u32>,
    bin_entries: Buffer<u32>,
    org_cur: Buffer<f32>,
    org_nxt: Buffer<f32>,
    meta_cur: Buffer<u32>,
    meta_nxt: Buffer<u32>,
    p1_f32: Buffer<f32>,
    p1_u32: Buffer<u32>,
    weights_slab: Buffer<u32>,
    free_slots: Buffer<u32>,
    dead_slots: Buffer<u32>,
    queues: Buffer<u32>,
    diff_energy: V6DiffGroup,
    diff_chem: V6DiffGroup,
    diff_fluid: V6DiffGroup,
}

impl V6MetalWorld {
    /// Upload an initial or Checkpoint-v8-restored `field-ecology-v6` world onto Apple Metal.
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
        initial_organisms: &[V6MetalOrganism],
    ) -> Result<Self, CoreError> {
        let cfg = config.config();
        let v6 = cfg.v6.clone().ok_or_else(|| CoreError::StateConflict {
            operation: "V6MetalWorld::new",
            detail: "configuration does not contain [v6]".into(),
        })?;
        let hidden = cfg.controller.hidden_widths.first().copied().unwrap_or(24);
        let shape = V6BrainShape::new(hidden)?;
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
                buffer: "metal v6 initial field",
                detail: format!(
                    "expected {} F32 values ({PLANES} planes x {cells} cells), got {}",
                    PLANES * cells,
                    initial_planes.len()
                ),
            });
        }
        if barrier.len() != cells {
            return Err(CoreError::LayoutMismatch {
                buffer: "metal v6 barrier",
                detail: format!("expected {cells} barrier cells, got {}", barrier.len()),
            });
        }
        let max_pop = usize::try_from(cfg.population.maximum_count).map_err(|_| {
            CoreError::Overflow {
                quantity: "metal v6 maximum_count",
            }
        })?;
        let n_init = initial_organisms.len();
        if n_init > max_pop {
            return Err(CoreError::LayoutMismatch {
                buffer: "metal v6 initial organisms",
                detail: format!("initial count {n_init} exceeds maximum_count {max_pop}"),
            });
        }

        let r0 = v6.tissue.base_radius;
        let r_min = r0 * v6.tissue.min_radius_mult;
        let r_max = r0 * v6.tissue.max_radius_mult;
        let adh_mult = v6.tissue.adhesion_range_mult;
        let bin_size = (2.0 * r_max * adh_mult).max(3.0 * r0);
        let bx = ((cfg.world.width / bin_size).floor() as usize).max(1);
        let by = ((cfg.world.height / bin_size).floor() as usize).max(1);
        let n_bins = bx * by;

        let l1_w = (gx / 2).max(1);
        let l1_h = (gy / 2).max(1);
        let l2_w = (l1_w / 2).max(1);
        let l2_h = (l1_h / 2).max(1);
        let l1_cells = l1_w * l1_h;
        let l2_cells = l2_w * l2_h;

        let dt = config.report().timestep.seconds_per_tick();
        let cooldown_ticks = (cfg.reproduction.cooldown_seconds / dt).round().max(1.0) as u32;
        let clamp_y = v6.fluid.layout == "benthic";
        let res_mode: u32 = match v6.ecology.resource_mode.as_str() {
            "sunlight" => 1,
            "uniform-sparse" => 2,
            _ => 0,
        };
        let variant_u: u32 = match cfg.model.as_str() {
            FIELD_ECOLOGY_V6_CHEMISTRY_ONLY => 1,
            FIELD_ECOLOGY_V6_FRESH_OFFSPRING => 2,
            FIELD_ECOLOGY_V6_FIXED_CONTROLLER => 3,
            _ => 0,
        };

        let barrier_u32: Vec<u32> = barrier.iter().map(|&b| u32::from(b != 0)).collect();
        let open_cells = barrier_u32.iter().filter(|&&b| b == 0).count().max(1);

        let owner = DeviceOwner::open(Limits::UNBOUNDED)?;
        let library = owner.library(V6_METAL_MSL, MathMode::Safe)?;
        let pipe = |name: &'static str| -> Result<Pipeline, CoreError> {
            library.pipeline(name).map_err(metal)
        };
        let pipes = V6MetalPipelines {
            zero_tick: pipe("v6_zero_tick_buffers")?,
            density_bins: pipe("v6_density_and_bins")?,
            field_advect: pipe("v6_field_advect")?,
            field_diffuse: pipe("v6_field_diffuse")?,
            copy_planes: pipe("v6_copy_planes")?,
            decay_weights: pipe("v6_field_decay_and_weights")?,
            sunlight_weights: pipe("v6_sunlight_weights")?,
            field_inject: pipe("v6_field_inject")?,
            pyr_l1: pipe("v6_pyr_l1")?,
            pyr_l2: pipe("v6_pyr_l2")?,
            phase1: pipe("v6_phase1_sense_infer")?,
            phase2_ratios: pipe("v6_phase2_uptake_ratios")?,
            phase2b_commit: pipe("v6_phase2b_commit_uptake")?,
            phase3a_pairs: pipe("v6_phase3a_pair_forces")?,
            phase4_settle: pipe("v6_phase4_settle_lifecycle")?,
            apply_acc: pipe("v6_apply_field_acc")?,
            reclaim_dead: pipe("v6_reclaim_dead")?,
            finalize_tick: pipe("v6_finalize_tick")?,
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
        cfg_u_host[9] = u32::from(v6.tissue.adhesion_enabled);
        cfg_u_host[10] = u32::from(v6.fluid.fluid_enabled);
        cfg_u_host[11] = u32::from(v6.fluid.chem_enabled);
        cfg_u_host[12] = u32::from(v6.fluid.far_vision_enabled);
        cfg_u_host[13] = u32::from(v6.ecology.predation_enabled);
        cfg_u_host[14] = res_mode;
        cfg_u_host[15] = v6.ecology.plume_count.max(1);
        cfg_u_host[16] = u32::from(clamp_y);
        cfg_u_host[17] = open_cells as u32;
        cfg_u_host[18] = (cfg.seed & 0xffff_ffff) as u32;
        cfg_u_host[19] = (cfg.seed >> 32) as u32;
        cfg_u_host[20] = (initial_tick & 0xffff_ffff) as u32;
        cfg_u_host[21] = (initial_tick >> 32) as u32;
        cfg_u_host[22] = cooldown_ticks;
        cfg_u_host[23] = l1_w as u32;
        cfg_u_host[24] = l1_h as u32;
        cfg_u_host[25] = l2_w as u32;
        cfg_u_host[26] = l2_h as u32;

        let mut cfg_f_host = [0.0_f32; CFG_F_WORDS];
        cfg_f_host[0] = cfg.world.width as f32;
        cfg_f_host[1] = cfg.world.height as f32;
        cfg_f_host[2] = dt as f32;
        cfg_f_host[3] = r0 as f32;
        cfg_f_host[4] = r_min as f32;
        cfg_f_host[5] = r_max as f32;
        cfg_f_host[6] = (1.0 - (-v6.tissue.radius_growth_rate * dt).exp()) as f32;
        cfg_f_host[7] = v6.tissue.struct_energy_base as f32;
        cfg_f_host[8] = v6.tissue.repulsion_stiffness as f32;
        cfg_f_host[9] = adh_mult as f32;
        cfg_f_host[10] = v6.tissue.adhesion_kin_strength as f32;
        cfg_f_host[11] = v6.tissue.adhesion_hetero_strength as f32;
        cfg_f_host[12] = v6.tissue.viscoelastic_damping as f32;
        cfg_f_host[13] = v6.tissue.atp_conductance as f32;
        cfg_f_host[14] = v6.tissue.max_transfer_fraction as f32;
        cfg_f_host[15] = v6.tissue.h_diffusion as f32;
        cfg_f_host[16] = v6.tissue.h_update_rate as f32;
        cfg_f_host[17] = v6.tissue.epi_modulation_strength as f32;
        cfg_f_host[18] = v6.tissue.asymmetric_division_kick as f32;
        cfg_f_host[19] = v6.fluid.field_advection as f32;
        cfg_f_host[20] = v6.fluid.fluid_coupling as f32;
        cfg_f_host[21] = (-v6.fluid.drag_rate * dt).exp() as f32;
        cfg_f_host[22] = v6.fluid.max_acceleration as f32;
        cfg_f_host[23] = v6.fluid.max_speed as f32;
        cfg_f_host[24] = v6.fluid.turn_rate_limit as f32;
        cfg_f_host[25] = v6.fluid.active_work_cost as f32;
        cfg_f_host[26] = v6.fluid.gravity as f32;
        cfg_f_host[27] = v6.fluid.chem_force_strength as f32;
        cfg_f_host[28] = v6.fluid.chem_toxicity_rate as f32;
        cfg_f_host[29] = v6.fluid.chem_toxicity_threshold as f32;
        cfg_f_host[30] = v6.fluid.metabolic_shed_rate as f32;
        cfg_f_host[31] = v6.fluid.active_emit_energy_rate as f32;
        cfg_f_host[32] = v6.fluid.emit_signal_per_energy as f32;
        cfg_f_host[33] = (-cfg.world.decay_per_second.max(0.0) * dt).exp() as f32;
        cfg_f_host[34] = (-v6.ecology.organic_decay_per_second.max(0.0) * dt).exp() as f32;
        cfg_f_host[35] = (-v6.fluid.chem_decay_per_second.max(0.0) * dt).exp() as f32;
        cfg_f_host[36] = (-v6.fluid.fluid_damping.max(0.0) * dt).exp() as f32;
        cfg_f_host[37] = v6.ecology.power_per_area as f32;
        cfg_f_host[38] = v6.ecology.plume_radius as f32;
        cfg_f_host[39] = v6.ecology.plume_speed as f32;
        cfg_f_host[40] = v6.ecology.background_fraction as f32;
        cfg_f_host[41] = v6.ecology.canopy_shading as f32;
        cfg_f_host[42] = cfg.chemistry.uptake_capacity_per_second as f32;
        cfg_f_host[43] = v6.ecology.organic_uptake_multiplier as f32;
        cfg_f_host[44] = cfg.costs.basal_energy_per_second as f32;
        cfg_f_host[45] = v6.ecology.interior_basal_fraction as f32;
        cfg_f_host[46] = v6.ecology.bite_rate_per_second as f32;
        cfg_f_host[47] = v6.ecology.kin_mismatch_threshold as f32;
        cfg_f_host[48] = v6.ecology.predation_efficiency as f32;
        cfg_f_host[49] = v6.ecology.armor_damage_reduction as f32;
        cfg_f_host[50] = v6.ecology.armor_maintenance_per_second as f32;
        cfg_f_host[51] = v6.ecology.bite_maintenance_per_second as f32;
        cfg_f_host[52] = v6.ecology.senescence_scale_seconds as f32;
        cfg_f_host[53] = v6.ecology.senescence_max_multiplier as f32;
        cfg_f_host[54] = v6.ecology.somatic_weight_probability as f32;
        cfg_f_host[55] = v6.ecology.germline_weight_probability as f32;
        cfg_f_host[56] = v6.ecology.weight_std as f32;
        cfg_f_host[57] = v6.ecology.macro_mutation_probability as f32;
        cfg_f_host[58] = v6.ecology.trait_std as f32;
        cfg_f_host[59] = cfg.costs.birth_energy as f32;
        cfg_f_host[60] = cfg.reproduction.maximum_attempt_rate_per_second as f32;
        cfg_f_host[61] = cfg.reproduction.minimum_parent_energy_before_attempt as f32;
        cfg_f_host[62] = cfg.reproduction.minimum_child_energy as f32;
        cfg_f_host[63] = cfg.reproduction.minimum_parent_energy_after_split as f32;
        cfg_f_host[64] = cfg.reproduction.minimum_child_fraction as f32;
        cfg_f_host[65] = cfg.reproduction.maximum_child_fraction as f32;

        // Pack initial organisms + F16 weights (2 halves per u32)
        let mut h_org = vec![0.0_f32; max_pop * ORG_F32_STRIDE];
        let mut h_meta = vec![0_u32; max_pop * META_U32_STRIDE];
        let words_per_org = shape.total_params.div_ceil(2);
        let mut h_weights = vec![0_u32; max_pop * words_per_org];

        for (i, o) in initial_organisms.iter().enumerate() {
            if o.weights_f16.len() != shape.total_params {
                return Err(CoreError::LayoutMismatch {
                    buffer: "metal v6 organism weights",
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
            h_org[ob + 5] = o.radius as f32;
            h_org[ob + 6] = o.energy as f32;
            h_org[ob + 7] = o.struct_energy as f32;
            h_org[ob + 8] = o.last_de;
            h_org[ob + 9] = o.last_armor;
            h_org[ob + 10] = o.last_bite;
            h_org[ob + 11] = o.base_radius_gene;
            h_org[ob + 12..ob + 20].copy_from_slice(&o.h);
            h_org[ob + 20..ob + 28].copy_from_slice(&o.expressed_chem);
            h_org[ob + 28..ob + 36].copy_from_slice(&o.base_chem);
            h_org[ob + 36..ob + 44].copy_from_slice(&o.affinity);
            h_org[ob + 44..ob + 52].copy_from_slice(&o.epigenetic_kick);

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
        let inv_h2 = 1.0 / (dx * dx).min(dy * dy);

        let diff_energy = build_diff_group(&owner, 0, 2, cfg.world.diffusion.max(0.0), dt, inv_h2)?;
        let diff_chem = build_diff_group(
            &owner,
            2,
            8,
            if v6.fluid.chem_enabled {
                v6.fluid.chem_diffusion.max(0.0)
            } else {
                0.0
            },
            dt,
            inv_h2,
        )?;
        let diff_fluid = build_diff_group(
            &owner,
            10,
            2,
            if v6.fluid.fluid_enabled {
                v6.fluid.fluid_viscosity.max(0.0)
            } else {
                0.0
            },
            dt,
            inv_h2,
        )?;

        let cfg_u = owner.upload(&cfg_u_host)?;
        let cfg_f = owner.upload(&cfg_f_host)?;
        let field_cur = owner.upload(initial_planes)?;
        let field_work = owner.zeroed::<f32>(PLANES * cells)?;
        let field_tmp = owner.zeroed::<f32>(PLANES * cells)?;
        let barrier_buf = owner.upload(&barrier_u32)?;
        let density_buf = owner.zeroed::<u32>(cells)?;
        let mip_l1 = owner.zeroed::<f32>(V6_VISION_PLANES * l1_cells)?;
        let mip_l2 = owner.zeroed::<f32>(V6_VISION_PLANES * l2_cells)?;
        let dem_amb = owner.zeroed::<u32>(cells)?;
        let dem_org = owner.zeroed::<u32>(cells)?;
        let grant_amb = owner.zeroed::<f32>(cells)?;
        let grant_org = owner.zeroed::<f32>(cells)?;
        let acc_e_org = owner.zeroed::<u32>(cells)?;
        let acc_chem = owner.zeroed::<u32>(CHEM * cells)?;
        let acc_u = owner.zeroed::<u32>(2 * cells)?;
        let res_weights = owner.zeroed::<f32>(cells)?;
        let bin_counts = owner.zeroed::<u32>(n_bins)?;
        let bin_entries = owner.zeroed::<u32>(max_pop)?;

        let org_cur = owner.upload(&h_org)?;
        let org_nxt = owner.zeroed::<f32>(max_pop * ORG_F32_STRIDE)?;
        let meta_cur = owner.upload(&h_meta)?;
        let meta_nxt = owner.zeroed::<u32>(max_pop * META_U32_STRIDE)?;
        let p1_f32 = owner.zeroed::<f32>(max_pop * P1_F32_STRIDE)?;
        let p1_u32 = owner.zeroed::<u32>(max_pop * P1_U32_STRIDE)?;
        let weights_slab = owner.upload(&h_weights)?;
        let free_slots = owner.upload(&h_free)?;
        let dead_slots = owner.zeroed::<u32>(max_pop)?;
        let queues = owner.upload(&h_queues)?;

        Ok(Self {
            owner,
            pipes,
            config,
            v6,
            shape,
            gx,
            cells,
            n_bins,
            l1_cells,
            l2_cells,
            max_pop,
            tick: initial_tick,
            population: n_init,
            cfg_u_host,
            cfg_u,
            cfg_f,
            field_cur,
            field_work,
            field_tmp,
            barrier_buf,
            density_buf,
            mip_l1,
            mip_l2,
            dem_amb,
            dem_org,
            grant_amb,
            grant_org,
            acc_e_org,
            acc_chem,
            acc_u,
            res_weights,
            bin_counts,
            bin_entries,
            org_cur,
            org_nxt,
            meta_cur,
            meta_nxt,
            p1_f32,
            p1_u32,
            weights_slab,
            free_slots,
            dead_slots,
            queues,
            diff_energy,
            diff_chem,
            diff_fluid,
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

    /// Active `[v6]` configuration.
    #[must_use]
    pub const fn v6_config(&self) -> &V6Config {
        &self.v6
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
            let chunk = remaining.min(16) as usize;
            self.step_chunk(chunk)?;
            remaining -= chunk as u64;
        }
        Ok(())
    }

    #[expect(
        clippy::too_many_lines,
        reason = "single batched Metal command buffer chains all V6 phases cleanly across ticks"
    )]
    fn step_chunk(&mut self, chunk_ticks: usize) -> Result<(), CoreError> {
        if chunk_ticks == 0 {
            return Ok(());
        }
        self.cfg_u_host[CU_N_ORGS] = self.population as u32;
        self.cfg_u_host[CU_TICK_LO] = (self.tick & 0xffff_ffff) as u32;
        self.cfg_u_host[CU_TICK_HI] = (self.tick >> 32) as u32;
        self.owner.write_slice(self.cfg_u, 0, &self.cfg_u_host)?;

        let zero_span = (CHEM * self.cells).max(self.n_bins);
        let g_zero = Grid::linear(zero_span.div_ceil(THREADS_1D), THREADS_1D);
        let g_cells = Grid::linear(self.cells.div_ceil(THREADS_1D), THREADS_1D);
        let g_cols = Grid::linear(self.gx.div_ceil(THREADS_1D), THREADS_1D);
        let g_l1 = Grid::linear(
            (V6_VISION_PLANES * self.l1_cells).div_ceil(THREADS_1D),
            THREADS_1D,
        );
        let g_l2 = Grid::linear(
            (V6_VISION_PLANES * self.l2_cells).div_ceil(THREADS_1D),
            THREADS_1D,
        );

        // Conservative upper bound on live population during this chunk so newborns inside the
        // batch are never under-dispatched; idle threads return immediately on `i >= CU_N_ORGS`.
        let dispatch_pop = if chunk_ticks == 1 {
            self.population.max(1)
        } else {
            self.population
                .saturating_mul(2)
                .max(self.population + chunk_ticks * 256)
                .min(self.max_pop)
                .max(1)
        };
        let g_orgs = Grid::linear(dispatch_pop.div_ceil(THREADS_1D), THREADS_1D);
        let is_sunlight = self.v6.ecology.resource_mode == "sunlight";

        let mut bindings: Vec<Vec<Binding>> = Vec::with_capacity(chunk_ticks * 24);
        let mut specs: Vec<(&Pipeline, Grid)> = Vec::with_capacity(chunk_ticks * 24);

        let mut cur_org = self.org_cur;
        let mut nxt_org = self.org_nxt;
        let mut cur_meta = self.meta_cur;
        let mut nxt_meta = self.meta_nxt;

        for _ in 0..chunk_ticks {
            // 0. Zero tick accumulators & bin counts
            bindings.push(vec![
                self.cfg_u.reads(),
                self.bin_counts.writes(),
                self.density_buf.writes(),
                self.dem_amb.writes(),
                self.dem_org.writes(),
                self.acc_e_org.writes(),
                self.acc_chem.writes(),
                self.acc_u.writes(),
                self.queues.writes(),
            ]);
            specs.push((&self.pipes.zero_tick, g_zero));

            // 1. Spatial bins + biomass density
            if self.population > 0 || chunk_ticks > 1 {
                bindings.push(vec![
                    self.cfg_u.reads(),
                    self.cfg_f.reads(),
                    cur_org.reads(),
                    self.barrier_buf.reads(),
                    self.bin_counts.writes(),
                    self.bin_entries.writes(),
                    self.density_buf.writes(),
                ]);
                specs.push((&self.pipes.density_bins, g_orgs));
            }

            // 2. Conservative upwind advection (`field_cur -> field_work`)
            bindings.push(vec![
                self.cfg_u.reads(),
                self.cfg_f.reads(),
                self.field_cur.reads(),
                self.barrier_buf.reads(),
                self.field_work.writes(),
            ]);
            specs.push((&self.pipes.field_advect, g_cells));

            // 3. Subcycled Neumann diffusion (`field_work -> ... -> field_cur`)
            for grp in [&self.diff_energy, &self.diff_chem, &self.diff_fluid] {
                if grp.substeps == 0 {
                    bindings.push(vec![
                        self.cfg_u.reads(),
                        grp.spec_u.reads(),
                        self.field_work.reads(),
                        self.field_cur.writes(),
                    ]);
                    specs.push((&self.pipes.copy_planes, g_cells));
                } else {
                    let mut src = self.field_work;
                    for s in 0..grp.substeps {
                        let rem = grp.substeps - 1 - s;
                        let dst = if rem == 0 {
                            self.field_cur
                        } else if rem % 2 == 1 {
                            self.field_tmp
                        } else {
                            self.field_cur
                        };
                        bindings.push(vec![
                            self.cfg_u.reads(),
                            grp.spec_u.reads(),
                            grp.spec_f.reads(),
                            src.reads(),
                            self.barrier_buf.reads(),
                            dst.writes(),
                        ]);
                        specs.push((&self.pipes.field_diffuse, g_cells));
                        src = dst;
                    }
                }
            }

            // 4. Decay + source weights + exact C.17 ambient injection
            bindings.push(vec![
                self.cfg_u.reads(),
                self.cfg_f.reads(),
                self.field_cur.writes(),
                self.barrier_buf.reads(),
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

            // 5. Vision pyramid (`L0 -> L1 -> L2`)
            bindings.push(vec![
                self.cfg_u.reads(),
                self.field_cur.reads(),
                self.density_buf.reads(),
                self.mip_l1.writes(),
            ]);
            specs.push((&self.pipes.pyr_l1, g_l1));

            bindings.push(vec![
                self.cfg_u.reads(),
                self.mip_l1.reads(),
                self.mip_l2.writes(),
            ]);
            specs.push((&self.pipes.pyr_l2, g_l2));

            // 6. Phase 1: Sense + 40->H->28 F16 brain + Uptake demand
            if self.population > 0 || chunk_ticks > 1 {
                bindings.push(vec![
                    self.cfg_u.reads(),
                    self.cfg_f.reads(),
                    cur_org.reads(),
                    cur_meta.reads(),
                    self.field_cur.reads(),
                    self.mip_l1.reads(),
                    self.mip_l2.reads(),
                    self.barrier_buf.reads(),
                    self.bin_counts.reads(),
                    self.bin_entries.reads(),
                    self.weights_slab.reads(),
                    self.p1_f32.writes(),
                    self.p1_u32.writes(),
                    self.dem_amb.writes(),
                    self.dem_org.writes(),
                ]);
                specs.push((&self.pipes.phase1, g_orgs));
            }

            // 7. Phase 2: Proportional E_amb + E_org grants & field debit
            bindings.push(vec![
                self.cfg_u.reads(),
                self.dem_amb.reads(),
                self.dem_org.reads(),
                self.grant_amb.writes(),
                self.grant_org.writes(),
                self.field_cur.writes(),
            ]);
            specs.push((&self.pipes.phase2_ratios, g_cells));

            if self.population > 0 || chunk_ticks > 1 {
                // 8. Phase 2b: Commit h/c_eff/contacts & credit uptake energy
                bindings.push(vec![
                    self.cfg_u.reads(),
                    cur_org.writes(),
                    cur_meta.writes(),
                    self.p1_f32.writes(),
                    self.p1_u32.reads(),
                    self.grant_amb.reads(),
                    self.grant_org.reads(),
                ]);
                specs.push((&self.pipes.phase2b_commit, g_orgs));

                // 9. Phase 3a: Pairwise tissue forces + INV-05 scales
                bindings.push(vec![
                    self.cfg_u.reads(),
                    self.cfg_f.reads(),
                    cur_org.reads(),
                    self.bin_counts.reads(),
                    self.bin_entries.reads(),
                    self.p1_f32.writes(),
                ]);
                specs.push((&self.pipes.phase3a_pairs, g_orgs));

                // 10. Phase 3b + 4: Settle, moat, remodel, fluid, secretion, mitosis, death
                bindings.push(vec![
                    self.cfg_u.reads(),
                    self.cfg_f.reads(),
                    cur_org.reads(),
                    cur_meta.reads(),
                    self.p1_f32.reads(),
                    self.p1_u32.reads(),
                    self.barrier_buf.reads(),
                    self.bin_counts.reads(),
                    self.bin_entries.reads(),
                    self.weights_slab.writes(),
                    nxt_org.writes(),
                    nxt_meta.writes(),
                    self.acc_e_org.writes(),
                    self.acc_chem.writes(),
                    self.acc_u.writes(),
                    self.queues.writes(),
                    self.free_slots.writes(),
                    self.dead_slots.writes(),
                ]);
                specs.push((&self.pipes.phase4_settle, g_orgs));

                // 11. Apply post-motion field deposits
                bindings.push(vec![
                    self.cfg_u.reads(),
                    self.barrier_buf.reads(),
                    self.acc_e_org.reads(),
                    self.acc_chem.reads(),
                    self.acc_u.reads(),
                    self.field_cur.writes(),
                ]);
                specs.push((&self.pipes.apply_acc, g_cells));

                // 12. Reclaim dead genome slots
                bindings.push(vec![
                    self.queues.writes(),
                    self.free_slots.writes(),
                    self.dead_slots.reads(),
                ]);
                specs.push((&self.pipes.reclaim_dead, g_orgs));

                std::mem::swap(&mut cur_org, &mut nxt_org);
                std::mem::swap(&mut cur_meta, &mut nxt_meta);
            }

            // 13. Advance GPU population & tick inside `cfg_u`
            bindings.push(vec![self.cfg_u.writes(), self.queues.reads()]);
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

    /// Read cumulative birth/death/refused/next_id counters cheaply from GPU.
    ///
    /// # Errors
    /// Returns [`CoreError`] on Metal readback failure.
    pub fn read_counters(&self) -> Result<V6MetalQueueCounters, CoreError> {
        let mut q = [0_u32; QUEUE_WORDS];
        self.owner
            .read(self.queues, Purpose::Readback)?
            .read(&mut q)?;
        let next_id = u64::from(q[Q_NEXT_ID_LO]) | (u64::from(q[Q_NEXT_ID_HI]) << 32);
        Ok(V6MetalQueueCounters {
            next_organism_id: next_id,
            births: u64::from(q[Q_BIRTHS]),
            somatic_births: u64::from(q[Q_SOM_BIRTHS]),
            deaths: u64::from(q[Q_DEATHS]),
            refused_births: u64::from(q[Q_REFUSED]),
        })
    }

    /// Download the committed 12-plane F32 field (`[E_amb, E_org, M[0..8], u_x, u_y]`).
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

    /// Download total conserved field energy (`E_amb + E_org`) and fluid RMS speed.
    ///
    /// # Errors
    /// Returns [`CoreError`] on Metal readback failure.
    pub fn field_energy_and_fluid_rms(&self) -> Result<(f64, f64), CoreError> {
        let planes = self.snapshot_field()?;
        let n = self.cells;
        let mut fe = 0.0_f64;
        let mut u2 = 0.0_f64;
        for i in 0..n {
            fe += f64::from(planes[V6_PLANE_E_AMB * n + i])
                + f64::from(planes[V6_PLANE_E_ORG * n + i]);
            let ux = f64::from(planes[V6_PLANE_UX * n + i]);
            let uy = f64::from(planes[V6_PLANE_UY * n + i]);
            u2 += ux * ux + uy * uy;
        }
        Ok((fe, (u2 / n as f64).sqrt()))
    }

    /// Lightweight pure-projection cell download (`INV-09`) skipping the neural weight slab.
    ///
    /// # Errors
    /// Returns [`CoreError`] on Metal readback failure.
    pub fn snapshot_render_cells(&self) -> Result<Vec<V6MetalRenderCell>, CoreError> {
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
            let ob = i * ORG_F32_STRIDE;
            let mb = i * META_U32_STRIDE;
            let id = u64::from(h_meta[mb]) | (u64::from(h_meta[mb + 1]) << 32);
            let lineage = u64::from(h_meta[mb + 2]) | (u64::from(h_meta[mb + 3]) << 32);
            let mut c_eff = [0.0_f32; CHEM];
            let mut c_base = [0.0_f32; CHEM];
            let mut aff = [0.0_f32; CHEM];
            c_eff.copy_from_slice(&h_org[ob + 20..ob + 28]);
            c_base.copy_from_slice(&h_org[ob + 28..ob + 36]);
            aff.copy_from_slice(&h_org[ob + 36..ob + 44]);
            out.push(V6MetalRenderCell {
                id,
                lineage,
                generation: h_meta[mb + 4],
                age_ticks: h_meta[mb + 5],
                pos: [h_org[ob], h_org[ob + 1]],
                vel: [h_org[ob + 2], h_org[ob + 3]],
                heading: h_org[ob + 4],
                radius: h_org[ob + 5],
                energy: h_org[ob + 6],
                struct_energy: h_org[ob + 7],
                contacts: h_meta[mb + 8].min(u32::from(u16::MAX)) as u16,
                armor: h_org[ob + 9],
                bite: h_org[ob + 10],
                expressed_chem: c_eff,
                base_chem: c_base,
                affinity: aff,
            });
        }
        Ok(out)
    }

    fn decode_full_organism(
        h_org: &[f32],
        h_meta: &[u32],
        h_weights: &[u32],
        i: usize,
        gslot_offset_words: usize,
        total_params: usize,
    ) -> V6MetalOrganism {
        let ob = i * ORG_F32_STRIDE;
        let mb = i * META_U32_STRIDE;
        let id = u64::from(h_meta[mb]) | (u64::from(h_meta[mb + 1]) << 32);
        let lineage = u64::from(h_meta[mb + 2]) | (u64::from(h_meta[mb + 3]) << 32);
        let words_per_org = total_params.div_ceil(2);

        let mut h = [0.0_f32; REC_LEN];
        let mut c_eff = [0.0_f32; CHEM];
        let mut c_base = [0.0_f32; CHEM];
        let mut aff = [0.0_f32; CHEM];
        let mut kick = [0.0_f32; REC_LEN];
        h.copy_from_slice(&h_org[ob + 12..ob + 20]);
        c_eff.copy_from_slice(&h_org[ob + 20..ob + 28]);
        c_base.copy_from_slice(&h_org[ob + 28..ob + 36]);
        aff.copy_from_slice(&h_org[ob + 36..ob + 44]);
        kick.copy_from_slice(&h_org[ob + 44..ob + 52]);

        let mut weights_f16 = Vec::with_capacity(total_params);
        for k in 0..words_per_org {
            let word = h_weights[gslot_offset_words + k];
            weights_f16.push((word & 0xffff) as u16);
            if weights_f16.len() < total_params {
                weights_f16.push((word >> 16) as u16);
            }
        }

        V6MetalOrganism {
            id,
            lineage,
            generation: h_meta[mb + 4],
            age_ticks: h_meta[mb + 5],
            cooldown_ticks: h_meta[mb + 6],
            pos: [f64::from(h_org[ob]), f64::from(h_org[ob + 1])],
            vel: [f64::from(h_org[ob + 2]), f64::from(h_org[ob + 3])],
            heading: f64::from(h_org[ob + 4]),
            radius: f64::from(h_org[ob + 5]),
            energy: f64::from(h_org[ob + 6]),
            struct_energy: f64::from(h_org[ob + 7]),
            last_de: h_org[ob + 8],
            last_contacts: h_meta[mb + 8].min(u32::from(u16::MAX)) as u16,
            last_armor: h_org[ob + 9],
            last_bite: h_org[ob + 10],
            h,
            expressed_chem: c_eff,
            base_chem: c_base,
            affinity: aff,
            base_radius_gene: h_org[ob + 11],
            epigenetic_kick: kick,
            weights_f16,
        }
    }

    /// Pure read-only single-organism full genome & F16 neural weight dump by stable `id` (`INV-09`).
    ///
    /// Skips the 12-plane field download entirely, skips the weight slab when `id` is absent, and
    /// reads only through the organism's `gslot` prefix in `weights_slab`.
    ///
    /// # Errors
    /// Returns [`CoreError`] on Metal readback failure or out-of-range weight slot.
    pub fn inspect_organism_weights(&self, id: u64) -> Result<Option<V6MetalOrganism>, CoreError> {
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
                        buffer: "v6 metal weight slot",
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
                buffer: "v6 metal weights prefix",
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

    /// Download full state (`planes`, `next_organism_id`, all `V6MetalOrganism`s with F16 weights)
    /// for exact Checkpoint v8 persistence or Gate G4 CPU parity comparison.
    ///
    /// # Errors
    /// Returns [`CoreError`] on Metal readback failure or out-of-range weight slot.
    pub fn snapshot_full(&self) -> Result<(Vec<f32>, u64, Vec<V6MetalOrganism>), CoreError> {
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
                    buffer: "v6 metal weight slot",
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

fn build_diff_group(
    owner: &DeviceOwner,
    p0: u32,
    pcnt: u32,
    diff: f64,
    dt: f64,
    inv_h2: f64,
) -> Result<V6DiffGroup, CoreError> {
    let (substeps, alpha) = if diff <= 0.0 {
        (0_usize, 0.0_f32)
    } else {
        let total_alpha = diff * dt * inv_h2;
        let subs = ((total_alpha / 0.20).ceil() as usize).clamp(1, 16);
        let a = (total_alpha / subs as f64).min(0.22) as f32;
        (subs, a)
    };
    let spec_u = owner.upload(&[p0, pcnt])?;
    let spec_f = owner.upload(&[alpha])?;
    Ok(V6DiffGroup {
        substeps,
        spec_u,
        spec_f,
    })
}
