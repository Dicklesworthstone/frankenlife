//! 100% GPU-resident Apple Silicon Metal engine for `field-ecology-v4`
//! multicellular biophysics (`INV-01`..`INV-07`, `INV-09`..`INV-15`).
//!
//! Keeps the entire 8-plane planar field, uniform periodic spatial hash,
//! organism SoA state, race-free `O(1)` free-list queues, and independent
//! F16 recurrent neural weight slab (`28 -> H -> 16` + `E_reg[4x4]`) resident
//! on the Metal device across ticks via [`DeviceOwner`] (`#![forbid(unsafe_code)]`).
//!
//! Explicitly returns [`CoreError::MissingCapability`] on non-Metal hosts
//! (plan §18.5: never placeholder success).

use std::collections::BTreeSet;

use flife_core::model::{
    FIELD_ECOLOGY_V4_CHEMISTRY_ONLY, FIELD_ECOLOGY_V4_FIXED_CONTROLLER,
    FIELD_ECOLOGY_V4_FRESH_OFFSPRING, V4_FIELD_PLANES, V4_MOMENT_CHANNELS, V4_RECURRENT_WIDTH,
};
use flife_core::v4::V4Config;
use flife_core::{CoreError, ValidatedConfig};
use flife_field::grid::FieldGrid;
use flife_field::v3::diffusion_substeps;
use flife_field::v4::{V4_BARRIER_PLANE, build_bloom_specs};
use flife_neural::v4_abi::V4BrainShape;
use ft_kernel_metal::compute::{Grid, MathMode, Pipeline};

use crate::owner::{Buffer, DeviceOwner, Kernel, Limits, Purpose, metal};

/// Complete `field-ecology-v4` Metal Shading Language kernel source.
pub const V4_METAL_MSL: &str = include_str!("v4_kernels.metal");

const PLANES: usize = V4_FIELD_PLANES as usize;
const MOMENTS: usize = V4_MOMENT_CHANNELS as usize;
const REC_LEN: usize = V4_RECURRENT_WIDTH as usize;

const ORG_F32_STRIDE: usize = 40; // 10 float4s per organism
const META_U32_STRIDE: usize = 8; // 2 uint4s per organism
const P1_F32_STRIDE: usize = 28; // 7 float4s per organism
const CFG_U_WORDS: usize = 32;
const CFG_F_WORDS: usize = 64;
const QUEUE_WORDS: usize = 16;

const CU_N_ORGS: usize = 0;
const CU_MAX_POP: usize = 1;
const CU_GX: usize = 2;
const CU_GY: usize = 3;
const CU_BX: usize = 4;
const CU_BY: usize = 5;
const CU_HIDDEN: usize = 6;
const CU_PARAMS: usize = 7;
const CU_VARIANT: usize = 8;
const CU_ADH_EN: usize = 9;
const CU_PCP_EN: usize = 10;
const CU_GAP_EN: usize = 11;
const CU_PRED_EN: usize = 12;
const CU_EPI_EN: usize = 13;
const CU_ORI_BUD: usize = 14;
const CU_AMB_EN: usize = 15;
const CU_MORPH_EN: usize = 16;
const CU_N_BLOOMS: usize = 17;
const CU_OPEN_CELLS: usize = 18;
const CU_SEED_LO: usize = 19;
const CU_SEED_HI: usize = 20;
const CU_TICK_LO: usize = 21;
const CU_TICK_HI: usize = 22;
const CU_COOLDOWN_T: usize = 23;

const Q_FREE_TOP: usize = 0;
const Q_NEXT_CNT: usize = 2;
const Q_NEXT_ID_LO: usize = 3;
const Q_NEXT_ID_HI: usize = 4;
const Q_BIRTHS: usize = 5;
const Q_DEATHS: usize = 6;
const Q_REFUSED: usize = 7;
const Q_GAP_FLOW: usize = 8;
const Q_PRED_FLOW: usize = 9;
const Q_SIG_FLOW: usize = 10;

const THREADS_1D: usize = 256;

/// Plain-data `field-ecology-v4` organism row for initial upload & full snapshot readback.
#[derive(Debug, Clone)]
pub struct V4MetalOrganism {
    /// Stable monotonic organism identity (`INV-07`).
    pub id: u64,
    /// Founding lineage identity.
    pub lineage: u64,
    /// Integer age in ticks.
    pub age_ticks: u64,
    /// Cooldown expiry tick.
    pub cooldown_until: u64,
    /// Continuous world position `[x, y]`.
    pub position: [f64; 2],
    /// Continuous velocity `[vx, vy]`.
    pub velocity: [f64; 2],
    /// Body heading angle in radians.
    pub heading: f64,
    /// Internal energy `E > 0`.
    pub energy: f64,
    /// Previous tick energy.
    pub prev_energy: f64,
    /// Recurrent bioelectric/epigenetic state `h[0..4]`.
    pub recurrent: [f32; REC_LEN],
    /// Expressed 4D epigenetic chemistry `c_eff[0..4]`.
    pub expressed_chem: [f32; MOMENTS],
    /// Heritable baseline 4D chemistry `c_base[0..4]`.
    pub base_chem: [f32; MOMENTS],
    /// Heritable 4D asymmetric division kick.
    pub epigenetic_kick: [f32; REC_LEN],
    /// Heterotypic vs homotypic cadherin balance.
    pub hetero_affinity: f32,
    /// Baseline PCP polarity strength.
    pub base_polarity: f32,
    /// Baseline spontaneous wedge curvature.
    pub base_wedge: f32,
    /// Baseline adhesion expression propensity.
    pub base_adhesion: f32,
    /// Held adhesion expression.
    pub adhesion: f32,
    /// Held actomyosin contractile command.
    pub contractile: f32,
    /// Held tangential crawling shear command.
    pub shear_crawl: f32,
    /// Held membrane armor expression.
    pub armor: f32,
    /// Held contact phagocytosis bite expression.
    pub bite: f32,
    /// Held PCP polarity strength.
    pub polarity_strength: f32,
    /// Held spontaneous wedge curvature.
    pub wedge: f32,
    /// Last tick's weighted neighbor contact count.
    pub contact_count: f32,
    /// Packed IEEE binary16 independent brain weights (`W1, b1, W2, b2, E_reg`).
    pub weights_f16: Vec<u16>,
}

/// Summary telemetry snapshot read back cleanly without touching neural weights.
#[derive(Debug, Clone, Copy, Default)]
pub struct V4MetalSummary {
    /// Committed simulation tick.
    pub tick: u64,
    /// Live cell count.
    pub population: u32,
    /// Births committed since last counter clear.
    pub births_window: u64,
    /// Deaths committed since last counter clear.
    pub deaths_window: u64,
    /// Capacity-refused births since last counter clear (`INV-12`).
    pub refused_births_window: u64,
    /// Total conserved field energy.
    pub field_energy: f64,
    /// Total live organism energy.
    pub organism_energy: f64,
    /// Cumulative gap-junction ATP flow over window.
    pub gap_energy_flow_window: f64,
    /// Cumulative contact predation ATP flow over window.
    pub predation_energy_flow_window: f64,
    /// Cumulative scent signaling dissipation over window.
    pub signaling_flow_window: f64,
    /// Mean weighted neighbor contact count per cell.
    pub mean_contacts: f64,
    /// Fraction of cells currently in adhesive contact (`contact_count >= 0.5`).
    pub cluster_fraction: f64,
    /// Mean expressed adhesion across live cells.
    pub mean_adhesion: f64,
    /// Mean expressed armor across live cells.
    pub mean_armor: f64,
    /// Mean expressed predation bite across live cells.
    pub mean_bite: f64,
    /// Mean speed across live cells (`world_units / s`).
    pub mean_speed: f64,
    /// Mean clonal divergence `||c_eff - c_base||_2`.
    pub epigenetic_divergence: f64,
    /// Distinct surviving ancestral lineages.
    pub distinct_lineages: u32,
}

/// Lightweight organism render row downloaded without reading neural weights (`INV-09`).
#[derive(Debug, Clone)]
pub struct V4MetalRenderOrganism {
    /// Stable monotonic organism id (sorted ascending for cross-backend determinism).
    pub id: u64,
    /// Founding lineage id.
    pub lineage: u64,
    /// Integer age in ticks.
    pub age_ticks: u32,
    /// Position `[x, y]`.
    pub position: [f32; 2],
    /// Velocity `[vx, vy]`.
    pub velocity: [f32; 2],
    /// Heading angle (rad).
    pub heading: f32,
    /// Internal energy.
    pub energy: f32,
    /// Baseline genetic 4D chemistry `c_base`.
    pub base_chem: [f32; MOMENTS],
    /// Expressed 4D epigenetic chemistry `c_eff`.
    pub expressed_chem: [f32; MOMENTS],
    /// Recurrent bioelectric state `h[0..4]`.
    pub recurrent: [f32; REC_LEN],
    /// Expressed membrane armor.
    pub armor: f32,
    /// Expressed contact predation bite.
    pub bite: f32,
    /// Weighted physical neighbor contact count.
    pub contact_count: f32,
}

/// Lightweight render snapshot downloaded without reading neural weights (`INV-09`).
#[derive(Debug, Clone)]
pub struct V4MetalRenderSnapshot {
    /// Committed tick.
    pub tick: u64,
    /// 8-plane planar field (`8 * cells`).
    pub field: Vec<f32>,
    /// Live organism render rows sorted strictly by ascending `id`.
    pub organisms: Vec<V4MetalRenderOrganism>,
}

/// Complete downloaded state for Checkpoint v6 export or Gate G4 parity.
#[derive(Debug, Clone)]
pub struct V4MetalSnapshot {
    /// Committed simulation tick.
    pub tick: u64,
    /// Next monotonic organism id.
    pub next_organism_id: u64,
    /// 8-plane planar field (`8 * cells`).
    pub field: Vec<f32>,
    /// Live organisms sorted strictly by ascending `id`.
    pub organisms: Vec<V4MetalOrganism>,
}

struct Pipelines {
    zero_tick_scratch: Pipeline,
    bin_count: Pipeline,
    bin_scan_blocks: Pipeline,
    bin_scan_top: Pipeline,
    bin_scan_add: Pipeline,
    bin_scatter: Pipeline,
    pass1_biophysics: Pipeline,
    uptake_debit: Pipeline,
    pass2_neural_settle: Pipeline,
    reclaim_dead_slots: Pipeline,
    fold_field_deposits: Pipeline,
    diffuse_planes_step: Pipeline,
    copy_planes: Pipeline,
    field_cone_guard: Pipeline,
    bloom_weight_sums: Pipeline,
    bloom_inject: Pipeline,
}

#[derive(Clone, Copy)]
struct DiffPlan {
    substeps: u32,
    spec_u: Buffer<u32>,
    spec_f: Buffer<f32>,
}

/// 100% GPU-resident Apple Silicon Metal `field-ecology-v4` multicellular biophysics engine.
pub struct MetalV4Engine {
    owner: DeviceOwner,
    pipes: Pipelines,
    config: ValidatedConfig,
    v4: V4Config,
    shape: V4BrainShape,
    cells: usize,
    n_bins: usize,
    n_blocks: usize,
    n_blooms: usize,
    max_pop: usize,
    tick: u64,
    population: usize,
    cfg_u_host: [u32; CFG_U_WORDS],
    cfg_u: Buffer<u32>,
    cfg_f: Buffer<f32>,
    // Field buffers (double buffered + scratch + immutable barrier)
    field_cur: Buffer<f32>,
    field_next: Buffer<f32>,
    field_tmp: Buffer<f32>,
    barrier_buf: Buffer<f32>,
    acc_field: Buffer<u32>,
    cell_demand: Buffer<u32>,
    cell_density: Buffer<u32>,
    cell_grant_ratio: Buffer<f32>,
    cell_z_dir: Buffer<f32>,
    // Spatial hash buffers
    bin_counts: Buffer<u32>,
    bin_offsets: Buffer<u32>,
    bin_cursor: Buffer<u32>,
    bin_block_sums: Buffer<u32>,
    bin_block_offs: Buffer<u32>,
    bin_sorted: Buffer<u32>,
    // Organism double-buffered SoA + Pass-1 scratch + persistent weight slab + slot queues
    org_cur: Buffer<f32>,
    org_nxt: Buffer<f32>,
    meta_cur: Buffer<u32>,
    meta_nxt: Buffer<u32>,
    p1_out: Buffer<f32>,
    weights_slab: Buffer<u32>,
    free_slots: Buffer<u32>,
    dead_slots: Buffer<u32>,
    queues: Buffer<u32>,
    // Blooms + diffusion constant plans
    blooms_buf: Buffer<f32>,
    bloom_w_sums: Buffer<f32>,
    diff_conserved: Option<DiffPlan>,
    diff_morph0: Option<DiffPlan>,
    diff_morph1: Option<DiffPlan>,
}

fn grid_1d(count: usize) -> Grid {
    let groups = count.max(1).div_ceil(THREADS_1D);
    Grid::linear(groups, THREADS_1D)
}

fn build_diff_plan(
    owner: &DeviceOwner,
    grid: FieldGrid,
    plane_spec: [u32; 3],
    diffusion: f64,
    decay: f64,
    dt: f64,
) -> Result<Option<DiffPlan>, CoreError> {
    if diffusion <= 0.0 && decay <= 0.0 {
        return Ok(None);
    }
    let substeps = diffusion_substeps(grid, diffusion.max(0.0), dt);
    let dt_sub = dt / f64::from(substeps);
    let rx = (diffusion.max(0.0) * dt_sub / (grid.cell_width() * grid.cell_width())) as f32;
    let ry = (diffusion.max(0.0) * dt_sub / (grid.cell_height() * grid.cell_height())) as f32;
    let keep = if decay > 0.0 {
        (-decay * dt_sub).exp() as f32
    } else {
        1.0_f32
    };
    let spec_u = owner.upload(&[plane_spec[0], plane_spec[1], plane_spec[2], 0])?;
    let spec_f = owner.upload(&[rx, ry, keep, 0.0])?;
    Ok(Some(DiffPlan {
        substeps,
        spec_u,
        spec_f,
    }))
}

impl MetalV4Engine {
    /// Open Metal on this host and upload an initial `field-ecology-v4` multicellular state.
    ///
    /// # Errors
    /// [`CoreError::MissingCapability`] if Metal is unavailable on this host, or
    /// [`CoreError`] on invalid configuration, allocation failure, or shader compile failure.
    #[expect(
        clippy::too_many_lines,
        reason = "packing the complete multicellular V4 parameter tables and GPU buffers reads clearest sequentially"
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
        let hidden_w = config
            .config()
            .controller
            .hidden_widths
            .first()
            .copied()
            .unwrap_or(16);
        let shape = V4BrainShape::new(hidden_w)?;
        if !shape.total_params.is_multiple_of(2) {
            return Err(CoreError::LayoutMismatch {
                buffer: "metal v4 weights",
                detail: format!(
                    "total_params ({}) must be even for half2 buffer packing",
                    shape.total_params
                ),
            });
        }

        let owner = DeviceOwner::open(Limits::UNBOUNDED)?;
        let library = owner.library(V4_METAL_MSL, MathMode::Safe)?;
        let pipe = |name: &str| library.pipeline(name).map_err(metal);
        let pipes = Pipelines {
            zero_tick_scratch: pipe("v4_zero_tick_scratch")?,
            bin_count: pipe("v4_bin_count")?,
            bin_scan_blocks: pipe("v4_bin_scan_blocks")?,
            bin_scan_top: pipe("v4_bin_scan_top")?,
            bin_scan_add: pipe("v4_bin_scan_add")?,
            bin_scatter: pipe("v4_bin_scatter")?,
            pass1_biophysics: pipe("v4_pass1_biophysics")?,
            uptake_debit: pipe("v4_uptake_debit")?,
            pass2_neural_settle: pipe("v4_pass2_neural_settle")?,
            reclaim_dead_slots: pipe("v4_reclaim_dead_slots")?,
            fold_field_deposits: pipe("v4_fold_field_deposits")?,
            diffuse_planes_step: pipe("v4_diffuse_planes_step")?,
            copy_planes: pipe("v4_copy_planes")?,
            field_cone_guard: pipe("v4_field_cone_guard")?,
            bloom_weight_sums: pipe("v4_bloom_weight_sums")?,
            bloom_inject: pipe("v4_bloom_inject")?,
        };

        let cfg = config.config();
        let gx = cfg.world.grid_width as usize;
        let gy = cfg.world.grid_height as usize;
        let cells = gx.checked_mul(gy).ok_or(CoreError::Overflow {
            quantity: "metal v4 grid cells",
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

        let max_pop = (cfg.population.maximum_count as usize)
            .max(initial_organisms.len())
            .max(1);
        let n_init = initial_organisms.len();

        let d0 = 2.0 * v4.mechanics.cell_radius;
        let r_adh = (v4.adhesion.range_diameters * d0).max(0.25);
        let bx = ((cfg.world.width / r_adh).floor() as usize).max(3);
        let by = ((cfg.world.height / r_adh).floor() as usize).max(3);
        let n_bins = bx.checked_mul(by).ok_or(CoreError::Overflow {
            quantity: "metal v4 spatial hash bins",
        })?;
        let n_blocks = n_bins.div_ceil(THREADS_1D).max(1);

        let grid = FieldGrid::new(
            cfg.world.grid_width,
            cfg.world.grid_height,
            cfg.world.width,
            cfg.world.height,
        )?;
        let blooms = build_bloom_specs(cfg.seed, &grid, &v4.ambient)?;
        let n_blooms = blooms.len();
        let mut h_blooms = vec![0.0_f32; n_blooms.max(1) * 8];
        for (bi, sp) in blooms.iter().enumerate() {
            let base = bi * 8;
            h_blooms[base] = sp.origin[0] as f32;
            h_blooms[base + 1] = sp.origin[1] as f32;
            h_blooms[base + 2] = sp.velocity[0] as f32;
            h_blooms[base + 3] = sp.velocity[1] as f32;
            h_blooms[base + 4] = sp.direction[0] as f32;
            h_blooms[base + 5] = sp.direction[1] as f32;
            h_blooms[base + 6] = sp.direction[2] as f32;
            h_blooms[base + 7] = sp.direction[3] as f32;
        }

        let barrier_slice =
            &initial_field[V4_BARRIER_PLANE * cells..(V4_BARRIER_PLANE + 1) * cells];
        let open_cells = barrier_slice.iter().filter(|&&b| b < 0.5).count();

        let dt = config.report().timestep.seconds_per_tick();
        let cooldown_ticks = ((cfg.reproduction.cooldown_seconds / dt).round().max(0.0)) as u32;
        let variant: u32 = match cfg.model.as_str() {
            FIELD_ECOLOGY_V4_CHEMISTRY_ONLY => 1,
            FIELD_ECOLOGY_V4_FRESH_OFFSPRING => 2,
            FIELD_ECOLOGY_V4_FIXED_CONTROLLER => 3,
            _ => 0,
        };

        let mut cfg_u_host = [0_u32; CFG_U_WORDS];
        cfg_u_host[CU_N_ORGS] = n_init as u32;
        cfg_u_host[CU_MAX_POP] = max_pop as u32;
        cfg_u_host[CU_GX] = gx as u32;
        cfg_u_host[CU_GY] = gy as u32;
        cfg_u_host[CU_BX] = bx as u32;
        cfg_u_host[CU_BY] = by as u32;
        cfg_u_host[CU_HIDDEN] = shape.hidden as u32;
        cfg_u_host[CU_PARAMS] = shape.total_params as u32;
        cfg_u_host[CU_VARIANT] = variant;
        cfg_u_host[CU_ADH_EN] = u32::from(v4.adhesion.enabled);
        cfg_u_host[CU_PCP_EN] = u32::from(v4.adhesion.pcp_enabled);
        cfg_u_host[CU_GAP_EN] = u32::from(v4.gap_junctions.enabled);
        cfg_u_host[CU_PRED_EN] = u32::from(v4.trophics.predation_enabled);
        cfg_u_host[CU_EPI_EN] = u32::from(v4.epigenetics.enabled);
        cfg_u_host[CU_ORI_BUD] = u32::from(v4.epigenetics.oriented_budding);
        cfg_u_host[CU_AMB_EN] = u32::from(v4.ambient.enabled);
        cfg_u_host[CU_MORPH_EN] = u32::from(v4.morphogens.enabled);
        cfg_u_host[CU_N_BLOOMS] = n_blooms as u32;
        cfg_u_host[CU_OPEN_CELLS] = open_cells as u32;
        cfg_u_host[CU_SEED_LO] = (cfg.seed & 0xffff_ffff) as u32;
        cfg_u_host[CU_SEED_HI] = (cfg.seed >> 32) as u32;
        cfg_u_host[CU_TICK_LO] = (initial_tick & 0xffff_ffff) as u32;
        cfg_u_host[CU_TICK_HI] = (initial_tick >> 32) as u32;
        cfg_u_host[CU_COOLDOWN_T] = cooldown_ticks;

        let cfg_f_host: [f32; CFG_F_WORDS] = [
            cfg.world.width as f32,
            cfg.world.height as f32,
            dt as f32,
            cfg.chemistry.uptake_capacity_per_second as f32,
            cfg.chemistry.uptake_half_saturation_density as f32,
            cfg.sensors.internal_energy_scale as f32,
            cfg.costs.basal_energy_per_second as f32,
            cfg.costs.neural_energy_per_parameter_evaluation as f32,
            cfg.costs.birth_energy as f32,
            cfg.reproduction.maximum_attempt_rate_per_second as f32,
            cfg.reproduction.minimum_parent_energy_before_attempt as f32,
            cfg.reproduction.minimum_child_energy as f32,
            cfg.reproduction.minimum_parent_energy_after_split as f32,
            cfg.death.residual_energy_recycle_fraction as f32,
            v4.mechanics.cell_radius as f32,
            v4.mechanics.drag_per_second as f32,
            v4.mechanics.max_acceleration as f32,
            v4.mechanics.max_speed as f32,
            v4.mechanics.lateral_thrust_ratio as f32,
            v4.mechanics.turn_rate_limit as f32,
            v4.mechanics.hard_core_stiffness as f32,
            v4.mechanics.viscous_coupling as f32,
            v4.mechanics.contractile_gain as f32,
            v4.mechanics.shear_crawl_gain as f32,
            v4.mechanics.active_work_cost as f32,
            v4.adhesion.range_diameters as f32,
            v4.adhesion.stiffness as f32,
            v4.adhesion.cadherin_threshold as f32,
            v4.adhesion.pcp_torque_rate as f32,
            v4.adhesion.max_wedge as f32,
            v4.adhesion.base_adhesion_init as f32,
            v4.gap_junctions.conductance_per_second as f32,
            v4.gap_junctions.max_transfer_fraction as f32,
            v4.gap_junctions.conduction_loss_fraction as f32,
            v4.gap_junctions.signal_coupling as f32,
            v4.trophics.bite_range_diameters as f32,
            v4.trophics.bite_rate_per_second as f32,
            v4.trophics.kin_mismatch_threshold as f32,
            v4.trophics.predation_efficiency as f32,
            v4.trophics.detritus_fraction as f32,
            v4.trophics.armor_damage_reduction as f32,
            v4.trophics.armor_maintenance_per_second as f32,
            v4.trophics.bite_maintenance_per_second as f32,
            v4.trophics.armor_uptake_penalty as f32,
            v4.trophics.bite_uptake_penalty as f32,
            v4.trophics.senescence_scale_seconds as f32,
            v4.trophics.senescence_max_multiplier as f32,
            v4.epigenetics.state_update_rate as f32,
            v4.epigenetics.modulation_strength as f32,
            v4.epigenetics.hippo_crowding_limit as f32,
            v4.epigenetics.budding_offset_diameters as f32,
            v4.epigenetics.asymmetric_division_kick as f32,
            v4.ambient.power_per_area as f32,
            v4.ambient.bloom_radius as f32,
            v4.ambient.bloom_background_fraction as f32,
            v4.ambient.chemical_purity as f32,
            v4.ambient.canopy_shading as f32,
            v4.morphogens.secretion_rate as f32,
            v4.morphogens.secretion_cost as f32,
            v4.environment.wall_restitution as f32,
            v4.mutation.weight_probability as f32,
            v4.mutation.weight_std as f32,
            v4.mutation.trait_std as f32,
            v4.mutation.ereg_probability as f32,
        ];

        // Pack initial organisms into SoA arrays & persistent F16 weight slab
        let w_words_per_org = shape.total_params / 2;
        let mut h_org = vec![0.0_f32; max_pop * ORG_F32_STRIDE];
        let mut h_meta = vec![0_u32; max_pop * META_U32_STRIDE];
        let mut h_weights = vec![0_u32; max_pop * w_words_per_org];

        for (i, org) in initial_organisms.iter().enumerate() {
            if org.weights_f16.len() != shape.total_params {
                return Err(CoreError::LayoutMismatch {
                    buffer: "metal v4 organism weights",
                    detail: format!(
                        "organism {} expected {} F16 weights, got {}",
                        org.id,
                        shape.total_params,
                        org.weights_f16.len()
                    ),
                });
            }
            let ob = i * ORG_F32_STRIDE;
            h_org[ob] = org.position[0] as f32;
            h_org[ob + 1] = org.position[1] as f32;
            h_org[ob + 2] = org.velocity[0] as f32;
            h_org[ob + 3] = org.velocity[1] as f32;
            h_org[ob + 4] = org.heading as f32;
            h_org[ob + 5] = org.energy as f32;
            h_org[ob + 6] = org.prev_energy as f32;
            h_org[ob + 7] = org.contact_count;
            h_org[ob + 8..ob + 12].copy_from_slice(&org.recurrent);
            h_org[ob + 12..ob + 16].copy_from_slice(&org.expressed_chem);
            h_org[ob + 16..ob + 20].copy_from_slice(&org.base_chem);
            h_org[ob + 20..ob + 24].copy_from_slice(&org.epigenetic_kick);
            h_org[ob + 24] = org.hetero_affinity;
            h_org[ob + 25] = org.base_polarity;
            h_org[ob + 26] = org.base_wedge;
            h_org[ob + 27] = org.base_adhesion;
            h_org[ob + 28] = org.adhesion;
            h_org[ob + 29] = org.contractile;
            h_org[ob + 30] = org.shear_crawl;
            h_org[ob + 31] = org.armor;
            h_org[ob + 32] = org.bite;
            h_org[ob + 33] = org.polarity_strength;
            h_org[ob + 34] = org.wedge;
            h_org[ob + 35] = org.contact_count;

            let mb = i * META_U32_STRIDE;
            h_meta[mb] = (org.id & 0xffff_ffff) as u32;
            h_meta[mb + 1] = (org.id >> 32) as u32;
            h_meta[mb + 2] = (org.lineage & 0xffff_ffff) as u32;
            h_meta[mb + 3] = org.age_ticks.min(u64::from(u32::MAX)) as u32;
            h_meta[mb + 4] = (org.cooldown_until & 0xffff_ffff) as u32;
            h_meta[mb + 5] = i as u32; // initial persistent genome slot == i
            h_meta[mb + 6] = (org.lineage >> 32) as u32;
            h_meta[mb + 7] = (org.cooldown_until >> 32) as u32;

            let dst_w = &mut h_weights[i * w_words_per_org..(i + 1) * w_words_per_org];
            for (pair_idx, pair) in org.weights_f16.as_chunks::<2>().0.iter().enumerate() {
                dst_w[pair_idx] = u32::from(pair[0]) | (u32::from(pair[1]) << 16);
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

        let diff_conserved = build_diff_plan(
            &owner,
            grid,
            [0, 5, 1], // clamp energy (plane 0) >= 0, moments signed
            cfg.world.diffusion,
            cfg.world.decay_per_second,
            dt,
        )?;
        let diff_morph0 = if v4.morphogens.enabled {
            build_diff_plan(
                &owner,
                grid,
                [5, 1, 2],
                v4.morphogens.diffusion_fast,
                v4.morphogens.decay_fast,
                dt,
            )?
        } else {
            None
        };
        let diff_morph1 = if v4.morphogens.enabled {
            build_diff_plan(
                &owner,
                grid,
                [6, 1, 2],
                v4.morphogens.diffusion_slow,
                v4.morphogens.decay_slow,
                dt,
            )?
        } else {
            None
        };

        let cfg_u = owner.upload(&cfg_u_host)?;
        let cfg_f = owner.upload(&cfg_f_host)?;
        let field_cur = owner.upload(initial_field)?;
        let field_next = owner.upload(initial_field)?;
        let field_tmp = owner.zeroed::<f32>(PLANES * cells)?;
        let barrier_buf = owner.upload(barrier_slice)?;
        let acc_field = owner.zeroed::<u32>(7 * cells)?;
        let cell_demand = owner.zeroed::<u32>(cells)?;
        let cell_density = owner.zeroed::<u32>(cells)?;
        let cell_grant_ratio = owner.zeroed::<f32>(cells)?;
        let cell_z_dir = owner.zeroed::<f32>(4 * cells)?;

        let bin_counts = owner.zeroed::<u32>(n_bins)?;
        let bin_offsets = owner.zeroed::<u32>(n_bins + 1)?;
        let bin_cursor = owner.zeroed::<u32>(n_bins)?;
        let bin_block_sums = owner.zeroed::<u32>(n_blocks)?;
        let bin_block_offs = owner.zeroed::<u32>(n_blocks)?;
        let bin_sorted = owner.zeroed::<u32>(max_pop)?;

        let org_cur = owner.upload(&h_org)?;
        let org_nxt = owner.zeroed::<f32>(max_pop * ORG_F32_STRIDE)?;
        let meta_cur = owner.upload(&h_meta)?;
        let meta_nxt = owner.zeroed::<u32>(max_pop * META_U32_STRIDE)?;
        let p1_out = owner.zeroed::<f32>(max_pop * P1_F32_STRIDE)?;
        let weights_slab = owner.upload(&h_weights)?;
        let free_slots = owner.upload(&h_free)?;
        let dead_slots = owner.zeroed::<u32>(max_pop)?;
        let queues = owner.upload(&h_queues)?;

        let blooms_buf = owner.upload(&h_blooms)?;
        let bloom_w_sums = owner.zeroed::<f32>(n_blooms.max(1))?;

        Ok(Self {
            owner,
            pipes,
            config,
            v4,
            shape,
            cells,
            n_bins,
            n_blocks,
            n_blooms,
            max_pop,
            tick: initial_tick,
            population: n_init,
            cfg_u_host,
            cfg_u,
            cfg_f,
            field_cur,
            field_next,
            field_tmp,
            barrier_buf,
            acc_field,
            cell_demand,
            cell_density,
            cell_grant_ratio,
            cell_z_dir,
            bin_counts,
            bin_offsets,
            bin_cursor,
            bin_block_sums,
            bin_block_offs,
            bin_sorted,
            org_cur,
            org_nxt,
            meta_cur,
            meta_nxt,
            p1_out,
            weights_slab,
            free_slots,
            dead_slots,
            queues,
            blooms_buf,
            bloom_w_sums,
            diff_conserved,
            diff_morph0,
            diff_morph1,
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

    /// Current live cell count.
    #[must_use]
    pub const fn population(&self) -> usize {
        self.population
    }

    /// Active validated configuration.
    #[must_use]
    pub const fn config(&self) -> &ValidatedConfig {
        &self.config
    }

    /// Active `[v4]` biophysics config.
    #[must_use]
    pub const fn v4_config(&self) -> &V4Config {
        &self.v4
    }

    /// Advance the GPU-resident multicellular simulation by exactly one tick (`submit_batch`).
    ///
    /// # Errors
    /// Returns [`CoreError`] if Metal command submission or queue readback fails.
    #[expect(
        clippy::too_many_lines,
        reason = "single-command-buffer tick encoding keeps all GPU synchronization boundaries visible"
    )]
    pub fn step_one(&mut self) -> Result<(), CoreError> {
        let n_orgs = self.population;
        self.cfg_u_host[CU_N_ORGS] = n_orgs as u32;
        self.cfg_u_host[CU_TICK_LO] = (self.tick & 0xffff_ffff) as u32;
        self.cfg_u_host[CU_TICK_HI] = (self.tick >> 32) as u32;
        self.owner.write(self.cfg_u)?.write(0, &self.cfg_u_host)?;

        let scratch_n = self.n_bins.max(7 * self.cells);
        let b_zero = [
            self.cfg_u.reads(),
            self.bin_counts.writes(),
            self.cell_demand.writes(),
            self.cell_density.writes(),
            self.acc_field.writes(),
            self.queues.writes(),
        ];
        let b_count = [
            self.cfg_u.reads(),
            self.cfg_f.reads(),
            self.org_cur.reads(),
            self.bin_counts.writes(),
        ];
        let b_scan_blk = [
            self.cfg_u.reads(),
            self.bin_counts.reads(),
            self.bin_offsets.writes(),
            self.bin_block_sums.writes(),
        ];
        let b_scan_top = [
            self.cfg_u.reads(),
            self.bin_block_sums.reads(),
            self.bin_block_offs.writes(),
        ];
        let b_scan_add = [
            self.cfg_u.reads(),
            self.bin_block_offs.reads(),
            self.bin_offsets.writes(),
            self.bin_cursor.writes(),
        ];
        let b_scatter = [
            self.cfg_u.reads(),
            self.cfg_f.reads(),
            self.org_cur.reads(),
            self.bin_cursor.writes(),
            self.bin_sorted.writes(),
        ];
        let b_pass1 = [
            self.cfg_u.reads(),
            self.cfg_f.reads(),
            self.bin_offsets.reads(),
            self.bin_sorted.reads(),
            self.org_cur.reads(),
            self.meta_cur.reads(),
            self.field_cur.reads(),
            self.p1_out.writes(),
            self.cell_demand.writes(),
            self.cell_density.writes(),
        ];
        let b_uptake = [
            self.cfg_u.reads(),
            self.field_cur.reads(),
            self.field_next.writes(),
            self.cell_demand.reads(),
            self.cell_grant_ratio.writes(),
            self.cell_z_dir.writes(),
        ];
        let b_pass2 = [
            self.cfg_u.reads(),
            self.cfg_f.reads(),
            self.bin_offsets.reads(),
            self.bin_sorted.reads(),
            self.org_cur.reads(),
            self.meta_cur.reads(),
            self.org_nxt.writes(),
            self.meta_nxt.writes(),
            self.p1_out.reads(),
            self.field_cur.reads(),
            self.acc_field.writes(),
            self.cell_grant_ratio.reads(),
            self.cell_z_dir.reads(),
            self.weights_slab.writes(),
            self.free_slots.reads(),
            self.dead_slots.writes(),
            self.queues.writes(),
        ];
        let b_reclaim = [
            self.cfg_u.reads(),
            self.dead_slots.reads(),
            self.free_slots.writes(),
            self.queues.writes(),
        ];
        let b_fold = [
            self.cfg_u.reads(),
            self.acc_field.reads(),
            self.field_next.writes(),
        ];
        let b_cone = [self.cfg_u.reads(), self.field_next.writes()];
        let b_bloom_sum = [
            self.cfg_u.reads(),
            self.cfg_f.reads(),
            self.blooms_buf.reads(),
            self.barrier_buf.reads(),
            self.cell_density.reads(),
            self.bloom_w_sums.writes(),
        ];
        let b_bloom_inj = [
            self.cfg_u.reads(),
            self.cfg_f.reads(),
            self.blooms_buf.reads(),
            self.bloom_w_sums.reads(),
            self.cell_density.reads(),
            self.field_next.writes(),
        ];

        // Collect diffusion step bindings upfront so Kernel<'_> lifetimes remain valid
        let plans: Vec<DiffPlan> = [self.diff_conserved, self.diff_morph0, self.diff_morph1]
            .into_iter()
            .flatten()
            .collect();
        let mut diff_bind_a: Vec<[crate::owner::Binding; 6]> = Vec::with_capacity(plans.len());
        let mut diff_bind_b: Vec<[crate::owner::Binding; 6]> = Vec::with_capacity(plans.len());
        let mut copy_binds: Vec<[crate::owner::Binding; 4]> = Vec::with_capacity(plans.len());
        for plan in &plans {
            diff_bind_a.push([
                self.cfg_u.reads(),
                plan.spec_u.reads(),
                plan.spec_f.reads(),
                self.field_next.reads(),
                self.barrier_buf.reads(),
                self.field_tmp.writes(),
            ]);
            diff_bind_b.push([
                self.cfg_u.reads(),
                plan.spec_u.reads(),
                plan.spec_f.reads(),
                self.field_tmp.reads(),
                self.barrier_buf.reads(),
                self.field_next.writes(),
            ]);
            copy_binds.push([
                self.cfg_u.reads(),
                plan.spec_u.reads(),
                self.field_tmp.reads(),
                self.field_next.writes(),
            ]);
        }

        let mut kernels = Vec::with_capacity(24);
        kernels.push(Kernel {
            pipeline: &self.pipes.zero_tick_scratch,
            bindings: &b_zero,
            grid: grid_1d(scratch_n),
        });
        if n_orgs > 0 {
            kernels.push(Kernel {
                pipeline: &self.pipes.bin_count,
                bindings: &b_count,
                grid: grid_1d(n_orgs),
            });
            kernels.push(Kernel {
                pipeline: &self.pipes.bin_scan_blocks,
                bindings: &b_scan_blk,
                grid: Grid::linear(self.n_blocks, THREADS_1D),
            });
            kernels.push(Kernel {
                pipeline: &self.pipes.bin_scan_top,
                bindings: &b_scan_top,
                grid: Grid::linear(1, 32),
            });
            kernels.push(Kernel {
                pipeline: &self.pipes.bin_scan_add,
                bindings: &b_scan_add,
                grid: Grid::linear(self.n_blocks, THREADS_1D),
            });
            kernels.push(Kernel {
                pipeline: &self.pipes.bin_scatter,
                bindings: &b_scatter,
                grid: grid_1d(n_orgs),
            });
            kernels.push(Kernel {
                pipeline: &self.pipes.pass1_biophysics,
                bindings: &b_pass1,
                grid: grid_1d(n_orgs),
            });
        }
        kernels.push(Kernel {
            pipeline: &self.pipes.uptake_debit,
            bindings: &b_uptake,
            grid: grid_1d(self.cells),
        });
        if n_orgs > 0 {
            kernels.push(Kernel {
                pipeline: &self.pipes.pass2_neural_settle,
                bindings: &b_pass2,
                grid: grid_1d(n_orgs),
            });
            kernels.push(Kernel {
                pipeline: &self.pipes.reclaim_dead_slots,
                bindings: &b_reclaim,
                grid: grid_1d(n_orgs),
            });
            kernels.push(Kernel {
                pipeline: &self.pipes.fold_field_deposits,
                bindings: &b_fold,
                grid: grid_1d(self.cells),
            });
        }
        for (idx, plan) in plans.iter().enumerate() {
            for s in 0..plan.substeps {
                if s % 2 == 0 {
                    kernels.push(Kernel {
                        pipeline: &self.pipes.diffuse_planes_step,
                        bindings: &diff_bind_a[idx],
                        grid: grid_1d(self.cells),
                    });
                } else {
                    kernels.push(Kernel {
                        pipeline: &self.pipes.diffuse_planes_step,
                        bindings: &diff_bind_b[idx],
                        grid: grid_1d(self.cells),
                    });
                }
            }
            if plan.substeps % 2 == 1 {
                kernels.push(Kernel {
                    pipeline: &self.pipes.copy_planes,
                    bindings: &copy_binds[idx],
                    grid: grid_1d(self.cells),
                });
            }
        }
        kernels.push(Kernel {
            pipeline: &self.pipes.field_cone_guard,
            bindings: &b_cone,
            grid: grid_1d(self.cells),
        });
        if self.v4.ambient.enabled && self.v4.ambient.power_per_area > 0.0 {
            if self.n_blooms > 0 {
                kernels.push(Kernel {
                    pipeline: &self.pipes.bloom_weight_sums,
                    bindings: &b_bloom_sum,
                    grid: Grid::linear(self.n_blooms, THREADS_1D),
                });
            }
            kernels.push(Kernel {
                pipeline: &self.pipes.bloom_inject,
                bindings: &b_bloom_inj,
                grid: grid_1d(self.cells),
            });
            kernels.push(Kernel {
                pipeline: &self.pipes.field_cone_guard,
                bindings: &b_cone,
                grid: grid_1d(self.cells),
            });
        }

        self.owner.submit_batch(&kernels)?;

        // Swap double-buffered organism & field handles + read back updated population count
        std::mem::swap(&mut self.field_cur, &mut self.field_next);
        if n_orgs > 0 {
            std::mem::swap(&mut self.org_cur, &mut self.org_nxt);
            std::mem::swap(&mut self.meta_cur, &mut self.meta_nxt);
            let mut q = [0_u32; QUEUE_WORDS];
            self.owner
                .read(self.queues, Purpose::Readback)?
                .read(&mut q)?;
            self.population = (q[Q_NEXT_CNT] as usize).min(self.max_pop);
        }
        self.tick = self.tick.saturating_add(1);
        Ok(())
    }

    /// Advance by `steps` ticks completely GPU-resident.
    ///
    /// # Errors
    /// Propagates any Metal error from [`Self::step_one`].
    pub fn step_many(&mut self, steps: u64) -> Result<(), CoreError> {
        for _ in 0..steps {
            self.step_one()?;
        }
        Ok(())
    }

    /// Zero window accumulators (births, deaths, refused, gap/predation/signaling flows)
    /// without disturbing `free_top`, `next_cnt`, or `next_id`.
    ///
    /// # Errors
    /// Returns [`CoreError`] on Metal read/write failure.
    pub fn reset_window_counters(&mut self) -> Result<(), CoreError> {
        let mut q = [0_u32; QUEUE_WORDS];
        self.owner
            .read(self.queues, Purpose::Readback)?
            .read(&mut q)?;
        q[Q_BIRTHS] = 0;
        q[Q_DEATHS] = 0;
        q[Q_REFUSED] = 0;
        q[Q_GAP_FLOW] = 0;
        q[Q_PRED_FLOW] = 0;
        q[Q_SIG_FLOW] = 0;
        self.owner.write(self.queues)?.write(0, &q)?;
        Ok(())
    }

    /// Read compact summary telemetry without touching the multi-GB neural weight slab.
    ///
    /// # Errors
    /// Returns [`CoreError`] on Metal readback failure.
    pub fn read_summary(&self) -> Result<V4MetalSummary, CoreError> {
        let mut q = [0_u32; QUEUE_WORDS];
        self.owner
            .read(self.queues, Purpose::Readback)?
            .read(&mut q)?;
        let n = self.population;

        let mut field_e = vec![0.0_f32; self.cells];
        self.owner
            .read(self.field_cur, Purpose::Readback)?
            .read(&mut field_e)?;
        let field_energy: f64 = field_e.iter().map(|&v| f64::from(v)).sum();

        let mut org_energy = 0.0_f64;
        let mut contacts_sum = 0.0_f64;
        let mut clustered = 0_usize;
        let mut adh_sum = 0.0_f64;
        let mut arm_sum = 0.0_f64;
        let mut bite_sum = 0.0_f64;
        let mut spd_sum = 0.0_f64;
        let mut epi_div_sum = 0.0_f64;
        let mut lineages = BTreeSet::new();

        if n > 0 {
            let mut h_org = vec![0.0_f32; n * ORG_F32_STRIDE];
            let mut h_meta = vec![0_u32; n * META_U32_STRIDE];
            self.owner
                .read(self.org_cur, Purpose::Readback)?
                .read(&mut h_org)?;
            self.owner
                .read(self.meta_cur, Purpose::Readback)?
                .read(&mut h_meta)?;
            for i in 0..n {
                let ob = i * ORG_F32_STRIDE;
                let mb = i * META_U32_STRIDE;
                let e = f64::from(h_org[ob + 5]);
                let cc = f64::from(h_org[ob + 7]);
                org_energy += e;
                contacts_sum += cc;
                if cc >= 0.5 {
                    clustered += 1;
                }
                adh_sum += f64::from(h_org[ob + 28]);
                arm_sum += f64::from(h_org[ob + 31]);
                bite_sum += f64::from(h_org[ob + 32]);
                spd_sum += f64::from(h_org[ob + 2]).hypot(f64::from(h_org[ob + 3]));
                let mut d2 = 0.0_f64;
                for k in 0..MOMENTS {
                    let dk = f64::from(h_org[ob + 12 + k]) - f64::from(h_org[ob + 16 + k]);
                    d2 += dk * dk;
                }
                epi_div_sum += d2.sqrt();
                let lin = u64::from(h_meta[mb + 2]) | (u64::from(h_meta[mb + 6]) << 32);
                lineages.insert(lin);
            }
        }

        let inv_n = if n == 0 { 0.0 } else { 1.0 / (n as f64) };
        Ok(V4MetalSummary {
            tick: self.tick,
            population: n as u32,
            births_window: u64::from(q[Q_BIRTHS]),
            deaths_window: u64::from(q[Q_DEATHS]),
            refused_births_window: u64::from(q[Q_REFUSED]),
            field_energy,
            organism_energy: org_energy,
            gap_energy_flow_window: f64::from(f32::from_bits(q[Q_GAP_FLOW])),
            predation_energy_flow_window: f64::from(f32::from_bits(q[Q_PRED_FLOW])),
            signaling_flow_window: f64::from(f32::from_bits(q[Q_SIG_FLOW])),
            mean_contacts: contacts_sum * inv_n,
            cluster_fraction: (clustered as f64) * inv_n,
            mean_adhesion: adh_sum * inv_n,
            mean_armor: arm_sum * inv_n,
            mean_bite: bite_sum * inv_n,
            mean_speed: spd_sum * inv_n,
            epigenetic_divergence: epi_div_sum * inv_n,
            distinct_lineages: lineages.len() as u32,
        })
    }

    /// Download a lightweight render snapshot sorted by ascending `id` (never reads weights).
    ///
    /// # Errors
    /// Returns [`CoreError`] on Metal readback failure.
    pub fn download_render_snapshot(&self) -> Result<V4MetalRenderSnapshot, CoreError> {
        let mut field = vec![0.0_f32; PLANES * self.cells];
        self.owner
            .read(self.field_cur, Purpose::Rendering)?
            .read(&mut field)?;

        let n = self.population;
        let mut organisms = Vec::with_capacity(n);
        if n > 0 {
            let mut h_org = vec![0.0_f32; n * ORG_F32_STRIDE];
            let mut h_meta = vec![0_u32; n * META_U32_STRIDE];
            self.owner
                .read(self.org_cur, Purpose::Rendering)?
                .read(&mut h_org)?;
            self.owner
                .read(self.meta_cur, Purpose::Rendering)?
                .read(&mut h_meta)?;
            for i in 0..n {
                let ob = i * ORG_F32_STRIDE;
                let mb = i * META_U32_STRIDE;
                let id = u64::from(h_meta[mb]) | (u64::from(h_meta[mb + 1]) << 32);
                let lineage = u64::from(h_meta[mb + 2]) | (u64::from(h_meta[mb + 6]) << 32);
                let age_ticks = h_meta[mb + 3];
                organisms.push(V4MetalRenderOrganism {
                    id,
                    lineage,
                    age_ticks,
                    position: [h_org[ob], h_org[ob + 1]],
                    velocity: [h_org[ob + 2], h_org[ob + 3]],
                    heading: h_org[ob + 4],
                    energy: h_org[ob + 5],
                    recurrent: [h_org[ob + 8], h_org[ob + 9], h_org[ob + 10], h_org[ob + 11]],
                    expressed_chem: [
                        h_org[ob + 12],
                        h_org[ob + 13],
                        h_org[ob + 14],
                        h_org[ob + 15],
                    ],
                    base_chem: [
                        h_org[ob + 16],
                        h_org[ob + 17],
                        h_org[ob + 18],
                        h_org[ob + 19],
                    ],
                    armor: h_org[ob + 31],
                    bite: h_org[ob + 32],
                    contact_count: h_org[ob + 7],
                });
            }
            organisms.sort_unstable_by_key(|o| o.id);
        }
        Ok(V4MetalRenderSnapshot {
            tick: self.tick,
            field,
            organisms,
        })
    }

    fn decode_full_organism(
        h_org: &[f32],
        h_meta: &[u32],
        h_weights: &[u32],
        i: usize,
        gslot_offset_words: usize,
        total_params: usize,
    ) -> V4MetalOrganism {
        let ob = i * ORG_F32_STRIDE;
        let mb = i * META_U32_STRIDE;
        let id = u64::from(h_meta[mb]) | (u64::from(h_meta[mb + 1]) << 32);
        let lineage = u64::from(h_meta[mb + 2]) | (u64::from(h_meta[mb + 6]) << 32);
        let age_ticks = u64::from(h_meta[mb + 3]);
        let cooldown_until = u64::from(h_meta[mb + 4]) | (u64::from(h_meta[mb + 7]) << 32);
        let w_words_per_org = total_params.div_ceil(2);

        let mut weights_f16 = Vec::with_capacity(total_params);
        for k in 0..w_words_per_org {
            let word = h_weights[gslot_offset_words + k];
            weights_f16.push((word & 0xffff) as u16);
            if weights_f16.len() < total_params {
                weights_f16.push((word >> 16) as u16);
            }
        }

        V4MetalOrganism {
            id,
            lineage,
            age_ticks,
            cooldown_until,
            position: [f64::from(h_org[ob]), f64::from(h_org[ob + 1])],
            velocity: [f64::from(h_org[ob + 2]), f64::from(h_org[ob + 3])],
            heading: f64::from(h_org[ob + 4]),
            energy: f64::from(h_org[ob + 5]),
            prev_energy: f64::from(h_org[ob + 6]),
            contact_count: h_org[ob + 7],
            recurrent: [h_org[ob + 8], h_org[ob + 9], h_org[ob + 10], h_org[ob + 11]],
            expressed_chem: [
                h_org[ob + 12],
                h_org[ob + 13],
                h_org[ob + 14],
                h_org[ob + 15],
            ],
            base_chem: [
                h_org[ob + 16],
                h_org[ob + 17],
                h_org[ob + 18],
                h_org[ob + 19],
            ],
            epigenetic_kick: [
                h_org[ob + 20],
                h_org[ob + 21],
                h_org[ob + 22],
                h_org[ob + 23],
            ],
            hetero_affinity: h_org[ob + 24],
            base_polarity: h_org[ob + 25],
            base_wedge: h_org[ob + 26],
            base_adhesion: h_org[ob + 27],
            adhesion: h_org[ob + 28],
            contractile: h_org[ob + 29],
            shear_crawl: h_org[ob + 30],
            armor: h_org[ob + 31],
            bite: h_org[ob + 32],
            polarity_strength: h_org[ob + 33],
            wedge: h_org[ob + 34],
            weights_f16,
        }
    }

    /// Pure read-only single-organism full genome & F16 neural weight dump by stable `id` (`INV-09`).
    ///
    /// Skips the field download entirely, skips the weight slab when `id` is absent, and reads
    /// only live population rows plus the `gslot` prefix in `weights_slab`.
    ///
    /// # Errors
    /// Returns [`CoreError`] on Metal readback failure or out-of-range weight slot.
    pub fn inspect_organism_weights(&self, id: u64) -> Result<Option<V4MetalOrganism>, CoreError> {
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
                let gslot = h_meta[mb + 5] as usize;
                if gslot >= self.max_pop {
                    return Err(CoreError::LayoutMismatch {
                        buffer: "v4 metal weight slot",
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
        let w_words_per_org = self.shape.total_params.div_ceil(2);
        let prefix_words = gslot
            .checked_add(1)
            .and_then(|slots| slots.checked_mul(w_words_per_org))
            .ok_or_else(|| CoreError::LayoutMismatch {
                buffer: "v4 metal weights prefix",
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
            gslot * w_words_per_org,
            self.shape.total_params,
        )))
    }

    /// Download the complete authoritative state (including F16 weights) for Checkpoint v6 or G4.
    ///
    /// # Errors
    /// Returns [`CoreError`] on Metal readback failure or out-of-range weight slot.
    pub fn download_snapshot(&self) -> Result<V4MetalSnapshot, CoreError> {
        let mut q = [0_u32; QUEUE_WORDS];
        self.owner
            .read(self.queues, Purpose::Checkpointing)?
            .read(&mut q)?;
        let next_organism_id = u64::from(q[Q_NEXT_ID_LO]) | (u64::from(q[Q_NEXT_ID_HI]) << 32);

        let mut field = vec![0.0_f32; PLANES * self.cells];
        self.owner
            .read(self.field_cur, Purpose::Checkpointing)?
            .read(&mut field)?;

        let n = self.population;
        let mut organisms = Vec::with_capacity(n);
        if n > 0 {
            let w_words_per_org = self.shape.total_params.div_ceil(2);
            let mut h_org = vec![0.0_f32; n * ORG_F32_STRIDE];
            let mut h_meta = vec![0_u32; n * META_U32_STRIDE];
            let mut h_weights = vec![0_u32; self.max_pop * w_words_per_org];
            self.owner
                .read(self.org_cur, Purpose::Checkpointing)?
                .read(&mut h_org)?;
            self.owner
                .read(self.meta_cur, Purpose::Checkpointing)?
                .read(&mut h_meta)?;
            self.owner
                .read(self.weights_slab, Purpose::Checkpointing)?
                .read(&mut h_weights)?;

            for i in 0..n {
                let mb = i * META_U32_STRIDE;
                let gslot = h_meta[mb + 5] as usize;
                if gslot >= self.max_pop {
                    return Err(CoreError::LayoutMismatch {
                        buffer: "v4 metal weight slot",
                        detail: format!("gslot {gslot} out of range for max_pop {}", self.max_pop),
                    });
                }
                organisms.push(Self::decode_full_organism(
                    &h_org,
                    &h_meta,
                    &h_weights,
                    i,
                    gslot * w_words_per_org,
                    self.shape.total_params,
                ));
            }
            organisms.sort_unstable_by_key(|o| o.id);
        }

        Ok(V4MetalSnapshot {
            tick: self.tick,
            next_organism_id,
            field,
            organisms,
        })
    }
}
