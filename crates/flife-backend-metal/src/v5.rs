//! 100% GPU-resident Apple Silicon Metal engine for `field-ecology-v5`
//! neural biomorphogenesis & ecological field physics (`INV-01`..`INV-07`,
//! `INV-09`..`INV-15`).
//!
//! Keeps the 6-plane planar field, 3-level vision pyramid (`L0/L1/L2`),
//! uniform spatial hash, organism SoA state, finite-valence symmetric bond
//! tables (`0..=4`), race-free `O(1)` free-list queues, and independent F16
//! recurrent brain slab (`36 -> H -> 16` + `E_reg[4x4]`) resident on Apple
//! Silicon Metal across ticks via [`DeviceOwner`] (`#![forbid(unsafe_code)]`).

use std::collections::{BTreeSet, VecDeque};

use flife_core::model::{
    FIELD_ECOLOGY_V5_CHEMISTRY_ONLY, FIELD_ECOLOGY_V5_FIXED_CONTROLLER,
    FIELD_ECOLOGY_V5_FRESH_OFFSPRING, V5_CHEM_CHANNELS, V5_FIELD_PLANES, V5_MAX_BONDS,
    V5_RECURRENT_WIDTH,
};
use flife_core::v5::V5Config;
use flife_core::{CoreError, ValidatedConfig};
use flife_field::grid::FieldGrid;
use flife_field::v3::diffusion_substeps;
use flife_field::v5::{V5_ACTIVE_PLANES, V5_BARRIER_PLANE, V5PocketSpec};
use flife_neural::v5_abi::V5BrainShape;
use ft_kernel_metal::compute::{Grid, MathMode, Pipeline};

use crate::owner::{Buffer, DeviceOwner, Kernel, Limits, Purpose, metal};

/// Complete `field-ecology-v5` Metal Shading Language kernel source.
pub const V5_METAL_MSL: &str = include_str!("v5_kernels.metal");

const PLANES: usize = V5_FIELD_PLANES as usize;
const CHEM: usize = V5_CHEM_CHANNELS as usize;
const REC_LEN: usize = V5_RECURRENT_WIDTH as usize;
const MAX_BONDS: usize = V5_MAX_BONDS as usize;
const MAX_BIN_CELLS: usize = 48;
const NO_BOND: u32 = u32::MAX;

const ORG_F32_STRIDE: usize = 40; // 10 float4s
const META_U32_STRIDE: usize = 12; // 3 uint4s
const BOND_ID_U32_STRIDE: usize = 8; // 4 ulongs as 8 u32s
const P1_F32_STRIDE: usize = 20; // 5 float4s
const P1_U32_STRIDE: usize = 8; // 2 uint4s
const CFG_U_WORDS: usize = 32;
const CFG_F_WORDS: usize = 72;
const QUEUE_WORDS: usize = 16;

const CU_N_ORGS: usize = 0;
const CU_TICK_LO: usize = 22;
const CU_TICK_HI: usize = 23;

const Q_FREE_TOP: usize = 0;
const Q_NEXT_CNT: usize = 2;
const Q_NEXT_ID_LO: usize = 3;
const Q_NEXT_ID_HI: usize = 4;
const Q_BIRTHS: usize = 5;
const Q_SOM_BIRTHS: usize = 6;
const Q_DEATHS: usize = 7;
const Q_REFUSED: usize = 8;
const Q_VASC_FLOW: usize = 9;
const Q_PRED_FLOW: usize = 10;
const Q_SIG_FLOW: usize = 11;

const THREADS_1D: usize = 256;

/// Plain-data symmetric bond slot for upload / full snapshot readback.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct V5MetalBond {
    /// Partner dense index (`u32::MAX` if empty).
    pub partner_slot: u32,
    /// Immutable partner `OrganismId` (`0` if empty).
    pub partner_id: u64,
    /// Preferred attachment angle in local body frame.
    pub rest_angle: f32,
}

impl V5MetalBond {
    /// Empty bond slot.
    pub const EMPTY: Self = Self {
        partner_slot: NO_BOND,
        partner_id: 0,
        rest_angle: 0.0,
    };
}

/// Plain-data `field-ecology-v5` organism row for upload & full snapshot readback.
#[derive(Debug, Clone)]
pub struct V5MetalOrganism {
    /// Stable monotonic organism identity (`INV-07`).
    pub id: u64,
    /// Root founder lineage identity.
    pub lineage: u64,
    /// Mitotic generation count.
    pub generation: u32,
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
    /// Free internal ATP energy `E > 0`.
    pub energy: f64,
    /// Previous tick energy.
    pub prev_energy: f64,
    /// Explicit conserved structural biomass `E_struct >= 0`.
    pub structural_energy: f64,
    /// Recurrent bioelectric/epigenetic state `h[0..4]`.
    pub recurrent: [f32; REC_LEN],
    /// Expressed 4D epigenetic chemistry `c_eff[0..4]`.
    pub expressed_chem: [f32; CHEM],
    /// Heritable baseline 4D chemistry `c_base[0..4]`.
    pub base_chem: [f32; CHEM],
    /// Heritable 4D asymmetric division kick.
    pub epigenetic_kick: [f32; REC_LEN],
    /// Heritable preferred budding angle offset.
    pub base_bud_angle: f32,
    /// Heritable preferred bond valence cap.
    pub base_valence: f32,
    /// Heritable baseline bond logit bias.
    pub base_bond_bias: f32,
    /// Heritable baseline role preference `[hunt_bias, armor_bias]`.
    pub base_role_bias: [f32; 2],
    /// Held active stretch muscle command.
    pub muscle_stretch: f32,
    /// Held active angular bending muscle command.
    pub muscle_bend: f32,
    /// Held 3-way Pareto role `[graze, hunt, armor]`.
    pub role: [f32; 3],
    /// Held bond desire `[0, 1]`.
    pub bond_desire: f32,
    /// Held bond detachment trigger `[0, 1]`.
    pub bond_detach: f32,
    /// Persistent symmetric bond table (`0..=4`).
    pub bonds: [V5MetalBond; MAX_BONDS],
    /// Packed IEEE binary16 independent brain weights (`W1, b1, W2, b2, E_reg`).
    pub weights_f16: Vec<u16>,
}

/// Lightweight render & morphology row downloaded without touching neural weights (`INV-09`).
#[derive(Debug, Clone, Copy)]
pub struct V5MetalRenderCell {
    /// Stable monotonic organism identity (`INV-07`).
    pub id: u64,
    /// Founding lineage identity.
    pub lineage: u64,
    /// Mitotic generation count.
    pub generation: u32,
    /// Integer age in ticks.
    pub age_ticks: u32,
    /// Continuous world position `[x, y]`.
    pub position: [f32; 2],
    /// Continuous velocity `[vx, vy]`.
    pub velocity: [f32; 2],
    /// Body heading angle in radians (for polarized sphere rendering).
    pub heading: f32,
    /// Free internal energy `E > 0`.
    pub energy: f32,
    /// Expressed 4D chemistry `c_eff`.
    pub expressed_chem: [f32; CHEM],
    /// Genetic 4D chemistry `c_base`.
    pub base_chem: [f32; CHEM],
    /// Active 3-way Pareto role `[grazer, hunter, armor]`.
    pub role: [f32; 3],
    /// Bonded partner dense slots (`u32::MAX` = none) for pure `INV-09` bond filament view.
    pub bond_slots: [u32; MAX_BONDS],
}

/// Full summary telemetry + connected-component morphology stats read cleanly from GPU.
#[derive(Debug, Clone, Copy, Default)]
pub struct V5MetalSummary {
    /// Committed simulation tick.
    pub tick: u64,
    /// Live cell count.
    pub population: u32,
    /// Births committed since last counter clear.
    pub births_window: u64,
    /// Somatic birth-bonded divisions since last counter clear.
    pub somatic_births_window: u64,
    /// Deaths committed since last counter clear.
    pub deaths_window: u64,
    /// Capacity-refused births since last counter clear (`INV-12`).
    pub refused_births_window: u64,
    /// Total conserved field energy.
    pub field_energy: f64,
    /// Total live organism energy (`sum(E + E_struct)`).
    pub organism_energy: f64,
    /// Cumulative bond-routed ATP flow over window.
    pub vascular_flow_window: f64,
    /// Cumulative contact predation assimilation over window.
    pub predation_flow_window: f64,
    /// Cumulative active chemical signaling cost over window.
    pub signaling_flow_window: f64,
    /// Mean active bonds per live cell.
    pub mean_bonds: f64,
    /// Fraction of live cells in multicellular bodies (`size >= 2`).
    pub multicellular_fraction: f64,
    /// Number of multicellular connected bodies (`size >= 2`).
    pub multicellular_bodies: usize,
    /// Number of large bodies (`size >= 10`).
    pub large_bodies: usize,
    /// Mean size of multicellular bodies (`size >= 2`).
    pub mean_body_size: f64,
    /// 90th-percentile multicellular body size (`size >= 2`).
    pub p90_body_size: usize,
    /// Largest connected bonded organism (cell count).
    pub max_body_size: usize,
    /// Fraction of bonded cells with degree 1..=2 (chains/filaments/rings).
    pub chain_cell_fraction: f64,
    /// Fraction of bonded cells with degree 3..=4 (branched skeletons/cores).
    pub branch_cell_fraction: f64,
    /// Mean cell speed (`world_units / s`).
    pub mean_speed: f64,
    /// True center-of-mass translation speed across bodies of `size >= 4` (`world_units / s`).
    pub cohesive_com_speed: f64,
    /// Mean within-body role specialization std dev across bodies of `size >= 5`.
    pub organ_differentiation: f64,
    /// Mean role shares `[grazer, hunter, armor]`.
    pub mean_roles: [f64; 3],
    /// Mean clonal divergence `||c_eff - c_base||_2`.
    pub epigenetic_divergence: f64,
    /// Mean generation across live cells.
    pub mean_generation: f64,
    /// Maximum generation across live cells.
    pub max_generation: u32,
    /// Distinct surviving ancestral lineages.
    pub distinct_lineages: u32,
}

struct V5MetalPipelines {
    zero_bins: Pipeline,
    bin_occ: Pipeline,
    pass1: Pipeline,
    uptake_grant: Pipeline,
    pass2: Pipeline,
    pass3_remap: Pipeline,
    reclaim_dead: Pipeline,
    finalize_q: Pipeline,
    diffuse: Pipeline,
    copy_planes: Pipeline,
    apply_dep: Pipeline,
    res_weights: Pipeline,
    res_inject: Pipeline,
    pyr_down4: Pipeline,
    pyr_smooth_h: Pipeline,
    pyr_smooth_v: Pipeline,
}

struct DiffPlan {
    substeps: u32,
    spec_u: Buffer<u32>,
    spec_f_mid: Buffer<f32>,
    spec_f_last: Buffer<f32>,
}

/// 100% GPU-resident Apple Silicon Metal simulation world for `field-ecology-v5`.
pub struct V5MetalWorld {
    owner: DeviceOwner,
    pipes: V5MetalPipelines,
    config: ValidatedConfig,
    v5: V5Config,
    shape: V5BrainShape,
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
    field_next: Buffer<f32>,
    field_tmp: Buffer<f32>,
    barrier_buf: Buffer<f32>,
    l1_planes: Buffer<f32>,
    l1_tmp: Buffer<f32>,
    l2_planes: Buffer<f32>,
    l2_tmp: Buffer<f32>,
    l1_down_dims: Buffer<u32>,
    l2_down_dims: Buffer<u32>,
    l1_smooth_dims: Buffer<u32>,
    l2_smooth_dims: Buffer<u32>,
    acc_field: Buffer<u32>,
    cell_occ: Buffer<u32>,
    cell_demand: Buffer<u32>,
    cell_grant_scale: Buffer<f32>,
    res_weights: Buffer<f32>,
    pockets_buf: Buffer<f32>,
    bin_counts: Buffer<u32>,
    bin_entries: Buffer<u32>,
    org_cur: Buffer<f32>,
    org_nxt: Buffer<f32>,
    meta_cur: Buffer<u32>,
    meta_nxt: Buffer<u32>,
    bond_ids_cur: Buffer<u32>,
    bond_ids_nxt: Buffer<u32>,
    p1_f32: Buffer<f32>,
    p1_u32: Buffer<u32>,
    weights_slab: Buffer<u32>,
    free_slots: Buffer<u32>,
    dead_slots: Buffer<u32>,
    old_to_new: Buffer<u32>,
    new_to_old: Buffer<u32>,
    post_p2_has_free: Buffer<u32>,
    queues: Buffer<u32>,
    diff_energy: DiffPlan,
    diff_chem: DiffPlan,
}

impl V5MetalWorld {
    /// Upload an initial or checkpoint-restored `field-ecology-v5` world onto Apple Metal.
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
        initial_field: &[f32],
        pockets: &[V5PocketSpec],
        initial_organisms: &[V5MetalOrganism],
    ) -> Result<Self, CoreError> {
        let cfg = config.config();
        let v5 = cfg.v5.clone().ok_or_else(|| CoreError::StateConflict {
            operation: "V5MetalWorld::new",
            detail: "configuration does not contain [v5]".into(),
        })?;
        let hidden = cfg.controller.hidden_widths.first().copied().unwrap_or(16);
        let shape = V5BrainShape::new(hidden)?;
        let grid = FieldGrid::new(
            cfg.world.grid_width,
            cfg.world.grid_height,
            cfg.world.width,
            cfg.world.height,
        )?;
        let gx = grid.cells_x() as usize;
        let gy = grid.cells_y() as usize;
        let cells = gx * gy;
        if initial_field.len() != PLANES * cells {
            return Err(CoreError::LayoutMismatch {
                buffer: "metal v5 initial field",
                detail: format!(
                    "expected {} F32 values ({} planes x {} cells), got {}",
                    PLANES * cells,
                    PLANES,
                    cells,
                    initial_field.len()
                ),
            });
        }
        let max_pop =
            usize::try_from(cfg.population.maximum_count).map_err(|_| CoreError::Overflow {
                quantity: "metal v5 maximum_count",
            })?;
        let n_init = initial_organisms.len();
        if n_init > max_pop {
            return Err(CoreError::LayoutMismatch {
                buffer: "metal v5 initial organisms",
                detail: format!("initial count {n_init} exceeds maximum_count {max_pop}"),
            });
        }

        let d0 = 2.0 * v5.mechanics.cell_radius;
        let interact_r = d0
            .max(d0 * v5.ecology.bite_range_diameters)
            .max(d0 * v5.bonds.contact_bond_range_diameters);
        let bx = ((cfg.world.width / interact_r).floor() as usize).max(4);
        let by = ((cfg.world.height / interact_r).floor() as usize).max(4);
        let n_bins = bx * by;
        let l1_w = (gx / 4).max(1);
        let l1_h = (gy / 4).max(1);
        let l2_w = (gx / 16).max(1);
        let l2_h = (gy / 16).max(1);
        let l1_cells = l1_w * l1_h;
        let l2_cells = l2_w * l2_h;

        let dt = config.report().timestep.seconds_per_tick();
        let cooldown_ticks = ((cfg.reproduction.cooldown_seconds / dt).ceil().max(1.0)) as u32;
        let clamp_y = v5.environment.enabled && v5.environment.layout == "benthic";
        let res_mode: u32 = match v5.resources.mode.as_str() {
            "sunlight" => 1,
            "vents" => 2,
            _ => 0,
        };
        let variant_u: u32 = match cfg.model.as_str() {
            FIELD_ECOLOGY_V5_CHEMISTRY_ONLY => 1,
            FIELD_ECOLOGY_V5_FRESH_OFFSPRING => 2,
            FIELD_ECOLOGY_V5_FIXED_CONTROLLER => 3,
            _ => 0,
        };

        let barrier_slice =
            &initial_field[V5_BARRIER_PLANE * cells..(V5_BARRIER_PLANE + 1) * cells];
        let open_cells = barrier_slice.iter().filter(|&&b| b < 0.5).count();

        let owner = DeviceOwner::open(Limits::UNBOUNDED)?;
        let library = owner.library(V5_METAL_MSL, MathMode::Safe)?;
        let pipe = |name: &'static str| -> Result<Pipeline, CoreError> {
            library.pipeline(name).map_err(metal)
        };
        let pipes = V5MetalPipelines {
            zero_bins: pipe("v5_zero_bins_and_acc")?,
            bin_occ: pipe("v5_bin_and_occ")?,
            pass1: pipe("v5_pass1_biophysics")?,
            uptake_grant: pipe("v5_uptake_grant_and_debit")?,
            pass2: pipe("v5_pass2_neural_settle")?,
            pass3_remap: pipe("v5_pass3_remap_bonds")?,
            reclaim_dead: pipe("v5_reclaim_dead_slots")?,
            finalize_q: pipe("v5_finalize_queues")?,
            diffuse: pipe("v5_field_diffuse_step")?,
            copy_planes: pipe("v5_copy_planes")?,
            apply_dep: pipe("v5_field_apply_deposits")?,
            res_weights: pipe("v5_resources_weights")?,
            res_inject: pipe("v5_resources_inject")?,
            pyr_down4: pipe("v5_pyramid_downsample4")?,
            pyr_smooth_h: pipe("v5_pyramid_smooth_h")?,
            pyr_smooth_v: pipe("v5_pyramid_smooth_v")?,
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
        cfg_u_host[9] = u32::from(v5.bonds.enabled);
        cfg_u_host[10] = v5.bonds.max_valence.clamp(1, V5_MAX_BONDS);
        cfg_u_host[11] = u32::from(v5.vascular.enabled);
        cfg_u_host[12] = u32::from(v5.ecology.predation_enabled);
        cfg_u_host[13] = u32::from(v5.vision.enabled);
        cfg_u_host[14] = u32::from(v5.vision.far_vision_enabled);
        cfg_u_host[15] = u32::from(v5.resources.enabled);
        cfg_u_host[16] = res_mode;
        cfg_u_host[17] = pockets.len() as u32;
        cfg_u_host[18] = u32::from(clamp_y);
        cfg_u_host[19] = open_cells as u32;
        cfg_u_host[20] = (cfg.seed & 0xffff_ffff) as u32;
        cfg_u_host[21] = (cfg.seed >> 32) as u32;
        cfg_u_host[22] = (initial_tick & 0xffff_ffff) as u32;
        cfg_u_host[23] = (initial_tick >> 32) as u32;
        cfg_u_host[24] = cooldown_ticks;
        cfg_u_host[25] = l1_w as u32;
        cfg_u_host[26] = l1_h as u32;
        cfg_u_host[27] = l2_w as u32;
        cfg_u_host[28] = l2_h as u32;

        let mut cfg_f_host = [0.0_f32; CFG_F_WORDS];
        cfg_f_host[0] = cfg.world.width as f32;
        cfg_f_host[1] = cfg.world.height as f32;
        cfg_f_host[2] = dt as f32;
        cfg_f_host[3] = cfg.chemistry.uptake_capacity_per_second as f32;
        cfg_f_host[4] = cfg.chemistry.uptake_half_saturation_density as f32;
        cfg_f_host[5] = cfg.chemistry.maximum_efficiency.clamp(0.05, 1.0) as f32;
        cfg_f_host[6] = cfg.sensors.internal_energy_scale as f32;
        cfg_f_host[7] = cfg.costs.basal_energy_per_second as f32;
        cfg_f_host[8] = cfg.costs.neural_energy_per_parameter_evaluation as f32;
        cfg_f_host[9] = cfg.costs.birth_energy as f32;
        cfg_f_host[10] = cfg.reproduction.maximum_attempt_rate_per_second as f32;
        cfg_f_host[11] = cfg.reproduction.minimum_parent_energy_before_attempt as f32;
        cfg_f_host[12] = cfg.reproduction.minimum_child_energy as f32;
        cfg_f_host[13] = cfg.reproduction.minimum_parent_energy_after_split as f32;
        cfg_f_host[14] = cfg.death.residual_energy_recycle_fraction as f32;
        cfg_f_host[15] = cfg.world.tiny_energy_threshold as f32;
        cfg_f_host[16] = v5.mechanics.cell_radius as f32;
        cfg_f_host[17] = v5.mechanics.drag_parallel as f32;
        cfg_f_host[18] = v5.mechanics.anisotropic_drag_ratio as f32;
        cfg_f_host[19] = v5.mechanics.max_acceleration as f32;
        cfg_f_host[20] = v5.mechanics.max_speed as f32;
        cfg_f_host[21] = v5.mechanics.turn_rate_limit as f32;
        cfg_f_host[22] = v5.mechanics.hard_core_stiffness as f32;
        cfg_f_host[23] = v5.mechanics.active_work_cost as f32;
        cfg_f_host[24] = v5.mechanics.gravity as f32;
        cfg_f_host[25] = v5.bonds.rest_length_diameters as f32;
        cfg_f_host[26] = v5.bonds.break_length_diameters as f32;
        cfg_f_host[27] = v5.bonds.contact_bond_range_diameters as f32;
        cfg_f_host[28] = v5.bonds.stretch_stiffness as f32;
        cfg_f_host[29] = v5.bonds.damping as f32;
        cfg_f_host[30] = v5.bonds.bend_stiffness as f32;
        cfg_f_host[31] = v5.bonds.muscle_stretch_amp as f32;
        cfg_f_host[32] = v5.bonds.muscle_bend_amp as f32;
        cfg_f_host[33] = v5.bonds.kin_bond_threshold as f32;
        cfg_f_host[34] = v5.bonds.birth_bond_bias as f32;
        cfg_f_host[35] = v5.vascular.atp_conductance as f32;
        cfg_f_host[36] = v5.vascular.max_transfer_fraction as f32;
        cfg_f_host[37] = v5.vascular.conduction_loss_fraction as f32;
        cfg_f_host[38] = v5.vascular.bioelectric_coupling as f32;
        cfg_f_host[39] = v5.vascular.bioelectric_diffusion as f32;
        cfg_f_host[40] = v5.ecology.bite_range_diameters as f32;
        cfg_f_host[41] = v5.ecology.bite_rate_per_second as f32;
        cfg_f_host[42] = v5.ecology.kin_mismatch_threshold as f32;
        cfg_f_host[43] = v5.ecology.predation_efficiency as f32;
        cfg_f_host[44] = v5.ecology.detritus_fraction as f32;
        cfg_f_host[45] = v5.ecology.armor_damage_reduction as f32;
        cfg_f_host[46] = v5.ecology.armor_maintenance_per_second as f32;
        cfg_f_host[47] = v5.ecology.bite_maintenance_per_second as f32;
        cfg_f_host[48] = v5.ecology.structural_biomass_energy as f32;
        cfg_f_host[49] = v5.ecology.bond_homeostasis_discount as f32;
        cfg_f_host[50] = v5.ecology.senescence_scale_seconds as f32;
        cfg_f_host[51] = v5.ecology.senescence_max_multiplier as f32;
        cfg_f_host[52] = v5.vision.metabolic_shed_rate as f32;
        cfg_f_host[53] = v5.vision.active_emit_rate as f32;
        cfg_f_host[54] = v5.vision.active_emit_cost as f32;
        cfg_f_host[55] = v5.vision.epi_state_rate as f32;
        cfg_f_host[56] = v5.vision.epi_modulation_strength as f32;
        cfg_f_host[57] = v5.vision.asymmetric_division_kick as f32;
        cfg_f_host[58] = v5.resources.power_per_area as f32;
        cfg_f_host[59] = v5.resources.pocket_radius as f32;
        cfg_f_host[60] = v5.resources.pocket_period_seconds as f32;
        cfg_f_host[61] = v5.resources.background_fraction as f32;
        cfg_f_host[62] = v5.resources.canopy_shading as f32;
        cfg_f_host[63] = v5.environment.wall_restitution as f32;
        cfg_f_host[64] = v5.mutation.somatic_weight_probability as f32;
        cfg_f_host[65] = v5.mutation.germline_weight_probability as f32;
        cfg_f_host[66] = v5.mutation.weight_std as f32;
        cfg_f_host[67] = v5.mutation.macro_mutation_probability as f32;
        cfg_f_host[68] = v5.mutation.trait_std as f32;
        cfg_f_host[69] = v5.mutation.ereg_probability as f32;

        // Pack pocket specs (2 float4s per pocket)
        let mut h_pockets = vec![0.0_f32; pockets.len().max(1) * 8];
        for (k, p) in pockets.iter().enumerate() {
            h_pockets[k * 8] = p.origin[0] as f32;
            h_pockets[k * 8 + 1] = p.origin[1] as f32;
            h_pockets[k * 8 + 2] = p.velocity[0] as f32;
            h_pockets[k * 8 + 3] = p.velocity[1] as f32;
            h_pockets[k * 8 + 4] = p.phase as f32;
        }

        // Pack initial organisms + bonds + F16 brain slab
        let w_words_per_org = shape.total_params / 2;
        let mut h_org = vec![0.0_f32; max_pop * ORG_F32_STRIDE];
        let mut h_meta = vec![0_u32; max_pop * META_U32_STRIDE];
        let mut h_bond_ids = vec![0_u32; max_pop * BOND_ID_U32_STRIDE];
        let mut h_weights = vec![0_u32; max_pop * w_words_per_org];

        for (i, org) in initial_organisms.iter().enumerate() {
            if org.weights_f16.len() != shape.total_params {
                return Err(CoreError::LayoutMismatch {
                    buffer: "metal v5 organism weights",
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
            h_org[ob + 7] = org.structural_energy as f32;
            h_org[ob + 8..ob + 12].copy_from_slice(&org.recurrent);
            h_org[ob + 12..ob + 16].copy_from_slice(&org.expressed_chem);
            h_org[ob + 16..ob + 20].copy_from_slice(&org.base_chem);
            h_org[ob + 20..ob + 24].copy_from_slice(&org.epigenetic_kick);
            h_org[ob + 24] = org.base_bud_angle;
            h_org[ob + 25] = org.base_valence;
            h_org[ob + 26] = org.base_bond_bias;
            h_org[ob + 27] = org.base_role_bias[0];
            h_org[ob + 28] = org.muscle_stretch;
            h_org[ob + 29] = org.muscle_bend;
            h_org[ob + 30] = org.role[0];
            h_org[ob + 31] = org.role[1];
            h_org[ob + 32] = org.role[2];
            h_org[ob + 33] = org.bond_desire;
            h_org[ob + 34] = org.bond_detach;
            h_org[ob + 35] = org.base_role_bias[1];
            for k in 0..MAX_BONDS {
                h_org[ob + 36 + k] = org.bonds[k].rest_angle;
            }

            let mb = i * META_U32_STRIDE;
            h_meta[mb] = (org.id & 0xffff_ffff) as u32;
            h_meta[mb + 1] = (org.id >> 32) as u32;
            h_meta[mb + 2] = (org.lineage & 0xffff_ffff) as u32;
            h_meta[mb + 3] = org.age_ticks.min(u64::from(u32::MAX)) as u32;
            h_meta[mb + 4] = (org.cooldown_until & 0xffff_ffff) as u32;
            h_meta[mb + 5] = i as u32;
            h_meta[mb + 6] = org.generation;
            h_meta[mb + 7] = (org.lineage >> 32) as u32;
            for k in 0..MAX_BONDS {
                h_meta[mb + 8 + k] = org.bonds[k].partner_slot;
                let bid = org.bonds[k].partner_id;
                h_bond_ids[i * BOND_ID_U32_STRIDE + k * 2] = (bid & 0xffff_ffff) as u32;
                h_bond_ids[i * BOND_ID_U32_STRIDE + k * 2 + 1] = (bid >> 32) as u32;
            }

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

        let diff_energy = build_diff_plan(
            &owner,
            grid,
            [0, 1, 1],
            cfg.world.diffusion,
            cfg.world.decay_per_second,
            dt,
        )?;
        let diff_chem = build_diff_plan(
            &owner,
            grid,
            [1, 4, 0],
            v5.vision.chem_diffusion,
            v5.vision.chem_decay_per_second,
            dt,
        )?;

        let cfg_u = owner.upload(&cfg_u_host)?;
        let cfg_f = owner.upload(&cfg_f_host)?;
        let field_cur = owner.upload(initial_field)?;
        let field_next = owner.upload(initial_field)?;
        let field_tmp = owner.zeroed::<f32>(PLANES * cells)?;
        let barrier_buf = owner.upload(barrier_slice)?;
        let l1_planes = owner.zeroed::<f32>(V5_ACTIVE_PLANES * l1_cells)?;
        let l1_tmp = owner.zeroed::<f32>(V5_ACTIVE_PLANES * l1_cells)?;
        let l2_planes = owner.zeroed::<f32>(V5_ACTIVE_PLANES * l2_cells)?;
        let l2_tmp = owner.zeroed::<f32>(V5_ACTIVE_PLANES * l2_cells)?;
        let l1_down_dims = owner.upload(&[gx as u32, gy as u32, l1_w as u32, l1_h as u32])?;
        let l2_down_dims = owner.upload(&[l1_w as u32, l1_h as u32, l2_w as u32, l2_h as u32])?;
        let l1_smooth_dims = owner.upload(&[l1_w as u32, l1_h as u32, u32::from(clamp_y), 0])?;
        let l2_smooth_dims = owner.upload(&[l2_w as u32, l2_h as u32, u32::from(clamp_y), 0])?;

        let acc_field = owner.zeroed::<u32>(V5_ACTIVE_PLANES * cells)?;
        let cell_occ = owner.zeroed::<u32>(cells)?;
        let cell_demand = owner.zeroed::<u32>(cells)?;
        let cell_grant_scale = owner.zeroed::<f32>(cells)?;
        let res_weights = owner.zeroed::<f32>(cells)?;
        let pockets_buf = owner.upload(&h_pockets)?;

        let bin_counts = owner.zeroed::<u32>(n_bins)?;
        let bin_entries = owner.zeroed::<u32>(n_bins * MAX_BIN_CELLS)?;

        let org_cur = owner.upload(&h_org)?;
        let org_nxt = owner.zeroed::<f32>(max_pop * ORG_F32_STRIDE)?;
        let meta_cur = owner.upload(&h_meta)?;
        let meta_nxt = owner.zeroed::<u32>(max_pop * META_U32_STRIDE)?;
        let bond_ids_cur = owner.upload(&h_bond_ids)?;
        let bond_ids_nxt = owner.zeroed::<u32>(max_pop * BOND_ID_U32_STRIDE)?;
        let p1_f32 = owner.zeroed::<f32>(max_pop * P1_F32_STRIDE)?;
        let p1_u32 = owner.zeroed::<u32>(max_pop * P1_U32_STRIDE)?;
        let weights_slab = owner.upload(&h_weights)?;
        let free_slots = owner.upload(&h_free)?;
        let dead_slots = owner.zeroed::<u32>(max_pop)?;
        let old_to_new = owner.zeroed::<u32>(max_pop)?;
        let new_to_old = owner.zeroed::<u32>(max_pop)?;
        let post_p2_has_free = owner.zeroed::<u32>(max_pop)?;
        let queues = owner.upload(&h_queues)?;

        let mut world = Self {
            owner,
            pipes,
            config,
            v5,
            shape,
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
            field_next,
            field_tmp,
            barrier_buf,
            l1_planes,
            l1_tmp,
            l2_planes,
            l2_tmp,
            l1_down_dims,
            l2_down_dims,
            l1_smooth_dims,
            l2_smooth_dims,
            acc_field,
            cell_occ,
            cell_demand,
            cell_grant_scale,
            res_weights,
            pockets_buf,
            bin_counts,
            bin_entries,
            org_cur,
            org_nxt,
            meta_cur,
            meta_nxt,
            bond_ids_cur,
            bond_ids_nxt,
            p1_f32,
            p1_u32,
            weights_slab,
            free_slots,
            dead_slots,
            old_to_new,
            new_to_old,
            post_p2_has_free,
            queues,
            diff_energy,
            diff_chem,
        };

        // Build initial 3-level vision pyramid on GPU before tick 0!
        world.rebuild_pyramid_gpu()?;
        Ok(world)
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

    /// Active `[v5]` configuration.
    #[must_use]
    pub const fn v5_config(&self) -> &V5Config {
        &self.v5
    }

    fn rebuild_pyramid_gpu(&mut self) -> Result<(), CoreError> {
        let g1 = Grid::linear(
            (V5_ACTIVE_PLANES * self.l1_cells).div_ceil(THREADS_1D),
            THREADS_1D,
        );
        let g2 = Grid::linear(
            (V5_ACTIVE_PLANES * self.l2_cells).div_ceil(THREADS_1D),
            THREADS_1D,
        );
        let b_d1 = [
            self.l1_down_dims.reads(),
            self.field_cur.reads(),
            self.l1_planes.writes(),
        ];
        let b_d2 = [
            self.l2_down_dims.reads(),
            self.l1_planes.reads(),
            self.l2_planes.writes(),
        ];
        let b_s1h = [
            self.l1_smooth_dims.reads(),
            self.l1_planes.reads(),
            self.l1_tmp.writes(),
        ];
        let b_s1v = [
            self.l1_smooth_dims.reads(),
            self.l1_tmp.reads(),
            self.l1_planes.writes(),
        ];
        let b_s2h = [
            self.l2_smooth_dims.reads(),
            self.l2_planes.reads(),
            self.l2_tmp.writes(),
        ];
        let b_s2v = [
            self.l2_smooth_dims.reads(),
            self.l2_tmp.reads(),
            self.l2_planes.writes(),
        ];
        let kernels = [
            Kernel {
                pipeline: &self.pipes.pyr_down4,
                bindings: &b_d1,
                grid: g1,
            },
            Kernel {
                pipeline: &self.pipes.pyr_down4,
                bindings: &b_d2,
                grid: g2,
            },
            Kernel {
                pipeline: &self.pipes.pyr_smooth_h,
                bindings: &b_s1h,
                grid: g1,
            },
            Kernel {
                pipeline: &self.pipes.pyr_smooth_v,
                bindings: &b_s1v,
                grid: g1,
            },
            Kernel {
                pipeline: &self.pipes.pyr_smooth_h,
                bindings: &b_s2h,
                grid: g2,
            },
            Kernel {
                pipeline: &self.pipes.pyr_smooth_v,
                bindings: &b_s2v,
                grid: g2,
            },
        ];
        let _ = self.owner.submit_batch(&kernels)?;
        Ok(())
    }

    /// Advance the GPU-resident V5 world by exactly one tick inside ONE Metal command buffer.
    ///
    /// # Errors
    /// Returns [`CoreError`] on Metal dispatch or readback failure.
    #[expect(
        clippy::too_many_lines,
        reason = "single Metal command buffer submission chains all V5 phases cleanly"
    )]
    pub fn step(&mut self) -> Result<(), CoreError> {
        self.cfg_u_host[CU_N_ORGS] = self.population as u32;
        self.cfg_u_host[CU_TICK_LO] = (self.tick & 0xffff_ffff) as u32;
        self.cfg_u_host[CU_TICK_HI] = (self.tick >> 32) as u32;
        self.owner.write_slice(self.cfg_u, 0, &self.cfg_u_host)?;

        let n_orgs = self.population;
        let zero_span = (V5_ACTIVE_PLANES * self.cells).max(self.n_bins);
        let g_zero = Grid::linear(zero_span.div_ceil(THREADS_1D), THREADS_1D);
        let g_cells = Grid::linear(self.cells.div_ceil(THREADS_1D), THREADS_1D);
        let g_orgs = Grid::linear(n_orgs.max(1).div_ceil(THREADS_1D), THREADS_1D);
        let remap_bound = (n_orgs * 2 + 256).min(self.max_pop).max(1);
        let g_remap = Grid::linear(remap_bound.div_ceil(THREADS_1D), THREADS_1D);
        let g_l1 = Grid::linear(
            (V5_ACTIVE_PLANES * self.l1_cells).div_ceil(THREADS_1D),
            THREADS_1D,
        );
        let g_l2 = Grid::linear(
            (V5_ACTIVE_PLANES * self.l2_cells).div_ceil(THREADS_1D),
            THREADS_1D,
        );

        let mut bindings: Vec<Vec<crate::owner::Binding>> = Vec::with_capacity(48);
        let mut kernels_spec: Vec<(&Pipeline, Grid)> = Vec::with_capacity(48);

        // 0. Zero bins, occupancy, cell demand, and atomic field deposit accumulators
        bindings.push(vec![
            self.cfg_u.reads(),
            self.bin_counts.writes(),
            self.cell_occ.writes(),
            self.cell_demand.writes(),
            self.acc_field.writes(),
            self.queues.writes(),
        ]);
        kernels_spec.push((&self.pipes.zero_bins, g_zero));

        if n_orgs > 0 {
            // 1. Spatial hash & occupancy
            bindings.push(vec![
                self.cfg_u.reads(),
                self.cfg_f.reads(),
                self.org_cur.reads(),
                self.bin_counts.writes(),
                self.bin_entries.writes(),
                self.cell_occ.writes(),
            ]);
            kernels_spec.push((&self.pipes.bin_occ, g_orgs));

            // 2. Pass 1: steric, predation demand, bond stretch+bending, proposals, uptake demand
            bindings.push(vec![
                self.cfg_u.reads(),
                self.cfg_f.reads(),
                self.org_cur.reads(),
                self.meta_cur.reads(),
                self.bond_ids_cur.reads(),
                self.field_cur.reads(),
                self.bin_counts.reads(),
                self.bin_entries.reads(),
                self.p1_f32.writes(),
                self.p1_u32.writes(),
                self.cell_demand.writes(),
            ]);
            kernels_spec.push((&self.pipes.pass1, g_orgs));
        }

        // 3. Uptake grant ratios & pre-transport field debit -> `field_next` (working post-uptake)
        bindings.push(vec![
            self.cfg_u.reads(),
            self.field_cur.reads(),
            self.cell_demand.reads(),
            self.cell_grant_scale.writes(),
            self.field_next.writes(),
        ]);
        kernels_spec.push((&self.pipes.uptake_grant, g_cells));

        if n_orgs > 0 {
            // 4. Pass 2: 3-level vision, 36->H->16 brain, settlement, RFT motion, mitosis, death
            bindings.push(vec![
                self.cfg_u.reads(),
                self.cfg_f.reads(),
                self.org_cur.reads(),
                self.meta_cur.reads(),
                self.bond_ids_cur.reads(),
                self.p1_f32.reads(),
                self.p1_u32.reads(),
                self.field_cur.reads(),
                self.l1_planes.reads(),
                self.l2_planes.reads(),
                self.cell_grant_scale.reads(),
                self.bin_counts.reads(),
                self.bin_entries.reads(),
                self.weights_slab.writes(),
                self.org_nxt.writes(),
                self.meta_nxt.writes(),
                self.bond_ids_nxt.writes(),
                self.acc_field.writes(),
                self.queues.writes(),
                self.free_slots.writes(),
                self.dead_slots.writes(),
                self.old_to_new.writes(),
                self.new_to_old.writes(),
                self.post_p2_has_free.writes(),
            ]);
            kernels_spec.push((&self.pipes.pass2, g_orgs));

            // 5. Pass 3: Zero-race symmetric bond remap & mutual contact-bond handshake
            bindings.push(vec![
                self.cfg_u.reads(),
                self.cfg_f.reads(),
                self.org_nxt.writes(),
                self.meta_nxt.writes(),
                self.bond_ids_nxt.writes(),
                self.old_to_new.reads(),
                self.new_to_old.reads(),
                self.p1_u32.reads(),
                self.post_p2_has_free.reads(),
                self.queues.reads(),
            ]);
            kernels_spec.push((&self.pipes.pass3_remap, g_remap));

            // 6. Reclaim dead genome slots & finalize queues
            bindings.push(vec![
                self.queues.reads(),
                self.free_slots.writes(),
                self.dead_slots.reads(),
            ]);
            kernels_spec.push((&self.pipes.reclaim_dead, g_orgs));

            bindings.push(vec![self.cfg_u.reads(), self.queues.writes()]);
            kernels_spec.push((&self.pipes.finalize_q, Grid::linear(1, 1)));
        }

        // 7. Field diffusion + decay: `field_next` (post-uptake) -> `field_cur` (new committed field!)
        // Ping-pong using `field_tmp`, landing final planes directly in `field_cur`!
        let mut encode_diff = |plan: &DiffPlan| {
            let subs = plan.substeps;
            if subs == 0 {
                bindings.push(vec![
                    self.cfg_u.reads(),
                    plan.spec_u.reads(),
                    self.field_next.reads(),
                    self.field_cur.writes(),
                ]);
                kernels_spec.push((&self.pipes.copy_planes, g_cells));
                return;
            }
            // Route so the last substep writes into `self.field_cur`
            // Substeps: if subs == 1: field_next -> field_cur
            // If subs == 2: field_next -> field_tmp -> field_cur
            // If subs == 3: field_next -> field_cur -> field_tmp -> field_cur
            let mut src_buf = self.field_next;
            for step_i in 0..subs {
                let remaining = subs - 1 - step_i;
                let dst_buf = if remaining == 0 {
                    self.field_cur
                } else if remaining % 2 == 1 {
                    self.field_tmp
                } else {
                    self.field_cur
                };
                let sf = if remaining == 0 {
                    plan.spec_f_last
                } else {
                    plan.spec_f_mid
                };
                bindings.push(vec![
                    self.cfg_u.reads(),
                    plan.spec_u.reads(),
                    sf.reads(),
                    src_buf.reads(),
                    self.barrier_buf.reads(),
                    dst_buf.writes(),
                ]);
                kernels_spec.push((&self.pipes.diffuse, g_cells));
                src_buf = dst_buf;
            }
        };
        encode_diff(&self.diff_energy);
        encode_diff(&self.diff_chem);

        // 8. Apply post-motion energy (corpses/detritus) & chemical signal deposits into `field_cur`
        bindings.push(vec![
            self.cfg_u.reads(),
            self.acc_field.reads(),
            self.field_cur.writes(),
        ]);
        kernels_spec.push((&self.pipes.apply_dep, g_cells));

        // 9. Exact C.17 scarce pulsing nutrient pockets / sunlight / vents into `field_cur`
        if self.v5.resources.enabled {
            bindings.push(vec![
                self.cfg_u.reads(),
                self.cfg_f.reads(),
                self.pockets_buf.reads(),
                self.barrier_buf.reads(),
                self.cell_occ.reads(),
                self.res_weights.writes(),
                self.queues.writes(),
            ]);
            kernels_spec.push((&self.pipes.res_weights, g_cells));

            bindings.push(vec![
                self.cfg_u.reads(),
                self.cfg_f.reads(),
                self.res_weights.reads(),
                self.queues.reads(),
                self.field_cur.writes(),
            ]);
            kernels_spec.push((&self.pipes.res_inject, g_cells));
        }

        // 10. Rebuild 3-level vision pyramid (`L0 -> L1 -> L2` + smooth) on `field_cur`
        bindings.push(vec![
            self.l1_down_dims.reads(),
            self.field_cur.reads(),
            self.l1_planes.writes(),
        ]);
        kernels_spec.push((&self.pipes.pyr_down4, g_l1));

        bindings.push(vec![
            self.l2_down_dims.reads(),
            self.l1_planes.reads(),
            self.l2_planes.writes(),
        ]);
        kernels_spec.push((&self.pipes.pyr_down4, g_l2));

        bindings.push(vec![
            self.l1_smooth_dims.reads(),
            self.l1_planes.reads(),
            self.l1_tmp.writes(),
        ]);
        kernels_spec.push((&self.pipes.pyr_smooth_h, g_l1));

        bindings.push(vec![
            self.l1_smooth_dims.reads(),
            self.l1_tmp.reads(),
            self.l1_planes.writes(),
        ]);
        kernels_spec.push((&self.pipes.pyr_smooth_v, g_l1));

        bindings.push(vec![
            self.l2_smooth_dims.reads(),
            self.l2_planes.reads(),
            self.l2_tmp.writes(),
        ]);
        kernels_spec.push((&self.pipes.pyr_smooth_h, g_l2));

        bindings.push(vec![
            self.l2_smooth_dims.reads(),
            self.l2_tmp.reads(),
            self.l2_planes.writes(),
        ]);
        kernels_spec.push((&self.pipes.pyr_smooth_v, g_l2));

        let kernels: Vec<Kernel<'_>> = kernels_spec
            .into_iter()
            .zip(&bindings)
            .map(|((pipeline, grid), b)| Kernel {
                pipeline,
                bindings: b,
                grid,
            })
            .collect();
        let _ = self.owner.submit_batch(&kernels)?;

        // Swap organism double buffers & sync live count
        if n_orgs > 0 {
            std::mem::swap(&mut self.org_cur, &mut self.org_nxt);
            std::mem::swap(&mut self.meta_cur, &mut self.meta_nxt);
            std::mem::swap(&mut self.bond_ids_cur, &mut self.bond_ids_nxt);
            let mut q = [0_u32; QUEUE_WORDS];
            self.owner
                .read(self.queues, Purpose::Readback)?
                .read(&mut q)?;
            self.population = (q[Q_NEXT_CNT] as usize).min(self.max_pop);
        }
        self.tick += 1;
        Ok(())
    }

    /// Advance `ticks` ticks cleanly on GPU.
    ///
    /// # Errors
    /// Returns [`CoreError`] if any tick fails.
    pub fn step_many(&mut self, ticks: u64) -> Result<(), CoreError> {
        for _ in 0..ticks {
            self.step()?;
        }
        Ok(())
    }

    /// Reset windowed telemetry counters (`births`, `deaths`, `refused`, flows).
    ///
    /// # Errors
    /// Returns [`CoreError`] on Metal read/write error.
    pub fn reset_window_counters(&mut self) -> Result<(), CoreError> {
        let mut q = [0_u32; QUEUE_WORDS];
        self.owner
            .read(self.queues, Purpose::Readback)?
            .read(&mut q)?;
        q[Q_BIRTHS] = 0;
        q[Q_SOM_BIRTHS] = 0;
        q[Q_DEATHS] = 0;
        q[Q_REFUSED] = 0;
        q[Q_VASC_FLOW] = 0;
        q[Q_PRED_FLOW] = 0;
        q[Q_SIG_FLOW] = 0;
        self.owner.write_slice(self.queues, 0, &q)
    }

    /// Download lightweight telemetry + exact BFS connected-component morphology stats
    /// (without touching the neural weight slab!).
    ///
    /// # Errors
    /// Returns [`CoreError`] on Metal readback error.
    pub fn download_summary(&self) -> Result<V5MetalSummary, CoreError> {
        let mut q = [0_u32; QUEUE_WORDS];
        self.owner
            .read(self.queues, Purpose::Readback)?
            .read(&mut q)?;
        let mut field_all = vec![0.0_f32; PLANES * self.cells];
        self.owner
            .read(self.field_cur, Purpose::Readback)?
            .read(&mut field_all)?;
        let field_energy: f64 = field_all[..self.cells].iter().map(|&v| f64::from(v)).sum();

        let n = self.population;
        if n == 0 {
            return Ok(V5MetalSummary {
                tick: self.tick,
                population: 0,
                births_window: u64::from(q[Q_BIRTHS]),
                somatic_births_window: u64::from(q[Q_SOM_BIRTHS]),
                deaths_window: u64::from(q[Q_DEATHS]),
                refused_births_window: u64::from(q[Q_REFUSED]),
                field_energy,
                vascular_flow_window: f64::from(f32::from_bits(q[Q_VASC_FLOW])),
                predation_flow_window: f64::from(f32::from_bits(q[Q_PRED_FLOW])),
                signaling_flow_window: f64::from(f32::from_bits(q[Q_SIG_FLOW])),
                ..Default::default()
            });
        }

        let mut h_org = vec![0.0_f32; self.max_pop * ORG_F32_STRIDE];
        let mut h_meta = vec![0_u32; self.max_pop * META_U32_STRIDE];
        self.owner
            .read(self.org_cur, Purpose::Readback)?
            .read(&mut h_org)?;
        self.owner
            .read(self.meta_cur, Purpose::Readback)?
            .read(&mut h_meta)?;

        let mut org_e = 0.0_f64;
        let mut bond_sum = 0_u64;
        let mut spd_sum = 0.0_f64;
        let mut role_sum = [0.0_f64; 3];
        let mut epi_sum = 0.0_f64;
        let mut gen_sum = 0_u64;
        let mut max_gen = 0_u32;
        let mut lineages = BTreeSet::new();

        // BFS connected components over live bond graph
        let mut visited = vec![false; n];
        let mut queue = VecDeque::new();
        let mut multi_sizes: Vec<usize> = Vec::new();
        let mut multi_cells = 0_usize;
        let mut large_bodies = 0_usize;
        let mut chain_cells = 0_usize;
        let mut branch_cells = 0_usize;
        let mut bonded_total = 0_usize;
        let mut com_spd_sum = 0.0_f64;
        let mut com_spd_cnt = 0_usize;
        let mut org_diff_sum = 0.0_f64;
        let mut org_diff_cnt = 0_usize;

        for i in 0..n {
            let ob = i * ORG_F32_STRIDE;
            let mb = i * META_U32_STRIDE;
            org_e += f64::from(h_org[ob + 5]) + f64::from(h_org[ob + 7]);
            spd_sum += f64::from(h_org[ob + 2]).hypot(f64::from(h_org[ob + 3]));
            role_sum[0] += f64::from(h_org[ob + 30]);
            role_sum[1] += f64::from(h_org[ob + 31]);
            role_sum[2] += f64::from(h_org[ob + 32]);
            let mut d2 = 0.0_f64;
            for k in 0..CHEM {
                let df = f64::from(h_org[ob + 12 + k]) - f64::from(h_org[ob + 16 + k]);
                d2 += df * df;
            }
            epi_sum += d2.sqrt();
            let generation = h_meta[mb + 6];
            gen_sum += u64::from(generation);
            if generation > max_gen {
                max_gen = generation;
            }
            let lin = u64::from(h_meta[mb + 2]) | (u64::from(h_meta[mb + 7]) << 32);
            lineages.insert(lin);

            let mut deg = 0_usize;
            for k in 0..MAX_BONDS {
                let ps = h_meta[mb + 8 + k];
                if ps != NO_BOND && (ps as usize) < n {
                    deg += 1;
                }
            }
            bond_sum += deg as u64;
            if deg > 0 {
                bonded_total += 1;
                if deg <= 2 {
                    chain_cells += 1;
                } else {
                    branch_cells += 1;
                }
            }

            if visited[i] {
                continue;
            }
            visited[i] = true;
            queue.clear();
            queue.push_back(i);
            let mut members: Vec<usize> = Vec::new();
            let mut vx_s = 0.0_f64;
            let mut vy_s = 0.0_f64;
            let mut rs = [0.0_f64; 3];
            while let Some(u) = queue.pop_front() {
                members.push(u);
                let uob = u * ORG_F32_STRIDE;
                let umb = u * META_U32_STRIDE;
                vx_s += f64::from(h_org[uob + 2]);
                vy_s += f64::from(h_org[uob + 3]);
                rs[0] += f64::from(h_org[uob + 30]);
                rs[1] += f64::from(h_org[uob + 31]);
                rs[2] += f64::from(h_org[uob + 32]);
                for k in 0..MAX_BONDS {
                    let v = h_meta[umb + 8 + k] as usize;
                    if v < n && !visited[v] {
                        visited[v] = true;
                        queue.push_back(v);
                    }
                }
            }
            let sz = members.len();
            if sz >= 2 {
                multi_sizes.push(sz);
                multi_cells += sz;
            }
            if sz >= 10 {
                large_bodies += 1;
            }
            if sz >= 4 {
                let inv = 1.0 / (sz as f64);
                com_spd_sum += (vx_s * inv).hypot(vy_s * inv);
                com_spd_cnt += 1;
            }
            if sz >= 5 {
                let inv = 1.0 / (sz as f64);
                let mr = [rs[0] * inv, rs[1] * inv, rs[2] * inv];
                let mut var = 0.0_f64;
                for &u in &members {
                    let uob = u * ORG_F32_STRIDE;
                    for k in 0..3 {
                        let df = f64::from(h_org[uob + 30 + k]) - mr[k];
                        var += df * df;
                    }
                }
                org_diff_sum += (var * inv).sqrt();
                org_diff_cnt += 1;
            }
        }

        multi_sizes.sort_unstable();
        let inv_n = 1.0 / (n as f64);
        let inv_b = if bonded_total > 0 {
            1.0 / (bonded_total as f64)
        } else {
            0.0
        };
        let max_body_size = multi_sizes.last().copied().unwrap_or(1);
        let p90_body_size = if multi_sizes.is_empty() {
            1
        } else {
            multi_sizes[((multi_sizes.len() - 1) * 9) / 10]
        };
        let mean_body_size = if multi_sizes.is_empty() {
            1.0
        } else {
            (multi_cells as f64) / (multi_sizes.len() as f64)
        };

        Ok(V5MetalSummary {
            tick: self.tick,
            population: n as u32,
            births_window: u64::from(q[Q_BIRTHS]),
            somatic_births_window: u64::from(q[Q_SOM_BIRTHS]),
            deaths_window: u64::from(q[Q_DEATHS]),
            refused_births_window: u64::from(q[Q_REFUSED]),
            field_energy,
            organism_energy: org_e,
            vascular_flow_window: f64::from(f32::from_bits(q[Q_VASC_FLOW])),
            predation_flow_window: f64::from(f32::from_bits(q[Q_PRED_FLOW])),
            signaling_flow_window: f64::from(f32::from_bits(q[Q_SIG_FLOW])),
            mean_bonds: (bond_sum as f64) * inv_n,
            multicellular_fraction: (multi_cells as f64) * inv_n,
            multicellular_bodies: multi_sizes.len(),
            large_bodies,
            mean_body_size,
            p90_body_size,
            max_body_size,
            chain_cell_fraction: (chain_cells as f64) * inv_b,
            branch_cell_fraction: (branch_cells as f64) * inv_b,
            mean_speed: spd_sum * inv_n,
            cohesive_com_speed: if com_spd_cnt > 0 {
                com_spd_sum / (com_spd_cnt as f64)
            } else {
                0.0
            },
            organ_differentiation: if org_diff_cnt > 0 {
                org_diff_sum / (org_diff_cnt as f64)
            } else {
                0.0
            },
            mean_roles: [
                role_sum[0] * inv_n,
                role_sum[1] * inv_n,
                role_sum[2] * inv_n,
            ],
            epigenetic_divergence: epi_sum * inv_n,
            mean_generation: (gen_sum as f64) * inv_n,
            max_generation: max_gen,
            distinct_lineages: lineages.len() as u32,
        })
    }

    /// Download lightweight pure `INV-09` render rows + field planes (skips neural weights).
    ///
    /// # Errors
    /// Returns [`CoreError`] on Metal readback failure.
    pub fn download_render_snapshot(
        &self,
    ) -> Result<(Vec<f32>, Vec<V5MetalRenderCell>), CoreError> {
        let mut field = vec![0.0_f32; PLANES * self.cells];
        self.owner
            .read(self.field_cur, Purpose::Readback)?
            .read(&mut field)?;
        let n = self.population;
        if n == 0 {
            return Ok((field, Vec::new()));
        }
        let mut h_org = vec![0.0_f32; self.max_pop * ORG_F32_STRIDE];
        let mut h_meta = vec![0_u32; self.max_pop * META_U32_STRIDE];
        self.owner
            .read(self.org_cur, Purpose::Readback)?
            .read(&mut h_org)?;
        self.owner
            .read(self.meta_cur, Purpose::Readback)?
            .read(&mut h_meta)?;

        let mut rows = Vec::with_capacity(n);
        for i in 0..n {
            let ob = i * ORG_F32_STRIDE;
            let mb = i * META_U32_STRIDE;
            let id = u64::from(h_meta[mb]) | (u64::from(h_meta[mb + 1]) << 32);
            let lineage = u64::from(h_meta[mb + 2]) | (u64::from(h_meta[mb + 7]) << 32);
            let age_ticks = h_meta[mb + 3];
            let generation = h_meta[mb + 6];
            rows.push(V5MetalRenderCell {
                id,
                lineage,
                generation,
                age_ticks,
                position: [h_org[ob], h_org[ob + 1]],
                velocity: [h_org[ob + 2], h_org[ob + 3]],
                heading: h_org[ob + 4],
                energy: h_org[ob + 5],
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
                role: [h_org[ob + 30], h_org[ob + 31], h_org[ob + 32]],
                bond_slots: [
                    h_meta[mb + 8],
                    h_meta[mb + 9],
                    h_meta[mb + 10],
                    h_meta[mb + 11],
                ],
            });
        }
        Ok((field, rows))
    }

    fn decode_full_organism(
        h_org: &[f32],
        h_meta: &[u32],
        h_bids: &[u32],
        h_w: &[u32],
        i: usize,
        gslot_offset_words: usize,
        total_params: usize,
    ) -> V5MetalOrganism {
        let ob = i * ORG_F32_STRIDE;
        let mb = i * META_U32_STRIDE;
        let id = u64::from(h_meta[mb]) | (u64::from(h_meta[mb + 1]) << 32);
        let lineage = u64::from(h_meta[mb + 2]) | (u64::from(h_meta[mb + 7]) << 32);
        let age_ticks = u64::from(h_meta[mb + 3]);
        let cooldown_until = u64::from(h_meta[mb + 4]);
        let generation = h_meta[mb + 6];
        let w_words = total_params.div_ceil(2);

        let mut bonds = [V5MetalBond::EMPTY; MAX_BONDS];
        for k in 0..MAX_BONDS {
            let lo = h_bids[i * BOND_ID_U32_STRIDE + k * 2];
            let hi = h_bids[i * BOND_ID_U32_STRIDE + k * 2 + 1];
            bonds[k] = V5MetalBond {
                partner_slot: h_meta[mb + 8 + k],
                partner_id: u64::from(lo) | (u64::from(hi) << 32),
                rest_angle: h_org[ob + 36 + k],
            };
        }

        let mut weights_f16 = Vec::with_capacity(total_params);
        for k in 0..w_words {
            let packed = h_w[gslot_offset_words + k];
            weights_f16.push((packed & 0xffff) as u16);
            if weights_f16.len() < total_params {
                weights_f16.push((packed >> 16) as u16);
            }
        }

        V5MetalOrganism {
            id,
            lineage,
            generation,
            age_ticks,
            cooldown_until,
            position: [f64::from(h_org[ob]), f64::from(h_org[ob + 1])],
            velocity: [f64::from(h_org[ob + 2]), f64::from(h_org[ob + 3])],
            heading: f64::from(h_org[ob + 4]),
            energy: f64::from(h_org[ob + 5]),
            prev_energy: f64::from(h_org[ob + 6]),
            structural_energy: f64::from(h_org[ob + 7]),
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
            base_bud_angle: h_org[ob + 24],
            base_valence: h_org[ob + 25],
            base_bond_bias: h_org[ob + 26],
            base_role_bias: [h_org[ob + 27], h_org[ob + 35]],
            muscle_stretch: h_org[ob + 28],
            muscle_bend: h_org[ob + 29],
            role: [h_org[ob + 30], h_org[ob + 31], h_org[ob + 32]],
            bond_desire: h_org[ob + 33],
            bond_detach: h_org[ob + 34],
            bonds,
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
    pub fn inspect_organism_weights(&self, id: u64) -> Result<Option<V5MetalOrganism>, CoreError> {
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
                        buffer: "v5 metal weight slot",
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
        let mut h_bids = vec![0_u32; n * BOND_ID_U32_STRIDE];
        self.owner
            .read(self.org_cur, Purpose::Readback)?
            .read(&mut h_org)?;
        self.owner
            .read(self.bond_ids_cur, Purpose::Readback)?
            .read(&mut h_bids)?;
        let w_words = self.shape.total_params.div_ceil(2);
        let prefix_words = gslot
            .checked_add(1)
            .and_then(|slots| slots.checked_mul(w_words))
            .ok_or_else(|| CoreError::LayoutMismatch {
                buffer: "v5 metal weights prefix",
                detail: format!("overflowing word count for gslot {gslot}"),
            })?;
        let mut h_w = vec![0_u32; prefix_words];
        self.owner
            .read(self.weights_slab, Purpose::Readback)?
            .read(&mut h_w)?;
        Ok(Some(Self::decode_full_organism(
            &h_org,
            &h_meta,
            &h_bids,
            &h_w,
            i,
            gslot * w_words,
            self.shape.total_params,
        )))
    }

    /// Download full snapshot (field + all organisms + bonds + F16 weights + next_id) for Checkpoint v7.
    ///
    /// # Errors
    /// Returns [`CoreError`] on Metal readback failure or out-of-range weight slot.
    pub fn download_full_snapshot(
        &self,
    ) -> Result<(u64, u64, Vec<f32>, Vec<V5MetalOrganism>), CoreError> {
        let mut q = [0_u32; QUEUE_WORDS];
        self.owner
            .read(self.queues, Purpose::Readback)?
            .read(&mut q)?;
        let next_id = u64::from(q[Q_NEXT_ID_LO]) | (u64::from(q[Q_NEXT_ID_HI]) << 32);

        let mut field = vec![0.0_f32; PLANES * self.cells];
        self.owner
            .read(self.field_cur, Purpose::Readback)?
            .read(&mut field)?;
        let n = self.population;
        if n == 0 {
            return Ok((self.tick, next_id, field, Vec::new()));
        }

        let w_words = self.shape.total_params.div_ceil(2);
        let mut h_org = vec![0.0_f32; n * ORG_F32_STRIDE];
        let mut h_meta = vec![0_u32; n * META_U32_STRIDE];
        let mut h_bids = vec![0_u32; n * BOND_ID_U32_STRIDE];
        let mut h_w = vec![0_u32; self.max_pop * w_words];
        self.owner
            .read(self.org_cur, Purpose::Readback)?
            .read(&mut h_org)?;
        self.owner
            .read(self.meta_cur, Purpose::Readback)?
            .read(&mut h_meta)?;
        self.owner
            .read(self.bond_ids_cur, Purpose::Readback)?
            .read(&mut h_bids)?;
        self.owner
            .read(self.weights_slab, Purpose::Readback)?
            .read(&mut h_w)?;

        let mut orgs = Vec::with_capacity(n);
        for i in 0..n {
            let mb = i * META_U32_STRIDE;
            let gslot = h_meta[mb + 5] as usize;
            if gslot >= self.max_pop {
                return Err(CoreError::LayoutMismatch {
                    buffer: "v5 metal weight slot",
                    detail: format!("gslot {gslot} out of range for max_pop {}", self.max_pop),
                });
            }
            orgs.push(Self::decode_full_organism(
                &h_org,
                &h_meta,
                &h_bids,
                &h_w,
                i,
                gslot * w_words,
                self.shape.total_params,
            ));
        }
        Ok((self.tick, next_id, field, orgs))
    }
}

fn build_diff_plan(
    owner: &DeviceOwner,
    grid: FieldGrid,
    spec_u_vals: [u32; 3],
    diffusion: f64,
    decay: f64,
    dt: f64,
) -> Result<DiffPlan, CoreError> {
    let subs = if diffusion > 0.0 || decay > 0.0 {
        diffusion_substeps(grid, diffusion.max(0.0), dt)
    } else {
        0
    };
    let dt_sub = if subs > 0 { dt / f64::from(subs) } else { dt };
    let rx = (diffusion * dt_sub / (grid.cell_width() * grid.cell_width())) as f32;
    let ry = (diffusion * dt_sub / (grid.cell_height() * grid.cell_height())) as f32;
    let keep_last = if decay > 0.0 {
        (-decay * dt).exp() as f32
    } else {
        1.0_f32
    };
    Ok(DiffPlan {
        substeps: subs,
        spec_u: owner.upload(&spec_u_vals)?,
        spec_f_mid: owner.upload(&[rx, ry, 1.0_f32])?,
        spec_f_last: owner.upload(&[rx, ry, keep_last])?,
    })
}
