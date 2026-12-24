//! Reference CPU scalar oracle for `field-ecology-v5` neural biomorphogenesis
//! & ecological field physics (`INV-01`..`INV-07`, `INV-09`..`INV-15`).
//!
//! Canonical oracle matching the Apple Silicon Metal backend (`flife-backend-metal/src/v5.rs`)
//! 1-to-1 across five deterministic phases:
//! 1. **Phase 1 — Spatial Hash & Cell Occupancy:** Bins live organisms into uniform
//!    cells of width `>= max(D, R_bite, R_contact_bond)` in deterministic order.
//! 2. **Phase 2 — Pass 1 (Pure Read of Tick `n`):**
//!    - Unbonded pairs: hard-core Ruelle steric repulsion ONLY (zero isotropic cobblestone
//!      glue!), contact predation victim demand, and deterministic closest-kin mutual
//!      contact-bond proposal.
//!    - Bonded pairs (`0..=4` symmetric topological bonds): mechanical/neural snap check,
//!      Hooke stretch + active muscle rest-length + Kelvin-Voigt damping, exact Lagrangian
//!      angular bending stiffness + active muscle wave (exact Newton's 3rd law AND exact
//!      angular momentum conservation!), bond-routed ATP donor demand, and bond-routed
//!      bioelectric `h_bond` accumulation.
//!    - Donor-capped `gap_scale[i]`, victim-capped `prey_scale[i]`, and 3-way Pareto
//!      grazer uptake demand (`INV-04`).
//! 3. **Phase 3 — Pass 2 (Vision, Brain, Settlement, RFT Motion, Mitosis, Corpse Recycling):**
//!    - Two-pass `INV-04` uptake, two-pass `INV-03` bond-routed ATP (`Transfer::Trophallaxis`),
//!      two-pass `INV-03` contact predation (`Transfer::LyticRelease`).
//!    - 3-level (`L0/L1/L2`) SO(2)/SO(4)-invariant body-frame chemical & food vision ->
//!      `36 -> H -> 16` + `E_reg[4x4]` F16 recurrent cellular brain.
//!    - Honest basal + senescence + armor/hunter maintenance (zero 8.3x moss subsidy),
//!      obligate metabolic scent shedding, ATP-paid active thrust/muscle work, Resistive
//!      Force Theory anisotropic drag (`drag_perp = ratio * drag_par`), optional gravity
//!      & barrier reflection, ATP-paid neural chemical beacons, high-fidelity somatic vs.
//!      germline mitosis with conserved structural biomass `E_struct`, and rich corpse
//!      recycling on death.
//! 4. **Phase 4 — Pass 3 (Zero-Race Symmetric Bond Remap & Handshake Commit):**
//!    - Remaps surviving bonds through `old_to_new`, clears dead/snapped bonds (`INV-07`),
//!      wires parent<->child birth bonds, and commits mutual contact-bond handshakes.
//! 5. **Phase 5 — Conserved Field Transport, Scarce Pulsing Resources, Pyramid Rebuild &
//!    Exact `INV-03` Ledger Closure.**

use std::collections::{BTreeSet, VecDeque};
use std::f64::consts::{PI, TAU};

use flife_core::canonical::{Sha256Digest, Sha256Stream};
use flife_core::clock::{Tick, TickSpan, TimeStep};
use flife_core::ids::{IdSequence, LineageId, OrganismId};
use flife_core::ledger::{
    CompensatedSum, EnergyBudget, EnergyLedger, Flow, Holdings, ResidualBudget, Transfer,
};
use flife_core::model::{
    FIELD_ECOLOGY_V5_CHEMISTRY_ONLY, FIELD_ECOLOGY_V5_FIXED_CONTROLLER,
    FIELD_ECOLOGY_V5_FRESH_OFFSPRING, V5_MAX_BONDS,
};
use flife_core::numerics::expm1_neg;
use flife_core::rng::{Address, Lane, LaneKind, SemanticRng, Stream, half_open_unit};
use flife_core::v5::{V5Config, WORLD_V5_CHUNK_VERSION};
use flife_core::{CoreError, ValidatedConfig};
use flife_field::footprint::BufferLimits;
use flife_field::v5::{V5_CHEM_COUNT, V5_PLANES, V5FieldState};
use flife_genome::v5_mutation::{V5Genome, founder_v5_genome, mutate_v5_genome};
use flife_neural::v5_abi::{
    V5_INPUT_LEN, V5_RAW_OUT_LEN, V5_REC_LEN, V5BrainShape, eval_v5_brain,
    express_epigenetic_chem_v5, role_softmax_3,
};

/// Sentinel slot value indicating an empty bond slot.
pub const V5_NO_BOND: u32 = u32::MAX;

/// Maximum bond slots per cell (`4`).
pub const V5_BONDS_LEN: usize = V5_MAX_BONDS as usize;

/// Maximum organisms indexed per spatial hash bin (matches Metal GPU cap).
pub const V5_MAX_BIN_CELLS: usize = 48;

/// Sentinel empty bond slot (`u32::MAX`).
pub const NO_BOND_SLOT: u32 = u32::MAX;

/// Checkpoint payload magic bytes (`FLV5CK07`).
const V5_CKPT_MAGIC: &[u8; 8] = b"FLV5CK07";

/// Self-contained Checkpoint v7 file envelope magic (`FLV5FILE`, embeds canonical TOML + `FLV5CK07`).
pub const V5_FILE_MAGIC: [u8; 8] = *b"FLV5FILE";

/// Scientific control variant for `field-ecology-v5*` runs (`H2` & causal ablations).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum V5ModelVariant {
    /// Full neural biomorphogenesis & ecological field physics.
    Full,
    /// All-zero raw controller outputs (mechanics/chemistry-only control).
    ChemistryOnly,
    /// Founder-drawn newborn genomes (heredity control).
    FreshOffspring,
    /// Fixed neural weights across births while morphological/chemical traits mutate.
    FixedController,
}

impl V5ModelVariant {
    /// Determine variant from `config.model`.
    #[must_use]
    pub fn from_model_name(model: &str) -> Self {
        match model {
            FIELD_ECOLOGY_V5_CHEMISTRY_ONLY => Self::ChemistryOnly,
            FIELD_ECOLOGY_V5_FRESH_OFFSPRING => Self::FreshOffspring,
            FIELD_ECOLOGY_V5_FIXED_CONTROLLER => Self::FixedController,
            _ => Self::Full,
        }
    }

    /// Integer tag matching the Metal shader uniform `CU_VARIANT`.
    #[must_use]
    pub const fn as_u32(self) -> u32 {
        match self {
            Self::Full => 0,
            Self::ChemistryOnly => 1,
            Self::FreshOffspring => 2,
            Self::FixedController => 3,
        }
    }
}

/// One persistent symmetric cytoskeletal bond socket on a `field-ecology-v5` cell.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct V5Bond {
    /// Current dense index of bonded partner (`V5_NO_BOND` if empty).
    pub partner_slot: u32,
    /// Immutable `OrganismId` of bonded partner (`0` if empty; guarantees `INV-07`).
    pub partner_id: u64,
    /// Preferred attachment angle in this cell's body frame (`(-pi, pi]`).
    pub rest_angle: f32,
}

impl V5Bond {
    /// Empty bond slot.
    pub const EMPTY: Self = Self {
        partner_slot: V5_NO_BOND,
        partner_id: 0,
        rest_angle: 0.0,
    };

    /// Whether this bond slot is currently occupied.
    #[must_use]
    pub const fn is_active(self) -> bool {
        self.partner_slot != V5_NO_BOND && self.partner_id != 0
    }
}

/// Complete live state of one `field-ecology-v5` cell.
#[derive(Debug, Clone, PartialEq)]
pub struct V5Organism {
    /// Unique stable identity (`INV-07`, never reused).
    pub id: OrganismId,
    /// Root founder lineage ID.
    pub lineage: LineageId,
    /// Exact mitotic generation count (`0` for founders, `parent + 1` for daughters).
    pub generation: u32,
    /// Position `[x, y]` in `[0, W) x [0, H)`.
    pub position: [f64; 2],
    /// Velocity `[vx, vy]` in world units per second.
    pub velocity: [f64; 2],
    /// Body heading angle in `[0, 2*pi)`.
    pub heading: f64,
    /// Free internal ATP energy `E > 0` (`INV-01`).
    pub energy: f64,
    /// Previous tick's free energy (for `dE/dt` sensor).
    pub prev_energy: f64,
    /// Explicit conserved structural biomass `E_struct >= 0` (`INV-03`).
    pub structural_energy: f64,
    /// Age in integer ticks.
    pub age_ticks: u64,
    /// Earliest tick allowed to attempt mitosis.
    pub cooldown_until: Tick,
    /// Recurrent bioelectric/epigenetic internal state `h in [-1, 1]^4`.
    pub recurrent: [f32; V5_REC_LEN],
    /// Epigenetically expressed unit 4D chemistry `c_eff(h)` on `S^3`.
    pub expressed_chem: [f32; V5_CHEM_COUNT],
    /// Held active longitudinal muscle stretch command `[-1, 1]`.
    pub muscle_stretch: f32,
    /// Held active angular bending muscle command `[-1, 1]`.
    pub muscle_bend: f32,
    /// Held 3-way Pareto role allocation `[w_graze, w_hunt, w_armor]` summing to `1.0`.
    pub role: [f32; 3],
    /// Held bond desire in `[0, 1]`.
    pub bond_desire: f32,
    /// Held bond detachment trigger in `[0, 1]`.
    pub bond_detach: f32,
    /// Fixed-size persistent symmetric cytoskeletal bond table (`0..=4` active bonds).
    pub bonds: [V5Bond; V5_BONDS_LEN],
    /// Heritable genome.
    pub genome: V5Genome,
}

impl V5Organism {
    /// Number of currently active bonds on this cell.
    #[must_use]
    pub fn bond_count(&self) -> usize {
        self.bonds.iter().filter(|b| b.is_active()).count()
    }

    /// Whether this cell is currently bonded to `partner_slot` with `partner_id`.
    #[must_use]
    pub fn is_bonded_to(&self, partner_slot: u32, partner_id: u64) -> bool {
        self.bonds
            .iter()
            .any(|b| b.partner_slot == partner_slot && b.partner_id == partner_id)
    }

    /// Maximum allowed bond count for this cell given genome & global cap.
    #[must_use]
    pub fn valence_cap(&self, global_max: u32) -> usize {
        (self.genome.base_valence.round() as u32).clamp(1, global_max.clamp(1, V5_MAX_BONDS))
            as usize
    }
}

/// Per-tick telemetry & conservation summary for `field-ecology-v5`.
#[derive(Debug, Clone, Copy, Default)]
pub struct V5TickMetrics {
    /// Committed tick after step.
    pub tick: u64,
    /// Live cell count.
    pub live: usize,
    /// Committed births during this tick.
    pub births: u64,
    /// Somatic birth-bonded divisions during this tick.
    pub somatic_births: u64,
    /// Committed deaths during this tick.
    pub deaths: u64,
    /// Births paused/refused by capacity cap (`INV-12`).
    pub refused_births: u64,
    /// Total conserved field energy (`INV-01`).
    pub field_energy: f64,
    /// Total conserved organism energy (`sum(E + E_struct)`, `INV-01`).
    pub organism_energy: f64,
    /// Normalized `INV-03` energy conservation residual.
    pub normalized_residual: f64,
    /// Total ATP conducted through vascular bonds this tick.
    pub vascular_flow: f64,
    /// Total energy transferred by contact predation this tick.
    pub predation_flow: f64,
    /// Total ATP spent on active chemical beacons this tick.
    pub signaling_flow: f64,
    /// Mean active bonds per live cell.
    pub mean_bonds: f64,
    /// Fraction of live cells with at least 1 active bond.
    pub bonded_fraction: f64,
    /// Mean cell speed (`world_units / s`).
    pub mean_speed: f64,
    /// Mean role shares `[grazer, hunter, armor]`.
    pub mean_roles: [f64; 3],
    /// Mean epigenetic divergence `||c_eff - c_base||_2`.
    pub mean_epigenetic_divergence: f64,
    /// Mean generation across live cells.
    pub mean_generation: f64,
    /// Maximum generation across live cells.
    pub max_generation: u32,
    /// Distinct surviving founder lineages.
    pub distinct_lineages: usize,
}

/// Connected-component morphology, cohesive swimming & organ-differentiation survey.
#[derive(Debug, Clone, Copy, Default)]
pub struct V5MorphologyStats {
    /// Total live cells surveyed.
    pub live: usize,
    /// Number of connected components (bonded bodies + singletons).
    pub components: usize,
    /// Number of multicellular bodies (`size >= 2`).
    pub multicellular_bodies: usize,
    /// Number of large organisms (`size >= 10`).
    pub large_bodies: usize,
    /// Fraction of live cells inside multicellular bodies (`size >= 2`).
    pub multicellular_cell_fraction: f64,
    /// Mean cell count of multicellular bodies (`size >= 2`).
    pub mean_body_size: f64,
    /// 90th-percentile multicellular body size (`size >= 2`).
    pub p90_body_size: usize,
    /// Largest single connected bonded organism (cell count).
    pub max_body_size: usize,
    /// Fraction of bonded cells with degree 1 or 2 (filaments, spines, hollow rings).
    pub chain_cell_fraction: f64,
    /// Fraction of bonded cells with degree 3 or 4 (branched skeletons, ribs, cores).
    pub branch_cell_fraction: f64,
    /// True center-of-mass translation speed across multicellular bodies (`size >= 4`, `world_units/s`).
    /// Distinguishes genuine whole-animal swimming from internal cellular trembling!
    pub cohesive_com_speed: f64,
    /// Mean within-body role specialization std dev across bodies of `size >= 5`
    /// (measures real clonal division of labor across grazer/hunter/armor!).
    pub organ_differentiation: f64,
}

/// Per-organism Pass-1 intermediate scratch (immutable read of tick `n`).
#[derive(Debug, Clone, Copy, Default)]
struct Pass1Scratch {
    f_mech: [f64; 2],
    torque: f64,
    steric_contacts: f64,
    h_bond_sum: [f64; V5_REC_LEN],
    e_bond_sum: f64,
    bond_cnt: u32,
    gap_scale: f64,
    prey_scale: f64,
    snap_mask: u8,
    proposed_partner: u32,
    uptake_cells: [usize; 4],
    uptake_weights: [f64; 4],
    uptake_req: f64,
}

/// Authoritative reference CPU simulation world for `field-ecology-v5`.
pub struct V5World {
    validated: ValidatedConfig,
    v5: V5Config,
    variant: V5ModelVariant,
    shape: V5BrainShape,
    tick: Tick,
    timestep: TimeStep,
    next_org_id: IdSequence<OrganismId>,
    field: V5FieldState,
    next_field: V5FieldState,
    organisms: Vec<V5Organism>,
    ledger: EnergyLedger,
    // Spatial hash scratch
    bin_nx: usize,
    bin_ny: usize,
    bin_w: f64,
    bin_h: f64,
    bin_counts: Vec<u32>,
    bin_entries: Vec<u32>,
    cell_occupancy: Vec<u32>,
    cell_demand: Vec<f64>,
    cell_grant_scale: Vec<f64>,
    pass1: Vec<Pass1Scratch>,
}

impl V5World {
    /// Construct and seed a new `field-ecology-v5` world from a validated config.
    ///
    /// # Errors
    /// Returns [`CoreError`] on invalid V5 config or buffer limit violation.
    pub fn new(validated: ValidatedConfig) -> Result<Self, CoreError> {
        let cfg = validated.config();
        let v5 = cfg.v5.clone().ok_or_else(|| CoreError::StateConflict {
            operation: "V5World::new",
            detail: "configuration does not contain [v5]".into(),
        })?;
        let variant = V5ModelVariant::from_model_name(&cfg.model);
        let hidden = cfg.controller.hidden_widths.first().copied().unwrap_or(16);
        let shape = V5BrainShape::new(hidden)?;
        let field = V5FieldState::from_validated(&validated, BufferLimits::host())?;
        let next_field = field.clone();
        let timestep = validated.report().timestep;

        let d0 = 2.0 * v5.mechanics.cell_radius;
        let interact_r = d0
            .max(d0 * v5.ecology.bite_range_diameters)
            .max(d0 * v5.bonds.contact_bond_range_diameters);
        let ww = cfg.world.width;
        let wh = cfg.world.height;
        let bin_nx = ((ww / interact_r).floor() as usize).max(4);
        let bin_ny = ((wh / interact_r).floor() as usize).max(4);
        let bin_w = ww / (bin_nx as f64);
        let bin_h = wh / (bin_ny as f64);

        // Seed founder organisms on open non-barrier positions.
        let mut next_org_id = IdSequence::<OrganismId>::starting_at(1);
        let rng = SemanticRng::new(cfg.seed);
        let pos_lane = Lane::new(0, LaneKind::Affinity, 0)?;
        let count = cfg.population.initial_count as usize;
        let mut organisms = Vec::with_capacity(count);
        let e_struct = v5.ecology.structural_biomass_energy;
        let init_e = cfg.population.initial_energy;

        for k in 0..count {
            let id = next_org_id.issue()?;
            let lineage = LineageId::new(id.get());
            let mut pos = [0.0_f64; 2];
            let mut heading = 0.0_f64;
            for attempt in 0..64_u64 {
                let blk = rng.block(Address {
                    stream: Stream::Founders,
                    entity: (k as u64) + 1,
                    ordinal: attempt,
                    lane: pos_lane,
                    draw: 0,
                });
                let x = half_open_unit(blk[0]) * ww;
                let y = if field.clamp_y() {
                    let margin = 2.0 * field.grid().cell_height();
                    margin + half_open_unit(blk[1]) * (wh - 2.0 * margin).max(1.0)
                } else {
                    half_open_unit(blk[1]) * wh
                };
                if !field.is_barrier_pos([x, y]) {
                    pos = [x, y];
                    heading = half_open_unit(blk[2]) * TAU;
                    break;
                }
            }
            let genome = founder_v5_genome(cfg.seed, id, shape, &v5)?;
            let role = role_softmax_3(genome.base_role_bias[0], genome.base_role_bias[1]);
            let bond_desire = sigmoid(f64::from(genome.base_bond_bias)) as f32;
            let expressed_chem = genome.base_chem;
            organisms.push(V5Organism {
                id,
                lineage,
                generation: 0,
                position: pos,
                velocity: [0.0, 0.0],
                heading,
                energy: init_e,
                prev_energy: init_e,
                structural_energy: e_struct,
                age_ticks: 0,
                cooldown_until: Tick::new(0),
                recurrent: [0.0; V5_REC_LEN],
                expressed_chem,
                muscle_stretch: 0.0,
                muscle_bend: 0.0,
                role,
                bond_desire,
                bond_detach: 0.0,
                bonds: [V5Bond::EMPTY; V5_BONDS_LEN],
                genome,
            });
        }

        let open_e = field.total_energy();
        let mut org_e = CompensatedSum::default();
        for o in &organisms {
            org_e.add(o.energy + o.structural_energy);
        }
        let ledger = EnergyLedger::new(
            Holdings::new(open_e, org_e.value())?,
            default_residual_budget()?,
        );
        let n_cells = field.cell_count();

        Ok(Self {
            validated,
            v5,
            variant,
            shape,
            tick: Tick::new(0),
            timestep,
            next_org_id,
            field,
            next_field,
            organisms,
            ledger,
            bin_nx,
            bin_ny,
            bin_w,
            bin_h,
            bin_counts: vec![0_u32; bin_nx * bin_ny],
            bin_entries: vec![0_u32; bin_nx * bin_ny * V5_MAX_BIN_CELLS],
            cell_occupancy: vec![0_u32; n_cells],
            cell_demand: vec![0.0_f64; n_cells],
            cell_grant_scale: vec![1.0_f64; n_cells],
            pass1: Vec::new(),
        })
    }

    /// Validated configuration.
    #[must_use]
    pub const fn validated(&self) -> &ValidatedConfig {
        &self.validated
    }

    /// `[v5]` configuration.
    #[must_use]
    pub const fn v5_config(&self) -> &V5Config {
        &self.v5
    }

    /// Active scientific control variant.
    #[must_use]
    pub const fn variant(&self) -> V5ModelVariant {
        self.variant
    }

    /// Cellular brain shape.
    #[must_use]
    pub const fn shape(&self) -> V5BrainShape {
        self.shape
    }

    /// Current committed tick.
    #[must_use]
    pub const fn tick(&self) -> Tick {
        self.tick
    }

    /// Next raw organism ID to be issued.
    #[must_use]
    pub const fn next_org_id_raw(&self) -> u64 {
        match self.next_org_id.next_raw() {
            Some(v) => v,
            None => u64::MAX,
        }
    }

    /// Authoritative current field state.
    #[must_use]
    pub const fn field(&self) -> &V5FieldState {
        &self.field
    }

    /// Mutable current field state (for tests / Metal GPU readback sync).
    pub fn field_mut(&mut self) -> &mut V5FieldState {
        &mut self.field
    }

    /// Committed live organisms.
    #[must_use]
    pub fn organisms(&self) -> &[V5Organism] {
        &self.organisms
    }

    /// Mutable live organisms (for physics unit tests).
    pub fn organisms_mut(&mut self) -> &mut Vec<V5Organism> {
        &mut self.organisms
    }

    /// Replace committed state cleanly (used by checkpoint restore & GPU readback).
    ///
    /// # Errors
    /// Returns [`CoreError`] if ledger reopening fails.
    pub fn replace_state(
        &mut self,
        tick: Tick,
        next_org_id_raw: u64,
        organisms: Vec<V5Organism>,
    ) -> Result<(), CoreError> {
        self.tick = tick;
        self.next_org_id = IdSequence::starting_at(next_org_id_raw.max(1));
        self.organisms = organisms;
        self.field.rebuild_pyramid();
        let fe = self.field.total_energy();
        let mut oe = CompensatedSum::default();
        for o in &self.organisms {
            oe.add(o.energy + o.structural_energy);
        }
        self.ledger = EnergyLedger::new(Holdings::new(fe, oe.value())?, default_residual_budget()?);
        Ok(())
    }

    /// Canonical SHA-256 digest of committed tick, field, organisms, and bond topology.
    #[must_use]
    pub fn state_digest(&self) -> Sha256Digest {
        let mut h = Sha256Stream::new();
        h.update(b"frankenlife.v5.digest.v1");
        h.update(&self.tick.get().to_le_bytes());
        h.update(&(self.organisms.len() as u64).to_le_bytes());
        for &v in self.field.raw_planes() {
            let bits = if v == 0.0 { 0_u32 } else { v.to_bits() };
            h.update(&bits.to_le_bytes());
        }
        for o in &self.organisms {
            h.update(&o.id.get().to_le_bytes());
            h.update(&o.lineage.get().to_le_bytes());
            h.update(&o.generation.to_le_bytes());
            h.update(&o.position[0].to_bits().to_le_bytes());
            h.update(&o.position[1].to_bits().to_le_bytes());
            h.update(&o.velocity[0].to_bits().to_le_bytes());
            h.update(&o.velocity[1].to_bits().to_le_bytes());
            h.update(&o.heading.to_bits().to_le_bytes());
            h.update(&o.energy.to_bits().to_le_bytes());
            h.update(&o.structural_energy.to_bits().to_le_bytes());
            for b in &o.bonds {
                h.update(&b.partner_slot.to_le_bytes());
                h.update(&b.partner_id.to_le_bytes());
            }
        }
        h.finish()
    }

    /// Advance the world by one exact `field-ecology-v5` tick (`INV-01`..`INV-15`).
    ///
    /// # Errors
    /// Returns [`CoreError`] on numerical or conservation invariant failure.
    #[expect(
        clippy::too_many_lines,
        reason = "single sequential reference oracle keeps all five phases crystal-clear and auditable"
    )]
    pub fn step(&mut self) -> Result<V5TickMetrics, CoreError> {
        let cfg = self.validated.config().clone();
        let v5 = self.v5.clone();
        let mech = &v5.mechanics;
        let bonds_cfg = &v5.bonds;
        let vasc = &v5.vascular;
        let eco = &v5.ecology;
        let vis = &v5.vision;
        let res = &v5.resources;

        let dt_s = self.timestep.seconds(TickSpan::new(1));
        let ww = cfg.world.width;
        let wh = cfg.world.height;
        let clamp_y = self.field.clamp_y();
        let gx = self.field.grid().cells_x() as usize;
        let gy = self.field.grid().cells_y() as usize;
        let n_cells = gx * gy;
        let cw = self.field.grid().cell_width();
        let ch = self.field.grid().cell_height();
        let d0 = 2.0 * mech.cell_radius;
        let inv_d0 = 1.0 / d0.max(1e-6);
        let l0 = d0 * bonds_cfg.rest_length_diameters;
        let l_break = d0 * bonds_cfg.break_length_diameters;
        let r_cbond = d0 * bonds_cfg.contact_bond_range_diameters;
        let r_bite = d0 * eco.bite_range_diameters;
        let global_max_val = bonds_cfg.max_valence.clamp(1, V5_MAX_BONDS);

        let n_live = self.organisms.len();
        let open_field_e = self.field.total_energy();
        let mut open_org_e = CompensatedSum::default();
        for o in &self.organisms {
            open_org_e.add(o.energy + o.structural_energy);
        }
        let mut tick_ledger = self
            .ledger
            .open(self.tick, Holdings::new(open_field_e, open_org_e.value())?)?;

        // ------------------------------------------------------------------
        // Phase 1: Spatial Hash & Cell Occupancy
        // ------------------------------------------------------------------
        self.bin_counts.fill(0);
        self.cell_occupancy.fill(0);
        self.cell_demand.fill(0.0);

        for (i, o) in self.organisms.iter().enumerate() {
            let bx = ((o.position[0] / self.bin_w).floor() as isize)
                .rem_euclid(self.bin_nx as isize) as usize;
            let by = if clamp_y {
                ((o.position[1] / self.bin_h).floor() as isize).clamp(0, (self.bin_ny - 1) as isize)
                    as usize
            } else {
                ((o.position[1] / self.bin_h).floor() as isize).rem_euclid(self.bin_ny as isize)
                    as usize
            };
            let bidx = by * self.bin_nx + bx;
            let slot = self.bin_counts[bidx] as usize;
            if slot < V5_MAX_BIN_CELLS {
                self.bin_entries[bidx * V5_MAX_BIN_CELLS + slot] = i as u32;
                self.bin_counts[bidx] = (slot + 1) as u32;
            }
            let cx = ((o.position[0] / cw).floor() as isize).rem_euclid(gx as isize) as usize;
            let cy = if clamp_y {
                ((o.position[1] / ch).floor() as isize).clamp(0, (gy - 1) as isize) as usize
            } else {
                ((o.position[1] / ch).floor() as isize).rem_euclid(gy as isize) as usize
            };
            self.cell_occupancy[cy * gx + cx] = self.cell_occupancy[cy * gx + cx].saturating_add(1);
        }

        // ------------------------------------------------------------------
        // Phase 2: Pass 1 — Steric, Predation Demand, Bond Mechanics & Proposals
        // ------------------------------------------------------------------
        self.pass1.clear();
        self.pass1.resize(n_live, Pass1Scratch::default());

        let u_cap = cfg.chemistry.uptake_capacity_per_second;
        let u_half = cfg.chemistry.uptake_half_saturation_density;
        let e_plane = self.field.plane(0);

        for i in 0..n_live {
            let oi = &self.organisms[i];
            let xi = oi.position[0];
            let yi = oi.position[1];
            let vxi = oi.velocity[0];
            let vyi = oi.velocity[1];
            let ei = oi.energy;
            let active_bonds_i = oi.bond_count();
            let cap_i = oi.valence_cap(global_max_val);
            let want_contact_bond = bonds_cfg.enabled
                && active_bonds_i < cap_i
                && oi.bond_desire > 0.5
                && oi.bond_detach <= 0.5;

            let mut fx = 0.0_f64;
            let mut fy = 0.0_f64;
            let mut torque = 0.0_f64;
            let mut steric_contacts = 0.0_f64;
            let mut pred_dem = 0.0_f64;
            let mut gap_dem = 0.0_f64;
            let mut h_bond_sum = [0.0_f64; V5_REC_LEN];
            let mut e_bond_sum = 0.0_f64;
            let mut bond_cnt = 0_u32;
            let mut snap_mask = 0_u8;

            let mut best_prop_j = V5_NO_BOND;
            let mut best_prop_d2 = r_cbond * r_cbond;
            let mut best_prop_id = u64::MAX;

            // 2A) Neighbor scan (3x3 spatial bins): steric repulsion ONLY (no unbonded glue!),
            //     contact predation demand, and closest mutual contact-bond proposal.
            let bx0 = ((xi / self.bin_w).floor() as isize).rem_euclid(self.bin_nx as isize);
            let by0 = if clamp_y {
                ((yi / self.bin_h).floor() as isize).clamp(0, (self.bin_ny - 1) as isize)
            } else {
                ((yi / self.bin_h).floor() as isize).rem_euclid(self.bin_ny as isize)
            };
            let arm_i = f64::from(oi.role[2]);
            let shield_i =
                (1.0 - eco.armor_damage_reduction * arm_i * arm_i.sqrt()).clamp(0.0, 1.0);

            for dy_b in -1_isize..=1 {
                let by_i = by0 + dy_b;
                if clamp_y && (by_i < 0 || by_i >= self.bin_ny as isize) {
                    continue;
                }
                let by = by_i.rem_euclid(self.bin_ny as isize) as usize;
                for dx_b in -1_isize..=1 {
                    let bx = (bx0 + dx_b).rem_euclid(self.bin_nx as isize) as usize;
                    let bidx = by * self.bin_nx + bx;
                    let cnt = self.bin_counts[bidx] as usize;
                    let base = bidx * V5_MAX_BIN_CELLS;
                    for s in 0..cnt {
                        let j = self.bin_entries[base + s] as usize;
                        if j == i {
                            continue;
                        }
                        let oj = &self.organisms[j];
                        let dx = wrap_delta(oj.position[0] - xi, ww);
                        let dy = if clamp_y {
                            oj.position[1] - yi
                        } else {
                            wrap_delta(oj.position[1] - yi, wh)
                        };
                        let d2 = dx * dx + dy * dy;
                        let max_r = d0.max(r_bite).max(r_cbond);
                        if d2 >= max_r * max_r {
                            continue;
                        }
                        let d = d2.sqrt();
                        let (ux, uy) = if d > 1e-8 {
                            (dx / d, dy / d)
                        } else {
                            #[expect(
                                clippy::approx_constant,
                                reason = "matches Metal MSL fallback literal for Gate G4 parity"
                            )]
                            let ang = ((i as f64) * 1.618_033_988_75).rem_euclid(TAU);
                            (ang.cos(), ang.sin())
                        };

                        // 1) Hard-core steric incompressibility (exact Newton's 3rd law)
                        if d < d0 && mech.hard_core_stiffness > 0.0 {
                            let ov = (1.0 - d * inv_d0).max(0.0);
                            let f_rep = -mech.hard_core_stiffness * ov * ov.sqrt();
                            fx += f_rep * ux;
                            fy += f_rep * uy;
                            steric_contacts += ov;
                        }

                        // Skip predation & contact-bond proposal if already bonded
                        let already_bonded = oi.is_bonded_to(j as u32, oj.id.get());
                        if already_bonded {
                            continue;
                        }

                        let q_mhc = dot4_f32(&oi.genome.base_chem, &oj.genome.base_chem);

                        // 2) Contact predation victim demand (anchored multicellular mechanical leverage!)
                        if eco.predation_enabled && d < r_bite {
                            let mismatch = (0.5 * (1.0 - q_mhc)).clamp(0.0, 1.0);
                            let hj_raw = f64::from(oj.role[1]);
                            let hunt_j = hj_raw * hj_raw.sqrt();
                            if mismatch > eco.kin_mismatch_threshold && hj_raw > 0.01 {
                                let brace_j = 0.30 + 0.35 * (oj.bond_count().min(2) as f64);
                                let w_bite = (1.0 - d / r_bite).max(0.0);
                                pred_dem += eco.bite_rate_per_second
                                    * hunt_j
                                    * brace_j
                                    * shield_i
                                    * w_bite
                                    * dt_s;
                            }
                        }

                        // 3) Closest eligible kin mutual contact-bond proposal
                        if want_contact_bond
                            && d < r_cbond
                            && q_mhc >= bonds_cfg.kin_bond_threshold
                            && oj.bond_desire > 0.5
                            && oj.bond_detach <= 0.5
                            && oj.bond_count() < oj.valence_cap(global_max_val)
                        {
                            let j_id = oj.id.get();
                            if d2 < best_prop_d2 - 1e-12
                                || ((d2 - best_prop_d2).abs() <= 1e-12 && j_id < best_prop_id)
                            {
                                best_prop_d2 = d2;
                                best_prop_j = j as u32;
                                best_prop_id = j_id;
                            }
                        }
                    }
                }
            }

            // 2B) Explicit persistent symmetric bond loop (0..=4 bonds):
            //     Hooke stretch + active muscle + Kelvin-Voigt damping +
            //     Lagrangian angular bending rigidity + bond-routed ATP & bioelectric h!
            if bonds_cfg.enabled {
                for (k, bond_i) in oi.bonds.iter().enumerate() {
                    if !bond_i.is_active() {
                        continue;
                    }
                    let j = bond_i.partner_slot as usize;
                    if j >= n_live || self.organisms[j].id.get() != bond_i.partner_id {
                        snap_mask |= 1 << k;
                        continue;
                    }
                    let oj = &self.organisms[j];
                    let Some(bond_j) = oj
                        .bonds
                        .iter()
                        .find(|b| b.partner_slot == i as u32 && b.partner_id == oi.id.get())
                    else {
                        snap_mask |= 1 << k;
                        continue;
                    };

                    let dx = wrap_delta(oj.position[0] - xi, ww);
                    let dy = if clamp_y {
                        oj.position[1] - yi
                    } else {
                        wrap_delta(oj.position[1] - yi, wh)
                    };
                    let d = dx.hypot(dy);
                    if d > l_break || oi.bond_detach > 0.6 || oj.bond_detach > 0.6 {
                        snap_mask |= 1 << k;
                        continue;
                    }
                    let (ux, uy) = if d > 1e-8 {
                        (dx / d, dy / d)
                    } else {
                        (oi.heading.cos(), oi.heading.sin())
                    };
                    let perp_x = -uy;
                    let perp_y = ux;

                    // Longitudinal Hooke spring + symmetric active muscle contraction + Kelvin-Voigt damping
                    let musc_avg =
                        0.5 * (f64::from(oi.muscle_stretch) + f64::from(oj.muscle_stretch));
                    let l_eq = l0 * (1.0 + bonds_cfg.muscle_stretch_amp * musc_avg);
                    let f_stretch = bonds_cfg.stretch_stiffness * (d - l_eq);
                    let v_rel_rad = (oj.velocity[0] - vxi) * ux + (oj.velocity[1] - vyi) * uy;
                    let f_rad = f_stretch + bonds_cfg.damping * v_rel_rad;
                    fx += f_rad * ux;
                    fy += f_rad * uy;

                    // Exact Lagrangian angular bending stiffness + active muscle wave
                    // Armored cells stiffen cytoskeleton (rigid shells/spines vs supple muscle tails)
                    if bonds_cfg.bend_stiffness > 0.0 {
                        let mean_armor = 0.5 * (f64::from(oi.role[2]) + f64::from(oj.role[2]));
                        let kb_eff = bonds_cfg.bend_stiffness * (0.5 + 1.5 * mean_armor);

                        let ang_i = oi.heading
                            + f64::from(bond_i.rest_angle)
                            + bonds_cfg.muscle_bend_amp * f64::from(oi.muscle_bend);
                        let ui_x = ang_i.cos();
                        let ui_y = ang_i.sin();
                        let dpsi_i = (ui_x * uy - ui_y * ux).atan2(ui_x * ux + ui_y * uy);

                        let ang_j = oj.heading
                            + f64::from(bond_j.rest_angle)
                            + bonds_cfg.muscle_bend_amp * f64::from(oj.muscle_bend);
                        let uj_x = ang_j.cos();
                        let uj_y = ang_j.sin();
                        // Vector from j to i is (-ux, -uy)
                        let dpsi_j =
                            (uj_x * (-uy) - uj_y * (-ux)).atan2(uj_x * (-ux) + uj_y * (-uy));

                        torque += kb_eff * dpsi_i;
                        let d_eff = d.max(0.5 * d0);
                        let f_trans = kb_eff * (dpsi_i + dpsi_j) / d_eff;
                        fx += f_trans * perp_x;
                        fy += f_trans * perp_y;
                    }

                    // Bond-routed vascular ATP donor demand + bioelectric h accumulation
                    if vasc.enabled {
                        if ei > oj.energy {
                            gap_dem += vasc.atp_conductance * (ei - oj.energy) * dt_s;
                        }
                        for c_h in 0..V5_REC_LEN {
                            h_bond_sum[c_h] += f64::from(oj.recurrent[c_h]);
                        }
                        e_bond_sum += oj.energy;
                    }
                    bond_cnt += 1;
                }
            }

            // 2C) Donor/victim caps & 3-way Pareto grazer field uptake demand
            let gap_scale = if gap_dem > 1e-12 {
                ((vasc.max_transfer_fraction * ei) / gap_dem).clamp(0.0, 1.0)
            } else {
                1.0
            };
            // INV-05 single-spend guarantee: outgoing vascular + predation losses share ONE E_i pool!
            let avail_for_pred = (0.98 * ei - gap_dem * gap_scale).max(0.0);
            let prey_scale = if pred_dem > 1e-12 {
                (avail_for_pred / pred_dem).clamp(0.0, 1.0)
            } else {
                1.0
            };

            let (uptake_cells, uptake_weights) = self.field.open_cic_weights(oi.position);
            let mut local_e = 0.0_f64;
            for (&c, &w) in uptake_cells.iter().zip(uptake_weights.iter()) {
                local_e += f64::from(e_plane[c]) * w;
            }
            let gr_raw = f64::from(oi.role[0]);
            let graze_mult = 0.05 + 0.95 * gr_raw * gr_raw.sqrt();
            let eff_cap = u_cap * graze_mult;
            let uptake_req = if local_e > 0.0 && eff_cap > 0.0 {
                eff_cap * (local_e / (local_e + u_half)) * dt_s
            } else {
                0.0
            };
            if uptake_req > 0.0 {
                for (&c, &w) in uptake_cells.iter().zip(uptake_weights.iter()) {
                    if w > 0.0 {
                        self.cell_demand[c] += uptake_req * w;
                    }
                }
            }

            self.pass1[i] = Pass1Scratch {
                f_mech: [fx, fy],
                torque,
                steric_contacts,
                h_bond_sum,
                e_bond_sum,
                bond_cnt,
                gap_scale,
                prey_scale,
                snap_mask,
                proposed_partner: best_prop_j,
                uptake_cells,
                uptake_weights,
                uptake_req,
            };
        }

        // Exact INV-04 cell grant ratios
        for c in 0..n_cells {
            let dem = self.cell_demand[c];
            let avail = f64::from(e_plane[c]);
            self.cell_grant_scale[c] = if dem > avail && dem > 0.0 {
                (avail / dem).clamp(0.0, 1.0)
            } else {
                1.0
            };
        }

        // Debit granted uptake from current field into working pre-transport buffer
        let mut post_uptake_field = self.field.clone();
        {
            let ep = post_uptake_field.plane_mut(0);
            for c in 0..n_cells {
                let granted = self.cell_demand[c] * self.cell_grant_scale[c];
                if granted > 0.0 {
                    ep[c] = (f64::from(ep[c]) - granted).max(0.0) as f32;
                }
            }
        }

        // ------------------------------------------------------------------
        // Phase 3: Pass 2 — Vision, Brain, Settlement, RFT Motion, Mitosis, Death
        // ------------------------------------------------------------------
        let max_pop = cfg.population.maximum_count as usize;
        let rng = SemanticRng::new(cfg.seed);
        let birth_lane = Lane::new(0, LaneKind::Topology, 0)?;

        // Exact RFT & Cox slipstream drag coefficients (0 bonds=sphere, 1=blunt tip, >=2=streamlined spine)
        let g_par = mech.drag_parallel.max(0.0);
        let g_perp = g_par * mech.anisotropic_drag_ratio.max(1.0);
        let g_tip = 0.25 * g_par + 0.75 * g_perp;
        let (decay_par, force_par) = drag_coeffs(g_par, dt_s);
        let (decay_tip, force_tip) = drag_coeffs(g_tip, dt_s);
        let (decay_perp, force_perp) = drag_coeffs(g_perp, dt_s);

        let cooldown_ticks = ((cfg.reproduction.cooldown_seconds / dt_s).ceil().max(1.0)) as u64;

        let e_scale = cfg.sensors.internal_energy_scale.max(1e-6);
        let sen_s = eco.senescence_scale_seconds.max(1.0);
        let max_eff = cfg.chemistry.maximum_efficiency.clamp(0.05, 1.0);
        let gravity = mech.gravity;

        let mut next_orgs: Vec<V5Organism> = Vec::with_capacity(n_live + 64);
        let mut old_to_new: Vec<u32> = vec![V5_NO_BOND; n_live];
        // Pending parent<->child birth bonds: (parent_new_idx, child_new_idx, rest_angle_p, rest_angle_c)
        let mut pending_birth_bonds: Vec<(usize, usize, f32, f32)> = Vec::new();
        // Pending post-motion deposits into `next_field` after transport
        let mut pending_energy_deposits: Vec<([f64; 2], f64)> = Vec::new();
        let mut pending_chem_deposits: Vec<([f64; 2], f64, [f32; V5_CHEM_COUNT])> = Vec::new();

        let mut births = 0_u64;
        let mut somatic_births = 0_u64;
        let mut deaths = 0_u64;
        let mut refused_births = 0_u64;
        let mut vasc_flow_sum = CompensatedSum::default();
        let mut pred_flow_sum = CompensatedSum::default();
        let mut sig_flow_sum = CompensatedSum::default();
        let mut live_proj = n_live;

        for i in 0..n_live {
            let oi = &self.organisms[i];
            let p1 = self.pass1[i];

            // 1) Settle conserved field uptake (INV-04 / INV-03)
            let mut u_grant = 0.0_f64;
            if p1.uptake_req > 0.0 {
                for (&c, &w) in p1.uptake_cells.iter().zip(p1.uptake_weights.iter()) {
                    if w > 0.0 {
                        u_grant += p1.uptake_req * w * self.cell_grant_scale[c];
                    }
                }
            }
            let u_gain = if u_grant > 0.0 {
                let g = (u_grant * max_eff).min(u_grant);
                tick_ledger.transfer(Transfer::Uptake, u_grant, g)?;
                g
            } else {
                0.0
            };

            // 2) Settle exact conserved bond-routed ATP transfer (Transfer::Trophallaxis)
            let mut gap_out = 0.0_f64;
            let mut gap_in = 0.0_f64;
            if bonds_cfg.enabled && vasc.enabled {
                let loss = vasc.conduction_loss_fraction;
                for (k, bond_i) in oi.bonds.iter().enumerate() {
                    if !bond_i.is_active() || (p1.snap_mask & (1 << k)) != 0 {
                        continue;
                    }
                    let j = bond_i.partner_slot as usize;
                    let oj = &self.organisms[j];
                    if oi.energy > oj.energy {
                        let raw = vasc.atp_conductance * (oi.energy - oj.energy) * dt_s;
                        let paid = raw * p1.gap_scale;
                        gap_out += paid;
                        let recv = paid * (1.0 - loss);
                        tick_ledger.transfer(Transfer::Trophallaxis, paid, recv)?;
                        vasc_flow_sum.add(recv);
                    } else if oj.energy > oi.energy {
                        let raw = vasc.atp_conductance * (oj.energy - oi.energy) * dt_s;
                        let paid = raw * self.pass1[j].gap_scale;
                        gap_in += paid * (1.0 - loss);
                    }
                }
            }

            // 3) Settle exact conserved contact predation (Transfer::LyticRelease)
            let mut pred_out = 0.0_f64;
            let mut pred_in = 0.0_f64;
            if eco.predation_enabled {
                let xi = oi.position[0];
                let yi = oi.position[1];
                let bx0 = ((xi / self.bin_w).floor() as isize).rem_euclid(self.bin_nx as isize);
                let by0 = if clamp_y {
                    ((yi / self.bin_h).floor() as isize).clamp(0, (self.bin_ny - 1) as isize)
                } else {
                    ((yi / self.bin_h).floor() as isize).rem_euclid(self.bin_ny as isize)
                };
                let arm_i = f64::from(oi.role[2]);
                let shield_i =
                    (1.0 - eco.armor_damage_reduction * arm_i * arm_i.sqrt()).clamp(0.0, 1.0);
                let hi_raw = f64::from(oi.role[1]);
                let hunt_i = hi_raw * hi_raw.sqrt();

                for dy_b in -1_isize..=1 {
                    let by_i = by0 + dy_b;
                    if clamp_y && (by_i < 0 || by_i >= self.bin_ny as isize) {
                        continue;
                    }
                    let by = by_i.rem_euclid(self.bin_ny as isize) as usize;
                    for dx_b in -1_isize..=1 {
                        let bx = (bx0 + dx_b).rem_euclid(self.bin_nx as isize) as usize;
                        let bidx = by * self.bin_nx + bx;
                        let cnt = self.bin_counts[bidx] as usize;
                        let base = bidx * V5_MAX_BIN_CELLS;
                        for s in 0..cnt {
                            let j = self.bin_entries[base + s] as usize;
                            if j == i {
                                continue;
                            }
                            let oj = &self.organisms[j];
                            if oi.is_bonded_to(j as u32, oj.id.get()) {
                                continue;
                            }
                            let dx = wrap_delta(oj.position[0] - xi, ww);
                            let dy = if clamp_y {
                                oj.position[1] - yi
                            } else {
                                wrap_delta(oj.position[1] - yi, wh)
                            };
                            let d2 = dx * dx + dy * dy;
                            if d2 >= r_bite * r_bite {
                                continue;
                            }
                            let d = d2.sqrt();
                            let q_mhc = dot4_f32(&oi.genome.base_chem, &oj.genome.base_chem);
                            let mismatch = (0.5 * (1.0 - q_mhc)).clamp(0.0, 1.0);
                            if mismatch <= eco.kin_mismatch_threshold {
                                continue;
                            }
                            let w_bite = (1.0 - d / r_bite).max(0.0);

                            // Outgoing bite loss suffered by i from j
                            let hj_raw = f64::from(oj.role[1]);
                            let hunt_j = hj_raw * hj_raw.sqrt();
                            if hj_raw > 0.01 {
                                let brace_j = 0.30 + 0.35 * (oj.bond_count().min(2) as f64);
                                let raw = eco.bite_rate_per_second
                                    * hunt_j
                                    * brace_j
                                    * shield_i
                                    * w_bite
                                    * dt_s;
                                let lost = raw * p1.prey_scale;
                                pred_out += lost;
                                let assm = lost * eco.predation_efficiency;
                                let detr = lost * eco.detritus_fraction;
                                let delivered = assm + detr;
                                tick_ledger.transfer(Transfer::LyticRelease, lost, delivered)?;
                                pred_flow_sum.add(assm);
                                if detr > 0.0 {
                                    pending_energy_deposits.push((oi.position, detr));
                                }
                            }

                            // Incoming bite gain assimilated by i from j
                            if hi_raw > 0.01 {
                                let brace_i = 0.30 + 0.35 * (oi.bond_count().min(2) as f64);
                                let arm_j = f64::from(oj.role[2]);
                                let shield_j = (1.0
                                    - eco.armor_damage_reduction * arm_j * arm_j.sqrt())
                                .clamp(0.0, 1.0);
                                let raw = eco.bite_rate_per_second
                                    * hunt_i
                                    * brace_i
                                    * shield_j
                                    * w_bite
                                    * dt_s;
                                let lost_j = raw * self.pass1[j].prey_scale;
                                pred_in += lost_j * eco.predation_efficiency;
                            }
                        }
                    }
                }
            }

            // 4) 3-level SO(2)/SO(4)-invariant body-frame chemical & food vision -> 36-input brain
            let vision = if vis.enabled {
                self.field.sample_vision(
                    oi.position,
                    oi.heading,
                    &oi.genome.base_chem,
                    &oi.expressed_chem,
                    vis.far_vision_enabled,
                )
            } else {
                // Still sample local food even if chemical signaling is disabled
                let s = self.field.sample_vision(
                    oi.position,
                    oi.heading,
                    &oi.genome.base_chem,
                    &oi.expressed_chem,
                    false,
                );
                flife_field::v5::V5VisionSample {
                    e_near: s.e_near,
                    grad_e_near_par: s.grad_e_near_par,
                    grad_e_near_perp: s.grad_e_near_perp,
                    ..Default::default()
                }
            };

            let age_s = (oi.age_ticks as f64) * dt_s;
            let bc = f64::from(p1.bond_cnt);
            let inv_b = if p1.bond_cnt > 0 { 1.0 / bc } else { 0.0 };
            let e_bond_mean = if p1.bond_cnt > 0 {
                p1.e_bond_sum * inv_b
            } else {
                oi.energy
            };
            let sc = vasc.bioelectric_coupling;
            // Statocyst gravity orientation sensor (zero when gravity == 0 -> exact SO(2)!)
            let (grav_par, grav_perp) = if gravity > 0.0 {
                (oi.heading.sin(), oi.heading.cos())
            } else {
                (0.0, 0.0)
            };

            let inputs: [f32; V5_INPUT_LEN] = [
                // [0..4] intrinsic physiology
                (oi.energy / (oi.energy + e_scale)) as f32,
                ((oi.energy - oi.prev_energy) / (dt_s * 2.0)).tanh() as f32,
                (age_s / (age_s + sen_s)) as f32,
                (bc / (V5_BONDS_LEN as f64)) as f32,
                // [4..8] own bioelectric state h
                oi.recurrent[0],
                oi.recurrent[1],
                oi.recurrent[2],
                oi.recurrent[3],
                // [8..12] bonded-neighbor bioelectric state h_bond (nervous system!)
                (sc * p1.h_bond_sum[0] * inv_b).tanh() as f32,
                (sc * p1.h_bond_sum[1] * inv_b).tanh() as f32,
                (sc * p1.h_bond_sum[2] * inv_b).tanh() as f32,
                (sc * p1.h_bond_sum[3] * inv_b).tanh() as f32,
                // [12..15] near food (L0)
                (vision.e_near / 2.0).tanh() as f32,
                (vision.grad_e_near_par * 6.0).tanh() as f32,
                (vision.grad_e_near_perp * 6.0).tanh() as f32,
                // [15..18] far food (L2)
                (vision.e_far / 2.0).tanh() as f32,
                (vision.grad_e_far_par * 16.0).tanh() as f32,
                (vision.grad_e_far_perp * 16.0).tanh() as f32,
                // [18..21] near kin chemical (L0)
                vision.kin_near.tanh() as f32,
                (vision.grad_kin_near_par * 6.0).tanh() as f32,
                (vision.grad_kin_near_perp * 6.0).tanh() as f32,
                // [21..24] mid kin chemical (L1, ~10D)
                vision.kin_mid.tanh() as f32,
                (vision.grad_kin_mid_par * 14.0).tanh() as f32,
                (vision.grad_kin_mid_perp * 14.0).tanh() as f32,
                // [24..27] near foreign/prey/predator chemical (L0)
                vision.other_near.tanh() as f32,
                (vision.grad_other_near_par * 6.0).tanh() as f32,
                (vision.grad_other_near_perp * 6.0).tanh() as f32,
                // [27..30] mid foreign/prey/predator chemical (L1, ~10D)
                vision.other_mid.tanh() as f32,
                (vision.grad_other_mid_par * 14.0).tanh() as f32,
                (vision.grad_other_mid_perp * 14.0).tanh() as f32,
                // [30..36] touch, vascular gradient, organ match, statocyst gravity
                (p1.steric_contacts * 0.5).tanh() as f32,
                ((e_bond_mean - oi.energy) / e_scale).tanh() as f32,
                vision.epi_near.tanh() as f32,
                (vision.grad_epi_near_par * 6.0).tanh() as f32,
                grav_par as f32,
                grav_perp as f32,
            ];

            let raw_out = if self.variant == V5ModelVariant::ChemistryOnly {
                [0.0_f32; V5_RAW_OUT_LEN]
            } else {
                eval_v5_brain(&inputs, &oi.genome.weights_f16, self.shape)
            };

            // Decode 16 linear outputs
            let thrust_fwd = f64::from(raw_out[0]).tanh();
            let thrust_lat = f64::from(raw_out[1]).tanh();
            let turn_cmd = f64::from(raw_out[2]).tanh();
            let next_muscle_stretch = f64::from(raw_out[3]).tanh() as f32;
            let next_muscle_bend = f64::from(raw_out[4]).tanh() as f32;
            let next_role = role_softmax_3(
                2.4 * raw_out[5] + oi.genome.base_role_bias[0],
                2.4 * raw_out[6] + oi.genome.base_role_bias[1],
            );
            let next_bond_desire =
                sigmoid(f64::from(raw_out[7]) + f64::from(oi.genome.base_bond_bias)) as f32;
            let next_bond_detach = sigmoid(f64::from(raw_out[8]) - 1.5) as f32;
            let repro_gate = sigmoid(f64::from(raw_out[9]) + 0.5);
            let bud_angle_rel =
                wrap_pi(f64::from(oi.genome.base_bud_angle) + PI * f64::from(raw_out[10]).tanh());
            let emit_gate = sigmoid(f64::from(raw_out[11]) - 0.5);

            // Excitable recurrent bioelectric state h' (gentle bond smoothing + nonlinear update)
            let mut next_h = oi.recurrent;
            let lr = vis.epi_state_rate as f32;
            let b_diff = if vasc.enabled && p1.bond_cnt > 0 {
                vasc.bioelectric_diffusion as f32
            } else {
                0.0
            };
            for c_h in 0..V5_REC_LEN {
                let h_base = if b_diff > 0.0 {
                    let h_nbr = (p1.h_bond_sum[c_h] * inv_b) as f32;
                    next_h[c_h] + b_diff * (h_nbr - next_h[c_h])
                } else {
                    next_h[c_h]
                };
                next_h[c_h] =
                    ((1.0 - lr) * h_base + lr * raw_out[12 + c_h].tanh()).clamp(-1.0, 1.0);
            }
            let next_c_eff = express_epigenetic_chem_v5(
                &oi.genome.base_chem,
                &next_h,
                &oi.genome.weights_f16[self.shape.off_ereg..],
                vis.epi_modulation_strength as f32,
            );

            // 5) Open single-spend EnergyBudget (INV-05)
            let start_e = (oi.energy - gap_out - pred_out).max(0.0) + u_gain + gap_in + pred_in;
            let mut budget = EnergyBudget::new(start_e)?;

            // 5A) Honest basal + senescence + hunter/armor + neural maintenance (NO 8.3x moss discount!)
            let sen_mult = if eco.senescence_scale_seconds > 0.0 {
                let r = age_s / eco.senescence_scale_seconds;
                1.0 + (r * r).min(eco.senescence_max_multiplier)
            } else {
                1.0
            };
            let bond_disc = (1.0 - eco.bond_homeostasis_discount * bc).clamp(0.5, 1.0);
            let w_hunt = f64::from(next_role[1]);
            let w_armor = f64::from(next_role[2]);
            let maint_req = dt_s
                * (cfg.costs.basal_energy_per_second * bond_disc * sen_mult
                    + eco.bite_maintenance_per_second * w_hunt
                    + eco.armor_maintenance_per_second * w_armor)
                + cfg.costs.neural_energy_per_parameter_evaluation
                    * (self.shape.total_params as f64);
            let mut maint_paid = 0.0_f64;
            if maint_req > 0.0 {
                let pay = budget.pay(maint_req)?;
                maint_paid = pay.paid;
                if pay.paid > 0.0 {
                    tick_ledger.record(Flow::Maintenance, pay.paid)?;
                }
            }

            // 5B) ATP-paid active work + Resistive Force Theory anisotropic drag + optional gravity
            let mut new_pos = oi.position;
            let mut new_vel = oi.velocity;
            let mut new_heading = oi.heading;
            if !budget.is_exhausted() {
                let effort_sq = thrust_fwd * thrust_fwd
                    + thrust_lat * thrust_lat
                    + 0.35 * f64::from(next_muscle_stretch * next_muscle_stretch)
                    + 0.35 * f64::from(next_muscle_bend * next_muscle_bend);
                let work_req = mech.active_work_cost * effort_sq * dt_s;
                let mut afford = 1.0_f64;
                if work_req > 0.0 {
                    let avail = budget.remaining();
                    if work_req > avail {
                        afford = (avail / work_req).max(0.0).sqrt();
                    }
                    let pay = budget.pay(work_req)?;
                    if pay.paid > 0.0 {
                        tick_ledger.record(Flow::MotionCost, pay.paid)?;
                    }
                }

                let px_i = oi.heading.cos();
                let py_i = oi.heading.sin();
                let perp_x_i = -py_i;
                let perp_y_i = px_i;

                let ax_total = p1.f_mech[0]
                    + afford
                        * mech.max_acceleration
                        * (thrust_fwd * px_i + 0.5 * thrust_lat * perp_x_i);
                let ay_total = p1.f_mech[1]
                    + gravity
                    + afford
                        * mech.max_acceleration
                        * (thrust_fwd * py_i + 0.5 * thrust_lat * perp_y_i);

                // Decompose into body-frame parallel & perpendicular components for RFT swimming!
                let v_par = oi.velocity[0] * px_i + oi.velocity[1] * py_i;
                let v_perp = oi.velocity[0] * perp_x_i + oi.velocity[1] * perp_y_i;
                let a_par = ax_total * px_i + ay_total * py_i;
                let a_perp = ax_total * perp_x_i + ay_total * perp_y_i;

                // Smooth Cox slender-body hydrodynamics:
                // 0 bonds = isotropic Stokes sphere, 1 bond = blunt exposed tip, >=2 = slipstreamed body!
                let (eff_dec_par, eff_frc_par) = match p1.bond_cnt {
                    0 => (decay_perp, force_perp),
                    1 => (decay_tip, force_tip),
                    _ => (decay_par, force_par),
                };
                let nv_par = eff_dec_par * v_par + eff_frc_par * a_par;
                let nv_perp = decay_perp * v_perp + force_perp * a_perp;

                let mut vx = nv_par * px_i + nv_perp * perp_x_i;
                let mut vy = nv_par * py_i + nv_perp * perp_y_i;
                let spd = vx.hypot(vy);
                if spd > mech.max_speed && spd > 0.0 {
                    let s = mech.max_speed / spd;
                    vx *= s;
                    vy *= s;
                }

                let dtheta_bend = (p1.torque * dt_s * 0.25).clamp(-0.35, 0.35);
                let dtheta_act = afford * mech.turn_rate_limit * turn_cmd * dt_s;
                new_heading = (oi.heading + dtheta_bend + dtheta_act).rem_euclid(TAU);

                let (sp, sv) = step_position_v5(
                    &self.field,
                    oi.position,
                    [vx, vy],
                    dt_s,
                    v5.environment.wall_restitution,
                );
                new_pos = sp;
                new_vel = sv;
            }

            // 5C) Obligate metabolic scent shedding + ATP-paid neural chemical beacon
            if vis.enabled {
                let mut chem_mass = vis.metabolic_shed_rate * maint_paid;
                if !budget.is_exhausted() && vis.active_emit_rate > 0.0 && emit_gate > 0.05 {
                    let req_m = emit_gate * vis.active_emit_rate * dt_s;
                    let req_c = req_m * vis.active_emit_cost;
                    if req_c > 0.0 {
                        let pay = budget.pay(req_c)?;
                        if pay.paid > 0.0 {
                            tick_ledger.record(Flow::Signaling, pay.paid)?;
                            sig_flow_sum.add(pay.paid);
                            chem_mass += req_m * (pay.paid / req_c);
                        }
                    } else {
                        chem_mass += req_m;
                    }
                }
                if chem_mass > 1e-9 {
                    pending_chem_deposits.push((new_pos, chem_mass, next_c_eff));
                }
            }

            // 5D) Mitosis (somatic birth-bonded vs. germline dispersal; conserved E_struct!)
            let mut next_cooldown = oi.cooldown_until;
            let mut spawned_child: Option<(V5Organism, bool, f32, f32)> = None;
            let e_struct = eco.structural_biomass_energy;
            let min_before = cfg.reproduction.minimum_parent_energy_before_attempt + e_struct;
            let crowding_gate = (1.0 - p1.steric_contacts / 4.0).clamp(0.0, 1.0);
            if !budget.is_exhausted()
                && self.tick >= oi.cooldown_until
                && budget.remaining() >= min_before
                && crowding_gate > 0.0
                && repro_gate > 0.0
            {
                let rate =
                    cfg.reproduction.maximum_attempt_rate_per_second * repro_gate * crowding_gate;
                let p_birth = expm1_neg(rate * dt_s).unwrap_or(1.0);
                let b_words = rng.block(Address {
                    stream: Stream::Birth,
                    entity: oi.id.get(),
                    ordinal: self.tick.get(),
                    lane: birth_lane,
                    draw: 0,
                });
                if half_open_unit(b_words[0]) < p_birth {
                    if live_proj >= max_pop {
                        refused_births += 1;
                    } else {
                        let avail_after = budget.remaining() - cfg.costs.birth_energy - e_struct;
                        let child_e = avail_after * 0.48;
                        let parent_after = avail_after - child_e;
                        if avail_after > 0.0
                            && child_e >= cfg.reproduction.minimum_child_energy
                            && parent_after >= cfg.reproduction.minimum_parent_energy_after_split
                        {
                            let cap_i = oi.valence_cap(global_max_val);
                            let somatic_bonded = bonds_cfg.enabled
                                && (p1.bond_cnt as usize) < cap_i
                                && next_bond_desire > 0.5
                                && next_bond_detach <= 0.5;

                            let child_id = self.next_org_id.issue()?;
                            let child_genome = match self.variant {
                                V5ModelVariant::FreshOffspring => {
                                    founder_v5_genome(cfg.seed, child_id, self.shape, &v5)?
                                }
                                V5ModelVariant::FixedController => mutate_v5_genome(
                                    cfg.seed,
                                    oi.id,
                                    self.tick.get(),
                                    &oi.genome,
                                    &v5,
                                    somatic_bonded,
                                    true,
                                )?,
                                V5ModelVariant::Full | V5ModelVariant::ChemistryOnly => {
                                    mutate_v5_genome(
                                        cfg.seed,
                                        oi.id,
                                        self.tick.get(),
                                        &oi.genome,
                                        &v5,
                                        somatic_bonded,
                                        false,
                                    )?
                                }
                            };

                            // Pay birth overhead + transfer child's free + structural energy
                            let total_debit = cfg.costs.birth_energy + e_struct + child_e;
                            let pay = budget.pay(total_debit)?;
                            let child_endowment = (e_struct + child_e).min(pay.paid);
                            tick_ledger.transfer(
                                Transfer::ChildEndowment,
                                pay.paid,
                                child_endowment,
                            )?;

                            let world_bud_ang = (new_heading + bud_angle_rel).rem_euclid(TAU);
                            let offset = if somatic_bonded { l0 * 0.96 } else { d0 * 1.15 };
                            let cand_x = new_pos[0] + offset * world_bud_ang.cos();
                            let cand_y = new_pos[1] + offset * world_bud_ang.sin();
                            let raw_cx = cand_x.rem_euclid(ww);
                            let raw_cy = if clamp_y {
                                cand_y.clamp(ch, wh - ch)
                            } else {
                                cand_y.rem_euclid(wh)
                            };
                            let child_pos = if self.field.is_barrier_pos([raw_cx, raw_cy]) {
                                new_pos
                            } else {
                                [raw_cx, raw_cy]
                            };

                            // Child inherits heading aligned along growth axis (straight spines)
                            // or slightly turned when budding laterally
                            let child_heading = if somatic_bonded {
                                new_heading
                            } else {
                                world_bud_ang
                            };
                            let rest_angle_p = bud_angle_rel as f32;
                            let rest_angle_c = wrap_pi(world_bud_ang + PI - child_heading) as f32;

                            // Asymmetric developmental epigenetic kick
                            let mut child_h = next_h;
                            let kick = vis.asymmetric_division_kick as f32;
                            for c_h in 0..V5_REC_LEN {
                                child_h[c_h] = (child_h[c_h]
                                    + kick * child_genome.epigenetic_kick[c_h])
                                    .clamp(-1.0, 1.0);
                            }
                            let child_c_eff = express_epigenetic_chem_v5(
                                &child_genome.base_chem,
                                &child_h,
                                &child_genome.weights_f16[self.shape.off_ereg..],
                                vis.epi_modulation_strength as f32,
                            );

                            let child = V5Organism {
                                id: child_id,
                                lineage: oi.lineage,
                                generation: oi.generation.saturating_add(1),
                                position: child_pos,
                                velocity: new_vel,
                                heading: child_heading,
                                energy: child_e,
                                prev_energy: child_e,
                                structural_energy: e_struct,
                                age_ticks: 0,
                                cooldown_until: Tick::new(self.tick.get() + cooldown_ticks),
                                recurrent: child_h,
                                expressed_chem: child_c_eff,
                                muscle_stretch: 0.0,
                                muscle_bend: 0.0,
                                role: next_role,
                                bond_desire: next_bond_desire,
                                bond_detach: 0.0,
                                bonds: [V5Bond::EMPTY; V5_BONDS_LEN],
                                genome: child_genome,
                            };

                            next_cooldown = Tick::new(self.tick.get() + cooldown_ticks);
                            live_proj += 1;
                            births += 1;
                            if somatic_bonded {
                                somatic_births += 1;
                            }
                            spawned_child =
                                Some((child, somatic_bonded, rest_angle_p, rest_angle_c));
                        }
                    }
                }
            }

            // 5E) Commit survivor or recycle conserved biomass corpse on death (INV-03)
            let rem_e = budget.remaining();
            if rem_e > cfg.world.tiny_energy_threshold {
                let new_i = next_orgs.len();
                old_to_new[i] = new_i as u32;
                let mut surv_bonds = oi.bonds;
                for (k, slot) in surv_bonds.iter_mut().enumerate() {
                    if (p1.snap_mask & (1 << k)) != 0 {
                        *slot = V5Bond::EMPTY;
                    }
                }
                next_orgs.push(V5Organism {
                    id: oi.id,
                    lineage: oi.lineage,
                    generation: oi.generation,
                    position: new_pos,
                    velocity: new_vel,
                    heading: new_heading,
                    energy: rem_e,
                    prev_energy: oi.energy,
                    structural_energy: oi.structural_energy,
                    age_ticks: oi.age_ticks + 1,
                    cooldown_until: next_cooldown,
                    recurrent: next_h,
                    expressed_chem: next_c_eff,
                    muscle_stretch: next_muscle_stretch,
                    muscle_bend: next_muscle_bend,
                    role: next_role,
                    bond_desire: next_bond_desire,
                    bond_detach: next_bond_detach,
                    bonds: surv_bonds,
                    genome: oi.genome.clone(),
                });
                if let Some((child, somatic_bonded, ra_p, ra_c)) = spawned_child {
                    let child_new_idx = next_orgs.len();
                    next_orgs.push(child);
                    if somatic_bonded {
                        pending_birth_bonds.push((new_i, child_new_idx, ra_p, ra_c));
                    }
                }
            } else {
                // Dead cell: recycle conserved structural biomass + any tiny residual energy!
                deaths += 1;
                live_proj = live_proj.saturating_sub(1);
                let dead_total = oi.structural_energy + rem_e;
                if dead_total > 0.0 {
                    let rec_frac = cfg.death.residual_energy_recycle_fraction.clamp(0.0, 1.0);
                    let recycled = dead_total * rec_frac;
                    tick_ledger.transfer(Transfer::Recycling, dead_total, recycled)?;
                    if recycled > 0.0 {
                        pending_energy_deposits.push((new_pos, recycled));
                    }
                    if vis.enabled {
                        pending_chem_deposits.push((
                            new_pos,
                            dead_total * 0.5,
                            oi.genome.base_chem,
                        ));
                    }
                }
                if let Some((child, _somatic, _ra_p, _ra_c)) = spawned_child {
                    // Parent died after spawning (rare boundary case): newborn still lives unbonded.
                    next_orgs.push(child);
                }
            }
        }

        // ------------------------------------------------------------------
        // Phase 4: Pass 3 — Zero-Race Symmetric Bond Remap & Handshake Commit
        // ------------------------------------------------------------------
        if bonds_cfg.enabled {
            // 4A) Remap surviving bond partner slots through `old_to_new` & verify symmetry
            for org in &mut next_orgs {
                for b in &mut org.bonds {
                    if !b.is_active() {
                        continue;
                    }
                    let old_j = b.partner_slot as usize;
                    if old_j < n_live && old_to_new[old_j] != V5_NO_BOND {
                        b.partner_slot = old_to_new[old_j];
                    } else {
                        *b = V5Bond::EMPTY;
                    }
                }
            }

            // 4B) Wire newly born symmetric parent<->child birth bonds
            for &(p_idx, c_idx, ra_p, ra_c) in &pending_birth_bonds {
                let p_id = next_orgs[p_idx].id.get();
                let c_id = next_orgs[c_idx].id.get();
                let p_cap = next_orgs[p_idx].valence_cap(global_max_val);
                let c_cap = next_orgs[c_idx].valence_cap(global_max_val);
                let p_free = next_orgs[p_idx]
                    .bonds
                    .iter()
                    .take(p_cap)
                    .position(|b| !b.is_active());
                let c_free = next_orgs[c_idx]
                    .bonds
                    .iter()
                    .take(c_cap)
                    .position(|b| !b.is_active());
                if let (Some(kp), Some(kc)) = (p_free, c_free) {
                    next_orgs[p_idx].bonds[kp] = V5Bond {
                        partner_slot: c_idx as u32,
                        partner_id: c_id,
                        rest_angle: ra_p,
                    };
                    next_orgs[c_idx].bonds[kc] = V5Bond {
                        partner_slot: p_idx as u32,
                        partner_id: p_id,
                        rest_angle: ra_c,
                    };
                }
            }

            // 4C) Wire symmetric mutual contact-bond handshakes (prop[i]==j && prop[j]==i)
            for old_i in 0..n_live {
                let prop = self.pass1[old_i].proposed_partner;
                if prop == V5_NO_BOND {
                    continue;
                }
                let old_j = prop as usize;
                if old_j <= old_i || old_j >= n_live {
                    continue;
                }
                if self.pass1[old_j].proposed_partner != old_i as u32 {
                    continue;
                }
                let new_i = old_to_new[old_i];
                let new_j = old_to_new[old_j];
                if new_i == V5_NO_BOND || new_j == V5_NO_BOND {
                    continue;
                }
                let ni = new_i as usize;
                let nj = new_j as usize;
                let id_i = next_orgs[ni].id.get();
                let id_j = next_orgs[nj].id.get();
                if next_orgs[ni].is_bonded_to(new_j, id_j) {
                    continue;
                }
                let cap_i = next_orgs[ni].valence_cap(global_max_val);
                let cap_j = next_orgs[nj].valence_cap(global_max_val);
                let free_i = next_orgs[ni]
                    .bonds
                    .iter()
                    .take(cap_i)
                    .position(|b| !b.is_active());
                let free_j = next_orgs[nj]
                    .bonds
                    .iter()
                    .take(cap_j)
                    .position(|b| !b.is_active());
                if let (Some(ki), Some(kj)) = (free_i, free_j) {
                    let dx = wrap_delta(next_orgs[nj].position[0] - next_orgs[ni].position[0], ww);
                    let dy = if clamp_y {
                        next_orgs[nj].position[1] - next_orgs[ni].position[1]
                    } else {
                        wrap_delta(next_orgs[nj].position[1] - next_orgs[ni].position[1], wh)
                    };
                    let world_ij = dy.atan2(dx);
                    let ra_i = wrap_pi(world_ij - next_orgs[ni].heading) as f32;
                    let ra_j = wrap_pi(world_ij + PI - next_orgs[nj].heading) as f32;
                    next_orgs[ni].bonds[ki] = V5Bond {
                        partner_slot: new_j,
                        partner_id: id_j,
                        rest_angle: ra_i,
                    };
                    next_orgs[nj].bonds[kj] = V5Bond {
                        partner_slot: new_i,
                        partner_id: id_i,
                        rest_angle: ra_j,
                    };
                }
            }
        }

        // ------------------------------------------------------------------
        // Phase 5: Field Transport, Post-Motion Deposits, Pulsing Resources, Pyramid & Ledger
        // ------------------------------------------------------------------
        let (e_pre_decay, e_post_decay) = self.next_field.step_transport(
            &post_uptake_field,
            cfg.world.diffusion,
            cfg.world.decay_per_second,
            vis.chem_diffusion,
            vis.chem_decay_per_second,
            dt_s,
        )?;
        let decay_loss = (e_pre_decay - e_post_decay).max(0.0);
        if decay_loss > 0.0 {
            tick_ledger.record(Flow::Decay, decay_loss)?;
        }

        for &(pos, amount) in &pending_energy_deposits {
            let _ = self.next_field.deposit_energy_cic(pos, amount);
        }
        for &(pos, amount, dir) in &pending_chem_deposits {
            self.next_field.deposit_chem_cic(pos, amount, &dir);
        }

        let injected =
            self.next_field
                .inject_resources(res, &self.cell_occupancy, self.tick, self.timestep);
        if injected > 0.0 {
            tick_ledger.record(Flow::SourcePower, injected)?;
        }

        self.next_field.rebuild_pyramid();
        std::mem::swap(&mut self.field, &mut self.next_field);
        self.organisms = next_orgs;
        self.tick = Tick::new(self.tick.get() + 1);

        // Close exact INV-03 ledger
        let close_field_e = self.field.total_energy();
        let mut close_org_e = CompensatedSum::default();
        let mut bond_sum = 0_u64;
        let mut bonded_cnt = 0_usize;
        let mut spd_sum = 0.0_f64;
        let mut role_sum = [0.0_f64; 3];
        let mut epi_div_sum = 0.0_f64;
        let mut gen_sum = 0_u64;
        let mut max_gen = 0_u32;
        let mut lineages = BTreeSet::new();

        for o in &self.organisms {
            close_org_e.add(o.energy + o.structural_energy);
            let bc = o.bond_count();
            bond_sum += bc as u64;
            if bc > 0 {
                bonded_cnt += 1;
            }
            spd_sum += o.velocity[0].hypot(o.velocity[1]);
            for r in 0..3 {
                role_sum[r] += f64::from(o.role[r]);
            }
            let mut d2 = 0.0_f64;
            for c_ch in 0..V5_CHEM_COUNT {
                let df = f64::from(o.expressed_chem[c_ch]) - f64::from(o.genome.base_chem[c_ch]);
                d2 += df * df;
            }
            epi_div_sum += d2.sqrt();
            gen_sum += u64::from(o.generation);
            if o.generation > max_gen {
                max_gen = o.generation;
            }
            lineages.insert(o.lineage.get());
        }

        let closing = Holdings::new(close_field_e, close_org_e.value())?;
        let closure = tick_ledger.close(closing)?;
        let ledger_res = closure.residual().abs() / (close_field_e + close_org_e.value()).max(1.0);
        self.ledger.commit(&closure)?;

        let n_out = self.organisms.len();
        let inv_n = if n_out > 0 { 1.0 / (n_out as f64) } else { 0.0 };
        Ok(V5TickMetrics {
            tick: self.tick.get(),
            live: n_out,
            births,
            somatic_births,
            deaths,
            refused_births,
            field_energy: close_field_e,
            organism_energy: close_org_e.value(),
            normalized_residual: ledger_res,
            vascular_flow: vasc_flow_sum.value(),
            predation_flow: pred_flow_sum.value(),
            signaling_flow: sig_flow_sum.value(),
            mean_bonds: (bond_sum as f64) * inv_n,
            bonded_fraction: (bonded_cnt as f64) * inv_n,
            mean_speed: spd_sum * inv_n,
            mean_roles: [
                role_sum[0] * inv_n,
                role_sum[1] * inv_n,
                role_sum[2] * inv_n,
            ],
            mean_epigenetic_divergence: epi_div_sum * inv_n,
            mean_generation: (gen_sum as f64) * inv_n,
            max_generation: max_gen,
            distinct_lineages: lineages.len(),
        })
    }

    /// Run exact BFS connected-component morphology, cohesive COM swimming speed,
    /// and clonal organ-differentiation analysis over the live bond graph.
    #[must_use]
    pub fn analyze_morphology(&self) -> V5MorphologyStats {
        let n = self.organisms.len();
        if n == 0 {
            return V5MorphologyStats::default();
        }
        let mut visited = vec![false; n];
        let mut queue = VecDeque::new();
        let mut multi_sizes: Vec<usize> = Vec::new();
        let mut components = 0_usize;
        let mut multi_cells = 0_usize;
        let mut large_bodies = 0_usize;
        let mut chain_cells = 0_usize;
        let mut branch_cells = 0_usize;
        let mut bonded_total = 0_usize;
        let mut com_speed_sum = 0.0_f64;
        let mut com_speed_cnt = 0_usize;
        let mut organ_diff_sum = 0.0_f64;
        let mut organ_diff_cnt = 0_usize;

        for start in 0..n {
            let deg = self.organisms[start].bond_count();
            if deg > 0 {
                bonded_total += 1;
                if deg <= 2 {
                    chain_cells += 1;
                } else {
                    branch_cells += 1;
                }
            }
            if visited[start] {
                continue;
            }
            visited[start] = true;
            components += 1;
            queue.clear();
            queue.push_back(start);

            let mut members: Vec<usize> = Vec::new();
            let mut vx_sum = 0.0_f64;
            let mut vy_sum = 0.0_f64;
            let mut r_sum = [0.0_f64; 3];

            while let Some(u) = queue.pop_front() {
                members.push(u);
                let ou = &self.organisms[u];
                vx_sum += ou.velocity[0];
                vy_sum += ou.velocity[1];
                for k in 0..3 {
                    r_sum[k] += f64::from(ou.role[k]);
                }
                for b in &ou.bonds {
                    if !b.is_active() {
                        continue;
                    }
                    let v = b.partner_slot as usize;
                    if v < n && !visited[v] && self.organisms[v].id.get() == b.partner_id {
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
                com_speed_sum += (vx_sum * inv).hypot(vy_sum * inv);
                com_speed_cnt += 1;
            }
            if sz >= 5 {
                let inv = 1.0 / (sz as f64);
                let mean_r = [r_sum[0] * inv, r_sum[1] * inv, r_sum[2] * inv];
                let mut var = 0.0_f64;
                for &u in &members {
                    let r = self.organisms[u].role;
                    for k in 0..3 {
                        let d = f64::from(r[k]) - mean_r[k];
                        var += d * d;
                    }
                }
                organ_diff_sum += (var * inv).sqrt();
                organ_diff_cnt += 1;
            }
        }

        multi_sizes.sort_unstable();
        let max_body_size = multi_sizes.last().copied().unwrap_or(1);
        let p90_body_size = if multi_sizes.is_empty() {
            1
        } else {
            let idx = ((multi_sizes.len() - 1) * 9) / 10;
            multi_sizes[idx]
        };
        let mean_body_size = if multi_sizes.is_empty() {
            1.0
        } else {
            (multi_cells as f64) / (multi_sizes.len() as f64)
        };
        let inv_b = if bonded_total > 0 {
            1.0 / (bonded_total as f64)
        } else {
            0.0
        };

        V5MorphologyStats {
            live: n,
            components,
            multicellular_bodies: multi_sizes.len(),
            large_bodies,
            multicellular_cell_fraction: (multi_cells as f64) / (n as f64),
            mean_body_size,
            p90_body_size,
            max_body_size,
            chain_cell_fraction: (chain_cells as f64) * inv_b,
            branch_cell_fraction: (branch_cells as f64) * inv_b,
            cohesive_com_speed: if com_speed_cnt > 0 {
                com_speed_sum / (com_speed_cnt as f64)
            } else {
                0.0
            },
            organ_differentiation: if organ_diff_cnt > 0 {
                organ_diff_sum / (organ_diff_cnt as f64)
            } else {
                0.0
            },
        }
    }

    /// Serialize complete Checkpoint v7 (`FLV5CK07`) byte image (`INV-14`).
    #[must_use]
    pub fn to_checkpoint_bytes(&self) -> Vec<u8> {
        let field_f32 = self.field.raw_planes();
        let n_orgs = self.organisms.len();
        let params_per_org = self.shape.total_params;
        // Fixed per-organism header = 280 bytes + 2 * params_per_org bytes
        let org_stride = 280 + params_per_org * 2;
        let total = 88 + field_f32.len() * 4 + n_orgs * org_stride;
        let mut out = Vec::with_capacity(total);

        out.extend_from_slice(V5_CKPT_MAGIC);
        out.extend_from_slice(&WORLD_V5_CHUNK_VERSION.to_le_bytes());
        out.extend_from_slice(&(self.field.grid().cells_x()).to_le_bytes());
        out.extend_from_slice(&(self.field.grid().cells_y()).to_le_bytes());
        out.extend_from_slice(&(V5_PLANES as u32).to_le_bytes());
        out.extend_from_slice(&(self.shape.hidden as u32).to_le_bytes());
        out.extend_from_slice(&(params_per_org as u32).to_le_bytes());
        out.extend_from_slice(&self.tick.get().to_le_bytes());
        out.extend_from_slice(&self.next_org_id_raw().to_le_bytes());
        out.extend_from_slice(&(n_orgs as u64).to_le_bytes());
        out.extend_from_slice(&self.validated.config_hash().as_bytes()[..32]);

        for &v in field_f32 {
            out.extend_from_slice(&v.to_le_bytes());
        }

        for o in &self.organisms {
            out.extend_from_slice(&o.id.get().to_le_bytes()); // 0..8
            out.extend_from_slice(&o.lineage.get().to_le_bytes()); // 8..16
            out.extend_from_slice(&o.age_ticks.to_le_bytes()); // 16..24
            out.extend_from_slice(&o.cooldown_until.get().to_le_bytes()); // 24..32
            out.extend_from_slice(&o.position[0].to_le_bytes()); // 32..40
            out.extend_from_slice(&o.position[1].to_le_bytes()); // 40..48
            out.extend_from_slice(&o.velocity[0].to_le_bytes()); // 48..56
            out.extend_from_slice(&o.velocity[1].to_le_bytes()); // 56..64
            out.extend_from_slice(&o.heading.to_le_bytes()); // 64..72
            out.extend_from_slice(&o.energy.to_le_bytes()); // 72..80
            out.extend_from_slice(&o.prev_energy.to_le_bytes()); // 80..88
            out.extend_from_slice(&o.structural_energy.to_le_bytes()); // 88..96
            out.extend_from_slice(&o.generation.to_le_bytes()); // 96..100
            for &x in &o.recurrent {
                out.extend_from_slice(&x.to_le_bytes()); // 100..116
            }
            for &x in &o.expressed_chem {
                out.extend_from_slice(&x.to_le_bytes()); // 116..132
            }
            for &x in &o.genome.base_chem {
                out.extend_from_slice(&x.to_le_bytes()); // 132..148
            }
            for &x in &o.genome.epigenetic_kick {
                out.extend_from_slice(&x.to_le_bytes()); // 148..164
            }
            out.extend_from_slice(&o.genome.base_bud_angle.to_le_bytes()); // 164..168
            out.extend_from_slice(&o.genome.base_valence.to_le_bytes()); // 168..172
            out.extend_from_slice(&o.genome.base_bond_bias.to_le_bytes()); // 172..176
            out.extend_from_slice(&o.genome.base_role_bias[0].to_le_bytes()); // 176..180
            out.extend_from_slice(&o.genome.base_role_bias[1].to_le_bytes()); // 180..184
            out.extend_from_slice(&o.muscle_stretch.to_le_bytes()); // 184..188
            out.extend_from_slice(&o.muscle_bend.to_le_bytes()); // 188..192
            for &r in &o.role {
                out.extend_from_slice(&r.to_le_bytes()); // 192..204
            }
            out.extend_from_slice(&o.bond_desire.to_le_bytes()); // 204..208
            out.extend_from_slice(&o.bond_detach.to_le_bytes()); // 208..212
            out.extend_from_slice(&0_u32.to_le_bytes()); // 212..216 padding
            // 4 bonds x 16 bytes = 64 bytes -> wait: 216 + 48? Let's pack 4 x 12? No, partner_id is u64 (8) + slot (4) + angle (4) = 16!
            // 216 + 64 = 280! Let's fix total stride below cleanly!
            for b in &o.bonds {
                out.extend_from_slice(&b.partner_slot.to_le_bytes());
                out.extend_from_slice(&b.rest_angle.to_le_bytes());
                out.extend_from_slice(&b.partner_id.to_le_bytes());
            }
            for &w in &o.genome.weights_f16 {
                out.extend_from_slice(&w.to_le_bytes());
            }
        }
        out
    }

    /// Restore a [`V5World`] from a Checkpoint v7 (`FLV5CK07`) byte slice (`INV-14`).
    ///
    /// # Errors
    /// Returns [`CoreError`] on truncated, corrupt, or incompatible checkpoints.
    pub fn from_checkpoint_bytes(
        validated: ValidatedConfig,
        bytes: &[u8],
    ) -> Result<Self, CoreError> {
        let bad = |msg: &str| CoreError::StateConflict {
            operation: "V5World::from_checkpoint_bytes",
            detail: msg.to_owned(),
        };
        if bytes.len() < 88 || &bytes[..8] != V5_CKPT_MAGIC {
            return Err(bad("invalid FLV5CK07 magic or truncated header"));
        }
        let rd_u32 = |off: usize| -> Result<u32, CoreError> {
            let s: [u8; 4] = bytes
                .get(off..off + 4)
                .ok_or_else(|| bad("truncated u32"))?
                .try_into()
                .map_err(|_| bad("u32 slice"))?;
            Ok(u32::from_le_bytes(s))
        };
        let rd_u64 = |off: usize| -> Result<u64, CoreError> {
            let s: [u8; 8] = bytes
                .get(off..off + 8)
                .ok_or_else(|| bad("truncated u64"))?
                .try_into()
                .map_err(|_| bad("u64 slice"))?;
            Ok(u64::from_le_bytes(s))
        };
        let rd_f64 = |off: usize| -> Result<f64, CoreError> { Ok(f64::from_bits(rd_u64(off)?)) };
        let rd_f32 = |off: usize| -> Result<f32, CoreError> { Ok(f32::from_bits(rd_u32(off)?)) };

        let ver = rd_u32(8)?;
        if ver != WORLD_V5_CHUNK_VERSION {
            return Err(bad("unsupported v5 checkpoint version"));
        }
        let gx = rd_u32(12)?;
        let gy = rd_u32(16)?;
        let planes = rd_u32(20)?;
        let hidden = rd_u32(24)?;
        let params_per_org = rd_u32(28)? as usize;
        let tick_raw = rd_u64(32)?;
        let next_org_id_raw = rd_u64(40)?;
        let n_orgs = usize::try_from(rd_u64(48)?).map_err(|_| bad("organism count overflow"))?;

        let mut world = Self::new(validated)?;
        if gx != world.field.grid().cells_x()
            || gy != world.field.grid().cells_y()
            || planes != V5_PLANES as u32
            || hidden != world.shape.hidden as u32
            || params_per_org != world.shape.total_params
        {
            return Err(bad("checkpoint geometry or brain shape mismatch"));
        }

        let mut cursor = 88_usize;
        let field_len = world.field.raw_planes().len();
        let field_bytes = field_len
            .checked_mul(4)
            .ok_or_else(|| bad("field byte length overflow"))?;
        let f_slice = bytes
            .get(cursor..cursor + field_bytes)
            .ok_or_else(|| bad("truncated field payload"))?;
        for (dst, &chunk) in world
            .field
            .raw_planes_mut()
            .iter_mut()
            .zip(f_slice.as_chunks::<4>().0.iter())
        {
            let v = f32::from_le_bytes(chunk);
            if !v.is_finite() {
                return Err(bad("non-finite field cell in checkpoint"));
            }
            *dst = v;
        }
        world.field.recount_open_cells();
        cursor += field_bytes;

        let org_stride = 280_usize
            .checked_add(
                params_per_org
                    .checked_mul(2)
                    .ok_or_else(|| bad("param stride overflow"))?,
            )
            .ok_or_else(|| bad("org stride overflow"))?;
        let expected_org_bytes = n_orgs
            .checked_mul(org_stride)
            .ok_or_else(|| bad("organism payload overflow"))?;
        if bytes.len().saturating_sub(cursor) != expected_org_bytes {
            return Err(bad("organism payload byte length mismatch"));
        }

        let mut orgs = Vec::with_capacity(n_orgs);
        for _ in 0..n_orgs {
            let id = OrganismId::new(rd_u64(cursor)?);
            let lineage = LineageId::new(rd_u64(cursor + 8)?);
            let age_ticks = rd_u64(cursor + 16)?;
            let cooldown_until = Tick::new(rd_u64(cursor + 24)?);
            let position = [rd_f64(cursor + 32)?, rd_f64(cursor + 40)?];
            let velocity = [rd_f64(cursor + 48)?, rd_f64(cursor + 56)?];
            let heading = rd_f64(cursor + 64)?;
            let energy = rd_f64(cursor + 72)?;
            let prev_energy = rd_f64(cursor + 80)?;
            let structural_energy = rd_f64(cursor + 88)?;
            let generation = rd_u32(cursor + 96)?;
            if !energy.is_finite()
                || energy <= 0.0
                || !structural_energy.is_finite()
                || structural_energy < 0.0
                || !position[0].is_finite()
                || !position[1].is_finite()
                || !velocity[0].is_finite()
                || !velocity[1].is_finite()
                || !heading.is_finite()
            {
                return Err(bad(
                    "corrupt organism violates INV-01 finiteness or positive energy",
                ));
            }
            let recurrent = [
                rd_f32(cursor + 100)?,
                rd_f32(cursor + 104)?,
                rd_f32(cursor + 108)?,
                rd_f32(cursor + 112)?,
            ];
            let expressed_chem = [
                rd_f32(cursor + 116)?,
                rd_f32(cursor + 120)?,
                rd_f32(cursor + 124)?,
                rd_f32(cursor + 128)?,
            ];
            let base_chem = [
                rd_f32(cursor + 132)?,
                rd_f32(cursor + 136)?,
                rd_f32(cursor + 140)?,
                rd_f32(cursor + 144)?,
            ];
            let epigenetic_kick = [
                rd_f32(cursor + 148)?,
                rd_f32(cursor + 152)?,
                rd_f32(cursor + 156)?,
                rd_f32(cursor + 160)?,
            ];
            let base_bud_angle = rd_f32(cursor + 164)?;
            let base_valence = rd_f32(cursor + 168)?;
            let base_bond_bias = rd_f32(cursor + 172)?;
            let base_role_bias = [rd_f32(cursor + 176)?, rd_f32(cursor + 180)?];
            let muscle_stretch = rd_f32(cursor + 184)?;
            let muscle_bend = rd_f32(cursor + 188)?;
            let role = [
                rd_f32(cursor + 192)?,
                rd_f32(cursor + 196)?,
                rd_f32(cursor + 200)?,
            ];
            let bond_desire = rd_f32(cursor + 204)?;
            let bond_detach = rd_f32(cursor + 208)?;
            let mut bonds = [V5Bond::EMPTY; V5_BONDS_LEN];
            for (k, slot) in bonds.iter_mut().enumerate() {
                let boff = cursor + 216 + k * 16;
                *slot = V5Bond {
                    partner_slot: rd_u32(boff)?,
                    rest_angle: rd_f32(boff + 4)?,
                    partner_id: rd_u64(boff + 8)?,
                };
            }
            let w_off = cursor + 280;
            let w_slice = bytes
                .get(w_off..w_off + params_per_org * 2)
                .ok_or_else(|| bad("truncated f16 weights"))?;
            let mut weights_f16 = Vec::with_capacity(params_per_org);
            for &pair in w_slice.as_chunks::<2>().0 {
                weights_f16.push(u16::from_le_bytes(pair));
            }
            cursor += org_stride;

            orgs.push(V5Organism {
                id,
                lineage,
                generation,
                position,
                velocity,
                heading,
                energy,
                prev_energy,
                structural_energy,
                age_ticks,
                cooldown_until,
                recurrent,
                expressed_chem,
                muscle_stretch,
                muscle_bend,
                role,
                bond_desire,
                bond_detach,
                bonds,
                genome: V5Genome {
                    base_chem,
                    base_bud_angle,
                    base_valence,
                    base_bond_bias,
                    base_role_bias,
                    epigenetic_kick,
                    weights_f16,
                },
            });
        }

        world.replace_state(Tick::new(tick_raw), next_org_id_raw, orgs)?;
        Ok(world)
    }

    /// Encode a self-contained Checkpoint v7 file (`FLV5FILE`) embedding the canonical TOML
    /// configuration plus the full binary `FLV5CK07` state (`INV-14`).
    #[must_use]
    pub fn encode_checkpoint_v7(&self) -> Vec<u8> {
        let toml_str = self.validated.canonical_toml();
        let toml = toml_str.as_bytes();
        let payload = self.to_checkpoint_bytes();
        let mut out = Vec::with_capacity(12 + toml.len() + payload.len());
        out.extend_from_slice(&V5_FILE_MAGIC);
        out.extend_from_slice(&(toml.len() as u32).to_le_bytes());
        out.extend_from_slice(toml);
        out.extend_from_slice(&payload);
        out
    }

    /// Decode a self-contained Checkpoint v7 file (`FLV5FILE`), re-validating its embedded
    /// configuration and restoring the complete state (`INV-14`).
    ///
    /// # Errors
    /// Returns [`CoreError`] on malformed magic, truncated bytes, or invalid config/state.
    pub fn decode_checkpoint_v7(bytes: &[u8]) -> Result<Self, CoreError> {
        let bad = |msg: &str| CoreError::StateConflict {
            operation: "V5World::decode_checkpoint_v7",
            detail: msg.to_owned(),
        };
        if bytes.len() < 12 || bytes[..8] != V5_FILE_MAGIC {
            return Err(bad("invalid FLV5FILE checkpoint magic"));
        }
        let toml_len = u32::from_le_bytes([bytes[8], bytes[9], bytes[10], bytes[11]]) as usize;
        let toml_end = 12_usize
            .checked_add(toml_len)
            .ok_or_else(|| bad("toml length overflow"))?;
        let toml_bytes = bytes
            .get(12..toml_end)
            .ok_or_else(|| bad("truncated embedded TOML"))?;
        let toml_str = std::str::from_utf8(toml_bytes).map_err(|_| bad("non-UTF8 TOML"))?;
        let cfg = flife_core::RunConfig::from_toml(toml_str)?;
        let validated = flife_core::validate(cfg)?;
        let payload = bytes
            .get(toml_end..)
            .ok_or_else(|| bad("missing FLV5CK07 payload"))?;
        Self::from_checkpoint_bytes(validated, payload)
    }

    /// Total conserved organism energy `sum_i (E_i + E_struct_i)`.
    #[must_use]
    pub fn total_organism_energy(&self) -> f64 {
        let mut sum = CompensatedSum::default();
        for o in &self.organisms {
            sum.add(o.energy + o.structural_energy);
        }
        sum.value()
    }
}

#[inline]
fn drag_coeffs(gamma: f64, dt: f64) -> (f64, f64) {
    if gamma > 1e-12 {
        let decay = (-gamma * dt).exp();
        let force = -((-gamma * dt).exp_m1()) / gamma;
        (decay, force)
    } else {
        (1.0, dt)
    }
}

#[inline]
fn wrap_delta(d: f64, span: f64) -> f64 {
    let half = 0.5 * span;
    if d > half {
        d - span
    } else if d < -half {
        d + span
    } else {
        d
    }
}

#[inline]
fn wrap_pi(a: f64) -> f64 {
    (a + PI).rem_euclid(TAU) - PI
}

#[inline]
fn dot4_f32(a: &[f32; 4], b: &[f32; 4]) -> f64 {
    f64::from(a[0]) * f64::from(b[0])
        + f64::from(a[1]) * f64::from(b[1])
        + f64::from(a[2]) * f64::from(b[2])
        + f64::from(a[3]) * f64::from(b[3])
}

#[inline]
fn sigmoid(x: f64) -> f64 {
    1.0 / (1.0 + (-x.clamp(-24.0, 24.0)).exp())
}

fn step_position_v5(
    field: &V5FieldState,
    pos: [f64; 2],
    mut vel: [f64; 2],
    dt: f64,
    restitution: f64,
) -> ([f64; 2], [f64; 2]) {
    let ww = field.grid().world_width();
    let wh = field.grid().world_height();
    let ch = field.grid().cell_height();
    let cand_x = (pos[0] + vel[0] * dt).rem_euclid(ww);
    let cand_y = if field.clamp_y() {
        (pos[1] + vel[1] * dt).clamp(0.5 * ch, wh - 0.5 * ch)
    } else {
        (pos[1] + vel[1] * dt).rem_euclid(wh)
    };
    if !field.is_barrier_pos([cand_x, cand_y]) {
        return ([cand_x, cand_y], vel);
    }
    let mut out_x = pos[0];
    let mut out_y = pos[1];
    if !field.is_barrier_pos([cand_x, pos[1]]) {
        out_x = cand_x;
    } else {
        vel[0] = -vel[0] * restitution;
    }
    if !field.is_barrier_pos([out_x, cand_y]) {
        out_y = cand_y;
    } else {
        vel[1] = -vel[1] * restitution;
    }
    ([out_x, out_y], vel)
}

fn default_residual_budget() -> Result<ResidualBudget, CoreError> {
    ResidualBudget::new(1e-2, 1e-4, 1e-3)
}
