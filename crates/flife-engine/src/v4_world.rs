//! Reference CPU engine for `field-ecology-v4` multicellular biophysics
//! (`INV-01`..`INV-07`, `INV-09`..`INV-15`).
//!
//! Canonical scalar oracle matching the Apple Silicon Metal (`flife-backend-metal`)
//! and NVIDIA RTX 4090 CUDA (`cuda/flife_cuda_v4.cu`) backends 1:1:
//! 1. **Phase 1 — Uniform Periodic Spatial Hash:** Bins live organisms into cells
//!    of width `>= R_adh` (deterministic ascending-`id` order, cap `MAX_BIN_CELLS`).
//! 2. **Phase 2 — Fused Pairwise Biophysics & Quadrant Contact Sensing (Pass 1):**
//!    Pure read of immutable tick-`n` state computing Hertzian hard-core repulsion,
//!    selective homotypic/heterotypic cadherin adhesion modulated by Nissen PCP
//!    apical-basal wedge polarity, Kelvin-Voigt internal tissue viscosity, active
//!    Newton's-3rd-law actomyosin contraction & tangential crawling shear, clamped
//!    PCP torque, 4-quadrant contact & kin/non-kin sensors, gap-junction bioelectric
//!    neighbor `h_nbr`, donor-capped `gap_scale[i]`, and victim-capped `prey_scale[i]`.
//! 3. **Phase 3 — Lean `28 -> H -> 16` + `E_reg[4x4]` F16 Neural Inference:**
//!    Evaluates every organism's independent F16 recurrent controller and updates
//!    bioelectric state `h'` and epigenetically expressed 4D chemistry `c_eff(h')`.
//! 4. **Phase 4 — Exact Two-Pass Conservative Exchange & Settlement (Pass 2):**
//!    Two-pass `INV-04` conserved field uptake with autotroph-vs-armor/bite tradeoffs,
//!    two-pass `INV-03` donor-capped gap-junction ATP transfer (`Transfer::Trophallaxis`),
//!    two-pass `INV-03` victim-capped contact phagocytosis + detritus (`Transfer::LyticRelease`),
//!    basal/senescence/armor/bite maintenance, viscoelastic Stokesian motion with
//!    ATP-paid active work, paid scent secretion, Hippo-YAP crowding-gated oriented
//!    mitosis (`INV-06`, `INV-11`, `INV-12`), and corpse recycling.
//! 5. **Phase 5 — Conserved Field Transport, Drifting Blooms & Ledger Closure:**
//!    5-plane conserved diffusion+decay (`INV-02`), 2-plane scent diffusion+decay,
//!    `C.17` drifting patchy blooms, and strict `INV-03` `TickLedger` closure.

use std::collections::BTreeSet;
use std::f64::consts::TAU;

use flife_core::canonical::{Sha256Digest, Sha256Stream};
use flife_core::clock::{Tick, TimeStep};
use flife_core::ids::{IdSequence, LineageId, OrganismId};
use flife_core::ledger::{
    CompensatedSum, EnergyBudget, EnergyLedger, Flow, Holdings, ResidualBudget, Transfer,
};
use flife_core::model::{
    FIELD_ECOLOGY_V4_CHEMISTRY_ONLY, FIELD_ECOLOGY_V4_FIXED_CONTROLLER,
    FIELD_ECOLOGY_V4_FRESH_OFFSPRING, V4_ACTION_WIDTH, V4_RECURRENT_WIDTH, V4_SENSOR_WIDTH,
};
use flife_core::numerics::{exp_neg, expm1_neg};
use flife_core::rng::{Address, Lane, LaneKind, SemanticRng, Stream, half_open_unit};
use flife_core::v4::{V4Config, WORLD_V4_CHUNK_VERSION};
use flife_core::{CoreError, RunConfig, ValidatedConfig, validate};
use flife_field::footprint::BufferLimits;
use flife_field::invariants::ConeTolerance;
use flife_field::v4::{V4_ENERGY_PLANE, V4_FIRST_MOMENT_PLANE, V4_MOMENT_COUNT, V4FieldState};
pub use flife_genome::v4_mutation::{V4Genome, founder_v4_genome, mutate_v4_genome};
pub use flife_neural::v4_abi::{V4BrainShape, eval_v4_brain, express_epigenetic_chem};

/// Magic prefix for sealed `field-ecology-v4` multicellular checkpoints (`v6`).
pub const V4_CHECKPOINT_MAGIC: [u8; 8] = *b"FLV4CK06";

/// Deterministic per-bin neighbor safety cap (identical across CPU, Metal, and CUDA).
pub const V4_MAX_BIN_CELLS: usize = 48;

/// Model control/ablation variant selected by `config.model`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum V4ModelVariant {
    /// Full evolving `field-ecology-v4`.
    Full,
    /// Zeroed raw neural outputs (`field-ecology-v4-chemistry-only`).
    ChemistryOnly,
    /// Founder-drawn newborn genomes (`field-ecology-v4-fresh-offspring`).
    FreshOffspring,
    /// Fixed neural weights with evolving traits (`field-ecology-v4-fixed-controller`).
    FixedController,
}

impl V4ModelVariant {
    /// Parse variant from canonical model string.
    #[must_use]
    pub fn from_model(model: &str) -> Self {
        match model {
            FIELD_ECOLOGY_V4_CHEMISTRY_ONLY => Self::ChemistryOnly,
            FIELD_ECOLOGY_V4_FRESH_OFFSPRING => Self::FreshOffspring,
            FIELD_ECOLOGY_V4_FIXED_CONTROLLER => Self::FixedController,
            _ => Self::Full,
        }
    }
}

/// Authoritative committed state of one live `field-ecology-v4` cell.
#[derive(Debug, Clone, PartialEq)]
pub struct V4Organism {
    /// Monotonic, never-reused stable organism identity (`INV-07`).
    pub id: OrganismId,
    /// Founding lineage identifier (preserved across mitosis).
    pub lineage: LineageId,
    /// Continuous torus/chamber position `[x, y]`.
    pub position: [f64; 2],
    /// Continuous velocity `[vx, vy]`.
    pub velocity: [f64; 2],
    /// Apical/forward body-frame orientation `theta in [0, 2*pi)`.
    pub heading: f64,
    /// Strictly positive committed internal energy `E > 0` (`INV-01`).
    pub energy: f64,
    /// Previous tick energy (for exact `dE/dt` sensor).
    pub prev_energy: f64,
    /// Integer age in ticks (`INV-11`).
    pub age_ticks: u64,
    /// Earliest tick at which next mitosis may be attempted.
    pub cooldown_until: Tick,
    /// Recurrent bioelectric/epigenetic internal state `h in [-1, 1]^4`.
    pub recurrent: [f32; V4_RECURRENT_WIDTH as usize],
    /// Epigenetically expressed unit 4D cadherin/chemistry vector `c_eff(h)` on `S^3`.
    pub expressed_chem: [f32; V4_MOMENT_COUNT],
    /// Held adhesion expression `g_adh in [0, 1]` (immutable during Pass 1).
    pub adhesion: f32,
    /// Held actomyosin contractile command `u_con in [-1, 1]`.
    pub contractile: f32,
    /// Held tangential crawling shear command `u_sh in [-1, 1]`.
    pub shear_crawl: f32,
    /// Held physical membrane armor `m in [0, 1]`.
    pub armor: f32,
    /// Held contact phagocytosis / bite activity `p in [0, 1]`.
    pub bite: f32,
    /// Held apical-basal polarity strength `alpha_pol in [0, 1]`.
    pub polarity_strength: f32,
    /// Held spontaneous wedge curvature `beta in [-max_wedge, max_wedge]`.
    pub wedge: f32,
    /// Last tick's weighted physical neighbor contact count (for metrics & Hippo-YAP).
    pub contact_count: f32,
    /// Heritable genome.
    pub genome: V4Genome,
}

/// Per-tick telemetry & conservation summary for `field-ecology-v4`.
#[derive(Debug, Clone, Copy, Default)]
pub struct V4TickMetrics {
    /// Committed tick after step.
    pub tick: u64,
    /// Live cell count.
    pub population: usize,
    /// Committed births during this tick.
    pub births: u64,
    /// Deaths during this tick.
    pub deaths: u64,
    /// Births refused by population capacity ceiling (`INV-12`).
    pub refused_births: u64,
    /// Total conserved field energy `sum_c e_c`.
    pub field_energy: f64,
    /// Total organism internal energy `sum_i E_i`.
    pub organism_energy: f64,
    /// Absolute `INV-03` ledger residual for this tick.
    pub ledger_residual: f64,
    /// Total ATP transferred across gap junctions this tick.
    pub gap_energy_flow: f64,
    /// Total energy extracted by direct contact predation this tick.
    pub predation_energy_flow: f64,
    /// Total signaling dissipation (`Flow::Signaling`) this tick.
    pub signaling_flow: f64,
    /// Mean weighted contact count per cell (`> 1.5` indicates cohesive tissues).
    pub mean_contacts: f64,
    /// Fraction of cells currently in adhesive contact (`contact_count >= 0.5`).
    pub cluster_fraction: f64,
    /// Mean expressed adhesion across live cells.
    pub mean_adhesion: f64,
    /// Mean expressed membrane armor across live cells.
    pub mean_armor: f64,
    /// Mean expressed contact predation bite across live cells.
    pub mean_bite: f64,
    /// Mean speed across live cells (`world_units / s`).
    pub mean_speed: f64,
    /// Mean Euclidean divergence `||c_eff - c_base||_2` (clonal differentiation metric).
    pub epigenetic_divergence: f64,
    /// Distinct founding lineages surviving.
    pub distinct_lineages: usize,
}

#[derive(Debug, Clone, Copy, Default)]
struct Pass1CellOut {
    f_mech: [f64; 2],
    torque_passive: f64,
    gap_demand: f64,
    gap_scale: f64,
    prey_demand: f64,
    prey_scale: f64,
    dens_quad: [f64; 4],
    kin_quad: [f64; 4],
    nonkin_front: f64,
    nonkin_any: f64,
    h_nbr_sum: [f64; 4],
    h_nbr_w: f64,
    nbr_e_sum: f64,
    contact_count: f64,
}

#[derive(Debug, Clone, Copy, Default)]
struct SpatialHash {
    bx: usize,
    by: usize,
    inv_bw: f64,
    inv_bh: f64,
}

impl SpatialHash {
    fn new(ww: f64, wh: f64, cutoff: f64) -> Self {
        let r = cutoff.max(0.25);
        let bx = ((ww / r).floor() as usize).max(3);
        let by = ((wh / r).floor() as usize).max(3);
        Self {
            bx,
            by,
            inv_bw: (bx as f64) / ww,
            inv_bh: (by as f64) / wh,
        }
    }

    #[inline]
    fn bin_coords(&self, pos: [f64; 2]) -> (usize, usize) {
        let ix = ((pos[0] * self.inv_bw).floor() as isize).rem_euclid(self.bx as isize) as usize;
        let iy = ((pos[1] * self.inv_bh).floor() as isize).rem_euclid(self.by as isize) as usize;
        (ix, iy)
    }

    #[inline]
    fn bin_index(&self, ix: usize, iy: usize) -> usize {
        iy * self.bx + ix
    }
}

/// Authoritative CPU simulation engine for `field-ecology-v4` multicellular biophysics.
pub struct V4World {
    validated: ValidatedConfig,
    v4: V4Config,
    variant: V4ModelVariant,
    shape: V4BrainShape,
    dt: TimeStep,
    tick: Tick,
    next_org_id: IdSequence<OrganismId>,
    field: V4FieldState,
    organisms: Vec<V4Organism>,
    ledger: EnergyLedger,
    last_metrics: V4TickMetrics,
    // Reusable scratch buffers (zero per-tick heap thrashing)
    bin_counts: Vec<u32>,
    bin_offsets: Vec<usize>,
    bin_cursor: Vec<usize>,
    bin_sorted: Vec<usize>,
    pass1: Vec<Pass1CellOut>,
    cell_density: Vec<f32>,
    cell_demand: Vec<f64>,
    org_u_req: Vec<f64>,
    org_cell: Vec<usize>,
}

impl V4World {
    /// Construct a fresh seeded `field-ecology-v4` multicellular biosphere.
    ///
    /// # Errors
    /// Returns [`CoreError`] on invalid config, field allocation failure, or ledger init error.
    pub fn new(validated: ValidatedConfig) -> Result<Self, CoreError> {
        let mut world = Self::new_empty_shell(validated)?;
        let cfg = world.validated.config().clone();
        let init_count = cfg.population.initial_count as usize;
        let init_e = cfg.population.initial_energy;
        let ww = world.field.grid().world_width();
        let wh = world.field.grid().world_height();
        let blooms = world.field.blooms().to_vec();
        let bloom_r = world.v4.ambient.bloom_radius;
        let rng = SemanticRng::new(cfg.seed);
        let pos_lane = Lane::new(0, LaneKind::Affinity, 1)?;

        world.organisms.reserve(init_count);
        for idx in 0..init_count {
            let id = world.next_org_id.issue()?;
            let lineage = LineageId::new(id.get());
            let genome = founder_v4_genome(cfg.seed, id, world.shape, &world.v4)?;

            // Place 75% of founders near nutrient blooms (when blooms active) and 25%
            // across open ocean; never inside a solid barrier cell.
            let mut pos = [0.5 * ww, 0.5 * wh];
            for attempt in 0_u64..32 {
                let w = rng.block(Address {
                    stream: Stream::Founders,
                    entity: id.get(),
                    ordinal: attempt,
                    lane: pos_lane,
                    draw: 0,
                });
                let cand = if !blooms.is_empty() && (idx % 4) != 3 {
                    let b = &blooms[idx % blooms.len()];
                    let ang = half_open_unit(w[0]) * TAU;
                    let rad = half_open_unit(w[1]).sqrt() * (2.2 * bloom_r);
                    [
                        (b.origin[0] + rad * ang.cos()).rem_euclid(ww),
                        (b.origin[1] + rad * ang.sin()).rem_euclid(wh),
                    ]
                } else {
                    [half_open_unit(w[0]) * ww, half_open_unit(w[1]) * wh]
                };
                if !world.field.is_solid_position(cand) {
                    pos = cand;
                    break;
                }
            }
            let h_word = rng.block(Address {
                stream: Stream::Founders,
                entity: id.get(),
                ordinal: 99,
                lane: pos_lane,
                draw: 0,
            });
            let heading = half_open_unit(h_word[0]) * TAU;
            let expressed = genome.base_chem;
            let adh = genome.base_adhesion;
            let pol = genome.base_polarity;
            let wdg = genome.base_wedge;

            world.organisms.push(V4Organism {
                id,
                lineage,
                position: pos,
                velocity: [0.0, 0.0],
                heading,
                energy: init_e,
                prev_energy: init_e,
                age_ticks: 0,
                cooldown_until: Tick::new(0),
                recurrent: [0.0; V4_RECURRENT_WIDTH as usize],
                expressed_chem: expressed,
                adhesion: adh,
                contractile: 0.0,
                shear_crawl: 0.0,
                armor: 0.20,
                bite: 0.20,
                polarity_strength: pol,
                wedge: wdg,
                contact_count: 0.0,
                genome,
            });
        }

        world.reseed_ledger_from_current_state()?;
        Ok(world)
    }

    /// Allocate an empty world shell without generating founders (used by checkpoint decode).
    fn new_empty_shell(validated: ValidatedConfig) -> Result<Self, CoreError> {
        let cfg = validated.config();
        let v4 = cfg.v4.clone().ok_or_else(|| {
            CoreError::InvalidConfig(vec![flife_core::ConfigIssue {
                path: "v4".to_owned(),
                problem: "V4World requires a field-ecology-v4 configuration".to_owned(),
            }])
        })?;
        let variant = V4ModelVariant::from_model(&cfg.model);
        let h = cfg.controller.hidden_widths.first().copied().unwrap_or(16);
        let shape = V4BrainShape::new(h)?;
        let dt = TimeStep::new(cfg.world.tick_numerator, cfg.world.tick_denominator)?;
        let field = V4FieldState::from_validated(&validated, BufferLimits::host())?;
        let n_cells = field.cell_count();
        let initial_holdings = Holdings::new(field.conserved_energy_total(), 0.0)?;
        let ledger = EnergyLedger::new(initial_holdings, default_residual_budget()?);

        Ok(Self {
            validated,
            v4,
            variant,
            shape,
            dt,
            tick: Tick::new(0),
            next_org_id: IdSequence::<OrganismId>::starting_at(1),
            field,
            organisms: Vec::new(),
            ledger,
            last_metrics: V4TickMetrics::default(),
            bin_counts: Vec::new(),
            bin_offsets: Vec::new(),
            bin_cursor: Vec::new(),
            bin_sorted: Vec::new(),
            pass1: Vec::new(),
            cell_density: vec![0.0_f32; n_cells],
            cell_demand: vec![0.0_f64; n_cells],
            org_u_req: Vec::new(),
            org_cell: Vec::new(),
        })
    }

    fn reseed_ledger_from_current_state(&mut self) -> Result<(), CoreError> {
        let holdings = Holdings::new(
            self.field.conserved_energy_total(),
            self.organism_energy_total(),
        )?;
        self.ledger = EnergyLedger::new(holdings, default_residual_budget()?);
        self.last_metrics = V4TickMetrics {
            tick: self.tick.get(),
            population: self.organisms.len(),
            field_energy: holdings.field(),
            organism_energy: holdings.organisms(),
            ..V4TickMetrics::default()
        };
        Ok(())
    }

    /// Validated run configuration.
    #[must_use]
    pub const fn config(&self) -> &ValidatedConfig {
        &self.validated
    }

    /// Active `[v4]` biophysics config.
    #[must_use]
    pub const fn v4_config(&self) -> &V4Config {
        &self.v4
    }

    /// Brain shape (`28 -> H -> 16` + `E_reg[4x4]`).
    #[must_use]
    pub const fn shape(&self) -> V4BrainShape {
        self.shape
    }

    /// Current committed tick.
    #[must_use]
    pub const fn tick(&self) -> Tick {
        self.tick
    }

    /// Simulation time step.
    #[must_use]
    pub const fn dt(&self) -> TimeStep {
        self.dt
    }

    /// Next monotonic organism ID to be issued.
    #[must_use]
    pub const fn next_org_id_raw(&self) -> u64 {
        match self.next_org_id.next_raw() {
            Some(v) => v,
            None => u64::MAX,
        }
    }

    /// Read-only field reference.
    #[must_use]
    pub const fn field(&self) -> &V4FieldState {
        &self.field
    }

    /// Mutable field reference (for tests & GPU sync).
    pub fn field_mut(&mut self) -> &mut V4FieldState {
        &mut self.field
    }

    /// Committed live organisms.
    #[must_use]
    pub fn organisms(&self) -> &[V4Organism] {
        &self.organisms
    }

    /// Mutable live organisms (for unit tests & GPU checkpoint hydration).
    pub fn organisms_mut(&mut self) -> &mut Vec<V4Organism> {
        &mut self.organisms
    }

    /// Replace organisms directly and re-open ledger (used by unit tests and backend sync).
    ///
    /// # Errors
    /// Returns [`CoreError`] if ledger re-open fails.
    pub fn replace_state(
        &mut self,
        tick: Tick,
        next_org_id: u64,
        organisms: Vec<V4Organism>,
    ) -> Result<(), CoreError> {
        self.tick = tick;
        self.next_org_id = IdSequence::<OrganismId>::starting_at(next_org_id.max(1));
        self.organisms = organisms;
        self.field.refresh_open_cell_count();
        self.reseed_ledger_from_current_state()
    }

    /// Most recent tick telemetry summary.
    #[must_use]
    pub const fn last_metrics(&self) -> V4TickMetrics {
        self.last_metrics
    }

    /// Neumaier-compensated sum of organism internal energies.
    #[must_use]
    pub fn organism_energy_total(&self) -> f64 {
        let mut sum = CompensatedSum::default();
        for o in &self.organisms {
            sum.add(o.energy);
        }
        sum.value()
    }

    /// Deterministic state digest across tick, field, and live organisms.
    #[must_use]
    pub fn state_digest(&self) -> Sha256Digest {
        let mut h = Sha256Stream::new();
        h.update(&self.tick.get().to_le_bytes());
        h.update(&(self.organisms.len() as u64).to_le_bytes());
        for &v in self.field.raw_planes() {
            h.update(&v.to_bits().to_le_bytes());
        }
        for o in &self.organisms {
            h.update(&o.id.get().to_le_bytes());
            h.update(&o.position[0].to_bits().to_le_bytes());
            h.update(&o.position[1].to_bits().to_le_bytes());
            h.update(&o.energy.to_bits().to_le_bytes());
        }
        h.finish()
    }

    /// Advance the world by one exact, energy-conserving tick.
    ///
    /// # Errors
    /// Returns [`CoreError`] on invariant violation, numerical fault, or ledger failure.
    #[expect(
        clippy::too_many_lines,
        reason = "single sequential 5-phase oracle keeps CPU/Metal/CUDA correspondence auditable"
    )]
    pub fn step(&mut self) -> Result<V4TickMetrics, CoreError> {
        let cfg = self.validated.config().clone();
        let dt_s = self.dt.seconds_per_tick();
        let grid = *self.field.grid();
        let ww = grid.world_width();
        let wh = grid.world_height();
        let n_cells = self.field.cell_count();
        let n_orgs = self.organisms.len();

        let d0 = 2.0 * self.v4.mechanics.cell_radius;
        let d_jkr = 0.80 * d0;
        let r_adh = self.v4.adhesion.range_diameters * d0;
        let r_adh2 = r_adh * r_adh;
        let r_bite = self.v4.trophics.bite_range_diameters * d0;
        let inv_r_adh = 1.0 / r_adh.max(1e-9);
        let inv_r_adh2 = inv_r_adh * inv_r_adh;
        let inv_d0 = 1.0 / d0.max(1e-9);
        let inv_adh_span = 1.0 / (r_adh - d_jkr).max(1e-9);
        let inv_r_bite = 1.0 / r_bite.max(1e-9);

        let holdings_before = Holdings::new(
            self.field.conserved_energy_total(),
            self.organism_energy_total(),
        )?;
        let mut tick_ledger = self.ledger.open(self.tick, holdings_before)?;

        // ------------------------------------------------------------------
        // Phase 1: Uniform periodic spatial hash (deterministic ascending id)
        // ------------------------------------------------------------------
        let shash = SpatialHash::new(ww, wh, r_adh);
        let n_bins = shash.bx * shash.by;
        self.bin_counts.resize(n_bins, 0);
        self.bin_counts.fill(0);
        for o in &self.organisms {
            let (ix, iy) = shash.bin_coords(o.position);
            self.bin_counts[shash.bin_index(ix, iy)] += 1;
        }
        self.bin_offsets.resize(n_bins + 1, 0);
        self.bin_offsets[0] = 0;
        for b in 0..n_bins {
            self.bin_offsets[b + 1] = self.bin_offsets[b] + self.bin_counts[b] as usize;
        }
        self.bin_cursor.resize(n_bins, 0);
        self.bin_cursor.copy_from_slice(&self.bin_offsets[..n_bins]);
        self.bin_sorted.resize(n_orgs, 0);
        for (i, o) in self.organisms.iter().enumerate() {
            let (ix, iy) = shash.bin_coords(o.position);
            let b = shash.bin_index(ix, iy);
            let pos = self.bin_cursor[b];
            self.bin_sorted[pos] = i;
            self.bin_cursor[b] = pos + 1;
        }
        // Sort each bin by ascending OrganismId for strict determinism (INV-11)
        for b in 0..n_bins {
            let start = self.bin_offsets[b];
            let end = self.bin_offsets[b + 1];
            if end - start > 1 {
                self.bin_sorted[start..end].sort_unstable_by_key(|&idx| self.organisms[idx].id);
            }
        }

        // ------------------------------------------------------------------
        // Phase 2: Fused Pairwise Biophysics & Quadrant Contact Sensing (Pass 1)
        // ------------------------------------------------------------------
        self.pass1.resize(n_orgs, Pass1CellOut::default());
        let mech = &self.v4.mechanics;
        let adh = &self.v4.adhesion;
        let gap = &self.v4.gap_junctions;
        let troph = &self.v4.trophics;
        let tau_cad = adh.cadherin_threshold;
        let inv_one_minus_tau = 1.0 / (1.0 - tau_cad).max(1e-6);

        for i in 0..n_orgs {
            let oi = &self.organisms[i];
            let (bix, biy) = shash.bin_coords(oi.position);
            let px_i = oi.heading.cos();
            let py_i = oi.heading.sin();
            let perp_x_i = -py_i;
            let perp_y_i = px_i;

            let mut out = Pass1CellOut::default();

            for dy_b in -1_isize..=1 {
                let nby = (biy as isize + dy_b).rem_euclid(shash.by as isize) as usize;
                for dx_b in -1_isize..=1 {
                    let nbx = (bix as isize + dx_b).rem_euclid(shash.bx as isize) as usize;
                    let b = shash.bin_index(nbx, nby);
                    let start = self.bin_offsets[b];
                    let end = self.bin_offsets[b + 1].min(start + V4_MAX_BIN_CELLS);
                    for &j in &self.bin_sorted[start..end] {
                        if j == i {
                            continue;
                        }
                        let oj = &self.organisms[j];
                        let dx = wrap_delta(oj.position[0] - oi.position[0], ww);
                        let dy = wrap_delta(oj.position[1] - oi.position[1], wh);
                        let d2 = dx * dx + dy * dy;
                        if d2 >= r_adh2 {
                            continue;
                        }
                        let d = d2.sqrt();
                        let (rx, ry) = if d > 1e-6 {
                            (dx / d, dy / d)
                        } else if oi.id < oj.id {
                            (1.0, 0.0)
                        } else {
                            (-1.0, 0.0)
                        };
                        let w_d = 1.0 - d * inv_r_adh;
                        let s_act = (1.0 - d2 * inv_r_adh2).max(0.0);

                        // Symmetric clonal-ECM + differential-cadherin affinity A_ij:
                        // `q_mhc` keeps epigenetically differentiated sibling tissues of
                        // the same clone bonded while `q_diff` sorts layers (Steinberg DAH).
                        let q_mhc = dot4_f32(&oi.genome.base_chem, &oj.genome.base_chem);
                        let q_homo = dot4_f32(&oi.expressed_chem, &oj.expressed_chem);
                        let q_het = f64::from(oi.expressed_chem[0])
                            * f64::from(oj.expressed_chem[1])
                            + f64::from(oi.expressed_chem[1]) * f64::from(oj.expressed_chem[0])
                            + f64::from(oi.expressed_chem[2]) * f64::from(oj.expressed_chem[3])
                            + f64::from(oi.expressed_chem[3]) * f64::from(oj.expressed_chem[2]);
                        let eta_het = 0.5
                            * (f64::from(oi.genome.hetero_affinity)
                                + f64::from(oj.genome.hetero_affinity));
                        let q_diff = (1.0 - eta_het) * q_homo + eta_het * q_het;
                        let q_cad = 0.62 * q_mhc + 0.38 * q_diff;
                        let cad_match = ((q_cad - tau_cad) * inv_one_minus_tau).clamp(0.0, 1.0);
                        let a_ij = if adh.enabled {
                            (f64::from(oi.adhesion) * f64::from(oj.adhesion))
                                .max(0.0)
                                .sqrt()
                                * cad_match
                        } else {
                            0.0
                        };

                        // Apical-basal PCP lateral+wedge factor S_wedge (symmetric!)
                        let px_j = oj.heading.cos();
                        let py_j = oj.heading.sin();
                        let alpha_ij = (f64::from(oi.polarity_strength)
                            * f64::from(oj.polarity_strength))
                        .max(0.0)
                        .sqrt();
                        let bar_beta = 0.5 * (f64::from(oi.wedge) + f64::from(oj.wedge));
                        let p_dot = px_i * px_j + py_i * py_j;
                        let ri = px_i * rx + py_i * ry;
                        let rj = px_j * rx + py_j * ry;
                        let s_wedge = if adh.pcp_enabled {
                            let guard = (2.0 * p_dot).clamp(0.0, 1.0);
                            let raw = (p_dot - ri * rj + bar_beta * (ri - rj))
                                / (1.0 + bar_beta * bar_beta);
                            guard * raw.clamp(0.0, 1.0)
                        } else {
                            1.0
                        };
                        let a_eff_ij = a_ij * ((1.0 - 0.76 * alpha_ij) + 0.76 * alpha_ij * s_wedge);

                        // 1) Ruelle-stable nonlinear hard-core steric incompressibility (d < d0)
                        let mut f_radial = 0.0_f64;
                        if d < d0 && mech.hard_core_stiffness > 0.0 {
                            let x = d * inv_d0;
                            f_radial -= mech.hard_core_stiffness * (1.0 - x) / x.max(0.25);
                        }
                        // 2) Short-range JKR selective cadherin + PCP adhesion (d in (0.80*d0, R_adh))
                        if d > d_jkr && a_eff_ij > 0.0 && adh.stiffness > 0.0 {
                            let u = ((d - d_jkr) * inv_adh_span).clamp(0.0, 1.0);
                            let s_u = 4.0 * u * (1.0 - u);
                            f_radial += adh.stiffness * a_eff_ij * s_u;
                        }

                        // 3) Active Newton's-3rd-law actomyosin contraction/extension
                        if a_ij > 0.0 && mech.contractile_gain > 0.0 {
                            let u_con =
                                0.5 * (f64::from(oi.contractile) + f64::from(oj.contractile));
                            f_radial += mech.contractile_gain * u_con * a_ij * s_act;
                        }
                        out.f_mech[0] += f_radial * rx;
                        out.f_mech[1] += f_radial * ry;

                        // 4) Active Newton's-3rd-law tangential crawling / shear intercalation
                        if a_ij > 0.0 && mech.shear_crawl_gain > 0.0 {
                            let tx = -ry;
                            let ty = rx;
                            let sh_i = f64::from(oi.shear_crawl) * (px_i * tx + py_i * ty);
                            let sh_j = f64::from(oj.shear_crawl) * (px_j * tx + py_j * ty);
                            let f_sh = mech.shear_crawl_gain * a_ij * s_act * (sh_i - sh_j);
                            out.f_mech[0] += f_sh * tx;
                            out.f_mech[1] += f_sh * ty;
                        }

                        // 5) Kelvin-Voigt internal tissue viscosity (exact Newton's 3rd law!)
                        if a_ij > 0.0 && mech.viscous_coupling > 0.0 {
                            let vc = mech.viscous_coupling * a_ij * s_act;
                            out.f_mech[0] += vc * (oj.velocity[0] - oi.velocity[0]);
                            out.f_mech[1] += vc * (oj.velocity[1] - oi.velocity[1]);
                        }

                        // 6) Deterministic PCP alignment & wedge curvature torque
                        if adh.enabled && adh.pcp_enabled && a_ij > 0.0 && adh.pcp_torque_rate > 0.0
                        {
                            let cross_p = px_i * py_j - py_i * px_j;
                            let ri_perp = perp_x_i * rx + perp_y_i * ry;
                            out.torque_passive += alpha_ij
                                * a_ij
                                * s_act
                                * (cross_p - ri * ri_perp + bar_beta * ri_perp);
                        }

                        // 7) Gap-junction outgoing ATP demand (pure passive Fickian E_i > E_j)
                        if gap.enabled && a_ij > 0.0 && oi.energy > oj.energy {
                            out.gap_demand += gap.conductance_per_second
                                * a_ij
                                * s_act
                                * (oi.energy - oj.energy)
                                * dt_s;
                        }

                        // 8) Contact predation victim demand (d < R_bite, genetic MHC mismatch > delta_min)
                        let mismatch = (0.5 * (1.0 - q_mhc)).clamp(0.0, 1.0);
                        if troph.predation_enabled
                            && d < r_bite
                            && mismatch > troph.kin_mismatch_threshold
                        {
                            let b_want = troph.bite_rate_per_second
                                * f64::from(oj.bite)
                                * (mismatch - troph.kin_mismatch_threshold)
                                * (1.0 - troph.armor_damage_reduction * f64::from(oi.armor))
                                * (1.0 - d * inv_r_bite)
                                * dt_s;
                            out.prey_demand += b_want.max(0.0);
                        }

                        // 9) 4-Quadrant body-frame contact & bioelectric neighbor sensors
                        let f_par = rx * px_i + ry * py_i;
                        let f_perp = rx * perp_x_i + ry * perp_y_i;
                        let q_f = f_par.max(0.0);
                        let q_b = (-f_par).max(0.0);
                        let q_l = f_perp.max(0.0);
                        let q_r = (-f_perp).max(0.0);
                        out.dens_quad[0] += q_f * w_d;
                        out.dens_quad[1] += q_b * w_d;
                        out.dens_quad[2] += q_l * w_d;
                        out.dens_quad[3] += q_r * w_d;
                        if a_ij > 0.0 {
                            let kw = a_ij * w_d;
                            out.kin_quad[0] += q_f * kw;
                            out.kin_quad[1] += q_b * kw;
                            out.kin_quad[2] += q_l * kw;
                            out.kin_quad[3] += q_r * kw;
                            for k in 0..4 {
                                out.h_nbr_sum[k] += a_ij * f64::from(oj.recurrent[k]);
                            }
                            out.nbr_e_sum += a_ij * oj.energy;
                            out.h_nbr_w += a_ij;
                        }
                        let nk = (mismatch - troph.kin_mismatch_threshold).max(0.0) * w_d;
                        out.nonkin_front += q_f * nk;
                        out.nonkin_any += nk;
                        out.contact_count += w_d;
                    }
                }
            }

            // Exact donor cap for gap junctions, then cap predation against remaining energy
            // so `gap_out + pred_out <= oi.energy` ALWAYS holds (zero overdraft!).
            out.gap_scale = if out.gap_demand > 1e-12 {
                ((gap.max_transfer_fraction * oi.energy) / out.gap_demand).min(1.0)
            } else {
                0.0
            };
            let e_after_gap = (oi.energy - out.gap_scale * out.gap_demand).max(0.0);
            out.prey_scale = if out.prey_demand > 1e-12 {
                (e_after_gap / out.prey_demand).min(1.0)
            } else {
                0.0
            };

            self.pass1[i] = out;
        }

        // ------------------------------------------------------------------
        // Phase 3a: Two-pass conserved field uptake (`INV-04`)
        // ------------------------------------------------------------------
        self.cell_density.fill(0.0);
        self.cell_demand.fill(0.0);
        self.org_u_req.resize(n_orgs, 0.0);
        self.org_cell.resize(n_orgs, 0);

        let u_max = cfg.chemistry.uptake_capacity_per_second;
        let k_u = cfg.chemistry.uptake_half_saturation_density.max(1e-6);
        let energy_slice = self.field.energy();

        for (i, o) in self.organisms.iter().enumerate() {
            let c = self.field.cell_of_position(o.position);
            self.org_cell[i] = c;
            self.cell_density[c] += 1.0;
            let e_c = f64::from(energy_slice[c]);
            if e_c > 0.0 && !self.field.is_solid(c) {
                let arm_f =
                    (1.0 - troph.armor_uptake_penalty * f64::from(o.armor)).clamp(0.05, 1.0);
                let bite_f = (1.0 - troph.bite_uptake_penalty * f64::from(o.bite)).clamp(0.05, 1.0);
                let req = u_max * arm_f * bite_f * (e_c / (e_c + k_u)) * dt_s;
                self.org_u_req[i] = req;
                self.cell_demand[c] += req;
            } else {
                self.org_u_req[i] = 0.0;
            }
        }

        // Debit exact F32 amounts from `field` once per cell and record exact cell scale
        let mut cell_grant_ratio = vec![0.0_f64; n_cells];
        let mut cell_z_dir = vec![[0.0_f64; V4_MOMENT_COUNT]; n_cells];
        {
            let planes = self.field.raw_planes_mut();
            for c in 0..n_cells {
                let dem = self.cell_demand[c];
                if dem <= 0.0 {
                    continue;
                }
                let e_old_f32 = planes[V4_ENERGY_PLANE * n_cells + c];
                let e_old = f64::from(e_old_f32);
                if e_old <= 0.0 {
                    continue;
                }
                for k in 0..V4_MOMENT_COUNT {
                    let mk = f64::from(planes[(V4_FIRST_MOMENT_PLANE + k) * n_cells + c]);
                    cell_z_dir[c][k] = mk / e_old;
                }
                let want_debit = dem.min(e_old);
                let e_new_f32 = (e_old_f32 - want_debit as f32).max(0.0);
                let actual_debit = f64::from(e_old_f32) - f64::from(e_new_f32);
                if actual_debit <= 0.0 {
                    continue;
                }
                planes[V4_ENERGY_PLANE * n_cells + c] = e_new_f32;
                let keep_ratio = f64::from(e_new_f32) / e_old;
                for k in 0..V4_MOMENT_COUNT {
                    let idx = (V4_FIRST_MOMENT_PLANE + k) * n_cells + c;
                    planes[idx] = (f64::from(planes[idx]) * keep_ratio) as f32;
                }
                cell_grant_ratio[c] = actual_debit / dem;
            }
        }

        // ------------------------------------------------------------------
        // Phase 3b & 4: Pass 2 Gather + Neural Inference + Settlement
        // ------------------------------------------------------------------
        let mut next_field = self.field.clone();
        let mut next_orgs: Vec<V4Organism> = Vec::with_capacity(n_orgs + 64);
        let mut births = 0_u64;
        let mut deaths = 0_u64;
        let mut refused_births = 0_u64;
        let mut gap_flow_sum = CompensatedSum::default();
        let mut pred_flow_sum = CompensatedSum::default();
        let mut sig_flow_sum = CompensatedSum::default();

        let max_pop = cfg.population.maximum_count as usize;
        let mut live_proj = n_orgs;
        let e_scale = cfg.sensors.internal_energy_scale.max(1e-6);
        let drag = mech.drag_per_second.max(0.0);
        let drag_decay = if drag > 0.0 {
            exp_neg(drag * dt_s).unwrap_or(0.0)
        } else {
            1.0
        };
        let force_coeff = if drag > 1e-12 {
            expm1_neg(drag * dt_s).unwrap_or(1.0) / drag
        } else {
            dt_s
        };
        let rng = SemanticRng::new(cfg.seed);
        let birth_lane = Lane::new(0, LaneKind::Topology, 0)?;
        let cooldown_ticks = ((cfg.reproduction.cooldown_seconds / dt_s).round().max(0.0)) as u64;
        let max_wedge = adh.max_wedge;
        let epi = &self.v4.epigenetics;
        let morph = &self.v4.morphogens;

        for i in 0..n_orgs {
            let oi = &self.organisms[i];
            let p1 = self.pass1[i];
            let c = self.org_cell[i];
            let px_i = oi.heading.cos();
            let py_i = oi.heading.sin();
            let perp_x_i = -py_i;
            let perp_y_i = px_i;

            // Exact Pass-2 gather of incoming gap-junction ATP & contact predation gain
            let mut gap_in = 0.0_f64;
            let mut pred_in = 0.0_f64;
            if gap.enabled || troph.predation_enabled {
                let (bix, biy) = shash.bin_coords(oi.position);
                for dy_b in -1_isize..=1 {
                    let nby = (biy as isize + dy_b).rem_euclid(shash.by as isize) as usize;
                    for dx_b in -1_isize..=1 {
                        let nbx = (bix as isize + dx_b).rem_euclid(shash.bx as isize) as usize;
                        let b = shash.bin_index(nbx, nby);
                        let start = self.bin_offsets[b];
                        let end = self.bin_offsets[b + 1].min(start + V4_MAX_BIN_CELLS);
                        for &j in &self.bin_sorted[start..end] {
                            if j == i {
                                continue;
                            }
                            let oj = &self.organisms[j];
                            let dx = wrap_delta(oj.position[0] - oi.position[0], ww);
                            let dy = wrap_delta(oj.position[1] - oi.position[1], wh);
                            let d2 = dx * dx + dy * dy;
                            if d2 >= r_adh2 {
                                continue;
                            }
                            let d = d2.sqrt();
                            let s_act = (1.0 - d2 * inv_r_adh2).max(0.0);
                            let q_homo = dot4_f32(&oi.expressed_chem, &oj.expressed_chem);

                            if gap.enabled && oj.energy > oi.energy {
                                let p1j = self.pass1[j];
                                if p1j.gap_scale > 0.0 {
                                    let q_mhc =
                                        dot4_f32(&oi.genome.base_chem, &oj.genome.base_chem);
                                    let q_het = f64::from(oi.expressed_chem[0])
                                        * f64::from(oj.expressed_chem[1])
                                        + f64::from(oi.expressed_chem[1])
                                            * f64::from(oj.expressed_chem[0])
                                        + f64::from(oi.expressed_chem[2])
                                            * f64::from(oj.expressed_chem[3])
                                        + f64::from(oi.expressed_chem[3])
                                            * f64::from(oj.expressed_chem[2]);
                                    let eta_het = 0.5
                                        * (f64::from(oi.genome.hetero_affinity)
                                            + f64::from(oj.genome.hetero_affinity));
                                    let q_diff = (1.0 - eta_het) * q_homo + eta_het * q_het;
                                    let q_cad = 0.62 * q_mhc + 0.38 * q_diff;
                                    let cad_match =
                                        ((q_cad - tau_cad) * inv_one_minus_tau).clamp(0.0, 1.0);
                                    let a_ij = if adh.enabled {
                                        (f64::from(oi.adhesion) * f64::from(oj.adhesion))
                                            .max(0.0)
                                            .sqrt()
                                            * cad_match
                                    } else {
                                        0.0
                                    };
                                    if a_ij > 0.0 {
                                        let j_want = gap.conductance_per_second
                                            * a_ij
                                            * s_act
                                            * (oj.energy - oi.energy)
                                            * dt_s;
                                        gap_in += (1.0 - gap.conduction_loss_fraction)
                                            * p1j.gap_scale
                                            * j_want;
                                    }
                                }
                            }

                            if troph.predation_enabled && d < r_bite {
                                let p1j = self.pass1[j];
                                if p1j.prey_scale > 0.0 {
                                    let q_mhc =
                                        dot4_f32(&oi.genome.base_chem, &oj.genome.base_chem);
                                    let mismatch = (0.5 * (1.0 - q_mhc)).clamp(0.0, 1.0);
                                    if mismatch > troph.kin_mismatch_threshold {
                                        let b_want = troph.bite_rate_per_second
                                            * f64::from(oi.bite)
                                            * (mismatch - troph.kin_mismatch_threshold)
                                            * (1.0
                                                - troph.armor_damage_reduction
                                                    * f64::from(oj.armor))
                                            * (1.0 - d * inv_r_bite)
                                            * dt_s;
                                        pred_in += troph.predation_efficiency
                                            * p1j.prey_scale
                                            * b_want.max(0.0);
                                    }
                                }
                            }
                        }
                    }
                }
            }

            // Record exact conservative gap-junction & predation transfers on outgoing side
            let gap_out = p1.gap_scale * p1.gap_demand;
            if gap_out > 0.0 {
                let credited = (gap_out * (1.0 - gap.conduction_loss_fraction)).min(gap_out);
                tick_ledger.transfer(Transfer::Trophallaxis, gap_out, credited)?;
                gap_flow_sum.add(credited);
            }
            let pred_out = p1.prey_scale * p1.prey_demand;
            if pred_out > 0.0 {
                let det_want = troph.detritus_fraction * pred_out;
                let dir_f64 = [
                    f64::from(oi.expressed_chem[0]),
                    f64::from(oi.expressed_chem[1]),
                    f64::from(oi.expressed_chem[2]),
                    f64::from(oi.expressed_chem[3]),
                ];
                let det_cred = next_field.deposit_conserved_cic(oi.position, det_want, &dir_f64);
                let pred_cred = (troph.predation_efficiency * pred_out + det_cred).min(pred_out);
                tick_ledger.transfer(Transfer::LyticRelease, pred_out, pred_cred)?;
                pred_flow_sum.add(troph.predation_efficiency * pred_out);
            }

            // Uptake assimilation from cell `c`
            let u_grant = self.org_u_req[i] * cell_grant_ratio[c];
            let mut u_gain = 0.0_f64;
            let mut chem_match = 0.0_f64;
            if u_grant > 0.0 {
                for k in 0..V4_MOMENT_COUNT {
                    chem_match += f64::from(oi.expressed_chem[k]) * cell_z_dir[c][k];
                }
                let eff = (0.55 + 0.35 * chem_match).clamp(0.15, 0.90);
                u_gain = (u_grant * eff).min(u_grant);
                tick_ledger.transfer(Transfer::Uptake, u_grant, u_gain)?;
            }

            // Build 28 body-frame SO(2)-equivariant inputs & evaluate 28 -> H -> 16 brain
            let sample = self.field.sample_local_and_grad(oi.position);
            let grad_q_par = sample.grad_energy[0] * px_i + sample.grad_energy[1] * py_i;
            let grad_q_perp = sample.grad_energy[0] * perp_x_i + sample.grad_energy[1] * perp_y_i;
            let grad_m_par = sample.grad_morph0[0] * px_i + sample.grad_morph0[1] * py_i;
            let grad_m_perp = sample.grad_morph0[0] * perp_x_i + sample.grad_morph0[1] * perp_y_i;
            let sen_s = troph.senescence_scale_seconds.max(1.0);
            let age_s = (oi.age_ticks as f64) * dt_s;
            let inv_hn = 1.0 / (p1.h_nbr_w + 0.1);
            let nbr_e_mean = if p1.h_nbr_w > 1e-6 {
                p1.nbr_e_sum / p1.h_nbr_w
            } else {
                oi.energy
            };
            let sc = gap.signal_coupling;

            let inputs: [f32; V4_SENSOR_WIDTH as usize] = [
                // [0..4] intrinsic physiology
                (oi.energy / (oi.energy + e_scale)) as f32,
                ((oi.energy - oi.prev_energy) / (dt_s * 2.0)).tanh() as f32,
                (age_s / (age_s + sen_s)) as f32,
                (p1.contact_count / 4.0).tanh() as f32,
                // [4..8] own bioelectric state h
                oi.recurrent[0],
                oi.recurrent[1],
                oi.recurrent[2],
                oi.recurrent[3],
                // [8..12] local field & energy gradient in body frame
                (sample.energy / 1.5).tanh() as f32,
                (grad_q_par * 8.0).tanh() as f32,
                (grad_q_perp * 8.0).tanh() as f32,
                chem_match.clamp(-1.0, 1.0) as f32,
                // [12..16] 4-quadrant contact density (exposed skin vs core vs tip!)
                p1.dens_quad[0].tanh() as f32,
                p1.dens_quad[1].tanh() as f32,
                p1.dens_quad[2].tanh() as f32,
                p1.dens_quad[3].tanh() as f32,
                // [16..20] 4-quadrant kin balance & non-kin prey/predator contact
                (p1.kin_quad[0] - p1.kin_quad[1]).tanh() as f32,
                (p1.kin_quad[2] - p1.kin_quad[3]).tanh() as f32,
                (p1.nonkin_front * 2.0).tanh() as f32,
                p1.nonkin_any.tanh() as f32,
                // [20..24] gap-junction bioelectric neighbor state h_nbr
                (sc * p1.h_nbr_sum[0] * inv_hn).tanh() as f32,
                (sc * p1.h_nbr_sum[1] * inv_hn).tanh() as f32,
                (sc * p1.h_nbr_sum[2] * inv_hn).tanh() as f32,
                (sc * p1.h_nbr_sum[3] * inv_hn).tanh() as f32,
                // [24..28] scent morphogen & neighbor energy delta
                sample.morph0.tanh() as f32,
                (grad_m_par * 8.0).tanh() as f32,
                (grad_m_perp * 8.0).tanh() as f32,
                ((nbr_e_mean - oi.energy) / e_scale).tanh() as f32,
            ];

            let raw_out = if self.variant == V4ModelVariant::ChemistryOnly {
                [0.0_f32; V4_ACTION_WIDTH as usize]
            } else {
                eval_v4_brain(&inputs, &oi.genome.weights_f16, self.shape)
            };

            // Decode the 16 linear outputs cleanly
            let thrust_fwd = f64::from(raw_out[0]).tanh();
            let thrust_lat = f64::from(raw_out[1]).tanh();
            let turn_cmd = f64::from(raw_out[2]).tanh();
            let next_adh =
                sigmoid(f64::from(raw_out[3]) + logit(f64::from(oi.genome.base_adhesion))) as f32;
            let next_con = f64::from(raw_out[4]).tanh() as f32;
            let next_shear = f64::from(raw_out[5]).tanh() as f32;
            let next_armor = sigmoid(f64::from(raw_out[6]) - 0.65) as f32;
            let next_bite = sigmoid(f64::from(raw_out[7]) - 0.65) as f32;
            let next_pol =
                sigmoid(f64::from(raw_out[8]) + logit(f64::from(oi.genome.base_polarity))) as f32;
            let base_w_norm =
                (f64::from(oi.genome.base_wedge) / max_wedge.max(1e-6)).clamp(-0.95, 0.95);
            let next_wedge =
                (max_wedge * (f64::from(raw_out[9]) + base_w_norm.atanh()).tanh()) as f32;
            let repro_gate = sigmoid(f64::from(raw_out[10]) + 0.5);
            let bud_angle_rel = std::f64::consts::PI * f64::from(raw_out[11]).tanh();

            let mut next_h = oi.recurrent;
            if epi.enabled {
                let lr = epi.state_update_rate as f32;
                let gap_mix = if gap.enabled && p1.h_nbr_w > 1e-6 {
                    (0.28 * (p1.h_nbr_w / (p1.h_nbr_w + 1.0))) as f32
                } else {
                    0.0
                };
                for k in 0..4 {
                    let h_base = if gap_mix > 0.0 {
                        let h_nbr = (p1.h_nbr_sum[k] / p1.h_nbr_w) as f32;
                        next_h[k] + gap_mix * (h_nbr - next_h[k])
                    } else {
                        next_h[k]
                    };
                    let target = raw_out[12 + k].tanh();
                    next_h[k] = ((1.0 - lr) * h_base + lr * target).clamp(-1.0, 1.0);
                }
            }
            let next_c_eff = if epi.enabled {
                express_epigenetic_chem(
                    &oi.genome.base_chem,
                    &next_h,
                    &oi.genome.weights_f16[self.shape.off_ereg..],
                    epi.modulation_strength as f32,
                )
            } else {
                oi.genome.base_chem
            };

            // Open single-spend EnergyBudget (INV-05)
            let start_e = (oi.energy - gap_out - pred_out).max(0.0) + u_gain + gap_in + pred_in;
            let mut budget = EnergyBudget::new(start_e)?;

            // 1) Basal (with tight-junction osmotic membrane sealing) + Gompertz senescence
            //    + armor + bite + neural maintenance
            let sen_mult = if troph.senescence_scale_seconds > 0.0 {
                let r = age_s / troph.senescence_scale_seconds;
                1.0 + (r * r).min(troph.senescence_max_multiplier)
            } else {
                1.0
            };
            let seal_mult = 0.12 + 0.88 * (-1.15 * p1.h_nbr_w).exp();
            let arm_f64 = f64::from(next_armor);
            let bite_f64 = f64::from(next_bite);
            let maint_req = dt_s
                * (cfg.costs.basal_energy_per_second * seal_mult * sen_mult
                    + troph.armor_maintenance_per_second * arm_f64 * arm_f64
                    + troph.bite_maintenance_per_second * bite_f64 * bite_f64)
                + cfg.costs.neural_energy_per_parameter_evaluation
                    * (self.shape.total_params as f64);
            if maint_req > 0.0 {
                let pay = budget.pay(maint_req)?;
                if pay.paid > 0.0 {
                    tick_ledger.record(Flow::Maintenance, pay.paid)?;
                }
            }

            // 2) Paid active motion & viscoelastic integration
            let mut new_pos = oi.position;
            let mut new_vel = oi.velocity;
            let mut new_heading = oi.heading;
            if !budget.is_exhausted() {
                let effort_sq = thrust_fwd * thrust_fwd
                    + thrust_lat * thrust_lat
                    + 0.35 * f64::from(next_con * next_con)
                    + 0.35 * f64::from(next_shear * next_shear);
                let work_req = mech.active_work_cost * effort_sq * dt_s;
                let mut afford_scale = 1.0_f64;
                if work_req > 0.0 {
                    let avail = budget.remaining();
                    if work_req > avail {
                        afford_scale = (avail / work_req).max(0.0).sqrt();
                    }
                    let pay = budget.pay(work_req)?;
                    if pay.paid > 0.0 {
                        tick_ledger.record(Flow::MotionCost, pay.paid)?;
                    }
                }
                let ax_act = afford_scale
                    * mech.max_acceleration
                    * (thrust_fwd * px_i + mech.lateral_thrust_ratio * thrust_lat * perp_x_i);
                let ay_act = afford_scale
                    * mech.max_acceleration
                    * (thrust_fwd * py_i + mech.lateral_thrust_ratio * thrust_lat * perp_y_i);

                let mut vx = drag_decay * oi.velocity[0] + force_coeff * (ax_act + p1.f_mech[0]);
                let mut vy = drag_decay * oi.velocity[1] + force_coeff * (ay_act + p1.f_mech[1]);
                let spd = vx.hypot(vy);
                if spd > mech.max_speed && spd > 0.0 {
                    let s = mech.max_speed / spd;
                    vx *= s;
                    vy *= s;
                }
                let dtheta_passive =
                    (adh.pcp_torque_rate * p1.torque_passive * dt_s).clamp(-0.25, 0.25);
                let dtheta_act = afford_scale * mech.turn_rate_limit * turn_cmd * dt_s;
                new_heading = (oi.heading + dtheta_passive + dtheta_act).rem_euclid(TAU);

                let (sp, sv) = step_position_with_barriers(
                    &self.field,
                    oi.position,
                    [vx, vy],
                    dt_s,
                    self.v4.environment.wall_restitution,
                );
                new_pos = sp;
                new_vel = sv;
            }

            // 3) Paid scent morphogen secretion driven by bioelectric state h[0], h[1]
            if !budget.is_exhausted() && morph.enabled && morph.secretion_rate > 0.0 {
                for (ch, &hk) in next_h.iter().take(2).enumerate() {
                    if budget.is_exhausted() {
                        break;
                    }
                    if hk > 0.25 {
                        let frac = f64::from((hk - 0.25) / 0.75);
                        let mass_req = frac * morph.secretion_rate * dt_s;
                        let cost_req = mass_req * morph.secretion_cost;
                        if cost_req > 0.0 {
                            let pay = budget.pay(cost_req)?;
                            if pay.paid > 0.0 {
                                tick_ledger.record(Flow::Signaling, pay.paid)?;
                                sig_flow_sum.add(pay.paid);
                                let actual_mass = mass_req * (pay.paid / cost_req);
                                next_field.deposit_morphogen_cic(ch, new_pos, actual_mass);
                            }
                        } else {
                            next_field.deposit_morphogen_cic(ch, new_pos, mass_req);
                        }
                    }
                }
            }

            // 4) Hippo-YAP contact-inhibited oriented mitosis (INV-06, INV-11, INV-12)
            let mut next_cooldown = oi.cooldown_until;
            let hippo = (1.0 - p1.contact_count / epi.hippo_crowding_limit).clamp(0.0, 1.0);
            if !budget.is_exhausted()
                && self.tick >= oi.cooldown_until
                && budget.remaining() >= cfg.reproduction.minimum_parent_energy_before_attempt
                && hippo > 0.0
                && repro_gate > 0.0
            {
                let rate = cfg.reproduction.maximum_attempt_rate_per_second * repro_gate * hippo;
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
                        let avail_after = budget.remaining() - cfg.costs.birth_energy;
                        let child_e = avail_after * 0.48;
                        let parent_after = avail_after - child_e;
                        if avail_after > 0.0
                            && child_e >= cfg.reproduction.minimum_child_energy
                            && parent_after >= cfg.reproduction.minimum_parent_energy_after_split
                        {
                            let child_id = self.next_org_id.issue()?;
                            let child_genome = match self.variant {
                                V4ModelVariant::FreshOffspring => {
                                    founder_v4_genome(cfg.seed, child_id, self.shape, &self.v4)?
                                }
                                V4ModelVariant::FixedController => mutate_v4_genome(
                                    cfg.seed,
                                    oi.id,
                                    self.tick.get(),
                                    &oi.genome,
                                    &self.v4,
                                    true,
                                )?,
                                V4ModelVariant::Full | V4ModelVariant::ChemistryOnly => {
                                    mutate_v4_genome(
                                        cfg.seed,
                                        oi.id,
                                        self.tick.get(),
                                        &oi.genome,
                                        &self.v4,
                                        false,
                                    )?
                                }
                            };

                            let total_debit = cfg.costs.birth_energy + child_e;
                            let pay = budget.pay(total_debit)?;
                            let actual_child_e = child_e.min(pay.paid);
                            tick_ledger.transfer(
                                Transfer::ChildEndowment,
                                pay.paid,
                                actual_child_e,
                            )?;

                            let bud_ang = if epi.oriented_budding {
                                new_heading + bud_angle_rel
                            } else {
                                half_open_unit(b_words[1]) * TAU
                            };
                            let r_bud = epi.budding_offset_diameters * d0;
                            let cand_pos = [
                                (new_pos[0] + r_bud * bud_ang.cos()).rem_euclid(ww),
                                (new_pos[1] + r_bud * bud_ang.sin()).rem_euclid(wh),
                            ];
                            let child_pos = if self.field.is_solid_position(cand_pos) {
                                new_pos
                            } else {
                                cand_pos
                            };

                            // Asymmetric developmental epigenetic kick on daughter h
                            let mut child_h = next_h;
                            if epi.enabled {
                                let k_mag = epi.asymmetric_division_kick as f32;
                                for k in 0..4 {
                                    child_h[k] = (next_h[k]
                                        + k_mag * child_genome.epigenetic_kick[k])
                                        .clamp(-1.0, 1.0);
                                }
                            }
                            let child_c_eff = if epi.enabled {
                                express_epigenetic_chem(
                                    &child_genome.base_chem,
                                    &child_h,
                                    &child_genome.weights_f16[self.shape.off_ereg..],
                                    epi.modulation_strength as f32,
                                )
                            } else {
                                child_genome.base_chem
                            };

                            let next_cd = Tick::new(self.tick.get().saturating_add(cooldown_ticks));
                            next_cooldown = next_cd;

                            next_orgs.push(V4Organism {
                                id: child_id,
                                lineage: oi.lineage,
                                position: child_pos,
                                velocity: new_vel,
                                heading: new_heading,
                                energy: actual_child_e,
                                prev_energy: actual_child_e,
                                age_ticks: 0,
                                cooldown_until: next_cd,
                                recurrent: child_h,
                                expressed_chem: child_c_eff,
                                adhesion: child_genome.base_adhesion,
                                contractile: 0.0,
                                shear_crawl: 0.0,
                                armor: next_armor,
                                bite: next_bite,
                                polarity_strength: child_genome.base_polarity,
                                wedge: child_genome.base_wedge,
                                contact_count: p1.contact_count as f32,
                                genome: child_genome,
                            });
                            births += 1;
                            live_proj += 1;
                        }
                    }
                }
            }

            // 5) Exhaustion & corpse recycling (`INV-01`: zero-energy cell never survives!)
            let rem = budget.remaining();
            if rem <= 1e-12 {
                deaths += 1;
                if rem > 0.0 {
                    let rec_want = rem * cfg.death.residual_energy_recycle_fraction;
                    let dir_f64 = [
                        f64::from(next_c_eff[0]),
                        f64::from(next_c_eff[1]),
                        f64::from(next_c_eff[2]),
                        f64::from(next_c_eff[3]),
                    ];
                    let cred = next_field
                        .deposit_conserved_cic(new_pos, rec_want, &dir_f64)
                        .min(rem);
                    tick_ledger.transfer(Transfer::Recycling, rem, cred)?;
                }
            } else {
                next_orgs.push(V4Organism {
                    id: oi.id,
                    lineage: oi.lineage,
                    position: new_pos,
                    velocity: new_vel,
                    heading: new_heading,
                    energy: rem,
                    prev_energy: oi.energy,
                    age_ticks: oi.age_ticks.saturating_add(1),
                    cooldown_until: next_cooldown,
                    recurrent: next_h,
                    expressed_chem: next_c_eff,
                    adhesion: next_adh,
                    contractile: next_con,
                    shear_crawl: next_shear,
                    armor: next_armor,
                    bite: next_bite,
                    polarity_strength: next_pol,
                    wedge: next_wedge,
                    contact_count: p1.contact_count as f32,
                    genome: oi.genome.clone(),
                });
            }
        }

        // ------------------------------------------------------------------
        // Phase 5: Field Diffusion, Decay, Drifting Blooms & Ledger Closure
        // ------------------------------------------------------------------
        let decay_loss = next_field.step_transport(
            self.dt,
            cfg.world.diffusion,
            cfg.world.decay_per_second,
            &self.v4.morphogens,
        )?;
        if decay_loss > 0.0 {
            tick_ledger.record(Flow::Decay, decay_loss)?;
        }

        let injected = next_field.inject_ambient_blooms(
            self.tick,
            self.dt,
            &self.v4.ambient,
            &self.cell_density,
        );
        if injected > 0.0 {
            tick_ledger.record(Flow::SourcePower, injected)?;
        }

        next_field.check_invariants(ConeTolerance::new(1e-4, 1e-4)?)?;

        let mut org_e_after = CompensatedSum::default();
        let mut contacts_sum = 0.0_f64;
        let mut clustered = 0_usize;
        let mut adh_sum = 0.0_f64;
        let mut arm_sum = 0.0_f64;
        let mut bite_sum = 0.0_f64;
        let mut spd_sum = 0.0_f64;
        let mut epi_div_sum = 0.0_f64;
        let mut lineages = BTreeSet::new();
        for o in &next_orgs {
            org_e_after.add(o.energy);
            let cc = f64::from(o.contact_count);
            contacts_sum += cc;
            if cc >= 0.5 {
                clustered += 1;
            }
            adh_sum += f64::from(o.adhesion);
            arm_sum += f64::from(o.armor);
            bite_sum += f64::from(o.bite);
            spd_sum += o.velocity[0].hypot(o.velocity[1]);
            let mut d2 = 0.0_f64;
            for k in 0..V4_MOMENT_COUNT {
                let dk = f64::from(o.expressed_chem[k]) - f64::from(o.genome.base_chem[k]);
                d2 += dk * dk;
            }
            epi_div_sum += d2.sqrt();
            lineages.insert(o.lineage.get());
        }

        let holdings_after =
            Holdings::new(next_field.conserved_energy_total(), org_e_after.value())?;
        let closure = tick_ledger.close(holdings_after)?;
        let ledger_residual = closure.residual().abs();
        self.ledger.commit(&closure)?;

        // Atomic publication (`C.8`)
        self.field = next_field;
        self.organisms = next_orgs;
        self.tick = self.tick.next()?;

        let inv_n = if self.organisms.is_empty() {
            0.0
        } else {
            1.0 / (self.organisms.len() as f64)
        };
        let metrics = V4TickMetrics {
            tick: self.tick.get(),
            population: self.organisms.len(),
            births,
            deaths,
            refused_births,
            field_energy: holdings_after.field(),
            organism_energy: holdings_after.organisms(),
            ledger_residual,
            gap_energy_flow: gap_flow_sum.value(),
            predation_energy_flow: pred_flow_sum.value(),
            signaling_flow: sig_flow_sum.value(),
            mean_contacts: contacts_sum * inv_n,
            cluster_fraction: (clustered as f64) * inv_n,
            mean_adhesion: adh_sum * inv_n,
            mean_armor: arm_sum * inv_n,
            mean_bite: bite_sum * inv_n,
            mean_speed: spd_sum * inv_n,
            epigenetic_divergence: epi_div_sum * inv_n,
            distinct_lineages: lineages.len(),
        };
        self.last_metrics = metrics;
        Ok(metrics)
    }

    /// Encode this world into a compact, self-contained Checkpoint v6 (`FLV4CK06`).
    #[must_use]
    pub fn encode_checkpoint_v6(&self) -> Vec<u8> {
        let toml_str = self.validated.canonical_toml();
        let toml = toml_str.as_bytes();
        let grid = self.field.grid();
        let field_f32 = self.field.raw_planes();
        let org_fixed_bytes = 32 + 56 + 64 + 16 + 32; // 200 bytes fixed + 2 * total_params
        let org_stride = org_fixed_bytes + self.shape.total_params * 2;
        let total_cap = 60 + toml.len() + field_f32.len() * 4 + self.organisms.len() * org_stride;
        let mut out = Vec::with_capacity(total_cap);

        // 60-byte fixed header
        out.extend_from_slice(&V4_CHECKPOINT_MAGIC);
        out.extend_from_slice(&WORLD_V4_CHUNK_VERSION.to_le_bytes());
        out.extend_from_slice(&self.validated.config().seed.to_le_bytes());
        out.extend_from_slice(&self.tick.get().to_le_bytes());
        out.extend_from_slice(&self.next_org_id_raw().to_le_bytes());
        out.extend_from_slice(&(self.shape.hidden as u32).to_le_bytes());
        out.extend_from_slice(&(self.shape.total_params as u32).to_le_bytes());
        out.extend_from_slice(&(self.organisms.len() as u32).to_le_bytes());
        out.extend_from_slice(&grid.cells_x().to_le_bytes());
        out.extend_from_slice(&grid.cells_y().to_le_bytes());
        out.extend_from_slice(&(toml.len() as u32).to_le_bytes());

        // Canonical config TOML
        out.extend_from_slice(toml);

        // 8-plane F32 field
        for &v in field_f32 {
            out.extend_from_slice(&v.to_bits().to_le_bytes());
        }

        // Fixed-stride organisms
        for o in &self.organisms {
            out.extend_from_slice(&o.id.get().to_le_bytes());
            out.extend_from_slice(&o.lineage.get().to_le_bytes());
            out.extend_from_slice(&o.age_ticks.to_le_bytes());
            out.extend_from_slice(&o.cooldown_until.get().to_le_bytes());
            out.extend_from_slice(&o.position[0].to_bits().to_le_bytes());
            out.extend_from_slice(&o.position[1].to_bits().to_le_bytes());
            out.extend_from_slice(&o.velocity[0].to_bits().to_le_bytes());
            out.extend_from_slice(&o.velocity[1].to_bits().to_le_bytes());
            out.extend_from_slice(&o.heading.to_bits().to_le_bytes());
            out.extend_from_slice(&o.energy.to_bits().to_le_bytes());
            out.extend_from_slice(&o.prev_energy.to_bits().to_le_bytes());
            for &v in &o.recurrent {
                out.extend_from_slice(&v.to_bits().to_le_bytes());
            }
            for &v in &o.expressed_chem {
                out.extend_from_slice(&v.to_bits().to_le_bytes());
            }
            for &v in &o.genome.base_chem {
                out.extend_from_slice(&v.to_bits().to_le_bytes());
            }
            for &v in &o.genome.epigenetic_kick {
                out.extend_from_slice(&v.to_bits().to_le_bytes());
            }
            for v in [
                o.genome.hetero_affinity,
                o.genome.base_polarity,
                o.genome.base_wedge,
                o.genome.base_adhesion,
            ] {
                out.extend_from_slice(&v.to_bits().to_le_bytes());
            }
            for v in [
                o.adhesion,
                o.contractile,
                o.shear_crawl,
                o.armor,
                o.bite,
                o.polarity_strength,
                o.wedge,
                o.contact_count,
            ] {
                out.extend_from_slice(&v.to_bits().to_le_bytes());
            }
            for &w in &o.genome.weights_f16 {
                out.extend_from_slice(&w.to_le_bytes());
            }
        }
        out
    }

    /// Decode a Checkpoint v6 (`FLV4CK06`) byte buffer with strict bounds & `INV-01` checks.
    ///
    /// # Errors
    /// Returns [`CoreError::IncompatibleCheckpoint`] if malformed, truncated, or invalid.
    pub fn decode_checkpoint_v6(bytes: &[u8]) -> Result<Self, CoreError> {
        let bad = |msg: &str| CoreError::IncompatibleCheckpoint {
            reason: msg.to_owned(),
        };
        if bytes.len() < 60 || bytes[..8] != V4_CHECKPOINT_MAGIC {
            return Err(bad("invalid v4 checkpoint magic (expected FLV4CK06)"));
        }
        let rd_u32 = |off: usize| -> Result<u32, CoreError> {
            let s = bytes
                .get(off..off + 4)
                .ok_or_else(|| bad("truncated u32"))?;
            Ok(u32::from_le_bytes([s[0], s[1], s[2], s[3]]))
        };
        let rd_u64 = |off: usize| -> Result<u64, CoreError> {
            let s = bytes
                .get(off..off + 8)
                .ok_or_else(|| bad("truncated u64"))?;
            Ok(u64::from_le_bytes([
                s[0], s[1], s[2], s[3], s[4], s[5], s[6], s[7],
            ]))
        };

        let ver = rd_u32(8)?;
        if ver != WORLD_V4_CHUNK_VERSION {
            return Err(bad("unsupported v4 checkpoint version"));
        }
        let _seed = rd_u64(12)?;
        let tick_raw = rd_u64(20)?;
        let next_org_id_raw = rd_u64(28)?;
        let hidden = rd_u32(36)?;
        let params_per_org = rd_u32(40)? as usize;
        let n_orgs = rd_u32(44)? as usize;
        let gw = rd_u32(48)?;
        let gh = rd_u32(52)?;
        let toml_len = rd_u32(56)? as usize;

        let mut cursor = 60_usize;
        let toml_bytes = bytes
            .get(cursor..cursor + toml_len)
            .ok_or_else(|| bad("truncated config TOML"))?;
        cursor += toml_len;
        let toml_str = std::str::from_utf8(toml_bytes).map_err(|_| bad("non-UTF8 config TOML"))?;
        let cfg = RunConfig::from_toml(toml_str)?;
        let validated = validate(cfg)?;
        let mut world = Self::new_empty_shell(validated)?;

        if world.field.grid().cells_x() != gw || world.field.grid().cells_y() != gh {
            return Err(bad(
                "checkpoint grid dimensions do not match embedded config",
            ));
        }
        if world.shape.hidden != hidden as usize || world.shape.total_params != params_per_org {
            return Err(bad("checkpoint brain shape does not match embedded config"));
        }

        let field_elems = world.field.raw_planes().len();
        let field_bytes = field_elems
            .checked_mul(4)
            .ok_or_else(|| bad("field byte size overflow"))?;
        let field_slice = bytes
            .get(cursor..cursor + field_bytes)
            .ok_or_else(|| bad("truncated field planes"))?;
        cursor += field_bytes;
        for (dst, &chunk) in world
            .field
            .raw_planes_mut()
            .iter_mut()
            .zip(field_slice.as_chunks::<4>().0.iter())
        {
            *dst = f32::from_bits(u32::from_le_bytes(chunk));
        }
        world.field.refresh_open_cell_count();
        world
            .field
            .check_invariants(ConeTolerance::new(1e-4, 1e-4)?)?;

        // Exact byte-length validation BEFORE Vec::with_capacity (prevents corrupt-header OOM)
        let org_stride = 200_usize
            .checked_add(
                params_per_org
                    .checked_mul(2)
                    .ok_or_else(|| bad("param stride overflow"))?,
            )
            .ok_or_else(|| bad("org stride overflow"))?;
        let expected_org_bytes = n_orgs
            .checked_mul(org_stride)
            .ok_or_else(|| bad("organism payload size overflow"))?;
        if bytes.len().saturating_sub(cursor) != expected_org_bytes {
            return Err(bad("organism payload byte length mismatch"));
        }

        let rd_f64 = |off: usize| -> Result<f64, CoreError> { Ok(f64::from_bits(rd_u64(off)?)) };
        let rd_f32 = |off: usize| -> Result<f32, CoreError> { Ok(f32::from_bits(rd_u32(off)?)) };

        let mut orgs = Vec::with_capacity(n_orgs);
        for _ in 0..n_orgs {
            let id_raw = rd_u64(cursor)?;
            let id = OrganismId::new(id_raw);
            let lineage = LineageId::new(rd_u64(cursor + 8)?);
            let age_ticks = rd_u64(cursor + 16)?;
            let cooldown_until = Tick::new(rd_u64(cursor + 24)?);
            let position = [rd_f64(cursor + 32)?, rd_f64(cursor + 40)?];
            let velocity = [rd_f64(cursor + 48)?, rd_f64(cursor + 56)?];
            let heading = rd_f64(cursor + 64)?;
            let energy = rd_f64(cursor + 72)?;
            let prev_energy = rd_f64(cursor + 80)?;
            if !energy.is_finite()
                || energy <= 0.0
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
                rd_f32(cursor + 88)?,
                rd_f32(cursor + 92)?,
                rd_f32(cursor + 96)?,
                rd_f32(cursor + 100)?,
            ];
            let expressed_chem = [
                rd_f32(cursor + 104)?,
                rd_f32(cursor + 108)?,
                rd_f32(cursor + 112)?,
                rd_f32(cursor + 116)?,
            ];
            let base_chem = [
                rd_f32(cursor + 120)?,
                rd_f32(cursor + 124)?,
                rd_f32(cursor + 128)?,
                rd_f32(cursor + 132)?,
            ];
            let epigenetic_kick = [
                rd_f32(cursor + 136)?,
                rd_f32(cursor + 140)?,
                rd_f32(cursor + 144)?,
                rd_f32(cursor + 148)?,
            ];
            let hetero_affinity = rd_f32(cursor + 152)?;
            let base_polarity = rd_f32(cursor + 156)?;
            let base_wedge = rd_f32(cursor + 160)?;
            let base_adhesion = rd_f32(cursor + 164)?;
            let adhesion = rd_f32(cursor + 168)?;
            let contractile = rd_f32(cursor + 172)?;
            let shear_crawl = rd_f32(cursor + 176)?;
            let armor = rd_f32(cursor + 180)?;
            let bite = rd_f32(cursor + 184)?;
            let polarity_strength = rd_f32(cursor + 188)?;
            let wedge = rd_f32(cursor + 192)?;
            let contact_count = rd_f32(cursor + 196)?;

            let w_off = cursor + 200;
            let w_slice = bytes
                .get(w_off..w_off + params_per_org * 2)
                .ok_or_else(|| bad("truncated f16 weights"))?;
            let mut weights_f16 = Vec::with_capacity(params_per_org);
            for &pair in w_slice.as_chunks::<2>().0 {
                weights_f16.push(u16::from_le_bytes(pair));
            }
            cursor += org_stride;

            orgs.push(V4Organism {
                id,
                lineage,
                position,
                velocity,
                heading,
                energy,
                prev_energy,
                age_ticks,
                cooldown_until,
                recurrent,
                expressed_chem,
                adhesion,
                contractile,
                shear_crawl,
                armor,
                bite,
                polarity_strength,
                wedge,
                contact_count,
                genome: V4Genome {
                    base_chem,
                    hetero_affinity,
                    base_polarity,
                    base_wedge,
                    base_adhesion,
                    epigenetic_kick,
                    weights_f16,
                },
            });
        }

        world.replace_state(Tick::new(tick_raw), next_org_id_raw, orgs)?;
        Ok(world)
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

#[inline]
fn logit(p: f64) -> f64 {
    let q = p.clamp(1e-4, 1.0 - 1e-4);
    (q / (1.0 - q)).ln()
}

fn step_position_with_barriers(
    field: &V4FieldState,
    pos: [f64; 2],
    mut vel: [f64; 2],
    dt: f64,
    restitution: f64,
) -> ([f64; 2], [f64; 2]) {
    let ww = field.grid().world_width();
    let wh = field.grid().world_height();
    let cand_x = (pos[0] + vel[0] * dt).rem_euclid(ww);
    let cand_y = (pos[1] + vel[1] * dt).rem_euclid(wh);
    if !field.is_solid_position([cand_x, cand_y]) {
        return ([cand_x, cand_y], vel);
    }
    // Axis-separated barrier reflection
    let mut out_x = pos[0];
    let mut out_y = pos[1];
    if !field.is_solid_position([cand_x, pos[1]]) {
        out_x = cand_x;
    } else {
        vel[0] = -vel[0] * restitution;
    }
    if !field.is_solid_position([out_x, cand_y]) {
        out_y = cand_y;
    } else {
        vel[1] = -vel[1] * restitution;
    }
    ([out_x, out_y], vel)
}

fn default_residual_budget() -> Result<ResidualBudget, CoreError> {
    ResidualBudget::new(1e-2, 1e-4, 1e-3)
}
