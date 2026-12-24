//! Reference CPU oracle and Checkpoint v8 (`FLV6FILE` / `FLV6CK08`) container for
//! `field-ecology-v6` ("Continuum Protoplasm").
//!
//! Zero stick bonds. Couples four clean physical laws with exact `INV-01..07`,
//! `INV-09..15`, and exact Newton's 3rd law on all internal contact/viscous forces:
//! 1. Soft variable-radius packed tissues (`r_i` backed by conserved `E_struct`),
//!    first-shell Steinberg differential adhesion, Kelvin-Voigt shear viscosity,
//!    and conservative gap-junction ATP + 8D bioelectric `h` conduction.
//! 2. 12-plane continuous medium (`E_ambient`, `E_organic`, `8` chemical channels,
//!    `u_x, u_y` viscous fluid) with conservative upwind advection and 3-level vision.
//! 3. Surface-to-volume perimeter homeostasis, conserved organic cross-feeding,
//!    and size-advantaged non-kin engulfment with strict `INV-05` single-spend cap.
//! 4. Independent `40 -> H -> 28` F16 recurrent controllers + clonal somatic vs.
//!    exploratory germline heredity.

use core::f64::consts::TAU;

use flife_core::canonical::Sha256Digest;
use flife_core::clock::Tick;
use flife_core::ids::{LineageId, OrganismId};
use flife_core::model::{
    FIELD_ECOLOGY_V6_CHEMISTRY_ONLY, FIELD_ECOLOGY_V6_FIXED_CONTROLLER,
    FIELD_ECOLOGY_V6_FRESH_OFFSPRING,
};
use flife_core::rng::{Address, Lane, LaneKind, SemanticRng, Stream, half_open_unit};
use flife_core::v6::{V6Config, WORLD_V6_CHUNK_VERSION};
use flife_core::{CoreError, ValidatedConfig};
use flife_field::v6::{
    V6_CHEM, V6_PLANE_CHEM0, V6_PLANE_E_AMB, V6_PLANE_E_ORG, V6_PLANE_UX, V6_PLANE_UY, V6_PLANES,
    V6FieldState,
};
use flife_genome::v6_mutation::{V6Genome, founder_v6_genome, mutate_v6_child};
use flife_neural::v6_abi::{
    V6_INPUT_LEN, V6_RAW_OUT_LEN, V6_REC_LEN, V6BrainShape, V6DecodedAction, decode_v6_action,
    dot8_v6, eval_v6_controller_f16, expressed_chem_v6, normalize8_v6,
};

/// File-level magic for self-contained V6 checkpoints (`FLV6FILE`).
pub const V6_FILE_MAGIC: [u8; 8] = *b"FLV6FILE";
/// Inner binary chunk magic for Checkpoint v8 (`FLV6CK08`).
pub const V6_CKPT_MAGIC: [u8; 8] = *b"FLV6CK08";

/// One live organism in `field-ecology-v6`.
#[derive(Debug, Clone)]
pub struct V6Organism {
    /// Stable monotonic organism identity (`INV-07`).
    pub id: OrganismId,
    /// Founding lineage identity.
    pub lineage: LineageId,
    /// Evolutionary generation counter (`0` for founders).
    pub generation: u32,
    /// Age in integer ticks.
    pub age_ticks: u32,
    /// Remaining reproduction cooldown in integer ticks.
    pub cooldown_ticks: u32,
    /// Continuous world coordinates `[x, y]`.
    pub pos: [f64; 2],
    /// Continuous velocity `[vx, vy]` in world units per second.
    pub vel: [f64; 2],
    /// Heading angle in `[-pi, pi]`.
    pub heading: f64,
    /// Dynamic physical cell radius in world units (backed by `struct_energy`).
    pub radius: f64,
    /// Usable metabolic ATP energy (`> 0` for every committed live cell).
    pub energy: f64,
    /// Conserved structural biomass energy (`E_struct = c * (r / r_0)^2`).
    pub struct_energy: f64,
    /// Net energy delta over previous tick (for sensory input).
    pub last_de: f32,
    /// Number of touching neighbors on last tick (exposed vs interior skin-to-core indicator).
    pub last_contacts: u16,
    /// Last decoded armor level in `[0, 1]` (for rendering & scorecard).
    pub last_armor: f32,
    /// Last decoded bite effort in `[0, 1]` (for rendering & scorecard).
    pub last_bite: f32,
    /// 8D recurrent bioelectric/epigenetic state `h[0..8]`.
    pub h: [f32; V6_REC_LEN],
    /// Expressed 8D chemistry `c_eff = norm(c_base + alpha_epi * h)` on `S^7`.
    pub expressed_chem: [f32; V6_CHEM],
    /// Independent heritable genome.
    pub genome: V6Genome,
}

/// Telemetry and `INV-03` ledger summary for one committed V6 tick.
#[derive(Debug, Clone, Copy, Default)]
pub struct V6TickSummary {
    /// Committed tick after advance.
    pub tick: u64,
    /// Live organism count.
    pub population: usize,
    /// Births committed on this tick.
    pub births: u64,
    /// Interior clonal somatic births on this tick.
    pub somatic_births: u64,
    /// Deaths collected on this tick.
    pub deaths: u64,
    /// Capacity-refused births (`INV-12`).
    pub refused_births: u64,
    /// Conserved field energy (`E_ambient + E_organic`).
    pub field_energy: f64,
    /// Conserved organism energy (`sum(E_i + E_struct_i)`).
    pub organism_energy: f64,
    /// Primary ambient energy injected (`C.17`).
    pub injected: f64,
    /// Total dissipated energy (decay + basal + maintenance + toxicity + work + remodeling + birth).
    pub dissipated: f64,
    /// Exact `INV-03` residual: `(E_after - E_before) - (injected - dissipated)`.
    pub ledger_residual: f64,
    /// Total vascular gap-junction ATP transferred this tick.
    pub vascular_flow: f64,
    /// Total contact predation energy extracted this tick.
    pub predation_flow: f64,
    /// Total paid active secretion energy deposited into `E_organic` this tick.
    pub secretion_flow: f64,
}

/// Authoritative CPU reference world for `field-ecology-v6`.
#[derive(Debug, Clone)]
pub struct V6World {
    validated: ValidatedConfig,
    v6: V6Config,
    shape: V6BrainShape,
    tick: Tick,
    next_org_id: u64,
    /// 12-plane continuous fluid + chemical + energy field.
    pub field: V6FieldState,
    organisms: Vec<V6Organism>,
}

impl V6World {
    /// Initialize a fresh V6 world from a validated configuration (`INV-11`).
    ///
    /// # Errors
    /// Returns [`CoreError`] if config is not V6 or allocation fails.
    pub fn new(validated: ValidatedConfig) -> Result<Self, CoreError> {
        let cfg = validated.config();
        let Some(v6) = cfg.v6.clone() else {
            return Err(CoreError::LayoutMismatch {
                buffer: "v6 config",
                detail: "missing [v6] section".to_owned(),
            });
        };
        let h = cfg.controller.hidden_widths.first().copied().unwrap_or(24);
        let shape = V6BrainShape::new(h)?;

        let gw = cfg.world.grid_width as usize;
        let gh = cfg.world.grid_height as usize;
        let ww = cfg.world.width;
        let wh = cfg.world.height;

        let init_e = (v6.ecology.power_per_area * 12.0).clamp(0.1, 40.0) as f32;
        let mut field = V6FieldState::new(gw, gh, ww, wh, &v6, init_e)?;

        let n_init = cfg.population.initial_count as usize;
        let rng = SemanticRng::new(cfg.seed);
        let pos_lane = Lane::new(0, LaneKind::Position, 0)?;
        let r0 = v6.tissue.base_radius;
        let r_min = r0 * v6.tissue.min_radius_mult;
        let r_max = r0 * v6.tissue.max_radius_mult;
        let e_struct_base = v6.tissue.struct_energy_base;
        let alpha_epi = v6.tissue.epi_modulation_strength as f32;

        let mut organisms = Vec::with_capacity(n_init);
        for idx in 0..n_init {
            let id = OrganismId::new(idx as u64 + 1);
            let lineage = LineageId::new(idx as u64 + 1);
            let genome = founder_v6_genome(cfg.seed, id, shape, &v6)?;

            // Rejection sample open (non-barrier) coordinates
            let mut px = ww * 0.5;
            let mut py = wh * 0.5;
            let mut heading = 0.0_f64;
            for attempt in 0..32_u64 {
                let blk = rng.block(Address {
                    stream: Stream::Founders,
                    entity: id.get(),
                    ordinal: 0,
                    lane: pos_lane,
                    draw: attempt,
                });
                let cx = half_open_unit(blk[0]) * ww;
                let cy = if field.clamp_y {
                    let margin = (wh / gh as f64) * 1.5;
                    margin + half_open_unit(blk[1]) * (wh - 2.0 * margin).max(1.0)
                } else {
                    half_open_unit(blk[1]) * wh
                };
                let gx = ((cx / ww) * gw as f64).floor() as usize % gw;
                let gy = (((cy / wh) * gh as f64).floor() as usize).min(gh - 1);
                if field.barrier[gy * gw + gx] == 0 {
                    px = cx;
                    py = cy;
                    heading = (half_open_unit(blk[2]) - 0.5) * TAU;
                    break;
                }
            }

            let frac = 1.0 / (1.0 + (-genome.base_radius_gene).exp());
            let radius = (r_min + (r_max - r_min) * f64::from(frac)).clamp(r_min, r_max);
            let ratio = radius / r0;
            let struct_energy = e_struct_base * ratio * ratio;
            let h_init = [0.0_f32; V6_REC_LEN];
            let expressed_chem = expressed_chem_v6(genome.base_chem, h_init, alpha_epi);

            organisms.push(V6Organism {
                id,
                lineage,
                generation: 0,
                age_ticks: 0,
                cooldown_ticks: 0,
                pos: [px, py],
                vel: [0.0, 0.0],
                heading,
                radius,
                energy: cfg.population.initial_energy,
                struct_energy,
                last_de: 0.0,
                last_contacts: 0,
                last_armor: 0.0,
                last_bite: 0.0,
                h: h_init,
                expressed_chem,
                genome,
            });
        }

        // Seed initial density map
        rebuild_density(&mut field, &organisms, r0);
        field.rebuild_vision_pyramid();

        Ok(Self {
            validated,
            v6,
            shape,
            tick: Tick::ZERO,
            next_org_id: (n_init as u64) + 1,
            field,
            organisms,
        })
    }

    /// Validated configuration.
    #[must_use]
    pub const fn validated(&self) -> &ValidatedConfig {
        &self.validated
    }

    /// V6 config block.
    #[must_use]
    pub const fn v6_config(&self) -> &V6Config {
        &self.v6
    }

    /// Brain shape (`40 -> H -> 28`).
    #[must_use]
    pub const fn shape(&self) -> V6BrainShape {
        self.shape
    }

    /// Current committed tick.
    #[must_use]
    pub const fn tick(&self) -> Tick {
        self.tick
    }

    /// Next unissued organism ID.
    #[must_use]
    pub const fn next_org_id_raw(&self) -> u64 {
        self.next_org_id
    }

    /// Live organisms slice.
    #[must_use]
    pub fn organisms(&self) -> &[V6Organism] {
        &self.organisms
    }

    /// Mutable live organisms slice (for unit tests & backend sync).
    pub fn organisms_mut(&mut self) -> &mut Vec<V6Organism> {
        &mut self.organisms
    }

    /// Total conserved organism energy (`sum(E_i + E_struct_i)`).
    #[must_use]
    pub fn total_organism_energy(&self) -> f64 {
        self.organisms
            .iter()
            .map(|o| o.energy + o.struct_energy)
            .sum()
    }

    /// Replace committed state from GPU download or checkpoint restore.
    ///
    /// # Errors
    /// Returns [`CoreError`] if field length mismatches.
    pub fn replace_state(
        &mut self,
        tick: Tick,
        next_org_id: u64,
        planes: Vec<f32>,
        organisms: Vec<V6Organism>,
    ) -> Result<(), CoreError> {
        let expected = V6_PLANES * self.field.cell_count();
        if planes.len() != expected {
            return Err(CoreError::LayoutMismatch {
                buffer: "v6 field planes",
                detail: format!("expected {expected} f32s, got {}", planes.len()),
            });
        }
        self.tick = tick;
        self.next_org_id = next_org_id;
        self.field.planes = planes;
        self.organisms = organisms;
        rebuild_density(&mut self.field, &self.organisms, self.v6.tissue.base_radius);
        self.field.rebuild_vision_pyramid();
        Ok(())
    }

    /// Canonical SHA-256 digest of the committed tick, field planes, and organisms.
    #[must_use]
    pub fn state_digest(&self) -> Sha256Digest {
        let mut buf =
            Vec::with_capacity(64 + self.field.planes.len() * 4 + self.organisms.len() * 128);
        buf.extend_from_slice(&self.tick.get().to_le_bytes());
        buf.extend_from_slice(&self.next_org_id.to_le_bytes());
        buf.extend_from_slice(&(self.organisms.len() as u64).to_le_bytes());
        for &v in &self.field.planes {
            buf.extend_from_slice(&v.to_bits().to_le_bytes());
        }
        for o in &self.organisms {
            buf.extend_from_slice(&o.id.get().to_le_bytes());
            buf.extend_from_slice(&o.lineage.get().to_le_bytes());
            buf.extend_from_slice(&o.generation.to_le_bytes());
            buf.extend_from_slice(&o.age_ticks.to_le_bytes());
            buf.extend_from_slice(&o.pos[0].to_bits().to_le_bytes());
            buf.extend_from_slice(&o.pos[1].to_bits().to_le_bytes());
            buf.extend_from_slice(&o.vel[0].to_bits().to_le_bytes());
            buf.extend_from_slice(&o.vel[1].to_bits().to_le_bytes());
            buf.extend_from_slice(&o.heading.to_bits().to_le_bytes());
            buf.extend_from_slice(&o.radius.to_bits().to_le_bytes());
            buf.extend_from_slice(&o.energy.to_bits().to_le_bytes());
            buf.extend_from_slice(&o.struct_energy.to_bits().to_le_bytes());
            for &x in &o.h {
                buf.extend_from_slice(&x.to_bits().to_le_bytes());
            }
            for &x in &o.genome.base_chem {
                buf.extend_from_slice(&x.to_bits().to_le_bytes());
            }
            for &x in &o.genome.affinity {
                buf.extend_from_slice(&x.to_bits().to_le_bytes());
            }
        }
        Sha256Digest::of(&buf)
    }

    /// Advance the world by one committed tick on the scalar CPU reference oracle.
    ///
    /// # Errors
    /// Returns [`CoreError`] on tick overflow or RNG failure.
    #[expect(
        clippy::too_many_lines,
        reason = "5-phase tick reads clearest in exact physical execution order matching Metal MSL"
    )]
    pub fn step(&mut self) -> Result<V6TickSummary, CoreError> {
        let cfg = self.validated.config().clone();
        let v6 = self.v6.clone();
        let dt = f64::from(cfg.world.tick_numerator) / f64::from(cfg.world.tick_denominator);
        let ww = cfg.world.width;
        let wh = cfg.world.height;
        let gw = self.field.width;
        let gh = self.field.height;
        let n_cells = self.field.cell_count();
        let clamp_y = self.field.clamp_y;
        let r0 = v6.tissue.base_radius;
        let r_min = r0 * v6.tissue.min_radius_mult;
        let r_max = r0 * v6.tissue.max_radius_mult;
        let adh_mult = v6.tissue.adhesion_range_mult;
        let next_tick = self.tick.next()?;
        let next_tick_u64 = next_tick.get();

        let e_before = self.field.total_conserved_energy() + self.total_organism_energy();
        let mut dissipated = 0.0_f64;

        // ── Phase 0: Density + Field Transport + Sources + Vision Pyramid ──
        rebuild_density(&mut self.field, &self.organisms, r0);
        let field_ledger = self.field.step_field(
            self.tick.get(),
            dt,
            cfg.world.diffusion,
            cfg.world.decay_per_second,
            &v6,
        );
        dissipated += field_ledger.decayed;
        self.field.rebuild_vision_pyramid();

        let n_org = self.organisms.len();
        if n_org == 0 {
            self.tick = next_tick;
            let fe = self.field.total_conserved_energy();
            return Ok(V6TickSummary {
                tick: next_tick_u64,
                population: 0,
                field_energy: fe,
                organism_energy: 0.0,
                injected: field_ledger.injected,
                dissipated,
                ledger_residual: (fe - e_before) - (field_ledger.injected - dissipated),
                ..V6TickSummary::default()
            });
        }

        // ── Build Uniform Spatial Hash Grid ──
        let bin_size = (2.0 * r_max * adh_mult).max(3.0 * r0);
        let bx = ((ww / bin_size).floor() as usize).max(1);
        let by = ((wh / bin_size).floor() as usize).max(1);
        let n_bins = bx * by;
        let mut head = vec![usize::MAX; n_bins];
        let mut next = vec![usize::MAX; n_org];
        for (i, o) in self.organisms.iter().enumerate() {
            let cx = ((o.pos[0] / ww) * bx as f64).floor() as isize;
            let cy = ((o.pos[1] / wh) * by as f64).floor() as isize;
            let ix = cx.rem_euclid(bx as isize) as usize;
            let iy = if clamp_y {
                cy.clamp(0, by as isize - 1) as usize
            } else {
                cy.rem_euclid(by as isize) as usize
            };
            let b = iy * bx + ix;
            next[i] = head[b];
            head[b] = i;
        }

        let chem_only = cfg.model == FIELD_ECOLOGY_V6_CHEMISTRY_ONLY;
        let fresh_offspring = cfg.model == FIELD_ECOLOGY_V6_FRESH_OFFSPRING;
        let fixed_controller = cfg.model == FIELD_ECOLOGY_V6_FIXED_CONTROLLER;
        let far_enabled = v6.fluid.far_vision_enabled;
        let alpha_epi = v6.tissue.epi_modulation_strength as f32;
        let h_diff = v6.tissue.h_diffusion as f32;
        let h_rate = v6.tissue.h_update_rate as f32;

        // ── Phase 1: Neighbor Sensing + Multi-Scale Vision + 40->H->28 Inference ──
        let mut actions = Vec::with_capacity(n_org);
        let mut vision_samples = Vec::with_capacity(n_org);
        let mut contacts_total = vec![0_u16; n_org];
        let mut contacts_kin = vec![0_u16; n_org];
        let mut h_next_buf = vec![[0.0_f32; V6_REC_LEN]; n_org];
        let mut c_eff_next = vec![[0.0_f32; V6_CHEM]; n_org];

        for i in 0..n_org {
            let oi = &self.organisms[i];
            let ix0 = (((oi.pos[0] / ww) * bx as f64).floor() as isize).rem_euclid(bx as isize);
            let iy0 = if clamp_y {
                (((oi.pos[1] / wh) * by as f64).floor() as isize).clamp(0, by as isize - 1)
            } else {
                (((oi.pos[1] / wh) * by as f64).floor() as isize).rem_euclid(by as isize)
            };

            let mut kin_cnt = 0_u32;
            let mut nonkin_cnt = 0_u32;
            let mut kin_gx = 0.0_f64;
            let mut kin_gy = 0.0_f64;
            let mut nonkin_gx = 0.0_f64;
            let mut nonkin_gy = 0.0_f64;
            let mut h_sum = [0.0_f32; V6_REC_LEN];

            for dy_b in -1_isize..=1 {
                let ny = if clamp_y {
                    let y = iy0 + dy_b;
                    if y < 0 || y >= by as isize {
                        continue;
                    }
                    y as usize
                } else {
                    (iy0 + dy_b).rem_euclid(by as isize) as usize
                };
                for dx_b in -1_isize..=1 {
                    let nx = (ix0 + dx_b).rem_euclid(bx as isize) as usize;
                    let mut j = head[ny * bx + nx];
                    while j != usize::MAX {
                        if j != i {
                            let oj = &self.organisms[j];
                            let (dx, dy) = min_image_v6(
                                oi.pos[0], oi.pos[1], oj.pos[0], oj.pos[1], ww, wh, clamp_y,
                            );
                            let rij = oi.radius + oj.radius;
                            let max_r = rij * adh_mult;
                            let d2 = dx * dx + dy * dy;
                            if d2 < max_r * max_r && d2 > 1e-12 {
                                let inv_d = d2.sqrt().recip();
                                let q_mhc = dot8_v6(oi.genome.base_chem, oj.genome.base_chem);
                                if q_mhc > 0.25 {
                                    kin_cnt += 1;
                                    kin_gx += dx * inv_d;
                                    kin_gy += dy * inv_d;
                                    for c in 0..V6_REC_LEN {
                                        h_sum[c] += oj.h[c];
                                    }
                                } else {
                                    nonkin_cnt += 1;
                                    nonkin_gx += dx * inv_d;
                                    nonkin_gy += dy * inv_d;
                                }
                            }
                        }
                        j = next[j];
                    }
                }
            }

            contacts_total[i] = (kin_cnt + nonkin_cnt).min(u16::MAX as u32) as u16;
            contacts_kin[i] = kin_cnt.min(u16::MAX as u32) as u16;
            let mut h_nb = oi.h;
            if kin_cnt > 0 {
                let inv_k = (kin_cnt as f32).recip();
                for c in 0..V6_REC_LEN {
                    h_nb[c] = h_sum[c] * inv_k;
                }
            }

            let vis =
                self.field
                    .sample_vision(oi.pos[0], oi.pos[1], oi.genome.affinity, far_enabled);
            let cos_h = oi.heading.cos() as f32;
            let sin_h = oi.heading.sin() as f32;
            let rot_fwd = |gx: f32, gy: f32| -> f32 { gx * cos_h + gy * sin_h };
            let rot_lat = |gx: f32, gy: f32| -> f32 { -gx * sin_h + gy * cos_h };

            let l0_compat = dot8_v6(oi.genome.affinity, vis.l0_chem);
            let tox_stress =
                ((-l0_compat - v6.fluid.chem_toxicity_threshold as f32).max(0.0)).tanh();
            let slip_x = vis.fluid_u[0] - oi.vel[0] as f32;
            let slip_y = vis.fluid_u[1] - oi.vel[1] as f32;

            let mut inputs = [0.0_f32; V6_INPUT_LEN];
            inputs[0] = (oi.energy as f32 / 12.0).tanh();
            inputs[1] = ((oi.radius - r0) / (r_max - r_min).max(1e-6)) as f32;
            inputs[2] = (oi.age_ticks as f32 / 2400.0).tanh();
            inputs[3] = ((kin_cnt + nonkin_cnt) as f32 / 6.0).tanh();
            inputs[4] = rot_fwd(oi.vel[0] as f32, oi.vel[1] as f32) / v6.fluid.max_speed as f32;
            inputs[5] = rot_lat(oi.vel[0] as f32, oi.vel[1] as f32) / v6.fluid.max_speed as f32;
            inputs[6] = (oi.last_de * 4.0).tanh();
            inputs[7] = tox_stress;
            inputs[8..(8 + V6_REC_LEN)].copy_from_slice(&oi.h[..V6_REC_LEN]);
            inputs[16..20].copy_from_slice(&h_nb[..4]);
            inputs[20] = (rot_fwd(kin_gx as f32, kin_gy as f32) * 0.35).tanh();
            inputs[21] = (rot_lat(kin_gx as f32, kin_gy as f32) * 0.35).tanh();
            inputs[22] = (nonkin_cnt as f32 * 0.35).tanh();
            inputs[23] = (rot_fwd(nonkin_gx as f32, nonkin_gy as f32) * 0.35).tanh();
            inputs[24] = (vis.l0_e_amb * 1.5).tanh();
            inputs[25] = (vis.l0_e_org * 1.5).tanh();
            inputs[26] = l0_compat.tanh();
            inputs[27] = (rot_fwd(slip_x, slip_y) * 0.5).tanh();
            inputs[28] = (rot_fwd(vis.l1_e_grad[0], vis.l1_e_grad[1]) * 4.0).tanh();
            inputs[29] = (rot_lat(vis.l1_e_grad[0], vis.l1_e_grad[1]) * 4.0).tanh();
            inputs[30] = (rot_fwd(vis.l1_chem_grad[0], vis.l1_chem_grad[1]) * 4.0).tanh();
            inputs[31] = (rot_lat(vis.l1_chem_grad[0], vis.l1_chem_grad[1]) * 4.0).tanh();
            inputs[32] = (vis.l2_e_amb * 1.5).tanh();
            inputs[33] = (vis.l2_e_org * 1.5).tanh();
            inputs[34] = (rot_fwd(vis.l2_e_grad[0], vis.l2_e_grad[1]) * 8.0).tanh();
            inputs[35] = (rot_lat(vis.l2_e_grad[0], vis.l2_e_grad[1]) * 8.0).tanh();
            inputs[36] = vis.l2_chem_compat.tanh();
            inputs[37] = (rot_fwd(vis.l2_chem_grad[0], vis.l2_chem_grad[1]) * 8.0).tanh();
            inputs[38] = (rot_lat(vis.l2_chem_grad[0], vis.l2_chem_grad[1]) * 8.0).tanh();
            inputs[39] = (rot_fwd(vis.l2_dens_grad[0], vis.l2_dens_grad[1]) * 4.0).tanh();

            let raw = if chem_only {
                [0.0_f32; V6_RAW_OUT_LEN]
            } else {
                eval_v6_controller_f16(&inputs, &oi.genome.weights_f16, self.shape)
            };
            let act = decode_v6_action(&raw, oi.genome.base_radius_gene);

            let mut hn = [0.0_f32; V6_REC_LEN];
            for c in 0..V6_REC_LEN {
                let diffused = (1.0 - h_diff) * oi.h[c] + h_diff * h_nb[c];
                hn[c] = ((1.0 - h_rate) * diffused + h_rate * act.h_drive[c]).clamp(-1.0, 1.0);
            }
            h_next_buf[i] = hn;
            c_eff_next[i] = expressed_chem_v6(oi.genome.base_chem, hn, alpha_epi);
            actions.push(act);
            vision_samples.push(vis);
        }

        // Commit updated h & c_eff for Phase 2–4
        for i in 0..n_org {
            self.organisms[i].h = h_next_buf[i];
            self.organisms[i].expressed_chem = c_eff_next[i];
            self.organisms[i].last_contacts = contacts_total[i];
            self.organisms[i].last_armor = actions[i].armor_level;
            self.organisms[i].last_bite = actions[i].bite_effort;
        }

        // ── Phase 2: Two-Pass Proportional Energy Uptake (E_ambient + E_organic) ──
        let mut dem_amb = vec![0.0_f64; n_cells];
        let mut dem_org = vec![0.0_f64; n_cells];
        let mut req_amb = vec![0.0_f64; n_org];
        let mut req_org = vec![0.0_f64; n_org];
        let mut footprints = Vec::with_capacity(n_org);
        let cap_amb = cfg.chemistry.uptake_capacity_per_second;
        let org_mult = v6.ecology.organic_uptake_multiplier;

        for i in 0..n_org {
            let oi = &self.organisms[i];
            let act = &actions[i];
            let vis = &vision_samples[i];
            let fp = self.field.cic_footprint(oi.pos[0], oi.pos[1]);
            let r_scale = (oi.radius / r0).clamp(0.4, 3.0);
            let graze_eff = (1.0 - 0.55 * f64::from(act.armor_level))
                * (1.0 - 0.35 * f64::from(act.bite_effort));
            // Cooperative biofilm extracellular digestion: touching kin tissue traps
            // digestive enzymes (100% at >= 3 kin neighbors vs 16% solitary), making
            // multicellularity mathematically invasion-proof against unicellular weeds.
            let biofilm_coop = 0.16 + 0.84 * (f64::from(contacts_kin[i]).min(3.0) / 3.0);
            let da = (cap_amb * dt * graze_eff.max(0.05) * r_scale * biofilm_coop).max(0.0);

            // Organic cross-feeding requires positive chemical receptor match
            let chem_dir = normalize8_v6(vis.l0_chem);
            let chem_mag = vis.l0_chem.iter().map(|x| x * x).sum::<f32>().sqrt();
            let cross_match = if chem_mag > 1e-5 {
                f64::from(dot8_v6(oi.genome.affinity, chem_dir).max(0.0))
            } else {
                0.25
            };
            let dorg = (cap_amb * org_mult * dt * cross_match * r_scale).max(0.0);

            req_amb[i] = da;
            req_org[i] = dorg;
            for &(cell, w) in &fp {
                if w > 0.0 {
                    dem_amb[cell] += da * f64::from(w);
                    dem_org[cell] += dorg * f64::from(w);
                }
            }
            footprints.push(fp);
        }

        let mut grant_ratio_amb = vec![0.0_f64; n_cells];
        let mut grant_ratio_org = vec![0.0_f64; n_cells];
        for c in 0..n_cells {
            if dem_amb[c] > 1e-12 {
                let avail = f64::from(self.field.planes[V6_PLANE_E_AMB * n_cells + c]);
                grant_ratio_amb[c] = (avail / dem_amb[c]).min(1.0);
            }
            if dem_org[c] > 1e-12 {
                let avail = f64::from(self.field.planes[V6_PLANE_E_ORG * n_cells + c]);
                grant_ratio_org[c] = (avail / dem_org[c]).min(1.0);
            }
        }

        let mut e_pre_tick = vec![0.0_f64; n_org];
        for i in 0..n_org {
            e_pre_tick[i] = self.organisms[i].energy;
            let mut gained = 0.0_f64;
            for &(cell, w) in &footprints[i] {
                if w <= 0.0 {
                    continue;
                }
                let wf = f64::from(w);
                let ga = req_amb[i] * wf * grant_ratio_amb[cell];
                if ga > 0.0 {
                    let p = &mut self.field.planes[V6_PLANE_E_AMB * n_cells + cell];
                    let before = f64::from(*p);
                    let after = (before - ga).max(0.0) as f32;
                    *p = after;
                    gained += before - f64::from(after);
                }
                let go = req_org[i] * wf * grant_ratio_org[cell];
                if go > 0.0 {
                    let p = &mut self.field.planes[V6_PLANE_E_ORG * n_cells + cell];
                    let before = f64::from(*p);
                    let after = (before - go).max(0.0) as f32;
                    *p = after;
                    gained += before - f64::from(after);
                }
            }
            self.organisms[i].energy += gained;
        }

        // ── Phase 3: Pairwise Tissue Forces + Two-Pass INV-05 Vascular & Engulfment ──
        let mut f_pair = vec![[0.0_f64; 2]; n_org];
        let mut visc_v = vec![[0.0_f64; 3]; n_org]; // [vx_sum, vy_sum, w_sum]
        let mut vasc_out_dem = vec![0.0_f64; n_org];
        let mut pred_out_dem = vec![0.0_f64; n_org];

        let k_rep = v6.tissue.repulsion_stiffness;
        let adh_on = v6.tissue.adhesion_enabled;
        let k_kin = v6.tissue.adhesion_kin_strength;
        let k_het = v6.tissue.adhesion_hetero_strength;
        let g_visc = v6.tissue.viscoelastic_damping;
        let atp_cond = v6.tissue.atp_conductance;
        let pred_on = v6.ecology.predation_enabled;
        let bite_rate = v6.ecology.bite_rate_per_second;
        let mhc_thresh = v6.ecology.kin_mismatch_threshold as f32;
        let armor_red = v6.ecology.armor_damage_reduction;
        let pred_eff = v6.ecology.predation_efficiency;

        // Pass 3a: Forces + donor/victim outflow demands
        for i in 0..n_org {
            let oi = &self.organisms[i];
            let act_i = &actions[i];
            let ix0 = (((oi.pos[0] / ww) * bx as f64).floor() as isize).rem_euclid(bx as isize);
            let iy0 = if clamp_y {
                (((oi.pos[1] / wh) * by as f64).floor() as isize).clamp(0, by as isize - 1)
            } else {
                (((oi.pos[1] / wh) * by as f64).floor() as isize).rem_euclid(by as isize)
            };

            let mut fx = 0.0_f64;
            let mut fy = 0.0_f64;
            let mut vvx = 0.0_f64;
            let mut vvy = 0.0_f64;
            let mut vw = 0.0_f64;
            let mut v_dem = 0.0_f64;
            let mut p_dem = 0.0_f64;

            for dy_b in -1_isize..=1 {
                let ny = if clamp_y {
                    let y = iy0 + dy_b;
                    if y < 0 || y >= by as isize {
                        continue;
                    }
                    y as usize
                } else {
                    (iy0 + dy_b).rem_euclid(by as isize) as usize
                };
                for dx_b in -1_isize..=1 {
                    let nx = (ix0 + dx_b).rem_euclid(bx as isize) as usize;
                    let mut j = head[ny * bx + nx];
                    while j != usize::MAX {
                        if j != i {
                            let oj = &self.organisms[j];
                            let (dx, dy) = min_image_v6(
                                oi.pos[0], oi.pos[1], oj.pos[0], oj.pos[1], ww, wh, clamp_y,
                            );
                            let rij = oi.radius + oj.radius;
                            let max_r = rij * adh_mult;
                            let d2 = dx * dx + dy * dy;
                            if d2 < max_r * max_r {
                                let d = d2.sqrt();
                                let (ux, uy) = if d > 1e-8 {
                                    (dx / d, dy / d)
                                } else {
                                    #[expect(
                                        clippy::approx_constant,
                                        reason = "exact golden-angle tie-breaker matching Metal MSL"
                                    )]
                                    let ang = ((i as f64) * 1.618_033_988_75).rem_euclid(TAU);
                                    (ang.cos(), ang.sin())
                                };

                                // 1. Soft Hertzian steric repulsion (Newton 3rd law)
                                if d < rij && k_rep > 0.0 {
                                    let ov = (1.0 - d / rij).max(0.0);
                                    let frep = -k_rep * ov * ov.sqrt();
                                    fx += frep * ux;
                                    fy += frep * uy;
                                }

                                // 2. First-shell Dual-Layer Steinberg differential adhesion (Newton 3rd law)
                                // Genetic kin (base_chem) keeps differentiated layers firmly bound together,
                                // while expressed_chem drives concentric Steinberg layer sorting.
                                let q_mhc = dot8_v6(oi.genome.base_chem, oj.genome.base_chem);
                                if adh_on && d >= rij && d < max_r {
                                    let act_j = &actions[j];
                                    let s = (d - rij) / (rij * (adh_mult - 1.0)).max(1e-6);
                                    let w_adh = 4.0 * s * (1.0 - s);
                                    let q_eff =
                                        f64::from(dot8_v6(oi.expressed_chem, oj.expressed_chem));
                                    let same = (0.70 * f64::from(q_mhc) + 0.30 * q_eff).max(0.0);
                                    let kin_part = 0.5
                                        * (f64::from(act_i.adhesion_kin)
                                            + f64::from(act_j.adhesion_kin))
                                        * k_kin
                                        * same;
                                    let het_part = 0.5
                                        * (f64::from(act_i.adhesion_hetero)
                                            + f64::from(act_j.adhesion_hetero))
                                        * k_het
                                        * (1.0 - same);
                                    let fadh = w_adh * (kin_part + het_part);
                                    fx += fadh * ux;
                                    fy += fadh * uy;
                                }

                                // 3. Unconditionally stable Kelvin-Voigt viscoelastic shear velocity accumulator
                                let visc_r = 1.35 * rij;
                                if g_visc > 0.0 && d < visc_r {
                                    let wv = 1.0 - d / visc_r;
                                    vvx += wv * oj.vel[0];
                                    vvy += wv * oj.vel[1];
                                    vw += wv;
                                }

                                // 4. Vascular gap-junction ATP outflow demand
                                if atp_cond > 0.0
                                    && d < 1.32 * rij
                                    && q_mhc > 0.25
                                    && oi.energy > oj.energy
                                {
                                    v_dem += 0.5 * atp_cond * dt * (oi.energy - oj.energy);
                                }

                                // 5. Contact engulfment / predation victim demand
                                let mismatch = 0.5 * (1.0 - q_mhc);
                                if pred_on && d < 1.22 * rij && mismatch >= mhc_thresh {
                                    let act_j = &actions[j];
                                    let size_adv =
                                        (oj.radius / oi.radius.max(1e-6)).clamp(0.4, 2.5);
                                    let bite = bite_rate
                                        * dt
                                        * f64::from(act_j.bite_effort)
                                        * (1.0 - armor_red * f64::from(act_i.armor_level))
                                        * size_adv;
                                    p_dem += bite.max(0.0);
                                }
                            }
                        }
                        j = next[j];
                    }
                }
            }

            f_pair[i] = [fx, fy];
            visc_v[i] = [vvx, vvy, vw];
            vasc_out_dem[i] = v_dem;
            pred_out_dem[i] = p_dem;
        }

        // Strict INV-05 single-spend donor/victim scales
        let mut vasc_scale = vec![1.0_f64; n_org];
        let mut pred_scale = vec![1.0_f64; n_org];
        for i in 0..n_org {
            let e = self.organisms[i].energy.max(0.0);
            let cap_v = v6.tissue.max_transfer_fraction * e;
            if vasc_out_dem[i] > cap_v && vasc_out_dem[i] > 1e-12 {
                vasc_scale[i] = cap_v / vasc_out_dem[i];
            }
            let avail_p = (0.98 * e - vasc_out_dem[i] * vasc_scale[i]).max(0.0);
            if pred_out_dem[i] > avail_p && pred_out_dem[i] > 1e-12 {
                pred_scale[i] = avail_p / pred_out_dem[i];
            } else if avail_p <= 0.0 {
                pred_scale[i] = 0.0;
            }
        }

        // Pass 3b: Apply exact conservative vascular & predation transfers
        let mut energy_delta = vec![0.0_f64; n_org];
        let mut vascular_flow = 0.0_f64;
        let mut predation_flow = 0.0_f64;

        for i in 0..n_org {
            let oi = &self.organisms[i];
            let act_i = &actions[i];
            let ix0 = (((oi.pos[0] / ww) * bx as f64).floor() as isize).rem_euclid(bx as isize);
            let iy0 = if clamp_y {
                (((oi.pos[1] / wh) * by as f64).floor() as isize).clamp(0, by as isize - 1)
            } else {
                (((oi.pos[1] / wh) * by as f64).floor() as isize).rem_euclid(by as isize)
            };

            let mut de = -(vasc_out_dem[i] * vasc_scale[i]) - (pred_out_dem[i] * pred_scale[i]);
            let victim_paid = pred_out_dem[i] * pred_scale[i];
            vascular_flow += vasc_out_dem[i] * vasc_scale[i];
            predation_flow += victim_paid;

            // Spill unassimilated (1 - pred_eff) victim energy into local E_organic + M[c_eff]
            if victim_paid > 0.0 {
                let spill = (1.0 - pred_eff) * victim_paid;
                if spill > 0.0 {
                    deposit_organic_and_chem(
                        &mut self.field,
                        &footprints[i],
                        spill,
                        (spill * v6.fluid.emit_signal_per_energy) as f32,
                        oi.expressed_chem,
                    );
                }
            }

            // Receive incoming vascular ATP + predator assimilation from neighbors
            for dy_b in -1_isize..=1 {
                let ny = if clamp_y {
                    let y = iy0 + dy_b;
                    if y < 0 || y >= by as isize {
                        continue;
                    }
                    y as usize
                } else {
                    (iy0 + dy_b).rem_euclid(by as isize) as usize
                };
                for dx_b in -1_isize..=1 {
                    let nx = (ix0 + dx_b).rem_euclid(bx as isize) as usize;
                    let mut j = head[ny * bx + nx];
                    while j != usize::MAX {
                        if j != i {
                            let oj = &self.organisms[j];
                            let (dx, dy) = min_image_v6(
                                oi.pos[0], oi.pos[1], oj.pos[0], oj.pos[1], ww, wh, clamp_y,
                            );
                            let rij = oi.radius + oj.radius;
                            let d2 = dx * dx + dy * dy;
                            let q_mhc = dot8_v6(oi.genome.base_chem, oj.genome.base_chem);
                            if atp_cond > 0.0
                                && d2 < (1.32 * rij) * (1.32 * rij)
                                && q_mhc > 0.25
                                && oj.energy > oi.energy
                            {
                                let flow =
                                    0.5 * atp_cond * dt * (oj.energy - oi.energy) * vasc_scale[j];
                                de += flow;
                            }
                            let mismatch = 0.5 * (1.0 - q_mhc);
                            if pred_on && d2 < (1.22 * rij) * (1.22 * rij) && mismatch >= mhc_thresh
                            {
                                let act_j = &actions[j];
                                let size_adv = (oi.radius / oj.radius.max(1e-6)).clamp(0.4, 2.5);
                                let raw_bite = bite_rate
                                    * dt
                                    * f64::from(act_i.bite_effort)
                                    * (1.0 - armor_red * f64::from(act_j.armor_level))
                                    * size_adv;
                                de += pred_eff * raw_bite.max(0.0) * pred_scale[j];
                            }
                        }
                        j = next[j];
                    }
                }
            }
            energy_delta[i] = de;
        }
        for i in 0..n_org {
            self.organisms[i].energy = (self.organisms[i].energy + energy_delta[i]).max(0.0);
        }

        // ── Phase 4: Moat Force, Maintenance, Radius Remodeling, Fluid Motion, Secretion, Mitosis, Death ──
        let rng = SemanticRng::new(cfg.seed);
        let birth_lane = Lane::new(0, LaneKind::Attempt, 0)?;
        let drag_keep = (-v6.fluid.drag_rate * dt).exp();
        let growth_blend = 1.0 - (-v6.tissue.radius_growth_rate * dt).exp();
        let max_acc = v6.fluid.max_acceleration;
        let max_spd = v6.fluid.max_speed;
        let chem_force_k = if v6.fluid.chem_enabled {
            v6.fluid.chem_force_strength
        } else {
            0.0
        };
        let cooldown_ticks_val = (cfg.reproduction.cooldown_seconds / dt).round().max(1.0) as u32;
        let max_pop = cfg.population.maximum_count as usize;

        let mut newborn_list = Vec::new();
        let mut live_count = n_org;
        let mut births = 0_u64;
        let mut somatic_births = 0_u64;
        let mut deaths = 0_u64;
        let mut refused_births = 0_u64;
        let mut secretion_flow = 0.0_f64;
        let mut survivors = Vec::with_capacity(n_org);

        for i in 0..n_org {
            let mut o = self.organisms[i].clone();
            let act = actions[i];
            let vis = vision_samples[i];

            // 1. Hostile foreign chemical warfare toxicity (cancellation-free orthogonal
            //    M_for = M - max(b.M, 0)*b so self-scent never masks rival poison or self-collapses)
            let mut m_for_vec = [0.0_f64; V6_CHEM];
            let mut m_for2 = 0.0_f64;
            let mut aff_for = 0.0_f64;
            if v6.fluid.chem_enabled {
                let mut b_dot_m = 0.0_f64;
                for c in 0..V6_CHEM {
                    b_dot_m += f64::from(o.genome.base_chem[c]) * f64::from(vis.l0_chem[c]);
                }
                let s_self = b_dot_m.max(0.0);
                for c in 0..V6_CHEM {
                    let mf = f64::from(vis.l0_chem[c]) - s_self * f64::from(o.genome.base_chem[c]);
                    m_for_vec[c] = mf;
                    m_for2 += mf * mf;
                    aff_for += f64::from(o.genome.affinity[c]) * mf;
                }
            }

            if v6.fluid.chem_enabled && v6.fluid.chem_toxicity_rate > 0.0 {
                let m_for = m_for2.sqrt();
                let excess = (0.45 * m_for - aff_for - v6.fluid.chem_toxicity_threshold).max(0.0);
                if excess > 0.0 {
                    let tox_req = v6.fluid.chem_toxicity_rate
                        * dt
                        * excess
                        * (1.0 - armor_red * f64::from(act.armor_level));
                    let paid = o.energy.min(tox_req);
                    o.energy -= paid;
                    dissipated += paid;
                }
            }

            // 2. Kin-epithelium perimeter-shielded basal + armor/bite maintenance + senescence
            // Only touching KIN tissue (contacts_kin) provides metabolic shielding, making
            // cohesive multicellularity an evolutionarily stable strategy (ESS) against unicellular weeds.
            let shield_frac = (f64::from(contacts_kin[i]).min(5.0)) / 5.0;
            let exp_fac = v6.ecology.interior_basal_fraction
                + (1.0 - v6.ecology.interior_basal_fraction) * (1.0 - shield_frac);
            let r_ratio = o.radius / r0;
            let size_maint = 0.50 + 0.50 * r_ratio;
            let sen_mult = if v6.ecology.senescence_scale_seconds > 0.0 {
                let age_s = f64::from(o.age_ticks) * dt;
                let u = age_s / v6.ecology.senescence_scale_seconds;
                1.0 + (u * u).min(v6.ecology.senescence_max_multiplier)
            } else {
                1.0
            };
            let basal_req = (cfg.costs.basal_energy_per_second * exp_fac * size_maint * sen_mult
                + v6.ecology.armor_maintenance_per_second
                    * f64::from(act.armor_level * act.armor_level)
                + v6.ecology.bite_maintenance_per_second
                    * f64::from(act.bite_effort * act.bite_effort))
                * dt;
            let paid_basal = o.energy.min(basal_req.max(0.0));
            o.energy -= paid_basal;
            dissipated += paid_basal;

            // Obligate metabolic scent shed into M[0..8] (scales with paid basal metabolism)
            if v6.fluid.chem_enabled && v6.fluid.metabolic_shed_rate > 0.0 && paid_basal > 0.0 {
                let shed = (paid_basal * v6.fluid.metabolic_shed_rate) as f32;
                deposit_chem_only(&mut self.field, &footprints[i], shed, o.expressed_chem);
            }

            // 3. Dynamic cell radius remodeling (conserves E + E_struct exactly!)
            if o.energy > 1e-9 && v6.tissue.struct_energy_base > 0.0 {
                let r_target = r_min + (r_max - r_min) * f64::from(act.target_radius_frac);
                let r_want = (o.radius + (r_target - o.radius) * growth_blend).clamp(r_min, r_max);
                let want_ratio = r_want / r0;
                let target_struct = v6.tissue.struct_energy_base * want_ratio * want_ratio;
                let ds = target_struct - o.struct_energy;
                if ds > 0.0 {
                    let paid_s = ds.min(0.35 * o.energy);
                    o.energy -= paid_s;
                    o.struct_energy += paid_s;
                    o.radius = (r0 * (o.struct_energy / v6.tissue.struct_energy_base).sqrt())
                        .clamp(r_min, r_max);
                } else if ds < 0.0 {
                    let released = -ds;
                    o.struct_energy = (o.struct_energy - released).max(0.0);
                    let returned = 0.95 * released;
                    o.energy += returned;
                    dissipated += released - returned;
                    o.radius = (r0 * (o.struct_energy / v6.tissue.struct_energy_base).sqrt())
                        .clamp(r_min, r_max);
                }
            }

            // 4. Active propulsion + fluid momentum coupling + chemomechanical moat force + motion
            if o.energy > 1e-9 {
                let eff2 = f64::from(act.thrust_fwd * act.thrust_fwd)
                    + f64::from(act.thrust_lat * act.thrust_lat)
                    + 0.25 * f64::from(act.torque * act.torque);
                let work_req = v6.fluid.active_work_cost * dt * eff2;
                let work_scale = if work_req > 1e-12 && o.energy < work_req {
                    (o.energy / work_req).clamp(0.0, 1.0)
                } else {
                    1.0
                };
                let paid_work = o.energy.min(work_req * work_scale);
                o.energy -= paid_work;
                dissipated += paid_work;

                let drive = work_scale.sqrt();
                o.heading = wrap_angle(
                    o.heading + f64::from(act.torque) * v6.fluid.turn_rate_limit * dt * drive,
                );
                let ch = o.heading.cos();
                let sh = o.heading.sin();
                let ax_act = (f64::from(act.thrust_fwd) * ch - f64::from(act.thrust_lat) * sh)
                    * max_acc
                    * drive;
                let ay_act = (f64::from(act.thrust_fwd) * sh + f64::from(act.thrust_lat) * ch)
                    * max_acc
                    * drive;

                // Push local viscous fluid velocity field
                if v6.fluid.fluid_enabled && v6.fluid.fluid_coupling > 0.0 {
                    let fx_imp = (ax_act * dt * v6.fluid.fluid_coupling) as f32;
                    let fy_imp = (ay_act * dt * v6.fluid.fluid_coupling) as f32;
                    for &(cell, w) in &footprints[i] {
                        if w > 0.0 {
                            self.field.planes[V6_PLANE_UX * n_cells + cell] += fx_imp * w;
                            self.field.planes[V6_PLANE_UY * n_cells + cell] += fy_imp * w;
                        }
                    }
                }

                // Long-range zero-self-collapse chemomechanical moat & symbiont force:
                // Project out self-scent M_for = M - max(b.M, 0)*b so an organism's own dense scent
                // produces IDENTICALLY ZERO self-collapse while NEVER masking neighboring rival scents!
                // - Rival foreign scent (aff_sig < 0.35): strong outward repulsion -> clean wide black moats!
                // - Evolved cross-feeder / predator (aff_sig > 0.35): chemotactic hunting across the moat!
                let mut fcx = 0.0_f64;
                let mut fcy = 0.0_f64;
                if chem_force_k > 0.0 {
                    let mut mf_gx = 0.0_f64;
                    let mut mf_gy = 0.0_f64;
                    for c in 0..V6_CHEM {
                        let mf = m_for_vec[c];
                        mf_gx += mf * f64::from(vis.l0_chem_gx[c]);
                        mf_gy += mf * f64::from(vis.l0_chem_gy[c]);
                    }
                    let inv_mf = (m_for2 + 0.01).sqrt().recip();
                    let aff_sig = (aff_for * inv_mf).clamp(-1.0, 1.0);
                    let chi = if aff_sig < 0.35 {
                        -1.6 * (0.35 - aff_sig)
                    } else {
                        0.90 * (aff_sig - 0.35)
                    };
                    fcx = chem_force_k * chi * (mf_gx * inv_mf);
                    fcy = chem_force_k * chi * (mf_gy * inv_mf);
                    let fcm = (fcx * fcx + fcy * fcy).sqrt();
                    let cap_fc = 2.5 * max_acc;
                    if fcm > cap_fc {
                        fcx *= cap_fc / fcm;
                        fcy *= cap_fc / fcm;
                    }
                }

                let ux = if v6.fluid.fluid_enabled {
                    f64::from(vis.fluid_u[0])
                } else {
                    0.0
                };
                let uy = if v6.fluid.fluid_enabled {
                    f64::from(vis.fluid_u[1])
                } else {
                    0.0
                };

                let ax = f_pair[i][0] + ax_act + fcx;
                let ay = f_pair[i][1] + ay_act + fcy + v6.fluid.gravity;
                let mut vx = ux + (o.vel[0] - ux + ax * dt) * drag_keep;
                let mut vy = uy + (o.vel[1] - uy + ay * dt) * drag_keep;

                // Unconditionally stable exponential Kelvin-Voigt viscoelastic shear coupling
                // relaxes touching tissue velocities together with zero checkerboard oscillation!
                let vw = visc_v[i][2];
                if g_visc > 0.0 && vw > 1e-6 {
                    let blend = 1.0 - (-g_visc * vw * dt).exp();
                    let nb_vx = visc_v[i][0] / vw;
                    let nb_vy = visc_v[i][1] / vw;
                    vx += (nb_vx - vx) * blend;
                    vy += (nb_vy - vy) * blend;
                }

                let spd = (vx * vx + vy * vy).sqrt();
                if spd > max_spd {
                    vx *= max_spd / spd;
                    vy *= max_spd / spd;
                }

                let mut nx = (o.pos[0] + vx * dt).rem_euclid(ww);
                let mut ny = if clamp_y {
                    let margin = (wh / gh as f64) * 1.1;
                    let raw_y = o.pos[1] + vy * dt;
                    if raw_y < margin {
                        vy = vy.abs() * 0.25;
                        margin
                    } else if raw_y > wh - margin {
                        vy = -vy.abs() * 0.25;
                        wh - margin
                    } else {
                        raw_y
                    }
                } else {
                    (o.pos[1] + vy * dt).rem_euclid(wh)
                };

                // Barrier wall reflection
                let gxi = ((nx / ww) * gw as f64).floor() as usize % gw;
                let gyi = (((ny / wh) * gh as f64).floor() as usize).min(gh - 1);
                if self.field.barrier[gyi * gw + gxi] != 0 {
                    nx = o.pos[0];
                    ny = o.pos[1];
                    vx = -vx * 0.3;
                    vy = -vy * 0.3;
                }
                o.pos = [nx, ny];
                o.vel = [vx, vy];
            }

            // 5. Post-motion paid active secretion into E_organic + M[0..8]
            let post_fp = self.field.cic_footprint(o.pos[0], o.pos[1]);
            if o.energy > 1e-9 && v6.fluid.chem_enabled && v6.fluid.active_emit_energy_rate > 0.0 {
                let emit_req = (v6.fluid.active_emit_energy_rate * dt * f64::from(act.emit_rate))
                    .min(0.25 * o.energy);
                if emit_req > 1e-8 {
                    o.energy -= emit_req;
                    secretion_flow += emit_req;
                    let mut sig_dir = [0.0_f32; V6_CHEM];
                    for c in 0..V6_CHEM {
                        sig_dir[c] = o.expressed_chem[c] + 0.6 * act.emit_chem_delta[c];
                    }
                    let sig_unit = normalize8_v6(sig_dir);
                    deposit_organic_and_chem(
                        &mut self.field,
                        &post_fp,
                        emit_req,
                        (emit_req * v6.fluid.emit_signal_per_energy) as f32,
                        sig_unit,
                    );
                }
            }

            // 6. Death check or atomic mitosis
            if o.energy <= 1e-9 {
                let corpse_e = o.energy + o.struct_energy;
                if corpse_e > 0.0 {
                    deposit_organic_and_chem(
                        &mut self.field,
                        &post_fp,
                        corpse_e,
                        (corpse_e * v6.fluid.emit_signal_per_energy * 0.5) as f32,
                        o.expressed_chem,
                    );
                }
                deaths += 1;
                live_count = live_count.saturating_sub(1);
                continue;
            }

            o.age_ticks = o.age_ticks.saturating_add(1);
            o.cooldown_ticks = o.cooldown_ticks.saturating_sub(1);
            o.last_de = (o.energy - e_pre_tick[i]) as f32;

            // Reproduction attempt
            let min_before = cfg.reproduction.minimum_parent_energy_before_attempt;
            if o.cooldown_ticks == 0 && o.energy >= min_before {
                let blk = rng.block(Address {
                    stream: Stream::Birth,
                    entity: o.id.get(),
                    ordinal: next_tick_u64,
                    lane: birth_lane,
                    draw: 0,
                });
                let prob = 1.0
                    - (-cfg.reproduction.maximum_attempt_rate_per_second
                        * f64::from(act.repro_gate)
                        * dt)
                        .exp();
                if half_open_unit(blk[0]) < prob {
                    let avail = o.energy - cfg.costs.birth_energy;
                    let share = cfg.reproduction.minimum_child_fraction
                        + (cfg.reproduction.maximum_child_fraction
                            - cfg.reproduction.minimum_child_fraction)
                            * f64::from(act.child_share_frac);
                    let child_total_e = avail * share;
                    let parent_after = avail - child_total_e;
                    let child_r = (o.radius * 0.85).clamp(r_min, r_max);
                    let cr_ratio = child_r / r0;
                    let child_struct = (v6.tissue.struct_energy_base * cr_ratio * cr_ratio)
                        .min(0.45 * child_total_e);
                    let child_energy = child_total_e - child_struct;
                    let child_actual_r = if v6.tissue.struct_energy_base > 0.0 {
                        (r0 * (child_struct / v6.tissue.struct_energy_base).sqrt())
                            .clamp(r_min, r_max)
                    } else {
                        r0
                    };

                    if child_energy >= cfg.reproduction.minimum_child_energy
                        && parent_after >= cfg.reproduction.minimum_parent_energy_after_split
                    {
                        if live_count < max_pop {
                            let child_id = OrganismId::new(self.next_org_id);
                            self.next_org_id += 1;
                            let is_interior = contacts_total[i] >= 2;
                            let child_genome = if fresh_offspring {
                                founder_v6_genome(cfg.seed, child_id, self.shape, &v6)?
                            } else {
                                mutate_v6_child(
                                    cfg.seed,
                                    child_id,
                                    next_tick_u64,
                                    &o.genome,
                                    is_interior,
                                    fixed_controller,
                                    &v6,
                                )?
                            };

                            let div_ang = wrap_angle(o.heading + f64::from(act.divide_angle));
                            let sep = (o.radius + child_actual_r) * 0.92;
                            let mut cx = (o.pos[0] + div_ang.cos() * sep).rem_euclid(ww);
                            let mut cy = if clamp_y {
                                let margin = (wh / gh as f64) * 1.1;
                                (o.pos[1] + div_ang.sin() * sep).clamp(margin, wh - margin)
                            } else {
                                (o.pos[1] + div_ang.sin() * sep).rem_euclid(wh)
                            };
                            let cgx = ((cx / ww) * gw as f64).floor() as usize % gw;
                            let cgy = (((cy / wh) * gh as f64).floor() as usize).min(gh - 1);
                            if self.field.barrier[cgy * gw + cgx] != 0 {
                                cx = o.pos[0];
                                cy = o.pos[1];
                            }

                            let mut child_h = [0.0_f32; V6_REC_LEN];
                            for c in 0..V6_REC_LEN {
                                child_h[c] =
                                    (o.h[c] + o.genome.epigenetic_kick[c]).clamp(-1.0, 1.0);
                            }
                            let child_ceff =
                                expressed_chem_v6(child_genome.base_chem, child_h, alpha_epi);

                            o.energy = parent_after;
                            o.cooldown_ticks = cooldown_ticks_val;
                            dissipated += cfg.costs.birth_energy;

                            newborn_list.push(V6Organism {
                                id: child_id,
                                lineage: o.lineage,
                                generation: o.generation.saturating_add(1),
                                age_ticks: 0,
                                cooldown_ticks: cooldown_ticks_val,
                                pos: [cx, cy],
                                vel: o.vel,
                                heading: div_ang,
                                radius: child_actual_r,
                                energy: child_energy,
                                struct_energy: child_struct,
                                last_de: 0.0,
                                last_contacts: contacts_total[i],
                                last_armor: o.last_armor,
                                last_bite: o.last_bite,
                                h: child_h,
                                expressed_chem: child_ceff,
                                genome: child_genome,
                            });
                            live_count += 1;
                            births += 1;
                            if is_interior {
                                somatic_births += 1;
                            }
                        } else {
                            refused_births += 1;
                        }
                    }
                }
            }

            survivors.push(o);
        }

        survivors.extend(newborn_list);
        self.organisms = survivors;
        self.tick = next_tick;

        let fe = self.field.total_conserved_energy();
        let oe = self.total_organism_energy();
        let e_after = fe + oe;
        let ledger_residual = (e_after - e_before) - (field_ledger.injected - dissipated);

        Ok(V6TickSummary {
            tick: next_tick_u64,
            population: self.organisms.len(),
            births,
            somatic_births,
            deaths,
            refused_births,
            field_energy: fe,
            organism_energy: oe,
            injected: field_ledger.injected,
            dissipated,
            ledger_residual,
            vascular_flow,
            predation_flow,
            secretion_flow,
        })
    }

    /// Encode self-contained Checkpoint v8 (`FLV6FILE` + canonical TOML + `FLV6CK08`).
    #[must_use]
    pub fn encode_checkpoint_v8(&self) -> Vec<u8> {
        let toml = self.validated.canonical_toml();
        let toml_bytes = toml.as_bytes();
        let payload = self.encode_payload_v8();
        let mut out = Vec::with_capacity(16 + toml_bytes.len() + payload.len());
        out.extend_from_slice(&V6_FILE_MAGIC);
        out.extend_from_slice(&WORLD_V6_CHUNK_VERSION.to_le_bytes());
        out.extend_from_slice(&(toml_bytes.len() as u32).to_le_bytes());
        out.extend_from_slice(toml_bytes);
        out.extend_from_slice(&payload);
        out
    }

    /// Decode self-contained Checkpoint v8 (`FLV6FILE`).
    ///
    /// # Errors
    /// Returns [`CoreError`] on magic/schema mismatch or EOF.
    pub fn decode_checkpoint_v8(bytes: &[u8]) -> Result<Self, CoreError> {
        if bytes.len() < 16 || bytes[..8] != V6_FILE_MAGIC {
            return Err(CoreError::LayoutMismatch {
                buffer: "v6 checkpoint",
                detail: "invalid FLV6FILE magic".to_owned(),
            });
        }
        let ver = u32::from_le_bytes([bytes[8], bytes[9], bytes[10], bytes[11]]);
        if ver != WORLD_V6_CHUNK_VERSION {
            return Err(CoreError::LayoutMismatch {
                buffer: "v6 checkpoint",
                detail: format!("expected chunk version {WORLD_V6_CHUNK_VERSION}, got {ver}"),
            });
        }
        let toml_len = u32::from_le_bytes([bytes[12], bytes[13], bytes[14], bytes[15]]) as usize;
        let toml_end = 16_usize.checked_add(toml_len).ok_or(CoreError::Overflow {
            quantity: "v6 checkpoint toml",
        })?;
        if toml_end > bytes.len() {
            return Err(CoreError::LayoutMismatch {
                buffer: "v6 checkpoint",
                detail: "truncated canonical TOML".to_owned(),
            });
        }
        let toml_str =
            core::str::from_utf8(&bytes[16..toml_end]).map_err(|e| CoreError::LayoutMismatch {
                buffer: "v6 checkpoint toml",
                detail: e.to_string(),
            })?;
        let validated = ValidatedConfig::from_toml(toml_str)?;
        let mut world = Self::new(validated)?;
        world.decode_payload_v8(&bytes[toml_end..])?;
        Ok(world)
    }

    fn encode_payload_v8(&self) -> Vec<u8> {
        let mut out = Vec::with_capacity(
            64 + self.field.planes.len() * 4
                + self.organisms.len() * (160 + self.shape.total_params * 2),
        );
        out.extend_from_slice(&V6_CKPT_MAGIC);
        out.extend_from_slice(&self.tick.get().to_le_bytes());
        out.extend_from_slice(&self.next_org_id.to_le_bytes());
        out.extend_from_slice(&(self.field.width as u32).to_le_bytes());
        out.extend_from_slice(&(self.field.height as u32).to_le_bytes());
        out.extend_from_slice(&(self.shape.hidden as u32).to_le_bytes());
        out.extend_from_slice(&(self.organisms.len() as u32).to_le_bytes());
        for &v in &self.field.planes {
            out.extend_from_slice(&v.to_le_bytes());
        }
        for o in &self.organisms {
            out.extend_from_slice(&o.id.get().to_le_bytes());
            out.extend_from_slice(&o.lineage.get().to_le_bytes());
            out.extend_from_slice(&o.generation.to_le_bytes());
            out.extend_from_slice(&o.age_ticks.to_le_bytes());
            out.extend_from_slice(&o.cooldown_ticks.to_le_bytes());
            out.extend_from_slice(&u32::from(o.last_contacts).to_le_bytes());
            out.extend_from_slice(&o.pos[0].to_le_bytes());
            out.extend_from_slice(&o.pos[1].to_le_bytes());
            out.extend_from_slice(&o.vel[0].to_le_bytes());
            out.extend_from_slice(&o.vel[1].to_le_bytes());
            out.extend_from_slice(&o.heading.to_le_bytes());
            out.extend_from_slice(&o.radius.to_le_bytes());
            out.extend_from_slice(&o.energy.to_le_bytes());
            out.extend_from_slice(&o.struct_energy.to_le_bytes());
            out.extend_from_slice(&o.last_de.to_le_bytes());
            out.extend_from_slice(&o.last_armor.to_le_bytes());
            out.extend_from_slice(&o.last_bite.to_le_bytes());
            out.extend_from_slice(&o.genome.base_radius_gene.to_le_bytes());
            for &x in &o.h {
                out.extend_from_slice(&x.to_le_bytes());
            }
            for &x in &o.genome.base_chem {
                out.extend_from_slice(&x.to_le_bytes());
            }
            for &x in &o.genome.affinity {
                out.extend_from_slice(&x.to_le_bytes());
            }
            for &x in &o.genome.epigenetic_kick {
                out.extend_from_slice(&x.to_le_bytes());
            }
            for &w in &o.genome.weights_f16 {
                out.extend_from_slice(&w.to_le_bytes());
            }
        }
        out
    }

    fn decode_payload_v8(&mut self, bytes: &[u8]) -> Result<(), CoreError> {
        let mut pos = 0_usize;
        let read = |pos: &mut usize, n: usize| -> Result<&[u8], CoreError> {
            let end = pos.checked_add(n).ok_or(CoreError::Overflow {
                quantity: "v6 ckpt decode",
            })?;
            bytes
                .get(*pos..end)
                .inspect(|_| {
                    *pos = end;
                })
                .ok_or_else(|| CoreError::LayoutMismatch {
                    buffer: "v6 ckpt payload",
                    detail: "unexpected EOF".to_owned(),
                })
        };
        if read(&mut pos, 8)? != V6_CKPT_MAGIC {
            return Err(CoreError::LayoutMismatch {
                buffer: "v6 ckpt payload",
                detail: "invalid FLV6CK08 magic".to_owned(),
            });
        }
        let r_u32 = |p: &mut usize| -> Result<u32, CoreError> {
            let s = read(p, 4)?;
            Ok(u32::from_le_bytes([s[0], s[1], s[2], s[3]]))
        };
        let r_u64 = |p: &mut usize| -> Result<u64, CoreError> {
            let s = read(p, 8)?;
            Ok(u64::from_le_bytes([
                s[0], s[1], s[2], s[3], s[4], s[5], s[6], s[7],
            ]))
        };
        let r_f32 = |p: &mut usize| -> Result<f32, CoreError> { Ok(f32::from_bits(r_u32(p)?)) };
        let r_f64 = |p: &mut usize| -> Result<f64, CoreError> { Ok(f64::from_bits(r_u64(p)?)) };

        let tick = Tick::new(r_u64(&mut pos)?);
        let next_org_id = r_u64(&mut pos)?;
        let gw = r_u32(&mut pos)? as usize;
        let gh = r_u32(&mut pos)? as usize;
        let h_width = r_u32(&mut pos)? as usize;
        let n_org = r_u32(&mut pos)? as usize;
        if gw != self.field.width || gh != self.field.height || h_width != self.shape.hidden {
            return Err(CoreError::LayoutMismatch {
                buffer: "v6 ckpt header",
                detail: "grid or hidden width mismatch".to_owned(),
            });
        }
        let n_planes = V6_PLANES * gw * gh;
        let mut planes = Vec::with_capacity(n_planes);
        for _ in 0..n_planes {
            planes.push(r_f32(&mut pos)?);
        }
        let alpha_epi = self.v6.tissue.epi_modulation_strength as f32;
        let mut organisms = Vec::with_capacity(n_org);
        for _ in 0..n_org {
            let id = OrganismId::new(r_u64(&mut pos)?);
            let lineage = LineageId::new(r_u64(&mut pos)?);
            let generation = r_u32(&mut pos)?;
            let age_ticks = r_u32(&mut pos)?;
            let cooldown_ticks = r_u32(&mut pos)?;
            let last_contacts = r_u32(&mut pos)?.min(u32::from(u16::MAX)) as u16;
            let px = r_f64(&mut pos)?;
            let py = r_f64(&mut pos)?;
            let vx = r_f64(&mut pos)?;
            let vy = r_f64(&mut pos)?;
            let heading = r_f64(&mut pos)?;
            let radius = r_f64(&mut pos)?;
            let energy = r_f64(&mut pos)?;
            let struct_energy = r_f64(&mut pos)?;
            let last_de = r_f32(&mut pos)?;
            let last_armor = r_f32(&mut pos)?;
            let last_bite = r_f32(&mut pos)?;
            let base_radius_gene = r_f32(&mut pos)?;
            let mut h = [0.0_f32; V6_REC_LEN];
            for slot in &mut h {
                *slot = r_f32(&mut pos)?;
            }
            let mut base_chem = [0.0_f32; V6_CHEM];
            for slot in &mut base_chem {
                *slot = r_f32(&mut pos)?;
            }
            let mut affinity = [0.0_f32; V6_CHEM];
            for slot in &mut affinity {
                *slot = r_f32(&mut pos)?;
            }
            let mut epigenetic_kick = [0.0_f32; V6_REC_LEN];
            for slot in &mut epigenetic_kick {
                *slot = r_f32(&mut pos)?;
            }
            let mut weights_f16 = Vec::with_capacity(self.shape.total_params);
            for _ in 0..self.shape.total_params {
                let s = read(&mut pos, 2)?;
                weights_f16.push(u16::from_le_bytes([s[0], s[1]]));
            }
            let expressed_chem = expressed_chem_v6(base_chem, h, alpha_epi);
            organisms.push(V6Organism {
                id,
                lineage,
                generation,
                age_ticks,
                cooldown_ticks,
                pos: [px, py],
                vel: [vx, vy],
                heading,
                radius,
                energy,
                struct_energy,
                last_de,
                last_contacts,
                last_armor,
                last_bite,
                h,
                expressed_chem,
                genome: V6Genome {
                    base_chem,
                    affinity,
                    base_radius_gene,
                    epigenetic_kick,
                    weights_f16,
                },
            });
        }
        self.replace_state(tick, next_org_id, planes, organisms)
    }
}

fn rebuild_density(field: &mut V6FieldState, organisms: &[V6Organism], r0: f64) {
    field.density.fill(0.0);
    let inv_r0_2 = (r0 * r0).max(1e-8).recip();
    for o in organisms {
        let area = (o.radius * o.radius * inv_r0_2).clamp(0.1, 16.0) as f32;
        let fp = field.cic_footprint(o.pos[0], o.pos[1]);
        for &(cell, w) in &fp {
            if w > 0.0 {
                field.density[cell] += area * w;
            }
        }
    }
}

fn deposit_chem_only(
    field: &mut V6FieldState,
    fp: &[(usize, f32); 4],
    amp: f32,
    dir: [f32; V6_CHEM],
) {
    let n = field.cell_count();
    for &(cell, w) in fp {
        if w <= 0.0 {
            continue;
        }
        let scale = amp * w;
        for (c, &dc) in dir.iter().enumerate().take(V6_CHEM) {
            let idx = (V6_PLANE_CHEM0 + c) * n + cell;
            field.planes[idx] = (field.planes[idx] + scale * dc).clamp(-64.0, 64.0);
        }
    }
}

fn deposit_organic_and_chem(
    field: &mut V6FieldState,
    fp: &[(usize, f32); 4],
    energy: f64,
    chem_amp: f32,
    dir: [f32; V6_CHEM],
) {
    let n = field.cell_count();
    for &(cell, w) in fp {
        if w <= 0.0 {
            continue;
        }
        let add_e = (energy * f64::from(w)) as f32;
        field.planes[V6_PLANE_E_ORG * n + cell] += add_e;
        let scale = chem_amp * w;
        for (c, &dc) in dir.iter().enumerate().take(V6_CHEM) {
            let idx = (V6_PLANE_CHEM0 + c) * n + cell;
            field.planes[idx] = (field.planes[idx] + scale * dc).clamp(-64.0, 64.0);
        }
    }
}

#[inline]
fn min_image_v6(x0: f64, y0: f64, x1: f64, y1: f64, ww: f64, wh: f64, clamp_y: bool) -> (f64, f64) {
    let mut dx = x1 - x0;
    if dx > 0.5 * ww {
        dx -= ww;
    } else if dx < -0.5 * ww {
        dx += ww;
    }
    let mut dy = y1 - y0;
    if !clamp_y {
        if dy > 0.5 * wh {
            dy -= wh;
        } else if dy < -0.5 * wh {
            dy += wh;
        }
    }
    (dx, dy)
}

#[inline]
fn wrap_angle(a: f64) -> f64 {
    let mut x = (a + core::f64::consts::PI).rem_euclid(TAU) - core::f64::consts::PI;
    if x < -core::f64::consts::PI {
        x += TAU;
    }
    x
}

/// Pairwise Newton's-3rd-law diagnostic helper (for unit tests).
#[must_use]
#[allow(clippy::too_many_arguments)]
pub fn v6_pair_force_test(
    d: f64,
    r_i: f64,
    r_j: f64,
    v_i: [f64; 2],
    v_j: [f64; 2],
    c_i: [f32; V6_CHEM],
    c_j: [f32; V6_CHEM],
    act_i: &V6DecodedAction,
    act_j: &V6DecodedAction,
    v6: &V6Config,
) -> ([f64; 2], [f64; 2]) {
    let rij = r_i + r_j;
    let adh_mult = v6.tissue.adhesion_range_mult;
    let max_r = rij * adh_mult;
    let mut f_ij = [0.0_f64; 2];
    if d > 1e-8 && d < max_r {
        if d < rij && v6.tissue.repulsion_stiffness > 0.0 {
            let ov = (1.0 - d / rij).max(0.0);
            f_ij[0] += -v6.tissue.repulsion_stiffness * ov * ov.sqrt();
        }
        if v6.tissue.adhesion_enabled && d >= rij {
            let s = (d - rij) / (rij * (adh_mult - 1.0)).max(1e-6);
            let w_adh = 4.0 * s * (1.0 - s);
            let same = f64::from(dot8_v6(c_i, c_j)).max(0.0);
            let kin = 0.5
                * (f64::from(act_i.adhesion_kin) + f64::from(act_j.adhesion_kin))
                * v6.tissue.adhesion_kin_strength
                * same;
            let het = 0.5
                * (f64::from(act_i.adhesion_hetero) + f64::from(act_j.adhesion_hetero))
                * v6.tissue.adhesion_hetero_strength
                * (1.0 - same);
            f_ij[0] += w_adh * (kin + het);
        }
        let visc_r = 1.25 * rij;
        if v6.tissue.viscoelastic_damping > 0.0 && d < visc_r {
            let wv = 1.0 - d / visc_r;
            f_ij[0] += v6.tissue.viscoelastic_damping * wv * (v_j[0] - v_i[0]);
            f_ij[1] += v6.tissue.viscoelastic_damping * wv * (v_j[1] - v_i[1]);
        }
    }
    (f_ij, [-f_ij[0], -f_ij[1]])
}
