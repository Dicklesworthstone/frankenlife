//! Reference CPU oracle and Checkpoint v9 (`FLV7FILE` / `FLV7CK09`) container for
//! `field-ecology-v7` ("Excitable Neural Particle-Tissue").
//!
//! Strips away V6's over-prescribed biological patchwork (zero `biofilm_coop`
//! clumping hack, zero `visco = 12` molasses glue, zero forced `M_for = 44`
//! isolation wall) in favor of lean, expressive first-principles mechanics:
//! 1. Soft Hertzian steric core (`d < 2 r_0`, exact Newton's 3rd law) +
//!    asymmetric heritable Particle-Life drive `s_i^T K_i s_j` (`2 r_0 <= d < R_int`),
//!    making 1-cell membranes, hollow lumens, concentric rings, filaments,
//!    and streaming internal tissues physically stable equilibria.
//! 2. Compact 4-aligned independent `28 -> H -> 12` F16 recurrent controller
//!    with directional neighbor sensing & forward-minus-back neighbor signal
//!    gradients (propagating travelling bioelectric waves across tissues).
//! 3. Lean 6-plane field (`E_amb`, `E_org`, `C_0..C_3`) + dynamic oases/sunlight
//!    + directional forward-cone predation + conservative gap-junction sharing
//!    + viability-floor corpse lysis + somatic/germline/crossover heredity.

use core::f64::consts::TAU;

use flife_core::canonical::Sha256Digest;
use flife_core::clock::Tick;
use flife_core::ids::{LineageId, OrganismId};
use flife_core::model::{
    FIELD_ECOLOGY_V7_CHEMISTRY_ONLY, FIELD_ECOLOGY_V7_FIXED_CONTROLLER,
    FIELD_ECOLOGY_V7_FRESH_OFFSPRING,
};
use flife_core::rng::{Address, Lane, LaneKind, SemanticRng, Stream, half_open_unit};
use flife_core::v7::{V7Config, WORLD_V7_CHUNK_VERSION};
use flife_core::{CoreError, ValidatedConfig};
use flife_field::v7::{
    V7_PLANE_E_AMB, V7_PLANE_E_ORG, V7_PLANE_SCENT0, V7_PLANES, V7_SCENT, V7FieldState,
};
use flife_genome::v7_mutation::{V7Genome, founder_v7_genome, mutate_v7_child};
use flife_neural::v7_abi::{
    V7_INPUT_LEN, V7_K_LEN, V7_RAW_OUT_LEN, V7_STATE_LEN, V7BrainShape, V7DecodedAction,
    decode_v7_action, dot4_v7, eval_v7_controller_f16, interact_affinity_v7,
};

/// File-level magic for self-contained V7 checkpoints (`FLV7FILE`).
pub const V7_FILE_MAGIC: [u8; 8] = *b"FLV7FILE";
/// Inner binary chunk magic for Checkpoint v9 (`FLV7CK09`).
pub const V7_CKPT_MAGIC: [u8; 8] = *b"FLV7CK09";

/// Viability floor: cells dropping below this energy lyse and recycle 100% into `E_org` (`INV-03`).
pub const V7_LYSIS_ENERGY_FLOOR: f64 = 0.35;

/// One live organism in `field-ecology-v7`.
#[derive(Debug, Clone)]
pub struct V7Organism {
    /// Stable monotonic organism identity (`INV-07`).
    pub id: OrganismId,
    /// Root founding lineage identity (preserved across births; used for tournament tracking).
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
    /// Body heading angle in `[-pi, pi]`.
    pub heading: f64,
    /// Usable metabolic energy (`> V7_LYSIS_ENERGY_FLOOR` for every committed live cell).
    pub energy: f64,
    /// Net energy delta over previous tick (for sensory input).
    pub last_de: f32,
    /// Touching/interacting neighbor count on last tick.
    pub last_contacts: u16,
    /// Kin neighbor count on last tick.
    pub last_kin_contacts: u16,
    /// Last decoded predation effort in `[0, 1]`.
    pub last_bite: f32,
    /// Last decoded gap-junction sharing gate in `[0, 1]`.
    pub last_share: f32,
    /// 4D live excitable bioelectric/phenotype state `s[0..4]` in `[-1, 1]^4`.
    pub state: [f32; V7_STATE_LEN],
    /// Previous tick's `state` (enables exact temporal excitability measurement).
    pub prev_state: [f32; V7_STATE_LEN],
    /// Independent heritable genome (`gene_id`, `interact_k[16]`, `weights_f16`).
    pub genome: V7Genome,
}

/// Telemetry and `INV-03` ledger summary for one committed V7 tick.
#[derive(Debug, Clone, Copy, Default)]
pub struct V7TickSummary {
    /// Committed tick after advance.
    pub tick: u64,
    /// Live organism count.
    pub population: usize,
    /// Births committed on this tick.
    pub births: u64,
    /// Clonal somatic births on this tick.
    pub somatic_births: u64,
    /// Deaths (lyses) collected on this tick.
    pub deaths: u64,
    /// Capacity-refused births (`INV-12`).
    pub refused_births: u64,
    /// Conserved field energy (`E_amb + E_org`).
    pub field_energy: f64,
    /// Conserved organism energy (`sum(E_i)`).
    pub organism_energy: f64,
    /// Primary ambient energy injected (`C.17`).
    pub injected: f64,
    /// Total dissipated energy (decay + basal + work + bite maintenance + birth cost).
    pub dissipated: f64,
    /// Exact `INV-03` residual: `(E_after - E_before) - (injected - dissipated)`.
    pub ledger_residual: f64,
    /// Total conservative gap-junction ATP shared this tick.
    pub share_flow: f64,
    /// Total contact predation energy extracted this tick.
    pub predation_flow: f64,
}

/// Authoritative CPU reference world for `field-ecology-v7`.
#[derive(Debug, Clone)]
pub struct V7World {
    validated: ValidatedConfig,
    v7: V7Config,
    shape: V7BrainShape,
    tick: Tick,
    next_org_id: u64,
    /// 6-plane continuous field (`E_amb`, `E_org`, `C_0..C_3`).
    pub field: V7FieldState,
    organisms: Vec<V7Organism>,
}

impl V7World {
    /// Initialize a fresh V7 world from a validated configuration (`INV-11`).
    ///
    /// # Errors
    /// Returns [`CoreError`] if config is not V7 or allocation fails.
    pub fn new(validated: ValidatedConfig) -> Result<Self, CoreError> {
        let cfg = validated.config();
        let Some(v7) = cfg.v7.clone() else {
            return Err(CoreError::LayoutMismatch {
                buffer: "v7 config",
                detail: "missing [v7] section".to_owned(),
            });
        };
        let h = cfg.controller.hidden_widths.first().copied().unwrap_or(12);
        let shape = V7BrainShape::new(h)?;

        let gw = cfg.world.grid_width as usize;
        let gh = cfg.world.grid_height as usize;
        let ww = cfg.world.width;
        let wh = cfg.world.height;

        let init_e = (v7.ecology.power_per_area * 10.0).clamp(0.05, 30.0) as f32;
        let mut field = V7FieldState::new(gw, gh, ww, wh, &v7, init_e)?;

        let n_init = cfg.population.initial_count as usize;
        let rng = SemanticRng::new(cfg.seed);
        let pos_lane = Lane::new(0, LaneKind::Position, 0)?;

        let mut organisms = Vec::with_capacity(n_init);
        for idx in 0..n_init {
            let id = OrganismId::new(idx as u64 + 1);
            let lineage = LineageId::new(idx as u64 + 1);
            let genome = founder_v7_genome(cfg.seed, id, shape)?;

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

            // Initialize state near gene_id so distinct founder lineages show immediate state diversity
            let s_init = [
                genome.gene_id[0].clamp(-1.0, 1.0),
                genome.gene_id[1].clamp(-1.0, 1.0),
                genome.gene_id[2].clamp(-1.0, 1.0),
                genome.gene_id[3].clamp(-1.0, 1.0),
            ];

            organisms.push(V7Organism {
                id,
                lineage,
                generation: 0,
                age_ticks: 0,
                cooldown_ticks: 0,
                pos: [px, py],
                vel: [0.0, 0.0],
                heading,
                energy: cfg.population.initial_energy.max(V7_LYSIS_ENERGY_FLOOR + 0.5),
                last_de: 0.0,
                last_contacts: 0,
                last_kin_contacts: 0,
                last_bite: 0.0,
                last_share: 0.0,
                state: s_init,
                prev_state: s_init,
                genome,
            });
        }

        rebuild_density_v7(&mut field, &organisms);

        Ok(Self {
            validated,
            v7,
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

    /// V7 config block.
    #[must_use]
    pub const fn v7_config(&self) -> &V7Config {
        &self.v7
    }

    /// Brain shape (`28 -> H -> 12`).
    #[must_use]
    pub const fn shape(&self) -> V7BrainShape {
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
    pub fn organisms(&self) -> &[V7Organism] {
        &self.organisms
    }

    /// Mutable live organisms slice (for unit tests, tournament arena setup & GPU sync).
    pub fn organisms_mut(&mut self) -> &mut Vec<V7Organism> {
        &mut self.organisms
    }

    /// Total conserved organism energy (`sum(E_i)`).
    #[must_use]
    pub fn total_organism_energy(&self) -> f64 {
        self.organisms.iter().map(|o| o.energy).sum()
    }

    /// Replace committed state from GPU download, checkpoint restore, or tournament setup.
    ///
    /// # Errors
    /// Returns [`CoreError`] if field length mismatches.
    pub fn replace_state(
        &mut self,
        tick: Tick,
        next_org_id: u64,
        planes: Vec<f32>,
        organisms: Vec<V7Organism>,
    ) -> Result<(), CoreError> {
        let expected = V7_PLANES * self.field.gw * self.field.gh;
        if planes.len() != expected {
            return Err(CoreError::LayoutMismatch {
                buffer: "v7 field planes",
                detail: format!("expected {expected} floats, got {}", planes.len()),
            });
        }
        self.tick = tick;
        self.next_org_id = next_org_id;
        self.field.planes = planes;
        self.organisms = organisms;
        rebuild_density_v7(&mut self.field, &self.organisms);
        Ok(())
    }

    /// Canonical SHA-256 digest of committed state (sorted by organism ID).
    #[must_use]
    pub fn state_digest(&self) -> Sha256Digest {
        let mut h = flife_core::Sha256Stream::new();
        h.update(&V7_CKPT_MAGIC);
        h.update(&self.tick.get().to_le_bytes());
        h.update(&(self.organisms.len() as u64).to_le_bytes());
        for &v in &self.field.planes {
            h.update(&v.to_bits().to_le_bytes());
        }
        let mut order: Vec<usize> = (0..self.organisms.len()).collect();
        order.sort_unstable_by_key(|&i| self.organisms[i].id.get());
        for i in order {
            let o = &self.organisms[i];
            h.update(&o.id.get().to_le_bytes());
            h.update(&o.lineage.get().to_le_bytes());
            h.update(&o.generation.to_le_bytes());
            h.update(&o.age_ticks.to_le_bytes());
            h.update(&(o.pos[0] as f32).to_bits().to_le_bytes());
            h.update(&(o.pos[1] as f32).to_bits().to_le_bytes());
            h.update(&(o.vel[0] as f32).to_bits().to_le_bytes());
            h.update(&(o.vel[1] as f32).to_bits().to_le_bytes());
            h.update(&(o.energy as f32).to_bits().to_le_bytes());
            for &s in &o.state {
                h.update(&s.to_bits().to_le_bytes());
            }
            for &g in &o.genome.gene_id {
                h.update(&g.to_bits().to_le_bytes());
            }
        }
        h.finish()
    }

    /// Advance the world by one authoritative tick (`INV-01..07`, `INV-09..15`).
    ///
    /// # Errors
    /// Returns [`CoreError`] on RNG lane errors.
    #[expect(
        clippy::too_many_lines,
        reason = "ordered 5-phase reference tick kept contiguous for Gate G4 parity auditing"
    )]
    pub fn step(&mut self) -> Result<V7TickSummary, CoreError> {
        let cfg = self.validated.config().clone();
        let v7 = self.v7.clone();
        let dt = f64::from(cfg.world.tick_numerator) / f64::from(cfg.world.tick_denominator);
        let next_tick = self.tick.get().saturating_add(1);
        let ww = self.field.ww;
        let wh = self.field.wh;
        let clamp_y = self.field.clamp_y;
        let gw = self.field.gw;
        let gh = self.field.gh;
        let n_cells = gw * gh;

        let e_before = self.field.total_energy() + self.total_organism_energy();

        // ── Phase 0: 6-Plane Field Transport + Exact C.17 Source Injection ──
        let (injected, mut dissipated) =
            self.field
                .step_transport_and_sources(cfg.seed, next_tick, dt, &v7);

        let n_org = self.organisms.len();
        if n_org == 0 {
            self.tick = Tick::new(next_tick);
            let fe = self.field.total_energy();
            return Ok(V7TickSummary {
                tick: next_tick,
                population: 0,
                field_energy: fe,
                organism_energy: 0.0,
                injected,
                dissipated,
                ledger_residual: (fe - e_before) - (injected - dissipated),
                ..V7TickSummary::default()
            });
        }

        // ── Spatial Hash Grid covering full interaction_radius ──
        let r0 = v7.physics.cell_radius;
        let r_int = v7.physics.interaction_radius.max(2.0 * r0 + 0.1);
        let bx = ((ww / r_int).floor() as usize).clamp(4, 512);
        let by = ((wh / r_int).floor() as usize).clamp(4, 512);
        let mut head = vec![usize::MAX; bx * by];
        let mut next = vec![usize::MAX; n_org];
        for (i, o) in self.organisms.iter().enumerate() {
            let ix = ((o.pos[0] / ww).rem_euclid(1.0) * (bx as f64)).floor() as usize % bx;
            let iy = if clamp_y {
                (((o.pos[1] / wh).clamp(0.0, 1.0 - 1e-9) * (by as f64)).floor() as usize)
                    .min(by - 1)
            } else {
                ((o.pos[1] / wh).rem_euclid(1.0) * (by as f64)).floor() as usize % by
            };
            let b = iy * bx + ix;
            next[i] = head[b];
            head[b] = i;
        }

        let chem_only = cfg.model == FIELD_ECOLOGY_V7_CHEMISTRY_ONLY;
        let fresh_offspring = cfg.model == FIELD_ECOLOGY_V7_FRESH_OFFSPRING;
        let fixed_controller = cfg.model == FIELD_ECOLOGY_V7_FIXED_CONTROLLER;

        // ── Phase 1: Directional Neighborhood Sensing + 28->H->12 Brain + Excitable State ──
        let mut actions: Vec<V7DecodedAction> = Vec::with_capacity(n_org);
        let mut contacts_total = vec![0_u16; n_org];
        let mut contacts_kin = vec![0_u16; n_org];
        let mut best_mate = vec![usize::MAX; n_org];
        let mut s_next_buf = vec![[0.0_f32; V7_STATE_LEN]; n_org];
        let mut scent_grads = vec![[0.0_f32; 2]; n_org];
        let mut niche_effs = vec![0.62_f64; n_org];

        let s_rate = v7.physics.state_update_rate as f32;
        let excitable = v7.physics.excitable_signaling;
        let max_spd = v7.physics.max_speed.max(1e-3) as f32;
        let r_int2 = r_int * r_int;
        let r_mate2 = (2.8 * r0) * (2.8 * r0);

        for i in 0..n_org {
            let oi = &self.organisms[i];
            let ix0 = (((oi.pos[0] / ww) * bx as f64).floor() as isize).rem_euclid(bx as isize);
            let iy0 = if clamp_y {
                (((oi.pos[1] / wh) * by as f64).floor() as isize).clamp(0, by as isize - 1)
            } else {
                (((oi.pos[1] / wh) * by as f64).floor() as isize).rem_euclid(by as isize)
            };
            let cos_h = oi.heading.cos() as f32;
            let sin_h = oi.heading.sin() as f32;
            let rot_fwd = |gx: f32, gy: f32| -> f32 { gx * cos_h + gy * sin_h };
            let rot_lat = |gx: f32, gy: f32| -> f32 { -gx * sin_h + gy * cos_h };

            let mut kin_cnt = 0_u32;
            let mut nonkin_cnt = 0_u32;
            let mut kin_gx = 0.0_f32;
            let mut kin_gy = 0.0_f32;
            let mut nonkin_gx = 0.0_f32;
            let mut nonkin_gy = 0.0_f32;
            let mut s_sum = [0.0_f32; V7_STATE_LEN];
            let mut s_grad_fwd = [0.0_f32; V7_STATE_LEN];
            let mut w_nb_sum = 0.0_f32;
            let mut best_m = usize::MAX;
            let mut best_m_d2 = r_mate2;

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
                    let mut scanned = 0_u32;
                    while j != usize::MAX && scanned < 80 {
                        scanned += 1;
                        if j != i {
                            let oj = &self.organisms[j];
                            let (dx, dy) = min_image_v7(
                                oi.pos[0], oi.pos[1], oj.pos[0], oj.pos[1], ww, wh, clamp_y,
                            );
                            let d2 = dx * dx + dy * dy;
                            if d2 < r_int2 && d2 > 1e-12 {
                                let d = d2.sqrt();
                                let inv_d = (d as f32).recip();
                                let ux = (dx as f32) * inv_d;
                                let uy = (dy as f32) * inv_d;
                                let w = (1.0 - (d / r_int) as f32).max(0.0);
                                let q_kin = dot4_v7(oi.genome.gene_id, oj.genome.gene_id);

                                if d < 2.6 * r0 {
                                    if q_kin > 0.45 {
                                        kin_cnt += 1;
                                    } else {
                                        nonkin_cnt += 1;
                                    }
                                }
                                if q_kin > 0.45 {
                                    kin_gx += w * ux;
                                    kin_gy += w * uy;
                                } else {
                                    nonkin_gx += w * ux;
                                    nonkin_gy += w * uy;
                                }
                                if q_kin > 0.35 && d2 < best_m_d2 {
                                    best_m_d2 = d2;
                                    best_m = j;
                                }

                                let fwd_proj = rot_fwd(ux, uy);
                                w_nb_sum += w;
                                for c in 0..V7_STATE_LEN {
                                    s_sum[c] += w * oj.state[c];
                                    s_grad_fwd[c] += w * fwd_proj * (oj.state[c] - oi.state[c]);
                                }
                            }
                        }
                        j = next[j];
                    }
                }
            }

            contacts_total[i] = (kin_cnt + nonkin_cnt).min(u16::MAX as u32) as u16;
            contacts_kin[i] = kin_cnt.min(u16::MAX as u32) as u16;
            best_mate[i] = best_m;

            let mut s_nb = oi.state;
            let mut s_gf = [0.0_f32; V7_STATE_LEN];
            if w_nb_sum > 1e-6 {
                let inv_w = w_nb_sum.recip();
                for c in 0..V7_STATE_LEN {
                    s_nb[c] = s_sum[c] * inv_w;
                    s_gf[c] = (s_grad_fwd[c] * inv_w).clamp(-2.0, 2.0);
                }
            }

            // Asymmetric heritable long-range morphogen probe `K_i^T s_i`: turns the O(1)
            // diffusing 4-channel field C_0..C_3 into true macro-scale (20-150 wu) asymmetric
            // Particle-Life & multi-ring tissue morphogenesis!
            let mut pref_raw = [0.0_f32; V7_SCENT];
            for (c, slot) in pref_raw.iter_mut().enumerate() {
                *slot = oi.state[0] * oi.genome.interact_k[c]
                    + oi.state[1] * oi.genome.interact_k[4 + c]
                    + oi.state[2] * oi.genome.interact_k[8 + c]
                    + oi.state[3] * oi.genome.interact_k[12 + c];
            }
            let p_inv = (pref_raw[0] * pref_raw[0]
                + pref_raw[1] * pref_raw[1]
                + pref_raw[2] * pref_raw[2]
                + pref_raw[3] * pref_raw[3])
                .sqrt()
                .max(1.0)
                .recip();
            let scent_probe = [
                pref_raw[0] * p_inv,
                pref_raw[1] * p_inv,
                pref_raw[2] * p_inv,
                pref_raw[3] * p_inv,
            ];
            let fs = self
                .field
                .sample_for_cell(oi.pos[0], oi.pos[1], scent_probe);
            scent_grads[i] = fs.scent_grad;
            let sc_norm = (fs.scent[0] * fs.scent[0]
                + fs.scent[1] * fs.scent[1]
                + fs.scent[2] * fs.scent[2]
                + fs.scent[3] * fs.scent[3])
                .sqrt();
            let match_c = if sc_norm > 1e-4 {
                let inv_s = sc_norm.max(0.35).recip();
                f64::from(
                    oi.genome.gene_id[0] * fs.scent[0]
                        + oi.genome.gene_id[1] * fs.scent[1]
                        + oi.genome.gene_id[2] * fs.scent[2]
                        + oi.genome.gene_id[3] * fs.scent[3],
                ) * f64::from(inv_s)
            } else {
                0.0
            };
            niche_effs[i] = (0.45 + 0.70 * match_c).clamp(0.05, 1.15);

            let mut inputs = [0.0_f32; V7_INPUT_LEN];
            inputs[0] = (oi.energy as f32 / 8.0).tanh();
            inputs[1] = (oi.age_ticks as f32 / 600.0).tanh();
            inputs[2] = (oi.last_de * 4.0).tanh();
            inputs[3] = ((kin_cnt + nonkin_cnt) as f32 / 8.0).tanh();
            inputs[4..8].copy_from_slice(&oi.state);
            inputs[8] = (rot_fwd(oi.vel[0] as f32, oi.vel[1] as f32) / max_spd).clamp(-1.0, 1.0);
            inputs[9] = (rot_lat(oi.vel[0] as f32, oi.vel[1] as f32) / max_spd).clamp(-1.0, 1.0);
            inputs[10] = (fs.e_amb * 2.0).tanh();
            inputs[11] = (fs.e_org * 2.0).tanh();
            inputs[12] = (rot_fwd(kin_gx, kin_gy) * 0.45).tanh();
            inputs[13] = (rot_lat(kin_gx, kin_gy) * 0.45).tanh();
            inputs[14] = (rot_fwd(nonkin_gx, nonkin_gy) * 0.45).tanh();
            inputs[15] = (rot_lat(nonkin_gx, nonkin_gy) * 0.45).tanh();
            inputs[16..20].copy_from_slice(&s_nb);
            for c in 0..V7_STATE_LEN {
                inputs[20 + c] = (fs.scent[c] * 1.2 + 0.5 * s_gf[c]).tanh();
            }
            let e_scale = (fs.e_amb + fs.e_org + 0.08).recip();
            inputs[24] = (rot_fwd(fs.e_grad[0], fs.e_grad[1]) * e_scale * 4.0).tanh();
            inputs[25] = (rot_lat(fs.e_grad[0], fs.e_grad[1]) * e_scale * 4.0).tanh();
            inputs[26] = (rot_fwd(fs.scent_grad[0], fs.scent_grad[1]) * 4.0).tanh();
            inputs[27] = (rot_lat(fs.scent_grad[0], fs.scent_grad[1]) * 4.0).tanh();

            let raw = if chem_only {
                [0.0_f32; V7_RAW_OUT_LEN]
            } else {
                eval_v7_controller_f16(&inputs, &oi.genome.weights_f16, self.shape)
            };
            let act = decode_v7_action(&raw);

            let mut sn = oi.state;
            if excitable {
                // Excitable gap-junction reaction-diffusion: 55% local neural drive + 45% neighbor
                // bioelectric state -> coherent colored organs & traveling waves instead of static!
                for c in 0..V7_STATE_LEN {
                    let target = 0.55 * act.s_drive[c] + 0.45 * s_nb[c];
                    sn[c] = ((1.0 - s_rate) * oi.state[c] + s_rate * target).clamp(-1.0, 1.0);
                }
            }
            s_next_buf[i] = sn;
            actions.push(act);
        }

        for i in 0..n_org {
            self.organisms[i].prev_state = self.organisms[i].state;
            self.organisms[i].state = s_next_buf[i];
            self.organisms[i].last_contacts = contacts_total[i];
            self.organisms[i].last_kin_contacts = contacts_kin[i];
            self.organisms[i].last_bite = actions[i].bite_gate;
            self.organisms[i].last_share = actions[i].share_gate;
        }

        // ── Phase 2: Two-Pass Exact Proportional Energy Uptake (ZERO biofilm_coop hack!) ──
        let mut dem_amb = vec![0.0_f64; n_cells];
        let mut dem_org = vec![0.0_f64; n_cells];
        let mut req_amb = vec![0.0_f64; n_org];
        let mut req_org = vec![0.0_f64; n_org];
        let mut footprints = Vec::with_capacity(n_org);
        let cap_amb = cfg.chemistry.uptake_capacity_per_second;
        let km_amb = cfg.chemistry.uptake_half_saturation_density.max(1e-4);
        let org_mult = v7.ecology.organic_uptake_multiplier;

        for i in 0..n_org {
            let oi = &self.organisms[i];
            let act = &actions[i];
            let fp = self.field.cic_footprint(oi.pos[0], oi.pos[1]);
            // Pure trophic specialization tradeoff + Michaelis-Menten ambient saturation
            // (creates an honest thermodynamic Allee threshold: solitary cells in sparse ocean
            // face high exposed-surface leakage while cohesive tissues/filaments thrive!)
            let graze_eff = (1.0 - 0.50 * f64::from(act.bite_gate)).max(0.25);
            let e_amb_loc = f64::from(
                fp.iter()
                    .map(|&(c, w)| w * self.field.planes[V7_PLANE_E_AMB * n_cells + c])
                    .sum::<f32>(),
            )
            .max(0.0);
            let mm_amb = e_amb_loc / (e_amb_loc + km_amb);
            let da = (cap_amb * dt * graze_eff * niche_effs[i] * mm_amb).max(0.0);
            let dorg = (cap_amb * org_mult * dt).max(0.0);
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

        let mut grant_amb = vec![0.0_f64; n_cells];
        let mut grant_org = vec![0.0_f64; n_cells];
        for c in 0..n_cells {
            if dem_amb[c] > 1e-12 {
                let avail = f64::from(self.field.planes[V7_PLANE_E_AMB * n_cells + c]);
                grant_amb[c] = (avail / dem_amb[c]).min(1.0);
            }
            if dem_org[c] > 1e-12 {
                let avail = f64::from(self.field.planes[V7_PLANE_E_ORG * n_cells + c]);
                grant_org[c] = (avail / dem_org[c]).min(1.0);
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
                let ga = req_amb[i] * wf * grant_amb[cell];
                if ga > 0.0 {
                    let p = &mut self.field.planes[V7_PLANE_E_AMB * n_cells + cell];
                    let before = f64::from(*p);
                    let after = (before - ga).max(0.0) as f32;
                    *p = after;
                    gained += before - f64::from(after);
                }
                let go = req_org[i] * wf * grant_org[cell];
                if go > 0.0 {
                    let p = &mut self.field.planes[V7_PLANE_E_ORG * n_cells + cell];
                    let before = f64::from(*p);
                    let after = (before - go).max(0.0) as f32;
                    *p = after;
                    gained += before - f64::from(after);
                }
            }
            self.organisms[i].energy += gained;
        }

        // ── Phase 3: Steric Repulsion + Asymmetric Particle-Life + Sharing + Directional Predation ──
        let mut f_rep = vec![[0.0_f64; 2]; n_org];
        let mut a_pl = vec![[0.0_f64; 2]; n_org];
        let mut align_v = vec![[0.0_f64; 3]; n_org];
        let mut share_out_dem = vec![0.0_f64; n_org];
        let mut pred_out_dem = vec![0.0_f64; n_org];

        let d_core = 2.0 * r0;
        let k_rep = v7.physics.repulsion_stiffness;
        let pl_on = v7.physics.particle_life_enabled;
        let k_pl = v7.physics.particle_life_strength;
        let kin_bias = v7.physics.kin_cohesion_bias;
        let p_align = v7.physics.polarity_alignment;
        let share_cond = v7.ecology.share_conductance;
        let pred_on = v7.ecology.predation_enabled;
        let bite_rate = v7.ecology.bite_rate_per_second;
        let mhc_thresh = v7.ecology.kin_mismatch_threshold as f32;
        let shield_str = v7.ecology.contact_shield_strength;
        let pred_eff = v7.ecology.predation_efficiency;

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

            let mut rx = 0.0_f64;
            let mut ry = 0.0_f64;
            let mut px = 0.0_f64;
            let mut py = 0.0_f64;
            let mut avx = 0.0_f64;
            let mut avy = 0.0_f64;
            let mut avw = 0.0_f64;
            let mut v_dem = 0.0_f64;
            let mut p_dem = 0.0_f64;
            let shield_i = shield_str * (f64::from(contacts_kin[i]).min(4.0) / 4.0);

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
                    let mut scanned = 0_u32;
                    while j != usize::MAX && scanned < 80 {
                        scanned += 1;
                        if j != i {
                            let oj = &self.organisms[j];
                            let (dx, dy) = min_image_v7(
                                oi.pos[0], oi.pos[1], oj.pos[0], oj.pos[1], ww, wh, clamp_y,
                            );
                            let d2 = dx * dx + dy * dy;
                            if d2 < r_int2 {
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

                                // 1. Incompressible Hertzian steric core + hard overlap safety wall (exact Newton 3rd law)
                                if d < d_core && k_rep > 0.0 {
                                    let ov = (1.0 - d / d_core).max(0.0);
                                    let extra = if ov > 0.35 {
                                        2.5 * (ov - 0.35) * (ov - 0.35)
                                    } else {
                                        0.0
                                    };
                                    let fr = -k_rep * (ov * ov.sqrt() + extra);
                                    rx += fr * ux;
                                    ry += fr * uy;
                                }

                                let q_kin = dot4_v7(oi.genome.gene_id, oj.genome.gene_id);

                                // 2. Scale-free short-range contact adhesion + Asymmetric Particle-Life (2*r0 <= d < R_int)
                                //    Zero fixed-wavelength outer micelle shell: organisms grow continuously from
                                //    small seeds into 5,000-40,000-cell multi-ringed continents & hollow vesicles
                                //    steered by their neural networks and the diffusing 4D morphogen field C_0..C_3!
                                if pl_on && d >= d_core && d < r_int {
                                    let sd = (d - d_core) / (r_int - d_core).max(1e-6);
                                    let w_in = 4.0 * sd * (1.0 - sd);
                                    let aff = f64::from(interact_affinity_v7(
                                        oi.state,
                                        &oi.genome.interact_k,
                                        oj.state,
                                    ));
                                    let adh_mod = 0.15 + 1.70 * f64::from(act_i.force_gain);
                                    let bias = kin_bias * adh_mod * f64::from(q_kin.max(0.0));
                                    let f_mag = w_in * (k_pl * aff + bias);
                                    px += f_mag * ux;
                                    py += f_mag * uy;
                                }

                                // 3. State-gated kin velocity alignment: same-state tissues move coherently
                                //    as giant macro-organisms while distinct cell types still stream freely!
                                if p_align > 0.0
                                    && d < 2.8 * r0
                                    && q_kin > 0.45
                                    && dot4_v7(oi.state, oj.state) > 0.10
                                {
                                    let wv = 1.0 - d / (2.8 * r0);
                                    avx += wv * oj.vel[0];
                                    avy += wv * oj.vel[1];
                                    avw += wv;
                                }

                                // 4. Conservative gap-junction ATP outflow demand
                                if share_cond > 0.0
                                    && d < 2.6 * r0
                                    && q_kin > 0.45
                                    && oi.energy > oj.energy
                                {
                                    let act_j = &actions[j];
                                    let gate =
                                        0.5 * f64::from(act_i.share_gate + act_j.share_gate);
                                    v_dem += 0.5 * share_cond * dt * gate * (oi.energy - oj.energy);
                                }

                                // 5. Directional forward-cone contact predation demand
                                let mismatch = 0.5 * (1.0 - q_kin);
                                if pred_on && d < 2.4 * r0 && mismatch >= mhc_thresh {
                                    let act_j = &actions[j];
                                    let facing_j = (-ux * oj.heading.cos() - uy * oj.heading.sin())
                                        .max(0.0);
                                    let cone = 0.25 + 0.75 * facing_j * facing_j;
                                    let bite = bite_rate
                                        * dt
                                        * f64::from(act_j.bite_gate)
                                        * cone
                                        * (1.0 - shield_i);
                                    p_dem += bite.max(0.0);
                                }
                            }
                        }
                        j = next[j];
                    }
                }
            }

            f_rep[i] = [rx, ry];
            a_pl[i] = [px, py];
            align_v[i] = [avx, avy, avw];
            share_out_dem[i] = v_dem;
            pred_out_dem[i] = p_dem;
        }

        // Strict INV-05 single-spend scales
        let mut share_scale = vec![1.0_f64; n_org];
        let mut pred_scale = vec![1.0_f64; n_org];
        for i in 0..n_org {
            let e = self.organisms[i].energy.max(0.0);
            let cap_v = v7.ecology.max_share_fraction * e;
            if share_out_dem[i] > cap_v && share_out_dem[i] > 1e-12 {
                share_scale[i] = cap_v / share_out_dem[i];
            }
            let avail_p = (0.98 * e - share_out_dem[i] * share_scale[i]).max(0.0);
            if pred_out_dem[i] > avail_p && pred_out_dem[i] > 1e-12 {
                pred_scale[i] = avail_p / pred_out_dem[i];
            } else if avail_p <= 0.0 {
                pred_scale[i] = 0.0;
            }
        }

        // Pass 3b: Unconditional donor/victim PUSH of exact scaled sharing & predation transfers.
        // Iterating the exact same `scanned < 80` neighbor list that computed `v_out` and `p_out`
        // guarantees exact `INV-03` / `INV-05` energy conservation even when >80 cells stack in 1 bin!
        let mut energy_delta = vec![0.0_f64; n_org];
        let mut share_flow = 0.0_f64;
        let mut predation_flow = 0.0_f64;

        for i in 0..n_org {
            let v_out = share_out_dem[i] * share_scale[i];
            let p_out = pred_out_dem[i] * pred_scale[i];
            energy_delta[i] -= v_out + p_out;
            share_flow += v_out;
            predation_flow += p_out;

            // Spill unassimilated predation energy into local E_org (exact INV-03 conservation!)
            if p_out > 0.0 {
                let spill = (1.0 - pred_eff) * p_out;
                if spill > 0.0 {
                    deposit_v7_organic(&mut self.field, &footprints[i], spill);
                }
            }
            if v_out <= 0.0 && p_out <= 0.0 {
                continue;
            }

            let oi = &self.organisms[i];
            let act_i = &actions[i];
            let shield_i = shield_str * (f64::from(contacts_kin[i]).min(4.0) / 4.0);
            let ix0 = (((oi.pos[0] / ww) * bx as f64).floor() as isize).rem_euclid(bx as isize);
            let iy0 = if clamp_y {
                (((oi.pos[1] / wh) * by as f64).floor() as isize).clamp(0, by as isize - 1)
            } else {
                (((oi.pos[1] / wh) * by as f64).floor() as isize).rem_euclid(by as isize)
            };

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
                    let mut scanned = 0_u32;
                    while j != usize::MAX && scanned < 80 {
                        scanned += 1;
                        if j != i {
                            let oj = &self.organisms[j];
                            let (dx, dy) = min_image_v7(
                                oi.pos[0], oi.pos[1], oj.pos[0], oj.pos[1], ww, wh, clamp_y,
                            );
                            let d2 = dx * dx + dy * dy;
                            if d2 < r_int2 {
                                let d = d2.sqrt();
                                let q_kin = dot4_v7(oi.genome.gene_id, oj.genome.gene_id);

                                // Exact gap-junction ATP push from donor i -> receiver j
                                if v_out > 0.0
                                    && share_cond > 0.0
                                    && d < 2.6 * r0
                                    && q_kin > 0.45
                                    && oi.energy > oj.energy
                                {
                                    let act_j = &actions[j];
                                    let gate =
                                        0.5 * f64::from(act_i.share_gate + act_j.share_gate);
                                    let raw_v =
                                        0.5 * share_cond * dt * gate * (oi.energy - oj.energy);
                                    energy_delta[j] += raw_v * share_scale[i];
                                }

                                // Exact predation assimilation push from victim i -> predator j
                                let mismatch = 0.5 * (1.0 - q_kin);
                                if p_out > 0.0 && pred_on && d < 2.4 * r0 && mismatch >= mhc_thresh
                                {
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
                                    let act_j = &actions[j];
                                    let facing_j = (-ux * oj.heading.cos() - uy * oj.heading.sin())
                                        .max(0.0);
                                    let cone = 0.25 + 0.75 * facing_j * facing_j;
                                    let bite = bite_rate
                                        * dt
                                        * f64::from(act_j.bite_gate)
                                        * cone
                                        * (1.0 - shield_i);
                                    energy_delta[j] += pred_eff * bite.max(0.0) * pred_scale[i];
                                }
                            }
                        }
                        j = next[j];
                    }
                }
            }
        }

        for i in 0..n_org {
            self.organisms[i].energy = (self.organisms[i].energy + energy_delta[i]).max(0.0);
        }

        // ── Phase 4: Motion, Active Work & Basal Costs, Scent Trace, Lysis & Reproduction ──
        let drag_keep = (-v7.physics.drag_rate * dt).exp();
        let align_alpha = if p_align > 0.0 {
            1.0 - (-p_align * dt).exp()
        } else {
            0.0
        };
        let max_acc = v7.physics.max_acceleration;
        let max_speed = v7.physics.max_speed;
        let turn_lim = v7.physics.turn_rate_limit;
        let grav = v7.physics.gravity;
        let work_c = v7.physics.active_work_cost;
        let scent_f = v7.field.scent_force_strength;
        let scent_emit = (v7.field.scent_emit_rate * dt) as f32;

        let basal_rate = cfg.costs.basal_energy_per_second;
        let sen_tau = v7.ecology.senescence_scale_seconds;
        let sen_max = v7.ecology.senescence_max_multiplier.max(1.0);
        let birth_cost = cfg.costs.birth_energy;
        let min_parent_e = cfg.reproduction.minimum_parent_energy_before_attempt;
        let min_child_e = cfg.reproduction.minimum_child_energy;
        let min_after_e = cfg.reproduction.minimum_parent_energy_after_split;
        let child_frac =
            0.5 * (cfg.reproduction.minimum_child_fraction + cfg.reproduction.maximum_child_fraction);
        let repro_haz_rate = cfg.reproduction.maximum_attempt_rate_per_second;
        let cd_ticks = (cfg.reproduction.cooldown_seconds / dt).round().max(1.0) as u32;
        let max_pop = cfg.population.maximum_count as usize;
        let kick_amp = v7.ecology.asymmetric_state_kick as f32;

        let rng_rep = SemanticRng::new(cfg.seed ^ 0x5637_5245_5052_0007_u64);
        let rep_lane = Lane::new(0, LaneKind::Position, 0)?;

        let mut survivors: Vec<V7Organism> = Vec::with_capacity(n_org + n_org / 8);
        let mut newborns: Vec<V7Organism> = Vec::new();
        let mut births = 0_u64;
        let mut somatic_births = 0_u64;
        let mut deaths = 0_u64;
        let mut refused_births = 0_u64;

        // Snapshot genomes for crossover lookup before mutating `self.organisms`
        let old_orgs = self.organisms.clone();

        for i in 0..n_org {
            let mut o = old_orgs[i].clone();
            let act = actions[i];

            // 1. Heading turn
            o.heading = wrap_angle_v7(o.heading + f64::from(act.torque) * turn_lim * dt);
            let ch = o.heading.cos();
            let sh = o.heading.sin();

            // 2. Separate active neural propulsion (metabolic work) from passive structural
            //    adhesion + long-range asymmetric morphogen field taxis (scent_f * tanh(|grad(C)|)).
            let mut ax_act = f64::from(act.thrust_fwd) * max_acc * 0.72 * ch
                - f64::from(act.thrust_lat) * max_acc * 0.42 * sh;
            let mut ay_act = f64::from(act.thrust_fwd) * max_acc * 0.72 * sh
                + f64::from(act.thrust_lat) * max_acc * 0.42 * ch;
            let a_norm = (ax_act * ax_act + ay_act * ay_act).sqrt();
            if a_norm > max_acc && a_norm > 1e-12 {
                let sc = max_acc / a_norm;
                ax_act *= sc;
                ay_act *= sc;
            }
            let sgx = f64::from(scent_grads[i][0]);
            let sgy = f64::from(scent_grads[i][1]);
            let sg_n = (sgx * sgx + sgy * sgy).sqrt();
            let sg_sc = if sg_n > 1e-6 {
                (sg_n * 1.5).tanh() / sg_n
            } else {
                0.0
            };
            let mut px_pl = a_pl[i][0] + scent_f * sgx * sg_sc;
            let mut py_pl = a_pl[i][1] + scent_f * sgy * sg_sc;
            let pl_cap = 1.6 * max_acc;
            let pl_norm = (px_pl * px_pl + py_pl * py_pl).sqrt();
            if pl_norm > pl_cap && pl_norm > 1e-12 {
                let sc = pl_cap / pl_norm;
                px_pl *= sc;
                py_pl *= sc;
            }

            // 3. Exposed-surface-area basal thermodynamics + Gompertz senescence + active work + bite upkeep
            //    Bare solitary cells (0 contacts) expose 100% surface (1.0x basal);
            //    1-2 cell membranes/filaments (2-3 contacts) cut leakage (~0.61x);
            //    enclosed parenchyma (6+ contacts) runs at homeostatic 0.22x basal.
            //    100% INV-03 exact dissipation — ZERO hidden energy creation!
            let age_s = f64::from(o.age_ticks) * dt;
            let sen_mult = if sen_tau > 1e-6 {
                (1.0 + (age_s / sen_tau).powi(2)).min(sen_max)
            } else {
                1.0
            };
            let c_num = f64::from(contacts_total[i]).min(6.0);
            let exposed_mult = 0.24 + 0.76 * (1.0 - c_num / 6.0);
            let basal_bill = basal_rate * exposed_mult * sen_mult * dt;
            let work_bill = work_c * (ax_act * ax_act + ay_act * ay_act) * dt;
            let bite_bill = 0.030 * f64::from(act.bite_gate) * dt;
            let total_bill = basal_bill + work_bill + bite_bill;
            let paid = total_bill.min(o.energy);
            o.energy -= paid;
            dissipated += paid;

            // Affordability scale on active acceleration
            let act_scale = if total_bill > 1e-12 {
                (paid / total_bill).clamp(0.0, 1.0)
            } else {
                1.0
            };

            // 4. Integrate velocity (steric + passive Particle-Life + paid active + gravity + shear + drag)
            let mut vx = o.vel[0] + (f_rep[i][0] + px_pl + act_scale * ax_act) * dt;
            let mut vy = o.vel[1] + (f_rep[i][1] + py_pl + act_scale * ay_act + grav) * dt;
            if align_v[i][2] > 1e-9 && align_alpha > 0.0 {
                let v_nb_x = align_v[i][0] / align_v[i][2];
                let v_nb_y = align_v[i][1] / align_v[i][2];
                vx += align_alpha * (v_nb_x - vx);
                vy += align_alpha * (v_nb_y - vy);
            }
            vx *= drag_keep;
            vy *= drag_keep;
            let spd = (vx * vx + vy * vy).sqrt();
            if spd > max_speed && spd > 1e-12 {
                let sc = max_speed / spd;
                vx *= sc;
                vy *= sc;
            }

            let (nx, ny, nvx, nvy) =
                step_position_with_barriers_v7(&self.field, o.pos[0], o.pos[1], vx, vy, dt);
            o.pos = [nx, ny];
            o.vel = [nvx, nvy];

            // 5. Deposit non-energy 4-channel scent trace proportional to live bioelectric state
            if scent_emit > 0.0 {
                let fp_post = self.field.cic_footprint(o.pos[0], o.pos[1]);
                for &(cell, w) in &fp_post {
                    if w > 0.0 {
                        for c in 0..V7_SCENT {
                            self.field.planes[(V7_PLANE_SCENT0 + c) * n_cells + cell] +=
                                scent_emit * w * o.state[c];
                        }
                    }
                }
            }

            o.last_de = (o.energy - e_pre_tick[i]) as f32;
            o.age_ticks = o.age_ticks.saturating_add(1);
            if o.cooldown_ticks > 0 {
                o.cooldown_ticks -= 1;
            }

            // 6. Viability-floor lysis: recycle 100% of remaining body energy into E_org (INV-03 exact)
            if o.energy <= V7_LYSIS_ENERGY_FLOOR || !o.energy.is_finite() {
                if o.energy > 0.0 && o.energy.is_finite() {
                    let fp_post = self.field.cic_footprint(o.pos[0], o.pos[1]);
                    deposit_v7_organic(&mut self.field, &fp_post, o.energy);
                }
                deaths += 1;
                continue;
            }

            // 7. Reproduction + oriented mitosis + somatic/germline/crossover heredity
            if o.cooldown_ticks == 0 && o.energy >= min_parent_e {
                let p_haz =
                    1.0 - (-(repro_haz_rate * f64::from(act.repro_gate) * dt)).exp();
                let blk = rng_rep.block(Address {
                    stream: Stream::Birth,
                    entity: o.id.get(),
                    ordinal: next_tick,
                    lane: rep_lane,
                    draw: 0,
                });
                if half_open_unit(blk[0]) < p_haz {
                    let avail = o.energy - birth_cost;
                    let child_e = avail * child_frac;
                    let parent_after = avail - child_e;
                    if child_e >= min_child_e && parent_after >= min_after_e {
                        if survivors.len() + newborns.len() + 1 < max_pop {
                            let split_ang = o.heading + f64::from(act.divide_angle);
                            let offset = 1.25 * r0;
                            let (cx, cy, _, _) = step_position_with_barriers_v7(
                                &self.field,
                                o.pos[0],
                                o.pos[1],
                                (offset * split_ang.cos()) / dt,
                                (offset * split_ang.sin()) / dt,
                                dt,
                            );

                            let child_id = OrganismId::new(self.next_org_id);
                            self.next_org_id += 1;
                            let is_somatic = contacts_kin[i] >= 2
                                && half_open_unit(blk[1]) >= v7.ecology.germline_split_probability;
                            let mate_genome = if best_mate[i] != usize::MAX {
                                Some(&old_orgs[best_mate[i]].genome)
                            } else {
                                None
                            };
                            let child_genome = if fresh_offspring {
                                founder_v7_genome(cfg.seed, child_id, self.shape)?
                            } else {
                                mutate_v7_child(
                                    cfg.seed,
                                    child_id,
                                    next_tick,
                                    &o.genome,
                                    mate_genome,
                                    is_somatic,
                                    fixed_controller,
                                    &v7,
                                )?
                            };

                            // Symmetry-breaking asymmetric bioelectric kick on sister cell
                            let kick_blk = rng_rep.block(Address {
                                stream: Stream::Birth,
                                entity: child_id.get(),
                                ordinal: next_tick,
                                lane: rep_lane,
                                draw: 1,
                            });
                            let mut child_state = [0.0_f32; V7_STATE_LEN];
                            for c in 0..V7_STATE_LEN {
                                let k = ((half_open_unit(kick_blk[c]) as f32) * 2.0 - 1.0)
                                    * kick_amp;
                                child_state[c] = (o.state[c] + k).clamp(-1.0, 1.0);
                            }

                            o.energy = parent_after;
                            o.cooldown_ticks = cd_ticks;
                            dissipated += birth_cost;
                            births += 1;
                            if is_somatic {
                                somatic_births += 1;
                            }

                            newborns.push(V7Organism {
                                id: child_id,
                                lineage: o.lineage,
                                generation: o.generation.saturating_add(1),
                                age_ticks: 0,
                                cooldown_ticks: cd_ticks,
                                pos: [cx, cy],
                                vel: o.vel,
                                heading: wrap_angle_v7(split_ang),
                                energy: child_e,
                                last_de: 0.0,
                                last_contacts: 1,
                                last_kin_contacts: 1,
                                last_bite: 0.0,
                                last_share: 0.0,
                                state: child_state,
                                prev_state: child_state,
                                genome: child_genome,
                            });
                        } else {
                            refused_births += 1;
                        }
                    }
                }
            }

            survivors.push(o);
        }

        survivors.extend(newborns);
        self.organisms = survivors;
        self.tick = Tick::new(next_tick);
        rebuild_density_v7(&mut self.field, &self.organisms);

        let fe = self.field.total_energy();
        let oe = self.total_organism_energy();
        let residual = (fe + oe - e_before) - (injected - dissipated);

        Ok(V7TickSummary {
            tick: next_tick,
            population: self.organisms.len(),
            births,
            somatic_births,
            deaths,
            refused_births,
            field_energy: fe,
            organism_energy: oe,
            injected,
            dissipated,
            ledger_residual: residual,
            share_flow,
            predation_flow,
        })
    }

    /// Save self-contained Checkpoint v9 (`FLV7FILE` / `FLV7CK09`).
    ///
    /// # Errors
    /// Returns [`CoreError`] on IO failure.
    pub fn save_checkpoint_file(&self, path: &std::path::Path) -> Result<(), CoreError> {
        let payload = self.encode_checkpoint_bytes();
        let toml_text = self.validated.canonical_toml();
        let toml_bytes = toml_text.as_bytes();
        let mut out = Vec::with_capacity(16 + toml_bytes.len() + payload.len() + 32);
        out.extend_from_slice(&V7_FILE_MAGIC);
        out.extend_from_slice(&(toml_bytes.len() as u32).to_le_bytes());
        out.extend_from_slice(&(payload.len() as u64).to_le_bytes());
        out.extend_from_slice(toml_bytes);
        out.extend_from_slice(&payload);
        let digest = Sha256Digest::of(&out);
        out.extend_from_slice(digest.as_bytes());
        std::fs::write(path, &out).map_err(|e| CoreError::LayoutMismatch {
            buffer: "v7 checkpoint write",
            detail: e.to_string(),
        })
    }

    /// Load self-contained Checkpoint v9 (`FLV7FILE` / `FLV7CK09`) with SHA-256 verification.
    ///
    /// # Errors
    /// Returns [`CoreError`] on magic/digest/format corruption.
    pub fn load_checkpoint_file(path: &std::path::Path) -> Result<Self, CoreError> {
        let bytes = std::fs::read(path).map_err(|e| CoreError::LayoutMismatch {
            buffer: "v7 checkpoint read",
            detail: e.to_string(),
        })?;
        if bytes.len() < 8 + 4 + 8 + 32 || bytes[0..8] != V7_FILE_MAGIC {
            return Err(CoreError::LayoutMismatch {
                buffer: "v7 checkpoint",
                detail: "invalid FLV7FILE magic or truncated header".to_owned(),
            });
        }
        let body_len = bytes.len() - 32;
        let expected_hash = Sha256Digest::of(&bytes[..body_len]);
        if expected_hash.as_bytes() != &bytes[body_len..] {
            return Err(CoreError::LayoutMismatch {
                buffer: "v7 checkpoint",
                detail: "SHA-256 checksum mismatch".to_owned(),
            });
        }
        let toml_len = u32::from_le_bytes([bytes[8], bytes[9], bytes[10], bytes[11]]) as usize;
        let payload_len = u64::from_le_bytes([
            bytes[12], bytes[13], bytes[14], bytes[15], bytes[16], bytes[17], bytes[18], bytes[19],
        ]) as usize;
        if 20 + toml_len + payload_len != body_len {
            return Err(CoreError::LayoutMismatch {
                buffer: "v7 checkpoint",
                detail: "length mismatch in FLV7FILE header".to_owned(),
            });
        }
        let toml_str = std::str::from_utf8(&bytes[20..20 + toml_len]).map_err(|_| {
            CoreError::LayoutMismatch {
                buffer: "v7 checkpoint",
                detail: "invalid UTF-8 TOML".to_owned(),
            }
        })?;
        let run_cfg = flife_core::RunConfig::from_toml(toml_str)?;
        let validated = flife_core::validate(run_cfg)?;
        let mut world = Self::new(validated)?;
        world.decode_checkpoint_bytes(&bytes[20 + toml_len..body_len])?;
        Ok(world)
    }

    /// Encode inner Checkpoint v9 payload (`FLV7CK09`).
    #[must_use]
    pub fn encode_checkpoint_bytes(&self) -> Vec<u8> {
        let mut buf = Vec::new();
        buf.extend_from_slice(&V7_CKPT_MAGIC);
        buf.extend_from_slice(&WORLD_V7_CHUNK_VERSION.to_le_bytes());
        buf.extend_from_slice(&self.v7.feature_bitmask().to_le_bytes());
        buf.extend_from_slice(&self.tick.get().to_le_bytes());
        buf.extend_from_slice(&self.next_org_id.to_le_bytes());
        buf.extend_from_slice(&(self.field.gw as u32).to_le_bytes());
        buf.extend_from_slice(&(self.field.gh as u32).to_le_bytes());
        buf.extend_from_slice(&(self.shape.hidden as u32).to_le_bytes());
        buf.extend_from_slice(&(self.organisms.len() as u64).to_le_bytes());
        for &v in &self.field.planes {
            buf.extend_from_slice(&v.to_le_bytes());
        }
        for o in &self.organisms {
            buf.extend_from_slice(&o.id.get().to_le_bytes());
            buf.extend_from_slice(&o.lineage.get().to_le_bytes());
            buf.extend_from_slice(&o.generation.to_le_bytes());
            buf.extend_from_slice(&o.age_ticks.to_le_bytes());
            buf.extend_from_slice(&o.cooldown_ticks.to_le_bytes());
            buf.extend_from_slice(&o.pos[0].to_le_bytes());
            buf.extend_from_slice(&o.pos[1].to_le_bytes());
            buf.extend_from_slice(&o.vel[0].to_le_bytes());
            buf.extend_from_slice(&o.vel[1].to_le_bytes());
            buf.extend_from_slice(&o.heading.to_le_bytes());
            buf.extend_from_slice(&o.energy.to_le_bytes());
            buf.extend_from_slice(&o.last_de.to_le_bytes());
            buf.extend_from_slice(&o.last_contacts.to_le_bytes());
            buf.extend_from_slice(&o.last_kin_contacts.to_le_bytes());
            buf.extend_from_slice(&o.last_bite.to_le_bytes());
            buf.extend_from_slice(&o.last_share.to_le_bytes());
            for &s in &o.state {
                buf.extend_from_slice(&s.to_le_bytes());
            }
            for &s in &o.prev_state {
                buf.extend_from_slice(&s.to_le_bytes());
            }
            for &g in &o.genome.gene_id {
                buf.extend_from_slice(&g.to_le_bytes());
            }
            for &k in &o.genome.interact_k {
                buf.extend_from_slice(&k.to_le_bytes());
            }
            for &w in &o.genome.weights_f16 {
                buf.extend_from_slice(&w.to_le_bytes());
            }
        }
        buf
    }

    fn decode_checkpoint_bytes(&mut self, data: &[u8]) -> Result<(), CoreError> {
        let mut pos = 0_usize;
        let read_bytes = |pos: &mut usize, len: usize| -> Result<&[u8], CoreError> {
            let end = pos.checked_add(len).ok_or(CoreError::Overflow {
                quantity: "v7 ckpt offset",
            })?;
            if end > data.len() {
                return Err(CoreError::LayoutMismatch {
                    buffer: "v7 ckpt",
                    detail: "unexpected EOF".to_owned(),
                });
            }
            let slice = &data[*pos..end];
            *pos = end;
            Ok(slice)
        };
        let read_u32 = |pos: &mut usize| -> Result<u32, CoreError> {
            let b = read_bytes(pos, 4)?;
            Ok(u32::from_le_bytes([b[0], b[1], b[2], b[3]]))
        };
        let read_u64 = |pos: &mut usize| -> Result<u64, CoreError> {
            let b = read_bytes(pos, 8)?;
            Ok(u64::from_le_bytes([
                b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7],
            ]))
        };
        let read_f32 = |pos: &mut usize| -> Result<f32, CoreError> {
            Ok(f32::from_bits(read_u32(pos)?))
        };
        let read_f64 = |pos: &mut usize| -> Result<f64, CoreError> {
            Ok(f64::from_bits(read_u64(pos)?))
        };
        let read_u16 = |pos: &mut usize| -> Result<u16, CoreError> {
            let b = read_bytes(pos, 2)?;
            Ok(u16::from_le_bytes([b[0], b[1]]))
        };

        if read_bytes(&mut pos, 8)? != V7_CKPT_MAGIC {
            return Err(CoreError::LayoutMismatch {
                buffer: "v7 ckpt",
                detail: "invalid FLV7CK09 magic".to_owned(),
            });
        }
        let ver = read_u32(&mut pos)?;
        if ver != WORLD_V7_CHUNK_VERSION {
            return Err(CoreError::LayoutMismatch {
                buffer: "v7 ckpt",
                detail: format!("expected chunk v{WORLD_V7_CHUNK_VERSION}, got v{ver}"),
            });
        }
        let _mask = read_u64(&mut pos)?;
        let tick = read_u64(&mut pos)?;
        let next_org_id = read_u64(&mut pos)?;
        let gw = read_u32(&mut pos)? as usize;
        let gh = read_u32(&mut pos)? as usize;
        let hidden = read_u32(&mut pos)? as usize;
        let n_org = read_u64(&mut pos)? as usize;
        if gw != self.field.gw || gh != self.field.gh || hidden != self.shape.hidden {
            return Err(CoreError::LayoutMismatch {
                buffer: "v7 ckpt",
                detail: "grid or brain shape mismatch".to_owned(),
            });
        }
        let n_planes = V7_PLANES * gw * gh;
        let mut planes = Vec::with_capacity(n_planes);
        for _ in 0..n_planes {
            planes.push(read_f32(&mut pos)?);
        }
        let mut orgs = Vec::with_capacity(n_org);
        for _ in 0..n_org {
            let id = OrganismId::new(read_u64(&mut pos)?);
            let lineage = LineageId::new(read_u64(&mut pos)?);
            let generation = read_u32(&mut pos)?;
            let age_ticks = read_u32(&mut pos)?;
            let cooldown_ticks = read_u32(&mut pos)?;
            let px = read_f64(&mut pos)?;
            let py = read_f64(&mut pos)?;
            let vx = read_f64(&mut pos)?;
            let vy = read_f64(&mut pos)?;
            let heading = read_f64(&mut pos)?;
            let energy = read_f64(&mut pos)?;
            let last_de = read_f32(&mut pos)?;
            let last_contacts = read_u16(&mut pos)?;
            let last_kin_contacts = read_u16(&mut pos)?;
            let last_bite = read_f32(&mut pos)?;
            let last_share = read_f32(&mut pos)?;
            let mut state = [0.0_f32; V7_STATE_LEN];
            for s in &mut state {
                *s = read_f32(&mut pos)?;
            }
            let mut prev_state = [0.0_f32; V7_STATE_LEN];
            for s in &mut prev_state {
                *s = read_f32(&mut pos)?;
            }
            let mut gene_id = [0.0_f32; V7_STATE_LEN];
            for g in &mut gene_id {
                *g = read_f32(&mut pos)?;
            }
            let mut interact_k = [0.0_f32; V7_K_LEN];
            for k in &mut interact_k {
                *k = read_f32(&mut pos)?;
            }
            let mut weights_f16 = Vec::with_capacity(self.shape.total_params);
            for _ in 0..self.shape.total_params {
                weights_f16.push(read_u16(&mut pos)?);
            }
            orgs.push(V7Organism {
                id,
                lineage,
                generation,
                age_ticks,
                cooldown_ticks,
                pos: [px, py],
                vel: [vx, vy],
                heading,
                energy,
                last_de,
                last_contacts,
                last_kin_contacts,
                last_bite,
                last_share,
                state,
                prev_state,
                genome: V7Genome {
                    gene_id,
                    interact_k,
                    weights_f16,
                },
            });
        }
        self.replace_state(Tick::new(tick), next_org_id, planes, orgs)
    }
}

#[inline]
fn wrap_angle_v7(a: f64) -> f64 {
    let mut x = (a + core::f64::consts::PI).rem_euclid(TAU) - core::f64::consts::PI;
    if !x.is_finite() {
        x = 0.0;
    }
    x
}

#[inline]
fn min_image_v7(
    x0: f64,
    y0: f64,
    x1: f64,
    y1: f64,
    ww: f64,
    wh: f64,
    clamp_y: bool,
) -> (f64, f64) {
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
fn deposit_v7_organic(field: &mut V7FieldState, fp: &[(usize, f32); 4], energy: f64) {
    let n = field.gw * field.gh;
    for &(cell, w) in fp {
        if w > 0.0 {
            field.planes[V7_PLANE_E_ORG * n + cell] += (energy * f64::from(w)) as f32;
        }
    }
}

fn step_position_with_barriers_v7(
    field: &V7FieldState,
    x: f64,
    y: f64,
    mut vx: f64,
    mut vy: f64,
    dt: f64,
) -> (f64, f64, f64, f64) {
    let ww = field.ww;
    let wh = field.wh;
    let gw = field.gw;
    let gh = field.gh;
    let eps = 1e-4;

    let mut nx = (x + vx * dt).rem_euclid(ww);
    let mut ny = if field.clamp_y {
        let raw = y + vy * dt;
        if raw < eps {
            vy = vy.abs() * 0.5;
            eps
        } else if raw > wh - eps {
            vy = -vy.abs() * 0.5;
            wh - eps
        } else {
            raw
        }
    } else {
        (y + vy * dt).rem_euclid(wh)
    };

    let gx = ((nx / ww) * (gw as f64)).floor() as usize % gw;
    let gy = (((ny / wh) * (gh as f64)).floor() as usize).min(gh - 1);
    if field.barrier[gy * gw + gx] != 0 {
        // Try X-only slide, then Y-only slide, else bounce back
        let gx_old = ((x / ww) * (gw as f64)).floor() as usize % gw;
        let gy_old = (((y / wh) * (gh as f64)).floor() as usize).min(gh - 1);
        let x_open = field.barrier[gy_old * gw + gx] == 0;
        let y_open = field.barrier[gy * gw + gx_old] == 0;
        if x_open && !y_open {
            ny = y;
            vy = -vy * 0.4;
        } else if y_open && !x_open {
            nx = x;
            vx = -vx * 0.4;
        } else {
            nx = x;
            ny = y;
            vx = -vx * 0.4;
            vy = -vy * 0.4;
        }
    }
    (nx, ny, vx, vy)
}

fn rebuild_density_v7(field: &mut V7FieldState, orgs: &[V7Organism]) {
    field.density.fill(0.0);
    let gw = field.gw;
    let gh = field.gh;
    for o in orgs {
        let gx = ((o.pos[0] / field.ww).rem_euclid(1.0) * (gw as f64)).floor() as usize % gw;
        let gy = if field.clamp_y {
            (((o.pos[1] / field.wh).clamp(0.0, 1.0 - 1e-9) * (gh as f64)).floor() as usize)
                .min(gh - 1)
        } else {
            ((o.pos[1] / field.wh).rem_euclid(1.0) * (gh as f64)).floor() as usize % gh
        };
        field.density[gy * gw + gx] += 1.0;
    }
}
