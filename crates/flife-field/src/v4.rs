//! 8-plane planar field state, 4-channel conserved chemical transport (`INV-01`,
//! `INV-02`, `INV-03`), 2-channel diffusible scent morphogens, static impermeable
//! Neumann barriers, and localized drifting patchy nutrient blooms for
//! `field-ecology-v4` multicellular biophysics.
//!
//! Authoritative planar F32 layout (`8 * G_x * G_y` values, row-major per plane):
//! - Plane `0`: conserved nutrient energy `e >= 0`
//! - Planes `1..5`: 4 conserved chemical moments `m_0..m_3` (`||m||_2 <= e`, `INV-02`)
//! - Planes `5..7`: 2 diffusible scent/pheromone morphogens `s_0, s_1 >= 0`
//! - Plane `7`: static impermeable barrier mask `B in {0.0, 1.0}`

use std::f64::consts::TAU;

use flife_core::clock::{Tick, TimeStep};
use flife_core::ledger::CompensatedSum;
use flife_core::model::{V4_FIELD_PLANES, V4_MOMENT_CHANNELS, V4_MORPHOGEN_CHANNELS};
use flife_core::rng::{Address, Lane, LaneKind, SemanticRng, Stream, half_open_unit};
use flife_core::v4::{V4AmbientConfig, V4EnvironmentConfig, V4MorphogenConfig};
use flife_core::{CoreError, ValidatedConfig};

use crate::footprint::BufferLimits;
use crate::grid::FieldGrid;
use crate::invariants::{ConeTolerance, FieldSummary};
use crate::state::CarrierEnergy;
use crate::v3::diffuse_and_decay_plane_neumann;

/// Plane index of conserved nutrient energy `e`.
pub const V4_ENERGY_PLANE: usize = 0;

/// First plane index of the 4 conserved chemical moments `m_0..m_3`.
pub const V4_FIRST_MOMENT_PLANE: usize = 1;

/// Number of conserved chemical moment channels (`4`).
pub const V4_MOMENT_COUNT: usize = V4_MOMENT_CHANNELS as usize;

/// First plane index of the 2 diffusible scent morphogens `s_0..s_1`.
pub const V4_FIRST_MORPHOGEN_PLANE: usize = 5;

/// Number of diffusible scent morphogen channels (`2`).
pub const V4_MORPHOGEN_COUNT: usize = V4_MORPHOGEN_CHANNELS as usize;

/// Plane index of static impermeable barrier mask `B` (`0.0` = open, `1.0` = solid).
pub const V4_BARRIER_PLANE: usize = 7;

/// Total authoritative F32 planes in [`V4FieldState`] (`8`).
pub const V4_PLANES: usize = V4_FIELD_PLANES as usize;

/// Local field values and spatial gradients sampled at an organism's position.
#[derive(Debug, Clone, Copy, Default)]
pub struct V4FieldSample {
    /// Local nutrient energy density `e >= 0`.
    pub energy: f64,
    /// Gradient `[de/dx, de/dy]` in world coordinates.
    pub grad_energy: [f64; 2],
    /// Local 4D conserved chemical moment `m[0..4]`.
    pub moment: [f64; V4_MOMENT_COUNT],
    /// Local fast scent morphogen `s_0 >= 0`.
    pub morph0: f64,
    /// Gradient `[ds_0/dx, ds_0/dy]` in world coordinates.
    pub grad_morph0: [f64; 2],
    /// Local slow beacon morphogen `s_1 >= 0`.
    pub morph1: f64,
}

/// Deterministic parameters for one drifting localized nutrient bloom.
#[derive(Debug, Clone, Copy)]
pub struct V4BloomSpec {
    /// Initial center `[x0, y0]` on the torus `[0, W) x [0, H)`.
    pub origin: [f64; 2],
    /// Constant torus drift velocity `[vx, vy]` in world units per second.
    pub velocity: [f64; 2],
    /// Unit 4D chemical direction of this bloom.
    pub direction: [f64; V4_MOMENT_COUNT],
    /// Phase offset in `[0, 1)` for gentle organic pulsing.
    pub phase: f64,
}

/// Authoritative 8-plane F32 field state for `field-ecology-v4`.
#[derive(Debug, Clone)]
pub struct V4FieldState {
    grid: FieldGrid,
    planes: Vec<f32>,
    scratch_plane: Vec<f32>,
    open_cell_count: usize,
    blooms: Vec<V4BloomSpec>,
}

impl V4FieldState {
    /// Allocate and initialize an 8-plane field from a validated `v4` configuration.
    ///
    /// # Errors
    /// Returns [`CoreError`] if grid dimensions or buffer limits fail validation.
    pub fn from_validated(
        validated: &ValidatedConfig,
        limits: BufferLimits,
    ) -> Result<Self, CoreError> {
        let cfg = validated.config();
        let grid = FieldGrid::new(
            cfg.world.grid_width,
            cfg.world.grid_height,
            cfg.world.width,
            cfg.world.height,
        )?;
        let n_cells = usize::try_from(grid.cell_count()).map_err(|_| CoreError::Overflow {
            quantity: "v4 field cells",
        })?;
        let total_f32 = V4_PLANES.checked_mul(n_cells).ok_or(CoreError::Overflow {
            quantity: "v4 field elements",
        })?;
        let bytes = (total_f32 as u64)
            .checked_mul(4)
            .ok_or(CoreError::Overflow {
                quantity: "v4 field bytes",
            })?;
        limits.admit("v4 field bytes", bytes)?;

        let mut state = Self {
            grid,
            planes: vec![0.0_f32; total_f32],
            scratch_plane: vec![0.0_f32; n_cells],
            open_cell_count: n_cells,
            blooms: Vec::new(),
        };

        let v4 = cfg.v4.as_ref().ok_or_else(|| {
            CoreError::InvalidConfig(vec![flife_core::ConfigIssue {
                path: "v4".to_owned(),
                problem: "V4FieldState requires a field-ecology-v4 configuration".to_owned(),
            }])
        })?;

        state.build_barriers(&v4.environment);
        state.blooms = build_bloom_specs(cfg.seed, &state.grid, &v4.ambient)?;

        // Initialize non-barrier cells with configured initial energy (zero moment).
        let init_e = cfg.field_initialization.energy_per_cell.max(0.0) as f32;
        if init_e > 0.0 {
            let b_off = V4_BARRIER_PLANE * n_cells;
            for c in 0..n_cells {
                if state.planes[b_off + c] < 0.5 {
                    state.planes[c] = init_e;
                }
            }
        }

        Ok(state)
    }

    /// Underlying spatial grid.
    #[must_use]
    pub const fn grid(&self) -> &FieldGrid {
        &self.grid
    }

    /// Number of spatial cells `G_x * G_y`.
    #[must_use]
    pub fn cell_count(&self) -> usize {
        self.scratch_plane.len()
    }

    /// Number of non-barrier (fluid/open) cells.
    #[must_use]
    pub const fn open_cell_count(&self) -> usize {
        self.open_cell_count
    }

    /// Raw packed 8-plane F32 buffer (`8 * G_x * G_y`).
    #[must_use]
    pub fn raw_planes(&self) -> &[f32] {
        &self.planes
    }

    /// Mutable raw packed 8-plane F32 buffer (for checkpoint restore / GPU sync).
    pub fn raw_planes_mut(&mut self) -> &mut [f32] {
        &mut self.planes
    }

    /// Recompute cached `open_cell_count` after loading raw planes from a checkpoint or GPU.
    pub fn refresh_open_cell_count(&mut self) {
        let n = self.cell_count();
        let b_off = V4_BARRIER_PLANE * n;
        self.open_cell_count = self.planes[b_off..b_off + n]
            .iter()
            .filter(|&&b| b < 0.5)
            .count();
    }

    /// Slice of one plane (`0..V4_PLANES`).
    #[must_use]
    pub fn plane(&self, plane: usize) -> &[f32] {
        let n = self.cell_count();
        &self.planes[plane * n..(plane + 1) * n]
    }

    /// Mutable slice of one plane (`0..V4_PLANES`).
    pub fn plane_mut(&mut self, plane: usize) -> &mut [f32] {
        let n = self.cell_count();
        &mut self.planes[plane * n..(plane + 1) * n]
    }

    /// Energy plane slice (`e`).
    #[must_use]
    pub fn energy(&self) -> &[f32] {
        self.plane(V4_ENERGY_PLANE)
    }

    /// Barrier plane slice (`B in {0.0, 1.0}`).
    #[must_use]
    pub fn barrier(&self) -> &[f32] {
        self.plane(V4_BARRIER_PLANE)
    }

    /// Fast scent morphogen slice (`s_0`).
    #[must_use]
    pub fn morphogen(&self, ch: usize) -> &[f32] {
        self.plane(V4_FIRST_MORPHOGEN_PLANE + ch.min(V4_MORPHOGEN_COUNT - 1))
    }

    /// Deterministic drifting bloom specifications for this world.
    #[must_use]
    pub fn blooms(&self) -> &[V4BloomSpec] {
        &self.blooms
    }

    /// Whether cell index `cell` is a solid impermeable barrier.
    #[must_use]
    pub fn is_solid(&self, cell: usize) -> bool {
        let n = self.cell_count();
        self.planes
            .get(V4_BARRIER_PLANE * n + cell)
            .copied()
            .unwrap_or(0.0)
            >= 0.5
    }

    /// Whether world position `pos` falls inside a solid barrier cell.
    #[must_use]
    pub fn is_solid_position(&self, pos: [f64; 2]) -> bool {
        let gx = self.grid.cells_x() as usize;
        let gy = self.grid.cells_y() as usize;
        let ix =
            ((pos[0] / self.grid.cell_width()).floor() as isize).rem_euclid(gx as isize) as usize;
        let iy =
            ((pos[1] / self.grid.cell_height()).floor() as isize).rem_euclid(gy as isize) as usize;
        self.is_solid(iy * gx + ix)
    }

    /// Total conserved ecological energy `sum_c e_c` (Neumaier compensated).
    #[must_use]
    pub fn conserved_energy_total(&self) -> f64 {
        let mut sum = CompensatedSum::default();
        for &e in self.energy() {
            sum.add(f64::from(e));
        }
        sum.value()
    }

    /// Total dissipative morphogen mass across both scent channels.
    #[must_use]
    pub fn total_morphogen_mass(&self) -> f64 {
        let mut sum = CompensatedSum::default();
        for ch in 0..V4_MORPHOGEN_COUNT {
            for &v in self.morphogen(ch) {
                sum.add(f64::from(v));
            }
        }
        sum.value()
    }

    /// Verify `INV-01` (finite, non-negative energy) and `INV-02` (`||m||_2 <= e` within `tol`).
    ///
    /// # Errors
    /// Returns [`CoreError::NumericalInvalid`] if any cell violates `INV-01` or `INV-02`.
    pub fn check_invariants(&self, tol: ConeTolerance) -> Result<FieldSummary, CoreError> {
        let gx = self.grid.cells_x() as usize;
        let n = self.cell_count();
        let mut total_e = CompensatedSum::default();
        let mut worst_excess = 0.0_f64;
        let mut worst_cell = None;
        let mut empty_cells = 0_u64;
        for c in 0..n {
            let e = f64::from(self.planes[c]);
            if !e.is_finite() || e < 0.0 {
                return Err(CoreError::NumericalInvalid {
                    quantity: "v4 field energy",
                    detail: format!("non-finite or negative v4 field energy {e:?} at cell {c}"),
                });
            }
            if e == 0.0 {
                empty_cells += 1;
            }
            total_e.add(e);
            let mut m2 = 0.0_f64;
            for k in 0..V4_MOMENT_COUNT {
                let mk = f64::from(self.planes[(V4_FIRST_MOMENT_PLANE + k) * n + c]);
                if !mk.is_finite() {
                    return Err(CoreError::NumericalInvalid {
                        quantity: "v4 field moment",
                        detail: format!("non-finite v4 moment ch {k} at cell {c}"),
                    });
                }
                m2 += mk * mk;
            }
            let norm = m2.sqrt();
            let slack = tol.absolute() + tol.relative() * e;
            if norm > e + slack {
                return Err(CoreError::NumericalInvalid {
                    quantity: "v4 field cone",
                    detail: format!("cone violation at cell {c}: ||m||={norm:.6e} > e={e:.6e}"),
                });
            }
            let excess = (norm - e).max(0.0);
            if excess > worst_excess {
                worst_excess = excess;
                worst_cell = Some(((c % gx) as u32, (c / gx) as u32));
            }
        }
        Ok(FieldSummary {
            energy_total: total_e.value(),
            carrier_energy: CarrierEnergy {
                nutrient: total_e.value(),
                trail: None,
            },
            max_cone_residual: worst_excess,
            max_cone_residual_cell: worst_cell,
            empty_cells,
        })
    }

    /// Cell index containing `pos` (torus wrapped).
    #[must_use]
    pub fn cell_of_position(&self, pos: [f64; 2]) -> usize {
        let gx = self.grid.cells_x() as usize;
        let gy = self.grid.cells_y() as usize;
        let ix =
            ((pos[0] / self.grid.cell_width()).floor() as isize).rem_euclid(gx as isize) as usize;
        let iy =
            ((pos[1] / self.grid.cell_height()).floor() as isize).rem_euclid(gy as isize) as usize;
        iy * gx + ix
    }

    /// Deposit conserved energy `amount` with unit chemical direction `dir` via
    /// barrier-respecting bilinear CIC, returning exact F32 credited energy (`INV-03`).
    pub fn deposit_conserved_cic(
        &mut self,
        pos: [f64; 2],
        amount: f64,
        dir: &[f64; V4_MOMENT_COUNT],
    ) -> f64 {
        if amount <= 0.0 || !amount.is_finite() {
            return 0.0;
        }
        let (cells, weights) = self.open_cic_stencil(pos);
        let n = self.cell_count();
        let mut credited = 0.0_f64;
        for (&c, &w) in cells.iter().zip(weights.iter()) {
            if w <= 0.0 {
                continue;
            }
            let de = amount * w;
            let e_old = self.planes[c];
            let e_new = e_old + de as f32;
            let actual_de = f64::from(e_new) - f64::from(e_old);
            if actual_de <= 0.0 {
                continue;
            }
            self.planes[c] = e_new;
            credited += actual_de;
            for (k, &dk) in dir.iter().enumerate() {
                let idx = (V4_FIRST_MOMENT_PLANE + k) * n + c;
                self.planes[idx] += (actual_de * dk) as f32;
            }
            // Enforce exact F32 cone safety on this cell without changing `e`:
            self.clamp_cell_cone_f32(c);
        }
        credited
    }

    /// Deposit non-conserved scent morphogen mass on channel `ch` via open CIC.
    pub fn deposit_morphogen_cic(&mut self, ch: usize, pos: [f64; 2], mass: f64) {
        if ch >= V4_MORPHOGEN_COUNT || mass <= 0.0 || !mass.is_finite() {
            return;
        }
        let (cells, weights) = self.open_cic_stencil(pos);
        let n = self.cell_count();
        let off = (V4_FIRST_MORPHOGEN_PLANE + ch) * n;
        for (&c, &w) in cells.iter().zip(weights.iter()) {
            if w > 0.0 {
                self.planes[off + c] += (mass * w) as f32;
            }
        }
    }

    /// Sample local conserved energy, chemical moments, scent morphogens, and
    /// central-difference spatial gradients at `pos`.
    #[must_use]
    pub fn sample_local_and_grad(&self, pos: [f64; 2]) -> V4FieldSample {
        let gx = self.grid.cells_x() as usize;
        let gy = self.grid.cells_y() as usize;
        let n = self.cell_count();
        let inv_cw = 1.0 / self.grid.cell_width();
        let inv_ch = 1.0 / self.grid.cell_height();

        let fx = (pos[0] * inv_cw - 0.5).rem_euclid(gx as f64);
        let fy = (pos[1] * inv_ch - 0.5).rem_euclid(gy as f64);
        let ix0 = (fx.floor() as usize) % gx;
        let iy0 = (fy.floor() as usize) % gy;
        let ix1 = (ix0 + 1) % gx;
        let iy1 = (iy0 + 1) % gy;
        let tx = fx - fx.floor();
        let ty = fy - fy.floor();

        let c00 = iy0 * gx + ix0;
        let c10 = iy0 * gx + ix1;
        let c01 = iy1 * gx + ix0;
        let c11 = iy1 * gx + ix1;

        let w00 = (1.0 - tx) * (1.0 - ty);
        let w10 = tx * (1.0 - ty);
        let w01 = (1.0 - tx) * ty;
        let w11 = tx * ty;

        let bilerp = |plane: usize| -> f64 {
            let off = plane * n;
            w00 * f64::from(self.planes[off + c00])
                + w10 * f64::from(self.planes[off + c10])
                + w01 * f64::from(self.planes[off + c01])
                + w11 * f64::from(self.planes[off + c11])
        };

        let grad_of = |plane: usize| -> [f64; 2] {
            let off = plane * n;
            let p00 = f64::from(self.planes[off + c00]);
            let p10 = f64::from(self.planes[off + c10]);
            let p01 = f64::from(self.planes[off + c01]);
            let p11 = f64::from(self.planes[off + c11]);
            let gx_val = ((p10 - p00) * (1.0 - ty) + (p11 - p01) * ty) * inv_cw;
            let gy_val = ((p01 - p00) * (1.0 - tx) + (p11 - p10) * tx) * inv_ch;
            [gx_val, gy_val]
        };

        let mut moment = [0.0_f64; V4_MOMENT_COUNT];
        for (k, slot) in moment.iter_mut().enumerate() {
            *slot = bilerp(V4_FIRST_MOMENT_PLANE + k);
        }

        V4FieldSample {
            energy: bilerp(V4_ENERGY_PLANE),
            grad_energy: grad_of(V4_ENERGY_PLANE),
            moment,
            morph0: bilerp(V4_FIRST_MORPHOGEN_PLANE),
            grad_morph0: grad_of(V4_FIRST_MORPHOGEN_PLANE),
            morph1: bilerp(V4_FIRST_MORPHOGEN_PLANE + 1),
        }
    }

    /// Execute conserved field diffusion + decay (`e, m[0..4]`) and morphogen
    /// diffusion + decay (`morph[0..2]`). Returns exact dissipated energy for `Flow::Decay`.
    ///
    /// # Errors
    /// Returns [`CoreError`] if exponential factors fail.
    pub fn step_transport(
        &mut self,
        dt: TimeStep,
        conserved_diffusion: f64,
        conserved_decay: f64,
        morphogens: &V4MorphogenConfig,
    ) -> Result<f64, CoreError> {
        let dt_s = dt.seconds_per_tick();
        let grid = self.grid;
        let n = self.cell_count();

        let e_before = self.conserved_energy_total();
        let barrier_copy = self.barrier().to_vec();
        let mut src_buf = vec![0.0_f32; n];

        // Conserved 5-plane transport: identical positive weights on `e` and `m[0..4]`
        // preserve `||m||_2 <= e` (`INV-02`) by convexity.
        for p in 0..(1 + V4_MOMENT_COUNT) {
            let off = p * n;
            src_buf.copy_from_slice(&self.planes[off..off + n]);
            diffuse_and_decay_plane_neumann(
                grid,
                &src_buf,
                &barrier_copy,
                &mut self.planes[off..off + n],
                &mut self.scratch_plane,
                conserved_diffusion,
                conserved_decay,
                dt_s,
                p == V4_ENERGY_PLANE,
            )?;
        }

        // Exact tiny-energy floor + cone guard on every cell:
        for c in 0..n {
            if self.planes[c] < 0.0 {
                self.planes[c] = 0.0;
            }
            self.clamp_cell_cone_f32(c);
        }

        let e_after = self.conserved_energy_total();
        let decay_loss = (e_before - e_after).max(0.0);

        // Two-channel diffusible scent morphogens (non-conserved, >= 0):
        if morphogens.enabled {
            let specs = [
                (0_usize, morphogens.diffusion_fast, morphogens.decay_fast),
                (1_usize, morphogens.diffusion_slow, morphogens.decay_slow),
            ];
            for (ch, diff, dec) in specs {
                let off = (V4_FIRST_MORPHOGEN_PLANE + ch) * n;
                src_buf.copy_from_slice(&self.planes[off..off + n]);
                diffuse_and_decay_plane_neumann(
                    grid,
                    &src_buf,
                    &barrier_copy,
                    &mut self.planes[off..off + n],
                    &mut self.scratch_plane,
                    diff,
                    dec,
                    dt_s,
                    true,
                )?;
            }
        }

        Ok(decay_loss)
    }

    /// Inject exact conserved ambient/bloom energy for tick `tick`.
    /// `cell_density` (length `G_x * G_y`) provides optional Beer-Lambert shading.
    /// Returns exact credited F32 energy for `Flow::SourcePower` (`INV-03`).
    pub fn inject_ambient_blooms(
        &mut self,
        tick: Tick,
        dt: TimeStep,
        ambient: &V4AmbientConfig,
        cell_density: &[f32],
    ) -> f64 {
        if !ambient.enabled || ambient.power_per_area <= 0.0 || self.open_cell_count == 0 {
            return 0.0;
        }
        let dt_s = dt.seconds_per_tick();
        let t_sim = (tick.get() as f64) * dt_s;
        let gx = self.grid.cells_x() as usize;
        let gy = self.grid.cells_y() as usize;
        let n = self.cell_count();
        let cw = self.grid.cell_width();
        let ch = self.grid.cell_height();
        let ww = self.grid.world_width();
        let wh = self.grid.world_height();
        let open_area = (self.open_cell_count as f64) * cw * ch;
        let total_budget = ambient.power_per_area * open_area * dt_s;
        let purity = ambient.chemical_purity.clamp(0.0, 1.0);
        let shade_k = ambient.canopy_shading.max(0.0);
        let b_off = V4_BARRIER_PLANE * n;

        let mut credited = CompensatedSum::default();

        let use_blooms = ambient.bloom_count > 0 && !self.blooms.is_empty();
        let bg_frac = if use_blooms {
            ambient.bloom_background_fraction.clamp(0.0, 1.0)
        } else {
            1.0
        };

        // 1. Uniform faint background across open cells (neutral chemistry):
        let bg_total = total_budget * bg_frac;
        if bg_total > 0.0 {
            let per_cell = bg_total / (self.open_cell_count as f64);
            for c in 0..n {
                if self.planes[b_off + c] >= 0.5 {
                    continue;
                }
                let dens = f64::from(cell_density.get(c).copied().unwrap_or(0.0));
                let shade = 1.0 / (1.0 + shade_k * dens);
                let de = per_cell * shade;
                let e_old = self.planes[c];
                let e_new = e_old + de as f32;
                let actual_de = f64::from(e_new) - f64::from(e_old);
                if actual_de > 0.0 {
                    self.planes[c] = e_new;
                    credited.add(actual_de);
                }
            }
        }

        // 2. Drifting localized Gaussian nutrient blooms (C.17 per-bloom normalized!):
        let bloom_total = total_budget * (1.0 - bg_frac);
        if use_blooms && bloom_total > 0.0 {
            let sigma = ambient.bloom_radius.max(cw);
            let inv_two_sig2 = 1.0 / (2.0 * sigma * sigma);
            let cutoff = 3.2 * sigma;
            let rx_cells = ((cutoff / cw).ceil() as isize).min((gx / 2) as isize);
            let ry_cells = ((cutoff / ch).ceil() as isize).min((gy / 2) as isize);
            let per_bloom = bloom_total / (self.blooms.len() as f64);

            // Clone blooms slice length/items cleanly without borrowing self mutably:
            let n_blooms = self.blooms.len();
            for bi in 0..n_blooms {
                let spec = self.blooms[bi];
                let bx = (spec.origin[0] + t_sim * spec.velocity[0]).rem_euclid(ww);
                let by = (spec.origin[1] + t_sim * spec.velocity[1]).rem_euclid(wh);
                let cx_i = ((bx / cw).floor() as isize).rem_euclid(gx as isize);
                let cy_i = ((by / ch).floor() as isize).rem_euclid(gy as isize);

                // Pass A: exact weight sum over open cells inside cutoff
                let mut w_sum = 0.0_f64;
                for dy_c in -ry_cells..=ry_cells {
                    let iy = (cy_i + dy_c).rem_euclid(gy as isize) as usize;
                    let wy = (iy as f64 + 0.5) * ch;
                    let mut ddy = wy - by;
                    if ddy > 0.5 * wh {
                        ddy -= wh;
                    } else if ddy < -0.5 * wh {
                        ddy += wh;
                    }
                    let ddy2 = ddy * ddy;
                    if ddy2 > cutoff * cutoff {
                        continue;
                    }
                    for dx_c in -rx_cells..=rx_cells {
                        let ix = (cx_i + dx_c).rem_euclid(gx as isize) as usize;
                        let c = iy * gx + ix;
                        if self.planes[b_off + c] >= 0.5 {
                            continue;
                        }
                        let wx = (ix as f64 + 0.5) * cw;
                        let mut ddx = wx - bx;
                        if ddx > 0.5 * ww {
                            ddx -= ww;
                        } else if ddx < -0.5 * ww {
                            ddx += ww;
                        }
                        let r2 = ddx * ddx + ddy2;
                        if r2 <= cutoff * cutoff {
                            let dens = f64::from(cell_density.get(c).copied().unwrap_or(0.0));
                            let shade = 1.0 / (1.0 + shade_k * dens);
                            w_sum += (-r2 * inv_two_sig2).exp() * shade;
                        }
                    }
                }
                if w_sum <= 1e-18 {
                    continue;
                }
                let scale = per_bloom / w_sum;

                // Pass B: deposit exact normalized energy + pure bloom chemical moment
                for dy_c in -ry_cells..=ry_cells {
                    let iy = (cy_i + dy_c).rem_euclid(gy as isize) as usize;
                    let wy = (iy as f64 + 0.5) * ch;
                    let mut ddy = wy - by;
                    if ddy > 0.5 * wh {
                        ddy -= wh;
                    } else if ddy < -0.5 * wh {
                        ddy += wh;
                    }
                    let ddy2 = ddy * ddy;
                    if ddy2 > cutoff * cutoff {
                        continue;
                    }
                    for dx_c in -rx_cells..=rx_cells {
                        let ix = (cx_i + dx_c).rem_euclid(gx as isize) as usize;
                        let c = iy * gx + ix;
                        if self.planes[b_off + c] >= 0.5 {
                            continue;
                        }
                        let wx = (ix as f64 + 0.5) * cw;
                        let mut ddx = wx - bx;
                        if ddx > 0.5 * ww {
                            ddx -= ww;
                        } else if ddx < -0.5 * ww {
                            ddx += ww;
                        }
                        let r2 = ddx * ddx + ddy2;
                        if r2 <= cutoff * cutoff {
                            let dens = f64::from(cell_density.get(c).copied().unwrap_or(0.0));
                            let shade = 1.0 / (1.0 + shade_k * dens);
                            let de = scale * (-r2 * inv_two_sig2).exp() * shade;
                            let e_old = self.planes[c];
                            let e_new = e_old + de as f32;
                            let actual_de = f64::from(e_new) - f64::from(e_old);
                            if actual_de > 0.0 {
                                self.planes[c] = e_new;
                                credited.add(actual_de);
                                for (k, &dk) in spec.direction.iter().enumerate() {
                                    let idx = (V4_FIRST_MOMENT_PLANE + k) * n + c;
                                    self.planes[idx] += (actual_de * purity * dk) as f32;
                                }
                                self.clamp_cell_cone_f32(c);
                            }
                        }
                    }
                }
            }
        }

        credited.value()
    }

    fn open_cic_stencil(&self, pos: [f64; 2]) -> ([usize; 4], [f64; 4]) {
        let gx = self.grid.cells_x() as usize;
        let gy = self.grid.cells_y() as usize;
        let fx = (pos[0] / self.grid.cell_width() - 0.5).rem_euclid(gx as f64);
        let fy = (pos[1] / self.grid.cell_height() - 0.5).rem_euclid(gy as f64);
        let ix0 = (fx.floor() as usize) % gx;
        let iy0 = (fy.floor() as usize) % gy;
        let ix1 = (ix0 + 1) % gx;
        let iy1 = (iy0 + 1) % gy;
        let tx = fx - fx.floor();
        let ty = fy - fy.floor();

        let cells = [
            iy0 * gx + ix0,
            iy0 * gx + ix1,
            iy1 * gx + ix0,
            iy1 * gx + ix1,
        ];
        let raw_w = [
            (1.0 - tx) * (1.0 - ty),
            tx * (1.0 - ty),
            (1.0 - tx) * ty,
            tx * ty,
        ];
        let mut weights = [0.0_f64; 4];
        let mut open_sum = 0.0_f64;
        for i in 0..4 {
            if !self.is_solid(cells[i]) {
                weights[i] = raw_w[i];
                open_sum += raw_w[i];
            }
        }
        if open_sum > 1e-12 {
            let inv = 1.0 / open_sum;
            for w in &mut weights {
                *w *= inv;
            }
        } else {
            // Fallback to nearest open cell or single cell if all 4 corners are walls
            weights = [0.0; 4];
        }
        (cells, weights)
    }

    fn clamp_cell_cone_f32(&mut self, c: usize) {
        let n = self.cell_count();
        let e = f64::from(self.planes[c]);
        if e <= 0.0 {
            self.planes[c] = 0.0;
            for k in 0..V4_MOMENT_COUNT {
                self.planes[(V4_FIRST_MOMENT_PLANE + k) * n + c] = 0.0;
            }
            return;
        }
        let mut m2 = 0.0_f64;
        for k in 0..V4_MOMENT_COUNT {
            let mk = f64::from(self.planes[(V4_FIRST_MOMENT_PLANE + k) * n + c]);
            m2 += mk * mk;
        }
        let norm = m2.sqrt();
        if norm > e && norm > 0.0 {
            // Shrink radially by 1-2 ulp below `e` so F32 rounding never exceeds the cone.
            let s = (e * (1.0 - 1e-6)) / norm;
            for k in 0..V4_MOMENT_COUNT {
                let idx = (V4_FIRST_MOMENT_PLANE + k) * n + c;
                self.planes[idx] = (f64::from(self.planes[idx]) * s) as f32;
            }
        }
    }

    fn build_barriers(&mut self, env: &V4EnvironmentConfig) {
        let gx = self.grid.cells_x() as usize;
        let gy = self.grid.cells_y() as usize;
        let n = self.cell_count();
        let b_off = V4_BARRIER_PLANE * n;
        for v in &mut self.planes[b_off..b_off + n] {
            *v = 0.0;
        }
        if !env.enabled || env.layout == "open" {
            self.open_cell_count = n;
            return;
        }
        let thick = (env.wall_thickness_cells as usize).max(1);
        let slit = env.slit_width_cells as usize;

        // Outer border frame
        for y in 0..gy {
            for x in 0..gx {
                if x < thick
                    || x >= gx.saturating_sub(thick)
                    || y < thick
                    || y >= gy.saturating_sub(thick)
                {
                    self.planes[b_off + y * gx + x] = 1.0;
                }
            }
        }

        if matches!(env.layout.as_str(), "chambers" | "maze") {
            let cx = (env.chamber_count_x as usize).max(1);
            let cy = (env.chamber_count_y as usize).max(1);
            let cell_w = gx / cx;
            let cell_h = gy / cy;
            // Vertical partitions with centered slits
            for ix_wall in 1..cx {
                let wx = ix_wall * cell_w;
                for iy_ch in 0..cy {
                    let y0 = iy_ch * cell_h;
                    let y1 = if iy_ch + 1 == cy {
                        gy
                    } else {
                        (iy_ch + 1) * cell_h
                    };
                    let y_mid = (y0 + y1) / 2;
                    for y in y0..y1 {
                        let in_slit = slit > 0 && y.abs_diff(y_mid) * 2 < slit;
                        if !in_slit {
                            for dx in 0..thick {
                                if wx + dx < gx {
                                    self.planes[b_off + y * gx + (wx + dx)] = 1.0;
                                }
                            }
                        }
                    }
                }
            }
            // Horizontal partitions with centered slits
            for iy_wall in 1..cy {
                let wy = iy_wall * cell_h;
                for ix_ch in 0..cx {
                    let x0 = ix_ch * cell_w;
                    let x1 = if ix_ch + 1 == cx {
                        gx
                    } else {
                        (ix_ch + 1) * cell_w
                    };
                    let x_mid = (x0 + x1) / 2;
                    for x in x0..x1 {
                        let in_slit = slit > 0 && x.abs_diff(x_mid) * 2 < slit;
                        if !in_slit {
                            for dy in 0..thick {
                                if wy + dy < gy {
                                    self.planes[b_off + (wy + dy) * gx + x] = 1.0;
                                }
                            }
                        }
                    }
                }
            }
        }

        self.refresh_open_cell_count();
    }
}

/// Build deterministic drifting bloom specs from `world_seed` (`INV-11`).
///
/// # Errors
/// Returns [`CoreError`] if semantic RNG lane construction fails.
pub fn build_bloom_specs(
    world_seed: u64,
    grid: &FieldGrid,
    ambient: &V4AmbientConfig,
) -> Result<Vec<V4BloomSpec>, CoreError> {
    let count = ambient.bloom_count as usize;
    if count == 0 {
        return Ok(Vec::new());
    }
    let rng = SemanticRng::new(world_seed);
    let ww = grid.world_width();
    let wh = grid.world_height();
    let speed = ambient.bloom_speed.max(0.0);

    let lane = Lane::new(0, LaneKind::Affinity, 0)?;
    let mut out = Vec::with_capacity(count);
    for i in 0..count {
        let w0 = rng.block(Address {
            stream: Stream::SourcePlacement,
            entity: i as u64,
            ordinal: 0,
            lane,
            draw: 0,
        });
        let w1 = rng.block(Address {
            stream: Stream::SourceChemistry,
            entity: i as u64,
            ordinal: 1,
            lane,
            draw: 0,
        });
        let x0 = half_open_unit(w0[0]) * ww;
        let y0 = half_open_unit(w0[1]) * wh;
        let angle = half_open_unit(w0[2]) * TAU;
        let phase = half_open_unit(w0[3]);

        // Deterministic unit 4D chemical direction covering S^3 evenly
        let mut dir = [0.0_f64; V4_MOMENT_COUNT];
        let mut n2 = 0.0_f64;
        for k in 0..V4_MOMENT_COUNT {
            let v = half_open_unit(w1[k]) * 2.0 - 1.0;
            dir[k] = v;
            n2 += v * v;
        }
        if n2 > 1e-12 {
            let inv = 1.0 / n2.sqrt();
            for d in &mut dir {
                *d *= inv;
            }
        } else {
            dir[0] = 1.0;
        }

        out.push(V4BloomSpec {
            origin: [x0, y0],
            velocity: [speed * angle.cos(), speed * angle.sin()],
            direction: dir,
            phase,
        });
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use flife_core::model::{
        FIELD_ECOLOGY_V4, V4_ACTION_WIDTH, V4_MOMENT_CHANNELS, V4_RECURRENT_WIDTH, V4_SENSOR_WIDTH,
    };
    use flife_core::{RunConfig, V4Config, validate};

    const STARTER: &str = include_str!("../../../presets/reference-small-world.toml");

    fn test_v4_validated() -> ValidatedConfig {
        let mut cfg = RunConfig::from_toml(STARTER).expect("starter");
        cfg.model = FIELD_ECOLOGY_V4.to_owned();
        cfg.world.width = 64.0;
        cfg.world.height = 64.0;
        cfg.world.grid_width = 32;
        cfg.world.grid_height = 32;
        cfg.world.moment_channels = V4_MOMENT_CHANNELS;
        cfg.sensors.schema = "contact-quadrant-28-v4".to_owned();
        cfg.sensors.minimum_scale_world_units = 2.0;
        cfg.sensors.initial_scale_world_units = 2.0;
        cfg.controller.family = "independent-cellular-recurrent-mlp-v4".to_owned();
        cfg.controller.input_width = V4_SENSOR_WIDTH;
        cfg.controller.output_width = V4_ACTION_WIDTH;
        cfg.controller.hidden_widths = vec![16];
        cfg.controller.recurrent_state_width = Some(V4_RECURRENT_WIDTH);
        cfg.architecture_mutation.enabled = false;
        cfg.architecture_mutation.catalog = "cellular-28-16-catalog-v4".to_owned();
        cfg.architecture_mutation.maximum_parameters = 2048;
        cfg.presentation.color_mapping = "expressed-v4".to_owned();
        let mut v4 = V4Config::default();
        v4.ambient.bloom_count = 4;
        v4.ambient.bloom_radius = 6.0;
        v4.ambient.bloom_speed = 1.5;
        v4.ambient.canopy_shading = 0.0;
        cfg.v4 = Some(v4);
        validate(cfg).expect("validate")
    }

    #[test]
    fn v4_field_drifting_blooms_conserve_power_and_preserve_inv01_inv02() {
        let val = test_v4_validated();
        let cfg = val.config();
        let v4 = cfg.v4.as_ref().expect("v4");
        let dt = TimeStep::new(1, 32).expect("dt");
        let mut field = V4FieldState::from_validated(&val, BufferLimits::host()).expect("field");
        let zeros = vec![0.0_f32; field.cell_count()];

        let e0 = field.conserved_energy_total();
        let expected_power = v4.ambient.power_per_area * 64.0 * 64.0 * dt.seconds_per_tick();
        let injected = field.inject_ambient_blooms(Tick::new(10), dt, &v4.ambient, &zeros);
        let e1 = field.conserved_energy_total();
        assert!((injected - expected_power).abs() / expected_power < 1e-4);
        assert!(((e1 - e0) - injected).abs() < 1e-3);

        let decay = field
            .step_transport(dt, 0.4, 0.05, &v4.morphogens)
            .expect("transport");
        let e2 = field.conserved_energy_total();
        assert!(((e1 - e2) - decay).abs() < 1e-3);
        field
            .check_invariants(ConeTolerance::new(1e-5, 1e-5).expect("tol"))
            .expect("INV-01 and INV-02 hold");
    }
}
