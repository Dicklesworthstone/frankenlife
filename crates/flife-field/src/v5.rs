//! 6-plane planar field state, 3-level mipmap vision pyramid (`L0/L1/L2`),
//! exact conserved energy transport (`INV-01`, `INV-03`), 4-channel chemical
//! signal field, scarce pulsing nutrient pockets / top-down sunlight / seafloor
//! vents, and static Neumann barriers (`open`, `benthic`, `chambers`) for
//! `field-ecology-v5`.
//!
//! Authoritative planar F32 layout (`6 * G_x * G_y` values, row-major per plane):
//! - Plane `0`: conserved nutrient energy `e >= 0`
//! - Planes `1..5`: 4 signed chemical signal channels `M_0..M_3`
//! - Plane `5`: static impermeable barrier mask `B in {0.0, 1.0}`
//!
//! Derived read-only vision mipmaps (rebuilt after field commit, `5` active planes):
//! - `L1`: `(G_x / 4) x (G_y / 4)` exact `4x4` average (~8 cell diameters scale)
//! - `L2`: `(G_x / 16) x (G_y / 16)` exact `4x4` average of `L1` (~32 cell diameters scale)

use std::f64::consts::TAU;

use flife_core::clock::{Tick, TickSpan, TimeStep};
use flife_core::ledger::CompensatedSum;
use flife_core::model::{V5_CHEM_CHANNELS, V5_FIELD_PLANES};
use flife_core::rng::{Address, Lane, LaneKind, SemanticRng, Stream, half_open_unit};
use flife_core::v5::{V5EnvironmentConfig, V5ResourcesConfig};
use flife_core::{CoreError, ValidatedConfig};

use crate::footprint::BufferLimits;
use crate::grid::FieldGrid;
use crate::v3::diffuse_and_decay_plane_neumann;

/// Plane index of conserved nutrient energy `e`.
pub const V5_ENERGY_PLANE: usize = 0;

/// First plane index of the 4 diffusible chemical signal channels `M_0..M_3`.
pub const V5_FIRST_CHEM_PLANE: usize = 1;

/// Number of diffusible chemical signal channels (`4`).
pub const V5_CHEM_COUNT: usize = V5_CHEM_CHANNELS as usize;

/// Number of active mipmapped signal planes (`1` energy + `4` chemical = `5`).
pub const V5_ACTIVE_PLANES: usize = 1 + V5_CHEM_COUNT;

/// Plane index of static impermeable barrier mask `B` (`0.0` = open, `1.0` = solid).
pub const V5_BARRIER_PLANE: usize = 5;

/// Total authoritative F32 planes in [`V5FieldState`] (`6`).
pub const V5_PLANES: usize = V5_FIELD_PLANES as usize;

/// Body-frame SO(2)/SO(4)-invariant multi-scale chemical & food vision sample.
#[derive(Debug, Clone, Copy, Default)]
pub struct V5VisionSample {
    /// Near (`L0`) nutrient energy value & body-frame gradient `(par, perp)`.
    pub e_near: f64,
    /// Near (`L0`) nutrient gradient parallel to heading.
    pub grad_e_near_par: f64,
    /// Near (`L0`) nutrient gradient perpendicular (90 deg CCW) to heading.
    pub grad_e_near_perp: f64,

    /// Far (`L2`) nutrient energy value & body-frame gradient `(par, perp)`.
    pub e_far: f64,
    /// Far (`L2`) nutrient gradient parallel to heading.
    pub grad_e_far_par: f64,
    /// Far (`L2`) nutrient gradient perpendicular to heading.
    pub grad_e_far_perp: f64,

    /// Near (`L0`) self/kin chemical signal `c_base . M` and body-frame gradient.
    pub kin_near: f64,
    /// Near (`L0`) kin gradient parallel to heading.
    pub grad_kin_near_par: f64,
    /// Near (`L0`) kin gradient perpendicular to heading.
    pub grad_kin_near_perp: f64,

    /// Mid (`L1`) self/kin chemical signal and body-frame gradient.
    pub kin_mid: f64,
    /// Mid (`L1`) kin gradient parallel to heading.
    pub grad_kin_mid_par: f64,
    /// Mid (`L1`) kin gradient perpendicular to heading.
    pub grad_kin_mid_perp: f64,

    /// Near (`L0`) foreign/non-kin chemical signal and body-frame gradient.
    pub other_near: f64,
    /// Near (`L0`) foreign gradient parallel to heading.
    pub grad_other_near_par: f64,
    /// Near (`L0`) foreign gradient perpendicular to heading.
    pub grad_other_near_perp: f64,

    /// Mid (`L1`) foreign/non-kin chemical signal and body-frame gradient.
    pub other_mid: f64,
    /// Mid (`L1`) foreign gradient parallel to heading.
    pub grad_other_mid_par: f64,
    /// Mid (`L1`) foreign gradient perpendicular to heading.
    pub grad_other_mid_perp: f64,

    /// Near (`L0`) epigenetic organ signal `c_eff . M` and parallel gradient.
    pub epi_near: f64,
    /// Near (`L0`) epigenetic organ gradient parallel to heading.
    pub grad_epi_near_par: f64,
}

/// Deterministic parameters for one compact drifting/pulsing nutrient pocket or seafloor vent.
#[derive(Debug, Clone, Copy)]
pub struct V5PocketSpec {
    /// Initial center `[x0, y0]` in `[0, W) x [0, H)`.
    pub origin: [f64; 2],
    /// Constant drift velocity `[vx, vy]` in world units per second.
    pub velocity: [f64; 2],
    /// Phase offset in `[0, 1)` for staggered `sin^2` pulsing (keeps global power smooth).
    pub phase: f64,
}

/// Authoritative 6-plane F32 field state + derived `L1`/`L2` vision mipmaps for `field-ecology-v5`.
#[derive(Debug, Clone)]
pub struct V5FieldState {
    grid: FieldGrid,
    planes: Vec<f32>,
    scratch_plane: Vec<f32>,
    l1_planes: Vec<f32>,
    l2_planes: Vec<f32>,
    l1_w: usize,
    l1_h: usize,
    l2_w: usize,
    l2_h: usize,
    clamp_y: bool,
    open_cell_count: usize,
    pockets: Vec<V5PocketSpec>,
}

impl V5FieldState {
    /// Allocate and initialize a 6-plane field + 3-level vision pyramid from a validated `v5` config.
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
        let gx = grid.cells_x() as usize;
        let gy = grid.cells_y() as usize;
        let n_cells = gx.checked_mul(gy).ok_or(CoreError::Overflow {
            quantity: "v5 field cells",
        })?;
        let l1_w = (gx / 4).max(1);
        let l1_h = (gy / 4).max(1);
        let l2_w = (gx / 16).max(1);
        let l2_h = (gy / 16).max(1);
        let total_f32 = V5_PLANES.checked_mul(n_cells).ok_or(CoreError::Overflow {
            quantity: "v5 field elements",
        })?;
        let mip_f32 = V5_ACTIVE_PLANES * (l1_w * l1_h + l2_w * l2_h);
        let bytes = ((total_f32 + mip_f32) as u64)
            .checked_mul(4)
            .ok_or(CoreError::Overflow {
                quantity: "v5 field bytes",
            })?;
        limits.admit("v5 field bytes", bytes)?;

        let mut state = Self {
            grid,
            planes: vec![0.0_f32; total_f32],
            scratch_plane: vec![0.0_f32; n_cells],
            l1_planes: vec![0.0_f32; V5_ACTIVE_PLANES * l1_w * l1_h],
            l2_planes: vec![0.0_f32; V5_ACTIVE_PLANES * l2_w * l2_h],
            l1_w,
            l1_h,
            l2_w,
            l2_h,
            clamp_y: false,
            open_cell_count: n_cells,
            pockets: Vec::new(),
        };

        if let Some(v5) = cfg.v5.as_ref() {
            state.apply_environment_mask(&v5.environment);
            state.pockets = build_pockets(cfg.seed, grid, &v5.resources)?;
        }

        // Seed initial conserved energy only on open cells.
        let init_e = cfg.field_initialization.energy_per_cell as f32;
        if init_e > 0.0 {
            let mut open = 0_usize;
            for c in 0..n_cells {
                if state.planes[V5_BARRIER_PLANE * n_cells + c] < 0.5 {
                    state.planes[V5_ENERGY_PLANE * n_cells + c] = init_e;
                    open += 1;
                }
            }
            state.open_cell_count = open;
        } else {
            state.recount_open_cells();
        }
        state.rebuild_pyramid();
        Ok(state)
    }

    /// Underlying spatial grid.
    #[must_use]
    pub const fn grid(&self) -> FieldGrid {
        self.grid
    }

    /// Number of cells per plane (`grid_width * grid_height`).
    #[must_use]
    pub fn cell_count(&self) -> usize {
        (self.grid.cells_x() as usize) * (self.grid.cells_y() as usize)
    }

    /// Number of non-barrier open fluid cells.
    #[must_use]
    pub const fn open_cell_count(&self) -> usize {
        self.open_cell_count
    }

    /// Whether vertical boundaries are clamped (true in `"benthic"` water column).
    #[must_use]
    pub const fn clamp_y(&self) -> bool {
        self.clamp_y
    }

    /// Deterministic nutrient pocket/vent descriptors.
    #[must_use]
    pub fn pockets(&self) -> &[V5PocketSpec] {
        &self.pockets
    }

    /// Read-only slice of all `6` contiguous planes.
    #[must_use]
    pub fn raw_planes(&self) -> &[f32] {
        &self.planes
    }

    /// Mutable slice of all `6` contiguous planes.
    pub fn raw_planes_mut(&mut self) -> &mut [f32] {
        &mut self.planes
    }

    /// Read-only slice of one plane (`0..6`).
    #[must_use]
    pub fn plane(&self, plane: usize) -> &[f32] {
        let n = self.cell_count();
        &self.planes[plane * n..(plane + 1) * n]
    }

    /// Mutable slice of one plane (`0..6`).
    pub fn plane_mut(&mut self, plane: usize) -> &mut [f32] {
        let n = self.cell_count();
        &mut self.planes[plane * n..(plane + 1) * n]
    }

    /// Read-only `L1` (`4x4`) vision mipmap slice (`5 * l1_w * l1_h`).
    #[must_use]
    pub fn l1_planes(&self) -> &[f32] {
        &self.l1_planes
    }

    /// Read-only `L2` (`16x16`) vision mipmap slice (`5 * l2_w * l2_h`).
    #[must_use]
    pub fn l2_planes(&self) -> &[f32] {
        &self.l2_planes
    }

    /// `L1` grid width and height.
    #[must_use]
    pub const fn l1_dims(&self) -> (usize, usize) {
        (self.l1_w, self.l1_h)
    }

    /// `L2` grid width and height.
    #[must_use]
    pub const fn l2_dims(&self) -> (usize, usize) {
        (self.l2_w, self.l2_h)
    }

    /// Recount non-barrier open cells after barrier updates or restore.
    pub fn recount_open_cells(&mut self) {
        let n = self.cell_count();
        let b = &self.planes[V5_BARRIER_PLANE * n..(V5_BARRIER_PLANE + 1) * n];
        self.open_cell_count = b.iter().filter(|&&v| v < 0.5).count();
    }

    /// Build static barrier geometry on Plane `5` (`open`, `benthic`, or `chambers`).
    pub fn apply_environment_mask(&mut self, env: &V5EnvironmentConfig) {
        let gx = self.grid.cells_x() as usize;
        let gy = self.grid.cells_y() as usize;
        let n = gx * gy;
        let b = &mut self.planes[V5_BARRIER_PLANE * n..(V5_BARRIER_PLANE + 1) * n];
        b.fill(0.0);
        self.clamp_y = false;

        if !env.enabled || env.layout == "open" {
            self.open_cell_count = n;
            return;
        }

        if env.layout == "benthic" {
            self.clamp_y = true;
            let thick = (env.wall_thickness_cells as usize).clamp(1, (gy / 8).max(1));
            for y in 0..thick {
                for x in 0..gx {
                    b[y * gx + x] = 1.0;
                    b[(gy - 1 - y) * gx + x] = 1.0;
                }
            }
            self.recount_open_cells();
            return;
        }

        if env.layout == "chambers" {
            let cx = (env.chamber_count_x as usize).max(1);
            let cy = (env.chamber_count_y as usize).max(1);
            let thick = (env.wall_thickness_cells as usize).max(1);
            let slit = env.slit_width_cells as usize;

            let room_w = gx / cx;
            let room_h = gy / cy;
            if room_w > thick + 2 {
                for k in 0..cx {
                    let wx0 = (k * gx) / cx;
                    for dx in 0..thick {
                        let x = (wx0 + dx) % gx;
                        for y in 0..gy {
                            let local_y = y % room_h.max(1);
                            let mid_y = room_h / 2;
                            let in_slit = slit > 0
                                && local_y >= mid_y.saturating_sub(slit / 2)
                                && local_y < mid_y + slit.div_ceil(2);
                            if !in_slit {
                                b[y * gx + x] = 1.0;
                            }
                        }
                    }
                }
            }
            if room_h > thick + 2 {
                for k in 0..cy {
                    let wy0 = (k * gy) / cy;
                    for dy in 0..thick {
                        let y = (wy0 + dy) % gy;
                        for x in 0..gx {
                            let local_x = x % room_w.max(1);
                            let mid_x = room_w / 2;
                            let in_slit = slit > 0
                                && local_x >= mid_x.saturating_sub(slit / 2)
                                && local_x < mid_x + slit.div_ceil(2);
                            if !in_slit {
                                b[y * gx + x] = 1.0;
                            }
                        }
                    }
                }
            }
            self.recount_open_cells();
        }
    }

    /// Whether grid cell `(ix, iy)` is a solid barrier.
    #[must_use]
    pub fn is_barrier_cell(&self, ix: usize, iy: usize) -> bool {
        let gx = self.grid.cells_x() as usize;
        let gy = self.grid.cells_y() as usize;
        let n = gx * gy;
        let x = ix % gx;
        let y = if self.clamp_y {
            iy.min(gy - 1)
        } else {
            iy % gy
        };
        self.planes[V5_BARRIER_PLANE * n + y * gx + x] >= 0.5
    }

    /// Whether world position `pos` lies inside a solid barrier cell.
    #[must_use]
    pub fn is_barrier_pos(&self, pos: [f64; 2]) -> bool {
        let w = self.grid.world_width();
        let h = self.grid.world_height();
        let gx = self.grid.cells_x() as usize;
        let gy = self.grid.cells_y() as usize;
        let wx = pos[0].rem_euclid(w);
        let wy = if self.clamp_y {
            pos[1].clamp(0.0, h - 1e-6)
        } else {
            pos[1].rem_euclid(h)
        };
        let ix = ((wx / self.grid.cell_width()).floor() as isize).rem_euclid(gx as isize) as usize;
        let iy = if self.clamp_y {
            ((wy / self.grid.cell_height()).floor() as isize).clamp(0, (gy - 1) as isize) as usize
        } else {
            ((wy / self.grid.cell_height()).floor() as isize).rem_euclid(gy as isize) as usize
        };
        self.is_barrier_cell(ix, iy)
    }

    /// Total conserved nutrient energy across the entire grid (`INV-01`/`INV-03`).
    #[must_use]
    pub fn total_energy(&self) -> f64 {
        let n = self.cell_count();
        let mut sum = CompensatedSum::default();
        for &e in &self.planes[..n] {
            sum.add(f64::from(e));
        }
        sum.value()
    }

    /// Rebuild derived `L1` (`4x4`) and `L2` (`16x16`) vision mipmaps from `L0`.
    pub fn rebuild_pyramid(&mut self) {
        let gx = self.grid.cells_x() as usize;
        let gy = self.grid.cells_y() as usize;
        let n0 = gx * gy;
        let n1 = self.l1_w * self.l1_h;
        let n2 = self.l2_w * self.l2_h;

        // L0 -> L1 (exact 4x4 block average)
        for p in 0..V5_ACTIVE_PLANES {
            let src = &self.planes[p * n0..(p + 1) * n0];
            let dst = &mut self.l1_planes[p * n1..(p + 1) * n1];
            for by in 0..self.l1_h {
                let y0 = by * 4;
                for bx in 0..self.l1_w {
                    let x0 = bx * 4;
                    let mut acc = 0.0_f32;
                    for dy in 0..4 {
                        let row = (y0 + dy) * gx + x0;
                        acc += src[row] + src[row + 1] + src[row + 2] + src[row + 3];
                    }
                    dst[by * self.l1_w + bx] = acc * 0.0625_f32;
                }
            }
        }

        // L1 -> L2 (exact 4x4 block average)
        for p in 0..V5_ACTIVE_PLANES {
            let src = &self.l1_planes[p * n1..(p + 1) * n1];
            let dst = &mut self.l2_planes[p * n2..(p + 1) * n2];
            for by in 0..self.l2_h {
                let y0 = by * 4;
                for bx in 0..self.l2_w {
                    let x0 = bx * 4;
                    let mut acc = 0.0_f32;
                    for dy in 0..4 {
                        let row = (y0 + dy) * self.l1_w + x0;
                        acc += src[row] + src[row + 1] + src[row + 2] + src[row + 3];
                    }
                    dst[by * self.l2_w + bx] = acc * 0.0625_f32;
                }
            }
        }

        // One separable [1, 2, 1]/4 binomial smooth on L1 and L2 so distance vision
        // is radially smooth across cell boundaries with zero box-grid aliasing.
        smooth_mip_level(&mut self.l1_planes, self.l1_w, self.l1_h, self.clamp_y);
        smooth_mip_level(&mut self.l2_planes, self.l2_w, self.l2_h, self.clamp_y);
    }

    /// Sample exact 3-level (`L0`, `L1`, `L2`) SO(2)/SO(4)-invariant body-frame
    /// chemical & food vision at `pos`, `heading`, genetic `c_base`, and expressed `c_eff`.
    #[must_use]
    pub fn sample_vision(
        &self,
        pos: [f64; 2],
        heading: f64,
        c_base: &[f32; V5_CHEM_COUNT],
        c_eff: &[f32; V5_CHEM_COUNT],
        far_enabled: bool,
    ) -> V5VisionSample {
        let px = heading.cos();
        let py = heading.sin();
        let perp_x = -py;
        let perp_y = px;

        let gx = self.grid.cells_x() as usize;
        let gy = self.grid.cells_y() as usize;
        let n0 = gx * gy;

        let (
            e_near,
            ge_nx,
            ge_ny,
            kin_near,
            gkn_x,
            gkn_y,
            oth_near,
            gon_x,
            gon_y,
            epi_near,
            gep_x,
            gep_y,
        ) = sample_level(
            &self.planes,
            gx,
            gy,
            n0,
            self.grid.world_width(),
            self.grid.world_height(),
            self.clamp_y,
            pos,
            c_base,
            c_eff,
            true,
        );

        let (kin_mid, gkm_x, gkm_y, oth_mid, gom_x, gom_y) = if far_enabled {
            let n1 = self.l1_w * self.l1_h;
            let (_, _, _, km, kmx, kmy, om, omx, omy, _, _, _) = sample_level(
                &self.l1_planes,
                self.l1_w,
                self.l1_h,
                n1,
                self.grid.world_width(),
                self.grid.world_height(),
                self.clamp_y,
                pos,
                c_base,
                c_eff,
                false,
            );
            (km, kmx, kmy, om, omx, omy)
        } else {
            (0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
        };

        let (e_far, ge_fx, ge_fy) = if far_enabled {
            let n2 = self.l2_w * self.l2_h;
            sample_scalar_plane(
                &self.l2_planes[..n2],
                self.l2_w,
                self.l2_h,
                self.grid.world_width(),
                self.grid.world_height(),
                self.clamp_y,
                pos,
            )
        } else {
            (0.0, 0.0, 0.0)
        };

        V5VisionSample {
            e_near,
            grad_e_near_par: ge_nx * px + ge_ny * py,
            grad_e_near_perp: ge_nx * perp_x + ge_ny * perp_y,
            e_far,
            grad_e_far_par: ge_fx * px + ge_fy * py,
            grad_e_far_perp: ge_fx * perp_x + ge_fy * perp_y,
            kin_near,
            grad_kin_near_par: gkn_x * px + gkn_y * py,
            grad_kin_near_perp: gkn_x * perp_x + gkn_y * perp_y,
            kin_mid,
            grad_kin_mid_par: gkm_x * px + gkm_y * py,
            grad_kin_mid_perp: gkm_x * perp_x + gkm_y * perp_y,
            other_near: oth_near,
            grad_other_near_par: gon_x * px + gon_y * py,
            grad_other_near_perp: gon_x * perp_x + gon_y * perp_y,
            other_mid: oth_mid,
            grad_other_mid_par: gom_x * px + gom_y * py,
            grad_other_mid_perp: gom_x * perp_x + gom_y * perp_y,
            epi_near,
            grad_epi_near_par: gep_x * px + gep_y * py,
        }
    }

    /// Bilinear CIC deposit of conserved energy `amount >= 0` into Plane `0`,
    /// masking out any barrier corners and renormalizing weights onto open corners
    /// so `INV-03` holds exactly! Returns exact deposited F32 sum.
    pub fn deposit_energy_cic(&mut self, pos: [f64; 2], amount: f64) -> f64 {
        if amount <= 0.0 || !amount.is_finite() {
            return 0.0;
        }
        let (cells, weights) = self.open_cic_weights(pos);
        let n = self.cell_count();
        let e_plane = &mut self.planes[..n];
        let mut deposited = 0.0_f64;
        for (&c, &w) in cells.iter().zip(weights.iter()) {
            if w > 0.0 {
                let before = f64::from(e_plane[c]);
                let after = (before + amount * w) as f32;
                e_plane[c] = after;
                deposited += f64::from(after) - before;
            }
        }
        deposited
    }

    /// Bilinear CIC deposit of 4D chemical signal `amount * dir[0..4]` into Planes `1..5`
    /// (open cells only).
    pub fn deposit_chem_cic(&mut self, pos: [f64; 2], amount: f64, dir: &[f32; V5_CHEM_COUNT]) {
        if amount <= 0.0 || !amount.is_finite() {
            return;
        }
        let (cells, weights) = self.open_cic_weights(pos);
        let n = self.cell_count();
        for ch in 0..V5_CHEM_COUNT {
            let amp = amount * f64::from(dir[ch]);
            if amp.abs() <= 1e-12 {
                continue;
            }
            let plane = &mut self.planes
                [(V5_FIRST_CHEM_PLANE + ch) * n..(V5_FIRST_CHEM_PLANE + ch + 1) * n];
            for (&c, &w) in cells.iter().zip(weights.iter()) {
                if w > 0.0 {
                    plane[c] = (f64::from(plane[c]) + amp * w).clamp(-32.0, 32.0) as f32;
                }
            }
        }
    }

    /// Compute 4-corner bilinear CIC cell indices and weights renormalized over open cells.
    #[must_use]
    pub fn open_cic_weights(&self, pos: [f64; 2]) -> ([usize; 4], [f64; 4]) {
        let gx = self.grid.cells_x() as usize;
        let gy = self.grid.cells_y() as usize;
        let n = gx * gy;
        let w_world = self.grid.world_width();
        let h_world = self.grid.world_height();
        let wx = pos[0].rem_euclid(w_world);
        let wy = if self.clamp_y {
            pos[1].clamp(0.0, h_world - 1e-6)
        } else {
            pos[1].rem_euclid(h_world)
        };
        let ux = wx / self.grid.cell_width() - 0.5;
        let uy = wy / self.grid.cell_height() - 0.5;
        let ix0_i = ux.floor() as isize;
        let iy0_i = uy.floor() as isize;
        let fx = (ux - ix0_i as f64).clamp(0.0, 1.0);
        let fy = (uy - iy0_i as f64).clamp(0.0, 1.0);
        let ix0 = ix0_i.rem_euclid(gx as isize) as usize;
        let ix1 = (ix0 + 1) % gx;
        let (iy0, iy1) = if self.clamp_y {
            let y0 = iy0_i.clamp(0, (gy - 1) as isize) as usize;
            let y1 = (iy0_i + 1).clamp(0, (gy - 1) as isize) as usize;
            (y0, y1)
        } else {
            let y0 = iy0_i.rem_euclid(gy as isize) as usize;
            (y0, (y0 + 1) % gy)
        };
        let cells = [
            iy0 * gx + ix0,
            iy0 * gx + ix1,
            iy1 * gx + ix0,
            iy1 * gx + ix1,
        ];
        let mut weights = [
            (1.0 - fx) * (1.0 - fy),
            fx * (1.0 - fy),
            (1.0 - fx) * fy,
            fx * fy,
        ];
        let barrier = &self.planes[V5_BARRIER_PLANE * n..(V5_BARRIER_PLANE + 1) * n];
        let mut w_sum = 0.0_f64;
        for (k, &c) in cells.iter().enumerate() {
            if barrier[c] >= 0.5 {
                weights[k] = 0.0;
            } else {
                w_sum += weights[k];
            }
        }
        if w_sum > 1e-12 {
            let inv = 1.0 / w_sum;
            for w in &mut weights {
                *w *= inv;
            }
        }
        (cells, weights)
    }

    /// Advance transport (Neumann diffusion + decay) on Plane `0` (conserved energy)
    /// and Planes `1..5` (4 chemical signal channels), returning `(e_pre_decay, e_post_decay)`
    /// for exact `INV-03` accounting.
    ///
    /// # Errors
    /// Returns [`CoreError`] if decay factors are non-finite.
    pub fn step_transport(
        &mut self,
        src: &Self,
        energy_diffusion: f64,
        energy_decay: f64,
        chem_diffusion: f64,
        chem_decay: f64,
        dt: f64,
    ) -> Result<(f64, f64), CoreError> {
        let n = self.cell_count();
        let grid = self.grid;
        let barrier = &src.planes[V5_BARRIER_PLANE * n..(V5_BARRIER_PLANE + 1) * n];

        // Plane 0: conserved nutrient energy (non-negative)
        let (_subs_e, e_pre, e_post) = diffuse_and_decay_plane_neumann(
            grid,
            &src.planes[..n],
            barrier,
            &mut self.planes[..n],
            &mut self.scratch_plane,
            energy_diffusion,
            energy_decay,
            dt,
            true,
        )?;

        // Planes 1..5: 4 signed chemical signal channels
        for ch in 0..V5_CHEM_COUNT {
            let p = V5_FIRST_CHEM_PLANE + ch;
            let _ = diffuse_and_decay_plane_neumann(
                grid,
                &src.planes[p * n..(p + 1) * n],
                barrier,
                &mut self.planes[p * n..(p + 1) * n],
                &mut self.scratch_plane,
                chem_diffusion,
                chem_decay,
                dt,
                false,
            )?;
        }

        // Preserve static barrier mask
        self.planes[V5_BARRIER_PLANE * n..(V5_BARRIER_PLANE + 1) * n].copy_from_slice(barrier);
        Ok((e_pre, e_post))
    }

    /// Inject exact `C.17`-normalized scarce pulsing nutrient pockets, top-down
    /// sunlight, or seafloor vents into Plane `0`, returning exact injected energy.
    pub fn inject_resources(
        &mut self,
        res: &V5ResourcesConfig,
        cell_occupancy: &[u32],
        tick: Tick,
        timestep: TimeStep,
    ) -> f64 {
        if !res.enabled || res.power_per_area <= 0.0 || self.open_cell_count == 0 {
            return 0.0;
        }
        let dt = timestep.seconds(TickSpan::new(1));
        let t_s = (tick.get() as f64) * dt;
        let gx = self.grid.cells_x() as usize;
        let gy = self.grid.cells_y() as usize;
        let n = gx * gy;
        let cw = self.grid.cell_width();
        let ch = self.grid.cell_height();
        let w_world = self.grid.world_width();
        let h_world = self.grid.world_height();
        let open_area = (self.open_cell_count as f64) * cw * ch;
        let total_budget = res.power_per_area * open_area * dt;
        if total_budget <= 0.0 {
            return 0.0;
        }

        let inv_2sig2 = 1.0 / (2.0 * res.pocket_radius * res.pocket_radius).max(1e-6);
        let bg = res.background_fraction.clamp(0.0, 1.0);
        let period = res.pocket_period_seconds;

        // Precompute active pocket centers & staggered sin^2 pulse weights
        let mut active: Vec<([f64; 2], f64)> = Vec::with_capacity(self.pockets.len());
        for p in &self.pockets {
            let cx = (p.origin[0] + p.velocity[0] * t_s).rem_euclid(w_world);
            let cy = if res.mode == "vents" {
                p.origin[1]
            } else if self.clamp_y {
                // Bounce smoothly between top and bottom open water column
                let span = (h_world - 4.0 * ch).max(1.0);
                let u = ((p.origin[1] - 2.0 * ch) + p.velocity[1] * t_s).rem_euclid(2.0 * span);
                let folded = if u <= span { u } else { 2.0 * span - u };
                2.0 * ch + folded
            } else {
                (p.origin[1] + p.velocity[1] * t_s).rem_euclid(h_world)
            };
            let pulse = if period > 1e-6 {
                let s = (std::f64::consts::PI * (t_s / period + p.phase)).sin();
                s * s
            } else {
                1.0
            };
            if pulse > 1e-4 {
                active.push(([cx, cy], pulse));
            }
        }

        // Compute normalized spatial weights on open cells
        let barrier = &self.planes[V5_BARRIER_PLANE * n..(V5_BARRIER_PLANE + 1) * n];
        let mut w_sum = 0.0_f64;
        for iy in 0..gy {
            let wy = (iy as f64 + 0.5) * ch;
            let sun_y = if res.mode == "sunlight" {
                // Strong top-down pelagic sunlight attenuating exponentially with depth
                (-3.2 * (wy / h_world)).exp()
            } else {
                0.0
            };
            for ix in 0..gx {
                let c = iy * gx + ix;
                if barrier[c] >= 0.5 {
                    self.scratch_plane[c] = 0.0;
                    continue;
                }
                let wx = (ix as f64 + 0.5) * cw;
                let mut pocket_val = 0.0_f64;
                for &(ctr, pulse) in &active {
                    let mut dx = (wx - ctr[0]).abs();
                    if dx > 0.5 * w_world {
                        dx = w_world - dx;
                    }
                    let mut dy = (wy - ctr[1]).abs();
                    if !self.clamp_y && dy > 0.5 * h_world {
                        dy = h_world - dy;
                    }
                    let d2 = dx * dx + dy * dy;
                    if d2 < 9.0 * res.pocket_radius * res.pocket_radius {
                        pocket_val += pulse * (-d2 * inv_2sig2).exp();
                    }
                }
                let mut w_cell = if res.mode == "sunlight" {
                    (bg + (1.0 - bg) * sun_y) * (0.35 + 0.65 * pocket_val.min(2.0))
                } else {
                    bg + (1.0 - bg) * pocket_val
                };
                if res.canopy_shading > 0.0 {
                    let occ = f64::from(cell_occupancy.get(c).copied().unwrap_or(0));
                    w_cell /= 1.0 + res.canopy_shading * occ;
                }
                self.scratch_plane[c] = w_cell as f32;
                w_sum += w_cell;
            }
        }

        if w_sum <= 1e-12 {
            return 0.0;
        }
        let scale = total_budget / w_sum;
        let mut injected = CompensatedSum::default();
        for c in 0..n {
            let w_cell = f64::from(self.scratch_plane[c]);
            if w_cell > 0.0 {
                let before = f64::from(self.planes[c]);
                let after = (before + w_cell * scale) as f32;
                self.planes[c] = after;
                injected.add(f64::from(after) - before);
            }
        }
        injected.value()
    }
}

fn build_pockets(
    world_seed: u64,
    grid: FieldGrid,
    res: &V5ResourcesConfig,
) -> Result<Vec<V5PocketSpec>, CoreError> {
    let count = res.pocket_count as usize;
    if count == 0 {
        return Ok(Vec::new());
    }
    let rng = SemanticRng::new(world_seed);
    let lane = Lane::new(0, LaneKind::Affinity, 5)?;
    let w = grid.world_width();
    let h = grid.world_height();
    let ch = grid.cell_height();
    let mut out = Vec::with_capacity(count);
    for k in 0..count {
        let blk = rng.block(Address {
            stream: Stream::SourcePlacement,
            entity: (k as u64) + 1,
            ordinal: 5,
            lane,
            draw: 0,
        });
        let ox = half_open_unit(blk[0]) * w;
        let oy = if res.mode == "vents" {
            // Anchored along seafloor (just above bottom barrier row)
            h - 2.5 * ch
        } else {
            half_open_unit(blk[1]) * h
        };
        let ang = half_open_unit(blk[2]) * TAU;
        let spd = if res.mode == "vents" {
            0.0
        } else {
            res.pocket_speed * (0.65 + 0.70 * half_open_unit(blk[3]))
        };
        out.push(V5PocketSpec {
            origin: [ox, oy],
            velocity: [spd * ang.cos(), spd * ang.sin()],
            // Evenly staggered phases so global energy injection stays rock-steady!
            phase: (k as f64) / (count as f64),
        });
    }
    Ok(out)
}

#[expect(
    clippy::too_many_arguments,
    reason = "shared bilinear level sampler across L0 and L1 mipmaps"
)]
fn sample_level(
    planes: &[f32],
    lw: usize,
    lh: usize,
    n_cells: usize,
    world_w: f64,
    world_h: f64,
    clamp_y: bool,
    pos: [f64; 2],
    c_base: &[f32; V5_CHEM_COUNT],
    c_eff: &[f32; V5_CHEM_COUNT],
    want_epi: bool,
) -> (f64, f64, f64, f64, f64, f64, f64, f64, f64, f64, f64, f64) {
    let cw = world_w / (lw as f64);
    let ch = world_h / (lh as f64);
    let inv_cw = 1.0 / cw;
    let inv_ch = 1.0 / ch;

    let wx = pos[0].rem_euclid(world_w);
    let wy = if clamp_y {
        pos[1].clamp(0.0, world_h - 1e-6)
    } else {
        pos[1].rem_euclid(world_h)
    };
    let ux = wx * inv_cw - 0.5;
    let uy = wy * inv_ch - 0.5;
    let ix0_i = ux.floor() as isize;
    let iy0_i = uy.floor() as isize;
    let tx = (ux - ix0_i as f64).clamp(0.0, 1.0);
    let ty = (uy - iy0_i as f64).clamp(0.0, 1.0);
    let ix0 = ix0_i.rem_euclid(lw as isize) as usize;
    let ix1 = (ix0 + 1) % lw;
    let (iy0, iy1) = if clamp_y {
        let y0 = iy0_i.clamp(0, (lh - 1) as isize) as usize;
        let y1 = (iy0_i + 1).clamp(0, (lh - 1) as isize) as usize;
        (y0, y1)
    } else {
        let y0 = iy0_i.rem_euclid(lh as isize) as usize;
        (y0, (y0 + 1) % lh)
    };

    let c00 = iy0 * lw + ix0;
    let c10 = iy0 * lw + ix1;
    let c01 = iy1 * lw + ix0;
    let c11 = iy1 * lw + ix1;

    let w00 = (1.0 - tx) * (1.0 - ty);
    let w10 = tx * (1.0 - ty);
    let w01 = (1.0 - tx) * ty;
    let w11 = tx * ty;

    // Energy plane (0)
    let e00 = f64::from(planes[c00]);
    let e10 = f64::from(planes[c10]);
    let e01 = f64::from(planes[c01]);
    let e11 = f64::from(planes[c11]);
    let e_val = w00 * e00 + w10 * e10 + w01 * e01 + w11 * e11;
    let ge_x = ((e10 - e00) * (1.0 - ty) + (e11 - e01) * ty) * inv_cw;
    let ge_y = ((e01 - e00) * (1.0 - tx) + (e11 - e10) * tx) * inv_ch;

    // Project 4D chemical signal at each of the 4 corners onto SO(4)-invariant
    // (S_kin, S_other, S_epi) scalars, then compute exact bilinear value & gradient!
    let proj_corner = |cell: usize| -> (f64, f64, f64) {
        let m0 = f64::from(planes[n_cells + cell]);
        let m1 = f64::from(planes[2 * n_cells + cell]);
        let m2 = f64::from(planes[3 * n_cells + cell]);
        let m3 = f64::from(planes[4 * n_cells + cell]);
        let dot_b = m0 * f64::from(c_base[0])
            + m1 * f64::from(c_base[1])
            + m2 * f64::from(c_base[2])
            + m3 * f64::from(c_base[3]);
        let norm2 = m0 * m0 + m1 * m1 + m2 * m2 + m3 * m3;
        let perp2 = (norm2 - dot_b * dot_b).max(0.0);
        let anti = (-dot_b).max(0.0);
        let s_other = (perp2 + anti * anti + 1e-8).sqrt() - 1e-4;
        let s_epi = if want_epi {
            m0 * f64::from(c_eff[0])
                + m1 * f64::from(c_eff[1])
                + m2 * f64::from(c_eff[2])
                + m3 * f64::from(c_eff[3])
        } else {
            0.0
        };
        (dot_b, s_other.max(0.0), s_epi)
    };

    let (k00, o00, ep00) = proj_corner(c00);
    let (k10, o10, ep10) = proj_corner(c10);
    let (k01, o01, ep01) = proj_corner(c01);
    let (k11, o11, ep11) = proj_corner(c11);

    let k_val = w00 * k00 + w10 * k10 + w01 * k01 + w11 * k11;
    let gk_x = ((k10 - k00) * (1.0 - ty) + (k11 - k01) * ty) * inv_cw;
    let gk_y = ((k01 - k00) * (1.0 - tx) + (k11 - k10) * tx) * inv_ch;

    let o_val = w00 * o00 + w10 * o10 + w01 * o01 + w11 * o11;
    let go_x = ((o10 - o00) * (1.0 - ty) + (o11 - o01) * ty) * inv_cw;
    let go_y = ((o01 - o00) * (1.0 - tx) + (o11 - o10) * tx) * inv_ch;

    let ep_val = w00 * ep00 + w10 * ep10 + w01 * ep01 + w11 * ep11;
    let gep_x = ((ep10 - ep00) * (1.0 - ty) + (ep11 - ep01) * ty) * inv_cw;
    let gep_y = ((ep01 - ep00) * (1.0 - tx) + (ep11 - ep10) * tx) * inv_ch;

    (
        e_val, ge_x, ge_y, k_val, gk_x, gk_y, o_val, go_x, go_y, ep_val, gep_x, gep_y,
    )
}

fn sample_scalar_plane(
    plane: &[f32],
    lw: usize,
    lh: usize,
    world_w: f64,
    world_h: f64,
    clamp_y: bool,
    pos: [f64; 2],
) -> (f64, f64, f64) {
    let cw = world_w / (lw as f64);
    let ch = world_h / (lh as f64);
    let inv_cw = 1.0 / cw;
    let inv_ch = 1.0 / ch;

    let wx = pos[0].rem_euclid(world_w);
    let wy = if clamp_y {
        pos[1].clamp(0.0, world_h - 1e-6)
    } else {
        pos[1].rem_euclid(world_h)
    };
    let ux = wx * inv_cw - 0.5;
    let uy = wy * inv_ch - 0.5;
    let ix0_i = ux.floor() as isize;
    let iy0_i = uy.floor() as isize;
    let tx = (ux - ix0_i as f64).clamp(0.0, 1.0);
    let ty = (uy - iy0_i as f64).clamp(0.0, 1.0);
    let ix0 = ix0_i.rem_euclid(lw as isize) as usize;
    let ix1 = (ix0 + 1) % lw;
    let (iy0, iy1) = if clamp_y {
        let y0 = iy0_i.clamp(0, (lh - 1) as isize) as usize;
        let y1 = (iy0_i + 1).clamp(0, (lh - 1) as isize) as usize;
        (y0, y1)
    } else {
        let y0 = iy0_i.rem_euclid(lh as isize) as usize;
        (y0, (y0 + 1) % lh)
    };

    let v00 = f64::from(plane[iy0 * lw + ix0]);
    let v10 = f64::from(plane[iy0 * lw + ix1]);
    let v01 = f64::from(plane[iy1 * lw + ix0]);
    let v11 = f64::from(plane[iy1 * lw + ix1]);
    let val = (1.0 - tx) * (1.0 - ty) * v00
        + tx * (1.0 - ty) * v10
        + (1.0 - tx) * ty * v01
        + tx * ty * v11;
    let gx = ((v10 - v00) * (1.0 - ty) + (v11 - v01) * ty) * inv_cw;
    let gy = ((v01 - v00) * (1.0 - tx) + (v11 - v10) * tx) * inv_ch;
    (val, gx, gy)
}

fn smooth_mip_level(planes: &mut [f32], w: usize, h: usize, clamp_y: bool) {
    let n = w * h;
    if n <= 1 {
        return;
    }
    let mut tmp = vec![0.0_f32; n];
    for p in 0..V5_ACTIVE_PLANES {
        let slice = &mut planes[p * n..(p + 1) * n];
        // Horizontal [1, 2, 1] / 4 (periodic in X)
        for y in 0..h {
            let row = y * w;
            for x in 0..w {
                let xl = if x == 0 { w - 1 } else { x - 1 };
                let xr = if x + 1 == w { 0 } else { x + 1 };
                tmp[row + x] =
                    0.25 * slice[row + xl] + 0.5 * slice[row + x] + 0.25 * slice[row + xr];
            }
        }
        // Vertical [1, 2, 1] / 4 (clamped in benthic mode, periodic otherwise)
        for y in 0..h {
            let yu = if y == 0 {
                if clamp_y { 0 } else { h - 1 }
            } else {
                y - 1
            };
            let yd = if y + 1 == h {
                if clamp_y { h - 1 } else { 0 }
            } else {
                y + 1
            };
            let row = y * w;
            let row_u = yu * w;
            let row_d = yd * w;
            for x in 0..w {
                slice[row + x] = 0.25 * tmp[row_u + x] + 0.5 * tmp[row + x] + 0.25 * tmp[row_d + x];
            }
        }
    }
}
