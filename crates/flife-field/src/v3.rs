//! Compact 21-plane planar field state for `field-ecology-v3` (`V3-02`, `V3-03`, `V3-04`).
//!
//! Layout (`21 * G_x * G_y` F32 values, row-major per plane):
//! - Plane `0`: conserved ecological energy `e >= 0`
//! - Planes `1..9`: 8 conserved chemical moments `m_0..m_7` (`||m||_2 <= e`, `INV-02`)
//! - Planes `9..17`: 8 dissipative 4-octave morphogen channels `s_0..s_7 >= 0` (zero
//!   harvestable energy, funded strictly by organism `Flow::Signaling`)
//! - Plane `17`: `O(N)` CIC continuum steric density `rho >= 0`
//! - Plane `18`: 2D viscous fluid velocity `u_x`
//! - Plane `19`: 2D viscous fluid velocity `u_y`
//! - Plane `20`: static impermeable barrier mask `B in {0.0, 1.0}`
//!
//! Derived non-authoritative buffers (recomputed cleanly per tick or once at init):
//! - `pressure`: `P(rho) = min(P_max, kappa_P * max(0, rho - rho_0)^2)`
//! - `vorticity`: `omega = d_x u_y - d_y u_x`
//! - `wall_proximity`: smooth barrier proximity field in `[0, 1]`
//! - `energy_far`: 2-level (`4x`) smoothed conserved energy density for far-octave sensing

use flife_core::ledger::CompensatedSum;
use flife_core::model::{V3_FIELD_PLANES, V3_MOMENT_CHANNELS, V3_MORPHOGEN_CHANNELS};
use flife_core::numerics::exp_neg;
use flife_core::{CoreError, TimeStep, ValidatedConfig};

use crate::footprint::BufferLimits;
use crate::grid::FieldGrid;
use crate::invariants::{ConeTolerance, FieldSummary};
use crate::state::CarrierEnergy;

/// Plane index of conserved ecological energy `e`.
pub const V3_ENERGY_PLANE: usize = 0;

/// First plane index of the 8 conserved chemical moments `m_0..m_7`.
pub const V3_FIRST_MOMENT_PLANE: usize = 1;

/// Number of conserved chemical moment channels (`8`).
pub const V3_MOMENT_COUNT: usize = V3_MOMENT_CHANNELS as usize;

/// First plane index of the 8 dissipative 4-octave morphogens `s_0..s_7`.
pub const V3_FIRST_MORPHOGEN_PLANE: usize = 9;

/// Number of dissipative morphogen channels (`8`).
pub const V3_MORPHOGEN_COUNT: usize = V3_MORPHOGEN_CHANNELS as usize;

/// Plane index of `O(N)` CIC organism density `rho`.
pub const V3_DENSITY_PLANE: usize = 17;

/// Plane index of 2D viscous fluid velocity `u_x`.
pub const V3_FLUID_UX_PLANE: usize = 18;

/// Plane index of 2D viscous fluid velocity `u_y`.
pub const V3_FLUID_UY_PLANE: usize = 19;

/// Plane index of static impermeable barrier mask `B` (`0.0` = fluid, `1.0` = solid).
pub const V3_BARRIER_PLANE: usize = 20;

/// Total authoritative F32 planes in [`V3FieldState`] (`21`).
pub const V3_PLANES: usize = V3_FIELD_PLANES as usize;

/// Safety margin on explicit 5-point diffusion Courant number (`<= 0.90 < 1.0`,
/// keeping self-weight `>= 0.10` strictly nonnegative for Theorem D.1).
const MAX_DIFFUSION_COURANT: f64 = 0.90;

/// Report from stepping conserved `(e, m_0..m_7)` and morphogen `(s_0..s_7)` transport.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct V3TransportReport {
    /// Substeps used for conserved `(e, m_0..m_7)` diffusion.
    pub conserved_substeps: u32,
    /// Substeps used per morphogen channel `s_0..s_7`.
    pub morphogen_substeps: [u32; V3_MORPHOGEN_COUNT],
    /// Exact F64 conserved energy dissipated by exponential field decay (`Flow::Decay`).
    pub conserved_decay_loss: f64,
    /// Exact F64 conserved energy before decay.
    pub conserved_energy_before_decay: f64,
    /// Exact F64 conserved energy after decay.
    pub conserved_energy_after_decay: f64,
}

/// Owned 21-plane `field-ecology-v3` field state plus derived sensing/mechanics caches.
#[derive(Debug, Clone, PartialEq)]
pub struct V3FieldState {
    grid: FieldGrid,
    cells: usize,
    data: Vec<f32>,
    pressure: Vec<f32>,
    vorticity: Vec<f32>,
    wall_proximity: Vec<f32>,
    energy_far: Vec<f32>,
    scratch_plane: Vec<f32>,
}

impl V3FieldState {
    /// Allocate an all-zero 21-plane `field-ecology-v3` state on `grid`,
    /// admitted against `limits`.
    ///
    /// # Errors
    /// [`CoreError::Overflow`] or [`CoreError::BudgetExhausted`] if allocation
    /// exceeds `limits`, or [`CoreError::AllocationFailed`] on OOM.
    pub fn zeroed(grid: FieldGrid, limits: &BufferLimits) -> Result<Self, CoreError> {
        let cells = usize::try_from(grid.cell_count()).map_err(|_| CoreError::Overflow {
            quantity: "v3 field cells",
        })?;
        let total_elems = cells.checked_mul(V3_PLANES).ok_or(CoreError::Overflow {
            quantity: "v3 field elements",
        })?;
        // 21 authoritative planes + 5 derived/scratch f32 planes = 26 planes total.
        let total_bytes = u64::try_from(cells)
            .ok()
            .and_then(|c| c.checked_mul((V3_PLANES as u64 + 5) * 4))
            .ok_or(CoreError::Overflow {
                quantity: "v3 field buffer bytes",
            })?;
        limits.admit("v3 field buffer bytes", total_bytes)?;

        let alloc_zeros = |len: usize| -> Result<Vec<f32>, CoreError> {
            let mut v = Vec::new();
            v.try_reserve_exact(len)
                .map_err(|_| CoreError::AllocationFailed {
                    buffer: "v3 field buffer",
                    bytes: (len as u64).saturating_mul(4),
                })?;
            v.resize(len, 0.0);
            Ok(v)
        };

        Ok(Self {
            grid,
            cells,
            data: alloc_zeros(total_elems)?,
            pressure: alloc_zeros(cells)?,
            vorticity: alloc_zeros(cells)?,
            wall_proximity: alloc_zeros(cells)?,
            energy_far: alloc_zeros(cells)?,
            scratch_plane: alloc_zeros(cells)?,
        })
    }

    /// Construct a [`FieldGrid`] directly from a validated `field-ecology-v3*`
    /// configuration (which uses `8` conserved moment channels).
    ///
    /// # Errors
    /// [`CoreError::MissingCapability`] or [`CoreError::NumericalInvalid`].
    pub fn grid_from_v3_config(config: &ValidatedConfig) -> Result<FieldGrid, CoreError> {
        let world = &config.config().world;
        if world.boundary != crate::grid::PERIODIC {
            return Err(CoreError::MissingCapability {
                capability: format!("field boundary `{}`", world.boundary),
            });
        }
        if world.field_dtype != crate::grid::F32 {
            return Err(CoreError::MissingCapability {
                capability: format!("field dtype `{}`", world.field_dtype),
            });
        }
        if world.moment_channels != V3_MOMENT_CHANNELS {
            return Err(CoreError::MissingCapability {
                capability: format!(
                    "v3 requires {V3_MOMENT_CHANNELS} conserved moment channels, got {}",
                    world.moment_channels
                ),
            });
        }
        FieldGrid::new(
            world.grid_width,
            world.grid_height,
            world.width,
            world.height,
        )
    }

    /// The underlying regular grid.
    #[must_use]
    pub const fn grid(&self) -> FieldGrid {
        self.grid
    }

    /// Number of grid cells (`G_x * G_y`).
    #[must_use]
    pub const fn cell_count(&self) -> usize {
        self.cells
    }

    /// Full planar slice (`21 * cells`).
    #[must_use]
    pub fn as_slice(&self) -> &[f32] {
        &self.data
    }

    /// Mutable full planar slice (`21 * cells`).
    #[must_use]
    pub fn as_mut_slice(&mut self) -> &mut [f32] {
        &mut self.data
    }

    /// Read-only view of plane `plane` (`0..21`).
    #[must_use]
    #[inline]
    pub fn plane(&self, plane: usize) -> &[f32] {
        let start = plane * self.cells;
        &self.data[start..start + self.cells]
    }

    /// Mutable view of plane `plane` (`0..21`).
    #[must_use]
    #[inline]
    pub fn plane_mut(&mut self, plane: usize) -> &mut [f32] {
        let start = plane * self.cells;
        &mut self.data[start..start + self.cells]
    }

    /// Conserved ecological energy plane `e`.
    #[must_use]
    #[inline]
    pub fn energy(&self) -> &[f32] {
        self.plane(V3_ENERGY_PLANE)
    }

    /// Mutable conserved ecological energy plane `e`.
    #[must_use]
    #[inline]
    pub fn energy_mut(&mut self) -> &mut [f32] {
        self.plane_mut(V3_ENERGY_PLANE)
    }

    /// Conserved chemical moment channel `k` (`0..8`).
    #[must_use]
    #[inline]
    pub fn moment(&self, k: usize) -> &[f32] {
        self.plane(V3_FIRST_MOMENT_PLANE + k)
    }

    /// Mutable conserved chemical moment channel `k` (`0..8`).
    #[must_use]
    #[inline]
    pub fn moment_mut(&mut self, k: usize) -> &mut [f32] {
        self.plane_mut(V3_FIRST_MOMENT_PLANE + k)
    }

    /// Dissipative morphogen channel `k` (`0..8`).
    #[must_use]
    #[inline]
    pub fn morphogen(&self, k: usize) -> &[f32] {
        self.plane(V3_FIRST_MORPHOGEN_PLANE + k)
    }

    /// Mutable dissipative morphogen channel `k` (`0..8`).
    #[must_use]
    #[inline]
    pub fn morphogen_mut(&mut self, k: usize) -> &mut [f32] {
        self.plane_mut(V3_FIRST_MORPHOGEN_PLANE + k)
    }

    /// `O(N)` CIC steric density plane `rho`.
    #[must_use]
    #[inline]
    pub fn density(&self) -> &[f32] {
        self.plane(V3_DENSITY_PLANE)
    }

    /// Mutable `O(N)` CIC steric density plane `rho`.
    #[must_use]
    #[inline]
    pub fn density_mut(&mut self) -> &mut [f32] {
        self.plane_mut(V3_DENSITY_PLANE)
    }

    /// 2D fluid x-velocity plane `u_x`.
    #[must_use]
    #[inline]
    pub fn fluid_ux(&self) -> &[f32] {
        self.plane(V3_FLUID_UX_PLANE)
    }

    /// Mutable 2D fluid x-velocity plane `u_x`.
    #[must_use]
    #[inline]
    pub fn fluid_ux_mut(&mut self) -> &mut [f32] {
        self.plane_mut(V3_FLUID_UX_PLANE)
    }

    /// 2D fluid y-velocity plane `u_y`.
    #[must_use]
    #[inline]
    pub fn fluid_uy(&self) -> &[f32] {
        self.plane(V3_FLUID_UY_PLANE)
    }

    /// Mutable 2D fluid y-velocity plane `u_y`.
    #[must_use]
    #[inline]
    pub fn fluid_uy_mut(&mut self) -> &mut [f32] {
        self.plane_mut(V3_FLUID_UY_PLANE)
    }

    /// Static impermeable barrier mask plane `B` (`0.0` = fluid, `1.0` = solid).
    #[must_use]
    #[inline]
    pub fn barrier(&self) -> &[f32] {
        self.plane(V3_BARRIER_PLANE)
    }

    /// Mutable static impermeable barrier mask plane `B`.
    #[must_use]
    #[inline]
    pub fn barrier_mut(&mut self) -> &mut [f32] {
        self.plane_mut(V3_BARRIER_PLANE)
    }

    /// Whether cell index `idx` is a solid impermeable barrier (`B > 0.5`).
    #[must_use]
    #[inline]
    pub fn is_solid(&self, idx: usize) -> bool {
        self.plane(V3_BARRIER_PLANE)[idx] > 0.5
    }

    /// Derived steric pressure field `P(rho)`.
    #[must_use]
    #[inline]
    pub fn pressure(&self) -> &[f32] {
        &self.pressure
    }

    /// Mutable derived steric pressure field `P(rho)`.
    #[must_use]
    #[inline]
    pub fn pressure_mut(&mut self) -> &mut [f32] {
        &mut self.pressure
    }

    /// Derived fluid vorticity `omega = d_x u_y - d_y u_x`.
    #[must_use]
    #[inline]
    pub fn vorticity(&self) -> &[f32] {
        &self.vorticity
    }

    /// Mutable derived fluid vorticity.
    #[must_use]
    #[inline]
    pub fn vorticity_mut(&mut self) -> &mut [f32] {
        &mut self.vorticity
    }

    /// Derived smooth barrier proximity field in `[0, 1]`.
    #[must_use]
    #[inline]
    pub fn wall_proximity(&self) -> &[f32] {
        &self.wall_proximity
    }

    /// Mutable derived smooth barrier proximity field.
    #[must_use]
    #[inline]
    pub fn wall_proximity_mut(&mut self) -> &mut [f32] {
        &mut self.wall_proximity
    }

    /// Derived far-octave (`4x` smoothed) conserved energy field for near/far sensing.
    #[must_use]
    #[inline]
    pub fn energy_far(&self) -> &[f32] {
        &self.energy_far
    }

    /// Copy the static barrier mask and smooth wall-proximity cache from `other`.
    pub fn copy_static_environment_from(&mut self, other: &Self) {
        let start = V3_BARRIER_PLANE * self.cells;
        self.data[start..start + self.cells]
            .copy_from_slice(&other.data[start..start + self.cells]);
        self.wall_proximity.copy_from_slice(&other.wall_proximity);
    }

    /// Seed initial uniform energy per non-barrier cell with zero moment.
    /// Returns exact F64 total injected energy (`Flow::InitialEndowment`).
    ///
    /// # Errors
    /// [`CoreError::NumericalInvalid`] if `energy_per_cell` is negative or nonfinite.
    pub fn seed_uniform_energy(&mut self, energy_per_cell: f64) -> Result<f64, CoreError> {
        let stored = energy_per_cell as f32;
        if !energy_per_cell.is_finite() || energy_per_cell < 0.0 || !stored.is_finite() {
            return Err(CoreError::NumericalInvalid {
                quantity: "field_initialization.energy_per_cell",
                detail: format!("{energy_per_cell:?} is not finite and nonnegative"),
            });
        }
        let cells = self.cells;
        let barrier_start = V3_BARRIER_PLANE * cells;
        let mut fluid_cells = 0_u64;
        for idx in 0..cells {
            if self.data[barrier_start + idx] <= 0.5 {
                self.data[idx] = stored;
                fluid_cells += 1;
            } else {
                self.data[idx] = 0.0;
            }
        }
        // Zero moments and morphogens cleanly
        self.data[cells..V3_DENSITY_PLANE * cells].fill(0.0);
        Ok(f64::from(stored) * (fluid_cells as f64))
    }

    /// Exact F64 compensated sum of conserved energy `e` across all cells.
    #[must_use]
    pub fn conserved_energy_total(&self) -> f64 {
        let mut sum = CompensatedSum::ZERO;
        for &e in self.energy() {
            sum.add(f64::from(e));
        }
        sum.value()
    }

    /// Verify `INV-01` (finite nonnegative energy & morphogens) and `INV-02`
    /// (`||m||_2 <= e` within `tolerance`), plus solid-cell emptiness.
    ///
    /// # Errors
    /// [`CoreError::NumericalInvalid`] on any violated cell.
    pub fn check_invariants(&self, tolerance: ConeTolerance) -> Result<FieldSummary, CoreError> {
        let gx = self.grid.cells_x() as usize;
        let cells = self.cells;
        let energy = self.plane(V3_ENERGY_PLANE);
        let barrier = self.plane(V3_BARRIER_PLANE);
        let mut energy_total = CompensatedSum::ZERO;
        let mut max_cone_residual = 0.0_f64;
        let mut max_cone_residual_cell = None;
        let mut empty_cells = 0_u64;

        for idx in 0..cells {
            let e = energy[idx];
            if !e.is_finite() || e < 0.0 {
                return Err(CoreError::NumericalInvalid {
                    quantity: "v3 field energy (INV-01)",
                    detail: format!("cell {idx} has invalid energy {e:?}"),
                });
            }
            let solid = barrier[idx] > 0.5;
            if solid && e != 0.0 {
                return Err(CoreError::NumericalInvalid {
                    quantity: "v3 barrier energy",
                    detail: format!("solid barrier cell {idx} holds nonzero energy {e:?}"),
                });
            }
            let e64 = f64::from(e);
            energy_total.add(e64);
            if e == 0.0 {
                empty_cells += 1;
            }
            let mut norm_sq = 0.0_f64;
            for k in 0..V3_MOMENT_COUNT {
                let mk = self.data[(V3_FIRST_MOMENT_PLANE + k) * cells + idx];
                if !mk.is_finite() {
                    return Err(CoreError::NumericalInvalid {
                        quantity: "v3 field moment (INV-02)",
                        detail: format!("cell {idx} moment {k} is nonfinite {mk:?}"),
                    });
                }
                if solid && mk != 0.0 {
                    return Err(CoreError::NumericalInvalid {
                        quantity: "v3 barrier moment",
                        detail: format!("solid barrier cell {idx} moment {k} is nonzero {mk:?}"),
                    });
                }
                let mk64 = f64::from(mk);
                norm_sq += mk64 * mk64;
            }
            let norm = norm_sq.sqrt();
            let residual = (norm - e64).max(0.0);
            if !tolerance.allows(residual, e64) {
                return Err(CoreError::NumericalInvalid {
                    quantity: "v3 field cone invariant (INV-02)",
                    detail: format!(
                        "cell {idx} ||m||_2={norm:.6e} exceeds e={e64:.6e} (residual {residual:.6e})"
                    ),
                });
            }
            if residual > max_cone_residual {
                max_cone_residual = residual;
                max_cone_residual_cell = Some(((idx % gx) as u32, (idx / gx) as u32));
            }
            // Check morphogens finite and nonnegative, and fluid finite
            for k in 0..V3_MORPHOGEN_COUNT {
                let sk = self.data[(V3_FIRST_MORPHOGEN_PLANE + k) * cells + idx];
                if !sk.is_finite() || sk < 0.0 {
                    return Err(CoreError::NumericalInvalid {
                        quantity: "v3 morphogen",
                        detail: format!("cell {idx} morphogen {k} invalid {sk:?}"),
                    });
                }
            }
            let ux = self.data[V3_FLUID_UX_PLANE * cells + idx];
            let uy = self.data[V3_FLUID_UY_PLANE * cells + idx];
            if !ux.is_finite() || !uy.is_finite() {
                return Err(CoreError::NumericalInvalid {
                    quantity: "v3 fluid velocity",
                    detail: format!("cell {idx} fluid velocity ({ux:?}, {uy:?}) nonfinite"),
                });
            }
        }

        Ok(FieldSummary {
            energy_total: energy_total.value(),
            carrier_energy: CarrierEnergy {
                nutrient: energy_total.value(),
                trail: None,
            },
            max_cone_residual,
            max_cone_residual_cell,
            empty_cells,
        })
    }

    /// Contract any cell moment vector that drifted by tiny F32 rounding above `e`
    /// back onto the closed cone `||m||_2 <= e` without ever modifying `e`.
    pub fn contract_cone_strict(&mut self) {
        let cells = self.cells;
        for idx in 0..cells {
            let e = f64::from(self.data[idx]);
            if e <= 0.0 {
                for k in 0..V3_MOMENT_COUNT {
                    self.data[(V3_FIRST_MOMENT_PLANE + k) * cells + idx] = 0.0;
                }
                continue;
            }
            let mut norm_sq = 0.0_f64;
            for k in 0..V3_MOMENT_COUNT {
                let m = f64::from(self.data[(V3_FIRST_MOMENT_PLANE + k) * cells + idx]);
                norm_sq += m * m;
            }
            let norm = norm_sq.sqrt();
            if norm > e {
                let scale = (e / norm) * (1.0 - 4.0 * f64::from(f32::EPSILON));
                for k in 0..V3_MOMENT_COUNT {
                    let slot = (V3_FIRST_MOMENT_PLANE + k) * cells + idx;
                    self.data[slot] = (f64::from(self.data[slot]) * scale) as f32;
                }
            }
        }
    }

    /// Recompute the `energy_far` cache by applying 4 barrier-masked positive
    /// 5-point box smoothing passes to conserved energy `e`, yielding a smooth
    /// mesoscale (`~4` cell) energy field for near+far multi-octave sensing.
    pub fn rebuild_energy_far(&mut self) {
        let gx = self.grid.cells_x() as usize;
        let gy = self.grid.cells_y() as usize;
        let cells = self.cells;
        let barrier_start = V3_BARRIER_PLANE * cells;
        self.energy_far.copy_from_slice(&self.data[..cells]);

        for _ in 0..4 {
            for y in 0..gy {
                let yn = if y + 1 < gy { y + 1 } else { 0 };
                let ys = if y > 0 { y - 1 } else { gy - 1 };
                let row = y * gx;
                let row_n = yn * gx;
                let row_s = ys * gx;
                for x in 0..gx {
                    let idx = row + x;
                    if self.data[barrier_start + idx] > 0.5 {
                        self.scratch_plane[idx] = 0.0;
                        continue;
                    }
                    let xe = if x + 1 < gx { x + 1 } else { 0 };
                    let xw = if x > 0 { x - 1 } else { gx - 1 };
                    let mut sum = self.energy_far[idx] * 2.0;
                    let mut weight = 2.0_f32;
                    for n_idx in [row + xw, row + xe, row_s + x, row_n + x] {
                        if self.data[barrier_start + n_idx] <= 0.5 {
                            sum += self.energy_far[n_idx];
                            weight += 1.0;
                        }
                    }
                    self.scratch_plane[idx] = sum / weight;
                }
            }
            self.energy_far.copy_from_slice(&self.scratch_plane);
        }
    }

    /// Bilinearly sample an arbitrary cell-centered planar slice `plane` at world
    /// position `(x, y)` together with physical central-difference derivatives
    /// `(d/dx, d/dy)` in world units.
    #[must_use]
    pub fn sample_slice_with_grad(&self, plane: &[f32], pos: [f64; 2]) -> (f64, f64, f64) {
        let gx = self.grid.cells_x() as usize;
        let gy = self.grid.cells_y() as usize;
        let hx = self.grid.cell_width();
        let hy = self.grid.cell_height();
        let fx = pos[0] / hx - 0.5;
        let fy = pos[1] / hy - 0.5;
        let ix0 = (fx.floor() as i64).rem_euclid(gx as i64) as usize;
        let iy0 = (fy.floor() as i64).rem_euclid(gy as i64) as usize;
        let ix1 = if ix0 + 1 < gx { ix0 + 1 } else { 0 };
        let iy1 = if iy0 + 1 < gy { iy0 + 1 } else { 0 };
        let tx = fx - fx.floor();
        let ty = fy - fy.floor();

        let v00 = f64::from(plane[iy0 * gx + ix0]);
        let v10 = f64::from(plane[iy0 * gx + ix1]);
        let v01 = f64::from(plane[iy1 * gx + ix0]);
        let v11 = f64::from(plane[iy1 * gx + ix1]);

        let val = (1.0 - ty) * ((1.0 - tx) * v00 + tx * v10) + ty * ((1.0 - tx) * v01 + tx * v11);

        // Bilinear derivative of the cell-centered interpolant matches the
        // smooth central gradient and stays strictly continuous inside each dual cell.
        let gx_val = ((1.0 - ty) * (v10 - v00) + ty * (v11 - v01)) / hx;
        let gy_val = ((1.0 - tx) * (v01 - v00) + tx * (v11 - v10)) / hy;
        (val, gx_val, gy_val)
    }

    /// Bilinearly sample plane index `plane_idx` (`0..21`) with physical gradient.
    #[must_use]
    #[inline]
    pub fn sample_plane_with_grad(&self, plane_idx: usize, pos: [f64; 2]) -> (f64, f64, f64) {
        self.sample_slice_with_grad(self.plane(plane_idx), pos)
    }

    /// Deposit conserved energy `amount >= 0` with unit chemical direction `dir`
    /// (`||dir||_2 <= 1`) into fluid cells using bilinear CIC weights (renormalized
    /// over non-barrier corners so zero energy enters solid walls!).
    /// Returns exact F64 energy credited to the field (`<= amount`).
    pub fn deposit_conserved_cic(
        &mut self,
        pos: [f64; 2],
        amount: f64,
        dir: &[f64; V3_MOMENT_COUNT],
    ) -> f64 {
        if amount <= 0.0 || !amount.is_finite() {
            return 0.0;
        }
        let (indices, weights) = self.fluid_cic_weights(pos);
        let cells = self.cells;
        let mut credited = 0.0_f64;
        for i in 0..4 {
            let w = weights[i];
            if w <= 0.0 {
                continue;
            }
            let idx = indices[i];
            let add_e = (amount * w) as f32;
            if add_e <= 0.0 {
                continue;
            }
            let before = self.data[idx];
            let after = before + add_e;
            let actual = f64::from(after) - f64::from(before);
            self.data[idx] = after;
            credited += actual;
            // Deposit moment proportional to actual F32 energy credited so cone never overflows
            for (k, &dk) in dir.iter().enumerate() {
                let slot = (V3_FIRST_MOMENT_PLANE + k) * cells + idx;
                self.data[slot] += (actual * dk) as f32;
            }
        }
        credited
    }

    /// Deposit nonnegative morphogen mass `mass >= 0` into morphogen channel `channel` (`0..8`)
    /// via barrier-masked CIC weights. Never alters conserved energy `e`.
    pub fn deposit_morphogen_cic(&mut self, channel: usize, pos: [f64; 2], mass: f64) {
        if channel >= V3_MORPHOGEN_COUNT || mass <= 0.0 || !mass.is_finite() {
            return;
        }
        let (indices, weights) = self.fluid_cic_weights(pos);
        let base = (V3_FIRST_MORPHOGEN_PLANE + channel) * self.cells;
        for i in 0..4 {
            let w = weights[i];
            if w > 0.0 {
                self.data[base + indices[i]] += (mass * w) as f32;
            }
        }
    }

    /// Compute the 4 CIC corner indices and normalized fluid-only weights for `pos`.
    /// If a corner lies inside a solid barrier, its weight is redistributed across
    /// the remaining fluid corners (guaranteeing zero leakage into walls!).
    #[must_use]
    pub fn fluid_cic_weights(&self, pos: [f64; 2]) -> ([usize; 4], [f64; 4]) {
        let gx = self.grid.cells_x() as usize;
        let gy = self.grid.cells_y() as usize;
        let fx = pos[0] / self.grid.cell_width() - 0.5;
        let fy = pos[1] / self.grid.cell_height() - 0.5;
        let ix0 = (fx.floor() as i64).rem_euclid(gx as i64) as usize;
        let iy0 = (fy.floor() as i64).rem_euclid(gy as i64) as usize;
        let ix1 = if ix0 + 1 < gx { ix0 + 1 } else { 0 };
        let iy1 = if iy0 + 1 < gy { iy0 + 1 } else { 0 };
        let tx = fx - fx.floor();
        let ty = fy - fy.floor();

        let indices = [
            iy0 * gx + ix0,
            iy0 * gx + ix1,
            iy1 * gx + ix0,
            iy1 * gx + ix1,
        ];
        let raw = [
            (1.0 - tx) * (1.0 - ty),
            tx * (1.0 - ty),
            (1.0 - tx) * ty,
            tx * ty,
        ];
        let barrier_start = V3_BARRIER_PLANE * self.cells;
        let mut weights = [0.0_f64; 4];
        let mut sum = 0.0_f64;
        for i in 0..4 {
            if self.data[barrier_start + indices[i]] <= 0.5 {
                weights[i] = raw[i];
                sum += raw[i];
            }
        }
        if sum > 0.0 {
            let inv = 1.0 / sum;
            for w in &mut weights {
                *w *= inv;
            }
        }
        (indices, weights)
    }
}

/// Cancel-safe ping-pong pair of [`V3FieldState`] (`C.8`).
#[derive(Debug, Clone)]
pub struct V3FieldPair {
    current: V3FieldState,
    next: V3FieldState,
}

impl V3FieldPair {
    /// Allocate both current and spare `V3FieldState` buffers against `limits`.
    ///
    /// # Errors
    /// As [`V3FieldState::zeroed`].
    pub fn zeroed(grid: FieldGrid, limits: &BufferLimits) -> Result<Self, CoreError> {
        let current = V3FieldState::zeroed(grid, limits)?;
        let next = V3FieldState::zeroed(grid, limits)?;
        Ok(Self { current, next })
    }

    /// Immutable reference to the committed current field.
    #[must_use]
    pub const fn current(&self) -> &V3FieldState {
        &self.current
    }

    /// Mutable reference to the committed current field (for initialization only).
    #[must_use]
    pub fn current_mut(&mut self) -> &mut V3FieldState {
        &mut self.current
    }

    /// Split borrow of immutable `current` and mutable `next` spare buffer.
    #[must_use]
    pub fn split_mut(&mut self) -> (&V3FieldState, &mut V3FieldState) {
        (&self.current, &mut self.next)
    }

    /// Commit `next` as the new authoritative `current` in `O(1)`.
    pub fn publish(&mut self) {
        std::mem::swap(&mut self.current, &mut self.next);
    }
}

/// Minimum explicit diffusion substeps guaranteeing nonnegative self-weight
/// `w_self >= 1 - MAX_DIFFUSION_COURANT` on `grid`.
#[must_use]
pub fn diffusion_substeps(grid: FieldGrid, diffusion: f64, dt: f64) -> u32 {
    if diffusion <= 0.0 || dt <= 0.0 {
        return 1;
    }
    let hx = grid.cell_width();
    let hy = grid.cell_height();
    let courant = 2.0 * diffusion * dt * (1.0 / (hx * hx) + 1.0 / (hy * hy));
    if courant <= MAX_DIFFUSION_COURANT {
        1
    } else {
        (courant / MAX_DIFFUSION_COURANT).ceil().max(1.0) as u32
    }
}

/// Passive tight-junction permeability resistance floor (`phi_min = 0.04`).
const TIGHT_JUNCTION_PHI_MIN: f32 = 0.04;

/// Zero-flux Neumann barrier-masked 5-point diffusion of a single scalar plane
/// from `src` into `dst` (using `scratch` for multi-substep ping-pong), followed
/// by exact `exp(-decay_per_second * dt)` decay.
///
/// Guarantees:
/// - Solid cells (`barrier[idx] > 0.5`) remain identically `0.0`.
/// - Zero flux crosses any solid-fluid cell face (exact conservation under zero decay).
/// - All weights are nonnegative and sum to `1.0` per fluid cell (Theorem D.1).
#[expect(
    clippy::too_many_arguments,
    reason = "single-plane Neumann diffusion operator keeps src/dst/scratch/physics explicit"
)]
pub fn diffuse_and_decay_plane_neumann(
    grid: FieldGrid,
    src: &[f32],
    barrier: &[f32],
    dst: &mut [f32],
    scratch: &mut [f32],
    diffusion: f64,
    decay_per_second: f64,
    dt: f64,
    clamp_nonneg: bool,
) -> Result<(u32, f64, f64), CoreError> {
    diffuse_and_decay_plane_neumann_tj(
        grid,
        src,
        barrier,
        None,
        0.0,
        dst,
        scratch,
        diffusion,
        decay_per_second,
        dt,
        clamp_nonneg,
    )
}

/// Zero-flux Neumann barrier-masked 5-point diffusion with optional passive
/// symmetric flux-form tight-junction permeability `phi_c = 0.04 + 0.96 / (1 + kappa * rho_c)`.
///
/// Because `face_cond(a, b) = 2*a*b/(a+b) == face_cond(b, a)` in `(0, 1]`, the
/// stencil matrix remains strictly symmetric and doubly stochastic across all
/// conserved planes, preserving `INV-01`, `INV-02` (Theorem D.1), and exact
/// `INV-03` global conservation with zero additional CFL substeps!
#[expect(
    clippy::too_many_arguments,
    reason = "single-plane tight-junction diffusion operator keeps all physical inputs explicit"
)]
pub fn diffuse_and_decay_plane_neumann_tj(
    grid: FieldGrid,
    src: &[f32],
    barrier: &[f32],
    density: Option<&[f32]>,
    tight_junction_kappa: f64,
    dst: &mut [f32],
    scratch: &mut [f32],
    diffusion: f64,
    decay_per_second: f64,
    dt: f64,
    clamp_nonneg: bool,
) -> Result<(u32, f64, f64), CoreError> {
    let gx = grid.cells_x() as usize;
    let gy = grid.cells_y() as usize;
    let cells = gx * gy;
    let substeps = diffusion_substeps(grid, diffusion, dt);
    let dt_sub = dt / f64::from(substeps);
    let ax = (diffusion * dt_sub / (grid.cell_width() * grid.cell_width())) as f32;
    let ay = (diffusion * dt_sub / (grid.cell_height() * grid.cell_height())) as f32;
    let tj_k = if tight_junction_kappa > 0.0 && density.is_some() {
        tight_junction_kappa as f32
    } else {
        0.0_f32
    };

    let decay_factor = if decay_per_second > 0.0 && dt > 0.0 {
        exp_neg(decay_per_second * dt).ok_or_else(|| CoreError::NumericalInvalid {
            quantity: "v3 plane decay",
            detail: format!("lambda*dt = {} out of range", decay_per_second * dt),
        })? as f32
    } else {
        1.0_f32
    };

    let cell_phi = |rho_slice: &[f32], idx: usize| -> f32 {
        let r = rho_slice[idx].max(0.0);
        TIGHT_JUNCTION_PHI_MIN + (1.0 - TIGHT_JUNCTION_PHI_MIN) / (1.0 + tj_k * r)
    };
    let harmonic_face = |pa: f32, pb: f32| -> f32 { (2.0 * pa * pb) / (pa + pb) };

    if diffusion <= 0.0 {
        dst.copy_from_slice(src);
    } else {
        // Ping-pong between `dst` and `scratch` across substeps.
        for step in 0..substeps {
            let (in_buf, out_buf): (&[f32], &mut [f32]) = if step == 0 {
                if substeps % 2 == 1 {
                    (src, dst)
                } else {
                    (src, scratch)
                }
            } else if (substeps - step) % 2 == 1 {
                (&*scratch, dst)
            } else {
                (&*dst, scratch)
            };

            for y in 0..gy {
                let yn = if y + 1 < gy { y + 1 } else { 0 };
                let ys = if y > 0 { y - 1 } else { gy - 1 };
                let row = y * gx;
                let row_n = yn * gx;
                let row_s = ys * gx;
                for x in 0..gx {
                    let idx = row + x;
                    if barrier[idx] > 0.5 {
                        out_buf[idx] = 0.0;
                        continue;
                    }
                    let xe = if x + 1 < gx { x + 1 } else { 0 };
                    let xw = if x > 0 { x - 1 } else { gx - 1 };
                    let iw = row + xw;
                    let ie = row + xe;
                    let is = row_s + x;
                    let in_ = row_n + x;

                    let (ww, we, ws, wn) = if let Some(rho_s) = density.filter(|_| tj_k > 0.0) {
                        let pc = cell_phi(rho_s, idx);
                        let ww = if barrier[iw] <= 0.5 {
                            ax * harmonic_face(pc, cell_phi(rho_s, iw))
                        } else {
                            0.0
                        };
                        let we = if barrier[ie] <= 0.5 {
                            ax * harmonic_face(pc, cell_phi(rho_s, ie))
                        } else {
                            0.0
                        };
                        let ws = if barrier[is] <= 0.5 {
                            ay * harmonic_face(pc, cell_phi(rho_s, is))
                        } else {
                            0.0
                        };
                        let wn = if barrier[in_] <= 0.5 {
                            ay * harmonic_face(pc, cell_phi(rho_s, in_))
                        } else {
                            0.0
                        };
                        (ww, we, ws, wn)
                    } else {
                        let ww = if barrier[iw] <= 0.5 { ax } else { 0.0 };
                        let we = if barrier[ie] <= 0.5 { ax } else { 0.0 };
                        let ws = if barrier[is] <= 0.5 { ay } else { 0.0 };
                        let wn = if barrier[in_] <= 0.5 { ay } else { 0.0 };
                        (ww, we, ws, wn)
                    };
                    let wself = 1.0_f32 - (ww + we + ws + wn);
                    let mut val = wself * in_buf[idx]
                        + ww * in_buf[iw]
                        + we * in_buf[ie]
                        + ws * in_buf[is]
                        + wn * in_buf[in_];
                    if clamp_nonneg && val < 0.0 {
                        val = 0.0;
                    }
                    out_buf[idx] = val;
                }
            }
        }
    }

    let mut before_sum = CompensatedSum::ZERO;
    let mut after_sum = CompensatedSum::ZERO;
    for idx in 0..cells {
        if barrier[idx] > 0.5 {
            dst[idx] = 0.0;
            continue;
        }
        let v_before = dst[idx];
        before_sum.add(f64::from(v_before));
        let mut v_after = v_before * decay_factor;
        if clamp_nonneg && v_after < 0.0 {
            v_after = 0.0;
        }
        dst[idx] = v_after;
        after_sum.add(f64::from(v_after));
    }
    Ok((substeps, before_sum.value(), after_sum.value()))
}

/// Advance conserved `(e, m_0..m_7)` and all 8 dissipative 4-octave morphogens
/// `(s_0..s_7)` via barrier-masked zero-flux Neumann diffusion and exponential
/// decay from `current` into `next`.
///
/// # Errors
/// [`CoreError::NumericalInvalid`] if any decay exponent overflows.
pub fn transport_v3_diffusion_and_decay(
    current: &V3FieldState,
    next: &mut V3FieldState,
    conserved_diffusion: f64,
    conserved_decay: f64,
    morphogen_enabled: bool,
    morphogen_params: &[(f64, f64); V3_MORPHOGEN_COUNT],
    step: TimeStep,
) -> Result<V3TransportReport, CoreError> {
    transport_v3_diffusion_and_decay_with_tj(
        current,
        next,
        conserved_diffusion,
        conserved_decay,
        0.0,
        morphogen_enabled,
        morphogen_params,
        step,
    )
}

/// Advance conserved `(e, m_0..m_7)` with optional passive tight-junction
/// flux permeability (`density` already populated in `next.density()` from
/// committed tick-`n` positions) and 8 free-diffusing dissipative 4-octave
/// morphogens `(s_0..s_7)`.
///
/// # Errors
/// [`CoreError::NumericalInvalid`] if any decay exponent overflows.
#[expect(
    clippy::too_many_arguments,
    reason = "transport entry point keeps conserved, tight-junction, and morphogen parameters explicit"
)]
pub fn transport_v3_diffusion_and_decay_with_tj(
    current: &V3FieldState,
    next: &mut V3FieldState,
    conserved_diffusion: f64,
    conserved_decay: f64,
    tight_junction_kappa: f64,
    morphogen_enabled: bool,
    morphogen_params: &[(f64, f64); V3_MORPHOGEN_COUNT],
    step: TimeStep,
) -> Result<V3TransportReport, CoreError> {
    let dt = step.seconds_per_tick();
    let grid = current.grid();
    let cells = current.cell_count();
    let barrier = current.barrier();
    let tj_density: Option<Vec<f32>> = if tight_junction_kappa > 0.0 {
        Some(next.density().to_vec())
    } else {
        None
    };

    // Copy static barrier mask & wall proximity into next
    next.copy_static_environment_from(current);

    let mut report = V3TransportReport::default();

    // 1. Conserved energy plane 0
    {
        let (substeps, before, after) = diffuse_and_decay_plane_neumann_tj(
            grid,
            current.plane(V3_ENERGY_PLANE),
            barrier,
            tj_density.as_deref(),
            tight_junction_kappa,
            &mut next.data[..cells],
            &mut next.scratch_plane,
            conserved_diffusion,
            conserved_decay,
            dt,
            true,
        )?;
        report.conserved_substeps = substeps;
        report.conserved_energy_before_decay = before;
        report.conserved_energy_after_decay = after;
        report.conserved_decay_loss = (before - after).max(0.0);
    }

    // 2. Conserved 8 chemical moment planes (IDENTICAL diffusion & decay -> Theorem D.1!)
    for k in 0..V3_MOMENT_COUNT {
        let p = V3_FIRST_MOMENT_PLANE + k;
        let start = p * cells;
        diffuse_and_decay_plane_neumann_tj(
            grid,
            current.plane(p),
            barrier,
            tj_density.as_deref(),
            tight_junction_kappa,
            &mut next.data[start..start + cells],
            &mut next.scratch_plane,
            conserved_diffusion,
            conserved_decay,
            dt,
            false,
        )?;
    }

    // 3. 8 Dissipative 4-octave morphogen planes (zero conserved energy interaction!)
    if morphogen_enabled {
        for (k, &(diff_k, decay_k)) in morphogen_params.iter().enumerate() {
            let p = V3_FIRST_MORPHOGEN_PLANE + k;
            let start = p * cells;
            let (sub_k, _, _) = diffuse_and_decay_plane_neumann(
                grid,
                current.plane(p),
                barrier,
                &mut next.data[start..start + cells],
                &mut next.scratch_plane,
                diff_k,
                decay_k,
                dt,
                true,
            )?;
            report.morphogen_substeps[k] = sub_k;
        }
    } else {
        let start = V3_FIRST_MORPHOGEN_PLANE * cells;
        let end = (V3_FIRST_MORPHOGEN_PLANE + V3_MORPHOGEN_COUNT) * cells;
        next.data[start..end].fill(0.0);
    }

    // Preserve fluid velocity into `next` (updated next by v3_fluid).
    let ux_start = V3_FLUID_UX_PLANE * cells;
    let uy_start = V3_FLUID_UY_PLANE * cells;
    next.data[ux_start..ux_start + cells].copy_from_slice(current.fluid_ux());
    next.data[uy_start..uy_start + cells].copy_from_slice(current.fluid_uy());

    Ok(report)
}

/// One organism's granted 8-channel uptake packet from a single cell (`INV-04`).
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct V3GrantPacket {
    /// Granted energy `u >= 0`.
    pub energy: f64,
    /// Granted 8D chemical moment `u * (m_c / e_c)`.
    pub moments: [f64; V3_MOMENT_COUNT],
}

/// Two-pass demand/grant uptake resolution over the immutable observation field
/// for `field-ecology-v3` (`INV-04`: cell grants NEVER exceed available cell energy!).
///
/// For each live organism `i` at `positions[i]` with scalar demand `requested[i] >= 0`:
/// - Pass 1 accumulates total demand per cell across barrier-masked CIC weights.
/// - Pass 2 grants `min(1, e_cell / total_demand)` proportionally per cell, debits
///   the exact granted amount from `next_field` (preserving `m/e` composition!),
///   and returns each organism's summed granted packet (`energy` + `moments[0..8]`).
pub fn resolve_and_debit_v3_uptake(
    observation: &V3FieldState,
    next_field: &mut V3FieldState,
    positions: &[[f64; 2]],
    requested: &[f64],
    cell_demands_scratch: &mut Vec<f64>,
    grants_out: &mut Vec<V3GrantPacket>,
) -> f64 {
    let cells = observation.cell_count();
    cell_demands_scratch.clear();
    cell_demands_scratch.resize(cells, 0.0);
    grants_out.clear();
    grants_out.resize(positions.len(), V3GrantPacket::default());

    // Pass 1: accumulate cell demands using barrier-masked CIC weights.
    for (i, &pos) in positions.iter().enumerate() {
        let req = requested[i];
        if req <= 0.0 || !req.is_finite() {
            continue;
        }
        let (indices, weights) = observation.fluid_cic_weights(pos);
        for c in 0..4 {
            if weights[c] > 0.0 {
                cell_demands_scratch[indices[c]] += req * weights[c];
            }
        }
    }

    // Compute per-cell grant ratios and debit `next_field` once per contended cell.
    // We scale by `min(1, min(e_obs, e_next) / demand)` so `next_field` NEVER goes
    // negative even after advection/diffusion differences, and record the exact F32
    // debit in `cell_granted_ratio` for exact ledger closure (INV-03, INV-04).
    let mut total_debited = CompensatedSum::ZERO;
    let obs_e = observation.energy();
    let mut cell_grant_scale = vec![0.0_f64; cells];
    let mut cell_comp = vec![[0.0_f64; V3_MOMENT_COUNT]; cells];

    for idx in 0..cells {
        let dem = cell_demands_scratch[idx];
        if dem <= 0.0 {
            continue;
        }
        let avail_obs = f64::from(obs_e[idx]);
        let avail_next = f64::from(next_field.data[idx]);
        let avail = avail_obs.min(avail_next);
        if avail <= 0.0 {
            continue;
        }
        // Raw requested debit capped strictly to available cell energy
        let want_debit = dem.min(avail);
        let before = next_field.data[idx];
        let after = (f64::from(before) - want_debit).max(0.0) as f32;
        let actual_debit = (f64::from(before) - f64::from(after)).max(0.0);
        if actual_debit <= 0.0 {
            continue;
        }
        // Record exact composition from observation field before modifying next_field
        let inv_e = if avail_obs > 0.0 {
            1.0 / avail_obs
        } else {
            0.0
        };
        let keep_frac = if avail_next > 0.0 {
            (f64::from(after) / avail_next).clamp(0.0, 1.0)
        } else {
            0.0
        };
        for k in 0..V3_MOMENT_COUNT {
            let m_obs = f64::from(observation.data[(V3_FIRST_MOMENT_PLANE + k) * cells + idx]);
            cell_comp[idx][k] = m_obs * inv_e;
            let slot = (V3_FIRST_MOMENT_PLANE + k) * cells + idx;
            next_field.data[slot] = (f64::from(next_field.data[slot]) * keep_frac) as f32;
        }
        next_field.data[idx] = after;
        cell_grant_scale[idx] = actual_debit / dem;
        total_debited.add(actual_debit);
    }

    // Pass 2: credit exact proportional grants to organisms.
    for (i, &pos) in positions.iter().enumerate() {
        let req = requested[i];
        if req <= 0.0 || !req.is_finite() {
            continue;
        }
        let (indices, weights) = observation.fluid_cic_weights(pos);
        let mut pkt = V3GrantPacket::default();
        for c in 0..4 {
            let w = weights[c];
            if w <= 0.0 {
                continue;
            }
            let idx = indices[c];
            let scale = cell_grant_scale[idx];
            if scale <= 0.0 {
                continue;
            }
            let granted = req * w * scale;
            pkt.energy += granted;
            for k in 0..V3_MOMENT_COUNT {
                pkt.moments[k] += granted * cell_comp[idx][k];
            }
        }
        grants_out[i] = pkt;
    }

    total_debited.value()
}
