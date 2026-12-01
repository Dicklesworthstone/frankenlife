//! 24-plane planar field state, 2x subgrid pure-field (`INV-08`) C1 quadratic
//! B-spline (TSC) variational sterics, selective tight-junction permeability,
//! bidirectional two-pass enzymatic morphogen clearing, short-range protease
//! transport, ambient sunlight with canopy shading, static Neumann barriers,
//! and 2D viscous fluid + flux-conservative upwind advection for
//! `field-ecology-v4` (`V4-02`).
//!
//! Authoritative planar F32 layout (`24 * G_x * G_y` values, row-major per plane):
//! - Plane `0`: conserved ecological energy `e >= 0`
//! - Planes `1..9`: 8 conserved chemical moments `m_0..m_7` (`||m||_2 <= e`, `INV-02`)
//! - Planes `9..17`: 8 dissipative 4-octave bidirectional morphogens `s_0..s_7 >= 0`
//! - Plane `17`: short-range extracellular protease/lysin enzyme `L >= 0`
//! - Plane `18`: cell-expressed tight-junction density `rho_tj >= 0`
//! - Plane `19`: total 1x organism density `rho >= 0`
//! - Plane `20`: 2D viscous fluid velocity `u_x`
//! - Plane `21`: 2D viscous fluid velocity `u_y`
//! - Plane `22`: static impermeable barrier mask `B in {0.0, 1.0}`
//! - Plane `23`: 4-pass barrier-masked far-field energy `e_far >= 0`
//!
//! Derived non-authoritative buffers (recomputed cleanly per tick / restore):
//! - `pressure`: 1x continuum pressure `P(rho)` (or downsampled 2x subgrid pressure)
//! - `vorticity`: `omega = d_x u_y - d_y u_x`
//! - `wall_proximity`: smooth barrier proximity field in `[0, 1]`
//! - `subgrid_density`: `2*G_x x 2*G_y` C1 quadratic B-spline organism density (`INV-08`)
//! - `subgrid_pressure`: `2*G_x x 2*G_y` continuum steric pressure (`INV-08`)

use std::f64::consts::TAU;

use flife_core::clock::{Tick, TimeStep};
use flife_core::ledger::CompensatedSum;
use flife_core::model::{V4_FIELD_PLANES, V4_MOMENT_CHANNELS, V4_MORPHOGEN_CHANNELS};
use flife_core::numerics::exp_neg;
use flife_core::rng::{Address, Lane, LaneKind, SemanticRng, Stream, half_open_unit};
use flife_core::v4::{V4AmbientConfig, V4EnvironmentConfig, V4FluidConfig, V4StericsConfig};
use flife_core::{CoreError, ValidatedConfig};

use crate::footprint::BufferLimits;
use crate::grid::FieldGrid;
use crate::invariants::{ConeTolerance, FieldSummary};
use crate::v3::{diffuse_and_decay_plane_neumann, diffuse_and_decay_plane_neumann_tj};

/// Plane index of conserved ecological energy `e`.
pub const V4_ENERGY_PLANE: usize = 0;

/// First plane index of the 8 conserved chemical moments `m_0..m_7`.
pub const V4_FIRST_MOMENT_PLANE: usize = 1;

/// Number of conserved chemical moment channels (`8`).
pub const V4_MOMENT_COUNT: usize = V4_MOMENT_CHANNELS as usize;

/// First plane index of the 8 bidirectional 4-octave morphogens `s_0..s_7`.
pub const V4_FIRST_MORPHOGEN_PLANE: usize = 9;

/// Number of bidirectional morphogen channels (`8`).
pub const V4_MORPHOGEN_COUNT: usize = V4_MORPHOGEN_CHANNELS as usize;

/// Plane index of short-range extracellular protease/lysin enzyme `L >= 0`.
pub const V4_PROTEASE_PLANE: usize = 17;

/// Plane index of neural-expressed tight-junction weighted density `rho_tj >= 0`.
pub const V4_TJ_DENSITY_PLANE: usize = 18;

/// Plane index of total 1x organism density `rho >= 0`.
pub const V4_DENSITY_PLANE: usize = 19;

/// Plane index of 2D viscous fluid velocity `u_x`.
pub const V4_FLUID_UX_PLANE: usize = 20;

/// Plane index of 2D viscous fluid velocity `u_y`.
pub const V4_FLUID_UY_PLANE: usize = 21;

/// Plane index of static impermeable barrier mask `B` (`0.0` = fluid, `1.0` = solid).
pub const V4_BARRIER_PLANE: usize = 22;

/// Plane index of 4-pass barrier-masked mesoscale far-field energy `e_far`.
pub const V4_ENERGY_FAR_PLANE: usize = 23;

/// Total authoritative F32 planes in [`V4FieldState`] (`24`).
pub const V4_PLANES: usize = V4_FIELD_PLANES as usize;

/// Maximum outgoing Courant number per donor-cell upwind advection substep (`<= 0.80`).
const MAX_UPWIND_COURANT: f64 = 0.80;

/// Fixed entity domain for deterministic V4 maze generation (`INV-11`).
const V4_MAZE_ENTITY_ID: u64 = 0x5634_4D5A_0000_0001; // "V4MZ"

/// Report from stepping conserved `(e, m_0..m_7)`, 8 morphogens `(s_0..s_7)`,
/// and short-range protease `L` transport.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct V4TransportReport {
    /// Substeps used for conserved `(e, m_0..m_7)` diffusion.
    pub conserved_substeps: u32,
    /// Substeps used per morphogen channel `s_0..s_7`.
    pub morphogen_substeps: [u32; V4_MORPHOGEN_COUNT],
    /// Substeps used for short-range protease `L` diffusion.
    pub protease_substeps: u32,
    /// Exact F64 conserved energy dissipated by exponential field decay (`Flow::Decay`).
    pub conserved_decay_loss: f64,
    /// Exact F64 conserved energy before decay.
    pub conserved_energy_before_decay: f64,
    /// Exact F64 conserved energy after decay.
    pub conserved_energy_after_decay: f64,
}

/// Owned 24-plane `field-ecology-v4` field state plus derived 1x and 2x subgrid caches.
#[derive(Debug, Clone, PartialEq)]
pub struct V4FieldState {
    grid: FieldGrid,
    cells: usize,
    sub_gx: usize,
    sub_gy: usize,
    data: Vec<f32>,
    pressure: Vec<f32>,
    vorticity: Vec<f32>,
    wall_proximity: Vec<f32>,
    subgrid_density: Vec<f32>,
    subgrid_pressure: Vec<f32>,
    scratch_plane: Vec<f32>,
}

impl V4FieldState {
    /// Allocate an all-zero 24-plane `field-ecology-v4` state (plus 2x subgrid buffers)
    /// on `grid`, admitted against `limits`.
    ///
    /// # Errors
    /// [`CoreError::Overflow`], [`CoreError::BudgetExhausted`], or [`CoreError::AllocationFailed`].
    pub fn zeroed(grid: FieldGrid, limits: &BufferLimits) -> Result<Self, CoreError> {
        let gx = grid.cells_x() as usize;
        let gy = grid.cells_y() as usize;
        let cells = usize::try_from(grid.cell_count()).map_err(|_| CoreError::Overflow {
            quantity: "v4 field cells",
        })?;
        let sub_gx = gx.checked_mul(2).ok_or(CoreError::Overflow {
            quantity: "v4 subgrid width",
        })?;
        let sub_gy = gy.checked_mul(2).ok_or(CoreError::Overflow {
            quantity: "v4 subgrid height",
        })?;
        let sub_cells = sub_gx.checked_mul(sub_gy).ok_or(CoreError::Overflow {
            quantity: "v4 subgrid cells",
        })?;
        let total_elems = cells
            .checked_mul(V4_PLANES)
            .ok_or(CoreError::Overflow {
                quantity: "v4 field elements",
            })?;
        // 24 authoritative planes + 4 derived 1x planes + 2 derived 2x subgrid planes (= 8 1x equiv)
        // = 36 1x-equivalent F32 planes.
        let total_bytes = u64::try_from(cells)
            .ok()
            .and_then(|c| c.checked_mul((V4_PLANES as u64 + 12) * 4))
            .ok_or(CoreError::Overflow {
                quantity: "v4 field buffer bytes",
            })?;
        limits.admit("v4 field buffer bytes", total_bytes)?;

        let alloc_zeros = |len: usize| -> Result<Vec<f32>, CoreError> {
            let mut v = Vec::new();
            v.try_reserve_exact(len)
                .map_err(|_| CoreError::AllocationFailed {
                    buffer: "v4 field buffer",
                    bytes: (len as u64).saturating_mul(4),
                })?;
            v.resize(len, 0.0);
            Ok(v)
        };

        Ok(Self {
            grid,
            cells,
            sub_gx,
            sub_gy,
            data: alloc_zeros(total_elems)?,
            pressure: alloc_zeros(cells)?,
            vorticity: alloc_zeros(cells)?,
            wall_proximity: alloc_zeros(cells)?,
            subgrid_density: alloc_zeros(sub_cells)?,
            subgrid_pressure: alloc_zeros(sub_cells)?,
            scratch_plane: alloc_zeros(cells)?,
        })
    }

    /// Construct a [`FieldGrid`] from a validated `field-ecology-v4*` configuration.
    ///
    /// # Errors
    /// [`CoreError::MissingCapability`] or [`CoreError::NumericalInvalid`].
    pub fn grid_from_v4_config(config: &ValidatedConfig) -> Result<FieldGrid, CoreError> {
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
        if world.moment_channels != V4_MOMENT_CHANNELS {
            return Err(CoreError::MissingCapability {
                capability: format!(
                    "v4 requires {V4_MOMENT_CHANNELS} conserved moment channels, got {}",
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

    /// Underlying 1x regular grid.
    #[must_use]
    pub const fn grid(&self) -> FieldGrid {
        self.grid
    }

    /// Number of 1x grid cells (`G_x * G_y`).
    #[must_use]
    pub const fn cell_count(&self) -> usize {
        self.cells
    }

    /// 2x subgrid dimensions `(2*G_x, 2*G_y)`.
    #[must_use]
    pub const fn subgrid_dims(&self) -> (usize, usize) {
        (self.sub_gx, self.sub_gy)
    }

    /// Full planar slice (`24 * cells`).
    #[must_use]
    pub fn as_slice(&self) -> &[f32] {
        &self.data
    }

    /// Mutable full planar slice (`24 * cells`).
    #[must_use]
    pub fn as_mut_slice(&mut self) -> &mut [f32] {
        &mut self.data
    }

    /// Read-only view of plane `plane` (`0..24`).
    #[must_use]
    #[inline]
    pub fn plane(&self, plane: usize) -> &[f32] {
        let start = plane * self.cells;
        &self.data[start..start + self.cells]
    }

    /// Mutable view of plane `plane` (`0..24`).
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
        self.plane(V4_ENERGY_PLANE)
    }

    /// Mutable conserved ecological energy plane `e`.
    #[must_use]
    #[inline]
    pub fn energy_mut(&mut self) -> &mut [f32] {
        self.plane_mut(V4_ENERGY_PLANE)
    }

    /// Conserved chemical moment channel `k` (`0..8`).
    #[must_use]
    #[inline]
    pub fn moment(&self, k: usize) -> &[f32] {
        self.plane(V4_FIRST_MOMENT_PLANE + k)
    }

    /// Mutable conserved chemical moment channel `k` (`0..8`).
    #[must_use]
    #[inline]
    pub fn moment_mut(&mut self, k: usize) -> &mut [f32] {
        self.plane_mut(V4_FIRST_MOMENT_PLANE + k)
    }

    /// Bidirectional morphogen channel `k` (`0..8`).
    #[must_use]
    #[inline]
    pub fn morphogen(&self, k: usize) -> &[f32] {
        self.plane(V4_FIRST_MORPHOGEN_PLANE + k)
    }

    /// Mutable bidirectional morphogen channel `k` (`0..8`).
    #[must_use]
    #[inline]
    pub fn morphogen_mut(&mut self, k: usize) -> &mut [f32] {
        self.plane_mut(V4_FIRST_MORPHOGEN_PLANE + k)
    }

    /// Short-range extracellular protease enzyme plane `L >= 0`.
    #[must_use]
    #[inline]
    pub fn protease(&self) -> &[f32] {
        self.plane(V4_PROTEASE_PLANE)
    }

    /// Mutable short-range extracellular protease enzyme plane `L >= 0`.
    #[must_use]
    #[inline]
    pub fn protease_mut(&mut self) -> &mut [f32] {
        self.plane_mut(V4_PROTEASE_PLANE)
    }

    /// Cell-expressed tight-junction density plane `rho_tj`.
    #[must_use]
    #[inline]
    pub fn tj_density(&self) -> &[f32] {
        self.plane(V4_TJ_DENSITY_PLANE)
    }

    /// Mutable cell-expressed tight-junction density plane `rho_tj`.
    #[must_use]
    #[inline]
    pub fn tj_density_mut(&mut self) -> &mut [f32] {
        self.plane_mut(V4_TJ_DENSITY_PLANE)
    }

    /// Total 1x organism density plane `rho`.
    #[must_use]
    #[inline]
    pub fn density(&self) -> &[f32] {
        self.plane(V4_DENSITY_PLANE)
    }

    /// Mutable total 1x organism density plane `rho`.
    #[must_use]
    #[inline]
    pub fn density_mut(&mut self) -> &mut [f32] {
        self.plane_mut(V4_DENSITY_PLANE)
    }

    /// 2D fluid x-velocity plane `u_x`.
    #[must_use]
    #[inline]
    pub fn fluid_ux(&self) -> &[f32] {
        self.plane(V4_FLUID_UX_PLANE)
    }

    /// Mutable 2D fluid x-velocity plane `u_x`.
    #[must_use]
    #[inline]
    pub fn fluid_ux_mut(&mut self) -> &mut [f32] {
        self.plane_mut(V4_FLUID_UX_PLANE)
    }

    /// 2D fluid y-velocity plane `u_y`.
    #[must_use]
    #[inline]
    pub fn fluid_uy(&self) -> &[f32] {
        self.plane(V4_FLUID_UY_PLANE)
    }

    /// Mutable 2D fluid y-velocity plane `u_y`.
    #[must_use]
    #[inline]
    pub fn fluid_uy_mut(&mut self) -> &mut [f32] {
        self.plane_mut(V4_FLUID_UY_PLANE)
    }

    /// Static impermeable barrier mask plane `B` (`0.0` = fluid, `1.0` = solid).
    #[must_use]
    #[inline]
    pub fn barrier(&self) -> &[f32] {
        self.plane(V4_BARRIER_PLANE)
    }

    /// Mutable static impermeable barrier mask plane `B`.
    #[must_use]
    #[inline]
    pub fn barrier_mut(&mut self) -> &mut [f32] {
        self.plane_mut(V4_BARRIER_PLANE)
    }

    /// Far-field smoothed conserved energy plane `e_far` (`Plane 23`).
    #[must_use]
    #[inline]
    pub fn energy_far(&self) -> &[f32] {
        self.plane(V4_ENERGY_FAR_PLANE)
    }

    /// Mutable far-field smoothed conserved energy plane `e_far`.
    #[must_use]
    #[inline]
    pub fn energy_far_mut(&mut self) -> &mut [f32] {
        self.plane_mut(V4_ENERGY_FAR_PLANE)
    }

    /// Whether 1x cell `idx` is a solid impermeable barrier (`B > 0.5`).
    #[must_use]
    #[inline]
    pub fn is_solid(&self, idx: usize) -> bool {
        self.plane(V4_BARRIER_PLANE)[idx] > 0.5
    }

    /// Whether continuous world position `pos` (wrapped toroidally) falls inside a
    /// solid impermeable barrier cell (`B > 0.5`).
    #[must_use]
    #[inline]
    pub fn is_solid_position(&self, pos: [f64; 2]) -> bool {
        let gx = self.grid.cells_x() as usize;
        let gy = self.grid.cells_y() as usize;
        let ix = (pos[0] / self.grid.cell_width())
            .floor()
            .rem_euclid(gx as f64) as usize;
        let iy = (pos[1] / self.grid.cell_height())
            .floor()
            .rem_euclid(gy as f64) as usize;
        self.is_solid(iy.min(gy - 1) * gx + ix.min(gx - 1))
    }

    /// Whether 2x subgrid cell `(sx, sy)` falls inside a solid impermeable barrier.
    #[must_use]
    #[inline]
    pub fn is_subgrid_solid(&self, sx: usize, sy: usize) -> bool {
        let gx = self.grid.cells_x() as usize;
        let idx = (sy / 2) * gx + (sx / 2);
        self.plane(V4_BARRIER_PLANE)[idx] > 0.5
    }

    /// Derived 1x continuum pressure field `P`.
    #[must_use]
    #[inline]
    pub fn pressure(&self) -> &[f32] {
        &self.pressure
    }

    /// Mutable derived 1x continuum pressure field `P`.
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

    /// 2x subgrid C1 quadratic B-spline organism density (`2*G_x * 2*G_y`).
    #[must_use]
    #[inline]
    pub fn subgrid_density(&self) -> &[f32] {
        &self.subgrid_density
    }

    /// 2x subgrid continuum steric pressure (`2*G_x * 2*G_y`).
    #[must_use]
    #[inline]
    pub fn subgrid_pressure(&self) -> &[f32] {
        &self.subgrid_pressure
    }

    /// Copy the static barrier mask and smooth wall-proximity cache from `other`.
    pub fn copy_static_environment_from(&mut self, other: &Self) {
        let start = V4_BARRIER_PLANE * self.cells;
        self.data[start..start + self.cells]
            .copy_from_slice(&other.data[start..start + self.cells]);
        self.wall_proximity.copy_from_slice(&other.wall_proximity);
    }

    /// Seed initial uniform energy per non-barrier cell with zero moments, morphogens, and protease.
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
        let barrier_start = V4_BARRIER_PLANE * cells;
        let mut fluid_cells = 0_u64;
        for idx in 0..cells {
            if self.data[barrier_start + idx] <= 0.5 {
                self.data[idx] = stored;
                fluid_cells += 1;
            } else {
                self.data[idx] = 0.0;
            }
        }
        // Zero moments, morphogens, protease, tj_density, density, fluid velocity
        self.data[cells..V4_BARRIER_PLANE * cells].fill(0.0);
        self.rebuild_energy_far();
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

    /// Verify `INV-01` (finite nonnegative energy, morphogens, protease) and `INV-02`
    /// (`||m||_2 <= e` within `tolerance`), plus solid-cell emptiness.
    ///
    /// # Errors
    /// [`CoreError::NumericalInvalid`] on any violated cell.
    pub fn check_invariants(&self, tolerance: ConeTolerance) -> Result<FieldSummary, CoreError> {
        let gx = self.grid.cells_x() as usize;
        let cells = self.cells;
        let energy = self.plane(V4_ENERGY_PLANE);
        let barrier = self.plane(V4_BARRIER_PLANE);
        let protease = self.plane(V4_PROTEASE_PLANE);
        let mut energy_total = CompensatedSum::ZERO;
        let mut max_cone_residual = 0.0_f64;
        let mut max_cone_residual_cell = None;
        let mut empty_cells = 0_u64;

        for idx in 0..cells {
            let e = energy[idx];
            if !e.is_finite() || e < 0.0 {
                return Err(CoreError::NumericalInvalid {
                    quantity: "v4 field energy (INV-01)",
                    detail: format!("cell {idx} has invalid energy {e:?}"),
                });
            }
            let solid = barrier[idx] > 0.5;
            if solid && e != 0.0 {
                return Err(CoreError::NumericalInvalid {
                    quantity: "v4 barrier energy",
                    detail: format!("solid barrier cell {idx} holds nonzero energy {e:?}"),
                });
            }
            let e64 = f64::from(e);
            energy_total.add(e64);
            if e == 0.0 {
                empty_cells += 1;
            }
            let mut norm_sq = 0.0_f64;
            for k in 0..V4_MOMENT_COUNT {
                let mk = self.data[(V4_FIRST_MOMENT_PLANE + k) * cells + idx];
                if !mk.is_finite() {
                    return Err(CoreError::NumericalInvalid {
                        quantity: "v4 field moment (INV-02)",
                        detail: format!("cell {idx} moment {k} is nonfinite {mk:?}"),
                    });
                }
                if solid && mk != 0.0 {
                    return Err(CoreError::NumericalInvalid {
                        quantity: "v4 barrier moment",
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
                    quantity: "v4 field cone invariant (INV-02)",
                    detail: format!(
                        "cell {idx} ||m||_2={norm:.6e} exceeds e={e64:.6e} (residual {residual:.6e})"
                    ),
                });
            }
            if residual > max_cone_residual {
                max_cone_residual = residual;
                max_cone_residual_cell = Some(((idx % gx) as u32, (idx / gx) as u32));
            }
            for k in 0..V4_MORPHOGEN_COUNT {
                let sk = self.data[(V4_FIRST_MORPHOGEN_PLANE + k) * cells + idx];
                if !sk.is_finite() || sk < 0.0 {
                    return Err(CoreError::NumericalInvalid {
                        quantity: "v4 morphogen",
                        detail: format!("cell {idx} morphogen {k} invalid {sk:?}"),
                    });
                }
            }
            let prot = protease[idx];
            if !prot.is_finite() || prot < 0.0 {
                return Err(CoreError::NumericalInvalid {
                    quantity: "v4 protease",
                    detail: format!("cell {idx} protease invalid {prot:?}"),
                });
            }
            let ux = self.data[V4_FLUID_UX_PLANE * cells + idx];
            let uy = self.data[V4_FLUID_UY_PLANE * cells + idx];
            if !ux.is_finite() || !uy.is_finite() {
                return Err(CoreError::NumericalInvalid {
                    quantity: "v4 fluid velocity",
                    detail: format!("cell {idx} fluid velocity ({ux:?}, {uy:?}) nonfinite"),
                });
            }
        }

        Ok(FieldSummary {
            energy_total: energy_total.value(),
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
                for k in 0..V4_MOMENT_COUNT {
                    self.data[(V4_FIRST_MOMENT_PLANE + k) * cells + idx] = 0.0;
                }
                continue;
            }
            let mut norm_sq = 0.0_f64;
            for k in 0..V4_MOMENT_COUNT {
                let m = f64::from(self.data[(V4_FIRST_MOMENT_PLANE + k) * cells + idx]);
                norm_sq += m * m;
            }
            let norm = norm_sq.sqrt();
            if norm > e {
                let scale = (e / norm) * (1.0 - 4.0 * f64::from(f32::EPSILON));
                for k in 0..V4_MOMENT_COUNT {
                    let slot = (V4_FIRST_MOMENT_PLANE + k) * cells + idx;
                    self.data[slot] = (f64::from(self.data[slot]) * scale) as f32;
                }
            }
        }
    }

    /// Recompute `energy_far` (`Plane 23`) via 4 barrier-masked positive 5-point box
    /// smoothing passes over conserved energy `e`.
    pub fn rebuild_energy_far(&mut self) {
        let gx = self.grid.cells_x() as usize;
        let gy = self.grid.cells_y() as usize;
        let cells = self.cells;
        let barrier_start = V4_BARRIER_PLANE * cells;
        let far_start = V4_ENERGY_FAR_PLANE * cells;

        for idx in 0..cells {
            self.data[far_start + idx] = self.data[idx];
        }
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
                    let mut sum = self.data[far_start + idx] * 2.0;
                    let mut weight = 2.0_f32;
                    for n_idx in [row + xw, row + xe, row_s + x, row_n + x] {
                        if self.data[barrier_start + n_idx] <= 0.5 {
                            sum += self.data[far_start + n_idx];
                            weight += 1.0;
                        }
                    }
                    self.scratch_plane[idx] = sum / weight;
                }
            }
            self.data[far_start..far_start + cells].copy_from_slice(&self.scratch_plane);
        }
    }

    /// Bilinearly sample an arbitrary 1x cell-centered planar slice at world position `(x, y)`
    /// together with physical derivatives `(d/dx, d/dy)` in world units.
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

        let val = (1.0 - ty) * ((1.0 - tx) * v00 + tx * v10)
            + ty * ((1.0 - tx) * v01 + tx * v11);
        let gx_val = ((1.0 - ty) * (v10 - v00) + ty * (v11 - v01)) / hx;
        let gy_val = ((1.0 - tx) * (v01 - v00) + tx * (v11 - v10)) / hy;
        (val, gx_val, gy_val)
    }

    /// Bilinearly sample just the scalar value of a 1x plane at `pos` (fast path for retina probes).
    #[must_use]
    #[inline]
    pub fn sample_slice_value(&self, plane: &[f32], pos: [f64; 2]) -> f64 {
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

        let v00 = f64::from(plane[iy0 * gx + ix0]);
        let v10 = f64::from(plane[iy0 * gx + ix1]);
        let v01 = f64::from(plane[iy1 * gx + ix0]);
        let v11 = f64::from(plane[iy1 * gx + ix1]);
        (1.0 - ty) * ((1.0 - tx) * v00 + tx * v10) + ty * ((1.0 - tx) * v01 + tx * v11)
    }

    /// Bilinearly sample authoritative plane `plane_idx` (`0..24`) with physical gradient.
    #[must_use]
    #[inline]
    pub fn sample_plane_with_grad(&self, plane_idx: usize, pos: [f64; 2]) -> (f64, f64, f64) {
        self.sample_slice_with_grad(self.plane(plane_idx), pos)
    }

    /// Bilinearly sample authoritative plane `plane_idx` (`0..24`) value only.
    #[must_use]
    #[inline]
    pub fn sample_plane_value(&self, plane_idx: usize, pos: [f64; 2]) -> f64 {
        self.sample_slice_value(self.plane(plane_idx), pos)
    }

    /// Compute the 4 1x CIC corner indices and normalized fluid-only weights for `pos`.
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
        let barrier_start = V4_BARRIER_PLANE * self.cells;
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

    /// Deposit conserved energy `amount >= 0` with chemical direction `dir` (`||dir||_2 <= 1`)
    /// into fluid cells via barrier-masked CIC weights. Returns exact F64 energy credited (`<= amount`).
    pub fn deposit_conserved_cic(
        &mut self,
        pos: [f64; 2],
        amount: f64,
        dir: &[f64; V4_MOMENT_COUNT],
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
            let want_i = amount * w;
            if want_i <= 0.0 {
                continue;
            }
            let before = self.data[idx];
            // Round F32 cell deposit DOWN so no deposit ever rounds up past `want_i`
            // and creates energy out of IEEE round-to-nearest (plan §4.4, INV-03).
            let mut after = (f64::from(before) + want_i) as f32;
            while f64::from(after) - f64::from(before) > want_i && after > before {
                after = after.next_down();
            }
            let actual = (f64::from(after) - f64::from(before)).max(0.0);
            if actual <= 0.0 {
                continue;
            }
            self.data[idx] = after;
            credited += actual;
            for (k, &dk) in dir.iter().enumerate() {
                let slot = (V4_FIRST_MOMENT_PLANE + k) * cells + idx;
                self.data[slot] += (actual * dk) as f32;
            }
        }
        credited
    }

    /// Deposit nonnegative morphogen mass `mass >= 0` into channel `channel` (`0..8`) via CIC.
    pub fn deposit_morphogen_cic(&mut self, channel: usize, pos: [f64; 2], mass: f64) {
        if channel >= V4_MORPHOGEN_COUNT || mass <= 0.0 || !mass.is_finite() {
            return;
        }
        let (indices, weights) = self.fluid_cic_weights(pos);
        let base = (V4_FIRST_MORPHOGEN_PLANE + channel) * self.cells;
        for i in 0..4 {
            let w = weights[i];
            if w > 0.0 {
                self.data[base + indices[i]] += (mass * w) as f32;
            }
        }
    }

    /// Deposit nonnegative extracellular protease mass `mass >= 0` into `Plane 17` via CIC.
    pub fn deposit_protease_cic(&mut self, pos: [f64; 2], mass: f64) {
        if mass <= 0.0 || !mass.is_finite() {
            return;
        }
        let (indices, weights) = self.fluid_cic_weights(pos);
        let base = V4_PROTEASE_PLANE * self.cells;
        for i in 0..4 {
            let w = weights[i];
            if w > 0.0 {
                self.data[base + indices[i]] += (mass * w) as f32;
            }
        }
    }

    /// Sample the self-subtracted variational C1 quadratic B-spline (TSC) steric
    /// pressure gradient `(dP/dx, dP/dy)` on the 2x subgrid at `pos` (`INV-08`
    /// pure-field Option A).
    ///
    /// Subtracting the organism's own known stencil weight `W_i(c)` from the
    /// continuum field `subgrid_density[c]` before evaluating the EOS eliminates
    /// self-pressure identically at EVERY sub-cell coordinate (even at `rest_density = 0`),
    /// preserves strict `O(N)` pure-field `INV-08` (zero pairwise loops), and
    /// under linear EOS satisfies exact Newton's 3rd-law momentum conservation
    /// (`F_i + F_j == 0`) for every pair!
    #[must_use]
    pub fn sample_subgrid_steric_gradient(
        &self,
        pos: [f64; 2],
        sterics_cfg: &V4StericsConfig,
    ) -> [f64; 2] {
        if sterics_cfg.stiffness_kappa <= 0.0 {
            return [0.0, 0.0];
        }
        let sgx = self.sub_gx;
        let sgy = self.sub_gy;
        let shx = 0.5 * self.grid.cell_width();
        let shy = 0.5 * self.grid.cell_height();
        let fx = pos[0] / shx - 0.5;
        let fy = pos[1] / shy - 0.5;
        let cx = fx.round() as i64;
        let cy = fy.round() as i64;
        let dx = fx - (cx as f64);
        let dy = fy - (cy as f64);

        let (wx, dwx) = tsc_weights_and_derivs(dx);
        let (wy, dwy) = tsc_weights_and_derivs(dy);
        let eos_kind: u8 = match sterics_cfg.eos_mode.as_str() {
            "linear" => 1,
            "cubic" => 3,
            _ => 2,
        };
        let kappa = sterics_cfg.stiffness_kappa;
        let rho0 = sterics_cfg.rest_density;
        let p_max = sterics_cfg.max_pressure;

        let mut gpx = 0.0_f64;
        let mut gpy = 0.0_f64;
        for oy in -1_i64..=1 {
            let sy = (cy + oy).rem_euclid(sgy as i64) as usize;
            let row = sy * sgx;
            let wy_j = wy[(oy + 1) as usize];
            let dwy_j = dwy[(oy + 1) as usize];
            for ox in -1_i64..=1 {
                let sx = (cx + ox).rem_euclid(sgx as i64) as usize;
                if self.is_subgrid_solid(sx, sy) {
                    continue;
                }
                let wx_i = wx[(ox + 1) as usize];
                let dwx_i = dwx[(ox + 1) as usize];
                let self_w = wx_i * wy_j;
                let rho_ext = (f64::from(self.subgrid_density[row + sx]) - self_w).max(0.0);
                let excess = (rho_ext - rho0).max(0.0);
                if excess <= 1e-7 {
                    continue;
                }
                let raw_p = match eos_kind {
                    1 => kappa * excess,
                    3 => kappa * excess * excess * excess,
                    _ => kappa * excess * excess,
                };
                let p = raw_p.min(p_max);
                gpx += p * dwx_i * wy_j;
                gpy += p * wx_i * dwy_j;
            }
        }
        [gpx / shx, gpy / shy]
    }
}

/// 1D Quadratic B-Spline (Triangular-Shaped Cloud, C1 smooth) weights `W(d - o)` and
/// derivatives `dW/dd` for offsets `o in {-1, 0, +1}` given `d in [-0.5, 0.5]`.
///
/// Satisfies `sum_o W == 1.0`, `W >= 0`, `sum_o dW/dd == 0.0`, and `max W == 0.75`.
#[inline]
fn tsc_weights_and_derivs(d: f64) -> ([f64; 3], [f64; 3]) {
    let a = 0.5 - d; // in [0, 1]
    let b = 0.5 + d; // in [0, 1]
    let w = [0.5 * a * a, 0.75 - d * d, 0.5 * b * b];
    let dw = [-a, -2.0 * d, b];
    (w, dw)
}

/// Cancel-safe ping-pong pair of [`V4FieldState`] (`C.8`).
#[derive(Debug, Clone)]
pub struct V4FieldPair {
    current: V4FieldState,
    next: V4FieldState,
}

impl V4FieldPair {
    /// Allocate both current and spare `V4FieldState` buffers against `limits`.
    ///
    /// # Errors
    /// As [`V4FieldState::zeroed`].
    pub fn zeroed(grid: FieldGrid, limits: &BufferLimits) -> Result<Self, CoreError> {
        let current = V4FieldState::zeroed(grid, limits)?;
        let next = V4FieldState::zeroed(grid, limits)?;
        Ok(Self { current, next })
    }

    /// Immutable reference to the committed current field.
    #[must_use]
    pub const fn current(&self) -> &V4FieldState {
        &self.current
    }

    /// Mutable reference to the committed current field (for initialization only).
    #[must_use]
    pub fn current_mut(&mut self) -> &mut V4FieldState {
        &mut self.current
    }

    /// Split borrow of immutable `current` and mutable `next` spare buffer.
    #[must_use]
    pub fn split_mut(&mut self) -> (&V4FieldState, &mut V4FieldState) {
        (&self.current, &mut self.next)
    }

    /// Commit `next` as the new authoritative `current` in `O(1)`.
    pub fn publish(&mut self) {
        std::mem::swap(&mut self.current, &mut self.next);
    }
}

/// Order-independent two-pass enzymatic morphogen clearing accumulator (`V4-02`).
///
/// Organisms accumulate nonnegative clearing effort `k_clear * dt * w_cic` into
/// `rates[k * cells + idx]` during settlement (commutative across order and threads),
/// and [`Self::apply_to_field`] multiplies `s_k[idx] *= exp(-rate)` once per cell,
/// guaranteeing `s_k >= 0` strictly without clamping or order dependence!
#[derive(Debug, Clone, Default)]
pub struct V4MorphogenClearingBuffer {
    cells: usize,
    rates: Vec<f32>,
}

impl V4MorphogenClearingBuffer {
    /// Allocate zeroed clearing accumulator sized for `8 * cells`.
    #[must_use]
    pub fn new(cells: usize) -> Self {
        Self {
            cells,
            rates: vec![0.0; V4_MORPHOGEN_COUNT * cells],
        }
    }

    /// Ensure size matches `cells` and zero all rates for the new tick.
    pub fn clear_for(&mut self, cells: usize) {
        let needed = V4_MORPHOGEN_COUNT * cells;
        if self.rates.len() != needed {
            self.rates.resize(needed, 0.0);
        }
        self.cells = cells;
        self.rates.fill(0.0);
    }

    /// Accumulate nonnegative clearing effort `effort = |u_k| * k_clear * dt >= 0`
    /// onto channel `channel` (`0..8`) via barrier-masked CIC weights.
    #[inline]
    pub fn accumulate_cic(&mut self, field: &V4FieldState, channel: usize, pos: [f64; 2], effort: f64) {
        if channel >= V4_MORPHOGEN_COUNT || effort <= 0.0 || !effort.is_finite() {
            return;
        }
        let (indices, weights) = field.fluid_cic_weights(pos);
        let base = channel * self.cells;
        for i in 0..4 {
            let w = weights[i];
            if w > 0.0 {
                self.rates[base + indices[i]] += (effort * w) as f32;
            }
        }
    }

    /// Apply exact exponential enzymatic clearing `s_k[idx] *= exp(-rate)` across all
    /// 8 morphogen channels. Strictly preserves `s_k >= 0` and order independence.
    pub fn apply_to_field(&self, field: &mut V4FieldState) {
        let cells = field.cell_count();
        debug_assert_eq!(self.cells, cells);
        for k in 0..V4_MORPHOGEN_COUNT {
            let r_base = k * cells;
            let p_base = (V4_FIRST_MORPHOGEN_PLANE + k) * cells;
            let data = field.as_mut_slice();
            for idx in 0..cells {
                let rate = f64::from(self.rates[r_base + idx]);
                if rate > 0.0 {
                    let keep = exp_neg(rate).unwrap_or(0.0) as f32;
                    data[p_base + idx] = (data[p_base + idx] * keep).max(0.0);
                }
            }
        }
    }
}

/// Deposit 1x organism density `rho`, cell-expressed tight-junction density `rho_tj`,
/// and 2x subgrid C1 quadratic B-spline density & pressure (Option A `subgrid-field`)
/// or 1x continuum pressure (Option C `coarse-field`).
pub fn update_v4_sterics_and_densities(
    field: &mut V4FieldState,
    positions: &[[f64; 2]],
    tj_expressions: &[f64],
    sterics_cfg: &V4StericsConfig,
) {
    let cells = field.cell_count();
    field.density_mut().fill(0.0);
    field.tj_density_mut().fill(0.0);

    let selective_tj = sterics_cfg.selective_tight_junctions;
    for (i, &pos) in positions.iter().enumerate() {
        let (indices, weights) = field.fluid_cic_weights(pos);
        let tj_w = if selective_tj {
            tj_expressions.get(i).copied().unwrap_or(0.0).clamp(0.0, 1.0)
        } else {
            1.0
        };
        let d_base = V4_DENSITY_PLANE * cells;
        let tj_base = V4_TJ_DENSITY_PLANE * cells;
        let data = field.as_mut_slice();
        for c in 0..4 {
            let w = weights[c];
            if w > 0.0 {
                let idx = indices[c];
                data[d_base + idx] += w as f32;
                data[tj_base + idx] += (w * tj_w) as f32;
            }
        }
    }

    let eos_kind: u8 = match sterics_cfg.eos_mode.as_str() {
        "linear" => 1,
        "cubic" => 3,
        _ => 2,
    };
    let eval_eos = |rho: f64| -> f32 {
        let excess = (rho - sterics_cfg.rest_density).max(0.0);
        if excess <= 0.0 || sterics_cfg.stiffness_kappa <= 0.0 {
            return 0.0;
        }
        let raw = match eos_kind {
            1 => sterics_cfg.stiffness_kappa * excess,
            3 => sterics_cfg.stiffness_kappa * excess * excess * excess,
            _ => sterics_cfg.stiffness_kappa * excess * excess,
        };
        raw.min(sterics_cfg.max_pressure) as f32
    };

    match sterics_cfg.mode.as_str() {
        "subgrid-field" => {
            // Option A: 2x subgrid C1 quadratic B-spline (TSC) pure-field sterics (INV-08)
            let sgx = field.sub_gx;
            let sgy = field.sub_gy;
            let shx = 0.5 * field.grid.cell_width();
            let shy = 0.5 * field.grid.cell_height();
            field.subgrid_density.fill(0.0);

            for &pos in positions {
                let fx = pos[0] / shx - 0.5;
                let fy = pos[1] / shy - 0.5;
                let cx = fx.round() as i64;
                let cy = fy.round() as i64;
                let dx = fx - (cx as f64);
                let dy = fy - (cy as f64);
                let (wx, _) = tsc_weights_and_derivs(dx);
                let (wy, _) = tsc_weights_and_derivs(dy);

                for oy in -1_i64..=1 {
                    let sy = (cy + oy).rem_euclid(sgy as i64) as usize;
                    let wy_j = wy[(oy + 1) as usize];
                    for ox in -1_i64..=1 {
                        let sx = (cx + ox).rem_euclid(sgx as i64) as usize;
                        if field.is_subgrid_solid(sx, sy) {
                            continue;
                        }
                        let w = wx[(ox + 1) as usize] * wy_j;
                        field.subgrid_density[sy * sgx + sx] += w as f32;
                    }
                }
            }

            // Evaluate EOS on 2x subgrid, then average 2x2 blocks into 1x `pressure` for retina/visuals
            let gx = field.grid.cells_x() as usize;
            let gy = field.grid.cells_y() as usize;
            let barrier_start = V4_BARRIER_PLANE * cells;
            for sy in 0..sgy {
                let row = sy * sgx;
                let py = sy / 2;
                for sx in 0..sgx {
                    let p_idx = py * gx + (sx / 2);
                    if field.data[barrier_start + p_idx] > 0.5 {
                        field.subgrid_density[row + sx] = 0.0;
                        field.subgrid_pressure[row + sx] = 0.0;
                    } else {
                        let rho = f64::from(field.subgrid_density[row + sx]);
                        field.subgrid_pressure[row + sx] = eval_eos(rho);
                    }
                }
            }
            for y in 0..gy {
                let sy0 = 2 * y;
                let sy1 = sy0 + 1;
                for x in 0..gx {
                    let sx0 = 2 * x;
                    let sx1 = sx0 + 1;
                    let avg = 0.25
                        * (field.subgrid_pressure[sy0 * sgx + sx0]
                            + field.subgrid_pressure[sy0 * sgx + sx1]
                            + field.subgrid_pressure[sy1 * sgx + sx0]
                            + field.subgrid_pressure[sy1 * sgx + sx1]);
                    field.pressure[y * gx + x] = avg;
                }
            }
        }
        "coarse-field" => {
            field.subgrid_density.fill(0.0);
            field.subgrid_pressure.fill(0.0);
            let barrier_start = V4_BARRIER_PLANE * cells;
            let density_start = V4_DENSITY_PLANE * cells;
            for idx in 0..cells {
                if field.data[barrier_start + idx] > 0.5 {
                    field.pressure[idx] = 0.0;
                } else {
                    field.pressure[idx] = eval_eos(f64::from(field.data[density_start + idx]));
                }
            }
        }
        _ => {
            // `"hard-core"` or `"off"`: continuum steric pressure disabled
            field.subgrid_density.fill(0.0);
            field.subgrid_pressure.fill(0.0);
            field.pressure.fill(0.0);
        }
    }
}

/// Advance conserved `(e, m_0..m_7)` with selective tight-junction permeability
/// (`rho_tj` already populated in `next.tj_density()`), 8 free-diffusing 4-octave
/// morphogens `(s_0..s_7)`, and optional short-range protease `L` (`Plane 17`).
///
/// # Errors
/// [`CoreError::NumericalInvalid`] if any decay exponent overflows.
#[expect(
    clippy::too_many_arguments,
    reason = "transport entry point keeps conserved, tight-junction, morphogen, and protease physics explicit"
)]
pub fn transport_v4_diffusion_and_decay(
    current: &V4FieldState,
    next: &mut V4FieldState,
    conserved_diffusion: f64,
    conserved_decay: f64,
    tight_junction_kappa: f64,
    morphogen_enabled: bool,
    morphogen_params: &[(f64, f64); V4_MORPHOGEN_COUNT],
    protease_enabled: bool,
    protease_diffusion: f64,
    protease_decay: f64,
    step: TimeStep,
) -> Result<V4TransportReport, CoreError> {
    let dt = step.seconds_per_tick();
    let grid = current.grid();
    let cells = current.cell_count();
    let barrier = current.barrier();
    let tj_density: Option<Vec<f32>> = if tight_junction_kappa > 0.0 {
        Some(next.tj_density().to_vec())
    } else {
        None
    };

    next.copy_static_environment_from(current);
    let mut report = V4TransportReport::default();

    // 1. Conserved energy plane 0 (with selective tight-junction permeability)
    {
        let (substeps, before, after) = diffuse_and_decay_plane_neumann_tj(
            grid,
            current.plane(V4_ENERGY_PLANE),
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

    // 2. Conserved 8 chemical moment planes (IDENTICAL stencil & decay -> Theorem D.1!)
    for k in 0..V4_MOMENT_COUNT {
        let p = V4_FIRST_MOMENT_PLANE + k;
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

    // 3. 8 Bidirectional 4-octave morphogen planes (free Neumann diffusion + decay)
    if morphogen_enabled {
        for (k, &(diff_k, decay_k)) in morphogen_params.iter().enumerate() {
            let p = V4_FIRST_MORPHOGEN_PLANE + k;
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
        let start = V4_FIRST_MORPHOGEN_PLANE * cells;
        let end = (V4_FIRST_MORPHOGEN_PLANE + V4_MORPHOGEN_COUNT) * cells;
        next.data[start..end].fill(0.0);
    }

    // 4. Short-range extracellular protease enzyme plane (Plane 17)
    let prot_start = V4_PROTEASE_PLANE * cells;
    if protease_enabled {
        let (sub_p, _, _) = diffuse_and_decay_plane_neumann(
            grid,
            current.plane(V4_PROTEASE_PLANE),
            barrier,
            &mut next.data[prot_start..prot_start + cells],
            &mut next.scratch_plane,
            protease_diffusion,
            protease_decay,
            dt,
            true,
        )?;
        report.protease_substeps = sub_p;
    } else {
        next.data[prot_start..prot_start + cells].fill(0.0);
    }

    // Preserve fluid velocity into `next` (stepped next by `step_v4_viscous_fluid`).
    let ux_start = V4_FLUID_UX_PLANE * cells;
    let uy_start = V4_FLUID_UY_PLANE * cells;
    next.data[ux_start..ux_start + cells].copy_from_slice(current.fluid_ux());
    next.data[uy_start..uy_start + cells].copy_from_slice(current.fluid_uy());

    Ok(report)
}

/// Build the static impermeable barrier mask `B` and smooth `wall_proximity` cache on `field`.
///
/// # Errors
/// [`CoreError::NumericalInvalid`] if an unknown layout is supplied.
pub fn build_v4_environment_barriers(
    field: &mut V4FieldState,
    env: &V4EnvironmentConfig,
    world_seed: u64,
) -> Result<u64, CoreError> {
    let gx = field.grid().cells_x() as usize;
    let gy = field.grid().cells_y() as usize;
    let cells = field.cell_count();
    field.barrier_mut().fill(0.0);

    if env.enabled {
        let thick = (env.wall_thickness_cells as usize)
            .max(1)
            .min(gx.min(gy) / 4);
        match env.layout.as_str() {
            "open" => {}
            "border" => draw_border(field.barrier_mut(), gx, gy, thick),
            "grid" => {
                draw_border(field.barrier_mut(), gx, gy, thick);
                draw_grid_chambers(
                    field.barrier_mut(),
                    gx,
                    gy,
                    env.chamber_count_x.max(1) as usize,
                    env.chamber_count_y.max(1) as usize,
                    thick,
                    env.slit_width_cells as usize,
                );
            }
            "maze" => {
                draw_border(field.barrier_mut(), gx, gy, thick);
                draw_seeded_maze(
                    field.barrier_mut(),
                    gx,
                    gy,
                    env.chamber_count_x.max(2) as usize,
                    env.chamber_count_y.max(2) as usize,
                    thick,
                    env.maze_braid_fraction,
                    world_seed,
                );
            }
            other => {
                return Err(CoreError::NumericalInvalid {
                    quantity: "v4.environment.layout",
                    detail: format!("unknown environment layout `{other}`"),
                });
            }
        }
    }

    let mut solid_count = 0_u64;
    for idx in 0..cells {
        if field.barrier()[idx] > 0.5 {
            solid_count += 1;
            for p in 0..V4_PLANES {
                if p != V4_BARRIER_PLANE {
                    field.plane_mut(p)[idx] = 0.0;
                }
            }
        }
    }
    rebuild_v4_wall_proximity(field);
    Ok(solid_count)
}

/// Recompute smooth wall-proximity field in `[0, 1]` via 12 diffusion passes.
pub fn rebuild_v4_wall_proximity(field: &mut V4FieldState) {
    let gx = field.grid().cells_x() as usize;
    let gy = field.grid().cells_y() as usize;
    let cells = field.cell_count();
    let barrier_copy: Vec<f32> = field.barrier().to_vec();
    let mut cur = barrier_copy.clone();
    let mut tmp = vec![0.0_f32; cells];

    for _ in 0..12 {
        for y in 0..gy {
            let yn = if y + 1 < gy { y + 1 } else { 0 };
            let ys = if y > 0 { y - 1 } else { gy - 1 };
            let row = y * gx;
            let row_n = yn * gx;
            let row_s = ys * gx;
            for x in 0..gx {
                let idx = row + x;
                if barrier_copy[idx] > 0.5 {
                    tmp[idx] = 1.0;
                    continue;
                }
                let xe = if x + 1 < gx { x + 1 } else { 0 };
                let xw = if x > 0 { x - 1 } else { gx - 1 };
                tmp[idx] = 0.20 * cur[idx]
                    + 0.20 * (cur[row + xw] + cur[row + xe] + cur[row_s + x] + cur[row_n + x]);
            }
        }
        std::mem::swap(&mut cur, &mut tmp);
    }
    field.wall_proximity_mut().copy_from_slice(&cur);
}

/// Apply continuous ambient sunlight inflow across all fluid (`B == 0`) cells
/// with optional Beer-Lambert optical canopy shading. Returns exact F64 `Flow::SourcePower`.
pub fn apply_v4_ambient_sunlight(
    field: &mut V4FieldState,
    ambient: &V4AmbientConfig,
    tick: Tick,
    step: TimeStep,
) -> f64 {
    if !ambient.enabled || ambient.power_per_area <= 0.0 {
        return 0.0;
    }
    let grid = field.grid();
    let gx = grid.cells_x() as usize;
    let gy = grid.cells_y() as usize;
    let cells = field.cell_count();
    let dt = step.seconds_per_tick();
    let base_cell_energy = ambient.power_per_area * grid.cell_area() * dt;
    let t_sec = (tick.get() as f64 + 0.5) * dt;
    let wave_phase = if ambient.wave_period_seconds > 0.0 {
        TAU * (t_sec / ambient.wave_period_seconds)
    } else {
        0.0
    };
    let purity = ambient.chemical_purity.clamp(0.0, 0.999);
    let mode = ambient.chemical_mode.as_str();
    let shade_alpha = ambient.canopy_shading.max(0.0);
    let world_w = grid.world_width();
    let world_h = grid.world_height();
    let hx = grid.cell_width();
    let hy = grid.cell_height();

    // Precompute deterministic drifting Gaussian solar bloom centers when enabled (`bloom_count > 0`).
    // Analytical mean normalization `mean_s = N * (2 * pi * sigma^2) / (W * H)` keeps total
    // mean injected power strictly equal to `power_per_area` (zero free energy, `INV-03`).
    let n_blooms = ambient.bloom_count.min(16) as usize;
    let mut bloom_centers = [[0.0_f64; 2]; 16];
    let bloom_sigma = ambient.bloom_radius.max(1e-3);
    let inv_2sig2 = 0.5 / (bloom_sigma * bloom_sigma);
    let bloom_bg = ambient.bloom_background_fraction.clamp(0.0, 1.0);
    let bloom_norm = if n_blooms > 0 {
        let mean_s = (n_blooms as f64) * TAU * bloom_sigma * bloom_sigma / (world_w * world_h);
        (1.0 - bloom_bg) / mean_s.max(1e-6)
    } else {
        0.0
    };
    for (b, center) in bloom_centers.iter_mut().enumerate().take(n_blooms) {
        let bf = (b + 1) as f64;
        let u0 = (0.618_033_988_749_894_9 * bf + 0.37).fract();
        let v0 = (0.754_877_666_246_692_7 * bf + 0.19).fract();
        let ang = TAU * (0.569_840_290_998_053_2 * bf + 0.11).fract();
        let bx = (u0 * world_w + ambient.bloom_speed * ang.cos() * t_sec).rem_euclid(world_w);
        let by = (v0 * world_h + ambient.bloom_speed * ang.sin() * t_sec).rem_euclid(world_h);
        *center = [bx, by];
    }

    let barrier_start = V4_BARRIER_PLANE * cells;
    let density_start = V4_DENSITY_PLANE * cells;
    let mut injected = CompensatedSum::ZERO;

    for y in 0..gy {
        let yn = (y as f64 + 0.5) / (gy as f64);
        let wy = (y as f64 + 0.5) * hy;
        let grad_factor = 1.0 + ambient.spatial_gradient_y * (2.0 * yn - 1.0);
        let row = y * gx;
        for x in 0..gx {
            let idx = row + x;
            if field.data[barrier_start + idx] > 0.5 {
                continue;
            }
            let xn = (x as f64 + 0.5) / (gx as f64);
            let wave = if ambient.wave_amplitude > 0.0 {
                ambient.wave_amplitude * (wave_phase + TAU * xn).sin()
            } else {
                0.0
            };
            let bloom_factor = if n_blooms > 0 {
                let wx = (x as f64 + 0.5) * hx;
                let mut sum_g = 0.0_f64;
                for &[bx, by] in bloom_centers.iter().take(n_blooms) {
                    let mut dx = wx - bx;
                    let mut dy = wy - by;
                    if dx > 0.5 * world_w {
                        dx -= world_w;
                    } else if dx < -0.5 * world_w {
                        dx += world_w;
                    }
                    if dy > 0.5 * world_h {
                        dy -= world_h;
                    } else if dy < -0.5 * world_h {
                        dy += world_h;
                    }
                    sum_g += (-(dx * dx + dy * dy) * inv_2sig2).exp();
                }
                bloom_bg + bloom_norm * sum_g
            } else {
                1.0
            };
            let shade = if shade_alpha > 0.0 {
                let rho = f64::from(field.data[density_start + idx]).max(0.0);
                (-shade_alpha * rho).exp()
            } else {
                1.0
            };
            let local_factor = (grad_factor + wave).max(0.0) * bloom_factor * shade;
            let add_e = (base_cell_energy * local_factor) as f32;
            if add_e <= 0.0 {
                continue;
            }
            let before = field.data[idx];
            let after = before + add_e;
            let actual = f64::from(after) - f64::from(before);
            field.data[idx] = after;
            injected.add(actual);

            if purity > 0.0 && mode != "neutral" {
                let dir = ambient_chemical_direction(mode, xn, yn);
                for (k, &dk) in dir.iter().enumerate() {
                    let slot = (V4_FIRST_MOMENT_PLANE + k) * cells + idx;
                    field.data[slot] += (actual * purity * dk) as f32;
                }
            }
        }
    }
    injected.value()
}

/// Reusable scratch buffers for V4 viscous fluid projection & upwind advection.
#[derive(Debug, Clone, Default)]
pub struct V4FluidScratch {
    /// Reaction impulse x accumulated CIC from organism active thrusts.
    pub impulse_x: Vec<f32>,
    /// Reaction impulse y accumulated CIC from organism active thrusts.
    pub impulse_y: Vec<f32>,
    div: Vec<f32>,
    phi: Vec<f32>,
    face_u_east: Vec<f32>,
    face_v_north: Vec<f32>,
    plane_tmp: Vec<f32>,
    plane_tmp2: Vec<f32>,
}

impl V4FluidScratch {
    /// Allocate zeroed scratch buffers sized for `cells = G_x * G_y`.
    #[must_use]
    pub fn new(cells: usize) -> Self {
        Self {
            impulse_x: vec![0.0; cells],
            impulse_y: vec![0.0; cells],
            div: vec![0.0; cells],
            phi: vec![0.0; cells],
            face_u_east: vec![0.0; cells],
            face_v_north: vec![0.0; cells],
            plane_tmp: vec![0.0; cells],
            plane_tmp2: vec![0.0; cells],
        }
    }

    /// Resize if needed.
    pub fn ensure_size(&mut self, cells: usize) {
        if self.impulse_x.len() != cells {
            *self = Self::new(cells);
        }
    }

    /// Zero accumulated reaction impulses for the next tick.
    pub fn clear_impulses(&mut self) {
        self.impulse_x.fill(0.0);
        self.impulse_y.fill(0.0);
    }

    /// Deposit Newton's 3rd-law organism propulsion recoil `(-fx, -fy)` via fluid CIC.
    #[inline]
    pub fn deposit_reaction_impulse(&mut self, field: &V4FieldState, pos: [f64; 2], recoil: [f64; 2]) {
        if !recoil[0].is_finite() || !recoil[1].is_finite() {
            return;
        }
        let (indices, weights) = field.fluid_cic_weights(pos);
        for i in 0..4 {
            let w = weights[i];
            if w > 0.0 {
                let idx = indices[i];
                self.impulse_x[idx] += (recoil[0] * w) as f32;
                self.impulse_y[idx] += (recoil[1] * w) as f32;
            }
        }
    }
}

/// Update V4 2D viscous fluid velocity `(u_x, u_y)` and recompute vorticity.
///
/// # Errors
/// [`CoreError::NumericalInvalid`] if friction decay or diffusion overflows.
pub fn step_v4_viscous_fluid(
    field: &mut V4FieldState,
    fluid_cfg: &V4FluidConfig,
    step: TimeStep,
    scratch: &mut V4FluidScratch,
) -> Result<(f64, f64), CoreError> {
    let cells = field.cell_count();
    scratch.ensure_size(cells);
    if !fluid_cfg.enabled {
        field.fluid_ux_mut().fill(0.0);
        field.fluid_uy_mut().fill(0.0);
        field.vorticity_mut().fill(0.0);
        return Ok((0.0, 0.0));
    }

    let grid = field.grid();
    let gx = grid.cells_x() as usize;
    let gy = grid.cells_y() as usize;
    let hx = grid.cell_width();
    let hy = grid.cell_height();
    let dt = step.seconds_per_tick();
    let u_max = fluid_cfg.max_speed as f32;
    let u_max_sq = u_max * u_max;

    let barrier_copy: Vec<f32> = field.barrier().to_vec();
    {
        let ux_start = V4_FLUID_UX_PLANE * cells;
        let uy_start = V4_FLUID_UY_PLANE * cells;
        for idx in 0..cells {
            if barrier_copy[idx] > 0.5 {
                field.data[ux_start + idx] = 0.0;
                field.data[uy_start + idx] = 0.0;
                continue;
            }
            let mut ux = field.data[ux_start + idx] + scratch.impulse_x[idx];
            let mut uy = field.data[uy_start + idx] + scratch.impulse_y[idx];
            let sq = ux * ux + uy * uy;
            if sq > u_max_sq && sq > 0.0 {
                let s = u_max / sq.sqrt();
                ux *= s;
                uy *= s;
            }
            field.data[ux_start + idx] = ux;
            field.data[uy_start + idx] = uy;
        }
    }

    if fluid_cfg.viscosity > 0.0 || fluid_cfg.friction_per_second > 0.0 {
        let friction_decay = if fluid_cfg.friction_per_second > 0.0 {
            exp_neg(fluid_cfg.friction_per_second * dt).ok_or_else(|| {
                CoreError::NumericalInvalid {
                    quantity: "v4 fluid friction",
                    detail: format!(
                        "friction*dt = {} out of range",
                        fluid_cfg.friction_per_second * dt
                    ),
                }
            })? as f32
        } else {
            1.0_f32
        };

        for plane_idx in [V4_FLUID_UX_PLANE, V4_FLUID_UY_PLANE] {
            let start = plane_idx * cells;
            scratch
                .plane_tmp
                .copy_from_slice(&field.data[start..start + cells]);
            diffuse_and_decay_plane_neumann(
                grid,
                &scratch.plane_tmp,
                &barrier_copy,
                &mut field.data[start..start + cells],
                &mut scratch.plane_tmp2,
                fluid_cfg.viscosity,
                0.0,
                dt,
                false,
            )?;
            for idx in 0..cells {
                field.data[start + idx] = if barrier_copy[idx] > 0.5 {
                    0.0
                } else {
                    field.data[start + idx] * friction_decay
                };
            }
        }
    }

    // Optional Red-Black Gauss-Seidel MAC projection
    if fluid_cfg.projection_sweeps > 0 {
        let inv_hx = (1.0 / hx) as f32;
        let inv_hy = (1.0 / hy) as f32;
        let ux = field.fluid_ux();
        let uy = field.fluid_uy();
        for y in 0..gy {
            let yn = if y + 1 < gy { y + 1 } else { 0 };
            let row = y * gx;
            let row_n = yn * gx;
            for x in 0..gx {
                let idx = row + x;
                let xe = if x + 1 < gx { x + 1 } else { 0 };
                let fluid_c = barrier_copy[idx] <= 0.5;
                scratch.face_u_east[idx] = if fluid_c && barrier_copy[row + xe] <= 0.5 {
                    0.5 * (ux[idx] + ux[row + xe])
                } else {
                    0.0
                };
                scratch.face_v_north[idx] = if fluid_c && barrier_copy[row_n + x] <= 0.5 {
                    0.5 * (uy[idx] + uy[row_n + x])
                } else {
                    0.0
                };
            }
        }
        for y in 0..gy {
            let ys = if y > 0 { y - 1 } else { gy - 1 };
            let row = y * gx;
            let row_s = ys * gx;
            for x in 0..gx {
                let idx = row + x;
                if barrier_copy[idx] > 0.5 {
                    scratch.div[idx] = 0.0;
                    continue;
                }
                let xw = if x > 0 { x - 1 } else { gx - 1 };
                scratch.div[idx] = (scratch.face_u_east[idx] - scratch.face_u_east[row + xw])
                    * inv_hx
                    + (scratch.face_v_north[idx] - scratch.face_v_north[row_s + x]) * inv_hy;
            }
        }
        scratch.phi.fill(0.0);
        let inv_hx2 = (1.0 / (hx * hx)) as f32;
        let inv_hy2 = (1.0 / (hy * hy)) as f32;
        for _ in 0..fluid_cfg.projection_sweeps {
            for color in 0..2 {
                for y in 0..gy {
                    let yn = if y + 1 < gy { y + 1 } else { 0 };
                    let ys = if y > 0 { y - 1 } else { gy - 1 };
                    let row = y * gx;
                    let row_n = yn * gx;
                    let row_s = ys * gx;
                    for x in 0..gx {
                        if (x + y) % 2 != color {
                            continue;
                        }
                        let idx = row + x;
                        if barrier_copy[idx] > 0.5 {
                            scratch.phi[idx] = 0.0;
                            continue;
                        }
                        let xe = if x + 1 < gx { x + 1 } else { 0 };
                        let xw = if x > 0 { x - 1 } else { gx - 1 };
                        let mut sum = 0.0_f32;
                        let mut diag = 0.0_f32;
                        if barrier_copy[row + xw] <= 0.5 {
                            sum += scratch.phi[row + xw] * inv_hx2;
                            diag += inv_hx2;
                        }
                        if barrier_copy[row + xe] <= 0.5 {
                            sum += scratch.phi[row + xe] * inv_hx2;
                            diag += inv_hx2;
                        }
                        if barrier_copy[row_s + x] <= 0.5 {
                            sum += scratch.phi[row_s + x] * inv_hy2;
                            diag += inv_hy2;
                        }
                        if barrier_copy[row_n + x] <= 0.5 {
                            sum += scratch.phi[row_n + x] * inv_hy2;
                            diag += inv_hy2;
                        }
                        scratch.phi[idx] = if diag > 0.0 {
                            (sum - scratch.div[idx]) / diag
                        } else {
                            0.0
                        };
                    }
                }
            }
        }
        for y in 0..gy {
            let yn = if y + 1 < gy { y + 1 } else { 0 };
            let row = y * gx;
            let row_n = yn * gx;
            for x in 0..gx {
                let idx = row + x;
                if barrier_copy[idx] > 0.5 {
                    scratch.face_u_east[idx] = 0.0;
                    scratch.face_v_north[idx] = 0.0;
                    continue;
                }
                let xe = if x + 1 < gx { x + 1 } else { 0 };
                if barrier_copy[row + xe] <= 0.5 {
                    scratch.face_u_east[idx] -= (scratch.phi[row + xe] - scratch.phi[idx]) * inv_hx;
                } else {
                    scratch.face_u_east[idx] = 0.0;
                }
                if barrier_copy[row_n + x] <= 0.5 {
                    scratch.face_v_north[idx] -= (scratch.phi[row_n + x] - scratch.phi[idx]) * inv_hy;
                } else {
                    scratch.face_v_north[idx] = 0.0;
                }
            }
        }
        let ux_start = V4_FLUID_UX_PLANE * cells;
        let uy_start = V4_FLUID_UY_PLANE * cells;
        for y in 0..gy {
            let ys = if y > 0 { y - 1 } else { gy - 1 };
            let row = y * gx;
            let row_s = ys * gx;
            for x in 0..gx {
                let idx = row + x;
                if barrier_copy[idx] > 0.5 {
                    field.data[ux_start + idx] = 0.0;
                    field.data[uy_start + idx] = 0.0;
                    continue;
                }
                let xw = if x > 0 { x - 1 } else { gx - 1 };
                let mut ux_val = 0.5 * (scratch.face_u_east[row + xw] + scratch.face_u_east[idx]);
                let mut uy_val = 0.5 * (scratch.face_v_north[row_s + x] + scratch.face_v_north[idx]);
                let sq = ux_val * ux_val + uy_val * uy_val;
                if sq > u_max_sq && sq > 0.0 {
                    let s = u_max / sq.sqrt();
                    ux_val *= s;
                    uy_val *= s;
                }
                field.data[ux_start + idx] = ux_val;
                field.data[uy_start + idx] = uy_val;
            }
        }
    }

    recompute_v4_vorticity(field)
}

/// Recompute derived 1x `pressure` (from existing `density` plane) and `vorticity`
/// (from existing `(u_x, u_y)`) WITHOUT modifying any of the 24 authoritative planes.
///
/// # Errors
/// Never fails in practice; returns `Result` for symmetry with `recompute_v4_vorticity`.
pub fn recompute_v4_derived_pressure_and_vorticity(
    field: &mut V4FieldState,
    sterics_cfg: &V4StericsConfig,
) -> Result<(f64, f64), CoreError> {
    let cells = field.cell_count();
    let barrier_start = V4_BARRIER_PLANE * cells;
    let density_start = V4_DENSITY_PLANE * cells;
    let eos_kind: u8 = match sterics_cfg.eos_mode.as_str() {
        "linear" => 1,
        "cubic" => 3,
        _ => 2,
    };
    if matches!(sterics_cfg.mode.as_str(), "subgrid-field" | "coarse-field")
        && sterics_cfg.stiffness_kappa > 0.0
    {
        for idx in 0..cells {
            if field.data[barrier_start + idx] > 0.5 {
                field.pressure[idx] = 0.0;
                continue;
            }
            let excess = (f64::from(field.data[density_start + idx]) - sterics_cfg.rest_density)
                .max(0.0);
            let raw = match eos_kind {
                1 => sterics_cfg.stiffness_kappa * excess,
                3 => sterics_cfg.stiffness_kappa * excess * excess * excess,
                _ => sterics_cfg.stiffness_kappa * excess * excess,
            };
            field.pressure[idx] = raw.min(sterics_cfg.max_pressure) as f32;
        }
    } else {
        field.pressure.fill(0.0);
    }
    recompute_v4_vorticity(field)
}

/// Recompute fluid vorticity `omega = d_x u_y - d_y u_x` and return `(max_speed, rms_vorticity)`.
pub fn recompute_v4_vorticity(field: &mut V4FieldState) -> Result<(f64, f64), CoreError> {
    let gx = field.grid.cells_x() as usize;
    let gy = field.grid.cells_y() as usize;
    let inv_2hx = (0.5 / field.grid.cell_width()) as f32;
    let inv_2hy = (0.5 / field.grid.cell_height()) as f32;
    let barrier_copy: Vec<f32> = field.barrier().to_vec();
    let ux_copy: Vec<f32> = field.fluid_ux().to_vec();
    let uy_copy: Vec<f32> = field.fluid_uy().to_vec();

    let mut max_speed_sq = 0.0_f64;
    let mut vort_sq_sum = 0.0_f64;
    let mut fluid_cells = 0_u64;
    for y in 0..gy {
        let yn = if y + 1 < gy { y + 1 } else { 0 };
        let ys = if y > 0 { y - 1 } else { gy - 1 };
        let row = y * gx;
        let row_n = yn * gx;
        let row_s = ys * gx;
        for x in 0..gx {
            let idx = row + x;
            if barrier_copy[idx] > 0.5 {
                field.vorticity[idx] = 0.0;
                continue;
            }
            fluid_cells += 1;
            let xe = if x + 1 < gx { x + 1 } else { 0 };
            let xw = if x > 0 { x - 1 } else { gx - 1 };
            let sq = f64::from(ux_copy[idx]).powi(2) + f64::from(uy_copy[idx]).powi(2);
            if sq > max_speed_sq {
                max_speed_sq = sq;
            }
            let dv_dx = (uy_copy[row + xe] - uy_copy[row + xw]) * inv_2hx;
            let du_dy = (ux_copy[row_n + x] - ux_copy[row_s + x]) * inv_2hy;
            let omega = dv_dx - du_dy;
            field.vorticity[idx] = omega;
            vort_sq_sum += f64::from(omega) * f64::from(omega);
        }
    }
    let rms_vort = if fluid_cells > 0 {
        (vort_sq_sum / (fluid_cells as f64)).sqrt()
    } else {
        0.0
    };
    Ok((max_speed_sq.sqrt(), rms_vort))
}

/// Flux-conservative donor-cell upwind advection of conserved `(e, m_0..m_7)`,
/// morphogens `(s_0..s_7)`, and protease `L` by fluid velocity `(u_x, u_y)`.
pub fn advect_v4_scalars_upwind(
    field: &mut V4FieldState,
    fluid_cfg: &V4FluidConfig,
    protease_enabled: bool,
    step: TimeStep,
    scratch: &mut V4FluidScratch,
) -> u32 {
    if !fluid_cfg.enabled || (!fluid_cfg.advect_conserved && !fluid_cfg.advect_morphogens) {
        return 0;
    }
    let grid = field.grid();
    let gx = grid.cells_x() as usize;
    let gy = grid.cells_y() as usize;
    let cells = field.cell_count();
    let hx = grid.cell_width();
    let hy = grid.cell_height();
    let dt = step.seconds_per_tick();
    scratch.ensure_size(cells);

    let barrier = field.barrier();
    let ux = field.fluid_ux();
    let uy = field.fluid_uy();
    let mut max_out_rate = 0.0_f64;

    for y in 0..gy {
        let yn = if y + 1 < gy { y + 1 } else { 0 };
        let row = y * gx;
        let row_n = yn * gx;
        for x in 0..gx {
            let idx = row + x;
            let xe = if x + 1 < gx { x + 1 } else { 0 };
            let fluid_c = barrier[idx] <= 0.5;
            scratch.face_u_east[idx] = if fluid_c && barrier[row + xe] <= 0.5 {
                0.5 * (ux[idx] + ux[row + xe])
            } else {
                0.0
            };
            scratch.face_v_north[idx] = if fluid_c && barrier[row_n + x] <= 0.5 {
                0.5 * (uy[idx] + uy[row_n + x])
            } else {
                0.0
            };
        }
    }

    let inv_hx = 1.0 / hx;
    let inv_hy = 1.0 / hy;
    for y in 0..gy {
        let ys = if y > 0 { y - 1 } else { gy - 1 };
        let row = y * gx;
        let row_s = ys * gx;
        for x in 0..gx {
            let idx = row + x;
            if barrier[idx] > 0.5 {
                continue;
            }
            let xw = if x > 0 { x - 1 } else { gx - 1 };
            let ve = f64::from(scratch.face_u_east[idx]);
            let vw = f64::from(scratch.face_u_east[row + xw]);
            let vn = f64::from(scratch.face_v_north[idx]);
            let vs = f64::from(scratch.face_v_north[row_s + x]);
            let out_rate = (ve.max(0.0) + (-vw).max(0.0)) * inv_hx
                + (vn.max(0.0) + (-vs).max(0.0)) * inv_hy;
            if out_rate > max_out_rate {
                max_out_rate = out_rate;
            }
        }
    }

    if max_out_rate * dt <= 1e-12 {
        return 0;
    }

    let substeps = ((max_out_rate * dt) / MAX_UPWIND_COURANT)
        .ceil()
        .clamp(1.0, 32.0) as u32;
    let dt_sub = dt / f64::from(substeps);
    let cx = (dt_sub / hx) as f32;
    let cy = (dt_sub / hy) as f32;

    let advect_plane = |plane: &mut [f32],
                        tmp: &mut [f32],
                        face_e: &[f32],
                        face_n: &[f32],
                        clamp_nonneg: bool| {
        for _ in 0..substeps {
            tmp.copy_from_slice(plane);
            for y in 0..gy {
                let row = y * gx;
                for x in 0..gx {
                    let i_l = row + x;
                    let ve = face_e[i_l];
                    if ve == 0.0 {
                        continue;
                    }
                    let xe = if x + 1 < gx { x + 1 } else { 0 };
                    let i_r = row + xe;
                    let flux = if ve > 0.0 {
                        (ve * cx) * plane[i_l]
                    } else {
                        (ve * cx) * plane[i_r]
                    };
                    tmp[i_l] -= flux;
                    tmp[i_r] += flux;
                }
            }
            for y in 0..gy {
                let yn = if y + 1 < gy { y + 1 } else { 0 };
                let row = y * gx;
                let row_n = yn * gx;
                for x in 0..gx {
                    let i_s = row + x;
                    let vn = face_n[i_s];
                    if vn == 0.0 {
                        continue;
                    }
                    let i_n = row_n + x;
                    let flux = if vn > 0.0 {
                        (vn * cy) * plane[i_s]
                    } else {
                        (vn * cy) * plane[i_n]
                    };
                    tmp[i_s] -= flux;
                    tmp[i_n] += flux;
                }
            }
            if clamp_nonneg {
                for v in tmp.iter_mut() {
                    if *v < 0.0 {
                        *v = 0.0;
                    }
                }
            }
            plane.copy_from_slice(tmp);
        }
    };

    if fluid_cfg.advect_conserved {
        let start = V4_ENERGY_PLANE * cells;
        advect_plane(
            &mut field.data[start..start + cells],
            &mut scratch.plane_tmp,
            &scratch.face_u_east,
            &scratch.face_v_north,
            true,
        );
        for k in 0..V4_MOMENT_COUNT {
            let start = (V4_FIRST_MOMENT_PLANE + k) * cells;
            advect_plane(
                &mut field.data[start..start + cells],
                &mut scratch.plane_tmp,
                &scratch.face_u_east,
                &scratch.face_v_north,
                false,
            );
        }
    }

    if fluid_cfg.advect_morphogens {
        for k in 0..V4_MORPHOGEN_COUNT {
            let start = (V4_FIRST_MORPHOGEN_PLANE + k) * cells;
            advect_plane(
                &mut field.data[start..start + cells],
                &mut scratch.plane_tmp,
                &scratch.face_u_east,
                &scratch.face_v_north,
                true,
            );
        }
        if protease_enabled {
            let start = V4_PROTEASE_PLANE * cells;
            advect_plane(
                &mut field.data[start..start + cells],
                &mut scratch.plane_tmp,
                &scratch.face_u_east,
                &scratch.face_v_north,
                true,
            );
        }
    }

    substeps
}

/// One organism's granted 8-channel uptake packet (`INV-04`).
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct V4GrantPacket {
    /// Granted energy `u >= 0`.
    pub energy: f64,
    /// Granted 8D chemical moment `u * (m_c / e_c)`.
    pub moments: [f64; V4_MOMENT_COUNT],
}

/// Two-pass demand/grant uptake resolution over immutable `observation`, debiting
/// exact proportional energy & moments from `next_field` (`INV-04`, `INV-03`).
pub fn resolve_and_debit_v4_uptake(
    observation: &V4FieldState,
    next_field: &mut V4FieldState,
    positions: &[[f64; 2]],
    requested: &[f64],
    cell_demands_scratch: &mut Vec<f64>,
    grants_out: &mut Vec<V4GrantPacket>,
) -> f64 {
    let cells = observation.cell_count();
    cell_demands_scratch.clear();
    cell_demands_scratch.resize(cells, 0.0);
    grants_out.clear();
    grants_out.resize(positions.len(), V4GrantPacket::default());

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

    let mut total_debited = CompensatedSum::ZERO;
    let obs_e = observation.energy();
    let mut cell_grant_scale = vec![0.0_f64; cells];
    let mut cell_comp = vec![[0.0_f64; V4_MOMENT_COUNT]; cells];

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
        let want_debit = dem.min(avail);
        let before = next_field.data[idx];
        let after = (f64::from(before) - want_debit).max(0.0) as f32;
        let actual_debit = (f64::from(before) - f64::from(after)).max(0.0);
        if actual_debit <= 0.0 {
            continue;
        }
        let inv_e = if avail_obs > 0.0 { 1.0 / avail_obs } else { 0.0 };
        let keep_frac = if avail_next > 0.0 {
            (f64::from(after) / avail_next).clamp(0.0, 1.0)
        } else {
            0.0
        };
        for k in 0..V4_MOMENT_COUNT {
            let m_obs = f64::from(observation.data[(V4_FIRST_MOMENT_PLANE + k) * cells + idx]);
            cell_comp[idx][k] = m_obs * inv_e;
            let slot = (V4_FIRST_MOMENT_PLANE + k) * cells + idx;
            next_field.data[slot] = (f64::from(next_field.data[slot]) * keep_frac) as f32;
        }
        next_field.data[idx] = after;
        cell_grant_scale[idx] = actual_debit / dem;
        total_debited.add(actual_debit);
    }

    for (i, &pos) in positions.iter().enumerate() {
        let req = requested[i];
        if req <= 0.0 || !req.is_finite() {
            continue;
        }
        let (indices, weights) = observation.fluid_cic_weights(pos);
        let mut pkt = V4GrantPacket::default();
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
            for k in 0..V4_MOMENT_COUNT {
                pkt.moments[k] += granted * cell_comp[idx][k];
            }
        }
        grants_out[i] = pkt;
    }

    total_debited.value()
}

/// Cell index containing world position `pos` (wrapped cleanly onto the torus).
#[must_use]
#[inline]
pub fn cell_of_v4_position(field: &V4FieldState, pos: [f64; 2]) -> usize {
    let grid = field.grid();
    let gx = grid.cells_x() as usize;
    let gy = grid.cells_y() as usize;
    let ix = ((pos[0] / grid.cell_width()).floor() as i64).rem_euclid(gx as i64) as usize;
    let iy = ((pos[1] / grid.cell_height()).floor() as i64).rem_euclid(gy as i64) as usize;
    iy * gx + ix
}

/// Advance organism position `pos` by `disp` (or `vel * dt`) with deterministic
/// sub-stepped reflection off solid barrier cells (`B == 1`).
///
/// # Errors
/// [`CoreError::NumericalInvalid`] if coordinates are nonfinite.
pub fn step_v4_position_with_barriers(
    field: &V4FieldState,
    pos: [f64; 2],
    mut vel: [f64; 2],
    dt: f64,
    restitution: f64,
) -> Result<([f64; 2], [f64; 2]), CoreError> {
    let grid = field.grid();
    let max_step = 0.4 * grid.cell_width().min(grid.cell_height());
    let dist = (vel[0] * dt).hypot(vel[1] * dt);
    let substeps = if dist > max_step && max_step > 0.0 {
        (dist / max_step).ceil().min(32.0) as u32
    } else {
        1
    };
    let dt_sub = dt / f64::from(substeps);
    let rest = restitution.clamp(0.0, 1.0);
    let mut cur = grid.wrap_position(pos)?;

    for _ in 0..substeps {
        let try_x = grid.wrap_position([cur[0] + vel[0] * dt_sub, cur[1]])?;
        if field.is_solid(cell_of_v4_position(field, try_x)) {
            vel[0] *= -rest;
        } else {
            cur = try_x;
        }
        let try_y = grid.wrap_position([cur[0], cur[1] + vel[1] * dt_sub])?;
        if field.is_solid(cell_of_v4_position(field, try_y)) {
            vel[1] *= -rest;
        } else {
            cur = try_y;
        }
    }
    Ok((cur, vel))
}

/// Relocate `pos` to the nearest fluid cell center if it lies inside a solid barrier.
///
/// # Errors
/// [`CoreError::NumericalInvalid`] if no fluid cell exists on the grid.
pub fn snap_to_v4_fluid_position(
    field: &V4FieldState,
    pos: [f64; 2],
) -> Result<[f64; 2], CoreError> {
    let grid = field.grid();
    let wrapped = grid.wrap_position(pos)?;
    if !field.is_solid(cell_of_v4_position(field, wrapped)) {
        return Ok(wrapped);
    }
    let gx = grid.cells_x() as usize;
    let gy = grid.cells_y() as usize;
    let ix0 = ((wrapped[0] / grid.cell_width()).floor() as i64).rem_euclid(gx as i64) as usize;
    let iy0 = ((wrapped[1] / grid.cell_height()).floor() as i64).rem_euclid(gy as i64) as usize;
    let max_r = gx.max(gy);
    for r in 1..=max_r {
        let ri = r as isize;
        for dy in -ri..=ri {
            for dx in -ri..=ri {
                if dx.abs() != ri && dy.abs() != ri {
                    continue;
                }
                let nx = (ix0 as isize + dx).rem_euclid(gx as isize) as usize;
                let ny = (iy0 as isize + dy).rem_euclid(gy as isize) as usize;
                if !field.is_solid(ny * gx + nx) {
                    return Ok([
                        (nx as f64 + 0.5) * grid.cell_width(),
                        (ny as f64 + 0.5) * grid.cell_height(),
                    ]);
                }
            }
        }
    }
    Err(CoreError::NumericalInvalid {
        quantity: "v4 environment barriers",
        detail: "entire grid is solid; zero fluid cells available".to_owned(),
    })
}

fn ambient_chemical_direction(mode: &str, xn: f64, yn: f64) -> [f64; V4_MOMENT_COUNT] {
    let mut v = [0.0_f64; V4_MOMENT_COUNT];
    match mode {
        "uniform-axis" => {
            v[0] = 1.0;
            return v;
        }
        "bands" => {
            let a = TAU * yn;
            v[0] = a.cos();
            v[1] = a.sin();
            v[2] = (2.0 * a).cos();
            v[3] = (2.0 * a).sin();
            v[4] = (3.0 * a).cos();
            v[5] = (3.0 * a).sin();
            v[6] = (4.0 * a).cos();
            v[7] = (4.0 * a).sin();
        }
        _ => {
            let ax = TAU * xn;
            let ay = TAU * yn;
            v[0] = ax.cos() * ay.cos();
            v[1] = ax.sin() * ay.cos();
            v[2] = ax.cos() * ay.sin();
            v[3] = ax.sin() * ay.sin();
            v[4] = (2.0 * ax + ay).cos();
            v[5] = (2.0 * ax - ay).sin();
            v[6] = (ax + 2.0 * ay).cos();
            v[7] = (ax - 2.0 * ay).sin();
        }
    }
    let norm = v.iter().map(|x| x * x).sum::<f64>().sqrt();
    if norm > 1e-12 {
        let inv = 1.0 / norm;
        for c in &mut v {
            *c *= inv;
        }
    }
    v
}

fn draw_border(barrier: &mut [f32], gx: usize, gy: usize, thick: usize) {
    for y in 0..gy {
        let on_y = y < thick || y >= gy.saturating_sub(thick);
        let row = y * gx;
        for x in 0..gx {
            if on_y || x < thick || x >= gx.saturating_sub(thick) {
                barrier[row + x] = 1.0;
            }
        }
    }
}

fn draw_grid_chambers(
    barrier: &mut [f32],
    gx: usize,
    gy: usize,
    cols: usize,
    rows: usize,
    thick: usize,
    slit_width: usize,
) {
    let half_t = thick / 2;
    let half_slit = slit_width / 2;
    for c in 1..cols {
        let wx = (c * gx) / cols;
        for r in 0..rows {
            let y0 = (r * gy) / rows;
            let y1 = ((r + 1) * gy) / rows;
            let y_mid = (y0 + y1) / 2;
            for y in y0..y1 {
                if slit_width > 0 && y.abs_diff(y_mid) < half_slit.max(1) {
                    continue;
                }
                for dx in 0..thick {
                    let x = wx.saturating_sub(half_t).saturating_add(dx).min(gx - 1);
                    barrier[y * gx + x] = 1.0;
                }
            }
        }
    }
    for r in 1..rows {
        let wy = (r * gy) / rows;
        for c in 0..cols {
            let x0 = (c * gx) / cols;
            let x1 = ((c + 1) * gx) / cols;
            let x_mid = (x0 + x1) / 2;
            for x in x0..x1 {
                if slit_width > 0 && x.abs_diff(x_mid) < half_slit.max(1) {
                    continue;
                }
                for dy in 0..thick {
                    let y = wy.saturating_sub(half_t).saturating_add(dy).min(gy - 1);
                    barrier[y * gx + x] = 1.0;
                }
            }
        }
    }
}

#[expect(
    clippy::too_many_arguments,
    reason = "procedural seeded maze rasterizer takes grid geometry and seed directly"
)]
fn draw_seeded_maze(
    barrier: &mut [f32],
    gx: usize,
    gy: usize,
    cols: usize,
    rows: usize,
    thick: usize,
    braid_fraction: f64,
    world_seed: u64,
) {
    let rng = SemanticRng::new(world_seed);
    let rooms = cols * rows;
    let mut east_open = vec![false; rooms];
    let mut north_open = vec![false; rooms];
    let mut visited = vec![false; rooms];
    let mut stack = Vec::with_capacity(rooms);
    visited[0] = true;
    stack.push((0_usize, 0_usize));

    let lane = Lane::new(0, LaneKind::Position, 0).unwrap_or_else(|_| unreachable!());
    let mut draw_ordinal = 0_u64;
    let mut next_u64 = || -> u64 {
        let addr = Address {
            stream: Stream::SourcePlacement,
            entity: V4_MAZE_ENTITY_ID,
            ordinal: 0,
            lane,
            draw: draw_ordinal,
        };
        draw_ordinal += 1;
        rng.block(addr)[0]
    };

    while let Some(&(cx, cy)) = stack.last() {
        let mut neighbors = [(0_usize, 0_usize, 0_u8); 4];
        let mut count = 0_usize;
        if cx + 1 < cols && !visited[cy * cols + (cx + 1)] {
            neighbors[count] = (cx + 1, cy, 0);
            count += 1;
        }
        if cx > 0 && !visited[cy * cols + (cx - 1)] {
            neighbors[count] = (cx - 1, cy, 1);
            count += 1;
        }
        if cy + 1 < rows && !visited[(cy + 1) * cols + cx] {
            neighbors[count] = (cx, cy + 1, 2);
            count += 1;
        }
        if cy > 0 && !visited[(cy - 1) * cols + cx] {
            neighbors[count] = (cx, cy - 1, 3);
            count += 1;
        }
        if count == 0 {
            stack.pop();
            continue;
        }
        let pick = (next_u64() as usize) % count;
        let (nx, ny, dir) = neighbors[pick];
        match dir {
            0 => east_open[cy * cols + cx] = true,
            1 => east_open[ny * cols + nx] = true,
            2 => north_open[cy * cols + cx] = true,
            _ => north_open[ny * cols + nx] = true,
        }
        visited[ny * cols + nx] = true;
        stack.push((nx, ny));
    }

    if braid_fraction > 0.0 {
        for r in 0..rows {
            for c in 0..cols {
                let idx = r * cols + c;
                if c + 1 < cols && !east_open[idx] && half_open_unit(next_u64()) < braid_fraction {
                    east_open[idx] = true;
                }
                if r + 1 < rows && !north_open[idx] && half_open_unit(next_u64()) < braid_fraction {
                    north_open[idx] = true;
                }
            }
        }
    }

    let half_t = thick / 2;
    for r in 0..rows {
        let y0 = (r * gy) / rows;
        let y1 = ((r + 1) * gy) / rows;
        for c in 0..(cols - 1) {
            if east_open[r * cols + c] {
                continue;
            }
            let wx = ((c + 1) * gx) / cols;
            for y in y0..y1 {
                for dx in 0..thick {
                    let x = wx.saturating_sub(half_t).saturating_add(dx).min(gx - 1);
                    barrier[y * gx + x] = 1.0;
                }
            }
        }
    }
    for r in 0..(rows - 1) {
        let wy = ((r + 1) * gy) / rows;
        for c in 0..cols {
            if north_open[r * cols + c] {
                continue;
            }
            let x0 = (c * gx) / cols;
            let x1 = ((c + 1) * gx) / cols;
            for x in x0..x1 {
                for dy in 0..thick {
                    let y = wy.saturating_sub(half_t).saturating_add(dy).min(gy - 1);
                    barrier[y * gx + x] = 1.0;
                }
            }
        }
    }
}
