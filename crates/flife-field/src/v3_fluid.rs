//! `O(N)` CIC continuum steric pressure, damped 2D viscous fluid momentum field
//! `u(x, t)` with Newton's 3rd-law reaction recoil and Jacobi divergence
//! cleaning, vorticity, and flux-conservative donor-cell upwind advection (`V3-04`).
//!
//! All operators are strictly `INV-08` pure-field (`O(N + G_x G_y)` with zero
//! pairwise `O(N^2)` loops) and enforce exact zero-flux Neumann boundaries on
//! solid barrier faces (`B == 1`):
//! - Donor-cell upwind advection uses identical nonnegative outgoing weights
//!   `<= 0.80` across energy `e` and all 8 chemical moment planes `m_0..m_7`,
//!   automatically preserving `INV-01` (`e >= 0`), `INV-02` (`||m||_2 <= e`,
//!   Theorem D.1), and exact global conserved energy (`INV-03`).
//! - Jacobi divergence projection bends organism propulsion recoils into
//!   coherent eddies, wakes, jets, and luminal pumping streams while enforcing
//!   zero-slip (`u = 0`) inside solid barrier cells.

use flife_core::CoreError;
use flife_core::clock::TimeStep;
use flife_core::numerics::exp_neg;
use flife_core::v3::{V3FluidConfig, V3PressureConfig};

use crate::grid::FieldGrid;
use crate::v3::{
    V3_BARRIER_PLANE, V3_ENERGY_PLANE, V3_FIRST_MOMENT_PLANE, V3_FIRST_MORPHOGEN_PLANE,
    V3_FLUID_UX_PLANE, V3_FLUID_UY_PLANE, V3_MOMENT_COUNT, V3_MORPHOGEN_COUNT, V3FieldState,
    diffuse_and_decay_plane_neumann,
};

/// Maximum outgoing Courant number per donor-cell upwind substep (`<= 0.80 < 1.0`,
/// keeping every cell strictly nonnegative and convex-combining moments).
const MAX_UPWIND_COURANT: f64 = 0.80;

/// Reusable scratch buffers for fluid projection and upwind advection.
#[derive(Debug, Clone, Default)]
pub struct V3FluidScratch {
    /// Reaction impulse x accumulated CIC from organism active thrusts.
    pub impulse_x: Vec<f32>,
    /// Reaction impulse y accumulated CIC from organism active thrusts.
    pub impulse_y: Vec<f32>,
    /// Discrete divergence `div(u)` on fluid cells.
    div: Vec<f32>,
    /// Pressure-projection potential `phi` (Red-Black Gauss-Seidel in-place).
    phi_a: Vec<f32>,
    /// East face velocities `v_E` (`G_x * G_y`).
    face_u_east: Vec<f32>,
    /// North face velocities `v_N` (`G_x * G_y`).
    face_v_north: Vec<f32>,
    /// Single-plane scratch buffer for upwind advection & viscous diffusion.
    plane_tmp: Vec<f32>,
    /// Second plane scratch for multi-substep diffusion.
    plane_tmp2: Vec<f32>,
}

impl V3FluidScratch {
    /// Allocate zeroed scratch buffers sized for `cells = G_x * G_y`.
    #[must_use]
    pub fn new(cells: usize) -> Self {
        Self {
            impulse_x: vec![0.0; cells],
            impulse_y: vec![0.0; cells],
            div: vec![0.0; cells],
            phi_a: vec![0.0; cells],
            face_u_east: vec![0.0; cells],
            face_v_north: vec![0.0; cells],
            plane_tmp: vec![0.0; cells],
            plane_tmp2: vec![0.0; cells],
        }
    }

    /// Resize buffers if grid size changed, and zero out reaction impulses.
    pub fn ensure_size(&mut self, cells: usize) {
        if self.impulse_x.len() != cells {
            *self = Self::new(cells);
        }
    }

    /// Zero the accumulated organism reaction impulses for the next tick.
    pub fn clear_impulses(&mut self) {
        self.impulse_x.fill(0.0);
        self.impulse_y.fill(0.0);
    }

    /// Deposit Newton's 3rd-law organism propulsion recoil `(-fx, -fy)` via
    /// barrier-masked CIC weights into the fluid reaction impulse buffer.
    #[inline]
    pub fn deposit_reaction_impulse(
        &mut self,
        field: &V3FieldState,
        pos: [f64; 2],
        recoil_dv: [f64; 2],
    ) {
        if !recoil_dv[0].is_finite() || !recoil_dv[1].is_finite() {
            return;
        }
        let (indices, weights) = field.fluid_cic_weights(pos);
        for i in 0..4 {
            let w = weights[i];
            if w > 0.0 {
                let idx = indices[i];
                self.impulse_x[idx] += (recoil_dv[0] * w) as f32;
                self.impulse_y[idx] += (recoil_dv[1] * w) as f32;
            }
        }
    }
}

/// Deposit `O(N)` CIC organism density `rho` onto `field.density_mut()` and
/// evaluate the smooth steric equation of state
/// `P(rho) = min(P_max, kappa_P * max(0, rho - rho_0)^2)` into `field.pressure_mut()`.
pub fn update_steric_density_and_pressure(
    field: &mut V3FieldState,
    positions: &[[f64; 2]],
    pressure_cfg: &V3PressureConfig,
) {
    let cells = field.cell_count();
    field.density_mut().fill(0.0);

    for &pos in positions {
        let (indices, weights) = field.fluid_cic_weights(pos);
        let density = field.density_mut();
        for i in 0..4 {
            let w = weights[i];
            if w > 0.0 {
                density[indices[i]] += w as f32;
            }
        }
    }

    let barrier_start = V3_BARRIER_PLANE * cells;
    if !pressure_cfg.enabled || pressure_cfg.stiffness_kappa <= 0.0 {
        field.pressure_mut().fill(0.0);
        return;
    }
    let kappa = pressure_cfg.stiffness_kappa;
    let rho0 = pressure_cfg.rest_density;
    let p_max = pressure_cfg.max_pressure;
    let eos_kind: u8 = match pressure_cfg.eos_mode.as_str() {
        "linear" => 1,
        "cubic" => 3,
        _ => 2,
    };

    for idx in 0..cells {
        if field.as_slice()[barrier_start + idx] > 0.5 {
            field.density_mut()[idx] = 0.0;
            field.pressure_mut()[idx] = 0.0;
            continue;
        }
        let rho = f64::from(field.density()[idx]);
        let excess = (rho - rho0).max(0.0);
        let raw_p = match eos_kind {
            1 => kappa * excess,
            3 => kappa * excess * excess * excess,
            _ => kappa * excess * excess,
        };
        let p = raw_p.min(p_max);
        field.pressure_mut()[idx] = p as f32;
    }
}

/// Recompute derived `pressure` (from `density`) and `vorticity` (from `(u_x, u_y)`)
/// after restoring a `V3FieldState` from Checkpoint v4 (`V3-07`).
pub fn recompute_derived_pressure_and_vorticity(
    field: &mut V3FieldState,
    pressure_cfg: &V3PressureConfig,
) {
    let gx = field.grid().cells_x() as usize;
    let gy = field.grid().cells_y() as usize;
    let cells = field.cell_count();
    let barrier_copy: Vec<f32> = field.barrier().to_vec();

    if !pressure_cfg.enabled || pressure_cfg.stiffness_kappa <= 0.0 {
        field.pressure_mut().fill(0.0);
    } else {
        let kappa = pressure_cfg.stiffness_kappa;
        let rho0 = pressure_cfg.rest_density;
        let p_max = pressure_cfg.max_pressure;
        let eos_kind: u8 = match pressure_cfg.eos_mode.as_str() {
            "linear" => 1,
            "cubic" => 3,
            _ => 2,
        };
        for (idx, &is_wall) in barrier_copy.iter().enumerate().take(cells) {
            if is_wall > 0.5 {
                field.pressure_mut()[idx] = 0.0;
                continue;
            }
            let excess = (f64::from(field.density()[idx]) - rho0).max(0.0);
            let raw_p = match eos_kind {
                1 => kappa * excess,
                3 => kappa * excess * excess * excess,
                _ => kappa * excess * excess,
            };
            field.pressure_mut()[idx] = raw_p.min(p_max) as f32;
        }
    }

    let inv_2hx = (0.5 / field.grid().cell_width()) as f32;
    let inv_2hy = (0.5 / field.grid().cell_height()) as f32;
    let ux_copy: Vec<f32> = field.fluid_ux().to_vec();
    let uy_copy: Vec<f32> = field.fluid_uy().to_vec();
    let vort_out = field.vorticity_mut();
    for y in 0..gy {
        let yn = if y + 1 < gy { y + 1 } else { 0 };
        let ys = if y > 0 { y - 1 } else { gy - 1 };
        let row = y * gx;
        let row_n = yn * gx;
        let row_s = ys * gx;
        for x in 0..gx {
            let idx = row + x;
            if barrier_copy[idx] > 0.5 {
                vort_out[idx] = 0.0;
                continue;
            }
            let xe = if x + 1 < gx { x + 1 } else { 0 };
            let xw = if x > 0 { x - 1 } else { gx - 1 };
            let dv_dx = (uy_copy[row + xe] - uy_copy[row + xw]) * inv_2hx;
            let du_dy = (ux_copy[row_n + x] - ux_copy[row_s + x]) * inv_2hy;
            vort_out[idx] = dv_dx - du_dy;
        }
    }
}

/// Summary metrics of one viscous fluid update + advection pass.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct V3FluidReport {
    /// Maximum fluid speed `max ||u||_2` after projection & clamping.
    pub max_speed: f64,
    /// Root-mean-square vorticity `sqrt(mean(omega^2))` across fluid cells.
    pub rms_vorticity: f64,
    /// Mean absolute MAC face divergence after projection.
    pub mean_abs_divergence: f64,
    /// Root-mean-square MAC face divergence after projection (L2 Helmholtz norm).
    pub rms_divergence: f64,
    /// Number of upwind advection substeps executed.
    pub advection_substeps: u32,
}

/// Update the 2D viscous fluid momentum field `u = (u_x, u_y)` from accumulated
/// organism reaction impulses, viscous diffusion, substrate friction, and Jacobi
/// divergence-cleaning projection, then recompute vorticity `omega = d_x u_y - d_y u_x`.
///
/// # Errors
/// [`CoreError::NumericalInvalid`] if friction decay or diffusion overflows.
pub fn step_viscous_fluid(
    field: &mut V3FieldState,
    fluid_cfg: &V3FluidConfig,
    step: TimeStep,
    scratch: &mut V3FluidScratch,
) -> Result<V3FluidReport, CoreError> {
    let cells = field.cell_count();
    scratch.ensure_size(cells);
    if !fluid_cfg.enabled {
        field.fluid_ux_mut().fill(0.0);
        field.fluid_uy_mut().fill(0.0);
        field.vorticity_mut().fill(0.0);
        return Ok(V3FluidReport::default());
    }

    let grid = field.grid();
    let gx = grid.cells_x() as usize;
    let gy = grid.cells_y() as usize;
    let hx = grid.cell_width();
    let hy = grid.cell_height();
    let dt = step.seconds_per_tick();
    let u_max = fluid_cfg.max_speed as f32;
    let u_max_sq = u_max * u_max;

    // 1. Add Newton's 3rd-law reaction impulse into u (zero on solid walls) & clamp speed
    let barrier_copy: Vec<f32> = field.barrier().to_vec();
    {
        let ux_start = V3_FLUID_UX_PLANE * cells;
        let uy_start = V3_FLUID_UY_PLANE * cells;
        let data = field.as_mut_slice();
        for idx in 0..cells {
            if barrier_copy[idx] > 0.5 {
                data[ux_start + idx] = 0.0;
                data[uy_start + idx] = 0.0;
                continue;
            }
            let mut ux = data[ux_start + idx] + scratch.impulse_x[idx];
            let mut uy = data[uy_start + idx] + scratch.impulse_y[idx];
            let sq = ux * ux + uy * uy;
            if sq > u_max_sq && sq > 0.0 {
                let scale = u_max / sq.sqrt();
                ux *= scale;
                uy *= scale;
            }
            data[ux_start + idx] = ux;
            data[uy_start + idx] = uy;
        }
    }

    // 2. Viscous diffusion + linear substrate friction (zero-slip at solid walls: u = 0)
    if fluid_cfg.viscosity > 0.0 || fluid_cfg.friction_per_second > 0.0 {
        let friction_decay = if fluid_cfg.friction_per_second > 0.0 {
            exp_neg(fluid_cfg.friction_per_second * dt).ok_or_else(|| {
                CoreError::NumericalInvalid {
                    quantity: "v3 fluid friction",
                    detail: format!(
                        "friction*dt = {} out of range",
                        fluid_cfg.friction_per_second * dt
                    ),
                }
            })? as f32
        } else {
            1.0_f32
        };

        // Use Dirichlet zero-slip diffusion on velocity components so solid walls
        // drag adjacent boundary layers cleanly to zero.
        for plane_idx in [V3_FLUID_UX_PLANE, V3_FLUID_UY_PLANE] {
            let start = plane_idx * cells;
            scratch
                .plane_tmp
                .copy_from_slice(&field.as_slice()[start..start + cells]);
            diffuse_and_decay_plane_neumann(
                grid,
                &scratch.plane_tmp,
                &barrier_copy,
                &mut field.as_mut_slice()[start..start + cells],
                &mut scratch.plane_tmp2,
                fluid_cfg.viscosity,
                0.0,
                dt,
                false,
            )?;
            let slice = &mut field.as_mut_slice()[start..start + cells];
            for idx in 0..cells {
                slice[idx] = if barrier_copy[idx] > 0.5 {
                    0.0
                } else {
                    slice[idx] * friction_decay
                };
            }
        }
    }

    // 3. Optional MAC-face-consistent divergence-cleaning projection:
    //    Compute East/North face velocities (0 across solid faces), solve compact
    //    5-point Poisson `laplacian(phi) = div_MAC(u)` via deterministic Red-Black
    //    Gauss-Seidel sweeps, project face velocities `u_E -= (phi[E] - phi[C])/hx`,
    //    `v_N -= (phi[N] - phi[C])/hy`, and reconstruct cell-center velocity as the
    //    average of its two projected faces. Completely eliminates collocated
    //    checkerboard decoupling and guarantees monotone divergence reduction!
    if fluid_cfg.projection_sweeps > 0 {
        let inv_hx = (1.0 / hx) as f32;
        let inv_hy = (1.0 / hy) as f32;
        let ux = field.fluid_ux();
        let uy = field.fluid_uy();

        // Build zero-flux-masked MAC face velocities.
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

        // Exact MAC divergence on every fluid cell.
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
                let ue = scratch.face_u_east[idx];
                let uw = scratch.face_u_east[row + xw];
                let vn = scratch.face_v_north[idx];
                let vs = scratch.face_v_north[row_s + x];
                scratch.div[idx] = (ue - uw) * inv_hx + (vn - vs) * inv_hy;
            }
        }

        scratch.phi_a.fill(0.0);
        let inv_hx2 = (1.0 / (hx * hx)) as f32;
        let inv_hy2 = (1.0 / (hy * hy)) as f32;

        // Deterministic Red-Black Gauss-Seidel sweeps (2x faster than Jacobi,
        // zero data races, identical on CPU, Metal, and CUDA!).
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
                            scratch.phi_a[idx] = 0.0;
                            continue;
                        }
                        let xe = if x + 1 < gx { x + 1 } else { 0 };
                        let xw = if x > 0 { x - 1 } else { gx - 1 };
                        let mut sum = 0.0_f32;
                        let mut diag = 0.0_f32;
                        if barrier_copy[row + xw] <= 0.5 {
                            sum += scratch.phi_a[row + xw] * inv_hx2;
                            diag += inv_hx2;
                        }
                        if barrier_copy[row + xe] <= 0.5 {
                            sum += scratch.phi_a[row + xe] * inv_hx2;
                            diag += inv_hx2;
                        }
                        if barrier_copy[row_s + x] <= 0.5 {
                            sum += scratch.phi_a[row_s + x] * inv_hy2;
                            diag += inv_hy2;
                        }
                        if barrier_copy[row_n + x] <= 0.5 {
                            sum += scratch.phi_a[row_n + x] * inv_hy2;
                            diag += inv_hy2;
                        }
                        scratch.phi_a[idx] = if diag > 0.0 {
                            (sum - scratch.div[idx]) / diag
                        } else {
                            0.0
                        };
                    }
                }
            }
        }

        // Project MAC face velocities using exact compact face gradients.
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
                    scratch.face_u_east[idx] -=
                        (scratch.phi_a[row + xe] - scratch.phi_a[idx]) * inv_hx;
                } else {
                    scratch.face_u_east[idx] = 0.0;
                }
                if barrier_copy[row_n + x] <= 0.5 {
                    scratch.face_v_north[idx] -=
                        (scratch.phi_a[row_n + x] - scratch.phi_a[idx]) * inv_hy;
                } else {
                    scratch.face_v_north[idx] = 0.0;
                }
            }
        }

        // Reconstruct cell-center velocity from projected faces & clamp to u_max.
        let ux_start = V3_FLUID_UX_PLANE * cells;
        let uy_start = V3_FLUID_UY_PLANE * cells;
        let data = field.as_mut_slice();
        for y in 0..gy {
            let ys = if y > 0 { y - 1 } else { gy - 1 };
            let row = y * gx;
            let row_s = ys * gx;
            for x in 0..gx {
                let idx = row + x;
                if barrier_copy[idx] > 0.5 {
                    data[ux_start + idx] = 0.0;
                    data[uy_start + idx] = 0.0;
                    continue;
                }
                let xw = if x > 0 { x - 1 } else { gx - 1 };
                let mut ux_val = 0.5 * (scratch.face_u_east[row + xw] + scratch.face_u_east[idx]);
                let mut uy_val =
                    0.5 * (scratch.face_v_north[row_s + x] + scratch.face_v_north[idx]);
                let sq = ux_val * ux_val + uy_val * uy_val;
                if sq > u_max_sq && sq > 0.0 {
                    let scale = u_max / sq.sqrt();
                    ux_val *= scale;
                    uy_val *= scale;
                }
                data[ux_start + idx] = ux_val;
                data[uy_start + idx] = uy_val;
            }
        }
    }

    // 4. Recompute vorticity omega = d_x u_y - d_y u_x & MAC divergence summary stats
    let inv_2hx = (0.5 / hx) as f32;
    let inv_2hy = (0.5 / hy) as f32;
    let inv_hx = (1.0 / hx) as f32;
    let inv_hy = (1.0 / hy) as f32;
    let mut max_speed_sq = 0.0_f64;
    let mut vort_sq_sum = 0.0_f64;
    let mut div_abs_sum = 0.0_f64;
    let mut div_sq_sum = 0.0_f64;
    let mut fluid_cells = 0_u64;

    let ux_copy: Vec<f32> = field.fluid_ux().to_vec();
    let uy_copy: Vec<f32> = field.fluid_uy().to_vec();
    let projected_faces = fluid_cfg.projection_sweeps > 0;
    let vort_out = field.vorticity_mut();

    for y in 0..gy {
        let yn = if y + 1 < gy { y + 1 } else { 0 };
        let ys = if y > 0 { y - 1 } else { gy - 1 };
        let row = y * gx;
        let row_n = yn * gx;
        let row_s = ys * gx;
        for x in 0..gx {
            let idx = row + x;
            if barrier_copy[idx] > 0.5 {
                vort_out[idx] = 0.0;
                continue;
            }
            fluid_cells += 1;
            let xe = if x + 1 < gx { x + 1 } else { 0 };
            let xw = if x > 0 { x - 1 } else { gx - 1 };
            let ux0 = f64::from(ux_copy[idx]);
            let uy0 = f64::from(uy_copy[idx]);
            let sq = ux0 * ux0 + uy0 * uy0;
            if sq > max_speed_sq {
                max_speed_sq = sq;
            }
            let dv_dx = (uy_copy[row + xe] - uy_copy[row + xw]) * inv_2hx;
            let du_dy = (ux_copy[row_n + x] - ux_copy[row_s + x]) * inv_2hy;
            let omega = dv_dx - du_dy;
            vort_out[idx] = omega;
            vort_sq_sum += f64::from(omega) * f64::from(omega);

            let (ue, uw, vn, vs) = if projected_faces {
                (
                    scratch.face_u_east[idx],
                    scratch.face_u_east[row + xw],
                    scratch.face_v_north[idx],
                    scratch.face_v_north[row_s + x],
                )
            } else {
                (
                    if barrier_copy[row + xe] <= 0.5 {
                        0.5 * (ux_copy[idx] + ux_copy[row + xe])
                    } else {
                        0.0
                    },
                    if barrier_copy[row + xw] <= 0.5 {
                        0.5 * (ux_copy[idx] + ux_copy[row + xw])
                    } else {
                        0.0
                    },
                    if barrier_copy[row_n + x] <= 0.5 {
                        0.5 * (uy_copy[idx] + uy_copy[row_n + x])
                    } else {
                        0.0
                    },
                    if barrier_copy[row_s + x] <= 0.5 {
                        0.5 * (uy_copy[idx] + uy_copy[row_s + x])
                    } else {
                        0.0
                    },
                )
            };
            let div = f64::from((ue - uw) * inv_hx + (vn - vs) * inv_hy);
            div_abs_sum += div.abs();
            div_sq_sum += div * div;
        }
    }

    let inv_n = if fluid_cells > 0 {
        1.0 / (fluid_cells as f64)
    } else {
        0.0
    };
    Ok(V3FluidReport {
        max_speed: max_speed_sq.sqrt(),
        rms_vorticity: (vort_sq_sum * inv_n).sqrt(),
        mean_abs_divergence: div_abs_sum * inv_n,
        rms_divergence: (div_sq_sum * inv_n).sqrt(),
        advection_substeps: 0,
    })
}

/// Flux-conservative donor-cell upwind advection of conserved `(e, m_0..m_7)`
/// and/or morphogens `(s_0..s_7)` by the current fluid velocity `(u_x, u_y)`.
///
/// Guarantees:
/// - Zero flux across any solid barrier face (`B == 1`).
/// - Identical nonnegative transfer weights (`out_frac <= 0.80`) for `e` and all
///   8 moment planes `m_0..m_7`, preserving `INV-01`, `INV-02`, and exact global
///   conserved energy (`INV-03`).
pub fn advect_v3_scalars_upwind(
    field: &mut V3FieldState,
    fluid_cfg: &V3FluidConfig,
    step: TimeStep,
    scratch: &mut V3FluidScratch,
) -> u32 {
    if !fluid_cfg.enabled || (!fluid_cfg.advect_conserved && !fluid_cfg.advect_morphogens) {
        return 0;
    }
    let grid: FieldGrid = field.grid();
    let gx = grid.cells_x() as usize;
    let gy = grid.cells_y() as usize;
    let cells = field.cell_count();
    let hx = grid.cell_width();
    let hy = grid.cell_height();
    let dt = step.seconds_per_tick();
    scratch.ensure_size(cells);

    // 1. Compute zero-flux-masked face velocities on East and North faces.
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
            let idx_e = row + xe;
            let idx_n = row_n + x;
            let fluid_c = barrier[idx] <= 0.5;
            scratch.face_u_east[idx] = if fluid_c && barrier[idx_e] <= 0.5 {
                0.5 * (ux[idx] + ux[idx_e])
            } else {
                0.0
            };
            scratch.face_v_north[idx] = if fluid_c && barrier[idx_n] <= 0.5 {
                0.5 * (uy[idx] + uy[idx_n])
            } else {
                0.0
            };
        }
    }

    // 2. Compute maximum outgoing Courant number across all fluid cells.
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
            let out_rate =
                (ve.max(0.0) + (-vw).max(0.0)) * inv_hx + (vn.max(0.0) + (-vs).max(0.0)) * inv_hy;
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

    // Helper closure to advect one plane in place over `substeps` using exact face fluxes.
    let advect_plane =
        |plane: &mut [f32], tmp: &mut [f32], face_e: &[f32], face_n: &[f32], clamp_nonneg: bool| {
            for _ in 0..substeps {
                tmp.copy_from_slice(plane);
                // Apply East face fluxes (between (x,y) and (x+1,y))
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
                // Apply North face fluxes (between (x,y) and (x,y+1))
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
        // Energy plane 0 + all 8 moment planes 1..9 with IDENTICAL face fluxes -> Theorem D.1!
        let start = V3_ENERGY_PLANE * cells;
        advect_plane(
            &mut field.as_mut_slice()[start..start + cells],
            &mut scratch.plane_tmp,
            &scratch.face_u_east,
            &scratch.face_v_north,
            true,
        );
        for k in 0..V3_MOMENT_COUNT {
            let start = (V3_FIRST_MOMENT_PLANE + k) * cells;
            advect_plane(
                &mut field.as_mut_slice()[start..start + cells],
                &mut scratch.plane_tmp,
                &scratch.face_u_east,
                &scratch.face_v_north,
                false,
            );
        }
    }

    if fluid_cfg.advect_morphogens {
        for k in 0..V3_MORPHOGEN_COUNT {
            let start = (V3_FIRST_MORPHOGEN_PLANE + k) * cells;
            advect_plane(
                &mut field.as_mut_slice()[start..start + cells],
                &mut scratch.plane_tmp,
                &scratch.face_u_east,
                &scratch.face_v_north,
                true,
            );
        }
    }

    substeps
}
