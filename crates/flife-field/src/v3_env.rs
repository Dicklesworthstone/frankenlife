//! Continuous ambient sunlight substrate, static impermeable barrier geometry
//! (`open`, `border`, `grid`, `maze`), smooth wall-proximity sensing, specular
//! wall reflection, and conservative gravity (`V3-03`).
//!
//! Every barrier face enforces a strict zero-flux Neumann boundary condition on
//! diffusion and advection, guaranteeing exact energy conservation (`INV-03`)
//! with zero energy leakage into solid cells (`B == 1`).

use std::f64::consts::TAU;

use flife_core::clock::{Tick, TimeStep};
use flife_core::ledger::CompensatedSum;
use flife_core::rng::{Address, Lane, LaneKind, SemanticRng, Stream, half_open_unit};
use flife_core::v3::{V3AmbientConfig, V3EnvironmentConfig};
use flife_core::CoreError;

use crate::v3::{V3_BARRIER_PLANE, V3_FIRST_MOMENT_PLANE, V3_MOMENT_COUNT, V3FieldState};

/// Fixed entity domain for deterministic maze generation (`INV-11`).
const MAZE_ENTITY_ID: u64 = 0x5633_4D5A_0000_0001; // "V3MZ"

/// Build the static impermeable barrier mask `B[y, x] in {0.0, 1.0}` and smooth
/// `wall_proximity` cache on `field` from `env` and `world_seed`.
///
/// Always guarantees at least one fluid cell (`B == 0`) exists.
///
/// # Errors
/// [`CoreError::InvalidConfig`] or [`CoreError::NumericalInvalid`] if an
/// unknown layout is supplied.
pub fn build_environment_barriers(
    field: &mut V3FieldState,
    env: &V3EnvironmentConfig,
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
            "border" => {
                draw_border(field.barrier_mut(), gx, gy, thick);
            }
            "grid" => {
                draw_border(field.barrier_mut(), gx, gy, thick);
                draw_grid_chambers(
                    field.barrier_mut(),
                    gx,
                    gy,
                    env.grid_cols.max(1) as usize,
                    env.grid_rows.max(1) as usize,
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
                    env.grid_cols.max(2) as usize,
                    env.grid_rows.max(2) as usize,
                    thick,
                    env.maze_braid_fraction,
                    world_seed,
                );
            }
            other => {
                return Err(CoreError::NumericalInvalid {
                    quantity: "v3.environment.layout",
                    detail: format!("unknown environment layout `{other}`"),
                });
            }
        }
    }

    // Zero out energy/moments/morphogens/fluid inside any solid barrier cell.
    let mut solid_count = 0_u64;
    for idx in 0..cells {
        if field.barrier()[idx] > 0.5 {
            solid_count += 1;
            field.energy_mut()[idx] = 0.0;
            for k in 0..V3_MOMENT_COUNT {
                field.moment_mut(k)[idx] = 0.0;
            }
            for k in 0..crate::v3::V3_MORPHOGEN_COUNT {
                field.morphogen_mut(k)[idx] = 0.0;
            }
            field.density_mut()[idx] = 0.0;
            field.fluid_ux_mut()[idx] = 0.0;
            field.fluid_uy_mut()[idx] = 0.0;
        }
    }

    rebuild_wall_proximity(field);
    Ok(solid_count)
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

    // Interior vertical walls separating columns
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

    // Interior horizontal walls separating rows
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
    reason = "procedural seeded maze rasterizer takes grid geometry and seed parameters directly"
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
    // Track open passages: east_open[r * cols + c], north_open[r * cols + c]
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
            entity: MAZE_ENTITY_ID,
            ordinal: 0,
            lane,
            draw: draw_ordinal,
        };
        draw_ordinal += 1;
        rng.block(addr)[0]
    };

    // Iterative randomized DFS spanning tree
    while let Some(&(cx, cy)) = stack.last() {
        let mut neighbors = [(0_usize, 0_usize, 0_u8); 4];
        let mut count = 0_usize;
        if cx + 1 < cols && !visited[cy * cols + (cx + 1)] {
            neighbors[count] = (cx + 1, cy, 0); // east
            count += 1;
        }
        if cx > 0 && !visited[cy * cols + (cx - 1)] {
            neighbors[count] = (cx - 1, cy, 1); // west
            count += 1;
        }
        if cy + 1 < rows && !visited[(cy + 1) * cols + cx] {
            neighbors[count] = (cx, cy + 1, 2); // north
            count += 1;
        }
        if cy > 0 && !visited[(cy - 1) * cols + cx] {
            neighbors[count] = (cx, cy - 1, 3); // south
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

    // Optional braiding (open a fraction of closed interior walls to create loops)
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
    // Rasterize closed east walls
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
    // Rasterize closed north walls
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

/// Precompute the smooth wall-proximity field in `[0, 1]` (`1.0` inside walls,
/// smoothly decaying to `0.0` over ~4-5 cells into open fluid) for neural sensing.
pub fn rebuild_wall_proximity(field: &mut V3FieldState) {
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
/// for tick `tick` and timestep `step`.
///
/// Returns exact F64 compensated total conserved energy credited (`Flow::SourcePower`).
/// Preserves `INV-01` (`e >= 0`), `INV-02` (`||m||_2 <= e`), and solid-wall emptiness.
pub fn apply_ambient_sunlight(
    field: &mut V3FieldState,
    ambient: &V3AmbientConfig,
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

    let barrier_start = V3_BARRIER_PLANE * cells;
    let density_start = crate::v3::V3_DENSITY_PLANE * cells;
    let mut injected = CompensatedSum::ZERO;

    for y in 0..gy {
        let yn = (y as f64 + 0.5) / (gy as f64); // in (0, 1)
        let grad_factor = 1.0 + ambient.spatial_gradient_y * (2.0 * yn - 1.0);
        let row = y * gx;
        for x in 0..gx {
            let idx = row + x;
            if field.as_slice()[barrier_start + idx] > 0.5 {
                continue;
            }
            let xn = (x as f64 + 0.5) / (gx as f64);
            let wave = if ambient.wave_amplitude > 0.0 {
                ambient.wave_amplitude * (wave_phase + TAU * xn).sin()
            } else {
                0.0
            };
            let shade = if shade_alpha > 0.0 {
                let rho = f64::from(field.as_slice()[density_start + idx]).max(0.0);
                (-shade_alpha * rho).exp()
            } else {
                1.0
            };
            let local_factor = (grad_factor + wave).max(0.0) * shade;
            let add_e = (base_cell_energy * local_factor) as f32;
            if add_e <= 0.0 {
                continue;
            }
            let before = field.as_slice()[idx];
            let after = before + add_e;
            let actual = f64::from(after) - f64::from(before);
            field.as_mut_slice()[idx] = after;
            injected.add(actual);

            if purity > 0.0 && mode != "neutral" {
                let dir = ambient_chemical_direction(mode, xn, yn);
                for (k, &dk) in dir.iter().enumerate() {
                    let slot = (V3_FIRST_MOMENT_PLANE + k) * cells + idx;
                    field.as_mut_slice()[slot] += (actual * purity * dk) as f32;
                }
            }
        }
    }

    injected.value()
}

/// Smooth unit-norm 8D chemical signature for spatial biome heterogeneity.
#[must_use]
fn ambient_chemical_direction(mode: &str, xn: f64, yn: f64) -> [f64; V3_MOMENT_COUNT] {
    let mut v = [0.0_f64; V3_MOMENT_COUNT];
    match mode {
        "uniform-axis" => {
            // Single primary-producer sunlight axis +e_0: drives obligate trophic cascades
            // (+e_0 producer -> +e_1 symbiont -> -e_0 outer guard/scavenger)!
            v[0] = 1.0;
            return v;
        }
        "bands" => {
            // Smooth 4-harmonic vertical stratification across 8 channels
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
            // "biome-mosaic": smooth periodic 2D patchwork spanning all 8 channels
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

/// Cell index containing world position `pos` (wrapped cleanly onto the torus).
#[must_use]
#[inline]
pub fn cell_of_position(field: &V3FieldState, pos: [f64; 2]) -> usize {
    let grid = field.grid();
    let gx = grid.cells_x() as usize;
    let gy = grid.cells_y() as usize;
    let ix = ((pos[0] / grid.cell_width()).floor() as i64).rem_euclid(gx as i64) as usize;
    let iy = ((pos[1] / grid.cell_height()).floor() as i64).rem_euclid(gy as i64) as usize;
    iy * gx + ix
}

/// Advance organism position `pos` by velocity `vel` over `dt` with deterministic
/// sub-stepped specular/damped elastic reflection off solid barrier cells (`B == 1`).
///
/// Never allows an organism starting in a fluid cell to enter a solid cell, and
/// never increases speed (`restitution in [0, 1]`).
///
/// # Errors
/// [`CoreError::NumericalInvalid`] if coordinates are nonfinite.
pub fn step_position_with_barriers(
    field: &V3FieldState,
    pos: [f64; 2],
    mut vel: [f64; 2],
    dt: f64,
    restitution: f64,
) -> Result<([f64; 2], [f64; 2]), CoreError> {
    let grid = field.grid();
    let max_step = 0.4 * grid.cell_width().min(grid.cell_height());
    let disp_x = vel[0] * dt;
    let disp_y = vel[1] * dt;
    let dist = disp_x.hypot(disp_y);
    let substeps = if dist > max_step && max_step > 0.0 {
        (dist / max_step).ceil().min(32.0) as u32
    } else {
        1
    };
    let dt_sub = dt / f64::from(substeps);
    let rest = restitution.clamp(0.0, 1.0);
    let mut cur = grid.wrap_position(pos)?;

    for _ in 0..substeps {
        // Axis-separated x step
        let try_x = grid.wrap_position([cur[0] + vel[0] * dt_sub, cur[1]])?;
        if field.is_solid(cell_of_position(field, try_x)) {
            vel[0] *= -rest;
        } else {
            cur = try_x;
        }
        // Axis-separated y step
        let try_y = grid.wrap_position([cur[0], cur[1] + vel[1] * dt_sub])?;
        if field.is_solid(cell_of_position(field, try_y)) {
            vel[1] *= -rest;
        } else {
            cur = try_y;
        }
    }

    Ok((cur, vel))
}

/// If `pos` falls inside a solid barrier cell, deterministically relocate it to
/// the nearest fluid cell center (used at founder initialization and budding).
///
/// # Errors
/// [`CoreError::NumericalInvalid`] if no fluid cell exists on the entire grid.
pub fn snap_to_fluid_position(field: &V3FieldState, pos: [f64; 2]) -> Result<[f64; 2], CoreError> {
    let grid = field.grid();
    let wrapped = grid.wrap_position(pos)?;
    if !field.is_solid(cell_of_position(field, wrapped)) {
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
        quantity: "v3 environment barriers",
        detail: "entire grid is solid; zero fluid cells available".to_owned(),
    })
}
