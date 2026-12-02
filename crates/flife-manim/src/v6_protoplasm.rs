//! Pure read-only (`INV-09`) Power-Diagram (Weighted-Voronoi) Continuum Protoplasm
//! renderer for `field-ecology-v6`.
//!
//! Renders solely from an immutable [`V6RenderEpoch`], never modifying simulation
//! state (`INV-09`).
//!
//! Visual properties (all purely derived from committed cell positions, variable radii,
//! headings, expressed/genome chemistry, armor/bite investments, and the 12-plane
//! chemical/fluid medium):
//! - **Zero ball-and-stick lines.** Touching variable-radius cells deform naturally into
//!   organic polygonal Voronoi / Laguerre protoplasmic tiles separated by thin dark
//!   intercellular membrane clefts, with smooth rounded biological corners (`smin`).
//! - **Variable cell sizes (`0.5x–3.0x`)** naturally produce armored polygonal boulder-cells
//!   packed beside fine micro-swarmers.
//! - **Bilateral cleavage / polarity crease** on high-energy cells at close/mid zoom,
//!   without ever inventing structures absent from simulation state.
//! - **Pitch-black `#000000` exclusion moats** in `"protoplasm"` mode, or swirling
//!   iridescent 8-channel chemical waves underneath organisms in `"field-overlay"` mode.
//! - Honest scientific Gate G5 raw diagnostic modes: `"raw-energy"` (`E_amb` + `E_org`)
//!   and `"raw-fluid"` (viscous velocity field `(u_x, u_y)`).

use std::f32::consts::TAU;

use flife_render::v6_projection::{V6RenderCell, V6RenderEpoch};

/// Maximum smooth zoom magnification (`120x` single-cell microscope).
pub const V6_MAX_ZOOM: f64 = 120.0;

/// Presentation view style (pure `INV-09`; never affects physics).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum V6RenderStyle {
    /// Pitch-black `#000000` darkfield void + true Power-Diagram deformable protoplasmic cells.
    Protoplasm,
    /// Power-Diagram protoplasmic cells over swirling translucent 8-channel chemical waves.
    FieldOverlay,
    /// Gate G5 honest scientific false-color view of conserved `E_amb` (cool) & `E_org` (gold).
    RawEnergy,
    /// Gate G5 honest scientific HSV flow view of viscous fluid velocity `(u_x, u_y)`.
    RawFluid,
}

impl V6RenderStyle {
    /// Parse a CLI style string.
    #[must_use]
    pub fn from_name(name: &str) -> Option<Self> {
        match name {
            "protoplasm" | "darkfield" => Some(Self::Protoplasm),
            "field-overlay" | "overlay" | "waves" => Some(Self::FieldOverlay),
            "raw-energy" | "energy" => Some(Self::RawEnergy),
            "raw-fluid" | "fluid" => Some(Self::RawFluid),
            _ => None,
        }
    }
}

/// Camera and visual configuration for [`render_v6_rgba8`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct V6CameraStyle {
    /// Output image width in pixels.
    pub width: u32,
    /// Output image height in pixels.
    pub height: u32,
    /// Camera center in world units (`None` = world center).
    pub center: Option<[f64; 2]>,
    /// Magnification factor in `[1.0, 120.0]` (`1.0` = full world fits viewport).
    pub zoom: f64,
    /// Visual or raw diagnostic style.
    pub style: V6RenderStyle,
    /// Draw architectural barrier walls when present.
    pub show_barriers: bool,
    /// Chemical wave field opacity in `FieldOverlay` mode (`[0.0, 1.0]`).
    pub field_overlay_alpha: f32,
}

impl Default for V6CameraStyle {
    fn default() -> Self {
        Self {
            width: 1024,
            height: 1024,
            center: None,
            zoom: 1.0,
            style: V6RenderStyle::Protoplasm,
            show_barriers: true,
            field_overlay_alpha: 0.35,
        }
    }
}

#[inline]
fn to_u8_srgb(linear: f32) -> u8 {
    let c = linear.clamp(0.0, 1.0);
    let s = if c <= 0.003_130_8 {
        12.92 * c
    } else {
        1.055 * c.powf(1.0 / 2.2) - 0.055
    };
    (s.clamp(0.0, 1.0) * 255.0).round() as u8
}

#[inline]
fn smoothstep(edge0: f32, edge1: f32, x: f32) -> f32 {
    let t = ((x - edge0) / (edge1 - edge0).max(1e-6)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

#[inline]
fn smin_poly(a: f32, b: f32, k: f32) -> f32 {
    if k <= 1e-6 {
        return a.min(b);
    }
    let h = (k - (a - b).abs()).max(0.0) / k;
    a.min(b) - h * h * k * 0.25
}

#[inline]
fn wrap_delta_f32(d: f32, span: f32) -> f32 {
    let half = 0.5 * span;
    if d > half {
        d - span
    } else if d < -half {
        d + span
    } else {
        d
    }
}

struct CellBinGrid {
    bx: usize,
    by: usize,
    ww: f32,
    wh: f32,
    clamp_y: bool,
    head: Vec<u32>,
    next: Vec<u32>,
}

impl CellBinGrid {
    fn build(cells: &[V6RenderCell], ww: f32, wh: f32, max_r: f32, clamp_y: bool) -> Self {
        let bin_size = (max_r * 2.75).max(1.0);
        let bx = ((ww / bin_size).floor() as usize).clamp(4, 1024);
        let by = ((wh / bin_size).floor() as usize).clamp(4, 1024);
        let mut head = vec![u32::MAX; bx * by];
        let mut next = vec![u32::MAX; cells.len()];
        for (i, c) in cells.iter().enumerate() {
            let ix = ((c.pos[0] / ww) * bx as f32).floor() as isize;
            let iy = ((c.pos[1] / wh) * by as f32).floor() as isize;
            let gx = ix.rem_euclid(bx as isize) as usize;
            let gy = if clamp_y {
                iy.clamp(0, by as isize - 1) as usize
            } else {
                iy.rem_euclid(by as isize) as usize
            };
            let b = gy * bx + gx;
            next[i] = head[b];
            head[b] = i as u32;
        }
        Self {
            bx,
            by,
            ww,
            wh,
            clamp_y,
            head,
            next,
        }
    }

    /// Evaluate the Power-Diagram (Weighted-Voronoi) deformable cell color & coverage at `(wx, wy)`.
    /// Returns `(rgb, alpha)` in linear sRGB.
    #[inline]
    fn eval_protoplasm(
        &self,
        cells: &[V6RenderCell],
        wx: f32,
        wy: f32,
        world_per_px: f32,
    ) -> ([f32; 3], f32) {
        let ix0 = (((wx / self.ww) * self.bx as f32).floor() as isize).rem_euclid(self.bx as isize);
        let iy0 = if self.clamp_y {
            (((wy / self.wh) * self.by as f32).floor() as isize).clamp(0, self.by as isize - 1)
        } else {
            (((wy / self.wh) * self.by as f32).floor() as isize).rem_euclid(self.by as isize)
        };

        let mut best_i = u32::MAX;
        let mut best_p = f32::INFINITY;
        let mut best_d2 = f32::INFINITY;
        let mut best_dx = 0.0_f32;
        let mut best_dy = 0.0_f32;

        let mut sec_i = u32::MAX;
        let mut sec_p = f32::INFINITY;

        for dy_b in -1_isize..=1 {
            let ny = if self.clamp_y {
                let y = iy0 + dy_b;
                if y < 0 || y >= self.by as isize {
                    continue;
                }
                y as usize
            } else {
                (iy0 + dy_b).rem_euclid(self.by as isize) as usize
            };
            for dx_b in -1_isize..=1 {
                let nx = (ix0 + dx_b).rem_euclid(self.bx as isize) as usize;
                let mut cur = self.head[ny * self.bx + nx];
                while cur != u32::MAX {
                    let c = &cells[cur as usize];
                    let dx = wrap_delta_f32(wx - c.pos[0], self.ww);
                    let dy = if self.clamp_y {
                        wy - c.pos[1]
                    } else {
                        wrap_delta_f32(wy - c.pos[1], self.wh)
                    };
                    let r_infl = c.radius * 1.24 + world_per_px;
                    let d2 = dx * dx + dy * dy;
                    if d2 <= r_infl * r_infl {
                        let p = d2 - c.radius * c.radius;
                        if p < best_p {
                            sec_i = best_i;
                            sec_p = best_p;
                            best_i = cur;
                            best_p = p;
                            best_d2 = d2;
                            best_dx = dx;
                            best_dy = dy;
                        } else if p < sec_p {
                            sec_i = cur;
                            sec_p = p;
                        }
                    }
                    cur = self.next[cur as usize];
                }
            }
        }

        if best_i == u32::MAX {
            return ([0.0, 0.0, 0.0], 0.0);
        }

        let ca = &cells[best_i as usize];
        let ra = ca.radius.max(1e-4);
        let da = best_d2.sqrt();
        let r_out = ra * 1.07;
        let d_outer = r_out - da;

        // Exact Euclidean signed distance to the Laguerre / Power-Diagram Voronoi wall
        let mut d_wall = d_outer;
        let mut has_wall = false;
        if sec_i != u32::MAX {
            let cb = &cells[sec_i as usize];
            let abx = wrap_delta_f32(cb.pos[0] - ca.pos[0], self.ww);
            let aby = if self.clamp_y {
                cb.pos[1] - ca.pos[1]
            } else {
                wrap_delta_f32(cb.pos[1] - ca.pos[1], self.wh)
            };
            let dab = (abx * abx + aby * aby).sqrt();
            if dab > 1e-4 {
                d_wall = (sec_p - best_p) / (2.0 * dab);
                has_wall = true;
            }
        }

        // Smooth rounded organic cellular corners via polynomial smin
        let corner_k = ra * 0.16;
        let sd = if has_wall {
            smin_poly(d_outer, d_wall, corner_k)
        } else {
            d_outer
        };

        // Crisp delicate intercellular membrane cleft so cohesive bodies read as unified protoplasm
        let r_px = ra / world_per_px.max(1e-6);
        let cleft_w = if has_wall {
            (ra * 0.045).max(0.35 * world_per_px).min(ra * 0.18)
        } else {
            0.0
        };
        let aa = (0.65 * world_per_px).max(1e-4);
        let alpha = smoothstep(-aa, aa, sd - cleft_w * 0.5);
        if alpha <= 0.002 {
            return ([0.0, 0.0, 0.0], 0.0);
        }

        // 3D squishy protoplasmic dome shading
        let interior = ((sd - cleft_w * 0.5) / (0.64 * ra)).clamp(0.0, 1.0);
        let nx = best_dx / ra;
        let ny = best_dy / ra;
        let dome = 0.48 + 0.52 * interior.sqrt();
        let key = (-0.42 * nx - 0.52 * ny).clamp(-0.35, 0.65);
        let spec = if r_px >= 2.2 {
            (1.0 - ((nx + 0.30) * (nx + 0.30) + (ny + 0.34) * (ny + 0.34)) * 3.8).clamp(0.0, 1.0)
                .powi(3)
                * 0.36
        } else {
            0.0
        };

        // Soft bright dermal shell rim on armored cells
        let armor_rim = if ca.armor > 0.30 {
            let rim_band = (1.0 - ((sd - cleft_w * 0.5) / (0.24 * ra)).clamp(0.0, 1.0)).powi(2);
            ((ca.armor - 0.30) / 0.70).clamp(0.0, 1.0) * rim_band * 0.45
        } else {
            0.0
        };

        // Distinct bilateral cleavage / polarity crease (`o|o`) on high-energy cells at close/mid zoom
        let mut crease = 1.0_f32;
        if r_px >= 2.8 && ca.energy_norm > 0.42 {
            let ch = ca.heading.cos();
            let sh = ca.heading.sin();
            let fwd = (best_dx * ch + best_dy * sh) / ra;
            let lat = (-best_dx * sh + best_dy * ch) / ra;
            let crease_strength = ((ca.energy_norm - 0.42) / 0.58).clamp(0.0, 1.0) * 0.42;
            let groove = (-fwd * fwd * 22.0).exp() * (1.0 - (lat * lat * 0.85).clamp(0.0, 1.0));
            crease = 1.0 - crease_strength * groove;
        }

        // Crisp biological darkfield color with subtle inner cytoplasm glow
        let shade = (dome * (0.88 + 0.26 * key) * crease).clamp(0.20, 1.35);
        let r = (ca.rgb[0] * shade + spec + armor_rim * 0.86).clamp(0.0, 1.2);
        let g = (ca.rgb[1] * shade + spec + armor_rim * 0.94).clamp(0.0, 1.2);
        let b = (ca.rgb[2] * shade + spec + armor_rim * 1.04).clamp(0.0, 1.2);

        // Soft Reinhard highlight rolloff
        let tr = r / (1.0 + 0.16 * r);
        let tg = g / (1.0 + 0.16 * g);
        let tb = b / (1.0 + 0.16 * b);
        ([tr, tg, tb], alpha)
    }
}

#[allow(clippy::too_many_arguments)]
fn sample_grid_bilinear_f32(
    grid: &[f32],
    gw: usize,
    gh: usize,
    wx: f32,
    wy: f32,
    ww: f32,
    wh: f32,
    clamp_y: bool,
) -> f32 {
    let ux = wx * (gw as f32 / ww) - 0.5;
    let uy = wy * (gh as f32 / wh) - 0.5;
    let ix0_i = ux.floor() as isize;
    let iy0_i = uy.floor() as isize;
    let fx = (ux - ix0_i as f32).clamp(0.0, 1.0);
    let fy = (uy - iy0_i as f32).clamp(0.0, 1.0);
    let ix0 = ix0_i.rem_euclid(gw as isize) as usize;
    let ix1 = (ix0 + 1) % gw;
    let (iy0, iy1) = if clamp_y {
        (
            iy0_i.clamp(0, gh as isize - 1) as usize,
            (iy0_i + 1).clamp(0, gh as isize - 1) as usize,
        )
    } else {
        let a = iy0_i.rem_euclid(gh as isize) as usize;
        (a, (a + 1) % gh)
    };
    let v00 = grid[iy0 * gw + ix0];
    let v10 = grid[iy0 * gw + ix1];
    let v01 = grid[iy1 * gw + ix0];
    let v11 = grid[iy1 * gw + ix1];
    (1.0 - fx) * (1.0 - fy) * v00
        + fx * (1.0 - fy) * v10
        + (1.0 - fx) * fy * v01
        + fx * fy * v11
}

#[allow(clippy::too_many_arguments)]
fn sample_grid_bilinear_rgb(
    grid: &[[f32; 3]],
    gw: usize,
    gh: usize,
    wx: f32,
    wy: f32,
    ww: f32,
    wh: f32,
    clamp_y: bool,
) -> [f32; 3] {
    let ux = wx * (gw as f32 / ww) - 0.5;
    let uy = wy * (gh as f32 / wh) - 0.5;
    let ix0_i = ux.floor() as isize;
    let iy0_i = uy.floor() as isize;
    let fx = (ux - ix0_i as f32).clamp(0.0, 1.0);
    let fy = (uy - iy0_i as f32).clamp(0.0, 1.0);
    let ix0 = ix0_i.rem_euclid(gw as isize) as usize;
    let ix1 = (ix0 + 1) % gw;
    let (iy0, iy1) = if clamp_y {
        (
            iy0_i.clamp(0, gh as isize - 1) as usize,
            (iy0_i + 1).clamp(0, gh as isize - 1) as usize,
        )
    } else {
        let a = iy0_i.rem_euclid(gh as isize) as usize;
        (a, (a + 1) % gh)
    };
    let w00 = (1.0 - fx) * (1.0 - fy);
    let w10 = fx * (1.0 - fy);
    let w01 = (1.0 - fx) * fy;
    let w11 = fx * fy;
    let c00 = grid[iy0 * gw + ix0];
    let c10 = grid[iy0 * gw + ix1];
    let c01 = grid[iy1 * gw + ix0];
    let c11 = grid[iy1 * gw + ix1];
    [
        w00 * c00[0] + w10 * c10[0] + w01 * c01[0] + w11 * c11[0],
        w00 * c00[1] + w10 * c10[1] + w01 * c01[1] + w11 * c11[1],
        w00 * c00[2] + w10 * c10[2] + w01 * c01[2] + w11 * c11[2],
    ]
}

#[allow(clippy::too_many_arguments)]
fn sample_grid_bilinear_vec2(
    grid: &[[f32; 2]],
    gw: usize,
    gh: usize,
    wx: f32,
    wy: f32,
    ww: f32,
    wh: f32,
    clamp_y: bool,
) -> [f32; 2] {
    let ux = wx * (gw as f32 / ww) - 0.5;
    let uy = wy * (gh as f32 / wh) - 0.5;
    let ix0_i = ux.floor() as isize;
    let iy0_i = uy.floor() as isize;
    let fx = (ux - ix0_i as f32).clamp(0.0, 1.0);
    let fy = (uy - iy0_i as f32).clamp(0.0, 1.0);
    let ix0 = ix0_i.rem_euclid(gw as isize) as usize;
    let ix1 = (ix0 + 1) % gw;
    let (iy0, iy1) = if clamp_y {
        (
            iy0_i.clamp(0, gh as isize - 1) as usize,
            (iy0_i + 1).clamp(0, gh as isize - 1) as usize,
        )
    } else {
        let a = iy0_i.rem_euclid(gh as isize) as usize;
        (a, (a + 1) % gh)
    };
    let w00 = (1.0 - fx) * (1.0 - fy);
    let w10 = fx * (1.0 - fy);
    let w01 = (1.0 - fx) * fy;
    let w11 = fx * fy;
    let c00 = grid[iy0 * gw + ix0];
    let c10 = grid[iy0 * gw + ix1];
    let c01 = grid[iy1 * gw + ix0];
    let c11 = grid[iy1 * gw + ix1];
    [
        w00 * c00[0] + w10 * c10[0] + w01 * c01[0] + w11 * c11[0],
        w00 * c00[1] + w10 * c10[1] + w01 * c01[1] + w11 * c11[1],
    ]
}

fn hsv_to_rgb(h: f32, s: f32, v: f32) -> [f32; 3] {
    let c = v * s;
    let hp = (h * 6.0).rem_euclid(6.0);
    let x = c * (1.0 - (hp.rem_euclid(2.0) - 1.0).abs());
    let (r1, g1, b1) = if hp < 1.0 {
        (c, x, 0.0)
    } else if hp < 2.0 {
        (x, c, 0.0)
    } else if hp < 3.0 {
        (0.0, c, x)
    } else if hp < 4.0 {
        (0.0, x, c)
    } else if hp < 5.0 {
        (x, 0.0, c)
    } else {
        (c, 0.0, x)
    };
    let m = v - c;
    [r1 + m, g1 + m, b1 + m]
}

/// Render an immutable [`V6RenderEpoch`] to packed sRGB RGBA8 pixels (`width * height * 4`).
#[must_use]
pub fn render_v6_rgba8(epoch: &V6RenderEpoch, style: V6CameraStyle) -> Vec<u8> {
    render_v6_rgba8_with_threads(epoch, style, 32)
}

/// Render an immutable [`V6RenderEpoch`] using at most `max_threads` worker threads.
#[must_use]
pub fn render_v6_rgba8_with_threads(
    epoch: &V6RenderEpoch,
    style: V6CameraStyle,
    max_threads: usize,
) -> Vec<u8> {
    let w = style.width.max(1) as usize;
    let h = style.height.max(1) as usize;
    let ww = f64::from(epoch.world_width);
    let wh = f64::from(epoch.world_height);
    let zoom = style.zoom.clamp(1.0, V6_MAX_ZOOM);
    let [cx, raw_cy] = style.center.unwrap_or([0.5 * ww, 0.5 * wh]);

    let base_scale = (w as f64 / ww).min(h as f64 / wh);
    let scale = base_scale * zoom;
    let world_per_px = (1.0 / scale) as f32;
    let half_w = 0.5 * w as f64;
    let half_h = 0.5 * h as f64;
    let cy = if epoch.clamp_y {
        let half_view_h = half_h / scale;
        if half_view_h < 0.5 * wh {
            raw_cy.clamp(half_view_h, wh - half_view_h)
        } else {
            0.5 * wh
        }
    } else {
        raw_cy
    };

    let gw = epoch.grid_width as usize;
    let gh = epoch.grid_height as usize;
    let ww_f = epoch.world_width;
    let wh_f = epoch.world_height;
    let clamp_y = epoch.clamp_y;

    let needs_cells = matches!(
        style.style,
        V6RenderStyle::Protoplasm | V6RenderStyle::FieldOverlay
    );
    let grid = if needs_cells {
        Some(CellBinGrid::build(
            &epoch.cells,
            ww_f,
            wh_f,
            epoch.max_radius,
            clamp_y,
        ))
    } else {
        None
    };

    // Adaptive 2x2 supersampling when baseline cells are sub-1.6 px so wide previews stay crisp
    let base_r_px = epoch.base_radius / world_per_px.max(1e-6);
    let use_ss2 = needs_cells && base_r_px < 1.65;

    // Precompute normalization scale for diagnostic views
    let e_scale = if style.style == V6RenderStyle::RawEnergy {
        let mut p95 = 0.25_f32;
        for (&a, &o) in epoch.e_amb.iter().zip(&epoch.e_org) {
            p95 = p95.max(a + o);
        }
        (p95 * 0.65).max(0.25)
    } else {
        1.0
    };
    let chem_scale = if style.style == V6RenderStyle::FieldOverlay {
        let mut mx = 0.20_f32;
        for &m in &epoch.chem_mag {
            mx = mx.max(m);
        }
        (mx * 0.45).max(0.15)
    } else {
        1.0
    };
    let fluid_scale = if style.style == V6RenderStyle::RawFluid {
        let mut mx = 0.15_f32;
        for &u in &epoch.fluid_u {
            mx = mx.max((u[0] * u[0] + u[1] * u[1]).sqrt());
        }
        (mx * 0.70).max(0.10)
    } else {
        1.0
    };

    let mut rgba = vec![0_u8; w * h * 4];
    let n_threads = std::thread::available_parallelism()
        .map_or(4, std::num::NonZeroUsize::get)
        .min(max_threads.max(1))
        .min(h);
    let rows_per_band = h.div_ceil(n_threads);

    std::thread::scope(|scope| {
        for (band_idx, band) in rgba.chunks_mut(rows_per_band * w * 4).enumerate() {
            let y_start = band_idx * rows_per_band;
            let y_end = (y_start + rows_per_band).min(h);
            let grid_ref = grid.as_ref();

            scope.spawn(move || {
                for py in y_start..y_end {
                    let row_off = (py - y_start) * w * 4;
                    let raw_wy = cy + ((py as f64 + 0.5) - half_h) / scale;
                    let wy_oob = clamp_y && (raw_wy < 0.0 || raw_wy >= wh);
                    let wy = if clamp_y {
                        raw_wy.clamp(0.0, wh - 1e-4) as f32
                    } else {
                        raw_wy.rem_euclid(wh) as f32
                    };

                    for px in 0..w {
                        let p_off = row_off + px * 4;
                        if wy_oob {
                            band[p_off] = 0;
                            band[p_off + 1] = 0;
                            band[p_off + 2] = 0;
                            band[p_off + 3] = 255;
                            continue;
                        }
                        let raw_wx = cx + ((px as f64 + 0.5) - half_w) / scale;
                        let wx = raw_wx.rem_euclid(ww) as f32;

                        // Barrier check
                        let bxi = ((wx / ww_f) * gw as f32).floor().rem_euclid(gw as f32) as usize;
                        let byi = (((wy / wh_f) * gh as f32).floor() as isize)
                            .clamp(0, gh as isize - 1) as usize;
                        let is_barrier = style.show_barriers && epoch.barrier[byi * gw + bxi] != 0;
                        if is_barrier {
                            band[p_off] = 26;
                            band[p_off + 1] = 33;
                            band[p_off + 2] = 44;
                            band[p_off + 3] = 255;
                            continue;
                        }

                        let mut rgb = match style.style {
                            V6RenderStyle::Protoplasm => [0.0_f32; 3],
                            V6RenderStyle::FieldOverlay => {
                                let cm = sample_grid_bilinear_f32(
                                    &epoch.chem_mag,
                                    gw,
                                    gh,
                                    wx,
                                    wy,
                                    ww_f,
                                    wh_f,
                                    clamp_y,
                                );
                                let crgb = sample_grid_bilinear_rgb(
                                    &epoch.chem_rgb,
                                    gw,
                                    gh,
                                    wx,
                                    wy,
                                    ww_f,
                                    wh_f,
                                    clamp_y,
                                );
                                let intensity = (cm / (cm + chem_scale)).powf(1.25)
                                    * style.field_overlay_alpha.clamp(0.0, 1.0);
                                [
                                    crgb[0] * intensity,
                                    crgb[1] * intensity,
                                    crgb[2] * intensity,
                                ]
                            }
                            V6RenderStyle::RawEnergy => {
                                let ea = sample_grid_bilinear_f32(
                                    &epoch.e_amb,
                                    gw,
                                    gh,
                                    wx,
                                    wy,
                                    ww_f,
                                    wh_f,
                                    clamp_y,
                                );
                                let eo = sample_grid_bilinear_f32(
                                    &epoch.e_org,
                                    gw,
                                    gh,
                                    wx,
                                    wy,
                                    ww_f,
                                    wh_f,
                                    clamp_y,
                                );
                                let ta = (ea / (ea + e_scale)).clamp(0.0, 1.0);
                                let to = (eo / (eo + e_scale * 0.5)).clamp(0.0, 1.0);
                                [
                                    (0.06 * ta + 1.00 * to).clamp(0.0, 1.0),
                                    (0.54 * ta + 0.72 * to).clamp(0.0, 1.0),
                                    (0.92 * ta + 0.14 * to).clamp(0.0, 1.0),
                                ]
                            }
                            V6RenderStyle::RawFluid => {
                                let u = sample_grid_bilinear_vec2(
                                    &epoch.fluid_u,
                                    gw,
                                    gh,
                                    wx,
                                    wy,
                                    ww_f,
                                    wh_f,
                                    clamp_y,
                                );
                                let mag = (u[0] * u[0] + u[1] * u[1]).sqrt();
                                let hue = u[1].atan2(u[0]).rem_euclid(TAU) / TAU;
                                let val = (mag / (mag + fluid_scale)).powf(0.85);
                                hsv_to_rgb(hue, 0.90, val)
                            }
                        };

                        if let Some(g) = grid_ref {
                            if use_ss2 {
                                let d = 0.25 * world_per_px;
                                let offs = [(-d, -d), (d, -d), (-d, d), (d, d)];
                                let mut acc = [0.0_f32; 3];
                                let mut cov = 0.0_f32;
                                for (ox, oy) in offs {
                                    let sx = (wx + ox).rem_euclid(ww_f);
                                    let sy = if clamp_y {
                                        (wy + oy).clamp(0.0, wh_f - 1e-4)
                                    } else {
                                        (wy + oy).rem_euclid(wh_f)
                                    };
                                    let (cr, a) =
                                        g.eval_protoplasm(&epoch.cells, sx, sy, world_per_px);
                                    acc[0] += cr[0] * a;
                                    acc[1] += cr[1] * a;
                                    acc[2] += cr[2] * a;
                                    cov += a;
                                }
                                let a = cov * 0.25;
                                rgb[0] = acc[0] * 0.25 + rgb[0] * (1.0 - a);
                                rgb[1] = acc[1] * 0.25 + rgb[1] * (1.0 - a);
                                rgb[2] = acc[2] * 0.25 + rgb[2] * (1.0 - a);
                            } else {
                                let (cr, a) =
                                    g.eval_protoplasm(&epoch.cells, wx, wy, world_per_px);
                                rgb[0] = cr[0] * a + rgb[0] * (1.0 - a);
                                rgb[1] = cr[1] * a + rgb[1] * (1.0 - a);
                                rgb[2] = cr[2] * a + rgb[2] * (1.0 - a);
                            }
                        }

                        band[p_off] = to_u8_srgb(rgb[0]);
                        band[p_off + 1] = to_u8_srgb(rgb[1]);
                        band[p_off + 2] = to_u8_srgb(rgb[2]);
                        band[p_off + 3] = 255;
                    }
                }
            });
        }
    });

    rgba
}
