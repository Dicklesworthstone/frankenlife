//! Pure read-only (`INV-09`) Voronoi-clipped shaded cellular renderer and
//! smooth `1x..=150x` multi-scale zoom camera for `field-ecology-v3` (`V3-08`).
//!
//! Renders solely from an immutable [`flife_render::v3_projection::V3RenderEpoch`]
//! with zero mutation or feedback into scientific simulation state (`INV-09`).
//!
//! At close zoom (`cell_radius_px >= 2.0`), every visible cell is shaded as a
//! smooth 3D sphere clipped smoothly against the exact Voronoi bisectors of its
//! nearby neighbors via a uniform screen-space spatial hash:
//! - Isolated cells render as glowing translucent spheres.
//! - 1-cell-thick chains render as flat coin stacks ("matchboard").
//! - Dense streams and organs render as packed polygonal cobblestones ("stone").
//!
//! At wide `1x..4x` ecosystem zoom (`400k..3M` organisms), renders a crisp
//! luminous HDR point/splat field over subtle morphogen/nutrient aura and
//! architectural static barriers so carved black moats and multi-shell rings pop
//! cleanly. Also provides exact raw scientific diagnostic views (`RawEnergy`,
//! `Morphogen(octave)`, `Pressure`, `Vorticity`) per Gate G5 honesty rules.

use flife_render::v3_projection::{V3RenderCell, V3RenderEpoch};
use flife_render::v4_projection::V4RenderEpoch;

/// Maximum smooth zoom magnification (`150x` single-cell microscope view).
pub const V3_MAX_ZOOM: f64 = 150.0;

/// Presentation view style (pure `INV-09`; never affects physics).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum V3RenderStyle {
    /// Adaptive multi-scale organic biological rendering: silky luminous darkfield
    /// tissue splats at wide/mid zoom (`cell_r_px < 4.5`), transitioning smoothly across
    /// `cell_r_px = 4.5..10.5 px` into 3D cushioned Voronoi-clipped living cells with
    /// translucent membrane rims and wet specular highlights at deep zoom.
    Multiscale,
    /// Option A: Adaptive Voronoi-clipped shaded cells at close zoom + crisp HDR splats at wide zoom.
    Cellular,
    /// Option B: Pure 3D shaded spheres without Voronoi bisector flattening at close zoom.
    Spheres,
    /// Option C: Crisp HDR chromatic density splats at all magnifications.
    Points,
    /// Raw false-color conserved ecological energy `e`.
    RawEnergy,
    /// Raw false-color morphogen octave (`0..=3` for `s_0, s_2, s_4, s_6`).
    Morphogen(usize),
    /// Raw steric pressure `P(rho)`.
    Pressure,
    /// Diverging blue/black/red fluid vorticity `omega = d_x u_y - d_y u_x`.
    Vorticity,
    /// Raw false-color short-range extracellular protease enzyme `L` (`field-ecology-v4`).
    Protease,
}

impl V3RenderStyle {
    /// Parse a CLI/config style string.
    #[must_use]
    pub fn from_name(name: &str) -> Option<Self> {
        match name {
            "multiscale" => Some(Self::Multiscale),
            "cellular" => Some(Self::Cellular),
            "spheres" => Some(Self::Spheres),
            "points" => Some(Self::Points),
            "raw-energy" | "energy" => Some(Self::RawEnergy),
            "morphogen" | "morphogen-0" => Some(Self::Morphogen(0)),
            "morphogen-1" => Some(Self::Morphogen(1)),
            "morphogen-2" => Some(Self::Morphogen(2)),
            "morphogen-3" => Some(Self::Morphogen(3)),
            "pressure" => Some(Self::Pressure),
            "vorticity" => Some(Self::Vorticity),
            "protease" => Some(Self::Protease),
            _ => None,
        }
    }
}

/// Camera and visual styling parameters for [`render_v3_rgba8`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct V3CameraStyle {
    /// Output image width in pixels.
    pub width: u32,
    /// Output image height in pixels.
    pub height: u32,
    /// Camera center in world coordinates (`None` = world center `(L_x/2, L_y/2)`).
    pub center: Option<[f64; 2]>,
    /// Magnification factor in `[1.0, 150.0]` (`1.0` = full world width fits viewport).
    pub zoom: f64,
    /// Visual/diagnostic style.
    pub style: V3RenderStyle,
    /// Override cell display radius in world units (`None` = epoch's `cell_radius`).
    pub cell_radius_override: Option<f32>,
    /// Smooth Voronoi bisector sharpness (`>= 1.0`, default `6.0`).
    pub voronoi_sharpness: f32,
    /// Draw static impermeable barrier walls cleanly.
    pub show_barriers: bool,
    /// Subtle morphogen aura intensity behind cells in `Cellular` mode (`[0, 1]`).
    pub morphogen_overlay_gain: f32,
}

impl Default for V3CameraStyle {
    fn default() -> Self {
        Self {
            width: 1024,
            height: 1024,
            center: None,
            zoom: 1.0,
            style: V3RenderStyle::Cellular,
            cell_radius_override: None,
            voronoi_sharpness: 6.0,
            show_barriers: true,
            morphogen_overlay_gain: 0.22,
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
    (s.clamp(0.0, 1.0) * 255.0 + 0.5) as u8
}

#[inline]
fn sample_grid_bilinear(plane: &[f32], gw: usize, gh: usize, u: f64, v: f64) -> f32 {
    if plane.len() != gw * gh || gw == 0 || gh == 0 {
        return 0.0;
    }
    let fx = u.rem_euclid(1.0) * (gw as f64) - 0.5;
    let fy = v.rem_euclid(1.0) * (gh as f64) - 0.5;
    let ix0 = (fx.floor() as i64).rem_euclid(gw as i64) as usize;
    let iy0 = (fy.floor() as i64).rem_euclid(gh as i64) as usize;
    let ix1 = if ix0 + 1 < gw { ix0 + 1 } else { 0 };
    let iy1 = if iy0 + 1 < gh { iy0 + 1 } else { 0 };
    let tx = (fx - fx.floor()) as f32;
    let ty = (fy - fy.floor()) as f32;
    let v00 = plane[iy0 * gw + ix0];
    let v10 = plane[iy0 * gw + ix1];
    let v01 = plane[iy1 * gw + ix0];
    let v11 = plane[iy1 * gw + ix1];
    (1.0 - ty) * ((1.0 - tx) * v00 + tx * v10) + ty * ((1.0 - tx) * v01 + tx * v11)
}

/// Render an immutable [`V3RenderEpoch`] into a tightly packed `RGBA8` buffer
/// (`width * height * 4` bytes, top-to-bottom row order).
#[must_use]
pub fn render_v3_rgba8(epoch: &V3RenderEpoch, cam: &V3CameraStyle) -> Vec<u8> {
    render_rgba8_inner(epoch, None, cam)
}

/// Render an immutable [`V4RenderEpoch`] (including optional `Protease` diagnostic
/// view) into a tightly packed `RGBA8` buffer (`INV-09`).
#[must_use]
pub fn render_v4_rgba8(epoch: &V4RenderEpoch, cam: &V3CameraStyle) -> Vec<u8> {
    render_rgba8_inner(&epoch.base, Some(&epoch.protease), cam)
}

fn render_rgba8_inner(
    epoch: &V3RenderEpoch,
    protease_plane: Option<&[f32]>,
    cam: &V3CameraStyle,
) -> Vec<u8> {
    let w = cam.width.max(1) as usize;
    let h = cam.height.max(1) as usize;
    let zoom = cam.zoom.clamp(1.0, V3_MAX_ZOOM);
    let center = cam
        .center
        .unwrap_or([0.5 * epoch.world_width, 0.5 * epoch.world_height]);
    let view_w = epoch.world_width / zoom;
    let view_h = view_w * (h as f64) / (w as f64);
    let px_per_world = (w as f64) / view_w;
    let cell_r_world = f64::from(
        cam.cell_radius_override
            .unwrap_or(epoch.cell_radius)
            .max(0.05),
    );
    let cell_r_px = (cell_r_world * px_per_world) as f32;

    let gw = epoch.grid_width as usize;
    let gh = epoch.grid_height as usize;

    // 1. Background / raw diagnostic field pass
    let mut hdr = vec![[0.0_f32; 3]; w * h];
    let max_e = epoch.energy.iter().copied().fold(0.01_f32, f32::max);
    let max_p = epoch.pressure.iter().copied().fold(0.01_f32, f32::max);
    let max_vort = epoch
        .vorticity
        .iter()
        .map(|v| v.abs())
        .fold(1e-4_f32, f32::max);
    let max_m = [0, 1, 2, 3].map(|o| {
        epoch.morphogen_octaves[o]
            .iter()
            .copied()
            .fold(1e-4_f32, f32::max)
    });
    let max_prot = protease_plane
        .map(|s| s.iter().copied().fold(1e-4_f32, f32::max))
        .unwrap_or(1e-4_f32);

    for py in 0..h {
        // Flip y so world y=0 is at the bottom and y=L_y is at the top.
        let wy = center[1] + (0.5 - (py as f64 + 0.5) / (h as f64)) * view_h;
        let v = wy / epoch.world_height;
        let row = py * w;
        for px in 0..w {
            let wx = center[0] + ((px as f64 + 0.5) / (w as f64) - 0.5) * view_w;
            let u = wx / epoch.world_width;

            // Static barrier walls
            if cam.show_barriers {
                let ix =
                    ((u.rem_euclid(1.0) * (gw as f64)).floor() as usize).min(gw.saturating_sub(1));
                let iy =
                    ((v.rem_euclid(1.0) * (gh as f64)).floor() as usize).min(gh.saturating_sub(1));
                if epoch.barrier.get(iy * gw + ix).copied().unwrap_or(0.0) > 0.5 {
                    hdr[row + px] = [0.055, 0.060, 0.072];
                    continue;
                }
            }

            hdr[row + px] = match cam.style {
                V3RenderStyle::Multiscale
                | V3RenderStyle::Cellular
                | V3RenderStyle::Spheres
                | V3RenderStyle::Points => {
                    // Pure pitch-black obsidian void so dark hollow lumens & carved moats pop cleanly,
                    // with optional subtle translucent morphogen plumes when morphogen_overlay_gain > 0.
                    let mut r = 0.0_f32;
                    let mut g = 0.0_f32;
                    let mut b = 0.0_f32;
                    let gain = cam.morphogen_overlay_gain;
                    if gain > 0.0 {
                        let m0 = (sample_grid_bilinear(&epoch.morphogen_octaves[0], gw, gh, u, v)
                            / max_m[0])
                            .clamp(0.0, 1.0);
                        let m1 = (sample_grid_bilinear(&epoch.morphogen_octaves[1], gw, gh, u, v)
                            / max_m[1])
                            .clamp(0.0, 1.0);
                        let m2 = (sample_grid_bilinear(&epoch.morphogen_octaves[2], gw, gh, u, v)
                            / max_m[2])
                            .clamp(0.0, 1.0);
                        r += gain * (0.16 * m0 * m0 + 0.08 * m2 * m2);
                        g += gain * (0.12 * m1 * m1 + 0.05 * m0 * m0);
                        b += gain * (0.18 * m2 * m2 + 0.07 * m1 * m1);
                    }
                    [r, g, b]
                }
                V3RenderStyle::RawEnergy => {
                    let val = (sample_grid_bilinear(&epoch.energy, gw, gh, u, v) / max_e)
                        .clamp(0.0, 1.0)
                        .sqrt();
                    [val * 0.95, val * val * 0.85, 0.02 + 0.45 * val]
                }
                V3RenderStyle::Morphogen(oct) => {
                    let o = oct.min(3);
                    let val = (sample_grid_bilinear(&epoch.morphogen_octaves[o], gw, gh, u, v)
                        / max_m[o])
                        .clamp(0.0, 1.0)
                        .sqrt();
                    [
                        0.01 + 0.92 * val,
                        0.02 + 0.15 * val + 0.72 * val * val,
                        0.03 + 0.90 * val.powf(0.65),
                    ]
                }
                V3RenderStyle::Pressure => {
                    let val = (sample_grid_bilinear(&epoch.pressure, gw, gh, u, v) / max_p)
                        .clamp(0.0, 1.0)
                        .sqrt();
                    [0.95 * val, 0.45 * val * val, 0.08 * val]
                }
                V3RenderStyle::Vorticity => {
                    let val = (sample_grid_bilinear(&epoch.vorticity, gw, gh, u, v) / max_vort)
                        .clamp(-1.0, 1.0);
                    if val >= 0.0 {
                        let a = val.sqrt();
                        [0.005 + 0.96 * a, 0.006 + 0.30 * a * a, 0.008]
                    } else {
                        let a = (-val).sqrt();
                        [0.008, 0.006 + 0.45 * a, 0.005 + 0.96 * a]
                    }
                }
                V3RenderStyle::Protease => {
                    let raw = protease_plane
                        .map(|s| sample_grid_bilinear(s, gw, gh, u, v))
                        .unwrap_or(0.0);
                    let val = (raw / max_prot).clamp(0.0, 1.0).sqrt();
                    [
                        0.01 + 0.98 * val,
                        0.01 + 0.35 * val * val,
                        0.02 + 0.78 * val.powf(0.8),
                    ]
                }
            };
        }
    }

    // 2. Cellular / organism rendering layer (Cellular, Spheres, or Points modes)
    let draw_cells = matches!(
        cam.style,
        V3RenderStyle::Multiscale
            | V3RenderStyle::Cellular
            | V3RenderStyle::Spheres
            | V3RenderStyle::Points
    );
    if draw_cells && !epoch.cells.is_empty() {
        // Project visible organisms (with small margin for Voronoi neighbors) into screen pixels
        let margin_world = cell_r_world * 3.5;
        let half_w = 0.5 * view_w + margin_world;
        let half_h = 0.5 * view_h + margin_world;

        struct ScreenCell {
            px: f32,
            py: f32,
            rgb: [f32; 3],
            energy: f32,
        }

        let mut visible = Vec::new();
        for c in &epoch.cells {
            let mut dx = f64::from(c.x) - center[0];
            let mut dy = f64::from(c.y) - center[1];
            // Minimum-image wrap across torus seams
            if dx > 0.5 * epoch.world_width {
                dx -= epoch.world_width;
            } else if dx < -0.5 * epoch.world_width {
                dx += epoch.world_width;
            }
            if dy > 0.5 * epoch.world_height {
                dy -= epoch.world_height;
            } else if dy < -0.5 * epoch.world_height {
                dy += epoch.world_height;
            }
            // Emit minimum-image placement plus periodic ghost images for cells
            // straddling a visible torus seam (critical at zoom == 1.0!).
            let mut dxs = [dx, 0.0, 0.0];
            let mut nx_cnt = 1_usize;
            if dx + epoch.world_width <= half_w {
                dxs[nx_cnt] = dx + epoch.world_width;
                nx_cnt += 1;
            }
            if dx - epoch.world_width >= -half_w {
                dxs[nx_cnt] = dx - epoch.world_width;
                nx_cnt += 1;
            }
            let mut dys = [dy, 0.0, 0.0];
            let mut ny_cnt = 1_usize;
            if dy + epoch.world_height <= half_h {
                dys[ny_cnt] = dy + epoch.world_height;
                ny_cnt += 1;
            }
            if dy - epoch.world_height >= -half_h {
                dys[ny_cnt] = dy - epoch.world_height;
                ny_cnt += 1;
            }
            for &cx in &dxs[..nx_cnt] {
                if cx.abs() > half_w {
                    continue;
                }
                let px = ((cx / view_w + 0.5) * (w as f64)) as f32;
                for &cy in &dys[..ny_cnt] {
                    if cy.abs() > half_h {
                        continue;
                    }
                    let py = ((0.5 - cy / view_h) * (h as f64)) as f32;
                    visible.push(ScreenCell {
                        px,
                        py,
                        rgb: c.rgb,
                        energy: c.energy_norm,
                    });
                }
            }
        }

        let voronoi_threshold = if cam.style == V3RenderStyle::Multiscale {
            4.5_f32
        } else {
            2.0_f32
        };
        if cell_r_px >= voronoi_threshold && cam.style != V3RenderStyle::Points {
            // Deep microscopic 3D cushioned cellular pass!
            // `Multiscale`: continuously ramps Voronoi contact crease, 3D dome relief,
            // translucent membrane rim glow, and wet specular highlights across
            // `cell_r_px = 4.5..10.5` px for zero visual pop on 1x -> 25x zooms.
            // `Cellular`: full Voronoi bisector clipping from `2.0 px`.
            // `Spheres`: smooth unclipped 3D spheres for A/B visual comparison.
            let use_voronoi = matches!(
                cam.style,
                V3RenderStyle::Cellular | V3RenderStyle::Multiscale
            );
            let micro_t = if cam.style == V3RenderStyle::Multiscale {
                ((cell_r_px - 4.5) / 6.0).clamp(0.0, 1.0)
            } else {
                1.0
            };
            // Build uniform screen-space spatial hash with bucket side = 2.2 * r_px.
            let bucket_px = (cell_r_px * 2.2).max(4.0);
            let inv_bucket = 1.0 / bucket_px;
            let bx_n = ((w as f32) * inv_bucket).ceil() as usize + 2;
            let by_n = ((h as f32) * inv_bucket).ceil() as usize + 2;
            let n_buckets = bx_n * by_n;
            let mut counts = vec![0_u32; n_buckets];
            let cell_bucket = |px: f32, py: f32| -> usize {
                let bx =
                    ((px * inv_bucket).floor() as isize + 1).clamp(0, (bx_n - 1) as isize) as usize;
                let by =
                    ((py * inv_bucket).floor() as isize + 1).clamp(0, (by_n - 1) as isize) as usize;
                by * bx_n + bx
            };
            for sc in &visible {
                counts[cell_bucket(sc.px, sc.py)] += 1;
            }
            let mut offsets = vec![0_usize; n_buckets + 1];
            for b in 0..n_buckets {
                offsets[b + 1] = offsets[b] + counts[b] as usize;
            }
            let mut write_pos = offsets[..n_buckets].to_vec();
            let mut sorted_idx = vec![0_usize; visible.len()];
            for (idx, sc) in visible.iter().enumerate() {
                let b = cell_bucket(sc.px, sc.py);
                sorted_idx[write_pos[b]] = idx;
                write_pos[b] += 1;
            }

            let r_sq_max = (cell_r_px + 1.5) * (cell_r_px + 1.5);
            let seam_gap = if cam.style == V3RenderStyle::Multiscale {
                (cell_r_px * 0.065 * micro_t).clamp(0.0, 1.8)
            } else {
                (cell_r_px * 0.08).clamp(0.4, 2.2)
            };
            let aa_width = 1.1_f32;
            let sharp = cam.voronoi_sharpness.max(1.0);

            for py in 0..h {
                let fy = py as f32 + 0.5;
                let by_c = ((fy * inv_bucket).floor() as isize + 1).clamp(0, (by_n - 1) as isize);
                let row = py * w;
                for px in 0..w {
                    let fx = px as f32 + 0.5;
                    let bx_c =
                        ((fx * inv_bucket).floor() as isize + 1).clamp(0, (bx_n - 1) as isize);

                    // Find closest cell i within r_px + aa in 3x3 bucket neighborhood
                    let mut best_idx = usize::MAX;
                    let mut best_d2 = r_sq_max;
                    for dy_b in -1..=1 {
                        let by = (by_c + dy_b).clamp(0, (by_n - 1) as isize) as usize;
                        for dx_b in -1..=1 {
                            let bx = (bx_c + dx_b).clamp(0, (bx_n - 1) as isize) as usize;
                            let b = by * bx_n + bx;
                            for &vi in &sorted_idx[offsets[b]..offsets[b + 1]] {
                                let sc = &visible[vi];
                                let dx = fx - sc.px;
                                let dy = fy - sc.py;
                                let d2 = dx * dx + dy * dy;
                                if d2 < best_d2 {
                                    best_d2 = d2;
                                    best_idx = vi;
                                }
                            }
                        }
                    }

                    if best_idx == usize::MAX {
                        continue;
                    }
                    let owner = &visible[best_idx];
                    let d1 = best_d2.sqrt();
                    let rel_x = fx - owner.px;
                    let rel_y = fy - owner.py;

                    // Compute exact signed distance to nearest Voronoi bisector plane
                    // among all neighboring cells in 3x3 buckets (Option A: `Cellular`),
                    // or skip clipping in Option B (`Spheres`).
                    let mut min_bisector = f32::INFINITY;
                    if use_voronoi {
                        for dy_b in -1..=1 {
                            let by = (by_c + dy_b).clamp(0, (by_n - 1) as isize) as usize;
                            for dx_b in -1..=1 {
                                let bx = (bx_c + dx_b).clamp(0, (bx_n - 1) as isize) as usize;
                                let b = by * bx_n + bx;
                                for &vi in &sorted_idx[offsets[b]..offsets[b + 1]] {
                                    if vi == best_idx {
                                        continue;
                                    }
                                    let nb = &visible[vi];
                                    let vx = nb.px - owner.px;
                                    let vy = nb.py - owner.py;
                                    let v_len = vx.hypot(vy);
                                    if v_len < 1e-4 || v_len > 2.6 * cell_r_px {
                                        continue;
                                    }
                                    // Signed distance from pixel to perpendicular bisector of owner & nb:
                                    // positive on owner's side, 0 on bisector.
                                    let proj = (rel_x * vx + rel_y * vy) / v_len;
                                    let dist_to_bisector = 0.5 * v_len - proj;
                                    if dist_to_bisector < min_bisector {
                                        min_bisector = dist_to_bisector;
                                    }
                                }
                            }
                        }
                    }

                    // Combined smooth-Voronoi clipped disk SDF (negative inside cell)
                    let sdf_disk = d1 - cell_r_px;
                    let sdf_vor = seam_gap - min_bisector;
                    // Smooth max (rounded corners at Voronoi junctions, sharp at high sharpness)
                    let k_inv = 1.0 / (sharp * 0.4).max(0.5);
                    let sdf = if min_bisector.is_finite() {
                        let m = sdf_disk.max(sdf_vor);
                        let diff = (sdf_disk - sdf_vor).abs();
                        if diff < k_inv {
                            m + 0.25 * (k_inv - diff) * (k_inv - diff) / k_inv
                        } else {
                            m
                        }
                    } else {
                        sdf_disk
                    };

                    if sdf > aa_width {
                        continue;
                    }
                    let alpha = ((aa_width - sdf) / (2.0 * aa_width)).clamp(0.0, 1.0);

                    // 3D cushioned biological darkfield shading + Voronoi intercellular membrane crease
                    let nx = (rel_x / cell_r_px).clamp(-1.0, 1.0);
                    let ny = (-rel_y / cell_r_px).clamp(-1.0, 1.0);
                    let nz = (1.0 - (nx * nx + ny * ny).min(1.0)).sqrt();
                    let light = (0.34 * nx + 0.50 * ny + 0.80 * nz).max(0.0);
                    // Tactile dark membrane crease along Voronoi polygon boundaries ("matchboard" & "stone")
                    let seam_ao = if min_bisector.is_finite() {
                        let raw_ao =
                            ((min_bisector - seam_gap) / (cell_r_px * 0.34)).clamp(0.10, 1.0);
                        1.0 - micro_t * (1.0 - raw_ao)
                    } else {
                        1.0
                    };
                    let shade = if cam.style == V3RenderStyle::Multiscale {
                        let flat_shade = 0.66 + 0.40 * owner.energy;
                        let relief_shade = (0.24 + 0.82 * light) * seam_ao;
                        flat_shade * (1.0 - micro_t) + relief_shade * micro_t
                    } else {
                        (0.26 + 0.80 * light) * seam_ao
                    };
                    let rim =
                        (1.0 - nz).powf(2.4) * (0.18 + 0.14 * owner.energy) * micro_t * seam_ao;
                    let spec_gain = if cam.style == V3RenderStyle::Multiscale {
                        0.22 * micro_t
                    } else {
                        0.28
                    };
                    let spec = light.powf(18.0) * spec_gain * seam_ao;
                    let core = (1.0 - (d1 / (cell_r_px * 0.58)).min(1.0)).powf(2.0)
                        * (0.10 + 0.22 * owner.energy)
                        * micro_t;

                    let raw_r =
                        owner.rgb[0] * (shade + rim) + spec + core * (0.35 + 0.65 * owner.rgb[0]);
                    let raw_g =
                        owner.rgb[1] * (shade + rim) + spec + core * (0.35 + 0.65 * owner.rgb[1]);
                    let raw_b =
                        owner.rgb[2] * (shade + rim) + spec + core * (0.35 + 0.65 * owner.rgb[2]);
                    let cr = raw_r / (1.0 + 0.14 * raw_r);
                    let cg = raw_g / (1.0 + 0.14 * raw_g);
                    let cb = raw_b / (1.0 + 0.14 * raw_b);
                    let dst = &mut hdr[row + px];
                    dst[0] = dst[0] * (1.0 - alpha) + cr * alpha;
                    dst[1] = dst[1] * (1.0 - alpha) + cg * alpha;
                    dst[2] = dst[2] * (1.0 - alpha) + cb * alpha;
                }
            }
        } else {
            // Wide/medium ecosystem view: silky bioluminescent darkfield PSF splats so
            // 100k-2M cells read as velvety living tissues, filaments, and hollow organs
            // against obsidian pitch-black space (zero pixel-mosaic gravel!).
            let max_splat = if cam.style == V3RenderStyle::Multiscale {
                4.6
            } else {
                2.0
            };
            let splat_r = if cam.style == V3RenderStyle::Multiscale {
                (cell_r_px * 1.15).clamp(0.85, max_splat)
            } else {
                (cell_r_px * 0.92).clamp(0.75, max_splat)
            };
            let rad_i = splat_r.ceil() as isize;
            let mut accum_rgb = vec![[0.0_f32; 3]; w * h];
            let mut accum_w = vec![0.0_f32; w * h];
            let r2 = splat_r * splat_r;
            let inv_r2 = 1.0 / r2;

            for sc in &visible {
                let cx = sc.px.floor() as isize;
                let cy = sc.py.floor() as isize;
                let bright = 0.56 + 1.05 * sc.energy;
                for dy in -rad_i..=rad_i {
                    let py = cy + dy;
                    if py < 0 || py >= h as isize {
                        continue;
                    }
                    let wy = (py as f32 + 0.5) - sc.py;
                    let row = (py as usize) * w;
                    for dx in -rad_i..=rad_i {
                        let px = cx + dx;
                        if px < 0 || px >= w as isize {
                            continue;
                        }
                        let wx = (px as f32 + 0.5) - sc.px;
                        let d2 = wx * wx + wy * wy;
                        if d2 > r2 {
                            continue;
                        }
                        let u = 1.0 - d2 * inv_r2;
                        let weight = (u * u) * bright;
                        let idx = row + px as usize;
                        accum_rgb[idx][0] += sc.rgb[0] * weight;
                        accum_rgb[idx][1] += sc.rgb[1] * weight;
                        accum_rgb[idx][2] += sc.rgb[2] * weight;
                        accum_w[idx] += weight;
                    }
                }
            }

            // Soft darkfield exposure curve preserving rich jewel chroma while giving
            // dense multi-layered tissues velvety subsurface glow with clean highlight rolloff
            for idx in 0..(w * h) {
                let tw = accum_w[idx];
                if tw <= 0.0 {
                    continue;
                }
                let mean_r = accum_rgb[idx][0] / tw;
                let mean_g = accum_rgb[idx][1] / tw;
                let mean_b = accum_rgb[idx][2] / tw;
                let alpha = (1.0 - (-tw * 2.15).exp()).clamp(0.0, 1.0);
                let boost = 1.18 + 0.48 * (tw / (tw + 2.0));
                let tr = (mean_r * boost) / (1.0 + 0.24 * mean_r * boost);
                let tg = (mean_g * boost) / (1.0 + 0.24 * mean_g * boost);
                let tb = (mean_b * boost) / (1.0 + 0.24 * mean_b * boost);
                let dst = &mut hdr[idx];
                dst[0] = dst[0] * (1.0 - alpha) + tr * alpha;
                dst[1] = dst[1] * (1.0 - alpha) + tg * alpha;
                dst[2] = dst[2] * (1.0 - alpha) + tb * alpha;
            }
        }
    }

    // 2.5. Re-mask solid barrier cells so adjacent organism radii rest flush
    // against architectural walls instead of bleeding over them.
    if cam.show_barriers && !epoch.barrier.is_empty() {
        for py in 0..h {
            let wy = center[1] + (0.5 - (py as f64 + 0.5) / (h as f64)) * view_h;
            let v = wy / epoch.world_height;
            let iy = ((v.rem_euclid(1.0) * (gh as f64)).floor() as usize).min(gh.saturating_sub(1));
            let row = py * w;
            for px in 0..w {
                let wx = center[0] + ((px as f64 + 0.5) / (w as f64) - 0.5) * view_w;
                let u = wx / epoch.world_width;
                let ix =
                    ((u.rem_euclid(1.0) * (gw as f64)).floor() as usize).min(gw.saturating_sub(1));
                if epoch.barrier.get(iy * gw + ix).copied().unwrap_or(0.0) > 0.5 {
                    hdr[row + px] = [0.055, 0.060, 0.072];
                }
            }
        }
    }

    // 3. Convert linear HDR to packed RGBA8 sRGB
    let mut rgba = vec![0_u8; w * h * 4];
    for (idx, px) in hdr.iter().enumerate() {
        let base = idx * 4;
        rgba[base] = to_u8_srgb(px[0]);
        rgba[base + 1] = to_u8_srgb(px[1]);
        rgba[base + 2] = to_u8_srgb(px[2]);
        rgba[base + 3] = 255;
    }
    rgba
}

/// Convenience helper for testing or constructing synthetic [`V3RenderCell`] layouts.
#[must_use]
pub fn synthetic_v3_epoch(
    world_side: f64,
    grid_side: u32,
    cells: Vec<V3RenderCell>,
) -> V3RenderEpoch {
    let n = (grid_side as usize) * (grid_side as usize);
    V3RenderEpoch {
        tick: 0,
        world_width: world_side,
        world_height: world_side,
        grid_width: grid_side,
        grid_height: grid_side,
        cell_radius: 0.55,
        cells,
        energy: vec![0.0; n],
        barrier: vec![0.0; n],
        pressure: vec![0.0; n],
        vorticity: vec![0.0; n],
        fluid_ux: vec![0.0; n],
        fluid_uy: vec![0.0; n],
        morphogen_octaves: [vec![0.0; n], vec![0.0; n], vec![0.0; n], vec![0.0; n]],
    }
}
