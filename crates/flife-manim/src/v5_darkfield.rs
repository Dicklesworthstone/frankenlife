//! Pure read-only (`INV-09`) Fraser-grade darkfield micro-particle, polarized-sphere,
//! and cytoskeletal bond-filament renderer for `field-ecology-v5`.
//!
//! Renders solely from an immutable [`flife_render::v5_projection::V5RenderEpoch`],
//! never mutating or feeding back into simulation state (`INV-09`).
//!
//! Visual design:
//! - Pitch-black `#000000` darkfield void so swimming animals, hollow shells, bilateral
//!   spines, and predator-evasion exclusion moats read with razor contrast.
//! - Wide & mesoscopic zoom (`cell_r_px < 2.2`): crisp micro-particle splats with
//!   Reinhard soft HDR highlight roll-off and fine translucent bond filaments — zero
//!   chunky Voronoi mosaics and zero blurry fog haze.
//! - Close & microscopic zoom (`cell_r_px >= 2.2`): crisp 3D-shaded polarized biological
//!   spheres with heading-aligned equatorial membrane polarity, wet specular glint, and
//!   anti-aliased cytoskeletal bond filaments connecting actually bonded cell pairs.
//! - Honest scientific raw diagnostic views (`RawEnergy`, `RawChem`) per Gate G5.

use flife_render::v5_projection::V5RenderEpoch;

/// Maximum smooth zoom magnification (`120x` single-cell microscope view).
pub const V5_MAX_ZOOM: f64 = 120.0;

/// Presentation view style (pure `INV-09`; never affects physics).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum V5RenderStyle {
    /// Scale-adaptive biological darkfield: crisp micro-particles at wide/mid zoom,
    /// smoothly transitioning into polarized 3D spheres + bond filaments at close zoom.
    Darkfield,
    /// Polarized 3D spheres + bond filaments at close/mid zoom.
    Spheres,
    /// Crisp HDR micro-particle splats at all magnifications.
    Points,
    /// Honest scientific false-color view of conserved field energy `e` (Gate G5).
    RawEnergy,
    /// Honest scientific RGB view of 4D chemical scent field `M_0..M_3` (Gate G5).
    RawChem,
}

impl V5RenderStyle {
    /// Parse a CLI style name.
    #[must_use]
    pub fn from_name(name: &str) -> Option<Self> {
        match name {
            "darkfield" | "multiscale" => Some(Self::Darkfield),
            "spheres" => Some(Self::Spheres),
            "points" => Some(Self::Points),
            "raw-energy" | "energy" => Some(Self::RawEnergy),
            "raw-chem" | "chem" => Some(Self::RawChem),
            _ => None,
        }
    }
}

/// Camera and visual configuration for [`render_v5_rgba8`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct V5CameraStyle {
    /// Output image width in pixels.
    pub width: u32,
    /// Output image height in pixels.
    pub height: u32,
    /// Camera center in world units (`None` = world center).
    pub center: Option<[f64; 2]>,
    /// Magnification factor in `[1.0, 120.0]` (`1.0` = full world fits viewport).
    pub zoom: f64,
    /// Visual or raw diagnostic style.
    pub style: V5RenderStyle,
    /// Draw translucent cytoskeletal bond filaments between bonded pairs.
    pub show_bonds: bool,
    /// Draw static architectural barrier walls cleanly.
    pub show_barriers: bool,
    /// Optional subtle ambient field-energy glow behind organisms (`0.0` = pure black void).
    pub field_glow: f32,
}

impl Default for V5CameraStyle {
    fn default() -> Self {
        Self {
            width: 1024,
            height: 1024,
            center: None,
            zoom: 1.0,
            style: V5RenderStyle::Darkfield,
            show_bonds: true,
            show_barriers: true,
            field_glow: 0.0,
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
fn wrap_delta(d: f64, span: f64) -> f64 {
    let half = 0.5 * span;
    if d > half {
        d - span
    } else if d < -half {
        d + span
    } else {
        d
    }
}

struct ViewTransform {
    w: usize,
    h: usize,
    ww: f64,
    wh: f64,
    cx: f64,
    cy: f64,
    scale: f64,
    half_w: f64,
    half_h: f64,
    clamp_y: bool,
}

impl ViewTransform {
    fn new(epoch: &V5RenderEpoch, cam: &V5CameraStyle) -> Self {
        let w = (cam.width as usize).max(1);
        let h = (cam.height as usize).max(1);
        let ww = f64::from(epoch.world_width).max(1.0);
        let wh = f64::from(epoch.world_height).max(1.0);
        let zoom = cam.zoom.clamp(1.0, V5_MAX_ZOOM);
        let center = cam.center.unwrap_or([0.5 * ww, 0.5 * wh]);
        let cx = center[0].rem_euclid(ww);
        let cy = if epoch.clamp_y {
            center[1].clamp(0.0, wh)
        } else {
            center[1].rem_euclid(wh)
        };
        let base_scale = (w as f64 / ww).min(h as f64 / wh);
        let scale = base_scale * zoom;
        Self {
            w,
            h,
            ww,
            wh,
            cx,
            cy,
            scale,
            half_w: 0.5 * (w as f64),
            half_h: 0.5 * (h as f64),
            clamp_y: epoch.clamp_y,
        }
    }

    #[inline]
    fn world_to_screen(&self, wx: f64, wy: f64) -> (f64, f64) {
        let dx = wrap_delta(wx - self.cx, self.ww);
        let dy = if self.clamp_y {
            wy - self.cy
        } else {
            wrap_delta(wy - self.cy, self.wh)
        };
        (self.half_w + dx * self.scale, self.half_h + dy * self.scale)
    }

    #[inline]
    fn screen_to_world(&self, px: f64, py: f64) -> Option<(f64, f64)> {
        let wx = (self.cx + (px - self.half_w) / self.scale).rem_euclid(self.ww);
        let raw_y = self.cy + (py - self.half_h) / self.scale;
        let wy = if self.clamp_y {
            if raw_y < 0.0 || raw_y >= self.wh {
                return None;
            }
            raw_y
        } else {
            raw_y.rem_euclid(self.wh)
        };
        Some((wx, wy))
    }
}

#[inline]
#[expect(
    clippy::too_many_arguments,
    reason = "hot per-pixel bilinear field sampler"
)]
fn sample_plane_bilinear(
    plane: &[f32],
    gx: usize,
    gy: usize,
    ww: f64,
    wh: f64,
    clamp_y: bool,
    wx: f64,
    wy: f64,
) -> f32 {
    if gx == 0 || gy == 0 || plane.len() < gx * gy {
        return 0.0;
    }
    let ux = wx * (gx as f64 / ww) - 0.5;
    let uy = wy * (gy as f64 / wh) - 0.5;
    let ix0_i = ux.floor() as isize;
    let iy0_i = uy.floor() as isize;
    let fx = (ux - ix0_i as f64).clamp(0.0, 1.0) as f32;
    let fy = (uy - iy0_i as f64).clamp(0.0, 1.0) as f32;
    let ix0 = ix0_i.rem_euclid(gx as isize) as usize;
    let ix1 = (ix0 + 1) % gx;
    let (iy0, iy1) = if clamp_y {
        let a = iy0_i.clamp(0, gy as isize - 1) as usize;
        let b = (iy0_i + 1).clamp(0, gy as isize - 1) as usize;
        (a, b)
    } else {
        let a = iy0_i.rem_euclid(gy as isize) as usize;
        (a, (a + 1) % gy)
    };
    let v00 = plane[iy0 * gx + ix0];
    let v10 = plane[iy0 * gx + ix1];
    let v01 = plane[iy1 * gx + ix0];
    let v11 = plane[iy1 * gx + ix1];
    (1.0 - fx) * (1.0 - fy) * v00
        + fx * (1.0 - fy) * v10
        + (1.0 - fx) * fy * v01
        + fx * fy * v11
}

/// Render an immutable [`V5RenderEpoch`] into a tightly packed `RGBA8` sRGB framebuffer.
/// Pure `INV-09` projection: never mutates scientific state.
#[must_use]
pub fn render_v5_rgba8(epoch: &V5RenderEpoch, cam: V5CameraStyle) -> Vec<u8> {
    let vt = ViewTransform::new(epoch, &cam);
    let n_px = vt.w * vt.h;
    let mut lin = vec![0.0_f32; n_px * 3];

    let gx = epoch.grid_width as usize;
    let gy = epoch.grid_height as usize;

    // Raw scientific diagnostic modes (Gate G5)
    match cam.style {
        V5RenderStyle::RawEnergy => {
            let max_e = epoch
                .energy_plane
                .iter()
                .copied()
                .fold(1e-6_f32, f32::max);
            for py in 0..vt.h {
                for px in 0..vt.w {
                    if let Some((wx, wy)) = vt.screen_to_world(px as f64 + 0.5, py as f64 + 0.5) {
                        let b = sample_plane_bilinear(
                            &epoch.barrier_plane,
                            gx,
                            gy,
                            vt.ww,
                            vt.wh,
                            vt.clamp_y,
                            wx,
                            wy,
                        );
                        let base = (py * vt.w + px) * 3;
                        if cam.show_barriers && b >= 0.5 {
                            lin[base] = 0.08;
                            lin[base + 1] = 0.09;
                            lin[base + 2] = 0.11;
                        } else {
                            let e = sample_plane_bilinear(
                                &epoch.energy_plane,
                                gx,
                                gy,
                                vt.ww,
                                vt.wh,
                                vt.clamp_y,
                                wx,
                                wy,
                            );
                            let t = (e / max_e).clamp(0.0, 1.0).powf(0.55);
                            lin[base] = (0.04 + 0.96 * t * t).clamp(0.0, 1.0);
                            lin[base + 1] = (0.06 + 0.84 * t).clamp(0.0, 1.0);
                            lin[base + 2] = (0.14 + 0.72 * (t * (1.2 - 0.5 * t))).clamp(0.0, 1.0);
                        }
                    }
                }
            }
            return linear_to_rgba8(&lin, n_px, false);
        }
        V5RenderStyle::RawChem => {
            let max_c = epoch
                .chem_planes
                .iter()
                .flat_map(|p| p.iter())
                .map(|v| v.abs())
                .fold(1e-6_f32, f32::max);
            for py in 0..vt.h {
                for px in 0..vt.w {
                    if let Some((wx, wy)) = vt.screen_to_world(px as f64 + 0.5, py as f64 + 0.5) {
                        let base = (py * vt.w + px) * 3;
                        let b = sample_plane_bilinear(
                            &epoch.barrier_plane,
                            gx,
                            gy,
                            vt.ww,
                            vt.wh,
                            vt.clamp_y,
                            wx,
                            wy,
                        );
                        if cam.show_barriers && b >= 0.5 {
                            lin[base] = 0.08;
                            lin[base + 1] = 0.09;
                            lin[base + 2] = 0.11;
                        } else {
                            let c0 = sample_plane_bilinear(
                                &epoch.chem_planes[0],
                                gx,
                                gy,
                                vt.ww,
                                vt.wh,
                                vt.clamp_y,
                                wx,
                                wy,
                            ) / max_c;
                            let c1 = sample_plane_bilinear(
                                &epoch.chem_planes[1],
                                gx,
                                gy,
                                vt.ww,
                                vt.wh,
                                vt.clamp_y,
                                wx,
                                wy,
                            ) / max_c;
                            let c2 = sample_plane_bilinear(
                                &epoch.chem_planes[2],
                                gx,
                                gy,
                                vt.ww,
                                vt.wh,
                                vt.clamp_y,
                                wx,
                                wy,
                            ) / max_c;
                            let c3 = sample_plane_bilinear(
                                &epoch.chem_planes[3],
                                gx,
                                gy,
                                vt.ww,
                                vt.wh,
                                vt.clamp_y,
                                wx,
                                wy,
                            ) / max_c;
                            lin[base] = (c0.max(0.0) + 0.5 * (-c2).max(0.0) + 0.35 * c3.abs())
                                .powf(0.65);
                            lin[base + 1] = (c1.max(0.0) + 0.5 * (-c0).max(0.0) + 0.35 * c3.abs())
                                .powf(0.65);
                            lin[base + 2] = (c2.max(0.0) + 0.5 * (-c1).max(0.0) + 0.45 * c3.abs())
                                .powf(0.65);
                        }
                    }
                }
            }
            return linear_to_rgba8(&lin, n_px, false);
        }
        _ => {}
    }

    // 1) Background pass: pitch-black darkfield void + optional subtle field glow + crisp walls
    let has_barriers = cam.show_barriers && epoch.barrier_plane.iter().any(|&v| v >= 0.5);
    let field_glow = cam.field_glow.clamp(0.0, 0.5);
    if has_barriers || field_glow > 1e-4 {
        let e_norm = if field_glow > 1e-4 {
            let mut sum = 0.0_f64;
            let mut cnt = 0_usize;
            for (k, &v) in epoch.energy_plane.iter().enumerate() {
                if epoch.barrier_plane.get(k).copied().unwrap_or(0.0) < 0.5 {
                    sum += f64::from(v);
                    cnt += 1;
                }
            }
            ((sum / (cnt.max(1) as f64)) * 3.0).max(1e-3) as f32
        } else {
            1.0
        };
        for py in 0..vt.h {
            for px in 0..vt.w {
                if let Some((wx, wy)) = vt.screen_to_world(px as f64 + 0.5, py as f64 + 0.5) {
                    let base = (py * vt.w + px) * 3;
                    if has_barriers {
                        let ix = ((wx * gx as f64 / vt.ww).floor() as isize)
                            .rem_euclid(gx as isize) as usize;
                        let iy = if vt.clamp_y {
                            (wy * gy as f64 / vt.wh).floor().clamp(0.0, (gy - 1) as f64) as usize
                        } else {
                            ((wy * gy as f64 / vt.wh).floor() as isize)
                                .rem_euclid(gy as isize) as usize
                        };
                        if epoch.barrier_plane[iy * gx + ix] >= 0.5 {
                            // Check 4-neighbor open edge for crisp machined architectural rim
                            let l = epoch.barrier_plane[iy * gx + ((ix + gx - 1) % gx)] < 0.5;
                            let r = epoch.barrier_plane[iy * gx + ((ix + 1) % gx)] < 0.5;
                            let u = if vt.clamp_y {
                                iy > 0 && epoch.barrier_plane[(iy - 1) * gx + ix] < 0.5
                            } else {
                                epoch.barrier_plane[((iy + gy - 1) % gy) * gx + ix] < 0.5
                            };
                            let d = if vt.clamp_y {
                                iy + 1 < gy && epoch.barrier_plane[(iy + 1) * gx + ix] < 0.5
                            } else {
                                epoch.barrier_plane[((iy + 1) % gy) * gx + ix] < 0.5
                            };
                            if l || r || u || d {
                                lin[base] = 0.14;
                                lin[base + 1] = 0.16;
                                lin[base + 2] = 0.21;
                            } else {
                                lin[base] = 0.042;
                                lin[base + 1] = 0.048;
                                lin[base + 2] = 0.062;
                            }
                            continue;
                        }
                    }
                    if field_glow > 1e-4 {
                        let e = sample_plane_bilinear(
                            &epoch.energy_plane,
                            gx,
                            gy,
                            vt.ww,
                            vt.wh,
                            vt.clamp_y,
                            wx,
                            wy,
                        );
                        let g = (e / (e + e_norm)).clamp(0.0, 1.0) * field_glow;
                        lin[base] = g * 0.22;
                        lin[base + 1] = g * 0.34;
                        lin[base + 2] = g * 0.46;
                    }
                }
            }
        }
    }

    let cell_r_px = (f64::from(epoch.cell_radius) * vt.scale) as f32;
    let use_spheres = match cam.style {
        V5RenderStyle::Spheres => cell_r_px >= 1.5,
        V5RenderStyle::Points => false,
        _ => cell_r_px >= 2.2,
    };

    // 2) Cytoskeletal bond filaments underneath cells (pure INV-09 from symmetric bond graph)
    if cam.show_bonds && cell_r_px >= 0.55 {
        let half_thick = if use_spheres {
            (cell_r_px * 0.24).clamp(0.65, 6.0)
        } else {
            (cell_r_px * 0.42).clamp(0.55, 1.35)
        };
        let bond_alpha = if use_spheres {
            0.62_f32
        } else {
            ((cell_r_px - 0.50) / 1.70).clamp(0.18, 0.48)
        };
        let n_cells = epoch.cells.len();
        let max_dx = 0.25 * vt.ww;
        let max_dy = 0.25 * vt.wh;
        let margin = f64::from(half_thick) + 4.0;
        let w_f = vt.w as f64;
        let h_f = vt.h as f64;

        for (i, ci) in epoch.cells.iter().enumerate() {
            let (sx0, sy0) = vt.world_to_screen(f64::from(ci.position[0]), f64::from(ci.position[1]));
            for &bs in &ci.bond_slots {
                let j = bs as usize;
                if j <= i || j >= n_cells {
                    continue;
                }
                let cj = &epoch.cells[j];
                // Skip non-local wrap jumps across viewport edges
                let dx_w = wrap_delta(f64::from(cj.position[0]) - f64::from(ci.position[0]), vt.ww);
                let dy_w = if vt.clamp_y {
                    f64::from(cj.position[1]) - f64::from(ci.position[1])
                } else {
                    wrap_delta(f64::from(cj.position[1]) - f64::from(ci.position[1]), vt.wh)
                };
                if dx_w.abs() > max_dx || dy_w.abs() > max_dy {
                    continue;
                }
                let sx1 = sx0 + dx_w * vt.scale;
                let sy1 = sy0 + dy_w * vt.scale;
                // Viewport cull
                let min_x = sx0.min(sx1) - margin;
                let max_x = sx0.max(sx1) + margin;
                let min_y = sy0.min(sy1) - margin;
                let max_y = sy0.max(sy1) + margin;
                if max_x < 0.0 || min_x >= w_f || max_y < 0.0 || min_y >= h_f {
                    continue;
                }
                let col = [
                    0.5 * (ci.rgb[0] + cj.rgb[0]) * 0.82 + 0.10,
                    0.5 * (ci.rgb[1] + cj.rgb[1]) * 0.82 + 0.10,
                    0.5 * (ci.rgb[2] + cj.rgb[2]) * 0.82 + 0.10,
                ];
                draw_capsule_additive(
                    &mut lin,
                    vt.w,
                    vt.h,
                    sx0 as f32,
                    sy0 as f32,
                    sx1 as f32,
                    sy1 as f32,
                    half_thick,
                    col,
                    bond_alpha,
                );
            }
        }
    }

    // 3) Organisms: crisp micro-particle splats at wide/mid zoom, polarized 3D spheres at close zoom
    let w_f = vt.w as f64;
    let h_f = vt.h as f64;
    if use_spheres {
        let r = (cell_r_px * 0.94).max(1.6);
        let pad = f64::from(r) + 2.0;
        // Key light & half-vector for crisp wet microscopic illumination
        let lx = -0.40_f32;
        let ly = -0.50_f32;
        let lz = 0.768_f32;
        // H = normalize(L + (0,0,1))
        let hx = -0.219_f32;
        let hy = -0.274_f32;
        let hz = 0.936_f32;

        for c in &epoch.cells {
            let (sx, sy) = vt.world_to_screen(f64::from(c.position[0]), f64::from(c.position[1]));
            if !sx.is_finite()
                || !sy.is_finite()
                || sx + pad < 0.0
                || sx - pad >= w_f
                || sy + pad < 0.0
                || sy - pad >= h_f
            {
                continue;
            }
            let x0_i = ((sx - pad).floor() as isize).max(0);
            let x1_i = ((sx + pad).ceil() as isize).min(vt.w as isize - 1);
            let y0_i = ((sy - pad).floor() as isize).max(0);
            let y1_i = ((sy + pad).ceil() as isize).min(vt.h as isize - 1);
            if x0_i > x1_i || y0_i > y1_i {
                continue;
            }
            let (x0, x1, y0, y1) = (x0_i as usize, x1_i as usize, y0_i as usize, y1_i as usize);
            let ch = c.heading.cos();
            let sh = c.heading.sin();
            let inv_r = 1.0 / r;
            let armor_sheen = ((c.role[2] - 0.35) / 0.65).clamp(0.0, 1.0);
            let spec_str = 0.36 + 0.24 * armor_sheen;

            for py in y0..=y1 {
                let dy = (py as f32 + 0.5) - sy as f32;
                let row = py * vt.w;
                for px in x0..=x1 {
                    let dx = (px as f32 + 0.5) - sx as f32;
                    let dist = dx.hypot(dy);
                    if dist >= r + 0.9 {
                        continue;
                    }
                    let aa = ((r + 0.45 - dist) * 1.15).clamp(0.0, 1.0);
                    if aa <= 0.0 {
                        continue;
                    }
                    let ux = (dx * inv_r).clamp(-1.0, 1.0);
                    let uy = (dy * inv_r).clamp(-1.0, 1.0);
                    let r2 = (ux * ux + uy * uy).min(0.999);
                    let uz = (1.0 - r2).sqrt();

                    // Heading-aligned biological polarity (dark equatorial seam + anterior cap)
                    let along = ux * ch + uy * sh;
                    let crease = (-((along / 0.14).powi(2))).exp();
                    let polarity = (if along >= 0.0 {
                        1.0 + 0.14 * along
                    } else {
                        1.0 + 0.22 * along
                    }) * (1.0 - 0.28 * crease);

                    let ndl = (ux * lx + uy * ly + uz * lz).max(0.0);
                    let ndh = (ux * hx + uy * hy + uz * hz).max(0.0);
                    let diffuse = 0.26 + 0.74 * ndl;
                    let spec = spec_str * ndh.powi(20);
                    let rim = (0.14 + 0.12 * armor_sheen) * (1.0 - uz).powi(2);

                    let sr = (c.rgb[0] * diffuse * polarity + spec + rim * (0.55 + 0.45 * c.rgb[0]))
                        .clamp(0.0, 1.35);
                    let sg = (c.rgb[1] * diffuse * polarity + spec + rim * (0.55 + 0.45 * c.rgb[1]))
                        .clamp(0.0, 1.35);
                    let sb = (c.rgb[2] * diffuse * polarity + spec + rim * (0.55 + 0.45 * c.rgb[2]))
                        .clamp(0.0, 1.35);

                    let base = (row + px) * 3;
                    let inv_a = 1.0 - aa;
                    lin[base] = lin[base] * inv_a + sr * aa;
                    lin[base + 1] = lin[base + 1] * inv_a + sg * aa;
                    lin[base + 2] = lin[base + 2] * inv_a + sb * aa;
                }
            }
        }
        linear_to_rgba8(&lin, n_px, true)
    } else {
        // Wide & mesoscopic crisp darkfield micro-particle splats (zero Voronoi bloat!)
        let r = (cell_r_px * 1.08).clamp(0.82, 2.55);
        let pad = f64::from(r) + 1.5;
        let inv_r2 = 1.0 / (r * r);
        // Scale per-splat intensity gently at sub-pixel zoom so dense colonies shine cleanly
        let gain = (0.98 + 0.42 * (cell_r_px / 1.5).clamp(0.0, 1.0)) * (r.min(1.3) / 1.3).max(0.82);

        for c in &epoch.cells {
            let (sx, sy) = vt.world_to_screen(f64::from(c.position[0]), f64::from(c.position[1]));
            if !sx.is_finite()
                || !sy.is_finite()
                || sx + pad < 0.0
                || sx - pad >= w_f
                || sy + pad < 0.0
                || sy - pad >= h_f
            {
                continue;
            }
            let x0_i = ((sx - pad).floor() as isize).max(0);
            let x1_i = ((sx + pad).ceil() as isize).min(vt.w as isize - 1);
            let y0_i = ((sy - pad).floor() as isize).max(0);
            let y1_i = ((sy + pad).ceil() as isize).min(vt.h as isize - 1);
            if x0_i > x1_i || y0_i > y1_i {
                continue;
            }
            let (x0, x1, y0, y1) = (x0_i as usize, x1_i as usize, y0_i as usize, y1_i as usize);

            for py in y0..=y1 {
                let dy = (py as f32 + 0.5) - sy as f32;
                let dy2 = dy * dy;
                let row = py * vt.w;
                for px in x0..=x1 {
                    let dx = (px as f32 + 0.5) - sx as f32;
                    let u2 = (dx * dx + dy2) * inv_r2;
                    if u2 >= 1.0 {
                        continue;
                    }
                    let w_splat = (1.0 - u2) * (1.0 - u2).sqrt() * gain;
                    let base = (row + px) * 3;
                    // Soft screen-additive accumulation preserves vivid hue without clipping to flat white
                    lin[base] += c.rgb[0] * w_splat;
                    lin[base + 1] += c.rgb[1] * w_splat;
                    lin[base + 2] += c.rgb[2] * w_splat;
                }
            }
        }
        linear_to_rgba8(&lin, n_px, true)
    }
}

#[allow(clippy::too_many_arguments)]
fn draw_capsule_additive(
    lin: &mut [f32],
    w: usize,
    h: usize,
    x0: f32,
    y0: f32,
    x1: f32,
    y1: f32,
    half_thick: f32,
    col: [f32; 3],
    alpha: f32,
) {
    if !x0.is_finite() || !y0.is_finite() || !x1.is_finite() || !y1.is_finite() {
        return;
    }
    let min_x_i = ((x0.min(x1) - half_thick - 1.0).floor() as isize).max(0);
    let max_x_i = ((x0.max(x1) + half_thick + 1.0).ceil() as isize).min(w as isize - 1);
    let min_y_i = ((y0.min(y1) - half_thick - 1.0).floor() as isize).max(0);
    let max_y_i = ((y0.max(y1) + half_thick + 1.0).ceil() as isize).min(h as isize - 1);
    if min_x_i > max_x_i || min_y_i > max_y_i {
        return;
    }
    let (min_x, max_x, min_y, max_y) = (
        min_x_i as usize,
        max_x_i as usize,
        min_y_i as usize,
        max_y_i as usize,
    );
    let abx = x1 - x0;
    let aby = y1 - y0;
    let ab2 = (abx * abx + aby * aby).max(1e-6);
    let inv_ab2 = 1.0 / ab2;
    let inv_ht = 1.0 / half_thick.max(0.25);

    for py in min_y..=max_y {
        let p_y = py as f32 + 0.5;
        let row = py * w;
        for px in min_x..=max_x {
            let p_x = px as f32 + 0.5;
            let t = (((p_x - x0) * abx + (p_y - y0) * aby) * inv_ab2).clamp(0.0, 1.0);
            let cx = x0 + t * abx;
            let cy = y0 + t * aby;
            let d = (p_x - cx).hypot(p_y - cy) * inv_ht;
            if d >= 1.25 {
                continue;
            }
            let cov = (1.0 - (d / 1.25).powi(2)).max(0.0) * alpha;
            let base = (row + px) * 3;
            lin[base] += col[0] * cov;
            lin[base + 1] += col[1] * cov;
            lin[base + 2] += col[2] * cov;
        }
    }
}

fn linear_to_rgba8(lin: &[f32], n_px: usize, tonemap: bool) -> Vec<u8> {
    let mut out = vec![0_u8; n_px * 4];
    for i in 0..n_px {
        let b3 = i * 3;
        let b4 = i * 4;
        let (r, g, b) = if tonemap {
            // Hue-preserving luminance Reinhard shoulder: keeps jewel saturation vibrant
            let rr = lin[b3].max(0.0);
            let gg = lin[b3 + 1].max(0.0);
            let bb = lin[b3 + 2].max(0.0);
            let lum = 0.2126 * rr + 0.7152 * gg + 0.0722 * bb;
            if lum > 1e-6 {
                let mapped = lum / (1.0 + 0.42 * lum);
                let s = mapped / lum;
                (rr * s, gg * s, bb * s)
            } else {
                (0.0, 0.0, 0.0)
            }
        } else {
            (lin[b3], lin[b3 + 1], lin[b3 + 2])
        };
        out[b4] = to_u8_srgb(r);
        out[b4 + 1] = to_u8_srgb(g);
        out[b4 + 2] = to_u8_srgb(b);
        out[b4 + 3] = 255;
    }
    out
}
