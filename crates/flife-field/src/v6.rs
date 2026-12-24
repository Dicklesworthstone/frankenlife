//! 12-plane F32 continuum field + 2D viscous fluid + 3-level vision mipmap pyramid
//! for `field-ecology-v6` ("Continuum Protoplasm").
//!
//! Dynamic planes (`V6_FIELD_PLANES = 12`):
//! - `0`: `E_ambient` — conserved primary ambient energy (`>= 0`)
//! - `1`: `E_organic` — conserved secreted & corpse organic energy (`>= 0`)
//! - `2..10`: `M[0..8]` — 8 signed continuous chemical morphogen / warfare / cross-feeding channels
//! - `10`: `u_x` — viscous continuum fluid x-velocity
//! - `11`: `u_y` — viscous continuum fluid y-velocity
//!
//! Static / per-tick auxiliary buffers:
//! - `barrier: Vec<u8>` (`0` = open, `1` = solid Neumann wall)
//! - `density: Vec<f32>` (cell biomass occupancy per cell for canopy shading & far vision)
//! - `L1` (`w/2 x h/2`) and `L2` (`w/4 x h/4`) binomial-smoothed vision mipmaps over the
//!   11 sensory planes `[E_amb, E_org, M[0..8], density]`.

use core::f64::consts::TAU;

use flife_core::CoreError;
use flife_core::model::{V6_CHEM_CHANNELS, V6_FIELD_PLANES};
use flife_core::v6::V6Config;

/// Plane index of conserved ambient food energy.
pub const V6_PLANE_E_AMB: usize = 0;
/// Plane index of conserved secreted/corpse organic energy.
pub const V6_PLANE_E_ORG: usize = 1;
/// First plane index of the 8 signed chemical channels `M[0..8]`.
pub const V6_PLANE_CHEM0: usize = 2;
/// Plane index of viscous fluid `u_x`.
pub const V6_PLANE_UX: usize = 10;
/// Plane index of viscous fluid `u_y`.
pub const V6_PLANE_UY: usize = 11;
/// Number of dynamic F32 field planes (`12`).
pub const V6_PLANES: usize = V6_FIELD_PLANES as usize;
/// Number of chemical channels (`8`).
pub const V6_CHEM: usize = V6_CHEM_CHANNELS as usize;
/// Number of vision mipmap channels (`E_amb`, `E_org`, `M[0..8]`, `density` = `11`).
pub const V6_VISION_PLANES: usize = 11;

/// Authoritative planar F32 continuum state for `field-ecology-v6`.
#[derive(Debug, Clone)]
pub struct V6FieldState {
    /// Grid width `gx`.
    pub width: usize,
    /// Grid height `gy`.
    pub height: usize,
    /// World width `W` in world units.
    pub world_w: f64,
    /// World height `H` in world units.
    pub world_h: f64,
    /// Dynamic planar buffer of length `12 * gx * gy`.
    pub planes: Vec<f32>,
    /// Static Neumann barrier mask (`0` = open, `1` = wall), length `gx * gy`.
    pub barrier: Vec<u8>,
    /// Per-tick cell biomass occupancy map, length `gx * gy`.
    pub density: Vec<f32>,
    /// Level-1 vision mipmap (`11 * (gx/2) * (gy/2)`).
    pub mip_l1: Vec<f32>,
    /// Level-2 vision mipmap (`11 * (gx/4) * (gy/4)`).
    pub mip_l2: Vec<f32>,
    /// Scratch buffer for transport ping-pong (`12 * gx * gy`).
    scratch: Vec<f32>,
    /// Whether Y boundaries are solid benthic floor/ceiling (`layout == "benthic"`).
    pub clamp_y: bool,
    /// Number of open (non-barrier) grid cells.
    pub open_cells: usize,
}

/// Summary of conserved energy transitions from one `step_field` call.
#[derive(Debug, Clone, Copy, Default)]
pub struct V6FieldStepLedger {
    /// Exact primary energy injected into `E_ambient` (`C.17`).
    pub injected: f64,
    /// Energy dissipated by ambient + organic decay.
    pub decayed: f64,
}

/// Multi-scale sample read at an organism's position & heading.
#[derive(Debug, Clone, Copy, Default)]
pub struct V6VisionSample {
    /// Local `L0` ambient energy density.
    pub l0_e_amb: f32,
    /// Local `L0` organic energy density.
    pub l0_e_org: f32,
    /// Local `L0` 8D chemical vector `M[0..8]`.
    pub l0_chem: [f32; V6_CHEM],
    /// Local `L0` chemical gradient `dM/dx`, `dM/dy` (`8` channels).
    pub l0_chem_gx: [f32; V6_CHEM],
    /// Local `L0` chemical y-gradient.
    pub l0_chem_gy: [f32; V6_CHEM],
    /// Local viscous fluid velocity `(u_x, u_y)`.
    pub fluid_u: [f32; 2],
    /// Mid-scale `L1` total food (`E_amb + E_org`) gradient `(gx, gy)`.
    pub l1_e_grad: [f32; 2],
    /// Mid-scale `L1` affinity-projected chemical gradient `(gx, gy)`.
    pub l1_chem_grad: [f32; 2],
    /// Far-scale `L2` ambient + organic energy.
    pub l2_e_amb: f32,
    /// Far-scale `L2` organic energy.
    pub l2_e_org: f32,
    /// Far-scale `L2` food gradient `(gx, gy)`.
    pub l2_e_grad: [f32; 2],
    /// Far-scale `L2` affinity-projected chemical value & gradient.
    pub l2_chem_compat: f32,
    /// Far-scale `L2` affinity-projected chemical gradient `(gx, gy)`.
    pub l2_chem_grad: [f32; 2],
    /// Far-scale `L2` biomass density gradient `(gx, gy)`.
    pub l2_dens_grad: [f32; 2],
}

impl V6FieldState {
    /// Allocate and initialize the 12-plane field + barrier layout.
    ///
    /// # Errors
    /// Returns [`CoreError`] if dimensions are invalid.
    pub fn new(
        width: usize,
        height: usize,
        world_w: f64,
        world_h: f64,
        v6: &V6Config,
        initial_ambient_energy: f32,
    ) -> Result<Self, CoreError> {
        if width < 16 || height < 16 {
            return Err(CoreError::LayoutMismatch {
                buffer: "v6 field",
                detail: format!("grid {width}x{height} below minimum 16x16"),
            });
        }
        let n = width * height;
        let mut barrier = vec![0_u8; n];
        let clamp_y = v6.fluid.layout == "benthic";
        if v6.fluid.layout == "chambers" {
            build_chambers_mask(&mut barrier, width, height, v6);
        } else if clamp_y {
            // Solid benthic floor (bottom 2 rows) and ceiling (top 1 row)
            for x in 0..width {
                barrier[x] = 1;
                barrier[(height - 1) * width + x] = 1;
            }
        }
        let open_cells = barrier.iter().filter(|&&b| b == 0).count().max(1);

        let mut planes = vec![0.0_f32; V6_PLANES * n];
        for (i, &b) in barrier.iter().enumerate() {
            if b == 0 {
                planes[i] = initial_ambient_energy.max(0.0);
            }
        }
        let w1 = (width / 2).max(1);
        let h1 = (height / 2).max(1);
        let w2 = (w1 / 2).max(1);
        let h2 = (h1 / 2).max(1);

        let mut state = Self {
            width,
            height,
            world_w,
            world_h,
            planes,
            barrier,
            density: vec![0.0_f32; n],
            mip_l1: vec![0.0_f32; V6_VISION_PLANES * w1 * h1],
            mip_l2: vec![0.0_f32; V6_VISION_PLANES * w2 * h2],
            scratch: vec![0.0_f32; V6_PLANES * n],
            clamp_y,
            open_cells,
        };
        state.rebuild_vision_pyramid();
        Ok(state)
    }

    /// Total cell count `gx * gy`.
    #[inline]
    #[must_use]
    pub const fn cell_count(&self) -> usize {
        self.width * self.height
    }

    /// Read slice of one dynamic plane `p in 0..12`.
    #[inline]
    #[must_use]
    pub fn plane(&self, p: usize) -> &[f32] {
        let n = self.cell_count();
        &self.planes[p * n..(p + 1) * n]
    }

    /// Mutable slice of one dynamic plane `p in 0..12`.
    #[inline]
    pub fn plane_mut(&mut self, p: usize) -> &mut [f32] {
        let n = self.cell_count();
        &mut self.planes[p * n..(p + 1) * n]
    }

    /// Total conserved energy across both `E_ambient` and `E_organic` in F64.
    #[must_use]
    pub fn total_conserved_energy(&self) -> f64 {
        let n = self.cell_count();
        let mut sum = 0.0_f64;
        for i in 0..n {
            sum += f64::from(self.planes[i]) + f64::from(self.planes[n + i]);
        }
        sum
    }

    /// Mean fluid RMS velocity magnitude (for telemetry & scorecard).
    #[must_use]
    pub fn rms_fluid_speed(&self) -> f64 {
        let n = self.cell_count();
        let ux = &self.planes[V6_PLANE_UX * n..(V6_PLANE_UX + 1) * n];
        let uy = &self.planes[V6_PLANE_UY * n..(V6_PLANE_UY + 1) * n];
        let mut s2 = 0.0_f64;
        for i in 0..n {
            if self.barrier[i] == 0 {
                let x = f64::from(ux[i]);
                let y = f64::from(uy[i]);
                s2 += x * x + y * y;
            }
        }
        (s2 / self.open_cells as f64).sqrt()
    }

    /// Advance the 12-plane field by one tick `dt`:
    /// 1. Conservative finite-volume upwind advection by fluid `(u_x, u_y)` (exact flux balance).
    /// 2. Subcycled positive 5-point Neumann diffusion for `E_amb`, `E_org`, `M[0..8]`, and fluid `(u_x, u_y)`.
    /// 3. Exact exponential decay of `E_amb`, `E_org`, `M[0..8]`, and fluid damping.
    /// 4. Exact `C.17` normalized ambient energy injection.
    pub fn step_field(
        &mut self,
        tick: u64,
        dt: f64,
        energy_diffusion: f64,
        ambient_decay: f64,
        v6: &V6Config,
    ) -> V6FieldStepLedger {
        let w = self.width;
        let h = self.height;
        let n = w * h;
        let dx = self.world_w / w as f64;
        let dy = self.world_h / h as f64;
        let inv_dx = (1.0 / dx) as f32;
        let inv_dy = (1.0 / dy) as f32;
        let dt_f = dt as f32;
        let adv_scale = if v6.fluid.fluid_enabled {
            v6.fluid.field_advection as f32
        } else {
            0.0
        };

        // 1) Exact flux-conservative upwind advection on planes 0..10 (E_amb, E_org, M[0..8])
        if adv_scale > 0.0 {
            let max_cfl = 0.20_f32;
            self.scratch[..10 * n].copy_from_slice(&self.planes[..10 * n]);
            let ux_off = V6_PLANE_UX * n;
            let uy_off = V6_PLANE_UY * n;

            for y in 0..h {
                let yn = if self.clamp_y {
                    (y + 1).min(h - 1)
                } else {
                    (y + 1) % h
                };
                for x in 0..w {
                    let i = y * w + x;
                    if self.barrier[i] != 0 {
                        continue;
                    }
                    // +X face between i and ir
                    let xr = (x + 1) % w;
                    let ir = y * w + xr;
                    if self.barrier[ir] == 0 {
                        let u_face =
                            0.5 * (self.planes[ux_off + i] + self.planes[ux_off + ir]) * adv_scale;
                        let cfl = (u_face * dt_f * inv_dx).clamp(-max_cfl, max_cfl);
                        if cfl != 0.0 {
                            let src_idx = if cfl > 0.0 { i } else { ir };
                            for p in 0..10 {
                                let base = p * n;
                                let flux = self.planes[base + src_idx] * cfl;
                                self.scratch[base + i] -= flux;
                                self.scratch[base + ir] += flux;
                            }
                        }
                    }
                    // +Y face between i and id
                    if !self.clamp_y || y + 1 < h {
                        let id = yn * w + x;
                        if self.barrier[id] == 0 {
                            let v_face = 0.5
                                * (self.planes[uy_off + i] + self.planes[uy_off + id])
                                * adv_scale;
                            let cfl = (v_face * dt_f * inv_dy).clamp(-max_cfl, max_cfl);
                            if cfl != 0.0 {
                                let src_idx = if cfl > 0.0 { i } else { id };
                                for p in 0..10 {
                                    let base = p * n;
                                    let flux = self.planes[base + src_idx] * cfl;
                                    self.scratch[base + i] -= flux;
                                    self.scratch[base + id] += flux;
                                }
                            }
                        }
                    }
                }
            }
            self.planes[..10 * n].copy_from_slice(&self.scratch[..10 * n]);
            // Guard against -0.0 or tiny sub-ULP rounding on nonnegative energy planes
            for v in self.planes.iter_mut().take(2 * n) {
                if *v < 0.0 {
                    *v = 0.0;
                }
            }
        }

        // 2) Positive 5-point Neumann diffusion (subcycled to keep alpha <= 0.20)
        let inv_h2 = 1.0 / (dx * dx).min(dy * dy);
        let diff_e = energy_diffusion.max(0.0);
        let diff_c = if v6.fluid.chem_enabled {
            v6.fluid.chem_diffusion.max(0.0)
        } else {
            0.0
        };
        let diff_u = if v6.fluid.fluid_enabled {
            v6.fluid.fluid_viscosity.max(0.0)
        } else {
            0.0
        };

        // Energy planes (0..2)
        self.diffuse_planes(0..2, diff_e, dt, inv_h2);
        // Chemical planes (2..10)
        if v6.fluid.chem_enabled {
            self.diffuse_planes(2..10, diff_c, dt, inv_h2);
        }
        // Viscous fluid velocity planes (10..12)
        if v6.fluid.fluid_enabled {
            self.diffuse_planes(10..12, diff_u, dt, inv_h2);
        }

        // 3) Exact exponential decay & fluid damping
        let keep_amb = (-ambient_decay.max(0.0) * dt).exp() as f32;
        let keep_org = (-v6.ecology.organic_decay_per_second.max(0.0) * dt).exp() as f32;
        let keep_chem = if v6.fluid.chem_enabled {
            (-v6.fluid.chem_decay_per_second.max(0.0) * dt).exp() as f32
        } else {
            0.0_f32
        };
        let keep_u = if v6.fluid.fluid_enabled {
            (-v6.fluid.fluid_damping.max(0.0) * dt).exp() as f32
        } else {
            0.0_f32
        };

        let mut decayed = 0.0_f64;
        for i in 0..n {
            if self.barrier[i] != 0 {
                for p in 0..V6_PLANES {
                    self.planes[p * n + i] = 0.0;
                }
                continue;
            }
            let e0 = self.planes[i];
            let e0_next = (e0 * keep_amb).max(0.0);
            decayed += f64::from(e0) - f64::from(e0_next);
            self.planes[i] = e0_next;

            let e1 = self.planes[n + i];
            let e1_next = (e1 * keep_org).max(0.0);
            decayed += f64::from(e1) - f64::from(e1_next);
            self.planes[n + i] = e1_next;

            for c in 0..V6_CHEM {
                let idx = (V6_PLANE_CHEM0 + c) * n + i;
                self.planes[idx] = (self.planes[idx] * keep_chem).clamp(-64.0, 64.0);
            }
            self.planes[V6_PLANE_UX * n + i] =
                (self.planes[V6_PLANE_UX * n + i] * keep_u).clamp(-20.0, 20.0);
            self.planes[V6_PLANE_UY * n + i] =
                (self.planes[V6_PLANE_UY * n + i] * keep_u).clamp(-20.0, 20.0);
        }

        // 4) Exact C.17 normalized ambient primary energy injection
        let injected = self.inject_ambient_sources(tick, dt, v6);

        V6FieldStepLedger { injected, decayed }
    }

    fn diffuse_planes(&mut self, planes: core::ops::Range<usize>, diff: f64, dt: f64, inv_h2: f64) {
        if diff <= 0.0 {
            return;
        }
        let total_alpha = diff * dt * inv_h2;
        let substeps = ((total_alpha / 0.20).ceil() as usize).clamp(1, 16);
        let alpha = (total_alpha / substeps as f64).min(0.22) as f32;
        let w = self.width;
        let h = self.height;
        let n = w * h;

        for _ in 0..substeps {
            for p in planes.clone() {
                let base = p * n;
                for y in 0..h {
                    let yu = if self.clamp_y {
                        y.saturating_sub(1)
                    } else {
                        (y + h - 1) % h
                    };
                    let yd = if self.clamp_y {
                        (y + 1).min(h - 1)
                    } else {
                        (y + 1) % h
                    };
                    for x in 0..w {
                        let i = y * w + x;
                        if self.barrier[i] != 0 {
                            self.scratch[base + i] = 0.0;
                            continue;
                        }
                        let c = self.planes[base + i];
                        let xl = (x + w - 1) % w;
                        let xr = (x + 1) % w;
                        let il = y * w + xl;
                        let ir = y * w + xr;
                        let iu = yu * w + x;
                        let id = yd * w + x;
                        // Neumann zero-flux reflection on solid neighbors
                        let vl = if self.barrier[il] == 0 {
                            self.planes[base + il]
                        } else {
                            c
                        };
                        let vr = if self.barrier[ir] == 0 {
                            self.planes[base + ir]
                        } else {
                            c
                        };
                        let vu = if self.barrier[iu] == 0 {
                            self.planes[base + iu]
                        } else {
                            c
                        };
                        let vd = if self.barrier[id] == 0 {
                            self.planes[base + id]
                        } else {
                            c
                        };
                        self.scratch[base + i] = c + alpha * (vl + vr + vu + vd - 4.0 * c);
                    }
                }
                self.planes[base..base + n].copy_from_slice(&self.scratch[base..base + n]);
            }
        }
    }

    fn inject_ambient_sources(&mut self, tick: u64, dt: f64, v6: &V6Config) -> f64 {
        let eco = &v6.ecology;
        if eco.power_per_area <= 0.0 {
            return 0.0;
        }
        let w = self.width;
        let h = self.height;
        let n = w * h;
        let cell_area = (self.world_w / w as f64) * (self.world_h / h as f64);
        let target_total = eco.power_per_area * (self.open_cells as f64 * cell_area) * dt;
        if target_total <= 0.0 {
            return 0.0;
        }

        let t = tick as f64 * dt;
        let weights = &mut self.scratch[..n];
        let mut w_sum = 0.0_f64;

        match eco.resource_mode.as_str() {
            "sunlight" => {
                let shade = eco.canopy_shading.max(0.0);
                let dy = self.world_h / h as f64;
                for x in 0..w {
                    let mut optical_depth = 0.0_f64;
                    for y in 0..h {
                        let i = y * w + x;
                        if self.barrier[i] != 0 {
                            weights[i] = 0.0;
                            continue;
                        }
                        let depth_norm = (y as f64 + 0.5) / h as f64;
                        let atten = (-2.2 * depth_norm - shade * optical_depth).exp();
                        let val = (0.04 + 0.96 * atten) as f32;
                        weights[i] = val;
                        w_sum += f64::from(val);
                        optical_depth += f64::from(self.density[i]) * dy * 0.12;
                    }
                }
            }
            "uniform-sparse" => {
                for i in 0..n {
                    let val = if self.barrier[i] == 0 {
                        1.0_f32
                    } else {
                        0.0_f32
                    };
                    weights[i] = val;
                    w_sum += f64::from(val);
                }
            }
            _ => {
                // "broad-plumes": slow, gentle drifting broad ecological gradients (never harsh pinprick lamps)
                let bg = eco.background_fraction.clamp(0.0, 1.0);
                let count = eco.plume_count.max(1) as usize;
                let inv_2s2 = 1.0 / (2.0 * eco.plume_radius * eco.plume_radius).max(1.0);
                let mut centers = Vec::with_capacity(count);
                for k in 0..count {
                    let kf = k as f64;
                    let ang0 = kf * 2.399_963_229_728_653; // golden angle
                    let vx = (ang0 + 0.37).cos() * eco.plume_speed;
                    let vy = (ang0 + 0.37).sin() * eco.plume_speed;
                    let cx0 = ((kf + 0.5) * 0.618_033_988_75).fract() * self.world_w;
                    let cy0 = ((kf + 0.5) * 0.381_966_011_25 + 0.17).fract() * self.world_h;
                    let cx = (cx0 + vx * t).rem_euclid(self.world_w);
                    let cy = (cy0 + vy * t).rem_euclid(self.world_h);
                    let pulse = 0.65 + 0.35 * (t * 0.035 + kf * 1.13).sin();
                    centers.push((cx, cy, pulse));
                }
                let dx = self.world_w / w as f64;
                let dy = self.world_h / h as f64;
                for y in 0..h {
                    let wy = (y as f64 + 0.5) * dy;
                    for x in 0..w {
                        let i = y * w + x;
                        if self.barrier[i] != 0 {
                            weights[i] = 0.0;
                            continue;
                        }
                        let wx = (x as f64 + 0.5) * dx;
                        let mut psum = 0.0_f64;
                        for &(cx, cy, pulse) in &centers {
                            let mut ddx = wx - cx;
                            if ddx > 0.5 * self.world_w {
                                ddx -= self.world_w;
                            } else if ddx < -0.5 * self.world_w {
                                ddx += self.world_w;
                            }
                            let mut ddy = wy - cy;
                            if !self.clamp_y {
                                if ddy > 0.5 * self.world_h {
                                    ddy -= self.world_h;
                                } else if ddy < -0.5 * self.world_h {
                                    ddy += self.world_h;
                                }
                            }
                            psum += pulse * (-(ddx * ddx + ddy * ddy) * inv_2s2).exp();
                        }
                        let val = (bg + (1.0 - bg) * psum) as f32;
                        weights[i] = val;
                        w_sum += f64::from(val);
                    }
                }
            }
        }

        if w_sum <= 1e-12 {
            return 0.0;
        }
        let scale = target_total / w_sum;
        let mut injected = 0.0_f64;
        for i in 0..n {
            if self.barrier[i] == 0 {
                let add = (f64::from(weights[i]) * scale) as f32;
                let before = self.planes[i];
                let after = before + add;
                self.planes[i] = after;
                injected += f64::from(after) - f64::from(before);
            }
        }
        injected
    }

    /// Rebuild `L1` (`w/2 x h/2`) and `L2` (`w/4 x h/4`) binomial-smoothed vision mipmaps
    /// over `[E_amb, E_org, M[0..8], density]`.
    pub fn rebuild_vision_pyramid(&mut self) {
        let w0 = self.width;
        let h0 = self.height;
        let n0 = w0 * h0;
        let w1 = (w0 / 2).max(1);
        let h1 = (h0 / 2).max(1);
        let n1 = w1 * h1;
        let w2 = (w1 / 2).max(1);
        let h2 = (h1 / 2).max(1);
        let n2 = w2 * h2;

        // L0 -> L1 (2x2 box average, zero allocation)
        for p in 0..V6_VISION_PLANES {
            let src = if p < 10 {
                &self.planes[p * n0..(p + 1) * n0]
            } else {
                &self.density[..]
            };
            let dst = &mut self.mip_l1[p * n1..(p + 1) * n1];
            for y1 in 0..h1 {
                let y0a = (y1 * 2).min(h0 - 1);
                let y0b = (y1 * 2 + 1).min(h0 - 1);
                for x1 in 0..w1 {
                    let x0a = (x1 * 2).min(w0 - 1);
                    let x0b = (x1 * 2 + 1).min(w0 - 1);
                    dst[y1 * w1 + x1] = 0.25
                        * (src[y0a * w0 + x0a]
                            + src[y0a * w0 + x0b]
                            + src[y0b * w0 + x0a]
                            + src[y0b * w0 + x0b]);
                }
            }
        }

        // L1 -> L2 (2x2 box average)
        for p in 0..V6_VISION_PLANES {
            let src = &self.mip_l1[p * n1..(p + 1) * n1];
            let dst = &mut self.mip_l2[p * n2..(p + 1) * n2];
            for y2 in 0..h2 {
                let y1a = (y2 * 2).min(h1 - 1);
                let y1b = (y2 * 2 + 1).min(h1 - 1);
                for x2 in 0..w2 {
                    let x1a = (x2 * 2).min(w1 - 1);
                    let x1b = (x2 * 2 + 1).min(w1 - 1);
                    dst[y2 * w2 + x2] = 0.25
                        * (src[y1a * w1 + x1a]
                            + src[y1a * w1 + x1b]
                            + src[y1b * w1 + x1a]
                            + src[y1b * w1 + x1b]);
                }
            }
        }
    }

    /// Sample `L0`, `L1`, `L2` fields + gradients at world position `(wx, wy)` for receptor `affinity`.
    #[must_use]
    pub fn sample_vision(
        &self,
        wx: f64,
        wy: f64,
        affinity: [f32; V6_CHEM],
        far_enabled: bool,
    ) -> V6VisionSample {
        let mut out = V6VisionSample::default();
        let w0 = self.width;
        let h0 = self.height;
        let n0 = w0 * h0;

        let (e0, _, _) = self.sample_plane_val_grad(&self.planes[..n0], w0, h0, wx, wy);
        let (eo0, _, _) = self.sample_plane_val_grad(&self.planes[n0..2 * n0], w0, h0, wx, wy);
        out.l0_e_amb = e0;
        out.l0_e_org = eo0;

        for c in 0..V6_CHEM {
            let base = (V6_PLANE_CHEM0 + c) * n0;
            let (v, gx, gy) =
                self.sample_plane_val_grad(&self.planes[base..base + n0], w0, h0, wx, wy);
            out.l0_chem[c] = v;
            out.l0_chem_gx[c] = gx;
            out.l0_chem_gy[c] = gy;
        }
        let (ux, _, _) = self.sample_plane_val_grad(
            &self.planes[V6_PLANE_UX * n0..(V6_PLANE_UX + 1) * n0],
            w0,
            h0,
            wx,
            wy,
        );
        let (uy, _, _) = self.sample_plane_val_grad(
            &self.planes[V6_PLANE_UY * n0..(V6_PLANE_UY + 1) * n0],
            w0,
            h0,
            wx,
            wy,
        );
        out.fluid_u = [ux, uy];

        if !far_enabled {
            return out;
        }

        // L1 mid-range vision
        let w1 = (w0 / 2).max(1);
        let h1 = (h0 / 2).max(1);
        let n1 = w1 * h1;
        let (_, l1_ea_gx, l1_ea_gy) =
            self.sample_plane_val_grad(&self.mip_l1[..n1], w1, h1, wx, wy);
        let (_, l1_eo_gx, l1_eo_gy) =
            self.sample_plane_val_grad(&self.mip_l1[n1..2 * n1], w1, h1, wx, wy);
        out.l1_e_grad = [l1_ea_gx + l1_eo_gx, l1_ea_gy + l1_eo_gy];
        let mut l1_cgx = 0.0_f32;
        let mut l1_cgy = 0.0_f32;
        for (c, &aff) in affinity.iter().enumerate().take(V6_CHEM) {
            let base = (2 + c) * n1;
            let (_, gx, gy) =
                self.sample_plane_val_grad(&self.mip_l1[base..base + n1], w1, h1, wx, wy);
            l1_cgx += aff * gx;
            l1_cgy += aff * gy;
        }
        out.l1_chem_grad = [l1_cgx, l1_cgy];

        // L2 far-field vision
        let w2 = (w1 / 2).max(1);
        let h2 = (h1 / 2).max(1);
        let n2 = w2 * h2;
        let (l2_ea, l2_ea_gx, l2_ea_gy) =
            self.sample_plane_val_grad(&self.mip_l2[..n2], w2, h2, wx, wy);
        let (l2_eo, l2_eo_gx, l2_eo_gy) =
            self.sample_plane_val_grad(&self.mip_l2[n2..2 * n2], w2, h2, wx, wy);
        out.l2_e_amb = l2_ea;
        out.l2_e_org = l2_eo;
        out.l2_e_grad = [l2_ea_gx + l2_eo_gx, l2_ea_gy + l2_eo_gy];

        let mut l2_cv = 0.0_f32;
        let mut l2_cgx = 0.0_f32;
        let mut l2_cgy = 0.0_f32;
        for (c, &aff) in affinity.iter().enumerate().take(V6_CHEM) {
            let base = (2 + c) * n2;
            let (v, gx, gy) =
                self.sample_plane_val_grad(&self.mip_l2[base..base + n2], w2, h2, wx, wy);
            l2_cv += aff * v;
            l2_cgx += aff * gx;
            l2_cgy += aff * gy;
        }
        out.l2_chem_compat = l2_cv;
        out.l2_chem_grad = [l2_cgx, l2_cgy];

        let (_, l2_dgx, l2_dgy) =
            self.sample_plane_val_grad(&self.mip_l2[10 * n2..11 * n2], w2, h2, wx, wy);
        out.l2_dens_grad = [l2_dgx, l2_dgy];

        out
    }

    fn sample_plane_val_grad(
        &self,
        plane: &[f32],
        lw: usize,
        lh: usize,
        wx: f64,
        wy: f64,
    ) -> (f32, f32, f32) {
        let sx = lw as f64 / self.world_w;
        let sy = lh as f64 / self.world_h;
        let ux = wx * sx - 0.5;
        let uy = wy * sy - 0.5;
        let ix0_i = ux.floor() as isize;
        let iy0_i = uy.floor() as isize;
        let fx = (ux - ix0_i as f64).clamp(0.0, 1.0) as f32;
        let fy = (uy - iy0_i as f64).clamp(0.0, 1.0) as f32;
        let ix0 = ix0_i.rem_euclid(lw as isize) as usize;
        let ix1 = (ix0 + 1) % lw;
        let (iy0, iy1) = if self.clamp_y {
            let a = iy0_i.clamp(0, lh as isize - 1) as usize;
            let b = (iy0_i + 1).clamp(0, lh as isize - 1) as usize;
            (a, b)
        } else {
            let a = iy0_i.rem_euclid(lh as isize) as usize;
            (a, (a + 1) % lh)
        };
        let v00 = plane[iy0 * lw + ix0];
        let v10 = plane[iy0 * lw + ix1];
        let v01 = plane[iy1 * lw + ix0];
        let v11 = plane[iy1 * lw + ix1];
        let val = (1.0 - fx) * (1.0 - fy) * v00
            + fx * (1.0 - fy) * v10
            + (1.0 - fx) * fy * v01
            + fx * fy * v11;
        let gx = ((1.0 - fy) * (v10 - v00) + fy * (v11 - v01)) * sx as f32;
        let gy = ((1.0 - fx) * (v01 - v00) + fx * (v11 - v10)) * sy as f32;
        (val, gx, gy)
    }

    /// Bilinear CIC cell index + weights for depositing or reading at `(wx, wy)`.
    #[must_use]
    pub fn cic_footprint(&self, wx: f64, wy: f64) -> [(usize, f32); 4] {
        let ux = wx * (self.width as f64 / self.world_w) - 0.5;
        let uy = wy * (self.height as f64 / self.world_h) - 0.5;
        let ix0_i = ux.floor() as isize;
        let iy0_i = uy.floor() as isize;
        let fx = (ux - ix0_i as f64).clamp(0.0, 1.0) as f32;
        let fy = (uy - iy0_i as f64).clamp(0.0, 1.0) as f32;
        let ix0 = ix0_i.rem_euclid(self.width as isize) as usize;
        let ix1 = (ix0 + 1) % self.width;
        let (iy0, iy1) = if self.clamp_y {
            let a = iy0_i.clamp(0, self.height as isize - 1) as usize;
            let b = (iy0_i + 1).clamp(0, self.height as isize - 1) as usize;
            (a, b)
        } else {
            let a = iy0_i.rem_euclid(self.height as isize) as usize;
            (a, (a + 1) % self.height)
        };
        let w = self.width;
        let i00 = iy0 * w + ix0;
        let i10 = iy0 * w + ix1;
        let i01 = iy1 * w + ix0;
        let i11 = iy1 * w + ix1;
        let raw = [
            (i00, (1.0 - fx) * (1.0 - fy)),
            (i10, fx * (1.0 - fy)),
            (i01, (1.0 - fx) * fy),
            (i11, fx * fy),
        ];
        // Mask out solid barrier cells and renormalize across open corners
        let mut open_sum = 0.0_f32;
        for &(idx, wt) in &raw {
            if self.barrier[idx] == 0 {
                open_sum += wt;
            }
        }
        if open_sum <= 1e-8 {
            return [(i00, 0.0); 4];
        }
        let inv = open_sum.recip();
        [
            (
                i00,
                if self.barrier[i00] == 0 {
                    raw[0].1 * inv
                } else {
                    0.0
                },
            ),
            (
                i10,
                if self.barrier[i10] == 0 {
                    raw[1].1 * inv
                } else {
                    0.0
                },
            ),
            (
                i01,
                if self.barrier[i01] == 0 {
                    raw[2].1 * inv
                } else {
                    0.0
                },
            ),
            (
                i11,
                if self.barrier[i11] == 0 {
                    raw[3].1 * inv
                } else {
                    0.0
                },
            ),
        ]
    }
}

fn build_chambers_mask(barrier: &mut [u8], w: usize, h: usize, v6: &V6Config) {
    let nx = v6.fluid.chamber_count_x.max(1) as usize;
    let ny = v6.fluid.chamber_count_y.max(1) as usize;
    let thick = v6.fluid.wall_thickness_cells.max(1) as usize;
    let slit = v6.fluid.slit_width_cells as usize;
    let half_t = thick / 2;
    let half_s = slit / 2;
    let room_w = w / nx;
    let room_h = h / ny;

    // Vertical walls
    for k in 1..nx {
        let wx = k * room_w;
        for y in 0..h {
            let local_y = y % room_h;
            let in_slit = slit > 0 && local_y.abs_diff(room_h / 2) <= half_s;
            if in_slit {
                continue;
            }
            for dx in 0..thick {
                let x = (wx + dx).saturating_sub(half_t).min(w - 1);
                barrier[y * w + x] = 1;
            }
        }
    }
    // Horizontal walls
    for k in 1..ny {
        let wy = k * room_h;
        for x in 0..w {
            let local_x = x % room_w;
            let in_slit = slit > 0 && local_x.abs_diff(room_w / 2) <= half_s;
            if in_slit {
                continue;
            }
            for dy in 0..thick {
                let y = (wy + dy).saturating_sub(half_t).min(h - 1);
                barrier[y * w + x] = 1;
            }
        }
    }
}

/// Deterministic smooth phase helper for plume tests.
#[must_use]
pub fn v6_plume_phase(tick: u64, dt: f64) -> f64 {
    (tick as f64 * dt * 0.035).rem_euclid(TAU)
}
