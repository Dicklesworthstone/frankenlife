//! Lean 6-plane continuous medium (`E_amb`, `E_org`, `C_0..C_3`) for
//! `field-ecology-v7` ("Excitable Neural Particle-Tissue").
//!
//! Designed for maximum GPU bandwidth efficiency at `400k–1M` live cells:
//! - Plane `0`: conserved primary ambient energy `E_amb >= 0` (`C.17` exact).
//! - Plane `1`: conserved organic detritus / corpse / predation-spill energy `E_org >= 0`.
//! - Planes `2..6`: 4-channel fast-decaying diffusible scent field `C[0..4]`
//!   so organisms smell rival colonies, prey, and trails across `15–50` cell widths
//!   without blurring into a uniform soup.
//! - Static Neumann zero-flux barriers (`open`, `benthic`, `chambers`, `baffles`).
//! - Fast 2-scale bilinear + centered gradient sampling (no multi-pass pyramid stall).

use core::f64::consts::TAU;

use flife_core::CoreError;
use flife_core::model::{V7_FIELD_PLANES, V7_STATE_CHANNELS};
use flife_core::rng::{Address, Lane, LaneKind, SemanticRng, Stream, half_open_unit};
use flife_core::v7::V7Config;

/// Number of scent / bioelectric channels (`4`).
pub const V7_SCENT: usize = V7_STATE_CHANNELS as usize;
/// Total planar F32 field planes (`6`).
pub const V7_PLANES: usize = V7_FIELD_PLANES as usize;
/// Ambient primary energy plane index.
pub const V7_PLANE_E_AMB: usize = 0;
/// Recycled organic detritus energy plane index.
pub const V7_PLANE_E_ORG: usize = 1;
/// First scent channel plane index (`2..6`).
pub const V7_PLANE_SCENT0: usize = 2;

/// Local + mid-range field sample returned to a `field-ecology-v7` cell.
#[derive(Debug, Clone, Copy, Default)]
pub struct V7FieldSample {
    /// Local ambient energy density.
    pub e_amb: f32,
    /// Local organic detritus energy density.
    pub e_org: f32,
    /// Local 4-channel scent vector.
    pub scent: [f32; V7_SCENT],
    /// Combined energy gradient `(dE/dx, dE/dy)` across local + mid-range span.
    pub e_grad: [f32; 2],
    /// Compatible scent gradient `(dS/dx, dS/dy)` projected onto cell's `gene_id` + `state`.
    pub scent_grad: [f32; 2],
}

/// Complete planar F32 field state for `field-ecology-v7`.
#[derive(Debug, Clone)]
pub struct V7FieldState {
    /// Grid width in cells.
    pub gw: usize,
    /// Grid height in cells.
    pub gh: usize,
    /// World width in continuous units.
    pub ww: f64,
    /// World height in continuous units.
    pub wh: f64,
    /// Whether Y is bounded (clamped) rather than periodic (`benthic` layout).
    pub clamp_y: bool,
    /// Planar F32 field `[V7_PLANES * gw * gh]`.
    pub planes: Vec<f32>,
    /// Cell occupancy density (`gw * gh`, used for Beer-Lambert sunlight shading).
    pub density: Vec<f32>,
    /// Static impermeable Neumann barrier mask (`0 = open`, `1 = wall`).
    pub barrier: Vec<u8>,
}

impl V7FieldState {
    /// Allocate and initialize a `V7FieldState`.
    ///
    /// # Errors
    /// Returns [`CoreError`] on degenerate dimensions.
    pub fn new(
        gw: usize,
        gh: usize,
        ww: f64,
        wh: f64,
        v7: &V7Config,
        init_e_amb: f32,
    ) -> Result<Self, CoreError> {
        if gw < 16 || gh < 16 {
            return Err(CoreError::LayoutMismatch {
                buffer: "v7 field",
                detail: "grid dimensions must be >= 16".to_owned(),
            });
        }
        let n_cells = gw.checked_mul(gh).ok_or(CoreError::Overflow {
            quantity: "v7 field cells",
        })?;
        let clamp_y = v7.field.layout == "benthic";
        let barrier = build_v7_barriers(gw, gh, v7);
        let mut planes = vec![0.0_f32; V7_PLANES * n_cells];
        for c in 0..n_cells {
            if barrier[c] == 0 {
                planes[V7_PLANE_E_AMB * n_cells + c] = init_e_amb.max(0.0);
            }
        }
        Ok(Self {
            gw,
            gh,
            ww,
            wh,
            clamp_y,
            planes,
            density: vec![0.0_f32; n_cells],
            barrier,
        })
    }

    /// Total conserved energy (`E_amb + E_org`) across all open cells.
    #[must_use]
    pub fn total_energy(&self) -> f64 {
        let n = self.gw * self.gh;
        let mut sum = 0.0_f64;
        for c in 0..n {
            sum += f64::from(self.planes[V7_PLANE_E_AMB * n + c])
                + f64::from(self.planes[V7_PLANE_E_ORG * n + c]);
        }
        sum
    }

    /// Bilinear CIC 4-cell footprint `(cell_idx, weight)` on open cells (`sum(w) == 1` when open).
    #[must_use]
    pub fn cic_footprint(&self, x: f64, y: f64) -> [(usize, f32); 4] {
        let gw = self.gw;
        let gh = self.gh;
        let gx = (x / self.ww).rem_euclid(1.0) * (gw as f64) - 0.5;
        let gy = if self.clamp_y {
            (y / self.wh).clamp(0.0, 1.0 - 1e-9) * (gh as f64) - 0.5
        } else {
            (y / self.wh).rem_euclid(1.0) * (gh as f64) - 0.5
        };
        let x0 = gx.floor() as isize;
        let y0 = gy.floor() as isize;
        let fx = (gx - (x0 as f64)).clamp(0.0, 1.0) as f32;
        let fy = (gy - (y0 as f64)).clamp(0.0, 1.0) as f32;

        let ix0 = x0.rem_euclid(gw as isize) as usize;
        let ix1 = (x0 + 1).rem_euclid(gw as isize) as usize;
        let (iy0, iy1) = if self.clamp_y {
            (
                y0.clamp(0, gh as isize - 1) as usize,
                (y0 + 1).clamp(0, gh as isize - 1) as usize,
            )
        } else {
            (
                y0.rem_euclid(gh as isize) as usize,
                (y0 + 1).rem_euclid(gh as isize) as usize,
            )
        };

        let mut fp = [
            (iy0 * gw + ix0, (1.0 - fx) * (1.0 - fy)),
            (iy0 * gw + ix1, fx * (1.0 - fy)),
            (iy1 * gw + ix0, (1.0 - fx) * fy),
            (iy1 * gw + ix1, fx * fy),
        ];
        let mut w_open = 0.0_f32;
        for entry in &mut fp {
            if self.barrier[entry.0] != 0 {
                entry.1 = 0.0;
            } else {
                w_open += entry.1;
            }
        }
        if w_open > 1e-6 {
            let inv = w_open.recip();
            for entry in &mut fp {
                entry.1 *= inv;
            }
        } else {
            for entry in &mut fp {
                entry.1 = 0.0;
            }
        }
        fp
    }

    /// Sample one plane with bilinear interpolation at grid coordinates `(gx, gy)`.
    #[inline]
    #[must_use]
    fn sample_plane(&self, plane: usize, gx: f64, gy: f64) -> f32 {
        let gw = self.gw;
        let gh = self.gh;
        let n = gw * gh;
        let x0 = gx.floor() as isize;
        let y0 = gy.floor() as isize;
        let fx = (gx - (x0 as f64)).clamp(0.0, 1.0) as f32;
        let fy = (gy - (y0 as f64)).clamp(0.0, 1.0) as f32;
        let ix0 = x0.rem_euclid(gw as isize) as usize;
        let ix1 = (x0 + 1).rem_euclid(gw as isize) as usize;
        let (iy0, iy1) = if self.clamp_y {
            (
                y0.clamp(0, gh as isize - 1) as usize,
                (y0 + 1).clamp(0, gh as isize - 1) as usize,
            )
        } else {
            (
                y0.rem_euclid(gh as isize) as usize,
                (y0 + 1).rem_euclid(gh as isize) as usize,
            )
        };
        let base = plane * n;
        let v00 = self.planes[base + iy0 * gw + ix0];
        let v10 = self.planes[base + iy0 * gw + ix1];
        let v01 = self.planes[base + iy1 * gw + ix0];
        let v11 = self.planes[base + iy1 * gw + ix1];
        (v00 * (1.0 - fx) + v10 * fx) * (1.0 - fy) + (v01 * (1.0 - fx) + v11 * fx) * fy
    }

    /// Fast local + mid-range field sensing for one organism (`INV-11` pure read).
    #[must_use]
    pub fn sample_for_cell(&self, x: f64, y: f64, scent_probe: [f32; V7_SCENT]) -> V7FieldSample {
        let gx = (x / self.ww).rem_euclid(1.0) * (self.gw as f64) - 0.5;
        let gy = if self.clamp_y {
            (y / self.wh).clamp(0.0, 1.0 - 1e-9) * (self.gh as f64) - 0.5
        } else {
            (y / self.wh).rem_euclid(1.0) * (self.gh as f64) - 0.5
        };

        let e_amb = self.sample_plane(V7_PLANE_E_AMB, gx, gy);
        let e_org = self.sample_plane(V7_PLANE_E_ORG, gx, gy);
        let mut scent = [0.0_f32; V7_SCENT];
        for (c, slot) in scent.iter_mut().enumerate() {
            *slot = self.sample_plane(V7_PLANE_SCENT0 + c, gx, gy);
        }

        // Three-octave centered difference (1.5, 6.0, 18.0 cells) so organisms sense
        // local curvature, hollow-organ rings (~20 wu), and continental fronts (~70 wu).
        let mut egx = 0.0_f32;
        let mut egy = 0.0_f32;
        let mut sgx = 0.0_f32;
        let mut sgy = 0.0_f32;
        for &(step, weight) in &[(1.5_f64, 0.45_f32), (6.0_f64, 0.35_f32), (18.0_f64, 0.20_f32)] {
            let inv_span = (2.0 * step) as f32;
            let ex_p = self.sample_plane(V7_PLANE_E_AMB, gx + step, gy)
                + self.sample_plane(V7_PLANE_E_ORG, gx + step, gy);
            let ex_m = self.sample_plane(V7_PLANE_E_AMB, gx - step, gy)
                + self.sample_plane(V7_PLANE_E_ORG, gx - step, gy);
            let ey_p = self.sample_plane(V7_PLANE_E_AMB, gx, gy + step)
                + self.sample_plane(V7_PLANE_E_ORG, gx, gy + step);
            let ey_m = self.sample_plane(V7_PLANE_E_AMB, gx, gy - step)
                + self.sample_plane(V7_PLANE_E_ORG, gx, gy - step);
            egx += weight * (ex_p - ex_m) / inv_span;
            egy += weight * (ey_p - ey_m) / inv_span;

            let mut s_xp = 0.0_f32;
            let mut s_xm = 0.0_f32;
            let mut s_yp = 0.0_f32;
            let mut s_ym = 0.0_f32;
            for (c, &w_p) in scent_probe.iter().enumerate() {
                s_xp += w_p * self.sample_plane(V7_PLANE_SCENT0 + c, gx + step, gy);
                s_xm += w_p * self.sample_plane(V7_PLANE_SCENT0 + c, gx - step, gy);
                s_yp += w_p * self.sample_plane(V7_PLANE_SCENT0 + c, gx, gy + step);
                s_ym += w_p * self.sample_plane(V7_PLANE_SCENT0 + c, gx, gy - step);
            }
            sgx += weight * (s_xp - s_xm) / inv_span;
            sgy += weight * (s_yp - s_ym) / inv_span;
        }

        V7FieldSample {
            e_amb,
            e_org,
            scent,
            e_grad: [egx, egy],
            scent_grad: [sgx, sgy],
        }
    }

    /// Advance Phase 0 field transport (positive 5-point Neumann diffusion + decay) and exact `C.17` injection.
    /// Returns `(injected_energy, decayed_energy)`.
    pub fn step_transport_and_sources(
        &mut self,
        seed: u64,
        tick: u64,
        dt: f64,
        v7: &V7Config,
    ) -> (f64, f64) {
        let gw = self.gw;
        let gh = self.gh;
        let n = gw * gh;
        let dx = self.ww / (gw as f64);
        let dy = self.wh / (gh as f64);
        let inv_dx2 = 1.0 / (dx * dx);
        let inv_dy2 = 1.0 / (dy * dy);

        let e_before = self.total_energy();

        // 1. Positive Neumann 5-point subcycled diffusion for E_amb, E_org, and C_0..C_3
        let mut scratch = vec![0.0_f32; n];
        diffuse_plane_neumann(
            &mut self.planes[V7_PLANE_E_AMB * n..(V7_PLANE_E_AMB + 1) * n],
            &mut scratch,
            &self.barrier,
            gw,
            gh,
            self.clamp_y,
            v7.field.energy_diffusion,
            dt,
            inv_dx2,
            inv_dy2,
        );
        diffuse_plane_neumann(
            &mut self.planes[V7_PLANE_E_ORG * n..(V7_PLANE_E_ORG + 1) * n],
            &mut scratch,
            &self.barrier,
            gw,
            gh,
            self.clamp_y,
            v7.field.energy_diffusion * 0.5,
            dt,
            inv_dx2,
            inv_dy2,
        );
        for c in 0..V7_SCENT {
            let p = V7_PLANE_SCENT0 + c;
            diffuse_plane_neumann(
                &mut self.planes[p * n..(p + 1) * n],
                &mut scratch,
                &self.barrier,
                gw,
                gh,
                self.clamp_y,
                v7.field.scent_diffusion,
                dt,
                inv_dx2,
                inv_dy2,
            );
        }

        // 2. Exponential decay
        let k_amb = (-v7.field.energy_decay_per_second * dt).exp() as f32;
        let k_org = (-v7.field.organic_decay_per_second * dt).exp() as f32;
        let k_scent = (-v7.field.scent_decay_per_second * dt).exp() as f32;
        for c in 0..n {
            if self.barrier[c] != 0 {
                self.planes[V7_PLANE_E_AMB * n + c] = 0.0;
                self.planes[V7_PLANE_E_ORG * n + c] = 0.0;
                for s in 0..V7_SCENT {
                    self.planes[(V7_PLANE_SCENT0 + s) * n + c] = 0.0;
                }
                continue;
            }
            self.planes[V7_PLANE_E_AMB * n + c] =
                (self.planes[V7_PLANE_E_AMB * n + c] * k_amb).max(0.0);
            self.planes[V7_PLANE_E_ORG * n + c] =
                (self.planes[V7_PLANE_E_ORG * n + c] * k_org).max(0.0);
            for s in 0..V7_SCENT {
                self.planes[(V7_PLANE_SCENT0 + s) * n + c] *= k_scent;
            }
        }
        let e_after_decay = self.total_energy();
        let decayed = (e_before - e_after_decay).max(0.0);

        // 3. Exact C.17 normalized primary energy injection
        let injected = inject_v7_sources(self, seed, tick, dt, v7);
        (injected, decayed)
    }
}

#[expect(clippy::too_many_arguments, reason = "pure planar stencil parameters")]
fn diffuse_plane_neumann(
    plane: &mut [f32],
    tmp: &mut [f32],
    barrier: &[u8],
    gw: usize,
    gh: usize,
    clamp_y: bool,
    diff: f64,
    dt: f64,
    inv_dx2: f64,
    inv_dy2: f64,
) {
    if diff <= 0.0 || dt <= 0.0 {
        return;
    }
    let rx_full = diff * dt * inv_dx2;
    let ry_full = diff * dt * inv_dy2;
    let max_sum = 2.0 * (rx_full + ry_full);
    let substeps = if max_sum > 0.45 {
        ((max_sum / 0.45).ceil() as usize).clamp(1, 32)
    } else {
        1
    };
    let rx = (rx_full / (substeps as f64)) as f32;
    let ry = (ry_full / (substeps as f64)) as f32;

    for _ in 0..substeps {
        for y in 0..gh {
            let ym = if y == 0 {
                if clamp_y { None } else { Some(gh - 1) }
            } else {
                Some(y - 1)
            };
            let yp = if y + 1 == gh {
                if clamp_y { None } else { Some(0) }
            } else {
                Some(y + 1)
            };
            let row = y * gw;
            for x in 0..gw {
                let idx = row + x;
                if barrier[idx] != 0 {
                    tmp[idx] = 0.0;
                    continue;
                }
                let u = plane[idx];
                let xm = if x == 0 { gw - 1 } else { x - 1 };
                let xp = if x + 1 == gw { 0 } else { x + 1 };
                let mut flux = 0.0_f32;
                let il = row + xm;
                if barrier[il] == 0 {
                    flux += rx * (plane[il] - u);
                }
                let ir = row + xp;
                if barrier[ir] == 0 {
                    flux += rx * (plane[ir] - u);
                }
                if let Some(y0) = ym {
                    let id = y0 * gw + x;
                    if barrier[id] == 0 {
                        flux += ry * (plane[id] - u);
                    }
                }
                if let Some(y1) = yp {
                    let iu = y1 * gw + x;
                    if barrier[iu] == 0 {
                        flux += ry * (plane[iu] - u);
                    }
                }
                tmp[idx] = u + flux;
            }
        }
        plane.copy_from_slice(tmp);
    }
}

/// Deterministic source parameters `(cx, cy, power_weight)` for tick `tick`.
/// Shared verbatim with Metal (`v7.rs`) for exact Gate G4 parity.
#[must_use]
pub fn v7_source_positions_and_weights(
    seed: u64,
    tick: u64,
    dt: f64,
    ww: f64,
    wh: f64,
    clamp_y: bool,
    v7: &V7Config,
) -> Vec<[f32; 3]> {
    let count = v7.ecology.source_count as usize;
    if count == 0 {
        return Vec::new();
    }
    let rng = SemanticRng::new(seed ^ 0x5637_5352_4353_0007_u64);
    let Ok(lane) = Lane::new(0, LaneKind::Position, 0) else {
        return Vec::new();
    };
    let t_sim = (tick as f64) * dt;
    let speed = v7.ecology.source_speed;
    let is_oasis = v7.ecology.resource_mode == "oases";
    let period = v7.ecology.oasis_period_seconds.max(1.0);

    let mut out = Vec::with_capacity(count);
    let mut w_sum = 0.0_f64;
    for s in 0..count {
        let blk = rng.block(Address {
            stream: Stream::SourcePlacement,
            entity: (s as u64) + 1,
            ordinal: 0,
            lane,
            draw: 0,
        });
        let x0 = half_open_unit(blk[0]) * ww;
        let y0 = half_open_unit(blk[1]) * wh;
        let ang = half_open_unit(blk[2]) * TAU;
        let omega = 0.08 + 0.12 * half_open_unit(blk[3]);
        let drift_x = speed * t_sim * ang.cos() + (speed * 8.0) * (omega * t_sim).sin();
        let drift_y = speed * t_sim * ang.sin() + (speed * 8.0) * (omega * t_sim * 0.7).cos();
        let cx = (x0 + drift_x).rem_euclid(ww);
        let cy = if clamp_y {
            let m = wh * 0.10;
            let span = (wh - 2.0 * m).max(1.0);
            let raw = (y0 + drift_y).rem_euclid(2.0 * span);
            m + if raw <= span { raw } else { 2.0 * span - raw }
        } else {
            (y0 + drift_y).rem_euclid(wh)
        };
        let phase_w = if is_oasis {
            // Phase-staggered blooming & fading oases (constant global sum!)
            let phi = (s as f64) / (count as f64);
            let s_val = (TAU * (t_sim / period + phi)).sin().max(0.0);
            s_val * s_val
        } else {
            1.0
        };
        w_sum += phase_w;
        out.push([cx as f32, cy as f32, phase_w as f32]);
    }
    if w_sum > 1e-9 {
        let inv = (w_sum as f32).recip();
        for item in &mut out {
            item[2] *= inv;
        }
    } else {
        let eq = (count as f32).recip();
        for item in &mut out {
            item[2] = eq;
        }
    }
    out
}

fn inject_v7_sources(
    field: &mut V7FieldState,
    seed: u64,
    tick: u64,
    dt: f64,
    v7: &V7Config,
) -> f64 {
    let total_power = v7.ecology.power_per_area * field.ww * field.wh * dt;
    if total_power <= 0.0 {
        return 0.0;
    }
    let gw = field.gw;
    let gh = field.gh;
    let n = gw * gh;
    let dx = field.ww / (gw as f64);
    let dy = field.wh / (gh as f64);

    let mut weights = vec![0.0_f64; n];
    let mut w_total = 0.0_f64;

    if v7.ecology.resource_mode == "sunlight" {
        // Top-down Beer-Lambert canopy shading from y = 0 downward!
        let k_shade = v7.ecology.canopy_shading.max(0.0);
        let bg = v7.ecology.background_fraction.clamp(0.0, 1.0);
        for x in 0..gw {
            let mut depth = 0.0_f64;
            for y in 0..gh {
                let idx = y * gw + x;
                if field.barrier[idx] != 0 {
                    depth += 4.0;
                    continue;
                }
                let trans = (-k_shade * depth).exp();
                let y_frac = (y as f64 + 0.5) / (gh as f64);
                let top_t = (y_frac / 0.08).clamp(0.0, 1.0);
                let top_soft = top_t * top_t * (3.0 - 2.0 * top_t);
                let photic = top_soft * (-0.75 * (y_frac - 0.06).max(0.0)).exp();
                let w = bg * 0.15 + (1.0 - bg * 0.15) * trans * photic;
                weights[idx] = w;
                w_total += w;
                depth += f64::from(field.density[idx]).max(0.0) * 0.12 + 0.005;
                // Smooth vertical depth chemistry for pelagic/mesopelagic/benthic niche layering
                let amp = (0.45 * dt) as f32;
                let yf = y_frac as f32;
                field.planes[V7_PLANE_SCENT0 * n + idx] += amp * (1.0 - yf * 2.5).max(0.0);
                field.planes[(V7_PLANE_SCENT0 + 1) * n + idx] +=
                    amp * (1.0 - (yf - 0.45).abs() * 3.0).max(0.0);
                field.planes[(V7_PLANE_SCENT0 + 2) * n + idx] += amp * ((yf - 0.55) * 2.2).max(0.0);
            }
        }
    } else if v7.ecology.resource_mode == "uniform-sparse" || v7.ecology.source_count == 0 {
        for c in 0..n {
            if field.barrier[c] == 0 {
                weights[c] = 1.0;
                w_total += 1.0;
            }
        }
    } else {
        // Dynamic oases or drifting plumes with exact background_fraction split
        let sources = v7_source_positions_and_weights(
            seed,
            tick,
            dt,
            field.ww,
            field.wh,
            field.clamp_y,
            v7,
        );
        let sigma = v7.ecology.source_radius.max(1.0);
        let inv_2s2 = 1.0 / (2.0 * sigma * sigma);
        let bg = v7.ecology.background_fraction.clamp(0.0, 1.0);
        let mut open_cells = 0_usize;
        let mut src_sum = 0.0_f64;
        for y in 0..gh {
            let py = (y as f64 + 0.5) * dy;
            for x in 0..gw {
                let idx = y * gw + x;
                if field.barrier[idx] != 0 {
                    continue;
                }
                open_cells += 1;
                let px = (x as f64 + 0.5) * dx;
                let mut s_val = 0.0_f64;
                let chem_scale = 18.0 * v7.ecology.power_per_area * dt;
                for (s_idx, src) in sources.iter().enumerate() {
                    if src[2] <= 0.0 {
                        continue;
                    }
                    let mut ddx = px - f64::from(src[0]);
                    if ddx > 0.5 * field.ww {
                        ddx -= field.ww;
                    } else if ddx < -0.5 * field.ww {
                        ddx += field.ww;
                    }
                    let mut ddy = py - f64::from(src[1]);
                    if !field.clamp_y {
                        if ddy > 0.5 * field.wh {
                            ddy -= field.wh;
                        } else if ddy < -0.5 * field.wh {
                            ddy += field.wh;
                        }
                    }
                    let d2 = ddx * ddx + ddy * ddy;
                    if d2 < 9.0 * sigma * sigma {
                        let ev = f64::from(src[2]) * (-d2 * inv_2s2).exp();
                        s_val += ev;
                        let ch = s_idx & 3;
                        let sgn = if (s_idx & 4) == 0 { 1.0_f32 } else { -1.0_f32 };
                        field.planes[(V7_PLANE_SCENT0 + ch) * n + idx] +=
                            (chem_scale * ev) as f32 * sgn;
                    }
                }
                weights[idx] = s_val;
                src_sum += s_val;
            }
        }
        if open_cells > 0 {
            let bg_per_cell = if src_sum > 1e-12 {
                (bg / (1.0 - bg).max(1e-6)) * (src_sum / (open_cells as f64))
            } else {
                1.0
            };
            for c in 0..n {
                if field.barrier[c] == 0 {
                    weights[c] += bg_per_cell;
                    w_total += weights[c];
                }
            }
        }
    }

    if w_total <= 1e-15 {
        return 0.0;
    }
    let scale = total_power / w_total;
    let mut actual_injected = 0.0_f64;
    for (c, &w) in weights.iter().enumerate() {
        if w > 0.0 && field.barrier[c] == 0 {
            let add = (w * scale) as f32;
            let slot = &mut field.planes[V7_PLANE_E_AMB * n + c];
            let before = f64::from(*slot);
            *slot = before as f32 + add;
            actual_injected += f64::from(*slot) - before;
        }
    }
    actual_injected
}

/// Construct deterministic static Neumann barrier mask (`0 = open`, `1 = wall`).
#[must_use]
pub fn build_v7_barriers(gw: usize, gh: usize, v7: &V7Config) -> Vec<u8> {
    let mut mask = vec![0_u8; gw * gh];
    match v7.field.layout.as_str() {
        "chambers" => {
            let cx = (v7.field.chamber_count_x as usize).max(1);
            let cy = (v7.field.chamber_count_y as usize).max(1);
            let thick = (v7.field.wall_thickness_cells as usize).max(1);
            let slit = v7.field.slit_width_cells as usize;
            let room_w = (gw / cx).max(1);
            let room_h = (gh / cy).max(1);
            for y in 0..gh {
                let ry = y % room_h;
                let near_y_wall = ry < thick;
                let mid_y = (ry as isize - (room_h as isize) / 2).unsigned_abs() * 2 < slit;
                for x in 0..gw {
                    let rx = x % room_w;
                    let near_x_wall = rx < thick;
                    let mid_x = (rx as isize - (room_w as isize) / 2).unsigned_abs() * 2 < slit;
                    if (near_x_wall && !mid_y) || (near_y_wall && !mid_x) {
                        mask[y * gw + x] = 1;
                    }
                }
            }
        }
        "baffles" => {
            // Organic curved flow baffles inspired by Fraser's curved habitat dividers:
            // create sheltered coves, narrow straits, and eddies without rigid box grids!
            let thick = ((v7.field.wall_thickness_cells as f64).max(1.5)) * 1.1;
            let arcs: &[(f64, f64, f64, f64, f64)] = &[
                // (cx_frac, cy_frac, r_frac, ang_start, ang_end) — cleanly separated curved channels
                (0.24, 0.28, 0.14, 0.25, 2.35),
                (0.76, 0.27, 0.15, 2.15, 4.25),
                (0.50, 0.50, 0.12, 0.65, 2.55),
                (0.24, 0.76, 0.14, 3.45, 5.45),
                (0.76, 0.75, 0.14, 4.85, 6.75),
            ];
            let dim = (gw.min(gh)) as f64;
            for y in 0..gh {
                for x in 0..gw {
                    let fx = (x as f64 + 0.5) / (gw as f64);
                    let fy = (y as f64 + 0.5) / (gh as f64);
                    for &(ax, ay, ar, a0, a1) in arcs {
                        let ddx = fx - ax;
                        let ddy = fy - ay;
                        let r = (ddx * ddx + ddy * ddy).sqrt();
                        if (r - ar).abs() * dim <= thick * 0.5 {
                            let mut ang = ddy.atan2(ddx);
                            if ang < 0.0 {
                                ang += TAU;
                            }
                            if (ang >= a0 && ang <= a1) || (ang + TAU >= a0 && ang + TAU <= a1) {
                                mask[y * gw + x] = 1;
                                break;
                            }
                        }
                    }
                }
            }
        }
        _ => {}
    }
    mask
}
