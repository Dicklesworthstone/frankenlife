//! Lean 6-plane continuous medium (`E_amb`, `E_org`, `M_0..M_3`) for
//! `field-ecology-v7` ("Overdamped Equivariant Particle-NCA").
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

/// Local + two-scale morphogen field sample returned to a `field-ecology-v7` cell.
#[derive(Debug, Clone, Copy, Default)]
pub struct V7FieldSample {
    /// Local ambient energy density.
    pub e_amb: f32,
    /// Local organic detritus energy density.
    pub e_org: f32,
    /// Local 4-channel morphogen vector (`M_0, M_1` short-range; `M_2, M_3` long-range).
    pub scent: [f32; V7_SCENT],
    /// Center-surround radial contrast (Laplacian) of long-range morphogens `M_2, M_3` at ring `r = 6`.
    pub lap_long: [f32; 2],
    /// Combined energy gradient `(dE/dx, dE/dy)` across crisp local + mid-range span.
    pub e_grad: [f32; 2],
    /// Short-range morphogen gradient `∇(p_short · M_0..1)` for membrane/organ contour following.
    pub short_grad: [f32; 2],
    /// Long-range morphogen gradient `∇(p_long · M_2..3)` for concentric shells & exclusion moats.
    pub long_grad: [f32; 2],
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
        let barrier = build_v7_barriers(gw, gh, ww, wh, v7);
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
            // Fallback search in the immediate 3x3 ring so lysis/spills never drop energy in tight barrier pockets.
            'fallback: for dy in -1_isize..=1 {
                let ny = if self.clamp_y {
                    let y = y0 + dy;
                    if y < 0 || y >= gh as isize {
                        continue;
                    }
                    y as usize
                } else {
                    (y0 + dy).rem_euclid(gh as isize) as usize
                };
                for dx in -1_isize..=1 {
                    let nx = (x0 + dx).rem_euclid(gw as isize) as usize;
                    let c = ny * gw + nx;
                    if self.barrier[c] == 0 {
                        fp[0] = (c, 1.0);
                        break 'fallback;
                    }
                }
            }
        }
        fp
    }

    /// World-space center of the first open (non-barrier) cell, used as a safe fallback
    /// when random founder placement exhausts its retry budget in dense barrier layouts.
    #[must_use]
    pub fn first_open_world_pos(&self) -> [f64; 2] {
        let gw = self.gw;
        let gh = self.gh;
        for gy in 0..gh {
            for gx in 0..gw {
                if self.barrier[gy * gw + gx] == 0 {
                    return [
                        ((gx as f64) + 0.5) * (self.ww / (gw as f64)),
                        ((gy as f64) + 0.5) * (self.wh / (gh as f64)),
                    ];
                }
            }
        }
        [self.ww * 0.5, self.wh * 0.5]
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

    /// Fast crisp two-scale field sensing for one organism (`INV-11` pure read).
    ///
    /// `short_probe` weights `M_0..M_1` (short-range morphogens), `long_probe` weights `M_2..M_3`
    /// (long-range morphogens / exclusion halos).
    #[must_use]
    pub fn sample_for_cell(
        &self,
        x: f64,
        y: f64,
        short_probe: [f32; 2],
        long_probe: [f32; 2],
    ) -> V7FieldSample {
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

        // Center-surround Laplacian contrast for long-range morphogens M_2, M_3 (ring r = 6 cells)
        let mut lap_long = [0.0_f32; 2];
        for k in 0..2 {
            let p = V7_PLANE_SCENT0 + 2 + k;
            let ring = 0.25
                * (self.sample_plane(p, gx + 6.0, gy)
                    + self.sample_plane(p, gx - 6.0, gy)
                    + self.sample_plane(p, gx, gy + 6.0)
                    + self.sample_plane(p, gx, gy - 6.0));
            lap_long[k] = scent[2 + k] - ring;
        }

        // Crisp 2-octave energy gradient (1.5 and 6.0 grid cells)
        let mut egx = 0.0_f32;
        let mut egy = 0.0_f32;
        for &(step, weight) in &[(1.5_f64, 0.55_f32), (6.0_f64, 0.45_f32)] {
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
        }

        // Short-range morphogen gradient (1.5 and 4.0 grid cells -> sharp membranes & organs)
        let mut sgx = 0.0_f32;
        let mut sgy = 0.0_f32;
        for &(step, weight) in &[(1.5_f64, 0.60_f32), (4.0_f64, 0.40_f32)] {
            let inv_span = (2.0 * step) as f32;
            let mut xp = 0.0_f32;
            let mut xm = 0.0_f32;
            let mut yp = 0.0_f32;
            let mut ym = 0.0_f32;
            for (k, &wp) in short_probe.iter().enumerate() {
                let p = V7_PLANE_SCENT0 + k;
                xp += wp * self.sample_plane(p, gx + step, gy);
                xm += wp * self.sample_plane(p, gx - step, gy);
                yp += wp * self.sample_plane(p, gx, gy + step);
                ym += wp * self.sample_plane(p, gx, gy - step);
            }
            sgx += weight * (xp - xm) / inv_span;
            sgy += weight * (yp - ym) / inv_span;
        }

        // Long-range morphogen gradient (3.0 and 10.0 grid cells -> concentric shells & moats)
        let mut lgx = 0.0_f32;
        let mut lgy = 0.0_f32;
        for &(step, weight) in &[(3.0_f64, 0.55_f32), (10.0_f64, 0.45_f32)] {
            let inv_span = (2.0 * step) as f32;
            let mut xp = 0.0_f32;
            let mut xm = 0.0_f32;
            let mut yp = 0.0_f32;
            let mut ym = 0.0_f32;
            for (k, &wp) in long_probe.iter().enumerate() {
                let p = V7_PLANE_SCENT0 + 2 + k;
                xp += wp * self.sample_plane(p, gx + step, gy);
                xm += wp * self.sample_plane(p, gx - step, gy);
                yp += wp * self.sample_plane(p, gx, gy + step);
                ym += wp * self.sample_plane(p, gx, gy - step);
            }
            lgx += weight * (xp - xm) / inv_span;
            lgy += weight * (yp - ym) / inv_span;
        }

        V7FieldSample {
            e_amb,
            e_org,
            scent,
            lap_long,
            e_grad: [egx, egy],
            short_grad: [sgx, sgy],
            long_grad: [lgx, lgy],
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
        // Two physical morphogen length scales:
        // - M_0, M_1: short-range local morphogens (membranes, polarity, trails)
        // - M_2, M_3: long-range diffusing morphogens (concentric rings, stand-off shells, moats)
        let d_short = v7.field.scent_diffusion * 0.25;
        let d_long = v7.field.scent_diffusion * 2.50;
        for c in 0..V7_SCENT {
            let p = V7_PLANE_SCENT0 + c;
            let diff_c = if c < 2 { d_short } else { d_long };
            diffuse_plane_neumann(
                &mut self.planes[p * n..(p + 1) * n],
                &mut scratch,
                &self.barrier,
                gw,
                gh,
                self.clamp_y,
                diff_c,
                dt,
                inv_dx2,
                inv_dy2,
            );
        }

        // 2. Exponential decay (matched to two morphogen scales)
        let k_amb = (-v7.field.energy_decay_per_second * dt).exp() as f32;
        let k_org = (-v7.field.organic_decay_per_second * dt).exp() as f32;
        let k_scent_short = (-(v7.field.scent_decay_per_second * 1.40) * dt).exp() as f32;
        let k_scent_long = (-(v7.field.scent_decay_per_second * 0.45) * dt).exp() as f32;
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
            self.planes[V7_PLANE_SCENT0 * n + c] *= k_scent_short;
            self.planes[(V7_PLANE_SCENT0 + 1) * n + c] *= k_scent_short;
            self.planes[(V7_PLANE_SCENT0 + 2) * n + c] *= k_scent_long;
            self.planes[(V7_PLANE_SCENT0 + 3) * n + c] *= k_scent_long;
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

/// Exact analytical signed distance (`sdf <= 0` inside solid wall) and outward unit normal `(nx, ny)`
/// in continuous world units. Shared verbatim with Metal (`v7_kernels.metal`) so organisms slide
/// smoothly around curved stone arches and 4K renders have zero grid staircase artifacts.
#[must_use]
pub fn v7_barrier_sdf(
    x: f64,
    y: f64,
    ww: f64,
    wh: f64,
    gw: usize,
    gh: usize,
    v7: &V7Config,
) -> (f64, f64, f64) {
    match v7.field.layout.as_str() {
        "baffles" => {
            let dim = ww.min(wh);
            let cell_w = ww / (gw.max(1) as f64);
            let half_t = (f64::from(v7.field.wall_thickness_cells).max(1.5) * 0.55) * cell_w;
            let arcs: &[(f64, f64, f64, f64, f64)] = &[
                (0.24, 0.28, 0.14, 0.25, 2.35),
                (0.76, 0.27, 0.15, 2.15, 4.25),
                (0.50, 0.50, 0.12, 0.65, 2.55),
                (0.24, 0.76, 0.14, 3.45, 5.45),
                (0.76, 0.75, 0.14, 4.85, 6.75),
            ];
            let mut best_d = 1.0e9_f64;
            let mut best_nx = 0.0_f64;
            let mut best_ny = 0.0_f64;
            for &(ax_f, ay_f, ar_f, a0, a1) in arcs {
                let cx = ax_f * ww;
                let cy = ay_f * wh;
                let r_arc = ar_f * dim;
                let mut dx = x - cx;
                if dx > 0.5 * ww {
                    dx -= ww;
                } else if dx < -0.5 * ww {
                    dx += ww;
                }
                let mut dy = y - cy;
                if dy > 0.5 * wh {
                    dy -= wh;
                } else if dy < -0.5 * wh {
                    dy += wh;
                }
                let a_mid = 0.5 * (a0 + a1);
                let a_half = 0.5 * (a1 - a0);
                let cm = a_mid.cos();
                let sm = a_mid.sin();
                // Rotate into arc symmetry frame (x-axis = bisector of arc)
                let lx = dx * cm + dy * sm;
                let ly = -dx * sm + dy * cm;
                let sgn = if ly >= 0.0 { 1.0 } else { -1.0 };
                let ay = ly.abs();
                let ang = ay.atan2(lx);
                let (dist_cl, lnx, lny) = if ang <= a_half {
                    let r = (lx * lx + ly * ly).sqrt();
                    if r > 1e-9 {
                        let diff = r - r_arc;
                        let s = if diff >= 0.0 { 1.0 } else { -1.0 };
                        (diff.abs(), s * (lx / r), s * (ly / r))
                    } else {
                        (r_arc, 1.0, 0.0)
                    }
                } else {
                    let ex = r_arc * a_half.cos();
                    let ey = sgn * r_arc * a_half.sin();
                    let rx = lx - ex;
                    let ry = ly - ey;
                    let r = (rx * rx + ry * ry).sqrt();
                    if r > 1e-9 {
                        (r, rx / r, ry / r)
                    } else {
                        (0.0, a_half.cos(), sgn * a_half.sin())
                    }
                };
                let sdf = dist_cl - half_t;
                if sdf < best_d {
                    best_d = sdf;
                    best_nx = lnx * cm - lny * sm;
                    best_ny = lnx * sm + lny * cm;
                }
            }
            (best_d, best_nx, best_ny)
        }
        "chambers" => {
            let cx = (v7.field.chamber_count_x as f64).max(1.0);
            let cy = (v7.field.chamber_count_y as f64).max(1.0);
            let cell_x = ww / (gw.max(1) as f64);
            let cell_y = wh / (gh.max(1) as f64);
            let half_tx = 0.5 * (f64::from(v7.field.wall_thickness_cells).max(1.0) * cell_x);
            let half_ty = 0.5 * (f64::from(v7.field.wall_thickness_cells).max(1.0) * cell_y);
            let slit_x = 0.5 * (f64::from(v7.field.slit_width_cells) * cell_x);
            let slit_y = 0.5 * (f64::from(v7.field.slit_width_cells) * cell_y);
            let room_w = ww / cx;
            let room_h = wh / cy;

            // Local coords inside nearest chamber tile centered at walls rx=0, ry=0
            let rx_raw = x.rem_euclid(room_w);
            let ry_raw = y.rem_euclid(room_h);
            let dx_wall = if rx_raw <= 0.5 * room_w {
                rx_raw
            } else {
                rx_raw - room_w
            };
            let dy_wall = if ry_raw <= 0.5 * room_h {
                ry_raw
            } else {
                ry_raw - room_h
            };

            // Vertical wall along dx_wall = 0, broken by slit at ry_raw = 0.5 * room_h
            let dist_to_slit_y = (ry_raw - 0.5 * room_h).abs();
            let (d_vw, nx_v, ny_v) = if dist_to_slit_y >= slit_y {
                let s = if dx_wall >= 0.0 { 1.0 } else { -1.0 };
                (dx_wall.abs() - half_tx, s, 0.0)
            } else {
                let dy_post = slit_y - dist_to_slit_y;
                let s_y = if ry_raw >= 0.5 * room_h { -1.0 } else { 1.0 };
                let r = (dx_wall * dx_wall + dy_post * dy_post).sqrt();
                if r > 1e-9 {
                    (r - half_tx, dx_wall / r, s_y * (dy_post / r))
                } else {
                    (-half_tx, 1.0, 0.0)
                }
            };

            // Horizontal wall along dy_wall = 0, broken by slit at rx_raw = 0.5 * room_w
            let dist_to_slit_x = (rx_raw - 0.5 * room_w).abs();
            let (d_hw, nx_h, ny_h) = if dist_to_slit_x >= slit_x {
                let s = if dy_wall >= 0.0 { 1.0 } else { -1.0 };
                (dy_wall.abs() - half_ty, 0.0, s)
            } else {
                let dx_post = slit_x - dist_to_slit_x;
                let s_x = if rx_raw >= 0.5 * room_w { -1.0 } else { 1.0 };
                let r = (dx_post * dx_post + dy_wall * dy_wall).sqrt();
                if r > 1e-9 {
                    (r - half_ty, s_x * (dx_post / r), dy_wall / r)
                } else {
                    (-half_ty, 0.0, 1.0)
                }
            };

            if d_vw <= d_hw {
                (d_vw, nx_v, ny_v)
            } else {
                (d_hw, nx_h, ny_h)
            }
        }
        _ => (1.0e9, 0.0, 0.0),
    }
}

/// Construct deterministic static Neumann barrier mask (`0 = open`, `1 = wall`) from `v7_barrier_sdf`.
#[must_use]
pub fn build_v7_barriers(gw: usize, gh: usize, ww: f64, wh: f64, v7: &V7Config) -> Vec<u8> {
    let mut mask = vec![0_u8; gw * gh];
    if !matches!(v7.field.layout.as_str(), "baffles" | "chambers") {
        return mask;
    }
    let dx = ww / (gw.max(1) as f64);
    let dy = wh / (gh.max(1) as f64);
    for y in 0..gh {
        let py = (y as f64 + 0.5) * dy;
        for x in 0..gw {
            let px = (x as f64 + 0.5) * dx;
            let (sdf, _, _) = v7_barrier_sdf(px, py, ww, wh, gw, gh, v7);
            if sdf <= 0.0 {
                mask[y * gw + x] = 1;
            }
        }
    }
    mask
}
