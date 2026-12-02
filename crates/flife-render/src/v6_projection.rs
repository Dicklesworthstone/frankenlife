//! Pure read-only (`INV-09`, `INV-10`) render projection for `field-ecology-v6`
//! ("Continuum Protoplasm").
//!
//! Projects a committed [`V6World`] (or raw Metal render snapshot) exclusively by
//! shared reference into a compact, immutable [`V6RenderEpoch`] (`.v6epoch`, magic
//! `FLV6EP08`) containing variable-radius cells, velocities, headings, contacts,
//! armor/bite investments, pure `INV-09` display RGB, conserved energy planes,
//! projected 8-channel chemical wave RGB/magnitude, viscous fluid velocity `(u_x, u_y)`,
//! and static barriers. Never mutates scientific state.

use std::f64::consts::TAU;

use flife_core::CoreError;
use flife_core::model::V6_CHEM_CHANNELS;
use flife_engine::v6_world::V6World;

const V6_CHEM: usize = V6_CHEM_CHANNELS as usize;
const V6_PLANE_E_AMB: usize = 0;
const V6_PLANE_E_ORG: usize = 1;
const V6_PLANE_CHEM0: usize = 2;
const V6_PLANE_UX: usize = 10;
const V6_PLANE_UY: usize = 11;

/// Magic prefix of a compact binary [`V6RenderEpoch`] packet (`.v6epoch`, v8).
pub const V6_EPOCH_MAGIC: [u8; 8] = *b"FLV6EP08";

/// One organism's immutable visual row inside a [`V6RenderEpoch`] (`INV-09`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct V6RenderCell {
    /// World coordinates `(x, y)`.
    pub pos: [f32; 2],
    /// Velocity `(vx, vy)` (`world_units / s`).
    pub vel: [f32; 2],
    /// Heading angle in radians (cleavage/polarity orientation).
    pub heading: f32,
    /// Dynamic continuous physical cell radius (`world_units`).
    pub radius: f32,
    /// Normalized metabolic ATP energy `E / (E + 10.0)` in `[0, 1]`.
    pub energy_norm: f32,
    /// Touching neighbor contact count (drives interior/frontier layering views).
    pub contacts: u16,
    /// Active dermal armor investment `[0, 1]`.
    pub armor: f32,
    /// Active contact-engulfment bite investment `[0, 1]`.
    pub bite: f32,
    /// Projected linear sRGB display color `[r, g, b]` in `[0, 1]`.
    pub rgb: [f32; 3],
}

/// Immutable read-only render snapshot of one committed `field-ecology-v6` tick (`INV-10`).
#[derive(Debug, Clone, PartialEq)]
pub struct V6RenderEpoch {
    /// Committed simulation tick.
    pub tick: u64,
    /// Continuous world width.
    pub world_width: f32,
    /// Continuous world height.
    pub world_height: f32,
    /// Field grid width.
    pub grid_width: u32,
    /// Field grid height.
    pub grid_height: u32,
    /// Baseline cell radius `r_0`.
    pub base_radius: f32,
    /// Minimum cell radius `r_min`.
    pub min_radius: f32,
    /// Maximum cell radius `r_max`.
    pub max_radius: f32,
    /// Whether Y is clamped (benthic floor/ceiling) rather than toroidal.
    pub clamp_y: bool,
    /// Plane 0: conserved ambient primary energy `E_amb`.
    pub e_amb: Vec<f32>,
    /// Plane 1: conserved organic cross-feeding/corpse energy `E_org`.
    pub e_org: Vec<f32>,
    /// Projected linear RGB of the 8-channel chemical wave field `M[0..8]` per grid cell.
    pub chem_rgb: Vec<[f32; 3]>,
    /// L2 norm `||M||_2` of the 8-channel chemical field per grid cell.
    pub chem_mag: Vec<f32>,
    /// Viscous 2D fluid velocity `(u_x, u_y)` per grid cell.
    pub fluid_u: Vec<[f32; 2]>,
    /// Static barrier mask (`0` open, `1` solid).
    pub barrier: Vec<u8>,
    /// All live variable-radius cells.
    pub cells: Vec<V6RenderCell>,
}

/// Project an 8D chemical signature vector `c` on `S^7` to `(hue, pearl_ivory)` in `[0, 1]^2`.
#[inline]
fn chem8_hue_pearl(c: &[f32; V6_CHEM]) -> (f64, f64) {
    let ax = f64::from(c[0]) + 0.55 * f64::from(c[2]) - 0.45 * f64::from(c[4])
        + 0.35 * f64::from(c[6]);
    let ay = f64::from(c[1]) + 0.55 * f64::from(c[3]) - 0.45 * f64::from(c[5])
        - 0.35 * f64::from(c[7]);
    let hue = ay.atan2(ax).rem_euclid(TAU) / TAU;
    let pearl = ((f64::from(c[4]) + f64::from(c[5])) * 0.55 - 0.22).clamp(0.0, 1.0);
    (hue, pearl)
}

/// Pure `INV-09` darkfield biological RGB projection for `field-ecology-v6`:
/// - `"expressed"` (default): vivid darkfield jewel colors from expressed 8D epigenetic
///   chemistry `c_eff` on `S^7`, modulated by ATP brightness, porcelain armor sheen, and
///   warm crimson-amber bite accent.
/// - `"genome"`: identical chromatic manifold driven by heritable `c_base` (proves
///   clonal epigenetic organ differentiation when paired with `"expressed"`).
/// - `"layer"`: diagnostic anatomical layering view (interior core = deep cobalt/emerald,
///   mid tissue = warm gold, exposed frontier skin = bright coral-ivory).
/// - `"size"`: diagnostic cell-radius polymorphism view (micro-swarmers = electric cyan-violet,
///   medium = luminous emerald, giant boulders = incandescent amber-gold).
/// - `"trophic"`: diagnostic ecological role view (grazers = emerald-aqua, armored shells =
///   porcelain-ice, predators = vermilion-scarlet).
#[must_use]
#[allow(clippy::too_many_arguments)]
pub fn v6_organism_rgb(
    expressed_chem: &[f32; V6_CHEM],
    base_chem: &[f32; V6_CHEM],
    radius: f32,
    base_radius: f32,
    contacts: u16,
    armor: f32,
    bite: f32,
    energy_norm: f32,
    color_mode: &str,
) -> [f32; 3] {
    let e_n = energy_norm.clamp(0.0, 1.0);
    match color_mode {
        "layer" => {
            let c = (f32::from(contacts) / 6.0).clamp(0.0, 1.0);
            let boost = 0.52 + 0.48 * e_n;
            // Frontier (c=0): luminous coral-ivory; mid (c=0.5): golden-amber; deep core (c=1): deep emerald-cobalt
            let (r, g, b) = if c < 0.5 {
                let u = c * 2.0;
                (0.98 - 0.12 * u, 0.42 + 0.36 * u, 0.52 - 0.36 * u)
            } else {
                let u = (c - 0.5) * 2.0;
                (0.86 - 0.74 * u, 0.78 - 0.16 * u, 0.16 + 0.78 * u)
            };
            [
                (r * boost).clamp(0.0, 1.0),
                (g * boost).clamp(0.0, 1.0),
                (b * boost).clamp(0.0, 1.0),
            ]
        }
        "size" => {
            let t = ((radius / base_radius.max(1e-4) - 0.55) / 2.05).clamp(0.0, 1.0);
            let boost = 0.55 + 0.45 * e_n;
            let (r, g, b) = if t < 0.45 {
                let u = t / 0.45;
                (0.18 - 0.10 * u, 0.52 + 0.40 * u, 0.98 - 0.36 * u)
            } else {
                let u = (t - 0.45) / 0.55;
                (0.08 + 0.92 * u, 0.92 - 0.24 * u, 0.62 - 0.48 * u)
            };
            [
                (r * boost).clamp(0.0, 1.0),
                (g * boost).clamp(0.0, 1.0),
                (b * boost).clamp(0.0, 1.0),
            ]
        }
        "trophic" => {
            let a = armor.clamp(0.0, 1.0);
            let b_eff = bite.clamp(0.0, 1.0);
            let g_eff = (1.0 - 0.6 * a - 0.6 * b_eff).clamp(0.05, 1.0);
            let sum = (a + b_eff + g_eff).max(1e-6);
            let wa = a / sum;
            let wb = b_eff / sum;
            let wg = g_eff / sum;
            let boost = 0.54 + 0.46 * e_n;
            let r = (0.08 * wg + 1.04 * wb + 0.86 * wa) * boost;
            let g = (0.94 * wg + 0.22 * wb + 0.94 * wa) * boost;
            let b = (0.52 * wg + 0.08 * wb + 1.06 * wa) * boost;
            [r.clamp(0.0, 1.0), g.clamp(0.0, 1.0), b.clamp(0.0, 1.0)]
        }
        mode => {
            let vec = if mode == "genome" {
                base_chem
            } else {
                expressed_chem
            };
            let (hue, pearl) = chem8_hue_pearl(vec);
            let sat = (0.94 - 0.58 * pearl).clamp(0.20, 0.98);
            let lit = (0.30 + 0.36 * f64::from(e_n) + 0.20 * pearl).clamp(0.22, 0.90);
            let mut rgb = hsl_to_rgb(hue, sat, lit);

            let armor_hi = ((armor - 0.35) / 0.55).clamp(0.0, 1.0);
            let bite_hi = ((bite - 0.35) / 0.55).clamp(0.0, 1.0);
            rgb[0] = (rgb[0] + 0.24 * bite_hi + 0.20 * armor_hi).clamp(0.0, 1.0);
            rgb[1] = (rgb[1] - 0.08 * bite_hi + 0.22 * armor_hi).clamp(0.0, 1.0);
            rgb[2] = (rgb[2] - 0.14 * bite_hi + 0.26 * armor_hi).clamp(0.0, 1.0);
            rgb
        }
    }
}

/// Project an 8-channel chemical field vector `M[0..8]` into linear RGB + L2 norm for `field-overlay`.
#[must_use]
pub fn v6_chem_field_rgb(m: &[f32; V6_CHEM]) -> ([f32; 3], f32) {
    let mut n2 = 0.0_f32;
    for &x in m {
        n2 += x * x;
    }
    let mag = n2.sqrt();
    if mag <= 1e-6 {
        return ([0.0, 0.0, 0.0], 0.0);
    }
    let inv = mag.recip();
    let unit = [
        m[0] * inv,
        m[1] * inv,
        m[2] * inv,
        m[3] * inv,
        m[4] * inv,
        m[5] * inv,
        m[6] * inv,
        m[7] * inv,
    ];
    let (hue, pearl) = chem8_hue_pearl(&unit);
    let sat = (0.90 - 0.35 * pearl).clamp(0.35, 0.96);
    let rgb = hsl_to_rgb(hue, sat, 0.52);
    (rgb, mag)
}

fn hsl_to_rgb(h: f64, s: f64, l: f64) -> [f32; 3] {
    let c = (1.0 - (2.0 * l - 1.0).abs()) * s;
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
    let m = l - 0.5 * c;
    [
        (r1 + m).clamp(0.0, 1.0) as f32,
        (g1 + m).clamp(0.0, 1.0) as f32,
        (b1 + m).clamp(0.0, 1.0) as f32,
    ]
}

impl V6RenderEpoch {
    /// Project a committed CPU [`V6World`] by shared reference (`INV-09`).
    #[must_use]
    pub fn from_cpu_world(world: &V6World, color_mode: &str) -> Self {
        let cfg = world.validated().config();
        let v6 = world.v6_config();
        let r0 = v6.tissue.base_radius as f32;
        let r_min = (v6.tissue.base_radius * v6.tissue.min_radius_mult) as f32;
        let r_max = (v6.tissue.base_radius * v6.tissue.max_radius_mult) as f32;
        let gw = world.field.width;
        let gh = world.field.height;
        let n = gw * gh;

        let e_amb = world.field.planes[V6_PLANE_E_AMB * n..(V6_PLANE_E_AMB + 1) * n].to_vec();
        let e_org = world.field.planes[V6_PLANE_E_ORG * n..(V6_PLANE_E_ORG + 1) * n].to_vec();
        let (chem_rgb, chem_mag, fluid_u) = project_field_planes(&world.field.planes, n);

        let cells = world
            .organisms()
            .iter()
            .map(|o| {
                let e_norm = (o.energy as f32 / (o.energy as f32 + 10.0)).clamp(0.0, 1.0);
                let rgb = v6_organism_rgb(
                    &o.expressed_chem,
                    &o.genome.base_chem,
                    o.radius as f32,
                    r0,
                    o.last_contacts,
                    o.last_armor,
                    o.last_bite,
                    e_norm,
                    color_mode,
                );
                V6RenderCell {
                    pos: [o.pos[0] as f32, o.pos[1] as f32],
                    vel: [o.vel[0] as f32, o.vel[1] as f32],
                    heading: o.heading as f32,
                    radius: o.radius as f32,
                    energy_norm: e_norm,
                    contacts: o.last_contacts,
                    armor: o.last_armor,
                    bite: o.last_bite,
                    rgb,
                }
            })
            .collect();

        Self {
            tick: world.tick().get(),
            world_width: cfg.world.width as f32,
            world_height: cfg.world.height as f32,
            grid_width: gw as u32,
            grid_height: gh as u32,
            base_radius: r0,
            min_radius: r_min,
            max_radius: r_max,
            clamp_y: v6.fluid.layout == "benthic",
            e_amb,
            e_org,
            chem_rgb,
            chem_mag,
            fluid_u,
            barrier: world.field.barrier.clone(),
            cells,
        }
    }

    /// Construct from raw field planes + pre-projected cells (for Metal fast path).
    #[must_use]
    #[allow(clippy::too_many_arguments)]
    pub fn from_raw_planes(
        tick: u64,
        world_width: f32,
        world_height: f32,
        grid_width: u32,
        grid_height: u32,
        base_radius: f32,
        min_radius: f32,
        max_radius: f32,
        clamp_y: bool,
        planes: &[f32],
        barrier: Vec<u8>,
        cells: Vec<V6RenderCell>,
    ) -> Self {
        let n = (grid_width as usize) * (grid_height as usize);
        let e_amb = planes[V6_PLANE_E_AMB * n..(V6_PLANE_E_AMB + 1) * n].to_vec();
        let e_org = planes[V6_PLANE_E_ORG * n..(V6_PLANE_E_ORG + 1) * n].to_vec();
        let (chem_rgb, chem_mag, fluid_u) = project_field_planes(planes, n);
        Self {
            tick,
            world_width,
            world_height,
            grid_width,
            grid_height,
            base_radius,
            min_radius,
            max_radius,
            clamp_y,
            e_amb,
            e_org,
            chem_rgb,
            chem_mag,
            fluid_u,
            barrier,
            cells,
        }
    }

    /// Encode compact `.v6epoch` (`FLV6EP08`) binary frame.
    #[must_use]
    pub fn encode_bytes(&self) -> Vec<u8> {
        let n_grid = (self.grid_width as usize) * (self.grid_height as usize);
        let n_cells = self.cells.len();
        let mut out = Vec::with_capacity(64 + n_grid * 33 + n_cells * 46);
        out.extend_from_slice(&V6_EPOCH_MAGIC);
        out.extend_from_slice(&self.tick.to_le_bytes());
        out.extend_from_slice(&self.world_width.to_le_bytes());
        out.extend_from_slice(&self.world_height.to_le_bytes());
        out.extend_from_slice(&self.grid_width.to_le_bytes());
        out.extend_from_slice(&self.grid_height.to_le_bytes());
        out.extend_from_slice(&self.base_radius.to_le_bytes());
        out.extend_from_slice(&self.min_radius.to_le_bytes());
        out.extend_from_slice(&self.max_radius.to_le_bytes());
        out.push(u8::from(self.clamp_y));
        out.extend_from_slice(&[0_u8; 3]);
        out.extend_from_slice(&(n_cells as u32).to_le_bytes());

        for &v in &self.e_amb {
            out.extend_from_slice(&v.to_le_bytes());
        }
        for &v in &self.e_org {
            out.extend_from_slice(&v.to_le_bytes());
        }
        for c in &self.chem_rgb {
            for &ch in c {
                out.extend_from_slice(&ch.to_le_bytes());
            }
        }
        for &v in &self.chem_mag {
            out.extend_from_slice(&v.to_le_bytes());
        }
        for u in &self.fluid_u {
            out.extend_from_slice(&u[0].to_le_bytes());
            out.extend_from_slice(&u[1].to_le_bytes());
        }
        out.extend_from_slice(&self.barrier);

        for cell in &self.cells {
            out.extend_from_slice(&cell.pos[0].to_le_bytes());
            out.extend_from_slice(&cell.pos[1].to_le_bytes());
            out.extend_from_slice(&cell.vel[0].to_le_bytes());
            out.extend_from_slice(&cell.vel[1].to_le_bytes());
            out.extend_from_slice(&cell.heading.to_le_bytes());
            out.extend_from_slice(&cell.radius.to_le_bytes());
            out.extend_from_slice(&cell.energy_norm.to_le_bytes());
            out.extend_from_slice(&cell.contacts.to_le_bytes());
            out.extend_from_slice(&cell.armor.to_le_bytes());
            out.extend_from_slice(&cell.bite.to_le_bytes());
            out.extend_from_slice(&cell.rgb[0].to_le_bytes());
            out.extend_from_slice(&cell.rgb[1].to_le_bytes());
            out.extend_from_slice(&cell.rgb[2].to_le_bytes());
        }
        out
    }

    /// Decode compact `.v6epoch` (`FLV6EP08`) binary frame.
    ///
    /// # Errors
    /// Returns [`CoreError`] on magic mismatch or truncated payload.
    pub fn decode_bytes(bytes: &[u8]) -> Result<Self, CoreError> {
        let mut cur = 0_usize;
        let read_exact = |cur: &mut usize, n: usize| -> Result<&[u8], CoreError> {
            let end = cur.checked_add(n).ok_or(CoreError::Overflow {
                quantity: "v6epoch offset",
            })?;
            if end > bytes.len() {
                return Err(CoreError::LayoutMismatch {
                    buffer: "v6epoch",
                    detail: "unexpected EOF".to_owned(),
                });
            }
            let s = &bytes[*cur..end];
            *cur = end;
            Ok(s)
        };
        let rf32 = |cur: &mut usize| -> Result<f32, CoreError> {
            let b = read_exact(cur, 4)?;
            Ok(f32::from_le_bytes([b[0], b[1], b[2], b[3]]))
        };
        let ru32 = |cur: &mut usize| -> Result<u32, CoreError> {
            let b = read_exact(cur, 4)?;
            Ok(u32::from_le_bytes([b[0], b[1], b[2], b[3]]))
        };
        let ru64 = |cur: &mut usize| -> Result<u64, CoreError> {
            let b = read_exact(cur, 8)?;
            Ok(u64::from_le_bytes([
                b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7],
            ]))
        };

        if read_exact(&mut cur, 8)? != V6_EPOCH_MAGIC {
            return Err(CoreError::LayoutMismatch {
                buffer: "v6epoch",
                detail: "invalid FLV6EP08 magic".to_owned(),
            });
        }
        let tick = ru64(&mut cur)?;
        let world_width = rf32(&mut cur)?;
        let world_height = rf32(&mut cur)?;
        let grid_width = ru32(&mut cur)?;
        let grid_height = ru32(&mut cur)?;
        let base_radius = rf32(&mut cur)?;
        let min_radius = rf32(&mut cur)?;
        let max_radius = rf32(&mut cur)?;
        let flags = read_exact(&mut cur, 4)?;
        let clamp_y = flags[0] != 0;
        let n_cells = ru32(&mut cur)? as usize;

        let n_grid = (grid_width as usize)
            .checked_mul(grid_height as usize)
            .ok_or(CoreError::Overflow {
                quantity: "v6epoch grid",
            })?;
        let mut e_amb = Vec::with_capacity(n_grid);
        for _ in 0..n_grid {
            e_amb.push(rf32(&mut cur)?);
        }
        let mut e_org = Vec::with_capacity(n_grid);
        for _ in 0..n_grid {
            e_org.push(rf32(&mut cur)?);
        }
        let mut chem_rgb = Vec::with_capacity(n_grid);
        for _ in 0..n_grid {
            chem_rgb.push([rf32(&mut cur)?, rf32(&mut cur)?, rf32(&mut cur)?]);
        }
        let mut chem_mag = Vec::with_capacity(n_grid);
        for _ in 0..n_grid {
            chem_mag.push(rf32(&mut cur)?);
        }
        let mut fluid_u = Vec::with_capacity(n_grid);
        for _ in 0..n_grid {
            fluid_u.push([rf32(&mut cur)?, rf32(&mut cur)?]);
        }
        let barrier = read_exact(&mut cur, n_grid)?.to_vec();

        let mut cells = Vec::with_capacity(n_cells);
        for _ in 0..n_cells {
            let pos = [rf32(&mut cur)?, rf32(&mut cur)?];
            let vel = [rf32(&mut cur)?, rf32(&mut cur)?];
            let heading = rf32(&mut cur)?;
            let radius = rf32(&mut cur)?;
            let energy_norm = rf32(&mut cur)?;
            let cb = read_exact(&mut cur, 2)?;
            let contacts = u16::from_le_bytes([cb[0], cb[1]]);
            let armor = rf32(&mut cur)?;
            let bite = rf32(&mut cur)?;
            let rgb = [rf32(&mut cur)?, rf32(&mut cur)?, rf32(&mut cur)?];
            cells.push(V6RenderCell {
                pos,
                vel,
                heading,
                radius,
                energy_norm,
                contacts,
                armor,
                bite,
                rgb,
            });
        }

        Ok(Self {
            tick,
            world_width,
            world_height,
            grid_width,
            grid_height,
            base_radius,
            min_radius,
            max_radius,
            clamp_y,
            e_amb,
            e_org,
            chem_rgb,
            chem_mag,
            fluid_u,
            barrier,
            cells,
        })
    }
}

fn project_field_planes(planes: &[f32], n: usize) -> (Vec<[f32; 3]>, Vec<f32>, Vec<[f32; 2]>) {
    let mut chem_rgb = Vec::with_capacity(n);
    let mut chem_mag = Vec::with_capacity(n);
    let mut fluid_u = Vec::with_capacity(n);
    for i in 0..n {
        let mut m = [0.0_f32; V6_CHEM];
        for (c, slot) in m.iter_mut().enumerate() {
            *slot = planes[(V6_PLANE_CHEM0 + c) * n + i];
        }
        let (rgb, mag) = v6_chem_field_rgb(&m);
        chem_rgb.push(rgb);
        chem_mag.push(mag);
        fluid_u.push([
            planes[V6_PLANE_UX * n + i],
            planes[V6_PLANE_UY * n + i],
        ]);
    }
    (chem_rgb, chem_mag, fluid_u)
}
