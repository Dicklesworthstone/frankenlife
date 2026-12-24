//! Immutable compact render projection for `field-ecology-v3` (`V3-08`, `INV-09`, `INV-10`).
//!
//! Reads the committed [`V3World`] exclusively through `&V3World` and produces
//! a self-contained [`V3RenderEpoch`] snapshot carrying compact organism render
//! rows, static barrier geometry, conserved energy, steric pressure, fluid
//! vorticity, and multi-scale morphogen slices. Never mutates scientific state.

use std::f64::consts::TAU;

use flife_core::CoreError;
use flife_core::model::{V3_MOMENT_CHANNELS, V3_MORPHOGEN_CHANNELS};
use flife_engine::v3_world::V3World;

const V3_MOMENT_COUNT: usize = V3_MOMENT_CHANNELS as usize;
const V3_MORPHOGEN_COUNT: usize = V3_MORPHOGEN_CHANNELS as usize;

/// Magic prefix of a compact binary [`V3RenderEpoch`] wire packet (for CUDA / offline export).
pub const V3_EPOCH_MAGIC: [u8; 8] = *b"FLV3EPCH";

/// Compact per-organism render attributes projected purely from committed state (`INV-09`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct V3RenderCell {
    /// World x position.
    pub x: f32,
    /// World y position.
    pub y: f32,
    /// Body heading angle in radians.
    pub heading: f32,
    /// Normalized display lightness energy factor in `[0, 1]`.
    pub energy_norm: f32,
    /// Luminous linear RGB color derived from 8D chemical affinity + epigenetic state `h`.
    pub rgb: [f32; 3],
    /// Epigenetic state projection `h_0` in `[-1, 1]` for diagnostic inspection.
    pub h0: f32,
    /// Founding lineage bucket for lineage visualization.
    pub lineage_slot: u16,
}

/// Immutable read-only snapshot of one committed `field-ecology-v3` tick (`INV-10`).
#[derive(Debug, Clone, PartialEq)]
pub struct V3RenderEpoch {
    /// Committed simulation tick.
    pub tick: u64,
    /// World width in world units.
    pub world_width: f64,
    /// World height in world units.
    pub world_height: f64,
    /// Field grid width in cells.
    pub grid_width: u32,
    /// Field grid height in cells.
    pub grid_height: u32,
    /// Visual cell radius in world units (presentation only, `INV-09`).
    pub cell_radius: f32,
    /// Compact projected live organisms in ascending identity order.
    pub cells: Vec<V3RenderCell>,
    /// Conserved energy plane `e` (`grid_width * grid_height`).
    pub energy: Vec<f32>,
    /// Static impermeable barrier mask `B` (`grid_width * grid_height`).
    pub barrier: Vec<f32>,
    /// Steric pressure plane `P(rho)` (`grid_width * grid_height`).
    pub pressure: Vec<f32>,
    /// Fluid vorticity plane `omega` (`grid_width * grid_height`).
    pub vorticity: Vec<f32>,
    /// Fluid x-velocity `u_x` (`grid_width * grid_height`).
    pub fluid_ux: Vec<f32>,
    /// Fluid y-velocity `u_y` (`grid_width * grid_height`).
    pub fluid_uy: Vec<f32>,
    /// 4 representative octave morphogen planes `(s_0, s_2, s_4, s_6)` for diagnostic & aura views.
    pub morphogen_octaves: [Vec<f32>; 4],
}

/// Fixed pure color mapping from an organism's 8D chemical affinity vector,
/// 8D epigenetic state `h`, and normalized energy into vivid linear RGB
/// (legacy `"epigenetic"` mode with `±0.65 rad` hue modulation).
#[must_use]
pub fn v3_chemistry_epigenetic_rgb(
    affinity: &[f64; V3_MOMENT_COUNT],
    h: &[f32],
    energy_norm: f32,
) -> [f32; 3] {
    v3_organism_rgb(affinity, h, energy_norm, 0, "epigenetic")
}

/// Pure `INV-09` organism color projection supporting three visual modes:
/// - `"species"` (Option A): clean monochrome hue from 8D heritable affinity with
///   natural chroma axis spanning porcelain ivory/white/silver to vivid neon, plus
///   subtle tonal relief from energy and `h_0` (zero hue confetti across clonal tissues!).
/// - `"epigenetic"` (Option B legacy): 8D affinity hue shifted `±0.65 rad` by `h_0`.
/// - `"lineage"` (Option C): golden-angle flat species tint keyed by `lineage_slot`.
#[must_use]
pub fn v3_organism_rgb(
    affinity: &[f64; V3_MOMENT_COUNT],
    h: &[f32],
    energy_norm: f32,
    lineage_slot: u16,
    color_mode: &str,
) -> [f32; 3] {
    let e_clamped = f64::from(energy_norm.clamp(0.0, 1.0));
    let h0 = f64::from(h.first().copied().unwrap_or(0.0));
    let h1 = f64::from(h.get(1).copied().unwrap_or(0.0));

    match color_mode {
        "species" => {
            let cx = affinity[0] + 0.707 * affinity[2] - 0.707 * affinity[4] + 0.5 * affinity[6];
            let cy = affinity[1] + 0.707 * affinity[3] + 0.707 * affinity[5] - 0.5 * affinity[7];
            // 3rd orthogonal projection on S^7: ~85% of species express vivid jewel hues
            // (emerald, electric magenta, crimson, gold, cobalt, cyan) while high-pole
            // species (|cz| > 0.55) naturally express crisp porcelain white/ivory/silver!
            let cz = 0.5
                * (affinity[0] - affinity[2] + affinity[4] - affinity[6] + affinity[1]
                    - affinity[3]
                    + affinity[5]
                    - affinity[7]);
            let hue = cy.atan2(cx).rem_euclid(TAU);
            let pole = ((cz.abs() - 0.55) / 0.35).clamp(0.0, 1.0);
            let chroma = (0.94 * (1.0 - 0.90 * pole * pole)).clamp(0.06, 0.96);
            let white_lift = pole * pole * 0.28;
            let lightness = (0.30 + 0.36 * e_clamped + 0.05 * h0 + white_lift).clamp(0.20, 0.94);
            hsl_to_rgb(hue / TAU, chroma, lightness)
        }
        "lineage" => {
            let frac = (f64::from(lineage_slot) * 0.618_033_988_749_894_9).rem_euclid(1.0);
            let chroma = (0.72 + 0.16 * h1.abs()).clamp(0.45, 0.94);
            let lightness = (0.36 + 0.40 * e_clamped + 0.05 * h0).clamp(0.24, 0.90);
            hsl_to_rgb(frac, chroma, lightness)
        }
        _ => {
            let cx = affinity[0] + 0.707 * affinity[2] - 0.707 * affinity[4] + 0.5 * affinity[6];
            let cy = affinity[1] + 0.707 * affinity[3] + 0.707 * affinity[5] - 0.5 * affinity[7];
            let base_hue = cy.atan2(cx); // [-pi, pi]
            let hue = (base_hue + 0.65 * h0).rem_euclid(TAU);
            let chroma =
                (0.55 + 0.35 * (cx.hypot(cy)).min(1.0) + 0.10 * h1.abs()).clamp(0.35, 0.96);
            let lightness = (0.38 + 0.42 * e_clamped + 0.08 * h1).clamp(0.24, 0.92);
            hsl_to_rgb(hue / TAU, chroma, lightness)
        }
    }
}

#[inline]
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

impl V3RenderEpoch {
    /// Project an immutable read-only [`V3RenderEpoch`] directly from `&V3World` (`INV-09`).
    #[must_use]
    pub fn from_world(world: &V3World) -> Self {
        let field = world.field();
        let grid = field.grid();
        let e_scale = world
            .config()
            .config()
            .sensors
            .internal_energy_scale
            .max(1e-6);
        let cell_radius = world.v3_config().visual.cell_radius_world_units as f32;
        let color_mode = world.v3_config().visual.color_mode.as_str();

        let mut cells = Vec::with_capacity(world.organisms().len());
        for org in world.organisms() {
            let energy_norm = (org.energy / (org.energy + e_scale)).clamp(0.0, 1.0) as f32;
            let lineage_slot = (org.lineage.get() % 65_535) as u16;
            let rgb = v3_organism_rgb(
                &org.genome.affinity,
                &org.recurrent_state,
                energy_norm,
                lineage_slot,
                color_mode,
            );
            cells.push(V3RenderCell {
                x: org.position[0] as f32,
                y: org.position[1] as f32,
                heading: org.heading as f32,
                energy_norm,
                rgb,
                h0: org.recurrent_state[0],
                lineage_slot,
            });
        }

        // Representative channel from each of the 4 morphogen octaves (0, 2, 4, 6)
        let m_idx = [0, 2, 4, 6.min(V3_MORPHOGEN_COUNT - 1)];
        let morphogen_octaves = [
            field.morphogen(m_idx[0]).to_vec(),
            field.morphogen(m_idx[1]).to_vec(),
            field.morphogen(m_idx[2]).to_vec(),
            field.morphogen(m_idx[3]).to_vec(),
        ];

        Self {
            tick: world.tick().get(),
            world_width: grid.world_width(),
            world_height: grid.world_height(),
            grid_width: grid.cells_x(),
            grid_height: grid.cells_y(),
            cell_radius,
            cells,
            energy: field.energy().to_vec(),
            barrier: field.barrier().to_vec(),
            pressure: field.pressure().to_vec(),
            vorticity: field.vorticity().to_vec(),
            fluid_ux: field.fluid_ux().to_vec(),
            fluid_uy: field.fluid_uy().to_vec(),
            morphogen_octaves,
        }
    }

    /// Encode this render epoch into a compact little-endian binary packet for
    /// cross-process streaming (e.g., from `trj` CUDA worker to `flife render`).
    #[must_use]
    pub fn encode_bytes(&self) -> Vec<u8> {
        let grid_n = (self.grid_width as usize) * (self.grid_height as usize);
        let mut out = Vec::with_capacity(64 + self.cells.len() * 34 + grid_n * 10 * 4);
        out.extend_from_slice(&V3_EPOCH_MAGIC);
        out.extend_from_slice(&self.tick.to_le_bytes());
        out.extend_from_slice(&self.world_width.to_bits().to_le_bytes());
        out.extend_from_slice(&self.world_height.to_bits().to_le_bytes());
        out.extend_from_slice(&self.grid_width.to_le_bytes());
        out.extend_from_slice(&self.grid_height.to_le_bytes());
        out.extend_from_slice(&self.cell_radius.to_bits().to_le_bytes());
        out.extend_from_slice(&(self.cells.len() as u32).to_le_bytes());
        for c in &self.cells {
            out.extend_from_slice(&c.x.to_bits().to_le_bytes());
            out.extend_from_slice(&c.y.to_bits().to_le_bytes());
            out.extend_from_slice(&c.heading.to_bits().to_le_bytes());
            out.extend_from_slice(&c.energy_norm.to_bits().to_le_bytes());
            out.extend_from_slice(&c.rgb[0].to_bits().to_le_bytes());
            out.extend_from_slice(&c.rgb[1].to_bits().to_le_bytes());
            out.extend_from_slice(&c.rgb[2].to_bits().to_le_bytes());
            out.extend_from_slice(&c.h0.to_bits().to_le_bytes());
            out.extend_from_slice(&c.lineage_slot.to_le_bytes());
        }
        let write_plane = |buf: &mut Vec<u8>, slice: &[f32]| {
            for &v in slice {
                buf.extend_from_slice(&v.to_bits().to_le_bytes());
            }
        };
        write_plane(&mut out, &self.energy);
        write_plane(&mut out, &self.barrier);
        write_plane(&mut out, &self.pressure);
        write_plane(&mut out, &self.vorticity);
        write_plane(&mut out, &self.fluid_ux);
        write_plane(&mut out, &self.fluid_uy);
        for m in &self.morphogen_octaves {
            write_plane(&mut out, m);
        }
        out
    }

    /// Decode a binary [`V3RenderEpoch`] packet produced by [`Self::encode_bytes`]
    /// or the native CUDA v3 worker (`V3-10`).
    ///
    /// # Errors
    /// [`CoreError::IncompatibleCheckpoint`] if header or byte length is invalid.
    pub fn decode_bytes(bytes: &[u8]) -> Result<Self, CoreError> {
        let bad = |msg: &str| CoreError::IncompatibleCheckpoint {
            reason: msg.to_owned(),
        };
        let mut cur = 0_usize;
        let take = |c: &mut usize, n: usize| -> Result<&[u8], CoreError> {
            let end = c.checked_add(n).ok_or_else(|| bad("epoch overflow"))?;
            if end > bytes.len() {
                return Err(bad("truncated v3 render epoch"));
            }
            let s = &bytes[*c..end];
            *c = end;
            Ok(s)
        };
        let take_u16 = |c: &mut usize| -> Result<u16, CoreError> {
            let b = take(c, 2)?;
            Ok(u16::from_le_bytes([b[0], b[1]]))
        };
        let take_u32 = |c: &mut usize| -> Result<u32, CoreError> {
            let b = take(c, 4)?;
            Ok(u32::from_le_bytes([b[0], b[1], b[2], b[3]]))
        };
        let take_u64 = |c: &mut usize| -> Result<u64, CoreError> {
            let b = take(c, 8)?;
            Ok(u64::from_le_bytes([
                b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7],
            ]))
        };
        let take_f32 =
            |c: &mut usize| -> Result<f32, CoreError> { Ok(f32::from_bits(take_u32(c)?)) };
        let take_f64 =
            |c: &mut usize| -> Result<f64, CoreError> { Ok(f64::from_bits(take_u64(c)?)) };

        if take(&mut cur, 8)? != V3_EPOCH_MAGIC {
            return Err(bad("invalid v3 render epoch magic"));
        }
        let tick = take_u64(&mut cur)?;
        let world_width = take_f64(&mut cur)?;
        let world_height = take_f64(&mut cur)?;
        let grid_width = take_u32(&mut cur)?;
        let grid_height = take_u32(&mut cur)?;
        let cell_radius = take_f32(&mut cur)?;
        let n_cells = take_u32(&mut cur)? as usize;

        let mut cells = Vec::with_capacity(n_cells);
        for _ in 0..n_cells {
            cells.push(V3RenderCell {
                x: take_f32(&mut cur)?,
                y: take_f32(&mut cur)?,
                heading: take_f32(&mut cur)?,
                energy_norm: take_f32(&mut cur)?,
                rgb: [
                    take_f32(&mut cur)?,
                    take_f32(&mut cur)?,
                    take_f32(&mut cur)?,
                ],
                h0: take_f32(&mut cur)?,
                lineage_slot: take_u16(&mut cur)?,
            });
        }
        let grid_n = (grid_width as usize)
            .checked_mul(grid_height as usize)
            .ok_or_else(|| bad("grid overflow"))?;
        let read_plane = |c: &mut usize| -> Result<Vec<f32>, CoreError> {
            let mut v = Vec::with_capacity(grid_n);
            for _ in 0..grid_n {
                v.push(take_f32(c)?);
            }
            Ok(v)
        };
        let energy = read_plane(&mut cur)?;
        let barrier = read_plane(&mut cur)?;
        let pressure = read_plane(&mut cur)?;
        let vorticity = read_plane(&mut cur)?;
        let fluid_ux = read_plane(&mut cur)?;
        let fluid_uy = read_plane(&mut cur)?;
        let morphogen_octaves = [
            read_plane(&mut cur)?,
            read_plane(&mut cur)?,
            read_plane(&mut cur)?,
            read_plane(&mut cur)?,
        ];
        if cur != bytes.len() {
            return Err(bad("trailing bytes in v3 render epoch"));
        }
        Ok(Self {
            tick,
            world_width,
            world_height,
            grid_width,
            grid_height,
            cell_radius,
            cells,
            energy,
            barrier,
            pressure,
            vorticity,
            fluid_ux,
            fluid_uy,
            morphogen_octaves,
        })
    }
}
