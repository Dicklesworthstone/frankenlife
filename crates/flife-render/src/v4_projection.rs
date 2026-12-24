//! Immutable compact render projection for `field-ecology-v4` multicellular
//! biophysics (`INV-09`, `INV-10`).
//!
//! Reads the committed [`V4World`] exclusively through `&V4World` and produces
//! a compact [`V4RenderEpoch`] (`.v4epoch`, magic `FLV4EP06`) carrying per-cell
//! visual rows plus the 4 diagnostic field planes (`energy`, `barrier`, `morph0`,
//! `morph1`). Never mutates scientific state.

use std::f64::consts::TAU;

use flife_core::CoreError;
use flife_engine::v4_world::V4World;

use crate::v3_projection::{V3RenderCell, V3RenderEpoch};

/// Magic prefix of a compact binary [`V4RenderEpoch`] packet (`.v4epoch`, v6).
pub const V4_EPOCH_MAGIC: [u8; 8] = *b"FLV4EP06";

/// Immutable read-only snapshot of one committed `field-ecology-v4` tick (`INV-10`).
#[derive(Debug, Clone, PartialEq)]
pub struct V4RenderEpoch {
    /// Shared cellular + field render epoch payload consumed by `flife-manim` & `flife-studio`.
    pub base: V3RenderEpoch,
    /// Optional trailing diagnostic scalar plane (kept for backward CLI API compatibility).
    pub protease: Vec<f32>,
}

/// Pure `INV-09` organic biological RGB projection for `field-ecology-v4`:
/// - `"expressed"` (default): rich jewel/coral/cobalt/emerald/ivory palette driven by
///   the cell's *expressed* 4D epigenetic chemistry `c_eff` on `S^3`, with armor adding
///   subtle porcelain structural sheen and active predation deepening warm coral/crimson.
/// - `"genome"`: species color from heritable `base_chem` (revealing shared genotype
///   across epigenetically differentiated tissues).
/// - `"lineage"`: golden-angle categorical color keyed by founding `lineage_slot`.
/// - `"trophic"`: diagnostic physiology map — emerald autotroph, cyan-ivory armored wall,
///   blazing orange-crimson contact predator.
#[must_use]
pub fn v4_organism_rgb(
    expressed_chem: &[f32; 4],
    base_chem: &[f32; 4],
    armor: f32,
    bite: f32,
    energy_norm: f32,
    lineage_slot: u16,
    color_mode: &str,
) -> [f32; 3] {
    match color_mode {
        "lineage" => {
            let hue = ((f64::from(lineage_slot) * 0.618_033_988_749_895) % 1.0 + 1.0) % 1.0;
            hsl_to_rgb(hue, 0.82, 0.42 + 0.24 * f64::from(energy_norm))
        }
        "trophic" => {
            // Contrast-stretched trophic anatomy: emerald grazers, sapphire-porcelain armored
            // dermis, and crimson-amber active contact predators (pure INV-09 projection).
            let arm = ((armor - 0.12) / 0.55).clamp(0.0, 1.0);
            let b = ((bite - 0.12) / 0.55).clamp(0.0, 1.0);
            let auto = ((1.0 - arm) * (1.0 - b)).clamp(0.0, 1.0);
            let boost = 0.50 + 0.50 * energy_norm.clamp(0.0, 1.0);
            let r = (0.08 * auto + 0.28 * arm + 1.05 * b) * boost;
            let g = (0.88 * auto + 0.72 * arm + 0.24 * b) * boost;
            let bl = (0.42 * auto + 1.05 * arm + 0.08 * b) * boost;
            [r.clamp(0.0, 1.0), g.clamp(0.0, 1.0), bl.clamp(0.0, 1.0)]
        }
        mode => {
            let c = if mode == "genome" {
                base_chem
            } else {
                expressed_chem
            };
            let hue = (f64::from(c[1]).atan2(f64::from(c[0])).rem_euclid(TAU)) / TAU;
            // High c[2] shifts organically toward gleaming pearl-ivory structural matrix
            let ivory = ((f64::from(c[2]) - 0.40) / 0.60).clamp(0.0, 1.0);
            let sat = (0.94 - 0.68 * ivory).clamp(0.14, 0.98);
            // Wide bioluminescent darkfield dynamic range: starved edges stay deep velvet jewel,
            // energetic feeding fronts and structural ivory cores glow brightly against black void.
            let e_n = f64::from(energy_norm.clamp(0.0, 1.0));
            let lit = (0.24 + 0.34 * e_n + 0.26 * ivory + 0.06 * f64::from(c[3])).clamp(0.18, 0.88);
            let mut rgb = hsl_to_rgb(hue, sat, lit);
            // Crisp porcelain-sapphire armor sheen & warm ruby-amber predator glow (pure INV-09)
            let arm_glow = 0.20 * ((armor - 0.20) / 0.80).clamp(0.0, 1.0);
            let bite_warm = 0.26 * ((bite - 0.20) / 0.80).clamp(0.0, 1.0);
            rgb[0] = (rgb[0] + arm_glow * 0.85 + bite_warm).clamp(0.0, 1.0);
            rgb[1] = (rgb[1] + arm_glow * 0.95 - bite_warm * 0.22).clamp(0.0, 1.0);
            rgb[2] = (rgb[2] + arm_glow * 1.15 - bite_warm * 0.32).clamp(0.0, 1.0);
            rgb
        }
    }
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

impl V4RenderEpoch {
    /// Project an immutable read-only [`V4RenderEpoch`] directly from `&V4World` (`INV-09`).
    #[must_use]
    pub fn from_world(world: &V4World) -> Self {
        Self::from_world_with_color(world, world.v4_config().visual.color_mode.as_str())
    }

    /// Project an immutable read-only [`V4RenderEpoch`] from `&V4World` with an explicit
    /// presentation-only color mode (`expressed`, `genome`, `lineage`, or `trophic`; `INV-09`).
    #[must_use]
    pub fn from_world_with_color(world: &V4World, color_mode: &str) -> Self {
        let field = world.field();
        let grid = field.grid();
        let n = field.cell_count();
        let e_scale = world
            .config()
            .config()
            .sensors
            .internal_energy_scale
            .max(1e-6);
        let cell_radius = world.v4_config().visual.cell_radius_world_units as f32;

        let mut cells = Vec::with_capacity(world.organisms().len());
        for org in world.organisms() {
            let energy_norm = (org.energy / (org.energy + e_scale)).clamp(0.0, 1.0) as f32;
            let lineage_slot = (org.lineage.get() % 65_535) as u16;
            let rgb = v4_organism_rgb(
                &org.expressed_chem,
                &org.genome.base_chem,
                org.armor,
                org.bite,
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
                h0: org.recurrent[0],
                lineage_slot,
            });
        }

        let morph0 = field.morphogen(0).to_vec();
        let morph1 = field.morphogen(1).to_vec();
        let zeros = vec![0.0_f32; n];

        Self {
            base: V3RenderEpoch {
                tick: world.tick().get(),
                world_width: grid.world_width(),
                world_height: grid.world_height(),
                grid_width: grid.cells_x(),
                grid_height: grid.cells_y(),
                cell_radius,
                cells,
                energy: field.energy().to_vec(),
                barrier: field.barrier().to_vec(),
                pressure: zeros.clone(),
                vorticity: zeros.clone(),
                fluid_ux: zeros.clone(),
                fluid_uy: zeros.clone(),
                morphogen_octaves: [morph0, morph1, zeros.clone(), zeros],
            },
            protease: vec![0.0_f32; n],
        }
    }

    /// Encode this render epoch into a compact little-endian `.v4epoch` packet (`FLV4EP06`):
    /// 48-byte header + `n_cells * 34` bytes + 4 F32 field planes (`energy, barrier, morph0, morph1`).
    #[must_use]
    pub fn encode_bytes(&self) -> Vec<u8> {
        let grid_n = (self.base.grid_width as usize) * (self.base.grid_height as usize);
        let mut out = Vec::with_capacity(48 + self.base.cells.len() * 34 + grid_n * 4 * 4);
        out.extend_from_slice(&V4_EPOCH_MAGIC);
        out.extend_from_slice(&self.base.tick.to_le_bytes());
        out.extend_from_slice(&self.base.world_width.to_bits().to_le_bytes());
        out.extend_from_slice(&self.base.world_height.to_bits().to_le_bytes());
        out.extend_from_slice(&self.base.grid_width.to_le_bytes());
        out.extend_from_slice(&self.base.grid_height.to_le_bytes());
        out.extend_from_slice(&self.base.cell_radius.to_bits().to_le_bytes());
        out.extend_from_slice(&(self.base.cells.len() as u32).to_le_bytes());

        for c in &self.base.cells {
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
        for slice in [
            &self.base.energy,
            &self.base.barrier,
            &self.base.morphogen_octaves[0],
            &self.base.morphogen_octaves[1],
        ] {
            for &v in slice {
                out.extend_from_slice(&v.to_bits().to_le_bytes());
            }
        }
        out
    }

    /// Decode a `.v4epoch` (`FLV4EP06`) binary packet produced by CPU, Metal, or CUDA.
    ///
    /// # Errors
    /// [`CoreError::IncompatibleCheckpoint`] if header or byte length is invalid.
    pub fn decode_bytes(bytes: &[u8]) -> Result<Self, CoreError> {
        let bad = |msg: &str| CoreError::IncompatibleCheckpoint {
            reason: msg.to_owned(),
        };
        if bytes.len() < 48 || bytes[..8] != V4_EPOCH_MAGIC {
            return Err(bad("invalid v4 render epoch magic (expected FLV4EP06)"));
        }
        let rd_u32 = |off: usize| -> u32 {
            u32::from_le_bytes([bytes[off], bytes[off + 1], bytes[off + 2], bytes[off + 3]])
        };
        let rd_u64 = |off: usize| -> u64 {
            u64::from_le_bytes([
                bytes[off],
                bytes[off + 1],
                bytes[off + 2],
                bytes[off + 3],
                bytes[off + 4],
                bytes[off + 5],
                bytes[off + 6],
                bytes[off + 7],
            ])
        };
        let tick = rd_u64(8);
        let world_width = f64::from_bits(rd_u64(16));
        let world_height = f64::from_bits(rd_u64(24));
        let grid_width = rd_u32(32);
        let grid_height = rd_u32(36);
        let cell_radius = f32::from_bits(rd_u32(40));
        let n_cells = rd_u32(44) as usize;

        let grid_n = (grid_width as usize)
            .checked_mul(grid_height as usize)
            .ok_or_else(|| bad("v4 epoch grid overflow"))?;
        let cells_bytes = n_cells
            .checked_mul(34)
            .ok_or_else(|| bad("v4 epoch cells byte overflow"))?;
        let planes_bytes = grid_n
            .checked_mul(16)
            .ok_or_else(|| bad("v4 epoch planes byte overflow"))?;
        let expected_len = 48_usize
            .checked_add(cells_bytes)
            .and_then(|v| v.checked_add(planes_bytes))
            .ok_or_else(|| bad("v4 epoch total size overflow"))?;
        if bytes.len() != expected_len {
            return Err(bad("v4 render epoch byte length mismatch"));
        }

        let mut cells = Vec::with_capacity(n_cells);
        let mut cursor = 48_usize;
        for _ in 0..n_cells {
            let x = f32::from_bits(rd_u32(cursor));
            let y = f32::from_bits(rd_u32(cursor + 4));
            let heading = f32::from_bits(rd_u32(cursor + 8));
            let energy_norm = f32::from_bits(rd_u32(cursor + 12));
            let r = f32::from_bits(rd_u32(cursor + 16));
            let g = f32::from_bits(rd_u32(cursor + 20));
            let b = f32::from_bits(rd_u32(cursor + 24));
            let h0 = f32::from_bits(rd_u32(cursor + 28));
            let lineage_slot = u16::from_le_bytes([bytes[cursor + 32], bytes[cursor + 33]]);
            cursor += 34;
            cells.push(V3RenderCell {
                x,
                y,
                heading,
                energy_norm,
                rgb: [r, g, b],
                h0,
                lineage_slot,
            });
        }

        let mut read_plane = || -> Vec<f32> {
            let slice = &bytes[cursor..cursor + grid_n * 4];
            cursor += grid_n * 4;
            let mut out = Vec::with_capacity(grid_n);
            for &ch in slice.as_chunks::<4>().0 {
                out.push(f32::from_bits(u32::from_le_bytes(ch)));
            }
            out
        };
        let energy = read_plane();
        let barrier = read_plane();
        let morph0 = read_plane();
        let morph1 = read_plane();
        let zeros = vec![0.0_f32; grid_n];

        Ok(Self {
            base: V3RenderEpoch {
                tick,
                world_width,
                world_height,
                grid_width,
                grid_height,
                cell_radius,
                cells,
                energy,
                barrier,
                pressure: zeros.clone(),
                vorticity: zeros.clone(),
                fluid_ux: zeros.clone(),
                fluid_uy: zeros.clone(),
                morphogen_octaves: [morph0, morph1, zeros.clone(), zeros],
            },
            protease: vec![0.0_f32; grid_n],
        })
    }
}
