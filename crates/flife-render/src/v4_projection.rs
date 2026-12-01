//! Immutable compact render projection for `field-ecology-v4` (`V4-05`, `INV-09`, `INV-10`).
//!
//! Reads the committed [`V4World`] exclusively through `&V4World` and produces
//! a self-contained [`V4RenderEpoch`] snapshot carrying compact organism render
//! rows (colored by expressed epigenetic chemistry `a_eff`, baseline genetic
//! affinity `a_base`, or founding lineage), barriers, conserved energy, steric
//! pressure, vorticity, 4 morphogen octaves, and the short-range extracellular
//! protease plane (`Plane 17`). Never mutates scientific state.

use flife_core::CoreError;
use flife_engine::v4_world::V4World;

use crate::v3_projection::{V3RenderCell, V3RenderEpoch, v3_organism_rgb};

/// Magic prefix of a compact binary [`V4RenderEpoch`] wire packet (`.v4epoch`).
pub const V4_EPOCH_MAGIC: [u8; 8] = *b"FLV4EPCH";

/// Immutable read-only snapshot of one committed `field-ecology-v4` tick (`INV-10`).
#[derive(Debug, Clone, PartialEq)]
pub struct V4RenderEpoch {
    /// Shared cellular + field render epoch payload (organisms, energy, barrier,
    /// pressure, vorticity, fluid velocity, 4 morphogen octaves).
    pub base: V3RenderEpoch,
    /// Short-range extracellular protease enzyme plane `L >= 0` (`grid_width * grid_height`).
    pub protease: Vec<f32>,
}

/// Pure `INV-09` organism RGB color projection for `field-ecology-v4`:
/// - `"expressed"` (default): vivid jewel + porcelain ivory/white color derived from
///   the organism's *expressed* epigenetic chemistry `a_eff` (revealing genuine
///   clonal multi-tissue differentiation without arbitrary hue confetti!).
/// - `"genome"`: species color from heritable baseline chemistry `a_base` (revealing
///   shared clonal genotype across differentiated tissues).
/// - `"lineage"`: golden-angle categorical color keyed by founding `lineage_slot`.
#[must_use]
pub fn v4_organism_rgb(
    expressed_affinity: &[f64; 8],
    affinity_base: &[f64; 8],
    h: &[f32],
    energy_norm: f32,
    lineage_slot: u16,
    color_mode: &str,
) -> [f32; 3] {
    match color_mode {
        "genome" => v3_organism_rgb(affinity_base, h, energy_norm, lineage_slot, "species"),
        "lineage" => v3_organism_rgb(expressed_affinity, h, energy_norm, lineage_slot, "lineage"),
        _ => v3_organism_rgb(expressed_affinity, h, energy_norm, lineage_slot, "species"),
    }
}

impl V4RenderEpoch {
    /// Project an immutable read-only [`V4RenderEpoch`] directly from `&V4World` (`INV-09`).
    #[must_use]
    pub fn from_world(world: &V4World) -> Self {
        let field = world.field();
        let grid = field.grid();
        let e_scale = world.config().config().sensors.internal_energy_scale.max(1e-6);
        let cell_radius = world.v4_config().visual.cell_radius_world_units as f32;
        let color_mode = world.v4_config().visual.color_mode.as_str();

        let mut cells = Vec::with_capacity(world.organisms().len());
        for org in world.organisms() {
            let energy_norm = (org.energy / (org.energy + e_scale)).clamp(0.0, 1.0) as f32;
            let lineage_slot = (org.lineage.get() % 65_535) as u16;
            let rgb = v4_organism_rgb(
                &org.expressed_affinity,
                &org.genome.affinity_base,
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

        let morphogen_octaves = [
            field.morphogen(0).to_vec(),
            field.morphogen(2).to_vec(),
            field.morphogen(4).to_vec(),
            field.morphogen(6).to_vec(),
        ];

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
                pressure: field.pressure().to_vec(),
                vorticity: field.vorticity().to_vec(),
                fluid_ux: field.fluid_ux().to_vec(),
                fluid_uy: field.fluid_uy().to_vec(),
                morphogen_octaves,
            },
            protease: field.protease().to_vec(),
        }
    }

    /// Encode this render epoch into a compact little-endian `.v4epoch` packet
    /// (magic `FLV4EPCH` + exact `V3RenderEpoch` body + trailing `protease` plane).
    #[must_use]
    pub fn encode_bytes(&self) -> Vec<u8> {
        let mut inner = self.base.encode_bytes();
        // Replace 8-byte header magic with FLV4EPCH and append protease plane
        inner[..8].copy_from_slice(&V4_EPOCH_MAGIC);
        inner.reserve(self.protease.len() * 4);
        for &v in &self.protease {
            inner.extend_from_slice(&v.to_bits().to_le_bytes());
        }
        inner
    }

    /// Decode a `.v4epoch` binary packet produced by [`Self::encode_bytes`] or the
    /// Metal/CUDA V4 engines.
    ///
    /// # Errors
    /// [`CoreError::IncompatibleCheckpoint`] if header or byte length is invalid.
    pub fn decode_bytes(bytes: &[u8]) -> Result<Self, CoreError> {
        let bad = |msg: &str| CoreError::IncompatibleCheckpoint {
            reason: msg.to_owned(),
        };
        if bytes.len() < 48 || bytes[..8] != V4_EPOCH_MAGIC {
            return Err(bad("invalid v4 render epoch magic or truncated header"));
        }
        let gw = u32::from_le_bytes([bytes[32], bytes[33], bytes[34], bytes[35]]) as usize;
        let gh = u32::from_le_bytes([bytes[36], bytes[37], bytes[38], bytes[39]]) as usize;
        let grid_n = gw.checked_mul(gh).ok_or_else(|| bad("v4 epoch grid overflow"))?;
        let prot_bytes = grid_n
            .checked_mul(4)
            .ok_or_else(|| bad("v4 epoch protease size overflow"))?;
        if bytes.len() < 48 + prot_bytes {
            return Err(bad("truncated v4 render epoch protease plane"));
        }
        let split = bytes.len() - prot_bytes;
        let mut base_bytes = bytes[..split].to_vec();
        base_bytes[..8].copy_from_slice(&crate::v3_projection::V3_EPOCH_MAGIC);
        let base = V3RenderEpoch::decode_bytes(&base_bytes)?;

        let mut protease = Vec::with_capacity(grid_n);
        for &chunk in bytes[split..].as_chunks::<4>().0 {
            protease.push(f32::from_bits(u32::from_le_bytes(chunk)));
        }
        Ok(Self { base, protease })
    }
}
