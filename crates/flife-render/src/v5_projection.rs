//! Pure read-only (`INV-09`, `INV-10`) render projection for `field-ecology-v5`.
//!
//! Reads a committed [`V5World`] (or raw Metal snapshot buffers) exclusively by
//! shared reference and projects it into a compact, immutable [`V5RenderEpoch`]
//! (`.v5epoch`, magic `FLV5EP07`) containing positions, headings, expressed/base
//! chemistry RGB, Pareto roles, symmetric bond neighbor slots, and diagnostic
//! field planes. Never mutates scientific state.

use std::f64::consts::TAU;

use flife_core::CoreError;
use flife_engine::v5_world::{NO_BOND_SLOT, V5_BONDS_LEN, V5World};

/// Magic prefix of a compact binary [`V5RenderEpoch`] packet (`.v5epoch`, v7).
pub const V5_EPOCH_MAGIC: [u8; 8] = *b"FLV5EP07";

/// One organism's immutable visual row inside a [`V5RenderEpoch`] (`INV-09`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct V5RenderCell {
    /// World coordinates `(x, y)`.
    pub position: [f32; 2],
    /// Velocity `(vx, vy)` (`world_units / s`).
    pub velocity: [f32; 2],
    /// Heading angle in `[0, 2pi)` (drives polarized-sphere anterior orientation).
    pub heading: f32,
    /// Normalized metabolic energy `E / (E + E_scale)` in `[0, 1]`.
    pub energy_norm: f32,
    /// Expressed 3-way Pareto organ role `[grazer, hunter, armor]`.
    pub role: [f32; 3],
    /// Projected linear sRGB display color `[r, g, b]` in `[0, 1]`.
    pub rgb: [f32; 3],
    /// Live symmetric bond partner indices into `V5RenderEpoch::cells` (`NO_BOND_SLOT` if empty).
    pub bond_slots: [u32; V5_BONDS_LEN],
}

/// Immutable read-only render snapshot of one committed `field-ecology-v5` tick (`INV-10`).
#[derive(Debug, Clone, PartialEq)]
pub struct V5RenderEpoch {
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
    /// Physical cell radius in world units.
    pub cell_radius: f32,
    /// Whether Y is clamped (benthic floor/ceiling) rather than toroidal.
    pub clamp_y: bool,
    /// Plane 0: conserved ecological energy `e`.
    pub energy_plane: Vec<f32>,
    /// Planes 1..=4: 4D chemical scent moment planes `M_0..M_3`.
    pub chem_planes: [Vec<f32>; 4],
    /// Plane 5: static architectural barrier mask (`>= 0.5` solid wall).
    pub barrier_plane: Vec<f32>,
    /// All live organisms in dense index order (`bond_slots` index into this slice).
    pub cells: Vec<V5RenderCell>,
}

/// Pure `INV-09` darkfield jewel/biological RGB projection for `field-ecology-v5`:
/// - `"expressed"` (default): vivid organic darkfield jewel colors from expressed 4D
///   epigenetic chemistry `c_eff` on `S^3`, modulated smoothly by metabolic ATP brightness
///   and subtle physiological organ cues (porcelain-silver sheen on armored shells,
///   crimson-amber warmth on active hunter heads, luminous emerald-aqua on grazers).
/// - `"genome"`: identical chromatic manifold driven by heritable `c_base` (paired with
///   `"expressed"` on the same checkpoint to prove clonal organ differentiation).
/// - `"role"`: diagnostic Pareto 3-way organ view — emerald-cyan grazer, vermilion-amber
///   hunter, luminous porcelain-ivory armor.
/// - `"energy"`: metabolic ATP thermal ramp (indigo -> aqua -> gold -> incandescent white).
#[must_use]
pub fn v5_organism_rgb(
    expressed_chem: &[f32; 4],
    base_chem: &[f32; 4],
    role: &[f32; 3],
    energy_norm: f32,
    color_mode: &str,
) -> [f32; 3] {
    let e_n = energy_norm.clamp(0.0, 1.0);
    match color_mode {
        "role" => {
            // Pure INV-09 contrast-stretched Pareto organ visualization:
            // vivid emerald grazers, vermilion-crimson hunters, porcelain-ice armor.
            let gp = role[0].clamp(0.0, 1.0).powf(2.0);
            let hp = role[1].clamp(0.0, 1.0).powf(2.0);
            let ap = role[2].clamp(0.0, 1.0).powf(2.0);
            let inv = 1.0 / (gp + hp + ap).max(1e-6);
            let g = gp * inv;
            let h = hp * inv;
            let a = ap * inv;
            let boost = 0.52 + 0.48 * e_n;
            let r = (0.06 * g + 1.05 * h + 0.86 * a) * boost;
            let gr = (0.96 * g + 0.22 * h + 0.94 * a) * boost;
            let b = (0.50 * g + 0.08 * h + 1.08 * a) * boost;
            [r.clamp(0.0, 1.0), gr.clamp(0.0, 1.0), b.clamp(0.0, 1.0)]
        }
        "energy" => {
            let t = e_n;
            let (r, g, b) = if t < 0.33 {
                let u = t / 0.33;
                (0.14 + 0.04 * u, 0.08 + 0.42 * u, 0.46 + 0.48 * u)
            } else if t < 0.68 {
                let u = (t - 0.33) / 0.35;
                (0.18 + 0.80 * u, 0.50 + 0.36 * u, 0.94 - 0.62 * u)
            } else {
                let u = (t - 0.68) / 0.32;
                (0.98 + 0.02 * u, 0.86 + 0.14 * u, 0.32 + 0.68 * u)
            };
            [r.clamp(0.0, 1.0), g.clamp(0.0, 1.0), b.clamp(0.0, 1.0)]
        }
        mode => {
            let c = if mode == "genome" {
                base_chem
            } else {
                expressed_chem
            };
            // Smooth S^3 biological chromatic projection:
            // (c0, c1) -> rich jewel hue; c2 -> ivory/pearl lightness; c3 -> warm/cool chroma accent
            let hue = (f64::from(c[1]).atan2(f64::from(c[0])).rem_euclid(TAU)) / TAU;
            let ivory = ((f64::from(c[2]) - 0.42) / 0.58).clamp(0.0, 1.0);
            let sat = (0.95 - 0.62 * ivory).clamp(0.18, 0.98);
            let lit = (0.28 + 0.36 * f64::from(e_n) + 0.22 * ivory + 0.05 * f64::from(c[3]))
                .clamp(0.20, 0.90);
            let mut rgb = hsl_to_rgb(hue, sat, lit);

            // Subtle physiological role signatures (porcelain armor rim, fiery hunter tip)
            let hunt_excess = ((role[1] - 0.34) / 0.50).clamp(0.0, 1.0);
            let armor_excess = ((role[2] - 0.34) / 0.50).clamp(0.0, 1.0);
            rgb[0] = (rgb[0] + 0.28 * hunt_excess + 0.22 * armor_excess).clamp(0.0, 1.0);
            rgb[1] = (rgb[1] - 0.10 * hunt_excess + 0.24 * armor_excess).clamp(0.0, 1.0);
            rgb[2] = (rgb[2] - 0.18 * hunt_excess + 0.28 * armor_excess).clamp(0.0, 1.0);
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

impl V5RenderEpoch {
    /// Project an immutable [`V5RenderEpoch`] from `&V5World` (`INV-09`).
    #[must_use]
    pub fn from_world(world: &V5World, color_mode: &str) -> Self {
        let field = world.field();
        let grid = field.grid();
        let e_scale = world
            .validated()
            .config()
            .sensors
            .internal_energy_scale
            .max(1e-6);
        let cell_radius = world.v5_config().mechanics.cell_radius as f32;
        let clamp_y = world.v5_config().environment.enabled
            && world.v5_config().environment.layout == "benthic";

        let mut cells = Vec::with_capacity(world.organisms().len());
        for org in world.organisms() {
            let energy_norm = (org.energy / (org.energy + e_scale)).clamp(0.0, 1.0) as f32;
            let rgb = v5_organism_rgb(
                &org.expressed_chem,
                &org.genome.base_chem,
                &org.role,
                energy_norm,
                color_mode,
            );
            let mut bond_slots = [NO_BOND_SLOT; V5_BONDS_LEN];
            for (k, b) in org.bonds.iter().enumerate() {
                if b.is_active() {
                    bond_slots[k] = b.partner_slot;
                }
            }
            cells.push(V5RenderCell {
                position: [org.position[0] as f32, org.position[1] as f32],
                velocity: [org.velocity[0] as f32, org.velocity[1] as f32],
                heading: org.heading as f32,
                energy_norm,
                role: org.role,
                rgb,
                bond_slots,
            });
        }

        Self {
            tick: world.tick().get(),
            world_width: grid.world_width() as f32,
            world_height: grid.world_height() as f32,
            grid_width: grid.cells_x(),
            grid_height: grid.cells_y(),
            cell_radius,
            clamp_y,
            energy_plane: field.plane(0).to_vec(),
            chem_planes: [
                field.plane(1).to_vec(),
                field.plane(2).to_vec(),
                field.plane(3).to_vec(),
                field.plane(4).to_vec(),
            ],
            barrier_plane: field.plane(5).to_vec(),
            cells,
        }
    }

    /// Project an immutable [`V5RenderEpoch`] directly from a 6-plane field buffer and raw
    /// cell snapshots (e.g., from Metal GPU readback without touching neural weights).
    ///
    /// # Errors
    /// Returns [`CoreError::LayoutMismatch`] if `field_planes.len() != 6 * grid_width * grid_height`.
    #[allow(clippy::too_many_arguments)]
    pub fn from_raw_planes(
        tick: u64,
        world_width: f32,
        world_height: f32,
        grid_width: u32,
        grid_height: u32,
        cell_radius: f32,
        clamp_y: bool,
        field_planes: &[f32],
        cells: Vec<V5RenderCell>,
    ) -> Result<Self, CoreError> {
        let n_cells = (grid_width as usize) * (grid_height as usize);
        if field_planes.len() != 6 * n_cells {
            return Err(CoreError::LayoutMismatch {
                buffer: "v5 render epoch field",
                detail: format!(
                    "expected {} floats (6 * {}), got {}",
                    6 * n_cells,
                    n_cells,
                    field_planes.len()
                ),
            });
        }
        Ok(Self {
            tick,
            world_width,
            world_height,
            grid_width,
            grid_height,
            cell_radius,
            clamp_y,
            energy_plane: field_planes[0..n_cells].to_vec(),
            chem_planes: [
                field_planes[n_cells..2 * n_cells].to_vec(),
                field_planes[2 * n_cells..3 * n_cells].to_vec(),
                field_planes[3 * n_cells..4 * n_cells].to_vec(),
                field_planes[4 * n_cells..5 * n_cells].to_vec(),
            ],
            barrier_plane: field_planes[5 * n_cells..6 * n_cells].to_vec(),
            cells,
        })
    }

    /// Serialize to compact binary `.v5epoch` (`FLV5EP07`) bytes.
    #[must_use]
    pub fn to_bytes(&self) -> Vec<u8> {
        let n_grid = (self.grid_width as usize) * (self.grid_height as usize);
        let est = 48 + n_grid * 6 * 4 + self.cells.len() * 64;
        let mut out = Vec::with_capacity(est);
        out.extend_from_slice(&V5_EPOCH_MAGIC);
        out.extend_from_slice(&self.tick.to_le_bytes());
        out.extend_from_slice(&self.world_width.to_le_bytes());
        out.extend_from_slice(&self.world_height.to_le_bytes());
        out.extend_from_slice(&self.grid_width.to_le_bytes());
        out.extend_from_slice(&self.grid_height.to_le_bytes());
        out.extend_from_slice(&self.cell_radius.to_le_bytes());
        out.push(u8::from(self.clamp_y));
        out.extend_from_slice(&[0_u8; 3]);
        out.extend_from_slice(&(self.cells.len() as u32).to_le_bytes());

        for &v in &self.energy_plane {
            out.extend_from_slice(&v.to_le_bytes());
        }
        for plane in &self.chem_planes {
            for &v in plane {
                out.extend_from_slice(&v.to_le_bytes());
            }
        }
        for &v in &self.barrier_plane {
            out.extend_from_slice(&v.to_le_bytes());
        }
        for c in &self.cells {
            for v in [
                c.position[0],
                c.position[1],
                c.velocity[0],
                c.velocity[1],
                c.heading,
                c.energy_norm,
                c.role[0],
                c.role[1],
                c.role[2],
                c.rgb[0],
                c.rgb[1],
                c.rgb[2],
            ] {
                out.extend_from_slice(&v.to_le_bytes());
            }
            for &b in &c.bond_slots {
                out.extend_from_slice(&b.to_le_bytes());
            }
        }
        out
    }

    /// Deserialize from compact `.v5epoch` (`FLV5EP07`) bytes.
    ///
    /// # Errors
    /// Returns [`CoreError::LayoutMismatch`] if magic or length is invalid.
    pub fn from_bytes(bytes: &[u8]) -> Result<Self, CoreError> {
        let mut pos = 0_usize;
        let read = |pos: &mut usize, n: usize| -> Result<&[u8], CoreError> {
            let end = pos.checked_add(n).ok_or(CoreError::Overflow {
                quantity: "v5 epoch decode",
            })?;
            bytes
                .get(*pos..end)
                .inspect(|_| {
                    *pos = end;
                })
                .ok_or_else(|| CoreError::LayoutMismatch {
                    buffer: "v5 epoch",
                    detail: "unexpected EOF".to_string(),
                })
        };
        let r_u32 = |p: &mut usize| -> Result<u32, CoreError> {
            let s = read(p, 4)?;
            Ok(u32::from_le_bytes([s[0], s[1], s[2], s[3]]))
        };
        let r_u64 = |p: &mut usize| -> Result<u64, CoreError> {
            let s = read(p, 8)?;
            Ok(u64::from_le_bytes([
                s[0], s[1], s[2], s[3], s[4], s[5], s[6], s[7],
            ]))
        };
        let r_f32 = |p: &mut usize| -> Result<f32, CoreError> { Ok(f32::from_bits(r_u32(p)?)) };

        let magic = read(&mut pos, 8)?;
        if magic != V5_EPOCH_MAGIC {
            return Err(CoreError::LayoutMismatch {
                buffer: "v5 epoch",
                detail: "invalid FLV5EP07 magic".to_string(),
            });
        }
        let tick = r_u64(&mut pos)?;
        let world_width = r_f32(&mut pos)?;
        let world_height = r_f32(&mut pos)?;
        let grid_width = r_u32(&mut pos)?;
        let grid_height = r_u32(&mut pos)?;
        let cell_radius = r_f32(&mut pos)?;
        let flags = read(&mut pos, 4)?;
        let clamp_y = flags[0] != 0;
        let n_cells = r_u32(&mut pos)? as usize;

        let n_grid = (grid_width as usize)
            .checked_mul(grid_height as usize)
            .ok_or(CoreError::Overflow {
                quantity: "v5 epoch grid",
            })?;

        let read_plane = |p: &mut usize| -> Result<Vec<f32>, CoreError> {
            let mut out = Vec::with_capacity(n_grid);
            for _ in 0..n_grid {
                out.push(r_f32(p)?);
            }
            Ok(out)
        };

        let energy_plane = read_plane(&mut pos)?;
        let c0 = read_plane(&mut pos)?;
        let c1 = read_plane(&mut pos)?;
        let c2 = read_plane(&mut pos)?;
        let c3 = read_plane(&mut pos)?;
        let barrier_plane = read_plane(&mut pos)?;

        let mut cells = Vec::with_capacity(n_cells);
        for _ in 0..n_cells {
            let position = [r_f32(&mut pos)?, r_f32(&mut pos)?];
            let velocity = [r_f32(&mut pos)?, r_f32(&mut pos)?];
            let heading = r_f32(&mut pos)?;
            let energy_norm = r_f32(&mut pos)?;
            let role = [r_f32(&mut pos)?, r_f32(&mut pos)?, r_f32(&mut pos)?];
            let rgb = [r_f32(&mut pos)?, r_f32(&mut pos)?, r_f32(&mut pos)?];
            let bond_slots = [
                r_u32(&mut pos)?,
                r_u32(&mut pos)?,
                r_u32(&mut pos)?,
                r_u32(&mut pos)?,
            ];
            cells.push(V5RenderCell {
                position,
                velocity,
                heading,
                energy_norm,
                role,
                rgb,
                bond_slots,
            });
        }

        Ok(Self {
            tick,
            world_width,
            world_height,
            grid_width,
            grid_height,
            cell_radius,
            clamp_y,
            energy_plane,
            chem_planes: [c0, c1, c2, c3],
            barrier_plane,
            cells,
        })
    }
}
