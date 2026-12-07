//! Brushes (FL-022, plan §14.3, §12.3): a click of an armed brush becomes a
//! canonical world-space command payload. The session applies it at a tick
//! boundary and reports the tick it applied at and the energy it moved.
//!
//! | Brush | Key | A click makes |
//! |---|---|---|
//! | energy | E | `InjectEnergy` of [`BRUSH_ENERGY`] declared energy into the field cell under the click |
//! | removal | X | `RemoveOrganisms` in a disk [`BRUSH_RADIUS_POINTS`] in radius on screen about the click, `recycle`d as deaths are; a drag draws the disk instead ([`drawn`]) |
//! | material | M | `InjectMaterial` of [`BRUSH_ENERGY`] into the cell under the click, its composition the selected organism's affinity direction ([`material_for`]) |
//! | trail | Shift+M | `InjectTrailRegion` of [`BRUSH_ENERGY`] over a [`BRUSH_RADIUS_POINTS`] disk, using the selected affinity's eight trail components ([`trail_for`]) |
//! | nutrient depletion | Shift+E | `RemoveFieldRegion` removes a chosen fraction of nutrient field energy and moments in a disk |
//! | trail depletion | Shift+R | `RemoveFieldRegion` removes a chosen fraction of trail field energy and moments in a disk |
//! | introduction | I | `IntroduceOrganisms`: [`BRUSH_INTRODUCTION`] founder-drawn organisms in the cell under the click, each with a founder's endowment |
//! | cloning | K | `IntroduceClones`: exact copies of the selected organism's genome in the cell under the click, with fresh founder state and external endowments |
//! | source | S | `EditSource` applies the selected source's draft power and composition; a drag translates its path with `ShiftSource` |
//!
//! Those are the defaults. [`BrushSettings`] holds each brush's amount or
//! count as a power of two of its default and the removal's disposition
//! (`recycle`, `dissipate` or `remove`), which the Studio's `-`, `=` and
//! `/` keys change; a stroke carries what they were at its click or release.
//! Energy, material and trail drags draw the same disk as removal ([`drawn_brush`]);
//! their amount is the total energy spread over that disk, not per cell.
//! Depletion brushes use the same disks and remove 25%, 50%, 75% or 100%
//! of the chosen carrier at the command boundary; `[` and `]` select the
//! fraction. They do not remove organisms or turn off sources.
//!
//! The payload is world-space: a cell index on the field grid, or a world
//! centre and a radius in world units, with the material's composition and
//! the introduction's endowment fixed when the click is made. It does not
//! depend on the window once made, so it is what the session records and
//! replays.
//!
//! While a brush is armed, its [`preview`] is the stroke a click at the
//! pointer would make there now, by the same mapping, with the world
//! rectangle of its cell: what the overlay says a click will do (plan
//! §14.3). While a brush's disk is being drawn, it is [`drawing_brush`]'s:
//! the disk a release would apply. [`preview_region`] is the region it
//! outlines on the world: the cell or the disc, coloured by
//! whether the stroke adds energy or removes it.

use flife_core::ids::OrganismId;
use flife_engine::{Disposition, FieldCarrier, Intervention, MATERIAL_CHANNELS, TRAIL_CHANNELS};
use flife_field::sources::unit_direction;
use flife_manim::{Region, RegionEffect, RegionShape, Viewport};

/// The declared energy one click of the energy or material brush adds to
/// its cell: 32 founders' endowments (`population.initial_energy = 2`),
/// recorded as `command-injection`.
pub const BRUSH_ENERGY: f64 = 64.0;

/// The removal brush's radius on screen, in logical points, whatever the
/// zoom.
pub const BRUSH_RADIUS_POINTS: f64 = 12.0;

/// The organisms one click of the introduction brush introduces.
pub const BRUSH_INTRODUCTION: u32 = 8;

/// A brush the presentation owner can arm.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Brush {
    /// Adds declared energy to the field cell under a click.
    Energy,
    /// Removes the organisms in a disk about a click.
    Removal,
    /// Adds declared energy of the selected organism's affinity direction
    /// to the field cell under a click.
    Material,
    /// Adds declared trail energy over a periodic disk, with composition
    /// templated from the selected affinity's last eight components.
    Trail,
    /// Removes nutrient field energy and moments within a periodic disk.
    DepleteNutrient,
    /// Removes trail field energy and moments within a periodic disk.
    DepleteTrail,
    /// Introduces founder-drawn organisms in the field cell under a click.
    Introduction,
    /// Introduces exact copies of the selected organism's genome in the
    /// field cell under a click, with fresh state and external energy.
    Cloning,
    /// Edits one source's power/composition or translates its moving path.
    /// The host keeps a bounded snapshot and a draft for the selected source.
    Source,
}

impl Brush {
    /// Its name in the Studio's records.
    #[must_use]
    pub const fn name(self) -> &'static str {
        match self {
            Self::Energy => "energy",
            Self::Removal => "removal",
            Self::Material => "material",
            Self::Trail => "trail",
            Self::DepleteNutrient => "deplete-nutrient",
            Self::DepleteTrail => "deplete-trail",
            Self::Introduction => "introduction",
            Self::Cloning => "cloning",
            Self::Source => "source",
        }
    }
}

/// One click or drawn disk of a brush, in world space: what the session is asked to
/// apply. Two variants carry a material's 32 components, so no variant is much
/// larger than the next and the stroke stays `Copy` and unboxed, as `Intervention` does.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Stroke {
    /// Declared energy into one field cell.
    Energy {
        /// The cell's `[x, y]` index on the field grid.
        cell: [u32; 2],
        /// The energy added.
        amount: f64,
    },
    /// Declared total energy spread over a disk on the torus.
    EnergyRegion {
        /// A world position in `[0, L_x) × [0, L_y)`.
        center: [f64; 2],
        /// In world units.
        radius: f64,
        /// The total energy added across the disk's cells.
        amount: f64,
    },
    /// The organisms within `radius` world units of `center` on the torus.
    Removal {
        /// A world position in `[0, L_x) × [0, L_y)`.
        center: [f64; 2],
        /// In world units.
        radius: f64,
        /// Where their energy goes: recycled as a death's, dissipated, or
        /// taken out of the modeled world.
        disposition: Disposition,
    },
    /// Declared energy with a chemical composition into one field cell.
    Material {
        /// The cell's `[x, y]` index on the field grid.
        cell: [u32; 2],
        /// The energy added.
        amount: f64,
        /// The composition per unit energy, `‖direction‖₂ ≤ 1`.
        direction: [f64; MATERIAL_CHANNELS],
    },
    /// Declared total energy with a chemical composition spread over a disk.
    MaterialRegion {
        /// A world position in `[0, L_x) × [0, L_y)`.
        center: [f64; 2],
        /// In world units.
        radius: f64,
        /// The total energy added across the disk's cells.
        amount: f64,
        /// The composition per unit energy, `‖direction‖₂ ≤ 1`.
        direction: [f64; MATERIAL_CHANNELS],
    },
    /// Declared total Carrier-1 energy and trail composition over a disk.
    TrailRegion {
        /// A world position in `[0, L_x) × [0, L_y)`.
        center: [f64; 2],
        /// In world units.
        radius: f64,
        /// The total external energy added across the disk's trail cells.
        amount: f64,
        /// The eight Carrier-1 components per unit energy, `‖direction‖₂ ≤ 1`.
        direction: [f64; TRAIL_CHANNELS],
    },
    /// Removes a fraction of one carrier's field energy and moments in a disk.
    DepleteField {
        /// A world position in `[0, L_x) × [0, L_y)`.
        center: [f64; 2],
        /// In world units.
        radius: f64,
        /// The fraction removed from each affected cell, in `[0, 1]`.
        fraction: f64,
        /// The field reservoir being depleted; organisms are not removed.
        carrier: FieldCarrier,
    },
    /// Founder-drawn organisms into one field cell.
    Introduction {
        /// The cell's `[x, y]` index on the field grid.
        cell: [u32; 2],
        /// How many.
        count: u32,
        /// Each one's endowment.
        energy: f64,
    },
    /// Exact copies of a chosen organism's genome into one field cell.
    Cloning {
        /// The stable identity selected when the click was made. The
        /// session resolves it at the command's boundary, never by slot.
        donor: OrganismId,
        /// The cell's `[x, y]` index on the field grid.
        cell: [u32; 2],
        /// How many.
        count: u32,
        /// Each clone's declared external endowment.
        energy: f64,
    },
    /// Override one source's power and chemical direction from the exact
    /// draft shown when the operator applied it. This changes subsequent
    /// injection, without an instantaneous energy transfer.
    SourceEdit {
        /// The zero-based source identity.
        source: u32,
        /// Total energy per simulation second.
        power: f64,
        /// Composition per unit injected energy, `‖direction‖₂ ≤ 1`.
        direction: [f64; MATERIAL_CHANNELS],
    },
    /// Translate a source's entire path by a world-space displacement.
    /// This is independent of how far the source moved since inspection.
    SourceShift {
        /// The zero-based source identity.
        source: u32,
        /// World-length displacement, wrapped by the engine.
        displacement: [f64; 2],
    },
}

impl Stroke {
    /// The field cell it applies to; `None` for a stroke covering a disk.
    #[must_use]
    pub const fn cell(self) -> Option<[u32; 2]> {
        match self {
            Self::Energy { cell, .. }
            | Self::Material { cell, .. }
            | Self::Introduction { cell, .. }
            | Self::Cloning { cell, .. } => Some(cell),
            Self::EnergyRegion { .. }
            | Self::MaterialRegion { .. }
            | Self::TrailRegion { .. }
            | Self::DepleteField { .. }
            | Self::Removal { .. }
            | Self::SourceEdit { .. }
            | Self::SourceShift { .. } => None,
        }
    }

    /// The brush that made it.
    #[must_use]
    pub const fn brush(self) -> Brush {
        match self {
            Self::Energy { .. } | Self::EnergyRegion { .. } => Brush::Energy,
            Self::Removal { .. } => Brush::Removal,
            Self::Material { .. } | Self::MaterialRegion { .. } => Brush::Material,
            Self::TrailRegion { .. } => Brush::Trail,
            Self::DepleteField { carrier, .. } => match carrier {
                FieldCarrier::Nutrient => Brush::DepleteNutrient,
                FieldCarrier::Trail => Brush::DepleteTrail,
            },
            Self::Introduction { .. } => Brush::Introduction,
            Self::Cloning { .. } => Brush::Cloning,
            Self::SourceEdit { .. } | Self::SourceShift { .. } => Brush::Source,
        }
    }

    /// This stroke with a removal's energy going to `disposition`; any other
    /// stroke unchanged.
    #[must_use]
    pub const fn disposed(self, disposition: Disposition) -> Self {
        match self {
            Self::Removal { center, radius, .. } => Self::Removal {
                center,
                radius,
                disposition,
            },
            other => other,
        }
    }

    /// The canonical payload: [`Intervention::InjectEnergy`] or
    /// [`Intervention::InjectEnergyRegion`],
    /// [`Intervention::RemoveOrganisms`] with its disposition,
    /// [`Intervention::InjectMaterial`], [`Intervention::InjectMaterialRegion`],
    /// [`Intervention::InjectTrailRegion`], [`Intervention::RemoveFieldRegion`], or
    /// [`Intervention::IntroduceOrganisms`] or [`Intervention::IntroduceClones`].
    #[must_use]
    pub const fn intervention(self) -> Intervention {
        match self {
            Self::Energy { cell, amount } => Intervention::InjectEnergy { cell, amount },
            Self::EnergyRegion {
                center,
                radius,
                amount,
            } => Intervention::InjectEnergyRegion {
                center,
                radius,
                amount,
            },
            Self::Removal {
                center,
                radius,
                disposition,
            } => Intervention::RemoveOrganisms {
                center,
                radius,
                disposition,
            },
            Self::Material {
                cell,
                amount,
                direction,
            } => Intervention::InjectMaterial {
                cell,
                amount,
                direction,
            },
            Self::MaterialRegion {
                center,
                radius,
                amount,
                direction,
            } => Intervention::InjectMaterialRegion {
                center,
                radius,
                amount,
                direction,
            },
            Self::TrailRegion {
                center,
                radius,
                amount,
                direction,
            } => Intervention::InjectTrailRegion {
                center,
                radius,
                amount,
                direction,
            },
            Self::DepleteField {
                center,
                radius,
                fraction,
                carrier,
            } => Intervention::RemoveFieldRegion {
                center,
                radius,
                fraction,
                carrier,
            },
            Self::Introduction {
                cell,
                count,
                energy,
            } => Intervention::IntroduceOrganisms {
                cell,
                count,
                energy,
            },
            Self::Cloning {
                donor,
                cell,
                count,
                energy,
            } => Intervention::IntroduceClones {
                donor,
                cell,
                count,
                energy,
            },
            Self::SourceEdit {
                source,
                power,
                direction,
            } => Intervention::EditSource {
                source,
                power,
                direction,
            },
            Self::SourceShift {
                source,
                displacement,
            } => Intervention::ShiftSource {
                source,
                displacement,
            },
        }
    }
}

/// What the brushes draw on besides the click, and how much they put in or
/// take out.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Supplies {
    /// The material brush's composition per unit energy: the selected
    /// organism's [`material_for`], or `None` while no organism is
    /// selected or its affinity is not yet known. The trail brush uses
    /// [`trail_for`] to normalize only this template's last eight components.
    pub material: Option<[f64; MATERIAL_CHANNELS]>,
    /// The selected organism's stable identity. Cloning needs no genome
    /// readback; the session resolves the donor at the command's boundary.
    pub donor: Option<OrganismId>,
    /// Each introduced organism's endowment: `population.initial_energy`.
    pub founder_energy: f64,
    /// The brushes' amounts and the removal's disposition.
    pub settings: BrushSettings,
}

/// The steps of a power of two an energy, material or trail brush's amount takes
/// about [`BRUSH_ENERGY`]: from 1 to 4,096 units.
pub const ENERGY_STEPS: [i8; 2] = [-6, 6];

/// The steps of a power of two the introduction and cloning counts take about
/// [`BRUSH_INTRODUCTION`]: from 1 to 64 organisms.
pub const INTRODUCTION_STEPS: [i8; 2] = [-3, 3];

/// How much each brush puts in or takes out (plan §14.3's intervention
/// tools; FL-022's amount, count and disposition): the energy, material and trail
/// brushes' amounts and each introduction brush's own count, each a power of two
/// of its default, and where the removal brush sends the energy of the
/// organisms it removes. The default is [`BRUSH_ENERGY`],
/// [`BRUSH_INTRODUCTION`] and [`Disposition::Recycle`], a death's.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct BrushSettings {
    energy: i8,
    material: i8,
    trail: i8,
    nutrient_depletion: u8,
    trail_depletion: u8,
    introduction: i8,
    cloning: i8,
    disposition: Disposition,
}

impl Default for BrushSettings {
    fn default() -> Self {
        Self::DEFAULT
    }
}

impl BrushSettings {
    /// The defaults: [`BRUSH_ENERGY`], [`BRUSH_INTRODUCTION`] and
    /// [`Disposition::Recycle`].
    pub const DEFAULT: Self = Self {
        energy: 0,
        material: 0,
        trail: 0,
        nutrient_depletion: 4,
        trail_depletion: 4,
        introduction: 0,
        cloning: 0,
        disposition: Disposition::Recycle,
    };

    /// The energy a click of `brush` adds: [`BRUSH_ENERGY`] times two to
    /// its step for the energy, material and trail brushes; `None` for the others.
    #[must_use]
    pub fn amount(self, brush: Brush) -> Option<f64> {
        let step = match brush {
            Brush::Energy => self.energy,
            Brush::Material => self.material,
            Brush::Trail => self.trail,
            Brush::Removal
            | Brush::DepleteNutrient
            | Brush::DepleteTrail
            | Brush::Introduction
            | Brush::Cloning
            | Brush::Source => return None,
        };
        Some(BRUSH_ENERGY * 2.0_f64.powi(i32::from(step)))
    }

    /// The fraction of field energy removed by a depletion brush: one to four
    /// quarters, independently for each carrier. `None` for other brushes.
    #[must_use]
    pub fn fraction(self, brush: Brush) -> Option<f64> {
        let quarters = match brush {
            Brush::DepleteNutrient => self.nutrient_depletion,
            Brush::DepleteTrail => self.trail_depletion,
            _ => return None,
        };
        Some(f64::from(quarters) * 0.25)
    }

    /// Move one quarter through a depletion brush's `[25%, 100%]` range.
    /// Other brush settings are unchanged, including at the end of the range.
    #[must_use]
    pub fn adjusted_depletion(self, brush: Brush, up: bool) -> Self {
        let adjust = |value: u8| {
            if up {
                value.saturating_add(1).min(4)
            } else {
                value.saturating_sub(1).max(1)
            }
        };
        match brush {
            Brush::DepleteNutrient => Self {
                nutrient_depletion: adjust(self.nutrient_depletion),
                ..self
            },
            Brush::DepleteTrail => Self {
                trail_depletion: adjust(self.trail_depletion),
                ..self
            },
            _ => self,
        }
    }

    /// The organisms a click of the introduction brush introduces:
    /// [`BRUSH_INTRODUCTION`] times two to its step.
    #[must_use]
    pub const fn count(self) -> u32 {
        if self.introduction >= 0 {
            BRUSH_INTRODUCTION << self.introduction.unsigned_abs()
        } else {
            BRUSH_INTRODUCTION >> self.introduction.unsigned_abs()
        }
    }

    /// The clones a click introduces, independently of the founder-drawn
    /// introduction's count, within the same 1–64 range.
    #[must_use]
    pub const fn clone_count(self) -> u32 {
        if self.cloning >= 0 {
            BRUSH_INTRODUCTION << self.cloning.unsigned_abs()
        } else {
            BRUSH_INTRODUCTION >> self.cloning.unsigned_abs()
        }
    }

    /// Where the removal brush sends the energy of what it removes.
    #[must_use]
    pub const fn disposition(self) -> Disposition {
        self.disposition
    }

    /// `brush`'s amount or count doubled (`up`) or halved, within
    /// [`ENERGY_STEPS`] or [`INTRODUCTION_STEPS`]; unchanged at the end of
    /// its range and for the removal brush, which has none.
    #[must_use]
    pub fn scaled(self, brush: Brush, up: bool) -> Self {
        let step = |step: i8, [low, high]: [i8; 2]| {
            if up {
                (step + 1).min(high)
            } else {
                (step - 1).max(low)
            }
        };
        match brush {
            Brush::Energy => Self {
                energy: step(self.energy, ENERGY_STEPS),
                ..self
            },
            Brush::Material => Self {
                material: step(self.material, ENERGY_STEPS),
                ..self
            },
            Brush::Trail => Self {
                trail: step(self.trail, ENERGY_STEPS),
                ..self
            },
            Brush::Introduction => Self {
                introduction: step(self.introduction, INTRODUCTION_STEPS),
                ..self
            },
            Brush::Cloning => Self {
                cloning: step(self.cloning, INTRODUCTION_STEPS),
                ..self
            },
            Brush::Removal | Brush::DepleteNutrient | Brush::DepleteTrail | Brush::Source => self,
        }
    }

    /// The removal's next disposition: recycled as a death's, then
    /// dissipated, then taken out of the modeled world, then recycled again.
    #[must_use]
    pub const fn next_disposition(self) -> Self {
        Self {
            disposition: match self.disposition {
                Disposition::Recycle => Disposition::Dissipate,
                Disposition::Dissipate => Disposition::Remove,
                Disposition::Remove => Disposition::Recycle,
            },
            ..self
        }
    }
}

/// The material an organism of affinity `a` converts best: the unit
/// composition `a / ‖a‖₂`, shrunk as source directions are until
/// `‖·‖₂ ≤ 1` holds in floating point (`flife_field`'s `unit_direction`).
/// Under `bounded-affinity-v1` a packet of composition `z` converts with
/// efficiency `η_max tanh(k a·z − b)`, which over `‖z‖₂ ≤ 1` is largest
/// along `a`. `None` for a zero or nonfinite affinity, which has no
/// direction.
#[must_use]
pub fn material_for(affinity: &[f64; MATERIAL_CHANNELS]) -> Option<[f64; MATERIAL_CHANNELS]> {
    unit_direction(affinity).ok()
}

/// A Carrier-1 template from the selected affinity's channels `24..32`,
/// normalized independently of its metabolic channels. These are the eight
/// trail coordinates in the dual-carrier chemical layout, not the organism's
/// current controller-driven emission. The caller supplies the inspected
/// affinity template already cached for the material brush.
///
/// A zero or nonfinite tail has no direction and returns `None`. Normalize
/// in the existing 32-component source routine with zero padding, so the same
/// exact cone guard applies without adding another numerical convention.
#[must_use]
pub fn trail_for(material: &[f64; MATERIAL_CHANNELS]) -> Option<[f64; TRAIL_CHANNELS]> {
    let mut padded = [0.0; MATERIAL_CHANNELS];
    padded[..TRAIL_CHANNELS]
        .copy_from_slice(&material[MATERIAL_CHANNELS - TRAIL_CHANNELS..]);
    let unit = unit_direction(&padded).ok()?;
    Some(std::array::from_fn(|channel| unit[channel]))
}

/// The stroke a click of `brush` at the logical window point `at` makes,
/// through `viewport`, with a content area of `logical` points over a
/// field of `cells` cells per axis, drawing on `supplies`. `None` in the
/// letterbox margin, while the content area is empty, for a field with no
/// cells, for the material or trail brush without its composition, and for cloning
/// without a selected donor.
///
/// - Energy, material and either introduction: the cell whose square holds the
///   world point under the click, `⌊x / (L / cells)⌋` on each axis.
/// - Removal, trail and field depletion: centred on that world point, [`BRUSH_RADIUS_POINTS`] on
///   screen at the drawable's density and the view's zoom, in world units,
///   and at most half the shorter world side.
#[must_use]
pub fn stroke(
    brush: Brush,
    viewport: &Viewport,
    logical: [f64; 2],
    cells: [u32; 2],
    at: [f64; 2],
    supplies: &Supplies,
) -> Option<Stroke> {
    let world = viewport.logical_to_world(at, logical)?;
    let extent = viewport.extent();
    let cell = || {
        if cells.contains(&0) {
            return None;
        }
        Some([0, 1].map(|axis| {
            let width = extent[axis] / f64::from(cells[axis]);
            // The world point is in [0, L), so the index is in [0, cells);
            // rounding at the far edge stays on the grid.
            ((world[axis] / width).floor() as u32).min(cells[axis] - 1)
        }))
    };
    let settings = supplies.settings;
    match brush {
        Brush::Energy => Some(Stroke::Energy {
            cell: cell()?,
            amount: settings.amount(Brush::Energy)?,
        }),
        Brush::Material => Some(Stroke::Material {
            cell: cell()?,
            amount: settings.amount(Brush::Material)?,
            direction: supplies.material?,
        }),
        Brush::Trail => {
            let Stroke::Removal { center, radius, .. } =
                removal(viewport, logical, world, BRUSH_RADIUS_POINTS)?
            else {
                return None;
            };
            Some(Stroke::TrailRegion {
                center,
                radius,
                amount: settings.amount(Brush::Trail)?,
                direction: trail_for(&supplies.material?)?,
            })
        }
        Brush::DepleteNutrient | Brush::DepleteTrail => {
            let Stroke::Removal { center, radius, .. } =
                removal(viewport, logical, world, BRUSH_RADIUS_POINTS)?
            else {
                return None;
            };
            Some(Stroke::DepleteField {
                center,
                radius,
                fraction: settings.fraction(brush)?,
                carrier: if brush == Brush::DepleteNutrient {
                    FieldCarrier::Nutrient
                } else {
                    FieldCarrier::Trail
                },
            })
        }
        Brush::Introduction => Some(Stroke::Introduction {
            cell: cell()?,
            count: settings.count(),
            energy: supplies.founder_energy,
        }),
        Brush::Cloning => Some(Stroke::Cloning {
            donor: supplies.donor?,
            cell: cell()?,
            count: settings.clone_count(),
            energy: supplies.founder_energy,
        }),
        Brush::Removal => removal(viewport, logical, world, BRUSH_RADIUS_POINTS)
            .map(|made| made.disposed(settings.disposition())),
        // Source edits need the selected source's current draft, which
        // the host owns; ordinary brush supplies never invent one.
        Brush::Source => None,
    }
}

/// The removal a click of the removal brush at the logical window point
/// `at` makes, through `viewport` with a content area of `logical` points:
/// exactly [`stroke`]'s disk for [`Brush::Removal`], whatever the field's
/// cells or the supplies, recycled ([`Stroke::disposed`] sends it
/// elsewhere). `None` in the letterbox margin and while the content area
/// is empty. The measuring tool's click measures this disk
/// ([`crate::measure::clicked`]).
#[must_use]
pub fn clicked(viewport: &Viewport, logical: [f64; 2], at: [f64; 2]) -> Option<Stroke> {
    removal(
        viewport,
        logical,
        viewport.logical_to_world(at, logical)?,
        BRUSH_RADIUS_POINTS,
    )
}

/// The removal a drag of the removal brush draws from the logical window
/// point `center` out to `edge`, through `viewport`, with a content area of
/// `logical` points (plan §2.2's "draw an intervention region"): centred
/// on the world point under `center`, its radius the drag's length on
/// screen at the drawable's density and the view's zoom, in world units,
/// and at most half the shorter world side, as a click's
/// [`BRUSH_RADIUS_POINTS`] is, recycled ([`Stroke::disposed`] sends it
/// elsewhere). `None` with `center` in the letterbox margin, while the
/// content area is empty, and for a drag of no length or a nonfinite one;
/// `edge` may be anywhere.
#[must_use]
pub fn drawn(
    viewport: &Viewport,
    logical: [f64; 2],
    center: [f64; 2],
    edge: [f64; 2],
) -> Option<Stroke> {
    let world = viewport.logical_to_world(center, logical)?;
    removal(
        viewport,
        logical,
        world,
        (edge[0] - center[0]).hypot(edge[1] - center[1]),
    )
}

/// A disk drawn by an energy, material, trail, depletion or removal brush, with exactly
/// [`drawn`]'s geometry. Energy, material and trail add the supplied amount once
/// across the disk's cell centres, with the containing cell as fallback
/// for a disk too small to reach any centre. The material's direction and
/// the amount are captured in the stroke; no material means no stroke.
/// The introduction and cloning brushes do not draw a disk.
#[must_use]
pub fn drawn_brush(
    brush: Brush,
    viewport: &Viewport,
    logical: [f64; 2],
    center: [f64; 2],
    edge: [f64; 2],
    supplies: &Supplies,
) -> Option<Stroke> {
    let Stroke::Removal { center, radius, .. } = drawn(viewport, logical, center, edge)? else {
        return None;
    };
    match brush {
        Brush::Energy => Some(Stroke::EnergyRegion {
            center,
            radius,
            amount: supplies.settings.amount(brush)?,
        }),
        Brush::Material => Some(Stroke::MaterialRegion {
            center,
            radius,
            amount: supplies.settings.amount(brush)?,
            direction: supplies.material?,
        }),
        Brush::Trail => Some(Stroke::TrailRegion {
            center,
            radius,
            amount: supplies.settings.amount(brush)?,
            direction: trail_for(&supplies.material?)?,
        }),
        Brush::DepleteNutrient | Brush::DepleteTrail => Some(Stroke::DepleteField {
            center,
            radius,
            fraction: supplies.settings.fraction(brush)?,
            carrier: if brush == Brush::DepleteNutrient {
                FieldCarrier::Nutrient
            } else {
                FieldCarrier::Trail
            },
        }),
        Brush::Removal => Some(Stroke::Removal {
            center,
            radius,
            disposition: supplies.settings.disposition(),
        }),
        Brush::Introduction | Brush::Cloning | Brush::Source => None,
    }
}

/// The removal centred on the world point `center`, `points` logical
/// points in radius on screen.
fn removal(
    viewport: &Viewport,
    logical: [f64; 2],
    center: [f64; 2],
    points: f64,
) -> Option<Stroke> {
    let extent = viewport.extent();
    let [width, height] = viewport.drawable().map(f64::from);
    let per_point = (width / logical[0]).min(height / logical[1]);
    let radius = (points * per_point / viewport.scale()).min(extent[0].min(extent[1]) / 2.0);
    // `min` would take a NaN radius to the cap.
    (points.is_finite() && radius.is_finite() && radius > 0.0).then_some(Stroke::Removal {
        center,
        radius,
        disposition: Disposition::Recycle,
    })
}

/// What a click of an armed brush at the pointer would do, or a release
/// of the brush disk being drawn (plan §14.3).
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Preview {
    /// The stroke a click at the pointer makes, and for a brush that
    /// applies to a cell, that cell's world rectangle ([`cell_region`]).
    Stroke {
        /// Exactly what [`stroke`] makes for a click there.
        stroke: Stroke,
        /// `[[x₀, x₁], [y₀, y₁]]` in world units; `None` for a removal.
        region: Option<[[f64; 2]; 2]>,
    },
    /// The pointer is not over the world: it is outside the window or in
    /// the letterbox margin, or the content area has no size yet.
    OffWorld,
    /// The material brush over the world with no material: no organism is
    /// selected, or its affinity has not been read yet.
    NoMaterial,
    /// The current world has no trail carrier. Set by the presentation
    /// controller before a trail tool can be armed; no stroke is submitted.
    TrailUnavailable,
    /// A trail-depletion request in a world without the trail carrier.
    TrailDepletionUnavailable,
    /// No selected affinity with a nonzero, finite eight-component trail tail.
    NoTrailMaterial,
    /// Cloning over the world with no selected donor. No command is made.
    NoDonor,
    /// A valid material disk is being drawn, but no material is selected.
    DrawnNoMaterial,
    /// A valid trail disk is being drawn without an available trail direction.
    DrawnNoTrailMaterial,
    /// A brush's disk being drawn by a drag: what a release with
    /// the pointer where it is applies.
    Drawn {
        /// Exactly what [`drawn_brush`] makes for that release; `None` when the
        /// drag pressed off the world.
        stroke: Option<Stroke>,
    },
}

/// The preview of `brush` with the pointer at the logical window point
/// `pointer`: [`Preview::Stroke`] with the stroke [`stroke`] makes for a
/// click there through `viewport`, with the same `logical`, `cells` and
/// `supplies`; otherwise why there is none.
#[must_use]
pub fn preview(
    brush: Brush,
    viewport: &Viewport,
    logical: Option<[f64; 2]>,
    cells: [u32; 2],
    pointer: Option<[f64; 2]>,
    supplies: &Supplies,
) -> Preview {
    let (Some(logical), Some(at)) = (logical, pointer) else {
        return Preview::OffWorld;
    };
    match stroke(brush, viewport, logical, cells, at, supplies) {
        Some(made) => Preview::Stroke {
            stroke: made,
            region: made
                .cell()
                .map(|cell| cell_region(viewport.extent(), cells, cell)),
        },
        None if brush == Brush::Material
            && supplies.material.is_none()
            && viewport.logical_to_world(at, logical).is_some() =>
        {
            Preview::NoMaterial
        }
        None if brush == Brush::Cloning
            && supplies.donor.is_none()
            && viewport.logical_to_world(at, logical).is_some() =>
        {
            Preview::NoDonor
        }
        None if brush == Brush::Trail
            && supplies.material.as_ref().and_then(trail_for).is_none()
            && viewport.logical_to_world(at, logical).is_some() =>
        {
            Preview::NoTrailMaterial
        }
        None => Preview::OffWorld,
    }
}

/// The preview of the removal brush's disk being drawn by a drag that
/// pressed at the logical window point `center`, with the pointer at
/// `pointer`: [`Preview::Drawn`] with what [`drawn`] makes for a release
/// there through `viewport`, with a content area of `logical` points, its
/// energy sent to `disposition`.
#[must_use]
pub fn drawing(
    viewport: &Viewport,
    logical: Option<[f64; 2]>,
    center: [f64; 2],
    pointer: Option<[f64; 2]>,
    disposition: Disposition,
) -> Preview {
    Preview::Drawn {
        stroke: logical
            .zip(pointer)
            .and_then(|(logical, edge)| drawn(viewport, logical, center, edge))
            .map(|made| made.disposed(disposition)),
    }
}

/// The preview of a brush disk while held: exactly the stroke that
/// [`drawn_brush`] makes at release, or why there is none. A material disk
/// without a selected composition reports that refusal before release.
#[must_use]
pub fn drawing_brush(
    brush: Brush,
    viewport: &Viewport,
    logical: Option<[f64; 2]>,
    center: [f64; 2],
    pointer: Option<[f64; 2]>,
    supplies: &Supplies,
) -> Preview {
    let Some((logical, edge)) = logical.zip(pointer) else {
        return Preview::Drawn { stroke: None };
    };
    match drawn_brush(brush, viewport, logical, center, edge, supplies) {
        Some(stroke) => Preview::Drawn {
            stroke: Some(stroke),
        },
        None if brush == Brush::Material
            && supplies.material.is_none()
            && drawn(viewport, logical, center, edge).is_some() =>
        {
            Preview::DrawnNoMaterial
        }
        None if brush == Brush::Trail
            && supplies.material.as_ref().and_then(trail_for).is_none()
            && drawn(viewport, logical, center, edge).is_some() =>
        {
            Preview::DrawnNoTrailMaterial
        }
        None => Preview::Drawn { stroke: None },
    }
}

/// The region `preview` outlines on the world (plan §14.3: the preview
/// shows its "affected region, and whether it adds/removes energy"): its
/// cell's rectangle for a brush that applies to a cell, the disc a brush
/// takes, clicked or drawn, and whether the stroke removes energy from the
/// world (a removal does: the share of the removed organisms' energy not
/// recycled to the field is dissipated). `None` without a stroke.
#[must_use]
pub fn preview_region(preview: &Preview) -> Option<Region> {
    let (stroke, region) = match preview {
        Preview::Stroke { stroke, region } => (stroke, region),
        Preview::Drawn {
            stroke: Some(stroke),
        } => (stroke, &None),
        _ => return None,
    };
    let shape = match (stroke, region) {
        (_, Some(bounds)) => RegionShape::Rectangle(*bounds),
        (
            Stroke::Removal { center, radius, .. }
            | Stroke::EnergyRegion { center, radius, .. }
            | Stroke::MaterialRegion { center, radius, .. }
            | Stroke::TrailRegion { center, radius, .. }
            | Stroke::DepleteField { center, radius, .. },
            None,
        ) => RegionShape::Disc {
            center: *center,
            radius: *radius,
        },
        _ => return None,
    };
    Some(Region {
        shape,
        effect: if matches!(stroke, Stroke::Removal { .. } | Stroke::DepleteField { .. }) {
            RegionEffect::Removes
        } else {
            RegionEffect::Adds
        },
    })
}

/// The world rectangle of field cell `cell` on a grid of `cells` over a
/// world of `extent`, `[[x₀, x₁], [y₀, y₁]]`: the square whose points
/// [`stroke`]'s `⌊x / (L / cells)⌋` maps to `cell`.
#[must_use]
pub fn cell_region(extent: [f64; 2], cells: [u32; 2], cell: [u32; 2]) -> [[f64; 2]; 2] {
    [0, 1].map(|axis| {
        let width = extent[axis] / f64::from(cells[axis]);
        [
            f64::from(cell[axis]) * width,
            (f64::from(cell[axis]) + 1.0) * width,
        ]
    })
}
