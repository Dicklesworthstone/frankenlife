//! Scientific interventions applied at a tick boundary (plan §8.1 phase 1,
//! §12.3, §14.3; FL-014).
//!
//! An [`Intervention`] is the canonical, world-space form of an accepted
//! simulation-changing command. The session owner seals the interventions
//! effective at tick `n` in their admission order and hands them to
//! [`World::advance_with`](crate::World::advance_with). Organism removal applies
//! first, at the boundary itself (phase 1); field injection and removal apply
//! in sealed order after transport and phase 2's external sources, into the
//! tick's observation field,
//! so every organism senses it during tick `n`. The published tick reports
//! every one in its sealed position.
//!
//! `InjectEnergy` adds energy to one cell's energy plane and leaves its
//! moments unchanged. Raising `e` with `m` fixed keeps `||m||₂ ≤ e` (INV-02),
//! so the result is admissible composition. The cell is rounded down to the
//! largest `f32` not above `e + amount`, so the field never gains more than
//! was declared. The recorded `command-injection` flow is the change actually
//! made, which can be less than the request by at most one `f32` ulp of the
//! cell.
//!
//! `InjectMaterial` is the material brush (§14.3): signed chemical material
//! with declared energy. Its direction `a` has `||a||₂ ≤ 1` (squares summed
//! in channel order, the rule for a source's direction). The cell's energy
//! is raised exactly as `InjectEnergy` raises it, to the change `Δe`
//! actually made, and then each moment channel `k` gains `Δe · a_k`, rounded
//! to the nearest `f32`, in channel order. The packet `(Δe, Δe a)` is
//! admissible (`||Δe a||₂ ≤ Δe`), so it can never write an arbitrary `m`
//! that breaks `||m||₂ ≤ e` beyond the field's rounding tolerance. Its
//! `command-injection` flow is `Δe`.
//!
//! `InjectEnergyRegion` and `InjectMaterialRegion` spread one declared total
//! `amount` uniformly over the field cells whose centres lie in a toroidal
//! disk, including its boundary. The cells are visited in row-major order,
//! once each; a disk containing no cell centre targets the cell containing
//! its centre instead. Each cell rounds its energy down, and the brush
//! records the energy actually added. Increasing the radius or refining the
//! grid never multiplies the declared energy. Material targets Carrier 0;
//! a dual-carrier world's trail energy and moments are left unchanged.
//! `InjectTrailRegion` applies that same conservative disk brush to Carrier 1
//! instead, with eight local trail components. It requires `dual-carrier-trails`;
//! a zero direction injects unstructured trail energy. Carrier 0 is unchanged,
//! and the added trail energy is recorded as external `command-injection`.
//!
//! `RemoveFieldRegion` removes a fraction of the selected carrier's existing
//! energy and signed moments over the same periodic disk. Every component
//! is multiplied by `1 - fraction` in F64 and rounded once to F32. Fraction
//! zero touches no bits; fraction one clears the selected cells exactly.
//! The actual F32 energy loss is recorded as external `command-removal`.
//! It changes neither organisms nor the other carrier. Trail removal requires
//! `dual-carrier-trails`, including for a zero fraction.
//!
//! `EditSource` replaces an existing source's power and admissible chemical
//! direction at the boundary, preserving its path and Gaussian support. Zero
//! power disables supply; the edit itself moves no energy. Subsequent source
//! deposits account for the edited power through the ordinary source ledger.
//! `World::check_intervention` also validates the source identity against the
//! world, because a field grid alone does not describe its source population.
//! `ShiftSource` translates a source's entire moving path on the torus from
//! this boundary onward. Its signed world-unit displacement composes with
//! earlier shifts in sealed order. The first affected sample is the normal
//! midpoint of tick `n`; path speed, phase, power, chemistry and support stay
//! unchanged, and no existing field material moves with the source.
//!
//! `RemoveOrganisms` takes out every organism whose committed position lies
//! in a disk on the torus: within `radius` of `center` by the minimum-image
//! distance, the circle included (plan §7.6's explicit removal, §12.3's
//! population removal, §14.3's particle removal). Removed organisms are
//! gone before phase 2: they sense nothing, ask for no energy, pay nothing
//! and leave no offspring in tick `n`. Each dies once, at its committed
//! position, with its whole energy as the residual and the command's
//! [`Disposition`] as its cause: removed from the modeled world
//! (`command-removal`), dissipated (`unrecycled-death`), or recycled, where
//! the configured fraction is offered to the field in phase 9 like any
//! recycled residual and is first sensed in tick `n + 1`. An organism inside
//! two removals' disks at one boundary dies by the first in sealed order. A
//! disk that holds no organism removes nothing and still applies.
//!
//! `IntroduceOrganisms` is seeded organism introduction (§12.3, §14.3):
//! `count` new organisms, each endowed with `energy` of declared external
//! energy, placed in one field cell. They enter at the end of tick `n`, in
//! phase 8 after the births, as the tick's last entrants, and first sense
//! and act in tick `n + 1`. Introductions are taken in sealed order, and
//! each one's organisms in turn. Each takes the next organism and genome
//! identities, so introducing never changes a birth's identity, genome or
//! randomness. Each is drawn exactly as a founder with its identity would
//! be (A.3 item 1): its genome from the founder streams, its position from
//! the founder position words, here scaled into the cell rather than the
//! whole world. It is the founder of its own lineage (lineage = its
//! identity, generation zero, no parent). It is born at tick `n + 1` with
//! zero velocity, an invalid held output (so it is evaluated on its first
//! advance), its stable phase, and the cooldown deadline
//! `n + 1 + ⌈cooldown/Δt⌉` a newborn gets. Its endowment is recorded as
//! `command-injection`. An introduction is all or none: if its organisms do
//! not all fit under `population.maximum_count` beside the survivors, the
//! births and the introductions before it, or the genome quota cannot cover
//! all of their genomes, it introduces nothing and applies zero energy. It
//! never pauses the run.
//!
//! `IntroduceClones` uses the same transaction with a chosen donor's genome
//! instead of founder draws. The donor is read from the committed population
//! at the command's boundary, before any of that tick's removals or deaths;
//! an absent donor refuses the whole introduction with zero applied energy.
//! Each clone receives a separate, fully charged parameter allocation with
//! exactly the donor's topology, parameter bits and heritable traits. It is
//! an externally introduced founder, not a reproductive descendant: its
//! lineage, age, neural state, velocity and cooldown start as for any other
//! introduction. The donor identity stays in the command for provenance.

use flife_core::clock::{TickSpan, stable_phase};
use flife_core::ids::{Generation, GenomeId, LineageId, OrganismId};
use flife_core::ledger::{CompensatedSum, Flow, TickLedger, add_down, sub_down};
use flife_core::rng::SemanticRng;
use flife_core::{CoreError, Tick};
use flife_field::grid::{CARRIER1_MOMENT_CHANNELS, CarrierLayout};
use flife_field::sources::squared_norm;
use flife_field::state::CHANNELS;
use flife_field::{Deposits, ExchangeKernel, FieldGrid, FieldState};
use flife_genome::{Genome, GenomeQuota, TopologyCatalog, TraitLimits, WeightsMut, founder_v2};
use flife_neural::Weights;

use crate::emission::INITIAL_SECRETORY_READINESS;
use crate::lifecycle::{Death, Disposition, Recycling};
use crate::population::{DEFAULT_POLARITY, Entrant, HeldOutput, Organism, Population};
use crate::reproduction::Identities;
use crate::world::{founder_draws, founder_polarity};

/// The components of a material brush's direction: one per moment channel
/// of the field.
pub const MATERIAL_CHANNELS: usize = CHANNELS;

/// The local chemical components of the independent Carrier-1 trail field.
pub const TRAIL_CHANNELS: usize = CARRIER1_MOMENT_CHANNELS as usize;

/// The most organisms one introduction may add: the reference preset's
/// founder count.
pub const MAXIMUM_INTRODUCTION: u32 = 4096;

/// The independent field reservoir an intervention changes.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FieldCarrier {
    /// Carrier 0: the nutrient energy and its active chemical moments.
    Nutrient,
    /// Carrier 1: the non-uptake trail energy and its eight chemical moments.
    Trail,
}

impl FieldCarrier {
    /// Stable carrier name in command records and user interfaces.
    #[must_use]
    pub const fn name(self) -> &'static str {
        match self {
            Self::Nutrient => "nutrient",
            Self::Trail => "trail",
        }
    }

    /// The carrier named by its exact canonical name.
    #[must_use]
    pub fn from_name(name: &str) -> Option<Self> {
        match name {
            "nutrient" => Some(Self::Nutrient),
            "trail" => Some(Self::Trail),
            _ => None,
        }
    }
}

/// A validated change to the world, effective at one tick boundary. Three
/// variants carry a material's 32 components, so no variant is much larger
/// than the next and the intervention stays `Copy` and unboxed.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Intervention {
    /// Declared external energy (`ecological-energy`) added to the field
    /// cell at `cell = [x, y]`, recorded as `command-injection`.
    InjectEnergy {
        /// The cell's `[x, y]` index on the field grid.
        cell: [u32; 2],
        /// Energy to add: finite, strictly positive and at most `f32::MAX`.
        amount: f64,
    },
    /// Declared external energy (`ecological-energy`) added to the field
    /// cell at `cell = [x, y]` with signed chemical composition `direction`:
    /// the material brush. Recorded as `command-injection`.
    InjectMaterial {
        /// The cell's `[x, y]` index on the field grid.
        cell: [u32; 2],
        /// Energy to add: finite, strictly positive and at most `f32::MAX`.
        amount: f64,
        /// The composition per unit energy: finite, `||direction||₂ ≤ 1`.
        direction: [f64; MATERIAL_CHANNELS],
    },
    /// Declared external energy distributed uniformly over the cell centres
    /// in a toroidal disk. A sub-cell disk containing no cell centre targets
    /// its centre's cell. Recorded as `command-injection`.
    InjectEnergyRegion {
        /// The disk's centre in `[0, L_x) × [0, L_y)` world units.
        center: [f64; 2],
        /// Positive radius, at most half the shorter world side.
        radius: f64,
        /// Total energy for the whole brush, finite, positive and at most
        /// `f32::MAX`; never an amount per cell.
        amount: f64,
    },
    /// Signed material distributed over a disk as [`Self::InjectEnergyRegion`]
    /// distributes energy. Composition follows each cell's actual gain;
    /// Carrier-1 trail state is unchanged in a dual-carrier world.
    InjectMaterialRegion {
        /// The disk's centre in `[0, L_x) × [0, L_y)` world units.
        center: [f64; 2],
        /// Positive radius, at most half the shorter world side.
        radius: f64,
        /// Total energy for the whole brush, finite, positive and at most
        /// `f32::MAX`.
        amount: f64,
        /// Composition per unit energy: finite, `||direction||₂ ≤ 1`.
        direction: [f64; MATERIAL_CHANNELS],
    },
    /// External energy and signed trail material distributed over a toroidal
    /// disk in a world with `dual-carrier-trails`. Only Carrier 1 changes.
    /// A zero direction injects trail energy without a chemical signature.
    InjectTrailRegion {
        /// The disk's centre in `[0, L_x) × [0, L_y)` world units.
        center: [f64; 2],
        /// Positive radius, at most half the shorter world side.
        radius: f64,
        /// Total external trail energy for the whole brush, finite,
        /// positive and at most `f32::MAX`; never an amount per cell.
        amount: f64,
        /// Carrier-local trail composition: eight finite components with
        /// `||direction||₂ ≤ 1`, in trail channel order `0..8`.
        direction: [f64; TRAIL_CHANNELS],
    },
    /// Remove existing field energy and chemistry in a periodic disk after
    /// transport and source deposition, in sealed field-intervention order.
    /// The other carrier and all organisms remain untouched by this command.
    RemoveFieldRegion {
        /// The disk's centre in `[0, L_x) × [0, L_y)` world units.
        center: [f64; 2],
        /// Positive radius, at most half the shorter world side.
        radius: f64,
        /// Finite fraction in `[0, 1]`: zero is a no-op, one erases the disk.
        fraction: f64,
        /// Nutrient or trail energy and its own associated moments.
        carrier: FieldCarrier,
    },
    /// Replace an existing source's power and chemical direction at this
    /// boundary. The source's path and Gaussian support are preserved; an
    /// explicit power overrides an oasis schedule. No energy is transferred
    /// by the edit itself: subsequent deposits use the source-power ledger.
    EditSource {
        /// Stable zero-based identity in `0..sources.count`.
        source: u32,
        /// Total ecological-energy per second: finite and nonnegative.
        /// Zero disables the source's supply.
        power: f64,
        /// Composition per unit energy: finite, `||direction||₂ ≤ 1`.
        direction: [f64; MATERIAL_CHANNELS],
    },
    /// Translate an existing source's current and future moving path on
    /// the torus, beginning with this tick's midpoint deposition. Repeated
    /// shifts compose in sealed order. No energy is transferred by a shift.
    ShiftSource {
        /// Stable zero-based identity in `0..sources.count`.
        source: u32,
        /// Finite signed world-unit displacement, x then y; each coordinate
        /// wraps by its world side before composition with the prior offset.
        displacement: [f64; 2],
    },
    /// Every organism within `radius` world units of `center` on the torus
    /// dies at the boundary, removed with `disposition`.
    RemoveOrganisms {
        /// The disk's centre: a world position in `[0, L_x) × [0, L_y)`.
        center: [f64; 2],
        /// Its radius in world units: finite, strictly positive and at most
        /// half the shorter world side, so the disk never overlaps itself.
        radius: f64,
        /// What becomes of each removed organism's energy.
        disposition: Disposition,
    },
    /// `count` new founder-drawn organisms, each with `energy` declared
    /// external energy, placed in the field cell at `cell = [x, y]` at the
    /// end of the tick: seeded introduction. Recorded as
    /// `command-injection`.
    IntroduceOrganisms {
        /// The cell's `[x, y]` index on the field grid.
        cell: [u32; 2],
        /// How many: at least one and at most [`MAXIMUM_INTRODUCTION`].
        count: u32,
        /// Each one's endowment: finite, strictly positive and at most
        /// `f32::MAX`.
        energy: f64,
    },
    /// Introduce `count` founders with a chosen donor's exact genome and
    /// declared external endowments. The donor is resolved in the committed
    /// population at the target boundary; if absent, nothing is introduced.
    /// Mutable organism/controller state is initialized afresh.
    IntroduceClones {
        /// Stable identity of the organism whose genome to copy.
        donor: OrganismId,
        /// The field cell containing the introduced organisms.
        cell: [u32; 2],
        /// How many: at least one and at most [`MAXIMUM_INTRODUCTION`].
        count: u32,
        /// Each clone's declared external energy, finite, positive and at
        /// most `f32::MAX`.
        energy: f64,
    },
}

impl Intervention {
    /// Check the intervention against `grid` before it is admitted.
    ///
    /// # Errors
    /// [`CoreError::NumericalInvalid`] for a cell outside the grid or an
    /// amount that is not finite, not strictly positive, or above
    /// `f32::MAX`; for a material direction with a nonfinite component or
    /// a norm above one; for a centre outside the world or a radius that is
    /// not finite, not strictly positive, or above half the shorter world
    /// side; for an introduction of no organisms or more than
    /// [`MAXIMUM_INTRODUCTION`], or an endowment refused as an amount is;
    /// for a source edit with a nonfinite or negative power or a shift with
    /// a nonfinite displacement; for field removal outside finite `[0, 1]`.
    /// Source identity
    /// is checked separately by [`crate::World::check_intervention`].
    pub fn check(&self, grid: &FieldGrid) -> Result<(), CoreError> {
        match *self {
            Self::InjectEnergy { cell, amount } => check_injection(grid, cell, amount),
            Self::InjectMaterial {
                cell,
                amount,
                ref direction,
            } => {
                check_injection(grid, cell, amount)?;
                check_direction(direction)
            }
            Self::InjectEnergyRegion {
                center,
                radius,
                amount,
            } => {
                check_region(grid, center, radius)?;
                check_energy(amount, "injection amount")
            }
            Self::InjectMaterialRegion {
                center,
                radius,
                amount,
                ref direction,
            } => {
                check_region(grid, center, radius)?;
                check_energy(amount, "injection amount")?;
                check_direction(direction)
            }
            Self::InjectTrailRegion {
                center,
                radius,
                amount,
                ref direction,
            } => {
                check_region(grid, center, radius)?;
                check_energy(amount, "injection amount")?;
                check_direction(direction)
            }
            Self::RemoveFieldRegion {
                center,
                radius,
                fraction,
                ..
            } => {
                check_region(grid, center, radius)?;
                if !(fraction.is_finite() && (0.0..=1.0).contains(&fraction)) {
                    return Err(CoreError::NumericalInvalid {
                        quantity: "field removal fraction",
                        detail: format!("{fraction:e} is not a finite fraction in [0, 1]"),
                    });
                }
                Ok(())
            }
            Self::EditSource {
                power,
                ref direction,
                ..
            } => {
                if !(power.is_finite() && power >= 0.0) {
                    return Err(CoreError::NumericalInvalid {
                        quantity: "source power",
                        detail: format!("{power:e} is not a finite nonnegative power"),
                    });
                }
                check_direction(direction)
            }
            Self::ShiftSource { displacement, .. } => {
                if displacement.iter().all(|coordinate| coordinate.is_finite()) {
                    Ok(())
                } else {
                    Err(CoreError::NumericalInvalid {
                        quantity: "source displacement",
                        detail: format!("{displacement:?} is not a finite world-unit displacement"),
                    })
                }
            }
            Self::RemoveOrganisms { center, radius, .. } => {
                let (width, height) = (grid.world_width(), grid.world_height());
                if !(center[0].is_finite()
                    && center[1].is_finite()
                    && (0.0..width).contains(&center[0])
                    && (0.0..height).contains(&center[1]))
                {
                    return Err(CoreError::NumericalInvalid {
                        quantity: "removal centre",
                        detail: format!(
                            "{center:?} is not a world position in [0, {width}) × [0, {height})"
                        ),
                    });
                }
                let limit = 0.5 * width.min(height);
                if !(radius.is_finite() && radius > 0.0 && radius <= limit) {
                    return Err(CoreError::NumericalInvalid {
                        quantity: "removal radius",
                        detail: format!(
                            "{radius:e} is not a finite positive radius at most {limit}, \
                             half the shorter world side"
                        ),
                    });
                }
                Ok(())
            }
            Self::IntroduceOrganisms {
                cell,
                count,
                energy,
            }
            | Self::IntroduceClones {
                cell,
                count,
                energy,
                ..
            } => {
                check_cell(grid, cell, "introduction cell")?;
                if !(1..=MAXIMUM_INTRODUCTION).contains(&count) {
                    return Err(CoreError::NumericalInvalid {
                        quantity: "introduction count",
                        detail: format!(
                            "{count} organisms: an introduction adds 1 to \
                             {MAXIMUM_INTRODUCTION}"
                        ),
                    });
                }
                check_energy(energy, "introduction energy")
            }
        }
    }

    /// The energy the intervention declares it adds: none for a source edit or removal,
    /// every endowment for an introduction.
    #[must_use]
    pub fn declared_energy(&self) -> f64 {
        match *self {
            Self::InjectEnergy { amount, .. }
            | Self::InjectMaterial { amount, .. }
            | Self::InjectEnergyRegion { amount, .. }
            | Self::InjectMaterialRegion { amount, .. }
            | Self::InjectTrailRegion { amount, .. } => amount,
            Self::EditSource { .. }
            | Self::ShiftSource { .. }
            | Self::RemoveOrganisms { .. }
            | Self::RemoveFieldRegion { .. } => 0.0,
            Self::IntroduceOrganisms { count, energy, .. }
            | Self::IntroduceClones { count, energy, .. } => f64::from(count) * energy,
        }
    }

    /// Whether `position`, a wrapped world position, lies in this removal's
    /// disk: the minimum-image distance from the centre is at most the
    /// radius. Never for an injection or an introduction.
    ///
    /// # Errors
    /// [`CoreError::NumericalInvalid`] for a position outside the world.
    pub fn removes_at(&self, grid: &FieldGrid, position: [f64; 2]) -> Result<bool, CoreError> {
        match *self {
            Self::InjectEnergy { .. }
            | Self::InjectMaterial { .. }
            | Self::InjectEnergyRegion { .. }
            | Self::InjectMaterialRegion { .. }
            | Self::InjectTrailRegion { .. }
            | Self::RemoveFieldRegion { .. }
            | Self::EditSource { .. }
            | Self::ShiftSource { .. }
            | Self::IntroduceOrganisms { .. }
            | Self::IntroduceClones { .. } => Ok(false),
            Self::RemoveOrganisms { center, radius, .. } => {
                let [dx, dy] = grid.displacement(center, position)?;
                Ok(within_radius(dx, dy, radius))
            }
        }
    }
}

/// Exact IEEE-754 power-of-two scaling constants for extreme disk radii.
const DISK_DOWN_SCALE: f64 = f64::from_bits((1023_u64 - 520) << 52);
const DISK_UP_MID: f64 = f64::from_bits((1023_u64 + 530) << 52);
const DISK_UP_TINY: f64 = f64::from_bits((1023_u64 + 1020) << 52);

/// Whether `dx² + dy² <= radius²` without overflow or underflow on extreme
/// finite world dimensions, preserving exact `dx * dx + dy * dy <= radius * radius`
/// whenever squares remain finite and normal.
pub(crate) fn within_radius(dx: f64, dy: f64, radius: f64) -> bool {
    if radius < 0.0 {
        return false;
    }
    let dist_sq = dx * dx + dy * dy;
    let bound = radius * radius;
    if dist_sq.is_finite() && bound.is_finite() && bound >= f64::MIN_POSITIVE {
        return dist_sq <= bound;
    }
    if !dist_sq.is_finite() || !bound.is_finite() {
        let sdx = dx * DISK_DOWN_SCALE;
        let sdy = dy * DISK_DOWN_SCALE;
        let sr = radius * DISK_DOWN_SCALE;
        return sdx * sdx + sdy * sdy <= sr * sr;
    }
    if dx.abs() > radius || dy.abs() > radius {
        return false;
    }
    let up = if radius >= 1.0e-300 {
        DISK_UP_MID
    } else {
        DISK_UP_TINY
    };
    let sdx = dx * up;
    let sdy = dy * up;
    let sr = radius * up;
    sdx * sdx + sdy * sdy <= sr * sr
}

/// One intervention as a published tick applied it.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AppliedIntervention {
    /// The input tick `n` whose boundary it applied at.
    pub tick: Tick,
    /// Its position in that tick's sealed, admission-ordered set.
    pub position: usize,
    /// The intervention.
    pub intervention: Intervention,
    /// The energy it moved: for an injection, the energy that entered the
    /// field, never more than declared; for field removal, the actual F32
    /// energy loss; for organism removal, the energy the removed organisms
    /// held; for an introduction, the endowments of the organisms it
    /// introduced, `count × energy` rounded once, or zero;
    /// zero for a source edit, whose later deposits use `source-power`.
    pub applied: f64,
    /// The organisms it removed: none for an injection or an introduction.
    pub removed: u64,
    /// The organisms it introduced: `count` or none for an introduction,
    /// none for anything else.
    pub introduced: u64,
}

/// Phase 1: take out the organisms `interventions`' removals name, in
/// sealed order, from `rows`, the committed population in identity order.
/// Each removed organism's death is appended to `deaths` (sealed order,
/// then identity order) and settled under `recycling`, its residual
/// recorded in `ledger` or staged in `deposits`; each removal is appended to
/// `applied`. `rows` keeps the rest, still in identity order.
#[allow(
    clippy::too_many_arguments,
    reason = "the phase's inputs and the four outputs it fills"
)]
pub(crate) fn remove(
    tick: Tick,
    interventions: &[Intervention],
    grid: &FieldGrid,
    exchange: ExchangeKernel,
    population: &Population,
    recycling: &Recycling,
    rows: &mut Vec<Organism>,
    deaths: &mut Vec<Death>,
    deposits: &mut Deposits,
    ledger: &mut TickLedger,
    applied: &mut Vec<AppliedIntervention>,
) -> Result<(), CoreError> {
    let to = tick.next()?;
    if !interventions
        .iter()
        .any(|entry| matches!(entry, Intervention::RemoveOrganisms { .. }))
    {
        return Ok(());
    }
    let mut gone = vec![false; rows.len()];
    for (position, intervention) in interventions.iter().enumerate() {
        let Intervention::RemoveOrganisms { disposition, .. } = *intervention else {
            continue;
        };
        intervention.check(grid)?;
        let mut energy = 0.0;
        let mut removed = 0_u64;
        for (organism, gone) in rows.iter().zip(gone.iter_mut()) {
            if *gone || !intervention.removes_at(grid, organism.position)? {
                continue;
            }
            *gone = true;
            let death = Death::removed(
                organism,
                to,
                organism.position,
                organism.energy,
                disposition,
            )?;
            let genome =
                population
                    .genome(organism.id)
                    .ok_or_else(|| CoreError::StateConflict {
                        operation: "remove organism",
                        detail: format!("{} has no genome", organism.id),
                    })?;
            recycling
                .settle_with(grid, exchange, &death, genome.traits().affinity(), deposits)?
                .record(ledger)?;
            deaths.push(death);
            energy += organism.energy;
            removed += 1;
        }
        applied.push(AppliedIntervention {
            tick,
            position,
            intervention: *intervention,
            applied: energy,
            removed,
            introduced: 0,
        });
    }
    let mut kept = gone.iter();
    rows.retain(|_| kept.next().is_some_and(|gone| !gone));
    Ok(())
}

/// Apply `interventions`' field injections and removals in order into
/// `field`, the tick's observation buffer, recording each in `ledger` and
/// appending it to `applied`.
pub(crate) fn apply(
    tick: Tick,
    interventions: &[Intervention],
    field: &mut FieldState,
    ledger: &mut TickLedger,
    applied: &mut Vec<AppliedIntervention>,
) -> Result<(), CoreError> {
    for (position, intervention) in interventions.iter().enumerate() {
        if matches!(
            intervention,
            Intervention::EditSource { .. }
                | Intervention::ShiftSource { .. }
                | Intervention::RemoveOrganisms { .. }
                | Intervention::IntroduceOrganisms { .. }
                | Intervention::IntroduceClones { .. }
        ) {
            continue;
        }
        intervention.check(field.grid())?;
        let energy = match *intervention {
            Intervention::InjectEnergy { cell, amount } => inject_energy(field, cell, amount)?.1,
            Intervention::InjectMaterial {
                cell,
                amount,
                ref direction,
            } => inject_packet(field, cell, amount, Some(direction))?.1,
            Intervention::InjectEnergyRegion {
                center,
                radius,
                amount,
            } => inject_region(field, center, radius, amount, None)?,
            Intervention::InjectMaterialRegion {
                center,
                radius,
                amount,
                ref direction,
            } => inject_region(field, center, radius, amount, Some(direction))?,
            Intervention::InjectTrailRegion {
                center,
                radius,
                amount,
                ref direction,
            } => {
                let carrier = field
                    .carrier1()
                    .ok_or_else(|| CoreError::MissingCapability {
                        capability: "trail injection requires a dual-carrier-trails field".into(),
                    })?;
                inject_region_into(field, center, radius, amount, Some(direction), carrier)?
            }
            Intervention::RemoveFieldRegion {
                center,
                radius,
                fraction,
                carrier,
            } => {
                let layout = match carrier {
                    FieldCarrier::Nutrient => field.carrier0(),
                    FieldCarrier::Trail => {
                        field
                            .carrier1()
                            .ok_or_else(|| CoreError::MissingCapability {
                                capability: "trail removal requires a dual-carrier-trails field"
                                    .into(),
                            })?
                    }
                };
                remove_field_region(field, center, radius, fraction, layout)?
            }
            Intervention::EditSource { .. }
            | Intervention::ShiftSource { .. }
            | Intervention::RemoveOrganisms { .. }
            | Intervention::IntroduceOrganisms { .. }
            | Intervention::IntroduceClones { .. } => {
                continue;
            }
        };
        let flow = if matches!(intervention, Intervention::RemoveFieldRegion { .. }) {
            Flow::CommandRemoval
        } else {
            Flow::CommandInjection
        };
        ledger.record(flow, energy)?;
        applied.push(AppliedIntervention {
            tick,
            position,
            intervention: *intervention,
            applied: energy,
            removed: 0,
            introduced: 0,
        });
    }
    Ok(())
}

/// The run's rules an introduction draws its organisms from.
pub(crate) struct Founding<'a> {
    /// The run's counter-based randomness.
    pub rng: &'a SemanticRng,
    /// The field grid, for the cell and the torus.
    pub grid: &'a FieldGrid,
    /// The topology catalog the founder genome uses.
    pub catalog: &'a TopologyCatalog,
    /// The trait limits the founder traits respect.
    pub limits: &'a TraitLimits,
    /// The founders' initial sensing scale.
    pub initial_scale: f64,
    /// The controller evaluation interval, for the stable phase.
    pub interval: u32,
    /// `⌈cooldown/Δt⌉`, for the newborn cooldown deadline.
    pub cooldown: TickSpan,
    /// `population.maximum_count`.
    pub maximum_population: u64,
    /// Whether `V2-08` (`pcp-polarity`) is active (initializes unit polarity
    /// vectors from semantic Philox; `false` uses [`DEFAULT_POLARITY`] with 0 draws).
    pub pcp_polarity: bool,
}

/// Phase 8, after the births: each of `interventions`' introductions in
/// sealed order, all or none. `survivors` organisms survive the tick and
/// `entrants` holds its births; each introduced organism is appended to
/// `entrants`, its identities issued from `identities` and its genome
/// charged to `quota`, and each introduction is recorded in `ledger` and
/// appended to `applied`. A refused introduction leaves `identities`,
/// `quota`, `entrants` and `ledger` as they were.
///
/// # Errors
/// As [`Intervention::check`], identity issuance, the founder genome (other
/// than a quota that cannot cover it, which refuses the introduction) and
/// the ledger.
#[allow(
    clippy::too_many_arguments,
    reason = "the phase's inputs and the four outputs it fills"
)]
pub(crate) fn introduce(
    tick: Tick,
    interventions: &[Intervention],
    founding: &Founding<'_>,
    population: &Population,
    survivors: usize,
    identities: &mut Identities,
    quota: &mut GenomeQuota,
    entrants: &mut Vec<Entrant>,
    ledger: &mut TickLedger,
    applied: &mut Vec<AppliedIntervention>,
) -> Result<(), CoreError> {
    let to = tick.next()?;
    let cooldown_deadline = to.checked_add(founding.cooldown)?;
    for (position, intervention) in interventions.iter().enumerate() {
        let (cell, count, energy, donor) = match *intervention {
            Intervention::IntroduceOrganisms {
                cell,
                count,
                energy,
            } => (cell, count, energy, None),
            Intervention::IntroduceClones {
                donor,
                cell,
                count,
                energy,
            } => (cell, count, energy, Some(donor)),
            _ => continue,
        };
        intervention.check(founding.grid)?;
        let template = donor.and_then(|id| population.genome(id));
        let live = u64::try_from(survivors.saturating_add(entrants.len())).unwrap_or(u64::MAX);
        let staged = if (donor.is_none() || template.is_some())
            && live.saturating_add(u64::from(count)) <= founding.maximum_population
        {
            stage_introduction(
                founding,
                template,
                cell,
                count,
                energy,
                to,
                cooldown_deadline,
                identities,
                quota,
            )?
        } else {
            None
        };
        let (total, introduced) = match staged {
            Some(mut staged) => {
                let total = f64::from(count) * energy;
                ledger.record(Flow::CommandInjection, total)?;
                entrants.append(&mut staged);
                (total, u64::from(count))
            }
            None => (0.0, 0),
        };
        applied.push(AppliedIntervention {
            tick,
            position,
            intervention: *intervention,
            applied: total,
            removed: 0,
            introduced,
        });
    }
    Ok(())
}

/// One introduction's organisms in identity order, or `None` when the
/// genome quota cannot cover them all; `identities` and `quota` change only
/// when it returns them.
#[expect(
    clippy::too_many_arguments,
    reason = "the introduction's fields, its tick's two deadlines and the two sequences it draws from"
)]
fn stage_introduction(
    founding: &Founding<'_>,
    template: Option<&Genome>,
    cell: [u32; 2],
    count: u32,
    energy: f64,
    to: Tick,
    cooldown_deadline: Tick,
    identities: &mut Identities,
    quota: &mut GenomeQuota,
) -> Result<Option<Vec<Entrant>>, CoreError> {
    let length = usize::try_from(count).map_err(|_| CoreError::Overflow {
        quantity: "introduction count",
    })?;
    let mut staged = Vec::new();
    staged
        .try_reserve_exact(length)
        .map_err(|_| CoreError::AllocationFailed {
            buffer: "introduced organisms",
            bytes: u64::try_from(length.saturating_mul(size_of::<Entrant>())).unwrap_or(u64::MAX),
        })?;
    let mut trial_identities = identities.clone();
    let mut trial_quota = quota.try_clone()?;
    let grid = founding.grid;
    for _ in 0..count {
        let id = trial_identities.organisms.issue()?;
        let genome_id = trial_identities.genomes.issue()?;
        let proposed = match template {
            Some(genome) => copy_genome(founding, genome, genome_id, &mut trial_quota),
            None => founder_v2(
                founding.rng,
                id,
                genome_id,
                founding.catalog,
                &mut trial_quota,
                founding.limits,
                founding.initial_scale,
            ),
        };
        let genome = match proposed {
            Ok(genome) => genome,
            // The trial quota and every genome staged so far are dropped
            // together, so nothing was charged.
            Err(CoreError::BudgetExhausted { .. }) => return Ok(None),
            Err(error) => return Err(error),
        };
        let [u, v] = founder_draws(founding.rng, id)?;
        let position = grid.wrap_position([
            (f64::from(cell[0]) + u) * grid.cell_width(),
            (f64::from(cell[1]) + v) * grid.cell_height(),
        ])?;
        let polarity = if founding.pcp_polarity {
            founder_polarity(founding.rng, id)?
        } else {
            DEFAULT_POLARITY
        };
        staged.push(Entrant {
            organism: Organism {
                id,
                genome: genome_id,
                parent: None,
                lineage: LineageId::new(id.get()),
                generation: Generation::FOUNDER,
                birth_tick: to,
                position,
                velocity: [0.0, 0.0],
                energy,
                energy_change_rate: 0.0,
                held: HeldOutput::INVALID,
                phase: stable_phase(id, founding.interval)?,
                cooldown_deadline,
                secretory_readiness: INITIAL_SECRETORY_READINESS,
                emission_cooldown_deadline: Tick::new(0),
                polarity,
                last_neighbor_h0: 0.0,
            },
            genome,
        });
    }
    *identities = trial_identities;
    *quota = trial_quota;
    Ok(Some(staged))
}

/// Copy an admitted donor's complete immutable genotype into an independent
/// founder allocation. In particular, F16 values are copied as bits, never
/// widened and requantized; optional V2 traits keep their exact values.
fn copy_genome(
    founding: &Founding<'_>,
    donor: &Genome,
    id: GenomeId,
    quota: &mut GenomeQuota,
) -> Result<Genome, CoreError> {
    let traits = donor.traits().reseal(founding.limits)?;
    let mut buffer = quota.allocate(founding.catalog, donor.topology())?;
    match (buffer.values_mut(), donor.parameters()) {
        (WeightsMut::F32(to), Weights::F32(from)) if to.len() == from.len() => {
            to.copy_from_slice(from);
        }
        (WeightsMut::F16(to), Weights::F16(from)) if to.len() == from.len() => {
            to.copy_from_slice(from);
        }
        _ => {
            quota.abandon(buffer)?;
            return Err(CoreError::LayoutMismatch {
                buffer: "cloned genome",
                detail: format!(
                    "donor {} does not fit its topology's parameter buffer",
                    donor.id()
                ),
            });
        }
    }
    Genome::seal(buffer, id, founding.catalog, traits, None, founding.limits).or_else(|unsealed| {
        quota.abandon(unsealed.buffer)?;
        Err(unsealed.error)
    })
}

/// An admissible material packet, shared by the cell and region brushes.
fn check_direction(direction: &[f64]) -> Result<(), CoreError> {
    // A nonfinite component makes the sum of squares NaN or infinite,
    // outside the interval, so this test refuses it as well.
    let norm_squared = squared_norm(direction);
    if !(0.0..=1.0).contains(&norm_squared) {
        return Err(CoreError::NumericalInvalid {
            quantity: "material direction",
            detail: format!(
                "||a||² = {norm_squared:?}: the components must be finite and the norm at most 1"
            ),
        });
    }
    Ok(())
}

/// The same toroidal disk as removal, measurement and local packages.
fn check_region(grid: &FieldGrid, center: [f64; 2], radius: f64) -> Result<(), CoreError> {
    Intervention::RemoveOrganisms {
        center,
        radius,
        disposition: Disposition::Remove,
    }
    .check(grid)
    .map_err(|error| match error {
        CoreError::NumericalInvalid { quantity, detail } => CoreError::NumericalInvalid {
            quantity: match quantity {
                "removal centre" => "injection centre",
                "removal radius" => "injection radius",
                other => other,
            },
            detail,
        },
        other => other,
    })
}

/// An injection's cell and amount, as [`Intervention::check`] requires them.
fn check_injection(grid: &FieldGrid, cell: [u32; 2], amount: f64) -> Result<(), CoreError> {
    check_cell(grid, cell, "injection cell")?;
    check_energy(amount, "injection amount")
}

/// A cell on `grid`, refused as `quantity`.
fn check_cell(grid: &FieldGrid, cell: [u32; 2], quantity: &'static str) -> Result<(), CoreError> {
    if grid.cell_index(cell[0], cell[1]).is_none() {
        return Err(CoreError::NumericalInvalid {
            quantity,
            detail: format!(
                "{cell:?} is outside the {} × {} grid",
                grid.cells_x(),
                grid.cells_y()
            ),
        });
    }
    Ok(())
}

/// A finite, strictly positive energy at most `f32::MAX`, refused as
/// `quantity`.
fn check_energy(amount: f64, quantity: &'static str) -> Result<(), CoreError> {
    if !(amount.is_finite() && amount > 0.0 && amount <= f64::from(f32::MAX)) {
        return Err(CoreError::NumericalInvalid {
            quantity,
            detail: format!("{amount:e} is not a finite positive energy at most f32::MAX"),
        });
    }
    Ok(())
}

/// Raise `cell`'s energy by `amount`, rounded down to the largest `f32` not
/// above `e + amount`: the cell's index and the energy actually added.
fn inject_energy(
    field: &mut FieldState,
    cell: [u32; 2],
    amount: f64,
) -> Result<(usize, f64), CoreError> {
    let carrier = field.carrier0();
    inject_energy_into(field, cell, amount, carrier)
}

fn inject_energy_into(
    field: &mut FieldState,
    cell: [u32; 2],
    amount: f64,
    carrier: CarrierLayout,
) -> Result<(usize, f64), CoreError> {
    let index =
        field
            .grid()
            .cell_index(cell[0], cell[1])
            .ok_or_else(|| CoreError::NumericalInvalid {
                quantity: "injection cell",
                detail: format!("{cell:?} is outside the grid"),
            })?;
    let plane = field
        .plane_mut(carrier.energy_plane)
        .ok_or_else(|| CoreError::LayoutMismatch {
            buffer: "field",
            detail: format!("carrier energy plane {} is missing", carrier.energy_plane),
        })?;
    let before = plane[index];
    // The F64 addition itself can round up exactly to the next F32 cell
    // value. Round it down first so even a sub-ULP request never adds more
    // than was declared.
    let target = add_down(f64::from(before), amount);
    #[expect(
        clippy::cast_possible_truncation,
        reason = "rounded to the nearest f32 and then down, never above the target"
    )]
    let mut after = target as f32;
    if f64::from(after) > target {
        after = after.next_down();
    }
    if !after.is_finite() {
        return Err(CoreError::NumericalInvalid {
            quantity: "injected cell energy",
            detail: format!("{amount:e} added to {before:e} at {cell:?} is not a finite f32"),
        });
    }
    plane[index] = after;
    Ok((index, f64::from(after) - f64::from(before)))
}

/// Add an admissible packet to one cell, carrying chemistry only for the
/// energy the cell actually gained. The dual-carrier route deliberately
/// uses only Carrier 0's active components, as the existing material brush.
fn inject_packet(
    field: &mut FieldState,
    cell: [u32; 2],
    amount: f64,
    direction: Option<&[f64; MATERIAL_CHANNELS]>,
) -> Result<(usize, f64), CoreError> {
    let carrier = field.carrier0();
    inject_packet_into(
        field,
        cell,
        amount,
        direction.map(|values| &values[..]),
        carrier,
    )
}

fn inject_packet_into(
    field: &mut FieldState,
    cell: [u32; 2],
    amount: f64,
    direction: Option<&[f64]>,
    carrier: CarrierLayout,
) -> Result<(usize, f64), CoreError> {
    let (index, energy) = inject_energy_into(field, cell, amount, carrier)?;
    if let Some(direction) = direction {
        for (channel, &component) in (0..carrier.moment_count).zip(direction.iter()) {
            if component == 0.0 {
                continue;
            }
            let plane = field
                .plane_mut(carrier.first_moment_plane + channel)
                .ok_or_else(|| CoreError::LayoutMismatch {
                    buffer: "field",
                    detail: format!("moment channel {channel} is missing"),
                })?;
            let before = plane[index];
            #[expect(
                clippy::cast_possible_truncation,
                reason = "the moment is stored as the nearest f32, as a source deposits it"
            )]
            let after = (f64::from(before) + energy * component) as f32;
            if !after.is_finite() {
                return Err(CoreError::NumericalInvalid {
                    quantity: "injected cell moment",
                    detail: format!("channel {channel} at {cell:?} would hold {after:e}"),
                });
            }
            plane[index] = after;
        }
    }
    Ok((index, energy))
}

/// Uniform disk injection with no per-cell scratch allocation. A first
/// pass counts cell centres; a second deposits in canonical cell order.
/// The total budget is debited conservatively using the exact endpoints
/// of every cell's change, independently of the reported rounded delta.
fn inject_region(
    field: &mut FieldState,
    center: [f64; 2],
    radius: f64,
    amount: f64,
    direction: Option<&[f64; MATERIAL_CHANNELS]>,
) -> Result<f64, CoreError> {
    let carrier = field.carrier0();
    inject_region_into(
        field,
        center,
        radius,
        amount,
        direction.map(|values| &values[..]),
        carrier,
    )
}

fn inject_region_into(
    field: &mut FieldState,
    center: [f64; 2],
    radius: f64,
    amount: f64,
    direction: Option<&[f64]>,
    carrier: CarrierLayout,
) -> Result<f64, CoreError> {
    let grid = *field.grid();
    let mut count = 0_u64;
    crate::measure::visit_disk_cells(&grid, center, radius, |_, _| {
        count += 1;
        Ok(())
    })?;
    if count == 0 {
        #[expect(
            clippy::cast_possible_truncation,
            clippy::cast_sign_loss,
            reason = "validated wrapped coordinates divided by cell size, clamped to the grid"
        )]
        let cell = [
            (center[0] / grid.cell_width()).floor() as u32,
            (center[1] / grid.cell_height()).floor() as u32,
        ];
        let cell = [
            cell[0].min(grid.cells_x() - 1),
            cell[1].min(grid.cells_y() - 1),
        ];
        return Ok(inject_packet_into(field, cell, amount, direction, carrier)?.1);
    }

    #[expect(
        clippy::cast_precision_loss,
        reason = "the remaining-energy budget bounds the total even if this cell count rounds"
    )]
    let share = amount / count as f64;
    let mut remaining = amount;
    let mut applied = CompensatedSum::ZERO;
    crate::measure::visit_disk_cells(&grid, center, radius, |x, y| {
        let allocation = share.min(remaining);
        if allocation == 0.0 {
            return Ok(());
        }
        let index = grid
            .cell_index(x, y)
            .ok_or_else(|| CoreError::LayoutMismatch {
                buffer: "field",
                detail: format!("region cell ({x}, {y}) is outside the grid"),
            })?;
        let energy_at = |field: &FieldState| {
            field
                .plane(carrier.energy_plane)
                .map(|plane| f64::from(plane[index]))
                .ok_or_else(|| CoreError::LayoutMismatch {
                    buffer: "field",
                    detail: format!("carrier energy plane {} is missing", carrier.energy_plane),
                })
        };
        let before = energy_at(field)?;
        let (_, added) = inject_packet_into(field, [x, y], allocation, direction, carrier)?;
        let after = energy_at(field)?;
        // Ceiling(after - before) covers any rounding of the reported
        // F64 delta. Rounding the remaining budget down then guarantees
        // that the actual sum of cell gains never exceeds `amount`.
        let charged = -sub_down(before, after);
        remaining = sub_down(remaining, charged).max(0.0);
        applied.add(added);
        Ok(())
    })?;
    Ok(applied.value())
}

/// Proportional removal from one carrier, with the same disk and sub-cell
/// fallback as injection. The selected cells are visited once in canonical
/// row-major order; the ledger observes their stored energy loss.
fn remove_field_region(
    field: &mut FieldState,
    center: [f64; 2],
    radius: f64,
    fraction: f64,
    carrier: CarrierLayout,
) -> Result<f64, CoreError> {
    if fraction == 0.0 {
        return Ok(0.0);
    }
    let grid = *field.grid();
    let retained = 1.0 - fraction;
    let mut selected = false;
    let mut removed = CompensatedSum::ZERO;
    crate::measure::visit_disk_cells(&grid, center, radius, |x, y| {
        selected = true;
        removed.add(scale_carrier_cell(field, [x, y], retained, carrier)?);
        Ok(())
    })?;
    if !selected {
        #[expect(
            clippy::cast_possible_truncation,
            clippy::cast_sign_loss,
            reason = "validated wrapped coordinates divided by cell size, clamped to the grid"
        )]
        let cell = [
            (center[0] / grid.cell_width()).floor() as u32,
            (center[1] / grid.cell_height()).floor() as u32,
        ];
        let cell = [
            cell[0].min(grid.cells_x() - 1),
            cell[1].min(grid.cells_y() - 1),
        ];
        removed.add(scale_carrier_cell(field, cell, retained, carrier)?);
    }
    Ok(removed.value())
}

fn scale_carrier_cell(
    field: &mut FieldState,
    cell: [u32; 2],
    retained: f64,
    carrier: CarrierLayout,
) -> Result<f64, CoreError> {
    let index =
        field
            .grid()
            .cell_index(cell[0], cell[1])
            .ok_or_else(|| CoreError::LayoutMismatch {
                buffer: "field",
                detail: format!("removal cell {cell:?} is outside the grid"),
            })?;
    let planes = std::iter::once(carrier.energy_plane)
        .chain(carrier.first_moment_plane..carrier.first_moment_plane + carrier.moment_count);
    let mut removed = 0.0;
    for plane in planes {
        let values = field
            .plane_mut(plane)
            .ok_or_else(|| CoreError::LayoutMismatch {
                buffer: "field",
                detail: format!("carrier plane {plane} is missing"),
            })?;
        let before = values[index];
        #[expect(
            clippy::cast_possible_truncation,
            reason = "all components use the same retained fraction and one nearest-F32 rounding"
        )]
        let after = if retained == 0.0 {
            0.0
        } else {
            (f64::from(before) * retained) as f32
        };
        values[index] = after;
        if plane == carrier.energy_plane {
            removed = f64::from(before) - f64::from(after);
        }
    }
    Ok(removed)
}

#[cfg(test)]
mod tests {
    //! The material brush's arithmetic on a bare field, where nothing else
    //! touches the cell: the oracle is the module documentation's packet,
    //! written out as the expected `f32` values.

    use flife_core::{Flow, Holdings, ResidualBudget, Tick, TickClosure, TickLedger};
    use flife_field::{BufferLimits, ConeTolerance, FieldGrid, FieldState};

    use super::{
        AppliedIntervention, FieldCarrier, Intervention, MATERIAL_CHANNELS, TRAIL_CHANNELS, apply,
        inject_region,
    };

    /// A cell of the 4 × 3 grid other than the first.
    const CELL: [u32; 2] = [2, 1];

    fn field() -> FieldState {
        let grid = FieldGrid::new(4, 3, 4.0, 3.0).expect("grid");
        FieldState::zeroed(grid, &BufferLimits::host()).expect("field")
    }

    fn index(field: &FieldState) -> usize {
        field.grid().cell_index(CELL[0], CELL[1]).expect("cell")
    }

    fn moment(field: &FieldState, channel: u32) -> f32 {
        field.moment(channel).expect("channel")[index(field)]
    }

    fn set_moment(field: &mut FieldState, channel: u32, value: f32) {
        let at = index(field);
        field.moment_mut(channel).expect("channel")[at] = value;
    }

    fn material(amount: f64, entries: &[(usize, f64)]) -> Intervention {
        let mut direction = [0.0; MATERIAL_CHANNELS];
        for &(channel, value) in entries {
            direction[channel] = value;
        }
        Intervention::InjectMaterial {
            cell: CELL,
            amount,
            direction,
        }
    }

    fn total(field: &FieldState) -> f64 {
        field.energy_total()
    }

    /// `interventions` applied at tick 0, closed exactly against the field's
    /// energy before and after.
    fn applied(
        field: &mut FieldState,
        interventions: &[Intervention],
    ) -> (Vec<AppliedIntervention>, TickClosure) {
        let opening = Holdings::new(total(field), 0.0).expect("holdings");
        let mut ledger = TickLedger::open(Tick::new(0), opening, ResidualBudget::EXACT);
        let mut applied = Vec::new();
        apply(
            Tick::new(0),
            interventions,
            field,
            &mut ledger,
            &mut applied,
        )
        .expect("applies");
        let closing = Holdings::new(total(field), 0.0).expect("holdings");
        (applied, ledger.close(closing).expect("closes exactly"))
    }

    /// Each named channel gains `Δe · a_k` rounded to the nearest `f32`;
    /// unnamed channels and every other cell are untouched, a `-0.0` moment
    /// included; the flow is `Δe`.
    #[test]
    fn the_packet_is_the_energy_added_times_the_direction() {
        let mut field = field();
        let at = index(&field);
        field.energy_mut()[at] = 2.0;
        field.energy_mut()[0] = 9.0;
        set_moment(&mut field, 0, 0.5);
        set_moment(&mut field, 3, -0.25);
        set_moment(&mut field, 5, 0.125);
        set_moment(&mut field, 6, -0.0);
        let mut expected = field.clone();
        let (applied, closure) = applied(&mut field, &[material(3.0, &[(0, 0.6), (3, -0.8)])]);

        expected.energy_mut()[at] = 5.0;
        set_moment(&mut expected, 0, 2.3);
        set_moment(&mut expected, 3, -2.65);
        let bits = |field: &FieldState| -> Vec<u32> {
            (0..field.planes())
                .flat_map(|plane| field.plane(plane).expect("plane").to_vec())
                .map(f32::to_bits)
                .collect()
        };
        assert_eq!(bits(&field), bits(&expected));
        assert_eq!(moment(&field, 6).to_bits(), (-0.0_f32).to_bits());
        let [record] = applied.as_slice() else {
            panic!("one record: {applied:?}");
        };
        assert_eq!(
            (record.position, record.applied, record.removed),
            (0, 3.0, 0)
        );
        assert_eq!(closure.flow(Flow::CommandInjection), 3.0);
    }

    /// When the cell rounds the energy down, the composition is for the
    /// energy actually added, not the energy declared.
    #[test]
    fn a_rounded_down_injection_carries_composition_for_what_it_added() {
        let mut field = field();
        let at = index(&field);
        field.energy_mut()[at] = 1.0;
        let (applied, closure) = applied(&mut field, &[material(0.1, &[(0, 1.0)])]);
        // 1.1 rounds to 1.100_000_02 in f32, above the target, so the cell
        // takes the f32 below it; the difference is exact.
        let after = 1.1_f32.next_down();
        assert_eq!(field.energy()[at], after);
        let added = after - 1.0;
        assert_eq!(applied[0].applied, f64::from(added));
        assert_eq!(closure.flow(Flow::CommandInjection), f64::from(added));
        assert_eq!(moment(&field, 0), added);
        assert!(moment(&field, 0) < 0.1);
    }

    /// Unit-norm material keeps the cone: into an empty cell, and onto a
    /// cell already on the cone along the same direction.
    #[test]
    fn unit_material_keeps_the_composition_admissible() {
        let mut field = field();
        let at = index(&field);
        applied(&mut field, &[material(7.3, &[(0, 0.6), (1, 0.8)])]);
        let energy = f64::from(field.energy()[at]);
        let norm = f64::from(moment(&field, 0)).hypot(f64::from(moment(&field, 1)));
        assert!(energy > 7.29, "{energy}");
        assert!(
            norm <= energy * (1.0 + f64::from(f32::EPSILON)),
            "{norm} > {energy}"
        );
        let tolerance = ConeTolerance::new(0.0, 2.0 * f64::from(f32::EPSILON)).expect("tolerance");
        field.check_invariants(tolerance).expect("admissible");

        let mut field = self::field();
        field.energy_mut()[at] = 4.0;
        set_moment(&mut field, 2, -4.0);
        applied(&mut field, &[material(2.0, &[(2, -1.0)])]);
        assert_eq!(field.energy()[at], 6.0);
        assert_eq!(moment(&field, 2), -6.0);
        field
            .check_invariants(ConeTolerance::EXACT)
            .expect("on the cone");
    }

    #[test]
    fn a_region_spreads_one_amount_over_its_cells_including_the_torus_seam() {
        let grid = FieldGrid::new(4, 4, 4.0, 4.0).expect("grid");
        for (center, radius, cells) in [
            ([2.0, 2.0], 1.0, [5, 6, 9, 10]),
            ([0.0, 0.0], 0.8, [0, 3, 12, 15]),
        ] {
            let mut field = FieldState::zeroed(grid, &BufferLimits::host()).expect("field");
            let brush = Intervention::InjectEnergyRegion {
                center,
                radius,
                amount: 8.0,
            };
            let (records, closure) = applied(&mut field, &[brush]);
            for (index, &value) in field.energy().iter().enumerate() {
                assert_eq!(value, if cells.contains(&index) { 2.0 } else { 0.0 });
            }
            assert_eq!(records[0].intervention, brush);
            assert_eq!(records[0].applied, 8.0);
            assert_eq!(closure.flow(Flow::CommandInjection), 8.0);
            field.check_invariants(ConeTolerance::EXACT).expect("cone");
        }
    }

    #[test]
    fn a_brush_amount_does_not_grow_when_the_grid_is_refined() {
        for (side, expected_cells) in [(4, 4), (8, 12)] {
            let grid = FieldGrid::new(side, side, 4.0, 4.0).expect("grid");
            let mut field = FieldState::zeroed(grid, &BufferLimits::host()).expect("field");
            let (records, closure) = applied(
                &mut field,
                &[Intervention::InjectEnergyRegion {
                    center: [2.0, 2.0],
                    radius: 1.0,
                    amount: 12.0,
                }],
            );
            assert_eq!(
                field.energy().iter().filter(|&&value| value > 0.0).count(),
                expected_cells
            );
            assert_eq!(total(&field), 12.0);
            assert_eq!(records[0].applied, 12.0);
            assert_eq!(closure.flow(Flow::CommandInjection), 12.0);
        }
    }

    #[test]
    fn a_subcell_region_targets_the_containing_cell() {
        let mut field = field();
        let (records, closure) = applied(
            &mut field,
            &[Intervention::InjectEnergyRegion {
                center: [1.25, 2.2],
                radius: 0.01,
                amount: 3.0,
            }],
        );
        assert_eq!(field.energy()[9], 3.0);
        assert_eq!(
            field.energy().iter().filter(|&&value| value != 0.0).count(),
            1
        );
        assert_eq!(records[0].applied, 3.0);
        assert_eq!(closure.flow(Flow::CommandInjection), 3.0);
    }

    #[test]
    fn region_material_uses_actual_cell_gains_and_keeps_trails_unchanged() {
        let grid = FieldGrid::new(4, 4, 4.0, 4.0).expect("grid");
        let mut field =
            FieldState::zeroed_dual_carrier(grid, &BufferLimits::host()).expect("field");
        for y in 0..4 {
            for x in 0..4 {
                field.set_trail_cell(x, y, 2.0, &[0.5; 8]).expect("trail");
            }
        }
        for index in [5, 6, 9, 10] {
            field.energy_mut()[index] = 1.0;
        }
        let mut direction = [0.0; MATERIAL_CHANNELS];
        direction[0] = -0.6;
        direction[25] = 0.8; // Outside Carrier 0; never write into the trail.
        let (records, closure) = applied(
            &mut field,
            &[Intervention::InjectMaterialRegion {
                center: [2.0, 2.0],
                radius: 1.0,
                amount: 0.4,
                direction,
            }],
        );
        let added = f64::from(1.1_f32.next_down()) - 1.0;
        for index in [5, 6, 9, 10] {
            assert_eq!(field.energy()[index], 1.1_f32.next_down());
            assert_eq!(
                field.moment(0).expect("moment")[index],
                (-0.6 * added) as f32
            );
        }
        for y in 0..4 {
            for x in 0..4 {
                assert_eq!(field.trail_cell(x, y), Some((2.0, [0.5; 8])));
            }
        }
        assert_eq!(records[0].applied, 4.0 * added);
        assert_eq!(closure.flow(Flow::CommandInjection), 4.0 * added);
        assert!(records[0].applied < 0.4);
        field
            .check_invariants(ConeTolerance::EXACT)
            .expect("both cones");
    }

    #[test]
    fn trail_regions_deposit_signed_packets_without_changing_carrier_zero() {
        let grid = FieldGrid::new(4, 4, 4.0, 4.0).expect("grid");
        let mut field =
            FieldState::zeroed_dual_carrier(grid, &BufferLimits::host()).expect("field");
        field.energy_mut().fill(17.0);
        field.moment_mut(0).expect("moment").fill(3.0);
        field.moment_mut(23).expect("moment").fill(-2.0);
        for y in 0..4 {
            for x in 0..4 {
                let mut moments = [0.0; TRAIL_CHANNELS];
                moments[4] = -0.0;
                moments[7] = -0.25;
                field.set_trail_cell(x, y, 1.0, &moments).expect("trail");
            }
        }
        let before = field.clone();
        let mut direction = [0.0; TRAIL_CHANNELS];
        direction[0] = 0.6;
        direction[7] = -0.8;
        let brush = Intervention::InjectTrailRegion {
            center: [0.0, 0.0],
            radius: 0.8,
            amount: 0.4,
            direction,
        };
        let (records, closure) = applied(&mut field, &[brush]);
        let delta = f64::from(1.1_f32.next_down()) - 1.0;
        for plane in 0..25 {
            assert_eq!(
                field.plane(plane),
                before.plane(plane),
                "Carrier-0 plane {plane}"
            );
        }
        for index in 0..16 {
            let selected = [0, 3, 12, 15].contains(&index);
            assert_eq!(
                field.trail_energy().expect("trail")[index],
                if selected { 1.1_f32.next_down() } else { 1.0 }
            );
            assert_eq!(
                field.trail_moment(0).expect("first trail channel")[index],
                if selected { (0.6 * delta) as f32 } else { 0.0 }
            );
            assert_eq!(
                field.trail_moment(7).expect("last trail channel")[index],
                if selected {
                    (-0.25 - 0.8 * delta) as f32
                } else {
                    -0.25
                }
            );
            assert_eq!(
                field.trail_moment(4).expect("untouched trail channel")[index].to_bits(),
                (-0.0_f32).to_bits()
            );
        }
        assert_eq!(records[0].intervention, brush);
        assert_eq!(records[0].applied, 4.0 * delta);
        assert_eq!(closure.flow(Flow::CommandInjection), 4.0 * delta);
        assert!(records[0].applied < brush.declared_energy());
        field
            .check_invariants(ConeTolerance::EXACT)
            .expect("both cones");
    }

    #[test]
    fn trail_region_energy_is_one_total_under_refinement_and_subcell_fallback() {
        for (side, expected_cells) in [(4, 4), (8, 12)] {
            let grid = FieldGrid::new(side, side, 4.0, 4.0).expect("grid");
            let mut field =
                FieldState::zeroed_dual_carrier(grid, &BufferLimits::host()).expect("field");
            let (records, closure) = applied(
                &mut field,
                &[Intervention::InjectTrailRegion {
                    center: [2.0, 2.0],
                    radius: 1.0,
                    amount: 12.0,
                    direction: [0.0; TRAIL_CHANNELS],
                }],
            );
            assert_eq!(
                field
                    .trail_energy()
                    .expect("trail")
                    .iter()
                    .filter(|&&value| value > 0.0)
                    .count(),
                expected_cells
            );
            assert!(field.energy().iter().all(|&value| value == 0.0));
            assert_eq!(total(&field), 12.0);
            assert_eq!(records[0].applied, 12.0);
            assert_eq!(closure.flow(Flow::CommandInjection), 12.0);
            field
                .check_invariants(ConeTolerance::EXACT)
                .expect("neutral trail");
        }

        let grid = FieldGrid::new(4, 4, 4.0, 4.0).expect("grid");
        let mut field =
            FieldState::zeroed_dual_carrier(grid, &BufferLimits::host()).expect("field");
        field.trail_energy_mut().expect("trail")[9] = 1.0;
        let mut direction = [0.0; TRAIL_CHANNELS];
        direction[7] = -1.0;
        let (records, closure) = applied(
            &mut field,
            &[Intervention::InjectTrailRegion {
                center: [1.25, 2.2],
                radius: 0.01,
                amount: f64::from(f32::EPSILON).next_down(),
                direction,
            }],
        );
        assert_eq!(field.trail_energy().expect("trail")[9], 1.0);
        assert_eq!(
            records[0].applied, 0.0,
            "a sub-quantum request cannot round up"
        );
        assert_eq!(closure.flow(Flow::CommandInjection), 0.0);
        assert!(
            field
                .trail_moment(7)
                .expect("trail moment")
                .iter()
                .all(|&value| value == 0.0)
        );

        let (records, closure) = applied(
            &mut field,
            &[Intervention::InjectTrailRegion {
                center: [1.25, 2.2],
                radius: 0.01,
                amount: 3.0,
                direction,
            }],
        );
        assert_eq!(field.trail_energy().expect("trail")[9], 4.0);
        assert_eq!(field.trail_moment(7).expect("trail moment")[9], -3.0);
        assert_eq!(records[0].applied, 3.0);
        assert_eq!(closure.flow(Flow::CommandInjection), 3.0);
        assert!(field.energy().iter().all(|&value| value == 0.0));
    }

    fn removal_field() -> FieldState {
        let grid = FieldGrid::new(4, 4, 4.0, 4.0).expect("grid");
        let mut field =
            FieldState::zeroed_dual_carrier(grid, &BufferLimits::host()).expect("field");
        field.energy_mut().fill(8.0);
        field.moment_mut(0).expect("nutrient moment").fill(3.0);
        field.moment_mut(5).expect("signed zero").fill(-0.0);
        field.moment_mut(23).expect("nutrient moment").fill(-4.0);
        field.trail_energy_mut().expect("trail").fill(4.0);
        field.trail_moment_mut(0).expect("trail moment").fill(1.0);
        field.trail_moment_mut(4).expect("signed zero").fill(-0.0);
        field.trail_moment_mut(7).expect("trail moment").fill(-2.0);
        field
    }

    #[test]
    fn field_removal_scales_only_its_carrier_and_records_actual_energy() {
        for (carrier, selected_planes, removed) in [
            (FieldCarrier::Nutrient, 0..25, 8.0),
            (FieldCarrier::Trail, 25..34, 4.0),
        ] {
            let mut field = removal_field();
            let before = field.clone();
            let command = Intervention::RemoveFieldRegion {
                center: [0.0, 0.0],
                radius: 0.8,
                fraction: 0.25,
                carrier,
            };
            let (records, closure) = applied(&mut field, &[command]);
            for plane in 0..34 {
                for index in 0..16 {
                    let expected =
                        if selected_planes.contains(&plane) && [0, 3, 12, 15].contains(&index) {
                            // Hand-set quarter-removal oracle, independent of
                            // the production cell scaler and disk visitor.
                            match plane {
                                0 => 6.0_f32,
                                1 => 2.25,
                                6 | 30 => -0.0,
                                24 => -3.0,
                                25 => 3.0,
                                26 => 0.75,
                                33 => -1.5,
                                _ => 0.0,
                            }
                        } else {
                            before.plane(plane).expect("plane")[index]
                        };
                    assert_eq!(
                        field.plane(plane).expect("plane")[index].to_bits(),
                        expected.to_bits(),
                        "{carrier:?} plane {plane} cell {index}"
                    );
                }
            }
            assert_eq!(records[0].intervention, command);
            assert_eq!(records[0].applied, removed);
            assert_eq!(records[0].removed, 0);
            assert_eq!(records[0].introduced, 0);
            assert_eq!(closure.flow(Flow::CommandRemoval), removed);
            assert_eq!(closure.flow(Flow::CommandInjection), 0.0);
            assert_eq!(total(&before) - total(&field), removed);
            field
                .check_invariants(ConeTolerance::EXACT)
                .expect("both cones");
        }
    }

    #[test]
    fn field_removal_zero_tiny_and_full_fractions_preserve_their_exact_limits() {
        for carrier in [FieldCarrier::Nutrient, FieldCarrier::Trail] {
            let mut field = removal_field();
            let before = field.clone();
            let command = |fraction| Intervention::RemoveFieldRegion {
                center: [1.25, 2.2],
                radius: 0.01,
                fraction,
                carrier,
            };
            for fraction in [0.0, -0.0, f64::MIN_POSITIVE] {
                let (records, closure) = applied(&mut field, &[command(fraction)]);
                for plane in 0..34 {
                    assert_eq!(
                        field
                            .plane(plane)
                            .expect("plane")
                            .iter()
                            .map(|x| x.to_bits())
                            .collect::<Vec<_>>(),
                        before
                            .plane(plane)
                            .expect("plane")
                            .iter()
                            .map(|x| x.to_bits())
                            .collect::<Vec<_>>()
                    );
                }
                assert_eq!(records[0].applied, 0.0);
                assert_eq!(closure.flow(Flow::CommandRemoval), 0.0);
            }
            let (records, closure) = applied(&mut field, &[command(1.0)]);
            let (selected_planes, removed) = match carrier {
                FieldCarrier::Nutrient => (0..25, 8.0),
                FieldCarrier::Trail => (25..34, 4.0),
            };
            for plane in 0..34 {
                for index in 0..16 {
                    let expected = if selected_planes.contains(&plane) && index == 9 {
                        0.0_f32
                    } else {
                        before.plane(plane).expect("plane")[index]
                    };
                    assert_eq!(
                        field.plane(plane).expect("plane")[index].to_bits(),
                        expected.to_bits()
                    );
                }
            }
            assert_eq!(records[0].applied, removed);
            assert_eq!(closure.flow(Flow::CommandRemoval), removed);
            field
                .check_invariants(ConeTolerance::EXACT)
                .expect("erased cell");
        }
    }

    #[test]
    fn field_removal_rounding_and_sealed_order_are_visible_in_the_ledger() {
        let mut field = removal_field();
        let erase = Intervention::RemoveFieldRegion {
            center: [1.5, 2.5],
            radius: 0.1,
            fraction: 0.1,
            carrier: FieldCarrier::Nutrient,
        };
        let (records, closure) = applied(&mut field, &[erase]);
        let actual = 8.0 - f64::from(7.2_f32);
        assert_eq!(records[0].applied, actual);
        assert_eq!(closure.flow(Flow::CommandRemoval), actual);
        assert_ne!(
            actual, 0.8,
            "report stored energy, not requested fraction times energy"
        );

        for (injection_first, expected_energy, expected_removed) in
            [(true, 0.0, 10.0), (false, 2.0, 8.0)]
        {
            let mut field = removal_field();
            let erase = Intervention::RemoveFieldRegion {
                center: [1.5, 2.5],
                radius: 0.1,
                fraction: 1.0,
                carrier: FieldCarrier::Nutrient,
            };
            let inject = Intervention::InjectEnergy {
                cell: [1, 2],
                amount: 2.0,
            };
            let commands = if injection_first {
                [inject, erase]
            } else {
                [erase, inject]
            };
            let (records, closure) = applied(&mut field, &commands);
            assert_eq!(field.energy()[9], expected_energy);
            assert_eq!(field.moment(0).expect("moment")[9], 0.0);
            assert_eq!(records[0].intervention, commands[0]);
            assert_eq!(records[1].intervention, commands[1]);
            assert_eq!(closure.flow(Flow::CommandInjection), 2.0);
            assert_eq!(closure.flow(Flow::CommandRemoval), expected_removed);
        }
    }

    #[test]
    fn injection_cannot_round_a_request_up_to_the_next_cell_quantum() {
        let mut field = field();
        let at = index(&field);
        field.energy_mut()[at] = 1.0;
        let requested = f64::from(f32::EPSILON).next_down();
        // Nearest F64 addition rounds this to the next F32 value. The
        // declared packet is smaller than that quantum, so nothing is paid.
        assert_eq!((1.0 + requested) as f32, 1.0_f32.next_up());
        let (records, closure) = applied(&mut field, &[material(requested, &[(0, 1.0)])]);
        assert_eq!(field.energy()[at], 1.0);
        assert_eq!(records[0].applied, 0.0);
        assert_eq!(closure.flow(Flow::CommandInjection), 0.0);
    }

    #[test]
    fn nonexact_region_shares_never_exceed_the_declared_total() {
        let grid = FieldGrid::new(13, 11, 13.0, 11.0).expect("grid");
        for amount in [f64::from_bits(1), 1e-30, 1e-7, 0.1, 1.0, 17.3, 1e10] {
            for initial in [0.0_f32, 1.0, 10_000.0] {
                let mut field = FieldState::zeroed(grid, &BufferLimits::host()).expect("field");
                field.energy_mut().fill(initial);
                let added =
                    inject_region(&mut field, [0.0, 1.0], 5.0, amount, None).expect("region");
                let observed: f64 = field
                    .energy()
                    .iter()
                    .map(|&value| f64::from(value) - f64::from(initial))
                    .sum();
                assert_eq!(added, observed, "amount={amount:?}, initial={initial:?}");
                assert!(added <= amount, "{added:e} exceeds {amount:e}");
                assert!(field.energy().iter().all(|&value| value >= initial));
            }
        }
    }
}
