//! A temporary measurement region (plan §14.3): what one disk of the
//! committed world holds, read between ticks for the Studio's measuring
//! tool.
//!
//! [`World::measure_region`](crate::World::measure_region) reads the disk
//! a removal of the same centre and radius would take
//! ([`Intervention::RemoveOrganisms`]), refused as that removal would be:
//!
//! - The organisms whose minimum-image distance from the centre is at most
//!   the radius, by the removal's own test ([`Intervention::removes_at`]).
//!   Their committed energies are summed in identity order, as the removal
//!   sums them, so a removal applied alone at this boundary removes exactly
//!   [`RegionMeasurement::organisms`], holding exactly
//!   [`RegionMeasurement::organism_energy`], bit for bit.
//! - The field cells whose centres lie in the disk, by the same distance
//!   test, and their committed energies summed in cell-index order. A cell
//!   counts whole or not at all, so the cells' area approximates the
//!   disk's only to within the cells along its edge.
//!
//! It reads the population and the disk's field energy, copies no genome,
//! and changes nothing: the world's digest is the
//! same after it. Its cost grows with the population and the grid, not
//! with the genome bank.

use flife_core::CoreError;
use flife_core::clock::Tick;
use flife_core::ids::LineageId;
use flife_field::{CarrierEnergy, FieldGrid, FieldState};

use crate::intervention::Intervention;
use crate::lifecycle::Disposition;
use crate::population::Population;

/// What one disk of the committed world holds (plan §14.3's temporary
/// measurement region).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RegionMeasurement {
    /// The committed tick measured.
    pub tick: Tick,
    /// The disk's centre: a world position.
    pub center: [f64; 2],
    /// Its radius in world units.
    pub radius: f64,
    /// Live organisms in the disk: those a removal of it would take.
    pub organisms: u64,
    /// Their committed energies, summed in identity order.
    pub organism_energy: f64,
    /// Distinct founder lineages among them.
    pub lineages: u64,
    /// Field cells whose centres lie in the disk.
    pub cells: u64,
    /// Those cells' committed energies, summed in cell-index order with
    /// nutrient then trail at each cell, preserving the original total.
    pub field_energy: f64,
    /// Each carrier's holdings over those cells, summed separately in
    /// cell-index order. Their sum may round differently from `field_energy`.
    pub carrier_energy: CarrierEnergy,
}

/// Whether cell `(x, y)`'s centre lies within `radius` of `center` by the
/// minimum-image distance, the circle included: the cell rule a measurement
/// and a crop ([`crate::World::cropped`]) share.
pub(crate) fn cell_in_disk(
    grid: &FieldGrid,
    center: [f64; 2],
    radius: f64,
    x: u32,
    y: u32,
) -> Result<bool, CoreError> {
    let at = [
        (f64::from(x) + 0.5) * grid.cell_width(),
        (f64::from(y) + 0.5) * grid.cell_height(),
    ];
    let [dx, dy] = grid.displacement(center, at)?;
    Ok(crate::intervention::within_radius(dx, dy, radius))
}

/// Visit cell centres inside a periodic disk in canonical cell order. Project
/// onto each axis first so a local brush only tests the bounding box in 2D.
/// A seam-crossing x projection has two runs in index order. Neither the
/// projection nor the visit needs storage proportional to the grid.
pub(crate) fn visit_disk_cells(
    grid: &FieldGrid,
    center: [f64; 2],
    radius: f64,
    mut visit: impl FnMut(u32, u32) -> Result<(), CoreError>,
) -> Result<(), CoreError> {
    use crate::intervention::within_radius;
    use flife_field::grid::minimum_image;

    let mut columns = [0..0, 0..0];
    let mut run = 0;
    for x in 0..grid.cells_x() {
        let at = (f64::from(x) + 0.5) * grid.cell_width();
        let dx = minimum_image(center[0], at, grid.world_width())?;
        if within_radius(dx, 0.0, radius) {
            if !columns[0].is_empty() && x > columns[0].end {
                run = 1;
            }
            if columns[run].is_empty() {
                columns[run].start = x;
            }
            columns[run].end = x + 1;
        }
    }
    for y in 0..grid.cells_y() {
        let at = (f64::from(y) + 0.5) * grid.cell_height();
        let dy = minimum_image(center[1], at, grid.world_height())?;
        if !within_radius(0.0, dy, radius) {
            continue;
        }
        for x in columns.iter().cloned().flatten() {
            let at = (f64::from(x) + 0.5) * grid.cell_width();
            let dx = minimum_image(center[0], at, grid.world_width())?;
            if within_radius(dx, dy, radius) {
                visit(x, y)?;
            }
        }
    }
    Ok(())
}

/// Measure the disk of `radius` about `center` in the committed world at
/// `tick`: `population` and `field` on `grid`.
pub(crate) fn measure(
    tick: Tick,
    grid: &FieldGrid,
    population: &Population,
    field: &FieldState,
    center: [f64; 2],
    radius: f64,
) -> Result<RegionMeasurement, CoreError> {
    let disk = Intervention::RemoveOrganisms {
        center,
        radius,
        disposition: Disposition::Remove,
    };
    disk.check(grid).map_err(|error| match error {
        CoreError::NumericalInvalid { quantity, detail } => CoreError::NumericalInvalid {
            quantity: match quantity {
                "removal centre" => "measurement centre",
                "removal radius" => "measurement radius",
                other => other,
            },
            detail,
        },
        other => other,
    })?;

    let mut organisms = 0_u64;
    let mut organism_energy = 0.0;
    for organism in population.iter_render_rows_range(0..population.len()) {
        if disk.removes_at(grid, organism.position)? {
            organisms += 1;
            organism_energy += organism.energy;
        }
    }
    let lineages = distinct_lineages(grid, population, &disk, organisms)?;

    let energy = field.energy();
    let trail_energy = field.trail_energy();
    let mut cells = 0_u64;
    let mut field_energy = 0.0;
    let mut carrier_energy = CarrierEnergy {
        nutrient: 0.0,
        trail: trail_energy.map(|_| 0.0),
    };
    visit_disk_cells(grid, center, radius, |x, y| {
        let index = grid
            .cell_index(x, y)
            .ok_or_else(|| CoreError::StateConflict {
                operation: "measure region",
                detail: format!("cell ({x}, {y}) is outside the grid"),
            })?;
        let value = energy.get(index).ok_or_else(|| CoreError::StateConflict {
            operation: "measure region",
            detail: format!("the field holds no energy for cell ({x}, {y})"),
        })?;
        cells += 1;
        field_energy += f64::from(*value);
        carrier_energy.nutrient += f64::from(*value);
        if let (Some(trail), Some(total)) = (
            trail_energy.and_then(|plane| plane.get(index)),
            carrier_energy.trail.as_mut(),
        ) {
            field_energy += f64::from(*trail);
            *total += f64::from(*trail);
        }
        Ok(())
    })?;

    Ok(RegionMeasurement {
        tick,
        center,
        radius,
        organisms,
        organism_energy,
        lineages,
        cells,
        field_energy,
        carrier_energy,
    })
}

/// The distinct founder lineages of the `count` organisms `disk` takes.
fn distinct_lineages(
    grid: &FieldGrid,
    population: &Population,
    disk: &Intervention,
    count: u64,
) -> Result<u64, CoreError> {
    let refused = || CoreError::AllocationFailed {
        buffer: "measured lineages",
        bytes: count.saturating_mul(size_of::<LineageId>() as u64),
    };
    let mut lineages: Vec<LineageId> = Vec::new();
    lineages
        .try_reserve_exact(usize::try_from(count).map_err(|_| refused())?)
        .map_err(|_| refused())?;
    for organism in population.iter_render_rows_range(0..population.len()) {
        if disk.removes_at(grid, organism.position)? {
            lineages.push(organism.lineage);
        }
    }
    lineages.sort_unstable();
    lineages.dedup();
    Ok(u64::try_from(lineages.len()).unwrap_or(u64::MAX))
}

#[cfg(test)]
mod tests {
    use super::{cell_in_disk, measure, visit_disk_cells};
    use crate::population::{Arrangement, Population};
    use flife_core::Tick;
    use flife_field::{BufferLimits, CarrierEnergy, FieldGrid, FieldState};

    #[test]
    fn carrier_breakdown_preserves_the_interleaved_region_total() {
        let grid = FieldGrid::new(4, 4, 4.0, 4.0).expect("grid");
        let population = Population::new(Arrangement::Compact, 0).expect("empty population");
        let mut field =
            FieldState::zeroed_dual_carrier(grid, &BufferLimits::host()).expect("field");
        field.energy_mut()[0] = f32::from_bits(0x5a80_0000); // 2^54 exactly.
        field.trail_energy_mut().expect("trail")[..2].copy_from_slice(&[2.0, 2.0]);
        let before = field.clone();
        let measured = measure(Tick::new(0), &grid, &population, &field, [0.5, 0.5], 1.0)
            .expect("measurement");
        assert_eq!(measured.cells, 5);
        assert_eq!(
            measured.carrier_energy,
            CarrierEnergy {
                nutrient: 18_014_398_509_481_984.0,
                trail: Some(4.0),
            }
        );
        // Each trail contribution rounds away when interleaved with the
        // large nutrient cell; summing the trail separately retains it.
        assert_eq!(measured.field_energy, 18_014_398_509_481_984.0);
        assert_eq!(measured.carrier_energy.total(), 18_014_398_509_481_988.0);
        assert_eq!(field, before);
    }

    #[test]
    fn bounded_disk_visits_match_a_full_scan_in_cell_order() {
        for scale in [1.0, 1.0e-200, 1.0e180] {
            let grid = FieldGrid::new(31, 16, 31.0 * scale, 24.0 * scale).expect("grid");
            for (x, y) in [(0.0, 0.0), (0.5, 0.75), (30.9, 23.9), (17.5, 6.75)] {
                let center = [x * scale, y * scale];
                for r in [0.01, 0.5, 1.0, 3.0, 12.0] {
                    let radius = r * scale;
                    let mut expected = Vec::new();
                    for y in 0..grid.cells_y() {
                        for x in 0..grid.cells_x() {
                            if cell_in_disk(&grid, center, radius, x, y).expect("distance") {
                                expected.push((x, y));
                            }
                        }
                    }
                    let mut actual = Vec::new();
                    visit_disk_cells(&grid, center, radius, |x, y| {
                        actual.push((x, y));
                        Ok(())
                    })
                    .expect("visit");
                    assert_eq!(actual, expected);
                }
            }
        }
    }
}
