//! Transplants (FL-042; plan §14.5): a local package grafted into a host
//! world as it is founded.
//!
//! [`World::graft`] takes a package's world (a [`World::cropped`] disk) and
//! puts its matter into a host at tick zero, before anything has been
//! published, so that everything the host then holds is its founding
//! endowment and no flow is needed to account for it:
//!
//! - The disk moves by a whole number of cells, `offset`, so cells map to
//!   cells. Each field cell whose centre lies in the package's disk, and
//!   each of its organisms, is placed at the host's disk centre plus its
//!   minimum-image displacement from the package's centre, wrapped on the
//!   host's torus. A host may be another size than the source world.
//! - The host cells those cells land on are replaced, every plane. The
//!   host's organisms in the host's disk are displaced: they are not in the
//!   grafted world.
//! - The package's organisms enter after the host's founders, in their
//!   identity order, each with the host's next organism and genome
//!   identities. They are founders: no parent, generation zero, born at
//!   tick zero, with an invalid held output, their stable phase and the
//!   founders' cooldown deadline. They keep their velocity, energy,
//!   genome topology, traits and parameters, and their kinship: the
//!   package's organisms of one lineage form one new lineage, named by its
//!   first member's new identity.
//! - Every genome, the host survivors' and the newcomers', is rebuilt in a
//!   fresh quota and sealed again under the host's limits, so a package
//!   organism whose traits or parameters the host's configuration does not
//!   allow refuses the graft.
//! - The ledger opens afresh at the grafted world's holdings.
//!
//! [`World::graft_with_contents`] can instead transfer only organisms or
//! only field. The unselected host component is untouched. This separates
//! the contribution of an evolved population from its local environment.
//!
//! A graft is all or none: refused, it leaves the host as it was. It makes
//! the selected replacement parts before releasing the host's parts;
//! [`World::graft_bytes_with_contents`] bounds that temporary allocation.

use flife_core::clock::{Tick, stable_phase};
use flife_core::ids::{Generation, LineageId, ResourceEpoch};
use flife_core::memory::{bytes_for, total};
use flife_core::{CoreError, EnergyLedger, Holdings};
use flife_field::{BufferLimits, FieldPair};
use flife_genome::GenomeQuota;

use super::crop::reseal;
use super::{World, organism_total};
use crate::emission::INITIAL_SECRETORY_READINESS;
use crate::intervention::Intervention;
use crate::lifecycle::Disposition;
use crate::measure::cell_in_disk;
use crate::population::{Entrant, HeldOutput, Organism, Population};

fn refuse(detail: impl Into<String>) -> CoreError {
    CoreError::StateConflict {
        operation: "graft package",
        detail: detail.into(),
    }
}

/// Which parts of a local package replace the host's disk.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub enum GraftContents {
    /// Transfer the organisms and every field carrier and vascular edge.
    #[default]
    Whole,
    /// Transfer organisms, preserving the host's complete field.
    Organisms,
    /// Transfer the field, preserving the host's population and genomes.
    Field,
}

impl GraftContents {
    /// Stable name used by transplant options and provenance.
    #[must_use]
    pub const fn name(self) -> &'static str {
        match self {
            Self::Whole => "whole",
            Self::Organisms => "organisms",
            Self::Field => "field",
        }
    }

    const fn organisms(self) -> bool {
        matches!(self, Self::Whole | Self::Organisms)
    }

    const fn field(self) -> bool {
        matches!(self, Self::Whole | Self::Field)
    }
}

/// What a graft did.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Graft {
    /// The disk's centre in the host.
    pub center: [f64; 2],
    /// Its radius in world units.
    pub radius: f64,
    /// Whole cells the disk moved by, in x and y.
    pub offset: [i64; 2],
    /// Host cells replaced.
    pub cells: u64,
    /// The energy they held.
    pub displaced_field: f64,
    /// Host organisms displaced.
    pub displaced_organisms: u64,
    /// Their energy.
    pub displaced_organism_energy: f64,
    /// Organisms grafted.
    pub organisms: u64,
    /// The new lineages they form.
    pub lineages: u64,
    /// The host's holdings before the graft.
    pub before: Holdings,
    /// The selected package components' endowment; unselected energy is zero.
    pub endowment: Holdings,
    /// The grafted world's.
    pub after: Holdings,
}

impl World {
    /// The most a [`World::graft`] of `package` into this world holds beside
    /// the two worlds while it runs (FL-043). The graft is all or none, so
    /// it makes the grafted world's parts before it releases this world's:
    /// a field pair of this grid; a population of this configuration, at
    /// most its bound; the genomes it rebuilds, at most this world's
    /// parameters and the package's; and reserved entrant and lineage
    /// lists for both populations.
    #[must_use]
    pub fn graft_bytes(&self, package: &Self) -> u64 {
        self.graft_bytes_with_contents(package, GraftContents::Whole)
    }

    /// Temporary allocation for the selected replacement parts. Field
    /// transfers hold a field pair and one landing byte per host cell.
    /// Organism transfers hold the rebuilt population, genome quota and
    /// entrants. An unselected component contributes no temporary storage.
    #[must_use]
    pub fn graft_bytes_with_contents(&self, package: &Self, contents: GraftContents) -> u64 {
        let organisms = self
            .population
            .len()
            .saturating_add(package.population.len());
        let field = if contents.field() {
            total([self.field.allocated_bytes(), self.rules.grid.cell_count()])
        } else {
            0
        };
        let population = if contents.organisms() {
            total([
                self.population.bound_bytes(self.rules.catalog.len()),
                self.quota.allocated_bytes(),
                package.quota.allocated_bytes(),
                bytes_for::<Entrant>(organisms),
                bytes_for::<(LineageId, Option<LineageId>)>(package.population.len()),
            ])
        } else {
            0
        };
        total([field, population])
    }

    /// Graft `package`, a crop of the disk of `radius` about `center`, into
    /// this founding world, moved by `offset` whole cells. The package's
    /// cells replace the host's under them, every plane; the host's
    /// organisms in the disk are displaced; the package's enter as founders
    /// with the host's next identities, kin kept as kin, every genome
    /// sealed again under the host's limits; the ledger reopens at the
    /// grafted holdings. It is all or none.
    ///
    /// # Errors
    /// [`CoreError::StateConflict`] when this world is not a founding world
    /// (a tick published, a fault, a trace), the two do not share their cell
    /// size, topology catalog and parameter type, `package` holds an
    /// organism or a field value outside its disk, or two of its cells land
    /// on one host cell; [`CoreError::NumericalInvalid`] for a disk a
    /// measurement of either world refuses, or a package organism whose
    /// traits or parameters the host's limits refuse;
    /// [`CoreError::BudgetExhausted`] when the host's population or genome
    /// quota cannot take the grafted organisms; and the identity
    /// allocators' and phase's errors.
    pub fn graft(
        &mut self,
        package: &Self,
        center: [f64; 2],
        radius: f64,
        offset: [i64; 2],
    ) -> Result<Graft, CoreError> {
        self.graft_with_contents(package, center, radius, offset, GraftContents::Whole)
    }

    /// Graft only `contents` from the package. `Whole` is exactly [`Self::graft`].
    /// `Organisms` leaves every host field plane and vascular edge in place;
    /// `Field` leaves every host organism, genome and identity allocator in
    /// place. Compatibility and crop containment apply to the selected parts.
    /// The offset is measured in host cells, including organism-only grafts.
    ///
    /// # Errors
    /// The same founding, geometry, allocation and selected-component errors
    /// as [`Self::graft`]. Field-only grafts do not need matching controller
    /// ABIs, heritable traits or genome quotas; organism-only grafts do not
    /// need matching cell sizes or vascular layouts.
    #[allow(
        clippy::too_many_lines,
        reason = "one all-or-none transaction: checks, field, organisms, ledger"
    )]
    pub fn graft_with_contents(
        &mut self,
        package: &Self,
        center: [f64; 2],
        radius: f64,
        offset: [i64; 2],
        contents: GraftContents,
    ) -> Result<Graft, CoreError> {
        if self.tick != Tick::new(0)
            || self.epoch != ResourceEpoch::new(0)
            || self.events != 0
            || self.fault.is_some()
            || self.ancestry.is_some()
        {
            return Err(refuse(
                "only a founding world takes a graft: nothing published, no fault, no trace",
            ));
        }
        let (host, source) = (self.rules.grid, package.rules.grid);
        if contents.field()
            && [host.cell_width(), host.cell_height()].map(f64::to_bits)
                != [source.cell_width(), source.cell_height()].map(f64::to_bits)
        {
            return Err(refuse(format!(
                "the package's cells are {} × {}, the host's {} × {}",
                source.cell_width(),
                source.cell_height(),
                host.cell_width(),
                host.cell_height()
            )));
        }
        if contents.organisms()
            && (self.rules.catalog != package.rules.catalog
                || self.quota.dtype() != package.quota.dtype())
        {
            return Err(refuse(
                "the package's genomes are of another topology catalog or parameter type",
            ));
        }
        if contents.organisms() && self.rules.v2.abi() != package.rules.v2.abi() {
            return Err(refuse(format!(
                "the package's controller/field ABI ({:?}) does not match the host ({:?})",
                package.rules.v2.abi(),
                self.rules.v2.abi(),
            )));
        }
        if contents.organisms()
            && (self.rules.limits.polarity_enabled() != package.rules.limits.polarity_enabled()
                || self.rules.limits.cadherin_enabled() != package.rules.limits.cadherin_enabled())
        {
            return Err(refuse(format!(
                "the package's v2 heritable traits (polarity={}, cadherin={}) do not match the host (polarity={}, cadherin={})",
                package.rules.limits.polarity_enabled(),
                package.rules.limits.cadherin_enabled(),
                self.rules.limits.polarity_enabled(),
                self.rules.limits.cadherin_enabled(),
            )));
        }
        if contents.field()
            && (self.field.current().planes() != package.field.current().planes()
                || self.field.current().has_vascular() != package.field.current().has_vascular())
        {
            return Err(refuse(format!(
                "the package's field ({} planes, vascular={}) does not match the host ({} planes, vascular={})",
                package.field.current().planes(),
                package.field.current().has_vascular(),
                self.field.current().planes(),
                self.field.current().has_vascular(),
            )));
        }
        let disk = Intervention::RemoveOrganisms {
            center,
            radius,
            disposition: Disposition::Remove,
        };
        if contents.organisms() {
            package.measure_region(center, radius)?;
        } else {
            disk.check(&source)?;
        }
        let target = host.wrap_position([
            center[0] + offset[0] as f64 * host.cell_width(),
            center[1] + offset[1] as f64 * host.cell_height(),
        ])?;
        let host_disk = Intervention::RemoveOrganisms {
            center: target,
            radius,
            disposition: Disposition::Remove,
        };
        let measured = if contents.organisms() {
            Some(self.measure_region(target, radius)?)
        } else {
            host_disk.check(&host)?;
            None
        };

        // Selected package organisms must belong to the declared crop.
        if contents.organisms() {
            for organism in package.population.iter() {
                if !disk.removes_at(&source, organism.position)? {
                    return Err(refuse(format!(
                        "{} lies outside the package's disk",
                        organism.id
                    )));
                }
            }
        }

        // The field: each package cell in the disk to its host cell.
        let mut cells = 0;
        let mut displaced_field = 0.0;
        let field = if contents.field() {
            let limits = BufferLimits::host();
            let mut field =
                FieldPair::zeroed_with_planes(host, self.field.current().planes(), &limits)?;
            if let Some(vascular) = self.rules.v2.vascular() {
                field.enable_vascular(vascular.initial_conductance(), &limits)?;
            }
            field.current_mut().copy_from(self.field.current())?;
            let cell_count =
                usize::try_from(host.cell_count()).map_err(|_| CoreError::Overflow {
                    quantity: "graft landing cells",
                })?;
            let mut landed = Vec::new();
            landed
                .try_reserve_exact(cell_count)
                .map_err(|_| CoreError::AllocationFailed {
                    buffer: "graft landing cells",
                    bytes: host.cell_count(),
                })?;
            landed.resize(cell_count, 0_u8);
            let pkg_field = package.field.current();
            for y in 0..source.cells_y() {
                for x in 0..source.cells_x() {
                    let cell = pkg_field
                        .cell(x, y)
                        .ok_or_else(|| refuse(format!("the package holds no cell ({x}, {y})")))?;
                    let trail = pkg_field.trail_cell(x, y);
                    if !cell_in_disk(&source, center, radius, x, y)? {
                        let trail_nonzero = trail.is_some_and(|(e1, m1)| {
                            e1 != 0.0 || m1.iter().any(|value| *value != 0.0)
                        });
                        if cell.energy != 0.0
                            || cell.moments.iter().any(|value| *value != 0.0)
                            || trail_nonzero
                        {
                            return Err(refuse(format!(
                                "the package's cell ({x}, {y}) lies outside its disk and is not empty"
                            )));
                        }
                        continue;
                    }
                    let at = [
                        (f64::from(x) + 0.5) * source.cell_width(),
                        (f64::from(y) + 0.5) * source.cell_height(),
                    ];
                    let [dx, dy] = source.displacement(center, at)?;
                    let [hx, hy] = host.wrap_position([target[0] + dx, target[1] + dy])?;
                    let (hx, hy) = (
                        (hx / host.cell_width()).floor() as i64,
                        (hy / host.cell_height()).floor() as i64,
                    );
                    let (hx, hy) = host.wrap_cell(hx, hy);
                    let landing = host
                        .cell_index(hx, hy)
                        .and_then(|index| landed.get_mut(index))
                        .ok_or_else(|| refuse(format!("the host holds no cell ({hx}, {hy})")))?;
                    if *landing != 0 {
                        return Err(refuse(format!(
                            "two of the package's cells land on the host's cell ({hx}, {hy})"
                        )));
                    }
                    *landing = 1;
                    cells += 1;
                    let replaced = field
                        .current()
                        .cell(hx, hy)
                        .ok_or_else(|| refuse(format!("the host holds no cell ({hx}, {hy})")))?;
                    displaced_field += f64::from(replaced.energy);
                    if let Some((replaced_e1, _)) = field.current().trail_cell(hx, hy) {
                        displaced_field += f64::from(replaced_e1);
                    }
                    field
                        .current_mut()
                        .set_cell(hx, hy, &cell)
                        .ok_or_else(|| refuse(format!("the host holds no cell ({hx}, {hy})")))?;
                    if let Some((e1, m1)) = trail {
                        field
                            .current_mut()
                            .set_trail_cell(hx, hy, e1, &m1)
                            .ok_or_else(|| {
                                refuse(format!("the host holds no trail cell ({hx}, {hy})"))
                            })?;
                    }
                    if let (
                        Some((src_gx, src_gy)),
                        Some((dst_gx, dst_gy)),
                        Some(src_idx),
                        Some(dst_idx),
                    ) = (
                        pkg_field.vascular_edges(),
                        field.current_mut().vascular_edges_mut(),
                        source.cell_index(x, y),
                        host.cell_index(hx, hy),
                    ) {
                        if let (Some(&vx), Some(slot_x)) =
                            (src_gx.get(src_idx), dst_gx.get_mut(dst_idx))
                        {
                            *slot_x = vx;
                        }
                        if let (Some(&vy), Some(slot_y)) =
                            (src_gy.get(src_idx), dst_gy.get_mut(dst_idx))
                        {
                            *slot_y = vy;
                        }
                    }
                }
            }

            Some(field)
        } else {
            None
        };

        // The organisms: the host's outside the disk, then the package's.
        let replacement = if contents.organisms() {
            let mut quota = GenomeQuota::from_config(&self.config)?;
            let mut identities = self.identities.clone();
            let mut entrants = Vec::new();
            let entrant_count = self
                .population
                .len()
                .checked_add(package.population.len())
                .ok_or(CoreError::Overflow {
                    quantity: "grafted organisms",
                })?;
            entrants
                .try_reserve_exact(entrant_count)
                .map_err(|_| CoreError::AllocationFailed {
                    buffer: "grafted organisms",
                    bytes: bytes_for::<Entrant>(entrant_count),
                })?;
            let mut lineages: Vec<(LineageId, Option<LineageId>)> = Vec::new();
            lineages
                .try_reserve_exact(package.population.len())
                .map_err(|_| CoreError::AllocationFailed {
                    buffer: "grafted lineages",
                    bytes: bytes_for::<(LineageId, Option<LineageId>)>(package.population.len()),
                })?;
            lineages.extend(
                package
                    .population
                    .iter()
                    .map(|organism| (organism.lineage, None)),
            );
            lineages.sort_unstable_by_key(|&(source, _)| source);
            lineages.dedup_by_key(|entry| entry.0);
            let cooldown_deadline =
                Tick::new(0).checked_add(self.config.report().cooldown_ticks)?;
            let built = (|| {
                for (organism, genome) in self.population.iter_with_genomes() {
                    if host_disk.removes_at(&host, organism.position)? {
                        continue;
                    }
                    let genome =
                        genome.ok_or_else(|| refuse(format!("{} has no genome", organism.id)))?;
                    let genome = reseal(
                        &mut quota,
                        &self.rules,
                        genome,
                        genome.id(),
                        genome.parent(),
                    )?;
                    entrants.push(Entrant { organism, genome });
                }
                for (organism, genome) in package.population.iter_with_genomes() {
                    let genome =
                        genome.ok_or_else(|| refuse(format!("{} has no genome", organism.id)))?;
                    let id = identities.organisms.issue()?;
                    let genome_id = identities.genomes.issue()?;
                    let genome = reseal(&mut quota, &self.rules, genome, genome_id, None)?;
                    let lineage_index = lineages
                        .binary_search_by_key(&organism.lineage, |&(source, _)| source)
                        .map_err(|_| refuse(format!("{} has no package lineage", organism.id)))?;
                    let lineage = *lineages
                        .get_mut(lineage_index)
                        .ok_or_else(|| refuse(format!("{} has no package lineage", organism.id)))?
                        .1
                        .get_or_insert_with(|| LineageId::new(id.get()));
                    let [dx, dy] = source.displacement(center, organism.position)?;
                    entrants.push(Entrant {
                        organism: Organism {
                            id,
                            genome: genome_id,
                            parent: None,
                            lineage,
                            generation: Generation::FOUNDER,
                            birth_tick: Tick::new(0),
                            position: host.wrap_position([target[0] + dx, target[1] + dy])?,
                            velocity: organism.velocity,
                            energy: organism.energy,
                            energy_change_rate: 0.0,
                            held: HeldOutput::INVALID,
                            phase: stable_phase(id, self.rules.interval)?,
                            cooldown_deadline,
                            secretory_readiness: INITIAL_SECRETORY_READINESS,
                            emission_cooldown_deadline: Tick::new(0),
                            polarity: organism.polarity,
                            last_neighbor_h0: 0.0,
                        },
                        genome,
                    });
                }
                let mut population =
                    Population::from_config(self.population.arrangement(), &self.config)?;
                population.admit(&mut entrants)?;
                Ok::<_, CoreError>(population)
            })();
            let population = match built {
                Ok(population) => population,
                Err(error) => {
                    for entrant in entrants {
                        let Entrant { genome, .. } = entrant;
                        quota.retire(genome)?;
                    }
                    return Err(error);
                }
            };
            Some((
                population,
                quota,
                identities,
                u64::try_from(lineages.len()).unwrap_or(u64::MAX),
            ))
        } else {
            None
        };

        let before = self.ledger.holdings();
        let endowment = Holdings::new(
            if contents.field() {
                package.ledger.holdings().field()
            } else {
                0.0
            },
            if contents.organisms() {
                package.ledger.holdings().organisms()
            } else {
                0.0
            },
        )?;
        let after = Holdings::new(
            field
                .as_ref()
                .map_or(before.field(), |field| field.current().energy_total()),
            replacement
                .as_ref()
                .map_or(before.organisms(), |(population, ..)| {
                    organism_total(population)
                }),
        )?;
        let grafted = if contents.organisms() {
            u64::try_from(package.population.len()).unwrap_or(u64::MAX)
        } else {
            0
        };
        let mut lineages = 0;
        if let Some(field) = field {
            self.field = field;
        }
        if let Some((population, quota, identities, count)) = replacement {
            self.population = population;
            self.scratch.survivors_published = false;
            self.quota = quota;
            self.identities = identities;
            lineages = count;
            // Rebuilt arena slots no longer name a backend's resident genomes.
            if let Some(backend) = self.controllers.backend.as_mut() {
                backend.forget();
            }
        }
        self.ledger = EnergyLedger::new(after, self.rules.profile.residual);
        Ok(Graft {
            center: target,
            radius,
            offset,
            cells,
            displaced_field,
            displaced_organisms: measured.map_or(0, |measurement| measurement.organisms),
            displaced_organism_energy: measured
                .map_or(0.0, |measurement| measurement.organism_energy),
            organisms: grafted,
            lineages,
            before,
            endowment,
            after,
        })
    }
}
