//! Simultaneous uptake without overspending (plan §5.2, §11.3, INV-04,
//! Appendix C.1).
//!
//! Uptake is a two-pass demand-and-grant protocol over one immutable field
//! snapshot.
//!
//! 1. Organism `i` requests `d_i ≥ 0`. The request is spread over its
//!    exchange footprint as packets `q_ic = d_i w_ic`.
//! 2. Packets are grouped by cell, in organism identity order within each
//!    cell, by [`Bins`]' counting sort (FL-027): `O(cells + packets)` and
//!    bounded scratch, however the organisms cluster. Each cell sums its
//!    demand `A_c` in that order and grants `u_ic = α_c q_ic`, where
//!    `α_c = min(1, e_c/A_c)` and `α_c = 0` when `A_c = 0`.
//!
//! Finite precision needs a defined reconciliation. This module implements
//! `cell-quantum-largest-remainder-v1`:
//! - A cell's F32 energy is a whole number `n_c` of quanta `Q_c`, where
//!   `Q_c` is its F32 unit in the last place, a power of two. Grants are
//!   whole quanta.
//! - A contended cell (`A_c > e_c`) grants exactly `n_c` quanta and is
//!   drained.
//! - An uncontended cell grants `round(A_c/Q_c)` quanta, with ties to even
//!   and never more than `n_c`.
//! - The quanta are apportioned by largest remainder. Each packet first gets
//!   the floor of its ideal share `α_c q_ic / Q_c`. Leftover quanta go to
//!   the largest fractional parts, with ties going to the lower identity.
//!
//! Therefore:
//! - Each grant is nonnegative and within one quantum of its ideal value.
//! - A cell's grants sum to exactly its debit, and the debit never exceeds
//!   its energy (INV-04).
//! - The new cell energy `(n_c − K_c) Q_c` is exactly representable in F32.
//!   The field loses exactly what organisms are granted, so uptake adds no
//!   residual to the ledger.
//! - The result depends on organism identities, never on storage slots or
//!   input order.
//!
//! An uncontended request below half a quantum is granted nothing. The F32
//! field cannot represent that change, and granting it anyway would create
//! energy.
//!
//! FL-031: [`UptakeBackend`] is the port for a device phase 5. A backend
//! computes each organism's density and request ([`demands_on`]) and each
//! cell's demand and grants ([`resolve_uptake_on`]); the host keeps the
//! footprints, the packets' staging and grouping, the checks and the
//! records, through this module's own code, so both paths give the same
//! demands and grants bit for bit.
//!
//! Applying grants debits each cell's energy and scales its moment by
//! `e'_c/e_c`, which removes the same proportion of composition. Grants
//! carry the pre-debit cell energies. Applying them to a field that no
//! longer holds those values, or applying them twice, is refused before
//! anything is written.

use flife_core::ids::OrganismId;
use flife_core::ledger::{CompensatedSum, add_down};
use flife_core::memory::{bytes_for, capacity_bytes, total};
use flife_core::{CoreError, TimeStep};

use crate::bins::Bins;
use crate::exchange::{ExchangeKernel, ExchangeScratch, ExchangeStencil, saturating_request};
use crate::footprint::BufferLimits;
use crate::grid::FieldGrid;
use crate::state::FieldState;

/// The most packets one organism's request becomes: its exchange footprint
/// has at most four cells.
const PACKETS_PER_DEMAND: u64 = 4;

/// The finite-precision reconciliation this module implements.
pub const CELL_QUANTUM_LARGEST_REMAINDER_V1: &str = "cell-quantum-largest-remainder-v1";

/// One organism's uptake request for this tick.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Demand {
    /// The requesting organism. Each organism may demand once per tick.
    pub organism: OrganismId,
    /// Its position. The exchange footprint is taken here.
    pub position: [f64; 2],
    /// `d_i`, the total energy requested this tick.
    pub amount: f64,
}

/// One organism's grant from one cell.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GrantPacket {
    /// The cell.
    pub cell: usize,
    /// The organism.
    pub organism: OrganismId,
    /// The index of the organism's [`Demand`] in the resolved slice.
    pub demand: usize,
    /// `q_ic = d_i w_ic`.
    pub requested: f64,
    /// `u_ic`: whole quanta of the cell, exact in F64.
    pub granted: f64,
}

/// One cell's debit.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CellDebit {
    /// The cell.
    pub cell: usize,
    /// Its energy when the grants were resolved.
    pub energy_before: f32,
    /// Its energy after the debit: exactly `energy_before − granted`.
    pub energy_after: f32,
    /// `A_c`, the cell's total demand.
    pub demanded: f64,
    /// `Σ_i u_ic`, exact.
    pub granted: f64,
    /// Whether `A_c > e_c`.
    pub contended: bool,
}

/// Totals for one resolution.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct UptakeSummary {
    /// `Σ_c A_c`.
    pub requested: f64,
    /// `Σ_c Σ_i u_ic`.
    pub granted: f64,
    /// Cells with demand.
    pub cells: usize,
    /// Cells whose demand exceeded their energy.
    pub contended_cells: usize,
    /// Cells left with no energy.
    pub drained_cells: usize,
    /// The most packets competing for one cell.
    pub largest_cell_packets: usize,
}

/// The grants of one resolution, reusable from tick to tick so that
/// steady-state ticks do not allocate (§9.4).
#[derive(Debug, Clone)]
pub struct Grants {
    grid: Option<FieldGrid>,
    packets: Vec<GrantPacket>,
    debits: Vec<CellDebit>,
    totals: Vec<f64>,
    summary: UptakeSummary,
    applied: bool,
    /// The most demands one resolution admits.
    organisms: usize,
    identities: Vec<(OrganismId, usize)>,
    /// Packets in organism identity order, before grouping by cell.
    staged: Vec<GrantPacket>,
    bins: Bins,
    shares: Vec<Share>,
    rank: Vec<usize>,
    exchange: ExchangeScratch,
}

impl Default for Grants {
    fn default() -> Self {
        Self::new()
    }
}

#[derive(Debug, Clone, Copy)]
pub(crate) struct Share {
    quanta: u64,
    remainder: f64,
}

impl Grants {
    /// Bytes its packets, debits, totals and resolution scratch hold
    /// (FL-043).
    #[must_use]
    pub fn allocated_bytes(&self) -> u64 {
        total([
            capacity_bytes(&self.packets),
            capacity_bytes(&self.debits),
            capacity_bytes(&self.totals),
            capacity_bytes(&self.identities),
            capacity_bytes(&self.staged),
            self.bins.allocated_bytes(),
            capacity_bytes(&self.shares),
            capacity_bytes(&self.rank),
            self.exchange.allocated_bytes(),
        ])
    }

    /// Empty grants with no declared capacity: their scratch grows on demand
    /// within the `u32` index range.
    #[must_use]
    pub fn new() -> Self {
        Self {
            grid: None,
            packets: Vec::new(),
            debits: Vec::new(),
            totals: Vec::new(),
            summary: UptakeSummary::default(),
            applied: false,
            organisms: usize::try_from(u32::MAX).unwrap_or(usize::MAX) / 4,
            identities: Vec::new(),
            staged: Vec::new(),
            bins: Bins::new(UPTAKE_PACKETS),
            shares: Vec::new(),
            rank: Vec::new(),
            exchange: ExchangeScratch::new(),
        }
    }

    /// Empty grants declared for at most `organisms` demands a resolution on
    /// `grid` under `grid-cic-v1` (§9.4). Their scratch is admitted against
    /// `limits` and allocated now, so a resolution within the declaration
    /// never allocates, and one beyond it is refused.
    ///
    /// # Errors
    /// [`CoreError::BudgetExhausted`] when a scratch buffer exceeds
    /// `limits` or the `u32` index range; [`CoreError::Overflow`] if a byte
    /// count overflows.
    pub fn with_capacity(
        grid: &FieldGrid,
        organisms: u64,
        limits: &BufferLimits,
    ) -> Result<Self, CoreError> {
        Self::with_capacity_for(grid, organisms, ExchangeKernel::GridCicV1, limits)
    }

    /// Empty grants declared for at most `organisms` demands a resolution on
    /// `grid` under `kernel` (FL-053, §9.4, FL-043).
    ///
    /// # Errors
    /// As [`Grants::with_capacity`], plus [`CoreError::AllocationFailed`] if
    /// footprint scratch cannot be reserved.
    pub fn with_capacity_for(
        grid: &FieldGrid,
        organisms: u64,
        kernel: ExchangeKernel,
        limits: &BufferLimits,
    ) -> Result<Self, CoreError> {
        let overflow = || CoreError::Overflow {
            quantity: UPTAKE_PACKETS,
        };
        let packets_per_demand = u64::try_from(kernel.max_cells(grid)).map_err(|_| overflow())?;
        let packets = organisms
            .checked_mul(packets_per_demand)
            .ok_or_else(overflow)?;
        let packet_bytes = packets
            .checked_mul(std::mem::size_of::<GrantPacket>() as u64)
            .ok_or_else(overflow)?;
        limits.admit(UPTAKE_PACKETS, packet_bytes)?;
        let bins = Bins::with_capacity(UPTAKE_PACKETS, grid.cell_count(), packets, limits)?;
        let exchange = ExchangeScratch::for_kernel(kernel, grid)?;
        let organisms = usize::try_from(organisms).map_err(|_| overflow())?;
        let packets = usize::try_from(packets).map_err(|_| overflow())?;
        let cells = usize::try_from(grid.cell_count()).map_err(|_| overflow())?;
        Ok(Self {
            packets: Vec::with_capacity(packets),
            debits: Vec::with_capacity(packets.min(cells)),
            totals: Vec::with_capacity(organisms),
            organisms,
            identities: Vec::with_capacity(organisms),
            staged: Vec::with_capacity(packets),
            bins,
            // One cell may hold every packet: the hotspot.
            shares: Vec::with_capacity(packets),
            rank: Vec::with_capacity(packets),
            exchange,
            ..Self::new()
        })
    }

    /// The most demands one resolution admits.
    #[must_use]
    pub const fn organisms(&self) -> usize {
        self.organisms
    }

    /// The cell bins of the last resolution: every packet's index in
    /// [`Grants::packets`] order, grouped by cell (FL-027).
    #[must_use]
    pub const fn bins(&self) -> &Bins {
        &self.bins
    }

    /// The allocated capacity of every scratch buffer, in entries: equal
    /// before and after a resolution within the declaration.
    #[must_use]
    pub fn allocated(&self) -> [usize; 9] {
        let (offsets, order) = self.bins.allocated();
        [
            self.packets.capacity(),
            self.staged.capacity(),
            self.debits.capacity(),
            self.totals.capacity(),
            self.identities.capacity(),
            offsets,
            order,
            self.shares.capacity(),
            self.rank.capacity(),
        ]
    }

    /// Every packet, sorted by (cell, organism).
    #[must_use]
    pub fn packets(&self) -> &[GrantPacket] {
        &self.packets
    }

    /// Every cell with demand, in ascending cell order.
    #[must_use]
    pub fn debits(&self) -> &[CellDebit] {
        &self.debits
    }

    /// These grants checked against `field` for a debit on another device
    /// (FL-032), which writes it as [`apply_grants_on`] does: each debited
    /// cell's energy becomes its debit's `energy_after`, and each of its
    /// moments is scaled by `energy_after / energy_before` in F64 (exactly
    /// zero when the cell is drained). Only debits that granted energy
    /// write anything.
    ///
    /// # Errors
    /// As [`apply_grants_on`]. Nothing is applied either way until
    /// [`GrantDebit::finish`].
    pub fn debit(&mut self, field: &FieldState) -> Result<GrantDebit<'_>, CoreError> {
        self.check_debit(field)?;
        Ok(GrantDebit { grants: self })
    }

    /// [`apply_grants_on`]'s header checks before checking individual debits.
    fn check_debit_prefix(&self, field: &FieldState) -> Result<(), CoreError> {
        let conflict = |detail: String| CoreError::StateConflict {
            operation: "uptake grants",
            detail,
        };
        if self.applied {
            return Err(conflict("these grants were already applied".into()));
        }
        if self.grid != Some(*field.grid()) {
            return Err(conflict(
                "these grants were resolved for another grid".into(),
            ));
        }
        Ok(())
    }

    /// [`apply_grants_on`]'s plane-integrity checks after debits match.
    fn check_debit_planes(&self, field: &FieldState) -> Result<usize, CoreError> {
        let conflict = |detail: String| CoreError::StateConflict {
            operation: "uptake grants",
            detail,
        };
        let carrier0_moments = field.carrier0().moment_count;
        if (0..carrier0_moments).any(|channel| field.moment(channel).is_none()) {
            return Err(conflict("a moment plane is missing".into()));
        }
        let cells =
            usize::try_from(field.grid().cell_count()).map_err(|_| CoreError::Overflow {
                quantity: "field cells",
            })?;
        let expected_planes = usize::try_from(field.planes()).map_err(|_| CoreError::Overflow {
            quantity: "field planes",
        })?;
        if field.as_slice().len() != cells.saturating_mul(expected_planes) {
            return Err(conflict("the moment planes are not whole".into()));
        }
        Ok(cells)
    }

    /// [`apply_grants_on`]'s checks of these grants against `field`, which
    /// they would debit: not applied, resolved for its grid, every debited
    /// cell still holding the energy they were resolved against, and every
    /// plane whole. Returns the grid's cell count.
    fn check_debit(&self, field: &FieldState) -> Result<usize, CoreError> {
        self.check_debit_prefix(field)?;
        let energy = field.energy();
        for debit in &self.debits {
            let current = energy.get(debit.cell).copied();
            if current.map(f32::to_bits) != Some(debit.energy_before.to_bits()) {
                return Err(CoreError::StateConflict {
                    operation: "uptake grants",
                    detail: format!(
                        "cell {} holds {current:?}, but the grants were resolved against {}",
                        debit.cell, debit.energy_before
                    ),
                });
            }
        }
        self.check_debit_planes(field)
    }

    /// `U_i = Σ_c u_ic` for each demand, in the order the demands were
    /// given. Each total is summed in cell order and rounded down, so it
    /// never exceeds the energy its cells lost.
    #[must_use]
    pub fn totals(&self) -> &[f64] {
        &self.totals
    }

    /// The resolution's totals.
    #[must_use]
    pub const fn summary(&self) -> UptakeSummary {
        self.summary
    }

    /// Whether these grants have been applied.
    #[must_use]
    pub const fn is_applied(&self) -> bool {
        self.applied
    }

    fn reset(&mut self) {
        self.begin_resolve();
        self.totals.clear();
        self.bins.clear();
        self.debits.clear();
        self.packets.clear();
        self.staged.clear();
    }

    /// Prepare for a new resolution while preserving `totals`, `bins`,
    /// `debits`, `packets`, and `staged` lengths so parallel overwrite paths
    /// avoid redundant single-threaded zero-fills; every error path still
    /// calls [`Self::reset`].
    fn begin_resolve(&mut self) {
        self.grid = None;
        self.summary = UptakeSummary::default();
        self.applied = false;
        self.identities.clear();
    }
}

/// The name grants' scratch refusals carry.
const UPTAKE_PACKETS: &str = "uptake packets";

/// Check one demand's amount and stage its packets under `kernel`.
fn stage_demand(
    grid: &FieldGrid,
    kernel: ExchangeKernel,
    index: usize,
    demand: &Demand,
    exchange: &mut ExchangeScratch,
    staged: &mut Vec<GrantPacket>,
) -> Result<(), CoreError> {
    if !demand.amount.is_finite() || demand.amount < 0.0 {
        return Err(CoreError::NumericalInvalid {
            quantity: "uptake demand",
            detail: format!(
                "organism {} requests {}",
                demand.organism.get(),
                demand.amount
            ),
        });
    }
    match kernel {
        ExchangeKernel::GridCicV1 => {
            let stencil = ExchangeStencil::at(grid, demand.position)?;
            for (&cell, &weight) in stencil.cells().iter().zip(stencil.weights()) {
                let requested = demand.amount * weight;
                if requested > 0.0 {
                    staged.push(GrantPacket {
                        cell,
                        organism: demand.organism,
                        demand: index,
                        requested,
                        granted: 0.0,
                    });
                }
            }
        }
        ExchangeKernel::FixedWorldGaussianV1 { .. } => {
            kernel.footprint_into(grid, demand.position, exchange)?;
            for &(cell, weight) in exchange.cells() {
                let requested = demand.amount * weight;
                if requested > 0.0 {
                    staged.push(GrantPacket {
                        cell,
                        organism: demand.organism,
                        demand: index,
                        requested,
                        granted: 0.0,
                    });
                }
            }
        }
    }
    Ok(())
}

/// Check one demand under `kernel` without staging any packet (for reporting
/// the first invalid demand in input order).
fn check_demand(
    grid: &FieldGrid,
    kernel: ExchangeKernel,
    demand: &Demand,
    exchange: &mut ExchangeScratch,
) -> Result<(), CoreError> {
    if !demand.amount.is_finite() || demand.amount < 0.0 {
        return Err(CoreError::NumericalInvalid {
            quantity: "uptake demand",
            detail: format!(
                "organism {} requests {}",
                demand.organism.get(),
                demand.amount
            ),
        });
    }
    match kernel {
        ExchangeKernel::GridCicV1 => {
            let _ = ExchangeStencil::at(grid, demand.position)?;
        }
        ExchangeKernel::FixedWorldGaussianV1 { .. } => {
            kernel.footprint_into(grid, demand.position, exchange)?;
        }
    }
    Ok(())
}

/// Resolve `demands` against the immutable `field` snapshot into `grants`
/// under `grid-cic-v1`. The field is not changed; [`apply_grants`] debits it.
///
/// # Errors
/// - [`CoreError::BudgetExhausted`] for more demands than `grants` were
///   declared for ([`Grants::with_capacity`]), before anything is staged.
/// - [`CoreError::StateConflict`] when an organism demands twice.
/// - [`CoreError::NumericalInvalid`] for a negative or nonfinite amount, a
///   nonfinite position, or an invalid cell energy. Of several invalid
///   demands, the first in `demands` is reported.
///
/// On error `grants` is left empty.
pub fn resolve_uptake(
    field: &FieldState,
    demands: &[Demand],
    grants: &mut Grants,
) -> Result<UptakeSummary, CoreError> {
    resolve_uptake_on_workers(field, demands, grants, 1)
}

/// [`resolve_uptake`] under an explicit [`ExchangeKernel`] (FL-053).
///
/// # Errors
/// As [`resolve_uptake`].
pub fn resolve_uptake_with(
    field: &FieldState,
    kernel: ExchangeKernel,
    demands: &[Demand],
    grants: &mut Grants,
) -> Result<UptakeSummary, CoreError> {
    resolve_uptake_with_on_workers(field, kernel, demands, grants, 1)
}

/// The fewest packets one thread of [`resolve_uptake_on_workers`] resolves.
const UPTAKE_PACKETS_PER_RUN: usize = 2_048;

/// [`resolve_uptake`] with per-cell grant resolution split across up to
/// `workers` threads (this one and scoped workers joined before returning).
/// Cells are independent once packets are grouped by cell; the host sums
/// [`Tally`] in ascending cell order afterwards, so every grant, debit and
/// summary bit is identical at any worker count, and zero steady-state
/// allocations occur for non-hotspot cells (`<= 32` packets).
///
/// # Errors
/// As [`resolve_uptake`], or [`CoreError::StateConflict`] if a worker panicked.
pub fn resolve_uptake_on_workers(
    field: &FieldState,
    demands: &[Demand],
    grants: &mut Grants,
    workers: usize,
) -> Result<UptakeSummary, CoreError> {
    resolve_uptake_with_on_workers(field, ExchangeKernel::GridCicV1, demands, grants, workers)
}

/// [`resolve_uptake_on_workers`] under an explicit [`ExchangeKernel`]
/// (FL-053).
///
/// # Errors
/// As [`resolve_uptake_on_workers`].
pub fn resolve_uptake_with_on_workers(
    field: &FieldState,
    kernel: ExchangeKernel,
    demands: &[Demand],
    grants: &mut Grants,
    workers: usize,
) -> Result<UptakeSummary, CoreError> {
    grants.begin_resolve();
    let result = resolve_into(field, kernel, demands, grants, None, true, workers);
    if result.is_err() {
        grants.reset();
    }
    result
}

/// [`resolve_uptake_with_on_workers`] that also groups the resulting
/// [`Grants::packets`] into `by_demand` (preserving cell order within each
/// demand bucket) and computes [`Grants::totals`] directly from `by_demand`
/// across all `workers` in one pass instead of rescanning the full packet array
/// per demand band. Produces 0-ULP bit-identical `grants` and `by_demand`.
///
/// # Errors
/// As [`resolve_uptake_with_on_workers`] and [`Bins::group_on`]; on error both
/// `grants` and `by_demand` are cleared.
pub fn resolve_uptake_with_by_demand_on_workers(
    field: &FieldState,
    kernel: ExchangeKernel,
    demands: &[Demand],
    grants: &mut Grants,
    by_demand: &mut Bins,
    workers: usize,
) -> Result<UptakeSummary, CoreError> {
    grants.begin_resolve();
    let result = resolve_into(
        field,
        kernel,
        demands,
        grants,
        Some(by_demand),
        true,
        workers,
    );
    if result.is_err() {
        grants.reset();
        by_demand.clear();
    }
    result
}

/// [`resolve_uptake_with_by_demand_on_workers`] for callers (such as
/// `flife-engine`) that settle chemistry per granted packet directly from
/// `by_demand` and never read [`Grants::totals`]. Populates `grants.packets()`,
/// `grants.debits()`, `grants.bins()`, `grants.summary()`, and `by_demand`
/// bit-for-bit identically while leaving `grants.totals()` empty (preserving
/// its reserved capacity for zero-allocation steady-state footprint).
///
/// # Errors
/// As [`resolve_uptake_with_by_demand_on_workers`]; on error both `grants` and
/// `by_demand` are cleared.
pub fn resolve_uptake_packets_with_by_demand_on_workers(
    field: &FieldState,
    kernel: ExchangeKernel,
    demands: &[Demand],
    grants: &mut Grants,
    by_demand: &mut Bins,
    workers: usize,
) -> Result<UptakeSummary, CoreError> {
    grants.begin_resolve();
    let result = resolve_into(
        field,
        kernel,
        demands,
        grants,
        Some(by_demand),
        false,
        workers,
    );
    if result.is_err() {
        grants.reset();
        by_demand.clear();
    }
    result
}

fn resolve_into(
    field: &FieldState,
    kernel: ExchangeKernel,
    demands: &[Demand],
    grants: &mut Grants,
    mut by_demand: Option<&mut Bins>,
    compute_totals: bool,
    workers: usize,
) -> Result<UptakeSummary, CoreError> {
    let grid = *field.grid();
    let fused_by_demand_ready = stage_and_group_cic_parallel(
        &grid,
        kernel,
        demands,
        grants,
        by_demand.as_deref_mut(),
        workers,
    )?;
    if !fused_by_demand_ready {
        stage_on(&grid, kernel, demands, grants, workers)?;
        group_packets(&grid, grants, workers)?;
    }

    let energy = field.energy();
    let Grants {
        bins,
        packets,
        debits,
        shares,
        rank,
        ..
    } = grants;
    let items = packets.len();
    let buckets = bins.buckets();
    let offsets = bins.offsets();
    let base_runs = workers.min(items / UPTAKE_PACKETS_PER_RUN).max(1);
    let runs = if base_runs <= 1 {
        1
    } else {
        workers
            .saturating_mul(4)
            .min(128)
            .min(items / (UPTAKE_PACKETS_PER_RUN / 2).max(1))
            .max(base_runs)
    };
    let mut tally = Tally::default();

    if runs == 1 {
        debits.clear();
        for (cell, range) in bins.occupied() {
            let value = cell_energy(energy, cell)?;
            let length = range.len();
            let Some(group) = packets.get_mut(range) else {
                continue;
            };
            let debit = resolve_cell(group, cell, value, shares, rank)?;
            tally.record(&debit, length);
            debits.push(debit);
        }
    } else {
        // Partition cells into `runs` contiguous ranges of roughly equal
        // packet count using `bins.occupied_buckets()` directly so empty cells
        // are never scanned, and pre-size `debits` (already reserved in
        // `Grants::with_capacity`).
        let occupied_buckets = bins.occupied_buckets();
        let mut cell_bounds = Vec::with_capacity(runs + 1);
        for run in 0..=runs {
            if run == runs {
                cell_bounds.push(buckets);
            } else {
                let target = items / runs * run + items % runs * run / runs;
                let cell = offsets
                    .partition_point(|&at| (at as usize) < target)
                    .min(buckets);
                cell_bounds.push(cell);
            }
        }
        if debits.len() >= occupied_buckets.len() {
            debits.truncate(occupied_buckets.len());
        } else {
            debits.resize(
                occupied_buckets.len(),
                CellDebit {
                    cell: 0,
                    energy_before: 0.0,
                    energy_after: 0.0,
                    demanded: 0.0,
                    granted: 0.0,
                    contended: false,
                },
            );
        }
        // Split `packets`, `occupied_buckets`, and `debits` into disjoint
        // per-tile slices for dynamic work-stealing.
        struct Slice<'a> {
            occupied: &'a [u32],
            pkt_base: usize,
            packets: &'a mut [GrantPacket],
            debits: &'a mut [CellDebit],
        }
        let mut slices = Vec::with_capacity(runs);
        let mut rem_pkts = packets.as_mut_slice();
        let mut rem_debits = debits.as_mut_slice();
        let mut occ_cursor = 0_usize;
        for (run_idx, pair) in cell_bounds.windows(2).enumerate() {
            let pkt_base = offsets.get(pair[0]).map_or(items, |&v| v as usize);
            let pkt_end = offsets.get(pair[1]).map_or(items, |&v| v as usize);
            let pkt_len = pkt_end.saturating_sub(pkt_base);
            let (pkt_head, pkt_tail) = rem_pkts.split_at_mut(pkt_len);
            rem_pkts = pkt_tail;
            let occ_end = if run_idx + 1 == runs {
                occupied_buckets.len()
            } else {
                occ_cursor
                    + occupied_buckets[occ_cursor..].partition_point(|&c| (c as usize) < pair[1])
            };
            let lane_occupied = &occupied_buckets[occ_cursor..occ_end];
            occ_cursor = occ_end;
            let (deb_head, deb_tail) = rem_debits.split_at_mut(lane_occupied.len());
            rem_debits = deb_tail;
            slices.push(Slice {
                occupied: lane_occupied,
                pkt_base,
                packets: pkt_head,
                debits: deb_head,
            });
        }

        let work = |slice: &mut Slice<'_>| -> Result<(), CoreError> {
            let mut local_shares = Vec::new();
            let mut local_rank = Vec::new();
            for (out_idx, &cell_u32) in slice.occupied.iter().enumerate() {
                let cell = cell_u32 as usize;
                let first = offsets[cell] as usize;
                let end = offsets[cell + 1] as usize;
                let value = cell_energy(energy, cell)?;
                let local_start = first - slice.pkt_base;
                let local_end = end - slice.pkt_base;
                let group = &mut slice.packets[local_start..local_end];
                let debit = resolve_cell(group, cell, value, &mut local_shares, &mut local_rank)?;
                slice.debits[out_idx] = debit;
            }
            Ok(())
        };
        flife_core::pool::try_parallel_tasks(
            workers,
            "resolve uptake",
            &mut slices,
            |_, slice| work(slice),
        )?;

        for debit in debits.iter() {
            let len = (offsets[debit.cell + 1] - offsets[debit.cell]) as usize;
            tally.record(debit, len);
        }
    }
    if let Some(by_demand) = by_demand.take() {
        finish_with_by_demand(
            grid,
            demands.len(),
            grants,
            by_demand,
            fused_by_demand_ready,
            compute_totals,
            tally,
            workers,
        )
    } else {
        finish(grid, demands.len(), grants, tally, workers)
    }
}

/// Fused zero-allocation parallel staging + L2-striped cell grouping + direct
/// inverse-permutation `by_demand` builder for ascending `grid-cic-v1` demands.
///
/// Returns `Ok(true)` when the fused path ran and populated `grants.packets`,
/// `grants.bins`, and (if `Some`) `by_demand` bit-for-bit identically to
/// `stage_on` + `group_packets` + `by_demand.group_on`; returns `Ok(false)`
/// without mutating outputs when preconditions are not met so the caller runs
/// the standard path.
#[expect(
    clippy::too_many_lines,
    reason = "fused 4-step zero-alloc striped staging, scatter, L2 sort, and inverse permutation preserving 0-ULP bit identity"
)]
fn stage_and_group_cic_parallel(
    grid: &FieldGrid,
    kernel: ExchangeKernel,
    demands: &[Demand],
    grants: &mut Grants,
    mut by_demand: Option<&mut Bins>,
    workers: usize,
) -> Result<bool, CoreError> {
    // 64 stripes keeps both `pkt_dsts` and `idx_dsts` scatter streams to 128
    // active pages (inside Apple Silicon's 160-entry L1 dTLB) while keeping
    // each stripe's 16,384-cell local histogram inside L1D (64 KiB) on 1024².
    const STRIPES: usize = 64;

    if workers <= 1 || demands.len() < 4_096 || !kernel.is_grid_cic() {
        return Ok(false);
    }
    if demands.len() > grants.organisms {
        return Ok(false);
    }
    let Ok(cells) = usize::try_from(grid.cell_count()) else {
        return Ok(false);
    };
    let Some(max_packets) = demands.len().checked_mul(PACKETS_PER_DEMAND as usize) else {
        return Ok(false);
    };
    let (bins_buckets_lim, bins_items_lim) = grants.bins.limits();
    let (bins_off_cap, bins_ord_cap) = grants.bins.allocated();
    if cells < 256
        || cells > bins_buckets_lim
        || max_packets > bins_items_lim
        || bins_off_cap <= cells
        || bins_ord_cap < max_packets
        || grants.bins.occupied_capacity() < cells.min(max_packets)
        || grants.staged.capacity() < max_packets
        || grants.packets.capacity() < max_packets
        || grants.staged.capacity() != grants.packets.capacity()
    {
        return Ok(false);
    }
    if let Some(bd) = by_demand.as_deref() {
        let (bd_buckets_lim, bd_items_lim) = bd.limits();
        let (bd_off_cap, bd_ord_cap) = bd.allocated();
        if demands.len() > bd_buckets_lim
            || max_packets > bd_items_lim
            || bd_off_cap <= demands.len()
            || bd_ord_cap < max_packets
            || bd.occupied_capacity() < demands.len()
        {
            return Ok(false);
        }
    } else if grants.rank.capacity() < max_packets {
        return Ok(false);
    }
    let strictly_ascending = demands_strictly_ascending_on(demands, workers)?;
    if !strictly_ascending {
        return Ok(false);
    }

    let raw_width = cells.div_ceil(STRIPES).max(1);
    let stripe_width = raw_width.checked_next_power_of_two().unwrap_or(raw_width);
    let stripe_shift = stripe_width.trailing_zeros();
    let stripe_mask = stripe_width - 1;
    let stripe_count = cells.div_ceil(stripe_width);

    let blank_packet = GrantPacket {
        cell: 0,
        organism: OrganismId::new(0),
        demand: 0,
        requested: 0.0,
        granted: 0.0,
    };
    if grants.staged.len() >= max_packets {
        grants.staged.truncate(max_packets);
    } else {
        grants.staged.resize(max_packets, blank_packet);
    }
    if let Some(bd) = by_demand.as_deref_mut() {
        let parts = bd.parts_mut();
        if parts.offsets.len() > demands.len() {
            parts.offsets.truncate(demands.len() + 1);
        } else {
            parts.offsets.resize(demands.len() + 1, 0);
        }
        parts.offsets[0] = 0;
        *parts.largest = 0;
    }

    let tile_count = workers
        .saturating_mul(4)
        .min(128)
        .min(demands.len().div_ceil(512))
        .max(1);
    let tile_demands = demands.len().div_ceil(tile_count);

    // Step 1: Parallel stage into `grants.staged` + per-tile 128-stripe cell
    // histograms + per-demand tile-local cumulative ends in `by_demand.offsets`.
    struct StageTile<'a> {
        base_demand: usize,
        demands: &'a [Demand],
        out: &'a mut [GrantPacket],
        demand_ends: Option<&'a mut [u32]>,
        written: usize,
        stripe_counts: [usize; STRIPES],
    }
    let mut tiles = Vec::with_capacity(tile_count);
    let mut rem_out = grants.staged.as_mut_slice();
    let mut rem_demand_ends: Option<&mut [u32]> = by_demand
        .as_deref_mut()
        .map(|bd| &mut bd.parts_mut().offsets[1..=demands.len()]);
    for (t_idx, d_chunk) in demands.chunks(tile_demands).enumerate() {
        let cap = d_chunk.len() * PACKETS_PER_DEMAND as usize;
        let (out_head, out_tail) = rem_out.split_at_mut(cap);
        rem_out = out_tail;
        let d_ends = rem_demand_ends.take().map(|slice| {
            let (head, tail) = slice.split_at_mut(d_chunk.len());
            rem_demand_ends = Some(tail);
            head
        });
        tiles.push(StageTile {
            base_demand: t_idx * tile_demands,
            demands: d_chunk,
            out: out_head,
            demand_ends: d_ends,
            written: 0,
            stripe_counts: [0; STRIPES],
        });
    }

    flife_core::pool::try_parallel_tasks(
        workers,
        "stage uptake packets",
        &mut tiles,
        |_, tile| {
            let mut cursor = 0_usize;
            for (offset, demand) in tile.demands.iter().enumerate() {
                if !demand.amount.is_finite() || demand.amount < 0.0 {
                    return Err(CoreError::NumericalInvalid {
                        quantity: "uptake demand",
                        detail: format!(
                            "organism {} requests {}",
                            demand.organism.get(),
                            demand.amount
                        ),
                    });
                }
                let stencil = ExchangeStencil::at(grid, demand.position)?;
                let index = tile.base_demand + offset;
                for (&cell, &weight) in stencil.cells().iter().zip(stencil.weights()) {
                    let requested = demand.amount * weight;
                    if requested > 0.0 {
                        tile.out[cursor] = GrantPacket {
                            cell,
                            organism: demand.organism,
                            demand: index,
                            requested,
                            granted: 0.0,
                        };
                        tile.stripe_counts[cell >> stripe_shift] += 1;
                        cursor += 1;
                    }
                }
                if let Some(ends) = tile.demand_ends.as_deref_mut() {
                    #[expect(
                        clippy::cast_possible_truncation,
                        reason = "cursor <= max_packets <= u32::MAX"
                    )]
                    {
                        ends[offset] = cursor as u32;
                    }
                }
            }
            tile.written = cursor;
            Ok(())
        },
    )?;

    // Prefix-sum per-tile packet bases and 128-stripe totals (no serial
    // `copy_within` compaction needed even when some demands emit < 4 packets).
    let mut tile_meta: Vec<(usize, usize, usize, usize, [usize; STRIPES])> =
        Vec::with_capacity(tiles.len());
    let mut total_written = 0_usize;
    let mut stripe_bases = [0_usize; STRIPES + 1];
    for tile in &tiles {
        tile_meta.push((
            tile.base_demand,
            tile.demands.len(),
            total_written,
            tile.written,
            tile.stripe_counts,
        ));
        total_written += tile.written;
    }
    for s in 0..stripe_count {
        let mut sum = 0_usize;
        for meta in &tile_meta {
            sum += meta.4[s];
        }
        stripe_bases[s + 1] = stripe_bases[s] + sum;
    }
    drop(tiles);

    if total_written == 0 {
        grants.staged.clear();
        grants.packets.clear();
        let b_parts = grants.bins.parts_mut();
        b_parts.offsets.clear();
        b_parts.offsets.resize(cells + 1, 0);
        b_parts.order.clear();
        b_parts.occupied.clear();
        *b_parts.largest = 0;
        if let Some(bd) = by_demand.as_deref_mut() {
            let bd_parts = bd.parts_mut();
            bd_parts.offsets.clear();
            bd_parts.offsets.resize(demands.len() + 1, 0);
            bd_parts.order.clear();
            bd_parts.occupied.clear();
            *bd_parts.largest = 0;
        }
        return Ok(true);
    }

    // Step 2: Zero-allocation parallel stripe scatter from `grants.staged`
    // (sequential read per tile) directly into 128 disjoint stripes inside
    // pre-allocated `grants.packets` + `idx_buf` (`by_demand.order` if `Some`,
    // else `grants.rank`). Concurrently finalizes `by_demand.offsets` and
    // collects `occupied_demands` per tile.
    if grants.packets.len() >= total_written {
        grants.packets.truncate(total_written);
    } else {
        grants.packets.resize(total_written, blank_packet);
    }

    if let Some(bd) = by_demand {
        let bd_parts = bd.parts_mut();
        if bd_parts.order.len() >= total_written {
            bd_parts.order.truncate(total_written);
        } else {
            bd_parts.order.resize(total_written, 0);
        }

        let direct_occ = bd_parts.occupied.capacity() >= demands.len();
        if direct_occ {
            if bd_parts.occupied.len() >= demands.len() {
                bd_parts.occupied.truncate(demands.len());
            } else {
                bd_parts.occupied.resize(demands.len(), 0);
            }
        } else {
            bd_parts.occupied.clear();
        }

        struct ScatterTile<'a> {
            base_demand: usize,
            staged_idx_base: usize,
            staged: &'a [GrantPacket],
            demand_ends: &'a mut [u32],
            pkt_dsts: Vec<&'a mut [GrantPacket]>,
            idx_dsts: Vec<&'a mut [u32]>,
            occ_direct: &'a mut [u32],
            occ_len: usize,
            occupied_demands: Vec<u32>,
            largest_demand: u32,
        }
        let mut scatter_tiles: Vec<ScatterTile<'_>> = Vec::with_capacity(tile_meta.len());
        let mut rem_d_ends = &mut bd_parts.offsets[1..=demands.len()];
        let mut rem_occ = if direct_occ {
            bd_parts.occupied.as_mut_slice()
        } else {
            &mut []
        };
        for &(base_demand, d_len, idx_base, written, _) in &tile_meta {
            let src_start = base_demand * PACKETS_PER_DEMAND as usize;
            let (d_head, d_tail) = rem_d_ends.split_at_mut(d_len);
            rem_d_ends = d_tail;
            let occ_direct = if direct_occ {
                let (o_head, o_tail) = rem_occ.split_at_mut(d_len);
                rem_occ = o_tail;
                o_head
            } else {
                &mut []
            };
            scatter_tiles.push(ScatterTile {
                base_demand,
                staged_idx_base: idx_base,
                staged: &grants.staged[src_start..src_start + written],
                demand_ends: d_head,
                pkt_dsts: Vec::with_capacity(stripe_count),
                idx_dsts: Vec::with_capacity(stripe_count),
                occ_direct,
                occ_len: 0,
                occupied_demands: Vec::new(),
                largest_demand: 0,
            });
        }
        let mut rem_pkts = grants.packets.as_mut_slice();
        let mut rem_idxs = bd_parts.order.as_mut_slice();
        for s in 0..stripe_count {
            let s_len = stripe_bases[s + 1] - stripe_bases[s];
            let (mut s_pkts, pkts_tail) = rem_pkts.split_at_mut(s_len);
            rem_pkts = pkts_tail;
            let (mut s_idxs, idxs_tail) = rem_idxs.split_at_mut(s_len);
            rem_idxs = idxs_tail;
            for (meta, task) in tile_meta.iter().zip(&mut scatter_tiles) {
                let count = meta.4[s];
                let (p_head, p_tail) = s_pkts.split_at_mut(count);
                s_pkts = p_tail;
                let (i_head, i_tail) = s_idxs.split_at_mut(count);
                s_idxs = i_tail;
                task.pkt_dsts.push(p_head);
                task.idx_dsts.push(i_head);
            }
        }
        let bd_name = bd_parts.name;
        flife_core::pool::try_parallel_tasks(
            workers,
            "scatter uptake stripes",
            &mut scatter_tiles,
            |_, task| {
                let mut cursors = [0_usize; STRIPES];
                let base_idx = task.staged_idx_base;
                for (local_i, &pkt) in task.staged.iter().enumerate() {
                    let s = pkt.cell >> stripe_shift;
                    let pos = cursors[s];
                    cursors[s] = pos + 1;
                    task.pkt_dsts[s][pos] = pkt;
                    #[expect(
                        clippy::cast_possible_truncation,
                        reason = "base_idx + local_i < total_written <= u32::MAX"
                    )]
                    {
                        task.idx_dsts[s][pos] = (base_idx + local_i) as u32;
                    }
                }
                #[expect(
                    clippy::cast_possible_truncation,
                    reason = "base_idx <= total_written <= u32::MAX"
                )]
                let base_u32 = base_idx as u32;
                let mut prev = 0_u32;
                let mut largest = 0_u32;
                if direct_occ {
                    let mut occ_pos = 0_usize;
                    for (offset, slot) in task.demand_ends.iter_mut().enumerate() {
                        let local_end = *slot;
                        let count = local_end - prev;
                        prev = local_end;
                        *slot = base_u32 + local_end;
                        if count > 0 {
                            #[expect(
                                clippy::cast_possible_truncation,
                                reason = "base_demand + offset < demands.len() <= u32::MAX"
                            )]
                            {
                                task.occ_direct[occ_pos] = (task.base_demand + offset) as u32;
                            }
                            occ_pos += 1;
                            largest = largest.max(count);
                        }
                    }
                    task.occ_len = occ_pos;
                } else {
                    let mut nonempty = 0_usize;
                    for &local_end in task.demand_ends.iter() {
                        nonempty += usize::from(local_end > prev);
                        prev = local_end;
                    }
                    task.occupied_demands
                        .try_reserve_exact(nonempty)
                        .map_err(|_| CoreError::AllocationFailed {
                            buffer: bd_name,
                            bytes: u64::try_from(
                                nonempty.saturating_mul(std::mem::size_of::<u32>()),
                            )
                            .unwrap_or(u64::MAX),
                        })?;
                    prev = 0;
                    for (offset, slot) in task.demand_ends.iter_mut().enumerate() {
                        let local_end = *slot;
                        let count = local_end - prev;
                        prev = local_end;
                        *slot = base_u32 + local_end;
                        if count > 0 {
                            #[expect(
                                clippy::cast_possible_truncation,
                                reason = "base_demand + offset < demands.len() <= u32::MAX"
                            )]
                            task.occupied_demands
                                .push((task.base_demand + offset) as u32);
                            largest = largest.max(count);
                        }
                    }
                }
                task.largest_demand = largest;
                Ok(())
            },
        )?;
        let mut bd_largest = 0_u32;
        if direct_occ {
            let mut spans: Vec<(usize, usize)> = Vec::with_capacity(scatter_tiles.len());
            for task in &scatter_tiles {
                spans.push((task.base_demand, task.occ_len));
                bd_largest = bd_largest.max(task.largest_demand);
            }
            drop(scatter_tiles);
            let mut total_occ = 0_usize;
            for (src_base, len) in spans {
                if len > 0 {
                    if src_base != total_occ {
                        bd_parts
                            .occupied
                            .copy_within(src_base..src_base + len, total_occ);
                    }
                    total_occ += len;
                }
            }
            bd_parts.occupied.truncate(total_occ);
        } else {
            let mut fallback_occ = Vec::with_capacity(scatter_tiles.len());
            for task in scatter_tiles {
                bd_largest = bd_largest.max(task.largest_demand);
                fallback_occ.push(task.occupied_demands);
            }
            for occ in &fallback_occ {
                bd_parts.occupied.extend_from_slice(occ);
            }
        }
        *bd_parts.largest = bd_largest as usize;

        // Step 3: L2-resident local counting sort per stripe from
        // `grants.packets` + `bd_parts.order` directly into `grants.staged` +
        // `bins.order` + `bins.offsets`, simultaneously tallying 32-stripe
        // inverse-order counts when packed 2-pass inversion into `grants.rank`
        // is eligible.
        let use_packed_inv =
            usize::BITS >= 64 && grants.rank.capacity() >= total_written && total_written >= 16_384;
        let inv_raw = total_written.div_ceil(INV_STRIPES).max(1);
        let inv_width = inv_raw.checked_next_power_of_two().unwrap_or(inv_raw);
        let inv_shift = inv_width.trailing_zeros();

        grants.staged.truncate(total_written);
        let inv_stripe_counts = sort_uptake_stripes_on(
            cells,
            total_written,
            stripe_width,
            stripe_shift,
            stripe_mask,
            stripe_count,
            &stripe_bases,
            &grants.packets,
            bd_parts.order.as_slice(),
            &mut grants.staged,
            &mut grants.bins,
            use_packed_inv.then_some(inv_shift),
            workers,
        )?;

        // Step 4: Invert `bins.order` (`pkt_idx -> staged_idx`) directly into
        // `by_demand.order` (`staged_idx -> pkt_idx`). Because each demand's
        // CIC cells are already in strictly ascending cell-index order in
        // `staged`, this bijection is 0-ULP bit-identical to
        // `by_demand.group_on(demands, packets.len(), ...)` with zero
        // `GrantPacket` reads and zero heap allocation.
        if let Some(per_stripe_inv) = inv_stripe_counts {
            if grants.rank.len() >= total_written {
                grants.rank.truncate(total_written);
            } else {
                grants.rank.resize(total_written, 0);
            }
            invert_bins_order_packed_on(
                grants.bins.order(),
                &stripe_bases[..=stripe_count],
                &per_stripe_inv,
                inv_width,
                inv_shift,
                &mut grants.rank,
                bd_parts.order,
                workers,
            )?;
        } else {
            invert_bins_order_on(grants.bins.order(), bd_parts.order, workers)?;
        }
        std::mem::swap(&mut grants.staged, &mut grants.packets);
        return Ok(true);
    }

    // `by_demand` is `None`: reuse pre-allocated `grants.rank` as the
    // intermediate `staged_idx` buffer.
    if grants.rank.len() >= total_written {
        grants.rank.truncate(total_written);
    } else {
        grants.rank.resize(total_written, 0);
    }
    struct ScatterTileNoDemand<'a> {
        staged_idx_base: usize,
        staged: &'a [GrantPacket],
        pkt_dsts: Vec<&'a mut [GrantPacket]>,
        idx_dsts: Vec<&'a mut [usize]>,
    }
    let mut scatter_tiles: Vec<ScatterTileNoDemand<'_>> = tile_meta
        .iter()
        .map(|&(base_demand, _, idx_base, written, _)| {
            let src_start = base_demand * PACKETS_PER_DEMAND as usize;
            ScatterTileNoDemand {
                staged_idx_base: idx_base,
                staged: &grants.staged[src_start..src_start + written],
                pkt_dsts: Vec::with_capacity(stripe_count),
                idx_dsts: Vec::with_capacity(stripe_count),
            }
        })
        .collect();
    let mut rem_pkts = grants.packets.as_mut_slice();
    let mut rem_idxs = grants.rank.as_mut_slice();
    for s in 0..stripe_count {
        let s_len = stripe_bases[s + 1] - stripe_bases[s];
        let (mut s_pkts, pkts_tail) = rem_pkts.split_at_mut(s_len);
        rem_pkts = pkts_tail;
        let (mut s_idxs, idxs_tail) = rem_idxs.split_at_mut(s_len);
        rem_idxs = idxs_tail;
        for (meta, task) in tile_meta.iter().zip(&mut scatter_tiles) {
            let count = meta.4[s];
            let (p_head, p_tail) = s_pkts.split_at_mut(count);
            s_pkts = p_tail;
            let (i_head, i_tail) = s_idxs.split_at_mut(count);
            s_idxs = i_tail;
            task.pkt_dsts.push(p_head);
            task.idx_dsts.push(i_head);
        }
    }
    flife_core::pool::parallel_tasks(
        workers,
        "scatter uptake stripes",
        &mut scatter_tiles,
        |_, task| {
            let mut cursors = [0_usize; STRIPES];
            let base_idx = task.staged_idx_base;
            for (local_i, &pkt) in task.staged.iter().enumerate() {
                let s = pkt.cell >> stripe_shift;
                let pos = cursors[s];
                cursors[s] = pos + 1;
                task.pkt_dsts[s][pos] = pkt;
                task.idx_dsts[s][pos] = base_idx + local_i;
            }
        },
    )?;
    drop(scatter_tiles);

    grants.staged.truncate(total_written);
    sort_uptake_stripes_on(
        cells,
        total_written,
        stripe_width,
        stripe_shift,
        stripe_mask,
        stripe_count,
        &stripe_bases,
        &grants.packets,
        grants.rank.as_slice(),
        &mut grants.staged,
        &mut grants.bins,
        None,
        workers,
    )?;

    std::mem::swap(&mut grants.staged, &mut grants.packets);
    Ok(true)
}

/// Number of L2-resident output stripes used by [`invert_bins_order_packed_on`].
const INV_STRIPES: usize = 32;

/// Zero-cost staged-index conversion so [`sort_uptake_stripes_on`] monomorphizes
/// directly without an indirect `fn(I) -> u32` call (and its per-packet 32-byte
/// `GrantPacket` stack spill/reload) inside the 1.6M-packet counting-sort scatter.
trait StagedIndex: Copy + Sync {
    fn into_u32(self) -> u32;
}

impl StagedIndex for u32 {
    #[inline(always)]
    fn into_u32(self) -> u32 {
        self
    }
}

impl StagedIndex for usize {
    #[inline(always)]
    fn into_u32(self) -> u32 {
        #[expect(
            clippy::cast_possible_truncation,
            reason = "staged_idx < total_written <= u32::MAX"
        )]
        {
            self as u32
        }
    }
}

/// Shared L2-resident per-stripe counting sort for [`stage_and_group_cic_parallel`].
/// When `inv_shift` is `Some(shift)`, simultaneously accumulates each cell
/// stripe's 32-stripe inverse histogram (`staged_idx >> shift`) inside the
/// existing scatter loop with zero extra memory reads.
#[expect(
    clippy::too_many_arguments,
    clippy::too_many_lines,
    reason = "internal helper factoring shared striped cell counting sort across u32/usize index buffers"
)]
fn sort_uptake_stripes_on<I: StagedIndex>(
    cells: usize,
    total_written: usize,
    stripe_width: usize,
    stripe_shift: u32,
    stripe_mask: usize,
    stripe_count: usize,
    stripe_bases: &[usize],
    pkts_in: &[GrantPacket],
    idxs_in: &[I],
    pkts_out: &mut [GrantPacket],
    bins: &mut Bins,
    inv_shift: Option<u32>,
    workers: usize,
) -> Result<Option<Vec<[usize; INV_STRIPES]>>, CoreError> {
    const STACK_STRIPE_FAST: usize = 4_096;
    const STACK_STRIPE_BUCKETS: usize = 16_384;

    let b_parts = bins.parts_mut();
    if b_parts.offsets.len() > cells {
        b_parts.offsets.truncate(cells + 1);
    } else {
        b_parts.offsets.resize(cells + 1, 0);
    }
    b_parts.offsets[0] = 0;
    if b_parts.order.len() >= total_written {
        b_parts.order.truncate(total_written);
    } else {
        b_parts.order.resize(total_written, 0);
    }
    let direct_occ = b_parts.occupied.capacity() >= cells;
    if direct_occ {
        if b_parts.occupied.len() >= cells {
            b_parts.occupied.truncate(cells);
        } else {
            b_parts.occupied.resize(cells, 0);
        }
    } else {
        b_parts.occupied.clear();
    }

    struct StripeSortTask<'a, I> {
        stripe_idx: usize,
        bucket_base: usize,
        item_base: usize,
        pkts_in: &'a [GrantPacket],
        idxs_in: &'a [I],
        pkts_out: &'a mut [GrantPacket],
        order_out: &'a mut [u32],
        offsets_out: &'a mut [u32],
        occ_direct: &'a mut [u32],
        occ_len: usize,
        occupied: Vec<u32>,
        largest: u32,
        inv_counts: [usize; INV_STRIPES],
    }

    #[inline(always)]
    fn sort_stripe_with_counts<I: StagedIndex>(
        task: &mut StripeSortTask<'_, I>,
        counts: &mut [u32],
        stripe_mask: usize,
        direct_occ: bool,
        inv_shift: Option<u32>,
        inv_masked: bool,
        bin_name: &'static str,
    ) -> Result<(), CoreError> {
        #[expect(clippy::cast_possible_truncation, reason = "total_written <= u32::MAX")]
        let base_u32 = task.item_base as u32;
        let full_mask = stripe_mask < counts.len();
        if full_mask {
            let counts_full = &mut counts[..=stripe_mask];
            for pkt in task.pkts_in {
                counts_full[pkt.cell & stripe_mask] += 1;
            }
        } else {
            for pkt in task.pkts_in {
                counts[pkt.cell & stripe_mask] += 1;
            }
        }
        let mut local_run = 0_u32;
        let mut largest = 0_u32;
        if direct_occ {
            let mut occ_pos = 0_usize;
            for (local_b, (count_slot, out_off)) in counts
                .iter_mut()
                .zip(task.offsets_out.iter_mut())
                .enumerate()
            {
                let c = *count_slot;
                *count_slot = local_run;
                if c > 0 {
                    #[expect(clippy::cast_possible_truncation, reason = "cells <= u32::MAX")]
                    {
                        task.occ_direct[occ_pos] = (task.bucket_base + local_b) as u32;
                    }
                    occ_pos += 1;
                    largest = largest.max(c);
                    local_run += c;
                }
                *out_off = base_u32 + local_run;
            }
            task.occ_len = occ_pos;
        } else {
            let mut nonempty = 0_usize;
            for &c in counts.iter() {
                nonempty += usize::from(c > 0);
            }
            task.occupied
                .try_reserve_exact(nonempty)
                .map_err(|_| CoreError::AllocationFailed {
                    buffer: bin_name,
                    bytes: u64::try_from(nonempty.saturating_mul(std::mem::size_of::<u32>()))
                        .unwrap_or(u64::MAX),
                })?;
            for (local_b, (count_slot, out_off)) in counts
                .iter_mut()
                .zip(task.offsets_out.iter_mut())
                .enumerate()
            {
                let c = *count_slot;
                *count_slot = local_run;
                if c > 0 {
                    #[expect(clippy::cast_possible_truncation, reason = "cells <= u32::MAX")]
                    task.occupied.push((task.bucket_base + local_b) as u32);
                    largest = largest.max(c);
                    local_run += c;
                }
                *out_off = base_u32 + local_run;
            }
        }
        let out_len = task.pkts_out.len().min(task.order_out.len());
        let pkts_out = &mut task.pkts_out[..out_len];
        let order_out = &mut task.order_out[..out_len];
        let inv_counts = &mut task.inv_counts;
        if let Some(shift) = inv_shift {
            if full_mask && inv_masked {
                let counts_full = &mut counts[..=stripe_mask];
                for (pkt, &staged_idx) in task.pkts_in.iter().zip(task.idxs_in) {
                    let local_b = pkt.cell & stripe_mask;
                    let dst = counts_full[local_b] as usize;
                    counts_full[local_b] = (dst as u32) + 1;
                    let staged_u32 = staged_idx.into_u32();
                    pkts_out[dst] = *pkt;
                    order_out[dst] = staged_u32;
                    inv_counts[((staged_u32 as usize) >> shift) & (INV_STRIPES - 1)] += 1;
                }
            } else {
                for (pkt, &staged_idx) in task.pkts_in.iter().zip(task.idxs_in) {
                    let local_b = pkt.cell & stripe_mask;
                    let dst = counts[local_b] as usize;
                    counts[local_b] = (dst as u32) + 1;
                    let staged_u32 = staged_idx.into_u32();
                    pkts_out[dst] = *pkt;
                    order_out[dst] = staged_u32;
                    inv_counts[(staged_u32 as usize) >> shift] += 1;
                }
            }
        } else {
            for (pkt, &staged_idx) in task.pkts_in.iter().zip(task.idxs_in) {
                let local_b = pkt.cell & stripe_mask;
                let dst = counts[local_b] as usize;
                counts[local_b] = (dst as u32) + 1;
                pkts_out[dst] = *pkt;
                order_out[dst] = staged_idx.into_u32();
            }
        }
        task.largest = largest;
        Ok(())
    }

    #[cold]
    #[inline(never)]
    fn sort_stripe_heap<I: StagedIndex>(
        task: &mut StripeSortTask<'_, I>,
        b_len: usize,
        stripe_mask: usize,
        direct_occ: bool,
        inv_shift: Option<u32>,
        inv_masked: bool,
        bin_name: &'static str,
    ) -> Result<(), CoreError> {
        let mut heap_counts = Vec::new();
        heap_counts
            .try_reserve_exact(b_len)
            .map_err(|_| CoreError::AllocationFailed {
                buffer: bin_name,
                bytes: u64::try_from(b_len.saturating_mul(std::mem::size_of::<u32>()))
                    .unwrap_or(u64::MAX),
            })?;
        heap_counts.resize(b_len, 0);
        sort_stripe_with_counts(
            task,
            &mut heap_counts,
            stripe_mask,
            direct_occ,
            inv_shift,
            inv_masked,
            bin_name,
        )
    }

    // Separate frame (not `#[cold]`) so 1024x1024 grids (`b_len == 16_384`)
    // still get full hot `-O3` codegen while smaller grids (`<= 4_096`) keep a
    // 16 KiB stack frame in the worker closure.
    #[inline(never)]
    fn sort_stripe_wide<I: StagedIndex>(
        task: &mut StripeSortTask<'_, I>,
        b_len: usize,
        stripe_mask: usize,
        direct_occ: bool,
        inv_shift: Option<u32>,
        inv_masked: bool,
        bin_name: &'static str,
    ) -> Result<(), CoreError> {
        if b_len <= STACK_STRIPE_BUCKETS {
            let mut stack_counts = [0_u32; STACK_STRIPE_BUCKETS];
            sort_stripe_with_counts(
                task,
                &mut stack_counts[..b_len],
                stripe_mask,
                direct_occ,
                inv_shift,
                inv_masked,
                bin_name,
            )
        } else {
            sort_stripe_heap(
                task,
                b_len,
                stripe_mask,
                direct_occ,
                inv_shift,
                inv_masked,
                bin_name,
            )
        }
    }

    let mut sort_tasks = Vec::with_capacity(stripe_count);
    let mut rem_pkts_in = pkts_in;
    let mut rem_idxs_in = idxs_in;
    let mut rem_pkts_out = pkts_out;
    let mut rem_ord_out = b_parts.order.as_mut_slice();
    let mut rem_off_out = &mut b_parts.offsets[1..=cells];
    let mut rem_occ = if direct_occ {
        b_parts.occupied.as_mut_slice()
    } else {
        &mut []
    };
    for s in 0..stripe_count {
        let bucket_base = s << stripe_shift;
        let bucket_len = (cells - bucket_base).min(stripe_width);
        let item_base = stripe_bases[s];
        let item_len = stripe_bases[s + 1] - item_base;
        let (pi_head, pi_tail) = rem_pkts_in.split_at(item_len);
        rem_pkts_in = pi_tail;
        let (ii_head, ii_tail) = rem_idxs_in.split_at(item_len);
        rem_idxs_in = ii_tail;
        let (po_head, po_tail) = rem_pkts_out.split_at_mut(item_len);
        rem_pkts_out = po_tail;
        let (oo_head, oo_tail) = rem_ord_out.split_at_mut(item_len);
        rem_ord_out = oo_tail;
        let (off_head, off_tail) = rem_off_out.split_at_mut(bucket_len);
        rem_off_out = off_tail;
        let occ_direct = if direct_occ {
            let (occ_head, occ_tail) = rem_occ.split_at_mut(bucket_len);
            rem_occ = occ_tail;
            occ_head
        } else {
            &mut []
        };
        sort_tasks.push(StripeSortTask {
            stripe_idx: s,
            bucket_base,
            item_base,
            pkts_in: pi_head,
            idxs_in: ii_head,
            pkts_out: po_head,
            order_out: oo_head,
            offsets_out: off_head,
            occ_direct,
            occ_len: 0,
            occupied: Vec::new(),
            largest: 0,
            inv_counts: [0; INV_STRIPES],
        });
    }
    // Dispatch heaviest stripes first (LPT) so dense colonies start immediately
    // on P-cores while light/empty stripes fill the tail on E-cores; each task
    // writes disjoint output slices and `sort_tasks` is restored to ascending
    // `stripe_idx` order before compaction.
    sort_tasks.sort_unstable_by_key(|task| std::cmp::Reverse(task.pkts_in.len()));
    let bin_name = b_parts.name;
    let inv_masked =
        inv_shift.is_some_and(|shift| (total_written.saturating_sub(1) >> shift) < INV_STRIPES);
    flife_core::pool::try_parallel_tasks(
        workers,
        "sort uptake stripes",
        &mut sort_tasks,
        |_, task| {
            let b_len = task.offsets_out.len();
            #[expect(clippy::cast_possible_truncation, reason = "total_written <= u32::MAX")]
            let base_u32 = task.item_base as u32;
            if task.pkts_in.is_empty() {
                task.offsets_out.fill(base_u32);
                return Ok(());
            }
            if b_len <= STACK_STRIPE_FAST {
                let mut stack_counts = [0_u32; STACK_STRIPE_FAST];
                sort_stripe_with_counts(
                    task,
                    &mut stack_counts[..b_len],
                    stripe_mask,
                    direct_occ,
                    inv_shift,
                    inv_masked,
                    bin_name,
                )
            } else {
                sort_stripe_wide(
                    task,
                    b_len,
                    stripe_mask,
                    direct_occ,
                    inv_shift,
                    inv_masked,
                    bin_name,
                )
            }
        },
    )?;
    sort_tasks.sort_unstable_by_key(|task| task.stripe_idx);
    let mut bins_largest = 0_u32;
    let mut out_inv = inv_shift.map(|_| Vec::with_capacity(sort_tasks.len()));
    if direct_occ {
        let mut spans: Vec<(usize, usize)> = Vec::with_capacity(sort_tasks.len());
        for task in &sort_tasks {
            spans.push((task.bucket_base, task.occ_len));
            bins_largest = bins_largest.max(task.largest);
            if let Some(inv_vec) = out_inv.as_mut() {
                inv_vec.push(task.inv_counts);
            }
        }
        drop(sort_tasks);
        let mut total_occ = 0_usize;
        for (src_base, len) in spans {
            if len > 0 {
                if src_base != total_occ {
                    b_parts
                        .occupied
                        .copy_within(src_base..src_base + len, total_occ);
                }
                total_occ += len;
            }
        }
        b_parts.occupied.truncate(total_occ);
    } else {
        let mut fallback_occ = Vec::with_capacity(sort_tasks.len());
        for task in sort_tasks {
            bins_largest = bins_largest.max(task.largest);
            if let Some(inv_vec) = out_inv.as_mut() {
                inv_vec.push(task.inv_counts);
            }
            fallback_occ.push(task.occupied);
        }
        for occ in &fallback_occ {
            b_parts.occupied.extend_from_slice(occ);
        }
    }
    *b_parts.largest = bins_largest as usize;
    Ok(out_inv)
}

/// Branchless, zero-allocation 2-pass parallel permutation inverse
/// `inv[bins_order[pkt_idx]] = pkt_idx` using pre-allocated 64-bit `scratch`
/// (`grants.rank`) to pack `(staged_idx << 32) | pkt_idx` into `<= 32`
/// L2-resident stripes. Reads `bins_order` once (6.4 MB at 400k) instead of
/// `32×` with zero branch mispredictions.
#[expect(
    clippy::too_many_arguments,
    reason = "internal helper taking precomputed stripe histograms and pre-allocated 64-bit scratch"
)]
fn invert_bins_order_packed_on(
    bins_order: &[u32],
    cell_stripe_bases: &[usize],
    cell_stripe_inv_counts: &[[usize; INV_STRIPES]],
    inv_width: usize,
    inv_shift: u32,
    scratch: &mut [usize],
    inv: &mut [u32],
    workers: usize,
) -> Result<(), CoreError> {
    let items = bins_order.len();
    let inv_stripe_count = items.div_ceil(inv_width);
    let inv_mask = inv_width - 1;
    let cell_stripes = cell_stripe_inv_counts.len();

    // Keep up to 64 independent cell stripes as separate scatter tasks (no
    // coalescing to 32) so 24 P-cores + 8 E-cores work-steal smoothly, and
    // dispatch heaviest chunks first (LPT) after carving disjoint slices.
    const MAX_INV_CHUNKS: usize = 64;
    let stripes_per_chunk = cell_stripes.div_ceil(MAX_INV_CHUNKS).max(1);
    struct InvScatterChunk<'a> {
        pkt_base: usize,
        order_in: &'a [u32],
        counts: [usize; INV_STRIPES],
        dsts: Vec<&'a mut [usize]>,
    }
    let mut chunks = Vec::with_capacity(cell_stripes);
    let mut s = 0_usize;
    while s < cell_stripes {
        let s_end = (s + stripes_per_chunk).min(cell_stripes);
        let pkt_base = cell_stripe_bases[s];
        let pkt_end = cell_stripe_bases[s_end];
        if pkt_end > pkt_base {
            let mut counts = [0_usize; INV_STRIPES];
            for row in &cell_stripe_inv_counts[s..s_end] {
                for is in 0..inv_stripe_count {
                    counts[is] += row[is];
                }
            }
            chunks.push(InvScatterChunk {
                pkt_base,
                order_in: &bins_order[pkt_base..pkt_end],
                counts,
                dsts: Vec::with_capacity(inv_stripe_count),
            });
        }
        s = s_end;
    }

    let mut inv_stripe_bases = [0_usize; INV_STRIPES + 1];
    for is in 0..inv_stripe_count {
        let mut sum = 0_usize;
        for c in &chunks {
            sum += c.counts[is];
        }
        inv_stripe_bases[is + 1] = inv_stripe_bases[is] + sum;
    }

    // Pass A: scatter packed `(staged_u32 << 32) | pkt_idx` into 32 stripes in `scratch`.
    {
        let mut rem_scratch = &mut scratch[..items];
        for is in 0..inv_stripe_count {
            let s_len = inv_stripe_bases[is + 1] - inv_stripe_bases[is];
            let (mut s_slice, tail) = rem_scratch.split_at_mut(s_len);
            rem_scratch = tail;
            for chunk in &mut chunks {
                let count = chunk.counts[is];
                let (head, rest) = s_slice.split_at_mut(count);
                s_slice = rest;
                chunk.dsts.push(head);
            }
        }
        chunks.sort_unstable_by_key(|c| std::cmp::Reverse(c.order_in.len()));
        flife_core::pool::parallel_tasks(
            workers,
            "invert uptake scatter",
            &mut chunks,
            |_, chunk| {
                let mut cursors = [0_usize; INV_STRIPES];
                let base_pkt = chunk.pkt_base;
                for (off, &staged_u32) in chunk.order_in.iter().enumerate() {
                    let is = (staged_u32 as usize) >> inv_shift;
                    let pos = cursors[is];
                    cursors[is] = pos + 1;
                    chunk.dsts[is][pos] = ((staged_u32 as usize) << 32) | (base_pkt + off);
                }
            },
        )?;
    }

    // Pass B: branchless L2-resident scatter from each packed stripe into `inv`.
    let mut write_tasks: Vec<(&[usize], &mut [u32])> = Vec::with_capacity(inv_stripe_count);
    let mut rem_in = &scratch[..items];
    let mut rem_out = &mut inv[..items];
    for is in 0..inv_stripe_count {
        let s_len = inv_stripe_bases[is + 1] - inv_stripe_bases[is];
        let (in_head, in_tail) = rem_in.split_at(s_len);
        rem_in = in_tail;
        let out_len = inv_width.min(rem_out.len());
        let (out_head, out_tail) = rem_out.split_at_mut(out_len);
        rem_out = out_tail;
        if !in_head.is_empty() {
            write_tasks.push((in_head, out_head));
        }
    }
    write_tasks.sort_unstable_by_key(|(in_packed, _)| std::cmp::Reverse(in_packed.len()));
    flife_core::pool::parallel_tasks(
        workers,
        "invert uptake write",
        &mut write_tasks,
        |_, (in_packed, out_inv)| {
            for &packed in *in_packed {
                let local_staged = (packed >> 32) & inv_mask;
                #[expect(
                    clippy::cast_possible_truncation,
                    reason = "low 32 bits store pkt_idx < items <= u32::MAX"
                )]
                {
                    out_inv[local_staged] = packed as u32;
                }
            }
        },
    )
}

/// Check whether `demands` is in strictly ascending organism order, splitting
/// the scan across `workers` threads for large populations.
fn demands_strictly_ascending_on(demands: &[Demand], workers: usize) -> Result<bool, CoreError> {
    if demands.len() < 2 {
        return Ok(true);
    }
    if workers <= 1 || demands.len() < 16_384 {
        return Ok(demands
            .windows(2)
            .all(|pair| pair[0].organism < pair[1].organism));
    }
    let chunks = workers.min(demands.len().div_ceil(4_096)).clamp(1, 32);
    let chunk_len = demands.len().div_ceil(chunks);
    let mut tasks: Vec<(&[Demand], bool)> = demands
        .chunks(chunk_len)
        .map(|slice| (slice, true))
        .collect();
    flife_core::pool::parallel_tasks(
        workers,
        "check demand order",
        &mut tasks,
        |_, (slice, ok)| {
            *ok = slice
                .windows(2)
                .all(|pair| pair[0].organism < pair[1].organism);
        },
    )?;
    if tasks.iter().any(|&(_, ok)| !ok) {
        return Ok(false);
    }
    for pair in tasks.windows(2) {
        if let (Some(left), Some(right)) = (pair[0].0.last(), pair[1].0.first())
            && left.organism >= right.organism
        {
            return Ok(false);
        }
    }
    Ok(true)
}

/// Invert the permutation `bins_order[pkt_idx] = staged_idx` into
/// `inv[staged_idx] = pkt_idx` across L2-resident output bands in parallel
/// with zero heap allocation.
fn invert_bins_order_on(
    bins_order: &[u32],
    inv: &mut [u32],
    workers: usize,
) -> Result<(), CoreError> {
    let items = bins_order.len();
    if items == 0 {
        return Ok(());
    }
    let band_count = workers.min(items.div_ceil(16_384)).clamp(1, 32);
    if band_count <= 1 {
        for (pkt_idx, &staged_u32) in bins_order.iter().enumerate() {
            if let Some(slot) = inv.get_mut(staged_u32 as usize) {
                #[expect(
                    clippy::cast_possible_truncation,
                    reason = "pkt_idx < items <= u32::MAX"
                )]
                {
                    *slot = pkt_idx as u32;
                }
            }
        }
        return Ok(());
    }
    let band_len = items.div_ceil(band_count);
    let mut bands: Vec<(usize, &mut [u32])> = inv
        .chunks_mut(band_len)
        .enumerate()
        .map(|(idx, slice)| (idx * band_len, slice))
        .collect();
    flife_core::pool::parallel_tasks(
        workers,
        "invert uptake order",
        &mut bands,
        |_, (base, dst)| {
            #[expect(
                clippy::cast_possible_truncation,
                reason = "base and dst.len() are bounded by u32::MAX"
            )]
            let (base_u32, len_u32) = (*base as u32, dst.len() as u32);
            for (pkt_idx, &staged_u32) in bins_order.iter().enumerate() {
                let rel = staged_u32.wrapping_sub(base_u32);
                if rel < len_u32 {
                    #[expect(
                        clippy::cast_possible_truncation,
                        reason = "pkt_idx < items <= u32::MAX"
                    )]
                    {
                        dst[rel as usize] = pkt_idx as u32;
                    }
                }
            }
        },
    )
}

/// Check `demands` and stage their packets in identity order, using up to
/// `workers` threads on the ascending `grid-cic-v1` fast path with zero extra
/// heap allocation (reusing `grants.staged`'s pre-reserved `4 * organisms` room).
fn stage_on(
    grid: &FieldGrid,
    kernel: ExchangeKernel,
    demands: &[Demand],
    grants: &mut Grants,
    workers: usize,
) -> Result<(), CoreError> {
    if demands.len() > grants.organisms {
        return Err(CoreError::BudgetExhausted {
            budget: UPTAKE_PACKETS,
            required: u64::try_from(demands.len()).unwrap_or(u64::MAX),
            available: u64::try_from(grants.organisms).unwrap_or(u64::MAX),
        });
    }
    let strictly_ascending = demands
        .windows(2)
        .all(|pair| pair[0].organism < pair[1].organism);
    if strictly_ascending {
        if workers > 1 && demands.len() >= 4_096 && kernel.is_grid_cic() {
            let max_packets = demands
                .len()
                .checked_mul(PACKETS_PER_DEMAND as usize)
                .ok_or(CoreError::Overflow {
                    quantity: UPTAKE_PACKETS,
                })?;
            if grants.staged.len() >= max_packets {
                grants.staged.truncate(max_packets);
            } else {
                grants.staged.resize(
                    max_packets,
                    GrantPacket {
                        cell: 0,
                        organism: OrganismId::new(0),
                        demand: 0,
                        requested: 0.0,
                        granted: 0.0,
                    },
                );
            }
            let tile_count = workers
                .saturating_mul(4)
                .min(64)
                .min(demands.len().div_ceil(512))
                .max(1);
            let tile_demands = demands.len().div_ceil(tile_count);
            struct StageTile<'a> {
                base_demand: usize,
                demands: &'a [Demand],
                out: &'a mut [GrantPacket],
                written: usize,
            }
            let mut tiles = Vec::with_capacity(tile_count);
            let mut rem_out = grants.staged.as_mut_slice();
            for (t_idx, d_chunk) in demands.chunks(tile_demands).enumerate() {
                let cap = d_chunk.len() * PACKETS_PER_DEMAND as usize;
                let (out_head, out_tail) = rem_out.split_at_mut(cap);
                rem_out = out_tail;
                tiles.push(StageTile {
                    base_demand: t_idx * tile_demands,
                    demands: d_chunk,
                    out: out_head,
                    written: 0,
                });
            }
            flife_core::pool::try_parallel_tasks(
                workers,
                "stage uptake packets",
                &mut tiles,
                |_, tile| {
                    let mut cursor = 0_usize;
                    for (offset, demand) in tile.demands.iter().enumerate() {
                        if !demand.amount.is_finite() || demand.amount < 0.0 {
                            return Err(CoreError::NumericalInvalid {
                                quantity: "uptake demand",
                                detail: format!(
                                    "organism {} requests {}",
                                    demand.organism.get(),
                                    demand.amount
                                ),
                            });
                        }
                        let stencil = ExchangeStencil::at(grid, demand.position)?;
                        let index = tile.base_demand + offset;
                        for (&cell, &weight) in stencil.cells().iter().zip(stencil.weights()) {
                            let requested = demand.amount * weight;
                            if requested > 0.0 {
                                tile.out[cursor] = GrantPacket {
                                    cell,
                                    organism: demand.organism,
                                    demand: index,
                                    requested,
                                    granted: 0.0,
                                };
                                cursor += 1;
                            }
                        }
                    }
                    tile.written = cursor;
                    Ok(())
                },
            )?;
            let spans: Vec<(usize, usize)> = tiles
                .iter()
                .map(|tile| (tile.base_demand * PACKETS_PER_DEMAND as usize, tile.written))
                .collect();
            drop(tiles);
            let mut total_written = 0_usize;
            for (src_start, count) in spans {
                if count > 0 && src_start != total_written {
                    grants
                        .staged
                        .copy_within(src_start..src_start + count, total_written);
                }
                total_written += count;
            }
            grants.staged.truncate(total_written);
            return Ok(());
        }
        grants.staged.clear();
        for (index, demand) in demands.iter().enumerate() {
            stage_demand(
                grid,
                kernel,
                index,
                demand,
                &mut grants.exchange,
                &mut grants.staged,
            )?;
        }
        return Ok(());
    }
    grants.staged.clear();
    stage_unsorted(grid, kernel, demands, grants)
}

/// Check `demands` and stage their packets in identity order on one thread.
fn stage(
    grid: &FieldGrid,
    kernel: ExchangeKernel,
    demands: &[Demand],
    grants: &mut Grants,
) -> Result<(), CoreError> {
    stage_on(grid, kernel, demands, grants, 1)
}

fn stage_unsorted(
    grid: &FieldGrid,
    kernel: ExchangeKernel,
    demands: &[Demand],
    grants: &mut Grants,
) -> Result<(), CoreError> {
    grants.identities.extend(
        demands
            .iter()
            .enumerate()
            .map(|(index, demand)| (demand.organism, index)),
    );
    grants.identities.sort_unstable();
    if let Some(pair) = grants
        .identities
        .windows(2)
        .find(|pair| pair[0].0 == pair[1].0)
    {
        return Err(CoreError::StateConflict {
            operation: "uptake demand",
            detail: format!(
                "organism {} demands twice (entries {} and {}); an organism cannot be granted the same tick twice",
                pair[0].0.get(),
                pair[0].1,
                pair[1].1
            ),
        });
    }
    // Stage packets in identity order. An organism's footprint names each
    // cell at most once, so grouping them by cell gives (cell, identity)
    // order.
    for &(_, index) in &grants.identities {
        let Some(demand) = demands.get(index) else {
            continue;
        };
        if let Err(error) = stage_demand(
            grid,
            kernel,
            index,
            demand,
            &mut grants.exchange,
            &mut grants.staged,
        ) {
            // Report the first invalid demand in the order given.
            return Err(demands
                .iter()
                .find_map(|item| check_demand(grid, kernel, item, &mut grants.exchange).err())
                .unwrap_or(error));
        }
    }
    Ok(())
}

/// Group the staged packets by cell, in identity order within each cell,
/// into [`Grants::packets`].
fn group_packets(grid: &FieldGrid, grants: &mut Grants, workers: usize) -> Result<(), CoreError> {
    let Grants {
        staged,
        bins,
        packets,
        ..
    } = grants;
    let cells = usize::try_from(grid.cell_count()).map_err(|_| CoreError::Overflow {
        quantity: UPTAKE_PACKETS,
    })?;
    bins.group_on(cells, staged.len(), workers, |at| {
        staged.get(at).map_or(usize::MAX, |packet| packet.cell)
    })?;
    let order = bins.order();
    let items = order.len();
    let runs = workers.min(items / UPTAKE_PACKETS_PER_RUN).max(1);
    if runs == 1 {
        packets.clear();
        packets.extend(
            order
                .iter()
                .filter_map(|&at| staged.get(at as usize).copied()),
        );
    } else {
        if packets.len() >= items {
            packets.truncate(items);
        } else {
            packets.resize(
                items,
                GrantPacket {
                    cell: 0,
                    organism: OrganismId::new(0),
                    demand: 0,
                    requested: 0.0,
                    granted: 0.0,
                },
            );
        }
        let staged_ref: &[GrantPacket] = staged;
        flife_core::pool::parallel_chunks_mut(
            workers,
            "group uptake packets",
            packets.as_mut_slice(),
            UPTAKE_PACKETS_PER_RUN,
            |start, dst_chunk| {
                let ord_chunk = &order[start..start + dst_chunk.len()];
                for (&at, dst) in ord_chunk.iter().zip(dst_chunk) {
                    if let Some(&pkt) = staged_ref.get(at as usize) {
                        *dst = pkt;
                    }
                }
            },
        )?;
    }
    Ok(())
}

/// A footprint cell's energy in `energy`.
fn cell_energy(energy: &[f32], cell: usize) -> Result<f32, CoreError> {
    energy
        .get(cell)
        .copied()
        .ok_or_else(|| CoreError::LayoutMismatch {
            buffer: "field",
            detail: format!("exchange cell {cell} is not in this field"),
        })
}

/// The resolution's totals, cell by cell in ascending order.
#[derive(Debug, Default)]
struct Tally {
    summary: UptakeSummary,
    requested: CompensatedSum,
    granted: CompensatedSum,
}

impl Tally {
    fn record(&mut self, debit: &CellDebit, length: usize) {
        let summary = &mut self.summary;
        self.requested.add(debit.demanded);
        self.granted.add(debit.granted);
        summary.cells += 1;
        summary.contended_cells += usize::from(debit.contended);
        summary.drained_cells += usize::from(debit.granted > 0.0 && debit.energy_after == 0.0);
        summary.largest_cell_packets = summary.largest_cell_packets.max(length);
    }
}

/// Each demand's total and the summary, once every cell is resolved.
///
/// When `workers > 1` on large worlds, partitions `grants.totals` into
/// L1D-resident demand bands and scans `&grants.packets` in ascending (cell)
/// order per band, preserving bit-identical `add_down` order with zero extra
/// allocation.
fn finish(
    grid: FieldGrid,
    demands: usize,
    grants: &mut Grants,
    tally: Tally,
    workers: usize,
) -> Result<UptakeSummary, CoreError> {
    let mut summary = tally.summary;
    summary.requested = tally.requested.value();
    summary.granted = tally.granted.value();
    let parallel_workers = workers.min(8);
    if parallel_workers > 1 && demands >= 4_096 && grants.packets.len() >= 8_192 {
        if grants.totals.len() >= demands {
            grants.totals.truncate(demands);
        } else {
            grants.totals.resize(demands, 0.0);
        }
        let packets: &[GrantPacket] = &grants.packets;
        let band_len = demands.div_ceil(parallel_workers);
        let mut bands: Vec<(usize, &mut [f64])> = grants
            .totals
            .chunks_mut(band_len)
            .enumerate()
            .map(|(i, slice)| (i * band_len, slice))
            .collect();
        flife_core::pool::parallel_tasks(
            parallel_workers,
            "sum uptake totals",
            &mut bands,
            |_, (d_start, dst)| {
                let start = *d_start;
                dst.fill(0.0);
                for packet in packets {
                    if let Some(slot) = dst.get_mut(packet.demand.wrapping_sub(start)) {
                        *slot = add_down(*slot, packet.granted);
                    }
                }
            },
        )?;
    } else {
        grants.totals.clear();
        grants.totals.resize(demands, 0.0);
        for packet in &grants.packets {
            let total = &mut grants.totals[packet.demand];
            *total = add_down(*total, packet.granted);
        }
    }
    grants.summary = summary;
    grants.grid = Some(grid);
    Ok(summary)
}

/// Group `grants.packets` into `by_demand` (unless already built directly by
/// [`stage_and_group_cic_parallel`]) and, when `compute_totals` is true,
/// compute `grants.totals` directly from each demand's bucket across all
/// `workers` — 0-ULP bit-identical to [`finish`].
#[expect(
    clippy::too_many_arguments,
    reason = "internal helper finishing uptake resolution with optional pre-built by_demand and totals toggle"
)]
fn finish_with_by_demand(
    grid: FieldGrid,
    demands: usize,
    grants: &mut Grants,
    by_demand: &mut Bins,
    by_demand_ready: bool,
    compute_totals: bool,
    tally: Tally,
    workers: usize,
) -> Result<UptakeSummary, CoreError> {
    let mut summary = tally.summary;
    summary.requested = tally.requested.value();
    summary.granted = tally.granted.value();
    let packets: &[GrantPacket] = &grants.packets;
    if !by_demand_ready {
        by_demand.group_on(demands, packets.len(), workers, |at| {
            packets.get(at).map_or(usize::MAX, |packet| packet.demand)
        })?;
    }
    if !compute_totals {
        grants.totals.clear();
        grants.summary = summary;
        grants.grid = Some(grid);
        return Ok(summary);
    }
    if grants.totals.len() >= demands {
        grants.totals.truncate(demands);
    } else {
        grants.totals.resize(demands, 0.0);
    }
    if workers > 1 && demands >= 4_096 && !packets.is_empty() {
        let chunk_len = demands.div_ceil(workers.saturating_mul(2)).max(1_024);
        let by_demand_ref: &Bins = by_demand;
        flife_core::pool::parallel_chunks_mut(
            workers,
            "sum uptake totals",
            grants.totals.as_mut_slice(),
            chunk_len,
            |start, dst| {
                for (offset, slot) in dst.iter_mut().enumerate() {
                    let mut total = 0.0;
                    for &at in by_demand_ref.bucket(start + offset) {
                        if let Some(packet) = packets.get(at as usize) {
                            total = add_down(total, packet.granted);
                        }
                    }
                    *slot = total;
                }
            },
        )?;
    } else {
        for (demand_idx, slot) in grants.totals.iter_mut().enumerate() {
            let mut total = 0.0;
            for &at in by_demand.bucket(demand_idx) {
                if let Some(packet) = packets.get(at as usize) {
                    total = add_down(total, packet.granted);
                }
            }
            *slot = total;
        }
    }
    grants.summary = summary;
    grants.grid = Some(grid);
    Ok(summary)
}

/// A cell's grant under `cell-quantum-largest-remainder-v1`, from its
/// energy and demand.
#[derive(Debug, Clone, Copy)]
struct CellTarget {
    /// `Q_c`.
    quantum: f64,
    /// `n_c`.
    quanta: u64,
    /// `A_c > e_c`.
    contended: bool,
    /// `K_c`: every quantum when contended, else the demand in quanta
    /// rounded to even and at most `n_c`.
    target: u64,
    /// What a packet's request is multiplied by for its ideal share in
    /// quanta.
    scale: f64,
}

fn cell_target(energy: f32, demanded: f64) -> CellTarget {
    let contended = demanded > f64::from(energy);
    let (quantum, quanta) = quanta_of(energy);
    if quanta == 0 {
        return CellTarget {
            quantum,
            quanta,
            contended,
            target: 0,
            scale: 0.0,
        };
    }
    // `quanta < 2^24`, so these conversions are exact.
    let whole = quanta as f64;
    let (target, scale) = if contended {
        (quanta, whole / demanded)
    } else {
        // Uncontended: `A_c ≤ e_c`, so the rounded quotient is at most
        // `n_c`; `min` guards the edge.
        let ideal = (demanded / quantum).round_ties_even().min(whole);
        (ideal as u64, 1.0 / quantum)
    };
    CellTarget {
        quantum,
        quanta,
        contended,
        target,
        scale,
    }
}

/// The debit of a cell that grants its target.
fn debit_of(cell: usize, energy: f32, demanded: f64, at: &CellTarget) -> CellDebit {
    if at.quanta == 0 {
        return CellDebit {
            cell,
            energy_before: energy,
            energy_after: energy,
            demanded,
            granted: 0.0,
            contended: at.contended,
        };
    }
    CellDebit {
        cell,
        energy_before: energy,
        // `(n_c − K_c) Q_c` is an integer below 2^24 times a power of two
        // at least 2^-149, so it is exact in F32.
        energy_after: ((at.quanta - at.target) as f64 * at.quantum) as f32,
        demanded,
        granted: at.target as f64 * at.quantum,
        contended: at.contended,
    }
}

/// A cell's energy as the resolver admits it.
fn check_energy(cell: usize, energy: f32) -> Result<(), CoreError> {
    if !energy.is_finite() || energy < 0.0 {
        return Err(CoreError::NumericalInvalid {
            quantity: "field energy",
            detail: format!("cell {cell} holds {energy}"),
        });
    }
    Ok(())
}

/// Cells with at most this many competing packets resolve in a compact 128-byte
/// stack buffer without touching the 32-packet buffer or heap.
const STACK_CELL_SMALL: usize = 8;

/// Cells with at most this many competing packets resolve on the stack with
/// zero heap allocation.
const STACK_CELL_PACKETS: usize = 32;

/// Resolve one cell's packets, which are in identity order.
#[expect(
    clippy::too_many_lines,
    reason = "specialized fast paths for 1-packet, 2-packet, <=8-packet, and deficit/surplus==1 cells preserving 0-ULP exact largest-remainder allocation"
)]
pub(crate) fn resolve_cell(
    packets: &mut [GrantPacket],
    cell: usize,
    energy: f32,
    shares_buf: &mut Vec<Share>,
    rank_buf: &mut Vec<usize>,
) -> Result<CellDebit, CoreError> {
    check_energy(cell, energy)?;
    let len = packets.len();
    let demanded = if len == 1 {
        // `0.0 + (-0.0) == +0.0`, matching `CompensatedSum::ZERO.add(-0.0)`.
        0.0 + packets[0].requested
    } else {
        let mut demand = CompensatedSum::ZERO;
        for packet in packets.iter() {
            demand.add(packet.requested);
        }
        demand.value()
    };
    if !demanded.is_finite() || demanded < 0.0 {
        return Err(CoreError::NumericalInvalid {
            quantity: "cell uptake demand",
            detail: format!("cell {cell} demand sum {demanded} is not finite and nonnegative"),
        });
    }
    let at = cell_target(energy, demanded);
    if at.quanta == 0 || len == 0 {
        return Ok(debit_of(cell, energy, demanded, &at));
    }
    let CellTarget {
        quantum,
        target,
        scale,
        ..
    } = at;

    // 1-packet fast path: all `target` quanta go to the sole packet (0-ULP
    // identical to floor + deficit/surplus adjustment with zero stack init).
    if len == 1 {
        packets[0].granted = target as f64 * quantum;
        return Ok(debit_of(cell, energy, demanded, &at));
    }

    // 2-packet register-only fast path: zero stack arrays and zero sorting.
    if len == 2 {
        let ideal0 = packets[0].requested * scale;
        let floor0 = ideal0.floor();
        let mut q0 = floor0 as u64;
        let r0 = ideal0 - floor0;
        let ideal1 = packets[1].requested * scale;
        let floor1 = ideal1.floor();
        let mut q1 = floor1 as u64;
        let r1 = ideal1 - floor1;
        let floors = q0 + q1;
        if floors < target {
            let deficit = target - floors;
            let both = deficit >> 1;
            q0 += both;
            q1 += both;
            if (deficit & 1) != 0 {
                // Largest remainder first; ties to lower identity (`0`).
                if r1.total_cmp(&r0).is_gt() {
                    q1 += 1;
                } else {
                    q0 += 1;
                }
            }
        } else if floors > target {
            // Smallest remainder first; ties to higher identity (`1`).
            let mut surplus = floors - target;
            let mut qs = [q0, q1];
            let order = if r0.total_cmp(&r1).is_lt() {
                [0_usize, 1_usize]
            } else {
                [1_usize, 0_usize]
            };
            while surplus > 0 {
                for idx in order {
                    if surplus == 0 {
                        break;
                    }
                    if qs[idx] > 0 {
                        qs[idx] -= 1;
                        surplus -= 1;
                    }
                }
            }
            q0 = qs[0];
            q1 = qs[1];
        }
        packets[0].granted = q0 as f64 * quantum;
        packets[1].granted = q1 as f64 * quantum;
        return Ok(debit_of(cell, energy, demanded, &at));
    }

    // Compact `3..=8` packet stack fast path (128 B shares + 8 B u8 rank vs
    // 768 B full stack buffer), with O(len) single-pass scans for deficit/surplus == 1.
    if len <= STACK_CELL_SMALL {
        let mut stack_shares = [Share {
            quanta: 0,
            remainder: 0.0,
        }; STACK_CELL_SMALL];
        let shares = &mut stack_shares[..len];
        let mut floors = 0_u64;
        for (share, packet) in shares.iter_mut().zip(packets.iter()) {
            let ideal = packet.requested * scale;
            let floor = ideal.floor();
            let q = floor as u64;
            floors += q;
            *share = Share {
                quanta: q,
                remainder: ideal - floor,
            };
        }
        if floors != target {
            if floors < target {
                let deficit = target - floors;
                if deficit == 1 {
                    let mut best = 0_usize;
                    let mut best_rem = shares[0].remainder;
                    for (i, share) in shares.iter().enumerate().skip(1) {
                        if share.remainder.total_cmp(&best_rem).is_gt() {
                            best = i;
                            best_rem = share.remainder;
                        }
                    }
                    shares[best].quanta += 1;
                } else {
                    let mut rank_buf_u8 = [0_u8, 1, 2, 3, 4, 5, 6, 7];
                    let rank = &mut rank_buf_u8[..len];
                    rank.sort_unstable_by(|&a, &b| {
                        shares[b as usize]
                            .remainder
                            .total_cmp(&shares[a as usize].remainder)
                            .then(a.cmp(&b))
                    });
                    let mut rem_def = deficit;
                    while rem_def > 0 {
                        for &index in rank.iter() {
                            if rem_def == 0 {
                                break;
                            }
                            shares[index as usize].quanta += 1;
                            rem_def -= 1;
                        }
                    }
                }
            } else {
                let surplus = floors - target;
                if surplus == 1 {
                    let mut best: Option<(usize, f64)> = None;
                    for (i, share) in shares.iter().enumerate() {
                        if share.quanta > 0
                            && best.is_none_or(|(_, best_rem)| {
                                share.remainder.total_cmp(&best_rem).is_le()
                            })
                        {
                            best = Some((i, share.remainder));
                        }
                    }
                    if let Some((idx, _)) = best {
                        shares[idx].quanta -= 1;
                    }
                } else {
                    let mut rank_buf_u8 = [0_u8, 1, 2, 3, 4, 5, 6, 7];
                    let rank = &mut rank_buf_u8[..len];
                    rank.sort_unstable_by(|&a, &b| {
                        shares[a as usize]
                            .remainder
                            .total_cmp(&shares[b as usize].remainder)
                            .then(b.cmp(&a))
                    });
                    let mut rem_sur = surplus;
                    while rem_sur > 0 {
                        for &index in rank.iter() {
                            if rem_sur == 0 {
                                break;
                            }
                            if shares[index as usize].quanta > 0 {
                                shares[index as usize].quanta -= 1;
                                rem_sur -= 1;
                            }
                        }
                    }
                }
            }
        }
        for (packet, share) in packets.iter_mut().zip(shares.iter()) {
            packet.granted = share.quanta as f64 * quantum;
        }
        return Ok(debit_of(cell, energy, demanded, &at));
    }

    let mut stack_shares = [Share {
        quanta: 0,
        remainder: 0.0,
    }; STACK_CELL_PACKETS];
    let mut stack_rank = [0_usize; STACK_CELL_PACKETS];
    let (shares, rank): (&mut [Share], &mut [usize]) = if len <= STACK_CELL_PACKETS {
        (&mut stack_shares[..len], &mut stack_rank[..len])
    } else {
        shares_buf.resize(
            len,
            Share {
                quanta: 0,
                remainder: 0.0,
            },
        );
        rank_buf.resize(len, 0);
        (&mut shares_buf[..len], &mut rank_buf[..len])
    };

    let mut floors = 0_u64;
    for (i, packet) in packets.iter().enumerate() {
        let ideal = packet.requested * scale;
        let floor = ideal.floor();
        // `ideal ≤ n_c (1 + rounding) < 2^25`.
        let share = floor as u64;
        floors += share;
        shares[i] = Share {
            quanta: share,
            remainder: ideal - floor,
        };
    }
    if floors != target {
        if floors < target {
            let deficit = target - floors;
            if deficit == 1 {
                let mut best = 0_usize;
                let mut best_rem = shares[0].remainder;
                for (i, share) in shares.iter().enumerate().skip(1) {
                    if share.remainder.total_cmp(&best_rem).is_gt() {
                        best = i;
                        best_rem = share.remainder;
                    }
                }
                shares[best].quanta += 1;
            } else {
                award_largest_remainders(shares, rank, deficit);
            }
        } else {
            let mut surplus = floors - target;
            if surplus == 1 {
                let mut best: Option<(usize, f64)> = None;
                for (i, share) in shares.iter().enumerate() {
                    if share.quanta > 0
                        && best.is_none_or(|(_, best_rem)| {
                            share.remainder.total_cmp(&best_rem).is_le()
                        })
                    {
                        best = Some((i, share.remainder));
                    }
                }
                if let Some((idx, _)) = best {
                    shares[idx].quanta -= 1;
                }
            } else {
                for (i, slot) in rank.iter_mut().enumerate() {
                    *slot = i;
                }
                // Smallest remainder first; ties to the higher identity.
                rank.sort_unstable_by(|&a, &b| {
                    shares[a]
                        .remainder
                        .total_cmp(&shares[b].remainder)
                        .then(b.cmp(&a))
                });
                while surplus > 0 {
                    for &index in rank.iter() {
                        if surplus == 0 {
                            break;
                        }
                        if shares[index].quanta > 0 {
                            shares[index].quanta -= 1;
                            surplus -= 1;
                        }
                    }
                }
            }
        }
    }
    for (packet, share) in packets.iter_mut().zip(shares.iter()) {
        packet.granted = share.quanta as f64 * quantum;
    }
    Ok(debit_of(cell, energy, demanded, &at))
}

/// Award whole quanta to a nonempty cell in largest-remainder order.
fn award_largest_remainders(shares: &mut [Share], rank: &mut [usize], mut deficit: u64) {
    // A complete round gives every packet one quantum, regardless of order.
    let count = shares.len() as u64;
    if deficit >= count {
        let rounds = deficit / count;
        for share in shares.iter_mut() {
            share.quanta += rounds;
        }
        deficit %= count;
    }
    if deficit == 0 {
        return;
    }
    let extra = deficit as usize;
    // With identical remainders, packets are already in tie-break order.
    let first = shares[0].remainder.to_bits();
    if shares.iter().all(|s| s.remainder.to_bits() == first) {
        for share in &mut shares[..extra] {
            share.quanta += 1;
        }
        return;
    }
    for (i, slot) in rank.iter_mut().enumerate() {
        *slot = i;
    }
    // Only membership in the winning group matters. The index tie-break
    // follows organism identity and makes the set unique at the cutoff.
    let (winners, _, _) = rank.select_nth_unstable_by(extra, |&a, &b| {
        shares[b]
            .remainder
            .total_cmp(&shares[a].remainder)
            .then(a.cmp(&b))
    });
    for &index in winners.iter() {
        shares[index].quanta += 1;
    }
}

/// A nonnegative F32 energy as `(Q, n)` with `energy = n Q` exactly: `Q` is
/// its unit in the last place and `n < 2^24`.
fn quanta_of(energy: f32) -> (f64, u64) {
    let bits = energy.to_bits();
    let exponent = (bits >> 23) & 0xff;
    let fraction = u64::from(bits & 0x7f_ffff);
    let quanta = if exponent == 0 {
        fraction
    } else {
        fraction | 0x80_0000
    };
    // `Q = 2^(max(exponent, 1) − 150)`: biased F64 exponent
    // `max(exponent, 1) + 873`.
    let quantum = f64::from_bits(u64::from(exponent.max(1) + 873) << 52);
    (quantum, quanta)
}

/// Debit `field` by `grants`: each cell's energy becomes its debit's
/// `energy_after`, and its moment is scaled by `e'_c/e_c` (exactly zero when
/// the cell is drained). Returns the energy debited. This is
/// [`apply_grants_on`] on one thread.
///
/// # Errors
/// As [`apply_grants_on`].
pub fn apply_grants(field: &mut FieldState, grants: &mut Grants) -> Result<f64, CoreError> {
    apply_grants_on(field, grants, 1)
}

/// [`apply_grants`] on at most `workers` threads: this one and scoped
/// workers it joins before returning. Every check runs first, on this
/// thread, and the energy plane is written here. The moment planes are then
/// split into contiguous runs of whole planes, one run per thread, and each
/// plane is written exactly as one thread writes it. A cell's new values
/// depend only on its debit and its own old values, so the field is the
/// same at any worker count.
///
/// # Errors
/// [`CoreError::StateConflict`] when the grants were already applied, were
/// resolved for another grid, or any debited cell no longer holds the
/// energy they were resolved against. Nothing is written.
pub fn apply_grants_on(
    field: &mut FieldState,
    grants: &mut Grants,
    workers: usize,
) -> Result<f64, CoreError> {
    let active_moments = field.carrier0_moments_count();
    let grid_cells = usize::try_from(field.grid().cell_count()).unwrap_or(0);
    if workers > 1
        && grants.debits.len() >= 4_096
        && grants.shares.capacity() >= grants.debits.len()
        && grid_cells >= 16_384
        && active_moments >= 4
    {
        grants.check_debit_prefix(field)?;
        let debit_count = grants.debits.len();
        if grants.shares.len() >= debit_count {
            grants.shares.truncate(debit_count);
        } else {
            grants.shares.resize(
                debit_count,
                Share {
                    quanta: 0,
                    remainder: -1.0,
                },
            );
        }
        // Pass 1 (parallel, read-only): verify every debited cell matches its
        // snapshot energy in ascending order and precompute F64 moment-scale
        // ratios into pre-reserved `grants.shares` (`-1.0` sentinel skips
        // zero-grant debits without compacting or allocating).
        {
            let energy_ro = field.energy();
            let check_tiles = workers
                .saturating_mul(4)
                .min(64)
                .min(debit_count.div_ceil(1_024))
                .max(1);
            let chunk_len = debit_count.div_ceil(check_tiles);
            let mut verify_tasks: Vec<(&[CellDebit], &mut [Share])> = grants
                .debits
                .chunks(chunk_len)
                .zip(grants.shares.chunks_mut(chunk_len))
                .collect();
            flife_core::pool::try_parallel_tasks(
                workers,
                "verify uptake grants",
                &mut verify_tasks,
                |_, (debits_chunk, shares_chunk)| {
                    for (debit, out) in debits_chunk.iter().zip(shares_chunk.iter_mut()) {
                        let current = energy_ro.get(debit.cell).copied();
                        if current.map(f32::to_bits) != Some(debit.energy_before.to_bits()) {
                            return Err(CoreError::StateConflict {
                                operation: "uptake grants",
                                detail: format!(
                                    "cell {} holds {current:?}, but the grants were resolved against {}",
                                    debit.cell, debit.energy_before
                                ),
                            });
                        }
                        let ratio = if debit.granted > 0.0 {
                            if debit.energy_after == 0.0 {
                                0.0
                            } else {
                                f64::from(debit.energy_after) / f64::from(debit.energy_before)
                            }
                        } else {
                            -1.0
                        };
                        *out = Share {
                            quanta: debit.cell as u64,
                            remainder: ratio,
                        };
                    }
                    Ok(())
                },
            )?;
        }
        let cells = grants.check_debit_planes(field)?;

        // Pass 2 (parallel, single dispatch): partition into L1D-resident
        // cell bands × 8-plane moment groups (with group 0 of each band also
        // writing its energy debits), batching up to 128 positive-ratio debits
        // plus drained (`ratio == 0.0`) indices separately so a single drained
        // cell never forces the remaining 127 positive cells off the 2-plane
        // SIMD path, while sweeping two adjacent moment planes per pass
        // (`as_chunks_mut::<2>`) to halve `idxs`/`ratios` loads and keep only
        // 2 of 8 L1D ways active on `4 MiB`-strided power-of-two grids.
        const GROUP_PLANES: usize = 8;
        const MAX_BANDS: usize = 32;
        const GRANT_BATCH: usize = 128;
        const GRANT_QUADS: usize = GRANT_BATCH / 4;
        const _: () = assert!(
            GRANT_BATCH.is_multiple_of(4) && GRANT_QUADS.is_power_of_two() && GRANT_QUADS <= 256,
            "GRANT_QUADS must be a power of two <= 256 for u8 quad indices and mask indexing"
        );

        #[inline(always)]
        fn scale_quad_contig(plane: &mut [f32], i0: usize, r: [f64; 4]) {
            if let Some(end) = i0.checked_add(4)
                && let Some(seg) = plane.get_mut(i0..end)
                && let Ok(p_q) = <&mut [f32; 4]>::try_from(seg)
            {
                let [m0, m1, m2, m3] = *p_q;
                let [r0, r1, r2, r3] = r;
                *p_q = [
                    (f64::from(m0) * r0) as f32,
                    (f64::from(m1) * r1) as f32,
                    (f64::from(m2) * r2) as f32,
                    (f64::from(m3) * r3) as f32,
                ];
            } else {
                for (k, &rk) in r.iter().enumerate() {
                    if let Some(cell) = i0.checked_add(k)
                        && let Some(slot) = plane.get_mut(cell)
                    {
                        *slot = (f64::from(*slot) * rk) as f32;
                    }
                }
            }
        }

        #[inline(always)]
        fn scale_quad_scatter_pair(
            plane0: &mut [f32],
            plane1: &mut [f32],
            cells: [usize; 4],
            r: [f64; 4],
        ) {
            let [i0, i1, i2, i3] = cells;
            let [r0, r1, r2, r3] = r;
            let min_len = plane0.len().min(plane1.len());
            if (i0 < i1) & (i1 < i2) & (i2 < i3) & (i3 < min_len) {
                let a01 = [f64::from(plane0[i0]) * r0, f64::from(plane0[i1]) * r1];
                let a23 = [f64::from(plane0[i2]) * r2, f64::from(plane0[i3]) * r3];
                plane0[i0] = a01[0] as f32;
                plane0[i1] = a01[1] as f32;
                plane0[i2] = a23[0] as f32;
                plane0[i3] = a23[1] as f32;
                let b01 = [f64::from(plane1[i0]) * r0, f64::from(plane1[i1]) * r1];
                let b23 = [f64::from(plane1[i2]) * r2, f64::from(plane1[i3]) * r3];
                plane1[i0] = b01[0] as f32;
                plane1[i1] = b01[1] as f32;
                plane1[i2] = b23[0] as f32;
                plane1[i3] = b23[1] as f32;
            } else {
                for (cell, rk) in [(i0, r0), (i1, r1), (i2, r2), (i3, r3)] {
                    if let Some(slot) = plane0.get_mut(cell) {
                        *slot = (f64::from(*slot) * rk) as f32;
                    }
                    if let Some(slot) = plane1.get_mut(cell) {
                        *slot = (f64::from(*slot) * rk) as f32;
                    }
                }
            }
        }

        #[inline(always)]
        fn scale_quad_scatter_one(plane: &mut [f32], cells: [usize; 4], r: [f64; 4]) {
            let [i0, i1, i2, i3] = cells;
            let [r0, r1, r2, r3] = r;
            if (i0 < i1) & (i1 < i2) & (i2 < i3) & (i3 < plane.len()) {
                let a01 = [f64::from(plane[i0]) * r0, f64::from(plane[i1]) * r1];
                let a23 = [f64::from(plane[i2]) * r2, f64::from(plane[i3]) * r3];
                plane[i0] = a01[0] as f32;
                plane[i1] = a01[1] as f32;
                plane[i2] = a23[0] as f32;
                plane[i3] = a23[1] as f32;
            } else {
                for (cell, rk) in [(i0, r0), (i1, r1), (i2, r2), (i3, r3)] {
                    if let Some(slot) = plane.get_mut(cell) {
                        *slot = (f64::from(*slot) * rk) as f32;
                    }
                }
            }
        }

        let bands = (cells / 16_384).clamp(4, MAX_BANDS);
        let band_len = cells.div_ceil(bands);
        let debits_ref: &[CellDebit] = &grants.debits;
        let ratios_ref: &[Share] = &grants.shares;

        let mut band_debit_bounds = [0_usize; MAX_BANDS + 1];
        for (b, slot) in band_debit_bounds.iter_mut().take(bands).enumerate() {
            let cell_start = (b * band_len).min(cells);
            *slot = debits_ref.partition_point(|d| d.cell < cell_start);
        }
        band_debit_bounds[bands] = debit_count;

        let values = field.as_mut_slice();
        let (energy_all, rest) = values.split_at_mut(cells);
        let (moments_all, _) = rest.split_at_mut(active_moments * cells);

        let mut energy_bands: Vec<Option<&mut [f32]>> =
            energy_all.chunks_mut(band_len).map(Some).collect();
        let actual_bands = energy_bands.len();
        let plane_groups = active_moments.div_ceil(GROUP_PLANES);
        let mut moment_planes: Vec<Vec<&mut [f32]>> = moments_all
            .chunks_exact_mut(cells)
            .map(|plane| plane.chunks_mut(band_len).collect())
            .collect();

        struct GrantBandTask<'a> {
            cell_base: usize,
            d_start: usize,
            d_end: usize,
            energy: Option<&'a mut [f32]>,
            planes: [&'a mut [f32]; GROUP_PLANES],
            plane_count: usize,
        }
        let mut tasks: Vec<GrantBandTask<'_>> = Vec::with_capacity(actual_bands * plane_groups);
        for g in 0..plane_groups {
            let p_start = g * GROUP_PLANES;
            let p_end = (p_start + GROUP_PLANES).min(active_moments);
            let p_count = p_end - p_start;
            let mut group_slices: [Vec<&mut [f32]>; GROUP_PLANES] =
                std::array::from_fn(|_| Vec::new());
            for (slot, plane_vec) in group_slices
                .iter_mut()
                .zip(moment_planes[p_start..p_end].iter_mut())
            {
                *slot = std::mem::take(plane_vec);
            }
            for (b, e_opt) in energy_bands.iter_mut().enumerate() {
                let d_start = band_debit_bounds[b];
                let d_end = band_debit_bounds[b + 1];
                let mut planes: [&mut [f32]; GROUP_PLANES] =
                    std::array::from_fn(|_| <&mut [f32]>::default());
                for (dst, src) in planes.iter_mut().zip(group_slices.iter_mut()).take(p_count) {
                    if let Some(band_slice) = src.get_mut(b) {
                        *dst = std::mem::take(band_slice);
                    }
                }
                let energy = if g == 0 { e_opt.take() } else { None };
                if d_start < d_end {
                    tasks.push(GrantBandTask {
                        cell_base: b * band_len,
                        d_start,
                        d_end,
                        energy,
                        planes,
                        plane_count: p_count,
                    });
                }
            }
        }
        flife_core::pool::parallel_tasks(workers, "apply grants", &mut tasks, |_, task| {
            let base = task.cell_base;
            if let Some(energy_band) = task.energy.as_deref_mut() {
                for debit in &debits_ref[task.d_start..task.d_end] {
                    if debit.granted > 0.0 {
                        energy_band[debit.cell - base] = debit.energy_after;
                    }
                }
            }
            let band_ratios = &ratios_ref[task.d_start..task.d_end];
            let mut idxs = [0_usize; GRANT_BATCH];
            let mut ratios = [0.0_f64; GRANT_BATCH];
            let mut zero_idxs = [0_usize; GRANT_BATCH];
            let mut contig_quads = [0_u8; GRANT_QUADS];
            let mut scatter_quads = [0_u8; GRANT_QUADS];
            let mut pos = 0_usize;
            while pos < band_ratios.len() {
                let mut count = 0_usize;
                let mut zero_count = 0_usize;
                let mut all_contig = true;
                while pos < band_ratios.len() && count < GRANT_BATCH && zero_count < GRANT_BATCH {
                    let item = band_ratios[pos];
                    let ratio = item.remainder;
                    if ratio < 0.0 {
                        pos += 1;
                        continue;
                    }
                    let idx = (item.quanta as usize) - base;
                    if ratio == 0.0 {
                        // Drained cells are disjoint from positive-ratio cells
                        // because `band_ratios` has strictly ascending distinct
                        // cell indices; collect them separately so positive
                        // cells stay on the 2-plane SIMD path unconditionally.
                        zero_idxs[zero_count] = idx;
                        zero_count += 1;
                        pos += 1;
                        continue;
                    }
                    if count > 0 && all_contig && idx != idxs[count - 1].wrapping_add(1) {
                        if count >= 8 {
                            break;
                        }
                        all_contig = false;
                    }
                    pos += 1;
                    idxs[count] = idx;
                    ratios[count] = ratio;
                    count += 1;
                }
                if count == 0 && zero_count == 0 {
                    continue;
                }
                let active_planes = &mut task.planes[..task.plane_count];
                let (plane_pairs, plane_rem) = active_planes.as_chunks_mut::<2>();
                if count == 0 {
                    for [plane0, plane1] in plane_pairs {
                        for &z in &zero_idxs[..zero_count] {
                            if let Some(slot) = plane0.get_mut(z) {
                                *slot = 0.0;
                            }
                            if let Some(slot) = plane1.get_mut(z) {
                                *slot = 0.0;
                            }
                        }
                    }
                    if let Some(plane) = plane_rem.first_mut() {
                        for &z in &zero_idxs[..zero_count] {
                            if let Some(slot) = plane.get_mut(z) {
                                *slot = 0.0;
                            }
                        }
                    }
                } else if all_contig {
                    let first = idxs[0];
                    let end = first.checked_add(count);
                    let (r_quads, r_rem) = ratios[..count].as_chunks::<4>();
                    for [plane0, plane1] in plane_pairs {
                        if let Some(end) = end
                            && let (Some(dst0), Some(dst1)) =
                                (plane0.get_mut(first..end), plane1.get_mut(first..end))
                        {
                            let (p0_quads, p0_rem) = dst0.as_chunks_mut::<4>();
                            let (p1_quads, p1_rem) = dst1.as_chunks_mut::<4>();
                            for ((p0_q, p1_q), r_q) in
                                p0_quads.iter_mut().zip(p1_quads.iter_mut()).zip(r_quads)
                            {
                                let [r0, r1, r2, r3] = *r_q;
                                let [a0, a1, a2, a3] = *p0_q;
                                *p0_q = [
                                    (f64::from(a0) * r0) as f32,
                                    (f64::from(a1) * r1) as f32,
                                    (f64::from(a2) * r2) as f32,
                                    (f64::from(a3) * r3) as f32,
                                ];
                                let [b0, b1, b2, b3] = *p1_q;
                                *p1_q = [
                                    (f64::from(b0) * r0) as f32,
                                    (f64::from(b1) * r1) as f32,
                                    (f64::from(b2) * r2) as f32,
                                    (f64::from(b3) * r3) as f32,
                                ];
                            }
                            for ((s0, s1), &r) in
                                p0_rem.iter_mut().zip(p1_rem.iter_mut()).zip(r_rem)
                            {
                                *s0 = (f64::from(*s0) * r) as f32;
                                *s1 = (f64::from(*s1) * r) as f32;
                            }
                        }
                        if zero_count > 0 {
                            for &z in &zero_idxs[..zero_count] {
                                if let Some(slot) = plane0.get_mut(z) {
                                    *slot = 0.0;
                                }
                                if let Some(slot) = plane1.get_mut(z) {
                                    *slot = 0.0;
                                }
                            }
                        }
                    }
                    if let Some(plane) = plane_rem.first_mut() {
                        if let Some(end) = end
                            && let Some(dst) = plane.get_mut(first..end)
                        {
                            let (p_quads, p_rem) = dst.as_chunks_mut::<4>();
                            for (p_q, r_q) in p_quads.iter_mut().zip(r_quads) {
                                let [m0, m1, m2, m3] = *p_q;
                                let [r0, r1, r2, r3] = *r_q;
                                *p_q = [
                                    (f64::from(m0) * r0) as f32,
                                    (f64::from(m1) * r1) as f32,
                                    (f64::from(m2) * r2) as f32,
                                    (f64::from(m3) * r3) as f32,
                                ];
                            }
                            for (slot, &r) in p_rem.iter_mut().zip(r_rem) {
                                *slot = (f64::from(*slot) * r) as f32;
                            }
                        }
                        if zero_count > 0 {
                            for &z in &zero_idxs[..zero_count] {
                                if let Some(slot) = plane.get_mut(z) {
                                    *slot = 0.0;
                                }
                            }
                        }
                    }
                } else {
                    let quads = count / 4;
                    let tail_start = quads * 4;
                    let mut contig_len = 0_usize;
                    let mut scatter_len = 0_usize;
                    for q in 0..quads {
                        let b = q * 4;
                        #[expect(
                            clippy::cast_possible_truncation,
                            reason = "q < GRANT_QUADS <= 256 fits in u8"
                        )]
                        let q_u8 = q as u8;
                        if idxs[b + 3].checked_sub(idxs[b]) == Some(3) {
                            contig_quads[contig_len] = q_u8;
                            contig_len += 1;
                        } else {
                            scatter_quads[scatter_len] = q_u8;
                            scatter_len += 1;
                        }
                    }
                    for [plane0, plane1] in plane_pairs {
                        for &q_u8 in &contig_quads[..contig_len] {
                            let q = usize::from(q_u8) & (GRANT_QUADS - 1);
                            let b = q * 4;
                            let i0 = idxs[b];
                            let r = [ratios[b], ratios[b + 1], ratios[b + 2], ratios[b + 3]];
                            scale_quad_contig(plane0, i0, r);
                            scale_quad_contig(plane1, i0, r);
                        }
                        for &q_u8 in &scatter_quads[..scatter_len] {
                            let q = usize::from(q_u8) & (GRANT_QUADS - 1);
                            let b = q * 4;
                            let cells = [idxs[b], idxs[b + 1], idxs[b + 2], idxs[b + 3]];
                            let r = [ratios[b], ratios[b + 1], ratios[b + 2], ratios[b + 3]];
                            scale_quad_scatter_pair(plane0, plane1, cells, r);
                        }
                        for k in tail_start..count {
                            let idx = idxs[k];
                            let r = ratios[k];
                            if let Some(slot) = plane0.get_mut(idx) {
                                *slot = (f64::from(*slot) * r) as f32;
                            }
                            if let Some(slot) = plane1.get_mut(idx) {
                                *slot = (f64::from(*slot) * r) as f32;
                            }
                        }
                        if zero_count > 0 {
                            for &z in &zero_idxs[..zero_count] {
                                if let Some(slot) = plane0.get_mut(z) {
                                    *slot = 0.0;
                                }
                                if let Some(slot) = plane1.get_mut(z) {
                                    *slot = 0.0;
                                }
                            }
                        }
                    }
                    if let Some(plane) = plane_rem.first_mut() {
                        for &q_u8 in &contig_quads[..contig_len] {
                            let q = usize::from(q_u8) & (GRANT_QUADS - 1);
                            let b = q * 4;
                            let r = [ratios[b], ratios[b + 1], ratios[b + 2], ratios[b + 3]];
                            scale_quad_contig(plane, idxs[b], r);
                        }
                        for &q_u8 in &scatter_quads[..scatter_len] {
                            let q = usize::from(q_u8) & (GRANT_QUADS - 1);
                            let b = q * 4;
                            let cells = [idxs[b], idxs[b + 1], idxs[b + 2], idxs[b + 3]];
                            let r = [ratios[b], ratios[b + 1], ratios[b + 2], ratios[b + 3]];
                            scale_quad_scatter_one(plane, cells, r);
                        }
                        for k in tail_start..count {
                            let idx = idxs[k];
                            if let Some(slot) = plane.get_mut(idx) {
                                *slot = (f64::from(*slot) * ratios[k]) as f32;
                            }
                        }
                        if zero_count > 0 {
                            for &z in &zero_idxs[..zero_count] {
                                if let Some(slot) = plane.get_mut(z) {
                                    *slot = 0.0;
                                }
                            }
                        }
                    }
                }
            }
        })?;
        grants.applied = true;
        return Ok(grants.summary.granted);
    }

    let cells = grants.check_debit(field)?;
    // Apply energy debits and precompute each positive debit's F64 moment-scale
    // ratio ONCE into `grants.shares` (idle scratch after `resolve_uptake`,
    // already pre-reserved to `packets >= debits.len()` by `with_capacity_for`),
    // avoiding 32× redundant F64 divisions and 40-byte `CellDebit` scans across
    // every moment plane while preserving exact zero-allocation footprint.
    let energy = field.energy_mut();
    grants.shares.clear();
    for debit in &grants.debits {
        if debit.granted > 0.0 {
            energy[debit.cell] = debit.energy_after;
            let ratio = if debit.energy_after == 0.0 {
                0.0
            } else {
                f64::from(debit.energy_after) / f64::from(debit.energy_before)
            };
            grants.shares.push(Share {
                quanta: debit.cell as u64,
                remainder: ratio,
            });
        }
    }
    let ratios: &[Share] = &grants.shares;
    if !ratios.is_empty() && active_moments > 0 {
        let used = workers.clamp(1, active_moments);
        let plane_len = cells.max(1);
        if used <= 1 {
            let moments = field.moments_mut();
            for chunk in ratios.chunks(64) {
                for plane in moments.chunks_exact_mut(plane_len) {
                    for item in chunk {
                        let moment = &mut plane[item.quanta as usize];
                        let ratio = item.remainder;
                        *moment = if ratio == 0.0 {
                            0.0
                        } else {
                            (f64::from(*moment) * ratio) as f32
                        };
                    }
                }
            }
        } else {
            let mut plane_tasks: Vec<&mut [f32]> =
                field.moments_mut().chunks_exact_mut(plane_len).collect();
            flife_core::pool::parallel_tasks(
                workers,
                "apply grants",
                &mut plane_tasks,
                |_, plane| {
                    for item in ratios {
                        let moment = &mut plane[item.quanta as usize];
                        let ratio = item.remainder;
                        *moment = if ratio == 0.0 {
                            0.0
                        } else {
                            (f64::from(*moment) * ratio) as f32
                        };
                    }
                },
            )?;
        }
    }
    grants.applied = true;
    Ok(grants.summary.granted)
}

/// Grants checked for a debit on another device (FL-032); see
/// [`Grants::debit`].
#[derive(Debug)]
pub struct GrantDebit<'a> {
    grants: &'a mut Grants,
}

impl GrantDebit<'_> {
    /// Every cell with demand, in ascending cell order.
    #[must_use]
    pub fn debits(&self) -> &[CellDebit] {
        &self.grants.debits
    }

    /// Mark the grants applied, once the other device has written their
    /// debit into the field.
    pub fn finish(self) {
        self.grants.applied = true;
    }
}

/// A.1's saturating request rule with its run's constants: what phase 5's
/// demand is computed by, on the reference ([`demands`]) or a backend
/// ([`demands_on`]).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RequestRule {
    /// The tick's step.
    pub step: TimeStep,
    /// `U_max`, ecological-energy per simulation-second.
    pub capacity_per_second: f64,
    /// `K`, the half-saturation density.
    pub half_saturation_density: f64,
}

impl RequestRule {
    /// [`saturating_request`] at `density`.
    ///
    /// # Errors
    /// As [`saturating_request`].
    #[inline]
    pub fn request(&self, density: f64) -> Result<f64, CoreError> {
        saturating_request(
            self.step,
            self.capacity_per_second,
            self.half_saturation_density,
            density,
        )
    }
}

/// Phase 5's demands on the reference under `grid-cic-v1`: for each
/// `(organism, position)`, in order, its [`demand`].
///
/// # Errors
/// The first organism's footprint, density or request refusal, in order.
pub fn demands(
    field: &FieldState,
    rule: &RequestRule,
    requesters: impl IntoIterator<Item = (OrganismId, [f64; 2])>,
    demands: &mut Vec<Demand>,
) -> Result<(), CoreError> {
    demands_with(field, rule, ExchangeKernel::GridCicV1, requesters, demands)
}

/// Phase 5's demands on the reference under `kernel` (FL-053).
///
/// # Errors
/// The first organism's footprint, density or request refusal, in order.
pub fn demands_with(
    field: &FieldState,
    rule: &RequestRule,
    kernel: ExchangeKernel,
    requesters: impl IntoIterator<Item = (OrganismId, [f64; 2])>,
    demands: &mut Vec<Demand>,
) -> Result<(), CoreError> {
    demands.clear();
    let mut scratch = ExchangeScratch::for_kernel(kernel, field.grid())?;
    for (organism, position) in requesters {
        demands.push(demand_with_scratch(
            field,
            rule,
            kernel,
            organism,
            position,
            &mut scratch,
        )?);
    }
    Ok(())
}

/// One organism's phase 5 [`Demand`] on the reference under `grid-cic-v1`, at
/// its footprint's density:
/// `rule.request(ExchangeStencil::at(grid, position)?.density(field)?)`. It
/// reads only `field`, so callers may compute many at once, each into its own
/// slot.
///
/// # Errors
/// The footprint's, the density's or the request's refusal.
pub fn demand(
    field: &FieldState,
    rule: &RequestRule,
    organism: OrganismId,
    position: [f64; 2],
) -> Result<Demand, CoreError> {
    demand_with(field, rule, ExchangeKernel::GridCicV1, organism, position)
}

/// One organism's phase 5 [`Demand`] under `kernel` (FL-053).
///
/// # Errors
/// As [`demand`].
pub fn demand_with(
    field: &FieldState,
    rule: &RequestRule,
    kernel: ExchangeKernel,
    organism: OrganismId,
    position: [f64; 2],
) -> Result<Demand, CoreError> {
    let mut scratch = ExchangeScratch::new();
    demand_with_scratch(field, rule, kernel, organism, position, &mut scratch)
}

/// One organism's phase 5 [`Demand`] under `kernel`, reusing `scratch`
/// (FL-053).
///
/// # Errors
/// As [`demand`].
#[inline]
pub fn demand_with_scratch(
    field: &FieldState,
    rule: &RequestRule,
    kernel: ExchangeKernel,
    organism: OrganismId,
    position: [f64; 2],
    scratch: &mut ExchangeScratch,
) -> Result<Demand, CoreError> {
    let density = kernel.density_with_scratch(field, position, scratch)?;
    Ok(Demand {
        organism,
        position,
        amount: rule.request(density)?,
    })
}

/// One occupied cell for [`UptakeBackend::resolve`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct UptakeCell {
    /// Its first packet in the requests the backend is given.
    pub start: usize,
    /// Its packets, in identity order: at least one.
    pub len: usize,
    /// Its energy, finite and nonnegative.
    pub energy: f32,
}

/// FL-031's port for a device phase 5. Each method must give the
/// reference's values bit for bit; the host keeps everything else (see the
/// module documentation).
pub trait UptakeBackend: std::fmt::Debug + Send {
    /// The backend and its device, for run records.
    fn describe(&self) -> String;

    /// For each of `stencils` (an organism's footprint on `field`), its
    /// density, [`ExchangeStencil::density`], and the request
    /// `rule.request` makes at that density: `densities[i]` and
    /// `requests[i]`. The caller checks the densities and the rule.
    ///
    /// # Errors
    /// Any. The world then computes the tick's phase 5 on the reference.
    fn request(
        &mut self,
        field: &FieldState,
        rule: &RequestRule,
        stencils: &[ExchangeStencil],
        densities: &mut Vec<f64>,
        requests: &mut Vec<f64>,
    ) -> Result<(), CoreError>;

    /// For each of `cells`, whose packets request
    /// `requested[start..start + len]`, its demand `A_c` (their
    /// [`CompensatedSum`] in order) in `demanded`, and each packet's whole
    /// quanta of its cell under `cell-quantum-largest-remainder-v1` in
    /// `quanta`, one per request.
    ///
    /// # Errors
    /// Any. The world then computes the tick's phase 5 on the reference.
    fn resolve(
        &mut self,
        cells: &[UptakeCell],
        requested: &[f64],
        demanded: &mut Vec<f64>,
        quanta: &mut Vec<u32>,
    ) -> Result<(), CoreError>;
}

/// The host's lists for a backend's phase 5, reusable from tick to tick.
#[derive(Debug, Default)]
pub struct UptakeWork {
    stencils: Vec<ExchangeStencil>,
    densities: Vec<f64>,
    requests: Vec<f64>,
    cells: Vec<UptakeCell>,
    requested: Vec<f64>,
    demanded: Vec<f64>,
    quanta: Vec<u32>,
}

impl UptakeWork {
    /// Empty lists.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Room for `organisms` demands on a grid of `cells` cells, so that a
    /// tick within them allocates nothing (FL-043).
    ///
    /// # Errors
    /// [`CoreError::AllocationFailed`] when the host refuses the room.
    pub fn reserve(&mut self, organisms: usize, cells: usize) -> Result<(), CoreError> {
        let packets = organisms.saturating_mul(PACKETS_PER_DEMAND as usize);
        let occupied = packets.min(cells);
        fit(&mut self.stencils, organisms, "uptake footprints")?;
        fit(&mut self.densities, organisms, "uptake densities")?;
        fit(&mut self.requests, organisms, "uptake requests")?;
        fit(&mut self.cells, occupied, "uptake cells")?;
        fit(&mut self.requested, packets, "uptake packet requests")?;
        fit(&mut self.demanded, occupied, "uptake cell demands")?;
        fit(&mut self.quanta, packets, "uptake packet quanta")
    }

    /// Bytes its lists hold (FL-043).
    #[must_use]
    pub fn allocated_bytes(&self) -> u64 {
        total([
            capacity_bytes(&self.stencils),
            capacity_bytes(&self.densities),
            capacity_bytes(&self.requests),
            capacity_bytes(&self.cells),
            capacity_bytes(&self.requested),
            capacity_bytes(&self.demanded),
            capacity_bytes(&self.quanta),
        ])
    }
}

/// `list` emptied and holding room for exactly `count`.
fn fit<T>(list: &mut Vec<T>, count: usize, buffer: &'static str) -> Result<(), CoreError> {
    list.clear();
    list.shrink_to(count);
    list.try_reserve_exact(count)
        .map_err(|_| CoreError::AllocationFailed {
            buffer,
            bytes: bytes_for::<T>(count),
        })
}

fn backend_conflict(detail: String) -> CoreError {
    CoreError::StateConflict {
        operation: "uptake backend",
        detail,
    }
}

/// Device code only receives immutable world inputs and disposable readback
/// buffers. Convert an unwind into the same refusal as a failed dispatch.
fn uptake_call(
    stage: &'static str,
    dispatch: impl FnOnce() -> Result<(), CoreError>,
) -> Result<(), CoreError> {
    std::panic::catch_unwind(std::panic::AssertUnwindSafe(dispatch))
        .map_err(|_| backend_conflict(format!("device panicked during {stage}")))?
}

/// [`demands`] with each density and request computed on `backend`, the
/// footprints and checks on the host: the same demands, bit for bit.
///
/// # Errors
/// A footprint, density or rule refusal, or anything the backend meets. The
/// order may differ from [`demands`]'s, so the caller recomputes on the
/// reference to report the reference's own error.
pub fn demands_on(
    backend: &mut dyn UptakeBackend,
    field: &FieldState,
    rule: &RequestRule,
    requesters: impl IntoIterator<Item = (OrganismId, [f64; 2])>,
    work: &mut UptakeWork,
    demands: &mut Vec<Demand>,
) -> Result<(), CoreError> {
    demands.clear();
    work.stencils.clear();
    for (organism, position) in requesters {
        work.stencils
            .push(ExchangeStencil::at(field.grid(), position)?);
        demands.push(Demand {
            organism,
            position,
            amount: 0.0,
        });
    }
    let UptakeWork {
        stencils,
        densities,
        requests,
        ..
    } = work;
    // Identically sized batches are common across consecutive ticks. An
    // omitted readback must fail the length check even on a steady population.
    densities.clear();
    requests.clear();
    uptake_call("uptake requests", || {
        backend.request(field, rule, stencils, densities, requests)
    })?;
    if densities.len() != demands.len() || requests.len() != demands.len() {
        return Err(backend_conflict(format!(
            "{} densities and {} requests for {} organisms",
            densities.len(),
            requests.len(),
            demands.len()
        )));
    }
    for ((demand, &density), &request) in demands
        .iter_mut()
        .zip(densities.iter())
        .zip(requests.iter())
    {
        let expected = rule.request(density)?;
        if !request.is_finite() || request.to_bits() != expected.to_bits() {
            return Err(backend_conflict(format!(
                "organism {} returned request {request} for density {density}, expected {expected}",
                demand.organism.get()
            )));
        }
        demand.amount = request;
    }
    Ok(())
}

/// [`resolve_uptake`] with each cell's demand and grants computed on
/// `backend`: the same grants, bit for bit. The host stages and groups the
/// packets, checks every cell's energy, and records each debit from the
/// backend's demand and quanta, refusing quanta that do not sum to the
/// cell's grant (INV-04).
///
/// # Errors
/// As [`resolve_uptake`], or anything the backend meets. On error `grants`
/// is left empty.
pub fn resolve_uptake_on(
    backend: &mut dyn UptakeBackend,
    field: &FieldState,
    demands: &[Demand],
    work: &mut UptakeWork,
    grants: &mut Grants,
) -> Result<UptakeSummary, CoreError> {
    grants.reset();
    let result = resolve_on(backend, field, demands, work, grants);
    if result.is_err() {
        grants.reset();
    }
    result
}

fn resolve_on(
    backend: &mut dyn UptakeBackend,
    field: &FieldState,
    demands: &[Demand],
    work: &mut UptakeWork,
    grants: &mut Grants,
) -> Result<UptakeSummary, CoreError> {
    let grid = *field.grid();
    stage(&grid, ExchangeKernel::GridCicV1, demands, grants)?;
    group_packets(&grid, grants, 1)?;
    let energy = field.energy();
    let UptakeWork {
        cells,
        requested,
        demanded,
        quanta,
        ..
    } = work;
    cells.clear();
    for (cell, range) in grants.bins.occupied() {
        let value = cell_energy(energy, cell)?;
        check_energy(cell, value)?;
        cells.push(UptakeCell {
            start: range.start,
            len: range.len(),
            energy: value,
        });
    }
    requested.clear();
    requested.extend(grants.packets.iter().map(|packet| packet.requested));
    demanded.clear();
    quanta.clear();
    uptake_call("cell grants", || {
        backend.resolve(cells, requested, demanded, quanta)
    })?;
    if demanded.len() != cells.len() || quanta.len() != requested.len() {
        return Err(backend_conflict(format!(
            "{} demands and {} quanta for {} cells and {} packets",
            demanded.len(),
            quanta.len(),
            cells.len(),
            requested.len()
        )));
    }
    let mut tally = Tally::default();
    let Grants {
        bins,
        packets,
        debits,
        ..
    } = grants;
    for (((cell, range), occupied), &demand) in
        bins.occupied().zip(cells.iter()).zip(demanded.iter())
    {
        if !demand.is_finite() || demand < 0.0 {
            return Err(backend_conflict(format!(
                "cell {cell} demand sum {demand} is not finite and nonnegative"
            )));
        }
        let at = cell_target(occupied.energy, demand);
        let (Some(shares), Some(group)) = (quanta.get(range.clone()), packets.get_mut(range))
        else {
            return Err(backend_conflict(format!(
                "cell {cell}'s packets are out of range"
            )));
        };
        // A plausible but incorrect device total can agree with its own
        // quanta. Check it against the staged requests in canonical order.
        let mut expected_demand = CompensatedSum::ZERO;
        let mut granted = 0_u64;
        for (packet, &share) in group.iter().zip(shares) {
            expected_demand.add(packet.requested);
            granted += u64::from(share);
        }
        let expected_demand = expected_demand.value();
        if demand.to_bits() != expected_demand.to_bits() {
            return Err(backend_conflict(format!(
                "cell {cell} reported demand {demand}, expected {expected_demand}"
            )));
        }
        if granted != at.target {
            return Err(backend_conflict(format!(
                "cell {cell} granted {granted} quanta, not its {}",
                at.target
            )));
        }
        if at.quanta > 0 {
            for (packet, &share) in group.iter_mut().zip(shares) {
                packet.granted = f64::from(share) * at.quantum;
            }
        }
        let debit = debit_of(cell, occupied.energy, demand, &at);
        tally.record(&debit, group.len());
        debits.push(debit);
    }
    finish(grid, demands.len(), grants, tally, 1)
}

#[cfg(test)]
mod resolve_cell_tests {
    use super::*;

    /// Independent canonical largest-remainder reference oracle directly
    /// implementing the plan §5.2 specification (separate from `resolve_cell`'s
    /// 1-packet, 2-packet, <=8-packet, and deficit/surplus==1 fast paths).
    fn oracle_resolve_cell(packets: &mut [GrantPacket], cell: usize, energy: f32) -> CellDebit {
        let mut demand = CompensatedSum::ZERO;
        for packet in packets.iter() {
            demand.add(packet.requested);
        }
        let demanded = demand.value();
        let at = cell_target(energy, demanded);
        if at.quanta == 0 || packets.is_empty() {
            return debit_of(cell, energy, demanded, &at);
        }
        let mut shares: Vec<(u64, f64)> = Vec::with_capacity(packets.len());
        let mut floors = 0_u64;
        for packet in packets.iter() {
            let ideal = packet.requested * at.scale;
            let floor = ideal.floor();
            let q = floor as u64;
            floors += q;
            shares.push((q, ideal - floor));
        }
        if floors < at.target {
            let mut rank: Vec<usize> = (0..packets.len()).collect();
            rank.sort_unstable_by(|&a, &b| shares[b].1.total_cmp(&shares[a].1).then(a.cmp(&b)));
            let mut deficit = at.target - floors;
            while deficit > 0 {
                for &idx in &rank {
                    if deficit == 0 {
                        break;
                    }
                    shares[idx].0 += 1;
                    deficit -= 1;
                }
            }
        } else if floors > at.target {
            let mut rank: Vec<usize> = (0..packets.len()).collect();
            rank.sort_unstable_by(|&a, &b| shares[a].1.total_cmp(&shares[b].1).then(b.cmp(&a)));
            let mut surplus = floors - at.target;
            while surplus > 0 {
                for &idx in &rank {
                    if surplus == 0 {
                        break;
                    }
                    if shares[idx].0 > 0 {
                        shares[idx].0 -= 1;
                        surplus -= 1;
                    }
                }
            }
        }
        for (packet, (q, _)) in packets.iter_mut().zip(&shares) {
            packet.granted = *q as f64 * at.quantum;
        }
        debit_of(cell, energy, demanded, &at)
    }

    #[test]
    fn resolve_cell_fast_paths_match_oracle_bit_for_bit() {
        let mut shares_buf = Vec::new();
        let mut rank_buf = Vec::new();
        let energies: &[f32] = &[
            0.0,
            f32::MIN_POSITIVE,
            1e-6,
            0.015_625,
            0.1,
            1.0,
            7.5,
            100.0,
        ];
        // Exercise every branch: singleton, small stack cells, large hotspots, exact ties,
        // zero-quanta packets, contended + uncontended, deficit 0/1/2/many,
        // and tiny-scale surplus edges.
        let mut state: u64 = 0x9E37_79B9_7F4A_7C15;
        let mut next_u64 = || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            state
        };

        for &len in &[0_usize, 1, 2, 3, 4, 5, 7, 8, 9, 16, 32, 35, 127, 1024, 4097] {
            for &energy in energies {
                let patterns: Vec<Vec<f64>> = vec![
                    // Equal requests (triggers exact remainder ties).
                    vec![0.37; len],
                    // One dominant + tiny requests (exercises zero-quanta shares).
                    (0..len)
                        .map(|i| {
                            if i == 0 {
                                10.0
                            } else {
                                1e-12 * (i as f64 + 1.0)
                            }
                        })
                        .collect(),
                    // Mixed pseudo-random magnitudes across 6 orders.
                    (0..len)
                        .map(|_| {
                            let r = (next_u64() as f64) / (u64::MAX as f64);
                            let scale = match next_u64() % 4 {
                                0 => 1e-9,
                                1 => 1e-3,
                                2 => 1.0,
                                _ => 100.0,
                            };
                            r * scale + 1e-15
                        })
                        .collect(),
                    // Half-ULP tie-heavy requests matching cell energy scale.
                    (0..len)
                        .map(|i| {
                            let base = f64::from(energy.max(1e-6)) / (len.max(1) as f64);
                            if i % 2 == 0 { base * 0.7 } else { base * 1.3 }
                        })
                        .collect(),
                    // Interleaved duplicate shares split a rank group at the
                    // winning cutoff. The lower identities must win the tie.
                    (0..len).map(|i| (i % 5 + 1) as f64 * 0.375).collect(),
                    // Negative-zero / exact-zero requests (verifies `+0.0` sign).
                    vec![-0.0_f64; len],
                ];
                for (pat_idx, reqs) in patterns.iter().enumerate() {
                    let make_pkts = || -> Vec<GrantPacket> {
                        reqs.iter()
                            .enumerate()
                            .map(|(i, &r)| GrantPacket {
                                cell: 42,
                                organism: OrganismId::new((i + 1) as u64),
                                demand: i,
                                requested: r,
                                granted: 0.0,
                            })
                            .collect()
                    };
                    let mut fast = make_pkts();
                    let mut expected = make_pkts();
                    let fast_debit =
                        resolve_cell(&mut fast, 42, energy, &mut shares_buf, &mut rank_buf)
                            .expect("resolve_cell succeeds");
                    let exp_debit = oracle_resolve_cell(&mut expected, 42, energy);
                    assert_eq!(
                        fast_debit.energy_after.to_bits(),
                        exp_debit.energy_after.to_bits(),
                        "len={len} energy={energy} pat={pat_idx} energy_after"
                    );
                    assert_eq!(
                        fast_debit.granted.to_bits(),
                        exp_debit.granted.to_bits(),
                        "len={len} energy={energy} pat={pat_idx} granted"
                    );
                    assert_eq!(
                        fast_debit.demanded.to_bits(),
                        exp_debit.demanded.to_bits(),
                        "len={len} energy={energy} pat={pat_idx} demanded"
                    );
                    assert_eq!(
                        fast_debit.contended, exp_debit.contended,
                        "len={len} energy={energy} pat={pat_idx} contended"
                    );
                    for (i, (a, b)) in fast.iter().zip(&expected).enumerate() {
                        assert_eq!(
                            a.granted.to_bits(),
                            b.granted.to_bits(),
                            "len={len} energy={energy} pat={pat_idx} packet {i}"
                        );
                    }
                }
            }
        }
    }
}
