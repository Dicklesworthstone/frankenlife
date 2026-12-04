//! Paid deposits reduced into the next field (plan §5.5, §8.1 phase 9,
//! INV-03, INV-05, Appendix C.4).
//!
//! An organism that paid `w` for an emission offers `ρ w` to the field at
//! its post-motion position. The offer is spread over the `grid-cic-v1`
//! footprint as one packet per cell, and energy and every moment component
//! use that same packet: cell `c` receives `(q_c, q_c a)` for chemical
//! direction `a`. Every cell except the one with the largest weight (the
//! lowest index on a tie) receives `ρ w w_c`, rounded to nearest. The
//! largest-weight cell receives the remainder, rounded down. So
//! `Σ_c q_c ≤ ρ w` holds exactly, and no packet is negative, because the
//! largest weight is at least a quarter.
//!
//! The reduction:
//! - Packets are grouped by cell, in organism identity order within each
//!   cell, by [`Bins`]' counting sort (FL-027): `O(cells + packets)` and
//!   bounded scratch, however the organisms cluster. Each cell sums its
//!   packets in that order, rounding every partial sum down, so its total
//!   `S_c` never exceeds the exact sum.
//! - The cell's new energy `e'_c` is the largest F32 value at or below
//!   `e_c + S_c`. It is never above the exact sum, so a deposit never
//!   creates energy. The part the F32 cell cannot hold is dissipated, the
//!   same rule as an uptake request below half a quantum.
//! - The cell received `δ_c = e'_c − e_c`. This difference of two F32 values
//!   is exact in F64 whenever the cell was empty or held at least `2^-28`
//!   of its new energy; otherwise it is rounded to nearest.
//! - The moment gains `(δ_c / S_c) Σ q a` per channel, accumulated in
//!   packet order. The composition shrinks with the energy it accompanies,
//!   so `||Δm_c||₂ ≤ δ_c` holds in exact arithmetic for directions in the
//!   unit ball. Each component is rounded once to F32, to nearest.
//! - The ledger records one internal transfer per reduction: debited
//!   `Σ w`, what the organisms paid, and credited `Σ δ_c`, what the cells
//!   received. Its loss, `(1 − ρ) Σ w` plus whatever the cells could not
//!   hold, is the transfer's named dissipation flow.
//!
//! The result depends only on organism identities, never on push order or
//! storage slot. Deposits are written to the next state after that tick's
//! uptake debits. `crate::uptake::apply_grants` refuses a cell that no
//! longer holds its snapshot energy, so the order cannot be inverted. The
//! tick's observation epoch is never written: a deposit is first sensed,
//! and first absorbable, on the next tick, by every organism, its emitter
//! included.

use flife_core::CoreError;
use flife_core::ids::OrganismId;
use flife_core::ledger::{CompensatedSum, TickLedger, Transfer, add_down, sub_down};
use flife_core::memory::{capacity_bytes, total};

use crate::bins::Bins;
use crate::exchange::{ExchangeKernel, ExchangeScratch, ExchangeStencil};
use crate::footprint::BufferLimits;
use crate::grid::{CARRIER0_MOMENT_CHANNELS, CARRIER1_MOMENT_CHANNELS, CarrierLayout, FieldGrid};
use crate::state::{CHANNELS, FieldState};

/// The name deposits' scratch refusals carry.
const DEPOSIT_PACKETS: &str = "deposit packets";

/// The most packets one deposit becomes: its footprint has at most four
/// cells.
const PACKETS_PER_DEPOSIT: u64 = 4;

/// One organism's staged deposit metadata (kept compact at 40 B so
/// `prepare_for_carrier` scans metadata without touching the 256 B per-entry
/// chemical directions stored in `Deposits::directions`).
#[derive(Debug, Clone, Copy, PartialEq)]
struct Entry {
    organism: OrganismId,
    paid: f64,
    offered: f64,
    /// Its packets: `packets[first..first + count]`.
    first: usize,
    count: usize,
}

/// One cell's share of an entry (compact 16 B layout: `cell` and `entry` are
/// bounded by `u32::MAX`, halving packet DRAM bandwidth across staging,
/// binning, and cell reduction).
#[derive(Debug, Clone, Copy, PartialEq)]
struct Packet {
    cell: u32,
    entry: u32,
    amount: f64,
}

/// What one reduction paid, offered and applied.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct DepositSummary {
    /// Organisms with a staged deposit, including any whose offer was zero.
    pub organisms: usize,
    /// Distinct cells that received a packet.
    pub cells: usize,
    /// `Σ w`: what the organisms paid.
    pub paid: f64,
    /// `Σ ρ w`: what they offered to the field.
    pub offered: f64,
    /// `Σ δ_c`: what the cells received.
    pub applied: f64,
}

impl DepositSummary {
    /// Record the reduction as one `transfer`, debiting what the organisms
    /// paid and crediting what the cells received. Returns the loss charged
    /// to the transfer's dissipation flow.
    ///
    /// In exact arithmetic `applied ≤ offered ≤ paid`. The two sums are
    /// compensated but summed over different sets of terms, so they can
    /// round past each other by one unit in the last place when nothing was
    /// lost at all. In that case the credit is recorded as `paid`. The
    /// ledger closure measures holdings, so this one-ulp difference shows up
    /// in its residual and is not hidden.
    ///
    /// # Errors
    /// As [`TickLedger::transfer`].
    pub fn record(&self, ledger: &mut TickLedger, transfer: Transfer) -> Result<f64, CoreError> {
        ledger.transfer(transfer, self.paid, self.applied.min(self.paid))
    }
}

/// Deposits staged during one tick, reusable from tick to tick so that
/// steady-state ticks do not allocate (§9.4).
#[derive(Debug, Clone)]
pub struct Deposits {
    grid: Option<FieldGrid>,
    entries: Vec<Entry>,
    /// Chemical direction for `entries[i]`, stored in a parallel array so
    /// metadata scans (`prepare_for_carrier`) touch 40 B/entry instead of
    /// 296 B/entry, and reduction reads 256 B-aligned direction rows directly.
    directions: Vec<[f64; CHANNELS]>,
    packets: Vec<Packet>,
    /// What each occupied cell of the last reduction received: a slot a
    /// packet, so that each run of cells has its own.
    received: Vec<f64>,
    /// Each entry's organism and index, sorted by organism.
    identities: Vec<(OrganismId, usize)>,
    /// Packet indices in organism identity order, before grouping by cell.
    sequence: Vec<u32>,
    /// True when the last `prepare_for_carrier` proved `packets` is already in
    /// strictly ascending identity order (`0..packets.len()`), allowing
    /// grouping and reduction to skip `sequence` indirection completely.
    identity_sequence: bool,
    bins: Bins,
    /// The most deposits one reduction admits.
    organisms: usize,
    applied: bool,
    exchange: ExchangeScratch,
    shares: Vec<f64>,
}

/// One disjoint per-source merge unit produced by
/// [`Deposits::prepare_reset_and_append_tasks`], copying a single tile's
/// entries, directions, and re-indexed packets into the merged destination
/// [`Deposits`] buffer and clearing the source lane.
pub struct DepositMergeTask<'a, 'b> {
    src: &'a mut Deposits,
    entry_offset: usize,
    packet_offset: usize,
    dst_entries: &'b mut [Entry],
    dst_directions: &'b mut [[f64; CHANNELS]],
    dst_packets: &'b mut [Packet],
}

impl DepositMergeTask<'_, '_> {
    /// Execute this tile's disjoint copy and clear its source lane.
    pub fn run(&mut self) {
        if !self.dst_packets.is_empty() {
            if self.entry_offset == 0 {
                self.dst_packets.copy_from_slice(&self.src.packets);
            } else {
                #[expect(
                    clippy::cast_possible_truncation,
                    reason = "entry_offset + src.entries <= self.organisms <= u32::MAX"
                )]
                let entry_off_u32 = self.entry_offset as u32;
                for (dst, src_pkt) in self.dst_packets.iter_mut().zip(&self.src.packets) {
                    *dst = Packet {
                        cell: src_pkt.cell,
                        entry: src_pkt.entry + entry_off_u32,
                        amount: src_pkt.amount,
                    };
                }
            }
        }
        if !self.dst_entries.is_empty() {
            self.dst_directions.copy_from_slice(&self.src.directions);
            if self.packet_offset == 0 {
                self.dst_entries.copy_from_slice(&self.src.entries);
            } else {
                let pkt_off = self.packet_offset;
                for (dst, src_ent) in self.dst_entries.iter_mut().zip(&self.src.entries) {
                    *dst = Entry {
                        organism: src_ent.organism,
                        paid: src_ent.paid,
                        offered: src_ent.offered,
                        first: src_ent.first + pkt_off,
                        count: src_ent.count,
                    };
                }
            }
        }
        self.src.clear();
    }
}

impl Default for Deposits {
    fn default() -> Self {
        Self::new()
    }
}

impl Deposits {
    /// Bytes its entries, packets, received amounts and reduction scratch hold
    /// (FL-043).
    #[must_use]
    pub fn allocated_bytes(&self) -> u64 {
        total([
            capacity_bytes(&self.entries),
            capacity_bytes(&self.directions),
            capacity_bytes(&self.packets),
            capacity_bytes(&self.received),
            capacity_bytes(&self.identities),
            capacity_bytes(&self.sequence),
            self.bins.allocated_bytes(),
            self.exchange.allocated_bytes(),
            capacity_bytes(&self.shares),
        ])
    }

    /// No deposits, with no declared capacity: their scratch grows on demand
    /// within the `u32` index range.
    #[must_use]
    pub fn new() -> Self {
        Self {
            grid: None,
            entries: Vec::new(),
            directions: Vec::new(),
            packets: Vec::new(),
            received: Vec::new(),
            identities: Vec::new(),
            sequence: Vec::new(),
            identity_sequence: false,
            bins: Bins::new(DEPOSIT_PACKETS),
            organisms: usize::try_from(u32::MAX).unwrap_or(usize::MAX) / 4,
            applied: false,
            exchange: ExchangeScratch::new(),
            shares: Vec::new(),
        }
    }

    /// No deposits, declared for at most `organisms` deposits a reduction on
    /// `grid` under `grid-cic-v1` (§9.4). Their scratch is admitted against
    /// `limits` and allocated now, so staging and reducing within the
    /// declaration never allocates, and staging beyond it is refused.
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

    /// No deposits, declared for at most `organisms` deposits a reduction on
    /// `grid` under `kernel` (FL-053, §9.4, FL-043).
    ///
    /// # Errors
    /// As [`Deposits::with_capacity`], plus [`CoreError::AllocationFailed`] if
    /// footprint scratch cannot be reserved.
    pub fn with_capacity_for(
        grid: &FieldGrid,
        organisms: u64,
        kernel: ExchangeKernel,
        limits: &BufferLimits,
    ) -> Result<Self, CoreError> {
        let overflow = || CoreError::Overflow {
            quantity: DEPOSIT_PACKETS,
        };
        let max_cells = kernel.max_cells(grid);
        let packets_per_deposit = u64::try_from(max_cells).map_err(|_| overflow())?;
        let packets = organisms
            .checked_mul(packets_per_deposit)
            .ok_or_else(overflow)?;
        let per_entry_bytes =
            (std::mem::size_of::<Entry>() + std::mem::size_of::<[f64; CHANNELS]>()) as u64;
        let entry_bytes = organisms
            .checked_mul(per_entry_bytes)
            .ok_or_else(overflow)?;
        let received_bytes = packets
            .checked_mul(std::mem::size_of::<f64>() as u64)
            .ok_or_else(overflow)?;
        limits.admit(DEPOSIT_PACKETS, entry_bytes)?;
        limits.admit(DEPOSIT_PACKETS, received_bytes)?;
        let bins = Bins::with_capacity(DEPOSIT_PACKETS, grid.cell_count(), packets, limits)?;
        let exchange = ExchangeScratch::for_kernel(kernel, grid)?;
        let shares = if kernel.is_grid_cic() {
            Vec::new()
        } else {
            Vec::with_capacity(max_cells)
        };
        let organisms = usize::try_from(organisms).map_err(|_| overflow())?;
        let packets = usize::try_from(packets).map_err(|_| overflow())?;
        Ok(Self {
            entries: Vec::with_capacity(organisms),
            directions: Vec::with_capacity(organisms),
            packets: Vec::with_capacity(packets),
            received: Vec::with_capacity(packets),
            identities: Vec::with_capacity(organisms),
            sequence: Vec::with_capacity(packets),
            bins,
            organisms,
            exchange,
            shares,
            ..Self::new()
        })
    }

    /// Forget every staged deposit, keeping the buffers.
    pub fn clear(&mut self) {
        self.grid = None;
        self.entries.clear();
        self.directions.clear();
        self.packets.clear();
        self.identities.clear();
        self.sequence.clear();
        self.identity_sequence = false;
        self.bins.clear();
        self.applied = false;
    }

    /// The most deposits one reduction admits.
    #[must_use]
    pub const fn organisms(&self) -> usize {
        self.organisms
    }

    /// The cell bins of the last reduction: positions in the reduction's
    /// identity-ordered packet sequence, grouped by cell (FL-027).
    #[must_use]
    pub const fn bins(&self) -> &Bins {
        &self.bins
    }

    /// The allocated capacity of every scratch buffer, in entries: equal
    /// before and after staging and reducing within the declaration.
    #[must_use]
    pub fn allocated(&self) -> [usize; 7] {
        let (offsets, order) = self.bins.allocated();
        [
            self.entries.capacity(),
            self.packets.capacity(),
            self.received.capacity(),
            self.identities.capacity(),
            self.sequence.capacity(),
            offsets,
            order,
        ]
    }

    /// Staged deposits.
    #[must_use]
    pub fn len(&self) -> usize {
        self.entries.len()
    }

    /// Whether nothing is staged.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    /// Whether these deposits were applied.
    #[must_use]
    pub const fn is_applied(&self) -> bool {
        self.applied
    }

    /// Staged deposit `index`'s organism, payment and offer, in staging
    /// order. A device's emission is compared with these (FL-032).
    #[must_use]
    pub fn entry(&self, index: usize) -> Option<(OrganismId, f64, f64)> {
        self.entries
            .get(index)
            .map(|entry| (entry.organism, entry.paid, entry.offered))
    }

    /// Staged deposit `index`'s packets, `(cell, amount)`, in staging order;
    /// none for an index past the staged deposits.
    pub fn entry_packets(&self, index: usize) -> impl Iterator<Item = (usize, f64)> + '_ {
        let packets = self
            .entries
            .get(index)
            .and_then(|entry| self.packets.get(entry.first..entry.first + entry.count))
            .unwrap_or_default();
        packets
            .iter()
            .map(|packet| (packet.cell as usize, packet.amount))
    }

    /// Stage `organism`'s deposit. It paid `paid` and offers `offered ≤ paid`
    /// to the cells of its footprint at `position` (wrapped onto the torus),
    /// with chemical `direction`, `||direction||₂ ≤ 1`.
    ///
    /// # Errors
    /// - [`CoreError::StateConflict`] when the deposits were already
    ///   applied, or were staged for another grid.
    /// - [`CoreError::BudgetExhausted`] for more deposits than these were
    ///   declared for ([`Deposits::with_capacity`]).
    /// - [`CoreError::NumericalInvalid`] for a nonfinite or negative amount,
    ///   an offer above the payment, a nonfinite direction or one outside
    ///   the unit ball (squares summed in channel order), or a nonfinite
    ///   position.
    ///
    /// Nothing is staged on error.
    pub fn push(
        &mut self,
        grid: &FieldGrid,
        organism: OrganismId,
        position: [f64; 2],
        paid: f64,
        offered: f64,
        direction: &[f64; CHANNELS],
    ) -> Result<(), CoreError> {
        self.push_with(
            grid,
            ExchangeKernel::GridCicV1,
            organism,
            position,
            paid,
            offered,
            direction,
        )
    }

    /// Stage `organism`'s deposit under `kernel` (FL-053).
    ///
    /// # Errors
    /// As [`Deposits::push`]. Nothing is staged on error.
    #[expect(
        clippy::too_many_arguments,
        reason = "mirrors Deposits::push with the explicit exchange kernel"
    )]
    pub fn push_with(
        &mut self,
        grid: &FieldGrid,
        kernel: ExchangeKernel,
        organism: OrganismId,
        position: [f64; 2],
        paid: f64,
        offered: f64,
        direction: &[f64; CHANNELS],
    ) -> Result<(), CoreError> {
        self.check_entry(grid, paid, offered, direction)?;
        match kernel {
            ExchangeKernel::GridCicV1 => {
                let stencil = ExchangeStencil::at(grid, position)?;
                let shares = split(&stencil, offered);
                self.stage_stencil(grid, organism, paid, offered, direction, &stencil, shares);
            }
            ExchangeKernel::FixedWorldGaussianV1 { .. } => {
                kernel.footprint_into(grid, position, &mut self.exchange)?;
                split_slice(self.exchange.cells(), offered, &mut self.shares);
                let entry = self.entries.len();
                #[expect(
                    clippy::cast_possible_truncation,
                    reason = "check_entry enforces entries.len() < self.organisms <= u32::MAX and grid.cell_count() <= u32::MAX"
                )]
                let entry_u32 = entry as u32;
                self.grid = Some(*grid);
                let first = self.packets.len();
                for (&(cell, _), &amount) in self.exchange.cells().iter().zip(&self.shares) {
                    if amount > 0.0 {
                        #[expect(
                            clippy::cast_possible_truncation,
                            reason = "cell < grid.cell_count() <= u32::MAX"
                        )]
                        let cell_u32 = cell as u32;
                        self.packets.push(Packet {
                            cell: cell_u32,
                            entry: entry_u32,
                            amount,
                        });
                    }
                }
                self.entries.push(Entry {
                    organism,
                    paid: paid + 0.0,
                    offered: offered + 0.0,
                    first,
                    count: self.packets.len() - first,
                });
                self.directions.push(*direction);
            }
        }
        Ok(())
    }

    /// Stage `organism`'s deposit using a precomputed `grid-cic-v1`
    /// [`ExchangeStencil`], avoiding redundant stencil computation when
    /// multiple deposit streams share the exact same position.
    ///
    /// # Errors
    /// As [`Deposits::push`]. Nothing is staged on error.
    #[inline]
    pub fn push_stencil(
        &mut self,
        grid: &FieldGrid,
        organism: OrganismId,
        paid: f64,
        offered: f64,
        direction: &[f64; CHANNELS],
        stencil: &ExchangeStencil,
    ) -> Result<(), CoreError> {
        self.check_entry(grid, paid, offered, direction)?;
        let shares = split(stencil, offered);
        self.stage_stencil(grid, organism, paid, offered, direction, stencil, shares);
        Ok(())
    }

    /// Stage `organism`'s deposit using a precomputed [`ExchangeKernel`]
    /// footprint (`(cell_index, weight)` pairs from
    /// [`ExchangeKernel::footprint_into`] in ascending cell order), avoiding
    /// redundant Gaussian evaluations when multiple streams share a position.
    ///
    /// # Errors
    /// As [`Deposits::push`], [`CoreError::StateConflict`] for cells outside
    /// `grid` or not in strictly ascending order, and
    /// [`CoreError::NumericalInvalid`] for a nonfinite or negative weight.
    /// Nothing is staged on error.
    pub fn push_footprint(
        &mut self,
        grid: &FieldGrid,
        organism: OrganismId,
        paid: f64,
        offered: f64,
        direction: &[f64; CHANNELS],
        footprint: &[(usize, f64)],
    ) -> Result<(), CoreError> {
        self.check_entry(grid, paid, offered, direction)?;
        let mut previous = None;
        for &(cell, weight) in footprint {
            if u64::try_from(cell).map_or(true, |cell| cell >= grid.cell_count())
                || previous.is_some_and(|previous| cell <= previous)
            {
                return Err(CoreError::StateConflict {
                    operation: "stage a deposit footprint",
                    detail: format!("cell {cell} out of order or outside the grid"),
                });
            }
            if !weight.is_finite() || weight < 0.0 {
                return Err(CoreError::NumericalInvalid {
                    quantity: "deposit footprint weight",
                    detail: format!("weight {weight:?} must be finite and nonnegative"),
                });
            }
            previous = Some(cell);
        }
        split_slice(footprint, offered, &mut self.shares);
        let entry = self.entries.len();
        #[expect(
            clippy::cast_possible_truncation,
            reason = "check_entry enforces entries.len() < self.organisms <= u32::MAX and grid.cell_count() <= u32::MAX"
        )]
        let entry_u32 = entry as u32;
        self.grid = Some(*grid);
        let first = self.packets.len();
        for (&(cell, _), &amount) in footprint.iter().zip(&self.shares) {
            if amount > 0.0 {
                #[expect(
                    clippy::cast_possible_truncation,
                    reason = "cell < grid.cell_count() <= u32::MAX"
                )]
                let cell_u32 = cell as u32;
                self.packets.push(Packet {
                    cell: cell_u32,
                    entry: entry_u32,
                    amount,
                });
            }
        }
        self.entries.push(Entry {
            organism,
            paid: paid + 0.0,
            offered: offered + 0.0,
            first,
            count: self.packets.len() - first,
        });
        self.directions.push(*direction);
        Ok(())
    }

    /// Stage `organism`'s deposit as [`Deposits::push`] would, with the
    /// footprint split a backend computed: `packets`, `(cell, amount)` in
    /// increasing cell order, are the cells of the split that receive a
    /// positive amount (FL-032). The host cannot redo the split without
    /// the position, so it checks what the split guarantees: at most four
    /// cells of `grid`, each amount finite and positive, and their sum,
    /// rounded down, at most the offer.
    ///
    /// # Errors
    /// As [`Deposits::push`], and [`CoreError::StateConflict`] for packets
    /// the split cannot give.
    ///
    /// Nothing is staged on error.
    pub fn push_split(
        &mut self,
        grid: &FieldGrid,
        organism: OrganismId,
        paid: f64,
        offered: f64,
        direction: &[f64; CHANNELS],
        packets: &[(usize, f64)],
    ) -> Result<(), CoreError> {
        self.check_entry(grid, paid, offered, direction)?;
        let refuse = |detail: String| CoreError::StateConflict {
            operation: "stage a backend's deposit split",
            detail,
        };
        if packets.len() > 4 {
            return Err(refuse(format!("{} packets", packets.len())));
        }
        let mut sum = 0.0;
        let mut previous = None;
        for &(cell, amount) in packets {
            if u64::try_from(cell).map_or(true, |cell| cell >= grid.cell_count())
                || previous.is_some_and(|previous| cell <= previous)
            {
                return Err(refuse(format!(
                    "cell {cell} out of order or outside the grid in {packets:?}"
                )));
            }
            if !(amount.is_finite() && amount > 0.0) {
                return Err(refuse(format!(
                    "amount {amount:e} for an offer of {offered:e}"
                )));
            }
            sum = add_down(sum, amount);
            previous = Some(cell);
        }
        if sum > offered {
            return Err(refuse(format!(
                "packets summing to {sum:e} for an offer of {offered:e}"
            )));
        }
        self.stage(
            grid,
            organism,
            paid,
            offered,
            direction,
            packets.iter().copied(),
        );
        Ok(())
    }

    /// [`Deposits::push`]'s checks of everything but the position.
    #[inline]
    fn check_entry(
        &self,
        grid: &FieldGrid,
        paid: f64,
        offered: f64,
        direction: &[f64; CHANNELS],
    ) -> Result<(), CoreError> {
        #[cold]
        #[inline(never)]
        fn err_already_applied() -> CoreError {
            CoreError::StateConflict {
                operation: "stage deposit",
                detail: "these deposits were already applied; clear them first".into(),
            }
        }
        #[cold]
        #[inline(never)]
        fn err_other_grid() -> CoreError {
            CoreError::StateConflict {
                operation: "stage deposit",
                detail: "these deposits were staged for another grid".into(),
            }
        }
        #[cold]
        #[inline(never)]
        fn err_cell_overflow() -> CoreError {
            CoreError::Overflow {
                quantity: DEPOSIT_PACKETS,
            }
        }
        #[cold]
        #[inline(never)]
        fn err_budget_exhausted(entries: usize, organisms: usize) -> CoreError {
            CoreError::BudgetExhausted {
                budget: DEPOSIT_PACKETS,
                required: u64::try_from(entries + 1).unwrap_or(u64::MAX),
                available: u64::try_from(organisms).unwrap_or(u64::MAX),
            }
        }
        #[cold]
        #[inline(never)]
        fn err_invalid_amount(quantity: &'static str, value: f64) -> CoreError {
            CoreError::NumericalInvalid {
                quantity,
                detail: format!("{value} is not a finite nonnegative energy"),
            }
        }
        #[cold]
        #[inline(never)]
        fn err_offer_exceeds_paid(offered: f64, paid: f64) -> CoreError {
            CoreError::NumericalInvalid {
                quantity: "deposit offer",
                detail: format!("offers {offered} but paid only {paid}"),
            }
        }
        #[cold]
        #[inline(never)]
        fn err_invalid_direction(squared: f64) -> CoreError {
            CoreError::NumericalInvalid {
                quantity: "deposit direction",
                detail: format!("||a||² = {squared} is outside the unit ball"),
            }
        }

        if self.applied {
            return Err(err_already_applied());
        }
        if self.grid.is_some_and(|staged| staged != *grid) {
            return Err(err_other_grid());
        }
        if u32::try_from(grid.cell_count()).is_err() {
            return Err(err_cell_overflow());
        }
        if self.entries.len() >= self.organisms {
            return Err(err_budget_exhausted(self.entries.len(), self.organisms));
        }
        if !flife_core::numerics::is_finite_nonneg(paid) {
            return Err(err_invalid_amount("deposit payment", paid));
        }
        if !flife_core::numerics::is_finite_nonneg(offered) {
            return Err(err_invalid_amount("deposit offer", offered));
        }
        if offered > paid {
            return Err(err_offer_exceeds_paid(offered, paid));
        }
        let squared = direction
            .iter()
            .fold(0.0, |total, &component| total + component * component);
        // `squared` is a sum of squares starting from `+0.0`, so it is either
        // `+0.0`, positive finite, `+Inf`, or `NaN` — unsigned bit comparison
        // accepts `[+0.0, 1.0]` and rejects `> 1.0`, `+Inf`, and `NaN` without
        // emitting `llvm.is.fpclass`.
        if squared.to_bits() > 1.0_f64.to_bits() {
            return Err(err_invalid_direction(squared));
        }
        Ok(())
    }

    /// Stage a checked `grid-cic-v1` deposit with at most 4 packets using a
    /// single batched `packets.extend_from_slice` write.
    #[inline]
    #[expect(
        clippy::too_many_arguments,
        reason = "mirrors Deposits::stage specialized for fixed-size 4-cell CIC stencil"
    )]
    fn stage_stencil(
        &mut self,
        grid: &FieldGrid,
        organism: OrganismId,
        paid: f64,
        offered: f64,
        direction: &[f64; CHANNELS],
        stencil: &ExchangeStencil,
        shares: [f64; 4],
    ) {
        let entry = self.entries.len();
        #[expect(
            clippy::cast_possible_truncation,
            reason = "check_entry enforces entries.len() < self.organisms <= u32::MAX and grid.cell_count() <= u32::MAX"
        )]
        let entry_u32 = entry as u32;
        self.grid = Some(*grid);
        let first = self.packets.len();
        let mut batch = [Packet {
            cell: 0,
            entry: entry_u32,
            amount: 0.0,
        }; 4];
        let mut count = 0_usize;
        for (&cell, amount) in stencil.cells().iter().zip(shares) {
            if amount > 0.0 {
                #[expect(
                    clippy::cast_possible_truncation,
                    reason = "cell < grid.cell_count() <= u32::MAX"
                )]
                let cell_u32 = cell as u32;
                batch[count] = Packet {
                    cell: cell_u32,
                    entry: entry_u32,
                    amount,
                };
                count += 1;
            }
        }
        match count {
            0 => {}
            1 => self.packets.extend_from_slice(&batch[..1]),
            2 => self.packets.extend_from_slice(&batch[..2]),
            3 => self.packets.extend_from_slice(&batch[..3]),
            _ => self.packets.extend_from_slice(&batch),
        }
        self.entries.push(Entry {
            organism,
            paid: paid + 0.0,
            offered: offered + 0.0,
            first,
            count,
        });
        self.directions.push(*direction);
    }

    /// Stage a checked deposit whose cells receive `shares`, keeping the
    /// positive ones.
    fn stage(
        &mut self,
        grid: &FieldGrid,
        organism: OrganismId,
        paid: f64,
        offered: f64,
        direction: &[f64; CHANNELS],
        shares: impl Iterator<Item = (usize, f64)>,
    ) {
        let entry = self.entries.len();
        #[expect(
            clippy::cast_possible_truncation,
            reason = "check_entry enforces entries.len() < self.organisms <= u32::MAX and grid.cell_count() <= u32::MAX"
        )]
        let entry_u32 = entry as u32;
        self.grid = Some(*grid);
        let first = self.packets.len();
        for (cell, amount) in shares {
            if amount > 0.0 {
                #[expect(
                    clippy::cast_possible_truncation,
                    reason = "cell < grid.cell_count() <= u32::MAX"
                )]
                let cell_u32 = cell as u32;
                self.packets.push(Packet {
                    cell: cell_u32,
                    entry: entry_u32,
                    amount,
                });
            }
        }
        self.entries.push(Entry {
            organism,
            paid: paid + 0.0,
            offered: offered + 0.0,
            first,
            count: self.packets.len() - first,
        });
        self.directions.push(*direction);
    }

    /// Forget every staged deposit and give these deposits room to stage
    /// exactly `organisms` deposits and their packets, and no more room than
    /// that: deposits that only stage, and are then appended to deposits
    /// declared for the whole reduction ([`Deposits::append`]). Their own
    /// declared limit is unchanged.
    ///
    /// # Errors
    /// [`CoreError::AllocationFailed`] if the room cannot be reserved;
    /// [`CoreError::Overflow`] if its size overflows.
    pub fn fit_staging(&mut self, organisms: usize) -> Result<(), CoreError> {
        self.fit_staging_for(organisms, PACKETS_PER_DEPOSIT as usize)
    }

    /// [`Deposits::fit_staging`] sized for `kernel` on `grid`, reserving
    /// footprint and share scratch as well as entries and packets so steady-state
    /// staging allocates nothing (FL-053, FL-043).
    ///
    /// # Errors
    /// As [`Deposits::fit_staging`].
    pub fn fit_staging_for_kernel(
        &mut self,
        grid: &FieldGrid,
        organisms: usize,
        kernel: ExchangeKernel,
    ) -> Result<(), CoreError> {
        self.fit_staging_for(organisms, kernel.max_cells(grid))?;
        self.exchange = ExchangeScratch::for_kernel(kernel, grid)?;
        Ok(())
    }

    /// [`Deposits::fit_staging`] sized for at most `max_packets_per_deposit`
    /// cells per deposit (FL-053, FL-043).
    ///
    /// # Errors
    /// As [`Deposits::fit_staging`].
    pub fn fit_staging_for(
        &mut self,
        organisms: usize,
        max_packets_per_deposit: usize,
    ) -> Result<(), CoreError> {
        self.clear();
        let packets =
            organisms
                .checked_mul(max_packets_per_deposit)
                .ok_or(CoreError::Overflow {
                    quantity: DEPOSIT_PACKETS,
                })?;
        fit(&mut self.entries, organisms)?;
        fit(&mut self.directions, organisms)?;
        fit(&mut self.packets, packets)?;
        if max_packets_per_deposit > PACKETS_PER_DEPOSIT as usize {
            fit(&mut self.shares, max_packets_per_deposit)?;
        } else {
            self.shares = Vec::new();
        }
        Ok(())
    }

    /// Move `other`'s staged deposits after these, in the order `other`
    /// staged them: the same entries and packets these deposits would hold
    /// had each been pushed here instead, so reducing them gives the same
    /// field and the same summary. `other` is left empty, with its room.
    ///
    /// # Errors
    /// - [`CoreError::StateConflict`] when either was applied, or they were
    ///   staged for different grids.
    /// - [`CoreError::BudgetExhausted`] when these deposits were declared for
    ///   fewer than both hold together, naming the first that does not fit,
    ///   as [`Deposits::push`] would.
    ///
    /// Nothing moves on error.
    pub fn append(&mut self, other: &mut Self) -> Result<(), CoreError> {
        if self.applied || other.applied {
            return Err(CoreError::StateConflict {
                operation: "append deposits",
                detail: "these deposits were already applied; clear them first".into(),
            });
        }
        if let (Some(staged), Some(appended)) = (self.grid, other.grid)
            && staged != appended
        {
            return Err(CoreError::StateConflict {
                operation: "append deposits",
                detail: "these deposits were staged for another grid".into(),
            });
        }
        if other.entries.len() > self.organisms.saturating_sub(self.entries.len()) {
            return Err(CoreError::BudgetExhausted {
                budget: DEPOSIT_PACKETS,
                required: u64::try_from(self.organisms.saturating_add(1)).unwrap_or(u64::MAX),
                available: u64::try_from(self.organisms).unwrap_or(u64::MAX),
            });
        }
        let entries = self.entries.len();
        let packets = self.packets.len();
        if !other.packets.is_empty() {
            self.packets.extend_from_slice(&other.packets);
            if entries > 0 {
                #[expect(
                    clippy::cast_possible_truncation,
                    reason = "entries + other.entries <= self.organisms <= u32::MAX"
                )]
                let entry_offset = entries as u32;
                for packet in &mut self.packets[packets..] {
                    packet.entry += entry_offset;
                }
            }
        }
        if !other.entries.is_empty() {
            self.entries.extend_from_slice(&other.entries);
            self.directions.extend_from_slice(&other.directions);
            if packets > 0 {
                for entry in &mut self.entries[entries..] {
                    entry.first += packets;
                }
            }
        }
        if other.grid.is_some() {
            self.grid = other.grid;
        }
        other.clear();
        Ok(())
    }

    /// Validate and prepare disjoint per-lane merge tasks for
    /// [`Deposits::reset_and_append_all_on`] so callers (such as
    /// `TickLedger::replay_logs_with_on`) can execute the deposit merge inside
    /// an existing parallel scope with zero extra barrier.
    ///
    /// Returns `Ok(None)` when the merge completed serially inline (`workers <= 1`,
    /// below the parallel packet threshold, or at most one source).
    ///
    /// # Errors
    /// As [`Deposits::append`] on the first conflicting or overflowing source;
    /// on error `self` is left empty and sources are untouched.
    #[expect(
        clippy::too_many_lines,
        reason = "atomic pre-validation, buffer reservation, and disjoint slice splitting before parallel merge"
    )]
    pub fn prepare_reset_and_append_tasks<'a, 'b>(
        &'b mut self,
        sources: &'a mut [&mut Self],
        workers: usize,
    ) -> Result<Option<Vec<DepositMergeTask<'a, 'b>>>, CoreError> {
        const PARALLEL_PACKETS_MIN: usize = 8_192;

        // Validate every source before mutating `self` or clearing any source,
        // matching `self.clear(); for src in sources { self.append(src)?; }`.
        let mut effective_grid: Option<FieldGrid> = None;
        let mut total_entries = 0_usize;
        let mut total_packets = 0_usize;
        for src in sources.iter() {
            if src.applied {
                self.clear();
                return Err(CoreError::StateConflict {
                    operation: "append deposits",
                    detail: "these deposits were already applied; clear them first".into(),
                });
            }
            if let (Some(staged), Some(appended)) = (effective_grid, src.grid)
                && staged != appended
            {
                self.clear();
                return Err(CoreError::StateConflict {
                    operation: "append deposits",
                    detail: "these deposits were staged for another grid".into(),
                });
            }
            if src.entries.len() > self.organisms.saturating_sub(total_entries) {
                self.clear();
                return Err(CoreError::BudgetExhausted {
                    budget: DEPOSIT_PACKETS,
                    required: u64::try_from(self.organisms.saturating_add(1)).unwrap_or(u64::MAX),
                    available: u64::try_from(self.organisms).unwrap_or(u64::MAX),
                });
            }
            if src.grid.is_some() {
                effective_grid = src.grid;
            }
            total_entries += src.entries.len();
            total_packets = total_packets
                .checked_add(src.packets.len())
                .ok_or_else(|| {
                    self.clear();
                    CoreError::Overflow {
                        quantity: DEPOSIT_PACKETS,
                    }
                })?;
        }

        if workers <= 1 || total_packets < PARALLEL_PACKETS_MIN || sources.len() <= 1 {
            self.clear();
            for src in sources.iter_mut() {
                self.append(src)?;
            }
            return Ok(None);
        }

        // Reserve destination buffers before mutating `self` so an OOM refusal
        // leaves `self` empty and every source untouched.
        if self.entries.capacity() < total_entries
            && self
                .entries
                .try_reserve_exact(total_entries - self.entries.len())
                .is_err()
        {
            self.clear();
            return Err(CoreError::AllocationFailed {
                buffer: DEPOSIT_PACKETS,
                bytes: u64::try_from(total_entries.saturating_mul(std::mem::size_of::<Entry>()))
                    .unwrap_or(u64::MAX),
            });
        }
        if self.directions.capacity() < total_entries
            && self
                .directions
                .try_reserve_exact(total_entries - self.directions.len())
                .is_err()
        {
            self.clear();
            return Err(CoreError::AllocationFailed {
                buffer: DEPOSIT_PACKETS,
                bytes: u64::try_from(
                    total_entries.saturating_mul(std::mem::size_of::<[f64; CHANNELS]>()),
                )
                .unwrap_or(u64::MAX),
            });
        }
        if self.packets.capacity() < total_packets
            && self
                .packets
                .try_reserve_exact(total_packets - self.packets.len())
                .is_err()
        {
            self.clear();
            return Err(CoreError::AllocationFailed {
                buffer: DEPOSIT_PACKETS,
                bytes: u64::try_from(total_packets.saturating_mul(std::mem::size_of::<Packet>()))
                    .unwrap_or(u64::MAX),
            });
        }

        // Preserve initialized `entries`/`directions`/`packets` capacity and
        // length on steady-state ticks so resizing to `total_entries` /
        // `total_packets` avoids serial zero-initialization before workers
        // overwrite every element in parallel.
        self.grid = effective_grid;
        self.identities.clear();
        self.sequence.clear();
        self.identity_sequence = false;
        self.bins.clear();
        self.applied = false;

        let dummy_entry = Entry {
            organism: OrganismId::new(0),
            paid: 0.0,
            offered: 0.0,
            first: 0,
            count: 0,
        };
        let dummy_packet = Packet {
            cell: 0,
            entry: 0,
            amount: 0.0,
        };
        if self.entries.len() >= total_entries {
            self.entries.truncate(total_entries);
        } else {
            self.entries.resize(total_entries, dummy_entry);
        }
        if self.directions.len() >= total_entries {
            self.directions.truncate(total_entries);
        } else {
            self.directions.resize(total_entries, [0.0; CHANNELS]);
        }
        if self.packets.len() >= total_packets {
            self.packets.truncate(total_packets);
        } else {
            self.packets.resize(total_packets, dummy_packet);
        }

        let mut tasks: Vec<DepositMergeTask<'_, '_>> = Vec::with_capacity(sources.len());
        let mut rem_entries = self.entries.as_mut_slice();
        let mut rem_directions = self.directions.as_mut_slice();
        let mut rem_packets = self.packets.as_mut_slice();
        let mut entry_cursor = 0_usize;
        let mut packet_cursor = 0_usize;
        for src in sources.iter_mut() {
            let e_len = src.entries.len();
            let p_len = src.packets.len();
            let (e_head, e_tail) = rem_entries.split_at_mut(e_len);
            rem_entries = e_tail;
            let (d_head, d_tail) = rem_directions.split_at_mut(e_len);
            rem_directions = d_tail;
            let (p_head, p_tail) = rem_packets.split_at_mut(p_len);
            rem_packets = p_tail;
            tasks.push(DepositMergeTask {
                src,
                entry_offset: entry_cursor,
                packet_offset: packet_cursor,
                dst_entries: e_head,
                dst_directions: d_head,
                dst_packets: p_head,
            });
            entry_cursor += e_len;
            packet_cursor += p_len;
        }
        Ok(Some(tasks))
    }

    /// Clear `self` and append every source deposit lane in `sources` in order
    /// using up to `workers` threads, copying disjoint entry, direction, and
    /// packet slices in parallel without extra heap allocations.
    ///
    /// # Errors
    /// As [`Deposits::append`] on the first conflicting or overflowing source;
    /// on error `self` is left empty and sources are untouched.
    pub fn reset_and_append_all_on(
        &mut self,
        sources: &mut [&mut Self],
        workers: usize,
    ) -> Result<(), CoreError> {
        if let Some(mut tasks) = self.prepare_reset_and_append_tasks(sources, workers)? {
            flife_core::pool::parallel_tasks(workers, "merge deposits", &mut tasks, |_, task| {
                task.run();
            })?;
        }
        Ok(())
    }
}

/// Empty `vector` and give it room for exactly `count` values.
fn fit<T>(vector: &mut Vec<T>, count: usize) -> Result<(), CoreError> {
    vector.clear();
    if vector.capacity() > count {
        vector.shrink_to(count);
    }
    vector
        .try_reserve_exact(count)
        .map_err(|_| CoreError::AllocationFailed {
            buffer: DEPOSIT_PACKETS,
            bytes: u64::try_from(count.saturating_mul(std::mem::size_of::<T>()))
                .unwrap_or(u64::MAX),
        })
}

/// `offered` over `stencil`'s cells: every cell but the largest-weight one
/// gets `offered w_c`, and that one gets the remainder, rounded down.
#[inline]
pub(crate) fn split(stencil: &ExchangeStencil, offered: f64) -> [f64; 4] {
    let weights = stencil.weights();
    let mut largest = 0;
    for (index, &weight) in weights.iter().enumerate() {
        if weight > weights[largest] {
            largest = index;
        }
    }
    let mut shares = [0.0; 4];
    let mut others = 0.0;
    for (index, (&weight, share)) in weights.iter().zip(&mut shares).enumerate() {
        if index != largest {
            *share = offered * weight;
            others = add_up(others, *share);
        }
    }
    if let Some(share) = shares.get_mut(largest) {
        *share = sub_down(offered, others).max(0.0);
    }
    shares
}

/// Conservative multi-cell split for arbitrary footprints (FL-053): every
/// share is nonnegative and `Σ_c share_c ≤ offered` holds in exact
/// arithmetic, so a deposit never creates energy.
fn split_slice(cells: &[(usize, f64)], offered: f64, shares: &mut Vec<f64>) {
    shares.clear();
    shares.resize(cells.len(), 0.0);
    if cells.is_empty() || offered <= 0.0 {
        return;
    }
    let mut largest = 0;
    for (index, &(_, weight)) in cells.iter().enumerate() {
        if weight > cells[largest].1 {
            largest = index;
        }
    }
    if cells[largest].1 <= 0.0 {
        return;
    }
    let mut others = 0.0;
    for (index, (&(_, weight), share)) in cells.iter().zip(shares.iter_mut()).enumerate() {
        if index != largest {
            *share = offered * weight;
            others = add_up(others, *share);
        }
    }
    if others <= offered {
        if let Some(share) = shares.get_mut(largest) {
            *share = sub_down(offered, others).max(0.0);
        }
        return;
    }
    // Extreme edge case (e.g., subnormal offer or huge cell count where the
    // upper-bounded sum of non-largest shares passed `offered`): clamp
    // monotonically so `add_up` running sum never exceeds `offered`.
    let mut running = 0.0;
    for (&(_, weight), share) in cells.iter().zip(shares.iter_mut()) {
        let mut amount = offered * weight;
        if add_up(running, amount) > offered {
            amount = sub_down(offered, running).max(0.0);
            while amount > 0.0 && add_up(running, amount) > offered {
                amount = amount.next_down();
            }
        }
        *share = amount;
        running = add_up(running, amount);
    }
}

/// `a + b`, rounded so that it is never below the exact sum.
fn add_up(a: f64, b: f64) -> f64 {
    -add_down(-a, -b)
}

#[cold]
#[inline(never)]
fn round_down_f32_neg(value: f64) -> f32 {
    let nearest = value as f32;
    if f64::from(nearest) > value {
        nearest.next_down()
    } else {
        nearest
    }
}

/// The largest F32 value at or below `value`, for `value ≥ 0`.
#[inline]
pub(crate) fn round_down_f32(value: f64) -> f32 {
    if value >= f64::from(f32::MAX) {
        return f32::MAX;
    }
    if value < 0.0 {
        return round_down_f32_neg(value);
    }
    let nearest = value as f32;
    // Branchless `if f64::from(nearest) > value { nearest.next_down() } else { nearest }`
    // for `0 <= value < f32::MAX`: `nearest > 0` whenever `nearest > value >= 0`,
    // so subtracting 1 from its IEEE-754 bit pattern is exact across normals
    // and subnormals down to `+0.0`.
    let dec = u32::from(f64::from(nearest) > value);
    f32::from_bits(nearest.to_bits().wrapping_sub(dec))
}

/// The fewest packets one thread of [`apply_deposits_on`] reduces: a smaller
/// run costs more to hand to a thread than it saves.
const PACKETS_PER_RUN: usize = 1_024;

/// Result of splitting one organism's paid emission across Carrier 0 (`24`
/// metabolic channels) and Carrier 1 (`8` non-destructive trail channels)
/// under `V2-15` (`dual-carrier-trails`).
///
/// Guarantees `paid_0 + paid_1 <= paid`, `offered_k <= paid_k`, and sub-vector
/// unit-ball norms `‖direction_0‖₂ ≤ 1`, `‖direction_1‖₂ ≤ 1` without
/// renormalization (zero `0/0` NaN).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DualCarrierEmissionSplit {
    /// Paid share allocated to Carrier 0.
    pub paid_0: f64,
    /// Offered energy for Carrier 0 (`<= paid_0`).
    pub offered_0: f64,
    /// Carrier 0 direction (`direction[0..24]` followed by 8 zeros).
    pub direction_0: [f64; CHANNELS],
    /// Paid share allocated to Carrier 1 (trail carrier).
    pub paid_1: f64,
    /// Offered energy for Carrier 1 (`<= paid_1`).
    pub offered_1: f64,
    /// Carrier 1 direction (`direction[24..32]` packed into `[0..8]`, zeros after).
    pub direction_1: [f64; CHANNELS],
}

/// Split one paid emission `(paid, efficiency, direction)` between Carrier 0
/// (`24` channels) and Carrier 1 (`8` trail channels) using configured
/// `trail_share ∈ [0, 1]` (`V2-15`).
///
/// Exact F64 arithmetic:
/// - `paid_1 = (trail_share * paid).min(paid)`
/// - `paid_0 = sub_down(paid, paid_1).max(0.0)`
/// - `offered_0 = (efficiency * paid_0).min(paid_0)`
/// - `offered_1 = (efficiency * paid_1).min(paid_1)`
///
/// # Errors
/// [`CoreError::NumericalInvalid`] for negative/nonfinite `paid`, `efficiency`
/// or `trail_share` outside `[0, 1]`, or a direction outside the unit ball.
pub fn split_dual_carrier_emission(
    paid: f64,
    efficiency: f64,
    trail_share: f64,
    direction: &[f64; CHANNELS],
) -> Result<DualCarrierEmissionSplit, CoreError> {
    if !paid.is_finite() || paid < 0.0 {
        return Err(CoreError::NumericalInvalid {
            quantity: "emission payment",
            detail: format!("{paid:?} is not finite and nonnegative"),
        });
    }
    if !efficiency.is_finite() || !(0.0..=1.0).contains(&efficiency) {
        return Err(CoreError::NumericalInvalid {
            quantity: "emission efficiency",
            detail: format!("{efficiency:?} is outside [0, 1]"),
        });
    }
    if !trail_share.is_finite() || !(0.0..=1.0).contains(&trail_share) {
        return Err(CoreError::NumericalInvalid {
            quantity: "v2.carriers.trail_emission_share",
            detail: format!("{trail_share:?} is outside [0, 1]"),
        });
    }
    let mut norm_sq = 0.0_f64;
    for &c in direction {
        if !c.is_finite() {
            return Err(CoreError::NumericalInvalid {
                quantity: "emission direction",
                detail: format!("nonfinite component {c:?}"),
            });
        }
        norm_sq += c * c;
    }
    if !norm_sq.is_finite() || norm_sq > 1.0 {
        return Err(CoreError::NumericalInvalid {
            quantity: "emission direction",
            detail: format!("squared norm {norm_sq:?} exceeds 1"),
        });
    }
    let paid_1 = (trail_share * paid).min(paid);
    let paid_0 = sub_down(paid, paid_1).max(0.0);
    let offered_0 = (efficiency * paid_0).min(paid_0);
    let offered_1 = (efficiency * paid_1).min(paid_1);
    let mut direction_0 = [0.0_f64; CHANNELS];
    let c0 = CARRIER0_MOMENT_CHANNELS as usize;
    direction_0[..c0].copy_from_slice(&direction[..c0]);
    let mut direction_1 = [0.0_f64; CHANNELS];
    let c1 = CARRIER1_MOMENT_CHANNELS as usize;
    direction_1[..c1].copy_from_slice(&direction[c0..c0 + c1]);
    Ok(DualCarrierEmissionSplit {
        paid_0,
        offered_0,
        direction_0,
        paid_1,
        offered_1,
        direction_1,
    })
}

/// Reduce `deposits` into `field`'s Carrier 0, the next state, and return what
/// was paid, offered and applied. The deposits are marked applied.
///
/// # Errors
/// [`CoreError::StateConflict`] when the deposits were already applied,
/// were staged for another grid, name one organism twice, or the field
/// lacks a moment plane; [`CoreError::LayoutMismatch`] if the field does
/// not hold every cell of its grid in every plane. Nothing is written on
/// error.
pub fn apply_deposits(
    field: &mut FieldState,
    deposits: &mut Deposits,
) -> Result<DepositSummary, CoreError> {
    apply_deposits_on(field, deposits, 1)
}

/// Reduce `deposits` into `carrier` of `field` on one thread (`V2-15`).
///
/// # Errors
/// As [`apply_deposits_to_carrier_on`].
pub fn apply_deposits_to_carrier(
    field: &mut FieldState,
    deposits: &mut Deposits,
    carrier: CarrierLayout,
) -> Result<DepositSummary, CoreError> {
    apply_deposits_to_carrier_on(field, deposits, carrier, 1)
}

/// [`apply_deposits`] on up to `workers` threads targeting `field.carrier0()`.
///
/// # Errors
/// As [`apply_deposits_to_carrier_on`].
pub fn apply_deposits_on(
    field: &mut FieldState,
    deposits: &mut Deposits,
    workers: usize,
) -> Result<DepositSummary, CoreError> {
    let carrier = field.carrier0();
    apply_deposits_to_carrier_on(field, deposits, carrier, workers)
}

/// Reduce multiple [`Deposits`] streams sequentially into `carrier` of `field`
/// in fixed slice order (`streams[0]`, `streams[1]`, ...) inside a single
/// worker-pool dispatch so each worker processes every active stream over its
/// cell partition while those cells stay hot in L1/L2 cache.
///
/// Bit-identical to calling [`apply_deposits_to_carrier_on`] on each stream in
/// slice order.
///
/// # Errors
/// [`CoreError::LayoutMismatch`] if `streams.len() != out.len()`, or as
/// [`apply_deposits_to_carrier_on`]. On validation error nothing is written to
/// `field`.
#[expect(
    clippy::too_many_lines,
    reason = "single-dispatch multi-stream carrier deposit reduction preserving bit-exact per-stream F32 rounding and compensated sums"
)]
pub fn apply_deposit_streams_to_carrier_on(
    field: &mut FieldState,
    streams: &mut [&mut Deposits],
    carrier: CarrierLayout,
    workers: usize,
    out: &mut [Option<DepositSummary>],
) -> Result<(), CoreError> {
    if streams.len() != out.len() {
        return Err(CoreError::LayoutMismatch {
            buffer: "deposit summaries",
            detail: format!(
                "{} deposit streams for {} summary slots",
                streams.len(),
                out.len()
            ),
        });
    }
    if streams.is_empty() {
        return Ok(());
    }
    if streams.len() == 1 {
        out[0] = Some(apply_deposits_to_carrier_on(
            field, streams[0], carrier, workers,
        )?);
        return Ok(());
    }

    // Validate and group every stream before mutating `field`.
    let mut prepared: Vec<(DepositSummary, usize)> = Vec::with_capacity(streams.len());
    let mut active_indices: Vec<usize> = Vec::with_capacity(streams.len());
    let mut total_items = 0_usize;
    let mut heaviest_stream = 0_usize;
    let mut heaviest_items = 0_usize;
    for (idx, stream) in streams.iter_mut().enumerate() {
        let (summary, buckets) = stream.prepare_for_carrier(field, carrier, workers)?;
        let items = stream.bins.order().len();
        let occ = stream.bins.occupied_buckets().len();
        if items > 0 && occ > 0 {
            active_indices.push(idx);
            total_items = total_items.saturating_add(items);
            if items > heaviest_items {
                heaviest_items = items;
                heaviest_stream = idx;
            }
        }
        prepared.push((summary, buckets));
    }
    if active_indices.is_empty() {
        for ((stream, (summary, _)), slot) in streams.iter_mut().zip(prepared).zip(out.iter_mut()) {
            stream.received.clear();
            stream.applied = true;
            *slot = Some(summary);
        }
        return Ok(());
    }
    let buckets = prepared[0].1;
    let values = field.as_mut_slice();
    let energy_start = (carrier.energy_plane as usize) * buckets;
    let moments_start = (carrier.first_moment_plane as usize) * buckets;
    let moment_count = carrier.moment_count as usize;
    let moments_len = moment_count * buckets;
    let (mut energy, moments): (&mut [f32], &mut [f32]) = if energy_start < moments_start {
        let (_, tail) = cut(values, energy_start)?;
        let (e_slice, after_e) = cut(tail, buckets)?;
        let gap = moments_start - (energy_start + buckets);
        let (_, m_tail) = cut(after_e, gap)?;
        let (m_slice, _) = cut(m_tail, moments_len)?;
        (e_slice, m_slice)
    } else {
        let (_, tail) = cut(values, moments_start)?;
        let (m_slice, after_m) = cut(tail, moments_len)?;
        let gap = energy_start - (moments_start + moments_len);
        let (_, e_tail) = cut(after_m, gap)?;
        let (e_slice, _) = cut(e_tail, buckets)?;
        (e_slice, m_slice)
    };

    let base_runs = workers.min(total_items / PACKETS_PER_RUN).max(1);
    let runs = if base_runs <= 1 {
        1
    } else {
        workers
            .saturating_mul(4)
            .min(256)
            .min(total_items / (PACKETS_PER_RUN / 2).max(1))
            .max(base_runs)
    };
    if runs == 1 {
        let mut field_moments: [&mut [f32]; CHANNELS] =
            std::array::from_fn(|_| <&mut [f32]>::default());
        if moment_count > 0 {
            for (channel, plane) in moments.chunks_exact_mut(buckets.max(1)).enumerate() {
                if let Some(slot) = field_moments.get_mut(channel) {
                    *slot = plane;
                }
            }
        }
        for ((stream, (mut summary, _)), slot) in
            streams.iter_mut().zip(prepared).zip(out.iter_mut())
        {
            let occ = stream.bins.occupied_buckets();
            stream.received.clear();
            if stream.bins.order().is_empty() || occ.is_empty() {
                stream.applied = true;
                *slot = Some(summary);
                continue;
            }
            stream.received.resize(occ.len(), 0.0);
            let seq = (!stream.identity_sequence).then_some(stream.sequence.as_slice());
            let count = {
                let mut run = Run {
                    cell_base: 0,
                    occupied_cells: occ,
                    energy: &mut *energy,
                    moment_count,
                    moments: field_moments.each_mut().map(|m| &mut **m),
                    received: stream.received.as_mut_slice(),
                };
                reduce_run(
                    &mut run,
                    stream.bins.offsets(),
                    stream.bins.order(),
                    seq,
                    &stream.packets,
                    &stream.directions,
                )
            };
            let mut applied = CompensatedSum::ZERO;
            for &value in stream.received.get(..count).unwrap_or(&[]) {
                applied.add(value);
            }
            summary.cells = count;
            summary.applied = applied.value();
            stream.applied = true;
            *slot = Some(summary);
        }
        return Ok(());
    }

    // Partition cells into `runs` ranges balanced by the heaviest active stream.
    let heavy_offsets = streams[heaviest_stream].bins.offsets();
    let heavy_items = streams[heaviest_stream].bins.order().len();
    let bounds: Vec<usize> = (0..=runs)
        .map(|run| {
            if run == runs {
                buckets
            } else {
                let target = heavy_items / runs * run + heavy_items % runs * run / runs;
                heavy_offsets
                    .partition_point(|&at| (at as usize) < target)
                    .min(buckets)
            }
        })
        .collect();

    struct FieldSlice<'a> {
        cell_base: usize,
        energy: &'a mut [f32],
        moments: [&'a mut [f32]; CHANNELS],
    }
    let mut field_lanes = Vec::with_capacity(runs);
    for pair in bounds.windows(2) {
        let cell_start = pair[0];
        let cell_end = pair[1];
        let (head, tail) = cut(std::mem::take(&mut energy), cell_end - cell_start)?;
        energy = tail;
        field_lanes.push(FieldSlice {
            cell_base: cell_start,
            energy: head,
            moments: std::array::from_fn(|_| <&mut [f32]>::default()),
        });
    }
    if moment_count > 0 {
        for (channel, plane) in moments.chunks_exact_mut(buckets.max(1)).enumerate() {
            let mut plane = plane;
            for lane in &mut field_lanes {
                let (head, tail) = cut(std::mem::take(&mut plane), lane.energy.len())?;
                plane = tail;
                if let Some(slot) = lane.moments.get_mut(channel) {
                    *slot = head;
                }
            }
        }
    }

    // Prepare per-stream read-only views and per-lane mutable `received` slices.
    struct StreamRead<'a> {
        offsets: &'a [u32],
        order: &'a [u32],
        sequence: Option<&'a [u32]>,
        packets: &'a [Packet],
        directions: &'a [[f64; CHANNELS]],
    }
    struct StreamLane<'a> {
        occupied_cells: &'a [u32],
        received: &'a mut [f64],
        count: usize,
    }
    let stream_count = streams.len();
    let mut stream_reads: Vec<StreamRead<'_>> = Vec::with_capacity(stream_count);
    let mut lane_streams: Vec<Vec<StreamLane<'_>>> = (0..runs)
        .map(|_| Vec::with_capacity(stream_count))
        .collect();
    for stream in streams.iter_mut() {
        let occ_len = stream.bins.occupied_buckets().len();
        if stream.received.len() >= occ_len {
            stream.received.truncate(occ_len);
        } else {
            stream.received.resize(occ_len, 0.0);
        }
        let Deposits {
            directions,
            packets,
            received,
            sequence,
            identity_sequence,
            bins,
            ..
        } = &mut **stream;
        let occupied_buckets = bins.occupied_buckets();
        stream_reads.push(StreamRead {
            offsets: bins.offsets(),
            order: bins.order(),
            sequence: (!*identity_sequence).then_some(sequence.as_slice()),
            packets: packets.as_slice(),
            directions: directions.as_slice(),
        });
        let mut rem_received = received.as_mut_slice();
        let mut occ_cursor = 0_usize;
        for (run_idx, pair) in bounds.windows(2).enumerate() {
            let cell_end = pair[1];
            let occ_end = if run_idx + 1 == runs {
                occupied_buckets.len()
            } else {
                occ_cursor
                    + occupied_buckets[occ_cursor..].partition_point(|&c| (c as usize) < cell_end)
            };
            let lane_occ = &occupied_buckets[occ_cursor..occ_end];
            occ_cursor = occ_end;
            let (owned, rest) = cut(std::mem::take(&mut rem_received), lane_occ.len())?;
            rem_received = rest;
            lane_streams[run_idx].push(StreamLane {
                occupied_cells: lane_occ,
                received: owned,
                count: 0,
            });
        }
    }

    let reads: &[StreamRead<'_>] = &stream_reads;
    let process_lane = |field_lane: &mut FieldSlice<'_>, lane_work: &mut [StreamLane<'_>]| {
        for (s_read, s_lane) in reads.iter().zip(lane_work.iter_mut()) {
            if s_lane.occupied_cells.is_empty() {
                s_lane.count = 0;
                continue;
            }
            let mut run = Run {
                cell_base: field_lane.cell_base,
                occupied_cells: s_lane.occupied_cells,
                energy: &mut *field_lane.energy,
                moment_count,
                moments: field_lane.moments.each_mut().map(|m| &mut **m),
                received: &mut *s_lane.received,
            };
            s_lane.count = reduce_run(
                &mut run,
                s_read.offsets,
                s_read.order,
                s_read.sequence,
                s_read.packets,
                s_read.directions,
            );
        }
    };
    let mut work_tiles: Vec<(&mut FieldSlice<'_>, &mut Vec<StreamLane<'_>>)> = field_lanes
        .iter_mut()
        .zip(lane_streams.iter_mut())
        .collect();
    flife_core::pool::parallel_tasks(
        workers,
        "apply deposits",
        &mut work_tiles,
        |_, (f_lane, s_lanes)| process_lane(f_lane, s_lanes),
    )?;

    for (s_idx, (mut summary, _)) in prepared.into_iter().enumerate() {
        if active_indices.contains(&s_idx) {
            let mut applied = CompensatedSum::ZERO;
            for lane in &lane_streams {
                let s_lane = &lane[s_idx];
                for &value in s_lane.received.get(..s_lane.count).unwrap_or(&[]) {
                    applied.add(value);
                }
                summary.cells += s_lane.count;
            }
            summary.applied = applied.value();
        }
        out[s_idx] = Some(summary);
    }
    drop(lane_streams);
    drop(stream_reads);
    for stream in streams.iter_mut() {
        stream.applied = true;
    }
    Ok(())
}

/// [`apply_deposits_on`] targeting a specific [`CarrierLayout`] (`V2-15`):
/// `(0, 1, 32)` on 33-plane single-carrier fields, `(0, 1, 24)` for Carrier 0
/// or `(25, 26, 8)` for Carrier 1 on 34-plane dual-carrier fields. Leaves all
/// planes outside `carrier` untouched.
///
/// # Errors
/// As [`apply_deposits`]; [`CoreError::LayoutMismatch`] if `carrier` lies
/// outside `field`'s planes or overlaps its own energy plane;
/// [`CoreError::StateConflict`] for a worker that panicked.
pub fn apply_deposits_to_carrier_on(
    field: &mut FieldState,
    deposits: &mut Deposits,
    carrier: CarrierLayout,
    workers: usize,
) -> Result<DepositSummary, CoreError> {
    let (mut summary, buckets) = deposits.prepare_for_carrier(field, carrier, workers)?;
    let Deposits {
        directions,
        packets,
        received,
        sequence,
        identity_sequence,
        bins,
        ..
    } = deposits;
    let offsets = bins.offsets();
    let order = bins.order();
    let occupied_buckets = bins.occupied_buckets();
    let items = order.len();
    if items == 0 || occupied_buckets.is_empty() {
        received.clear();
        deposits.applied = true;
        return Ok(summary);
    }

    let values = field.as_mut_slice();
    let energy_start = (carrier.energy_plane as usize) * buckets;
    let moments_start = (carrier.first_moment_plane as usize) * buckets;
    let moment_count = carrier.moment_count as usize;
    let moments_len = moment_count * buckets;
    let (mut energy, moments): (&mut [f32], &mut [f32]) = if energy_start < moments_start {
        let (_, tail) = cut(values, energy_start)?;
        let (e_slice, after_e) = cut(tail, buckets)?;
        let gap = moments_start - (energy_start + buckets);
        let (_, m_tail) = cut(after_e, gap)?;
        let (m_slice, _) = cut(m_tail, moments_len)?;
        (e_slice, m_slice)
    } else {
        let (_, tail) = cut(values, moments_start)?;
        let (m_slice, after_m) = cut(tail, moments_len)?;
        let gap = energy_start - (moments_start + moments_len);
        let (_, e_tail) = cut(after_m, gap)?;
        let (e_slice, _) = cut(e_tail, buckets)?;
        (e_slice, m_slice)
    };

    let base_runs = workers.min(items / PACKETS_PER_RUN).max(1);
    let runs = if base_runs <= 1 {
        1
    } else {
        workers
            .saturating_mul(4)
            .min(256)
            .min(items / (PACKETS_PER_RUN / 2).max(1))
            .max(base_runs)
    };
    if received.len() >= occupied_buckets.len() {
        received.truncate(occupied_buckets.len());
    } else {
        received.resize(occupied_buckets.len(), 0.0);
    }
    let seq = (!*identity_sequence).then_some(sequence.as_slice());
    let (packets, directions) = (&**packets, &**directions);

    if runs == 1 {
        let mut run = Run {
            cell_base: 0,
            occupied_cells: occupied_buckets,
            energy,
            moment_count,
            moments: std::array::from_fn(|_| <&mut [f32]>::default()),
            received,
        };
        if moment_count > 0 {
            for (channel, plane) in moments.chunks_exact_mut(buckets.max(1)).enumerate() {
                if let Some(slot) = run.moments.get_mut(channel) {
                    *slot = plane;
                }
            }
        }
        let count = reduce_run(&mut run, offsets, order, seq, packets, directions);
        let mut applied = CompensatedSum::ZERO;
        for &value in run.received.get(..count).unwrap_or(&[]) {
            applied.add(value);
        }
        summary.cells = count;
        summary.applied = applied.value();
        deposits.applied = true;
        return Ok(summary);
    }

    let bounds: Vec<usize> = (0..=runs)
        .map(|run| {
            if run == runs {
                buckets
            } else {
                let target = items / runs * run + items % runs * run / runs;
                offsets
                    .partition_point(|&at| (at as usize) < target)
                    .min(buckets)
            }
        })
        .collect();

    let mut slots: &mut [f64] = received;
    let mut lanes = Vec::with_capacity(runs);
    let mut occ_cursor = 0_usize;
    for (run_idx, pair) in bounds.windows(2).enumerate() {
        let cell_start = pair[0];
        let cell_end = pair[1];
        let (head, tail) = cut(std::mem::take(&mut energy), cell_end - cell_start)?;
        energy = tail;
        let occ_end = if run_idx + 1 == runs {
            occupied_buckets.len()
        } else {
            occ_cursor
                + occupied_buckets[occ_cursor..].partition_point(|&c| (c as usize) < cell_end)
        };
        let lane_occupied = &occupied_buckets[occ_cursor..occ_end];
        occ_cursor = occ_end;
        let (owned, rest) = cut(std::mem::take(&mut slots), lane_occupied.len())?;
        slots = rest;
        lanes.push(Run {
            cell_base: cell_start,
            occupied_cells: lane_occupied,
            energy: head,
            moment_count,
            moments: std::array::from_fn(|_| <&mut [f32]>::default()),
            received: owned,
        });
    }
    if moment_count > 0 {
        for (channel, plane) in moments.chunks_exact_mut(buckets.max(1)).enumerate() {
            let mut plane = plane;
            for lane in &mut lanes {
                let (head, tail) = cut(std::mem::take(&mut plane), lane.energy.len())?;
                plane = tail;
                if let Some(slot) = lane.moments.get_mut(channel) {
                    *slot = head;
                }
            }
        }
    }

    let reduce = |run: &mut Run<'_>| reduce_run(run, offsets, order, seq, packets, directions);
    let mut occupied = vec![0_usize; lanes.len()];
    let mut work_tiles: Vec<(&mut Run<'_>, &mut usize)> =
        lanes.iter_mut().zip(occupied.iter_mut()).collect();
    flife_core::pool::parallel_tasks(
        workers,
        "apply deposits",
        &mut work_tiles,
        |_, (run, slot)| {
            **slot = reduce(run);
        },
    )?;

    let mut applied = CompensatedSum::ZERO;
    for (lane, &count) in lanes.iter().zip(&occupied) {
        for &value in lane.received.get(..count).unwrap_or(&[]) {
            applied.add(value);
        }
        summary.cells += count;
    }
    summary.applied = applied.value();
    deposits.applied = true;
    Ok(summary)
}

impl Deposits {
    /// [`apply_deposits_to_carrier_on`]'s checks and grouping for a reduction
    /// into `carrier` of `field`. Nothing is applied.
    fn prepare_for_carrier(
        &mut self,
        field: &FieldState,
        carrier: CarrierLayout,
        workers: usize,
    ) -> Result<(DepositSummary, usize), CoreError> {
        let conflict = |detail: String| CoreError::StateConflict {
            operation: "apply deposits",
            detail,
        };
        if self.applied {
            return Err(conflict("these deposits were already applied".into()));
        }
        if self.grid.is_some_and(|grid| grid != *field.grid()) {
            return Err(conflict(
                "these deposits were staged for another grid".into(),
            ));
        }
        // Single pass over compact `self.entries` (40 B/entry; 256 B
        // chemical directions live in `self.directions`) checks ascending
        // identity order, contiguous packet spans, and compensated paid/offered
        // totals simultaneously (7.4× less serial memory traffic, bit-identical).
        let mut strictly_ascending = true;
        let mut contiguous_spans = true;
        let mut prev_org: Option<OrganismId> = None;
        let mut cursor = 0_usize;
        let mut paid = CompensatedSum::ZERO;
        let mut offered = CompensatedSum::ZERO;
        for entry in &self.entries {
            if let Some(prev) = prev_org
                && !(prev < entry.organism)
            {
                strictly_ascending = false;
            }
            prev_org = Some(entry.organism);
            if entry.first != cursor {
                contiguous_spans = false;
            }
            cursor = cursor.saturating_add(entry.count);
            paid.add(entry.paid);
            offered.add(entry.offered);
        }
        if !strictly_ascending {
            self.identities.clear();
            self.identities.extend(
                self.entries
                    .iter()
                    .enumerate()
                    .map(|(index, entry)| (entry.organism, index)),
            );
            self.identities.sort_unstable();
            if let Some(pair) = self
                .identities
                .windows(2)
                .find(|pair| pair[0].0 == pair[1].0)
            {
                return Err(conflict(format!(
                    "{} staged two deposits in one reduction",
                    pair[0].0
                )));
            }
        }
        let total_planes = field.planes();
        let moment_end = carrier
            .first_moment_plane
            .checked_add(carrier.moment_count)
            .ok_or(CoreError::Overflow {
                quantity: "carrier moment planes",
            })?;
        let moment_count = carrier.moment_count as usize;
        if carrier.energy_plane >= total_planes
            || moment_end > total_planes
            || moment_count > CHANNELS
            || (carrier.energy_plane >= carrier.first_moment_plane
                && carrier.energy_plane < moment_end)
        {
            return Err(CoreError::LayoutMismatch {
                buffer: crate::layout::BUFFER,
                detail: format!(
                    "carrier layout {carrier:?} is invalid for a {total_planes}-plane field"
                ),
            });
        }
        if field.plane(carrier.energy_plane).is_none()
            || (carrier.first_moment_plane..moment_end).any(|plane| field.plane(plane).is_none())
        {
            return Err(conflict("a moment plane is missing".into()));
        }

        let mut summary = DepositSummary {
            organisms: self.entries.len(),
            ..DepositSummary::default()
        };
        summary.paid = paid.value();
        summary.offered = offered.value();
        if !summary.paid.is_finite() || !summary.offered.is_finite() {
            return Err(CoreError::NumericalInvalid {
                quantity: "deposit total",
                detail: format!(
                    "staged deposits overflow F64 (paid={}, offered={})",
                    summary.paid, summary.offered
                ),
            });
        }

        let Self {
            entries,
            packets,
            identities,
            sequence,
            identity_sequence,
            bins,
            ..
        } = self;
        if u32::try_from(packets.len()).is_err() {
            return Err(CoreError::Overflow {
                quantity: DEPOSIT_PACKETS,
            });
        }
        let buckets =
            usize::try_from(field.grid().cell_count()).map_err(|_| CoreError::Overflow {
                quantity: DEPOSIT_PACKETS,
            })?;
        let contiguous = strictly_ascending && contiguous_spans && cursor == packets.len();
        if contiguous {
            *identity_sequence = true;
            if !group_identity_packets_parallel(bins, sequence, packets, buckets, workers)? {
                sequence.clear();
                bins.group_on(buckets, packets.len(), workers, |at| {
                    packets[at].cell as usize
                })?;
            }
        } else {
            sequence.clear();
            *identity_sequence = false;
            if strictly_ascending {
                for entry in entries.iter() {
                    sequence.extend((entry.first..entry.first + entry.count).map(|at| at as u32));
                }
            } else {
                for &(_, index) in identities.iter() {
                    if let Some(entry) = entries.get(index) {
                        sequence
                            .extend((entry.first..entry.first + entry.count).map(|at| at as u32));
                    }
                }
            }
            let seq_slice = sequence.as_slice();
            let pkt_slice = packets.as_slice();
            bins.group_on(buckets, seq_slice.len(), workers, |at| {
                seq_slice
                    .get(at)
                    .and_then(|&packet| pkt_slice.get(packet as usize))
                    .map_or(usize::MAX, |packet| packet.cell as usize)
            })?;
        }

        let values = field.as_slice().len();
        let planes_usize = usize::try_from(total_planes).map_err(|_| CoreError::Overflow {
            quantity: DEPOSIT_PACKETS,
        })?;
        if buckets.checked_mul(planes_usize) != Some(values) {
            return Err(CoreError::LayoutMismatch {
                buffer: crate::layout::BUFFER,
                detail: format!(
                    "the field holds {values} values, not {buckets} cells in {planes_usize} planes"
                ),
            });
        }
        Ok((summary, buckets))
    }

    /// These deposits checked and grouped for a reduction into `field`'s
    /// Carrier 0 on another device (FL-032).
    ///
    /// # Errors
    /// As [`apply_deposits_on`]. Nothing is applied either way until
    /// [`DepositReduction::finish`].
    pub fn reduction(&mut self, field: &FieldState) -> Result<DepositReduction<'_>, CoreError> {
        self.reduction_for_carrier(field, field.carrier0())
    }

    /// These deposits checked and grouped for a reduction into `carrier` of
    /// `field` on another device (`V2-15`).
    ///
    /// # Errors
    /// As [`apply_deposits_to_carrier_on`]. Nothing is applied either way until
    /// [`DepositReduction::finish`].
    pub fn reduction_for_carrier(
        &mut self,
        field: &FieldState,
        carrier: CarrierLayout,
    ) -> Result<DepositReduction<'_>, CoreError> {
        let (summary, cells) = self.prepare_for_carrier(field, carrier, 1)?;
        Ok(DepositReduction {
            deposits: self,
            summary,
            cells,
        })
    }
}

/// Deposits checked and grouped by cell for a reduction on another device
/// (FL-032); see [`Deposits::reduction`].
#[derive(Debug)]
pub struct DepositReduction<'a> {
    deposits: &'a mut Deposits,
    summary: DepositSummary,
    cells: usize,
}

impl DepositReduction<'_> {
    /// One offset per cell and one more: cell `c`'s packets are
    /// `offsets()[c]..offsets()[c + 1]` in [`DepositReduction::packet`]'s
    /// numbering, in identity order.
    #[must_use]
    pub fn offsets(&self) -> &[u32] {
        self.deposits.bins.offsets()
    }

    /// Grouped packet `at`: its amount and its deposit's index.
    #[must_use]
    pub fn packet(&self, at: usize) -> Option<(f64, usize)> {
        let deposits = &*self.deposits;
        let &index = deposits.bins.order().get(at)?;
        let packet_idx = if deposits.identity_sequence {
            index as usize
        } else {
            *deposits.sequence.get(index as usize)? as usize
        };
        let packet = deposits.packets.get(packet_idx)?;
        Some((packet.amount, packet.entry as usize))
    }

    /// How many deposits there are: their indices are below it.
    #[must_use]
    pub fn deposits(&self) -> usize {
        self.deposits.entries.len()
    }

    /// Deposit `index`'s chemical direction.
    #[must_use]
    pub fn direction(&self, index: usize) -> Option<&[f64; CHANNELS]> {
        self.deposits.directions.get(index)
    }

    /// The reduction's summary, given `received[c]` for every cell `c`, of
    /// which only the cells with packets are read: the summary's cells and
    /// its applied energy, summed in cell order as [`apply_deposits_on`]
    /// sums them. Nothing is applied.
    ///
    /// # Errors
    /// [`CoreError::LayoutMismatch`] for fewer values than cells.
    pub fn summarize(&self, received: &[f64]) -> Result<DepositSummary, CoreError> {
        if received.len() < self.cells {
            return Err(CoreError::LayoutMismatch {
                buffer: DEPOSIT_PACKETS,
                detail: format!(
                    "{} received values for {} cells",
                    received.len(),
                    self.cells
                ),
            });
        }
        let mut summary = self.summary;
        let mut applied = CompensatedSum::ZERO;
        for &cell_u32 in self.deposits.bins.occupied_buckets() {
            let cell = cell_u32 as usize;
            if let Some(&value) = received.get(cell) {
                applied.add(value);
                summary.cells += 1;
            }
        }
        summary.applied = applied.value();
        Ok(summary)
    }

    /// Mark the deposits applied, once the other device has written the
    /// reduction into the field.
    pub fn finish(self) {
        self.deposits.applied = true;
    }
}

/// One thread's share of a reduction: a contiguous range of cells starting at
/// `cell_base`, the compact ascending list of occupied cells in that range,
/// their energy and their values in every moment plane, and a slot for what
/// each of its occupied cells received.
struct Run<'a> {
    cell_base: usize,
    occupied_cells: &'a [u32],
    energy: &'a mut [f32],
    moment_count: usize,
    moments: [&'a mut [f32]; CHANNELS],
    received: &'a mut [f64],
}

/// Occupied cells accumulated before flushing moment writes in
/// [`reduce_run`]. Stored in cell-major layout `[[f64; M]; REDUCE_BATCH]`
/// (`32 KiB` for 32 channels, fitting in L1D) so [`reduce_run_const_inner`]
/// scales directly into `accum[batch_len]` with contiguous 2-wide NEON
/// `fmul.2d` + `stp q, q` (zero `quad_buf` / transpose overhead), while
/// [`flush_moment_batch_const`] sweeps two adjacent planes per pass using
/// channel-pair loads, keeping only 2 of 8 L1D ways active on power-of-two
/// `4 MiB`-strided grids.
const REDUCE_BATCH: usize = 128;
const REDUCE_QUADS: usize = REDUCE_BATCH / 4;
const _: () = assert!(
    REDUCE_BATCH.is_multiple_of(4) && REDUCE_QUADS.is_power_of_two() && REDUCE_QUADS <= 256,
    "REDUCE_QUADS must be a power of two <= 256 for u8 quad indices and mask indexing"
);

/// Cold scalar quad fallback for [`flush_moment_batch_const`] when a quad has
/// a zero/subnormal-underflow channel delta, out-of-range cell, or
/// non-ascending batch order, preserving exact `-0.0` semantics
/// (`delta != 0.0`). Takes scalar registers directly so callers never spill
/// `[usize; 4]` or `[f64; 4]` to stack in the hot path.
#[cold]
#[inline(never)]
#[expect(
    clippy::too_many_arguments,
    reason = "register-passed cold fallback avoiding 64-byte stack spills in hot flush loop"
)]
fn flush_quad_scalar(
    plane: &mut [f32],
    i0: usize,
    i1: usize,
    i2: usize,
    i3: usize,
    a0: f64,
    a1: f64,
    a2: f64,
    a3: f64,
) {
    for (cell, delta) in [(i0, a0), (i1, a1), (i2, a2), (i3, a3)] {
        if delta != 0.0
            && let Some(slot) = plane.get_mut(cell)
        {
            *slot = (f64::from(*slot) + delta) as f32;
        }
    }
}

/// Update four contiguous cells `plane[i0..i0 + 4]` with 4-wide NEON
/// widening/addition/narrowing when every delta is nonzero, falling back to
/// [`flush_quad_scalar`] for zero/extreme deltas (preserving `-0.0`) or bounds
/// misses.
#[inline(always)]
fn flush_quad_contig(plane: &mut [f32], i0: usize, added: [f64; 4]) {
    let [a0, a1, a2, a3] = added;
    // `((a0 * a1) * (a2 * a3)).abs() > 0.0` is true only when all four deltas
    // are nonzero (zero, NaN, and extreme subnormal underflow all route cleanly
    // to the exact `flush_quad_scalar` path).
    if ((a0 * a1) * (a2 * a3)).abs() > 0.0
        && let Some(end) = i0.checked_add(4)
        && let Some(chunk) = plane.get_mut(i0..end)
    {
        let s0 = [f64::from(chunk[0]) + a0, f64::from(chunk[1]) + a1];
        let s1 = [f64::from(chunk[2]) + a2, f64::from(chunk[3]) + a3];
        chunk[0] = s0[0] as f32;
        chunk[1] = s0[1] as f32;
        chunk[2] = s1[0] as f32;
        chunk[3] = s1[1] as f32;
    } else {
        flush_quad_scalar(
            plane,
            i0,
            i0.saturating_add(1),
            i0.saturating_add(2),
            i0.saturating_add(3),
            a0,
            a1,
            a2,
            a3,
        );
    }
}

/// Update four strictly ascending cells `plane[i0..i3]` when every delta is
/// nonzero and `i3 < plane.len()`, falling back to [`flush_quad_scalar`]
/// otherwise (preserving exact `-0.0` semantics).
#[inline(always)]
fn flush_quad_scatter(plane: &mut [f32], cells: [usize; 4], added: [f64; 4]) {
    let [i0, i1, i2, i3] = cells;
    let [a0, a1, a2, a3] = added;
    if ((a0 * a1) * (a2 * a3)).abs() > 0.0 && (i0 < i1) & (i1 < i2) & (i2 < i3) & (i3 < plane.len())
    {
        let v01 = [f64::from(plane[i0]) + a0, f64::from(plane[i1]) + a1];
        let v23 = [f64::from(plane[i2]) + a2, f64::from(plane[i3]) + a3];
        plane[i0] = v01[0] as f32;
        plane[i1] = v01[1] as f32;
        plane[i2] = v23[0] as f32;
        plane[i3] = v23[1] as f32;
    } else {
        flush_quad_scalar(plane, i0, i1, i2, i3, a0, a1, a2, a3);
    }
}

/// Flush `count` pre-scaled cell updates from cell-major `accum` into
/// `moments`, sweeping four adjacent planes per pass (`32 B` contiguous loads
/// per `accum` row, 4 of 8/12 L1D ways on power-of-two grids, halving passes
/// over `cell_at` and quad index lists vs 2-plane sweeps) with 2-plane and
/// 1-plane remainder tails.
#[inline(never)]
#[expect(
    clippy::too_many_lines,
    reason = "4-plane lockstep deposit batch flusher with contiguous/scattered quad partitioning and remainder tails"
)]
fn flush_moment_batch_const<const M: usize>(
    moments: &mut [&mut [f32]],
    count: usize,
    cell_at: &[usize; REDUCE_BATCH],
    accum: &[[f64; M]; REDUCE_BATCH],
) {
    let quads = count / 4;
    let tail_start = quads * 4;
    let active_moments = moments.len().min(M);
    // Partition quads once across all active planes when all `4 * quads` cell
    // indices are strictly ascending (hence pairwise disjoint, so updating
    // contiguous quads before scattered quads writes strictly disjoint cells).
    let mut contig_quads = [0_u8; REDUCE_QUADS];
    let mut contig_len = 0_usize;
    let mut scatter_quads = [0_u8; REDUCE_QUADS];
    let mut scatter_len = 0_usize;
    let mut strictly_ascending = true;
    let mut prev_max: Option<usize> = None;
    for q in 0..quads {
        let b = q * 4;
        let i0 = cell_at[b];
        let i1 = cell_at[b + 1];
        let i2 = cell_at[b + 2];
        let i3 = cell_at[b + 3];
        if prev_max.is_some_and(|prev| i0 <= prev) || !(i0 < i1 && i1 < i2 && i2 < i3) {
            strictly_ascending = false;
            break;
        }
        prev_max = Some(i3);
        #[expect(
            clippy::cast_possible_truncation,
            reason = "q < REDUCE_QUADS (32) <= u8::MAX"
        )]
        let q_u8 = q as u8;
        if i0.checked_add(3) == Some(i3) {
            contig_quads[contig_len] = q_u8;
            contig_len += 1;
        } else {
            scatter_quads[scatter_len] = q_u8;
            scatter_len += 1;
        }
    }

    let accum_quads = accum.as_chunks::<4>().0;
    let (plane_quads, plane_rem4) = moments[..active_moments].as_chunks_mut::<4>();
    for (q_plane, [p0_slot, p1_slot, p2_slot, p3_slot]) in plane_quads.iter_mut().enumerate() {
        let plane0: &mut [f32] = p0_slot;
        let plane1: &mut [f32] = p1_slot;
        let plane2: &mut [f32] = p2_slot;
        let plane3: &mut [f32] = p3_slot;
        if strictly_ascending {
            for &q_u8 in &contig_quads[..contig_len] {
                let q = usize::from(q_u8) & (REDUCE_QUADS - 1);
                let i0 = cell_at[q * 4];
                let [r0, r1, r2, r3] = &accum_quads[q];
                let [a0, b0, c0, d0] = r0.as_chunks::<4>().0[q_plane];
                let [a1, b1, c1, d1] = r1.as_chunks::<4>().0[q_plane];
                let [a2, b2, c2, d2] = r2.as_chunks::<4>().0[q_plane];
                let [a3, b3, c3, d3] = r3.as_chunks::<4>().0[q_plane];
                flush_quad_contig(plane0, i0, [a0, a1, a2, a3]);
                flush_quad_contig(plane1, i0, [b0, b1, b2, b3]);
                flush_quad_contig(plane2, i0, [c0, c1, c2, c3]);
                flush_quad_contig(plane3, i0, [d0, d1, d2, d3]);
            }
            for &q_u8 in &scatter_quads[..scatter_len] {
                let q = usize::from(q_u8) & (REDUCE_QUADS - 1);
                let b = q * 4;
                let cells = [cell_at[b], cell_at[b + 1], cell_at[b + 2], cell_at[b + 3]];
                let [r0, r1, r2, r3] = &accum_quads[q];
                let [a0, b0, c0, d0] = r0.as_chunks::<4>().0[q_plane];
                let [a1, b1, c1, d1] = r1.as_chunks::<4>().0[q_plane];
                let [a2, b2, c2, d2] = r2.as_chunks::<4>().0[q_plane];
                let [a3, b3, c3, d3] = r3.as_chunks::<4>().0[q_plane];
                flush_quad_scatter(plane0, cells, [a0, a1, a2, a3]);
                flush_quad_scatter(plane1, cells, [b0, b1, b2, b3]);
                flush_quad_scatter(plane2, cells, [c0, c1, c2, c3]);
                flush_quad_scatter(plane3, cells, [d0, d1, d2, d3]);
            }
        } else {
            for (q, [r0, r1, r2, r3]) in accum_quads.iter().enumerate().take(quads) {
                let b = q * 4;
                let (i0, i1, i2, i3) = (cell_at[b], cell_at[b + 1], cell_at[b + 2], cell_at[b + 3]);
                let [a0, b0, c0, d0] = r0.as_chunks::<4>().0[q_plane];
                let [a1, b1, c1, d1] = r1.as_chunks::<4>().0[q_plane];
                let [a2, b2, c2, d2] = r2.as_chunks::<4>().0[q_plane];
                let [a3, b3, c3, d3] = r3.as_chunks::<4>().0[q_plane];
                flush_quad_scalar(plane0, i0, i1, i2, i3, a0, a1, a2, a3);
                flush_quad_scalar(plane1, i0, i1, i2, i3, b0, b1, b2, b3);
                flush_quad_scalar(plane2, i0, i1, i2, i3, c0, c1, c2, c3);
                flush_quad_scalar(plane3, i0, i1, i2, i3, d0, d1, d2, d3);
            }
        }
        if tail_start < count {
            for (row, &cell) in accum[tail_start..count]
                .iter()
                .zip(&cell_at[tail_start..count])
            {
                let [d0, d1, d2, d3] = row.as_chunks::<4>().0[q_plane];
                if d0 != 0.0
                    && let Some(slot) = plane0.get_mut(cell)
                {
                    *slot = (f64::from(*slot) + d0) as f32;
                }
                if d1 != 0.0
                    && let Some(slot) = plane1.get_mut(cell)
                {
                    *slot = (f64::from(*slot) + d1) as f32;
                }
                if d2 != 0.0
                    && let Some(slot) = plane2.get_mut(cell)
                {
                    *slot = (f64::from(*slot) + d2) as f32;
                }
                if d3 != 0.0
                    && let Some(slot) = plane3.get_mut(cell)
                {
                    *slot = (f64::from(*slot) + d3) as f32;
                }
            }
        }
    }

    let rem_base = plane_quads.len() * 4;
    for (offset, plane_slot) in plane_rem4.iter_mut().enumerate() {
        let ch = rem_base + offset;
        let plane: &mut [f32] = plane_slot;
        if strictly_ascending {
            for &q_u8 in &contig_quads[..contig_len] {
                let q = usize::from(q_u8) & (REDUCE_QUADS - 1);
                let [r0, r1, r2, r3] = &accum_quads[q];
                flush_quad_contig(plane, cell_at[q * 4], [r0[ch], r1[ch], r2[ch], r3[ch]]);
            }
            for &q_u8 in &scatter_quads[..scatter_len] {
                let q = usize::from(q_u8) & (REDUCE_QUADS - 1);
                let b = q * 4;
                let cells = [cell_at[b], cell_at[b + 1], cell_at[b + 2], cell_at[b + 3]];
                let [r0, r1, r2, r3] = &accum_quads[q];
                flush_quad_scatter(plane, cells, [r0[ch], r1[ch], r2[ch], r3[ch]]);
            }
        } else {
            for (q, [r0, r1, r2, r3]) in accum_quads.iter().enumerate().take(quads) {
                let b = q * 4;
                flush_quad_scalar(
                    plane,
                    cell_at[b],
                    cell_at[b + 1],
                    cell_at[b + 2],
                    cell_at[b + 3],
                    r0[ch],
                    r1[ch],
                    r2[ch],
                    r3[ch],
                );
            }
        }
        if tail_start < count {
            for (row, &cell) in accum[tail_start..count]
                .iter()
                .zip(&cell_at[tail_start..count])
            {
                let added = row[ch];
                if added != 0.0
                    && let Some(slot) = plane.get_mut(cell)
                {
                    *slot = (f64::from(*slot) + added) as f32;
                }
            }
        }
    }
}

/// Scale 4 single-packet deposit directions into their respective L1D-resident
/// `accum` rows in interleaved 8-element strips so out-of-order hardware
/// overlaps all 4 random `directions[entry]` DRAM misses concurrently while
/// preserving exact IEEE-754 order (`(total * component) * factor`).
#[inline(always)]
fn scale_pending_4<const M: usize>(
    accum: &mut [[f64; M]; REDUCE_BATCH],
    directions: &[[f64; CHANNELS]],
    pending: [(usize, usize, f64, f64); 4],
) {
    let [(b0, e0, t0, f0), (b1, e1, t1, f1), (b2, e2, t2, f2), (b3, e3, t3, f3)] = pending;
    let d0 = &directions[e0][..M];
    let d1 = &directions[e1][..M];
    let d2 = &directions[e2][..M];
    let d3 = &directions[e3][..M];
    let mut c = 0_usize;
    while c + 8 <= M {
        for (dst, &comp) in accum[b0][c..c + 8].iter_mut().zip(&d0[c..c + 8]) {
            *dst = (t0 * comp) * f0;
        }
        for (dst, &comp) in accum[b1][c..c + 8].iter_mut().zip(&d1[c..c + 8]) {
            *dst = (t1 * comp) * f1;
        }
        for (dst, &comp) in accum[b2][c..c + 8].iter_mut().zip(&d2[c..c + 8]) {
            *dst = (t2 * comp) * f2;
        }
        for (dst, &comp) in accum[b3][c..c + 8].iter_mut().zip(&d3[c..c + 8]) {
            *dst = (t3 * comp) * f3;
        }
        c += 8;
    }
    if c < M {
        for (dst, &comp) in accum[b0][c..M].iter_mut().zip(&d0[c..M]) {
            *dst = (t0 * comp) * f0;
        }
        for (dst, &comp) in accum[b1][c..M].iter_mut().zip(&d1[c..M]) {
            *dst = (t1 * comp) * f1;
        }
        for (dst, &comp) in accum[b2][c..M].iter_mut().zip(&d2[c..M]) {
            *dst = (t2 * comp) * f2;
        }
        for (dst, &comp) in accum[b3][c..M].iter_mut().zip(&d3[c..M]) {
            *dst = (t3 * comp) * f3;
        }
    }
}

/// Remainder flush for 1..=3 pending single-packet deposit direction scales.
#[inline(always)]
fn scale_pending_rem<const M: usize>(
    accum: &mut [[f64; M]; REDUCE_BATCH],
    directions: &[[f64; CHANNELS]],
    pending: &[(usize, usize, f64, f64)],
) {
    for &(b, e, total, factor) in pending {
        let dir = &directions[e][..M];
        for (dst, &comp) in accum[b].iter_mut().zip(dir) {
            *dst = (total * comp) * factor;
        }
    }
}

/// Combine 2 two-packet deposit cells (4 random `directions` entries total)
/// into their respective L1D-resident `accum` rows in interleaved 8-element
/// strips so hardware overlaps all 4 random 256 B DRAM misses concurrently
/// while preserving exact IEEE-754 order (`((0.0 + a0 * c0) + a1 * c1) * factor`).
#[inline(always)]
fn scale_pending2_2<const M: usize>(
    accum: &mut [[f64; M]; REDUCE_BATCH],
    directions: &[[f64; CHANNELS]],
    pending: [(usize, usize, f64, usize, f64, f64); 2],
) {
    let [(b0, e0a, a0a, e0b, a0b, f0), (b1, e1a, a1a, e1b, a1b, f1)] = pending;
    let d0a = &directions[e0a][..M];
    let d0b = &directions[e0b][..M];
    let d1a = &directions[e1a][..M];
    let d1b = &directions[e1b][..M];
    let mut c = 0_usize;
    while c + 8 <= M {
        for ((dst, &c0), &c1) in accum[b0][c..c + 8]
            .iter_mut()
            .zip(&d0a[c..c + 8])
            .zip(&d0b[c..c + 8])
        {
            *dst = ((0.0 + a0a * c0) + a0b * c1) * f0;
        }
        for ((dst, &c0), &c1) in accum[b1][c..c + 8]
            .iter_mut()
            .zip(&d1a[c..c + 8])
            .zip(&d1b[c..c + 8])
        {
            *dst = ((0.0 + a1a * c0) + a1b * c1) * f1;
        }
        c += 8;
    }
    if c < M {
        for ((dst, &c0), &c1) in accum[b0][c..M]
            .iter_mut()
            .zip(&d0a[c..M])
            .zip(&d0b[c..M])
        {
            *dst = ((0.0 + a0a * c0) + a0b * c1) * f0;
        }
        for ((dst, &c0), &c1) in accum[b1][c..M]
            .iter_mut()
            .zip(&d1a[c..M])
            .zip(&d1b[c..M])
        {
            *dst = ((0.0 + a1a * c0) + a1b * c1) * f1;
        }
    }
}

/// Remainder flush for 1 pending two-packet deposit cell.
#[inline(always)]
fn scale_pending2_rem<const M: usize>(
    accum: &mut [[f64; M]; REDUCE_BATCH],
    directions: &[[f64; CHANNELS]],
    pending: &[(usize, usize, f64, usize, f64, f64)],
) {
    for &(b, e0, a0, e1, a1, factor) in pending {
        let d0 = &directions[e0][..M];
        let d1 = &directions[e1][..M];
        for ((dst, &c0), &c1) in accum[b].iter_mut().zip(d0).zip(d1) {
            *dst = ((0.0 + a0 * c0) + a1 * c1) * factor;
        }
    }
}

/// Fixed-channel specialization of [`reduce_run`] iterating only occupied cells
/// with compile-time channel count `M` (`32` single-carrier, `24` Carrier 0,
/// `8` Carrier 1) and compile-time `HAS_SEQ` specialization (hoisting the
/// identity-sequence branch out of the per-cell loop) so LLVM auto-vectorizes
/// the inner moment accumulation loop cleanly while preserving exact IEEE-754
/// order (`(amount * component) * factor`).
#[inline(never)]
#[expect(
    clippy::too_many_lines,
    reason = "const-specialized occupied-cell deposit reducer with 4-way single-packet MLP batching and 2-packet direct-to-accum fast path"
)]
fn reduce_run_const_inner<const M: usize, const HAS_SEQ: bool>(
    run: &mut Run<'_>,
    offsets: &[u32],
    order: &[u32],
    sequence: &[u32],
    packets: &[Packet],
    directions: &[[f64; CHANNELS]],
) -> usize {
    debug_assert!(M <= CHANNELS);
    let mut occupied = 0_usize;
    let mut batch_len = 0_usize;
    let mut cell_at = [0_usize; REDUCE_BATCH];
    let mut accum = [[0.0_f64; M]; REDUCE_BATCH];
    let mut moment = [0.0_f64; M];
    let mut pending = [(0_usize, 0_usize, 0.0_f64, 0.0_f64); 4];
    let mut pending_len = 0_usize;
    let mut pending2 = [(0_usize, 0_usize, 0.0_f64, 0_usize, 0.0_f64, 0.0_f64); 2];
    let mut pending2_len = 0_usize;
    let cell_base = run.cell_base;
    let energy_len = run.energy.len();
    let mut received_iter = run.received.iter_mut();

    for &cell_u32 in run.occupied_cells {
        let cell = cell_u32 as usize;
        let at = cell.wrapping_sub(cell_base);
        if at >= energy_len {
            continue;
        }
        let Some(&[first_u, end_u]) = offsets
            .get(cell..cell + 2)
            .and_then(|pair| pair.first_chunk::<2>())
        else {
            continue;
        };
        let first = first_u as usize;
        let end = end_u as usize;
        if first >= end {
            continue;
        }
        let slice = &order[first..end];
        let before = run.energy[at];

        if slice.len() == 1 {
            // Fast path for single-packet cells: compute `after`, `received`,
            // and `factor` before touching `directions`, then stage up to 4
            // pending scales so 4 random 256 B `directions` gathers overlap.
            let ord = slice[0] as usize;
            let pkt_idx = if HAS_SEQ { sequence[ord] as usize } else { ord };
            let packet = &packets[pkt_idx];
            let total = packet.amount;
            let after = round_down_f32(add_down(f64::from(before), total));
            let received = f64::from(after) - f64::from(before);
            let factor = if flife_core::numerics::is_finite_positive(total) {
                received / total
            } else {
                0.0
            };
            run.energy[at] = after;
            if let Some(rec_slot) = received_iter.next() {
                *rec_slot = received;
            }
            occupied += 1;

            if factor != 0.0 {
                pending[pending_len] = (batch_len, packet.entry as usize, total, factor);
                pending_len += 1;
                cell_at[batch_len] = at;
                batch_len += 1;
                if pending_len == 4 {
                    scale_pending_4::<M>(&mut accum, directions, pending);
                    pending_len = 0;
                }
                if batch_len == REDUCE_BATCH {
                    if pending_len > 0 {
                        scale_pending_rem::<M>(&mut accum, directions, &pending[..pending_len]);
                        pending_len = 0;
                    }
                    if pending2_len > 0 {
                        scale_pending2_rem::<M>(&mut accum, directions, &pending2[..pending2_len]);
                        pending2_len = 0;
                    }
                    flush_moment_batch_const::<M>(
                        &mut run.moments[..M],
                        batch_len,
                        &cell_at,
                        &accum,
                    );
                    batch_len = 0;
                }
            }
            continue;
        }

        if slice.len() == 2 {
            // Fast path for two-packet cells: batch pairs of 2-packet cells
            // (4 random 256 B `directions` gathers overlapping concurrently)
            // straight into `accum` in exact `((0.0 + a0 * c0) + a1 * c1) * factor`
            // order, skipping `directions` entirely when `factor == 0.0`.
            let ord0 = slice[0] as usize;
            let ord1 = slice[1] as usize;
            let idx0 = if HAS_SEQ {
                sequence[ord0] as usize
            } else {
                ord0
            };
            let idx1 = if HAS_SEQ {
                sequence[ord1] as usize
            } else {
                ord1
            };
            let p0 = &packets[idx0];
            let p1 = &packets[idx1];
            let a0 = p0.amount;
            let a1 = p1.amount;
            let total = add_down(add_down(0.0, a0), a1);
            let after = round_down_f32(add_down(f64::from(before), total));
            let received = f64::from(after) - f64::from(before);
            let factor = if flife_core::numerics::is_finite_positive(total) {
                received / total
            } else {
                0.0
            };
            run.energy[at] = after;
            if let Some(rec_slot) = received_iter.next() {
                *rec_slot = received;
            }
            occupied += 1;

            if factor != 0.0 {
                pending2[pending2_len] = (
                    batch_len,
                    p0.entry as usize,
                    a0,
                    p1.entry as usize,
                    a1,
                    factor,
                );
                pending2_len += 1;
                cell_at[batch_len] = at;
                batch_len += 1;
                if pending2_len == 2 {
                    scale_pending2_2::<M>(&mut accum, directions, pending2);
                    pending2_len = 0;
                }
                if batch_len == REDUCE_BATCH {
                    if pending_len > 0 {
                        scale_pending_rem::<M>(&mut accum, directions, &pending[..pending_len]);
                        pending_len = 0;
                    }
                    if pending2_len > 0 {
                        scale_pending2_rem::<M>(&mut accum, directions, &pending2[..pending2_len]);
                        pending2_len = 0;
                    }
                    flush_moment_batch_const::<M>(
                        &mut run.moments[..M],
                        batch_len,
                        &cell_at,
                        &accum,
                    );
                    batch_len = 0;
                }
            }
            continue;
        }

        if slice.len() == 3 {
            // Fast path for three-packet cells: overlap all 3 random 256 B
            // `directions` gathers straight into `accum[batch_len]` in exact
            // `(((0.0 + a0 * c0) + a1 * c1) + a2 * c2) * factor` order,
            // skipping `moment` fill/reload and skipping `directions` when
            // `factor == 0.0`.
            let ord0 = slice[0] as usize;
            let ord1 = slice[1] as usize;
            let ord2 = slice[2] as usize;
            let idx0 = if HAS_SEQ {
                sequence[ord0] as usize
            } else {
                ord0
            };
            let idx1 = if HAS_SEQ {
                sequence[ord1] as usize
            } else {
                ord1
            };
            let idx2 = if HAS_SEQ {
                sequence[ord2] as usize
            } else {
                ord2
            };
            let p0 = &packets[idx0];
            let p1 = &packets[idx1];
            let p2 = &packets[idx2];
            let a0 = p0.amount;
            let a1 = p1.amount;
            let a2 = p2.amount;
            let total = add_down(add_down(add_down(0.0, a0), a1), a2);
            let after = round_down_f32(add_down(f64::from(before), total));
            let received = f64::from(after) - f64::from(before);
            let factor = if flife_core::numerics::is_finite_positive(total) {
                received / total
            } else {
                0.0
            };
            run.energy[at] = after;
            if let Some(rec_slot) = received_iter.next() {
                *rec_slot = received;
            }
            occupied += 1;

            if factor != 0.0 {
                let d0 = &directions[p0.entry as usize][..M];
                let d1 = &directions[p1.entry as usize][..M];
                let d2 = &directions[p2.entry as usize][..M];
                let dst_row = &mut accum[batch_len];
                let mut c = 0_usize;
                while c + 8 <= M {
                    for (((dst, &c0), &c1), &c2) in dst_row[c..c + 8]
                        .iter_mut()
                        .zip(&d0[c..c + 8])
                        .zip(&d1[c..c + 8])
                        .zip(&d2[c..c + 8])
                    {
                        *dst = (((0.0 + a0 * c0) + a1 * c1) + a2 * c2) * factor;
                    }
                    c += 8;
                }
                if c < M {
                    for (((dst, &c0), &c1), &c2) in dst_row[c..M]
                        .iter_mut()
                        .zip(&d0[c..M])
                        .zip(&d1[c..M])
                        .zip(&d2[c..M])
                    {
                        *dst = (((0.0 + a0 * c0) + a1 * c1) + a2 * c2) * factor;
                    }
                }
                cell_at[batch_len] = at;
                batch_len += 1;
                if batch_len == REDUCE_BATCH {
                    if pending_len > 0 {
                        scale_pending_rem::<M>(&mut accum, directions, &pending[..pending_len]);
                        pending_len = 0;
                    }
                    if pending2_len > 0 {
                        scale_pending2_rem::<M>(&mut accum, directions, &pending2[..pending2_len]);
                        pending2_len = 0;
                    }
                    flush_moment_batch_const::<M>(
                        &mut run.moments[..M],
                        batch_len,
                        &cell_at,
                        &accum,
                    );
                    batch_len = 0;
                }
            }
            continue;
        }

        // General >= 4 packets path: compute `total`/`factor` first so
        // `factor == 0.0` skips all `directions` reads; otherwise process 4
        // packets at a time in 8-element strips so 4 random `directions` DRAM
        // misses overlap concurrently while preserving exact per-channel
        // sequential IEEE-754 addition order.
        let mut total = 0.0_f64;
        for &ord_u in slice {
            let ord = ord_u as usize;
            let pkt_idx = if HAS_SEQ { sequence[ord] as usize } else { ord };
            total = add_down(total, packets[pkt_idx].amount);
        }
        let after = round_down_f32(add_down(f64::from(before), total));
        let received = f64::from(after) - f64::from(before);
        let factor = if flife_core::numerics::is_finite_positive(total) {
            received / total
        } else {
            0.0
        };
        run.energy[at] = after;
        if let Some(rec_slot) = received_iter.next() {
            *rec_slot = received;
        }
        occupied += 1;

        if factor != 0.0 {
            moment.fill(0.0);
            let (chunks, rem) = slice.as_chunks::<4>();
            for &[u0, u1, u2, u3] in chunks {
                let i0 = if HAS_SEQ {
                    sequence[u0 as usize] as usize
                } else {
                    u0 as usize
                };
                let i1 = if HAS_SEQ {
                    sequence[u1 as usize] as usize
                } else {
                    u1 as usize
                };
                let i2 = if HAS_SEQ {
                    sequence[u2 as usize] as usize
                } else {
                    u2 as usize
                };
                let i3 = if HAS_SEQ {
                    sequence[u3 as usize] as usize
                } else {
                    u3 as usize
                };
                let p0 = &packets[i0];
                let p1 = &packets[i1];
                let p2 = &packets[i2];
                let p3 = &packets[i3];
                let (a0, a1, a2, a3) = (p0.amount, p1.amount, p2.amount, p3.amount);
                let d0 = &directions[p0.entry as usize][..M];
                let d1 = &directions[p1.entry as usize][..M];
                let d2 = &directions[p2.entry as usize][..M];
                let d3 = &directions[p3.entry as usize][..M];
                let mut c = 0_usize;
                while c + 8 <= M {
                    for ((((slot, &c0), &c1), &c2), &c3) in moment[c..c + 8]
                        .iter_mut()
                        .zip(&d0[c..c + 8])
                        .zip(&d1[c..c + 8])
                        .zip(&d2[c..c + 8])
                        .zip(&d3[c..c + 8])
                    {
                        let mut m = *slot;
                        m += a0 * c0;
                        m += a1 * c1;
                        m += a2 * c2;
                        m += a3 * c3;
                        *slot = m;
                    }
                    c += 8;
                }
                if c < M {
                    for ((((slot, &c0), &c1), &c2), &c3) in moment[c..M]
                        .iter_mut()
                        .zip(&d0[c..M])
                        .zip(&d1[c..M])
                        .zip(&d2[c..M])
                        .zip(&d3[c..M])
                    {
                        let mut m = *slot;
                        m += a0 * c0;
                        m += a1 * c1;
                        m += a2 * c2;
                        m += a3 * c3;
                        *slot = m;
                    }
                }
            }
            for &ord_u in rem {
                let ord = ord_u as usize;
                let pkt_idx = if HAS_SEQ { sequence[ord] as usize } else { ord };
                let packet = &packets[pkt_idx];
                let amount = packet.amount;
                let dir = &directions[packet.entry as usize][..M];
                for (slot, &component) in moment.iter_mut().zip(dir) {
                    *slot += amount * component;
                }
            }
            let dst_row = &mut accum[batch_len];
            for (dst, &m) in dst_row.iter_mut().zip(&moment) {
                *dst = m * factor;
            }
            cell_at[batch_len] = at;
            batch_len += 1;
            if batch_len == REDUCE_BATCH {
                if pending_len > 0 {
                    scale_pending_rem::<M>(&mut accum, directions, &pending[..pending_len]);
                    pending_len = 0;
                }
                if pending2_len > 0 {
                    scale_pending2_rem::<M>(&mut accum, directions, &pending2[..pending2_len]);
                    pending2_len = 0;
                }
                flush_moment_batch_const::<M>(&mut run.moments[..M], batch_len, &cell_at, &accum);
                batch_len = 0;
            }
        }
    }
    if batch_len > 0 {
        if pending_len > 0 {
            scale_pending_rem::<M>(&mut accum, directions, &pending[..pending_len]);
        }
        if pending2_len > 0 {
            scale_pending2_rem::<M>(&mut accum, directions, &pending2[..pending2_len]);
        }
        flush_moment_batch_const::<M>(&mut run.moments[..M], batch_len, &cell_at, &accum);
    }
    occupied
}

/// Fixed-channel specialization of [`reduce_run`] dispatching once on
/// `sequence.is_some()` outside the occupied-cell loop.
fn reduce_run_const<const M: usize>(
    run: &mut Run<'_>,
    offsets: &[u32],
    order: &[u32],
    sequence: Option<&[u32]>,
    packets: &[Packet],
    directions: &[[f64; CHANNELS]],
) -> usize {
    match sequence {
        None => reduce_run_const_inner::<M, false>(run, offsets, order, &[], packets, directions),
        Some(seq) => {
            reduce_run_const_inner::<M, true>(run, offsets, order, seq, packets, directions)
        }
    }
}

/// Reduce and write `run`'s occupied cells in cell order, each as
/// [`apply_deposits`] reduces it, filling `run.received` in the same order.
/// Returns how many cells received a packet.
fn reduce_run(
    run: &mut Run<'_>,
    offsets: &[u32],
    order: &[u32],
    sequence: Option<&[u32]>,
    packets: &[Packet],
    directions: &[[f64; CHANNELS]],
) -> usize {
    let moment_count = run.moment_count.min(CHANNELS);
    match moment_count {
        CHANNELS => {
            reduce_run_const::<CHANNELS>(run, offsets, order, sequence, packets, directions)
        }
        24 => reduce_run_const::<24>(run, offsets, order, sequence, packets, directions),
        8 => reduce_run_const::<8>(run, offsets, order, sequence, packets, directions),
        _ => {
            let mut occupied = 0_usize;
            let mut batch_len = 0_usize;
            let mut cell_at = [0_usize; REDUCE_BATCH];
            let mut accum = [[0.0_f64; CHANNELS]; REDUCE_BATCH];
            let cell_base = run.cell_base;

            for &cell_u32 in run.occupied_cells {
                let cell = cell_u32 as usize;
                let Some(at) = cell.checked_sub(cell_base) else {
                    continue;
                };
                let (Some(&first), Some(&end)) = (offsets.get(cell), offsets.get(cell + 1)) else {
                    continue;
                };
                if first >= end {
                    continue;
                }
                let Some(energy) = run.energy.get_mut(at) else {
                    continue;
                };
                let slice = order.get(first as usize..end as usize).unwrap_or(&[]);
                let before = *energy;
                let mut total = 0.0_f64;
                let mut moment = [0.0_f64; CHANNELS];
                for &ord in slice {
                    let pkt_idx = match sequence {
                        None => ord as usize,
                        Some(seq_slice) => match seq_slice.get(ord as usize) {
                            Some(&seq) => seq as usize,
                            None => continue,
                        },
                    };
                    let Some(packet) = packets.get(pkt_idx) else {
                        continue;
                    };
                    total = add_down(total, packet.amount);
                    if let Some(dir) = directions.get(packet.entry as usize) {
                        let amount = packet.amount;
                        for (slot, &component) in moment.iter_mut().zip(dir).take(moment_count) {
                            *slot += amount * component;
                        }
                    }
                }
                let after = round_down_f32(add_down(f64::from(before), total));
                let received = f64::from(after) - f64::from(before);
                let factor = if total > 0.0 && total.is_finite() {
                    received / total
                } else {
                    0.0
                };
                *energy = after;
                if let Some(slot) = run.received.get_mut(occupied) {
                    *slot = received;
                }
                occupied += 1;

                if factor != 0.0 {
                    let dst_row = &mut accum[batch_len];
                    for (dst, &m) in dst_row.iter_mut().zip(&moment).take(moment_count) {
                        *dst = m * factor;
                    }
                    cell_at[batch_len] = at;
                    batch_len += 1;
                    if batch_len == REDUCE_BATCH {
                        flush_moment_batch_const::<CHANNELS>(
                            &mut run.moments[..moment_count],
                            batch_len,
                            &cell_at,
                            &accum,
                        );
                        batch_len = 0;
                    }
                }
            }
            if batch_len > 0 {
                flush_moment_batch_const::<CHANNELS>(
                    &mut run.moments[..moment_count],
                    batch_len,
                    &cell_at,
                    &accum,
                );
            }
            occupied
        }
    }
}

/// Zero-allocation parallel striped counting sort for identity-ordered deposit
/// packets (`packets[0..items]` already in strictly ascending organism order).
///
/// Reuses pre-allocated `bins.order` (staged cells) and `sequence` (staged
/// item indices, unused when `identity_sequence == true`) as its 64-stripe
/// staging buffers, eliminating `Bins::group_on`'s transient `Vec<(u32, u32)>`
/// allocations (`~12.8 MiB` malloc/bzero/free per tick at 400k) while keeping
/// Pass-2 scatter streams within Apple Silicon's 64-entry L1D TLB and
/// producing bit-identical `offsets`, `order`, `occupied`, and `largest` to
/// `Bins::group`.
#[expect(
    clippy::too_many_lines,
    reason = "three-pass zero-alloc striped counting sort over pre-allocated deposit buffers"
)]
fn group_identity_packets_parallel(
    bins: &mut Bins,
    sequence: &mut Vec<u32>,
    packets: &[Packet],
    buckets: usize,
    workers: usize,
) -> Result<bool, CoreError> {
    const PARALLEL_ITEMS_MIN: usize = 24_576;
    const STRIPES: usize = 64;
    const STACK_STRIPE_FAST: usize = 4_096;
    const STACK_STRIPE_WIDE: usize = 16_384;
    const STACK_STRIPE_ITEMS_FAST: usize = 16_384;
    const STACK_STRIPE_ITEMS_WIDE: usize = 32_768;

    struct StripeTask<'a> {
        stripe_idx: usize,
        bucket_base: usize,
        item_base: usize,
        staged_items: &'a [u32],
        offsets_out: &'a mut [u32],
        order_out: &'a mut [u32],
        occ_direct: &'a mut [u32],
        occ_len: usize,
        occupied: Vec<u32>,
        largest: u32,
    }

    #[inline(always)]
    fn sort_deposit_stripe_with_bufs(
        task: &mut StripeTask<'_>,
        counts: &mut [u32],
        cells_buf: &mut [u32],
        stripe_mask: usize,
        direct_occupied: bool,
        name: &'static str,
    ) -> Result<(), CoreError> {
        #[expect(clippy::cast_possible_truncation, reason = "items <= u32::MAX")]
        let base_u32 = task.item_base as u32;
        for (dst_cell, &cell_u32) in cells_buf.iter_mut().zip(task.order_out.iter()) {
            *dst_cell = cell_u32;
            counts[(cell_u32 as usize) & stripe_mask] += 1;
        }
        let mut local_run = 0_u32;
        let mut largest = 0_u32;
        if direct_occupied {
            let mut occ_pos = 0_usize;
            for (local_b, (count_slot, out_off)) in counts
                .iter_mut()
                .zip(task.offsets_out.iter_mut())
                .enumerate()
            {
                let c = *count_slot;
                *count_slot = local_run;
                if c > 0 {
                    #[expect(clippy::cast_possible_truncation, reason = "buckets <= u32::MAX")]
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
                    buffer: name,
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
                    #[expect(clippy::cast_possible_truncation, reason = "buckets <= u32::MAX")]
                    task.occupied.push((task.bucket_base + local_b) as u32);
                    largest = largest.max(c);
                    local_run += c;
                }
                *out_off = base_u32 + local_run;
            }
        }
        for (&cell_u32, &item_u32) in cells_buf.iter().zip(task.staged_items) {
            let local_b = (cell_u32 as usize) & stripe_mask;
            let dst = counts[local_b] as usize;
            counts[local_b] = (dst as u32) + 1;
            task.order_out[dst] = item_u32;
        }
        task.largest = largest;
        Ok(())
    }

    #[inline(never)]
    fn sort_deposit_stripe_fast(
        task: &mut StripeTask<'_>,
        stripe_mask: usize,
        direct_occupied: bool,
        name: &'static str,
    ) -> Result<(), CoreError> {
        let b_len = task.offsets_out.len();
        let item_len = task.staged_items.len();
        let mut stack_counts = [0_u32; STACK_STRIPE_FAST];
        let mut stack_cells = [0_u32; STACK_STRIPE_ITEMS_FAST];
        sort_deposit_stripe_with_bufs(
            task,
            &mut stack_counts[..b_len],
            &mut stack_cells[..item_len],
            stripe_mask,
            direct_occupied,
            name,
        )
    }

    #[inline(never)]
    fn sort_deposit_stripe_wide(
        task: &mut StripeTask<'_>,
        stripe_mask: usize,
        direct_occupied: bool,
        name: &'static str,
    ) -> Result<(), CoreError> {
        let b_len = task.offsets_out.len();
        let item_len = task.staged_items.len();
        let mut stack_counts = [0_u32; STACK_STRIPE_WIDE];
        let mut stack_cells = [0_u32; STACK_STRIPE_ITEMS_WIDE];
        sort_deposit_stripe_with_bufs(
            task,
            &mut stack_counts[..b_len],
            &mut stack_cells[..item_len],
            stripe_mask,
            direct_occupied,
            name,
        )
    }

    #[cold]
    #[inline(never)]
    fn sort_deposit_stripe_heap(
        task: &mut StripeTask<'_>,
        stripe_mask: usize,
        direct_occupied: bool,
        name: &'static str,
    ) -> Result<(), CoreError> {
        let b_len = task.offsets_out.len();
        let item_len = task.staged_items.len();
        let mut heap_counts = Vec::new();
        heap_counts
            .try_reserve_exact(b_len)
            .map_err(|_| CoreError::AllocationFailed {
                buffer: name,
                bytes: u64::try_from(b_len.saturating_mul(std::mem::size_of::<u32>()))
                    .unwrap_or(u64::MAX),
            })?;
        heap_counts.resize(b_len, 0);
        let mut heap_cells = Vec::new();
        heap_cells
            .try_reserve_exact(item_len)
            .map_err(|_| CoreError::AllocationFailed {
                buffer: name,
                bytes: u64::try_from(item_len.saturating_mul(std::mem::size_of::<u32>()))
                    .unwrap_or(u64::MAX),
            })?;
        heap_cells.resize(item_len, 0);
        sort_deposit_stripe_with_bufs(
            task,
            &mut heap_counts,
            &mut heap_cells,
            stripe_mask,
            direct_occupied,
            name,
        )
    }

    let items = packets.len();
    if workers <= 1 || items < PARALLEL_ITEMS_MIN || buckets < 256 {
        return Ok(false);
    }
    let (buckets_limit, items_limit) = bins.limits();
    if buckets > buckets_limit || items > items_limit {
        return Ok(false);
    }
    let (offsets_cap, order_cap) = bins.allocated();
    if sequence.capacity() < items
        || order_cap < items
        || offsets_cap <= buckets
        || bins.occupied_capacity() < buckets.min(items)
    {
        return Ok(false);
    }

    let res = (|| -> Result<(), CoreError> {
        let raw_width = buckets.div_ceil(STRIPES).max(1);
        let stripe_width = raw_width.checked_next_power_of_two().unwrap_or(raw_width);
        let stripe_shift = stripe_width.trailing_zeros();
        let stripe_mask = stripe_width - 1;
        let stripe_count = buckets.div_ceil(stripe_width);
        let chunk_count = workers
            .saturating_mul(2)
            .min(items.div_ceil(4_096))
            .clamp(1, 64);
        let chunk_len = items.div_ceil(chunk_count);

        let parts = bins.parts_mut();
        let name = parts.name;
        let outside = |item: usize, bucket: usize| CoreError::LayoutMismatch {
            buffer: name,
            detail: format!("item {item} names bucket {bucket} of {buckets}"),
        };

        // Pass 1: per-chunk stripe histograms + exact lowest-index bounds check.
        struct ChunkCount {
            start: usize,
            end: usize,
            counts: [u32; STRIPES],
        }
        let mut chunk_counts: Vec<ChunkCount> = (0..chunk_count)
            .filter_map(|c| {
                let start = c * chunk_len;
                (start < items).then(|| ChunkCount {
                    start,
                    end: (start + chunk_len).min(items),
                    counts: [0; STRIPES],
                })
            })
            .collect();
        flife_core::pool::try_parallel_tasks(
            workers,
            "deposit stripe count",
            &mut chunk_counts,
            |_, chunk| {
                for (offset, packet) in packets[chunk.start..chunk.end].iter().enumerate() {
                    let bucket = packet.cell as usize;
                    if bucket >= buckets {
                        return Err(outside(chunk.start + offset, bucket));
                    }
                    chunk.counts[bucket >> stripe_shift] += 1;
                }
                Ok(())
            },
        )?;

        let mut stripe_bases = [0_usize; STRIPES + 1];
        for s in 0..stripe_count {
            let mut sum = 0_usize;
            for c in &chunk_counts {
                sum += c.counts[s] as usize;
            }
            stripe_bases[s + 1] = stripe_bases[s] + sum;
        }

        // Reuse existing initialized buffer lengths in steady state.
        if parts.offsets.len() > buckets {
            parts.offsets.truncate(buckets + 1);
        } else {
            parts.offsets.resize(buckets + 1, 0);
        }
        parts.offsets[0] = 0;
        if parts.order.len() >= items {
            parts.order.truncate(items);
        } else {
            parts.order.resize(items, 0);
        }
        if sequence.len() >= items {
            sequence.truncate(items);
        } else {
            sequence.resize(items, 0);
        }
        *parts.largest = 0;

        // Pass 2: parallel scatter of `(cell -> parts.order, item -> sequence)`
        // directly into disjoint per-(chunk, stripe) slices using inline
        // `[_; STRIPES]` arrays (zero per-chunk heap `Vec` allocations).
        {
            struct ScatterTask<'a> {
                start: usize,
                end: usize,
                dsts: [(&'a mut [u32], &'a mut [u32]); STRIPES],
            }
            let mut scatter_tasks: Vec<ScatterTask<'_>> = chunk_counts
                .iter()
                .map(|c| ScatterTask {
                    start: c.start,
                    end: c.end,
                    dsts: core::array::from_fn(|_| (&mut [][..], &mut [][..])),
                })
                .collect();
            let mut rem_cells = parts.order.as_mut_slice();
            let mut rem_items = sequence.as_mut_slice();
            for s in 0..stripe_count {
                for (chunk, task) in chunk_counts.iter().zip(&mut scatter_tasks) {
                    let count = chunk.counts[s] as usize;
                    let (c_slice, c_tail) = rem_cells.split_at_mut(count);
                    let (i_slice, i_tail) = rem_items.split_at_mut(count);
                    rem_cells = c_tail;
                    rem_items = i_tail;
                    task.dsts[s] = (c_slice, i_slice);
                }
            }
            flife_core::pool::try_parallel_tasks(
                workers,
                "deposit stripe scatter",
                &mut scatter_tasks,
                |_, task| {
                    let mut cursors = [0_usize; STRIPES];
                    for (offset, packet) in packets[task.start..task.end].iter().enumerate() {
                        let item = task.start + offset;
                        let cell_u32 = packet.cell;
                        let bucket = cell_u32 as usize;
                        let s = bucket >> stripe_shift;
                        let pos = cursors[s];
                        cursors[s] = pos + 1;
                        let (c_dst, i_dst) = &mut task.dsts[s];
                        let (Some(c_slot), Some(i_slot)) = (c_dst.get_mut(pos), i_dst.get_mut(pos))
                        else {
                            return Err(outside(item, bucket));
                        };
                        *c_slot = cell_u32;
                        #[expect(
                            clippy::cast_possible_truncation,
                            reason = "items <= items_limit <= u32::MAX"
                        )]
                        {
                            *i_slot = item as u32;
                        }
                    }
                    Ok(())
                },
            )?;
        }

        // Pass 3: L1/L2-resident per-stripe stable counting sort directly into
        // `parts.offsets[1..=buckets]` and `parts.order[..items]`, scheduled in
        // longest-processing-time (LPT) order by item count to eliminate dense
        // band stragglers.
        let direct_occupied = parts.occupied.capacity() >= buckets;
        if direct_occupied {
            if parts.occupied.len() >= buckets {
                parts.occupied.truncate(buckets);
            } else {
                parts.occupied.resize(buckets, 0);
            }
        } else {
            parts.occupied.clear();
        }
        let mut stripe_tasks = Vec::with_capacity(stripe_count);
        let mut rem_offsets = &mut parts.offsets[1..=buckets];
        let mut rem_order = parts.order.as_mut_slice();
        let mut rem_items = sequence.as_slice();
        let mut rem_occ = if direct_occupied {
            parts.occupied.as_mut_slice()
        } else {
            &mut []
        };
        for s in 0..stripe_count {
            let bucket_base = s << stripe_shift;
            let bucket_len = (buckets - bucket_base).min(stripe_width);
            let item_base = stripe_bases[s];
            let item_len = stripe_bases[s + 1] - item_base;
            let (off_slice, off_tail) = rem_offsets.split_at_mut(bucket_len);
            rem_offsets = off_tail;
            let (ord_slice, ord_tail) = rem_order.split_at_mut(item_len);
            rem_order = ord_tail;
            let (itm_slice, itm_tail) = rem_items.split_at(item_len);
            rem_items = itm_tail;
            let occ_direct = if direct_occupied {
                let (occ_slice, occ_tail) = rem_occ.split_at_mut(bucket_len);
                rem_occ = occ_tail;
                occ_slice
            } else {
                &mut []
            };
            stripe_tasks.push(StripeTask {
                stripe_idx: s,
                bucket_base,
                item_base,
                staged_items: itm_slice,
                offsets_out: off_slice,
                order_out: ord_slice,
                occ_direct,
                occ_len: 0,
                occupied: Vec::new(),
                largest: 0,
            });
        }
        stripe_tasks.sort_unstable_by(|a, b| {
            b.staged_items
                .len()
                .cmp(&a.staged_items.len())
                .then_with(|| a.stripe_idx.cmp(&b.stripe_idx))
        });
        flife_core::pool::try_parallel_tasks(
            workers,
            "deposit stripe sort",
            &mut stripe_tasks,
            |_, task| {
                let b_len = task.offsets_out.len();
                let item_len = task.staged_items.len();
                if item_len == 0 {
                    #[expect(clippy::cast_possible_truncation, reason = "items <= u32::MAX")]
                    let base_u32 = task.item_base as u32;
                    task.offsets_out.fill(base_u32);
                    return Ok(());
                }
                if b_len <= STACK_STRIPE_FAST && item_len <= STACK_STRIPE_ITEMS_FAST {
                    sort_deposit_stripe_fast(task, stripe_mask, direct_occupied, name)
                } else if b_len <= STACK_STRIPE_WIDE && item_len <= STACK_STRIPE_ITEMS_WIDE {
                    sort_deposit_stripe_wide(task, stripe_mask, direct_occupied, name)
                } else {
                    sort_deposit_stripe_heap(task, stripe_mask, direct_occupied, name)
                }
            },
        )?;

        let mut largest = 0_u32;
        if direct_occupied {
            let mut spans = [(0_usize, 0_usize); STRIPES];
            for task in &stripe_tasks {
                spans[task.stripe_idx] = (task.bucket_base, task.occ_len);
                largest = largest.max(task.largest);
            }
            drop(stripe_tasks);
            let mut total_occ = 0_usize;
            for &(src_base, len) in &spans[..stripe_count] {
                if len > 0 {
                    if src_base != total_occ {
                        parts
                            .occupied
                            .copy_within(src_base..src_base + len, total_occ);
                    }
                    total_occ += len;
                }
            }
            parts.occupied.truncate(total_occ);
        } else {
            stripe_tasks.sort_unstable_by_key(|task| task.stripe_idx);
            let mut fallback_occ = Vec::with_capacity(stripe_tasks.len());
            for task in stripe_tasks {
                largest = largest.max(task.largest);
                fallback_occ.push(task.occupied);
            }
            for occ in &fallback_occ {
                parts.occupied.extend_from_slice(occ);
            }
        }
        *parts.largest = largest as usize;
        sequence.clear();
        Ok(())
    })();

    if res.is_err() {
        bins.clear();
        sequence.clear();
        res?;
    }
    Ok(true)
}

/// `slice` cut after its first `count` values.
fn cut<T>(slice: &mut [T], count: usize) -> Result<(&mut [T], &mut [T]), CoreError> {
    slice
        .split_at_mut_checked(count)
        .ok_or_else(|| CoreError::LayoutMismatch {
            buffer: crate::layout::BUFFER,
            detail: format!("a deposit run of {count} values overruns its buffer"),
        })
}

#[cfg(test)]
mod flush_tests {
    use super::{CHANNELS, REDUCE_BATCH, flush_moment_batch_const};

    fn check_flush<const M: usize>(active_moments: usize, count: usize, non_ascending: bool) {
        const CELLS: usize = 320;
        let mut init = vec![vec![0.0_f32; CELLS]; active_moments];
        for (ch, plane) in init.iter_mut().enumerate() {
            for (c, slot) in plane.iter_mut().enumerate() {
                *slot = if (ch + c).is_multiple_of(11) {
                    -0.0_f32
                } else {
                    (((ch * 17 + c * 31) % 97) as f32 - 48.0) * 0.03125
                };
            }
        }
        let mut cell_at = [0_usize; REDUCE_BATCH];
        let mut cur = 0_usize;
        for (i, slot) in cell_at.iter_mut().enumerate().take(count) {
            if non_ascending && i == 5 {
                *slot = cur.saturating_sub(2);
            } else {
                *slot = cur;
                // Mix contiguous quads (step 1) and scattered quads (step 2..3).
                cur += if (i / 4).is_multiple_of(2) {
                    1
                } else {
                    2 + (i % 2)
                };
            }
        }
        let mut accum = [[0.0_f64; M]; REDUCE_BATCH];
        for (i, row) in accum.iter_mut().enumerate().take(count) {
            for (ch, val) in row.iter_mut().enumerate() {
                // Inject exact zero deltas periodically to verify `-0.0` preservation.
                *val = if (i + ch * 3).is_multiple_of(13) {
                    0.0
                } else {
                    let sign = if (i + ch).is_multiple_of(2) {
                        1.0
                    } else {
                        -1.0
                    };
                    sign * (0.001 + ((i * 7 + ch * 19) % 41) as f64 * 0.0005)
                };
            }
        }

        let mut expected = init.clone();
        for (ch, plane) in expected.iter_mut().enumerate() {
            for i in 0..count {
                let delta = accum[i][ch];
                if delta != 0.0 {
                    let cell = cell_at[i];
                    if let Some(slot) = plane.get_mut(cell) {
                        *slot = (f64::from(*slot) + delta) as f32;
                    }
                }
            }
        }

        let mut actual = init;
        {
            let mut refs: Vec<&mut [f32]> = actual.iter_mut().map(Vec::as_mut_slice).collect();
            flush_moment_batch_const::<M>(&mut refs, count, &cell_at, &accum);
        }
        for ch in 0..active_moments {
            for c in 0..CELLS {
                assert_eq!(
                    actual[ch][c].to_bits(),
                    expected[ch][c].to_bits(),
                    "M={M} active={active_moments} count={count} non_asc={non_ascending} ch={ch} cell={c}"
                );
            }
        }
    }

    #[test]
    fn two_plane_flush_matches_scalar_oracle_and_preserves_negative_zero() {
        for count in [1, 3, 4, 7, 127, REDUCE_BATCH] {
            check_flush::<CHANNELS>(CHANNELS, count, false);
            check_flush::<24>(24, count, false);
            check_flush::<8>(8, count, false);
            check_flush::<CHANNELS>(7, count, false);
        }
        check_flush::<CHANNELS>(CHANNELS, 15, true);
        check_flush::<CHANNELS>(7, 11, true);

        // Defensive overflow guard: `flush_quad_contig` with `i0 >= usize::MAX - 3`
        // must never wrap around and corrupt low cell indices.
        let mut guard_plane = [1.5_f32, 2.5, 3.5, 4.5];
        super::flush_quad_contig(&mut guard_plane, usize::MAX - 2, [1.0, 2.0, 3.0, 4.0]);
        assert_eq!(guard_plane, [1.5_f32, 2.5, 3.5, 4.5]);
    }

    #[test]
    fn reduce_run_const_multiplicity_1_2_3_4_plus_matches_scalar_oracle_bit_exact() {
        use super::{Packet, add_down, round_down_f32};
        const CELLS: usize = 300;
        let multiplicities = [1_usize, 2, 3, 4, 5, 2, 1, 3, 7, 2, 4, 1, 6, 3, 2, 1];
        let mut occupied_cells = Vec::new();
        let mut offsets = vec![0_u32; CELLS + 1];
        let mut order = Vec::new();
        let mut packets = Vec::new();
        let mut directions = Vec::new();

        let mut cursor = 0_u32;
        for cell in 0..CELLS {
            offsets[cell] = cursor;
            if cell % 17 == 16 {
                continue;
            }
            occupied_cells.push(cell as u32);
            let k = multiplicities[cell % multiplicities.len()];
            for j in 0..k {
                let entry_idx = directions.len();
                let mut dir = [0.0_f64; CHANNELS];
                for (ch, slot) in dir.iter_mut().enumerate() {
                    let s = if (entry_idx + ch).is_multiple_of(2) {
                        1.0
                    } else {
                        -1.0
                    };
                    *slot = s * (0.01 + ((entry_idx * 13 + ch * 29) % 37) as f64 * 0.002);
                }
                directions.push(dir);
                // Mix normal positive amounts and sub-ULP tiny amounts that trigger factor == 0.0.
                let amount = if (cell + j).is_multiple_of(29) {
                    1.0e-18
                } else {
                    0.05 + ((cell * 5 + j * 11) % 23) as f64 * 0.01
                };
                let pkt_idx = packets.len() as u32;
                packets.push(Packet {
                    cell: cell as u32,
                    entry: entry_idx as u32,
                    amount,
                });
                order.push(pkt_idx);
                cursor += 1;
            }
        }
        offsets[CELLS] = cursor;

        // Reversed sequence permutation to test HAS_SEQ = true as well as false.
        let rev_seq: Vec<u32> = (0..packets.len() as u32).rev().collect();

        for use_seq in [false, true] {
            let seq_opt = use_seq.then_some(rev_seq.as_slice());
            for moment_count in [CHANNELS, 24_usize, 8_usize] {
                let init_energy: Vec<f32> = (0..CELLS)
                    .map(|c| 1.0_f32 + (c % 19) as f32 * 0.25)
                    .collect();
                let init_moments: Vec<Vec<f32>> = (0..moment_count)
                    .map(|ch| {
                        (0..CELLS)
                            .map(|c| {
                                let sign = if (c + ch).is_multiple_of(2) {
                                    1.0_f32
                                } else {
                                    -1.0_f32
                                };
                                sign * ((c * 3 + ch * 7) % 13) as f32 * 0.01
                            })
                            .collect()
                    })
                    .collect();

                // Independent scalar oracle (exact §11.3 rounding and addition order).
                let mut exp_energy = init_energy.clone();
                let mut exp_moments = init_moments.clone();
                let mut exp_received = vec![0.0_f64; occupied_cells.len()];
                for (occ_i, &cell_u32) in occupied_cells.iter().enumerate() {
                    let cell = cell_u32 as usize;
                    let first = offsets[cell] as usize;
                    let end = offsets[cell + 1] as usize;
                    let before = exp_energy[cell];
                    let mut total = 0.0_f64;
                    let mut mom = [0.0_f64; CHANNELS];
                    for &ord_u in &order[first..end] {
                        let pkt_idx = seq_opt.map_or(ord_u as usize, |s| s[ord_u as usize] as usize);
                        let p = &packets[pkt_idx];
                        total = add_down(total, p.amount);
                        let dir = &directions[p.entry as usize];
                        for ch in 0..moment_count {
                            mom[ch] += p.amount * dir[ch];
                        }
                    }
                    let after = round_down_f32(add_down(f64::from(before), total));
                    let received = f64::from(after) - f64::from(before);
                    let factor = if flife_core::numerics::is_finite_positive(total) {
                        received / total
                    } else {
                        0.0
                    };
                    exp_energy[cell] = after;
                    exp_received[occ_i] = received;
                    if factor != 0.0 {
                        for ch in 0..moment_count {
                            let delta = mom[ch] * factor;
                            if delta != 0.0 {
                                exp_moments[ch][cell] =
                                    (f64::from(exp_moments[ch][cell]) + delta) as f32;
                            }
                        }
                    }
                }

                let mut act_energy = init_energy;
                let mut act_moments: Vec<Vec<f32>> = (0..CHANNELS)
                    .map(|ch| {
                        if ch < moment_count {
                            init_moments[ch].clone()
                        } else {
                            Vec::new()
                        }
                    })
                    .collect();
                let mut act_received = vec![0.0_f64; occupied_cells.len()];
                let got_occ = {
                    let mut mom_iter = act_moments.iter_mut();
                    let mom_refs: [&mut [f32]; CHANNELS] = std::array::from_fn(|_| {
                        mom_iter
                            .next()
                            .expect("CHANNELS planes")
                            .as_mut_slice()
                    });
                    let mut run = super::Run {
                        cell_base: 0,
                        occupied_cells: &occupied_cells,
                        energy: &mut act_energy,
                        moments: mom_refs,
                        moment_count,
                        received: &mut act_received,
                    };
                    super::reduce_run(&mut run, &offsets, &order, seq_opt, &packets, &directions)
                };
                assert_eq!(got_occ, occupied_cells.len());
                for c in 0..CELLS {
                    assert_eq!(
                        act_energy[c].to_bits(),
                        exp_energy[c].to_bits(),
                        "energy mismatch seq={use_seq} M={moment_count} cell={c}"
                    );
                }
                for i in 0..occupied_cells.len() {
                    assert_eq!(
                        act_received[i].to_bits(),
                        exp_received[i].to_bits(),
                        "received mismatch seq={use_seq} M={moment_count} occ={i}"
                    );
                }
                for ch in 0..moment_count {
                    for c in 0..CELLS {
                        assert_eq!(
                            act_moments[ch][c].to_bits(),
                            exp_moments[ch][c].to_bits(),
                            "moment mismatch seq={use_seq} M={moment_count} ch={ch} cell={c}"
                        );
                    }
                }
            }
        }
    }
}
