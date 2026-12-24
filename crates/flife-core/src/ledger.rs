//! The global energy ledger (plan §4.4, §8.2, §21.2 INV-03 and INV-05,
//! §21.4).
//!
//! Spendable energy is `𝓔 = Σ_i E_i + Σ_c e_c`, organisms plus field. Every
//! committed tick must satisfy `𝓔_{n+1} − 𝓔_n = I_n − O_n − D_n + ε_n`:
//! declared injection, minus declared removal, minus dissipation, plus a
//! numerical residual that a declared [`ResidualBudget`] bounds.
//!
//! - A [`Flow`] is one named external or dissipative term, and belongs to
//!   exactly one [`FlowClass`].
//! - A [`Transfer`] moves energy inside the world: uptake, emission, a
//!   child's endowment or recycling. It debits one holding, credits
//!   another, and charges the difference to its named loss flow. It never
//!   credits more than it debits, so no internal transfer creates energy.
//! - A [`TickLedger`] opens from measured holdings, receives the tick's
//!   flows and transfers, and closes against measured holdings. A residual
//!   outside the budget is an error in every build profile, never a
//!   warning, and the closure records the budget it was checked against.
//! - A [`LedgerLog`] keeps flows and transfers for a tick's ledger, refused
//!   or accepted as the ledger would, and replays them into it in order, so
//!   that work split across threads sums the same terms in the same order.
//! - The run's [`EnergyLedger`] requires each tick to open exactly where the
//!   previous one closed, so a change made between ticks without a flow is
//!   caught too. It checks the cumulative residual and reports it against
//!   initial energy plus turnover, against initial and current energy alone,
//!   and as a drift slope (§21.4).
//! - An [`EnergyBudget`] is one organism's spendable energy within a tick.
//!   It never pays out more than it holds (INV-05), and it keeps the
//!   requested and paid amounts apart (§8.2).
//!
//! Sums are compensated (Neumaier) and run in a fixed order: flows in
//! declaration order, amounts in the order they were recorded.

use crate::clock::Tick;
use crate::error::CoreError;
use crate::numerics::fold_nonneg_finite;

/// The class of a [`Flow`] (§4.4).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum FlowClass {
    /// Declared external injection, `I`.
    Injection,
    /// Declared removal from the modeled world, `O`.
    Removal,
    /// Dissipation, `D`.
    Dissipation,
}

/// A named external or dissipative energy flow (§4.4).
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum Flow {
    /// Scheduled external sources (phase 2).
    SourcePower,
    /// The initial population's endowment.
    InitialEndowment,
    /// Energy added by a recorded command, such as an energy brush.
    CommandInjection,
    /// Energy removed from the world by a recorded command.
    CommandRemoval,
    /// Field decay.
    Decay,
    /// Granted energy an organism did not convert: `U − G`.
    UptakeInefficiency,
    /// Internal energy destroyed by toxicity.
    Toxicity,
    /// Paid maintenance.
    Maintenance,
    /// Paid controller cost.
    ControllerCost,
    /// Paid sensor cost.
    SensorCost,
    /// Paid motion cost.
    MotionCost,
    /// Paid emission that did not reach the field.
    EmissionLoss,
    /// Reproduction energy the parent paid that did not reach the child.
    ReproductionLoss,
    /// A dead organism's energy that was not recycled into the field.
    UnrecycledDeath,
    /// A reservoir cleared by the tiny-energy policy.
    TinyReservoir,
    /// Energy dissipated during passive kin trophallaxis (`V2-13`).
    TrophallaxisLoss,
    /// Energy dissipated to secrete non-harvestable morphogen signals (`V3-01`, `V3-02`).
    Signaling,
    /// Energy dissipated during active epigenetic metabolic remodeling (`V4-01`, `V4-04`).
    Remodeling,
}

/// The number of [`Flow`] kinds.
pub const FLOW_KINDS: usize = Flow::ALL.len();

impl Flow {
    /// Every flow, in the fixed reporting and summation order.
    pub const ALL: [Self; 18] = [
        Self::SourcePower,
        Self::InitialEndowment,
        Self::CommandInjection,
        Self::CommandRemoval,
        Self::Decay,
        Self::UptakeInefficiency,
        Self::Toxicity,
        Self::Maintenance,
        Self::ControllerCost,
        Self::SensorCost,
        Self::MotionCost,
        Self::EmissionLoss,
        Self::ReproductionLoss,
        Self::UnrecycledDeath,
        Self::TinyReservoir,
        Self::TrophallaxisLoss,
        Self::Signaling,
        Self::Remodeling,
    ];

    /// The class this flow belongs to.
    #[must_use]
    pub const fn class(self) -> FlowClass {
        match self {
            Self::SourcePower | Self::InitialEndowment | Self::CommandInjection => {
                FlowClass::Injection
            }
            Self::CommandRemoval => FlowClass::Removal,
            Self::Decay
            | Self::UptakeInefficiency
            | Self::Toxicity
            | Self::Maintenance
            | Self::ControllerCost
            | Self::SensorCost
            | Self::MotionCost
            | Self::EmissionLoss
            | Self::ReproductionLoss
            | Self::UnrecycledDeath
            | Self::TinyReservoir
            | Self::TrophallaxisLoss
            | Self::Signaling
            | Self::Remodeling => FlowClass::Dissipation,
        }
    }

    /// The flow's canonical name.
    #[must_use]
    pub const fn name(self) -> &'static str {
        match self {
            Self::SourcePower => "source-power",
            Self::InitialEndowment => "initial-endowment",
            Self::CommandInjection => "command-injection",
            Self::CommandRemoval => "command-removal",
            Self::Decay => "decay",
            Self::UptakeInefficiency => "uptake-inefficiency",
            Self::Toxicity => "toxicity",
            Self::Maintenance => "maintenance",
            Self::ControllerCost => "controller-cost",
            Self::SensorCost => "sensor-cost",
            Self::MotionCost => "motion-cost",
            Self::EmissionLoss => "emission-loss",
            Self::ReproductionLoss => "reproduction-loss",
            Self::UnrecycledDeath => "unrecycled-death",
            Self::TinyReservoir => "tiny-reservoir",
            Self::TrophallaxisLoss => "trophallaxis-loss",
            Self::Signaling => "signaling",
            Self::Remodeling => "remodeling",
        }
    }

    const fn index(self) -> usize {
        self as usize
    }
}

/// An internal transfer (§4.4). It debits one holding, credits another and
/// charges the difference to [`Transfer::loss`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum Transfer {
    /// Field to organism: granted uptake `U` credited as gain `G`.
    Uptake,
    /// Organism to field: paid emission credited as a deposit.
    Emission,
    /// Parent to child at a birth.
    ChildEndowment,
    /// A dead organism's energy returned to the field.
    Recycling,
    /// Unconverted uptake returned to the field as symplectic metabolic waste (`V2-11`).
    MetabolicByproduct,
    /// Passive exact-quantum energy transfer between kin organisms (`V2-13`).
    Trophallaxis,
    /// Organism to field: damaged victim cytoplasm ruptured by toxicity or protease
    /// into edible extracellular conserved energy (`V4-01`, `V4-04`), with the
    /// unrecovered remainder charged to [`Flow::Toxicity`].
    LyticRelease,
}

/// The number of [`Transfer`] kinds.
pub const TRANSFER_KINDS: usize = Transfer::ALL.len();

impl Transfer {
    /// Every transfer, in the fixed reporting and summation order.
    pub const ALL: [Self; 7] = [
        Self::Uptake,
        Self::Emission,
        Self::ChildEndowment,
        Self::Recycling,
        Self::MetabolicByproduct,
        Self::Trophallaxis,
        Self::LyticRelease,
    ];

    /// The dissipation flow this transfer's loss is charged to.
    #[must_use]
    pub const fn loss(self) -> Flow {
        match self {
            Self::Uptake | Self::MetabolicByproduct => Flow::UptakeInefficiency,
            Self::Emission => Flow::EmissionLoss,
            Self::ChildEndowment => Flow::ReproductionLoss,
            Self::Recycling => Flow::UnrecycledDeath,
            Self::Trophallaxis => Flow::TrophallaxisLoss,
            Self::LyticRelease => Flow::Toxicity,
        }
    }

    /// The transfer's canonical name.
    #[must_use]
    pub const fn name(self) -> &'static str {
        match self {
            Self::Uptake => "uptake",
            Self::Emission => "emission",
            Self::ChildEndowment => "child-endowment",
            Self::Recycling => "recycling",
            Self::MetabolicByproduct => "metabolic-byproduct",
            Self::Trophallaxis => "trophallaxis",
            Self::LyticRelease => "lytic-release",
        }
    }

    const fn index(self) -> usize {
        self as usize
    }
}

/// Measured spendable energy: field plus organisms.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Holdings {
    field: f64,
    organisms: f64,
}

impl Holdings {
    /// Holdings of `field` energy in the field and `organisms` energy in
    /// live organisms. `-0.0` is stored as `0.0`.
    ///
    /// # Errors
    /// [`CoreError::NumericalInvalid`] unless both are finite and
    /// nonnegative.
    pub fn new(field: f64, organisms: f64) -> Result<Self, CoreError> {
        Ok(Self {
            field: energy("field holdings", field)?,
            organisms: energy("organism holdings", organisms)?,
        })
    }

    /// Energy held by the field.
    #[must_use]
    pub const fn field(&self) -> f64 {
        self.field
    }

    /// Energy held by live organisms.
    #[must_use]
    pub const fn organisms(&self) -> f64 {
        self.organisms
    }

    /// `𝓔 = field + organisms`.
    #[must_use]
    pub fn total(&self) -> f64 {
        self.field + self.organisms
    }

    fn same(&self, other: &Self) -> bool {
        self.field.to_bits() == other.field.to_bits()
            && self.organisms.to_bits() == other.organisms.to_bits()
    }
}

/// A Neumaier-compensated running sum. Adding the same values in the same
/// order gives the same bits on every IEEE-754 host.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct CompensatedSum {
    sum: f64,
    compensation: f64,
}

impl CompensatedSum {
    /// A sum restored from its running `sum` and `compensation`, as
    /// [`CompensatedSum::parts`] gives them.
    #[must_use]
    pub const fn from_parts([sum, compensation]: [f64; 2]) -> Self {
        Self { sum, compensation }
    }

    /// The running sum and its compensation.
    #[must_use]
    pub const fn parts(&self) -> [f64; 2] {
        [self.sum, self.compensation]
    }

    /// The empty sum.
    pub const ZERO: Self = Self {
        sum: 0.0,
        compensation: 0.0,
    };

    /// Add `value`.
    #[inline]
    pub fn add(&mut self, value: f64) {
        let total = self.sum + value;
        if self.sum.abs() >= value.abs() {
            self.compensation += (self.sum - total) + value;
        } else {
            self.compensation += (value - total) + self.sum;
        }
        self.sum = total;
    }

    /// The compensated total.
    #[inline]
    #[must_use]
    pub fn value(&self) -> f64 {
        self.sum + self.compensation
    }
}

/// `a + b` rounded so that it never exceeds the exact sum: the rounded sum
/// when it is exact or below, otherwise the next float below it. For finite
/// arguments whose sum does not overflow.
#[inline]
#[must_use]
pub fn add_down(a: f64, b: f64) -> f64 {
    let sum = a + b;
    // TwoSum: `error` is exactly `(a + b) − sum`.
    let b_part = sum - a;
    let a_part = sum - b_part;
    let error = (a - a_part) + (b - b_part);
    // Branchless `if error < 0.0 { sum.next_down() } else { sum }` across every
    // IEEE-754 f64 (eliminating ~50% branch mispredictions in deposit/budget
    // loops). For finite `a, b` with `sum == ±0.0`, `a == -b` is exact so
    // `error == 0.0`; for nonfinite `sum`, `error` is NaN so `error < 0.0` is
    // false. For finite nonzero `sum`: positive decrements bits, negative
    // increments bits.
    let bits = sum.to_bits();
    let abs_bits = bits & 0x7fff_ffff_ffff_ffff;
    let adjust = u64::from((error < 0.0) & (abs_bits != 0) & (abs_bits < 0x7ff0_0000_0000_0000));
    let delta = if (bits >> 63) != 0 {
        adjust
    } else {
        adjust.wrapping_neg()
    };
    f64::from_bits(bits.wrapping_add(delta))
}

/// `a − b`, rounded so that it never exceeds the exact difference.
#[inline]
#[must_use]
pub fn sub_down(a: f64, b: f64) -> f64 {
    add_down(a, -b)
}

/// A declared residual budget (§21.4). A tick's residual may be at most
/// `absolute + per_tick × scale`, where the scale is the tick's opening
/// energy plus its turnover. The run's cumulative residual may be at most
/// `absolute + cumulative × scale`, where the scale is the initial energy
/// plus the cumulative turnover.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ResidualBudget {
    absolute: f64,
    per_tick: f64,
    cumulative: f64,
}

impl ResidualBudget {
    /// No residual at all, for exact fixtures.
    pub const EXACT: Self = Self {
        absolute: 0.0,
        per_tick: 0.0,
        cumulative: 0.0,
    };

    /// A budget with an `absolute` floor in ecological-energy and relative
    /// per-tick and cumulative bounds.
    ///
    /// # Errors
    /// [`CoreError::NumericalInvalid`] unless all three are finite and
    /// nonnegative.
    pub fn new(absolute: f64, per_tick: f64, cumulative: f64) -> Result<Self, CoreError> {
        Ok(Self {
            absolute: energy("absolute residual budget", absolute)?,
            per_tick: energy("per-tick relative residual budget", per_tick)?,
            cumulative: energy("cumulative relative residual budget", cumulative)?,
        })
    }

    /// The absolute floor.
    #[must_use]
    pub const fn absolute(&self) -> f64 {
        self.absolute
    }

    /// The per-tick relative bound.
    #[must_use]
    pub const fn per_tick(&self) -> f64 {
        self.per_tick
    }

    /// The cumulative relative bound.
    #[must_use]
    pub const fn cumulative(&self) -> f64 {
        self.cumulative
    }

    fn tick_allowance(&self, scale: f64) -> f64 {
        self.absolute + self.per_tick * scale
    }

    fn cumulative_allowance(&self, scale: f64) -> f64 {
        self.absolute + self.cumulative * scale
    }
}

/// One tick's flows, between measured opening and closing holdings.
#[derive(Debug, Clone)]
pub struct TickLedger {
    tick: Tick,
    opening: Holdings,
    budget: ResidualBudget,
    flows: [CompensatedSum; FLOW_KINDS],
    debited: [CompensatedSum; TRANSFER_KINDS],
    credited: [CompensatedSum; TRANSFER_KINDS],
}

impl TickLedger {
    /// Open `tick` at the measured `opening` holdings. The closure will be
    /// checked against `budget`.
    #[must_use]
    pub fn open(tick: Tick, opening: Holdings, budget: ResidualBudget) -> Self {
        Self {
            tick,
            opening,
            budget,
            flows: [CompensatedSum::ZERO; FLOW_KINDS],
            debited: [CompensatedSum::ZERO; TRANSFER_KINDS],
            credited: [CompensatedSum::ZERO; TRANSFER_KINDS],
        }
    }

    /// The tick being accounted.
    #[must_use]
    pub const fn tick(&self) -> Tick {
        self.tick
    }

    /// Record `amount` of an external or dissipative `flow`.
    ///
    /// # Errors
    /// [`CoreError::NumericalInvalid`] unless `amount` is finite and
    /// nonnegative. Nothing is recorded.
    pub fn record(&mut self, flow: Flow, amount: f64) -> Result<(), CoreError> {
        let amount = energy(flow.name(), amount)?;
        self.flows[flow.index()].add(amount);
        Ok(())
    }

    /// Record an internal transfer that debited `debited` from one holding
    /// and credited `credited` to another. The difference is charged to
    /// [`Transfer::loss`] and returned.
    ///
    /// # Errors
    /// [`CoreError::NumericalInvalid`] unless both are finite and
    /// nonnegative and `credited ≤ debited`: a transfer that would create
    /// energy is refused. Nothing is recorded.
    pub fn transfer(
        &mut self,
        transfer: Transfer,
        debited: f64,
        credited: f64,
    ) -> Result<f64, CoreError> {
        let (debited, credited) = transfer_terms(transfer, debited, credited)?;
        let loss = debited - credited;
        self.debited[transfer.index()].add(debited);
        self.credited[transfer.index()].add(credited);
        self.flows[transfer.loss().index()].add(loss);
        Ok(loss)
    }

    /// Replay multiple [`LedgerLog`]s in slice order into `self`, emptying
    /// every log. When `workers > 1` and the combined logs are large, sums
    /// disjoint [`Flow`] and [`Transfer`] compensated-sum buckets concurrently
    /// across worker threads while preserving exact ascending log-and-entry
    /// order per bucket (0-ULP bit-identical to serial [`LedgerLog::replay`]).
    ///
    /// # Errors
    /// [`CoreError::StateConflict`] if the worker pool fails; otherwise as
    /// [`LedgerLog::replay`].
    pub fn replay_logs_on(
        &mut self,
        logs: &mut [&mut LedgerLog],
        workers: usize,
    ) -> Result<(), CoreError> {
        const PARALLEL_ENTRIES_MIN: usize = 8_192;
        let total_entries: usize = logs
            .iter()
            .map(|log| log.len)
            .fold(0_usize, usize::saturating_add);
        if workers <= 1 || total_entries < PARALLEL_ENTRIES_MIN {
            for log in logs.iter_mut() {
                log.replay(self)?;
            }
            return Ok(());
        }
        self.replay_logs_with_on(logs, workers, &mut [(); 0], |_| {})
    }

    /// As [`Self::replay_logs_on`], additionally executing each item in
    /// `side_tasks` via `side_fn` concurrently inside the same worker scope
    /// (zero nested pools or extra barriers) when `workers > 1`.
    ///
    /// # Errors
    /// As [`Self::replay_logs_on`].
    #[expect(
        clippy::too_many_lines,
        reason = "7-lane exhaustive disjoint compensated-sum parallel replay preserving 0-ULP bit identity"
    )]
    pub fn replay_logs_with_on<T, F>(
        &mut self,
        logs: &mut [&mut LedgerLog],
        workers: usize,
        side_tasks: &mut [T],
        side_fn: F,
    ) -> Result<(), CoreError>
    where
        T: Send,
        F: Fn(&mut T) + Sync,
    {
        const PARALLEL_ENTRIES_MIN: usize = 8_192;

        let total_entries: usize = logs
            .iter()
            .map(|log| log.len)
            .fold(0_usize, usize::saturating_add);
        if workers <= 1 {
            for task in side_tasks.iter_mut() {
                side_fn(task);
            }
            for log in logs.iter_mut() {
                log.replay(self)?;
            }
            return Ok(());
        }
        if total_entries < PARALLEL_ENTRIES_MIN {
            if side_tasks.is_empty() {
                for log in logs.iter_mut() {
                    log.replay(self)?;
                }
                return Ok(());
            }
            let mut replay_res: Result<(), CoreError> = Ok(());
            let ledger = &mut *self;
            let side_fn_ref = &side_fn;
            let run_side = |_, task: &mut T| side_fn_ref(task);
            crate::pool::scope_workers(workers, "replay ledger logs", |scope| {
                scope.spawn_indexed(0, side_tasks, &run_side);
                for log in logs.iter_mut() {
                    if let Err(err) = log.replay(ledger) {
                        replay_res = Err(err);
                        break;
                    }
                }
            })?;
            return replay_res;
        }

        struct LogView<'a> {
            uptake: &'a [(f64, f64)],
            maintenance: &'a [f64],
            sensor: &'a [f64],
            controller: &'a [f64],
            motion: &'a [f64],
            other: &'a [Logged],
            mixed: bool,
        }
        let views: Vec<LogView<'_>> = logs
            .iter()
            .map(|log| LogView {
                uptake: log.uptake.as_slice(),
                maintenance: log.maintenance.as_slice(),
                sensor: log.sensor.as_slice(),
                controller: log.controller.as_slice(),
                motion: log.motion.as_slice(),
                other: log.other.as_slice(),
                mixed: log.has_mixed_uptake_loss,
            })
            .collect();
        let views_ref: &[LogView<'_>] = &views;

        // Partition `TickLedger`'s independent `CompensatedSum` fields into 10
        // strictly disjoint lanes (every `Flow` and `Transfer` variant covered
        // exhaustively) so no single lane exceeds ~N `CompensatedSum::add`
        // operations and non-mixed uptake lanes never scan `view.other`.
        const UPTAKE_IDX: usize = Transfer::Uptake.index();
        let mut debited_uptake = self.debited[UPTAKE_IDX];
        let mut credited_uptake = self.credited[UPTAKE_IDX];
        let mut loss_uptake = self.flows[Flow::UptakeInefficiency.index()];
        let mut debited_other = self.debited;
        let mut credited_other = self.credited;
        let mut loss_other = [
            self.flows[Flow::EmissionLoss.index()],
            self.flows[Flow::ReproductionLoss.index()],
            self.flows[Flow::UnrecycledDeath.index()],
            self.flows[Flow::TrophallaxisLoss.index()],
        ];
        let mut maint_sum = self.flows[Flow::Maintenance.index()];
        let mut sensor_sum = self.flows[Flow::SensorCost.index()];
        let mut ctrl_sum = self.flows[Flow::ControllerCost.index()];
        let mut motion_sum = self.flows[Flow::MotionCost.index()];
        let mut other_sums = [
            self.flows[Flow::SourcePower.index()],
            self.flows[Flow::InitialEndowment.index()],
            self.flows[Flow::CommandInjection.index()],
            self.flows[Flow::CommandRemoval.index()],
            self.flows[Flow::Decay.index()],
            self.flows[Flow::Toxicity.index()],
            self.flows[Flow::TinyReservoir.index()],
            self.flows[Flow::Signaling.index()],
            self.flows[Flow::Remodeling.index()],
        ];

        let debited_uptake_ref = &mut debited_uptake;
        let credited_uptake_ref = &mut credited_uptake;
        let loss_uptake_ref = &mut loss_uptake;
        let debited_other_ref = &mut debited_other;
        let credited_other_ref = &mut credited_other;
        let loss_other_ref = &mut loss_other;
        let maint_ref = &mut maint_sum;
        let sensor_ref = &mut sensor_sum;
        let ctrl_ref = &mut ctrl_sum;
        let motion_ref = &mut motion_sum;
        let other_ref = &mut other_sums;
        let side_fn_ref = &side_fn;
        let run_side = |_, task: &mut T| side_fn_ref(task);

        crate::pool::scope_workers(workers, "replay ledger logs", |scope| {
            // Spawn the 9 background Neumaier ledger lanes first, then fan out
            // `side_tasks` (e.g. emission deposit merge slices) across the
            // remaining cores while main runs `debited_uptake`.
            scope.spawn(move || {
                for view in views_ref {
                    if !view.mixed {
                        for &(_, c) in view.uptake {
                            credited_uptake_ref.add(c);
                        }
                    } else {
                        for &entry in view.other {
                            if let Logged::Transfer(Transfer::Uptake, d, c) = entry
                                && (d != 0.0 || c != 0.0)
                            {
                                credited_uptake_ref.add(c);
                            }
                        }
                    }
                }
            });
            scope.spawn(move || {
                for view in views_ref {
                    if !view.mixed {
                        for &(d, c) in view.uptake {
                            let loss = d - c;
                            if loss != 0.0 {
                                loss_uptake_ref.add(loss);
                            }
                        }
                    } else {
                        for &entry in view.other {
                            match entry {
                                Logged::Transfer(
                                    Transfer::Uptake | Transfer::MetabolicByproduct,
                                    d,
                                    c,
                                ) if d != 0.0 || c != 0.0 => {
                                    let loss = d - c;
                                    if loss != 0.0 {
                                        loss_uptake_ref.add(loss);
                                    }
                                }
                                Logged::Flow(Flow::UptakeInefficiency, amount) if amount != 0.0 => {
                                    loss_uptake_ref.add(amount);
                                }
                                _ => {}
                            }
                        }
                    }
                }
            });
            scope.spawn(move || {
                for view in views_ref {
                    for &entry in view.other {
                        if let Logged::Transfer(transfer, d, c) = entry
                            && transfer != Transfer::Uptake
                            && (d != 0.0 || c != 0.0)
                        {
                            let idx = transfer.index();
                            debited_other_ref[idx].add(d);
                            credited_other_ref[idx].add(c);
                        }
                    }
                }
            });
            scope.spawn(move || {
                for view in views_ref {
                    for &entry in view.other {
                        match entry {
                            Logged::Transfer(transfer, d, c) if d != 0.0 || c != 0.0 => {
                                let loss = d - c;
                                if loss != 0.0 {
                                    let slot = match transfer {
                                        Transfer::Uptake
                                        | Transfer::MetabolicByproduct
                                        | Transfer::LyticRelease => continue,
                                        Transfer::Emission => 0,
                                        Transfer::ChildEndowment => 1,
                                        Transfer::Recycling => 2,
                                        Transfer::Trophallaxis => 3,
                                    };
                                    loss_other_ref[slot].add(loss);
                                }
                            }
                            Logged::Flow(flow, amount) if amount != 0.0 => {
                                let slot = match flow {
                                    Flow::EmissionLoss => 0,
                                    Flow::ReproductionLoss => 1,
                                    Flow::UnrecycledDeath => 2,
                                    Flow::TrophallaxisLoss => 3,
                                    Flow::UptakeInefficiency
                                    | Flow::Maintenance
                                    | Flow::SensorCost
                                    | Flow::ControllerCost
                                    | Flow::MotionCost
                                    | Flow::SourcePower
                                    | Flow::InitialEndowment
                                    | Flow::CommandInjection
                                    | Flow::CommandRemoval
                                    | Flow::Decay
                                    | Flow::Toxicity
                                    | Flow::TinyReservoir
                                    | Flow::Signaling
                                    | Flow::Remodeling => continue,
                                };
                                loss_other_ref[slot].add(amount);
                            }
                            Logged::Transfer(_, _, _) | Logged::Flow(_, _) => {}
                        }
                    }
                }
            });
            scope.spawn(move || {
                for view in views_ref {
                    for &amount in view.maintenance {
                        maint_ref.add(amount);
                    }
                }
            });
            scope.spawn(move || {
                for view in views_ref {
                    for &amount in view.sensor {
                        sensor_ref.add(amount);
                    }
                }
            });
            scope.spawn(move || {
                for view in views_ref {
                    for &amount in view.controller {
                        ctrl_ref.add(amount);
                    }
                }
            });
            scope.spawn(move || {
                for view in views_ref {
                    for &amount in view.motion {
                        motion_ref.add(amount);
                    }
                }
            });
            scope.spawn(move || {
                for view in views_ref {
                    for &entry in view.other {
                        match entry {
                            Logged::Flow(flow, amount) if amount != 0.0 => {
                                let slot = match flow {
                                    Flow::SourcePower => 0,
                                    Flow::InitialEndowment => 1,
                                    Flow::CommandInjection => 2,
                                    Flow::CommandRemoval => 3,
                                    Flow::Decay => 4,
                                    Flow::Toxicity => 5,
                                    Flow::TinyReservoir => 6,
                                    Flow::Signaling => 7,
                                    Flow::Remodeling => 8,
                                    Flow::UptakeInefficiency
                                    | Flow::EmissionLoss
                                    | Flow::ReproductionLoss
                                    | Flow::UnrecycledDeath
                                    | Flow::TrophallaxisLoss
                                    | Flow::Maintenance
                                    | Flow::SensorCost
                                    | Flow::ControllerCost
                                    | Flow::MotionCost => continue,
                                };
                                other_ref[slot].add(amount);
                            }
                            Logged::Transfer(Transfer::LyticRelease, d, c)
                                if d != 0.0 || c != 0.0 =>
                            {
                                let loss = d - c;
                                if loss != 0.0 {
                                    other_ref[5].add(loss);
                                }
                            }
                            Logged::Flow(_, _) | Logged::Transfer(_, _, _) => {}
                        }
                    }
                }
            });
            if !side_tasks.is_empty() {
                scope.spawn_indexed(0, side_tasks, &run_side);
            }
            // Main thread runs Lane 0 (`debited_uptake`).
            for view in views_ref {
                if !view.mixed {
                    for &(d, _) in view.uptake {
                        debited_uptake_ref.add(d);
                    }
                } else {
                    for &entry in view.other {
                        if let Logged::Transfer(Transfer::Uptake, d, c) = entry
                            && (d != 0.0 || c != 0.0)
                        {
                            debited_uptake_ref.add(d);
                        }
                    }
                }
            }
        })?;

        debited_other[UPTAKE_IDX] = debited_uptake;
        credited_other[UPTAKE_IDX] = credited_uptake;
        self.debited = debited_other;
        self.credited = credited_other;
        self.flows[Flow::UptakeInefficiency.index()] = loss_uptake;
        self.flows[Flow::EmissionLoss.index()] = loss_other[0];
        self.flows[Flow::ReproductionLoss.index()] = loss_other[1];
        self.flows[Flow::UnrecycledDeath.index()] = loss_other[2];
        self.flows[Flow::TrophallaxisLoss.index()] = loss_other[3];
        self.flows[Flow::Maintenance.index()] = maint_sum;
        self.flows[Flow::SensorCost.index()] = sensor_sum;
        self.flows[Flow::ControllerCost.index()] = ctrl_sum;
        self.flows[Flow::MotionCost.index()] = motion_sum;
        self.flows[Flow::SourcePower.index()] = other_sums[0];
        self.flows[Flow::InitialEndowment.index()] = other_sums[1];
        self.flows[Flow::CommandInjection.index()] = other_sums[2];
        self.flows[Flow::CommandRemoval.index()] = other_sums[3];
        self.flows[Flow::Decay.index()] = other_sums[4];
        self.flows[Flow::Toxicity.index()] = other_sums[5];
        self.flows[Flow::TinyReservoir.index()] = other_sums[6];
        self.flows[Flow::Signaling.index()] = other_sums[7];
        self.flows[Flow::Remodeling.index()] = other_sums[8];

        for log in logs.iter_mut() {
            log.clear();
        }
        Ok(())
    }

    /// Close the tick against the measured `closing` holdings.
    ///
    /// # Errors
    /// [`CoreError::NumericalInvalid`] when `|ε|` exceeds the budget's
    /// per-tick allowance (INV-03). The error names the residual, the
    /// allowance, the scale and the budget.
    pub fn close(self, closing: Holdings) -> Result<TickClosure, CoreError> {
        let flows = self.flows.map(|sum| sum.value());
        let mut class_sums = [CompensatedSum::ZERO; 3];
        for flow in Flow::ALL {
            let class = match flow.class() {
                FlowClass::Injection => 0,
                FlowClass::Removal => 1,
                FlowClass::Dissipation => 2,
            };
            class_sums[class].add(flows[flow.index()]);
        }
        let [injected, removed, dissipated] = class_sums.map(|sum| sum.value());
        let debited = self.debited.map(|sum| sum.value());
        let credited = self.credited.map(|sum| sum.value());
        let mut moved = CompensatedSum::ZERO;
        for amount in credited {
            moved.add(amount);
        }
        let moved = moved.value();
        let mut turnover = CompensatedSum::ZERO;
        for amount in [injected, removed, dissipated, moved] {
            turnover.add(amount);
        }
        let turnover = turnover.value();
        let residual =
            (closing.total() - self.opening.total()) - ((injected - removed) - dissipated);
        let scale = self.opening.total() + turnover;
        let allowance = self.budget.tick_allowance(scale);
        if !residual.is_finite()
            || !allowance.is_finite()
            || !scale.is_finite()
            || residual.abs() > allowance
        {
            return Err(CoreError::NumericalInvalid {
                quantity: "energy ledger residual (INV-03)",
                detail: format!(
                    "tick {}: ε = {residual:e} exceeds the allowance {allowance:e} (scale {scale:e}; budget {:?})",
                    self.tick.get(),
                    self.budget
                ),
            });
        }
        Ok(TickClosure {
            tick: self.tick,
            opening: self.opening,
            closing,
            budget: self.budget,
            flows,
            debited,
            credited,
            injected,
            removed,
            dissipated,
            moved,
            turnover,
            residual,
            scale,
            allowance,
        })
    }
}

/// Where a tick's flows and transfers are recorded: its [`TickLedger`], or
/// a [`LedgerLog`] that keeps them for it.
pub trait Ledger {
    /// Record `amount` of `flow`, as [`TickLedger::record`].
    ///
    /// # Errors
    /// As [`TickLedger::record`].
    fn record(&mut self, flow: Flow, amount: f64) -> Result<(), CoreError>;

    /// Record an internal transfer, as [`TickLedger::transfer`], and return
    /// its loss.
    ///
    /// # Errors
    /// As [`TickLedger::transfer`].
    fn transfer(
        &mut self,
        transfer: Transfer,
        debited: f64,
        credited: f64,
    ) -> Result<f64, CoreError>;
}

impl Ledger for TickLedger {
    fn record(&mut self, flow: Flow, amount: f64) -> Result<(), CoreError> {
        Self::record(self, flow, amount)
    }

    fn transfer(
        &mut self,
        transfer: Transfer,
        debited: f64,
        credited: f64,
    ) -> Result<f64, CoreError> {
        Self::transfer(self, transfer, debited, credited)
    }
}

/// One entry of a [`LedgerLog`].
#[derive(Debug, Clone, Copy, PartialEq)]
enum Logged {
    Flow(Flow, f64),
    Transfer(Transfer, f64, f64),
}

/// Flows and transfers kept apart from the tick's ledger, in the order they
/// were recorded, each refused or accepted exactly as [`TickLedger`] would
/// refuse or accept it. Replaying the log into the ledger
/// ([`LedgerLog::replay`]) adds the same terms in the same order as
/// recording them there directly, so the ledger's compensated sums come out
/// the same to the bit. Work split across threads records into a log each,
/// and the logs are replayed in the order the work would have run in.
///
/// Internally stores the five dense per-organism Stage 1–3 streams (`uptake`,
/// `maintenance`, `sensor`, `controller`, `motion`) in separate compact typed
/// columns (48 B/organism vs 144 B/organism in a tagged enum vec) while
/// preserving exact per-bucket order and falling back transparently to `other`
/// whenever `Transfer::MetabolicByproduct` or direct `Flow::UptakeInefficiency`
/// shares the `UptakeInefficiency` bucket with `Transfer::Uptake`.
#[derive(Debug, Clone, Default)]
pub struct LedgerLog {
    uptake: Vec<(f64, f64)>,
    maintenance: Vec<f64>,
    sensor: Vec<f64>,
    controller: Vec<f64>,
    motion: Vec<f64>,
    other: Vec<Logged>,
    len: usize,
    has_mixed_uptake_loss: bool,
}

fn fit_column<T>(buf: &mut Vec<T>, target: usize) -> Result<(), CoreError> {
    buf.clear();
    if buf.capacity() > target {
        buf.shrink_to(target);
    }
    buf.try_reserve_exact(target)
        .map_err(|_| CoreError::AllocationFailed {
            buffer: "ledger log",
            bytes: u64::try_from(target.saturating_mul(std::mem::size_of::<T>()))
                .unwrap_or(u64::MAX),
        })
}

fn reserve_column<T>(dst: &mut Vec<T>, extra: usize) -> Result<(), CoreError> {
    if extra == 0 {
        return Ok(());
    }
    dst.try_reserve(extra)
        .map_err(|_| CoreError::AllocationFailed {
            buffer: "ledger log",
            bytes: u64::try_from(extra.saturating_mul(std::mem::size_of::<T>()))
                .unwrap_or(u64::MAX),
        })
}

impl LedgerLog {
    /// An empty log with no room reserved.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            uptake: Vec::new(),
            maintenance: Vec::new(),
            sensor: Vec::new(),
            controller: Vec::new(),
            motion: Vec::new(),
            other: Vec::new(),
            len: 0,
            has_mixed_uptake_loss: false,
        }
    }

    /// Empty the log and give it room for `entries` generic flows and
    /// transfers, so that recording that many never allocates.
    ///
    /// # Errors
    /// [`CoreError::AllocationFailed`] if the room cannot be reserved.
    pub fn fit(&mut self, entries: usize) -> Result<(), CoreError> {
        self.clear();
        self.uptake.shrink_to(0);
        self.maintenance.shrink_to(0);
        self.sensor.shrink_to(0);
        self.controller.shrink_to(0);
        self.motion.shrink_to(0);
        fit_column(&mut self.other, entries)
    }

    /// Empty the log and reserve exact columnar room for `rows` organisms'
    /// Stages 1–3 settlement flows (72 B/row total vs 144 B/row for tagged
    /// entries, zero steady-state reallocations on V1 ticks).
    ///
    /// # Errors
    /// [`CoreError::AllocationFailed`] if the room cannot be reserved.
    pub fn fit_stage123_rows(&mut self, rows: usize) -> Result<(), CoreError> {
        self.clear();
        fit_column(&mut self.uptake, rows)?;
        fit_column(&mut self.maintenance, rows)?;
        fit_column(&mut self.sensor, rows)?;
        fit_column(&mut self.controller, rows)?;
        fit_column(&mut self.motion, rows)?;
        fit_column(&mut self.other, rows)
    }

    /// The bytes its room takes.
    #[must_use]
    pub fn allocated_bytes(&self) -> u64 {
        let bytes = self
            .uptake
            .capacity()
            .saturating_mul(std::mem::size_of::<(f64, f64)>())
            .saturating_add(
                self.maintenance
                    .capacity()
                    .saturating_mul(std::mem::size_of::<f64>()),
            )
            .saturating_add(
                self.sensor
                    .capacity()
                    .saturating_mul(std::mem::size_of::<f64>()),
            )
            .saturating_add(
                self.controller
                    .capacity()
                    .saturating_mul(std::mem::size_of::<f64>()),
            )
            .saturating_add(
                self.motion
                    .capacity()
                    .saturating_mul(std::mem::size_of::<f64>()),
            )
            .saturating_add(
                self.other
                    .capacity()
                    .saturating_mul(std::mem::size_of::<Logged>()),
            );
        u64::try_from(bytes).unwrap_or(u64::MAX)
    }

    /// How many flows and transfers it holds.
    #[must_use]
    pub const fn len(&self) -> usize {
        self.len
    }

    /// Whether it holds none.
    #[must_use]
    pub const fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// Forget what it holds, keeping its room.
    pub fn clear(&mut self) {
        self.uptake.clear();
        self.maintenance.clear();
        self.sensor.clear();
        self.controller.clear();
        self.motion.clear();
        self.other.clear();
        self.len = 0;
        self.has_mixed_uptake_loss = false;
    }

    #[cold]
    #[inline(never)]
    fn spill_uptake_to_other(&mut self) {
        if !self.has_mixed_uptake_loss {
            self.has_mixed_uptake_loss = true;
            if !self.uptake.is_empty() {
                self.other.reserve(self.uptake.len());
                for (d, c) in self.uptake.drain(..) {
                    self.other.push(Logged::Transfer(Transfer::Uptake, d, c));
                }
            }
        }
    }

    /// Record everything it holds into `ledger`, in order, and empty it.
    ///
    /// # Errors
    /// As [`TickLedger::record`] and [`TickLedger::transfer`]; the log
    /// accepted only what they accept, so neither refuses. The log is
    /// emptied either way.
    pub fn replay(&mut self, ledger: &mut TickLedger) -> Result<(), CoreError> {
        // Every entry already passed `energy()` / `transfer_terms()` on
        // insertion into this opaque log (folding `-0.0` to `+0.0`), so
        // replaying directly into `ledger`'s independent compensated sums
        // stays 0-ULP bit-identical to `TickLedger::record` / `transfer`.
        for &(debited, credited) in &self.uptake {
            let loss = debited - credited;
            ledger.debited[Transfer::Uptake.index()].add(debited);
            ledger.credited[Transfer::Uptake.index()].add(credited);
            if loss != 0.0 {
                ledger.flows[Flow::UptakeInefficiency.index()].add(loss);
            }
        }
        for &amount in &self.maintenance {
            ledger.flows[Flow::Maintenance.index()].add(amount);
        }
        for &amount in &self.sensor {
            ledger.flows[Flow::SensorCost.index()].add(amount);
        }
        for &amount in &self.controller {
            ledger.flows[Flow::ControllerCost.index()].add(amount);
        }
        for &amount in &self.motion {
            ledger.flows[Flow::MotionCost.index()].add(amount);
        }
        for &entry in &self.other {
            match entry {
                Logged::Flow(flow, amount) => {
                    if amount != 0.0 {
                        ledger.flows[flow.index()].add(amount);
                    }
                }
                Logged::Transfer(transfer, debited, credited) => {
                    if debited != 0.0 || credited != 0.0 {
                        let loss = debited - credited;
                        ledger.debited[transfer.index()].add(debited);
                        ledger.credited[transfer.index()].add(credited);
                        if loss != 0.0 {
                            ledger.flows[transfer.loss().index()].add(loss);
                        }
                    }
                }
            }
        }
        self.clear();
        Ok(())
    }

    /// Move every logged entry from `other` onto the end of `self`, preserving
    /// order.
    ///
    /// # Errors
    /// [`CoreError::AllocationFailed`] if `self` cannot reserve room for `other`.
    pub fn append(&mut self, other: &mut Self) -> Result<(), CoreError> {
        if other.is_empty() {
            return Ok(());
        }
        let mixed = self.has_mixed_uptake_loss || other.has_mixed_uptake_loss;
        // Reserve every destination column up front before mutating either log
        // so an allocation failure leaves both `self` and `other` unchanged.
        if mixed {
            let extra_other = self
                .uptake
                .len()
                .saturating_add(other.uptake.len())
                .saturating_add(other.other.len());
            reserve_column(&mut self.other, extra_other)?;
        } else {
            reserve_column(&mut self.uptake, other.uptake.len())?;
            reserve_column(&mut self.other, other.other.len())?;
        }
        reserve_column(&mut self.maintenance, other.maintenance.len())?;
        reserve_column(&mut self.sensor, other.sensor.len())?;
        reserve_column(&mut self.controller, other.controller.len())?;
        reserve_column(&mut self.motion, other.motion.len())?;

        self.maintenance.append(&mut other.maintenance);
        self.sensor.append(&mut other.sensor);
        self.controller.append(&mut other.controller);
        self.motion.append(&mut other.motion);
        if mixed {
            if !self.has_mixed_uptake_loss {
                self.spill_uptake_to_other();
            }
            for (d, c) in other.uptake.drain(..) {
                self.other.push(Logged::Transfer(Transfer::Uptake, d, c));
            }
            self.other.append(&mut other.other);
            self.has_mixed_uptake_loss = true;
        } else {
            self.uptake.append(&mut other.uptake);
            self.other.append(&mut other.other);
        }
        self.len = self.len.saturating_add(other.len);
        other.len = 0;
        other.has_mixed_uptake_loss = false;
        Ok(())
    }

    /// Record one organism's Stages 1–3 settlement flows (uptake transfer,
    /// toxicity, basal/sensor/controller maintenance, and motion cost) in exact
    /// stage order with a single validation check.
    ///
    /// Bit-identical (same logged sequence, same `-0.0` folding, and same error
    /// order) to calling `UptakeSettlement::record`,
    /// `MaintenanceSettlement::record`, and `Flow::MotionCost` sequentially.
    ///
    /// # Errors
    /// As [`Ledger::transfer`] and [`Ledger::record`], in exact stage order.
    #[expect(
        clippy::too_many_arguments,
        reason = "batched per-organism Stages 1-3 settlement terms in exact stage order"
    )]
    #[inline(always)]
    pub fn record_stage123_flows(
        &mut self,
        uptake_absorbed: f64,
        uptake_gain: f64,
        toxicity_paid: f64,
        maintenance_basal: f64,
        maintenance_sensor: f64,
        maintenance_controller: f64,
        motion_paid: f64,
    ) -> Result<(), CoreError> {
        // Fast bit-order check: an IEEE-754 `f64` has `to_bits() < INF_BITS`
        // iff it is finite and `>= +0.0` (strictly rejecting `-0.0`, all
        // negatives, `±Inf`, and `NaN` in one unsigned max). Any `-0.0` or
        // invalid input falls through to `record_stage123_flows_slow`, which
        // handles `-0.0` folding and exact stage-order errors identically.
        let max_bits = uptake_absorbed
            .to_bits()
            .max(uptake_gain.to_bits())
            .max(toxicity_paid.to_bits())
            .max(maintenance_basal.to_bits())
            .max(maintenance_sensor.to_bits())
            .max(maintenance_controller.to_bits())
            .max(motion_paid.to_bits());
        if max_bits >= f64::INFINITY.to_bits() || uptake_gain > uptake_absorbed {
            return self.record_stage123_flows_slow(
                uptake_absorbed,
                uptake_gain,
                toxicity_paid,
                maintenance_basal,
                maintenance_sensor,
                maintenance_controller,
                motion_paid,
            );
        }

        // Every argument is finite and `>= +0.0` (never `-0.0`), and
        // `0.0 <= uptake_gain <= uptake_absorbed`, so `uptake_absorbed != 0.0`
        // iff `has_uptake`, and no `+ 0.0` sign folding is needed.
        let mut added = 0_usize;
        if uptake_absorbed != 0.0 {
            if !self.has_mixed_uptake_loss {
                self.uptake.push((uptake_absorbed, uptake_gain));
            } else {
                self.other.push(Logged::Transfer(
                    Transfer::Uptake,
                    uptake_absorbed,
                    uptake_gain,
                ));
            }
            added += 1;
        }
        if toxicity_paid != 0.0 {
            self.other.push(Logged::Flow(Flow::Toxicity, toxicity_paid));
            added += 1;
        }
        if maintenance_basal != 0.0 {
            self.maintenance.push(maintenance_basal);
            added += 1;
        }
        if maintenance_sensor != 0.0 {
            self.sensor.push(maintenance_sensor);
            added += 1;
        }
        if maintenance_controller != 0.0 {
            self.controller.push(maintenance_controller);
            added += 1;
        }
        if motion_paid != 0.0 {
            self.motion.push(motion_paid);
            added += 1;
        }
        self.len += added;
        Ok(())
    }

    #[cold]
    #[inline(never)]
    #[expect(
        clippy::too_many_arguments,
        reason = "cold sequential fallback preserving exact error priority and partial log state"
    )]
    fn record_stage123_flows_slow(
        &mut self,
        uptake_absorbed: f64,
        uptake_gain: f64,
        toxicity_paid: f64,
        maintenance_basal: f64,
        maintenance_sensor: f64,
        maintenance_controller: f64,
        motion_paid: f64,
    ) -> Result<(), CoreError> {
        if uptake_absorbed != 0.0 || uptake_gain != 0.0 {
            self.transfer(Transfer::Uptake, uptake_absorbed, uptake_gain)?;
        }
        if toxicity_paid != 0.0 {
            self.record(Flow::Toxicity, toxicity_paid)?;
        }
        if maintenance_basal > 0.0 {
            self.record(Flow::Maintenance, maintenance_basal)?;
        }
        if maintenance_sensor > 0.0 {
            self.record(Flow::SensorCost, maintenance_sensor)?;
        }
        if maintenance_controller > 0.0 {
            self.record(Flow::ControllerCost, maintenance_controller)?;
        }
        if motion_paid != 0.0 {
            self.record(Flow::MotionCost, motion_paid)?;
        }
        Ok(())
    }
}

impl Ledger for LedgerLog {
    #[inline]
    fn record(&mut self, flow: Flow, amount: f64) -> Result<(), CoreError> {
        let amount = energy(flow.name(), amount)?;
        if amount != 0.0 {
            match flow {
                Flow::Maintenance => self.maintenance.push(amount),
                Flow::SensorCost => self.sensor.push(amount),
                Flow::ControllerCost => self.controller.push(amount),
                Flow::MotionCost => self.motion.push(amount),
                Flow::UptakeInefficiency => {
                    self.spill_uptake_to_other();
                    self.other.push(Logged::Flow(flow, amount));
                }
                _ => self.other.push(Logged::Flow(flow, amount)),
            }
        }
        self.len += 1;
        Ok(())
    }

    #[inline]
    fn transfer(
        &mut self,
        transfer: Transfer,
        debited: f64,
        credited: f64,
    ) -> Result<f64, CoreError> {
        let (debited, credited) = transfer_terms(transfer, debited, credited)?;
        if debited != 0.0 || credited != 0.0 {
            match transfer {
                Transfer::Uptake => {
                    if !self.has_mixed_uptake_loss {
                        self.uptake.push((debited, credited));
                    } else {
                        self.other
                            .push(Logged::Transfer(transfer, debited, credited));
                    }
                }
                Transfer::MetabolicByproduct => {
                    self.spill_uptake_to_other();
                    self.other
                        .push(Logged::Transfer(transfer, debited, credited));
                }
                _ => {
                    self.other
                        .push(Logged::Transfer(transfer, debited, credited));
                }
            }
        }
        self.len += 1;
        Ok(debited - credited)
    }
}

/// A closed tick. Only [`TickLedger::close`] makes one, so a closure
/// always passed its per-tick check.
#[derive(Debug, Clone, PartialEq)]
pub struct TickClosure {
    tick: Tick,
    opening: Holdings,
    closing: Holdings,
    budget: ResidualBudget,
    flows: [f64; FLOW_KINDS],
    debited: [f64; TRANSFER_KINDS],
    credited: [f64; TRANSFER_KINDS],
    injected: f64,
    removed: f64,
    dissipated: f64,
    moved: f64,
    turnover: f64,
    residual: f64,
    scale: f64,
    allowance: f64,
}

impl TickClosure {
    /// The tick.
    #[must_use]
    pub const fn tick(&self) -> Tick {
        self.tick
    }

    /// Measured holdings when the tick opened.
    #[must_use]
    pub const fn opening(&self) -> Holdings {
        self.opening
    }

    /// Measured holdings when the tick closed.
    #[must_use]
    pub const fn closing(&self) -> Holdings {
        self.closing
    }

    /// The budget the residual was checked against.
    #[must_use]
    pub const fn budget(&self) -> ResidualBudget {
        self.budget
    }

    /// The total recorded for `flow`, including transfer losses charged to
    /// it.
    #[must_use]
    pub const fn flow(&self, flow: Flow) -> f64 {
        self.flows[flow.index()]
    }

    /// The total debited by `transfer`.
    #[must_use]
    pub const fn debited(&self, transfer: Transfer) -> f64 {
        self.debited[transfer.index()]
    }

    /// The total credited by `transfer`.
    #[must_use]
    pub const fn credited(&self, transfer: Transfer) -> f64 {
        self.credited[transfer.index()]
    }

    /// `I`.
    #[must_use]
    pub const fn injected(&self) -> f64 {
        self.injected
    }

    /// `O`.
    #[must_use]
    pub const fn removed(&self) -> f64 {
        self.removed
    }

    /// `D`, including every transfer loss.
    #[must_use]
    pub const fn dissipated(&self) -> f64 {
        self.dissipated
    }

    /// Energy moved between holdings without loss: the sum of transfer
    /// credits.
    #[must_use]
    pub const fn moved(&self) -> f64 {
        self.moved
    }

    /// `I + O + D + moved`: every joule that changed hands once.
    #[must_use]
    pub const fn turnover(&self) -> f64 {
        self.turnover
    }

    /// `ε = (𝓔_close − 𝓔_open) − (I − O − D)`.
    #[must_use]
    pub const fn residual(&self) -> f64 {
        self.residual
    }

    /// The opening energy plus turnover that the allowance scales with.
    #[must_use]
    pub const fn scale(&self) -> f64 {
        self.scale
    }

    /// The largest `|ε|` the budget allowed this tick.
    #[must_use]
    pub const fn allowance(&self) -> f64 {
        self.allowance
    }
}

/// Everything an [`EnergyLedger`] carries between ticks: its holdings,
/// tick count and every running sum, bit for bit. Each tick's
/// [`LedgerReport`] and INV-03 check read all of it.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LedgerState {
    /// The holdings the run started at.
    pub initial: Holdings,
    /// The last committed closing holdings.
    pub last: Holdings,
    /// The next tick the ledger accepts; `None` before the first.
    pub next_tick: Option<Tick>,
    /// Committed ticks.
    pub ticks: u64,
    /// Energy injected.
    pub injected: CompensatedSum,
    /// Energy removed.
    pub removed: CompensatedSum,
    /// Energy dissipated.
    pub dissipated: CompensatedSum,
    /// Energy turned over.
    pub turnover: CompensatedSum,
    /// The cumulative residual `Σ ε`.
    pub residual: CompensatedSum,
    /// The largest single-tick `|ε|`.
    pub largest_tick_residual: f64,
    /// The residual drift fit: count, mean x, mean y, co-moment and x
    /// moment.
    pub drift: [f64; 5],
}

/// The run ledger: every committed tick, in order, with no gaps between
/// them.
#[derive(Debug, Clone)]
pub struct EnergyLedger {
    budget: ResidualBudget,
    initial: Holdings,
    last: Holdings,
    next_tick: Option<Tick>,
    ticks: u64,
    injected: CompensatedSum,
    removed: CompensatedSum,
    dissipated: CompensatedSum,
    turnover: CompensatedSum,
    residual: CompensatedSum,
    largest_tick_residual: f64,
    drift: DriftFit,
}

impl EnergyLedger {
    /// A run that starts at the measured `initial` holdings and is checked
    /// against `budget`.
    #[must_use]
    pub fn new(initial: Holdings, budget: ResidualBudget) -> Self {
        Self {
            budget,
            initial,
            last: initial,
            next_tick: None,
            ticks: 0,
            injected: CompensatedSum::ZERO,
            removed: CompensatedSum::ZERO,
            dissipated: CompensatedSum::ZERO,
            turnover: CompensatedSum::ZERO,
            residual: CompensatedSum::ZERO,
            largest_tick_residual: 0.0,
            drift: DriftFit::default(),
        }
    }

    /// The run's budget.
    #[must_use]
    pub const fn budget(&self) -> ResidualBudget {
        self.budget
    }

    /// Everything the ledger carries between ticks, for checkpoints.
    #[must_use]
    pub const fn state(&self) -> LedgerState {
        LedgerState {
            initial: self.initial,
            last: self.last,
            next_tick: self.next_tick,
            ticks: self.ticks,
            injected: self.injected,
            removed: self.removed,
            dissipated: self.dissipated,
            turnover: self.turnover,
            residual: self.residual,
            largest_tick_residual: self.largest_tick_residual,
            drift: [
                self.drift.count,
                self.drift.mean_x,
                self.drift.mean_y,
                self.drift.co_moment,
                self.drift.x_moment,
            ],
        }
    }

    /// The ledger [`EnergyLedger::state`] gave `state`, checked against
    /// `budget`.
    ///
    /// # Errors
    /// [`CoreError::IncompatibleCheckpoint`] for a nonfinite value, a tick
    /// count that disagrees with the next tick, or a cumulative residual
    /// beyond the budget's allowance (INV-03).
    pub fn restore(state: LedgerState, budget: ResidualBudget) -> Result<Self, CoreError> {
        let sums = [
            state.injected,
            state.removed,
            state.dissipated,
            state.turnover,
            state.residual,
        ];
        let finite = sums
            .iter()
            .flat_map(CompensatedSum::parts)
            .chain(sums.iter().map(CompensatedSum::value))
            .chain(state.drift)
            .chain([
                state.initial.total(),
                state.last.total(),
                state.largest_tick_residual,
            ])
            .all(f64::is_finite);
        if !finite {
            return Err(CoreError::IncompatibleCheckpoint {
                reason: "ledger state holds a nonfinite value".into(),
            });
        }
        let [count, mean_x, mean_y, co_moment, x_moment] = state.drift;
        let nonnegative = [
            state.injected.value(),
            state.removed.value(),
            state.dissipated.value(),
            state.turnover.value(),
            state.largest_tick_residual,
            count,
            x_moment,
        ]
        .into_iter()
        .all(|value| value >= 0.0);
        if !nonnegative {
            return Err(CoreError::IncompatibleCheckpoint {
                reason: "ledger state holds a negative magnitude".into(),
            });
        }
        if (state.ticks == 0) != state.next_tick.is_none() {
            return Err(CoreError::IncompatibleCheckpoint {
                reason: format!(
                    "ledger counts {} ticks but its next tick is {:?}",
                    state.ticks, state.next_tick
                ),
            });
        }
        let ledger = Self {
            budget,
            initial: state.initial,
            last: state.last,
            next_tick: state.next_tick,
            ticks: state.ticks,
            injected: state.injected,
            removed: state.removed,
            dissipated: state.dissipated,
            turnover: state.turnover,
            residual: state.residual,
            largest_tick_residual: state.largest_tick_residual,
            drift: DriftFit {
                count,
                mean_x,
                mean_y,
                co_moment,
                x_moment,
            },
        };
        let report = ledger.report();
        let scale = report.initial + report.turnover;
        if !report.residual.is_finite()
            || !report.allowance.is_finite()
            || !scale.is_finite()
            || report.residual.abs() > report.allowance
        {
            return Err(CoreError::IncompatibleCheckpoint {
                reason: format!(
                    "ledger residual {:e} exceeds the allowance {:e} (INV-03)",
                    report.residual, report.allowance
                ),
            });
        }
        Ok(ledger)
    }

    /// The holdings the next tick must open at.
    #[must_use]
    pub const fn holdings(&self) -> Holdings {
        self.last
    }

    /// Open `tick` at the measured `opening` holdings.
    ///
    /// # Errors
    /// [`CoreError::StateConflict`] when `tick` is not the next tick, or
    /// `opening` differs from the last committed closing holdings in any
    /// bit: energy changed between ticks without a recorded flow.
    pub fn open(&self, tick: Tick, opening: Holdings) -> Result<TickLedger, CoreError> {
        self.continues(tick, opening)?;
        Ok(TickLedger::open(tick, opening, self.budget))
    }

    /// Commit a closed tick.
    ///
    /// # Errors
    /// - [`CoreError::StateConflict`] as for [`EnergyLedger::open`], or when
    ///   the closure was checked against a different budget.
    /// - [`CoreError::NumericalInvalid`] when the cumulative residual
    ///   exceeds the cumulative allowance (INV-03). Nothing is committed.
    pub fn commit(&mut self, closure: &TickClosure) -> Result<LedgerReport, CoreError> {
        self.continues(closure.tick, closure.opening)?;
        if closure.budget != self.budget {
            return Err(CoreError::StateConflict {
                operation: "energy ledger commit",
                detail: format!(
                    "tick {} was checked against {:?}, not the run's {:?}",
                    closure.tick.get(),
                    closure.budget,
                    self.budget
                ),
            });
        }
        let mut next = self.clone();
        next.injected.add(closure.injected);
        next.removed.add(closure.removed);
        next.dissipated.add(closure.dissipated);
        next.turnover.add(closure.turnover);
        next.residual.add(closure.residual);
        next.largest_tick_residual = next.largest_tick_residual.max(closure.residual.abs());
        next.ticks = self.ticks.checked_add(1).ok_or(CoreError::Overflow {
            quantity: "ledger tick count",
        })?;
        // Ticks counted since the run began; exact below 2^53.
        next.drift.add(next.ticks as f64, next.residual.value());
        next.last = closure.closing;
        next.next_tick = Some(closure.tick.next()?);
        let report = next.report();
        let scale = report.initial + report.turnover;
        if !report.residual.is_finite()
            || !report.allowance.is_finite()
            || !scale.is_finite()
            || report.residual.abs() > report.allowance
        {
            return Err(CoreError::NumericalInvalid {
                quantity: "cumulative energy ledger residual (INV-03)",
                detail: format!(
                    "after tick {}: Σε = {:e} exceeds the allowance {:e} (initial energy plus turnover {:e}; budget {:?})",
                    closure.tick.get(),
                    report.residual,
                    report.allowance,
                    report.initial + report.turnover,
                    self.budget
                ),
            });
        }
        *self = next;
        Ok(report)
    }

    /// The cumulative report.
    #[must_use]
    pub fn report(&self) -> LedgerReport {
        let initial = self.initial.total();
        let current = self.last.total();
        let turnover = self.turnover.value();
        let residual = self.residual.value();
        let magnitude = residual.abs();
        let ratio = |denominator: f64| (denominator > 0.0).then(|| magnitude / denominator);
        LedgerReport {
            ticks: self.ticks,
            initial,
            current,
            injected: self.injected.value(),
            removed: self.removed.value(),
            dissipated: self.dissipated.value(),
            turnover,
            residual,
            normalized: ratio(initial + turnover),
            versus_initial: ratio(initial),
            versus_current: ratio(current),
            largest_tick_residual: self.largest_tick_residual,
            drift_per_tick: self.drift.slope(),
            allowance: self.budget.cumulative_allowance(initial + turnover),
        }
    }

    fn continues(&self, tick: Tick, opening: Holdings) -> Result<(), CoreError> {
        if let Some(expected) = self.next_tick
            && tick != expected
        {
            return Err(CoreError::StateConflict {
                operation: "energy ledger tick",
                detail: format!(
                    "tick {} offered where tick {} is next",
                    tick.get(),
                    expected.get()
                ),
            });
        }
        if !opening.same(&self.last) {
            return Err(CoreError::StateConflict {
                operation: "energy ledger tick",
                detail: format!(
                    "tick {} opens at {:?} but the ledger closed at {:?}; energy changed without a recorded flow",
                    tick.get(),
                    opening,
                    self.last
                ),
            });
        }
        Ok(())
    }
}

/// The run ledger's cumulative report (§21.4).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LedgerReport {
    /// Committed ticks.
    pub ticks: u64,
    /// `𝓔` at the start of the run.
    pub initial: f64,
    /// `𝓔` after the last committed tick.
    pub current: f64,
    /// Cumulative `I`.
    pub injected: f64,
    /// Cumulative `O`.
    pub removed: f64,
    /// Cumulative `D`.
    pub dissipated: f64,
    /// Cumulative turnover.
    pub turnover: f64,
    /// Cumulative `Σ ε`.
    pub residual: f64,
    /// `|Σ ε| / (𝓔_initial + turnover)`, the gated measure. `None` when
    /// the denominator is zero.
    pub normalized: Option<f64>,
    /// `|Σ ε| / 𝓔_initial`. A large recycled turnover cannot hide a
    /// residual from this one.
    pub versus_initial: Option<f64>,
    /// `|Σ ε| / 𝓔_current`.
    pub versus_current: Option<f64>,
    /// The largest `|ε|` of any single tick.
    pub largest_tick_residual: f64,
    /// Least-squares slope of `Σ ε` against committed ticks, in energy per
    /// tick. `None` before two ticks.
    pub drift_per_tick: Option<f64>,
    /// The largest `|Σ ε|` the budget allows now.
    pub allowance: f64,
}

/// Online least-squares slope (Welford's co-moment form).
#[derive(Debug, Clone, Copy, Default)]
struct DriftFit {
    count: f64,
    mean_x: f64,
    mean_y: f64,
    co_moment: f64,
    x_moment: f64,
}

impl DriftFit {
    fn add(&mut self, x: f64, y: f64) {
        self.count += 1.0;
        let dx = x - self.mean_x;
        self.mean_x += dx / self.count;
        self.mean_y += (y - self.mean_y) / self.count;
        self.co_moment += dx * (y - self.mean_y);
        self.x_moment += dx * (x - self.mean_x);
    }

    fn slope(&self) -> Option<f64> {
        (self.x_moment > 0.0).then(|| self.co_moment / self.x_moment)
    }
}

/// What a payment asked for and what it got (§8.2: requested and paid
/// costs are distinct telemetry values).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Payment {
    /// The amount asked for.
    pub requested: f64,
    /// The amount actually paid.
    pub paid: f64,
}

impl Payment {
    /// `requested − paid`: the unpaid part, which is never dissipated.
    #[must_use]
    pub fn shortfall(&self) -> f64 {
        self.requested - self.paid
    }

    /// Whether the whole request was paid.
    #[must_use]
    pub fn is_full(&self) -> bool {
        self.paid == self.requested
    }
}

/// One organism's spendable energy within a tick (INV-05).
///
/// The remaining balance is rounded down after every credit and payment, so
/// in exact arithmetic `Σ paid ≤ available + Σ credited`: no energy is
/// spent twice. Rounding down can lose at most one ulp of the balance per
/// operation, which the ledger sees as a negative residual. Once a payment
/// takes the balance to zero the budget is exhausted for good: later
/// payments get nothing and credits are refused, because an exhausted
/// organism dies and cannot absorb energy (§8.2).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct EnergyBudget {
    remaining: f64,
    exhausted: bool,
}

impl EnergyBudget {
    /// A budget holding `available` energy. A budget of zero starts
    /// exhausted.
    ///
    /// # Errors
    /// [`CoreError::NumericalInvalid`] unless `available` is finite and
    /// nonnegative.
    #[inline]
    pub fn new(available: f64) -> Result<Self, CoreError> {
        let remaining = energy("energy budget", available)?;
        Ok(Self {
            remaining,
            exhausted: remaining == 0.0,
        })
    }

    /// The balance.
    #[inline]
    #[must_use]
    pub const fn remaining(&self) -> f64 {
        self.remaining
    }

    /// Whether a payment has taken the balance to zero.
    #[inline]
    #[must_use]
    pub const fn is_exhausted(&self) -> bool {
        self.exhausted
    }

    /// Add `amount`, such as an uptake gain.
    ///
    /// # Errors
    /// - [`CoreError::NumericalInvalid`] unless `amount` is finite and
    ///   nonnegative.
    /// - [`CoreError::StateConflict`] when the budget is exhausted.
    #[inline]
    pub fn credit(&mut self, amount: f64) -> Result<(), CoreError> {
        let amount = energy("energy credit", amount)?;
        if self.exhausted {
            return Err(exhausted_budget_error(
                "energy credit",
                "the budget is exhausted; a dead organism cannot absorb energy",
            ));
        }
        let remaining = add_down(self.remaining, amount);
        if !remaining.is_finite() {
            return Err(credit_overflow_error(self.remaining, amount));
        }
        self.remaining = remaining;
        Ok(())
    }

    /// Pay as much of `requested` as the balance allows.
    ///
    /// # Errors
    /// [`CoreError::NumericalInvalid`] unless `requested` is finite and
    /// nonnegative.
    #[inline]
    pub fn pay(&mut self, requested: f64) -> Result<Payment, CoreError> {
        let requested = energy("energy payment", requested)?;
        let paid = requested.min(self.remaining);
        self.remaining = if paid == self.remaining {
            0.0
        } else {
            sub_down(self.remaining, paid)
        };
        if self.remaining == 0.0 && paid > 0.0 {
            self.exhausted = true;
        }
        Ok(Payment { requested, paid })
    }

    /// Pay all of `amount` if the balance covers it, otherwise nothing.
    /// Returns whether it was paid.
    ///
    /// # Errors
    /// [`CoreError::NumericalInvalid`] unless `amount` is finite and
    /// nonnegative.
    #[inline]
    pub fn spend(&mut self, amount: f64) -> Result<bool, CoreError> {
        let amount = energy("energy payment", amount)?;
        if amount > self.remaining {
            return Ok(false);
        }
        self.pay(amount)?;
        Ok(true)
    }

    /// Keep exactly `kept` and pay out the rest, as a parent does when it
    /// endows a child (§7.4). The balance becomes `kept` bit for bit; the
    /// returned payment is `remaining − kept` rounded to nearest, which is
    /// telemetry: the ledger is told what moved by the transaction that
    /// computed `kept`. Keeping zero exhausts the budget.
    ///
    /// # Errors
    /// - [`CoreError::NumericalInvalid`] unless `kept` is finite,
    ///   nonnegative and at most the balance.
    /// - [`CoreError::StateConflict`] when the budget is exhausted.
    #[inline]
    pub fn retain(&mut self, kept: f64) -> Result<Payment, CoreError> {
        let kept = energy("retained energy", kept)?;
        if self.exhausted {
            return Err(exhausted_budget_error(
                "retain energy",
                "the budget is exhausted; a dead organism cannot reproduce",
            ));
        }
        if kept > self.remaining {
            return Err(retain_exceeds_balance_error(kept, self.remaining));
        }
        let paid = self.remaining - kept;
        self.remaining = kept;
        if kept == 0.0 && paid > 0.0 {
            self.exhausted = true;
        }
        Ok(Payment {
            requested: paid,
            paid,
        })
    }
}

#[cold]
#[inline(never)]
fn invalid_energy_error(quantity: &'static str, value: f64) -> CoreError {
    CoreError::NumericalInvalid {
        quantity,
        detail: format!("{value} is not a finite nonnegative energy"),
    }
}

#[cold]
#[inline(never)]
fn exhausted_budget_error(operation: &'static str, detail: &'static str) -> CoreError {
    CoreError::StateConflict {
        operation,
        detail: detail.into(),
    }
}

#[cold]
#[inline(never)]
fn credit_overflow_error(remaining: f64, amount: f64) -> CoreError {
    CoreError::NumericalInvalid {
        quantity: "energy credit",
        detail: format!("{remaining} + {amount} overflows"),
    }
}

#[cold]
#[inline(never)]
fn retain_exceeds_balance_error(kept: f64, remaining: f64) -> CoreError {
    CoreError::NumericalInvalid {
        quantity: "retained energy",
        detail: format!("{kept} exceeds the balance {remaining}"),
    }
}

#[cold]
#[inline(never)]
fn transfer_creates_energy_error(quantity: &'static str, credited: f64, debited: f64) -> CoreError {
    CoreError::NumericalInvalid {
        quantity,
        detail: format!(
            "credits {credited} but debits only {debited}; an internal transfer cannot create energy"
        ),
    }
}

/// `value` as a finite nonnegative energy, with `-0.0` folded to `0.0`.
#[inline]
fn energy(quantity: &'static str, value: f64) -> Result<f64, CoreError> {
    fold_nonneg_finite(value).ok_or_else(|| invalid_energy_error(quantity, value))
}

/// A transfer's `debited` and `credited` amounts, if both are finite and
/// nonnegative and it credits no more than it debits.
#[inline]
fn transfer_terms(
    transfer: Transfer,
    debited: f64,
    credited: f64,
) -> Result<(f64, f64), CoreError> {
    let debited = energy(transfer.name(), debited)?;
    let credited = energy(transfer.name(), credited)?;
    if credited > debited {
        return Err(transfer_creates_energy_error(
            transfer.name(),
            credited,
            debited,
        ));
    }
    Ok((debited, credited))
}

#[cfg(test)]
mod stage123_tests {
    use super::*;

    #[test]
    fn record_stage123_flows_matches_sequential_entries_and_errors() {
        let cases = [
            // All nonzero
            (1.25, 0.75, 0.1, 0.05, 0.02, 0.03, 0.04),
            // All zero (including -0.0)
            (-0.0, 0.0, -0.0, 0.0, -0.0, 0.0, -0.0),
            // Uptake with -0.0 gain (folded to +0.0) and zero toxicity/motion
            (2.0, -0.0, 0.0, 0.1, 0.0, 0.2, 0.0),
            // Sparse subsets
            (0.0, 0.0, 0.5, 0.0, 0.25, 0.0, 0.125),
            (0.5, 0.5, 0.0, 0.0, 0.0, 0.0, 0.01),
            // Invalid cases in every stage position
            (0.5, 1.0, 0.1, 0.1, 0.1, 0.1, 0.1),
            (f64::NAN, 0.0, 0.1, 0.1, 0.1, 0.1, 0.1),
            (1.0, 0.5, -0.1, 0.1, 0.1, 0.1, 0.1),
            (1.0, 0.5, 0.1, f64::INFINITY, 0.1, 0.1, 0.1),
            (1.0, 0.5, 0.1, 0.1, f64::INFINITY, 0.1, 0.1),
            (1.0, 0.5, 0.1, 0.1, 0.1, f64::INFINITY, 0.1),
            (1.0, 0.5, 0.1, 0.1, 0.1, 0.1, -0.01),
            // Negative / NaN maintenance terms are ignored by `> 0.0` just like `MaintenanceSettlement::record`
            (1.0, 0.5, 0.0, -0.1, f64::NAN, 0.0, 0.2),
        ];

        for (u_abs, u_gain, tox, basal, sensor, ctrl, motion) in cases {
            let mut batched = LedgerLog::new();
            let batched_res =
                batched.record_stage123_flows(u_abs, u_gain, tox, basal, sensor, ctrl, motion);

            let mut seq = LedgerLog::new();
            let seq_res =
                seq.record_stage123_flows_slow(u_abs, u_gain, tox, basal, sensor, ctrl, motion);

            assert_eq!(batched_res, seq_res);
            assert_eq!(batched.len(), seq.len());
            assert_eq!(batched.has_mixed_uptake_loss, seq.has_mixed_uptake_loss);
            assert_eq!(batched.uptake.len(), seq.uptake.len());
            for (&(bd, bc), &(sd, sc)) in batched.uptake.iter().zip(&seq.uptake) {
                assert_eq!(bd.to_bits(), sd.to_bits());
                assert_eq!(bc.to_bits(), sc.to_bits());
            }
            for (b_col, s_col) in [
                (&batched.maintenance, &seq.maintenance),
                (&batched.sensor, &seq.sensor),
                (&batched.controller, &seq.controller),
                (&batched.motion, &seq.motion),
            ] {
                assert_eq!(b_col.len(), s_col.len());
                for (b, s) in b_col.iter().zip(s_col) {
                    assert_eq!(b.to_bits(), s.to_bits());
                }
            }
            assert_eq!(batched.other.len(), seq.other.len());
            for (b, s) in batched.other.iter().zip(&seq.other) {
                match (*b, *s) {
                    (Logged::Flow(bf, ba), Logged::Flow(sf, sa)) => {
                        assert_eq!(bf, sf);
                        assert_eq!(ba.to_bits(), sa.to_bits());
                    }
                    (Logged::Transfer(bt, bd, bc), Logged::Transfer(st, sd, sc)) => {
                        assert_eq!(bt, st);
                        assert_eq!(bd.to_bits(), sd.to_bits());
                        assert_eq!(bc.to_bits(), sc.to_bits());
                    }
                    _ => panic!("entry kind mismatch: {b:?} vs {s:?}"),
                }
            }
        }
    }

    #[test]
    fn columnar_ledger_log_preserves_exact_order_across_mixed_uptake_and_append() {
        // Exercise every interleaving of Uptake, MetabolicByproduct, and direct
        // UptakeInefficiency alongside hot Stage 1-3 flows, append, and
        // multi-worker parallel replay.
        let mut direct = TickLedger::open(
            Tick::new(1),
            Holdings::new(100.0, 100.0).expect("holdings"),
            ResidualBudget::new(1.0, 1.0, 1.0).expect("budget"),
        );
        let mut logs = [
            LedgerLog::new(),
            LedgerLog::new(),
            LedgerLog::new(),
            LedgerLog::new(),
        ];
        logs[0].fit_stage123_rows(64).expect("fit_stage123_rows");
        assert_eq!(logs[0].allocated_bytes(), 64 * 72);

        let record_both = |log: &mut LedgerLog, direct: &mut TickLedger, step: usize| {
            let scale = 1.0 + (step as f64) * 1.0e-7;
            let u_d = 0.312_5 * scale + 1.0e-12 * (step as f64);
            let u_c = 0.25 * scale;
            log.record_stage123_flows(
                u_d,
                u_c,
                if step.is_multiple_of(3) {
                    0.01 * scale
                } else {
                    0.0
                },
                0.02 * scale,
                0.005 * scale,
                0.007 * scale,
                0.011 * scale,
            )
            .expect("stage123");
            direct.transfer(Transfer::Uptake, u_d, u_c).expect("u");
            if step.is_multiple_of(3) {
                direct.record(Flow::Toxicity, 0.01 * scale).expect("tox");
            }
            direct.record(Flow::Maintenance, 0.02 * scale).expect("m");
            direct.record(Flow::SensorCost, 0.005 * scale).expect("s");
            direct
                .record(Flow::ControllerCost, 0.007 * scale)
                .expect("c");
            direct.record(Flow::MotionCost, 0.011 * scale).expect("mot");

            if step.is_multiple_of(5) {
                let b_d = 0.04 * scale;
                let b_c = 0.015 * scale;
                log.transfer(Transfer::MetabolicByproduct, b_d, b_c)
                    .expect("byprod");
                direct
                    .transfer(Transfer::MetabolicByproduct, b_d, b_c)
                    .expect("byprod");
            }
            if step.is_multiple_of(7) {
                let ineff = 0.003 * scale;
                log.record(Flow::UptakeInefficiency, ineff).expect("ineff");
                direct
                    .record(Flow::UptakeInefficiency, ineff)
                    .expect("ineff");
            }
            if step.is_multiple_of(11) {
                log.transfer(Transfer::Emission, 0.02 * scale, 0.018 * scale)
                    .expect("em");
                direct
                    .transfer(Transfer::Emission, 0.02 * scale, 0.018 * scale)
                    .expect("em");
            }
        };

        // Log 0: pure V1 (never mixed); Log 1: mixed (Uptake then Byproduct);
        // Log 2: mixed first (Ineff before Uptake); Log 3: pure V1 appended onto Log 1.
        for step in 0..400 {
            let s = 1.0 + (step as f64) * 1.0e-6;
            logs[0]
                .record_stage123_flows(
                    0.3 * s,
                    0.2 * s,
                    0.0,
                    0.01 * s,
                    0.002 * s,
                    0.003 * s,
                    0.004 * s,
                )
                .expect("log0");
            direct
                .transfer(Transfer::Uptake, 0.3 * s, 0.2 * s)
                .expect("u0");
            direct.record(Flow::Maintenance, 0.01 * s).expect("m0");
            direct.record(Flow::SensorCost, 0.002 * s).expect("s0");
            direct.record(Flow::ControllerCost, 0.003 * s).expect("c0");
            direct.record(Flow::MotionCost, 0.004 * s).expect("mo0");
        }
        assert!(!logs[0].has_mixed_uptake_loss);

        for step in 0..500 {
            record_both(&mut logs[1], &mut direct, step);
        }
        assert!(logs[1].has_mixed_uptake_loss);

        logs[2]
            .record(Flow::UptakeInefficiency, 0.125)
            .expect("ineff first");
        direct
            .record(Flow::UptakeInefficiency, 0.125)
            .expect("ineff first");
        for step in 500..1000 {
            record_both(&mut logs[2], &mut direct, step);
        }

        for step in 1000..1500 {
            let s = 1.0 + (step as f64) * 1.0e-6;
            logs[3]
                .record_stage123_flows(
                    0.25 * s,
                    0.18 * s,
                    0.001 * s,
                    0.02 * s,
                    0.004 * s,
                    0.006 * s,
                    0.008 * s,
                )
                .expect("log3");
            direct
                .transfer(Transfer::Uptake, 0.25 * s, 0.18 * s)
                .expect("u3");
            direct.record(Flow::Toxicity, 0.001 * s).expect("t3");
            direct.record(Flow::Maintenance, 0.02 * s).expect("m3");
            direct.record(Flow::SensorCost, 0.004 * s).expect("s3");
            direct.record(Flow::ControllerCost, 0.006 * s).expect("c3");
            direct.record(Flow::MotionCost, 0.008 * s).expect("mo3");
        }
        // Append unmixed log 3 onto mixed log 2 to test mixed+unmixed append order.
        let [l0, l1, l2, l3] = &mut logs;
        l2.append(l3).expect("append unmixed onto mixed");
        assert!(l3.is_empty());

        let mut parallel = TickLedger::open(
            Tick::new(1),
            Holdings::new(100.0, 100.0).expect("holdings"),
            ResidualBudget::new(1.0, 1.0, 1.0).expect("budget"),
        );
        let mut refs: [&mut LedgerLog; 3] = [l0, l1, l2];
        parallel
            .replay_logs_on(&mut refs, 4)
            .expect("parallel replay");

        for flow in Flow::ALL {
            assert_eq!(
                parallel.flows[flow.index()].parts().map(f64::to_bits),
                direct.flows[flow.index()].parts().map(f64::to_bits),
                "flow {flow:?} mismatch"
            );
        }
        for transfer in Transfer::ALL {
            assert_eq!(
                parallel.debited[transfer.index()].parts().map(f64::to_bits),
                direct.debited[transfer.index()].parts().map(f64::to_bits),
                "debited {transfer:?} mismatch"
            );
            assert_eq!(
                parallel.credited[transfer.index()]
                    .parts()
                    .map(f64::to_bits),
                direct.credited[transfer.index()].parts().map(f64::to_bits),
                "credited {transfer:?} mismatch"
            );
        }
    }
}
