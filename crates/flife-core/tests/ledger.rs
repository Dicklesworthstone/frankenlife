//! FL-005 ledger evidence (plan §4.4, §8.2, §21.2 INV-03 and INV-05,
//! §21.4).
//!
//! The rounding-direction and no-double-spend properties are checked
//! against exact integer arithmetic: each test value is a dyadic rational
//! whose bits fit an `i128` scaled by `2^100`.

use flife_core::ledger::{
    CompensatedSum, FLOW_KINDS, LedgerState, TRANSFER_KINDS, add_down, sub_down,
};
use flife_core::{
    CoreError, EnergyBudget, EnergyLedger, Flow, FlowClass, Holdings, Ledger, LedgerLog,
    ResidualBudget, Tick, TickClosure, TickLedger, Transfer,
};

#[expect(
    clippy::expect_used,
    reason = "test helper: a failure here is a test failure"
)]
fn holdings(field: f64, organisms: f64) -> Holdings {
    Holdings::new(field, organisms).expect("holdings")
}

#[expect(
    clippy::expect_used,
    reason = "test helper: a failure here is a test failure"
)]
fn budget(absolute: f64, per_tick: f64, cumulative: f64) -> ResidualBudget {
    ResidualBudget::new(absolute, per_tick, cumulative).expect("budget")
}

/// `splitmix64`, a fixed generator for reproducible test values.
fn splitmix(seed: u64) -> impl FnMut() -> u64 {
    let mut state = seed;
    move || {
        state = state.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = state;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }
}

/// A random float `m × 2^(e − 52)` with a full 53-bit significand and
/// `e ∈ [low, high]`.
fn dyadic(next: &mut impl FnMut() -> u64, low: i32, high: i32) -> f64 {
    let significand = (next() >> 11) | (1 << 52);
    let span = u64::try_from(high - low + 1).unwrap_or(1);
    let exponent = low + i32::try_from(next() % span).unwrap_or(0);
    // `significand < 2^53` converts exactly; scaling by a power of two is exact.
    (significand as f64) * 2.0_f64.powi(exponent - 52)
}

const SCALE_BITS: i32 = 100;

/// `value × 2^100` as an exact integer.
fn exact(value: f64) -> i128 {
    let scaled = value * 2.0_f64.powi(SCALE_BITS);
    assert_eq!(
        scaled.fract(),
        0.0,
        "{value} has bits below 2^-{SCALE_BITS}"
    );
    assert!(scaled.abs() < 2.0_f64.powi(126), "{value} is too large");
    // Integral and below 2^126, so the conversion is exact.
    scaled as i128
}

#[test]
fn flows_have_one_class_and_transfers_charge_named_losses() {
    assert_eq!(FLOW_KINDS, 18);
    assert_eq!(TRANSFER_KINDS, 7);
    let mut names: Vec<&str> = Flow::ALL.iter().map(|flow| flow.name()).collect();
    names.extend(Transfer::ALL.iter().map(|transfer| transfer.name()));
    let count = names.len();
    names.sort_unstable();
    names.dedup();
    assert_eq!(names.len(), count, "names are unique");
    let injections: Vec<Flow> = Flow::ALL
        .into_iter()
        .filter(|flow| flow.class() == FlowClass::Injection)
        .collect();
    assert_eq!(
        injections,
        [
            Flow::SourcePower,
            Flow::InitialEndowment,
            Flow::CommandInjection
        ]
    );
    assert_eq!(Flow::CommandRemoval.class(), FlowClass::Removal);
    for transfer in Transfer::ALL {
        assert_eq!(transfer.loss().class(), FlowClass::Dissipation);
    }
    assert_eq!(Transfer::Uptake.loss(), Flow::UptakeInefficiency);
    assert_eq!(Transfer::Emission.loss(), Flow::EmissionLoss);
    assert_eq!(Transfer::ChildEndowment.loss(), Flow::ReproductionLoss);
    assert_eq!(Transfer::Recycling.loss(), Flow::UnrecycledDeath);
    assert_eq!(
        Transfer::MetabolicByproduct.loss(),
        Flow::UptakeInefficiency
    );
    assert_eq!(Transfer::Trophallaxis.loss(), Flow::TrophallaxisLoss);
    assert_eq!(Transfer::LyticRelease.loss(), Flow::Toxicity);
    assert_eq!(Flow::Remodeling.class(), FlowClass::Dissipation);
}

/// Appendix C.1's accounting: grants 4 and 6 with efficiencies 0.5 and
/// 0.25 dissipate exactly 6.5, and the ledger closes with `ε = 0`.
#[test]
fn c1_accounting_closes_exactly() {
    let mut tick = TickLedger::open(Tick::new(0), holdings(10.0, 2.0), ResidualBudget::EXACT);
    assert_eq!(
        tick.transfer(Transfer::Uptake, 4.0, 2.0).expect("uptake"),
        2.0
    );
    assert_eq!(
        tick.transfer(Transfer::Uptake, 6.0, 1.5).expect("uptake"),
        4.5
    );
    let closure = tick.close(holdings(0.0, 5.5)).expect("closes");
    assert_eq!(closure.residual(), 0.0);
    assert_eq!(closure.dissipated(), 6.5);
    assert_eq!(closure.flow(Flow::UptakeInefficiency), 6.5);
    assert_eq!(closure.debited(Transfer::Uptake), 10.0);
    assert_eq!(closure.credited(Transfer::Uptake), 3.5);
    assert_eq!(closure.moved(), 3.5);
    assert_eq!(closure.turnover(), 10.0);
    assert_eq!(closure.opening().total() - closure.closing().total(), 6.5);
    assert_eq!(closure.budget(), ResidualBudget::EXACT);
    assert_eq!(closure.allowance(), 0.0);
}

#[test]
fn transfers_cannot_create_energy() {
    let mut tick = TickLedger::open(Tick::new(3), holdings(1.0, 1.0), ResidualBudget::EXACT);
    for (debited, credited) in [
        (1.0, 1.0 + f64::EPSILON),
        (-1.0, 0.0),
        (1.0, -0.5),
        (f64::NAN, 0.0),
        (f64::INFINITY, 1.0),
    ] {
        assert!(
            matches!(
                tick.transfer(Transfer::Emission, debited, credited),
                Err(CoreError::NumericalInvalid { .. })
            ),
            "({debited}, {credited}) is refused"
        );
    }
    for amount in [-1.0e-300, f64::NAN, f64::NEG_INFINITY] {
        assert!(tick.record(Flow::Maintenance, amount).is_err());
    }
    assert_eq!(
        tick.transfer(Transfer::Recycling, 0.25, 0.25)
            .expect("lossless"),
        0.0
    );
    // Nothing refused was recorded: the unchanged world still closes
    // exactly, with only the lossless transfer in the turnover.
    let closure = tick.close(holdings(1.0, 1.0)).expect("closes");
    assert_eq!(closure.residual(), 0.0);
    assert_eq!(closure.dissipated(), 0.0);
    assert_eq!(closure.turnover(), 0.25);
    assert!(Holdings::new(-1.0, 0.0).is_err());
    assert!(Holdings::new(0.0, f64::NAN).is_err());
    assert_eq!(holdings(-0.0, 0.0).field().to_bits(), 0.0_f64.to_bits());
}

#[test]
fn residuals_outside_the_budget_are_errors() {
    let unrecorded = TickLedger::open(Tick::new(7), holdings(10.0, 0.0), ResidualBudget::EXACT);
    let error = unrecorded
        .close(holdings(10.0 + 1.0e-9, 0.0))
        .expect_err("energy appeared");
    assert!(matches!(
        error,
        CoreError::NumericalInvalid {
            quantity: "energy ledger residual (INV-03)",
            ..
        }
    ));
    assert!(error.to_string().contains("tick 7"));

    // A declared budget admits the same residual and records itself.
    let loose = budget(0.0, 1.0e-9, 1.0e-9);
    let mut tick = TickLedger::open(Tick::new(7), holdings(10.0, 0.0), loose);
    tick.record(Flow::Decay, 1.0).expect("decay");
    let closure = tick
        .close(holdings(9.0 + 1.0e-9, 0.0))
        .expect("inside the budget");
    assert!(closure.residual() > 0.0);
    assert_eq!(closure.scale(), 11.0);
    assert_eq!(closure.allowance(), 1.0e-9 * 11.0);
    assert_eq!(closure.budget(), loose);

    // An absolute floor admits a residual on an empty world.
    let floor = budget(1.0e-30, 0.0, 0.0);
    let empty = TickLedger::open(Tick::new(0), holdings(0.0, 0.0), floor);
    assert!(empty.close(holdings(1.0e-31, 0.0)).is_ok());
    for (absolute, relative) in [(-1.0, 0.0), (0.0, f64::NAN), (f64::INFINITY, 0.0)] {
        assert!(ResidualBudget::new(absolute, relative, relative).is_err());
    }
}

#[test]
fn ticks_must_open_where_the_last_one_closed() {
    let mut ledger = EnergyLedger::new(holdings(4.0, 2.0), ResidualBudget::EXACT);
    let mut first = ledger
        .open(Tick::new(10), holdings(4.0, 2.0))
        .expect("opens");
    first.transfer(Transfer::Uptake, 1.0, 0.5).expect("uptake");
    let closure = first.close(holdings(3.0, 2.5)).expect("closes");
    let report = ledger.commit(&closure).expect("commits");
    assert_eq!(report.ticks, 1);
    assert_eq!(report.dissipated, 0.5);
    assert_eq!(ledger.holdings(), holdings(3.0, 2.5));

    // Energy that changed between ticks, even by one ulp, is refused.
    let drifted = holdings(3.0, 2.5_f64.next_up());
    assert!(matches!(
        ledger.open(Tick::new(11), drifted),
        Err(CoreError::StateConflict { .. })
    ));
    // So is a skipped or repeated tick, and a closure replayed.
    for tick in [10, 12] {
        assert!(matches!(
            ledger.open(Tick::new(tick), holdings(3.0, 2.5)),
            Err(CoreError::StateConflict { .. })
        ));
    }
    assert!(matches!(
        ledger.commit(&closure),
        Err(CoreError::StateConflict { .. })
    ));
    // And a closure checked against another budget.
    let other = TickLedger::open(Tick::new(11), holdings(3.0, 2.5), budget(1.0, 0.0, 0.0))
        .close(holdings(3.0, 2.5))
        .expect("closes");
    assert!(matches!(
        ledger.commit(&other),
        Err(CoreError::StateConflict { .. })
    ));
    // None of the refusals changed the ledger.
    assert_eq!(ledger.report(), report);
    let next = ledger
        .open(Tick::new(11), holdings(3.0, 2.5))
        .expect("opens")
        .close(holdings(3.0, 2.5))
        .expect("closes");
    assert_eq!(ledger.commit(&next).expect("commits").ticks, 2);
}

#[test]
fn cumulative_residuals_are_gated_and_reported() {
    // Each tick gains a residual of exactly 2^-30 out of 1024: inside the
    // per-tick allowance, but the cumulative bound is tighter.
    let step = 2.0_f64.powi(-30);
    let budget = budget(0.0, 1.0e-9, 4.0e-11);
    let mut ledger = EnergyLedger::new(holdings(1024.0, 0.0), budget);
    let mut field = 1024.0;
    let mut committed = Vec::new();
    for tick in 0..64_u64 {
        let opening = holdings(field, 0.0);
        let mut ledger_tick = ledger.open(Tick::new(tick), opening).expect("opens");
        ledger_tick.record(Flow::SourcePower, 1.0).expect("source");
        ledger_tick.record(Flow::Decay, 1.0).expect("decay");
        let closing = holdings(field + step, 0.0);
        let closure = ledger_tick.close(closing).expect("per-tick check");
        assert_eq!(closure.residual(), step);
        match ledger.commit(&closure) {
            Ok(report) => {
                field += step;
                committed.push(report);
            }
            Err(error) => {
                assert!(matches!(
                    error,
                    CoreError::NumericalInvalid {
                        quantity: "cumulative energy ledger residual (INV-03)",
                        ..
                    }
                ));
                break;
            }
        }
    }
    let last = *committed.last().expect("some ticks commit");
    let ticks = last.ticks;
    assert!(ticks > 2 && ticks < 64, "the cumulative gate trips");
    assert_eq!(ledger.report(), last, "the refused tick is not committed");
    // Exact arithmetic: every term below is a small dyadic rational.
    let n = f64::from(u32::try_from(ticks).expect("small"));
    assert_eq!(last.residual, n * step);
    assert_eq!(last.injected, n);
    assert_eq!(last.dissipated, n);
    assert_eq!(last.turnover, 2.0 * n);
    assert_eq!(last.normalized, Some(n * step / (1024.0 + 2.0 * n)));
    assert_eq!(last.versus_initial, Some(n * step / 1024.0));
    assert_eq!(last.versus_current, Some(n * step / (1024.0 + n * step)));
    assert_eq!(last.largest_tick_residual, step);
    let drift = last.drift_per_tick.expect("two or more ticks");
    assert!((drift - step).abs() <= 1.0e-12 * step, "slope {drift}");
    assert!(committed[0].drift_per_tick.is_none());
}

#[test]
fn compensated_sums_keep_what_naive_sums_lose() {
    let values = [1.0e16, 1.0, -1.0e16, 3.0];
    let naive: f64 = values.iter().sum();
    let mut compensated = CompensatedSum::ZERO;
    for value in values {
        compensated.add(value);
    }
    assert_eq!(naive, 3.0);
    assert_eq!(compensated.value(), 4.0);
}

#[test]
fn rounding_down_never_exceeds_the_exact_result() {
    let mut next = splitmix(17);
    let mut stepped = 0;
    for _ in 0..20_000 {
        let a = dyadic(&mut next, -30, 10);
        let b = dyadic(&mut next, -30, 10);
        let sum = add_down(a, b);
        let truth = exact(a) + exact(b);
        assert!(exact(sum) <= truth, "{a} + {b} rounded up to {sum}");
        assert!(exact(sum.next_up()) > truth, "{a} + {b} is within one ulp");
        stepped += usize::from(sum != a + b);
        let (high, low) = if a >= b { (a, b) } else { (b, a) };
        let difference = sub_down(high, low);
        let truth = exact(high) - exact(low);
        assert!(difference >= 0.0);
        if difference > 0.0 {
            assert!(exact(difference) <= truth, "{high} − {low} rounded up");
        } else {
            // Test values are multiples of 2^-82, so a zero result means
            // the operands were equal.
            assert_eq!(truth, 0, "{high} − {low} rounded down to zero");
        }
    }
    assert!(
        stepped > 1_000,
        "rounding down actually happens ({stepped})"
    );
    assert_eq!(add_down(0.1, 0.2), (0.1_f64 + 0.2).next_down());
    assert_eq!(add_down(0.5, 0.25), 0.75);
}

#[test]
fn budgets_never_pay_more_than_they_hold() {
    let mut next = splitmix(29);
    for trial in 0..200 {
        let available = dyadic(&mut next, 0, 6);
        let mut budget = EnergyBudget::new(available).expect("budget");
        let mut held = exact(available);
        let mut paid_total = 0_i128;
        for step in 0..200 {
            if next().is_multiple_of(3) {
                let amount = dyadic(&mut next, -20, 2);
                budget.credit(amount).expect("credit");
                held += exact(amount);
            } else {
                // Mostly affordable requests, sometimes more than the balance.
                let requested = if step % 50 == 49 {
                    budget.remaining() * 2.0 + 1.0
                } else {
                    budget.remaining() * f64::from(u32::try_from(next() % 1000).unwrap_or(0))
                        / 2048.0
                };
                let payment = budget.pay(requested).expect("pay");
                assert_eq!(payment.requested, requested);
                assert!(payment.paid <= payment.requested);
                paid_total += exact(payment.paid);
                if budget.is_exhausted() {
                    assert!(payment.paid < payment.requested);
                    break;
                }
                assert!(payment.is_full(), "affordable requests are paid in full");
            }
            let remaining = budget.remaining();
            assert!(remaining >= 0.0);
            // INV-05: in exact arithmetic, paid + remaining never exceeds
            // what was available plus what was credited.
            assert!(
                paid_total + exact(remaining) <= held,
                "trial {trial} step {step} spent energy twice"
            );
        }
    }
}

#[test]
fn exhausted_budgets_pay_nothing_and_absorb_nothing() {
    let mut budget = EnergyBudget::new(1.0).expect("budget");
    budget.credit(0.5).expect("gain before maintenance");
    let first = budget.pay(0.25).expect("pay");
    assert!(first.is_full());
    assert_eq!(budget.remaining(), 1.25);
    assert!(
        !budget.spend(2.0).expect("spend"),
        "unaffordable is not paid"
    );
    assert_eq!(
        budget.remaining(),
        1.25,
        "an unaffordable spend pays nothing"
    );
    let partial = budget.pay(2.0).expect("pay");
    assert_eq!(partial.paid, 1.25);
    assert_eq!(partial.shortfall(), 0.75);
    assert!(budget.is_exhausted());
    assert_eq!(budget.pay(1.0).expect("pay").paid, 0.0);
    assert!(matches!(
        budget.credit(1.0),
        Err(CoreError::StateConflict { .. })
    ));
    assert!(EnergyBudget::new(0.0).expect("empty").is_exhausted());
    for value in [-1.0, f64::NAN, f64::INFINITY] {
        assert!(EnergyBudget::new(value).is_err());
        assert!(EnergyBudget::new(1.0).expect("budget").pay(value).is_err());
    }
    let mut exact_spend = EnergyBudget::new(0.75).expect("budget");
    assert!(exact_spend.spend(0.75).expect("spend"));
    assert!(exact_spend.is_exhausted());
    assert_eq!(exact_spend.remaining(), 0.0);
}

#[test]
fn budgets_retain_exactly_the_share_a_parent_keeps() {
    // FL-011: a parent keeps its split share bit for bit, whatever the
    // rounding of what it paid out.
    let mut next = splitmix(0x0f11_0011);
    for _ in 0..2_000 {
        let available = dyadic(&mut next, -2, 6);
        let kept = dyadic(&mut next, -8, 6).min(available);
        let mut budget = EnergyBudget::new(available).expect("budget");
        let payment = budget.retain(kept).expect("retain");
        assert_eq!(budget.remaining().to_bits(), kept.to_bits());
        assert!(!budget.is_exhausted());
        assert!(payment.is_full());
        assert_eq!(payment.paid, available - kept);
    }
    // C.5: a parent with 10 keeps 6.
    let mut parent = EnergyBudget::new(10.0).expect("budget");
    assert_eq!(parent.retain(6.0).expect("retain").paid, 4.0);
    assert_eq!(parent.remaining(), 6.0);
    // Keeping everything pays nothing; keeping nothing exhausts.
    assert_eq!(parent.retain(6.0).expect("retain").paid, 0.0);
    assert_eq!(parent.retain(0.0).expect("retain").paid, 6.0);
    assert!(parent.is_exhausted());
    assert!(matches!(
        parent.retain(0.0),
        Err(CoreError::StateConflict { .. })
    ));
    let mut budget = EnergyBudget::new(1.0).expect("budget");
    for kept in [1.0_f64.next_up(), -0.5, f64::NAN, f64::INFINITY] {
        assert!(matches!(
            budget.retain(kept),
            Err(CoreError::NumericalInvalid { .. })
        ));
        assert_eq!(budget.remaining(), 1.0, "a refused retain changes nothing");
    }
}

/// One flow or transfer, as phases 6 and 7 record them.
#[derive(Debug, Clone, Copy)]
enum Entry {
    Flow(Flow, f64),
    Transfer(Transfer, f64, f64),
}

/// Record `entry` into `ledger`: what it returned, as bits, or its error.
fn enter(ledger: &mut impl Ledger, entry: Entry) -> Result<u64, CoreError> {
    match entry {
        Entry::Flow(flow, amount) => ledger.record(flow, amount).map(|()| 0),
        Entry::Transfer(transfer, debited, credited) => ledger
            .transfer(transfer, debited, credited)
            .map(f64::to_bits),
    }
}

/// Every sum a closure reports, as bits.
fn closure_bits(closure: &TickClosure) -> Vec<u64> {
    let flows = Flow::ALL.iter().map(|&flow| closure.flow(flow));
    let transfers = Transfer::ALL
        .iter()
        .flat_map(|&transfer| [closure.debited(transfer), closure.credited(transfer)]);
    flows
        .chain(transfers)
        .chain([
            closure.dissipated(),
            closure.moved(),
            closure.turnover(),
            closure.residual(),
        ])
        .map(f64::to_bits)
        .collect()
}

#[expect(
    clippy::expect_used,
    reason = "test helper: a failure here is a test failure"
)]
fn closed(ledger: TickLedger) -> TickClosure {
    ledger
        .close(holdings(0.0, 0.0))
        .expect("a loose budget closes")
}

/// Plan §8.1's phases 6 and 7 settle on several threads (C3): each logs its
/// organisms' flows and transfers, and the logs are replayed into the
/// tick's ledger in the order one thread would have recorded them. The
/// replay must sum the same terms in the same order, so the compensated
/// sums agree to the bit with recording directly, however the entries are
/// split among logs; and a log must refuse exactly what the ledger refuses,
/// keeping nothing it refused.
#[test]
fn a_replayed_log_sums_the_same_bits_as_recording_directly() {
    let mut next = splitmix(0xc3_1e46e7);
    let mut entries = Vec::new();
    while entries.len() < 600 {
        let pick = usize::try_from(next() % 64).unwrap_or(0);
        let amount = dyadic(&mut next, -60, 20);
        let entry = if pick % 3 == 0 {
            let transfer = Transfer::ALL[pick % TRANSFER_KINDS];
            Entry::Transfer(transfer, amount, amount * dyadic(&mut next, -3, -1))
        } else {
            Entry::Flow(Flow::ALL[pick % FLOW_KINDS], amount)
        };
        // Toxicity is kept for the near tie below (including LyticRelease whose loss charges Toxicity).
        if !matches!(
            entry,
            Entry::Flow(Flow::Toxicity, _) | Entry::Transfer(Transfer::LyticRelease, _, _)
        ) {
            entries.push(entry);
        }
    }
    // Entries the ledger refuses or normalizes, among the accepted ones;
    // and toxicity terms whose compensated sum is 1 in this order, but
    // 1 + 2^-52 once the halves are swapped: the compensation's own sum
    // rounds a tie one way or the other. Compensated sums of nonnegative
    // terms almost never depend on their order, so without a tie no test
    // could see the order kept.
    for (at, entry) in [
        (17, Entry::Flow(Flow::MotionCost, -1.0e-300)),
        (40, Entry::Flow(Flow::Toxicity, 1.0)),
        (90, Entry::Flow(Flow::Toxicity, f64::NAN)),
        (120, Entry::Flow(Flow::Toxicity, 2.0_f64.powi(-53))),
        (
            233,
            Entry::Transfer(Transfer::Uptake, 1.0, 1.0 + f64::EPSILON),
        ),
        (380, Entry::Flow(Flow::Toxicity, 2.0_f64.powi(-106))),
        (401, Entry::Transfer(Transfer::Emission, f64::INFINITY, 0.0)),
        (470, Entry::Flow(Flow::Toxicity, 2.0_f64.powi(-150))),
        (555, Entry::Flow(Flow::Maintenance, -0.0)),
    ] {
        entries.insert(at, entry);
    }
    let loose = budget(1.0e300, 0.0, 0.0);
    let open = || TickLedger::open(Tick::new(9), holdings(5.0, 3.0), loose);

    let mut direct = open();
    let returned: Vec<String> = entries
        .iter()
        .map(|&entry| format!("{:?}", enter(&mut direct, entry)))
        .collect();
    let expected = closure_bits(&closed(direct));

    for logs in [1, 2, 3, 16, entries.len()] {
        let length = entries.len().div_ceil(logs);
        let mut replayed = open();
        for (run, chunk) in entries.chunks(length).enumerate() {
            let mut log = LedgerLog::new();
            log.fit(length).expect("room for the run");
            for (index, &entry) in chunk.iter().enumerate() {
                let before = log.len();
                let outcome = format!("{:?}", enter(&mut log, entry));
                assert_eq!(
                    outcome,
                    returned[run * length + index],
                    "{entry:?} in {logs} logs returns what the ledger returned"
                );
                if outcome.starts_with("Err") {
                    assert_eq!(log.len(), before, "{entry:?} refused leaves nothing");
                }
            }
            log.replay(&mut replayed)
                .expect("the log holds only accepted entries");
            assert!(log.is_empty(), "replaying empties the log");
        }
        assert_eq!(
            closure_bits(&closed(replayed)),
            expected,
            "{logs} logs replayed in order sum the same bits"
        );
    }

    // The order is the order: replaying the same logs out of order moves
    // the compensated sums' last bits.
    let half = entries.len() / 2;
    let mut swapped = open();
    for chunk in [&entries[half..], &entries[..half]] {
        let mut log = LedgerLog::new();
        for &entry in chunk {
            let _ = enter(&mut log, entry);
        }
        log.replay(&mut swapped).expect("accepted entries");
    }
    assert_ne!(
        closure_bits(&closed(swapped)),
        expected,
        "these entries' sums depend on their order, so the test can tell"
    );
}

#[test]
fn ledger_rejects_nonfinite_scale_allowance_and_corrupt_restore_states() {
    // TickLedger::close must reject overflowing scale under both exact (0 * Inf = NaN)
    // and relative (Inf allowance) budgets rather than passing INV-03 silently.
    for tick_budget in [ResidualBudget::EXACT, budget(0.0, 1.0e-9, 1.0e-9)] {
        let mut tick = TickLedger::open(Tick::new(0), holdings(1.0e308, 0.0), tick_budget);
        tick.record(Flow::SourcePower, 1.0e308).expect("source");
        tick.record(Flow::Decay, 1.0e308).expect("decay");
        let err = tick
            .close(holdings(1.0e308, 0.0))
            .expect_err("overflowing scale must not bypass INV-03");
        assert!(
            matches!(
                err,
                CoreError::NumericalInvalid {
                    quantity: "energy ledger residual (INV-03)",
                    ..
                }
            ),
            "{err:?}"
        );
    }

    // Valid baseline state restores cleanly.
    let mut ledger = EnergyLedger::new(holdings(4.0, 2.0), budget(0.0, 1.0e-9, 1.0e-9));
    let closure = ledger
        .open(Tick::new(0), holdings(4.0, 2.0))
        .expect("opens")
        .close(holdings(4.0, 2.0))
        .expect("closes");
    ledger.commit(&closure).expect("commits");
    let valid_state = ledger.state();
    let restored =
        EnergyLedger::restore(valid_state, budget(0.0, 1.0e-9, 1.0e-9)).expect("valid restores");
    assert_eq!(restored.state(), valid_state);

    let overflow_sum = CompensatedSum::from_parts([f64::MAX, f64::MAX]);
    let negative_sum = CompensatedSum::from_parts([-1.0, 0.0]);
    let bad_states: [(&str, LedgerState, ResidualBudget); 9] = [
        (
            "overflow residual sum with finite parts",
            LedgerState {
                residual: overflow_sum,
                ..valid_state
            },
            budget(0.0, 1.0e-9, 1.0e-9),
        ),
        (
            "overflow turnover with exact budget (0 * Inf = NaN allowance)",
            LedgerState {
                turnover: overflow_sum,
                ..valid_state
            },
            ResidualBudget::EXACT,
        ),
        (
            "overflow turnover with relative budget (Inf allowance)",
            LedgerState {
                turnover: overflow_sum,
                residual: CompensatedSum::from_parts([1.0e100, 0.0]),
                ..valid_state
            },
            budget(0.0, 1.0e-9, 1.0e-9),
        ),
        (
            "overflow initial + turnover scale",
            LedgerState {
                initial: holdings(1.0e308, 0.0),
                turnover: CompensatedSum::from_parts([1.0e308, 0.0]),
                residual: CompensatedSum::from_parts([1.0e50, 0.0]),
                ..valid_state
            },
            budget(0.0, 1.0e-9, 1.0e-9),
        ),
        (
            "overflow initial holdings total",
            LedgerState {
                initial: holdings(1.0e308, 1.0e308),
                ..valid_state
            },
            budget(0.0, 1.0e-9, 1.0e-9),
        ),
        (
            "negative largest_tick_residual",
            LedgerState {
                largest_tick_residual: -1.0,
                ..valid_state
            },
            budget(0.0, 1.0e-9, 1.0e-9),
        ),
        (
            "negative turnover",
            LedgerState {
                turnover: negative_sum,
                ..valid_state
            },
            budget(0.0, 1.0e-9, 1.0e-9),
        ),
        (
            "negative drift count",
            LedgerState {
                drift: [-1.0, 0.0, 0.0, 0.0, 0.0],
                ..valid_state
            },
            budget(0.0, 1.0e-9, 1.0e-9),
        ),
        (
            "negative drift x_moment",
            LedgerState {
                drift: [1.0, 0.0, 0.0, 0.0, -1.0],
                ..valid_state
            },
            budget(0.0, 1.0e-9, 1.0e-9),
        ),
    ];
    for (label, state, restore_budget) in bad_states {
        let result = EnergyLedger::restore(state, restore_budget);
        assert!(
            matches!(result, Err(CoreError::IncompatibleCheckpoint { .. })),
            "{label}: expected IncompatibleCheckpoint, got {result:?}"
        );
    }
}

#[test]
fn replay_logs_on_matches_serial_bit_for_bit_across_all_flows_transfers_and_workers() {
    fn next_u64(rng: &mut u64) -> u64 {
        *rng ^= *rng >> 12;
        *rng ^= *rng << 25;
        *rng ^= *rng >> 27;
        rng.wrapping_mul(0x2545_F491_4F6C_DD1D)
    }
    let mut rng = 0x517C_C1B7_2722_0A95_u64;
    let next_amount = |rng: &mut u64| {
        let bits = next_u64(rng);
        if bits.is_multiple_of(11) {
            0.0
        } else {
            let exp = ((bits >> 52) % 16) as i32 - 8;
            let mant = ((bits & 0x000F_FFFF) as f64) / (0x0010_0000 as f64) + 0.5;
            mant * 2.0_f64.powi(exp)
        }
    };

    // 12,000 mixed entries spanning every Flow and every Transfer (including
    // direct Flow pushes for transfer-loss flows interleaved with Transfers,
    // plus exact zeros), exceeding the 8,192-entry parallel threshold.
    let mut entries = Vec::with_capacity(12_000);
    for i in 0..12_000_usize {
        if i.is_multiple_of(3) {
            let transfer = Transfer::ALL[i % Transfer::ALL.len()];
            let d = next_amount(&mut rng);
            let c = if d == 0.0 {
                0.0
            } else {
                d * (0.25 + 0.5 * ((next_u64(&mut rng) & 0xFF) as f64 / 256.0))
            };
            entries.push(Entry::Transfer(transfer, d, c));
        } else {
            let flow = Flow::ALL[i % Flow::ALL.len()];
            entries.push(Entry::Flow(flow, next_amount(&mut rng)));
        }
    }

    let open_prefilled = || {
        let mut ledger = TickLedger::open(
            Tick::new(7),
            holdings(50_000.0, 25_000.0),
            budget(1.0e9, 1.0, 1.0),
        );
        // Seed prior flows so parallel replay must preserve initial sums too.
        ledger.record(Flow::SourcePower, 123.456_789).expect("seed");
        ledger.record(Flow::Decay, 45.678_901).expect("seed");
        ledger
            .transfer(Transfer::Uptake, 10.0, 7.5)
            .expect("seed transfer");
        ledger
    };
    let close_any = |ledger: TickLedger| {
        ledger
            .close(holdings(50_000.0, 25_000.0))
            .expect("permissive budget closes")
    };

    let mut serial = open_prefilled();
    for &entry in &entries {
        enter(&mut serial, entry).expect("serial entry");
    }
    let want = closure_bits(&close_any(serial));

    for log_count in [1_usize, 4, 16, 64] {
        let chunk_len = entries.len().div_ceil(log_count);
        for workers in [1_usize, 2, 4, 8] {
            let mut logs: Vec<LedgerLog> = entries
                .chunks(chunk_len)
                .map(|chunk| {
                    let mut log = LedgerLog::new();
                    for &entry in chunk {
                        enter(&mut log, entry).expect("log entry");
                    }
                    log
                })
                .collect();
            let mut log_refs: Vec<&mut LedgerLog> = logs.iter_mut().collect();
            let mut side_ran = [false, false];
            let mut par = open_prefilled();
            par.replay_logs_with_on(&mut log_refs, workers, &mut side_ran, |flag| {
                *flag = true;
            })
            .expect("parallel replay");
            assert!(side_ran.iter().all(|&f| f), "all side tasks must run");
            assert!(
                logs.iter().all(LedgerLog::is_empty),
                "all logs must be emptied"
            );
            assert_eq!(
                closure_bits(&close_any(par)),
                want,
                "logs={log_count} workers={workers}: parallel replay diverged"
            );
        }
    }
}
