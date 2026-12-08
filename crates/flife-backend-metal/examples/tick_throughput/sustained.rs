//! Continuous headless timing of one admitted route of an evolving world.

use std::collections::{BTreeMap, BTreeSet};
use std::num::NonZeroUsize;
use std::time::{Duration, Instant};

use flife_core::{CoreError, TickSpan, ValidatedConfig};
use flife_engine::{CapacityShortfall, Stepped, World};
use serde_json::{Value, json};

use flife_core::resident::ResidentMemory;
use super::{Measured, block, found, phase_time};

fn invalid(detail: impl Into<String>) -> CoreError {
    CoreError::StateConflict {
        operation: "tick_throughput --sustain",
        detail: detail.into(),
    }
}

/// A bounded histogram of individual committed steps. Each upper edge rounds
/// nanoseconds up by less than 1/64 of the observation. Times below 128 ns
/// are exact. Only occupied buckets are allocated.
#[derive(Default)]
struct StepTimes {
    upper_ns: BTreeMap<u64, u64>,
    samples: u64,
    max_ns: u64,
}

impl StepTimes {
    fn record(&mut self, duration: Duration) {
        let ns = u64::try_from(duration.as_nanos()).unwrap_or(u64::MAX);
        let width = 1_u64 << ns.checked_ilog2().unwrap_or(0).saturating_sub(6);
        let edge = ns.saturating_add((width - ns % width) % width);
        *self.upper_ns.entry(edge).or_default() += 1;
        self.samples += 1;
        self.max_ns = self.max_ns.max(ns);
    }

    fn percentile_ms(&self, percent: u64) -> Option<f64> {
        let rank = (u128::from(self.samples) * u128::from(percent)).div_ceil(100);
        let mut seen = 0_u64;
        for (&edge, &n) in &self.upper_ns {
            seen += n;
            if u128::from(seen) >= rank {
                return Some(edge.min(self.max_ns) as f64 / 1e6);
            }
        }
        None
    }
}

#[derive(Default)]
struct BankRange {
    min: Option<f64>,
    max: Option<f64>,
}

impl BankRange {
    fn observe(&mut self, live: usize, parameters: u64) {
        if live > 0 {
            let mean = parameters as f64 / live as f64;
            self.min = Some(self.min.map_or(mean, |old| old.min(mean)));
            self.max = Some(self.max.map_or(mean, |old| old.max(mean)));
        }
    }
}

enum Stop {
    Deadline,
    Capacity(CapacityShortfall),
    StepError(CoreError),
}

struct Window {
    elapsed: Duration,
    work: Measured,
    times: StepTimes,
    bank: BankRange,
    topologies: BTreeSet<usize>,
    refused_births: u128,
    stop: Stop,
    resident: Value,
}

fn parameter_bank(world: &World) -> u64 {
    world.quota().logical_bytes() / world.quota().dtype().bytes()
}

fn measure(world: &mut World, requested: Duration) -> Result<Window, CoreError> {
    let mut topologies = BTreeSet::new();
    for id in world.population().ids() {
        let genome = world
            .population()
            .genome(id)
            .ok_or_else(|| invalid("missing live genome"))?;
        topologies.insert(genome.topology().index());
    }
    let mut work = Measured::starting_at(world.population().len());
    let mut times = StepTimes::default();
    let mut bank = BankRange::default();
    bank.observe(world.population().len(), parameter_bank(world));
    let mut refused_births = 0;
    let mut resident = ResidentMemory::start();
    let start = Instant::now();
    let stop = loop {
        let step_start = Instant::now();
        let report = match world.step() {
            Ok(Stepped::Published(report)) => report,
            Ok(Stepped::Paused(shortfall)) => break Stop::Capacity(shortfall),
            Err(error) => break Stop::StepError(error),
        };
        times.record(step_start.elapsed());
        work.record(&report);
        bank.observe(report.live, parameter_bank(world));
        // Genomes are immutable. The initial survey and all births and
        // introductions cover every topology present at a measured boundary.
        topologies.extend(report.births.iter().map(|birth| birth.topology.index()));
        topologies.extend(
            report
                .introductions
                .iter()
                .map(|intro| intro.topology.index()),
        );
        refused_births += report.refused.len() as u128;
        drop(report);
        let now = Instant::now();
        if now.duration_since(start) >= requested {
            break Stop::Deadline;
        }
        resident.sample_if_due(now);
    };
    Ok(Window {
        elapsed: start.elapsed(),
        work,
        times,
        bank,
        topologies,
        refused_births,
        stop,
        resident: resident.finish(),
    })
}

// Preserve exact totals when a long run exceeds serde_json::Value's integer range.
fn count(value: u128) -> Value {
    match u64::try_from(value) {
        Ok(small) => json!(small),
        Err(_) => Value::String(value.to_string()),
    }
}

pub(super) fn run(arguments: impl Iterator<Item = String>) -> Result<(), CoreError> {
    let args: Vec<_> = arguments.collect();
    let [seconds, workers, warmup, choice, path] = args.as_slice() else {
        return Err(invalid(
            "expected SECONDS WORKERS WARMUP_TICKS CHOICE CONFIG",
        ));
    };
    let seconds: u64 = seconds
        .parse()
        .ok()
        .filter(|&n| n > 0)
        .ok_or_else(|| invalid("SECONDS must be positive whole seconds"))?;
    let workers: NonZeroUsize = workers
        .parse()
        .map_err(|_| invalid("WORKERS must be a positive integer"))?;
    let warmup: u64 = warmup
        .parse()
        .map_err(|_| invalid("WARMUP_TICKS must be a nonnegative integer"))?;
    let toml =
        std::fs::read_to_string(path).map_err(|error| invalid(format!("read {path}: {error}")))?;
    let config = ValidatedConfig::from_toml(&toml)?;
    let (mut world, owners, memory) = found(workers, choice, &config)?;
    let mut warm_work = Measured::starting_at(world.population().len());
    block(&mut world, warmup, &mut warm_work)?;

    let from = world.tick().get();
    let baseline = world.controller_report().clone();
    let phases_before = phase_time(&owners);
    let window = measure(&mut world, Duration::from_secs(seconds))?;
    let wall = window.elapsed.as_secs_f64();
    let work = &window.work;
    let controller = world.controller_report();
    let phases = phase_time(&owners);
    let simulation_seconds = config
        .report()
        .timestep
        .seconds(TickSpan::new(work.committed_ticks));
    let rate = |n: f64| (wall > 0.0).then(|| n / wall);
    let mean =
        |sum: u128| (work.committed_ticks > 0).then(|| sum as f64 / work.committed_ticks as f64);
    let sweeps = |n: u128, bank: u128| {
        mean(bank)
            .filter(|&m| m > 0.0)
            .and_then(|m| rate(n as f64).map(|r| r / m))
    };
    let stop = match &window.stop {
        Stop::Deadline => json!({"reason": "duration_reached"}),
        Stop::Capacity(s) => json!({
            "reason": "capacity_pause",
            "resource": format!("{:?}", s.resource),
            "parent": s.parent.get(),
            "required": s.required,
            "available": s.available,
            "proposed": s.proposed.len(),
            "covered": s.covered,
        }),
        Stop::StepError(error) => json!({"reason": "step_error", "error": error.to_string()}),
    };
    let timing = json!({
        "requested_wall_seconds": seconds,
        "wall_seconds": wall,
        "start_tick": from,
        "end_tick": world.tick().get(),
        "committed_ticks": work.committed_ticks,
        "ticks_per_second": rate(work.committed_ticks as f64),
        "simulated_seconds": simulation_seconds,
        "simulation_seconds_per_wall_second": rate(simulation_seconds),
        "committed_step_latency_ms": {
            "samples": window.times.samples,
            "p50_upper": window.times.percentile_ms(50),
            "p95_upper": window.times.percentile_ms(95),
            "p99_upper": window.times.percentile_ms(99),
            "max": (window.times.samples > 0).then(|| window.times.max_ns as f64 / 1e6),
        },
    });
    let ecology = json!({
        "live_min": work.population_min,
        "live_max": work.population_max,
        "mean_parameters_per_live_min": window.bank.min,
        "mean_parameters_per_live_max": window.bank.max,
        "observed_topology_ids": window.topologies,
        "births": count(work.births),
        "deaths": count(work.deaths),
        "refused_births": count(window.refused_births),
        "population_ceiling": config.config().population.maximum_count,
        "capacity_policy": config.config().population.capacity_policy,
        "closing_ledger_normalized_residual": world.ledger().report().normalized,
    });
    let inference = json!({
        "evaluation_interval_ticks": config.config().controller.evaluation_interval_ticks,
        "canonical_weight_dtype": config.config().controller.canonical_weight_dtype,
        "accumulation_dtype": config.config().controller.accumulation_dtype,
        "fully_evaluated_ticks": work.fully_evaluated_ticks,
        "evaluations": count(work.evaluations),
        "parameter_evaluations": count(work.parameter_evaluations),
        "evaluations_per_second": rate(work.evaluations as f64),
        "parameter_evaluations_per_second": rate(work.parameter_evaluations as f64),
        "mean_input_population": mean(work.input_organism_ticks),
        "mean_input_parameters": mean(work.input_parameter_ticks),
        "population_sweeps_per_second": sweeps(work.evaluations, work.input_organism_ticks),
        "parameter_sweeps_per_second": sweeps(work.parameter_evaluations, work.input_parameter_ticks),
        "batched": controller.batched - baseline.batched,
        "deferred": controller.deferred - baseline.deferred,
        "reference_fallback_ticks": controller.reference_ticks - baseline.reference_ticks,
        "backend_failure": controller.failure,
        "backend": controller.backend,
        "device_nanoseconds": controller.device_nanoseconds - baseline.device_nanoseconds,
    });
    let record = json!({
        "schema": "frankenlife.headless-sustained.v1",
        "preset": config.config().name,
        "seed": config.config().seed, "config_sha256": config.config_hash().to_hex(),
        "host_os": std::env::consts::OS,
        "host_arch": std::env::consts::ARCH,
        "workers": workers.get(),
        "choice": choice,
        "warmup_ticks": warmup,
        "timing": timing,
        "ecology": ecology,
        "inference": inference,
        "stop": stop,
        "memory": {
            "process_resident": window.resident,
            "headless_admission_peak_bytes": memory.peak_bytes,
            "controller_budget_bytes": memory.backend,
            "backend_resident_peak_bytes_including_warmup": controller.resident_peak_bytes,
            "unbudgeted_phase_owners": owners.len(),
        },
        "phase_commands": phases.commands - phases_before.commands,
        "phase_device_nanoseconds": phases.nanoseconds - phases_before.nanoseconds,
        "closing_digest": world.digest().to_hex(),
    });
    println!("{record}");
    match window.stop {
        Stop::Deadline => Ok(()),
        Stop::Capacity(_) => Err(invalid("capacity pause before the requested duration")),
        Stop::StepError(error) => Err(error),
    }
}

#[cfg(test)]
mod tests {
    #![allow(
        clippy::expect_used,
        clippy::panic,
        clippy::float_cmp,
        reason = "regression fixtures"
    )]

    use super::super::tests::turnover_world;
    use super::*;

    #[test]
    fn step_percentiles_use_individual_ranks_and_keep_the_longest_exactly() {
        let mut times = StepTimes::default();
        assert_eq!(times.percentile_ms(50), None);
        for micros in std::iter::repeat_n(200, 94)
            .chain(std::iter::repeat_n(10_000, 5))
            .chain([35_000])
        {
            times.record(Duration::from_micros(micros));
        }
        let upper = |p| times.percentile_ms(p).expect("nonempty");
        assert!((0.2..0.2 * (1.0 + 1.0 / 64.0)).contains(&upper(50)));
        assert!((10.0..10.0 * (1.0 + 1.0 / 64.0)).contains(&upper(95)));
        assert_eq!(upper(95), upper(99));
        assert_eq!(upper(100), 35.0);
        assert_eq!(times.samples, 100);
    }

    #[test]
    fn parameter_size_range_includes_extrema_even_when_the_population_recovers() {
        let mut sizes = BankRange::default();
        sizes.observe(0, 0);
        assert_eq!((sizes.min, sizes.max), (None, None));
        for (live, bank) in [(4, 40_000), (8, 64_000), (6, 72_000), (4, 40_000)] {
            sizes.observe(live, bank);
        }
        assert_eq!((sizes.min, sizes.max), (Some(8_000.0), Some(12_000.0)));
    }

    #[test]
    fn timed_world_advances_exactly_the_reported_work_and_retains_its_digest() {
        let mut world = turnover_world(128);
        let mut oracle = turnover_world(128);
        // Skip the founders' forced first evaluation, as a real warmup does.
        assert!(matches!(
            world.step().expect("warmup"),
            Stepped::Published(_)
        ));
        assert!(matches!(
            oracle.step().expect("warmup"),
            Stepped::Published(_)
        ));
        let window = measure(&mut world, Duration::ZERO).expect("one timed tick");
        let Stepped::Published(report) = oracle.step().expect("oracle step") else {
            panic!("oracle unexpectedly paused")
        };
        assert!(matches!(window.stop, Stop::Deadline));
        assert_eq!(window.work.committed_ticks, 1);
        assert_eq!(window.times.samples, 1);
        assert_eq!(window.work.evaluations, report.evaluated as u128);
        assert_eq!(
            window.work.parameter_evaluations,
            u128::from(report.evaluated_parameters)
        );
        assert_eq!(world.digest(), oracle.digest());
        for id in world.population().ids() {
            let topology = world
                .population()
                .genome(id)
                .expect("genome")
                .topology()
                .index();
            assert!(window.topologies.contains(&topology));
        }
        assert!(!window.topologies.is_empty());
    }

    #[test]
    fn a_capacity_pause_keeps_the_last_boundary_and_records_no_fictitious_work() {
        let mut world = turnover_world(4);
        for _ in 0..32 {
            if matches!(world.step().expect("step"), Stepped::Paused(_)) {
                let before = world.digest();
                let window = measure(&mut world, Duration::ZERO).expect("paused window");
                assert!(matches!(window.stop, Stop::Capacity(_)));
                assert_eq!((window.work.committed_ticks, window.times.samples), (0, 0));
                assert_eq!(window.work.parameter_evaluations, 0);
                assert_eq!(world.digest(), before);
                return;
            }
        }
        panic!("the capacity-limited fixture must pause");
    }
}
