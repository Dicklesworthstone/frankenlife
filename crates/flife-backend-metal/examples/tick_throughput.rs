//! Whole-tick throughput of the reference small-world preset, or of the
//! configuration a sixth argument names, under each `--controllers` choice,
//! with each world's digest compared with the first route at every block
//! boundary. By default all routes stay resident and the first route to step
//! rotates between blocks. Pass `--sequential`
//! to warm, measure and release each world before founding the next route.
//! Both schedules leave digest calculation outside each timed block.
//!
//! `cargo run --release -p flife-backend-metal --example tick_throughput -- [--sequential] [workers] [ticks per block] [blocks] [warm-up ticks] [choices] [config]`,
//! for example `-- 1 20 8 40 cpu,torch,metal`. A choice may add phases on
//! Metal after a `+`: `cpu+sensors` samples phase 3 on `MetalSensors`, and
//! `cpu+field` steps phase 2 on `MetalField`, and `cpu+uptake` computes
//! phase 5's demands and grants on `MetalUptake` (FL-031), for example
//! `cpu,cpu+sensors,metal+sensors+field+uptake`; `+settle` runs phases 6 to 8
//! on `MetalSettle`, and `+all` puts the field, sensors, uptake and settlement
//! on one device owner (FL-032). `+slots=N` puts the controllers on
//! a `MetalBackend` with `N` genomes to a parameter shard (FL-026), for
//! example `metal,metal+slots=4096`. A choice this host refuses
//! (`metal` without a device) is reported and left out. Prints one JSON line.
//! Each choice's `controller_device_nanoseconds` is the device's time on its
//! controller backend's commands over the world's life, warm-up included
//! (`ControllerReport::device_nanoseconds`; 0 off the device), and
//! `phase_commands` and `phase_device_nanoseconds` are the commands and
//! device time of the Metal phases a `+` adds, from their owners
//! (`DeviceOwner::device_time`), over the same span. `measured` excludes warm-up:
//! controller and parameter evaluations count committed decisions, including CPU reference
//! and forced first evaluations. Wall time sums timed blocks for this choice only.
//! Each world's controller budget follows the same headless preflight as `flife run`.
//! Extra Metal phase owners are experimental and outside that admission. The process
//! does not preflight its aggregate footprint in either schedule. Population
//! min/max cover the opening boundary and every published tick. Rates and
//! simulated time cover only the measured interval.
//!
//! For one uninterrupted headless window of an evolving world, run
//! `--sustain SECONDS WORKERS WARMUP_TICKS CHOICE CONFIG`, for example
//! `--sustain 600 32 40 metal presets/screenshot-world.toml`. Timing starts
//! after warmup and finishes at the first committed boundary at or beyond
//! the requested wall duration, or at a capacity pause or fault. The JSON
//! record includes actual controller work, the population and topology range,
//! step latency percentiles and the closing digest. The memory record samples this process's
//! resident bytes at the opening and closing boundaries and every five seconds at the next
//! commit, reporting the observed range, sampling gaps and slope for endurance runs.
//! Device allocations have separate counters. A shortened timed run
//! prints its partial measurements and exits unsuccessfully. Frame rate and
//! interactive latency require a separate Studio run.

#[path = "tick_throughput/resident.rs"]
mod resident;
#[path = "tick_throughput/sustained.rs"]
mod sustained;

use std::num::NonZeroUsize;
use std::time::Instant;

use flife_backend_metal::{
    BackendBudget, ControllerChoice, DeviceOwner, DeviceTime, MetalBackend, MetalField,
    MetalSensors, MetalSettle, MetalUptake,
};
use flife_core::memory::MemoryAdmission;
use flife_core::{CoreError, Sha256Digest, TickSpan, ValidatedConfig};
use flife_engine::{Arrangement, NumericalProfile, Stepped, TickReport, World};

const PRESET: &str = include_str!("../../../presets/reference-small-world.toml");

/// The world for choice `name`, and the device owners of the Metal phases
/// it adds (one for `+all`), whose device time its row reports.
fn found(
    workers: NonZeroUsize,
    name: &str,
    config: &ValidatedConfig,
) -> Result<(World, Vec<DeviceOwner>, MemoryAdmission), CoreError> {
    let refused = |detail: String| CoreError::StateConflict {
        operation: "tick_throughput",
        detail,
    };
    let mut parts = name.split('+');
    let choice: ControllerChoice = parts.next().unwrap_or_default().parse().map_err(refused)?;
    let mut world = World::found_on(
        config,
        Arrangement::FreeList,
        NumericalProfile::reference_f32()?,
        workers,
    )?;
    // A slots override selects a flat-F32 Metal controller even with a CPU prefix.
    let flat =
        choice != ControllerChoice::Cpu || parts.clone().any(|part| part.starts_with("slots="));
    let memory = if flat {
        world.admit_memory_flat_f32(0, 0)?
    } else {
        world.admit_memory(false, 0, 0)?
    };
    let budget = BackendBudget {
        bytes: memory.backend,
        organisms: world.population().capacity() as u64,
    };
    world.set_controller_backend(choice.backend(
        workers.get(),
        world.population().len(),
        budget,
    )?);
    let mut owners = Vec::new();
    for phase in parts {
        match phase {
            "sensors" => {
                let sensors = MetalSensors::open()?;
                owners.push(sensors.owner().clone());
                world.set_sensor_backend(Some(Box::new(sensors)));
            }
            "field" => {
                let field = MetalField::open()?;
                owners.push(field.owner().clone());
                world.set_field_backend(Some(Box::new(field)));
            }
            "uptake" => {
                let uptake = MetalUptake::open()?;
                owners.push(uptake.owner().clone());
                world.set_uptake_backend(Some(Box::new(uptake)));
            }
            "settle" => {
                let settle = MetalSettle::open()?;
                owners.push(settle.owner().clone());
                world.set_settle_backend(Some(Box::new(settle)));
            }
            "all" => {
                let settle = MetalSettle::open()?;
                let owner = settle.owner().clone();
                owners.push(owner.clone());
                world.set_field_backend(Some(Box::new(MetalField::with_owner(owner.clone())?)));
                world.set_sensor_backend(Some(Box::new(MetalSensors::with_owner(owner.clone())?)));
                world.set_uptake_backend(Some(Box::new(MetalUptake::with_owner(owner)?)));
                world.set_settle_backend(Some(Box::new(settle)));
            }
            other => {
                let slots: u64 = other
                    .strip_prefix("slots=")
                    .and_then(|slots| slots.parse().ok())
                    .ok_or_else(|| {
                        refused(format!(
                            "`{other}` is not `sensors`, `field`, `uptake`, `settle`, `all` or \
                             `slots=N`"
                        ))
                    })?;
                world.set_controller_backend(Some(Box::new(MetalBackend::with_budget(
                    slots, budget,
                )?)));
            }
        }
    }
    Ok((world, owners, memory))
}

#[derive(Default)]
struct Measured {
    seconds: f64,
    committed_ticks: u64,
    input_organism_ticks: u128,
    input_parameter_ticks: u128,
    fully_evaluated_ticks: u64,
    evaluations: u128,
    parameter_evaluations: u128,
    population_min: usize,
    population_max: usize,
    births: u128,
    deaths: u128,
}

impl Measured {
    fn starting_at(population: usize) -> Self {
        Self {
            population_min: population,
            population_max: population,
            ..Self::default()
        }
    }

    fn record(&mut self, report: &TickReport) {
        self.committed_ticks += 1;
        self.input_organism_ticks += report.input_population as u128;
        self.fully_evaluated_ticks += u64::from(report.evaluated == report.input_population);
        self.input_parameter_ticks += u128::from(report.input_parameters);
        self.evaluations += report.evaluated as u128;
        self.parameter_evaluations += u128::from(report.evaluated_parameters);
        self.population_min = self.population_min.min(report.live);
        self.population_max = self.population_max.max(report.live);
        self.births += report.births.len() as u128;
        self.deaths += report.deaths.len() as u128;
    }
}

/// Time exactly the requested committed ticks. The caller hashes outside this interval.
fn block(world: &mut World, ticks: u64, measured: &mut Measured) -> Result<f64, CoreError> {
    let start = Instant::now();
    for _ in 0..ticks {
        match world.step()? {
            Stepped::Published(report) => measured.record(&report),
            other => {
                return Err(CoreError::StateConflict {
                    operation: "tick_throughput",
                    detail: format!("{other:?}"),
                });
            }
        }
    }
    let seconds = start.elapsed().as_secs_f64();
    measured.seconds += seconds;
    Ok(seconds)
}

fn median(samples: &[f64]) -> f64 {
    let mut sorted = samples.to_vec();
    sorted.sort_by(f64::total_cmp);
    let mid = sorted.len() / 2;
    match sorted.get(mid) {
        None => f64::NAN,
        Some(&hi) if sorted.len().is_multiple_of(2) => sorted[mid - 1].midpoint(hi),
        Some(&value) => value,
    }
}

/// The coefficient of variation, in percent.
fn cv(samples: &[f64]) -> f64 {
    let n = samples.len() as f64;
    let mean = samples.iter().sum::<f64>() / n;
    let variance = samples.iter().map(|x| (x - mean).powi(2)).sum::<f64>() / n;
    100.0 * variance.sqrt() / mean
}

fn phase_time(owners: &[DeviceOwner]) -> DeviceTime {
    owners
        .iter()
        .map(DeviceOwner::device_time)
        .fold(DeviceTime::default(), |sum, time| DeviceTime {
            commands: sum.commands + time.commands,
            nanoseconds: sum.nanoseconds + time.nanoseconds,
        })
}

struct Entry {
    name: String,
    world: World,
    /// The Metal phases' owners, apart from the controllers'.
    owners: Vec<DeviceOwner>,
    memory: MemoryAdmission,
    warm_controller_ns: u64,
    warm_phases: DeviceTime,
    rates: Vec<f64>,
    measured: Measured,
}

// B.4: a sweep is the complete tick-mean eligible population or parameter bank.
// Emit a JSON null for an empty bank.
fn equivalent_sweeps_per_s(evaluations: u128, mean_bank: f64, seconds: f64) -> String {
    if mean_bank == 0.0 {
        return "null".to_owned();
    }
    (evaluations as f64 / seconds / mean_bank).to_string()
}

fn result_row(entry: &Entry, rate: f64, baseline: f64) -> String {
    let report = entry.world.controller_report();
    let (sensors, field) = (entry.world.sensor_report(), entry.world.field_report());
    let uptake = entry.world.uptake_report();
    let settle = entry.world.settle_report();
    let phases = phase_time(&entry.owners);
    let work = &entry.measured;
    let mean_input_population = work.input_organism_ticks as f64 / work.committed_ticks as f64;
    let mean_input_parameters = work.input_parameter_ticks as f64 / work.committed_ticks as f64;
    let simulated_seconds = entry
        .world
        .config()
        .report()
        .timestep
        .seconds(TickSpan::new(work.committed_ticks));
    format!(
        "{{\"choice\":\"{}\",\"ticks_per_s\":{rate:.3},\"cv_percent\":{:.2},\
         \"ratio_to_first\":{:.3},\"samples\":{:?},\
         \"headless_world_admission\":{{\"budget_bytes\":{},\"fixed_bytes\":{},\
         \"backend_budget_bytes\":{},\"peak_bytes\":{}}},\
         \"backend_resident_peak_bytes\":{},\"unbudgeted_phase_owners\":{},\
         \"measured\":{{\"wall_seconds\":{},\"committed_ticks\":{},\"simulated_seconds\":{},\
         \"mean_ticks_per_s\":{},\"evaluations_per_s\":{},\"parameter_evaluations_per_s\":{},\
         \"population_min\":{},\"population_max\":{},\"births\":{},\"deaths\":{},\
         \"mean_input_population\":{mean_input_population},\"full_population_equivalent_sweeps_per_s\":{},\
         \"input_parameter_ticks\":{},\"mean_input_parameters\":{mean_input_parameters},\
         \"parameter_equivalent_sweeps_per_s\":{},\
         \"input_organism_ticks\":{},\"fully_evaluated_ticks\":{},\
         \"evaluations\":{},\"parameter_evaluations\":{},\
         \"controller_device_nanoseconds\":{},\"phase_commands\":{},\"phase_device_nanoseconds\":{}}},\
         \"batched\":{},\"deferred\":{},\
         \"reference_ticks\":{},\"controller_device_nanoseconds\":{},\
         \"phase_commands\":{},\"phase_device_nanoseconds\":{},\
         \"sensor_ticks\":[{},{}],\"field_steps\":[{},{}],\
         \"uptake_ticks\":[{},{}],\"field_reductions\":[{},{}],\
         \"field_checks\":[{},{}],\"settle_ticks\":[{},{}]}}",
        entry.name,
        cv(&entry.rates),
        rate / baseline,
        entry.rates,
        entry.memory.budget_bytes,
        entry.memory.fixed_bytes(),
        entry.memory.backend,
        entry.memory.peak_bytes,
        report.resident_peak_bytes,
        entry.owners.len(),
        work.seconds,
        work.committed_ticks,
        simulated_seconds,
        work.committed_ticks as f64 / work.seconds,
        work.evaluations as f64 / work.seconds,
        work.parameter_evaluations as f64 / work.seconds,
        work.population_min,
        work.population_max,
        work.births,
        work.deaths,
        equivalent_sweeps_per_s(work.evaluations, mean_input_population, work.seconds),
        work.input_parameter_ticks,
        equivalent_sweeps_per_s(
            work.parameter_evaluations,
            mean_input_parameters,
            work.seconds
        ),
        work.input_organism_ticks,
        work.fully_evaluated_ticks,
        work.evaluations,
        work.parameter_evaluations,
        report.device_nanoseconds - entry.warm_controller_ns,
        phases.commands - entry.warm_phases.commands,
        phases.nanoseconds - entry.warm_phases.nanoseconds,
        report.batched,
        report.deferred,
        report.reference_ticks,
        report.device_nanoseconds,
        phases.commands,
        phases.nanoseconds,
        sensors.ticks,
        sensors.reference_ticks,
        field.steps,
        field.reference_steps,
        uptake.ticks,
        uptake.reference_ticks,
        field.reductions,
        field.reference_reductions,
        field.checks,
        field.reference_checks,
        settle.ticks,
        settle.reference_ticks
    )
}

fn main() -> Result<(), CoreError> {
    let mut sequential = false;
    let mut positional = Vec::new();
    let mut arguments = std::env::args().skip(1).peekable();
    if arguments.peek().is_some_and(|first| first == "--sustain") {
        arguments.next();
        return sustained::run(arguments);
    }
    for arg in arguments {
        if arg == "--sequential" {
            sequential = true;
        } else {
            positional.push(arg);
        }
    }
    if positional.len() > 6 {
        return Err(CoreError::StateConflict {
            operation: "tick_throughput",
            detail: "expected workers, ticks, blocks, warm-up, choices and one optional config"
                .into(),
        });
    }
    let mut args = positional.into_iter();
    let argument = |name: &'static str, value: Option<String>, default, allow_zero| {
        let parsed = match value {
            Some(raw) => raw.parse::<usize>().ok(),
            None => Some(default),
        };
        parsed
            .filter(|&n| allow_zero || n != 0)
            .ok_or_else(|| CoreError::StateConflict {
                operation: "tick_throughput",
                detail: format!("invalid {name}"),
            })
    };
    let workers =
        NonZeroUsize::new(argument("workers", args.next(), 1, false)?).unwrap_or(NonZeroUsize::MIN);
    let ticks = argument("ticks per block", args.next(), 20, false)? as u64;
    let blocks = argument("blocks", args.next(), 8, false)?;
    let warm = argument("warm-up ticks", args.next(), 40, true)? as u64;
    let choices = args.next().unwrap_or_else(|| "cpu,torch,metal".to_owned());
    let config = match args.next() {
        Some(path) => {
            let text =
                std::fs::read_to_string(&path).map_err(|error| CoreError::StateConflict {
                    operation: "tick_throughput",
                    detail: format!("read {path}: {error}"),
                })?;
            ValidatedConfig::from_toml(&text)?
        }
        None => ValidatedConfig::from_toml(PRESET)?,
    };

    let names: Vec<_> = choices.split(',').collect();
    let group_size = if sequential { 1 } else { names.len() };
    let mut rows = Vec::new();
    let mut co_resident_worlds = 0;
    let mut baseline = None;
    let mut live = 0;
    let mut digests: Vec<Sha256Digest> = Vec::new();
    let mut mismatch = None;
    for group in names.chunks(group_size) {
        let mut entries = Vec::new();
        for &name in group {
            let (mut world, owners, memory) = match found(workers, name, &config) {
                Ok(found) => found,
                Err(error) => {
                    eprintln!("{name}: left out: {error}");
                    continue;
                }
            };
            let mut warm_work = Measured::starting_at(world.population().len());
            block(&mut world, warm, &mut warm_work)?;
            entries.push(Entry {
                name: name.to_owned(),
                memory,
                warm_controller_ns: world.controller_report().device_nanoseconds,
                warm_phases: phase_time(&owners),
                measured: Measured::starting_at(world.population().len()),
                world,
                owners,
                rates: Vec::new(),
            });
        }
        let count = entries.len();
        if count == 0 {
            continue;
        }
        co_resident_worlds = co_resident_worlds.max(count);
        for index in 0..blocks {
            let (early, late) = entries.split_at_mut(index % count);
            for entry in late.iter_mut().chain(early) {
                let seconds = block(&mut entry.world, ticks, &mut entry.measured)?;
                entry.rates.push(ticks as f64 / seconds);
            }
            // The first admitted route supplies one digest per boundary. These
            // survive its world and its parameter banks in sequential runs.
            for entry in &entries {
                let digest = entry.world.digest();
                if let Some(&expected) = digests.get(index) {
                    if digest != expected && mismatch.is_none() {
                        mismatch = Some(format!(
                            "{} diverged at tick {}: expected {}, got {}",
                            entry.name,
                            entry.world.tick().get(),
                            expected.to_hex(),
                            digest.to_hex()
                        ));
                    }
                } else {
                    digests.push(digest);
                }
            }
        }
        for entry in entries {
            let rate = median(&entry.rates);
            if rows.is_empty() {
                live = entry.world.population().len();
            }
            rows.push(result_row(&entry, rate, *baseline.get_or_insert(rate)));
        }
    }
    let Some(last) = digests.last() else {
        return Err(CoreError::StateConflict {
            operation: "tick_throughput",
            detail: "no requested controller choice could run".to_owned(),
        });
    };
    let digest = last.to_hex();
    let equal = mismatch.is_none();
    let compared = rows.len() > 1;
    let schedule = if sequential { "sequential" } else { "rotating" };
    println!(
        "{{\"workers\":{workers},\"ticks_per_block\":{ticks},\"blocks\":{blocks},\"warm_up\":{warm},\
         \"schedule\":\"{schedule}\",\"config_sha256\":\"{}\",\
         \"controller\":{{\"evaluation_interval_ticks\":{},\"canonical_weight_dtype\":\"{}\",\"accumulation_dtype\":\"{}\"}},\
         \"co_resident_worlds\":{co_resident_worlds},\"process_memory_admitted\":false,\
         \"live\":{live},\"digests_compared\":{compared},\"digests_equal\":{equal},\"digest\":\"{digest}\",\"choices\":[{}]}}",
        config.config_hash().to_hex(),
        config.config().controller.evaluation_interval_ticks,
        config.config().controller.canonical_weight_dtype,
        config.config().controller.accumulation_dtype,
        rows.join(",")
    );
    if let Some(detail) = mismatch {
        return Err(CoreError::StateConflict {
            operation: "tick_throughput",
            detail,
        });
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::{Measured, PRESET, block, equivalent_sweeps_per_s, median};
    use flife_core::{RunConfig, validate};
    use flife_engine::{Arrangement, NumericalProfile, Stepped, World};

    #[test]
    fn median_averages_both_middle_samples_for_even_blocks() {
        assert_eq!(median(&[20.0, 100.0, 10.0, 30.0]), 25.0);
        assert_eq!(median(&[20.0, 10.0, 40.0]), 20.0);
        assert_eq!(median(&[3.0]), 3.0);
    }

    pub(super) fn turnover_world(maximum_count: u32) -> World {
        let mut model = RunConfig::from_toml(PRESET).expect("preset");
        model.world.width = 32.0;
        model.world.height = 32.0;
        model.world.grid_width = 32;
        model.world.grid_height = 32;
        model.sources.count = 1;
        model.sources.sigma_world_units = 3.0;
        model.population.initial_count = 4;
        model.population.maximum_count = maximum_count;
        model.population.initial_energy = 8.0;
        model.controller.evaluation_interval_ticks = 4;
        model.controller.canonical_weight_dtype = "f16".to_owned();
        model.reproduction.maximum_attempt_rate_per_second = 1_000_000.0;
        model.reproduction.cooldown_seconds = 0.0;
        model.architecture_mutation.probability_per_birth = 1.0;
        let config = validate(model).expect("turnover config");
        World::found(
            &config,
            Arrangement::FreeList,
            NumericalProfile::reference_f32().expect("profile"),
        )
        .expect("world")
    }

    #[test]
    fn sweep_rates_use_the_input_banks_across_births_and_topology_changes() {
        let mut oracle = turnover_world(128);
        let mut expected_organisms = 0_u128;
        let mut expected_parameters = 0_u128;
        for _ in 0..4 {
            for id in oracle.population().ids() {
                expected_organisms += 1;
                expected_parameters += oracle
                    .population()
                    .genome(id)
                    .expect("live genome")
                    .parameters()
                    .len() as u128;
            }
            assert!(matches!(
                oracle.step().expect("turnover tick"),
                Stepped::Published(_)
            ));
        }
        let mut world = turnover_world(128);
        let opening_live = world.population().len();
        let opening_parameters = world.quota().logical_bytes() / world.quota().dtype().bytes();
        let mut measured = Measured::starting_at(opening_live);
        block(&mut world, 4, &mut measured).expect("measured block");
        assert!(measured.births > 0);
        // Both denominators changed, and treating all genomes as founder-sized is wrong.
        assert_ne!(expected_organisms, 4 * opening_live as u128);
        assert_ne!(
            expected_parameters * opening_live as u128,
            expected_organisms * u128::from(opening_parameters)
        );
        assert_eq!(measured.input_organism_ticks, expected_organisms);
        assert_eq!(measured.input_parameter_ticks, expected_parameters);
        assert_eq!(world.digest(), oracle.digest());
        assert_eq!(equivalent_sweeps_per_s(150, 100.0, 2.0), "0.75");
        assert_eq!(equivalent_sweeps_per_s(0, 0.0, 2.0), "null");
    }
}
