//! Whole-tick throughput of the reference small-world preset, or of the
//! configuration a sixth argument names, under each `--controllers` choice,
//! the worlds stepped in rotating blocks in one process (the reference live
//! in the same invocation), every world's digest compared with the first's
//! after every block.
//!
//! `cargo run --release -p flife-backend-metal --example tick_throughput -- [workers] [ticks per block] [blocks] [warm-up ticks] [choices] [config]`,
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
//! keeps every choice's world alive and has no aggregate memory admission.

use std::num::NonZeroUsize;
use std::time::Instant;

use flife_backend_metal::{
    BackendBudget, ControllerChoice, DeviceOwner, DeviceTime, MetalBackend, MetalField,
    MetalSensors, MetalSettle, MetalUptake,
};
use flife_core::memory::MemoryAdmission;
use flife_core::{CoreError, ValidatedConfig};
use flife_engine::{Arrangement, NumericalProfile, Stepped, World};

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
    let mut world = World::found(
        config,
        Arrangement::FreeList,
        NumericalProfile::reference_f32()?,
    )?;
    world.set_cpu_workers(workers)?;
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
    evaluations: u128,
    parameter_evaluations: u128,
}

/// Step exactly the requested number of committed ticks and count the work they published.
fn block(world: &mut World, ticks: u64) -> Result<Measured, CoreError> {
    let start = Instant::now();
    let mut work = Measured::default();
    for _ in 0..ticks {
        match world.step()? {
            Stepped::Published(report) => {
                work.evaluations += report.evaluated as u128;
                work.parameter_evaluations += u128::from(report.evaluated_parameters);
            }
            other => {
                return Err(CoreError::StateConflict {
                    operation: "tick_throughput",
                    detail: format!("{other:?}"),
                });
            }
        }
    }
    work.seconds = start.elapsed().as_secs_f64();
    Ok(work)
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

fn main() -> Result<(), CoreError> {
    let mut args = std::env::args().skip(1);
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

    let mut entries = Vec::new();
    for name in choices.split(',') {
        match found(workers, name, &config) {
            Ok((mut world, owners, memory)) => {
                block(&mut world, warm)?;
                entries.push(Entry {
                    name: name.to_owned(),
                    memory,
                    warm_controller_ns: world.controller_report().device_nanoseconds,
                    warm_phases: phase_time(&owners),
                    world,
                    owners,
                    rates: Vec::new(),
                    measured: Measured::default(),
                });
            }
            Err(error) => eprintln!("{name}: left out: {error}"),
        }
    }
    if entries.is_empty() {
        return Err(CoreError::StateConflict {
            operation: "tick_throughput",
            detail: "no requested controller choice could run".to_owned(),
        });
    }
    let mut equal = true;
    for index in 0..blocks {
        // Rotate which world goes first, so none always runs warm.
        let count = entries.len();
        for offset in 0..count {
            let Some(entry) = entries.get_mut((index + offset) % count) else {
                continue;
            };
            let work = block(&mut entry.world, ticks)?;
            entry.rates.push(ticks as f64 / work.seconds);
            entry.measured.seconds += work.seconds;
            entry.measured.evaluations += work.evaluations;
            entry.measured.parameter_evaluations += work.parameter_evaluations;
        }
        if let Some((first, rest)) = entries.split_first() {
            let digest = first.world.digest();
            equal &= rest.iter().all(|entry| entry.world.digest() == digest);
        }
    }
    let baseline = entries
        .first()
        .map_or(f64::NAN, |entry| median(&entry.rates));
    let rows: Vec<String> = entries
        .iter()
        .map(|entry| {
            let report = entry.world.controller_report();
            let (sensors, field) = (entry.world.sensor_report(), entry.world.field_report());
            let uptake = entry.world.uptake_report();
            let settle = entry.world.settle_report();
            let phases = phase_time(&entry.owners);
            let rate = median(&entry.rates);
            format!(
                "{{\"choice\":\"{}\",\"ticks_per_s\":{rate:.3},\"cv_percent\":{:.2},\
                 \"ratio_to_first\":{:.3},\"samples\":{:?},\
                 \"headless_world_admission\":{{\"budget_bytes\":{},\"fixed_bytes\":{},\
                 \"backend_budget_bytes\":{},\"peak_bytes\":{}}},\
                 \"backend_resident_peak_bytes\":{},\"unbudgeted_phase_owners\":{},\
                 \"measured\":{{\"wall_seconds\":{},\"evaluations\":{},\"parameter_evaluations\":{},\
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
                entry.measured.seconds,
                entry.measured.evaluations,
                entry.measured.parameter_evaluations,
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
        })
        .collect();
    let live = entries
        .first()
        .map_or(0, |entry| entry.world.population().len());
    let compared = entries.len() > 1;
    let digest = entries
        .first()
        .map_or_else(String::new, |entry| entry.world.digest().to_hex());
    println!(
        "{{\"workers\":{workers},\"ticks_per_block\":{ticks},\"blocks\":{blocks},\"warm_up\":{warm},\
         \"co_resident_worlds\":{},\"process_memory_admitted\":false,\
         \"live\":{live},\"digests_compared\":{compared},\"digests_equal\":{equal},\"digest\":\"{digest}\",\"choices\":[{}]}}",
        entries.len(),
        rows.join(",")
    );
    if !equal {
        return Err(CoreError::StateConflict {
            operation: "tick_throughput",
            detail: "controller choices reached different world digests".to_owned(),
        });
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::median;

    #[test]
    fn median_averages_both_middle_samples_for_even_blocks() {
        assert_eq!(median(&[20.0, 100.0, 10.0, 30.0]), 25.0);
        assert_eq!(median(&[20.0, 10.0, 40.0]), 20.0);
        assert_eq!(median(&[3.0]), 3.0);
    }
}
