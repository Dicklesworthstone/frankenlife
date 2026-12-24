//! FL-039: related runs are compared at the same scientific boundaries,
//! including pending interventions, cancellations, and private continuation.

#![allow(
    clippy::expect_used,
    clippy::panic,
    reason = "integration test assertions"
)]

mod common;

use std::collections::BTreeSet;
use std::fs;
use std::num::NonZeroU64;
use std::path::{Path, PathBuf};
use std::process::Command as ProcessCommand;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Mutex, PoisonError};

use flife_cli::{
    BranchOptions, CATALOG_FILE, CompareOptions, ComparisonState, Disk, Injection, Introduction,
    MAX_COMPARISON_SAMPLES, RUN_SESSION, RegionFieldRemoval, RegionTrail, STORE_DIR,
    ScheduledCommand, StoreDurability, branch, branch_with_config, compare, compare_with_region,
    create, found, recover_at,
};
use flife_core::ids::CommandId;
use flife_core::{CoreError, RunConfig, Sha256Digest, Tick, ValidatedConfig, validate};
use flife_engine::{FieldCarrier, Intervention, RegionMeasurement, Stepped, World};
use flife_runtime::{
    Admission, Cancellation, Command, CommandBook, Durability, Journal as _, JournalRecord,
    SessionConfig, Target, checkpoint,
};
use flife_store::{CommandJournal, IndexedCheckpoint};
use serde_json::Value;

const PRESET: &str = include_str!("../../../presets/reference-small-world.toml");

// Library recovery opens store locks too. Keep this binary's CLI fork
// separate from every fixture, including locks opened inside the library.
static SERIAL: Mutex<()> = Mutex::new(());

fn fresh(name: &str) -> PathBuf {
    static NEXT: AtomicU64 = AtomicU64::new(0);
    Path::new(env!("CARGO_TARGET_TMPDIR")).join(format!(
        "flife-compare-{name}-{}-{}",
        std::process::id(),
        NEXT.fetch_add(1, Ordering::Relaxed)
    ))
}

fn config(mode: Durability) -> ValidatedConfig {
    let mut cfg = RunConfig::from_toml(PRESET).expect("preset");
    cfg.world.width = 16.0;
    cfg.world.height = 16.0;
    cfg.world.grid_width = 16;
    cfg.world.grid_height = 16;
    cfg.population.initial_count = 8;
    cfg.population.maximum_count = 64;
    cfg.population.initial_energy = 3.0;
    cfg.sources.count = 2;
    cfg.sources.power_per_source = 12.0;
    cfg.sources.sigma_world_units = 1.5;
    cfg.execution.cpu_workers = 1;
    cfg.execution.command_durability = match mode {
        Durability::Volatile => "volatile-in-memory",
        Durability::WriteAhead => "write-ahead-before-apply",
    }
    .into();
    cfg.persistence.retain_recent_checkpoints = 16;
    validate(cfg).expect("small paired ecology")
}

fn save(dir: &Path, world: &World, book: &CommandBook) -> u64 {
    let mut store =
        common::open_store(dir.join(STORE_DIR), StoreDurability::ProcessCrash).expect("store");
    let bytes = checkpoint(world, book).expect("checkpoint");
    let publication = store.publish(&bytes).expect("publish");
    let digest = store.verify(publication.sequence).expect("verify");
    let mut journal = CommandJournal::open(&dir.join(CATALOG_FILE)).expect("catalog");
    journal
        .open_run(book.session(), world.config().config_hash())
        .expect("bind run");
    journal
        .index_checkpoint(IndexedCheckpoint {
            sequence: publication.sequence,
            tick: world.tick(),
            epoch: world.epoch(),
            digest,
        })
        .expect("index");
    publication.sequence
}

fn parent(config: &ValidatedConfig) -> PathBuf {
    let dir = fresh("parent");
    create(&dir, config).expect("run directory");
    let limits = SessionConfig::from_config(RUN_SESSION, config).expect("limits");
    let mut world = found(config).expect("world");
    let mut book = CommandBook::new(RUN_SESSION, config.config_hash(), limits.command_capacity);
    book.set_durability(limits.durability);
    let command = Command {
        session: RUN_SESSION,
        id: CommandId::new(1),
        target: Target::At {
            tick: Tick::new(10),
            retarget: false,
        },
        expected_revision: Some(config.config_hash()),
        intervention: Intervention::InjectEnergy {
            cell: [4, 4],
            amount: 2.0,
        },
    };
    let Admission::Accepted {
        accepted,
        retry: false,
        ..
    } = book.admit(command, world.tick(), world.field().grid(), false)
    else {
        panic!("the inherited command is accepted");
    };
    let mut journal = CommandJournal::open(&dir.join(CATALOG_FILE)).expect("catalog");
    journal
        .open_run(RUN_SESSION, config.config_hash())
        .expect("open run");
    if limits.durability == Durability::WriteAhead {
        journal
            .append(&JournalRecord::Accepted { command, accepted })
            .expect("acceptance");
    }
    drop(journal);
    while world.tick().get() < 8 {
        let sealed = book.seal(world.tick()).expect("seal");
        let interventions: Vec<_> = sealed.iter().map(|(_, value)| *value).collect();
        let Stepped::Published(report) = world.step_with(&interventions).expect("step") else {
            panic!("small world must advance");
        };
        book.published(&report, &sealed).expect("book");
        if [4, 8].contains(&world.tick().get()) {
            save(&dir, &world, &book);
        }
    }
    dir
}

fn fork(parent: &Path, name: &str, tick: u64, commands: Vec<ScheduledCommand>) -> PathBuf {
    let dir = fresh(name);
    branch(
        parent,
        &dir,
        &BranchOptions {
            at: Some(tick),
            name: Some(name.into()),
            commands,
            durability: StoreDurability::ProcessCrash,
        },
    )
    .expect("branch");
    dir
}

fn treatment(parent: &Path) -> PathBuf {
    let dir = fork(
        parent,
        "intervention",
        4,
        vec![
            ScheduledCommand::Inject(Injection {
                tick: 6,
                cell: [3, 3],
                amount: 8.0,
            }),
            ScheduledCommand::Introduce(Introduction {
                tick: 8,
                cell: [5, 5],
                count: 2,
                energy: 3.0,
            }),
            ScheduledCommand::Inject(Injection {
                tick: 9,
                cell: [6, 6],
                amount: 1024.0,
            }),
        ],
    );
    // Save an independently constructed real cancellation history at tick 7.
    // The energy brush at 6 has applied; the large brush at 9 must never apply.
    let mut run = recover_at(&dir, 7).expect("reach cancellation boundary");
    assert!(matches!(
        run.book.cancel(CommandId::new(4), run.world.tick()),
        Cancellation::Cancelled { .. }
    ));
    if run.book.durability() == Durability::WriteAhead {
        let mut journal = CommandJournal::open(&dir.join(CATALOG_FILE)).expect("catalog");
        let history = journal
            .open_run(run.book.session(), run.config.config_hash())
            .expect("branch journal");
        for cursor in history.outcomes.len() as u64..run.book.outcome_cursor() {
            let (id, outcome) = run.book.outcome_at(cursor).expect("outcome");
            journal
                .append(&JournalRecord::Ended {
                    id,
                    outcome: outcome.clone(),
                })
                .expect("durable outcome");
        }
    }
    save(&dir, &run.world, &run.book);
    dir
}

fn held(dir: &Path, config: &ValidatedConfig) -> (String, Vec<(u64, Sha256Digest)>) {
    let mut journal = CommandJournal::open(&dir.join(CATALOG_FILE)).expect("catalog");
    let runs = journal.runs().expect("runs");
    let history = journal
        .open_run(runs[0].0, config.config_hash())
        .expect("history");
    let catalog = format!(
        "{runs:?} {history:?} {:?} {:?}",
        journal.lineage().expect("lineage"),
        journal.checkpoints().expect("index"),
    );
    let store =
        common::open_store(dir.join(STORE_DIR), StoreDurability::ProcessCrash).expect("store");
    let checkpoints = store
        .sequences()
        .expect("sequences")
        .into_iter()
        .map(|sequence| (sequence, store.verify(sequence).expect("checkpoint digest")))
        .collect();
    (catalog, checkpoints)
}

/// The oracle takes the known surviving interventions directly, without
/// a command book, saved history, historical cursor or comparison helpers.
fn direct_step(world: &mut World, treatment: bool) {
    let mut commands = Vec::new();
    match world.tick().get() {
        6 if treatment => commands.push(Intervention::InjectEnergy {
            cell: [3, 3],
            amount: 8.0,
        }),
        8 if treatment => commands.push(Intervention::IntroduceOrganisms {
            cell: [5, 5],
            count: 2,
            energy: 3.0,
        }),
        10 => commands.push(Intervention::InjectEnergy {
            cell: [4, 4],
            amount: 2.0,
        }),
        _ => {}
    }
    assert!(matches!(
        world.step_with(&commands).expect("reference step"),
        Stepped::Published(_)
    ));
}

fn assert_state(actual: ComparisonState, world: &World) {
    let lineages: BTreeSet<_> = world.population().iter().map(|row| row.lineage).collect();
    let founders = world
        .population()
        .iter()
        .filter(|row| row.parent.is_none())
        .count() as u64;
    let parameters: u64 = world
        .population()
        .iter_with_genomes()
        .map(|(_, genome)| genome.expect("live genome").parameters().len() as u64)
        .sum();
    assert_eq!(actual.counts.live, world.population().len() as u64);
    assert_eq!(actual.counts.founders_alive, founders);
    assert_eq!(
        actual.counts.descendants_alive,
        actual.counts.live - founders
    );
    assert_eq!(actual.counts.lineages_alive, lineages.len() as u64);
    assert_eq!(actual.counts.neural_parameters, parameters);
    assert_eq!(
        actual.counts.max_generation,
        world
            .population()
            .iter()
            .map(|row| u64::from(row.generation.get()))
            .max()
            .unwrap_or(0)
    );
    let nutrient: f64 = world.field().energy().iter().map(|&x| f64::from(x)).sum();
    let trail: Option<f64> = world
        .field()
        .trail_energy()
        .map(|plane| plane.iter().map(|&x| f64::from(x)).sum());
    let field = nutrient + trail.unwrap_or(0.0);
    let organisms: f64 = world.population().iter().map(|row| row.energy).sum();
    assert_eq!(actual.energy.field_carriers.nutrient, nutrient);
    assert_eq!(actual.energy.field_carriers.trail, trail);
    assert!((actual.energy.field - field).abs() < 1e-10);
    assert!((actual.energy.organisms - organisms).abs() < 1e-10);
    assert_eq!(actual.energy.total, world.ledger().holdings().total());
    assert_eq!(actual.energy.injected, world.ledger().report().injected);
    assert_eq!(actual.energy.removed, world.ledger().report().removed);
    assert_eq!(actual.energy.dissipated, world.ledger().report().dissipated);
    assert_eq!(actual.energy.residual, world.ledger().report().residual);
    assert_eq!(actual.faulted, world.fault().is_some());
}

/// Check emitted values against measurements from independently stepped worlds.
fn assert_region_sample(sample: &Value, left: RegionMeasurement, right: RegionMeasurement) {
    assert_eq!(left.tick, right.tick);
    assert_eq!(sample["tick"], left.tick.get());
    let holdings = |reading: RegionMeasurement| {
        serde_json::json!({
            "organisms": reading.organisms,
            "lineages": reading.lineages,
            "cells": reading.cells,
            "organism_energy": reading.organism_energy,
            "field_energy": reading.field_energy,
            "field_carriers": {
                "nutrient": reading.carrier_energy.nutrient,
                "trail": reading.carrier_energy.trail,
            },
            "total_energy": reading.organism_energy + reading.field_energy,
        })
    };
    assert_eq!(sample["control"], holdings(left));
    assert_eq!(sample["treatment"], holdings(right));
    let delta = |before: u64, after: u64| i128::from(after) - i128::from(before);
    assert_eq!(
        sample["difference"],
        serde_json::json!({
            "organisms": delta(left.organisms, right.organisms),
            "lineages": delta(left.lineages, right.lineages),
            "cells": delta(left.cells, right.cells),
            "organism_energy": right.organism_energy - left.organism_energy,
            "field_energy": right.field_energy - left.field_energy,
            "field_carriers": {
                "nutrient": right.carrier_energy.nutrient - left.carrier_energy.nutrient,
                "trail": right.carrier_energy.trail.zip(left.carrier_energy.trail)
                    .map(|(after, before)| after - before),
            },
            "total_energy": (right.organism_energy + right.field_energy)
                - (left.organism_energy + left.field_energy),
        })
    );
}

#[test]
fn region_comparison_replays_interventions_across_the_torus_seam() {
    let _serial = SERIAL.lock().unwrap_or_else(PoisonError::into_inner);
    let config = config(Durability::WriteAhead);
    let parent = parent(&config);
    let control = fork(&parent, "seam-control", 4, vec![]);
    let treatment = fork(
        &parent,
        "seam-treatment",
        4,
        vec![
            ScheduledCommand::Introduce(Introduction {
                tick: 6,
                cell: [15, 0],
                count: 2,
                energy: 3.0,
            }),
            ScheduledCommand::Inject(Injection {
                tick: 6,
                cell: [8, 8],
                amount: 64.0,
            }),
            ScheduledCommand::Inject(Injection {
                tick: 8,
                cell: [0, 15],
                amount: 8.0,
            }),
        ],
    );
    let before = (held(&control, &config), held(&treatment, &config));
    let command = |disk: &str| {
        common::output(
            ProcessCommand::new(env!("CARGO_BIN_EXE_flife"))
                .arg("compare")
                .arg(&control)
                .arg(&treatment)
                .args([
                    "--at", "4", "--until", "9", "--every", "3", "--region", disk,
                ]),
        )
    };
    let output = command("0.5,0.5,2");
    assert!(output.status.success(), "{output:?}");
    let output: Value = serde_json::from_slice(&output.stdout).expect("comparison JSON");
    let region = &output["region"];
    assert_eq!(region["center"], serde_json::json!([0.5, 0.5]));
    assert_eq!(region["radius"], 2.0);
    let samples = region["samples"].as_array().expect("regional trajectory");
    assert_eq!(samples.len(), 3);
    let options = CompareOptions {
        at: 4,
        until: Some(9),
        every: NonZeroU64::new(3).expect("interval"),
    };
    let disk = Disk {
        center: [0.5, 0.5],
        radius: 2.0,
    };
    let reversed =
        compare_with_region(&treatment, &control, &options, Some(disk)).expect("reversed regions");
    let reversed = serde_json::to_value(reversed.region.expect("region")).expect("JSON");
    let mut left = found(&config).expect("direct control");
    let mut right = found(&config).expect("direct treatment");
    for (index, tick) in [4, 7, 9].into_iter().enumerate() {
        while left.tick().get() < tick {
            direct_step(&mut left, false);
            let commands: &[Intervention] = match right.tick().get() {
                6 => &[
                    Intervention::IntroduceOrganisms {
                        cell: [15, 0],
                        count: 2,
                        energy: 3.0,
                    },
                    Intervention::InjectEnergy {
                        cell: [8, 8],
                        amount: 64.0,
                    },
                ],
                8 => &[Intervention::InjectEnergy {
                    cell: [0, 15],
                    amount: 8.0,
                }],
                _ => &[],
            };
            assert!(matches!(
                right.step_with(commands).expect("direct treatment tick"),
                Stepped::Published(_)
            ));
        }
        let a = left.measure_region(disk.center, disk.radius).expect("disk");
        let b = right
            .measure_region(disk.center, disk.radius)
            .expect("disk");
        // The integer lattice disk of radius two has 13 centres across both seams.
        assert_eq!((a.cells, b.cells), (13, 13));
        assert_region_sample(&samples[index], a, b);
        assert_region_sample(&reversed["samples"][index], b, a);
        assert_eq!(output["samples"][index]["tick"], tick);
        if tick == 7 {
            assert!(
                b.organisms > a.organisms,
                "includes founders across the x seam"
            );
            assert!(b.lineages > a.lineages);
            assert!(
                b.field_energy - a.field_energy < 32.0,
                "distant injection is outside"
            );
        }
    }
    assert_eq!(output["control"]["end_digest"], left.digest().to_hex());
    assert_eq!(output["treatment"]["end_digest"], right.digest().to_hex());
    for invalid in ["16,0,2", "0,0,9", "0,0,NaN"] {
        let refused = command(invalid);
        assert!(!refused.status.success(), "accepted invalid disk {invalid}");
        assert!(refused.stdout.is_empty());
    }
    assert_eq!(before, (held(&control, &config), held(&treatment, &config)));
}

#[test]
fn carrier_comparison_reports_signed_independent_holdings_after_saved_perturbations() {
    let _serial = SERIAL.lock().unwrap_or_else(PoisonError::into_inner);
    let mut raw = config(Durability::WriteAhead).config().clone();
    raw.model = "field-ecology-v2".into();
    raw.field_initialization.energy_per_cell = 8.0;
    raw.v2 = Some(flife_core::V2Config {
        profile: "minimal".into(),
        enabled_features: vec!["dual-carrier-trails".into()],
        ..Default::default()
    });
    let config = validate(raw).expect("small dual-carrier ecology");
    let parent = parent(&config);
    let trail = ScheduledCommand::TrailRegion(RegionTrail {
        tick: 4,
        center: [0.5, 0.5],
        radius: 1.0,
        amount: 64.0,
        direction: [0.0; 8],
    });
    let control = fork(&parent, "carrier-control", 4, vec![trail]);
    let treatment = fork(
        &parent,
        "carrier-treatment",
        4,
        vec![
            trail,
            ScheduledCommand::RemoveFieldRegion(RegionFieldRemoval {
                tick: 4,
                carrier: FieldCarrier::Trail,
                center: [0.5, 0.5],
                radius: 2.0,
                fraction: 1.0,
            }),
            ScheduledCommand::Inject(Injection {
                tick: 4,
                cell: [0, 0],
                amount: 64.0,
            }),
        ],
    );
    let before = (held(&control, &config), held(&treatment, &config));
    let options = CompareOptions {
        at: 4,
        until: Some(7),
        every: NonZeroU64::MIN,
    };
    let disk = Disk {
        center: [0.5, 0.5],
        radius: 2.0,
    };
    let paired = compare_with_region(&control, &treatment, &options, Some(disk))
        .expect("carrier comparison");
    let region = paired.region.as_ref().expect("regional trajectory");
    assert_eq!(region.samples.len(), 4);
    assert_eq!(paired.samples.len(), 4);
    let mut left = found(&config).expect("direct control");
    let mut right = found(&config).expect("direct treatment");
    for (sample, local) in paired.samples.iter().zip(&region.samples) {
        while left.tick().get() < sample.tick {
            for (world, treated) in [(&mut left, false), (&mut right, true)] {
                let mut commands = Vec::new();
                if world.tick().get() == 4 {
                    // Independent of ScheduledCommand's conversion and saved replay.
                    commands.push(Intervention::InjectTrailRegion {
                        center: [0.5, 0.5],
                        radius: 1.0,
                        amount: 64.0,
                        direction: [0.0; 8],
                    });
                    if treated {
                        commands.push(Intervention::RemoveFieldRegion {
                            carrier: FieldCarrier::Trail,
                            center: [0.5, 0.5],
                            radius: 2.0,
                            fraction: 1.0,
                        });
                        commands.push(Intervention::InjectEnergy {
                            cell: [0, 0],
                            amount: 64.0,
                        });
                    }
                }
                assert!(matches!(
                    world.step_with(&commands).expect("direct carrier tick"),
                    Stepped::Published(_)
                ));
            }
        }
        assert_state(sample.control, &left);
        assert_state(sample.treatment, &right);
        let a = left.measure_region(disk.center, disk.radius).expect("disk");
        let b = right
            .measure_region(disk.center, disk.radius)
            .expect("disk");
        assert_region_sample(&serde_json::to_value(local).expect("JSON"), a, b);
        if sample.tick == 5 {
            assert!(b.carrier_energy.nutrient > a.carrier_energy.nutrient);
            assert!(
                b.carrier_energy.trail.expect("trail") < a.carrier_energy.trail.expect("trail")
            );
        }
        let control_energy = sample.control.energy.field_carriers;
        let treatment_energy = sample.treatment.energy.field_carriers;
        let difference = sample.energy_difference.field_carriers;
        assert_eq!(
            difference.nutrient,
            treatment_energy.nutrient - control_energy.nutrient
        );
        assert_eq!(
            difference.trail,
            Some(treatment_energy.trail.expect("trail") - control_energy.trail.expect("trail"))
        );
        if sample.tick == 5 {
            assert!(
                difference.nutrient > 0.0,
                "the nutrient injection remains visible"
            );
            assert!(
                difference.trail.expect("trail") < 0.0,
                "the trail removal remains visible"
            );
        }
    }
    assert_eq!(paired.control.end_digest, left.digest().to_hex());
    assert_eq!(paired.treatment.end_digest, right.digest().to_hex());
    let reversed = compare(&treatment, &control, &options).expect("reverse carrier comparison");
    for (forward, reverse) in paired.samples.iter().zip(&reversed.samples) {
        let difference = forward.energy_difference.field_carriers;
        let reversed = reverse.energy_difference.field_carriers;
        assert_eq!(difference.nutrient, -reversed.nutrient);
        assert_eq!(difference.trail, reversed.trail.map(|energy| -energy));
    }
    assert_eq!(before, (held(&control, &config), held(&treatment, &config)));
}

#[test]
fn aligned_branch_metrics_replay_cancellation_and_continue_without_changing_saved_runs() {
    let _serial = SERIAL.lock().unwrap_or_else(PoisonError::into_inner);
    for mode in [Durability::Volatile, Durability::WriteAhead] {
        let config = config(mode);
        let parent = parent(&config);
        let control = fork(&parent, "control", 4, Vec::new());
        let treatment = treatment(&parent);
        let parent_before = held(&parent, &config);
        let before = (held(&control, &config), held(&treatment, &config));
        let options = CompareOptions {
            at: 4,
            until: Some(13),
            every: NonZeroU64::new(2).expect("interval"),
        };
        let paired = compare(&control, &treatment, &options).expect("paired observations");
        assert_eq!(paired.schema, flife_cli::COMPARISON_SCHEMA);
        assert_eq!(paired.fork.tick, 4);
        assert_eq!(paired.config_hash, Some(config.config_hash().to_hex()));
        assert_ne!(paired.control.session, paired.treatment.session);
        assert_eq!(
            paired
                .samples
                .iter()
                .map(|sample| sample.tick)
                .collect::<Vec<_>>(),
            [4, 6, 8, 10, 12, 13]
        );
        let mut left = found(&config).expect("direct control");
        let mut right = found(&config).expect("direct intervention");
        for sample in &paired.samples {
            while left.tick().get() < sample.tick {
                direct_step(&mut left, false);
                direct_step(&mut right, true);
            }
            assert_state(sample.control, &left);
            assert_state(sample.treatment, &right);
            assert_eq!(
                sample.count_difference.live,
                right.population().len() as i128 - left.population().len() as i128
            );
            assert_eq!(
                sample.energy_difference.injected,
                right.ledger().report().injected - left.ledger().report().injected
            );
            if sample.tick <= 6 {
                assert_eq!(sample.control, sample.treatment);
            }
            if sample.tick == 4 {
                assert_eq!(paired.control.start_digest, left.digest().to_hex());
                assert_eq!(paired.treatment.start_digest, right.digest().to_hex());
            }
        }
        assert_eq!(paired.control.end_digest, left.digest().to_hex());
        assert_eq!(paired.treatment.end_digest, right.digest().to_hex());
        assert_ne!(paired.control.end_digest, paired.treatment.end_digest);
        assert_eq!(before, (held(&control, &config), held(&treatment, &config)));

        // The saved parent is the same control without a redundant branch.
        // Its retained checkpoint proves the exact origin, and the child's
        // later cancellation must still replay at its original boundary.
        let from_parent = compare(&parent, &treatment, &options).expect("parent and child");
        assert_eq!(from_parent.fork, paired.fork);
        assert_eq!(from_parent.control.session, RUN_SESSION.get());
        assert_eq!(from_parent.samples, paired.samples);
        assert_eq!(from_parent.control.end_digest, paired.control.end_digest);
        assert_eq!(from_parent.treatment, paired.treatment);
        let to_parent = compare(&treatment, &parent, &options).expect("child and parent");
        for (forward, reverse) in from_parent.samples.iter().zip(&to_parent.samples) {
            assert_eq!(forward.control, reverse.treatment);
            assert_eq!(forward.treatment, reverse.control);
            assert_eq!(
                forward.count_difference.live,
                -reverse.count_difference.live
            );
            assert_eq!(
                forward.energy_difference.injected,
                -reverse.energy_difference.injected
            );
        }
        assert_eq!(parent_before, held(&parent, &config));

        let repeated = compare(&control, &treatment, &options).expect("repeat");
        assert_eq!(
            serde_json::to_vec(&paired).expect("JSON"),
            serde_json::to_vec(&repeated).expect("JSON")
        );
        let swapped = compare(&treatment, &control, &options).expect("reverse pair");
        for (forward, reverse) in paired.samples.iter().zip(&swapped.samples) {
            assert_eq!(forward.control, reverse.treatment);
            assert_eq!(forward.treatment, reverse.control);
            assert_eq!(
                forward.count_difference.live,
                -reverse.count_difference.live
            );
            assert_eq!(
                forward.energy_difference.injected,
                -reverse.energy_difference.injected
            );
        }

        let command = common::output(
            ProcessCommand::new(env!("CARGO_BIN_EXE_flife"))
                .arg("compare")
                .arg(&control)
                .arg(&treatment)
                .args(["--at", "4", "--until", "13", "--every", "2"]),
        );
        assert!(command.status.success(), "{:?}", command);
        let output: Value = serde_json::from_slice(&command.stdout).expect("one JSON record");
        assert!(output.get("region").is_none(), "legacy comparison shape");
        assert_eq!(output, serde_json::to_value(&paired).expect("library JSON"));
        assert_eq!(before, (held(&control, &config), held(&treatment, &config)));

        let command = common::output(
            ProcessCommand::new(env!("CARGO_BIN_EXE_flife"))
                .arg("compare")
                .arg(&parent)
                .arg(&treatment)
                .args(["--at", "4", "--until", "13", "--every", "2"]),
        );
        assert!(command.status.success(), "{command:?}");
        let output: Value = serde_json::from_slice(&command.stdout).expect("one JSON record");
        assert_eq!(
            output,
            serde_json::to_value(&from_parent).expect("parent JSON")
        );
        assert_eq!(parent_before, held(&parent, &config));
    }
}

#[test]
fn parameter_branches_preserve_the_fork_and_compare_each_revision_with_its_own_dynamics() {
    let _serial = SERIAL.lock().unwrap_or_else(PoisonError::into_inner);
    for mode in [Durability::Volatile, Durability::WriteAhead] {
        let config = config(mode);
        let parent = parent(&config);
        let parent_before = held(&parent, &config);
        let control = fork(&parent, "same-name", 4, Vec::new());
        let mut changed = config.config().clone();
        changed.costs.basal_energy_per_second = 0.0;
        changed.costs.neural_energy_per_parameter_evaluation = 0.0;
        changed.emission.maximum_fractional_rate_per_second = 0.0;
        let changed = validate(changed).expect("compatible ecological controls");
        let changed_keys = [
            "costs.basal_energy_per_second",
            "costs.neural_energy_per_parameter_evaluation",
            "emission.maximum_fractional_rate_per_second",
        ];
        let config_file = fresh("parameter-config").with_extension("toml");
        fs::write(&config_file, changed.canonical_toml()).expect("child configuration");
        let treatment = fresh("parameter-treatment");
        let command = common::output(
            ProcessCommand::new(env!("CARGO_BIN_EXE_flife"))
                .arg("branch")
                .arg(&parent)
                .arg(&treatment)
                .arg("--config")
                .arg(&config_file)
                .args([
                    "--at",
                    "4",
                    "--name",
                    "same-name",
                    "--checkpoint-durability",
                    "process-crash",
                ]),
        );
        assert!(command.status.success(), "{command:?}");
        let made: Value = serde_json::from_slice(&command.stdout).expect("branch record");
        assert_eq!(made["config_hash"], changed.config_hash().to_hex());
        assert_eq!(made["parent"]["config_hash"], config.config_hash().to_hex());
        assert_eq!(made["parameter_changes"], serde_json::json!(changed_keys));
        assert!(made["chunks"]["linked"].as_u64().expect("linked chunks") > 0);
        let before = (held(&control, &config), held(&treatment, &changed));
        let options = CompareOptions {
            at: 4,
            until: Some(13),
            every: NonZeroU64::new(2).expect("interval"),
        };
        let paired = compare(&control, &treatment, &options).expect("parameter comparison");
        assert_eq!(paired.config_hash, None);
        assert_eq!(
            paired.model.as_deref(),
            Some(config.config().model.as_str())
        );
        assert_eq!(paired.control.model, config.config().model);
        assert_eq!(paired.treatment.model, config.config().model);
        assert_eq!(paired.parameter_changes, changed_keys);
        assert_eq!(paired.control.config_hash, config.config_hash().to_hex());
        assert_eq!(paired.treatment.config_hash, changed.config_hash().to_hex());
        assert_ne!(
            paired.control.session, paired.treatment.session,
            "revision identifies the child"
        );
        assert_eq!(paired.control.start_digest, paired.treatment.start_digest);
        assert_eq!(made["digest"], paired.control.start_digest);
        assert_eq!(paired.samples[0].control, paired.samples[0].treatment);
        let json = serde_json::to_value(&paired).expect("comparison JSON");
        assert!(
            json.get("config_hash").is_none(),
            "no invented common revision"
        );

        // The oracle begins from the same founding configuration and
        // changes rules only at the fork. Its surviving interventions are
        // applied directly, independently of the replay and comparison code.
        let mut left = found(&config).expect("direct control");
        let mut right = found(&config).expect("direct treatment");
        for _ in 0..4 {
            direct_step(&mut left, false);
            direct_step(&mut right, false);
        }
        right
            .reconfigure_branch(&changed)
            .expect("change rules at fork");
        for sample in &paired.samples {
            while left.tick().get() < sample.tick {
                direct_step(&mut left, false);
                direct_step(&mut right, false);
            }
            assert_state(sample.control, &left);
            assert_state(sample.treatment, &right);
        }
        assert_eq!(paired.control.end_digest, left.digest().to_hex());
        assert_eq!(paired.treatment.end_digest, right.digest().to_hex());
        assert_ne!(paired.control.end_digest, paired.treatment.end_digest);
        let last = paired.samples.last().expect("final pair");
        assert!(
            last.energy_difference.dissipated < 0.0,
            "the child pays reduced costs"
        );
        assert_eq!(
            last.energy_difference.injected, 0.0,
            "the inherited revision-bound brush still applies"
        );
        assert!(last.control.energy.injected > paired.samples[0].control.energy.injected);

        let ancestral = compare(&parent, &treatment, &options).expect("parent and changed child");
        assert_eq!(ancestral.samples, paired.samples);
        let reversed = compare(&treatment, &parent, &options).expect("changed child and parent");
        for (forward, reverse) in paired.samples.iter().zip(&reversed.samples) {
            assert_eq!(forward.control, reverse.treatment);
            assert_eq!(forward.treatment, reverse.control);
            assert_eq!(
                forward.energy_difference.dissipated,
                -reverse.energy_difference.dissipated
            );
        }
        assert_eq!(
            before,
            (held(&control, &config), held(&treatment, &changed))
        );
        assert_eq!(parent_before, held(&parent, &config));

        // A second fork can restore the original parameters without
        // altering either ancestor or dropping its revision-bound history.
        let restored = fresh("restored-parameters");
        branch_with_config(
            &treatment,
            &restored,
            &BranchOptions {
                at: Some(4),
                name: Some("restored".into()),
                commands: Vec::new(),
                durability: StoreDurability::ProcessCrash,
            },
            Some(&config),
        )
        .expect("restore original rates at another fork");
        let restored_pair = compare(&control, &restored, &options).expect("same parameters again");
        assert!(restored_pair.parameter_changes.is_empty());
        assert_eq!(
            restored_pair.config_hash,
            Some(config.config_hash().to_hex())
        );
        assert_eq!(
            restored_pair.control.end_digest,
            restored_pair.treatment.end_digest
        );

        let resumed = common::output(
            ProcessCommand::new(env!("CARGO_BIN_EXE_flife"))
                .arg("resume")
                .arg(&treatment)
                .args([
                    "--until",
                    "13",
                    "--every",
                    "0",
                    "--checkpoint-durability",
                    "process-crash",
                ]),
        );
        assert!(resumed.status.success(), "{resumed:?}");
        let resumed = recover_at(&treatment, 13).expect("committed parameter branch");
        assert_eq!(resumed.world.digest().to_hex(), paired.treatment.end_digest);
        assert_eq!(resumed.book.revision(), changed.config_hash());
    }
}

#[test]
fn scientific_control_branches_compare_models_and_resume_inherited_commands() {
    let _serial = SERIAL.lock().unwrap_or_else(PoisonError::into_inner);
    for mode in [Durability::Volatile, Durability::WriteAhead] {
        for (v2, model) in [
            (
                false,
                flife_core::model::FIELD_ECOLOGY_V1_SHUFFLED_DECISIONS,
            ),
            (true, flife_core::model::FIELD_ECOLOGY_V2_CHEMISTRY_ONLY),
        ] {
            let mut cfg = config(mode).config().clone();
            cfg.population.initial_energy = 6.0;
            cfg.population.capacity_policy = "refuse-excess-births-v1".into();
            cfg.controller.hidden_widths = vec![8];
            cfg.controller.evaluation_interval_ticks = 2;
            cfg.architecture_mutation.enabled = false;
            cfg.reproduction.maximum_attempt_rate_per_second = 1_000_000.0;
            cfg.reproduction.cooldown_seconds = 0.03125;
            if v2 {
                cfg.model = flife_core::model::FIELD_ECOLOGY_V2.into();
                flife_core::apply_feature_overrides(
                    &mut cfg,
                    &[
                        flife_core::FeatureOverride::V1Compat,
                        flife_core::FeatureOverride::Enable("epigenetic-recurrence".into()),
                    ],
                )
                .expect("recurrent V2 ecology");
            }
            let config = validate(cfg).expect("parent configuration");
            let parent = parent(&config);
            assert!(
                recover_at(&parent, 8)
                    .expect("evolved parent")
                    .world
                    .population()
                    .iter()
                    .any(|organism| organism.parent.is_some()),
                "the experiment starts with descendants"
            );
            let control = fork(&parent, "control", 8, Vec::new());
            let mut changed = config.config().clone();
            changed.model = model.into();
            let changed = validate(changed).expect("compatible scientific control");
            let treatment = fresh("model-control");
            let config_file = fresh("model-config").with_extension("toml");
            fs::write(&config_file, changed.canonical_toml()).expect("child configuration");
            let made = common::output(
                ProcessCommand::new(env!("CARGO_BIN_EXE_flife"))
                    .arg("branch")
                    .arg(&parent)
                    .arg(&treatment)
                    .arg("--config")
                    .arg(&config_file)
                    .args([
                        "--at",
                        "8",
                        "--name",
                        "control",
                        "--checkpoint-durability",
                        "process-crash",
                    ]),
            );
            assert!(made.status.success(), "{model}: {made:?}");
            let made: Value = serde_json::from_slice(&made.stdout).expect("branch record");
            assert_eq!(made["parameter_changes"], serde_json::json!(["model"]));
            assert_eq!(made["config_hash"], changed.config_hash().to_hex());
            assert_eq!(made["parent"]["config_hash"], config.config_hash().to_hex());
            let before = (
                held(&parent, &config),
                held(&control, &config),
                held(&treatment, &changed),
            );
            let options = CompareOptions {
                at: 8,
                until: Some(13),
                every: NonZeroU64::new(2).expect("interval"),
            };
            let paired = compare(&control, &treatment, &options).expect("model comparison");
            assert_eq!(paired.model, None);
            assert_eq!(paired.config_hash, None);
            assert_eq!(paired.parameter_changes, ["model"]);
            assert_eq!(paired.control.model, config.config().model);
            assert_eq!(paired.treatment.model, model);
            assert_ne!(paired.control.session, paired.treatment.session);
            assert_eq!(paired.control.start_digest, paired.treatment.start_digest);
            assert_eq!(paired.samples[0].control, paired.samples[0].treatment);
            let json = serde_json::to_value(&paired).expect("comparison JSON");
            assert!(json.get("model").is_none(), "no invented common model");
            assert_eq!(json["control"]["model"], config.config().model);
            assert_eq!(json["treatment"]["model"], model);

            // Independent stepping keeps the parent's revision-bound brush
            // at tick 10, changing only the treatment's rules at the fork.
            let mut left = found(&config).expect("direct control");
            let mut right = found(&config).expect("direct treatment");
            for _ in 0..8 {
                direct_step(&mut left, false);
                direct_step(&mut right, false);
            }
            right.reconfigure_branch(&changed).expect("control at fork");
            for sample in &paired.samples {
                while left.tick().get() < sample.tick {
                    direct_step(&mut left, false);
                    direct_step(&mut right, false);
                }
                assert_state(sample.control, &left);
                assert_state(sample.treatment, &right);
            }
            assert_eq!(paired.control.end_digest, left.digest().to_hex());
            assert_eq!(paired.treatment.end_digest, right.digest().to_hex());
            assert_ne!(paired.control.end_digest, paired.treatment.end_digest);
            assert!(
                paired.samples.last().expect("last").control.energy.injected
                    > paired.samples[0].control.energy.injected
            );
            assert_eq!(
                paired
                    .samples
                    .last()
                    .expect("last")
                    .energy_difference
                    .injected,
                0.0
            );
            let reversed = compare(&treatment, &control, &options).expect("reverse comparison");
            assert_eq!(reversed.control.model, model);
            assert_eq!(reversed.treatment.model, config.config().model);
            for (forward, reverse) in paired.samples.iter().zip(&reversed.samples) {
                assert_eq!(forward.control, reverse.treatment);
                assert_eq!(forward.treatment, reverse.control);
            }
            assert_eq!(
                before,
                (
                    held(&parent, &config),
                    held(&control, &config),
                    held(&treatment, &changed)
                )
            );

            let resumed = common::output(
                ProcessCommand::new(env!("CARGO_BIN_EXE_flife"))
                    .arg("resume")
                    .arg(&treatment)
                    .args([
                        "--until",
                        "13",
                        "--every",
                        "0",
                        "--checkpoint-durability",
                        "process-crash",
                    ]),
            );
            assert!(resumed.status.success(), "{model}: {resumed:?}");
            let resumed = recover_at(&treatment, 13).expect("continued scientific control");
            assert_eq!(resumed.config.config().model, model);
            assert_eq!(resumed.book.revision(), changed.config_hash());
            assert_eq!(resumed.world.digest().to_hex(), paired.treatment.end_digest);
        }
    }
}

#[test]
fn incompatible_branch_parameters_fail_before_creating_a_destination() {
    let _serial = SERIAL.lock().unwrap_or_else(PoisonError::into_inner);
    let config = config(Durability::Volatile);
    let parent = parent(&config);
    let original = held(&parent, &config);
    type ConfigChange = (&'static str, fn(&mut RunConfig));
    let changes: &[ConfigChange] = &[
        ("seed", |config| config.seed += 1),
        ("model", |config| {
            config.model = flife_core::model::FIELD_ECOLOGY_V1_UNGATED_MOTION.into();
        }),
        ("controller.evaluation_interval_ticks", |config| {
            config.controller.evaluation_interval_ticks += 1
        }),
        ("world.tick_denominator", |config| {
            config.world.tick_denominator *= 2
        }),
        ("controller.hidden_widths", |config| {
            config.controller.hidden_widths = vec![8]
        }),
    ];
    for (key, change) in changes {
        let mut changed = config.config().clone();
        changed.emission.maximum_fractional_rate_per_second = 0.0;
        change(&mut changed);
        let changed = validate(changed).expect("valid founding configuration");
        let destination = fresh("refused-parameter-branch");
        let result = branch_with_config(
            &parent,
            &destination,
            &BranchOptions {
                at: Some(4),
                name: Some("refused".into()),
                commands: Vec::new(),
                durability: StoreDurability::ProcessCrash,
            },
            Some(&changed),
        );
        assert!(
            matches!(result, Err(CoreError::StateConflict { detail, .. }) if detail.contains(key)),
            "{key}"
        );
        assert!(!destination.exists());
    }
    assert_eq!(original, held(&parent, &config));
}

#[test]
fn cousins_and_deeper_descendants_replay_from_their_own_forks() {
    let _serial = SERIAL.lock().unwrap_or_else(PoisonError::into_inner);
    for mode in [Durability::Volatile, Durability::WriteAhead] {
        let config = config(mode);
        let parent = parent(&config);
        let control = fork(&parent, "control", 4, Vec::new());
        let treatment = treatment(&parent);
        let later = recover_at(&control, 8).expect("control at later checkpoint");
        save(&control, &later.world, &later.book);
        drop(later);
        let left = fork(&control, "left-grandchild", 8, Vec::new());
        let right = fork(&treatment, "right-grandchild", 7, Vec::new());
        let before = (held(&left, &config), held(&right, &config));
        let options = CompareOptions {
            at: 8,
            until: Some(13),
            every: NonZeroU64::new(2).expect("interval"),
        };
        let paired = compare(&left, &right, &options).expect("cousins with a common checkpoint");
        assert_eq!(paired.fork.parent, RUN_SESSION.get());
        assert_eq!(paired.fork.tick, 4);
        assert_eq!(
            paired.control.checkpoint.as_ref().expect("checkpoint").tick,
            8
        );
        assert_eq!(
            paired
                .treatment
                .checkpoint
                .as_ref()
                .expect("checkpoint")
                .tick,
            7
        );
        let mut direct_control = found(&config).expect("direct control");
        let mut direct_treatment = found(&config).expect("direct treatment");
        for sample in &paired.samples {
            while direct_control.tick().get() < sample.tick {
                direct_step(&mut direct_control, false);
                direct_step(&mut direct_treatment, true);
            }
            assert_state(sample.control, &direct_control);
            assert_state(sample.treatment, &direct_treatment);
        }
        assert_eq!(paired.control.end_digest, direct_control.digest().to_hex());
        assert_eq!(
            paired.treatment.end_digest,
            direct_treatment.digest().to_hex()
        );
        let ancestor = compare(&parent, &right, &options).expect("ancestor and grandchild");
        assert_eq!(ancestor.samples, paired.samples);
        assert_eq!(ancestor.fork, paired.fork);
        let direct_parent = compare(&treatment, &right, &options).expect("nested parent and child");
        assert_eq!(direct_parent.fork.tick, 7);
        assert!(
            direct_parent
                .samples
                .iter()
                .all(|sample| sample.control == sample.treatment)
        );
        assert!(matches!(
            compare(&left, &right, &CompareOptions { at: 7, ..options }),
            Err(CoreError::StateConflict { .. })
        ));
        assert!(matches!(
            compare(&parent, &right, &CompareOptions { at: 6, ..options }),
            Err(CoreError::StateConflict { .. })
        ));
        assert_eq!(before, (held(&left, &config), held(&right, &config)));
    }
}

#[test]
fn an_ancestor_needs_the_exact_intact_checkpoint_not_only_a_session_id_or_index_row() {
    let _serial = SERIAL.lock().unwrap_or_else(PoisonError::into_inner);
    let config = config(Durability::Volatile);
    let parent = parent(&config);
    let child = fork(&parent, "child", 4, Vec::new());
    let sibling = fork(&parent, "sibling", 4, Vec::new());
    let options = CompareOptions {
        at: 4,
        ..CompareOptions::default()
    };

    // Independent roots reuse RUN_SESSION and this one even has the same
    // configuration and checkpoint tick, but a different command closure.
    let unrelated = fresh("unrelated-root");
    create(&unrelated, &config).expect("unrelated run");
    let mut world = found(&config).expect("unrelated world");
    let limits = SessionConfig::from_config(RUN_SESSION, &config).expect("limits");
    let mut book = CommandBook::new(RUN_SESSION, config.config_hash(), limits.command_capacity);
    for _ in 0..4 {
        let sealed = book.seal(world.tick()).expect("seal");
        let Stepped::Published(report) = world.step().expect("step") else {
            panic!("small world must advance");
        };
        book.published(&report, &sealed).expect("book");
    }
    save(&unrelated, &world, &book);
    drop(world);
    assert!(matches!(
        compare(&unrelated, &child, &options),
        Err(CoreError::StateConflict { .. })
    ));

    compare(&parent, &child, &options).expect("intact exact parent checkpoint");
    let mut journal = CommandJournal::open(&parent.join(CATALOG_FILE)).expect("catalog");
    journal
        .open_run(RUN_SESSION, config.config_hash())
        .expect("bind parent");
    let checkpoint = journal
        .checkpoints()
        .expect("index")
        .into_iter()
        .find(|checkpoint| checkpoint.tick == Tick::new(4))
        .expect("fork checkpoint");
    drop(journal);
    let store = common::open_store(parent.join(STORE_DIR), StoreDurability::ProcessCrash)
        .expect("parent store");
    fs::write(
        store.manifest_path(checkpoint.sequence),
        b"damaged checkpoint",
    )
    .expect("damage parent fixture without changing the index");
    drop(store);
    assert!(matches!(
        compare(&parent, &child, &options),
        Err(CoreError::StateConflict { .. })
    ));
    // Both branches still carry the exact common fork and their own state.
    compare(&child, &sibling, &options).expect("siblings survive loss of the parent checkpoint");
}

#[test]
fn branch_comparisons_require_a_common_fork_and_valid_bounded_interval() {
    let _serial = SERIAL.lock().unwrap_or_else(PoisonError::into_inner);
    let config = config(Durability::Volatile);
    let parent = parent(&config);
    let left = fork(&parent, "left", 4, Vec::new());
    let right = fork(&parent, "right", 4, Vec::new());
    let later = fork(&parent, "later", 8, Vec::new());
    let one = CompareOptions {
        at: 9,
        ..CompareOptions::default()
    };
    let equal = compare(&left, &right, &one).expect("single aligned sample");
    assert_eq!(equal.samples.len(), 1);
    assert_eq!(equal.samples[0].control, equal.samples[0].treatment);
    assert_eq!(equal.control.end_digest, equal.treatment.end_digest);
    for (control, treatment) in [(&left, &left), (&left, &later)] {
        assert!(matches!(
            compare(control, treatment, &one),
            Err(CoreError::StateConflict { .. })
        ));
    }
    for options in [
        CompareOptions { at: 3, ..one },
        CompareOptions {
            until: Some(8),
            ..one
        },
    ] {
        assert!(matches!(
            compare(&left, &right, &options),
            Err(CoreError::StateConflict { .. })
        ));
    }
    let absent = fresh("absent");
    assert!(matches!(
        compare(
            &absent,
            &absent,
            &CompareOptions {
                at: 0,
                until: Some(MAX_COMPARISON_SAMPLES),
                every: NonZeroU64::MIN,
            }
        ),
        Err(CoreError::BudgetExhausted { .. })
    ));
    assert!(!absent.exists());
    assert!(matches!(
        compare(
            &absent,
            &absent,
            &CompareOptions {
                at: 0,
                until: Some(u64::MAX),
                every: NonZeroU64::MIN,
            }
        ),
        Err(CoreError::Overflow { .. })
    ));
    let held = common::open_store(left.join(STORE_DIR), StoreDurability::ProcessCrash)
        .expect("active writer");
    assert!(matches!(
        compare(&left, &right, &one),
        Err(CoreError::StateConflict { .. })
    ));
    drop(held);
}

#[test]
fn a_damaged_state_checkpoint_falls_back_without_fabricating_comparison_history() {
    let _serial = SERIAL.lock().unwrap_or_else(PoisonError::into_inner);
    for mode in [Durability::Volatile, Durability::WriteAhead] {
        let config = config(mode);
        let parent = parent(&config);
        let left = fork(&parent, "damaged", 4, Vec::new());
        let right = fork(&parent, "intact", 4, Vec::new());
        let replayed = recover_at(&left, 8).expect("later state");
        let sequence = save(&left, &replayed.world, &replayed.book);
        drop(replayed);
        let store =
            common::open_store(left.join(STORE_DIR), StoreDurability::ProcessCrash).expect("store");
        fs::write(store.manifest_path(sequence), b"damaged test checkpoint")
            .expect("damage fixture");
        drop(store);
        let paired = compare(
            &left,
            &right,
            &CompareOptions {
                at: 11,
                ..CompareOptions::default()
            },
        )
        .expect("fall back to founding branch checkpoint");
        assert_eq!(
            paired.control.checkpoint.as_ref().expect("checkpoint").tick,
            4
        );
        assert!(
            paired
                .control
                .skipped
                .iter()
                .any(|skip| skip.sequence == sequence)
        );
        assert_eq!(paired.control.end_digest, paired.treatment.end_digest);
        assert_eq!(paired.samples[0].control, paired.samples[0].treatment);
    }
}
