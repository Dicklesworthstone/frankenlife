//! `flife v8 run`: a checkpoint resumes the same world, the backends report the
//! same counts, drawing changes nothing, and a checkpoint refuses new rules.
//! `flife v8 search`: a draw depends only on its number.
//! `flife v8 knockout`: the named organisms leave a saved world and nothing else
//! changes.

use std::path::{Path, PathBuf};

use flife_cli::v8_cli::{
    V8Draw, V8KnockoutOptions, V8Region, V8RunOptions, V8SearchOptions, chambers_v8, families_v8,
    knockout_v8, run_v8, search_v8,
};
use flife_core::CoreError;
use flife_engine::v8_world::V8State;

fn preset() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../../presets/foam-uniform-v8.toml")
}

fn small(ticks: u64) -> V8RunOptions {
    V8RunOptions {
        ticks,
        report_every: 0,
        seed: Some(5),
        set: [
            "world.width=64.0",
            "world.height=64.0",
            "world.grid_width=64",
            "world.grid_height=64",
            "population.initial_count=1200",
            "population.maximum_count=1500",
            "v8.spawns_per_tick=2",
            "v8.light.amplitude=0.2",
        ]
        .map(str::to_owned)
        .to_vec(),
        cpu: false,
        frame_every: 0,
        pictures: None,
        video: None,
        fps: 30,
        crf: 18,
        size: [96, 64],
        zoom: 1.0,
        centre: None,
        exposure: 1.0,
        checkpoint: None,
    }
}

#[expect(clippy::expect_used, reason = "test helper")]
fn scratch(name: &str) -> PathBuf {
    let path = Path::new(env!("CARGO_TARGET_TMPDIR")).join(format!("v8-cli-{name}"));
    std::fs::create_dir_all(&path).expect("scratch directory");
    path
}

#[expect(clippy::expect_used, reason = "test helper")]
fn digest(path: &Path) -> String {
    let bytes = std::fs::read(path).expect("checkpoint");
    let (_, state) = V8State::decode(&bytes).expect("decodes");
    state.digest().to_hex()
}

#[test]
fn the_reference_backend_measures_the_energy_residual_and_draws_nothing() {
    let cpu = V8RunOptions {
        cpu: true,
        ..small(20)
    };
    let mut reports = 0;
    let report = run_v8(
        &preset(),
        &V8RunOptions {
            report_every: 5,
            ..cpu.clone()
        },
        |_| {
            reports += 1;
        },
    )
    .expect("runs");
    assert_eq!((report.tick, reports), (20, 4));
    assert!(report.worst_residual.expect("measured") < 2.0e-7);
    let drawn = V8RunOptions {
        pictures: Some(scratch("refused")),
        ..cpu
    };
    assert!(matches!(
        run_v8(&preset(), &drawn, |_| {}),
        Err(CoreError::MissingCapability { .. })
    ));
}

#[test]
fn a_misspelt_key_is_refused() {
    let mut options = small(1);
    options.set.push("v8.light.amplitud=0.1".to_owned());
    assert!(run_v8(&preset(), &options, |_| {}).is_err());
}

/// Slots of `before` that `after` lost. Every other slot, with its genome and
/// memory, and the field, lights and clocks must be the same.
fn lost(before: &V8State, after: &V8State) -> Vec<usize> {
    assert_eq!(
        (before.tick, before.next_id, &before.field, &before.sources),
        (after.tick, after.next_id, &after.field, &after.sources)
    );
    let genome = before.genomes.len() / before.cells.len();
    let hidden = before.hidden.len() / before.cells.len();
    let mut lost = Vec::new();
    for (slot, (old, new)) in before.cells.iter().zip(&after.cells).enumerate() {
        if old.alive() && !new.alive() {
            lost.push(slot);
            continue;
        }
        assert_eq!(old, new, "slot {slot}");
        let genes = slot * genome..(slot + 1) * genome;
        let memory = slot * hidden..(slot + 1) * hidden;
        assert_eq!(before.genomes[genes.clone()], after.genomes[genes]);
        assert_eq!(before.hidden[memory.clone()], after.hidden[memory]);
    }
    lost
}

#[test]
fn a_knockout_takes_out_the_named_families_or_as_many_others_and_nothing_else() {
    let directory = scratch("knockout");
    let saved = directory.join("saved.flv8");
    let grow = V8RunOptions {
        cpu: true,
        checkpoint: Some(saved.clone()),
        ..small(60)
    };
    let grown = run_v8(&preset(), &grow, |_| {}).expect("grows");
    let read = |path: &Path| {
        let bytes = std::fs::read(path).expect("checkpoint");
        V8State::decode(&bytes).expect("decodes").1
    };
    let before = read(&saved);

    let mut families = Vec::new();
    families_v8(&saved, None, usize::MAX, |f| families.push(f.clone())).expect("lists");
    assert_eq!(families.len(), grown.lineages);
    assert_eq!(
        families.iter().map(|f| f.organisms).sum::<u64>(),
        grown.population
    );
    assert!(families.is_sorted_by_key(|f| std::cmp::Reverse(f.organisms)));
    let lineages: Vec<u64> = families[..3].iter().map(|f| f.lineage).collect();
    let count: u64 = families[..3].iter().map(|f| f.organisms).sum();

    let knockout = |name: &str, control, region| {
        let options = V8KnockoutOptions {
            lineages: lineages.clone(),
            control,
            region,
            out: directory.join(name),
        };
        let done = knockout_v8(&saved, &options).expect("takes them out");
        let after = read(&options.out);
        let lost = lost(&before, &after);
        let energy: f64 = lost
            .iter()
            .map(|&slot| f64::from(before.cells[slot].energy))
            .sum();
        assert_eq!(done.removed, lost.len() as u64);
        assert!((done.energy_removed - energy).abs() <= 1.0e-9 * energy);
        assert_eq!(done.population as u64 + done.removed, grown.population);
        assert_eq!(done.from, before.digest().to_hex());
        assert_eq!(done.digest, after.digest().to_hex());
        (done, lost)
    };
    let named = |slot: &usize| lineages.contains(&before.cells[*slot].lineage);

    let (done, lost) = knockout("named.flv8", None, None);
    assert_eq!(done.removed, count);
    assert!(lost.iter().all(named));

    let (one, lost) = knockout("control-1.flv8", Some(1), None);
    assert_eq!(one.removed, count);
    assert!(!lost.iter().any(named));
    let (again, _) = knockout("control-1-again.flv8", Some(1), None);
    let (two, _) = knockout("control-2.flv8", Some(2), None);
    assert_eq!(one.digest, again.digest);
    assert_ne!(one.digest, two.digest);

    // Around one of them, only what stands there goes.
    let slot = before
        .cells
        .iter()
        .position(|cell| cell.lineage == lineages[0] && cell.alive())
        .expect("a member");
    let region = V8Region {
        centre: before.cells[slot].pos,
        radius: 0.5,
    };
    let (near, lost) = knockout("near.flv8", None, Some(region));
    assert!(lost.contains(&slot) && lost.iter().all(named));
    assert!(near.removed <= count);

    // The changed world runs on.
    let on = V8RunOptions {
        cpu: true,
        seed: None,
        set: Vec::new(),
        ..small(5)
    };
    let report = run_v8(&directory.join("named.flv8"), &on, |_| {}).expect("runs on");
    assert_eq!(report.tick, 65);

    // Chambers are counted from the same members.
    let found = chambers_v8(&saved, &lineages).expect("counts");
    assert_eq!((found.tick, found.organisms), (60, count));
    assert_eq!(found.chambers, found.cells.len());
    for (input, lineages) in [
        (&saved, vec![u64::MAX]),
        (&directory.join("named.flv8"), lineages.clone()),
        (&preset(), lineages.clone()),
    ] {
        let found = chambers_v8(input, &lineages);
        assert!(matches!(found, Err(CoreError::StateConflict { .. })));
    }

    let refused = |input: &Path, lineages: Vec<u64>, out: &Path| {
        let options = V8KnockoutOptions {
            lineages,
            control: None,
            region: None,
            out: out.to_owned(),
        };
        matches!(
            knockout_v8(input, &options),
            Err(CoreError::StateConflict { .. })
        )
    };
    let other = directory.join("refused.flv8");
    assert!(refused(&saved, vec![u64::MAX], &other), "no such family");
    assert!(refused(&preset(), lineages.clone(), &other), "a preset");
    assert!(
        refused(&saved, lineages.clone(), &saved),
        "over the original"
    );
    assert!(!other.exists());
    assert_eq!(read(&saved), before);
}

#[cfg(target_os = "macos")]
#[test]
fn a_search_repeats_by_draw_number_and_lights_a_patchy_world_evenly_too() {
    let out = scratch("search");
    let search = |name: &str, draws: std::ops::Range<u64>| {
        let mut run = small(12);
        run.set.extend(
            [
                "v8.light.mode=\"patches\"",
                "v8.light.source_count=4",
                "v8.light.amplitude=0.4",
            ]
            .map(str::to_owned),
        );
        let options = V8SearchOptions {
            draws,
            draw_seed: 3,
            spread: 2.0,
            share: 1.0,
            wide: false,
            even_twin: true,
            out: out.join(name),
            run,
        };
        let mut worlds = Vec::new();
        search_v8(&preset(), &options, |draw| worlds.push(draw.clone())).expect("search");
        worlds
    };
    let all = search("all", 0..2);
    let later = search("later", 1..2);
    let lights: Vec<&str> = all.iter().map(|world| world.light.as_str()).collect();
    assert_eq!(lights, ["patches", "uniform", "patches", "uniform"]);
    for (a, b) in all[2..].iter().zip(&later) {
        assert_eq!((a.world_seed, &a.set), (b.world_seed, &b.set));
        let counts = |world: &V8Draw| {
            let report = world.report.as_ref().expect("no fault");
            (report.population, report.births, report.deaths)
        };
        assert_eq!(counts(a), counts(b));
        assert!(a.pictures.join("t0000012.png").is_file());
    }
    assert_ne!(all[0].set, all[2].set);
    let records = std::fs::read_to_string(out.join("later/draws.ndjson")).expect("records");
    assert!(records.lines().count() >= 2);
    let touched = |world: &V8Draw| {
        world
            .set
            .iter()
            .any(|item| item.starts_with("v8.heredity") || item.starts_with("v8.founders"))
    };
    assert!(
        !all.iter().any(touched),
        "only a wide search moves heredity"
    );
}

#[cfg(target_os = "macos")]
#[test]
fn both_backends_pictures_and_a_resumed_checkpoint_reach_the_same_world() {
    let directory = scratch("same-world");
    let [whole, half, rest, reference] =
        ["whole", "half", "rest", "reference"].map(|name| directory.join(format!("{name}.flv8")));
    let drawn = V8RunOptions {
        frame_every: 10,
        pictures: Some(directory.clone()),
        checkpoint: Some(whole.clone()),
        ..small(40)
    };
    let metal = run_v8(&preset(), &drawn, |_| {}).expect("metal");
    for tick in [0, 10, 20, 30, 40] {
        assert!(directory.join(format!("t{tick:07}.png")).is_file());
    }
    let cpu = V8RunOptions {
        cpu: true,
        checkpoint: Some(reference.clone()),
        ..small(40)
    };
    let cpu = run_v8(&preset(), &cpu, |_| {}).expect("cpu");
    assert_eq!(
        (metal.population, metal.births, metal.deaths, metal.spawned),
        (cpu.population, cpu.births, cpu.deaths, cpu.spawned)
    );
    assert_eq!(digest(&whole), digest(&reference));

    let first = V8RunOptions {
        checkpoint: Some(half.clone()),
        ..small(20)
    };
    run_v8(&preset(), &first, |_| {}).expect("first half");
    let second = V8RunOptions {
        seed: None,
        set: Vec::new(),
        checkpoint: Some(rest.clone()),
        ..small(20)
    };
    let resumed = run_v8(&half, &second, |_| {}).expect("second half");
    assert_eq!(resumed.tick, 40);
    assert_eq!(digest(&whole), digest(&rest));
    assert!(run_v8(&half, &small(1), |_| {}).is_err());
}
