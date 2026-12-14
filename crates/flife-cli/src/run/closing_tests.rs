//! A display consumer may pin the only slot a closing projection could reuse.

use super::*;
use crate::persist::{self, StoreDurability};

#[test]
fn a_busy_closing_projection_preserves_the_interrupted_world_and_failure_evidence() {
    let model = include_str!("../../../../presets/reference-small-world.toml")
        .replace("render_queue_capacity = 3", "render_queue_capacity = 2")
        .replace("initial_count = 4096", "initial_count = 16")
        .replace("maximum_count = 16384", "maximum_count = 64");
    let config = ValidatedConfig::from_toml(&model).expect("small fixture");
    let root = tempfile::tempdir().expect("scratch directory");
    let directory = root.path().join("run");
    let persistence = Persistence {
        checkpoint_every: 0,
        durability: StoreDurability::ProcessCrash,
        mode: crate::CheckpointMode::PauseAndStream,
        ..Persistence::new(&directory, &config)
    };
    persist::create(&directory, &config).expect("create run");
    let world = found_on(&config, Some(NonZeroUsize::MIN)).expect("found world");
    let metrics = tracker(&world, 2).expect("metrics at even ticks");
    let limits = SessionConfig::from_config(RUN_SESSION, &config).expect("session");
    let book = CommandBook::new(limits.session, limits.revision, limits.command_capacity);
    let (owner, handle) = persist::open_session(world, book, limits, &directory).expect("owner");
    let checkpoints = Checkpoints::open(&persistence, &config, RUN_SESSION).expect("checkpoints");

    // Slot one stays leased at tick zero. At tick two the second slot
    // becomes the current display. A sample at tick three has no free slot.
    let display = handle.feed().viewer(1).expect("display");
    let founding = display.latest().expect("hold founding projection");
    let interrupt = crate::CancelToken::new();
    let plan = Plan {
        start: start(&config, 0, 1, "cpu-reference".to_owned(), 2),
        until: Until::WallSeconds(NonZeroU64::MAX),
        every: 1,
        commands: Vec::new(),
        resumed_commands: None,
        resumed: None,
        observers_uncheckpointed: false,
        founding_checkpoint: false,
        metrics,
        region: None,
        stop_request: Some(StopRequest::Save(interrupt.clone())),
    };
    let clock = Instant::now();
    let driven = drive(
        owner,
        handle,
        plan,
        Some(checkpoints),
        move |record| match record {
            Record::Metrics(sample) => assert_eq!(sample.tick, 2, "no stale terminal metrics"),
            Record::Progress { tick: 3, .. } => interrupt.cancel(),
            Record::End { .. } => panic!("unavailable closing observation reported as success"),
            _ => {}
        },
        clock,
    )
    .expect("driver drains and suspends");
    drop(founding);
    assert_eq!(driven.stop, Stop::Interrupted);
    let digest = driven.closed.world.digest();
    let target = RunManifestTarget {
        run_dir: &directory,
        durability: persistence.durability,
        kind: "run",
    };
    let error = finish(driven, Some(target), limits.durability, clock)
        .expect_err("surface the observation failure");
    assert!(
        error
            .to_string()
            .contains("committed tick 3, projection tick 2, lag 1")
    );
    let manifest: serde_json::Value = serde_json::from_slice(
        &std::fs::read(directory.join(persist::MANIFEST_FILE)).expect("manifest"),
    )
    .expect("manifest JSON");
    assert_eq!(manifest["results"]["status"], "interrupted");
    assert_eq!(manifest["results"]["tick"], 3);
    assert_eq!(manifest["results"]["digest"], digest.to_hex());
    assert_eq!(
        manifest["results"]["closing_observation_error"]["detail"],
        error.to_string()
    );

    let recovered = persist::recover(&directory, |_| {}).expect("reopen saved world");
    assert_eq!(recovered.from.expect("closing checkpoint").tick, 3);
    assert_eq!(recovered.world.digest(), digest);
}
