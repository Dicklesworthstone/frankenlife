//! Source editing (plan §14.3): persistent power/composition changes at a
//! committed boundary, with ordinary source-power accounting, transactional
//! cancellation, and a complete checkpoint reconstruction closure.

#![allow(
    clippy::expect_used,
    clippy::panic,
    reason = "integration test assertions"
)]

use std::num::NonZeroUsize;

use flife_core::checkpoint::{CheckpointReader, CheckpointWriter, ChunkFamily};
use flife_core::ids::SourceId;
use flife_core::{CoreError, FeatureOverride, Flow, RunConfig, ValidatedConfig, validate};
use flife_engine::{
    Advance, Arrangement, Intervention, NumericalProfile, SourceSnapshot, Stepped, TickReport,
    WORLD_CHECKPOINT_CHUNKS, World,
};
use flife_field::{
    BufferLimits, FieldPair, FieldState, FieldStepOptions, FieldWork, Source, SourceKernel,
    TransportPlan, advance_field_v2_on,
};

const PRESET: &str = include_str!("../../../presets/reference-small-world.toml");

fn config(founders: u32, oases: bool) -> ValidatedConfig {
    let mut cfg = RunConfig::from_toml(PRESET).expect("preset");
    cfg.world.width = 16.0;
    cfg.world.height = 16.0;
    cfg.world.grid_width = 32;
    cfg.world.grid_height = 32;
    cfg.world.tick_denominator = 32;
    cfg.population.initial_count = founders;
    cfg.population.maximum_count = 256;
    cfg.population.initial_energy = 3.0;
    cfg.sources.count = 4;
    cfg.sources.power_per_source = 16.0;
    cfg.sources.sigma_world_units = 1.5;
    cfg.sources.path_direction_interval_seconds = 0.25;
    cfg.execution.cpu_workers = 1;
    let config = validate(cfg).expect("small source world");
    if !oases {
        return config;
    }
    let mut toml = config.canonical_toml().replace(
        "model = \"field-ecology-v1\"",
        "model = \"field-ecology-v2\"",
    );
    toml.push_str(
        "\n[v2.oases]\nbloom_period_seconds = 0.5\nminimum_power_fraction = 0.0\n\
         sigma_min_world_units = 1.25\nsigma_max_world_units = 2.0\n",
    );
    ValidatedConfig::from_toml_with_overrides(
        &toml,
        &[
            FeatureOverride::V1Compat,
            FeatureOverride::Enable("oases".into()),
        ],
    )
    .expect("oasis source world")
}

fn world(config: &ValidatedConfig) -> World {
    World::found(
        config,
        Arrangement::FreeList,
        NumericalProfile::reference_f32().expect("profile"),
    )
    .expect("world")
}

fn edited(source: u32, power: f64, component: f64) -> Intervention {
    let mut direction = [0.0; 32];
    direction[0] = component;
    Intervention::EditSource {
        source,
        power,
        direction,
    }
}

const fn shifted(source: u32, displacement: [f64; 2]) -> Intervention {
    Intervention::ShiftSource {
        source,
        displacement,
    }
}

fn step(world: &mut World, interventions: &[Intervention]) -> TickReport {
    match world.step_with(interventions).expect("step") {
        Stepped::Published(report) => *report,
        Stepped::Paused(shortfall) => panic!("paused: {shortfall:?}"),
    }
}

fn checkpoint(world: &World) -> Vec<u8> {
    let mut writer = CheckpointWriter::new(&world.config().config().model);
    world
        .write_checkpoint(&mut writer)
        .expect("write checkpoint");
    writer.finish().expect("seal checkpoint")
}

fn restored(bytes: &[u8]) -> World {
    let reader = CheckpointReader::parse(bytes, &WORLD_CHECKPOINT_CHUNKS).expect("reader");
    World::read_checkpoint(&reader, NumericalProfile::reference_f32().expect("profile"))
        .expect("restore")
}

fn snapshots(world: &World) -> [SourceSnapshot; 4] {
    std::array::from_fn(|source| {
        let source = u32::try_from(source).expect("four sources");
        let snapshot = world
            .source_snapshot(source)
            .expect("inspect")
            .expect("source");
        assert_eq!(snapshot.source, source);
        snapshot
    })
}

/// Reconstruct the entire next field step using only inspection metadata.
/// This checks path midpoints across segment boundaries, torus translation,
/// source chemistry, heterogeneous sigma, and the oasis envelope together.
#[test]
fn source_snapshots_reconstruct_the_next_injection_after_edits_and_shifts() {
    for oases in [false, true] {
        let cfg = config(0, oases);
        let mut w = world(&cfg);
        step(&mut w, &[edited(0, 7.25, -0.5), shifted(2, [3.25, -20.0])]);
        let bytes = checkpoint(&w);
        assert_eq!(snapshots(&w), snapshots(&restored(&bytes)));
        let grid = *w.field().grid();
        let limits = BufferLimits::host();
        let plan = TransportPlan::from_config(&cfg).expect("transport");
        let kernel = SourceKernel::from_config(&cfg).expect("source kernel");
        let mut work = FieldWork::new(&grid, &limits, NonZeroUsize::MIN).expect("field work");
        for _ in 0..24 {
            let before = checkpoint(&w);
            let inspected = snapshots(&w);
            assert_eq!(w.source_snapshot(4).expect("inspect"), None);
            assert_eq!(w.source_snapshot(u32::MAX).expect("inspect"), None);
            assert_eq!(checkpoint(&w), before, "inspection is state-neutral");
            assert_eq!(inspected[0].power, 7.25);
            assert_eq!(inspected[0].direction[0], -0.5);
            let sources: Vec<_> = inspected
                .iter()
                .map(|s| {
                    assert_eq!(s.tick, w.tick());
                    Source::new(SourceId::new(s.source), s.center, s.direction, s.power)
                        .expect("inspected source")
                })
                .collect();
            let kernels: Vec<_> = inspected
                .iter()
                .map(|s| kernel.with_sigma(s.sigma).expect("inspected kernel"))
                .collect();
            work.reserve_supports_for_kernels(&kernels)
                .expect("supports");
            let mut predicted = FieldPair::from_states(
                w.field().clone(),
                FieldState::zeroed(grid, &limits).expect("field"),
            )
            .expect("field pair");
            let options = FieldStepOptions {
                source_kernels: Some(&kernels),
                flux_edges: None,
            };
            let predicted_report = advance_field_v2_on(
                &mut predicted,
                &plan,
                &kernel,
                &sources,
                cfg.report().timestep,
                options,
                &mut work,
            )
            .expect("field step");
            predicted.commit();
            let actual = step(&mut w, &[]);
            assert_eq!(
                actual.field_step.injected_declared,
                predicted_report.injected_declared
            );
            assert_eq!(
                w.field().as_slice(),
                predicted.current().as_slice(),
                "oases {oases}, tick {:?}",
                w.tick()
            );
        }
    }
}

#[test]
fn power_changes_at_the_boundary_persists_and_can_be_restored() {
    let cfg = config(0, false);
    let mut w = world(&cfg);
    let footprint = w.footprint();
    let edits: Vec<_> = (0..4).map(|id| edited(id, 0.0, 0.0)).collect();
    let report = step(&mut w, &edits);
    assert_eq!(report.field_step.injected_declared, 0.0);
    assert_eq!(report.interventions.len(), 4);
    assert!(
        report
            .interventions
            .iter()
            .all(|entry| entry.applied == 0.0)
    );
    assert_eq!(report.closure.flow(Flow::CommandInjection), 0.0);
    assert_eq!(w.field().energy_total(), 0.0);
    for _ in 0..12 {
        assert_eq!(step(&mut w, &[]).closure.flow(Flow::SourcePower), 0.0);
    }
    // 64 energy/s × 1/32 s = 2, independently of path location or support.
    let command = [edited(0, 64.0, 1.0)];
    for commands in [&command[..], &[]] {
        let report = step(&mut w, commands);
        assert_eq!(report.field_step.injected_declared, 2.0);
        assert_eq!(report.closure.flow(Flow::SourcePower), 2.0);
        assert_eq!(report.closure.flow(Flow::CommandInjection), 0.0);
    }
    assert_eq!(
        w.footprint(),
        footprint,
        "edits fit the preflight reservation"
    );
    assert_eq!(w.field().moment(0).expect("channel"), w.field().energy());
    assert!(
        w.field()
            .moment(1)
            .expect("channel")
            .iter()
            .all(|x| *x == 0.0)
    );
}

#[test]
fn opposing_source_compositions_preserve_energy_and_flip_the_moment() {
    let cfg = config(0, false);
    let mut positive = world(&cfg);
    let mut negative = world(&cfg);
    let mut plus: Vec<_> = (0..4).map(|id| edited(id, 0.0, 0.0)).collect();
    let mut minus = plus.clone();
    plus[0] = edited(0, 32.0, 1.0);
    minus[0] = edited(0, 32.0, -1.0);
    step(&mut positive, &plus);
    step(&mut negative, &minus);
    for _ in 0..12 {
        step(&mut positive, &[]);
        step(&mut negative, &[]);
        assert_eq!(positive.field().energy(), negative.field().energy());
        for (&a, &b) in positive
            .field()
            .moment(0)
            .expect("channel")
            .iter()
            .zip(negative.field().moment(0).expect("channel"))
        {
            assert_eq!(a, -b);
        }
    }
    assert_ne!(positive.digest(), negative.digest());
}

#[test]
fn cancelling_or_refusing_an_edit_preserves_the_committed_environment() {
    let cfg = config(16, false);
    let mut w = world(&cfg);
    let mut control = world(&cfg);
    let before = checkpoint(&w);
    let inspected = snapshots(&w);
    assert_eq!(checkpoint(&w), before);
    match w
        .advance_with(&[edited(0, 0.0, -1.0), shifted(1, [3.0, -2.0])])
        .expect("prepare")
    {
        Advance::Ready(candidate) => candidate.cancel(),
        Advance::Paused(shortfall) => panic!("paused: {shortfall:?}"),
    }
    assert_eq!(checkpoint(&w), before);
    assert_eq!(snapshots(&w), inspected, "cancelled edits stay invisible");
    for invalid in [
        edited(4, 1.0, 0.0),
        edited(u32::MAX, 1.0, 0.0),
        edited(0, -1.0, 0.0),
        edited(0, f64::INFINITY, 0.0),
        edited(0, 1.0, 2.0),
        edited(0, 1.0, f64::NAN),
        shifted(4, [0.0, 0.0]),
        shifted(u32::MAX, [1.0, 1.0]),
        shifted(0, [f64::NAN, 0.0]),
        shifted(0, [0.0, f64::INFINITY]),
    ] {
        assert!(matches!(
            w.advance_with(&[invalid]),
            Err(CoreError::NumericalInvalid { .. })
        ));
        assert!(
            w.fault().is_none(),
            "invalid admission must not poison the run"
        );
        assert_eq!(checkpoint(&w), before);
    }
    for _ in 0..8 {
        assert_eq!(snapshots(&w), snapshots(&control));
        step(&mut w, &[]);
        step(&mut control, &[]);
        assert_eq!(w.digest(), control.digest());
    }
}

#[test]
fn sealed_order_replaces_one_source_and_storage_order_changes_nothing() {
    let cfg = config(0, false);
    let mut a = world(&cfg);
    let mut b = world(&cfg);
    let first = edited(0, 256.0, -1.0);
    let last = edited(0, 32.0, 1.0);
    let third = edited(3, 0.0, 0.0);
    let report = step(&mut a, &[third, first, last]);
    step(&mut b, &[last, third]);
    assert_eq!(a.digest(), b.digest());
    assert_eq!(
        report
            .interventions
            .iter()
            .map(|entry| entry.position)
            .collect::<Vec<_>>(),
        vec![0, 1, 2]
    );
    assert_eq!(report.field_step.deposits[0].declared, 1.0);
    // Two zero-power settings have identical immediate fields but distinct
    // persistent chemistry, so the digest must include that environment.
    let mut c = world(&cfg);
    let mut d = world(&cfg);
    step(&mut c, &[edited(0, 0.0, 1.0)]);
    step(&mut d, &[edited(0, 0.0, -1.0)]);
    assert_eq!(c.field().as_slice(), d.field().as_slice());
    assert_ne!(c.digest(), d.digest());
}

#[test]
fn an_oasis_override_is_absolute_while_other_sources_keep_their_schedule() {
    let cfg = config(0, true);
    let mut w = world(&cfg);
    let mut control = world(&cfg);
    for tick in 0..40 {
        let commands = if tick == 0 {
            vec![edited(0, 64.0, 0.5)]
        } else {
            Vec::new()
        };
        let actual = step(&mut w, &commands);
        let untouched = step(&mut control, &[]);
        for (a, b) in actual
            .field_step
            .deposits
            .iter()
            .zip(&untouched.field_step.deposits)
        {
            assert_eq!(a.source, b.source);
            assert_eq!(
                a.declared,
                if a.source.get() == 0 { 2.0 } else { b.declared }
            );
        }
        assert_eq!(w.paths(), control.paths());
        assert_eq!(w.source_kernels(), control.source_kernels());
    }
}

#[test]
fn edited_worlds_resume_with_the_same_future_on_other_workers() {
    for oases in [false, true] {
        let cfg = config(48, oases);
        let mut w = world(&cfg);
        let untouched = checkpoint(&w);
        let reader = CheckpointReader::parse(&untouched, &WORLD_CHECKPOINT_CHUNKS).expect("reader");
        assert_eq!(
            reader
                .chunk(ChunkFamily::Environment)
                .expect("environment")
                .version,
            if oases { 3 } else { 1 }
        );
        step(&mut w, &[edited(0, 0.0, -1.0), edited(2, 256.0, 0.5)]);
        for _ in 0..11 {
            step(&mut w, &[]);
        }
        let bytes = checkpoint(&w);
        let reader = CheckpointReader::parse(&bytes, &WORLD_CHECKPOINT_CHUNKS).expect("reader");
        assert_eq!(
            reader
                .chunk(ChunkFamily::Environment)
                .expect("environment")
                .version,
            4
        );
        let mut resumed = restored(&bytes);
        assert_eq!(w.digest(), resumed.digest());
        assert_eq!(checkpoint(&resumed), bytes);
        resumed
            .set_cpu_workers(NonZeroUsize::new(4).expect("four"))
            .expect("workers");
        let footprint = resumed.footprint();
        let later = [edited(3, 48.0, -0.25), edited(0, 0.0, 0.0)];
        step(&mut w, &later);
        step(&mut resumed, &later);
        assert_eq!(w.digest(), resumed.digest());
        assert_eq!(
            resumed.footprint(),
            footprint,
            "restored sparse settings grow within the reservation"
        );
        for _ in 0..32 {
            let a = step(&mut w, &[]);
            let b = step(&mut resumed, &[]);
            assert_eq!(
                a.field_step.injected_declared,
                b.field_step.injected_declared
            );
            assert_eq!(w.digest(), resumed.digest());
        }
        let (mut cropped, _) = w.cropped([8.0, 8.0], 4.0).expect("crop");
        let crop_report = step(&mut cropped, &[]);
        assert_eq!(crop_report.field_step.deposits[0].declared, 0.0);
        assert_eq!(crop_report.field_step.deposits[2].declared, 8.0);
    }
}

#[test]
fn malformed_source_settings_cannot_restore_even_with_valid_chunk_hashes() {
    let cfg = config(0, false);
    let mut w = world(&cfg);
    step(&mut w, &[edited(0, 32.0, 0.5), edited(2, 64.0, -0.5)]);
    let bytes = checkpoint(&w);
    let reader = CheckpointReader::parse(&bytes, &WORLD_CHECKPOINT_CHUNKS).expect("reader");
    let environment = reader.chunk(ChunkFamily::Environment).expect("environment");
    // v1 environment prefix: tick, epoch, path count, then four records
    // (source u32, ordinal u64, anchor[2] f64). v4 appends a count and
    // (source u32, power f64, direction[32] f64) for each explicit edit.
    let extension = 3 * 8 + 4 * (4 + 8 + 2 * 8);
    let entry = extension + 8;
    let mut cases = Vec::new();
    for (offset, replacement) in [
        (extension, 0_u64.to_le_bytes().to_vec()),
        (entry, 4_u32.to_le_bytes().to_vec()),
        (entry + 4, f64::NAN.to_le_bytes().to_vec()),
        (entry + 12, 2.0_f64.to_le_bytes().to_vec()),
        (entry + 4 + 8 + 32 * 8, 0_u32.to_le_bytes().to_vec()),
    ] {
        let mut changed = environment.bytes.to_vec();
        changed[offset..offset + replacement.len()].copy_from_slice(&replacement);
        cases.push(changed);
    }
    let mut truncated = environment.bytes.to_vec();
    truncated.truncate(truncated.len() - 8);
    cases.push(truncated);
    for changed in cases {
        let mut writer = CheckpointWriter::new(&cfg.config().model);
        for family in WORLD_CHECKPOINT_CHUNKS {
            let chunk = reader.chunk(family).expect("chunk");
            let payload = if family == ChunkFamily::Environment {
                changed.clone()
            } else {
                chunk.bytes.to_vec()
            };
            writer
                .chunk(family, chunk.version, chunk.items, payload, &[])
                .expect("chunk");
        }
        let tampered = writer.finish().expect("seal with valid hashes");
        let reader = CheckpointReader::parse(&tampered, &WORLD_CHECKPOINT_CHUNKS)
            .expect("container verifies");
        assert!(matches!(
            World::read_checkpoint(&reader, NumericalProfile::reference_f32().expect("profile")),
            Err(CoreError::IncompatibleCheckpoint { .. })
        ));
    }
}

#[test]
fn shifts_translate_moving_deposition_on_the_torus_without_changing_oasis_schedules() {
    for oases in [false, true] {
        let cfg = config(0, oases);
        let mut translated = world(&cfg);
        let mut control = world(&cfg);
        let footprint = translated.footprint();
        let shifts: Vec<_> = (0..4).map(|source| shifted(source, [8.0, -4.0])).collect();
        for tick in 0..40 {
            let actual = step(&mut translated, if tick == 0 { &shifts } else { &[] });
            let expected = step(&mut control, &[]);
            assert_eq!(actual.closure.flow(Flow::CommandInjection), 0.0);
            assert_eq!(
                actual.field_step.injected_declared,
                expected.field_step.injected_declared
            );
            assert_eq!(
                translated.paths(),
                control.paths(),
                "the seeded motion keeps its phase"
            );
            assert_eq!(translated.source_kernels(), control.source_kernels());
            for (a, b) in actual
                .field_step
                .deposits
                .iter()
                .zip(&expected.field_step.deposits)
            {
                assert_eq!((a.source, a.declared), (b.source, b.declared));
            }
            // 0.5 world units per cell: +8,-4 is +16,-8 cells. The
            // independent oracle permutes the control's whole field. Its
            // tolerance is two F32 ulps of the energy scale, covering only
            // normalization/reduction rounding at a wrapped stencil edge.
            for plane in 0..33 {
                for y in 0..32 {
                    for x in 0..32 {
                        let from = y * 32 + x;
                        let to = ((y + 24) % 32) * 32 + (x + 16) % 32;
                        let a = f64::from(translated.field().as_slice()[plane * 1024 + to]);
                        let b = f64::from(control.field().as_slice()[plane * 1024 + from]);
                        let scale = f64::from(control.field().energy()[from]);
                        assert!(
                            (a - b).abs()
                                <= 2.0 * f64::from(f32::EPSILON) * scale.max(f64::MIN_POSITIVE),
                            "tick {tick}, plane {plane}, cell {x},{y}: {a} vs {b}"
                        );
                    }
                }
            }
        }
        assert_eq!(translated.footprint(), footprint);
        assert_eq!(
            translated.source_translation(SourceId::new(0)),
            Some([8.0, 12.0])
        );
        assert_eq!(translated.source_translation(SourceId::new(4)), None);
    }
}

#[test]
fn shifts_compose_in_order_and_periodic_noops_keep_the_original_state() {
    let cfg = config(0, false);
    let mut composed = world(&cfg);
    let mut single = world(&cfg);
    let report = step(
        &mut composed,
        &[
            shifted(3, [-2.0, 1.0]),
            shifted(0, [16.0, -32.0]),
            shifted(3, [5.0, -4.0]),
        ],
    );
    step(&mut single, &[shifted(3, [3.0, 13.0])]);
    assert_eq!(composed.digest(), single.digest());
    assert_eq!(checkpoint(&composed), checkpoint(&single));
    assert_eq!(
        report
            .interventions
            .iter()
            .map(|entry| entry.position)
            .collect::<Vec<_>>(),
        vec![0, 1, 2]
    );
    assert!(
        report
            .interventions
            .iter()
            .all(|entry| entry.applied == 0.0)
    );
    assert_eq!(
        composed.source_translation(SourceId::new(0)),
        Some([0.0; 2])
    );

    let mut noop = world(&cfg);
    let mut control = world(&cfg);
    step(
        &mut noop,
        &[
            shifted(1, [48.0, -32.0]),
            shifted(0, [3.0, 5.0]),
            shifted(0, [-3.0, -5.0]),
        ],
    );
    step(&mut control, &[]);
    assert_eq!(noop.digest(), control.digest());
    assert_eq!(checkpoint(&noop), checkpoint(&control));

    let off: Vec<_> = (0..4).map(|id| edited(id, 0.0, 0.0)).collect();
    let mut unshifted = world(&cfg);
    let mut shifted_off = world(&cfg);
    step(&mut unshifted, &off);
    let mut shifted_commands = off;
    shifted_commands.push(shifted(0, [1.0, 0.0]));
    step(&mut shifted_off, &shifted_commands);
    assert_eq!(unshifted.field().as_slice(), shifted_off.field().as_slice());
    assert_ne!(
        unshifted.digest(),
        shifted_off.digest(),
        "future source locations belong to scientific state even while disabled"
    );
}

#[test]
fn shifted_sources_checkpoint_and_crop_with_the_same_future_on_other_workers() {
    for oases in [false, true] {
        for edit_power in [false, true] {
            let cfg = config(16, oases);
            let mut uninterrupted = world(&cfg);
            for _ in 0..7 {
                step(&mut uninterrupted, &[]);
            }
            let mut commands = vec![shifted(0, [-3.0, 5.0]), shifted(2, [0.0, 8.0])];
            if edit_power {
                commands.push(edited(0, 64.0, 0.5));
            }
            step(&mut uninterrupted, &commands);
            for _ in 0..5 {
                step(&mut uninterrupted, &[]);
            }
            let bytes = checkpoint(&uninterrupted);
            let reader = CheckpointReader::parse(&bytes, &WORLD_CHECKPOINT_CHUNKS).expect("reader");
            assert_eq!(
                reader
                    .chunk(ChunkFamily::Environment)
                    .expect("environment")
                    .version,
                5
            );
            let mut resumed = restored(&bytes);
            assert_eq!(checkpoint(&resumed), bytes);
            assert_eq!(resumed.digest(), uninterrupted.digest());
            resumed
                .set_cpu_workers(NonZeroUsize::new(4).expect("four"))
                .expect("workers");
            let footprint = resumed.footprint();
            let later = [shifted(0, [3.0, -5.0]), shifted(3, [2.0, -4.0])];
            step(&mut uninterrupted, &later);
            step(&mut resumed, &later);
            assert_eq!(resumed.source_translation(SourceId::new(0)), Some([0.0; 2]));
            assert_eq!(resumed.footprint(), footprint);
            for _ in 0..24 {
                step(&mut uninterrupted, &[]);
                step(&mut resumed, &[]);
                assert_eq!(resumed.digest(), uninterrupted.digest());
            }
            let (cropped, _) = resumed.cropped([8.0, 8.0], 4.0).expect("crop");
            assert_eq!(
                cropped.source_translation(SourceId::new(2)),
                Some([0.0, 8.0])
            );
            assert_eq!(
                cropped.source_translation(SourceId::new(3)),
                Some([2.0, 12.0])
            );
            assert_eq!(restored(&checkpoint(&cropped)).digest(), cropped.digest());
        }
    }
}

#[test]
fn malformed_source_translations_are_refused_even_with_valid_chunk_hashes() {
    let cfg = config(0, false);
    let mut w = world(&cfg);
    step(&mut w, &[shifted(0, [1.0, 0.0]), shifted(2, [2.0, 3.0])]);
    let bytes = checkpoint(&w);
    let reader = CheckpointReader::parse(&bytes, &WORLD_CHECKPOINT_CHUNKS).expect("reader");
    let environment = reader.chunk(ChunkFamily::Environment).expect("environment");
    // v1 prefix, zero power-edit count, translation count, then two
    // (source u32, wrapped x f64, wrapped y f64) records.
    let count = 3 * 8 + 4 * 28 + 8;
    let entry = count + 8;
    let mut cases = Vec::new();
    for (offset, replacement) in [
        (count, 0_u64.to_le_bytes().to_vec()),
        (count, 5_u64.to_le_bytes().to_vec()),
        (entry, 4_u32.to_le_bytes().to_vec()),
        (entry + 4, f64::NAN.to_le_bytes().to_vec()),
        (entry + 4, 16.0_f64.to_le_bytes().to_vec()),
        (entry + 4, 0.0_f64.to_le_bytes().to_vec()),
        (entry + 12, (-0.0_f64).to_le_bytes().to_vec()),
        (entry + 20, 0_u32.to_le_bytes().to_vec()),
    ] {
        let mut changed = environment.bytes.to_vec();
        changed[offset..offset + replacement.len()].copy_from_slice(&replacement);
        cases.push(changed);
    }
    cases.push(environment.bytes[..environment.bytes.len() - 1].to_vec());
    for changed in cases {
        let mut writer = CheckpointWriter::new(&cfg.config().model);
        for family in WORLD_CHECKPOINT_CHUNKS {
            let chunk = reader.chunk(family).expect("chunk");
            let payload = if family == ChunkFamily::Environment {
                changed.clone()
            } else {
                chunk.bytes.to_vec()
            };
            writer
                .chunk(family, chunk.version, chunk.items, payload, &[])
                .expect("chunk");
        }
        let tampered = writer.finish().expect("valid hashes");
        let reader =
            CheckpointReader::parse(&tampered, &WORLD_CHECKPOINT_CHUNKS).expect("valid container");
        assert!(matches!(
            World::read_checkpoint(&reader, NumericalProfile::reference_f32().expect("profile")),
            Err(CoreError::IncompatibleCheckpoint { .. })
        ));
    }
}
