//! The controller backend port (FL-030): a world whose due evaluations go
//! through a batch backend is the reference world, digest for digest, at
//! every tick, whatever the backend defers, and whether or not it fails.
//! These run on every host with a CPU batch backend; the Metal backend's own
//! world test is in `flife-backend-metal`.

use std::num::NonZeroUsize;
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};

use flife_core::model::{
    FIELD_ECOLOGY_V1_FROZEN_DECISIONS, FIELD_ECOLOGY_V1_SHUFFLED_DECISIONS,
    FIELD_ECOLOGY_V2_FROZEN_DECISIONS, FIELD_ECOLOGY_V2_SHUFFLED_DECISIONS,
};
use flife_core::{
    CoreError, FeatureOverride, RunConfig, ValidatedConfig, apply_feature_overrides, validate,
};
use flife_engine::{
    Advance, Arrangement, Disposition, Intervention, NumericalProfile, Stepped, World,
};
use flife_neural::{
    ArenaSlot, ControllerBackend, ControllerJob, ControllerScratch, FlatControllerJob, FlatOutputs,
    RawOutputs,
};

const PRESET: &str = include_str!("../../../presets/reference-small-world.toml");

/// The real preset with 512 founders, so the founder crash, births and
/// mutation all happen within a few hundred ticks.
#[expect(
    clippy::expect_used,
    reason = "test helper: a failure is a test failure"
)]
fn config() -> ValidatedConfig {
    let toml = PRESET.replace("initial_count = 4096", "initial_count = 512");
    assert_ne!(toml, PRESET, "the preset declares its founders");
    ValidatedConfig::from_toml(&toml).expect("the preset validates")
}

/// Meets the spatial pass and pre-settlement thresholds, so the off-CPU
/// overlap reaches the early observation-field debit as well as uptake.
#[expect(
    clippy::expect_used,
    reason = "test helper: a failure is a test failure"
)]
fn large_spatial_config() -> ValidatedConfig {
    let mut config = RunConfig::from_toml(PRESET).expect("the preset parses");
    config.world.grid_width = 256;
    config.world.width = 256.0;
    config.population.initial_count = 8192;
    config.population.maximum_count = 24576;
    assert!(config.world.grid_width * config.world.grid_height >= 32768);
    assert!(config.population.initial_count >= 8192);
    assert!(config.population.maximum_count >= 24576);
    validate(config).expect("large spatial config validates")
}

#[expect(
    clippy::expect_used,
    reason = "test helper: a failure is a test failure"
)]
fn found(config: &ValidatedConfig) -> World {
    World::found(
        config,
        Arrangement::FreeList,
        NumericalProfile::reference_f32().expect("profile"),
    )
    .expect("the world founds")
}

/// The reference controller as a batch backend, deferring every
/// `defer_every`-th job; optionally flipping one output bit of the first
/// job of call `flip_at`, or failing call `fail_at`.
#[derive(Debug, Default)]
struct ReferenceBatch {
    defer_every: usize,
    flip_at: Option<u64>,
    fail_at: Option<u64>,
    panic_on_release: bool,
    released: Option<Arc<AtomicUsize>>,
    calls: u64,
    scratch: ControllerScratch,
}

impl ControllerBackend for ReferenceBatch {
    fn describe(&self) -> String {
        "reference batch (test)".to_owned()
    }

    fn resident_bytes(&self) -> u64 {
        self.scratch.allocated_bytes()
    }

    fn forget(&mut self) {}

    fn release_slots(&mut self, slots: &[ArenaSlot]) {
        if let Some(released) = &self.released {
            released.fetch_add(slots.len(), Ordering::Relaxed);
        }
        assert!(!self.panic_on_release, "injected release_slots panic");
    }

    fn evaluate(
        &mut self,
        jobs: &[ControllerJob<'_>],
        outputs: &mut Vec<Option<RawOutputs>>,
    ) -> Result<(), CoreError> {
        self.calls += 1;
        if self.fail_at == Some(self.calls) {
            return Err(CoreError::StateConflict {
                operation: "test backend",
                detail: "a planted device failure".to_owned(),
            });
        }
        outputs.clear();
        for (index, job) in jobs.iter().enumerate() {
            if index % self.defer_every == 0 {
                outputs.push(None);
                continue;
            }
            match job.controller.evaluate_raw(job.inputs, &mut self.scratch) {
                Ok(mut raw) => {
                    if index == 1 && self.flip_at == Some(self.calls) {
                        raw[0] = f32::from_bits(raw[0].to_bits() ^ 1);
                    }
                    outputs.push(Some(raw));
                }
                Err(_) => outputs.push(None),
            }
        }
        Ok(())
    }
}

#[test]
fn installing_a_backend_reserves_exactly_its_batched_bytes() {
    let mut world = found(&config());
    let before = world.allocated();
    let batched = world.batched_bytes();
    assert!(batched > 0);
    world.set_controller_backend(Some(Box::new(ReferenceBatch {
        defer_every: 3,
        ..ReferenceBatch::default()
    })));
    assert_eq!(world.controller_report().failure, None);
    let installed = world.allocated();
    assert_eq!(installed.scratch, before.scratch + batched);
    assert_eq!(
        (installed.state, installed.field),
        (before.state, before.field)
    );
    for _ in 0..60 {
        assert!(matches!(world.step(), Ok(Stepped::Published(_))));
        assert_eq!(
            world.allocated().scratch,
            installed.scratch,
            "the batched path grew"
        );
    }
    world.set_controller_backend(None);
    assert_eq!(world.allocated().scratch, before.scratch);
}

/// Step both worlds `ticks` times, returning the first tick whose digests
/// differ, the evaluations the batched world reported, and its births.
#[expect(clippy::expect_used, clippy::panic, reason = "test helper")]
fn race(reference: &mut World, batched: &mut World, ticks: u64) -> (Option<u64>, u64, usize) {
    let mut first_difference = None;
    let mut evaluated = 0_u64;
    let mut births = 0;
    for _ in 0..ticks {
        let expected = reference.step().expect("the reference steps");
        let got = batched.step().expect("the batched world steps");
        match (expected, got) {
            (Stepped::Published(reference_report), Stepped::Published(report)) => {
                // Equal input worlds must charge the same work, even if the backend
                // defers jobs or fails after staging them and the tick is replayed.
                if first_difference.is_none() {
                    assert_eq!(report.evaluated, reference_report.evaluated);
                    assert_eq!(
                        report.evaluated_parameters,
                        reference_report.evaluated_parameters
                    );
                }
                evaluated += report.evaluated as u64;
                births += report.births.len();
            }
            (expected, got) => panic!("unexpected outcomes {expected:?} and {got:?}"),
        }
        if first_difference.is_none() && reference.digest() != batched.digest() {
            first_difference = Some(batched.tick().get());
        }
    }
    (first_difference, evaluated, births)
}

#[test]
fn a_batched_world_is_the_reference_world_at_every_tick() {
    let config = config();
    let mut reference = found(&config);
    let mut batched = found(&config);
    batched.set_controller_backend(Some(Box::new(ReferenceBatch {
        defer_every: 7,
        ..ReferenceBatch::default()
    })));
    let (difference, evaluated, births) = race(&mut reference, &mut batched, 300);
    assert_eq!(difference, None, "the worlds diverged");
    assert!(births > 0, "the run must exercise newborn genomes");
    let report = batched.controller_report();
    assert_eq!(report.backend.as_deref(), Some("reference batch (test)"));
    assert_eq!(report.failure, None);
    assert_eq!(report.reference_ticks, 0);
    // Every evaluation went through the backend, one in seven deferred.
    assert_eq!(report.batched + report.deferred, evaluated);
    println!("evaluated {evaluated}: {report:?}");
    // Each tick defers ⌈n/7⌉ of its n evaluations.
    assert!(report.deferred > 0 && report.batched > 4 * report.deferred);
    assert_eq!(reference.controller_report().backend, None);
}

/// The planted negative: one output bit of one organism, once, must show
/// in the world digest at that very tick, or the test above proves nothing.
#[test]
fn one_flipped_output_bit_changes_the_world() {
    let config = config();
    let mut reference = found(&config);
    let mut batched = found(&config);
    batched.set_controller_backend(Some(Box::new(ReferenceBatch {
        defer_every: 7,
        flip_at: Some(5),
        ..ReferenceBatch::default()
    })));
    let (difference, _, _) = race(&mut reference, &mut batched, 12);
    assert_eq!(difference, Some(5));
}

/// A backend that fails is dropped, the tick is redone on the reference, and
/// the run continues unchanged.
#[test]
fn a_failing_backend_is_dropped_and_the_world_is_unchanged() {
    let config = config();
    let mut reference = found(&config);
    let mut batched = found(&config);
    batched.set_controller_backend(Some(Box::new(ReferenceBatch {
        defer_every: 3,
        fail_at: Some(4),
        ..ReferenceBatch::default()
    })));
    let (difference, evaluated, _) = race(&mut reference, &mut batched, 20);
    assert_eq!(difference, None);
    let report = batched.controller_report().clone();
    assert_eq!(report.reference_ticks, 1);
    assert!(
        report
            .failure
            .as_deref()
            .is_some_and(|failure| failure.contains("a planted device failure")),
        "{report:?}"
    );
    // Three batched ticks, then the reference alone.
    assert!(report.batched + report.deferred < evaluated);
    assert!(report.batched + report.deferred > 0);
}

/// Retiring a device cache happens after the entire tick commits. Even a
/// partially completed cleanup must leave a publishable report and exact
/// reference state, so the session can commit command outcomes once.
#[test]
fn a_panicking_slot_release_preserves_publication_and_continues_on_reference() {
    for workers in [1, 4] {
        let config = config();
        let mut reference = found(&config);
        let mut batched = found(&config);
        batched
            .set_cpu_workers(NonZeroUsize::new(workers).expect("nonzero"))
            .expect("workers");
        let released = Arc::new(AtomicUsize::new(0));
        batched.set_controller_backend(Some(Box::new(ReferenceBatch {
            defer_every: 3,
            panic_on_release: true,
            released: Some(Arc::clone(&released)),
            ..ReferenceBatch::default()
        })));
        assert_eq!(race(&mut reference, &mut batched, 1).0, None);
        let center = batched
            .population()
            .iter()
            .next()
            .expect("founders")
            .position;
        let commands = [Intervention::RemoveOrganisms {
            center,
            radius: 4.0,
            disposition: Disposition::Recycle,
        }];
        let before = batched.digest();
        let prepared = match batched.advance_with(&commands).expect("prepare removal") {
            Advance::Ready(candidate) => {
                let report = candidate.report().clone();
                assert!(!report.deaths.is_empty(), "the cleanup must retire a slot");
                candidate.cancel();
                report
            }
            Advance::Paused(shortfall) => panic!("unexpected pause: {shortfall:?}"),
        };
        assert_eq!(
            released.load(Ordering::Relaxed),
            0,
            "cancel does not release slots"
        );
        assert_eq!(batched.digest(), before, "cancel preserves the world");
        let expected = match reference.step_with(&commands).expect("reference removal") {
            Stepped::Published(report) => *report,
            Stepped::Paused(shortfall) => panic!("unexpected pause: {shortfall:?}"),
        };
        let actual = match batched
            .step_with(&commands)
            .expect("publish despite cleanup panic")
        {
            Stepped::Published(report) => *report,
            Stepped::Paused(shortfall) => panic!("unexpected pause: {shortfall:?}"),
        };
        assert_eq!(
            actual, prepared,
            "retry publishes the prepared scientific result"
        );
        assert_eq!(actual, expected);
        assert_eq!(batched.digest(), reference.digest());
        assert_eq!(batched.tick(), actual.tick);
        assert_eq!(batched.ledger().holdings(), actual.closure.closing());
        assert_eq!(released.load(Ordering::Relaxed), actual.deaths.len());
        let failed = batched.controller_report().clone();
        assert!(failed.failure.as_deref().is_some_and(|failure| {
            failure.contains("release controller slots") && failure.contains("panicked")
        }));
        assert_eq!(
            failed.reference_ticks, 0,
            "committed work is never replayed"
        );
        assert_eq!(race(&mut reference, &mut batched, 20).0, None);
        assert_eq!(
            batched.controller_report(),
            &failed,
            "retired backend is never called again"
        );
        assert_eq!(released.load(Ordering::Relaxed), actual.deaths.len());
    }
}

/// Reference controller implementing the Round-2 `supports_flat_f32` /
/// `evaluate_flat_f32` fast path, deferring every `defer_every`-th job.
#[derive(Debug, Default)]
struct FlatReferenceBatch {
    defer_every: usize,
    scratch: ControllerScratch,
}

impl ControllerBackend for FlatReferenceBatch {
    fn describe(&self) -> String {
        "flat f32 reference batch (test)".to_owned()
    }

    fn resident_bytes(&self) -> u64 {
        self.scratch.allocated_bytes()
    }

    fn forget(&mut self) {}

    fn supports_flat_f32(&self) -> bool {
        true
    }

    fn evaluate(
        &mut self,
        _jobs: &[ControllerJob<'_>],
        _outputs: &mut Vec<Option<RawOutputs>>,
    ) -> Result<(), CoreError> {
        Err(CoreError::StateConflict {
            operation: "test flat backend",
            detail: "supports_flat_f32 backend should be called via evaluate_flat_f32".to_owned(),
        })
    }

    fn evaluate_flat_f32(
        &mut self,
        jobs: &[FlatControllerJob<'_>],
        input_width: usize,
        inputs_f32: &[f32],
        inputs_finite: &[u8],
        outputs: &mut FlatOutputs,
    ) -> Result<(), CoreError> {
        let Some(first) = jobs.first() else {
            outputs.clear();
            return Ok(());
        };
        let out_w = first.controller.topology().raw_output_width();
        outputs.prepare(jobs.len(), out_w)?;
        let mut wide = vec![0.0_f64; input_width];
        for (index, (job, &finite)) in jobs.iter().zip(inputs_finite).enumerate() {
            if finite == 0 || (self.defer_every > 0 && index % self.defer_every == 0) {
                continue;
            }
            let src = &inputs_f32[index * input_width..(index + 1) * input_width];
            for (dst, &v) in wide.iter_mut().zip(src) {
                *dst = f64::from(v);
            }
            if let Ok(raw) = job.controller.evaluate_raw(&wide, &mut self.scratch) {
                let dst = &mut outputs.values[index * out_w..(index + 1) * out_w];
                dst.copy_from_slice(raw.as_slice());
                outputs.valid[index] = 1;
            }
        }
        Ok(())
    }
}

#[test]
fn flat_f32_batched_world_matches_reference_bit_for_bit_and_never_grows() {
    let config = config();
    for workers in [1, 4] {
        let w = NonZeroUsize::new(workers).expect("nonzero");
        let mut reference = found(&config);
        let mut batched = found(&config);
        reference.set_cpu_workers(w).expect("workers");
        batched.set_cpu_workers(w).expect("workers");

        let before = batched.allocated();
        let flat_batched_bytes = batched.flat_f32_batched_bytes();
        assert!(
            flat_batched_bytes > 0 && flat_batched_bytes < batched.batched_bytes(),
            "flat-F32 staging ({flat_batched_bytes}) must be strictly smaller than legacy ({})",
            batched.batched_bytes()
        );
        batched.set_controller_backend(Some(Box::new(FlatReferenceBatch {
            defer_every: 5,
            ..FlatReferenceBatch::default()
        })));
        assert_eq!(batched.controller_report().failure, None);
        let installed = batched.allocated();
        assert_eq!(
            installed.scratch,
            before.scratch + flat_batched_bytes,
            "workers={workers}"
        );
        // Resizing workers while a flat-F32 backend is installed must not
        // allocate unused legacy per-lane Observation buffers.
        batched.set_cpu_workers(w).expect("re-set workers");
        assert_eq!(
            batched.allocated().scratch,
            installed.scratch,
            "workers={workers}: set_cpu_workers must preserve flat-F32 scratch"
        );

        let (difference, evaluated, births) = race(&mut reference, &mut batched, 200);
        assert_eq!(difference, None, "workers={workers}: flat-f32 diverged");
        assert!(births > 0, "workers={workers}: must exercise newborns");
        assert_eq!(
            batched.allocated().scratch,
            installed.scratch,
            "workers={workers}: flat-f32 scratch grew"
        );
        let report = batched.controller_report();
        assert_eq!(report.failure, None);
        assert_eq!(report.reference_ticks, 0);
        assert_eq!(report.batched + report.deferred, evaluated);
        assert!(report.deferred > 0 && report.batched > 3 * report.deferred);

        batched.set_controller_backend(None);
        assert_eq!(batched.allocated().scratch, before.scratch);
    }
}

#[derive(Debug, Default)]
struct OverlappedFlatReferenceBatch {
    inner: FlatReferenceBatch,
    fail_on_call: Option<u64>,
    nonfinite_on_call: Option<(u64, f32)>,
    panic_on_call: Option<u64>,
    calls: u64,
}

impl ControllerBackend for OverlappedFlatReferenceBatch {
    fn describe(&self) -> String {
        "overlapped flat f32 reference batch (test)".to_owned()
    }

    fn resident_bytes(&self) -> u64 {
        self.inner.resident_bytes()
    }

    fn forget(&mut self) {}

    fn supports_flat_f32(&self) -> bool {
        true
    }

    fn prefers_cpu_overlap(&self) -> bool {
        true
    }

    fn evaluate(
        &mut self,
        jobs: &[ControllerJob<'_>],
        outputs: &mut Vec<Option<RawOutputs>>,
    ) -> Result<(), CoreError> {
        self.inner.evaluate(jobs, outputs)
    }

    #[expect(
        clippy::expect_used,
        reason = "fault injection requires completed fixture outputs"
    )]
    fn evaluate_flat_f32(
        &mut self,
        jobs: &[FlatControllerJob<'_>],
        input_width: usize,
        inputs_f32: &[f32],
        inputs_finite: &[u8],
        outputs: &mut FlatOutputs,
    ) -> Result<(), CoreError> {
        self.calls += 1;
        assert_ne!(
            self.panic_on_call,
            Some(self.calls),
            "injected off-CPU backend panic"
        );
        if self.fail_on_call == Some(self.calls) {
            outputs.clear();
            return Err(CoreError::StateConflict {
                operation: "overlapped test backend",
                detail: "injected mid-run overlap failure".to_owned(),
            });
        }
        self.inner
            .evaluate_flat_f32(jobs, input_width, inputs_f32, inputs_finite, outputs)?;
        if let Some((call, value)) = self.nonfinite_on_call
            && self.calls == call
        {
            let row = outputs
                .valid
                .iter()
                .position(|&valid| valid != 0)
                .expect("fault injection requires a completed controller");
            outputs.values[row * outputs.output_width] = value;
            // The whole failed batch must be discarded, including a finite
            // but incorrect row that a partial repair would otherwise keep.
            let last = outputs
                .valid
                .iter()
                .rposition(|&valid| valid != 0)
                .expect("a completed controller");
            assert_ne!(row, last, "fault injection needs two completed controllers");
            let other = &mut outputs.values[last * outputs.output_width];
            *other = f32::from_bits(other.to_bits() ^ 1);
        }
        Ok(())
    }
}

#[test]
fn overlapped_flat_f32_backend_matches_reference_and_recovers_on_failure() {
    // 1. Non-spatial world (512 founders) on 2 and 4 workers, plus mid-run failure recovery.
    let small = config();
    for (workers, fail_on) in [(2_usize, None), (4_usize, None), (4_usize, Some(5_u64))] {
        let w = NonZeroUsize::new(workers).expect("nonzero");
        let mut reference = found(&small);
        let mut overlapped = found(&small);
        reference.set_cpu_workers(w).expect("workers");
        overlapped.set_cpu_workers(w).expect("workers");
        overlapped.set_controller_backend(Some(Box::new(OverlappedFlatReferenceBatch {
            inner: FlatReferenceBatch {
                defer_every: 7,
                ..FlatReferenceBatch::default()
            },
            fail_on_call: fail_on,
            nonfinite_on_call: None,
            panic_on_call: None,
            calls: 0,
        })));
        let installed = overlapped.allocated();
        let (difference, _, _) = race(&mut reference, &mut overlapped, 24);
        assert_eq!(
            difference, None,
            "small world workers={workers} fail_on={fail_on:?} diverged"
        );
        assert_eq!(
            overlapped.allocated().scratch,
            installed.scratch,
            "small world workers={workers} fail_on={fail_on:?}: scratch grew"
        );
        if fail_on.is_some() {
            assert_eq!(overlapped.controller_report().reference_ticks, 1);
            assert!(
                overlapped
                    .controller_report()
                    .failure
                    .as_deref()
                    .is_some_and(|s| s.contains("injected mid-run overlap failure"))
            );
        } else {
            assert_eq!(overlapped.controller_report().failure, None);
            assert_eq!(overlapped.controller_report().reference_ticks, 0);
        }
    }

    // 2. A larger non-spatial world still below the 8,192-founder spatial
    // threshold exercises overlapped uptake and mid-run failure recovery.
    let medium_toml = PRESET
        .replace("initial_count = 4096", "initial_count = 2048")
        .replace("maximum_count = 16384", "maximum_count = 4096");
    let medium_cfg = ValidatedConfig::from_toml(&medium_toml).expect("medium config validates");
    for fail_on in [None, Some(3_u64)] {
        let w = NonZeroUsize::new(4).expect("nonzero");
        let mut reference = found(&medium_cfg);
        let mut overlapped = found(&medium_cfg);
        reference.set_cpu_workers(w).expect("workers");
        overlapped.set_cpu_workers(w).expect("workers");
        overlapped.set_controller_backend(Some(Box::new(OverlappedFlatReferenceBatch {
            inner: FlatReferenceBatch {
                defer_every: 11,
                ..FlatReferenceBatch::default()
            },
            fail_on_call: fail_on,
            nonfinite_on_call: None,
            panic_on_call: None,
            calls: 0,
        })));
        let installed = overlapped.allocated();
        let (difference, _, _) = race(&mut reference, &mut overlapped, 10);
        assert_eq!(
            difference, None,
            "medium world fail_on={fail_on:?} diverged"
        );
        assert_eq!(
            overlapped.allocated().scratch,
            installed.scratch,
            "medium world fail_on={fail_on:?}: scratch grew"
        );
    }

    // 3. Large spatial-tiled world (`8,192` rows >= SPATIAL_PASS1_MIN_ROWS,
    // `256x128 = 32,768` cells >= SPATIAL_PASS1_MIN_CELLS, `24,576` capacity >=
    // SETTLE_TILE_THRESHOLD) exercises the full overlapped pipeline:
    // Phase 5 uptake + Phase 6 fused chemistry + pre-settled Stages 1-3 +
    // overlapped Phase 9 `apply_grants_on` + parallel `reset_and_append_all_on`
    // + mid-tick `Batched::Recovered` recovery after `observed` was debited.
    let large_cfg = large_spatial_config();
    for fail_on in [None, Some(2_u64)] {
        let w = NonZeroUsize::new(4).expect("nonzero");
        let mut reference = found(&large_cfg);
        let mut overlapped = found(&large_cfg);
        reference.set_cpu_workers(w).expect("workers");
        overlapped.set_cpu_workers(w).expect("workers");
        overlapped.set_controller_backend(Some(Box::new(OverlappedFlatReferenceBatch {
            inner: FlatReferenceBatch {
                defer_every: 17,
                ..FlatReferenceBatch::default()
            },
            fail_on_call: fail_on,
            nonfinite_on_call: None,
            panic_on_call: None,
            calls: 0,
        })));
        let installed = overlapped.allocated();
        let (difference, _, _) = race(&mut reference, &mut overlapped, 4);
        assert_eq!(
            difference, None,
            "large overlapped spatial world fail_on={fail_on:?} diverged"
        );
        assert_eq!(
            overlapped.allocated().scratch,
            installed.scratch,
            "large overlapped spatial world fail_on={fail_on:?}: scratch grew"
        );
        if fail_on.is_some() {
            assert_eq!(overlapped.controller_report().reference_ticks, 1);
            assert!(
                overlapped
                    .controller_report()
                    .failure
                    .as_deref()
                    .is_some_and(|s| s.contains("injected mid-run overlap failure"))
            );
        } else {
            assert_eq!(overlapped.controller_report().failure, None);
            assert_eq!(overlapped.controller_report().reference_ticks, 0);
        }
    }
}

/// A malformed device result is a backend failure, not a numerical failure
/// of the ecology. In the large case the overlapped CPU stages have already
/// debited the observation field, so recovery must use the original inputs.
#[test]
fn nonfinite_backend_outputs_recover_before_and_after_the_overlapped_field_debit() {
    let large = large_spatial_config();
    let small = config();
    for (config, workers) in [(&large, 4), (&small, 1), (&small, 2)] {
        for value in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
            let workers = NonZeroUsize::new(workers).expect("nonzero");
            let mut reference = found(config);
            let mut batched = found(config);
            reference
                .set_cpu_workers(NonZeroUsize::MIN)
                .expect("scalar oracle");
            batched.set_cpu_workers(workers).expect("workers");
            batched.set_controller_backend(Some(Box::new(OverlappedFlatReferenceBatch {
                inner: FlatReferenceBatch {
                    defer_every: 17,
                    ..FlatReferenceBatch::default()
                },
                nonfinite_on_call: Some((2, value)),
                ..OverlappedFlatReferenceBatch::default()
            })));
            let (difference, _, _) = race(&mut reference, &mut batched, 4);
            assert_eq!(
                difference, None,
                "workers={workers}, invalid output={value:?} changed the world"
            );
            let report = batched.controller_report();
            assert_eq!(report.reference_ticks, 1, "faulty backend must be dropped");
            assert!(
                report.failure.is_some(),
                "the backend fault must be reported"
            );
            assert!(report.batched > 0, "the first batch must succeed");

            if workers.get() == 4 && value.is_nan() {
                // A recovered candidate can still be cancelled. Neither the
                // early field debit nor the failed output may be published.
                batched.set_controller_backend(Some(Box::new(OverlappedFlatReferenceBatch {
                    nonfinite_on_call: Some((1, value)),
                    ..OverlappedFlatReferenceBatch::default()
                })));
                let before = batched.digest();
                let Advance::Ready(candidate) = batched.advance().expect("recovered candidate")
                else {
                    panic!("the world unexpectedly paused");
                };
                candidate.cancel();
                assert_eq!(batched.digest(), before, "cancel changed committed state");
                assert_eq!(race(&mut reference, &mut batched, 2).0, None);
            }
        }
    }
}

#[test]
fn an_overlapped_backend_panic_recovers_from_the_original_observation_field() {
    let config = large_spatial_config();
    let workers = NonZeroUsize::new(4).expect("nonzero");
    let mut reference = found(&config);
    let mut batched = found(&config);
    reference
        .set_cpu_workers(NonZeroUsize::MIN)
        .expect("scalar oracle");
    batched.set_cpu_workers(workers).expect("workers");
    batched.set_controller_backend(Some(Box::new(OverlappedFlatReferenceBatch {
        panic_on_call: Some(2),
        ..OverlappedFlatReferenceBatch::default()
    })));
    assert_eq!(race(&mut reference, &mut batched, 4).0, None);
    let report = batched.controller_report();
    assert_eq!(report.reference_ticks, 1);
    assert!(
        report.failure.is_some(),
        "the backend panic must be reported"
    );
}

/// Exercise both controller ports with held actions already present. V2 adds
/// motor actions and an epigenetic state tail, so retaining actions must not
/// overwrite or accidentally freeze the newly computed recurrent state.
#[test]
fn frozen_decisions_batch_paths_match_reference_and_do_not_hide_invalid_outputs() {
    for model in [
        FIELD_ECOLOGY_V1_FROZEN_DECISIONS,
        FIELD_ECOLOGY_V2_FROZEN_DECISIONS,
    ] {
        let mut cfg = config().config().clone();
        cfg.model = model.to_owned();
        cfg.population.maximum_count = 1024;
        cfg.controller.hidden_widths = vec![8];
        cfg.controller.evaluation_interval_ticks = 4;
        if model == FIELD_ECOLOGY_V2_FROZEN_DECISIONS {
            apply_feature_overrides(
                &mut cfg,
                &[
                    FeatureOverride::V1Compat,
                    FeatureOverride::Enable("so2-motor,epigenetic-recurrence".to_owned()),
                ],
            )
            .expect("v2 dynamic controller");
        }
        let cfg = validate(cfg).expect("frozen config");
        for flat in [false, true] {
            let mut reference = found(&cfg);
            let mut batched = found(&cfg);
            reference
                .set_cpu_workers(NonZeroUsize::MIN)
                .expect("one worker");
            batched
                .set_cpu_workers(NonZeroUsize::new(4).expect("four"))
                .expect("four workers");
            let backend: Box<dyn ControllerBackend> = if flat {
                Box::new(FlatReferenceBatch {
                    defer_every: 7,
                    ..FlatReferenceBatch::default()
                })
            } else {
                Box::new(ReferenceBatch {
                    defer_every: 7,
                    ..ReferenceBatch::default()
                })
            };
            batched.set_controller_backend(Some(backend));
            let (difference, evaluated, _) = race(&mut reference, &mut batched, 24);
            assert_eq!(difference, None, "{model}, flat={flat}");
            let report = batched.controller_report();
            assert_eq!(report.failure, None);
            assert_eq!(report.batched + report.deferred, evaluated);
            assert!(report.batched > 0 && report.deferred > 0);
        }

        let mut reference = found(&cfg);
        let mut malformed = found(&cfg);
        reference
            .set_cpu_workers(NonZeroUsize::MIN)
            .expect("one worker");
        malformed
            .set_cpu_workers(NonZeroUsize::new(4).expect("four"))
            .expect("four workers");
        malformed.set_controller_backend(Some(Box::new(OverlappedFlatReferenceBatch {
            nonfinite_on_call: Some((2, f32::NAN)),
            ..OverlappedFlatReferenceBatch::default()
        })));
        assert_eq!(race(&mut reference, &mut malformed, 8).0, None, "{model}");
        let report = malformed.controller_report();
        assert!(
            report.batched > 0,
            "the initial actions came from a successful batch"
        );
        assert_eq!(
            report.reference_ticks, 1,
            "invalid discarded actions still recover"
        );
        assert!(
            report.failure.is_some(),
            "frozen decisions must not hide backend faults"
        );
    }
}

/// Shuffling waits for both completed and deferred evaluations, including
/// whole-batch reference recovery. A backend requesting early CPU overlap
/// must still apply the same cohort permutation before movement and uptake.
#[test]
fn shuffled_decisions_batch_paths_and_recovery_match_reference() {
    for model in [
        FIELD_ECOLOGY_V1_SHUFFLED_DECISIONS,
        FIELD_ECOLOGY_V2_SHUFFLED_DECISIONS,
    ] {
        let mut cfg = RunConfig::from_toml(PRESET).expect("the preset parses");
        cfg.model = model.to_owned();
        cfg.world.width = 32.0;
        cfg.world.height = 32.0;
        cfg.world.grid_width = 32;
        cfg.world.grid_height = 32;
        cfg.sources.count = 1;
        cfg.sources.sigma_world_units = 3.0;
        cfg.population.initial_count = 8;
        cfg.population.maximum_count = 64;
        cfg.population.initial_energy = 100.0;
        cfg.controller.hidden_widths = vec![8];
        // Four due jobs leave two completed rows after deferrals, so the
        // nonfinite fixture also corrupts a different, finite output row.
        cfg.controller.evaluation_interval_ticks = 2;
        cfg.architecture_mutation.enabled = false;
        cfg.reproduction.maximum_attempt_rate_per_second = 0.0;
        if model == FIELD_ECOLOGY_V2_SHUFFLED_DECISIONS {
            apply_feature_overrides(
                &mut cfg,
                &[
                    FeatureOverride::V1Compat,
                    FeatureOverride::Enable("so2-motor,epigenetic-recurrence".to_owned()),
                ],
            )
            .expect("v2 dynamic controller");
        }
        let cfg = validate(cfg).expect("shuffled config");
        let cases: [(&str, Box<dyn ControllerBackend>, bool); 5] = [
            (
                "legacy",
                Box::new(ReferenceBatch {
                    defer_every: 3,
                    ..ReferenceBatch::default()
                }),
                false,
            ),
            (
                "flat",
                Box::new(FlatReferenceBatch {
                    defer_every: 3,
                    ..FlatReferenceBatch::default()
                }),
                false,
            ),
            (
                "overlap",
                Box::new(OverlappedFlatReferenceBatch {
                    inner: FlatReferenceBatch {
                        defer_every: 3,
                        ..FlatReferenceBatch::default()
                    },
                    ..OverlappedFlatReferenceBatch::default()
                }),
                false,
            ),
            (
                "overlap failure",
                Box::new(OverlappedFlatReferenceBatch {
                    inner: FlatReferenceBatch {
                        defer_every: 3,
                        ..FlatReferenceBatch::default()
                    },
                    fail_on_call: Some(2),
                    ..OverlappedFlatReferenceBatch::default()
                }),
                true,
            ),
            (
                "overlap nonfinite",
                Box::new(OverlappedFlatReferenceBatch {
                    inner: FlatReferenceBatch {
                        defer_every: 3,
                        ..FlatReferenceBatch::default()
                    },
                    nonfinite_on_call: Some((2, f32::NAN)),
                    ..OverlappedFlatReferenceBatch::default()
                }),
                true,
            ),
        ];
        for (path, backend, fails) in cases {
            if path.starts_with("overlap") {
                assert!(backend.prefers_cpu_overlap(), "{model}, {path}");
            }
            let mut reference = found(&cfg);
            let mut batched = found(&cfg);
            reference
                .set_cpu_workers(NonZeroUsize::MIN)
                .expect("one worker");
            batched
                .set_cpu_workers(NonZeroUsize::new(4).expect("four"))
                .expect("four workers");
            batched.set_controller_backend(Some(backend));
            let (difference, evaluated, _) = race(&mut reference, &mut batched, 8);
            assert_eq!(difference, None, "{model}, {path}");
            let report = batched.controller_report();
            assert!(report.batched > 0 && report.deferred > 0, "{model}, {path}");
            assert_eq!(report.failure.is_some(), fails, "{model}, {path}");
            assert_eq!(report.reference_ticks, u64::from(fails), "{model}, {path}");
            if !fails {
                assert_eq!(
                    report.batched + report.deferred,
                    evaluated,
                    "{model}, {path}"
                );
            }
        }
    }
}

/// The large-world fused spatial path also writes held outputs. Verify its
/// overlap and recovery after an early field debit against a scalar oracle.
#[test]
fn frozen_decisions_spatial_overlap_and_recovery_match_reference() {
    let mut cfg = large_spatial_config().config().clone();
    cfg.model = FIELD_ECOLOGY_V1_FROZEN_DECISIONS.to_owned();
    cfg.controller.hidden_widths = vec![8];
    let cfg = validate(cfg).expect("large frozen config");
    let mut reference = found(&cfg);
    let mut overlapped = found(&cfg);
    reference
        .set_cpu_workers(NonZeroUsize::MIN)
        .expect("one worker");
    overlapped
        .set_cpu_workers(NonZeroUsize::new(4).expect("four"))
        .expect("four workers");
    overlapped.set_controller_backend(Some(Box::new(OverlappedFlatReferenceBatch {
        inner: FlatReferenceBatch {
            defer_every: 17,
            ..FlatReferenceBatch::default()
        },
        nonfinite_on_call: Some((2, f32::NAN)),
        ..OverlappedFlatReferenceBatch::default()
    })));
    assert_eq!(race(&mut reference, &mut overlapped, 4).0, None);
    let report = overlapped.controller_report();
    assert!(report.batched > 0 && report.deferred > 0);
    assert_eq!(report.reference_ticks, 1);
    assert!(report.failure.is_some());
}

/// Fail at a caller-thread boundary, including readback after the overlapped
/// grant debit. Querying the backend after its panic is itself a test failure.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum PanicSite {
    Legacy,
    Flat,
    Stage,
    Collect,
}

#[derive(Debug)]
struct PanickingBatch {
    site: PanicSite,
    poisoned: bool,
}

impl PanickingBatch {
    #[expect(
        clippy::panic,
        reason = "inject an unwinding backend at the selected port"
    )]
    fn fail(&mut self, site: PanicSite) -> ! {
        assert_eq!(self.site, site, "wrong controller dispatch");
        self.poisoned = true;
        panic!("injected {site:?} panic")
    }
}

impl ControllerBackend for PanickingBatch {
    fn describe(&self) -> String {
        format!("fault injection at {:?}", self.site)
    }

    fn resident_bytes(&self) -> u64 {
        assert!(!self.poisoned, "queried a failed backend");
        0
    }

    fn forget(&mut self) {}

    fn supports_flat_f32(&self) -> bool {
        self.site != PanicSite::Legacy
    }

    fn prefers_cpu_overlap(&self) -> bool {
        matches!(self.site, PanicSite::Stage | PanicSite::Collect)
    }

    fn evaluate(
        &mut self,
        _: &[ControllerJob<'_>],
        outputs: &mut Vec<Option<RawOutputs>>,
    ) -> Result<(), CoreError> {
        outputs.push(None);
        self.fail(PanicSite::Legacy)
    }

    fn evaluate_flat_f32(
        &mut self,
        _: &[FlatControllerJob<'_>],
        _: usize,
        _: &[f32],
        _: &[u8],
        outputs: &mut FlatOutputs,
    ) -> Result<(), CoreError> {
        outputs.values.push(999.0);
        self.fail(PanicSite::Flat)
    }

    fn stage_flat_f32(
        &mut self,
        _: &[FlatControllerJob<'_>],
        _: usize,
        _: &[f32],
        _: &[u8],
        _: &mut FlatOutputs,
    ) -> Result<bool, CoreError> {
        if self.site == PanicSite::Stage {
            self.fail(PanicSite::Stage);
        }
        Ok(true)
    }

    fn submit_staged_flat_f32(
        &mut self,
        _: &[FlatControllerJob<'_>],
        _: usize,
        _: &[f32],
    ) -> Result<bool, CoreError> {
        Ok(true)
    }

    fn collect_staged_flat_f32(
        &mut self,
        _: &[FlatControllerJob<'_>],
        _: usize,
        outputs: &mut FlatOutputs,
    ) -> Result<(), CoreError> {
        outputs.values.push(999.0);
        self.fail(PanicSite::Collect)
    }
}

#[test]
fn caller_thread_controller_panics_retire_the_backend_and_preserve_world_history() {
    let small = config();
    let spatial = large_spatial_config();
    for (site, cfg, workers) in [
        (PanicSite::Legacy, &small, 1),
        (PanicSite::Flat, &small, 1),
        (PanicSite::Stage, &small, 2),
        (PanicSite::Collect, &small, 2),
        (PanicSite::Stage, &spatial, 4),
        (PanicSite::Collect, &spatial, 4),
    ] {
        let mut reference = found(cfg);
        let mut batched = found(cfg);
        batched
            .set_cpu_workers(NonZeroUsize::new(workers).expect("nonzero"))
            .expect("workers");
        batched.set_controller_backend(Some(Box::new(PanickingBatch {
            site,
            poisoned: false,
        })));
        assert_eq!(race(&mut reference, &mut batched, 2).0, None, "{site:?}");
        let report = batched.controller_report();
        assert_eq!(report.reference_ticks, 1, "{site:?}");
        assert!(
            report
                .failure
                .as_ref()
                .is_some_and(|s| s.contains("controller backend panicked"))
        );
    }
}
