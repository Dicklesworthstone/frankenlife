//! A broken device batch must not contaminate the committed observation or
//! displace valid CPU simulation, including on a 34-plane trail field.

#![allow(
    clippy::expect_used,
    reason = "test helpers: a failure in one is a test failure"
)]

use flife_core::{CoreError, RunConfig, ValidatedConfig, validate};
use flife_engine::{Arrangement, NumericalProfile, Stepped, World};
use flife_field::{
    CARRIER1_ENERGY_PLANE, DualRawSample, FieldState, RawSample, SensorBackend, SensorPyramid,
    SensorQuery,
};

const PRESET: &str = include_str!("../../../presets/reference-small-world.toml");

#[derive(Clone, Copy, Debug)]
enum Fault {
    Stale,
    Value,
    Dx,
    Dy,
    NegativeEnergy,
}

#[derive(Debug)]
struct BrokenBatch {
    fault: Fault,
    calls: usize,
    fail_at: usize,
    bounded_levels: Option<std::sync::Arc<std::sync::Mutex<Vec<u32>>>>,
}

impl BrokenBatch {
    fn omit(&mut self, pyramid: &SensorPyramid) -> bool {
        if let Some(levels) = &self.bounded_levels {
            levels.lock().expect("observations").push(pyramid.levels());
        }
        self.calls += 1;
        self.calls == self.fail_at && matches!(self.fault, Fault::Stale)
    }

    fn corrupt<const N: usize>(
        &self,
        values: &mut [f64; N],
        dx: &mut [f64; N],
        dy: &mut [f64; N],
        energy: usize,
    ) {
        match self.fault {
            Fault::Value => values[N - 1] = f64::NAN,
            Fault::Dx => dx[N - 1] = f64::INFINITY,
            Fault::Dy => dy[N - 1] = f64::NEG_INFINITY,
            Fault::NegativeEnergy => values[energy] = -1.0,
            Fault::Stale => unreachable!("no samples written"),
        }
    }
}

impl SensorBackend for BrokenBatch {
    fn accepts_scale_bounded_pyramid(&self) -> bool {
        self.bounded_levels.is_some()
    }

    fn describe(&self) -> String {
        "partially written sensor readback".into()
    }

    fn sample(
        &mut self,
        pyramid: &SensorPyramid,
        field: &FieldState,
        queries: &[SensorQuery],
        samples: &mut Vec<RawSample>,
    ) -> Result<(), CoreError> {
        if self.omit(pyramid) {
            return Ok(());
        }
        samples.clear();
        let view = pyramid.view(field)?;
        for query in queries {
            samples.push(view.sample(query.position, query.scale)?);
        }
        if self.calls == self.fail_at {
            // An otherwise plausible, wrong companion row must be discarded
            // along with the detectably invalid final row.
            samples[0].dx[0] += 1000.0;
            let row = samples.last_mut().expect("founders");
            self.corrupt(&mut row.values, &mut row.dx, &mut row.dy, 0);
        }
        Ok(())
    }

    fn sample_dual(
        &mut self,
        pyramid: &SensorPyramid,
        field: &FieldState,
        queries: &[SensorQuery],
        samples: &mut Vec<DualRawSample>,
    ) -> Result<(), CoreError> {
        if self.omit(pyramid) {
            return Ok(());
        }
        samples.clear();
        let view = pyramid.view(field)?;
        for query in queries {
            samples.push(view.sample_dual(query.position, query.scale)?);
        }
        if self.calls == self.fail_at {
            samples[0].dx[0] += 1000.0;
            let row = samples.last_mut().expect("founders");
            self.corrupt(
                &mut row.values,
                &mut row.dx,
                &mut row.dy,
                CARRIER1_ENERGY_PLANE as usize,
            );
        }
        Ok(())
    }
}

#[test]
fn malformed_sensor_batches_retry_the_whole_tick_and_retire_the_backend() {
    for dual in [false, true] {
        let mut toml = PRESET
            .replace("initial_count = 4096", "initial_count = 16")
            .replace("maximum_count = 16384", "maximum_count = 32");
        if dual {
            toml = toml.replace("field-ecology-v1", "field-ecology-v2");
            toml.push_str("\n[v2]\nprofile = \"minimal\"\n[v2.carriers]\nenabled = true\n");
        }
        let config = ValidatedConfig::from_toml(&toml).expect("compact preset");
        let found = || {
            World::found(
                &config,
                Arrangement::FreeList,
                NumericalProfile::reference_f32().expect("reference profile"),
            )
            .expect("world")
        };
        let mut reference = found();
        let expected = std::array::from_fn::<_, 3, _>(|_| {
            assert!(matches!(reference.step(), Ok(Stepped::Published(_))));
            reference.digest()
        });
        for fault in [
            Fault::Stale,
            Fault::Value,
            Fault::Dx,
            Fault::Dy,
            Fault::NegativeEnergy,
        ] {
            let mut world = found();
            world.set_sensor_backend(Some(Box::new(BrokenBatch {
                fault,
                calls: 0,
                fail_at: 2,
                bounded_levels: None,
            })));
            for digest in &expected {
                assert!(
                    matches!(world.step(), Ok(Stepped::Published(_))),
                    "{dual} {fault:?}"
                );
                assert_eq!(&world.digest(), digest, "{dual} {fault:?}");
            }
            let report = world.sensor_report();
            assert_eq!((report.ticks, report.reference_ticks), (1, 1), "{report:?}");
            let reason = report.failure.as_deref().expect("sensor backend retired");
            assert!(
                reason.contains(if matches!(fault, Fault::Stale) {
                    "0 samples"
                } else {
                    "backend row"
                }),
                "{reason}"
            );
        }
    }
}

/// A full-pyramid device uses the independent scalar sampler on every row.
/// The CPU route starts with the base field and must grow its built levels
/// when a child's immutable genome introduces a larger sensing scale.
#[test]
fn bounded_world_matches_full_pyramid_across_heritable_scale_changes() {
    let mut config = RunConfig::from_toml(PRESET).expect("preset");
    config.world.width = 32.0;
    config.world.height = 32.0;
    config.world.grid_width = 32;
    config.world.grid_height = 32;
    config.population.initial_count = 16;
    config.population.maximum_count = 256;
    config.population.initial_energy = 8.0;
    config.reproduction.cooldown_seconds = 1.0 / 128.0;
    config.reproduction.maximum_attempt_rate_per_second = 128.0;
    config.mutation.sensing_log_scale_standard_deviation = 0.7;
    let config = validate(config).expect("world with early mutations");
    let found = || {
        World::found(
            &config,
            Arrangement::FreeList,
            NumericalProfile::reference_f32().expect("profile"),
        )
        .expect("world")
    };
    let mut world = found();
    let mut reference = found();
    reference.set_sensor_backend(Some(Box::new(BrokenBatch {
        calls: 0,
        fault: Fault::Stale,
        fail_at: usize::MAX,
        bounded_levels: None,
    })));
    let levels = std::sync::Arc::new(std::sync::Mutex::new(Vec::new()));
    let mut bounded = found();
    bounded.set_sensor_backend(Some(Box::new(BrokenBatch {
        calls: 0,
        fault: Fault::Stale,
        fail_at: 13,
        bounded_levels: Some(levels.clone()),
    })));
    let mut saw_larger_scale = false;
    for _ in 0..14 {
        assert!(matches!(world.step(), Ok(Stepped::Published(_))));
        assert!(matches!(reference.step(), Ok(Stepped::Published(_))));
        assert_eq!(world.digest(), reference.digest());
        assert!(matches!(bounded.step(), Ok(Stepped::Published(_))));
        assert_eq!(bounded.digest(), reference.digest());
        saw_larger_scale |= world
            .population()
            .iter_with_genomes()
            .any(|(_, genome)| genome.is_some_and(|g| g.traits().sensing_scale() > 1.0));
    }
    assert!(saw_larger_scale, "a child must exercise a coarse level");
    assert_eq!(reference.sensor_report().ticks, 14);
    let observed = levels.lock().expect("observed pyramid depths");
    assert_eq!(observed.len(), 13);
    assert_eq!(observed[0], 0, "founders sample only the finest field");
    assert!(
        observed.iter().any(|&depth| depth > 0),
        "mutated scales need coarse samples"
    );
    let report = bounded.sensor_report();
    assert_eq!((report.ticks, report.reference_ticks), (12, 1));
    assert!(
        report
            .failure
            .as_deref()
            .is_some_and(|failure| failure.contains("0 samples"))
    );
}
