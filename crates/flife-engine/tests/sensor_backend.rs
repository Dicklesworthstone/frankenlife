//! A broken device batch must not contaminate the committed observation or
//! displace valid CPU simulation, including on a 34-plane trail field.

use flife_core::{CoreError, ValidatedConfig};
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
}

impl BrokenBatch {
    fn omit(&mut self) -> bool {
        self.calls += 1;
        self.calls == 2 && matches!(self.fault, Fault::Stale)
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
        if self.omit() {
            return Ok(());
        }
        samples.clear();
        let view = pyramid.view(field)?;
        for query in queries {
            samples.push(view.sample(query.position, query.scale)?);
        }
        if self.calls == 2 {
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
        if self.omit() {
            return Ok(());
        }
        samples.clear();
        let view = pyramid.view(field)?;
        for query in queries {
            samples.push(view.sample_dual(query.position, query.scale)?);
        }
        if self.calls == 2 {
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
            world.set_sensor_backend(Some(Box::new(BrokenBatch { fault, calls: 0 })));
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
