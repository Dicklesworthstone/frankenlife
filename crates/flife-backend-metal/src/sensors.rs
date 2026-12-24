//! FL-031 (`flife-8le`), second part: phase 3's sensor pyramid and its
//! sampling on Metal (plan §6.1, §8.1, §10.7). [`MetalSensors`] is a
//! [`SensorBackend`]: every organism's raw sample, bit-identical to
//! [`flife_field::PyramidView::sample`].
//!
//! The work is split by what each side does best:
//! - the device builds every coarse level (`positive-box-v1`'s 2×2
//!   averages of densities) and samples every organism's 33 planes at its
//!   one or two levels, value and derivatives, blended by `log-linear-v1`'s
//!   weight, in `sensors.metal` on `softfloat64.metal`'s binary64;
//! - the host gives each query its level, blend weight and corner cells
//!   through flife-field's own [`SensorPyramid::blend`] and
//!   [`SensorPyramid::corners`], so the position wrapping and the floor
//!   are the reference's own code.
//!
//! One tick is one command: the levels, then the samples. The field is
//! copied to the device and the samples back every tick; nothing is resident
//! yet (see the crate contract's known gaps).

use flife_core::CoreError;
use flife_field::grid::{DUAL_CARRIER_PLANES, FIELD_PLANES};
use flife_field::{
    Corners, DualRawSample, FieldGrid, FieldLayout, FieldState, RawSample, SensorBackend,
    SensorPyramid, SensorQuery,
};
use ft_kernel_metal::compute::{Grid, MathMode, Pipeline};

use crate::owner::{DeviceOwner, Kernel, Limits, Owned, Purpose, metal};

/// The sensor kernel source, with the software binary64 ahead of it.
pub const SENSORS_MSL: &str = concat!(
    include_str!("softfloat64.metal"),
    include_str!("sensors.metal")
);

/// Planes per single-carrier level (`33`) and dual-carrier level (`34`).
const PLANES: usize = FIELD_PLANES as usize;
const DUAL_PLANES: usize = DUAL_CARRIER_PLANES as usize;

/// `sensors.metal`'s layouts.
const QUERY: usize = 20;
const Q_LEVEL: usize = 0;
const Q_BLENDS: usize = 1;
const Q_LOW: usize = 2;
const Q_HIGH: usize = 10;
const Q_T: usize = 18;
const S_HEADER: usize = 5;
const S_LEVEL: usize = 7;
const LEVEL_WORDS: usize = 7;
/// Words of one query's samples: three arrays of `planes` binary64 values.
const SAMPLE_WORDS_SINGLE: usize = 3 * PLANES * 2;
const SAMPLE_WORDS_DUAL: usize = 3 * DUAL_PLANES * 2;

/// Threads per threadgroup.
const THREADS: usize = 256;

fn words(value: f64) -> [u32; 2] {
    let bits = value.to_bits();
    [(bits & 0xFFFF_FFFF) as u32, (bits >> 32) as u32]
}

fn put(target: &mut [u32], at: usize, value: f64) {
    target[at..at + 2].copy_from_slice(&words(value));
}

fn overflow() -> CoreError {
    CoreError::Overflow {
        quantity: "metal sensor size",
    }
}

fn word(value: usize) -> Result<u32, CoreError> {
    u32::try_from(value).map_err(|_| overflow())
}

/// One level's place in the levels buffer.
#[derive(Debug, Clone, Copy)]
struct Level {
    cells_x: usize,
    cells_y: usize,
    /// Its first value in the levels buffer (level 0 is the field).
    offset: usize,
}

/// The device buffers for one pyramid (`33` or `34` planes) and a query capacity.
#[derive(Debug)]
struct Buffers {
    grid: FieldGrid,
    planes: usize,
    levels: u32,
    coarse_values: usize,
    capacity: usize,
    field: Owned<f32>,
    pyramid: Owned<u32>,
    level_params: Vec<Owned<u32>>,
    sample_params: Owned<u32>,
    queries: Owned<u32>,
    samples: Owned<u32>,
}

/// What the host prepares and reads back each tick.
#[derive(Debug, Default)]
struct Host {
    queries: Vec<u32>,
    samples: Vec<u32>,
}

/// Phase 3's sampling on Metal; see the module documentation.
pub struct MetalSensors {
    owner: DeviceOwner,
    first: Pipeline,
    next: Pipeline,
    sample: Pipeline,
    buffers: Option<Buffers>,
    host: Host,
}

impl std::fmt::Debug for MetalSensors {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("MetalSensors")
            .field("device", &self.owner.device_name())
            .field("buffers", &self.buffers)
            .finish_non_exhaustive()
    }
}

/// Every level's geometry and offset, level 0 first.
fn layout(pyramid: &SensorPyramid) -> Result<Vec<Level>, CoreError> {
    let planes = pyramid.planes();
    let mut levels = Vec::new();
    let mut offset = 0_usize;
    for level in 0..=pyramid.levels() {
        let geometry = pyramid.level_grid(level).ok_or_else(overflow)?;
        let (cells_x, cells_y) = (geometry.cells_x as usize, geometry.cells_y as usize);
        levels.push(Level {
            cells_x,
            cells_y,
            offset: if level == 0 { 0 } else { offset },
        });
        if level > 0 {
            offset = cells_x
                .checked_mul(cells_y)
                .and_then(|cells| cells.checked_mul(planes))
                .and_then(|values| offset.checked_add(values))
                .ok_or_else(overflow)?;
        }
    }
    Ok(levels)
}

impl MetalSensors {
    /// Open the default Metal device and compile the sensor kernels.
    ///
    /// # Errors
    /// [`CoreError::MissingCapability`] without a Metal device (always, off
    /// macOS); [`CoreError::StateConflict`] if the kernels do not compile.
    pub fn open() -> Result<Self, CoreError> {
        Self::with_owner(DeviceOwner::open(Limits::UNBOUNDED)?)
    }

    /// The sensor kernels on `owner`'s device; their buffers are `owner`'s.
    ///
    /// # Errors
    /// [`CoreError::StateConflict`] if the kernels do not compile.
    pub fn with_owner(owner: DeviceOwner) -> Result<Self, CoreError> {
        let library = owner.library(SENSORS_MSL, MathMode::Safe)?;
        let pipeline = |name: &str| library.pipeline(name).map_err(metal);
        Ok(Self {
            first: pipeline("pyramid_first")?,
            next: pipeline("pyramid_next")?,
            sample: pipeline("sensor_sample")?,
            owner,
            buffers: None,
            host: Host::default(),
        })
    }

    /// The device's name.
    #[must_use]
    pub fn device_name(&self) -> String {
        self.owner.device_name()
    }

    /// The owner of every buffer these kernels use.
    #[must_use]
    pub const fn owner(&self) -> &DeviceOwner {
        &self.owner
    }

    /// Buffers for `pyramid` and at least `count` queries, allocated on
    /// first use and again when the pyramid changes or the queries outgrow
    /// them; the old ones retire when dropped.
    fn ensure_buffers(
        &mut self,
        pyramid: &SensorPyramid,
        levels: &[Level],
        count: usize,
    ) -> Result<(), CoreError> {
        let grid = *pyramid.grid();
        let planes = pyramid.planes();
        let prior = self
            .buffers
            .as_ref()
            .filter(|b| b.grid == grid && b.planes == planes);
        if prior.is_some_and(|b| b.levels >= pyramid.levels() && b.capacity >= count) {
            return Ok(());
        }
        // Retain the largest geometry and query capacity seen on this grid.
        // A finer batch binds only its active prefix, even after a coarser batch.
        let depth = prior.map_or_else(|| pyramid.levels(), |b| b.levels.max(pyramid.levels()));
        let previous_values = prior.map_or(0, |b| b.coarse_values);
        let capacity = count
            .max(prior.map_or(1, |b| b.capacity))
            .checked_next_power_of_two()
            .ok_or_else(overflow)?;
        self.buffers = None;
        let cells = usize::try_from(grid.cell_count()).map_err(|_| overflow())?;
        let values = cells.checked_mul(planes).ok_or_else(overflow)?;
        let sample_words = 3 * planes * 2;
        let coarse = levels.last().map_or(0, |last| {
            if levels.len() > 1 {
                last.offset + last.cells_x * last.cells_y * planes
            } else {
                0
            }
        });
        let coarse = coarse.max(previous_values);
        let owner = &self.owner;
        let mut level_params = Vec::new();
        for _ in 0..depth {
            level_params.push(owner.zeroed_owned(LEVEL_WORDS)?);
        }
        self.buffers = Some(Buffers {
            grid,
            planes,
            levels: depth,
            coarse_values: coarse,
            capacity,
            field: owner.zeroed_owned(values)?,
            pyramid: owner.zeroed_owned(coarse.checked_mul(2).ok_or_else(overflow)?.max(2))?,
            level_params,
            sample_params: owner.zeroed_owned(S_HEADER + S_LEVEL * (depth as usize + 1))?,
            queries: owner.zeroed_owned(capacity.checked_mul(QUERY).ok_or_else(overflow)?)?,
            samples: owner
                .zeroed_owned(capacity.checked_mul(sample_words).ok_or_else(overflow)?)?,
        });
        Ok(())
    }

    /// Build `pyramid`'s coarse levels and sample all `expected_planes` (`33`
    /// single-carrier or `34` dual-carrier) on the device, leaving the raw
    /// binary64 word pairs in `self.host.samples`. Returns `queries.len()`.
    #[expect(
        clippy::too_many_lines,
        reason = "one tick's queries, command and readback for 33 or 34 planes, in order"
    )]
    fn sample_raw(
        &mut self,
        pyramid: &SensorPyramid,
        field: &FieldState,
        queries: &[SensorQuery],
        expected_planes: usize,
    ) -> Result<usize, CoreError> {
        let grid = *pyramid.grid();
        if field.grid() != &grid {
            return Err(CoreError::LayoutMismatch {
                buffer: "metal sensor pyramid",
                detail: format!("built for {grid:?}, offered a field on {:?}", field.grid()),
            });
        }
        if pyramid.planes() != expected_planes {
            return Err(CoreError::LayoutMismatch {
                buffer: "metal sensor pyramid",
                detail: format!(
                    "expected {expected_planes}-plane pyramid, got {}",
                    pyramid.planes()
                ),
            });
        }
        FieldLayout::planar_with_planes(grid, word(expected_planes)?)?
            .ensure_compatible(field.layout())?;
        let levels = layout(pyramid)?;
        let count = queries.len();
        if count == 0 {
            return Ok(0);
        }

        // The host's part: each query's level, weight and corners, through
        // flife-field's own functions.
        let host = &mut self.host;
        host.queries.clear();
        host.queries.resize(count * QUERY, 0);
        for (query, descriptor) in queries.iter().zip(host.queries.as_chunks_mut::<QUERY>().0) {
            let (level, t) = pyramid.blend(query.scale)?;
            descriptor[Q_LEVEL] = level;
            put_corners(descriptor, Q_LOW, &pyramid.corners(level, query.position)?);
            if t != 0.0 {
                descriptor[Q_BLENDS] = 1;
                put_corners(
                    descriptor,
                    Q_HIGH,
                    &pyramid.corners(level + 1, query.position)?,
                );
                put(descriptor, Q_T, t);
            }
        }

        self.ensure_buffers(pyramid, &levels, count)?;
        let Self {
            owner,
            first,
            next,
            sample,
            buffers,
            host,
        } = self;
        let buffers = buffers.as_ref().ok_or_else(overflow)?;
        let area = grid.cell_area();
        let cells = usize::try_from(grid.cell_count()).map_err(|_| overflow())?;
        let planes = expected_planes;
        let planes_word = word(planes)?;

        // The parameters, and the field.
        let mut sample_params = vec![0_u32; S_HEADER + S_LEVEL * levels.len()];
        sample_params[0] = word(count)?;
        sample_params[1] = word(cells)?;
        put(&mut sample_params, 2, area);
        sample_params[4] = planes_word;
        for (index, level) in levels.iter().enumerate() {
            let geometry = pyramid
                .level_grid(u32::try_from(index).map_err(|_| overflow())?)
                .ok_or_else(overflow)?;
            let at = S_HEADER + S_LEVEL * index;
            sample_params[at] = word(level.cells_x)?;
            sample_params[at + 1] = word(level.cells_x * level.cells_y)?;
            sample_params[at + 2] = word(level.offset)?;
            put(&mut sample_params, at + 3, geometry.spacing_x);
            put(&mut sample_params, at + 5, geometry.spacing_y);
        }
        let active_params = &buffers.level_params[..levels.len() - 1];
        for (index, params) in active_params.iter().enumerate() {
            // Coarse level `index + 1` from level `index`.
            let (fine, coarse) = (levels[index], levels[index + 1]);
            let mut words_ = [0_u32; LEVEL_WORDS];
            words_[0] = word(fine.cells_x)?;
            words_[1] = word(coarse.cells_x)?;
            words_[2] = word(coarse.cells_y)?;
            if index == 0 {
                words_[3] = word(cells)?;
                let area = words(area);
                words_[4] = area[0];
                words_[5] = area[1];
            } else {
                words_[3] = word(fine.cells_x * fine.cells_y)?;
                words_[4] = word(fine.offset)?;
                words_[5] = word(coarse.offset)?;
            }
            words_[6] = planes_word;
            owner.write(params.buffer())?.write(0, &words_)?;
        }
        owner
            .write(buffers.field.buffer())?
            .write(0, field.as_slice())?;
        owner
            .write(buffers.sample_params.buffer())?
            .write(0, &sample_params)?;
        owner
            .write(buffers.queries.buffer())?
            .write(0, &host.queries)?;

        // One command: each coarse level from the one below, then the
        // samples.
        let first_bindings = [
            buffers.field.buffer().reads(),
            active_params.first().map_or_else(
                || buffers.sample_params.buffer().reads(),
                |params| params.buffer().reads(),
            ),
            buffers.pyramid.buffer().writes(),
        ];
        let next_bindings: Vec<_> = active_params
            .iter()
            .skip(1)
            .map(|params| [params.buffer().reads(), buffers.pyramid.buffer().writes()])
            .collect();
        let sample_bindings = [
            buffers.field.buffer().reads(),
            buffers.pyramid.buffer().reads(),
            buffers.sample_params.buffer().reads(),
            buffers.queries.buffer().reads(),
            buffers.samples.buffer().writes(),
        ];
        let mut kernels: Vec<Kernel<'_>> = Vec::new();
        if let Some(level) = levels.get(1) {
            kernels.push(Kernel {
                pipeline: first,
                bindings: &first_bindings,
                grid: Grid::linear(
                    (level.cells_x * level.cells_y * planes).div_ceil(THREADS),
                    THREADS,
                ),
            });
        }
        for (bindings, level) in next_bindings.iter().zip(levels.iter().skip(2)) {
            kernels.push(Kernel {
                pipeline: next,
                bindings,
                grid: Grid::linear(
                    (level.cells_x * level.cells_y * planes).div_ceil(THREADS),
                    THREADS,
                ),
            });
        }
        kernels.push(Kernel {
            pipeline: sample,
            bindings: &sample_bindings,
            grid: Grid::linear((count * planes).div_ceil(THREADS), THREADS),
        });
        owner.submit_batch(&kernels)?;

        let sample_words = 3 * planes * 2;
        host.samples.resize(count * sample_words, 0);
        owner
            .read(buffers.samples.buffer(), Purpose::Readback)?
            .read(&mut host.samples)?;
        Ok(count)
    }
}

/// A query's level part: its corner cells and fractions.
fn put_corners(query: &mut [u32], at: usize, corners: &Corners) {
    query[at..at + 4].copy_from_slice(&[
        corners.columns[0],
        corners.columns[1],
        corners.rows[0],
        corners.rows[1],
    ]);
    put(query, at + 4, corners.fx);
    put(query, at + 6, corners.fy);
}

impl SensorBackend for MetalSensors {
    fn accepts_scale_bounded_pyramid(&self) -> bool {
        true
    }

    fn describe(&self) -> String {
        format!("metal ({})", self.owner.device_name())
    }

    fn sample(
        &mut self,
        pyramid: &SensorPyramid,
        field: &FieldState,
        queries: &[SensorQuery],
        samples: &mut Vec<RawSample>,
    ) -> Result<(), CoreError> {
        samples.clear();
        let count = self.sample_raw(pyramid, field, queries, PLANES)?;
        if count == 0 {
            return Ok(());
        }
        samples
            .try_reserve(count)
            .map_err(|_| CoreError::AllocationFailed {
                buffer: "metal sensor samples",
                bytes: u64::try_from(count.saturating_mul(size_of::<RawSample>()))
                    .unwrap_or(u64::MAX),
            })?;
        for block in self.host.samples.as_chunks::<SAMPLE_WORDS_SINGLE>().0 {
            let value = |array: usize, plane: usize| {
                let at = 2 * (array * PLANES + plane);
                f64::from_bits(u64::from(block[at]) | (u64::from(block[at + 1]) << 32))
            };
            let raw = RawSample {
                values: std::array::from_fn(|plane| value(0, plane)),
                dx: std::array::from_fn(|plane| value(1, plane)),
                dy: std::array::from_fn(|plane| value(2, plane)),
            };
            if !raw.is_finite() {
                samples.clear();
                return Err(CoreError::NumericalInvalid {
                    quantity: "sensor sample",
                    detail: "interpolation produced a nonfinite value".into(),
                });
            }
            samples.push(raw);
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
        samples.clear();
        let count = self.sample_raw(pyramid, field, queries, DUAL_PLANES)?;
        if count == 0 {
            return Ok(());
        }
        samples
            .try_reserve(count)
            .map_err(|_| CoreError::AllocationFailed {
                buffer: "metal dual sensor samples",
                bytes: u64::try_from(count.saturating_mul(size_of::<DualRawSample>()))
                    .unwrap_or(u64::MAX),
            })?;
        for block in self.host.samples.as_chunks::<SAMPLE_WORDS_DUAL>().0 {
            let value = |array: usize, plane: usize| {
                let at = 2 * (array * DUAL_PLANES + plane);
                f64::from_bits(u64::from(block[at]) | (u64::from(block[at + 1]) << 32))
            };
            let raw = DualRawSample {
                values: std::array::from_fn(|plane| value(0, plane)),
                dx: std::array::from_fn(|plane| value(1, plane)),
                dy: std::array::from_fn(|plane| value(2, plane)),
            };
            if !raw.is_finite() {
                samples.clear();
                return Err(CoreError::NumericalInvalid {
                    quantity: "sensor sample",
                    detail: "interpolation produced a nonfinite value".into(),
                });
            }
            samples.push(raw);
        }
        Ok(())
    }
}
