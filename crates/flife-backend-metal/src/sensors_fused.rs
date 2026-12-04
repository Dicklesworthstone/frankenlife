//! Fused GPU-resident Phase-3 sensor pyramid, bilinear sampling, F32
//! controller-input encoding, and F64 motion-acceleration dot product
//! (`flife-ksj`, Gate G7).
//!
//! Five-stage coalesced AoS-32 pipeline executed inside ONE Metal command buffer:
//! 1. `field_transpose_moments_aos`: 32×32 tiled transpose of planes `1..=32`.
//! 2. `pyramid_first_aos` / `pyramid_next_aos`: coalesced 4-warp/TG (`128` threads) pyramid.
//! 3. `sensor_prep_energy` (per shard): 1 thread/organism energy sample, corners, intrinsics.
//! 4. `sensor_moments` (per shard): 1 SIMD-group/organism (`32` threads/TG) coalesced 32-plane moments,
//!    F32 controller-input writes, and per-lane `motion_response · grad` products.
//! 5. `sensor_reduce_accel` (once globally): 2 threads/organism exact left-to-right
//!    F64 `motion_response · grad` reduction.

use flife_core::CoreError;
use flife_core::memory::capacity_bytes;
use flife_core::numerics::log2;
use flife_field::grid::FIELD_PLANES;
use flife_neural::{
    FUSED_CHEMISTRY_CELL_WORDS, FUSED_CHEMISTRY_DOT_WORDS, SENSOR_WIDTH, SensorScales,
};
use ft_kernel_metal::compute::{Grid, MathMode, Pipeline};

use crate::owner::{Buffer, DeviceOwner, HostWrite, Kernel, Owned, Purpose, metal};

/// The fused sensor kernel source, with `softfloat64.metal` ahead of it.
pub const SENSORS_FUSED_MSL: &str = concat!(
    include_str!("softfloat64.metal"),
    include_str!("sensors_fused.metal")
);

/// Single-carrier plane count (`1` energy + `32` moments).
pub const FUSED_PLANES: usize = FIELD_PLANES as usize;
/// Chemical moment channels per cell (`32`).
pub const FUSED_MOMENTS: usize = FUSED_PLANES - 1;
/// Disjoint 2-plane device moment buffers (`16 × 2 = 32` planes) enabling
/// 17-way parallel host->device field preupload (`energy` + `16` moment bands)
/// with zero extra VRAM bytes.
pub const FUSED_MOMENT_BANDS: usize = 16;
const PLANES_PER_MOMENT_BAND: usize = FUSED_MOMENTS / FUSED_MOMENT_BANDS;
const _: () = assert!(FUSED_MOMENT_BANDS * PLANES_PER_MOMENT_BAND == FUSED_MOMENTS);
/// Words per organism dynamic input (`7` binary64 values).
pub const DYNAMIC_WORDS: usize = 14;
/// Words per organism resident trait record (`33` binary64 motion responses +
/// `level`, `blends`, `blend_t`, and `32` binary64 chemical affinities).
pub const TRAIT_WORDS: usize = 134;
/// Header words at the start of each shard's `sense_jobs` buffer
/// (`[shard_job_count, job_base]`).
pub const SENSE_JOBS_HEADER: usize = 2;
/// Words per fused sensor job (`[row_idx, trait_slot_idx]`).
pub const SENSE_JOB_WORDS: usize = 2;
/// Threadgroup size for 1-thread/org fused sensor stages.
pub const BLOCK_THREADS: usize = 256;
/// Number of 32-lane SIMD groups packed into one threadgroup for AoS-32 stages.
pub const SIMD_WARPS_PER_TG: usize = 4;
/// Threadgroup size for packed 4-warp AoS-32 pyramid and chemistry stages (`128`).
pub const SIMD_THREADS: usize = 32 * SIMD_WARPS_PER_TG;

const PREP_WORDS: usize = 36;
const PROD_XY_WORDS: usize = 128;
const CHEM_PARAMS_WORDS: usize = 4;
const _: () = assert!(FUSED_CHEMISTRY_DOT_WORDS + FUSED_CHEMISTRY_CELL_WORDS <= PREP_WORDS);
const HEADER_WORDS: usize = 28;
const LEVEL_DESC_WORDS: usize = 10;
const TRANSPOSE_WORDS: usize = 1;
const PYR_FIRST_WORDS: usize = 9;
const PYR_NEXT_WORDS: usize = 5;

fn words(value: f64) -> [u32; 2] {
    let bits = value.to_bits();
    [(bits & 0xFFFF_FFFF) as u32, (bits >> 32) as u32]
}

fn put(target: &mut [u32], at: usize, value: f64) {
    target[at..at + 2].copy_from_slice(&words(value));
}

fn exact_reciprocal(divisor: f64) -> Option<f64> {
    let bits = divisor.to_bits();
    let sign = bits >> 63;
    let exp = (bits >> 52) & 0x7FF;
    let frac = bits & 0x000F_FFFF_FFFF_FFFF;
    if sign == 0 && frac == 0 && (1..=2045).contains(&exp) {
        Some(1.0 / divisor)
    } else {
        None
    }
}

fn div_mode_and_op(divisor: f64) -> (u32, f64) {
    if let Some(inv) = exact_reciprocal(divisor) {
        if inv == 1.0 { (0, 1.0) } else { (1, inv) }
    } else {
        (2, divisor)
    }
}

fn overflow() -> CoreError {
    CoreError::Overflow {
        quantity: "metal fused sensor size",
    }
}

fn word(value: usize) -> Result<u32, CoreError> {
    u32::try_from(value).map_err(|_| overflow())
}

/// Bit-identical mirror of `flife_field::SensorPyramid::blend`.
///
/// # Errors
/// [`CoreError::NumericalInvalid`] for nonfinite or out-of-range `scale`.
pub fn blend_for_scale(
    scale: f64,
    finest_scale: f64,
    levels: u32,
) -> Result<(u32, u32, f64), CoreError> {
    if scale == finest_scale {
        return Ok((0, 0, 0.0));
    }
    let ratio = scale / finest_scale;
    if !scale.is_finite() || !(1.0..=f64::from(1_u32 << levels)).contains(&ratio) {
        return Err(CoreError::NumericalInvalid {
            quantity: "sensing scale",
            detail: format!("{scale} is outside pyramid scale range"),
        });
    }
    let log = log2(ratio).ok_or_else(|| CoreError::NumericalInvalid {
        quantity: "sensing scale",
        detail: format!("log2({ratio}) is undefined"),
    })?;
    #[expect(
        clippy::cast_possible_truncation,
        clippy::cast_sign_loss,
        reason = "0 <= log <= levels < 32"
    )]
    let level = (log.floor() as u32).min(levels);
    let t = log - f64::from(level);
    let blends = u32::from(t != 0.0 && level < levels);
    Ok((level, blends, t))
}

/// Pack one organism's genome-immutable sensing and chemistry traits into
/// `dst[0..TRAIT_WORDS]`.
pub fn pack_traits_into(
    motion_response: &[f64; FUSED_PLANES],
    affinity: &[f64; FUSED_MOMENTS],
    level: u32,
    blends: u32,
    blend_t: f64,
    dst: &mut [u32; TRAIT_WORDS],
) {
    for (k, &c) in motion_response.iter().enumerate() {
        put(dst, 2 * k, c);
    }
    dst[66] = level;
    dst[67] = blends;
    put(dst, 68, blend_t);
    for (c, &a) in affinity.iter().enumerate() {
        put(dst, 70 + 2 * c, a);
    }
}

/// Pack one organism's per-tick dynamic sensing fields into `dst[0..DYNAMIC_WORDS]`.
pub fn pack_dynamic_into(
    position: [f64; 2],
    velocity: [f64; 2],
    energy: f64,
    age_seconds: f64,
    energy_change_per_second: f64,
    dst: &mut [u32],
) {
    put(dst, 0, position[0]);
    put(dst, 2, position[1]);
    put(dst, 4, velocity[0]);
    put(dst, 6, velocity[1]);
    put(dst, 8, energy);
    put(dst, 10, age_seconds);
    put(dst, 12, energy_change_per_second);
}

/// Geometry descriptor for fused GPU sensing.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FusedFieldGeometry {
    /// Grid cells along `x`.
    pub grid_width: u32,
    /// Grid cells along `y`.
    pub grid_height: u32,
    /// World width in world units.
    pub world_width: f64,
    /// World height in world units.
    pub world_height: f64,
    /// Number of coarse pyramid levels (`L >= 0`).
    pub levels: u32,
}

impl FusedFieldGeometry {
    /// Cell spacing along `x` in world units.
    #[must_use]
    pub fn cell_width(self) -> f64 {
        self.world_width / f64::from(self.grid_width)
    }

    /// Cell spacing along `y` in world units.
    #[must_use]
    pub fn cell_height(self) -> f64 {
        self.world_height / f64::from(self.grid_height)
    }

    /// Cell area in square world units.
    #[must_use]
    pub fn cell_area(self) -> f64 {
        self.cell_width() * self.cell_height()
    }

    /// Finest sensor pyramid scale (`max(dx, dy)`).
    #[must_use]
    pub fn finest_scale(self) -> f64 {
        self.cell_width().max(self.cell_height())
    }

    /// Whether cell spacing and area are exact powers of two supported without
    /// per-organism deferral on the fused GPU fast path.
    #[must_use]
    pub fn is_pow2_spacing(self) -> bool {
        if self.grid_width == 0
            || self.grid_height == 0
            || self.levels >= 31
            || !self.grid_width.is_multiple_of(1_u32 << self.levels)
            || !self.grid_height.is_multiple_of(1_u32 << self.levels)
        {
            return false;
        }
        let dx = self.cell_width();
        let dy = self.cell_height();
        let area = self.cell_area();
        exact_reciprocal(dx).is_some()
            && exact_reciprocal(dy).is_some()
            && exact_reciprocal(area).is_some()
    }
}

fn row_buffers_device_bytes(cap: usize) -> Result<u64, CoreError> {
    let words_per_row = DYNAMIC_WORDS + PREP_WORDS + PROD_XY_WORDS + 4 + 1;
    let words = cap.checked_mul(words_per_row).ok_or_else(overflow)?;
    u64::try_from(words)
        .ok()
        .and_then(|w| w.checked_mul(size_of::<u32>() as u64))
        .ok_or_else(overflow)
}

fn field_buffers_device_bytes(geom: FusedFieldGeometry) -> Result<u64, CoreError> {
    let levels_layout = build_layout(geom)?;
    let l0_cells = levels_layout[0].cells;
    let field_values = l0_cells.checked_mul(FUSED_PLANES).ok_or_else(overflow)?;
    let aos_values = l0_cells.checked_mul(FUSED_MOMENTS).ok_or_else(overflow)?;
    let total_coarse_cells = levels_layout.last().map_or(0, |last| {
        if levels_layout.len() > 1 {
            last.cell_offset + last.cells
        } else {
            0
        }
    });
    let pyr_energy_words = total_coarse_cells
        .checked_mul(2)
        .ok_or_else(overflow)?
        .max(2);
    let pyr_moment_words = total_coarse_cells
        .checked_mul(FUSED_MOMENTS * 2)
        .ok_or_else(overflow)?
        .max(2);
    let first_words = if levels_layout.len() > 1 {
        PYR_FIRST_WORDS
    } else {
        0
    };
    let next_words = levels_layout.len().saturating_sub(2) * PYR_NEXT_WORDS;
    let sense_params_len = HEADER_WORDS + LEVEL_DESC_WORDS * levels_layout.len();
    let total_words = field_values
        .checked_add(aos_values)
        .and_then(|v| v.checked_add(pyr_energy_words))
        .and_then(|v| v.checked_add(pyr_moment_words))
        .and_then(|v| {
            v.checked_add(
                TRANSPOSE_WORDS + first_words + next_words + sense_params_len + CHEM_PARAMS_WORDS,
            )
        })
        .ok_or_else(overflow)?;
    u64::try_from(total_words)
        .ok()
        .and_then(|w| w.checked_mul(size_of::<u32>() as u64))
        .ok_or_else(overflow)
}

/// Total device bytes needed to allocate fresh fused sensor buffers for `geom`
/// and `row_count` organism rows.
///
/// # Errors
/// [`CoreError::LayoutMismatch`] or [`CoreError::Overflow`].
pub fn required_device_bytes(geom: FusedFieldGeometry, row_count: usize) -> Result<u64, CoreError> {
    let cap = row_count
        .max(64)
        .checked_next_power_of_two()
        .ok_or_else(overflow)?;
    field_buffers_device_bytes(geom)?
        .checked_add(row_buffers_device_bytes(cap)?)
        .ok_or_else(overflow)
}

#[derive(Debug, Clone, Copy)]
struct LevelLayout {
    cells_x: usize,
    cells_y: usize,
    cells: usize,
    cell_offset: usize,
}

#[derive(Debug)]
struct FusedBuffers {
    geom: FusedFieldGeometry,
    levels_layout: Vec<LevelLayout>,
    field_energy: Owned<f32>,
    field_moments: [Owned<f32>; FUSED_MOMENT_BANDS],
    moments_aos: Owned<u32>,
    pyr_energy: Owned<u32>,
    pyr_moments: Owned<u32>,
    transpose_params: Owned<u32>,
    first_params: Option<Owned<u32>>,
    next_params: Vec<Owned<u32>>,
    sense_params: Owned<u32>,
    chem_params: Owned<u32>,
    dynamic: Owned<u32>,
    prep: Owned<u32>,
    prod_xy: Owned<u32>,
    accel: Owned<u32>,
    sensor_faults: Owned<u32>,
    row_capacity: usize,
}

/// Borrowed pipeline and buffer handles for single-command-buffer chaining.
pub struct FusedDispatchHandles<'a> {
    /// Plane-major to AoS-32 moment transpose pipeline.
    pub transpose: &'a Pipeline,
    /// Level-1 AoS pyramid builder pipeline.
    pub pyramid_first: &'a Pipeline,
    /// Level `l+1` AoS pyramid builder pipeline.
    pub pyramid_next: &'a Pipeline,
    /// Stage 3: 1-thread/org energy + corners + intrinsics prep pipeline.
    pub prep_energy: &'a Pipeline,
    /// Stage 4: 1-SIMD-group/org (`32` threads/TG) coalesced moments + inputs + `prod_xy` pipeline.
    pub moments: &'a Pipeline,
    /// Stage 5: 2-thread/org exact left-to-right F64 acceleration reduction pipeline.
    pub reduce_accel: &'a Pipeline,
    /// Plane-0 F32 field energy buffer.
    pub field_energy: Buffer<f32>,
    /// Disjoint 2-plane F32 field moment buffers (`16 × 2 = 32` moment planes).
    pub field_moments: [Buffer<f32>; FUSED_MOMENT_BANDS],
    /// Coalesced AoS-32 L0 moments buffer.
    pub moments_aos: Buffer<u32>,
    /// Coarse pyramid energy buffer.
    pub pyr_energy: Buffer<u32>,
    /// Coarse pyramid AoS-32 moments buffer.
    pub pyr_moments: Buffer<u32>,
    /// Transpose params buffer + threadgroup count.
    pub transpose_params: (Buffer<u32>, usize),
    /// Optional level-1 params buffer + coarse cell count.
    pub first_params: Option<(Buffer<u32>, usize)>,
    /// Level `2..=L` params buffers + coarse cell counts.
    pub next_params: Vec<(Buffer<u32>, usize)>,
    /// Shared sensing/scale header buffer.
    pub sense_params: Buffer<u32>,
    /// Per-tick dynamic organism inputs buffer.
    pub dynamic: Buffer<u32>,
    /// Intermediate per-job prep buffer (`jobs * 36` words).
    pub prep: Buffer<u32>,
    /// Intermediate per-job motion-response products (`jobs * 128` words).
    pub prod_xy: Buffer<u32>,
    /// Output F64 motion acceleration sums (`rows * 4` words).
    pub accel: Buffer<u32>,
    /// Output per-row sensor fault flags (`rows` words).
    pub sensor_faults: Buffer<u32>,
}

impl FusedDispatchHandles<'_> {
    /// Bindings for Stage 1 (`field_transpose_moments_aos`): `m0..m15`, `params`,
    /// `moments_aos`.
    #[must_use]
    pub fn transpose_bindings(&self) -> Vec<crate::owner::Binding> {
        let mut out = Vec::with_capacity(FUSED_MOMENT_BANDS + 2);
        for &band in &self.field_moments {
            out.push(band.reads());
        }
        out.push(self.transpose_params.0.reads());
        out.push(self.moments_aos.writes());
        out
    }

    /// Append the 17 disjoint field buffer writes (`16` moment bands + plane-0
    /// energy) into `out` so callers can fuse field upload into one existing
    /// parallel [`DeviceOwner::write_disjoint_batch`] wave with zero extra
    /// barrier.
    ///
    /// # Errors
    /// [`CoreError::Overflow`] or [`CoreError::LayoutMismatch`].
    pub fn push_field_writes<'a>(
        &self,
        cells: usize,
        field_f32: &'a [f32],
        out: &mut Vec<HostWrite<'a>>,
    ) -> Result<(), CoreError> {
        push_field_writes_for_buffers(
            self.field_energy,
            &self.field_moments,
            cells,
            field_f32,
            out,
        )
    }
}

/// Append the 17 disjoint field buffer writes (`16` moment bands + plane-0
/// energy) for pre-extracted buffer handles into `out`.
///
/// # Errors
/// [`CoreError::Overflow`] or [`CoreError::LayoutMismatch`].
pub fn push_field_writes_for_buffers<'a>(
    field_energy: Buffer<f32>,
    field_moments: &[Buffer<f32>; FUSED_MOMENT_BANDS],
    cells: usize,
    field_f32: &'a [f32],
    out: &mut Vec<HostWrite<'a>>,
) -> Result<(), CoreError> {
    let band_elems = cells
        .checked_mul(PLANES_PER_MOMENT_BAND)
        .ok_or_else(overflow)?;
    let expected_field = cells.checked_mul(FUSED_PLANES).ok_or_else(overflow)?;
    if field_f32.len() != expected_field {
        return Err(CoreError::LayoutMismatch {
            buffer: "metal fused sensor field",
            detail: format!(
                "expected {expected_field} field values, got {}",
                field_f32.len()
            ),
        });
    }
    for (idx, &band) in field_moments.iter().enumerate() {
        let start = cells + idx * band_elems;
        out.push(HostWrite::F32 {
            buffer: band,
            data: &field_f32[start..start + band_elems],
        });
    }
    out.push(HostWrite::F32 {
        buffer: field_energy,
        data: &field_f32[..cells],
    });
    Ok(())
}

fn alloc_moment_bands(
    owner: &DeviceOwner,
    band_values: usize,
) -> Result<[Owned<f32>; FUSED_MOMENT_BANDS], CoreError> {
    let mut bands = Vec::with_capacity(FUSED_MOMENT_BANDS);
    for _ in 0..FUSED_MOMENT_BANDS {
        bands.push(owner.zeroed_owned(band_values)?);
    }
    bands.try_into().map_err(|_| CoreError::StateConflict {
        operation: "allocate fused field moment bands",
        detail: "unexpected moment band count".to_owned(),
    })
}

fn write_field_buffers(
    owner: &DeviceOwner,
    buf: &FusedBuffers,
    field_f32: &[f32],
    workers: usize,
) -> Result<(), CoreError> {
    let cells = buf.levels_layout[0].cells;
    let moments = std::array::from_fn(|i| buf.field_moments[i].buffer());
    let mut writes = Vec::with_capacity(1 + FUSED_MOMENT_BANDS);
    push_field_writes_for_buffers(
        buf.field_energy.buffer(),
        &moments,
        cells,
        field_f32,
        &mut writes,
    )?;
    let eff_workers = if cells < 4_096 { 1 } else { workers };
    owner.write_disjoint_batch(&writes, eff_workers)
}

fn transpose_bindings_for_buf(buf: &FusedBuffers) -> Vec<crate::owner::Binding> {
    let mut out = Vec::with_capacity(FUSED_MOMENT_BANDS + 2);
    for band in &buf.field_moments {
        out.push(band.buffer().reads());
    }
    out.push(buf.transpose_params.buffer().reads());
    out.push(buf.moments_aos.buffer().writes());
    out
}

/// Compiled fused sensor pipelines plus reusable device buffers.
pub struct FusedSensors {
    owner: DeviceOwner,
    transpose: Pipeline,
    pyramid_first: Pipeline,
    pyramid_next: Pipeline,
    prep_energy: Pipeline,
    moments: Pipeline,
    reduce_accel: Pipeline,
    chem_terms_pair0: Pipeline,
    chem_terms_pair1: Pipeline,
    chem_reduce_pair0: Pipeline,
    chem_reduce_pair1: Pipeline,
    buffers: Option<FusedBuffers>,
    host_params: Vec<u32>,
}

impl std::fmt::Debug for FusedSensors {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("FusedSensors")
            .field("device", &self.owner.device_name())
            .finish_non_exhaustive()
    }
}

fn build_layout(geom: FusedFieldGeometry) -> Result<Vec<LevelLayout>, CoreError> {
    let mut levels = Vec::new();
    let mut cell_offset = 0_usize;
    for level in 0..=geom.levels {
        if !geom.grid_width.is_multiple_of(1_u32 << level)
            || !geom.grid_height.is_multiple_of(1_u32 << level)
        {
            return Err(CoreError::LayoutMismatch {
                buffer: "metal fused sensor pyramid",
                detail: format!(
                    "grid {}x{} not divisible by 2^{level}",
                    geom.grid_width, geom.grid_height
                ),
            });
        }
        let cx = (geom.grid_width >> level) as usize;
        let cy = (geom.grid_height >> level) as usize;
        let cells = cx.checked_mul(cy).ok_or_else(overflow)?;
        levels.push(LevelLayout {
            cells_x: cx,
            cells_y: cy,
            cells,
            cell_offset: if level == 0 { 0 } else { cell_offset },
        });
        if level > 0 {
            cell_offset = cell_offset.checked_add(cells).ok_or_else(overflow)?;
        }
    }
    Ok(levels)
}

impl FusedSensors {
    /// Compile the fused sensor pipelines on `owner`.
    ///
    /// # Errors
    /// [`CoreError::StateConflict`] if the Metal library or any pipeline fails
    /// to compile.
    pub fn with_owner(owner: DeviceOwner) -> Result<Self, CoreError> {
        let library = owner.library(SENSORS_FUSED_MSL, MathMode::Safe)?;
        let pipeline = |name: &str| library.pipeline(name).map_err(metal);
        Ok(Self {
            transpose: pipeline("field_transpose_moments_aos")?,
            pyramid_first: pipeline("pyramid_first_aos")?,
            pyramid_next: pipeline("pyramid_next_aos")?,
            prep_energy: pipeline("sensor_prep_energy")?,
            moments: pipeline("sensor_moments")?,
            reduce_accel: pipeline("sensor_reduce_accel")?,
            chem_terms_pair0: pipeline("chemistry_terms_pair0_v1")?,
            chem_terms_pair1: pipeline("chemistry_terms_pair1_v1")?,
            chem_reduce_pair0: pipeline("chemistry_reduce_pair0_v1")?,
            chem_reduce_pair1: pipeline("chemistry_reduce_pair1_v1")?,
            owner,
            buffers: None,
            host_params: Vec::new(),
        })
    }

    /// Additional device bytes [`Self::prepare_buffers`] would allocate for
    /// `(geom, row_count)` beyond the buffers already held.
    ///
    /// # Errors
    /// [`CoreError::LayoutMismatch`] or [`CoreError::Overflow`].
    pub fn additional_device_bytes(
        &self,
        geom: FusedFieldGeometry,
        row_count: usize,
    ) -> Result<u64, CoreError> {
        let Some(buf) = self.buffers.as_ref() else {
            return required_device_bytes(geom, row_count);
        };
        if buf.geom != geom {
            // `prepare_buffers` drops old buffers before rebuilding; return the
            // full new requirement so tight device limits remain safe.
            return required_device_bytes(geom, row_count);
        }
        if buf.row_capacity >= row_count {
            return Ok(0);
        }
        let new_cap = row_count
            .max(64)
            .checked_next_power_of_two()
            .ok_or_else(overflow)?;
        let new_bytes = row_buffers_device_bytes(new_cap)?;
        let old_bytes = row_buffers_device_bytes(buf.row_capacity)?;
        // Row buffer growth replaces one buffer at a time, so temporary peak
        // overlap is bounded by `prod_xy` (~512 B/row); reserve full `new_bytes`
        // conservatively against `old_bytes` plus the largest new buffer.
        let largest_new = (new_cap as u64)
            .saturating_mul(PROD_XY_WORDS as u64)
            .saturating_mul(size_of::<u32>() as u64);
        Ok(new_bytes.saturating_sub(old_bytes).max(largest_new))
    }

    /// Host-side scratch bytes held by this instance.
    #[must_use]
    pub fn host_bytes(&self) -> u64 {
        capacity_bytes(&self.host_params)
    }

    /// Ensure device buffers fit `geom` and at least `row_count` organism rows.
    ///
    /// # Errors
    /// [`CoreError::LayoutMismatch`], [`CoreError::Overflow`], or allocation failure.
    pub fn prepare_buffers(
        &mut self,
        geom: FusedFieldGeometry,
        row_count: usize,
    ) -> Result<(), CoreError> {
        let needs_rebuild = match self.buffers.as_ref() {
            Some(buf) => buf.geom != geom,
            None => true,
        };
        if needs_rebuild {
            self.buffers = None;
            let levels_layout = build_layout(geom)?;
            let l0_cells = levels_layout[0].cells;
            let band_values = l0_cells
                .checked_mul(PLANES_PER_MOMENT_BAND)
                .ok_or_else(overflow)?;
            let aos_values = l0_cells.checked_mul(FUSED_MOMENTS).ok_or_else(overflow)?;
            let total_coarse_cells = levels_layout.last().map_or(0, |last| {
                if levels_layout.len() > 1 {
                    last.cell_offset + last.cells
                } else {
                    0
                }
            });
            let cap = row_count
                .max(64)
                .checked_next_power_of_two()
                .ok_or_else(overflow)?;
            let owner = &self.owner;

            let transpose_params = owner.zeroed_owned(TRANSPOSE_WORDS)?;
            owner.write_slice(transpose_params.buffer(), 0, &[word(l0_cells)?])?;

            let first_params = if levels_layout.len() > 1 {
                let mut p = [0_u32; PYR_FIRST_WORDS];
                let area = geom.cell_area();
                let (area_mode, inv_area) = div_mode_and_op(area);
                p[0] = word(levels_layout[0].cells_x)?;
                p[1] = word(levels_layout[1].cells_x)?;
                p[2] = word(levels_layout[1].cells_y)?;
                p[3] = word(l0_cells)?;
                put(&mut p, 4, area);
                p[6] = area_mode;
                put(&mut p, 7, inv_area);
                let buf = owner.zeroed_owned(PYR_FIRST_WORDS)?;
                owner.write_slice(buf.buffer(), 0, &p)?;
                Some(buf)
            } else {
                None
            };
            let mut next_params = Vec::new();
            for level in 2..levels_layout.len() {
                let fine = levels_layout[level - 1];
                let coarse = levels_layout[level];
                let p = [
                    word(fine.cells_x)?,
                    word(coarse.cells_x)?,
                    word(coarse.cells_y)?,
                    word(fine.cell_offset)?,
                    word(coarse.cell_offset)?,
                ];
                let buf = owner.zeroed_owned(PYR_NEXT_WORDS)?;
                owner.write_slice(buf.buffer(), 0, &p)?;
                next_params.push(buf);
            }
            let sense_params_len = HEADER_WORDS + LEVEL_DESC_WORDS * levels_layout.len();
            let pyr_energy_words = total_coarse_cells
                .checked_mul(2)
                .ok_or_else(overflow)?
                .max(2);
            let pyr_moment_words = total_coarse_cells
                .checked_mul(FUSED_MOMENTS * 2)
                .ok_or_else(overflow)?
                .max(2);

            self.buffers = Some(FusedBuffers {
                geom,
                levels_layout,
                field_energy: owner.zeroed_owned(l0_cells)?,
                field_moments: alloc_moment_bands(owner, band_values)?,
                moments_aos: owner.zeroed_owned(aos_values)?,
                pyr_energy: owner.zeroed_owned(pyr_energy_words)?,
                pyr_moments: owner.zeroed_owned(pyr_moment_words)?,
                transpose_params,
                first_params,
                next_params,
                sense_params: owner.zeroed_owned(sense_params_len)?,
                chem_params: owner.zeroed_owned(CHEM_PARAMS_WORDS)?,
                dynamic: owner
                    .zeroed_owned(cap.checked_mul(DYNAMIC_WORDS).ok_or_else(overflow)?)?,
                prep: owner.zeroed_owned(cap.checked_mul(PREP_WORDS).ok_or_else(overflow)?)?,
                prod_xy: owner
                    .zeroed_owned(cap.checked_mul(PROD_XY_WORDS).ok_or_else(overflow)?)?,
                accel: owner.zeroed_owned(cap.checked_mul(4).ok_or_else(overflow)?)?,
                sensor_faults: owner.zeroed_owned(cap)?,
                row_capacity: cap,
            });
            return Ok(());
        }
        if let Some(buf) = self.buffers.as_mut()
            && buf.row_capacity < row_count
        {
            let cap = row_count
                .max(64)
                .checked_next_power_of_two()
                .ok_or_else(overflow)?;
            let owner = &self.owner;
            buf.dynamic =
                owner.zeroed_owned(cap.checked_mul(DYNAMIC_WORDS).ok_or_else(overflow)?)?;
            buf.prep = owner.zeroed_owned(cap.checked_mul(PREP_WORDS).ok_or_else(overflow)?)?;
            buf.prod_xy =
                owner.zeroed_owned(cap.checked_mul(PROD_XY_WORDS).ok_or_else(overflow)?)?;
            buf.accel = owner.zeroed_owned(cap.checked_mul(4).ok_or_else(overflow)?)?;
            buf.sensor_faults = owner.zeroed_owned(cap)?;
            buf.row_capacity = cap;
        }
        Ok(())
    }

    /// Copy only the plane-major `field_f32` snapshot into already-prepared
    /// device buffers (never allocating). Returns `Ok(true)` when copied, or
    /// `Ok(false)` if buffers are not yet prepared for `geom`.
    ///
    /// # Errors
    /// [`CoreError::LayoutMismatch`], [`CoreError::Overflow`], or write error.
    pub fn preupload_field(
        &self,
        geom: FusedFieldGeometry,
        field_f32: &[f32],
    ) -> Result<bool, CoreError> {
        self.preupload_field_on(geom, field_f32, 1)
    }

    /// Parallel counterpart to [`Self::preupload_field`], copying plane-0
    /// energy and the 16 disjoint 2-plane moment buffers concurrently across
    /// up to `workers` CPU threads with zero extra device memory.
    ///
    /// # Errors
    /// [`CoreError::LayoutMismatch`], [`CoreError::Overflow`], or write error.
    pub fn preupload_field_on(
        &self,
        geom: FusedFieldGeometry,
        field_f32: &[f32],
        workers: usize,
    ) -> Result<bool, CoreError> {
        let Some(buf) = self.buffers.as_ref() else {
            return Ok(false);
        };
        if buf.geom != geom {
            return Ok(false);
        }
        write_field_buffers(&self.owner, buf, field_f32, workers)?;
        Ok(true)
    }

    /// Upload the 17 disjoint field buffers concurrently across up to
    /// `max_copy_workers` threads while running `on_cpu(cpu_workers)` inside
    /// the same `workers` pool (zero nested pools).
    ///
    /// # Errors
    /// [`CoreError::LayoutMismatch`], [`CoreError::Overflow`], or worker/lease error.
    pub fn preupload_field_overlapping<FB, RB>(
        &self,
        geom: FusedFieldGeometry,
        field_f32: &[f32],
        workers: usize,
        max_copy_workers: usize,
        on_cpu: FB,
    ) -> Result<(Result<bool, CoreError>, RB), CoreError>
    where
        FB: FnOnce(usize) -> RB,
    {
        let Some(buf) = self.buffers.as_ref() else {
            return Ok((Ok(false), on_cpu(workers.max(1))));
        };
        if buf.geom != geom {
            return Ok((Ok(false), on_cpu(workers.max(1))));
        }
        let cells = buf.levels_layout[0].cells;
        let moments = std::array::from_fn(|i| buf.field_moments[i].buffer());
        let mut writes = Vec::with_capacity(1 + FUSED_MOMENT_BANDS);
        if let Err(err) = push_field_writes_for_buffers(
            buf.field_energy.buffer(),
            &moments,
            cells,
            field_f32,
            &mut writes,
        ) {
            return Ok((Err(err), on_cpu(workers.max(1))));
        }
        let (write_res, cpu_res) = self.owner.write_disjoint_batch_overlapping(
            &writes,
            workers,
            max_copy_workers,
            on_cpu,
        )?;
        Ok((write_res.map(|()| true), cpu_res))
    }

    /// Upload only per-tick `dynamic_words` and `sense_params` when the field
    /// snapshot was already uploaded by [`Self::preupload_field`].
    ///
    /// # Errors
    /// [`CoreError::StateConflict`], [`CoreError::Overflow`], or write error.
    pub fn upload_dynamic_and_params(
        &mut self,
        geom: FusedFieldGeometry,
        scales: &SensorScales,
        dynamic_words: &[u32],
        job_count: usize,
    ) -> Result<(), CoreError> {
        let Some(buf) = self.buffers.as_ref() else {
            return Err(CoreError::StateConflict {
                operation: "upload fused sensors",
                detail: "buffers not prepared".to_owned(),
            });
        };
        if !dynamic_words.is_empty() {
            self.owner
                .write_slice(buf.dynamic.buffer(), 0, dynamic_words)?;
        }
        self.write_sense_params(geom, scales, job_count)?;
        Ok(())
    }

    /// Upload `field_f32`, `dynamic_words`, and `sense_params`.
    ///
    /// # Errors
    /// [`CoreError::StateConflict`] or [`CoreError::LayoutMismatch`].
    pub fn upload_inputs(
        &mut self,
        geom: FusedFieldGeometry,
        scales: &SensorScales,
        field_f32: &[f32],
        dynamic_words: &[u32],
        job_count: usize,
    ) -> Result<(), CoreError> {
        let Some(buf) = self.buffers.as_ref() else {
            return Err(CoreError::StateConflict {
                operation: "upload fused sensors",
                detail: "buffers not prepared".to_owned(),
            });
        };
        let owner = &self.owner;
        write_field_buffers(owner, buf, field_f32, 1)?;
        if !dynamic_words.is_empty() {
            owner.write_slice(buf.dynamic.buffer(), 0, dynamic_words)?;
        }
        self.write_sense_params(geom, scales, job_count)?;
        Ok(())
    }

    /// Write `sense_params` for `count` jobs in a dispatch.
    ///
    /// # Errors
    /// [`CoreError::StateConflict`] or [`CoreError::Overflow`].
    pub fn write_sense_params(
        &mut self,
        geom: FusedFieldGeometry,
        scales: &SensorScales,
        count: usize,
    ) -> Result<(), CoreError> {
        let Some(buf) = self.buffers.as_ref() else {
            return Err(CoreError::StateConflict {
                operation: "write fused sensor params",
                detail: "buffers not prepared".to_owned(),
            });
        };
        let total_words = HEADER_WORDS + LEVEL_DESC_WORDS * buf.levels_layout.len();
        self.host_params.clear();
        self.host_params.resize(total_words, 0);
        let p = &mut self.host_params;
        let [
            energy_density,
            gradient_length,
            composition_floor,
            internal_energy,
            age_seconds,
            velocity,
            energy_change_per_second,
        ] = scales.normalizers();
        let area = geom.cell_area();
        let (area_mode, inv_area) = div_mode_and_op(area);
        p[0] = word(count)?;
        p[1] = word(buf.levels_layout[0].cells)?;
        p[2] = area_mode;
        p[3] = u32::from(gradient_length == 1.0);
        put(p, 4, area);
        put(p, 6, inv_area);
        put(p, 8, geom.world_width);
        put(p, 10, geom.world_height);
        put(p, 12, energy_density);
        put(p, 14, gradient_length);
        put(p, 16, composition_floor);
        put(p, 18, internal_energy);
        put(p, 20, age_seconds);
        put(p, 22, velocity);
        put(p, 24, energy_change_per_second);
        p[26] = geom.levels;
        p[27] = 0;

        for (level, lvl) in buf.levels_layout.iter().enumerate() {
            let base = HEADER_WORDS + level * LEVEL_DESC_WORDS;
            let factor = f64::from(1_u32 << level);
            let spacing_x = geom.cell_width() * factor;
            let spacing_y = geom.cell_height() * factor;
            let (sx_mode, sx_op) = div_mode_and_op(spacing_x);
            let (sy_mode, sy_op) = div_mode_and_op(spacing_y);
            p[base] = word(lvl.cells_x)?;
            p[base + 1] = word(lvl.cells_y)?;
            p[base + 2] = word(lvl.cells)?;
            p[base + 3] = word(lvl.cell_offset)?;
            p[base + 4] = sx_mode;
            p[base + 5] = sy_mode;
            put(p, base + 6, sx_op);
            put(p, base + 8, sy_op);
        }
        self.owner
            .write_slice(buf.sense_params.buffer(), 0, &self.host_params)?;
        Ok(())
    }

    /// Standalone end-to-end dispatch (`transpose + pyramid + prep_energy +
    /// moments_accel` in one Metal command buffer).
    ///
    /// # Errors
    /// Any Metal allocation, layout, or submission error.
    #[expect(
        clippy::too_many_arguments,
        reason = "standalone fused sensor benchmark/parity runner taking flat test buffers"
    )]
    pub fn run_standalone(
        &mut self,
        geom: FusedFieldGeometry,
        scales: &SensorScales,
        field_f32: &[f32],
        dynamic_words: &[u32],
        traits_words: &[u32],
        sense_jobs_words: &[u32],
        row_count: usize,
        inputs_out: &mut [f32],
        accel_out: &mut [[f64; 2]],
        faults_out: &mut [u32],
    ) -> Result<f64, CoreError> {
        let job_count = sense_jobs_words.len() / SENSE_JOB_WORDS;
        if inputs_out.len() != row_count * SENSOR_WIDTH
            || accel_out.len() != row_count
            || faults_out.len() != row_count
        {
            return Err(CoreError::LayoutMismatch {
                buffer: "metal fused sensor outputs",
                detail: "output slice length mismatch".to_owned(),
            });
        }
        self.prepare_buffers(geom, row_count)?;
        self.upload_inputs(geom, scales, field_f32, dynamic_words, job_count)?;
        let owner = &self.owner;
        let traits_buf = owner.zeroed_owned(traits_words.len().max(1))?;
        if !traits_words.is_empty() {
            owner.write_slice(traits_buf.buffer(), 0, traits_words)?;
        }
        let mut header_and_jobs = Vec::with_capacity(SENSE_JOBS_HEADER + sense_jobs_words.len());
        header_and_jobs.push(word(job_count)?);
        header_and_jobs.push(0);
        header_and_jobs.extend_from_slice(sense_jobs_words);
        let jobs_buf = owner.zeroed_owned(header_and_jobs.len())?;
        owner.write_slice(jobs_buf.buffer(), 0, &header_and_jobs)?;
        let inputs_buf: Owned<f32> = owner.zeroed_owned((row_count * SENSOR_WIDTH).max(1))?;
        let Some(buf) = self.buffers.as_ref() else {
            return Err(CoreError::StateConflict {
                operation: "run fused sensors",
                detail: "buffers missing".to_owned(),
            });
        };

        let mut bindings_storage: Vec<Vec<crate::owner::Binding>> = Vec::new();
        let mut grids: Vec<(&Pipeline, Grid)> = Vec::new();

        let transpose_groups = buf.levels_layout[0].cells.div_ceil(32);
        bindings_storage.push(transpose_bindings_for_buf(buf));
        grids.push((
            &self.transpose,
            Grid::linear(transpose_groups, BLOCK_THREADS),
        ));

        if let Some(first_params) = buf.first_params.as_ref() {
            bindings_storage.push(vec![
                buf.field_energy.buffer().reads(),
                buf.moments_aos.buffer().reads(),
                first_params.buffer().reads(),
                buf.pyr_energy.buffer().writes(),
                buf.pyr_moments.buffer().writes(),
            ]);
            grids.push((
                &self.pyramid_first,
                Grid::linear(
                    buf.levels_layout[1].cells.div_ceil(SIMD_WARPS_PER_TG),
                    SIMD_THREADS,
                ),
            ));
        }
        for (idx, next_p) in buf.next_params.iter().enumerate() {
            let level = idx + 2;
            bindings_storage.push(vec![
                next_p.buffer().reads(),
                buf.pyr_energy.buffer().writes(),
                buf.pyr_moments.buffer().writes(),
            ]);
            grids.push((
                &self.pyramid_next,
                Grid::linear(
                    buf.levels_layout[level].cells.div_ceil(SIMD_WARPS_PER_TG),
                    SIMD_THREADS,
                ),
            ));
        }

        if job_count > 0 {
            bindings_storage.push(vec![
                buf.field_energy.buffer().reads(),
                buf.pyr_energy.buffer().reads(),
                buf.sense_params.buffer().reads(),
                buf.dynamic.buffer().reads(),
                traits_buf.buffer().reads(),
                jobs_buf.buffer().reads(),
                buf.prep.buffer().writes(),
                inputs_buf.buffer().writes(),
            ]);
            grids.push((
                &self.prep_energy,
                Grid::linear(job_count.div_ceil(BLOCK_THREADS), BLOCK_THREADS),
            ));

            bindings_storage.push(vec![
                buf.moments_aos.buffer().reads(),
                buf.pyr_moments.buffer().reads(),
                buf.sense_params.buffer().reads(),
                buf.prep.buffer().reads(),
                traits_buf.buffer().reads(),
                inputs_buf.buffer().writes(),
                buf.prod_xy.buffer().writes(),
                buf.sensor_faults.buffer().writes(),
                jobs_buf.buffer().reads(),
            ]);
            grids.push((
                &self.moments,
                Grid::linear(job_count, FUSED_MOMENTS),
            ));

            let reduce_threads = job_count.checked_mul(2).ok_or_else(overflow)?;
            bindings_storage.push(vec![
                buf.sense_params.buffer().reads(),
                buf.prep.buffer().reads(),
                buf.prod_xy.buffer().reads(),
                buf.sensor_faults.buffer().reads(),
                buf.accel.buffer().writes(),
            ]);
            grids.push((
                &self.reduce_accel,
                Grid::linear(reduce_threads.div_ceil(BLOCK_THREADS), BLOCK_THREADS),
            ));
        }

        let kernels: Vec<Kernel<'_>> = grids
            .iter()
            .zip(&bindings_storage)
            .map(|(&(pipeline, grid), bindings)| Kernel {
                pipeline,
                bindings,
                grid,
            })
            .collect();
        let receipt = owner.submit_batch(&kernels)?;
        let gpu_seconds = receipt.device_seconds;

        if row_count > 0 {
            owner
                .read(inputs_buf.buffer(), Purpose::Readback)?
                .read(inputs_out)?;
            let mut accel_words = vec![0_u32; row_count * 4];
            owner
                .read(buf.accel.buffer(), Purpose::Readback)?
                .read(&mut accel_words)?;
            for (dst, chunk) in accel_out.iter_mut().zip(accel_words.as_chunks::<4>().0) {
                let ax = u64::from(chunk[0]) | (u64::from(chunk[1]) << 32);
                let ay = u64::from(chunk[2]) | (u64::from(chunk[3]) << 32);
                *dst = [f64::from_bits(ax), f64::from_bits(ay)];
            }
            owner
                .read(buf.sensor_faults.buffer(), Purpose::Readback)?
                .read(faults_out)?;
        }
        Ok(gpu_seconds)
    }

    /// Measure per-stage GPU compute time `[transpose, pyramid, prep_energy, moments, reduce_accel]`
    /// in seconds on Apple Metal.
    ///
    /// # Errors
    /// Any Metal allocation, layout, or submission error.
    #[expect(
        clippy::too_many_arguments,
        reason = "per-stage GPU profiler taking flat test buffers"
    )]
    pub fn profile_stages(
        &mut self,
        geom: FusedFieldGeometry,
        scales: &SensorScales,
        field_f32: &[f32],
        dynamic_words: &[u32],
        traits_words: &[u32],
        sense_jobs_words: &[u32],
        row_count: usize,
    ) -> Result<[f64; 5], CoreError> {
        let job_count = sense_jobs_words.len() / SENSE_JOB_WORDS;
        self.prepare_buffers(geom, row_count)?;
        self.upload_inputs(geom, scales, field_f32, dynamic_words, job_count)?;
        let owner = &self.owner;
        let traits_buf = owner.zeroed_owned(traits_words.len().max(1))?;
        if !traits_words.is_empty() {
            owner.write_slice(traits_buf.buffer(), 0, traits_words)?;
        }
        let mut header_and_jobs = Vec::with_capacity(SENSE_JOBS_HEADER + sense_jobs_words.len());
        header_and_jobs.push(word(job_count)?);
        header_and_jobs.push(0);
        header_and_jobs.extend_from_slice(sense_jobs_words);
        let jobs_buf = owner.zeroed_owned(header_and_jobs.len())?;
        owner.write_slice(jobs_buf.buffer(), 0, &header_and_jobs)?;
        let inputs_buf: Owned<f32> = owner.zeroed_owned((row_count * SENSOR_WIDTH).max(1))?;
        let Some(buf) = self.buffers.as_ref() else {
            return Err(CoreError::StateConflict {
                operation: "profile fused sensors",
                detail: "buffers missing".to_owned(),
            });
        };

        let transpose_groups = buf.levels_layout[0].cells.div_ceil(32);
        let t_bindings = transpose_bindings_for_buf(buf);
        let t_rec = owner.submit_batch(&[Kernel {
            pipeline: &self.transpose,
            bindings: &t_bindings,
            grid: Grid::linear(transpose_groups, BLOCK_THREADS),
        }])?;

        let mut p_bindings: Vec<Vec<crate::owner::Binding>> = Vec::new();
        let mut p_grids: Vec<(&Pipeline, Grid)> = Vec::new();
        if let Some(first_params) = buf.first_params.as_ref() {
            p_bindings.push(vec![
                buf.field_energy.buffer().reads(),
                buf.moments_aos.buffer().reads(),
                first_params.buffer().reads(),
                buf.pyr_energy.buffer().writes(),
                buf.pyr_moments.buffer().writes(),
            ]);
            p_grids.push((
                &self.pyramid_first,
                Grid::linear(
                    buf.levels_layout[1].cells.div_ceil(SIMD_WARPS_PER_TG),
                    SIMD_THREADS,
                ),
            ));
        }
        for (idx, next_p) in buf.next_params.iter().enumerate() {
            let level = idx + 2;
            p_bindings.push(vec![
                next_p.buffer().reads(),
                buf.pyr_energy.buffer().writes(),
                buf.pyr_moments.buffer().writes(),
            ]);
            p_grids.push((
                &self.pyramid_next,
                Grid::linear(
                    buf.levels_layout[level].cells.div_ceil(SIMD_WARPS_PER_TG),
                    SIMD_THREADS,
                ),
            ));
        }
        let p_kernels: Vec<Kernel<'_>> = p_grids
            .iter()
            .zip(&p_bindings)
            .map(|(&(pipeline, grid), bindings)| Kernel {
                pipeline,
                bindings,
                grid,
            })
            .collect();
        let p_rec = owner.submit_batch(&p_kernels)?;

        let e_bindings = [
            buf.field_energy.buffer().reads(),
            buf.pyr_energy.buffer().reads(),
            buf.sense_params.buffer().reads(),
            buf.dynamic.buffer().reads(),
            traits_buf.buffer().reads(),
            jobs_buf.buffer().reads(),
            buf.prep.buffer().writes(),
            inputs_buf.buffer().writes(),
        ];
        let e_rec = owner.submit_batch(&[Kernel {
            pipeline: &self.prep_energy,
            bindings: &e_bindings,
            grid: Grid::linear(job_count.div_ceil(BLOCK_THREADS), BLOCK_THREADS),
        }])?;

        let m_bindings = [
            buf.moments_aos.buffer().reads(),
            buf.pyr_moments.buffer().reads(),
            buf.sense_params.buffer().reads(),
            buf.prep.buffer().reads(),
            traits_buf.buffer().reads(),
            inputs_buf.buffer().writes(),
            buf.prod_xy.buffer().writes(),
            buf.sensor_faults.buffer().writes(),
            jobs_buf.buffer().reads(),
        ];
        let m_rec = owner.submit_batch(&[Kernel {
            pipeline: &self.moments,
            bindings: &m_bindings,
            grid: Grid::linear(job_count, FUSED_MOMENTS),
        }])?;

        let reduce_threads = job_count.checked_mul(2).ok_or_else(overflow)?;
        let r_bindings = [
            buf.sense_params.buffer().reads(),
            buf.prep.buffer().reads(),
            buf.prod_xy.buffer().reads(),
            buf.sensor_faults.buffer().reads(),
            buf.accel.buffer().writes(),
        ];
        let r_rec = owner.submit_batch(&[Kernel {
            pipeline: &self.reduce_accel,
            bindings: &r_bindings,
            grid: Grid::linear(reduce_threads.div_ceil(BLOCK_THREADS), BLOCK_THREADS),
        }])?;

        Ok([
            t_rec.device_seconds,
            p_rec.device_seconds,
            e_rec.device_seconds,
            m_rec.device_seconds,
            r_rec.device_seconds,
        ])
    }

    /// Expose device buffers for `MetalBackend` single-command-buffer chaining.
    #[must_use]
    pub fn dispatch_handles(&self) -> Option<FusedDispatchHandles<'_>> {
        let buf = self.buffers.as_ref()?;
        let first_params = buf
            .first_params
            .as_ref()
            .map(|p| (p.buffer(), buf.levels_layout[1].cells));
        let next_params = buf
            .next_params
            .iter()
            .enumerate()
            .map(|(idx, p)| (p.buffer(), buf.levels_layout[idx + 2].cells))
            .collect();
        Some(FusedDispatchHandles {
            transpose: &self.transpose,
            pyramid_first: &self.pyramid_first,
            pyramid_next: &self.pyramid_next,
            prep_energy: &self.prep_energy,
            moments: &self.moments,
            reduce_accel: &self.reduce_accel,
            field_energy: buf.field_energy.buffer(),
            field_moments: std::array::from_fn(|i| buf.field_moments[i].buffer()),
            moments_aos: buf.moments_aos.buffer(),
            pyr_energy: buf.pyr_energy.buffer(),
            pyr_moments: buf.pyr_moments.buffer(),
            transpose_params: (
                buf.transpose_params.buffer(),
                buf.levels_layout[0].cells.div_ceil(32),
            ),
            first_params,
            next_params,
            sense_params: buf.sense_params.buffer(),
            dynamic: buf.dynamic.buffer(),
            prep: buf.prep.buffer(),
            prod_xy: buf.prod_xy.buffer(),
            accel: buf.accel.buffer(),
            sensor_faults: buf.sensor_faults.buffer(),
        })
    }

    /// Read back raw `accel` words (`row_count * 4` u32) and `faults_out`
    /// (`row_count` u32) from device buffers.
    ///
    /// # Errors
    /// Any Metal read-lease or layout error.
    pub fn read_raw_accel_and_faults(
        &self,
        row_count: usize,
        accel_words: &mut [u32],
        faults_out: &mut [u32],
    ) -> Result<(), CoreError> {
        let Some(buf) = self.buffers.as_ref() else {
            return Err(CoreError::StateConflict {
                operation: "read fused sensor results",
                detail: "buffers missing".to_owned(),
            });
        };
        let need_words = row_count.checked_mul(4).ok_or_else(overflow)?;
        if accel_words.len() < need_words || faults_out.len() < row_count {
            return Err(CoreError::LayoutMismatch {
                buffer: "metal fused sensor readback",
                detail: format!(
                    "readback slice too short for {row_count} rows ({}, {})",
                    accel_words.len(),
                    faults_out.len()
                ),
            });
        }
        if row_count == 0 {
            return Ok(());
        }
        self.owner
            .read_back(buf.accel.buffer(), &mut accel_words[..need_words])?;
        self.owner
            .read_back(buf.sensor_faults.buffer(), &mut faults_out[..row_count])?;
        Ok(())
    }

    /// Read back `accel_out` and `faults_out` for `row_count` rows.
    ///
    /// # Errors
    /// Any Metal read-lease error.
    pub fn read_accel_and_faults(
        &self,
        row_count: usize,
        accel_words_scratch: &mut Vec<u32>,
        accel_out: &mut [[f64; 2]],
        faults_out: &mut [u32],
    ) -> Result<(), CoreError> {
        let need_words = row_count.checked_mul(4).ok_or_else(overflow)?;
        if accel_words_scratch.len() < need_words {
            accel_words_scratch.resize(need_words, 0);
        }
        let words_slice = &mut accel_words_scratch[..need_words];
        self.read_raw_accel_and_faults(row_count, words_slice, faults_out)?;
        for (dst, chunk) in accel_out[..row_count]
            .iter_mut()
            .zip(words_slice.as_chunks::<4>().0)
        {
            let ax = u64::from(chunk[0]) | (u64::from(chunk[1]) << 32);
            let ay = u64::from(chunk[2]) | (u64::from(chunk[3]) << 32);
            *dst = [f64::from_bits(ax), f64::from_bits(ay)];
        }
        Ok(())
    }

    /// Execute the two-pair `chemistry_terms_pair{0,1}_v1` +
    /// `chemistry_reduce_pair{0,1}_v1` exact channel-order (`0..32`) dot-product
    /// pipeline across already-resident `shards`
    /// (`(shard_job_count, traits_buf, sense_jobs_buf)`), reusing `buf.field`,
    /// `buf.moments_aos`, `buf.prep` (dots output at `0..row_count*8`, 4 cell
    /// indices per row at `row_count*8..row_count*12`), and `buf.prod_xy`
    /// (per-pair 2x32 terms).
    ///
    /// Runs purely on the caller thread with ZERO worker-pool calls and ZERO
    /// device allocations. Returns `(dispatched_kernels, device_seconds)`.
    ///
    /// # Errors
    /// Layout mismatch, missing buffers, or Metal command error.
    pub fn run_chemistry_dots_shards(
        &self,
        row_count: usize,
        cells_words: &[u32],
        shards: &[(usize, Buffer<u32>, Buffer<u32>)],
        dots_out_words: &mut [u32],
    ) -> Result<(usize, f64), CoreError> {
        let Some(buf) = self.buffers.as_ref() else {
            return Err(CoreError::StateConflict {
                operation: "run fused chemistry dots",
                detail: "fused sensor buffers missing".to_owned(),
            });
        };
        if row_count > buf.row_capacity {
            return Err(CoreError::LayoutMismatch {
                buffer: "metal fused chemistry rows",
                detail: format!(
                    "row_count {row_count} exceeds prepared capacity {}",
                    buf.row_capacity
                ),
            });
        }
        let expected_cell_words = row_count
            .checked_mul(FUSED_CHEMISTRY_CELL_WORDS)
            .ok_or_else(overflow)?;
        let expected_dot_words = row_count
            .checked_mul(FUSED_CHEMISTRY_DOT_WORDS)
            .ok_or_else(overflow)?;
        if cells_words.len() != expected_cell_words {
            return Err(CoreError::LayoutMismatch {
                buffer: "metal fused chemistry cells",
                detail: format!(
                    "expected {expected_cell_words} words for {row_count} rows, got {}",
                    cells_words.len()
                ),
            });
        }
        if dots_out_words.len() != expected_dot_words {
            return Err(CoreError::LayoutMismatch {
                buffer: "metal fused chemistry dots",
                detail: format!(
                    "expected {expected_dot_words} words for {row_count} rows, got {}",
                    dots_out_words.len()
                ),
            });
        }
        if row_count == 0 || shards.is_empty() {
            return Ok((0, 0.0));
        }

        let cp = [
            word(buf.levels_layout[0].cells)?,
            word(row_count)?,
            word(expected_dot_words)?,
            0,
        ];
        let owner = &self.owner;
        owner.write_slice(buf.chem_params.buffer(), 0, &cp)?;
        owner.write_slice(buf.prep.buffer(), expected_dot_words, cells_words)?;

        let reduce_threads = row_count.checked_mul(2).ok_or_else(overflow)?;
        let reduce_grid = Grid::linear(reduce_threads.div_ceil(BLOCK_THREADS), BLOCK_THREADS);
        let mut bindings_storage: Vec<Vec<crate::owner::Binding>> =
            Vec::with_capacity(2 * shards.len() + 2);
        let mut grids: Vec<(&Pipeline, Grid)> = Vec::with_capacity(2 * shards.len() + 2);

        // Pair 0 (packets 0 and 1): 4-warp/TG terms across all shards, then 2-thread/org reduce.
        for &(shard_count, traits_buf, sense_jobs_buf) in shards {
            if shard_count == 0 {
                continue;
            }
            bindings_storage.push(vec![
                buf.field_energy.buffer().reads(),
                buf.moments_aos.buffer().reads(),
                buf.chem_params.buffer().reads(),
                traits_buf.reads(),
                sense_jobs_buf.reads(),
                buf.prep.buffer().reads(),
                buf.prod_xy.buffer().writes(),
            ]);
            grids.push((
                &self.chem_terms_pair0,
                Grid::linear(shard_count.div_ceil(SIMD_WARPS_PER_TG), SIMD_THREADS),
            ));
        }
        if grids.is_empty() {
            return Ok((0, 0.0));
        }
        bindings_storage.push(vec![
            buf.chem_params.buffer().reads(),
            buf.prod_xy.buffer().reads(),
            buf.prep.buffer().writes(),
        ]);
        grids.push((&self.chem_reduce_pair0, reduce_grid));

        // Pair 1 (packets 2 and 3): 4-warp/TG terms across all shards, then 2-thread/org reduce.
        for &(shard_count, traits_buf, sense_jobs_buf) in shards {
            if shard_count == 0 {
                continue;
            }
            bindings_storage.push(vec![
                buf.field_energy.buffer().reads(),
                buf.moments_aos.buffer().reads(),
                buf.chem_params.buffer().reads(),
                traits_buf.reads(),
                sense_jobs_buf.reads(),
                buf.prep.buffer().reads(),
                buf.prod_xy.buffer().writes(),
            ]);
            grids.push((
                &self.chem_terms_pair1,
                Grid::linear(shard_count.div_ceil(SIMD_WARPS_PER_TG), SIMD_THREADS),
            ));
        }
        bindings_storage.push(vec![
            buf.chem_params.buffer().reads(),
            buf.prod_xy.buffer().reads(),
            buf.prep.buffer().writes(),
        ]);
        grids.push((&self.chem_reduce_pair1, reduce_grid));

        let kernels: Vec<Kernel<'_>> = grids
            .into_iter()
            .zip(&bindings_storage)
            .map(|((pipeline, grid), bindings)| Kernel {
                pipeline,
                bindings,
                grid,
            })
            .collect();
        let receipt = owner.submit_batch(&kernels)?;
        owner.read_back(buf.prep.buffer(), dots_out_words)?;
        Ok((receipt.kernels, receipt.device_seconds))
    }

    /// Standalone `field_transpose_moments_aos` + chemistry dots runner for
    /// 0-ULP parity and 400k timing tests.
    ///
    /// # Errors
    /// Any Metal allocation, layout, or submission error.
    #[expect(
        clippy::too_many_arguments,
        reason = "standalone fused chemistry dots parity/benchmark runner taking flat test buffers"
    )]
    pub fn run_chemistry_dots_standalone(
        &mut self,
        geom: FusedFieldGeometry,
        field_f32: &[f32],
        traits_words: &[u32],
        sense_jobs_words: &[u32],
        cells_words: &[u32],
        row_count: usize,
        dots_out_words: &mut [u32],
    ) -> Result<f64, CoreError> {
        let job_count = sense_jobs_words.len() / SENSE_JOB_WORDS;
        self.prepare_buffers(geom, row_count)?;
        let Some(buf) = self.buffers.as_ref() else {
            return Err(CoreError::StateConflict {
                operation: "run standalone fused chemistry dots",
                detail: "buffers missing".to_owned(),
            });
        };
        let owner = &self.owner;
        write_field_buffers(owner, buf, field_f32, 1)?;
        let traits_buf = owner.zeroed_owned(traits_words.len().max(1))?;
        if !traits_words.is_empty() {
            owner.write_slice(traits_buf.buffer(), 0, traits_words)?;
        }
        let mut header_and_jobs = Vec::with_capacity(SENSE_JOBS_HEADER + sense_jobs_words.len());
        header_and_jobs.push(word(job_count)?);
        header_and_jobs.push(0);
        header_and_jobs.extend_from_slice(sense_jobs_words);
        let jobs_buf = owner.zeroed_owned(header_and_jobs.len())?;
        owner.write_slice(jobs_buf.buffer(), 0, &header_and_jobs)?;

        let transpose_groups = buf.levels_layout[0].cells.div_ceil(32);
        let t_bindings = transpose_bindings_for_buf(buf);
        let _ = owner.submit_batch(&[Kernel {
            pipeline: &self.transpose,
            bindings: &t_bindings,
            grid: Grid::linear(transpose_groups, BLOCK_THREADS),
        }])?;

        let (_kernels, chem_seconds) = self.run_chemistry_dots_shards(
            row_count,
            cells_words,
            &[(job_count, traits_buf.buffer(), jobs_buf.buffer())],
            dots_out_words,
        )?;
        Ok(chem_seconds)
    }
}
