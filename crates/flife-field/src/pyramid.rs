//! The sensor density pyramid and its sampling (plan §6.1, §8.1 phase 3).
//!
//! `positive-box-v1`. Level 0 is the field's density, `R_0 = e/(h_x h_y)`
//! and `M_0 = m/(h_x h_y)`, read from the F32 field in F64. Level `l + 1` is
//! the 2×2 average `¼((a + b) + (c + d))` of level `l`, for `R` and for
//! every component of `M`. Its spacing doubles and its cell centers stay
//! anchored to the same torus origin. Averaging densities, rather than
//! averaging cell energies and dividing by a coarse area, keeps a uniform
//! density uniform at every level.
//!
//! Sampling one level interpolates its raw densities bilinearly at the
//! position and differentiates that same interpolant analytically with the
//! level's physical spacings. At a knot (a stored cell center) the
//! floor-selected interval to the right is used. Geometric cell edges are
//! not knots of this cell-centered interpolant. The interpolant is written
//! in lerp form, so equal corner values give that value exactly and a zero
//! derivative exactly.
//!
//! `log-linear-v1`. Level `l` has scale `s_l = 2^l max(h_x, h_y)`. A sensing
//! scale `s` between `s_l` and `s_(l+1)` blends the two levels' raw values
//! and derivatives with `t = log₂(s/s_l)`, again in lerp form. Normalization
//! (regularized composition, energy observation, saturation) happens only
//! after blending, in the sensor encoder.
//!
//! The reference profile stores coarse levels in F64, about two thirds of
//! an F32 base field. An F32 pyramid is a different numerical profile.

use flife_core::{CoreError, ValidatedConfig};

use crate::exchange::split;
use crate::footprint::BufferLimits;
use crate::grid::{DUAL_CARRIER_PLANES, FIELD_PLANES, FieldGrid, field_planes_for_config};
use crate::numerics::log2;
use crate::state::FieldState;

/// The pyramid filter this module implements.
pub const POSITIVE_BOX_V1: &str = "positive-box-v1";

/// The scale blend this module implements.
pub const LOG_LINEAR_V1: &str = "log-linear-v1";

/// Planes per single-carrier level: energy density, then 32 moment densities.
pub const PLANES: usize = FIELD_PLANES as usize;

/// Planes per 34-plane dual-carrier level (`V2-15`, `FL-055`):
/// Carrier 0 (`e_0` + 24 moments) + Carrier 1 (`e_1` + 8 trail moments).
pub const MAX_PLANES: usize = DUAL_CARRIER_PLANES as usize;

const BUFFER: &str = "sensor pyramid level bytes";

/// One level's geometry.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LevelGrid {
    /// Cells along x.
    pub cells_x: u32,
    /// Cells along y.
    pub cells_y: u32,
    /// Cell spacing along x, in world-length.
    pub spacing_x: f64,
    /// Cell spacing along y, in world-length.
    pub spacing_y: f64,
}

/// Maximum supported pyramid levels (`0..=31`).
const MAX_LEVELS: usize = 32;

/// Number of queries processed per chunk inside [`SampleBatchScratch`].
const SAMPLE_BATCH: usize = 512;

/// Coarse/fine tile bucket count for spatially sorting batched queries.
const SAMPLE_TILES: usize = 32;

/// Sentinel level index indicating no upper blend level (`t == 0.0`).
const NO_LEVEL: u8 = u8::MAX;

#[derive(Debug, Clone, Copy, PartialEq)]
struct LevelMeta {
    cx: usize,
    cy: usize,
    cells: usize,
    spacing_x: f64,
    spacing_y: f64,
    inv_sx: Option<f64>,
    inv_sy: Option<f64>,
    valid: bool,
}

impl LevelMeta {
    const EMPTY: Self = Self {
        cx: 0,
        cy: 0,
        cells: 0,
        spacing_x: 1.0,
        spacing_y: 1.0,
        inv_sx: None,
        inv_sy: None,
        valid: false,
    };
}

#[derive(Clone, Copy)]
struct PreparedQuery {
    lo: PackedCorners,
    hi: PackedCorners,
    t: f64,
    lo_level: u8,
    hi_level: u8,
    tile: u8,
    fine_tile: u8,
}

struct SampleBatchScratchInner<const P: usize, S: SampleSlot<P>> {
    prepared: [PreparedQuery; SAMPLE_BATCH],
    l0_idx: [u16; SAMPLE_BATCH],
    l0_sorted: [u16; SAMPLE_BATCH],
    l01_idx: [u16; SAMPLE_BATCH],
    l01_sorted: [u16; SAMPLE_BATCH],
    other_idx: [u16; SAMPLE_BATCH],
    other_sorted: [u16; SAMPLE_BATCH],
    sub_lo: [PackedCorners; SAMPLE_SUB_BATCH],
    sub_blend: [PackedBlend; SAMPLE_SUB_BATCH],
    soa_lo_i00: [u32; SAMPLE_SUB_BATCH],
    soa_lo_i01: [u32; SAMPLE_SUB_BATCH],
    soa_lo_fx: [f64; SAMPLE_SUB_BATCH],
    soa_lo_fy: [f64; SAMPLE_SUB_BATCH],
    soa_hi_i00: [u32; SAMPLE_SUB_BATCH],
    soa_hi_i01: [u32; SAMPLE_SUB_BATCH],
    soa_hi_fx: [f64; SAMPLE_SUB_BATCH],
    soa_hi_fy: [f64; SAMPLE_SUB_BATCH],
    soa_t: [f64; SAMPLE_SUB_BATCH],
    samples: [S; SAMPLE_SUB_BATCH],
}

impl<const P: usize, S: SampleSlot<P>> SampleBatchScratchInner<P, S> {
    #[inline]
    fn new() -> Self {
        let zero_corners = PackedCorners {
            i00: 0,
            i10: 0,
            i01: 0,
            i11: 0,
            fx: 0.0,
            fy: 0.0,
        };
        let zero_blend = PackedBlend {
            lo: zero_corners,
            hi: zero_corners,
            t: 0.0,
        };
        let zero_prepared = PreparedQuery {
            lo: zero_corners,
            hi: zero_corners,
            t: 0.0,
            lo_level: 0,
            hi_level: 0,
            tile: 0,
            fine_tile: 0,
        };
        Self {
            prepared: [zero_prepared; SAMPLE_BATCH],
            l0_idx: [0; SAMPLE_BATCH],
            l0_sorted: [0; SAMPLE_BATCH],
            l01_idx: [0; SAMPLE_BATCH],
            l01_sorted: [0; SAMPLE_BATCH],
            other_idx: [0; SAMPLE_BATCH],
            other_sorted: [0; SAMPLE_BATCH],
            sub_lo: [zero_corners; SAMPLE_SUB_BATCH],
            sub_blend: [zero_blend; SAMPLE_SUB_BATCH],
            soa_lo_i00: [0; SAMPLE_SUB_BATCH],
            soa_lo_i01: [0; SAMPLE_SUB_BATCH],
            soa_lo_fx: [0.0; SAMPLE_SUB_BATCH],
            soa_lo_fy: [0.0; SAMPLE_SUB_BATCH],
            soa_hi_i00: [0; SAMPLE_SUB_BATCH],
            soa_hi_i01: [0; SAMPLE_SUB_BATCH],
            soa_hi_fx: [0.0; SAMPLE_SUB_BATCH],
            soa_hi_fy: [0.0; SAMPLE_SUB_BATCH],
            soa_t: [0.0; SAMPLE_SUB_BATCH],
            samples: [S::ZERO; SAMPLE_SUB_BATCH],
        }
    }
}

/// Reusable per-worker stack scratch for [`PyramidView::sample_batch_each_with_scratch`],
/// avoiding repeated ~60 KiB stack probes and zero-initialization across
/// fine-grained spatial sensor batches (zero heap allocation).
pub struct SampleBatchScratch(SampleBatchScratchInner<PLANES, RawSample>);

impl SampleBatchScratch {
    /// Allocate a zero-initialized batch sampling scratch buffer.
    #[inline]
    #[must_use]
    pub fn new() -> Self {
        Self(SampleBatchScratchInner::new())
    }
}

impl Default for SampleBatchScratch {
    #[inline]
    fn default() -> Self {
        Self::new()
    }
}

/// Reusable storage for the coarse levels of one grid's pyramid (`33` planes
/// single-carrier or `34` planes dual-carrier, `V2-15`).
#[derive(Debug, Clone, PartialEq)]
pub struct SensorPyramid {
    grid: FieldGrid,
    planes: usize,
    levels: u32,
    /// `coarse[l − 1]` holds level `l` as planar `[plane, y, x]` densities.
    coarse: Vec<Vec<f64>>,
    /// Precomputed per-level dimensions and exact reciprocals, populated once
    /// at pyramid construction instead of on every 512-query batch call.
    level_meta: [LevelMeta; MAX_LEVELS],
    inv_area: Option<f64>,
    unit_l0: bool,
    all_exact_recip: bool,
}

impl SensorPyramid {
    /// Storage for `levels` coarse levels above `grid` (33 planes single-carrier).
    ///
    /// # Errors
    /// - [`CoreError::NumericalInvalid`] for 32 or more levels, or a grid
    ///   side not divisible by `2^levels`.
    /// - [`CoreError::BudgetExhausted`] for a level above `limits`.
    /// - [`CoreError::AllocationFailed`] if the host refuses.
    pub fn new(grid: FieldGrid, levels: u32, limits: &BufferLimits) -> Result<Self, CoreError> {
        Self::new_with_planes(grid, levels, PLANES, limits)
    }

    /// Storage for `levels` coarse levels above `grid` with `planes` (`33` or
    /// `34`, `V2-15`).
    ///
    /// # Errors
    /// [`CoreError::LayoutMismatch`] for an unsupported plane count; otherwise
    /// as [`SensorPyramid::new`].
    pub fn new_with_planes(
        grid: FieldGrid,
        levels: u32,
        planes: usize,
        limits: &BufferLimits,
    ) -> Result<Self, CoreError> {
        if planes != PLANES && planes != MAX_PLANES {
            return Err(CoreError::LayoutMismatch {
                buffer: "sensor pyramid",
                detail: format!("{planes} planes where {PLANES} or {MAX_PLANES} are supported"),
            });
        }
        let invalid = |detail: String| CoreError::NumericalInvalid {
            quantity: "sensor pyramid levels",
            detail,
        };
        if levels >= 32 {
            return Err(invalid(format!(
                "{levels} levels; at most 31 are supported"
            )));
        }
        let divisor = 1_u32 << levels;
        if !grid.cells_x().is_multiple_of(divisor) || !grid.cells_y().is_multiple_of(divisor) {
            return Err(invalid(format!(
                "a {} × {} grid is not divisible by 2^{levels}",
                grid.cells_x(),
                grid.cells_y()
            )));
        }
        let mut coarse = Vec::new();
        for level in 1..=levels {
            let elements = planes
                * usize::try_from(grid.cells_x() >> level).map_err(|_| overflow())?
                * usize::try_from(grid.cells_y() >> level).map_err(|_| overflow())?;
            let bytes = u64::try_from(elements)
                .ok()
                .and_then(|elements| elements.checked_mul(8))
                .ok_or_else(overflow)?;
            limits.admit(BUFFER, bytes)?;
            let mut plane = Vec::new();
            plane
                .try_reserve_exact(elements)
                .map_err(|_| CoreError::AllocationFailed {
                    buffer: BUFFER,
                    bytes,
                })?;
            plane.resize(elements, 0.0);
            coarse.push(plane);
        }
        let mut level_meta = [LevelMeta::EMPTY; MAX_LEVELS];
        let mut all_exact_recip = true;
        for level in 0..=levels {
            let factor = f64::from(1_u32 << level);
            let cx_u32 = grid.cells_x() >> level;
            let cy_u32 = grid.cells_y() >> level;
            let spacing_x = grid.cell_width() * factor;
            let spacing_y = grid.cell_height() * factor;
            if let (Ok(cx), Ok(cy)) = (usize::try_from(cx_u32), usize::try_from(cy_u32))
                && let Some(cells) = cx.checked_mul(cy)
                && u32::try_from(cells).is_ok()
                && let Some(total_needed) = planes.checked_mul(cells)
            {
                let has_data = if level == 0 {
                    true
                } else {
                    coarse
                        .get((level - 1) as usize)
                        .is_some_and(|stored| stored.len() >= total_needed)
                };
                let inv_sx = exact_reciprocal(spacing_x);
                let inv_sy = exact_reciprocal(spacing_y);
                all_exact_recip &= inv_sx.is_some() && inv_sy.is_some();
                level_meta[level as usize] = LevelMeta {
                    cx,
                    cy,
                    cells,
                    spacing_x,
                    spacing_y,
                    inv_sx,
                    inv_sy,
                    valid: has_data,
                };
            }
        }
        let area = grid.cell_area();
        let inv_area = exact_reciprocal(area);
        let meta0 = level_meta[0];
        let unit_l0 = area == 1.0 && meta0.spacing_x == 1.0 && meta0.spacing_y == 1.0;
        Ok(Self {
            grid,
            planes,
            levels,
            coarse,
            level_meta,
            inv_area,
            unit_l0,
            all_exact_recip,
        })
    }

    /// The pyramid a validated configuration needs: its grid, plane count
    /// (`33` single-carrier or `34` dual-carrier) and `pyramid_levels`.
    ///
    /// # Errors
    /// [`CoreError::UnknownAlgorithm`] for another pyramid filter or scale
    /// blend; otherwise as [`FieldGrid::from_config`] and
    /// [`SensorPyramid::new_with_planes`].
    pub fn from_config(config: &ValidatedConfig, limits: &BufferLimits) -> Result<Self, CoreError> {
        let sensors = &config.config().sensors;
        if sensors.pyramid_filter != POSITIVE_BOX_V1 {
            return Err(CoreError::UnknownAlgorithm {
                role: "sensors.pyramid_filter",
                name: sensors.pyramid_filter.clone(),
            });
        }
        if sensors.pyramid_scale_blend != LOG_LINEAR_V1 {
            return Err(CoreError::UnknownAlgorithm {
                role: "sensors.pyramid_scale_blend",
                name: sensors.pyramid_scale_blend.clone(),
            });
        }
        let planes = field_planes_for_config(config) as usize;
        Self::new_with_planes(
            FieldGrid::from_config(config)?,
            config.report().pyramid_levels,
            planes,
            limits,
        )
    }

    /// The base grid.
    #[must_use]
    pub const fn grid(&self) -> &FieldGrid {
        &self.grid
    }

    /// Planes stored per level (`33` single-carrier or `34` dual-carrier).
    #[must_use]
    pub const fn planes(&self) -> usize {
        self.planes
    }

    /// The available coarse levels `L`; a scale-bounded build exposes only 0 through `L`.
    #[must_use]
    pub const fn levels(&self) -> u32 {
        self.levels
    }

    /// The geometry of `level`, or `None` above the coarsest.
    #[must_use]
    pub fn level_grid(&self, level: u32) -> Option<LevelGrid> {
        if level > self.levels {
            return None;
        }
        let factor = f64::from(1_u32 << level);
        Some(LevelGrid {
            cells_x: self.grid.cells_x() >> level,
            cells_y: self.grid.cells_y() >> level,
            spacing_x: self.grid.cell_width() * factor,
            spacing_y: self.grid.cell_height() * factor,
        })
    }

    /// `s_l = 2^l max(h_x, h_y)`, or `None` above the coarsest level.
    #[must_use]
    pub fn level_scale(&self, level: u32) -> Option<f64> {
        (level <= self.levels).then(|| self.finest_scale() * f64::from(1_u32 << level))
    }

    /// The bytes the coarse levels occupy.
    #[must_use]
    pub fn allocated_bytes(&self) -> u64 {
        self.coarse
            .iter()
            .map(|level| {
                u64::try_from(level.len())
                    .unwrap_or(u64::MAX)
                    .saturating_mul(8)
            })
            .fold(0, u64::saturating_add)
    }

    /// Build every coarse level from `field` and return a view that samples
    /// it. The view borrows the field, so it cannot outlive or disagree with
    /// the field it was built from.
    ///
    /// # Errors
    /// [`CoreError::LayoutMismatch`] when `field` is on another grid.
    pub fn build<'a>(&'a mut self, field: &'a FieldState) -> Result<PyramidView<'a>, CoreError> {
        self.build_on(field, 1)
    }

    /// Borrow a read-only [`PyramidView`] pairing this already-built pyramid
    /// with `field` (zero work or allocation), allowing callers to drop the
    /// borrow between phases when `field` needs exclusive mutable access later.
    ///
    /// # Errors
    /// [`CoreError::LayoutMismatch`] when `field` is on another grid or holds
    /// a different plane count.
    pub fn view<'a>(&'a self, field: &'a FieldState) -> Result<PyramidView<'a>, CoreError> {
        if field.grid() != &self.grid {
            return Err(CoreError::LayoutMismatch {
                buffer: "sensor pyramid",
                detail: format!(
                    "built for {:?}, offered a field on {:?}",
                    self.grid,
                    field.grid()
                ),
            });
        }
        if field.planes() as usize != self.planes {
            return Err(CoreError::LayoutMismatch {
                buffer: "sensor pyramid",
                detail: format!(
                    "built for {} planes, offered a {}-plane field",
                    self.planes,
                    field.planes()
                ),
            });
        }
        Ok(PyramidView {
            pyramid: self,
            field,
            area: self.grid.cell_area(),
        })
    }

    /// [`SensorPyramid::build`] with the 33 independent planes split over up
    /// to `workers` threads (this one and scoped workers joined before
    /// returning). Each plane's coarse levels depend only on that plane, so
    /// the result is bit-identical at every worker count.
    ///
    /// # Errors
    /// [`CoreError::LayoutMismatch`] when `field` is on another grid, or
    /// [`CoreError::StateConflict`] if a worker panicked.
    pub fn build_on<'a>(
        &'a mut self,
        field: &'a FieldState,
        workers: usize,
    ) -> Result<PyramidView<'a>, CoreError> {
        let levels = u32::try_from(self.coarse.len()).map_err(|_| overflow())?;
        self.build_through_on(field, workers, levels)
    }

    /// Build only the levels a population with sensing scales up to
    /// `maximum_scale` can read. Zero requests only the base field. Keep the
    /// full reservation so a later birth or a full [`Self::build_on`] can
    /// reach any configured level without reallocating the pyramid.
    ///
    /// # Errors
    /// [`CoreError::NumericalInvalid`] for a negative or nonfinite bound;
    /// otherwise as [`Self::build_on`].
    pub fn build_for_scale_on<'a>(
        &'a mut self,
        field: &'a FieldState,
        workers: usize,
        maximum_scale: f64,
    ) -> Result<PyramidView<'a>, CoreError> {
        if !maximum_scale.is_finite() || maximum_scale < 0.0 {
            return Err(CoreError::NumericalInvalid {
                quantity: "maximum sensing scale",
                detail: format!("{maximum_scale} is not finite and nonnegative"),
            });
        }
        let configured = u32::try_from(self.coarse.len()).map_err(|_| overflow())?;
        // Use the same ratio as blend(). At an exact power of two its weight
        // is zero; between powers of two the upper level must also be built.
        let ratio = maximum_scale / self.finest_scale();
        let levels = (0..configured)
            .find(|&level| ratio <= f64::from(1_u32 << level))
            .unwrap_or(configured);
        self.build_through_on(field, workers, levels)
    }

    fn build_through_on<'a>(
        &'a mut self,
        field: &'a FieldState,
        workers: usize,
        levels: u32,
    ) -> Result<PyramidView<'a>, CoreError> {
        if field.grid() != &self.grid {
            return Err(CoreError::LayoutMismatch {
                buffer: "sensor pyramid",
                detail: format!(
                    "built for {:?}, offered a field on {:?}",
                    self.grid,
                    field.grid()
                ),
            });
        }
        let planes = self.planes;
        if field.planes() as usize != planes {
            return Err(CoreError::LayoutMismatch {
                buffer: "sensor pyramid",
                detail: format!(
                    "built for {planes} planes, offered a {}-plane field",
                    field.planes()
                ),
            });
        }
        let area = self.grid.cell_area();
        let inv_area = exact_reciprocal(area);
        let cells_x = usize::try_from(self.grid.cells_x()).map_err(|_| overflow())?;
        let cells_y = usize::try_from(self.grid.cells_y()).map_err(|_| overflow())?;
        let base_cells = cells_x.checked_mul(cells_y).ok_or_else(overflow)?;
        let field_slice = field.as_slice();
        if levels > 0 && field_slice.len() < planes.saturating_mul(base_cells) {
            return Err(CoreError::LayoutMismatch {
                buffer: "sensor pyramid",
                detail: "the field does not hold every plane".to_owned(),
            });
        }
        self.levels = levels;
        let used = if levels == 0 || base_cells < 16_384 {
            1
        } else {
            workers.clamp(1, planes)
        };
        if used == 1 {
            for level in 1..=self.levels {
                let fine_x = cells_x >> (level - 1);
                let fine_cells = fine_x * (cells_y >> (level - 1));
                let coarse_cells = (cells_x >> level) * (cells_y >> level);
                let index = usize::try_from(level - 1).map_err(|_| overflow())?;
                let (finer, rest) = self.coarse.split_at_mut(index);
                let target = rest.first_mut().ok_or_else(overflow)?;
                for (plane, coarse) in (0_usize..).zip(target.chunks_exact_mut(coarse_cells)) {
                    if level == 1 {
                        let start = plane * base_cells;
                        let source = field_slice
                            .get(start..start + base_cells)
                            .ok_or_else(overflow)?;
                        average_base(source, fine_x, coarse, area, inv_area);
                    } else {
                        let source = finer
                            .last()
                            .and_then(|prev| prev.chunks_exact(fine_cells).nth(plane))
                            .ok_or_else(overflow)?;
                        average(source, fine_x, coarse, |density| density);
                    }
                }
            }
        } else {
            // Split each coarse level into disjoint single-plane slices so
            // all levels `1..=L` of each plane run dynamically via work
            // stealing while staying hot in L2 cache.
            let mut per_plane: Vec<Vec<&mut [f64]>> = (0..planes)
                .map(|_| Vec::with_capacity(levels as usize))
                .collect();
            for (level_idx, level_buf) in self.coarse[..levels as usize].iter_mut().enumerate() {
                let level = level_idx + 1;
                let coarse_cells = (cells_x >> level) * (cells_y >> level);
                let mut rest = level_buf.as_mut_slice();
                for plane_levels in &mut per_plane {
                    let (head, tail) = rest
                        .split_at_mut_checked(coarse_cells)
                        .ok_or_else(overflow)?;
                    plane_levels.push(head);
                    rest = tail;
                }
            }
            flife_core::pool::parallel_tasks(
                workers,
                "build sensor pyramid",
                &mut per_plane,
                |plane, levels| {
                    for level_idx in 0..levels.len() {
                        let level = level_idx + 1;
                        let fine_x = cells_x >> (level - 1);
                        let (finer, rest) = levels.split_at_mut(level_idx);
                        let target = &mut rest[0];
                        if level == 1 {
                            let start = plane * base_cells;
                            let source = &field_slice[start..start + base_cells];
                            average_base(source, fine_x, target, area, inv_area);
                        } else {
                            let source = &finer[level_idx - 1];
                            average(source, fine_x, target, |density| density);
                        }
                    }
                },
            )?;
        }
        Ok(PyramidView {
            field,
            pyramid: self,
            area,
        })
    }

    fn finest_scale(&self) -> f64 {
        self.grid.cell_width().max(self.grid.cell_height())
    }

    /// The level and blend weight `(l, t)` for sensing scale `scale`, with
    /// `s_l ≤ s < s_(l+1)` and `t = log₂(s/s_l) ∈ [0, 1)`; at the coarsest
    /// scale, `(L, 0)`.
    ///
    /// # Errors
    /// [`CoreError::NumericalInvalid`] for a nonfinite scale, or one outside
    /// `[s_0, s_L]`.
    #[inline]
    pub fn blend(&self, scale: f64) -> Result<(u32, f64), CoreError> {
        #[cold]
        #[inline(never)]
        fn err_scale_out_of_range(scale: f64, finest: f64, levels: u32) -> CoreError {
            let coarsest = finest * f64::from(1_u32 << levels);
            CoreError::NumericalInvalid {
                quantity: "sensing scale",
                detail: format!("{scale} is outside the pyramid's [{finest}, {coarsest}]"),
            }
        }
        #[cold]
        #[inline(never)]
        fn err_log2_undef(ratio: f64) -> CoreError {
            CoreError::NumericalInvalid {
                quantity: "sensing scale",
                detail: format!("log₂({ratio}) is undefined"),
            }
        }
        let finest = self.finest_scale();
        // Dominant fast path: founders and finest-scale queries sit exactly at
        // `finest` (`ratio == 1.0`, `log₂(1.0) == 0.0`, exact `(0, 0.0)`).
        if scale == finest {
            return Ok((0, 0.0));
        }
        let ratio = scale / finest;
        if !scale.is_finite() || !(1.0..=f64::from(1_u32 << self.levels)).contains(&ratio) {
            return Err(err_scale_out_of_range(scale, finest, self.levels));
        }
        let log = log2(ratio).ok_or_else(|| err_log2_undef(ratio))?;
        // `0 ≤ log ≤ L < 32`: the floor is an exact small integer and
        // `log − floor` is exact.
        let floor = log.floor();
        let level = (floor as u32).min(self.levels);
        Ok((level, log - f64::from(level)))
    }

    /// Where `level`'s interpolant reads at `position`: its geometry, the
    /// four corner cells and the fractions between them.
    ///
    /// # Errors
    /// [`CoreError::NumericalInvalid`] for a level above the coarsest or a
    /// nonfinite position.
    pub fn corners(&self, level: u32, position: [f64; 2]) -> Result<Corners, CoreError> {
        let wrapped = self.grid.wrap_position(position)?;
        self.corners_wrapped(level, wrapped)
    }

    fn corners_wrapped(&self, level: u32, wrapped: [f64; 2]) -> Result<Corners, CoreError> {
        let geometry = self
            .level_grid(level)
            .ok_or_else(|| CoreError::NumericalInvalid {
                quantity: "pyramid level",
                detail: format!("{level} is above the coarsest level {}", self.levels),
            })?;
        let [x, y] = wrapped;
        let (column, fx) =
            split(div_exact(x, geometry.spacing_x, exact_reciprocal(geometry.spacing_x)) - 0.5);
        let (row, fy) =
            split(div_exact(y, geometry.spacing_y, exact_reciprocal(geometry.spacing_y)) - 0.5);
        let x0 = wrap_cell_index(column, geometry.cells_x);
        let x1 = if x0 + 1 < geometry.cells_x { x0 + 1 } else { 0 };
        let y0 = wrap_cell_index(row, geometry.cells_y);
        let y1 = if y0 + 1 < geometry.cells_y { y0 + 1 } else { 0 };
        Ok(Corners {
            geometry,
            columns: [x0, x1],
            rows: [y0, y1],
            fx,
            fy,
        })
    }
}

/// Where one level's bilinear interpolant reads at a position (§6.1): the
/// cell centers to the left of and below it, the next ones (wrapped), and
/// the fractions of the way from the first to the second.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Corners {
    /// The level's geometry.
    pub geometry: LevelGrid,
    /// The left and right columns.
    pub columns: [u32; 2],
    /// The lower and upper rows.
    pub rows: [u32; 2],
    /// The fraction along x, in `[0, 1)`.
    pub fx: f64,
    /// The fraction along y, in `[0, 1)`.
    pub fy: f64,
}

/// One organism's sensing query (§8.1 phase 3): its position and its
/// sensing scale.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SensorQuery {
    /// Where it senses, in world-length.
    pub position: [f64; 2],
    /// Its sensing scale, in world-length.
    pub scale: f64,
}

/// Phase 3's raw sampling on another device (plan §10.7; FL-031).
pub trait SensorBackend: std::fmt::Debug + Send {
    /// Whether sampling accepts just the prefix of levels needed by this batch's
    /// scales. The finest field is always available. Other backends receive every
    /// configured level.
    fn accepts_scale_bounded_pyramid(&self) -> bool {
        false
    }

    /// The backend and its device, for run records.
    fn describe(&self) -> String;

    /// Every query's raw sample, in order: `samples[i]` is
    /// [`PyramidView::sample`] of `queries[i]` on `pyramid` built from
    /// `field`, bit for bit.
    ///
    /// # Errors
    /// Any. The world then samples the tick on the reference, which
    /// reproduces the error or finds none, and stops using a backend that
    /// failed where the reference did not.
    fn sample(
        &mut self,
        pyramid: &SensorPyramid,
        field: &FieldState,
        queries: &[SensorQuery],
        samples: &mut Vec<RawSample>,
    ) -> Result<(), CoreError>;

    /// Dual-carrier (`34`-plane, `V2-15`) raw sampling on another device:
    /// `samples[i]` must equal [`PyramidView::sample_dual`] bit for bit.
    ///
    /// Backends that do not override this return [`CoreError::MissingCapability`]
    /// so the world falls back cleanly to the CPU reference.
    ///
    /// # Errors
    /// [`CoreError::MissingCapability`] when unimplemented, or as
    /// [`SensorBackend::sample`].
    fn sample_dual(
        &mut self,
        _pyramid: &SensorPyramid,
        _field: &FieldState,
        _queries: &[SensorQuery],
        _samples: &mut Vec<DualRawSample>,
    ) -> Result<(), CoreError> {
        Err(CoreError::MissingCapability {
            capability: "34-plane dual-carrier sensor sampling".into(),
        })
    }
}

/// `target[y][x] = ¼((a + b) + (c + d))` over the 2×2 block of `source`
/// (row length `fine_x`) at `(2x, 2y)`, with `a, b` its top pair and
/// `c, d` its bottom pair.
fn average<T: Copy>(source: &[T], fine_x: usize, target: &mut [f64], density: impl Fn(T) -> f64) {
    let coarse_x = fine_x / 2;
    if coarse_x == 0 {
        return;
    }
    for (row, rows) in target
        .chunks_exact_mut(coarse_x)
        .zip(source.chunks_exact(2 * fine_x))
    {
        let (top, bottom) = rows.split_at(fine_x);
        let (top, _) = top.as_chunks::<2>();
        let (bottom, _) = bottom.as_chunks::<2>();
        for (out, (&[a, b], &[c, d])) in row.iter_mut().zip(top.iter().zip(bottom)) {
            *out = 0.25 * ((density(a) + density(b)) + (density(c) + density(d)));
        }
    }
}

/// A built pyramid together with the field it was built from.
#[derive(Debug, Clone, Copy)]
pub struct PyramidView<'a> {
    field: &'a FieldState,
    pyramid: &'a SensorPyramid,
    area: f64,
}

/// Raw blended densities and their physical derivatives at one position:
/// plane 0 is `R`, plane `k + 1` is `M_k`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RawSample {
    /// `R, M_0, …, M_31`.
    pub values: [f64; PLANES],
    /// `∂/∂x` of each, per world-length.
    pub dx: [f64; PLANES],
    /// `∂/∂y` of each, per world-length.
    pub dy: [f64; PLANES],
}

/// Raw blended densities and their physical derivatives at one position for a
/// 34-plane dual-carrier hybrid field (`V2-15`, `FL-055`):
/// - Plane `0`: `R_0` (Carrier 0 energy density)
/// - Planes `1..=24`: `M^{(0)}_{0..23}` (Carrier 0 moments)
/// - Plane `25`: `R_1` (Carrier 1 trail energy density)
/// - Planes `26..=33`: `M^{(1)}_{0..7}` (Carrier 1 trail moments)
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DualRawSample {
    /// All 34 plane densities.
    pub values: [f64; MAX_PLANES],
    /// `∂/∂x` of each plane, per world-length.
    pub dx: [f64; MAX_PLANES],
    /// `∂/∂y` of each plane, per world-length.
    pub dy: [f64; MAX_PLANES],
}

impl RawSample {
    /// Whether every density and both derivatives on every plane are finite.
    #[must_use]
    pub fn is_finite(&self) -> bool {
        finite_components(&self.values, &self.dx, &self.dy)
    }
}

impl DualRawSample {
    /// Whether every density and both derivatives on both carriers are finite.
    #[must_use]
    pub fn is_finite(&self) -> bool {
        finite_components(&self.values, &self.dx, &self.dy)
    }
}

impl PyramidView<'_> {
    /// The pyramid.
    #[must_use]
    pub const fn pyramid(&self) -> &SensorPyramid {
        self.pyramid
    }

    /// The stored density of `plane` in cell `(x, y)` of `level`, or `None`
    /// outside the pyramid.
    #[must_use]
    pub fn density(&self, level: u32, plane: usize, x: u32, y: u32) -> Option<f64> {
        let geometry = self.pyramid.level_grid(level)?;
        if x >= geometry.cells_x || y >= geometry.cells_y || plane >= self.pyramid.planes {
            return None;
        }
        let cells =
            usize::try_from(u64::from(geometry.cells_x) * u64::from(geometry.cells_y)).ok()?;
        let cell =
            usize::try_from(u64::from(y) * u64::from(geometry.cells_x) + u64::from(x)).ok()?;
        if level == 0 {
            let value = self.field.plane(u32::try_from(plane).ok()?)?.get(cell)?;
            return Some(f64::from(*value) / self.area);
        }
        let stored = self.pyramid.coarse.get(usize::try_from(level - 1).ok()?)?;
        stored.get(plane * cells + cell).copied()
    }

    /// The level and blend weight `(l, t)` for sensing scale `scale`, with
    /// `s_l ≤ s < s_(l+1)` and `t = log₂(s/s_l) ∈ [0, 1)`; at the coarsest
    /// scale, `(L, 0)`.
    ///
    /// # Errors
    /// [`CoreError::NumericalInvalid`] for a nonfinite scale, or one outside
    /// `[s_0, s_L]`.
    #[inline]
    pub fn blend(&self, scale: f64) -> Result<(u32, f64), CoreError> {
        self.pyramid.blend(scale)
    }

    /// Raw densities and derivatives of `level` at `position`.
    ///
    /// # Errors
    /// [`CoreError::NumericalInvalid`] for a level above the coarsest, a
    /// nonfinite position or a nonfinite result.
    pub fn sample_level(&self, level: u32, position: [f64; 2]) -> Result<RawSample, CoreError> {
        if self.pyramid.planes != PLANES {
            return Err(CoreError::LayoutMismatch {
                buffer: "sensor pyramid",
                detail: format!(
                    "sample requires {PLANES} planes, found {}; use sample_dual for 34-plane fields",
                    self.pyramid.planes
                ),
            });
        }
        let Corners {
            geometry,
            columns: [x0, x1],
            rows: [y0, y1],
            fx,
            fy,
        } = self.pyramid.corners(level, position)?;
        let mut sample = RawSample {
            values: [0.0; PLANES],
            dx: [0.0; PLANES],
            dy: [0.0; PLANES],
        };
        let missing = || CoreError::LayoutMismatch {
            buffer: "sensor pyramid",
            detail: format!("level {level} is missing a corner cell"),
        };
        let cx = usize::try_from(geometry.cells_x).map_err(|_| missing())?;
        let cy = usize::try_from(geometry.cells_y).map_err(|_| missing())?;
        let cells = cx.checked_mul(cy).ok_or_else(missing)?;
        let (x0, x1, y0, y1) = (x0 as usize, x1 as usize, y0 as usize, y1 as usize);
        if x0 >= cx || x1 >= cx || y0 >= cy || y1 >= cy {
            return Err(missing());
        }
        let i00 = y0 * cx + x0;
        let i10 = y0 * cx + x1;
        let i01 = y1 * cx + x0;
        let i11 = y1 * cx + x1;
        let total_needed = PLANES.checked_mul(cells).ok_or_else(missing)?;
        let spacing_x = geometry.spacing_x;
        let spacing_y = geometry.spacing_y;
        let inv_sx = exact_reciprocal(spacing_x);
        let inv_sy = exact_reciprocal(spacing_y);
        let mut all_finite = true;

        if level == 0 {
            let data = self.field.as_slice();
            if data.len() < total_needed {
                return Err(missing());
            }
            let area = self.area;
            let inv_area = exact_reciprocal(area);
            for plane in 0..PLANES {
                let base = plane * cells;
                let v00 = div_exact(f64::from(data[base + i00]), area, inv_area);
                let v10 = div_exact(f64::from(data[base + i10]), area, inv_area);
                let v01 = div_exact(f64::from(data[base + i01]), area, inv_area);
                let v11 = div_exact(f64::from(data[base + i11]), area, inv_area);
                let across_lower = v10 - v00;
                let across_upper = v11 - v01;
                let up_left = v01 - v00;
                let up_right = v11 - v10;
                let lower = v00 + fx * across_lower;
                let upper = v01 + fx * across_upper;
                let value = lower + fy * (upper - lower);
                let dx = div_exact(
                    across_lower + fy * (across_upper - across_lower),
                    spacing_x,
                    inv_sx,
                );
                let dy = div_exact(up_left + fx * (up_right - up_left), spacing_y, inv_sy);
                all_finite &= value.is_finite() & dx.is_finite() & dy.is_finite();
                sample.values[plane] = value;
                sample.dx[plane] = dx;
                sample.dy[plane] = dy;
            }
        } else {
            let stored = self
                .pyramid
                .coarse
                .get(usize::try_from(level - 1).map_err(|_| missing())?)
                .ok_or_else(missing)?;
            if stored.len() < total_needed {
                return Err(missing());
            }
            for plane in 0..PLANES {
                let base = plane * cells;
                let v00 = stored[base + i00];
                let v10 = stored[base + i10];
                let v01 = stored[base + i01];
                let v11 = stored[base + i11];
                let across_lower = v10 - v00;
                let across_upper = v11 - v01;
                let up_left = v01 - v00;
                let up_right = v11 - v10;
                let lower = v00 + fx * across_lower;
                let upper = v01 + fx * across_upper;
                let value = lower + fy * (upper - lower);
                let dx = div_exact(
                    across_lower + fy * (across_upper - across_lower),
                    spacing_x,
                    inv_sx,
                );
                let dy = div_exact(up_left + fx * (up_right - up_left), spacing_y, inv_sy);
                all_finite &= value.is_finite() & dx.is_finite() & dy.is_finite();
                sample.values[plane] = value;
                sample.dx[plane] = dx;
                sample.dy[plane] = dy;
            }
        }
        if all_finite {
            Ok(sample)
        } else {
            Err(CoreError::NumericalInvalid {
                quantity: "sensor sample",
                detail: "interpolation produced a nonfinite value".into(),
            })
        }
    }

    /// Raw densities and derivatives at `position` for sensing scale
    /// `scale`: levels `l` and `l + 1` blended with weight `t` (§6.1).
    ///
    /// # Errors
    /// As [`PyramidView::blend`] and [`PyramidView::sample_level`].
    pub fn sample(&self, position: [f64; 2], scale: f64) -> Result<RawSample, CoreError> {
        let (level, t) = self.blend(scale)?;
        let lower = self.sample_level(level, position)?;
        if t == 0.0 {
            return Ok(lower);
        }
        let upper = self.sample_level(level + 1, position)?;
        let lerp = |a: &[f64; PLANES], b: &[f64; PLANES]| {
            let mut out = [0.0; PLANES];
            for ((slot, low), high) in out.iter_mut().zip(a).zip(b) {
                *slot = low + t * (high - low);
            }
            out
        };
        finite(RawSample {
            values: lerp(&lower.values, &upper.values),
            dx: lerp(&lower.dx, &upper.dx),
            dy: lerp(&lower.dy, &upper.dy),
        })
    }

    /// Sample a slice of queries into `out` plane-by-plane, bit-identical to
    /// calling [`PyramidView::sample`] on each query in order.
    ///
    /// Reading each of the 33 planes across a batch of organisms before moving
    /// to the next plane avoids 33-way L1D cache-set conflict misses on
    /// power-of-two grids (such as 512² where planes lie 1 MiB apart).
    ///
    /// # Errors
    /// The first error [`PyramidView::sample`] would return, in query order,
    /// or [`CoreError::LayoutMismatch`] if `out.len() != queries.len()`.
    pub fn sample_batch(
        &self,
        queries: &[SensorQuery],
        out: &mut [RawSample],
    ) -> Result<(), CoreError> {
        if queries.len() != out.len() {
            return Err(CoreError::LayoutMismatch {
                buffer: "sensor samples",
                detail: format!("{} outputs for {} queries", out.len(), queries.len()),
            });
        }
        self.sample_batch_each(queries, |qi, sample| {
            out[qi] = *sample;
            Ok(())
        })
    }

    /// Sample `queries` plane-by-plane and deliver each L1D-hot [`RawSample`]
    /// straight to `on_sample(query_index, sample)` without copying samples
    /// through an intermediate `Vec<RawSample>`.
    ///
    /// Queries may be delivered in spatially tile-sorted order within each
    /// batch; if any sample is nonfinite or `on_sample` returns an error, the
    /// affected batch is re-evaluated in ascending query order to report the
    /// canonical first error, so `on_sample` must write idempotently by query
    /// index.
    ///
    /// # Errors
    /// The first error [`PyramidView::sample`] or `on_sample` would return in
    /// ascending query order.
    pub fn sample_batch_each(
        &self,
        queries: &[SensorQuery],
        on_sample: impl FnMut(usize, &RawSample) -> Result<(), CoreError>,
    ) -> Result<(), CoreError> {
        let mut scratch = SampleBatchScratch::new();
        self.sample_batch_each_with_scratch(queries, &mut scratch, on_sample)
    }

    /// As [`PyramidView::sample_batch_each`], reusing caller-supplied
    /// [`SampleBatchScratch`] across multiple spatial query chunks on the same
    /// worker thread to avoid repeated ~60 KiB stack initialization.
    ///
    /// # Errors
    /// As [`PyramidView::sample_batch_each`].
    pub fn sample_batch_each_with_scratch(
        &self,
        queries: &[SensorQuery],
        scratch: &mut SampleBatchScratch,
        on_sample: impl FnMut(usize, &RawSample) -> Result<(), CoreError>,
    ) -> Result<(), CoreError> {
        if self.pyramid.planes != PLANES {
            return Err(CoreError::LayoutMismatch {
                buffer: "sensor pyramid",
                detail: format!(
                    "sample_batch requires {PLANES} planes, found {}; use sample_dual_batch for 34-plane fields",
                    self.pyramid.planes
                ),
            });
        }
        self.sample_batch_planes_each_with_scratch::<PLANES, RawSample>(
            queries,
            &mut scratch.0,
            |q| self.sample(q.position, q.scale),
            on_sample,
        )
    }

    #[expect(
        clippy::too_many_lines,
        reason = "plane-major batched bilinear sampler partitioned into level-0, level-0/1 blend, and coarse-level fast paths with SoA L1D staging and hoisted invariants"
    )]
    fn sample_batch_planes_each_with_scratch<const P: usize, S: SampleSlot<P>>(
        &self,
        queries: &[SensorQuery],
        scratch: &mut SampleBatchScratchInner<P, S>,
        fallback: impl Fn(&SensorQuery) -> Result<S, CoreError>,
        mut on_sample: impl FnMut(usize, &S) -> Result<(), CoreError>,
    ) -> Result<(), CoreError> {
        if queries.is_empty() {
            return Ok(());
        }
        // 512 queries partitioned across 32 (8x4) spatial tiles yields ~16
        // queries per tile — matching SUB_BATCH = 16 so every plane loop writes
        // 3 contiguous 128 B Apple Silicon cache lines (v, dx, dy) in SoA
        // layout while keeping the entire reusable scratch inside L1D.
        const BATCH: usize = SAMPLE_BATCH;
        const SUB_BATCH: usize = SAMPLE_SUB_BATCH;
        const TILES: usize = SAMPLE_TILES;

        let sort_by_tile =
            |indices: &[u16], prepared: &[PreparedQuery], use_fine: bool, sorted: &mut [u16]| {
                let mut counts = [0_u16; TILES + 1];
                if use_fine {
                    for &qi in indices {
                        counts[prepared[qi as usize].fine_tile as usize + 1] += 1;
                    }
                    for tile in 1..=TILES {
                        counts[tile] += counts[tile - 1];
                    }
                    for &qi in indices {
                        let bucket = prepared[qi as usize].fine_tile as usize;
                        let dst = counts[bucket] as usize;
                        counts[bucket] += 1;
                        sorted[dst] = qi;
                    }
                } else {
                    for &qi in indices {
                        counts[prepared[qi as usize].tile as usize + 1] += 1;
                    }
                    for tile in 1..=TILES {
                        counts[tile] += counts[tile - 1];
                    }
                    for &qi in indices {
                        let bucket = prepared[qi as usize].tile as usize;
                        let dst = counts[bucket] as usize;
                        counts[bucket] += 1;
                        sorted[dst] = qi;
                    }
                }
            };

        let field_data = self.field.as_slice();
        let level_meta = &self.pyramid.level_meta;
        let all_exact_recip = self.pyramid.all_exact_recip;
        let area = self.area;
        let inv_area = self.pyramid.inv_area;
        let meta0 = level_meta[0];
        let l0_has_data = meta0.valid
            && P.checked_mul(meta0.cells)
                .is_some_and(|need| field_data.len() >= need);
        let unit_l0 = self.pyramid.unit_l0;

        let prepare_level = |level: u32, wrapped: [f64; 2]| -> Option<(PackedCorners, u8, u8)> {
            if level > self.pyramid.levels {
                return None;
            }
            let meta = *level_meta.get(level as usize)?;
            if !meta.valid || (level == 0 && !l0_has_data) {
                return None;
            }
            let [x, y] = wrapped;
            let (column, fx) = split(div_exact(x, meta.spacing_x, meta.inv_sx) - 0.5);
            let (row, fy) = split(div_exact(y, meta.spacing_y, meta.inv_sy) - 0.5);
            let cx_u32 = u32::try_from(meta.cx).ok()?;
            let cy_u32 = u32::try_from(meta.cy).ok()?;
            let x0 = wrap_cell_index(column, cx_u32) as usize;
            let x1 = if x0 + 1 < meta.cx { x0 + 1 } else { 0 };
            let y0 = wrap_cell_index(row, cy_u32) as usize;
            let y1 = if y0 + 1 < meta.cy { y0 + 1 } else { 0 };
            if x0 >= meta.cx || x1 >= meta.cx || y0 >= meta.cy || y1 >= meta.cy {
                return None;
            }
            // 8x4 coarse spatial tile index in `0..32` for unpartitioned callers,
            // plus fine 2-row strip bucket `(y0 >> 1) & 31` when all queries in
            // a batch already share one coarse macro-tile (e.g. spatial Pass 1).
            let tx = ((x0 as u64) * 8) / (meta.cx as u64);
            let ty = ((y0 as u64) * 4) / (meta.cy as u64);
            let fine_tile = ((y0 >> 1) & (TILES - 1)) as u8;
            #[expect(
                clippy::cast_possible_truncation,
                reason = "tx in 0..8, ty in 0..4, and cells <= u32::MAX is checked in level_meta"
            )]
            Some((
                PackedCorners {
                    i00: (y0 * meta.cx + x0) as u32,
                    i10: (y0 * meta.cx + x1) as u32,
                    i01: (y1 * meta.cx + x0) as u32,
                    i11: (y1 * meta.cx + x1) as u32,
                    fx,
                    fy,
                },
                ((ty << 3) | tx) as u8,
                fine_tile,
            ))
        };

        let dummy_corners = PackedCorners {
            i00: 0,
            i10: 0,
            i01: 0,
            i11: 0,
            fx: 0.0,
            fy: 0.0,
        };
        let SampleBatchScratchInner {
            prepared,
            l0_idx,
            l0_sorted,
            l01_idx,
            l01_sorted,
            other_idx,
            other_sorted,
            sub_lo,
            sub_blend,
            soa_lo_i00,
            soa_lo_i01,
            soa_lo_fx,
            soa_lo_fy,
            soa_hi_i00,
            soa_hi_i01,
            soa_hi_fx,
            soa_hi_fy,
            soa_t,
            samples,
        } = scratch;

        for (chunk_idx, q_chunk) in queries.chunks(BATCH).enumerate() {
            let chunk_base = chunk_idx * BATCH;
            let mut n_l0 = 0_usize;
            let mut n_l01 = 0_usize;
            let mut n_other = 0_usize;
            let mut l0_maj_tile = 0_u8;
            let mut l0_maj_balance = 0_usize;
            let mut l01_maj_tile = 0_u8;
            let mut l01_maj_balance = 0_usize;
            let mut need_fallback = false;
            for (qi, (slot, query)) in prepared.iter_mut().zip(q_chunk).enumerate() {
                let Ok((level, t)) = self.blend(query.scale) else {
                    need_fallback = true;
                    break;
                };
                let Ok(wrapped) = self.pyramid.grid.wrap_position(query.position) else {
                    need_fallback = true;
                    break;
                };
                let Some((lo, tile, fine_tile)) = prepare_level(level, wrapped) else {
                    need_fallback = true;
                    break;
                };
                let (hi, hi_level) = if t == 0.0 {
                    (dummy_corners, NO_LEVEL)
                } else {
                    let Some((hi_corners, _, _)) = prepare_level(level + 1, wrapped) else {
                        need_fallback = true;
                        break;
                    };
                    #[expect(
                        clippy::cast_possible_truncation,
                        reason = "level + 1 <= self.pyramid.levels < 32 <= u8::MAX"
                    )]
                    (hi_corners, (level + 1) as u8)
                };
                #[expect(
                    clippy::cast_possible_truncation,
                    reason = "qi < BATCH (512) <= u16::MAX and level < 32 <= u8::MAX"
                )]
                let (qi_u16, lo_level) = (qi as u16, level as u8);
                if lo_level == 0 {
                    if hi_level == NO_LEVEL {
                        if l0_maj_balance == 0 {
                            l0_maj_tile = tile;
                            l0_maj_balance = 1;
                        } else if tile == l0_maj_tile {
                            l0_maj_balance += 1;
                        } else {
                            l0_maj_balance -= 1;
                        }
                        l0_idx[n_l0] = qi_u16;
                        n_l0 += 1;
                    } else {
                        if l01_maj_balance == 0 {
                            l01_maj_tile = tile;
                            l01_maj_balance = 1;
                        } else if tile == l01_maj_tile {
                            l01_maj_balance += 1;
                        } else {
                            l01_maj_balance -= 1;
                        }
                        l01_idx[n_l01] = qi_u16;
                        n_l01 += 1;
                    }
                } else {
                    other_idx[n_other] = qi_u16;
                    n_other += 1;
                }
                *slot = PreparedQuery {
                    lo,
                    hi,
                    t,
                    lo_level,
                    hi_level,
                    tile,
                    fine_tile,
                };
            }

            // Fast bucket 1: level-0-only queries grouped by 8x4 coarse tile
            // (or 2-row fine strip when already inside one macro-tile, tolerating
            // minor left/top torus wrap-around) into 16-query L1D staging
            // sub-batches. Power-of-two grids mask cell indices against
            // `cells0 - 1` (algebraically `< p0.len()`, eliding 132 bounds
            // checks/organism in safe Rust while identical for every validated
            // index `< cells0`).
            if !need_fallback && n_l0 > 0 {
                let cells0 = meta0.cells;
                let ordered = if n_l0 > SUB_BATCH {
                    sort_by_tile(
                        &l0_idx[..n_l0],
                        prepared,
                        l0_maj_balance.saturating_mul(4) >= n_l0.saturating_mul(3),
                        &mut l0_sorted[..n_l0],
                    );
                    &l0_sorted[..n_l0]
                } else {
                    &l0_idx[..n_l0]
                };
                for sub in ordered.chunks(SUB_BATCH) {
                    let n = sub.len();
                    let mut finite_acc = [0.0_f64; 4];
                    let mut used_interior_unit = false;
                    if unit_l0 && cells0 >= 2 {
                        let mut all_interior = true;
                        for (j, &qi) in sub.iter().enumerate() {
                            let lo = prepared[qi as usize].lo;
                            soa_lo_i00[j] = lo.i00;
                            soa_lo_i01[j] = lo.i01;
                            soa_lo_fx[j] = lo.fx;
                            soa_lo_fy[j] = lo.fy;
                            all_interior &= (lo.i10 == lo.i00.wrapping_add(1))
                                & (lo.i11 == lo.i01.wrapping_add(1));
                        }
                        if all_interior {
                            finite_acc = sample_l0_interior_unit::<P, S>(
                                field_data, cells0, soa_lo_i00, soa_lo_i01, soa_lo_fx, soa_lo_fy,
                                n, samples,
                            );
                            used_interior_unit = true;
                        }
                    }
                    if !used_interior_unit {
                        for (j, &qi) in sub.iter().enumerate() {
                            sub_lo[j] = prepared[qi as usize].lo;
                        }
                    }
                    if used_interior_unit {
                        // Already sampled via `sample_l0_interior_unit`.
                    } else if unit_l0 {
                        if cells0.is_power_of_two() {
                            for plane in 0..P {
                                let plane_slice = &field_data[plane * cells0..(plane + 1) * cells0];
                                let plane_len = plane_slice.len();
                                if plane_len.is_power_of_two() {
                                    let mask = plane_len - 1;
                                    let (p_quads, p_rem) = sub_lo[..n].as_chunks::<4>();
                                    let (s_quads, s_rem) = samples[..n].as_chunks_mut::<4>();
                                    for ([p0, p1, p2, p3], [s0, s1, s2, s3]) in
                                        p_quads.iter().zip(s_quads.iter_mut())
                                    {
                                        let (v, dx, dy) = bilinear_raw_4(
                                            [
                                                f64::from(plane_slice[(p0.i00 as usize) & mask]),
                                                f64::from(plane_slice[(p1.i00 as usize) & mask]),
                                                f64::from(plane_slice[(p2.i00 as usize) & mask]),
                                                f64::from(plane_slice[(p3.i00 as usize) & mask]),
                                            ],
                                            [
                                                f64::from(plane_slice[(p0.i10 as usize) & mask]),
                                                f64::from(plane_slice[(p1.i10 as usize) & mask]),
                                                f64::from(plane_slice[(p2.i10 as usize) & mask]),
                                                f64::from(plane_slice[(p3.i10 as usize) & mask]),
                                            ],
                                            [
                                                f64::from(plane_slice[(p0.i01 as usize) & mask]),
                                                f64::from(plane_slice[(p1.i01 as usize) & mask]),
                                                f64::from(plane_slice[(p2.i01 as usize) & mask]),
                                                f64::from(plane_slice[(p3.i01 as usize) & mask]),
                                            ],
                                            [
                                                f64::from(plane_slice[(p0.i11 as usize) & mask]),
                                                f64::from(plane_slice[(p1.i11 as usize) & mask]),
                                                f64::from(plane_slice[(p2.i11 as usize) & mask]),
                                                f64::from(plane_slice[(p3.i11 as usize) & mask]),
                                            ],
                                            [p0.fx, p1.fx, p2.fx, p3.fx],
                                            [p0.fy, p1.fy, p2.fy, p3.fy],
                                        );
                                        for k in 0..4 {
                                            finite_acc[k] += (v[k] + dx[k]) + dy[k];
                                        }
                                        s0.write_plane(plane, v[0], dx[0], dy[0]);
                                        s1.write_plane(plane, v[1], dx[1], dy[1]);
                                        s2.write_plane(plane, v[2], dx[2], dy[2]);
                                        s3.write_plane(plane, v[3], dx[3], dy[3]);
                                    }
                                    for (p, slot) in p_rem.iter().zip(s_rem.iter_mut()) {
                                        let (value, dx, dy) = bilinear_raw(
                                            f64::from(plane_slice[(p.i00 as usize) & mask]),
                                            f64::from(plane_slice[(p.i10 as usize) & mask]),
                                            f64::from(plane_slice[(p.i01 as usize) & mask]),
                                            f64::from(plane_slice[(p.i11 as usize) & mask]),
                                            p.fx,
                                            p.fy,
                                        );
                                        finite_acc[0] += (value + dx) + dy;
                                        slot.write_plane(plane, value, dx, dy);
                                    }
                                }
                            }
                        } else {
                            sample_l0_non_pow2_unit::<P, S>(
                                field_data,
                                cells0,
                                &sub_lo[..n],
                                &mut samples[..n],
                                &mut finite_acc,
                            );
                        }
                    } else if let (Some(ra), Some(rx), Some(ry)) =
                        (inv_area, meta0.inv_sx, meta0.inv_sy)
                    {
                        if cells0.is_power_of_two() {
                            for plane in 0..P {
                                let plane_slice = &field_data[plane * cells0..(plane + 1) * cells0];
                                let plane_len = plane_slice.len();
                                if plane_len.is_power_of_two() {
                                    let mask = plane_len - 1;
                                    let (p_quads, p_rem) = sub_lo[..n].as_chunks::<4>();
                                    let (s_quads, s_rem) = samples[..n].as_chunks_mut::<4>();
                                    for ([p0, p1, p2, p3], [s0, s1, s2, s3]) in
                                        p_quads.iter().zip(s_quads.iter_mut())
                                    {
                                        let (v, dx_num, dy_num) = bilinear_raw_4(
                                            [
                                                f64::from(plane_slice[(p0.i00 as usize) & mask])
                                                    * ra,
                                                f64::from(plane_slice[(p1.i00 as usize) & mask])
                                                    * ra,
                                                f64::from(plane_slice[(p2.i00 as usize) & mask])
                                                    * ra,
                                                f64::from(plane_slice[(p3.i00 as usize) & mask])
                                                    * ra,
                                            ],
                                            [
                                                f64::from(plane_slice[(p0.i10 as usize) & mask])
                                                    * ra,
                                                f64::from(plane_slice[(p1.i10 as usize) & mask])
                                                    * ra,
                                                f64::from(plane_slice[(p2.i10 as usize) & mask])
                                                    * ra,
                                                f64::from(plane_slice[(p3.i10 as usize) & mask])
                                                    * ra,
                                            ],
                                            [
                                                f64::from(plane_slice[(p0.i01 as usize) & mask])
                                                    * ra,
                                                f64::from(plane_slice[(p1.i01 as usize) & mask])
                                                    * ra,
                                                f64::from(plane_slice[(p2.i01 as usize) & mask])
                                                    * ra,
                                                f64::from(plane_slice[(p3.i01 as usize) & mask])
                                                    * ra,
                                            ],
                                            [
                                                f64::from(plane_slice[(p0.i11 as usize) & mask])
                                                    * ra,
                                                f64::from(plane_slice[(p1.i11 as usize) & mask])
                                                    * ra,
                                                f64::from(plane_slice[(p2.i11 as usize) & mask])
                                                    * ra,
                                                f64::from(plane_slice[(p3.i11 as usize) & mask])
                                                    * ra,
                                            ],
                                            [p0.fx, p1.fx, p2.fx, p3.fx],
                                            [p0.fy, p1.fy, p2.fy, p3.fy],
                                        );
                                        let dx = [
                                            dx_num[0] * rx,
                                            dx_num[1] * rx,
                                            dx_num[2] * rx,
                                            dx_num[3] * rx,
                                        ];
                                        let dy = [
                                            dy_num[0] * ry,
                                            dy_num[1] * ry,
                                            dy_num[2] * ry,
                                            dy_num[3] * ry,
                                        ];
                                        for k in 0..4 {
                                            finite_acc[k] += (v[k] + dx[k]) + dy[k];
                                        }
                                        s0.write_plane(plane, v[0], dx[0], dy[0]);
                                        s1.write_plane(plane, v[1], dx[1], dy[1]);
                                        s2.write_plane(plane, v[2], dx[2], dy[2]);
                                        s3.write_plane(plane, v[3], dx[3], dy[3]);
                                    }
                                    for (p, slot) in p_rem.iter().zip(s_rem.iter_mut()) {
                                        let (value, dx_num, dy_num) = bilinear_raw(
                                            f64::from(plane_slice[(p.i00 as usize) & mask]) * ra,
                                            f64::from(plane_slice[(p.i10 as usize) & mask]) * ra,
                                            f64::from(plane_slice[(p.i01 as usize) & mask]) * ra,
                                            f64::from(plane_slice[(p.i11 as usize) & mask]) * ra,
                                            p.fx,
                                            p.fy,
                                        );
                                        let dx = dx_num * rx;
                                        let dy = dy_num * ry;
                                        finite_acc[0] += (value + dx) + dy;
                                        slot.write_plane(plane, value, dx, dy);
                                    }
                                }
                            }
                        } else {
                            sample_l0_non_pow2_scaled::<P, S>(
                                field_data,
                                cells0,
                                [ra, rx, ry],
                                &sub_lo[..n],
                                &mut samples[..n],
                                &mut finite_acc,
                            );
                        }
                    } else {
                        let sx = meta0.spacing_x;
                        let sy = meta0.spacing_y;
                        for plane in 0..P {
                            let plane_slice = &field_data[plane * cells0..(plane + 1) * cells0];
                            for (p, slot) in sub_lo[..n].iter().zip(&mut samples[..n]) {
                                let (value, dx_num, dy_num) = bilinear_raw(
                                    f64::from(plane_slice[p.i00 as usize]) / area,
                                    f64::from(plane_slice[p.i10 as usize]) / area,
                                    f64::from(plane_slice[p.i01 as usize]) / area,
                                    f64::from(plane_slice[p.i11 as usize]) / area,
                                    p.fx,
                                    p.fy,
                                );
                                let dx = dx_num / sx;
                                let dy = dy_num / sy;
                                finite_acc[0] += (value + dx) + dy;
                                slot.write_plane(plane, value, dx, dy);
                            }
                        }
                    }
                    let finite_sum =
                        (finite_acc[0] + finite_acc[1]) + (finite_acc[2] + finite_acc[3]);
                    if (finite_sum.to_bits() & 0x7fff_ffff_ffff_ffff) >= f64::INFINITY.to_bits() {
                        need_fallback = true;
                        break;
                    }
                    for (slot, &qi) in samples[..n].iter().zip(sub) {
                        if on_sample(chunk_base + qi as usize, slot).is_err() {
                            need_fallback = true;
                            break;
                        }
                    }
                    if need_fallback {
                        break;
                    }
                }
            }

            // Fast bucket 2: level-0 / level-1 blended queries (the dominant
            // mutated-scale case) with tile-sorted (or 2-row fine-strip) 16-query
            // L1D sub-batches and power-of-two masked indexing on both planes.
            if !need_fallback
                && n_l01 > 0
                && let Some(coarse1) = self.pyramid.coarse.first()
            {
                let cells0 = meta0.cells;
                let meta1 = level_meta[1];
                let cells1 = meta1.cells;
                let pow2_both = cells0.is_power_of_two() && cells1.is_power_of_two();
                let mask0 = cells0.saturating_sub(1);
                let mask1 = cells1.saturating_sub(1);
                let ordered = if n_l01 > SUB_BATCH {
                    sort_by_tile(
                        &l01_idx[..n_l01],
                        prepared,
                        l01_maj_balance.saturating_mul(4) >= n_l01.saturating_mul(3),
                        &mut l01_sorted[..n_l01],
                    );
                    &l01_sorted[..n_l01]
                } else {
                    &l01_idx[..n_l01]
                };
                for sub in ordered.chunks(SUB_BATCH) {
                    let n = sub.len();
                    let mut all_interior = true;
                    for (j, &qi) in sub.iter().enumerate() {
                        let pq = &prepared[qi as usize];
                        sub_blend[j] = PackedBlend {
                            lo: pq.lo,
                            hi: pq.hi,
                            t: pq.t,
                        };
                        soa_lo_i00[j] = pq.lo.i00;
                        soa_lo_i01[j] = pq.lo.i01;
                        soa_lo_fx[j] = pq.lo.fx;
                        soa_lo_fy[j] = pq.lo.fy;
                        soa_hi_i00[j] = pq.hi.i00;
                        soa_hi_i01[j] = pq.hi.i01;
                        soa_hi_fx[j] = pq.hi.fx;
                        soa_hi_fy[j] = pq.hi.fy;
                        soa_t[j] = pq.t;
                        all_interior &= (pq.lo.i10 == pq.lo.i00.wrapping_add(1))
                            & (pq.lo.i11 == pq.lo.i01.wrapping_add(1))
                            & (pq.hi.i10 == pq.hi.i00.wrapping_add(1))
                            & (pq.hi.i11 == pq.hi.i01.wrapping_add(1));
                    }
                    let mut finite_acc = [0.0_f64; 4];
                    if unit_l0 && let (Some(rx1), Some(ry1)) = (meta1.inv_sx, meta1.inv_sy) {
                        if all_interior && cells0 >= 2 && cells1 >= 2 {
                            finite_acc = sample_l01_interior_unit::<P, S>(
                                field_data, cells0, coarse1, cells1, rx1, ry1, soa_lo_i00,
                                soa_lo_i01, soa_lo_fx, soa_lo_fy, soa_hi_i00, soa_hi_i01,
                                soa_hi_fx, soa_hi_fy, soa_t, n, samples,
                            );
                        } else if pow2_both {
                            for plane in 0..P {
                                let p0 = &field_data[plane * cells0..(plane + 1) * cells0];
                                let p1 = &coarse1[plane * cells1..(plane + 1) * cells1];
                                let len0 = p0.len();
                                let len1 = p1.len();
                                if len0.is_power_of_two() && len1.is_power_of_two() {
                                    let m0 = len0 - 1;
                                    let m1 = len1 - 1;
                                    let (b_quads, b_rem) = sub_blend[..n].as_chunks::<4>();
                                    let (s_quads, s_rem) = samples[..n].as_chunks_mut::<4>();
                                    for ([pb0, pb1, pb2, pb3], [s0, s1, s2, s3]) in
                                        b_quads.iter().zip(s_quads.iter_mut())
                                    {
                                        let (lv, ldx, ldy) = bilinear_raw_4(
                                            [
                                                f64::from(p0[(pb0.lo.i00 as usize) & m0]),
                                                f64::from(p0[(pb1.lo.i00 as usize) & m0]),
                                                f64::from(p0[(pb2.lo.i00 as usize) & m0]),
                                                f64::from(p0[(pb3.lo.i00 as usize) & m0]),
                                            ],
                                            [
                                                f64::from(p0[(pb0.lo.i10 as usize) & m0]),
                                                f64::from(p0[(pb1.lo.i10 as usize) & m0]),
                                                f64::from(p0[(pb2.lo.i10 as usize) & m0]),
                                                f64::from(p0[(pb3.lo.i10 as usize) & m0]),
                                            ],
                                            [
                                                f64::from(p0[(pb0.lo.i01 as usize) & m0]),
                                                f64::from(p0[(pb1.lo.i01 as usize) & m0]),
                                                f64::from(p0[(pb2.lo.i01 as usize) & m0]),
                                                f64::from(p0[(pb3.lo.i01 as usize) & m0]),
                                            ],
                                            [
                                                f64::from(p0[(pb0.lo.i11 as usize) & m0]),
                                                f64::from(p0[(pb1.lo.i11 as usize) & m0]),
                                                f64::from(p0[(pb2.lo.i11 as usize) & m0]),
                                                f64::from(p0[(pb3.lo.i11 as usize) & m0]),
                                            ],
                                            [pb0.lo.fx, pb1.lo.fx, pb2.lo.fx, pb3.lo.fx],
                                            [pb0.lo.fy, pb1.lo.fy, pb2.lo.fy, pb3.lo.fy],
                                        );
                                        let (hv, hdx_num, hdy_num) = bilinear_raw_4(
                                            [
                                                p1[(pb0.hi.i00 as usize) & m1],
                                                p1[(pb1.hi.i00 as usize) & m1],
                                                p1[(pb2.hi.i00 as usize) & m1],
                                                p1[(pb3.hi.i00 as usize) & m1],
                                            ],
                                            [
                                                p1[(pb0.hi.i10 as usize) & m1],
                                                p1[(pb1.hi.i10 as usize) & m1],
                                                p1[(pb2.hi.i10 as usize) & m1],
                                                p1[(pb3.hi.i10 as usize) & m1],
                                            ],
                                            [
                                                p1[(pb0.hi.i01 as usize) & m1],
                                                p1[(pb1.hi.i01 as usize) & m1],
                                                p1[(pb2.hi.i01 as usize) & m1],
                                                p1[(pb3.hi.i01 as usize) & m1],
                                            ],
                                            [
                                                p1[(pb0.hi.i11 as usize) & m1],
                                                p1[(pb1.hi.i11 as usize) & m1],
                                                p1[(pb2.hi.i11 as usize) & m1],
                                                p1[(pb3.hi.i11 as usize) & m1],
                                            ],
                                            [pb0.hi.fx, pb1.hi.fx, pb2.hi.fx, pb3.hi.fx],
                                            [pb0.hi.fy, pb1.hi.fy, pb2.hi.fy, pb3.hi.fy],
                                        );
                                        let t = [pb0.t, pb1.t, pb2.t, pb3.t];
                                        let mut v = [0.0_f64; 4];
                                        let mut dx = [0.0_f64; 4];
                                        let mut dy = [0.0_f64; 4];
                                        for k in 0..4 {
                                            let hdx = hdx_num[k] * rx1;
                                            let hdy = hdy_num[k] * ry1;
                                            v[k] = lv[k] + t[k] * (hv[k] - lv[k]);
                                            dx[k] = ldx[k] + t[k] * (hdx - ldx[k]);
                                            dy[k] = ldy[k] + t[k] * (hdy - ldy[k]);
                                            finite_acc[k] += (v[k] + dx[k]) + dy[k];
                                        }
                                        s0.write_plane(plane, v[0], dx[0], dy[0]);
                                        s1.write_plane(plane, v[1], dx[1], dy[1]);
                                        s2.write_plane(plane, v[2], dx[2], dy[2]);
                                        s3.write_plane(plane, v[3], dx[3], dy[3]);
                                    }
                                    for (pb, slot) in b_rem.iter().zip(s_rem.iter_mut()) {
                                        let lo = &pb.lo;
                                        let hi = &pb.hi;
                                        let (lv, ldx, ldy) = bilinear_raw(
                                            f64::from(p0[(lo.i00 as usize) & m0]),
                                            f64::from(p0[(lo.i10 as usize) & m0]),
                                            f64::from(p0[(lo.i01 as usize) & m0]),
                                            f64::from(p0[(lo.i11 as usize) & m0]),
                                            lo.fx,
                                            lo.fy,
                                        );
                                        let (hv, hdx_num, hdy_num) = bilinear_raw(
                                            p1[(hi.i00 as usize) & m1],
                                            p1[(hi.i10 as usize) & m1],
                                            p1[(hi.i01 as usize) & m1],
                                            p1[(hi.i11 as usize) & m1],
                                            hi.fx,
                                            hi.fy,
                                        );
                                        let hdx = hdx_num * rx1;
                                        let hdy = hdy_num * ry1;
                                        let t = pb.t;
                                        let v = lv + t * (hv - lv);
                                        let dx = ldx + t * (hdx - ldx);
                                        let dy = ldy + t * (hdy - ldy);
                                        finite_acc[0] += (v + dx) + dy;
                                        slot.write_plane(plane, v, dx, dy);
                                    }
                                }
                            }
                        } else {
                            sample_l01_non_pow2_unit::<P, S>(
                                field_data,
                                coarse1,
                                [cells0, cells1],
                                [rx1, ry1],
                                &sub_blend[..n],
                                &mut samples[..n],
                                &mut finite_acc,
                            );
                        }
                    } else if let (Some(ra), Some(rx0), Some(ry0), Some(rx1), Some(ry1)) = (
                        inv_area,
                        meta0.inv_sx,
                        meta0.inv_sy,
                        meta1.inv_sx,
                        meta1.inv_sy,
                    ) {
                        if pow2_both {
                            for plane in 0..P {
                                let p0 = &field_data[plane * cells0..(plane + 1) * cells0];
                                let p1 = &coarse1[plane * cells1..(plane + 1) * cells1];
                                if p0.len() > mask0 && p1.len() > mask1 {
                                    for (pb, slot) in sub_blend[..n].iter().zip(&mut samples[..n]) {
                                        let lo = &pb.lo;
                                        let hi = &pb.hi;
                                        let (lv, ldx_num, ldy_num) = bilinear_raw(
                                            f64::from(p0[(lo.i00 as usize) & mask0]) * ra,
                                            f64::from(p0[(lo.i10 as usize) & mask0]) * ra,
                                            f64::from(p0[(lo.i01 as usize) & mask0]) * ra,
                                            f64::from(p0[(lo.i11 as usize) & mask0]) * ra,
                                            lo.fx,
                                            lo.fy,
                                        );
                                        let ldx = ldx_num * rx0;
                                        let ldy = ldy_num * ry0;
                                        let (hv, hdx_num, hdy_num) = bilinear_raw(
                                            p1[(hi.i00 as usize) & mask1],
                                            p1[(hi.i10 as usize) & mask1],
                                            p1[(hi.i01 as usize) & mask1],
                                            p1[(hi.i11 as usize) & mask1],
                                            hi.fx,
                                            hi.fy,
                                        );
                                        let hdx = hdx_num * rx1;
                                        let hdy = hdy_num * ry1;
                                        let t = pb.t;
                                        let v = lv + t * (hv - lv);
                                        let dx = ldx + t * (hdx - ldx);
                                        let dy = ldy + t * (hdy - ldy);
                                        finite_acc[0] += (v + dx) + dy;
                                        slot.write_plane(plane, v, dx, dy);
                                    }
                                }
                            }
                        } else {
                            sample_l01_non_pow2_scaled::<P, S>(
                                field_data,
                                coarse1,
                                [cells0, cells1],
                                [ra, rx0, ry0, rx1, ry1],
                                &sub_blend[..n],
                                &mut samples[..n],
                                &mut finite_acc,
                            );
                        }
                    } else {
                        let (sx0, sy0) = (meta0.spacing_x, meta0.spacing_y);
                        let (sx1, sy1) = (meta1.spacing_x, meta1.spacing_y);
                        for plane in 0..P {
                            let p0 = &field_data[plane * cells0..(plane + 1) * cells0];
                            let p1 = &coarse1[plane * cells1..(plane + 1) * cells1];
                            for (pb, slot) in sub_blend[..n].iter().zip(&mut samples[..n]) {
                                let lo = &pb.lo;
                                let hi = &pb.hi;
                                let (lv, ldx_num, ldy_num) = bilinear_raw(
                                    div_exact(f64::from(p0[lo.i00 as usize]), area, inv_area),
                                    div_exact(f64::from(p0[lo.i10 as usize]), area, inv_area),
                                    div_exact(f64::from(p0[lo.i01 as usize]), area, inv_area),
                                    div_exact(f64::from(p0[lo.i11 as usize]), area, inv_area),
                                    lo.fx,
                                    lo.fy,
                                );
                                let ldx = div_exact(ldx_num, sx0, meta0.inv_sx);
                                let ldy = div_exact(ldy_num, sy0, meta0.inv_sy);
                                let (hv, hdx_num, hdy_num) = bilinear_raw(
                                    p1[hi.i00 as usize],
                                    p1[hi.i10 as usize],
                                    p1[hi.i01 as usize],
                                    p1[hi.i11 as usize],
                                    hi.fx,
                                    hi.fy,
                                );
                                let hdx = div_exact(hdx_num, sx1, meta1.inv_sx);
                                let hdy = div_exact(hdy_num, sy1, meta1.inv_sy);
                                let t = pb.t;
                                let v = lv + t * (hv - lv);
                                let dx = ldx + t * (hdx - ldx);
                                let dy = ldy + t * (hdy - ldy);
                                finite_acc[0] += (v + dx) + dy;
                                slot.write_plane(plane, v, dx, dy);
                            }
                        }
                    }
                    let finite_sum =
                        (finite_acc[0] + finite_acc[1]) + (finite_acc[2] + finite_acc[3]);
                    if (finite_sum.to_bits() & 0x7fff_ffff_ffff_ffff) >= f64::INFINITY.to_bits() {
                        need_fallback = true;
                        break;
                    }
                    for (slot, &qi) in samples[..n].iter().zip(sub) {
                        if on_sample(chunk_base + qi as usize, slot).is_err() {
                            need_fallback = true;
                            break;
                        }
                    }
                    if need_fallback {
                        break;
                    }
                }
            }

            // Bucket 3: coarse-level queries (`lo_level >= 1`), tile-sorted and
            // evaluated plane-outer across 16-query L1D staging sub-batches.
            if !need_fallback && n_other > 0 {
                let dummy_coarse_level = PackedCoarseLevel {
                    corners: dummy_corners,
                    data: &[],
                    cells: 0,
                    spacing_x: 1.0,
                    spacing_y: 1.0,
                    inv_sx: None,
                    inv_sy: None,
                };
                let mut sub_coarse = [PackedCoarse {
                    lo: dummy_coarse_level,
                    hi: None,
                    t: 0.0,
                }; SUB_BATCH];
                let pack_coarse = |level: u8, corners: PackedCorners| -> PackedCoarseLevel<'_> {
                    let meta = level_meta[level as usize];
                    PackedCoarseLevel {
                        corners,
                        data: &self.pyramid.coarse[(level - 1) as usize],
                        cells: meta.cells,
                        spacing_x: meta.spacing_x,
                        spacing_y: meta.spacing_y,
                        inv_sx: meta.inv_sx,
                        inv_sy: meta.inv_sy,
                    }
                };
                let indices = if n_other > 8 {
                    sort_by_tile(
                        &other_idx[..n_other],
                        prepared,
                        false,
                        &mut other_sorted[..n_other],
                    );
                    &other_sorted[..n_other]
                } else {
                    &other_idx[..n_other]
                };
                for sub in indices.chunks(SUB_BATCH) {
                    let n = sub.len();
                    for (dst, &qi) in sub_coarse[..n].iter_mut().zip(sub) {
                        let pq = &prepared[qi as usize];
                        *dst = PackedCoarse {
                            lo: pack_coarse(pq.lo_level, pq.lo),
                            hi: (pq.hi_level != NO_LEVEL).then(|| pack_coarse(pq.hi_level, pq.hi)),
                            t: pq.t,
                        };
                    }
                    let mut finite_acc = [0.0_f64; 4];
                    if all_exact_recip && !meta0.cells.is_power_of_two() {
                        sample_coarse_non_pow2::<P, S>(
                            &sub_coarse[..n],
                            &mut samples[..n],
                            &mut finite_acc,
                        );
                    } else if all_exact_recip {
                        for plane in 0..P {
                            for (pc, slot) in sub_coarse[..n].iter().zip(&mut samples[..n]) {
                                let lo = &pc.lo;
                                let c = &lo.corners;
                                let lb = plane * lo.cells;
                                let (lv, ldx_num, ldy_num) = bilinear_raw(
                                    lo.data[lb + c.i00 as usize],
                                    lo.data[lb + c.i10 as usize],
                                    lo.data[lb + c.i01 as usize],
                                    lo.data[lb + c.i11 as usize],
                                    c.fx,
                                    c.fy,
                                );
                                let ldx = ldx_num * lo.inv_sx.unwrap_or(1.0);
                                let ldy = ldy_num * lo.inv_sy.unwrap_or(1.0);
                                if let Some(hi) = &pc.hi {
                                    let hc = &hi.corners;
                                    let hb = plane * hi.cells;
                                    let (hv, hdx_num, hdy_num) = bilinear_raw(
                                        hi.data[hb + hc.i00 as usize],
                                        hi.data[hb + hc.i10 as usize],
                                        hi.data[hb + hc.i01 as usize],
                                        hi.data[hb + hc.i11 as usize],
                                        hc.fx,
                                        hc.fy,
                                    );
                                    let hdx = hdx_num * hi.inv_sx.unwrap_or(1.0);
                                    let hdy = hdy_num * hi.inv_sy.unwrap_or(1.0);
                                    let t = pc.t;
                                    let v = lv + t * (hv - lv);
                                    let dx = ldx + t * (hdx - ldx);
                                    let dy = ldy + t * (hdy - ldy);
                                    finite_acc[0] += (v + dx) + dy;
                                    slot.write_plane(plane, v, dx, dy);
                                } else {
                                    finite_acc[0] += (lv + ldx) + ldy;
                                    slot.write_plane(plane, lv, ldx, ldy);
                                }
                            }
                        }
                    } else {
                        for plane in 0..P {
                            for (pc, slot) in sub_coarse[..n].iter().zip(&mut samples[..n]) {
                                let lo = &pc.lo;
                                let c = &lo.corners;
                                let lb = plane * lo.cells;
                                let (lv, ldx_num, ldy_num) = bilinear_raw(
                                    lo.data[lb + c.i00 as usize],
                                    lo.data[lb + c.i10 as usize],
                                    lo.data[lb + c.i01 as usize],
                                    lo.data[lb + c.i11 as usize],
                                    c.fx,
                                    c.fy,
                                );
                                let ldx = div_exact(ldx_num, lo.spacing_x, lo.inv_sx);
                                let ldy = div_exact(ldy_num, lo.spacing_y, lo.inv_sy);
                                if let Some(hi) = &pc.hi {
                                    let hc = &hi.corners;
                                    let hb = plane * hi.cells;
                                    let (hv, hdx_num, hdy_num) = bilinear_raw(
                                        hi.data[hb + hc.i00 as usize],
                                        hi.data[hb + hc.i10 as usize],
                                        hi.data[hb + hc.i01 as usize],
                                        hi.data[hb + hc.i11 as usize],
                                        hc.fx,
                                        hc.fy,
                                    );
                                    let hdx = div_exact(hdx_num, hi.spacing_x, hi.inv_sx);
                                    let hdy = div_exact(hdy_num, hi.spacing_y, hi.inv_sy);
                                    let t = pc.t;
                                    let v = lv + t * (hv - lv);
                                    let dx = ldx + t * (hdx - ldx);
                                    let dy = ldy + t * (hdy - ldy);
                                    finite_acc[0] += (v + dx) + dy;
                                    slot.write_plane(plane, v, dx, dy);
                                } else {
                                    finite_acc[0] += (lv + ldx) + ldy;
                                    slot.write_plane(plane, lv, ldx, ldy);
                                }
                            }
                        }
                    }
                    let finite_sum =
                        (finite_acc[0] + finite_acc[1]) + (finite_acc[2] + finite_acc[3]);
                    if (finite_sum.to_bits() & 0x7fff_ffff_ffff_ffff) >= f64::INFINITY.to_bits() {
                        need_fallback = true;
                        break;
                    }
                    for (slot, &qi) in samples[..n].iter().zip(sub) {
                        if on_sample(chunk_base + qi as usize, slot).is_err() {
                            need_fallback = true;
                            break;
                        }
                    }
                    if need_fallback {
                        break;
                    }
                }
            }

            if need_fallback {
                for (offset, query) in q_chunk.iter().enumerate() {
                    let sample = fallback(query)?;
                    on_sample(chunk_base + offset, &sample)?;
                }
            }
        }
        Ok(())
    }

    /// Raw densities and derivatives of all 34 planes of `level` at `position`
    /// on a dual-carrier pyramid (`V2-15`).
    ///
    /// # Errors
    /// [`CoreError::LayoutMismatch`] if this pyramid does not hold 34 planes,
    /// or as [`PyramidView::sample_level`].
    pub fn sample_dual_level(
        &self,
        level: u32,
        position: [f64; 2],
    ) -> Result<DualRawSample, CoreError> {
        if self.pyramid.planes != MAX_PLANES {
            return Err(CoreError::LayoutMismatch {
                buffer: "sensor pyramid",
                detail: format!(
                    "sample_dual requires {MAX_PLANES} planes, found {}",
                    self.pyramid.planes
                ),
            });
        }
        let Corners {
            geometry,
            columns: [x0, x1],
            rows: [y0, y1],
            fx,
            fy,
        } = self.pyramid.corners(level, position)?;
        let mut sample = DualRawSample {
            values: [0.0; MAX_PLANES],
            dx: [0.0; MAX_PLANES],
            dy: [0.0; MAX_PLANES],
        };
        let missing = || CoreError::LayoutMismatch {
            buffer: "sensor pyramid",
            detail: format!("level {level} is missing a corner cell"),
        };
        let cx = usize::try_from(geometry.cells_x).map_err(|_| missing())?;
        let cy = usize::try_from(geometry.cells_y).map_err(|_| missing())?;
        let cells = cx.checked_mul(cy).ok_or_else(missing)?;
        let (x0, x1, y0, y1) = (x0 as usize, x1 as usize, y0 as usize, y1 as usize);
        if x0 >= cx || x1 >= cx || y0 >= cy || y1 >= cy {
            return Err(missing());
        }
        let i00 = y0 * cx + x0;
        let i10 = y0 * cx + x1;
        let i01 = y1 * cx + x0;
        let i11 = y1 * cx + x1;
        let total_needed = MAX_PLANES.checked_mul(cells).ok_or_else(missing)?;
        let spacing_x = geometry.spacing_x;
        let spacing_y = geometry.spacing_y;
        let inv_sx = exact_reciprocal(spacing_x);
        let inv_sy = exact_reciprocal(spacing_y);
        let mut all_finite = true;

        if level == 0 {
            let data = self.field.as_slice();
            if data.len() < total_needed {
                return Err(missing());
            }
            let area = self.area;
            let inv_area = exact_reciprocal(area);
            for plane in 0..MAX_PLANES {
                let base = plane * cells;
                let v00 = div_exact(f64::from(data[base + i00]), area, inv_area);
                let v10 = div_exact(f64::from(data[base + i10]), area, inv_area);
                let v01 = div_exact(f64::from(data[base + i01]), area, inv_area);
                let v11 = div_exact(f64::from(data[base + i11]), area, inv_area);
                let across_lower = v10 - v00;
                let across_upper = v11 - v01;
                let up_left = v01 - v00;
                let up_right = v11 - v10;
                let lower = v00 + fx * across_lower;
                let upper = v01 + fx * across_upper;
                let value = lower + fy * (upper - lower);
                let dx = div_exact(
                    across_lower + fy * (across_upper - across_lower),
                    spacing_x,
                    inv_sx,
                );
                let dy = div_exact(up_left + fx * (up_right - up_left), spacing_y, inv_sy);
                all_finite &= value.is_finite() & dx.is_finite() & dy.is_finite();
                sample.values[plane] = value;
                sample.dx[plane] = dx;
                sample.dy[plane] = dy;
            }
        } else {
            let stored = self
                .pyramid
                .coarse
                .get(usize::try_from(level - 1).map_err(|_| missing())?)
                .ok_or_else(missing)?;
            if stored.len() < total_needed {
                return Err(missing());
            }
            for plane in 0..MAX_PLANES {
                let base = plane * cells;
                let v00 = stored[base + i00];
                let v10 = stored[base + i10];
                let v01 = stored[base + i01];
                let v11 = stored[base + i11];
                let across_lower = v10 - v00;
                let across_upper = v11 - v01;
                let up_left = v01 - v00;
                let up_right = v11 - v10;
                let lower = v00 + fx * across_lower;
                let upper = v01 + fx * across_upper;
                let value = lower + fy * (upper - lower);
                let dx = div_exact(
                    across_lower + fy * (across_upper - across_lower),
                    spacing_x,
                    inv_sx,
                );
                let dy = div_exact(up_left + fx * (up_right - up_left), spacing_y, inv_sy);
                all_finite &= value.is_finite() & dx.is_finite() & dy.is_finite();
                sample.values[plane] = value;
                sample.dx[plane] = dx;
                sample.dy[plane] = dy;
            }
        }
        if all_finite {
            Ok(sample)
        } else {
            Err(CoreError::NumericalInvalid {
                quantity: "sensor sample",
                detail: "interpolation produced a nonfinite value".into(),
            })
        }
    }

    /// Raw blended densities and derivatives of all 34 planes at `position`
    /// for sensing scale `scale` on a dual-carrier pyramid (`V2-15`).
    ///
    /// # Errors
    /// As [`PyramidView::blend`] and [`PyramidView::sample_dual_level`].
    pub fn sample_dual(&self, position: [f64; 2], scale: f64) -> Result<DualRawSample, CoreError> {
        let (level, t) = self.blend(scale)?;
        let lower = self.sample_dual_level(level, position)?;
        if t == 0.0 {
            return Ok(lower);
        }
        let upper = self.sample_dual_level(level + 1, position)?;
        let lerp = |a: &[f64; MAX_PLANES], b: &[f64; MAX_PLANES]| {
            let mut out = [0.0; MAX_PLANES];
            for ((slot, low), high) in out.iter_mut().zip(a).zip(b) {
                *slot = low + t * (high - low);
            }
            out
        };
        finite_dual(DualRawSample {
            values: lerp(&lower.values, &upper.values),
            dx: lerp(&lower.dx, &upper.dx),
            dy: lerp(&lower.dy, &upper.dy),
        })
    }

    /// Sample a batch of queries into `out` on a 34-plane dual-carrier pyramid
    /// (`V2-15`), bit-identical to [`PyramidView::sample_dual`] per query.
    ///
    /// # Errors
    /// [`CoreError::LayoutMismatch`] if `out.len() != queries.len()`, or as
    /// [`PyramidView::sample_dual`].
    pub fn sample_dual_batch(
        &self,
        queries: &[SensorQuery],
        out: &mut [DualRawSample],
    ) -> Result<(), CoreError> {
        if queries.len() != out.len() {
            return Err(CoreError::LayoutMismatch {
                buffer: "sensor samples",
                detail: format!("{} outputs for {} queries", out.len(), queries.len()),
            });
        }
        self.sample_dual_batch_each(queries, |qi, sample| {
            out[qi] = *sample;
            Ok(())
        })
    }

    /// Sample `queries` plane-by-plane on a 34-plane dual-carrier pyramid
    /// (`V2-15`) and deliver each L1D-hot [`DualRawSample`] straight to
    /// `on_sample(query_index, sample)` without an intermediate copy.
    ///
    /// As [`PyramidView::sample_batch_each`], `on_sample` must write
    /// idempotently by query index so canonical ascending fallback works on
    /// nonfinite or callback errors.
    ///
    /// # Errors
    /// The first error [`PyramidView::sample_dual`] or `on_sample` would
    /// return in ascending query order.
    pub fn sample_dual_batch_each(
        &self,
        queries: &[SensorQuery],
        on_sample: impl FnMut(usize, &DualRawSample) -> Result<(), CoreError>,
    ) -> Result<(), CoreError> {
        if self.pyramid.planes != MAX_PLANES {
            return Err(CoreError::LayoutMismatch {
                buffer: "sensor pyramid",
                detail: format!(
                    "sample_dual_batch requires {MAX_PLANES} planes, found {}; use sample_batch for 33-plane fields",
                    self.pyramid.planes
                ),
            });
        }
        let mut scratch = SampleBatchScratchInner::<MAX_PLANES, DualRawSample>::new();
        self.sample_batch_planes_each_with_scratch::<MAX_PLANES, DualRawSample>(
            queries,
            &mut scratch,
            |q| self.sample_dual(q.position, q.scale),
            on_sample,
        )
    }
}

#[derive(Clone, Copy)]
struct PackedCorners {
    i00: u32,
    i10: u32,
    i01: u32,
    i11: u32,
    fx: f64,
    fy: f64,
}

#[derive(Clone, Copy)]
struct PackedBlend {
    lo: PackedCorners,
    hi: PackedCorners,
    t: f64,
}

#[derive(Clone, Copy)]
struct PackedCoarseLevel<'a> {
    corners: PackedCorners,
    data: &'a [f64],
    cells: usize,
    spacing_x: f64,
    spacing_y: f64,
    inv_sx: Option<f64>,
    inv_sy: Option<f64>,
}

#[derive(Clone, Copy)]
struct PackedCoarse<'a> {
    lo: PackedCoarseLevel<'a>,
    hi: Option<PackedCoarseLevel<'a>>,
    t: f64,
}

/// Sub-batch width for plane-major L1D staging in
/// [`PyramidView::sample_batch_planes_each`].
const SAMPLE_SUB_BATCH: usize = 16;

/// Out-of-line leaf kernel for interior level-0 unit-spacing sub-batches
/// (`x0 + 1 < cx`). Processes two adjacent planes per sweep (`write_plane_pair`
/// -> three contiguous 16-byte `str q` stores per query) so power-of-two grids
/// use only 2 of 8 L1D ways (avoiding 4-plane set-conflict thrashing) while
/// halving `samples` sweeps, index clamps, and `(fx, fy)` loads with zero
/// stack spills.
#[expect(
    clippy::too_many_arguments,
    reason = "out-of-line SoA leaf kernel passing pre-extracted geometry slices in registers"
)]
#[inline(never)]
fn sample_l0_interior_unit<const P: usize, S: SampleSlot<P>>(
    field_data: &[f32],
    cells0: usize,
    soa_lo_i00: &[u32; SAMPLE_SUB_BATCH],
    soa_lo_i01: &[u32; SAMPLE_SUB_BATCH],
    soa_lo_fx: &[f64; SAMPLE_SUB_BATCH],
    soa_lo_fy: &[f64; SAMPLE_SUB_BATCH],
    n: usize,
    samples: &mut [S; SAMPLE_SUB_BATCH],
) -> [f64; 4] {
    let mut finite_lo = [0.0_f64; 2];
    let mut finite_hi = [0.0_f64; 2];
    let mut tail_acc = 0.0_f64;
    if cells0 < 2 {
        return [0.0; 4];
    }
    let max_i = cells0 - 2;
    let total_needed = P.saturating_mul(cells0);
    if field_data.len() < total_needed {
        return [0.0; 4];
    }
    let pairs = P / 2;

    if n == SAMPLE_SUB_BATCH {
        let i00_pairs = soa_lo_i00.as_chunks::<2>().0;
        let i01_pairs = soa_lo_i01.as_chunks::<2>().0;
        let fx_pairs = soa_lo_fx.as_chunks::<2>().0;
        let fy_pairs = soa_lo_fy.as_chunks::<2>().0;
        for pair in 0..pairs {
            let base = (pair * 2) * cells0;
            let p0 = &field_data[base..base + cells0];
            let p1 = &field_data[base + cells0..base + 2 * cells0];
            let max_p = max_i
                .min(p0.len().saturating_sub(2))
                .min(p1.len().saturating_sub(2));
            let s_pairs = samples.as_chunks_mut::<2>().0;
            for (([s0, s1], &[i00_0, i00_1]), (&[i01_0, i01_1], (&fx, &fy))) in s_pairs
                .iter_mut()
                .zip(i00_pairs)
                .zip(i01_pairs.iter().zip(fx_pairs.iter().zip(fy_pairs)))
            {
                let a0 = (i00_0 as usize).min(max_p);
                let b0 = (i01_0 as usize).min(max_p);
                let (v0, dx0, dy0) = bilinear_raw_2_same_f(
                    [f64::from(p0[a0]), f64::from(p1[a0])],
                    [f64::from(p0[a0 + 1]), f64::from(p1[a0 + 1])],
                    [f64::from(p0[b0]), f64::from(p1[b0])],
                    [f64::from(p0[b0 + 1]), f64::from(p1[b0 + 1])],
                    fx[0],
                    fy[0],
                );
                finite_lo = [
                    finite_lo[0] + ((v0[0] + dx0[0]) + dy0[0]),
                    finite_lo[1] + ((v0[1] + dx0[1]) + dy0[1]),
                ];
                s0.write_plane_pair(pair, v0, dx0, dy0);

                let a1 = (i00_1 as usize).min(max_p);
                let b1 = (i01_1 as usize).min(max_p);
                let (v1, dx1, dy1) = bilinear_raw_2_same_f(
                    [f64::from(p0[a1]), f64::from(p1[a1])],
                    [f64::from(p0[a1 + 1]), f64::from(p1[a1 + 1])],
                    [f64::from(p0[b1]), f64::from(p1[b1])],
                    [f64::from(p0[b1 + 1]), f64::from(p1[b1 + 1])],
                    fx[1],
                    fy[1],
                );
                finite_hi = [
                    finite_hi[0] + ((v1[0] + dx1[0]) + dy1[0]),
                    finite_hi[1] + ((v1[1] + dx1[1]) + dy1[1]),
                ];
                s1.write_plane_pair(pair, v1, dx1, dy1);
            }
        }
        if !P.is_multiple_of(2) {
            let plane = pairs * 2;
            let plane_slice = &field_data[plane * cells0..(plane + 1) * cells0];
            let max_p = max_i.min(plane_slice.len().saturating_sub(2));
            let s_pairs = samples.as_chunks_mut::<2>().0;
            for (([s0, s1], &[i00_0, i00_1]), (&[i01_0, i01_1], (&fx, &fy))) in s_pairs
                .iter_mut()
                .zip(i00_pairs)
                .zip(i01_pairs.iter().zip(fx_pairs.iter().zip(fy_pairs)))
            {
                let a0 = (i00_0 as usize).min(max_p);
                let a1 = (i00_1 as usize).min(max_p);
                let b0 = (i01_0 as usize).min(max_p);
                let b1 = (i01_1 as usize).min(max_p);
                let (v, dx, dy) = bilinear_raw_2(
                    [f64::from(plane_slice[a0]), f64::from(plane_slice[a1])],
                    [
                        f64::from(plane_slice[a0 + 1]),
                        f64::from(plane_slice[a1 + 1]),
                    ],
                    [f64::from(plane_slice[b0]), f64::from(plane_slice[b1])],
                    [
                        f64::from(plane_slice[b0 + 1]),
                        f64::from(plane_slice[b1 + 1]),
                    ],
                    fx,
                    fy,
                );
                finite_lo = [
                    finite_lo[0] + ((v[0] + dx[0]) + dy[0]),
                    finite_lo[1] + ((v[1] + dx[1]) + dy[1]),
                ];
                s0.write_plane(plane, v[0], dx[0], dy[0]);
                s1.write_plane(plane, v[1], dx[1], dy[1]);
            }
        }
        return [finite_lo[0], finite_lo[1], finite_hi[0], finite_hi[1]];
    }

    let n = n.min(SAMPLE_SUB_BATCH);
    let i00_slice = &soa_lo_i00[..n];
    let i01_slice = &soa_lo_i01[..n];
    let fx_slice = &soa_lo_fx[..n];
    let fy_slice = &soa_lo_fy[..n];
    for pair in 0..pairs {
        let base = (pair * 2) * cells0;
        let p0 = &field_data[base..base + cells0];
        let p1 = &field_data[base + cells0..base + 2 * cells0];
        let max_p = max_i
            .min(p0.len().saturating_sub(2))
            .min(p1.len().saturating_sub(2));
        for (((slot, &i00), &i01), (&fx, &fy)) in samples[..n]
            .iter_mut()
            .zip(i00_slice)
            .zip(i01_slice)
            .zip(fx_slice.iter().zip(fy_slice))
        {
            let a = (i00 as usize).min(max_p);
            let b = (i01 as usize).min(max_p);
            let (v, dx, dy) = bilinear_raw_2_same_f(
                [f64::from(p0[a]), f64::from(p1[a])],
                [f64::from(p0[a + 1]), f64::from(p1[a + 1])],
                [f64::from(p0[b]), f64::from(p1[b])],
                [f64::from(p0[b + 1]), f64::from(p1[b + 1])],
                fx,
                fy,
            );
            finite_lo = [
                finite_lo[0] + ((v[0] + dx[0]) + dy[0]),
                finite_lo[1] + ((v[1] + dx[1]) + dy[1]),
            ];
            slot.write_plane_pair(pair, v, dx, dy);
        }
    }
    if !P.is_multiple_of(2) {
        let plane = pairs * 2;
        let plane_slice = &field_data[plane * cells0..(plane + 1) * cells0];
        let max_p = max_i.min(plane_slice.len().saturating_sub(2));
        let (i00_pairs, i00_rem) = i00_slice.as_chunks::<2>();
        let (i01_pairs, i01_rem) = i01_slice.as_chunks::<2>();
        let (fx_pairs, fx_rem) = fx_slice.as_chunks::<2>();
        let (fy_pairs, fy_rem) = fy_slice.as_chunks::<2>();
        let (s_pairs, s_rem) = samples[..n].as_chunks_mut::<2>();
        for (([s0, s1], &[i00_0, i00_1]), (&[i01_0, i01_1], (&fx, &fy))) in s_pairs
            .iter_mut()
            .zip(i00_pairs)
            .zip(i01_pairs.iter().zip(fx_pairs.iter().zip(fy_pairs)))
        {
            let a0 = (i00_0 as usize).min(max_p);
            let a1 = (i00_1 as usize).min(max_p);
            let b0 = (i01_0 as usize).min(max_p);
            let b1 = (i01_1 as usize).min(max_p);
            let (v, dx, dy) = bilinear_raw_2(
                [f64::from(plane_slice[a0]), f64::from(plane_slice[a1])],
                [
                    f64::from(plane_slice[a0 + 1]),
                    f64::from(plane_slice[a1 + 1]),
                ],
                [f64::from(plane_slice[b0]), f64::from(plane_slice[b1])],
                [
                    f64::from(plane_slice[b0 + 1]),
                    f64::from(plane_slice[b1 + 1]),
                ],
                fx,
                fy,
            );
            finite_hi = [
                finite_hi[0] + ((v[0] + dx[0]) + dy[0]),
                finite_hi[1] + ((v[1] + dx[1]) + dy[1]),
            ];
            s0.write_plane(plane, v[0], dx[0], dy[0]);
            s1.write_plane(plane, v[1], dx[1], dy[1]);
        }
        for (((slot, &i00), &i01), (&fx, &fy)) in s_rem
            .iter_mut()
            .zip(i00_rem)
            .zip(i01_rem)
            .zip(fx_rem.iter().zip(fy_rem))
        {
            let a = (i00 as usize).min(max_p);
            let b = (i01 as usize).min(max_p);
            let (value, dx, dy) = bilinear_raw(
                f64::from(plane_slice[a]),
                f64::from(plane_slice[a + 1]),
                f64::from(plane_slice[b]),
                f64::from(plane_slice[b + 1]),
                fx,
                fy,
            );
            tail_acc += (value + dx) + dy;
            slot.write_plane(plane, value, dx, dy);
        }
    }
    [
        finite_lo[0] + tail_acc,
        finite_lo[1],
        finite_hi[0],
        finite_hi[1],
    ]
}

/// Out-of-line leaf kernel for interior level-0/1 blended unit-spacing
/// sub-batches (`x0 + 1 < cx` at both levels). Keeps `finite_acc` and SoA
/// geometry pointers in registers across all `P` planes without inheriting the
/// caller's 70 KiB stack frame.
#[expect(
    clippy::too_many_arguments,
    reason = "out-of-line SoA leaf kernel passing pre-extracted level-0/1 geometry slices in registers"
)]
#[inline(never)]
fn sample_l01_interior_unit<const P: usize, S: SampleSlot<P>>(
    field_data: &[f32],
    cells0: usize,
    coarse1: &[f64],
    cells1: usize,
    rx1: f64,
    ry1: f64,
    soa_lo_i00: &[u32; SAMPLE_SUB_BATCH],
    soa_lo_i01: &[u32; SAMPLE_SUB_BATCH],
    soa_lo_fx: &[f64; SAMPLE_SUB_BATCH],
    soa_lo_fy: &[f64; SAMPLE_SUB_BATCH],
    soa_hi_i00: &[u32; SAMPLE_SUB_BATCH],
    soa_hi_i01: &[u32; SAMPLE_SUB_BATCH],
    soa_hi_fx: &[f64; SAMPLE_SUB_BATCH],
    soa_hi_fy: &[f64; SAMPLE_SUB_BATCH],
    soa_t: &[f64; SAMPLE_SUB_BATCH],
    n: usize,
    samples: &mut [S; SAMPLE_SUB_BATCH],
) -> [f64; 4] {
    let mut finite_lo = [0.0_f64; 2];
    let mut finite_hi = [0.0_f64; 2];
    let mut tail_acc = 0.0_f64;
    let max0 = cells0 - 2;
    let max1 = cells1 - 2;
    let quads = n / 4;
    let tail_start = quads * 4;
    for plane in 0..P {
        let p0 = &field_data[plane * cells0..(plane + 1) * cells0];
        let p1 = &coarse1[plane * cells1..(plane + 1) * cells1];
        if p0.len() >= 2 && p1.len() >= 2 {
            let mp0 = max0.min(p0.len() - 2);
            let mp1 = max1.min(p1.len() - 2);
            let s_quads = samples[..tail_start].as_chunks_mut::<4>().0;
            for (q, [s0, s1, s2, s3]) in s_quads.iter_mut().enumerate() {
                let b = q * 4;
                // First pair (lanes 0..2).
                let la0 = (soa_lo_i00[b] as usize).min(mp0);
                let la1 = (soa_lo_i00[b + 1] as usize).min(mp0);
                let lb0 = (soa_lo_i01[b] as usize).min(mp0);
                let lb1 = (soa_lo_i01[b + 1] as usize).min(mp0);
                let (lv, ldx, ldy) = bilinear_raw_2(
                    [f64::from(p0[la0]), f64::from(p0[la1])],
                    [f64::from(p0[la0 + 1]), f64::from(p0[la1 + 1])],
                    [f64::from(p0[lb0]), f64::from(p0[lb1])],
                    [f64::from(p0[lb0 + 1]), f64::from(p0[lb1 + 1])],
                    [soa_lo_fx[b], soa_lo_fx[b + 1]],
                    [soa_lo_fy[b], soa_lo_fy[b + 1]],
                );
                let ha0 = (soa_hi_i00[b] as usize).min(mp1);
                let ha1 = (soa_hi_i00[b + 1] as usize).min(mp1);
                let hb0 = (soa_hi_i01[b] as usize).min(mp1);
                let hb1 = (soa_hi_i01[b + 1] as usize).min(mp1);
                let (hv, hdx_num, hdy_num) = bilinear_raw_2(
                    [p1[ha0], p1[ha1]],
                    [p1[ha0 + 1], p1[ha1 + 1]],
                    [p1[hb0], p1[hb1]],
                    [p1[hb0 + 1], p1[hb1 + 1]],
                    [soa_hi_fx[b], soa_hi_fx[b + 1]],
                    [soa_hi_fy[b], soa_hi_fy[b + 1]],
                );
                let t01 = [soa_t[b], soa_t[b + 1]];
                let hdx01 = [hdx_num[0] * rx1, hdx_num[1] * rx1];
                let hdy01 = [hdy_num[0] * ry1, hdy_num[1] * ry1];
                let v01 = [
                    lv[0] + t01[0] * (hv[0] - lv[0]),
                    lv[1] + t01[1] * (hv[1] - lv[1]),
                ];
                let dx01 = [
                    ldx[0] + t01[0] * (hdx01[0] - ldx[0]),
                    ldx[1] + t01[1] * (hdx01[1] - ldx[1]),
                ];
                let dy01 = [
                    ldy[0] + t01[0] * (hdy01[0] - ldy[0]),
                    ldy[1] + t01[1] * (hdy01[1] - ldy[1]),
                ];
                finite_lo = [
                    finite_lo[0] + ((v01[0] + dx01[0]) + dy01[0]),
                    finite_lo[1] + ((v01[1] + dx01[1]) + dy01[1]),
                ];
                s0.write_plane(plane, v01[0], dx01[0], dy01[0]);
                s1.write_plane(plane, v01[1], dx01[1], dy01[1]);

                // Second pair (lanes 2..4).
                let la2 = (soa_lo_i00[b + 2] as usize).min(mp0);
                let la3 = (soa_lo_i00[b + 3] as usize).min(mp0);
                let lb2 = (soa_lo_i01[b + 2] as usize).min(mp0);
                let lb3 = (soa_lo_i01[b + 3] as usize).min(mp0);
                let (lv, ldx, ldy) = bilinear_raw_2(
                    [f64::from(p0[la2]), f64::from(p0[la3])],
                    [f64::from(p0[la2 + 1]), f64::from(p0[la3 + 1])],
                    [f64::from(p0[lb2]), f64::from(p0[lb3])],
                    [f64::from(p0[lb2 + 1]), f64::from(p0[lb3 + 1])],
                    [soa_lo_fx[b + 2], soa_lo_fx[b + 3]],
                    [soa_lo_fy[b + 2], soa_lo_fy[b + 3]],
                );
                let ha2 = (soa_hi_i00[b + 2] as usize).min(mp1);
                let ha3 = (soa_hi_i00[b + 3] as usize).min(mp1);
                let hb2 = (soa_hi_i01[b + 2] as usize).min(mp1);
                let hb3 = (soa_hi_i01[b + 3] as usize).min(mp1);
                let (hv, hdx_num, hdy_num) = bilinear_raw_2(
                    [p1[ha2], p1[ha3]],
                    [p1[ha2 + 1], p1[ha3 + 1]],
                    [p1[hb2], p1[hb3]],
                    [p1[hb2 + 1], p1[hb3 + 1]],
                    [soa_hi_fx[b + 2], soa_hi_fx[b + 3]],
                    [soa_hi_fy[b + 2], soa_hi_fy[b + 3]],
                );
                let t23 = [soa_t[b + 2], soa_t[b + 3]];
                let hdx23 = [hdx_num[0] * rx1, hdx_num[1] * rx1];
                let hdy23 = [hdy_num[0] * ry1, hdy_num[1] * ry1];
                let v23 = [
                    lv[0] + t23[0] * (hv[0] - lv[0]),
                    lv[1] + t23[1] * (hv[1] - lv[1]),
                ];
                let dx23 = [
                    ldx[0] + t23[0] * (hdx23[0] - ldx[0]),
                    ldx[1] + t23[1] * (hdx23[1] - ldx[1]),
                ];
                let dy23 = [
                    ldy[0] + t23[0] * (hdy23[0] - ldy[0]),
                    ldy[1] + t23[1] * (hdy23[1] - ldy[1]),
                ];
                finite_hi = [
                    finite_hi[0] + ((v23[0] + dx23[0]) + dy23[0]),
                    finite_hi[1] + ((v23[1] + dx23[1]) + dy23[1]),
                ];
                s2.write_plane(plane, v23[0], dx23[0], dy23[0]);
                s3.write_plane(plane, v23[1], dx23[1], dy23[1]);
            }
            for (j, slot) in samples[tail_start..n].iter_mut().enumerate() {
                let idx = tail_start + j;
                let la = (soa_lo_i00[idx] as usize).min(mp0);
                let lb = (soa_lo_i01[idx] as usize).min(mp0);
                let (lv, ldx, ldy) = bilinear_raw(
                    f64::from(p0[la]),
                    f64::from(p0[la + 1]),
                    f64::from(p0[lb]),
                    f64::from(p0[lb + 1]),
                    soa_lo_fx[idx],
                    soa_lo_fy[idx],
                );
                let ha = (soa_hi_i00[idx] as usize).min(mp1);
                let hb = (soa_hi_i01[idx] as usize).min(mp1);
                let (hv, hdx_num, hdy_num) = bilinear_raw(
                    p1[ha],
                    p1[ha + 1],
                    p1[hb],
                    p1[hb + 1],
                    soa_hi_fx[idx],
                    soa_hi_fy[idx],
                );
                let hdx = hdx_num * rx1;
                let hdy = hdy_num * ry1;
                let t = soa_t[idx];
                let v = lv + t * (hv - lv);
                let dx = ldx + t * (hdx - ldx);
                let dy = ldy + t * (hdy - ldy);
                tail_acc += (v + dx) + dy;
                slot.write_plane(plane, v, dx, dy);
            }
        }
    }
    [
        finite_lo[0] + tail_acc,
        finite_lo[1],
        finite_hi[0],
        finite_hi[1],
    ]
}

/// Out-of-line 4-plane NEON FP64 sampler for non-power-of-two grids (where
/// adjacent planes do not alias power-of-two L1D cache sets), keeping the
/// power-of-two fast path in [`PyramidView::sample_batch_planes_each`] compact.
#[inline(never)]
fn sample_l0_non_pow2_unit<const P: usize, S: SampleSlot<P>>(
    field_data: &[f32],
    cells0: usize,
    sub_lo: &[PackedCorners],
    samples: &mut [S],
    finite_acc: &mut [f64; 4],
) {
    let quads = P / 4;
    for quad in 0..quads {
        let plane = quad * 4;
        let p0 = &field_data[plane * cells0..(plane + 1) * cells0];
        let p1 = &field_data[(plane + 1) * cells0..(plane + 2) * cells0];
        let p2 = &field_data[(plane + 2) * cells0..(plane + 3) * cells0];
        let p3 = &field_data[(plane + 3) * cells0..(plane + 4) * cells0];
        for (p, slot) in sub_lo.iter().zip(samples.iter_mut()) {
            let i00 = p.i00 as usize;
            let i10 = p.i10 as usize;
            let i01 = p.i01 as usize;
            let i11 = p.i11 as usize;
            let (v, dx, dy) = bilinear_raw_4_same_f(
                [
                    f64::from(p0[i00]),
                    f64::from(p1[i00]),
                    f64::from(p2[i00]),
                    f64::from(p3[i00]),
                ],
                [
                    f64::from(p0[i10]),
                    f64::from(p1[i10]),
                    f64::from(p2[i10]),
                    f64::from(p3[i10]),
                ],
                [
                    f64::from(p0[i01]),
                    f64::from(p1[i01]),
                    f64::from(p2[i01]),
                    f64::from(p3[i01]),
                ],
                [
                    f64::from(p0[i11]),
                    f64::from(p1[i11]),
                    f64::from(p2[i11]),
                    f64::from(p3[i11]),
                ],
                p.fx,
                p.fy,
            );
            for k in 0..4 {
                finite_acc[k] += (v[k] + dx[k]) + dy[k];
            }
            slot.write_plane_quad(quad, v, dx, dy);
        }
    }
    for plane in (quads * 4)..P {
        let plane_slice = &field_data[plane * cells0..(plane + 1) * cells0];
        for (p, slot) in sub_lo.iter().zip(samples.iter_mut()) {
            let (value, dx, dy) = bilinear_raw(
                f64::from(plane_slice[p.i00 as usize]),
                f64::from(plane_slice[p.i10 as usize]),
                f64::from(plane_slice[p.i01 as usize]),
                f64::from(plane_slice[p.i11 as usize]),
                p.fx,
                p.fy,
            );
            finite_acc[0] += (value + dx) + dy;
            slot.write_plane(plane, value, dx, dy);
        }
    }
}

#[inline(never)]
fn sample_l0_non_pow2_scaled<const P: usize, S: SampleSlot<P>>(
    field_data: &[f32],
    cells0: usize,
    [ra, rx, ry]: [f64; 3],
    sub_lo: &[PackedCorners],
    samples: &mut [S],
    finite_acc: &mut [f64; 4],
) {
    let quads = P / 4;
    for quad in 0..quads {
        let plane = quad * 4;
        let p0 = &field_data[plane * cells0..(plane + 1) * cells0];
        let p1 = &field_data[(plane + 1) * cells0..(plane + 2) * cells0];
        let p2 = &field_data[(plane + 2) * cells0..(plane + 3) * cells0];
        let p3 = &field_data[(plane + 3) * cells0..(plane + 4) * cells0];
        for (p, slot) in sub_lo.iter().zip(samples.iter_mut()) {
            let i00 = p.i00 as usize;
            let i10 = p.i10 as usize;
            let i01 = p.i01 as usize;
            let i11 = p.i11 as usize;
            let (v, dx_num, dy_num) = bilinear_raw_4_same_f(
                [
                    f64::from(p0[i00]) * ra,
                    f64::from(p1[i00]) * ra,
                    f64::from(p2[i00]) * ra,
                    f64::from(p3[i00]) * ra,
                ],
                [
                    f64::from(p0[i10]) * ra,
                    f64::from(p1[i10]) * ra,
                    f64::from(p2[i10]) * ra,
                    f64::from(p3[i10]) * ra,
                ],
                [
                    f64::from(p0[i01]) * ra,
                    f64::from(p1[i01]) * ra,
                    f64::from(p2[i01]) * ra,
                    f64::from(p3[i01]) * ra,
                ],
                [
                    f64::from(p0[i11]) * ra,
                    f64::from(p1[i11]) * ra,
                    f64::from(p2[i11]) * ra,
                    f64::from(p3[i11]) * ra,
                ],
                p.fx,
                p.fy,
            );
            let dx = [
                dx_num[0] * rx,
                dx_num[1] * rx,
                dx_num[2] * rx,
                dx_num[3] * rx,
            ];
            let dy = [
                dy_num[0] * ry,
                dy_num[1] * ry,
                dy_num[2] * ry,
                dy_num[3] * ry,
            ];
            for k in 0..4 {
                finite_acc[k] += (v[k] + dx[k]) + dy[k];
            }
            slot.write_plane_quad(quad, v, dx, dy);
        }
    }
    for plane in (quads * 4)..P {
        let plane_slice = &field_data[plane * cells0..(plane + 1) * cells0];
        for (p, slot) in sub_lo.iter().zip(samples.iter_mut()) {
            let (value, dx_num, dy_num) = bilinear_raw(
                f64::from(plane_slice[p.i00 as usize]) * ra,
                f64::from(plane_slice[p.i10 as usize]) * ra,
                f64::from(plane_slice[p.i01 as usize]) * ra,
                f64::from(plane_slice[p.i11 as usize]) * ra,
                p.fx,
                p.fy,
            );
            let dx = dx_num * rx;
            let dy = dy_num * ry;
            finite_acc[0] += (value + dx) + dy;
            slot.write_plane(plane, value, dx, dy);
        }
    }
}

#[inline(never)]
fn sample_l01_non_pow2_unit<const P: usize, S: SampleSlot<P>>(
    field_data: &[f32],
    coarse1: &[f64],
    [cells0, cells1]: [usize; 2],
    [rx1, ry1]: [f64; 2],
    sub_blend: &[PackedBlend],
    samples: &mut [S],
    finite_acc: &mut [f64; 4],
) {
    let quads = P / 4;
    for quad in 0..quads {
        let plane = quad * 4;
        let p0a = &field_data[plane * cells0..(plane + 1) * cells0];
        let p0b = &field_data[(plane + 1) * cells0..(plane + 2) * cells0];
        let p0c = &field_data[(plane + 2) * cells0..(plane + 3) * cells0];
        let p0d = &field_data[(plane + 3) * cells0..(plane + 4) * cells0];
        let p1a = &coarse1[plane * cells1..(plane + 1) * cells1];
        let p1b = &coarse1[(plane + 1) * cells1..(plane + 2) * cells1];
        let p1c = &coarse1[(plane + 2) * cells1..(plane + 3) * cells1];
        let p1d = &coarse1[(plane + 3) * cells1..(plane + 4) * cells1];
        for (pb, slot) in sub_blend.iter().zip(samples.iter_mut()) {
            let lo = &pb.lo;
            let hi = &pb.hi;
            let l00 = lo.i00 as usize;
            let l10 = lo.i10 as usize;
            let l01 = lo.i01 as usize;
            let l11 = lo.i11 as usize;
            let (lv, ldx, ldy) = bilinear_raw_4_same_f(
                [
                    f64::from(p0a[l00]),
                    f64::from(p0b[l00]),
                    f64::from(p0c[l00]),
                    f64::from(p0d[l00]),
                ],
                [
                    f64::from(p0a[l10]),
                    f64::from(p0b[l10]),
                    f64::from(p0c[l10]),
                    f64::from(p0d[l10]),
                ],
                [
                    f64::from(p0a[l01]),
                    f64::from(p0b[l01]),
                    f64::from(p0c[l01]),
                    f64::from(p0d[l01]),
                ],
                [
                    f64::from(p0a[l11]),
                    f64::from(p0b[l11]),
                    f64::from(p0c[l11]),
                    f64::from(p0d[l11]),
                ],
                lo.fx,
                lo.fy,
            );
            let h00 = hi.i00 as usize;
            let h10 = hi.i10 as usize;
            let h01 = hi.i01 as usize;
            let h11 = hi.i11 as usize;
            let (hv, hdx_num, hdy_num) = bilinear_raw_4_same_f(
                [p1a[h00], p1b[h00], p1c[h00], p1d[h00]],
                [p1a[h10], p1b[h10], p1c[h10], p1d[h10]],
                [p1a[h01], p1b[h01], p1c[h01], p1d[h01]],
                [p1a[h11], p1b[h11], p1c[h11], p1d[h11]],
                hi.fx,
                hi.fy,
            );
            let t = pb.t;
            let mut v = [0.0_f64; 4];
            let mut dx = [0.0_f64; 4];
            let mut dy = [0.0_f64; 4];
            for k in 0..4 {
                let hdx = hdx_num[k] * rx1;
                let hdy = hdy_num[k] * ry1;
                v[k] = lv[k] + t * (hv[k] - lv[k]);
                dx[k] = ldx[k] + t * (hdx - ldx[k]);
                dy[k] = ldy[k] + t * (hdy - ldy[k]);
                finite_acc[k] += (v[k] + dx[k]) + dy[k];
            }
            slot.write_plane_quad(quad, v, dx, dy);
        }
    }
    for plane in (quads * 4)..P {
        let p0 = &field_data[plane * cells0..(plane + 1) * cells0];
        let p1 = &coarse1[plane * cells1..(plane + 1) * cells1];
        for (pb, slot) in sub_blend.iter().zip(samples.iter_mut()) {
            let lo = &pb.lo;
            let hi = &pb.hi;
            let (lv, ldx, ldy) = bilinear_raw(
                f64::from(p0[lo.i00 as usize]),
                f64::from(p0[lo.i10 as usize]),
                f64::from(p0[lo.i01 as usize]),
                f64::from(p0[lo.i11 as usize]),
                lo.fx,
                lo.fy,
            );
            let (hv, hdx_num, hdy_num) = bilinear_raw(
                p1[hi.i00 as usize],
                p1[hi.i10 as usize],
                p1[hi.i01 as usize],
                p1[hi.i11 as usize],
                hi.fx,
                hi.fy,
            );
            let hdx = hdx_num * rx1;
            let hdy = hdy_num * ry1;
            let t = pb.t;
            let v = lv + t * (hv - lv);
            let dx = ldx + t * (hdx - ldx);
            let dy = ldy + t * (hdy - ldy);
            finite_acc[0] += (v + dx) + dy;
            slot.write_plane(plane, v, dx, dy);
        }
    }
}

#[inline(never)]
fn sample_l01_non_pow2_scaled<const P: usize, S: SampleSlot<P>>(
    field_data: &[f32],
    coarse1: &[f64],
    [cells0, cells1]: [usize; 2],
    [ra, rx0, ry0, rx1, ry1]: [f64; 5],
    sub_blend: &[PackedBlend],
    samples: &mut [S],
    finite_acc: &mut [f64; 4],
) {
    let quads = P / 4;
    for quad in 0..quads {
        let plane = quad * 4;
        let p0a = &field_data[plane * cells0..(plane + 1) * cells0];
        let p0b = &field_data[(plane + 1) * cells0..(plane + 2) * cells0];
        let p0c = &field_data[(plane + 2) * cells0..(plane + 3) * cells0];
        let p0d = &field_data[(plane + 3) * cells0..(plane + 4) * cells0];
        let p1a = &coarse1[plane * cells1..(plane + 1) * cells1];
        let p1b = &coarse1[(plane + 1) * cells1..(plane + 2) * cells1];
        let p1c = &coarse1[(plane + 2) * cells1..(plane + 3) * cells1];
        let p1d = &coarse1[(plane + 3) * cells1..(plane + 4) * cells1];
        for (pb, slot) in sub_blend.iter().zip(samples.iter_mut()) {
            let lo = &pb.lo;
            let hi = &pb.hi;
            let l00 = lo.i00 as usize;
            let l10 = lo.i10 as usize;
            let l01 = lo.i01 as usize;
            let l11 = lo.i11 as usize;
            let (lv, ldx_num, ldy_num) = bilinear_raw_4_same_f(
                [
                    f64::from(p0a[l00]) * ra,
                    f64::from(p0b[l00]) * ra,
                    f64::from(p0c[l00]) * ra,
                    f64::from(p0d[l00]) * ra,
                ],
                [
                    f64::from(p0a[l10]) * ra,
                    f64::from(p0b[l10]) * ra,
                    f64::from(p0c[l10]) * ra,
                    f64::from(p0d[l10]) * ra,
                ],
                [
                    f64::from(p0a[l01]) * ra,
                    f64::from(p0b[l01]) * ra,
                    f64::from(p0c[l01]) * ra,
                    f64::from(p0d[l01]) * ra,
                ],
                [
                    f64::from(p0a[l11]) * ra,
                    f64::from(p0b[l11]) * ra,
                    f64::from(p0c[l11]) * ra,
                    f64::from(p0d[l11]) * ra,
                ],
                lo.fx,
                lo.fy,
            );
            let h00 = hi.i00 as usize;
            let h10 = hi.i10 as usize;
            let h01 = hi.i01 as usize;
            let h11 = hi.i11 as usize;
            let (hv, hdx_num, hdy_num) = bilinear_raw_4_same_f(
                [p1a[h00], p1b[h00], p1c[h00], p1d[h00]],
                [p1a[h10], p1b[h10], p1c[h10], p1d[h10]],
                [p1a[h01], p1b[h01], p1c[h01], p1d[h01]],
                [p1a[h11], p1b[h11], p1c[h11], p1d[h11]],
                hi.fx,
                hi.fy,
            );
            let t = pb.t;
            let mut v = [0.0_f64; 4];
            let mut dx = [0.0_f64; 4];
            let mut dy = [0.0_f64; 4];
            for k in 0..4 {
                let ldx = ldx_num[k] * rx0;
                let ldy = ldy_num[k] * ry0;
                let hdx = hdx_num[k] * rx1;
                let hdy = hdy_num[k] * ry1;
                v[k] = lv[k] + t * (hv[k] - lv[k]);
                dx[k] = ldx + t * (hdx - ldx);
                dy[k] = ldy + t * (hdy - ldy);
                finite_acc[k] += (v[k] + dx[k]) + dy[k];
            }
            slot.write_plane_quad(quad, v, dx, dy);
        }
    }
    for plane in (quads * 4)..P {
        let p0 = &field_data[plane * cells0..(plane + 1) * cells0];
        let p1 = &coarse1[plane * cells1..(plane + 1) * cells1];
        for (pb, slot) in sub_blend.iter().zip(samples.iter_mut()) {
            let lo = &pb.lo;
            let hi = &pb.hi;
            let (lv, ldx_num, ldy_num) = bilinear_raw(
                f64::from(p0[lo.i00 as usize]) * ra,
                f64::from(p0[lo.i10 as usize]) * ra,
                f64::from(p0[lo.i01 as usize]) * ra,
                f64::from(p0[lo.i11 as usize]) * ra,
                lo.fx,
                lo.fy,
            );
            let ldx = ldx_num * rx0;
            let ldy = ldy_num * ry0;
            let (hv, hdx_num, hdy_num) = bilinear_raw(
                p1[hi.i00 as usize],
                p1[hi.i10 as usize],
                p1[hi.i01 as usize],
                p1[hi.i11 as usize],
                hi.fx,
                hi.fy,
            );
            let hdx = hdx_num * rx1;
            let hdy = hdy_num * ry1;
            let t = pb.t;
            let v = lv + t * (hv - lv);
            let dx = ldx + t * (hdx - ldx);
            let dy = ldy + t * (hdy - ldy);
            finite_acc[0] += (v + dx) + dy;
            slot.write_plane(plane, v, dx, dy);
        }
    }
}

#[inline(never)]
fn sample_coarse_non_pow2<const P: usize, S: SampleSlot<P>>(
    sub_coarse: &[PackedCoarse<'_>],
    samples: &mut [S],
    finite_acc: &mut [f64; 4],
) {
    let quads = P / 4;
    for quad in 0..quads {
        let plane = quad * 4;
        for (pc, slot) in sub_coarse.iter().zip(samples.iter_mut()) {
            let lo = &pc.lo;
            let c = &lo.corners;
            let cells_l = lo.cells;
            let lb0 = plane * cells_l;
            let lb1 = lb0 + cells_l;
            let lb2 = lb1 + cells_l;
            let lb3 = lb2 + cells_l;
            let i00 = c.i00 as usize;
            let i10 = c.i10 as usize;
            let i01 = c.i01 as usize;
            let i11 = c.i11 as usize;
            let (lv, ldx_num, ldy_num) = bilinear_raw_4_same_f(
                [
                    lo.data[lb0 + i00],
                    lo.data[lb1 + i00],
                    lo.data[lb2 + i00],
                    lo.data[lb3 + i00],
                ],
                [
                    lo.data[lb0 + i10],
                    lo.data[lb1 + i10],
                    lo.data[lb2 + i10],
                    lo.data[lb3 + i10],
                ],
                [
                    lo.data[lb0 + i01],
                    lo.data[lb1 + i01],
                    lo.data[lb2 + i01],
                    lo.data[lb3 + i01],
                ],
                [
                    lo.data[lb0 + i11],
                    lo.data[lb1 + i11],
                    lo.data[lb2 + i11],
                    lo.data[lb3 + i11],
                ],
                c.fx,
                c.fy,
            );
            let lrx = lo.inv_sx.unwrap_or(1.0);
            let lry = lo.inv_sy.unwrap_or(1.0);
            let ldx = [
                ldx_num[0] * lrx,
                ldx_num[1] * lrx,
                ldx_num[2] * lrx,
                ldx_num[3] * lrx,
            ];
            let ldy = [
                ldy_num[0] * lry,
                ldy_num[1] * lry,
                ldy_num[2] * lry,
                ldy_num[3] * lry,
            ];
            if let Some(hi) = &pc.hi {
                let hc = &hi.corners;
                let cells_h = hi.cells;
                let hb0 = plane * cells_h;
                let hb1 = hb0 + cells_h;
                let hb2 = hb1 + cells_h;
                let hb3 = hb2 + cells_h;
                let h00 = hc.i00 as usize;
                let h10 = hc.i10 as usize;
                let h01 = hc.i01 as usize;
                let h11 = hc.i11 as usize;
                let (hv, hdx_num, hdy_num) = bilinear_raw_4_same_f(
                    [
                        hi.data[hb0 + h00],
                        hi.data[hb1 + h00],
                        hi.data[hb2 + h00],
                        hi.data[hb3 + h00],
                    ],
                    [
                        hi.data[hb0 + h10],
                        hi.data[hb1 + h10],
                        hi.data[hb2 + h10],
                        hi.data[hb3 + h10],
                    ],
                    [
                        hi.data[hb0 + h01],
                        hi.data[hb1 + h01],
                        hi.data[hb2 + h01],
                        hi.data[hb3 + h01],
                    ],
                    [
                        hi.data[hb0 + h11],
                        hi.data[hb1 + h11],
                        hi.data[hb2 + h11],
                        hi.data[hb3 + h11],
                    ],
                    hc.fx,
                    hc.fy,
                );
                let hrx = hi.inv_sx.unwrap_or(1.0);
                let hry = hi.inv_sy.unwrap_or(1.0);
                let t = pc.t;
                let mut v = [0.0_f64; 4];
                let mut dx = [0.0_f64; 4];
                let mut dy = [0.0_f64; 4];
                for k in 0..4 {
                    let hdx = hdx_num[k] * hrx;
                    let hdy = hdy_num[k] * hry;
                    v[k] = lv[k] + t * (hv[k] - lv[k]);
                    dx[k] = ldx[k] + t * (hdx - ldx[k]);
                    dy[k] = ldy[k] + t * (hdy - ldy[k]);
                    finite_acc[k] += (v[k] + dx[k]) + dy[k];
                }
                slot.write_plane_quad(quad, v, dx, dy);
            } else {
                for k in 0..4 {
                    finite_acc[k] += (lv[k] + ldx[k]) + ldy[k];
                }
                slot.write_plane_quad(quad, lv, ldx, ldy);
            }
        }
    }
    for plane in (quads * 4)..P {
        for (pc, slot) in sub_coarse.iter().zip(samples.iter_mut()) {
            let lo = &pc.lo;
            let c = &lo.corners;
            let lb = plane * lo.cells;
            let (lv, ldx_num, ldy_num) = bilinear_raw(
                lo.data[lb + c.i00 as usize],
                lo.data[lb + c.i10 as usize],
                lo.data[lb + c.i01 as usize],
                lo.data[lb + c.i11 as usize],
                c.fx,
                c.fy,
            );
            let ldx = ldx_num * lo.inv_sx.unwrap_or(1.0);
            let ldy = ldy_num * lo.inv_sy.unwrap_or(1.0);
            if let Some(hi) = &pc.hi {
                let hc = &hi.corners;
                let hb = plane * hi.cells;
                let (hv, hdx_num, hdy_num) = bilinear_raw(
                    hi.data[hb + hc.i00 as usize],
                    hi.data[hb + hc.i10 as usize],
                    hi.data[hb + hc.i01 as usize],
                    hi.data[hb + hc.i11 as usize],
                    hc.fx,
                    hc.fy,
                );
                let hdx = hdx_num * hi.inv_sx.unwrap_or(1.0);
                let hdy = hdy_num * hi.inv_sy.unwrap_or(1.0);
                let t = pc.t;
                let v = lv + t * (hv - lv);
                let dx = ldx + t * (hdx - ldx);
                let dy = ldy + t * (hdy - ldy);
                finite_acc[0] += (v + dx) + dy;
                slot.write_plane(plane, v, dx, dy);
            } else {
                finite_acc[0] += (lv + ldx) + ldy;
                slot.write_plane(plane, lv, ldx, ldy);
            }
        }
    }
}

trait SampleSlot<const P: usize>: Copy {
    const ZERO: Self;

    fn write_plane(&mut self, plane: usize, value: f64, dx: f64, dy: f64);

    fn write_plane_pair(&mut self, pair: usize, value: [f64; 2], dx: [f64; 2], dy: [f64; 2]);

    fn write_plane_quad(&mut self, quad: usize, value: [f64; 4], dx: [f64; 4], dy: [f64; 4]);
}

impl SampleSlot<PLANES> for RawSample {
    const ZERO: Self = Self {
        values: [0.0; PLANES],
        dx: [0.0; PLANES],
        dy: [0.0; PLANES],
    };

    #[inline(always)]
    fn write_plane(&mut self, plane: usize, value: f64, dx: f64, dy: f64) {
        self.values[plane] = value;
        self.dx[plane] = dx;
        self.dy[plane] = dy;
    }

    #[inline(always)]
    fn write_plane_pair(&mut self, pair: usize, value: [f64; 2], dx: [f64; 2], dy: [f64; 2]) {
        self.values.as_chunks_mut::<2>().0[pair] = value;
        self.dx.as_chunks_mut::<2>().0[pair] = dx;
        self.dy.as_chunks_mut::<2>().0[pair] = dy;
    }

    #[inline(always)]
    fn write_plane_quad(&mut self, quad: usize, value: [f64; 4], dx: [f64; 4], dy: [f64; 4]) {
        self.values.as_chunks_mut::<4>().0[quad] = value;
        self.dx.as_chunks_mut::<4>().0[quad] = dx;
        self.dy.as_chunks_mut::<4>().0[quad] = dy;
    }
}

impl SampleSlot<MAX_PLANES> for DualRawSample {
    const ZERO: Self = Self {
        values: [0.0; MAX_PLANES],
        dx: [0.0; MAX_PLANES],
        dy: [0.0; MAX_PLANES],
    };

    #[inline(always)]
    fn write_plane(&mut self, plane: usize, value: f64, dx: f64, dy: f64) {
        self.values[plane] = value;
        self.dx[plane] = dx;
        self.dy[plane] = dy;
    }

    #[inline(always)]
    fn write_plane_pair(&mut self, pair: usize, value: [f64; 2], dx: [f64; 2], dy: [f64; 2]) {
        self.values.as_chunks_mut::<2>().0[pair] = value;
        self.dx.as_chunks_mut::<2>().0[pair] = dx;
        self.dy.as_chunks_mut::<2>().0[pair] = dy;
    }

    #[inline(always)]
    fn write_plane_quad(&mut self, quad: usize, value: [f64; 4], dx: [f64; 4], dy: [f64; 4]) {
        self.values.as_chunks_mut::<4>().0[quad] = value;
        self.dx.as_chunks_mut::<4>().0[quad] = dx;
        self.dy.as_chunks_mut::<4>().0[quad] = dy;
    }
}

#[inline]
fn bilinear_raw(v00: f64, v10: f64, v01: f64, v11: f64, fx: f64, fy: f64) -> (f64, f64, f64) {
    let across_lower = v10 - v00;
    let across_upper = v11 - v01;
    let up_left = v01 - v00;
    let up_right = v11 - v10;
    let lower = v00 + fx * across_lower;
    let upper = v01 + fx * across_upper;
    let value = lower + fy * (upper - lower);
    let dx_num = across_lower + fy * (across_upper - across_lower);
    let dy_num = up_left + fx * (up_right - up_left);
    (value, dx_num, dy_num)
}

/// Two-plane lockstep [`bilinear_raw`] sharing one query's `(fx, fy)` across
/// two adjacent planes `plane..plane+2` so NEON writes three contiguous
/// 16-byte `str q` vectors (`values`, `dx`, `dy`) directly with zero lane
/// extraction and only 2 L1D cache ways active.
#[inline(always)]
fn bilinear_raw_2_same_f(
    v00: [f64; 2],
    v10: [f64; 2],
    v01: [f64; 2],
    v11: [f64; 2],
    fx: f64,
    fy: f64,
) -> ([f64; 2], [f64; 2], [f64; 2]) {
    bilinear_raw_2(v00, v10, v01, v11, [fx, fx], [fy, fy])
}

/// Two-lane lockstep [`bilinear_raw`] matching native 128-bit NEON FP64
/// registers (`v.2d`) without cross-lane SLP splitting.
#[inline(always)]
fn bilinear_raw_2(
    v00: [f64; 2],
    v10: [f64; 2],
    v01: [f64; 2],
    v11: [f64; 2],
    fx: [f64; 2],
    fy: [f64; 2],
) -> ([f64; 2], [f64; 2], [f64; 2]) {
    let across_lower = [v10[0] - v00[0], v10[1] - v00[1]];
    let across_upper = [v11[0] - v01[0], v11[1] - v01[1]];
    let up_left = [v01[0] - v00[0], v01[1] - v00[1]];
    let up_right = [v11[0] - v10[0], v11[1] - v10[1]];
    let lower = [
        v00[0] + fx[0] * across_lower[0],
        v00[1] + fx[1] * across_lower[1],
    ];
    let upper = [
        v01[0] + fx[0] * across_upper[0],
        v01[1] + fx[1] * across_upper[1],
    ];
    let value = [
        lower[0] + fy[0] * (upper[0] - lower[0]),
        lower[1] + fy[1] * (upper[1] - lower[1]),
    ];
    let dx_num = [
        across_lower[0] + fy[0] * (across_upper[0] - across_lower[0]),
        across_lower[1] + fy[1] * (across_upper[1] - across_lower[1]),
    ];
    let dy_num = [
        up_left[0] + fx[0] * (up_right[0] - up_left[0]),
        up_left[1] + fx[1] * (up_right[1] - up_left[1]),
    ];
    (value, dx_num, dy_num)
}

/// Four-lane lockstep [`bilinear_raw`] across four queries on one plane so
/// power-of-two grids avoid cross-plane L1D cache-set aliasing while exposing
/// 4× query-level ILP.
#[inline(always)]
fn bilinear_raw_4(
    v00: [f64; 4],
    v10: [f64; 4],
    v01: [f64; 4],
    v11: [f64; 4],
    fx: [f64; 4],
    fy: [f64; 4],
) -> ([f64; 4], [f64; 4], [f64; 4]) {
    let mut value = [0.0_f64; 4];
    let mut dx_num = [0.0_f64; 4];
    let mut dy_num = [0.0_f64; 4];
    for k in 0..4 {
        let across_lower = v10[k] - v00[k];
        let across_upper = v11[k] - v01[k];
        let up_left = v01[k] - v00[k];
        let up_right = v11[k] - v10[k];
        let lower = v00[k] + fx[k] * across_lower;
        let upper = v01[k] + fx[k] * across_upper;
        value[k] = lower + fy[k] * (upper - lower);
        dx_num[k] = across_lower + fy[k] * (across_upper - across_lower);
        dy_num[k] = up_left + fx[k] * (up_right - up_left);
    }
    (value, dx_num, dy_num)
}

/// Four-plane lockstep [`bilinear_raw`] sharing one query's `(fx, fy)` across
/// four adjacent planes `plane..plane+4`. Contiguous `[f64; 4]` writes into
/// `values`, `dx`, and `dy` seed LLVM's SLP vectorizer directly on 256-bit
/// `stp q` stores, emitting 2-wide NEON FP64 (`fsub.2d` / `fmul.2d` / `fadd.2d`)
/// on ARM64 and 4-wide AVX2 on x86_64 while amortizing corner index masking
/// and `(fx, fy)` loads 4× with identical IEEE-754 operations.
#[inline(always)]
fn bilinear_raw_4_same_f(
    v00: [f64; 4],
    v10: [f64; 4],
    v01: [f64; 4],
    v11: [f64; 4],
    fx: f64,
    fy: f64,
) -> ([f64; 4], [f64; 4], [f64; 4]) {
    let mut value = [0.0_f64; 4];
    let mut dx_num = [0.0_f64; 4];
    let mut dy_num = [0.0_f64; 4];
    for k in 0..4 {
        let across_lower = v10[k] - v00[k];
        let across_upper = v11[k] - v01[k];
        let up_left = v01[k] - v00[k];
        let up_right = v11[k] - v10[k];
        let lower = v00[k] + fx * across_lower;
        let upper = v01[k] + fx * across_upper;
        value[k] = lower + fy * (upper - lower);
        dx_num[k] = across_lower + fy * (across_upper - across_lower);
        dy_num[k] = up_left + fx * (up_right - up_left);
    }
    (value, dx_num, dy_num)
}

// Keep the plane loop branch-free so it can be vectorized.
#[inline]
fn finite_components<const N: usize>(values: &[f64; N], dx: &[f64; N], dy: &[f64; N]) -> bool {
    let mut all = true;
    for plane in 0..N {
        all &= values[plane].is_finite() & dx[plane].is_finite() & dy[plane].is_finite();
    }
    all
}

fn finite_dual(sample: DualRawSample) -> Result<DualRawSample, CoreError> {
    if sample.is_finite() {
        Ok(sample)
    } else {
        Err(CoreError::NumericalInvalid {
            quantity: "sensor sample",
            detail: "interpolation produced a nonfinite value".into(),
        })
    }
}

fn finite(sample: RawSample) -> Result<RawSample, CoreError> {
    if sample.is_finite() {
        Ok(sample)
    } else {
        Err(CoreError::NumericalInvalid {
            quantity: "sensor sample",
            detail: "interpolation produced a nonfinite value".into(),
        })
    }
}

fn overflow() -> CoreError {
    CoreError::Overflow {
        quantity: "sensor pyramid size",
    }
}

/// If `divisor` is a positive normal exact power of two `2^k` whose reciprocal
/// `2^(-k)` is also normal (`-1022 <= k <= 1022`), returns `Some(1.0 / divisor)`.
/// For such divisors, `x * (1.0 / divisor)` is bit-identical to `x / divisor`
/// for every finite `f64` (including `±0.0` and subnormals), because both
/// compute the exact real value `x · 2^(-k)` with single IEEE-754 rounding.
#[inline]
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

#[inline]
fn div_exact(value: f64, divisor: f64, inv: Option<f64>) -> f64 {
    if let Some(r) = inv {
        if r == 1.0 { value } else { value * r }
    } else {
        value / divisor
    }
}

#[inline]
fn wrap_cell_index(index: i64, cells: u32) -> u32 {
    let n = i64::from(cells);
    if index >= 0 && index < n {
        index as u32
    } else if index == -1 {
        cells.saturating_sub(1)
    } else if index == n {
        0
    } else {
        u32::try_from(index.rem_euclid(n)).unwrap_or(0)
    }
}

fn average_base(
    source: &[f32],
    fine_x: usize,
    target: &mut [f64],
    area: f64,
    inv_area: Option<f64>,
) {
    if area == 1.0 {
        average(source, fine_x, target, f64::from);
    } else if let Some(inv) = inv_area {
        average(source, fine_x, target, |energy| f64::from(energy) * inv);
    } else {
        average(source, fine_x, target, |energy| f64::from(energy) / area);
    }
}
