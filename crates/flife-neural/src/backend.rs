//! The controller backend port (plan §10.2, §10.7, §15): how the engine
//! hands a tick's due evaluations to an accelerator in one batch. The
//! composition root (the CLI, the Studio) chooses an implementation and
//! gives it to the world; the engine depends only on this trait, and no
//! backend depends on the engine.
//!
//! A backend is an exact replacement for [`ReferenceController::evaluate`],
//! not an approximation: every output it returns is the reference's, bit for
//! bit, and it returns `None` for any evaluation it cannot reproduce. The
//! engine evaluates those on the reference, which also reproduces the
//! reference's refusals. So no result of a run depends on the backend.

use std::fmt::Debug;

use flife_core::CoreError;
use flife_core::ids::GenomeId;
use flife_field::pyramid::PLANES;

use crate::{ArenaSlot, RawOutputs, ReferenceController, SensorScales};

/// One due organism's controller evaluation.
#[derive(Debug, Clone, Copy)]
pub struct ControllerJob<'a> {
    /// The organism's genome.
    pub genome: GenomeId,
    /// The genome's arena slot. While a backend serves one world, a slot
    /// and generation name one immutable parameter set for as long as that
    /// genome lives, and a later occupant of the slot has a higher
    /// generation. So a backend keeps packed parameters by slot, and reuses
    /// them only for the same generation and genome; anything else it
    /// packs afresh into the same place.
    pub slot: ArenaSlot,
    /// The organism's controller, admitted under the run's limits.
    pub controller: ReferenceController<'a>,
    /// Its controller inputs (`inputs.len() == controller.topology().input_width()`,
    /// up to [`crate::MAX_SENSOR_WIDTH`] = `128`). For recurrent topologies,
    /// the caller appends the current internal state `h[0..S]` at the tail.
    pub inputs: &'a [f64],
}

/// One due organism's controller metadata for
/// [`ControllerBackend::evaluate_flat_f32`], whose F32 inputs live in the
/// caller's contiguous row-major `inputs_f32` buffer.
#[derive(Debug, Clone, Copy)]
pub struct FlatControllerJob<'a> {
    /// The organism's genome.
    pub genome: GenomeId,
    /// The genome's arena slot and generation.
    pub slot: ArenaSlot,
    /// The organism's controller, admitted under the run's limits.
    pub controller: ReferenceController<'a>,
}

/// Immutable single-carrier field snapshot, pyramid geometry, and fixed sensor
/// normalization parameters handed to
/// [`ControllerBackend::stage_fused_sensed_v1`] and
/// [`ControllerBackend::finish_staged_fused_sensed_v1`].
#[derive(Debug, Clone, Copy)]
pub struct FusedSensorField<'a> {
    /// Grid cells along `x`.
    pub grid_width: u32,
    /// Grid cells along `y`.
    pub grid_height: u32,
    /// World width in world units.
    pub world_width: f64,
    /// World height in world units.
    pub world_height: f64,
    /// Coarse pyramid levels (`L >= 0`).
    pub levels: u32,
    /// Fixed local sensor normalization scales (`fixed-local-scales-v1`).
    pub scales: SensorScales,
    /// Plane-major F32 field snapshot (`33 * grid_width * grid_height`).
    pub field_f32: &'a [f32],
}

/// Per-tick dynamic sensing state for one organism on the fused V1 sensor +
/// controller path.
#[derive(Debug, Clone, Copy, Default)]
pub struct SensedOrganismDynamic {
    /// Organism position in world units.
    pub position: [f64; 2],
    /// Organism velocity in world units per second.
    pub velocity: [f64; 2],
    /// Organism internal energy at tick start.
    pub energy: f64,
    /// Organism age in seconds at tick start.
    pub age_seconds: f64,
    /// Organism previous-tick energy change rate in energy per second.
    pub energy_change_per_second: f64,
}

/// One due organism's controller and genome-immutable sensing and chemistry
/// traits for [`ControllerBackend::stage_fused_sensed_v1`] and
/// [`ControllerBackend::finish_staged_fused_sensed_v1`].
#[derive(Debug, Clone, Copy)]
pub struct SensedControllerJob<'a> {
    /// The organism's genome.
    pub genome: GenomeId,
    /// The genome's arena slot and generation.
    pub slot: ArenaSlot,
    /// The organism's controller, admitted under the run's limits.
    pub controller: ReferenceController<'a>,
    /// The genome's sensing scale in world units.
    pub sensing_scale: f64,
    /// The genome's 33 motion-response weights `[c_0, c_1..=c_32]`.
    pub motion_response: &'a [f64; PLANES],
    /// The genome's 32 chemical affinity weights `a[0..32]`.
    pub affinity: &'a [f64; PLANES - 1],
}

/// Words per organism packed into `cells_words` for
/// [`ControllerBackend::run_fused_chemistry_dots_v1`]: 4 cell indices
/// `[cell_0, cell_1, cell_2, cell_3]`. Unused packet slots carry
/// [`FUSED_CHEMISTRY_SKIP_CELL`] (`u32::MAX`).
pub const FUSED_CHEMISTRY_CELL_WORDS: usize = 4;
/// Words per organism written into `dots_out_words` by
/// [`ControllerBackend::run_fused_chemistry_dots_v1`]: 4 binary64 dot products
/// `[dot_0(2), dot_1(2), dot_2(2), dot_3(2)]` (`a · z_k` in exact `0..32`
/// channel order).
pub const FUSED_CHEMISTRY_DOT_WORDS: usize = 8;
/// Sentinel cell index marking an unused packet slot in `cells_words`.
pub const FUSED_CHEMISTRY_SKIP_CELL: u32 = u32::MAX;

/// Compact `'static` handle identifying an organism's controller and arena
/// slot for [`ControllerBackend::stage_fused_sensed_keys_v1`], avoiding
/// per-tick lifetime-bound [`SensedControllerJob`] allocations and steady-state
/// genome/controller lookups for already-resident organisms.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SensedControllerKey {
    /// The organism's genome.
    pub genome: GenomeId,
    /// The genome's arena slot and generation.
    pub slot: ArenaSlot,
}

impl Default for SensedControllerKey {
    #[inline]
    fn default() -> Self {
        Self {
            genome: GenomeId::new(0),
            slot: ArenaSlot::new(0, 0, 0),
        }
    }
}

/// Contiguous row-major F32 controller outputs returned by
/// [`ControllerBackend::evaluate_flat_f32`], avoiding per-job
/// `Option<RawOutputs>` unpack copies on large populations.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct FlatOutputs {
    /// Stride (elements per job) in [`Self::values`]: the batch's
    /// `raw_output_width` (`<= crate::MAX_CONTROLLER_OUTPUT_WIDTH`).
    pub output_width: usize,
    /// Row-major raw linear outputs of length `jobs.len() * output_width`.
    /// Row `i` is meaningful only when `valid[i] != 0`.
    pub values: Vec<f32>,
    /// Per-job validity flags (`1` = evaluated and written into `values`;
    /// `0` = deferred to the scalar reference). Length `jobs.len()`.
    pub valid: Vec<u8>,
}

impl FlatOutputs {
    /// Clear output metadata and lengths while retaining allocated buffer
    /// capacity for reuse across ticks.
    pub fn clear(&mut self) {
        self.output_width = 0;
        self.values.clear();
        self.valid.clear();
    }

    /// Size buffers for `jobs` rows of width `output_width`, resetting all
    /// `valid` flags to `0` (`deferred`) while preserving existing capacity.
    ///
    /// # Errors
    /// [`CoreError::Overflow`] if `jobs * output_width` overflows `usize`;
    /// [`CoreError::AllocationFailed`] if backing capacity cannot be reserved.
    pub fn prepare(&mut self, jobs: usize, output_width: usize) -> Result<(), CoreError> {
        let total = jobs.checked_mul(output_width).ok_or(CoreError::Overflow {
            quantity: "flat controller output elements",
        })?;
        if self.values.capacity() < total {
            let additional = total - self.values.len();
            self.values
                .try_reserve(additional)
                .map_err(|_| CoreError::AllocationFailed {
                    buffer: "flat controller outputs",
                    bytes: u64::try_from(total.saturating_mul(size_of::<f32>()))
                        .unwrap_or(u64::MAX),
                })?;
        }
        if self.valid.capacity() < jobs {
            let additional = jobs - self.valid.len();
            self.valid
                .try_reserve(additional)
                .map_err(|_| CoreError::AllocationFailed {
                    buffer: "flat controller valid flags",
                    bytes: u64::try_from(jobs).unwrap_or(u64::MAX),
                })?;
        }
        self.output_width = output_width;
        if self.values.len() >= total {
            self.values.truncate(total);
        } else {
            self.values.resize(total, 0.0);
        }
        if self.valid.len() >= jobs {
            self.valid.truncate(jobs);
            self.valid.fill(0);
        } else {
            self.valid.fill(0);
            self.valid.resize(jobs, 0);
        }
        Ok(())
    }

    /// The raw linear outputs for job `index`, or `None` when that job was
    /// deferred (`valid[index] == 0`) or out of range.
    #[must_use]
    pub fn row(&self, index: usize) -> Option<&[f32]> {
        if self.valid.get(index).copied().unwrap_or(0) == 0 || self.output_width == 0 {
            return None;
        }
        let start = index.checked_mul(self.output_width)?;
        let end = start.checked_add(self.output_width)?;
        self.values.get(start..end)
    }
}

/// The memory a controller backend may hold for one world (FL-043, plan
/// §19.4): the preflight's backend term, given to a backend when it is made.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct BackendBudget {
    /// Bytes it may hold at once, host and device: resident parameters,
    /// staging and scratch. A backend makes no parameter shard that would
    /// leave too little of it for its staging of a batch of `organisms`
    /// jobs; it defers that shard's jobs to the reference instead.
    pub bytes: u64,
    /// The most jobs one batch holds: the world's population capacity.
    pub organisms: u64,
}

impl BackendBudget {
    /// No limit but the host's and the device's.
    pub const UNBOUNDED: Self = Self {
        bytes: u64::MAX,
        organisms: u64::MAX,
    };
}

/// Outcome pair `(upload_result, cpu_result)` returned by
/// [`ControllerBackend::preupload_fused_field_with_cpu_v1`].
pub type PreuploadOverlapOutcome = (Result<bool, CoreError>, Result<(), CoreError>);

/// A batch evaluator of the reference controller.
pub trait ControllerBackend: Debug + Send {
    /// The backend and its device, for run records.
    fn describe(&self) -> String;

    /// The bytes it holds now, host and device: resident parameters,
    /// staging and scratch (FL-043). Within its [`BackendBudget`]'s bytes.
    fn resident_bytes(&self) -> u64;

    /// Drop everything kept resident; the next batch uploads afresh. The
    /// world calls this when the backend starts serving it, since another
    /// world's slots name other genomes.
    fn forget(&mut self);

    /// Notify the backend that `slots` were retired by deaths at tick commit
    /// (FL-043). Backends holding resident parameter shards mark matching
    /// `(slot, generation)` entries unoccupied and reclaim any shard with no
    /// live occupants remaining.
    fn release_slots(&mut self, _slots: &[ArenaSlot]) {}

    /// The device's time on the commands of the last
    /// [`ControllerBackend::evaluate`], in nanoseconds (FL-029): zero for a
    /// backend that runs on the host, and for a batch that dispatched
    /// nothing.
    fn last_device_nanoseconds(&self) -> u64 {
        0
    }

    /// Evaluate `jobs` in order. `outputs` becomes one entry per job: its
    /// raw linear outputs (length `job.controller.topology().raw_output_width()`,
    /// up to [`crate::MAX_CONTROLLER_OUTPUT_WIDTH`] = `80`), bit-identical to
    /// `job.controller.evaluate_raw(job.inputs, _)`, or `None` where the
    /// backend defers that job to the reference. Every job the reference
    /// refuses must be deferred.
    ///
    /// # Errors
    /// A device or allocation failure. The world then evaluates the tick on
    /// the reference and stops using the backend.
    fn evaluate(
        &mut self,
        jobs: &[ControllerJob<'_>],
        outputs: &mut Vec<Option<RawOutputs>>,
    ) -> Result<(), CoreError>;

    /// Whether this backend implements [`Self::evaluate_flat_f32`] natively
    /// without widening back through [`Self::evaluate`].
    fn supports_flat_f32(&self) -> bool {
        false
    }

    /// Whether this backend executes off-CPU (such as on a Metal GPU) so the
    /// engine may overlap [`Self::evaluate_flat_f32`] with independent CPU
    /// phases inside the world's single worker budget. CPU-backed evaluators
    /// return `false` so they do not compete for the same CPU workers.
    fn prefers_cpu_overlap(&self) -> bool {
        false
    }

    /// Optional pre-overlap CPU-parallel preparation phase called on the
    /// engine's full worker budget immediately before overlapping off-CPU
    /// execution with independent CPU phases.
    ///
    /// Backends whose slot placement or per-shard job staging uses the
    /// workspace worker pool may perform that parallel staging here while all
    /// CPU workers are available, then return `Ok(true)` so the engine invokes
    /// [`Self::finish_staged_flat_f32`] on the off-CPU overlap thread with the
    /// same `(jobs, input_width, inputs_f32)` batch contents.
    /// Returning `Ok(false)` (the default) tells the engine to call
    /// [`Self::evaluate_flat_f32`] directly.
    ///
    /// # Errors
    /// As [`Self::evaluate_flat_f32`]; clears `outputs` on failure.
    fn stage_flat_f32(
        &mut self,
        _jobs: &[FlatControllerJob<'_>],
        _input_width: usize,
        _inputs_f32: &[f32],
        _inputs_finite: &[u8],
        _outputs: &mut FlatOutputs,
    ) -> Result<bool, CoreError> {
        Ok(false)
    }

    /// Complete a batch previously staged by [`Self::stage_flat_f32`] returning
    /// `Ok(true)`, submitting device work and writing results into `outputs`.
    ///
    /// # Errors
    /// [`CoreError::StateConflict`] if called without a matching preceding
    /// [`Self::stage_flat_f32`] returning `Ok(true)`, or as
    /// [`Self::evaluate_flat_f32`].
    fn finish_staged_flat_f32(
        &mut self,
        _jobs: &[FlatControllerJob<'_>],
        _input_width: usize,
        _inputs_f32: &[f32],
        outputs: &mut FlatOutputs,
    ) -> Result<(), CoreError> {
        outputs.clear();
        Err(CoreError::StateConflict {
            operation: "finish staged flat controller batch",
            detail: "backend does not have a staged flat batch".to_owned(),
        })
    }

    /// Whether this backend can execute plain-V1 Phase-3 sensor pyramid
    /// construction, bilinear sensing, F32 controller-input encoding, F64
    /// motion-acceleration dot products, and Phase-4 controller evaluation
    /// chained directly on device through [`Self::stage_fused_sensed_v1`] and
    /// [`Self::finish_staged_fused_sensed_v1`].
    fn supports_fused_sensed_v1(&self) -> bool {
        false
    }

    /// Optional CPU-parallel staging phase for fused plain-V1 on-device
    /// sensing and controller evaluation, invoked on the engine's full worker
    /// budget before overlapping off-CPU execution with CPU Phases 5–6.
    ///
    /// Returns `Ok(true)` when staged and ready for
    /// [`Self::finish_staged_fused_sensed_v1`] on the off-CPU overlap thread,
    /// or `Ok(false)` to decline cleanly (for instance, when fused sensor
    /// buffers would exceed the backend's [`BackendBudget`] or geometry is
    /// unsupported) so the engine falls back to CPU sensing +
    /// [`Self::stage_flat_f32`].
    ///
    /// # Errors
    /// Device or layout failure; clears `outputs` on error.
    fn stage_fused_sensed_v1(
        &mut self,
        _field: &FusedSensorField<'_>,
        _jobs: &[SensedControllerJob<'_>],
        _dynamic: &[SensedOrganismDynamic],
        _outputs: &mut FlatOutputs,
    ) -> Result<bool, CoreError> {
        Ok(false)
    }

    /// Complete a fused plain-V1 sensing + controller batch staged by
    /// [`Self::stage_fused_sensed_v1`] returning `Ok(true)`. Runs purely on
    /// the single off-CPU overlap thread without acquiring CPU worker pool
    /// threads, writing bit-identical F32 raw controller outputs into
    /// `outputs`, exact F64 `motion_response · gradients` into `accel_out`,
    /// and per-row sensor validity (`1` = exact, `0` = deferred/faulted) into
    /// `sensor_valid_out`.
    ///
    /// Any row with `sensor_valid_out[i] == 0` MUST also set
    /// `outputs.valid[i] = 0` so the engine recomputes both sensing and
    /// controller evaluation on the CPU reference.
    ///
    /// # Errors
    /// [`CoreError::StateConflict`] if called without a matching preceding
    /// [`Self::stage_fused_sensed_v1`] returning `Ok(true)`, or any device
    /// error; clears `outputs` on failure.
    fn finish_staged_fused_sensed_v1(
        &mut self,
        _field: &FusedSensorField<'_>,
        _jobs: &[SensedControllerJob<'_>],
        _dynamic: &[SensedOrganismDynamic],
        outputs: &mut FlatOutputs,
        _accel_out: &mut [[f64; 2]],
        _sensor_valid_out: &mut [u8],
    ) -> Result<(), CoreError> {
        outputs.clear();
        Err(CoreError::StateConflict {
            operation: "finish staged fused sensed controller batch",
            detail: "backend does not have a staged fused sensed batch".to_owned(),
        })
    }

    /// Optional pre-staging upload of the tick's plane-major F32 field snapshot
    /// into already-prepared device buffers so callers may overlap the host to
    /// device copy with spatial tiling and key/dynamic packing before
    /// [`Self::stage_fused_sensed_keys_v1`].
    ///
    /// Returns `Ok(true)` when the field was copied into already-prepared
    /// buffers and will be reused by the immediately following
    /// [`Self::finish_staged_fused_sensed_keys_v1`], or `Ok(false)` when
    /// unsupported or buffers are not yet initialized (never allocating device
    /// memory).
    ///
    /// # Errors
    /// Device or layout failure.
    fn preupload_fused_field_v1(
        &mut self,
        _field: &FusedSensorField<'_>,
    ) -> Result<bool, CoreError> {
        Ok(false)
    }

    /// Optional overlap helper: upload `field` into the backend's fused-sensor
    /// device buffers while running `on_cpu(cpu_workers)` concurrently inside
    /// the caller's single `workers` thread budget (zero nested pools).
    ///
    /// Returns `(upload_result, cpu_result)`. Default runs
    /// [`Self::preupload_fused_field_v1`] on one background worker via
    /// [`flife_core::pool::overlap_off_cpu`].
    ///
    /// # Errors
    /// [`CoreError::StateConflict`] if the overlap worker scope fails or panics.
    fn preupload_fused_field_with_cpu_v1(
        &mut self,
        field: &FusedSensorField<'_>,
        workers: usize,
        on_cpu: &mut dyn FnMut(usize) -> Result<(), CoreError>,
    ) -> Result<PreuploadOverlapOutcome, CoreError> {
        flife_core::pool::overlap_off_cpu(
            workers,
            "overlap fused field preupload and spatial pack",
            || self.preupload_fused_field_v1(field),
            on_cpu,
        )
    }

    /// Optional steady-state fused plain-V1 staging path accepting compact
    /// `'static` [`SensedControllerKey`] handles so the engine avoids per-tick
    /// [`SensedControllerJob`] allocations and invokes `resolve_job(idx)` only
    /// for uncached/newborn slots or cold-start shard setup.
    ///
    /// # Errors
    /// Device, resolution, or layout failure; clears `outputs` on error.
    fn stage_fused_sensed_keys_v1<'a>(
        &mut self,
        _field: &FusedSensorField<'_>,
        _keys: &[SensedControllerKey],
        _dynamic: &[SensedOrganismDynamic],
        _outputs: &mut FlatOutputs,
        _resolve_job: &(dyn Fn(usize) -> Result<SensedControllerJob<'a>, CoreError> + Sync),
    ) -> Result<bool, CoreError> {
        Ok(false)
    }

    /// Complete a fused plain-V1 sensing + controller batch staged by
    /// [`Self::stage_fused_sensed_keys_v1`] returning `Ok(true)`, running
    /// purely on the single off-CPU overlap thread.
    ///
    /// # Errors
    /// [`CoreError::StateConflict`] if no batch was staged, or any device
    /// error; clears `outputs` on failure.
    fn finish_staged_fused_sensed_keys_v1(
        &mut self,
        _field: &FusedSensorField<'_>,
        _dynamic: &[SensedOrganismDynamic],
        outputs: &mut FlatOutputs,
        _accel_out: &mut [[f64; 2]],
        _sensor_valid_out: &mut [u8],
    ) -> Result<(), CoreError> {
        outputs.clear();
        Err(CoreError::StateConflict {
            operation: "finish staged fused sensed controller batch",
            detail: "backend does not have a staged fused sensed batch".to_owned(),
        })
    }

    /// Whether this backend can compute plain-V1 Phase-6 exact F64 chemical
    /// dot products `a · (m_c / e_c)` directly on device via
    /// [`Self::run_fused_chemistry_dots_v1`] reusing the field snapshot,
    /// transposed AoS-32 moments, and resident genome affinities already
    /// prepared by [`Self::finish_staged_fused_sensed_keys_v1`] or
    /// [`Self::finish_staged_fused_sensed_v1`].
    fn supports_fused_chemistry_dots_v1(&self) -> bool {
        false
    }

    /// Compute exact channel-order (`0..32`) binary64 dot products `a · z_k`
    /// for up to 4 granted cell packets per organism directly on device
    /// immediately after a full fused sensing + controller dispatch, running
    /// purely on the single off-CPU overlap thread (zero CPU worker pool calls)
    /// and writing [`FUSED_CHEMISTRY_DOT_WORDS`] words per row into
    /// `dots_out_words`.
    ///
    /// Returns `Ok(true)` when executed on device, or `Ok(false)` to decline
    /// cleanly (for instance, if no full fused batch is currently resident).
    ///
    /// # Errors
    /// Layout mismatch or device failure.
    fn run_fused_chemistry_dots_v1(
        &mut self,
        _cells_words: &[u32],
        _dots_out_words: &mut [u32],
    ) -> Result<bool, CoreError> {
        Ok(false)
    }

    /// Whether [`Self::finish_staged_flat_f32`] runs purely on the single
    /// off-CPU overlap thread without acquiring CPU worker pool threads, so
    /// the engine can overlap input upload, device compute, and contiguous
    /// host readback together behind concurrent CPU phases.
    fn overlaps_staged_finish(&self) -> bool {
        false
    }

    /// Optional off-CPU submission phase for a batch staged by
    /// [`Self::stage_flat_f32`], separating pure device execution (which runs
    /// on the single off-CPU overlap thread while CPU phases occupy the
    /// remaining workers) from host readback and scatter/gather (which then
    /// runs in [`Self::collect_staged_flat_f32`] across the full CPU worker
    /// budget).
    ///
    /// Returning `Ok(true)` tells the engine that device execution finished
    /// and [`Self::collect_staged_flat_f32`] must be called after overlap
    /// ends. Returning `Ok(false)` (the default) tells the engine to invoke
    /// [`Self::finish_staged_flat_f32`] instead.
    ///
    /// # Errors
    /// [`CoreError::StateConflict`] if called without a matching pending
    /// staged batch (or if already submitted), or as
    /// [`Self::evaluate_flat_f32`].
    fn submit_staged_flat_f32(
        &mut self,
        _jobs: &[FlatControllerJob<'_>],
        _input_width: usize,
        _inputs_f32: &[f32],
    ) -> Result<bool, CoreError> {
        Ok(false)
    }

    /// Collect and unpack results from a batch previously submitted by
    /// [`Self::submit_staged_flat_f32`] returning `Ok(true)`, using the
    /// engine's full CPU worker budget for parallel device readback and
    /// output gather into `outputs`.
    ///
    /// # Errors
    /// [`CoreError::StateConflict`] if called without a matching submitted
    /// batch, or as [`Self::evaluate_flat_f32`]; clears `outputs` on failure.
    fn collect_staged_flat_f32(
        &mut self,
        _jobs: &[FlatControllerJob<'_>],
        _input_width: usize,
        outputs: &mut FlatOutputs,
    ) -> Result<(), CoreError> {
        outputs.clear();
        Err(CoreError::StateConflict {
            operation: "collect staged flat controller batch",
            detail: "backend does not have a submitted flat batch".to_owned(),
        })
    }

    /// Evaluate `jobs` from a contiguous row-major F32 input buffer
    /// (`inputs_f32.len() == jobs.len() * input_width`) with per-job finiteness
    /// flags (`inputs_finite.len() == jobs.len()`), writing contiguous row-major
    /// F32 outputs and validity flags into `outputs`.
    ///
    /// Every job with `inputs_finite[i] == 0`, mismatched topology width, or
    /// any reference refusal must be deferred (`outputs.valid[i] = 0`).
    ///
    /// The default implementation widens F32 inputs losslessly to F64 and
    /// delegates to [`Self::evaluate`] so all existing backends remain
    /// compatible.
    ///
    /// # Errors
    /// [`CoreError::LayoutMismatch`] or [`CoreError::Overflow`] for malformed
    /// slice lengths, or the backend's evaluation/allocation error (clearing
    /// `outputs` on failure).
    fn evaluate_flat_f32(
        &mut self,
        jobs: &[FlatControllerJob<'_>],
        input_width: usize,
        inputs_f32: &[f32],
        inputs_finite: &[u8],
        outputs: &mut FlatOutputs,
    ) -> Result<(), CoreError> {
        let expected_inputs = jobs
            .len()
            .checked_mul(input_width)
            .ok_or(CoreError::Overflow {
                quantity: "flat controller inputs",
            })?;
        if inputs_f32.len() != expected_inputs {
            outputs.clear();
            return Err(CoreError::LayoutMismatch {
                buffer: "flat controller inputs",
                detail: format!(
                    "expected {expected_inputs} f32 inputs ({} jobs x {input_width}), got {}",
                    jobs.len(),
                    inputs_f32.len()
                ),
            });
        }
        if inputs_finite.len() != jobs.len() {
            outputs.clear();
            return Err(CoreError::LayoutMismatch {
                buffer: "flat controller input flags",
                detail: format!(
                    "expected {} finite flags, got {}",
                    jobs.len(),
                    inputs_finite.len()
                ),
            });
        }
        let Some(first) = jobs.first() else {
            outputs.clear();
            return Ok(());
        };
        let output_width = jobs
            .iter()
            .find_map(|job| {
                let topo = job.controller.topology();
                (topo.input_width() == input_width).then_some(topo.raw_output_width())
            })
            .unwrap_or_else(|| first.controller.topology().raw_output_width());
        outputs.prepare(jobs.len(), output_width)?;

        let mut wide_inputs = Vec::with_capacity(expected_inputs);
        for &value in inputs_f32 {
            wide_inputs.push(f64::from(value));
        }
        let mut legacy_jobs = Vec::with_capacity(jobs.len());
        let mut legacy_indices = Vec::with_capacity(jobs.len());
        for (index, (job, &finite)) in jobs.iter().zip(inputs_finite.iter()).enumerate() {
            if finite == 0
                || job.controller.topology().input_width() != input_width
                || job.controller.topology().raw_output_width() != output_width
            {
                continue;
            }
            let start = index * input_width;
            legacy_jobs.push(ControllerJob {
                genome: job.genome,
                slot: job.slot,
                controller: job.controller,
                inputs: &wide_inputs[start..start + input_width],
            });
            legacy_indices.push(index);
        }
        if legacy_jobs.is_empty() {
            return Ok(());
        }
        let mut legacy_outputs = Vec::new();
        if let Err(error) = self.evaluate(&legacy_jobs, &mut legacy_outputs) {
            outputs.clear();
            return Err(error);
        }
        for (orig_index, maybe_out) in legacy_indices.into_iter().zip(legacy_outputs) {
            let Some(raw) = maybe_out else {
                continue;
            };
            let slice = raw.as_slice();
            if slice.len() != output_width {
                continue;
            }
            let start = orig_index * output_width;
            outputs.values[start..start + output_width].copy_from_slice(slice);
            outputs.valid[orig_index] = 1;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::controller::{ControllerScratch, DenseTopology};
    use crate::weights::Weights;

    #[derive(Debug)]
    struct ScalarStubBackend;

    impl ControllerBackend for ScalarStubBackend {
        fn describe(&self) -> String {
            "scalar-stub".to_owned()
        }

        fn resident_bytes(&self) -> u64 {
            0
        }

        fn forget(&mut self) {}

        fn evaluate(
            &mut self,
            jobs: &[ControllerJob<'_>],
            outputs: &mut Vec<Option<RawOutputs>>,
        ) -> Result<(), CoreError> {
            outputs.clear();
            let mut scratch = ControllerScratch::default();
            for job in jobs {
                match job.controller.evaluate_raw(job.inputs, &mut scratch) {
                    Ok(raw) => outputs.push(Some(raw)),
                    Err(_) => outputs.push(None),
                }
            }
            Ok(())
        }
    }

    #[test]
    fn default_evaluate_flat_f32_matches_evaluate_and_defers_nonfinite() {
        let topology = DenseTopology::new(&[4]).expect("topology");
        let in_w = topology.input_width();
        let out_w = topology.raw_output_width();
        let params = vec![0.05_f32; topology.parameter_count()];
        let controller =
            ReferenceController::new(&topology, Weights::F32(&params), 4.0).expect("controller");

        let mut backend = ScalarStubBackend;
        assert!(!backend.supports_flat_f32());

        let jobs = [
            FlatControllerJob {
                genome: GenomeId::new(1),
                slot: ArenaSlot::new(0, 0, 1),
                controller,
            },
            FlatControllerJob {
                genome: GenomeId::new(2),
                slot: ArenaSlot::new(0, 1, 1),
                controller,
            },
            FlatControllerJob {
                genome: GenomeId::new(3),
                slot: ArenaSlot::new(0, 2, 1),
                controller,
            },
        ];
        let mut inputs_f32 = vec![0.0_f32; 3 * in_w];
        for k in 0..in_w {
            inputs_f32[k] = ((k as f32) * 0.01) - 0.5;
            inputs_f32[2 * in_w + k] = 0.5 - ((k as f32) * 0.01);
        }
        let inputs_finite = [1_u8, 0, 1];
        let mut flat = FlatOutputs::default();
        backend
            .evaluate_flat_f32(&jobs, in_w, &inputs_f32, &inputs_finite, &mut flat)
            .expect("flat eval");
        assert_eq!(flat.output_width, out_w);
        assert_eq!(flat.valid, [1, 0, 1]);
        assert!(flat.row(1).is_none());

        // Compare valid rows bit-for-bit against scalar reference.
        let mut scratch = ControllerScratch::default();
        for idx in [0_usize, 2] {
            let start = idx * in_w;
            let wide: Vec<f64> = inputs_f32[start..start + in_w]
                .iter()
                .map(|&v| f64::from(v))
                .collect();
            let expected = controller
                .evaluate_raw(&wide, &mut scratch)
                .expect("reference");
            let got = flat.row(idx).expect("valid row");
            assert_eq!(got.len(), expected.as_slice().len());
            for (g, e) in got.iter().zip(expected.as_slice()) {
                assert_eq!(g.to_bits(), e.to_bits());
            }
        }

        // Empty batch clears outputs cleanly; mismatched lengths return LayoutMismatch.
        backend
            .evaluate_flat_f32(&[], in_w, &[], &[], &mut flat)
            .expect("empty");
        assert_eq!(flat.output_width, 0);
        assert!(flat.values.is_empty());
        assert!(flat.valid.is_empty());

        let mismatch =
            backend.evaluate_flat_f32(&jobs, in_w, &inputs_f32[..in_w], &inputs_finite, &mut flat);
        assert!(matches!(mismatch, Err(CoreError::LayoutMismatch { .. })));
        assert!(flat.valid.is_empty());

        // Leading job with mismatched input_width and different output_width
        // must be deferred without suppressing valid subsequent jobs.
        let other_topo = DenseTopology::with_io(in_w as u32 + 4, &[4], out_w as u32 + 4)
            .expect("other topology");
        let other_params = vec![0.02_f32; other_topo.parameter_count()];
        let other_ctrl = ReferenceController::new(&other_topo, Weights::F32(&other_params), 4.0)
            .expect("other controller");
        let mixed_jobs = [
            FlatControllerJob {
                genome: GenomeId::new(99),
                slot: ArenaSlot::new(1, 0, 1),
                controller: other_ctrl,
            },
            jobs[0],
        ];
        let mixed_inputs = vec![0.25_f32; 2 * in_w];
        let mixed_finite = [1_u8, 1];
        backend
            .evaluate_flat_f32(&mixed_jobs, in_w, &mixed_inputs, &mixed_finite, &mut flat)
            .expect("mixed flat eval");
        assert_eq!(flat.output_width, out_w);
        assert_eq!(flat.valid, [0, 1]);
        assert!(flat.row(0).is_none());
        assert!(flat.row(1).is_some());
    }

    #[test]
    fn flat_outputs_prepare_reuses_capacity_and_clears_valid_flags() {
        let mut flat = FlatOutputs::default();
        flat.prepare(4, 6).expect("initial prepare");
        for (i, slot) in flat.values.iter_mut().enumerate() {
            *slot = (i + 1) as f32;
        }
        flat.valid.fill(1);
        let initial_cap = flat.values.capacity();
        let initial_ptr = flat.values.as_ptr();

        // Shrinking reuses existing allocation without reallocation, while
        // clearing every validity flag so unwritten rows cannot be observed.
        flat.prepare(2, 6).expect("shrink prepare");
        assert_eq!(flat.values.capacity(), initial_cap);
        assert_eq!(flat.values.as_ptr(), initial_ptr);
        assert_eq!(flat.values.len(), 12);
        assert_eq!(flat.valid, [0, 0]);
        assert!(flat.row(0).is_none());
        assert!(flat.row(1).is_none());

        // Growing back within existing capacity also avoids reallocation and
        // still keeps every untouched row invalid.
        flat.valid[0] = 1;
        flat.prepare(4, 6).expect("regrow within capacity");
        assert_eq!(flat.values.capacity(), initial_cap);
        assert_eq!(flat.values.as_ptr(), initial_ptr);
        assert_eq!(flat.values.len(), 24);
        assert_eq!(flat.valid, [0, 0, 0, 0]);
        for idx in 0..4 {
            assert!(flat.row(idx).is_none());
        }
    }

    #[test]
    fn default_stage_flat_f32_declines_and_finish_without_stage_conflicts() {
        let mut backend = ScalarStubBackend;
        let mut flat = FlatOutputs::default();
        flat.prepare(2, 4).expect("prepare");
        flat.valid.fill(1);
        assert!(
            !backend
                .stage_flat_f32(&[], 0, &[], &[], &mut flat)
                .expect("default stage")
        );
        assert!(
            !backend
                .submit_staged_flat_f32(&[], 0, &[])
                .expect("default submit")
        );
        let err = backend.finish_staged_flat_f32(&[], 0, &[], &mut flat);
        assert!(matches!(err, Err(CoreError::StateConflict { .. })));
        assert!(flat.valid.is_empty());
        assert!(flat.values.is_empty());
        flat.prepare(2, 4).expect("prepare before collect");
        flat.valid.fill(1);
        let err = backend.collect_staged_flat_f32(&[], 0, &mut flat);
        assert!(matches!(err, Err(CoreError::StateConflict { .. })));
        assert!(flat.valid.is_empty());
        assert!(flat.values.is_empty());

        assert!(!backend.supports_fused_sensed_v1());
        let scales =
            SensorScales::new([8.0, 1.0, 1.0e-6, 4.0, 60.0, 1.5, 1.0], 1.0, 16.0).expect("scales");
        let field = FusedSensorField {
            grid_width: 16,
            grid_height: 16,
            world_width: 16.0,
            world_height: 16.0,
            levels: 2,
            scales,
            field_f32: &[],
        };
        assert!(
            !backend
                .stage_fused_sensed_v1(&field, &[], &[], &mut flat)
                .expect("default fused stage declines")
        );
        flat.prepare(2, 4).expect("prepare before fused finish");
        flat.valid.fill(1);
        let err =
            backend.finish_staged_fused_sensed_v1(&field, &[], &[], &mut flat, &mut [], &mut []);
        assert!(matches!(err, Err(CoreError::StateConflict { .. })));
        assert!(flat.valid.is_empty());
        assert!(flat.values.is_empty());

        assert!(!backend.supports_fused_chemistry_dots_v1());
        assert!(
            !backend
                .run_fused_chemistry_dots_v1(&[], &mut [])
                .expect("default fused chemistry dots declines")
        );
    }
}
