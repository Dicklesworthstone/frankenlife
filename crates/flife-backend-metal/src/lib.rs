//! FrankenLife's Metal backend (plan §10.2, FL-030): a batch of organisms'
//! own dense controllers evaluated in one fused dispatch, one threadgroup
//! per organism, through FrankenTorch's generic Metal compute gateway.
//!
//! The kernel reproduces [`flife_neural::ReferenceController::evaluate`] bit
//! for bit, not within a tolerance. Each neuron accumulates in F32 in the
//! declared order (bias, then the inputs ascending, every product and sum
//! rounded, no fused multiply-add), and the hidden activation is
//! `flife_core::numerics::tanh` run on a software binary64 (Apple GPUs have
//! no F64), rounded once to F32 as the reference rounds it. Its fast path
//! computes the activation in float-float on the hardware's F32 and keeps
//! the result only where every value within 2^-38 of it rounds to the same
//! F32; elsewhere it falls back to the software binary64. The gateway
//! compiles the kernel in its IEEE-safe math mode.
//!
//! The device flushes subnormal F32 results to zero, and the reference does
//! not. The kernel defers to the caller any organism whose arithmetic comes
//! near the subnormal range (a nonzero operand or product below 2^-102,
//! which every step that could produce a subnormal has), and any whose
//! pre-activation or output is not finite. The caller evaluates a deferred
//! organism on the reference controller, for its exact value or its error.

#![forbid(unsafe_code)]

use std::collections::HashMap;
use std::collections::hash_map::Entry;
use std::num::NonZeroUsize;
use std::sync::OnceLock;

use flife_backend_cpu::CpuBackend;
use flife_core::ids::GenomeId;
use flife_core::memory::{bytes_for, capacity_bytes, total};
use flife_core::{CoreError, pool};
use flife_neural::{
    ArenaSlot, ControllerBackend, ControllerJob, DenseTopology, FlatControllerJob, FlatOutputs,
    FusedSensorField, MAX_CONTROLLER_OUTPUT_WIDTH, MAX_SENSOR_WIDTH, RawOutputs,
    ReferenceController, SENSOR_WIDTH, SensedControllerJob, SensedControllerKey,
    SensedOrganismDynamic, ShardGeometry, WeightDtype, Weights,
};
use ft_kernel_metal::compute::{Grid, MathMode, Pipeline};
use sensors_fused::{
    BLOCK_THREADS as FUSED_BLOCK_THREADS, DYNAMIC_WORDS as FUSED_DYNAMIC_WORDS, FUSED_MOMENTS,
    FUSED_PLANES, FusedFieldGeometry, FusedSensors, SENSE_JOB_WORDS, SENSE_JOBS_HEADER,
    SIMD_THREADS as FUSED_SIMD_THREADS, SIMD_WARPS_PER_TG as FUSED_SIMD_WARPS,
    TRAIT_WORDS as FUSED_TRAIT_WORDS, blend_for_scale, pack_dynamic_into, pack_traits_into,
    required_device_bytes as fused_required_device_bytes,
};

pub mod birth;
pub mod check;
pub mod chemistry;
pub mod emission;
pub mod field;
pub mod motion;
pub mod owner;
mod parallel_shards;
pub mod proposal;
pub mod reduce;
pub mod sensors;
pub mod sensors_fused;
pub mod settle;
pub mod uptake;
pub mod v3;
pub mod v4;
pub mod v5;
pub mod v6;
pub mod v7;
pub mod v8;

pub use birth::{BIRTH_OPS_WORDS, MetalBirth, ParameterBits};
pub use chemistry::{MetalChemistry, SETTLE_OPS_WORDS};
pub use emission::{EMISSION_OPS_WORDS, MetalEmission};
pub use field::MetalField;
/// Phases 6 to 8's plain data (FL-032), which [`MetalChemistry`],
/// [`MetalMotion`], [`MetalEmission`], [`MetalProposal`] and [`MetalBirth`]
/// take and give: flife-field's port types.
pub use flife_field::settle::{
    ChemistryConstants, ChemistryOrganism, ChemistryOutcome, ChemistryPacket, EmissionAction,
    EmissionOrganism, EmissionOutcome, ExhaustedAt, MOTION_TERMS, MUTATION_LAYERS,
    MaintenanceOutcome, MotionConstants, MotionOrganism, MotionOutcome, MotionV2Extras,
    MotorSteeringConstants, MotorSteeringInputs, MovementOutcome, MutationBirth, MutationConstants,
    MutationCounts, MutationLayer, MutationValues, ProposalConstants, ProposalOrganism,
    ProposalOutcome,
};
/// The memory a controller backend may hold (FL-043), for composition
/// roots that make one through [`ControllerChoice::backend`].
pub use flife_neural::BackendBudget;
pub use motion::{MOTION_OPS_WORDS, MetalMotion};
use owner::metal;
pub use owner::{
    Binding, Buffer, DeviceOwner, DeviceTime, Element, Kernel, Limits, Owned, Purpose, ReadLease,
    Receipt, ResourceState, Usage, WriteLease,
};
pub use proposal::{MetalProposal, PROPOSAL_OPS_WORDS};
pub use sensors::MetalSensors;
pub use settle::MetalSettle;
pub use uptake::MetalUptake;

/// The controller kernel source, with the software binary64
/// (`softfloat64.metal`, shared with [`field::FIELD_MSL`]) ahead of it.
pub const CONTROLLER_MSL: &str = concat!(
    include_str!("softfloat64.metal"),
    include_str!("controller.metal")
);

/// The widest hidden layer the kernel's threadgroup storage holds.
pub const WIDEST_HIDDEN: usize = 128;

/// Threads per organism in the forward dispatch for wide topologies
/// (`widest_hidden > 64`).
pub const FORWARD_THREADS: usize = 64;

/// Single-SIMD-group threads per organism for compact topologies
/// (`widest_hidden <= 64`, including `[8]`, `[32]`, and the dominant `[64, 32]`):
/// eliminates idle second SIMD groups on 32/36-wide layers and uses
/// `simdgroup_barrier` + register `simd_or` without threadgroup atomics.
const FORWARD_THREADS_COMPACT: usize = 32;

/// Choose the adaptive threadgroup size for a topology whose widest hidden
/// layer has `widest_hidden` neurons.
const fn forward_threads(widest_hidden: usize) -> usize {
    if widest_hidden <= 64 {
        FORWARD_THREADS_COMPACT
    } else {
        FORWARD_THREADS
    }
}

/// Pack a binary16 genome directly into a pre-sized `dst` slice (`u32` pairs,
/// even element low) matching `controller_forward_half`'s coalesced AoSoA
/// layout: any layer whose slot-relative offset and `fan_in` are both
/// multiples of 4 is stored as `[q][out][4]` (2 `u32` words per `(q, out)`),
/// followed by `biases`; all other layers stay row-major.
///
/// Iterates sequentially row-major over source weights with zero `Vec::push`
/// checks, preserving every bit and exact ascending MAC order `0..fan_in`.
fn pack_f16_for_metal_into(
    topology: &DenseTopology,
    values: &[flife_core::binary16::F16],
    dst: &mut [u32],
) -> Result<usize, CoreError> {
    let word_count = values.len().div_ceil(2);
    if dst.len() < word_count {
        return Err(CoreError::LayoutMismatch {
            buffer: "metal binary16 words",
            detail: format!(
                "destination slice length {} shorter than required {word_count} words",
                dst.len()
            ),
        });
    }
    let mut cursor = 0_usize;
    let mut pending_lo: Option<u16> = None;
    let write_slice = |slice: &[flife_core::binary16::F16],
                       pending: &mut Option<u16>,
                       out_dst: &mut [u32],
                       out_cursor: &mut usize| {
        let mut iter = slice.iter();
        if let Some(lo) = pending.take() {
            if let Some(&hi) = iter.next() {
                out_dst[*out_cursor] = u32::from(lo) | (u32::from(hi.to_bits()) << 16);
                *out_cursor += 1;
            } else {
                *pending = Some(lo);
                return;
            }
        }
        let rem = iter.as_slice();
        let (pairs, tail) = rem.as_chunks::<2>();
        let next = *out_cursor + pairs.len();
        for (dst_word, [low, high]) in out_dst[*out_cursor..next].iter_mut().zip(pairs) {
            *dst_word = u32::from(low.to_bits()) | (u32::from(high.to_bits()) << 16);
        }
        *out_cursor = next;
        if let Some(&last) = tail.first() {
            *pending = Some(last.to_bits());
        }
    };

    let mut layer_offset = 0_usize;
    for layer in topology.layers() {
        let fan_in = layer.inputs;
        let fan_out = layer.outputs;
        let weight_count =
            fan_in
                .checked_mul(fan_out)
                .ok_or_else(|| CoreError::LayoutMismatch {
                    buffer: "metal binary16 weights",
                    detail: format!("weight count overflow for {fan_in}x{fan_out}"),
                })?;
        let weights_end =
            layer
                .weights
                .checked_add(weight_count)
                .ok_or_else(|| CoreError::LayoutMismatch {
                    buffer: "metal binary16 weights",
                    detail: "weight range overflow".to_string(),
                })?;
        let biases_end =
            layer
                .biases
                .checked_add(fan_out)
                .ok_or_else(|| CoreError::LayoutMismatch {
                    buffer: "metal binary16 biases",
                    detail: "bias range overflow".to_string(),
                })?;
        let weights =
            values
                .get(layer.weights..weights_end)
                .ok_or_else(|| CoreError::LayoutMismatch {
                    buffer: "metal binary16 weights",
                    detail: format!(
                        "weight slice {}..{} out of bounds for {} values",
                        layer.weights,
                        weights_end,
                        values.len()
                    ),
                })?;
        let biases =
            values
                .get(layer.biases..biases_end)
                .ok_or_else(|| CoreError::LayoutMismatch {
                    buffer: "metal binary16 biases",
                    detail: format!(
                        "bias slice {}..{} out of bounds for {} values",
                        layer.biases,
                        biases_end,
                        values.len()
                    ),
                })?;
        if ((layer_offset | fan_in) & 3) == 0 && pending_lo.is_none() {
            let quads = fan_in >> 2;
            let (weight_quads, tail) = weights.as_chunks::<4>();
            if !tail.is_empty() || weight_quads.len() != fan_out * quads {
                return Err(CoreError::LayoutMismatch {
                    buffer: "metal binary16 weights",
                    detail: "AoSoA quad count mismatch".to_string(),
                });
            }
            let layer_words = weight_count / 2;
            let row_stride = fan_out * 2;
            let layer_dst = &mut dst[cursor..cursor + layer_words];
            for (o, row_quads) in weight_quads.chunks_exact(quads).enumerate() {
                let o2 = o * 2;
                for (dst_q, w) in layer_dst.chunks_exact_mut(row_stride).zip(row_quads) {
                    dst_q[o2] = u32::from(w[0].to_bits()) | (u32::from(w[1].to_bits()) << 16);
                    dst_q[o2 + 1] = u32::from(w[2].to_bits()) | (u32::from(w[3].to_bits()) << 16);
                }
            }
            cursor += layer_words;
        } else {
            write_slice(weights, &mut pending_lo, dst, &mut cursor);
        }
        write_slice(biases, &mut pending_lo, dst, &mut cursor);
        layer_offset += weight_count + fan_out;
    }
    if let Some(lo) = pending_lo {
        dst[cursor] = u32::from(lo);
        cursor += 1;
    }
    Ok(cursor)
}

/// Pack a binary16 genome into reusable `Vec<u32>` `out` via
/// [`pack_f16_for_metal_into`].
fn pack_f16_for_metal(
    topology: &DenseTopology,
    values: &[flife_core::binary16::F16],
    out: &mut Vec<u32>,
) -> Result<(), CoreError> {
    let word_count = values.len().div_ceil(2);
    if out.capacity() < word_count {
        out.clear();
        reserve(out, word_count, "metal binary16 words")?;
    }
    out.resize(word_count, 0);
    let written = pack_f16_for_metal_into(topology, values, out.as_mut_slice())?;
    out.truncate(written);
    Ok(())
}

/// Row, parameter offset, and the two hidden widths in low/high 16-bit halves.
const JOB_WORDS: usize = 3;
const _: () = assert!(WIDEST_HIDDEN <= u16::MAX as usize);

/// Words per row of [`MetalControllers::binary64_ops`]'s results.
pub const BINARY64_RESULT_WORDS: usize = 12;

/// A batch of controller evaluations, packed for the kernel: every
/// organism's parameters back to back, its inputs rounded once to F32 as the
/// reference rounds them, its topology, and the batch's shared
/// `(input_width, raw_output_width)` dimensions.
#[derive(Debug, Default, Clone)]
pub struct Batch {
    dims: Option<(usize, usize)>,
    parameters: Vec<f32>,
    inputs: Vec<f32>,
    jobs: Vec<u32>,
}

impl Batch {
    /// An empty batch.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            dims: None,
            parameters: Vec::new(),
            inputs: Vec::new(),
            jobs: Vec::new(),
        }
    }

    /// Organisms in the batch.
    #[must_use]
    pub const fn len(&self) -> usize {
        self.jobs.len() / JOB_WORDS
    }

    /// Whether the batch is empty.
    #[must_use]
    pub const fn is_empty(&self) -> bool {
        self.jobs.is_empty()
    }

    /// Empty the batch, keeping its storage.
    pub fn clear(&mut self) {
        self.dims = None;
        self.parameters.clear();
        self.inputs.clear();
        self.jobs.clear();
    }

    /// Add one organism: its controller's topology and parameters, and its
    /// inputs (length `topology.input_width()`, up to [`MAX_SENSOR_WIDTH`]).
    ///
    /// # Errors
    /// [`CoreError::NumericalInvalid`] for an input that is not finite in
    /// F32, exactly as the reference refuses it;
    /// [`CoreError::LayoutMismatch`] for parameters that do not fill the
    /// topology, mismatched input length or batch dimensions, or a topology
    /// outside the kernel's shape (one or two hidden layers, each at most
    /// [`WIDEST_HIDDEN`] wide, inputs `<= 128`, outputs `<= 80`);
    /// [`CoreError::AllocationFailed`] if the batch cannot grow. The batch is
    /// unchanged on error.
    pub fn push(
        &mut self,
        topology: &DenseTopology,
        parameters: &[f32],
        inputs: &[f64],
    ) -> Result<(), CoreError> {
        let input_width = topology.input_width();
        let output_width = topology.raw_output_width();
        if inputs.len() != input_width {
            return Err(CoreError::LayoutMismatch {
                buffer: "metal controller batch",
                detail: format!("expected {input_width} inputs, got {}", inputs.len()),
            });
        }
        if let Some((batch_in, batch_out)) = self.dims
            && (batch_in, batch_out) != (input_width, output_width)
        {
            return Err(CoreError::LayoutMismatch {
                buffer: "metal controller batch",
                detail: format!(
                    "batch dims ({batch_in}, {batch_out}) do not match topology \
                     ({input_width}, {output_width})"
                ),
            });
        }
        let job = job_words(
            topology,
            parameters.len(),
            self.parameters.len(),
            self.len(),
        )?;
        let next_organisms =
            self.len()
                .checked_add(1)
                .ok_or_else(|| CoreError::LayoutMismatch {
                    buffer: "metal controller batch",
                    detail: "organism count overflows".to_owned(),
                })?;
        let in_end =
            next_organisms
                .checked_mul(input_width)
                .ok_or_else(|| CoreError::LayoutMismatch {
                    buffer: "metal controller batch",
                    detail: "input staging count overflows".to_owned(),
                })?;
        let out_end =
            next_organisms
                .checked_mul(output_width)
                .ok_or_else(|| CoreError::LayoutMismatch {
                    buffer: "metal controller batch",
                    detail: "output staging count overflows".to_owned(),
                })?;
        if u32::try_from(in_end).is_err() || u32::try_from(out_end).is_err() {
            return Err(CoreError::LayoutMismatch {
                buffer: "metal controller batch",
                detail: "staging index exceeds u32".to_owned(),
            });
        }
        let mut rounded = [0.0_f32; MAX_SENSOR_WIDTH];
        let rounded = &mut rounded[..input_width];
        for (index, (slot, &value)) in rounded.iter_mut().zip(inputs).enumerate() {
            let narrowed = value as f32;
            if !narrowed.is_finite() {
                return Err(CoreError::NumericalInvalid {
                    quantity: "controller input",
                    detail: format!("input {index} is {value}, not finite in F32"),
                });
            }
            *slot = narrowed;
        }
        reserve(&mut self.parameters, parameters.len(), "batch parameters")?;
        reserve(&mut self.inputs, input_width, "batch inputs")?;
        reserve(&mut self.jobs, JOB_WORDS, "batch jobs")?;
        self.dims = Some((input_width, output_width));
        self.parameters.extend_from_slice(parameters);
        self.inputs.extend_from_slice(rounded);
        self.jobs.extend_from_slice(&job);
        Ok(())
    }
}

/// The kernel's job words for `topology` at `offset`, its organism at
/// `row`, after checking that its layers sit back to back from zero as the
/// kernel walks them and that every word fits 32 bits.
fn job_words(
    topology: &DenseTopology,
    length: usize,
    offset: usize,
    row: usize,
) -> Result<[u32; JOB_WORDS], CoreError> {
    let mismatch = |detail: String| CoreError::LayoutMismatch {
        buffer: "metal controller batch",
        detail,
    };
    let input_width = topology.input_width();
    let output_width = topology.raw_output_width();
    if input_width == 0
        || input_width > MAX_SENSOR_WIDTH
        || output_width == 0
        || output_width > MAX_CONTROLLER_OUTPUT_WIDTH
    {
        return Err(mismatch(format!(
            "controller dims ({input_width}, {output_width}) outside (1..={MAX_SENSOR_WIDTH}, \
             1..={MAX_CONTROLLER_OUTPUT_WIDTH})"
        )));
    }
    if length != topology.parameter_count() {
        return Err(mismatch(format!(
            "{length} parameters for a topology of {}",
            topology.parameter_count()
        )));
    }
    let widths = topology.hidden_widths();
    if widths.is_empty()
        || widths.len() > 2
        || widths.iter().any(|&w| w == 0 || w as usize > WIDEST_HIDDEN)
    {
        return Err(mismatch(format!("hidden widths {widths:?}")));
    }
    let mut at = 0;
    let mut fan_in = input_width;
    for (index, layer) in topology.layers().iter().enumerate() {
        let fan_out = widths
            .get(index)
            .map_or(output_width, |&width| width as usize);
        if layer.inputs != fan_in
            || layer.outputs != fan_out
            || layer.weights != at
            || layer.biases != at + fan_in * fan_out
        {
            return Err(mismatch(format!("layer {index} is {layer:?}")));
        }
        at = layer.biases + fan_out;
        fan_in = fan_out;
    }
    if topology.layers().len() != widths.len() + 1 || at != length {
        return Err(mismatch(format!("{} layers", topology.layers().len())));
    }
    let word = |value: usize, what: &str| {
        u32::try_from(value).map_err(|_| mismatch(format!("{what} {value} exceeds u32")))
    };
    let end = offset
        .checked_add(length)
        .ok_or_else(|| mismatch(format!("parameter offset {offset} overflows")))?;
    word(end, "parameter end")?;
    Ok([
        word(row, "row")?,
        word(offset, "parameter offset")?,
        widths[0] | (widths.get(1).copied().unwrap_or(0) << 16),
    ])
}

fn reserve<T>(
    vector: &mut Vec<T>,
    additional: usize,
    buffer: &'static str,
) -> Result<(), CoreError> {
    vector
        .try_reserve(additional)
        .map_err(|_| CoreError::AllocationFailed {
            buffer,
            bytes: u64::try_from(additional.saturating_mul(size_of::<T>())).unwrap_or(u64::MAX),
        })
}

/// A batch on the device: its parameters, inputs, jobs, dimensions, and room
/// for its outputs. Its buffers are retired when it is dropped.
pub struct Resident {
    organisms: usize,
    output_width: usize,
    parameters: Owned<f32>,
    inputs: Owned<f32>,
    jobs: Owned<u32>,
    raw: Owned<f32>,
    faults: Owned<u32>,
    dims: Owned<u32>,
}

impl std::fmt::Debug for Resident {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("Resident")
            .field("organisms", &self.organisms)
            .field("parameters", &self.parameters.buffer())
            .finish_non_exhaustive()
    }
}

/// The compiled controller kernels on this host's Metal device, and the
/// owner of every buffer they use (FL-028).
pub struct MetalControllers {
    owner: DeviceOwner,
    forward: Pipeline,
    /// The forward pass over binary16 shards (FL-030).
    forward_half: Pipeline,
    activation: Pipeline,
    binary64: Pipeline,
    binary32: Pipeline,
}

impl std::fmt::Debug for MetalControllers {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("MetalControllers")
            .field("device", &self.owner.device_name())
            .finish_non_exhaustive()
    }
}

impl MetalControllers {
    /// Open the default Metal device and compile the kernels.
    ///
    /// # Errors
    /// [`CoreError::MissingCapability`] without a Metal device (always, off
    /// macOS); [`CoreError::StateConflict`] if the kernels do not compile.
    pub fn open() -> Result<Self, CoreError> {
        Self::open_with(Limits::UNBOUNDED)
    }

    /// As [`MetalControllers::open`], its owner holding at most `limits`.
    ///
    /// # Errors
    /// As [`MetalControllers::open`].
    pub fn open_with(limits: Limits) -> Result<Self, CoreError> {
        Self::with_owner(DeviceOwner::open(limits)?)
    }

    /// Compile the controller kernels on an existing [`DeviceOwner`] so all
    /// phases of a world can share one device owner, VRAM budget, and device
    /// timer.
    ///
    /// # Errors
    /// [`CoreError::StateConflict`] if the kernels do not compile.
    pub fn with_owner(owner: DeviceOwner) -> Result<Self, CoreError> {
        let library = owner.library(CONTROLLER_MSL, MathMode::Safe)?;
        let pipeline = |name: &str| library.pipeline(name).map_err(metal);
        Ok(Self {
            forward: pipeline("controller_forward")?,
            forward_half: pipeline("controller_forward_half")?,
            activation: pipeline("activation_bits")?,
            binary64: pipeline("binary64_ops")?,
            binary32: pipeline("binary32_ops")?,
            owner,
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

    /// Copy `batch` to the device, for [`Self::run`].
    ///
    /// # Errors
    /// [`CoreError::LayoutMismatch`] for an empty batch;
    /// [`CoreError::AllocationFailed`] if the device refuses a buffer.
    pub fn upload(&self, batch: &Batch) -> Result<Resident, CoreError> {
        let organisms = batch.len();
        let Some((input_width, output_width)) = batch.dims else {
            return Err(CoreError::LayoutMismatch {
                buffer: "metal controller batch",
                detail: "an empty batch".to_owned(),
            });
        };
        if organisms == 0 {
            return Err(CoreError::LayoutMismatch {
                buffer: "metal controller batch",
                detail: "an empty batch".to_owned(),
            });
        }
        let dims = [
            u32::try_from(input_width).map_err(|_| CoreError::Overflow {
                quantity: "metal controller input width",
            })?,
            u32::try_from(output_width).map_err(|_| CoreError::Overflow {
                quantity: "metal controller output width",
            })?,
        ];
        Ok(Resident {
            organisms,
            output_width,
            parameters: self.owner.upload_owned(&batch.parameters)?,
            inputs: self.owner.upload_owned(&batch.inputs)?,
            jobs: self.owner.upload_owned(&batch.jobs)?,
            raw: self.owner.zeroed_owned(organisms * output_width)?,
            faults: self.owner.zeroed_owned(organisms)?,
            dims: self.owner.upload_owned(&dims)?,
        })
    }

    /// Evaluate every organism of an uploaded batch, in its order. Each
    /// entry is the organism's raw linear outputs (length `raw_output_width`),
    /// bit-identical to `ReferenceController::evaluate_raw`, or `None` for a
    /// deferred organism (see the crate documentation): evaluate that one on
    /// the reference controller.
    ///
    /// # Errors
    /// [`CoreError::StateConflict`] if the dispatch fails;
    /// [`CoreError::AllocationFailed`] if `outputs` cannot grow.
    pub fn run(
        &self,
        resident: &Resident,
        outputs: &mut Vec<Option<RawOutputs>>,
    ) -> Result<(), CoreError> {
        outputs.clear();
        let organisms = resident.organisms;
        let output_width = resident.output_width;
        reserve(outputs, organisms, "metal controller outputs")?;
        self.owner.submit(
            &self.forward,
            &[
                resident.parameters.buffer().reads(),
                resident.inputs.buffer().reads(),
                resident.jobs.buffer().reads(),
                resident.raw.buffer().writes(),
                resident.faults.buffer().writes(),
                resident.dims.buffer().reads(),
            ],
            Grid::linear(organisms, FORWARD_THREADS),
        )?;
        let mut values = vec![0.0_f32; organisms * output_width];
        self.owner.read_back(resident.raw.buffer(), &mut values)?;
        let mut flags = vec![0_u32; organisms];
        self.owner.read_back(resident.faults.buffer(), &mut flags)?;
        for (row, &flag) in values.chunks_exact(output_width).zip(&flags) {
            outputs.push(if flag == 0 {
                Some(RawOutputs::from_slice(row)?)
            } else {
                None
            });
        }
        Ok(())
    }

    /// [`Self::upload`] then [`Self::run`]; an empty batch gives no outputs.
    ///
    /// # Errors
    /// As those two.
    pub fn evaluate(
        &self,
        batch: &Batch,
        outputs: &mut Vec<Option<RawOutputs>>,
    ) -> Result<(), CoreError> {
        if batch.is_empty() {
            outputs.clear();
            return Ok(());
        }
        let resident = self.upload(batch)?;
        self.run(&resident, outputs)
    }

    /// The kernel's activation alone, for `count` consecutive F32 bit
    /// patterns from `base`: each result is the F32 bits of
    /// `numerics::tanh(f64::from(z)) as f32` as the kernel computes it, by
    /// the forward pass's activation or, with `software_only`, by the
    /// software binary64 alone. Returns how many of the forward pass's
    /// evaluations fell back to the software binary64. `count` must be a
    /// positive multiple of 256.
    ///
    /// # Errors
    /// [`CoreError::LayoutMismatch`] for another count, or one running past
    /// `u32::MAX`; [`CoreError::StateConflict`] if the dispatch fails.
    pub fn activation_bits(
        &self,
        base: u32,
        count: usize,
        software_only: bool,
        out: &mut [u32],
    ) -> Result<u32, CoreError> {
        let end = u64::from(base) + count as u64;
        if count == 0 || !count.is_multiple_of(256) || out.len() != count || end > 1 << 32 {
            return Err(CoreError::LayoutMismatch {
                buffer: "activation bits",
                detail: format!("{count} patterns from {base:#x} into {}", out.len()),
            });
        }
        let start = self.owner.upload_owned(&[base, u32::from(software_only)])?;
        let results = self.owner.zeroed_owned::<u32>(count)?;
        let fallbacks = self.owner.zeroed_owned::<u32>(1)?;
        self.owner.submit(
            &self.activation,
            &[
                start.buffer().reads(),
                results.buffer().writes(),
                fallbacks.buffer().writes(),
            ],
            Grid::linear(count / 256, 256),
        )?;
        self.owner.read_back(results.buffer(), out)?;
        let mut fell = [0_u32];
        self.owner.read_back(fallbacks.buffer(), &mut fell)?;
        Ok(fell[0])
    }

    /// The kernel's software binary64 on operand pairs `(a, b)` as bit
    /// patterns. Each result row is `add, sub, mul, div, round(a)` as
    /// `(low, high)` word pairs, then the F32 bits of `a as f32` and `b as
    /// f32`. `pairs.len()` must be a positive multiple of 64.
    ///
    /// # Errors
    /// [`CoreError::LayoutMismatch`] for another length;
    /// [`CoreError::StateConflict`] if the dispatch fails.
    pub fn binary64_ops(
        &self,
        pairs: &[[u64; 2]],
        out: &mut Vec<[u32; BINARY64_RESULT_WORDS]>,
    ) -> Result<(), CoreError> {
        if pairs.is_empty() || !pairs.len().is_multiple_of(64) {
            return Err(CoreError::LayoutMismatch {
                buffer: "binary64 operands",
                detail: format!("{} pairs", pairs.len()),
            });
        }
        let words: Vec<u32> = pairs
            .iter()
            .flat_map(|pair| pair.iter().flat_map(|&v| [v as u32, (v >> 32) as u32]))
            .collect();
        let operands = self.owner.upload_owned(&words)?;
        let results = self
            .owner
            .zeroed_owned::<u32>(pairs.len() * BINARY64_RESULT_WORDS)?;
        self.owner.submit(
            &self.binary64,
            &[operands.buffer().reads(), results.buffer().writes()],
            Grid::linear(pairs.len() / 64, 64),
        )?;
        let mut flat = vec![0_u32; pairs.len() * BINARY64_RESULT_WORDS];
        self.owner.read_back(results.buffer(), &mut flat)?;
        out.clear();
        out.extend(flat.as_chunks::<BINARY64_RESULT_WORDS>().0.iter().copied());
        Ok(())
    }

    /// The device's F32 product, sum and `fma(a, b, -(a * b))` of each pair,
    /// as the kernel computes them. `pairs.len()` must be a positive multiple
    /// of 64.
    ///
    /// # Errors
    /// As [`Self::binary64_ops`].
    pub fn binary32_ops(
        &self,
        pairs: &[[f32; 2]],
        out: &mut Vec<[f32; 3]>,
    ) -> Result<(), CoreError> {
        if pairs.is_empty() || !pairs.len().is_multiple_of(64) {
            return Err(CoreError::LayoutMismatch {
                buffer: "binary32 operands",
                detail: format!("{} pairs", pairs.len()),
            });
        }
        let flat: Vec<f32> = pairs.iter().flatten().copied().collect();
        let operands = self.owner.upload_owned(&flat)?;
        let results = self.owner.zeroed_owned::<f32>(pairs.len() * 3)?;
        self.owner.submit(
            &self.binary32,
            &[operands.buffer().reads(), results.buffer().writes()],
            Grid::linear(pairs.len() / 64, 64),
        )?;
        let mut values = vec![0.0_f32; pairs.len() * 3];
        self.owner.read_back(results.buffer(), &mut values)?;
        out.clear();
        out.extend(values.as_chunks::<3>().0.iter().copied());
        Ok(())
    }
}

/// Parameter bytes per device shard, at most; [`MetalBackend::with_shard_slots`]
/// may also bound its slots. A command's kernels run one after another, one
/// per shard a batch touches, and each adds a fixed latency (about 0.2 ms on
/// the preset), so a full shard is large: 6,718 F32 (13,437 F16) genomes of
/// the preset's 9,988-parameter topology. Shards start at
/// [`INITIAL_SHARD_SLOTS`] (clamped to the shard's maximum slots) and grow by
/// powers of two up to `SHARD_BYTES` as higher arena slots arrive.
pub const SHARD_BYTES: u64 = 256 << 20;

/// Initial slot capacity allocated when a device shard is first created
/// (clamped to `geometry.slots_per_shard()`). Shards grow by powers of two up
/// to `geometry.slots_per_shard()` (`SHARD_BYTES`) as higher arena slots
/// arrive, so rare mutated topologies consume ~1 MiB instead of eagerly
/// reserving the full 256 MiB slab.
pub const INITIAL_SHARD_SLOTS: usize = 64;

/// Under a budget, a shard holds at most this fraction of what a full
/// batch's staging leaves of it (FL-043): room for the five catalog
/// members' first shards and three more.
pub const SHARD_SHARE: u64 = 8;

/// The host bytes one shard holds beside its occupants: its job list and
/// its places in a batch's touched shards and kernel bindings.
const SHARD_HOST_BYTES: u64 = 256;

/// Target allocated slot capacity for a shard accommodating `max_local` within
/// a geometry holding at most `slots_per_shard` slots.
fn target_shard_slots(max_local: usize, slots_per_shard: usize) -> usize {
    let needed = max_local.saturating_add(1);
    let rounded = needed
        .checked_next_power_of_two()
        .unwrap_or(slots_per_shard)
        .max(INITIAL_SHARD_SLOTS);
    rounded.min(slots_per_shard)
}

/// Compute `(element_count, total_charged_bytes, device_bytes)` for a shard
/// holding `slot_capacity` slots of stride `stride` in `dtype`.
fn shard_accounting(
    slot_capacity: usize,
    stride: u64,
    dtype: WeightDtype,
) -> Result<(usize, u64, u64), CoreError> {
    let cap_u64 = u64::try_from(slot_capacity).map_err(|_| CoreError::Overflow {
        quantity: "arena shard slots",
    })?;
    let elements_u64 = cap_u64.checked_mul(stride).ok_or(CoreError::Overflow {
        quantity: "arena shard elements",
    })?;
    let elements = usize::try_from(elements_u64).map_err(|_| CoreError::Overflow {
        quantity: "arena shard elements",
    })?;
    let device_bytes = elements_u64.saturating_mul(dtype.bytes());
    let total_bytes = device_bytes
        .saturating_add(bytes_for::<Option<(u32, GenomeId)>>(slot_capacity))
        .saturating_add(SHARD_HOST_BYTES);
    Ok((elements, total_bytes, device_bytes))
}

/// Allocate a zeroed device parameter buffer for `elements` elements of `dtype`.
fn allocate_shard_parameters(
    owner: &DeviceOwner,
    dtype: WeightDtype,
    elements: usize,
) -> Result<ShardParameters, CoreError> {
    match dtype {
        WeightDtype::F32 => owner
            .zeroed_owned::<f32>(elements)
            .map(ShardParameters::F32),
        // F16 slot stride is a multiple of 4 elements, so `elements` is
        // always even and fills whole `u32` words.
        WeightDtype::F16 => owner
            .zeroed_owned::<u32>(elements / 2)
            .map(ShardParameters::F16),
    }
}

/// Per-job finiteness filter for [`MetalBackend::place_and_stage`]: avoids
/// allocating or scanning an all-ones mask on the fused GPU sensor path.
#[derive(Clone, Copy)]
enum FiniteMask<'a> {
    AllFinite,
    Slice(&'a [u8]),
}

impl FiniteMask<'_> {
    #[inline]
    fn is_finite(self, index: usize) -> bool {
        match self {
            Self::AllFinite => true,
            Self::Slice(flags) => flags.get(index).copied().unwrap_or(0) != 0,
        }
    }

    #[inline]
    fn len_at_least(self, needed: usize) -> Result<(), CoreError> {
        if let Self::Slice(flags) = self
            && flags.len() < needed
        {
            return Err(CoreError::LayoutMismatch {
                buffer: "metal controller input flags",
                detail: format!(
                    "expected at least {needed} finite flags, got {}",
                    flags.len()
                ),
            });
        }
        Ok(())
    }
}

/// Highest `local` slot index in `&jobs[start_index..]` belonging to
/// `(topology_u32, shard_key)` whose shape, dtype, and parameter count match
/// the bucket and batch dimensions. Invoked only when a shard is created or
/// grown, so steady-state ticks pay zero scan overhead.
#[expect(
    clippy::too_many_arguments,
    reason = "filters lookahead by exact bucket geometry, dtype, and batch dimensions"
)]
fn batch_max_local_for_shard<J: JobView>(
    jobs: &[J],
    finite_flags: FiniteMask<'_>,
    start_index: usize,
    topology_u32: u32,
    shard_key: u64,
    slots_per_shard: u64,
    expected_dtype: WeightDtype,
    expected_len: u64,
    batch_dims: (usize, usize),
    initial_local: usize,
) -> usize {
    let Ok(max_possible) = usize::try_from(slots_per_shard) else {
        return initial_local;
    };
    if max_possible <= INITIAL_SHARD_SLOTS || initial_local.saturating_add(1) >= max_possible {
        return initial_local;
    }
    let Some(shard_base) = shard_key.checked_mul(slots_per_shard) else {
        return initial_local;
    };
    let shard_end = shard_base.checked_add(slots_per_shard);
    let mut max_local = initial_local;
    for (offset, job) in jobs[start_index..].iter().enumerate() {
        if !finite_flags.is_finite(start_index + offset) {
            continue;
        }
        let s = job.slot();
        if s.topology() != topology_u32 {
            continue;
        }
        let raw = s.slot();
        if raw < shard_base || shard_end.is_some_and(|end| raw >= end) {
            continue;
        }
        let controller = job.controller();
        let topo = controller.topology();
        if (topo.input_width(), topo.raw_output_width()) != batch_dims
            || controller.parameters().dtype() != expected_dtype
            || controller.parameters().len() as u64 != expected_len
        {
            continue;
        }
        if let Ok(local) = usize::try_from(raw - shard_base)
            && local > max_local
        {
            max_local = local;
            if max_local.saturating_add(1) >= max_possible {
                break;
            }
        }
    }
    max_local
}

/// Current device staging buffer occupancy, used by
/// [`pending_device_staging_bytes`] to reserve headroom before creating or
/// growing a parameter shard.
#[derive(Clone, Copy)]
struct StagingState {
    input_capacity: usize,
    output_capacity: usize,
    fault_capacity: usize,
    has_io_buffers: bool,
    has_dims: bool,
}

/// Additional device bytes `MetalBackend::hold` and `dispatch_staged` will
/// allocate for a batch of at most `batch_jobs` jobs of `batch_dims` beyond
/// what the backend's staging buffers currently hold. Reserving this delta in
/// `choose_fitting_capacity` ensures a parameter shard never consumes the last
/// bytes of a tight `DeviceOwner` limit and causes `hold()` to fail later.
fn pending_device_staging_bytes(
    batch_jobs: usize,
    batch_dims: (usize, usize),
    state: StagingState,
    cur_shard_job_cap: usize,
) -> u64 {
    let (input_width, output_width) = batch_dims;
    let dims_delta = if state.has_dims {
        0
    } else {
        2 * size_of::<u32>() as u64
    };
    let need_inputs = batch_jobs.saturating_mul(input_width);
    let need_outputs = batch_jobs.saturating_mul(output_width);
    let io_delta = if state.has_io_buffers
        && batch_jobs <= state.fault_capacity
        && need_inputs <= state.input_capacity
        && need_outputs <= state.output_capacity
    {
        0
    } else {
        let organisms = batch_jobs
            .checked_next_power_of_two()
            .unwrap_or(batch_jobs)
            .max(256);
        let new_elems = organisms
            .saturating_mul(input_width)
            .max(need_inputs)
            .saturating_add(organisms.saturating_mul(output_width).max(need_outputs))
            .saturating_add(organisms);
        let new_bytes = (new_elems as u64).saturating_mul(size_of::<f32>() as u64);
        let old_bytes = if state.has_io_buffers {
            let old_elems = state
                .input_capacity
                .saturating_add(state.output_capacity)
                .saturating_add(state.fault_capacity);
            (old_elems as u64).saturating_mul(size_of::<f32>() as u64)
        } else {
            0
        };
        new_bytes.saturating_sub(old_bytes)
    };
    let shard_jobs_delta = if cur_shard_job_cap > 0 && batch_jobs <= cur_shard_job_cap {
        0
    } else {
        let cap = batch_jobs
            .checked_next_power_of_two()
            .unwrap_or(batch_jobs)
            .max(64);
        let new_bytes = (cap as u64)
            .saturating_mul(JOB_WORDS as u64)
            .saturating_mul(size_of::<u32>() as u64);
        let old_bytes = (cur_shard_job_cap as u64)
            .saturating_mul(JOB_WORDS as u64)
            .saturating_mul(size_of::<u32>() as u64);
        new_bytes.saturating_sub(old_bytes)
    };
    dims_delta
        .saturating_add(io_delta)
        .saturating_add(shard_jobs_delta)
}

/// Pick the largest power-of-two (or full-shard) slot capacity between
/// `target_shard_slots(local, slots_per_shard)` and
/// `target_shard_slots(batch_max_local, slots_per_shard)` that fits both
/// `budget_bytes` and `owner_limit`.
#[expect(
    clippy::too_many_arguments,
    reason = "self-contained shard capacity admission against both backend and device budgets"
)]
fn choose_fitting_capacity(
    local: usize,
    batch_max_local: usize,
    slots_per_shard: usize,
    stride: u64,
    dtype: WeightDtype,
    held_base: u64,
    staging: u64,
    budget_bytes: u64,
    owner_usage_base: u64,
    owner_limit: u64,
) -> Result<Option<(usize, usize, u64, u64)>, CoreError> {
    let min_cap = target_shard_slots(local, slots_per_shard);
    let mut cap = target_shard_slots(batch_max_local.max(local), slots_per_shard);
    loop {
        let (elements, total_bytes, device_bytes) = shard_accounting(cap, stride, dtype)?;
        let fits_budget = held_base
            .saturating_add(total_bytes)
            .saturating_add(staging)
            <= budget_bytes;
        let fits_owner = owner_usage_base.saturating_add(device_bytes) <= owner_limit;
        if fits_budget && fits_owner {
            return Ok(Some((cap, elements, total_bytes, device_bytes)));
        }
        if cap <= min_cap {
            return Ok(None);
        }
        let next = if cap.is_power_of_two() {
            cap / 2
        } else {
            1_usize << (usize::BITS - 1 - cap.leading_zeros())
        };
        cap = next.max(min_cap);
    }
}

/// Host snapshot of an existing shard's parameter buffer used to preserve all
/// `0..old_cap` resident weights bit-for-bit across power-of-two shard growth.
enum ShardSnapshot {
    F32(Vec<f32>),
    F16(Vec<u32>),
}

impl ShardSnapshot {
    fn read_from(
        owner: &DeviceOwner,
        parameters: &ShardParameters,
        old_elements: usize,
    ) -> Result<Self, CoreError> {
        match parameters {
            ShardParameters::F32(buf) => {
                let mut copy = Vec::new();
                copy.try_reserve_exact(old_elements)
                    .map_err(|_| CoreError::AllocationFailed {
                        buffer: "metal shard growth copy",
                        bytes: bytes_for::<f32>(old_elements),
                    })?;
                copy.resize(old_elements, 0.0);
                owner.read_back(buf.buffer(), &mut copy)?;
                Ok(Self::F32(copy))
            }
            ShardParameters::F16(buf) => {
                let old_words = old_elements / 2;
                let mut copy = Vec::new();
                copy.try_reserve_exact(old_words)
                    .map_err(|_| CoreError::AllocationFailed {
                        buffer: "metal shard growth copy",
                        bytes: bytes_for::<u32>(old_words),
                    })?;
                copy.resize(old_words, 0);
                owner.read_back(buf.buffer(), &mut copy)?;
                Ok(Self::F16(copy))
            }
        }
    }

    fn write_to(&self, owner: &DeviceOwner, parameters: &ShardParameters) -> Result<(), CoreError> {
        match (self, parameters) {
            (Self::F32(copy), ShardParameters::F32(buf)) => {
                owner.write_slice(buf.buffer(), 0, copy)
            }
            (Self::F16(copy), ShardParameters::F16(buf)) => {
                owner.write_slice(buf.buffer(), 0, copy)
            }
            _ => Err(CoreError::StateConflict {
                operation: "grow metal shard",
                detail: "shard parameter dtype changed during growth".to_owned(),
            }),
        }
    }
}

/// The most a batch's staging holds, device and host, for at most
/// `organisms` jobs over `shards` shards (FL-043): the per-organism device
/// buffers (bounded by [`MAX_SENSOR_WIDTH`] and [`MAX_CONTROLLER_OUTPUT_WIDTH`]),
/// a power of two of at least 256 rows; the 2-word `dims` uniform buffer;
/// each shard's job words, a power of two of at least 64 jobs; and the host's
/// staged inputs, outputs, fault flags, dispatch lists and job words, which
/// grow by doubling.
#[must_use]
pub const fn staging_bytes(organisms: u64, shards: u64) -> u64 {
    let rows = match organisms.checked_next_power_of_two() {
        Some(rows) if rows < 256 => 256,
        Some(rows) => rows,
        None => u64::MAX,
    };
    let row = ((MAX_SENSOR_WIDTH + MAX_CONTROLLER_OUTPUT_WIDTH + 1) * size_of::<f32>()) as u64;
    let words = (JOB_WORDS * size_of::<u32>()) as u64;
    let dims = (2 * size_of::<u32>()) as u64;
    let device = rows
        .saturating_mul(row)
        .saturating_add(dims)
        .saturating_add(
            organisms
                .saturating_mul(2)
                .saturating_add(shards.saturating_mul(64))
                .saturating_mul(words),
        );
    let host = organisms
        .saturating_mul(2)
        .saturating_mul(row + words + 2 * size_of::<usize>() as u64);
    device.saturating_add(host)
}

/// A shard's parameters on the device, in its bucket's weight dtype.
enum ShardParameters {
    F32(Owned<f32>),
    /// Binary16 values two to a word, the even element in the low half: the
    /// kernel reads the buffer as `half`. `ShardGeometry::fitting_for_dtype`
    /// pads every F16 slot stride to a multiple of 4 elements, so slots never
    /// share a word and always start at a `half4` boundary (Trap A).
    F16(Owned<u32>),
}

impl ShardParameters {
    /// The buffer, bound for a kernel to read.
    fn reads(&self) -> Binding {
        match self {
            Self::F32(values) => values.buffer().reads(),
            Self::F16(words) => words.buffer().reads(),
        }
    }
}

/// One shard of a topology's slots on the device: starts at
/// [`INITIAL_SHARD_SLOTS`] (clamped to `geometry.slots_per_shard()`), grows by
/// powers of two up to `geometry.slots_per_shard()` (`SHARD_BYTES`) as higher
/// slots arrive, and stays resident until every occupant retires
/// (`release_slots`, FL-043) or `forget` drops it.
struct DeviceShard {
    parameters: ShardParameters,
    /// Each allocated slot's uploaded occupant, its generation and genome, or
    /// `None` before its first upload or after retirement. Length equals
    /// `slot_capacity`.
    occupants: Vec<Option<(u32, GenomeId)>>,
    /// Currently allocated slot capacity (`<= geometry.slots_per_shard()`).
    slot_capacity: usize,
    /// Live uploaded occupants in `occupants`.
    live_count: usize,
    /// Exact bytes charged to `MetalBackend::held` for this shard's current
    /// `slot_capacity`.
    bytes: u64,
    /// This shard's job words for the batch, and their capacity in jobs.
    jobs: Option<Owned<u32>>,
    job_capacity: usize,
    staged: Vec<u32>,
    /// Lazily allocated resident sensing traits (`slot_capacity * FUSED_TRAIT_WORDS`
    /// u32) for fused GPU sensing, invalidated when the shard grows.
    traits: Option<Owned<u32>>,
    /// Uploaded sensing trait occupants matching `traits`; empty until `traits`
    /// is allocated.
    trait_occupants: Vec<Option<(u32, GenomeId)>>,
    /// `(finest_scale.to_bits(), levels)` for which `trait_occupants` were packed.
    trait_pyramid_key: Option<(u64, u32)>,
    /// Per-shard fused sensor jobs `[shard_count, job_base, row, local_slot, ...]`.
    sense_jobs: Option<Owned<u32>>,
    sense_job_capacity: usize,
    sense_jobs_staged: Vec<u32>,
}

/// Dense direct-indexed shard slots below this threshold (`0..256` covers
/// over 3.4M F16 genomes per topology with zero hashing); higher sparse shard
/// IDs (such as synthetic `slot >= 1 << 40` tests) fall back to `HashMap`.
const DENSE_SHARDS: usize = 256;

/// Per-topology shard map with O(1) direct indexing for normal arena shards
/// and a sparse `HashMap` fallback for arbitrary 64-bit shard IDs.
#[derive(Default)]
struct ShardTable {
    dense: Vec<Option<DeviceShard>>,
    sparse: HashMap<u64, DeviceShard>,
}

impl ShardTable {
    fn get(&self, key: u64) -> Option<&DeviceShard> {
        if let Ok(index) = usize::try_from(key)
            && index < DENSE_SHARDS
        {
            return self.dense.get(index).and_then(Option::as_ref);
        }
        self.sparse.get(&key)
    }

    fn get_mut(&mut self, key: u64) -> Option<&mut DeviceShard> {
        if let Ok(index) = usize::try_from(key)
            && index < DENSE_SHARDS
        {
            return self.dense.get_mut(index).and_then(Option::as_mut);
        }
        self.sparse.get_mut(&key)
    }

    fn insert(&mut self, key: u64, shard: DeviceShard) -> &mut DeviceShard {
        if let Ok(index) = usize::try_from(key)
            && index < DENSE_SHARDS
        {
            if self.dense.len() <= index {
                self.dense.resize_with(index + 1, || None);
            }
            return self.dense[index].insert(shard);
        }
        match self.sparse.entry(key) {
            Entry::Occupied(mut entry) => {
                entry.insert(shard);
                entry.into_mut()
            }
            Entry::Vacant(entry) => entry.insert(shard),
        }
    }

    fn remove(&mut self, key: u64) -> Option<DeviceShard> {
        if let Ok(index) = usize::try_from(key)
            && index < DENSE_SHARDS
        {
            return self.dense.get_mut(index).and_then(Option::take);
        }
        self.sparse.remove(&key)
    }

    fn len(&self) -> usize {
        self.dense.iter().flatten().count() + self.sparse.len()
    }

    fn values(&self) -> impl Iterator<Item = &DeviceShard> {
        self.dense.iter().flatten().chain(self.sparse.values())
    }

    fn values_mut(&mut self) -> impl Iterator<Item = &mut DeviceShard> {
        self.dense
            .iter_mut()
            .flatten()
            .chain(self.sparse.values_mut())
    }
}

/// One catalog member, as this backend first saw it.
struct DeviceBucket {
    topology: DenseTopology,
    /// The weight dtype of its first genome, which its shards hold; a job of
    /// another dtype is deferred.
    dtype: WeightDtype,
    /// Widest hidden layer of `topology`, selecting adaptive threadgroup size
    /// (`32` for `<= 64`, `64` for `> 64`).
    widest_hidden: usize,
    /// Validated packed hidden widths for the kernel's `jobs`
    /// buffer, cached once per topology; `None` for a shape the kernel refuses.
    shape_word: Option<u32>,
    /// `None` when not one slot fits a device shard: its jobs are deferred.
    geometry: Option<ShardGeometry>,
    shards: ShardTable,
}

/// Minimum batch size before parallelizing host `f64 -> f32` input narrowing
/// and `f32 -> RawOutputs` output unpacking.
const PARALLEL_INPUT_MIN_JOBS: usize = 2_048;

/// Maximum concurrent chunks used for host input narrowing and output unpacking.
const PARALLEL_INPUT_MAX_THREADS: usize = 8;

/// Maximum touched shards dispatched from stack storage in [`MetalBackend::evaluate`]
/// without heap allocation for bindings and [`Kernel`] descriptors.
/// `64` covers up to `64 × 13,437 ≈ 860k` F16 genomes per topology (`screenshot-world`'s
/// `640k` population ceiling uses at most 48 shards).
const INLINE_SHARDS: usize = 64;

/// Fixed per-topology intra-batch pointer cache slots (`0..8` covers the entire
/// 5-topology catalog with zero heap allocation and eliminates repeated
/// `DenseTopology` `Vec` equality comparisons on interleaved mutated worlds).
const TOPO_CACHE_SLOTS: usize = 8;

/// Uniform metadata view over [`ControllerJob`] and [`FlatControllerJob`] so
/// resident placement and per-shard staging share one zero-duplication core.
trait JobView {
    fn genome(&self) -> GenomeId;
    fn slot(&self) -> ArenaSlot;
    fn controller(&self) -> ReferenceController<'_>;
}

impl JobView for ControllerJob<'_> {
    #[inline]
    fn genome(&self) -> GenomeId {
        self.genome
    }

    #[inline]
    fn slot(&self) -> ArenaSlot {
        self.slot
    }

    #[inline]
    fn controller(&self) -> ReferenceController<'_> {
        self.controller
    }
}

impl JobView for FlatControllerJob<'_> {
    #[inline]
    fn genome(&self) -> GenomeId {
        self.genome
    }

    #[inline]
    fn slot(&self) -> ArenaSlot {
        self.slot
    }

    #[inline]
    fn controller(&self) -> ReferenceController<'_> {
        self.controller
    }
}

impl JobView for SensedControllerJob<'_> {
    #[inline]
    fn genome(&self) -> GenomeId {
        self.genome
    }

    #[inline]
    fn slot(&self) -> ArenaSlot {
        self.slot
    }

    #[inline]
    fn controller(&self) -> ReferenceController<'_> {
        self.controller
    }
}

/// Cached host parallelism for `MetalBackend` staging when the caller did not
/// pass an explicit world worker budget via [`MetalBackend::set_staging_workers`].
static DEFAULT_STAGING_WORKERS: OnceLock<usize> = OnceLock::new();

fn default_staging_workers() -> usize {
    *DEFAULT_STAGING_WORKERS.get_or_init(|| {
        std::thread::available_parallelism()
            .map_or(4, usize::from)
            .clamp(1, PARALLEL_INPUT_MAX_THREADS)
    })
}

/// Active host write lease cached for one device parameter shard during
/// `place_and_stage` so multi-birth ticks amortize table-mutex / `Arc` lease
/// churn across consecutive uploads to the same shard.
enum ShardWriteLease {
    F32(WriteLease<f32>),
    F16(WriteLease<u32>),
}

/// Batch state prepared on the caller's full CPU worker budget by
/// [`MetalBackend::stage_flat_f32`] and completed on the single off-CPU
/// overlap thread by [`MetalBackend::finish_staged_flat_f32`] (or split
/// across [`MetalBackend::submit_staged_flat_f32`] and
/// [`MetalBackend::collect_staged_flat_f32`]).
#[derive(Clone, Copy)]
struct StagedFlatBatch {
    jobs_len: usize,
    count: usize,
    input_width: usize,
    output_width: usize,
    all_dispatched: bool,
    submitted: bool,
}

/// Fused Phase-3 sensor + Phase-4 controller batch staged on the full CPU
/// worker budget by [`MetalBackend::stage_fused_sensed_v1`] and executed in
/// one chained Metal command buffer by
/// [`MetalBackend::finish_staged_fused_sensed_v1`].
#[derive(Clone, Copy)]
struct StagedFusedBatch {
    geom: FusedFieldGeometry,
    jobs_len: usize,
    count: usize,
    output_width: usize,
    all_dispatched: bool,
    dynamic_and_jobs_uploaded: bool,
}

/// [`MetalControllers`] behind the engine's controller port, with every
/// buffer resident (FL-026, plan §9.2). Each catalog member's genomes sit at
/// their arena slots ([`flife_neural::ArenaSlot`]) in that topology's device
/// shards, at most [`SHARD_BYTES`] to a shard and never more than a 32-bit word can
/// offset ([`flife_neural::ShardGeometry`]). A genome's parameters are
/// copied to the device once, the first time it is due, and kept until a
/// later occupant of its slot is copied over them; no parameter shard is
/// ever rebuilt from a batch. Each tick writes only the inputs and job words, and
/// runs one kernel per shard the batch touches, all in one command.
pub struct MetalBackend {
    controllers: MetalControllers,
    shard_slots: u64,
    budget: BackendBudget,
    /// Persistent `flife_core::pool` worker budget used for parallel input
    /// narrowing and output unpacking; matches the world's `cpu_workers` when
    /// constructed through [`ControllerChoice::backend`].
    staging_workers: usize,
    /// Shards made, and the bytes they hold, device and host.
    shard_count: u64,
    held: u64,
    buckets: Vec<Option<DeviceBucket>>,
    /// Per-organism buffers and their element capacities.
    input_capacity: usize,
    output_capacity: usize,
    fault_capacity: usize,
    inputs: Option<Owned<f32>>,
    raw: Option<Owned<f32>>,
    faults: Option<Owned<u32>>,
    /// Two-word `[input_width, raw_output_width]` uniform buffer.
    dims: Option<Owned<u32>>,
    /// Last `[input_width, raw_output_width]` written to `dims`, avoiding a
    /// redundant per-tick mutex/RwLock uniform upload when dimensions are steady.
    cached_dims: Option<[u32; 2]>,
    /// Host staging, reused.
    staged_inputs: Vec<f32>,
    input_finite: Vec<u8>,
    dispatched: Vec<usize>,
    touched: Vec<(usize, u64)>,
    packed_f16: Vec<u32>,
    values: Vec<f32>,
    flags: Vec<u32>,
    uploads: u64,
    /// Pending flat-F32 batch staged by [`ControllerBackend::stage_flat_f32`].
    staged_flat: Option<StagedFlatBatch>,
    /// Lazily compiled fused Phase-3 sensor pipelines and buffers (`flife-ksj`).
    fused_sensors: Option<FusedSensors>,
    /// Reusable host staging for fused dynamic inputs and sensor readbacks.
    fused_dynamic_words: Vec<u32>,
    fused_accel_words: Vec<u32>,
    fused_fault_words: Vec<u32>,
    /// Pending fused sensed+controller batch staged by
    /// [`ControllerBackend::stage_fused_sensed_v1`].
    staged_fused: Option<StagedFusedBatch>,
    /// Geometry of the field snapshot already copied into `fused_sensors.field`
    /// by [`ControllerBackend::preupload_fused_field_v1`], consumed once by
    /// [`Self::finish_staged_fused_sensed_v1_inner`].
    preuploaded_field_geom: Option<FusedFieldGeometry>,
    /// Row count of the last full fused sensing + controller dispatch whose
    /// `field`, `moments_aos`, `dynamic`, `traits`, and `sense_jobs` remain
    /// resident for an immediate [`ControllerBackend::run_fused_chemistry_dots_v1`].
    last_fused_chem_ready: Option<usize>,
    /// The last batch's command: kernels run and device seconds.
    last_command: Option<(usize, f64)>,
}

impl std::fmt::Debug for MetalBackend {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("MetalBackend")
            .field("device", &self.controllers.device_name())
            .field("resident_genomes", &self.resident_genomes())
            .field("shards", &self.shards())
            .finish_non_exhaustive()
    }
}

impl MetalBackend {
    /// Open the default Metal device and compile the kernels.
    ///
    /// # Errors
    /// As [`MetalControllers::open`].
    pub fn open() -> Result<Self, CoreError> {
        Self::with_shard_slots(u64::MAX)
    }

    /// As [`MetalBackend::open`], with at most `shard_slots` slots to a
    /// shard (at least one), and still at most [`SHARD_BYTES`].
    ///
    /// # Errors
    /// As [`MetalControllers::open`].
    pub fn with_shard_slots(shard_slots: u64) -> Result<Self, CoreError> {
        Self::with_budget(shard_slots, BackendBudget::UNBOUNDED)
    }

    /// As [`MetalBackend::with_shard_slots`], holding at most `budget.bytes`
    /// device and host (FL-043, plan §19.4). Its owner refuses device bytes
    /// past it. A shard is at most a [`SHARD_SHARE`]th of what a batch of
    /// `budget.organisms` jobs leaves for parameters, and one that would
    /// leave too little for that batch's staging ([`staging_bytes`]) is not
    /// made: its jobs are deferred to the reference, which gives the same
    /// bits.
    ///
    /// The owner admits no more than the device's headroom as it opens
    /// ([`DeviceOwner::open`]), and a budget past it is cut to it, so the
    /// shards leave a batch's staging room on the device too
    /// ([`MetalBackend::budget`]). [`BackendBudget::UNBOUNDED`] is left
    /// whole, since its batches have no bound to stage for: its owner alone
    /// refuses past the headroom, and a shard it refuses is not made.
    ///
    /// # Errors
    /// As [`MetalControllers::open`].
    pub fn with_budget(shard_slots: u64, budget: BackendBudget) -> Result<Self, CoreError> {
        let owner = DeviceOwner::open(Limits {
            bytes: budget.bytes,
            leases_per_purpose: u32::MAX,
        })?;
        Self::with_owner(owner, shard_slots, budget)
    }

    /// As [`MetalBackend::with_budget`], sharing an existing [`DeviceOwner`]
    /// with the other Metal phase backends (`MetalField`, `MetalSensors`,
    /// `MetalUptake`, `MetalSettle`).
    ///
    /// # Errors
    /// As [`MetalControllers::with_owner`].
    pub fn with_owner(
        owner: DeviceOwner,
        shard_slots: u64,
        budget: BackendBudget,
    ) -> Result<Self, CoreError> {
        let controllers = MetalControllers::with_owner(owner)?;
        let budget = if budget == BackendBudget::UNBOUNDED {
            budget
        } else {
            BackendBudget {
                bytes: budget.bytes.min(controllers.owner().limits().bytes),
                ..budget
            }
        };
        Ok(Self {
            controllers,
            shard_slots: shard_slots.max(1),
            budget,
            staging_workers: default_staging_workers(),
            shard_count: 0,
            held: 0,
            buckets: Vec::new(),
            input_capacity: 0,
            output_capacity: 0,
            fault_capacity: 0,
            inputs: None,
            raw: None,
            faults: None,
            dims: None,
            cached_dims: None,
            staged_inputs: Vec::new(),
            input_finite: Vec::new(),
            dispatched: Vec::new(),
            touched: Vec::new(),
            packed_f16: Vec::new(),
            values: Vec::new(),
            flags: Vec::new(),
            uploads: 0,
            staged_flat: None,
            fused_sensors: None,
            fused_dynamic_words: Vec::new(),
            fused_accel_words: Vec::new(),
            fused_fault_words: Vec::new(),
            staged_fused: None,
            preuploaded_field_geom: None,
            last_fused_chem_ready: None,
            last_command: None,
        })
    }

    /// Pin the persistent `flife_core::pool` worker budget used for host input
    /// narrowing and output unpacking so this backend shares the world's single
    /// cached private worker pool (plan §3.4, §12.5).
    pub const fn set_staging_workers(&mut self, workers: NonZeroUsize) {
        self.staging_workers = workers.get();
    }

    /// Slots holding an uploaded genome. A dead genome's slot stays until a
    /// newborn takes it, so this follows each topology's peak live count.
    #[must_use]
    pub fn resident_genomes(&self) -> usize {
        self.buckets
            .iter()
            .flatten()
            .flat_map(|bucket| bucket.shards.values())
            .map(|shard| shard.occupants.iter().flatten().count())
            .sum()
    }

    /// Device shards across every topology.
    #[must_use]
    pub fn shards(&self) -> usize {
        self.buckets
            .iter()
            .flatten()
            .map(|bucket| bucket.shards.len())
            .sum()
    }

    /// Genomes copied to the device since the backend was opened or last
    /// forgot: once per genome while it lives, however often it is due.
    #[must_use]
    pub const fn uploads(&self) -> u64 {
        self.uploads
    }

    /// What it holds at most: the budget it was made with, cut to the
    /// device's headroom as it opened ([`MetalBackend::with_budget`]).
    #[must_use]
    pub const fn budget(&self) -> BackendBudget {
        self.budget
    }

    /// The owner of every buffer this backend holds.
    #[must_use]
    pub const fn owner(&self) -> &DeviceOwner {
        self.controllers.owner()
    }

    /// The last batch's command: the kernels it ran (one per shard it
    /// touched) and its command buffer's time on the device, in seconds.
    /// `None` before the first batch and after a batch that dispatched
    /// nothing.
    #[must_use]
    pub const fn last_command(&self) -> Option<(usize, f64)> {
        self.last_command
    }

    /// The bucket serving `job` inside `buckets`, made on its topology's first
    /// job; `None` for a job it defers.
    fn bucket_in<'a>(
        buckets: &'a mut Vec<Option<DeviceBucket>>,
        owner: &DeviceOwner,
        budget_share: u64,
        shard_slots: u64,
        job: &impl JobView,
    ) -> Result<Option<&'a mut DeviceBucket>, CoreError> {
        let Ok(index) = usize::try_from(job.slot().topology()) else {
            return Ok(None);
        };
        if buckets.len() <= index {
            let needed = index.checked_add(1).ok_or(CoreError::Overflow {
                quantity: "metal controller buckets",
            })?;
            let more = needed - buckets.len();
            reserve(buckets, more, "metal controller buckets")?;
            buckets.resize_with(needed, || None);
        }
        let controller = job.controller();
        let topology = controller.topology();
        let length = controller.parameters().len() as u64;
        let dtype = controller.parameters().dtype();
        let bucket = buckets[index].get_or_insert_with(|| {
            // A 32-bit job word offsets every element of a shard.
            let limit = (owner.max_buffer_bytes() as u64)
                .min(SHARD_BYTES)
                .min(budget_share)
                / dtype.bytes();
            let shape_word = usize::try_from(length)
                .ok()
                .and_then(|len| job_words(topology, len, 0, 0).ok())
                .map(|words| words[2]);
            let widest_hidden =
                topology.hidden_widths().iter().copied().max().unwrap_or(0) as usize;
            DeviceBucket {
                topology: topology.clone(),
                dtype,
                widest_hidden,
                shape_word,
                geometry: shape_word.and_then(|_| {
                    ShardGeometry::fitting_for_dtype(
                        length,
                        dtype,
                        limit.min(u64::from(u32::MAX)),
                        shard_slots,
                    )
                    .ok()
                }),
                shards: ShardTable::default(),
            }
        });
        let serves = bucket.shape_word.is_some()
            && bucket.topology == *topology
            && bucket.dtype == dtype
            && bucket
                .geometry
                .is_some_and(|geometry| geometry.parameters() == length);
        Ok(serves.then_some(bucket))
    }

    /// Place every finite, shaped job matching `batch_dims` into its resident
    /// device shard and stage per-shard job words in a single pass when no live
    /// slot is overwritten mid-batch; falls back to the two-pass reconciliation
    /// when an existing occupant is overwritten (handling duplicate slots in
    /// one batch identically to the reference contract).
    ///
    /// When `external_finite` is `Some`, finiteness flags are read directly
    /// from that caller-supplied slice (zero copy on the flat-F32 path);
    /// otherwise `self.input_finite` (populated by [`narrow_inputs`]) is used.
    ///
    /// Writes touched `(topology, shard)` keys into `self.touched` (sorted) and
    /// returns `(all_dispatched, dispatched_count)`. Populates `self.dispatched`
    /// lazily only when a job is skipped or an existing slot is overwritten,
    /// avoiding per-tick index-vector writes on steady-state full-dispatch ticks.
    #[expect(
        clippy::too_many_lines,
        reason = "single-pass placement and staging with duplicate-slot fallback and cached shard lease"
    )]
    fn place_and_stage<J: JobView + Sync>(
        &mut self,
        jobs: &[J],
        external_finite: Option<FiniteMask<'_>>,
        batch_dims: (usize, usize),
    ) -> Result<(bool, usize), CoreError> {
        if u32::try_from(jobs.len()).is_err() {
            return Err(CoreError::LayoutMismatch {
                buffer: "metal controller batch",
                detail: format!("batch size {} exceeds u32", jobs.len()),
            });
        }
        if self.staging_workers > 1
            && jobs.len() >= 4_096
            && self.shard_count > 0
            && let Some(done) = self.place_and_stage_parallel(jobs, external_finite, batch_dims)?
        {
            return Ok(done);
        }
        let Self {
            controllers,
            shard_slots,
            budget,
            staging_workers,
            shard_count,
            held,
            buckets,
            input_capacity,
            output_capacity,
            fault_capacity,
            inputs,
            raw,
            faults,
            dims,
            input_finite,
            dispatched,
            touched,
            packed_f16: packed,
            uploads,
            ..
        } = self;
        let workers = *staging_workers;
        let staging_state = StagingState {
            input_capacity: *input_capacity,
            output_capacity: *output_capacity,
            fault_capacity: *fault_capacity,
            has_io_buffers: inputs.is_some() && raw.is_some() && faults.is_some(),
            has_dims: dims.is_some(),
        };
        let finite_flags = external_finite.unwrap_or(FiniteMask::Slice(input_finite.as_slice()));
        finite_flags.len_at_least(jobs.len())?;
        let owner = &controllers.owner;
        let budget = *budget;
        let shard_slots = *shard_slots;
        for bucket in buckets.iter_mut().flatten() {
            for shard in bucket.shards.values_mut() {
                shard.staged.clear();
            }
        }
        dispatched.clear();
        touched.clear();
        let mut dispatched_count = 0_usize;
        let mut tracking_dispatched = false;
        let mut overwrote_existing = false;
        let mut all_dispatched = true;
        let budget_share = match budget.bytes {
            u64::MAX => u64::MAX,
            bytes => bytes.saturating_sub(staging_bytes(budget.organisms, 0)) / SHARD_SHARE,
        };
        // Safe intra-batch per-topology cache: every `&'a DenseTopology`
        // borrowed inside `jobs` stays alive and immutable for the whole call,
        // so an equal pointer with matching bucket index, dtype, and parameter
        // count skips repeating `DenseTopology`'s `Vec` equality comparisons
        // even when mutated topologies interleave across organisms.
        let mut cached_topos: [Option<(*const DenseTopology, WeightDtype, u64)>; TOPO_CACHE_SLOTS] =
            [None; TOPO_CACHE_SLOTS];
        let mut cached_topo_overflow: Option<(usize, *const DenseTopology, WeightDtype, u64)> =
            None;
        // Per-topology division-free shard range cache `(shard, base_slot, end_slot)`
        // eliminating per-organism 64-bit integer divisions on multi-shard worlds.
        let mut cached_shard_ranges: [Option<(u64, u64, u64)>; TOPO_CACHE_SLOTS] =
            [None; TOPO_CACHE_SLOTS];
        let mut cached_shard_overflow: Option<(usize, u64, u64, u64)> = None;
        // Cached write lease for the shard currently receiving newborn uploads;
        // at most one lease is held at a time and it is dropped before any
        // new shard allocation or before `place_and_stage` returns.
        let mut active_lease: Option<(usize, u64, ShardWriteLease)> = None;

        // Bounded 2 MiB multi-shard wave buffer for parallel AoSoA binary16
        // packing on bulk F16 uploads (tick-1 initial placement and large
        // birth bursts). Grouping across shards is critical because spatial
        // Pass 1 interleaves arena slots across all device shards.
        const F16_WAVE_MAX_WORDS: usize = 524_288;
        const F16_WAVE_MIN_PARALLEL: usize = 8;
        struct PendingF16 {
            topology: usize,
            shard_key: u64,
            job_index: usize,
            local: usize,
            word_offset: usize,
            word_count: usize,
            own: (u32, GenomeId),
        }
        let mut pending_f16: Vec<PendingF16> = Vec::new();
        let mut pending_f16_words = 0_usize;
        let mut wave_buf: Vec<u32> = Vec::new();
        let flush_f16_wave = |buckets: &mut [Option<DeviceBucket>],
                              active_lease: &mut Option<(usize, u64, ShardWriteLease)>,
                              pending: &mut Vec<PendingF16>,
                              pending_words: &mut usize,
                              wave_buf: &mut Vec<u32>,
                              packed: &mut Vec<u32>,
                              uploads: &mut u64|
         -> Result<(), CoreError> {
            if pending.is_empty() {
                *pending_words = 0;
                return Ok(());
            }
            let total_words = *pending_words;
            let use_parallel = pending.len() >= F16_WAVE_MIN_PARALLEL
                && workers > 1
                && (wave_buf.capacity() >= total_words
                    || wave_buf
                        .try_reserve_exact(total_words.saturating_sub(wave_buf.len()))
                        .is_ok());
            if use_parallel {
                // Pre-size reusable single-genome `packed` scratch to the wave's
                // widest topology so subsequent steady-state newborn uploads
                // never reallocate and `resident_bytes()` matches serial mode.
                let max_words = pending
                    .iter()
                    .map(|item| item.word_count)
                    .max()
                    .unwrap_or(0);
                if packed.capacity() < max_words {
                    packed.clear();
                    reserve(packed, max_words, "metal binary16 words")?;
                }
                wave_buf.resize(total_words, 0);
                struct PackTask<'a> {
                    topology: &'a DenseTopology,
                    values: &'a [flife_core::binary16::F16],
                    dst: &'a mut [u32],
                }
                let mut tasks: Vec<PackTask<'_>> = Vec::with_capacity(pending.len());
                let mut slice_ranges: Vec<(usize, usize)> = Vec::with_capacity(pending.len());
                let mut rem = &mut wave_buf[..total_words];
                let mut buf_cursor = 0_usize;
                for item in pending.iter() {
                    let ctrl = jobs[item.job_index].controller();
                    let Weights::F16(values) = ctrl.parameters() else {
                        return Err(CoreError::StateConflict {
                            operation: "metal binary16 wave upload",
                            detail: "non-F16 job queued in F16 upload wave".to_owned(),
                        });
                    };
                    let (dst, next) = rem.split_at_mut(item.word_count);
                    rem = next;
                    slice_ranges.push((buf_cursor, buf_cursor + item.word_count));
                    buf_cursor += item.word_count;
                    tasks.push(PackTask {
                        topology: ctrl.topology(),
                        values,
                        dst,
                    });
                }
                flife_core::pool::try_parallel_tasks(
                    workers,
                    "pack metal f16 weights",
                    &mut tasks,
                    |_, task| {
                        let written =
                            pack_f16_for_metal_into(task.topology, task.values, task.dst)?;
                        if written != task.dst.len() {
                            return Err(CoreError::LayoutMismatch {
                                buffer: "metal binary16 words",
                                detail: format!(
                                    "packed {written} words into {}-word slot",
                                    task.dst.len()
                                ),
                            });
                        }
                        Ok(())
                    },
                )?;
                // Group packed writes by `(topology, shard_key)` so each shard
                // acquires its write lease and buffer `RwLock` at most once per
                // wave even when spatial Pass 1 interleaves slots across shards.
                let mut order: Vec<usize> = (0..pending.len()).collect();
                order.sort_by_key(|&i| {
                    let item = &pending[i];
                    (item.topology, item.shard_key, item.word_offset, i)
                });
                let mut writes: Vec<(usize, &[u32])> = Vec::with_capacity(pending.len());
                let mut pos = 0_usize;
                while pos < order.len() {
                    let first = &pending[order[pos]];
                    let (g_topo, g_shard) = (first.topology, first.shard_key);
                    let mut end = pos + 1;
                    while end < order.len() {
                        let next_item = &pending[order[end]];
                        if next_item.topology != g_topo || next_item.shard_key != g_shard {
                            break;
                        }
                        end += 1;
                    }
                    let reuse_lease = matches!(
                        active_lease.as_ref(),
                        Some((lt, ls, ShardWriteLease::F16(_))) if *lt == g_topo && *ls == g_shard
                    );
                    if !reuse_lease {
                        drop(active_lease.take());
                        let lease_buf = buckets
                            .get(g_topo)
                            .and_then(Option::as_ref)
                            .and_then(|b| b.shards.get(g_shard))
                            .and_then(|s| match &s.parameters {
                                ShardParameters::F16(words) => Some(words.buffer()),
                                ShardParameters::F32(_) => None,
                            })
                            .ok_or_else(|| CoreError::StateConflict {
                                operation: "metal binary16 wave upload",
                                detail: format!("missing F16 shard ({g_topo}, {g_shard})"),
                            })?;
                        *active_lease = Some((
                            g_topo,
                            g_shard,
                            ShardWriteLease::F16(owner.write(lease_buf)?),
                        ));
                    }
                    let Some((_, _, ShardWriteLease::F16(lease))) = active_lease.as_mut() else {
                        return Err(CoreError::StateConflict {
                            operation: "metal binary16 wave upload",
                            detail: "active write lease is not F16".to_owned(),
                        });
                    };
                    writes.clear();
                    for &idx in &order[pos..end] {
                        let (s, e) = slice_ranges[idx];
                        writes.push((pending[idx].word_offset, &wave_buf[s..e]));
                    }
                    lease.write_many(&writes)?;
                    pos = end;
                }
            } else {
                for item in pending.iter() {
                    let reuse_lease = matches!(
                        active_lease.as_ref(),
                        Some((lt, ls, ShardWriteLease::F16(_)))
                            if *lt == item.topology && *ls == item.shard_key
                    );
                    if !reuse_lease {
                        drop(active_lease.take());
                        let lease_buf = buckets
                            .get(item.topology)
                            .and_then(Option::as_ref)
                            .and_then(|b| b.shards.get(item.shard_key))
                            .and_then(|s| match &s.parameters {
                                ShardParameters::F16(words) => Some(words.buffer()),
                                ShardParameters::F32(_) => None,
                            })
                            .ok_or_else(|| CoreError::StateConflict {
                                operation: "metal binary16 wave upload",
                                detail: format!(
                                    "missing F16 shard ({}, {})",
                                    item.topology, item.shard_key
                                ),
                            })?;
                        *active_lease = Some((
                            item.topology,
                            item.shard_key,
                            ShardWriteLease::F16(owner.write(lease_buf)?),
                        ));
                    }
                    let Some((_, _, ShardWriteLease::F16(lease))) = active_lease.as_mut() else {
                        return Err(CoreError::StateConflict {
                            operation: "metal binary16 wave upload",
                            detail: "active write lease is not F16".to_owned(),
                        });
                    };
                    let ctrl = jobs[item.job_index].controller();
                    let Weights::F16(values) = ctrl.parameters() else {
                        return Err(CoreError::StateConflict {
                            operation: "metal binary16 wave upload",
                            detail: "non-F16 job queued in F16 upload wave".to_owned(),
                        });
                    };
                    pack_f16_for_metal(ctrl.topology(), values, packed)?;
                    lease.write(item.word_offset, packed)?;
                }
            }
            for item in pending.drain(..) {
                if let Some(shard) = buckets
                    .get_mut(item.topology)
                    .and_then(Option::as_mut)
                    .and_then(|b| b.shards.get_mut(item.shard_key))
                    && let Some(occ) = shard.occupants.get_mut(item.local)
                {
                    if occ.replace(item.own).is_none() {
                        shard.live_count += 1;
                    }
                    *uploads += 1;
                }
            }
            *pending_words = 0;
            Ok(())
        };

        for (index, job) in jobs.iter().enumerate() {
            if !finite_flags.is_finite(index) {
                all_dispatched = false;
                continue;
            }
            let controller = job.controller();
            let job_topo = controller.topology();
            if (job_topo.input_width(), job_topo.raw_output_width()) != batch_dims {
                all_dispatched = false;
                continue;
            }
            let slot = job.slot();
            let Ok(topology) = usize::try_from(slot.topology()) else {
                all_dispatched = false;
                continue;
            };
            let job_dtype = controller.parameters().dtype();
            let job_len = controller.parameters().len() as u64;
            let job_ptr = std::ptr::from_ref(job_topo);
            let hit_cache = if topology < TOPO_CACHE_SLOTS {
                matches!(
                    cached_topos[topology],
                    Some((ptr, dt, len))
                        if std::ptr::eq(ptr, job_ptr) && dt == job_dtype && len == job_len
                )
            } else {
                matches!(
                    cached_topo_overflow,
                    Some((idx, ptr, dt, len))
                        if idx == topology
                            && std::ptr::eq(ptr, job_ptr)
                            && dt == job_dtype
                            && len == job_len
                )
            };
            let Some(bucket) = (if hit_cache {
                buckets.get_mut(topology).and_then(Option::as_mut)
            } else {
                let found = Self::bucket_in(buckets, owner, budget_share, shard_slots, job)?;
                if found.is_some() {
                    if topology < TOPO_CACHE_SLOTS {
                        cached_topos[topology] = Some((job_ptr, job_dtype, job_len));
                    } else {
                        cached_topo_overflow = Some((topology, job_ptr, job_dtype, job_len));
                    }
                }
                found
            }) else {
                all_dispatched = false;
                continue;
            };
            let (Some(geometry), Some(shape_word)) = (bucket.geometry, bucket.shape_word) else {
                all_dispatched = false;
                continue;
            };
            let dtype = bucket.dtype;
            let slots_per_shard = geometry.slots_per_shard();
            let stride = geometry.slot_stride_elements();
            let raw_slot = slot.slot();
            let (shard_key, local_u64, offset_u64) = if raw_slot < slots_per_shard {
                (0_u64, raw_slot, raw_slot * stride)
            } else if topology < TOPO_CACHE_SLOTS
                && let Some((cs, base, end)) = cached_shard_ranges[topology]
                && raw_slot >= base
                && raw_slot < end
            {
                let local = raw_slot - base;
                (cs, local, local * stride)
            } else if topology >= TOPO_CACHE_SLOTS
                && let Some((ct, cs, base, end)) = cached_shard_overflow
                && ct == topology
                && raw_slot >= base
                && raw_slot < end
            {
                let local = raw_slot - base;
                (cs, local, local * stride)
            } else {
                let at = geometry.locate(raw_slot);
                if let Some(base) = at.shard.checked_mul(slots_per_shard)
                    && let Some(end) = base.checked_add(slots_per_shard)
                {
                    if topology < TOPO_CACHE_SLOTS {
                        cached_shard_ranges[topology] = Some((at.shard, base, end));
                    } else {
                        cached_shard_overflow = Some((topology, at.shard, base, end));
                    }
                }
                (at.shard, at.slot_in_shard, at.offset)
            };
            let local = usize::try_from(local_u64).map_err(|_| CoreError::Overflow {
                quantity: "arena slot",
            })?;
            let slots_per_shard_usize =
                usize::try_from(slots_per_shard).map_err(|_| CoreError::Overflow {
                    quantity: "arena shard slots",
                })?;
            let needs_create_or_grow = match buckets
                .get(topology)
                .and_then(Option::as_ref)
                .and_then(|b| b.shards.get(shard_key))
            {
                None => Some(None),
                Some(shard) if local >= shard.slot_capacity => Some(Some(shard.slot_capacity)),
                Some(_) => None,
            };
            if needs_create_or_grow.is_some() && !pending_f16.is_empty() {
                flush_f16_wave(
                    buckets,
                    &mut active_lease,
                    &mut pending_f16,
                    &mut pending_f16_words,
                    &mut wave_buf,
                    packed,
                    uploads,
                )?;
            }
            if !pending_f16.is_empty()
                && pending_f16
                    .iter()
                    .any(|p| p.topology == topology && p.shard_key == shard_key && p.local == local)
            {
                flush_f16_wave(
                    buckets,
                    &mut active_lease,
                    &mut pending_f16,
                    &mut pending_f16_words,
                    &mut wave_buf,
                    packed,
                    uploads,
                )?;
            }
            let Some(bucket) = buckets.get_mut(topology).and_then(Option::as_mut) else {
                all_dispatched = false;
                continue;
            };
            if let Some(existing_cap) = needs_create_or_grow {
                active_lease = None;
                if local >= slots_per_shard_usize {
                    all_dispatched = false;
                    continue;
                }
                let batch_max_local = batch_max_local_for_shard(
                    jobs,
                    finite_flags,
                    index,
                    slot.topology(),
                    shard_key,
                    slots_per_shard,
                    dtype,
                    geometry.parameters(),
                    batch_dims,
                    local,
                );
                let owner_limit = owner.limits().bytes;
                if let Some(old_cap) = existing_cap {
                    // Grow an existing shard by powers of two, preserving all
                    // `0..old_cap` resident weights bit-for-bit.
                    let (old_elements, old_bytes, old_device_bytes, cur_shard_job_cap) =
                        match bucket.shards.get(shard_key) {
                            Some(shard) => {
                                let (old_elems, _, old_dev) =
                                    shard_accounting(old_cap, stride, dtype)?;
                                (
                                    old_elems,
                                    shard.bytes,
                                    old_dev,
                                    if shard.jobs.is_some() {
                                        shard.job_capacity
                                    } else {
                                        0
                                    },
                                )
                            }
                            None => {
                                all_dispatched = false;
                                continue;
                            }
                        };
                    let pending_staging = pending_device_staging_bytes(
                        jobs.len(),
                        batch_dims,
                        staging_state,
                        cur_shard_job_cap,
                    );
                    let staging = staging_bytes(budget.organisms, *shard_count);
                    let Some((new_cap, new_elements, new_bytes, new_device_bytes)) =
                        choose_fitting_capacity(
                            local,
                            batch_max_local,
                            slots_per_shard_usize,
                            stride,
                            dtype,
                            held.saturating_sub(old_bytes),
                            staging,
                            budget.bytes,
                            owner
                                .usage()
                                .bytes
                                .saturating_sub(old_device_bytes)
                                .saturating_add(pending_staging),
                            owner_limit,
                        )?
                    else {
                        all_dispatched = false;
                        continue;
                    };
                    let mut new_occupants = Vec::new();
                    new_occupants.try_reserve_exact(new_cap).map_err(|_| {
                        CoreError::AllocationFailed {
                            buffer: "metal controller slots",
                            bytes: bytes_for::<Option<(u32, GenomeId)>>(new_cap),
                        }
                    })?;
                    let snapshot = {
                        let Some(shard) = bucket.shards.get(shard_key) else {
                            all_dispatched = false;
                            continue;
                        };
                        new_occupants.extend_from_slice(&shard.occupants);
                        new_occupants.resize(new_cap, None);
                        ShardSnapshot::read_from(owner, &shard.parameters, old_elements)?
                    };
                    if owner.usage().bytes.saturating_add(new_device_bytes) <= owner_limit {
                        let new_parameters =
                            match allocate_shard_parameters(owner, dtype, new_elements) {
                                Ok(parameters) => parameters,
                                Err(CoreError::BudgetExhausted { .. }) => {
                                    all_dispatched = false;
                                    continue;
                                }
                                Err(error) => return Err(error),
                            };
                        snapshot.write_to(owner, &new_parameters)?;
                        if let Some(shard) = bucket.shards.get_mut(shard_key) {
                            shard.parameters = new_parameters;
                            shard.occupants = new_occupants;
                            shard.slot_capacity = new_cap;
                            shard.bytes = new_bytes;
                            shard.traits = None;
                            shard.trait_occupants.clear();
                            shard.trait_pyramid_key = None;
                            *held = held.saturating_sub(old_bytes).saturating_add(new_bytes);
                        }
                    } else if let Some(removed) = bucket.shards.remove(shard_key) {
                        // Tight device limit: release the old parameter buffer
                        // before allocating the larger replacement while
                        // preserving `staged`, `jobs`, `live_count`, and
                        // `occupants[0..old_cap]`.
                        let DeviceShard {
                            parameters: old_parameters,
                            occupants: _old_occupants,
                            slot_capacity: _,
                            live_count,
                            bytes: removed_bytes,
                            jobs: shard_jobs,
                            job_capacity,
                            staged,
                            traits: old_traits,
                            trait_occupants: _,
                            trait_pyramid_key: _,
                            sense_jobs,
                            sense_job_capacity,
                            sense_jobs_staged,
                        } = removed;
                        *held = held.saturating_sub(removed_bytes);
                        *shard_count = shard_count.saturating_sub(1);
                        drop(old_traits);
                        drop(old_parameters);
                        let new_parameters =
                            match allocate_shard_parameters(owner, dtype, new_elements) {
                                Ok(parameters) => parameters,
                                Err(CoreError::BudgetExhausted { .. }) => {
                                    if live_count > 0 || !staged.is_empty() {
                                        overwrote_existing = true;
                                    }
                                    all_dispatched = false;
                                    continue;
                                }
                                Err(error) => return Err(error),
                            };
                        snapshot.write_to(owner, &new_parameters)?;
                        *held = held.saturating_add(new_bytes);
                        *shard_count = shard_count.saturating_add(1);
                        bucket.shards.insert(
                            shard_key,
                            DeviceShard {
                                parameters: new_parameters,
                                occupants: new_occupants,
                                slot_capacity: new_cap,
                                live_count,
                                bytes: new_bytes,
                                jobs: shard_jobs,
                                job_capacity,
                                staged,
                                traits: None,
                                trait_occupants: Vec::new(),
                                trait_pyramid_key: None,
                                sense_jobs,
                                sense_job_capacity,
                                sense_jobs_staged,
                            },
                        );
                    }
                } else {
                    let pending_staging =
                        pending_device_staging_bytes(jobs.len(), batch_dims, staging_state, 0);
                    let staging = staging_bytes(budget.organisms, shard_count.saturating_add(1));
                    let Some((cap, elements, bytes, _device_bytes)) = choose_fitting_capacity(
                        local,
                        batch_max_local,
                        slots_per_shard_usize,
                        stride,
                        dtype,
                        *held,
                        staging,
                        budget.bytes,
                        owner.usage().bytes.saturating_add(pending_staging),
                        owner_limit,
                    )?
                    else {
                        all_dispatched = false;
                        continue;
                    };
                    let parameters = match allocate_shard_parameters(owner, dtype, elements) {
                        Ok(parameters) => parameters,
                        Err(CoreError::BudgetExhausted { .. }) => {
                            all_dispatched = false;
                            continue;
                        }
                        Err(error) => return Err(error),
                    };
                    let mut occupants = Vec::new();
                    occupants
                        .try_reserve_exact(cap)
                        .map_err(|_| CoreError::AllocationFailed {
                            buffer: "metal controller slots",
                            bytes: bytes_for::<Option<(u32, GenomeId)>>(cap),
                        })?;
                    occupants.resize(cap, None);
                    // Commit VRAM accounting atomically with shard insertion so
                    // an early `?` on a later write/reserve can never desync
                    // `held` or `shard_count` from `buckets`.
                    *held = held.saturating_add(bytes);
                    *shard_count = shard_count.saturating_add(1);
                    bucket.shards.insert(
                        shard_key,
                        DeviceShard {
                            parameters,
                            occupants,
                            slot_capacity: cap,
                            live_count: 0,
                            bytes,
                            jobs: None,
                            job_capacity: 0,
                            staged: Vec::new(),
                            traits: None,
                            trait_occupants: Vec::new(),
                            trait_pyramid_key: None,
                            sense_jobs: None,
                            sense_job_capacity: 0,
                            sense_jobs_staged: Vec::new(),
                        },
                    );
                }
            }
            let Some(shard) = bucket.shards.get_mut(shard_key) else {
                all_dispatched = false;
                continue;
            };
            let own = Some((slot.generation(), job.genome()));
            let Some(occupant) = shard.occupants.get_mut(local) else {
                all_dispatched = false;
                continue;
            };
            if *occupant != own {
                let offset = usize::try_from(offset_u64).map_err(|_| CoreError::Overflow {
                    quantity: "arena offset",
                })?;
                let dtype_matches = matches!(
                    (&shard.parameters, controller.parameters()),
                    (ShardParameters::F32(_), Weights::F32(_))
                        | (ShardParameters::F16(_), Weights::F16(_))
                );
                if !dtype_matches {
                    if occupant.take().is_some() {
                        shard.live_count = shard.live_count.saturating_sub(1);
                        overwrote_existing = true;
                    }
                    all_dispatched = false;
                    continue;
                }
                // The old occupant is gone before the new one is written, so a
                // failure leaves the slot empty, never mixed.
                if occupant.take().is_some() {
                    shard.live_count = shard.live_count.saturating_sub(1);
                    overwrote_existing = true;
                }
                if let (ShardParameters::F16(_), Weights::F16(values)) =
                    (&shard.parameters, controller.parameters())
                {
                    let word_count = values.len().div_ceil(2);
                    if workers > 1 && word_count <= F16_WAVE_MAX_WORDS {
                        if pending_f16_words.saturating_add(word_count) > F16_WAVE_MAX_WORDS {
                            flush_f16_wave(
                                buckets,
                                &mut active_lease,
                                &mut pending_f16,
                                &mut pending_f16_words,
                                &mut wave_buf,
                                packed,
                                uploads,
                            )?;
                        }
                        pending_f16.push(PendingF16 {
                            topology,
                            shard_key,
                            job_index: index,
                            local,
                            word_offset: offset / 2,
                            word_count,
                            own: (slot.generation(), job.genome()),
                        });
                        pending_f16_words += word_count;
                    } else {
                        let reuse_lease = matches!(
                            active_lease,
                            Some((lt, ls, _)) if lt == topology && ls == shard_key
                        );
                        if !reuse_lease {
                            drop(active_lease.take());
                            let ShardParameters::F16(words) = &shard.parameters else {
                                all_dispatched = false;
                                continue;
                            };
                            active_lease = Some((
                                topology,
                                shard_key,
                                ShardWriteLease::F16(owner.write(words.buffer())?),
                            ));
                        }
                        let Some((_, _, ShardWriteLease::F16(lease))) = active_lease.as_mut()
                        else {
                            all_dispatched = false;
                            continue;
                        };
                        pack_f16_for_metal(controller.topology(), values, packed)?;
                        lease.write(offset / 2, packed)?;
                        *occupant = own;
                        shard.live_count += 1;
                        *uploads += 1;
                    }
                } else {
                    let reuse_lease = matches!(
                        active_lease,
                        Some((lt, ls, _)) if lt == topology && ls == shard_key
                    );
                    if !reuse_lease {
                        drop(active_lease.take());
                        let lease = match &shard.parameters {
                            ShardParameters::F32(buffer) => {
                                ShardWriteLease::F32(owner.write(buffer.buffer())?)
                            }
                            ShardParameters::F16(words) => {
                                ShardWriteLease::F16(owner.write(words.buffer())?)
                            }
                        };
                        active_lease = Some((topology, shard_key, lease));
                    }
                    match (
                        active_lease.as_mut().map(|(_, _, lease)| lease),
                        controller.parameters(),
                    ) {
                        (Some(ShardWriteLease::F32(lease)), Weights::F32(values)) => {
                            lease.write(offset, values)?;
                        }
                        _ => {
                            all_dispatched = false;
                            continue;
                        }
                    }
                    *occupant = own;
                    shard.live_count += 1;
                    *uploads += 1;
                }
            }
            let Some(shard) = buckets
                .get_mut(topology)
                .and_then(Option::as_mut)
                .and_then(|b| b.shards.get_mut(shard_key))
            else {
                all_dispatched = false;
                continue;
            };
            let row = dispatched_count;
            dispatched_count += 1;
            if !all_dispatched || overwrote_existing {
                if !tracking_dispatched {
                    if dispatched.capacity() < jobs.len() {
                        reserve(dispatched, jobs.len(), "metal controller dispatch")?;
                    }
                    dispatched.extend(0..row);
                    tracking_dispatched = true;
                }
                dispatched.push(index);
            }
            if !overwrote_existing {
                let row_word = u32::try_from(row).map_err(|_| CoreError::Overflow {
                    quantity: "metal controller batch row",
                })?;
                let offset_word = u32::try_from(offset_u64).map_err(|_| CoreError::Overflow {
                    quantity: "metal controller parameter offset",
                })?;
                if shard.staged.is_empty() {
                    if touched.capacity() == touched.len() {
                        reserve(touched, 1, "metal controller shards")?;
                    }
                    touched.push((topology, shard_key));
                }
                if shard.staged.capacity() - shard.staged.len() < JOB_WORDS {
                    reserve(&mut shard.staged, JOB_WORDS, "metal jobs")?;
                }
                shard
                    .staged
                    .extend_from_slice(&[row_word, offset_word, shape_word]);
            }
        }
        flush_f16_wave(
            buckets,
            &mut active_lease,
            &mut pending_f16,
            &mut pending_f16_words,
            &mut wave_buf,
            packed,
            uploads,
        )?;
        drop(active_lease);

        if (!all_dispatched || overwrote_existing) && !tracking_dispatched && dispatched_count > 0 {
            if dispatched.capacity() < dispatched_count {
                reserve(dispatched, dispatched_count, "metal controller dispatch")?;
            }
            dispatched.extend(0..dispatched_count);
        }

        if overwrote_existing {
            // At least one live slot was overwritten during this batch; drop
            // any earlier job whose slot was evicted by a later job in the
            // same batch and rebuild per-shard job lists cleanly.
            touched.clear();
            for bucket in buckets.iter_mut().flatten() {
                for shard in bucket.shards.values_mut() {
                    shard.staged.clear();
                }
            }
            let candidates = std::mem::take(dispatched);
            for &index in &candidates {
                let Some(job) = jobs.get(index) else { continue };
                let slot = job.slot();
                let Ok(topology) = usize::try_from(slot.topology()) else {
                    all_dispatched = false;
                    continue;
                };
                let Some(bucket) = buckets.get_mut(topology).and_then(Option::as_mut) else {
                    all_dispatched = false;
                    continue;
                };
                let (Some(geometry), Some(shape_word)) = (bucket.geometry, bucket.shape_word)
                else {
                    all_dispatched = false;
                    continue;
                };
                let at = geometry.locate(slot.slot());
                let Some(shard) = bucket.shards.get_mut(at.shard) else {
                    all_dispatched = false;
                    continue;
                };
                let resident = usize::try_from(at.slot_in_shard)
                    .ok()
                    .and_then(|local| shard.occupants.get(local).copied())
                    .flatten()
                    == Some((slot.generation(), job.genome()));
                if !resident {
                    all_dispatched = false;
                    continue;
                }
                let row = dispatched.len();
                dispatched.push(index);
                let row_word = u32::try_from(row).map_err(|_| CoreError::Overflow {
                    quantity: "metal controller batch row",
                })?;
                let offset_word = u32::try_from(at.offset).map_err(|_| CoreError::Overflow {
                    quantity: "metal controller parameter offset",
                })?;
                if shard.staged.is_empty() {
                    if touched.capacity() == touched.len() {
                        reserve(touched, 1, "metal controller shards")?;
                    }
                    touched.push((topology, at.shard));
                }
                if shard.staged.capacity() - shard.staged.len() < JOB_WORDS {
                    reserve(&mut shard.staged, JOB_WORDS, "metal jobs")?;
                }
                shard
                    .staged
                    .extend_from_slice(&[row_word, offset_word, shape_word]);
            }
            dispatched_count = dispatched.len();
        }
        if touched.len() > 1 && !touched.is_sorted() {
            touched.sort_unstable();
        }
        Ok((all_dispatched, dispatched_count))
    }

    /// Steady-state parallel fast path for [`Self::place_and_stage`]: splits
    /// read-only occupant verification (Pass A) and per-shard `JOB_WORDS`
    /// emission (Pass B) across `self.staging_workers` on `flife_core::pool`,
    /// handling small batches of empty-slot newborns serially in between.
    ///
    /// Produces word-for-word identical `shard.staged` and `touched` lists to
    /// the serial loop with zero persistent memory overhead, and returns
    /// `Ok(None)` without mutating state whenever any non-steady edge case
    /// (nonfinite input, unallocated/undersized shard, eviction overwrite,
    /// mismatched dtype/dims, or bulk initial upload) requires the serial path.
    #[expect(
        clippy::too_many_lines,
        reason = "two-pass parallel resident placement and shard staging with zero-mutation fallback"
    )]
    fn place_and_stage_parallel<J: JobView + Sync>(
        &mut self,
        jobs: &[J],
        external_finite: Option<FiniteMask<'_>>,
        batch_dims: (usize, usize),
    ) -> Result<Option<(bool, usize)>, CoreError> {
        const MAX_FAST_NEWBORNS: usize = 64;

        struct FastTopoInfo {
            shards: parallel_shards::ShardIndex,
            dtype: WeightDtype,
            shape_word: u32,
            params: u64,
            slots_div: FastDivU64,
            stride: u64,
        }

        #[derive(Clone, Copy)]
        struct NewbornJob {
            job_idx: usize,
            active_shard: usize,
            local: usize,
            offset: u64,
        }

        let finite_flags =
            external_finite.unwrap_or(FiniteMask::Slice(self.input_finite.as_slice()));
        finite_flags.len_at_least(jobs.len())?;

        struct VerifyChunk<'a, J> {
            base: usize,
            jobs: &'a [J],
            finite: Option<&'a [u8]>,
            counts: Vec<usize>,
            newborns: Vec<NewbornJob>,
            fallback: bool,
        }
        struct EmitChunk<'a, J> {
            base: usize,
            jobs: &'a [J],
            shard_outs: Vec<&'a mut [u32]>,
        }

        let active_len = usize::try_from(self.shard_count).unwrap_or(usize::MAX);
        let workers = self.staging_workers.max(1);
        // Pay for every transient index entry, including holes in dense shard
        // tables. Sparse maps never allocate by their largest key.
        let topology_bytes =
            size_of::<Option<FastTopoInfo>>() + size_of::<Option<&DenseTopology>>();
        let shard_bytes = size_of::<(usize, u64)>()
            + size_of::<&[Option<(u32, GenomeId)>]>()
            + size_of::<(u64, usize)>()
            + size_of::<usize>();
        let dense_slots = self.buckets.iter().flatten().fold(0_usize, |sum, bucket| {
            sum.saturating_add(bucket.shards.dense.len())
        });
        let directory_bytes = self
            .buckets
            .len()
            .saturating_mul(topology_bytes)
            .saturating_add(active_len.saturating_mul(shard_bytes))
            .saturating_add(dense_slots.saturating_mul(size_of::<usize>()));
        let newborn_bytes = MAX_FAST_NEWBORNS * size_of::<NewbornJob>();
        let per_chunk = size_of::<VerifyChunk<'_, J>>()
            + size_of::<EmitChunk<'_, J>>()
            + size_of::<Vec<usize>>()
            + newborn_bytes;
        // A bounded backend may already hold staging retained from a previous
        // batch. Leave room for both its actual occupancy and the full staging
        // allowance used by normal shard admission, including this batch.
        let headroom = if self.budget.bytes == u64::MAX {
            u64::MAX
        } else {
            let staging = staging_bytes(
                self.budget.organisms.max(jobs.len() as u64),
                self.shard_count,
            );
            self.budget
                .bytes
                .saturating_sub(self.resident_bytes().max(self.held.saturating_add(staging)))
        };
        let chunk_count = parallel_shards::parallel_chunks(
            jobs.len(),
            workers,
            active_len,
            directory_bytes,
            newborn_bytes,
            per_chunk,
            headroom,
        );
        if chunk_count < 2 {
            return Ok(None);
        }
        let mut active_shards = Vec::with_capacity(active_len);
        let mut topo_info = Vec::with_capacity(self.buckets.len());
        for (topology, bucket_opt) in self.buckets.iter().enumerate() {
            let Some(bucket) = bucket_opt else {
                topo_info.push(None);
                continue;
            };
            let (Some(geometry), Some(shape_word)) = (bucket.geometry, bucket.shape_word) else {
                if bucket.shards.len() != 0 {
                    return Ok(None);
                }
                topo_info.push(None);
                continue;
            };
            let Some(slots_div) = FastDivU64::new(geometry.slots_per_shard()) else {
                return Ok(None);
            };
            let shards = parallel_shards::ShardIndex::new(
                topology,
                bucket.shards.dense.iter().map(Option::is_some),
                bucket.shards.sparse.keys().copied(),
                &mut active_shards,
            );
            topo_info.push(Some(FastTopoInfo {
                shards,
                dtype: bucket.dtype,
                shape_word,
                params: geometry.parameters(),
                slots_div,
                stride: geometry.slot_stride_elements(),
            }));
        }
        if active_shards.len() != active_len {
            return Ok(None);
        }
        let chunk_len = jobs.len().div_ceil(chunk_count);

        // Pass A (read-only on `&self.buckets`): verify inputs, topology, and
        // shard residency, count staged jobs per active shard, and collect any
        // empty-slot newborns.
        let (chunk_counts, newborns) = {
            let topo_refs: Vec<_> = self
                .buckets
                .iter()
                .map(|bucket| bucket.as_ref().map(|bucket| &bucket.topology))
                .collect();
            let mut occupant_slices = Vec::with_capacity(active_len);
            for &(topology, key) in &active_shards {
                let Some(shard) = self.buckets[topology]
                    .as_ref()
                    .and_then(|bucket| bucket.shards.get(key))
                else {
                    return Ok(None);
                };
                occupant_slices.push(shard.occupants.as_slice());
            }

            let finite_slice = match finite_flags {
                FiniteMask::AllFinite => None,
                FiniteMask::Slice(slice) => Some(slice),
            };
            let mut tasks: Vec<VerifyChunk<'_, J>> = jobs
                .chunks(chunk_len)
                .enumerate()
                .map(|(idx, j_chunk)| {
                    let base = idx * chunk_len;
                    VerifyChunk {
                        base,
                        jobs: j_chunk,
                        finite: finite_slice.map(|s| &s[base..base + j_chunk.len()]),
                        counts: vec![0; active_len],
                        newborns: Vec::new(),
                        fallback: false,
                    }
                })
                .collect();

            pool::parallel_tasks(workers, "metal place verify", &mut tasks, |_, task| {
                let mut cached_topos = [None; TOPO_CACHE_SLOTS];
                for (local_i, job) in task.jobs.iter().enumerate() {
                    if let Some(f) = task.finite
                        && f[local_i] == 0
                    {
                        task.fallback = true;
                        return;
                    }
                    let slot = job.slot();
                    let topology = slot.topology() as usize;
                    let Some(info) = topo_info.get(topology).and_then(Option::as_ref) else {
                        task.fallback = true;
                        return;
                    };
                    let controller = job.controller();
                    let job_topo = controller.topology();
                    let job_dtype = controller.parameters().dtype();
                    let job_len = controller.parameters().len() as u64;
                    let job_ptr = std::ptr::from_ref(job_topo);
                    let cache = &mut cached_topos[topology % TOPO_CACHE_SLOTS];
                    let hit = matches!(*cache, Some((index, ptr, dt, len)) if
                        index == topology && std::ptr::eq(ptr, job_ptr) && dt == job_dtype && len == job_len);
                    if !hit {
                        let Some(bucket_topo) = topo_refs[topology] else {
                            task.fallback = true;
                            return;
                        };
                        if (job_topo.input_width(), job_topo.raw_output_width()) != batch_dims
                            || job_dtype != info.dtype
                            || job_len != info.params
                            || job_topo != bucket_topo
                        {
                            task.fallback = true;
                            return;
                        }
                        *cache = Some((topology, job_ptr, job_dtype, job_len));
                    }
                    let (shard_idx_u64, local_u64) = info.slots_div.div_rem(slot.slot());
                    let offset_u64 = local_u64 * info.stride;
                    if u32::try_from(offset_u64).is_err() {
                        task.fallback = true;
                        return;
                    }
                    let Some(s) = info.shards.get(shard_idx_u64) else {
                        task.fallback = true;
                        return;
                    };
                    let Ok(local) = usize::try_from(local_u64) else {
                        task.fallback = true;
                        return;
                    };
                    let Some(&occupant) = occupant_slices[s].get(local) else {
                        task.fallback = true;
                        return;
                    };
                    let own = Some((slot.generation(), job.genome()));
                    if occupant == own {
                        task.counts[s] += 1;
                    } else if occupant.is_none() {
                        if task.newborns.len() >= MAX_FAST_NEWBORNS {
                            task.fallback = true;
                            return;
                        }
                        task.newborns.push(NewbornJob {
                            job_idx: task.base + local_i,
                            active_shard: s,
                            local,
                            offset: offset_u64,
                        });
                        task.counts[s] += 1;
                    } else {
                        task.fallback = true;
                        return;
                    }
                }
            })?;

            if tasks.iter().any(|task| task.fallback) {
                return Ok(None);
            }
            let total_newborns: usize = tasks.iter().map(|t| t.newborns.len()).sum();
            if total_newborns > MAX_FAST_NEWBORNS {
                return Ok(None);
            }
            let mut all_counts = Vec::with_capacity(tasks.len());
            let mut all_newborns = Vec::with_capacity(total_newborns);
            for mut task in tasks {
                all_counts.push(task.counts);
                all_newborns.append(&mut task.newborns);
            }
            (all_counts, all_newborns)
        };

        // Pre-validate every newborn before mutating any shard state.
        if !newborns.is_empty() {
            for (i, nb) in newborns.iter().enumerate() {
                if newborns[..i]
                    .iter()
                    .any(|prev| prev.active_shard == nb.active_shard && prev.local == nb.local)
                {
                    return Ok(None);
                }
                if usize::try_from(nb.offset).is_err() {
                    return Ok(None);
                }
                let (topology, shard_idx) = active_shards[nb.active_shard];
                let Some(shard) = self.buckets[topology]
                    .as_ref()
                    .and_then(|b| b.shards.get(shard_idx))
                else {
                    return Ok(None);
                };
                if shard.occupants.get(nb.local).copied().flatten().is_some() {
                    return Ok(None);
                }
                let dtype_matches = matches!(
                    (
                        &shard.parameters,
                        jobs[nb.job_idx].controller().parameters()
                    ),
                    (ShardParameters::F32(_), Weights::F32(_))
                        | (ShardParameters::F16(_), Weights::F16(_))
                );
                if !dtype_matches {
                    return Ok(None);
                }
            }
            let owner = &self.controllers.owner;
            let mut active_lease: Option<(usize, ShardWriteLease)> = None;
            for nb in &newborns {
                let (topology, shard_idx) = active_shards[nb.active_shard];
                let Some(shard) = self.buckets[topology]
                    .as_mut()
                    .and_then(|b| b.shards.get_mut(shard_idx))
                else {
                    return Ok(None);
                };
                let offset = usize::try_from(nb.offset).map_err(|_| CoreError::Overflow {
                    quantity: "arena offset",
                })?;
                if !matches!(active_lease, Some((ls, _)) if ls == nb.active_shard) {
                    drop(active_lease.take());
                    let lease = match &shard.parameters {
                        ShardParameters::F32(buffer) => {
                            ShardWriteLease::F32(owner.write(buffer.buffer())?)
                        }
                        ShardParameters::F16(words) => {
                            ShardWriteLease::F16(owner.write(words.buffer())?)
                        }
                    };
                    active_lease = Some((nb.active_shard, lease));
                }
                let job = &jobs[nb.job_idx];
                match (
                    active_lease.as_mut().map(|(_, lease)| lease),
                    job.controller().parameters(),
                ) {
                    (Some(ShardWriteLease::F32(lease)), Weights::F32(values)) => {
                        lease.write(offset, values)?;
                    }
                    (Some(ShardWriteLease::F16(lease)), Weights::F16(values)) => {
                        pack_f16_for_metal(
                            job.controller().topology(),
                            values,
                            &mut self.packed_f16,
                        )?;
                        lease.write(offset / 2, &self.packed_f16)?;
                    }
                    _ => return Ok(None),
                }
                let slot = job.slot();
                shard.occupants[nb.local] = Some((slot.generation(), job.genome()));
                shard.live_count += 1;
                self.uploads += 1;
            }
            drop(active_lease);
        }

        // Compute per-shard totals, size each `shard.staged` once without
        // reallocation in steady state, and populate `touched` in ascending
        // `(topology, shard_idx)` order.
        let mut shard_totals = vec![0_usize; active_len];
        for counts in &chunk_counts {
            for s in 0..active_len {
                shard_totals[s] += counts[s];
            }
        }
        self.dispatched.clear();
        self.touched.clear();
        let touched_count = shard_totals.iter().filter(|&&c| c > 0).count();
        if self.touched.capacity() < touched_count {
            reserve(&mut self.touched, touched_count, "metal controller shards")?;
        }

        for s in 0..active_len {
            let (topology, shard_idx) = active_shards[s];
            let Some(shard) = self.buckets[topology]
                .as_mut()
                .and_then(|b| b.shards.get_mut(shard_idx))
            else {
                return Ok(None);
            };
            let count = shard_totals[s];
            if count == 0 {
                shard.staged.clear();
                continue;
            }
            self.touched.push((topology, shard_idx));
            let needed_words = count.checked_mul(JOB_WORDS).ok_or(CoreError::Overflow {
                quantity: "metal jobs",
            })?;
            if shard.staged.capacity() < needed_words {
                let extra = needed_words.saturating_sub(shard.staged.len());
                reserve(&mut shard.staged, extra, "metal jobs")?;
            }
            if shard.staged.len() >= needed_words {
                shard.staged.truncate(needed_words);
            } else {
                shard.staged.resize(needed_words, 0);
            }
        }

        // Split every active shard's `staged` buffer into disjoint per-chunk
        // mutable slices so Pass B emits `JOB_WORDS` in exact ascending `row`
        // order across all workers with zero synchronization.
        let mut emit_tasks: Vec<EmitChunk<'_, J>> = jobs
            .chunks(chunk_len)
            .enumerate()
            .map(|(idx, j_chunk)| EmitChunk {
                base: idx * chunk_len,
                jobs: j_chunk,
                shard_outs: (0..active_len).map(|_| <&mut [u32]>::default()).collect(),
            })
            .collect();

        for (topology, bucket) in self.buckets.iter_mut().enumerate() {
            let Some(bucket) = bucket else { continue };
            let Some(info) = &topo_info[topology] else {
                continue;
            };
            let dense = bucket
                .shards
                .dense
                .iter_mut()
                .enumerate()
                .filter_map(|(key, slot)| slot.as_mut().map(|shard| (key as u64, shard)));
            let sparse = bucket
                .shards
                .sparse
                .iter_mut()
                .map(|(&key, shard)| (key, shard));
            for (key, shard) in dense.chain(sparse) {
                let s = info
                    .shards
                    .get(key)
                    .ok_or_else(|| CoreError::StateConflict {
                        operation: "stage metal controller jobs",
                        detail: format!("unindexed shard ({topology}, {key})"),
                    })?;
                if shard_totals[s] == 0 {
                    continue;
                }
                let counts = chunk_counts.iter().map(|counts| counts[s]);
                let placed =
                    parallel_shards::split_rows(&mut shard.staged, JOB_WORDS, counts, |t, rows| {
                        emit_tasks[t].shard_outs[s] = rows
                    });
                if !placed {
                    return Err(CoreError::LayoutMismatch {
                        buffer: "metal jobs",
                        detail: format!("shard {s} staging words disagree with chunk counts"),
                    });
                }
            }
        }

        pool::try_parallel_tasks(workers, "metal place stage", &mut emit_tasks, |_, task| {
            for (local_i, job) in task.jobs.iter().enumerate() {
                let slot = job.slot();
                let topology = slot.topology() as usize;
                let info =
                    topo_info[topology]
                        .as_ref()
                        .ok_or_else(|| CoreError::StateConflict {
                            operation: "stage metal controller jobs",
                            detail: format!("missing verified topology {topology}"),
                        })?;
                let (shard_idx_u64, local_u64) = info.slots_div.div_rem(slot.slot());
                let offset_u64 = local_u64 * info.stride;
                let s = info
                    .shards
                    .get(shard_idx_u64)
                    .ok_or_else(|| CoreError::StateConflict {
                        operation: "stage metal controller jobs",
                        detail: format!("missing verified shard ({topology}, {shard_idx_u64})"),
                    })?;
                let remaining = &mut task.shard_outs[s];
                let (out, tail) = std::mem::take(remaining)
                    .split_at_mut_checked(JOB_WORDS)
                    .ok_or_else(|| CoreError::LayoutMismatch {
                        buffer: "metal jobs",
                        detail: format!("verified shard {s} ran out of staging words"),
                    })?;
                *remaining = tail;
                #[expect(
                    clippy::cast_possible_truncation,
                    reason = "jobs.len() <= u32::MAX and offset_u64 <= u32::MAX verified in Pass A"
                )]
                {
                    out[0] = (task.base + local_i) as u32;
                    out[1] = offset_u64 as u32;
                }
                out[2] = info.shape_word;
            }
            Ok(())
        })?;

        Ok(Some((true, jobs.len())))
    }

    fn release_global_io(&mut self) {
        (self.inputs, self.raw, self.faults) = (None, None, None);
        self.input_capacity = 0;
        self.output_capacity = 0;
        self.fault_capacity = 0;
    }

    /// Grow the per-organism buffers to hold `count` organisms of
    /// `(input_width, output_width)` and allocate the 2-word `dims` uniform
    /// buffer on first use.
    fn hold(
        &mut self,
        count: usize,
        input_width: usize,
        output_width: usize,
    ) -> Result<(), CoreError> {
        let need_inputs = count.checked_mul(input_width).ok_or(CoreError::Overflow {
            quantity: "metal controller input elements",
        })?;
        let need_outputs = count.checked_mul(output_width).ok_or(CoreError::Overflow {
            quantity: "metal controller output elements",
        })?;
        if u32::try_from(need_inputs).is_err() || u32::try_from(need_outputs).is_err() {
            return Err(CoreError::Overflow {
                quantity: "metal controller staging index",
            });
        }
        if self.dims.is_none() {
            self.dims = Some(self.controllers.owner.zeroed_owned::<u32>(2)?);
            self.cached_dims = None;
        }
        if count <= self.fault_capacity
            && need_inputs <= self.input_capacity
            && need_outputs <= self.output_capacity
            && self.inputs.is_some()
            && self.raw.is_some()
            && self.faults.is_some()
        {
            return Ok(());
        }
        let organisms = count
            .checked_next_power_of_two()
            .ok_or(CoreError::Overflow {
                quantity: "metal controller staging organisms",
            })?
            .max(256);
        let in_elems = organisms
            .checked_mul(input_width)
            .ok_or(CoreError::Overflow {
                quantity: "metal controller input elements",
            })?
            .max(need_inputs);
        let out_elems = organisms
            .checked_mul(output_width)
            .ok_or(CoreError::Overflow {
                quantity: "metal controller output elements",
            })?
            .max(need_outputs);
        // Retire the old buffers first, so their bytes are free again, and
        // allocate all three before committing capacities so a mid-growth
        // error never leaves stale capacities behind.
        self.release_global_io();
        let owner = &self.controllers.owner;
        let inputs = owner.zeroed_owned(in_elems)?;
        let raw = owner.zeroed_owned(out_elems)?;
        let faults = owner.zeroed_owned(organisms)?;
        self.inputs = Some(inputs);
        self.raw = Some(raw);
        self.faults = Some(faults);
        self.input_capacity = in_elems;
        self.output_capacity = out_elems;
        self.fault_capacity = organisms;
        Ok(())
    }
}

/// Narrow all `jobs`' sensor inputs (`f64 -> f32`) of width `input_width` into
/// `staged` and record per-job finiteness/width-validity in `finite` in a
/// single pass, parallelized over the persistent `flife_core::pool` worker
/// budget for large batches (zero per-tick OS thread spawns).
fn narrow_inputs(
    jobs: &[ControllerJob<'_>],
    input_width: usize,
    pool_workers: usize,
    staged: &mut Vec<f32>,
    finite: &mut Vec<u8>,
) -> Result<(), CoreError> {
    let total_inputs = jobs
        .len()
        .checked_mul(input_width)
        .ok_or(CoreError::Overflow {
            quantity: "metal inputs",
        })?;
    if staged.len() < total_inputs {
        reserve(staged, total_inputs - staged.len(), "metal inputs")?;
        staged.resize(total_inputs, 0.0);
    }
    if finite.len() < jobs.len() {
        reserve(finite, jobs.len() - finite.len(), "metal input flags")?;
        finite.resize(jobs.len(), 0);
    }
    let out = &mut staged[..total_inputs];
    let flags = &mut finite[..jobs.len()];
    let narrow_chunk = |jobs: &[ControllerJob<'_>], out: &mut [f32], flags: &mut [u8]| {
        for ((job, dst), flag) in jobs
            .iter()
            .zip(out.chunks_exact_mut(input_width))
            .zip(flags)
        {
            if job.inputs.len() != input_width {
                *flag = 0;
                continue;
            }
            let mut ok = true;
            for (slot, &value) in dst.iter_mut().zip(job.inputs) {
                let narrowed = value as f32;
                ok &= narrowed.is_finite();
                *slot = narrowed;
            }
            *flag = u8::from(ok);
        }
    };
    let chunks = pool_workers
        .clamp(1, PARALLEL_INPUT_MAX_THREADS)
        .min(jobs.len().div_ceil(1024));
    if jobs.len() < PARALLEL_INPUT_MIN_JOBS || chunks <= 1 {
        narrow_chunk(jobs, out, flags);
    } else {
        let chunk = jobs.len().div_ceil(chunks);
        let input_chunk = chunk.checked_mul(input_width).ok_or(CoreError::Overflow {
            quantity: "metal input chunk",
        })?;
        // Pass the stable `pool_workers` budget so all phases share ONE cached
        // private pool (`flife-w{W}-*`) rather than allocating a pool per chunk count.
        pool::scope_workers(pool_workers, "metal controller input staging", |scope| {
            let mut job_chunks = jobs.chunks(chunk);
            let mut out_chunks = out.chunks_mut(input_chunk);
            let mut flag_chunks = flags.chunks_mut(chunk);
            let head = (job_chunks.next(), out_chunks.next(), flag_chunks.next());
            for ((jc, oc), fc) in job_chunks.zip(out_chunks).zip(flag_chunks) {
                scope.spawn(move || narrow_chunk(jc, oc, fc));
            }
            if let (Some(jc), Some(oc), Some(fc)) = head {
                narrow_chunk(jc, oc, fc);
            }
        })?;
    }
    Ok(())
}

/// Unpack dense device output rows and fault flags into `outputs` in place
/// (reusing already-allocated `Some(RawOutputs)` slots across steady-state
/// ticks to avoid full-buffer clears and 328-byte struct overwrites),
/// parallelized over the persistent `flife_core::pool` for large batches.
fn unpack_outputs(
    values: &[f32],
    flags: &[u32],
    output_width: usize,
    pool_workers: usize,
    outputs: &mut Vec<Option<RawOutputs>>,
) -> Result<(), CoreError> {
    let count = flags.len();
    let expected_values = count.checked_mul(output_width).ok_or(CoreError::Overflow {
        quantity: "metal controller outputs",
    })?;
    if values.len() != expected_values {
        return Err(CoreError::LayoutMismatch {
            buffer: "metal controller outputs",
            detail: format!(
                "expected {expected_values} output values, got {}",
                values.len()
            ),
        });
    }
    let template = RawOutputs::zeroed(output_width)?;
    if outputs.len() > count {
        outputs.truncate(count);
    } else if outputs.len() < count {
        if outputs.capacity() < count {
            reserve(outputs, count - outputs.len(), "metal controller outputs")?;
        }
        outputs.resize(count, None);
    }
    let unpack_chunk = |rows: &[f32], flag_slice: &[u32], dst: &mut [Option<RawOutputs>]| {
        for ((row, &flag), slot) in rows.chunks_exact(output_width).zip(flag_slice).zip(dst) {
            if flag == 0 {
                match slot {
                    Some(existing) if existing.len() == output_width => {
                        existing.as_mut_slice().copy_from_slice(row);
                    }
                    _ => {
                        let mut out = template;
                        out.as_mut_slice().copy_from_slice(row);
                        *slot = Some(out);
                    }
                }
            } else {
                *slot = None;
            }
        }
    };
    let chunks = pool_workers
        .clamp(1, PARALLEL_INPUT_MAX_THREADS)
        .min(count.div_ceil(1024));
    if count < PARALLEL_INPUT_MIN_JOBS || chunks <= 1 {
        unpack_chunk(values, flags, outputs.as_mut_slice());
    } else {
        let chunk = count.div_ceil(chunks);
        let row_chunk = chunk.checked_mul(output_width).ok_or(CoreError::Overflow {
            quantity: "metal output chunk",
        })?;
        let dst = outputs.as_mut_slice();
        pool::scope_workers(pool_workers, "metal controller output unpack", |scope| {
            let mut row_chunks = values.chunks(row_chunk);
            let mut flag_chunks = flags.chunks(chunk);
            let mut dst_chunks = dst.chunks_mut(chunk);
            let head = (row_chunks.next(), flag_chunks.next(), dst_chunks.next());
            for ((rc, fc), dc) in row_chunks.zip(flag_chunks).zip(dst_chunks) {
                scope.spawn(move || unpack_chunk(rc, fc, dc));
            }
            if let (Some(rc), Some(fc), Some(dc)) = head {
                unpack_chunk(rc, fc, dc);
            }
        })?;
    }
    Ok(())
}

impl MetalBackend {
    /// Ensure every touched shard holds a sufficiently large device `jobs`
    /// buffer so any allocation or budget error surfaces during staging.
    fn ensure_touched_shard_jobs(&mut self) -> Result<(), CoreError> {
        let owner = self.controllers.owner.clone();
        let touched_len = self.touched.len();
        for idx in 0..touched_len {
            let (topology, key) = self.touched[idx];
            let Some(shard) = self
                .buckets
                .get_mut(topology)
                .and_then(Option::as_mut)
                .and_then(|bucket| bucket.shards.get_mut(key))
            else {
                continue;
            };
            let needed = shard.staged.len() / JOB_WORDS;
            if shard.jobs.is_none() || shard.job_capacity < needed {
                let capacity = needed
                    .checked_next_power_of_two()
                    .ok_or(CoreError::Overflow {
                        quantity: "metal shard jobs",
                    })?
                    .max(64);
                let words = capacity.checked_mul(JOB_WORDS).ok_or(CoreError::Overflow {
                    quantity: "metal shard job words",
                })?;
                shard.jobs = None;
                shard.job_capacity = 0;
                shard.jobs = Some(owner.zeroed_owned(words)?);
                shard.job_capacity = capacity;
            }
        }
        Ok(())
    }

    /// Ensure every touched shard holds a sufficiently large device `jobs`
    /// buffer and upload `shard.staged` words sequentially on the caller
    /// thread.
    ///
    /// Keeping this sequential avoids waking the CPU worker pool (and
    /// contending on `DeviceOwner`'s buffer table lock) for a ~4.8 MB copy at 400k; on
    /// the overlapped flat-F32 path it runs on the off-CPU thread behind
    /// concurrent CPU Phases 5–6.
    fn upload_touched_shard_jobs(&mut self) -> Result<(), CoreError> {
        self.ensure_touched_shard_jobs()?;
        let owner = self.controllers.owner.clone();
        for &(topology, key) in &self.touched {
            if let Some(shard) = self
                .buckets
                .get(topology)
                .and_then(Option::as_ref)
                .and_then(|bucket| bucket.shards.get(key))
                && let Some(words) = shard.jobs.as_ref()
            {
                owner.write_slice(words.buffer(), 0, &shard.staged)?;
            }
        }
        Ok(())
    }

    #[expect(
        clippy::too_many_lines,
        reason = "shared shard upload and inline/heap-spill Metal batch dispatch"
    )]
    fn submit_staged_kernels(
        &mut self,
        count: usize,
        input_width: usize,
        output_width: usize,
        external_inputs: Option<&[f32]>,
    ) -> Result<(), CoreError> {
        self.upload_touched_shard_jobs()?;
        let owner = self.controllers.owner.clone();
        let touched_len = self.touched.len();
        let (Some(inputs), Some(raw), Some(faults), Some(dims)) = (
            self.inputs.as_ref().map(Owned::buffer),
            self.raw.as_ref().map(Owned::buffer),
            self.faults.as_ref().map(Owned::buffer),
            self.dims.as_ref().map(Owned::buffer),
        ) else {
            return Err(CoreError::StateConflict {
                operation: "metal controller residency",
                detail: "buffers missing".to_owned(),
            });
        };
        let dims_words = [
            u32::try_from(input_width).map_err(|_| CoreError::Overflow {
                quantity: "metal controller input width",
            })?,
            u32::try_from(output_width).map_err(|_| CoreError::Overflow {
                quantity: "metal controller output width",
            })?,
        ];
        if self.cached_dims != Some(dims_words) {
            owner.write_slice(dims, 0, &dims_words)?;
            self.cached_dims = Some(dims_words);
        }
        let input_slice = match external_inputs {
            Some(ext) => &ext[..count * input_width],
            None => &self.staged_inputs[..count * input_width],
        };
        owner.write_slice(inputs, 0, input_slice)?;
        let receipt = if touched_len <= INLINE_SHARDS {
            type InlineShardSpec<'a> = (&'a Pipeline, [Binding; 6], usize, usize);
            let mut inline_specs: [Option<InlineShardSpec<'_>>; INLINE_SHARDS] =
                [const { None }; INLINE_SHARDS];
            for (slot, &(topology, key)) in inline_specs.iter_mut().zip(self.touched.iter()) {
                let bucket = self.buckets.get(topology).and_then(Option::as_ref);
                let shard = bucket.and_then(|bucket| bucket.shards.get(key));
                let Some((dtype, threads, parameters, words, staged)) =
                    bucket.zip(shard).and_then(|(bucket, shard)| {
                        Some((
                            bucket.dtype,
                            forward_threads(bucket.widest_hidden),
                            shard.parameters.reads(),
                            shard.jobs.as_ref()?.buffer(),
                            shard.staged.len() / JOB_WORDS,
                        ))
                    })
                else {
                    return Err(CoreError::StateConflict {
                        operation: "metal controller residency",
                        detail: format!("shard {key} of member {topology} is missing"),
                    });
                };
                let pipeline = match dtype {
                    WeightDtype::F32 => &self.controllers.forward,
                    WeightDtype::F16 => &self.controllers.forward_half,
                };
                *slot = Some((
                    pipeline,
                    [
                        parameters,
                        inputs.reads(),
                        words.reads(),
                        raw.writes(),
                        faults.writes(),
                        dims.reads(),
                    ],
                    staged,
                    threads,
                ));
            }
            let mut kernels = [Kernel {
                pipeline: &self.controllers.forward,
                bindings: &[],
                grid: Grid::linear(1, 1),
            }; INLINE_SHARDS];
            for (dst, spec) in kernels
                .iter_mut()
                .zip(inline_specs.iter().take(touched_len))
            {
                if let Some((pipeline, bound, staged, threads)) = spec.as_ref() {
                    *dst = Kernel {
                        pipeline,
                        bindings: bound,
                        grid: Grid::linear(*staged, *threads),
                    };
                }
            }
            owner.submit_batch(&kernels[..touched_len])?
        } else {
            let mut bindings = Vec::new();
            reserve(&mut bindings, touched_len, "metal controller kernels")?;
            for &(topology, key) in &self.touched {
                let bucket = self.buckets.get(topology).and_then(Option::as_ref);
                let shard = bucket.and_then(|bucket| bucket.shards.get(key));
                let Some((dtype, threads, parameters, words, staged)) =
                    bucket.zip(shard).and_then(|(bucket, shard)| {
                        Some((
                            bucket.dtype,
                            forward_threads(bucket.widest_hidden),
                            shard.parameters.reads(),
                            shard.jobs.as_ref()?.buffer(),
                            shard.staged.len() / JOB_WORDS,
                        ))
                    })
                else {
                    return Err(CoreError::StateConflict {
                        operation: "metal controller residency",
                        detail: format!("shard {key} of member {topology} is missing"),
                    });
                };
                let pipeline = match dtype {
                    WeightDtype::F32 => &self.controllers.forward,
                    WeightDtype::F16 => &self.controllers.forward_half,
                };
                bindings.push((
                    pipeline,
                    [
                        parameters,
                        inputs.reads(),
                        words.reads(),
                        raw.writes(),
                        faults.writes(),
                        dims.reads(),
                    ],
                    staged,
                    threads,
                ));
            }
            let kernels: Vec<Kernel<'_>> = bindings
                .iter()
                .map(|(pipeline, bound, staged, threads)| Kernel {
                    pipeline,
                    bindings: bound,
                    grid: Grid::linear(*staged, *threads),
                })
                .collect();
            owner.submit_batch(&kernels)?
        };
        self.last_command = Some((receipt.kernels, receipt.device_seconds));
        Ok(())
    }

    fn dispatch_staged(
        &mut self,
        count: usize,
        input_width: usize,
        output_width: usize,
        external_inputs: Option<&[f32]>,
    ) -> Result<(), CoreError> {
        self.hold(count, input_width, output_width)?;
        self.submit_staged_kernels(count, input_width, output_width, external_inputs)
    }

    /// Read `count * output_width` raw outputs directly into `external_values`
    /// (zero-copy flat-F32 fast path) or `self.values`, and `count` fault words
    /// into `self.flags`.
    fn read_back_results(
        &mut self,
        count: usize,
        output_width: usize,
        external_values: Option<&mut [f32]>,
    ) -> Result<(), CoreError> {
        let (Some(raw), Some(faults)) = (
            self.raw.as_ref().map(Owned::buffer),
            self.faults.as_ref().map(Owned::buffer),
        ) else {
            return Err(CoreError::StateConflict {
                operation: "metal controller residency",
                detail: "buffers missing".to_owned(),
            });
        };
        let need_values = count * output_width;
        match external_values {
            Some(dst) => {
                self.controllers
                    .owner
                    .read_back(raw, &mut dst[..need_values])?;
            }
            None => {
                if self.values.len() < need_values {
                    let extra = need_values - self.values.len();
                    reserve(&mut self.values, extra, "metal controller outputs")?;
                    self.values.resize(need_values, 0.0);
                }
                self.controllers
                    .owner
                    .read_back(raw, &mut self.values[..need_values])?;
            }
        }
        if self.flags.len() < count {
            let extra = count - self.flags.len();
            reserve(&mut self.flags, extra, "metal controller faults")?;
            self.flags.resize(count, 0);
        }
        self.controllers
            .owner
            .read_back(faults, &mut self.flags[..count])
    }

    fn evaluate_inner(
        &mut self,
        jobs: &[ControllerJob<'_>],
        outputs: &mut Vec<Option<RawOutputs>>,
    ) -> Result<(), CoreError> {
        self.staged_flat = None;
        self.staged_fused = None;
        self.last_fused_chem_ready = None;
        self.last_command = None;
        if jobs.is_empty() {
            outputs.clear();
            return Ok(());
        }
        let Some((input_width, output_width)) = jobs.iter().find_map(|job| {
            let topo = job.controller.topology();
            let len = job.controller.parameters().len();
            (job.inputs.len() == topo.input_width() && job_words(topo, len, 0, 0).is_ok())
                .then_some((topo.input_width(), topo.raw_output_width()))
        }) else {
            outputs.clear();
            reserve(outputs, jobs.len(), "metal controller outputs")?;
            outputs.resize(jobs.len(), None);
            return Ok(());
        };
        narrow_inputs(
            jobs,
            input_width,
            self.staging_workers,
            &mut self.staged_inputs,
            &mut self.input_finite,
        )?;
        let (all_dispatched, count) =
            self.place_and_stage(jobs, None, (input_width, output_width))?;
        if count > 0 {
            if !all_dispatched {
                for (row, &index) in self.dispatched.iter().enumerate() {
                    if row != index {
                        let src = index * input_width;
                        self.staged_inputs
                            .copy_within(src..src + input_width, row * input_width);
                    }
                }
            }
            self.dispatch_staged(count, input_width, output_width, None)?;
            self.read_back_results(count, output_width, None)?;
        }
        if count == jobs.len() {
            unpack_outputs(
                &self.values[..count * output_width],
                &self.flags[..count],
                output_width,
                self.staging_workers,
                outputs,
            )?;
        } else {
            outputs.clear();
            if outputs.capacity() < jobs.len() {
                reserve(outputs, jobs.len(), "metal controller outputs")?;
            }
            let template = RawOutputs::zeroed(output_width)?;
            let mut dispatched = self.dispatched.iter().zip(
                self.values[..count * output_width]
                    .chunks_exact(output_width)
                    .zip(&self.flags[..count]),
            );
            let mut next = dispatched.next();
            for index in 0..jobs.len() {
                match next {
                    Some((&at, (row, &flag))) if at == index => {
                        outputs.push(if flag == 0 {
                            let mut out = template;
                            out.as_mut_slice().copy_from_slice(row);
                            Some(out)
                        } else {
                            None
                        });
                        next = dispatched.next();
                    }
                    _ => outputs.push(None),
                }
            }
        }
        Ok(())
    }

    fn stage_flat_f32_inner(
        &mut self,
        jobs: &[FlatControllerJob<'_>],
        input_width: usize,
        inputs_f32: &[f32],
        inputs_finite: &[u8],
        outputs: &mut FlatOutputs,
    ) -> Result<(), CoreError> {
        self.staged_flat = None;
        self.staged_fused = None;
        self.last_fused_chem_ready = None;
        self.last_command = None;
        let expected_inputs = jobs
            .len()
            .checked_mul(input_width)
            .ok_or(CoreError::Overflow {
                quantity: "flat controller inputs",
            })?;
        if inputs_f32.len() != expected_inputs {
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
            self.staged_flat = Some(StagedFlatBatch {
                jobs_len: 0,
                count: 0,
                input_width,
                output_width: 0,
                all_dispatched: true,
                submitted: false,
            });
            return Ok(());
        };
        let Some(output_width) = jobs.iter().find_map(|job| {
            let topo = job.controller.topology();
            let len = job.controller.parameters().len();
            (topo.input_width() == input_width && job_words(topo, len, 0, 0).is_ok())
                .then_some(topo.raw_output_width())
        }) else {
            let fallback_width = first.controller.topology().raw_output_width();
            outputs.prepare(jobs.len(), fallback_width)?;
            self.staged_flat = Some(StagedFlatBatch {
                jobs_len: jobs.len(),
                count: 0,
                input_width,
                output_width: fallback_width,
                all_dispatched: false,
                submitted: false,
            });
            return Ok(());
        };
        let (all_dispatched, count) = self.place_and_stage(
            jobs,
            Some(FiniteMask::Slice(inputs_finite)),
            (input_width, output_width),
        )?;
        outputs.prepare(jobs.len(), output_width)?;
        if count > 0 {
            // Keep `stage_flat_f32` minimal: only pre-size device global and
            // shard-job buffers (no-op in steady state, surfaces budget errors
            // during staging). All host->device copies (compact ~4.8 MB shard
            // job words + contiguous ~166 MB inputs), GPU dispatch, and ~57 MB
            // output readback then run sequentially on the off-CPU overlap
            // thread inside `finish_staged_flat_f32` — completely hidden behind
            // concurrent CPU Phases 5–6 with zero worker-pool contention.
            self.hold(count, input_width, output_width)?;
            self.ensure_touched_shard_jobs()?;
            if !(all_dispatched && count == jobs.len()) {
                let total_staged = count.checked_mul(input_width).ok_or(CoreError::Overflow {
                    quantity: "metal inputs",
                })?;
                if self.staged_inputs.len() < total_staged {
                    let extra = total_staged - self.staged_inputs.len();
                    reserve(&mut self.staged_inputs, extra, "metal inputs")?;
                    self.staged_inputs.resize(total_staged, 0.0);
                }
                for (row, &index) in self.dispatched.iter().enumerate() {
                    let src = index * input_width;
                    let dst = row * input_width;
                    self.staged_inputs[dst..dst + input_width]
                        .copy_from_slice(&inputs_f32[src..src + input_width]);
                }
            }
        }
        self.staged_flat = Some(StagedFlatBatch {
            jobs_len: jobs.len(),
            count,
            input_width,
            output_width,
            all_dispatched,
            submitted: false,
        });
        Ok(())
    }

    fn submit_staged_flat_f32_inner(
        &mut self,
        jobs: &[FlatControllerJob<'_>],
        input_width: usize,
        inputs_f32: &[f32],
    ) -> Result<(), CoreError> {
        let mut staged = self
            .staged_flat
            .take()
            .ok_or_else(|| CoreError::StateConflict {
                operation: "submit staged flat controller batch",
                detail: "no staged flat batch pending".to_owned(),
            })?;
        if staged.submitted {
            return Err(CoreError::StateConflict {
                operation: "submit staged flat controller batch",
                detail: "staged flat batch was already submitted".to_owned(),
            });
        }
        let expected_inputs = jobs
            .len()
            .checked_mul(input_width)
            .ok_or(CoreError::Overflow {
                quantity: "flat controller inputs",
            })?;
        if jobs.len() != staged.jobs_len
            || input_width != staged.input_width
            || inputs_f32.len() != expected_inputs
        {
            return Err(CoreError::StateConflict {
                operation: "submit staged flat controller batch",
                detail: format!(
                    "batch shape changed between stage ({} x {}) and submit ({} x {}, {} inputs)",
                    staged.jobs_len,
                    staged.input_width,
                    jobs.len(),
                    input_width,
                    inputs_f32.len(),
                ),
            });
        }
        if staged.count > 0 {
            if staged.all_dispatched && staged.count == jobs.len() {
                self.submit_staged_kernels(
                    staged.count,
                    staged.input_width,
                    staged.output_width,
                    Some(inputs_f32),
                )?;
            } else {
                self.submit_staged_kernels(
                    staged.count,
                    staged.input_width,
                    staged.output_width,
                    None,
                )?;
            }
        }
        staged.submitted = true;
        self.staged_flat = Some(staged);
        Ok(())
    }

    fn collect_staged_flat_f32_inner(
        &mut self,
        jobs: &[FlatControllerJob<'_>],
        input_width: usize,
        outputs: &mut FlatOutputs,
    ) -> Result<(), CoreError> {
        let staged = self
            .staged_flat
            .take()
            .ok_or_else(|| CoreError::StateConflict {
                operation: "collect staged flat controller batch",
                detail: "no submitted flat batch pending".to_owned(),
            })?;
        if !staged.submitted {
            return Err(CoreError::StateConflict {
                operation: "collect staged flat controller batch",
                detail: "staged flat batch was not submitted before collect".to_owned(),
            });
        }
        if jobs.len() != staged.jobs_len || input_width != staged.input_width {
            return Err(CoreError::StateConflict {
                operation: "collect staged flat controller batch",
                detail: format!(
                    "batch shape changed between stage ({} x {}) and collect ({} x {})",
                    staged.jobs_len,
                    staged.input_width,
                    jobs.len(),
                    input_width,
                ),
            });
        }
        if staged.count == 0 {
            return Ok(());
        }
        let expected_outputs =
            jobs.len()
                .checked_mul(staged.output_width)
                .ok_or(CoreError::Overflow {
                    quantity: "flat controller outputs",
                })?;
        if outputs.output_width != staged.output_width
            || outputs.values.len() != expected_outputs
            || outputs.valid.len() != jobs.len()
        {
            return Err(CoreError::StateConflict {
                operation: "collect staged flat controller batch",
                detail: "outputs buffer shape changed between stage and collect".to_owned(),
            });
        }
        if staged.all_dispatched && staged.count == jobs.len() {
            self.read_back_results(staged.count, staged.output_width, Some(&mut outputs.values))?;
            for (dst, &flag) in outputs.valid[..staged.count]
                .iter_mut()
                .zip(&self.flags[..staged.count])
            {
                *dst = u8::from(flag == 0);
            }
        } else {
            self.read_back_results(staged.count, staged.output_width, None)?;
            for (&index, (row, &flag)) in self.dispatched.iter().zip(
                self.values[..staged.count * staged.output_width]
                    .chunks_exact(staged.output_width)
                    .zip(&self.flags[..staged.count]),
            ) {
                if flag == 0 {
                    let dst = index * staged.output_width;
                    outputs.values[dst..dst + staged.output_width].copy_from_slice(row);
                    outputs.valid[index] = 1;
                }
            }
        }
        Ok(())
    }

    fn finish_staged_flat_f32_inner(
        &mut self,
        jobs: &[FlatControllerJob<'_>],
        input_width: usize,
        inputs_f32: &[f32],
        outputs: &mut FlatOutputs,
    ) -> Result<(), CoreError> {
        if let Some(staged) = self.staged_flat
            && !staged.submitted
            && staged.count > 0
            && jobs.len() == staged.jobs_len
        {
            let expected_outputs =
                jobs.len()
                    .checked_mul(staged.output_width)
                    .ok_or(CoreError::Overflow {
                        quantity: "flat controller outputs",
                    })?;
            if outputs.output_width != staged.output_width
                || outputs.values.len() != expected_outputs
                || outputs.valid.len() != jobs.len()
            {
                self.staged_flat = None;
                return Err(CoreError::StateConflict {
                    operation: "finish staged flat controller batch",
                    detail: "outputs buffer shape changed between stage and finish".to_owned(),
                });
            }
        }
        self.submit_staged_flat_f32_inner(jobs, input_width, inputs_f32)?;
        self.collect_staged_flat_f32_inner(jobs, input_width, outputs)
    }

    fn evaluate_flat_f32_inner(
        &mut self,
        jobs: &[FlatControllerJob<'_>],
        input_width: usize,
        inputs_f32: &[f32],
        inputs_finite: &[u8],
        outputs: &mut FlatOutputs,
    ) -> Result<(), CoreError> {
        self.stage_flat_f32_inner(jobs, input_width, inputs_f32, inputs_finite, outputs)?;
        self.finish_staged_flat_f32_inner(jobs, input_width, inputs_f32, outputs)
    }

    /// CPU-parallel staging for fused plain-V1 on-device sensing and
    /// controller evaluation (`flife-ksj`, Gate G7). Returns `Ok(false)` when
    /// geometry is non-power-of-two or allocating fused sensor buffers would
    /// exceed [`Self::budget`] or [`DeviceOwner::limits`].
    #[expect(
        clippy::too_many_lines,
        reason = "budget-checked fused trait residency, sense-job staging, and parallel dynamic packing"
    )]
    fn stage_fused_sensed_v1_inner(
        &mut self,
        field: &FusedSensorField<'_>,
        jobs: &[SensedControllerJob<'_>],
        dynamic: &[SensedOrganismDynamic],
        outputs: &mut FlatOutputs,
    ) -> Result<bool, CoreError> {
        self.staged_flat = None;
        self.staged_fused = None;
        self.last_fused_chem_ready = None;
        self.last_command = None;

        if jobs.len() != dynamic.len() {
            return Err(CoreError::LayoutMismatch {
                buffer: "fused sensed dynamic state",
                detail: format!(
                    "expected {} dynamic entries for {} jobs, got {}",
                    jobs.len(),
                    jobs.len(),
                    dynamic.len()
                ),
            });
        }
        let geom = FusedFieldGeometry {
            grid_width: field.grid_width,
            grid_height: field.grid_height,
            world_width: field.world_width,
            world_height: field.world_height,
            levels: field.levels,
        };
        if !geom.is_pow2_spacing() {
            return Ok(false);
        }
        let cells = (geom.grid_width as usize)
            .checked_mul(geom.grid_height as usize)
            .ok_or(CoreError::Overflow {
                quantity: "metal fused sensor cells",
            })?;
        let expected_field = cells.checked_mul(FUSED_PLANES).ok_or(CoreError::Overflow {
            quantity: "metal fused sensor field",
        })?;
        if field.field_f32.len() != expected_field {
            return Err(CoreError::LayoutMismatch {
                buffer: "metal fused sensor field",
                detail: format!(
                    "expected {expected_field} field values, got {}",
                    field.field_f32.len()
                ),
            });
        }
        let Some(first) = jobs.first() else {
            outputs.clear();
            self.staged_fused = Some(StagedFusedBatch {
                geom,
                jobs_len: 0,
                count: 0,
                output_width: 0,
                all_dispatched: true,
                dynamic_and_jobs_uploaded: false,
            });
            return Ok(true);
        };
        let Some(output_width) = jobs.iter().find_map(|job| {
            let topo = job.controller.topology();
            let len = job.controller.parameters().len();
            (topo.input_width() == SENSOR_WIDTH && job_words(topo, len, 0, 0).is_ok())
                .then_some(topo.raw_output_width())
        }) else {
            let fallback_width = first.controller.topology().raw_output_width();
            outputs.prepare(jobs.len(), fallback_width)?;
            self.staged_fused = Some(StagedFusedBatch {
                geom,
                jobs_len: jobs.len(),
                count: 0,
                output_width: fallback_width,
                all_dispatched: false,
                dynamic_and_jobs_uploaded: false,
            });
            return Ok(true);
        };

        // Pre-flight budget check before compiling `FusedSensors` or mutating
        // shards so tight `BackendBudget` callers decline cleanly with 0 extra
        // allocations.
        let pre_fused_device = match self.fused_sensors.as_ref() {
            Some(fused) => fused.additional_device_bytes(geom, jobs.len())?,
            None => fused_required_device_bytes(geom, jobs.len())?,
        };
        let owner_limit = self.controllers.owner.limits().bytes;
        if self
            .controllers
            .owner
            .usage()
            .bytes
            .saturating_add(pre_fused_device)
            > owner_limit
        {
            return Ok(false);
        }
        if self.budget != BackendBudget::UNBOUNDED
            && self
                .resident_bytes()
                .saturating_add(pre_fused_device)
                .saturating_add(staging_bytes(self.budget.organisms, self.shard_count))
                > self.budget.bytes
        {
            return Ok(false);
        }

        let (all_dispatched, count) = self.place_and_stage(
            jobs,
            Some(FiniteMask::AllFinite),
            (SENSOR_WIDTH, output_width),
        )?;
        if count == 0 {
            outputs.prepare(jobs.len(), output_width)?;
            self.staged_fused = Some(StagedFusedBatch {
                geom,
                jobs_len: jobs.len(),
                count: 0,
                output_width,
                all_dispatched: false,
                dynamic_and_jobs_uploaded: false,
            });
            return Ok(true);
        }

        // Exact post-placement budget check covering `FusedSensors`, global
        // controller IO, touched shards' `jobs`, `traits`, `sense_jobs`, and
        // host staging vectors.
        let fused_device_delta = match self.fused_sensors.as_ref() {
            Some(fused) => fused.additional_device_bytes(geom, count)?,
            None => fused_required_device_bytes(geom, count)?,
        };
        let staging_state = StagingState {
            input_capacity: self.input_capacity,
            output_capacity: self.output_capacity,
            fault_capacity: self.fault_capacity,
            has_io_buffers: self.inputs.is_some() && self.raw.is_some() && self.faults.is_some(),
            has_dims: self.dims.is_some(),
        };
        let io_delta =
            pending_device_staging_bytes(count, (SENSOR_WIDTH, output_width), staging_state, count);
        let mut shard_extra_device = 0_u64;
        let mut shard_extra_host = 0_u64;
        for &(topology, key) in &self.touched {
            if let Some(shard) = self
                .buckets
                .get(topology)
                .and_then(Option::as_ref)
                .and_then(|b| b.shards.get(key))
            {
                let needed = shard.staged.len() / JOB_WORDS;
                if shard.jobs.is_none() || shard.job_capacity < needed {
                    let cap = needed.checked_next_power_of_two().unwrap_or(needed).max(64);
                    let new_b = (cap as u64).saturating_mul((JOB_WORDS * size_of::<u32>()) as u64);
                    let old_b = if shard.jobs.is_some() {
                        (shard.job_capacity as u64)
                            .saturating_mul((JOB_WORDS * size_of::<u32>()) as u64)
                    } else {
                        0
                    };
                    shard_extra_device =
                        shard_extra_device.saturating_add(new_b.saturating_sub(old_b));
                }
                if shard.traits.is_none() {
                    let trait_dev = (shard.slot_capacity as u64)
                        .saturating_mul((FUSED_TRAIT_WORDS * size_of::<u32>()) as u64);
                    let trait_host = bytes_for::<Option<(u32, GenomeId)>>(shard.slot_capacity);
                    shard_extra_device = shard_extra_device.saturating_add(trait_dev);
                    shard_extra_host = shard_extra_host.saturating_add(trait_host);
                }
                if shard.sense_jobs.is_none() || shard.sense_job_capacity < needed {
                    let cap = needed.checked_next_power_of_two().unwrap_or(needed).max(64);
                    let new_w =
                        SENSE_JOBS_HEADER.saturating_add(cap.saturating_mul(SENSE_JOB_WORDS));
                    let new_b = (new_w as u64).saturating_mul(size_of::<u32>() as u64);
                    let old_b = if shard.sense_jobs.is_some() {
                        let old_w = SENSE_JOBS_HEADER.saturating_add(
                            shard.sense_job_capacity.saturating_mul(SENSE_JOB_WORDS),
                        );
                        (old_w as u64).saturating_mul(size_of::<u32>() as u64)
                    } else {
                        0
                    };
                    shard_extra_device =
                        shard_extra_device.saturating_add(new_b.saturating_sub(old_b));
                }
                let need_sense_words =
                    SENSE_JOBS_HEADER.saturating_add(needed.saturating_mul(SENSE_JOB_WORDS));
                if shard.sense_jobs_staged.capacity() < need_sense_words {
                    let extra_w = need_sense_words - shard.sense_jobs_staged.capacity();
                    shard_extra_host = shard_extra_host
                        .saturating_add((extra_w as u64).saturating_mul(size_of::<u32>() as u64));
                }
            }
        }
        let need_dyn_words = count
            .checked_mul(FUSED_DYNAMIC_WORDS)
            .ok_or(CoreError::Overflow {
                quantity: "metal fused dynamic inputs",
            })?;
        let need_accel_words = count.checked_mul(4).ok_or(CoreError::Overflow {
            quantity: "metal fused accel words",
        })?;
        let host_delta = shard_extra_host
            .saturating_add(
                (need_dyn_words.saturating_sub(self.fused_dynamic_words.capacity()) as u64)
                    .saturating_mul(size_of::<u32>() as u64),
            )
            .saturating_add(
                (need_accel_words.saturating_sub(self.fused_accel_words.capacity()) as u64)
                    .saturating_mul(size_of::<u32>() as u64),
            )
            .saturating_add(
                (count.saturating_sub(self.fused_fault_words.capacity()) as u64)
                    .saturating_mul(size_of::<u32>() as u64),
            );
        let device_delta = fused_device_delta
            .saturating_add(io_delta)
            .saturating_add(shard_extra_device);
        let total_delta = device_delta.saturating_add(host_delta);
        if self
            .controllers
            .owner
            .usage()
            .bytes
            .saturating_add(device_delta)
            > owner_limit
        {
            return Ok(false);
        }
        if self.budget != BackendBudget::UNBOUNDED
            && self.resident_bytes().saturating_add(total_delta) > self.budget.bytes
        {
            return Ok(false);
        }

        if self.fused_sensors.is_none() {
            self.fused_sensors = Some(FusedSensors::with_owner(self.controllers.owner.clone())?);
        }
        if let Some(fused) = self.fused_sensors.as_mut() {
            match fused.prepare_buffers(geom, count) {
                Ok(()) => {}
                Err(CoreError::BudgetExhausted { .. }) => return Ok(false),
                Err(error) => return Err(error),
            }
        }
        self.hold(count, SENSOR_WIDTH, output_width)?;
        self.ensure_touched_shard_jobs()?;

        // Ensure per-shard `traits`, `trait_occupants`, `sense_jobs`, and
        // `sense_jobs_staged`, recording each touched shard's `(job_base, stride)`.
        let owner = self.controllers.owner.clone();
        let finest = geom.finest_scale();
        let pyr_key = (finest.to_bits(), geom.levels);
        let mut touched_meta: Vec<(usize, u64, usize, usize, FastDivU64)> =
            Vec::with_capacity(self.touched.len());
        let mut all_dense = true;
        let mut job_base = 0_usize;
        for &(topology, key) in &self.touched {
            if usize::try_from(key).is_err() || key >= DENSE_SHARDS as u64 {
                all_dense = false;
            }
            let Some(bucket) = self.buckets.get_mut(topology).and_then(Option::as_mut) else {
                return Err(CoreError::StateConflict {
                    operation: "stage fused sensors",
                    detail: format!("missing bucket {topology}"),
                });
            };
            let Some(geometry) = bucket.geometry else {
                return Err(CoreError::StateConflict {
                    operation: "stage fused sensors",
                    detail: format!("missing shard geometry for bucket {topology}"),
                });
            };
            let Some(fast_stride) = FastDivU64::new(geometry.slot_stride_elements()) else {
                return Err(CoreError::StateConflict {
                    operation: "stage fused sensors",
                    detail: "zero shard slot stride".to_owned(),
                });
            };
            let Some(shard) = bucket.shards.get_mut(key) else {
                return Err(CoreError::StateConflict {
                    operation: "stage fused sensors",
                    detail: format!("missing shard ({topology}, {key})"),
                });
            };
            let shard_count = shard.staged.len() / JOB_WORDS;
            if shard.traits.is_none() {
                let words = shard.slot_capacity.checked_mul(FUSED_TRAIT_WORDS).ok_or(
                    CoreError::Overflow {
                        quantity: "metal shard traits",
                    },
                )?;
                let traits_buf = match owner.zeroed_owned::<u32>(words) {
                    Ok(buf) => buf,
                    Err(CoreError::BudgetExhausted { .. }) => return Ok(false),
                    Err(error) => return Err(error),
                };
                shard.trait_occupants.clear();
                shard
                    .trait_occupants
                    .try_reserve_exact(shard.slot_capacity)
                    .map_err(|_| CoreError::AllocationFailed {
                        buffer: "metal shard trait slots",
                        bytes: bytes_for::<Option<(u32, GenomeId)>>(shard.slot_capacity),
                    })?;
                shard.trait_occupants.resize(shard.slot_capacity, None);
                shard.trait_pyramid_key = Some(pyr_key);
                shard.traits = Some(traits_buf);
            } else if shard.trait_pyramid_key != Some(pyr_key)
                || shard.trait_occupants.len() != shard.slot_capacity
            {
                shard.trait_occupants.clear();
                shard.trait_occupants.resize(shard.slot_capacity, None);
                shard.trait_pyramid_key = Some(pyr_key);
            }
            if shard.sense_jobs.is_none() || shard.sense_job_capacity < shard_count {
                let cap = shard_count
                    .checked_next_power_of_two()
                    .ok_or(CoreError::Overflow {
                        quantity: "metal shard sense jobs",
                    })?
                    .max(64);
                let words = SENSE_JOBS_HEADER
                    .checked_add(
                        cap.checked_mul(SENSE_JOB_WORDS)
                            .ok_or(CoreError::Overflow {
                                quantity: "metal shard sense job words",
                            })?,
                    )
                    .ok_or(CoreError::Overflow {
                        quantity: "metal shard sense job words",
                    })?;
                shard.sense_jobs = None;
                shard.sense_job_capacity = 0;
                shard.sense_jobs = Some(match owner.zeroed_owned::<u32>(words) {
                    Ok(buf) => buf,
                    Err(CoreError::BudgetExhausted { .. }) => return Ok(false),
                    Err(error) => return Err(error),
                });
                shard.sense_job_capacity = cap;
            }
            let staged_words = SENSE_JOBS_HEADER
                .checked_add(shard_count.checked_mul(SENSE_JOB_WORDS).ok_or(
                    CoreError::Overflow {
                        quantity: "metal shard sense jobs",
                    },
                )?)
                .ok_or(CoreError::Overflow {
                    quantity: "metal shard sense jobs",
                })?;
            if shard.sense_jobs_staged.capacity() < staged_words {
                let extra = staged_words - shard.sense_jobs_staged.len();
                reserve(
                    &mut shard.sense_jobs_staged,
                    extra,
                    "metal shard sense jobs",
                )?;
            }
            shard.sense_jobs_staged.resize(staged_words, 0);
            touched_meta.push((topology, key, job_base, shard_count, fast_stride));
            job_base = job_base
                .checked_add(shard_count)
                .ok_or(CoreError::Overflow {
                    quantity: "metal fused sensor job base",
                })?;
        }

        // Emit `[shard_count, job_base, row, local_slot, ...]` and identify any
        // newly occupied slots needing sensing-trait upload.
        #[derive(Clone, Copy)]
        struct MissingTrait {
            local: usize,
            orig_idx: usize,
            own: (u32, GenomeId),
        }
        let dispatched_slice = self.dispatched.as_slice();
        let mut missing_by_shard: Vec<(usize, u64, Vec<MissingTrait>)> = Vec::new();
        let workers = self.staging_workers.max(1);
        if all_dense && workers > 1 && count > 131_072 && touched_meta.len() > 1 {
            struct DenseSenseTask<'a> {
                topology: usize,
                key: u64,
                job_base: usize,
                shard_count: usize,
                fast_stride: FastDivU64,
                staged: &'a [u32],
                trait_occupants: &'a [Option<(u32, GenomeId)>],
                sense_jobs_out: &'a mut [u32],
                missing: Vec<MissingTrait>,
            }
            let mut tasks: Vec<DenseSenseTask<'_>> = Vec::with_capacity(touched_meta.len());
            let mut meta_cursor = 0_usize;
            for (topology, bucket_opt) in self.buckets.iter_mut().enumerate() {
                let Some(bucket) = bucket_opt.as_mut() else {
                    continue;
                };
                for (shard_idx, shard_opt) in bucket.shards.dense.iter_mut().enumerate() {
                    let Some(shard) = shard_opt.as_mut() else {
                        continue;
                    };
                    if shard.staged.is_empty() {
                        continue;
                    }
                    let Some(&(mt, mk, jb, sc, fs)) = touched_meta.get(meta_cursor) else {
                        return Err(CoreError::StateConflict {
                            operation: "stage fused sensors",
                            detail: "touched shard metadata mismatch".to_owned(),
                        });
                    };
                    if mt != topology || mk != shard_idx as u64 {
                        return Err(CoreError::StateConflict {
                            operation: "stage fused sensors",
                            detail: "dense shard order diverged from touched list".to_owned(),
                        });
                    }
                    meta_cursor += 1;
                    tasks.push(DenseSenseTask {
                        topology,
                        key: mk,
                        job_base: jb,
                        shard_count: sc,
                        fast_stride: fs,
                        staged: shard.staged.as_slice(),
                        trait_occupants: shard.trait_occupants.as_slice(),
                        sense_jobs_out: shard.sense_jobs_staged.as_mut_slice(),
                        missing: Vec::new(),
                    });
                }
            }
            pool::try_parallel_tasks(workers, "stage fused sense jobs", &mut tasks, |_, task| {
                task.sense_jobs_out[0] =
                    u32::try_from(task.shard_count).map_err(|_| CoreError::Overflow {
                        quantity: "metal shard sense jobs",
                    })?;
                task.sense_jobs_out[1] =
                    u32::try_from(task.job_base).map_err(|_| CoreError::Overflow {
                        quantity: "metal shard sense job base",
                    })?;
                let pairs_out = &mut task.sense_jobs_out[SENSE_JOBS_HEADER..];
                for (entry, dst) in task
                    .staged
                    .as_chunks::<JOB_WORDS>()
                    .0
                    .iter()
                    .zip(pairs_out.as_chunks_mut::<SENSE_JOB_WORDS>().0)
                {
                    let row_word = entry[0];
                    let offset_word = entry[1];
                    let (local_u64, _) = task.fast_stride.div_rem(u64::from(offset_word));
                    let local = usize::try_from(local_u64).map_err(|_| CoreError::Overflow {
                        quantity: "metal shard trait slot",
                    })?;
                    let local_word = u32::try_from(local).map_err(|_| CoreError::Overflow {
                        quantity: "metal shard trait slot",
                    })?;
                    dst[0] = row_word;
                    dst[1] = local_word;
                    let row = row_word as usize;
                    let orig_idx = if all_dispatched {
                        row
                    } else {
                        dispatched_slice.get(row).copied().ok_or_else(|| {
                            CoreError::StateConflict {
                                operation: "stage fused sensors",
                                detail: format!("missing dispatched row {row}"),
                            }
                        })?
                    };
                    let job = &jobs[orig_idx];
                    let own = (job.slot.generation(), job.genome);
                    if task.trait_occupants.get(local).copied().flatten() != Some(own) {
                        task.missing.push(MissingTrait {
                            local,
                            orig_idx,
                            own,
                        });
                    }
                }
                Ok(())
            })?;
            for task in tasks {
                if !task.missing.is_empty() {
                    missing_by_shard.push((task.topology, task.key, task.missing));
                }
            }
        } else {
            for &(topology, key, jb, sc, fast_stride) in &touched_meta {
                let Some(shard) = self
                    .buckets
                    .get_mut(topology)
                    .and_then(Option::as_mut)
                    .and_then(|b| b.shards.get_mut(key))
                else {
                    continue;
                };
                shard.sense_jobs_staged[0] =
                    u32::try_from(sc).map_err(|_| CoreError::Overflow {
                        quantity: "metal shard sense jobs",
                    })?;
                shard.sense_jobs_staged[1] =
                    u32::try_from(jb).map_err(|_| CoreError::Overflow {
                        quantity: "metal shard sense job base",
                    })?;
                let mut missing = Vec::new();
                for (entry, dst) in shard.staged.as_chunks::<JOB_WORDS>().0.iter().zip(
                    shard.sense_jobs_staged[SENSE_JOBS_HEADER..]
                        .as_chunks_mut::<SENSE_JOB_WORDS>()
                        .0,
                ) {
                    let row_word = entry[0];
                    let offset_word = entry[1];
                    let (local_u64, _) = fast_stride.div_rem(u64::from(offset_word));
                    let local = usize::try_from(local_u64).map_err(|_| CoreError::Overflow {
                        quantity: "metal shard trait slot",
                    })?;
                    let local_word = u32::try_from(local).map_err(|_| CoreError::Overflow {
                        quantity: "metal shard trait slot",
                    })?;
                    dst[0] = row_word;
                    dst[1] = local_word;
                    let row = row_word as usize;
                    let orig_idx = if all_dispatched {
                        row
                    } else {
                        dispatched_slice.get(row).copied().ok_or_else(|| {
                            CoreError::StateConflict {
                                operation: "stage fused sensors",
                                detail: format!("missing dispatched row {row}"),
                            }
                        })?
                    };
                    let job = &jobs[orig_idx];
                    let own = (job.slot.generation(), job.genome);
                    if shard.trait_occupants.get(local).copied().flatten() != Some(own) {
                        missing.push(MissingTrait {
                            local,
                            orig_idx,
                            own,
                        });
                    }
                }
                if !missing.is_empty() {
                    missing_by_shard.push((topology, key, missing));
                }
            }
        }

        // Upload any missing traits (tick-1 bulk upload or steady-state newborns).
        if !missing_by_shard.is_empty() {
            let mut trait_wave: Vec<u32> = Vec::new();
            for (topology, key, mut missing) in missing_by_shard {
                missing.sort_unstable_by_key(|m| m.local);
                missing.dedup_by_key(|m| m.local);
                let total_words =
                    missing
                        .len()
                        .checked_mul(FUSED_TRAIT_WORDS)
                        .ok_or(CoreError::Overflow {
                            quantity: "metal shard trait wave",
                        })?;
                if trait_wave.len() < total_words {
                    trait_wave.resize(total_words, 0);
                }
                let wave_slice = &mut trait_wave[..total_words];
                for (item, dst_arr) in missing
                    .iter()
                    .zip(wave_slice.as_chunks_mut::<FUSED_TRAIT_WORDS>().0)
                {
                    let job = &jobs[item.orig_idx];
                    // Invalid/out-of-range sensing scale encodes `level = u32::MAX`
                    // so the GPU sets `sensor_faults[row] = 1` and defers cleanly.
                    let (level, blends, blend_t) = blend_for_scale(
                        job.sensing_scale,
                        finest,
                        geom.levels,
                    )
                    .unwrap_or((u32::MAX, 0, 0.0));
                    pack_traits_into(
                        job.motion_response,
                        job.affinity,
                        level,
                        blends,
                        blend_t,
                        dst_arr,
                    );
                }
                let Some(shard) = self
                    .buckets
                    .get_mut(topology)
                    .and_then(Option::as_mut)
                    .and_then(|b| b.shards.get_mut(key))
                else {
                    continue;
                };
                let Some(traits_buf) = shard.traits.as_ref().map(Owned::buffer) else {
                    continue;
                };
                let mut writes: Vec<(usize, &[u32])> = Vec::with_capacity(missing.len());
                for (i, item) in missing.iter().enumerate() {
                    let s = i * FUSED_TRAIT_WORDS;
                    writes.push((
                        item.local * FUSED_TRAIT_WORDS,
                        &wave_slice[s..s + FUSED_TRAIT_WORDS],
                    ));
                }
                owner.write(traits_buf)?.write_many(&writes)?;
                for item in &missing {
                    if let Some(occ) = shard.trait_occupants.get_mut(item.local) {
                        *occ = Some(item.own);
                    }
                }
            }
        }

        // Pre-size host dynamic staging buffer here (surfacing any allocation
        // error during staging) while deferring the lightweight sequential
        // packing (~0.1-0.4 ms) to the off-CPU overlap thread inside
        // `finish_staged_fused_sensed_v1_inner`, eliminating a full worker-pool
        // barrier before CPU Phases 5-6 begin.
        if self.fused_dynamic_words.capacity() < need_dyn_words {
            let extra = need_dyn_words - self.fused_dynamic_words.len();
            reserve(
                &mut self.fused_dynamic_words,
                extra,
                "metal fused dynamic inputs",
            )?;
        }
        self.fused_dynamic_words.resize(need_dyn_words, 0);

        outputs.prepare(jobs.len(), output_width)?;
        self.staged_fused = Some(StagedFusedBatch {
            geom,
            jobs_len: jobs.len(),
            count,
            output_width,
            all_dispatched,
            dynamic_and_jobs_uploaded: false,
        });
        Ok(true)
    }

    /// Steady-state zero-allocation parallel staging path for
    /// [`Self::stage_fused_sensed_keys_v1_inner`]: verifies residency and
    /// sensing-trait occupancy directly from compact `'static`
    /// [`SensedControllerKey`] handles in Pass A, resolves and uploads only
    /// rare empty-slot newborns/missing traits via `resolve_job`, and emits
    /// both `shard.staged` (`JOB_WORDS`) and `shard.sense_jobs_staged`
    /// (`SENSE_JOB_WORDS`) in one single parallel Pass B across all workers
    /// (eliminating both the `28.8 MB/tick` `SensedControllerJob` buffer and
    /// the third `DenseSenseTask` pass).
    ///
    /// Returns `Ok(None)` without mutating state whenever any cold-start or
    /// growth condition requires full [`Self::stage_fused_sensed_v1_inner`].
    #[expect(
        clippy::too_many_lines,
        reason = "two-pass fused resident key verification, rare newborn/trait upload, and combined job+sense staging"
    )]
    fn try_stage_fused_keys_steady_fast<'a>(
        &mut self,
        field: &FusedSensorField<'_>,
        keys: &[SensedControllerKey],
        dynamic: &[SensedOrganismDynamic],
        outputs: &mut FlatOutputs,
        resolve_job: &(dyn Fn(usize) -> Result<SensedControllerJob<'a>, CoreError> + Sync),
    ) -> Result<Option<bool>, CoreError> {
        const MAX_FAST_SHARDS: usize = 64;
        const MAX_FAST_DENSE_SHARDS: usize = 64;
        const MAX_FAST_NEWBORNS: usize = 64;

        #[derive(Clone, Copy)]
        struct FastTopoInfo {
            dtype: WeightDtype,
            shape_word: u32,
            params: u64,
            slots_div: FastDivU64,
            stride: u64,
        }

        #[derive(Clone, Copy)]
        struct NewbornKey {
            job_idx: usize,
            active_shard: usize,
            local: usize,
            offset: u64,
            own: (u32, GenomeId),
        }

        #[derive(Clone, Copy)]
        struct MissingTraitKey {
            job_idx: usize,
            active_shard: usize,
            local: usize,
            own: (u32, GenomeId),
        }

        if keys.len() < 1_024 || dynamic.len() != keys.len() || u32::try_from(keys.len()).is_err() {
            return Ok(None);
        }
        let geom = FusedFieldGeometry {
            grid_width: field.grid_width,
            grid_height: field.grid_height,
            world_width: field.world_width,
            world_height: field.world_height,
            levels: field.levels,
        };
        let cells = (geom.grid_width as usize)
            .checked_mul(geom.grid_height as usize)
            .ok_or(CoreError::Overflow {
                quantity: "metal fused sensor cells",
            })?;
        let expected_field = cells.checked_mul(FUSED_PLANES).ok_or(CoreError::Overflow {
            quantity: "metal fused sensor field",
        })?;
        if field.field_f32.len() != expected_field {
            return Ok(None);
        }
        let Some(fused) = self.fused_sensors.as_ref() else {
            return Ok(None);
        };
        if fused.additional_device_bytes(geom, keys.len())? != 0 {
            return Ok(None);
        }
        let need_inputs = keys
            .len()
            .checked_mul(SENSOR_WIDTH)
            .ok_or(CoreError::Overflow {
                quantity: "metal controller input elements",
            })?;
        if self.inputs.is_none()
            || self.raw.is_none()
            || self.faults.is_none()
            || self.dims.is_none()
            || self.input_capacity < need_inputs
            || self.fault_capacity < keys.len()
        {
            return Ok(None);
        }
        let need_dyn_words =
            keys.len()
                .checked_mul(FUSED_DYNAMIC_WORDS)
                .ok_or(CoreError::Overflow {
                    quantity: "metal fused dynamic inputs",
                })?;
        if self.fused_dynamic_words.capacity() < need_dyn_words {
            return Ok(None);
        }

        let finest = geom.finest_scale();
        let pyr_key = (finest.to_bits(), geom.levels);
        let mut output_width: Option<usize> = None;
        let mut active_shards = [(0_usize, 0_usize); MAX_FAST_SHARDS];
        let mut active_len = 0_usize;
        let mut shard_map = [[u8::MAX; MAX_FAST_DENSE_SHARDS]; TOPO_CACHE_SLOTS];
        let mut topo_info: [Option<FastTopoInfo>; TOPO_CACHE_SLOTS] = [None; TOPO_CACHE_SLOTS];

        for (topology, bucket_opt) in self.buckets.iter().enumerate() {
            let Some(bucket) = bucket_opt.as_ref() else {
                continue;
            };
            if !bucket.shards.sparse.is_empty() {
                return Ok(None);
            }
            if bucket.topology.input_width() != SENSOR_WIDTH {
                return Ok(None);
            }
            let bw = bucket.topology.raw_output_width();
            match output_width {
                None => output_width = Some(bw),
                Some(prev) if prev != bw => return Ok(None),
                Some(_) => {}
            }
            let (Some(geometry), Some(shape_word)) = (bucket.geometry, bucket.shape_word) else {
                if bucket.shards.dense.iter().any(Option::is_some) {
                    return Ok(None);
                }
                continue;
            };
            let Some(slots_div) = FastDivU64::new(geometry.slots_per_shard()) else {
                return Ok(None);
            };
            topo_info[topology] = Some(FastTopoInfo {
                dtype: bucket.dtype,
                shape_word,
                params: geometry.parameters(),
                slots_div,
                stride: geometry.slot_stride_elements(),
            });
            for (shard_idx, shard_opt) in bucket.shards.dense.iter().enumerate() {
                let Some(shard) = shard_opt.as_ref() else {
                    continue;
                };
                if shard_idx >= MAX_FAST_DENSE_SHARDS
                    || active_len >= MAX_FAST_SHARDS
                    || shard.traits.is_none()
                    || shard.trait_pyramid_key != Some(pyr_key)
                    || shard.trait_occupants.len() != shard.slot_capacity
                    || shard.occupants.len() != shard.slot_capacity
                    || shard.jobs.is_none()
                    || shard.sense_jobs.is_none()
                {
                    return Ok(None);
                }
                #[expect(
                    clippy::cast_possible_truncation,
                    reason = "active_len < MAX_FAST_SHARDS (64) <= u8::MAX"
                )]
                {
                    shard_map[topology][shard_idx] = active_len as u8;
                }
                active_shards[active_len] = (topology, shard_idx);
                active_len += 1;
            }
        }
        let Some(output_width) = output_width else {
            return Ok(None);
        };
        if active_len == 0 {
            return Ok(None);
        }
        let need_outputs = keys
            .len()
            .checked_mul(output_width)
            .ok_or(CoreError::Overflow {
                quantity: "metal controller output elements",
            })?;
        if self.output_capacity < need_outputs {
            return Ok(None);
        }

        let workers = self.staging_workers.max(1);
        let chunk_count = workers
            .saturating_mul(4)
            .min(128)
            .min(keys.len().div_ceil(512))
            .max(1);
        let chunk_len = keys.len().div_ceil(chunk_count);

        // Pass A (read-only): verify parameter & trait residency, count jobs
        // per active shard, and gather rare empty-slot newborns/missing traits.
        let (chunk_counts, newborns, missing_traits): (
            Vec<[usize; MAX_FAST_SHARDS]>,
            Vec<NewbornKey>,
            Vec<MissingTraitKey>,
        ) = {
            let mut occupant_slices: [&[Option<(u32, GenomeId)>]; MAX_FAST_SHARDS] =
                [&[]; MAX_FAST_SHARDS];
            let mut trait_occ_slices: [&[Option<(u32, GenomeId)>]; MAX_FAST_SHARDS] =
                [&[]; MAX_FAST_SHARDS];
            for s in 0..active_len {
                let (topology, shard_idx) = active_shards[s];
                let Some(shard) = self.buckets[topology]
                    .as_ref()
                    .and_then(|b| b.shards.dense.get(shard_idx))
                    .and_then(Option::as_ref)
                else {
                    return Ok(None);
                };
                occupant_slices[s] = shard.occupants.as_slice();
                trait_occ_slices[s] = shard.trait_occupants.as_slice();
            }

            struct VerifyKeysChunk<'k> {
                base: usize,
                keys: &'k [SensedControllerKey],
                counts: [usize; MAX_FAST_SHARDS],
                newborns: Vec<NewbornKey>,
                missing_traits: Vec<MissingTraitKey>,
                fallback: bool,
            }
            let mut tasks: Vec<VerifyKeysChunk<'_>> = keys
                .chunks(chunk_len)
                .enumerate()
                .map(|(idx, chunk)| VerifyKeysChunk {
                    base: idx * chunk_len,
                    keys: chunk,
                    counts: [0; MAX_FAST_SHARDS],
                    newborns: Vec::new(),
                    missing_traits: Vec::new(),
                    fallback: false,
                })
                .collect();

            pool::parallel_tasks(workers, "metal fused key verify", &mut tasks, |_, task| {
                for (local_i, key) in task.keys.iter().enumerate() {
                    let slot = key.slot;
                    let topology = slot.topology() as usize;
                    if topology >= TOPO_CACHE_SLOTS {
                        task.fallback = true;
                        return;
                    }
                    let Some(info) = topo_info[topology] else {
                        task.fallback = true;
                        return;
                    };
                    let (shard_idx_u64, local_u64) = info.slots_div.div_rem(slot.slot());
                    let offset_u64 = local_u64 * info.stride;
                    if shard_idx_u64 >= MAX_FAST_DENSE_SHARDS as u64
                        || u32::try_from(offset_u64).is_err()
                        || u32::try_from(local_u64).is_err()
                    {
                        task.fallback = true;
                        return;
                    }
                    let active_id = shard_map[topology][shard_idx_u64 as usize];
                    if active_id == u8::MAX {
                        task.fallback = true;
                        return;
                    }
                    let s = active_id as usize;
                    let Ok(local) = usize::try_from(local_u64) else {
                        task.fallback = true;
                        return;
                    };
                    let Some(&occupant) = occupant_slices[s].get(local) else {
                        task.fallback = true;
                        return;
                    };
                    let own = (slot.generation(), key.genome);
                    if occupant == Some(own) {
                        task.counts[s] += 1;
                        if trait_occ_slices[s].get(local).copied().flatten() != Some(own) {
                            if task.missing_traits.len() >= MAX_FAST_NEWBORNS {
                                task.fallback = true;
                                return;
                            }
                            task.missing_traits.push(MissingTraitKey {
                                job_idx: task.base + local_i,
                                active_shard: s,
                                local,
                                own,
                            });
                        }
                    } else if occupant.is_none() {
                        if task.newborns.len() >= MAX_FAST_NEWBORNS
                            || task.missing_traits.len() >= MAX_FAST_NEWBORNS
                        {
                            task.fallback = true;
                            return;
                        }
                        let job_idx = task.base + local_i;
                        task.newborns.push(NewbornKey {
                            job_idx,
                            active_shard: s,
                            local,
                            offset: offset_u64,
                            own,
                        });
                        task.missing_traits.push(MissingTraitKey {
                            job_idx,
                            active_shard: s,
                            local,
                            own,
                        });
                        task.counts[s] += 1;
                    } else {
                        task.fallback = true;
                        return;
                    }
                }
            })?;

            if tasks.iter().any(|t| t.fallback) {
                return Ok(None);
            }
            let total_newborns: usize = tasks.iter().map(|t| t.newborns.len()).sum();
            let total_missing: usize = tasks.iter().map(|t| t.missing_traits.len()).sum();
            if total_newborns > MAX_FAST_NEWBORNS || total_missing > MAX_FAST_NEWBORNS {
                return Ok(None);
            }
            let mut all_counts = Vec::with_capacity(tasks.len());
            let mut all_newborns = Vec::with_capacity(total_newborns);
            let mut all_missing = Vec::with_capacity(total_missing);
            for mut task in tasks {
                all_counts.push(task.counts);
                all_newborns.append(&mut task.newborns);
                all_missing.append(&mut task.missing_traits);
            }
            (all_counts, all_newborns, all_missing)
        };

        // Pre-check all touched shard capacities BEFORE mutating any state so
        // growth always goes through the full budget-admitted cold path.
        let mut shard_totals = [0_usize; MAX_FAST_SHARDS];
        for counts in &chunk_counts {
            for s in 0..active_len {
                shard_totals[s] += counts[s];
            }
        }
        for (s, &count) in shard_totals.iter().enumerate().take(active_len) {
            if count == 0 {
                continue;
            }
            let (topology, shard_idx) = active_shards[s];
            let Some(shard) = self.buckets[topology]
                .as_ref()
                .and_then(|b| b.shards.dense.get(shard_idx))
                .and_then(Option::as_ref)
            else {
                return Ok(None);
            };
            let needed_job_words = count.checked_mul(JOB_WORDS).ok_or(CoreError::Overflow {
                quantity: "metal jobs",
            })?;
            let needed_sense_words = SENSE_JOBS_HEADER
                .checked_add(
                    count
                        .checked_mul(SENSE_JOB_WORDS)
                        .ok_or(CoreError::Overflow {
                            quantity: "metal shard sense jobs",
                        })?,
                )
                .ok_or(CoreError::Overflow {
                    quantity: "metal shard sense jobs",
                })?;
            if shard.job_capacity < count
                || shard.sense_job_capacity < count
                || shard.staged.capacity() < needed_job_words
                || shard.sense_jobs_staged.capacity() < needed_sense_words
            {
                return Ok(None);
            }
        }

        // Pre-validate and upload rare empty-slot newborns (0..=64).
        if !newborns.is_empty() {
            let mut resolved_newborns: Vec<SensedControllerJob<'a>> =
                Vec::with_capacity(newborns.len());
            for (i, nb) in newborns.iter().enumerate() {
                if newborns[..i]
                    .iter()
                    .any(|prev| prev.active_shard == nb.active_shard && prev.local == nb.local)
                {
                    return Ok(None);
                }
                if usize::try_from(nb.offset).is_err() {
                    return Ok(None);
                }
                let job = resolve_job(nb.job_idx)?;
                let key = keys[nb.job_idx];
                if job.genome != key.genome || job.slot != key.slot {
                    return Ok(None);
                }
                let (topology, shard_idx) = active_shards[nb.active_shard];
                let Some(bucket) = self.buckets[topology].as_ref() else {
                    return Ok(None);
                };
                let Some(info) = topo_info[topology] else {
                    return Ok(None);
                };
                let job_topo = job.controller.topology();
                let job_params = job.controller.parameters();
                if job_topo.input_width() != SENSOR_WIDTH
                    || job_topo.raw_output_width() != output_width
                    || job_params.dtype() != info.dtype
                    || job_params.len() as u64 != info.params
                    || job_topo != &bucket.topology
                {
                    return Ok(None);
                }
                let Some(shard) = bucket.shards.dense.get(shard_idx).and_then(Option::as_ref)
                else {
                    return Ok(None);
                };
                if shard.occupants.get(nb.local).copied().flatten().is_some() {
                    return Ok(None);
                }
                let dtype_matches = matches!(
                    (&shard.parameters, job_params),
                    (ShardParameters::F32(_), Weights::F32(_))
                        | (ShardParameters::F16(_), Weights::F16(_))
                );
                if !dtype_matches {
                    return Ok(None);
                }
                resolved_newborns.push(job);
            }
            let owner = &self.controllers.owner;
            let mut active_lease: Option<(usize, ShardWriteLease)> = None;
            for (nb, job) in newborns.iter().zip(&resolved_newborns) {
                let (topology, shard_idx) = active_shards[nb.active_shard];
                let Some(shard) = self.buckets[topology]
                    .as_mut()
                    .and_then(|b| b.shards.dense.get_mut(shard_idx))
                    .and_then(Option::as_mut)
                else {
                    return Ok(None);
                };
                let offset = usize::try_from(nb.offset).map_err(|_| CoreError::Overflow {
                    quantity: "arena offset",
                })?;
                if !matches!(active_lease, Some((ls, _)) if ls == nb.active_shard) {
                    drop(active_lease.take());
                    let lease = match &shard.parameters {
                        ShardParameters::F32(buffer) => {
                            ShardWriteLease::F32(owner.write(buffer.buffer())?)
                        }
                        ShardParameters::F16(words) => {
                            ShardWriteLease::F16(owner.write(words.buffer())?)
                        }
                    };
                    active_lease = Some((nb.active_shard, lease));
                }
                match (
                    active_lease.as_mut().map(|(_, lease)| lease),
                    job.controller.parameters(),
                ) {
                    (Some(ShardWriteLease::F32(lease)), Weights::F32(values)) => {
                        lease.write(offset, values)?;
                    }
                    (Some(ShardWriteLease::F16(lease)), Weights::F16(values)) => {
                        pack_f16_for_metal(
                            job.controller.topology(),
                            values,
                            &mut self.packed_f16,
                        )?;
                        lease.write(offset / 2, &self.packed_f16)?;
                    }
                    _ => return Ok(None),
                }
                shard.occupants[nb.local] = Some(nb.own);
                shard.live_count += 1;
                self.uploads += 1;
            }
            drop(active_lease);
        }

        // Upload rare missing sensing traits (0..=64).
        if !missing_traits.is_empty() {
            let owner = self.controllers.owner.clone();
            let mut missing_sorted = missing_traits;
            missing_sorted.sort_unstable_by_key(|m| (m.active_shard, m.local));
            missing_sorted.dedup_by_key(|m| (m.active_shard, m.local));
            let mut trait_wave = vec![0_u32; missing_sorted.len() * FUSED_TRAIT_WORDS];
            let mut start = 0_usize;
            while start < missing_sorted.len() {
                let s = missing_sorted[start].active_shard;
                let mut end = start + 1;
                while end < missing_sorted.len() && missing_sorted[end].active_shard == s {
                    end += 1;
                }
                let group = &missing_sorted[start..end];
                let wave_words = group.len() * FUSED_TRAIT_WORDS;
                let wave_slice = &mut trait_wave[..wave_words];
                for (item, dst_arr) in group
                    .iter()
                    .zip(wave_slice.as_chunks_mut::<FUSED_TRAIT_WORDS>().0)
                {
                    let job = resolve_job(item.job_idx)?;
                    let (level, blends, blend_t) = blend_for_scale(
                        job.sensing_scale,
                        finest,
                        geom.levels,
                    )
                    .unwrap_or((u32::MAX, 0, 0.0));
                    pack_traits_into(
                        job.motion_response,
                        job.affinity,
                        level,
                        blends,
                        blend_t,
                        dst_arr,
                    );
                }
                let (topology, shard_idx) = active_shards[s];
                if let Some(shard) = self.buckets[topology]
                    .as_mut()
                    .and_then(|b| b.shards.dense.get_mut(shard_idx))
                    .and_then(Option::as_mut)
                    && let Some(traits_buf) = shard.traits.as_ref().map(Owned::buffer)
                {
                    let mut writes: Vec<(usize, &[u32])> = Vec::with_capacity(group.len());
                    for (i, item) in group.iter().enumerate() {
                        let off = i * FUSED_TRAIT_WORDS;
                        writes.push((
                            item.local * FUSED_TRAIT_WORDS,
                            &wave_slice[off..off + FUSED_TRAIT_WORDS],
                        ));
                    }
                    owner.write(traits_buf)?.write_many(&writes)?;
                    for item in group {
                        if let Some(occ) = shard.trait_occupants.get_mut(item.local) {
                            *occ = Some(item.own);
                        }
                    }
                }
                start = end;
            }
        }

        // Size already-reserved host staging slices and write per-shard sense
        // job headers (`[shard_count, job_base]`).
        self.dispatched.clear();
        self.touched.clear();
        let touched_count = shard_totals[..active_len]
            .iter()
            .filter(|&&c| c > 0)
            .count();
        if self.touched.capacity() < touched_count {
            reserve(&mut self.touched, touched_count, "metal controller shards")?;
        }
        let mut job_base = 0_usize;
        for (s, &count) in shard_totals.iter().enumerate().take(active_len) {
            let (topology, shard_idx) = active_shards[s];
            let Some(shard) = self.buckets[topology]
                .as_mut()
                .and_then(|b| b.shards.dense.get_mut(shard_idx))
                .and_then(Option::as_mut)
            else {
                return Ok(None);
            };
            if count == 0 {
                shard.staged.clear();
                continue;
            }
            self.touched.push((topology, shard_idx as u64));
            let needed_job_words = count * JOB_WORDS;
            if shard.staged.len() >= needed_job_words {
                shard.staged.truncate(needed_job_words);
            } else {
                shard.staged.resize(needed_job_words, 0);
            }
            let needed_sense_words = SENSE_JOBS_HEADER + count * SENSE_JOB_WORDS;
            if shard.sense_jobs_staged.len() >= needed_sense_words {
                shard.sense_jobs_staged.truncate(needed_sense_words);
            } else {
                shard.sense_jobs_staged.resize(needed_sense_words, 0);
            }
            shard.sense_jobs_staged[0] = u32::try_from(count).map_err(|_| CoreError::Overflow {
                quantity: "metal shard sense jobs",
            })?;
            shard.sense_jobs_staged[1] =
                u32::try_from(job_base).map_err(|_| CoreError::Overflow {
                    quantity: "metal shard sense job base",
                })?;
            job_base = job_base.checked_add(count).ok_or(CoreError::Overflow {
                quantity: "metal fused sensor job base",
            })?;
        }

        // Pass B (parallel across all workers): emit `shard.staged` (`JOB_WORDS`),
        // `shard.sense_jobs_staged[SENSE_JOBS_HEADER..]` (`SENSE_JOB_WORDS`), AND
        // `self.fused_dynamic_words` (`FUSED_DYNAMIC_WORDS`) in one single pass so
        // `finish_staged_fused_sensed_v1_inner` has zero pre-submit packing work.
        self.fused_dynamic_words.resize(need_dyn_words, 0);
        let actual_chunks = chunk_counts.len();
        struct EmitFusedChunk<'a> {
            base: usize,
            keys: &'a [SensedControllerKey],
            dynamic: &'a [SensedOrganismDynamic],
            dyn_words_out: &'a mut [u32],
            job_outs: [&'a mut [u32]; MAX_FAST_SHARDS],
            sense_outs: [&'a mut [u32]; MAX_FAST_SHARDS],
        }
        let mut emit_tasks: Vec<EmitFusedChunk<'_>> = keys
            .chunks(chunk_len)
            .zip(dynamic.chunks(chunk_len))
            .zip(
                self.fused_dynamic_words[..need_dyn_words]
                    .chunks_mut(chunk_len * FUSED_DYNAMIC_WORDS),
            )
            .enumerate()
            .map(|(idx, ((k_chunk, d_chunk), dw_out))| EmitFusedChunk {
                base: idx * chunk_len,
                keys: k_chunk,
                dynamic: d_chunk,
                dyn_words_out: dw_out,
                job_outs: std::array::from_fn(|_| <&mut [u32]>::default()),
                sense_outs: std::array::from_fn(|_| <&mut [u32]>::default()),
            })
            .collect();

        let mut job_slices: [&mut [u32]; MAX_FAST_SHARDS] =
            std::array::from_fn(|_| <&mut [u32]>::default());
        let mut sense_slices: [&mut [u32]; MAX_FAST_SHARDS] =
            std::array::from_fn(|_| <&mut [u32]>::default());
        {
            let mut active_cursor = 0_usize;
            for bucket in self.buckets.iter_mut().flatten() {
                for shard in bucket.shards.dense.iter_mut().flatten() {
                    if active_cursor < active_len {
                        job_slices[active_cursor] = shard.staged.as_mut_slice();
                        if shard.sense_jobs_staged.len() >= SENSE_JOBS_HEADER {
                            sense_slices[active_cursor] =
                                &mut shard.sense_jobs_staged[SENSE_JOBS_HEADER..];
                        }
                        active_cursor += 1;
                    }
                }
            }
        }
        for s in 0..active_len {
            if shard_totals[s] == 0 {
                continue;
            }
            let mut rem_jobs = std::mem::take(&mut job_slices[s]);
            let mut rem_sense = std::mem::take(&mut sense_slices[s]);
            for t in 0..actual_chunks {
                let c = chunk_counts[t][s];
                let Some((jh, jt)) = rem_jobs.split_at_mut_checked(c * JOB_WORDS) else {
                    return Err(CoreError::LayoutMismatch {
                        buffer: "metal jobs",
                        detail: format!("shard {s} job staging slice underrun for chunk {t}"),
                    });
                };
                rem_jobs = jt;
                emit_tasks[t].job_outs[s] = jh;

                let Some((sh, st)) = rem_sense.split_at_mut_checked(c * SENSE_JOB_WORDS) else {
                    return Err(CoreError::LayoutMismatch {
                        buffer: "metal shard sense jobs",
                        detail: format!("shard {s} sense staging slice underrun for chunk {t}"),
                    });
                };
                rem_sense = st;
                emit_tasks[t].sense_outs[s] = sh;
            }
        }

        pool::parallel_tasks(
            workers,
            "metal fused emit stage",
            &mut emit_tasks,
            |_, task| {
                let mut job_cursors = [0_usize; MAX_FAST_SHARDS];
                let mut sense_cursors = [0_usize; MAX_FAST_SHARDS];
                for (local_i, ((key, org), dyn_out)) in task
                    .keys
                    .iter()
                    .zip(task.dynamic.iter())
                    .zip(task.dyn_words_out.as_chunks_mut::<FUSED_DYNAMIC_WORDS>().0)
                    .enumerate()
                {
                    pack_dynamic_into(
                        org.position,
                        org.velocity,
                        org.energy,
                        org.age_seconds,
                        org.energy_change_per_second,
                        dyn_out,
                    );
                    let slot = key.slot;
                    let topology = slot.topology() as usize;
                    let Some(info) = topo_info[topology] else {
                        continue;
                    };
                    let (shard_idx_u64, local_u64) = info.slots_div.div_rem(slot.slot());
                    let shard_idx = shard_idx_u64 as usize;
                    let offset_u64 = local_u64 * info.stride;
                    let s = shard_map[topology][shard_idx] as usize;
                    let jpos = job_cursors[s];
                    job_cursors[s] = jpos + JOB_WORDS;
                    let spos = sense_cursors[s];
                    sense_cursors[s] = spos + SENSE_JOB_WORDS;
                    let jout = &mut task.job_outs[s][jpos..jpos + JOB_WORDS];
                    let sout = &mut task.sense_outs[s][spos..spos + SENSE_JOB_WORDS];
                    #[expect(
                        clippy::cast_possible_truncation,
                        reason = "keys.len(), offset_u64, and local_u64 <= u32::MAX verified in Pass A"
                    )]
                    let row_word = (task.base + local_i) as u32;
                    #[expect(
                        clippy::cast_possible_truncation,
                        reason = "offset_u64 <= u32::MAX verified in Pass A"
                    )]
                    let offset_word = offset_u64 as u32;
                    #[expect(
                        clippy::cast_possible_truncation,
                        reason = "local_u64 <= u32::MAX verified in Pass A"
                    )]
                    let local_word = local_u64 as u32;
                    jout[0] = row_word;
                    jout[1] = offset_word;
                    jout[2] = info.shape_word;
                    sout[0] = row_word;
                    sout[1] = local_word;
                }
            },
        )?;

        // Upload `sense_params`, `dims` (if changed), and all disjoint dynamic +
        // per-shard job buffers concurrently across workers so GPU CB submission
        // begins immediately on the overlap thread.
        let dims_words = [
            u32::try_from(SENSOR_WIDTH).map_err(|_| CoreError::Overflow {
                quantity: "metal controller input width",
            })?,
            u32::try_from(output_width).map_err(|_| CoreError::Overflow {
                quantity: "metal controller output width",
            })?,
        ];
        if self.cached_dims != Some(dims_words)
            && let Some(dims) = self.dims.as_ref().map(Owned::buffer)
        {
            self.controllers.owner.write_slice(dims, 0, &dims_words)?;
            self.cached_dims = Some(dims_words);
        }
        let (dyn_buf, field_bufs) = {
            let Some(fused) = self.fused_sensors.as_mut() else {
                return Ok(None);
            };
            fused.write_sense_params(geom, &field.scales, keys.len())?;
            let Some(h) = fused.dispatch_handles() else {
                return Ok(None);
            };
            let field_bufs = if self.preuploaded_field_geom != Some(geom) {
                Some((h.field_energy, h.field_moments))
            } else {
                None
            };
            (h.dynamic, field_bufs)
        };
        let owner = self.controllers.owner.clone();
        let extra_field = if field_bufs.is_some() {
            1 + sensors_fused::FUSED_MOMENT_BANDS
        } else {
            0
        };
        let mut uploads: Vec<owner::HostWrite<'_>> =
            Vec::with_capacity(1 + extra_field + self.touched.len() * 2);
        // Place the largest copy (`dynamic`, 22.4 MB at 400k) first so Thread 0
        // begins it immediately while workers drain the 17 smaller field buffers
        // and per-shard job buffers in the exact same single parallel wave.
        uploads.push(owner::HostWrite::U32 {
            buffer: dyn_buf,
            data: &self.fused_dynamic_words[..need_dyn_words],
        });
        if let Some((field_energy, field_moments)) = field_bufs {
            sensors_fused::push_field_writes_for_buffers(
                field_energy,
                &field_moments,
                cells,
                field.field_f32,
                &mut uploads,
            )?;
        }
        for &(topology, key) in &self.touched {
            if let Some(shard) = self
                .buckets
                .get(topology)
                .and_then(Option::as_ref)
                .and_then(|bucket| bucket.shards.get(key))
            {
                if let Some(words) = shard.jobs.as_ref() {
                    uploads.push(owner::HostWrite::U32 {
                        buffer: words.buffer(),
                        data: &shard.staged,
                    });
                }
                if let Some(swords) = shard.sense_jobs.as_ref() {
                    uploads.push(owner::HostWrite::U32 {
                        buffer: swords.buffer(),
                        data: &shard.sense_jobs_staged,
                    });
                }
            }
        }
        owner.write_disjoint_batch(&uploads, workers)?;
        if field_bufs.is_some() {
            self.preuploaded_field_geom = Some(geom);
        }

        outputs.prepare(keys.len(), output_width)?;
        self.staged_fused = Some(StagedFusedBatch {
            geom,
            jobs_len: keys.len(),
            count: keys.len(),
            output_width,
            all_dispatched: true,
            dynamic_and_jobs_uploaded: true,
        });
        Ok(Some(true))
    }

    /// Key-based fused V1 staging: serves steady-state ticks via
    /// [`Self::try_stage_fused_keys_steady_fast`] without materializing a
    /// `SensedControllerJob` buffer, falling back cleanly to
    /// [`Self::stage_fused_sensed_v1_inner`] on tick 1, growth, or tight budgets.
    fn stage_fused_sensed_keys_v1_inner<'a>(
        &mut self,
        field: &FusedSensorField<'_>,
        keys: &[SensedControllerKey],
        dynamic: &[SensedOrganismDynamic],
        outputs: &mut FlatOutputs,
        resolve_job: &(dyn Fn(usize) -> Result<SensedControllerJob<'a>, CoreError> + Sync),
    ) -> Result<bool, CoreError> {
        self.staged_fused = None;
        self.staged_flat = None;
        self.last_fused_chem_ready = None;
        if let Some(staged) =
            self.try_stage_fused_keys_steady_fast(field, keys, dynamic, outputs, resolve_job)?
        {
            return Ok(staged);
        }
        // Cold start / shard growth / budget admission: materialize full jobs
        // once and reuse the canonical budget-checked staging path.
        let mut jobs = Vec::new();
        if !keys.is_empty() {
            let first = resolve_job(0)?;
            jobs.try_reserve_exact(keys.len())
                .map_err(|_| CoreError::AllocationFailed {
                    buffer: "metal cold fused controller jobs",
                    bytes: bytes_for::<SensedControllerJob<'_>>(keys.len()),
                })?;
            jobs.resize(keys.len(), first);
            if keys.len() > 1 {
                let workers = self.staging_workers.max(1);
                pool::try_parallel_chunks_mut(
                    workers,
                    "metal resolve cold fused jobs",
                    &mut jobs[1..],
                    1024,
                    |offset, chunk| {
                        for (i, slot) in chunk.iter_mut().enumerate() {
                            *slot = resolve_job(1 + offset + i)?;
                        }
                        Ok(())
                    },
                )?;
            }
        }
        self.stage_fused_sensed_v1_inner(field, &jobs, dynamic, outputs)
    }

    /// Execute the single-command-buffer fused Phase-3 sensor + Phase-4
    /// controller pipeline on the off-CPU overlap thread (zero CPU worker pool
    /// calls) and read back raw outputs, exact F64 motion accelerations, and
    /// per-row sensor/controller validity flags.
    #[expect(
        clippy::too_many_lines,
        reason = "single-command-buffer chaining of transpose, pyramid, fused sensors, and controllers"
    )]
    fn finish_staged_fused_sensed_v1_inner(
        &mut self,
        field: &FusedSensorField<'_>,
        jobs_len: usize,
        dynamic: &[SensedOrganismDynamic],
        outputs: &mut FlatOutputs,
        accel_out: &mut [[f64; 2]],
        sensor_valid_out: &mut [u8],
    ) -> Result<(), CoreError> {
        let staged = self
            .staged_fused
            .take()
            .ok_or_else(|| CoreError::StateConflict {
                operation: "finish staged fused sensed controller batch",
                detail: "no staged fused sensed batch pending".to_owned(),
            })?;
        if jobs_len != staged.jobs_len
            || dynamic.len() != staged.jobs_len
            || accel_out.len() != staged.jobs_len
            || sensor_valid_out.len() != staged.jobs_len
        {
            return Err(CoreError::StateConflict {
                operation: "finish staged fused sensed controller batch",
                detail: format!(
                    "batch length mismatch: staged {}, got jobs {}, dyn {}, accel {}, valid {}",
                    staged.jobs_len,
                    jobs_len,
                    dynamic.len(),
                    accel_out.len(),
                    sensor_valid_out.len()
                ),
            });
        }
        if staged.count == 0 {
            accel_out.fill([0.0, 0.0]);
            sensor_valid_out.fill(0);
            return Ok(());
        }
        let expected_outputs =
            jobs_len
                .checked_mul(staged.output_width)
                .ok_or(CoreError::Overflow {
                    quantity: "flat controller outputs",
                })?;
        if outputs.output_width != staged.output_width
            || outputs.values.len() != expected_outputs
            || outputs.valid.len() != jobs_len
        {
            return Err(CoreError::StateConflict {
                operation: "finish staged fused sensed controller batch",
                detail: "outputs buffer shape changed between stage and finish".to_owned(),
            });
        }

        let count = staged.count;
        let owner = self.controllers.owner.clone();
        let preuploaded = self.preuploaded_field_geom.take() == Some(staged.geom);

        if staged.dynamic_and_jobs_uploaded {
            if !preuploaded {
                let Some(fused) = self.fused_sensors.as_ref() else {
                    return Err(CoreError::StateConflict {
                        operation: "finish staged fused sensed controller batch",
                        detail: "fused sensor pipeline missing".to_owned(),
                    });
                };
                if !fused.preupload_field(staged.geom, field.field_f32)? {
                    return Err(CoreError::StateConflict {
                        operation: "finish staged fused sensed controller batch",
                        detail: "fused sensor field buffers not prepared".to_owned(),
                    });
                }
            }
        } else {
            // 0. Pack per-tick dynamic organism fields sequentially on the off-CPU
            //    overlap thread (concurrent with CPU Phases 5-6, zero worker-pool
            //    barrier).
            let need_dyn_words = count * FUSED_DYNAMIC_WORDS;
            let dyn_out = &mut self.fused_dynamic_words[..need_dyn_words];
            if staged.all_dispatched && count == jobs_len {
                for (org, out) in dynamic
                    .iter()
                    .zip(dyn_out.as_chunks_mut::<FUSED_DYNAMIC_WORDS>().0)
                {
                    pack_dynamic_into(
                        org.position,
                        org.velocity,
                        org.energy,
                        org.age_seconds,
                        org.energy_change_per_second,
                        out,
                    );
                }
            } else {
                for (row, &orig_idx) in self.dispatched.iter().enumerate() {
                    let org = &dynamic[orig_idx];
                    let base = row * FUSED_DYNAMIC_WORDS;
                    pack_dynamic_into(
                        org.position,
                        org.velocity,
                        org.energy,
                        org.age_seconds,
                        org.energy_change_per_second,
                        &mut dyn_out[base..base + FUSED_DYNAMIC_WORDS],
                    );
                }
            }

            // 1. Upload field (unless already copied by `preupload_fused_field_v1`),
            //    dynamic words, sense_params, per-shard sense_jobs + controller
            //    jobs, and dims uniform (sequential on off-CPU thread).
            {
                let Some(fused) = self.fused_sensors.as_mut() else {
                    return Err(CoreError::StateConflict {
                        operation: "finish staged fused sensed controller batch",
                        detail: "fused sensor pipeline missing".to_owned(),
                    });
                };
                if preuploaded {
                    fused.upload_dynamic_and_params(
                        staged.geom,
                        &field.scales,
                        &self.fused_dynamic_words[..count * FUSED_DYNAMIC_WORDS],
                        count,
                    )?;
                } else {
                    fused.upload_inputs(
                        staged.geom,
                        &field.scales,
                        field.field_f32,
                        &self.fused_dynamic_words[..count * FUSED_DYNAMIC_WORDS],
                        count,
                    )?;
                }
            }
            for &(topology, key) in &self.touched {
                if let Some(shard) = self
                    .buckets
                    .get(topology)
                    .and_then(Option::as_ref)
                    .and_then(|bucket| bucket.shards.get(key))
                {
                    if let Some(words) = shard.jobs.as_ref() {
                        owner.write_slice(words.buffer(), 0, &shard.staged)?;
                    }
                    if let Some(swords) = shard.sense_jobs.as_ref() {
                        owner.write_slice(swords.buffer(), 0, &shard.sense_jobs_staged)?;
                    }
                }
            }
            let Some(dims) = self.dims.as_ref().map(Owned::buffer) else {
                return Err(CoreError::StateConflict {
                    operation: "finish staged fused sensed controller batch",
                    detail: "controller IO buffers missing".to_owned(),
                });
            };
            let dims_words = [
                u32::try_from(SENSOR_WIDTH).map_err(|_| CoreError::Overflow {
                    quantity: "metal controller input width",
                })?,
                u32::try_from(staged.output_width).map_err(|_| CoreError::Overflow {
                    quantity: "metal controller output width",
                })?,
            ];
            if self.cached_dims != Some(dims_words) {
                owner.write_slice(dims, 0, &dims_words)?;
                self.cached_dims = Some(dims_words);
            }
        }
        let (Some(inputs), Some(raw), Some(faults), Some(dims)) = (
            self.inputs.as_ref().map(Owned::buffer),
            self.raw.as_ref().map(Owned::buffer),
            self.faults.as_ref().map(Owned::buffer),
            self.dims.as_ref().map(Owned::buffer),
        ) else {
            return Err(CoreError::StateConflict {
                operation: "finish staged fused sensed controller batch",
                detail: "controller IO buffers missing".to_owned(),
            });
        };

        // 2. Chain ALL Phase-3 sensor stages + ALL Phase-4 controller shards
        //    into ONE Metal command buffer!
        let receipt = {
            let Some(fused) = self.fused_sensors.as_ref() else {
                return Err(CoreError::StateConflict {
                    operation: "finish staged fused sensed controller batch",
                    detail: "fused sensor pipeline missing".to_owned(),
                });
            };
            let Some(h) = fused.dispatch_handles() else {
                return Err(CoreError::StateConflict {
                    operation: "finish staged fused sensed controller batch",
                    detail: "fused sensor buffers missing".to_owned(),
                });
            };
            let touched_len = self.touched.len();
            let total_dispatches = 3 + h.next_params.len() + 3 * touched_len;
            let mut bindings_storage: Vec<Vec<Binding>> = Vec::with_capacity(total_dispatches);
            let mut grids: Vec<(&Pipeline, Grid)> = Vec::with_capacity(total_dispatches);

            // Stage 1: Transpose moments plane-major -> coalesced AoS-32.
            bindings_storage.push(h.transpose_bindings());
            grids.push((
                h.transpose,
                Grid::linear(h.transpose_params.1, FUSED_BLOCK_THREADS),
            ));

            // Stage 2: Coarse AoS-32 sensor pyramid levels `1..=L`.
            if let Some((first_p, first_cells)) = h.first_params {
                bindings_storage.push(vec![
                    h.field_energy.reads(),
                    h.moments_aos.reads(),
                    first_p.reads(),
                    h.pyr_energy.writes(),
                    h.pyr_moments.writes(),
                ]);
                grids.push((
                    h.pyramid_first,
                    Grid::linear(first_cells.div_ceil(FUSED_SIMD_WARPS), FUSED_SIMD_THREADS),
                ));
            }
            for &(next_p, next_cells) in &h.next_params {
                bindings_storage.push(vec![
                    next_p.reads(),
                    h.pyr_energy.writes(),
                    h.pyr_moments.writes(),
                ]);
                grids.push((
                    h.pyramid_next,
                    Grid::linear(next_cells.div_ceil(FUSED_SIMD_WARPS), FUSED_SIMD_THREADS),
                ));
            }

            // Collect touched shard metadata once for Stages 3, 4, and Phase 4.
            struct TouchedShardHandles<'a> {
                pipeline: &'a Pipeline,
                threads: usize,
                shard_count: usize,
                parameters: Binding,
                jobs: Buffer<u32>,
                traits: Buffer<u32>,
                sense_jobs: Buffer<u32>,
            }
            let mut shard_handles = Vec::with_capacity(touched_len);
            for &(topology, key) in &self.touched {
                let bucket = self.buckets.get(topology).and_then(Option::as_ref);
                let shard = bucket.and_then(|b| b.shards.get(key));
                let Some((dtype, threads, parameters, jobs_buf, traits_buf, sense_jobs_buf, sc)) =
                    bucket.zip(shard).and_then(|(bucket, shard)| {
                        Some((
                            bucket.dtype,
                            forward_threads(bucket.widest_hidden),
                            shard.parameters.reads(),
                            shard.jobs.as_ref()?.buffer(),
                            shard.traits.as_ref()?.buffer(),
                            shard.sense_jobs.as_ref()?.buffer(),
                            shard.staged.len() / JOB_WORDS,
                        ))
                    })
                else {
                    return Err(CoreError::StateConflict {
                        operation: "finish staged fused sensed controller batch",
                        detail: format!("shard {key} of member {topology} missing fused buffers"),
                    });
                };
                let pipeline = match dtype {
                    WeightDtype::F32 => &self.controllers.forward,
                    WeightDtype::F16 => &self.controllers.forward_half,
                };
                shard_handles.push(TouchedShardHandles {
                    pipeline,
                    threads,
                    shard_count: sc,
                    parameters,
                    jobs: jobs_buf,
                    traits: traits_buf,
                    sense_jobs: sense_jobs_buf,
                });
            }

            // Stage 3: `sensor_prep_energy` per touched shard.
            for sh in &shard_handles {
                bindings_storage.push(vec![
                    h.field_energy.reads(),
                    h.pyr_energy.reads(),
                    h.sense_params.reads(),
                    h.dynamic.reads(),
                    sh.traits.reads(),
                    sh.sense_jobs.reads(),
                    h.prep.writes(),
                    inputs.writes(),
                ]);
                grids.push((
                    h.prep_energy,
                    Grid::linear(
                        sh.shard_count.div_ceil(FUSED_BLOCK_THREADS),
                        FUSED_BLOCK_THREADS,
                    ),
                ));
            }

            // Stage 4: `sensor_moments` per touched shard (writes `inputs` + `prod_xy`).
            for sh in &shard_handles {
                bindings_storage.push(vec![
                    h.moments_aos.reads(),
                    h.pyr_moments.reads(),
                    h.sense_params.reads(),
                    h.prep.reads(),
                    sh.traits.reads(),
                    inputs.writes(),
                    h.prod_xy.writes(),
                    h.sensor_faults.writes(),
                    sh.sense_jobs.reads(),
                ]);
                grids.push((h.moments, Grid::linear(sh.shard_count, FUSED_MOMENTS)));
            }

            // Stage 5: `sensor_reduce_accel` (2 threads/org exact left-to-right F64 reduction).
            let reduce_threads = count.checked_mul(2).ok_or(CoreError::Overflow {
                quantity: "metal fused sensor reduction threads",
            })?;
            bindings_storage.push(vec![
                h.sense_params.reads(),
                h.prep.reads(),
                h.prod_xy.reads(),
                h.sensor_faults.reads(),
                h.accel.writes(),
            ]);
            grids.push((
                h.reduce_accel,
                Grid::linear(
                    reduce_threads.div_ceil(FUSED_BLOCK_THREADS),
                    FUSED_BLOCK_THREADS,
                ),
            ));

            // Phase 4: `controller_forward` / `controller_forward_half` per touched
            // shard reading `inputs` directly on GPU with ZERO host round-trip!
            for sh in &shard_handles {
                bindings_storage.push(vec![
                    sh.parameters,
                    inputs.reads(),
                    sh.jobs.reads(),
                    raw.writes(),
                    faults.writes(),
                    dims.reads(),
                ]);
                grids.push((sh.pipeline, Grid::linear(sh.shard_count, sh.threads)));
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
            owner.submit_batch(&kernels)?
        };
        self.last_command = Some((receipt.kernels, receipt.device_seconds));

        // 3. Read back controller outputs, controller flags, motion accels, and
        //    sensor faults.
        if self.fused_fault_words.len() < count {
            let extra = count - self.fused_fault_words.len();
            reserve(
                &mut self.fused_fault_words,
                extra,
                "metal fused sensor faults",
            )?;
            self.fused_fault_words.resize(count, 0);
        }
        let need_accel_words = count * 4;
        if self.fused_accel_words.len() < need_accel_words {
            let extra = need_accel_words - self.fused_accel_words.len();
            reserve(
                &mut self.fused_accel_words,
                extra,
                "metal fused accel words",
            )?;
            self.fused_accel_words.resize(need_accel_words, 0);
        }
        if staged.all_dispatched && count == jobs_len {
            self.read_back_results(count, staged.output_width, Some(&mut outputs.values))?;
            let Some(fused) = self.fused_sensors.as_ref() else {
                return Err(CoreError::StateConflict {
                    operation: "finish staged fused sensed controller batch",
                    detail: "fused sensor pipeline missing".to_owned(),
                });
            };
            fused.read_accel_and_faults(
                count,
                &mut self.fused_accel_words,
                accel_out,
                &mut self.fused_fault_words[..count],
            )?;
            for ((s_valid, c_valid), (&s_fault, &c_flag)) in sensor_valid_out[..count]
                .iter_mut()
                .zip(outputs.valid[..count].iter_mut())
                .zip(
                    self.fused_fault_words[..count]
                        .iter()
                        .zip(&self.flags[..count]),
                )
            {
                let s_ok = s_fault == 0;
                *s_valid = u8::from(s_ok);
                *c_valid = u8::from(s_ok && c_flag == 0);
            }
            self.last_fused_chem_ready = Some(count);
        } else {
            self.last_fused_chem_ready = None;
            self.read_back_results(count, staged.output_width, None)?;
            let Some(fused) = self.fused_sensors.as_ref() else {
                return Err(CoreError::StateConflict {
                    operation: "finish staged fused sensed controller batch",
                    detail: "fused sensor pipeline missing".to_owned(),
                });
            };
            fused.read_raw_accel_and_faults(
                count,
                &mut self.fused_accel_words[..need_accel_words],
                &mut self.fused_fault_words[..count],
            )?;
            sensor_valid_out.fill(0);
            accel_out.fill([0.0, 0.0]);
            for (row, &orig_idx) in self.dispatched.iter().enumerate() {
                let s_ok = self.fused_fault_words[row] == 0;
                sensor_valid_out[orig_idx] = u8::from(s_ok);
                if s_ok {
                    let ab = row * 4;
                    let ax = u64::from(self.fused_accel_words[ab])
                        | (u64::from(self.fused_accel_words[ab + 1]) << 32);
                    let ay = u64::from(self.fused_accel_words[ab + 2])
                        | (u64::from(self.fused_accel_words[ab + 3]) << 32);
                    accel_out[orig_idx] = [f64::from_bits(ax), f64::from_bits(ay)];
                    if self.flags[row] == 0 {
                        let src = row * staged.output_width;
                        let dst = orig_idx * staged.output_width;
                        outputs.values[dst..dst + staged.output_width]
                            .copy_from_slice(&self.values[src..src + staged.output_width]);
                        outputs.valid[orig_idx] = 1;
                    }
                }
            }
        }
        Ok(())
    }

    fn run_fused_chemistry_dots_v1_inner(
        &mut self,
        cells_words: &[u32],
        dots_out_words: &mut [u32],
    ) -> Result<bool, CoreError> {
        self.last_command = None;
        let Some(row_count) = self.last_fused_chem_ready.take() else {
            return Ok(false);
        };
        let Some(fused) = self.fused_sensors.as_ref() else {
            return Ok(false);
        };
        let mut shards: Vec<(usize, Buffer<u32>, Buffer<u32>)> =
            Vec::with_capacity(self.touched.len());
        for &(topology, key) in &self.touched {
            let Some(shard) = self
                .buckets
                .get(topology)
                .and_then(Option::as_ref)
                .and_then(|b| b.shards.get(key))
            else {
                return Err(CoreError::StateConflict {
                    operation: "run fused chemistry dots",
                    detail: format!("touched shard ({topology}, {key}) missing"),
                });
            };
            let sc = shard.staged.len() / JOB_WORDS;
            if sc == 0 {
                continue;
            }
            let (Some(traits_buf), Some(sense_jobs_buf)) = (
                shard.traits.as_ref().map(Owned::buffer),
                shard.sense_jobs.as_ref().map(Owned::buffer),
            ) else {
                return Err(CoreError::StateConflict {
                    operation: "run fused chemistry dots",
                    detail: format!("shard ({topology}, {key}) missing fused trait/job buffers"),
                });
            };
            shards.push((sc, traits_buf, sense_jobs_buf));
        }
        let (kernels, device_seconds) =
            fused.run_chemistry_dots_shards(row_count, cells_words, &shards, dots_out_words)?;
        self.last_command = Some((kernels, device_seconds));
        Ok(true)
    }
}

impl ControllerBackend for MetalBackend {
    fn describe(&self) -> String {
        format!("metal ({})", self.controllers.device_name())
    }

    fn last_device_nanoseconds(&self) -> u64 {
        self.last_command
            .map_or(0, |(_, seconds)| owner::nanoseconds(seconds))
    }

    fn resident_bytes(&self) -> u64 {
        let shards = self
            .buckets
            .iter()
            .flatten()
            .flat_map(|bucket| bucket.shards.values())
            .map(|shard| {
                capacity_bytes(&shard.occupants)
                    .saturating_add(capacity_bytes(&shard.staged))
                    .saturating_add(capacity_bytes(&shard.trait_occupants))
                    .saturating_add(capacity_bytes(&shard.sense_jobs_staged))
                    .saturating_add(SHARD_HOST_BYTES)
            });
        total(
            shards.chain([
                self.controllers.owner.usage().bytes,
                capacity_bytes(&self.staged_inputs),
                capacity_bytes(&self.input_finite),
                capacity_bytes(&self.dispatched),
                capacity_bytes(&self.touched),
                capacity_bytes(&self.packed_f16),
                capacity_bytes(&self.values),
                capacity_bytes(&self.flags),
                capacity_bytes(&self.fused_dynamic_words),
                capacity_bytes(&self.fused_accel_words),
                capacity_bytes(&self.fused_fault_words),
                self.fused_sensors
                    .as_ref()
                    .map_or(0, FusedSensors::host_bytes),
            ]),
        )
    }

    fn forget(&mut self) {
        self.buckets.clear();
        self.touched.clear();
        self.packed_f16.clear();
        self.shard_count = 0;
        self.held = 0;
        self.uploads = 0;
        self.staged_flat = None;
        self.staged_fused = None;
        self.preuploaded_field_geom = None;
        self.last_fused_chem_ready = None;
    }

    fn release_slots(&mut self, slots: &[ArenaSlot]) {
        self.staged_flat = None;
        self.staged_fused = None;
        self.preuploaded_field_geom = None;
        self.last_fused_chem_ready = None;
        for &slot in slots {
            let Ok(topology) = usize::try_from(slot.topology()) else {
                continue;
            };
            let Some(bucket) = self.buckets.get_mut(topology).and_then(Option::as_mut) else {
                continue;
            };
            let Some(geometry) = bucket.geometry else {
                continue;
            };
            let at = geometry.locate(slot.slot());
            let Ok(local) = usize::try_from(at.slot_in_shard) else {
                continue;
            };
            let drop_shard = match bucket.shards.get_mut(at.shard) {
                Some(shard) => {
                    if let Some(occupant) = shard.occupants.get_mut(local)
                        && occupant.is_some_and(|(generation, _)| generation == slot.generation())
                    {
                        *occupant = None;
                        shard.live_count = shard.live_count.saturating_sub(1);
                    }
                    if let Some(t_occ) = shard.trait_occupants.get_mut(local)
                        && t_occ.is_some_and(|(generation, _)| generation == slot.generation())
                    {
                        *t_occ = None;
                    }
                    shard.live_count == 0
                }
                None => false,
            };
            if drop_shard && let Some(removed) = bucket.shards.remove(at.shard) {
                self.held = self.held.saturating_sub(removed.bytes);
                self.shard_count = self.shard_count.saturating_sub(1);
            }
        }
    }

    fn supports_flat_f32(&self) -> bool {
        true
    }

    fn supports_fused_sensed_v1(&self) -> bool {
        true
    }

    fn stage_fused_sensed_v1(
        &mut self,
        field: &FusedSensorField<'_>,
        jobs: &[SensedControllerJob<'_>],
        dynamic: &[SensedOrganismDynamic],
        outputs: &mut FlatOutputs,
    ) -> Result<bool, CoreError> {
        let result = self.stage_fused_sensed_v1_inner(field, jobs, dynamic, outputs);
        if !matches!(result, Ok(true)) {
            self.preuploaded_field_geom = None;
        }
        if result.is_err() {
            self.staged_fused = None;
            outputs.clear();
        }
        result
    }

    fn finish_staged_fused_sensed_v1(
        &mut self,
        field: &FusedSensorField<'_>,
        jobs: &[SensedControllerJob<'_>],
        dynamic: &[SensedOrganismDynamic],
        outputs: &mut FlatOutputs,
        accel_out: &mut [[f64; 2]],
        sensor_valid_out: &mut [u8],
    ) -> Result<(), CoreError> {
        let result = self.finish_staged_fused_sensed_v1_inner(
            field,
            jobs.len(),
            dynamic,
            outputs,
            accel_out,
            sensor_valid_out,
        );
        if result.is_err() {
            self.staged_fused = None;
            outputs.clear();
        }
        result
    }

    fn preupload_fused_field_v1(
        &mut self,
        field: &FusedSensorField<'_>,
    ) -> Result<bool, CoreError> {
        self.preuploaded_field_geom = None;
        self.last_fused_chem_ready = None;
        let geom = FusedFieldGeometry {
            grid_width: field.grid_width,
            grid_height: field.grid_height,
            world_width: field.world_width,
            world_height: field.world_height,
            levels: field.levels,
        };
        let Some(fused) = self.fused_sensors.as_ref() else {
            return Ok(false);
        };
        let uploaded = fused.preupload_field_on(geom, field.field_f32, 1)?;
        if uploaded {
            self.preuploaded_field_geom = Some(geom);
        }
        Ok(uploaded)
    }

    fn preupload_fused_field_with_cpu_v1(
        &mut self,
        field: &FusedSensorField<'_>,
        workers: usize,
        on_cpu: &mut dyn FnMut(usize) -> Result<(), CoreError>,
    ) -> Result<flife_neural::PreuploadOverlapOutcome, CoreError> {
        self.preuploaded_field_geom = None;
        self.last_fused_chem_ready = None;
        let geom = FusedFieldGeometry {
            grid_width: field.grid_width,
            grid_height: field.grid_height,
            world_width: field.world_width,
            world_height: field.world_height,
            levels: field.levels,
        };
        let Some(fused) = self.fused_sensors.as_ref() else {
            return Ok((Ok(false), on_cpu(workers.max(1))));
        };
        let cells = (field.grid_width as usize).saturating_mul(field.grid_height as usize);
        let max_copy_workers = if cells < 4_096 {
            1
        } else if cells > 512 * 512 {
            4.min(workers / 4).max(1)
        } else {
            2.min(workers / 4).max(1)
        };
        let (upload_res, cpu_res) = fused.preupload_field_overlapping(
            geom,
            field.field_f32,
            workers,
            max_copy_workers,
            on_cpu,
        )?;
        if matches!(upload_res, Ok(true)) {
            self.preuploaded_field_geom = Some(geom);
        }
        Ok((upload_res, cpu_res))
    }

    fn stage_fused_sensed_keys_v1<'a>(
        &mut self,
        field: &FusedSensorField<'_>,
        keys: &[SensedControllerKey],
        dynamic: &[SensedOrganismDynamic],
        outputs: &mut FlatOutputs,
        resolve_job: &(dyn Fn(usize) -> Result<SensedControllerJob<'a>, CoreError> + Sync),
    ) -> Result<bool, CoreError> {
        let result =
            self.stage_fused_sensed_keys_v1_inner(field, keys, dynamic, outputs, resolve_job);
        if !matches!(result, Ok(true)) {
            self.preuploaded_field_geom = None;
        }
        if result.is_err() {
            self.staged_fused = None;
            outputs.clear();
        }
        result
    }

    fn finish_staged_fused_sensed_keys_v1(
        &mut self,
        field: &FusedSensorField<'_>,
        dynamic: &[SensedOrganismDynamic],
        outputs: &mut FlatOutputs,
        accel_out: &mut [[f64; 2]],
        sensor_valid_out: &mut [u8],
    ) -> Result<(), CoreError> {
        let result = self.finish_staged_fused_sensed_v1_inner(
            field,
            dynamic.len(),
            dynamic,
            outputs,
            accel_out,
            sensor_valid_out,
        );
        if result.is_err() {
            self.staged_fused = None;
            self.last_fused_chem_ready = None;
            outputs.clear();
        }
        result
    }

    fn supports_fused_chemistry_dots_v1(&self) -> bool {
        true
    }

    fn run_fused_chemistry_dots_v1(
        &mut self,
        cells_words: &[u32],
        dots_out_words: &mut [u32],
    ) -> Result<bool, CoreError> {
        let result = self.run_fused_chemistry_dots_v1_inner(cells_words, dots_out_words);
        if result.is_err() {
            self.last_fused_chem_ready = None;
        }
        result
    }

    fn prefers_cpu_overlap(&self) -> bool {
        true
    }

    fn overlaps_staged_finish(&self) -> bool {
        true
    }

    fn stage_flat_f32(
        &mut self,
        jobs: &[FlatControllerJob<'_>],
        input_width: usize,
        inputs_f32: &[f32],
        inputs_finite: &[u8],
        outputs: &mut FlatOutputs,
    ) -> Result<bool, CoreError> {
        let result =
            self.stage_flat_f32_inner(jobs, input_width, inputs_f32, inputs_finite, outputs);
        if result.is_err() {
            self.staged_flat = None;
            outputs.clear();
        }
        result.map(|()| true)
    }

    fn finish_staged_flat_f32(
        &mut self,
        jobs: &[FlatControllerJob<'_>],
        input_width: usize,
        inputs_f32: &[f32],
        outputs: &mut FlatOutputs,
    ) -> Result<(), CoreError> {
        let result = self.finish_staged_flat_f32_inner(jobs, input_width, inputs_f32, outputs);
        if result.is_err() {
            self.staged_flat = None;
            outputs.clear();
        }
        result
    }

    fn submit_staged_flat_f32(
        &mut self,
        jobs: &[FlatControllerJob<'_>],
        input_width: usize,
        inputs_f32: &[f32],
    ) -> Result<bool, CoreError> {
        let result = self.submit_staged_flat_f32_inner(jobs, input_width, inputs_f32);
        if result.is_err() {
            self.staged_flat = None;
        }
        result.map(|()| true)
    }

    fn collect_staged_flat_f32(
        &mut self,
        jobs: &[FlatControllerJob<'_>],
        input_width: usize,
        outputs: &mut FlatOutputs,
    ) -> Result<(), CoreError> {
        let result = self.collect_staged_flat_f32_inner(jobs, input_width, outputs);
        if result.is_err() {
            self.staged_flat = None;
            outputs.clear();
        }
        result
    }

    fn evaluate_flat_f32(
        &mut self,
        jobs: &[FlatControllerJob<'_>],
        input_width: usize,
        inputs_f32: &[f32],
        inputs_finite: &[u8],
        outputs: &mut FlatOutputs,
    ) -> Result<(), CoreError> {
        let result =
            self.evaluate_flat_f32_inner(jobs, input_width, inputs_f32, inputs_finite, outputs);
        if result.is_err() {
            outputs.clear();
        }
        result
    }

    fn evaluate(
        &mut self,
        jobs: &[ControllerJob<'_>],
        outputs: &mut Vec<Option<RawOutputs>>,
    ) -> Result<(), CoreError> {
        let result = self.evaluate_inner(jobs, outputs);
        if result.is_err() {
            outputs.clear();
        }
        result
    }
}

/// Which controller evaluator a run uses. No result depends on the choice;
/// it decides only where the arithmetic runs.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum ControllerChoice {
    /// The CPU reference alone.
    Cpu,
    /// FrankenTorch's serial population kernel on the world's CPU workers
    /// ([`CpuBackend`], FL-025), on any host. Bit-identical to the
    /// reference, and it defers nothing the reference evaluates.
    Torch,
    /// The Metal backend; refused on a host without a Metal device.
    Metal,
    /// Metal where this host has a Metal device and the world runs on at
    /// most [`AUTO_METAL_MAX_WORKERS`] CPU workers; otherwise
    /// [`ControllerChoice::Torch`] on at most [`AUTO_TORCH_MAX_WORKERS`] where
    /// [`TORCH_AT_SCALE`] ([`AUTO_TORCH_MAX_WORKERS_ELSEWHERE`] on other
    /// hosts), or, where [`TORCH_AT_SCALE`], for a world of at least
    /// [`AUTO_TORCH_MIN_ORGANISMS`]; otherwise the CPU reference.
    #[default]
    Auto,
}

/// The most CPU workers at which [`ControllerChoice::Auto`] takes Metal.
/// Measured on an Apple M5 Ultra with AoSoA F16 + minimax `[7/8]` `tanh`
/// (`6980c2f`, `7c69013`) and Phase 5–6 CPU↔GPU overlap (`99962d9`,
/// `tick_throughput`, bit-exact digests across all 11 workloads, 2026-11-26):
/// Metal beats both scalar CPU and [`ControllerChoice::Torch`] across 1–16
/// workers on every measured preset — at 16 workers:
/// `reference-small-world` (4k): `214.94 vs 187.72 t/s` (`1.15×`),
/// `morphogenesis-tissue-v2` (3.9k): `67.82 vs 51.65` (`1.31×`),
/// `supercolony-v2` (12k): `50.97 vs 39.16` (`1.30×`),
/// `interactive-world` (25k): `77.69 vs 43.97` (`1.77×`),
/// `confluent-world` (11.9k): `45.73 vs 39.32` (`1.16×`),
/// `desktop-world` (100k): `21.81 vs 15.58` (`1.40×`),
/// `desktop-multirate-4t` (100k, K=4): `17.78 vs 17.02` (`1.04×`);
/// and at 8 workers: `interactive` `73.48 vs 44.61` (`1.65×`),
/// `desktop` `12.90 vs 10.16` (`1.27×`). Note: measured on a shared host
/// (indicative under load rather than a quiet-host <=5% CV gate), with
/// `AUTO_METAL_MAX_WORKERS = 16` matching the default `AUTO_WORKER_CEILING`.
pub const AUTO_METAL_MAX_WORKERS: usize = 16;

/// The most CPU workers at which [`ControllerChoice::Auto`] takes
/// FrankenTorch's CPU route where it does not take Metal (FL-025), on a host
/// where [`TORCH_AT_SCALE`]; other hosts use
/// [`AUTO_TORCH_MAX_WORKERS_ELSEWHERE`]. With
/// `ControllerBackend::evaluate_flat_f32` and the persistent private worker
/// pool, measured on an Apple M5 Ultra (`phase_profile`, bit-exact digests,
/// 2026-11-23), `Torch` beats the scalar CPU reference across 8, 12 and 16
/// workers on every measured workload — Bundle A: `28.87 / 25.17 / 23.76 ms/t`
/// vs `cpu 35.92 / 28.79 / 27.15 ms/t` (1.24x / 1.14x / 1.14x); Bundle B:
/// `31.73 / 27.74 / 27.49 ms/t` vs `cpu 44.91 / 35.53 / 33.03 ms/t` (1.42x /
/// 1.28x / 1.20x); Confluent 65k: `152.42 / 132.64 / 120.51 ms/t` vs
/// `cpu 181.82 / 147.12 / 140.03 ms/t` (1.19x / 1.11x / 1.16x) — as well as
/// 1–4 workers on both macOS (1.62x / 1.26x) and Linux x86-64 (1.41x / 1.11x).
pub const AUTO_TORCH_MAX_WORKERS: usize = 64;

/// [`AUTO_TORCH_MAX_WORKERS`] on a host where [`TORCH_AT_SCALE`] does not
/// hold: there FrankenTorch's CPU route measured faster than the reference
/// only at one and four workers (Linux x86-64, 2026-11-10: 1.41x and 1.11x,
/// and 0.91x at eight). Measured again on Linux x86-64 at `f938485`
/// (2026-11-26, `tick_throughput W 16 8 32`, founding worlds, the same
/// digests): on an AMD Threadripper PRO 5975WX at 16 workers, 0.86x and
/// 0.84x on the Desktop ecology preset (100,000 organisms; no block faster,
/// every cv at most 2.9%) and 0.93x on the Interactive preset (25,000; no
/// block faster, cv 3.6% and 5.2%), and 1.04x on the reference preset on 8
/// workers; on an AMD EPYC 7282 at 16 workers, 1.09x on the Interactive and
/// 1.05x on the reference preset. Those last three each had a cv above 5%,
/// so none is admissibly faster.
pub const AUTO_TORCH_MAX_WORKERS_ELSEWHERE: usize = 4;

/// The fewest organisms at which [`ControllerChoice::Auto`] takes
/// FrankenTorch's CPU route on any number of CPU workers where it does not
/// take Metal, on a host where [`TORCH_AT_SCALE`]. There the controllers
/// are most of the tick.
///
/// Measured on sixteen workers with `tick_throughput`, 2026-11-15:
/// - Ticks 32 to 160 of a founding world with every founder alive, each
///   16-tick block against the reference in the same process, the same
///   digests, two invocations each.
/// - On an M5 Ultra: 1.030x and 1.022x at 25,000 (the Interactive preset)
///   and 1.152x and 1.092x at 100,000 (the Desktop ecology preset), with at
///   least 7 of 8 blocks faster in each and every cv at most 2.4%.
/// - On Linux x86-64 (an AMD Threadripper PRO 5975WX): 0.76x and 0.88x at
///   25,000 and 0.80x and 0.80x at 100,000, with no block faster and every
///   cv at most 1.9%. So the floor holds only where it was measured faster.
pub const AUTO_TORCH_MIN_ORGANISMS: usize = 25_000;

/// Whether [`AUTO_TORCH_MIN_ORGANISMS`] and [`AUTO_TORCH_MAX_WORKERS`] apply
/// on this build's host: on Apple silicon under macOS, where FrankenTorch's
/// CPU route measured faster than the reference at scale on any number of
/// workers, and on up to 16 workers for smaller worlds. Its kernel is a CPU
/// kernel, so this is the CPU's property, not the Metal device's. On Linux
/// x86-64 it measured slower at scale on 16 workers, and other hosts are
/// unmeasured; they take [`AUTO_TORCH_MAX_WORKERS_ELSEWHERE`].
pub const TORCH_AT_SCALE: bool = cfg!(all(target_os = "macos", target_arch = "aarch64"));

impl ControllerChoice {
    /// What [`ControllerChoice::Auto`] is for a world of `organisms` on
    /// `cpu_workers` threads on this build's kind of host ([`TORCH_AT_SCALE`]),
    /// with or without a Metal device: [`ControllerChoice::auto_on`].
    #[must_use]
    pub const fn auto_for(cpu_workers: usize, metal_device: bool, organisms: usize) -> Self {
        Self::auto_on(cpu_workers, metal_device, TORCH_AT_SCALE, organisms)
    }

    /// The rule on any kind of host: Metal up to [`AUTO_METAL_MAX_WORKERS`]
    /// where there is a device; otherwise `torch` up to
    /// [`AUTO_TORCH_MAX_WORKERS`] where `torch_at_scale` and
    /// [`AUTO_TORCH_MAX_WORKERS_ELSEWHERE`] where not, or from
    /// [`AUTO_TORCH_MIN_ORGANISMS`] where `torch_at_scale`; otherwise the CPU
    /// reference.
    #[must_use]
    pub const fn auto_on(
        cpu_workers: usize,
        metal_device: bool,
        torch_at_scale: bool,
        organisms: usize,
    ) -> Self {
        let torch_workers = if torch_at_scale {
            AUTO_TORCH_MAX_WORKERS
        } else {
            AUTO_TORCH_MAX_WORKERS_ELSEWHERE
        };
        if metal_device && cpu_workers <= AUTO_METAL_MAX_WORKERS {
            Self::Metal
        } else if cpu_workers <= torch_workers
            || (torch_at_scale && organisms >= AUTO_TORCH_MIN_ORGANISMS)
        {
            Self::Torch
        } else {
            Self::Cpu
        }
    }

    /// The backend this choice selects on this host for a world of
    /// `organisms` on `cpu_workers` threads, or `None` for the CPU
    /// reference.
    ///
    /// # Errors
    /// For [`ControllerChoice::Metal`], [`MetalBackend::open`]'s errors. For
    /// [`ControllerChoice::Auto`], those other than a missing Metal device:
    /// a Mac whose kernel does not compile is a defect to report, not a
    /// reason to fall back quietly.
    ///
    /// The backend holds at most `budget` (FL-043): see
    /// [`CpuBackend::with_budget`] and [`MetalBackend::with_budget`].
    pub fn backend(
        self,
        cpu_workers: usize,
        organisms: usize,
        budget: BackendBudget,
    ) -> Result<Option<Box<dyn ControllerBackend>>, CoreError> {
        let boxed = |backend: MetalBackend| -> Box<dyn ControllerBackend> { Box::new(backend) };
        let metal = || -> Result<MetalBackend, CoreError> {
            let mut backend = MetalBackend::with_budget(u64::MAX, budget)?;
            if let Some(workers) = NonZeroUsize::new(cpu_workers) {
                backend.set_staging_workers(workers);
            }
            Ok(backend)
        };
        match self {
            Self::Cpu => Ok(None),
            Self::Torch => {
                let lanes = NonZeroUsize::new(cpu_workers).unwrap_or(NonZeroUsize::MIN);
                Ok(Some(Box::new(CpuBackend::with_budget(
                    lanes,
                    flife_backend_cpu::SHARD_SLOTS,
                    budget,
                ))))
            }
            Self::Metal => metal().map(boxed).map(Some),
            Self::Auto => {
                // Opening the device is how this host says whether it has
                // one, so only where `auto_for` could choose it.
                if Self::auto_for(cpu_workers, true, organisms) == Self::Metal {
                    match metal() {
                        Ok(backend) => return Ok(Some(boxed(backend))),
                        Err(CoreError::MissingCapability { .. }) => {}
                        Err(error) => return Err(error),
                    }
                }
                Self::auto_for(cpu_workers, false, organisms).backend(
                    cpu_workers,
                    organisms,
                    budget,
                )
            }
        }
    }
}

impl std::str::FromStr for ControllerChoice {
    type Err = String;

    fn from_str(text: &str) -> Result<Self, Self::Err> {
        match text {
            "cpu" => Ok(Self::Cpu),
            "torch" => Ok(Self::Torch),
            "metal" => Ok(Self::Metal),
            "auto" => Ok(Self::Auto),
            other => Err(format!(
                "`{other}` is not `cpu`, `torch`, `metal` or `auto`"
            )),
        }
    }
}

/// Exact unsigned 64-bit division and remainder by a fixed nonzero divisor `d`
/// using one 64x64->128 reciprocal multiply (`umulh`) and at most one remainder
/// correction: with `mul = u64::MAX` for `d == 1` and `floor(2^64 / d)` for
/// `d >= 2`, `q0 = floor(x * mul / 2^64)` is provably always either
/// `floor(x / d)` or `floor(x / d) - 1` for every `x >= d`.
#[derive(Clone, Copy)]
struct FastDivU64 {
    d: u64,
    mul: u64,
}

impl FastDivU64 {
    #[inline]
    const fn new(d: u64) -> Option<Self> {
        if d == 0 {
            return None;
        }
        #[expect(
            clippy::cast_possible_truncation,
            reason = "for d >= 2, floor(2^64 / d) <= 2^63 <= u64::MAX"
        )]
        let mul = if d == 1 {
            u64::MAX
        } else {
            ((1_u128 << 64) / (d as u128)) as u64
        };
        Some(Self { d, mul })
    }

    #[inline]
    const fn div_rem(self, x: u64) -> (u64, u64) {
        if x < self.d {
            return (0, x);
        }
        let mut q = (((x as u128) * (self.mul as u128)) >> 64) as u64;
        let mut r = x - q * self.d;
        if r >= self.d {
            q += 1;
            r -= self.d;
        }
        (q, r)
    }
}

#[cfg(test)]
mod staging_tests {
    use flife_core::ids::GenomeId;
    use flife_neural::{ArenaSlot, ControllerJob, DenseTopology, RawOutputs, ReferenceController};

    use super::{narrow_inputs, unpack_outputs};

    #[cfg(target_os = "macos")]
    #[test]
    fn warm_parallel_placement_matches_serial_across_wide_and_sparse_banks() {
        let topologies = [8, 16, 32].map(|width| DenseTopology::new(&[width]).expect("topology"));
        let weights = topologies
            .each_ref()
            .map(|topology| vec![0.25_f32; topology.parameter_count()]);
        let controllers: Vec<_> = topologies
            .iter()
            .zip(&weights)
            .map(|(topology, values)| {
                ReferenceController::new(topology, values, 4.0).expect("controller")
            })
            .collect();
        let dims = (
            topologies[0].input_width(),
            topologies[0].raw_output_width(),
        );
        // Three catalog IDs alias the small topology comparison cache. More
        // than 64 occupied shards, including holes and wide 64-bit keys, are
        // revisited in different orders by every worker.
        let mut jobs: Vec<_> = (0..4096)
            .map(|i| {
                let genome = (i * 37) % 96;
                let catalog = if genome < 80 { 0 } else { 1 + genome % 2 };
                let key = if genome % 11 == 0 {
                    (1_u64 << 40) + genome as u64
                } else {
                    genome as u64 + 2
                };
                ControllerJob {
                    genome: GenomeId::new(genome as u64 + 1),
                    slot: ArenaSlot::new(catalog as u32 * 8, 2 * key, 1),
                    controller: controllers[catalog],
                    inputs: &[],
                }
            })
            .collect();
        let flags = vec![1; jobs.len()];
        let finite = super::FiniteMask::Slice(&flags);
        let mut backend = super::MetalBackend::with_shard_slots(2).expect("open Metal");
        backend.staging_workers = 1;
        assert_eq!(
            backend
                .place_and_stage(&jobs, Some(finite), dims)
                .expect("serial placement"),
            (true, jobs.len())
        );
        let staged_words = |backend: &super::MetalBackend| {
            backend
                .touched
                .iter()
                .map(|&(topology, key)| {
                    let shard = backend.buckets[topology]
                        .as_ref()
                        .and_then(|bucket| bucket.shards.get(key))
                        .expect("resident shard");
                    ((topology, key), shard.staged.clone())
                })
                .collect::<std::collections::BTreeMap<_, _>>()
        };
        let serial = staged_words(&backend);
        assert_eq!(serial.len(), 96);
        let original_budget = backend.budget;
        backend.budget = super::BackendBudget {
            bytes: super::ControllerBackend::resident_bytes(&backend),
            organisms: jobs.len() as u64,
        };
        backend.staging_workers = 4;
        assert_eq!(
            backend
                .place_and_stage_parallel(&jobs, Some(finite), dims)
                .expect("tight budget"),
            None
        );
        assert_eq!(staged_words(&backend), serial);
        backend.budget = original_budget;
        let uploads = backend.uploads();
        backend.staging_workers = 4;
        assert_eq!(
            backend
                .place_and_stage_parallel(&jobs, Some(finite), dims)
                .expect("parallel placement"),
            Some((true, jobs.len()))
        );
        assert_eq!(staged_words(&backend), serial);
        assert_eq!(backend.uploads(), uploads);
        let sparse_slot = jobs[0].slot;
        let sparse_controller = jobs[0].controller;
        let last = jobs.last_mut().expect("nonempty");
        last.genome = GenomeId::new(1000);
        last.slot = ArenaSlot::new(sparse_slot.topology(), sparse_slot.slot() + 1, 1);
        last.controller = sparse_controller;
        assert_eq!(
            backend
                .place_and_stage_parallel(&jobs, Some(finite), dims)
                .expect("parallel newborn placement"),
            Some((true, jobs.len()))
        );
        assert_eq!(backend.uploads(), uploads + 1);
        let with_newborn = staged_words(&backend);
        backend.staging_workers = 1;
        backend
            .place_and_stage(&jobs, Some(finite), dims)
            .expect("serial newborn placement");
        assert_eq!(staged_words(&backend), with_newborn);
    }

    #[test]
    fn compact_jobs_keep_the_row_offset_and_every_supported_hidden_shape() {
        let widest = u16::try_from(super::WIDEST_HIDDEN).expect("Metal hidden width");
        for first in 1..=widest {
            for second in 0..=widest {
                let widths = [u32::from(first), u32::from(second)];
                let depth = if second == 0 { 1 } else { 2 };
                let topology = DenseTopology::new(&widths[..depth]).expect("valid topology");
                let words = super::job_words(&topology, topology.parameter_count(), 12_345, 678)
                    .expect("metal job");
                let [a, b] = first.to_le_bytes();
                let [c, d] = second.to_le_bytes();
                assert_eq!(words, [678, 12_345, u32::from_le_bytes([a, b, c, d])]);
            }
        }
    }

    #[test]
    fn pool_narrow_inputs_and_in_place_unpack_outputs_match_serial_across_shapes() {
        let count = 3_000_usize;
        let in_w = 108_usize;
        let out_w = 44_usize;
        let topo = DenseTopology::with_io(in_w as u32, &[8], out_w as u32).expect("topology");
        let params = vec![0.0_f32; topo.parameter_count()];
        let ctrl = ReferenceController::new(&topo, &params, 4.0).expect("controller");

        let inputs: Vec<Vec<f64>> = (0..count)
            .map(|i| {
                let len = if i == 17 { in_w - 1 } else { in_w };
                (0..len)
                    .map(|j| {
                        if i == 2_500 && j == 3 {
                            f64::INFINITY
                        } else {
                            ((i as f64) * 0.013 - (j as f64) * 0.07).sin()
                        }
                    })
                    .collect()
            })
            .collect();
        let jobs: Vec<ControllerJob<'_>> = (0..count)
            .map(|i| ControllerJob {
                genome: GenomeId::new(i as u64 + 1),
                slot: ArenaSlot::new(0, i as u64, 1),
                controller: ctrl,
                inputs: &inputs[i],
            })
            .collect();

        let (mut serial_staged, mut serial_finite) = (Vec::new(), Vec::new());
        narrow_inputs(&jobs, in_w, 1, &mut serial_staged, &mut serial_finite).expect("serial");
        assert_eq!(serial_finite[17], 0, "short input rejected");
        assert_eq!(serial_finite[2_500], 0, "non-finite input rejected");
        assert_eq!(serial_finite[0], 1);

        for workers in [4_usize, 8] {
            let (mut par_staged, mut par_finite) = (Vec::new(), Vec::new());
            narrow_inputs(&jobs, in_w, workers, &mut par_staged, &mut par_finite)
                .expect("parallel");
            assert_eq!(par_finite, serial_finite);
            for (i, &ok) in serial_finite.iter().enumerate() {
                if ok == 1 {
                    let s = &serial_staged[i * in_w..(i + 1) * in_w];
                    let p = &par_staged[i * in_w..(i + 1) * in_w];
                    assert_eq!(
                        p.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                        s.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                        "row {i} workers={workers}"
                    );
                }
            }
        }

        // Unpack outputs: test first fill, in-place steady-state overwrite with
        // new deferrals + restored slots, shrink, grow, and width change.
        let mut values: Vec<f32> = (0..count * out_w)
            .map(|k| ((k % 97) as f32) * 0.125 - 6.0)
            .collect();
        let mut flags = vec![0_u32; count];
        flags[13] = 1;
        flags[2_999] = 2;

        let mut serial_out = Vec::new();
        unpack_outputs(&values, &flags, out_w, 1, &mut serial_out).expect("serial unpack");

        let mut reused_out = Vec::new();
        unpack_outputs(&values, &flags, out_w, 8, &mut reused_out).expect("parallel unpack 1");
        assert_eq!(reused_out, serial_out);

        // Overwrite in place: flip values, clear old deferrals, defer a previously-Some slot.
        for v in &mut values {
            *v = -*v + 0.5;
        }
        flags[13] = 0;
        flags[2_999] = 0;
        flags[500] = 1;
        unpack_outputs(&values, &flags, out_w, 1, &mut serial_out).expect("serial unpack 2");
        unpack_outputs(&values, &flags, out_w, 8, &mut reused_out).expect("parallel unpack 2");
        assert_eq!(reused_out, serial_out);
        assert!(reused_out[500].is_none());
        assert!(reused_out[13].is_some());

        // Shrink then grow across width change (44 -> 36).
        let shrink_n = 2_100_usize;
        let out_w2 = 36_usize;
        let values2: Vec<f32> = (0..shrink_n * out_w2).map(|k| (k as f32) * 0.01).collect();
        let flags2 = vec![0_u32; shrink_n];
        let mut fresh2 = Vec::new();
        unpack_outputs(&values2, &flags2, out_w2, 1, &mut fresh2).expect("fresh w2");
        unpack_outputs(&values2, &flags2, out_w2, 4, &mut reused_out).expect("reused w2");
        assert_eq!(reused_out.len(), shrink_n);
        assert_eq!(reused_out, fresh2);
        assert!(
            reused_out
                .iter()
                .all(|o| o.is_some_and(|raw: RawOutputs| raw.len() == out_w2))
        );
    }

    #[test]
    fn pack_f16_for_metal_into_matches_independent_aosoa_oracle_bit_for_bit() {
        use flife_core::binary16::F16;

        // Independent naive scalar oracle implementing the exact AoSoA spec.
        fn oracle_pack(topology: &DenseTopology, values: &[F16]) -> Vec<u32> {
            let mut halfs: Vec<u16> = Vec::with_capacity(values.len());
            let mut layer_offset = 0_usize;
            for layer in topology.layers() {
                let fan_in = layer.inputs;
                let fan_out = layer.outputs;
                let w = &values[layer.weights..layer.weights + fan_in * fan_out];
                let b = &values[layer.biases..layer.biases + fan_out];
                if ((layer_offset | fan_in) & 3) == 0 && halfs.len().is_multiple_of(2) {
                    let quads = fan_in / 4;
                    for q in 0..quads {
                        for o in 0..fan_out {
                            let base = o * fan_in + q * 4;
                            for k in 0..4 {
                                halfs.push(w[base + k].to_bits());
                            }
                        }
                    }
                } else {
                    for &v in w {
                        halfs.push(v.to_bits());
                    }
                }
                for &v in b {
                    halfs.push(v.to_bits());
                }
                layer_offset += fan_in * fan_out + fan_out;
            }
            let mut words = Vec::with_capacity(halfs.len().div_ceil(2));
            for pair in halfs.chunks(2) {
                let lo = u32::from(pair[0]);
                let hi = pair.get(1).copied().map_or(0_u32, u32::from);
                words.push(lo | (hi << 16));
            }
            words
        }

        // Cover aligned AoSoA (`desktop-world` 104->[64,32]->40), odd fan_out
        // / odd total count (`pending_lo` carry + trailing odd half), and
        // unaligned fan_in.
        for (in_w, hidden, out_w) in [
            (104_u32, &[64_u32, 32][..], 40_u32),
            (104, &[48, 24], 40),
            (104, &[13, 7], 41),
            (105, &[9], 37),
        ] {
            let topo = DenseTopology::with_io(in_w, hidden, out_w).expect("topology");
            let values: Vec<F16> = (0..topo.parameter_count())
                .map(|i| F16::from_bits(((i.wrapping_mul(251) ^ (i >> 3)) as u16) & 0x7BFF))
                .collect();
            let want = oracle_pack(&topo, &values);
            let mut got = Vec::new();
            super::pack_f16_for_metal(&topo, &values, &mut got).expect("pack");
            assert_eq!(got, want, "mismatch on {in_w}->{hidden:?}->{out_w}");

            let mut slice_buf = vec![0xDEAD_BEEF_u32; want.len()];
            let written =
                super::pack_f16_for_metal_into(&topo, &values, &mut slice_buf).expect("pack into");
            assert_eq!(written, want.len());
            assert_eq!(
                slice_buf, want,
                "slice mismatch on {in_w}->{hidden:?}->{out_w}"
            );
        }
    }

    #[test]
    fn fast_div_u64_matches_exact_division_across_edge_cases() {
        assert!(super::FastDivU64::new(0).is_none());
        let divisors = [
            1_u64,
            2,
            3,
            5,
            7,
            64,
            13_437,
            16_384,
            65_535,
            1_000_003,
            u64::from(u32::MAX),
            1_u64 << 40,
            u64::MAX - 1,
            u64::MAX,
        ];
        for d in divisors {
            let fast = super::FastDivU64::new(d).expect("nonzero divisor");
            let probes = [
                0_u64,
                1,
                d.saturating_sub(1),
                d,
                d.saturating_add(1),
                d.saturating_mul(2).saturating_sub(1),
                d.saturating_mul(2),
                d.saturating_mul(31).saturating_sub(1),
                d.saturating_mul(31),
                d.saturating_mul(31).saturating_add(1),
                400_000,
                640_000,
                u64::from(u32::MAX),
                (1_u64 << 63) - 1,
                1_u64 << 63,
                u64::MAX - 1,
                u64::MAX,
            ];
            for x in probes {
                assert_eq!(
                    fast.div_rem(x),
                    (x / d, x % d),
                    "FastDivU64 mismatch for x={x}, d={d}"
                );
            }
        }
    }
}
