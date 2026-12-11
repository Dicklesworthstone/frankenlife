//! The peak-memory preflight (FL-043; plan §7.5, §19.3, §19.4, INV-12,
//! INV-15) for the command line's runs and renders.
//!
//! [`admit`] is [`World::admit_memory`] with a [`ControllerChoice`] and a
//! [`CheckpointAdmission`]: every term but the backend's against
//! `[execution] maximum_total_bytes`, and the backend given what they
//! leave. A run whose other terms exceed the budget is refused before
//! anything is created. The start record carries the admission, and the
//! end record the most the backend held.

use std::num::{NonZeroU64, NonZeroUsize};

use flife_backend_metal::ControllerChoice;
use flife_core::CoreError;
pub use flife_core::memory::{MemoryAdmission, RESERVE_BYTES};
use flife_engine::World;

use crate::checkpointing::CheckpointAdmission;

/// Admit `world` under its configuration's memory budget, with `choice`'s
/// controller backend, `checkpoint`'s admission and `render` bytes of
/// observers ([`World::admit_memory`]). Call it after the world's workers
/// are set and before its backend is installed.
///
/// # Errors
/// [`CoreError::BudgetExhausted`] when the terms other than the backend's
/// exceed `maximum_total_bytes`.
pub fn admit(
    world: &World,
    choice: ControllerChoice,
    checkpoint: Option<&CheckpointAdmission>,
    render: u64,
) -> Result<MemoryAdmission, CoreError> {
    let ckpt = checkpoint.map_or(0, |admission| admission.peak_bytes);
    match choice {
        ControllerChoice::Cpu => world.admit_memory(false, ckpt, render),
        // Every built-in accelerated backend (`CpuBackend`, `MetalBackend`)
        // implements `supports_flat_f32() == true`, reserving only the compact
        // flat-F32 buffers (`flat_f32_batched_bytes`) rather than legacy
        // `RawOutputs` / per-lane `Observation` buffers.
        ControllerChoice::Auto | ControllerChoice::Torch | ControllerChoice::Metal => {
            world.admit_memory_flat_f32(ckpt, render)
        }
    }
}

/// Bound simultaneous worlds by an aggregate allowance for their declared
/// `execution.maximum_total_bytes` reservations. For heterogeneous worlds,
/// pass the largest allowance among the pending jobs as `per_world_bytes`.
/// This bounds reserved world memory, not total process resident memory.
///
/// # Errors
/// [`CoreError::BudgetExhausted`] when one world's allowance exceeds `budget`.
pub(crate) fn admit_ensemble_parallelism(
    requested: NonZeroUsize,
    budget: NonZeroU64,
    per_world_bytes: NonZeroU64,
) -> Result<NonZeroUsize, CoreError> {
    // Divide before converting: multiplying the requested concurrency by the
    // per-world allowance could overflow even when fewer worlds would fit.
    let fitting_worlds = budget.get() / per_world_bytes.get();
    // If more than usize::MAX worlds fit, every representable request fits.
    let capacity = usize::try_from(fitting_worlds).unwrap_or(usize::MAX);
    let capacity = NonZeroUsize::new(capacity).ok_or(CoreError::BudgetExhausted {
        budget: "ensemble memory",
        required: per_world_bytes.get(),
        available: budget.get(),
    })?;
    Ok(requested.min(capacity))
}

#[cfg(test)]
mod tests {
    #![allow(clippy::expect_used, reason = "failed admission or invalid fixtures fail the test")]

    use super::*;

    #[test]
    fn ensemble_memory_caps_parallelism_without_rounding_up() {
        for (requested, budget, per_world, expected) in [
            (8, 1_000, 256, 3),
            (8, 1_024, 256, 4),
            (8, 256, 256, 1),
            (8, 511, 256, 1),
            (2, 1_024, 256, 2),
            (1, 1_024, 256, 1),
        ] {
            let admitted = admit_ensemble_parallelism(
                NonZeroUsize::new(requested).expect("positive request"),
                NonZeroU64::new(budget).expect("positive budget"),
                NonZeroU64::new(per_world).expect("positive allowance"),
            )
            .expect("at least one world fits");
            assert_eq!(admitted.get(), expected);
        }
    }

    #[test]
    fn ensemble_memory_rejects_oversized_world_with_typed_budget_error() {
        assert_eq!(
            admit_ensemble_parallelism(
                NonZeroUsize::MIN,
                NonZeroU64::new(255).expect("positive budget"),
                NonZeroU64::new(256).expect("positive allowance"),
            ),
            Err(CoreError::BudgetExhausted {
                budget: "ensemble memory",
                required: 256,
                available: 255,
            })
        );
    }

    #[test]
    fn ensemble_memory_handles_maximum_allowances_without_overflow() {
        for (per_world, expected) in [(u64::MAX, 1), (u64::MAX / 2 + 1, 1), (u64::MAX / 2, 2)] {
            let admitted = admit_ensemble_parallelism(
                NonZeroUsize::MAX,
                NonZeroU64::MAX,
                NonZeroU64::new(per_world).expect("positive allowance"),
            )
            .expect("at least one world fits");
            assert_eq!(admitted.get(), expected);
        }
    }

    #[test]
    fn ensemble_memory_does_not_truncate_large_capacities() {
        // On 32-bit hosts, an unchecked cast of this capacity would become zero.
        let requested = NonZeroUsize::new(2).expect("positive request");
        assert_eq!(
            admit_ensemble_parallelism(
                requested,
                NonZeroU64::new(1_u64 << 32).expect("positive budget"),
                NonZeroU64::MIN,
            ),
            Ok(requested)
        );
        assert_eq!(
            admit_ensemble_parallelism(
                NonZeroUsize::MAX,
                NonZeroU64::MAX,
                NonZeroU64::MIN,
            ),
            Ok(NonZeroUsize::MAX)
        );
    }
}
