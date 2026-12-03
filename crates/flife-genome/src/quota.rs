//! Genome quotas and checked parameter allocation (plan §7.5, §9.2, A.2,
//! INV-15).
//!
//! The logical quota charges every live genome its full canonical size,
//! `P × 4` bytes for F32 and `P × 2` for compact F16 (plan §10.3). Exact
//! content deduplication, if a later store
//! adds it, never lowers that charge. The allocated quota counts the bytes
//! actually reserved for parameter buffers. Both are checked before
//! anything is allocated; a refusal leaves the quota unchanged. Host
//! allocation failure is a separate error, never an abort.

use flife_core::binary16::F16;
use flife_core::ids::GenomeId;
use flife_core::{CoreError, ValidatedConfig};
use flife_neural::{DenseTopology, WeightDtype, Weights};

use crate::catalog::{TopologyCatalog, TopologyId};
use crate::genome::Genome;

/// Bytes per canonical F32 parameter.
pub const F32_BYTES: u64 = 4;

/// The budget a [`CoreError::BudgetExhausted`] names when the fixed logical
/// genome quota refuses a genome. Under `pause-before-commit` this is a
/// capacity shortfall that pauses the tick (§7.5).
pub const LOGICAL_GENOME_BYTES: &str = "logical genome bytes";

/// The budget a [`CoreError::BudgetExhausted`] names when the allocated
/// (physical) genome quota refuses a buffer. That is a physical condition
/// that pauses, retries or fails the run; it never selects births (§7.5).
pub const ALLOCATED_GENOME_BYTES: &str = "allocated genome bytes";

/// The logical bytes one F32 genome of `topology` is charged.
///
/// # Errors
/// [`CoreError::Overflow`] past `u64::MAX`.
pub fn logical_bytes(topology: &DenseTopology) -> Result<u64, CoreError> {
    logical_bytes_in(topology, WeightDtype::F32)
}

/// The logical bytes one genome of `topology` is charged in `dtype`.
///
/// # Errors
/// [`CoreError::Overflow`] past `u64::MAX`.
pub fn logical_bytes_in(topology: &DenseTopology, dtype: WeightDtype) -> Result<u64, CoreError> {
    u64::try_from(topology.parameter_count())
        .ok()
        .and_then(|count| count.checked_mul(dtype.bytes()))
        .ok_or(CoreError::Overflow {
            quantity: "logical genome bytes",
        })
}

/// A zeroed buffer of `count` parameters, allocated fallibly.
///
/// # Errors
/// [`CoreError::AllocationFailed`] when the size is unrepresentable or the
/// host refuses it.
pub fn allocate_parameters(count: usize) -> Result<Vec<f32>, CoreError> {
    let mut values = Vec::new();
    values
        .try_reserve_exact(count)
        .map_err(|_| CoreError::AllocationFailed {
            buffer: "genome parameters",
            bytes: u64::try_from(count)
                .ok()
                .and_then(|count| count.checked_mul(F32_BYTES))
                .unwrap_or(u64::MAX),
        })?;
    values.resize(count, 0.0);
    Ok(values)
}

/// A zeroed buffer of `count` parameters in `dtype`, allocated fallibly.
///
/// # Errors
/// As [`allocate_parameters`].
pub fn allocate_values(count: usize, dtype: WeightDtype) -> Result<ParameterValues, CoreError> {
    match dtype {
        WeightDtype::F32 => allocate_parameters(count).map(ParameterValues::F32),
        WeightDtype::F16 => {
            let mut values = Vec::new();
            values
                .try_reserve_exact(count)
                .map_err(|_| CoreError::AllocationFailed {
                    buffer: "genome parameters",
                    bytes: u64::try_from(count)
                        .ok()
                        .and_then(|count| count.checked_mul(dtype.bytes()))
                        .unwrap_or(u64::MAX),
                })?;
            values.resize(count, F16::ZERO);
            Ok(ParameterValues::F16(values))
        }
    }
}

/// A genome's parameter values in their canonical dtype, owned.
#[derive(Debug, Clone, PartialEq)]
pub enum ParameterValues {
    /// The reference profile's F32 values.
    F32(Vec<f32>),
    /// The compact-F16 profile's binary16 values.
    F16(Vec<F16>),
}

impl ParameterValues {
    /// The values, borrowed.
    #[must_use]
    pub fn weights(&self) -> Weights<'_> {
        match self {
            Self::F32(values) => Weights::F32(values),
            Self::F16(values) => Weights::F16(values),
        }
    }

    /// The values, to fill.
    pub fn weights_mut(&mut self) -> WeightsMut<'_> {
        match self {
            Self::F32(values) => WeightsMut::F32(values),
            Self::F16(values) => WeightsMut::F16(values),
        }
    }

    /// The number of parameters held.
    #[must_use]
    pub fn len(&self) -> usize {
        match self {
            Self::F32(values) => values.len(),
            Self::F16(values) => values.len(),
        }
    }

    /// Whether no parameters are held.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// The dtype.
    #[must_use]
    pub const fn dtype(&self) -> WeightDtype {
        match self {
            Self::F32(_) => WeightDtype::F32,
            Self::F16(_) => WeightDtype::F16,
        }
    }

    /// Bytes the allocation holds: its capacity times the dtype's size.
    #[must_use]
    pub fn allocated_bytes(&self) -> u64 {
        let capacity = match self {
            Self::F32(values) => values.capacity(),
            Self::F16(values) => values.capacity(),
        };
        u64::try_from(capacity)
            .ok()
            .and_then(|capacity| capacity.checked_mul(self.dtype().bytes()))
            .unwrap_or(u64::MAX)
    }
}

/// A genome's parameter values in their canonical dtype, writable.
#[derive(Debug)]
pub enum WeightsMut<'a> {
    /// The reference profile's F32 values.
    F32(&'a mut [f32]),
    /// The compact-F16 profile's binary16 values.
    F16(&'a mut [F16]),
}

/// The run's fixed logical and allocated genome quotas and what is charged
/// against them.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GenomeQuota {
    maximum_logical: u64,
    maximum_allocated: u64,
    logical: u64,
    allocated: u64,
    live: u64,
    dtype: WeightDtype,
    /// Candidate-only logical credit. The old allocations stay charged
    /// until their genomes are actually retired at publication.
    retiring_logical: u64,
    /// Physical charge that must remain held for the same genomes. This
    /// validates staging/release only and never increases admission space.
    retiring_allocated: u64,
    /// Sorted identities and their unconsumed logical credits. A zero
    /// marks a consumed entry without shifting the remaining identities.
    retirements: Vec<(GenomeId, u64)>,
}

impl GenomeQuota {
    /// Quotas `maximum_logical ≤ maximum_allocated`, both in bytes, for F32
    /// genomes ([`GenomeQuota::with_dtype`] for another dtype).
    ///
    /// # Errors
    /// [`CoreError::NumericalInvalid`] for quotas out of order.
    pub fn new(maximum_logical: u64, maximum_allocated: u64) -> Result<Self, CoreError> {
        if maximum_logical > maximum_allocated {
            return Err(CoreError::NumericalInvalid {
                quantity: "execution.maximum_logical_genome_bytes",
                detail: format!(
                    "{maximum_logical} exceeds the allocated quota {maximum_allocated}"
                ),
            });
        }
        Ok(Self {
            maximum_logical,
            maximum_allocated,
            logical: 0,
            allocated: 0,
            live: 0,
            dtype: WeightDtype::F32,
            retiring_logical: 0,
            retiring_allocated: 0,
            retirements: Vec::new(),
        })
    }

    /// The same quotas for genomes of `dtype`.
    #[must_use]
    pub const fn with_dtype(mut self, dtype: WeightDtype) -> Self {
        self.dtype = dtype;
        self
    }

    /// The quotas of a validated configuration, for its canonical weight
    /// dtype.
    ///
    /// # Errors
    /// As [`GenomeQuota::new`], and [`WeightDtype::named`]'s refusal.
    pub fn from_config(config: &ValidatedConfig) -> Result<Self, CoreError> {
        let model = config.config();
        let dtype = WeightDtype::named(&model.controller.canonical_weight_dtype)?;
        let execution = &model.execution;
        Self::new(
            execution.maximum_logical_genome_bytes,
            execution.maximum_allocated_genome_bytes,
        )
        .map(|quota| quota.with_dtype(dtype))
    }

    /// The dtype of the genomes it allocates.
    #[must_use]
    pub const fn dtype(&self) -> WeightDtype {
        self.dtype
    }

    /// Logical bytes charged to live genomes and staged buffers, including
    /// genomes whose retirement is staged but has not been published.
    #[must_use]
    pub const fn logical_bytes(&self) -> u64 {
        self.logical
    }

    /// Bytes allocated to live genomes' parameters.
    #[must_use]
    pub const fn allocated_bytes(&self) -> u64 {
        self.allocated
    }

    /// Live genomes, and buffers not yet sealed.
    #[must_use]
    pub const fn live(&self) -> u64 {
        self.live
    }

    /// Copy charges and candidate retirement metadata without an infallible
    /// allocation. A committed quota has no retirement metadata to copy.
    ///
    /// # Errors
    /// [`CoreError::AllocationFailed`] if the retirement list cannot be copied.
    pub fn try_clone(&self) -> Result<Self, CoreError> {
        let mut retirements = Vec::new();
        retirements
            .try_reserve_exact(self.retirements.len())
            .map_err(|_| CoreError::AllocationFailed {
                buffer: "genome retirements",
                bytes: u64::try_from(
                    self.retirements
                        .len()
                        .saturating_mul(size_of::<(GenomeId, u64)>()),
                )
                .unwrap_or(u64::MAX),
            })?;
        retirements.extend_from_slice(&self.retirements);
        Ok(Self {
            maximum_logical: self.maximum_logical,
            maximum_allocated: self.maximum_allocated,
            logical: self.logical,
            allocated: self.allocated,
            live: self.live,
            dtype: self.dtype,
            retiring_logical: self.retiring_logical,
            retiring_allocated: self.retiring_allocated,
            retirements,
        })
    }

    /// Credit the logical space of genomes that will die in this candidate.
    /// Their physical buffers and live charges remain held until [`Self::retire`]
    /// consumes them. Retiring a newly staged birth during rollback does not
    /// consume another genome's credit.
    ///
    /// Use this on a candidate's copy of the committed quota, with genomes
    /// charged to that quota. Every staged retirement must be completed before
    /// publishing the quota. Additional known deaths may be staged later.
    ///
    /// # Errors
    /// [`CoreError::StateConflict`] for a repeated identity, a wrong dtype or
    /// retirements exceeding the held charges; [`CoreError::Overflow`] for
    /// unrepresentable totals; [`CoreError::AllocationFailed`] if the identity
    /// list cannot be allocated. A refusal leaves every charge unchanged.
    pub fn stage_retirements(&mut self, genomes: &[&Genome]) -> Result<(), CoreError> {
        if genomes.is_empty() {
            return Ok(());
        }
        let conflict = |detail| CoreError::StateConflict {
            operation: "stage genome retirements",
            detail,
        };
        let allocation_bytes = u64::try_from(
            self.retirements
                .len()
                .saturating_add(genomes.len())
                .saturating_mul(size_of::<(GenomeId, u64)>()),
        )
        .unwrap_or(u64::MAX);
        let allocation = || CoreError::AllocationFailed {
            buffer: "genome retirements",
            bytes: allocation_bytes,
        };
        let mut added = Vec::new();
        added
            .try_reserve_exact(genomes.len())
            .map_err(|_| allocation())?;
        let mut logical = self.retiring_logical;
        let mut allocated = self.retiring_allocated;
        for genome in genomes {
            if genome.parameters().dtype() != self.dtype
                || self
                    .retirements
                    .binary_search_by_key(&genome.id(), |&(id, _)| id)
                    .is_ok()
            {
                return Err(conflict(format!(
                    "{} has the wrong dtype or already has a staged retirement",
                    genome.id()
                )));
            }
            logical = logical
                .checked_add(genome.logical_bytes())
                .ok_or(CoreError::Overflow {
                    quantity: "retiring logical genome bytes",
                })?;
            allocated =
                allocated
                    .checked_add(genome.allocated_bytes())
                    .ok_or(CoreError::Overflow {
                        quantity: "retiring allocated genome bytes",
                    })?;
            added.push((genome.id(), genome.logical_bytes()));
        }
        added.sort_unstable_by_key(|&(id, _)| id);
        if added.windows(2).any(|pair| pair[0].0 == pair[1].0) {
            return Err(conflict("a genome is listed more than once".to_owned()));
        }
        let retiring_count = self
            .retirements
            .iter()
            .filter(|(_, bytes)| *bytes != 0)
            .count()
            .saturating_add(added.len());
        if logical > self.logical
            || allocated > self.allocated
            || u64::try_from(retiring_count).unwrap_or(u64::MAX) > self.live
        {
            return Err(conflict(
                "the staged retirements exceed the charged genomes".to_owned(),
            ));
        }
        self.retirements
            .try_reserve_exact(added.len())
            .map_err(|_| allocation())?;
        self.retirements.extend(added);
        self.retirements.sort_unstable_by_key(|&(id, _)| id);
        self.retiring_logical = logical;
        self.retiring_allocated = allocated;
        Ok(())
    }

    /// How many more genomes of `topology` the logical quota admits.
    ///
    /// # Errors
    /// As [`logical_bytes`].
    pub fn capacity_for(&self, topology: &DenseTopology) -> Result<u64, CoreError> {
        let each = logical_bytes_in(topology, self.dtype)?;
        Ok(
            (self.maximum_logical - (self.logical - self.retiring_logical))
                .checked_div(each)
                .unwrap_or(u64::MAX),
        )
    }

    /// Check whether a genome of catalog member `id` fits the catalog cap and
    /// both quotas' logical-size lower bound, without allocating or mutating.
    ///
    /// # Errors
    /// [`CoreError::BudgetExhausted`] for a member above the parameter cap
    /// or a quota that cannot cover its logical bytes;
    /// [`CoreError::NumericalInvalid`] for an unknown member.
    pub fn can_allocate(&self, catalog: &TopologyCatalog, id: TopologyId) -> Result<(), CoreError> {
        let _ = self.check_admit_and_logical(catalog, id)?;
        Ok(())
    }

    /// Charge one genome of catalog member `id` and allocate its zeroed
    /// parameter buffer. Refused, with nothing charged or allocated, when
    /// the member is not admitted or either quota cannot cover it.
    ///
    /// # Errors
    /// [`CoreError::BudgetExhausted`] for a member above the parameter cap
    /// or a quota that cannot cover it; [`CoreError::NumericalInvalid`] for
    /// an unknown member; [`CoreError::AllocationFailed`] when the host
    /// refuses the buffer.
    pub fn allocate(
        &mut self,
        catalog: &TopologyCatalog,
        id: TopologyId,
    ) -> Result<ParameterBuffer, CoreError> {
        let (topology, logical) = self.check_admit_and_logical(catalog, id)?;
        let values = allocate_values(topology.parameter_count(), self.dtype)?;
        let allocated = values.allocated_bytes();
        // The host may reserve more than requested; the allocated quota
        // counts what it actually reserved.
        self.check(
            ALLOCATED_GENOME_BYTES,
            allocated,
            self.allocated,
            self.maximum_allocated,
        )?;
        self.logical += logical;
        self.allocated += allocated;
        self.live += 1;
        Ok(ParameterBuffer {
            values,
            topology: id,
            logical,
            allocated,
        })
    }

    /// Charge one genome of catalog member `id` by taking ownership of an
    /// already-allocated parameter buffer without copying it (flife-s0t).
    /// Refused, with nothing charged, when the member is not admitted,
    /// `values` does not match `id` and this quota's dtype, or either quota
    /// cannot cover it.
    ///
    /// # Errors
    /// [`CoreError::BudgetExhausted`] for a member above the parameter cap
    /// or a quota that cannot cover it; [`CoreError::NumericalInvalid`] for
    /// an unknown member; [`CoreError::LayoutMismatch`] when `values` does
    /// not match `id` or this quota's dtype.
    pub fn adopt(
        &mut self,
        catalog: &TopologyCatalog,
        id: TopologyId,
        values: ParameterValues,
    ) -> Result<ParameterBuffer, CoreError> {
        let (topology, logical) = self.check_admit_and_logical(catalog, id)?;
        if values.dtype() != self.dtype || values.len() != topology.parameter_count() {
            return Err(CoreError::LayoutMismatch {
                buffer: "genome parameters",
                detail: format!(
                    "{} {} values do not match member {} ({} {} values)",
                    values.len(),
                    values.dtype().name(),
                    id.index(),
                    topology.parameter_count(),
                    self.dtype.name()
                ),
            });
        }
        let allocated = values.allocated_bytes();
        self.check(
            ALLOCATED_GENOME_BYTES,
            allocated,
            self.allocated,
            self.maximum_allocated,
        )?;
        self.logical += logical;
        self.allocated += allocated;
        self.live += 1;
        Ok(ParameterBuffer {
            values,
            topology: id,
            logical,
            allocated,
        })
    }

    fn check_admit_and_logical<'c>(
        &self,
        catalog: &'c TopologyCatalog,
        id: TopologyId,
    ) -> Result<(&'c DenseTopology, u64), CoreError> {
        let topology = catalog
            .topology(id)
            .ok_or_else(|| CoreError::NumericalInvalid {
                quantity: "topology id",
                detail: format!("member {} is not in the catalog", id.index()),
            })?;
        let parameters = u64::try_from(topology.parameter_count()).unwrap_or(u64::MAX);
        if !catalog.admits(id) {
            return Err(CoreError::BudgetExhausted {
                budget: "architecture_mutation.maximum_parameters",
                required: parameters,
                available: catalog.maximum_parameters(),
            });
        }
        let logical = logical_bytes_in(topology, self.dtype)?;
        self.check(
            LOGICAL_GENOME_BYTES,
            logical,
            self.logical - self.retiring_logical,
            self.maximum_logical,
        )?;
        self.check(
            ALLOCATED_GENOME_BYTES,
            logical,
            self.allocated,
            self.maximum_allocated,
        )?;
        Ok((topology, logical))
    }

    /// Return the charge of a buffer that never became a genome.
    ///
    /// # Errors
    /// [`CoreError::StateConflict`] for a charge this quota does not hold.
    pub fn abandon(&mut self, buffer: ParameterBuffer) -> Result<(), CoreError> {
        self.release(buffer.logical, buffer.allocated, 0)
    }

    /// Return a retired genome's charge. Readers holding its shared
    /// parameters keep them; they count against observer budgets, not this
    /// quota (§7.5).
    ///
    /// # Errors
    /// [`CoreError::StateConflict`] for a charge this quota does not hold.
    pub fn retire(&mut self, genome: Genome) -> Result<(), CoreError> {
        let planned = self
            .retirements
            .binary_search_by_key(&genome.id(), |&(id, _)| id)
            .ok();
        let credit = planned.map_or(0, |index| self.retirements[index].1);
        if planned.is_some() && (credit == 0 || credit != genome.logical_bytes()) {
            return Err(CoreError::StateConflict {
                operation: "retire genome",
                detail: format!("{} does not match its staged retirement", genome.id()),
            });
        }
        self.release(genome.logical_bytes(), genome.allocated_bytes(), credit)?;
        if let Some(index) = planned {
            self.retirements[index].1 = 0;
            if self.retiring_logical == 0 {
                self.retirements = Vec::new();
            }
        }
        Ok(())
    }

    fn check(
        &self,
        budget: &'static str,
        required: u64,
        used: u64,
        maximum: u64,
    ) -> Result<(), CoreError> {
        let available = maximum - used;
        if required > available {
            return Err(CoreError::BudgetExhausted {
                budget,
                required,
                available,
            });
        }
        Ok(())
    }

    fn release(&mut self, logical: u64, allocated: u64, credit: u64) -> Result<(), CoreError> {
        match (
            self.logical.checked_sub(logical),
            self.allocated.checked_sub(allocated),
            self.live.checked_sub(1),
            self.retiring_logical.checked_sub(credit),
            self.retiring_allocated
                .checked_sub(if credit == 0 { 0 } else { allocated }),
        ) {
            (
                Some(new_logical),
                Some(new_allocated),
                Some(live),
                Some(retiring),
                Some(retiring_allocated),
            ) if new_logical >= retiring && new_allocated >= retiring_allocated => {
                self.logical = new_logical;
                self.allocated = new_allocated;
                self.live = live;
                self.retiring_logical = retiring;
                self.retiring_allocated = retiring_allocated;
                Ok(())
            }
            _ => Err(CoreError::StateConflict {
                operation: "release genome charge",
                detail: format!(
                    "{logical} logical and {allocated} allocated bytes exceed what is charged"
                ),
            }),
        }
    }
}

/// A charged, zeroed parameter buffer for one catalog member, to be filled
/// and sealed into a [`Genome`].
#[derive(Debug, PartialEq)]
pub struct ParameterBuffer {
    values: ParameterValues,
    topology: TopologyId,
    logical: u64,
    allocated: u64,
}

impl ParameterBuffer {
    /// The member this buffer is laid out for.
    #[must_use]
    pub const fn topology(&self) -> TopologyId {
        self.topology
    }

    /// The parameters.
    #[must_use]
    pub fn values(&self) -> Weights<'_> {
        self.values.weights()
    }

    /// The parameters, to fill.
    pub fn values_mut(&mut self) -> WeightsMut<'_> {
        self.values.weights_mut()
    }

    /// The parameters of an F32 buffer, to fill; `None` for another dtype.
    pub fn f32_mut(&mut self) -> Option<&mut [f32]> {
        match &mut self.values {
            ParameterValues::F32(values) => Some(values),
            ParameterValues::F16(_) => None,
        }
    }

    pub(crate) fn into_parts(self) -> (ParameterValues, TopologyId, u64, u64) {
        (self.values, self.topology, self.logical, self.allocated)
    }
}
