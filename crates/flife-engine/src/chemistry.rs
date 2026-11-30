//! Bounded per-packet chemistry (plan §5.3, §11.3, Appendix C.2, C.3, C.9).
//!
//! `bounded-affinity-v1`: an organism with affinity `a`, where
//! `||a||₂ ≤ affinity_norm_limit ≤ 1`, converts a packet of composition `z`
//! with efficiency `η(z) = η_max tanh(k a·z − b)`. A positive efficiency is
//! useful uptake and a negative one is harm.
//!
//! Under `per-granted-cell-packet` the efficiency is evaluated separately on
//! each actual granted cell packet `u_c`:
//! - useful gain `G = Σ_c max(η_c, 0) u_c`;
//! - requested toxicity `T_req = κ Σ_c max(−η_c, 0) u_c`;
//! - actual toxicity `T = min(T_req, E + G)`.
//!
//! The organism gains `G − T` and the ledger dissipates `U − G + T`, using
//! the actual clipped toxicity (C.2). Chemistry is never evaluated on the
//! request or on the mixture of granted packets: the nonlinearity and its
//! sign split do not commute with averaging (C.9).
//!
//! A packet's composition is its cell's `z_c = m_c / e_c` in the observation
//! snapshot, taken in F64 from the exact F32 values before the uptake debit.
//! A cell with `m = 0` or no energy has the neutral composition `z = 0`
//! (C.3). The neutral composition is not special-cased beyond that: with
//! `b > 0` it is mildly harmful.

use flife_core::ledger::{CompensatedSum, EnergyBudget, Ledger, Payment};
use flife_core::memory::bytes_for;
use flife_core::numerics::symplectic_rotate_channels;
use flife_core::{CoreError, Flow, Transfer, ValidatedConfig};
use flife_field::FieldState;
use flife_field::numerics::{tanh, tanh_4};
use flife_field::settle::ChemistryConstants;
use flife_field::state::CHANNELS;
use flife_genome::Traits;

use crate::world::{CorpseDirection, V2Rules};

#[cold]
#[inline(never)]
fn err_nonfinite_dot(dot: f64) -> CoreError {
    CoreError::NumericalInvalid {
        quantity: "packet composition",
        detail: format!("a·z = {dot} is not finite"),
    }
}

#[cold]
#[inline(never)]
fn err_comp_oob(comp_idx: u32, len: usize) -> CoreError {
    CoreError::LayoutMismatch {
        buffer: "packet compositions",
        detail: format!("composition index {comp_idx} out of bounds for {len}"),
    }
}

#[cold]
#[inline(never)]
fn err_scored_alloc(count: usize) -> CoreError {
    CoreError::AllocationFailed {
        buffer: "scored packets",
        bytes: bytes_for::<(f64, f64)>(count),
    }
}

#[cold]
#[inline(never)]
fn err_invalid_kappa(toxicity_sensitivity: f64) -> CoreError {
    CoreError::NumericalInvalid {
        quantity: "chemistry.toxicity_sensitivity",
        detail: format!("{toxicity_sensitivity} is out of range"),
    }
}

#[cold]
#[inline(never)]
fn err_invalid_grant(granted: f64) -> CoreError {
    CoreError::NumericalInvalid {
        quantity: "granted packet",
        detail: format!("{granted} is not a finite nonnegative energy"),
    }
}

#[cold]
#[inline(never)]
fn err_invalid_efficiency(efficiency: f64) -> CoreError {
    CoreError::NumericalInvalid {
        quantity: "packet efficiency",
        detail: format!("{efficiency} is outside [−1, 1]"),
    }
}

/// Pre-resolved inputs for one 4-packet organism settled in a batched kernel.
#[derive(Clone, Copy)]
pub(crate) struct Org4Input<'a, 'c> {
    pub(crate) aff: &'a [f64; CHANNELS],
    pub(crate) grants: [f64; 4],
    pub(crate) comps: [&'c [f64; CHANNELS]; 4],
    pub(crate) budget: EnergyBudget,
}

/// Triple four-packet exact channel-order (`0..32`) dot products for three
/// organisms simultaneously: `([a·xa0..a·xa3], [b·xb0..b·xb3], [c·xc0..c·xc3])`.
///
/// Interleaving three organisms' 4-packet dot products exposes 6 independent
/// NEON `fadd.2d` dependency chains (hiding Apple Silicon's 3-cycle FP add
/// latency across 4 FP pipes while fitting all 15 array pointers in GPRs with
/// zero spills), summing every dot product strictly in channel order `0..32`
/// (0-ULP bit-identical to three sequential [`dot4_channels`] calls).
#[inline(always)]
fn dot4_channels_triple(
    a: &Org4Input<'_, '_>,
    b: &Org4Input<'_, '_>,
    c: &Org4Input<'_, '_>,
) -> ([f64; 4], [f64; 4], [f64; 4]) {
    let mut da = [0.0_f64; 4];
    let mut db = [0.0_f64; 4];
    let mut dc = [0.0_f64; 4];
    let iter_a = a
        .aff
        .as_chunks::<2>()
        .0
        .iter()
        .zip(a.comps[0].as_chunks::<2>().0)
        .zip(a.comps[1].as_chunks::<2>().0)
        .zip(
            a.comps[2]
                .as_chunks::<2>()
                .0
                .iter()
                .zip(a.comps[3].as_chunks::<2>().0),
        );
    let iter_b = b
        .aff
        .as_chunks::<2>()
        .0
        .iter()
        .zip(b.comps[0].as_chunks::<2>().0)
        .zip(b.comps[1].as_chunks::<2>().0)
        .zip(
            b.comps[2]
                .as_chunks::<2>()
                .0
                .iter()
                .zip(b.comps[3].as_chunks::<2>().0),
        );
    let iter_c = c
        .aff
        .as_chunks::<2>()
        .0
        .iter()
        .zip(c.comps[0].as_chunks::<2>().0)
        .zip(c.comps[1].as_chunks::<2>().0)
        .zip(
            c.comps[2]
                .as_chunks::<2>()
                .0
                .iter()
                .zip(c.comps[3].as_chunks::<2>().0),
        );
    for (
        ((((&aa, &xa0), &xa1), (&xa2, &xa3)), (((&ab, &xb0), &xb1), (&xb2, &xb3))),
        (((&ac, &xc0), &xc1), (&xc2, &xc3)),
    ) in iter_a.zip(iter_b).zip(iter_c)
    {
        // Channel 2*i across A, B, C first so channel 2*i + 1 never stalls on
        // the immediately preceding 3-cycle `fadd.2d`.
        let a_0 = aa[0];
        let b_0 = ab[0];
        let c_0 = ac[0];
        da = [
            da[0] + a_0 * xa0[0],
            da[1] + a_0 * xa1[0],
            da[2] + a_0 * xa2[0],
            da[3] + a_0 * xa3[0],
        ];
        db = [
            db[0] + b_0 * xb0[0],
            db[1] + b_0 * xb1[0],
            db[2] + b_0 * xb2[0],
            db[3] + b_0 * xb3[0],
        ];
        dc = [
            dc[0] + c_0 * xc0[0],
            dc[1] + c_0 * xc1[0],
            dc[2] + c_0 * xc2[0],
            dc[3] + c_0 * xc3[0],
        ];

        let a_1 = aa[1];
        let b_1 = ab[1];
        let c_1 = ac[1];
        da = [
            da[0] + a_1 * xa0[1],
            da[1] + a_1 * xa1[1],
            da[2] + a_1 * xa2[1],
            da[3] + a_1 * xa3[1],
        ];
        db = [
            db[0] + b_1 * xb0[1],
            db[1] + b_1 * xb1[1],
            db[2] + b_1 * xb2[1],
            db[3] + b_1 * xb3[1],
        ];
        dc = [
            dc[0] + c_1 * xc0[1],
            dc[1] + c_1 * xc1[1],
            dc[2] + c_1 * xc2[1],
            dc[3] + c_1 * xc3[1],
        ];
    }
    (da, db, dc)
}

/// Paired four-packet exact channel-order (`0..32`) dot products for two
/// organisms simultaneously: `([a·x0..a·x3], [b·y0..b·y3])`.
///
/// Interleaving two organisms' 4-packet dot products exposes 4 independent
/// NEON `fadd.2d` dependency chains (saturating all 4 FP add pipelines on
/// Apple Silicon while overlapping both organisms' L2 composition loads) while
/// summing every single dot product strictly in channel order `0..32`
/// (0-ULP bit-identical to two separate [`dot4_channels`] calls).
#[inline(always)]
#[expect(
    clippy::too_many_arguments,
    reason = "private 2-organism × 4-packet exact channel-order dot product kernel"
)]
fn dot4_channels_pair(
    aff_a: &[f64; CHANNELS],
    a0: &[f64; CHANNELS],
    a1: &[f64; CHANNELS],
    a2: &[f64; CHANNELS],
    a3: &[f64; CHANNELS],
    aff_b: &[f64; CHANNELS],
    b0: &[f64; CHANNELS],
    b1: &[f64; CHANNELS],
    b2: &[f64; CHANNELS],
    b3: &[f64; CHANNELS],
) -> ([f64; 4], [f64; 4]) {
    let mut da = [0.0_f64; 4];
    let mut db = [0.0_f64; 4];
    for ((((&aa, &x0), &x1), (&x2, &x3)), (((&ab, &y0), &y1), (&y2, &y3))) in aff_a
        .as_chunks::<2>()
        .0
        .iter()
        .zip(a0.as_chunks::<2>().0)
        .zip(a1.as_chunks::<2>().0)
        .zip(a2.as_chunks::<2>().0.iter().zip(a3.as_chunks::<2>().0))
        .zip(
            aff_b
                .as_chunks::<2>()
                .0
                .iter()
                .zip(b0.as_chunks::<2>().0)
                .zip(b1.as_chunks::<2>().0)
                .zip(b2.as_chunks::<2>().0.iter().zip(b3.as_chunks::<2>().0)),
        )
    {
        let a_0 = aa[0];
        let b_0 = ab[0];
        da = [
            da[0] + a_0 * x0[0],
            da[1] + a_0 * x1[0],
            da[2] + a_0 * x2[0],
            da[3] + a_0 * x3[0],
        ];
        db = [
            db[0] + b_0 * y0[0],
            db[1] + b_0 * y1[0],
            db[2] + b_0 * y2[0],
            db[3] + b_0 * y3[0],
        ];

        let a_1 = aa[1];
        let b_1 = ab[1];
        da = [
            da[0] + a_1 * x0[1],
            da[1] + a_1 * x1[1],
            da[2] + a_1 * x2[1],
            da[3] + a_1 * x3[1],
        ];
        db = [
            db[0] + b_1 * y0[1],
            db[1] + b_1 * y1[1],
            db[2] + b_1 * y2[1],
            db[3] + b_1 * y3[1],
        ];
    }
    (da, db)
}

/// Four-packet exact channel-order (`0..32`) dot products `a · c_k` for
/// `k ∈ 0..4`. Chunking by 4 channels lets LLVM's SLP vectorizer emit pure
/// 2-wide NEON `fmul.2d` + `fadd.2d` across packets `(c0, c1)` and `(c2, c3)`
/// with zero scalar lane-extraction chains while preserving exact left-to-right
/// IEEE-754 summation per packet.
#[inline(always)]
fn dot4_channels(
    aff: &[f64; CHANNELS],
    c0: &[f64; CHANNELS],
    c1: &[f64; CHANNELS],
    c2: &[f64; CHANNELS],
    c3: &[f64; CHANNELS],
) -> [f64; 4] {
    let mut d = [0.0_f64; 4];
    for ((((&a, &x), &y), &z), &w) in aff
        .as_chunks::<4>()
        .0
        .iter()
        .zip(c0.as_chunks::<4>().0)
        .zip(c1.as_chunks::<4>().0)
        .zip(c2.as_chunks::<4>().0)
        .zip(c3.as_chunks::<4>().0)
    {
        for k in 0..4 {
            let ak = a[k];
            d = [
                d[0] + ak * x[k],
                d[1] + ak * y[k],
                d[2] + ak * z[k],
                d[3] + ak * w[k],
            ];
        }
    }
    d
}

/// The chemistry family this module implements.
pub const BOUNDED_AFFINITY_V1: &str = "bounded-affinity-v1";

/// The chemistry evaluation this module implements.
pub const PER_GRANTED_CELL_PACKET: &str = "per-granted-cell-packet";

/// The per-run chemistry constants of `bounded-affinity-v1` (§5.3: fixed
/// for a baseline run, not heritable).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Chemistry {
    maximum_efficiency: f64,
    gain: f64,
    threshold: f64,
    toxicity_sensitivity: f64,
    affinity_norm_limit: f64,
}

impl Chemistry {
    /// Constants `η_max ∈ (0, 1]`, gain `k ≥ 0`, discrimination threshold
    /// `b > 0`, toxicity sensitivity `κ > 0` and affinity norm limit in
    /// `(0, 1]`.
    ///
    /// # Errors
    /// [`CoreError::NumericalInvalid`] for a value outside its range.
    pub fn new(
        maximum_efficiency: f64,
        gain: f64,
        threshold: f64,
        toxicity_sensitivity: f64,
        affinity_norm_limit: f64,
    ) -> Result<Self, CoreError> {
        let checks = [
            (
                "chemistry.maximum_efficiency",
                maximum_efficiency,
                maximum_efficiency > 0.0 && maximum_efficiency <= 1.0,
            ),
            ("chemistry.affinity_gain", gain, gain >= 0.0),
            (
                "chemistry.discrimination_threshold",
                threshold,
                threshold > 0.0,
            ),
            (
                "chemistry.toxicity_sensitivity",
                toxicity_sensitivity,
                toxicity_sensitivity > 0.0,
            ),
            (
                "chemistry.affinity_norm_limit",
                affinity_norm_limit,
                affinity_norm_limit > 0.0 && affinity_norm_limit <= 1.0,
            ),
        ];
        for (quantity, value, admissible) in checks {
            if !value.is_finite() || !admissible {
                return Err(CoreError::NumericalInvalid {
                    quantity,
                    detail: format!("{value} is out of range"),
                });
            }
        }
        Ok(Self {
            maximum_efficiency,
            gain,
            threshold,
            toxicity_sensitivity,
            affinity_norm_limit,
        })
    }

    /// The constants of a validated configuration.
    ///
    /// # Errors
    /// [`CoreError::UnknownAlgorithm`] when the configuration names another
    /// chemistry family or evaluation; otherwise as [`Chemistry::new`].
    pub fn from_config(config: &ValidatedConfig) -> Result<Self, CoreError> {
        let chemistry = &config.config().chemistry;
        if chemistry.family != BOUNDED_AFFINITY_V1 {
            return Err(CoreError::UnknownAlgorithm {
                role: "chemistry.family",
                name: chemistry.family.clone(),
            });
        }
        if chemistry.chemistry_evaluation != PER_GRANTED_CELL_PACKET {
            return Err(CoreError::UnknownAlgorithm {
                role: "chemistry.chemistry_evaluation",
                name: chemistry.chemistry_evaluation.clone(),
            });
        }
        Self::new(
            chemistry.maximum_efficiency,
            chemistry.affinity_gain,
            chemistry.discrimination_threshold,
            chemistry.toxicity_sensitivity,
            chemistry.affinity_norm_limit,
        )
    }

    /// `κ`.
    #[must_use]
    pub const fn toxicity_sensitivity(&self) -> f64 {
        self.toxicity_sensitivity
    }

    /// The largest admitted affinity norm.
    #[must_use]
    pub const fn affinity_norm_limit(&self) -> f64 {
        self.affinity_norm_limit
    }

    /// These constants as a device's phase 6 takes them (FL-032).
    pub(crate) const fn settle_constants(&self) -> ChemistryConstants {
        ChemistryConstants {
            maximum_efficiency: self.maximum_efficiency,
            gain: self.gain,
            threshold: self.threshold,
            toxicity_sensitivity: self.toxicity_sensitivity,
            affinity_norm_limit: self.affinity_norm_limit,
        }
    }

    /// `η(z) = η_max tanh(k a·z − b)`, with the dot product summed in channel
    /// order.
    ///
    /// # Errors
    /// [`CoreError::NumericalInvalid`] for a nonfinite composition.
    #[inline]
    pub fn efficiency(
        &self,
        affinity: &Affinity,
        composition: &[f64; CHANNELS],
    ) -> Result<f64, CoreError> {
        self.efficiency_slice(&affinity.0, composition)
    }

    #[inline]
    fn efficiency_slice(
        &self,
        aff: &[f64; CHANNELS],
        composition: &[f64; CHANNELS],
    ) -> Result<f64, CoreError> {
        let mut dot = 0.0;
        for (a, z) in aff.iter().zip(composition) {
            dot += a * z;
        }
        let response =
            tanh(self.gain * dot - self.threshold).ok_or_else(|| err_nonfinite_dot(dot))?;
        Ok(self.maximum_efficiency * response)
    }

    /// Settle an organism's granted `packets` against its `budget`:
    /// evaluate `η` on each packet, then settle as
    /// [`settle_efficiencies`].
    ///
    /// # Errors
    /// As [`Chemistry::efficiency`] and [`settle_efficiencies`], or
    /// [`CoreError::AllocationFailed`] if staging more than four packets fails.
    pub fn settle(
        &self,
        affinity: &Affinity,
        packets: &[ChemicalPacket],
        budget: &mut EnergyBudget,
    ) -> Result<UptakeSettlement, CoreError> {
        let mut efficiencies = [(0.0, 0.0); 4];
        let mut scored = Vec::new();
        let list: &mut [(f64, f64)] = if packets.len() == 4 {
            let [d0, d1, d2, d3] = dot4_channels(
                &affinity.0,
                &packets[0].composition,
                &packets[1].composition,
                &packets[2].composition,
                &packets[3].composition,
            );
            let args = [
                self.gain * d0 - self.threshold,
                self.gain * d1 - self.threshold,
                self.gain * d2 - self.threshold,
                self.gain * d3 - self.threshold,
            ];
            let responses = match tanh_4(args) {
                Some(r) => r,
                None => [
                    tanh(args[0]).ok_or_else(|| err_nonfinite_dot(d0))?,
                    tanh(args[1]).ok_or_else(|| err_nonfinite_dot(d1))?,
                    tanh(args[2]).ok_or_else(|| err_nonfinite_dot(d2))?,
                    tanh(args[3]).ok_or_else(|| err_nonfinite_dot(d3))?,
                ],
            };
            let max_eff = self.maximum_efficiency;
            efficiencies = [
                (packets[0].granted, max_eff * responses[0]),
                (packets[1].granted, max_eff * responses[1]),
                (packets[2].granted, max_eff * responses[2]),
                (packets[3].granted, max_eff * responses[3]),
            ];
            &mut efficiencies
        } else if packets.len() <= efficiencies.len() {
            for (slot, packet) in efficiencies.iter_mut().zip(packets) {
                *slot = (
                    packet.granted,
                    self.efficiency(affinity, &packet.composition)?,
                );
            }
            &mut efficiencies[..packets.len()]
        } else {
            scored
                .try_reserve_exact(packets.len())
                .map_err(|_| err_scored_alloc(packets.len()))?;
            for packet in packets {
                scored.push((
                    packet.granted,
                    self.efficiency(affinity, &packet.composition)?,
                ));
            }
            &mut scored
        };
        settle_efficiencies_trusted(self.toxicity_sensitivity, list, budget)
    }

    /// Zero-copy counterpart to [`Chemistry::settle`] where each packet holds
    /// `(granted, composition_index)` into a deduplicated per-cell `compositions`
    /// table, eliminating per-packet 256-byte composition copies while computing
    /// bit-identical efficiencies and settlement.
    ///
    /// # Errors
    /// [`CoreError::LayoutMismatch`] if any `composition_index` is out of bounds;
    /// otherwise as [`Chemistry::settle`].
    #[inline]
    pub(crate) fn settle_indexed(
        &self,
        affinity: &Affinity,
        packets: &[(f64, u32)],
        compositions: &[[f64; CHANNELS]],
        budget: &mut EnergyBudget,
    ) -> Result<UptakeSettlement, CoreError> {
        self.settle_indexed_slice(&affinity.0, packets, compositions, budget)
    }

    /// Borrowed-slice counterpart to [`Chemistry::settle_indexed`] avoiding
    /// 256-byte affinity stack copies when the organism's affinity is already
    /// validated and unrotated.
    ///
    /// # Errors
    /// As [`Chemistry::settle_indexed`].
    #[inline]
    pub(crate) fn settle_indexed_slice(
        &self,
        aff: &[f64; CHANNELS],
        packets: &[(f64, u32)],
        compositions: &[[f64; CHANNELS]],
        budget: &mut EnergyBudget,
    ) -> Result<UptakeSettlement, CoreError> {
        if let &[p0, p1, p2, p3] = packets
            && let (Some(c0), Some(c1), Some(c2), Some(c3)) = (
                compositions.get(p0.1 as usize),
                compositions.get(p1.1 as usize),
                compositions.get(p2.1 as usize),
                compositions.get(p3.1 as usize),
            )
        {
            let [d0, d1, d2, d3] = dot4_channels(aff, c0, c1, c2, c3);
            let args = [
                self.gain * d0 - self.threshold,
                self.gain * d1 - self.threshold,
                self.gain * d2 - self.threshold,
                self.gain * d3 - self.threshold,
            ];
            let responses = match tanh_4(args) {
                Some(r) => r,
                None => [
                    tanh(args[0]).ok_or_else(|| err_nonfinite_dot(d0))?,
                    tanh(args[1]).ok_or_else(|| err_nonfinite_dot(d1))?,
                    tanh(args[2]).ok_or_else(|| err_nonfinite_dot(d2))?,
                    tanh(args[3]).ok_or_else(|| err_nonfinite_dot(d3))?,
                ],
            };
            let max_eff = self.maximum_efficiency;
            return settle_4_efficiencies_trusted(
                self.toxicity_sensitivity,
                [p0.0, p1.0, p2.0, p3.0],
                [
                    max_eff * responses[0],
                    max_eff * responses[1],
                    max_eff * responses[2],
                    max_eff * responses[3],
                ],
                budget,
            );
        }
        self.settle_indexed_slice_general(aff, packets, compositions, budget)
    }

    #[cold]
    fn settle_indexed_slice_general(
        &self,
        aff: &[f64; CHANNELS],
        packets: &[(f64, u32)],
        compositions: &[[f64; CHANNELS]],
        budget: &mut EnergyBudget,
    ) -> Result<UptakeSettlement, CoreError> {
        let mut efficiencies = [(0.0, 0.0); 4];
        let mut scored = Vec::new();
        let list: &mut [(f64, f64)] = if packets.len() <= efficiencies.len() {
            for (slot, &(granted, comp_idx)) in efficiencies.iter_mut().zip(packets) {
                let comp = compositions
                    .get(comp_idx as usize)
                    .ok_or_else(|| err_comp_oob(comp_idx, compositions.len()))?;
                *slot = (granted, self.efficiency_slice(aff, comp)?);
            }
            &mut efficiencies[..packets.len()]
        } else {
            scored
                .try_reserve_exact(packets.len())
                .map_err(|_| err_scored_alloc(packets.len()))?;
            for &(granted, comp_idx) in packets {
                let comp = compositions
                    .get(comp_idx as usize)
                    .ok_or_else(|| err_comp_oob(comp_idx, compositions.len()))?;
                scored.push((granted, self.efficiency_slice(aff, comp)?));
            }
            &mut scored
        };
        settle_efficiencies_trusted(self.toxicity_sensitivity, list, budget)
    }

    /// Settle one organism with `0..=4` granted packets directly from exact
    /// precomputed channel-order (`0..32`) dot products `a · z_k`, where
    /// unused packet slots carry `u32::MAX` in `cells`.
    ///
    /// Bit-identical (0 ULP) to [`Chemistry::settle`] on the corresponding
    /// packet list.
    ///
    /// # Errors
    /// As [`Chemistry::settle`].
    #[inline(always)]
    pub(crate) fn settle_from_dots_4(
        &self,
        dots: [f64; 4],
        grants: [f64; 4],
        cells: [u32; 4],
        budget: &mut EnergyBudget,
    ) -> Result<UptakeSettlement, CoreError> {
        if cells[0] != u32::MAX
            && cells[1] != u32::MAX
            && cells[2] != u32::MAX
            && cells[3] != u32::MAX
        {
            let max_eff = self.maximum_efficiency;
            let args = [
                self.gain * dots[0] - self.threshold,
                self.gain * dots[1] - self.threshold,
                self.gain * dots[2] - self.threshold,
                self.gain * dots[3] - self.threshold,
            ];
            let resp = match tanh_4(args) {
                Some(r) => r,
                None => eval_tanh_4_fallback(args, dots)?,
            };
            return settle_4_efficiencies_trusted(
                self.toxicity_sensitivity,
                grants,
                [
                    max_eff * resp[0],
                    max_eff * resp[1],
                    max_eff * resp[2],
                    max_eff * resp[3],
                ],
                budget,
            );
        }
        self.settle_from_dots_partial(dots, grants, cells, budget)
    }

    #[cold]
    #[inline(never)]
    fn settle_from_dots_partial(
        &self,
        dots: [f64; 4],
        grants: [f64; 4],
        cells: [u32; 4],
        budget: &mut EnergyBudget,
    ) -> Result<UptakeSettlement, CoreError> {
        let mut pairs = [(0.0_f64, 0.0_f64); 4];
        let mut count = 0_usize;
        for k in 0..4 {
            if cells[k] == u32::MAX {
                continue;
            }
            let arg = self.gain * dots[k] - self.threshold;
            let response = tanh(arg).ok_or_else(|| err_nonfinite_dot(dots[k]))?;
            pairs[count] = (grants[k], self.maximum_efficiency * response);
            count += 1;
        }
        settle_efficiencies_trusted(self.toxicity_sensitivity, &pairs[..count], budget)
    }

    #[inline(always)]
    fn settle_one_4_ref(
        &self,
        input: &Org4Input<'_, '_>,
        dots: [f64; 4],
    ) -> Result<(UptakeSettlement, EnergyBudget), CoreError> {
        let max_eff = self.maximum_efficiency;
        let args = [
            self.gain * dots[0] - self.threshold,
            self.gain * dots[1] - self.threshold,
            self.gain * dots[2] - self.threshold,
            self.gain * dots[3] - self.threshold,
        ];
        let resp = match tanh_4(args) {
            Some(r) => r,
            None => eval_tanh_4_fallback(args, dots)?,
        };
        let mut bud = input.budget;
        let settle = settle_4_efficiencies_trusted(
            self.toxicity_sensitivity,
            input.grants,
            [
                max_eff * resp[0],
                max_eff * resp[1],
                max_eff * resp[2],
                max_eff * resp[3],
            ],
            &mut bud,
        )?;
        Ok((settle, bud))
    }

    /// Settle three 4-packet organisms simultaneously given already-resolved
    /// composition references, writing directly into `out` while preserving
    /// 0-ULP bit-exact identity with three sequential
    /// [`Chemistry::settle_indexed_slice`] calls.
    ///
    /// # Errors
    /// Returns the first error encountered in organism `0`, then `1`, then `2`,
    /// matching sequential evaluation. On error, `out` is left unchanged.
    #[inline(never)]
    pub(crate) fn settle_triple_4_refs_into(
        &self,
        inputs: &[Org4Input<'_, '_>; 3],
        out: &mut [(UptakeSettlement, EnergyBudget); 3],
    ) -> Result<(), CoreError> {
        let (da, db, dc) = dot4_channels_triple(&inputs[0], &inputs[1], &inputs[2]);
        let res_a = self.settle_one_4_ref(&inputs[0], da)?;
        let res_b = self.settle_one_4_ref(&inputs[1], db)?;
        let res_c = self.settle_one_4_ref(&inputs[2], dc)?;
        out[0] = res_a;
        out[1] = res_b;
        out[2] = res_c;
        Ok(())
    }

    /// Settle two 4-packet organisms simultaneously given already-resolved
    /// composition references, writing directly into `(out_a, out_b)` to avoid
    /// 88-byte return struct copies while preserving 0-ULP bit-exact identity
    /// with two sequential [`Chemistry::settle_indexed_slice`] calls.
    ///
    /// # Errors
    /// Returns the first error encountered in organism A before organism B,
    /// matching sequential evaluation.
    #[inline(never)]
    #[expect(
        clippy::too_many_arguments,
        reason = "paired 2-organism chemistry settlement writing both outcomes in place"
    )]
    pub(crate) fn settle_pair_4_refs_into(
        &self,
        aff_a: &[f64; CHANNELS],
        grants_a: [f64; 4],
        comps_a: [&[f64; CHANNELS]; 4],
        budget_a: EnergyBudget,
        aff_b: &[f64; CHANNELS],
        grants_b: [f64; 4],
        comps_b: [&[f64; CHANNELS]; 4],
        budget_b: EnergyBudget,
        out_a: &mut (UptakeSettlement, EnergyBudget),
        out_b: &mut (UptakeSettlement, EnergyBudget),
    ) -> Result<(), CoreError> {
        let (da, db) = dot4_channels_pair(
            aff_a, comps_a[0], comps_a[1], comps_a[2], comps_a[3], aff_b, comps_b[0], comps_b[1],
            comps_b[2], comps_b[3],
        );
        let max_eff = self.maximum_efficiency;
        let args_a = [
            self.gain * da[0] - self.threshold,
            self.gain * da[1] - self.threshold,
            self.gain * da[2] - self.threshold,
            self.gain * da[3] - self.threshold,
        ];
        let resp_a = match tanh_4(args_a) {
            Some(r) => r,
            None => eval_tanh_4_fallback(args_a, da)?,
        };
        let mut bud_a = budget_a;
        let settle_a = settle_4_efficiencies_trusted(
            self.toxicity_sensitivity,
            grants_a,
            [
                max_eff * resp_a[0],
                max_eff * resp_a[1],
                max_eff * resp_a[2],
                max_eff * resp_a[3],
            ],
            &mut bud_a,
        )?;

        let args_b = [
            self.gain * db[0] - self.threshold,
            self.gain * db[1] - self.threshold,
            self.gain * db[2] - self.threshold,
            self.gain * db[3] - self.threshold,
        ];
        let resp_b = match tanh_4(args_b) {
            Some(r) => r,
            None => eval_tanh_4_fallback(args_b, db)?,
        };
        let mut bud_b = budget_b;
        let settle_b = settle_4_efficiencies_trusted(
            self.toxicity_sensitivity,
            grants_b,
            [
                max_eff * resp_b[0],
                max_eff * resp_b[1],
                max_eff * resp_b[2],
                max_eff * resp_b[3],
            ],
            &mut bud_b,
        )?;

        *out_a = (settle_a, bud_a);
        *out_b = (settle_b, bud_b);
        Ok(())
    }

    /// Settle two 4-packet organisms simultaneously given already-resolved
    /// composition references.
    ///
    /// # Errors
    /// Returns the first error encountered in organism A before organism B,
    /// matching sequential evaluation.
    #[cfg(test)]
    #[inline]
    #[expect(
        clippy::too_many_arguments,
        reason = "paired 2-organism chemistry settlement taking both organisms' affinities, grants, compositions, and budgets"
    )]
    pub(crate) fn settle_pair_4_refs(
        &self,
        aff_a: &[f64; CHANNELS],
        grants_a: [f64; 4],
        comps_a: [&[f64; CHANNELS]; 4],
        budget_a: &mut EnergyBudget,
        aff_b: &[f64; CHANNELS],
        grants_b: [f64; 4],
        comps_b: [&[f64; CHANNELS]; 4],
        budget_b: &mut EnergyBudget,
    ) -> Result<(UptakeSettlement, UptakeSettlement), CoreError> {
        let placeholder = UptakeSettlement {
            absorbed: 0.0,
            gain: 0.0,
            toxicity: Payment {
                requested: 0.0,
                paid: 0.0,
            },
        };
        let mut out_a = (placeholder, *budget_a);
        let mut out_b = (placeholder, *budget_b);
        self.settle_pair_4_refs_into(
            aff_a, grants_a, comps_a, *budget_a, aff_b, grants_b, comps_b, *budget_b, &mut out_a,
            &mut out_b,
        )?;
        *budget_a = out_a.1;
        *budget_b = out_b.1;
        Ok((out_a.0, out_b.0))
    }

    /// Settle two 4-packet organisms simultaneously against a deduplicated
    /// `compositions` table, interleaving their exact channel-order dot
    /// products via [`dot4_channels_pair`] to saturate all 4 FP add pipelines
    /// while preserving 0-ULP bit-exact identity with two sequential
    /// [`Chemistry::settle_indexed_slice`] calls.
    ///
    /// # Errors
    /// Returns the first error encountered in organism A before organism B,
    /// matching sequential evaluation.
    #[cfg(test)]
    #[inline]
    #[expect(
        clippy::too_many_arguments,
        reason = "paired 2-organism chemistry settlement taking both organisms' affinities, packets, and budgets"
    )]
    pub(crate) fn settle_indexed_pair_4(
        &self,
        aff_a: &[f64; CHANNELS],
        packets_a: [(f64, u32); 4],
        budget_a: &mut EnergyBudget,
        aff_b: &[f64; CHANNELS],
        packets_b: [(f64, u32); 4],
        budget_b: &mut EnergyBudget,
        compositions: &[[f64; CHANNELS]],
    ) -> Result<(UptakeSettlement, UptakeSettlement), CoreError> {
        let a0 = compositions
            .get(packets_a[0].1 as usize)
            .ok_or_else(|| err_comp_oob(packets_a[0].1, compositions.len()))?;
        let a1 = compositions
            .get(packets_a[1].1 as usize)
            .ok_or_else(|| err_comp_oob(packets_a[1].1, compositions.len()))?;
        let a2 = compositions
            .get(packets_a[2].1 as usize)
            .ok_or_else(|| err_comp_oob(packets_a[2].1, compositions.len()))?;
        let a3 = compositions
            .get(packets_a[3].1 as usize)
            .ok_or_else(|| err_comp_oob(packets_a[3].1, compositions.len()))?;
        let b0 = compositions
            .get(packets_b[0].1 as usize)
            .ok_or_else(|| err_comp_oob(packets_b[0].1, compositions.len()))?;
        let b1 = compositions
            .get(packets_b[1].1 as usize)
            .ok_or_else(|| err_comp_oob(packets_b[1].1, compositions.len()))?;
        let b2 = compositions
            .get(packets_b[2].1 as usize)
            .ok_or_else(|| err_comp_oob(packets_b[2].1, compositions.len()))?;
        let b3 = compositions
            .get(packets_b[3].1 as usize)
            .ok_or_else(|| err_comp_oob(packets_b[3].1, compositions.len()))?;

        self.settle_pair_4_refs(
            aff_a,
            [
                packets_a[0].0,
                packets_a[1].0,
                packets_a[2].0,
                packets_a[3].0,
            ],
            [a0, a1, a2, a3],
            budget_a,
            aff_b,
            [
                packets_b[0].0,
                packets_b[1].0,
                packets_b[2].0,
                packets_b[3].0,
            ],
            [b0, b1, b2, b3],
            budget_b,
        )
    }
}

#[cold]
#[inline(never)]
fn eval_tanh_4_fallback(args: [f64; 4], dots: [f64; 4]) -> Result<[f64; 4], CoreError> {
    Ok([
        tanh(args[0]).ok_or_else(|| err_nonfinite_dot(dots[0]))?,
        tanh(args[1]).ok_or_else(|| err_nonfinite_dot(dots[1]))?,
        tanh(args[2]).ok_or_else(|| err_nonfinite_dot(dots[2]))?,
        tanh(args[3]).ok_or_else(|| err_nonfinite_dot(dots[3]))?,
    ])
}

/// A heritable affinity direction `a` with `||a||₂` at most the run's limit,
/// checked in F64 (§5.3).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Affinity([f64; CHANNELS]);

impl Affinity {
    /// The affinity `direction`, which must lie within `chemistry`'s norm
    /// limit.
    ///
    /// # Errors
    /// [`CoreError::NumericalInvalid`] for a nonfinite component or a norm
    /// above the limit.
    pub fn new(direction: [f64; CHANNELS], chemistry: &Chemistry) -> Result<Self, CoreError> {
        let mut squared = 0.0;
        for component in direction {
            if !component.is_finite() {
                return Err(CoreError::NumericalInvalid {
                    quantity: "affinity direction",
                    detail: format!("component {component} is not finite"),
                });
            }
            squared += component * component;
        }
        let limit = chemistry.affinity_norm_limit;
        let bound = limit * limit;
        let exceeds = if bound >= f64::MIN_POSITIVE {
            squared > bound
        } else if direction.iter().any(|&c| c.abs() > limit) {
            true
        } else {
            const UP_MID: f64 = f64::from_bits((1023_u64 + 530) << 52);
            const UP_TINY: f64 = f64::from_bits((1023_u64 + 1020) << 52);
            let up = if limit >= 1.0e-300 { UP_MID } else { UP_TINY };
            let s_limit = limit * up;
            let s_squared: f64 = direction
                .iter()
                .map(|&c| {
                    let sc = c * up;
                    sc * sc
                })
                .sum();
            s_squared > s_limit * s_limit
        };
        if exceeds {
            return Err(CoreError::NumericalInvalid {
                quantity: "affinity direction",
                detail: format!("||a||² = {squared} exceeds the limit {limit}²"),
            });
        }
        Ok(Self(direction))
    }

    /// Construct from traits already verified against a bound at or below
    /// `chemistry.affinity_norm_limit`.
    #[must_use]
    pub(crate) const fn trusted(direction: [f64; CHANNELS]) -> Self {
        Self(direction)
    }

    /// The direction.
    #[must_use]
    pub const fn direction(&self) -> &[f64; CHANNELS] {
        &self.0
    }
}

/// One granted cell packet as chemistry sees it.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ChemicalPacket {
    /// `u_c`, the granted energy.
    pub granted: f64,
    /// `z_c`, the cell's composition when the grant was resolved.
    pub composition: [f64; CHANNELS],
}

/// The composition `z_c = m_c / e_c` of `cell` in `field`, in F64 from the
/// exact F32 values. An empty cell is neutral. The moments are read in one
/// pass ([`FieldState::cell_at`]): phases 6 and 7 compute one composition
/// per granted packet.
///
/// # Errors
/// [`CoreError::LayoutMismatch`] when `cell` is not in `field`.
pub fn composition(field: &FieldState, cell: usize) -> Result<[f64; CHANNELS], CoreError> {
    let missing = || CoreError::LayoutMismatch {
        buffer: "field",
        detail: format!("cell {cell} is not in this field"),
    };
    let energy = f64::from(*field.energy().get(cell).ok_or_else(missing)?);
    let mut z = [0.0; CHANNELS];
    if energy > 0.0 {
        let values = field.cell_at(cell).ok_or_else(missing)?;
        for (slot, &moment) in z.iter_mut().zip(&values.moments) {
            *slot = f64::from(moment) / energy;
        }
    }
    Ok(z)
}

/// One organism's uptake settlement.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct UptakeSettlement {
    /// `U = Σ_c u_c`, the energy the field gave up.
    pub absorbed: f64,
    /// `G = Σ_c max(η_c, 0) u_c`.
    pub gain: f64,
    /// Requested toxicity `T_req` and actual toxicity `T = min(T_req, E + G)`.
    pub toxicity: Payment,
}

impl UptakeSettlement {
    /// `G − T`, the organism's net change.
    #[must_use]
    pub fn net(&self) -> f64 {
        self.gain - self.toxicity.paid
    }

    /// `U − G + T`, the dissipation.
    #[must_use]
    pub fn dissipated(&self) -> f64 {
        (self.absorbed - self.gain) + self.toxicity.paid
    }

    /// Record this settlement: an uptake transfer of `U` that credits `G`
    /// (its loss `U − G` is charged to `uptake-inefficiency`), and the actual
    /// toxicity `T`.
    ///
    /// # Errors
    /// As [`Ledger::transfer`] and [`Ledger::record`].
    #[inline]
    pub fn record(&self, ledger: &mut impl Ledger) -> Result<(), CoreError> {
        if self.absorbed != 0.0 || self.gain != 0.0 {
            ledger.transfer(Transfer::Uptake, self.absorbed, self.gain)?;
        }
        if self.toxicity.paid != 0.0 {
            ledger.record(Flow::Toxicity, self.toxicity.paid)?;
        }
        Ok(())
    }
}

/// Settle granted packets `(u_c, η_c)` against `budget` with toxicity
/// sensitivity `κ`. The gain `G` is credited first and the requested
/// toxicity is then paid, so the budget bounds it by `E + G` (§8.2: an
/// organism alive at the start of a tick absorbs before it pays). Sums run
/// in packet order and are compensated.
///
/// # Errors
/// - [`CoreError::NumericalInvalid`] for a negative or nonfinite grant, an
///   efficiency outside `[−1, 1]`, or a nonpositive or nonfinite `κ`.
/// - [`CoreError::StateConflict`] when the budget is already exhausted and
///   there is a gain to credit.
#[inline]
pub fn settle_efficiencies(
    toxicity_sensitivity: f64,
    packets: &[(f64, f64)],
    budget: &mut EnergyBudget,
) -> Result<UptakeSettlement, CoreError> {
    if !toxicity_sensitivity.is_finite() || toxicity_sensitivity <= 0.0 {
        return Err(err_invalid_kappa(toxicity_sensitivity));
    }
    settle_efficiencies_trusted(toxicity_sensitivity, packets, budget)
}

#[cold]
#[inline(never)]
fn find_invalid_4_packet_err(grants: [f64; 4], efficiencies: [f64; 4]) -> CoreError {
    for k in 0..4 {
        let g = grants[k];
        if !(0.0..f64::INFINITY).contains(&g) {
            return err_invalid_grant(g);
        }
        let e = efficiencies[k];
        if !(-1.0..=1.0).contains(&e) {
            return err_invalid_efficiency(e);
        }
    }
    err_invalid_grant(f64::NAN)
}

/// Nonnegative Neumaier compensated step, bit-identical to
/// [`CompensatedSum::add`] whenever `sum >= 0.0` and `value >= 0.0` (so
/// `sum.abs() >= value.abs()` reduces to `sum >= value` without `fabs`).
#[inline(always)]
fn neumaier_add_nonneg(sum: &mut f64, comp: &mut f64, value: f64) {
    let s = *sum;
    let total = s + value;
    *comp += if s >= value {
        (s - total) + value
    } else {
        (value - total) + s
    };
    *sum = total;
}

#[inline(always)]
fn settle_4_efficiencies_trusted(
    toxicity_sensitivity: f64,
    grants: [f64; 4],
    efficiencies: [f64; 4],
    budget: &mut EnergyBudget,
) -> Result<UptakeSettlement, CoreError> {
    const INF_BITS: u64 = f64::INFINITY.to_bits();
    let max_grant_bits = (grants[0] + 0.0)
        .to_bits()
        .max((grants[1] + 0.0).to_bits())
        .max((grants[2] + 0.0).to_bits())
        .max((grants[3] + 0.0).to_bits());
    let valid = (max_grant_bits < INF_BITS)
        & (efficiencies[0].abs() <= 1.0)
        & (efficiencies[1].abs() <= 1.0)
        & (efficiencies[2].abs() <= 1.0)
        & (efficiencies[3].abs() <= 1.0);
    if !valid {
        return Err(find_invalid_4_packet_err(grants, efficiencies));
    }

    // For finite `x >= 0.0`, `CompensatedSum::ZERO.add(x)` produces
    // `sum = 0.0 + x` and `comp = 0.0` bit-for-bit across all values including
    // `-0.0`, `+0.0`, subnormals, and `f64::MAX`.
    let mut abs_sum = grants[0] + 0.0;
    let mut abs_comp = 0.0_f64;
    let mut gain_sum = (efficiencies[0].max(0.0) * grants[0]) + 0.0;
    let mut gain_comp = 0.0_f64;
    let mut harm_sum = ((-efficiencies[0]).max(0.0) * grants[0]) + 0.0;
    let mut harm_comp = 0.0_f64;

    for k in 1..4 {
        let granted = grants[k];
        let efficiency = efficiencies[k];
        neumaier_add_nonneg(&mut abs_sum, &mut abs_comp, granted);
        neumaier_add_nonneg(&mut gain_sum, &mut gain_comp, efficiency.max(0.0) * granted);
        neumaier_add_nonneg(
            &mut harm_sum,
            &mut harm_comp,
            (-efficiency).max(0.0) * granted,
        );
    }

    let gain = gain_sum + gain_comp;
    let requested_toxicity = toxicity_sensitivity * (harm_sum + harm_comp);
    if gain > 0.0 {
        budget.credit(gain)?;
    }
    let toxicity = budget.pay(requested_toxicity)?;
    Ok(UptakeSettlement {
        absorbed: abs_sum + abs_comp,
        gain,
        toxicity,
    })
}

#[inline]
fn settle_efficiencies_trusted(
    toxicity_sensitivity: f64,
    packets: &[(f64, f64)],
    budget: &mut EnergyBudget,
) -> Result<UptakeSettlement, CoreError> {
    let (mut absorbed, mut gain, mut harm) = (
        CompensatedSum::ZERO,
        CompensatedSum::ZERO,
        CompensatedSum::ZERO,
    );
    for &(granted, efficiency) in packets {
        if !granted.is_finite() || granted < 0.0 {
            return Err(err_invalid_grant(granted));
        }
        if !(-1.0..=1.0).contains(&efficiency) {
            return Err(err_invalid_efficiency(efficiency));
        }
        absorbed.add(granted);
        gain.add(efficiency.max(0.0) * granted);
        harm.add((-efficiency).max(0.0) * granted);
    }
    let gain = gain.value();
    let requested_toxicity = toxicity_sensitivity * harm.value();
    if gain > 0.0 {
        budget.credit(gain)?;
    }
    let toxicity = budget.pay(requested_toxicity)?;
    Ok(UptakeSettlement {
        absorbed: absorbed.value(),
        gain,
        toxicity,
    })
}

/// Effective chemical affinity `a_eff` of an organism (`V2-11` / `V2-12` seam).
///
/// Returns `*traits.affinity()` when `epigenetic-recurrence` or
/// `affinity_rotation_enabled` is disabled, or when `recurrent_state_h0 == 0.0`.
/// When active, rotates the active Carrier-0 channels (`0..active_carrier0_channels`,
/// `32` single-carrier or `24` under `V2-15`) in the `(a, J a)` symplectic plane
/// by `(π / 2) · h_0` via [`flife_neural::rotate_epigenetic_affinity`]
/// (guarding negative `h_0` through `normalize_turns(0.25 * h_0)` and enforcing
/// exact left-fold `‖a_eff‖₂² <= affinity_norm_limit²`).
///
/// Uptake (CPU Reference and `SettleBackend` `ChemistryOrganism`), corpse lysis
/// (`-a_eff` / `J a_eff`), obligate symplectic waste (`J a_eff`), and
/// [`LocalChemistry`](crate::LocalChemistry) all share this entry point so the
/// 2nd-Law rule `a_eff · J a_eff == 0` holds for every cell type.
///
/// # Errors
/// [`CoreError::NumericalInvalid`] if `recurrent_state_h0` is nonfinite or
/// outside `[-1, 1]`, or as [`flife_neural::rotate_epigenetic_affinity`].
pub fn effective_affinity(
    traits: &Traits,
    recurrent_state_h0: f32,
    rules: &V2Rules,
    affinity_norm_limit: f64,
) -> Result<[f64; CHANNELS], CoreError> {
    if !rules.affinity_rotation_enabled() || recurrent_state_h0 == 0.0 {
        return Ok(*traits.affinity());
    }
    flife_neural::rotate_epigenetic_affinity(
        traits.affinity(),
        recurrent_state_h0,
        rules.active_carrier0_channels(),
        affinity_norm_limit,
    )
}

/// Chemical direction deposited by a lysed corpse (`V2-11`, `lysis-recycling`)
/// over `0..active_carrier0_channels` (`32` on single-carrier fields, `24` on
/// `V2-15` dual-carrier Carrier 0), zeroing any trailing channels.
///
/// # Errors
/// [`CoreError::NumericalInvalid`] if `active_carrier0_channels > CHANNELS`,
/// `affinity` contains a nonfinite component, or symplectic rotation refuses
/// `affinity_norm_limit`.
pub fn corpse_affinity_direction(
    affinity: &[f64; CHANNELS],
    direction: CorpseDirection,
    active_carrier0_channels: usize,
    affinity_norm_limit: f64,
) -> Result<[f64; CHANNELS], CoreError> {
    if active_carrier0_channels > CHANNELS {
        return Err(CoreError::NumericalInvalid {
            quantity: "active carrier-0 channels",
            detail: format!("{active_carrier0_channels} exceeds {CHANNELS}"),
        });
    }
    match direction {
        CorpseDirection::GeneticAffinity => {
            if active_carrier0_channels == CHANNELS {
                for &src in affinity {
                    if !src.is_finite() {
                        return Err(CoreError::NumericalInvalid {
                            quantity: "corpse affinity direction",
                            detail: format!("component {src} is not finite"),
                        });
                    }
                }
                return Ok(affinity.map(|src| src + 0.0));
            }
            let mut out = [0.0_f64; CHANNELS];
            for (dst, &src) in out[..active_carrier0_channels]
                .iter_mut()
                .zip(&affinity[..active_carrier0_channels])
            {
                if !src.is_finite() {
                    return Err(CoreError::NumericalInvalid {
                        quantity: "corpse affinity direction",
                        detail: format!("component {src} is not finite"),
                    });
                }
                *dst = src + 0.0;
            }
            Ok(out)
        }
        CorpseDirection::NegatedAffinity => {
            let mut out = [0.0_f64; CHANNELS];
            for (dst, &src) in out[..active_carrier0_channels]
                .iter_mut()
                .zip(&affinity[..active_carrier0_channels])
            {
                if !src.is_finite() {
                    return Err(CoreError::NumericalInvalid {
                        quantity: "corpse affinity direction",
                        detail: format!("component {src} is not finite"),
                    });
                }
                *dst = if src == 0.0 { 0.0 } else { -src };
            }
            Ok(out)
        }
        CorpseDirection::SymplecticAffinity => {
            symplectic_rotate_channels(affinity, active_carrier0_channels, affinity_norm_limit)
        }
        CorpseDirection::Neutral => Ok([0.0_f64; CHANNELS]),
    }
}

/// Blend two chemical directions `(dir_a, w_a)` and `(dir_b, w_b)` into a single
/// unit-ball direction `(w_a * dir_a + w_b * dir_b) / (w_a + w_b)` (combining
/// Stage-1 toxicity lysis and Stage-6 viability-floor lysis into one deposit per
/// organism to respect single-deposit-per-organism semantics). Guarantees exact
/// identity when either weight is zero or directions match, and shrinks radially
/// if F64 left-fold rounding exceeds `affinity_norm_limit^2`.
///
/// # Errors
/// [`CoreError::NumericalInvalid`] if weights are negative/nonfinite or the
/// blended direction cannot fit inside `affinity_norm_limit`.
pub fn blend_lysis_directions(
    dir_a: &[f64; CHANNELS],
    weight_a: f64,
    dir_b: &[f64; CHANNELS],
    weight_b: f64,
    affinity_norm_limit: f64,
) -> Result<[f64; CHANNELS], CoreError> {
    if !weight_a.is_finite() || weight_a < 0.0 || !weight_b.is_finite() || weight_b < 0.0 {
        return Err(CoreError::NumericalInvalid {
            quantity: "lysis blend weights",
            detail: format!("({weight_a}, {weight_b}) must be finite and nonnegative"),
        });
    }
    if weight_b == 0.0 || dir_a == dir_b {
        return Ok(*dir_a);
    }
    if weight_a == 0.0 {
        return Ok(*dir_b);
    }
    let total = weight_a + weight_b;
    if !total.is_finite() || total <= 0.0 {
        return Err(CoreError::NumericalInvalid {
            quantity: "lysis blend total weight",
            detail: format!("{total} is not finite and positive"),
        });
    }
    let mut out = [0.0_f64; CHANNELS];
    for k in 0..CHANNELS {
        let v = (weight_a * dir_a[k] + weight_b * dir_b[k]) / total;
        out[k] = if v == 0.0 { 0.0 } else { v };
    }
    let bound = affinity_norm_limit * affinity_norm_limit;
    let mut norm_sq = 0.0_f64;
    for &c in &out {
        norm_sq += c * c;
    }
    if !norm_sq.is_finite() {
        return Err(CoreError::NumericalInvalid {
            quantity: "blended lysis direction",
            detail: "squared norm is not finite".to_owned(),
        });
    }
    if norm_sq > bound {
        let scale = affinity_norm_limit / norm_sq.sqrt();
        for c in &mut out {
            *c *= scale;
        }
        const SHRINK: f64 = 1.0 - f64::EPSILON * 0.5;
        for _ in 0..64 {
            let mut sq = 0.0_f64;
            for &c in &out {
                sq += c * c;
            }
            if sq <= bound {
                return Ok(out);
            }
            for c in &mut out {
                *c *= SHRINK;
            }
        }
        return Err(CoreError::NumericalInvalid {
            quantity: "blended lysis direction",
            detail: "failed to fit inside affinity norm limit".to_owned(),
        });
    }
    Ok(out)
}

/// Chemical direction `J a_eff` deposited by obligate symplectic metabolic waste
/// (`V2-11`, `symplectic-waste`) strictly into Carrier 0
/// (`0..active_carrier0_channels`, `32` single-carrier or `24` under `V2-15`),
/// guaranteeing `a_eff · J a_eff == 0` and exact left-fold
/// `‖J a_eff‖₂² <= affinity_norm_limit²`.
///
/// # Errors
/// As [`symplectic_rotate_channels`].
pub fn symplectic_waste_direction(
    affinity: &[f64; CHANNELS],
    active_carrier0_channels: usize,
    affinity_norm_limit: f64,
) -> Result<[f64; CHANNELS], CoreError> {
    symplectic_rotate_channels(affinity, active_carrier0_channels, affinity_norm_limit)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn settle_indexed_pair_4_matches_scalar_settle_bit_for_bit() {
        let chem = Chemistry::new(0.85, 3.2, 0.25, 1.4, 1.0).expect("valid chemistry");
        let mut aff_a = [0.0_f64; CHANNELS];
        let mut aff_b = [0.0_f64; CHANNELS];
        let mut norm_a = 0.0_f64;
        let mut norm_b = 0.0_f64;
        for c in 0..CHANNELS {
            aff_a[c] = ((c as f64) * 0.37 - 5.1).sin();
            aff_b[c] = ((c as f64) * 0.71 + 1.3).cos();
            norm_a += aff_a[c] * aff_a[c];
            norm_b += aff_b[c] * aff_b[c];
        }
        let scale_a = 0.9 / norm_a.sqrt();
        let scale_b = 0.85 / norm_b.sqrt();
        for c in 0..CHANNELS {
            aff_a[c] *= scale_a;
            aff_b[c] *= scale_b;
        }
        let affinity_a = Affinity::new(aff_a, &chem).expect("aff_a");
        let affinity_b = Affinity::new(aff_b, &chem).expect("aff_b");

        let mut comps = [[0.0_f64; CHANNELS]; 6];
        for (idx, comp) in comps.iter_mut().enumerate() {
            if idx == 0 {
                continue; // neutral zero cell
            }
            for (c, slot) in comp.iter_mut().enumerate() {
                *slot = (((idx * 31 + c * 17) as f64) * 0.23).sin() * 0.15;
            }
        }

        let pkts_a = [(0.125, 1_u32), (0.0, 0_u32), (0.375, 2_u32), (0.5, 3_u32)];
        let pkts_b = [(0.4, 4_u32), (0.2, 5_u32), (0.1, 1_u32), (0.3, 0_u32)];
        let chem_pkts_a: Vec<ChemicalPacket> = pkts_a
            .iter()
            .map(|&(granted, idx)| ChemicalPacket {
                granted,
                composition: comps[idx as usize],
            })
            .collect();
        let chem_pkts_b: Vec<ChemicalPacket> = pkts_b
            .iter()
            .map(|&(granted, idx)| ChemicalPacket {
                granted,
                composition: comps[idx as usize],
            })
            .collect();

        // Check both unclipped and toxicity-clipped budgets.
        for &(start_a, start_b) in &[(10.0, 10.0), (0.01, 5.0), (5.0, 0.005)] {
            let mut ref_ba = EnergyBudget::new(start_a).expect("ba");
            let mut ref_bb = EnergyBudget::new(start_b).expect("bb");
            let ref_sa = chem
                .settle(&affinity_a, &chem_pkts_a, &mut ref_ba)
                .expect("ref_sa");
            let ref_sb = chem
                .settle(&affinity_b, &chem_pkts_b, &mut ref_bb)
                .expect("ref_sb");

            let mut pair_ba = EnergyBudget::new(start_a).expect("pba");
            let mut pair_bb = EnergyBudget::new(start_b).expect("pbb");
            let (pair_sa, pair_sb) = chem
                .settle_indexed_pair_4(
                    &aff_a,
                    pkts_a,
                    &mut pair_ba,
                    &aff_b,
                    pkts_b,
                    &mut pair_bb,
                    &comps,
                )
                .expect("pair");

            assert_eq!(pair_sa.absorbed.to_bits(), ref_sa.absorbed.to_bits());
            assert_eq!(pair_sa.gain.to_bits(), ref_sa.gain.to_bits());
            assert_eq!(
                pair_sa.toxicity.requested.to_bits(),
                ref_sa.toxicity.requested.to_bits()
            );
            assert_eq!(
                pair_sa.toxicity.paid.to_bits(),
                ref_sa.toxicity.paid.to_bits()
            );
            assert_eq!(pair_ba.remaining().to_bits(), ref_ba.remaining().to_bits());

            assert_eq!(pair_sb.absorbed.to_bits(), ref_sb.absorbed.to_bits());
            assert_eq!(pair_sb.gain.to_bits(), ref_sb.gain.to_bits());
            assert_eq!(
                pair_sb.toxicity.requested.to_bits(),
                ref_sb.toxicity.requested.to_bits()
            );
            assert_eq!(
                pair_sb.toxicity.paid.to_bits(),
                ref_sb.toxicity.paid.to_bits()
            );
            assert_eq!(pair_bb.remaining().to_bits(), ref_bb.remaining().to_bits());
        }

        // Verify out-of-bounds index refusal reports organism A before organism B.
        let mut ba = EnergyBudget::new(1.0).expect("ba");
        let mut bb = EnergyBudget::new(1.0).expect("bb");
        let bad_a = [(0.1, 99_u32), (0.1, 0), (0.1, 0), (0.1, 0)];
        let bad_b = [(0.1, 88_u32), (0.1, 0), (0.1, 0), (0.1, 0)];
        let err = chem
            .settle_indexed_pair_4(&aff_a, bad_a, &mut ba, &aff_b, bad_b, &mut bb, &comps)
            .expect_err("oob must fail");
        assert!(format!("{err}").contains("99"));
    }

    #[test]
    fn settle_triple_4_refs_into_matches_scalar_settle_bit_for_bit() {
        let chem = Chemistry::new(0.85, 3.2, 0.25, 1.4, 1.0).expect("valid chemistry");
        let make_aff = |phase: f64, freq: f64, radius: f64| {
            let mut aff = [0.0_f64; CHANNELS];
            let mut norm_sq = 0.0_f64;
            for (c, slot) in aff.iter_mut().enumerate() {
                *slot = ((c as f64) * freq + phase).sin();
                norm_sq += *slot * *slot;
            }
            let scale = radius / norm_sq.sqrt();
            for slot in &mut aff {
                *slot *= scale;
            }
            aff
        };
        let aff_a = make_aff(-5.1, 0.37, 0.9);
        let aff_b = make_aff(1.3, 0.71, 0.85);
        let aff_c = make_aff(2.7, 1.13, 0.78);
        let affinity_a = Affinity::new(aff_a, &chem).expect("aff_a");
        let affinity_b = Affinity::new(aff_b, &chem).expect("aff_b");
        let affinity_c = Affinity::new(aff_c, &chem).expect("aff_c");

        let mut comps = [[0.0_f64; CHANNELS]; 8];
        for (idx, comp) in comps.iter_mut().enumerate() {
            if idx == 0 {
                continue;
            }
            for (c, slot) in comp.iter_mut().enumerate() {
                *slot = (((idx * 31 + c * 17) as f64) * 0.23).sin() * 0.15;
            }
        }

        let pkts_a = [(0.125, 1_u32), (0.0, 0_u32), (0.375, 2_u32), (0.5, 3_u32)];
        let pkts_b = [(0.4, 4_u32), (0.2, 5_u32), (0.1, 1_u32), (0.3, 0_u32)];
        let pkts_c = [(0.05, 6_u32), (0.65, 7_u32), (0.15, 2_u32), (0.25, 5_u32)];
        let to_chem = |pkts: [(f64, u32); 4]| -> Vec<ChemicalPacket> {
            pkts.iter()
                .map(|&(granted, idx)| ChemicalPacket {
                    granted,
                    composition: comps[idx as usize],
                })
                .collect()
        };
        let chem_pkts_a = to_chem(pkts_a);
        let chem_pkts_b = to_chem(pkts_b);
        let chem_pkts_c = to_chem(pkts_c);

        for &[start_a, start_b, start_c] in
            &[[10.0, 10.0, 10.0], [0.01, 5.0, 0.002], [5.0, 0.005, 8.0]]
        {
            let mut ref_ba = EnergyBudget::new(start_a).expect("ba");
            let mut ref_bb = EnergyBudget::new(start_b).expect("bb");
            let mut ref_bc = EnergyBudget::new(start_c).expect("bc");
            let ref_sa = chem
                .settle(&affinity_a, &chem_pkts_a, &mut ref_ba)
                .expect("ref_sa");
            let ref_sb = chem
                .settle(&affinity_b, &chem_pkts_b, &mut ref_bb)
                .expect("ref_sb");
            let ref_sc = chem
                .settle(&affinity_c, &chem_pkts_c, &mut ref_bc)
                .expect("ref_sc");

            let inputs = [
                Org4Input {
                    aff: &aff_a,
                    grants: [pkts_a[0].0, pkts_a[1].0, pkts_a[2].0, pkts_a[3].0],
                    comps: [
                        &comps[pkts_a[0].1 as usize],
                        &comps[pkts_a[1].1 as usize],
                        &comps[pkts_a[2].1 as usize],
                        &comps[pkts_a[3].1 as usize],
                    ],
                    budget: EnergyBudget::new(start_a).expect("tba"),
                },
                Org4Input {
                    aff: &aff_b,
                    grants: [pkts_b[0].0, pkts_b[1].0, pkts_b[2].0, pkts_b[3].0],
                    comps: [
                        &comps[pkts_b[0].1 as usize],
                        &comps[pkts_b[1].1 as usize],
                        &comps[pkts_b[2].1 as usize],
                        &comps[pkts_b[3].1 as usize],
                    ],
                    budget: EnergyBudget::new(start_b).expect("tbb"),
                },
                Org4Input {
                    aff: &aff_c,
                    grants: [pkts_c[0].0, pkts_c[1].0, pkts_c[2].0, pkts_c[3].0],
                    comps: [
                        &comps[pkts_c[0].1 as usize],
                        &comps[pkts_c[1].1 as usize],
                        &comps[pkts_c[2].1 as usize],
                        &comps[pkts_c[3].1 as usize],
                    ],
                    budget: EnergyBudget::new(start_c).expect("tbc"),
                },
            ];
            let placeholder = (
                UptakeSettlement {
                    absorbed: 0.0,
                    gain: 0.0,
                    toxicity: Payment {
                        requested: 0.0,
                        paid: 0.0,
                    },
                },
                EnergyBudget::new(1.0).expect("placeholder"),
            );
            let mut out = [placeholder; 3];
            chem.settle_triple_4_refs_into(&inputs, &mut out)
                .expect("triple");

            for ((got_s, got_b), (ref_s, ref_b)) in
                out.iter()
                    .zip([(ref_sa, ref_ba), (ref_sb, ref_bb), (ref_sc, ref_bc)])
            {
                assert_eq!(got_s.absorbed.to_bits(), ref_s.absorbed.to_bits());
                assert_eq!(got_s.gain.to_bits(), ref_s.gain.to_bits());
                assert_eq!(
                    got_s.toxicity.requested.to_bits(),
                    ref_s.toxicity.requested.to_bits()
                );
                assert_eq!(got_s.toxicity.paid.to_bits(), ref_s.toxicity.paid.to_bits());
                assert_eq!(got_b.remaining().to_bits(), ref_b.remaining().to_bits());
            }
        }

        // Verify exact error priority (0 before 1 before 2) and that `out` is untouched on error.
        let sentinel = (
            UptakeSettlement {
                absorbed: 42.0,
                gain: 7.0,
                toxicity: Payment {
                    requested: 1.0,
                    paid: 1.0,
                },
            },
            EnergyBudget::new(9.0).expect("sentinel"),
        );
        fn mk_in<'a, 'c>(
            aff: &'a [f64; CHANNELS],
            grants: [f64; 4],
            comps: &'c [[f64; CHANNELS]; 8],
        ) -> Org4Input<'a, 'c> {
            Org4Input {
                aff,
                grants,
                comps: [&comps[1], &comps[2], &comps[3], &comps[4]],
                budget: EnergyBudget::new(2.0).expect("bud"),
            }
        }
        let mut out = [sentinel; 3];
        let err_0 = chem
            .settle_triple_4_refs_into(
                &[
                    mk_in(&aff_a, [-1.0, 0.1, 0.1, 0.1], &comps),
                    mk_in(&aff_b, [-2.0, 0.1, 0.1, 0.1], &comps),
                    mk_in(&aff_c, [-3.0, 0.1, 0.1, 0.1], &comps),
                ],
                &mut out,
            )
            .expect_err("org 0 invalid");
        assert!(format!("{err_0}").contains("-1"));
        assert_eq!(out, [sentinel; 3]);

        let err_1 = chem
            .settle_triple_4_refs_into(
                &[
                    mk_in(&aff_a, [0.1, 0.1, 0.1, 0.1], &comps),
                    mk_in(&aff_b, [-2.0, 0.1, 0.1, 0.1], &comps),
                    mk_in(&aff_c, [-3.0, 0.1, 0.1, 0.1], &comps),
                ],
                &mut out,
            )
            .expect_err("org 1 invalid");
        assert!(format!("{err_1}").contains("-2"));
        assert_eq!(out, [sentinel; 3]);

        let err_2 = chem
            .settle_triple_4_refs_into(
                &[
                    mk_in(&aff_a, [0.1, 0.1, 0.1, 0.1], &comps),
                    mk_in(&aff_b, [0.1, 0.1, 0.1, 0.1], &comps),
                    mk_in(&aff_c, [-3.0, 0.1, 0.1, 0.1], &comps),
                ],
                &mut out,
            )
            .expect_err("org 2 invalid");
        assert!(format!("{err_2}").contains("-3"));
        assert_eq!(out, [sentinel; 3]);
    }

    #[test]
    fn settle_4_efficiencies_trusted_matches_scalar_edge_cases_bit_for_bit() {
        let edge_grants = [
            0.0,
            -0.0,
            f64::from_bits(1), // smallest subnormal
            f64::MIN_POSITIVE,
            1.0e-12,
            0.125,
            1.0,
            1.0e6,
            1.0e150,
            f64::MAX * 0.25,
        ];
        let edge_effs = [
            -1.0,
            -0.75,
            -f64::from_bits(1),
            -0.0,
            0.0,
            f64::from_bits(1),
            0.5,
            1.0,
        ];
        let mut seed = 0x9e37_79b9_7f4a_7c15_u64;
        let mut next_u64 = || {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            seed
        };

        // 2,000 adversarial + pseudorandom 4-packet cases across kappa and budgets.
        for case in 0..2_000 {
            let (grants, effs) = if case < 400 {
                let g =
                    std::array::from_fn(|_| edge_grants[(next_u64() as usize) % edge_grants.len()]);
                let e = std::array::from_fn(|_| edge_effs[(next_u64() as usize) % edge_effs.len()]);
                (g, e)
            } else {
                let g =
                    std::array::from_fn(|_| ((next_u64() >> 11) as f64) * 2.0_f64.powi(-53) * 10.0);
                let e =
                    std::array::from_fn(|_| ((next_u64() >> 11) as f64) * 2.0_f64.powi(-52) - 1.0);
                (g, e)
            };
            let pairs = [
                (grants[0], effs[0]),
                (grants[1], effs[1]),
                (grants[2], effs[2]),
                (grants[3], effs[3]),
            ];
            let kappa = if case % 3 == 0 { 0.2 } else { 1.75 };
            let start = if case % 5 == 0 { 0.001 } else { 5.0 };
            let mut b_ref = EnergyBudget::new(start).expect("b_ref");
            let mut b_fast = EnergyBudget::new(start).expect("b_fast");
            let r_ref = settle_efficiencies(kappa, &pairs, &mut b_ref);
            let r_fast = settle_4_efficiencies_trusted(kappa, grants, effs, &mut b_fast);
            match (r_ref, r_fast) {
                (Ok(a), Ok(b)) => {
                    assert_eq!(
                        a.absorbed.to_bits(),
                        b.absorbed.to_bits(),
                        "case {case} absorbed"
                    );
                    assert_eq!(a.gain.to_bits(), b.gain.to_bits(), "case {case} gain");
                    assert_eq!(
                        a.toxicity.requested.to_bits(),
                        b.toxicity.requested.to_bits(),
                        "case {case} tox.req"
                    );
                    assert_eq!(
                        a.toxicity.paid.to_bits(),
                        b.toxicity.paid.to_bits(),
                        "case {case} tox.paid"
                    );
                    assert_eq!(
                        b_ref.remaining().to_bits(),
                        b_fast.remaining().to_bits(),
                        "case {case} remaining"
                    );
                    assert_eq!(
                        b_ref.is_exhausted(),
                        b_fast.is_exhausted(),
                        "case {case} exh"
                    );
                }
                (Err(ea), Err(eb)) => assert_eq!(format!("{ea}"), format!("{eb}"), "case {case}"),
                (a, b) => panic!("case {case} mismatch: ref={a:?}, fast={b:?}"),
            }
        }

        // Exact error ordering on invalid grants and efficiencies (grant before efficiency, index 0..4).
        let bad_cases = [
            ([-1e-300, 1.0, 1.0, 1.0], [0.0; 4]),
            ([f64::NAN, 1.0, 1.0, 1.0], [2.0; 4]),
            ([1.0, f64::INFINITY, 1.0, 1.0], [0.0, 2.0, 0.0, 0.0]),
            ([1.0, 1.0, f64::NEG_INFINITY, 1.0], [0.0; 4]),
            ([1.0, 1.0, 1.0, -0.5], [0.0; 4]),
            ([1.0; 4], [1.0 + f64::EPSILON, 0.0, 0.0, 0.0]),
            ([1.0; 4], [0.0, -1.0 - f64::EPSILON, 0.0, 0.0]),
            ([1.0; 4], [0.0, 0.0, f64::NAN, 0.0]),
            ([1.0; 4], [0.0, 0.0, 0.0, f64::INFINITY]),
        ];
        for (grants, effs) in bad_cases {
            let pairs = [
                (grants[0], effs[0]),
                (grants[1], effs[1]),
                (grants[2], effs[2]),
                (grants[3], effs[3]),
            ];
            let mut b_ref = EnergyBudget::new(1.0).expect("b_ref");
            let mut b_fast = EnergyBudget::new(1.0).expect("b_fast");
            let e_ref = settle_efficiencies(0.2, &pairs, &mut b_ref).expect_err("ref err");
            let e_fast = settle_4_efficiencies_trusted(0.2, grants, effs, &mut b_fast)
                .expect_err("fast err");
            assert_eq!(format!("{e_ref}"), format!("{e_fast}"));
        }
    }
}
