//! Heritable genome initialization and high-fidelity somatic vs. germline
//! semantic mutation for `field-ecology-v5` (`INV-11`).
//!
//! Unlike V4's noisy 32-weight/division somatic corruption (Eigen error
//! catastrophe), V5 preserves working multicellular circuits across body growth
//! (`somatic_weight_probability` ~ 0.001, <1 weight/division) while enabling
//! clean evolutionary exploration on unbonded dispersal/germline births
//! (`germline_weight_probability` ~ 0.004) plus rare punctuated macro-mutations.

use flife_core::binary16::F16;
use flife_core::ids::OrganismId;
use flife_core::rng::{Address, Lane, LaneKind, SemanticRng, Stream, half_open_unit};
use flife_core::v5::V5Config;
use flife_core::CoreError;
use flife_neural::v5_abi::{
    V5_CHEM_LEN, V5_EREG_LEN, V5_INPUT_LEN, V5_REC_LEN, V5BrainShape, normalize4_v5,
};

/// Heritable genome of one `field-ecology-v5` cellular organism.
#[derive(Debug, Clone, PartialEq)]
pub struct V5Genome {
    /// Genetic unit 4D MHC / chemical identity vector on `S^3`.
    pub base_chem: [f32; V5_CHEM_LEN],
    /// Heritable preferred budding angle offset in `[-pi, pi]`.
    pub base_bud_angle: f32,
    /// Heritable preferred bond valence cap in `1..=max_valence` (continuous `[1.0, 4.0]`).
    pub base_valence: f32,
    /// Heritable baseline logit bias for forming/keeping bonds.
    pub base_bond_bias: f32,
    /// Heritable baseline role preference `[hunt_bias, armor_bias]` (relative to `graze = 0`).
    pub base_role_bias: [f32; 2],
    /// Heritable asymmetric epigenetic kick applied to daughter `h` at mitosis.
    pub epigenetic_kick: [f32; V5_REC_LEN],
    /// Independent F16 neural weights (`W1, b1, W2, b2`) + `E_reg[4x4]`.
    pub weights_f16: Vec<u16>,
}

/// Deterministic founder genome generator (`INV-11`).
///
/// Seeds diverse initial morphological archetypes (straight chains `valence~2`,
/// curved rings, branched ribs `valence~3-4`, plus diverse grazer/hunter/armor
/// propensities) without scripting any body plan.
///
/// # Errors
/// Returns [`CoreError`] if semantic RNG lane construction fails.
pub fn founder_v5_genome(
    world_seed: u64,
    id: OrganismId,
    shape: V5BrainShape,
    v5: &V5Config,
) -> Result<V5Genome, CoreError> {
    let rng = SemanticRng::new(world_seed);
    let trait_lane = Lane::new(0, LaneKind::Affinity, 2)?;
    let w_lane = Lane::new(0, LaneKind::Weight, 0)?;

    let t0 = rng.block(Address {
        stream: Stream::Founders,
        entity: id.get(),
        ordinal: 1,
        lane: trait_lane,
        draw: 0,
    });
    let t1 = rng.block(Address {
        stream: Stream::Founders,
        entity: id.get(),
        ordinal: 2,
        lane: trait_lane,
        draw: 0,
    });
    let t2 = rng.block(Address {
        stream: Stream::Founders,
        entity: id.get(),
        ordinal: 3,
        lane: trait_lane,
        draw: 0,
    });
    let t3 = rng.block(Address {
        stream: Stream::Founders,
        entity: id.get(),
        ordinal: 4,
        lane: trait_lane,
        draw: 0,
    });

    let base_chem = normalize4_v5(
        [
            (half_open_unit(t0[0]) * 2.0 - 1.0) as f32,
            (half_open_unit(t0[1]) * 2.0 - 1.0) as f32,
            (half_open_unit(t0[2]) * 2.0 - 1.0) as f32,
            (half_open_unit(t0[3]) * 2.0 - 1.0) as f32,
        ],
        [1.0, 0.0, 0.0, 0.0],
    );

    let max_val = f64::from(v5.bonds.max_valence.max(1));
    let base_bud_angle = ((half_open_unit(t1[0]) * 2.0 - 1.0) * std::f64::consts::PI) as f32;
    let base_valence = (1.5 + half_open_unit(t1[1]) * (max_val - 1.5).max(0.0))
        .clamp(1.0, max_val) as f32;
    let base_bond_bias =
        (v5.bonds.birth_bond_bias + (half_open_unit(t1[2]) * 2.0 - 1.0) * 1.2).clamp(-3.0, 4.0)
            as f32;
    // Start founders predominantly grazing with modest hunting/armor variation so
    // initial populations establish cleanly before trophic arms races diverge.
    let base_role_bias = [
        (-0.8 + (half_open_unit(t1[3]) * 2.0 - 1.0) * 0.9) as f32,
        (-0.8 + (half_open_unit(t3[0]) * 2.0 - 1.0) * 0.9) as f32,
    ];

    let epigenetic_kick = [
        ((half_open_unit(t2[0]) * 2.0 - 1.0) * 0.30) as f32,
        ((half_open_unit(t2[1]) * 2.0 - 1.0) * 0.30) as f32,
        ((half_open_unit(t2[2]) * 2.0 - 1.0) * 0.30) as f32,
        ((half_open_unit(t2[3]) * 2.0 - 1.0) * 0.30) as f32,
    ];

    let mut weights_f16 = vec![0_u16; shape.total_params];
    let scale_w1 = (1.0 / (V5_INPUT_LEN as f64).sqrt()) * 0.85;
    let scale_w2 = (1.0 / (shape.hidden as f64).sqrt()) * 0.85;
    let scale_ereg = 0.45_f64;

    let mut p = 0_usize;
    let mut draw = 0_u64;
    while p < shape.total_params {
        let blk = rng.block(Address {
            stream: Stream::Founders,
            entity: id.get(),
            ordinal: 10,
            lane: w_lane,
            draw,
        });
        draw += 1;
        for &word in &blk {
            if p >= shape.total_params {
                break;
            }
            let u = half_open_unit(word) * 2.0 - 1.0;
            let val = if p < shape.off_b1 {
                u * scale_w1
            } else if p < shape.off_w2 {
                0.0
            } else if p < shape.off_b2 {
                u * scale_w2
            } else if p < shape.off_ereg {
                0.0
            } else {
                u * scale_ereg
            };
            weights_f16[p] = F16::from_f64(val).to_bits();
            p += 1;
        }
    }

    Ok(V5Genome {
        base_chem,
        base_bud_angle,
        base_valence,
        base_bond_bias,
        base_role_bias,
        epigenetic_kick,
        weights_f16,
    })
}

/// Deterministic high-fidelity mutation at mitosis (`INV-11`).
///
/// `somatic_bonded`: `true` when the daughter remains physically bonded to its
/// parent (somatic body growth -> low mutation preserves coherent multicellular
/// circuitry), `false` for unbonded spore/bud dispersal (germline exploration).
///
/// # Errors
/// Returns [`CoreError`] if semantic RNG lane construction fails.
pub fn mutate_v5_genome(
    world_seed: u64,
    parent_id: OrganismId,
    tick: u64,
    parent: &V5Genome,
    v5: &V5Config,
    somatic_bonded: bool,
    fixed_controller: bool,
) -> Result<V5Genome, CoreError> {
    let rng = SemanticRng::new(world_seed);
    let mu = &v5.mutation;
    let trait_lane = Lane::new(0, LaneKind::Affinity, 3)?;
    let w_lane = Lane::new(0, LaneKind::Weight, 1)?;

    let mut child = parent.clone();

    // Scale trait drift cleanly: somatic divisions keep MHC tight (0.04x) so
    // giant multicellular clones never autoimmune-shatter, while germline spores
    // diverge smoothly for speciation.
    let trait_scale = if somatic_bonded { 0.25 } else { 1.0 };
    if mu.trait_std > 0.0 {
        let t0 = rng.block(Address {
            stream: Stream::Mutation,
            entity: parent_id.get(),
            ordinal: tick,
            lane: trait_lane,
            draw: 0,
        });
        let t1 = rng.block(Address {
            stream: Stream::Mutation,
            entity: parent_id.get(),
            ordinal: tick,
            lane: trait_lane,
            draw: 1,
        });
        let t2 = rng.block(Address {
            stream: Stream::Mutation,
            entity: parent_id.get(),
            ordinal: tick,
            lane: trait_lane,
            draw: 2,
        });
        let t3 = rng.block(Address {
            stream: Stream::Mutation,
            entity: parent_id.get(),
            ordinal: tick,
            lane: trait_lane,
            draw: 3,
        });

        let chem_step = mu.trait_std * if somatic_bonded { 0.03 } else { 0.35 };
        let mut raw_c = child.base_chem;
        for (slot, &word) in raw_c.iter_mut().zip(t0.iter()) {
            *slot += (tri_noise(word) * chem_step) as f32;
        }
        child.base_chem = normalize4_v5(raw_c, parent.base_chem);

        let ts = mu.trait_std * trait_scale;
        let max_val = f64::from(v5.bonds.max_valence.max(1));
        child.base_bud_angle = wrap_pi(f64::from(child.base_bud_angle) + tri_noise(t1[0]) * ts * 0.6)
            as f32;
        child.base_valence =
            (f64::from(child.base_valence) + tri_noise(t1[1]) * ts * 0.4).clamp(1.0, max_val)
                as f32;
        child.base_bond_bias =
            (f64::from(child.base_bond_bias) + tri_noise(t1[2]) * ts * 0.6).clamp(-4.0, 4.0)
                as f32;
        child.base_role_bias[0] =
            (f64::from(child.base_role_bias[0]) + tri_noise(t1[3]) * ts * 0.6).clamp(-4.0, 4.0)
                as f32;
        child.base_role_bias[1] =
            (f64::from(child.base_role_bias[1]) + tri_noise(t3[0]) * ts * 0.6).clamp(-4.0, 4.0)
                as f32;
        for (slot, &word) in child.epigenetic_kick.iter_mut().zip(t2.iter()) {
            *slot = (f64::from(*slot) + tri_noise(word) * ts * 0.45).clamp(-1.0, 1.0) as f32;
        }
    }

    let base_prob = if somatic_bonded {
        mu.somatic_weight_probability
    } else {
        mu.germline_weight_probability
    };
    if !fixed_controller
        && mu.weight_std > 0.0
        && (base_prob > 0.0 || mu.ereg_probability > 0.0)
    {
        let macro_blk = rng.block(Address {
            stream: Stream::Mutation,
            entity: parent_id.get(),
            ordinal: tick,
            lane: trait_lane,
            draw: 4,
        });
        let macro_mult = if !somatic_bonded
            && half_open_unit(macro_blk[0]) < mu.macro_mutation_probability
        {
            3.0
        } else {
            1.0
        };
        let eff_std = mu.weight_std * macro_mult;
        let ereg_prob = if somatic_bonded {
            mu.ereg_probability * 0.2
        } else {
            mu.ereg_probability
        };

        let total = child.weights_f16.len();
        let ereg_start = total.saturating_sub(V5_EREG_LEN);
        let mut idx = 0_usize;
        let mut draw = 0_u64;
        while idx < total {
            let blk = rng.block(Address {
                stream: Stream::Mutation,
                entity: parent_id.get(),
                ordinal: tick,
                lane: w_lane,
                draw,
            });
            draw += 1;
            for pair in 0..2 {
                if idx >= total {
                    break;
                }
                let prob = if idx >= ereg_start {
                    ereg_prob
                } else {
                    base_prob
                };
                if half_open_unit(blk[pair * 2]) < prob {
                    let cur = F16::from_bits(child.weights_f16[idx]).to_f64();
                    let next = (cur + tri_noise(blk[pair * 2 + 1]) * eff_std).clamp(-16.0, 16.0);
                    child.weights_f16[idx] = F16::from_f64(next).to_bits();
                }
                idx += 1;
            }
        }
    }

    Ok(child)
}

#[inline]
fn wrap_pi(mut a: f64) -> f64 {
    let tau = std::f64::consts::TAU;
    a = (a + std::f64::consts::PI).rem_euclid(tau) - std::f64::consts::PI;
    a
}

#[inline]
fn tri_noise(word: u64) -> f64 {
    let a = ((word & 0xffff_ffff) as f64) * (1.0 / 4_294_967_296.0);
    let b = ((word >> 32) as f64) * (1.0 / 4_294_967_296.0);
    (a - b) * 2.449_489_742_783_178
}
