//! Heritable genome initialization and deterministic semantic mutation for
//! `field-ecology-v4` multicellular biophysics (`INV-11`).

use flife_core::binary16::F16;
use flife_core::ids::OrganismId;
use flife_core::rng::{Address, Lane, LaneKind, SemanticRng, Stream, half_open_unit};
use flife_core::v4::V4Config;
use flife_core::CoreError;
use flife_neural::v4_abi::{
    V4_EREG_LEN, V4_INPUT_LEN, V4_MOMENTS, V4_REC_LEN, V4BrainShape, normalize4_f32,
};

/// Heritable genome of one `field-ecology-v4` cellular organism.
#[derive(Debug, Clone, PartialEq)]
pub struct V4Genome {
    /// Genetic unit 4D cadherin & metabolic chemistry vector on `S^3`.
    pub base_chem: [f32; V4_MOMENTS],
    /// Balance in `[0, 1]` between homotypic and symmetric heterotypic cadherin binding.
    pub hetero_affinity: f32,
    /// Baseline apical-basal PCP lateral-sheet propensity in `[0, 1]`.
    pub base_polarity: f32,
    /// Baseline spontaneous wedge curvature `beta` in `[-max_wedge, +max_wedge]`.
    pub base_wedge: f32,
    /// Baseline adhesion expression propensity in `[0.05, 0.95]`.
    pub base_adhesion: f32,
    /// Heritable asymmetric epigenetic kick applied to daughter `h` at mitosis.
    pub epigenetic_kick: [f32; V4_REC_LEN],
    /// Independent F16 neural weights (`W1, b1, W2, b2`) + `E_reg[4x4]`.
    pub weights_f16: Vec<u16>,
}

/// Deterministic founder genome generator (`INV-11`).
///
/// # Errors
/// Returns [`CoreError`] if semantic RNG lane construction fails.
pub fn founder_v4_genome(
    world_seed: u64,
    id: OrganismId,
    shape: V4BrainShape,
    v4: &V4Config,
) -> Result<V4Genome, CoreError> {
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

    let base_chem = normalize4_f32(
        [
            (half_open_unit(t0[0]) * 2.0 - 1.0) as f32,
            (half_open_unit(t0[1]) * 2.0 - 1.0) as f32,
            (half_open_unit(t0[2]) * 2.0 - 1.0) as f32,
            (half_open_unit(t0[3]) * 2.0 - 1.0) as f32,
        ],
        [1.0, 0.0, 0.0, 0.0],
    );

    let hetero_affinity = (half_open_unit(t1[0]) * 0.35) as f32;
    let base_polarity = (0.04 + half_open_unit(t1[1]) * 0.88) as f32;
    let max_w = v4.adhesion.max_wedge;
    let base_wedge = ((half_open_unit(t1[2]) * 2.0 - 1.0) * 0.55 * max_w) as f32;
    let base_adhesion =
        (v4.adhesion.base_adhesion_init + (half_open_unit(t1[3]) * 2.0 - 1.0) * 0.15)
            .clamp(0.05, 0.95) as f32;

    let epigenetic_kick = [
        ((half_open_unit(t2[0]) * 2.0 - 1.0) * 0.25) as f32,
        ((half_open_unit(t2[1]) * 2.0 - 1.0) * 0.25) as f32,
        ((half_open_unit(t2[2]) * 2.0 - 1.0) * 0.25) as f32,
        ((half_open_unit(t2[3]) * 2.0 - 1.0) * 0.25) as f32,
    ];

    let mut weights_f16 = vec![0_u16; shape.total_params];
    let scale_w1 = (1.0 / (V4_INPUT_LEN as f64).sqrt()) * 0.9;
    let scale_w2 = (1.0 / (shape.hidden as f64).sqrt()) * 0.9;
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

    Ok(V4Genome {
        base_chem,
        hetero_affinity,
        base_polarity,
        base_wedge,
        base_adhesion,
        epigenetic_kick,
        weights_f16,
    })
}

/// Deterministic heritable mutation at mitosis (`INV-11`).
///
/// # Errors
/// Returns [`CoreError`] if semantic RNG lane construction fails.
pub fn mutate_v4_genome(
    world_seed: u64,
    parent_id: OrganismId,
    tick: u64,
    parent: &V4Genome,
    v4: &V4Config,
    fixed_controller: bool,
) -> Result<V4Genome, CoreError> {
    let rng = SemanticRng::new(world_seed);
    let mu = &v4.mutation;
    let trait_lane = Lane::new(0, LaneKind::Affinity, 3)?;
    let w_lane = Lane::new(0, LaneKind::Weight, 1)?;

    let mut child = parent.clone();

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
        let mut raw_c = child.base_chem;
        for (slot, &word) in raw_c.iter_mut().zip(t0.iter()) {
            *slot += (tri_noise(word) * mu.trait_std * 0.08) as f32;
        }
        child.base_chem = normalize4_f32(raw_c, parent.base_chem);
        child.hetero_affinity =
            (f64::from(child.hetero_affinity) + tri_noise(t1[0]) * mu.trait_std * 0.35)
                .clamp(0.0, 1.0) as f32;
        child.base_polarity =
            (f64::from(child.base_polarity) + tri_noise(t1[1]) * mu.trait_std * 0.45)
                .clamp(0.05, 0.95) as f32;
        let mw = v4.adhesion.max_wedge;
        child.base_wedge =
            (f64::from(child.base_wedge) + tri_noise(t1[2]) * mu.trait_std * 0.25)
                .clamp(-mw, mw) as f32;
        child.base_adhesion =
            (f64::from(child.base_adhesion) + tri_noise(t1[3]) * mu.trait_std * 0.45)
                .clamp(0.05, 0.95) as f32;
        for (slot, &word) in child.epigenetic_kick.iter_mut().zip(t2.iter()) {
            *slot = (f64::from(*slot) + tri_noise(word) * mu.trait_std * 0.5).clamp(-1.0, 1.0)
                as f32;
        }
    }

    if !fixed_controller
        && mu.weight_std > 0.0
        && (mu.weight_probability > 0.0 || mu.ereg_probability > 0.0)
    {
        let total = child.weights_f16.len();
        let ereg_start = total.saturating_sub(V4_EREG_LEN);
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
                    mu.ereg_probability
                } else {
                    mu.weight_probability
                };
                if half_open_unit(blk[pair * 2]) < prob {
                    let cur = F16::from_bits(child.weights_f16[idx]).to_f64();
                    let next =
                        (cur + tri_noise(blk[pair * 2 + 1]) * mu.weight_std).clamp(-16.0, 16.0);
                    child.weights_f16[idx] = F16::from_f64(next).to_bits();
                }
                idx += 1;
            }
        }
    }

    Ok(child)
}

#[inline]
fn tri_noise(word: u64) -> f64 {
    let a = ((word & 0xffff_ffff) as f64) * (1.0 / 4_294_967_296.0);
    let b = ((word >> 32) as f64) * (1.0 / 4_294_967_296.0);
    (a - b) * 2.449_489_742_783_178
}
