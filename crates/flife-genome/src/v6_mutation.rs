//! Heritable genome initialization and high-fidelity somatic vs. germline
//! semantic mutation for `field-ecology-v6` ("Continuum Protoplasm", `INV-11`).
//!
//! Each organism carries:
//! - `c_base: [f32; 8]` (unit genetic MHC / identity signature on `S^7`)
//! - `affinity: [f32; 8]` (unit chemical receptor / cross-feeding target on `S^7`)
//! - `base_radius_gene: f32` (baseline cell size logit bias across `[-2.2, 2.2]`)
//! - `epigenetic_kick: [f32; 8]` (asymmetric developmental `h` polarity at mitosis)
//! - `weights_f16: Vec<u16>` (independent `40 -> H -> 28` neural network weights)

use flife_core::CoreError;
use flife_core::binary16::F16;
use flife_core::ids::OrganismId;
use flife_core::rng::{Address, Lane, LaneKind, SemanticRng, Stream, half_open_unit};
use flife_core::v6::V6Config;
use flife_neural::v6_abi::{V6_CHEM_LEN, V6_INPUT_LEN, V6_REC_LEN, V6BrainShape, normalize8_v6};

/// Heritable genome of one `field-ecology-v6` organism.
#[derive(Debug, Clone, PartialEq)]
pub struct V6Genome {
    /// Genetic unit 8D MHC / self-signature vector on `S^7`.
    pub base_chem: [f32; V6_CHEM_LEN],
    /// Heritable unit 8D chemical receptor / cross-feeding & moat affinity vector on `S^7`.
    pub affinity: [f32; V6_CHEM_LEN],
    /// Baseline size preference logit in `[-2.2, 2.2]` (modulated further by neural output).
    pub base_radius_gene: f32,
    /// Asymmetric developmental `h` kick imparted to daughter cells at mitosis.
    pub epigenetic_kick: [f32; V6_REC_LEN],
    /// Independent F16 neural controller weights (`W1, b1, W2, b2`).
    pub weights_f16: Vec<u16>,
}

#[inline]
fn box_muller_pair(u0: f64, u1: f64) -> (f32, f32) {
    let a = u0.clamp(1e-12, 1.0 - 1e-12);
    let r = (-2.0 * a.ln()).sqrt();
    let theta = core::f64::consts::TAU * u1;
    ((r * theta.cos()) as f32, (r * theta.sin()) as f32)
}

#[inline]
fn addr(stream: Stream, id: OrganismId, ordinal: u64, lane: Lane, draw: u32) -> Address {
    Address {
        stream,
        entity: id.get(),
        ordinal,
        lane,
        draw: u64::from(draw),
    }
}

/// Deterministic founder genome generator (`INV-11`).
///
/// # Errors
/// Returns [`CoreError`] if semantic RNG lane construction fails.
pub fn founder_v6_genome(
    world_seed: u64,
    id: OrganismId,
    shape: V6BrainShape,
    v6: &V6Config,
) -> Result<V6Genome, CoreError> {
    let rng = SemanticRng::new(world_seed);
    let trait_lane = Lane::new(0, LaneKind::Affinity, 2)?;
    let w_lane = Lane::new(0, LaneKind::Weight, 0)?;

    // 1. 8D base_chem on S^7
    let mut raw_c = [0.0_f32; V6_CHEM_LEN];
    for p in 0..4_u32 {
        let blk = rng.block(addr(Stream::Founders, id, 0, trait_lane, p));
        let (g0, g1) = box_muller_pair(half_open_unit(blk[0]), half_open_unit(blk[1]));
        raw_c[(p * 2) as usize] = g0;
        raw_c[(p * 2 + 1) as usize] = g1;
    }
    let base_chem = normalize8_v6(raw_c);

    // 2. 8D affinity: blend of self-compatible & orthogonal/cross-feeding directions
    let mut raw_a = [0.0_f32; V6_CHEM_LEN];
    for p in 0..4_u32 {
        let blk = rng.block(addr(Stream::Founders, id, 0, trait_lane, 10 + p));
        let (g0, g1) = box_muller_pair(half_open_unit(blk[0]), half_open_unit(blk[1]));
        let idx = (p * 2) as usize;
        raw_a[idx] = base_chem[idx] * 0.85 + g0 * 0.35;
        raw_a[idx + 1] = base_chem[idx + 1] * 0.85 + g1 * 0.35;
    }
    let affinity = normalize8_v6(raw_a);

    // 3. Base radius gene & asymmetric epigenetic kick
    let blk_sz = rng.block(addr(Stream::Founders, id, 0, trait_lane, 20));
    let base_radius_gene = ((half_open_unit(blk_sz[0]) - 0.5) * 2.2) as f32;

    let kick_scale = v6.tissue.asymmetric_division_kick as f32;
    let mut epigenetic_kick = [0.0_f32; V6_REC_LEN];
    for p in 0..4_u32 {
        let blk = rng.block(addr(Stream::Founders, id, 0, trait_lane, 30 + p));
        let (g0, g1) = box_muller_pair(half_open_unit(blk[0]), half_open_unit(blk[1]));
        let idx = (p * 2) as usize;
        epigenetic_kick[idx] = (g0 * kick_scale).clamp(-1.0, 1.0);
        epigenetic_kick[idx + 1] = (g1 * kick_scale).clamp(-1.0, 1.0);
    }

    // 4. Fan-in-scaled independent F16 neural weights (40 -> H -> 28)
    let scale_w1 = (1.5 / (V6_INPUT_LEN as f32)).sqrt();
    let scale_w2 = (1.5 / (shape.hidden as f32)).sqrt();
    let mut weights_f16 = vec![0_u16; shape.total_params];
    let mut idx = 0_usize;
    let mut ctr = 0_u32;
    while idx < shape.total_params {
        let blk = rng.block(addr(Stream::Founders, id, 0, w_lane, ctr));
        ctr += 1;
        for pair in 0..2 {
            let (g0, g1) = box_muller_pair(
                half_open_unit(blk[pair * 2]),
                half_open_unit(blk[pair * 2 + 1]),
            );
            for g in [g0, g1] {
                if idx >= shape.total_params {
                    break;
                }
                let val = if idx < shape.off_b1 {
                    g * scale_w1
                } else if idx < shape.off_w2 {
                    g * 0.12
                } else if idx < shape.off_b2 {
                    g * scale_w2
                } else {
                    g * 0.15
                };
                weights_f16[idx] = F16::from_f64(f64::from(val.clamp(-4.0, 4.0))).to_bits();
                idx += 1;
            }
        }
    }

    Ok(V6Genome {
        base_chem,
        affinity,
        base_radius_gene,
        epigenetic_kick,
        weights_f16,
    })
}

/// High-fidelity clonal somatic (`is_interior == true`) vs. exploratory germline
/// (`is_interior == false`) semantic mutation (`INV-11`).
///
/// # Errors
/// Returns [`CoreError`] if semantic RNG lane construction fails.
pub fn mutate_v6_child(
    world_seed: u64,
    child_id: OrganismId,
    birth_tick: u64,
    parent: &V6Genome,
    is_interior: bool,
    freeze_controller: bool,
    v6: &V6Config,
) -> Result<V6Genome, CoreError> {
    let rng = SemanticRng::new(world_seed);
    let trait_lane = Lane::new(0, LaneKind::Affinity, 3)?;
    let w_lane = Lane::new(0, LaneKind::Weight, 1)?;
    let eco = &v6.ecology;

    let macro_blk = rng.block(addr(Stream::Mutation, child_id, birth_tick, trait_lane, 0));
    let is_macro = !is_interior && half_open_unit(macro_blk[0]) < eco.macro_mutation_probability;
    let trait_mult = if is_interior {
        0.22_f32
    } else if is_macro {
        2.5_f32
    } else {
        1.0_f32
    };
    let t_std = (eco.trait_std as f32) * trait_mult;

    let mut base_chem = parent.base_chem;
    let mut affinity = parent.affinity;
    let chem_step = if is_interior { 0.05_f32 } else { 0.45_f32 };
    let aff_step = if is_interior { 0.15_f32 } else { 0.65_f32 };
    if t_std > 0.0 {
        for p in 0..4_u32 {
            let blk = rng.block(addr(
                Stream::Mutation,
                child_id,
                birth_tick,
                trait_lane,
                1 + p,
            ));
            let (g0, g1) = box_muller_pair(half_open_unit(blk[0]), half_open_unit(blk[1]));
            let (g2, g3) = box_muller_pair(half_open_unit(blk[2]), half_open_unit(blk[3]));
            let idx = (p * 2) as usize;
            base_chem[idx] += g0 * t_std * chem_step;
            base_chem[idx + 1] += g1 * t_std * chem_step;
            affinity[idx] += g2 * t_std * aff_step;
            affinity[idx + 1] += g3 * t_std * aff_step;
        }
        base_chem = normalize8_v6(base_chem);
        affinity = normalize8_v6(affinity);
    }

    let blk_r = rng.block(addr(Stream::Mutation, child_id, birth_tick, trait_lane, 11));
    let (gr, _) = box_muller_pair(half_open_unit(blk_r[0]), half_open_unit(blk_r[1]));
    let base_radius_gene = (parent.base_radius_gene + gr * t_std * 1.1).clamp(-2.2, 2.2);

    let mut epigenetic_kick = parent.epigenetic_kick;
    if t_std > 0.0 {
        for p in 0..4_u32 {
            let blk = rng.block(addr(
                Stream::Mutation,
                child_id,
                birth_tick,
                trait_lane,
                20 + p,
            ));
            let (g0, g1) = box_muller_pair(half_open_unit(blk[0]), half_open_unit(blk[1]));
            let idx = (p * 2) as usize;
            epigenetic_kick[idx] = (epigenetic_kick[idx] + g0 * t_std * 0.5).clamp(-1.0, 1.0);
            epigenetic_kick[idx + 1] =
                (epigenetic_kick[idx + 1] + g1 * t_std * 0.5).clamp(-1.0, 1.0);
        }
    }

    let mut weights_f16 = parent.weights_f16.clone();
    let p_w = if freeze_controller {
        0.0
    } else if is_interior {
        eco.somatic_weight_probability
    } else if is_macro {
        (eco.germline_weight_probability * 3.0).min(0.25)
    } else {
        eco.germline_weight_probability
    };
    let w_std = (eco.weight_std as f32) * if is_macro { 2.0 } else { 1.0 };

    if p_w > 0.0 && w_std > 0.0 {
        for (i, w_bits) in weights_f16.iter_mut().enumerate() {
            let blk = rng.block(addr(
                Stream::Mutation,
                child_id,
                birth_tick,
                w_lane,
                i as u32,
            ));
            if half_open_unit(blk[0]) < p_w {
                let (g, _) = box_muller_pair(half_open_unit(blk[1]), half_open_unit(blk[2]));
                let next = (F16::from_bits(*w_bits).to_f32() + g * w_std).clamp(-4.5, 4.5);
                *w_bits = F16::from_f64(f64::from(next)).to_bits();
            }
        }
    }

    Ok(V6Genome {
        base_chem,
        affinity,
        base_radius_gene,
        epigenetic_kick,
        weights_f16,
    })
}
