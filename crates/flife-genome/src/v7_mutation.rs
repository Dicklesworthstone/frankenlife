//! Deterministic Philox founder seeding, somatic/germline mutation, and local
//! genetic crossover for `field-ecology-v7` ("Overdamped Equivariant Particle-NCA").

use core::f64::consts::TAU;

use flife_core::CoreError;
use flife_core::binary16::F16;
use flife_core::ids::OrganismId;
use flife_core::rng::{Address, Lane, LaneKind, SemanticRng, Stream, half_open_unit};
use flife_core::v7::V7Config;
use flife_neural::v7_abi::{V7_INPUT_LEN, V7_K_LEN, V7_STATE_LEN, V7BrainShape, normalize4_v7};

/// Independent heritable genome for one `field-ecology-v7` cell (`~1,680` bytes at `H = 16`).
#[derive(Debug, Clone, PartialEq)]
pub struct V7Genome {
    /// 4D unit genetic kinship / scent identity `g_i` on `S^3`.
    pub gene_id: [f32; V7_STATE_LEN],
    /// Heritable asymmetric `4 x 4` Particle-Life interaction matrix `K_i` in `[-2.0, 2.0]`.
    pub interact_k: [f32; V7_K_LEN],
    /// Independent packed IEEE binary16 controller weights (`32 -> H -> 16`).
    pub weights_f16: Vec<u16>,
}

#[inline]
fn box_muller_pair(w0: u64, w1: u64) -> (f32, f32) {
    let u1 = half_open_unit(w0).max(1e-12);
    let u2 = half_open_unit(w1);
    let r = (-2.0 * u1.ln()).sqrt();
    let theta = TAU * u2;
    ((r * theta.cos()) as f32, (r * theta.sin()) as f32)
}

/// Seed a deterministic founder genome from `(seed, id)` with asymmetric random `K_i`
/// so tick-0 founders span rings, chains, shells, swimmers, and active chaser-runner pairs.
///
/// # Errors
/// Returns [`CoreError`] on lane construction failure.
pub fn founder_v7_genome(
    seed: u64,
    id: OrganismId,
    shape: V7BrainShape,
) -> Result<V7Genome, CoreError> {
    let rng = SemanticRng::new(seed ^ 0x5637_4745_4E4F_0007_u64);
    let trait_lane = Lane::new(0, LaneKind::Affinity, 0)?;
    let w_lane = Lane::new(0, LaneKind::Weight, 0)?;

    // 1. Unit gene_id on S^3
    let blk0 = rng.block(Address {
        stream: Stream::Founders,
        entity: id.get(),
        ordinal: 0,
        lane: trait_lane,
        draw: 0,
    });
    let (g0, g1) = box_muller_pair(blk0[0], blk0[1]);
    let (g2, g3) = box_muller_pair(blk0[2], blk0[3]);
    let gene_id = normalize4_v7([g0, g1, g2, g3]);

    // 2. Asymmetric 4x4 Particle-Life interaction matrix K in [-1.4, 1.4] with mild
    //    positive diagonal bias (+0.20) so diverse proto-morphologies form immediately.
    let mut interact_k = [0.0_f32; V7_K_LEN];
    for chunk in 0..4_u64 {
        let blk = rng.block(Address {
            stream: Stream::Founders,
            entity: id.get(),
            ordinal: 0,
            lane: trait_lane,
            draw: 1 + chunk,
        });
        for (k, &word) in blk.iter().enumerate() {
            let idx = (chunk as usize) * 4 + k;
            let row = idx / 4;
            let col = idx % 4;
            let u = (half_open_unit(word) as f32) * 2.0 - 1.0; // [-1, 1]
            let diag_bias = if row == col { 0.15 } else { 0.0 };
            interact_k[idx] = (u * 1.25 + diag_bias).clamp(-2.0, 2.0);
        }
    }

    // 3. Fan-in scaled independent F16 MLP weights (`32 -> H -> 16`)
    let mut weights_f16 = vec![0_u16; shape.total_params];
    let scale1 = (1.0 / (V7_INPUT_LEN as f32)).sqrt();
    let scale2 = (1.0 / (shape.hidden as f32)).sqrt();
    let mut draw = 0_u64;
    let mut idx = 0_usize;
    while idx < shape.total_params {
        let blk = rng.block(Address {
            stream: Stream::Founders,
            entity: id.get(),
            ordinal: 0,
            lane: w_lane,
            draw,
        });
        draw += 1;
        let (z0, z1) = box_muller_pair(blk[0], blk[1]);
        let (z2, z3) = box_muller_pair(blk[2], blk[3]);
        for z in [z0, z1, z2, z3] {
            if idx >= shape.total_params {
                break;
            }
            let val = if idx < shape.off_b1 {
                z * scale1
            } else if idx < shape.off_w2 {
                0.0
            } else if idx < shape.off_b2 {
                z * scale2
            } else {
                0.0
            };
            weights_f16[idx] = F16::from_f64(f64::from(val.clamp(-16.0, 16.0))).to_bits();
            idx += 1;
        }
    }

    Ok(V7Genome {
        gene_id,
        interact_k,
        weights_f16,
    })
}

/// Produce a child genome via somatic or germline mutation, with optional local
/// crossover from a nearby compatible mate `mate` (recombining neural & `K` modules).
///
/// # Errors
/// Returns [`CoreError`] on lane construction failure.
#[expect(
    clippy::too_many_arguments,
    reason = "explicit mutation + optional mate crossover parameters"
)]
pub fn mutate_v7_child(
    seed: u64,
    child_id: OrganismId,
    tick: u64,
    parent: &V7Genome,
    mate: Option<&V7Genome>,
    is_somatic: bool,
    fixed_controller: bool,
    v7: &V7Config,
) -> Result<V7Genome, CoreError> {
    let rng = SemanticRng::new(seed ^ 0x5637_4D55_5441_0007_u64);
    let trait_lane = Lane::new(0, LaneKind::Affinity, 0)?;
    let w_lane = Lane::new(0, LaneKind::Weight, 0)?;

    let mut gene_id = parent.gene_id;
    let mut interact_k = parent.interact_k;
    let mut weights_f16 = parent.weights_f16.clone();

    // True clonal somatic development: within-body somatic divisions preserve exact `gene_id`
    // and `interact_k` (zero self-cannibalism!), reserving speciation & matrix mutation for
    // germline spore/bud divisions!
    let (p_w, k_std, g_std) = if is_somatic {
        (
            v7.ecology.somatic_weight_probability as f32,
            0.0_f32,
            0.0_f32,
        )
    } else {
        (
            v7.ecology.germline_weight_probability as f32,
            v7.ecology.interact_k_std as f32,
            v7.ecology.gene_id_std as f32,
        )
    };

    // Optional local genetic crossover during germline reproduction
    let use_crossover = !is_somatic && mate.is_some() && v7.ecology.crossover_probability > 0.0;
    let mut did_crossover = false;
    let mut cut_w = weights_f16.len();
    let mut cut_k = V7_K_LEN;
    if use_crossover {
        let blk = rng.block(Address {
            stream: Stream::Mutation,
            entity: child_id.get(),
            ordinal: tick,
            lane: trait_lane,
            draw: 100,
        });
        if half_open_unit(blk[0]) < v7.ecology.crossover_probability {
            did_crossover = true;
            cut_w = ((blk[1] as usize) % weights_f16.len().max(1)).max(1);
            cut_k = ((blk[2] as usize) % V7_K_LEN).max(1);
        }
    }
    if did_crossover && let Some(other) = mate {
        interact_k[cut_k..V7_K_LEN].copy_from_slice(&other.interact_k[cut_k..V7_K_LEN]);
        if !fixed_controller && other.weights_f16.len() == weights_f16.len() {
            weights_f16[cut_w..].copy_from_slice(&other.weights_f16[cut_w..]);
        }
    }

    // 1. Perturb gene_id (smooth speciation)
    let blk_g = rng.block(Address {
        stream: Stream::Mutation,
        entity: child_id.get(),
        ordinal: tick,
        lane: trait_lane,
        draw: 0,
    });
    let (gz0, gz1) = box_muller_pair(blk_g[0], blk_g[1]);
    let (gz2, gz3) = box_muller_pair(blk_g[2], blk_g[3]);
    let g_pert = [gz0, gz1, gz2, gz3];
    for c in 0..V7_STATE_LEN {
        gene_id[c] += g_std * g_pert[c];
    }
    gene_id = normalize4_v7(gene_id);

    // 2. Perturb asymmetric 4x4 interaction matrix K
    for chunk in 0..4_u64 {
        let blk = rng.block(Address {
            stream: Stream::Mutation,
            entity: child_id.get(),
            ordinal: tick,
            lane: trait_lane,
            draw: 1 + chunk,
        });
        let (kz0, kz1) = box_muller_pair(blk[0], blk[1]);
        let (kz2, kz3) = box_muller_pair(blk[2], blk[3]);
        let ks = [kz0, kz1, kz2, kz3];
        for (k, &dz) in ks.iter().enumerate() {
            let idx = (chunk as usize) * 4 + k;
            interact_k[idx] = (interact_k[idx] + k_std * dz).clamp(-2.0, 2.0);
        }
    }

    // 3. Perturb independent F16 weights (unless fixed-controller control)
    if !fixed_controller && p_w > 0.0 {
        let w_std = v7.ecology.weight_std as f32;
        for (idx, slot) in weights_f16.iter_mut().enumerate() {
            let blk = rng.block(Address {
                stream: Stream::Mutation,
                entity: child_id.get(),
                ordinal: tick,
                lane: w_lane,
                draw: idx as u64,
            });
            if (half_open_unit(blk[0]) as f32) < p_w {
                let (dz, _) = box_muller_pair(blk[1], blk[2]);
                let cur = F16::from_bits(*slot).to_f32();
                let next = (cur + w_std * dz).clamp(-16.0, 16.0);
                *slot = F16::from_f64(f64::from(next)).to_bits();
            }
        }
    }

    Ok(V7Genome {
        gene_id,
        interact_k,
        weights_f16,
    })
}
