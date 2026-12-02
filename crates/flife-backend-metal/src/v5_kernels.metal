#include <metal_stdlib>
using namespace metal;

// FrankenLife Version 5 (`field-ecology-v5` Neural Biomorphogenesis & Ecological Field Physics)
// Apple Silicon Metal Kernels — 1:1 mirror of CPU scalar oracle `flife-engine::v5_world`.

constant int V5_PLANES = 6;
constant int V5_ACTIVE_PLANES = 5;
constant int V5_CHEM = 4;
constant int V5_INPUT_LEN = 36;
constant int V5_RAW_OUT_LEN = 16;
constant int V5_MAX_BONDS = 4;
constant int V5_MAX_BIN_CELLS = 48;
constant uint V5_NO_BOND = 0xFFFFFFFFu;

constant int PLANE_ENERGY = 0;
constant int PLANE_CHEM0 = 1;
constant int PLANE_BARRIER = 5;

constant float V5_TAU = 6.283185307179586f;
constant float V5_PI  = 3.141592653589793f;

// Frozen Stream & Lane codes matching Rust `flife_core::rng`
constant ulong STREAM_FOUNDERS = 0x666f756e64657273UL;
constant ulong STREAM_MUTATION = 0x6d75746174696f6eUL;
constant ulong STREAM_BIRTH    = 0x6269727468696e67UL;

constant ulong LANE_TOPO_0   = (1UL << 48) | 0UL;
constant ulong LANE_WEIGHT_0 = (2UL << 48) | 0UL;
constant ulong LANE_WEIGHT_1 = (2UL << 48) | 1UL;
constant ulong LANE_AFF_2    = (5UL << 48) | 2UL;
constant ulong LANE_AFF_3    = (5UL << 48) | 3UL;

// cfg_u indices (32 uints)
constant int CU_N_ORGS       = 0;
constant int CU_MAX_POP      = 1;
constant int CU_GX           = 2;
constant int CU_GY           = 3;
constant int CU_BX           = 4;
constant int CU_BY           = 5;
constant int CU_HIDDEN       = 6;
constant int CU_PARAMS       = 7;
constant int CU_VARIANT      = 8;
constant int CU_BONDS_EN     = 9;
constant int CU_MAX_VALENCE  = 10;
constant int CU_VASC_EN      = 11;
constant int CU_PRED_EN      = 12;
constant int CU_VIS_EN       = 13;
constant int CU_FAR_VIS_EN   = 14;
constant int CU_RES_EN       = 15;
constant int CU_RES_MODE     = 16; // 0=pockets, 1=sunlight, 2=vents
constant int CU_N_POCKETS    = 17;
constant int CU_CLAMP_Y      = 18;
constant int CU_OPEN_CELLS   = 19;
constant int CU_SEED_LO      = 20;
constant int CU_SEED_HI      = 21;
constant int CU_TICK_LO      = 22;
constant int CU_TICK_HI      = 23;
constant int CU_COOLDOWN_T   = 24;
constant int CU_L1_W         = 25;
constant int CU_L1_H         = 26;
constant int CU_L2_W         = 27;
constant int CU_L2_H         = 28;

// cfg_f indices (64 floats)
constant int CF_WORLD_W       = 0;
constant int CF_WORLD_H       = 1;
constant int CF_DT            = 2;
constant int CF_UPTAKE_CAP    = 3;
constant int CF_UPTAKE_HALF   = 4;
constant int CF_MAX_EFF       = 5;
constant int CF_E_SCALE       = 6;
constant int CF_BASAL         = 7;
constant int CF_NEURAL_COST   = 8;
constant int CF_BIRTH_E       = 9;
constant int CF_REPRO_RATE    = 10;
constant int CF_MIN_PAR_ATT   = 11;
constant int CF_MIN_CHILD_E   = 12;
constant int CF_MIN_PAR_AFTER = 13;
constant int CF_CORPSE_REC    = 14;
constant int CF_TINY_THRESH   = 15;
constant int CF_CELL_R        = 16;
constant int CF_DRAG_PAR      = 17;
constant int CF_ANISO_RATIO   = 18;
constant int CF_MAX_ACC       = 19;
constant int CF_MAX_SPD       = 20;
constant int CF_TURN_LIM      = 21;
constant int CF_HARD_CORE     = 22;
constant int CF_WORK_COST     = 23;
constant int CF_GRAVITY       = 24;
constant int CF_REST_LEN_D    = 25;
constant int CF_BREAK_LEN_D   = 26;
constant int CF_CBOND_RANGE_D = 27;
constant int CF_STRETCH_K     = 28;
constant int CF_BOND_DAMP     = 29;
constant int CF_BEND_K        = 30;
constant int CF_MUSC_STRETCH  = 31;
constant int CF_MUSC_BEND     = 32;
constant int CF_KIN_BOND_TH   = 33;
constant int CF_BIRTH_BOND_B  = 34;
constant int CF_ATP_COND      = 35;
constant int CF_GAP_MAX_FRAC  = 36;
constant int CF_GAP_LOSS      = 37;
constant int CF_BIO_COUP      = 38;
constant int CF_BIO_DIFF      = 39;
constant int CF_BITE_RANGE_D  = 40;
constant int CF_BITE_RATE     = 41;
constant int CF_KIN_MISMATCH  = 42;
constant int CF_PRED_EFF      = 43;
constant int CF_DETRITUS_FRAC = 44;
constant int CF_ARMOR_RED     = 45;
constant int CF_ARMOR_MAINT   = 46;
constant int CF_BITE_MAINT    = 47;
constant int CF_E_STRUCT      = 48;
constant int CF_BOND_DISC     = 49;
constant int CF_SEN_SCALE     = 50;
constant int CF_SEN_MAX       = 51;
constant int CF_SHED_RATE     = 52;
constant int CF_EMIT_RATE     = 53;
constant int CF_EMIT_COST     = 54;
constant int CF_EPI_RATE      = 55;
constant int CF_EPI_MOD       = 56;
constant int CF_ASYM_KICK     = 57;
constant int CF_RES_POWER     = 58;
constant int CF_POCKET_RAD    = 59;
constant int CF_POCKET_PER    = 60;
constant int CF_RES_BG        = 61;
constant int CF_CANOPY        = 62;
constant int CF_WALL_REST     = 63;

// Extra mutation params in cfg_f[64..70] (72 floats total)
constant int CF_MUT_SOM_P     = 64;
constant int CF_MUT_GERM_P    = 65;
constant int CF_MUT_W_STD     = 66;
constant int CF_MUT_MACRO_P   = 67;
constant int CF_MUT_T_STD     = 68;
constant int CF_MUT_EREG_P    = 69;

// Queue / stats atomic uints (16 uints)
constant int Q_FREE_TOP    = 0;
constant int Q_DEAD_CNT    = 1;
constant int Q_NEXT_CNT    = 2;
constant int Q_NEXT_ID_LO  = 3;
constant int Q_NEXT_ID_HI  = 4;
constant int Q_BIRTHS      = 5;
constant int Q_SOM_BIRTHS  = 6;
constant int Q_DEATHS      = 7;
constant int Q_REFUSED     = 8;
constant int Q_VASC_FLOW   = 9;  // f32 bits
constant int Q_PRED_FLOW   = 10; // f32 bits
constant int Q_SIG_FLOW    = 11; // f32 bits
constant int Q_RES_WSUM    = 12; // f32 bits

// Per-organism compact state (base = i * 10 float4s, meta = i * 3 uint4s, bond_ids = i * 4 ulongs):
// org_f32[b + 0]: (px, py, vx, vy)
// org_f32[b + 1]: (heading, energy, prev_energy, structural_energy)
// org_f32[b + 2]: rec (h0..h3)
// org_f32[b + 3]: c_eff
// org_f32[b + 4]: c_base
// org_f32[b + 5]: epi_kick
// org_f32[b + 6]: traits (base_bud_angle, base_valence, base_bond_bias, base_role_hunt)
// org_f32[b + 7]: eff0 (muscle_stretch, muscle_bend, role_graze, role_hunt)
// org_f32[b + 8]: eff1 (role_armor, bond_desire, bond_detach, base_role_armor)
// org_f32[b + 9]: bond_angles (ra0, ra1, ra2, ra3)
//
// org_meta[i*3 + 0]: (id_lo, id_hi, lin_lo, age_ticks)
// org_meta[i*3 + 1]: (cd_lo, gslot, generation, lin_hi)
// org_meta[i*3 + 2]: (bond_slot0, bond_slot1, bond_slot2, bond_slot3)
//
// org_bond_ids[i*4 + 0..4]: partner OrganismId (0UL = empty)
//
// Pass1 per-org buffer (p1_f32: i * 5 float4s, p1_u32: i * 2 uint4s):
// p1_f32[i*5 + 0]: (fx, fy, torque, steric_contacts)
// p1_f32[i*5 + 1]: (gap_dem, gap_scale, prey_dem, prey_scale)
// p1_f32[i*5 + 2]: h_bond_sum (h0..h3)
// p1_f32[i*5 + 3]: (e_bond_sum, uptake_req, 0, 0)
// p1_f32[i*5 + 4]: uptake_weights (w0..w3)
// p1_u32[i*2 + 0]: uptake_cells (c0..c3)
// p1_u32[i*2 + 1]: (bond_cnt, snap_mask, proposed_partner, 0)

static inline void atomic_add_f32(device atomic_uint* addr, float val) {
    if (val == 0.0f) return;
    atomic_fetch_add_explicit(
        reinterpret_cast<device atomic_float*>(addr),
        val,
        memory_order_relaxed
    );
}

static inline int try_pop_slot(device atomic_uint* free_top) {
    uint old = atomic_load_explicit(free_top, memory_order_relaxed);
    while (old > 0u) {
        if (atomic_compare_exchange_weak_explicit(
                free_top, &old, old - 1u, memory_order_relaxed, memory_order_relaxed)) {
            return int(old - 1u);
        }
    }
    return -1;
}

static inline ulong alloc_next_id(device atomic_uint* id_lo, device atomic_uint* id_hi) {
    uint lo = atomic_fetch_add_explicit(id_lo, 1u, memory_order_relaxed);
    uint hi = atomic_load_explicit(id_hi, memory_order_relaxed);
    if (lo == 0xffffffffu) {
        atomic_fetch_add_explicit(id_hi, 1u, memory_order_relaxed);
    }
    return ulong(lo) | (ulong(hi) << 32);
}

struct PhiloxBlock {
    ulong w[4];
};

static inline PhiloxBlock msl_philox4x64_10(
    ulong key0, ulong key1, ulong c0, ulong c1, ulong c2, ulong c3
) {
    const ulong M0 = 0xD2E7470EE14C6C93UL;
    const ulong M1 = 0xCA5A826395121157UL;
    const ulong W0 = 0x9E3779B97F4A7C15UL;
    const ulong W1 = 0xBB67AE8584CAA73BUL;

    if (++c0 == 0UL && ++c1 == 0UL && ++c2 == 0UL) ++c3;
    ulong k0 = key0, k1 = key1;
    for (int r = 0; r < 10; ++r) {
        ulong hi0 = mulhi(M0, c0);
        ulong lo0 = M0 * c0;
        ulong hi1 = mulhi(M1, c2);
        ulong lo1 = M1 * c2;
        c0 = hi1 ^ c1 ^ k0;
        c1 = lo1;
        c2 = hi0 ^ c3 ^ k1;
        c3 = lo0;
        k0 += W0;
        k1 += W1;
    }
    PhiloxBlock b;
    b.w[0] = c0; b.w[1] = c1; b.w[2] = c2; b.w[3] = c3;
    return b;
}

static inline float msl_unit(ulong word) {
    return float(word >> 40) * (1.0f / 16777216.0f);
}

static inline float msl_tri_noise(ulong word) {
    float a = float(uint(word & 0xffffffffUL)) * (1.0f / 4294967296.0f);
    float b = float(uint(word >> 32)) * (1.0f / 4294967296.0f);
    return (a - b) * 2.4494897f;
}

static inline float wrap_delta(float d, float span) {
    float half_s = 0.5f * span;
    if (d > half_s) return d - span;
    if (d < -half_s) return d + span;
    return d;
}

static inline float rem_euclid(float x, float m) {
    float r = fmod(x, m);
    return (r < 0.0f) ? (r + m) : r;
}

static inline float wrap_pi(float a) {
    return rem_euclid(a + V5_PI, V5_TAU) - V5_PI;
}

static inline float sigmoid_f(float x) {
    return 1.0f / (1.0f + exp(-clamp(x, -20.0f, 20.0f)));
}

static inline float4 normalize4_f(float4 v, float4 fb) {
    float n2 = dot(v, v);
    if (n2 > 1e-12f) return v * rsqrt(n2);
    return fb;
}

static inline float3 role_softmax_3_f(float hunt_l, float arm_l) {
    float l0 = 0.0f;
    float l1 = clamp(hunt_l, -12.0f, 12.0f);
    float l2 = clamp(arm_l, -12.0f, 12.0f);
    float m = max(l0, max(l1, l2));
    float e0 = exp(l0 - m);
    float e1 = exp(l1 - m);
    float e2 = exp(l2 - m);
    float inv = 1.0f / (e0 + e1 + e2);
    return float3(e0 * inv, e1 * inv, e2 * inv);
}

static inline int clamp_i(int v, int lo, int hi) {
    return max(lo, min(hi, v));
}

static inline uint valence_cap_u(float base_val, uint global_max) {
    int r = int(rint(base_val));
    int g = int(clamp(global_max, 1u, uint(V5_MAX_BONDS)));
    return uint(clamp_i(r, 1, g));
}

static inline void open_cic_weights_f(
    const device float* barrier, int gx, int gy, bool clamp_y,
    float ww, float wh, float px, float py,
    thread uint4& out_cells, thread float4& out_w
) {
    float inv_cw = float(gx) / ww;
    float inv_ch = float(gy) / wh;
    float wx = rem_euclid(px, ww);
    float wy = clamp_y ? clamp(py, 0.0f, wh - 1e-4f) : rem_euclid(py, wh);
    float ux = wx * inv_cw - 0.5f;
    float uy = wy * inv_ch - 0.5f;
    int ix0_i = int(floor(ux));
    int iy0_i = int(floor(uy));
    float fx = clamp(ux - float(ix0_i), 0.0f, 1.0f);
    float fy = clamp(uy - float(iy0_i), 0.0f, 1.0f);
    int ix0 = ix0_i % gx; if (ix0 < 0) ix0 += gx;
    int ix1 = (ix0 + 1) % gx;
    int iy0, iy1;
    if (clamp_y) {
        iy0 = clamp_i(iy0_i, 0, gy - 1);
        iy1 = clamp_i(iy0_i + 1, 0, gy - 1);
    } else {
        iy0 = iy0_i % gy; if (iy0 < 0) iy0 += gy;
        iy1 = (iy0 + 1) % gy;
    }
    uint c0 = uint(iy0 * gx + ix0);
    uint c1 = uint(iy0 * gx + ix1);
    uint c2 = uint(iy1 * gx + ix0);
    uint c3 = uint(iy1 * gx + ix1);
    out_cells = uint4(c0, c1, c2, c3);
    float w0 = (barrier[c0] < 0.5f) ? ((1.0f - fx) * (1.0f - fy)) : 0.0f;
    float w1 = (barrier[c1] < 0.5f) ? (fx * (1.0f - fy)) : 0.0f;
    float w2 = (barrier[c2] < 0.5f) ? ((1.0f - fx) * fy) : 0.0f;
    float w3 = (barrier[c3] < 0.5f) ? (fx * fy) : 0.0f;
    float ws = w0 + w1 + w2 + w3;
    if (ws > 1e-12f) {
        float inv = 1.0f / ws;
        out_w = float4(w0 * inv, w1 * inv, w2 * inv, w3 * inv);
    } else {
        out_w = float4(0.0f);
    }
}

static inline void deposit_energy_cic_atomic(
    device atomic_uint* acc_field, const device float* barrier,
    int gx, int gy, bool clamp_y, float ww, float wh, float px, float py, float amount
) {
    if (amount <= 0.0f || !isfinite(amount)) return;
    uint4 cells; float4 w;
    open_cic_weights_f(barrier, gx, gy, clamp_y, ww, wh, px, py, cells, w);
    if (w.x > 0.0f) atomic_add_f32(&acc_field[cells.x], amount * w.x);
    if (w.y > 0.0f) atomic_add_f32(&acc_field[cells.y], amount * w.y);
    if (w.z > 0.0f) atomic_add_f32(&acc_field[cells.z], amount * w.z);
    if (w.w > 0.0f) atomic_add_f32(&acc_field[cells.w], amount * w.w);
}

static inline void deposit_chem_cic_atomic(
    device atomic_uint* acc_field, const device float* barrier,
    int gx, int gy, bool clamp_y, float ww, float wh, float px, float py, float amount, float4 dir
) {
    if (amount <= 0.0f || !isfinite(amount)) return;
    uint4 cells; float4 w;
    open_cic_weights_f(barrier, gx, gy, clamp_y, ww, wh, px, py, cells, w);
    uint n = uint(gx * gy);
    uint cs[4] = { cells.x, cells.y, cells.z, cells.w };
    float ws[4] = { w.x, w.y, w.z, w.w };
    for (int k = 0; k < 4; ++k) {
        if (ws[k] > 0.0f) {
            float m = amount * ws[k];
            uint c = cs[k];
            atomic_add_f32(&acc_field[1u * n + c], m * dir.x);
            atomic_add_f32(&acc_field[2u * n + c], m * dir.y);
            atomic_add_f32(&acc_field[3u * n + c], m * dir.z);
            atomic_add_f32(&acc_field[4u * n + c], m * dir.w);
        }
    }
}

// ===========================================================================
// 1. Tick Prep, Spatial Hash & Cell Occupancy
// ===========================================================================
kernel void v5_zero_bins_and_acc(
    constant uint* cfg_u [[buffer(0)]],
    device uint* bin_counts [[buffer(1)]],
    device uint* cell_occ [[buffer(2)]],
    device uint* cell_demand [[buffer(3)]],
    device uint* acc_field [[buffer(4)]],
    device uint* queues [[buffer(5)]],
    uint tid [[thread_position_in_grid]]
) {
    uint n_bins = cfg_u[CU_BX] * cfg_u[CU_BY];
    uint n_cells = cfg_u[CU_GX] * cfg_u[CU_GY];
    uint n_acc = uint(V5_ACTIVE_PLANES) * n_cells;
    if (tid < n_bins) bin_counts[tid] = 0u;
    if (tid < n_cells) {
        cell_occ[tid] = 0u;
        cell_demand[tid] = 0u;
    }
    if (tid < n_acc) acc_field[tid] = 0u;
    if (tid == 0u) {
        queues[Q_DEAD_CNT] = 0u;
        queues[Q_NEXT_CNT] = 0u;
        queues[Q_RES_WSUM] = 0u;
    }
}

kernel void v5_bin_and_occ(
    constant uint* cfg_u [[buffer(0)]],
    constant float* cfg_f [[buffer(1)]],
    const device float4* org_cur [[buffer(2)]],
    device atomic_uint* bin_counts [[buffer(3)]],
    device uint* bin_entries [[buffer(4)]],
    device atomic_uint* cell_occ [[buffer(5)]],
    uint i [[thread_position_in_grid]]
) {
    uint n_orgs = cfg_u[CU_N_ORGS];
    if (i >= n_orgs) return;
    float4 p0 = org_cur[i * 10u + 0u];
    int bx_n = int(cfg_u[CU_BX]), by_n = int(cfg_u[CU_BY]);
    int gx = int(cfg_u[CU_GX]), gy = int(cfg_u[CU_GY]);
    bool clamp_y = (cfg_u[CU_CLAMP_Y] != 0u);
    float ww = cfg_f[CF_WORLD_W], wh = cfg_f[CF_WORLD_H];

    float wx = rem_euclid(p0.x, ww);
    float wy = clamp_y ? clamp(p0.y, 0.0f, wh - 1e-4f) : rem_euclid(p0.y, wh);

    int bx = int(floor(wx * (float(bx_n) / ww))) % bx_n; if (bx < 0) bx += bx_n;
    int by = clamp_y ? clamp_i(int(floor(wy * (float(by_n) / wh))), 0, by_n - 1)
                     : (int(floor(wy * (float(by_n) / wh))) % by_n);
    if (!clamp_y && by < 0) by += by_n;
    uint bidx = uint(by * bx_n + bx);
    uint slot = atomic_fetch_add_explicit(&bin_counts[bidx], 1u, memory_order_relaxed);
    if (slot < uint(V5_MAX_BIN_CELLS)) {
        bin_entries[bidx * uint(V5_MAX_BIN_CELLS) + slot] = i;
    }

    int cx = int(floor(wx * (float(gx) / ww))) % gx; if (cx < 0) cx += gx;
    int cy = clamp_y ? clamp_i(int(floor(wy * (float(gy) / wh))), 0, gy - 1)
                     : (int(floor(wy * (float(gy) / wh))) % gy);
    if (!clamp_y && cy < 0) cy += gy;
    atomic_fetch_add_explicit(&cell_occ[uint(cy * gx + cx)], 1u, memory_order_relaxed);
}

// ===========================================================================
// 2. Pass 1 — Steric, Predation Demand, Bond Mechanics & Mutual Proposals
// ===========================================================================
kernel void v5_pass1_biophysics(
    constant uint* cfg_u [[buffer(0)]],
    constant float* cfg_f [[buffer(1)]],
    const device float4* org_cur [[buffer(2)]],
    const device uint4* meta_cur [[buffer(3)]],
    const device ulong* bond_ids_cur [[buffer(4)]],
    const device float* field_cur [[buffer(5)]],
    const device uint* bin_counts [[buffer(6)]],
    const device uint* bin_entries [[buffer(7)]],
    device float4* p1_f32 [[buffer(8)]],
    device uint4* p1_u32 [[buffer(9)]],
    device atomic_uint* cell_demand [[buffer(10)]],
    uint i [[thread_position_in_grid]]
) {
    uint n_orgs = cfg_u[CU_N_ORGS];
    if (i >= n_orgs) return;

    uint bi = i * 10u;
    float4 p0 = org_cur[bi + 0u];
    float4 p1 = org_cur[bi + 1u];
    float4 cbi = org_cur[bi + 4u];
    float4 tri = org_cur[bi + 6u];
    float4 e0i = org_cur[bi + 7u];
    float4 e1i = org_cur[bi + 8u];
    float4 rangi = org_cur[bi + 9u];

    uint4 m0i = meta_cur[i * 3u + 0u];
    uint4 bslots_i = meta_cur[i * 3u + 2u];
    ulong idi = ulong(m0i.x) | (ulong(m0i.y) << 32);

    uint bs_i[4] = { bslots_i.x, bslots_i.y, bslots_i.z, bslots_i.w };
    ulong bid_i[4] = {
        bond_ids_cur[i * 4u + 0u], bond_ids_cur[i * 4u + 1u],
        bond_ids_cur[i * 4u + 2u], bond_ids_cur[i * 4u + 3u]
    };
    float ra_i[4] = { rangi.x, rangi.y, rangi.z, rangi.w };

    uint active_bonds_i = 0u;
    for (int k = 0; k < 4; ++k) {
        if (bs_i[k] != V5_NO_BOND && bid_i[k] != 0UL) active_bonds_i++;
    }
    uint global_max_val = cfg_u[CU_MAX_VALENCE];
    uint cap_i = valence_cap_u(tri.y, global_max_val);
    bool bonds_en = (cfg_u[CU_BONDS_EN] != 0u);
    bool vasc_en = (cfg_u[CU_VASC_EN] != 0u);
    bool pred_en = (cfg_u[CU_PRED_EN] != 0u);
    bool clamp_y = (cfg_u[CU_CLAMP_Y] != 0u);

    bool want_cbond = bonds_en && (active_bonds_i < cap_i) && (e1i.y > 0.5f) && (e1i.z <= 0.5f);

    float ww = cfg_f[CF_WORLD_W], wh = cfg_f[CF_WORLD_H], dt = cfg_f[CF_DT];
    float d0 = 2.0f * cfg_f[CF_CELL_R];
    float inv_d0 = 1.0f / max(d0, 1e-6f);
    float l0 = d0 * cfg_f[CF_REST_LEN_D];
    float l_break = d0 * cfg_f[CF_BREAK_LEN_D];
    float r_cbond = d0 * cfg_f[CF_CBOND_RANGE_D];
    float r_bite = d0 * cfg_f[CF_BITE_RANGE_D];
    float max_r = max(d0, max(r_bite, r_cbond));
    float max_r2 = max_r * max_r;
    float arm_i = e1i.x;
    float shield_i = clamp(1.0f - cfg_f[CF_ARMOR_RED] * arm_i * sqrt(max(0.0f, arm_i)), 0.0f, 1.0f);

    float fx = 0.0f, fy = 0.0f, torque = 0.0f, steric_c = 0.0f;
    float pred_dem = 0.0f, gap_dem = 0.0f;
    float4 h_bond_sum = float4(0.0f);
    float e_bond_sum = 0.0f;
    uint bond_cnt = 0u;
    uint snap_mask = 0u;

    uint best_prop_j = V5_NO_BOND;
    float best_prop_d2 = r_cbond * r_cbond;
    ulong best_prop_id = 0xFFFFFFFFFFFFFFFFUL;

    // 2A) 3x3 spatial bin scan: steric repulsion ONLY + predation demand + contact-bond proposal
    int bx_n = int(cfg_u[CU_BX]), by_n = int(cfg_u[CU_BY]);
    float wx = rem_euclid(p0.x, ww);
    float wy = clamp_y ? clamp(p0.y, 0.0f, wh - 1e-4f) : rem_euclid(p0.y, wh);
    int bx0 = int(floor(wx * (float(bx_n) / ww))) % bx_n; if (bx0 < 0) bx0 += bx_n;
    int by0 = clamp_y ? clamp_i(int(floor(wy * (float(by_n) / wh))), 0, by_n - 1)
                      : (int(floor(wy * (float(by_n) / wh))) % by_n);
    if (!clamp_y && by0 < 0) by0 += by_n;

    for (int dy_b = -1; dy_b <= 1; ++dy_b) {
        int by_i = by0 + dy_b;
        if (clamp_y && (by_i < 0 || by_i >= by_n)) continue;
        int by = by_i % by_n; if (by < 0) by += by_n;
        for (int dx_b = -1; dx_b <= 1; ++dx_b) {
            int bx = (bx0 + dx_b) % bx_n; if (bx < 0) bx += bx_n;
            uint bidx = uint(by * bx_n + bx);
            uint cnt = min(bin_counts[bidx], uint(V5_MAX_BIN_CELLS));
            uint base = bidx * uint(V5_MAX_BIN_CELLS);
            for (uint s = 0u; s < cnt; ++s) {
                uint j = bin_entries[base + s];
                if (j == i) continue;
                uint bj = j * 10u;
                float4 pj0 = org_cur[bj + 0u];
                float dx = wrap_delta(pj0.x - p0.x, ww);
                float dy = clamp_y ? (pj0.y - p0.y) : wrap_delta(pj0.y - p0.y, wh);
                float d2 = dx * dx + dy * dy;
                if (d2 >= max_r2) continue;
                float d = sqrt(d2);
                float ux, uy;
                if (d > 1e-6f) {
                    float inv_d = 1.0f / d;
                    ux = dx * inv_d; uy = dy * inv_d;
                } else {
                    float ang = rem_euclid(float(i) * 1.61803399f, V5_TAU);
                    ux = cos(ang); uy = sin(ang);
                }

                if (d < d0 && cfg_f[CF_HARD_CORE] > 0.0f) {
                    float ov = max(0.0f, 1.0f - d * inv_d0);
                    float f_rep = -cfg_f[CF_HARD_CORE] * ov * sqrt(ov);
                    fx += f_rep * ux;
                    fy += f_rep * uy;
                    steric_c += ov;
                }

                uint4 m0j = meta_cur[j * 3u + 0u];
                ulong idj = ulong(m0j.x) | (ulong(m0j.y) << 32);
                bool already_bonded =
                    (bs_i[0] == j && bid_i[0] == idj) ||
                    (bs_i[1] == j && bid_i[1] == idj) ||
                    (bs_i[2] == j && bid_i[2] == idj) ||
                    (bs_i[3] == j && bid_i[3] == idj);
                if (already_bonded) continue;

                float4 cbj = org_cur[bj + 4u];
                float q_mhc = dot(cbi, cbj);

                if (pred_en && d < r_bite) {
                    float mismatch = clamp(0.5f * (1.0f - q_mhc), 0.0f, 1.0f);
                    float hj_raw = org_cur[bj + 7u].w;
                    float hunt_j = hj_raw * sqrt(max(0.0f, hj_raw));
                    if (mismatch > cfg_f[CF_KIN_MISMATCH] && hj_raw > 0.01f) {
                        uint4 bsj_b = meta_cur[j * 3u + 2u];
                        uint bcj_b = uint(bsj_b.x != V5_NO_BOND) + uint(bsj_b.y != V5_NO_BOND)
                                   + uint(bsj_b.z != V5_NO_BOND) + uint(bsj_b.w != V5_NO_BOND);
                        float brace_j = 0.30f + 0.35f * float(min(bcj_b, 2u));
                        float wb = max(0.0f, 1.0f - d / r_bite);
                        pred_dem += cfg_f[CF_BITE_RATE] * hunt_j * brace_j * shield_i * wb * dt;
                    }
                }

                if (want_cbond && d < r_cbond && q_mhc >= cfg_f[CF_KIN_BOND_TH]) {
                    float4 e1j = org_cur[bj + 8u];
                    if (e1j.y > 0.5f && e1j.z <= 0.5f) {
                        uint4 bsj = meta_cur[j * 3u + 2u];
                        uint bcj = uint(bsj.x != V5_NO_BOND) + uint(bsj.y != V5_NO_BOND)
                                 + uint(bsj.z != V5_NO_BOND) + uint(bsj.w != V5_NO_BOND);
                        uint cap_j = valence_cap_u(org_cur[bj + 6u].y, global_max_val);
                        if (bcj < cap_j) {
                            if (d2 < best_prop_d2 - 1e-6f || (fabs(d2 - best_prop_d2) <= 1e-6f && idj < best_prop_id)) {
                                best_prop_d2 = d2;
                                best_prop_j = j;
                                best_prop_id = idj;
                            }
                        }
                    }
                }
            }
        }
    }

    // 2B) Explicit persistent symmetric bond loop (0..4)
    if (bonds_en) {
        float kb_base = cfg_f[CF_BEND_K];
        for (int k = 0; k < 4; ++k) {
            uint j = bs_i[k];
            ulong target_id = bid_i[k];
            if (j == V5_NO_BOND || target_id == 0UL) continue;
            if (j >= n_orgs) { snap_mask |= (1u << k); continue; }
            uint4 m0j = meta_cur[j * 3u + 0u];
            ulong idj = ulong(m0j.x) | (ulong(m0j.y) << 32);
            if (idj != target_id) { snap_mask |= (1u << k); continue; }

            // Find reciprocal slot on j
            uint4 bsj = meta_cur[j * 3u + 2u];
            float4 rangj = org_cur[j * 10u + 9u];
            int k_back = -1;
            float ra_j = 0.0f;
            if (bsj.x == i && bond_ids_cur[j * 4u + 0u] == idi) { k_back = 0; ra_j = rangj.x; }
            else if (bsj.y == i && bond_ids_cur[j * 4u + 1u] == idi) { k_back = 1; ra_j = rangj.y; }
            else if (bsj.z == i && bond_ids_cur[j * 4u + 2u] == idi) { k_back = 2; ra_j = rangj.z; }
            else if (bsj.w == i && bond_ids_cur[j * 4u + 3u] == idi) { k_back = 3; ra_j = rangj.w; }
            if (k_back < 0) { snap_mask |= (1u << k); continue; }

            uint bj = j * 10u;
            float4 pj0 = org_cur[bj + 0u];
            float4 pj1 = org_cur[bj + 1u];
            float4 e0j = org_cur[bj + 7u];
            float4 e1j = org_cur[bj + 8u];

            float dx = wrap_delta(pj0.x - p0.x, ww);
            float dy = clamp_y ? (pj0.y - p0.y) : wrap_delta(pj0.y - p0.y, wh);
            float d = sqrt(dx * dx + dy * dy);
            if (d > l_break || e1i.z > 0.6f || e1j.z > 0.6f) {
                snap_mask |= (1u << k);
                continue;
            }
            float ux, uy;
            if (d > 1e-6f) {
                float inv_d = 1.0f / d;
                ux = dx * inv_d; uy = dy * inv_d;
            } else {
                ux = cos(p1.x); uy = sin(p1.x);
            }
            float perp_x = -uy, perp_y = ux;

            // Hooke stretch + symmetric active muscle + Kelvin-Voigt damping
            float musc_avg = 0.5f * (e0i.x + e0j.x);
            float l_eq = l0 * (1.0f + cfg_f[CF_MUSC_STRETCH] * musc_avg);
            float f_st = cfg_f[CF_STRETCH_K] * (d - l_eq);
            float v_rel = (pj0.z - p0.z) * ux + (pj0.w - p0.w) * uy;
            float f_rad = f_st + cfg_f[CF_BOND_DAMP] * v_rel;
            fx += f_rad * ux;
            fy += f_rad * uy;

            // Exact Lagrangian angular bending stiffness + active muscle wave
            if (kb_base > 0.0f) {
                float mean_arm = 0.5f * (e1i.x + e1j.x);
                float kb_eff = kb_base * (0.5f + 1.5f * mean_arm);

                float ang_i = p1.x + ra_i[k] + cfg_f[CF_MUSC_BEND] * e0i.y;
                float uix = cos(ang_i), uiy = sin(ang_i);
                float dpsi_i = atan2(uix * uy - uiy * ux, uix * ux + uiy * uy);

                float ang_j = pj1.x + ra_j + cfg_f[CF_MUSC_BEND] * e0j.y;
                float ujx = cos(ang_j), ujy = sin(ang_j);
                float dpsi_j = atan2(ujx * (-uy) - ujy * (-ux), ujx * (-ux) + ujy * (-uy));

                torque += kb_eff * dpsi_i;
                float d_eff = max(d, 0.5f * d0);
                float f_tr = kb_eff * (dpsi_i + dpsi_j) / d_eff;
                fx += f_tr * perp_x;
                fy += f_tr * perp_y;
            }

            if (vasc_en) {
                if (p1.y > pj1.y) {
                    gap_dem += cfg_f[CF_ATP_COND] * (p1.y - pj1.y) * dt;
                }
                h_bond_sum += org_cur[bj + 2u];
                e_bond_sum += pj1.y;
            }
            bond_cnt += 1u;
        }
    }

    float gap_scale = (gap_dem > 1e-12f) ? clamp((cfg_f[CF_GAP_MAX_FRAC] * p1.y) / gap_dem, 0.0f, 1.0f) : 1.0f;
    // INV-05 single-spend guarantee: outgoing vascular + predation losses share ONE E_i pool!
    float avail_for_pred = max(0.0f, 0.98f * p1.y - gap_dem * gap_scale);
    float prey_scale = (pred_dem > 1e-12f) ? clamp(avail_for_pred / pred_dem, 0.0f, 1.0f) : 1.0f;

    // 2C) 3-way Pareto grazer field uptake demand (INV-04)
    int gx = int(cfg_u[CU_GX]), gy = int(cfg_u[CU_GY]);
    uint n_cells = uint(gx * gy);
    const device float* barrier = field_cur + uint(PLANE_BARRIER) * n_cells;
    uint4 u_cells; float4 u_w;
    open_cic_weights_f(barrier, gx, gy, clamp_y, ww, wh, p0.x, p0.y, u_cells, u_w);
    float loc_e = field_cur[u_cells.x] * u_w.x + field_cur[u_cells.y] * u_w.y
                + field_cur[u_cells.z] * u_w.z + field_cur[u_cells.w] * u_w.w;
    float graze_mult = 0.05f + 0.95f * e0i.z * sqrt(max(0.0f, e0i.z));
    float eff_cap = cfg_f[CF_UPTAKE_CAP] * graze_mult;
    float u_req = (loc_e > 0.0f && eff_cap > 0.0f)
        ? (eff_cap * (loc_e / (loc_e + cfg_f[CF_UPTAKE_HALF])) * dt) : 0.0f;
    if (u_req > 0.0f) {
        if (u_w.x > 0.0f) atomic_add_f32(&cell_demand[u_cells.x], u_req * u_w.x);
        if (u_w.y > 0.0f) atomic_add_f32(&cell_demand[u_cells.y], u_req * u_w.y);
        if (u_w.z > 0.0f) atomic_add_f32(&cell_demand[u_cells.z], u_req * u_w.z);
        if (u_w.w > 0.0f) atomic_add_f32(&cell_demand[u_cells.w], u_req * u_w.w);
    }

    p1_f32[i * 5u + 0u] = float4(fx, fy, torque, steric_c);
    p1_f32[i * 5u + 1u] = float4(gap_dem, gap_scale, pred_dem, prey_scale);
    p1_f32[i * 5u + 2u] = h_bond_sum;
    p1_f32[i * 5u + 3u] = float4(e_bond_sum, u_req, 0.0f, 0.0f);
    p1_f32[i * 5u + 4u] = u_w;
    p1_u32[i * 2u + 0u] = u_cells;
    p1_u32[i * 2u + 1u] = uint4(bond_cnt, snap_mask, best_prop_j, 0u);
}

kernel void v5_uptake_grant_and_debit(
    constant uint* cfg_u [[buffer(0)]],
    const device float* field_cur [[buffer(1)]],
    const device uint* cell_demand_u [[buffer(2)]],
    device float* cell_grant_scale [[buffer(3)]],
    device float* field_post [[buffer(4)]],
    uint c [[thread_position_in_grid]]
) {
    uint n = cfg_u[CU_GX] * cfg_u[CU_GY];
    if (c >= n) return;
    float dem = as_type<float>(cell_demand_u[c]);
    float avail = field_cur[c];
    float gs = (dem > avail && dem > 0.0f) ? clamp(avail / dem, 0.0f, 1.0f) : 1.0f;
    cell_grant_scale[c] = gs;
    field_post[c] = max(0.0f, avail - dem * gs);
    for (uint p = 1u; p < uint(V5_PLANES); ++p) {
        field_post[p * n + c] = field_cur[p * n + c];
    }
}

// ===========================================================================
// 3. Vision Helper + Pass 2 (3-Level Vision, 36->H->16 Brain, Settle, Mitosis)
// ===========================================================================
static inline void sample_level_v5(
    const device float* planes, int lw, int lh, bool clamp_y,
    float ww, float wh, float px, float py,
    float4 c_base, float4 c_eff, bool want_epi,
    thread float& e_val, thread float2& ge,
    thread float& k_val, thread float2& gk,
    thread float& o_val, thread float2& go,
    thread float& ep_val, thread float2& gep
) {
    float inv_cw = float(lw) / ww;
    float inv_ch = float(lh) / wh;
    float wx = rem_euclid(px, ww);
    float wy = clamp_y ? clamp(py, 0.0f, wh - 1e-4f) : rem_euclid(py, wh);
    float ux = wx * inv_cw - 0.5f;
    float uy = wy * inv_ch - 0.5f;
    int ix0_i = int(floor(ux));
    int iy0_i = int(floor(uy));
    float tx = clamp(ux - float(ix0_i), 0.0f, 1.0f);
    float ty = clamp(uy - float(iy0_i), 0.0f, 1.0f);
    int ix0 = ix0_i % lw; if (ix0 < 0) ix0 += lw;
    int ix1 = (ix0 + 1) % lw;
    int iy0, iy1;
    if (clamp_y) {
        iy0 = clamp_i(iy0_i, 0, lh - 1);
        iy1 = clamp_i(iy0_i + 1, 0, lh - 1);
    } else {
        iy0 = iy0_i % lh; if (iy0 < 0) iy0 += lh;
        iy1 = (iy0 + 1) % lh;
    }
    uint n = uint(lw * lh);
    uint cs[4] = { uint(iy0*lw+ix0), uint(iy0*lw+ix1), uint(iy1*lw+ix0), uint(iy1*lw+ix1) };
    float w00 = (1.0f-tx)*(1.0f-ty), w10 = tx*(1.0f-ty), w01 = (1.0f-tx)*ty, w11 = tx*ty;

    float e00 = planes[cs[0]], e10 = planes[cs[1]], e01 = planes[cs[2]], e11 = planes[cs[3]];
    e_val = w00*e00 + w10*e10 + w01*e01 + w11*e11;
    ge = float2(((e10-e00)*(1.0f-ty) + (e11-e01)*ty)*inv_cw,
                ((e01-e00)*(1.0f-tx) + (e11-e10)*tx)*inv_ch);

    float ks[4], os[4], eps[4];
    for (int k = 0; k < 4; ++k) {
        uint c = cs[k];
        float4 m = float4(planes[n+c], planes[2u*n+c], planes[3u*n+c], planes[4u*n+c]);
        float db = dot(m, c_base);
        float perp2 = max(0.0f, dot(m, m) - db * db);
        float anti = max(0.0f, -db);
        ks[k] = db;
        os[k] = max(0.0f, sqrt(perp2 + anti * anti + 1e-8f) - 1e-4f);
        eps[k] = want_epi ? dot(m, c_eff) : 0.0f;
    }
    k_val = w00*ks[0] + w10*ks[1] + w01*ks[2] + w11*ks[3];
    gk = float2(((ks[1]-ks[0])*(1.0f-ty) + (ks[3]-ks[2])*ty)*inv_cw,
                ((ks[2]-ks[0])*(1.0f-tx) + (ks[3]-ks[1])*tx)*inv_ch);
    o_val = w00*os[0] + w10*os[1] + w01*os[2] + w11*os[3];
    go = float2(((os[1]-os[0])*(1.0f-ty) + (os[3]-os[2])*ty)*inv_cw,
                ((os[2]-os[0])*(1.0f-tx) + (os[3]-os[1])*tx)*inv_ch);
    ep_val = w00*eps[0] + w10*eps[1] + w01*eps[2] + w11*eps[3];
    gep = float2(((eps[1]-eps[0])*(1.0f-ty) + (eps[3]-eps[2])*ty)*inv_cw,
                 ((eps[2]-eps[0])*(1.0f-tx) + (eps[3]-eps[1])*tx)*inv_ch);
}

static inline void sample_scalar_v5(
    const device float* plane, int lw, int lh, bool clamp_y,
    float ww, float wh, float px, float py,
    thread float& val, thread float2& g
) {
    float inv_cw = float(lw) / ww;
    float inv_ch = float(lh) / wh;
    float wx = rem_euclid(px, ww);
    float wy = clamp_y ? clamp(py, 0.0f, wh - 1e-4f) : rem_euclid(py, wh);
    float ux = wx * inv_cw - 0.5f;
    float uy = wy * inv_ch - 0.5f;
    int ix0_i = int(floor(ux));
    int iy0_i = int(floor(uy));
    float tx = clamp(ux - float(ix0_i), 0.0f, 1.0f);
    float ty = clamp(uy - float(iy0_i), 0.0f, 1.0f);
    int ix0 = ix0_i % lw; if (ix0 < 0) ix0 += lw;
    int ix1 = (ix0 + 1) % lw;
    int iy0, iy1;
    if (clamp_y) {
        iy0 = clamp_i(iy0_i, 0, lh - 1);
        iy1 = clamp_i(iy0_i + 1, 0, lh - 1);
    } else {
        iy0 = iy0_i % lh; if (iy0 < 0) iy0 += lh;
        iy1 = (iy0 + 1) % lh;
    }
    float v00 = plane[iy0*lw+ix0], v10 = plane[iy0*lw+ix1];
    float v01 = plane[iy1*lw+ix0], v11 = plane[iy1*lw+ix1];
    val = (1.0f-tx)*(1.0f-ty)*v00 + tx*(1.0f-ty)*v10 + (1.0f-tx)*ty*v01 + tx*ty*v11;
    g = float2(((v10-v00)*(1.0f-ty) + (v11-v01)*ty)*inv_cw,
               ((v01-v00)*(1.0f-tx) + (v11-v10)*tx)*inv_ch);
}

static inline void drag_coeffs_f(float gamma, float dt, thread float& dec, thread float& frc) {
    if (gamma > 1e-6f) {
        dec = exp(-gamma * dt);
        frc = (1.0f - dec) / gamma;
    } else {
        dec = 1.0f;
        frc = dt;
    }
}

kernel void v5_pass2_neural_settle(
    constant uint* cfg_u [[buffer(0)]],
    constant float* cfg_f [[buffer(1)]],
    const device float4* org_cur [[buffer(2)]],
    const device uint4* meta_cur [[buffer(3)]],
    const device ulong* bond_ids_cur [[buffer(4)]],
    const device float4* p1_f32 [[buffer(5)]],
    const device uint4* p1_u32 [[buffer(6)]],
    const device float* field_cur [[buffer(7)]],
    const device float* l1_planes [[buffer(8)]],
    const device float* l2_planes [[buffer(9)]],
    const device float* cell_grant_scale [[buffer(10)]],
    const device uint* bin_counts [[buffer(11)]],
    const device uint* bin_entries [[buffer(12)]],
    device half* weights_slab [[buffer(13)]],
    device float4* org_next [[buffer(14)]],
    device uint4* meta_next [[buffer(15)]],
    device ulong* bond_ids_next [[buffer(16)]],
    device atomic_uint* acc_field [[buffer(17)]],
    device atomic_uint* queues [[buffer(18)]],
    device uint* free_slots [[buffer(19)]],
    device uint* dead_slots [[buffer(20)]],
    device uint* old_to_new [[buffer(21)]],
    device uint* new_to_old [[buffer(22)]],
    device uint* post_p2_has_free [[buffer(23)]],
    uint i [[thread_position_in_grid]]
) {
    uint n_orgs = cfg_u[CU_N_ORGS];
    if (i >= n_orgs) return;

    uint bi = i * 10u;
    float4 p0 = org_cur[bi + 0u];
    float4 p1_org = org_cur[bi + 1u];
    float4 h_cur = org_cur[bi + 2u];
    float4 c_eff_cur = org_cur[bi + 3u];
    float4 c_base = org_cur[bi + 4u];
    float4 ekick = org_cur[bi + 5u];
    float4 tri = org_cur[bi + 6u];
    float4 e0i = org_cur[bi + 7u];
    float4 e1i = org_cur[bi + 8u];
    float4 rangi = org_cur[bi + 9u];

    uint4 m0 = meta_cur[i * 3u + 0u];
    uint4 m1 = meta_cur[i * 3u + 1u];
    uint4 bslots_i = meta_cur[i * 3u + 2u];
    ulong idi = ulong(m0.x) | (ulong(m0.y) << 32);
    uint gslot_i = m1.y;
    uint gen_i = m1.z;

    float4 pf0 = p1_f32[i * 5u + 0u];
    float4 pf1 = p1_f32[i * 5u + 1u];
    float4 h_bsum = p1_f32[i * 5u + 2u];
    float4 pf3 = p1_f32[i * 5u + 3u];
    float4 u_w = p1_f32[i * 5u + 4u];
    uint4 u_cells = p1_u32[i * 2u + 0u];
    uint4 pu1 = p1_u32[i * 2u + 1u];

    uint bond_cnt = pu1.x;
    uint snap_mask = pu1.y;

    int gx = int(cfg_u[CU_GX]), gy = int(cfg_u[CU_GY]);
    uint n_cells = uint(gx * gy);
    const device float* barrier = field_cur + uint(PLANE_BARRIER) * n_cells;
    float ww = cfg_f[CF_WORLD_W], wh = cfg_f[CF_WORLD_H], dt = cfg_f[CF_DT];
    bool clamp_y = (cfg_u[CU_CLAMP_Y] != 0u);
    bool bonds_en = (cfg_u[CU_BONDS_EN] != 0u);
    bool vasc_en = (cfg_u[CU_VASC_EN] != 0u);
    bool pred_en = (cfg_u[CU_PRED_EN] != 0u);
    bool vis_en = (cfg_u[CU_VIS_EN] != 0u);
    bool far_vis = (cfg_u[CU_FAR_VIS_EN] != 0u);

    float ei = p1_org.y;
    float prev_ei = p1_org.z;
    float e_struct_i = p1_org.w;
    float heading_i = p1_org.x;

    // 1) Settle conserved uptake (INV-04)
    float u_grant = 0.0f;
    if (pf3.y > 0.0f) {
        u_grant = pf3.y * (u_w.x * cell_grant_scale[u_cells.x]
                         + u_w.y * cell_grant_scale[u_cells.y]
                         + u_w.z * cell_grant_scale[u_cells.z]
                         + u_w.w * cell_grant_scale[u_cells.w]);
    }
    float u_gain = min(u_grant, u_grant * cfg_f[CF_MAX_EFF]);

    // 2) Settle exact bond-routed ATP circulation (Transfer::Trophallaxis)
    float local_vasc = 0.0f;
    float local_pred = 0.0f;
    float local_sig = 0.0f;
    float gap_out = 0.0f, gap_in = 0.0f;
    uint bs_i[4] = { bslots_i.x, bslots_i.y, bslots_i.z, bslots_i.w };
    ulong bid_i[4] = {
        bond_ids_cur[i * 4u + 0u], bond_ids_cur[i * 4u + 1u],
        bond_ids_cur[i * 4u + 2u], bond_ids_cur[i * 4u + 3u]
    };
    if (bonds_en && vasc_en) {
        float loss = cfg_f[CF_GAP_LOSS];
        for (int k = 0; k < 4; ++k) {
            if (bs_i[k] == V5_NO_BOND || bid_i[k] == 0UL || ((snap_mask & (1u << k)) != 0u)) continue;
            uint j = bs_i[k];
            float ej = org_cur[j * 10u + 1u].y;
            if (ei > ej) {
                float paid = cfg_f[CF_ATP_COND] * (ei - ej) * dt * pf1.y;
                gap_out += paid;
                local_vasc += paid * (1.0f - loss);
            } else if (ej > ei) {
                float gs_j = p1_f32[j * 5u + 1u].y;
                float paid = cfg_f[CF_ATP_COND] * (ej - ei) * dt * gs_j;
                gap_in += paid * (1.0f - loss);
            }
        }
    }

    // 3) Settle exact contact predation (Transfer::LyticRelease)
    float pred_out = 0.0f, pred_in = 0.0f;
    if (pred_en) {
        float d0 = 2.0f * cfg_f[CF_CELL_R];
        float r_bite = d0 * cfg_f[CF_BITE_RANGE_D];
        float r_bite2 = r_bite * r_bite;
        int bx_n = int(cfg_u[CU_BX]), by_n = int(cfg_u[CU_BY]);
        float wx = rem_euclid(p0.x, ww);
        float wy = clamp_y ? clamp(p0.y, 0.0f, wh - 1e-4f) : rem_euclid(p0.y, wh);
        int bx0 = int(floor(wx * (float(bx_n) / ww))) % bx_n; if (bx0 < 0) bx0 += bx_n;
        int by0 = clamp_y ? clamp_i(int(floor(wy * (float(by_n) / wh))), 0, by_n - 1)
                          : (int(floor(wy * (float(by_n) / wh))) % by_n);
        if (!clamp_y && by0 < 0) by0 += by_n;
        float arm_i = e1i.x;
        float shield_i = clamp(1.0f - cfg_f[CF_ARMOR_RED] * arm_i * sqrt(max(0.0f, arm_i)), 0.0f, 1.0f);
        float hi_raw = e0i.w;
        float hunt_i = hi_raw * sqrt(max(0.0f, hi_raw));

        for (int dy_b = -1; dy_b <= 1; ++dy_b) {
            int by_i = by0 + dy_b;
            if (clamp_y && (by_i < 0 || by_i >= by_n)) continue;
            int by = by_i % by_n; if (by < 0) by += by_n;
            for (int dx_b = -1; dx_b <= 1; ++dx_b) {
                int bx = (bx0 + dx_b) % bx_n; if (bx < 0) bx += bx_n;
                uint bidx = uint(by * bx_n + bx);
                uint cnt = min(bin_counts[bidx], uint(V5_MAX_BIN_CELLS));
                uint base = bidx * uint(V5_MAX_BIN_CELLS);
                for (uint s = 0u; s < cnt; ++s) {
                    uint j = bin_entries[base + s];
                    if (j == i) continue;
                    uint4 m0j = meta_cur[j * 3u + 0u];
                    ulong idj = ulong(m0j.x) | (ulong(m0j.y) << 32);
                    if ((bs_i[0]==j && bid_i[0]==idj) || (bs_i[1]==j && bid_i[1]==idj)
                        || (bs_i[2]==j && bid_i[2]==idj) || (bs_i[3]==j && bid_i[3]==idj)) continue;
                    uint bj = j * 10u;
                    float4 pj0 = org_cur[bj + 0u];
                    float dx = wrap_delta(pj0.x - p0.x, ww);
                    float dy = clamp_y ? (pj0.y - p0.y) : wrap_delta(pj0.y - p0.y, wh);
                    float d2 = dx * dx + dy * dy;
                    if (d2 >= r_bite2) continue;
                    float q_mhc = dot(c_base, org_cur[bj + 4u]);
                    float mismatch = clamp(0.5f * (1.0f - q_mhc), 0.0f, 1.0f);
                    if (mismatch <= cfg_f[CF_KIN_MISMATCH]) continue;
                    float wb = max(0.0f, 1.0f - sqrt(d2) / r_bite);

                    float hj_raw = org_cur[bj + 7u].w;
                    float hunt_j = hj_raw * sqrt(max(0.0f, hj_raw));
                    if (hj_raw > 0.01f) {
                        uint4 bsj_b = meta_cur[j * 3u + 2u];
                        uint bcj_b = uint(bsj_b.x != V5_NO_BOND) + uint(bsj_b.y != V5_NO_BOND)
                                   + uint(bsj_b.z != V5_NO_BOND) + uint(bsj_b.w != V5_NO_BOND);
                        float brace_j = 0.30f + 0.35f * float(min(bcj_b, 2u));
                        float lost = cfg_f[CF_BITE_RATE] * hunt_j * brace_j * shield_i * wb * dt * pf1.w;
                        pred_out += lost;
                        float assm = lost * cfg_f[CF_PRED_EFF];
                        float detr = lost * cfg_f[CF_DETRITUS_FRAC];
                        local_pred += assm;
                        if (detr > 0.0f) {
                            deposit_energy_cic_atomic(acc_field, barrier, gx, gy, clamp_y, ww, wh, p0.x, p0.y, detr);
                        }
                    }
                    if (hi_raw > 0.01f) {
                        uint bci_b = uint(bs_i[0] != V5_NO_BOND) + uint(bs_i[1] != V5_NO_BOND)
                                   + uint(bs_i[2] != V5_NO_BOND) + uint(bs_i[3] != V5_NO_BOND);
                        float brace_i = 0.30f + 0.35f * float(min(bci_b, 2u));
                        float arm_j = org_cur[bj + 8u].x;
                        float shield_j = clamp(1.0f - cfg_f[CF_ARMOR_RED] * arm_j * sqrt(max(0.0f, arm_j)), 0.0f, 1.0f);
                        float ps_j = p1_f32[j * 5u + 1u].w;
                        float lost_j = cfg_f[CF_BITE_RATE] * hunt_i * brace_i * shield_j * wb * dt * ps_j;
                        pred_in += lost_j * cfg_f[CF_PRED_EFF];
                    }
                }
            }
        }
    }

    // 4) 3-Level SO(2)/SO(4)-invariant body-frame chemical & food vision
    float px_i = cos(heading_i), py_i = sin(heading_i);
    float perp_x = -py_i, perp_y = px_i;
    float e_near = 0.0f, k_near = 0.0f, o_near = 0.0f, ep_near = 0.0f;
    float2 ge_n = float2(0.0f), gk_n = float2(0.0f), go_n = float2(0.0f), gep_n = float2(0.0f);
    sample_level_v5(field_cur, gx, gy, clamp_y, ww, wh, p0.x, p0.y, c_base, c_eff_cur, vis_en,
                    e_near, ge_n, k_near, gk_n, o_near, go_n, ep_near, gep_n);
    if (!vis_en) {
        k_near = 0.0f; gk_n = float2(0.0f);
        o_near = 0.0f; go_n = float2(0.0f);
        ep_near = 0.0f; gep_n = float2(0.0f);
    }

    float k_mid = 0.0f, o_mid = 0.0f, e_far = 0.0f;
    float2 gk_m = float2(0.0f), go_m = float2(0.0f), ge_f = float2(0.0f);
    if (vis_en && far_vis) {
        float dum_e, dum_ep; float2 dum_ge, dum_gep;
        sample_level_v5(l1_planes, int(cfg_u[CU_L1_W]), int(cfg_u[CU_L1_H]), clamp_y,
                        ww, wh, p0.x, p0.y, c_base, c_eff_cur, false,
                        dum_e, dum_ge, k_mid, gk_m, o_mid, go_m, dum_ep, dum_gep);
        sample_scalar_v5(l2_planes, int(cfg_u[CU_L2_W]), int(cfg_u[CU_L2_H]), clamp_y,
                         ww, wh, p0.x, p0.y, e_far, ge_f);
    }

    float e_scale = max(1e-6f, cfg_f[CF_E_SCALE]);
    float sen_s = max(1.0f, cfg_f[CF_SEN_SCALE]);
    float age_s = float(m0.w) * dt;
    float bc_f = float(bond_cnt);
    float inv_b = (bond_cnt > 0u) ? (1.0f / bc_f) : 0.0f;
    float e_bmean = (bond_cnt > 0u) ? (pf3.x * inv_b) : ei;
    float sc = cfg_f[CF_BIO_COUP];
    float grav = cfg_f[CF_GRAVITY];

    float inp[V5_INPUT_LEN];
    inp[0]  = ei / (ei + e_scale);
    inp[1]  = tanh((ei - prev_ei) / (dt * 2.0f));
    inp[2]  = age_s / (age_s + sen_s);
    inp[3]  = bc_f * 0.25f;
    inp[4]  = h_cur.x; inp[5] = h_cur.y; inp[6] = h_cur.z; inp[7] = h_cur.w;
    inp[8]  = tanh(sc * h_bsum.x * inv_b);
    inp[9]  = tanh(sc * h_bsum.y * inv_b);
    inp[10] = tanh(sc * h_bsum.z * inv_b);
    inp[11] = tanh(sc * h_bsum.w * inv_b);
    inp[12] = tanh(e_near * 0.5f);
    inp[13] = tanh((ge_n.x * px_i + ge_n.y * py_i) * 6.0f);
    inp[14] = tanh((ge_n.x * perp_x + ge_n.y * perp_y) * 6.0f);
    inp[15] = tanh(e_far * 0.5f);
    inp[16] = tanh((ge_f.x * px_i + ge_f.y * py_i) * 16.0f);
    inp[17] = tanh((ge_f.x * perp_x + ge_f.y * perp_y) * 16.0f);
    inp[18] = tanh(k_near);
    inp[19] = tanh((gk_n.x * px_i + gk_n.y * py_i) * 6.0f);
    inp[20] = tanh((gk_n.x * perp_x + gk_n.y * perp_y) * 6.0f);
    inp[21] = tanh(k_mid);
    inp[22] = tanh((gk_m.x * px_i + gk_m.y * py_i) * 14.0f);
    inp[23] = tanh((gk_m.x * perp_x + gk_m.y * perp_y) * 14.0f);
    inp[24] = tanh(o_near);
    inp[25] = tanh((go_n.x * px_i + go_n.y * py_i) * 6.0f);
    inp[26] = tanh((go_n.x * perp_x + go_n.y * perp_y) * 6.0f);
    inp[27] = tanh(o_mid);
    inp[28] = tanh((go_m.x * px_i + go_m.y * py_i) * 14.0f);
    inp[29] = tanh((go_m.x * perp_x + go_m.y * perp_y) * 14.0f);
    inp[30] = tanh(pf0.w * 0.5f);
    inp[31] = tanh((e_bmean - ei) / e_scale);
    inp[32] = tanh(ep_near);
    inp[33] = tanh((gep_n.x * px_i + gep_n.y * py_i) * 6.0f);
    inp[34] = (grav > 0.0f) ? py_i : 0.0f;
    inp[35] = (grav > 0.0f) ? px_i : 0.0f;

    // 5) Native FP16 36 -> H -> 16 neural forward pass
    uint H = cfg_u[CU_HIDDEN];
    uint params_n = cfg_u[CU_PARAMS];
    uint off_b1 = uint(V5_INPUT_LEN) * H;
    uint off_w2 = off_b1 + H;
    uint off_b2 = off_w2 + H * uint(V5_RAW_OUT_LEN);
    uint off_ereg = off_b2 + uint(V5_RAW_OUT_LEN);
    const device half* wptr = weights_slab + ulong(gslot_i) * ulong(params_n);

    float raw_out[V5_RAW_OUT_LEN];
    if (cfg_u[CU_VARIANT] == 1u) {
        for (int o = 0; o < V5_RAW_OUT_LEN; ++o) raw_out[o] = 0.0f;
    } else {
        float hid[32];
        for (uint h = 0u; h < H; ++h) {
            float acc = float(wptr[off_b1 + h]);
            uint row = h * uint(V5_INPUT_LEN);
            for (int k = 0; k < V5_INPUT_LEN; ++k) acc += float(wptr[row + uint(k)]) * inp[k];
            hid[h] = tanh(acc);
        }
        for (uint o = 0u; o < uint(V5_RAW_OUT_LEN); ++o) {
            float acc = float(wptr[off_b2 + o]);
            uint row = off_w2 + o * H;
            for (uint h = 0u; h < H; ++h) acc += float(wptr[row + h]) * hid[h];
            raw_out[o] = acc;
        }
    }

    float thrust_fwd = tanh(raw_out[0]);
    float thrust_lat = tanh(raw_out[1]);
    float turn_cmd   = tanh(raw_out[2]);
    float next_ms    = tanh(raw_out[3]);
    float next_mb    = tanh(raw_out[4]);
    float3 next_role = role_softmax_3_f(2.4f * raw_out[5] + tri.w, 2.4f * raw_out[6] + e1i.w);
    float next_bdes  = sigmoid_f(raw_out[7] + tri.z);
    float next_bdet  = sigmoid_f(raw_out[8] - 1.5f);
    float repro_gate = sigmoid_f(raw_out[9] + 0.5f);
    float bud_rel    = wrap_pi(tri.x + V5_PI * tanh(raw_out[10]));
    float emit_gate  = sigmoid_f(raw_out[11] - 0.5f);

    float lr = cfg_f[CF_EPI_RATE];
    float b_diff = (vasc_en && bond_cnt > 0u) ? cfg_f[CF_BIO_DIFF] : 0.0f;
    float4 h_base = (b_diff > 0.0f) ? (h_cur + b_diff * (h_bsum * inv_b - h_cur)) : h_cur;
    float4 next_h = clamp((1.0f - lr) * h_base + lr * tanh(float4(raw_out[12], raw_out[13], raw_out[14], raw_out[15])), -1.0f, 1.0f);

    float ae = cfg_f[CF_EPI_MOD];
    float4 dlt;
    dlt.x = float(wptr[off_ereg+0u])*next_h.x + float(wptr[off_ereg+1u])*next_h.y + float(wptr[off_ereg+2u])*next_h.z + float(wptr[off_ereg+3u])*next_h.w;
    dlt.y = float(wptr[off_ereg+4u])*next_h.x + float(wptr[off_ereg+5u])*next_h.y + float(wptr[off_ereg+6u])*next_h.z + float(wptr[off_ereg+7u])*next_h.w;
    dlt.z = float(wptr[off_ereg+8u])*next_h.x + float(wptr[off_ereg+9u])*next_h.y + float(wptr[off_ereg+10u])*next_h.z + float(wptr[off_ereg+11u])*next_h.w;
    dlt.w = float(wptr[off_ereg+12u])*next_h.x + float(wptr[off_ereg+13u])*next_h.y + float(wptr[off_ereg+14u])*next_h.z + float(wptr[off_ereg+15u])*next_h.w;
    float4 next_ce = normalize4_f(c_base + ae * dlt, c_base);

    // 6) Energy budget (INV-05)
    float rem = max(0.0f, ei - gap_out - pred_out) + u_gain + gap_in + pred_in;
    float sen_mult = 1.0f;
    if (cfg_f[CF_SEN_SCALE] > 0.0f) {
        float sr = age_s / cfg_f[CF_SEN_SCALE];
        sen_mult = 1.0f + min(sr * sr, cfg_f[CF_SEN_MAX]);
    }
    float bond_disc = clamp(1.0f - cfg_f[CF_BOND_DISC] * bc_f, 0.5f, 1.0f);
    float maint_req = dt * (cfg_f[CF_BASAL] * bond_disc * sen_mult
                          + cfg_f[CF_BITE_MAINT] * next_role.y
                          + cfg_f[CF_ARMOR_MAINT] * next_role.z)
                    + cfg_f[CF_NEURAL_COST] * float(params_n);
    float maint_paid = min(rem, maint_req);
    rem -= maint_paid;

    // 7) Active work + Resistive Force Theory anisotropic drag + gravity + barriers
    float nx = p0.x, ny = p0.y, nvx = p0.z, nvy = p0.w, nh = heading_i;
    if (rem > 0.0f) {
        float eff_sq = thrust_fwd*thrust_fwd + thrust_lat*thrust_lat
                     + 0.35f*(next_ms*next_ms + next_mb*next_mb);
        float w_req = cfg_f[CF_WORK_COST] * eff_sq * dt;
        float aff = 1.0f;
        if (w_req > 0.0f) {
            if (w_req > rem) aff = sqrt(max(0.0f, rem / w_req));
            rem -= min(rem, w_req);
        }

        float ax_tot = pf0.x + aff * cfg_f[CF_MAX_ACC] * (thrust_fwd * px_i + 0.5f * thrust_lat * perp_x);
        float ay_tot = pf0.y + grav + aff * cfg_f[CF_MAX_ACC] * (thrust_fwd * py_i + 0.5f * thrust_lat * perp_y);

        float g_par = max(0.0f, cfg_f[CF_DRAG_PAR]);
        float g_perp = g_par * max(1.0f, cfg_f[CF_ANISO_RATIO]);
        float g_eff_par = (bond_cnt == 0u) ? g_perp : ((bond_cnt == 1u) ? (0.25f * g_par + 0.75f * g_perp) : g_par);
        float eff_dec_par, eff_frc_par, dec_perp, frc_perp;
        drag_coeffs_f(g_eff_par, dt, eff_dec_par, eff_frc_par);
        drag_coeffs_f(g_perp, dt, dec_perp, frc_perp);

        float v_par = p0.z * px_i + p0.w * py_i;
        float v_perp = p0.z * perp_x + p0.w * perp_y;
        float a_par = ax_tot * px_i + ay_tot * py_i;
        float a_perp = ax_tot * perp_x + ay_tot * perp_y;
        float nv_par = eff_dec_par * v_par + eff_frc_par * a_par;
        float nv_perp = dec_perp * v_perp + frc_perp * a_perp;

        nvx = nv_par * px_i + nv_perp * perp_x;
        nvy = nv_par * py_i + nv_perp * perp_y;
        float spd = sqrt(nvx * nvx + nvy * nvy);
        if (spd > cfg_f[CF_MAX_SPD] && spd > 0.0f) {
            float scs = cfg_f[CF_MAX_SPD] / spd;
            nvx *= scs; nvy *= scs;
        }

        float dth_b = clamp(pf0.z * dt * 0.25f, -0.35f, 0.35f);
        float dth_a = aff * cfg_f[CF_TURN_LIM] * turn_cmd * dt;
        nh = rem_euclid(heading_i + dth_b + dth_a, V5_TAU);

        float ch = wh / float(gy);
        float cand_x = rem_euclid(p0.x + nvx * dt, ww);
        float cand_y = clamp_y ? clamp(p0.y + nvy * dt, 0.5f * ch, wh - 0.5f * ch) : rem_euclid(p0.y + nvy * dt, wh);
        int ix = int(floor(cand_x * (float(gx)/ww))) % gx; if (ix < 0) ix += gx;
        int iy = clamp_y ? clamp_i(int(floor(cand_y * (float(gy)/wh))), 0, gy - 1)
                         : (int(floor(cand_y * (float(gy)/wh))) % gy);
        if (!clamp_y && iy < 0) iy += gy;
        if (barrier[iy * gx + ix] < 0.5f) {
            nx = cand_x; ny = cand_y;
        } else {
            float rest = cfg_f[CF_WALL_REST];
            int iy_old = clamp_y ? clamp_i(int(floor(p0.y * (float(gy)/wh))), 0, gy - 1)
                                 : (int(floor(rem_euclid(p0.y, wh) * (float(gy)/wh))) % gy);
            if (!clamp_y && iy_old < 0) iy_old += gy;
            if (barrier[iy_old * gx + ix] < 0.5f) { nx = cand_x; } else { nvx = -nvx * rest; }
            int ix_new = int(floor(nx * (float(gx)/ww))) % gx; if (ix_new < 0) ix_new += gx;
            if (barrier[iy * gx + ix_new] < 0.5f) { ny = cand_y; } else { nvy = -nvy * rest; }
        }
    }

    // 8) Obligate metabolic scent shedding + ATP-paid neural beacon
    if (vis_en) {
        float chem_m = cfg_f[CF_SHED_RATE] * maint_paid;
        if (rem > 0.0f && cfg_f[CF_EMIT_RATE] > 0.0f && emit_gate > 0.05f) {
            float req_m = emit_gate * cfg_f[CF_EMIT_RATE] * dt;
            float req_c = req_m * cfg_f[CF_EMIT_COST];
            if (req_c > 0.0f) {
                float paid = min(rem, req_c);
                rem -= paid;
                local_sig += paid;
                chem_m += req_m * (paid / req_c);
            } else {
                chem_m += req_m;
            }
        }
        if (chem_m > 1e-9f) {
            deposit_chem_cic_atomic(acc_field, barrier, gx, gy, clamp_y, ww, wh, nx, ny, chem_m, next_ce);
        }
    }

    // 9) Mitosis + Somatic Birth-Bonding
    ulong seed = ulong(cfg_u[CU_SEED_LO]) | (ulong(cfg_u[CU_SEED_HI]) << 32);
    ulong cur_tick = ulong(cfg_u[CU_TICK_LO]) | (ulong(cfg_u[CU_TICK_HI]) << 32);
    ulong cd_until = ulong(m1.x);
    uint next_cd = m1.x;
    float e_struct_cfg = cfg_f[CF_E_STRUCT];
    float crowd = clamp(1.0f - pf0.w * 0.25f, 0.0f, 1.0f);

    // Prepare surviving bonds after snap_mask
    uint surv_bs[4] = {
        ((snap_mask & 1u) != 0u) ? V5_NO_BOND : bs_i[0],
        ((snap_mask & 2u) != 0u) ? V5_NO_BOND : bs_i[1],
        ((snap_mask & 4u) != 0u) ? V5_NO_BOND : bs_i[2],
        ((snap_mask & 8u) != 0u) ? V5_NO_BOND : bs_i[3]
    };
    ulong surv_bid[4] = {
        ((snap_mask & 1u) != 0u) ? 0UL : bid_i[0],
        ((snap_mask & 2u) != 0u) ? 0UL : bid_i[1],
        ((snap_mask & 4u) != 0u) ? 0UL : bid_i[2],
        ((snap_mask & 8u) != 0u) ? 0UL : bid_i[3]
    };
    float surv_ra[4] = {
        ((snap_mask & 1u) != 0u) ? 0.0f : rangi.x,
        ((snap_mask & 2u) != 0u) ? 0.0f : rangi.y,
        ((snap_mask & 4u) != 0u) ? 0.0f : rangi.z,
        ((snap_mask & 8u) != 0u) ? 0.0f : rangi.w
    };

    bool alive_after_work = (rem > cfg_f[CF_TINY_THRESH]);
    uint cap_i = valence_cap_u(tri.y, cfg_u[CU_MAX_VALENCE]);

    // Determine if parent spawns a child and reserve survivor index first if alive
    uint my_new_idx = V5_NO_BOND;
    if (alive_after_work) {
        my_new_idx = atomic_fetch_add_explicit(&queues[Q_NEXT_CNT], 1u, memory_order_relaxed);
    }

    if (alive_after_work && cur_tick >= cd_until && rem >= (cfg_f[CF_MIN_PAR_ATT] + e_struct_cfg)
        && crowd > 0.0f && repro_gate > 0.0f) {
        float rate = cfg_f[CF_REPRO_RATE] * repro_gate * crowd;
        float p_birth = 1.0f - exp(-rate * dt);
        PhiloxBlock bw = msl_philox4x64_10(seed, STREAM_BIRTH, idi, cur_tick, LANE_TOPO_0, 0UL);
        if (msl_unit(bw.w[0]) < p_birth) {
            float avail = rem - cfg_f[CF_BIRTH_E] - e_struct_cfg;
            float ce = avail * 0.48f;
            float pa = avail - ce;
            if (avail > 0.0f && ce >= cfg_f[CF_MIN_CHILD_E] && pa >= cfg_f[CF_MIN_PAR_AFTER]) {
                int fidx = try_pop_slot(&queues[Q_FREE_TOP]);
                if (fidx < 0) {
                    atomic_fetch_add_explicit(&queues[Q_REFUSED], 1u, memory_order_relaxed);
                } else {
                    uint child_gslot = free_slots[fidx];
                    uint child_new_idx = atomic_fetch_add_explicit(&queues[Q_NEXT_CNT], 1u, memory_order_relaxed);
                    if (child_new_idx >= cfg_u[CU_MAX_POP]) {
                        // Unreachable by gslot conservation, but if ever hit, return via dead_slots (zero race with try_pop_slot).
                        uint dc = atomic_fetch_add_explicit(&queues[Q_DEAD_CNT], 1u, memory_order_relaxed);
                        dead_slots[dc] = child_gslot;
                        atomic_fetch_add_explicit(&queues[Q_REFUSED], 1u, memory_order_relaxed);
                    } else {
                        ulong child_id = alloc_next_id(&queues[Q_NEXT_ID_LO], &queues[Q_NEXT_ID_HI]);
                        rem -= min(rem, cfg_f[CF_BIRTH_E] + e_struct_cfg + ce);

                        // Check if somatic birth-bonded (and find parent free slot)
                        int free_kp = -1;
                        if (bonds_en && next_bdes > 0.5f && next_bdet <= 0.5f) {
                            for (int k = 0; k < int(cap_i); ++k) {
                                if (surv_bs[k] == V5_NO_BOND) { free_kp = k; break; }
                            }
                        }
                        bool somatic_bonded = (free_kp >= 0);

                        float d0 = 2.0f * cfg_f[CF_CELL_R];
                        float l0 = d0 * cfg_f[CF_REST_LEN_D];
                        float world_bud = rem_euclid(nh + bud_rel, V5_TAU);
                        float offset = somatic_bonded ? (l0 * 0.96f) : (d0 * 1.15f);
                        float ch = wh / float(gy);
                        float cx = rem_euclid(nx + offset * cos(world_bud), ww);
                        float cy = clamp_y ? clamp(ny + offset * sin(world_bud), ch, wh - ch)
                                           : rem_euclid(ny + offset * sin(world_bud), wh);
                        int cix = int(floor(cx * (float(gx)/ww))) % gx; if (cix < 0) cix += gx;
                        int ciy = clamp_y ? clamp_i(int(floor(cy * (float(gy)/wh))), 0, gy - 1)
                                          : (int(floor(cy * (float(gy)/wh))) % gy);
                        if (!clamp_y && ciy < 0) ciy += gy;
                        if (barrier[ciy * gx + cix] >= 0.5f) { cx = nx; cy = ny; }

                        float child_h_ang = somatic_bonded ? nh : world_bud;
                        float ra_p = bud_rel;
                        float ra_c = wrap_pi(world_bud + V5_PI - child_h_ang);

                        // Genome inheritance & high-fidelity somatic vs germline mutation
                        float4 ch_base = c_base;
                        float4 ch_tr = tri;
                        float ch_arm_b = e1i.w;
                        float4 ch_kick = ekick;
                        device half* ch_w = weights_slab + ulong(child_gslot) * ulong(params_n);

                        if (cfg_u[CU_VARIANT] == 2u) {
                            // FreshOffspring control
                            PhiloxBlock t0 = msl_philox4x64_10(seed, STREAM_FOUNDERS, child_id, 1UL, LANE_AFF_2, 0UL);
                            PhiloxBlock t1 = msl_philox4x64_10(seed, STREAM_FOUNDERS, child_id, 2UL, LANE_AFF_2, 0UL);
                            PhiloxBlock t2 = msl_philox4x64_10(seed, STREAM_FOUNDERS, child_id, 3UL, LANE_AFF_2, 0UL);
                            PhiloxBlock t3 = msl_philox4x64_10(seed, STREAM_FOUNDERS, child_id, 4UL, LANE_AFF_2, 0UL);
                            ch_base = normalize4_f(float4(msl_unit(t0.w[0])*2.0f-1.0f, msl_unit(t0.w[1])*2.0f-1.0f, msl_unit(t0.w[2])*2.0f-1.0f, msl_unit(t0.w[3])*2.0f-1.0f), float4(1,0,0,0));
                            float mv = float(cfg_u[CU_MAX_VALENCE]);
                            ch_tr = float4((msl_unit(t1.w[0])*2.0f-1.0f)*V5_PI, clamp(1.5f + msl_unit(t1.w[1])*max(0.0f, mv-1.5f), 1.0f, mv), clamp(cfg_f[CF_BIRTH_BOND_B]+(msl_unit(t1.w[2])*2.0f-1.0f)*1.2f, -3.0f, 4.0f), -0.8f+(msl_unit(t1.w[3])*2.0f-1.0f)*0.9f);
                            ch_arm_b = -0.8f + (msl_unit(t3.w[0])*2.0f-1.0f)*0.9f;
                            ch_kick = float4((msl_unit(t2.w[0])*2.0f-1.0f)*0.3f, (msl_unit(t2.w[1])*2.0f-1.0f)*0.3f, (msl_unit(t2.w[2])*2.0f-1.0f)*0.3f, (msl_unit(t2.w[3])*2.0f-1.0f)*0.3f);
                            float sw1 = 0.85f / sqrt(float(V5_INPUT_LEN));
                            float sw2 = 0.85f / sqrt(float(H));
                            uint p = 0u; ulong dr = 0UL;
                            while (p < params_n) {
                                PhiloxBlock wb = msl_philox4x64_10(seed, STREAM_FOUNDERS, child_id, 10UL, LANE_WEIGHT_0, dr++);
                                for (int k = 0; k < 4 && p < params_n; ++k, ++p) {
                                    float u = msl_unit(wb.w[k])*2.0f - 1.0f;
                                    float v = (p < off_b1) ? u*sw1 : (p < off_w2) ? 0.0f : (p < off_b2) ? u*sw2 : (p < off_ereg) ? 0.0f : u*0.45f;
                                    ch_w[p] = half(v);
                                }
                            }
                        } else {
                            float t_scale = somatic_bonded ? 0.25f : 1.0f;
                            float ts_raw = cfg_f[CF_MUT_T_STD];
                            if (ts_raw > 0.0f) {
                                PhiloxBlock t0 = msl_philox4x64_10(seed, STREAM_MUTATION, idi, cur_tick, LANE_AFF_3, 0UL);
                                PhiloxBlock t1 = msl_philox4x64_10(seed, STREAM_MUTATION, idi, cur_tick, LANE_AFF_3, 1UL);
                                PhiloxBlock t2 = msl_philox4x64_10(seed, STREAM_MUTATION, idi, cur_tick, LANE_AFF_3, 2UL);
                                PhiloxBlock t3 = msl_philox4x64_10(seed, STREAM_MUTATION, idi, cur_tick, LANE_AFF_3, 3UL);
                                float c_step = ts_raw * (somatic_bonded ? 0.03f : 0.35f);
                                ch_base = normalize4_f(ch_base + float4(msl_tri_noise(t0.w[0]), msl_tri_noise(t0.w[1]), msl_tri_noise(t0.w[2]), msl_tri_noise(t0.w[3])) * c_step, c_base);
                                float ts = ts_raw * t_scale;
                                float mv = float(cfg_u[CU_MAX_VALENCE]);
                                ch_tr.x = wrap_pi(ch_tr.x + msl_tri_noise(t1.w[0]) * ts * 0.6f);
                                ch_tr.y = clamp(ch_tr.y + msl_tri_noise(t1.w[1]) * ts * 0.4f, 1.0f, mv);
                                ch_tr.z = clamp(ch_tr.z + msl_tri_noise(t1.w[2]) * ts * 0.6f, -4.0f, 4.0f);
                                ch_tr.w = clamp(ch_tr.w + msl_tri_noise(t1.w[3]) * ts * 0.6f, -4.0f, 4.0f);
                                ch_arm_b = clamp(ch_arm_b + msl_tri_noise(t3.w[0]) * ts * 0.6f, -4.0f, 4.0f);
                                ch_kick = clamp(ch_kick + float4(msl_tri_noise(t2.w[0]), msl_tri_noise(t2.w[1]), msl_tri_noise(t2.w[2]), msl_tri_noise(t2.w[3]))*(ts*0.45f), -1.0f, 1.0f);
                            }
                            bool fixed_c = (cfg_u[CU_VARIANT] == 3u);
                            float base_p = somatic_bonded ? cfg_f[CF_MUT_SOM_P] : cfg_f[CF_MUT_GERM_P];
                            float ereg_p = somatic_bonded ? (cfg_f[CF_MUT_EREG_P] * 0.2f) : cfg_f[CF_MUT_EREG_P];
                            float ws = cfg_f[CF_MUT_W_STD];
                            if (fixed_c || ws <= 0.0f || (base_p <= 0.0f && ereg_p <= 0.0f)) {
                                for (uint p = 0u; p < params_n; ++p) ch_w[p] = wptr[p];
                            } else {
                                PhiloxBlock mb = msl_philox4x64_10(seed, STREAM_MUTATION, idi, cur_tick, LANE_AFF_3, 4UL);
                                float mm = (!somatic_bonded && msl_unit(mb.w[0]) < cfg_f[CF_MUT_MACRO_P]) ? 3.0f : 1.0f;
                                float eff_ws = ws * mm;
                                uint p = 0u; ulong dr = 0UL;
                                while (p < params_n) {
                                    PhiloxBlock wb = msl_philox4x64_10(seed, STREAM_MUTATION, idi, cur_tick, LANE_WEIGHT_1, dr++);
                                    for (int pair = 0; pair < 2 && p < params_n; ++pair, ++p) {
                                        float cur_v = float(wptr[p]);
                                        float pr = (p >= off_ereg) ? ereg_p : base_p;
                                        if (msl_unit(wb.w[pair*2]) < pr) {
                                            cur_v = clamp(cur_v + msl_tri_noise(wb.w[pair*2+1]) * eff_ws, -16.0f, 16.0f);
                                        }
                                        ch_w[p] = half(cur_v);
                                    }
                                }
                            }
                        }

                        float4 ch_h = clamp(next_h + cfg_f[CF_ASYM_KICK] * ch_kick, -1.0f, 1.0f);
                        float4 cd;
                        cd.x = float(ch_w[off_ereg+0u])*ch_h.x + float(ch_w[off_ereg+1u])*ch_h.y + float(ch_w[off_ereg+2u])*ch_h.z + float(ch_w[off_ereg+3u])*ch_h.w;
                        cd.y = float(ch_w[off_ereg+4u])*ch_h.x + float(ch_w[off_ereg+5u])*ch_h.y + float(ch_w[off_ereg+6u])*ch_h.z + float(ch_w[off_ereg+7u])*ch_h.w;
                        cd.z = float(ch_w[off_ereg+8u])*ch_h.x + float(ch_w[off_ereg+9u])*ch_h.y + float(ch_w[off_ereg+10u])*ch_h.z + float(ch_w[off_ereg+11u])*ch_h.w;
                        cd.w = float(ch_w[off_ereg+12u])*ch_h.x + float(ch_w[off_ereg+13u])*ch_h.y + float(ch_w[off_ereg+14u])*ch_h.z + float(ch_w[off_ereg+15u])*ch_h.w;
                        float4 ch_ce = normalize4_f(ch_base + ae * cd, ch_base);

                        uint child_cd = uint(cur_tick + ulong(cfg_u[CU_COOLDOWN_T]));
                        uint bc = child_new_idx * 10u;
                        org_next[bc + 0u] = float4(cx, cy, nvx, nvy);
                        org_next[bc + 1u] = float4(child_h_ang, ce, ce, e_struct_cfg);
                        org_next[bc + 2u] = ch_h;
                        org_next[bc + 3u] = ch_ce;
                        org_next[bc + 4u] = ch_base;
                        org_next[bc + 5u] = ch_kick;
                        org_next[bc + 6u] = ch_tr;
                        org_next[bc + 7u] = float4(0.0f, 0.0f, next_role.x, next_role.y);
                        org_next[bc + 8u] = float4(next_role.z, next_bdes, 0.0f, ch_arm_b);
                        org_next[bc + 9u] = float4(somatic_bonded ? ra_c : 0.0f, 0.0f, 0.0f, 0.0f);

                        meta_next[child_new_idx * 3u + 0u] = uint4(uint(child_id & 0xffffffffUL), uint(child_id >> 32), m0.z, 0u);
                        meta_next[child_new_idx * 3u + 1u] = uint4(child_cd, child_gslot, gen_i + 1u, m1.w);
                        meta_next[child_new_idx * 3u + 2u] = uint4(somatic_bonded ? my_new_idx : V5_NO_BOND, V5_NO_BOND, V5_NO_BOND, V5_NO_BOND);
                        bond_ids_next[child_new_idx * 4u + 0u] = somatic_bonded ? idi : 0UL;
                        bond_ids_next[child_new_idx * 4u + 1u] = 0UL;
                        bond_ids_next[child_new_idx * 4u + 2u] = 0UL;
                        bond_ids_next[child_new_idx * 4u + 3u] = 0UL;
                        new_to_old[child_new_idx] = V5_NO_BOND; // Marks newborn for Pass 3!

                        if (somatic_bonded) {
                            // Tag with high bit 0x80000000u so Pass 3 knows this is already a new_idx!
                            surv_bs[free_kp] = child_new_idx | 0x80000000u;
                            surv_bid[free_kp] = child_id;
                            surv_ra[free_kp] = ra_p;
                            atomic_fetch_add_explicit(&queues[Q_SOM_BIRTHS], 1u, memory_order_relaxed);
                        }
                        next_cd = child_cd;
                        atomic_fetch_add_explicit(&queues[Q_BIRTHS], 1u, memory_order_relaxed);
                    }
                }
            }
        }
    }

    // 10) Commit survivor or recycle conserved biomass corpse (INV-03)
    if (alive_after_work && my_new_idx < cfg_u[CU_MAX_POP]) {
        old_to_new[i] = my_new_idx;
        new_to_old[my_new_idx] = i;
        uint has_free = 0u;
        for (int k = 0; k < int(cap_i); ++k) {
            if (surv_bs[k] == V5_NO_BOND) { has_free = 1u; break; }
        }
        post_p2_has_free[i] = has_free;

        uint bn = my_new_idx * 10u;
        org_next[bn + 0u] = float4(nx, ny, nvx, nvy);
        org_next[bn + 1u] = float4(nh, rem, ei, e_struct_i);
        org_next[bn + 2u] = next_h;
        org_next[bn + 3u] = next_ce;
        org_next[bn + 4u] = c_base;
        org_next[bn + 5u] = ekick;
        org_next[bn + 6u] = tri;
        org_next[bn + 7u] = float4(next_ms, next_mb, next_role.x, next_role.y);
        org_next[bn + 8u] = float4(next_role.z, next_bdes, next_bdet, e1i.w);
        org_next[bn + 9u] = float4(surv_ra[0], surv_ra[1], surv_ra[2], surv_ra[3]);

        meta_next[my_new_idx * 3u + 0u] = uint4(m0.x, m0.y, m0.z, m0.w + 1u);
        meta_next[my_new_idx * 3u + 1u] = uint4(next_cd, gslot_i, gen_i, m1.w);
        meta_next[my_new_idx * 3u + 2u] = uint4(surv_bs[0], surv_bs[1], surv_bs[2], surv_bs[3]);
        bond_ids_next[my_new_idx * 4u + 0u] = surv_bid[0];
        bond_ids_next[my_new_idx * 4u + 1u] = surv_bid[1];
        bond_ids_next[my_new_idx * 4u + 2u] = surv_bid[2];
        bond_ids_next[my_new_idx * 4u + 3u] = surv_bid[3];
    } else {
        old_to_new[i] = V5_NO_BOND;
        post_p2_has_free[i] = 0u;
        uint dc = atomic_fetch_add_explicit(&queues[Q_DEAD_CNT], 1u, memory_order_relaxed);
        dead_slots[dc] = gslot_i;
        atomic_fetch_add_explicit(&queues[Q_DEATHS], 1u, memory_order_relaxed);
        float dead_tot = e_struct_i + max(0.0f, rem);
        if (dead_tot > 0.0f) {
            float rec = dead_tot * clamp(cfg_f[CF_CORPSE_REC], 0.0f, 1.0f);
            if (rec > 0.0f) {
                deposit_energy_cic_atomic(acc_field, barrier, gx, gy, clamp_y, ww, wh, nx, ny, rec);
            }
            if (vis_en) {
                deposit_chem_cic_atomic(acc_field, barrier, gx, gy, clamp_y, ww, wh, nx, ny, dead_tot * 0.5f, c_base);
            }
        }
    }

    // SIMD-reduced telemetry accumulation (32x fewer global atomics, zero CAS spin)
    float sv = simd_sum(local_vasc);
    float sp = simd_sum(local_pred);
    float ss = simd_sum(local_sig);
    if (simd_is_first()) {
        if (sv > 0.0f) atomic_add_f32(&queues[Q_VASC_FLOW], sv);
        if (sp > 0.0f) atomic_add_f32(&queues[Q_PRED_FLOW], sp);
        if (ss > 0.0f) atomic_add_f32(&queues[Q_SIG_FLOW], ss);
    }
}

// ===========================================================================
// 4. Pass 3 — Zero-Race Symmetric Bond Remap & Mutual Contact-Bond Handshake
// ===========================================================================
kernel void v5_pass3_remap_bonds(
    constant uint* cfg_u [[buffer(0)]],
    constant float* cfg_f [[buffer(1)]],
    device float4* org_next [[buffer(2)]],
    device uint4* meta_next [[buffer(3)]],
    device ulong* bond_ids_next [[buffer(4)]],
    const device uint* old_to_new [[buffer(5)]],
    const device uint* new_to_old [[buffer(6)]],
    const device uint4* p1_u32 [[buffer(7)]],
    const device uint* post_p2_has_free [[buffer(8)]],
    const device uint* queues [[buffer(9)]],
    uint ni [[thread_position_in_grid]]
) {
    uint next_n = min(queues[Q_NEXT_CNT], cfg_u[CU_MAX_POP]);
    if (ni >= next_n) return;
    if (cfg_u[CU_BONDS_EN] == 0u) return;

    uint old_i = new_to_old[ni];
    if (old_i == V5_NO_BOND) {
        // Newborn: slot 0 already holds exact (parent_new_idx, parent_id, ra_c) if somatic-bonded.
        return;
    }

    uint4 bslots = meta_next[ni * 3u + 2u];
    float4 rang = org_next[ni * 10u + 9u];
    uint bs[4] = { bslots.x, bslots.y, bslots.z, bslots.w };
    ulong bid[4] = {
        bond_ids_next[ni * 4u + 0u], bond_ids_next[ni * 4u + 1u],
        bond_ids_next[ni * 4u + 2u], bond_ids_next[ni * 4u + 3u]
    };
    float ra[4] = { rang.x, rang.y, rang.z, rang.w };

    uint n_old = cfg_u[CU_N_ORGS];
    for (int k = 0; k < 4; ++k) {
        uint s = bs[k];
        if (s == V5_NO_BOND) {
            bid[k] = 0UL; ra[k] = 0.0f;
            continue;
        }
        if ((s & 0x80000000u) != 0u) {
            // Newly wired somatic child bond: strip high tag bit
            bs[k] = s & 0x7FFFFFFFu;
        } else if (s < n_old) {
            uint remapped = old_to_new[s];
            if (remapped != V5_NO_BOND && remapped < next_n) {
                bs[k] = remapped;
            } else {
                bs[k] = V5_NO_BOND; bid[k] = 0UL; ra[k] = 0.0f;
            }
        } else {
            bs[k] = V5_NO_BOND; bid[k] = 0UL; ra[k] = 0.0f;
        }
    }

    // Check symmetric mutual contact-bond handshake: BOTH threads read identical immutable flags!
    uint prop_j = p1_u32[old_i * 2u + 1u].z;
    if (prop_j != V5_NO_BOND && prop_j < n_old && prop_j != old_i) {
        uint prop_back = p1_u32[prop_j * 2u + 1u].z;
        if (prop_back == old_i && post_p2_has_free[old_i] != 0u && post_p2_has_free[prop_j] != 0u) {
            uint nj = old_to_new[prop_j];
            if (nj != V5_NO_BOND && nj < next_n) {
                uint4 m0j = meta_next[nj * 3u + 0u];
                ulong idj = ulong(m0j.x) | (ulong(m0j.y) << 32);
                bool already = (bs[0]==nj && bid[0]==idj) || (bs[1]==nj && bid[1]==idj)
                            || (bs[2]==nj && bid[2]==idj) || (bs[3]==nj && bid[3]==idj);
                if (!already) {
                    uint cap_i = valence_cap_u(org_next[ni * 10u + 6u].y, cfg_u[CU_MAX_VALENCE]);
                    for (int k = 0; k < int(cap_i); ++k) {
                        if (bs[k] == V5_NO_BOND) {
                            float4 pi0 = org_next[ni * 10u + 0u];
                            float4 pj0 = org_next[nj * 10u + 0u];
                            float ww = cfg_f[CF_WORLD_W], wh = cfg_f[CF_WORLD_H];
                            bool clamp_y = (cfg_u[CU_CLAMP_Y] != 0u);
                            float dx = wrap_delta(pj0.x - pi0.x, ww);
                            float dy = clamp_y ? (pj0.y - pi0.y) : wrap_delta(pj0.y - pi0.y, wh);
                            float world_ij = atan2(dy, dx);
                            float h_i = org_next[ni * 10u + 1u].x;
                            bs[k] = nj;
                            bid[k] = idj;
                            ra[k] = wrap_pi(world_ij - h_i);
                            break;
                        }
                    }
                }
            }
        }
    }

    meta_next[ni * 3u + 2u] = uint4(bs[0], bs[1], bs[2], bs[3]);
    org_next[ni * 10u + 9u] = float4(ra[0], ra[1], ra[2], ra[3]);
    bond_ids_next[ni * 4u + 0u] = bid[0];
    bond_ids_next[ni * 4u + 1u] = bid[1];
    bond_ids_next[ni * 4u + 2u] = bid[2];
    bond_ids_next[ni * 4u + 3u] = bid[3];
}

kernel void v5_reclaim_dead_slots(
    device uint* queues [[buffer(0)]],
    device uint* free_slots [[buffer(1)]],
    const device uint* dead_slots [[buffer(2)]],
    uint tid [[thread_position_in_grid]]
) {
    uint dead_cnt = queues[Q_DEAD_CNT];
    if (tid >= dead_cnt) return;
    uint base_top = queues[Q_FREE_TOP];
    free_slots[base_top + tid] = dead_slots[tid];
}

kernel void v5_finalize_queues(
    constant uint* cfg_u [[buffer(0)]],
    device uint* queues [[buffer(1)]],
    uint tid [[thread_position_in_grid]]
) {
    if (tid == 0u) {
        queues[Q_FREE_TOP] += queues[Q_DEAD_CNT];
        queues[Q_DEAD_CNT] = 0u;
        if (queues[Q_NEXT_CNT] > cfg_u[CU_MAX_POP]) queues[Q_NEXT_CNT] = cfg_u[CU_MAX_POP];
    }
}

// ===========================================================================
// 5. Field Transport, Post-Motion Deposits, C.17 Resources & 3-Level Pyramid
// ===========================================================================
kernel void v5_field_diffuse_step(
    constant uint* cfg_u [[buffer(0)]],
    constant uint* spec_u [[buffer(1)]],   // [p_start, p_count, clamp_nonneg]
    constant float* spec_f [[buffer(2)]],  // [rx, ry, keep]
    const device float* src_field [[buffer(3)]],
    const device float* barrier [[buffer(4)]],
    device float* dst_field [[buffer(5)]],
    uint c [[thread_position_in_grid]]
) {
    int gx = int(cfg_u[CU_GX]), gy = int(cfg_u[CU_GY]);
    int n = gx * gy;
    if (int(c) >= n) return;
    uint p_start = spec_u[0];
    uint p_count = spec_u[1];
    bool clamp_nn = (spec_u[2] != 0u);
    if (barrier[c] >= 0.5f) {
        for (uint k = 0u; k < p_count; ++k) dst_field[(p_start + k) * uint(n) + c] = 0.0f;
        return;
    }
    int ix = int(c) % gx, iy = int(c) / gx;
    int cl = iy*gx + ((ix == 0) ? (gx - 1) : (ix - 1));
    int cr = iy*gx + ((ix + 1 == gx) ? 0 : (ix + 1));
    int cd = ((iy == 0) ? (gy - 1) : (iy - 1))*gx + ix;
    int cu = ((iy + 1 == gy) ? 0 : (iy + 1))*gx + ix;
    float rx = spec_f[0], ry = spec_f[1], keep = spec_f[2];
    float wl = (barrier[cl] < 0.5f) ? rx : 0.0f;
    float wr = (barrier[cr] < 0.5f) ? rx : 0.0f;
    float wd = (barrier[cd] < 0.5f) ? ry : 0.0f;
    float wu = (barrier[cu] < 0.5f) ? ry : 0.0f;
    float wc = 1.0f - (wl + wr + wd + wu);
    for (uint k = 0u; k < p_count; ++k) {
        uint off = (p_start + k) * uint(n);
        float v = (wc*src_field[off+c] + wl*src_field[off+uint(cl)] + wr*src_field[off+uint(cr)]
                 + wd*src_field[off+uint(cd)] + wu*src_field[off+uint(cu)]) * keep;
        if (clamp_nn && v < 0.0f) v = 0.0f;
        dst_field[off + c] = v;
    }
}

kernel void v5_copy_planes(
    constant uint* cfg_u [[buffer(0)]],
    constant uint* spec_u [[buffer(1)]],
    const device float* src_field [[buffer(2)]],
    device float* dst_field [[buffer(3)]],
    uint c [[thread_position_in_grid]]
) {
    uint n = cfg_u[CU_GX] * cfg_u[CU_GY];
    if (c >= n) return;
    uint p_start = spec_u[0], p_count = spec_u[1];
    for (uint k = 0u; k < p_count; ++k) {
        uint off = (p_start + k) * n + c;
        dst_field[off] = src_field[off];
    }
}

kernel void v5_field_apply_deposits(
    constant uint* cfg_u [[buffer(0)]],
    const device uint* acc_field_u [[buffer(1)]],
    device float* field_dst [[buffer(2)]],
    uint c [[thread_position_in_grid]]
) {
    uint n = cfg_u[CU_GX] * cfg_u[CU_GY];
    if (c >= n) return;
    float de = as_type<float>(acc_field_u[c]);
    if (de > 0.0f) field_dst[c] = max(0.0f, field_dst[c] + de);
    for (uint p = 1u; p < uint(V5_ACTIVE_PLANES); ++p) {
        float dm = as_type<float>(acc_field_u[p * n + c]);
        if (dm != 0.0f) field_dst[p * n + c] = clamp(field_dst[p * n + c] + dm, -32.0f, 32.0f);
    }
}

kernel void v5_resources_weights(
    constant uint* cfg_u [[buffer(0)]],
    constant float* cfg_f [[buffer(1)]],
    const device float4* pockets [[buffer(2)]], // 2 float4s per pocket: (ox, oy, vx, vy), (phase, 0, 0, 0)
    const device float* barrier [[buffer(3)]],
    const device uint* cell_occ [[buffer(4)]],
    device float* res_weights [[buffer(5)]],
    device atomic_uint* queues [[buffer(6)]],
    uint c [[thread_position_in_grid]],
    uint ltid [[thread_position_in_threadgroup]]
) {
    threadgroup float sh[256];
    int gx = int(cfg_u[CU_GX]), gy = int(cfg_u[CU_GY]);
    int n = gx * gy;
    float w_cell = 0.0f;

    if (int(c) < n && cfg_u[CU_RES_EN] != 0u && barrier[c] < 0.5f) {
        ulong cur_tick = ulong(cfg_u[CU_TICK_LO]) | (ulong(cfg_u[CU_TICK_HI]) << 32);
        float t_s = float(cur_tick) * cfg_f[CF_DT];
        float ww = cfg_f[CF_WORLD_W], wh = cfg_f[CF_WORLD_H];
        float cw = ww / float(gx), ch = wh / float(gy);
        bool clamp_y = (cfg_u[CU_CLAMP_Y] != 0u);
        uint mode = cfg_u[CU_RES_MODE];
        float wx = (float(int(c) % gx) + 0.5f) * cw;
        float wy = (float(int(c) / gx) + 0.5f) * ch;
        float prad = max(cw, cfg_f[CF_POCKET_RAD]);
        float inv_2s2 = 1.0f / (2.0f * prad * prad);
        float cut2 = 9.0f * prad * prad;
        float per = cfg_f[CF_POCKET_PER];
        float bg = clamp(cfg_f[CF_RES_BG], 0.0f, 1.0f);

        float pval = 0.0f;
        uint np = cfg_u[CU_N_POCKETS];
        for (uint k = 0u; k < np; ++k) {
            float4 pk0 = pockets[k * 2u + 0u];
            float phase = pockets[k * 2u + 1u].x;
            float pulse = 1.0f;
            if (per > 1e-6f) {
                float s = sin(V5_PI * (t_s / per + phase));
                pulse = s * s;
            }
            if (pulse <= 1e-4f) continue;
            float cx = rem_euclid(pk0.x + pk0.z * t_s, ww);
            float cy;
            if (mode == 2u) {
                cy = pk0.y;
            } else if (clamp_y) {
                float span = max(1.0f, wh - 4.0f * ch);
                float u = rem_euclid((pk0.y - 2.0f * ch) + pk0.w * t_s, 2.0f * span);
                cy = 2.0f * ch + ((u <= span) ? u : (2.0f * span - u));
            } else {
                cy = rem_euclid(pk0.y + pk0.w * t_s, wh);
            }
            float dx = fabs(wx - cx); if (dx > 0.5f * ww) dx = ww - dx;
            float dy = fabs(wy - cy); if (!clamp_y && dy > 0.5f * wh) dy = wh - dy;
            float d2 = dx * dx + dy * dy;
            if (d2 < cut2) pval += pulse * exp(-d2 * inv_2s2);
        }

        if (mode == 1u) {
            float sun_y = exp(-3.2f * (wy / wh));
            w_cell = (bg + (1.0f - bg) * sun_y) * (0.35f + 0.65f * min(pval, 2.0f));
        } else {
            w_cell = bg + (1.0f - bg) * pval;
        }
        if (cfg_f[CF_CANOPY] > 0.0f) {
            w_cell /= (1.0f + cfg_f[CF_CANOPY] * float(cell_occ[c]));
        }
        res_weights[c] = w_cell;
    } else if (int(c) < n) {
        res_weights[c] = 0.0f;
    }

    sh[ltid] = w_cell;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint s = 128u; s > 0u; s >>= 1u) {
        if (ltid < s) sh[ltid] += sh[ltid + s];
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (ltid == 0u && sh[0] > 0.0f) {
        atomic_add_f32(&queues[Q_RES_WSUM], sh[0]);
    }
}

kernel void v5_resources_inject(
    constant uint* cfg_u [[buffer(0)]],
    constant float* cfg_f [[buffer(1)]],
    const device float* res_weights [[buffer(2)]],
    const device uint* queues [[buffer(3)]],
    device float* field_dst [[buffer(4)]],
    uint c [[thread_position_in_grid]]
) {
    uint n = cfg_u[CU_GX] * cfg_u[CU_GY];
    if (c >= n || cfg_u[CU_RES_EN] == 0u) return;
    float w_sum = as_type<float>(queues[Q_RES_WSUM]);
    if (w_sum <= 1e-12f) return;
    float w = res_weights[c];
    if (w <= 0.0f) return;
    float cw = cfg_f[CF_WORLD_W] / float(cfg_u[CU_GX]);
    float ch = cfg_f[CF_WORLD_H] / float(cfg_u[CU_GY]);
    float total_budget = cfg_f[CF_RES_POWER] * (float(cfg_u[CU_OPEN_CELLS]) * cw * ch) * cfg_f[CF_DT];
    field_dst[c] += w * (total_budget / w_sum);
}

// 3-Level Vision Pyramid Kernels (L0 -> L1 4x4, L1 -> L2 4x4, separable [1,2,1]/4 smooth)
kernel void v5_pyramid_downsample4(
    constant uint* dims [[buffer(0)]], // [src_w, src_h, dst_w, dst_h]
    const device float* src [[buffer(1)]],
    device float* dst [[buffer(2)]],
    uint tid [[thread_position_in_grid]]
) {
    uint sw = dims[0], sh = dims[1], dw = dims[2], dh = dims[3];
    uint dn = dw * dh;
    uint sn = sw * sh;
    uint total = uint(V5_ACTIVE_PLANES) * dn;
    if (tid >= total) return;
    uint p = tid / dn;
    uint cell = tid % dn;
    uint bx = cell % dw, by = cell / dw;
    uint x0 = bx * 4u, y0 = by * 4u;
    const device float* sp = src + p * sn;
    float acc = 0.0f;
    for (uint dy = 0u; dy < 4u; ++dy) {
        uint row = (y0 + dy) * sw + x0;
        acc += sp[row] + sp[row + 1u] + sp[row + 2u] + sp[row + 3u];
    }
    dst[tid] = acc * 0.0625f;
}

kernel void v5_pyramid_smooth_h(
    constant uint* dims [[buffer(0)]], // [w, h, clamp_y, 0]
    const device float* src [[buffer(1)]],
    device float* tmp [[buffer(2)]],
    uint tid [[thread_position_in_grid]]
) {
    uint w = dims[0], h = dims[1];
    uint n = w * h;
    if (tid >= uint(V5_ACTIVE_PLANES) * n) return;
    uint p = tid / n;
    uint cell = tid % n;
    uint x = cell % w, y = cell / w;
    uint xl = (x == 0u) ? (w - 1u) : (x - 1u);
    uint xr = (x + 1u == w) ? 0u : (x + 1u);
    uint base = p * n + y * w;
    tmp[tid] = 0.25f * src[base + xl] + 0.5f * src[base + x] + 0.25f * src[base + xr];
}

kernel void v5_pyramid_smooth_v(
    constant uint* dims [[buffer(0)]], // [w, h, clamp_y, 0]
    const device float* tmp [[buffer(1)]],
    device float* dst [[buffer(2)]],
    uint tid [[thread_position_in_grid]]
) {
    uint w = dims[0], h = dims[1];
    bool clamp_y = (dims[2] != 0u);
    uint n = w * h;
    if (tid >= uint(V5_ACTIVE_PLANES) * n) return;
    uint p = tid / n;
    uint cell = tid % n;
    uint x = cell % w, y = cell / w;
    uint yu = (y == 0u) ? (clamp_y ? 0u : (h - 1u)) : (y - 1u);
    uint yd = (y + 1u == h) ? (clamp_y ? (h - 1u) : 0u) : (y + 1u);
    uint pbase = p * n;
    dst[tid] = 0.25f * tmp[pbase + yu * w + x] + 0.5f * tmp[pbase + y * w + x] + 0.25f * tmp[pbase + yd * w + x];
}
