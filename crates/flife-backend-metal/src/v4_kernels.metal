#include <metal_stdlib>
using namespace metal;

// FrankenLife Version 4 (`field-ecology-v4` Multicellular Biophysics) Apple Metal Kernels.
// 1:1 mirror of CPU `flife-engine::v4_world` and NVIDIA CUDA `cuda/v4_kernels.cuh`.

constant int V4_PLANES = 8;
constant int V4_MOMENTS = 4;
constant int V4_INPUT_LEN = 28;
constant int V4_RAW_OUT_LEN = 16;
constant int V4_MAX_BIN_CELLS = 48;

constant int PLANE_ENERGY = 0;
constant int PLANE_MOMENT0 = 1;
constant int PLANE_MORPH0 = 5;
constant int PLANE_BARRIER = 7;

constant float V4_TAU = 6.283185307179586f;
constant float V4_PI  = 3.141592653589793f;

// Frozen Stream codes matching Rust `flife_core::rng::Stream::code()`
constant ulong STREAM_FOUNDERS  = 0x666f756e64657273UL;
constant ulong STREAM_MUTATION  = 0x6d75746174696f6eUL;
constant ulong STREAM_BIRTH     = 0x6269727468696e67UL;

constant ulong LANE_TOPO_0   = (1UL << 48) | 0UL;
constant ulong LANE_WEIGHT_0 = (2UL << 48) | 0UL;
constant ulong LANE_WEIGHT_1 = (2UL << 48) | 1UL;
constant ulong LANE_AFF_2    = (5UL << 48) | 2UL;
constant ulong LANE_AFF_3    = (5UL << 48) | 3UL;

// cfg_u indices (32 uints)
constant int CU_N_ORGS        = 0;
constant int CU_MAX_POP       = 1;
constant int CU_GX            = 2;
constant int CU_GY            = 3;
constant int CU_BX            = 4;
constant int CU_BY            = 5;
constant int CU_HIDDEN        = 6;
constant int CU_PARAMS        = 7;
constant int CU_VARIANT       = 8;
constant int CU_ADH_EN        = 9;
constant int CU_PCP_EN        = 10;
constant int CU_GAP_EN        = 11;
constant int CU_PRED_EN       = 12;
constant int CU_EPI_EN        = 13;
constant int CU_ORI_BUD       = 14;
constant int CU_AMB_EN        = 15;
constant int CU_MORPH_EN      = 16;
constant int CU_N_BLOOMS      = 17;
constant int CU_OPEN_CELLS    = 18;
constant int CU_SEED_LO       = 19;
constant int CU_SEED_HI       = 20;
constant int CU_TICK_LO       = 21;
constant int CU_TICK_HI       = 22;
constant int CU_COOLDOWN_T    = 23;
constant int CU_ARG0          = 24;
constant int CU_ARG1          = 25;

// cfg_f indices (64 floats)
constant int CF_WORLD_W       = 0;
constant int CF_WORLD_H       = 1;
constant int CF_DT            = 2;
constant int CF_UPTAKE_CAP    = 3;
constant int CF_UPTAKE_HALF   = 4;
constant int CF_E_SCALE       = 5;
constant int CF_BASAL         = 6;
constant int CF_NEURAL_COST   = 7;
constant int CF_BIRTH_E       = 8;
constant int CF_REPRO_RATE    = 9;
constant int CF_MIN_PAR_ATT   = 10;
constant int CF_MIN_CHILD_E   = 11;
constant int CF_MIN_PAR_AFTER = 12;
constant int CF_CORPSE_REC    = 13;
constant int CF_CELL_R        = 14;
constant int CF_DRAG          = 15;
constant int CF_MAX_ACC       = 16;
constant int CF_MAX_SPD       = 17;
constant int CF_LAT_RATIO     = 18;
constant int CF_TURN_LIM      = 19;
constant int CF_HARD_CORE     = 20;
constant int CF_VISC_COUP     = 21;
constant int CF_CON_GAIN      = 22;
constant int CF_SHEAR_GAIN    = 23;
constant int CF_WORK_COST     = 24;
constant int CF_ADH_RANGE     = 25;
constant int CF_ADH_STIFF     = 26;
constant int CF_CAD_THRESH    = 27;
constant int CF_PCP_TORQUE    = 28;
constant int CF_MAX_WEDGE     = 29;
constant int CF_BASE_ADH_INIT = 30;
constant int CF_GAP_COND      = 31;
constant int CF_GAP_MAX_FRAC  = 32;
constant int CF_GAP_LOSS      = 33;
constant int CF_SIG_COUP      = 34;
constant int CF_BITE_RANGE    = 35;
constant int CF_BITE_RATE     = 36;
constant int CF_KIN_MISMATCH  = 37;
constant int CF_PRED_EFF      = 38;
constant int CF_DETRITUS_FRAC = 39;
constant int CF_ARMOR_RED     = 40;
constant int CF_ARMOR_MAINT   = 41;
constant int CF_BITE_MAINT    = 42;
constant int CF_ARMOR_PEN     = 43;
constant int CF_BITE_PEN      = 44;
constant int CF_SEN_SCALE     = 45;
constant int CF_SEN_MAX       = 46;
constant int CF_EPI_RATE      = 47;
constant int CF_EPI_MOD       = 48;
constant int CF_HIPPO_LIM     = 49;
constant int CF_BUD_OFF       = 50;
constant int CF_ASYM_KICK     = 51;
constant int CF_AMB_POWER     = 52;
constant int CF_BLOOM_RAD     = 53;
constant int CF_BLOOM_BG      = 54;
constant int CF_AMB_PURITY    = 55;
constant int CF_CANOPY        = 56;
constant int CF_MORPH_SEC     = 57;
constant int CF_MORPH_COST    = 58;
constant int CF_WALL_REST     = 59;
constant int CF_MUT_W_PROB    = 60;
constant int CF_MUT_W_STD     = 61;
constant int CF_MUT_T_STD     = 62;
constant int CF_MUT_EREG_PROB = 63;

// Queue / stats indices (16 atomic uints)
constant int Q_FREE_TOP   = 0;
constant int Q_DEAD_CNT   = 1;
constant int Q_NEXT_CNT   = 2;
constant int Q_NEXT_ID_LO = 3;
constant int Q_NEXT_ID_HI = 4;
constant int Q_BIRTHS     = 5;
constant int Q_DEATHS     = 6;
constant int Q_REFUSED    = 7;
constant int Q_GAP_FLOW   = 8;  // f32 bits
constant int Q_PRED_FLOW  = 9;  // f32 bits
constant int Q_SIG_FLOW   = 10; // f32 bits

// Per-organism compact state packed into 10 float4s (160 bytes/org) + 1 uint4 meta (id_lo, id_hi, lin_lo, age) + 1 uint4 meta2 (cd_lo, gslot, lin_hi, cd_hi)
// State slots per org `i` (base = i * 10):
// 0: (px, py, vx, vy)
// 1: (heading, energy, prev_energy, contact_count)
// 2: rec (h0..h3)
// 3: c_eff
// 4: c_base
// 5: epi_kick
// 6: traits (hetero, base_pol, base_wedge, base_adh)
// 7: eff0 (adh, con, shear, armor)
// 8: eff1 (bite, pol, wedge, contacts)
// 9: scratch / unused

// Pass1 per-org buffer (base = i * 7 float4s):
// 0: (fx, fy, torque, contact_count)
// 1: (gap_demand, gap_scale, prey_demand, prey_scale)
// 2: dens_quad
// 3: kin_quad
// 4: (nonkin_front, nonkin_any, h_nbr_w, nbr_e_sum)
// 5: h_nbr_sum
// 6: (org_u_req, as_type<float>(org_cell), 0, 0)

static inline void atomic_add_f32(device atomic_uint* addr, float val) {
    if (val == 0.0f) return;
    uint expected = atomic_load_explicit(addr, memory_order_relaxed);
    while (true) {
        float next_f = as_type<float>(expected) + val;
        uint desired = as_type<uint>(next_f);
        if (atomic_compare_exchange_weak_explicit(
                addr, &expected, desired, memory_order_relaxed, memory_order_relaxed)) {
            break;
        }
    }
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

static inline float sigmoid_f(float x) {
    return 1.0f / (1.0f + exp(-clamp(x, -20.0f, 20.0f)));
}

static inline float logit_f(float p) {
    float q = clamp(p, 1e-4f, 1.0f - 1e-4f);
    return log(q / (1.0f - q));
}

static inline float4 normalize4_f(float4 v, float4 fb) {
    float n2 = dot(v, v);
    if (n2 > 1e-12f) return v * rsqrt(n2);
    return fb;
}

static inline int bin_of(float px, float py, int bx, int by, float inv_bw, float inv_bh) {
    int ix = int(floor(px * inv_bw)) % bx; if (ix < 0) ix += bx;
    int iy = int(floor(py * inv_bh)) % by; if (iy < 0) iy += by;
    return iy * bx + ix;
}

static inline int cell_of(float px, float py, int gx, int gy, float inv_cw, float inv_ch) {
    int ix = int(floor(px * inv_cw)) % gx; if (ix < 0) ix += gx;
    int iy = int(floor(py * inv_ch)) % gy; if (iy < 0) iy += gy;
    return iy * gx + ix;
}

static inline void deposit_conserved_cic(
    device atomic_uint* acc_field, const device float* barrier,
    int gx, int gy, float inv_cw, float inv_ch,
    float px, float py, float amount, float4 dir
) {
    if (amount <= 0.0f || !isfinite(amount)) return;
    int n_cells = gx * gy;
    float fx = rem_euclid(px * inv_cw - 0.5f, float(gx));
    float fy = rem_euclid(py * inv_ch - 0.5f, float(gy));
    int ix0 = int(floor(fx)) % gx, iy0 = int(floor(fy)) % gy;
    int ix1 = (ix0 + 1) % gx, iy1 = (iy0 + 1) % gy;
    float tx = fx - floor(fx), ty = fy - floor(fy);
    int cells[4] = { iy0*gx + ix0, iy0*gx + ix1, iy1*gx + ix0, iy1*gx + ix1 };
    float rw[4] = { (1.0f-tx)*(1.0f-ty), tx*(1.0f-ty), (1.0f-tx)*ty, tx*ty };
    float w[4] = {0,0,0,0};
    float osum = 0.0f;
    for (int k = 0; k < 4; ++k) {
        if (barrier[cells[k]] < 0.5f) { w[k] = rw[k]; osum += rw[k]; }
    }
    if (osum <= 1e-12f) return;
    float inv_o = 1.0f / osum;
    for (int k = 0; k < 4; ++k) {
        if (w[k] > 0.0f) {
            float de = amount * w[k] * inv_o;
            int c = cells[k];
            atomic_add_f32(&acc_field[0 * n_cells + c], de);
            atomic_add_f32(&acc_field[1 * n_cells + c], de * dir.x);
            atomic_add_f32(&acc_field[2 * n_cells + c], de * dir.y);
            atomic_add_f32(&acc_field[3 * n_cells + c], de * dir.z);
            atomic_add_f32(&acc_field[4 * n_cells + c], de * dir.w);
        }
    }
}

static inline void deposit_morph_cic(
    device atomic_uint* acc_field, const device float* barrier, int ch,
    int gx, int gy, float inv_cw, float inv_ch,
    float px, float py, float mass
) {
    if (mass <= 0.0f || !isfinite(mass)) return;
    int n_cells = gx * gy;
    float fx = rem_euclid(px * inv_cw - 0.5f, float(gx));
    float fy = rem_euclid(py * inv_ch - 0.5f, float(gy));
    int ix0 = int(floor(fx)) % gx, iy0 = int(floor(fy)) % gy;
    int ix1 = (ix0 + 1) % gx, iy1 = (iy0 + 1) % gy;
    float tx = fx - floor(fx), ty = fy - floor(fy);
    int cells[4] = { iy0*gx + ix0, iy0*gx + ix1, iy1*gx + ix0, iy1*gx + ix1 };
    float rw[4] = { (1.0f-tx)*(1.0f-ty), tx*(1.0f-ty), (1.0f-tx)*ty, tx*ty };
    float w[4] = {0,0,0,0};
    float osum = 0.0f;
    for (int k = 0; k < 4; ++k) {
        if (barrier[cells[k]] < 0.5f) { w[k] = rw[k]; osum += rw[k]; }
    }
    if (osum <= 1e-12f) return;
    float inv_o = 1.0f / osum;
    int plane = 5 + ch;
    for (int k = 0; k < 4; ++k) {
        if (w[k] > 0.0f) atomic_add_f32(&acc_field[plane * n_cells + cells[k]], mass * w[k] * inv_o);
    }
}

// ---------------------------------------------------------------------------
// Kernel 0 & 1: Tick Scratch Zero + Spatial Hash Binning (GPU 2-level scan)
// ---------------------------------------------------------------------------
kernel void v4_zero_tick_scratch(
    constant uint* cfg_u [[buffer(0)]],
    device uint* bin_counts [[buffer(1)]],
    device uint* cell_demand [[buffer(2)]],
    device uint* cell_density [[buffer(3)]],
    device uint* acc_field [[buffer(4)]],
    device uint* queues [[buffer(5)]],
    uint tid [[thread_position_in_grid]]
) {
    uint n_bins = cfg_u[CU_BX] * cfg_u[CU_BY];
    uint n_cells = cfg_u[CU_GX] * cfg_u[CU_GY];
    uint acc_n = 7u * n_cells;
    if (tid < n_bins) bin_counts[tid] = 0u;
    if (tid < n_cells) {
        cell_demand[tid] = 0u;
        cell_density[tid] = 0u;
    }
    if (tid < acc_n) acc_field[tid] = 0u;
    if (tid == 0u) {
        queues[Q_DEAD_CNT] = 0u;
        queues[Q_NEXT_CNT] = 0u;
    }
}

kernel void v4_bin_count(
    constant uint* cfg_u [[buffer(0)]],
    constant float* cfg_f [[buffer(1)]],
    const device float4* org_cur [[buffer(2)]],
    device atomic_uint* bin_counts [[buffer(3)]],
    uint i [[thread_position_in_grid]]
) {
    uint n_orgs = cfg_u[CU_N_ORGS];
    if (i >= n_orgs) return;
    int bx = int(cfg_u[CU_BX]), by = int(cfg_u[CU_BY]);
    float inv_bw = float(bx) / cfg_f[CF_WORLD_W];
    float inv_bh = float(by) / cfg_f[CF_WORLD_H];
    float4 kin = org_cur[i * 10u + 0u];
    int b = bin_of(kin.x, kin.y, bx, by, inv_bw, inv_bh);
    atomic_fetch_add_explicit(&bin_counts[b], 1u, memory_order_relaxed);
}

kernel void v4_bin_scan_blocks(
    constant uint* cfg_u [[buffer(0)]],
    const device uint* counts [[buffer(1)]],
    device uint* offsets [[buffer(2)]],
    device uint* block_sums [[buffer(3)]],
    uint tid [[thread_position_in_grid]],
    uint ltid [[thread_position_in_threadgroup]],
    uint gid [[threadgroup_position_in_grid]]
) {
    uint n_bins = cfg_u[CU_BX] * cfg_u[CU_BY];
    threadgroup uint sh[256];
    uint v = (tid < n_bins) ? counts[tid] : 0u;
    sh[ltid] = v;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    // Inclusive Hillis-Steele scan within 256-thread block
    for (uint off = 1u; off < 256u; off <<= 1u) {
        uint add = (ltid >= off) ? sh[ltid - off] : 0u;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        sh[ltid] += add;
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (tid < n_bins) offsets[tid] = sh[ltid] - v;
    if (ltid == 255u) block_sums[gid] = sh[255u];
}

kernel void v4_bin_scan_top(
    constant uint* cfg_u [[buffer(0)]],
    const device uint* block_sums [[buffer(1)]],
    device uint* block_offs [[buffer(2)]],
    uint ltid [[thread_position_in_threadgroup]]
) {
    // Single-thread exclusive prefix over block_sums (works for arbitrary bin counts).
    if (ltid != 0u) return;
    uint n_bins = cfg_u[CU_BX] * cfg_u[CU_BY];
    uint n_blocks = (n_bins + 255u) / 256u;
    uint acc = 0u;
    for (uint b = 0u; b < n_blocks; ++b) {
        block_offs[b] = acc;
        acc += block_sums[b];
    }
}

kernel void v4_bin_scan_add(
    constant uint* cfg_u [[buffer(0)]],
    const device uint* block_offs [[buffer(1)]],
    device uint* offsets [[buffer(2)]],
    device uint* cursor [[buffer(3)]],
    uint tid [[thread_position_in_grid]],
    uint gid [[threadgroup_position_in_grid]]
) {
    uint n_bins = cfg_u[CU_BX] * cfg_u[CU_BY];
    uint n_orgs = cfg_u[CU_N_ORGS];
    if (tid < n_bins) {
        uint val = offsets[tid] + block_offs[gid];
        offsets[tid] = val;
        cursor[tid] = val;
    }
    if (tid == 0u) offsets[n_bins] = n_orgs;
}

kernel void v4_bin_scatter(
    constant uint* cfg_u [[buffer(0)]],
    constant float* cfg_f [[buffer(1)]],
    const device float4* org_cur [[buffer(2)]],
    device atomic_uint* bin_cursor [[buffer(3)]],
    device uint* bin_sorted [[buffer(4)]],
    uint i [[thread_position_in_grid]]
) {
    uint n_orgs = cfg_u[CU_N_ORGS];
    if (i >= n_orgs) return;
    int bx = int(cfg_u[CU_BX]), by = int(cfg_u[CU_BY]);
    float inv_bw = float(bx) / cfg_f[CF_WORLD_W];
    float inv_bh = float(by) / cfg_f[CF_WORLD_H];
    float4 kin = org_cur[i * 10u + 0u];
    int b = bin_of(kin.x, kin.y, bx, by, inv_bw, inv_bh);
    uint pos = atomic_fetch_add_explicit(&bin_cursor[b], 1u, memory_order_relaxed);
    bin_sorted[pos] = i;
}

// ---------------------------------------------------------------------------
// Kernel 2: Pass 1 Fused Pairwise Biophysics, Quadrant Retina & Uptake Demand
// ---------------------------------------------------------------------------
kernel void v4_pass1_biophysics(
    constant uint* cfg_u [[buffer(0)]],
    constant float* cfg_f [[buffer(1)]],
    const device uint* bin_offsets [[buffer(2)]],
    const device uint* bin_sorted [[buffer(3)]],
    const device float4* org_cur [[buffer(4)]],
    const device uint4* meta_cur [[buffer(5)]],
    const device float* field_cur [[buffer(6)]],
    device float4* p1_out [[buffer(7)]],
    device atomic_uint* cell_demand [[buffer(8)]],
    device atomic_uint* cell_density [[buffer(9)]],
    uint i [[thread_position_in_grid]]
) {
    uint n_orgs = cfg_u[CU_N_ORGS];
    if (i >= n_orgs) return;

    float ww = cfg_f[CF_WORLD_W], wh = cfg_f[CF_WORLD_H];
    float dt = cfg_f[CF_DT];
    int bx = int(cfg_u[CU_BX]), by = int(cfg_u[CU_BY]);
    float inv_bw = float(bx) / ww, inv_bh = float(by) / wh;
    float d0 = 2.0f * cfg_f[CF_CELL_R];
    float d_jkr = 0.80f * d0;
    float inv_d0 = 1.0f / max(d0, 1e-6f);
    float r_adh = cfg_f[CF_ADH_RANGE] * d0;
    float r_adh2 = r_adh * r_adh;
    float inv_r_adh = 1.0f / max(r_adh, 1e-6f);
    float inv_r_adh2 = inv_r_adh * inv_r_adh;
    float inv_adh_span = 1.0f / max(r_adh - d_jkr, 1e-6f);
    float r_bite = cfg_f[CF_BITE_RANGE] * d0;
    float inv_r_bite = 1.0f / max(r_bite, 1e-6f);
    float tau_cad = cfg_f[CF_CAD_THRESH];
    float inv_1m_tau = 1.0f / max(1.0f - tau_cad, 1e-6f);

    uint base_i = i * 10u;
    float4 k0 = org_cur[base_i + 0u];
    float4 k1 = org_cur[base_i + 1u];
    float4 ci = org_cur[base_i + 3u];
    float4 cbi = org_cur[base_i + 4u];
    float4 tri = org_cur[base_i + 6u];
    float4 e0i = org_cur[base_i + 7u];
    float4 e1i = org_cur[base_i + 8u];
    uint4 m0i = meta_cur[i * 2u + 0u];
    ulong idi = ulong(m0i.x) | (ulong(m0i.y) << 32);

    float xi = k0.x, yi = k0.y, vxi = k0.z, vyi = k0.w;
    float th_i = k1.x, ei = k1.y;
    float px_i = cos(th_i), py_i = sin(th_i);
    float perp_x = -py_i, perp_y = px_i;

    int bix = int(floor(xi * inv_bw)) % bx; if (bix < 0) bix += bx;
    int biy = int(floor(yi * inv_bh)) % by; if (biy < 0) biy += by;

    float fx = 0.0f, fy = 0.0f, torque = 0.0f;
    float gap_dem = 0.0f, prey_dem = 0.0f;
    float4 dq = float4(0.0f), kq = float4(0.0f), hns = float4(0.0f);
    float nk_f = 0.0f, nk_a = 0.0f, hnw = 0.0f, nes = 0.0f, cc = 0.0f;

    for (int dy_b = -1; dy_b <= 1; ++dy_b) {
        int nby = biy + dy_b; if (nby < 0) nby += by; else if (nby >= by) nby -= by;
        for (int dx_b = -1; dx_b <= 1; ++dx_b) {
            int nbx = bix + dx_b; if (nbx < 0) nbx += bx; else if (nbx >= bx) nbx -= bx;
            int b = nby * bx + nbx;
            uint start = bin_offsets[b];
            uint end = min(bin_offsets[b + 1], start + uint(V4_MAX_BIN_CELLS));
            for (uint p = start; p < end; ++p) {
                uint j = bin_sorted[p];
                if (j == i) continue;
                uint bj = j * 10u;
                float4 k0j = org_cur[bj + 0u];
                float dx = wrap_delta(k0j.x - xi, ww);
                float dy = wrap_delta(k0j.y - yi, wh);
                float d2 = dx * dx + dy * dy;
                if (d2 >= r_adh2) continue;
                float d = sqrt(d2);
                float rx, ry;
                if (d > 1e-6f) {
                    float inv_d = 1.0f / d;
                    rx = dx * inv_d; ry = dy * inv_d;
                } else {
                    uint4 m0j = meta_cur[j * 2u + 0u];
                    ulong idj = ulong(m0j.x) | (ulong(m0j.y) << 32);
                    rx = (idi < idj) ? 1.0f : -1.0f;
                    ry = 0.0f;
                }
                float w_d = 1.0f - d * inv_r_adh;
                float s_act = max(0.0f, 1.0f - d2 * inv_r_adh2);

                float4 k1j = org_cur[bj + 1u];
                float4 cj = org_cur[bj + 3u];
                float4 trj = org_cur[bj + 6u];
                float4 e0j = org_cur[bj + 7u];
                float4 e1j = org_cur[bj + 8u];

                float q_mhc = dot(cbi, org_cur[bj + 4u]);
                float q_homo = dot(ci, cj);
                float q_het = ci.x*cj.y + ci.y*cj.x + ci.z*cj.w + ci.w*cj.z;
                float eta_het = 0.5f * (tri.x + trj.x);
                float q_diff = (1.0f - eta_het) * q_homo + eta_het * q_het;
                float q_cad = 0.62f * q_mhc + 0.38f * q_diff;
                float cad_match = clamp((q_cad - tau_cad) * inv_1m_tau, 0.0f, 1.0f);
                float a_ij = (cfg_u[CU_ADH_EN] != 0u) ? sqrt(max(0.0f, e0i.x * e0j.x)) * cad_match : 0.0f;

                float px_j = cos(k1j.x), py_j = sin(k1j.x);
                float alpha_ij = sqrt(max(0.0f, e1i.y * e1j.y));
                float bar_beta = 0.5f * (e1i.z + e1j.z);
                float p_dot = px_i * px_j + py_i * py_j;
                float ri = px_i * rx + py_i * ry;
                float rj = px_j * rx + py_j * ry;
                float s_wedge = 1.0f;
                if (cfg_u[CU_PCP_EN] != 0u) {
                    float guard = clamp(2.0f * p_dot, 0.0f, 1.0f);
                    float raw = (p_dot - ri * rj + bar_beta * (ri - rj)) / (1.0f + bar_beta * bar_beta);
                    s_wedge = guard * clamp(raw, 0.0f, 1.0f);
                }
                float a_eff_ij = a_ij * ((1.0f - 0.76f * alpha_ij) + 0.76f * alpha_ij * s_wedge);

                float f_rad = 0.0f;
                if (d < d0 && cfg_f[CF_HARD_CORE] > 0.0f) {
                    float x = d * inv_d0;
                    f_rad -= cfg_f[CF_HARD_CORE] * (1.0f - x) / max(0.25f, x);
                }
                if (d > d_jkr && a_eff_ij > 0.0f && cfg_f[CF_ADH_STIFF] > 0.0f) {
                    float u = clamp((d - d_jkr) * inv_adh_span, 0.0f, 1.0f);
                    f_rad += cfg_f[CF_ADH_STIFF] * a_eff_ij * (4.0f * u * (1.0f - u));
                }
                if (a_ij > 0.0f && cfg_f[CF_CON_GAIN] > 0.0f) {
                    f_rad += cfg_f[CF_CON_GAIN] * 0.5f * (e0i.y + e0j.y) * a_ij * s_act;
                }
                fx += f_rad * rx;
                fy += f_rad * ry;

                if (a_ij > 0.0f && cfg_f[CF_SHEAR_GAIN] > 0.0f) {
                    float tx = -ry, ty = rx;
                    float sh_i = e0i.z * (px_i * tx + py_i * ty);
                    float sh_j = e0j.z * (px_j * tx + py_j * ty);
                    float f_sh = cfg_f[CF_SHEAR_GAIN] * a_ij * s_act * (sh_i - sh_j);
                    fx += f_sh * tx;
                    fy += f_sh * ty;
                }
                if (a_ij > 0.0f && cfg_f[CF_VISC_COUP] > 0.0f) {
                    float vc = cfg_f[CF_VISC_COUP] * a_ij * s_act;
                    fx += vc * (k0j.z - vxi);
                    fy += vc * (k0j.w - vyi);
                }
                if (cfg_u[CU_ADH_EN] != 0u && cfg_u[CU_PCP_EN] != 0u && a_ij > 0.0f && cfg_f[CF_PCP_TORQUE] > 0.0f) {
                    float cross_p = px_i * py_j - py_i * px_j;
                    float ri_perp = perp_x * rx + perp_y * ry;
                    torque += alpha_ij * a_ij * s_act * (cross_p - ri * ri_perp + bar_beta * ri_perp);
                }
                float ej = k1j.y;
                if (cfg_u[CU_GAP_EN] != 0u && a_ij > 0.0f && ei > ej) {
                    gap_dem += cfg_f[CF_GAP_COND] * a_ij * s_act * (ei - ej) * dt;
                }
                float mismatch = clamp(0.5f * (1.0f - q_mhc), 0.0f, 1.0f);
                float dmin = cfg_f[CF_KIN_MISMATCH];
                if (cfg_u[CU_PRED_EN] != 0u && d < r_bite && mismatch > dmin) {
                    float bw = cfg_f[CF_BITE_RATE] * e1j.x * (mismatch - dmin)
                        * (1.0f - cfg_f[CF_ARMOR_RED] * e0i.w) * (1.0f - d * inv_r_bite) * dt;
                    prey_dem += max(0.0f, bw);
                }

                float f_par = rx * px_i + ry * py_i;
                float f_perp = rx * perp_x + ry * perp_y;
                float qf = max(0.0f, f_par), qb = max(0.0f, -f_par);
                float ql = max(0.0f, f_perp), qr = max(0.0f, -f_perp);
                dq += float4(qf, qb, ql, qr) * w_d;
                if (a_ij > 0.0f) {
                    kq += float4(qf, qb, ql, qr) * (a_ij * w_d);
                    hns += a_ij * org_cur[bj + 2u];
                    nes += a_ij * ej;
                    hnw += a_ij;
                }
                float nk = max(0.0f, mismatch - dmin) * w_d;
                nk_f += qf * nk;
                nk_a += nk;
                cc += w_d;
            }
        }
    }

    float g_scale = (gap_dem > 1e-12f) ? min(1.0f, (cfg_f[CF_GAP_MAX_FRAC] * ei) / gap_dem) : 0.0f;
    float e_after_gap = max(0.0f, ei - g_scale * gap_dem);
    float p_scale = (prey_dem > 1e-12f) ? min(1.0f, e_after_gap / prey_dem) : 0.0f;

    int gx = int(cfg_u[CU_GX]), gy = int(cfg_u[CU_GY]);
    int n_cells = gx * gy;
    int cell = cell_of(xi, yi, gx, gy, float(gx) / ww, float(gy) / wh);
    atomic_add_f32(&cell_density[cell], 1.0f);
    float e_c = field_cur[PLANE_ENERGY * n_cells + cell];
    float req = 0.0f;
    if (e_c > 0.0f && field_cur[PLANE_BARRIER * n_cells + cell] < 0.5f) {
        float arm_f = clamp(1.0f - cfg_f[CF_ARMOR_PEN] * e0i.w, 0.05f, 1.0f);
        float bite_f = clamp(1.0f - cfg_f[CF_BITE_PEN] * e1i.x, 0.05f, 1.0f);
        req = cfg_f[CF_UPTAKE_CAP] * arm_f * bite_f * (e_c / (e_c + max(1e-6f, cfg_f[CF_UPTAKE_HALF]))) * dt;
        atomic_add_f32(&cell_demand[cell], req);
    }

    uint pb = i * 7u;
    p1_out[pb + 0u] = float4(fx, fy, torque, cc);
    p1_out[pb + 1u] = float4(gap_dem, g_scale, prey_dem, p_scale);
    p1_out[pb + 2u] = dq;
    p1_out[pb + 3u] = kq;
    p1_out[pb + 4u] = float4(nk_f, nk_a, hnw, nes);
    p1_out[pb + 5u] = hns;
    p1_out[pb + 6u] = float4(req, as_type<float>(uint(cell)), 0.0f, 0.0f);
}

// ---------------------------------------------------------------------------
// Kernel 3: Exact Field Uptake Debit (`INV-04`)
// ---------------------------------------------------------------------------
kernel void v4_uptake_debit(
    constant uint* cfg_u [[buffer(0)]],
    const device float* field_cur [[buffer(1)]],
    device float* field_next [[buffer(2)]],
    const device uint* cell_demand_u [[buffer(3)]],
    device float* cell_grant_ratio [[buffer(4)]],
    device float4* cell_z_dir [[buffer(5)]],
    uint c [[thread_position_in_grid]]
) {
    uint n_cells = cfg_u[CU_GX] * cfg_u[CU_GY];
    if (c >= n_cells) return;
    for (int p = 0; p < V4_PLANES; ++p) {
        field_next[uint(p) * n_cells + c] = field_cur[uint(p) * n_cells + c];
    }
    float dem = as_type<float>(cell_demand_u[c]);
    float e_old = field_cur[PLANE_ENERGY * n_cells + c];
    if (dem <= 0.0f || e_old <= 0.0f) {
        cell_grant_ratio[c] = 0.0f;
        cell_z_dir[c] = float4(0.0f);
        return;
    }
    float inv_e = 1.0f / e_old;
    cell_z_dir[c] = float4(
        field_cur[(PLANE_MOMENT0 + 0) * n_cells + c] * inv_e,
        field_cur[(PLANE_MOMENT0 + 1) * n_cells + c] * inv_e,
        field_cur[(PLANE_MOMENT0 + 2) * n_cells + c] * inv_e,
        field_cur[(PLANE_MOMENT0 + 3) * n_cells + c] * inv_e
    );
    float want = min(dem, e_old);
    float e_new = max(0.0f, e_old - want);
    float actual = e_old - e_new;
    if (actual <= 0.0f) {
        cell_grant_ratio[c] = 0.0f;
        return;
    }
    field_next[PLANE_ENERGY * n_cells + c] = e_new;
    float keep = e_new / e_old;
    for (int k = 0; k < V4_MOMENTS; ++k) {
        field_next[uint(PLANE_MOMENT0 + k) * n_cells + c] *= keep;
    }
    cell_grant_ratio[c] = actual / dem;
}

// ---------------------------------------------------------------------------
// Kernel 4: Pass 2 Gather + F16 Neural Brain + Motion + Mitosis + Recycling
// ---------------------------------------------------------------------------
kernel void v4_pass2_neural_settle(
    constant uint* cfg_u [[buffer(0)]],
    constant float* cfg_f [[buffer(1)]],
    const device uint* bin_offsets [[buffer(2)]],
    const device uint* bin_sorted [[buffer(3)]],
    const device float4* org_cur [[buffer(4)]],
    const device uint4* meta_cur [[buffer(5)]],
    device float4* org_nxt [[buffer(6)]],
    device uint4* meta_nxt [[buffer(7)]],
    const device float4* p1_in [[buffer(8)]],
    const device float* field_cur [[buffer(9)]],
    device atomic_uint* acc_field [[buffer(10)]],
    const device float* cell_grant_ratio [[buffer(11)]],
    const device float4* cell_z_dir [[buffer(12)]],
    device half* weights_slab [[buffer(13)]],
    device uint* free_slots [[buffer(14)]],
    device uint* dead_slots [[buffer(15)]],
    device atomic_uint* queues [[buffer(16)]],
    uint i [[thread_position_in_grid]],
    uint lid [[thread_position_in_threadgroup]],
    uint tg_size [[threads_per_threadgroup]]
) {
    threadgroup float tg_gap[256];
    threadgroup float tg_pred[256];
    threadgroup float tg_sig[256];
    float local_gap_flow = 0.0f;
    float local_pred_flow = 0.0f;
    float local_sig_flow = 0.0f;

    uint n_orgs = cfg_u[CU_N_ORGS];
    if (i < n_orgs) {

    float ww = cfg_f[CF_WORLD_W], wh = cfg_f[CF_WORLD_H];
    float dt = cfg_f[CF_DT];
    int gx = int(cfg_u[CU_GX]), gy = int(cfg_u[CU_GY]);
    int n_cells = gx * gy;
    float inv_cw = float(gx) / ww, inv_ch = float(gy) / wh;
    int bx = int(cfg_u[CU_BX]), by = int(cfg_u[CU_BY]);
    float inv_bw = float(bx) / ww, inv_bh = float(by) / wh;
    float d0 = 2.0f * cfg_f[CF_CELL_R];
    float r_adh = cfg_f[CF_ADH_RANGE] * d0;
    float r_adh2 = r_adh * r_adh;
    float inv_r_adh2 = 1.0f / max(r_adh2, 1e-6f);
    float r_bite = cfg_f[CF_BITE_RANGE] * d0;
    float inv_r_bite = 1.0f / max(r_bite, 1e-6f);
    float tau_cad = cfg_f[CF_CAD_THRESH];
    float inv_1m_tau = 1.0f / max(1.0f - tau_cad, 1e-6f);
    const device float* barrier = field_cur + PLANE_BARRIER * n_cells;

    uint bi_o = i * 10u;
    float4 k0 = org_cur[bi_o + 0u];
    float4 k1 = org_cur[bi_o + 1u];
    float4 h_cur = org_cur[bi_o + 2u];
    float4 ci = org_cur[bi_o + 3u];
    float4 c_base = org_cur[bi_o + 4u];
    float4 ekick = org_cur[bi_o + 5u];
    float4 tri = org_cur[bi_o + 6u];
    float4 e0i = org_cur[bi_o + 7u];
    float4 e1i = org_cur[bi_o + 8u];
    uint4 m0 = meta_cur[i * 2u + 0u];
    uint4 m1 = meta_cur[i * 2u + 1u];
    ulong idi = ulong(m0.x) | (ulong(m0.y) << 32);
    uint gslot_i = m1.y;

    float xi = k0.x, yi = k0.y;
    float th_i = k1.x, ei = k1.y, prev_ei = k1.z;
    float px_i = cos(th_i), py_i = sin(th_i);
    float perp_x = -py_i, perp_y = px_i;

    uint pb = i * 7u;
    float4 p1_0 = p1_in[pb + 0u];
    float4 p1_1 = p1_in[pb + 1u];
    float4 dq = p1_in[pb + 2u];
    float4 kq = p1_in[pb + 3u];
    float4 nst = p1_in[pb + 4u];
    float4 hns = p1_in[pb + 5u];
    float4 upk = p1_in[pb + 6u];

    // 1. Pass 2 gather: incoming gap-junction ATP & contact predation
    float gap_in = 0.0f, pred_in = 0.0f;
    if (cfg_u[CU_GAP_EN] != 0u || cfg_u[CU_PRED_EN] != 0u) {
        int bix = int(floor(xi * inv_bw)) % bx; if (bix < 0) bix += bx;
        int biy = int(floor(yi * inv_bh)) % by; if (biy < 0) biy += by;
        float dmin = cfg_f[CF_KIN_MISMATCH];
        for (int dy_b = -1; dy_b <= 1; ++dy_b) {
            int nby = biy + dy_b; if (nby < 0) nby += by; else if (nby >= by) nby -= by;
            for (int dx_b = -1; dx_b <= 1; ++dx_b) {
                int nbx = bix + dx_b; if (nbx < 0) nbx += bx; else if (nbx >= bx) nbx -= bx;
                int b = nby * bx + nbx;
                uint start = bin_offsets[b];
                uint end = min(bin_offsets[b + 1], start + uint(V4_MAX_BIN_CELLS));
                for (uint p = start; p < end; ++p) {
                    uint j = bin_sorted[p];
                    if (j == i) continue;
                    uint bj = j * 10u;
                    float4 k0j = org_cur[bj + 0u];
                    float dx = wrap_delta(k0j.x - xi, ww);
                    float dy = wrap_delta(k0j.y - yi, wh);
                    float d2 = dx * dx + dy * dy;
                    if (d2 >= r_adh2) continue;
                    float d = sqrt(d2);
                    float s_act = max(0.0f, 1.0f - d2 * inv_r_adh2);
                    float4 cj = org_cur[bj + 3u];
                    float q_homo = dot(ci, cj);
                    float ej = org_cur[bj + 1u].y;
                    float4 p1j_1 = p1_in[j * 7u + 1u];

                    if (cfg_u[CU_GAP_EN] != 0u && ej > ei && p1j_1.y > 0.0f) {
                        float q_mhc = dot(c_base, org_cur[bj + 4u]);
                        float q_het = ci.x*cj.y + ci.y*cj.x + ci.z*cj.w + ci.w*cj.z;
                        float eta_het = 0.5f * (tri.x + org_cur[bj + 6u].x);
                        float q_diff = (1.0f - eta_het) * q_homo + eta_het * q_het;
                        float q_cad = 0.62f * q_mhc + 0.38f * q_diff;
                        float cad_match = clamp((q_cad - tau_cad) * inv_1m_tau, 0.0f, 1.0f);
                        float a_ij = (cfg_u[CU_ADH_EN] != 0u) ? sqrt(max(0.0f, e0i.x * org_cur[bj + 7u].x)) * cad_match : 0.0f;
                        if (a_ij > 0.0f) {
                            float jw = cfg_f[CF_GAP_COND] * a_ij * s_act * (ej - ei) * dt;
                            gap_in += (1.0f - cfg_f[CF_GAP_LOSS]) * p1j_1.y * jw;
                        }
                    }
                    if (cfg_u[CU_PRED_EN] != 0u && d < r_bite && p1j_1.w > 0.0f) {
                        float q_mhc = dot(c_base, org_cur[bj + 4u]);
                        float mismatch = clamp(0.5f * (1.0f - q_mhc), 0.0f, 1.0f);
                        if (mismatch > dmin) {
                            float bw = cfg_f[CF_BITE_RATE] * e1i.x * (mismatch - dmin)
                                * (1.0f - cfg_f[CF_ARMOR_RED] * org_cur[bj + 7u].w) * (1.0f - d * inv_r_bite) * dt;
                            pred_in += cfg_f[CF_PRED_EFF] * p1j_1.w * max(0.0f, bw);
                        }
                    }
                }
            }
        }
    }

    float gap_out = p1_1.y * p1_1.x;
    float pred_out = p1_1.w * p1_1.z;
    if (gap_out > 0.0f) local_gap_flow += gap_out * (1.0f - cfg_f[CF_GAP_LOSS]);
    if (pred_out > 0.0f) {
        float det = cfg_f[CF_DETRITUS_FRAC] * pred_out;
        if (det > 0.0f) deposit_conserved_cic(acc_field, barrier, gx, gy, inv_cw, inv_ch, xi, yi, det, ci);
        local_pred_flow += cfg_f[CF_PRED_EFF] * pred_out;
    }

    // 2. Uptake assimilation
    uint cell = as_type<uint>(upk.y);
    float u_grant = upk.x * cell_grant_ratio[cell];
    float u_gain = 0.0f, chem_match = 0.0f;
    if (u_grant > 0.0f) {
        chem_match = dot(ci, cell_z_dir[cell]);
        float eff = clamp(0.55f + 0.35f * chem_match, 0.15f, 0.90f);
        u_gain = min(u_grant, u_grant * eff);
    }

    // 3. Field bilinear sampling + gradients
    float fxs = rem_euclid(xi * inv_cw - 0.5f, float(gx));
    float fys = rem_euclid(yi * inv_ch - 0.5f, float(gy));
    int ix0 = int(floor(fxs)) % gx, iy0 = int(floor(fys)) % gy;
    int ix1 = (ix0 + 1) % gx, iy1 = (iy0 + 1) % gy;
    float tx = fxs - floor(fxs), ty = fys - floor(fys);
    int c00 = iy0*gx + ix0, c10 = iy0*gx + ix1, c01 = iy1*gx + ix0, c11 = iy1*gx + ix1;
    float w00 = (1.0f-tx)*(1.0f-ty), w10 = tx*(1.0f-ty), w01 = (1.0f-tx)*ty, w11 = tx*ty;

    float e00 = field_cur[c00], e10 = field_cur[c10], e01 = field_cur[c01], e11 = field_cur[c11];
    float q_loc = w00*e00 + w10*e10 + w01*e01 + w11*e11;
    float gq_x = ((e10 - e00)*(1.0f-ty) + (e11 - e01)*ty) * inv_cw;
    float gq_y = ((e01 - e00)*(1.0f-tx) + (e11 - e10)*tx) * inv_ch;

    const device float* m0p = field_cur + PLANE_MORPH0 * n_cells;
    float m00 = m0p[c00], m10 = m0p[c10], m01 = m0p[c01], m11 = m0p[c11];
    float m_loc = w00*m00 + w10*m10 + w01*m01 + w11*m11;
    float gm_x = ((m10 - m00)*(1.0f-ty) + (m11 - m01)*ty) * inv_cw;
    float gm_y = ((m01 - m00)*(1.0f-tx) + (m11 - m10)*tx) * inv_ch;

    float e_scale = max(1e-6f, cfg_f[CF_E_SCALE]);
    float sen_s = max(1.0f, cfg_f[CF_SEN_SCALE]);
    float age_s = float(m0.w) * dt;
    float inv_hn = 1.0f / (nst.z + 0.1f);
    float nbr_e_mean = (nst.z > 1e-6f) ? (nst.w / nst.z) : ei;
    float sc = cfg_f[CF_SIG_COUP];

    float inp[V4_INPUT_LEN];
    inp[0] = ei / (ei + e_scale);
    inp[1] = tanh((ei - prev_ei) / (dt * 2.0f));
    inp[2] = age_s / (age_s + sen_s);
    inp[3] = tanh(p1_0.w * 0.25f);
    inp[4] = h_cur.x; inp[5] = h_cur.y; inp[6] = h_cur.z; inp[7] = h_cur.w;
    inp[8] = tanh(q_loc / 1.5f);
    inp[9] = tanh((gq_x * px_i + gq_y * py_i) * 8.0f);
    inp[10] = tanh((gq_x * perp_x + gq_y * perp_y) * 8.0f);
    inp[11] = clamp(chem_match, -1.0f, 1.0f);
    inp[12] = tanh(dq.x); inp[13] = tanh(dq.y); inp[14] = tanh(dq.z); inp[15] = tanh(dq.w);
    inp[16] = tanh(kq.x - kq.y);
    inp[17] = tanh(kq.z - kq.w);
    inp[18] = tanh(nst.x * 2.0f);
    inp[19] = tanh(nst.y);
    inp[20] = tanh(sc * hns.x * inv_hn);
    inp[21] = tanh(sc * hns.y * inv_hn);
    inp[22] = tanh(sc * hns.z * inv_hn);
    inp[23] = tanh(sc * hns.w * inv_hn);
    inp[24] = tanh(m_loc);
    inp[25] = tanh((gm_x * px_i + gm_y * py_i) * 8.0f);
    inp[26] = tanh((gm_x * perp_x + gm_y * perp_y) * 8.0f);
    inp[27] = tanh((nbr_e_mean - ei) / e_scale);

    // 4. Native FP16 28 -> H -> 16 neural forward pass
    uint H = cfg_u[CU_HIDDEN];
    uint params_n = cfg_u[CU_PARAMS];
    uint off_b1 = uint(V4_INPUT_LEN) * H;
    uint off_w2 = off_b1 + H;
    uint off_b2 = off_w2 + H * uint(V4_RAW_OUT_LEN);
    uint off_ereg = off_b2 + uint(V4_RAW_OUT_LEN);
    const device half* wptr = weights_slab + ulong(gslot_i) * ulong(params_n);

    float raw_out[V4_RAW_OUT_LEN];
    if (cfg_u[CU_VARIANT] == 1u) {
        for (int o = 0; o < V4_RAW_OUT_LEN; ++o) raw_out[o] = 0.0f;
    } else {
        float hid[32];
        for (uint h = 0u; h < H; ++h) {
            float acc = float(wptr[off_b1 + h]);
            uint row = h * uint(V4_INPUT_LEN);
            for (int k = 0; k < V4_INPUT_LEN; ++k) acc += float(wptr[row + uint(k)]) * inp[k];
            hid[h] = tanh(acc);
        }
        for (uint o = 0u; o < uint(V4_RAW_OUT_LEN); ++o) {
            float acc = float(wptr[off_b2 + o]);
            uint row = off_w2 + o * H;
            for (uint h = 0u; h < H; ++h) acc += float(wptr[row + h]) * hid[h];
            raw_out[o] = acc;
        }
    }

    float thrust_fwd = tanh(raw_out[0]);
    float thrust_lat = tanh(raw_out[1]);
    float turn_cmd   = tanh(raw_out[2]);
    float next_adh   = sigmoid_f(raw_out[3] + logit_f(tri.w));
    float next_con   = tanh(raw_out[4]);
    float next_shear = tanh(raw_out[5]);
    float next_armor = sigmoid_f(raw_out[6] - 0.65f);
    float next_bite  = sigmoid_f(raw_out[7] - 0.65f);
    float next_pol   = sigmoid_f(raw_out[8] + logit_f(tri.y));
    float mw = max(1e-6f, cfg_f[CF_MAX_WEDGE]);
    float bw_n = clamp(tri.z / mw, -0.95f, 0.95f);
    float next_wedge = mw * tanh(raw_out[9] + atanh(bw_n));
    float repro_gate = sigmoid_f(raw_out[10] + 0.5f);
    float bud_rel    = V4_PI * tanh(raw_out[11]);

    float4 next_h = h_cur;
    if (cfg_u[CU_EPI_EN] != 0u) {
        float lr = cfg_f[CF_EPI_RATE];
        float4 h_base = next_h;
        if (cfg_u[CU_GAP_EN] != 0u && nst.z > 1e-6f) {
            float gap_mix = 0.28f * (nst.z / (nst.z + 1.0f));
            float4 h_nbr = hns / nst.z;
            h_base = next_h + gap_mix * (h_nbr - next_h);
        }
        next_h = clamp((1.0f - lr) * h_base + lr * tanh(float4(raw_out[12], raw_out[13], raw_out[14], raw_out[15])), -1.0f, 1.0f);
    }
    float4 next_ce = c_base;
    if (cfg_u[CU_EPI_EN] != 0u) {
        float ae = cfg_f[CF_EPI_MOD];
        float4 dlt;
        dlt.x = float(wptr[off_ereg + 0u])*next_h.x + float(wptr[off_ereg + 1u])*next_h.y + float(wptr[off_ereg + 2u])*next_h.z + float(wptr[off_ereg + 3u])*next_h.w;
        dlt.y = float(wptr[off_ereg + 4u])*next_h.x + float(wptr[off_ereg + 5u])*next_h.y + float(wptr[off_ereg + 6u])*next_h.z + float(wptr[off_ereg + 7u])*next_h.w;
        dlt.z = float(wptr[off_ereg + 8u])*next_h.x + float(wptr[off_ereg + 9u])*next_h.y + float(wptr[off_ereg + 10u])*next_h.z + float(wptr[off_ereg + 11u])*next_h.w;
        dlt.w = float(wptr[off_ereg + 12u])*next_h.x + float(wptr[off_ereg + 13u])*next_h.y + float(wptr[off_ereg + 14u])*next_h.z + float(wptr[off_ereg + 15u])*next_h.w;
        next_ce = normalize4_f(c_base + ae * dlt, c_base);
    }

    // 5. Energy settlement
    float e_rem = max(0.0f, ei - gap_out - pred_out) + u_gain + gap_in + pred_in;
    float sen_mult = 1.0f;
    if (cfg_f[CF_SEN_SCALE] > 0.0f) {
        float r = age_s / cfg_f[CF_SEN_SCALE];
        sen_mult = 1.0f + min(cfg_f[CF_SEN_MAX], r * r);
    }
    float seal_mult = 0.12f + 0.88f * exp(-1.15f * nst.z);
    float maint = dt * (cfg_f[CF_BASAL] * seal_mult * sen_mult + cfg_f[CF_ARMOR_MAINT]*next_armor*next_armor + cfg_f[CF_BITE_MAINT]*next_bite*next_bite)
                + cfg_f[CF_NEURAL_COST] * float(params_n);
    e_rem = max(0.0f, e_rem - maint);

    float new_px = xi, new_py = yi, new_vx = k0.z, new_vy = k0.w, new_hd = th_i;
    if (e_rem > 0.0f) {
        float eff_sq = thrust_fwd*thrust_fwd + thrust_lat*thrust_lat + 0.35f*(next_con*next_con + next_shear*next_shear);
        float wreq = cfg_f[CF_WORK_COST] * eff_sq * dt;
        float afford = 1.0f;
        if (wreq > 0.0f) {
            if (wreq > e_rem) { afford = sqrt(max(0.0f, e_rem / wreq)); e_rem = 0.0f; }
            else e_rem -= wreq;
        }
        float drag = max(0.0f, cfg_f[CF_DRAG]);
        float dec = (drag > 0.0f) ? exp(-drag * dt) : 1.0f;
        float fcoef = (drag > 1e-6f) ? ((1.0f - dec) / drag) : dt;
        float ax = afford * cfg_f[CF_MAX_ACC] * (thrust_fwd * px_i + cfg_f[CF_LAT_RATIO] * thrust_lat * perp_x);
        float ay = afford * cfg_f[CF_MAX_ACC] * (thrust_fwd * py_i + cfg_f[CF_LAT_RATIO] * thrust_lat * perp_y);
        float vxp = dec * k0.z + fcoef * (ax + p1_0.x);
        float vyp = dec * k0.w + fcoef * (ay + p1_0.y);
        float spd = length(float2(vxp, vyp));
        if (spd > cfg_f[CF_MAX_SPD] && spd > 0.0f) { float s = cfg_f[CF_MAX_SPD] / spd; vxp *= s; vyp *= s; }
        float dth_p = clamp(cfg_f[CF_PCP_TORQUE] * p1_0.z * dt, -0.25f, 0.25f);
        float dth_a = afford * cfg_f[CF_TURN_LIM] * turn_cmd * dt;
        new_hd = rem_euclid(th_i + dth_p + dth_a, V4_TAU);

        float cx = rem_euclid(xi + vxp * dt, ww);
        float cy = rem_euclid(yi + vyp * dt, wh);
        if (barrier[cell_of(cx, cy, gx, gy, inv_cw, inv_ch)] < 0.5f) {
            new_px = cx; new_py = cy; new_vx = vxp; new_vy = vyp;
        } else {
            if (barrier[cell_of(cx, yi, gx, gy, inv_cw, inv_ch)] < 0.5f) { new_px = cx; new_vx = vxp; }
            else new_vx = -vxp * cfg_f[CF_WALL_REST];
            if (barrier[cell_of(new_px, cy, gx, gy, inv_cw, inv_ch)] < 0.5f) { new_py = cy; new_vy = vyp; }
            else new_vy = -vyp * cfg_f[CF_WALL_REST];
        }
    }

    if (e_rem > 0.0f && cfg_u[CU_MORPH_EN] != 0u && cfg_f[CF_MORPH_SEC] > 0.0f) {
        float hs[2] = { next_h.x, next_h.y };
        for (int ch = 0; ch < 2; ++ch) {
            if (e_rem <= 0.0f) break;
            if (hs[ch] > 0.25f) {
                float mreq = ((hs[ch] - 0.25f) / 0.75f) * cfg_f[CF_MORPH_SEC] * dt;
                float creq = mreq * cfg_f[CF_MORPH_COST];
                if (creq > 0.0f) {
                    float paid = min(e_rem, creq);
                    e_rem -= paid;
                    local_sig_flow += paid;
                    deposit_morph_cic(acc_field, barrier, ch, gx, gy, inv_cw, inv_ch, new_px, new_py, mreq * (paid / creq));
                } else {
                    deposit_morph_cic(acc_field, barrier, ch, gx, gy, inv_cw, inv_ch, new_px, new_py, mreq);
                }
            }
        }
    }

    // 5d. Hippo-YAP oriented mitosis
    ulong cur_tick = ulong(cfg_u[CU_TICK_LO]) | (ulong(cfg_u[CU_TICK_HI]) << 32);
    ulong seed = ulong(cfg_u[CU_SEED_LO]) | (ulong(cfg_u[CU_SEED_HI]) << 32);
    ulong next_cd = ulong(m1.x) | (ulong(m1.w) << 32);
    float hippo = clamp(1.0f - p1_0.w / cfg_f[CF_HIPPO_LIM], 0.0f, 1.0f);
    if (e_rem > 0.0f && cur_tick >= next_cd && e_rem >= cfg_f[CF_MIN_PAR_ATT] && hippo > 0.0f && repro_gate > 0.0f) {
        float rate = cfg_f[CF_REPRO_RATE] * repro_gate * hippo;
        float p_birth = 1.0f - exp(-rate * dt);
        PhiloxBlock bw = msl_philox4x64_10(seed, STREAM_BIRTH, idi, cur_tick, LANE_TOPO_0, 0UL);
        if (msl_unit(bw.w[0]) < p_birth) {
            float avail = e_rem - cfg_f[CF_BIRTH_E];
            float child_e = avail * 0.48f;
            float par_after = avail - child_e;
            if (avail > 0.0f && child_e >= cfg_f[CF_MIN_CHILD_E] && par_after >= cfg_f[CF_MIN_PAR_AFTER]) {
                int fidx = try_pop_slot(&queues[Q_FREE_TOP]);
                if (fidx < 0) {
                    atomic_fetch_add_explicit(&queues[Q_REFUSED], 1u, memory_order_relaxed);
                } else {
                    uint out_c = atomic_fetch_add_explicit(&queues[Q_NEXT_CNT], 1u, memory_order_relaxed);
                    if (out_c >= cfg_u[CU_MAX_POP]) {
                        atomic_fetch_sub_explicit(&queues[Q_NEXT_CNT], 1u, memory_order_relaxed);
                        uint dpos = atomic_fetch_add_explicit(&queues[Q_DEAD_CNT], 1u, memory_order_relaxed);
                        dead_slots[dpos] = free_slots[fidx];
                        atomic_fetch_add_explicit(&queues[Q_REFUSED], 1u, memory_order_relaxed);
                    } else {
                        uint cgslot = free_slots[fidx];
                        ulong child_id = alloc_next_id(&queues[Q_NEXT_ID_LO], &queues[Q_NEXT_ID_HI]);
                        e_rem = par_after;
                        next_cd = cur_tick + ulong(cfg_u[CU_COOLDOWN_T]);

                        float4 ch_base = c_base, ch_tr = tri, ch_kick = ekick;
                        device half* cwptr = weights_slab + ulong(cgslot) * ulong(params_n);

                        if (cfg_u[CU_VARIANT] == 2u) {
                            PhiloxBlock t0 = msl_philox4x64_10(seed, STREAM_FOUNDERS, child_id, 1UL, LANE_AFF_2, 0UL);
                            PhiloxBlock t1 = msl_philox4x64_10(seed, STREAM_FOUNDERS, child_id, 2UL, LANE_AFF_2, 0UL);
                            PhiloxBlock t2 = msl_philox4x64_10(seed, STREAM_FOUNDERS, child_id, 3UL, LANE_AFF_2, 0UL);
                            ch_base = normalize4_f(float4(msl_unit(t0.w[0])*2.0f-1.0f, msl_unit(t0.w[1])*2.0f-1.0f, msl_unit(t0.w[2])*2.0f-1.0f, msl_unit(t0.w[3])*2.0f-1.0f), float4(1,0,0,0));
                            ch_tr = float4(msl_unit(t1.w[0])*0.35f, 0.04f+msl_unit(t1.w[1])*0.88f, (msl_unit(t1.w[2])*2.0f-1.0f)*0.55f*mw, clamp(cfg_f[CF_BASE_ADH_INIT]+(msl_unit(t1.w[3])*2.0f-1.0f)*0.15f, 0.05f, 0.95f));
                            ch_kick = float4((msl_unit(t2.w[0])*2.0f-1.0f)*0.25f, (msl_unit(t2.w[1])*2.0f-1.0f)*0.25f, (msl_unit(t2.w[2])*2.0f-1.0f)*0.25f, (msl_unit(t2.w[3])*2.0f-1.0f)*0.25f);
                            float sw1 = 0.9f / sqrt(float(V4_INPUT_LEN));
                            float sw2 = 0.9f / sqrt(float(H));
                            uint p = 0u; ulong dr = 0UL;
                            while (p < params_n) {
                                PhiloxBlock bl = msl_philox4x64_10(seed, STREAM_FOUNDERS, child_id, 10UL, LANE_WEIGHT_0, dr++);
                                for (int k = 0; k < 4 && p < params_n; ++k, ++p) {
                                    float u = msl_unit(bl.w[k])*2.0f - 1.0f;
                                    float val = (p < off_b1) ? u*sw1 : (p < off_w2) ? 0.0f : (p < off_b2) ? u*sw2 : (p < off_ereg) ? 0.0f : u*0.45f;
                                    cwptr[p] = half(val);
                                }
                            }
                        } else {
                            if (cfg_f[CF_MUT_T_STD] > 0.0f) {
                                PhiloxBlock t0 = msl_philox4x64_10(seed, STREAM_MUTATION, idi, cur_tick, LANE_AFF_3, 0UL);
                                PhiloxBlock t1 = msl_philox4x64_10(seed, STREAM_MUTATION, idi, cur_tick, LANE_AFF_3, 1UL);
                                PhiloxBlock t2 = msl_philox4x64_10(seed, STREAM_MUTATION, idi, cur_tick, LANE_AFF_3, 2UL);
                                float ts = cfg_f[CF_MUT_T_STD];
                                ch_base = normalize4_f(ch_base + float4(msl_tri_noise(t0.w[0]), msl_tri_noise(t0.w[1]), msl_tri_noise(t0.w[2]), msl_tri_noise(t0.w[3]))*(ts*0.08f), c_base);
                                ch_tr.x = clamp(ch_tr.x + msl_tri_noise(t1.w[0])*ts*0.35f, 0.0f, 1.0f);
                                ch_tr.y = clamp(ch_tr.y + msl_tri_noise(t1.w[1])*ts*0.45f, 0.05f, 0.95f);
                                ch_tr.z = clamp(ch_tr.z + msl_tri_noise(t1.w[2])*ts*0.25f, -mw, mw);
                                ch_tr.w = clamp(ch_tr.w + msl_tri_noise(t1.w[3])*ts*0.45f, 0.05f, 0.95f);
                                ch_kick = clamp(ch_kick + float4(msl_tri_noise(t2.w[0]), msl_tri_noise(t2.w[1]), msl_tri_noise(t2.w[2]), msl_tri_noise(t2.w[3]))*(ts*0.5f), -1.0f, 1.0f);
                            }
                            if (cfg_u[CU_VARIANT] != 3u && cfg_f[CF_MUT_W_STD] > 0.0f && (cfg_f[CF_MUT_W_PROB] > 0.0f || cfg_f[CF_MUT_EREG_PROB] > 0.0f)) {
                                uint p = 0u; ulong dr = 0UL;
                                while (p < params_n) {
                                    PhiloxBlock bl = msl_philox4x64_10(seed, STREAM_MUTATION, idi, cur_tick, LANE_WEIGHT_1, dr++);
                                    for (int pair = 0; pair < 2 && p < params_n; ++pair, ++p) {
                                        float prob = (p >= off_ereg) ? cfg_f[CF_MUT_EREG_PROB] : cfg_f[CF_MUT_W_PROB];
                                        half hv = wptr[p];
                                        if (msl_unit(bl.w[pair * 2]) < prob) {
                                            hv = half(clamp(float(hv) + msl_tri_noise(bl.w[pair * 2 + 1]) * cfg_f[CF_MUT_W_STD], -16.0f, 16.0f));
                                        }
                                        cwptr[p] = hv;
                                    }
                                }
                            } else {
                                for (uint p = 0u; p < params_n; ++p) cwptr[p] = wptr[p];
                            }
                        }

                        float bud_ang = (cfg_u[CU_ORI_BUD] != 0u) ? (new_hd + bud_rel) : (msl_unit(bw.w[1]) * V4_TAU);
                        float r_bud = cfg_f[CF_BUD_OFF] * d0;
                        float cpx = rem_euclid(new_px + r_bud * cos(bud_ang), ww);
                        float cpy = rem_euclid(new_py + r_bud * sin(bud_ang), wh);
                        if (barrier[cell_of(cpx, cpy, gx, gy, inv_cw, inv_ch)] >= 0.5f) { cpx = new_px; cpy = new_py; }

                        float4 ch_h = (cfg_u[CU_EPI_EN] != 0u) ? clamp(next_h + cfg_f[CF_ASYM_KICK] * ch_kick, -1.0f, 1.0f) : next_h;
                        float4 ch_ce = ch_base;
                        if (cfg_u[CU_EPI_EN] != 0u) {
                            float ae = cfg_f[CF_EPI_MOD];
                            float4 dlt;
                            dlt.x = float(cwptr[off_ereg+0u])*ch_h.x + float(cwptr[off_ereg+1u])*ch_h.y + float(cwptr[off_ereg+2u])*ch_h.z + float(cwptr[off_ereg+3u])*ch_h.w;
                            dlt.y = float(cwptr[off_ereg+4u])*ch_h.x + float(cwptr[off_ereg+5u])*ch_h.y + float(cwptr[off_ereg+6u])*ch_h.z + float(cwptr[off_ereg+7u])*ch_h.w;
                            dlt.z = float(cwptr[off_ereg+8u])*ch_h.x + float(cwptr[off_ereg+9u])*ch_h.y + float(cwptr[off_ereg+10u])*ch_h.z + float(cwptr[off_ereg+11u])*ch_h.w;
                            dlt.w = float(cwptr[off_ereg+12u])*ch_h.x + float(cwptr[off_ereg+13u])*ch_h.y + float(cwptr[off_ereg+14u])*ch_h.z + float(cwptr[off_ereg+15u])*ch_h.w;
                            ch_ce = normalize4_f(ch_base + ae * dlt, ch_base);
                        }

                        uint bc = out_c * 10u;
                        org_nxt[bc + 0u] = float4(cpx, cpy, new_vx, new_vy);
                        org_nxt[bc + 1u] = float4(new_hd, child_e, child_e, p1_0.w);
                        org_nxt[bc + 2u] = ch_h;
                        org_nxt[bc + 3u] = ch_ce;
                        org_nxt[bc + 4u] = ch_base;
                        org_nxt[bc + 5u] = ch_kick;
                        org_nxt[bc + 6u] = ch_tr;
                        org_nxt[bc + 7u] = float4(ch_tr.w, 0.0f, 0.0f, next_armor);
                        org_nxt[bc + 8u] = float4(next_bite, ch_tr.y, ch_tr.z, p1_0.w);
                        meta_nxt[out_c * 2u + 0u] = uint4(uint(child_id & 0xffffffffUL), uint(child_id >> 32), m0.z, 0u);
                        meta_nxt[out_c * 2u + 1u] = uint4(uint(next_cd & 0xffffffffUL), cgslot, m1.z, uint(next_cd >> 32));
                        atomic_fetch_add_explicit(&queues[Q_BIRTHS], 1u, memory_order_relaxed);
                    }
                }
            }
        }
    }

    if (e_rem <= 1e-12f) {
        atomic_fetch_add_explicit(&queues[Q_DEATHS], 1u, memory_order_relaxed);
        if (e_rem > 0.0f) {
            deposit_conserved_cic(acc_field, barrier, gx, gy, inv_cw, inv_ch, new_px, new_py, e_rem * cfg_f[CF_CORPSE_REC], next_ce);
        }
        uint dpos = atomic_fetch_add_explicit(&queues[Q_DEAD_CNT], 1u, memory_order_relaxed);
        dead_slots[dpos] = gslot_i;
    } else {
        uint out_i = atomic_fetch_add_explicit(&queues[Q_NEXT_CNT], 1u, memory_order_relaxed);
        if (out_i < cfg_u[CU_MAX_POP]) {
            uint bo = out_i * 10u;
            org_nxt[bo + 0u] = float4(new_px, new_py, new_vx, new_vy);
            org_nxt[bo + 1u] = float4(new_hd, e_rem, ei, p1_0.w);
            org_nxt[bo + 2u] = next_h;
            org_nxt[bo + 3u] = next_ce;
            org_nxt[bo + 4u] = c_base;
            org_nxt[bo + 5u] = ekick;
            org_nxt[bo + 6u] = tri;
            org_nxt[bo + 7u] = float4(next_adh, next_con, next_shear, next_armor);
            org_nxt[bo + 8u] = float4(next_bite, next_pol, next_wedge, p1_0.w);
            meta_nxt[out_i * 2u + 0u] = uint4(m0.x, m0.y, m0.z, m0.w + 1u);
            meta_nxt[out_i * 2u + 1u] = uint4(uint(next_cd & 0xffffffffUL), gslot_i, m1.z, uint(next_cd >> 32));
        } else {
            atomic_fetch_sub_explicit(&queues[Q_NEXT_CNT], 1u, memory_order_relaxed);
            uint dpos = atomic_fetch_add_explicit(&queues[Q_DEAD_CNT], 1u, memory_order_relaxed);
            dead_slots[dpos] = gslot_i;
        }
    }
    } // end if (i < n_orgs)

    // Threadgroup reduction eliminates 256x global CAS contention on telemetry accumulators
    tg_gap[lid] = local_gap_flow;
    tg_pred[lid] = local_pred_flow;
    tg_sig[lid] = local_sig_flow;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint s = tg_size >> 1u; s > 0u; s >>= 1u) {
        if (lid < s) {
            tg_gap[lid] += tg_gap[lid + s];
            tg_pred[lid] += tg_pred[lid + s];
            tg_sig[lid] += tg_sig[lid + s];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (lid == 0u) {
        if (tg_gap[0] > 0.0f) atomic_add_f32(&queues[Q_GAP_FLOW], tg_gap[0]);
        if (tg_pred[0] > 0.0f) atomic_add_f32(&queues[Q_PRED_FLOW], tg_pred[0]);
        if (tg_sig[0] > 0.0f) atomic_add_f32(&queues[Q_SIG_FLOW], tg_sig[0]);
    }
}

kernel void v4_reclaim_dead_slots(
    constant uint* cfg_u [[buffer(0)]],
    const device uint* dead_slots [[buffer(1)]],
    device uint* free_slots [[buffer(2)]],
    device atomic_uint* queues [[buffer(3)]],
    uint tid [[thread_position_in_grid]]
) {
    uint dc = atomic_load_explicit(&queues[Q_DEAD_CNT], memory_order_relaxed);
    if (tid >= dc) return;
    uint pos = atomic_fetch_add_explicit(&queues[Q_FREE_TOP], 1u, memory_order_relaxed);
    if (pos < cfg_u[CU_MAX_POP]) {
        free_slots[pos] = dead_slots[tid];
    } else {
        atomic_fetch_sub_explicit(&queues[Q_FREE_TOP], 1u, memory_order_relaxed);
    }
}

kernel void v4_fold_field_deposits(
    constant uint* cfg_u [[buffer(0)]],
    const device uint* acc_field [[buffer(1)]],
    device float* field_next [[buffer(2)]],
    uint c [[thread_position_in_grid]]
) {
    uint n_cells = cfg_u[CU_GX] * cfg_u[CU_GY];
    if (c >= n_cells) return;
    for (uint p = 0u; p < 7u; ++p) {
        field_next[p * n_cells + c] += as_type<float>(acc_field[p * n_cells + c]);
    }
}

// spec_u: [p_start, p_count, clamp_mode (0=none, 1=first_only, 2=all), 0]
// spec_f: [rx, ry, keep_scale, 0]
kernel void v4_diffuse_planes_step(
    constant uint* cfg_u [[buffer(0)]],
    constant uint* spec_u [[buffer(1)]],
    constant float* spec_f [[buffer(2)]],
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
    uint clamp_mode = spec_u[2];
    if (barrier[c] >= 0.5f) {
        for (uint k = 0u; k < p_count; ++k) {
            dst_field[(p_start + k) * uint(n) + c] = 0.0f;
        }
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
        float val = (wc*src_field[off + c] + wl*src_field[off + uint(cl)] + wr*src_field[off + uint(cr)]
                   + wd*src_field[off + uint(cd)] + wu*src_field[off + uint(cu)]) * keep;
        bool do_clamp = (clamp_mode == 2u) || (clamp_mode == 1u && k == 0u);
        if (do_clamp && val < 0.0f) val = 0.0f;
        dst_field[off + c] = val;
    }
}

kernel void v4_copy_planes(
    constant uint* cfg_u [[buffer(0)]],
    constant uint* spec_u [[buffer(1)]],
    const device float* src_field [[buffer(2)]],
    device float* dst_field [[buffer(3)]],
    uint c [[thread_position_in_grid]]
) {
    uint n = cfg_u[CU_GX] * cfg_u[CU_GY];
    if (c >= n) return;
    uint p_start = spec_u[0];
    uint p_count = spec_u[1];
    for (uint k = 0u; k < p_count; ++k) {
        uint off = (p_start + k) * n + c;
        dst_field[off] = src_field[off];
    }
}

kernel void v4_field_cone_guard(
    constant uint* cfg_u [[buffer(0)]],
    device float* field [[buffer(1)]],
    uint c [[thread_position_in_grid]]
) {
    uint n_cells = cfg_u[CU_GX] * cfg_u[CU_GY];
    if (c >= n_cells) return;
    float e = field[c];
    if (e <= 0.0f) {
        field[c] = 0.0f;
        for (uint k = 0u; k < 4u; ++k) field[(1u + k) * n_cells + c] = 0.0f;
        return;
    }
    float4 m = float4(field[n_cells+c], field[2u*n_cells+c], field[3u*n_cells+c], field[4u*n_cells+c]);
    float norm = length(m);
    if (norm > e && norm > 0.0f) {
        float s = (e * (1.0f - 1e-5f)) / norm;
        field[1u*n_cells+c] *= s;
        field[2u*n_cells+c] *= s;
        field[3u*n_cells+c] *= s;
        field[4u*n_cells+c] *= s;
    }
}

kernel void v4_bloom_weight_sums(
    constant uint* cfg_u [[buffer(0)]],
    constant float* cfg_f [[buffer(1)]],
    const device float4* blooms [[buffer(2)]], // 2 float4s per bloom: (ox, oy, vx, vy), (dir0..3)
    const device float* barrier [[buffer(3)]],
    const device uint* cell_density_u [[buffer(4)]],
    device float* w_sums [[buffer(5)]],
    uint bi [[threadgroup_position_in_grid]],
    uint ltid [[thread_position_in_threadgroup]]
) {
    uint nb = cfg_u[CU_N_BLOOMS];
    if (bi >= nb) return;
    threadgroup float sh[256];
    ulong cur_tick = ulong(cfg_u[CU_TICK_LO]) | (ulong(cfg_u[CU_TICK_HI]) << 32);
    float t_sim = float(cur_tick) * cfg_f[CF_DT];
    int gx = int(cfg_u[CU_GX]), gy = int(cfg_u[CU_GY]);
    int n_cells = gx * gy;
    float ww = cfg_f[CF_WORLD_W], wh = cfg_f[CF_WORLD_H];
    float cw = ww / float(gx), ch = wh / float(gy);
    float sigma = max(cw, cfg_f[CF_BLOOM_RAD]);
    float inv_2s2 = 1.0f / (2.0f * sigma * sigma);
    float cut2 = (3.2f * sigma) * (3.2f * sigma);
    float shade_k = max(0.0f, cfg_f[CF_CANOPY]);
    float4 b0 = blooms[bi * 2u + 0u];
    float bx = rem_euclid(b0.x + t_sim * b0.z, ww);
    float by = rem_euclid(b0.y + t_sim * b0.w, wh);

    float acc = 0.0f;
    for (int c = int(ltid); c < n_cells; c += 256) {
        if (barrier[c] >= 0.5f) continue;
        float wx = (float(c % gx) + 0.5f) * cw;
        float wy = (float(c / gx) + 0.5f) * ch;
        float dx = wrap_delta(wx - bx, ww);
        float dy = wrap_delta(wy - by, wh);
        float r2 = dx*dx + dy*dy;
        if (r2 <= cut2) {
            float dens = as_type<float>(cell_density_u[c]);
            acc += exp(-r2 * inv_2s2) / (1.0f + shade_k * dens);
        }
    }
    sh[ltid] = acc;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint s = 128u; s > 0u; s >>= 1u) {
        if (ltid < s) sh[ltid] += sh[ltid + s];
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (ltid == 0u) w_sums[bi] = sh[0];
}

kernel void v4_bloom_inject(
    constant uint* cfg_u [[buffer(0)]],
    constant float* cfg_f [[buffer(1)]],
    const device float4* blooms [[buffer(2)]],
    const device float* w_sums [[buffer(3)]],
    const device uint* cell_density_u [[buffer(4)]],
    device float* field [[buffer(5)]],
    uint c [[thread_position_in_grid]]
) {
    int gx = int(cfg_u[CU_GX]), gy = int(cfg_u[CU_GY]);
    int n_cells = gx * gy;
    int open_cells = int(cfg_u[CU_OPEN_CELLS]);
    if (int(c) >= n_cells || open_cells <= 0) return;
    if (field[PLANE_BARRIER * n_cells + c] >= 0.5f) return;

    ulong cur_tick = ulong(cfg_u[CU_TICK_LO]) | (ulong(cfg_u[CU_TICK_HI]) << 32);
    float t_sim = float(cur_tick) * cfg_f[CF_DT];
    float ww = cfg_f[CF_WORLD_W], wh = cfg_f[CF_WORLD_H];
    float cw = ww / float(gx), ch = wh / float(gy);
    float total_budget = cfg_f[CF_AMB_POWER] * (float(open_cells) * cw * ch) * cfg_f[CF_DT];
    float purity = clamp(cfg_f[CF_AMB_PURITY], 0.0f, 1.0f);
    float dens = as_type<float>(cell_density_u[c]);
    float shd = 1.0f / (1.0f + max(0.0f, cfg_f[CF_CANOPY]) * dens);

    uint nb = cfg_u[CU_N_BLOOMS];
    float bg_frac = (nb > 0u) ? clamp(cfg_f[CF_BLOOM_BG], 0.0f, 1.0f) : 1.0f;
    float add_e = 0.0f;
    float4 add_m = float4(0.0f);
    if (bg_frac > 0.0f) add_e += (total_budget * bg_frac / float(open_cells)) * shd;

    if (nb > 0u && bg_frac < 1.0f) {
        float wx = (float(int(c) % gx) + 0.5f) * cw;
        float wy = (float(int(c) / gx) + 0.5f) * ch;
        float sigma = max(cw, cfg_f[CF_BLOOM_RAD]);
        float inv_2s2 = 1.0f / (2.0f * sigma * sigma);
        float cut2 = (3.2f * sigma) * (3.2f * sigma);
        float per_bloom = (total_budget * (1.0f - bg_frac)) / float(nb);
        for (uint bi = 0u; bi < nb; ++bi) {
            float ws = w_sums[bi];
            if (ws <= 1e-18f) continue;
            float4 b0 = blooms[bi * 2u + 0u];
            float4 b1 = blooms[bi * 2u + 1u];
            float bx = rem_euclid(b0.x + t_sim * b0.z, ww);
            float by = rem_euclid(b0.y + t_sim * b0.w, wh);
            float dx = wrap_delta(wx - bx, ww);
            float dy = wrap_delta(wy - by, wh);
            float r2 = dx*dx + dy*dy;
            if (r2 <= cut2) {
                float de = (per_bloom / ws) * exp(-r2 * inv_2s2) * shd;
                add_e += de;
                add_m += (de * purity) * b1;
            }
        }
    }
    if (add_e > 0.0f) {
        field[c] += add_e;
        field[1 * n_cells + c] += add_m.x;
        field[2 * n_cells + c] += add_m.y;
        field[3 * n_cells + c] += add_m.z;
        field[4 * n_cells + c] += add_m.w;
    }
}
