#include <metal_stdlib>
using namespace metal;

// FrankenLife Version 6 (`field-ecology-v6` "Continuum Protoplasm")
// Apple Silicon Metal 3.0 Kernels — 1:1 mirror of CPU scalar oracle `flife-engine::v6_world`.

constant int V6_PLANES        = 12;
constant int V6_CHEM          = 8;
constant int V6_REC_LEN       = 8;
constant int V6_VISION_PLANES = 11; // E_amb, E_org, M[0..8], density
constant int V6_INPUT_LEN     = 40;
constant int V6_RAW_OUT_LEN   = 28;
constant int V6_MAX_BIN_CELLS = 64;

constant int PLANE_E_AMB = 0;
constant int PLANE_E_ORG = 1;
constant int PLANE_CHEM0 = 2;
constant int PLANE_UX    = 10;
constant int PLANE_UY    = 11;

constant float V6_TAU = 6.283185307179586f;
constant float V6_PI  = 3.141592653589793f;

// Frozen Stream & Lane codes matching Rust `flife_core::rng`
constant ulong STREAM_FOUNDERS = 0x666f756e64657273UL;
constant ulong STREAM_MUTATION = 0x6d75746174696f6eUL;
constant ulong STREAM_BIRTH    = 0x6269727468696e67UL;

constant ulong LANE_WEIGHT_0  = (2UL  << 48) | 0UL;
constant ulong LANE_WEIGHT_1  = (2UL  << 48) | 1UL;
constant ulong LANE_AFF_2     = (5UL  << 48) | 2UL;
constant ulong LANE_AFF_3     = (5UL  << 48) | 3UL;
constant ulong LANE_ATTEMPT_0 = (10UL << 48) | 0UL;

// cfg_u indices (32 uints)
constant int CU_N_ORGS       = 0;
constant int CU_MAX_POP      = 1;
constant int CU_GX           = 2;
constant int CU_GY           = 3;
constant int CU_BX           = 4;
constant int CU_BY           = 5;
constant int CU_HIDDEN       = 6;
constant int CU_PARAMS       = 7;
constant int CU_VARIANT      = 8;  // 0=full, 1=chem_only, 2=fresh_offspring, 3=fixed_controller
constant int CU_ADH_EN       = 9;
constant int CU_FLUID_EN     = 10;
constant int CU_CHEM_EN      = 11;
constant int CU_FAR_VIS_EN   = 12;
constant int CU_PRED_EN      = 13;
constant int CU_RES_MODE     = 14; // 0=broad-plumes, 1=sunlight, 2=uniform-sparse
constant int CU_PLUME_CNT    = 15;
constant int CU_CLAMP_Y      = 16;
constant int CU_OPEN_CELLS   = 17;
constant int CU_SEED_LO      = 18;
constant int CU_SEED_HI      = 19;
constant int CU_TICK_LO      = 20;
constant int CU_TICK_HI      = 21;
constant int CU_COOLDOWN_T   = 22;
constant int CU_L1_W         = 23;
constant int CU_L1_H         = 24;
constant int CU_L2_W         = 25;
constant int CU_L2_H         = 26;

// cfg_f indices (64 floats)
constant int CF_WORLD_W       = 0;
constant int CF_WORLD_H       = 1;
constant int CF_DT            = 2;
constant int CF_R0            = 3;
constant int CF_R_MIN         = 4;
constant int CF_R_MAX         = 5;
constant int CF_R_GROW_BLEND  = 6;  // 1 - exp(-radius_growth_rate * dt)
constant int CF_STRUCT_BASE   = 7;
constant int CF_K_REP         = 8;
constant int CF_ADH_MULT      = 9;
constant int CF_K_KIN         = 10;
constant int CF_K_HET         = 11;
constant int CF_G_VISC        = 12;
constant int CF_ATP_COND      = 13;
constant int CF_MAX_TX_FRAC   = 14;
constant int CF_H_DIFF        = 15;
constant int CF_H_RATE        = 16;
constant int CF_ALPHA_EPI     = 17;
constant int CF_ASYM_KICK     = 18;
constant int CF_FLUID_ADV     = 19;
constant int CF_FLUID_COUP    = 20;
constant int CF_DRAG_KEEP     = 21; // exp(-drag_rate * dt)
constant int CF_MAX_ACC       = 22;
constant int CF_MAX_SPD       = 23;
constant int CF_TURN_LIM      = 24;
constant int CF_WORK_COST     = 25;
constant int CF_GRAVITY       = 26;
constant int CF_CHEM_FORCE    = 27;
constant int CF_CHEM_TOX_RATE = 28;
constant int CF_CHEM_TOX_TH   = 29;
constant int CF_META_SHED     = 30;
constant int CF_EMIT_E_RATE   = 31;
constant int CF_EMIT_SIG_PERE = 32;
constant int CF_KEEP_AMB      = 33;
constant int CF_KEEP_ORG      = 34;
constant int CF_KEEP_CHEM     = 35;
constant int CF_KEEP_U        = 36;
constant int CF_POWER_AREA    = 37;
constant int CF_PLUME_RAD     = 38;
constant int CF_PLUME_SPD     = 39;
constant int CF_BG_FRAC       = 40;
constant int CF_CANOPY        = 41;
constant int CF_UPTAKE_CAP    = 42;
constant int CF_ORG_UP_MULT   = 43;
constant int CF_BASAL_RATE    = 44;
constant int CF_INT_BASAL     = 45;
constant int CF_BITE_RATE     = 46;
constant int CF_MHC_THRESH    = 47;
constant int CF_PRED_EFF      = 48;
constant int CF_ARMOR_RED     = 49;
constant int CF_ARMOR_MAINT   = 50;
constant int CF_BITE_MAINT    = 51;
constant int CF_SEN_SCALE     = 52;
constant int CF_SEN_MAX       = 53;
constant int CF_MUT_SOM_P     = 54;
constant int CF_MUT_GERM_P    = 55;
constant int CF_MUT_W_STD     = 56;
constant int CF_MUT_MACRO_P   = 57;
constant int CF_MUT_T_STD     = 58;
constant int CF_BIRTH_E       = 59;
constant int CF_REPRO_RATE    = 60;
constant int CF_MIN_PAR_ATT   = 61;
constant int CF_MIN_CHILD_E   = 62;
constant int CF_MIN_PAR_AFTER = 63;
constant int CF_MIN_CHILD_F   = 64;
constant int CF_MAX_CHILD_F   = 65;

// Queue / stats atomic uints (16 uints)
constant int Q_FREE_TOP   = 0;
constant int Q_DEAD_CNT   = 1;
constant int Q_NEXT_CNT   = 2;
constant int Q_NEXT_ID_LO = 3;
constant int Q_NEXT_ID_HI = 4;
constant int Q_BIRTHS     = 5;
constant int Q_SOM_BIRTHS = 6;
constant int Q_DEATHS     = 7;
constant int Q_REFUSED    = 8;
constant int Q_RES_WSUM   = 9;  // f32 bits
constant int Q_VASC_FLOW  = 10; // f32 bits
constant int Q_PRED_FLOW  = 11; // f32 bits
constant int Q_SEC_FLOW   = 12; // f32 bits

// Per-organism compact SoA buffer strides:
// org_f32: 13 float4s (52 floats) per organism
//   0: (pos.x, pos.y, vel.x, vel.y)
//   1: (heading, radius, energy, struct_energy)
//   2: (last_de, last_armor, last_bite, base_radius_gene)
//   3: h[0..4]
//   4: h[4..8]
//   5: c_eff[0..4]
//   6: c_eff[4..8]
//   7: c_base[0..4]
//   8: c_base[4..8]
//   9: affinity[0..4]
//  10: affinity[4..8]
//  11: epi_kick[0..4]
//  12: epi_kick[4..8]
//
// org_meta: 3 uint4s (12 uints) per organism
//   0: (id_lo, id_hi, lin_lo, lin_hi)
//   1: (generation, age_ticks, cooldown_ticks, gslot)
//   2: (last_contacts, 0, 0, 0)
//
// p1_f32: 19 float4s (76 floats) per organism
//   0: (thrust_fwd, thrust_lat, torque, target_radius_frac)
//   1: (adhesion_kin, adhesion_hetero, armor_level, bite_effort)
//   2: (emit_rate, repro_gate, divide_angle, child_share_frac)
//   3: emit_chem_delta[0..4]
//   4: emit_chem_delta[4..8]
//   5: h_next[0..4]
//   6: h_next[4..8]
//   7: c_eff_next[0..4]
//   8: c_eff_next[4..8]
//   9: l0_chem[0..4]
//  10: l0_chem[4..8]
//  11: l0_chem_gx[0..4]
//  12: l0_chem_gx[4..8]
//  13: l0_chem_gy[0..4]
//  14: l0_chem_gy[4..8]
//  15: (fluid_u.x, fluid_u.y, req_amb, req_org)
//  16: fp_weights[0..4]
//  17: (fx, fy, vasc_out_dem, pred_out_dem)
//  18: (vasc_scale, pred_scale, pre_tick_energy, 0.0)
//  19: (visc_vx, visc_vy, visc_w, 0.0)
//
// p1_u32: 2 uint4s (8 uints) per organism
//   0: fp_cells[0..4]
//   1: (contacts_total, 0, 0, 0)

constant int ORG_F4 = 13;
constant int META_U4 = 3;
constant int P1_F4 = 20;
constant int P1_U4 = 2;
constant uint V6_NO_CELL = 0xFFFFFFFFu;
constant uint V6_MAX_BIN_WALK = 512u;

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

static inline float2 msl_box_muller(ulong w0, ulong w1) {
    float a = clamp(msl_unit(w0), 1e-7f, 1.0f - 1e-7f);
    float r = sqrt(-2.0f * log(a));
    float th = V6_TAU * msl_unit(w1);
    return float2(r * cos(th), r * sin(th));
}

static inline float rem_euclid(float x, float m) {
    float r = fmod(x, m);
    return (r < 0.0f) ? (r + m) : r;
}

static inline float wrap_angle(float a) {
    float x = rem_euclid(a + V6_PI, V6_TAU) - V6_PI;
    if (x < -V6_PI) x += V6_TAU;
    return x;
}

static inline float2 min_image(float2 p0, float2 p1, float ww, float wh, bool clamp_y) {
    float dx = p1.x - p0.x;
    if (dx > 0.5f * ww) dx -= ww;
    else if (dx < -0.5f * ww) dx += ww;
    float dy = p1.y - p0.y;
    if (!clamp_y) {
        if (dy > 0.5f * wh) dy -= wh;
        else if (dy < -0.5f * wh) dy += wh;
    }
    return float2(dx, dy);
}

static inline float sigmoid_f(float x) {
    return 1.0f / (1.0f + exp(-clamp(x, -16.0f, 16.0f)));
}

static inline float dot8(float4 a0, float4 a1, float4 b0, float4 b1) {
    return dot(a0, b0) + dot(a1, b1);
}

static inline void normalize8(thread float4& v0, thread float4& v1) {
    float n2 = dot(v0, v0) + dot(v1, v1);
    if (n2 > 1e-12f && isfinite(n2)) {
        float inv = rsqrt(n2);
        v0 *= inv;
        v1 *= inv;
    } else {
        v0 = float4(1.0f, 0.0f, 0.0f, 0.0f);
        v1 = float4(0.0f);
    }
}

static inline void cic_footprint(
    float wx, float wy, float ww, float wh, int gx, int gy, bool clamp_y,
    device const uint* barrier,
    thread uint4& cells_out, thread float4& weights_out
) {
    float ux = wx * (float(gx) / ww) - 0.5f;
    float uy = wy * (float(gy) / wh) - 0.5f;
    int ix0_i = int(floor(ux));
    int iy0_i = int(floor(uy));
    float fx = clamp(ux - float(ix0_i), 0.0f, 1.0f);
    float fy = clamp(uy - float(iy0_i), 0.0f, 1.0f);
    int ix0 = ((ix0_i % gx) + gx) % gx;
    int ix1 = (ix0 + 1) % gx;
    int iy0, iy1;
    if (clamp_y) {
        iy0 = clamp(iy0_i, 0, gy - 1);
        iy1 = clamp(iy0_i + 1, 0, gy - 1);
    } else {
        iy0 = ((iy0_i % gy) + gy) % gy;
        iy1 = (iy0 + 1) % gy;
    }
    uint i00 = uint(iy0 * gx + ix0);
    uint i10 = uint(iy0 * gx + ix1);
    uint i01 = uint(iy1 * gx + ix0);
    uint i11 = uint(iy1 * gx + ix1);
    cells_out = uint4(i00, i10, i01, i11);

    float w00 = (barrier[i00] == 0u) ? ((1.0f - fx) * (1.0f - fy)) : 0.0f;
    float w10 = (barrier[i10] == 0u) ? (fx * (1.0f - fy)) : 0.0f;
    float w01 = (barrier[i01] == 0u) ? ((1.0f - fx) * fy) : 0.0f;
    float w11 = (barrier[i11] == 0u) ? (fx * fy) : 0.0f;
    float sum = w00 + w10 + w01 + w11;
    if (sum <= 1e-8f) {
        weights_out = float4(0.0f);
    } else {
        float inv = 1.0f / sum;
        weights_out = float4(w00 * inv, w10 * inv, w01 * inv, w11 * inv);
    }
}

static inline float3 sample_plane_val_grad(
    device const float* plane, int lw, int lh, float wx, float wy, float ww, float wh, bool clamp_y
) {
    float sx = float(lw) / ww;
    float sy = float(lh) / wh;
    float ux = wx * sx - 0.5f;
    float uy = wy * sy - 0.5f;
    int ix0_i = int(floor(ux));
    int iy0_i = int(floor(uy));
    float fx = clamp(ux - float(ix0_i), 0.0f, 1.0f);
    float fy = clamp(uy - float(iy0_i), 0.0f, 1.0f);
    int ix0 = ((ix0_i % lw) + lw) % lw;
    int ix1 = (ix0 + 1) % lw;
    int iy0, iy1;
    if (clamp_y) {
        iy0 = clamp(iy0_i, 0, lh - 1);
        iy1 = clamp(iy0_i + 1, 0, lh - 1);
    } else {
        iy0 = ((iy0_i % lh) + lh) % lh;
        iy1 = (iy0 + 1) % lh;
    }
    float v00 = plane[iy0 * lw + ix0];
    float v10 = plane[iy0 * lw + ix1];
    float v01 = plane[iy1 * lw + ix0];
    float v11 = plane[iy1 * lw + ix1];
    float val = (1.0f - fx) * (1.0f - fy) * v00
              + fx * (1.0f - fy) * v10
              + (1.0f - fx) * fy * v01
              + fx * fy * v11;
    float gx = ((1.0f - fy) * (v10 - v00) + fy * (v11 - v01)) * sx;
    float gy = ((1.0f - fx) * (v01 - v00) + fx * (v11 - v10)) * sy;
    return float3(val, gx, gy);
}

// =========================================================================
// Kernel 0: Zero per-tick accumulators, spatial bin counts & scratch queues
// =========================================================================
kernel void v6_zero_tick_buffers(
    device const uint* cfg_u      [[buffer(0)]],
    device uint* bin_head         [[buffer(1)]],
    device uint* density_buf      [[buffer(2)]],
    device uint* dem_amb          [[buffer(3)]],
    device uint* dem_org          [[buffer(4)]],
    device uint* acc_e_org        [[buffer(5)]],
    device uint* acc_chem         [[buffer(6)]],
    device uint* acc_u            [[buffer(7)]],
    device uint* queues           [[buffer(8)]],
    uint tid [[thread_position_in_grid]]
) {
    uint cells = cfg_u[CU_GX] * cfg_u[CU_GY];
    uint n_bins = cfg_u[CU_BX] * cfg_u[CU_BY];
    if (tid < n_bins) bin_head[tid] = V6_NO_CELL;
    if (tid < cells) {
        density_buf[tid] = 0u;
        dem_amb[tid] = 0u;
        dem_org[tid] = 0u;
        acc_e_org[tid] = 0u;
    }
    if (tid < 8u * cells) acc_chem[tid] = 0u;
    if (tid < 2u * cells) acc_u[tid] = 0u;
    if (tid == 0u) {
        queues[Q_DEAD_CNT] = 0u;
        queues[Q_NEXT_CNT] = 0u;
        queues[Q_RES_WSUM] = 0u;
    }
}

// =========================================================================
// Kernel 1: Build overflow-proof lock-free spatial linked list & density
// =========================================================================
kernel void v6_density_and_bins(
    device const uint* cfg_u      [[buffer(0)]],
    device const float* cfg_f     [[buffer(1)]],
    device const float4* org_cur  [[buffer(2)]],
    device const uint* barrier    [[buffer(3)]],
    device atomic_uint* bin_head  [[buffer(4)]],
    device uint* bin_next         [[buffer(5)]],
    device atomic_uint* dens_buf  [[buffer(6)]],
    uint i [[thread_position_in_grid]]
) {
    uint n_orgs = cfg_u[CU_N_ORGS];
    if (i >= n_orgs) return;

    float4 pv = org_cur[i * ORG_F4 + 0];
    float4 hres = org_cur[i * ORG_F4 + 1];
    float ww = cfg_f[CF_WORLD_W];
    float wh = cfg_f[CF_WORLD_H];
    int gx = int(cfg_u[CU_GX]);
    int gy = int(cfg_u[CU_GY]);
    int bx = int(cfg_u[CU_BX]);
    int by = int(cfg_u[CU_BY]);
    bool clamp_y = (cfg_u[CU_CLAMP_Y] != 0u);

    int ix = ((int(floor((pv.x / ww) * float(bx))) % bx) + bx) % bx;
    int cy_raw = int(floor((pv.y / wh) * float(by)));
    int iy = clamp_y ? clamp(cy_raw, 0, by - 1) : (((cy_raw % by) + by) % by);
    uint b = uint(iy * bx + ix);
    uint prev = atomic_exchange_explicit(&bin_head[b], i, memory_order_relaxed);
    bin_next[i] = prev;

    float r0 = cfg_f[CF_R0];
    float area_w = (hres.y / r0) * (hres.y / r0);
    uint4 fp_c;
    float4 fp_w;
    cic_footprint(pv.x, pv.y, ww, wh, gx, gy, clamp_y, barrier, fp_c, fp_w);
    if (fp_w.x > 0.0f) atomic_add_f32(&dens_buf[fp_c.x], area_w * fp_w.x);
    if (fp_w.y > 0.0f) atomic_add_f32(&dens_buf[fp_c.y], area_w * fp_w.y);
    if (fp_w.z > 0.0f) atomic_add_f32(&dens_buf[fp_c.z], area_w * fp_w.z);
    if (fp_w.w > 0.0f) atomic_add_f32(&dens_buf[fp_c.w], area_w * fp_w.w);
}

// =========================================================================
// Kernel 2: Exact zero-atomic flux-conservative upwind advection (planes 0..10)
// =========================================================================
kernel void v6_field_advect(
    device const uint* cfg_u      [[buffer(0)]],
    device const float* cfg_f     [[buffer(1)]],
    device const float* f_in      [[buffer(2)]],
    device const uint* barrier    [[buffer(3)]],
    device float* f_out           [[buffer(4)]],
    uint idx [[thread_position_in_grid]]
) {
    int gx = int(cfg_u[CU_GX]);
    int gy = int(cfg_u[CU_GY]);
    uint n = uint(gx * gy);
    if (idx >= n) return;

    // Copy fluid velocity planes (10, 11) untouched
    f_out[uint(PLANE_UX) * n + idx] = f_in[uint(PLANE_UX) * n + idx];
    f_out[uint(PLANE_UY) * n + idx] = f_in[uint(PLANE_UY) * n + idx];

    if (barrier[idx] != 0u) {
        for (uint p = 0u; p < 10u; ++p) f_out[p * n + idx] = 0.0f;
        return;
    }

    float adv_scale = (cfg_u[CU_FLUID_EN] != 0u) ? cfg_f[CF_FLUID_ADV] : 0.0f;
    if (adv_scale <= 0.0f) {
        for (uint p = 0u; p < 10u; ++p) f_out[p * n + idx] = f_in[p * n + idx];
        return;
    }

    int x = int(idx) % gx;
    int y = int(idx) / gx;
    bool clamp_y = (cfg_u[CU_CLAMP_Y] != 0u);
    int xl = (x + gx - 1) % gx;
    int xr = (x + 1) % gx;
    int yu = clamp_y ? max(y - 1, 0) : ((y + gy - 1) % gy);
    int yd = clamp_y ? min(y + 1, gy - 1) : ((y + 1) % gy);

    uint il = uint(y * gx + xl);
    uint ir = uint(y * gx + xr);
    uint iu = uint(yu * gx + x);
    uint id = uint(yd * gx + x);

    float dt = cfg_f[CF_DT];
    float inv_dx = float(gx) / cfg_f[CF_WORLD_W];
    float inv_dy = float(gy) / cfg_f[CF_WORLD_H];
    const float max_cfl = 0.20f;

    uint ux_off = uint(PLANE_UX) * n;
    uint uy_off = uint(PLANE_UY) * n;
    float ux_c = f_in[ux_off + idx];
    float uy_c = f_in[uy_off + idx];

    float cfl_r = (barrier[ir] == 0u)
        ? clamp(0.5f * (ux_c + f_in[ux_off + ir]) * adv_scale * dt * inv_dx, -max_cfl, max_cfl)
        : 0.0f;
    float cfl_l = (barrier[il] == 0u)
        ? clamp(0.5f * (f_in[ux_off + il] + ux_c) * adv_scale * dt * inv_dx, -max_cfl, max_cfl)
        : 0.0f;
    float cfl_d = ((!clamp_y || y + 1 < gy) && barrier[id] == 0u)
        ? clamp(0.5f * (uy_c + f_in[uy_off + id]) * adv_scale * dt * inv_dy, -max_cfl, max_cfl)
        : 0.0f;
    float cfl_u = ((!clamp_y || y > 0) && barrier[iu] == 0u)
        ? clamp(0.5f * (f_in[uy_off + iu] + uy_c) * adv_scale * dt * inv_dy, -max_cfl, max_cfl)
        : 0.0f;

    for (uint p = 0u; p < 10u; ++p) {
        uint base = p * n;
        float vc = f_in[base + idx];
        float fl_r = (cfl_r > 0.0f ? vc : f_in[base + ir]) * cfl_r;
        float fl_l = (cfl_l > 0.0f ? f_in[base + il] : vc) * cfl_l;
        float fl_d = (cfl_d > 0.0f ? vc : f_in[base + id]) * cfl_d;
        float fl_u = (cfl_u > 0.0f ? f_in[base + iu] : vc) * cfl_u;
        float vn = vc + fl_l - fl_r + fl_u - fl_d;
        if (p < 2u && vn < 0.0f) vn = 0.0f;
        f_out[base + idx] = vn;
    }
}

// =========================================================================
// Kernel 3: Positive 5-point Neumann diffusion over plane range [p0, p0 + pcnt)
// =========================================================================
kernel void v6_field_diffuse(
    device const uint* cfg_u      [[buffer(0)]],
    device const uint* spec_u     [[buffer(1)]], // [p0, pcnt]
    device const float* spec_f    [[buffer(2)]], // [alpha]
    device const float* f_in      [[buffer(3)]],
    device const uint* barrier    [[buffer(4)]],
    device float* f_out           [[buffer(5)]],
    uint idx [[thread_position_in_grid]]
) {
    int gx = int(cfg_u[CU_GX]);
    int gy = int(cfg_u[CU_GY]);
    uint n = uint(gx * gy);
    if (idx >= n) return;

    uint p0 = spec_u[0];
    uint pcnt = spec_u[1];
    float alpha = spec_f[0];

    if (barrier[idx] != 0u) {
        for (uint k = 0u; k < pcnt; ++k) f_out[(p0 + k) * n + idx] = 0.0f;
        return;
    }

    int x = int(idx) % gx;
    int y = int(idx) / gx;
    bool clamp_y = (cfg_u[CU_CLAMP_Y] != 0u);
    int xl = (x + gx - 1) % gx;
    int xr = (x + 1) % gx;
    int yu = clamp_y ? max(y - 1, 0) : ((y + gy - 1) % gy);
    int yd = clamp_y ? min(y + 1, gy - 1) : ((y + 1) % gy);

    uint il = uint(y * gx + xl);
    uint ir = uint(y * gx + xr);
    uint iu = uint(yu * gx + x);
    uint id = uint(yd * gx + x);
    bool ol = (barrier[il] == 0u);
    bool or_ = (barrier[ir] == 0u);
    bool ou = (barrier[iu] == 0u);
    bool od = (barrier[id] == 0u);

    for (uint k = 0u; k < pcnt; ++k) {
        uint base = (p0 + k) * n;
        float c = f_in[base + idx];
        float vl = ol ? f_in[base + il] : c;
        float vr = or_ ? f_in[base + ir] : c;
        float vu = ou ? f_in[base + iu] : c;
        float vd = od ? f_in[base + id] : c;
        f_out[base + idx] = c + alpha * (vl + vr + vu + vd - 4.0f * c);
    }
}

kernel void v6_copy_planes(
    device const uint* cfg_u      [[buffer(0)]],
    device const uint* spec_u     [[buffer(1)]], // [p0, pcnt]
    device const float* f_in      [[buffer(2)]],
    device float* f_out           [[buffer(3)]],
    uint idx [[thread_position_in_grid]]
) {
    uint n = cfg_u[CU_GX] * cfg_u[CU_GY];
    if (idx >= n) return;
    uint p0 = spec_u[0];
    uint pcnt = spec_u[1];
    for (uint k = 0u; k < pcnt; ++k) {
        uint base = (p0 + k) * n;
        f_out[base + idx] = f_in[base + idx];
    }
}

// =========================================================================
// Kernel 4a: Exponential decay + source weights (broad-plumes & uniform-sparse)
// =========================================================================
kernel void v6_field_decay_and_weights(
    device const uint* cfg_u      [[buffer(0)]],
    device const float* cfg_f     [[buffer(1)]],
    device float* field           [[buffer(2)]],
    device const uint* barrier    [[buffer(3)]],
    device float* res_weights     [[buffer(4)]],
    device atomic_uint* queues    [[buffer(5)]],
    uint idx [[thread_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]
) {
    int gx = int(cfg_u[CU_GX]);
    int gy = int(cfg_u[CU_GY]);
    uint n = uint(gx * gy);
    float w_local = 0.0f;

    if (idx < n) {
        if (barrier[idx] != 0u) {
            for (uint p = 0u; p < uint(V6_PLANES); ++p) field[p * n + idx] = 0.0f;
            res_weights[idx] = 0.0f;
        } else {
            field[idx] = max(field[idx] * cfg_f[CF_KEEP_AMB], 0.0f);
            field[n + idx] = max(field[n + idx] * cfg_f[CF_KEEP_ORG], 0.0f);
            float kc = (cfg_u[CU_CHEM_EN] != 0u) ? cfg_f[CF_KEEP_CHEM] : 0.0f;
            for (uint c = 0u; c < uint(V6_CHEM); ++c) {
                uint p = (uint(PLANE_CHEM0) + c) * n + idx;
                field[p] = clamp(field[p] * kc, -64.0f, 64.0f);
            }
            float ku = (cfg_u[CU_FLUID_EN] != 0u) ? cfg_f[CF_KEEP_U] : 0.0f;
            field[uint(PLANE_UX) * n + idx] = clamp(field[uint(PLANE_UX) * n + idx] * ku, -20.0f, 20.0f);
            field[uint(PLANE_UY) * n + idx] = clamp(field[uint(PLANE_UY) * n + idx] * ku, -20.0f, 20.0f);

            uint rmode = cfg_u[CU_RES_MODE];
            if (rmode == 2u) {
                w_local = 1.0f;
                res_weights[idx] = 1.0f;
            } else if (rmode == 0u) {
                // broad-plumes (exact match to CPU `inject_ambient_sources`)
                ulong tick = ulong(cfg_u[CU_TICK_LO]) | (ulong(cfg_u[CU_TICK_HI]) << 32);
                float t = float(tick) * cfg_f[CF_DT];
                float ww = cfg_f[CF_WORLD_W];
                float wh = cfg_f[CF_WORLD_H];
                bool clamp_y = (cfg_u[CU_CLAMP_Y] != 0u);
                float wx = (float(int(idx) % gx) + 0.5f) * (ww / float(gx));
                float wy = (float(int(idx) / gx) + 0.5f) * (wh / float(gy));
                float bg = clamp(cfg_f[CF_BG_FRAC], 0.0f, 1.0f);
                uint cnt = max(cfg_u[CU_PLUME_CNT], 1u);
                float pr = cfg_f[CF_PLUME_RAD];
                float inv_2s2 = 1.0f / max(2.0f * pr * pr, 1.0f);
                float pspd = cfg_f[CF_PLUME_SPD];
                float psum = 0.0f;
                for (uint k = 0u; k < cnt; ++k) {
                    float kf = float(k);
                    float ang0 = kf * 2.399963229728653f;
                    float vx = cos(ang0 + 0.37f) * pspd;
                    float vy = sin(ang0 + 0.37f) * pspd;
                    float cx0 = fract((kf + 0.5f) * 0.61803398875f) * ww;
                    float cy0 = fract((kf + 0.5f) * 0.38196601125f + 0.17f) * wh;
                    float cx = rem_euclid(cx0 + vx * t, ww);
                    float cy = rem_euclid(cy0 + vy * t, wh);
                    float pulse = 0.65f + 0.35f * sin(t * 0.035f + kf * 1.13f);
                    float ddx = wx - cx;
                    if (ddx > 0.5f * ww) ddx -= ww;
                    else if (ddx < -0.5f * ww) ddx += ww;
                    float ddy = wy - cy;
                    if (!clamp_y) {
                        if (ddy > 0.5f * wh) ddy -= wh;
                        else if (ddy < -0.5f * wh) ddy += wh;
                    }
                    psum += pulse * exp(-(ddx * ddx + ddy * ddy) * inv_2s2);
                }
                w_local = bg + (1.0f - bg) * psum;
                res_weights[idx] = w_local;
            }
        }
    }

    if (cfg_u[CU_RES_MODE] != 1u) {
        float sg_sum = simd_sum(w_local);
        if (lane == 0u && sg_sum > 0.0f) {
            atomic_add_f32(&queues[Q_RES_WSUM], sg_sum);
        }
    }
}

// =========================================================================
// Kernel 4b: Column-swept Beer-Lambert sunlight canopy weights (rmode == 1)
// =========================================================================
kernel void v6_sunlight_weights(
    device const uint* cfg_u      [[buffer(0)]],
    device const float* cfg_f     [[buffer(1)]],
    device const uint* barrier    [[buffer(2)]],
    device const float* dens_buf  [[buffer(3)]],
    device float* res_weights     [[buffer(4)]],
    device atomic_uint* queues    [[buffer(5)]],
    uint x [[thread_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]
) {
    int gx = int(cfg_u[CU_GX]);
    int gy = int(cfg_u[CU_GY]);
    float col_sum = 0.0f;
    if (int(x) < gx) {
        float shade = max(cfg_f[CF_CANOPY], 0.0f);
        float dy = cfg_f[CF_WORLD_H] / float(gy);
        float opt = 0.0f;
        for (int y = 0; y < gy; ++y) {
            uint i = uint(y * gx + int(x));
            if (barrier[i] != 0u) {
                res_weights[i] = 0.0f;
                continue;
            }
            float depth_norm = (float(y) + 0.5f) / float(gy);
            float atten = exp(-2.2f * depth_norm - shade * opt);
            float val = 0.04f + 0.96f * atten;
            res_weights[i] = val;
            col_sum += val;
            opt += min(dens_buf[i], 8.0f) * dy * 0.12f;
        }
    }
    float sg_sum = simd_sum(col_sum);
    if (lane == 0u && sg_sum > 0.0f) {
        atomic_add_f32(&queues[Q_RES_WSUM], sg_sum);
    }
}

// =========================================================================
// Kernel 4c: Exact C.17 normalized ambient power injection
// =========================================================================
kernel void v6_field_inject(
    device const uint* cfg_u      [[buffer(0)]],
    device const float* cfg_f     [[buffer(1)]],
    device const uint* barrier    [[buffer(2)]],
    device const float* res_w     [[buffer(3)]],
    device const uint* queues     [[buffer(4)]],
    device float* field           [[buffer(5)]],
    uint idx [[thread_position_in_grid]]
) {
    uint gx = cfg_u[CU_GX];
    uint gy = cfg_u[CU_GY];
    uint n = gx * gy;
    if (idx >= n || barrier[idx] != 0u) return;

    float power_area = cfg_f[CF_POWER_AREA];
    if (power_area <= 0.0f) return;
    float w_sum = as_type<float>(queues[Q_RES_WSUM]);
    if (w_sum <= 1e-12f) return;

    float cell_area = (cfg_f[CF_WORLD_W] / float(gx)) * (cfg_f[CF_WORLD_H] / float(gy));
    float target_total = power_area * (float(cfg_u[CU_OPEN_CELLS]) * cell_area) * cfg_f[CF_DT];
    field[idx] += res_w[idx] * (target_total / w_sum);
}

// =========================================================================
// Kernel 5: 3-level vision pyramid (`L0 + density -> L1 -> L2`)
// =========================================================================
kernel void v6_pyr_l1(
    device const uint* cfg_u      [[buffer(0)]],
    device const float* field     [[buffer(1)]],
    device const float* dens_buf  [[buffer(2)]],
    device float* mip_l1          [[buffer(3)]],
    uint tid [[thread_position_in_grid]]
) {
    uint w0 = cfg_u[CU_GX];
    uint h0 = cfg_u[CU_GY];
    uint n0 = w0 * h0;
    uint w1 = cfg_u[CU_L1_W];
    uint h1 = cfg_u[CU_L1_H];
    uint n1 = w1 * h1;
    uint total = uint(V6_VISION_PLANES) * n1;
    if (tid >= total) return;

    uint p = tid / n1;
    uint cell = tid % n1;
    uint x1 = cell % w1;
    uint y1 = cell / w1;
    uint x0a = min(x1 * 2u, w0 - 1u);
    uint x0b = min(x1 * 2u + 1u, w0 - 1u);
    uint y0a = min(y1 * 2u, h0 - 1u);
    uint y0b = min(y1 * 2u + 1u, h0 - 1u);

    if (p < 10u) {
        uint base = p * n0;
        mip_l1[tid] = 0.25f * (
            field[base + y0a * w0 + x0a] +
            field[base + y0a * w0 + x0b] +
            field[base + y0b * w0 + x0a] +
            field[base + y0b * w0 + x0b]
        );
    } else {
        mip_l1[tid] = 0.25f * (
            min(dens_buf[y0a * w0 + x0a], 8.0f) +
            min(dens_buf[y0a * w0 + x0b], 8.0f) +
            min(dens_buf[y0b * w0 + x0a], 8.0f) +
            min(dens_buf[y0b * w0 + x0b], 8.0f)
        );
    }
}

kernel void v6_pyr_l2(
    device const uint* cfg_u      [[buffer(0)]],
    device const float* mip_l1    [[buffer(1)]],
    device float* mip_l2          [[buffer(2)]],
    uint tid [[thread_position_in_grid]]
) {
    uint w1 = cfg_u[CU_L1_W];
    uint h1 = cfg_u[CU_L1_H];
    uint n1 = w1 * h1;
    uint w2 = cfg_u[CU_L2_W];
    uint h2 = cfg_u[CU_L2_H];
    uint n2 = w2 * h2;
    uint total = uint(V6_VISION_PLANES) * n2;
    if (tid >= total) return;

    uint p = tid / n2;
    uint cell = tid % n2;
    uint x2 = cell % w2;
    uint y2 = cell / w2;
    uint x1a = min(x2 * 2u, w1 - 1u);
    uint x1b = min(x2 * 2u + 1u, w1 - 1u);
    uint y1a = min(y2 * 2u, h1 - 1u);
    uint y1b = min(y2 * 2u + 1u, h1 - 1u);

    uint base = p * n1;
    mip_l2[tid] = 0.25f * (
        mip_l1[base + y1a * w1 + x1a] +
        mip_l1[base + y1a * w1 + x1b] +
        mip_l1[base + y1b * w1 + x1a] +
        mip_l1[base + y1b * w1 + x1b]
    );
}

// =========================================================================
// Kernel 6: Phase 1 — Neighbor scan + Vision + 40->H->28 F16 Brain + Uptake Demand
// =========================================================================
kernel void v6_phase1_sense_infer(
    device const uint* cfg_u        [[buffer(0)]],
    device const float* cfg_f       [[buffer(1)]],
    device const float4* org_cur    [[buffer(2)]],
    device const uint4* meta_cur    [[buffer(3)]],
    device const float* field       [[buffer(4)]],
    device const float* mip_l1      [[buffer(5)]],
    device const float* mip_l2      [[buffer(6)]],
    device const uint* barrier      [[buffer(7)]],
    device const uint* bin_head     [[buffer(8)]],
    device const uint* bin_next     [[buffer(9)]],
    device const half* weights_slab [[buffer(10)]],
    device float4* p1_f32           [[buffer(11)]],
    device uint4* p1_u32            [[buffer(12)]],
    device atomic_uint* dem_amb     [[buffer(13)]],
    device atomic_uint* dem_org     [[buffer(14)]],
    uint i [[thread_position_in_grid]]
) {
    uint n_orgs = cfg_u[CU_N_ORGS];
    if (i >= n_orgs) return;

    uint ob = i * uint(ORG_F4);
    float4 pv = org_cur[ob + 0];
    float4 hres = org_cur[ob + 1];
    float4 misc = org_cur[ob + 2];
    float4 h0 = org_cur[ob + 3];
    float4 h1 = org_cur[ob + 4];
    float4 cb0 = org_cur[ob + 7];
    float4 cb1 = org_cur[ob + 8];
    float4 aff0 = org_cur[ob + 9];
    float4 aff1 = org_cur[ob + 10];
    uint4 m1 = meta_cur[i * uint(META_U4) + 1];

    float ww = cfg_f[CF_WORLD_W];
    float wh = cfg_f[CF_WORLD_H];
    int gx = int(cfg_u[CU_GX]);
    int gy = int(cfg_u[CU_GY]);
    uint n0 = uint(gx * gy);
    int bx = int(cfg_u[CU_BX]);
    int by = int(cfg_u[CU_BY]);
    bool clamp_y = (cfg_u[CU_CLAMP_Y] != 0u);
    float adh_mult = cfg_f[CF_ADH_MULT];

    int ix0 = ((int(floor((pv.x / ww) * float(bx))) % bx) + bx) % bx;
    int cy_raw = int(floor((pv.y / wh) * float(by)));
    int iy0 = clamp_y ? clamp(cy_raw, 0, by - 1) : (((cy_raw % by) + by) % by);

    uint kin_cnt = 0u;
    uint nonkin_cnt = 0u;
    float2 kin_g = float2(0.0f);
    float2 nonkin_g = float2(0.0f);
    float4 h_sum0 = float4(0.0f);
    float4 h_sum1 = float4(0.0f);

    for (int dy_b = -1; dy_b <= 1; ++dy_b) {
        int ny = iy0 + dy_b;
        if (clamp_y) {
            if (ny < 0 || ny >= by) continue;
        } else {
            ny = (ny + by) % by;
        }
        for (int dx_b = -1; dx_b <= 1; ++dx_b) {
            int nx = (ix0 + dx_b + bx) % bx;
            uint b = uint(ny * bx + nx);
            uint walk = 0u;
            for (uint j = bin_head[b]; j != V6_NO_CELL && walk < V6_MAX_BIN_WALK; j = bin_next[j], ++walk) {
                if (j == i) continue;
                uint jb = j * uint(ORG_F4);
                float4 pvj = org_cur[jb + 0];
                float rj = org_cur[jb + 1].y;
                float2 dxy = min_image(pv.xy, pvj.xy, ww, wh, clamp_y);
                float max_r = (hres.y + rj) * adh_mult;
                float d2 = dot(dxy, dxy);
                if (d2 < max_r * max_r && d2 > 1e-12f) {
                    float inv_d = rsqrt(d2);
                    float q_mhc = dot8(cb0, cb1, org_cur[jb + 7], org_cur[jb + 8]);
                    if (q_mhc > 0.25f) {
                        kin_cnt += 1u;
                        kin_g += dxy * inv_d;
                        h_sum0 += org_cur[jb + 3];
                        h_sum1 += org_cur[jb + 4];
                    } else {
                        nonkin_cnt += 1u;
                        nonkin_g += dxy * inv_d;
                    }
                }
            }
        }
    }

    float4 h_nb0 = h0;
    float4 h_nb1 = h1;
    if (kin_cnt > 0u) {
        float inv_k = 1.0f / float(kin_cnt);
        h_nb0 = h_sum0 * inv_k;
        h_nb1 = h_sum1 * inv_k;
    }

    // Multi-scale vision sampling (L0, L1, L2)
    float l0_ea = sample_plane_val_grad(field, gx, gy, pv.x, pv.y, ww, wh, clamp_y).x;
    float l0_eo = sample_plane_val_grad(field + n0, gx, gy, pv.x, pv.y, ww, wh, clamp_y).x;

    float l0c[8], l0gx[8], l0gy[8];
    for (int c = 0; c < 8; ++c) {
        float3 s = sample_plane_val_grad(field + uint(PLANE_CHEM0 + c) * n0, gx, gy, pv.x, pv.y, ww, wh, clamp_y);
        l0c[c] = s.x; l0gx[c] = s.y; l0gy[c] = s.z;
    }
    float4 l0_c0 = float4(l0c[0], l0c[1], l0c[2], l0c[3]);
    float4 l0_c1 = float4(l0c[4], l0c[5], l0c[6], l0c[7]);
    float4 l0_gx0 = float4(l0gx[0], l0gx[1], l0gx[2], l0gx[3]);
    float4 l0_gx1 = float4(l0gx[4], l0gx[5], l0gx[6], l0gx[7]);
    float4 l0_gy0 = float4(l0gy[0], l0gy[1], l0gy[2], l0gy[3]);
    float4 l0_gy1 = float4(l0gy[4], l0gy[5], l0gy[6], l0gy[7]);

    float2 fluid_u = float2(
        sample_plane_val_grad(field + uint(PLANE_UX) * n0, gx, gy, pv.x, pv.y, ww, wh, clamp_y).x,
        sample_plane_val_grad(field + uint(PLANE_UY) * n0, gx, gy, pv.x, pv.y, ww, wh, clamp_y).x
    );

    float2 l1_eg = float2(0.0f), l1_cg = float2(0.0f);
    float l2_ea = 0.0f, l2_eo = 0.0f, l2_cc = 0.0f;
    float2 l2_eg = float2(0.0f), l2_cg = float2(0.0f), l2_dg = float2(0.0f);
    if (cfg_u[CU_FAR_VIS_EN] != 0u) {
        int w1 = int(cfg_u[CU_L1_W]);
        int h1_g = int(cfg_u[CU_L1_H]);
        uint n1 = uint(w1 * h1_g);
        float3 s1a = sample_plane_val_grad(mip_l1, w1, h1_g, pv.x, pv.y, ww, wh, clamp_y);
        float3 s1o = sample_plane_val_grad(mip_l1 + n1, w1, h1_g, pv.x, pv.y, ww, wh, clamp_y);
        l1_eg = s1a.yz + s1o.yz;
        float aff_arr[8] = { aff0.x, aff0.y, aff0.z, aff0.w, aff1.x, aff1.y, aff1.z, aff1.w };
        for (int c = 0; c < 8; ++c) {
            float3 sc = sample_plane_val_grad(mip_l1 + uint(2 + c) * n1, w1, h1_g, pv.x, pv.y, ww, wh, clamp_y);
            l1_cg += aff_arr[c] * sc.yz;
        }

        int w2 = int(cfg_u[CU_L2_W]);
        int h2_g = int(cfg_u[CU_L2_H]);
        uint n2 = uint(w2 * h2_g);
        float3 s2a = sample_plane_val_grad(mip_l2, w2, h2_g, pv.x, pv.y, ww, wh, clamp_y);
        float3 s2o = sample_plane_val_grad(mip_l2 + n2, w2, h2_g, pv.x, pv.y, ww, wh, clamp_y);
        l2_ea = s2a.x; l2_eo = s2o.x; l2_eg = s2a.yz + s2o.yz;
        for (int c = 0; c < 8; ++c) {
            float3 sc = sample_plane_val_grad(mip_l2 + uint(2 + c) * n2, w2, h2_g, pv.x, pv.y, ww, wh, clamp_y);
            l2_cc += aff_arr[c] * sc.x;
            l2_cg += aff_arr[c] * sc.yz;
        }
        l2_dg = sample_plane_val_grad(mip_l2 + 10u * n2, w2, h2_g, pv.x, pv.y, ww, wh, clamp_y).yz;
    }

    float ch = cos(hres.x);
    float sh = sin(hres.x);
    float l0_compat = dot8(aff0, aff1, l0_c0, l0_c1);
    float tox_stress = tanh(max(-l0_compat - cfg_f[CF_CHEM_TOX_TH], 0.0f));
    float2 slip = fluid_u - pv.zw;

    float inp[40];
    inp[0]  = tanh(hres.z / 12.0f);
    inp[1]  = (hres.y - cfg_f[CF_R0]) / max(cfg_f[CF_R_MAX] - cfg_f[CF_R_MIN], 1e-6f);
    inp[2]  = tanh(float(m1.y) / 2400.0f);
    inp[3]  = tanh(float(kin_cnt + nonkin_cnt) / 6.0f);
    inp[4]  = (pv.z * ch + pv.w * sh) / cfg_f[CF_MAX_SPD];
    inp[5]  = (-pv.z * sh + pv.w * ch) / cfg_f[CF_MAX_SPD];
    inp[6]  = tanh(misc.x * 4.0f);
    inp[7]  = tox_stress;
    inp[8]  = h0.x; inp[9]  = h0.y; inp[10] = h0.z; inp[11] = h0.w;
    inp[12] = h1.x; inp[13] = h1.y; inp[14] = h1.z; inp[15] = h1.w;
    inp[16] = h_nb0.x; inp[17] = h_nb0.y; inp[18] = h_nb0.z; inp[19] = h_nb0.w;
    inp[20] = tanh((kin_g.x * ch + kin_g.y * sh) * 0.35f);
    inp[21] = tanh((-kin_g.x * sh + kin_g.y * ch) * 0.35f);
    inp[22] = tanh(float(nonkin_cnt) * 0.35f);
    inp[23] = tanh((nonkin_g.x * ch + nonkin_g.y * sh) * 0.35f);
    inp[24] = tanh(l0_ea * 1.5f);
    inp[25] = tanh(l0_eo * 1.5f);
    inp[26] = tanh(l0_compat);
    inp[27] = tanh((slip.x * ch + slip.y * sh) * 0.5f);
    inp[28] = tanh((l1_eg.x * ch + l1_eg.y * sh) * 4.0f);
    inp[29] = tanh((-l1_eg.x * sh + l1_eg.y * ch) * 4.0f);
    inp[30] = tanh((l1_cg.x * ch + l1_cg.y * sh) * 4.0f);
    inp[31] = tanh((-l1_cg.x * sh + l1_cg.y * ch) * 4.0f);
    inp[32] = tanh(l2_ea * 1.5f);
    inp[33] = tanh(l2_eo * 1.5f);
    inp[34] = tanh((l2_eg.x * ch + l2_eg.y * sh) * 8.0f);
    inp[35] = tanh((-l2_eg.x * sh + l2_eg.y * ch) * 8.0f);
    inp[36] = tanh(l2_cc);
    inp[37] = tanh((l2_cg.x * ch + l2_cg.y * sh) * 8.0f);
    inp[38] = tanh((-l2_cg.x * sh + l2_cg.y * ch) * 8.0f);
    inp[39] = tanh((l2_dg.x * ch + l2_dg.y * sh) * 4.0f);

    float raw[28];
    if (cfg_u[CU_VARIANT] == 1u) {
        for (int o = 0; o < 28; ++o) raw[o] = 0.0f;
    } else {
        uint H = cfg_u[CU_HIDDEN];
        uint nparams = cfg_u[CU_PARAMS];
        uint gslot = m1.w;
        device const half* w = weights_slab + ulong(gslot) * ulong(nparams);
        uint off_b1 = uint(V6_INPUT_LEN) * H;
        uint off_w2 = off_b1 + H;
        uint off_b2 = off_w2 + H * uint(V6_RAW_OUT_LEN);

        float hid[64];
        for (uint j = 0u; j < H; ++j) {
            float acc = float(w[off_b1 + j]);
            uint row = j * uint(V6_INPUT_LEN);
            for (uint k = 0u; k < uint(V6_INPUT_LEN); ++k) {
                acc += float(w[row + k]) * inp[k];
            }
            hid[j] = tanh(clamp(acc, -16.0f, 16.0f));
        }
        for (uint o = 0u; o < uint(V6_RAW_OUT_LEN); ++o) {
            float acc = float(w[off_b2 + o]);
            uint row = off_w2 + o * H;
            for (uint j = 0u; j < H; ++j) {
                acc += float(w[row + j]) * hid[j];
            }
            raw[o] = acc;
        }
    }

    float thrust_fwd = tanh(clamp(raw[0], -12.0f, 12.0f));
    float thrust_lat = tanh(clamp(raw[1], -12.0f, 12.0f));
    float torque     = tanh(clamp(raw[2], -12.0f, 12.0f));
    float adh_kin    = sigmoid_f(raw[3] + 0.8f);
    float adh_het    = tanh(clamp(raw[4], -12.0f, 12.0f));
    float r_frac     = sigmoid_f(raw[5] + misc.w);
    float bite_eff   = sigmoid_f(raw[6] - 0.6f);
    float armor_lvl  = sigmoid_f(raw[7] - 0.4f);
    float repro_gate = sigmoid_f(raw[8] + 0.5f);
    float child_sh   = sigmoid_f(raw[9]);
    float div_ang    = tanh(clamp(raw[10], -12.0f, 12.0f)) * V6_PI;
    float emit_rate  = sigmoid_f(raw[11] - 0.5f);

    float4 emd0 = float4(
        tanh(clamp(raw[12], -12.0f, 12.0f)), tanh(clamp(raw[13], -12.0f, 12.0f)),
        tanh(clamp(raw[14], -12.0f, 12.0f)), tanh(clamp(raw[15], -12.0f, 12.0f))
    );
    float4 emd1 = float4(
        tanh(clamp(raw[16], -12.0f, 12.0f)), tanh(clamp(raw[17], -12.0f, 12.0f)),
        tanh(clamp(raw[18], -12.0f, 12.0f)), tanh(clamp(raw[19], -12.0f, 12.0f))
    );
    float4 hd0 = float4(
        tanh(clamp(raw[20], -12.0f, 12.0f)), tanh(clamp(raw[21], -12.0f, 12.0f)),
        tanh(clamp(raw[22], -12.0f, 12.0f)), tanh(clamp(raw[23], -12.0f, 12.0f))
    );
    float4 hd1 = float4(
        tanh(clamp(raw[24], -12.0f, 12.0f)), tanh(clamp(raw[25], -12.0f, 12.0f)),
        tanh(clamp(raw[26], -12.0f, 12.0f)), tanh(clamp(raw[27], -12.0f, 12.0f))
    );

    float h_diff = cfg_f[CF_H_DIFF];
    float h_rate = cfg_f[CF_H_RATE];
    float alpha_epi = cfg_f[CF_ALPHA_EPI];
    float4 hn0 = clamp((1.0f - h_rate) * ((1.0f - h_diff) * h0 + h_diff * h_nb0) + h_rate * hd0, -1.0f, 1.0f);
    float4 hn1 = clamp((1.0f - h_rate) * ((1.0f - h_diff) * h1 + h_diff * h_nb1) + h_rate * hd1, -1.0f, 1.0f);
    float4 ce0 = cb0 + alpha_epi * hn0;
    float4 ce1 = cb1 + alpha_epi * hn1;
    normalize8(ce0, ce1);

    // Phase 2a: Uptake demand & CIC footprint
    uint4 fp_c;
    float4 fp_w;
    cic_footprint(pv.x, pv.y, ww, wh, gx, gy, clamp_y, barrier, fp_c, fp_w);

    float dt = cfg_f[CF_DT];
    float cap_amb = cfg_f[CF_UPTAKE_CAP];
    float r_scale = clamp(hres.y / cfg_f[CF_R0], 0.4f, 3.0f);
    float graze_eff = max((1.0f - 0.55f * armor_lvl) * (1.0f - 0.35f * bite_eff), 0.05f);
    float biofilm_coop = 0.16f + 0.84f * (min(float(kin_cnt), 3.0f) / 3.0f);
    float req_amb = max(cap_amb * dt * graze_eff * r_scale * biofilm_coop, 0.0f);

    float cmag = sqrt(dot(l0_c0, l0_c0) + dot(l0_c1, l0_c1));
    float cross_match = 0.25f;
    if (cmag > 1e-5f) {
        float invm = 1.0f / cmag;
        cross_match = max(dot8(aff0, aff1, l0_c0 * invm, l0_c1 * invm), 0.0f);
    }
    float req_org = max(cap_amb * cfg_f[CF_ORG_UP_MULT] * dt * cross_match * r_scale, 0.0f);

    if (fp_w.x > 0.0f) { atomic_add_f32(&dem_amb[fp_c.x], req_amb * fp_w.x); atomic_add_f32(&dem_org[fp_c.x], req_org * fp_w.x); }
    if (fp_w.y > 0.0f) { atomic_add_f32(&dem_amb[fp_c.y], req_amb * fp_w.y); atomic_add_f32(&dem_org[fp_c.y], req_org * fp_w.y); }
    if (fp_w.z > 0.0f) { atomic_add_f32(&dem_amb[fp_c.z], req_amb * fp_w.z); atomic_add_f32(&dem_org[fp_c.z], req_org * fp_w.z); }
    if (fp_w.w > 0.0f) { atomic_add_f32(&dem_amb[fp_c.w], req_amb * fp_w.w); atomic_add_f32(&dem_org[fp_c.w], req_org * fp_w.w); }

    uint pb = i * uint(P1_F4);
    p1_f32[pb + 0]  = float4(thrust_fwd, thrust_lat, torque, r_frac);
    p1_f32[pb + 1]  = float4(adh_kin, adh_het, armor_lvl, bite_eff);
    p1_f32[pb + 2]  = float4(emit_rate, repro_gate, div_ang, child_sh);
    p1_f32[pb + 3]  = emd0;
    p1_f32[pb + 4]  = emd1;
    p1_f32[pb + 5]  = hn0;
    p1_f32[pb + 6]  = hn1;
    p1_f32[pb + 7]  = ce0;
    p1_f32[pb + 8]  = ce1;
    p1_f32[pb + 9]  = l0_c0;
    p1_f32[pb + 10] = l0_c1;
    p1_f32[pb + 11] = l0_gx0;
    p1_f32[pb + 12] = l0_gx1;
    p1_f32[pb + 13] = l0_gy0;
    p1_f32[pb + 14] = l0_gy1;
    p1_f32[pb + 15] = float4(fluid_u.x, fluid_u.y, req_amb, req_org);
    p1_f32[pb + 16] = fp_w;

    uint ub = i * uint(P1_U4);
    p1_u32[ub + 0] = fp_c;
    p1_u32[ub + 1] = uint4(kin_cnt + nonkin_cnt, kin_cnt, 0u, 0u);
}

// =========================================================================
// Kernel 7: Phase 2 — Proportional E_amb + E_org grant ratios & exact field debit
// =========================================================================
kernel void v6_phase2_uptake_ratios(
    device const uint* cfg_u      [[buffer(0)]],
    device const float* dem_amb   [[buffer(1)]],
    device const float* dem_org   [[buffer(2)]],
    device float* grant_amb       [[buffer(3)]],
    device float* grant_org       [[buffer(4)]],
    device float* field           [[buffer(5)]],
    uint c [[thread_position_in_grid]]
) {
    uint n = cfg_u[CU_GX] * cfg_u[CU_GY];
    if (c >= n) return;

    float da = dem_amb[c];
    float ea = field[c];
    if (da > 1e-12f && ea > 0.0f) {
        float r = min(ea / da, 1.0f);
        grant_amb[c] = r;
        field[c] = max(ea - da * r, 0.0f);
    } else {
        grant_amb[c] = 0.0f;
    }

    float do_ = dem_org[c];
    float eo = field[n + c];
    if (do_ > 1e-12f && eo > 0.0f) {
        float r = min(eo / do_, 1.0f);
        grant_org[c] = r;
        field[n + c] = max(eo - do_ * r, 0.0f);
    } else {
        grant_org[c] = 0.0f;
    }
}

// =========================================================================
// Kernel 8: Phase 2b — Commit updated h/c_eff/contacts & credit uptake energy
// =========================================================================
kernel void v6_phase2b_commit_uptake(
    device const uint* cfg_u      [[buffer(0)]],
    device float4* org_cur        [[buffer(1)]],
    device uint4* meta_cur        [[buffer(2)]],
    device float4* p1_f32         [[buffer(3)]],
    device const uint4* p1_u32    [[buffer(4)]],
    device const float* grant_amb [[buffer(5)]],
    device const float* grant_org [[buffer(6)]],
    uint i [[thread_position_in_grid]]
) {
    if (i >= cfg_u[CU_N_ORGS]) return;
    uint ob = i * uint(ORG_F4);
    uint pb = i * uint(P1_F4);
    uint ub = i * uint(P1_U4);

    float4 hres = org_cur[ob + 1];
    float4 misc = org_cur[ob + 2];
    float4 act1 = p1_f32[pb + 1];
    float4 fl_rq = p1_f32[pb + 15];
    float4 fp_w = p1_f32[pb + 16];
    uint4 fp_c = p1_u32[ub + 0];
    uint contacts = p1_u32[ub + 1].x;

    float pre_e = hres.z;
    float ga = fl_rq.z * (
        fp_w.x * grant_amb[fp_c.x] + fp_w.y * grant_amb[fp_c.y] +
        fp_w.z * grant_amb[fp_c.z] + fp_w.w * grant_amb[fp_c.w]
    );
    float go = fl_rq.w * (
        fp_w.x * grant_org[fp_c.x] + fp_w.y * grant_org[fp_c.y] +
        fp_w.z * grant_org[fp_c.z] + fp_w.w * grant_org[fp_c.w]
    );
    hres.z = pre_e + ga + go;
    misc.y = act1.z; // last_armor
    misc.z = act1.w; // last_bite

    org_cur[ob + 1] = hres;
    org_cur[ob + 2] = misc;
    org_cur[ob + 3] = p1_f32[pb + 5]; // h_next[0..4]
    org_cur[ob + 4] = p1_f32[pb + 6]; // h_next[4..8]
    org_cur[ob + 5] = p1_f32[pb + 7]; // c_eff_next[0..4]
    org_cur[ob + 6] = p1_f32[pb + 8]; // c_eff_next[4..8]
    meta_cur[i * uint(META_U4) + 2].x = contacts;
    p1_f32[pb + 18] = float4(1.0f, 1.0f, pre_e, 0.0f);
}

// =========================================================================
// Kernel 9: Phase 3a — Pairwise Tissue Forces + Exact INV-05 Scales
// =========================================================================
kernel void v6_phase3a_pair_forces(
    device const uint* cfg_u       [[buffer(0)]],
    device const float* cfg_f      [[buffer(1)]],
    device const float4* org_cur   [[buffer(2)]],
    device const uint* bin_head    [[buffer(3)]],
    device const uint* bin_next    [[buffer(4)]],
    device float4* p1_f32          [[buffer(5)]],
    uint i [[thread_position_in_grid]]
) {
    uint n_orgs = cfg_u[CU_N_ORGS];
    if (i >= n_orgs) return;

    uint ob = i * uint(ORG_F4);
    uint pb = i * uint(P1_F4);
    float4 pvi = org_cur[ob + 0];
    float4 hresi = org_cur[ob + 1];
    float4 cei0 = org_cur[ob + 5];
    float4 cei1 = org_cur[ob + 6];
    float4 cbi0 = org_cur[ob + 7];
    float4 cbi1 = org_cur[ob + 8];
    float4 act1_i = p1_f32[pb + 1];

    float ww = cfg_f[CF_WORLD_W];
    float wh = cfg_f[CF_WORLD_H];
    float dt = cfg_f[CF_DT];
    int bx = int(cfg_u[CU_BX]);
    int by = int(cfg_u[CU_BY]);
    bool clamp_y = (cfg_u[CU_CLAMP_Y] != 0u);
    float adh_mult = cfg_f[CF_ADH_MULT];
    float k_rep = cfg_f[CF_K_REP];
    bool adh_on = (cfg_u[CU_ADH_EN] != 0u);
    float k_kin = cfg_f[CF_K_KIN];
    float k_het = cfg_f[CF_K_HET];
    float g_visc = cfg_f[CF_G_VISC];
    float atp_cond = cfg_f[CF_ATP_COND];
    bool pred_on = (cfg_u[CU_PRED_EN] != 0u);
    float bite_rate = cfg_f[CF_BITE_RATE];
    float mhc_th = cfg_f[CF_MHC_THRESH];
    float armor_red = cfg_f[CF_ARMOR_RED];

    int ix0 = ((int(floor((pvi.x / ww) * float(bx))) % bx) + bx) % bx;
    int cy_raw = int(floor((pvi.y / wh) * float(by)));
    int iy0 = clamp_y ? clamp(cy_raw, 0, by - 1) : (((cy_raw % by) + by) % by);

    float2 fsum = float2(0.0f);
    float2 visc_v = float2(0.0f);
    float visc_w = 0.0f;
    float v_dem = 0.0f;
    float p_dem = 0.0f;

    for (int dy_b = -1; dy_b <= 1; ++dy_b) {
        int ny = iy0 + dy_b;
        if (clamp_y) {
            if (ny < 0 || ny >= by) continue;
        } else {
            ny = (ny + by) % by;
        }
        for (int dx_b = -1; dx_b <= 1; ++dx_b) {
            int nx = (ix0 + dx_b + bx) % bx;
            uint b = uint(ny * bx + nx);
            uint walk = 0u;
            for (uint j = bin_head[b]; j != V6_NO_CELL && walk < V6_MAX_BIN_WALK; j = bin_next[j], ++walk) {
                if (j == i) continue;
                uint jb = j * uint(ORG_F4);
                float4 pvj = org_cur[jb + 0];
                float4 hresj = org_cur[jb + 1];
                float2 dxy = min_image(pvi.xy, pvj.xy, ww, wh, clamp_y);
                float rij = hresi.y + hresj.y;
                float max_r = rij * adh_mult;
                float d2 = dot(dxy, dxy);
                if (d2 >= max_r * max_r) continue;

                float d = sqrt(d2);
                float2 u;
                if (d > 1e-8f) {
                    u = dxy / d;
                } else {
                    float ang = rem_euclid(float(i) * 1.61803398875f, V6_TAU);
                    u = float2(cos(ang), sin(ang));
                }

                // 1. Soft Hertzian repulsion
                if (d < rij && k_rep > 0.0f) {
                    float ov = max(1.0f - d / rij, 0.0f);
                    fsum += (-k_rep * ov * sqrt(ov)) * u;
                }

                // 2. First-shell Dual-Layer Steinberg differential adhesion
                float q_mhc = dot8(cbi0, cbi1, org_cur[jb + 7], org_cur[jb + 8]);
                if (adh_on && d >= rij && d < max_r) {
                    float4 act1_j = p1_f32[j * uint(P1_F4) + 1];
                    float s = (d - rij) / max(rij * (adh_mult - 1.0f), 1e-6f);
                    float w_adh = 4.0f * s * (1.0f - s);
                    float q_eff = dot8(cei0, cei1, org_cur[jb + 5], org_cur[jb + 6]);
                    float same = max(0.70f * q_mhc + 0.30f * q_eff, 0.0f);
                    float kin_p = 0.5f * (act1_i.x + act1_j.x) * k_kin * same;
                    float het_p = 0.5f * (act1_i.y + act1_j.y) * k_het * (1.0f - same);
                    fsum += (w_adh * (kin_p + het_p)) * u;
                }

                // 3. Unconditionally stable Kelvin-Voigt viscoelastic shear velocity accumulator
                float visc_r = 1.35f * rij;
                if (g_visc > 0.0f && d < visc_r) {
                    float wv = 1.0f - d / visc_r;
                    visc_v += wv * pvj.zw;
                    visc_w += wv;
                }

                // 4. Vascular gap-junction ATP outflow demand
                if (atp_cond > 0.0f && d < 1.32f * rij && q_mhc > 0.25f && hresi.z > hresj.z) {
                    v_dem += 0.5f * atp_cond * dt * (hresi.z - hresj.z);
                }

                // 5. Contact engulfment / predation victim demand
                float mismatch = 0.5f * (1.0f - q_mhc);
                if (pred_on && d < 1.22f * rij && mismatch >= mhc_th) {
                    float4 act1_j = p1_f32[j * uint(P1_F4) + 1];
                    float size_adv = clamp(hresj.y / max(hresi.y, 1e-6f), 0.4f, 2.5f);
                    float bite = bite_rate * dt * act1_j.w * (1.0f - armor_red * act1_i.z) * size_adv;
                    p_dem += max(bite, 0.0f);
                }
            }
        }
    }

    float e = max(hresi.z, 0.0f);
    float cap_v = cfg_f[CF_MAX_TX_FRAC] * e;
    float v_scale = (v_dem > cap_v && v_dem > 1e-12f) ? (cap_v / v_dem) : 1.0f;
    float avail_p = max(0.98f * e - v_dem * v_scale, 0.0f);
    float p_scale = (avail_p <= 0.0f) ? 0.0f : ((p_dem > avail_p && p_dem > 1e-12f) ? (avail_p / p_dem) : 1.0f);

    p1_f32[pb + 17] = float4(fsum.x, fsum.y, v_dem, p_dem);
    float pre_e = p1_f32[pb + 18].z;
    p1_f32[pb + 18] = float4(v_scale, p_scale, pre_e, 0.0f);
    p1_f32[pb + 19] = float4(visc_v.x, visc_v.y, visc_w, 0.0f);
}

// =========================================================================
// Kernel 10: Phase 3b + Phase 4 — Settle, Moat, Remodel, Fluid, Mitosis, Death
// =========================================================================
kernel void v6_phase4_settle_lifecycle(
    device const uint* cfg_u        [[buffer(0)]],
    device const float* cfg_f       [[buffer(1)]],
    device const float4* org_cur    [[buffer(2)]],
    device const uint4* meta_cur    [[buffer(3)]],
    device const float4* p1_f32     [[buffer(4)]],
    device const uint4* p1_u32      [[buffer(5)]],
    device const uint* barrier      [[buffer(6)]],
    device const uint* bin_head     [[buffer(7)]],
    device const uint* bin_next     [[buffer(8)]],
    device half* weights_slab       [[buffer(9)]],
    device float4* org_nxt          [[buffer(10)]],
    device uint4* meta_nxt          [[buffer(11)]],
    device atomic_uint* acc_e_org   [[buffer(12)]],
    device atomic_uint* acc_chem    [[buffer(13)]],
    device atomic_uint* acc_u       [[buffer(14)]],
    device atomic_uint* queues      [[buffer(15)]],
    device uint* free_slots         [[buffer(16)]],
    device uint* dead_slots         [[buffer(17)]],
    uint i [[thread_position_in_grid]]
) {
    uint n_orgs = cfg_u[CU_N_ORGS];
    if (i >= n_orgs) return;

    uint ob = i * uint(ORG_F4);
    uint pb = i * uint(P1_F4);
    uint ub = i * uint(P1_U4);
    uint mb = i * uint(META_U4);

    float4 pvi = org_cur[ob + 0];
    float4 hresi = org_cur[ob + 1];
    float4 misci = org_cur[ob + 2];
    float4 hi0 = org_cur[ob + 3];
    float4 hi1 = org_cur[ob + 4];
    float4 cei0 = org_cur[ob + 5];
    float4 cei1 = org_cur[ob + 6];
    float4 cbi0 = org_cur[ob + 7];
    float4 cbi1 = org_cur[ob + 8];
    float4 affi0 = org_cur[ob + 9];
    float4 affi1 = org_cur[ob + 10];
    float4 kick0 = org_cur[ob + 11];
    float4 kick1 = org_cur[ob + 12];
    uint4 m0 = meta_cur[mb + 0];
    uint4 m1 = meta_cur[mb + 1];

    float4 act0 = p1_f32[pb + 0];
    float4 act1 = p1_f32[pb + 1];
    float4 act2 = p1_f32[pb + 2];
    float4 emd0 = p1_f32[pb + 3];
    float4 emd1 = p1_f32[pb + 4];
    float4 l0_c0 = p1_f32[pb + 9];
    float4 l0_c1 = p1_f32[pb + 10];
    float4 l0_gx0 = p1_f32[pb + 11];
    float4 l0_gx1 = p1_f32[pb + 12];
    float4 l0_gy0 = p1_f32[pb + 13];
    float4 l0_gy1 = p1_f32[pb + 14];
    float2 fluid_u = p1_f32[pb + 15].xy;
    float4 fp_w = p1_f32[pb + 16];
    float4 f_pair_dem = p1_f32[pb + 17];
    float4 scales = p1_f32[pb + 18];
    uint4 fp_c = p1_u32[ub + 0];
    uint contacts = p1_u32[ub + 1].x;
    uint kin_contacts = p1_u32[ub + 1].y;

    float ww = cfg_f[CF_WORLD_W];
    float wh = cfg_f[CF_WORLD_H];
    int gx = int(cfg_u[CU_GX]);
    int gy = int(cfg_u[CU_GY]);
    uint n_cells = uint(gx * gy);
    int bx = int(cfg_u[CU_BX]);
    int by = int(cfg_u[CU_BY]);
    bool clamp_y = (cfg_u[CU_CLAMP_Y] != 0u);
    float dt = cfg_f[CF_DT];
    float atp_cond = cfg_f[CF_ATP_COND];
    bool pred_on = (cfg_u[CU_PRED_EN] != 0u);
    float bite_rate = cfg_f[CF_BITE_RATE];
    float mhc_th = cfg_f[CF_MHC_THRESH];
    float pred_eff = cfg_f[CF_PRED_EFF];
    float armor_red = cfg_f[CF_ARMOR_RED];
    float emit_sig = cfg_f[CF_EMIT_SIG_PERE];

    // Phase 3b: Apply exact conservative vascular & engulfment transfers
    float v_out = f_pair_dem.z * scales.x;
    float victim_paid = f_pair_dem.w * scales.y;
    float de = -v_out - victim_paid;

    if (victim_paid > 0.0f) {
        float spill = (1.0f - pred_eff) * victim_paid;
        if (spill > 0.0f) {
            float sig = spill * emit_sig;
            float ws[4] = { fp_w.x, fp_w.y, fp_w.z, fp_w.w };
            uint cs[4] = { fp_c.x, fp_c.y, fp_c.z, fp_c.w };
            float ce[8] = { cei0.x, cei0.y, cei0.z, cei0.w, cei1.x, cei1.y, cei1.z, cei1.w };
            for (int k = 0; k < 4; ++k) {
                if (ws[k] <= 0.0f) continue;
                atomic_add_f32(&acc_e_org[cs[k]], spill * ws[k]);
                for (int c = 0; c < 8; ++c) {
                    atomic_add_f32(&acc_chem[uint(c) * n_cells + cs[k]], sig * ws[k] * ce[c]);
                }
            }
        }
    }

    int ix0 = ((int(floor((pvi.x / ww) * float(bx))) % bx) + bx) % bx;
    int cy_raw = int(floor((pvi.y / wh) * float(by)));
    int iy0 = clamp_y ? clamp(cy_raw, 0, by - 1) : (((cy_raw % by) + by) % by);

    for (int dy_b = -1; dy_b <= 1; ++dy_b) {
        int ny = iy0 + dy_b;
        if (clamp_y) {
            if (ny < 0 || ny >= by) continue;
        } else {
            ny = (ny + by) % by;
        }
        for (int dx_b = -1; dx_b <= 1; ++dx_b) {
            int nx = (ix0 + dx_b + bx) % bx;
            uint b = uint(ny * bx + nx);
            uint walk = 0u;
            for (uint j = bin_head[b]; j != V6_NO_CELL && walk < V6_MAX_BIN_WALK; j = bin_next[j], ++walk) {
                if (j == i) continue;
                uint jb = j * uint(ORG_F4);
                float4 pvj = org_cur[jb + 0];
                float4 hresj = org_cur[jb + 1];
                float2 dxy = min_image(pvi.xy, pvj.xy, ww, wh, clamp_y);
                float rij = hresi.y + hresj.y;
                float d2 = dot(dxy, dxy);
                if (d2 >= (1.32f * rij) * (1.32f * rij)) continue;
                float q_mhc = dot8(cbi0, cbi1, org_cur[jb + 7], org_cur[jb + 8]);
                uint pjb = j * uint(P1_F4);
                float4 scales_j = p1_f32[pjb + 18];
                if (atp_cond > 0.0f && q_mhc > 0.25f && hresj.z > hresi.z) {
                    de += 0.5f * atp_cond * dt * (hresj.z - hresi.z) * scales_j.x;
                }
                float mismatch = 0.5f * (1.0f - q_mhc);
                if (pred_on && d2 < (1.22f * rij) * (1.22f * rij) && mismatch >= mhc_th) {
                    float4 act1_j = p1_f32[pjb + 1];
                    float size_adv = clamp(hresi.y / max(hresj.y, 1e-6f), 0.4f, 2.5f);
                    float raw_bite = bite_rate * dt * act1.w * (1.0f - armor_red * act1_j.z) * size_adv;
                    de += pred_eff * max(raw_bite, 0.0f) * scales_j.y;
                }
            }
        }
    }

    float energy = max(hresi.z + de, 0.0f);
    float radius = hresi.y;
    float struct_e = hresi.w;
    float heading = hresi.x;
    float2 pos = pvi.xy;
    float2 vel = pvi.zw;

    // 1. Hostile foreign chemical warfare toxicity (cancellation-free M_for = M - max(b.M, 0)*b)
    float4 mf0 = float4(0.0f);
    float4 mf1 = float4(0.0f);
    float m_for2 = 0.0f;
    float aff_for = 0.0f;
    if (cfg_u[CU_CHEM_EN] != 0u) {
        float s_self = max(dot8(cbi0, cbi1, l0_c0, l0_c1), 0.0f);
        mf0 = l0_c0 - s_self * cbi0;
        mf1 = l0_c1 - s_self * cbi1;
        m_for2 = dot(mf0, mf0) + dot(mf1, mf1);
        aff_for = dot8(affi0, affi1, mf0, mf1);
    }

    if (cfg_u[CU_CHEM_EN] != 0u && cfg_f[CF_CHEM_TOX_RATE] > 0.0f) {
        float m_for = sqrt(m_for2);
        float excess = max(0.45f * m_for - aff_for - cfg_f[CF_CHEM_TOX_TH], 0.0f);
        if (excess > 0.0f) {
            float tox_req = cfg_f[CF_CHEM_TOX_RATE] * dt * excess * (1.0f - armor_red * act1.z);
            energy -= min(energy, tox_req);
        }
    }

    // 2. Kin-epithelium perimeter-shielded basal + armor/bite maintenance + senescence
    float r0 = cfg_f[CF_R0];
    float r_min = cfg_f[CF_R_MIN];
    float r_max = cfg_f[CF_R_MAX];
    float shield = min(float(kin_contacts), 5.0f) / 5.0f;
    float exp_fac = cfg_f[CF_INT_BASAL] + (1.0f - cfg_f[CF_INT_BASAL]) * (1.0f - shield);
    float r_ratio = radius / r0;
    float size_maint = 0.50f + 0.50f * r_ratio;
    float sen_mult = 1.0f;
    if (cfg_f[CF_SEN_SCALE] > 0.0f) {
        float u = (float(m1.y) * dt) / cfg_f[CF_SEN_SCALE];
        sen_mult = 1.0f + min(u * u, cfg_f[CF_SEN_MAX]);
    }
    float basal_req = (
        cfg_f[CF_BASAL_RATE] * exp_fac * size_maint * sen_mult +
        cfg_f[CF_ARMOR_MAINT] * act1.z * act1.z +
        cfg_f[CF_BITE_MAINT] * act1.w * act1.w
    ) * dt;
    float paid_basal = min(energy, max(basal_req, 0.0f));
    energy -= paid_basal;

    // Obligate metabolic scent shed into M[0..8]
    if (cfg_u[CU_CHEM_EN] != 0u && cfg_f[CF_META_SHED] > 0.0f && paid_basal > 0.0f) {
        float shed = paid_basal * cfg_f[CF_META_SHED];
        float ws[4] = { fp_w.x, fp_w.y, fp_w.z, fp_w.w };
        uint cs[4] = { fp_c.x, fp_c.y, fp_c.z, fp_c.w };
        float ce[8] = { cei0.x, cei0.y, cei0.z, cei0.w, cei1.x, cei1.y, cei1.z, cei1.w };
        for (int k = 0; k < 4; ++k) {
            if (ws[k] <= 0.0f) continue;
            for (int c = 0; c < 8; ++c) {
                atomic_add_f32(&acc_chem[uint(c) * n_cells + cs[k]], shed * ws[k] * ce[c]);
            }
        }
    }

    // 3. Dynamic cell radius remodeling (conserves E + E_struct!)
    float struct_base = cfg_f[CF_STRUCT_BASE];
    if (energy > 1e-9f && struct_base > 0.0f) {
        float r_target = r_min + (r_max - r_min) * act0.w;
        float r_want = clamp(radius + (r_target - radius) * cfg_f[CF_R_GROW_BLEND], r_min, r_max);
        float want_ratio = r_want / r0;
        float target_struct = struct_base * want_ratio * want_ratio;
        float ds = target_struct - struct_e;
        if (ds > 0.0f) {
            float paid_s = min(ds, 0.35f * energy);
            energy -= paid_s;
            struct_e += paid_s;
            radius = clamp(r0 * sqrt(struct_e / struct_base), r_min, r_max);
        } else if (ds < 0.0f) {
            float rel = -ds;
            struct_e = max(struct_e - rel, 0.0f);
            energy += 0.95f * rel;
            radius = clamp(r0 * sqrt(struct_e / struct_base), r_min, r_max);
        }
    }

    // 4. Active propulsion + fluid coupling + chemomechanical moat force + motion
    if (energy > 1e-9f) {
        float eff2 = act0.x * act0.x + act0.y * act0.y + 0.25f * act0.z * act0.z;
        float work_req = cfg_f[CF_WORK_COST] * dt * eff2;
        float work_scale = (work_req > 1e-12f && energy < work_req) ? clamp(energy / work_req, 0.0f, 1.0f) : 1.0f;
        energy -= min(energy, work_req * work_scale);

        float drive = sqrt(work_scale);
        heading = wrap_angle(heading + act0.z * cfg_f[CF_TURN_LIM] * dt * drive);
        float ch = cos(heading);
        float sh = sin(heading);
        float max_acc = cfg_f[CF_MAX_ACC];
        float2 a_act = float2(
            (act0.x * ch - act0.y * sh) * max_acc * drive,
            (act0.x * sh + act0.y * ch) * max_acc * drive
        );

        // Push viscous fluid velocity field
        if (cfg_u[CU_FLUID_EN] != 0u && cfg_f[CF_FLUID_COUP] > 0.0f) {
            float2 imp = a_act * (dt * cfg_f[CF_FLUID_COUP]);
            float ws[4] = { fp_w.x, fp_w.y, fp_w.z, fp_w.w };
            uint cs[4] = { fp_c.x, fp_c.y, fp_c.z, fp_c.w };
            for (int k = 0; k < 4; ++k) {
                if (ws[k] <= 0.0f) continue;
                atomic_add_f32(&acc_u[cs[k]], imp.x * ws[k]);
                atomic_add_f32(&acc_u[n_cells + cs[k]], imp.y * ws[k]);
            }
        }

        // Long-range zero-self-collapse chemomechanical moat & symbiont force
        // Orthogonal projection M_for = M - max(b.M, 0)*b gives zero self-collapse and unmasked moats.
        float2 fc = float2(0.0f);
        if (cfg_u[CU_CHEM_EN] != 0u && cfg_f[CF_CHEM_FORCE] > 0.0f) {
            float mf_gx = dot8(mf0, mf1, l0_gx0, l0_gx1);
            float mf_gy = dot8(mf0, mf1, l0_gy0, l0_gy1);
            float inv_mf = rsqrt(m_for2 + 0.01f);
            float aff_sig = clamp(aff_for * inv_mf, -1.0f, 1.0f);
            float chi = (aff_sig < 0.35f)
                ? (-1.6f * (0.35f - aff_sig))
                : (0.90f * (aff_sig - 0.35f));
            fc = (cfg_f[CF_CHEM_FORCE] * chi * inv_mf) * float2(mf_gx, mf_gy);
            float fcm = length(fc);
            float cap_fc = 2.5f * max_acc;
            if (fcm > cap_fc) fc *= (cap_fc / fcm);
        }

        float2 u_loc = (cfg_u[CU_FLUID_EN] != 0u) ? fluid_u : float2(0.0f);
        float2 a_tot = f_pair_dem.xy + a_act + fc + float2(0.0f, cfg_f[CF_GRAVITY]);
        vel = u_loc + (vel - u_loc + a_tot * dt) * cfg_f[CF_DRAG_KEEP];

        // Unconditionally stable exponential Kelvin-Voigt viscoelastic shear coupling
        float4 visc_info = p1_f32[pb + 19];
        float g_visc = cfg_f[CF_G_VISC];
        if (g_visc > 0.0f && visc_info.z > 1e-6f) {
            float blend = 1.0f - exp(-g_visc * visc_info.z * dt);
            float2 nb_v = visc_info.xy / visc_info.z;
            vel += (nb_v - vel) * blend;
        }

        float spd = length(vel);
        float max_spd = cfg_f[CF_MAX_SPD];
        if (spd > max_spd) vel *= (max_spd / spd);

        float nx = rem_euclid(pos.x + vel.x * dt, ww);
        float ny;
        if (clamp_y) {
            float margin = (wh / float(gy)) * 1.1f;
            float ry = pos.y + vel.y * dt;
            if (ry < margin) { ny = margin; vel.y = fabs(vel.y) * 0.25f; }
            else if (ry > wh - margin) { ny = wh - margin; vel.y = -fabs(vel.y) * 0.25f; }
            else { ny = ry; }
        } else {
            ny = rem_euclid(pos.y + vel.y * dt, wh);
        }

        int gxi = int(floor((nx / ww) * float(gx))) % gx;
        if (gxi < 0) gxi += gx;
        int gyi = clamp(int(floor((ny / wh) * float(gy))), 0, gy - 1);
        if (barrier[uint(gyi * gx + gxi)] != 0u) {
            nx = pos.x;
            ny = pos.y;
            vel *= -0.3f;
        }
        pos = float2(nx, ny);
    }

    // 5. Post-motion paid active secretion into E_organic + M[0..8]
    uint4 pfp_c;
    float4 pfp_w;
    cic_footprint(pos.x, pos.y, ww, wh, gx, gy, clamp_y, barrier, pfp_c, pfp_w);
    if (energy > 1e-9f && cfg_u[CU_CHEM_EN] != 0u && cfg_f[CF_EMIT_E_RATE] > 0.0f) {
        float emit_req = min(cfg_f[CF_EMIT_E_RATE] * dt * act2.x, 0.25f * energy);
        if (emit_req > 1e-8f) {
            energy -= emit_req;
            float4 sd0 = cei0 + 0.6f * emd0;
            float4 sd1 = cei1 + 0.6f * emd1;
            normalize8(sd0, sd1);
            float sig = emit_req * emit_sig;
            float ws[4] = { pfp_w.x, pfp_w.y, pfp_w.z, pfp_w.w };
            uint cs[4] = { pfp_c.x, pfp_c.y, pfp_c.z, pfp_c.w };
            float sd[8] = { sd0.x, sd0.y, sd0.z, sd0.w, sd1.x, sd1.y, sd1.z, sd1.w };
            for (int k = 0; k < 4; ++k) {
                if (ws[k] <= 0.0f) continue;
                atomic_add_f32(&acc_e_org[cs[k]], emit_req * ws[k]);
                for (int c = 0; c < 8; ++c) {
                    atomic_add_f32(&acc_chem[uint(c) * n_cells + cs[k]], sig * ws[k] * sd[c]);
                }
            }
        }
    }

    // 6. Death check -> corpse recycled into E_organic + M[0..8], free gslot queued
    if (energy <= 1e-9f) {
        float corpse_e = energy + struct_e;
        if (corpse_e > 0.0f) {
            float sig = corpse_e * emit_sig * 0.5f;
            float ws[4] = { pfp_w.x, pfp_w.y, pfp_w.z, pfp_w.w };
            uint cs[4] = { pfp_c.x, pfp_c.y, pfp_c.z, pfp_c.w };
            float ce[8] = { cei0.x, cei0.y, cei0.z, cei0.w, cei1.x, cei1.y, cei1.z, cei1.w };
            for (int k = 0; k < 4; ++k) {
                if (ws[k] <= 0.0f) continue;
                atomic_add_f32(&acc_e_org[cs[k]], corpse_e * ws[k]);
                for (int c = 0; c < 8; ++c) {
                    atomic_add_f32(&acc_chem[uint(c) * n_cells + cs[k]], sig * ws[k] * ce[c]);
                }
            }
        }
        uint d_idx = atomic_fetch_add_explicit(&queues[Q_DEAD_CNT], 1u, memory_order_relaxed);
        dead_slots[d_idx] = m1.w;
        atomic_fetch_add_explicit(&queues[Q_DEATHS], 1u, memory_order_relaxed);
        return;
    }

    uint age_next = m1.y + 1u;
    uint cd_next = (m1.z > 0u) ? (m1.z - 1u) : 0u;
    float last_de = energy - scales.z;

    // 7. Atomic mitosis attempt (exact Philox4x64-10 semantics!)
    ulong seed = ulong(cfg_u[CU_SEED_LO]) | (ulong(cfg_u[CU_SEED_HI]) << 32);
    ulong next_tick = (ulong(cfg_u[CU_TICK_LO]) | (ulong(cfg_u[CU_TICK_HI]) << 32)) + 1UL;
    ulong org_id = ulong(m0.x) | (ulong(m0.y) << 32);

    if (cd_next == 0u && energy >= cfg_f[CF_MIN_PAR_ATT]) {
        PhiloxBlock b_att = msl_philox4x64_10(seed, STREAM_BIRTH, org_id, next_tick, LANE_ATTEMPT_0, 0UL);
        float prob = 1.0f - exp(-cfg_f[CF_REPRO_RATE] * act2.y * dt);
        if (msl_unit(b_att.w[0]) < prob) {
            float avail = energy - cfg_f[CF_BIRTH_E];
            float share = cfg_f[CF_MIN_CHILD_F] + (cfg_f[CF_MAX_CHILD_F] - cfg_f[CF_MIN_CHILD_F]) * act2.w;
            float child_tot = avail * share;
            float par_after = avail - child_tot;
            float cr_want = clamp(radius * 0.85f, r_min, r_max);
            float cr_rat = cr_want / r0;
            float child_struct = min(struct_base * cr_rat * cr_rat, 0.45f * child_tot);
            float child_energy = child_tot - child_struct;
            float child_r = (struct_base > 0.0f) ? clamp(r0 * sqrt(child_struct / struct_base), r_min, r_max) : r0;

            if (child_energy >= cfg_f[CF_MIN_CHILD_E] && par_after >= cfg_f[CF_MIN_PAR_AFTER]) {
                int pop_idx = try_pop_slot(&queues[Q_FREE_TOP]);
                if (pop_idx >= 0) {
                    uint child_gslot = free_slots[pop_idx];
                    uint cdst = atomic_fetch_add_explicit(&queues[Q_NEXT_CNT], 1u, memory_order_relaxed);
                    if (cdst < cfg_u[CU_MAX_POP]) {
                        ulong child_id = alloc_next_id(&queues[Q_NEXT_ID_LO], &queues[Q_NEXT_ID_HI]);
                        bool is_interior = (contacts >= 2u);
                        uint variant = cfg_u[CU_VARIANT];

                        float4 c_cb0 = cbi0, c_cb1 = cbi1;
                        float4 c_aff0 = affi0, c_aff1 = affi1;
                        float c_rgene = misci.w;
                        float4 c_kick0 = kick0, c_kick1 = kick1;
                        uint nparams = cfg_u[CU_PARAMS];
                        device const half* par_w = weights_slab + ulong(m1.w) * ulong(nparams);
                        device half* ch_w = weights_slab + ulong(child_gslot) * ulong(nparams);

                        if (variant == 2u) {
                            // fresh-offspring control: draw new founder genome
                            float rc[8], ra[8], rk[8];
                            for (uint p = 0u; p < 4u; ++p) {
                                PhiloxBlock bc = msl_philox4x64_10(seed, STREAM_FOUNDERS, child_id, 0UL, LANE_AFF_2, ulong(p));
                                float2 g = msl_box_muller(bc.w[0], bc.w[1]);
                                rc[p * 2u] = g.x; rc[p * 2u + 1u] = g.y;
                            }
                            c_cb0 = float4(rc[0], rc[1], rc[2], rc[3]);
                            c_cb1 = float4(rc[4], rc[5], rc[6], rc[7]);
                            normalize8(c_cb0, c_cb1);
                            float cb_arr[8] = { c_cb0.x, c_cb0.y, c_cb0.z, c_cb0.w, c_cb1.x, c_cb1.y, c_cb1.z, c_cb1.w };
                            for (uint p = 0u; p < 4u; ++p) {
                                PhiloxBlock ba = msl_philox4x64_10(seed, STREAM_FOUNDERS, child_id, 0UL, LANE_AFF_2, ulong(10u + p));
                                float2 g = msl_box_muller(ba.w[0], ba.w[1]);
                                ra[p * 2u] = cb_arr[p * 2u] * 0.85f + g.x * 0.35f;
                                ra[p * 2u + 1u] = cb_arr[p * 2u + 1u] * 0.85f + g.y * 0.35f;
                            }
                            c_aff0 = float4(ra[0], ra[1], ra[2], ra[3]);
                            c_aff1 = float4(ra[4], ra[5], ra[6], ra[7]);
                            normalize8(c_aff0, c_aff1);
                            PhiloxBlock bsz = msl_philox4x64_10(seed, STREAM_FOUNDERS, child_id, 0UL, LANE_AFF_2, 20UL);
                            c_rgene = (msl_unit(bsz.w[0]) - 0.5f) * 2.2f;
                            float ksc = cfg_f[CF_ASYM_KICK];
                            for (uint p = 0u; p < 4u; ++p) {
                                PhiloxBlock bk = msl_philox4x64_10(seed, STREAM_FOUNDERS, child_id, 0UL, LANE_AFF_2, ulong(30u + p));
                                float2 g = msl_box_muller(bk.w[0], bk.w[1]);
                                rk[p * 2u] = clamp(g.x * ksc, -1.0f, 1.0f);
                                rk[p * 2u + 1u] = clamp(g.y * ksc, -1.0f, 1.0f);
                            }
                            c_kick0 = float4(rk[0], rk[1], rk[2], rk[3]);
                            c_kick1 = float4(rk[4], rk[5], rk[6], rk[7]);
                            uint H = cfg_u[CU_HIDDEN];
                            uint off_b1 = uint(V6_INPUT_LEN) * H;
                            uint off_w2 = off_b1 + H;
                            uint off_b2 = off_w2 + H * uint(V6_RAW_OUT_LEN);
                            float s1 = sqrt(1.5f / float(V6_INPUT_LEN));
                            float s2 = sqrt(1.5f / float(H));
                            for (uint w_i = 0u; w_i < nparams; w_i += 4u) {
                                PhiloxBlock bw = msl_philox4x64_10(seed, STREAM_FOUNDERS, child_id, 0UL, LANE_WEIGHT_0, ulong(w_i / 4u));
                                float2 g0 = msl_box_muller(bw.w[0], bw.w[1]);
                                float2 g1 = msl_box_muller(bw.w[2], bw.w[3]);
                                float gs[4] = { g0.x, g0.y, g1.x, g1.y };
                                for (uint s = 0u; s < 4u && (w_i + s) < nparams; ++s) {
                                    uint idx_w = w_i + s;
                                    float sc = (idx_w < off_b1) ? s1 : ((idx_w < off_w2) ? 0.12f : ((idx_w < off_b2) ? s2 : 0.15f));
                                    ch_w[idx_w] = half(clamp(gs[s] * sc, -4.0f, 4.0f));
                                }
                            }
                        } else {
                            // Heritable somatic vs germline mutation
                            PhiloxBlock b_mac = msl_philox4x64_10(seed, STREAM_MUTATION, child_id, next_tick, LANE_AFF_3, 0UL);
                            bool is_macro = (!is_interior) && (msl_unit(b_mac.w[0]) < cfg_f[CF_MUT_MACRO_P]);
                            float t_mult = is_interior ? 0.22f : (is_macro ? 2.5f : 1.0f);
                            float t_std = cfg_f[CF_MUT_T_STD] * t_mult;

                            if (t_std > 0.0f) {
                                float rc[8] = { c_cb0.x, c_cb0.y, c_cb0.z, c_cb0.w, c_cb1.x, c_cb1.y, c_cb1.z, c_cb1.w };
                                float ra[8] = { c_aff0.x, c_aff0.y, c_aff0.z, c_aff0.w, c_aff1.x, c_aff1.y, c_aff1.z, c_aff1.w };
                                float c_step = is_interior ? 0.05f : 0.45f;
                                float a_step = is_interior ? 0.15f : 0.65f;
                                for (uint p = 0u; p < 4u; ++p) {
                                    PhiloxBlock bm = msl_philox4x64_10(seed, STREAM_MUTATION, child_id, next_tick, LANE_AFF_3, ulong(1u + p));
                                    float2 g0 = msl_box_muller(bm.w[0], bm.w[1]);
                                    float2 g1 = msl_box_muller(bm.w[2], bm.w[3]);
                                    rc[p * 2u] += g0.x * t_std * c_step;
                                    rc[p * 2u + 1u] += g0.y * t_std * c_step;
                                    ra[p * 2u] += g1.x * t_std * a_step;
                                    ra[p * 2u + 1u] += g1.y * t_std * a_step;
                                }
                                c_cb0 = float4(rc[0], rc[1], rc[2], rc[3]);
                                c_cb1 = float4(rc[4], rc[5], rc[6], rc[7]);
                                c_aff0 = float4(ra[0], ra[1], ra[2], ra[3]);
                                c_aff1 = float4(ra[4], ra[5], ra[6], ra[7]);
                                normalize8(c_cb0, c_cb1);
                                normalize8(c_aff0, c_aff1);

                                PhiloxBlock br = msl_philox4x64_10(seed, STREAM_MUTATION, child_id, next_tick, LANE_AFF_3, 11UL);
                                float2 gr = msl_box_muller(br.w[0], br.w[1]);
                                c_rgene = clamp(c_rgene + gr.x * t_std * 1.1f, -2.2f, 2.2f);

                                float rk[8] = { c_kick0.x, c_kick0.y, c_kick0.z, c_kick0.w, c_kick1.x, c_kick1.y, c_kick1.z, c_kick1.w };
                                for (uint p = 0u; p < 4u; ++p) {
                                    PhiloxBlock bk = msl_philox4x64_10(seed, STREAM_MUTATION, child_id, next_tick, LANE_AFF_3, ulong(20u + p));
                                    float2 gk = msl_box_muller(bk.w[0], bk.w[1]);
                                    rk[p * 2u] = clamp(rk[p * 2u] + gk.x * t_std * 0.5f, -1.0f, 1.0f);
                                    rk[p * 2u + 1u] = clamp(rk[p * 2u + 1u] + gk.y * t_std * 0.5f, -1.0f, 1.0f);
                                }
                                c_kick0 = float4(rk[0], rk[1], rk[2], rk[3]);
                                c_kick1 = float4(rk[4], rk[5], rk[6], rk[7]);
                            }

                            float p_w = (variant == 3u) ? 0.0f
                                      : (is_interior ? cfg_f[CF_MUT_SOM_P]
                                      : (is_macro ? min(cfg_f[CF_MUT_GERM_P] * 3.0f, 0.25f) : cfg_f[CF_MUT_GERM_P]));
                            float w_std = cfg_f[CF_MUT_W_STD] * (is_macro ? 2.0f : 1.0f);
                            for (uint w_i = 0u; w_i < nparams; ++w_i) {
                                half hw = par_w[w_i];
                                if (p_w > 0.0f && w_std > 0.0f) {
                                    PhiloxBlock bw = msl_philox4x64_10(seed, STREAM_MUTATION, child_id, next_tick, LANE_WEIGHT_1, ulong(w_i));
                                    if (msl_unit(bw.w[0]) < p_w) {
                                        float2 g = msl_box_muller(bw.w[1], bw.w[2]);
                                        hw = half(clamp(float(hw) + g.x * w_std, -4.5f, 4.5f));
                                    }
                                }
                                ch_w[w_i] = hw;
                            }
                        }

                        float div_ang = wrap_angle(heading + act2.z);
                        float sep = (radius + child_r) * 0.92f;
                        float cx = rem_euclid(pos.x + cos(div_ang) * sep, ww);
                        float cy;
                        if (clamp_y) {
                            float margin = (wh / float(gy)) * 1.1f;
                            cy = clamp(pos.y + sin(div_ang) * sep, margin, wh - margin);
                        } else {
                            cy = rem_euclid(pos.y + sin(div_ang) * sep, wh);
                        }
                        int cgx = int(floor((cx / ww) * float(gx))) % gx;
                        if (cgx < 0) cgx += gx;
                        int cgy = clamp(int(floor((cy / wh) * float(gy))), 0, gy - 1);
                        if (barrier[uint(cgy * gx + cgx)] != 0u) {
                            cx = pos.x;
                            cy = pos.y;
                        }

                        float4 ch_h0 = clamp(hi0 + kick0, -1.0f, 1.0f);
                        float4 ch_h1 = clamp(hi1 + kick1, -1.0f, 1.0f);
                        float4 ch_ce0 = c_cb0 + cfg_f[CF_ALPHA_EPI] * ch_h0;
                        float4 ch_ce1 = c_cb1 + cfg_f[CF_ALPHA_EPI] * ch_h1;
                        normalize8(ch_ce0, ch_ce1);

                        energy = par_after;
                        cd_next = cfg_u[CU_COOLDOWN_T];

                        uint cob = cdst * uint(ORG_F4);
                        org_nxt[cob + 0]  = float4(cx, cy, vel.x, vel.y);
                        org_nxt[cob + 1]  = float4(div_ang, child_r, child_energy, child_struct);
                        org_nxt[cob + 2]  = float4(0.0f, act1.z, act1.w, c_rgene);
                        org_nxt[cob + 3]  = ch_h0;
                        org_nxt[cob + 4]  = ch_h1;
                        org_nxt[cob + 5]  = ch_ce0;
                        org_nxt[cob + 6]  = ch_ce1;
                        org_nxt[cob + 7]  = c_cb0;
                        org_nxt[cob + 8]  = c_cb1;
                        org_nxt[cob + 9]  = c_aff0;
                        org_nxt[cob + 10] = c_aff1;
                        org_nxt[cob + 11] = c_kick0;
                        org_nxt[cob + 12] = c_kick1;

                        uint cmb = cdst * uint(META_U4);
                        meta_nxt[cmb + 0] = uint4(uint(child_id & 0xffffffffUL), uint(child_id >> 32), m0.z, m0.w);
                        meta_nxt[cmb + 1] = uint4(m1.x + 1u, 0u, cfg_u[CU_COOLDOWN_T], child_gslot);
                        meta_nxt[cmb + 2] = uint4(contacts, 0u, 0u, 0u);

                        atomic_fetch_add_explicit(&queues[Q_BIRTHS], 1u, memory_order_relaxed);
                        if (is_interior) {
                            atomic_fetch_add_explicit(&queues[Q_SOM_BIRTHS], 1u, memory_order_relaxed);
                        }
                    } else {
                        // Overflow guard: reclaim popped slot
                        uint d_idx = atomic_fetch_add_explicit(&queues[Q_DEAD_CNT], 1u, memory_order_relaxed);
                        dead_slots[d_idx] = child_gslot;
                        atomic_fetch_add_explicit(&queues[Q_REFUSED], 1u, memory_order_relaxed);
                    }
                } else {
                    atomic_fetch_add_explicit(&queues[Q_REFUSED], 1u, memory_order_relaxed);
                }
            }
        }
    }

    // Write compacted survivor to org_nxt
    uint dst = atomic_fetch_add_explicit(&queues[Q_NEXT_CNT], 1u, memory_order_relaxed);
    if (dst < cfg_u[CU_MAX_POP]) {
        uint dob = dst * uint(ORG_F4);
        org_nxt[dob + 0]  = float4(pos.x, pos.y, vel.x, vel.y);
        org_nxt[dob + 1]  = float4(heading, radius, energy, struct_e);
        org_nxt[dob + 2]  = float4(last_de, act1.z, act1.w, misci.w);
        org_nxt[dob + 3]  = hi0;
        org_nxt[dob + 4]  = hi1;
        org_nxt[dob + 5]  = cei0;
        org_nxt[dob + 6]  = cei1;
        org_nxt[dob + 7]  = cbi0;
        org_nxt[dob + 8]  = cbi1;
        org_nxt[dob + 9]  = affi0;
        org_nxt[dob + 10] = affi1;
        org_nxt[dob + 11] = kick0;
        org_nxt[dob + 12] = kick1;

        uint dmb = dst * uint(META_U4);
        meta_nxt[dmb + 0] = m0;
        meta_nxt[dmb + 1] = uint4(m1.x, age_next, cd_next, m1.w);
        meta_nxt[dmb + 2] = uint4(contacts, 0u, 0u, 0u);
    } else {
        uint d_idx = atomic_fetch_add_explicit(&queues[Q_DEAD_CNT], 1u, memory_order_relaxed);
        dead_slots[d_idx] = m1.w;
    }
}

// =========================================================================
// Kernel 11: Apply post-motion field deposits (E_org, M[0..8], fluid u)
// =========================================================================
kernel void v6_apply_field_acc(
    device const uint* cfg_u      [[buffer(0)]],
    device const uint* barrier    [[buffer(1)]],
    device const float* acc_e_org [[buffer(2)]],
    device const float* acc_chem  [[buffer(3)]],
    device const float* acc_u     [[buffer(4)]],
    device float* field           [[buffer(5)]],
    uint idx [[thread_position_in_grid]]
) {
    uint n = cfg_u[CU_GX] * cfg_u[CU_GY];
    if (idx >= n || barrier[idx] != 0u) return;

    field[uint(PLANE_E_ORG) * n + idx] += acc_e_org[idx];
    for (uint c = 0u; c < uint(V6_CHEM); ++c) {
        uint p = (uint(PLANE_CHEM0) + c) * n + idx;
        field[p] = clamp(field[p] + acc_chem[c * n + idx], -64.0f, 64.0f);
    }
    field[uint(PLANE_UX) * n + idx] = clamp(field[uint(PLANE_UX) * n + idx] + acc_u[idx], -20.0f, 20.0f);
    field[uint(PLANE_UY) * n + idx] = clamp(field[uint(PLANE_UY) * n + idx] + acc_u[n + idx], -20.0f, 20.0f);
}

// =========================================================================
// Kernel 12: Reclaim dead genome slots + advance GPU tick & population count
// =========================================================================
kernel void v6_reclaim_dead(
    device atomic_uint* queues    [[buffer(0)]],
    device uint* free_slots       [[buffer(1)]],
    device const uint* dead_slots [[buffer(2)]],
    uint idx [[thread_position_in_grid]]
) {
    uint dead_cnt = atomic_load_explicit(&queues[Q_DEAD_CNT], memory_order_relaxed);
    if (idx >= dead_cnt) return;
    uint pos = atomic_fetch_add_explicit(&queues[Q_FREE_TOP], 1u, memory_order_relaxed);
    free_slots[pos] = dead_slots[idx];
}

kernel void v6_finalize_tick(
    device uint* cfg_u       [[buffer(0)]],
    device const uint* queues [[buffer(1)]],
    uint tid [[thread_position_in_grid]]
) {
    if (tid != 0u) return;
    uint next_n = min(queues[Q_NEXT_CNT], cfg_u[CU_MAX_POP]);
    cfg_u[CU_N_ORGS] = next_n;
    uint lo = cfg_u[CU_TICK_LO] + 1u;
    cfg_u[CU_TICK_LO] = lo;
    if (lo == 0u) {
        cfg_u[CU_TICK_HI] = cfg_u[CU_TICK_HI] + 1u;
    }
}
