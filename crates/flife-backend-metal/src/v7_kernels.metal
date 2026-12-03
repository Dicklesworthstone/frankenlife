#include <metal_stdlib>
using namespace metal;

// FrankenLife Version 7 (`field-ecology-v7` — "Overdamped Equivariant Particle-NCA")
// 100% GPU-resident Apple Silicon Metal 3.0 Kernels + GPU Darkfield & 3D Beveled-Voronoi Renderer.
// Exact 1:1 mirror of CPU scalar reference oracle `flife-engine::v7_world`.

constant int V7_PLANES       = 6;  // E_amb, E_org, M_0..M_1 (short), M_2..M_3 (long)
constant int V7_SCENT        = 4;
constant int V7_STATE_LEN    = 4;
constant int V7_K_LEN        = 16;
constant int V7_INPUT_LEN    = 32;
constant int V7_RAW_OUT_LEN  = 16;
constant uint V7_MAX_SCAN    = 80u;
constant uint V7_NO_IDX      = 0xFFFFFFFFu;
constant float V7_LYSIS_E    = 0.35f;

constant int PLANE_E_AMB  = 0;
constant int PLANE_E_ORG  = 1;
constant int PLANE_SCENT0 = 2;

constant float V7_TAU = 6.283185307179586f;
constant float V7_PI  = 3.141592653589793f;

// Frozen Stream & Lane codes matching Rust `flife_core::rng`
constant ulong STREAM_FOUNDERS  = 0x666f756e64657273UL;
constant ulong STREAM_MUTATION  = 0x6d75746174696f6eUL;
constant ulong STREAM_SRC_PLACE = 0x737263706c616365UL;
constant ulong STREAM_BIRTH     = 0x6269727468696e67UL;

constant ulong LANE_WEIGHT_0 = (2UL << 48) | 0UL;
constant ulong LANE_AFF_0    = (5UL << 48) | 0UL;
constant ulong LANE_POS_0    = (9UL << 48) | 0UL;

// cfg_u (32 uints)
constant int CU_N_ORGS     = 0;
constant int CU_MAX_POP    = 1;
constant int CU_GX         = 2;
constant int CU_GY         = 3;
constant int CU_BX         = 4;
constant int CU_BY         = 5;
constant int CU_HIDDEN     = 6;
constant int CU_PARAMS     = 7;
constant int CU_VARIANT    = 8;  // 0=full, 1=chem_only, 2=fresh_offspring, 3=fixed_controller
constant int CU_PL_EN      = 9;
constant int CU_EXCITE_EN  = 10;
constant int CU_PRED_EN    = 11;
constant int CU_RES_MODE   = 12; // 0=oases, 1=plumes, 2=sunlight, 3=uniform-sparse
constant int CU_SRC_CNT    = 13;
constant int CU_CLAMP_Y    = 14;
constant int CU_OPEN_CELLS = 15;
constant int CU_SEED_LO    = 16;
constant int CU_SEED_HI    = 17;
constant int CU_TICK_LO    = 18;
constant int CU_TICK_HI    = 19;
constant int CU_COOLDOWN_T = 20;
constant int CU_LAYOUT_ID  = 21; // 0=open/benthic, 1=chambers, 2=baffles
constant int CU_CH_X       = 22;
constant int CU_CH_Y       = 23;
constant int CU_WALL_THICK = 24;
constant int CU_SLIT_W     = 25;

// cfg_f (64 floats)
constant int CF_WORLD_W       = 0;
constant int CF_WORLD_H       = 1;
constant int CF_DT            = 2;
constant int CF_R0            = 3;
constant int CF_R_INT         = 4;
constant int CF_K_REP         = 5;
constant int CF_K_PL          = 6;
constant int CF_KIN_BIAS      = 7;
constant int CF_ALIGN_ALPHA   = 8;  // 1 - exp(-polarity_alignment * dt)
constant int CF_ALPHA_V       = 9;  // 1 - exp(-drag_rate * dt) (overdamped Stokes-flow glide)
constant int CF_MAX_ACC       = 10;
constant int CF_MAX_SPD       = 11;
constant int CF_TURN_LIM      = 12;
constant int CF_WORK_COST     = 13;
constant int CF_STATE_RATE    = 14;
constant int CF_GRAVITY       = 15;
constant int CF_KEEP_AMB      = 16;
constant int CF_KEEP_ORG      = 17;
constant int CF_KEEP_SCENT_S  = 18;
constant int CF_SCENT_EMIT    = 19; // scent_emit_rate * dt
constant int CF_SCENT_FORCE   = 20;
constant int CF_POWER_AREA    = 21;
constant int CF_SRC_RAD       = 22;
constant int CF_SRC_SPD       = 23;
constant int CF_OASIS_PERIOD  = 24;
constant int CF_BG_FRAC       = 25;
constant int CF_CANOPY        = 26;
constant int CF_UPTAKE_CAP    = 27;
constant int CF_ORG_UP_MULT   = 28;
constant int CF_SHARE_COND    = 29;
constant int CF_MAX_SHARE_F   = 30;
constant int CF_BITE_RATE     = 31;
constant int CF_MHC_THRESH    = 32;
constant int CF_PRED_EFF      = 33;
constant int CF_SHIELD_STR    = 34;
constant int CF_BASAL_RATE    = 35;
constant int CF_SEN_SCALE     = 36;
constant int CF_SEN_MAX       = 37;
constant int CF_MUT_SOM_P     = 38;
constant int CF_MUT_GERM_P    = 39;
constant int CF_GERM_SPLIT_P  = 40;
constant int CF_CROSS_P       = 41;
constant int CF_MUT_W_STD     = 42;
constant int CF_MUT_K_STD     = 43;
constant int CF_MUT_G_STD     = 44;
constant int CF_ASYM_KICK     = 45;
constant int CF_BIRTH_E       = 46;
constant int CF_REPRO_RATE    = 47;
constant int CF_MIN_PAR_ATT   = 48;
constant int CF_MIN_CHILD_E   = 49;
constant int CF_MIN_PAR_AFTER = 50;
constant int CF_CHILD_FRAC    = 51;
constant int CF_UPTAKE_KM     = 52;
constant int CF_KEEP_SCENT_L  = 53;
constant int CF_ADH_STR       = 54;
constant int CF_ANISO_STR     = 55;
constant int CF_CHEM_SPD      = 56;
constant int CF_CROWD_PEN     = 57;
constant int CF_HALO_TOX      = 58;

// Queues / stats atomic uints (16 uints)
constant int Q_FREE_TOP   = 0;
constant int Q_DEAD_CNT   = 1;
constant int Q_NEXT_CNT   = 2;
constant int Q_NEXT_ID_LO = 3;
constant int Q_NEXT_ID_HI = 4;
constant int Q_BIRTHS     = 5;
constant int Q_SOM_BIRTHS = 6;
constant int Q_DEATHS     = 7;
constant int Q_REFUSED    = 8;
constant int Q_RES_WSUM   = 9;
constant int Q_SHARE_FLOW = 10;
constant int Q_PRED_FLOW  = 11;
constant int Q_ID_SEQ     = 12;

// Compact per-organism SoA strides:
// org_f4: 9 float4s (36 floats = 144 B/cell)
//   0: (pos.x, pos.y, vel.x, vel.y)
//   1: (heading, energy, last_de, last_bite)
//   2: state[0..4]
//   3: prev_state[0..4]
//   4: gene_id[0..4]
//   5..8: interact_k[0..16] (4 rows of 4)
//
// meta_u4: 3 uint4s (12 uints = 48 B/cell)
//   0: (id_lo, id_hi, lin_lo, lin_hi)
//   1: (generation, age_ticks, cooldown_ticks, gslot)
//   2: (last_contacts, last_kin_contacts, as_type<uint>(last_share), 0)
//
// p1_f4: 9 float4s (36 floats = 144 B/cell)
//   0: (thrust_fwd, thrust_lat, torque, force_gain)
//   1: (share_gate, bite_gate, repro_gate, divide_angle)
//   2: s_next[0..4]
//   3: (scent_gx, scent_gy, req_amb, req_org)
//   4: fp_weights[0..4]
//   5: (f_rep.x, f_rep.y, a_pl.x, a_pl.y)
//   6: (align_vx, align_vy, align_w, pre_tick_e)
//   7: (share_out_dem, pred_out_dem, share_scale, pred_scale)
//   8: (energy_delta, 0, 0, 0)
//
// p1_u4: 2 uint4s (8 uints = 32 B/cell)
//   0: fp_cells[0..4]
//   1: (contacts_total, contacts_kin, best_mate_idx, 0)

constant int ORG_F4  = 9;
constant int META_U4 = 3;
constant int P1_F4   = 9;
constant int P1_U4   = 2;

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

// Race-free 64-bit monotonic ID allocation: threads fetch a 32-bit intra-tick offset `Q_ID_SEQ`
// relative to the immutable tick-start `(Q_NEXT_ID_LO, Q_NEXT_ID_HI)`, and single-threaded
// `v7_finalize_tick` commits the exact 64-bit carry after all births settle (`INV-07`).
static inline ulong alloc_next_id(device atomic_uint* queues) {
    ulong base_lo = ulong(atomic_load_explicit(&queues[Q_NEXT_ID_LO], memory_order_relaxed));
    ulong base_hi = ulong(atomic_load_explicit(&queues[Q_NEXT_ID_HI], memory_order_relaxed));
    uint seq = atomic_fetch_add_explicit(&queues[Q_ID_SEQ], 1u, memory_order_relaxed);
    return (base_lo | (base_hi << 32)) + ulong(seq);
}

static inline float expm1_neg_prob(float x) {
    if (x <= 0.0f) return 0.0f;
    if (x < 1e-3f) return x * (1.0f - 0.5f * x + (1.0f / 6.0f) * x * x);
    return 1.0f - exp(-x);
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

static inline float half_open_f32(ulong word) {
    return float(word >> 40) * 5.9604644775390625e-8f; // 2^-24
}

static inline float2 box_muller_f32(ulong w0, ulong w1) {
    float u1 = max(half_open_f32(w0), 1e-7f);
    float u2 = half_open_f32(w1);
    float r = sqrt(-2.0f * log(u1));
    float th = V7_TAU * u2;
    return float2(r * cos(th), r * sin(th));
}

static inline float4 norm4_safe(float4 v) {
    float n2 = dot(v, v);
    if (n2 > 1e-12f && isfinite(n2)) {
        return v * rsqrt(n2);
    }
    return float4(1.0f, 0.0f, 0.0f, 0.0f);
}

static inline float wrap_pos(float x, float w) {
    if (!isfinite(x) || w <= 0.0f) return 0.0f;
    float r = fmod(x, w);
    float wrapped = (r < 0.0f) ? (r + w) : r;
    return (wrapped >= w) ? 0.0f : wrapped;
}

static inline float wrap_ang(float a) {
    float x = fmod(a + V7_PI, V7_TAU);
    if (x < 0.0f) x += V7_TAU;
    return isfinite(x) ? (x - V7_PI) : 0.0f;
}

static inline float2 min_image_v7(
    float x0, float y0, float x1, float y1, float ww, float wh, bool clamp_y
) {
    float dx = x1 - x0;
    if (dx > 0.5f * ww) dx -= ww;
    else if (dx < -0.5f * ww) dx += ww;
    float dy = y1 - y0;
    if (!clamp_y) {
        if (dy > 0.5f * wh) dy -= wh;
        else if (dy < -0.5f * wh) dy += wh;
    }
    return float2(dx, dy);
}

static inline float sample_plane_v7(
    const device float* planes,
    int plane,
    float gx,
    float gy,
    int gw,
    int gh,
    bool clamp_y
) {
    int n = gw * gh;
    int x0 = int(floor(gx));
    int y0 = int(floor(gy));
    float fx = clamp(gx - float(x0), 0.0f, 1.0f);
    float fy = clamp(gy - float(y0), 0.0f, 1.0f);
    int ix0 = ((x0 % gw) + gw) % gw;
    int ix1 = (ix0 + 1) % gw;
    int iy0 = clamp_y ? clamp(y0, 0, gh - 1) : (((y0 % gh) + gh) % gh);
    int iy1 = clamp_y ? clamp(y0 + 1, 0, gh - 1) : ((iy0 + 1) % gh);
    int base = plane * n;
    float v00 = planes[base + iy0 * gw + ix0];
    float v10 = planes[base + iy0 * gw + ix1];
    float v01 = planes[base + iy1 * gw + ix0];
    float v11 = planes[base + iy1 * gw + ix1];
    return mix(mix(v00, v10, fx), mix(v01, v11, fx), fy);
}

static inline float read_f16_param(const device uint* weights_slab, uint base_u32, int idx) {
    uint word = weights_slab[base_u32 + uint(idx >> 1)];
    ushort bits = ((idx & 1) == 0) ? ushort(word & 0xFFFFu) : ushort(word >> 16);
    return float(as_type<half>(bits));
}

static inline void write_f16_pair(device uint* weights_slab, uint base_u32, int pair_idx, float v0, float v1) {
    ushort b0 = as_type<ushort>(half(clamp(v0, -16.0f, 16.0f)));
    ushort b1 = as_type<ushort>(half(clamp(v1, -16.0f, 16.0f)));
    weights_slab[base_u32 + uint(pair_idx)] = uint(b0) | (uint(b1) << 16);
}

static inline float sigmoid_f32(float x) {
    return 1.0f / (1.0f + exp(-clamp(x, -16.0f, 16.0f)));
}

static inline float interact_affinity_msl(
    float4 s_i, float4 k0, float4 k1, float4 k2, float4 k3, float4 s_j
) {
    float4 ks = float4(dot(k0, s_j), dot(k1, s_j), dot(k2, s_j), dot(k3, s_j));
    return clamp(dot(s_i, ks), -2.5f, 2.5f);
}

static inline void cic_footprint_v7(
    float x,
    float y,
    float ww,
    float wh,
    int gw,
    int gh,
    bool clamp_y,
    const device uint* barrier,
    thread uint4& cells,
    thread float4& weights
) {
    float gx = wrap_pos(x, ww) / ww * float(gw) - 0.5f;
    float gy = clamp_y
        ? (clamp(y / wh, 0.0f, 1.0f - 1e-6f) * float(gh) - 0.5f)
        : (wrap_pos(y, wh) / wh * float(gh) - 0.5f);
    int x0 = int(floor(gx));
    int y0 = int(floor(gy));
    float fx = clamp(gx - float(x0), 0.0f, 1.0f);
    float fy = clamp(gy - float(y0), 0.0f, 1.0f);
    int ix0 = ((x0 % gw) + gw) % gw;
    int ix1 = (ix0 + 1) % gw;
    int iy0 = clamp_y ? clamp(y0, 0, gh - 1) : (((y0 % gh) + gh) % gh);
    int iy1 = clamp_y ? clamp(y0 + 1, 0, gh - 1) : ((iy0 + 1) % gh);

    uint c0 = uint(iy0 * gw + ix0);
    uint c1 = uint(iy0 * gw + ix1);
    uint c2 = uint(iy1 * gw + ix0);
    uint c3 = uint(iy1 * gw + ix1);
    float w0 = (barrier[c0] == 0u) ? ((1.0f - fx) * (1.0f - fy)) : 0.0f;
    float w1 = (barrier[c1] == 0u) ? (fx * (1.0f - fy)) : 0.0f;
    float w2 = (barrier[c2] == 0u) ? ((1.0f - fx) * fy) : 0.0f;
    float w3 = (barrier[c3] == 0u) ? (fx * fy) : 0.0f;
    float w_sum = w0 + w1 + w2 + w3;
    if (w_sum > 1e-6f) {
        float inv = 1.0f / w_sum;
        weights = float4(w0, w1, w2, w3) * inv;
        cells = uint4(c0, c1, c2, c3);
    } else {
        weights = float4(0.0f);
        cells = uint4(c0, c1, c2, c3);
        // Mirror CPU 3x3 nearest-open-cell fallback so lysis/spills never drop energy in barrier pockets.
        bool found = false;
        for (int dy = -1; dy <= 1 && !found; ++dy) {
            int ny = y0 + dy;
            if (clamp_y) {
                if (ny < 0 || ny >= gh) continue;
            } else {
                ny = ((ny % gh) + gh) % gh;
            }
            for (int dx = -1; dx <= 1 && !found; ++dx) {
                int nx = (((x0 + dx) % gw) + gw) % gw;
                uint c = uint(ny * gw + nx);
                if (barrier[c] == 0u) {
                    cells.x = c;
                    weights.x = 1.0f;
                    found = true;
                }
            }
        }
    }
}

// Exact analytical signed distance (`sdf <= 0` inside solid barrier) + outward unit normal (nx, ny)
// Mirrors Rust `flife_field::v7::v7_barrier_sdf` identically for both laminar wall sliding and 4K stone rendering.
static inline float3 v7_barrier_sdf_msl(
    float x,
    float y,
    float ww,
    float wh,
    const device uint* cfg_u
) {
    uint layout = cfg_u[CU_LAYOUT_ID];
    if (layout == 0u) return float3(1e9f, 0.0f, 0.0f);

    float gw = float(max(cfg_u[CU_GX], 1u));
    float gh = float(max(cfg_u[CU_GY], 1u));
    float wall_cells = float(max(cfg_u[CU_WALL_THICK], 1u));

    if (layout == 2u) {
        // 5 curved stone baffles with rounded capsule endcaps
        float dim = min(ww, wh);
        float cell_w = ww / gw;
        float half_t = max(wall_cells, 1.5f) * 0.55f * cell_w;
        const float arcs[5][5] = {
            {0.24f, 0.28f, 0.14f, 0.25f, 2.35f},
            {0.76f, 0.27f, 0.15f, 2.15f, 4.25f},
            {0.50f, 0.50f, 0.12f, 0.65f, 2.55f},
            {0.24f, 0.76f, 0.14f, 3.45f, 5.45f},
            {0.76f, 0.75f, 0.14f, 4.85f, 6.75f},
        };
        float best_d = 1e9f;
        float2 best_n = float2(0.0f);
        for (int a = 0; a < 5; ++a) {
            float cx = arcs[a][0] * ww;
            float cy = arcs[a][1] * wh;
            float r_arc = arcs[a][2] * dim;
            float a0 = arcs[a][3];
            float a1 = arcs[a][4];
            float dx = x - cx;
            if (dx > 0.5f * ww) dx -= ww;
            else if (dx < -0.5f * ww) dx += ww;
            float dy = y - cy;
            if (dy > 0.5f * wh) dy -= wh;
            else if (dy < -0.5f * wh) dy += wh;
            float a_mid = 0.5f * (a0 + a1);
            float a_half = 0.5f * (a1 - a0);
            float cm = cos(a_mid);
            float sm = sin(a_mid);
            float lx = dx * cm + dy * sm;
            float ly = -dx * sm + dy * cm;
            float sgn = (ly >= 0.0f) ? 1.0f : -1.0f;
            float ay = fabs(ly);
            float ang = atan2(ay, lx);
            float dist_cl;
            float2 ln;
            if (ang <= a_half) {
                float r = sqrt(lx * lx + ly * ly);
                if (r > 1e-6f) {
                    float diff = r - r_arc;
                    float s = (diff >= 0.0f) ? 1.0f : -1.0f;
                    dist_cl = fabs(diff);
                    ln = float2(s * (lx / r), s * (ly / r));
                } else {
                    dist_cl = r_arc;
                    ln = float2(1.0f, 0.0f);
                }
            } else {
                float ex = r_arc * cos(a_half);
                float ey = sgn * r_arc * sin(a_half);
                float2 rv = float2(lx - ex, ly - ey);
                float r = length(rv);
                if (r > 1e-6f) {
                    dist_cl = r;
                    ln = rv * (1.0f / r);
                } else {
                    dist_cl = 0.0f;
                    ln = float2(cos(a_half), sgn * sin(a_half));
                }
            }
            float sdf = dist_cl - half_t;
            if (sdf < best_d) {
                best_d = sdf;
                best_n = float2(ln.x * cm - ln.y * sm, ln.x * sm + ln.y * cm);
            }
        }
        return float3(best_d, best_n.x, best_n.y);
    }

    // layout == 1: chambers with rounded doorway posts
    float ch_x = float(max(cfg_u[CU_CH_X], 1u));
    float ch_y = float(max(cfg_u[CU_CH_Y], 1u));
    float cell_x = ww / gw;
    float cell_y = wh / gh;
    float half_tx = 0.5f * wall_cells * cell_x;
    float half_ty = 0.5f * wall_cells * cell_y;
    float slit_x = 0.5f * float(cfg_u[CU_SLIT_W]) * cell_x;
    float slit_y = 0.5f * float(cfg_u[CU_SLIT_W]) * cell_y;
    float room_w = ww / ch_x;
    float room_h = wh / ch_y;

    float rx_raw = wrap_pos(x, room_w);
    float ry_raw = wrap_pos(y, room_h);
    float dx_wall = (rx_raw <= 0.5f * room_w) ? rx_raw : (rx_raw - room_w);
    float dy_wall = (ry_raw <= 0.5f * room_h) ? ry_raw : (ry_raw - room_h);

    float dist_slit_y = fabs(ry_raw - 0.5f * room_h);
    float d_vw;
    float2 nv;
    if (dist_slit_y >= slit_y) {
        d_vw = fabs(dx_wall) - half_tx;
        nv = float2((dx_wall >= 0.0f) ? 1.0f : -1.0f, 0.0f);
    } else {
        float dy_p = slit_y - dist_slit_y;
        float sy = (ry_raw >= 0.5f * room_h) ? -1.0f : 1.0f;
        float r = sqrt(dx_wall * dx_wall + dy_p * dy_p);
        d_vw = r - half_tx;
        nv = (r > 1e-6f) ? float2(dx_wall / r, sy * (dy_p / r)) : float2(1.0f, 0.0f);
    }

    float dist_slit_x = fabs(rx_raw - 0.5f * room_w);
    float d_hw;
    float2 nh;
    if (dist_slit_x >= slit_x) {
        d_hw = fabs(dy_wall) - half_ty;
        nh = float2(0.0f, (dy_wall >= 0.0f) ? 1.0f : -1.0f);
    } else {
        float dx_p = slit_x - dist_slit_x;
        float sx = (rx_raw >= 0.5f * room_w) ? -1.0f : 1.0f;
        float r = sqrt(dx_p * dx_p + dy_wall * dy_wall);
        d_hw = r - half_ty;
        nh = (r > 1e-6f) ? float2(sx * (dx_p / r), dy_wall / r) : float2(0.0f, 1.0f);
    }

    return (d_vw <= d_hw) ? float3(d_vw, nv.x, nv.y) : float3(d_hw, nh.x, nh.y);
}

static inline float4 step_pos_sdf_v7(
    float x,
    float y,
    float v_step_x,
    float v_step_y,
    float vx_glide,
    float vy_glide,
    float r0,
    float dt,
    float ww,
    float wh,
    int gw,
    int gh,
    bool clamp_y,
    const device uint* cfg_u,
    const device uint* barrier
) {
    const float eps = 1e-4f;
    float nx = wrap_pos(x + v_step_x * dt, ww);
    float ny;
    if (clamp_y) {
        float raw = y + v_step_y * dt;
        if (raw < eps) {
            vy_glide = max(vy_glide, 0.0f);
            ny = eps;
        } else if (raw > wh - eps) {
            vy_glide = min(vy_glide, 0.0f);
            ny = wh - eps;
        } else {
            ny = raw;
        }
    } else {
        ny = wrap_pos(y + v_step_y * dt, wh);
    }

    float3 s = v7_barrier_sdf_msl(nx, ny, ww, wh, cfg_u);
    float clearance = r0 * 0.75f;
    if (s.x < clearance) {
        float push = clearance - s.x;
        nx = wrap_pos(nx + s.y * push, ww);
        ny = clamp_y ? clamp(ny + s.z * push, eps, wh - eps) : wrap_pos(ny + s.z * push, wh);
        float vn = vx_glide * s.y + vy_glide * s.z;
        if (vn < 0.0f) {
            vx_glide -= vn * s.y;
            vy_glide -= vn * s.z;
        }
        int gx = min(max(int(floor((nx / ww) * float(gw))) % gw, 0), gw - 1);
        int gy = clamp(int(floor((ny / wh) * float(gh))), 0, gh - 1);
        if (barrier[gy * gw + gx] != 0u) {
            nx = x;
            ny = y;
        }
    }
    return float4(nx, ny, vx_glide, vy_glide);
}

// ─── Kernel 1: Zero per-tick accumulators, bins, density & queues ───────────
kernel void v7_zero_tick(
    const device uint* cfg_u      [[buffer(0)]],
    device uint* bin_head         [[buffer(1)]],
    device uint* density_u        [[buffer(2)]],
    device uint* dem_amb          [[buffer(3)]],
    device uint* dem_org          [[buffer(4)]],
    device uint* acc_org          [[buffer(5)]],
    device uint* acc_scent        [[buffer(6)]],
    device uint* queues           [[buffer(7)]],
    uint tid [[thread_position_in_grid]]
) {
    uint cells = cfg_u[CU_GX] * cfg_u[CU_GY];
    uint n_bins = cfg_u[CU_BX] * cfg_u[CU_BY];
    if (tid < n_bins) {
        bin_head[tid] = V7_NO_IDX;
    }
    if (tid < cells) {
        density_u[tid] = 0u;
        dem_amb[tid] = 0u;
        dem_org[tid] = 0u;
        acc_org[tid] = 0u;
        for (int s = 0; s < V7_SCENT; ++s) {
            acc_scent[uint(s) * cells + tid] = 0u;
        }
    }
    if (tid == 0u) {
        queues[Q_DEAD_CNT] = 0u;
        queues[Q_NEXT_CNT] = 0u;
        queues[Q_RES_WSUM] = 0u;
        queues[Q_ID_SEQ] = 0u;
    }
}

// ─── Kernel 2: Build lock-free spatial hash linked list & cell density ──────
kernel void v7_build_bins_and_density(
    const device uint* cfg_u       [[buffer(0)]],
    const device float* cfg_f      [[buffer(1)]],
    const device float4* org_cur   [[buffer(2)]],
    device atomic_uint* bin_head   [[buffer(3)]],
    device uint* org_next          [[buffer(4)]],
    device atomic_uint* density_u  [[buffer(5)]],
    uint tid [[thread_position_in_grid]]
) {
    uint n = cfg_u[CU_N_ORGS];
    if (tid >= n) return;
    float ww = cfg_f[CF_WORLD_W];
    float wh = cfg_f[CF_WORLD_H];
    int gw = int(cfg_u[CU_GX]);
    int gh = int(cfg_u[CU_GY]);
    int bx = int(cfg_u[CU_BX]);
    int by = int(cfg_u[CU_BY]);
    bool clamp_y = (cfg_u[CU_CLAMP_Y] != 0u);

    float4 pv = org_cur[tid * uint(ORG_F4)];
    float x = wrap_pos(pv.x, ww);
    float y = clamp_y ? clamp(pv.y, 0.0f, wh - 1e-5f) : wrap_pos(pv.y, wh);

    int ix = clamp(int(floor((x / ww) * float(bx))), 0, bx - 1);
    int iy = clamp(int(floor((y / wh) * float(by))), 0, by - 1);
    uint b = uint(iy * bx + ix);
    uint prev = atomic_exchange_explicit(&bin_head[b], tid, memory_order_relaxed);
    org_next[tid] = prev;

    int gx = clamp(int(floor((x / ww) * float(gw))), 0, gw - 1);
    int gy = clamp(int(floor((y / wh) * float(gh))), 0, gh - 1);
    atomic_fetch_add_explicit(&density_u[uint(gy * gw + gx)], 1u, memory_order_relaxed);
}

// ─── Kernel 3: Positive Neumann 5-point diffusion (1 substep for plane range) ─
kernel void v7_field_diffuse_step(
    const device uint* cfg_u    [[buffer(0)]],
    const device uint* spec_u   [[buffer(1)]], // [p_start, p_end]
    const device float* spec_f  [[buffer(2)]], // [rx, ry]
    const device uint* barrier  [[buffer(3)]],
    const device float* src     [[buffer(4)]],
    device float* dst           [[buffer(5)]],
    uint tid [[thread_position_in_grid]]
) {
    int gw = int(cfg_u[CU_GX]);
    int gh = int(cfg_u[CU_GY]);
    int cells = gw * gh;
    if (int(tid) >= cells) return;
    bool clamp_y = (cfg_u[CU_CLAMP_Y] != 0u);
    int p_start = int(spec_u[0]);
    int p_end = int(spec_u[1]);
    float rx = spec_f[0];
    float ry = spec_f[1];

    if (barrier[tid] != 0u) {
        for (int p = p_start; p < p_end; ++p) {
            dst[p * cells + int(tid)] = 0.0f;
        }
        return;
    }

    int x = int(tid) % gw;
    int y = int(tid) / gw;
    int xm = (x == 0) ? (gw - 1) : (x - 1);
    int xp = (x + 1 == gw) ? 0 : (x + 1);
    int ym = (y == 0) ? (clamp_y ? -1 : (gh - 1)) : (y - 1);
    int yp = (y + 1 == gh) ? (clamp_y ? -1 : 0) : (y + 1);

    int il = y * gw + xm;
    int ir = y * gw + xp;
    int id = (ym >= 0) ? (ym * gw + x) : -1;
    int iu = (yp >= 0) ? (yp * gw + x) : -1;
    bool bl = (barrier[il] == 0u);
    bool br = (barrier[ir] == 0u);
    bool bd = (id >= 0 && barrier[id] == 0u);
    bool bu = (iu >= 0 && barrier[iu] == 0u);

    for (int p = p_start; p < p_end; ++p) {
        int base = p * cells;
        float u = src[base + int(tid)];
        float flux = 0.0f;
        if (bl) flux += rx * (src[base + il] - u);
        if (br) flux += rx * (src[base + ir] - u);
        if (bd) flux += ry * (src[base + id] - u);
        if (bu) flux += ry * (src[base + iu] - u);
        dst[base + int(tid)] = u + flux;
    }
}

// ─── Kernel 4: Copy plane range dst <- src (ping-pong finish) ───────────────
kernel void v7_copy_planes(
    const device uint* cfg_u   [[buffer(0)]],
    const device uint* spec_u  [[buffer(1)]],
    const device float* src    [[buffer(2)]],
    device float* dst          [[buffer(3)]],
    uint tid [[thread_position_in_grid]]
) {
    int cells = int(cfg_u[CU_GX] * cfg_u[CU_GY]);
    if (int(tid) >= cells) return;
    int p_start = int(spec_u[0]);
    int p_end = int(spec_u[1]);
    for (int p = p_start; p < p_end; ++p) {
        dst[p * cells + int(tid)] = src[p * cells + int(tid)];
    }
}

// ─── Kernel 5: Compute dynamic source positions/weights for current tick ────
kernel void v7_prepare_sources(
    const device uint* cfg_u   [[buffer(0)]],
    const device float* cfg_f  [[buffer(1)]],
    device float4* sources_out [[buffer(2)]], // [cx, cy, weight, 0]
    uint tid [[thread_position_in_grid]]
) {
    if (tid != 0u) return;
    uint count = cfg_u[CU_SRC_CNT];
    if (count == 0u) return;
    ulong seed = (ulong(cfg_u[CU_SEED_LO]) | (ulong(cfg_u[CU_SEED_HI]) << 32))
                 ^ 0x5637535243530007UL;
    ulong tick = (ulong(cfg_u[CU_TICK_LO]) | (ulong(cfg_u[CU_TICK_HI]) << 32)) + 1UL;
    float dt = cfg_f[CF_DT];
    float ww = cfg_f[CF_WORLD_W];
    float wh = cfg_f[CF_WORLD_H];
    bool clamp_y = (cfg_u[CU_CLAMP_Y] != 0u);
    float t_sim = float(tick) * dt;
    float speed = cfg_f[CF_SRC_SPD];
    bool is_oasis = (cfg_u[CU_RES_MODE] == 0u);
    float period = max(cfg_f[CF_OASIS_PERIOD], 1.0f);

    float w_sum = 0.0f;
    for (uint s = 0u; s < count && s < 64u; ++s) {
        PhiloxBlock blk = msl_philox4x64_10(seed, STREAM_SRC_PLACE, ulong(s + 1u), 0UL, LANE_POS_0, 0UL);
        float x0 = half_open_f32(blk.w[0]) * ww;
        float y0 = half_open_f32(blk.w[1]) * wh;
        float ang = half_open_f32(blk.w[2]) * V7_TAU;
        float omega = 0.08f + 0.12f * half_open_f32(blk.w[3]);
        float dx = speed * t_sim * cos(ang) + (speed * 8.0f) * sin(omega * t_sim);
        float dy = speed * t_sim * sin(ang) + (speed * 8.0f) * cos(omega * t_sim * 0.7f);
        float cx = wrap_pos(x0 + dx, ww);
        float cy;
        if (clamp_y) {
            float m = wh * 0.10f;
            float span = max(wh - 2.0f * m, 1.0f);
            float raw = wrap_pos(y0 + dy, 2.0f * span);
            cy = m + ((raw <= span) ? raw : (2.0f * span - raw));
        } else {
            cy = wrap_pos(y0 + dy, wh);
        }
        float pw = 1.0f;
        if (is_oasis) {
            float phi = float(s) / float(count);
            float sv = max(sin(V7_TAU * (t_sim / period + phi)), 0.0f);
            pw = sv * sv;
        }
        w_sum += pw;
        sources_out[s] = float4(cx, cy, pw, 0.0f);
    }
    float inv = (w_sum > 1e-8f) ? (1.0f / w_sum) : (1.0f / float(count));
    for (uint s = 0u; s < count && s < 64u; ++s) {
        float4 v = sources_out[s];
        v.z = (w_sum > 1e-8f) ? (v.z * inv) : inv;
        sources_out[s] = v;
    }
}

// ─── Kernel 6a: Decay planes + compute non-sunlight resource weights ────────
kernel void v7_decay_and_weights(
    const device uint* cfg_u     [[buffer(0)]],
    const device float* cfg_f    [[buffer(1)]],
    const device uint* barrier   [[buffer(2)]],
    const device float4* sources [[buffer(3)]],
    device float* field_cur      [[buffer(4)]],
    device float* res_weights    [[buffer(5)]],
    device atomic_uint* queues   [[buffer(6)]],
    uint tid [[thread_position_in_grid]],
    uint lid [[thread_index_in_simdgroup]]
) {
    int gw = int(cfg_u[CU_GX]);
    int gh = int(cfg_u[CU_GY]);
    int cells = gw * gh;
    float w_cell = 0.0f;
    if (int(tid) < cells) {
        if (barrier[tid] != 0u) {
            for (int p = 0; p < V7_PLANES; ++p) field_cur[p * cells + int(tid)] = 0.0f;
            res_weights[tid] = 0.0f;
        } else {
            field_cur[PLANE_E_AMB * cells + int(tid)] =
                max(field_cur[PLANE_E_AMB * cells + int(tid)] * cfg_f[CF_KEEP_AMB], 0.0f);
            field_cur[PLANE_E_ORG * cells + int(tid)] =
                max(field_cur[PLANE_E_ORG * cells + int(tid)] * cfg_f[CF_KEEP_ORG], 0.0f);
            float ks_s = cfg_f[CF_KEEP_SCENT_S];
            float ks_l = cfg_f[CF_KEEP_SCENT_L];
            field_cur[(PLANE_SCENT0 + 0) * cells + int(tid)] *= ks_s;
            field_cur[(PLANE_SCENT0 + 1) * cells + int(tid)] *= ks_s;
            field_cur[(PLANE_SCENT0 + 2) * cells + int(tid)] *= ks_l;
            field_cur[(PLANE_SCENT0 + 3) * cells + int(tid)] *= ks_l;

            uint res_mode = cfg_u[CU_RES_MODE];
            uint src_cnt = cfg_u[CU_SRC_CNT];
            if (res_mode != 2u) {
                if (res_mode == 3u || src_cnt == 0u) {
                    w_cell = 1.0f;
                } else {
                    float ww = cfg_f[CF_WORLD_W];
                    float wh = cfg_f[CF_WORLD_H];
                    bool clamp_y = (cfg_u[CU_CLAMP_Y] != 0u);
                    int x = int(tid) % gw;
                    int y = int(tid) / gw;
                    float px = (float(x) + 0.5f) * (ww / float(gw));
                    float py = (float(y) + 0.5f) * (wh / float(gh));
                    float sigma = max(cfg_f[CF_SRC_RAD], 1.0f);
                    float inv_2s2 = 0.5f / (sigma * sigma);
                    float cut2 = 9.0f * sigma * sigma;
                    float s_val = 0.0f;
                    float chem_scale = 18.0f * cfg_f[CF_POWER_AREA] * cfg_f[CF_DT];
                    for (uint s = 0u; s < src_cnt && s < 64u; ++s) {
                        float4 sc = sources[s];
                        if (sc.z <= 0.0f) continue;
                        float2 dd = min_image_v7(sc.x, sc.y, px, py, ww, wh, clamp_y);
                        float d2 = dot(dd, dd);
                        if (d2 < cut2) {
                            float ev = sc.z * exp(-d2 * inv_2s2);
                            s_val += ev;
                            int ch = int(s & 3u);
                            float sgn = ((s & 4u) == 0u) ? 1.0f : -1.0f;
                            field_cur[(PLANE_SCENT0 + ch) * cells + int(tid)] += (chem_scale * ev) * sgn;
                        }
                    }
                    w_cell = s_val;
                }
            }
            res_weights[tid] = w_cell;
        }
    }
    float sg_sum = simd_sum(w_cell);
    if (lid == 0u && sg_sum > 0.0f) {
        atomic_add_f32(&queues[Q_RES_WSUM], sg_sum);
    }
}

// ─── Kernel 6b: Column-scan Beer-Lambert canopy sunlight weights ────────────
kernel void v7_sunlight_weights(
    const device uint* cfg_u     [[buffer(0)]],
    const device float* cfg_f    [[buffer(1)]],
    const device uint* barrier   [[buffer(2)]],
    const device uint* density_u [[buffer(3)]],
    device float* res_weights    [[buffer(4)]],
    device atomic_uint* queues   [[buffer(5)]],
    uint x [[thread_position_in_grid]],
    uint lid [[thread_index_in_simdgroup]]
) {
    int gw = int(cfg_u[CU_GX]);
    int gh = int(cfg_u[CU_GY]);
    float col_sum = 0.0f;
    if (int(x) < gw) {
        float k_shade = max(cfg_f[CF_CANOPY], 0.0f);
        float bg = clamp(cfg_f[CF_BG_FRAC], 0.0f, 1.0f);
        float depth = 0.0f;
        for (int y = 0; y < gh; ++y) {
            int idx = y * gw + int(x);
            if (barrier[idx] != 0u) {
                res_weights[idx] = 0.0f;
                depth += 4.0f;
                continue;
            }
            float trans = exp(-k_shade * depth);
            float y_frac = (float(y) + 0.5f) / float(gh);
            float top_t = clamp(y_frac / 0.08f, 0.0f, 1.0f);
            float top_soft = top_t * top_t * (3.0f - 2.0f * top_t);
            float photic = top_soft * exp(-0.75f * max(y_frac - 0.06f, 0.0f));
            float w = bg * 0.15f + (1.0f - bg * 0.15f) * trans * photic;
            res_weights[idx] = w;
            col_sum += w;
            depth += float(density_u[idx]) * 0.12f + 0.005f;
        }
    }
    float sg_sum = simd_sum(col_sum);
    if (lid == 0u && sg_sum > 0.0f) {
        atomic_add_f32(&queues[Q_RES_WSUM], sg_sum);
    }
}

// ─── Kernel 7: Exact C.17 normalized primary energy injection ───────────────
kernel void v7_field_inject(
    const device uint* cfg_u     [[buffer(0)]],
    const device float* cfg_f    [[buffer(1)]],
    const device uint* barrier   [[buffer(2)]],
    const device float* res_w    [[buffer(3)]],
    const device uint* queues    [[buffer(4)]],
    device float* field_cur      [[buffer(5)]],
    uint tid [[thread_position_in_grid]]
) {
    int cells = int(cfg_u[CU_GX] * cfg_u[CU_GY]);
    if (int(tid) >= cells || barrier[tid] != 0u) return;

    float total_power = cfg_f[CF_POWER_AREA] * cfg_f[CF_WORLD_W] * cfg_f[CF_WORLD_H] * cfg_f[CF_DT];
    if (total_power <= 0.0f) return;

    float w_sum = as_type<float>(queues[Q_RES_WSUM]);
    uint res_mode = cfg_u[CU_RES_MODE];
    float open_c = float(max(cfg_u[CU_OPEN_CELLS], 1u));
    float w = res_w[tid];
    float w_tot = w_sum;

    if ((res_mode == 0u || res_mode == 1u) && cfg_u[CU_SRC_CNT] > 0u) {
        float bg = clamp(cfg_f[CF_BG_FRAC], 0.0f, 1.0f);
        float bg_per_cell = (w_sum > 1e-12f)
            ? ((bg / max(1.0f - bg, 1e-6f)) * (w_sum / open_c))
            : 1.0f;
        w += bg_per_cell;
        w_tot = w_sum + bg_per_cell * open_c;
    }
    if (w_tot > 1e-12f && w > 0.0f) {
        field_cur[PLANE_E_AMB * cells + int(tid)] += (w * (total_power / w_tot));
    }
    if (res_mode == 2u) {
        int gw = int(cfg_u[CU_GX]);
        int gh = int(cfg_u[CU_GY]);
        int y = int(tid) / gw;
        float yf = (float(y) + 0.5f) / float(gh);
        float amp = 0.45f * cfg_f[CF_DT];
        field_cur[(PLANE_SCENT0 + 0) * cells + int(tid)] += amp * max(1.0f - yf * 2.5f, 0.0f);
        field_cur[(PLANE_SCENT0 + 1) * cells + int(tid)] += amp * max(1.0f - abs(yf - 0.45f) * 3.0f, 0.0f);
        field_cur[(PLANE_SCENT0 + 2) * cells + int(tid)] += amp * max((yf - 0.55f) * 2.2f, 0.0f);
    }
}

// ─── Kernel 8: Phase 1 — Directional Sensing + 32->H->16 Brain + Uptake Demand ─
kernel void v7_phase1_sense_brain_demand(
    const device uint* cfg_u         [[buffer(0)]],
    const device float* cfg_f        [[buffer(1)]],
    const device float* field_cur    [[buffer(2)]],
    const device uint* barrier       [[buffer(3)]],
    const device uint* bin_head      [[buffer(4)]],
    const device uint* org_next      [[buffer(5)]],
    const device float4* org_cur     [[buffer(6)]],
    const device uint4* meta_cur     [[buffer(7)]],
    const device uint* weights_slab  [[buffer(8)]],
    device float4* p1_f4             [[buffer(9)]],
    device uint4* p1_u4              [[buffer(10)]],
    device atomic_uint* dem_amb      [[buffer(11)]],
    device atomic_uint* dem_org      [[buffer(12)]],
    uint i [[thread_position_in_grid]]
) {
    uint n = cfg_u[CU_N_ORGS];
    if (i >= n) return;

    float ww = cfg_f[CF_WORLD_W];
    float wh = cfg_f[CF_WORLD_H];
    int gw = int(cfg_u[CU_GX]);
    int gh = int(cfg_u[CU_GY]);
    int bx = int(cfg_u[CU_BX]);
    int by = int(cfg_u[CU_BY]);
    bool clamp_y = (cfg_u[CU_CLAMP_Y] != 0u);
    float r0 = cfg_f[CF_R0];
    float r_int = cfg_f[CF_R_INT];
    float r_int2 = r_int * r_int;
    float r_quad = 2.6f * r0;
    float r_mate2 = (2.8f * r0) * (2.8f * r0);

    uint base_o = i * uint(ORG_F4);
    uint base_m = i * uint(META_U4);
    float4 pv = org_cur[base_o + 0u];
    float4 he = org_cur[base_o + 1u]; // heading, energy, last_de, last_bite
    float4 st = org_cur[base_o + 2u];
    float4 gi = org_cur[base_o + 4u];
    uint4 m1 = meta_cur[base_m + 1u]; // gen, age, cd, gslot

    float cos_h = cos(he.x);
    float sin_h = sin(he.x);
    int ix0 = ((int(floor((pv.x / ww) * float(bx))) % bx) + bx) % bx;
    int iy0 = clamp_y
        ? clamp(int(floor((pv.y / wh) * float(by))), 0, by - 1)
        : (((int(floor((pv.y / wh) * float(by))) % by) + by) % by);

    uint kin_cnt = 0u;
    uint nonkin_cnt = 0u;
    float2 kin_g = float2(0.0f);
    float2 nonkin_g = float2(0.0f);
    float q_ax_sum = 0.0f;
    float q_diag_sum = 0.0f;
    float wq_sum = 0.0f;
    float4 s_sum = float4(0.0f);
    float4 s_grad_fwd = float4(0.0f);
    float w_nb_sum = 0.0f;
    uint best_m = V7_NO_IDX;
    float best_m_d2 = r_mate2;

    for (int dy_b = -1; dy_b <= 1; ++dy_b) {
        int ny = iy0 + dy_b;
        if (clamp_y) {
            if (ny < 0 || ny >= by) continue;
        } else {
            ny = (ny + by) % by;
        }
        for (int dx_b = -1; dx_b <= 1; ++dx_b) {
            int nx = (ix0 + dx_b + bx) % bx;
            uint j = bin_head[uint(ny * bx + nx)];
            uint scanned = 0u;
            while (j != V7_NO_IDX && scanned < V7_MAX_SCAN) {
                scanned++;
                if (j != i) {
                    uint jb = j * uint(ORG_F4);
                    float4 pv_j = org_cur[jb + 0u];
                    float2 dd = min_image_v7(pv.x, pv.y, pv_j.x, pv_j.y, ww, wh, clamp_y);
                    float d2 = dot(dd, dd);
                    if (d2 < r_int2 && d2 > 1e-12f) {
                        float d = sqrt(d2);
                        float2 u = dd * (1.0f / d);
                        float w = max(1.0f - d / r_int, 0.0f);
                        float4 gj = org_cur[jb + 4u];
                        float4 sj = org_cur[jb + 2u];
                        float q_kin = dot(gi, gj);
                        if (d < 2.2f * r0) {
                            if (q_kin > 0.45f) kin_cnt++;
                            else nonkin_cnt++;
                        }
                        if (q_kin > 0.45f) kin_g += w * u;
                        else nonkin_g += w * u;
                        if (q_kin > 0.35f && d2 < best_m_d2) {
                            best_m_d2 = d2;
                            best_m = j;
                        }
                        float fwd_proj = u.x * cos_h + u.y * sin_h;
                        float lat_proj = -u.x * sin_h + u.y * cos_h;
                        if (d < r_quad) {
                            float wq = max(1.0f - d / r_quad, 0.0f);
                            q_ax_sum += wq * (fwd_proj * fwd_proj - lat_proj * lat_proj);
                            q_diag_sum += wq * (2.0f * fwd_proj * lat_proj);
                            wq_sum += wq;
                        }
                        w_nb_sum += w;
                        s_sum += w * sj;
                        s_grad_fwd += (w * fwd_proj) * (sj - st);
                    }
                }
                j = org_next[j];
            }
        }
    }

    float q_ax = clamp(q_ax_sum / (wq_sum + 1.0f), -1.0f, 1.0f);
    float q_diag = clamp(q_diag_sum / (wq_sum + 1.0f), -1.0f, 1.0f);
    float4 s_nb = (w_nb_sum > 1e-6f) ? (s_sum / w_nb_sum) : st;
    float4 s_gf = (w_nb_sum > 1e-6f) ? clamp(s_grad_fwd / w_nb_sum, -1.0f, 1.0f) : float4(0.0f);

    // Crisp two-scale morphogen & energy sensing (cell-scale fine + macro rings/moats)
    float gx_f = wrap_pos(pv.x, ww) / ww * float(gw) - 0.5f;
    float gy_f = clamp_y
        ? (clamp(pv.y / wh, 0.0f, 1.0f - 1e-6f) * float(gh) - 0.5f)
        : (wrap_pos(pv.y, wh) / wh * float(gh) - 0.5f);
    float e_amb = sample_plane_v7(field_cur, PLANE_E_AMB, gx_f, gy_f, gw, gh, clamp_y);
    float e_org = sample_plane_v7(field_cur, PLANE_E_ORG, gx_f, gy_f, gw, gh, clamp_y);
    float sc0 = sample_plane_v7(field_cur, PLANE_SCENT0 + 0, gx_f, gy_f, gw, gh, clamp_y);
    float sc1 = sample_plane_v7(field_cur, PLANE_SCENT0 + 1, gx_f, gy_f, gw, gh, clamp_y);
    float sc2 = sample_plane_v7(field_cur, PLANE_SCENT0 + 2, gx_f, gy_f, gw, gh, clamp_y);
    float sc3 = sample_plane_v7(field_cur, PLANE_SCENT0 + 3, gx_f, gy_f, gw, gh, clamp_y);

    // Center-surround radial contrast (Laplacian) of long morphogens M_2, M_3 at ring r = 6
    float lap2 = sc2 - 0.25f * (
        sample_plane_v7(field_cur, PLANE_SCENT0 + 2, gx_f + 6.0f, gy_f, gw, gh, clamp_y)
      + sample_plane_v7(field_cur, PLANE_SCENT0 + 2, gx_f - 6.0f, gy_f, gw, gh, clamp_y)
      + sample_plane_v7(field_cur, PLANE_SCENT0 + 2, gx_f, gy_f + 6.0f, gw, gh, clamp_y)
      + sample_plane_v7(field_cur, PLANE_SCENT0 + 2, gx_f, gy_f - 6.0f, gw, gh, clamp_y)
    );
    float lap3 = sc3 - 0.25f * (
        sample_plane_v7(field_cur, PLANE_SCENT0 + 3, gx_f + 6.0f, gy_f, gw, gh, clamp_y)
      + sample_plane_v7(field_cur, PLANE_SCENT0 + 3, gx_f - 6.0f, gy_f, gw, gh, clamp_y)
      + sample_plane_v7(field_cur, PLANE_SCENT0 + 3, gx_f, gy_f + 6.0f, gw, gh, clamp_y)
      + sample_plane_v7(field_cur, PLANE_SCENT0 + 3, gx_f, gy_f - 6.0f, gw, gh, clamp_y)
    );

    float4 k0_s = org_cur[base_o + 5u];
    float4 k1_s = org_cur[base_o + 6u];
    float4 k2_s = org_cur[base_o + 7u];
    float4 k3_s = org_cur[base_o + 8u];
    float4 pref_raw = st.x * k0_s + st.y * k1_s + st.z * k2_s + st.w * k3_s;
    float2 p_short = pref_raw.xy * (1.0f / max(length(pref_raw.xy), 0.5f));
    float2 p_long  = pref_raw.zw * (1.0f / max(length(pref_raw.zw), 0.5f));

    float2 e_grad = float2(0.0f);
    const float e_steps[2] = {1.5f, 6.0f};
    const float e_wts[2]   = {0.55f, 0.45f};
    for (int sc = 0; sc < 2; ++sc) {
        float stp = e_steps[sc];
        float inv_span = 0.5f / stp;
        float ex_p = sample_plane_v7(field_cur, PLANE_E_AMB, gx_f + stp, gy_f, gw, gh, clamp_y)
                   + sample_plane_v7(field_cur, PLANE_E_ORG, gx_f + stp, gy_f, gw, gh, clamp_y);
        float ex_m = sample_plane_v7(field_cur, PLANE_E_AMB, gx_f - stp, gy_f, gw, gh, clamp_y)
                   + sample_plane_v7(field_cur, PLANE_E_ORG, gx_f - stp, gy_f, gw, gh, clamp_y);
        float ey_p = sample_plane_v7(field_cur, PLANE_E_AMB, gx_f, gy_f + stp, gw, gh, clamp_y)
                   + sample_plane_v7(field_cur, PLANE_E_ORG, gx_f, gy_f + stp, gw, gh, clamp_y);
        float ey_m = sample_plane_v7(field_cur, PLANE_E_AMB, gx_f, gy_f - stp, gw, gh, clamp_y)
                   + sample_plane_v7(field_cur, PLANE_E_ORG, gx_f, gy_f - stp, gw, gh, clamp_y);
        e_grad += e_wts[sc] * float2(ex_p - ex_m, ey_p - ey_m) * inv_span;
    }

    float2 short_grad = float2(0.0f);
    const float s_steps[2] = {1.5f, 4.0f};
    const float s_wts[2]   = {0.60f, 0.40f};
    for (int sc = 0; sc < 2; ++sc) {
        float stp = s_steps[sc];
        float inv_span = 0.5f / stp;
        float xp = p_short.x * sample_plane_v7(field_cur, PLANE_SCENT0 + 0, gx_f + stp, gy_f, gw, gh, clamp_y)
                 + p_short.y * sample_plane_v7(field_cur, PLANE_SCENT0 + 1, gx_f + stp, gy_f, gw, gh, clamp_y);
        float xm = p_short.x * sample_plane_v7(field_cur, PLANE_SCENT0 + 0, gx_f - stp, gy_f, gw, gh, clamp_y)
                 + p_short.y * sample_plane_v7(field_cur, PLANE_SCENT0 + 1, gx_f - stp, gy_f, gw, gh, clamp_y);
        float yp = p_short.x * sample_plane_v7(field_cur, PLANE_SCENT0 + 0, gx_f, gy_f + stp, gw, gh, clamp_y)
                 + p_short.y * sample_plane_v7(field_cur, PLANE_SCENT0 + 1, gx_f, gy_f + stp, gw, gh, clamp_y);
        float ym = p_short.x * sample_plane_v7(field_cur, PLANE_SCENT0 + 0, gx_f, gy_f - stp, gw, gh, clamp_y)
                 + p_short.y * sample_plane_v7(field_cur, PLANE_SCENT0 + 1, gx_f, gy_f - stp, gw, gh, clamp_y);
        short_grad += s_wts[sc] * float2(xp - xm, yp - ym) * inv_span;
    }

    float2 long_grad = float2(0.0f);
    const float l_steps[2] = {3.0f, 10.0f};
    const float l_wts[2]   = {0.55f, 0.45f};
    for (int sc = 0; sc < 2; ++sc) {
        float stp = l_steps[sc];
        float inv_span = 0.5f / stp;
        float xp = p_long.x * sample_plane_v7(field_cur, PLANE_SCENT0 + 2, gx_f + stp, gy_f, gw, gh, clamp_y)
                 + p_long.y * sample_plane_v7(field_cur, PLANE_SCENT0 + 3, gx_f + stp, gy_f, gw, gh, clamp_y);
        float xm = p_long.x * sample_plane_v7(field_cur, PLANE_SCENT0 + 2, gx_f - stp, gy_f, gw, gh, clamp_y)
                 + p_long.y * sample_plane_v7(field_cur, PLANE_SCENT0 + 3, gx_f - stp, gy_f, gw, gh, clamp_y);
        float yp = p_long.x * sample_plane_v7(field_cur, PLANE_SCENT0 + 2, gx_f, gy_f + stp, gw, gh, clamp_y)
                 + p_long.y * sample_plane_v7(field_cur, PLANE_SCENT0 + 3, gx_f, gy_f + stp, gw, gh, clamp_y);
        float ym = p_long.x * sample_plane_v7(field_cur, PLANE_SCENT0 + 2, gx_f, gy_f - stp, gw, gh, clamp_y)
                 + p_long.y * sample_plane_v7(field_cur, PLANE_SCENT0 + 3, gx_f, gy_f - stp, gw, gh, clamp_y);
        long_grad += l_wts[sc] * float2(xp - xm, yp - ym) * inv_span;
    }

    // 32 rotationally invariant body-frame inputs
    float dt = cfg_f[CF_DT];
    float age_s = float(m1.y) * dt;
    float e_scale = 1.0f / (e_amb + e_org + 0.08f);
    float inp[V7_INPUT_LEN];
    inp[0]  = tanh(he.y / 6.0f);
    inp[1]  = tanh(age_s / 80.0f);
    inp[2]  = tanh(he.z * 4.0f);
    inp[3]  = tanh(float(kin_cnt + nonkin_cnt) / 6.0f);
    inp[4]  = st.x; inp[5] = st.y; inp[6] = st.z; inp[7] = st.w;
    inp[8]  = tanh(e_amb * 2.0f);
    inp[9]  = tanh(e_org * 2.0f);
    inp[10] = tanh(sc0 * 1.5f);
    inp[11] = tanh(sc1 * 1.5f);
    inp[12] = tanh(sc2 * 1.5f);
    inp[13] = tanh(sc3 * 1.5f);
    inp[14] = tanh(lap2 * 2.5f);
    inp[15] = tanh(lap3 * 2.5f);
    inp[16] = tanh((e_grad.x * cos_h + e_grad.y * sin_h) * e_scale * 4.0f);
    inp[17] = tanh((-e_grad.x * sin_h + e_grad.y * cos_h) * e_scale * 4.0f);
    inp[18] = tanh((kin_g.x * cos_h + kin_g.y * sin_h) * 0.5f);
    inp[19] = tanh((-kin_g.x * sin_h + kin_g.y * cos_h) * 0.5f);
    inp[20] = tanh((nonkin_g.x * cos_h + nonkin_g.y * sin_h) * 0.5f);
    inp[21] = tanh((-nonkin_g.x * sin_h + nonkin_g.y * cos_h) * 0.5f);
    inp[22] = q_ax;
    inp[23] = q_diag;
    inp[24] = s_nb.x; inp[25] = s_nb.y; inp[26] = s_nb.z; inp[27] = s_nb.w;
    inp[28] = s_gf.x; inp[29] = s_gf.y; inp[30] = s_gf.z; inp[31] = s_gf.w;

    float raw[V7_RAW_OUT_LEN];
    if (cfg_u[CU_VARIANT] == 1u) {
        for (int o = 0; o < V7_RAW_OUT_LEN; ++o) raw[o] = 0.0f;
    } else {
        int H = int(cfg_u[CU_HIDDEN]);
        int params = int(cfg_u[CU_PARAMS]);
        uint base_w = m1.w * uint((params + 1) >> 1);
        int off_b1 = V7_INPUT_LEN * H;
        int off_w2 = off_b1 + H;
        int off_b2 = off_w2 + H * V7_RAW_OUT_LEN;
        float hid[48];
        for (int j = 0; j < H; ++j) {
            float acc = read_f16_param(weights_slab, base_w, off_b1 + j);
            int row = j * V7_INPUT_LEN;
            for (int k = 0; k < V7_INPUT_LEN; ++k) {
                acc += read_f16_param(weights_slab, base_w, row + k) * inp[k];
            }
            hid[j] = tanh(clamp(acc, -16.0f, 16.0f));
        }
        for (int o = 0; o < V7_RAW_OUT_LEN; ++o) {
            float acc = read_f16_param(weights_slab, base_w, off_b2 + o);
            int row = off_w2 + o * H;
            for (int j = 0; j < H; ++j) {
                acc += read_f16_param(weights_slab, base_w, row + j) * hid[j];
            }
            raw[o] = acc;
        }
    }

    // Decode 16 linear actions (C.11)
    float thrust_fwd = tanh(clamp(raw[0], -12.0f, 12.0f));
    float thrust_lat = tanh(clamp(raw[1], -12.0f, 12.0f));
    float torque     = tanh(clamp(raw[2], -12.0f, 12.0f));
    float cr_s       = tanh(clamp(raw[3], -12.0f, 12.0f));
    float cc_s       = tanh(clamp(raw[4], -12.0f, 12.0f));
    float cr_l       = tanh(clamp(raw[5], -12.0f, 12.0f));
    float cc_l       = tanh(clamp(raw[6], -12.0f, 12.0f));
    float adhesion   = tanh(clamp(raw[7], -12.0f, 12.0f));
    float aniso_mem  = tanh(clamp(raw[8], -12.0f, 12.0f));
    float share_gate = sigmoid_f32(raw[9]);
    float bite_gate  = sigmoid_f32(raw[10]);
    float repro_gate = sigmoid_f32(raw[11] + 0.5f);
    float4 s_drive   = float4(
        tanh(clamp(raw[12], -12.0f, 12.0f)),
        tanh(clamp(raw[13], -12.0f, 12.0f)),
        tanh(clamp(raw[14], -12.0f, 12.0f)),
        tanh(clamp(raw[15], -12.0f, 12.0f))
    );

    // Exact SO(2)-equivariant neural field-following + chiral contour glide
    float sg_n = length(short_grad);
    float2 gs = (sg_n > 1e-6f) ? (short_grad * (tanh(sg_n * 2.5f) / sg_n)) : float2(0.0f);
    float lg_n = length(long_grad);
    float2 gl = (lg_n > 1e-6f) ? (long_grad * (tanh(lg_n * 3.5f) / lg_n)) : float2(0.0f);
    float chem_spd = cfg_f[CF_CHEM_SPD];
    float2 v_chem = chem_spd * (
        0.55f * float2(cr_s * gs.x - cc_s * gs.y, cr_s * gs.y + cc_s * gs.x)
      + 0.65f * float2(cr_l * gl.x - cc_l * gl.y, cr_l * gl.y + cc_l * gl.x)
    );
    float vc_n = length(v_chem);
    if (vc_n > chem_spd && vc_n > 1e-6f) {
        v_chem *= (chem_spd / vc_n);
    }

    float s_rate = cfg_f[CF_STATE_RATE];
    float4 s_target = 0.72f * s_drive + 0.28f * s_nb;
    float4 s_next = (cfg_u[CU_EXCITE_EN] != 0u)
        ? clamp(mix(st, s_target, s_rate), -1.0f, 1.0f)
        : st;

    // Phase 2a: Two-pass uptake demand with cooperative junctional sealing + diffusion occlusion
    float cap_amb = cfg_f[CF_UPTAKE_CAP];
    float graze_eff = max(1.0f - 0.25f * bite_gate, 0.65f);
    uint tot_cnt = kin_cnt + nonkin_cnt;
    float surf_acc = (kin_cnt == 0u)
        ? 0.36f
        : ((tot_cnt <= 4u) ? 1.0f : (1.0f / (1.0f + max(cfg_f[CF_CROWD_PEN], 0.0f) * float(tot_cnt - 4u))));

    uint4 fp_cells;
    float4 fp_w;
    cic_footprint_v7(pv.x, pv.y, ww, wh, gw, gh, clamp_y, barrier, fp_cells, fp_w);
    float e_amb_loc = max(
        fp_w.x * field_cur[PLANE_E_AMB * (gw * gh) + int(fp_cells.x)]
      + fp_w.y * field_cur[PLANE_E_AMB * (gw * gh) + int(fp_cells.y)]
      + fp_w.z * field_cur[PLANE_E_AMB * (gw * gh) + int(fp_cells.z)]
      + fp_w.w * field_cur[PLANE_E_AMB * (gw * gh) + int(fp_cells.w)],
        0.0f
    );
    float km_amb = max(cfg_f[CF_UPTAKE_KM], 1e-4f);
    float mm_amb = e_amb_loc / (e_amb_loc + km_amb);
    float4 sc_loc = float4(sc0, sc1, sc2, sc3);
    float compat = dot(gi, sc_loc);
    float sc_norm = length(sc_loc);
    float match_c = (sc_norm > 1e-4f) ? (compat / max(sc_norm, 0.35f)) : 0.0f;
    float niche_eff = clamp(0.68f + 0.42f * match_c, 0.18f, 1.15f);
    float halo_tox = cfg_f[CF_HALO_TOX];
    float tox_rate = (halo_tox > 0.0f && compat < -0.25f)
        ? min(halo_tox * (-compat - 0.25f), 3.5f * halo_tox)
        : 0.0f;

    float da = max(cap_amb * dt * graze_eff * niche_eff * surf_acc * mm_amb, 0.0f);
    float dorg = max(cap_amb * cfg_f[CF_ORG_UP_MULT] * dt, 0.0f);
    if (fp_w.x > 0.0f) { atomic_add_f32(&dem_amb[fp_cells.x], da * fp_w.x); atomic_add_f32(&dem_org[fp_cells.x], dorg * fp_w.x); }
    if (fp_w.y > 0.0f) { atomic_add_f32(&dem_amb[fp_cells.y], da * fp_w.y); atomic_add_f32(&dem_org[fp_cells.y], dorg * fp_w.y); }
    if (fp_w.z > 0.0f) { atomic_add_f32(&dem_amb[fp_cells.z], da * fp_w.z); atomic_add_f32(&dem_org[fp_cells.z], dorg * fp_w.z); }
    if (fp_w.w > 0.0f) { atomic_add_f32(&dem_amb[fp_cells.w], da * fp_w.w); atomic_add_f32(&dem_org[fp_cells.w], dorg * fp_w.w); }

    uint pb = i * uint(P1_F4);
    uint pu = i * uint(P1_U4);
    p1_f4[pb + 0u] = float4(thrust_fwd, thrust_lat, torque, adhesion);
    p1_f4[pb + 1u] = float4(share_gate, bite_gate, repro_gate, aniso_mem);
    p1_f4[pb + 2u] = s_next;
    p1_f4[pb + 3u] = float4(v_chem.x, v_chem.y, da, dorg);
    p1_f4[pb + 4u] = fp_w;
    p1_f4[pb + 6u] = float4(0.0f, 0.0f, 0.0f, he.y); // pre_tick_e in .w
    p1_f4[pb + 8u] = float4(tox_rate, 0.0f, 0.0f, 0.0f);
    p1_u4[pu + 0u] = fp_cells;
    p1_u4[pu + 1u] = uint4(tot_cnt, kin_cnt, best_m, 0u);
}

// ─── Kernel 9: Compute cell grant ratios & debit field (INV-04 exact) ───────
kernel void v7_phase2_ratios(
    const device uint* cfg_u    [[buffer(0)]],
    const device uint* dem_amb  [[buffer(1)]],
    const device uint* dem_org  [[buffer(2)]],
    device float* field_cur     [[buffer(3)]],
    device float* grant_amb     [[buffer(4)]],
    device float* grant_org     [[buffer(5)]],
    uint tid [[thread_position_in_grid]]
) {
    int cells = int(cfg_u[CU_GX] * cfg_u[CU_GY]);
    if (int(tid) >= cells) return;
    float da = as_type<float>(dem_amb[tid]);
    float dorg = as_type<float>(dem_org[tid]);
    float avail_a = field_cur[PLANE_E_AMB * cells + int(tid)];
    float avail_o = field_cur[PLANE_E_ORG * cells + int(tid)];
    float ga = (da > 1e-12f) ? min(avail_a / da, 1.0f) : 0.0f;
    float go = (dorg > 1e-12f) ? min(avail_o / dorg, 1.0f) : 0.0f;
    grant_amb[tid] = ga;
    grant_org[tid] = go;
    if (da > 1e-12f) field_cur[PLANE_E_AMB * cells + int(tid)] = max(avail_a - da * ga, 0.0f);
    if (dorg > 1e-12f) field_cur[PLANE_E_ORG * cells + int(tid)] = max(avail_o - dorg * go, 0.0f);
}

// ─── Kernel 10: Commit state `s`, contacts & granted energy to org_cur ──────
kernel void v7_phase2b_commit(
    const device uint* cfg_u     [[buffer(0)]],
    const device float* grant_a  [[buffer(1)]],
    const device float* grant_o  [[buffer(2)]],
    const device float4* p1_f4   [[buffer(3)]],
    const device uint4* p1_u4    [[buffer(4)]],
    device float4* org_cur       [[buffer(5)]],
    device uint4* meta_cur       [[buffer(6)]],
    uint i [[thread_position_in_grid]]
) {
    if (i >= cfg_u[CU_N_ORGS]) return;
    uint ob = i * uint(ORG_F4);
    uint mb = i * uint(META_U4);
    uint pb = i * uint(P1_F4);
    uint pu = i * uint(P1_U4);

    float4 req = p1_f4[pb + 3u];
    float4 fw  = p1_f4[pb + 4u];
    uint4 fc   = p1_u4[pu + 0u];
    uint4 cnt  = p1_u4[pu + 1u];

    float gain = 0.0f;
    if (fw.x > 0.0f) gain += req.z * fw.x * grant_a[fc.x] + req.w * fw.x * grant_o[fc.x];
    if (fw.y > 0.0f) gain += req.z * fw.y * grant_a[fc.y] + req.w * fw.y * grant_o[fc.y];
    if (fw.z > 0.0f) gain += req.z * fw.z * grant_a[fc.z] + req.w * fw.z * grant_o[fc.z];
    if (fw.w > 0.0f) gain += req.z * fw.w * grant_a[fc.w] + req.w * fw.w * grant_o[fc.w];

    float4 he = org_cur[ob + 1u];
    float4 a1 = p1_f4[pb + 1u];
    he.y += gain;
    he.w = a1.y; // last_bite
    org_cur[ob + 1u] = he;
    org_cur[ob + 3u] = org_cur[ob + 2u]; // prev_state = old state
    org_cur[ob + 2u] = p1_f4[pb + 2u];   // state = s_next

    uint4 m2 = meta_cur[mb + 2u];
    m2.x = min(cnt.x, 65535u);
    m2.y = min(cnt.y, 65535u);
    m2.z = as_type<uint>(a1.x); // last_share
    meta_cur[mb + 2u] = m2;
}

// ─── Kernel 11: Phase 3a — Pairwise Steric + Asymmetric Particle-Life + Demands ─
kernel void v7_phase3a_pairs(
    const device uint* cfg_u     [[buffer(0)]],
    const device float* cfg_f    [[buffer(1)]],
    const device uint* bin_head  [[buffer(2)]],
    const device uint* org_next  [[buffer(3)]],
    const device float4* org_cur [[buffer(4)]],
    device float4* p1_f4         [[buffer(5)]],
    const device uint4* p1_u4    [[buffer(6)]],
    device uint* recv_e          [[buffer(7)]],
    uint i [[thread_position_in_grid]]
) {
    if (i >= cfg_u[CU_N_ORGS]) return;
    recv_e[i] = 0u;

    float ww = cfg_f[CF_WORLD_W];
    float wh = cfg_f[CF_WORLD_H];
    int bx = int(cfg_u[CU_BX]);
    int by = int(cfg_u[CU_BY]);
    bool clamp_y = (cfg_u[CU_CLAMP_Y] != 0u);
    float dt = cfg_f[CF_DT];
    float r0 = cfg_f[CF_R0];
    float d_core = 2.0f * r0;
    float r_int = cfg_f[CF_R_INT];
    float r_int2 = r_int * r_int;

    float k_steric = cfg_f[CF_K_REP];
    float max_steric_spd = max(0.35f * d_core / dt, 0.5f);
    bool pl_on = (cfg_u[CU_PL_EN] != 0u);
    float k_pl = cfg_f[CF_K_PL];
    float kin_bias = cfg_f[CF_KIN_BIAS];
    float adh_str = cfg_f[CF_ADH_STR];
    float aniso_str = cfg_f[CF_ANISO_STR];
    float max_pair_spd = 1.35f * cfg_f[CF_MAX_SPD];
    float d_contact_max = min(2.6f * d_core, r_int);
    float d_mid_min = min(1.7f * d_core, 0.8f * r_int);
    float align_a = cfg_f[CF_ALIGN_ALPHA];
    float share_cond = cfg_f[CF_SHARE_COND];
    bool pred_on = (cfg_u[CU_PRED_EN] != 0u);
    float bite_rate = cfg_f[CF_BITE_RATE];
    float mhc_th = cfg_f[CF_MHC_THRESH];
    float shield_str = cfg_f[CF_SHIELD_STR];

    uint ob = i * uint(ORG_F4);
    uint pb = i * uint(P1_F4);
    uint pu = i * uint(P1_U4);

    float4 pv = org_cur[ob + 0u];
    float4 he = org_cur[ob + 1u];
    float4 si = org_cur[ob + 2u];
    float4 gi = org_cur[ob + 4u];
    float4 k0 = org_cur[ob + 5u];
    float4 k1 = org_cur[ob + 6u];
    float4 k2 = org_cur[ob + 7u];
    float4 k3 = org_cur[ob + 8u];
    float4 a0 = p1_f4[pb + 0u];
    float4 a1 = p1_f4[pb + 1u];
    uint kin_i = p1_u4[pu + 1u].y;
    float shield_i = shield_str * (min(float(kin_i), 4.0f) * 0.25f);
    float ch_i = cos(he.x);
    float sh_i = sin(he.x);

    int ix0 = ((int(floor((pv.x / ww) * float(bx))) % bx) + bx) % bx;
    int iy0 = clamp_y
        ? clamp(int(floor((pv.y / wh) * float(by))), 0, by - 1)
        : (((int(floor((pv.y / wh) * float(by))) % by) + by) % by);

    float2 v_steric = float2(0.0f);
    float2 v_kin_sum = float2(0.0f);
    float2 v_mid_sum = float2(0.0f);
    uint kin_pair_n = 0u;
    uint mid_pair_n = 0u;
    float3 aln = float3(0.0f);
    float ah_sin = 0.0f;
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
            uint j = bin_head[uint(ny * bx + nx)];
            uint scanned = 0u;
            while (j != V7_NO_IDX && scanned < V7_MAX_SCAN) {
                scanned++;
                if (j != i) {
                    uint jb = j * uint(ORG_F4);
                    float4 pv_j = org_cur[jb + 0u];
                    float2 dd = min_image_v7(pv.x, pv.y, pv_j.x, pv_j.y, ww, wh, clamp_y);
                    float d2 = dot(dd, dd);
                    if (d2 < r_int2) {
                        float d = sqrt(d2);
                        float2 u;
                        if (d > 1e-6f) {
                            u = dd * (1.0f / d);
                        } else {
                            float ang = fmod(float(i) * 1.61803398875f, V7_TAU);
                            u = float2(cos(ang), sin(ang));
                        }

                        // Purely overdamped steric core separation velocity (ZERO rebound boiling!)
                        if (d < d_core && k_steric > 0.0f) {
                            float ov = max(1.0f - d / d_core, 0.0f);
                            v_steric += (-k_steric * ov * (1.0f + 1.5f * ov)) * u;
                        }

                        float4 gj = org_cur[jb + 4u];
                        float q_kin = dot(gi, gj);

                        // Two-shell tissue mechanics with cadherin receptor saturation + sqrt-normalized Particle-Life
                        if (d >= d_core && d < r_int) {
                            if ((adh_str > 0.0f || kin_bias != 0.0f) && d < d_contact_max && q_kin > 0.45f) {
                                float sc = (d - d_core) / max(d_contact_max - d_core, 1e-6f);
                                float w_c = 4.0f * sc * (1.0f - sc);
                                float cf = u.x * ch_i + u.y * sh_i;
                                float cos2phi = 2.0f * cf * cf - 1.0f;
                                float adh_gate = clamp(0.60f + 0.65f * a0.w, -0.15f, 1.25f);
                                float aniso_ratio = clamp(aniso_str / max(adh_str, 1.0f), 0.0f, 0.85f);
                                float aniso_mod = 1.0f + aniso_ratio * a1.w * cos2phi;
                                float f_kin = (adh_str * adh_gate * aniso_mod + kin_bias) * q_kin;
                                v_kin_sum += (w_c * f_kin) * u;
                                kin_pair_n++;
                            }
                            if (pl_on && d >= d_mid_min) {
                                float sm = (d - d_mid_min) / max(r_int - d_mid_min, 1e-6f);
                                float w_m = 4.0f * sm * (1.0f - sm);
                                float4 sj = org_cur[jb + 2u];
                                float aff = interact_affinity_msl(si, k0, k1, k2, k3, sj);
                                v_mid_sum += (w_m * k_pl * aff) * u;
                                mid_pair_n++;
                            }
                        }

                        float4 he_j = org_cur[jb + 1u];
                        float4 sj_aln = org_cur[jb + 2u];
                        if (align_a > 0.0f && d < 2.8f * r0 && q_kin > 0.45f) {
                            float wv = 1.0f - d / (2.8f * r0);
                            aln.xy += wv * pv_j.zw;
                            if (dot(si, sj_aln) > 0.15f) {
                                ah_sin += wv * sin(he_j.x - he.x);
                            }
                            aln.z += wv;
                        }

                        if (share_cond > 0.0f && d < 2.6f * r0 && q_kin > 0.45f && he.y > he_j.y) {
                            float4 a1_j = p1_f4[j * uint(P1_F4) + 1u];
                            float gate = 0.5f * (a1.x + a1_j.x);
                            v_dem += 0.5f * share_cond * dt * gate * (he.y - he_j.y);
                        }

                        // Cyclic Rock-Paper-Scissors chemical predation on S^3 (prevents monoculture!)
                        float mismatch = 0.5f * (1.0f - q_kin);
                        if (pred_on && d < 2.4f * r0 && mismatch >= mhc_th) {
                            float rps = (gj.x * gi.y - gj.y * gi.x) + (gj.z * gi.w - gj.w * gi.z);
                            if (rps > 0.08f) {
                                float rps_gain = clamp(rps * 2.2f, 0.0f, 1.0f);
                                float4 a1_j = p1_f4[j * uint(P1_F4) + 1u];
                                float facing_j = max(-u.x * cos(he_j.x) - u.y * sin(he_j.x), 0.0f);
                                float cone = 0.25f + 0.75f * facing_j * facing_j;
                                p_dem += max(bite_rate * dt * a1_j.y * cone * rps_gain * (1.0f - shield_i), 0.0f);
                            }
                        }
                    }
                }
                j = org_next[j];
            }
        }
    }

    float r_n = length(v_steric);
    if (r_n > max_steric_spd && r_n > 1e-6f) v_steric *= (max_steric_spd / r_n);
    float cad_sat = clamp(1.0f - 0.14f * max(float(kin_i) - 3.0f, 0.0f), 0.0f, 1.0f);
    float kin_sc = cad_sat * rsqrt(float(max(kin_pair_n, 1u)));
    float mid_sc = rsqrt(float(max(mid_pair_n, 1u)));
    float2 v_pair = v_kin_sum * kin_sc + v_mid_sum * mid_sc;
    float p_n = length(v_pair);
    if (p_n > max_pair_spd && p_n > 1e-6f) v_pair *= (max_pair_spd / p_n);

    // Strict INV-05 single-spend scales
    float e = max(he.y, 0.0f);
    float cap_v = cfg_f[CF_MAX_SHARE_F] * e;
    float s_sc = (v_dem > cap_v && v_dem > 1e-12f) ? (cap_v / v_dem) : 1.0f;
    float avail_p = max(0.98f * e - v_dem * s_sc, 0.0f);
    float p_sc = (avail_p <= 0.0f) ? 0.0f : ((p_dem > avail_p && p_dem > 1e-12f) ? (avail_p / p_dem) : 1.0f);

    p1_f4[pb + 5u] = float4(v_steric.x, v_steric.y, v_pair.x, v_pair.y);
    float pre_e = p1_f4[pb + 6u].w;
    p1_f4[pb + 6u] = float4(aln.x, aln.y, aln.z, pre_e);
    p1_f4[pb + 7u] = float4(v_dem, p_dem, s_sc, p_sc);
    float tox_prev = p1_f4[pb + 8u].x;
    p1_f4[pb + 8u] = float4(tox_prev, ah_sin, 0.0f, 0.0f);
}

// ─── Kernel 11b: Phase 3b — Unconditional exact donor/victim transfer push ──
// Iterates the exact same `scanned < V7_MAX_SCAN` list as `v7_phase3a_pairs`, guaranteeing
// exact `INV-03` / `INV-05` energy conservation even if >V7_MAX_SCAN cells stack in one bin!
kernel void v7_phase3b_push(
    const device uint* cfg_u     [[buffer(0)]],
    const device float* cfg_f    [[buffer(1)]],
    const device uint* bin_head  [[buffer(2)]],
    const device uint* org_next  [[buffer(3)]],
    const device float4* org_cur [[buffer(4)]],
    const device float4* p1_f4   [[buffer(5)]],
    const device uint4* p1_u4    [[buffer(6)]],
    device atomic_uint* recv_e   [[buffer(7)]],
    uint i [[thread_position_in_grid]]
) {
    if (i >= cfg_u[CU_N_ORGS]) return;
    uint pb = i * uint(P1_F4);
    float4 tr = p1_f4[pb + 7u];
    float v_out = tr.x * tr.z;
    float p_out = tr.y * tr.w;
    if (v_out <= 0.0f && p_out <= 0.0f) return;

    float ww = cfg_f[CF_WORLD_W];
    float wh = cfg_f[CF_WORLD_H];
    int bx = int(cfg_u[CU_BX]);
    int by = int(cfg_u[CU_BY]);
    bool clamp_y = (cfg_u[CU_CLAMP_Y] != 0u);
    float dt = cfg_f[CF_DT];
    float r0 = cfg_f[CF_R0];
    float r_int = cfg_f[CF_R_INT];
    float r_int2 = r_int * r_int;
    float share_cond = cfg_f[CF_SHARE_COND];
    bool pred_on = (cfg_u[CU_PRED_EN] != 0u);
    float bite_rate = cfg_f[CF_BITE_RATE];
    float mhc_th = cfg_f[CF_MHC_THRESH];
    float pred_eff = cfg_f[CF_PRED_EFF];
    float shield_str = cfg_f[CF_SHIELD_STR];

    uint ob = i * uint(ORG_F4);
    uint pu = i * uint(P1_U4);
    float4 pv = org_cur[ob + 0u];
    float4 he = org_cur[ob + 1u];
    float4 gi = org_cur[ob + 4u];
    float4 a1 = p1_f4[pb + 1u];
    uint kin_i = p1_u4[pu + 1u].y;
    float shield_i = shield_str * (min(float(kin_i), 4.0f) * 0.25f);

    int ix0 = ((int(floor((pv.x / ww) * float(bx))) % bx) + bx) % bx;
    int iy0 = clamp_y
        ? clamp(int(floor((pv.y / wh) * float(by))), 0, by - 1)
        : (((int(floor((pv.y / wh) * float(by))) % by) + by) % by);

    for (int dy_b = -1; dy_b <= 1; ++dy_b) {
        int ny = iy0 + dy_b;
        if (clamp_y) {
            if (ny < 0 || ny >= by) continue;
        } else {
            ny = (ny + by) % by;
        }
        for (int dx_b = -1; dx_b <= 1; ++dx_b) {
            int nx = (ix0 + dx_b + bx) % bx;
            uint j = bin_head[uint(ny * bx + nx)];
            uint scanned = 0u;
            while (j != V7_NO_IDX && scanned < V7_MAX_SCAN) {
                scanned++;
                if (j != i) {
                    uint jb = j * uint(ORG_F4);
                    float4 pv_j = org_cur[jb + 0u];
                    float2 dd = min_image_v7(pv.x, pv.y, pv_j.x, pv_j.y, ww, wh, clamp_y);
                    float d2 = dot(dd, dd);
                    if (d2 < r_int2) {
                        float d = sqrt(d2);
                        float4 gj = org_cur[jb + 4u];
                        float q_kin = dot(gi, gj);
                        float4 he_j = org_cur[jb + 1u];
                        float pay = 0.0f;

                        if (v_out > 0.0f && share_cond > 0.0f && d < 2.6f * r0 && q_kin > 0.45f && he.y > he_j.y) {
                            float4 a1_j = p1_f4[j * uint(P1_F4) + 1u];
                            float gate = 0.5f * (a1.x + a1_j.x);
                            pay += (0.5f * share_cond * dt * gate * (he.y - he_j.y)) * tr.z;
                        }
                        float mismatch = 0.5f * (1.0f - q_kin);
                        if (p_out > 0.0f && pred_on && d < 2.4f * r0 && mismatch >= mhc_th) {
                            float rps = (gj.x * gi.y - gj.y * gi.x) + (gj.z * gi.w - gj.w * gi.z);
                            if (rps > 0.08f) {
                                float rps_gain = clamp(rps * 2.2f, 0.0f, 1.0f);
                                float2 u;
                                if (d > 1e-6f) {
                                    u = dd * (1.0f / d);
                                } else {
                                    float ang = fmod(float(i) * 1.61803398875f, V7_TAU);
                                    u = float2(cos(ang), sin(ang));
                                }
                                float4 a1_j = p1_f4[j * uint(P1_F4) + 1u];
                                float facing_j = max(-u.x * cos(he_j.x) - u.y * sin(he_j.x), 0.0f);
                                float cone = 0.25f + 0.75f * facing_j * facing_j;
                                float raw_bite = max(bite_rate * dt * a1_j.y * cone * rps_gain * (1.0f - shield_i), 0.0f);
                                pay += pred_eff * raw_bite * tr.w;
                            }
                        }
                        if (pay > 0.0f) {
                            atomic_add_f32(&recv_e[j], pay);
                        }
                    }
                }
                j = org_next[j];
            }
        }
    }
}

// ─── Kernel 12: Phase 4 — O(1) transfer settle, move, scent, lyse & divide ──
kernel void v7_phase4_settle(
    const device uint* cfg_u         [[buffer(0)]],
    const device float* cfg_f        [[buffer(1)]],
    const device uint* barrier       [[buffer(2)]],
    const device uint* recv_e        [[buffer(3)]],
    const device float4* org_cur     [[buffer(4)]],
    const device uint4* meta_cur     [[buffer(5)]],
    const device float4* p1_f4       [[buffer(6)]],
    const device uint4* p1_u4        [[buffer(7)]],
    device float4* org_nxt           [[buffer(8)]],
    device uint4* meta_nxt           [[buffer(9)]],
    device uint* weights_slab        [[buffer(10)]],
    const device uint* free_slots    [[buffer(11)]],
    device uint* dead_slots          [[buffer(12)]],
    device atomic_uint* acc_org      [[buffer(13)]],
    device atomic_uint* acc_scent    [[buffer(14)]],
    device atomic_uint* queues       [[buffer(15)]],
    uint i [[thread_position_in_grid]]
) {
    uint n = cfg_u[CU_N_ORGS];
    if (i >= n) return;

    float ww = cfg_f[CF_WORLD_W];
    float wh = cfg_f[CF_WORLD_H];
    int gw = int(cfg_u[CU_GX]);
    int gh = int(cfg_u[CU_GY]);
    int cells = gw * gh;
    bool clamp_y = (cfg_u[CU_CLAMP_Y] != 0u);
    float dt = cfg_f[CF_DT];
    float r0 = cfg_f[CF_R0];

    uint ob = i * uint(ORG_F4);
    uint mb = i * uint(META_U4);
    uint pb = i * uint(P1_F4);
    uint pu = i * uint(P1_U4);

    float4 pv = org_cur[ob + 0u];
    float4 he = org_cur[ob + 1u];
    float4 st = org_cur[ob + 2u];
    float4 ps = org_cur[ob + 3u];
    float4 gi = org_cur[ob + 4u];
    float4 k0 = org_cur[ob + 5u];
    float4 k1 = org_cur[ob + 6u];
    float4 k2 = org_cur[ob + 7u];
    float4 k3 = org_cur[ob + 8u];
    uint4 m0 = meta_cur[mb + 0u];
    uint4 m1 = meta_cur[mb + 1u];
    uint4 m2 = meta_cur[mb + 2u];

    float4 a0  = p1_f4[pb + 0u];
    float4 a1  = p1_f4[pb + 1u];
    float4 vc  = p1_f4[pb + 3u]; // v_chem.xy, da, dorg
    float4 fw  = p1_f4[pb + 4u];
    float4 fp5 = p1_f4[pb + 5u]; // v_steric.xy, v_pair.xy
    float4 aln = p1_f4[pb + 6u]; // aln.xyz, pre_tick_e
    float4 tr  = p1_f4[pb + 7u]; // v_dem, p_dem, s_sc, p_sc
    float4 p8  = p1_f4[pb + 8u];
    float  tox_rate = p8.x;
    float  ah_sin   = p8.y;
    uint4 fc   = p1_u4[pu + 0u];
    uint4 cnt  = p1_u4[pu + 1u]; // total, kin, best_mate, 0

    // 1. Apply exact O(1) conservative sharing & predation receipts pushed by Phase 3b
    float v_out = tr.x * tr.z;
    float p_out = tr.y * tr.w;
    float de_tx = -v_out - p_out + as_type<float>(recv_e[i]);
    float pred_eff = cfg_f[CF_PRED_EFF];
    if (p_out > 0.0f) {
        float spill = (1.0f - pred_eff) * p_out;
        if (spill > 0.0f) {
            if (fw.x > 0.0f) atomic_add_f32(&acc_org[fc.x], spill * fw.x);
            if (fw.y > 0.0f) atomic_add_f32(&acc_org[fc.y], spill * fw.y);
            if (fw.z > 0.0f) atomic_add_f32(&acc_org[fc.z], spill * fw.z);
            if (fw.w > 0.0f) atomic_add_f32(&acc_org[fc.w], spill * fw.w);
        }
    }

    float energy = max(he.y + de_tx, 0.0f);

    // 2. Smooth heading turn + gentle kin polarity alignment + neural swim + exact SO(2) field-following
    float align_a = cfg_f[CF_ALIGN_ALPHA];
    float h_align = (aln.z > 1e-6f && align_a > 0.0f) ? (0.22f * align_a * (ah_sin / aln.z)) : 0.0f;
    float heading = wrap_ang(he.x + a0.z * cfg_f[CF_TURN_LIM] * dt + h_align);
    float ch = cos(heading);
    float sh = sin(heading);
    float swim_spd = cfg_f[CF_MAX_ACC];
    float2 v_swim = float2(
        a0.x * swim_spd * ch - a0.y * swim_spd * 0.55f * sh,
        a0.x * swim_spd * sh + a0.y * swim_spd * 0.55f * ch
    );
    float2 v_act = v_swim + vc.xy;

    // 3. Cooperative multicellular junctional sealing thermodynamics (INV-03 exact)
    float age_s = float(m1.y) * dt;
    float sen_tau = cfg_f[CF_SEN_SCALE];
    float sen_mult = (sen_tau > 1e-5f) ? min(1.0f + (age_s / sen_tau) * (age_s / sen_tau), max(cfg_f[CF_SEN_MAX], 1.0f)) : 1.0f;
    uint k_c = cnt.x;
    uint k_kin = cnt.y;
    float morph_basal = (k_kin == 0u)
        ? 2.15f
        : ((k_c <= 4u) ? 0.58f : (0.58f + 0.04f * float(min(k_c - 4u, 4u))));
    float total_bill = cfg_f[CF_BASAL_RATE] * morph_basal * sen_mult * dt
                     + cfg_f[CF_WORK_COST] * dot(v_act, v_act) * dt
                     + 0.030f * a1.y * dt
                     + tox_rate * dt;
    float paid = min(total_bill, energy);
    energy -= paid;
    float act_sc = (total_bill > 1e-12f) ? clamp(paid / total_bill, 0.0f, 1.0f) : 1.0f;

    // 4. True overdamped Stokes-flow equilibrium velocity (v_steric + v_pair cancel at rest -> ZERO fake shear & ZERO boiling!)
    float max_spd = cfg_f[CF_MAX_SPD];
    float2 v_target = act_sc * v_act + fp5.xy + fp5.zw + float2(0.0f, cfg_f[CF_GRAVITY]);
    float vt_n = length(v_target);
    if (vt_n > max_spd && vt_n > 1e-6f) {
        v_target *= (max_spd / vt_n);
    }
    float alpha_v = cfg_f[CF_ALPHA_V];
    float2 vel = mix(pv.zw, v_target, alpha_v);
    if (aln.z > 1e-6f && align_a > 0.0f) {
        vel += align_a * (aln.xy / aln.z - vel);
    }
    float spd = length(vel);
    if (spd > max_spd && spd > 1e-6f) {
        vel *= (max_spd / spd);
    }

    float4 pv_new = step_pos_sdf_v7(
        pv.x, pv.y,
        vel.x, vel.y,
        vel.x, vel.y,
        r0, dt, ww, wh, gw, gh, clamp_y, cfg_u, barrier
    );

    // 5. Deposit 4-channel two-scale morphogen trace (60% live bioelectric state + 40% lineage signature)
    uint4 fc_post;
    float4 fw_post;
    cic_footprint_v7(pv_new.x, pv_new.y, ww, wh, gw, gh, clamp_y, barrier, fc_post, fw_post);
    float scent_emit = cfg_f[CF_SCENT_EMIT];
    if (scent_emit > 0.0f) {
        for (int s = 0; s < V7_SCENT; ++s) {
            float val = scent_emit * (0.60f * st[s] + 0.40f * gi[s]);
            uint off = uint(s * cells);
            if (fw_post.x > 0.0f) atomic_add_f32(&acc_scent[off + fc_post.x], val * fw_post.x);
            if (fw_post.y > 0.0f) atomic_add_f32(&acc_scent[off + fc_post.y], val * fw_post.y);
            if (fw_post.z > 0.0f) atomic_add_f32(&acc_scent[off + fc_post.z], val * fw_post.z);
            if (fw_post.w > 0.0f) atomic_add_f32(&acc_scent[off + fc_post.w], val * fw_post.w);
        }
    }

    float last_de = energy - aln.w;
    uint age_next = m1.y + 1u;
    uint cd_next = (m1.z > 0u) ? (m1.z - 1u) : 0u;

    // 6. Viability-floor lysis: recycle 100% into E_org (INV-03 exact)
    if (energy <= V7_LYSIS_E || !isfinite(energy)) {
        if (energy > 0.0f && isfinite(energy)) {
            if (fw_post.x > 0.0f) atomic_add_f32(&acc_org[fc_post.x], energy * fw_post.x);
            if (fw_post.y > 0.0f) atomic_add_f32(&acc_org[fc_post.y], energy * fw_post.y);
            if (fw_post.z > 0.0f) atomic_add_f32(&acc_org[fc_post.z], energy * fw_post.z);
            if (fw_post.w > 0.0f) atomic_add_f32(&acc_org[fc_post.w], energy * fw_post.w);
        }
        uint d_idx = atomic_fetch_add_explicit(&queues[Q_DEAD_CNT], 1u, memory_order_relaxed);
        if (d_idx < cfg_u[CU_MAX_POP]) {
            dead_slots[d_idx] = m1.w; // return gslot after tick
        }
        atomic_fetch_add_explicit(&queues[Q_DEATHS], 1u, memory_order_relaxed);
        return;
    }

    // 7. Reproduction + oriented mitosis + somatic/germline/crossover heredity
    ulong seed_base = ulong(cfg_u[CU_SEED_LO]) | (ulong(cfg_u[CU_SEED_HI]) << 32);
    ulong next_tick = (ulong(cfg_u[CU_TICK_LO]) | (ulong(cfg_u[CU_TICK_HI]) << 32)) + 1UL;
    ulong org_id = ulong(m0.x) | (ulong(m0.y) << 32);

    if (cd_next == 0u && energy >= cfg_f[CF_MIN_PAR_ATT]) {
        float p_haz = expm1_neg_prob(cfg_f[CF_REPRO_RATE] * a1.z * dt);
        PhiloxBlock blk = msl_philox4x64_10(
            seed_base ^ 0x5637524550520007UL, STREAM_BIRTH, org_id, next_tick, LANE_POS_0, 0UL
        );
        if (half_open_f32(blk.w[0]) < p_haz) {
            float avail = energy - cfg_f[CF_BIRTH_E];
            float child_e = avail * cfg_f[CF_CHILD_FRAC];
            float par_after = avail - child_e;
            if (child_e >= cfg_f[CF_MIN_CHILD_E] && par_after >= cfg_f[CF_MIN_PAR_AFTER]) {
                int pop_idx = try_pop_slot(&queues[Q_FREE_TOP]);
                if (pop_idx >= 0) {
                    uint child_slot = free_slots[pop_idx];
                    uint child_out = atomic_fetch_add_explicit(&queues[Q_NEXT_CNT], 1u, memory_order_relaxed);
                    if (child_out < cfg_u[CU_MAX_POP]) {
                        ulong child_id = alloc_next_id(queues);
                        float split_ang = (a1.w < 0.0f) ? (heading + 0.5f * V7_PI) : heading;
                        float offset = 1.15f * r0;
                        float4 cpv = step_pos_sdf_v7(
                            pv_new.x, pv_new.y,
                            (offset * cos(split_ang)) / dt,
                            (offset * sin(split_ang)) / dt,
                            pv_new.z, pv_new.w,
                            r0, dt, ww, wh, gw, gh, clamp_y, cfg_u, barrier
                        );

                        // True clonal somatic mitosis from cell #1 (even lone founder spores cleave clonally!)
                        bool is_somatic = (half_open_f32(blk.w[1]) >= cfg_f[CF_GERM_SPLIT_P]);
                        uint variant = cfg_u[CU_VARIANT];
                        int params = int(cfg_u[CU_PARAMS]);
                        int pairs = (params + 1) >> 1;
                        uint par_wbase = m1.w * uint(pairs);
                        uint ch_wbase = child_slot * uint(pairs);

                        float4 ch_g = gi;
                        float4 ck0 = k0, ck1 = k1, ck2 = k2, ck3 = k3;

                        if (variant == 2u) {
                            // Fresh-offspring control: founder genome
                            ulong fseed = seed_base ^ 0x563747454E4F0007UL;
                            PhiloxBlock b0 = msl_philox4x64_10(fseed, STREAM_FOUNDERS, child_id, 0UL, LANE_AFF_0, 0UL);
                            float2 g01 = box_muller_f32(b0.w[0], b0.w[1]);
                            float2 g23 = box_muller_f32(b0.w[2], b0.w[3]);
                            ch_g = norm4_safe(float4(g01.x, g01.y, g23.x, g23.y));
                            float4 krows[4];
                            for (int r = 0; r < 4; ++r) {
                                PhiloxBlock bk = msl_philox4x64_10(fseed, STREAM_FOUNDERS, child_id, 0UL, LANE_AFF_0, ulong(1 + r));
                                float4 rowv = float4(
                                    (half_open_f32(bk.w[0]) * 2.0f - 1.0f) * 1.25f,
                                    (half_open_f32(bk.w[1]) * 2.0f - 1.0f) * 1.25f,
                                    (half_open_f32(bk.w[2]) * 2.0f - 1.0f) * 1.25f,
                                    (half_open_f32(bk.w[3]) * 2.0f - 1.0f) * 1.25f
                                );
                                rowv[r] += 0.15f;
                                krows[r] = clamp(rowv, -2.0f, 2.0f);
                            }
                            ck0 = krows[0]; ck1 = krows[1]; ck2 = krows[2]; ck3 = krows[3];
                            int H = int(cfg_u[CU_HIDDEN]);
                            int off_b1 = V7_INPUT_LEN * H;
                            int off_w2 = off_b1 + H;
                            int off_b2 = off_w2 + H * V7_RAW_OUT_LEN;
                            float sc1 = rsqrt(float(V7_INPUT_LEN));
                            float sc2 = rsqrt(float(H));
                            for (int pr = 0; pr < pairs; ++pr) {
                                int idx0 = pr * 2;
                                PhiloxBlock bw = msl_philox4x64_10(fseed, STREAM_FOUNDERS, child_id, 0UL, LANE_WEIGHT_0, ulong(pr >> 1));
                                float2 z = ((pr & 1) == 0) ? box_muller_f32(bw.w[0], bw.w[1]) : box_muller_f32(bw.w[2], bw.w[3]);
                                float v0 = (idx0 < off_b1) ? (z.x * sc1) : ((idx0 < off_w2) ? 0.0f : ((idx0 < off_b2) ? (z.x * sc2) : 0.0f));
                                int idx1 = idx0 + 1;
                                float v1 = (idx1 >= params)
                                    ? 0.0f
                                    : ((idx1 < off_b1) ? (z.y * sc1) : ((idx1 < off_w2) ? 0.0f : ((idx1 < off_b2) ? (z.y * sc2) : 0.0f)));
                                write_f16_pair(weights_slab, ch_wbase, pr, v0, v1);
                            }
                        } else {
                            // True clonal somatic development: preserve exact gene_id & K inside bodies
                            ulong mseed = seed_base ^ 0x56374D5554410007UL;
                            float p_w = is_somatic ? cfg_f[CF_MUT_SOM_P] : cfg_f[CF_MUT_GERM_P];
                            float k_std = is_somatic ? 0.0f : cfg_f[CF_MUT_K_STD];
                            float g_std = is_somatic ? 0.0f : cfg_f[CF_MUT_G_STD];
                            float w_std = cfg_f[CF_MUT_W_STD];
                            bool fixed_ctrl = (variant == 3u);

                            uint mate_idx = cnt.z;
                            bool do_xover = false;
                            int cut_w = params;
                            int cut_k = 16;
                            uint mate_wbase = par_wbase;
                            if (!is_somatic && mate_idx != V7_NO_IDX && cfg_f[CF_CROSS_P] > 0.0f) {
                                PhiloxBlock bxo = msl_philox4x64_10(mseed, STREAM_MUTATION, child_id, next_tick, LANE_AFF_0, 100UL);
                                if (half_open_f32(bxo.w[0]) < cfg_f[CF_CROSS_P]) {
                                    do_xover = true;
                                    cut_w = max(int(bxo.w[1] % ulong(params)), 1);
                                    cut_k = max(int(bxo.w[2] % 16UL), 1);
                                    uint mate_gslot = meta_cur[mate_idx * uint(META_U4) + 1u].w;
                                    mate_wbase = mate_gslot * uint(pairs);
                                }
                            }
                            if (do_xover) {
                                uint mb_o = mate_idx * uint(ORG_F4);
                                float4 mk[4] = { org_cur[mb_o + 5u], org_cur[mb_o + 6u], org_cur[mb_o + 7u], org_cur[mb_o + 8u] };
                                float4 pk[4] = { ck0, ck1, ck2, ck3 };
                                for (int idx = cut_k; idx < 16; ++idx) {
                                    pk[idx >> 2][idx & 3] = mk[idx >> 2][idx & 3];
                                }
                                ck0 = pk[0]; ck1 = pk[1]; ck2 = pk[2]; ck3 = pk[3];
                            }

                            PhiloxBlock bg = msl_philox4x64_10(mseed, STREAM_MUTATION, child_id, next_tick, LANE_AFF_0, 0UL);
                            float2 gz01 = box_muller_f32(bg.w[0], bg.w[1]);
                            float2 gz23 = box_muller_f32(bg.w[2], bg.w[3]);
                            ch_g = norm4_safe(ch_g + g_std * float4(gz01.x, gz01.y, gz23.x, gz23.y));

                            float4 krows[4] = { ck0, ck1, ck2, ck3 };
                            for (int r = 0; r < 4; ++r) {
                                PhiloxBlock bk = msl_philox4x64_10(mseed, STREAM_MUTATION, child_id, next_tick, LANE_AFF_0, ulong(1 + r));
                                float2 kz01 = box_muller_f32(bk.w[0], bk.w[1]);
                                float2 kz23 = box_muller_f32(bk.w[2], bk.w[3]);
                                krows[r] = clamp(krows[r] + k_std * float4(kz01.x, kz01.y, kz23.x, kz23.y), -2.0f, 2.0f);
                            }
                            ck0 = krows[0]; ck1 = krows[1]; ck2 = krows[2]; ck3 = krows[3];

                            for (int pr = 0; pr < pairs; ++pr) {
                                int idx0 = pr * 2;
                                int idx1 = idx0 + 1;
                                uint src0 = (!fixed_ctrl && do_xover && idx0 >= cut_w) ? mate_wbase : par_wbase;
                                uint src1 = (!fixed_ctrl && do_xover && idx1 >= cut_w) ? mate_wbase : par_wbase;
                                float v0 = read_f16_param(weights_slab, src0, idx0);
                                float v1 = (idx1 < params) ? read_f16_param(weights_slab, src1, idx1) : 0.0f;
                                if (!fixed_ctrl && p_w > 0.0f) {
                                    PhiloxBlock bw0 = msl_philox4x64_10(mseed, STREAM_MUTATION, child_id, next_tick, LANE_WEIGHT_0, ulong(idx0));
                                    if (half_open_f32(bw0.w[0]) < p_w) {
                                        v0 += w_std * box_muller_f32(bw0.w[1], bw0.w[2]).x;
                                    }
                                    if (idx1 < params) {
                                        PhiloxBlock bw1 = msl_philox4x64_10(mseed, STREAM_MUTATION, child_id, next_tick, LANE_WEIGHT_0, ulong(idx1));
                                        if (half_open_f32(bw1.w[0]) < p_w) {
                                            v1 += w_std * box_muller_f32(bw1.w[1], bw1.w[2]).x;
                                        }
                                    }
                                }
                                write_f16_pair(weights_slab, ch_wbase, pr, v0, v1);
                            }
                        }

                        // Symmetry-breaking asymmetric bioelectric kick on sister cell
                        PhiloxBlock bkick = msl_philox4x64_10(
                            seed_base ^ 0x5637524550520007UL, STREAM_BIRTH, child_id, next_tick, LANE_POS_0, 1UL
                        );
                        float kick_amp = cfg_f[CF_ASYM_KICK];
                        float4 ch_st = clamp(st + kick_amp * float4(
                            half_open_f32(bkick.w[0]) * 2.0f - 1.0f,
                            half_open_f32(bkick.w[1]) * 2.0f - 1.0f,
                            half_open_f32(bkick.w[2]) * 2.0f - 1.0f,
                            half_open_f32(bkick.w[3]) * 2.0f - 1.0f
                        ), -1.0f, 1.0f);

                        uint cob = child_out * uint(ORG_F4);
                        uint cmb = child_out * uint(META_U4);
                        org_nxt[cob + 0u] = float4(cpv.x, cpv.y, pv_new.z, pv_new.w);
                        org_nxt[cob + 1u] = float4(wrap_ang(split_ang), child_e, 0.0f, 0.0f);
                        org_nxt[cob + 2u] = ch_st;
                        org_nxt[cob + 3u] = ch_st;
                        org_nxt[cob + 4u] = ch_g;
                        org_nxt[cob + 5u] = ck0;
                        org_nxt[cob + 6u] = ck1;
                        org_nxt[cob + 7u] = ck2;
                        org_nxt[cob + 8u] = ck3;
                        meta_nxt[cmb + 0u] = uint4(uint(child_id & 0xFFFFFFFFUL), uint(child_id >> 32), m0.z, m0.w);
                        meta_nxt[cmb + 1u] = uint4(m1.x + 1u, 0u, cfg_u[CU_COOLDOWN_T], child_slot);
                        meta_nxt[cmb + 2u] = uint4(1u, 1u, 0u, 0u);

                        energy = par_after;
                        cd_next = cfg_u[CU_COOLDOWN_T];
                        atomic_fetch_add_explicit(&queues[Q_BIRTHS], 1u, memory_order_relaxed);
                        if (is_somatic) {
                            atomic_fetch_add_explicit(&queues[Q_SOM_BIRTHS], 1u, memory_order_relaxed);
                        }
                    } else {
                        uint d_idx = atomic_fetch_add_explicit(&queues[Q_DEAD_CNT], 1u, memory_order_relaxed);
                        if (d_idx < cfg_u[CU_MAX_POP]) {
                            dead_slots[d_idx] = child_slot;
                        }
                        atomic_fetch_add_explicit(&queues[Q_REFUSED], 1u, memory_order_relaxed);
                    }
                } else {
                    atomic_fetch_add_explicit(&queues[Q_REFUSED], 1u, memory_order_relaxed);
                }
            }
        }
    }

    // Write surviving parent
    uint out_i = atomic_fetch_add_explicit(&queues[Q_NEXT_CNT], 1u, memory_order_relaxed);
    if (out_i < cfg_u[CU_MAX_POP]) {
        uint nob = out_i * uint(ORG_F4);
        uint nmb = out_i * uint(META_U4);
        org_nxt[nob + 0u] = pv_new;
        org_nxt[nob + 1u] = float4(heading, energy, last_de, a1.y);
        org_nxt[nob + 2u] = st;
        org_nxt[nob + 3u] = ps;
        org_nxt[nob + 4u] = gi;
        org_nxt[nob + 5u] = k0;
        org_nxt[nob + 6u] = k1;
        org_nxt[nob + 7u] = k2;
        org_nxt[nob + 8u] = k3;
        meta_nxt[nmb + 0u] = m0;
        meta_nxt[nmb + 1u] = uint4(m1.x, age_next, cd_next, m1.w);
        meta_nxt[nmb + 2u] = m2;
    }
}

// ─── Kernel 13: Apply accumulated organic spills/lyses & scent traces ───────
kernel void v7_apply_acc(
    const device uint* cfg_u      [[buffer(0)]],
    const device uint* barrier    [[buffer(1)]],
    const device uint* acc_org    [[buffer(2)]],
    const device uint* acc_scent  [[buffer(3)]],
    device float* field_cur       [[buffer(4)]],
    uint tid [[thread_position_in_grid]]
) {
    int cells = int(cfg_u[CU_GX] * cfg_u[CU_GY]);
    if (int(tid) >= cells || barrier[tid] != 0u) return;
    field_cur[PLANE_E_ORG * cells + int(tid)] += as_type<float>(acc_org[tid]);
    for (int s = 0; s < V7_SCENT; ++s) {
        field_cur[(PLANE_SCENT0 + s) * cells + int(tid)] +=
            as_type<float>(acc_scent[uint(s * cells) + tid]);
    }
}

// ─── Kernel 14: Reclaim dead genome slots & finalize tick counter ───────────
kernel void v7_reclaim_dead(
    const device uint* cfg_u      [[buffer(0)]],
    const device uint* dead_slots [[buffer(1)]],
    device uint* free_slots       [[buffer(2)]],
    device atomic_uint* queues    [[buffer(3)]],
    uint tid [[thread_position_in_grid]]
) {
    uint max_pop = cfg_u[CU_MAX_POP];
    uint dead_cnt = min(atomic_load_explicit(&queues[Q_DEAD_CNT], memory_order_relaxed), max_pop);
    if (tid >= dead_cnt) return;
    uint top = atomic_fetch_add_explicit(&queues[Q_FREE_TOP], 1u, memory_order_relaxed);
    if (top < max_pop) {
        free_slots[top] = dead_slots[tid];
    }
}

kernel void v7_finalize_tick(
    device uint* cfg_u         [[buffer(0)]],
    device atomic_uint* queues [[buffer(1)]],
    uint tid [[thread_position_in_grid]]
) {
    if (tid != 0u) return;
    uint next_n = min(atomic_load_explicit(&queues[Q_NEXT_CNT], memory_order_relaxed), cfg_u[CU_MAX_POP]);
    cfg_u[CU_N_ORGS] = next_n;
    uint seq = atomic_load_explicit(&queues[Q_ID_SEQ], memory_order_relaxed);
    if (seq > 0u) {
        ulong cur_id = ulong(atomic_load_explicit(&queues[Q_NEXT_ID_LO], memory_order_relaxed))
                     | (ulong(atomic_load_explicit(&queues[Q_NEXT_ID_HI], memory_order_relaxed)) << 32);
        ulong next_id = cur_id + ulong(seq);
        atomic_store_explicit(&queues[Q_NEXT_ID_LO], uint(next_id & 0xFFFFFFFFUL), memory_order_relaxed);
        atomic_store_explicit(&queues[Q_NEXT_ID_HI], uint(next_id >> 32), memory_order_relaxed);
    }
    uint lo = cfg_u[CU_TICK_LO] + 1u;
    cfg_u[CU_TICK_LO] = lo;
    if (lo == 0u) cfg_u[CU_TICK_HI] += 1u;
}

// ═══════════════════════════════════════════════════════════════════════════
// GPU-NATIVE DARKFIELD BIOLUMINESCENCE & ORGANIC VORONOI RENDERER (`INV-09` PURE READ-ONLY)
// ═══════════════════════════════════════════════════════════════════════════
//
// rcfg_u: [width, height, color_mode (0=bioelectric,1=genome,2=trophic,3=velocity), show_barriers, style (0=auto,1=darkfield,2=voronoi,3=raw_e,4=raw_scent)]
// rcfg_f: [cam_x, cam_y, zoom, exposure, ww, wh, r0, clamp_y_f, view_w, view_h, 0, 0]

static inline float3 v7_organic_color(
    float4 gi, float4 st, float energy, float bite, float share, float2 vel, uint color_mode
) {
    if (color_mode == 2u) {
        // Trophic: deep sea-teal grazers, golden gap-junction sharers, crimson hunters
        float3 c_graze = float3(0.10f, 0.72f, 0.78f);
        float3 c_share = float3(0.95f, 0.76f, 0.20f);
        float3 c_hunt  = float3(0.96f, 0.18f, 0.34f);
        float3 base = mix(c_graze, c_share, clamp(share * 1.15f, 0.0f, 1.0f));
        return mix(base, c_hunt, clamp(bite * 1.4f, 0.0f, 1.0f));
    }
    if (color_mode == 3u) {
        // Velocity heading + speed
        float spd = length(vel);
        float ang = atan2(vel.y, vel.x);
        float3 h = 0.5f + 0.5f * cos(ang + float3(0.0f, 2.094f, 4.188f));
        return mix(float3(0.18f, 0.24f, 0.36f), h, clamp(spd * 0.22f, 0.0f, 1.0f));
    }
    // Lineage-anchored high-chroma biological spectrum:
    // - Species/clade identity `gi` anchors the recognizable biological color family (no rainbow confetti!)
    // - Live Particle-NCA bioelectric state `st` smoothly modulates organ hue shift (±0.17), saturation,
    //   and luminous wave crests so internal organs, membranes, and traveling waves glow crisply!
    float base_hue = fract((atan2(gi.y, gi.x) / V7_TAU) + 0.18f * gi.z + 1.0f);
    float hue = base_hue;
    float sat = clamp(0.80f + 0.16f * gi.w, 0.62f, 0.98f);
    float wave_lift = 1.0f;
    if (color_mode == 0u) {
        float st_shift = 0.20f * (0.55f * st.x - 0.45f * st.y) + 0.08f * st.z;
        hue = fract(base_hue + st_shift + 1.0f);
        sat = clamp(0.76f + 0.20f * st.w, 0.56f, 0.98f);
        wave_lift = 0.72f + 0.42f * clamp(0.5f + 0.5f * st.z, 0.0f, 1.0f);
    }
    float3 p = abs(fract(float3(hue) + float3(0.0f, 2.0f / 3.0f, 1.0f / 3.0f)) * 6.0f - 3.0f);
    float3 col = mix(float3(1.0f), clamp(p - 1.0f, 0.0f, 1.0f), sat);
    float e_val = (0.64f + 0.36f * tanh(energy * 0.25f)) * wave_lift;
    return clamp(col * e_val, 0.0f, 1.0f);
}

static inline uint pack_rgba8(float3 rgb) {
    uint r = uint(clamp(rgb.x, 0.0f, 1.0f) * 255.0f + 0.5f);
    uint g = uint(clamp(rgb.y, 0.0f, 1.0f) * 255.0f + 0.5f);
    uint b = uint(clamp(rgb.z, 0.0f, 1.0f) * 255.0f + 0.5f);
    return r | (g << 8) | (b << 16) | (255u << 24);
}

// Read-only-safe spatial bin rebuild for `v7_render_organic_voronoi` (never touches queues or density_u)
kernel void v7_clear_bins_only(
    const device uint* cfg_u [[buffer(0)]],
    device uint* bin_head    [[buffer(1)]],
    uint tid [[thread_position_in_grid]]
) {
    uint n_bins = cfg_u[CU_BX] * cfg_u[CU_BY];
    if (tid < n_bins) {
        bin_head[tid] = V7_NO_IDX;
    }
}

kernel void v7_build_bins_only(
    const device uint* cfg_u      [[buffer(0)]],
    const device float* cfg_f     [[buffer(1)]],
    const device float4* org_cur  [[buffer(2)]],
    device atomic_uint* bin_head  [[buffer(3)]],
    device uint* org_next         [[buffer(4)]],
    uint tid [[thread_position_in_grid]]
) {
    uint n = cfg_u[CU_N_ORGS];
    if (tid >= n) return;
    float ww = cfg_f[CF_WORLD_W];
    float wh = cfg_f[CF_WORLD_H];
    int bx = int(cfg_u[CU_BX]);
    int by = int(cfg_u[CU_BY]);
    bool clamp_y = (cfg_u[CU_CLAMP_Y] != 0u);
    float4 pv = org_cur[tid * uint(ORG_F4)];
    float x = wrap_pos(pv.x, ww);
    float y = clamp_y ? clamp(pv.y, 0.0f, wh - 1e-5f) : wrap_pos(pv.y, wh);
    int ix = clamp(int(floor((x / ww) * float(bx))), 0, bx - 1);
    int iy = clamp(int(floor((y / wh) * float(by))), 0, by - 1);
    uint b = uint(iy * bx + ix);
    org_next[tid] = atomic_exchange_explicit(&bin_head[b], tid, memory_order_relaxed);
}

kernel void v7_render_clear(
    const device uint* rcfg_u [[buffer(0)]],
    device uint* hdr_buf      [[buffer(1)]], // 4 * width * height uints (f32 bits)
    uint tid [[thread_position_in_grid]]
) {
    uint total = rcfg_u[0] * rcfg_u[1] * 4u;
    if (tid < total) {
        hdr_buf[tid] = 0u;
    }
}

static inline float3 v7_shade_stone_sdf(float3 sdf_n, float px_wu) {
    // Pixel-exact anti-aliased 3D-beveled dark slate granite stone barrier (ZERO grid staircases!)
    float d_px = -sdf_n.x / max(px_wu, 1e-4f);
    float bevel = clamp(1.0f - d_px * 0.20f, 0.0f, 1.0f);
    float3 n3 = normalize(float3(sdf_n.y * bevel * 0.85f, sdf_n.z * bevel * 0.85f, 0.65f));
    float3 key = normalize(float3(-0.48f, -0.58f, 0.66f));
    float diff = max(dot(n3, key), 0.0f);
    float rim = bevel * 0.18f;
    float3 base = float3(0.16f, 0.175f, 0.21f);
    return base * (0.72f + 0.58f * diff) + float3(rim * 0.75f, rim * 0.80f, rim * 0.90f);
}

kernel void v7_render_darkfield_splat(
    const device uint* cfg_u     [[buffer(0)]],
    const device uint* rcfg_u    [[buffer(1)]],
    const device float* rcfg_f   [[buffer(2)]],
    const device float4* org_cur [[buffer(3)]],
    const device uint4* meta_cur [[buffer(4)]],
    device atomic_uint* hdr_buf  [[buffer(5)]],
    uint i [[thread_position_in_grid]]
) {
    if (i >= cfg_u[CU_N_ORGS]) return;
    int W = int(rcfg_u[0]);
    int H = int(rcfg_u[1]);
    uint color_mode = rcfg_u[2];
    float cam_x = rcfg_f[0];
    float cam_y = rcfg_f[1];
    float ww    = rcfg_f[4];
    float wh    = rcfg_f[5];
    float r0    = rcfg_f[6];
    bool clamp_y = (rcfg_f[7] > 0.5f);

    uint ob = i * uint(ORG_F4);
    uint mb = i * uint(META_U4);
    float4 pv = org_cur[ob + 0u];
    float4 he = org_cur[ob + 1u];
    float4 st = org_cur[ob + 2u];
    float4 gi = org_cur[ob + 4u];
    uint4 m2  = meta_cur[mb + 2u];
    float share = as_type<float>(m2.z);

    float view_w = rcfg_f[8];
    float view_h = rcfg_f[9];
    float2 dd = min_image_v7(cam_x, cam_y, pv.x, pv.y, ww, wh, clamp_y);
    float fx = (dd.x / view_w + 0.5f) * float(W);
    float fy = (dd.y / view_h + 0.5f) * float(H);

    float px_per_wu = min(float(W) / view_w, float(H) / view_h);
    float r_px = clamp(r0 * px_per_wu * 1.10f, 0.75f, 4.5f);
    float halo_r = r_px * 2.15f;
    int rad = int(ceil(halo_r));
    if (fx + float(rad) < 0.0f || fx - float(rad) >= float(W) ||
        fy + float(rad) < 0.0f || fy - float(rad) >= float(H)) {
        return;
    }

    float3 col = v7_organic_color(gi, st, he.y, he.w, share, pv.zw, color_mode);
    // High-contrast bioluminescent emission: crisp cell core + silky tissue-continuity halo
    float lum = (0.48f + 0.62f * tanh(he.y * 0.28f)) * (0.78f + 0.30f * min(length(st), 1.4f));
    float sig_core = max(r_px * 0.48f, 0.42f);
    float sig_halo = max(r_px * 1.45f, 1.05f);
    float inv_core = 0.5f / (sig_core * sig_core);
    float inv_halo = 0.5f / (sig_halo * sig_halo);
    float cut2 = halo_r * halo_r;

    int x0 = max(int(floor(fx)) - rad, 0);
    int x1 = min(int(floor(fx)) + rad, W - 1);
    int y0 = max(int(floor(fy)) - rad, 0);
    int y1 = min(int(floor(fy)) + rad, H - 1);

    for (int py = y0; py <= y1; ++py) {
        float dy = (float(py) + 0.5f) - fy;
        for (int px = x0; px <= x1; ++px) {
            float dx = (float(px) + 0.5f) - fx;
            float d2 = dx * dx + dy * dy;
            if (d2 > cut2) continue;
            float w = (exp(-d2 * inv_core) + 0.30f * exp(-d2 * inv_halo)) * lum;
            uint idx = uint((py * W + px) * 4);
            atomic_add_f32(&hdr_buf[idx + 0u], col.x * w);
            atomic_add_f32(&hdr_buf[idx + 1u], col.y * w);
            atomic_add_f32(&hdr_buf[idx + 2u], col.z * w);
            atomic_add_f32(&hdr_buf[idx + 3u], w);
        }
    }
}

kernel void v7_render_tonemap_darkfield(
    const device uint* cfg_u    [[buffer(0)]],
    const device uint* rcfg_u   [[buffer(1)]],
    const device float* rcfg_f  [[buffer(2)]],
    const device uint* barrier  [[buffer(3)]],
    const device uint* hdr_buf  [[buffer(4)]],
    device uint* out_rgba8      [[buffer(5)]],
    uint tid [[thread_position_in_grid]]
) {
    (void)barrier;
    int W = int(rcfg_u[0]);
    int H = int(rcfg_u[1]);
    if (int(tid) >= W * H) return;

    float exposure = rcfg_f[3];
    uint idx = tid * 4u;
    float3 hdr_rgb = float3(
        as_type<float>(hdr_buf[idx + 0u]),
        as_type<float>(hdr_buf[idx + 1u]),
        as_type<float>(hdr_buf[idx + 2u])
    );
    float w_sum = as_type<float>(hdr_buf[idx + 3u]);

    float3 bio_rgb = float3(0.0f);
    if (w_sum > 1e-6f) {
        float3 avg_col = clamp(hdr_rgb / w_sum, 0.0f, 1.0f);
        float density = w_sum * exposure;
        float lum = 1.0f - exp(-density * 1.45f);
        lum = pow(clamp(lum, 0.0f, 1.0f), 0.86f);
        // Subtle jewel-core specular lift at dense tissue crests (never washes to white!)
        float hot = clamp((density - 2.6f) * 0.055f, 0.0f, 0.22f);
        bio_rgb = mix(avg_col, float3(1.0f, 0.99f, 0.95f), hot) * lum;
    }

    int px = int(tid) % W;
    int py = int(tid) / W;
    float ww = rcfg_f[4];
    float wh = rcfg_f[5];
    float view_w = rcfg_f[8];
    float view_h = rcfg_f[9];
    bool clamp_y = (rcfg_f[7] > 0.5f);
    float dx_raw = ((float(px) + 0.5f) / float(W) - 0.5f) * view_w;
    float dy_raw = ((float(py) + 0.5f) / float(H) - 0.5f) * view_h;
    float wy_raw = rcfg_f[1] + dy_raw;
    if (fabs(dx_raw) > 0.5f * ww ||
        (clamp_y ? (wy_raw < 0.0f || wy_raw >= wh) : (fabs(dy_raw) > 0.5f * wh))) {
        out_rgba8[tid] = pack_rgba8(float3(0.0f));
        return;
    }

    // Pixel-exact anti-aliased analytical SDF granite barriers (ZERO Atari staircase walls!)
    if (rcfg_u[3] != 0u && cfg_u[CU_LAYOUT_ID] != 0u) {
        float px_wu = max(view_w / float(W), view_h / float(H));
        float wx = wrap_pos(rcfg_f[0] + dx_raw, ww);
        float wy = clamp_y ? wy_raw : wrap_pos(wy_raw, wh);
        float3 sdf_n = v7_barrier_sdf_msl(wx, wy, ww, wh, cfg_u);
        if (sdf_n.x < px_wu) {
            float cov = smoothstep(px_wu, -px_wu, sdf_n.x);
            float3 stone = v7_shade_stone_sdf(sdf_n, px_wu);
            bio_rgb = mix(bio_rgb, stone, cov);
        }
    }

    out_rgba8[tid] = pack_rgba8(bio_rgb);
}

// ─── True 3D Clipped-Sphere / Beveled-Voronoi Cellular Microscopy Kernel (4x - 130x) ───
// Isolated cells render as plump 3D specular spheres; pairs render as split hemispheres;
// 1D chains/rings render as tightly stacked 3D pillow coins; dense tissues render as
// 3D-domed beveled Voronoi foam with directional lighting & crevice ambient occlusion!
kernel void v7_render_organic_voronoi(
    const device uint* cfg_u     [[buffer(0)]],
    const device uint* rcfg_u    [[buffer(1)]],
    const device float* rcfg_f   [[buffer(2)]],
    const device uint* barrier   [[buffer(3)]],
    const device uint* bin_head  [[buffer(4)]],
    const device uint* org_next  [[buffer(5)]],
    const device float4* org_cur [[buffer(6)]],
    const device uint4* meta_cur [[buffer(7)]],
    device uint* out_rgba8       [[buffer(8)]],
    uint tid [[thread_position_in_grid]]
) {
    (void)barrier;
    int W = int(rcfg_u[0]);
    int H = int(rcfg_u[1]);
    if (int(tid) >= W * H) return;

    int px = int(tid) % W;
    int py = int(tid) / W;
    float ww = rcfg_f[4];
    float wh = rcfg_f[5];
    float r0 = rcfg_f[6];
    bool clamp_y = (rcfg_f[7] > 0.5f);
    float view_w = rcfg_f[8];
    float view_h = rcfg_f[9];
    float px_wu = max(view_w / float(W), view_h / float(H));
    float dx_raw = ((float(px) + 0.5f) / float(W) - 0.5f) * view_w;
    float dy_raw = ((float(py) + 0.5f) / float(H) - 0.5f) * view_h;
    float wy_raw = rcfg_f[1] + dy_raw;
    if (fabs(dx_raw) > 0.5f * ww ||
        (clamp_y ? (wy_raw < 0.0f || wy_raw >= wh) : (fabs(dy_raw) > 0.5f * wh))) {
        out_rgba8[tid] = pack_rgba8(float3(0.0f));
        return;
    }
    float wx = wrap_pos(rcfg_f[0] + dx_raw, ww);
    float wy = clamp_y ? wy_raw : wrap_pos(wy_raw, wh);

    // Pixel-exact anti-aliased analytical SDF granite barrier
    float stone_cov = 0.0f;
    float3 stone_rgb = float3(0.0f);
    if (rcfg_u[3] != 0u && cfg_u[CU_LAYOUT_ID] != 0u) {
        float3 sdf_n = v7_barrier_sdf_msl(wx, wy, ww, wh, cfg_u);
        if (sdf_n.x <= -px_wu) {
            out_rgba8[tid] = pack_rgba8(v7_shade_stone_sdf(sdf_n, px_wu));
            return;
        }
        if (sdf_n.x < px_wu) {
            stone_cov = smoothstep(px_wu, -px_wu, sdf_n.x);
            stone_rgb = v7_shade_stone_sdf(sdf_n, px_wu);
        }
    }

    int bx = int(cfg_u[CU_BX]);
    int by = int(cfg_u[CU_BY]);
    int ix0 = clamp(int(floor((wx / ww) * float(bx))), 0, bx - 1);
    int iy0 = clamp(int(floor((wy / wh) * float(by))), 0, by - 1);

    float r_vis = r0 * 1.18f;
    float r_vis2 = r_vis * r_vis;
    float best1 = 1e9f;
    float2 best1_pos = float2(0.0f);
    float2 rel1 = float2(0.0f);
    uint best_id = V7_NO_IDX;

    // Pass 1: exact nearest cell center
    for (int dy_b = -1; dy_b <= 1; ++dy_b) {
        int ny = iy0 + dy_b;
        if (clamp_y) {
            if (ny < 0 || ny >= by) continue;
        } else {
            ny = (ny + by) % by;
        }
        for (int dx_b = -1; dx_b <= 1; ++dx_b) {
            int nx = (ix0 + dx_b + bx) % bx;
            uint j = bin_head[uint(ny * bx + nx)];
            uint scanned = 0u;
            while (j != V7_NO_IDX && scanned < 64u) {
                scanned++;
                float4 pv = org_cur[j * uint(ORG_F4)];
                float2 dd = min_image_v7(pv.x, pv.y, wx, wy, ww, wh, clamp_y);
                float d2 = dot(dd, dd);
                if (d2 < r_vis2 && d2 < best1 * best1) {
                    best1 = sqrt(d2);
                    best1_pos = pv.xy;
                    rel1 = dd;
                    best_id = j;
                }
                j = org_next[j];
            }
        }
    }

    if (best_id == V7_NO_IDX || best1 > r_vis) {
        out_rgba8[tid] = pack_rgba8(mix(float3(0.0f), stone_rgb, stone_cov));
        return;
    }

    // Pass 2: exact multi-neighbor Voronoi half-plane bisector distance + closest wall normal
    float min_bis = r_vis * 2.0f;
    float2 wall_n = float2(0.0f);
    float max_nb2 = (2.45f * r_vis) * (2.45f * r_vis);
    for (int dy_b = -1; dy_b <= 1; ++dy_b) {
        int ny = iy0 + dy_b;
        if (clamp_y) {
            if (ny < 0 || ny >= by) continue;
        } else {
            ny = (ny + by) % by;
        }
        for (int dx_b = -1; dx_b <= 1; ++dx_b) {
            int nx = (ix0 + dx_b + bx) % bx;
            uint j = bin_head[uint(ny * bx + nx)];
            uint scanned = 0u;
            while (j != V7_NO_IDX && scanned < 64u) {
                scanned++;
                if (j != best_id) {
                    float4 pv_j = org_cur[j * uint(ORG_F4)];
                    float2 pij = min_image_v7(best1_pos.x, best1_pos.y, pv_j.x, pv_j.y, ww, wh, clamp_y);
                    float sep2 = dot(pij, pij);
                    if (sep2 > 1e-6f && sep2 < max_nb2) {
                        float sep = sqrt(sep2);
                        float2 nij = pij * (1.0f / sep);
                        float bis_d = 0.5f * sep - dot(rel1, nij);
                        if (bis_d < min_bis) {
                            min_bis = bis_d;
                            wall_n = nij;
                        }
                    }
                }
                j = org_next[j];
            }
        }
    }

    uint ob = best_id * uint(ORG_F4);
    uint mb = best_id * uint(META_U4);
    float4 pv = org_cur[ob + 0u];
    float4 he = org_cur[ob + 1u];
    float4 st = org_cur[ob + 2u];
    float4 gi = org_cur[ob + 4u];
    float share = as_type<float>(meta_cur[mb + 2u].z);

    float3 col = v7_organic_color(gi, st, he.y, he.w, share, pv.zw, rcfg_u[2]);

    // True 3D spherical-dome normal + beveled pillow crease at neighbor contact walls!
    float2 rn_v = rel1 / r_vis;
    float r2 = clamp(dot(rn_v, rn_v), 0.0f, 0.99f);
    float3 n_sphere = normalize(float3(rn_v.x, rn_v.y, sqrt(max(1.0f - r2, 0.04f))));
    float bevel_w = r0 * 0.34f;
    float bevel_t = clamp(1.0f - min_bis / bevel_w, 0.0f, 1.0f);
    bevel_t = bevel_t * bevel_t;
    float3 n_wall = normalize(float3(wall_n.x, wall_n.y, 0.32f));
    float3 N = normalize(mix(n_sphere, n_wall, bevel_t * 0.78f));

    // Directional 3D key light + cool ambient bounce + crisp Blinn-Phong specular sheen
    float3 L = normalize(float3(-0.46f, -0.58f, 0.67f));
    float3 H_vec = normalize(L + float3(0.0f, 0.0f, 1.0f));
    float diff = max(dot(N, L), 0.0f);
    float spec = pow(max(dot(N, H_vec), 0.0f), 26.0f);
    float rim = pow(1.0f - max(N.z, 0.0f), 2.4f);

    // Crevice ambient occlusion right along Voronoi contact planes + soft outer sphere edge
    float aa = max(px_wu * 1.15f, r0 * 0.04f);
    float crease_ao = 0.22f + 0.78f * smoothstep(0.0f, max(r0 * 0.16f, aa), min_bis);
    float outer_cov = smoothstep(r_vis, r_vis - aa * 1.35f, best1);
    float energy_lift = 0.62f + 0.42f * tanh(he.y * 0.26f);

    float3 lit = col * ((0.22f + 0.88f * diff) * energy_lift * crease_ao)
               + float3(0.46f, 0.48f, 0.52f) * (spec * crease_ao)
               - col * (0.24f * rim);
    float3 rgb = clamp(lit * rcfg_f[3] * outer_cov, 0.0f, 1.0f);
    rgb = mix(rgb, stone_rgb, stone_cov);
    out_rgba8[tid] = pack_rgba8(rgb);
}

// ─── Gate G5 Honest Raw Field Diagnostic Renderer ───────────────────────────
kernel void v7_render_raw_field(
    const device uint* cfg_u     [[buffer(0)]],
    const device uint* rcfg_u    [[buffer(1)]],
    const device float* rcfg_f   [[buffer(2)]],
    const device uint* barrier   [[buffer(3)]],
    const device float* field_cur [[buffer(4)]],
    device uint* out_rgba8       [[buffer(5)]],
    uint tid [[thread_position_in_grid]]
) {
    int W = int(rcfg_u[0]);
    int H = int(rcfg_u[1]);
    if (int(tid) >= W * H) return;
    int px = int(tid) % W;
    int py = int(tid) / W;
    float ww = rcfg_f[4];
    float wh = rcfg_f[5];
    bool clamp_y = (rcfg_f[7] > 0.5f);
    float view_w = rcfg_f[8];
    float view_h = rcfg_f[9];
    float dx_raw = ((float(px) + 0.5f) / float(W) - 0.5f) * view_w;
    float dy_raw = ((float(py) + 0.5f) / float(H) - 0.5f) * view_h;
    float wy_raw = rcfg_f[1] + dy_raw;
    if (fabs(dx_raw) > 0.5f * ww ||
        (clamp_y ? (wy_raw < 0.0f || wy_raw >= wh) : (fabs(dy_raw) > 0.5f * wh))) {
        out_rgba8[tid] = pack_rgba8(float3(0.0f));
        return;
    }
    float wx = wrap_pos(rcfg_f[0] + dx_raw, ww);
    float wy = clamp_y ? wy_raw : wrap_pos(wy_raw, wh);
    float px_wu = max(view_w / float(W), view_h / float(H));
    float stone_cov = 0.0f;
    float3 stone_rgb = float3(0.0f);
    if (rcfg_u[3] != 0u && cfg_u[CU_LAYOUT_ID] != 0u) {
        float3 sdf_n = v7_barrier_sdf_msl(wx, wy, ww, wh, cfg_u);
        if (sdf_n.x <= -px_wu) {
            out_rgba8[tid] = pack_rgba8(v7_shade_stone_sdf(sdf_n, px_wu));
            return;
        }
        if (sdf_n.x < px_wu) {
            stone_cov = smoothstep(px_wu, -px_wu, sdf_n.x);
            stone_rgb = v7_shade_stone_sdf(sdf_n, px_wu);
        }
    }
    int gw = int(cfg_u[CU_GX]);
    int gh = int(cfg_u[CU_GY]);
    float gx_f = wx / ww * float(gw) - 0.5f;
    float gy_f = wy / wh * float(gh) - 0.5f;
    float3 rgb;
    float exp_gain = max(rcfg_f[3], 0.05f);
    if (rcfg_u[4] == 4u) {
        // raw-scent: 4 signed morphogen channels mapped cleanly with chromaticity-preserving compression
        float s0 = sample_plane_v7(field_cur, PLANE_SCENT0 + 0, gx_f, gy_f, gw, gh, clamp_y);
        float s1 = sample_plane_v7(field_cur, PLANE_SCENT0 + 1, gx_f, gy_f, gw, gh, clamp_y);
        float s2 = sample_plane_v7(field_cur, PLANE_SCENT0 + 2, gx_f, gy_f, gw, gh, clamp_y);
        float s3 = sample_plane_v7(field_cur, PLANE_SCENT0 + 3, gx_f, gy_f, gw, gh, clamp_y);
        float3 pos_c = float3(
            max(s0, 0.0f) + 0.65f * max(s3, 0.0f) + 0.45f * max(-s1, 0.0f),
            max(s1, 0.0f) + 0.65f * max(-s3, 0.0f) + 0.45f * max(-s2, 0.0f),
            max(s2, 0.0f) + 0.65f * max(-s0, 0.0f) + 0.45f * max(s3, 0.0f)
        ) * (0.28f * exp_gain);
        float m = max(pos_c.x, max(pos_c.y, pos_c.z));
        rgb = (m > 1e-6f) ? (pos_c * (tanh(m) / m)) : float3(0.0f);
    } else {
        // raw-energy: ambient cyan-green + organic warm amber
        float ea = sample_plane_v7(field_cur, PLANE_E_AMB, gx_f, gy_f, gw, gh, clamp_y);
        float eo = sample_plane_v7(field_cur, PLANE_E_ORG, gx_f, gy_f, gw, gh, clamp_y);
        rgb = float3(
            tanh(eo * 1.4f * exp_gain),
            tanh((ea * 0.95f + eo * 0.75f) * exp_gain),
            tanh(ea * 1.25f * exp_gain)
        );
    }
    rgb = mix(rgb, stone_rgb, stone_cov);
    out_rgba8[tid] = pack_rgba8(rgb);
}
