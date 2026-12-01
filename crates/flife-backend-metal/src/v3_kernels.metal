// FrankenLife Version 3 (`field-ecology-v3`) 100% GPU-Resident Apple Silicon
// Metal Compute Kernels (`V3-09`).
//
// Matches `V3World` (Reference CPU) and `cuda/v3_kernels.cuh` (RTX 4090 CUDA)
// across all physics equations, invariants (INV-01..05, INV-07, INV-08, INV-11,
// INV-13), and modular A/B configuration switches.

#include <metal_stdlib>
using namespace metal;

constant int V3_PLANES = 21;
constant int V3_MOMENTS = 8;
constant int V3_MORPHOGENS = 8;
constant int V3_REC_LEN = 8;
constant int V3_INPUT_LEN = 64;
constant int V3_RAW_OUT_LEN = 52;

constant int PLANE_ENERGY = 0;
constant int PLANE_MOMENT0 = 1;
constant int PLANE_MORPH0 = 9;
constant int PLANE_DENSITY = 17;
constant int PLANE_UX = 18;
constant int PLANE_UY = 19;
constant int PLANE_BARRIER = 20;

// Derived buffer offsets (in multiples of `cells`)
constant int DER_EFAR = 0;
constant int DER_PRES = 1;
constant int DER_VORT = 2;
constant int DER_WPROX = 3;

// Fluid scratch offsets (in multiples of `cells`)
constant int FW_TMP0 = 0;   // 9 planes: 0..9
constant int FW_FACEU = 9;
constant int FW_FACEV = 10;
constant int FW_DIV = 11;
constant int FW_PHI = 12;

// Atomic accumulator offsets (in multiples of `cells`)
constant int ACC_DEMAND = 0;
constant int ACC_RATIO = 1;
constant int ACC_DEP_E = 2;
constant int ACC_DEP_M0 = 3;   // 8 planes: 3..11
constant int ACC_DEP_S0 = 11;  // 8 planes: 11..19
constant int ACC_IMP_X = 19;
constant int ACC_IMP_Y = 20;

constant int ORG_META_STRIDE = 16;
constant int ORG_STATE_STRIDE = 32;
constant int ORG_OBS_STRIDE = 88;
constant int BIRTH_REQ_STRIDE = 24;
constant int QUEUE_HDR = 16;

// Queue header indices
constant int Q_ACTIVE = 0;
constant int Q_DUE = 1;
constant int Q_BIRTH = 2;
constant int Q_DEAD = 3;
constant int Q_FREE_TOP = 4;
constant int Q_NEXT_ID_LO = 5;
constant int Q_NEXT_ID_HI = 6;
constant int Q_REFUSED = 7;
constant int Q_BIRTHS_TOTAL = 8;
constant int Q_DEATHS_TOTAL = 9;
constant int Q_SIG_TICK = 10; // per-tick atomic_add_f32 signaling flow (zeroed each tick)
constant int Q_SIG_LO = 11;   // 64-bit micro-energy (1e-6) window signaling accumulator lo
constant int Q_SIG_HI = 12;   // 64-bit micro-energy (1e-6) window signaling accumulator hi

constant float V3_TAUF = 6.28318530717958647692f;
constant float V3_PIF  = 3.14159265358979323846f;

// Parameter buffer layout (128 u32 words; floats passed as u32 bit patterns)
inline float pf(device const uint* p, int idx) { return as_type<float>(p[idx]); }
inline uint  pu(device const uint* p, int idx) { return p[idx]; }
inline ulong pu64(device const uint* p, int lo_idx) {
    return ulong(p[lo_idx]) | (ulong(p[lo_idx + 1]) << 32ul);
}

// Parameter indices (must match `pack_params` in `v3.rs` 1:1!)
constant int P_GX = 0;
constant int P_GY = 1;
constant int P_CAP = 2;
constant int P_MAX_BIRTHS = 3;
constant int P_VARIANT = 4;
constant int P_HIDDEN = 5;
constant int P_EVAL_INTERVAL = 6;
constant int P_TOTAL_PARAMS = 7;
constant int P_B0_OFF = 8;
constant int P_W1_OFF = 9;
constant int P_B1_OFF = 10;
constant int P_WSKIP_OFF = 11;
constant int P_SKIP_OUT = 12;
constant int P_FLAGS = 13; // bit0:morph,1:ambient,2:env,3:pres,4:fluid,5:adv_c,6:adv_m,7:rec,8:ori_bud,9:lysis
constant int P_AMB_MODE = 14;
constant int P_PRES_EOS = 15;
constant int P_SEED_LO = 16;   // 16..17
constant int P_TICK_LO = 18;   // 18..19 (cur_tick)
constant int P_NTICK_LO = 20;  // 20..21 (next_tick)
constant int P_CD_TICKS_LO = 22; // 22..23
// Floats start at 24
constant int P_WORLD_W = 24;
constant int P_WORLD_H = 25;
constant int P_HX = 26;
constant int P_HY = 27;
constant int P_DT = 28;
constant int P_UPTAKE_CAP = 29;
constant int P_UPTAKE_HSAT = 30;
constant int P_MAX_EFF = 31;
constant int P_TOX_SENS = 32;
constant int P_MAX_ACCEL = 33;
constant int P_MAX_SPEED = 34;
constant int P_DRAG_DECAY = 35;
constant int P_DRAG_FCOEFF = 36;
constant int P_BASAL_COST = 37;
constant int P_SENSOR_COST = 38;
constant int P_NEURAL_COST = 39;
constant int P_MOTION_COST = 40;
constant int P_BIRTH_ENERGY = 41;
constant int P_EMIT_MAX_RATE = 42;
constant int P_EMIT_GATE = 43;
constant int P_EMIT_ZERO_DIR = 44;
constant int P_EMIT_EFF = 45;
constant int P_REPRO_MAX_RATE = 46;
constant int P_REPRO_MIN_P_BEF = 47;
constant int P_REPRO_MIN_P_AFT = 48;
constant int P_REPRO_MIN_C = 49;
constant int P_REPRO_MIN_FRAC = 50;
constant int P_REPRO_MAX_FRAC = 51;
constant int P_ED_SCALE = 52;
constant int P_COMP_FLOOR = 53;
constant int P_GRAD_LEN = 54;
constant int P_INT_E_SCALE = 55;
constant int P_AGE_SCALE = 56;
constant int P_VEL_SCALE = 57;
constant int P_DE_SCALE = 58;
constant int P_MUT_W_PROB = 59;
constant int P_MUT_W_STD = 60;
constant int P_MORPH_SEC_COST = 61;
constant int P_MORPH_MAX_RATE = 62;
constant int P_MORPH_SENSE_SCALE = 63;
constant int P_MORPH_GRAD_SCALE = 64;
constant int P_AMB_POWER = 65;
constant int P_AMB_GRAD_Y = 66;
constant int P_AMB_WAVE_AMP = 67;
constant int P_AMB_WAVE_PER = 68;
constant int P_AMB_PURITY = 69;
constant int P_WALL_REST = 70;
constant int P_GRAV_X = 71;
constant int P_GRAV_Y = 72;
constant int P_PRES_KAPPA = 73;
constant int P_PRES_REST = 74;
constant int P_PRES_MAX = 75;
constant int P_PRES_GAIN = 76;
constant int P_DENS_SCALE = 77;
constant int P_FLUID_REACT = 78;
constant int P_FLUID_MAX_SPD = 79;
constant int P_FLUID_VORT_TURN = 80;
constant int P_NUT_CHEMO = 81;
constant int P_MORPH_CHEMO = 82;
constant int P_THRUST_GAIN = 83;
constant int P_TURN_LIMIT = 84;
constant int P_EPI_GATE_BIAS = 85;
constant int P_ASYM_KICK = 86;
constant int P_BUD_RADIUS = 87;
constant int P_THROTTLE_FLOOR = 88;
constant int P_CORR_NEURON_P = 89;
constant int P_CORR_CHAN_P = 90;
constant int P_SKIP_REFLEX_P = 91;
constant int P_CORR_STD = 92;
constant int P_CHEM_MUT_STD = 93;
constant int P_EPI_MUT_STD = 94;
constant int P_LYSIS_RATE = 95;
constant int P_LYSIS_EFF = 96;
constant int P_SYMP_WASTE = 97;
constant int P_SEN_SCALE = 98;
constant int P_SEN_MAX_MULT = 99;
// Per-dispatch transient args (100..108)
constant int P_ARG0 = 100;
constant int P_ARG1 = 101;
constant int P_ARG2 = 102;
// V3.1 persistent feature params (108..117)
constant int P_LYSIS_MODE = 108;   // 0=self-anti, 1=symplectic, 2=forward-kin
constant int P_CANOPY_SHADE = 109;
constant int P_TJ_KAPPA = 110;
constant int P_GENOME_MUT_P = 111;
constant int P_CHEM_MUT_P = 112;
constant int P_MORPH_L0 = 113;     // 113..=116: 4 octave diffusion lengths L_oct
constant int P_ARG3 = 103;
constant int P_ARG4 = 104;
constant int P_ARG5 = 105;
constant int P_ARG6 = 106;
constant int P_ARG7 = 107;

inline bool flag_on(device const uint* p, uint bit) { return (pu(p, P_FLAGS) & (1u << bit)) != 0u; }

// Portable atomic float add via atomic_uint CAS (works across all Metal versions)
inline void atomic_add_f32(device atomic_uint* addr, float val) {
    if (val == 0.0f || !isfinite(val)) return;
    uint expected = atomic_load_explicit(addr, memory_order_relaxed);
    for (int iter = 0; iter < 128; ++iter) {
        float next = as_type<float>(expected) + val;
        if (atomic_compare_exchange_weak_explicit(
                addr, &expected, as_type<uint>(next),
                memory_order_relaxed, memory_order_relaxed)) {
            break;
        }
    }
}

inline float rem_euclid_f(float x, float m) {
    float r = fmod(x, m);
    return (r < 0.0f) ? (r + m) : r;
}

inline int mod_i(int x, int m) {
    int r = x % m;
    return (r < 0) ? (r + m) : r;
}

inline float sigmoid_f(float x) {
    if (x >= 0.0f) { float e = exp(-x); return 1.0f / (1.0f + e); }
    else           { float e = exp(x);  return e / (1.0f + e); }
}

inline float expm1_neg_f(float x) {
    if (x <= 0.0f) return 0.0f;
    if (x < 1e-4f) return x - 0.5f * x * x + (1.0f / 6.0f) * x * x * x;
    return 1.0f - exp(-x);
}

// ---------------------------------------------------------------------------
// Native 64-bit Philox4x64-10 Semantic RNG on Apple Silicon (INV-11)
// ---------------------------------------------------------------------------
struct Philox4 { ulong w0, w1, w2, w3; };

inline Philox4 philox4x64_10(ulong key0, ulong key1, ulong c0, ulong c1, ulong c2, ulong c3) {
    c0 += 1ul;
    if (c0 == 0ul) { c1 += 1ul; if (c1 == 0ul) { c2 += 1ul; if (c2 == 0ul) c3 += 1ul; } }
    const ulong M0 = 0xD2E7470EE14C6C93ul;
    const ulong M1 = 0xCA5A826395121157ul;
    const ulong W0 = 0x9E3779B97F4A7C15ul;
    const ulong W1 = 0xBB67AE8584CAA73Bul;
    ulong k0 = key0, k1 = key1;
    for (int r = 0; r < 10; ++r) {
        ulong hi0 = mulhi(M0, c0); ulong lo0 = M0 * c0;
        ulong hi1 = mulhi(M1, c2); ulong lo1 = M1 * c2;
        ulong nc0 = hi1 ^ c1 ^ k0;
        ulong nc1 = lo1;
        ulong nc2 = hi0 ^ c3 ^ k1;
        ulong nc3 = lo0;
        c0 = nc0; c1 = nc1; c2 = nc2; c3 = nc3;
        k0 += W0; k1 += W1;
    }
    return Philox4{c0, c1, c2, c3};
}

constant ulong STREAM_FOUNDERS = 0x666f756e64657273ul;
constant ulong STREAM_MUTATION = 0x6d75746174696f6eul;
constant ulong STREAM_BIRTH    = 0x6269727468696e67ul;

inline ulong make_lane(ulong kind, ulong idx) { return (kind << 48ul) | (idx & 0x0000fffffffffffful); }
inline float half_open_f(ulong w) { return float(w >> 40ul) * (1.0f / 16777216.0f); }
inline float open_unit_f(ulong w) { return (float(w >> 40ul) + 0.5f) * (1.0f / 16777216.0f); }

inline float2 box_muller_f(ulong w0, ulong w1) {
    float r = sqrt(-2.0f * log(open_unit_f(w0)));
    float a = V3_TAUF * half_open_f(w1);
    return float2(r * cos(a), r * sin(a));
}

inline uint stable_phase_u(ulong id, uint interval) {
    if (interval <= 1u) return 0u;
    ulong x = id * 0x9E3779B97F4A7C15ul;
    x ^= (x >> 30ul);
    x *= 0xBF58476D1CE4E5B9ul;
    x ^= (x >> 27ul);
    return uint(x % ulong(interval));
}

// ---------------------------------------------------------------------------
// Precomputed Bilinear Dual-Cell Stencil
// ---------------------------------------------------------------------------
struct BilinStencil {
    int i00, i10, i01, i11;
    float w00, w10, w01, w11;
    float tx, ty;
    float inv_hx, inv_hy;
};

inline BilinStencil make_stencil(float px, float py, int gx, int gy, float inv_hx, float inv_hy) {
    float fx = px * inv_hx - 0.5f;
    float fy = py * inv_hy - 0.5f;
    float fxf = floor(fx);
    float fyf = floor(fy);
    int ix0 = mod_i(int(fxf), gx);
    int iy0 = mod_i(int(fyf), gy);
    int ix1 = (ix0 + 1 < gx) ? (ix0 + 1) : 0;
    int iy1 = (iy0 + 1 < gy) ? (iy0 + 1) : 0;
    float tx = fx - fxf;
    float ty = fy - fyf;
    BilinStencil st;
    st.i00 = iy0 * gx + ix0; st.i10 = iy0 * gx + ix1;
    st.i01 = iy1 * gx + ix0; st.i11 = iy1 * gx + ix1;
    st.tx = tx; st.ty = ty;
    st.w00 = (1.0f - tx) * (1.0f - ty); st.w10 = tx * (1.0f - ty);
    st.w01 = (1.0f - tx) * ty;          st.w11 = tx * ty;
    st.inv_hx = inv_hx; st.inv_hy = inv_hy;
    return st;
}

inline float3 sample_grad(device const float* plane, thread const BilinStencil& st) {
    float v00 = plane[st.i00], v10 = plane[st.i10], v01 = plane[st.i01], v11 = plane[st.i11];
    float val = st.w00 * v00 + st.w10 * v10 + st.w01 * v01 + st.w11 * v11;
    float gx = ((1.0f - st.ty) * (v10 - v00) + st.ty * (v11 - v01)) * st.inv_hx;
    float gy = ((1.0f - st.tx) * (v01 - v00) + st.tx * (v11 - v10)) * st.inv_hy;
    return float3(val, gx, gy);
}

inline float sample_val(device const float* plane, thread const BilinStencil& st) {
    return st.w00 * plane[st.i00] + st.w10 * plane[st.i10]
         + st.w01 * plane[st.i01] + st.w11 * plane[st.i11];
}

inline void cic_weights(thread const BilinStencil& st, device const float* barrier,
                        thread int idx[4], thread float w[4]) {
    idx[0] = st.i00; idx[1] = st.i10; idx[2] = st.i01; idx[3] = st.i11;
    float raw[4] = {st.w00, st.w10, st.w01, st.w11};
    float sum = 0.0f;
    for (int i = 0; i < 4; ++i) {
        if (barrier[idx[i]] <= 0.5f) { w[i] = raw[i]; sum += raw[i]; }
        else w[i] = 0.0f;
    }
    if (sum > 0.0f) {
        float inv = 1.0f / sum;
        for (int i = 0; i < 4; ++i) w[i] *= inv;
    }
}

inline int cell_of_pos(float px, float py, int gx, int gy, float inv_hx, float inv_hy) {
    return mod_i(int(floor(py * inv_hy)), gy) * gx + mod_i(int(floor(px * inv_hx)), gx);
}

// ---------------------------------------------------------------------------
// Utility & Queue Reset / Active-List Kernels
// ---------------------------------------------------------------------------
kernel void v3_zero_u32(device uint* buf [[buffer(0)]],
                        device const uint* p [[buffer(1)]],
                        uint gid [[thread_position_in_grid]]) {
    uint start = pu(p, P_ARG0);
    uint len = pu(p, P_ARG1);
    if (gid < len) buf[start + gid] = 0u;
}

kernel void v3_copy_f32(device const float* src [[buffer(0)]],
                        device float* dst [[buffer(1)]],
                        device const uint* p [[buffer(2)]],
                        uint gid [[thread_position_in_grid]]) {
    uint src_off = pu(p, P_ARG0);
    uint dst_off = pu(p, P_ARG1);
    uint len = pu(p, P_ARG2);
    if (gid < len) dst[dst_off + gid] = src[src_off + gid];
}

kernel void v3_build_active(device const uint* org_meta [[buffer(0)]],
                            device atomic_uint* queues [[buffer(1)]],
                            device const uint* p [[buffer(2)]],
                            uint gid [[thread_position_in_grid]]) {
    uint cap = pu(p, P_CAP);
    if (gid >= cap) return;
    if (org_meta[gid * ORG_META_STRIDE] != 0u) {
        uint pos = atomic_fetch_add_explicit(&queues[Q_ACTIVE], 1u, memory_order_relaxed);
        atomic_store_explicit(&queues[QUEUE_HDR + pos], gid, memory_order_relaxed);
    }
}

// ---------------------------------------------------------------------------
// Field PDE Kernels: Batched Diffusion, Ambient, Blur, Wall Prox, Fluid, Advect
// ---------------------------------------------------------------------------
kernel void v3_diffuse_planes(device const float* src_buf [[buffer(0)]],
                              device const float* barrier_buf [[buffer(1)]],
                              device float* dst_buf [[buffer(2)]],
                              device const uint* p [[buffer(3)]],
                              uint gid [[thread_position_in_grid]]) {
    int gx = int(pu(p, P_GX)), gy = int(pu(p, P_GY));
    int cells = gx * gy;
    int n_planes = int(pu(p, P_ARG2));
    int total = cells * n_planes;
    if (int(gid) >= total) return;

    int pl = int(gid) / cells;
    int idx = int(gid) - pl * cells;
    int y = idx / gx, x = idx - y * gx;

    int src_off = int(pu(p, P_ARG0)) + pl * cells;
    int dst_off = int(pu(p, P_ARG1)) + pl * cells;
    device const float* barrier = barrier_buf + PLANE_BARRIER * cells;

    if (barrier[idx] > 0.5f) {
        dst_buf[dst_off + idx] = 0.0f;
        return;
    }
    int xw = (x > 0) ? (x - 1) : (gx - 1);
    int xe = (x + 1 < gx) ? (x + 1) : 0;
    int ys = (y > 0) ? (y - 1) : (gy - 1);
    int yn = (y + 1 < gy) ? (y + 1) : 0;
    int iw = y * gx + xw, ie = y * gx + xe, is = ys * gx + x, in_ = yn * gx + x;

    float ax = pf(p, P_ARG3), ay = pf(p, P_ARG4), dec = pf(p, P_ARG5);
    uint clamp_mode = pu(p, P_ARG6); // 0=none, 1=conserved (e+m, with optional TJ), 2=morphogens
    float tj_k = (clamp_mode == 1u) ? pf(p, P_TJ_KAPPA) : 0.0f;
    float ww, we, ws, wn;
    if (tj_k > 0.0f) {
        device const float* rho = barrier_buf + PLANE_DENSITY * cells;
        float pc = 0.04f + 0.96f / (1.0f + tj_k * max(0.0f, rho[idx]));
        float pw = 0.04f + 0.96f / (1.0f + tj_k * max(0.0f, rho[iw]));
        float pe = 0.04f + 0.96f / (1.0f + tj_k * max(0.0f, rho[ie]));
        float ps = 0.04f + 0.96f / (1.0f + tj_k * max(0.0f, rho[is]));
        float pn = 0.04f + 0.96f / (1.0f + tj_k * max(0.0f, rho[in_]));
        ww = (barrier[iw] <= 0.5f) ? (ax * (2.0f * pc * pw) / (pc + pw)) : 0.0f;
        we = (barrier[ie] <= 0.5f) ? (ax * (2.0f * pc * pe) / (pc + pe)) : 0.0f;
        ws = (barrier[is] <= 0.5f) ? (ay * (2.0f * pc * ps) / (pc + ps)) : 0.0f;
        wn = (barrier[in_] <= 0.5f) ? (ay * (2.0f * pc * pn) / (pc + pn)) : 0.0f;
    } else {
        ww = (barrier[iw] <= 0.5f) ? ax : 0.0f;
        we = (barrier[ie] <= 0.5f) ? ax : 0.0f;
        ws = (barrier[is] <= 0.5f) ? ay : 0.0f;
        wn = (barrier[in_] <= 0.5f) ? ay : 0.0f;
    }
    float wself = 1.0f - (ww + we + ws + wn);
    device const float* s = src_buf + src_off;
    float val = wself * s[idx] + ww * s[iw] + we * s[ie] + ws * s[is] + wn * s[in_];
    bool clamp_nn = (clamp_mode == 2u) || (clamp_mode == 1u && pl == 0);
    if (clamp_nn && val < 0.0f) val = 0.0f;
    val *= dec;
    if (clamp_nn && val < 0.0f) val = 0.0f;
    dst_buf[dst_off + idx] = val;
}

kernel void v3_ambient(device float* field [[buffer(0)]],
                       device const uint* p [[buffer(1)]],
                       uint gid [[thread_position_in_grid]]) {
    int gx = int(pu(p, P_GX)), gy = int(pu(p, P_GY));
    int cells = gx * gy;
    if (int(gid) >= cells) return;
    if (!flag_on(p, 1u) || pf(p, P_AMB_POWER) <= 0.0f) return;
    if (field[PLANE_BARRIER * cells + gid] > 0.5f) return;

    int y = int(gid) / gx, x = int(gid) - y * gx;
    float dt = pf(p, P_DT);
    float base_e = pf(p, P_AMB_POWER) * pf(p, P_HX) * pf(p, P_HY) * dt;
    ulong tick = pu64(p, P_TICK_LO);
    float t_sec = (float(tick) + 0.5f) * dt;
    float wp = (pf(p, P_AMB_WAVE_PER) > 0.0f) ? (V3_TAUF * (t_sec / pf(p, P_AMB_WAVE_PER))) : 0.0f;
    float xn = (float(x) + 0.5f) / float(gx);
    float yn = (float(y) + 0.5f) / float(gy);
    float grad_f = 1.0f + pf(p, P_AMB_GRAD_Y) * (2.0f * yn - 1.0f);
    float wave = (pf(p, P_AMB_WAVE_AMP) > 0.0f) ? (pf(p, P_AMB_WAVE_AMP) * sin(wp + V3_TAUF * xn)) : 0.0f;
    float shade_a = max(0.0f, pf(p, P_CANOPY_SHADE));
    float shade = (shade_a > 0.0f) ? exp(-shade_a * max(0.0f, field[PLANE_DENSITY * cells + gid])) : 1.0f;
    float add_e = base_e * max(0.0f, grad_f + wave) * shade;
    if (add_e <= 0.0f) return;

    float before = field[gid];
    float after = before + add_e;
    float actual = after - before;
    field[gid] = after;

    float purity = clamp(pf(p, P_AMB_PURITY), 0.0f, 0.999f);
    uint mode = pu(p, P_AMB_MODE);
    if (purity > 0.0f && mode != 0u) {
        if (mode == 3u) {
            field[PLANE_MOMENT0 * cells + gid] += actual * purity;
        } else {
            float v[8];
            if (mode == 1u) {
                float a = V3_TAUF * yn;
                v[0] = cos(a); v[1] = sin(a); v[2] = cos(2.0f*a); v[3] = sin(2.0f*a);
                v[4] = cos(3.0f*a); v[5] = sin(3.0f*a); v[6] = cos(4.0f*a); v[7] = sin(4.0f*a);
            } else {
                float ax = V3_TAUF * xn, ay = V3_TAUF * yn;
                float cx = cos(ax), sx = sin(ax), cy = cos(ay), sy = sin(ay);
                v[0] = cx*cy; v[1] = sx*cy; v[2] = cx*sy; v[3] = sx*sy;
                v[4] = cos(2.0f*ax + ay); v[5] = sin(2.0f*ax - ay);
                v[6] = cos(ax + 2.0f*ay); v[7] = sin(ax - 2.0f*ay);
            }
            float nsq = 0.0f;
            for (int k = 0; k < 8; ++k) nsq += v[k] * v[k];
            if (nsq > 1e-12f) {
                float inv = rsqrt(nsq) * actual * purity;
                for (int k = 0; k < 8; ++k) field[(PLANE_MOMENT0 + k) * cells + gid] += v[k] * inv;
            }
        }
    }
}

kernel void v3_blur_efar(device const float* src [[buffer(0)]],
                         device const float* barrier_buf [[buffer(1)]],
                         device float* dst [[buffer(2)]],
                         device const uint* p [[buffer(3)]],
                         uint gid [[thread_position_in_grid]]) {
    int gx = int(pu(p, P_GX)), gy = int(pu(p, P_GY)), cells = gx * gy;
    if (int(gid) >= cells) return;
    int src_off = int(pu(p, P_ARG0)), dst_off = int(pu(p, P_ARG1));
    device const float* barrier = barrier_buf + PLANE_BARRIER * cells;
    if (barrier[gid] > 0.5f) { dst[dst_off + gid] = 0.0f; return; }
    int y = int(gid) / gx, x = int(gid) - y * gx;
    int xw = (x > 0) ? (x - 1) : (gx - 1), xe = (x + 1 < gx) ? (x + 1) : 0;
    int ys = (y > 0) ? (y - 1) : (gy - 1), yn = (y + 1 < gy) ? (y + 1) : 0;
    device const float* s = src + src_off;
    float sum = s[gid] * 2.0f, w = 2.0f;
    int nb[4] = {y*gx + xw, y*gx + xe, ys*gx + x, yn*gx + x};
    for (int i = 0; i < 4; ++i) {
        if (barrier[nb[i]] <= 0.5f) { sum += s[nb[i]]; w += 1.0f; }
    }
    dst[dst_off + gid] = sum / w;
}

kernel void v3_wall_prox(device const float* src [[buffer(0)]],
                         device const float* barrier_buf [[buffer(1)]],
                         device float* dst [[buffer(2)]],
                         device const uint* p [[buffer(3)]],
                         uint gid [[thread_position_in_grid]]) {
    int gx = int(pu(p, P_GX)), gy = int(pu(p, P_GY)), cells = gx * gy;
    if (int(gid) >= cells) return;
    int src_off = int(pu(p, P_ARG0)), dst_off = int(pu(p, P_ARG1));
    device const float* barrier = barrier_buf + PLANE_BARRIER * cells;
    if (barrier[gid] > 0.5f) { dst[dst_off + gid] = 1.0f; return; }
    int y = int(gid) / gx, x = int(gid) - y * gx;
    int xw = (x > 0) ? (x - 1) : (gx - 1), xe = (x + 1 < gx) ? (x + 1) : 0;
    int ys = (y > 0) ? (y - 1) : (gy - 1), yn = (y + 1 < gy) ? (y + 1) : 0;
    device const float* s = src + src_off;
    dst[dst_off + gid] = 0.20f * s[gid] + 0.20f * (s[y*gx + xw] + s[y*gx + xe] + s[ys*gx + x] + s[yn*gx + x]);
}

kernel void v3_scatter_density(device const uint* queues [[buffer(0)]],
                               device const float* org_state [[buffer(1)]],
                               device const float* field_next [[buffer(2)]],
                               device atomic_uint* accum [[buffer(3)]],
                               device const uint* p [[buffer(4)]],
                               uint gid [[thread_position_in_grid]]) {
    uint n_active = queues[Q_ACTIVE];
    if (gid >= n_active) return;
    uint s = queues[QUEUE_HDR + gid];
    int gx = int(pu(p, P_GX)), gy = int(pu(p, P_GY)), cells = gx * gy;
    float px = org_state[s * ORG_STATE_STRIDE + 0];
    float py = org_state[s * ORG_STATE_STRIDE + 1];
    BilinStencil st = make_stencil(px, py, gx, gy, 1.0f / pf(p, P_HX), 1.0f / pf(p, P_HY));
    int idx[4]; float w[4];
    cic_weights(st, field_next + PLANE_BARRIER * cells, idx, w);
    for (int j = 0; j < 4; ++j) {
        if (w[j] > 0.0f) atomic_add_f32(&accum[ACC_DEMAND * cells + idx[j]], w[j]);
    }
}

kernel void v3_density_and_pressure(device const uint* accum [[buffer(0)]],
                                    device float* field_next [[buffer(1)]],
                                    device float* derived [[buffer(2)]],
                                    device const uint* p [[buffer(3)]],
                                    uint gid [[thread_position_in_grid]]) {
    int cells = int(pu(p, P_GX)) * int(pu(p, P_GY));
    if (int(gid) >= cells) return;
    if (field_next[PLANE_BARRIER * cells + gid] > 0.5f) {
        field_next[PLANE_DENSITY * cells + gid] = 0.0f;
        derived[DER_PRES * cells + gid] = 0.0f;
        return;
    }
    float rho = as_type<float>(accum[ACC_DEMAND * cells + gid]);
    field_next[PLANE_DENSITY * cells + gid] = rho;
    if (!flag_on(p, 3u) || pf(p, P_PRES_KAPPA) <= 0.0f) {
        derived[DER_PRES * cells + gid] = 0.0f;
        return;
    }
    float ex = max(0.0f, rho - pf(p, P_PRES_REST));
    float kap = pf(p, P_PRES_KAPPA);
    uint eos = pu(p, P_PRES_EOS);
    float raw = (eos == 1u) ? (kap * ex) : ((eos == 3u) ? (kap * ex * ex * ex) : (kap * ex * ex));
    derived[DER_PRES * cells + gid] = min(raw, pf(p, P_PRES_MAX));
}

kernel void v3_clamp_fluid(device float* field_next [[buffer(0)]],
                           device const uint* p [[buffer(1)]],
                           uint gid [[thread_position_in_grid]]) {
    int cells = int(pu(p, P_GX)) * int(pu(p, P_GY));
    if (int(gid) >= cells) return;
    if (field_next[PLANE_BARRIER * cells + gid] > 0.5f || !flag_on(p, 4u)) {
        field_next[PLANE_UX * cells + gid] = 0.0f;
        field_next[PLANE_UY * cells + gid] = 0.0f;
        return;
    }
    float vx = field_next[PLANE_UX * cells + gid];
    float vy = field_next[PLANE_UY * cells + gid];
    float umax = pf(p, P_FLUID_MAX_SPD);
    float sq = vx * vx + vy * vy;
    if (sq > umax * umax && sq > 0.0f) {
        float sc = umax * rsqrt(sq);
        field_next[PLANE_UX * cells + gid] = vx * sc;
        field_next[PLANE_UY * cells + gid] = vy * sc;
    }
}

kernel void v3_fluid_mac_faces(device const float* field_next [[buffer(0)]],
                               device float* fw [[buffer(1)]],
                               device const uint* p [[buffer(2)]],
                               uint gid [[thread_position_in_grid]]) {
    int gx = int(pu(p, P_GX)), gy = int(pu(p, P_GY)), cells = gx * gy;
    if (int(gid) >= cells) return;
    int y = int(gid) / gx, x = int(gid) - y * gx;
    int xe = (x + 1 < gx) ? (x + 1) : 0, yn = (y + 1 < gy) ? (y + 1) : 0;
    device const float* bar = field_next + PLANE_BARRIER * cells;
    device const float* ux = field_next + PLANE_UX * cells;
    device const float* uy = field_next + PLANE_UY * cells;
    bool fc = bar[gid] <= 0.5f;
    fw[FW_FACEU * cells + gid] = (fc && bar[y*gx + xe] <= 0.5f) ? 0.5f * (ux[gid] + ux[y*gx + xe]) : 0.0f;
    fw[FW_FACEV * cells + gid] = (fc && bar[yn*gx + x] <= 0.5f) ? 0.5f * (uy[gid] + uy[yn*gx + x]) : 0.0f;
}

kernel void v3_fluid_div(device const float* field_next [[buffer(0)]],
                         device float* fw [[buffer(1)]],
                         device const uint* p [[buffer(2)]],
                         uint gid [[thread_position_in_grid]]) {
    int gx = int(pu(p, P_GX)), gy = int(pu(p, P_GY)), cells = gx * gy;
    if (int(gid) >= cells) return;
    fw[FW_PHI * cells + gid] = 0.0f;
    if (field_next[PLANE_BARRIER * cells + gid] > 0.5f) { fw[FW_DIV * cells + gid] = 0.0f; return; }
    int y = int(gid) / gx, x = int(gid) - y * gx;
    int xw = (x > 0) ? (x - 1) : (gx - 1), ys = (y > 0) ? (y - 1) : (gy - 1);
    float fu_e = fw[FW_FACEU * cells + gid], fu_w = fw[FW_FACEU * cells + y*gx + xw];
    float fv_n = fw[FW_FACEV * cells + gid], fv_s = fw[FW_FACEV * cells + ys*gx + x];
    fw[FW_DIV * cells + gid] = (fu_e - fu_w) / pf(p, P_HX) + (fv_n - fv_s) / pf(p, P_HY);
}

kernel void v3_fluid_rbgs(device const float* field_next [[buffer(0)]],
                          device float* fw [[buffer(1)]],
                          device const uint* p [[buffer(2)]],
                          uint gid [[thread_position_in_grid]]) {
    int gx = int(pu(p, P_GX)), gy = int(pu(p, P_GY)), cells = gx * gy;
    if (int(gid) >= cells) return;
    int y = int(gid) / gx, x = int(gid) - y * gx;
    int color = int(pu(p, P_ARG0));
    if (((x + y) & 1) != color) return;
    device const float* bar = field_next + PLANE_BARRIER * cells;
    device float* phi = fw + FW_PHI * cells;
    if (bar[gid] > 0.5f) { phi[gid] = 0.0f; return; }
    int xw = (x > 0) ? (x - 1) : (gx - 1), xe = (x + 1 < gx) ? (x + 1) : 0;
    int ys = (y > 0) ? (y - 1) : (gy - 1), yn = (y + 1 < gy) ? (y + 1) : 0;
    float ihx2 = 1.0f / (pf(p, P_HX) * pf(p, P_HX));
    float ihy2 = 1.0f / (pf(p, P_HY) * pf(p, P_HY));
    float sum = 0.0f, diag = 0.0f;
    int iw = y*gx + xw, ie = y*gx + xe, is = ys*gx + x, in_ = yn*gx + x;
    if (bar[iw] <= 0.5f) { sum += phi[iw] * ihx2; diag += ihx2; }
    if (bar[ie] <= 0.5f) { sum += phi[ie] * ihx2; diag += ihx2; }
    if (bar[is] <= 0.5f) { sum += phi[is] * ihy2; diag += ihy2; }
    if (bar[in_] <= 0.5f) { sum += phi[in_] * ihy2; diag += ihy2; }
    if (diag > 0.0f) phi[gid] = (sum - fw[FW_DIV * cells + gid]) / diag;
}

kernel void v3_fluid_project_faces(device const float* field_next [[buffer(0)]],
                                   device float* fw [[buffer(1)]],
                                   device const uint* p [[buffer(2)]],
                                   uint gid [[thread_position_in_grid]]) {
    int gx = int(pu(p, P_GX)), gy = int(pu(p, P_GY)), cells = gx * gy;
    if (int(gid) >= cells) return;
    int y = int(gid) / gx, x = int(gid) - y * gx;
    int xe = (x + 1 < gx) ? (x + 1) : 0, yn = (y + 1 < gy) ? (y + 1) : 0;
    device const float* bar = field_next + PLANE_BARRIER * cells;
    device const float* phi = fw + FW_PHI * cells;
    bool fc = bar[gid] <= 0.5f;
    if (fc && bar[y*gx + xe] <= 0.5f) fw[FW_FACEU * cells + gid] -= (phi[y*gx + xe] - phi[gid]) / pf(p, P_HX);
    else fw[FW_FACEU * cells + gid] = 0.0f;
    if (fc && bar[yn*gx + x] <= 0.5f) fw[FW_FACEV * cells + gid] -= (phi[yn*gx + x] - phi[gid]) / pf(p, P_HY);
    else fw[FW_FACEV * cells + gid] = 0.0f;
}

kernel void v3_fluid_reconstruct(device const float* fw [[buffer(0)]],
                                 device float* field_next [[buffer(1)]],
                                 device const uint* p [[buffer(2)]],
                                 uint gid [[thread_position_in_grid]]) {
    int gx = int(pu(p, P_GX)), gy = int(pu(p, P_GY)), cells = gx * gy;
    if (int(gid) >= cells) return;
    if (field_next[PLANE_BARRIER * cells + gid] > 0.5f) {
        field_next[PLANE_UX * cells + gid] = 0.0f;
        field_next[PLANE_UY * cells + gid] = 0.0f;
        return;
    }
    int y = int(gid) / gx, x = int(gid) - y * gx;
    int xw = (x > 0) ? (x - 1) : (gx - 1), ys = (y > 0) ? (y - 1) : (gy - 1);
    float vx = 0.5f * (fw[FW_FACEU * cells + y*gx + xw] + fw[FW_FACEU * cells + gid]);
    float vy = 0.5f * (fw[FW_FACEV * cells + ys*gx + x] + fw[FW_FACEV * cells + gid]);
    float umax = pf(p, P_FLUID_MAX_SPD);
    float sq = vx * vx + vy * vy;
    if (sq > umax * umax && sq > 0.0f) { float sc = umax * rsqrt(sq); vx *= sc; vy *= sc; }
    field_next[PLANE_UX * cells + gid] = vx;
    field_next[PLANE_UY * cells + gid] = vy;
}

kernel void v3_vorticity(device const float* field_next [[buffer(0)]],
                         device float* derived [[buffer(1)]],
                         device const uint* p [[buffer(2)]],
                         uint gid [[thread_position_in_grid]]) {
    int gx = int(pu(p, P_GX)), gy = int(pu(p, P_GY)), cells = gx * gy;
    if (int(gid) >= cells) return;
    if (!flag_on(p, 4u) || field_next[PLANE_BARRIER * cells + gid] > 0.5f) {
        derived[DER_VORT * cells + gid] = 0.0f;
        return;
    }
    int y = int(gid) / gx, x = int(gid) - y * gx;
    int xw = (x > 0) ? (x - 1) : (gx - 1), xe = (x + 1 < gx) ? (x + 1) : 0;
    int ys = (y > 0) ? (y - 1) : (gy - 1), yn = (y + 1 < gy) ? (y + 1) : 0;
    device const float* ux = field_next + PLANE_UX * cells;
    device const float* uy = field_next + PLANE_UY * cells;
    derived[DER_VORT * cells + gid] = (uy[y*gx + xe] - uy[y*gx + xw]) * (0.5f / pf(p, P_HX))
                                    - (ux[yn*gx + x] - ux[ys*gx + x]) * (0.5f / pf(p, P_HY));
}

kernel void v3_upwind_advect(device const float* field_next [[buffer(0)]],
                             device float* fw [[buffer(1)]],
                             device const uint* p [[buffer(2)]],
                             uint gid [[thread_position_in_grid]]) {
    int gx = int(pu(p, P_GX)), gy = int(pu(p, P_GY)), cells = gx * gy;
    int n_planes = int(pu(p, P_ARG1));
    if (int(gid) >= cells * n_planes) return;
    int pl = int(gid) / cells;
    int idx = int(gid) - pl * cells;
    int base_plane = int(pu(p, P_ARG0));
    device const float* bar = field_next + PLANE_BARRIER * cells;
    if (bar[idx] > 0.5f) { fw[pl * cells + idx] = 0.0f; return; }
    int y = idx / gx, x = idx - y * gx;
    int xw = (x > 0) ? (x - 1) : (gx - 1), xe = (x + 1 < gx) ? (x + 1) : 0;
    int ys = (y > 0) ? (y - 1) : (gy - 1), yn = (y + 1 < gy) ? (y + 1) : 0;
    int iw = y*gx + xw, ie = y*gx + xe, is = ys*gx + x, in_ = yn*gx + x;
    device const float* ux = field_next + PLANE_UX * cells;
    device const float* uy = field_next + PLANE_UY * cells;
    float ue = (bar[ie] <= 0.5f) ? 0.5f * (ux[idx] + ux[ie]) : 0.0f;
    float uw = (bar[iw] <= 0.5f) ? 0.5f * (ux[iw] + ux[idx]) : 0.0f;
    float vn = (bar[in_] <= 0.5f) ? 0.5f * (uy[idx] + uy[in_]) : 0.0f;
    float vs = (bar[is] <= 0.5f) ? 0.5f * (uy[is] + uy[idx]) : 0.0f;
    device const float* s = field_next + (base_plane + pl) * cells;
    float fxe = (ue >= 0.0f) ? (ue * s[idx]) : (ue * s[ie]);
    float fxw = (uw >= 0.0f) ? (uw * s[iw])  : (uw * s[idx]);
    float fyn = (vn >= 0.0f) ? (vn * s[idx]) : (vn * s[in_]);
    float fys = (vs >= 0.0f) ? (vs * s[is])  : (vs * s[idx]);
    float dts = pf(p, P_ARG2);
    float val = s[idx] - dts * ((fxe - fxw) / pf(p, P_HX) + (fyn - fys) / pf(p, P_HY));
    uint cm = pu(p, P_ARG3);
    if (((cm == 2u) || (cm == 1u && pl == 0)) && val < 0.0f) val = 0.0f;
    fw[pl * cells + idx] = val;
}

// ---------------------------------------------------------------------------
// Phase 2a: 64-Input SO(2) Body-Frame Multi-Scale Sensing (1 thread/active org)
// ---------------------------------------------------------------------------
kernel void v3_sense_active(device atomic_uint* queues [[buffer(0)]],
                            device uint* org_meta [[buffer(1)]],
                            device const float* org_state [[buffer(2)]],
                            device float* org_obs [[buffer(3)]],
                            device const float* obs_field [[buffer(4)]],
                            device const float* derived [[buffer(5)]],
                            device const uint* p [[buffer(6)]],
                            uint gid [[thread_position_in_grid]]) {
    uint n_active = atomic_load_explicit(&queues[Q_ACTIVE], memory_order_relaxed);
    if (gid >= n_active) return;
    uint s = atomic_load_explicit(&queues[QUEUE_HDR + gid], memory_order_relaxed);

    int gx = int(pu(p, P_GX)), gy = int(pu(p, P_GY)), cells = gx * gy;
    float inv_hx = 1.0f / pf(p, P_HX), inv_hy = 1.0f / pf(p, P_HY);
    float inv_area = inv_hx * inv_hy;

    device const float* os = org_state + s * ORG_STATE_STRIDE;
    float ox = os[0], oy = os[1], ovx = os[2], ovy = os[3], th = os[4], en = os[5], dE = os[6];
    float cos_t = cos(th), sin_t = sin(th);

    BilinStencil st = make_stencil(ox, oy, gx, gy, inv_hx, inv_hy);
    device float* x = org_obs + s * ORG_OBS_STRIDE;
    device float* g = x + V3_INPUT_LEN;

    float gls = pf(p, P_GRAD_LEN);
    float eds = pf(p, P_ED_SCALE);
    float mss = pf(p, P_MORPH_SENSE_SCALE);
    float mgs = pf(p, P_MORPH_GRAD_SCALE);
    float ivs = 1.0f / pf(p, P_VEL_SCALE);

    // [0..3] Near energy
    float3 eg = sample_grad(obs_field + PLANE_ENERGY * cells, st);
    g[23] = eg.x;
    float r0 = max(0.0f, eg.x * inv_area);
    float dr0x = eg.y * inv_area, dr0y = eg.z * inv_area;
    float idq0 = 1.0f / (r0 + eds);
    float dqdr0 = eds * idq0 * idq0;
    float gqx = dqdr0 * dr0x, gqy = dqdr0 * dr0y;
    g[0] = gqx; g[1] = gqy;
    x[0] = r0 * idq0;
    x[1] = tanh(gls * (gqx * cos_t + gqy * sin_t));
    x[2] = tanh(gls * (-gqx * sin_t + gqy * cos_t));

    // [3..6] Far energy
    float3 efg = sample_grad(derived + DER_EFAR * cells, st);
    float rf = max(0.0f, efg.x * inv_area);
    float idqf = 1.0f / (rf + eds);
    float dqdrf = eds * idqf * idqf;
    float fgx = dqdrf * efg.y * inv_area, fgy = dqdrf * efg.z * inv_area;
    x[3] = rf * idqf;
    x[4] = tanh(gls * (fgx * cos_t + fgy * sin_t));
    x[5] = tanh(gls * (-fgx * sin_t + fgy * cos_t));

    // [6..18] 8D conserved composition + affinity & symplectic gradients
    float inv_comp = 1.0f / (r0 + pf(p, P_COMP_FLOOR));
    float aff[8];
    for (int k = 0; k < 8; ++k) aff[k] = os[8 + k];
    float symp[8] = {-aff[1], aff[0], -aff[3], aff[2], -aff[5], aff[4], -aff[7], aff[6]};
    float gax = 0.0f, gay = 0.0f, gtx = 0.0f, gty = 0.0f;
    for (int k = 0; k < 8; ++k) {
        float3 mg = sample_grad(obs_field + (PLANE_MOMENT0 + k) * cells, st);
        float zk = clamp((mg.x * inv_area) * inv_comp, -1.0f, 1.0f);
        float dzkx = (mg.y * inv_area - zk * dr0x) * inv_comp;
        float dzky = (mg.z * inv_area - zk * dr0y) * inv_comp;
        x[6 + k] = zk;
        gax += aff[k] * dzkx; gay += aff[k] * dzky;
        gtx += symp[k] * dzkx; gty += symp[k] * dzky;
    }
    x[14] = tanh(gls * (gax * cos_t + gay * sin_t));
    x[15] = tanh(gls * (-gax * sin_t + gay * cos_t));
    x[16] = tanh(gls * (gtx * cos_t + gty * sin_t));
    x[17] = tanh(gls * (-gtx * sin_t + gty * cos_t));

    // [18..42] 8 Multi-scale morphogens
    bool morph_on = flag_on(p, 0u);
    bool weber_m = flag_on(p, 10u);
    for (int k = 0; k < 8; ++k) {
        if (morph_on) {
            float3 sg = sample_grad(obs_field + (PLANE_MORPH0 + k) * cells, st);
            float sk = max(0.0f, sg.x);
            float ids = 1.0f / (sk + mss);
            float sn, gmx, gmy;
            if (weber_m) {
                float lv = log(1.0f + sk / mss);
                sn = lv / (1.0f + lv);
                float lk = pf(p, P_MORPH_L0 + (k >> 1));
                float sc = lk * ids;
                gmx = sc * sg.y;
                gmy = sc * sg.z;
                float gmag = length(float2(gmx, gmy));
                if (gmag > 4.0f && gmag > 0.0f) {
                    float c = 4.0f / gmag;
                    gmx *= c; gmy *= c;
                }
            } else {
                sn = sk * ids;
                float dsn = mss * ids * ids;
                gmx = dsn * sg.y;
                gmy = dsn * sg.z;
            }
            g[2 + 2*k] = gmx; g[2 + 2*k + 1] = gmy;
            x[18 + 3*k] = sn;
            x[18 + 3*k + 1] = tanh(mgs * (gmx * cos_t + gmy * sin_t));
            x[18 + 3*k + 2] = tanh(mgs * (-gmx * sin_t + gmy * cos_t));
        } else {
            g[2 + 2*k] = 0.0f; g[2 + 2*k + 1] = 0.0f;
            x[18 + 3*k] = 0.0f; x[18 + 3*k + 1] = 0.0f; x[18 + 3*k + 2] = 0.0f;
        }
    }

    // [42..45] Steric density + pressure gradient
    float rho = max(0.0f, sample_val(obs_field + PLANE_DENSITY * cells, st));
    float3 pg = sample_grad(derived + DER_PRES * cells, st);
    g[18] = pg.y; g[19] = pg.z;
    x[42] = rho / (rho + pf(p, P_DENS_SCALE));
    x[43] = tanh(gls * (pg.y * cos_t + pg.z * sin_t));
    x[44] = tanh(gls * (-pg.y * sin_t + pg.z * cos_t));

    // [45..48] Relative fluid velocity + vorticity
    bool fluid_on = flag_on(p, 4u);
    float uxl = fluid_on ? sample_val(obs_field + PLANE_UX * cells, st) : 0.0f;
    float uyl = fluid_on ? sample_val(obs_field + PLANE_UY * cells, st) : 0.0f;
    float vtl = fluid_on ? sample_val(derived + DER_VORT * cells, st) : 0.0f;
    g[20] = uxl; g[21] = uyl; g[22] = vtl;
    float rux = uxl - ovx, ruy = uyl - ovy;
    x[45] = tanh((rux * cos_t + ruy * sin_t) * ivs);
    x[46] = tanh((-rux * sin_t + ruy * cos_t) * ivs);
    x[47] = tanh(vtl * 0.5f);

    // [48..51] Smooth barrier proximity + gradient
    float3 bg = sample_grad(derived + DER_WPROX * cells, st);
    x[48] = clamp(bg.x, 0.0f, 1.0f);
    x[49] = tanh(gls * (bg.y * cos_t + bg.z * sin_t));
    x[50] = tanh(gls * (-bg.y * sin_t + bg.z * cos_t));

    // [51..56] Intrinsic states
    ulong nt = pu64(p, P_NTICK_LO);
    ulong bt = ulong(org_meta[s * ORG_META_STRIDE + 6]) | (ulong(org_meta[s * ORG_META_STRIDE + 7]) << 32ul);
    float age_s = float(nt > bt ? (nt - bt - 1ul) : 0ul) * pf(p, P_DT);
    float ep = max(0.0f, en);
    x[51] = ep / (ep + pf(p, P_INT_E_SCALE));
    x[52] = age_s / (age_s + pf(p, P_AGE_SCALE));
    x[53] = tanh((ovx * cos_t + ovy * sin_t) * ivs);
    x[54] = tanh((-ovx * sin_t + ovy * cos_t) * ivs);
    x[55] = tanh(dE / pf(p, P_DE_SCALE));

    // [56..64] Recurrent epigenetic states
    bool rec_on = flag_on(p, 7u);
    for (int k = 0; k < 8; ++k) x[56 + k] = rec_on ? os[16 + k] : 0.0f;

    // Enqueue onto due_slots if due this tick
    uint hv = org_meta[s * ORG_META_STRIDE + 11];
    uint ph = org_meta[s * ORG_META_STRIDE + 10];
    uint iv = pu(p, P_EVAL_INTERVAL);
    bool due = (hv == 0u) || (uint(nt % ulong(iv)) == ph);
    org_meta[s * ORG_META_STRIDE + 12] = due ? 1u : 0u;
    if (due) {
        uint cap = pu(p, P_CAP);
        uint pos = atomic_fetch_add_explicit(&queues[Q_DUE], 1u, memory_order_relaxed);
        atomic_store_explicit(&queues[QUEUE_HDR + cap + pos], s, memory_order_relaxed);
    }
}

// ---------------------------------------------------------------------------
// Phase 2b: Simdgroup-Coalesced `half2` Independent Skip-Recurrent MLP
//           (1 Apple Silicon simdgroup = 32 threads per DUE organism!)
// ---------------------------------------------------------------------------
kernel void v3_mlp_simdgroup(device const uint* queues [[buffer(0)]],
                             device uint* org_meta [[buffer(1)]],
                             device float* org_state [[buffer(2)]],
                             device const float* org_obs [[buffer(3)]],
                             device float* org_held_raw [[buffer(4)]],
                             device const uint* weights_u32 [[buffer(5)]],
                             device const uint* p [[buffer(6)]],
                             uint tgid [[threadgroup_position_in_grid]],
                             uint tid [[thread_index_in_threadgroup]],
                             uint simd_lane [[thread_index_in_simdgroup]],
                             uint simd_id [[simdgroup_index_in_threadgroup]]) {
    threadgroup float sh_x[4][64];
    threadgroup float sh_h[4][128];

    uint cap = pu(p, P_CAP);
    uint n_due = queues[Q_DUE];
    uint idx = tgid * 4u + simd_id;
    if (idx >= n_due) return;

    uint s = queues[QUEUE_HDR + cap + idx];
    device float* out_row = org_held_raw + s * V3_RAW_OUT_LEN;

    if (pu(p, P_VARIANT) == 1u) {
        for (uint o = simd_lane; o < uint(V3_RAW_OUT_LEN); o += 32u) out_row[o] = 0.0f;
    } else {
        device const float* xg = org_obs + s * ORG_OBS_STRIDE;
        sh_x[simd_id][simd_lane]      = xg[simd_lane];
        sh_x[simd_id][simd_lane + 32] = xg[simd_lane + 32];
        simdgroup_barrier(mem_flags::mem_threadgroup);

        uint total_p = pu(p, P_TOTAL_PARAMS);
        device const half* W = reinterpret_cast<device const half*>(weights_u32 + ulong(s) * ulong(total_p >> 1));
        uint H = pu(p, P_HIDDEN);
        uint b0_off = pu(p, P_B0_OFF);
        uint w1_off = pu(p, P_W1_OFF);
        uint b1_off = pu(p, P_B1_OFF);
        uint wsk_off = pu(p, P_WSKIP_OFF);
        uint sk_out = pu(p, P_SKIP_OUT);

        for (uint h = 0; h < H; ++h) {
            device const half2* r2 = reinterpret_cast<device const half2*>(W + h * 64u);
            float2 wf = float2(r2[simd_lane]);
            float acc = wf.x * sh_x[simd_id][2u * simd_lane] + wf.y * sh_x[simd_id][2u * simd_lane + 1u];
            acc = simd_sum(acc);
            if (simd_lane == 0u) sh_h[simd_id][h] = tanh(acc + float(W[b0_off + h]));
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);

        for (uint o = 0; o < uint(V3_RAW_OUT_LEN); ++o) {
            device const half* w1r = W + w1_off + o * H;
            float acc = 0.0f;
            for (uint h = simd_lane; h < H; h += 32u) acc += float(w1r[h]) * sh_h[simd_id][h];
            if (o < sk_out) {
                device const half2* sk2 = reinterpret_cast<device const half2*>(W + wsk_off + o * 64u);
                float2 sf = float2(sk2[simd_lane]);
                acc += sf.x * sh_x[simd_id][2u * simd_lane] + sf.y * sh_x[simd_id][2u * simd_lane + 1u];
            }
            acc = simd_sum(acc);
            if (simd_lane == 0u) out_row[o] = acc + float(W[b1_off + o]);
        }
    }
    simdgroup_barrier(mem_flags::mem_none);

    if (simd_lane == 0u) {
        org_meta[s * ORG_META_STRIDE + 11] = 1u;
        device float* h_row = org_state + s * ORG_STATE_STRIDE + 16;
        if (flag_on(p, 7u)) {
            float b_epi = pf(p, P_EPI_GATE_BIAS);
            for (int k = 0; k < 8; ++k) {
                float cand = tanh(out_row[36 + k]);
                float gate = sigmoid_f(out_row[44 + k] - b_epi);
                h_row[k] = clamp((1.0f - gate) * h_row[k] + gate * cand, -1.0f, 1.0f);
            }
        } else {
            for (int k = 0; k < 8; ++k) h_row[k] = 0.0f;
        }
    }
}

// ---------------------------------------------------------------------------
// Phase 2c + 3: Uptake Demand Scatter & Two-Pass Exact Cell Debit (INV-04)
// ---------------------------------------------------------------------------
kernel void v3_scatter_demand(device const uint* queues [[buffer(0)]],
                              device float* org_state [[buffer(1)]],
                              device const float* org_held_raw [[buffer(2)]],
                              device const float* org_obs [[buffer(3)]],
                              device const float* obs_field [[buffer(4)]],
                              device atomic_uint* accum [[buffer(5)]],
                              device const uint* p [[buffer(6)]],
                              uint gid [[thread_position_in_grid]]) {
    uint n_active = queues[Q_ACTIVE];
    if (gid >= n_active) return;
    uint s = queues[QUEUE_HDR + gid];
    int gx = int(pu(p, P_GX)), gy = int(pu(p, P_GY)), cells = gx * gy;
    float inv_hx = 1.0f / pf(p, P_HX), inv_hy = 1.0f / pf(p, P_HY);

    float raw34 = org_held_raw[s * V3_RAW_OUT_LEN + 34];
    float fl = pf(p, P_THROTTLE_FLOOR);
    float throttle = fl + (1.0f - fl) * sigmoid_f(raw34);
    float local_r = max(0.0f, org_obs[s * ORG_OBS_STRIDE + V3_INPUT_LEN + 23] * inv_hx * inv_hy);
    float req = pf(p, P_UPTAKE_CAP) * pf(p, P_DT) * throttle * (local_r / (local_r + pf(p, P_UPTAKE_HSAT)));
    org_state[s * ORG_STATE_STRIDE + 7] = req;
    if (req > 0.0f) {
        float px = org_state[s * ORG_STATE_STRIDE + 0], py = org_state[s * ORG_STATE_STRIDE + 1];
        BilinStencil st = make_stencil(px, py, gx, gy, inv_hx, inv_hy);
        int idx[4]; float w[4];
        cic_weights(st, obs_field + PLANE_BARRIER * cells, idx, w);
        for (int j = 0; j < 4; ++j) {
            if (w[j] > 0.0f) atomic_add_f32(&accum[ACC_DEMAND * cells + idx[j]], req * w[j]);
        }
    }
}

kernel void v3_uptake_debit(device const float* obs_field [[buffer(0)]],
                            device float* next_field [[buffer(1)]],
                            device uint* accum [[buffer(2)]],
                            device const uint* p [[buffer(3)]],
                            uint gid [[thread_position_in_grid]]) {
    int cells = int(pu(p, P_GX)) * int(pu(p, P_GY));
    if (int(gid) >= cells) return;
    float dem = as_type<float>(accum[ACC_DEMAND * cells + gid]);
    float e_obs = obs_field[gid];
    if (dem <= 0.0f || e_obs <= 0.0f || obs_field[PLANE_BARRIER * cells + gid] > 0.5f) {
        accum[ACC_RATIO * cells + gid] = 0u;
        return;
    }
    float ratio = (dem <= e_obs) ? 1.0f : (e_obs / dem);
    float granted = min(e_obs, dem * ratio);
    accum[ACC_RATIO * cells + gid] = as_type<uint>((dem > 0.0f) ? (granted / dem) : 0.0f);

    float e_next = next_field[gid];
    float debit = min(e_next, granted);
    float remain = (e_next > 1e-30f) ? max(0.0f, (e_next - debit) / e_next) : 0.0f;
    next_field[gid] = max(0.0f, e_next - debit);
    for (int k = 0; k < 8; ++k) next_field[(PLANE_MOMENT0 + k) * cells + gid] *= remain;
}

// ---------------------------------------------------------------------------
// Phase 4: Ordered Per-Organism Budget Settlement (INV-05, exact order 4a..4g)
// ---------------------------------------------------------------------------
inline void dep_conserved_m(device atomic_uint* accum, device const float* barrier,
                            int gx, int gy, float inv_hx, float inv_hy, int cells,
                            float px, float py, float amount, thread const float dir[8]) {
    if (amount <= 0.0f || !isfinite(amount)) return;
    BilinStencil st = make_stencil(px, py, gx, gy, inv_hx, inv_hy);
    int idx[4]; float w[4];
    cic_weights(st, barrier, idx, w);
    for (int i = 0; i < 4; ++i) {
        if (w[i] <= 0.0f) continue;
        float ae = amount * w[i];
        if (ae <= 0.0f) continue;
        atomic_add_f32(&accum[ACC_DEP_E * cells + idx[i]], ae);
        for (int k = 0; k < 8; ++k) {
            atomic_add_f32(&accum[(ACC_DEP_M0 + k) * cells + idx[i]], ae * dir[k]);
        }
    }
}

kernel void v3_settle_active(device atomic_uint* queues [[buffer(0)]],
                             device uint* org_meta [[buffer(1)]],
                             device float* org_state [[buffer(2)]],
                             device const float* org_held_raw [[buffer(3)]],
                             device const float* org_obs [[buffer(4)]],
                             device const float* obs_field [[buffer(5)]],
                             device atomic_uint* accum [[buffer(6)]],
                             device uint* birth_reqs [[buffer(7)]],
                             device const uint* p [[buffer(8)]],
                             uint gid [[thread_position_in_grid]]) {
    uint n_active = atomic_load_explicit(&queues[Q_ACTIVE], memory_order_relaxed);
    if (gid >= n_active) return;
    uint s = atomic_load_explicit(&queues[QUEUE_HDR + gid], memory_order_relaxed);

    int gx = int(pu(p, P_GX)), gy = int(pu(p, P_GY)), cells = gx * gy;
    uint cap = pu(p, P_CAP);
    float inv_hx = 1.0f / pf(p, P_HX), inv_hy = 1.0f / pf(p, P_HY);
    float dt = pf(p, P_DT), ww = pf(p, P_WORLD_W), wh = pf(p, P_WORLD_H);
    device const float* barrier = obs_field + PLANE_BARRIER * cells;

    device float* os = org_state + s * ORG_STATE_STRIDE;
    float ox = os[0], oy = os[1], ovx = os[2], ovy = os[3], oth = os[4], e0 = os[5];
    float budget = e0;
    float aff[8];
    for (int k = 0; k < 8; ++k) aff[k] = os[8 + k];
    device const float* raw = org_held_raw + s * V3_RAW_OUT_LEN;
    device const float* g = org_obs + s * ORG_OBS_STRIDE + V3_INPUT_LEN;

    // 4a. Collect granted packet + 8D chemistry + symplectic waste + clipped toxicity
    float req = os[7];
    float grant_e = 0.0f;
    float grant_m[8] = {0,0,0,0,0,0,0,0};
    if (req > 0.0f) {
        BilinStencil st = make_stencil(ox, oy, gx, gy, inv_hx, inv_hy);
        int cidx[4]; float cw[4];
        cic_weights(st, barrier, cidx, cw);
        for (int i = 0; i < 4; ++i) {
            if (cw[i] <= 0.0f) continue;
            float r = as_type<float>(atomic_load_explicit(&accum[ACC_RATIO * cells + cidx[i]], memory_order_relaxed));
            float ec = obs_field[cidx[i]];
            if (r <= 0.0f || ec <= 0.0f) continue;
            float ge = req * cw[i] * r;
            grant_e += ge;
            float ge_inv = ge / ec;
            for (int k = 0; k < 8; ++k) grant_m[k] += ge_inv * obs_field[(PLANE_MOMENT0 + k) * cells + cidx[i]];
        }
    }
    if (grant_e > 0.0f) {
        float inv_u = 1.0f / grant_e;
        float z_nsq = 0.0f, align = 0.0f;
        for (int k = 0; k < 8; ++k) {
            float zk = clamp(grant_m[k] * inv_u, -1.0f, 1.0f);
            z_nsq += zk * zk; align += aff[k] * zk;
        }
        float z_norm = min(1.0f, sqrt(z_nsq));
        float cos_a = (z_norm > 1e-6f) ? clamp(align / z_norm, -1.0f, 1.0f) : 0.0f;
        float emax = clamp(pf(p, P_MAX_EFF), 0.0f, 1.0f);
        float eff_neut, pol_eff;
        if (flag_on(p, 11u)) {
            float pos_c = max(0.0f, cos_a);
            eff_neut = 0.35f * emax;
            pol_eff = emax * pos_c * pos_c;
        } else {
            float emin = clamp(emax * 0.15f, 0.0f, emax);
            eff_neut = 0.5f * (emin + emax);
            pol_eff = emin + (emax - emin) * 0.5f * (1.0f + cos_a);
        }
        float eff = clamp((1.0f - z_norm) * eff_neut + z_norm * pol_eff, 0.0f, 1.0f);
        float gain = min(grant_e, grant_e * eff);
        float unconv = max(0.0f, grant_e - gain);
        if (pf(p, P_SYMP_WASTE) > 0.0f && unconv > 0.0f) {
            float wdir[8] = {-aff[1], aff[0], -aff[3], aff[2], -aff[5], aff[4], -aff[7], aff[6]};
            dep_conserved_m(accum, barrier, gx, gy, inv_hx, inv_hy, cells, ox, oy, unconv * pf(p, P_SYMP_WASTE), wdir);
        }
        budget += gain;
        float tox_m = max(0.0f, -align);
        if (pf(p, P_TOX_SENS) > 0.0f && tox_m > 0.0f) {
            budget = max(0.0f, budget - pf(p, P_TOX_SENS) * grant_e * tox_m);
        }
    }

    // 4b. Maintenance (basal * senescence + sensor + controller)
    ulong cur_tick = pu64(p, P_TICK_LO);
    if (budget > 0.0f) {
        ulong bt = ulong(org_meta[s * ORG_META_STRIDE + 6]) | (ulong(org_meta[s * ORG_META_STRIDE + 7]) << 32ul);
        float age_s = float(cur_tick >= bt ? (cur_tick - bt) : 0ul) * dt;
        float sen = 1.0f;
        if (pf(p, P_SEN_SCALE) > 0.0f) {
            float r = age_s / pf(p, P_SEN_SCALE);
            sen = min(pf(p, P_SEN_MAX_MULT), 1.0f + r * r);
        }
        float maint = pf(p, P_BASAL_COST) * dt * sen + pf(p, P_SENSOR_COST) * dt;
        if (org_meta[s * ORG_META_STRIDE + 12] != 0u) {
            maint += float(pu(p, P_TOTAL_PARAMS)) * pf(p, P_NEURAL_COST);
        }
        budget = max(0.0f, budget - maint);
    }

    // 4c. Fluid-coupled affordable motion + recoil + wall reflection
    float nx = ox, ny = oy, nvx = ovx, nvy = ovy, nth = oth;
    if (budget > 0.0f) {
        float cos_t = cos(oth), sin_t = sin(oth);
        float tp = tanh(raw[0]), tl = tanh(raw[1]), tr = tanh(raw[2]), wq = tanh(raw[3]);
        float tg = pf(p, P_THRUST_GAIN);
        float ax = tg * (tp * cos_t - tl * sin_t) + pf(p, P_NUT_CHEMO) * wq * g[0];
        float ay = tg * (tp * sin_t + tl * cos_t) + pf(p, P_NUT_CHEMO) * wq * g[1];
        if (flag_on(p, 0u) && pf(p, P_MORPH_CHEMO) > 0.0f) {
            float mg = pf(p, P_MORPH_CHEMO);
            for (int k = 0; k < 8; ++k) {
                float wk = mg * tanh(raw[4 + k]);
                ax += wk * g[2 + 2*k]; ay += wk * g[2 + 2*k + 1];
            }
        }
        float amag2 = ax * ax + ay * ay;
        float ma = pf(p, P_MAX_ACCEL);
        if (amag2 > ma * ma && amag2 > 0.0f) { float sc = ma * rsqrt(amag2); ax *= sc; ay *= sc; }
        float apx = flag_on(p, 3u) ? (-pf(p, P_PRES_GAIN) * g[18]) : 0.0f;
        float apy = flag_on(p, 3u) ? (-pf(p, P_PRES_GAIN) * g[19]) : 0.0f;
        float agx = flag_on(p, 2u) ? pf(p, P_GRAV_X) : 0.0f;
        float agy = flag_on(p, 2u) ? pf(p, P_GRAV_Y) : 0.0f;
        float ufx = flag_on(p, 4u) ? g[20] : 0.0f;
        float ufy = flag_on(p, 4u) ? g[21] : 0.0f;

        float vrx = pf(p, P_DRAG_DECAY) * (ovx - ufx) + pf(p, P_DRAG_FCOEFF) * (ax + apx + agx);
        float vry = pf(p, P_DRAG_DECAY) * (ovy - ufy) + pf(p, P_DRAG_FCOEFF) * (ay + apy + agy);
        float vpx = ufx + vrx, vpy = ufy + vry;
        float spd2 = vpx * vpx + vpy * vpy, ms = pf(p, P_MAX_SPEED);
        if (spd2 > ms * ms && spd2 > 0.0f) {
            float sc = ms * rsqrt(spd2); vpx *= sc; vpy *= sc;
            vrx = vpx - ufx; vry = vpy - ufy;
        }
        float cost_m = pf(p, P_MOTION_COST) * dt * (vrx * vrx + vry * vry);
        float afford = 1.0f;
        if (cost_m > 0.0f) {
            if (cost_m > budget) {
                afford = sqrt(max(0.0f, budget / cost_m));
                vrx *= afford; vry *= afford; vpx = ufx + vrx; vpy = ufy + vry;
            }
            budget = max(0.0f, budget - cost_m);
        }
        if (flag_on(p, 4u) && pf(p, P_FLUID_REACT) > 0.0f) {
            float rc = -pf(p, P_FLUID_REACT) * afford * dt;
            BilinStencil st = make_stencil(ox, oy, gx, gy, inv_hx, inv_hy);
            int cidx[4]; float cw[4];
            cic_weights(st, barrier, cidx, cw);
            for (int i = 0; i < 4; ++i) {
                if (cw[i] > 0.0f) {
                    atomic_add_f32(&accum[ACC_IMP_X * cells + cidx[i]], rc * ax * cw[i]);
                    atomic_add_f32(&accum[ACC_IMP_Y * cells + cidx[i]], rc * ay * cw[i]);
                }
            }
        }
        float vl = flag_on(p, 4u) ? (pf(p, P_FLUID_VORT_TURN) * 0.5f * g[22]) : 0.0f;
        nth = rem_euclid_f(oth + dt * (tr * pf(p, P_TURN_LIMIT) + vl), V3_TAUF);

        float max_step = 0.4f * min(pf(p, P_HX), pf(p, P_HY));
        float dist = length(float2(vpx * dt, vpy * dt));
        int subs = (dist > max_step && max_step > 0.0f) ? min(32, int(ceil(dist / max_step))) : 1;
        float dts = dt / float(subs);
        float rest = clamp(pf(p, P_WALL_REST), 0.0f, 1.0f);
        float cx = rem_euclid_f(ox, ww), cy = rem_euclid_f(oy, wh);
        float cvx = vpx, cvy = vpy;
        for (int stp = 0; stp < subs; ++stp) {
            float tx = rem_euclid_f(cx + cvx * dts, ww);
            if (barrier[cell_of_pos(tx, cy, gx, gy, inv_hx, inv_hy)] > 0.5f) cvx *= -rest;
            else cx = tx;
            float ty = rem_euclid_f(cy + cvy * dts, wh);
            if (barrier[cell_of_pos(cx, ty, gx, gy, inv_hx, inv_hy)] > 0.5f) cvy *= -rest;
            else cy = ty;
        }
        nx = cx; ny = cy; nvx = cvx; nvy = cvy;
    }

    // 4d. Paid morphogen secretion (Flow::Signaling)
    if (budget > 0.0f && flag_on(p, 0u)) {
        float max_m = pf(p, P_MORPH_MAX_RATE) * dt;
        if (max_m > 0.0f) {
            BilinStencil st = make_stencil(nx, ny, gx, gy, inv_hx, inv_hy);
            int cidx[4]; float cw[4];
            cic_weights(st, barrier, cidx, cw);
            float sig_paid = 0.0f;
            for (int k = 0; k < 8 && budget > 0.0f; ++k) {
                float rate = sigmoid_f(raw[12 + k]);
                if (rate <= 0.01f) continue;
                float m_req = rate * max_m;
                float c_req = m_req * pf(p, P_MORPH_SEC_COST);
                float m_act = m_req;
                if (c_req > 0.0f) {
                    float paid = min(budget, c_req);
                    budget = max(0.0f, budget - paid);
                    if (paid <= 0.0f) continue;
                    sig_paid += paid;
                    m_act = m_req * (paid / c_req);
                }
                for (int i = 0; i < 4; ++i) {
                    if (cw[i] > 0.0f) atomic_add_f32(&accum[(ACC_DEP_S0 + k) * cells + cidx[i]], m_act * cw[i]);
                }
            }
            if (sig_paid > 0.0f) atomic_add_f32(&queues[Q_SIG_TICK], sig_paid);
        }
    }

    // 4e. Conserved emission & lytic antagonistic emission at post-motion pos
    if (budget > 0.0f && sigmoid_f(raw[20]) > pf(p, P_EMIT_GATE)) {
        float edir[8]; float nsq = 0.0f;
        for (int k = 0; k < 8; ++k) { edir[k] = raw[22 + k]; nsq += edir[k] * edir[k]; }
        float norm = sqrt(nsq);
        if (norm > pf(p, P_EMIT_ZERO_DIR)) {
            float inv = 1.0f / norm;
            for (int k = 0; k < 8; ++k) edir[k] *= inv;
            float frac = clamp(expm1_neg_f(pf(p, P_EMIT_MAX_RATE) * sigmoid_f(raw[21]) * dt), 0.0f, 1.0f);
            float paid = min(budget, budget * frac);
            budget = max(0.0f, budget - paid);
            if (paid > 0.0f) dep_conserved_m(accum, barrier, gx, gy, inv_hx, inv_hy, cells, nx, ny, paid * pf(p, P_EMIT_EFF), edir);
        }
    }
    if (budget > 0.0f && flag_on(p, 9u) && pf(p, P_LYSIS_RATE) > 0.0f) {
        float ly = sigmoid_f(raw[35]);
        if (ly > 0.5f) {
            float frac = clamp(expm1_neg_f(pf(p, P_LYSIS_RATE) * (ly - 0.5f) * 2.0f * dt), 0.0f, 1.0f);
            float paid = min(budget, budget * frac);
            budget = max(0.0f, budget - paid);
            if (paid > 0.0f) {
                uint lmode = pu(p, P_LYSIS_MODE);
                float ldir[8];
                float lx = nx, ly_pos = ny;
                if (lmode == 1u) {
                    ldir[0] = -aff[1]; ldir[1] = aff[0]; ldir[2] = -aff[3]; ldir[3] = aff[2];
                    ldir[4] = -aff[5]; ldir[5] = aff[4]; ldir[6] = -aff[7]; ldir[7] = aff[6];
                } else if (lmode == 2u) {
                    for (int k = 0; k < 8; ++k) ldir[k] = aff[k];
                    float jx = rem_euclid_f(nx + 1.4f * cos(nth), ww);
                    float jy = rem_euclid_f(ny + 1.4f * sin(nth), wh);
                    if (barrier[cell_of_pos(jx, jy, gx, gy, inv_hx, inv_hy)] <= 0.5f) {
                        lx = jx; ly_pos = jy;
                    }
                } else {
                    for (int k = 0; k < 8; ++k) ldir[k] = -aff[k];
                }
                dep_conserved_m(accum, barrier, gx, gy, inv_hx, inv_hy, cells, lx, ly_pos, paid * pf(p, P_LYSIS_EFF), ldir);
            }
        }
    }

    // 4f. Reproduction proposal (race-free atomic pop from free_stack -> birth_reqs!)
    ulong next_tick = cur_tick + 1ul;
    ulong cd_until = ulong(org_meta[s * ORG_META_STRIDE + 8]) | (ulong(org_meta[s * ORG_META_STRIDE + 9]) << 32ul);
    if (budget > 0.0f && cur_tick >= cd_until && budget >= pf(p, P_REPRO_MIN_P_BEF)) {
        float bprob = clamp(expm1_neg_f(pf(p, P_REPRO_MAX_RATE) * sigmoid_f(raw[30]) * dt), 0.0f, 1.0f);
        if (bprob > 0.0f) {
            ulong oid = ulong(org_meta[s * ORG_META_STRIDE + 1]) | (ulong(org_meta[s * ORG_META_STRIDE + 2]) << 32ul);
            Philox4 bb = philox4x64_10(pu64(p, P_SEED_LO), STREAM_BIRTH, oid, cur_tick, make_lane(10ul, 0ul), 0ul);
            if (half_open_f(bb.w0) < bprob) {
                float bmin = pf(p, P_REPRO_MIN_FRAC), bmax = pf(p, P_REPRO_MAX_FRAC);
                float beta = clamp(bmin + (bmax - bmin) * sigmoid_f(raw[31]), bmin, bmax);
                float avail_after = budget - pf(p, P_BIRTH_ENERGY);
                float child_e = avail_after * beta;
                float parent_after = avail_after - child_e;
                if (avail_after > 0.0f && child_e >= pf(p, P_REPRO_MIN_C) && parent_after >= pf(p, P_REPRO_MIN_P_AFT)) {
                    // Atomically decrement free_top only if > 0
                    uint cur_top = atomic_load_explicit(&queues[Q_FREE_TOP], memory_order_relaxed);
                    bool got_slot = false;
                    uint popped_idx = 0u;
                    while (cur_top > 0u) {
                        if (atomic_compare_exchange_weak_explicit(
                                &queues[Q_FREE_TOP], &cur_top, cur_top - 1u,
                                memory_order_relaxed, memory_order_relaxed)) {
                            popped_idx = cur_top - 1u;
                            got_slot = true;
                            break;
                        }
                    }
                    if (!got_slot) {
                        atomic_fetch_add_explicit(&queues[Q_REFUSED], 1u, memory_order_relaxed);
                    } else {
                        uint c_slot = atomic_load_explicit(&queues[QUEUE_HDR + 2u * cap + popped_idx], memory_order_relaxed);
                        uint q_idx = atomic_fetch_add_explicit(&queues[Q_BIRTH], 1u, memory_order_relaxed);
                        if (q_idx >= pu(p, P_MAX_BIRTHS)) {
                            uint dq = atomic_fetch_add_explicit(&queues[Q_DEAD], 1u, memory_order_relaxed);
                            if (dq < cap) atomic_store_explicit(&queues[QUEUE_HDR + 3u * cap + dq], c_slot, memory_order_relaxed);
                            atomic_fetch_add_explicit(&queues[Q_REFUSED], 1u, memory_order_relaxed);
                        } else {
                            float paid_tot = min(budget, pf(p, P_BIRTH_ENERGY) + child_e);
                            budget = max(0.0f, budget - paid_tot);
                            float actual_ce = min(child_e, paid_tot);

                            // Issue unique monotonic 64-bit child_id with zero wrap race:
                            // `q_idx` is already globally unique in `[0, max_births_tick)`, and
                            // `v3_finalize_free_top` advances `(Q_NEXT_ID_LO, Q_NEXT_ID_HI)` once
                            // after all threads finish!
                            ulong base_id = ulong(atomic_load_explicit(&queues[Q_NEXT_ID_LO], memory_order_relaxed))
                                          | (ulong(atomic_load_explicit(&queues[Q_NEXT_ID_HI], memory_order_relaxed)) << 32ul);
                            ulong cid = base_id + ulong(q_idx);
                            float bud_ang = flag_on(p, 8u)
                                ? (nth + V3_PIF * tanh(raw[32]))
                                : (half_open_f(bb.w1) * V3_TAUF);
                            float cpx = rem_euclid_f(nx + pf(p, P_BUD_RADIUS) * cos(bud_ang), ww);
                            float cpy = rem_euclid_f(ny + pf(p, P_BUD_RADIUS) * sin(bud_ang), wh);
                            if (barrier[cell_of_pos(cpx, cpy, gx, gy, inv_hx, inv_hy)] > 0.5f) { cpx = nx; cpy = ny; }

                            device uint* br = birth_reqs + q_idx * BIRTH_REQ_STRIDE;
                            br[0] = s;
                            br[1] = c_slot;
                            br[2] = uint(oid & 0xfffffffful); br[3] = uint(oid >> 32ul);
                            br[4] = uint(cid & 0xfffffffful); br[5] = uint(cid >> 32ul);
                            br[6] = org_meta[s * ORG_META_STRIDE + 3]; br[7] = org_meta[s * ORG_META_STRIDE + 4];
                            br[8] = org_meta[s * ORG_META_STRIDE + 5] + 1u;
                            br[9] = stable_phase_u(cid, pu(p, P_EVAL_INTERVAL));
                            br[10] = as_type<uint>(cpx); br[11] = as_type<uint>(cpy);
                            br[12] = as_type<uint>(nvx); br[13] = as_type<uint>(nvy);
                            br[14] = as_type<uint>(rem_euclid_f(bud_ang, V3_TAUF));
                            br[15] = as_type<uint>(actual_ce);

                            float kick = flag_on(p, 7u) ? (sigmoid_f(raw[33]) * pf(p, P_ASYM_KICK)) : 0.0f;
                            for (int k = 0; k < 8; ++k) {
                                float hk = flag_on(p, 7u) ? os[16 + k] : 0.0f;
                                if (kick > 0.0f) hk = clamp(hk + kick * os[24 + k], -1.0f, 1.0f);
                                br[16 + k] = as_type<uint>(hk);
                            }

                            ulong new_cd = next_tick + pu64(p, P_CD_TICKS_LO);
                            org_meta[s * ORG_META_STRIDE + 8] = uint(new_cd & 0xfffffffful);
                            org_meta[s * ORG_META_STRIDE + 9] = uint(new_cd >> 32ul);
                            atomic_fetch_add_explicit(&queues[Q_BIRTHS_TOTAL], 1u, memory_order_relaxed);
                        }
                    }
                }
            }
        }
    }

    // 4g. Exhaustion / death settlement vs live commit
    if (budget <= 0.0f) {
        org_meta[s * ORG_META_STRIDE + 0] = 0u;
        uint dq = atomic_fetch_add_explicit(&queues[Q_DEAD], 1u, memory_order_relaxed);
        if (dq < cap) atomic_store_explicit(&queues[QUEUE_HDR + 3u * cap + dq], s, memory_order_relaxed);
        atomic_fetch_add_explicit(&queues[Q_DEATHS_TOTAL], 1u, memory_order_relaxed);
    } else {
        os[0] = nx; os[1] = ny; os[2] = nvx; os[3] = nvy;
        os[4] = nth; os[5] = budget; os[6] = (budget - e0) / dt;
    }
}

// ---------------------------------------------------------------------------
// Phase 4c + 5: Apply Deposits, Recoil, Strict Cone, Births & Dead Reclaim
// ---------------------------------------------------------------------------
kernel void v3_apply_deposits_cone(device const uint* accum [[buffer(0)]],
                                   device float* next_field [[buffer(1)]],
                                   device const uint* p [[buffer(2)]],
                                   uint gid [[thread_position_in_grid]]) {
    int cells = int(pu(p, P_GX)) * int(pu(p, P_GY));
    if (int(gid) >= cells) return;
    if (next_field[PLANE_BARRIER * cells + gid] > 0.5f) {
        next_field[gid] = 0.0f;
        for (int k = 0; k < 8; ++k) {
            next_field[(PLANE_MOMENT0 + k) * cells + gid] = 0.0f;
            next_field[(PLANE_MORPH0 + k) * cells + gid] = 0.0f;
        }
        next_field[PLANE_UX * cells + gid] = 0.0f;
        next_field[PLANE_UY * cells + gid] = 0.0f;
        return;
    }

    float e = max(0.0f, next_field[gid] + as_type<float>(accum[ACC_DEP_E * cells + gid]));
    next_field[gid] = e;
    float m[8]; float nsq = 0.0f;
    for (int k = 0; k < 8; ++k) {
        float mk = next_field[(PLANE_MOMENT0 + k) * cells + gid] + as_type<float>(accum[(ACC_DEP_M0 + k) * cells + gid]);
        m[k] = mk; nsq += mk * mk;
    }
    if (e <= 0.0f) {
        for (int k = 0; k < 8; ++k) next_field[(PLANE_MOMENT0 + k) * cells + gid] = 0.0f;
    } else {
        float norm = sqrt(nsq);
        float sc = (norm > e) ? ((e / norm) * (1.0f - 4.0f * 1.1920929e-7f)) : 1.0f;
        for (int k = 0; k < 8; ++k) next_field[(PLANE_MOMENT0 + k) * cells + gid] = m[k] * sc;
    }
    for (int k = 0; k < 8; ++k) {
        next_field[(PLANE_MORPH0 + k) * cells + gid] =
            max(0.0f, next_field[(PLANE_MORPH0 + k) * cells + gid] + as_type<float>(accum[(ACC_DEP_S0 + k) * cells + gid]));
    }
    if (flag_on(p, 4u)) {
        float vx = next_field[PLANE_UX * cells + gid] + as_type<float>(accum[ACC_IMP_X * cells + gid]);
        float vy = next_field[PLANE_UY * cells + gid] + as_type<float>(accum[ACC_IMP_Y * cells + gid]);
        float umax = pf(p, P_FLUID_MAX_SPD);
        float sq = vx * vx + vy * vy;
        if (sq > umax * umax && sq > 0.0f) { float sc = umax * rsqrt(sq); vx *= sc; vy *= sc; }
        next_field[PLANE_UX * cells + gid] = vx;
        next_field[PLANE_UY * cells + gid] = vy;
    } else {
        next_field[PLANE_UX * cells + gid] = 0.0f;
        next_field[PLANE_UY * cells + gid] = 0.0f;
    }
}

inline half clamp_h16(float v) { return isfinite(v) ? half(clamp(v, -16.0f, 16.0f)) : half(0.0f); }

kernel void v3_apply_births(device const uint* queues [[buffer(0)]],
                            device const uint* birth_reqs [[buffer(1)]],
                            device uint* org_meta [[buffer(2)]],
                            device float* org_state [[buffer(3)]],
                            device float* org_held_raw [[buffer(4)]],
                            device uint* weights_u32 [[buffer(5)]],
                            device const uint* p [[buffer(6)]],
                            uint tgid [[threadgroup_position_in_grid]],
                            uint simd_lane [[thread_index_in_simdgroup]],
                            uint simd_id [[simdgroup_index_in_threadgroup]]) {
    uint bc = min(queues[Q_BIRTH], pu(p, P_MAX_BIRTHS));
    uint b_idx = tgid * 4u + simd_id;
    if (b_idx >= bc) return;

    device const uint* br = birth_reqs + b_idx * BIRTH_REQ_STRIDE;
    uint ps = br[0], cs = br[1];
    ulong parent_id = ulong(br[2]) | (ulong(br[3]) << 32ul);
    ulong child_id  = ulong(br[4]) | (ulong(br[5]) << 32ul);
    ulong seed = pu64(p, P_SEED_LO);
    ulong cur_tick = pu64(p, P_TICK_LO);
    uint P = pu(p, P_TOTAL_PARAMS);
    uint variant = pu(p, P_VARIANT);

    device half* dst_w = reinterpret_cast<device half*>(weights_u32 + ulong(cs) * ulong(P >> 1));
    device const half* src_w = reinterpret_cast<device const half*>(weights_u32 + ulong(ps) * ulong(P >> 1));

    // Clonal somatic fidelity gating on isolated Attempt lane (zero draw shift when p == 1.0)
    float p_gen = clamp(pf(p, P_GENOME_MUT_P), 0.0f, 1.0f);
    float p_chem = clamp(pf(p, P_CHEM_MUT_P), 0.0f, 1.0f);
    bool do_gen_mut = true, do_chem_mut = true, do_epi_mut = true;
    if (variant != 3u && (p_gen < 1.0f || p_chem < 1.0f)) {
        Philox4 cg = philox4x64_10(seed, STREAM_MUTATION, parent_id, cur_tick, make_lane(10ul, 0ul), 0ul);
        do_gen_mut = (p_gen >= 1.0f) || (half_open_f(cg.w0) < p_gen);
        do_chem_mut = (p_chem >= 1.0f) || (half_open_f(cg.w1) < p_chem);
        do_epi_mut = (p_gen >= 1.0f) || (half_open_f(cg.w2) < p_gen);
    }

    if (variant == 3u) {
        float sw0 = sqrt(1.0f / 64.0f), sw1 = sqrt(1.0f / float(pu(p, P_HIDDEN))), ssk = 0.35f * sw0;
        for (uint base = simd_lane * 4u; base < P; base += 128u) {
            Philox4 b = philox4x64_10(seed, STREAM_FOUNDERS, child_id, 0ul, make_lane(2ul, 0ul), ulong(base >> 2));
            float2 n01 = box_muller_f(b.w0, b.w1);
            float2 n23 = box_muller_f(b.w2, b.w3);
            float ns[4] = {n01.x, n01.y, n23.x, n23.y};
            for (uint j = 0; j < 4u; ++j) {
                uint idx = base + j;
                if (idx >= P) break;
                float sc = (idx < pu(p, P_B0_OFF)) ? sw0 : ((idx < pu(p, P_W1_OFF)) ? 0.25f
                         : ((idx < pu(p, P_B1_OFF)) ? sw1 : ((idx < pu(p, P_WSKIP_OFF)) ? 0.15f : ssk)));
                dst_w[idx] = clamp_h16(ns[j] * sc);
            }
        }
    } else {
        bool fixed_c = (variant == 2u) || !do_gen_mut;
        float mwp = pf(p, P_MUT_W_PROB), mws = pf(p, P_MUT_W_STD);
        for (uint idx = simd_lane; idx < P; idx += 32u) {
            float v = float(src_w[idx]);
            if (!fixed_c && mwp > 0.0f && mws > 0.0f) {
                Philox4 b = philox4x64_10(seed, STREAM_MUTATION, parent_id, cur_tick, make_lane(2ul, ulong(idx)), 0ul);
                if (half_open_f(b.w0) < mwp) v += box_muller_f(b.w1, b.w2).x * mws;
            }
            dst_w[idx] = clamp_h16(v);
        }
        simdgroup_barrier(mem_flags::mem_device);

        float cstd = pf(p, P_CORR_STD);
        if (!fixed_c && cstd > 0.0f) {
            uint H = pu(p, P_HIDDEN);
            Philox4 gate = philox4x64_10(seed, STREAM_MUTATION, parent_id, cur_tick, make_lane(1ul, 0ul), 0ul);
            if (half_open_f(gate.w0) < pf(p, P_CORR_NEURON_P)) {
                uint h = uint(gate.w1 % ulong(H));
                for (uint i = simd_lane; i < 64u; i += 32u) {
                    Philox4 mb = philox4x64_10(seed, STREAM_MUTATION, parent_id, cur_tick, make_lane(4ul, 1000ul + ulong(i)), 0ul);
                    uint idx = h * 64u + i;
                    dst_w[idx] = clamp_h16(float(dst_w[idx]) + box_muller_f(mb.w0, mb.w1).x * cstd * 0.5f);
                }
                for (uint o = simd_lane; o < uint(V3_RAW_OUT_LEN); o += 32u) {
                    Philox4 mb = philox4x64_10(seed, STREAM_MUTATION, parent_id, cur_tick, make_lane(4ul, 2000ul + ulong(o)), 0ul);
                    uint idx = pu(p, P_W1_OFF) + o * H + h;
                    dst_w[idx] = clamp_h16(float(dst_w[idx]) + box_muller_f(mb.w0, mb.w1).x * cstd);
                }
                if (simd_lane == 0u) {
                    Philox4 mb = philox4x64_10(seed, STREAM_MUTATION, parent_id, cur_tick, make_lane(3ul, ulong(h)), 0ul);
                    uint idx = pu(p, P_B0_OFF) + h;
                    dst_w[idx] = clamp_h16(float(dst_w[idx]) + box_muller_f(mb.w0, mb.w1).x * cstd);
                }
            }
            if (half_open_f(gate.w2) < pf(p, P_CORR_CHAN_P)) {
                uint ch = uint(gate.w3 % 8ul);
                uint in_base = 18u + 3u * ch;
                for (uint h = simd_lane; h < H; h += 32u) {
                    Philox4 mb = philox4x64_10(seed, STREAM_MUTATION, parent_id, cur_tick, make_lane(4ul, 3000ul + ulong(h)), 0ul);
                    float2 n01 = box_muller_f(mb.w0, mb.w1);
                    float2 n23 = box_muller_f(mb.w2, mb.w3);
                    float zs[3] = {n01.x, n01.y, n23.x};
                    for (uint d = 0; d < 3u; ++d) {
                        uint idx = h * 64u + in_base + d;
                        dst_w[idx] = clamp_h16(float(dst_w[idx]) + zs[d] * cstd);
                    }
                }
            }
            if (pu(p, P_SKIP_OUT) > 0u) {
                Philox4 sg = philox4x64_10(seed, STREAM_MUTATION, parent_id, cur_tick, make_lane(1ul, 1ul), 0ul);
                if (half_open_f(sg.w0) < pf(p, P_SKIP_REFLEX_P)) {
                    uint row = uint(sg.w1 % ulong(pu(p, P_SKIP_OUT)));
                    for (uint i = simd_lane; i < 64u; i += 32u) {
                        Philox4 mb = philox4x64_10(seed, STREAM_MUTATION, parent_id, cur_tick, make_lane(4ul, 4000ul + ulong(i)), 0ul);
                        if (half_open_f(mb.w0) < 0.25f) {
                            uint idx = pu(p, P_WSKIP_OFF) + row * 64u + i;
                            dst_w[idx] = clamp_h16(float(dst_w[idx]) + box_muller_f(mb.w1, mb.w2).x * cstd * 0.75f);
                        }
                    }
                }
            }
        }
    }

    if (simd_lane == 0u) {
        ulong nt = pu64(p, P_NTICK_LO);
        ulong cd = nt + pu64(p, P_CD_TICKS_LO);
        device uint* cm = org_meta + cs * ORG_META_STRIDE;
        cm[1] = br[4]; cm[2] = br[5]; cm[3] = br[6]; cm[4] = br[7]; cm[5] = br[8];
        cm[6] = uint(nt & 0xfffffffful); cm[7] = uint(nt >> 32ul);
        cm[8] = uint(cd & 0xfffffffful); cm[9] = uint(cd >> 32ul);
        cm[10] = br[9]; cm[11] = 0u; cm[12] = 0u;

        device float* cos_s = org_state + cs * ORG_STATE_STRIDE;
        device const float* pos_s = org_state + ps * ORG_STATE_STRIDE;
        cos_s[0] = as_type<float>(br[10]); cos_s[1] = as_type<float>(br[11]);
        cos_s[2] = as_type<float>(br[12]); cos_s[3] = as_type<float>(br[13]);
        cos_s[4] = as_type<float>(br[14]); cos_s[5] = as_type<float>(br[15]);
        cos_s[6] = 0.0f; cos_s[7] = 0.0f;
        for (int k = 0; k < V3_RAW_OUT_LEN; ++k) org_held_raw[cs * V3_RAW_OUT_LEN + k] = 0.0f;
        for (int k = 0; k < 8; ++k) cos_s[16 + k] = as_type<float>(br[16 + k]);

        // Mutate 8D affinity & epigenetic kick direction (respecting clonal fidelity!)
        if (variant != 3u && !do_chem_mut) {
            for (int k = 0; k < 8; ++k) cos_s[8 + k] = pos_s[8 + k];
        } else {
            float na[8]; float nsq = 0.0f;
            for (int pp = 0; pp < 4; ++pp) {
                Philox4 b = philox4x64_10(seed, variant == 3u ? STREAM_FOUNDERS : STREAM_MUTATION,
                                          variant == 3u ? child_id : parent_id, variant == 3u ? 0ul : cur_tick,
                                          make_lane(5ul, ulong(pp)), 0ul);
                float2 z = box_muller_f(b.w0, b.w1);
                if (variant == 3u) { na[2*pp] = z.x; na[2*pp + 1] = z.y; }
                else { na[2*pp] = pos_s[8 + 2*pp] + z.x * pf(p, P_CHEM_MUT_STD); na[2*pp + 1] = pos_s[8 + 2*pp + 1] + z.y * pf(p, P_CHEM_MUT_STD); }
                nsq += na[2*pp]*na[2*pp] + na[2*pp+1]*na[2*pp+1];
            }
            float inv = (nsq > 1e-12f) ? rsqrt(nsq) : 0.0f;
            for (int k = 0; k < 8; ++k) cos_s[8 + k] = (inv > 0.0f) ? (na[k] * inv) : (k == 0 ? 1.0f : 0.0f);
        }

        if (variant != 3u && !do_epi_mut) {
            for (int k = 0; k < 8; ++k) cos_s[24 + k] = pos_s[24 + k];
        } else {
            float ne[8]; float esq = 0.0f;
            for (int pp = 0; pp < 4; ++pp) {
                Philox4 b = philox4x64_10(seed, variant == 3u ? STREAM_FOUNDERS : STREAM_MUTATION,
                                          variant == 3u ? child_id : parent_id, variant == 3u ? 0ul : cur_tick,
                                          make_lane(8ul, ulong(pp)), 0ul);
                float2 z = box_muller_f(b.w0, b.w1);
                if (variant == 3u) { ne[2*pp] = z.x; ne[2*pp + 1] = z.y; }
                else { ne[2*pp] = pos_s[24 + 2*pp] + z.x * pf(p, P_EPI_MUT_STD); ne[2*pp + 1] = pos_s[24 + 2*pp + 1] + z.y * pf(p, P_EPI_MUT_STD); }
                esq += ne[2*pp]*ne[2*pp] + ne[2*pp+1]*ne[2*pp+1];
            }
            float einv = (esq > 1e-12f) ? rsqrt(esq) : 0.0f;
            for (int k = 0; k < 8; ++k) cos_s[24 + k] = (einv > 0.0f) ? (ne[k] * einv) : (k == 0 ? 1.0f : 0.0f);
        }

        cm[0] = 1u; // alive!
    }
}

kernel void v3_reclaim_dead(device uint* queues [[buffer(0)]],
                            device const uint* p [[buffer(1)]],
                            uint gid [[thread_position_in_grid]]) {
    uint cap = pu(p, P_CAP);
    uint dc = min(queues[Q_DEAD], cap);
    uint base = queues[Q_FREE_TOP];
    if (gid < dc && base + gid < cap) {
        queues[QUEUE_HDR + 2u * cap + base + gid] = queues[QUEUE_HDR + 3u * cap + gid];
    }
}

kernel void v3_finalize_free_top(device uint* queues [[buffer(0)]],
                                 device const uint* p [[buffer(1)]],
                                 uint gid [[thread_position_in_grid]]) {
    if (gid == 0u) {
        uint cap = pu(p, P_CAP);
        uint dc = min(queues[Q_DEAD], cap);
        queues[Q_FREE_TOP] = min(cap, queues[Q_FREE_TOP] + dc);

        // Advance monotonic 64-bit organism ID sequence once cleanly (INV-07, zero wrap race).
        uint bc = min(queues[Q_BIRTH], pu(p, P_MAX_BIRTHS));
        if (bc > 0u) {
            ulong cur_id = ulong(queues[Q_NEXT_ID_LO]) | (ulong(queues[Q_NEXT_ID_HI]) << 32ul);
            ulong next_id = cur_id + ulong(bc);
            queues[Q_NEXT_ID_LO] = uint(next_id & 0xfffffffful);
            queues[Q_NEXT_ID_HI] = uint(next_id >> 32ul);
        }

        // Accumulate per-tick signaling flow into 64-bit fixed-point micro-energy
        // (1 unit = 1e-6) so multi-thousand-tick windows never saturate f32 precision.
        float sig_t = as_type<float>(queues[Q_SIG_TICK]);
        queues[Q_SIG_TICK] = 0u;
        if (isfinite(sig_t) && sig_t > 0.0f) {
            float whole = floor(sig_t);
            float frac = max(0.0f, sig_t - whole);
            ulong add_micro = ulong(whole) * 1000000ul + ulong(frac * 1000000.0f + 0.5f);
            ulong cur_sig = ulong(queues[Q_SIG_LO]) | (ulong(queues[Q_SIG_HI]) << 32ul);
            ulong next_sig = cur_sig + add_micro;
            queues[Q_SIG_LO] = uint(next_sig & 0xfffffffful);
            queues[Q_SIG_HI] = uint(next_sig >> 32ul);
        }
    }
}
