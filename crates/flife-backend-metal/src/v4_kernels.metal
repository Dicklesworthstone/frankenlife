// FrankenLife Version 4 (`field-ecology-v4`) 100% GPU-Resident Apple Silicon
// Metal Compute Kernels (`V4-06`).
//
// Implements the frozen 16-aligned V4 ABI matching Reference CPU (`V4World`)
// and Dual RTX 4090 CUDA (`cuda/v4_kernels.cuh`) across every Option A & Option B
// switch and invariant (INV-01..05, INV-07, INV-08, INV-11, INV-13):
//   - 24-plane planar field (e, m_0..7, s_0..7, protease L, rho_tj, rho, ux, uy, B, e_far)
//   - 2x subgrid self-subtracted C^1 TSC pure-field sterics (INV-08) AND O(N) GPU
//     spatial-hash hard-core excluded volume (Option B)
//   - Selective tight-junction conserved diffusion & Beer-Lambert canopy shading
//   - 128-input SO(2)-equivariant geometric spatial retina (Option A vs Option B pinhole)
//   - Simdgroup-fused half2 2-hidden-layer F16 brains (128 -> H1 -> H2 -> 48 + E_reg[8x8])
//   - Clonal epigenetic gene regulation a_eff(h) + honest Flow::Remodeling cost
//   - Overdamped Stokesian mechanics + controller focal-adhesion anchoring
//   - Extracellular lytic digestion (Transfer::LyticRelease) + protease + immunity armor
//   - Bidirectional two-pass order-independent enzymatic morphogen clearing
//   - Clonal somatic fidelity & correlated L1/L2/sensory/E_reg mutations

#include <metal_stdlib>
using namespace metal;

constant int V4_PLANES = 24;
constant int V4_MOMENTS = 8;
constant int V4_MORPHOGENS = 8;
constant int V4_REC_LEN = 8;
constant int V4_INPUT_LEN = 128;
constant int V4_RAW_OUT_LEN = 48;

constant int PLANE_ENERGY = 0;
constant int PLANE_MOMENT0 = 1;
constant int PLANE_MORPH0 = 9;
constant int PLANE_PROTEASE = 17;
constant int PLANE_TJ_DENSITY = 18;
constant int PLANE_DENSITY = 19;
constant int PLANE_UX = 20;
constant int PLANE_UY = 21;
constant int PLANE_BARRIER = 22;
constant int PLANE_EFAR = 23;

// Derived 1x buffer offsets (in multiples of `cells`)
constant int DER_PRES = 0;
constant int DER_VORT = 1;
constant int DER_WPROX = 2;

// Fluid scratch offsets (in multiples of `cells`)
constant int FW_TMP0 = 0;   // 9 planes: 0..9
constant int FW_FACEU = 9;
constant int FW_FACEV = 10;
constant int FW_DIV = 11;
constant int FW_PHI = 12;

// Atomic accumulator offsets (in multiples of `cells`, total 30 * cells)
constant int ACC_DEMAND = 0;   // reused for 1x total density `rho` in Phase 1a
constant int ACC_RATIO = 1;    // reused for 1x `rho_tj` in Phase 1a
constant int ACC_DEP_E = 2;
constant int ACC_DEP_M0 = 3;   // 8 planes: 3..11
constant int ACC_DEP_S0 = 11;  // 8 planes: 11..19
constant int ACC_CLR_S0 = 19;  // 8 planes: 19..27 (bidirectional enzymatic clearing rates)
constant int ACC_DEP_PROT = 27;
constant int ACC_IMP_X = 28;
constant int ACC_IMP_Y = 29;

constant int ORG_META_STRIDE = 16;
constant int ORG_STATE_STRIDE = 64; // 0..8 kin, 8..16 a_base, 16..24 a_cur, 24..32 h_cur, 32..40 epi_kick, 40..44 prev_a/i/tj/pad, 44..48 hc_ax/ay, 48..56 next_rec, 56..64 next_aff
constant int ORG_OBS_STRIDE = 160;  // 0..128 retina inputs, 128..160 physical world-frame vectors `g[0..32]`
constant int BIRTH_REQ_STRIDE = 28;
constant int QUEUE_HDR = 24;

// Queue header indices (0..24)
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
constant int Q_SIG_TICK = 10;
constant int Q_SIG_LO = 11;
constant int Q_SIG_HI = 12;
constant int Q_REM_TICK = 13;
constant int Q_REM_LO = 14;
constant int Q_REM_HI = 15;
constant int Q_LYT_TICK = 16;
constant int Q_LYT_LO = 17;
constant int Q_LYT_HI = 18;

constant float V4_TAUF = 6.28318530717958647692f;
constant float V4_PIF  = 3.14159265358979323846f;
constant float V4_SQRT3_2 = 0.86602540378443864676f;

// Parameter buffer layout (160 u32 words; floats passed as u32 bit patterns)
inline float pf(device const uint* p, int idx) { return as_type<float>(p[idx]); }
inline uint  pu(device const uint* p, int idx) { return p[idx]; }
inline ulong pu64(device const uint* p, int lo_idx) {
    return ulong(p[lo_idx]) | (ulong(p[lo_idx + 1]) << 32ul);
}

// Parameter indices (must match `v4.rs` 1:1!)
constant int P_GX = 0;
constant int P_GY = 1;
constant int P_CAP = 2;
constant int P_MAX_BIRTHS = 3;
constant int P_VARIANT = 4;       // 0=Full, 1=ChemOnly, 2=FixedCtrl, 3=FreshOffspring
constant int P_H1 = 5;
constant int P_H2 = 6;
constant int P_EVAL_INTERVAL = 7;
constant int P_TOTAL_PARAMS = 8;
constant int P_B0_OFF = 9;
constant int P_W1_OFF = 10;
constant int P_B1_OFF = 11;
constant int P_W2_OFF = 12;
constant int P_B2_OFF = 13;
constant int P_EREG_OFF = 14;
// Flags bitmask:
//   bit 0: morphogens.enabled
//   bit 1: morphogens.bidirectional
//   bit 2: ambient.enabled
//   bit 3: environment.enabled
//   bit 4: fluid.enabled
//   bit 5: fluid.advect_conserved
//   bit 6: fluid.advect_morphogens
//   bit 7: retina.geometric
//   bit 8: mechanics.overdamped
//   bit 9: sterics.selective_tight_junctions
//   bit 10: trophics.lysis_enabled
//   bit 11: trophics.protease_enabled
//   bit 12: trophics.strict_trophics
//   bit 13: epigenetics.recurrent_enabled
//   bit 14: epigenetics.metabolic_differentiation
//   bit 15: epigenetics.oriented_budding
constant int P_FLAGS = 15;
constant int P_STERIC_MODE = 16;   // 0=off, 1=subgrid-field, 2=hard-core, 3=coarse-field
constant int P_STERIC_EOS = 17;    // 1=linear, 2=quadratic, 3=cubic
constant int P_AMB_MODE = 18;      // 0=neutral, 1=bands, 2=biome-mosaic, 3=uniform-axis
constant int P_LYSIS_MODE = 19;    // 0=neural-directed, 1=symplectic, 2=forward-kin
constant int P_HC_NX = 20;
constant int P_HC_NY = 21;
constant int P_SEED_LO = 22;       // 22..23
constant int P_TICK_LO = 24;       // 24..25 (cur_tick)
constant int P_NTICK_LO = 26;      // 26..27 (next_tick)
constant int P_CD_TICKS_LO = 28;   // 28..29
// Floats start at 30
constant int P_WORLD_W = 30;
constant int P_WORLD_H = 31;
constant int P_HX = 32;
constant int P_HY = 33;
constant int P_DT = 34;
constant int P_TINY_E = 35;
constant int P_UPTAKE_CAP = 36;
constant int P_UPTAKE_HSAT = 37;
constant int P_MAX_EFF = 38;
constant int P_TOX_SENS = 39;
constant int P_MAX_ACCEL = 40;
constant int P_MAX_SPEED = 41;
constant int P_BASE_DRAG = 42;     // overdamped_drag or chem.drag
constant int P_ANCHOR_GAIN = 43;
constant int P_LAT_THRUST = 44;
constant int P_BASAL_COST = 45;
constant int P_SENSOR_COST = 46;
constant int P_NEURAL_COST = 47;
constant int P_MOTION_COST = 48;
constant int P_BIRTH_ENERGY = 49;
constant int P_EMIT_MAX_RATE = 50;
constant int P_EMIT_GATE = 51;
constant int P_EMIT_ZERO_DIR = 52;
constant int P_EMIT_EFF = 53;
constant int P_REPRO_MAX_RATE = 54;
constant int P_REPRO_MIN_P_BEF = 55;
constant int P_REPRO_MIN_P_AFT = 56;
constant int P_REPRO_MIN_C = 57;
constant int P_REPRO_MIN_FRAC = 58;
constant int P_REPRO_MAX_FRAC = 59;
constant int P_DEATH_RECYCLE = 60;
// Retina & sensor scales
constant int P_RET_R1 = 61;
constant int P_RET_R2 = 62;
constant int P_RET_ESCALE = 63;
constant int P_RET_DSCALE = 64;
constant int P_RET_PSCALE = 65;
constant int P_RET_LSCALE = 66;
constant int P_COMP_FLOOR = 67;
constant int P_GRAD_LEN = 68;
constant int P_INT_E_SCALE = 69;
constant int P_AGE_SCALE = 70;
constant int P_VEL_SCALE = 71;
constant int P_DE_SCALE = 72;
// Sterics & TJ
constant int P_ST_KAPPA = 73;
constant int P_ST_REST = 74;
constant int P_ST_MAXP = 75;
constant int P_ST_GAIN = 76;
constant int P_ST_RADIUS = 77;
constant int P_ST_HC_STIFF = 78;
constant int P_TJ_KAPPA = 79;
// Morphogens
constant int P_MORPH_SEC_COST = 80;
constant int P_MORPH_MAX_RATE = 81;
constant int P_MORPH_CLR_RATE = 82;
constant int P_MORPH_CLR_COST = 83;
constant int P_MORPH_SENSE_SCALE = 84;
constant int P_MORPH_GRAD_SCALE = 85;
constant int P_MORPH_L0 = 86;      // 86..89: 4 octave characteristic lengths
// Ambient & Environment
constant int P_AMB_POWER = 90;
constant int P_AMB_GRAD_Y = 91;
constant int P_AMB_WAVE_AMP = 92;
constant int P_AMB_WAVE_PER = 93;
constant int P_AMB_PURITY = 94;
constant int P_CANOPY_SHADE = 95;
constant int P_WALL_REST = 96;
constant int P_GRAV_X = 97;
constant int P_GRAV_Y = 98;
// Fluid
constant int P_FLUID_REACT = 99;
constant int P_FLUID_MAX_SPD = 100;
constant int P_FLUID_VORT_TURN = 101;
// Trophics & Protease
constant int P_LYSIS_RATE = 102;
constant int P_LYSIS_EFF = 103;
constant int P_LYTIC_REL_FRAC = 104;
constant int P_LYTIC_REL_PUR = 105;
constant int P_PROT_MAX_RATE = 106;
constant int P_PROT_SEC_COST = 107;
constant int P_PROT_DMG_RATE = 108;
constant int P_IMM_MAINT_COST = 109;
constant int P_SYMP_WASTE = 110;
constant int P_SEN_SCALE = 111;
constant int P_SEN_MAX_MULT = 112;
// Epigenetics & Control
constant int P_EPI_ALPHA = 113;
constant int P_EPI_REM_COST = 114;
constant int P_EPI_GATE_BIAS = 115;
constant int P_ASYM_KICK = 116;
constant int P_BUD_RADIUS = 117;
constant int P_THRUST_GAIN = 118;
constant int P_NUT_CHEMO = 119;
constant int P_MORPH_CHEMO = 120;
constant int P_TURN_LIMIT = 121;
constant int P_VALVE_FLOOR = 122;
// Mutations
constant int P_MUT_W_PROB = 123;
constant int P_MUT_W_STD = 124;
constant int P_GENOME_MUT_P = 125;
constant int P_CHEM_MUT_P = 126;
constant int P_CORR_NEURON_P = 127;
constant int P_CORR_CHAN_P = 128;
constant int P_EREG_MUT_P = 129;
constant int P_CORR_STD = 130;
constant int P_CHEM_MUT_STD = 131;
constant int P_EPI_MUT_STD = 132;
// Per-dispatch transient args (140..148)
constant int P_ARG0 = 140;
constant int P_ARG1 = 141;
constant int P_ARG2 = 142;
constant int P_ARG3 = 143;
constant int P_ARG4 = 144;
constant int P_ARG5 = 145;
constant int P_ARG6 = 146;
constant int P_ARG7 = 147;

inline bool flag_on(device const uint* p, uint bit) { return (pu(p, P_FLAGS) & (1u << bit)) != 0u; }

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

inline float weber_fechner_f(float val, float scale) {
    float lv = log(1.0f + max(0.0f, val) / scale);
    return lv / (1.0f + lv);
}

// ---------------------------------------------------------------------------
// Native 64-bit Philox4x64-10 Semantic RNG (INV-11, matches flife-core 1:1)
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
    float a = V4_TAUF * half_open_f(w1);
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

inline half clamp_h16(float v) { return isfinite(v) ? half(clamp(v, -16.0f, 16.0f)) : half(0.0f); }

// ---------------------------------------------------------------------------
// Bilinear Dual-Cell Stencil & 2x C^1 Quadratic B-Spline (TSC) Subgrid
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

inline void tsc_weights_and_derivs(float d, thread float w[3], thread float dw[3]) {
    float a = 0.5f - d;
    float b = 0.5f + d;
    w[0] = 0.5f * a * a;
    w[1] = 0.75f - d * d;
    w[2] = 0.5f * b * b;
    dw[0] = -a;
    dw[1] = -2.0f * d;
    dw[2] = b;
}

inline float2 sample_subgrid_steric_grad(device const uint* subgrid_u32,
                                         device const float* barrier,
                                         float px, float py, int gx, int gy,
                                         float hx, float hy, device const uint* p) {
    float kappa = pf(p, P_ST_KAPPA);
    if (kappa <= 0.0f) return float2(0.0f, 0.0f);
    int sgx = gx * 2, sgy = gy * 2;
    float shx = 0.5f * hx, shy = 0.5f * hy;
    float fx = px / shx - 0.5f;
    float fy = py / shy - 0.5f;
    int cx = int(rint(fx));
    int cy = int(rint(fy));
    float dx = fx - float(cx);
    float dy = fy - float(cy);
    float wx[3], dwx[3], wy[3], dwy[3];
    tsc_weights_and_derivs(dx, wx, dwx);
    tsc_weights_and_derivs(dy, wy, dwy);

    uint eos = pu(p, P_STERIC_EOS);
    float rho0 = pf(p, P_ST_REST);
    float pmax = pf(p, P_ST_MAXP);
    float gpx = 0.0f, gpy = 0.0f;
    for (int oy = -1; oy <= 1; ++oy) {
        int sy = mod_i(cy + oy, sgy);
        int row = sy * sgx;
        int by = (sy >> 1) * gx;
        float wy_j = wy[oy + 1], dwy_j = dwy[oy + 1];
        for (int ox = -1; ox <= 1; ++ox) {
            int sx = mod_i(cx + ox, sgx);
            if (barrier[by + (sx >> 1)] > 0.5f) continue;
            float wx_i = wx[ox + 1], dwx_i = dwx[ox + 1];
            float self_w = wx_i * wy_j;
            float rho_tot = as_type<float>(subgrid_u32[row + sx]);
            float rho_ext = max(0.0f, rho_tot - self_w);
            float ex = max(0.0f, rho_ext - rho0);
            if (ex <= 1e-7f) continue;
            float raw_p = (eos == 1u) ? (kappa * ex)
                        : ((eos == 3u) ? (kappa * ex * ex * ex) : (kappa * ex * ex));
            float pv = min(raw_p, pmax);
            gpx += pv * dwx_i * wy_j;
            gpy += pv * wx_i * dwy_j;
        }
    }
    return float2(gpx / shx, gpy / shy);
}

inline void compute_expressed_affinity(thread const float a_base[8],
                                       device const half* ereg,
                                       thread const float h[8],
                                       bool enabled, float alpha,
                                       thread float out_aff[8]) {
    if (!enabled || alpha <= 0.0f) {
        for (int c = 0; c < 8; ++c) out_aff[c] = a_base[c];
        return;
    }
    float nsq = 0.0f;
    for (int c = 0; c < 8; ++c) {
        float d = 0.0f;
        int row = c * 8;
        for (int j = 0; j < 8; ++j) d += float(ereg[row + j]) * h[j];
        float vc = a_base[c] + alpha * d;
        out_aff[c] = vc;
        nsq += vc * vc;
    }
    if (nsq > 1e-12f && isfinite(nsq)) {
        float inv = rsqrt(nsq);
        for (int c = 0; c < 8; ++c) out_aff[c] *= inv;
    } else {
        for (int c = 0; c < 8; ++c) out_aff[c] = a_base[c];
    }
}

// ---------------------------------------------------------------------------
// Utility & Active-List Kernels
// ---------------------------------------------------------------------------
kernel void v4_zero_u32(device uint* buf [[buffer(0)]],
                        device const uint* p [[buffer(1)]],
                        uint gid [[thread_position_in_grid]]) {
    uint start = pu(p, P_ARG0);
    uint len = pu(p, P_ARG1);
    uint fill_val = pu(p, P_ARG2);
    if (gid < len) buf[start + gid] = fill_val;
}

kernel void v4_copy_f32(device const float* src [[buffer(0)]],
                        device float* dst [[buffer(1)]],
                        device const uint* p [[buffer(2)]],
                        uint gid [[thread_position_in_grid]]) {
    uint src_off = pu(p, P_ARG0);
    uint dst_off = pu(p, P_ARG1);
    uint len = pu(p, P_ARG2);
    if (gid < len) dst[dst_off + gid] = src[src_off + gid];
}

kernel void v4_build_active(device const uint* org_meta [[buffer(0)]],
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
// Phase 1a: 1x rho + rho_tj + 2x Subgrid TSC Sterics + Option B Hard-Core Hash
// ---------------------------------------------------------------------------
kernel void v4_scatter_densities(device const uint* queues [[buffer(0)]],
                                 device const float* org_state [[buffer(1)]],
                                 device const float* field_next [[buffer(2)]],
                                 device atomic_uint* accum [[buffer(3)]],
                                 device atomic_uint* subgrid_u32 [[buffer(4)]],
                                 device const uint* p [[buffer(5)]],
                                 uint gid [[thread_position_in_grid]]) {
    uint n_active = queues[Q_ACTIVE];
    if (gid >= n_active) return;
    uint s = queues[QUEUE_HDR + gid];
    int gx = int(pu(p, P_GX)), gy = int(pu(p, P_GY)), cells = gx * gy;
    float hx = pf(p, P_HX), hy = pf(p, P_HY);
    float inv_hx = 1.0f / hx, inv_hy = 1.0f / hy;
    device const float* os = org_state + s * ORG_STATE_STRIDE;
    float px = os[0], py = os[1];
    device const float* barrier = field_next + PLANE_BARRIER * cells;

    // 1x density + selective tight-junction density
    float tj_w = flag_on(p, 9u) ? clamp(os[42], 0.0f, 1.0f) : 1.0f;
    BilinStencil st = make_stencil(px, py, gx, gy, inv_hx, inv_hy);
    int idx[4]; float w[4];
    cic_weights(st, barrier, idx, w);
    for (int j = 0; j < 4; ++j) {
        if (w[j] > 0.0f) {
            atomic_add_f32(&accum[ACC_DEMAND * cells + idx[j]], w[j]);
            if (tj_w > 0.0f) atomic_add_f32(&accum[ACC_RATIO * cells + idx[j]], w[j] * tj_w);
        }
    }

    // 2x subgrid C^1 quadratic B-spline (TSC) density (`INV-08` pure-field Option A)
    if (pu(p, P_STERIC_MODE) == 1u) {
        int sgx = gx * 2, sgy = gy * 2;
        float shx = 0.5f * hx, shy = 0.5f * hy;
        float fx = px / shx - 0.5f;
        float fy = py / shy - 0.5f;
        int cx = int(rint(fx));
        int cy = int(rint(fy));
        float dx = fx - float(cx);
        float dy = fy - float(cy);
        float wx[3], dwx[3], wy[3], dwy[3];
        tsc_weights_and_derivs(dx, wx, dwx);
        tsc_weights_and_derivs(dy, wy, dwy);
        for (int oy = -1; oy <= 1; ++oy) {
            int sy = mod_i(cy + oy, sgy);
            int row = sy * sgx;
            int by = (sy >> 1) * gx;
            float wy_j = wy[oy + 1];
            for (int ox = -1; ox <= 1; ++ox) {
                int sx = mod_i(cx + ox, sgx);
                if (barrier[by + (sx >> 1)] > 0.5f) continue;
                float weight = wx[ox + 1] * wy_j;
                if (weight > 0.0f) atomic_add_f32(&subgrid_u32[row + sx], weight);
            }
        }
    }
}

kernel void v4_density_and_pressure(device const uint* accum [[buffer(0)]],
                                    device const uint* subgrid_u32 [[buffer(1)]],
                                    device float* field_next [[buffer(2)]],
                                    device float* derived [[buffer(3)]],
                                    device const uint* p [[buffer(4)]],
                                    uint gid [[thread_position_in_grid]]) {
    int gx = int(pu(p, P_GX)), gy = int(pu(p, P_GY)), cells = gx * gy;
    if (int(gid) >= cells) return;
    if (field_next[PLANE_BARRIER * cells + gid] > 0.5f) {
        field_next[PLANE_DENSITY * cells + gid] = 0.0f;
        field_next[PLANE_TJ_DENSITY * cells + gid] = 0.0f;
        derived[DER_PRES * cells + gid] = 0.0f;
        return;
    }
    float rho = as_type<float>(accum[ACC_DEMAND * cells + gid]);
    float rho_tj = as_type<float>(accum[ACC_RATIO * cells + gid]);
    field_next[PLANE_DENSITY * cells + gid] = rho;
    field_next[PLANE_TJ_DENSITY * cells + gid] = rho_tj;

    uint smode = pu(p, P_STERIC_MODE);
    float kap = pf(p, P_ST_KAPPA);
    if (kap <= 0.0f || smode == 0u || smode == 2u) {
        derived[DER_PRES * cells + gid] = 0.0f;
        return;
    }
    uint eos = pu(p, P_STERIC_EOS);
    float rho0 = pf(p, P_ST_REST);
    float pmax = pf(p, P_ST_MAXP);
    if (smode == 1u) {
        int y = int(gid) / gx, x = int(gid) - y * gx;
        int sgx = gx * 2;
        float psum = 0.0f;
        for (int dy = 0; dy < 2; ++dy) {
            int row = (2 * y + dy) * sgx;
            for (int dx = 0; dx < 2; ++dx) {
                float sr = as_type<float>(subgrid_u32[row + 2 * x + dx]);
                float ex = max(0.0f, sr - rho0);
                float raw = (eos == 1u) ? (kap * ex) : ((eos == 3u) ? (kap * ex * ex * ex) : (kap * ex * ex));
                psum += min(raw, pmax);
            }
        }
        derived[DER_PRES * cells + gid] = 0.25f * psum;
    } else {
        float ex = max(0.0f, rho - rho0);
        float raw = (eos == 1u) ? (kap * ex) : ((eos == 3u) ? (kap * ex * ex * ex) : (kap * ex * ex));
        derived[DER_PRES * cells + gid] = min(raw, pmax);
    }
}

// Option B (`sterics.mode == "hard-core"`): O(N) GPU uniform spatial linked-list hash
kernel void v4_hc_insert(device const uint* queues [[buffer(0)]],
                         device const float* org_state [[buffer(1)]],
                         device atomic_uint* hc_head [[buffer(2)]],
                         device uint* hc_next [[buffer(3)]],
                         device const uint* p [[buffer(4)]],
                         uint gid [[thread_position_in_grid]]) {
    uint n_active = queues[Q_ACTIVE];
    if (gid >= n_active) return;
    uint s = queues[QUEUE_HDR + gid];
    int nx = int(pu(p, P_HC_NX)), ny = int(pu(p, P_HC_NY));
    float cw = pf(p, P_WORLD_W) / float(nx);
    float ch = pf(p, P_WORLD_H) / float(ny);
    float px = org_state[s * ORG_STATE_STRIDE + 0];
    float py = org_state[s * ORG_STATE_STRIDE + 1];
    int cx = mod_i(int(floor(px / cw)), nx);
    int cy = mod_i(int(floor(py / ch)), ny);
    uint prev = atomic_exchange_explicit(&hc_head[cy * nx + cx], s, memory_order_relaxed);
    hc_next[s] = prev;
}

kernel void v4_hc_force(device const uint* queues [[buffer(0)]],
                        device float* org_state [[buffer(1)]],
                        device const uint* hc_head [[buffer(2)]],
                        device const uint* hc_next [[buffer(3)]],
                        device const uint* p [[buffer(4)]],
                        uint gid [[thread_position_in_grid]]) {
    uint n_active = queues[Q_ACTIVE];
    if (gid >= n_active) return;
    uint s = queues[QUEUE_HDR + gid];
    float d_cut = 2.0f * pf(p, P_ST_RADIUS);
    float stiff = pf(p, P_ST_HC_STIFF);
    if (d_cut <= 0.0f || stiff <= 0.0f) {
        org_state[s * ORG_STATE_STRIDE + 44] = 0.0f;
        org_state[s * ORG_STATE_STRIDE + 45] = 0.0f;
        return;
    }
    float d_cut_sq = d_cut * d_cut;
    float ww = pf(p, P_WORLD_W), wh = pf(p, P_WORLD_H);
    float hw = 0.5f * ww, hh = 0.5f * wh;
    int nx = int(pu(p, P_HC_NX)), ny = int(pu(p, P_HC_NY));
    float cw = ww / float(nx), ch = wh / float(ny);
    float pix = org_state[s * ORG_STATE_STRIDE + 0];
    float piy = org_state[s * ORG_STATE_STRIDE + 1];
    int cx = mod_i(int(floor(pix / cw)), nx);
    int cy = mod_i(int(floor(piy / ch)), ny);
    float ax = 0.0f, ay = 0.0f;
    for (int dy = -1; dy <= 1; ++dy) {
        int nyc = mod_i(cy + dy, ny);
        int row = nyc * nx;
        for (int dx = -1; dx <= 1; ++dx) {
            int nxc = mod_i(cx + dx, nx);
            uint j = hc_head[row + nxc];
            int guard = 0;
            while (j != 0xffffffffu && guard < 128) {
                ++guard;
                if (j != s) {
                    float rx = pix - org_state[j * ORG_STATE_STRIDE + 0];
                    float ry = piy - org_state[j * ORG_STATE_STRIDE + 1];
                    if (rx > hw) rx -= ww; else if (rx < -hw) rx += ww;
                    if (ry > hh) ry -= wh; else if (ry < -hh) ry += wh;
                    float d2 = rx * rx + ry * ry;
                    if (d2 > 1e-12f && d2 < d_cut_sq) {
                        float d = sqrt(d2);
                        float mag = stiff * (1.0f - d / d_cut) / d;
                        ax += rx * mag;
                        ay += ry * mag;
                    }
                }
                j = hc_next[j];
            }
        }
    }
    org_state[s * ORG_STATE_STRIDE + 44] = ax;
    org_state[s * ORG_STATE_STRIDE + 45] = ay;
}

// ---------------------------------------------------------------------------
// Phase 1b: Selective Tight-Junction Diffusion, Ambient Sunlight, Fluid, Advect
// ---------------------------------------------------------------------------
kernel void v4_diffuse_planes(device const float* src_buf [[buffer(0)]],
                              device const float* barrier_buf [[buffer(1)]],
                              device float* dst_buf [[buffer(2)]],
                              device const uint* p [[buffer(3)]],
                              uint gid [[thread_position_in_grid]]) {
    int gx = int(pu(p, P_GX)), gy = int(pu(p, P_GY));
    int cells = gx * gy;
    int n_planes = int(pu(p, P_ARG2));
    if (int(gid) >= cells * n_planes) return;

    int pl = int(gid) / cells;
    int idx = int(gid) - pl * cells;
    int y = idx / gx, x = idx - y * gx;

    int src_off = int(pu(p, P_ARG0)) + pl * cells;
    int dst_off = int(pu(p, P_ARG1)) + pl * cells;
    device const float* barrier = barrier_buf + PLANE_BARRIER * cells;

    if (barrier[idx] > 0.5f) { dst_buf[dst_off + idx] = 0.0f; return; }
    int xw = (x > 0) ? (x - 1) : (gx - 1);
    int xe = (x + 1 < gx) ? (x + 1) : 0;
    int ys = (y > 0) ? (y - 1) : (gy - 1);
    int yn = (y + 1 < gy) ? (y + 1) : 0;
    int iw = y * gx + xw, ie = y * gx + xe, is = ys * gx + x, in_ = yn * gx + x;

    float ax = pf(p, P_ARG3), ay = pf(p, P_ARG4), dec = pf(p, P_ARG5);
    uint clamp_mode = pu(p, P_ARG6); // 0=none (fluid), 1=conserved (with selective TJ), 2=nonneg (morph/protease)
    float tj_k = (clamp_mode == 1u) ? pf(p, P_TJ_KAPPA) : 0.0f;
    float ww, we, ws, wn;
    if (tj_k > 0.0f) {
        // Uses Plane 18 (cell-expressed selective `rho_tj`!)
        device const float* rhotj = barrier_buf + PLANE_TJ_DENSITY * cells;
        float pc = 0.04f + 0.96f / (1.0f + tj_k * max(0.0f, rhotj[idx]));
        float pw = 0.04f + 0.96f / (1.0f + tj_k * max(0.0f, rhotj[iw]));
        float pe = 0.04f + 0.96f / (1.0f + tj_k * max(0.0f, rhotj[ie]));
        float ps = 0.04f + 0.96f / (1.0f + tj_k * max(0.0f, rhotj[is]));
        float pn = 0.04f + 0.96f / (1.0f + tj_k * max(0.0f, rhotj[in_]));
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

kernel void v4_ambient(device float* field [[buffer(0)]],
                       device const uint* p [[buffer(1)]],
                       uint gid [[thread_position_in_grid]]) {
    int gx = int(pu(p, P_GX)), gy = int(pu(p, P_GY)), cells = gx * gy;
    if (int(gid) >= cells) return;
    if (!flag_on(p, 2u) || pf(p, P_AMB_POWER) <= 0.0f) return;
    if (field[PLANE_BARRIER * cells + gid] > 0.5f) return;

    int y = int(gid) / gx, x = int(gid) - y * gx;
    float dt = pf(p, P_DT);
    float base_e = pf(p, P_AMB_POWER) * pf(p, P_HX) * pf(p, P_HY) * dt;
    ulong tick = pu64(p, P_TICK_LO);
    float t_sec = (float(tick) + 0.5f) * dt;
    float wp = (pf(p, P_AMB_WAVE_PER) > 0.0f) ? (V4_TAUF * (t_sec / pf(p, P_AMB_WAVE_PER))) : 0.0f;
    float xn = (float(x) + 0.5f) / float(gx);
    float yn = (float(y) + 0.5f) / float(gy);
    float grad_f = 1.0f + pf(p, P_AMB_GRAD_Y) * (2.0f * yn - 1.0f);
    float wave = (pf(p, P_AMB_WAVE_AMP) > 0.0f) ? (pf(p, P_AMB_WAVE_AMP) * sin(wp + V4_TAUF * xn)) : 0.0f;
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
                float a = V4_TAUF * yn;
                v[0] = cos(a); v[1] = sin(a); v[2] = cos(2.0f*a); v[3] = sin(2.0f*a);
                v[4] = cos(3.0f*a); v[5] = sin(3.0f*a); v[6] = cos(4.0f*a); v[7] = sin(4.0f*a);
            } else {
                float ax = V4_TAUF * xn, ay = V4_TAUF * yn;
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

kernel void v4_blur_efar(device const float* src [[buffer(0)]],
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

kernel void v4_wall_prox(device const float* src [[buffer(0)]],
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

kernel void v4_clamp_fluid(device float* field_next [[buffer(0)]],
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

kernel void v4_fluid_mac_faces(device const float* field_next [[buffer(0)]],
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

kernel void v4_fluid_div(device const float* field_next [[buffer(0)]],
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

kernel void v4_fluid_rbgs(device const float* field_next [[buffer(0)]],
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

kernel void v4_fluid_project_faces(device const float* field_next [[buffer(0)]],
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

kernel void v4_fluid_reconstruct(device const float* fw [[buffer(0)]],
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

kernel void v4_vorticity(device const float* field_next [[buffer(0)]],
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

kernel void v4_upwind_advect(device const float* field_next [[buffer(0)]],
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
// Phase 2a: 128-Input SO(2)-Equivariant Geometric Spatial Retina (1 thread/org)
// ---------------------------------------------------------------------------
kernel void v4_sense_active(device atomic_uint* queues [[buffer(0)]],
                            device uint* org_meta [[buffer(1)]],
                            device float* org_state [[buffer(2)]],
                            device float* org_obs [[buffer(3)]],
                            device const float* obs_field [[buffer(4)]],
                            device const float* derived [[buffer(5)]],
                            device const uint* subgrid_u32 [[buffer(6)]],
                            device const uint* p [[buffer(7)]],
                            uint gid [[thread_position_in_grid]]) {
    uint n_active = atomic_load_explicit(&queues[Q_ACTIVE], memory_order_relaxed);
    if (gid >= n_active) return;
    uint s = atomic_load_explicit(&queues[QUEUE_HDR + gid], memory_order_relaxed);

    int gx = int(pu(p, P_GX)), gy = int(pu(p, P_GY)), cells = gx * gy;
    float hx = pf(p, P_HX), hy = pf(p, P_HY);
    float inv_hx = 1.0f / hx, inv_hy = 1.0f / hy;
    float inv_area = inv_hx * inv_hy;

    device float* os = org_state + s * ORG_STATE_STRIDE;
    float ox = os[0], oy = os[1], ovx = os[2], ovy = os[3], th = os[4], en = os[5], dE = os[6];
    float cos_t = cos(th), sin_t = sin(th);
    float fx_v = cos_t, fy_v = sin_t, lx_v = -sin_t, ly_v = cos_t;

    BilinStencil st = make_stencil(ox, oy, gx, gy, inv_hx, inv_hy);
    device float* x = org_obs + s * ORG_OBS_STRIDE;
    device float* g = x + V4_INPUT_LEN;

    // 8 body-frame probe ring positions
    float r1 = pf(p, P_RET_R1), r2 = pf(p, P_RET_R2);
    float pxs[8] = {
        ox + r1 * fx_v,
        ox - r1 * fx_v,
        ox + r1 * lx_v,
        ox - r1 * lx_v,
        ox + r2 * fx_v,
        ox + r2 * (0.5f * fx_v + V4_SQRT3_2 * lx_v),
        ox + r2 * (0.5f * fx_v - V4_SQRT3_2 * lx_v),
        ox - r2 * fx_v
    };
    float pys[8] = {
        oy + r1 * fy_v,
        oy - r1 * fy_v,
        oy + r1 * ly_v,
        oy - r1 * ly_v,
        oy + r2 * fy_v,
        oy + r2 * (0.5f * fy_v + V4_SQRT3_2 * ly_v),
        oy + r2 * (0.5f * fy_v - V4_SQRT3_2 * ly_v),
        oy - r2 * fy_v
    };

    float escale = pf(p, P_RET_ESCALE);
    float dscale = pf(p, P_RET_DSCALE);
    float pscale = pf(p, P_RET_PSCALE);
    float lscale = pf(p, P_RET_LSCALE);
    float cfloor = pf(p, P_COMP_FLOOR);
    float gls = pf(p, P_GRAD_LEN);
    float mss = pf(p, P_MORPH_SENSE_SCALE);
    float mgs = pf(p, P_MORPH_GRAD_SCALE);
    float ivs = 1.0f / pf(p, P_VEL_SCALE);

    // Sample center fluid & vorticity
    bool fluid_on = flag_on(p, 4u);
    float uxl = fluid_on ? sample_val(obs_field + PLANE_UX * cells, st) : 0.0f;
    float uyl = fluid_on ? sample_val(obs_field + PLANE_UY * cells, st) : 0.0f;
    float vtl = fluid_on ? sample_val(derived + DER_VORT * cells, st) : 0.0f;
    g[20] = uxl; g[21] = uyl; g[22] = vtl;

    // [0..8]: Intrinsic + velocity + relative fluid + vorticity
    ulong cur_tick = pu64(p, P_TICK_LO);
    ulong nt = pu64(p, P_NTICK_LO);
    ulong bt = ulong(org_meta[s * ORG_META_STRIDE + 6]) | (ulong(org_meta[s * ORG_META_STRIDE + 7]) << 32ul);
    float age_s = float(cur_tick >= bt ? (cur_tick - bt) : 0ul) * pf(p, P_DT);
    float ep = max(0.0f, en);
    float rux = uxl - ovx, ruy = uyl - ovy;
    x[0] = ep / (ep + pf(p, P_INT_E_SCALE));
    x[1] = tanh(dE / pf(p, P_DE_SCALE));
    x[2] = age_s / (age_s + pf(p, P_AGE_SCALE));
    x[3] = tanh((ovx * cos_t + ovy * sin_t) * ivs);
    x[4] = tanh((-ovx * sin_t + ovy * cos_t) * ivs);
    x[5] = tanh((rux * cos_t + ruy * sin_t) * ivs);
    x[6] = tanh((-rux * sin_t + ruy * cos_t) * ivs);
    x[7] = tanh(0.5f * vtl);

    // [8..16]: Recurrent epigenetic internal state h[0..8]
    bool rec_on = flag_on(p, 13u);
    for (int k = 0; k < 8; ++k) x[8 + k] = rec_on ? os[24 + k] : 0.0f;

    // [16..24]: Own expressed 8D chemical affinity a_eff[0..8]
    float aff[8];
    for (int k = 0; k < 8; ++k) { aff[k] = os[16 + k]; x[16 + k] = aff[k]; }
    float symp[8] = {-aff[1], aff[0], -aff[3], aff[2], -aff[5], aff[4], -aff[7], aff[6]};

    // [24..32]: Center 8D chemical composition z_center + near energy gradient
    float3 eg = sample_grad(obs_field + PLANE_ENERGY * cells, st);
    g[24] = eg.x;
    float r0 = max(0.0f, eg.x * inv_area);
    float dq0 = escale / ((r0 + escale) * (r0 + escale));
    float gqx = dq0 * eg.y * inv_area, gqy = dq0 * eg.z * inv_area;
    g[0] = gqx; g[1] = gqy;
    float inv_c0 = 1.0f / (r0 + cfloor);
    float align_c = 0.0f, align_s = 0.0f;
    for (int k = 0; k < 8; ++k) {
        float mk = sample_val(obs_field + (PLANE_MOMENT0 + k) * cells, st) * inv_area;
        float zk = clamp(mk * inv_c0, -1.0f, 1.0f);
        x[24 + k] = zk;
        align_c += zk * aff[k];
        align_s += zk * symp[k];
    }

    // [32..40] & [48..72]: Geometric multi-ring probes (zeroed in Option B `pinhole`)
    bool geom = flag_on(p, 7u);
    BilinStencil pst[8];
    if (geom) {
        for (int pi = 0; pi < 8; ++pi) {
            pst[pi] = make_stencil(pxs[pi], pys[pi], gx, gy, inv_hx, inv_hy);
            float ep_p = max(0.0f, sample_val(obs_field + PLANE_ENERGY * cells, pst[pi]) * inv_area);
            float rhop = max(0.0f, sample_val(obs_field + PLANE_DENSITY * cells, pst[pi]));
            float inv_cp = 1.0f / (ep_p + cfloor);
            float align_p = 0.0f;
            for (int k = 0; k < 8; ++k) {
                float mk = sample_val(obs_field + (PLANE_MOMENT0 + k) * cells, pst[pi]) * inv_area;
                float zk = clamp(mk * inv_cp, -1.0f, 1.0f);
                if (pi == 0) x[32 + k] = zk;
                align_p += zk * aff[k];
            }
            int base = 48 + 3 * pi;
            x[base]     = weber_fechner_f(ep_p, escale);
            x[base + 1] = rhop / (rhop + dscale);
            x[base + 2] = clamp(align_p, -1.0f, 1.0f);
        }
    } else {
        for (int k = 0; k < 8; ++k) x[32 + k] = 0.0f;
        for (int k = 0; k < 24; ++k) x[48 + k] = 0.0f;
    }

    // [40..48]: Center environment scalars
    float rf = max(0.0f, sample_val(obs_field + PLANE_EFAR * cells, st) * inv_area);
    float rho0 = max(0.0f, sample_val(obs_field + PLANE_DENSITY * cells, st));
    float3 pg1x = sample_grad(derived + DER_PRES * cells, st);
    float p_pos = max(0.0f, pg1x.x);
    float3 lg = sample_grad(obs_field + PLANE_PROTEASE * cells, st);
    float l_pos = max(0.0f, lg.x);
    g[23] = l_pos;
    float wprox = clamp(sample_val(derived + DER_WPROX * cells, st), 0.0f, 1.0f);

    x[40] = weber_fechner_f(r0, escale);
    x[41] = weber_fechner_f(rf, escale);
    x[42] = clamp(align_c, -1.0f, 1.0f);
    x[43] = clamp(align_s, -1.0f, 1.0f);
    x[44] = rho0 / (rho0 + dscale);
    x[45] = p_pos / (p_pos + pscale);
    x[46] = weber_fechner_f(l_pos, lscale);
    x[47] = wprox;

    // [72..104]: 8 multi-scale morphogens x 4 (wf0, g_par, g_perp, inner-ring radial Laplacian)
    bool morph_on = flag_on(p, 0u);
    for (int k = 0; k < 8; ++k) {
        int base = 72 + 4 * k;
        if (morph_on) {
            device const float* mp = obs_field + (PLANE_MORPH0 + k) * cells;
            float3 sg = sample_grad(mp, st);
            float sk = max(0.0f, sg.x);
            float wf0 = weber_fechner_f(sk, mss);
            float lk = pf(p, P_MORPH_L0 + (k >> 1));
            float sc = lk / (sk + mss);
            float gmx = sc * sg.y, gmy = sc * sg.z;
            float gmag = length(float2(gmx, gmy));
            if (gmag > 4.0f && gmag > 0.0f) { float c = 4.0f / gmag; gmx *= c; gmy *= c; }
            g[2 + 2*k] = gmx; g[2 + 2*k + 1] = gmy;
            float lap = 0.0f;
            if (geom) {
                float s1 = weber_fechner_f(sample_val(mp, pst[0]), mss);
                float s2 = weber_fechner_f(sample_val(mp, pst[1]), mss);
                float s3 = weber_fechner_f(sample_val(mp, pst[2]), mss);
                float s4 = weber_fechner_f(sample_val(mp, pst[3]), mss);
                lap = clamp(0.25f * (s1 + s2 + s3 + s4) - wf0, -1.0f, 1.0f);
            }
            x[base]     = wf0;
            x[base + 1] = tanh(mgs * (gmx * cos_t + gmy * sin_t));
            x[base + 2] = tanh(mgs * (-gmx * sin_t + gmy * cos_t));
            x[base + 3] = lap;
        } else {
            g[2 + 2*k] = 0.0f; g[2 + 2*k + 1] = 0.0f;
            x[base] = 0.0f; x[base + 1] = 0.0f; x[base + 2] = 0.0f; x[base + 3] = 0.0f;
        }
    }

    // [104..120]: 4 octaves (s_0, s_2, s_4, s_6) x 4 outer probes P_5..P_8
    if (geom && morph_on) {
        for (int oct = 0; oct < 4; ++oct) {
            device const float* mp = obs_field + (PLANE_MORPH0 + 2 * oct) * cells;
            for (int op = 0; op < 4; ++op) {
                x[104 + 4 * oct + op] = weber_fechner_f(sample_val(mp, pst[4 + op]), mss);
            }
        }
    } else {
        for (int k = 0; k < 16; ++k) x[104 + k] = 0.0f;
    }

    // [120..128]: Physical gradients (nutrient, steric pressure, protease) + proprioception
    float2 gp = (pu(p, P_STERIC_MODE) == 1u)
        ? sample_subgrid_steric_grad(subgrid_u32, obs_field + PLANE_BARRIER * cells, ox, oy, gx, gy, hx, hy, p)
        : float2(pg1x.y, pg1x.z);
    g[18] = gp.x; g[19] = gp.y;
    float sl = 1.0f / (l_pos + lscale);
    float glx = lg.y * sl, gly = lg.z * sl;
    x[120] = tanh(gls * (gqx * cos_t + gqy * sin_t));
    x[121] = tanh(gls * (-gqx * sin_t + gqy * cos_t));
    x[122] = tanh(gls * (gp.x * cos_t + gp.y * sin_t));
    x[123] = tanh(gls * (-gp.x * sin_t + gp.y * cos_t));
    x[124] = tanh(gls * (glx * cos_t + gly * sin_t));
    x[125] = tanh(gls * (-glx * sin_t + gly * cos_t));
    x[126] = clamp(os[40], 0.0f, 1.0f);
    x[127] = clamp(os[41], 0.0f, 1.0f);

    // Default next_rec & next_aff to current state (overwritten by v4_mlp_simdgroup if due)
    for (int k = 0; k < 8; ++k) {
        os[48 + k] = rec_on ? os[24 + k] : 0.0f;
        os[56 + k] = os[16 + k];
    }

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
// Phase 2b: Simdgroup-Fused half2 2-Hidden-Layer F16 Brain (128->H1->H2->48 + E_reg)
// ---------------------------------------------------------------------------
kernel void v4_mlp_simdgroup(device const uint* queues [[buffer(0)]],
                             device uint* org_meta [[buffer(1)]],
                             device float* org_state [[buffer(2)]],
                             device const float* org_obs [[buffer(3)]],
                             device float* org_held_raw [[buffer(4)]],
                             device const uint* weights_u32 [[buffer(5)]],
                             device const uint* p [[buffer(6)]],
                             uint tgid [[threadgroup_position_in_grid]],
                             uint simd_lane [[thread_index_in_simdgroup]],
                             uint simd_id [[simdgroup_index_in_threadgroup]]) {
    threadgroup float sh_x[4][128];
    threadgroup float sh_h1[4][64];
    threadgroup float sh_h2[4][64];

    uint cap = pu(p, P_CAP);
    uint n_due = queues[Q_DUE];
    uint idx = tgid * 4u + simd_id;
    if (idx >= n_due) return;

    uint s = queues[QUEUE_HDR + cap + idx];
    device float* out_row = org_held_raw + s * V4_RAW_OUT_LEN;
    uint total_p = pu(p, P_TOTAL_PARAMS);
    device const half* W = reinterpret_cast<device const half*>(weights_u32 + ulong(s) * ulong(total_p >> 1));

    if (pu(p, P_VARIANT) == 1u) {
        for (uint o = simd_lane; o < uint(V4_RAW_OUT_LEN); o += 32u) out_row[o] = 0.0f;
    } else {
        device const float* xg = org_obs + s * ORG_OBS_STRIDE;
        sh_x[simd_id][simd_lane]        = xg[simd_lane];
        sh_x[simd_id][simd_lane + 32u]  = xg[simd_lane + 32u];
        sh_x[simd_id][simd_lane + 64u]  = xg[simd_lane + 64u];
        sh_x[simd_id][simd_lane + 96u]  = xg[simd_lane + 96u];
        simdgroup_barrier(mem_flags::mem_threadgroup);

        uint H1 = pu(p, P_H1), H2 = pu(p, P_H2);
        uint b0_off = pu(p, P_B0_OFF);
        uint w1_off = pu(p, P_W1_OFF);
        uint b1_off = pu(p, P_B1_OFF);
        uint w2_off = pu(p, P_W2_OFF);
        uint b2_off = pu(p, P_B2_OFF);

        // Layer 1: 128 -> H1 (4 weights/lane via two half2 loads!)
        for (uint j = 0; j < H1; ++j) {
            device const half2* r2 = reinterpret_cast<device const half2*>(W + j * 128u);
            float2 w_lo = float2(r2[2u * simd_lane]);
            float2 w_hi = float2(r2[2u * simd_lane + 1u]);
            uint xi = 4u * simd_lane;
            float acc = w_lo.x * sh_x[simd_id][xi]      + w_lo.y * sh_x[simd_id][xi + 1u]
                      + w_hi.x * sh_x[simd_id][xi + 2u] + w_hi.y * sh_x[simd_id][xi + 3u];
            acc = simd_sum(acc);
            if (simd_lane == 0u) sh_h1[simd_id][j] = tanh(acc + float(W[b0_off + j]));
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);

        // Layer 2: H1 -> H2
        for (uint k = 0; k < H2; ++k) {
            device const half* r1 = W + w1_off + k * H1;
            float acc = 0.0f;
            for (uint j = simd_lane; j < H1; j += 32u) acc += float(r1[j]) * sh_h1[simd_id][j];
            acc = simd_sum(acc);
            if (simd_lane == 0u) sh_h2[simd_id][k] = tanh(acc + float(W[b1_off + k]));
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);

        // Layer 3 (strictly linear): H2 -> 48
        for (uint o = 0; o < uint(V4_RAW_OUT_LEN); ++o) {
            device const half* r2 = W + w2_off + o * H2;
            float acc = 0.0f;
            for (uint k = simd_lane; k < H2; k += 32u) acc += float(r2[k]) * sh_h2[simd_id][k];
            acc = simd_sum(acc);
            if (simd_lane == 0u) out_row[o] = acc + float(W[b2_off + o]);
        }
    }
    simdgroup_barrier(mem_flags::mem_none);

    if (simd_lane == 0u) {
        org_meta[s * ORG_META_STRIDE + 11] = 1u;
        device float* os = org_state + s * ORG_STATE_STRIDE;
        float h_next[8];
        if (flag_on(p, 13u)) {
            float g_h = sigmoid_f(out_row[45] - pf(p, P_EPI_GATE_BIAS));
            float keep = 1.0f - g_h;
            for (int k = 0; k < 8; ++k) {
                h_next[k] = clamp(keep * os[24 + k] + g_h * tanh(out_row[37 + k]), -1.0f, 1.0f);
            }
        } else {
            for (int k = 0; k < 8; ++k) h_next[k] = 0.0f;
        }
        float a_base[8], a_next[8];
        for (int k = 0; k < 8; ++k) { os[48 + k] = h_next[k]; a_base[k] = os[8 + k]; }
        compute_expressed_affinity(a_base, W + pu(p, P_EREG_OFF), h_next, flag_on(p, 14u), pf(p, P_EPI_ALPHA), a_next);
        for (int k = 0; k < 8; ++k) os[56 + k] = a_next[k];
    }
}

// ---------------------------------------------------------------------------
// Phase 2c + 3: Two-Pass Demand/Grant Uptake (INV-04)
// ---------------------------------------------------------------------------
kernel void v4_scatter_demand(device const uint* queues [[buffer(0)]],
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

    float fl = pf(p, P_VALVE_FLOOR);
    float valve = fl + (1.0f - fl) * sigmoid_f(org_held_raw[s * V4_RAW_OUT_LEN + 34]);
    float local_r = max(0.0f, org_obs[s * ORG_OBS_STRIDE + V4_INPUT_LEN + 24] * inv_hx * inv_hy);
    float req = pf(p, P_UPTAKE_CAP) * pf(p, P_DT) * valve * (local_r / (local_r + pf(p, P_UPTAKE_HSAT)));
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

kernel void v4_uptake_debit(device const float* obs_field [[buffer(0)]],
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
    float e_next = next_field[gid];
    float avail = min(e_obs, e_next);
    if (avail <= 0.0f) { accum[ACC_RATIO * cells + gid] = 0u; return; }
    float debit = min(avail, dem);
    float after = max(0.0f, e_next - debit);
    float actual = max(0.0f, e_next - after);
    accum[ACC_RATIO * cells + gid] = as_type<uint>((dem > 0.0f) ? (actual / dem) : 0.0f);
    float keep = (e_next > 1e-30f) ? clamp(after / e_next, 0.0f, 1.0f) : 0.0f;
    next_field[gid] = after;
    for (int k = 0; k < 8; ++k) next_field[(PLANE_MOMENT0 + k) * cells + gid] *= keep;
}

// ---------------------------------------------------------------------------
// Phase 4: Ordered Single-Spend V4 Per-Organism Settlement (INV-05)
// ---------------------------------------------------------------------------
inline void dep_conserved_v4(device atomic_uint* accum, device const float* barrier,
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

kernel void v4_settle_active(device atomic_uint* queues [[buffer(0)]],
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
    float a_cur[8];
    for (int k = 0; k < 8; ++k) a_cur[k] = os[16 + k];
    device const float* raw = org_held_raw + s * V4_RAW_OUT_LEN;
    device const float* g = org_obs + s * ORG_OBS_STRIDE + V4_INPUT_LEN;

    float act_anchor = sigmoid_f(raw[3]);
    float act_tj = sigmoid_f(raw[35]);
    float act_imm = sigmoid_f(raw[36]);
    float act_lysis_gate = sigmoid_f(raw[21]);

    // 4a. Expressed 8D chemistry + symplectic waste + extracellular lytic digestion + protease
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

    float chem_tox_req = 0.0f;
    if (grant_e > 0.0f) {
        float inv_u = 1.0f / grant_e;
        float z_nsq = 0.0f, align = 0.0f;
        for (int k = 0; k < 8; ++k) {
            float zk = clamp(grant_m[k] * inv_u, -1.0f, 1.0f);
            z_nsq += zk * zk; align += a_cur[k] * zk;
        }
        float z_norm = min(1.0f, sqrt(z_nsq));
        float cos_a = (z_norm > 1e-6f) ? clamp(align / z_norm, -1.0f, 1.0f) : 0.0f;
        float emax = clamp(pf(p, P_MAX_EFF), 0.0f, 1.0f);
        float eff_neut, pol_eff;
        if (flag_on(p, 12u)) {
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
            float wdir[8] = {-a_cur[1], a_cur[0], -a_cur[3], a_cur[2], -a_cur[5], a_cur[4], -a_cur[7], a_cur[6]};
            dep_conserved_v4(accum, barrier, gx, gy, inv_hx, inv_hy, cells, ox, oy, unconv * pf(p, P_SYMP_WASTE), wdir);
        }
        budget += gain;
        float tox_m = max(0.0f, -align);
        if (pf(p, P_TOX_SENS) > 0.0f && tox_m > 0.0f) {
            chem_tox_req = pf(p, P_TOX_SENS) * grant_e * tox_m * (1.0f - 0.40f * act_imm);
        }
    }

    float prot_dmg_req = 0.0f;
    if (flag_on(p, 11u) && pf(p, P_PROT_DMG_RATE) > 0.0f && g[23] > 0.0f) {
        prot_dmg_req = pf(p, P_PROT_DMG_RATE) * g[23] * (1.0f - 0.90f * act_imm) * dt;
    }
    float total_lytic_req = chem_tox_req + prot_dmg_req;
    if (total_lytic_req > 0.0f && budget > 0.0f) {
        float paid = min(budget, total_lytic_req);
        budget = max(0.0f, budget - paid);
        float rel_f = pf(p, P_LYTIC_REL_FRAC);
        if (paid > 0.0f && rel_f > 0.0f) {
            float rel_e = paid * rel_f;
            float pur = clamp(pf(p, P_LYTIC_REL_PUR), 0.0f, 1.0f);
            float rdir[8];
            for (int k = 0; k < 8; ++k) rdir[k] = a_cur[k] * pur;
            dep_conserved_v4(accum, barrier, gx, gy, inv_hx, inv_hy, cells, ox, oy, rel_e, rdir);
            atomic_add_f32(&queues[Q_LYT_TICK], rel_e);
        }
    }

    // 4b. Maintenance (basal * senescence * quadratic immunity armor, sensor, controller, remodeling)
    ulong cur_tick = pu64(p, P_TICK_LO);
    if (budget > 0.0f) {
        ulong bt = ulong(org_meta[s * ORG_META_STRIDE + 6]) | (ulong(org_meta[s * ORG_META_STRIDE + 7]) << 32ul);
        float age_s = float(cur_tick >= bt ? (cur_tick - bt) : 0ul) * dt;
        float sen = 1.0f;
        if (pf(p, P_SEN_SCALE) > 0.0f) {
            float r = age_s / pf(p, P_SEN_SCALE);
            sen = min(pf(p, P_SEN_MAX_MULT), 1.0f + r * r);
        }
        float imm_mult = 1.0f + pf(p, P_IMM_MAINT_COST) * act_imm * act_imm;
        float maint = pf(p, P_BASAL_COST) * dt * sen * imm_mult + pf(p, P_SENSOR_COST) * dt;
        if (org_meta[s * ORG_META_STRIDE + 12] != 0u) {
            maint += float(pu(p, P_TOTAL_PARAMS)) * pf(p, P_NEURAL_COST);
        }
        budget = max(0.0f, budget - maint);
    }

    // Epigenetic remodeling (Flow::Remodeling)
    float committed_aff[8];
    for (int k = 0; k < 8; ++k) committed_aff[k] = a_cur[k];
    if (budget > 0.0f) {
        float target_aff[8];
        float da_sq = 0.0f;
        for (int k = 0; k < 8; ++k) {
            target_aff[k] = os[56 + k];
            float d = target_aff[k] - a_cur[k];
            da_sq += d * d;
        }
        float rcost = pf(p, P_EPI_REM_COST);
        if (flag_on(p, 14u) && rcost > 0.0f && da_sq > 1e-12f) {
            float rem_req = rcost * da_sq;
            float paid = min(budget, rem_req);
            budget = max(0.0f, budget - paid);
            if (paid > 0.0f) atomic_add_f32(&queues[Q_REM_TICK], paid);
            if (paid >= rem_req * 0.999999f) {
                for (int k = 0; k < 8; ++k) committed_aff[k] = target_aff[k];
            } else if (rem_req > 0.0f) {
                float frac = clamp(paid / rem_req, 0.0f, 1.0f);
                float nsq = 0.0f;
                float bl[8];
                for (int k = 0; k < 8; ++k) { bl[k] = a_cur[k] + frac * (target_aff[k] - a_cur[k]); nsq += bl[k]*bl[k]; }
                if (nsq > 1e-12f) {
                    float inv = rsqrt(nsq);
                    for (int k = 0; k < 8; ++k) committed_aff[k] = bl[k] * inv;
                }
            }
        } else {
            for (int k = 0; k < 8; ++k) committed_aff[k] = target_aff[k];
        }
    }

    // 4c. Overdamped Stokesian mechanics + focal-adhesion anchoring + sterics + fluid
    float nx = ox, ny = oy, nvx = ovx, nvy = ovy, nth = oth;
    float morph_cmd[8];
    for (int k = 0; k < 8; ++k) morph_cmd[k] = tanh(raw[4 + k]);
    if (budget > 0.0f) {
        float cos_t = cos(oth), sin_t = sin(oth);
        float tp = tanh(raw[0]);
        float tl = tanh(raw[1]) * pf(p, P_LAT_THRUST);
        float tr = tanh(raw[2]);
        float tg = pf(p, P_THRUST_GAIN);
        float ax = tg * (tp * cos_t - tl * sin_t);
        float ay = tg * (tp * sin_t + tl * cos_t);
        if (pf(p, P_NUT_CHEMO) > 0.0f) {
            float qg = pf(p, P_NUT_CHEMO) * tanh(raw[46]);
            ax += qg * g[0]; ay += qg * g[1];
        }
        if (flag_on(p, 0u) && pf(p, P_MORPH_CHEMO) > 0.0f) {
            float mg = pf(p, P_MORPH_CHEMO) * tanh(raw[47]);
            for (int k = 0; k < 4; ++k) {
                float wk = mg * morph_cmd[k];
                ax += wk * g[2 + 2*k]; ay += wk * g[2 + 2*k + 1];
            }
        }
        float amag2 = ax * ax + ay * ay, ma = pf(p, P_MAX_ACCEL);
        if (amag2 > ma * ma && amag2 > 0.0f) { float sc = ma * rsqrt(amag2); ax *= sc; ay *= sc; }

        uint smode = pu(p, P_STERIC_MODE);
        float apx = 0.0f, apy = 0.0f;
        if (smode == 1u || smode == 3u) { apx = -pf(p, P_ST_GAIN) * g[18]; apy = -pf(p, P_ST_GAIN) * g[19]; }
        else if (smode == 2u) { apx = os[44]; apy = os[45]; }
        float agx = flag_on(p, 3u) ? pf(p, P_GRAV_X) : 0.0f;
        float agy = flag_on(p, 3u) ? pf(p, P_GRAV_Y) : 0.0f;
        float ufx = flag_on(p, 4u) ? g[20] : 0.0f;
        float ufy = flag_on(p, 4u) ? g[21] : 0.0f;

        float gamma_eff = pf(p, P_BASE_DRAG);
        if (flag_on(p, 8u)) gamma_eff *= (1.0f + pf(p, P_ANCHOR_GAIN) * act_anchor * act_anchor);
        float d_dec = (gamma_eff > 0.0f) ? exp(-gamma_eff * dt) : 1.0f;
        float f_coef = (gamma_eff > 1e-6f) ? (expm1_neg_f(gamma_eff * dt) / gamma_eff) : dt;

        float vrx = d_dec * (ovx - ufx) + f_coef * (ax + apx + agx);
        float vry = d_dec * (ovy - ufy) + f_coef * (ay + apy + agy);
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
        nth = rem_euclid_f(oth + dt * (tr * pf(p, P_TURN_LIMIT) + vl), V4_TAUF);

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

    // 4d. Bidirectional paid morphogen secretion + enzymatic clearing + protease nozzle
    float sig_paid = 0.0f;
    if (budget > 0.0f && flag_on(p, 0u)) {
        float max_m = pf(p, P_MORPH_MAX_RATE) * dt;
        float max_c = pf(p, P_MORPH_CLR_RATE) * dt;
        bool bidir = flag_on(p, 1u);
        BilinStencil st = make_stencil(nx, ny, gx, gy, inv_hx, inv_hy);
        int cidx[4]; float cw[4];
        cic_weights(st, barrier, cidx, cw);
        for (int k = 0; k < 8 && budget > 0.0f; ++k) {
            float cmd = morph_cmd[k];
            if (cmd > 0.02f && max_m > 0.0f) {
                float m_req = cmd * max_m;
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
            } else if (cmd < -0.02f && bidir && max_c > 0.0f) {
                float e_req = (-cmd) * max_c;
                float c_req = e_req * pf(p, P_MORPH_CLR_COST);
                float e_act = e_req;
                if (c_req > 0.0f) {
                    float paid = min(budget, c_req);
                    budget = max(0.0f, budget - paid);
                    if (paid <= 0.0f) continue;
                    sig_paid += paid;
                    e_act = e_req * (paid / c_req);
                }
                for (int i = 0; i < 4; ++i) {
                    if (cw[i] > 0.0f) atomic_add_f32(&accum[(ACC_CLR_S0 + k) * cells + cidx[i]], e_act * cw[i]);
                }
            }
        }
    }

    if (budget > 0.0f && flag_on(p, 11u) && act_lysis_gate > 0.5f && pf(p, P_PROT_MAX_RATE) > 0.0f) {
        float strength = (act_lysis_gate - 0.5f) * 2.0f;
        float m_req = strength * pf(p, P_PROT_MAX_RATE) * dt;
        float c_req = m_req * pf(p, P_PROT_SEC_COST);
        float m_act = m_req;
        bool ok = true;
        if (c_req > 0.0f) {
            float paid = min(budget, c_req);
            budget = max(0.0f, budget - paid);
            if (paid <= 0.0f) ok = false;
            else { sig_paid += paid; m_act = m_req * (paid / c_req); }
        }
        if (ok && m_act > 0.0f) {
            float jx = rem_euclid_f(nx + 1.2f * cos(nth), ww);
            float jy = rem_euclid_f(ny + 1.2f * sin(nth), wh);
            float lx = nx, ly = ny;
            if (barrier[cell_of_pos(jx, jy, gx, gy, inv_hx, inv_hy)] <= 0.5f) { lx = jx; ly = jy; }
            BilinStencil st = make_stencil(lx, ly, gx, gy, inv_hx, inv_hy);
            int cidx[4]; float cw[4];
            cic_weights(st, barrier, cidx, cw);
            for (int i = 0; i < 4; ++i) {
                if (cw[i] > 0.0f) atomic_add_f32(&accum[ACC_DEP_PROT * cells + cidx[i]], m_act * cw[i]);
            }
        }
    }
    if (sig_paid > 0.0f) atomic_add_f32(&queues[Q_SIG_TICK], sig_paid);

    // 4e. Conserved emission + neural-directed lytic chemical emission at post-motion pos
    float emit_gate = sigmoid_f(raw[12]);
    if (budget > 0.0f && emit_gate > pf(p, P_EMIT_GATE)) {
        float edir[8]; float nsq = 0.0f;
        for (int k = 0; k < 8; ++k) { edir[k] = raw[13 + k]; nsq += edir[k] * edir[k]; }
        float norm = sqrt(nsq);
        if (norm > pf(p, P_EMIT_ZERO_DIR)) {
            float inv = 1.0f / norm;
            for (int k = 0; k < 8; ++k) edir[k] *= inv;
            float frac = clamp(expm1_neg_f(pf(p, P_EMIT_MAX_RATE) * emit_gate * dt), 0.0f, 1.0f);
            float paid = min(budget, budget * frac);
            budget = max(0.0f, budget - paid);
            if (paid > 0.0f) dep_conserved_v4(accum, barrier, gx, gy, inv_hx, inv_hy, cells, nx, ny, paid * pf(p, P_EMIT_EFF), edir);
        }
    }
    if (budget > 0.0f && flag_on(p, 10u) && act_lysis_gate > 0.5f && pf(p, P_LYSIS_RATE) > 0.0f) {
        float strength = (act_lysis_gate - 0.5f) * 2.0f;
        float frac = clamp(expm1_neg_f(pf(p, P_LYSIS_RATE) * strength * dt), 0.0f, 1.0f);
        float paid = min(budget, budget * frac);
        budget = max(0.0f, budget - paid);
        if (paid > 0.0f) {
            uint lmode = pu(p, P_LYSIS_MODE);
            float ldir[8];
            float lx = nx, ly = ny;
            float jx = rem_euclid_f(nx + 1.4f * cos(nth), ww);
            float jy = rem_euclid_f(ny + 1.4f * sin(nth), wh);
            bool jet_ok = barrier[cell_of_pos(jx, jy, gx, gy, inv_hx, inv_hy)] <= 0.5f;
            if (lmode == 0u) {
                if (jet_ok) { lx = jx; ly = jy; }
                float nsq = 0.0f;
                for (int k = 0; k < 8; ++k) { ldir[k] = raw[22 + k]; nsq += ldir[k]*ldir[k]; }
                float nm = sqrt(nsq);
                if (nm > pf(p, P_EMIT_ZERO_DIR)) {
                    float inv = 1.0f / nm;
                    for (int k = 0; k < 8; ++k) ldir[k] *= inv;
                } else {
                    ldir[0] = -committed_aff[1]; ldir[1] = committed_aff[0]; ldir[2] = -committed_aff[3]; ldir[3] = committed_aff[2];
                    ldir[4] = -committed_aff[5]; ldir[5] = committed_aff[4]; ldir[6] = -committed_aff[7]; ldir[7] = committed_aff[6];
                }
            } else if (lmode == 2u) {
                if (jet_ok) { lx = jx; ly = jy; }
                for (int k = 0; k < 8; ++k) ldir[k] = committed_aff[k];
            } else {
                ldir[0] = -committed_aff[1]; ldir[1] = committed_aff[0]; ldir[2] = -committed_aff[3]; ldir[3] = committed_aff[2];
                ldir[4] = -committed_aff[5]; ldir[5] = committed_aff[4]; ldir[6] = -committed_aff[7]; ldir[7] = committed_aff[6];
            }
            dep_conserved_v4(accum, barrier, gx, gy, inv_hx, inv_hy, cells, lx, ly, paid * pf(p, P_LYSIS_EFF), ldir);
        }
    }

    // 4f. Reproduction transaction (oriented budding + asymmetric epigenetic kick + clonal fidelity)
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

                            ulong base_id = ulong(atomic_load_explicit(&queues[Q_NEXT_ID_LO], memory_order_relaxed))
                                          | (ulong(atomic_load_explicit(&queues[Q_NEXT_ID_HI], memory_order_relaxed)) << 32ul);
                            ulong cid = base_id + ulong(q_idx);
                            float bud_ang = flag_on(p, 15u)
                                ? (nth + V4_PIF * tanh(raw[32]))
                                : (half_open_f(bb.w1) * V4_TAUF);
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
                            br[14] = as_type<uint>(rem_euclid_f(bud_ang, V4_TAUF));
                            br[15] = as_type<uint>(actual_ce);

                            float kick = flag_on(p, 13u) ? (sigmoid_f(raw[33]) * pf(p, P_ASYM_KICK)) : 0.0f;
                            for (int k = 0; k < 8; ++k) {
                                float hk = flag_on(p, 13u) ? os[48 + k] : 0.0f;
                                if (kick > 0.0f) hk = clamp(hk + kick * os[32 + k], -1.0f, 1.0f);
                                br[16 + k] = as_type<uint>(hk);
                            }
                            br[24] = as_type<uint>(act_anchor);
                            br[25] = as_type<uint>(act_imm);
                            br[26] = as_type<uint>(act_tj);
                            br[27] = 0u;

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
    if (budget <= pf(p, P_TINY_E)) {
        org_meta[s * ORG_META_STRIDE + 0] = 0u;
        uint dq = atomic_fetch_add_explicit(&queues[Q_DEAD], 1u, memory_order_relaxed);
        if (dq < cap) atomic_store_explicit(&queues[QUEUE_HDR + 3u * cap + dq], s, memory_order_relaxed);
        atomic_fetch_add_explicit(&queues[Q_DEATHS_TOTAL], 1u, memory_order_relaxed);
    } else {
        os[0] = nx; os[1] = ny; os[2] = nvx; os[3] = nvy;
        os[4] = nth; os[5] = budget; os[6] = (budget - e0) / dt;
        for (int k = 0; k < 8; ++k) {
            os[16 + k] = committed_aff[k];
            os[24 + k] = os[48 + k];
        }
        os[40] = act_anchor;
        os[41] = act_imm;
        os[42] = act_tj;
    }
}

// ---------------------------------------------------------------------------
// Phase 4h + 5: Deposits, Bidirectional Enzymatic Clearing, Cone, Births, Reclaim
// ---------------------------------------------------------------------------
kernel void v4_apply_deposits_cone(device const uint* accum [[buffer(0)]],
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
        next_field[PLANE_PROTEASE * cells + gid] = 0.0f;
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

    // Morphogen deposits + order-independent two-pass enzymatic clearing s_k *= exp(-rate)
    bool bidir = flag_on(p, 0u) && flag_on(p, 1u);
    for (int k = 0; k < 8; ++k) {
        float sk = max(0.0f, next_field[(PLANE_MORPH0 + k) * cells + gid] + as_type<float>(accum[(ACC_DEP_S0 + k) * cells + gid]));
        if (bidir) {
            float clr = max(0.0f, as_type<float>(accum[(ACC_CLR_S0 + k) * cells + gid]));
            if (clr > 0.0f) sk *= exp(-clr);
        }
        next_field[(PLANE_MORPH0 + k) * cells + gid] = sk;
    }

    if (flag_on(p, 11u)) {
        next_field[PLANE_PROTEASE * cells + gid] =
            max(0.0f, next_field[PLANE_PROTEASE * cells + gid] + as_type<float>(accum[ACC_DEP_PROT * cells + gid]));
    } else {
        next_field[PLANE_PROTEASE * cells + gid] = 0.0f;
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

kernel void v4_apply_births(device const uint* queues [[buffer(0)]],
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
    uint H1 = pu(p, P_H1), H2 = pu(p, P_H2);
    uint b0_off = pu(p, P_B0_OFF), w1_off = pu(p, P_W1_OFF), b1_off = pu(p, P_B1_OFF);
    uint w2_off = pu(p, P_W2_OFF), b2_off = pu(p, P_B2_OFF), ereg_off = pu(p, P_EREG_OFF);
    uint variant = pu(p, P_VARIANT);

    device half* dst_w = reinterpret_cast<device half*>(weights_u32 + ulong(cs) * ulong(P >> 1));
    device const half* src_w = reinterpret_cast<device const half*>(weights_u32 + ulong(ps) * ulong(P >> 1));

    if (variant == 3u) {
        // FreshOffspring: founder_v4_genome parallel across all 32 lanes
        float sw0 = rsqrt(128.0f), sw1 = rsqrt(float(H1)), sw2 = rsqrt(float(H2)), ser = 0.25f * rsqrt(8.0f);
        for (uint base = simd_lane * 4u; base < P; base += 128u) {
            Philox4 b = philox4x64_10(seed, STREAM_FOUNDERS, child_id, 0ul, make_lane(2ul, 0ul), ulong(base >> 2));
            float2 n01 = box_muller_f(b.w0, b.w1);
            float2 n23 = box_muller_f(b.w2, b.w3);
            float ns[4] = {n01.x, n01.y, n23.x, n23.y};
            for (uint j = 0; j < 4u; ++j) {
                uint idx = base + j;
                if (idx >= P) break;
                float sc = (idx < b0_off) ? sw0 : ((idx < w1_off) ? 0.22f
                         : ((idx < b1_off) ? sw1 : ((idx < w2_off) ? 0.20f
                         : ((idx < b2_off) ? sw2 : ((idx < ereg_off) ? 0.15f : ser)))));
                dst_w[idx] = clamp_h16(ns[j] * sc);
            }
        }
    } else {
        // Coalesced parallel copy of parent's F16 weight bank
        uint words = P >> 1;
        device uint* dw32 = weights_u32 + ulong(cs) * ulong(words);
        device const uint* sw32 = weights_u32 + ulong(ps) * ulong(words);
        for (uint wi = simd_lane; wi < words; wi += 32u) dw32[wi] = sw32[wi];
    }
    simdgroup_barrier(mem_flags::mem_device);

    if (simd_lane == 0u) {
        device float* cos_s = org_state + cs * ORG_STATE_STRIDE;
        device const float* pos_s = org_state + ps * ORG_STATE_STRIDE;

        // Copy baseline affinity & epi_kick from parent initially
        float a_base[8], epi_k[8];
        for (int k = 0; k < 8; ++k) { a_base[k] = pos_s[8 + k]; epi_k[k] = pos_s[32 + k]; }

        if (variant == 3u) {
            float nsq = 0.0f;
            for (int pp = 0; pp < 4; ++pp) {
                Philox4 b = philox4x64_10(seed, STREAM_FOUNDERS, child_id, 0ul, make_lane(5ul, 0ul), ulong(pp));
                float2 z = box_muller_f(b.w0, b.w1);
                a_base[2*pp] = z.x; a_base[2*pp + 1] = z.y;
                nsq += z.x*z.x + z.y*z.y;
            }
            float inv = (nsq > 1e-12f) ? rsqrt(nsq) : 0.0f;
            for (int k = 0; k < 8; ++k) a_base[k] = (inv > 0.0f) ? (a_base[k] * inv) : (k == 0 ? 1.0f : 0.0f);

            float esq = 0.0f;
            for (int pp = 0; pp < 4; ++pp) {
                Philox4 b = philox4x64_10(seed, STREAM_FOUNDERS, child_id, 0ul, make_lane(8ul, 0ul), ulong(pp));
                float2 z = box_muller_f(b.w0, b.w1);
                epi_k[2*pp] = z.x; epi_k[2*pp + 1] = z.y;
                esq += z.x*z.x + z.y*z.y;
            }
            float einv = (esq > 1e-12f) ? rsqrt(esq) : 0.0f;
            for (int k = 0; k < 8; ++k) epi_k[k] = (einv > 0.0f) ? (epi_k[k] * einv) : (k == 0 ? 1.0f : 0.0f);
        } else {
            // Exact clonal fidelity gating + draw-identical mutate_v4_genome
            float p_gen = clamp(pf(p, P_GENOME_MUT_P), 0.0f, 1.0f);
            float p_chem = clamp(pf(p, P_CHEM_MUT_P), 0.0f, 1.0f);
            bool do_gen = false, do_chem = false, do_epi = false;
            if (p_gen >= 1.0f && p_chem >= 1.0f) {
                do_gen = true; do_chem = true; do_epi = true;
            } else if (p_gen > 0.0f || p_chem > 0.0f) {
                Philox4 cg = philox4x64_10(seed, STREAM_MUTATION, parent_id, cur_tick, make_lane(10ul, 0ul), 0ul);
                do_gen  = (p_gen >= 1.0f)  || (p_gen > 0.0f  && half_open_f(cg.w0) < p_gen);
                do_chem = (p_chem >= 1.0f) || (p_chem > 0.0f && half_open_f(cg.w1) < p_chem);
                do_epi  = (p_gen >= 1.0f)  || (p_gen > 0.0f  && half_open_f(cg.w2) < p_gen);
            }

            if (do_gen || do_chem || do_epi) {
                ulong draw_c = 0ul;
                ulong lane_w = make_lane(2ul, 0ul);
                if (variant != 2u && do_gen) {
                    // 1. Sparse point weight mutations
                    float mwp = pf(p, P_MUT_W_PROB), mws = pf(p, P_MUT_W_STD);
                    if (mwp > 0.0f && mws > 0.0f) {
                        uint exp_cnt = uint(clamp(rint(mwp * float(P)), 1.0f, 64.0f));
                        for (uint m = 0; m < exp_cnt; ++m) {
                            Philox4 b = philox4x64_10(seed, STREAM_MUTATION, parent_id, cur_tick, lane_w, draw_c++);
                            uint tgt = uint(b.w0 % ulong(P));
                            float z = box_muller_f(b.w1, b.w2).x;
                            dst_w[tgt] = clamp_h16(float(dst_w[tgt]) + z * mws);
                        }
                    }
                    // 2. Correlated L1 or L2 neuron mutation
                    float cstd = pf(p, P_CORR_STD);
                    Philox4 gb = philox4x64_10(seed, STREAM_MUTATION, parent_id, cur_tick, lane_w, draw_c++);
                    if (cstd > 0.0f && half_open_f(gb.w0) < pf(p, P_CORR_NEURON_P)) {
                        if ((gb.w2 & 1ul) == 0ul) {
                            uint j = uint(gb.w1 % ulong(H1));
                            float sin_s = cstd * rsqrt(128.0f) * 2.5f;
                            float sout_s = cstd * rsqrt(float(H1)) * 2.0f;
                            for (uint i = 0; i < 128u; i += 4u) {
                                Philox4 b = philox4x64_10(seed, STREAM_MUTATION, parent_id, cur_tick, lane_w, draw_c++);
                                float2 n01 = box_muller_f(b.w0, b.w1), n23 = box_muller_f(b.w2, b.w3);
                                dst_w[j*128u + i + 0u] = clamp_h16(float(dst_w[j*128u + i + 0u]) + n01.x * sin_s);
                                dst_w[j*128u + i + 1u] = clamp_h16(float(dst_w[j*128u + i + 1u]) + n01.y * sin_s);
                                dst_w[j*128u + i + 2u] = clamp_h16(float(dst_w[j*128u + i + 2u]) + n23.x * sin_s);
                                dst_w[j*128u + i + 3u] = clamp_h16(float(dst_w[j*128u + i + 3u]) + n23.y * sin_s);
                            }
                            Philox4 bb = philox4x64_10(seed, STREAM_MUTATION, parent_id, cur_tick, lane_w, draw_c++);
                            dst_w[b0_off + j] = clamp_h16(float(dst_w[b0_off + j]) + box_muller_f(bb.w0, bb.w1).x * cstd);
                            for (uint k = 0; k < H2; k += 4u) {
                                Philox4 b = philox4x64_10(seed, STREAM_MUTATION, parent_id, cur_tick, lane_w, draw_c++);
                                float2 n01 = box_muller_f(b.w0, b.w1), n23 = box_muller_f(b.w2, b.w3);
                                float ns[4] = {n01.x, n01.y, n23.x, n23.y};
                                for (uint d = 0; d < 4u && k + d < H2; ++d) {
                                    uint slot = w1_off + (k + d) * H1 + j;
                                    dst_w[slot] = clamp_h16(float(dst_w[slot]) + ns[d] * sout_s);
                                }
                            }
                        } else {
                            uint k = uint(gb.w1 % ulong(H2));
                            float sin_s = cstd * rsqrt(float(H1)) * 2.2f;
                            float sout_s = cstd * rsqrt(float(H2)) * 2.0f;
                            for (uint j = 0; j < H1; j += 4u) {
                                Philox4 b = philox4x64_10(seed, STREAM_MUTATION, parent_id, cur_tick, lane_w, draw_c++);
                                float2 n01 = box_muller_f(b.w0, b.w1), n23 = box_muller_f(b.w2, b.w3);
                                float ns[4] = {n01.x, n01.y, n23.x, n23.y};
                                for (uint d = 0; d < 4u && j + d < H1; ++d) {
                                    uint slot = w1_off + k * H1 + j + d;
                                    dst_w[slot] = clamp_h16(float(dst_w[slot]) + ns[d] * sin_s);
                                }
                            }
                            Philox4 bb = philox4x64_10(seed, STREAM_MUTATION, parent_id, cur_tick, lane_w, draw_c++);
                            dst_w[b1_off + k] = clamp_h16(float(dst_w[b1_off + k]) + box_muller_f(bb.w0, bb.w1).x * cstd);
                            for (uint o = 0; o < 48u; o += 4u) {
                                Philox4 b = philox4x64_10(seed, STREAM_MUTATION, parent_id, cur_tick, lane_w, draw_c++);
                                float2 n01 = box_muller_f(b.w0, b.w1), n23 = box_muller_f(b.w2, b.w3);
                                float ns[4] = {n01.x, n01.y, n23.x, n23.y};
                                for (uint d = 0; d < 4u; ++d) {
                                    uint slot = w2_off + (o + d) * H2 + k;
                                    dst_w[slot] = clamp_h16(float(dst_w[slot]) + ns[d] * sout_s);
                                }
                            }
                        }
                    }
                    // 3. Correlated 4-input sensory motif mutation
                    Philox4 chb = philox4x64_10(seed, STREAM_MUTATION, parent_id, cur_tick, lane_w, draw_c++);
                    if (cstd > 0.0f && half_open_f(chb.w0) < pf(p, P_CORR_CHAN_P)) {
                        uint base_in = uint(chb.w1 % 32ul) * 4u;
                        uint jp = uint(chb.w2 % ulong(H1));
                        Philox4 bg = philox4x64_10(seed, STREAM_MUTATION, parent_id, cur_tick, lane_w, draw_c++);
                        float2 n01 = box_muller_f(bg.w0, bg.w1), n23 = box_muller_f(bg.w2, bg.w3);
                        float ns[4] = {n01.x, n01.y, n23.x, n23.y};
                        for (uint d = 0; d < 4u; ++d) {
                            uint slot = jp * 128u + base_in + d;
                            dst_w[slot] = clamp_h16(float(dst_w[slot]) + ns[d] * cstd);
                        }
                    }
                    // 4. Correlated E_reg row mutation
                    Philox4 erb = philox4x64_10(seed, STREAM_MUTATION, parent_id, cur_tick, lane_w, draw_c++);
                    if (cstd > 0.0f && half_open_f(erb.w0) < pf(p, P_EREG_MUT_P)) {
                        uint cp = uint(erb.w1 % 8ul);
                        float ser = cstd * rsqrt(8.0f);
                        for (uint pp = 0; pp < 4u; ++pp) {
                            Philox4 b = philox4x64_10(seed, STREAM_MUTATION, parent_id, cur_tick, lane_w, draw_c++);
                            float2 n01 = box_muller_f(b.w0, b.w1);
                            uint s0 = ereg_off + cp * 8u + 2u * pp;
                            dst_w[s0]      = clamp_h16(float(dst_w[s0])      + n01.x * ser);
                            dst_w[s0 + 1u] = clamp_h16(float(dst_w[s0 + 1u]) + n01.y * ser);
                        }
                    }
                }
                // 5. Mutate 8D baseline chemical affinity
                if (do_chem && pf(p, P_CHEM_MUT_STD) > 0.0f) {
                    float csd = pf(p, P_CHEM_MUT_STD), nsq = 0.0f;
                    for (int pp = 0; pp < 4; ++pp) {
                        Philox4 b = philox4x64_10(seed, STREAM_MUTATION, parent_id, cur_tick, lane_w, draw_c++);
                        float2 z = box_muller_f(b.w0, b.w1);
                        a_base[2*pp]     += z.x * csd;
                        a_base[2*pp + 1] += z.y * csd;
                        nsq += a_base[2*pp]*a_base[2*pp] + a_base[2*pp+1]*a_base[2*pp+1];
                    }
                    float inv = (nsq > 1e-12f) ? rsqrt(nsq) : 0.0f;
                    for (int k = 0; k < 8; ++k) a_base[k] = (inv > 0.0f) ? (a_base[k] * inv) : (k == 0 ? 1.0f : 0.0f);
                }
                // 6. Mutate 8D epigenetic division kick direction
                if (do_epi && pf(p, P_EPI_MUT_STD) > 0.0f) {
                    float esd = pf(p, P_EPI_MUT_STD), esq = 0.0f;
                    for (int pp = 0; pp < 4; ++pp) {
                        Philox4 b = philox4x64_10(seed, STREAM_MUTATION, parent_id, cur_tick, lane_w, draw_c++);
                        float2 z = box_muller_f(b.w0, b.w1);
                        epi_k[2*pp]     += z.x * esd;
                        epi_k[2*pp + 1] += z.y * esd;
                        esq += epi_k[2*pp]*epi_k[2*pp] + epi_k[2*pp+1]*epi_k[2*pp+1];
                    }
                    float einv = (esq > 1e-12f) ? rsqrt(esq) : 0.0f;
                    for (int k = 0; k < 8; ++k) epi_k[k] = (einv > 0.0f) ? (epi_k[k] * einv) : (k == 0 ? 1.0f : 0.0f);
                }
            }
        }

        // Write child metadata, state, expressed affinity, and activate slot!
        ulong nt = pu64(p, P_NTICK_LO);
        ulong cd = nt + pu64(p, P_CD_TICKS_LO);
        device uint* cm = org_meta + cs * ORG_META_STRIDE;
        cm[1] = br[4]; cm[2] = br[5]; cm[3] = br[6]; cm[4] = br[7]; cm[5] = br[8];
        cm[6] = uint(nt & 0xfffffffful); cm[7] = uint(nt >> 32ul);
        cm[8] = uint(cd & 0xfffffffful); cm[9] = uint(cd >> 32ul);
        cm[10] = br[9]; cm[11] = 0u; cm[12] = 0u;

        cos_s[0] = as_type<float>(br[10]); cos_s[1] = as_type<float>(br[11]);
        cos_s[2] = as_type<float>(br[12]); cos_s[3] = as_type<float>(br[13]);
        cos_s[4] = as_type<float>(br[14]); cos_s[5] = as_type<float>(br[15]);
        cos_s[6] = 0.0f; cos_s[7] = 0.0f;
        for (int k = 0; k < V4_RAW_OUT_LEN; ++k) org_held_raw[cs * V4_RAW_OUT_LEN + k] = 0.0f;
        float ch[8], c_aff[8];
        for (int k = 0; k < 8; ++k) {
            cos_s[8 + k] = a_base[k];
            ch[k] = as_type<float>(br[16 + k]);
            cos_s[24 + k] = ch[k];
            cos_s[32 + k] = epi_k[k];
        }
        compute_expressed_affinity(a_base, dst_w + ereg_off, ch, flag_on(p, 14u), pf(p, P_EPI_ALPHA), c_aff);
        for (int k = 0; k < 8; ++k) {
            cos_s[16 + k] = c_aff[k];
            cos_s[48 + k] = ch[k];
            cos_s[56 + k] = c_aff[k];
        }
        cos_s[40] = as_type<float>(br[24]);
        cos_s[41] = as_type<float>(br[25]);
        cos_s[42] = as_type<float>(br[26]);
        cos_s[43] = 0.0f;
        cos_s[44] = 0.0f; cos_s[45] = 0.0f;
        cm[0] = 1u;
    }
}

kernel void v4_reclaim_dead(device uint* queues [[buffer(0)]],
                            device const uint* p [[buffer(1)]],
                            uint gid [[thread_position_in_grid]]) {
    uint cap = pu(p, P_CAP);
    uint dc = min(queues[Q_DEAD], cap);
    uint base = queues[Q_FREE_TOP];
    if (gid < dc && base + gid < cap) {
        queues[QUEUE_HDR + 2u * cap + base + gid] = queues[QUEUE_HDR + 3u * cap + gid];
    }
}

inline void fold_micro_acc(device uint* queues, int tick_idx, int lo_idx, int hi_idx) {
    float v = as_type<float>(queues[tick_idx]);
    queues[tick_idx] = 0u;
    if (isfinite(v) && v > 0.0f) {
        float whole = floor(v);
        float frac = max(0.0f, v - whole);
        ulong add_m = ulong(whole) * 1000000ul + ulong(frac * 1000000.0f + 0.5f);
        ulong cur = ulong(queues[lo_idx]) | (ulong(queues[hi_idx]) << 32ul);
        ulong nxt = cur + add_m;
        queues[lo_idx] = uint(nxt & 0xfffffffful);
        queues[hi_idx] = uint(nxt >> 32ul);
    }
}

kernel void v4_finalize_free_top(device uint* queues [[buffer(0)]],
                                 device const uint* p [[buffer(1)]],
                                 uint gid [[thread_position_in_grid]]) {
    if (gid == 0u) {
        uint cap = pu(p, P_CAP);
        uint dc = min(queues[Q_DEAD], cap);
        queues[Q_FREE_TOP] = min(cap, queues[Q_FREE_TOP] + dc);

        uint bc = min(queues[Q_BIRTH], pu(p, P_MAX_BIRTHS));
        if (bc > 0u) {
            ulong cur_id = ulong(queues[Q_NEXT_ID_LO]) | (ulong(queues[Q_NEXT_ID_HI]) << 32ul);
            ulong next_id = cur_id + ulong(bc);
            queues[Q_NEXT_ID_LO] = uint(next_id & 0xfffffffful);
            queues[Q_NEXT_ID_HI] = uint(next_id >> 32ul);
        }

        fold_micro_acc(queues, Q_SIG_TICK, Q_SIG_LO, Q_SIG_HI);
        fold_micro_acc(queues, Q_REM_TICK, Q_REM_LO, Q_REM_HI);
        fold_micro_acc(queues, Q_LYT_TICK, Q_LYT_LO, Q_LYT_HI);
    }
}
