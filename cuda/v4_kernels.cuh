#pragma once
// FrankenLife Version 4 (`field-ecology-v4`) Ada Lovelace (`sm_89`) CUDA
// Physics, 128-Input SO(2) Geometric Retina, 2x Subgrid C^1 TSC Pure-Field
// Sterics (`INV-08`), GPU Hard-Core Spatial Hash, Bidirectional Enzymatic
// Clearing, Extracellular Lytic Digestion + Protease, Clonal Epigenetic GRN,
// and Warp-Fused `half2` 2-Layer Independent F16 Brain Kernels (`V4-07`).

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cmath>
#include <cstdint>

#include "v4_io.cuh"

static constexpr float V4_TAUF = 6.28318530717958647692f;
static constexpr float V4_PIF  = 3.14159265358979323846f;
static constexpr float V4_SQRT3_2 = 0.86602540378443864676f;

// Contiguous Phase-4 atomic deposit layout: 28 planes for single-shot Dual-4090 P2P all-reduce!
//   0: e, 1..9: m_0..7, 9..17: s_dep_0..7, 17..25: s_clr_0..7, 25: protease, 26: imp_x, 27: imp_y
static constexpr int V4_DEP_PLANES = 28;
static constexpr int DEP_E_OFF = 0;
static constexpr int DEP_M_OFF = 1;
static constexpr int DEP_S_OFF = 9;
static constexpr int DEP_CLR_OFF = 17;
static constexpr int DEP_PROT_OFF = 25;
static constexpr int DEP_IX_OFF = 26;
static constexpr int DEP_IY_OFF = 27;

static constexpr int V4_OBS_GRAD_STRIDE = 28; // [0..2]=gq, [2..18]=gm, [18..20]=gp, [20..22]=uv, [22]=vort, [23]=prot, [24]=local_e
static constexpr int V4_MLP_WARPS_PER_BLOCK = 4;

// ---------------------------------------------------------------------------
// Device-side math & Philox4x64-10 Semantic RNG (INV-11, matches Rust 1:1)
// ---------------------------------------------------------------------------
__device__ __forceinline__ float dev_rem_euclid_f(float x, float m) {
    float r = fmodf(x, m);
    return (r < 0.0f) ? (r + m) : r;
}

__device__ __forceinline__ int dev_mod_i(int x, int m) {
    int r = x % m;
    return (r < 0) ? (r + m) : r;
}

__device__ __forceinline__ float dev_sigmoid_f(float x) {
    if (x >= 0.0f) { float e = expf(-x); return 1.0f / (1.0f + e); }
    else           { float e = expf(x);  return e / (1.0f + e); }
}

__device__ __forceinline__ float dev_expm1_neg_f(float x) {
    if (x <= 0.0f) return 0.0f;
    return -expm1f(-x);
}

__device__ __forceinline__ float dev_weber_fechner_f(float val, float scale) {
    float lv = log1pf(fmaxf(0.0f, val) / scale);
    return lv / (1.0f + lv);
}

__device__ __forceinline__ __half dev_clamp_h16(float v) {
    if (!isfinite(v)) return __float2half(0.0f);
    return __float2half(fminf(16.0f, fmaxf(-16.0f, v)));
}

struct PhiloxBlockV4 { uint64_t w[4]; };

__device__ __forceinline__ PhiloxBlockV4 philox4x64_10_v4(
    uint64_t key0, uint64_t key1,
    uint64_t c0, uint64_t c1, uint64_t c2, uint64_t c3
) {
    c0 += 1ull;
    if (c0 == 0ull) { c1 += 1ull; if (c1 == 0ull) { c2 += 1ull; if (c2 == 0ull) c3 += 1ull; } }
    constexpr uint64_t M0 = 0xD2E7470EE14C6C93ull;
    constexpr uint64_t M1 = 0xCA5A826395121157ull;
    constexpr uint64_t W0 = 0x9E3779B97F4A7C15ull;
    constexpr uint64_t W1 = 0xBB67AE8584CAA73Bull;
    uint64_t k0 = key0, k1 = key1;
    #pragma unroll
    for (int r = 0; r < 10; ++r) {
        uint64_t hi0 = __umul64hi(M0, c0), lo0 = M0 * c0;
        uint64_t hi1 = __umul64hi(M1, c2), lo1 = M1 * c2;
        uint64_t nc0 = hi1 ^ c1 ^ k0;
        uint64_t nc1 = lo1;
        uint64_t nc2 = hi0 ^ c3 ^ k1;
        uint64_t nc3 = lo0;
        c0 = nc0; c1 = nc1; c2 = nc2; c3 = nc3;
        k0 += W0; k1 += W1;
    }
    PhiloxBlockV4 out;
    out.w[0] = c0; out.w[1] = c1; out.w[2] = c2; out.w[3] = c3;
    return out;
}

static constexpr uint64_t STREAM_FOUNDERS_V4 = 0x666f756e64657273ull;
static constexpr uint64_t STREAM_MUTATION_V4 = 0x6d75746174696f6eull;
static constexpr uint64_t STREAM_BIRTH_V4    = 0x6269727468696e67ull;

__device__ __forceinline__ uint64_t make_lane_v4(uint64_t kind, uint64_t idx = 0ull) {
    return (kind << 48) | (idx & 0x0000ffffffffffffull);
}

__device__ __forceinline__ float half_open_unit_f_v4(uint64_t w) {
    return float(w >> 40) * (1.0f / 16777216.0f);
}

__device__ __forceinline__ float open_unit_f_v4(uint64_t w) {
    return (float(w >> 40) + 0.5f) * (1.0f / 16777216.0f);
}

__device__ __forceinline__ void box_muller_pair_v4(uint64_t w0, uint64_t w1, float& z0, float& z1) {
    float r = sqrtf(-2.0f * logf(open_unit_f_v4(w0)));
    float ang = V4_TAUF * half_open_unit_f_v4(w1);
    sincosf(ang, &z1, &z0);
    z0 *= r; z1 *= r;
}

__device__ __forceinline__ uint32_t stable_phase_v4(uint64_t id, uint32_t interval) {
    if (interval <= 1u) return 0u;
    uint64_t x = id * 0x9E3779B97F4A7C15ull;
    x ^= (x >> 30);
    x *= 0xBF58476D1CE4E5B9ull;
    x ^= (x >> 27);
    return uint32_t(x % uint64_t(interval));
}

// ---------------------------------------------------------------------------
// Bilinear Stencil & 2x C^1 Quadratic B-Spline (TSC) Subgrid
// ---------------------------------------------------------------------------
struct BilinStencilV4 {
    int i00, i10, i01, i11;
    float w00, w10, w01, w11;
    float tx, ty;
    float inv_hx, inv_hy;
};

__device__ __forceinline__ BilinStencilV4 make_stencil_v4(
    float px, float py, int gx, int gy, float inv_hx, float inv_hy
) {
    float fx = px * inv_hx - 0.5f;
    float fy = py * inv_hy - 0.5f;
    float fxf = floorf(fx), fyf = floorf(fy);
    int ix0 = dev_mod_i(int(fxf), gx);
    int iy0 = dev_mod_i(int(fyf), gy);
    int ix1 = (ix0 + 1 < gx) ? (ix0 + 1) : 0;
    int iy1 = (iy0 + 1 < gy) ? (iy0 + 1) : 0;
    float tx = fx - fxf, ty = fy - fyf;
    BilinStencilV4 st;
    st.i00 = iy0 * gx + ix0; st.i10 = iy0 * gx + ix1;
    st.i01 = iy1 * gx + ix0; st.i11 = iy1 * gx + ix1;
    st.tx = tx; st.ty = ty;
    st.w00 = (1.0f - tx) * (1.0f - ty); st.w10 = tx * (1.0f - ty);
    st.w01 = (1.0f - tx) * ty;          st.w11 = tx * ty;
    st.inv_hx = inv_hx; st.inv_hy = inv_hy;
    return st;
}

__device__ __forceinline__ void sample_grad_v4(
    const float* __restrict__ plane, const BilinStencilV4& st,
    float& val, float& gx_v, float& gy_v
) {
    float v00 = plane[st.i00], v10 = plane[st.i10], v01 = plane[st.i01], v11 = plane[st.i11];
    val  = st.w00 * v00 + st.w10 * v10 + st.w01 * v01 + st.w11 * v11;
    gx_v = ((1.0f - st.ty) * (v10 - v00) + st.ty * (v11 - v01)) * st.inv_hx;
    gy_v = ((1.0f - st.tx) * (v01 - v00) + st.tx * (v11 - v10)) * st.inv_hy;
}

__device__ __forceinline__ float sample_val_v4(
    const float* __restrict__ plane, const BilinStencilV4& st
) {
    return st.w00 * plane[st.i00] + st.w10 * plane[st.i10]
         + st.w01 * plane[st.i01] + st.w11 * plane[st.i11];
}

__device__ __forceinline__ void cic_weights_v4(
    const BilinStencilV4& st, const float* __restrict__ barrier, int idx[4], float w[4]
) {
    idx[0] = st.i00; idx[1] = st.i10; idx[2] = st.i01; idx[3] = st.i11;
    float raw[4] = {st.w00, st.w10, st.w01, st.w11};
    float sum = 0.0f;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        if (barrier[idx[i]] <= 0.5f) { w[i] = raw[i]; sum += raw[i]; }
        else w[i] = 0.0f;
    }
    if (sum > 0.0f) {
        float inv = 1.0f / sum;
        #pragma unroll
        for (int i = 0; i < 4; ++i) w[i] *= inv;
    }
}

__device__ __forceinline__ int cell_of_pos_v4(float px, float py, int gx, int gy, float inv_hx, float inv_hy) {
    return dev_mod_i(int(floorf(py * inv_hy)), gy) * gx + dev_mod_i(int(floorf(px * inv_hx)), gx);
}

__device__ __forceinline__ void tsc_weights_derivs_v4(float d, float w[3], float dw[3]) {
    float a = 0.5f - d, b = 0.5f + d;
    w[0] = 0.5f * a * a; w[1] = 0.75f - d * d; w[2] = 0.5f * b * b;
    dw[0] = -a; dw[1] = -2.0f * d; dw[2] = b;
}

__device__ __forceinline__ void sample_subgrid_steric_grad_v4(
    const float* __restrict__ subgrid_density,
    const float* __restrict__ barrier,
    float px, float py, int gx, int gy,
    const V4SimConfig& cfg, float& out_gx, float& out_gy
) {
    float kappa = float(cfg.steric_kappa);
    if (kappa <= 0.0f) { out_gx = 0.0f; out_gy = 0.0f; return; }
    int sgx = gx * 2, sgy = gy * 2;
    float shx = 0.5f * float(cfg.hx), shy = 0.5f * float(cfg.hy);
    float fx = px / shx - 0.5f, fy = py / shy - 0.5f;
    int cx = int(rintf(fx)), cy = int(rintf(fy));
    float dx = fx - float(cx), dy = fy - float(cy);
    float wx[3], dwx[3], wy[3], dwy[3];
    tsc_weights_derivs_v4(dx, wx, dwx);
    tsc_weights_derivs_v4(dy, wy, dwy);

    float rho0 = float(cfg.steric_rest_rho), pmax = float(cfg.steric_max_p);
    int eos = cfg.steric_eos;
    float gpx = 0.0f, gpy = 0.0f;
    #pragma unroll
    for (int oy = -1; oy <= 1; ++oy) {
        int sy = dev_mod_i(cy + oy, sgy);
        int row = sy * sgx;
        int by = (sy >> 1) * gx;
        float wy_j = wy[oy + 1], dwy_j = dwy[oy + 1];
        #pragma unroll
        for (int ox = -1; ox <= 1; ++ox) {
            int sx = dev_mod_i(cx + ox, sgx);
            if (barrier[by + (sx >> 1)] > 0.5f) continue;
            float wx_i = wx[ox + 1], dwx_i = dwx[ox + 1];
            float rho_ext = fmaxf(0.0f, subgrid_density[row + sx] - wx_i * wy_j);
            float ex = fmaxf(0.0f, rho_ext - rho0);
            if (ex <= 1e-7f) continue;
            float raw = (eos == 1) ? (kappa * ex) : ((eos == 3) ? (kappa * ex * ex * ex) : (kappa * ex * ex));
            float pv = fminf(raw, pmax);
            gpx += pv * dwx_i * wy_j;
            gpy += pv * wx_i * dwy_j;
        }
    }
    out_gx = gpx / shx;
    out_gy = gpy / shy;
}

__device__ __forceinline__ void compute_expressed_affinity_v4(
    const float a_base[8], const __half* __restrict__ ereg,
    const float h[8], bool enabled, float alpha, float out_aff[8]
) {
    if (!enabled || alpha <= 0.0f) {
        #pragma unroll
        for (int c = 0; c < 8; ++c) out_aff[c] = a_base[c];
        return;
    }
    float nsq = 0.0f;
    #pragma unroll
    for (int c = 0; c < 8; ++c) {
        float d = 0.0f;
        int row = c * 8;
        #pragma unroll
        for (int j = 0; j < 8; ++j) d += __half2float(ereg[row + j]) * h[j];
        float vc = a_base[c] + alpha * d;
        out_aff[c] = vc;
        nsq += vc * vc;
    }
    if (nsq > 1e-12f && isfinite(nsq)) {
        float inv = rsqrtf(nsq);
        #pragma unroll
        for (int c = 0; c < 8; ++c) out_aff[c] *= inv;
    } else {
        #pragma unroll
        for (int c = 0; c < 8; ++c) out_aff[c] = a_base[c];
    }
}

// ---------------------------------------------------------------------------
// Birth Request & Per-Tick Telemetry Structures
// ---------------------------------------------------------------------------
struct BirthReqV4 {
    int32_t parent_slot;
    int32_t child_slot;
    uint64_t parent_id;
    uint64_t child_id;
    uint64_t lineage;
    uint32_t generation;
    uint64_t birth_tick;
    uint64_t cooldown_until;
    uint32_t phase;
    double px, py, vx, vy, heading, energy;
    float rec[V4_REC_LEN];
    float prev_anchor, prev_immunity, prev_tj;
};

struct TickStatsDevV4 {
    double ambient_injected;
    double signaling_flow;
    double remodeling_flow;
    double lytic_released;
    double field_energy;
    double org_energy;
    double vort_sq_sum;
    double morph_mass_sum;
    double protease_mass_sum;
    double epi_sum[V4_REC_LEN];
    double epi_sq[V4_REC_LEN];
    double epi_div_sum;
    double anchor_sum;
    double immunity_sum;
    double tj_sum;
    uint32_t live_count;
    uint32_t fluid_cells;
    uint32_t births;
    uint32_t deaths;
    uint32_t refused_births;
};

// ---------------------------------------------------------------------------
// Kernel 0: Utility & Compact Active List
// ---------------------------------------------------------------------------
__global__ void k_add_arrays_v4(float* __restrict__ dst, const float* __restrict__ src, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) dst[i] += src[i];
}

__global__ void k_build_active_list_v4(
    const uint8_t* __restrict__ alive,
    int32_t* __restrict__ active_slots,
    int32_t* __restrict__ d_active_count,
    int cap
) {
    int s = blockIdx.x * blockDim.x + threadIdx.x;
    bool is_live = (s < cap) && (alive[s] != 0);
    unsigned mask = __ballot_sync(0xffffffffu, is_live);
    if (mask == 0u) return;
    int lane = threadIdx.x & 31;
    int count = __popc(mask);
    int base = 0;
    if (lane == 0) base = atomicAdd(d_active_count, count);
    base = __shfl_sync(0xffffffffu, base, 0);
    if (is_live) {
        int offset = __popc(mask & ((1u << lane) - 1u));
        active_slots[base + offset] = s;
    }
}

// ---------------------------------------------------------------------------
// Kernel Group 1: 1x rho + rho_tj + 2x TSC Subgrid + Option B Hard-Core Hash
// ---------------------------------------------------------------------------
__global__ void k_scatter_densities_v4(
    const int32_t* __restrict__ active_slots, int n_active,
    const double* __restrict__ px_a, const double* __restrict__ py_a,
    const float* __restrict__ prev_tj_a,
    const float* __restrict__ barrier,
    float* __restrict__ rho_1x,
    float* __restrict__ rho_tj_1x,
    float* __restrict__ subgrid_density,
    int gx, int gy, V4SimConfig cfg
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n_active) return;
    int s = active_slots[i];
    float px = float(px_a[s]), py = float(py_a[s]);
    float hx = float(cfg.hx), hy = float(cfg.hy);
    float inv_hx = 1.0f / hx, inv_hy = 1.0f / hy;
    float tj_w = cfg.selective_tight_junctions ? fminf(1.0f, fmaxf(0.0f, prev_tj_a[s])) : 1.0f;

    BilinStencilV4 st = make_stencil_v4(px, py, gx, gy, inv_hx, inv_hy);
    int idx[4]; float w[4];
    cic_weights_v4(st, barrier, idx, w);
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        if (w[j] > 0.0f) {
            atomicAdd(&rho_1x[idx[j]], w[j]);
            if (tj_w > 0.0f) atomicAdd(&rho_tj_1x[idx[j]], w[j] * tj_w);
        }
    }

    if (cfg.steric_mode == 1) {
        int sgx = gx * 2, sgy = gy * 2;
        float shx = 0.5f * hx, shy = 0.5f * hy;
        float fx = px / shx - 0.5f, fy = py / shy - 0.5f;
        int cx = int(rintf(fx)), cy = int(rintf(fy));
        float dx = fx - float(cx), dy = fy - float(cy);
        float wx[3], dwx[3], wy[3], dwy[3];
        tsc_weights_derivs_v4(dx, wx, dwx);
        tsc_weights_derivs_v4(dy, wy, dwy);
        #pragma unroll
        for (int oy = -1; oy <= 1; ++oy) {
            int sy = dev_mod_i(cy + oy, sgy);
            int row = sy * sgx;
            int by = (sy >> 1) * gx;
            float wy_j = wy[oy + 1];
            #pragma unroll
            for (int ox = -1; ox <= 1; ++ox) {
                int sx = dev_mod_i(cx + ox, sgx);
                if (barrier[by + (sx >> 1)] > 0.5f) continue;
                float weight = wx[ox + 1] * wy_j;
                if (weight > 0.0f) atomicAdd(&subgrid_density[row + sx], weight);
            }
        }
    }
}

__global__ void k_compute_pressure_v4(
    const float* __restrict__ rho_1x,
    const float* __restrict__ subgrid_density,
    const float* __restrict__ barrier,
    float* __restrict__ pressure,
    int gx, int gy, V4SimConfig cfg
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int cells = gx * gy;
    if (idx >= cells) return;
    if (barrier[idx] > 0.5f || cfg.steric_kappa <= 0.0 || cfg.steric_mode == 0 || cfg.steric_mode == 2) {
        pressure[idx] = 0.0f;
        return;
    }
    float kap = float(cfg.steric_kappa), rho0 = float(cfg.steric_rest_rho), pmax = float(cfg.steric_max_p);
    int eos = cfg.steric_eos;
    if (cfg.steric_mode == 1) {
        int y = idx / gx, x = idx - y * gx;
        int sgx = gx * 2;
        float psum = 0.0f;
        #pragma unroll
        for (int dy = 0; dy < 2; ++dy) {
            int row = (2 * y + dy) * sgx;
            #pragma unroll
            for (int dx = 0; dx < 2; ++dx) {
                float ex = fmaxf(0.0f, subgrid_density[row + 2 * x + dx] - rho0);
                float raw = (eos == 1) ? (kap * ex) : ((eos == 3) ? (kap * ex * ex * ex) : (kap * ex * ex));
                psum += fminf(raw, pmax);
            }
        }
        pressure[idx] = 0.25f * psum;
    } else {
        float ex = fmaxf(0.0f, rho_1x[idx] - rho0);
        float raw = (eos == 1) ? (kap * ex) : ((eos == 3) ? (kap * ex * ex * ex) : (kap * ex * ex));
        pressure[idx] = fminf(raw, pmax);
    }
}

__global__ void k_hc_insert_v4(
    const int32_t* __restrict__ active_slots, int n_active,
    const double* __restrict__ px_a, const double* __restrict__ py_a,
    int32_t* __restrict__ hc_head, int32_t* __restrict__ hc_next,
    V4SimConfig cfg
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n_active) return;
    int s = active_slots[i];
    int nx = cfg.hc_nx, ny = cfg.hc_ny;
    float cw = float(cfg.world_w) / float(nx), ch = float(cfg.world_h) / float(ny);
    int cx = dev_mod_i(int(floorf(float(px_a[s]) / cw)), nx);
    int cy = dev_mod_i(int(floorf(float(py_a[s]) / ch)), ny);
    hc_next[s] = atomicExch(&hc_head[cy * nx + cx], s);
}

__global__ void k_hc_force_v4(
    const int32_t* __restrict__ active_slots, int n_active,
    const double* __restrict__ px_a, const double* __restrict__ py_a,
    const int32_t* __restrict__ hc_head, const int32_t* __restrict__ hc_next,
    float* __restrict__ hc_ax, float* __restrict__ hc_ay,
    V4SimConfig cfg
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n_active) return;
    int s = active_slots[i];
    float d_cut = 2.0f * float(cfg.body_radius);
    float stiff = float(cfg.hard_core_stiffness);
    if (d_cut <= 0.0f || stiff <= 0.0f) { hc_ax[s] = 0.0f; hc_ay[s] = 0.0f; return; }
    float d_cut_sq = d_cut * d_cut;
    float ww = float(cfg.world_w), wh = float(cfg.world_h), hw = 0.5f * ww, hh = 0.5f * wh;
    int nx = cfg.hc_nx, ny = cfg.hc_ny;
    float cw = ww / float(nx), ch = wh / float(ny);
    float pix = float(px_a[s]), piy = float(py_a[s]);
    int cx = dev_mod_i(int(floorf(pix / cw)), nx);
    int cy = dev_mod_i(int(floorf(piy / ch)), ny);
    float ax = 0.0f, ay = 0.0f;
    for (int dy = -1; dy <= 1; ++dy) {
        int nyc = dev_mod_i(cy + dy, ny), row = nyc * nx;
        for (int dx = -1; dx <= 1; ++dx) {
            int nxc = dev_mod_i(cx + dx, nx);
            int32_t j = hc_head[row + nxc];
            int guard = 0;
            while (j >= 0 && guard < 128) {
                ++guard;
                if (j != s) {
                    float rx = pix - float(px_a[j]);
                    float ry = piy - float(py_a[j]);
                    if (rx > hw) rx -= ww; else if (rx < -hw) rx += ww;
                    if (ry > hh) ry -= wh; else if (ry < -hh) ry += wh;
                    float d2 = rx * rx + ry * ry;
                    if (d2 > 1e-12f && d2 < d_cut_sq) {
                        float d = sqrtf(d2);
                        float mag = stiff * (1.0f - d / d_cut) / d;
                        ax += rx * mag; ay += ry * mag;
                    }
                }
                j = hc_next[j];
            }
        }
    }
    hc_ax[s] = ax; hc_ay[s] = ay;
}

// ---------------------------------------------------------------------------
// Kernel Group 2: Diffusion (Selective TJ), Ambient, Wall Prox, Fluid, Advect
// ---------------------------------------------------------------------------
__global__ void k_diffuse_batch_v4(
    const float* __restrict__ src_base,
    const float* __restrict__ barrier,
    const float* __restrict__ rho_tj,
    float* __restrict__ dst_base,
    int gx, int gy, int n_planes,
    float ax, float ay, float decay_factor,
    int clamp_first_only, int clamp_all, float tj_kappa
) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    int p = blockIdx.z;
    if (x >= gx || y >= gy || p >= n_planes) return;
    int cells = gx * gy;
    int idx = y * gx + x;
    const float* src = src_base + size_t(p) * cells;
    float* dst = dst_base + size_t(p) * cells;
    if (barrier[idx] > 0.5f) { dst[idx] = 0.0f; return; }
    int xw = (x > 0) ? (x - 1) : (gx - 1), xe = (x + 1 < gx) ? (x + 1) : 0;
    int ys = (y > 0) ? (y - 1) : (gy - 1), yn = (y + 1 < gy) ? (y + 1) : 0;
    int iw = y*gx + xw, ie = y*gx + xe, is = ys*gx + x, in_ = yn*gx + x;
    float ww, we, ws, wn;
    if (tj_kappa > 0.0f && rho_tj != nullptr) {
        float pc = 0.04f + 0.96f / (1.0f + tj_kappa * fmaxf(0.0f, rho_tj[idx]));
        float pw = 0.04f + 0.96f / (1.0f + tj_kappa * fmaxf(0.0f, rho_tj[iw]));
        float pe = 0.04f + 0.96f / (1.0f + tj_kappa * fmaxf(0.0f, rho_tj[ie]));
        float ps = 0.04f + 0.96f / (1.0f + tj_kappa * fmaxf(0.0f, rho_tj[is]));
        float pn = 0.04f + 0.96f / (1.0f + tj_kappa * fmaxf(0.0f, rho_tj[in_]));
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
    float val = wself * src[idx] + ww * src[iw] + we * src[ie] + ws * src[is] + wn * src[in_];
    bool clamp_nn = (clamp_all != 0) || (clamp_first_only != 0 && p == 0);
    if (clamp_nn && val < 0.0f) val = 0.0f;
    val *= decay_factor;
    if (clamp_nn && val < 0.0f) val = 0.0f;
    dst[idx] = val;
}

__global__ void k_ambient_sunlight_v4(
    float* __restrict__ field, int gx, int gy, V4SimConfig cfg, uint64_t tick
) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= gx || y >= gy) return;
    int cells = gx * gy, idx = y * gx + x;
    if (field[size_t(PLANE_BARRIER) * cells + idx] > 0.5f) return;

    float dt = float(cfg.dt);
    float base_e = float(cfg.ambient_power * cfg.hx * cfg.hy * cfg.dt);
    float t_sec = (float(tick) + 0.5f) * dt;
    float wp = (cfg.ambient_wave_period > 0.0) ? (V4_TAUF * (t_sec / float(cfg.ambient_wave_period))) : 0.0f;
    float xn = (float(x) + 0.5f) / float(gx), yn = (float(y) + 0.5f) / float(gy);
    float grad_f = 1.0f + float(cfg.ambient_grad_y) * (2.0f * yn - 1.0f);
    float wave = (cfg.ambient_wave_amp > 0.0) ? (float(cfg.ambient_wave_amp) * sinf(wp + V4_TAUF * xn)) : 0.0f;
    float shade_a = fmaxf(0.0f, float(cfg.canopy_shading));
    float shade = (shade_a > 0.0f) ? expf(-shade_a * fmaxf(0.0f, field[size_t(PLANE_DENSITY) * cells + idx])) : 1.0f;
    float add_e = base_e * fmaxf(0.0f, grad_f + wave) * shade;
    if (add_e <= 0.0f) return;

    float before = field[idx];
    float after = before + add_e;
    float actual = after - before;
    field[idx] = after;

    float purity = fminf(0.999f, fmaxf(0.0f, float(cfg.ambient_chem_purity)));
    if (purity > 0.0f && cfg.ambient_chem_mode != 0) {
        if (cfg.ambient_chem_mode == 3) {
            field[size_t(PLANE_MOMENT0) * cells + idx] += actual * purity;
        } else {
            float v[8];
            if (cfg.ambient_chem_mode == 1) {
                float a = V4_TAUF * yn;
                v[0] = cosf(a); v[1] = sinf(a); v[2] = cosf(2.0f*a); v[3] = sinf(2.0f*a);
                v[4] = cosf(3.0f*a); v[5] = sinf(3.0f*a); v[6] = cosf(4.0f*a); v[7] = sinf(4.0f*a);
            } else {
                float ax = V4_TAUF * xn, ay = V4_TAUF * yn;
                float cx = cosf(ax), sx = sinf(ax), cy = cosf(ay), sy = sinf(ay);
                v[0] = cx*cy; v[1] = sx*cy; v[2] = cx*sy; v[3] = sx*sy;
                v[4] = cosf(2.0f*ax + ay); v[5] = sinf(2.0f*ax - ay);
                v[6] = cosf(ax + 2.0f*ay); v[7] = sinf(ax - 2.0f*ay);
            }
            float nsq = 0.0f;
            #pragma unroll
            for (int k = 0; k < 8; ++k) nsq += v[k] * v[k];
            if (nsq > 1e-12f) {
                float inv = rsqrtf(nsq) * actual * purity;
                #pragma unroll
                for (int k = 0; k < 8; ++k) field[size_t(PLANE_MOMENT0 + k) * cells + idx] += v[k] * inv;
            }
        }
    }
}

__global__ void k_blur_efar_v4(
    const float* __restrict__ src, const float* __restrict__ barrier,
    float* __restrict__ dst, int gx, int gy
) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= gx || y >= gy) return;
    int idx = y * gx + x;
    if (barrier[idx] > 0.5f) { dst[idx] = 0.0f; return; }
    int xw = (x > 0) ? (x - 1) : (gx - 1), xe = (x + 1 < gx) ? (x + 1) : 0;
    int ys = (y > 0) ? (y - 1) : (gy - 1), yn = (y + 1 < gy) ? (y + 1) : 0;
    float sum = src[idx] * 2.0f, w = 2.0f;
    int nb[4] = {y*gx + xw, y*gx + xe, ys*gx + x, yn*gx + x};
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        if (barrier[nb[i]] <= 0.5f) { sum += src[nb[i]]; w += 1.0f; }
    }
    dst[idx] = sum / w;
}

__global__ void k_wall_prox_step_v4(
    const float* __restrict__ src, const float* __restrict__ barrier,
    float* __restrict__ dst, int gx, int gy
) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= gx || y >= gy) return;
    int idx = y * gx + x;
    if (barrier[idx] > 0.5f) { dst[idx] = 1.0f; return; }
    int xw = (x > 0) ? (x - 1) : (gx - 1), xe = (x + 1 < gx) ? (x + 1) : 0;
    int ys = (y > 0) ? (y - 1) : (gy - 1), yn = (y + 1 < gy) ? (y + 1) : 0;
    dst[idx] = 0.20f * src[idx] + 0.20f * (src[y*gx + xw] + src[y*gx + xe] + src[ys*gx + x] + src[yn*gx + x]);
}

__global__ void k_clamp_fluid_v4(float* __restrict__ ux, float* __restrict__ uy, const float* __restrict__ barrier, int cells, float umax) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= cells) return;
    if (barrier[idx] > 0.5f) { ux[idx] = 0.0f; uy[idx] = 0.0f; return; }
    float vx = ux[idx], vy = uy[idx], sq = vx * vx + vy * vy;
    if (sq > umax * umax && sq > 0.0f) { float sc = umax * rsqrtf(sq); ux[idx] = vx * sc; uy[idx] = vy * sc; }
}

__global__ void k_fluid_mac_faces_v4(const float* __restrict__ ux, const float* __restrict__ uy, const float* __restrict__ barrier, float* __restrict__ fu, float* __restrict__ fv, int gx, int gy) {
    int x = blockIdx.x * blockDim.x + threadIdx.x, y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= gx || y >= gy) return;
    int idx = y * gx + x, xe = (x + 1 < gx) ? (x + 1) : 0, yn = (y + 1 < gy) ? (y + 1) : 0;
    bool fc = barrier[idx] <= 0.5f;
    fu[idx] = (fc && barrier[y*gx + xe] <= 0.5f) ? 0.5f * (ux[idx] + ux[y*gx + xe]) : 0.0f;
    fv[idx] = (fc && barrier[yn*gx + x] <= 0.5f) ? 0.5f * (uy[idx] + uy[yn*gx + x]) : 0.0f;
}

__global__ void k_fluid_div_v4(const float* __restrict__ fu, const float* __restrict__ fv, const float* __restrict__ barrier, float* __restrict__ div, int gx, int gy, float inv_hx, float inv_hy) {
    int x = blockIdx.x * blockDim.x + threadIdx.x, y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= gx || y >= gy) return;
    int idx = y * gx + x;
    if (barrier[idx] > 0.5f) { div[idx] = 0.0f; return; }
    int xw = (x > 0) ? (x - 1) : (gx - 1), ys = (y > 0) ? (y - 1) : (gy - 1);
    div[idx] = (fu[idx] - fu[y*gx + xw]) * inv_hx + (fv[idx] - fv[ys*gx + x]) * inv_hy;
}

__global__ void k_fluid_rbgs_v4(float* __restrict__ phi, const float* __restrict__ div, const float* __restrict__ barrier, int gx, int gy, float ihx2, float ihy2, int color) {
    int x = blockIdx.x * blockDim.x + threadIdx.x, y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= gx || y >= gy || (((x + y) & 1) != color)) return;
    int idx = y * gx + x;
    if (barrier[idx] > 0.5f) { phi[idx] = 0.0f; return; }
    int xw = (x > 0) ? (x - 1) : (gx - 1), xe = (x + 1 < gx) ? (x + 1) : 0;
    int ys = (y > 0) ? (y - 1) : (gy - 1), yn = (y + 1 < gy) ? (y + 1) : 0;
    float sum = 0.0f, diag = 0.0f;
    int iw = y*gx + xw, ie = y*gx + xe, is = ys*gx + x, in_ = yn*gx + x;
    if (barrier[iw] <= 0.5f) { sum += phi[iw] * ihx2; diag += ihx2; }
    if (barrier[ie] <= 0.5f) { sum += phi[ie] * ihx2; diag += ihx2; }
    if (barrier[is] <= 0.5f) { sum += phi[is] * ihy2; diag += ihy2; }
    if (barrier[in_] <= 0.5f) { sum += phi[in_] * ihy2; diag += ihy2; }
    if (diag > 0.0f) phi[idx] = (sum - div[idx]) / diag;
}

__global__ void k_fluid_project_faces_v4(const float* __restrict__ phi, const float* __restrict__ barrier, float* __restrict__ fu, float* __restrict__ fv, int gx, int gy, float inv_hx, float inv_hy) {
    int x = blockIdx.x * blockDim.x + threadIdx.x, y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= gx || y >= gy) return;
    int idx = y * gx + x, xe = (x + 1 < gx) ? (x + 1) : 0, yn = (y + 1 < gy) ? (y + 1) : 0;
    bool fc = barrier[idx] <= 0.5f;
    if (fc && barrier[y*gx + xe] <= 0.5f) fu[idx] -= (phi[y*gx + xe] - phi[idx]) * inv_hx; else fu[idx] = 0.0f;
    if (fc && barrier[yn*gx + x] <= 0.5f) fv[idx] -= (phi[yn*gx + x] - phi[idx]) * inv_hy; else fv[idx] = 0.0f;
}

__global__ void k_fluid_reconstruct_v4(const float* __restrict__ fu, const float* __restrict__ fv, const float* __restrict__ barrier, float* __restrict__ ux, float* __restrict__ uy, int gx, int gy, float umax) {
    int x = blockIdx.x * blockDim.x + threadIdx.x, y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= gx || y >= gy) return;
    int idx = y * gx + x;
    if (barrier[idx] > 0.5f) { ux[idx] = 0.0f; uy[idx] = 0.0f; return; }
    int xw = (x > 0) ? (x - 1) : (gx - 1), ys = (y > 0) ? (y - 1) : (gy - 1);
    float vx = 0.5f * (fu[y*gx + xw] + fu[idx]), vy = 0.5f * (fv[ys*gx + x] + fv[idx]);
    float sq = vx * vx + vy * vy;
    if (sq > umax * umax && sq > 0.0f) { float sc = umax * rsqrtf(sq); vx *= sc; vy *= sc; }
    ux[idx] = vx; uy[idx] = vy;
}

__global__ void k_compute_vorticity_v4(const float* __restrict__ ux, const float* __restrict__ uy, const float* __restrict__ barrier, float* __restrict__ vort, int gx, int gy, float inv_2hx, float inv_2hy) {
    int x = blockIdx.x * blockDim.x + threadIdx.x, y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= gx || y >= gy) return;
    int idx = y * gx + x;
    if (barrier[idx] > 0.5f) { vort[idx] = 0.0f; return; }
    int xw = (x > 0) ? (x - 1) : (gx - 1), xe = (x + 1 < gx) ? (x + 1) : 0;
    int ys = (y > 0) ? (y - 1) : (gy - 1), yn = (y + 1 < gy) ? (y + 1) : 0;
    vort[idx] = (uy[y*gx + xe] - uy[y*gx + xw]) * inv_2hx - (ux[yn*gx + x] - ux[ys*gx + x]) * inv_2hy;
}

__global__ void k_upwind_advect_batch_v4(
    const float* __restrict__ src_base,
    const float* __restrict__ ux, const float* __restrict__ uy,
    const float* __restrict__ barrier, float* __restrict__ dst_base,
    int gx, int gy, int n_planes, float dts, float inv_hx, float inv_hy,
    int clamp_first_only, int clamp_all
) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    int p = blockIdx.z;
    if (x >= gx || y >= gy || p >= n_planes) return;
    int cells = gx * gy, idx = y * gx + x;
    const float* s = src_base + size_t(p) * cells;
    float* dst = dst_base + size_t(p) * cells;
    if (barrier[idx] > 0.5f) { dst[idx] = 0.0f; return; }
    int xw = (x > 0) ? (x - 1) : (gx - 1), xe = (x + 1 < gx) ? (x + 1) : 0;
    int ys = (y > 0) ? (y - 1) : (gy - 1), yn = (y + 1 < gy) ? (y + 1) : 0;
    int iw = y*gx + xw, ie = y*gx + xe, is = ys*gx + x, in_ = yn*gx + x;
    float ue = (barrier[ie] <= 0.5f) ? 0.5f * (ux[idx] + ux[ie]) : 0.0f;
    float uw = (barrier[iw] <= 0.5f) ? 0.5f * (ux[iw] + ux[idx]) : 0.0f;
    float vn = (barrier[in_] <= 0.5f) ? 0.5f * (uy[idx] + uy[in_]) : 0.0f;
    float vs = (barrier[is] <= 0.5f) ? 0.5f * (uy[is] + uy[idx]) : 0.0f;
    float fxe = (ue >= 0.0f) ? (ue * s[idx]) : (ue * s[ie]);
    float fxw = (uw >= 0.0f) ? (uw * s[iw])  : (uw * s[idx]);
    float fyn = (vn >= 0.0f) ? (vn * s[idx]) : (vn * s[in_]);
    float fys = (vs >= 0.0f) ? (vs * s[is])  : (vs * s[idx]);
    float val = s[idx] - dts * ((fxe - fxw) * inv_hx + (fyn - fys) * inv_hy);
    if (((clamp_all != 0) || (clamp_first_only != 0 && p == 0)) && val < 0.0f) val = 0.0f;
    dst[idx] = val;
}

// ---------------------------------------------------------------------------
// Phase 2a: 128-Input SO(2)-Equivariant Geometric Spatial Retina (1 thread/org)
// ---------------------------------------------------------------------------
__global__ void k_sense_active_v4(
    const int32_t* __restrict__ active_slots, int n_active,
    const uint64_t* __restrict__ birth_tick_a,
    const uint32_t* __restrict__ phase_a,
    const uint8_t* __restrict__ held_valid_a,
    const double* __restrict__ px_a, const double* __restrict__ py_a,
    const double* __restrict__ vx_a, const double* __restrict__ vy_a,
    const double* __restrict__ heading_a,
    const double* __restrict__ energy_a, const double* __restrict__ dE_a,
    const float* __restrict__ aff_cur_a,
    const float* __restrict__ rec_cur_a,
    const float* __restrict__ prev_anc_a, const float* __restrict__ prev_imm_a,
    float* __restrict__ next_rec_a, float* __restrict__ next_aff_a,
    float* __restrict__ obs_x_a, float* __restrict__ obs_g_a,
    int32_t* __restrict__ due_slots, int32_t* __restrict__ d_due_count,
    uint8_t* __restrict__ eval_flag_a,
    const float* __restrict__ obs_field,
    const float* __restrict__ pressure,
    const float* __restrict__ vorticity,
    const float* __restrict__ wall_prox,
    const float* __restrict__ subgrid_density,
    uint64_t cur_tick, uint64_t next_tick, V4SimConfig cfg
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n_active) return;
    int s = active_slots[i];

    int gx = int(cfg.gx), gy = int(cfg.gy), cells = gx * gy;
    float hx = float(cfg.hx), hy = float(cfg.hy);
    float inv_hx = 1.0f / hx, inv_hy = 1.0f / hy, inv_area = inv_hx * inv_hy;

    float ox = float(px_a[s]), oy = float(py_a[s]);
    float ovx = float(vx_a[s]), ovy = float(vy_a[s]);
    float th = float(heading_a[s]), en = float(energy_a[s]), dE = float(dE_a[s]);
    float sin_t, cos_t;
    sincosf(th, &sin_t, &cos_t);
    float fx_v = cos_t, fy_v = sin_t, lx_v = -sin_t, ly_v = cos_t;

    BilinStencilV4 st = make_stencil_v4(ox, oy, gx, gy, inv_hx, inv_hy);
    float* x = obs_x_a + size_t(s) * V4_INPUT_LEN;
    float* g = obs_g_a + size_t(s) * V4_OBS_GRAD_STRIDE;

    float r1 = float(cfg.retina_r1), r2 = float(cfg.retina_r2);
    float pxs[8] = {
        ox + r1 * fx_v, ox - r1 * fx_v, ox + r1 * lx_v, ox - r1 * lx_v,
        ox + r2 * fx_v,
        ox + r2 * (0.5f * fx_v + V4_SQRT3_2 * lx_v),
        ox + r2 * (0.5f * fx_v - V4_SQRT3_2 * lx_v),
        ox - r2 * fx_v
    };
    float pys[8] = {
        oy + r1 * fy_v, oy - r1 * fy_v, oy + r1 * ly_v, oy - r1 * ly_v,
        oy + r2 * fy_v,
        oy + r2 * (0.5f * fy_v + V4_SQRT3_2 * ly_v),
        oy + r2 * (0.5f * fy_v - V4_SQRT3_2 * ly_v),
        oy - r2 * fy_v
    };

    float escale = float(cfg.retina_energy_scale);
    float dscale = float(cfg.retina_density_scale);
    float pscale = float(cfg.retina_pressure_scale);
    float lscale = float(cfg.retina_protease_scale);
    float cfloor = float(cfg.comp_floor);
    float gls = float(cfg.grad_len_scale);
    float mss = float(cfg.morph_sense_scale);
    float mgs = float(cfg.morph_grad_scale);
    float ivs = 1.0f / float(cfg.velocity_scale);

    float uxl = cfg.fluid_enabled ? sample_val_v4(obs_field + size_t(PLANE_UX) * cells, st) : 0.0f;
    float uyl = cfg.fluid_enabled ? sample_val_v4(obs_field + size_t(PLANE_UY) * cells, st) : 0.0f;
    float vtl = cfg.fluid_enabled ? sample_val_v4(vorticity, st) : 0.0f;
    g[20] = uxl; g[21] = uyl; g[22] = vtl;

    uint64_t bt = birth_tick_a[s];
    float age_s = float(cur_tick >= bt ? (cur_tick - bt) : 0ull) * float(cfg.dt);
    float ep = fmaxf(0.0f, en);
    float rux = uxl - ovx, ruy = uyl - ovy;
    x[0] = ep / (ep + float(cfg.internal_energy_scale));
    x[1] = tanhf(dE / float(cfg.energy_change_scale));
    x[2] = age_s / (age_s + float(cfg.age_scale_sec));
    x[3] = tanhf((ovx * cos_t + ovy * sin_t) * ivs);
    x[4] = tanhf((-ovx * sin_t + ovy * cos_t) * ivs);
    x[5] = tanhf((rux * cos_t + ruy * sin_t) * ivs);
    x[6] = tanhf((-rux * sin_t + ruy * cos_t) * ivs);
    x[7] = tanhf(0.5f * vtl);

    const float* rc = rec_cur_a + size_t(s) * 8;
    const float* af = aff_cur_a + size_t(s) * 8;
    float aff[8];
    #pragma unroll
    for (int k = 0; k < 8; ++k) {
        x[8 + k] = cfg.recurrent_enabled ? rc[k] : 0.0f;
        aff[k] = af[k];
        x[16 + k] = aff[k];
        next_rec_a[size_t(s) * 8 + k] = cfg.recurrent_enabled ? rc[k] : 0.0f;
        next_aff_a[size_t(s) * 8 + k] = aff[k];
    }
    float symp[8] = {-aff[1], aff[0], -aff[3], aff[2], -aff[5], aff[4], -aff[7], aff[6]};

    float ev, egx, egy;
    sample_grad_v4(obs_field + size_t(PLANE_ENERGY) * cells, st, ev, egx, egy);
    g[24] = ev;
    float r0 = fmaxf(0.0f, ev * inv_area);
    float dq0 = escale / ((r0 + escale) * (r0 + escale));
    float gqx = dq0 * egx * inv_area, gqy = dq0 * egy * inv_area;
    g[0] = gqx; g[1] = gqy;
    float inv_c0 = 1.0f / (r0 + cfloor);
    float align_c = 0.0f, align_s = 0.0f;
    #pragma unroll
    for (int k = 0; k < 8; ++k) {
        float mk = sample_val_v4(obs_field + size_t(PLANE_MOMENT0 + k) * cells, st) * inv_area;
        float zk = fminf(1.0f, fmaxf(-1.0f, mk * inv_c0));
        x[24 + k] = zk;
        align_c += zk * aff[k];
        align_s += zk * symp[k];
    }

    BilinStencilV4 pst[8];
    if (cfg.geometric_retina) {
        for (int pi = 0; pi < 8; ++pi) {
            pst[pi] = make_stencil_v4(pxs[pi], pys[pi], gx, gy, inv_hx, inv_hy);
            float ep_p = fmaxf(0.0f, sample_val_v4(obs_field + size_t(PLANE_ENERGY) * cells, pst[pi]) * inv_area);
            float rhop = fmaxf(0.0f, sample_val_v4(obs_field + size_t(PLANE_DENSITY) * cells, pst[pi]));
            float inv_cp = 1.0f / (ep_p + cfloor);
            float align_p = 0.0f;
            #pragma unroll
            for (int k = 0; k < 8; ++k) {
                float mk = sample_val_v4(obs_field + size_t(PLANE_MOMENT0 + k) * cells, pst[pi]) * inv_area;
                float zk = fminf(1.0f, fmaxf(-1.0f, mk * inv_cp));
                if (pi == 0) x[32 + k] = zk;
                align_p += zk * aff[k];
            }
            int base = 48 + 3 * pi;
            x[base]     = dev_weber_fechner_f(ep_p, escale);
            x[base + 1] = rhop / (rhop + dscale);
            x[base + 2] = fminf(1.0f, fmaxf(-1.0f, align_p));
        }
    } else {
        #pragma unroll
        for (int k = 0; k < 8; ++k) x[32 + k] = 0.0f;
        #pragma unroll
        for (int k = 0; k < 24; ++k) x[48 + k] = 0.0f;
    }

    float rf = fmaxf(0.0f, sample_val_v4(obs_field + size_t(PLANE_EFAR) * cells, st) * inv_area);
    float rho0 = fmaxf(0.0f, sample_val_v4(obs_field + size_t(PLANE_DENSITY) * cells, st));
    float pv, dpx1, dpy1;
    sample_grad_v4(pressure, st, pv, dpx1, dpy1);
    float p_pos = fmaxf(0.0f, pv);
    float lv, dlx, dly;
    sample_grad_v4(obs_field + size_t(PLANE_PROTEASE) * cells, st, lv, dlx, dly);
    float l_pos = fmaxf(0.0f, lv);
    g[23] = l_pos;
    float wprox = fminf(1.0f, fmaxf(0.0f, sample_val_v4(wall_prox, st)));

    x[40] = dev_weber_fechner_f(r0, escale);
    x[41] = dev_weber_fechner_f(rf, escale);
    x[42] = fminf(1.0f, fmaxf(-1.0f, align_c));
    x[43] = fminf(1.0f, fmaxf(-1.0f, align_s));
    x[44] = rho0 / (rho0 + dscale);
    x[45] = p_pos / (p_pos + pscale);
    x[46] = dev_weber_fechner_f(l_pos, lscale);
    x[47] = wprox;

    for (int k = 0; k < 8; ++k) {
        int base = 72 + 4 * k;
        if (cfg.morph_enabled) {
            const float* mp = obs_field + size_t(PLANE_MORPH0 + k) * cells;
            float sv, sgx, sgy;
            sample_grad_v4(mp, st, sv, sgx, sgy);
            float sk = fmaxf(0.0f, sv);
            float wf0 = dev_weber_fechner_f(sk, mss);
            float sc = cfg.morph_lengths[k] / (sk + mss);
            float gmx = sc * sgx, gmy = sc * sgy;
            float gmag = hypotf(gmx, gmy);
            if (gmag > 4.0f && gmag > 0.0f) { float c = 4.0f / gmag; gmx *= c; gmy *= c; }
            g[2 + 2*k] = gmx; g[2 + 2*k + 1] = gmy;
            float lap = 0.0f;
            if (cfg.geometric_retina) {
                float s1 = dev_weber_fechner_f(sample_val_v4(mp, pst[0]), mss);
                float s2 = dev_weber_fechner_f(sample_val_v4(mp, pst[1]), mss);
                float s3 = dev_weber_fechner_f(sample_val_v4(mp, pst[2]), mss);
                float s4 = dev_weber_fechner_f(sample_val_v4(mp, pst[3]), mss);
                lap = fminf(1.0f, fmaxf(-1.0f, 0.25f * (s1 + s2 + s3 + s4) - wf0));
            }
            x[base]     = wf0;
            x[base + 1] = tanhf(mgs * (gmx * cos_t + gmy * sin_t));
            x[base + 2] = tanhf(mgs * (-gmx * sin_t + gmy * cos_t));
            x[base + 3] = lap;
        } else {
            g[2 + 2*k] = 0.0f; g[2 + 2*k + 1] = 0.0f;
            x[base] = 0.0f; x[base + 1] = 0.0f; x[base + 2] = 0.0f; x[base + 3] = 0.0f;
        }
    }

    if (cfg.geometric_retina && cfg.morph_enabled) {
        for (int oct = 0; oct < 4; ++oct) {
            const float* mp = obs_field + size_t(PLANE_MORPH0 + 2 * oct) * cells;
            #pragma unroll
            for (int op = 0; op < 4; ++op) {
                x[104 + 4 * oct + op] = dev_weber_fechner_f(sample_val_v4(mp, pst[4 + op]), mss);
            }
        }
    } else {
        #pragma unroll
        for (int k = 0; k < 16; ++k) x[104 + k] = 0.0f;
    }

    float gpx = dpx1, gpy = dpy1;
    if (cfg.steric_mode == 1) {
        sample_subgrid_steric_grad_v4(subgrid_density, obs_field + size_t(PLANE_BARRIER) * cells,
                                      ox, oy, gx, gy, cfg, gpx, gpy);
    }
    g[18] = gpx; g[19] = gpy;
    float sl = 1.0f / (l_pos + lscale);
    float glx = dlx * sl, gly = dly * sl;
    x[120] = tanhf(gls * (gqx * cos_t + gqy * sin_t));
    x[121] = tanhf(gls * (-gqx * sin_t + gqy * cos_t));
    x[122] = tanhf(gls * (gpx * cos_t + gpy * sin_t));
    x[123] = tanhf(gls * (-gpx * sin_t + gpy * cos_t));
    x[124] = tanhf(gls * (glx * cos_t + gly * sin_t));
    x[125] = tanhf(gls * (-glx * sin_t + gly * cos_t));
    x[126] = fminf(1.0f, fmaxf(0.0f, prev_anc_a[s]));
    x[127] = fminf(1.0f, fmaxf(0.0f, prev_imm_a[s]));

    bool due = (held_valid_a[s] == 0) || (uint32_t(next_tick % uint64_t(cfg.eval_interval)) == phase_a[s]);
    eval_flag_a[s] = due ? 1 : 0;
    if (due) {
        int pos = atomicAdd(d_due_count, 1);
        due_slots[pos] = s;
    }
}

// ---------------------------------------------------------------------------
// Phase 2b: Warp-Fused `half2` 2-Hidden-Layer F16 Brain (128->H1->H2->48 + E_reg)
// ---------------------------------------------------------------------------
__device__ __forceinline__ float warp_sum_v4(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) v += __shfl_down_sync(0xffffffffu, v, off);
    return v;
}

__global__ void k_mlp_due_warp_v4(
    const int32_t* __restrict__ due_slots, int n_due,
    uint8_t* __restrict__ held_valid_a,
    const float* __restrict__ obs_x_a,
    float* __restrict__ held_raw_a,
    const float* __restrict__ rec_cur_a,
    const float* __restrict__ aff_base_a,
    float* __restrict__ next_rec_a,
    float* __restrict__ next_aff_a,
    const __half* __restrict__ weights_a,
    V4SimConfig cfg
) {
    __shared__ float sh_x[V4_MLP_WARPS_PER_BLOCK][128];
    __shared__ float sh_h1[V4_MLP_WARPS_PER_BLOCK][64];
    __shared__ float sh_h2[V4_MLP_WARPS_PER_BLOCK][64];

    int warp_id = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int idx = blockIdx.x * V4_MLP_WARPS_PER_BLOCK + warp_id;
    if (idx >= n_due) return;

    int s = due_slots[idx];
    float* out_row = held_raw_a + size_t(s) * V4_RAW_OUT_LEN;
    const __half* W = weights_a + size_t(s) * size_t(cfg.total_params);

    if (cfg.variant == 1) {
        for (int o = lane; o < V4_RAW_OUT_LEN; o += 32) out_row[o] = 0.0f;
    } else {
        const float* xg = obs_x_a + size_t(s) * V4_INPUT_LEN;
        sh_x[warp_id][lane]      = xg[lane];
        sh_x[warp_id][lane + 32] = xg[lane + 32];
        sh_x[warp_id][lane + 64] = xg[lane + 64];
        sh_x[warp_id][lane + 96] = xg[lane + 96];
        __syncwarp();

        int H1 = int(cfg.h1), H2 = int(cfg.h2);
        // Layer 1: 128 -> H1 (two coalesced __half2 loads = 4 F16 weights per lane!)
        for (int j = 0; j < H1; ++j) {
            const __half2* r2 = reinterpret_cast<const __half2*>(W + size_t(j) * 128);
            float2 w_lo = __half22float2(r2[2 * lane]);
            float2 w_hi = __half22float2(r2[2 * lane + 1]);
            int xi = 4 * lane;
            float acc = w_lo.x * sh_x[warp_id][xi]     + w_lo.y * sh_x[warp_id][xi + 1]
                      + w_hi.x * sh_x[warp_id][xi + 2] + w_hi.y * sh_x[warp_id][xi + 3];
            acc = warp_sum_v4(acc);
            if (lane == 0) sh_h1[warp_id][j] = tanhf(acc + __half2float(W[cfg.b0_offset + j]));
        }
        __syncwarp();

        // Layer 2: H1 -> H2
        for (int k = 0; k < H2; ++k) {
            const __half* r1 = W + cfg.w1_offset + size_t(k) * H1;
            float acc = 0.0f;
            for (int j = lane; j < H1; j += 32) acc += __half2float(r1[j]) * sh_h1[warp_id][j];
            acc = warp_sum_v4(acc);
            if (lane == 0) sh_h2[warp_id][k] = tanhf(acc + __half2float(W[cfg.b1_offset + k]));
        }
        __syncwarp();

        // Layer 3 (strictly linear): H2 -> 48
        for (int o = 0; o < V4_RAW_OUT_LEN; ++o) {
            const __half* r2 = W + cfg.w2_offset + size_t(o) * H2;
            float acc = 0.0f;
            for (int k = lane; k < H2; k += 32) acc += __half2float(r2[k]) * sh_h2[warp_id][k];
            acc = warp_sum_v4(acc);
            if (lane == 0) out_row[o] = acc + __half2float(W[cfg.b2_offset + o]);
        }
    }
    __syncwarp();

    if (lane == 0) {
        held_valid_a[s] = 1;
        const float* rc = rec_cur_a + size_t(s) * 8;
        float h_next[8];
        if (cfg.recurrent_enabled) {
            float g_h = dev_sigmoid_f(out_row[45] - float(cfg.epi_gate_bias));
            float keep = 1.0f - g_h;
            #pragma unroll
            for (int k = 0; k < 8; ++k) {
                h_next[k] = fminf(1.0f, fmaxf(-1.0f, keep * rc[k] + g_h * tanhf(out_row[37 + k])));
            }
        } else {
            #pragma unroll
            for (int k = 0; k < 8; ++k) h_next[k] = 0.0f;
        }
        float a_base[8], a_next[8];
        const float* ab = aff_base_a + size_t(s) * 8;
        #pragma unroll
        for (int k = 0; k < 8; ++k) { next_rec_a[size_t(s) * 8 + k] = h_next[k]; a_base[k] = ab[k]; }
        compute_expressed_affinity_v4(a_base, W + cfg.ereg_offset, h_next,
                                      cfg.metabolic_differentiation, float(cfg.epi_modulation_strength), a_next);
        #pragma unroll
        for (int k = 0; k < 8; ++k) next_aff_a[size_t(s) * 8 + k] = a_next[k];
    }
}

// ---------------------------------------------------------------------------
// Phase 2c + 3: Two-Pass Demand/Grant Uptake (INV-04)
// ---------------------------------------------------------------------------
__global__ void k_scatter_demand_active_v4(
    const int32_t* __restrict__ active_slots, int n_active,
    const double* __restrict__ px_a, const double* __restrict__ py_a,
    const float* __restrict__ held_raw_a, const float* __restrict__ obs_g_a,
    const float* __restrict__ barrier,
    float* __restrict__ req_a, float* __restrict__ demand,
    V4SimConfig cfg
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n_active) return;
    int s = active_slots[i];
    int gx = int(cfg.gx), gy = int(cfg.gy);
    float inv_hx = float(1.0 / cfg.hx), inv_hy = float(1.0 / cfg.hy);
    float fl = float(cfg.uptake_valve_floor);
    float valve = fl + (1.0f - fl) * dev_sigmoid_f(held_raw_a[size_t(s) * V4_RAW_OUT_LEN + 34]);
    float local_r = fmaxf(0.0f, obs_g_a[size_t(s) * V4_OBS_GRAD_STRIDE + 24] * inv_hx * inv_hy);
    float req = float(cfg.uptake_cap * cfg.dt) * valve * (local_r / (local_r + float(cfg.uptake_half_sat)));
    req_a[s] = req;
    if (req > 0.0f) {
        BilinStencilV4 st = make_stencil_v4(float(px_a[s]), float(py_a[s]), gx, gy, inv_hx, inv_hy);
        int idx[4]; float w[4];
        cic_weights_v4(st, barrier, idx, w);
        #pragma unroll
        for (int j = 0; j < 4; ++j) if (w[j] > 0.0f) atomicAdd(&demand[idx[j]], req * w[j]);
    }
}

__global__ void k_uptake_debit_v4(
    const float* __restrict__ obs_field, float* __restrict__ next_field,
    const float* __restrict__ demand, float* __restrict__ grant_ratio, int cells
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= cells) return;
    float dem = demand[idx], e_obs = obs_field[idx];
    if (dem <= 0.0f || e_obs <= 0.0f || obs_field[size_t(PLANE_BARRIER) * cells + idx] > 0.5f) {
        grant_ratio[idx] = 0.0f;
        return;
    }
    float e_next = next_field[idx];
    float avail = fminf(e_obs, e_next);
    if (avail <= 0.0f) { grant_ratio[idx] = 0.0f; return; }
    float debit = fminf(avail, dem);
    float after = fmaxf(0.0f, e_next - debit);
    float actual = fmaxf(0.0f, e_next - after);
    grant_ratio[idx] = (dem > 0.0f) ? (actual / dem) : 0.0f;
    float keep = (e_next > 1e-30f) ? fminf(1.0f, fmaxf(0.0f, after / e_next)) : 0.0f;
    next_field[idx] = after;
    #pragma unroll
    for (int k = 0; k < 8; ++k) next_field[size_t(PLANE_MOMENT0 + k) * cells + idx] *= keep;
}

// ---------------------------------------------------------------------------
// Phase 4: Ordered Single-Spend V4 Per-Organism Settlement (INV-05)
// ---------------------------------------------------------------------------
__device__ __forceinline__ void dep_conserved_v4_dev(
    float* __restrict__ dep_all, const float* __restrict__ barrier,
    int gx, int gy, float inv_hx, float inv_hy, int cells,
    float px, float py, float amount, const float dir[8]
) {
    if (amount <= 0.0f || !isfinite(amount)) return;
    BilinStencilV4 st = make_stencil_v4(px, py, gx, gy, inv_hx, inv_hy);
    int idx[4]; float w[4];
    cic_weights_v4(st, barrier, idx, w);
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        if (w[i] <= 0.0f) continue;
        float ae = amount * w[i];
        if (ae <= 0.0f) continue;
        atomicAdd(&dep_all[size_t(DEP_E_OFF) * cells + idx[i]], ae);
        #pragma unroll
        for (int k = 0; k < 8; ++k) atomicAdd(&dep_all[size_t(DEP_M_OFF + k) * cells + idx[i]], ae * dir[k]);
    }
}

__global__ void k_settle_active_v4(
    const int32_t* __restrict__ active_slots, int n_active,
    uint8_t* __restrict__ alive_a,
    const uint64_t* __restrict__ id_a, const uint64_t* __restrict__ lin_a,
    const uint32_t* __restrict__ gen_a, const uint64_t* __restrict__ bt_a,
    uint64_t* __restrict__ cd_a,
    double* __restrict__ px_a, double* __restrict__ py_a,
    double* __restrict__ vx_a, double* __restrict__ vy_a,
    double* __restrict__ heading_a, double* __restrict__ energy_a, double* __restrict__ dE_a,
    float* __restrict__ aff_cur_a, float* __restrict__ rec_cur_a,
    const float* __restrict__ epi_kick_a,
    const float* __restrict__ next_rec_a, const float* __restrict__ next_aff_a,
    float* __restrict__ prev_anc_a, float* __restrict__ prev_imm_a, float* __restrict__ prev_tj_a,
    const float* __restrict__ hc_ax_a, const float* __restrict__ hc_ay_a,
    const float* __restrict__ held_raw_a, const uint8_t* __restrict__ eval_flag_a,
    const float* __restrict__ req_a, const float* __restrict__ obs_g_a,
    const float* __restrict__ obs_field, const float* __restrict__ grant_ratio,
    float* __restrict__ dep_all,
    const int32_t* __restrict__ free_stack, int32_t* __restrict__ free_top,
    int32_t* __restrict__ dead_queue, int32_t* __restrict__ d_dead_count,
    unsigned long long* __restrict__ d_next_org_id,
    BirthReqV4* __restrict__ birth_queue, int32_t* __restrict__ d_birth_count,
    int max_births_tick, uint64_t id_stride,
    TickStatsDevV4* __restrict__ stats, int cap, uint64_t cur_tick, V4SimConfig cfg
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n_active) return;
    int s = active_slots[i];

    int gx = int(cfg.gx), gy = int(cfg.gy), cells = gx * gy;
    float inv_hx = float(1.0 / cfg.hx), inv_hy = float(1.0 / cfg.hy);
    float dt = float(cfg.dt), ww = float(cfg.world_w), wh = float(cfg.world_h);
    const float* barrier = obs_field + size_t(PLANE_BARRIER) * cells;

    float ox = float(px_a[s]), oy = float(py_a[s]);
    float ovx = float(vx_a[s]), ovy = float(vy_a[s]);
    float oth = float(heading_a[s]);
    double e0 = energy_a[s];
    double budget = e0;

    float a_cur[8];
    #pragma unroll
    for (int k = 0; k < 8; ++k) a_cur[k] = aff_cur_a[size_t(s) * 8 + k];
    const float* raw = held_raw_a + size_t(s) * V4_RAW_OUT_LEN;
    const float* g = obs_g_a + size_t(s) * V4_OBS_GRAD_STRIDE;

    float act_anchor = dev_sigmoid_f(raw[3]);
    float act_tj = dev_sigmoid_f(raw[35]);
    float act_imm = dev_sigmoid_f(raw[36]);
    float act_lysis_gate = dev_sigmoid_f(raw[21]);

    // 4a. Expressed 8D chemistry + symplectic byproduct + extracellular lytic digestion + protease
    float req = req_a[s];
    float grant_e = 0.0f;
    float grant_m[8] = {0,0,0,0,0,0,0,0};
    if (req > 0.0f) {
        BilinStencilV4 st = make_stencil_v4(ox, oy, gx, gy, inv_hx, inv_hy);
        int cidx[4]; float cw[4];
        cic_weights_v4(st, barrier, cidx, cw);
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            if (cw[j] <= 0.0f) continue;
            float r = grant_ratio[cidx[j]], ec = obs_field[cidx[j]];
            if (r <= 0.0f || ec <= 0.0f) continue;
            float ge = req * cw[j] * r;
            grant_e += ge;
            float ge_inv = ge / ec;
            #pragma unroll
            for (int k = 0; k < 8; ++k) grant_m[k] += ge_inv * obs_field[size_t(PLANE_MOMENT0 + k) * cells + cidx[j]];
        }
    }

    double chem_tox_req = 0.0;
    if (grant_e > 0.0f) {
        float inv_u = 1.0f / grant_e;
        float z_nsq = 0.0f, align = 0.0f;
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            float zk = fminf(1.0f, fmaxf(-1.0f, grant_m[k] * inv_u));
            z_nsq += zk * zk; align += a_cur[k] * zk;
        }
        float z_norm = fminf(1.0f, sqrtf(z_nsq));
        float cos_a = (z_norm > 1e-6f) ? fminf(1.0f, fmaxf(-1.0f, align / z_norm)) : 0.0f;
        float emax = fminf(1.0f, fmaxf(0.0f, float(cfg.max_efficiency)));
        float eff_neut, pol_eff;
        if (cfg.strict_trophics) {
            float pos_c = fmaxf(0.0f, cos_a);
            eff_neut = 0.35f * emax;
            pol_eff = emax * pos_c * pos_c;
        } else {
            float emin = fminf(emax, fmaxf(0.0f, emax * 0.15f));
            eff_neut = 0.5f * (emin + emax);
            pol_eff = emin + (emax - emin) * 0.5f * (1.0f + cos_a);
        }
        float eff = fminf(1.0f, fmaxf(0.0f, (1.0f - z_norm) * eff_neut + z_norm * pol_eff));
        double gain = fmin(double(grant_e), double(grant_e) * double(eff));
        double unconv = fmax(0.0, double(grant_e) - gain);
        if (cfg.symp_waste_frac > 0.0 && unconv > 0.0) {
            float wdir[8] = {-a_cur[1], a_cur[0], -a_cur[3], a_cur[2], -a_cur[5], a_cur[4], -a_cur[7], a_cur[6]};
            dep_conserved_v4_dev(dep_all, barrier, gx, gy, inv_hx, inv_hy, cells, ox, oy, float(unconv * cfg.symp_waste_frac), wdir);
        }
        budget += gain;
        float tox_m = fmaxf(0.0f, -align);
        if (cfg.toxicity_sens > 0.0 && tox_m > 0.0f) {
            chem_tox_req = cfg.toxicity_sens * double(grant_e) * double(tox_m) * (1.0 - 0.40 * double(act_imm));
        }
    }

    double prot_dmg_req = 0.0;
    if (cfg.protease_enabled && cfg.protease_damage_rate > 0.0 && g[23] > 0.0f) {
        prot_dmg_req = cfg.protease_damage_rate * double(g[23]) * (1.0 - 0.90 * double(act_imm)) * cfg.dt;
    }
    double total_lytic_req = chem_tox_req + prot_dmg_req;
    if (total_lytic_req > 0.0 && budget > 0.0) {
        double paid = fmin(budget, total_lytic_req);
        budget = fmax(0.0, budget - paid);
        if (paid > 0.0 && cfg.lytic_release_fraction > 0.0) {
            double rel_e = paid * cfg.lytic_release_fraction;
            float pur = fminf(1.0f, fmaxf(0.0f, float(cfg.lytic_release_purity)));
            float rdir[8];
            #pragma unroll
            for (int k = 0; k < 8; ++k) rdir[k] = a_cur[k] * pur;
            dep_conserved_v4_dev(dep_all, barrier, gx, gy, inv_hx, inv_hy, cells, ox, oy, float(rel_e), rdir);
            atomicAdd(&stats->lytic_released, rel_e);
        }
    }

    // 4b. Maintenance + quadratic immunity armor + sensor + controller + Flow::Remodeling
    if (budget > 0.0) {
        uint64_t bt = bt_a[s];
        double age_s = double(cur_tick >= bt ? (cur_tick - bt) : 0ull) * cfg.dt;
        double sen = 1.0;
        if (cfg.sen_scale_sec > 0.0) {
            double r = age_s / cfg.sen_scale_sec;
            sen = fmin(cfg.sen_max_mult, 1.0 + r * r);
        }
        double imm_mult = 1.0 + cfg.immunity_maintenance_cost * double(act_imm) * double(act_imm);
        double maint = cfg.basal_cost * cfg.dt * sen * imm_mult + cfg.sensor_cost * cfg.dt;
        if (eval_flag_a[s] != 0) maint += double(cfg.total_params) * cfg.neural_cost_per_param;
        budget = fmax(0.0, budget - maint);
    }

    float committed_aff[8];
    #pragma unroll
    for (int k = 0; k < 8; ++k) committed_aff[k] = a_cur[k];
    if (budget > 0.0) {
        float target_aff[8];
        double da_sq = 0.0;
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            target_aff[k] = next_aff_a[size_t(s) * 8 + k];
            double d = double(target_aff[k]) - double(a_cur[k]);
            da_sq += d * d;
        }
        if (cfg.metabolic_differentiation && cfg.epi_remodeling_cost > 0.0 && da_sq > 1e-12) {
            double rem_req = cfg.epi_remodeling_cost * da_sq;
            double paid = fmin(budget, rem_req);
            budget = fmax(0.0, budget - paid);
            if (paid > 0.0) atomicAdd(&stats->remodeling_flow, paid);
            if (paid >= rem_req * 0.999999) {
                #pragma unroll
                for (int k = 0; k < 8; ++k) committed_aff[k] = target_aff[k];
            } else if (rem_req > 0.0) {
                float frac = fminf(1.0f, fmaxf(0.0f, float(paid / rem_req)));
                float bl[8], nsq = 0.0f;
                #pragma unroll
                for (int k = 0; k < 8; ++k) { bl[k] = a_cur[k] + frac * (target_aff[k] - a_cur[k]); nsq += bl[k]*bl[k]; }
                if (nsq > 1e-12f) {
                    float inv = rsqrtf(nsq);
                    #pragma unroll
                    for (int k = 0; k < 8; ++k) committed_aff[k] = bl[k] * inv;
                }
            }
        } else {
            #pragma unroll
            for (int k = 0; k < 8; ++k) committed_aff[k] = target_aff[k];
        }
    }

    // 4c. Overdamped Stokesian mechanics + anchoring + sterics + fluid + barriers
    float nx = ox, ny = oy, nvx = ovx, nvy = ovy, nth = oth;
    float morph_cmd[8];
    #pragma unroll
    for (int k = 0; k < 8; ++k) morph_cmd[k] = tanhf(raw[4 + k]);

    if (budget > 0.0) {
        float sin_t, cos_t;
        sincosf(oth, &sin_t, &cos_t);
        float tp = tanhf(raw[0]);
        float tl = tanhf(raw[1]) * float(cfg.lateral_thrust_ratio);
        float tr = tanhf(raw[2]);
        float tg = float(cfg.thrust_gain);
        float ax = tg * (tp * cos_t - tl * sin_t);
        float ay = tg * (tp * sin_t + tl * cos_t);
        if (cfg.nut_chemo_gain > 0.0) {
            float qg = float(cfg.nut_chemo_gain) * tanhf(raw[46]);
            ax += qg * g[0]; ay += qg * g[1];
        }
        if (cfg.morph_enabled && cfg.morph_chemo_gain > 0.0) {
            float mg = float(cfg.morph_chemo_gain) * tanhf(raw[47]);
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                float wk = mg * morph_cmd[k];
                ax += wk * g[2 + 2*k]; ay += wk * g[2 + 2*k + 1];
            }
        }
        float amag2 = ax * ax + ay * ay, ma = float(cfg.max_accel);
        if (amag2 > ma * ma && amag2 > 0.0f) { float sc = ma * rsqrtf(amag2); ax *= sc; ay *= sc; }

        float apx = 0.0f, apy = 0.0f;
        if (cfg.steric_mode == 1 || cfg.steric_mode == 3) {
            apx = -float(cfg.steric_force_gain) * g[18];
            apy = -float(cfg.steric_force_gain) * g[19];
        } else if (cfg.steric_mode == 2) {
            apx = hc_ax_a[s]; apy = hc_ay_a[s];
        }
        float agx = cfg.env_enabled ? float(cfg.gravity_x) : 0.0f;
        float agy = cfg.env_enabled ? float(cfg.gravity_y) : 0.0f;
        float ufx = cfg.fluid_enabled ? g[20] : 0.0f;
        float ufy = cfg.fluid_enabled ? g[21] : 0.0f;

        float gamma_eff = float(cfg.base_drag);
        if (cfg.overdamped) gamma_eff *= (1.0f + float(cfg.anchor_drag_gain) * act_anchor * act_anchor);
        float d_dec = (gamma_eff > 0.0f) ? expf(-gamma_eff * dt) : 1.0f;
        float f_coef = (gamma_eff > 1e-6f) ? (dev_expm1_neg_f(gamma_eff * dt) / gamma_eff) : dt;

        float vrx = d_dec * (ovx - ufx) + f_coef * (ax + apx + agx);
        float vry = d_dec * (ovy - ufy) + f_coef * (ay + apy + agy);
        float vpx = ufx + vrx, vpy = ufy + vry;
        float spd2 = vpx * vpx + vpy * vpy, ms = float(cfg.max_speed);
        if (spd2 > ms * ms && spd2 > 0.0f) {
            float sc = ms * rsqrtf(spd2); vpx *= sc; vpy *= sc;
            vrx = vpx - ufx; vry = vpy - ufy;
        }
        double cost_m = cfg.motion_cost_coeff * cfg.dt * double(vrx * vrx + vry * vry);
        float afford = 1.0f;
        if (cost_m > 0.0) {
            if (cost_m > budget) {
                afford = sqrtf(fmaxf(0.0f, float(budget / cost_m)));
                vrx *= afford; vry *= afford; vpx = ufx + vrx; vpy = ufy + vry;
            }
            budget = fmax(0.0, budget - cost_m);
        }
        if (cfg.fluid_enabled && cfg.fluid_react > 0.0) {
            float rc = -float(cfg.fluid_react) * afford * dt;
            BilinStencilV4 st = make_stencil_v4(ox, oy, gx, gy, inv_hx, inv_hy);
            int cidx[4]; float cw[4];
            cic_weights_v4(st, barrier, cidx, cw);
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                if (cw[j] > 0.0f) {
                    atomicAdd(&dep_all[size_t(DEP_IX_OFF) * cells + cidx[j]], rc * ax * cw[j]);
                    atomicAdd(&dep_all[size_t(DEP_IY_OFF) * cells + cidx[j]], rc * ay * cw[j]);
                }
            }
        }
        float vl = cfg.fluid_enabled ? (float(cfg.fluid_vort_turn) * 0.5f * g[22]) : 0.0f;
        nth = dev_rem_euclid_f(oth + dt * (tr * float(cfg.turn_rate_limit) + vl), V4_TAUF);

        float max_step = 0.4f * fminf(float(cfg.hx), float(cfg.hy));
        float dist = hypotf(vpx * dt, vpy * dt);
        int subs = (dist > max_step && max_step > 0.0f) ? min(32, int(ceilf(dist / max_step))) : 1;
        float dts = dt / float(subs);
        float rest = fminf(1.0f, fmaxf(0.0f, float(cfg.wall_restitution)));
        float cx = dev_rem_euclid_f(ox, ww), cy = dev_rem_euclid_f(oy, wh);
        float cvx = vpx, cvy = vpy;
        for (int stp = 0; stp < subs; ++stp) {
            float tx = dev_rem_euclid_f(cx + cvx * dts, ww);
            if (barrier[cell_of_pos_v4(tx, cy, gx, gy, inv_hx, inv_hy)] > 0.5f) cvx *= -rest; else cx = tx;
            float ty = dev_rem_euclid_f(cy + cvy * dts, wh);
            if (barrier[cell_of_pos_v4(cx, ty, gx, gy, inv_hx, inv_hy)] > 0.5f) cvy *= -rest; else cy = ty;
        }
        nx = cx; ny = cy; nvx = cvx; nvy = cvy;
    }

    // 4d. Bidirectional morphogen secretion + enzymatic clearing + protease nozzle
    double sig_paid = 0.0;
    if (budget > 0.0 && cfg.morph_enabled) {
        float max_m = float(cfg.morph_max_rate * cfg.dt);
        float max_c = float(cfg.morph_clear_rate * cfg.dt);
        BilinStencilV4 st = make_stencil_v4(nx, ny, gx, gy, inv_hx, inv_hy);
        int cidx[4]; float cw[4];
        cic_weights_v4(st, barrier, cidx, cw);
        for (int k = 0; k < 8 && budget > 0.0; ++k) {
            float cmd = morph_cmd[k];
            if (cmd > 0.02f && max_m > 0.0f) {
                double m_req = double(cmd) * double(max_m);
                double c_req = m_req * cfg.morph_sec_cost;
                double m_act = m_req;
                if (c_req > 0.0) {
                    double paid = fmin(budget, c_req);
                    budget = fmax(0.0, budget - paid);
                    if (paid <= 0.0) continue;
                    sig_paid += paid;
                    m_act = m_req * (paid / c_req);
                }
                #pragma unroll
                for (int j = 0; j < 4; ++j) if (cw[j] > 0.0f) atomicAdd(&dep_all[size_t(DEP_S_OFF + k) * cells + cidx[j]], float(m_act) * cw[j]);
            } else if (cmd < -0.02f && cfg.morph_bidirectional && max_c > 0.0f) {
                double e_req = double(-cmd) * double(max_c);
                double c_req = e_req * cfg.morph_clear_cost;
                double e_act = e_req;
                if (c_req > 0.0) {
                    double paid = fmin(budget, c_req);
                    budget = fmax(0.0, budget - paid);
                    if (paid <= 0.0) continue;
                    sig_paid += paid;
                    e_act = e_req * (paid / c_req);
                }
                #pragma unroll
                for (int j = 0; j < 4; ++j) if (cw[j] > 0.0f) atomicAdd(&dep_all[size_t(DEP_CLR_OFF + k) * cells + cidx[j]], float(e_act) * cw[j]);
            }
        }
    }

    if (budget > 0.0 && cfg.protease_enabled && act_lysis_gate > 0.5f && cfg.protease_max_rate > 0.0) {
        double strength = double(act_lysis_gate - 0.5f) * 2.0;
        double m_req = strength * cfg.protease_max_rate * cfg.dt;
        double c_req = m_req * cfg.protease_secretion_cost;
        double m_act = m_req;
        bool ok = true;
        if (c_req > 0.0) {
            double paid = fmin(budget, c_req);
            budget = fmax(0.0, budget - paid);
            if (paid <= 0.0) ok = false;
            else { sig_paid += paid; m_act = m_req * (paid / c_req); }
        }
        if (ok && m_act > 0.0) {
            float sn, cs; sincosf(nth, &sn, &cs);
            float jx = dev_rem_euclid_f(nx + 1.2f * cs, ww), jy = dev_rem_euclid_f(ny + 1.2f * sn, wh);
            float lx = nx, ly = ny;
            if (barrier[cell_of_pos_v4(jx, jy, gx, gy, inv_hx, inv_hy)] <= 0.5f) { lx = jx; ly = jy; }
            BilinStencilV4 st = make_stencil_v4(lx, ly, gx, gy, inv_hx, inv_hy);
            int cidx[4]; float cw[4];
            cic_weights_v4(st, barrier, cidx, cw);
            #pragma unroll
            for (int j = 0; j < 4; ++j) if (cw[j] > 0.0f) atomicAdd(&dep_all[size_t(DEP_PROT_OFF) * cells + cidx[j]], float(m_act) * cw[j]);
        }
    }
    if (sig_paid > 0.0) atomicAdd(&stats->signaling_flow, sig_paid);

    // 4e. Conserved emission + neural-directed lytic chemical emission at post-motion pos
    float emit_gate = dev_sigmoid_f(raw[12]);
    if (budget > 0.0 && emit_gate > float(cfg.emit_gate_thresh)) {
        float edir[8], nsq = 0.0f;
        #pragma unroll
        for (int k = 0; k < 8; ++k) { edir[k] = raw[13 + k]; nsq += edir[k] * edir[k]; }
        float norm = sqrtf(nsq);
        if (norm > float(cfg.emit_zero_dir)) {
            float inv = 1.0f / norm;
            #pragma unroll
            for (int k = 0; k < 8; ++k) edir[k] *= inv;
            double frac = fmin(1.0, fmax(0.0, double(dev_expm1_neg_f(float(cfg.emit_max_rate) * emit_gate * dt))));
            double paid = fmin(budget, budget * frac);
            budget = fmax(0.0, budget - paid);
            if (paid > 0.0) dep_conserved_v4_dev(dep_all, barrier, gx, gy, inv_hx, inv_hy, cells, nx, ny, float(paid * cfg.emit_transfer_eff), edir);
        }
    }
    if (budget > 0.0 && cfg.lysis_enabled && act_lysis_gate > 0.5f && cfg.lysis_rate > 0.0) {
        float strength = (act_lysis_gate - 0.5f) * 2.0f;
        double frac = fmin(1.0, fmax(0.0, double(dev_expm1_neg_f(float(cfg.lysis_rate) * strength * dt))));
        double paid = fmin(budget, budget * frac);
        budget = fmax(0.0, budget - paid);
        if (paid > 0.0) {
            float ldir[8], lx = nx, ly = ny;
            float sn, cs; sincosf(nth, &sn, &cs);
            float jx = dev_rem_euclid_f(nx + 1.4f * cs, ww), jy = dev_rem_euclid_f(ny + 1.4f * sn, wh);
            bool jet_ok = barrier[cell_of_pos_v4(jx, jy, gx, gy, inv_hx, inv_hy)] <= 0.5f;
            if (cfg.lysis_mode == 0) {
                if (jet_ok) { lx = jx; ly = jy; }
                float nsq = 0.0f;
                #pragma unroll
                for (int k = 0; k < 8; ++k) { ldir[k] = raw[22 + k]; nsq += ldir[k] * ldir[k]; }
                float nm = sqrtf(nsq);
                if (nm > float(cfg.emit_zero_dir)) {
                    float inv = 1.0f / nm;
                    #pragma unroll
                    for (int k = 0; k < 8; ++k) ldir[k] *= inv;
                } else {
                    ldir[0] = -committed_aff[1]; ldir[1] = committed_aff[0]; ldir[2] = -committed_aff[3]; ldir[3] = committed_aff[2];
                    ldir[4] = -committed_aff[5]; ldir[5] = committed_aff[4]; ldir[6] = -committed_aff[7]; ldir[7] = committed_aff[6];
                }
            } else if (cfg.lysis_mode == 2) {
                if (jet_ok) { lx = jx; ly = jy; }
                #pragma unroll
                for (int k = 0; k < 8; ++k) ldir[k] = committed_aff[k];
            } else {
                ldir[0] = -committed_aff[1]; ldir[1] = committed_aff[0]; ldir[2] = -committed_aff[3]; ldir[3] = committed_aff[2];
                ldir[4] = -committed_aff[5]; ldir[5] = committed_aff[4]; ldir[6] = -committed_aff[7]; ldir[7] = committed_aff[6];
            }
            dep_conserved_v4_dev(dep_all, barrier, gx, gy, inv_hx, inv_hy, cells, lx, ly, float(paid * cfg.lysis_eff), ldir);
        }
    }

    // 4f. Reproduction transaction (oriented budding + asymmetric epigenetic kick)
    uint64_t next_tick = cur_tick + 1ull;
    if (budget > 0.0 && cur_tick >= cd_a[s] && budget >= cfg.repro_min_parent_before) {
        float bprob = fminf(1.0f, fmaxf(0.0f, dev_expm1_neg_f(float(cfg.repro_max_rate) * dev_sigmoid_f(raw[30]) * dt)));
        if (bprob > 0.0f) {
            uint64_t oid = id_a[s];
            PhiloxBlockV4 bb = philox4x64_10_v4(cfg.seed, STREAM_BIRTH_V4, oid, cur_tick, make_lane_v4(10ull, 0ull), 0ull);
            if (half_open_unit_f_v4(bb.w[0]) < bprob) {
                double bmin = cfg.repro_min_frac, bmax = cfg.repro_max_frac;
                double beta = fmin(bmax, fmax(bmin, bmin + (bmax - bmin) * double(dev_sigmoid_f(raw[31]))));
                double avail_after = budget - cfg.birth_energy;
                double child_e = avail_after * beta;
                double parent_after = avail_after - child_e;
                if (avail_after > 0.0 && child_e >= cfg.repro_min_child && parent_after >= cfg.repro_min_parent_after) {
                    int32_t cur_top = *free_top;
                    bool got_slot = false;
                    int32_t popped_idx = 0;
                    while (cur_top > 0) {
                        int32_t old = atomicCAS(free_top, cur_top, cur_top - 1);
                        if (old == cur_top) { popped_idx = cur_top - 1; got_slot = true; break; }
                        cur_top = old;
                    }
                    if (!got_slot) {
                        atomicAdd(&stats->refused_births, 1u);
                    } else {
                        int32_t c_slot = free_stack[popped_idx];
                        int32_t q_idx = atomicAdd(d_birth_count, 1);
                        if (q_idx >= max_births_tick) {
                            int32_t dq = atomicAdd(d_dead_count, 1);
                            if (dq < cap) dead_queue[dq] = c_slot;
                            atomicAdd(&stats->refused_births, 1u);
                        } else {
                            double paid_tot = fmin(budget, cfg.birth_energy + child_e);
                            budget = fmax(0.0, budget - paid_tot);
                            double actual_ce = fmin(child_e, paid_tot);
                            uint64_t cid = uint64_t(atomicAdd(d_next_org_id, (unsigned long long)(id_stride)));
                            float bud_ang = cfg.oriented_budding
                                ? (nth + V4_PIF * tanhf(raw[32]))
                                : (half_open_unit_f_v4(bb.w[1]) * V4_TAUF);
                            float sn, cs; sincosf(bud_ang, &sn, &cs);
                            float cpx = dev_rem_euclid_f(nx + float(cfg.bud_offset_radius) * cs, ww);
                            float cpy = dev_rem_euclid_f(ny + float(cfg.bud_offset_radius) * sn, wh);
                            if (barrier[cell_of_pos_v4(cpx, cpy, gx, gy, inv_hx, inv_hy)] > 0.5f) { cpx = nx; cpy = ny; }

                            BirthReqV4& br = birth_queue[q_idx];
                            br.parent_slot = s;
                            br.child_slot = c_slot;
                            br.parent_id = oid;
                            br.child_id = cid;
                            br.lineage = lin_a[s];
                            br.generation = gen_a[s] + 1u;
                            br.birth_tick = next_tick;
                            br.cooldown_until = next_tick + cfg.cooldown_ticks;
                            br.phase = stable_phase_v4(cid, cfg.eval_interval);
                            br.px = double(cpx); br.py = double(cpy);
                            br.vx = double(nvx); br.vy = double(nvy);
                            br.heading = double(dev_rem_euclid_f(bud_ang, V4_TAUF));
                            br.energy = actual_ce;

                            float kick = cfg.recurrent_enabled ? (dev_sigmoid_f(raw[33]) * float(cfg.asym_div_kick)) : 0.0f;
                            const float* nr = next_rec_a + size_t(s) * 8;
                            const float* ek = epi_kick_a + size_t(s) * 8;
                            #pragma unroll
                            for (int k = 0; k < 8; ++k) {
                                float hk = cfg.recurrent_enabled ? nr[k] : 0.0f;
                                if (kick > 0.0f) hk = fminf(1.0f, fmaxf(-1.0f, hk + kick * ek[k]));
                                br.rec[k] = hk;
                            }
                            br.prev_anchor = act_anchor;
                            br.prev_immunity = act_imm;
                            br.prev_tj = act_tj;

                            cd_a[s] = next_tick + cfg.cooldown_ticks;
                            atomicAdd(&stats->births, 1u);
                        }
                    }
                }
            }
        }
    }

    // 4g. Exhaustion / death settlement vs live commit
    if (budget <= cfg.tiny_energy_threshold) {
        alive_a[s] = 0;
        int32_t dq = atomicAdd(d_dead_count, 1);
        if (dq < cap) dead_queue[dq] = s;
        atomicAdd(&stats->deaths, 1u);
    } else {
        px_a[s] = double(nx); py_a[s] = double(ny);
        vx_a[s] = double(nvx); vy_a[s] = double(nvy);
        heading_a[s] = double(nth);
        energy_a[s] = budget;
        dE_a[s] = (budget - e0) / cfg.dt;
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            aff_cur_a[size_t(s) * 8 + k] = committed_aff[k];
            rec_cur_a[size_t(s) * 8 + k] = next_rec_a[size_t(s) * 8 + k];
        }
        prev_anc_a[s] = act_anchor;
        prev_imm_a[s] = act_imm;
        prev_tj_a[s] = act_tj;
    }
}

// ---------------------------------------------------------------------------
// Phase 4h + 5: Deposits, Bidirectional Enzymatic Clearing, Cone, Births, Stats
// ---------------------------------------------------------------------------
__global__ void k_apply_deposits_clearing_cone_v4(
    float* __restrict__ next_field, const float* __restrict__ dep_all,
    int cells, V4SimConfig cfg
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= cells) return;
    if (next_field[size_t(PLANE_BARRIER) * cells + idx] > 0.5f) {
        next_field[idx] = 0.0f;
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            next_field[size_t(PLANE_MOMENT0 + k) * cells + idx] = 0.0f;
            next_field[size_t(PLANE_MORPH0 + k) * cells + idx] = 0.0f;
        }
        next_field[size_t(PLANE_PROTEASE) * cells + idx] = 0.0f;
        next_field[size_t(PLANE_UX) * cells + idx] = 0.0f;
        next_field[size_t(PLANE_UY) * cells + idx] = 0.0f;
        return;
    }

    float e = fmaxf(0.0f, next_field[idx] + dep_all[size_t(DEP_E_OFF) * cells + idx]);
    next_field[idx] = e;
    float m[8], nsq = 0.0f;
    #pragma unroll
    for (int k = 0; k < 8; ++k) {
        float mk = next_field[size_t(PLANE_MOMENT0 + k) * cells + idx] + dep_all[size_t(DEP_M_OFF + k) * cells + idx];
        m[k] = mk; nsq += mk * mk;
    }
    if (e <= 0.0f) {
        #pragma unroll
        for (int k = 0; k < 8; ++k) next_field[size_t(PLANE_MOMENT0 + k) * cells + idx] = 0.0f;
    } else {
        float norm = sqrtf(nsq);
        float sc = (norm > e) ? ((e / norm) * (1.0f - 4.0f * 1.1920929e-7f)) : 1.0f;
        #pragma unroll
        for (int k = 0; k < 8; ++k) next_field[size_t(PLANE_MOMENT0 + k) * cells + idx] = m[k] * sc;
    }

    bool bidir = cfg.morph_enabled && cfg.morph_bidirectional;
    #pragma unroll
    for (int k = 0; k < 8; ++k) {
        float sk = fmaxf(0.0f, next_field[size_t(PLANE_MORPH0 + k) * cells + idx] + dep_all[size_t(DEP_S_OFF + k) * cells + idx]);
        if (bidir) {
            float clr = fmaxf(0.0f, dep_all[size_t(DEP_CLR_OFF + k) * cells + idx]);
            if (clr > 0.0f) sk *= expf(-clr);
        }
        next_field[size_t(PLANE_MORPH0 + k) * cells + idx] = sk;
    }

    if (cfg.protease_enabled) {
        next_field[size_t(PLANE_PROTEASE) * cells + idx] =
            fmaxf(0.0f, next_field[size_t(PLANE_PROTEASE) * cells + idx] + dep_all[size_t(DEP_PROT_OFF) * cells + idx]);
    } else {
        next_field[size_t(PLANE_PROTEASE) * cells + idx] = 0.0f;
    }

    if (cfg.fluid_enabled) {
        float vx = next_field[size_t(PLANE_UX) * cells + idx] + dep_all[size_t(DEP_IX_OFF) * cells + idx];
        float vy = next_field[size_t(PLANE_UY) * cells + idx] + dep_all[size_t(DEP_IY_OFF) * cells + idx];
        float umax = float(cfg.fluid_max_speed), sq = vx * vx + vy * vy;
        if (sq > umax * umax && sq > 0.0f) { float sc = umax * rsqrtf(sq); vx *= sc; vy *= sc; }
        next_field[size_t(PLANE_UX) * cells + idx] = vx;
        next_field[size_t(PLANE_UY) * cells + idx] = vy;
    } else {
        next_field[size_t(PLANE_UX) * cells + idx] = 0.0f;
        next_field[size_t(PLANE_UY) * cells + idx] = 0.0f;
    }
}

__global__ void k_apply_births_warp_v4(
    const BirthReqV4* __restrict__ birth_queue, int n_births,
    uint8_t* __restrict__ alive_a, uint64_t* __restrict__ id_a, uint64_t* __restrict__ lin_a,
    uint32_t* __restrict__ gen_a, uint64_t* __restrict__ bt_a, uint64_t* __restrict__ cd_a,
    uint32_t* __restrict__ phase_a, uint8_t* __restrict__ held_valid_a,
    double* __restrict__ px_a, double* __restrict__ py_a,
    double* __restrict__ vx_a, double* __restrict__ vy_a,
    double* __restrict__ heading_a, double* __restrict__ energy_a, double* __restrict__ dE_a,
    float* __restrict__ aff_base_a, float* __restrict__ aff_cur_a,
    float* __restrict__ rec_cur_a, float* __restrict__ epi_kick_a,
    float* __restrict__ prev_anc_a, float* __restrict__ prev_imm_a, float* __restrict__ prev_tj_a,
    float* __restrict__ held_raw_a, __half* __restrict__ weights_a,
    uint64_t cur_tick, V4SimConfig cfg
) {
    int warp_id = threadIdx.x >> 5, lane = threadIdx.x & 31;
    int b_idx = blockIdx.x * 4 + warp_id;
    if (b_idx >= n_births) return;

    const BirthReqV4& br = birth_queue[b_idx];
    int ps = br.parent_slot, cs = br.child_slot;
    uint32_t P = cfg.total_params, H1 = cfg.h1, H2 = cfg.h2;
    __half* dst_w = weights_a + size_t(cs) * P;
    const __half* src_w = weights_a + size_t(ps) * P;

    if (cfg.variant == 3) {
        float sw0 = rsqrtf(128.0f), sw1 = rsqrtf(float(H1)), sw2 = rsqrtf(float(H2)), ser = 0.25f * rsqrtf(8.0f);
        for (uint32_t base = uint32_t(lane) * 4u; base < P; base += 128u) {
            PhiloxBlockV4 b = philox4x64_10_v4(cfg.seed, STREAM_FOUNDERS_V4, br.child_id, 0ull, make_lane_v4(2ull, 0ull), uint64_t(base >> 2));
            float n0, n1, n2, n3;
            box_muller_pair_v4(b.w[0], b.w[1], n0, n1);
            box_muller_pair_v4(b.w[2], b.w[3], n2, n3);
            float ns[4] = {n0, n1, n2, n3};
            #pragma unroll
            for (uint32_t j = 0; j < 4u; ++j) {
                uint32_t idx = base + j;
                if (idx >= P) break;
                float sc = (idx < cfg.b0_offset) ? sw0 : ((idx < cfg.w1_offset) ? 0.22f
                         : ((idx < cfg.b1_offset) ? sw1 : ((idx < cfg.w2_offset) ? 0.20f
                         : ((idx < cfg.b2_offset) ? sw2 : ((idx < cfg.ereg_offset) ? 0.15f : ser)))));
                dst_w[idx] = dev_clamp_h16(ns[j] * sc);
            }
        }
    } else {
        uint32_t words = P >> 1;
        uint32_t* dw32 = reinterpret_cast<uint32_t*>(dst_w);
        const uint32_t* sw32 = reinterpret_cast<const uint32_t*>(src_w);
        for (uint32_t wi = uint32_t(lane); wi < words; wi += 32u) dw32[wi] = sw32[wi];
    }
    __syncwarp();

    if (lane == 0) {
        float a_base[8], epi_k[8];
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            a_base[k] = aff_base_a[size_t(ps) * 8 + k];
            epi_k[k] = epi_kick_a[size_t(ps) * 8 + k];
        }

        if (cfg.variant == 3) {
            float nsq = 0.0f;
            for (int pp = 0; pp < 4; ++pp) {
                PhiloxBlockV4 b = philox4x64_10_v4(cfg.seed, STREAM_FOUNDERS_V4, br.child_id, 0ull, make_lane_v4(5ull, 0ull), uint64_t(pp));
                float z0, z1; box_muller_pair_v4(b.w[0], b.w[1], z0, z1);
                a_base[2*pp] = z0; a_base[2*pp+1] = z1; nsq += z0*z0 + z1*z1;
            }
            float inv = (nsq > 1e-12f) ? rsqrtf(nsq) : 0.0f;
            for (int k = 0; k < 8; ++k) a_base[k] = (inv > 0.0f) ? (a_base[k] * inv) : (k == 0 ? 1.0f : 0.0f);
            float esq = 0.0f;
            for (int pp = 0; pp < 4; ++pp) {
                PhiloxBlockV4 b = philox4x64_10_v4(cfg.seed, STREAM_FOUNDERS_V4, br.child_id, 0ull, make_lane_v4(8ull, 0ull), uint64_t(pp));
                float z0, z1; box_muller_pair_v4(b.w[0], b.w[1], z0, z1);
                epi_k[2*pp] = z0; epi_k[2*pp+1] = z1; esq += z0*z0 + z1*z1;
            }
            float einv = (esq > 1e-12f) ? rsqrtf(esq) : 0.0f;
            for (int k = 0; k < 8; ++k) epi_k[k] = (einv > 0.0f) ? (epi_k[k] * einv) : (k == 0 ? 1.0f : 0.0f);
        } else {
            float p_gen = fminf(1.0f, fmaxf(0.0f, float(cfg.genome_mut_prob)));
            float p_chem = fminf(1.0f, fmaxf(0.0f, float(cfg.chem_mut_prob)));
            bool do_gen = false, do_chem = false, do_epi = false;
            if (p_gen >= 1.0f && p_chem >= 1.0f) { do_gen = do_chem = do_epi = true; }
            else if (p_gen > 0.0f || p_chem > 0.0f) {
                PhiloxBlockV4 cg = philox4x64_10_v4(cfg.seed, STREAM_MUTATION_V4, br.parent_id, cur_tick, make_lane_v4(10ull, 0ull), 0ull);
                do_gen  = (p_gen >= 1.0f)  || (p_gen > 0.0f  && half_open_unit_f_v4(cg.w[0]) < p_gen);
                do_chem = (p_chem >= 1.0f) || (p_chem > 0.0f && half_open_unit_f_v4(cg.w[1]) < p_chem);
                do_epi  = (p_gen >= 1.0f)  || (p_gen > 0.0f  && half_open_unit_f_v4(cg.w[2]) < p_gen);
            }
            if (do_gen || do_chem || do_epi) {
                uint64_t draw_c = 0ull, lane_w = make_lane_v4(2ull, 0ull);
                if (cfg.variant != 2 && do_gen) {
                    if (cfg.mut_weight_prob > 0.0 && cfg.mut_weight_std > 0.0) {
                        uint32_t exp_cnt = uint32_t(fminf(64.0f, fmaxf(1.0f, rintf(float(cfg.mut_weight_prob * P)))));
                        float mws = float(cfg.mut_weight_std);
                        for (uint32_t m = 0; m < exp_cnt; ++m) {
                            PhiloxBlockV4 b = philox4x64_10_v4(cfg.seed, STREAM_MUTATION_V4, br.parent_id, cur_tick, lane_w, draw_c++);
                            uint32_t tgt = uint32_t(b.w[0] % uint64_t(P));
                            float z0, z1; box_muller_pair_v4(b.w[1], b.w[2], z0, z1);
                            dst_w[tgt] = dev_clamp_h16(__half2float(dst_w[tgt]) + z0 * mws);
                        }
                    }
                    float cstd = float(cfg.corr_std);
                    PhiloxBlockV4 gb = philox4x64_10_v4(cfg.seed, STREAM_MUTATION_V4, br.parent_id, cur_tick, lane_w, draw_c++);
                    if (cstd > 0.0f && half_open_unit_f_v4(gb.w[0]) < float(cfg.corr_neuron_prob)) {
                        if ((gb.w[2] & 1ull) == 0ull) {
                            uint32_t j = uint32_t(gb.w[1] % uint64_t(H1));
                            float sin_s = cstd * rsqrtf(128.0f) * 2.5f, sout_s = cstd * rsqrtf(float(H1)) * 2.0f;
                            for (uint32_t ii = 0; ii < 128u; ii += 4u) {
                                PhiloxBlockV4 b = philox4x64_10_v4(cfg.seed, STREAM_MUTATION_V4, br.parent_id, cur_tick, lane_w, draw_c++);
                                float n0, n1, n2, n3; box_muller_pair_v4(b.w[0], b.w[1], n0, n1); box_muller_pair_v4(b.w[2], b.w[3], n2, n3);
                                dst_w[j*128u + ii + 0u] = dev_clamp_h16(__half2float(dst_w[j*128u + ii + 0u]) + n0 * sin_s);
                                dst_w[j*128u + ii + 1u] = dev_clamp_h16(__half2float(dst_w[j*128u + ii + 1u]) + n1 * sin_s);
                                dst_w[j*128u + ii + 2u] = dev_clamp_h16(__half2float(dst_w[j*128u + ii + 2u]) + n2 * sin_s);
                                dst_w[j*128u + ii + 3u] = dev_clamp_h16(__half2float(dst_w[j*128u + ii + 3u]) + n3 * sin_s);
                            }
                            PhiloxBlockV4 bb = philox4x64_10_v4(cfg.seed, STREAM_MUTATION_V4, br.parent_id, cur_tick, lane_w, draw_c++);
                            float nb, nb2; box_muller_pair_v4(bb.w[0], bb.w[1], nb, nb2);
                            dst_w[cfg.b0_offset + j] = dev_clamp_h16(__half2float(dst_w[cfg.b0_offset + j]) + nb * cstd);
                            for (uint32_t k = 0; k < H2; k += 4u) {
                                PhiloxBlockV4 b = philox4x64_10_v4(cfg.seed, STREAM_MUTATION_V4, br.parent_id, cur_tick, lane_w, draw_c++);
                                float n0, n1, n2, n3; box_muller_pair_v4(b.w[0], b.w[1], n0, n1); box_muller_pair_v4(b.w[2], b.w[3], n2, n3);
                                float ns[4] = {n0, n1, n2, n3};
                                for (uint32_t d = 0; d < 4u && k + d < H2; ++d) {
                                    uint32_t sl = cfg.w1_offset + (k + d) * H1 + j;
                                    dst_w[sl] = dev_clamp_h16(__half2float(dst_w[sl]) + ns[d] * sout_s);
                                }
                            }
                        } else {
                            uint32_t k = uint32_t(gb.w[1] % uint64_t(H2));
                            float sin_s = cstd * rsqrtf(float(H1)) * 2.2f, sout_s = cstd * rsqrtf(float(H2)) * 2.0f;
                            for (uint32_t j = 0; j < H1; j += 4u) {
                                PhiloxBlockV4 b = philox4x64_10_v4(cfg.seed, STREAM_MUTATION_V4, br.parent_id, cur_tick, lane_w, draw_c++);
                                float n0, n1, n2, n3; box_muller_pair_v4(b.w[0], b.w[1], n0, n1); box_muller_pair_v4(b.w[2], b.w[3], n2, n3);
                                float ns[4] = {n0, n1, n2, n3};
                                for (uint32_t d = 0; d < 4u && j + d < H1; ++d) {
                                    uint32_t sl = cfg.w1_offset + k * H1 + j + d;
                                    dst_w[sl] = dev_clamp_h16(__half2float(dst_w[sl]) + ns[d] * sin_s);
                                }
                            }
                            PhiloxBlockV4 bb = philox4x64_10_v4(cfg.seed, STREAM_MUTATION_V4, br.parent_id, cur_tick, lane_w, draw_c++);
                            float nb, nb2; box_muller_pair_v4(bb.w[0], bb.w[1], nb, nb2);
                            dst_w[cfg.b1_offset + k] = dev_clamp_h16(__half2float(dst_w[cfg.b1_offset + k]) + nb * cstd);
                            for (uint32_t o = 0; o < 48u; o += 4u) {
                                PhiloxBlockV4 b = philox4x64_10_v4(cfg.seed, STREAM_MUTATION_V4, br.parent_id, cur_tick, lane_w, draw_c++);
                                float n0, n1, n2, n3; box_muller_pair_v4(b.w[0], b.w[1], n0, n1); box_muller_pair_v4(b.w[2], b.w[3], n2, n3);
                                float ns[4] = {n0, n1, n2, n3};
                                for (uint32_t d = 0; d < 4u; ++d) {
                                    uint32_t sl = cfg.w2_offset + (o + d) * H2 + k;
                                    dst_w[sl] = dev_clamp_h16(__half2float(dst_w[sl]) + ns[d] * sout_s);
                                }
                            }
                        }
                    }
                    PhiloxBlockV4 chb = philox4x64_10_v4(cfg.seed, STREAM_MUTATION_V4, br.parent_id, cur_tick, lane_w, draw_c++);
                    if (cstd > 0.0f && half_open_unit_f_v4(chb.w[0]) < float(cfg.corr_channel_prob)) {
                        uint32_t base_in = uint32_t(chb.w[1] % 32ull) * 4u, jp = uint32_t(chb.w[2] % uint64_t(H1));
                        PhiloxBlockV4 bg = philox4x64_10_v4(cfg.seed, STREAM_MUTATION_V4, br.parent_id, cur_tick, lane_w, draw_c++);
                        float n0, n1, n2, n3; box_muller_pair_v4(bg.w[0], bg.w[1], n0, n1); box_muller_pair_v4(bg.w[2], bg.w[3], n2, n3);
                        float ns[4] = {n0, n1, n2, n3};
                        for (uint32_t d = 0; d < 4u; ++d) {
                            uint32_t sl = jp * 128u + base_in + d;
                            dst_w[sl] = dev_clamp_h16(__half2float(dst_w[sl]) + ns[d] * cstd);
                        }
                    }
                    PhiloxBlockV4 erb = philox4x64_10_v4(cfg.seed, STREAM_MUTATION_V4, br.parent_id, cur_tick, lane_w, draw_c++);
                    if (cstd > 0.0f && half_open_unit_f_v4(erb.w[0]) < float(cfg.ereg_mut_prob)) {
                        uint32_t cp = uint32_t(erb.w[1] % 8ull);
                        float ser = cstd * rsqrtf(8.0f);
                        for (uint32_t pp = 0; pp < 4u; ++pp) {
                            PhiloxBlockV4 b = philox4x64_10_v4(cfg.seed, STREAM_MUTATION_V4, br.parent_id, cur_tick, lane_w, draw_c++);
                            float n0, n1; box_muller_pair_v4(b.w[0], b.w[1], n0, n1);
                            uint32_t s0 = cfg.ereg_offset + cp * 8u + 2u * pp;
                            dst_w[s0]      = dev_clamp_h16(__half2float(dst_w[s0])      + n0 * ser);
                            dst_w[s0 + 1u] = dev_clamp_h16(__half2float(dst_w[s0 + 1u]) + n1 * ser);
                        }
                    }
                }
                if (do_chem && cfg.chem_mut_std > 0.0) {
                    float csd = float(cfg.chem_mut_std), nsq = 0.0f;
                    for (int pp = 0; pp < 4; ++pp) {
                        PhiloxBlockV4 b = philox4x64_10_v4(cfg.seed, STREAM_MUTATION_V4, br.parent_id, cur_tick, lane_w, draw_c++);
                        float z0, z1; box_muller_pair_v4(b.w[0], b.w[1], z0, z1);
                        a_base[2*pp] += z0 * csd; a_base[2*pp+1] += z1 * csd;
                        nsq += a_base[2*pp]*a_base[2*pp] + a_base[2*pp+1]*a_base[2*pp+1];
                    }
                    float inv = (nsq > 1e-12f) ? rsqrtf(nsq) : 0.0f;
                    for (int k = 0; k < 8; ++k) a_base[k] = (inv > 0.0f) ? (a_base[k] * inv) : (k == 0 ? 1.0f : 0.0f);
                }
                if (do_epi && cfg.epi_bias_mut_std > 0.0) {
                    float esd = float(cfg.epi_bias_mut_std), esq = 0.0f;
                    for (int pp = 0; pp < 4; ++pp) {
                        PhiloxBlockV4 b = philox4x64_10_v4(cfg.seed, STREAM_MUTATION_V4, br.parent_id, cur_tick, lane_w, draw_c++);
                        float z0, z1; box_muller_pair_v4(b.w[0], b.w[1], z0, z1);
                        epi_k[2*pp] += z0 * esd; epi_k[2*pp+1] += z1 * esd;
                        esq += epi_k[2*pp]*epi_k[2*pp] + epi_k[2*pp+1]*epi_k[2*pp+1];
                    }
                    float einv = (esq > 1e-12f) ? rsqrtf(esq) : 0.0f;
                    for (int k = 0; k < 8; ++k) epi_k[k] = (einv > 0.0f) ? (epi_k[k] * einv) : (k == 0 ? 1.0f : 0.0f);
                }
            }
        }

        id_a[cs] = br.child_id; lin_a[cs] = br.lineage; gen_a[cs] = br.generation;
        bt_a[cs] = br.birth_tick; cd_a[cs] = br.cooldown_until;
        phase_a[cs] = br.phase; held_valid_a[cs] = 0;
        px_a[cs] = br.px; py_a[cs] = br.py; vx_a[cs] = br.vx; vy_a[cs] = br.vy;
        heading_a[cs] = br.heading; energy_a[cs] = br.energy; dE_a[cs] = 0.0;
        prev_anc_a[cs] = br.prev_anchor; prev_imm_a[cs] = br.prev_immunity; prev_tj_a[cs] = br.prev_tj;
        for (int k = 0; k < V4_RAW_OUT_LEN; ++k) held_raw_a[size_t(cs) * V4_RAW_OUT_LEN + k] = 0.0f;
        float c_aff[8];
        compute_expressed_affinity_v4(a_base, dst_w + cfg.ereg_offset, br.rec,
                                      cfg.metabolic_differentiation, float(cfg.epi_modulation_strength), c_aff);
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            aff_base_a[size_t(cs) * 8 + k] = a_base[k];
            aff_cur_a[size_t(cs) * 8 + k] = c_aff[k];
            rec_cur_a[size_t(cs) * 8 + k] = br.rec[k];
            epi_kick_a[size_t(cs) * 8 + k] = epi_k[k];
        }
        alive_a[cs] = 1;
    }
}

__global__ void k_reclaim_dead_slots_v4(int32_t* __restrict__ free_stack, const int32_t* __restrict__ free_top, const int32_t* __restrict__ dead_queue, int n_dead, int cap) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int base = *free_top;
    if (i < n_dead && base + i < cap) free_stack[base + i] = dead_queue[i];
}

__global__ void k_finalize_free_top_v4(int32_t* __restrict__ free_top, int n_dead, int cap) {
    if (threadIdx.x == 0 && blockIdx.x == 0) *free_top = min(cap, *free_top + n_dead);
}

__global__ void k_reduce_field_stats_v4(const float* __restrict__ field, const float* __restrict__ vort, int cells, TickStatsDevV4* __restrict__ stats) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    double fe = 0.0, vsq = 0.0, mm = 0.0, pm = 0.0;
    uint32_t fc = 0;
    if (idx < cells && field[size_t(PLANE_BARRIER) * cells + idx] <= 0.5f) {
        fc = 1;
        fe = double(field[idx]);
        double v = double(vort[idx]);
        vsq = v * v;
        #pragma unroll
        for (int k = 0; k < 8; ++k) mm += double(field[size_t(PLANE_MORPH0 + k) * cells + idx]);
        pm = double(field[size_t(PLANE_PROTEASE) * cells + idx]);
    }
    for (int off = 16; off > 0; off >>= 1) {
        fe  += __shfl_down_sync(0xffffffffu, fe, off);
        vsq += __shfl_down_sync(0xffffffffu, vsq, off);
        mm  += __shfl_down_sync(0xffffffffu, mm, off);
        pm  += __shfl_down_sync(0xffffffffu, pm, off);
        fc  += __shfl_down_sync(0xffffffffu, fc, off);
    }
    if ((threadIdx.x & 31) == 0 && fc > 0) {
        atomicAdd(&stats->field_energy, fe);
        atomicAdd(&stats->vort_sq_sum, vsq);
        atomicAdd(&stats->morph_mass_sum, mm);
        atomicAdd(&stats->protease_mass_sum, pm);
        atomicAdd(&stats->fluid_cells, fc);
    }
}

__global__ void k_reduce_org_stats_active_v4(
    const int32_t* __restrict__ active_slots, int n_active,
    const double* __restrict__ energy_a,
    const float* __restrict__ rec_a,
    const float* __restrict__ aff_base_a, const float* __restrict__ aff_cur_a,
    const float* __restrict__ anc_a, const float* __restrict__ imm_a, const float* __restrict__ tj_a,
    TickStatsDevV4* __restrict__ stats
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    double oe = 0.0, dv = 0.0, an = 0.0, im = 0.0, tj = 0.0;
    double es[8] = {0}, eq[8] = {0};
    uint32_t lc = 0;
    if (i < n_active) {
        int s = active_slots[i];
        lc = 1;
        oe = energy_a[s];
        double dsq = 0.0;
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            double h = double(rec_a[size_t(s) * 8 + k]);
            es[k] = h; eq[k] = h * h;
            double d = double(aff_cur_a[size_t(s) * 8 + k]) - double(aff_base_a[size_t(s) * 8 + k]);
            dsq += d * d;
        }
        dv = sqrt(dsq);
        an = double(anc_a[s]); im = double(imm_a[s]); tj = double(tj_a[s]);
    }
    for (int off = 16; off > 0; off >>= 1) {
        oe += __shfl_down_sync(0xffffffffu, oe, off);
        dv += __shfl_down_sync(0xffffffffu, dv, off);
        an += __shfl_down_sync(0xffffffffu, an, off);
        im += __shfl_down_sync(0xffffffffu, im, off);
        tj += __shfl_down_sync(0xffffffffu, tj, off);
        lc += __shfl_down_sync(0xffffffffu, lc, off);
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            es[k] += __shfl_down_sync(0xffffffffu, es[k], off);
            eq[k] += __shfl_down_sync(0xffffffffu, eq[k], off);
        }
    }
    if ((threadIdx.x & 31) == 0 && lc > 0) {
        atomicAdd(&stats->org_energy, oe);
        atomicAdd(&stats->epi_div_sum, dv);
        atomicAdd(&stats->anchor_sum, an);
        atomicAdd(&stats->immunity_sum, im);
        atomicAdd(&stats->tj_sum, tj);
        atomicAdd(&stats->live_count, lc);
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            atomicAdd(&stats->epi_sum[k], es[k]);
            atomicAdd(&stats->epi_sq[k], eq[k]);
        }
    }
}
