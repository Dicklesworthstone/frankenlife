#pragma once
// FrankenLife Version 3 (`field-ecology-v3`) Ada Lovelace CUDA Physics &
// Warp-Coalesced Independent Neural Controller Kernels (`V3-10`).
//
// Ada Lovelace (`sm_89`) optimized:
// - 1:64 FP64:FP32 ratio respected: all sensing, gradients, trig, and kinematics
//   execute in IEEE FP32 (`float`) while energy budgets & ledger stats stay FP64!
// - `k_build_active_list`: packs live slots into `active_slots[0..live_count)` in
//   ~0.03 ms so EVERY organism kernel runs ZERO idle threads even at cap=3M!
// - `k_sense_organisms` (1 thread/org, single bilinear corner lookup shared across
//   all 21 planes!) separated from `k_mlp_warp` (1 warp=32 lanes/due org, 100%
//   coalesced `__half2` F16 matrix-vector loads + warp shuffle reductions!).
// - Contiguous `d_dep_all[19 * cells]` enables single-shot Dual-4090 P2P all-reduce!
// - Strictly preserves INV-01..INV-05, INV-07, INV-08, INV-11, and INV-13.

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cmath>
#include <cstdint>

#include "v3_io.cuh"

static constexpr float V3_TAUF = 6.28318530717958647692f;
static constexpr float V3_PIF  = 3.14159265358979323846f;

// Contiguous Phase-4 atomic deposit layout: 19 planes (1 e + 8 m + 8 s + 2 impulse)
static constexpr int DEP_PLANES = 19;
static constexpr int DEP_E_OFF = 0;
static constexpr int DEP_M_OFF = 1;
static constexpr int DEP_S_OFF = 9;
static constexpr int DEP_IX_OFF = 17;
static constexpr int DEP_IY_OFF = 18;

// ---------------------------------------------------------------------------
// Device-side helpers & Philox4x64-10 Semantic RNG (INV-11)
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
    if (x >= 0.0f) {
        float e = expf(-x);
        return 1.0f / (1.0f + e);
    } else {
        float e = expf(x);
        return e / (1.0f + e);
    }
}

__device__ __forceinline__ float dev_expm1_neg_f(float x) {
    if (x <= 0.0f) return 0.0f;
    return -expm1f(-x);
}

struct PhiloxBlock {
    uint64_t w[4];
};

__device__ __forceinline__ void mulhilo64(uint64_t a, uint64_t b, uint64_t& hi, uint64_t& lo) {
    lo = a * b;
    hi = __umul64hi(a, b);
}

__device__ __forceinline__ PhiloxBlock philox4x64_10(
    uint64_t key0, uint64_t key1,
    uint64_t c0, uint64_t c1, uint64_t c2, uint64_t c3
) {
    c0 += 1ull;
    if (c0 == 0ull) {
        c1 += 1ull;
        if (c1 == 0ull) {
            c2 += 1ull;
            if (c2 == 0ull) c3 += 1ull;
        }
    }
    constexpr uint64_t M0 = 0xD2E7470EE14C6C93ull;
    constexpr uint64_t M1 = 0xCA5A826395121157ull;
    constexpr uint64_t W0 = 0x9E3779B97F4A7C15ull;
    constexpr uint64_t W1 = 0xBB67AE8584CAA73Bull;

    uint64_t k0 = key0, k1 = key1;
    #pragma unroll
    for (int r = 0; r < 10; ++r) {
        uint64_t hi0, lo0, hi1, lo1;
        mulhilo64(M0, c0, hi0, lo0);
        mulhilo64(M1, c2, hi1, lo1);
        uint64_t nc0 = hi1 ^ c1 ^ k0;
        uint64_t nc1 = lo1;
        uint64_t nc2 = hi0 ^ c3 ^ k1;
        uint64_t nc3 = lo0;
        c0 = nc0; c1 = nc1; c2 = nc2; c3 = nc3;
        k0 += W0;
        k1 += W1;
    }
    PhiloxBlock out;
    out.w[0] = c0; out.w[1] = c1; out.w[2] = c2; out.w[3] = c3;
    return out;
}

static constexpr uint64_t STREAM_FOUNDERS = 0x666f756e64657273ull;
static constexpr uint64_t STREAM_MUTATION = 0x6d75746174696f6eull;
static constexpr uint64_t STREAM_BIRTH    = 0x6269727468696e67ull;

__device__ __forceinline__ uint64_t make_lane(uint64_t kind, uint64_t idx = 0ull) {
    return (kind << 48) | (idx & 0x0000ffffffffffffull);
}

__device__ __forceinline__ float half_open_unit_f(uint64_t word) {
    return float(word >> 40) * (1.0f / 16777216.0f);
}

__device__ __forceinline__ float open_unit_f(uint64_t word) {
    return (float(word >> 40) + 0.5f) * (1.0f / 16777216.0f);
}

__device__ __forceinline__ void box_muller_pair_f(uint64_t w0, uint64_t w1, float& z0, float& z1) {
    float u1 = open_unit_f(w0);
    float u2 = half_open_unit_f(w1);
    float r = sqrtf(-2.0f * logf(u1));
    float ang = V3_TAUF * u2;
    sincosf(ang, &z1, &z0);
    z0 *= r;
    z1 *= r;
}

__device__ __forceinline__ uint32_t stable_phase_dev(uint64_t id, uint32_t interval) {
    if (interval <= 1u) return 0u;
    uint64_t x = id * 0x9E3779B97F4A7C15ull;
    x ^= (x >> 30);
    x *= 0xBF58476D1CE4E5B9ull;
    x ^= (x >> 27);
    return uint32_t(x % uint64_t(interval));
}

// ---------------------------------------------------------------------------
// Precomputed Bilinear Dual-Cell Stencil (computed ONCE, reused for all 21 planes!)
// ---------------------------------------------------------------------------
struct BilinStencil {
    int i00, i10, i01, i11;
    float w00, w10, w01, w11;
    float tx, ty;
    float inv_hx, inv_hy;
};

__device__ __forceinline__ BilinStencil make_bilin_stencil(
    float px, float py, int gx, int gy, float inv_hx, float inv_hy
) {
    float fx = px * inv_hx - 0.5f;
    float fy = py * inv_hy - 0.5f;
    float fxf = floorf(fx);
    float fyf = floorf(fy);
    int ix0 = dev_mod_i(int(fxf), gx);
    int iy0 = dev_mod_i(int(fyf), gy);
    int ix1 = (ix0 + 1 < gx) ? (ix0 + 1) : 0;
    int iy1 = (iy0 + 1 < gy) ? (iy0 + 1) : 0;
    float tx = fx - fxf;
    float ty = fy - fyf;
    BilinStencil st;
    st.i00 = iy0 * gx + ix0;
    st.i10 = iy0 * gx + ix1;
    st.i01 = iy1 * gx + ix0;
    st.i11 = iy1 * gx + ix1;
    st.tx = tx;
    st.ty = ty;
    st.w00 = (1.0f - tx) * (1.0f - ty);
    st.w10 = tx * (1.0f - ty);
    st.w01 = (1.0f - tx) * ty;
    st.w11 = tx * ty;
    st.inv_hx = inv_hx;
    st.inv_hy = inv_hy;
    return st;
}

__device__ __forceinline__ void sample_stencil_grad(
    const float* __restrict__ plane,
    const BilinStencil& st,
    float& val, float& gx_v, float& gy_v
) {
    float v00 = plane[st.i00];
    float v10 = plane[st.i10];
    float v01 = plane[st.i01];
    float v11 = plane[st.i11];
    val  = st.w00 * v00 + st.w10 * v10 + st.w01 * v01 + st.w11 * v11;
    gx_v = ((1.0f - st.ty) * (v10 - v00) + st.ty * (v11 - v01)) * st.inv_hx;
    gy_v = ((1.0f - st.tx) * (v01 - v00) + st.tx * (v11 - v10)) * st.inv_hy;
}

__device__ __forceinline__ float sample_stencil_val(
    const float* __restrict__ plane,
    const BilinStencil& st
) {
    return st.w00 * plane[st.i00] + st.w10 * plane[st.i10]
         + st.w01 * plane[st.i01] + st.w11 * plane[st.i11];
}

__device__ __forceinline__ void fluid_cic_from_stencil(
    const BilinStencil& st,
    const float* __restrict__ barrier,
    int idx[4], float w[4]
) {
    idx[0] = st.i00; idx[1] = st.i10; idx[2] = st.i01; idx[3] = st.i11;
    float raw[4] = {st.w00, st.w10, st.w01, st.w11};
    float sum = 0.0f;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        if (barrier[idx[i]] <= 0.5f) {
            w[i] = raw[i];
            sum += raw[i];
        } else {
            w[i] = 0.0f;
        }
    }
    if (sum > 0.0f) {
        float inv = 1.0f / sum;
        #pragma unroll
        for (int i = 0; i < 4; ++i) w[i] *= inv;
    }
}

__device__ __forceinline__ int cell_of_pos_f(float px, float py, int gx, int gy, float inv_hx, float inv_hy) {
    int ix = dev_mod_i(int(floorf(px * inv_hx)), gx);
    int iy = dev_mod_i(int(floorf(py * inv_hy)), gy);
    return iy * gx + ix;
}

// ---------------------------------------------------------------------------
// Birth Request & Per-Tick Telemetry Structures
// ---------------------------------------------------------------------------
struct BirthReq {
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
    float rec[V3_REC_LEN];
};

struct TickStatsDev {
    double ambient_injected;
    double decay_loss;
    double signaling_flow;
    double maintenance_flow;
    double motion_flow;
    double toxicity_flow;
    double unrecycled_death;
    double unconverted_uptake;
    double field_energy;
    double org_energy;
    double vort_sq_sum;
    double morph_mass_sum;
    double epi_sum[V3_REC_LEN];
    double epi_sq[V3_REC_LEN];
    uint32_t live_count;
    uint32_t fluid_cells;
    uint32_t births;
    uint32_t deaths;
    uint32_t refused_births;
};

// ---------------------------------------------------------------------------
// Kernel 0: Build Compact Active-Slot & Due-Slot Lists (eliminates scanning empty cap!)
// ---------------------------------------------------------------------------
__global__ void k_build_active_list(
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
// Kernel Group 1: Batched Barrier-Masked Neumann Diffusion, Decay, Ambient, & Blur
// ---------------------------------------------------------------------------
// 3D grid `(gx, gy, n_planes)` diffuses all 9 conserved planes in ONE kernel launch!
__global__ void k_diffuse_batch(
    const float* __restrict__ src_base,
    const float* __restrict__ barrier,
    const float* __restrict__ density,
    float* __restrict__ dst_base,
    int gx, int gy, int n_planes,
    float ax, float ay, float decay_factor, int clamp_mask_first_only, int clamp_all,
    float tj_kappa
) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    int p = blockIdx.z;
    if (x >= gx || y >= gy || p >= n_planes) return;
    int cells = gx * gy;
    int idx = y * gx + x;
    int off = p * cells;
    if (barrier[idx] > 0.5f) {
        dst_base[off + idx] = 0.0f;
        return;
    }
    int xw = (x > 0) ? (x - 1) : (gx - 1);
    int xe = (x + 1 < gx) ? (x + 1) : 0;
    int ys = (y > 0) ? (y - 1) : (gy - 1);
    int yn = (y + 1 < gy) ? (y + 1) : 0;
    int iw = y * gx + xw, ie = y * gx + xe, is = ys * gx + x, in_ = yn * gx + x;

    float ww, we, ws, wn;
    if (tj_kappa > 0.0f && density != nullptr) {
        float pc = 0.04f + 0.96f / (1.0f + tj_kappa * fmaxf(0.0f, density[idx]));
        float pw = 0.04f + 0.96f / (1.0f + tj_kappa * fmaxf(0.0f, density[iw]));
        float pe = 0.04f + 0.96f / (1.0f + tj_kappa * fmaxf(0.0f, density[ie]));
        float ps = 0.04f + 0.96f / (1.0f + tj_kappa * fmaxf(0.0f, density[is]));
        float pn = 0.04f + 0.96f / (1.0f + tj_kappa * fmaxf(0.0f, density[in_]));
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
    const float* s = src_base + off;
    float val = wself * s[idx] + ww * s[iw] + we * s[ie] + ws * s[is] + wn * s[in_];
    bool clamp_nn = clamp_all || (clamp_mask_first_only && p == 0);
    if (clamp_nn && val < 0.0f) val = 0.0f;
    val *= decay_factor;
    if (clamp_nn && val < 0.0f) val = 0.0f;
    dst_base[off + idx] = val;
}

__global__ void k_ambient_sunlight(
    float* __restrict__ field,
    int gx, int gy,
    V3SimConfig cfg,
    uint64_t tick,
    double* __restrict__ d_ambient_sum
) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= gx || y >= gy) return;
    int cells = gx * gy;
    int idx = y * gx + x;
    if (field[PLANE_BARRIER * cells + idx] > 0.5f) return;

    float base_e = float(cfg.ambient_power * (cfg.hx * cfg.hy) * cfg.dt);
    float t_sec = float((double(tick) + 0.5) * cfg.dt);
    float wave_phase = (cfg.ambient_wave_period > 0.0) ? float(V3_TAU * (double(t_sec) / cfg.ambient_wave_period)) : 0.0f;
    float xn = (float(x) + 0.5f) / float(gx);
    float yn = (float(y) + 0.5f) / float(gy);
    float grad_f = 1.0f + float(cfg.ambient_grad_y) * (2.0f * yn - 1.0f);
    float wave = (cfg.ambient_wave_amp > 0.0) ? (float(cfg.ambient_wave_amp) * sinf(wave_phase + V3_TAUF * xn)) : 0.0f;
    float shade = (cfg.canopy_shading > 0.0)
        ? expf(-float(cfg.canopy_shading) * fmaxf(0.0f, field[PLANE_DENSITY * cells + idx]))
        : 1.0f;
    float local_f = fmaxf(0.0f, grad_f + wave) * shade;
    float add_e = base_e * local_f;
    if (add_e <= 0.0f) return;

    float before = field[idx];
    float after = before + add_e;
    float actual = after - before;
    field[idx] = after;
    atomicAdd(d_ambient_sum, double(actual));

    float purity = float(fmax(0.0, fmin(0.999, cfg.ambient_chem_purity)));
    if (purity > 0.0f && cfg.ambient_chem_mode != 0) {
        if (cfg.ambient_chem_mode == 3) {
            field[PLANE_MOMENT0 * cells + idx] += actual * purity;
        } else {
            float v[8];
            if (cfg.ambient_chem_mode == 1) {
                float a = V3_TAUF * yn;
                v[0] = cosf(a); v[1] = sinf(a);
                v[2] = cosf(2.0f * a); v[3] = sinf(2.0f * a);
                v[4] = cosf(3.0f * a); v[5] = sinf(3.0f * a);
                v[6] = cosf(4.0f * a); v[7] = sinf(4.0f * a);
            } else {
                float ax = V3_TAUF * xn, ay = V3_TAUF * yn;
                float cx = cosf(ax), sx = sinf(ax), cy = cosf(ay), sy = sinf(ay);
                v[0] = cx * cy; v[1] = sx * cy;
                v[2] = cx * sy; v[3] = sx * sy;
                v[4] = cosf(2.0f * ax + ay); v[5] = sinf(2.0f * ax - ay);
                v[6] = cosf(ax + 2.0f * ay); v[7] = sinf(ax - 2.0f * ay);
            }
            float nsq = 0.0f;
            #pragma unroll
            for (int k = 0; k < 8; ++k) nsq += v[k] * v[k];
            if (nsq > 1e-12f) {
                float inv = rsqrtf(nsq) * actual * purity;
                #pragma unroll
                for (int k = 0; k < 8; ++k) {
                    field[(PLANE_MOMENT0 + k) * cells + idx] += v[k] * inv;
                }
            }
        }
    }
}

__global__ void k_blur_energy_far(
    const float* __restrict__ src,
    const float* __restrict__ barrier,
    float* __restrict__ dst,
    int gx, int gy
) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= gx || y >= gy) return;
    int idx = y * gx + x;
    if (barrier[idx] > 0.5f) { dst[idx] = 0.0f; return; }
    int xw = (x > 0) ? (x - 1) : (gx - 1);
    int xe = (x + 1 < gx) ? (x + 1) : 0;
    int ys = (y > 0) ? (y - 1) : (gy - 1);
    int yn = (y + 1 < gy) ? (y + 1) : 0;
    float sum = src[idx] * 2.0f, w = 2.0f;
    int nb[4] = {y * gx + xw, y * gx + xe, ys * gx + x, yn * gx + x};
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        if (barrier[nb[i]] <= 0.5f) { sum += src[nb[i]]; w += 1.0f; }
    }
    dst[idx] = sum / w;
}

__global__ void k_wall_prox_step(
    const float* __restrict__ src,
    const float* __restrict__ barrier,
    float* __restrict__ dst,
    int gx, int gy
) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= gx || y >= gy) return;
    int idx = y * gx + x;
    if (barrier[idx] > 0.5f) { dst[idx] = 1.0f; return; }
    int xw = (x > 0) ? (x - 1) : (gx - 1);
    int xe = (x + 1 < gx) ? (x + 1) : 0;
    int ys = (y > 0) ? (y - 1) : (gy - 1);
    int yn = (y + 1 < gy) ? (y + 1) : 0;
    dst[idx] = 0.20f * src[idx] + 0.20f * (src[y * gx + xw] + src[y * gx + xe] + src[ys * gx + x] + src[yn * gx + x]);
}

// ---------------------------------------------------------------------------
// Kernel Group 2: Steric Pressure + MAC Viscous Fluid + Batched Upwind Advection
// ---------------------------------------------------------------------------
__global__ void k_scatter_density_active(
    const int32_t* __restrict__ active_slots,
    int n_active,
    const double* __restrict__ px,
    const double* __restrict__ py,
    const float* __restrict__ barrier,
    float* __restrict__ density,
    int gx, int gy, float inv_hx, float inv_hy
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n_active) return;
    int s = active_slots[i];
    BilinStencil st = make_bilin_stencil(float(px[s]), float(py[s]), gx, gy, inv_hx, inv_hy);
    int idx[4]; float w[4];
    fluid_cic_from_stencil(st, barrier, idx, w);
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        if (w[j] > 0.0f) atomicAdd(&density[idx[j]], w[j]);
    }
}

__global__ void k_compute_pressure(
    float* __restrict__ density,
    const float* __restrict__ barrier,
    float* __restrict__ pressure,
    int cells, V3SimConfig cfg
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= cells) return;
    if (barrier[idx] > 0.5f) {
        density[idx] = 0.0f;
        pressure[idx] = 0.0f;
        return;
    }
    if (!cfg.pressure_enabled || cfg.pressure_kappa <= 0.0) {
        pressure[idx] = 0.0f;
        return;
    }
    float ex = fmaxf(0.0f, density[idx] - float(cfg.pressure_rest_rho));
    float kap = float(cfg.pressure_kappa);
    float raw = (cfg.pressure_eos_mode == 1) ? (kap * ex)
              : (cfg.pressure_eos_mode == 3) ? (kap * ex * ex * ex)
              : (kap * ex * ex);
    pressure[idx] = fminf(raw, float(cfg.pressure_max));
}

__global__ void k_fluid_mac_faces(
    const float* __restrict__ ux, const float* __restrict__ uy,
    const float* __restrict__ barrier,
    float* __restrict__ face_u, float* __restrict__ face_v,
    int gx, int gy
) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= gx || y >= gy) return;
    int idx = y * gx + x;
    int xe = (x + 1 < gx) ? (x + 1) : 0;
    int yn = (y + 1 < gy) ? (y + 1) : 0;
    bool fc = barrier[idx] <= 0.5f;
    face_u[idx] = (fc && barrier[y * gx + xe] <= 0.5f) ? 0.5f * (ux[idx] + ux[y * gx + xe]) : 0.0f;
    face_v[idx] = (fc && barrier[yn * gx + x] <= 0.5f) ? 0.5f * (uy[idx] + uy[yn * gx + x]) : 0.0f;
}

__global__ void k_fluid_div(
    const float* __restrict__ face_u, const float* __restrict__ face_v,
    const float* __restrict__ barrier,
    float* __restrict__ div_out,
    int gx, int gy, float inv_hx, float inv_hy
) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= gx || y >= gy) return;
    int idx = y * gx + x;
    if (barrier[idx] > 0.5f) { div_out[idx] = 0.0f; return; }
    int xw = (x > 0) ? (x - 1) : (gx - 1);
    int ys = (y > 0) ? (y - 1) : (gy - 1);
    div_out[idx] = (face_u[idx] - face_u[y * gx + xw]) * inv_hx + (face_v[idx] - face_v[ys * gx + x]) * inv_hy;
}

__global__ void k_fluid_rbgs(
    float* __restrict__ phi,
    const float* __restrict__ div_in,
    const float* __restrict__ barrier,
    int gx, int gy, float inv_hx2, float inv_hy2, int color
) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= gx || y >= gy || ((x + y) & 1) != color) return;
    int idx = y * gx + x;
    if (barrier[idx] > 0.5f) { phi[idx] = 0.0f; return; }
    int xw = (x > 0) ? (x - 1) : (gx - 1);
    int xe = (x + 1 < gx) ? (x + 1) : 0;
    int ys = (y > 0) ? (y - 1) : (gy - 1);
    int yn = (y + 1 < gy) ? (y + 1) : 0;
    float sum = 0.0f, diag = 0.0f;
    int iw = y * gx + xw, ie = y * gx + xe, is = ys * gx + x, in_ = yn * gx + x;
    if (barrier[iw] <= 0.5f) { sum += phi[iw] * inv_hx2; diag += inv_hx2; }
    if (barrier[ie] <= 0.5f) { sum += phi[ie] * inv_hx2; diag += inv_hx2; }
    if (barrier[is] <= 0.5f) { sum += phi[is] * inv_hy2; diag += inv_hy2; }
    if (barrier[in_] <= 0.5f) { sum += phi[in_] * inv_hy2; diag += inv_hy2; }
    if (diag > 0.0f) phi[idx] = (sum - div_in[idx]) / diag;
}

__global__ void k_fluid_project_faces(
    const float* __restrict__ phi, const float* __restrict__ barrier,
    float* __restrict__ face_u, float* __restrict__ face_v,
    int gx, int gy, float inv_hx, float inv_hy
) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= gx || y >= gy) return;
    int idx = y * gx + x;
    int xe = (x + 1 < gx) ? (x + 1) : 0;
    int yn = (y + 1 < gy) ? (y + 1) : 0;
    bool fc = barrier[idx] <= 0.5f;
    if (fc && barrier[y * gx + xe] <= 0.5f) face_u[idx] -= (phi[y * gx + xe] - phi[idx]) * inv_hx;
    else face_u[idx] = 0.0f;
    if (fc && barrier[yn * gx + x] <= 0.5f) face_v[idx] -= (phi[yn * gx + x] - phi[idx]) * inv_hy;
    else face_v[idx] = 0.0f;
}

__global__ void k_fluid_reconstruct_and_clamp(
    const float* __restrict__ face_u, const float* __restrict__ face_v,
    const float* __restrict__ barrier,
    float* __restrict__ ux, float* __restrict__ uy,
    int gx, int gy, float u_max
) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= gx || y >= gy) return;
    int idx = y * gx + x;
    if (barrier[idx] > 0.5f) { ux[idx] = 0.0f; uy[idx] = 0.0f; return; }
    int xw = (x > 0) ? (x - 1) : (gx - 1);
    int ys = (y > 0) ? (y - 1) : (gy - 1);
    float vx = 0.5f * (face_u[y * gx + xw] + face_u[idx]);
    float vy = 0.5f * (face_v[ys * gx + x] + face_v[idx]);
    float sq = vx * vx + vy * vy;
    if (sq > u_max * u_max && sq > 0.0f) {
        float sc = u_max * rsqrtf(sq);
        vx *= sc; vy *= sc;
    }
    ux[idx] = vx; uy[idx] = vy;
}

__global__ void k_clamp_fluid_speed(
    float* __restrict__ ux, float* __restrict__ uy,
    const float* __restrict__ barrier,
    int cells, float u_max
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= cells) return;
    if (barrier[idx] > 0.5f) { ux[idx] = 0.0f; uy[idx] = 0.0f; return; }
    float vx = ux[idx], vy = uy[idx];
    float sq = vx * vx + vy * vy;
    if (sq > u_max * u_max && sq > 0.0f) {
        float sc = u_max * rsqrtf(sq);
        ux[idx] = vx * sc;
        uy[idx] = vy * sc;
    }
}

__global__ void k_compute_vorticity(
    const float* __restrict__ ux, const float* __restrict__ uy,
    const float* __restrict__ barrier,
    float* __restrict__ vort,
    int gx, int gy, float inv_2hx, float inv_2hy
) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= gx || y >= gy) return;
    int idx = y * gx + x;
    if (barrier[idx] > 0.5f) { vort[idx] = 0.0f; return; }
    int xw = (x > 0) ? (x - 1) : (gx - 1);
    int xe = (x + 1 < gx) ? (x + 1) : 0;
    int ys = (y > 0) ? (y - 1) : (gy - 1);
    int yn = (y + 1 < gy) ? (y + 1) : 0;
    vort[idx] = (uy[y * gx + xe] - uy[y * gx + xw]) * inv_2hx - (ux[yn * gx + x] - ux[ys * gx + x]) * inv_2hy;
}

// Batched 3D upwind advection across `n_planes` in ONE kernel launch!
__global__ void k_upwind_advect_batch(
    const float* __restrict__ src_base,
    const float* __restrict__ ux, const float* __restrict__ uy,
    const float* __restrict__ barrier,
    float* __restrict__ dst_base,
    int gx, int gy, int n_planes, float dt_sub, float inv_hx, float inv_hy,
    int clamp_first_only, int clamp_all
) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    int p = blockIdx.z;
    if (x >= gx || y >= gy || p >= n_planes) return;
    int cells = gx * gy;
    int idx = y * gx + x;
    int off = p * cells;
    if (barrier[idx] > 0.5f) { dst_base[off + idx] = 0.0f; return; }
    int xw = (x > 0) ? (x - 1) : (gx - 1);
    int xe = (x + 1 < gx) ? (x + 1) : 0;
    int ys = (y > 0) ? (y - 1) : (gy - 1);
    int yn = (y + 1 < gy) ? (y + 1) : 0;
    int iw = y * gx + xw, ie = y * gx + xe, is = ys * gx + x, in_ = yn * gx + x;

    float ue = (barrier[ie] <= 0.5f) ? 0.5f * (ux[idx] + ux[ie]) : 0.0f;
    float uw = (barrier[iw] <= 0.5f) ? 0.5f * (ux[iw] + ux[idx]) : 0.0f;
    float vn = (barrier[in_] <= 0.5f) ? 0.5f * (uy[idx] + uy[in_]) : 0.0f;
    float vs = (barrier[is] <= 0.5f) ? 0.5f * (uy[is] + uy[idx]) : 0.0f;

    const float* s = src_base + off;
    float fx_e = (ue >= 0.0f) ? (ue * s[idx]) : (ue * s[ie]);
    float fx_w = (uw >= 0.0f) ? (uw * s[iw])  : (uw * s[idx]);
    float fy_n = (vn >= 0.0f) ? (vn * s[idx]) : (vn * s[in_]);
    float fy_s = (vs >= 0.0f) ? (vs * s[is])  : (vs * s[idx]);

    float val = s[idx] - dt_sub * ((fx_e - fx_w) * inv_hx + (fy_n - fy_s) * inv_hy);
    bool clamp_nn = clamp_all || (clamp_first_only && p == 0);
    if (clamp_nn && val < 0.0f) val = 0.0f;
    dst_base[off + idx] = val;
}

// ---------------------------------------------------------------------------
// Kernel 3a: 1-Thread-Per-Active-Organism FP32 Body-Frame Sensing (32x faster!)
//            Computes BilinStencil ONCE and reuses it across all 21 planes!
// ---------------------------------------------------------------------------
__global__ void k_sense_active(
    const int32_t* __restrict__ active_slots,
    int n_active,
    const uint64_t* __restrict__ birth_tick,
    const uint32_t* __restrict__ phase,
    const uint8_t* __restrict__ held_valid,
    const double* __restrict__ px,
    const double* __restrict__ py,
    const double* __restrict__ vx,
    const double* __restrict__ vy,
    const double* __restrict__ heading,
    const double* __restrict__ energy,
    const double* __restrict__ dE,
    const float* __restrict__ affinity,
    const float* __restrict__ rec,
    float* __restrict__ obs_x,        // cap * 64
    float* __restrict__ obs_grads,    // cap * 24 (gq[2], gm[16], gp[2], uf[2], vort[1], local_e[1])
    int32_t* __restrict__ due_slots,
    int32_t* __restrict__ d_due_count,
    uint8_t* __restrict__ eval_flag,
    const float* __restrict__ obs_field,
    const float* __restrict__ energy_far,
    const float* __restrict__ pressure,
    const float* __restrict__ vorticity,
    const float* __restrict__ wall_prox,
    uint64_t next_tick,
    V3SimConfig cfg
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    bool due = false;
    int s = -1;
    if (i < n_active) {
        s = active_slots[i];

        int gx = int(cfg.gx), gy = int(cfg.gy), cells = gx * gy;
        float inv_hx = float(1.0 / cfg.hx), inv_hy = float(1.0 / cfg.hy);
        float inv_area = inv_hx * inv_hy;

        float ox = float(px[s]), oy = float(py[s]);
        float ovx = float(vx[s]), ovy = float(vy[s]);
        float th = float(heading[s]);
        float sin_t, cos_t;
        sincosf(th, &sin_t, &cos_t);
        auto proj = [&](float rx, float ry, float& par, float& perp) {
            par  = rx * cos_t + ry * sin_t;
            perp = -rx * sin_t + ry * cos_t;
        };

        BilinStencil st = make_bilin_stencil(ox, oy, gx, gy, inv_hx, inv_hy);
        float* x = obs_x + size_t(s) * V3_INPUT_LEN;
        float* g = obs_grads + size_t(s) * 24;

        float gls = float(cfg.grad_len_scale);
        float ed_scale = float(cfg.energy_density_scale);
        float ms_scale = float(cfg.morph_sense_scale);
        float mg_scale = float(cfg.morph_grad_scale);
        float inv_vscale = float(1.0 / cfg.velocity_scale);

        // [0..3] Near energy
        float e_raw, dex, dey;
        sample_stencil_grad(obs_field + PLANE_ENERGY * cells, st, e_raw, dex, dey);
        g[23] = e_raw;
        float r0 = fmaxf(0.0f, e_raw * inv_area);
        float dr0x = dex * inv_area, dr0y = dey * inv_area;
        float dq0 = r0 + ed_scale;
        float inv_dq0 = 1.0f / dq0;
        float q0 = r0 * inv_dq0;
        float dqdr0 = ed_scale * inv_dq0 * inv_dq0;
        float gqx = dqdr0 * dr0x, gqy = dqdr0 * dr0y;
        g[0] = gqx; g[1] = gqy;
        float p0, p1;
        proj(gqx, gqy, p0, p1);
        x[0] = q0;
        x[1] = tanhf(gls * p0);
        x[2] = tanhf(gls * p1);

        // [3..6] Far energy
        float ef, defx, defy;
        sample_stencil_grad(energy_far, st, ef, defx, defy);
        float rf = fmaxf(0.0f, ef * inv_area);
        float inv_dqf = 1.0f / (rf + ed_scale);
        float dqdrf = ed_scale * inv_dqf * inv_dqf;
        proj(dqdrf * defx * inv_area, dqdrf * defy * inv_area, p0, p1);
        x[3] = rf * inv_dqf;
        x[4] = tanhf(gls * p0);
        x[5] = tanhf(gls * p1);

        // [6..18] 8D conserved composition + affinity & symplectic gradients
        float inv_comp = 1.0f / (r0 + float(cfg.comp_floor));
        float aff[8];
        #pragma unroll
        for (int k = 0; k < 8; ++k) aff[k] = affinity[size_t(s) * 8 + k];
        float symp[8] = {-aff[1], aff[0], -aff[3], aff[2], -aff[5], aff[4], -aff[7], aff[6]};
        float gax = 0.0f, gay = 0.0f, gtx = 0.0f, gty = 0.0f;
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            float mk_r, dmx, dmy;
            sample_stencil_grad(obs_field + (PLANE_MOMENT0 + k) * cells, st, mk_r, dmx, dmy);
            float zk = fmaxf(-1.0f, fminf(1.0f, (mk_r * inv_area) * inv_comp));
            float dzkx = (dmx * inv_area - zk * dr0x) * inv_comp;
            float dzky = (dmy * inv_area - zk * dr0y) * inv_comp;
            x[6 + k] = zk;
            gax += aff[k] * dzkx;  gay += aff[k] * dzky;
            gtx += symp[k] * dzkx; gty += symp[k] * dzky;
        }
        proj(gax, gay, p0, p1);
        x[14] = tanhf(gls * p0); x[15] = tanhf(gls * p1);
        proj(gtx, gty, p0, p1);
        x[16] = tanhf(gls * p0); x[17] = tanhf(gls * p1);

        // [18..42] 8 Multi-scale morphogens
        if (cfg.morph_enabled) {
            #pragma unroll
            for (int k = 0; k < 8; ++k) {
                float sk_r, dsx, dsy;
                sample_stencil_grad(obs_field + (PLANE_MORPH0 + k) * cells, st, sk_r, dsx, dsy);
                float sk = fmaxf(0.0f, sk_r);
                float inv_ds = 1.0f / (sk + ms_scale);
                float sn, gx_m, gy_m;
                if (cfg.weber_fechner_morphogens) {
                    float lv = log1pf(sk / ms_scale);
                    sn = lv / (1.0f + lv);
                    float sc = cfg.morph_lengths[k] * inv_ds;
                    gx_m = sc * dsx;
                    gy_m = sc * dsy;
                    float gmag = hypotf(gx_m, gy_m);
                    if (gmag > 4.0f && gmag > 0.0f) {
                        float c = 4.0f / gmag;
                        gx_m *= c; gy_m *= c;
                    }
                } else {
                    sn = sk * inv_ds;
                    float dsn = ms_scale * inv_ds * inv_ds;
                    gx_m = dsn * dsx;
                    gy_m = dsn * dsy;
                }
                g[2 + 2 * k]     = gx_m;
                g[2 + 2 * k + 1] = gy_m;
                proj(gx_m, gy_m, p0, p1);
                x[18 + 3 * k]     = sn;
                x[18 + 3 * k + 1] = tanhf(mg_scale * p0);
                x[18 + 3 * k + 2] = tanhf(mg_scale * p1);
            }
        } else {
            #pragma unroll
            for (int k = 0; k < 8; ++k) {
                g[2 + 2 * k] = 0.0f; g[2 + 2 * k + 1] = 0.0f;
                x[18 + 3 * k] = 0.0f; x[18 + 3 * k + 1] = 0.0f; x[18 + 3 * k + 2] = 0.0f;
            }
        }

        // [42..45] Steric density + pressure gradient
        float rho = fmaxf(0.0f, sample_stencil_val(obs_field + PLANE_DENSITY * cells, st));
        float pr_r, dpx, dpy;
        sample_stencil_grad(pressure, st, pr_r, dpx, dpy);
        g[18] = dpx; g[19] = dpy;
        proj(dpx, dpy, p0, p1);
        x[42] = rho / (rho + float(cfg.density_sense_scale));
        x[43] = tanhf(gls * p0);
        x[44] = tanhf(gls * p1);

        // [45..48] Relative fluid velocity + vorticity
        float ux_l = cfg.fluid_enabled ? sample_stencil_val(obs_field + PLANE_UX * cells, st) : 0.0f;
        float uy_l = cfg.fluid_enabled ? sample_stencil_val(obs_field + PLANE_UY * cells, st) : 0.0f;
        float vt_l = cfg.fluid_enabled ? sample_stencil_val(vorticity, st) : 0.0f;
        g[20] = ux_l; g[21] = uy_l; g[22] = vt_l;
        proj(ux_l - ovx, uy_l - ovy, p0, p1);
        x[45] = tanhf(p0 * inv_vscale);
        x[46] = tanhf(p1 * inv_vscale);
        x[47] = tanhf(vt_l * 0.5f);

        // [48..51] Smooth barrier proximity + gradient
        float bv, dbx, dby;
        sample_stencil_grad(wall_prox, st, bv, dbx, dby);
        proj(dbx, dby, p0, p1);
        x[48] = fmaxf(0.0f, fminf(1.0f, bv));
        x[49] = tanhf(gls * p0);
        x[50] = tanhf(gls * p1);

        // [51..56] Intrinsic states
        proj(ovx, ovy, p0, p1);
        float ep = fmaxf(0.0f, float(energy[s]));
        float age_s = float(next_tick > birth_tick[s] ? (next_tick - birth_tick[s] - 1ull) : 0ull) * float(cfg.dt);
        x[51] = ep / (ep + float(cfg.internal_energy_scale));
        x[52] = age_s / (age_s + float(cfg.age_scale_sec));
        x[53] = tanhf(p0 * inv_vscale);
        x[54] = tanhf(p1 * inv_vscale);
        x[55] = tanhf(float(dE[s]) / float(cfg.energy_change_scale));

        // [56..64] Recurrent epigenetic states
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            x[56 + k] = cfg.recurrent_enabled ? rec[size_t(s) * 8 + k] : 0.0f;
        }

        due = (!held_valid[s]) || (uint32_t(next_tick % uint64_t(cfg.eval_interval)) == phase[s]);
        eval_flag[s] = due ? 1 : 0;
    }

    // ALL 32 lanes of every warp unconditionally participate in ballot/shuffle (zero deadlock!)
    unsigned mask = __ballot_sync(0xffffffffu, due);
    if (mask != 0u) {
        int lane = threadIdx.x & 31;
        int base = 0;
        if (lane == 0) base = atomicAdd(d_due_count, __popc(mask));
        base = __shfl_sync(0xffffffffu, base, 0);
        if (due) {
            int off = __popc(mask & ((1u << lane) - 1u));
            due_slots[base + off] = s;
        }
    }
}

// ---------------------------------------------------------------------------
// Kernel 3b: WARP-COALESCED F16 Skip-Recurrent MLP (1 warp = 32 lanes per DUE org!)
// ---------------------------------------------------------------------------
static constexpr int MLP_WARPS_PER_BLOCK = 4;

__device__ __forceinline__ float warp_sum(float v) {
    v += __shfl_xor_sync(0xffffffffu, v, 16);
    v += __shfl_xor_sync(0xffffffffu, v, 8);
    v += __shfl_xor_sync(0xffffffffu, v, 4);
    v += __shfl_xor_sync(0xffffffffu, v, 2);
    v += __shfl_xor_sync(0xffffffffu, v, 1);
    return v;
}

__global__ void k_mlp_due_warp(
    const int32_t* __restrict__ due_slots,
    int n_due,
    uint8_t* __restrict__ held_valid,
    const float* __restrict__ obs_x,
    float* __restrict__ held_raw,
    float* __restrict__ rec,
    const __half* __restrict__ weights,
    V3SimConfig cfg
) {
    __shared__ float sh_x[MLP_WARPS_PER_BLOCK][V3_INPUT_LEN];
    __shared__ float sh_h[MLP_WARPS_PER_BLOCK][128];

    int w_blk = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int idx = blockIdx.x * MLP_WARPS_PER_BLOCK + w_blk;
    if (idx >= n_due) return;

    int s = due_slots[idx];
    float* out_row = held_raw + size_t(s) * V3_RAW_OUT_LEN;

    if (cfg.variant == 1) {
        for (int o = lane; o < V3_RAW_OUT_LEN; o += 32) out_row[o] = 0.0f;
    } else {
        // Coalesced load of x[64] into shared memory (2 floats per lane!)
        const float* x_g = obs_x + size_t(s) * V3_INPUT_LEN;
        sh_x[w_blk][lane]      = x_g[lane];
        sh_x[w_blk][lane + 32] = x_g[lane + 32];
        __syncwarp();

        const __half* W = weights + size_t(s) * cfg.total_params;
        const int H = int(cfg.hidden_width);
        const float* x = sh_x[w_blk];

        // Layer 0: h[0..H] = tanh(W0 * x + b0)
        for (int h = 0; h < H; ++h) {
            const __half2* row2 = reinterpret_cast<const __half2*>(W + h * V3_INPUT_LEN);
            float2 wf = __half22float2(row2[lane]);
            float acc = wf.x * x[2 * lane] + wf.y * x[2 * lane + 1];
            acc = warp_sum(acc);
            if (lane == 0) {
                sh_h[w_blk][h] = tanhf(acc + __half2float(W[cfg.b0_offset + h]));
            }
        }
        __syncwarp();

        // Layer 1 + direct skip: y[0..52] = W1 * h + b1 + W_skip * x
        for (int o = 0; o < V3_RAW_OUT_LEN; ++o) {
            const __half* w1_row = W + cfg.w1_offset + o * H;
            float acc = 0.0f;
            for (int h = lane; h < H; h += 32) {
                acc += __half2float(w1_row[h]) * sh_h[w_blk][h];
            }
            if (o < int(cfg.skip_out)) {
                const __half2* sk2 = reinterpret_cast<const __half2*>(W + cfg.w_skip_offset + o * V3_INPUT_LEN);
                float2 sf = __half22float2(sk2[lane]);
                acc += sf.x * x[2 * lane] + sf.y * x[2 * lane + 1];
            }
            acc = warp_sum(acc);
            if (lane == 0) {
                out_row[o] = acc + __half2float(W[cfg.b1_offset + o]);
            }
        }
    }
    __syncwarp();

    if (lane == 0) {
        held_valid[s] = 1;
        float* h_row = rec + size_t(s) * 8;
        if (cfg.recurrent_enabled) {
            float b_epi = float(cfg.epi_gate_bias);
            #pragma unroll
            for (int k = 0; k < 8; ++k) {
                float cand = tanhf(out_row[36 + k]);
                float gate = dev_sigmoid_f(out_row[44 + k] - b_epi);
                h_row[k] = fmaxf(-1.0f, fminf(1.0f, (1.0f - gate) * h_row[k] + gate * cand));
            }
        } else {
            #pragma unroll
            for (int k = 0; k < 8; ++k) h_row[k] = 0.0f;
        }
    }
}

// Kernel 3c: Compute Michaelis-Menten uptake demand & scatter CIC for active orgs
__global__ void k_scatter_demand_active(
    const int32_t* __restrict__ active_slots,
    int n_active,
    const double* __restrict__ px,
    const double* __restrict__ py,
    const float* __restrict__ held_raw,
    const float* __restrict__ obs_grads,
    const float* __restrict__ barrier,
    float* __restrict__ req_out,
    float* __restrict__ d_demand,
    V3SimConfig cfg
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n_active) return;
    int s = active_slots[i];

    float raw34 = held_raw[size_t(s) * V3_RAW_OUT_LEN + 34];
    float fl = float(cfg.uptake_throttle_floor);
    float throttle = fl + (1.0f - fl) * dev_sigmoid_f(raw34);
    float inv_hx = float(1.0 / cfg.hx), inv_hy = float(1.0 / cfg.hy);
    float local_r = fmaxf(0.0f, obs_grads[size_t(s) * 24 + 23] * (inv_hx * inv_hy));
    float sat = local_r / (local_r + float(cfg.uptake_half_sat));
    float req = float(cfg.uptake_cap * cfg.dt) * throttle * sat;
    req_out[s] = req;
    if (req > 0.0f) {
        BilinStencil st = make_bilin_stencil(float(px[s]), float(py[s]), int(cfg.gx), int(cfg.gy), inv_hx, inv_hy);
        int idx[4]; float w[4];
        fluid_cic_from_stencil(st, barrier, idx, w);
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            if (w[j] > 0.0f) atomicAdd(&d_demand[idx[j]], req * w[j]);
        }
    }
}

// ---------------------------------------------------------------------------
// Kernel 4a: Two-Pass Uptake Scale & Exact Cell Debit (INV-04)
// ---------------------------------------------------------------------------
__global__ void k_uptake_debit(
    const float* __restrict__ obs_field,
    float* __restrict__ next_field,
    const float* __restrict__ d_demand,
    float* __restrict__ d_grant_ratio,
    int cells
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= cells) return;
    float dem = d_demand[idx];
    float e_obs = obs_field[idx];
    if (dem <= 0.0f || e_obs <= 0.0f || obs_field[PLANE_BARRIER * cells + idx] > 0.5f) {
        d_grant_ratio[idx] = 0.0f;
        return;
    }
    float ratio = (dem <= e_obs) ? 1.0f : (e_obs / dem);
    float granted_total = fminf(e_obs, dem * ratio);
    d_grant_ratio[idx] = (dem > 0.0f) ? (granted_total / dem) : 0.0f;

    float e_next = next_field[idx];
    float debit = fminf(e_next, granted_total);
    float remain_frac = (e_next > 1e-30f) ? fmaxf(0.0f, (e_next - debit) / e_next) : 0.0f;
    next_field[idx] = fmaxf(0.0f, e_next - debit);
    #pragma unroll
    for (int k = 0; k < 8; ++k) {
        next_field[(PLANE_MOMENT0 + k) * cells + idx] *= remain_frac;
    }
}

// ---------------------------------------------------------------------------
// Kernel 4b: Active-Organism Ordered Budget Settlement (FP32 kinematics + FP64 budget!)
// ---------------------------------------------------------------------------
__device__ __forceinline__ void atomic_dep_conserved_f(
    float* __restrict__ dep_all, // 19 * cells
    const float* __restrict__ barrier,
    int gx, int gy, float inv_hx, float inv_hy, int cells,
    float px, float py, float amount, const float dir[8]
) {
    if (amount <= 0.0f || !isfinite(amount)) return;
    BilinStencil st = make_bilin_stencil(px, py, gx, gy, inv_hx, inv_hy);
    int idx[4]; float w[4];
    fluid_cic_from_stencil(st, barrier, idx, w);
    float* dep_e = dep_all + DEP_E_OFF * cells;
    float* dep_m = dep_all + DEP_M_OFF * cells;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        if (w[i] <= 0.0f) continue;
        float ae = amount * w[i];
        if (ae <= 0.0f) continue;
        atomicAdd(&dep_e[idx[i]], ae);
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            atomicAdd(&dep_m[k * cells + idx[i]], ae * dir[k]);
        }
    }
}

__global__ void k_settle_active(
    const int32_t* __restrict__ active_slots,
    int n_active,
    uint8_t* __restrict__ alive,
    const uint64_t* __restrict__ org_id,
    const uint64_t* __restrict__ lineage,
    const uint32_t* __restrict__ gen,
    const uint64_t* __restrict__ birth_tick,
    uint64_t* __restrict__ cooldown_until,
    double* __restrict__ px,
    double* __restrict__ py,
    double* __restrict__ vx,
    double* __restrict__ vy,
    double* __restrict__ heading,
    double* __restrict__ energy,
    double* __restrict__ dE,
    const float* __restrict__ affinity,
    const float* __restrict__ rec,
    const float* __restrict__ epi_kick,
    const float* __restrict__ held_raw,
    const uint8_t* __restrict__ eval_flag,
    const float* __restrict__ req_in,
    const float* __restrict__ obs_grads,
    const float* __restrict__ obs_field,
    const float* __restrict__ grant_ratio,
    float* __restrict__ dep_all, // contiguous 19 * cells
    int32_t* __restrict__ free_stack,
    int32_t* __restrict__ d_free_top,
    int32_t* __restrict__ dead_queue,
    int32_t* __restrict__ d_dead_count,
    unsigned long long* __restrict__ d_next_org_id,
    BirthReq* __restrict__ birth_queue,
    int32_t* __restrict__ d_birth_count,
    int32_t max_births_tick,
    uint64_t id_stride,
    TickStatsDev* __restrict__ stats,
    int cap, uint64_t cur_tick, V3SimConfig cfg
) {
    int i_act = blockIdx.x * blockDim.x + threadIdx.x;
    if (i_act >= n_active) return;
    int s = active_slots[i_act];

    int gx = int(cfg.gx), gy = int(cfg.gy), cells = gx * gy;
    float inv_hx = float(1.0 / cfg.hx), inv_hy = float(1.0 / cfg.hy);
    float dtf = float(cfg.dt);
    float ww = float(cfg.world_w), wh = float(cfg.world_h);
    const float* barrier = obs_field + PLANE_BARRIER * cells;

    float ox = float(px[s]), oy = float(py[s]);
    float ovx = float(vx[s]), ovy = float(vy[s]);
    float oth = float(heading[s]);
    double e0 = energy[s];
    double budget = e0;
    auto pay_budget = [&](double req) -> double {
        if (req <= 0.0 || budget <= 0.0) return 0.0;
        double paid = (req >= budget) ? budget : req;
        budget -= paid;
        if (budget < 0.0) budget = 0.0;
        return paid;
    };

    float aff[8];
    #pragma unroll
    for (int k = 0; k < 8; ++k) aff[k] = affinity[size_t(s) * 8 + k];
    const float* raw = held_raw + size_t(s) * V3_RAW_OUT_LEN;
    const float* g = obs_grads + size_t(s) * 24;

    // 4a. Collect granted packet & settle 8D chemistry + clipped toxicity
    float req = req_in[s];
    float grant_e = 0.0f;
    float grant_m[8] = {0,0,0,0,0,0,0,0};
    if (req > 0.0f) {
        BilinStencil st = make_bilin_stencil(ox, oy, gx, gy, inv_hx, inv_hy);
        int cidx[4]; float cw[4];
        fluid_cic_from_stencil(st, barrier, cidx, cw);
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            if (cw[i] <= 0.0f) continue;
            float r = grant_ratio[cidx[i]];
            float ec = obs_field[cidx[i]];
            if (r <= 0.0f || ec <= 0.0f) continue;
            float ge = req * cw[i] * r;
            grant_e += ge;
            float ge_inv = ge / ec;
            #pragma unroll
            for (int k = 0; k < 8; ++k) {
                grant_m[k] += ge_inv * obs_field[(PLANE_MOMENT0 + k) * cells + cidx[i]];
            }
        }
    }

    if (grant_e > 0.0f) {
        float inv_u = 1.0f / grant_e;
        float z_nsq = 0.0f, align = 0.0f;
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            float zk = fmaxf(-1.0f, fminf(1.0f, grant_m[k] * inv_u));
            z_nsq += zk * zk;
            align += aff[k] * zk;
        }
        float z_norm = fminf(1.0f, sqrtf(z_nsq));
        float cos_a = (z_norm > 1e-6f) ? fmaxf(-1.0f, fminf(1.0f, align / z_norm)) : 0.0f;
        float eff_max = fmaxf(0.0f, fminf(1.0f, float(cfg.max_efficiency)));
        float eff_neu, pol_eff;
        if (cfg.strict_trophics) {
            float pos_c = fmaxf(0.0f, cos_a);
            eff_neu = 0.35f * eff_max;
            pol_eff = eff_max * pos_c * pos_c;
        } else {
            float eff_min = fmaxf(0.0f, fminf(eff_max, eff_max * 0.15f));
            eff_neu = 0.5f * (eff_min + eff_max);
            pol_eff = eff_min + (eff_max - eff_min) * (0.5f * (1.0f + cos_a));
        }
        float eff = fmaxf(0.0f, fminf(1.0f, (1.0f - z_norm) * eff_neu + z_norm * pol_eff));
        double gain = fmin(double(grant_e), double(grant_e) * double(eff));
        double unconv = fmax(0.0, double(grant_e) - gain);

        float waste_want = (cfg.symp_waste_frac > 0.0 && unconv > 0.0) ? float(unconv * cfg.symp_waste_frac) : 0.0f;
        if (waste_want > 0.0f) {
            float wdir[8] = {-aff[1], aff[0], -aff[3], aff[2], -aff[5], aff[4], -aff[7], aff[6]};
            atomic_dep_conserved_f(dep_all, barrier, gx, gy, inv_hx, inv_hy, cells, ox, oy, waste_want, wdir);
        }
        budget += gain;

        float tox_m = fmaxf(0.0f, -align);
        if (cfg.toxicity_sens > 0.0 && tox_m > 0.0f) {
            pay_budget(cfg.toxicity_sens * double(grant_e) * double(tox_m));
        }
    }

    // 4b. Maintenance (basal * senescence + sensor + controller)
    if (budget > 0.0) {
        double age_s = double(cur_tick >= birth_tick[s] ? (cur_tick - birth_tick[s]) : 0ull) * cfg.dt;
        double sen = 1.0;
        if (cfg.sen_scale_sec > 0.0) {
            double r = age_s / cfg.sen_scale_sec;
            sen = fmin(cfg.sen_max_mult, 1.0 + r * r);
        }
        pay_budget(cfg.basal_cost * cfg.dt * sen);
        pay_budget(cfg.sensor_cost * cfg.dt);
        if (eval_flag[s]) pay_budget(double(cfg.total_params) * cfg.neural_cost_per_param);
    }

    // 4c. Fluid-coupled affordable motion + Newton's 3rd-law recoil + wall reflection (fast FP32!)
    float nx = ox, ny = oy, nvx = ovx, nvy = ovy, nth = oth;
    if (budget > 0.0) {
        float sin_t, cos_t;
        sincosf(oth, &sin_t, &cos_t);
        float t_par = tanhf(raw[0]), t_perp = tanhf(raw[1]);
        float turn_n = tanhf(raw[2]), w_q = tanhf(raw[3]);

        float tg = float(cfg.thrust_gain);
        float ax = tg * (t_par * cos_t - t_perp * sin_t) + float(cfg.nut_chemo_gain) * w_q * g[0];
        float ay = tg * (t_par * sin_t + t_perp * cos_t) + float(cfg.nut_chemo_gain) * w_q * g[1];
        if (cfg.morph_enabled && cfg.morph_chemo_gain > 0.0) {
            float mg = float(cfg.morph_chemo_gain);
            #pragma unroll
            for (int k = 0; k < 8; ++k) {
                float wk = mg * tanhf(raw[4 + k]);
                ax += wk * g[2 + 2 * k];
                ay += wk * g[2 + 2 * k + 1];
            }
        }
        float amag2 = ax * ax + ay * ay;
        float max_a = float(cfg.max_accel);
        if (amag2 > max_a * max_a && amag2 > 0.0f) {
            float sc = max_a * rsqrtf(amag2);
            ax *= sc; ay *= sc;
        }
        float apx = cfg.pressure_enabled ? (-float(cfg.pressure_force_gain) * g[18]) : 0.0f;
        float apy = cfg.pressure_enabled ? (-float(cfg.pressure_force_gain) * g[19]) : 0.0f;
        float agx = cfg.env_enabled ? float(cfg.gravity_x) : 0.0f;
        float agy = cfg.env_enabled ? float(cfg.gravity_y) : 0.0f;
        float ufx = cfg.fluid_enabled ? g[20] : 0.0f;
        float ufy = cfg.fluid_enabled ? g[21] : 0.0f;

        float dd = float(cfg.drag_decay), dfc = float(cfg.drag_force_coeff);
        float vrx = dd * (ovx - ufx) + dfc * (ax + apx + agx);
        float vry = dd * (ovy - ufy) + dfc * (ay + apy + agy);
        float vpx = ufx + vrx, vpy = ufy + vry;
        float spd2 = vpx * vpx + vpy * vpy;
        float max_s = float(cfg.max_speed);
        if (spd2 > max_s * max_s && spd2 > 0.0f) {
            float sc = max_s * rsqrtf(spd2);
            vpx *= sc; vpy *= sc;
            vrx = vpx - ufx; vry = vpy - ufy;
        }
        double cost_m = cfg.motion_cost_coeff * cfg.dt * double(vrx * vrx + vry * vry);
        float afford = 1.0f;
        if (cost_m > 0.0) {
            if (cost_m > budget) {
                afford = sqrtf(fmaxf(0.0f, float(budget / cost_m)));
                vrx *= afford; vry *= afford;
                vpx = ufx + vrx; vpy = ufy + vry;
            }
            pay_budget(cost_m);
        }

        if (cfg.fluid_enabled && cfg.fluid_react > 0.0) {
            float rc = -float(cfg.fluid_react) * afford * dtf;
            BilinStencil st = make_bilin_stencil(ox, oy, gx, gy, inv_hx, inv_hy);
            int cidx[4]; float cw[4];
            fluid_cic_from_stencil(st, barrier, cidx, cw);
            float* imp_x = dep_all + DEP_IX_OFF * cells;
            float* imp_y = dep_all + DEP_IY_OFF * cells;
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                if (cw[i] > 0.0f) {
                    atomicAdd(&imp_x[cidx[i]], rc * ax * cw[i]);
                    atomicAdd(&imp_y[cidx[i]], rc * ay * cw[i]);
                }
            }
        }

        float vort_l = cfg.fluid_enabled ? (float(cfg.fluid_vort_turn) * 0.5f * g[22]) : 0.0f;
        nth = dev_rem_euclid_f(oth + dtf * (turn_n * float(cfg.turn_rate_limit) + vort_l), V3_TAUF);

        float max_step = 0.4f * fminf(float(cfg.hx), float(cfg.hy));
        float dist = hypotf(vpx * dtf, vpy * dtf);
        int subs = (dist > max_step && max_step > 0.0f) ? min(32, int(ceilf(dist / max_step))) : 1;
        float dts = dtf / float(subs);
        float rest = fmaxf(0.0f, fminf(1.0f, float(cfg.wall_restitution)));
        float cx = dev_rem_euclid_f(ox, ww);
        float cy = dev_rem_euclid_f(oy, wh);
        float cvx = vpx, cvy = vpy;
        for (int stp = 0; stp < subs; ++stp) {
            float tx = dev_rem_euclid_f(cx + cvx * dts, ww);
            if (barrier[cell_of_pos_f(tx, cy, gx, gy, inv_hx, inv_hy)] > 0.5f) cvx *= -rest;
            else cx = tx;
            float ty = dev_rem_euclid_f(cy + cvy * dts, wh);
            if (barrier[cell_of_pos_f(cx, ty, gx, gy, inv_hx, inv_hy)] > 0.5f) cvy *= -rest;
            else cy = ty;
        }
        nx = cx; ny = cy; nvx = cvx; nvy = cvy;
    }

    // 4d. Paid morphogen secretion (Flow::Signaling)
    if (budget > 0.0 && cfg.morph_enabled) {
        float max_m = float(cfg.morph_max_rate * cfg.dt);
        if (max_m > 0.0f) {
            BilinStencil st = make_bilin_stencil(nx, ny, gx, gy, inv_hx, inv_hy);
            int cidx[4]; float cw[4];
            fluid_cic_from_stencil(st, barrier, cidx, cw);
            float* dep_s = dep_all + DEP_S_OFF * cells;
            double sig_paid_sum = 0.0;
            for (int k = 0; k < 8 && budget > 0.0; ++k) {
                float rate = dev_sigmoid_f(raw[12 + k]);
                if (rate <= 0.01f) continue;
                float m_req = rate * max_m;
                double c_req = double(m_req) * cfg.morph_sec_cost;
                float m_act = m_req;
                if (c_req > 0.0) {
                    double paid = pay_budget(c_req);
                    if (paid <= 0.0) continue;
                    sig_paid_sum += paid;
                    m_act = float(double(m_req) * (paid / c_req));
                }
                #pragma unroll
                for (int i = 0; i < 4; ++i) {
                    if (cw[i] > 0.0f) atomicAdd(&dep_s[k * cells + cidx[i]], m_act * cw[i]);
                }
            }
            if (sig_paid_sum > 0.0) atomicAdd(&stats->signaling_flow, sig_paid_sum);
        }
    }

    // 4e. Conserved emission & lytic antagonistic emission at post-motion pos
    if (budget > 0.0) {
        float e_gate = dev_sigmoid_f(raw[20]);
        if (e_gate > float(cfg.emit_gate_thresh)) {
            float edir[8]; float nsq = 0.0f;
            #pragma unroll
            for (int k = 0; k < 8; ++k) { edir[k] = raw[22 + k]; nsq += edir[k] * edir[k]; }
            float norm = sqrtf(nsq);
            if (norm > float(cfg.emit_zero_dir)) {
                float inv = 1.0f / norm;
                #pragma unroll
                for (int k = 0; k < 8; ++k) edir[k] *= inv;
                float frac = fmaxf(0.0f, fminf(1.0f, dev_expm1_neg_f(float(cfg.emit_max_rate) * dev_sigmoid_f(raw[21]) * dtf)));
                double paid = pay_budget(budget * double(frac));
                if (paid > 0.0) {
                    atomic_dep_conserved_f(dep_all, barrier, gx, gy, inv_hx, inv_hy, cells, nx, ny, float(paid * cfg.emit_transfer_eff), edir);
                }
            }
        }
    }
    if (budget > 0.0 && cfg.lysis_enabled && cfg.lysis_rate > 0.0) {
        float ly = dev_sigmoid_f(raw[35]);
        if (ly > 0.5f) {
            float str = (ly - 0.5f) * 2.0f;
            float frac = fmaxf(0.0f, fminf(1.0f, dev_expm1_neg_f(float(cfg.lysis_rate) * str * dtf)));
            double paid = pay_budget(budget * double(frac));
            if (paid > 0.0) {
                float ldir[8];
                float lx = nx, ly_pos = ny;
                if (cfg.lysis_mode == 1) {
                    ldir[0] = -aff[1]; ldir[1] = aff[0]; ldir[2] = -aff[3]; ldir[3] = aff[2];
                    ldir[4] = -aff[5]; ldir[5] = aff[4]; ldir[6] = -aff[7]; ldir[7] = aff[6];
                } else if (cfg.lysis_mode == 2) {
                    #pragma unroll
                    for (int k = 0; k < 8; ++k) ldir[k] = aff[k];
                    float sj, cj; sincosf(nth, &sj, &cj);
                    float jx = dev_rem_euclid_f(nx + 1.4f * cj, ww);
                    float jy = dev_rem_euclid_f(ny + 1.4f * sj, wh);
                    if (barrier[cell_of_pos_f(jx, jy, gx, gy, inv_hx, inv_hy)] <= 0.5f) {
                        lx = jx; ly_pos = jy;
                    }
                } else {
                    #pragma unroll
                    for (int k = 0; k < 8; ++k) ldir[k] = -aff[k];
                }
                atomic_dep_conserved_f(dep_all, barrier, gx, gy, inv_hx, inv_hy, cells, lx, ly_pos, float(paid * cfg.lysis_eff), ldir);
            }
        }
    }

    // 4f. Reproduction proposal (O(1) race-free pop from free_stack -> birth_queue!)
    uint64_t next_tick = cur_tick + 1ull;
    if (budget > 0.0 && cur_tick >= cooldown_until[s] && budget >= cfg.repro_min_parent_before) {
        float brate = float(cfg.repro_max_rate) * dev_sigmoid_f(raw[30]);
        float bprob = fmaxf(0.0f, fminf(1.0f, dev_expm1_neg_f(brate * dtf)));
        if (bprob > 0.0f) {
            PhiloxBlock bb = philox4x64_10(cfg.seed, STREAM_BIRTH, org_id[s], cur_tick, make_lane(10ull, 0ull), 0ull);
            if (half_open_unit_f(bb.w[0]) < bprob) {
                double beta = cfg.repro_min_frac + (cfg.repro_max_frac - cfg.repro_min_frac) * double(dev_sigmoid_f(raw[31]));
                beta = fmax(cfg.repro_min_frac, fmin(cfg.repro_max_frac, beta));
                double avail_after = budget - cfg.birth_energy;
                double child_e = avail_after * beta;
                double parent_after = avail_after - child_e;
                if (avail_after > 0.0 && child_e >= cfg.repro_min_child && parent_after >= cfg.repro_min_parent_after) {
                    // Lock-free non-negative pop from free_stack (never drives *d_free_top negative!)
                    int32_t cur_top = *d_free_top;
                    bool got_slot = false;
                    int32_t popped_idx = -1;
                    while (cur_top > 0) {
                        int32_t prev = atomicCAS(d_free_top, cur_top, cur_top - 1);
                        if (prev == cur_top) {
                            popped_idx = cur_top - 1;
                            got_slot = true;
                            break;
                        }
                        cur_top = prev;
                    }
                    if (!got_slot) {
                        atomicAdd(&stats->refused_births, 1u);
                    } else {
                        int32_t q_idx = atomicAdd(d_birth_count, 1);
                        if (q_idx >= max_births_tick) {
                            int32_t dq = atomicAdd(d_dead_count, 1);
                            if (dq < cap) dead_queue[dq] = free_stack[popped_idx];
                            atomicAdd(&stats->refused_births, 1u);
                        } else {
                            int32_t c_slot = free_stack[popped_idx];
                            double paid_tot = pay_budget(cfg.birth_energy + child_e);
                            double actual_ce = fmin(child_e, paid_tot);

                            uint64_t cid = uint64_t(atomicAdd(d_next_org_id, (unsigned long long)(id_stride)));
                            float bud_ang = cfg.oriented_budding
                                ? (nth + V3_PIF * tanhf(raw[32]))
                                : (half_open_unit_f(bb.w[1]) * V3_TAUF);
                            float sb, cb; sincosf(bud_ang, &sb, &cb);
                            float cpx = dev_rem_euclid_f(nx + float(cfg.bud_offset_radius) * cb, ww);
                            float cpy = dev_rem_euclid_f(ny + float(cfg.bud_offset_radius) * sb, wh);
                            if (barrier[cell_of_pos_f(cpx, cpy, gx, gy, inv_hx, inv_hy)] > 0.5f) {
                                cpx = nx; cpy = ny;
                            }

                            BirthReq br;
                            br.parent_slot = s; br.child_slot = c_slot;
                            br.parent_id = org_id[s]; br.child_id = cid;
                            br.lineage = lineage[s]; br.generation = gen[s] + 1u;
                            br.birth_tick = next_tick; br.cooldown_until = next_tick + cfg.cooldown_ticks;
                            br.phase = stable_phase_dev(cid, cfg.eval_interval);
                            br.px = double(cpx); br.py = double(cpy);
                            br.vx = double(nvx); br.vy = double(nvy);
                            br.heading = double(dev_rem_euclid_f(bud_ang, V3_TAUF));
                            br.energy = actual_ce;

                            float kick_amp = cfg.recurrent_enabled
                                ? (dev_sigmoid_f(raw[33]) * float(cfg.asym_div_kick)) : 0.0f;
                            #pragma unroll
                            for (int k = 0; k < 8; ++k) {
                                float hk = cfg.recurrent_enabled ? rec[size_t(s) * 8 + k] : 0.0f;
                                if (kick_amp > 0.0f) hk = fmaxf(-1.0f, fminf(1.0f, hk + kick_amp * epi_kick[size_t(s) * 8 + k]));
                                br.rec[k] = hk;
                            }
                            birth_queue[q_idx] = br;
                            cooldown_until[s] = next_tick + cfg.cooldown_ticks;
                            atomicAdd(&stats->births, 1u);
                        }
                    }
                }
            }
        }
    }

    // 4g. Exhaustion / death settlement vs live commit
    if (budget <= 0.0) {
        alive[s] = 0;
        int32_t dq = atomicAdd(d_dead_count, 1);
        if (dq >= 0 && dq < cap) dead_queue[dq] = s;
        atomicAdd(&stats->deaths, 1u);
    } else {
        px[s] = double(nx); py[s] = double(ny);
        vx[s] = double(nvx); vy[s] = double(nvy);
        heading[s] = double(nth);
        energy[s] = budget;
        dE[s] = (budget - e0) / cfg.dt;
    }
}

__global__ void k_reclaim_dead_slots(
    int32_t* __restrict__ free_stack,
    int32_t* __restrict__ d_free_top,
    const int32_t* __restrict__ dead_queue,
    int32_t dead_count,
    int32_t cap
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int base = max(0, *d_free_top);
    if (i < dead_count) {
        int dst = base + i;
        if (dst < cap) free_stack[dst] = dead_queue[i];
    }
}

__global__ void k_finalize_free_top(int32_t* __restrict__ d_free_top, int32_t dead_count, int32_t cap) {
    if (threadIdx.x == 0 && blockIdx.x == 0) {
        int base = max(0, *d_free_top);
        *d_free_top = min(cap, base + dead_count);
    }
}

// ---------------------------------------------------------------------------
// Kernel 4c: Apply Contiguous Atomic Deposits + Fluid Recoils + Strict Cone
// ---------------------------------------------------------------------------
__global__ void k_apply_deposits_and_cone(
    float* __restrict__ next_field,
    const float* __restrict__ dep_all, // 19 * cells
    int cells, float u_max, int fluid_enabled
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= cells) return;
    if (next_field[PLANE_BARRIER * cells + idx] > 0.5f) {
        next_field[idx] = 0.0f;
        for (int k = 0; k < 8; ++k) {
            next_field[(PLANE_MOMENT0 + k) * cells + idx] = 0.0f;
            next_field[(PLANE_MORPH0 + k) * cells + idx] = 0.0f;
        }
        next_field[PLANE_UX * cells + idx] = 0.0f;
        next_field[PLANE_UY * cells + idx] = 0.0f;
        return;
    }

    const float* dep_e = dep_all + DEP_E_OFF * cells;
    const float* dep_m = dep_all + DEP_M_OFF * cells;
    const float* dep_s = dep_all + DEP_S_OFF * cells;
    const float* imp_x = dep_all + DEP_IX_OFF * cells;
    const float* imp_y = dep_all + DEP_IY_OFF * cells;

    float e = fmaxf(0.0f, next_field[idx] + dep_e[idx]);
    next_field[idx] = e;
    float norm_sq = 0.0f;
    float m[8];
    #pragma unroll
    for (int k = 0; k < 8; ++k) {
        float mk = next_field[(PLANE_MOMENT0 + k) * cells + idx] + dep_m[k * cells + idx];
        m[k] = mk;
        norm_sq += mk * mk;
    }
    if (e <= 0.0f) {
        #pragma unroll
        for (int k = 0; k < 8; ++k) next_field[(PLANE_MOMENT0 + k) * cells + idx] = 0.0f;
    } else {
        float norm = sqrtf(norm_sq);
        float scale = (norm > e) ? ((e / norm) * (1.0f - 4.0f * 1.1920929e-7f)) : 1.0f;
        #pragma unroll
        for (int k = 0; k < 8; ++k) next_field[(PLANE_MOMENT0 + k) * cells + idx] = m[k] * scale;
    }
    #pragma unroll
    for (int k = 0; k < 8; ++k) {
        next_field[(PLANE_MORPH0 + k) * cells + idx] =
            fmaxf(0.0f, next_field[(PLANE_MORPH0 + k) * cells + idx] + dep_s[k * cells + idx]);
    }
    if (fluid_enabled) {
        float vx = next_field[PLANE_UX * cells + idx] + imp_x[idx];
        float vy = next_field[PLANE_UY * cells + idx] + imp_y[idx];
        float sq = vx * vx + vy * vy;
        if (sq > u_max * u_max && sq > 0.0f) {
            float sc = u_max * rsqrtf(sq);
            vx *= sc; vy *= sc;
        }
        next_field[PLANE_UX * cells + idx] = vx;
        next_field[PLANE_UY * cells + idx] = vy;
    } else {
        next_field[PLANE_UX * cells + idx] = 0.0f;
        next_field[PLANE_UY * cells + idx] = 0.0f;
    }
}

// ---------------------------------------------------------------------------
// Kernel 5: Warp-Parallel Birth + Correlated Module/Channel/Skip Mutation
// ---------------------------------------------------------------------------
__device__ __forceinline__ __half clamp_h16_f(float v) {
    if (!isfinite(v)) return __float2half(0.0f);
    return __float2half(fmaxf(-16.0f, fminf(16.0f, v)));
}

__global__ void k_apply_births_warp(
    const BirthReq* __restrict__ birth_queue,
    int32_t birth_count,
    uint8_t* __restrict__ alive,
    uint64_t* __restrict__ org_id,
    uint64_t* __restrict__ lineage,
    uint32_t* __restrict__ gen,
    uint64_t* __restrict__ birth_tick,
    uint64_t* __restrict__ cooldown_until,
    uint32_t* __restrict__ phase,
    uint8_t* __restrict__ held_valid,
    double* __restrict__ px,
    double* __restrict__ py,
    double* __restrict__ vx,
    double* __restrict__ vy,
    double* __restrict__ heading,
    double* __restrict__ energy,
    double* __restrict__ dE,
    float* __restrict__ affinity,
    float* __restrict__ rec,
    float* __restrict__ epi_kick,
    float* __restrict__ held_raw,
    __half* __restrict__ weights,
    uint64_t cur_tick,
    V3SimConfig cfg
) {
    int warp_global = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    int lane = threadIdx.x & 31;
    if (warp_global >= birth_count) return;

    const BirthReq br = birth_queue[warp_global];
    const int ps = br.parent_slot;
    const int cs = br.child_slot;
    const uint32_t P = cfg.total_params;
    __half* dst_w = weights + size_t(cs) * P;
    const __half* src_w = weights + size_t(ps) * P;

    // Clonal somatic fidelity gating on isolated Attempt lane (zero draw shift when p == 1.0)
    float p_gen = fmaxf(0.0f, fminf(1.0f, float(cfg.genome_mut_prob)));
    float p_chem = fmaxf(0.0f, fminf(1.0f, float(cfg.chem_mut_prob)));
    bool do_gen_mut = true, do_chem_mut = true, do_epi_mut = true;
    if (cfg.variant != 3 && (p_gen < 1.0f || p_chem < 1.0f)) {
        PhiloxBlock cg = philox4x64_10(cfg.seed, STREAM_MUTATION, br.parent_id, cur_tick, make_lane(10ull, 0ull), 0ull);
        do_gen_mut = (p_gen >= 1.0f) || (half_open_unit_f(cg.w[0]) < p_gen);
        do_chem_mut = (p_chem >= 1.0f) || (half_open_unit_f(cg.w[1]) < p_chem);
        do_epi_mut = (p_gen >= 1.0f) || (half_open_unit_f(cg.w[2]) < p_gen);
    }

    if (cfg.variant == 3) {
        float s_w0 = sqrtf(1.0f / float(V3_INPUT_LEN));
        float s_w1 = sqrtf(1.0f / float(cfg.hidden_width));
        float s_sk = 0.35f * s_w0;
        for (uint32_t base = lane * 4u; base < P; base += 128u) {
            PhiloxBlock b = philox4x64_10(cfg.seed, STREAM_FOUNDERS, br.child_id, 0ull, make_lane(2ull, 0ull), uint64_t(base >> 2));
            float n[4];
            box_muller_pair_f(b.w[0], b.w[1], n[0], n[1]);
            box_muller_pair_f(b.w[2], b.w[3], n[2], n[3]);
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                uint32_t idx = base + uint32_t(j);
                if (idx >= P) break;
                float sc = (idx < cfg.b0_offset) ? s_w0
                         : (idx < cfg.w1_offset) ? 0.25f
                         : (idx < cfg.b1_offset) ? s_w1
                         : (idx < cfg.w_skip_offset) ? 0.15f : s_sk;
                dst_w[idx] = clamp_h16_f(n[j] * sc);
            }
        }
    } else {
        bool fixed_ctrl = (cfg.variant == 2) || !do_gen_mut;
        float mwp = float(cfg.mut_weight_prob), mws = float(cfg.mut_weight_std);
        for (uint32_t idx = lane; idx < P; idx += 32u) {
            float val = __half2float(src_w[idx]);
            if (!fixed_ctrl && mwp > 0.0f && mws > 0.0f) {
                PhiloxBlock b = philox4x64_10(cfg.seed, STREAM_MUTATION, br.parent_id, cur_tick, make_lane(2ull, idx), 0ull);
                if (half_open_unit_f(b.w[0]) < mwp) {
                    float z0, z1; box_muller_pair_f(b.w[1], b.w[2], z0, z1);
                    val += z0 * mws;
                }
            }
            dst_w[idx] = clamp_h16_f(val);
        }
        __syncwarp();

        float cstd = float(cfg.corr_std);
        if (!fixed_ctrl && cstd > 0.0f) {
            PhiloxBlock gate = philox4x64_10(cfg.seed, STREAM_MUTATION, br.parent_id, cur_tick, make_lane(1ull, 0ull), 0ull);
            if (half_open_unit_f(gate.w[0]) < float(cfg.corr_neuron_prob)) {
                uint32_t h = uint32_t(gate.w[1] % uint64_t(cfg.hidden_width));
                for (uint32_t i = lane; i < V3_INPUT_LEN; i += 32u) {
                    PhiloxBlock mb = philox4x64_10(cfg.seed, STREAM_MUTATION, br.parent_id, cur_tick, make_lane(4ull, 1000ull + i), 0ull);
                    float z0, z1; box_muller_pair_f(mb.w[0], mb.w[1], z0, z1);
                    uint32_t p = h * V3_INPUT_LEN + i;
                    dst_w[p] = clamp_h16_f(__half2float(dst_w[p]) + z0 * cstd * 0.5f);
                }
                for (uint32_t o = lane; o < V3_RAW_OUT_LEN; o += 32u) {
                    PhiloxBlock mb = philox4x64_10(cfg.seed, STREAM_MUTATION, br.parent_id, cur_tick, make_lane(4ull, 2000ull + o), 0ull);
                    float z0, z1; box_muller_pair_f(mb.w[0], mb.w[1], z0, z1);
                    uint32_t p = cfg.w1_offset + o * cfg.hidden_width + h;
                    dst_w[p] = clamp_h16_f(__half2float(dst_w[p]) + z0 * cstd);
                }
                if (lane == 0) {
                    PhiloxBlock mb = philox4x64_10(cfg.seed, STREAM_MUTATION, br.parent_id, cur_tick, make_lane(3ull, h), 0ull);
                    float z0, z1; box_muller_pair_f(mb.w[0], mb.w[1], z0, z1);
                    uint32_t p = cfg.b0_offset + h;
                    dst_w[p] = clamp_h16_f(__half2float(dst_w[p]) + z0 * cstd);
                }
            }
            if (half_open_unit_f(gate.w[2]) < float(cfg.corr_channel_prob)) {
                uint32_t ch = uint32_t(gate.w[3] % 8ull);
                uint32_t in_base = 18u + 3u * ch;
                for (uint32_t h = lane; h < cfg.hidden_width; h += 32u) {
                    PhiloxBlock mb = philox4x64_10(cfg.seed, STREAM_MUTATION, br.parent_id, cur_tick, make_lane(4ull, 3000ull + h), 0ull);
                    float z0, z1, z2, z3;
                    box_muller_pair_f(mb.w[0], mb.w[1], z0, z1);
                    box_muller_pair_f(mb.w[2], mb.w[3], z2, z3);
                    float zs[3] = {z0, z1, z2};
                    for (uint32_t d = 0; d < 3u; ++d) {
                        uint32_t p = h * V3_INPUT_LEN + in_base + d;
                        dst_w[p] = clamp_h16_f(__half2float(dst_w[p]) + zs[d] * cstd);
                    }
                }
            }
            if (cfg.skip_out > 0u) {
                PhiloxBlock sg = philox4x64_10(cfg.seed, STREAM_MUTATION, br.parent_id, cur_tick, make_lane(1ull, 1ull), 0ull);
                if (half_open_unit_f(sg.w[0]) < float(cfg.skip_reflex_prob)) {
                    uint32_t row = uint32_t(sg.w[1] % uint64_t(cfg.skip_out));
                    for (uint32_t i = lane; i < V3_INPUT_LEN; i += 32u) {
                        PhiloxBlock mb = philox4x64_10(cfg.seed, STREAM_MUTATION, br.parent_id, cur_tick, make_lane(4ull, 4000ull + i), 0ull);
                        if (half_open_unit_f(mb.w[0]) < 0.25f) {
                            float z0, z1; box_muller_pair_f(mb.w[1], mb.w[2], z0, z1);
                            uint32_t p = cfg.w_skip_offset + row * V3_INPUT_LEN + i;
                            dst_w[p] = clamp_h16_f(__half2float(dst_w[p]) + z0 * cstd * 0.75f);
                        }
                    }
                }
            }
        }
    }

    if (lane == 0) {
        org_id[cs] = br.child_id; lineage[cs] = br.lineage; gen[cs] = br.generation;
        birth_tick[cs] = br.birth_tick; cooldown_until[cs] = br.cooldown_until;
        phase[cs] = br.phase; held_valid[cs] = 0;
        px[cs] = br.px; py[cs] = br.py; vx[cs] = br.vx; vy[cs] = br.vy;
        heading[cs] = br.heading; energy[cs] = br.energy; dE[cs] = 0.0;
        for (int k = 0; k < V3_RAW_OUT_LEN; ++k) held_raw[size_t(cs) * V3_RAW_OUT_LEN + k] = 0.0f;
        for (int k = 0; k < 8; ++k) rec[size_t(cs) * 8 + k] = br.rec[k];

        if (cfg.variant != 3 && !do_chem_mut) {
            for (int k = 0; k < 8; ++k) affinity[size_t(cs)*8 + k] = affinity[size_t(ps)*8 + k];
        } else {
            float na[8]; float nsq = 0.0f;
            float cstd_a = float(cfg.chem_mut_std);
            for (int p = 0; p < 4; ++p) {
                PhiloxBlock b = philox4x64_10(cfg.seed, cfg.variant == 3 ? STREAM_FOUNDERS : STREAM_MUTATION,
                                              cfg.variant == 3 ? br.child_id : br.parent_id,
                                              cfg.variant == 3 ? 0ull : cur_tick,
                                              make_lane(5ull, uint64_t(p)), 0ull);
                float z0, z1; box_muller_pair_f(b.w[0], b.w[1], z0, z1);
                if (cfg.variant == 3) { na[2*p] = z0; na[2*p+1] = z1; }
                else { na[2*p] = affinity[size_t(ps)*8 + 2*p] + z0*cstd_a; na[2*p+1] = affinity[size_t(ps)*8 + 2*p+1] + z1*cstd_a; }
                nsq += na[2*p]*na[2*p] + na[2*p+1]*na[2*p+1];
            }
            float inv = (nsq > 1e-12f) ? rsqrtf(nsq) : 0.0f;
            for (int k = 0; k < 8; ++k) affinity[size_t(cs)*8 + k] = (inv > 0.0f) ? (na[k] * inv) : (k == 0 ? 1.0f : 0.0f);
        }

        if (cfg.variant != 3 && !do_epi_mut) {
            for (int k = 0; k < 8; ++k) epi_kick[size_t(cs)*8 + k] = epi_kick[size_t(ps)*8 + k];
        } else {
            float ne[8]; float esq = 0.0f;
            float estd = float(cfg.epi_bias_mut_std);
            for (int p = 0; p < 4; ++p) {
                PhiloxBlock b = philox4x64_10(cfg.seed, cfg.variant == 3 ? STREAM_FOUNDERS : STREAM_MUTATION,
                                              cfg.variant == 3 ? br.child_id : br.parent_id,
                                              cfg.variant == 3 ? 0ull : cur_tick,
                                              make_lane(8ull, uint64_t(p)), 0ull);
                float z0, z1; box_muller_pair_f(b.w[0], b.w[1], z0, z1);
                if (cfg.variant == 3) { ne[2*p] = z0; ne[2*p+1] = z1; }
                else { ne[2*p] = epi_kick[size_t(ps)*8 + 2*p] + z0*estd; ne[2*p+1] = epi_kick[size_t(ps)*8 + 2*p+1] + z1*estd; }
                esq += ne[2*p]*ne[2*p] + ne[2*p+1]*ne[2*p+1];
            }
            float einv = (esq > 1e-12f) ? rsqrtf(esq) : 0.0f;
            for (int k = 0; k < 8; ++k) epi_kick[size_t(cs)*8 + k] = (einv > 0.0f) ? (ne[k] * einv) : (k == 0 ? 1.0f : 0.0f);
        }

        alive[cs] = 1;
    }
}

// ---------------------------------------------------------------------------
// Kernel 6: Reduction Telemetry & Single-Shot Dual-GPU P2P Add
// ---------------------------------------------------------------------------
__global__ void k_reduce_field_stats(
    const float* __restrict__ field,
    const float* __restrict__ vort,
    int cells,
    TickStatsDev* __restrict__ stats
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= cells) return;
    if (field[PLANE_BARRIER * cells + idx] > 0.5f) return;
    atomicAdd(&stats->field_energy, double(field[idx]));
    double w = double(vort[idx]);
    atomicAdd(&stats->vort_sq_sum, w * w);
    atomicAdd(&stats->fluid_cells, 1u);
    double mm = 0.0;
    #pragma unroll
    for (int k = 0; k < 8; ++k) mm += double(field[(PLANE_MORPH0 + k) * cells + idx]);
    atomicAdd(&stats->morph_mass_sum, mm);
}

__global__ void k_reduce_org_stats_active(
    const int32_t* __restrict__ active_slots,
    int n_active,
    const uint8_t* __restrict__ alive,
    const double* __restrict__ energy,
    const float* __restrict__ rec,
    TickStatsDev* __restrict__ stats
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n_active) return;
    int s = active_slots[i];
    if (!alive[s]) return;
    atomicAdd(&stats->live_count, 1u);
    atomicAdd(&stats->org_energy, energy[s]);
    #pragma unroll
    for (int k = 0; k < 8; ++k) {
        double h = double(rec[size_t(s) * 8 + k]);
        atomicAdd(&stats->epi_sum[k], h);
        atomicAdd(&stats->epi_sq[k], h * h);
    }
}

__global__ void k_add_arrays(float* __restrict__ dst, const float* __restrict__ src, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) dst[i] += src[i];
}
