#pragma once
// FrankenLife Version 3 (`field-ecology-v3`) Ada Lovelace CUDA Physics &
// Warp-Coalesced Independent Neural Controller Kernels (`V3-10`).
//
// Strictly preserves INV-01..INV-05, INV-07, INV-08 (pure-field O(N)),
// INV-11 (semantic Philox4x64-10 RNG), and INV-13 (100% independent per-organism
// F16 neural weights with O(1) free-list slot pool).

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cmath>
#include <cstdint>

#include "v3_io.cuh"

// ---------------------------------------------------------------------------
// Device-side helpers & Philox4x64-10 Semantic RNG (INV-11)
// ---------------------------------------------------------------------------
__device__ __forceinline__ double dev_rem_euclid(double x, double m) {
    double r = fmod(x, m);
    return (r < 0.0) ? (r + m) : r;
}

__device__ __forceinline__ int dev_mod_i(int x, int m) {
    int r = x % m;
    return (r < 0) ? (r + m) : r;
}

__device__ __forceinline__ double dev_sigmoid(double x) {
    if (x >= 0.0) {
        double e = exp(-x);
        return 1.0 / (1.0 + e);
    } else {
        double e = exp(x);
        return e / (1.0 + e);
    }
}

__device__ __forceinline__ double dev_expm1_neg(double x) {
    if (x <= 0.0) return 0.0;
    return -expm1(-x);
}

// NumPy/FrankenNumPy-compatible Philox4x64-10 bijection (counter + 1 mod 2^256)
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
    // NumPy increments the 256-bit counter by 1 before generating a block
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

// Stream big-endian ASCII tags matching `flife-core::rng::Stream`
static constexpr uint64_t STREAM_FOUNDERS = 0x666f756e64657273ull; // "founders"
static constexpr uint64_t STREAM_MUTATION = 0x6d75746174696f6eull; // "mutation"
static constexpr uint64_t STREAM_BIRTH    = 0x6269727468696e67ull; // "birthing"

__device__ __forceinline__ uint64_t make_lane(uint64_t kind, uint64_t idx = 0ull) {
    return (kind << 48) | (idx & 0x0000ffffffffffffull);
}

__device__ __forceinline__ double half_open_unit(uint64_t word) {
    return double(word >> 12) * (1.0 / 4503599627370496.0);
}

__device__ __forceinline__ double open_unit(uint64_t word) {
    return (double(word >> 12) + 0.5) * (1.0 / 4503599627370496.0);
}

__device__ __forceinline__ void box_muller_pair(uint64_t w0, uint64_t w1, double& z0, double& z1) {
    double u1 = open_unit(w0);
    double u2 = half_open_unit(w1);
    double r = sqrt(-2.0 * log(u1));
    double ang = V3_TAU * u2;
    z0 = r * cos(ang);
    z1 = r * sin(ang);
}

__device__ __forceinline__ uint32_t stable_phase_dev(uint64_t id, uint32_t interval) {
    if (interval <= 1u) return 0u;
    // Matches splitmix / FNV phase mixing in Rust (even distribution across ticks)
    uint64_t x = id * 0x9E3779B97F4A7C15ull;
    x ^= (x >> 30);
    x *= 0xBF58476D1CE4E5B9ull;
    x ^= (x >> 27);
    return uint32_t(x % uint64_t(interval));
}

// ---------------------------------------------------------------------------
// Device-side bilinear sampling & barrier-masked CIC weights
// ---------------------------------------------------------------------------
__device__ __forceinline__ void sample_slice_grad(
    const float* __restrict__ plane,
    int gx, int gy, double hx, double hy,
    double px, double py,
    double& val, double& d_dx, double& d_dy
) {
    double fx = px / hx - 0.5;
    double fy = py / hy - 0.5;
    double fxf = floor(fx);
    double fyf = floor(fy);
    int ix0 = dev_mod_i(int(llround(fxf)), gx);
    int iy0 = dev_mod_i(int(llround(fyf)), gy);
    int ix1 = (ix0 + 1 < gx) ? (ix0 + 1) : 0;
    int iy1 = (iy0 + 1 < gy) ? (iy0 + 1) : 0;
    double tx = fx - fxf;
    double ty = fy - fyf;

    double v00 = double(plane[iy0 * gx + ix0]);
    double v10 = double(plane[iy0 * gx + ix1]);
    double v01 = double(plane[iy1 * gx + ix0]);
    double v11 = double(plane[iy1 * gx + ix1]);

    val  = (1.0 - ty) * ((1.0 - tx) * v00 + tx * v10) + ty * ((1.0 - tx) * v01 + tx * v11);
    d_dx = ((1.0 - ty) * (v10 - v00) + ty * (v11 - v01)) / hx;
    d_dy = ((1.0 - tx) * (v01 - v00) + tx * (v11 - v10)) / hy;
}

__device__ __forceinline__ void fluid_cic_weights_dev(
    const float* __restrict__ barrier,
    int gx, int gy, double hx, double hy,
    double px, double py,
    int idx[4], double w[4]
) {
    double fx = px / hx - 0.5;
    double fy = py / hy - 0.5;
    double fxf = floor(fx);
    double fyf = floor(fy);
    int ix0 = dev_mod_i(int(llround(fxf)), gx);
    int iy0 = dev_mod_i(int(llround(fyf)), gy);
    int ix1 = (ix0 + 1 < gx) ? (ix0 + 1) : 0;
    int iy1 = (iy0 + 1 < gy) ? (iy0 + 1) : 0;
    double tx = fx - fxf;
    double ty = fy - fyf;

    idx[0] = iy0 * gx + ix0;
    idx[1] = iy0 * gx + ix1;
    idx[2] = iy1 * gx + ix0;
    idx[3] = iy1 * gx + ix1;

    double raw[4] = {
        (1.0 - tx) * (1.0 - ty),
        tx * (1.0 - ty),
        (1.0 - tx) * ty,
        tx * ty
    };
    double sum = 0.0;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        if (barrier[idx[i]] <= 0.5f) {
            w[i] = raw[i];
            sum += raw[i];
        } else {
            w[i] = 0.0;
        }
    }
    if (sum > 0.0) {
        double inv = 1.0 / sum;
        #pragma unroll
        for (int i = 0; i < 4; ++i) w[i] *= inv;
    }
}

__device__ __forceinline__ int cell_of_pos_dev(double px, double py, int gx, int gy, double hx, double hy) {
    int ix = dev_mod_i(int(floor(px / hx)), gx);
    int iy = dev_mod_i(int(floor(py / hy)), gy);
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
// Kernel Group 1: Barrier-Masked Neumann Diffusion, Decay, Ambient, & Blur
// ---------------------------------------------------------------------------
__global__ void k_diffuse_step(
    const float* __restrict__ src,
    const float* __restrict__ barrier,
    float* __restrict__ dst,
    int gx, int gy, float ax, float ay, float decay_factor, int clamp_nonneg
) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= gx || y >= gy) return;
    int idx = y * gx + x;
    if (barrier[idx] > 0.5f) {
        dst[idx] = 0.0f;
        return;
    }
    int xw = (x > 0) ? (x - 1) : (gx - 1);
    int xe = (x + 1 < gx) ? (x + 1) : 0;
    int ys = (y > 0) ? (y - 1) : (gy - 1);
    int yn = (y + 1 < gy) ? (y + 1) : 0;
    int iw = y * gx + xw, ie = y * gx + xe, is = ys * gx + x, in_ = yn * gx + x;

    float ww = (barrier[iw] <= 0.5f) ? ax : 0.0f;
    float we = (barrier[ie] <= 0.5f) ? ax : 0.0f;
    float ws = (barrier[is] <= 0.5f) ? ay : 0.0f;
    float wn = (barrier[in_] <= 0.5f) ? ay : 0.0f;
    float wself = 1.0f - (ww + we + ws + wn);
    float val = wself * src[idx] + ww * src[iw] + we * src[ie] + ws * src[is] + wn * src[in_];
    if (clamp_nonneg && val < 0.0f) val = 0.0f;
    val *= decay_factor;
    if (clamp_nonneg && val < 0.0f) val = 0.0f;
    dst[idx] = val;
}

__global__ void k_ambient_sunlight(
    float* __restrict__ field, // 21 * cells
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

    double base_e = cfg.ambient_power * (cfg.hx * cfg.hy) * cfg.dt;
    double t_sec = (double(tick) + 0.5) * cfg.dt;
    double wave_phase = (cfg.ambient_wave_period > 0.0) ? (V3_TAU * (t_sec / cfg.ambient_wave_period)) : 0.0;
    double xn = (double(x) + 0.5) / double(gx);
    double yn = (double(y) + 0.5) / double(gy);
    double grad_f = 1.0 + cfg.ambient_grad_y * (2.0 * yn - 1.0);
    double wave = (cfg.ambient_wave_amp > 0.0) ? (cfg.ambient_wave_amp * sin(wave_phase + V3_TAU * xn)) : 0.0;
    double local_f = fmax(0.0, grad_f + wave);
    float add_e = float(base_e * local_f);
    if (add_e <= 0.0f) return;

    float before = field[idx];
    float after = before + add_e;
    double actual = double(after) - double(before);
    field[idx] = after;
    atomicAdd(d_ambient_sum, actual);

    double purity = fmax(0.0, fmin(0.999, cfg.ambient_chem_purity));
    if (purity > 0.0 && cfg.ambient_chem_mode != 0) {
        double v[8];
        if (cfg.ambient_chem_mode == 1) {
            double a = V3_TAU * yn;
            v[0] = cos(a); v[1] = sin(a);
            v[2] = cos(2.0 * a); v[3] = sin(2.0 * a);
            v[4] = cos(3.0 * a); v[5] = sin(3.0 * a);
            v[6] = cos(4.0 * a); v[7] = sin(4.0 * a);
        } else {
            double ax = V3_TAU * xn, ay = V3_TAU * yn;
            v[0] = cos(ax) * cos(ay); v[1] = sin(ax) * cos(ay);
            v[2] = cos(ax) * sin(ay); v[3] = sin(ax) * sin(ay);
            v[4] = cos(2.0 * ax + ay); v[5] = sin(2.0 * ax - ay);
            v[6] = cos(ax + 2.0 * ay); v[7] = sin(ax - 2.0 * ay);
        }
        double nsq = 0.0;
        #pragma unroll
        for (int k = 0; k < 8; ++k) nsq += v[k] * v[k];
        double norm = sqrt(nsq);
        if (norm > 1e-12) {
            double inv = 1.0 / norm;
            #pragma unroll
            for (int k = 0; k < 8; ++k) {
                field[(PLANE_MOMENT0 + k) * cells + idx] += float(actual * purity * v[k] * inv);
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
// Kernel Group 2: Steric Pressure + MAC Viscous Fluid + Upwind Advection
// ---------------------------------------------------------------------------
__global__ void k_scatter_density(
    const uint8_t* __restrict__ alive,
    const double* __restrict__ px,
    const double* __restrict__ py,
    const float* __restrict__ barrier,
    float* __restrict__ density,
    int cap, int gx, int gy, double hx, double hy
) {
    int s = blockIdx.x * blockDim.x + threadIdx.x;
    if (s >= cap || !alive[s]) return;
    int idx[4]; double w[4];
    fluid_cic_weights_dev(barrier, gx, gy, hx, hy, px[s], py[s], idx, w);
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        if (w[i] > 0.0) atomicAdd(&density[idx[i]], float(w[i]));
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
    double ex = fmax(0.0, double(density[idx]) - cfg.pressure_rest_rho);
    double raw = (cfg.pressure_eos_mode == 1) ? (cfg.pressure_kappa * ex)
               : (cfg.pressure_eos_mode == 3) ? (cfg.pressure_kappa * ex * ex * ex)
               : (cfg.pressure_kappa * ex * ex);
    pressure[idx] = float(fmin(raw, cfg.pressure_max));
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

// Flux-conservative donor-cell upwind advection (exact Theorem D.1 cone preservation!)
__global__ void k_upwind_advect_plane(
    const float* __restrict__ src,
    const float* __restrict__ ux, const float* __restrict__ uy,
    const float* __restrict__ barrier,
    float* __restrict__ dst,
    int gx, int gy, float dt_sub, float inv_hx, float inv_hy, int clamp_nonneg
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
    int iw = y * gx + xw, ie = y * gx + xe, is = ys * gx + x, in_ = yn * gx + x;

    auto face_vel_x = [&](int a, int b) -> float {
        if (barrier[a] > 0.5f || barrier[b] > 0.5f) return 0.0f;
        return 0.5f * (ux[a] + ux[b]);
    };
    auto face_vel_y = [&](int a, int b) -> float {
        if (barrier[a] > 0.5f || barrier[b] > 0.5f) return 0.0f;
        return 0.5f * (uy[a] + uy[b]);
    };

    float ue = face_vel_x(idx, ie);
    float uw = face_vel_x(iw, idx);
    float vn = face_vel_y(idx, in_);
    float vs = face_vel_y(is, idx);

    float fx_e = (ue >= 0.0f) ? (ue * src[idx]) : (ue * src[ie]);
    float fx_w = (uw >= 0.0f) ? (uw * src[iw])  : (uw * src[idx]);
    float fy_n = (vn >= 0.0f) ? (vn * src[idx]) : (vn * src[in_]);
    float fy_s = (vs >= 0.0f) ? (vs * src[is])  : (vs * src[idx]);

    float val = src[idx] - dt_sub * ((fx_e - fx_w) * inv_hx + (fy_n - fy_s) * inv_hy);
    if (clamp_nonneg && val < 0.0f) val = 0.0f;
    dst[idx] = val;
}

// ---------------------------------------------------------------------------
// Kernel 3: WARP-COALESCED 64-Input Sensing + Independent F16 Skip-Recurrent MLP
//           (1 warp = 32 lanes per live organism -> peak RTX 4090 bandwidth!)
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

__global__ void k_sense_and_mlp_warp(
    const uint8_t* __restrict__ alive,
    const uint64_t* __restrict__ birth_tick,
    const uint32_t* __restrict__ phase,
    uint8_t* __restrict__ held_valid,
    const double* __restrict__ px,
    const double* __restrict__ py,
    const double* __restrict__ vx,
    const double* __restrict__ vy,
    const double* __restrict__ heading,
    const double* __restrict__ energy,
    const double* __restrict__ dE,
    const float* __restrict__ affinity, // cap * 8
    float* __restrict__ rec,            // cap * 8 (updated in place when due)
    float* __restrict__ held_raw,       // cap * 52
    const __half* __restrict__ weights, // cap * total_params
    uint8_t* __restrict__ eval_flag,    // cap
    double* __restrict__ req_out,       // cap
    float* __restrict__ obs_grads,      // cap * 23 (gq[2], gm[16], gp[2], uf[2], vort[1])
    const float* __restrict__ obs_field, // 21 * cells
    const float* __restrict__ energy_far,
    const float* __restrict__ pressure,
    const float* __restrict__ vorticity,
    const float* __restrict__ wall_prox,
    float* __restrict__ d_demand,       // cells (atomicAdd)
    int cap, uint64_t next_tick, V3SimConfig cfg
) {
    __shared__ float sh_x[MLP_WARPS_PER_BLOCK][V3_INPUT_LEN];
    __shared__ float sh_h[MLP_WARPS_PER_BLOCK][128];

    int warp_in_blk = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int s = blockIdx.x * MLP_WARPS_PER_BLOCK + warp_in_blk;
    if (s >= cap || !alive[s]) return;

    int gx = int(cfg.gx), gy = int(cfg.gy);
    int cells = gx * gy;
    double hx = cfg.hx, hy = cfg.hy;
    double inv_area = 1.0 / (hx * hy);

    double ox = px[s], oy = py[s];
    double local_e_for_req = 0.0;

    // Lane 0 computes the 64-input SO(2) body-frame observation & caches gradients
    if (lane == 0) {
        double th = heading[s];
        double cos_t = cos(th), sin_t = sin(th);
        auto proj = [&](double rx, double ry, double& par, double& perp) {
            par  = rx * cos_t + ry * sin_t;
            perp = -rx * sin_t + ry * cos_t;
        };
        float* x = sh_x[warp_in_blk];
        float* g = obs_grads + size_t(s) * 23;

        // [0..3] Near energy
        double e_raw, dex, dey;
        sample_slice_grad(obs_field + PLANE_ENERGY * cells, gx, gy, hx, hy, ox, oy, e_raw, dex, dey);
        local_e_for_req = e_raw;
        double r0 = fmax(0.0, e_raw * inv_area);
        double dr0x = dex * inv_area, dr0y = dey * inv_area;
        double dq0 = r0 + cfg.energy_density_scale;
        double q0 = r0 / dq0;
        double dqdr0 = cfg.energy_density_scale / (dq0 * dq0);
        double gqx = dqdr0 * dr0x, gqy = dqdr0 * dr0y;
        g[0] = float(gqx); g[1] = float(gqy);
        double p0, p1;
        proj(gqx, gqy, p0, p1);
        x[0] = float(q0);
        x[1] = float(tanh(cfg.grad_len_scale * p0));
        x[2] = float(tanh(cfg.grad_len_scale * p1));

        // [3..6] Far energy
        double ef, defx, defy;
        sample_slice_grad(energy_far, gx, gy, hx, hy, ox, oy, ef, defx, defy);
        double rf = fmax(0.0, ef * inv_area);
        double dqf = rf + cfg.energy_density_scale;
        double qf = rf / dqf;
        double dqdrf = cfg.energy_density_scale / (dqf * dqf);
        proj(dqdrf * defx * inv_area, dqdrf * defy * inv_area, p0, p1);
        x[3] = float(qf);
        x[4] = float(tanh(cfg.grad_len_scale * p0));
        x[5] = float(tanh(cfg.grad_len_scale * p1));

        // [6..18] 8D conserved composition + affinity & symplectic gradients
        double inv_comp = 1.0 / (r0 + cfg.comp_floor);
        float aff[8];
        #pragma unroll
        for (int k = 0; k < 8; ++k) aff[k] = affinity[size_t(s) * 8 + k];
        double symp[8] = {-aff[1], aff[0], -aff[3], aff[2], -aff[5], aff[4], -aff[7], aff[6]};
        double gax = 0.0, gay = 0.0, gtx = 0.0, gty = 0.0;
        for (int k = 0; k < 8; ++k) {
            double mk_r, dmx, dmy;
            sample_slice_grad(obs_field + (PLANE_MOMENT0 + k) * cells, gx, gy, hx, hy, ox, oy, mk_r, dmx, dmy);
            double mk = mk_r * inv_area;
            double zk = fmax(-1.0, fmin(1.0, mk * inv_comp));
            double dzkx = (dmx * inv_area - zk * dr0x) * inv_comp;
            double dzky = (dmy * inv_area - zk * dr0y) * inv_comp;
            x[6 + k] = float(zk);
            gax += double(aff[k]) * dzkx; gay += double(aff[k]) * dzky;
            gtx += symp[k] * dzkx;        gty += symp[k] * dzky;
        }
        proj(gax, gay, p0, p1);
        x[14] = float(tanh(cfg.grad_len_scale * p0));
        x[15] = float(tanh(cfg.grad_len_scale * p1));
        proj(gtx, gty, p0, p1);
        x[16] = float(tanh(cfg.grad_len_scale * p0));
        x[17] = float(tanh(cfg.grad_len_scale * p1));

        // [18..42] 8 Multi-scale morphogens
        for (int k = 0; k < 8; ++k) {
            double sk_r, dsx, dsy;
            sample_slice_grad(obs_field + (PLANE_MORPH0 + k) * cells, gx, gy, hx, hy, ox, oy, sk_r, dsx, dsy);
            double sk = fmax(0.0, sk_r);
            double ds = sk + cfg.morph_sense_scale;
            double sn = sk / ds;
            double dsn = cfg.morph_sense_scale / (ds * ds);
            double gx_m = dsn * dsx, gy_m = dsn * dsy;
            g[2 + 2 * k]     = float(gx_m);
            g[2 + 2 * k + 1] = float(gy_m);
            proj(gx_m, gy_m, p0, p1);
            x[18 + 3 * k]     = float(sn);
            x[18 + 3 * k + 1] = float(tanh(cfg.morph_grad_scale * p0));
            x[18 + 3 * k + 2] = float(tanh(cfg.morph_grad_scale * p1));
        }

        // [42..45] Steric density + pressure gradient
        double rho_r, drx, dry, pr_r, dpx, dpy;
        sample_slice_grad(obs_field + PLANE_DENSITY * cells, gx, gy, hx, hy, ox, oy, rho_r, drx, dry);
        sample_slice_grad(pressure, gx, gy, hx, hy, ox, oy, pr_r, dpx, dpy);
        g[18] = float(dpx); g[19] = float(dpy);
        double rho = fmax(0.0, rho_r);
        proj(dpx, dpy, p0, p1);
        x[42] = float(rho / (rho + cfg.density_sense_scale));
        x[43] = float(tanh(cfg.grad_len_scale * p0));
        x[44] = float(tanh(cfg.grad_len_scale * p1));

        // [45..48] Relative fluid velocity + vorticity
        double ux_l, uy_l, vt_l, tmp1, tmp2;
        sample_slice_grad(obs_field + PLANE_UX * cells, gx, gy, hx, hy, ox, oy, ux_l, tmp1, tmp2);
        sample_slice_grad(obs_field + PLANE_UY * cells, gx, gy, hx, hy, ox, oy, uy_l, tmp1, tmp2);
        sample_slice_grad(vorticity, gx, gy, hx, hy, ox, oy, vt_l, tmp1, tmp2);
        g[20] = float(ux_l); g[21] = float(uy_l); g[22] = float(vt_l);
        proj(ux_l - vx[s], uy_l - vy[s], p0, p1);
        x[45] = float(tanh(p0 / cfg.velocity_scale));
        x[46] = float(tanh(p1 / cfg.velocity_scale));
        x[47] = float(tanh(vt_l * 0.5));

        // [48..51] Smooth barrier proximity + gradient
        double bv, dbx, dby;
        sample_slice_grad(wall_prox, gx, gy, hx, hy, ox, oy, bv, dbx, dby);
        proj(dbx, dby, p0, p1);
        x[48] = float(fmax(0.0, fmin(1.0, bv)));
        x[49] = float(tanh(cfg.grad_len_scale * p0));
        x[50] = float(tanh(cfg.grad_len_scale * p1));

        // [51..56] Intrinsic states
        proj(vx[s], vy[s], p0, p1);
        double ep = fmax(0.0, energy[s]);
        double age_s = double(next_tick > birth_tick[s] ? (next_tick - birth_tick[s] - 1ull) : 0ull) * cfg.dt;
        x[51] = float(ep / (ep + cfg.internal_energy_scale));
        x[52] = float(age_s / (age_s + cfg.age_scale_sec));
        x[53] = float(tanh(p0 / cfg.velocity_scale));
        x[54] = float(tanh(p1 / cfg.velocity_scale));
        x[55] = float(tanh(dE[s] / cfg.energy_change_scale));

        // [56..64] Recurrent epigenetic state (zeroed if feedforward A/B mode!)
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            x[56 + k] = cfg.recurrent_enabled ? rec[size_t(s) * 8 + k] : 0.0f;
        }
    }
    __syncwarp();

    bool due = (!held_valid[s]) || (uint32_t(next_tick % uint64_t(cfg.eval_interval)) == phase[s]);
    if (due) {
        float* out_row = held_raw + size_t(s) * V3_RAW_OUT_LEN;
        if (cfg.variant == 1) {
            // ChemistryOnly ablation: zero neural controller outputs
            for (int o = lane; o < V3_RAW_OUT_LEN; o += 32) out_row[o] = 0.0f;
        } else {
            const __half* W = weights + size_t(s) * cfg.total_params;
            const int H = int(cfg.hidden_width);
            const float* x = sh_x[warp_in_blk];

            // Layer 0: h[0..H] = tanh(W0 * x + b0) — 100% coalesced half2 loads!
            for (int h = 0; h < H; ++h) {
                const __half2* row2 = reinterpret_cast<const __half2*>(W + h * V3_INPUT_LEN);
                float2 wf = __half22float2(row2[lane]);
                float acc = wf.x * x[2 * lane] + wf.y * x[2 * lane + 1];
                acc = warp_sum(acc);
                if (lane == 0) {
                    acc += __half2float(W[cfg.b0_offset + h]);
                    sh_h[warp_in_blk][h] = tanhf(acc);
                }
            }
            __syncwarp();

            // Layer 1 + direct skip: y[0..52] = W1 * h + b1 + W_skip * x
            for (int o = 0; o < V3_RAW_OUT_LEN; ++o) {
                const __half* w1_row = W + cfg.w1_offset + o * H;
                float acc = 0.0f;
                for (int h = lane; h < H; h += 32) {
                    acc += __half2float(w1_row[h]) * sh_h[warp_in_blk][h];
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
            eval_flag[s] = 1;
            if (cfg.recurrent_enabled) {
                float* h_row = rec + size_t(s) * 8;
                for (int k = 0; k < 8; ++k) {
                    double cand = tanh(double(out_row[36 + k]));
                    double gate = dev_sigmoid(double(out_row[44 + k]) - cfg.epi_gate_bias);
                    double hn = (1.0 - gate) * double(h_row[k]) + gate * cand;
                    h_row[k] = float(fmax(-1.0, fmin(1.0, hn)));
                }
            } else {
                float* h_row = rec + size_t(s) * 8;
                for (int k = 0; k < 8; ++k) h_row[k] = 0.0f;
            }
        }
    } else if (lane == 0) {
        eval_flag[s] = 0;
        if (!cfg.recurrent_enabled) {
            float* h_row = rec + size_t(s) * 8;
            for (int k = 0; k < 8; ++k) h_row[k] = 0.0f;
        }
    }

    // Lane 0 computes Michaelis-Menten uptake demand and scatters CIC into d_demand
    if (lane == 0) {
        double raw34 = double(held_raw[size_t(s) * V3_RAW_OUT_LEN + 34]);
        double throttle = cfg.uptake_throttle_floor + (1.0 - cfg.uptake_throttle_floor) * dev_sigmoid(raw34);
        double local_r = fmax(0.0, local_e_for_req * inv_area);
        double sat = local_r / (local_r + cfg.uptake_half_sat);
        double req = cfg.uptake_cap * cfg.dt * throttle * sat;
        req_out[s] = req;
        if (req > 0.0) {
            int idx[4]; double w[4];
            fluid_cic_weights_dev(obs_field + PLANE_BARRIER * cells, gx, gy, hx, hy, ox, oy, idx, w);
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                if (w[i] > 0.0) atomicAdd(&d_demand[idx[i]], float(req * w[i]));
            }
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
// Kernel 4b: Per-Organism Ordered Budget Settlement (Phase 4a..4g)
// ---------------------------------------------------------------------------
__device__ __forceinline__ void atomic_dep_conserved(
    float* __restrict__ dep_e,
    float* __restrict__ dep_m, // 8 * cells
    const float* __restrict__ barrier,
    int gx, int gy, double hx, double hy, int cells,
    double px, double py, double amount, const double dir[8]
) {
    if (amount <= 0.0 || !isfinite(amount)) return;
    int idx[4]; double w[4];
    fluid_cic_weights_dev(barrier, gx, gy, hx, hy, px, py, idx, w);
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        if (w[i] <= 0.0) continue;
        float ae = float(amount * w[i]);
        if (ae <= 0.0f) continue;
        atomicAdd(&dep_e[idx[i]], ae);
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            atomicAdd(&dep_m[k * cells + idx[i]], float(double(ae) * dir[k]));
        }
    }
}

__global__ void k_settle_organisms(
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
    const double* __restrict__ req_in,
    const float* __restrict__ obs_grads,
    const float* __restrict__ obs_field,
    const float* __restrict__ grant_ratio,
    float* __restrict__ dep_e,
    float* __restrict__ dep_m, // 8 * cells
    float* __restrict__ dep_s, // 8 * cells
    float* __restrict__ imp_x,
    float* __restrict__ imp_y,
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
    int s = blockIdx.x * blockDim.x + threadIdx.x;
    if (s >= cap || !alive[s]) return;

    int gx = int(cfg.gx), gy = int(cfg.gy), cells = gx * gy;
    double hx = cfg.hx, hy = cfg.hy, dt = cfg.dt;
    const float* barrier = obs_field + PLANE_BARRIER * cells;

    double ox = px[s], oy = py[s], ovx = vx[s], ovy = vy[s], oth = heading[s];
    double e0 = energy[s];
    double budget = e0;
    auto pay_budget = [&](double req) -> double {
        if (req <= 0.0 || budget <= 0.0) return 0.0;
        double paid = (req >= budget) ? budget : req;
        budget -= paid;
        if (budget < 0.0) budget = 0.0;
        return paid;
    };

    double aff[8];
    #pragma unroll
    for (int k = 0; k < 8; ++k) aff[k] = double(affinity[size_t(s) * 8 + k]);
    const float* raw = held_raw + size_t(s) * V3_RAW_OUT_LEN;
    const float* g = obs_grads + size_t(s) * 23;

    // 4a. Collect exact granted packet from obs_field & settle 8D chemistry + toxicity
    double req = req_in[s];
    double grant_e = 0.0;
    double grant_m[8] = {0,0,0,0,0,0,0,0};
    if (req > 0.0) {
        int cidx[4]; double cw[4];
        fluid_cic_weights_dev(barrier, gx, gy, hx, hy, ox, oy, cidx, cw);
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            if (cw[i] <= 0.0) continue;
            float r = grant_ratio[cidx[i]];
            float ec = obs_field[cidx[i]];
            if (r <= 0.0f || ec <= 0.0f) continue;
            double ge = req * cw[i] * double(r);
            grant_e += ge;
            double inv_ec = 1.0 / double(ec);
            #pragma unroll
            for (int k = 0; k < 8; ++k) {
                grant_m[k] += ge * (double(obs_field[(PLANE_MOMENT0 + k) * cells + cidx[i]]) * inv_ec);
            }
        }
    }

    if (grant_e > 0.0) {
        double inv_u = 1.0 / grant_e;
        double z_nsq = 0.0, align = 0.0;
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            double zk = fmax(-1.0, fmin(1.0, grant_m[k] * inv_u));
            z_nsq += zk * zk;
            align += aff[k] * zk;
        }
        double z_norm = fmin(1.0, sqrt(z_nsq));
        double cos_a = (z_norm > 1e-12) ? fmax(-1.0, fmin(1.0, align / z_norm)) : 0.0;
        double eff_max = fmax(0.0, fmin(1.0, cfg.max_efficiency));
        double eff_min = fmax(0.0, fmin(eff_max, eff_max * 0.15));
        double eff_neu = 0.5 * (eff_min + eff_max);
        double pol_eff = eff_min + (eff_max - eff_min) * (0.5 * (1.0 + cos_a));
        double eff = fmax(0.0, fmin(1.0, (1.0 - z_norm) * eff_neu + z_norm * pol_eff));
        double gain = fmin(grant_e, grant_e * eff);
        double unconv = fmax(0.0, grant_e - gain);

        double waste_want = (cfg.symp_waste_frac > 0.0 && unconv > 0.0) ? (unconv * cfg.symp_waste_frac) : 0.0;
        if (waste_want > 0.0) {
            double wdir[8] = {-aff[1], aff[0], -aff[3], aff[2], -aff[5], aff[4], -aff[7], aff[6]};
            atomic_dep_conserved(dep_e, dep_m, barrier, gx, gy, hx, hy, cells, ox, oy, waste_want, wdir);
        }
        atomicAdd(&stats->unconverted_uptake, fmax(0.0, unconv - waste_want));
        budget += gain;

        double tox_m = fmax(0.0, -align);
        if (cfg.toxicity_sens > 0.0 && tox_m > 0.0) {
            double paid = pay_budget(cfg.toxicity_sens * grant_e * tox_m);
            if (paid > 0.0) atomicAdd(&stats->toxicity_flow, paid);
        }
    }

    // 4b. Maintenance (basal * senescence + sensor + controller)
    if (budget > 0.0) {
        double age_s = double(cur_tick >= birth_tick[s] ? (cur_tick - birth_tick[s]) : 0ull) * dt;
        double sen = 1.0;
        if (cfg.sen_scale_sec > 0.0) {
            double r = age_s / cfg.sen_scale_sec;
            sen = fmin(cfg.sen_max_mult, 1.0 + r * r);
        }
        double p_b = pay_budget(cfg.basal_cost * dt * sen);
        double p_s = pay_budget(cfg.sensor_cost * dt);
        double p_c = eval_flag[s] ? pay_budget(double(cfg.total_params) * cfg.neural_cost_per_param) : 0.0;
        atomicAdd(&stats->maintenance_flow, p_b + p_s + p_c);
    }

    // 4c. Fluid-coupled affordable motion + Newton's 3rd-law recoil + wall reflection
    double nx = ox, ny = oy, nvx = ovx, nvy = ovy, nth = oth;
    if (budget > 0.0) {
        double cos_t = cos(oth), sin_t = sin(oth);
        double t_par = tanh(double(raw[0])), t_perp = tanh(double(raw[1]));
        double turn_n = tanh(double(raw[2])), w_q = tanh(double(raw[3]));

        double ax = cfg.thrust_gain * (t_par * cos_t - t_perp * sin_t) + cfg.nut_chemo_gain * w_q * double(g[0]);
        double ay = cfg.thrust_gain * (t_par * sin_t + t_perp * cos_t) + cfg.nut_chemo_gain * w_q * double(g[1]);
        if (cfg.morph_enabled && cfg.morph_chemo_gain > 0.0) {
            #pragma unroll
            for (int k = 0; k < 8; ++k) {
                double wk = cfg.morph_chemo_gain * tanh(double(raw[4 + k]));
                ax += wk * double(g[2 + 2 * k]);
                ay += wk * double(g[2 + 2 * k + 1]);
            }
        }
        double amag = hypot(ax, ay);
        if (amag > cfg.max_accel && amag > 0.0) {
            double sc = cfg.max_accel / amag;
            ax *= sc; ay *= sc;
        }
        double apx = cfg.pressure_enabled ? (-cfg.pressure_force_gain * double(g[18])) : 0.0;
        double apy = cfg.pressure_enabled ? (-cfg.pressure_force_gain * double(g[19])) : 0.0;
        double agx = cfg.env_enabled ? cfg.gravity_x : 0.0;
        double agy = cfg.env_enabled ? cfg.gravity_y : 0.0;
        double ufx = cfg.fluid_enabled ? double(g[20]) : 0.0;
        double ufy = cfg.fluid_enabled ? double(g[21]) : 0.0;

        double vrx = cfg.drag_decay * (ovx - ufx) + cfg.drag_force_coeff * (ax + apx + agx);
        double vry = cfg.drag_decay * (ovy - ufy) + cfg.drag_force_coeff * (ay + apy + agy);
        double vpx = ufx + vrx, vpy = ufy + vry;
        double spd = hypot(vpx, vpy);
        if (spd > cfg.max_speed && spd > 0.0) {
            double sc = cfg.max_speed / spd;
            vpx *= sc; vpy *= sc;
            vrx = vpx - ufx; vry = vpy - ufy;
        }
        double cost_m = cfg.motion_cost_coeff * dt * (vrx * vrx + vry * vry);
        double afford = 1.0;
        if (cost_m > 0.0) {
            if (cost_m > budget) {
                afford = sqrt(fmax(0.0, budget / cost_m));
                vrx *= afford; vry *= afford;
                vpx = ufx + vrx; vpy = ufy + vry;
            }
            double pm = pay_budget(cost_m);
            if (pm > 0.0) atomicAdd(&stats->motion_flow, pm);
        }

        if (cfg.fluid_enabled && cfg.fluid_react > 0.0) {
            double rc = -cfg.fluid_react * afford * dt;
            int cidx[4]; double cw[4];
            fluid_cic_weights_dev(barrier, gx, gy, hx, hy, ox, oy, cidx, cw);
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                if (cw[i] > 0.0) {
                    atomicAdd(&imp_x[cidx[i]], float(rc * ax * cw[i]));
                    atomicAdd(&imp_y[cidx[i]], float(rc * ay * cw[i]));
                }
            }
        }

        double vort_l = cfg.fluid_enabled ? (cfg.fluid_vort_turn * 0.5 * double(g[22])) : 0.0;
        nth = dev_rem_euclid(oth + dt * (turn_n * cfg.turn_rate_limit + vort_l), V3_TAU);

        // Sub-stepped specular barrier reflection
        double max_step = 0.4 * fmin(hx, hy);
        double dist = hypot(vpx * dt, vpy * dt);
        int subs = (dist > max_step && max_step > 0.0) ? min(32, int(ceil(dist / max_step))) : 1;
        double dts = dt / double(subs);
        double rest = fmax(0.0, fmin(1.0, cfg.wall_restitution));
        double cx = dev_rem_euclid(ox, cfg.world_w);
        double cy = dev_rem_euclid(oy, cfg.world_h);
        double cvx = vpx, cvy = vpy;
        for (int st = 0; st < subs; ++st) {
            double tx = dev_rem_euclid(cx + cvx * dts, cfg.world_w);
            if (barrier[cell_of_pos_dev(tx, cy, gx, gy, hx, hy)] > 0.5f) cvx *= -rest;
            else cx = tx;
            double ty = dev_rem_euclid(cy + cvy * dts, cfg.world_h);
            if (barrier[cell_of_pos_dev(cx, ty, gx, gy, hx, hy)] > 0.5f) cvy *= -rest;
            else cy = ty;
        }
        nx = cx; ny = cy; nvx = cvx; nvy = cvy;
    }

    // 4d. Paid morphogen secretion (Flow::Signaling)
    if (budget > 0.0 && cfg.morph_enabled) {
        double max_m = cfg.morph_max_rate * dt;
        if (max_m > 0.0) {
            int cidx[4]; double cw[4];
            fluid_cic_weights_dev(barrier, gx, gy, hx, hy, nx, ny, cidx, cw);
            for (int k = 0; k < 8 && budget > 0.0; ++k) {
                double rate = dev_sigmoid(double(raw[12 + k]));
                if (rate <= 0.01) continue;
                double m_req = rate * max_m;
                double c_req = m_req * cfg.morph_sec_cost;
                double m_act = m_req;
                if (c_req > 0.0) {
                    double paid = pay_budget(c_req);
                    if (paid <= 0.0) continue;
                    atomicAdd(&stats->signaling_flow, paid);
                    m_act = m_req * (paid / c_req);
                }
                #pragma unroll
                for (int i = 0; i < 4; ++i) {
                    if (cw[i] > 0.0) atomicAdd(&dep_s[k * cells + cidx[i]], float(m_act * cw[i]));
                }
            }
        }
    }

    // 4e. Conserved emission + lytic antagonistic emission at post-motion pos
    if (budget > 0.0) {
        double e_gate = dev_sigmoid(double(raw[20]));
        if (e_gate > cfg.emit_gate_thresh) {
            double edir[8]; double nsq = 0.0;
            #pragma unroll
            for (int k = 0; k < 8; ++k) { edir[k] = double(raw[22 + k]); nsq += edir[k] * edir[k]; }
            double norm = sqrt(nsq);
            if (norm > cfg.emit_zero_dir) {
                double inv = 1.0 / norm;
                #pragma unroll
                for (int k = 0; k < 8; ++k) edir[k] *= inv;
                double frac = fmax(0.0, fmin(1.0, dev_expm1_neg(cfg.emit_max_rate * dev_sigmoid(double(raw[21])) * dt)));
                double paid = pay_budget(budget * frac);
                if (paid > 0.0) {
                    double dep_amt = paid * cfg.emit_transfer_eff;
                    atomic_dep_conserved(dep_e, dep_m, barrier, gx, gy, hx, hy, cells, nx, ny, dep_amt, edir);
                    atomicAdd(&stats->unconverted_uptake, paid - dep_amt);
                }
            }
        }
    }
    if (budget > 0.0 && cfg.lysis_enabled && cfg.lysis_rate > 0.0) {
        double ly = dev_sigmoid(double(raw[35]));
        if (ly > 0.5) {
            double str = (ly - 0.5) * 2.0;
            double frac = fmax(0.0, fmin(1.0, dev_expm1_neg(cfg.lysis_rate * str * dt)));
            double paid = pay_budget(budget * frac);
            if (paid > 0.0) {
                double adir[8];
                #pragma unroll
                for (int k = 0; k < 8; ++k) adir[k] = -aff[k];
                double dep_amt = paid * cfg.lysis_eff;
                atomic_dep_conserved(dep_e, dep_m, barrier, gx, gy, hx, hy, cells, nx, ny, dep_amt, adir);
                atomicAdd(&stats->unconverted_uptake, paid - dep_amt);
            }
        }
    }

    // 4f. Reproduction proposal (O(1) atomic free-list pop + birth queue!)
    uint64_t next_tick = cur_tick + 1ull;
    if (budget > 0.0 && cur_tick >= cooldown_until[s] && budget >= cfg.repro_min_parent_before) {
        double brate = cfg.repro_max_rate * dev_sigmoid(double(raw[30]));
        double bprob = fmax(0.0, fmin(1.0, dev_expm1_neg(brate * dt)));
        if (bprob > 0.0) {
            PhiloxBlock bb = philox4x64_10(cfg.seed, STREAM_BIRTH, org_id[s], cur_tick, make_lane(10ull, 0ull), 0ull);
            if (half_open_unit(bb.w[0]) < bprob) {
                double beta = cfg.repro_min_frac + (cfg.repro_max_frac - cfg.repro_min_frac) * dev_sigmoid(double(raw[31]));
                beta = fmax(cfg.repro_min_frac, fmin(cfg.repro_max_frac, beta));
                double avail_after = budget - cfg.birth_energy;
                double child_e = avail_after * beta;
                double parent_after = avail_after - child_e;
                if (avail_after > 0.0 && child_e >= cfg.repro_min_child && parent_after >= cfg.repro_min_parent_after) {
                    int32_t popped_idx = atomicSub(d_free_top, 1) - 1;
                    if (popped_idx < 0) {
                        atomicAdd(&stats->refused_births, 1u);
                    } else {
                        int32_t q_idx = atomicAdd(d_birth_count, 1);
                        if (q_idx >= max_births_tick) {
                            // Queue full this tick: return slot via dead_queue cleanly without charging parent
                            int32_t dq = atomicAdd(d_dead_count, 1);
                            if (dq < cap) dead_queue[dq] = free_stack[popped_idx];
                            atomicAdd(&stats->refused_births, 1u);
                        } else {
                            int32_t c_slot = free_stack[popped_idx];
                            double paid_tot = pay_budget(cfg.birth_energy + child_e);
                            double actual_ce = fmin(child_e, paid_tot);
                            atomicAdd(&stats->maintenance_flow, fmax(0.0, paid_tot - actual_ce));

                            uint64_t cid = uint64_t(atomicAdd(d_next_org_id, (unsigned long long)(id_stride)));
                            double bud_ang = cfg.oriented_budding
                                ? (nth + V3_PI * tanh(double(raw[32])))
                                : (half_open_unit(bb.w[1]) * V3_TAU);
                            double cpx = dev_rem_euclid(nx + cfg.bud_offset_radius * cos(bud_ang), cfg.world_w);
                            double cpy = dev_rem_euclid(ny + cfg.bud_offset_radius * sin(bud_ang), cfg.world_h);
                            if (barrier[cell_of_pos_dev(cpx, cpy, gx, gy, hx, hy)] > 0.5f) {
                                cpx = nx; cpy = ny;
                            }

                            BirthReq br;
                            br.parent_slot = s;
                            br.child_slot = c_slot;
                            br.parent_id = org_id[s];
                            br.child_id = cid;
                            br.lineage = lineage[s];
                            br.generation = gen[s] + 1u;
                            br.birth_tick = next_tick;
                            br.cooldown_until = next_tick + cfg.cooldown_ticks;
                            br.phase = stable_phase_dev(cid, cfg.eval_interval);
                            br.px = cpx; br.py = cpy; br.vx = nvx; br.vy = nvy;
                            br.heading = dev_rem_euclid(bud_ang, V3_TAU);
                            br.energy = actual_ce;

                            double kick_amp = cfg.recurrent_enabled
                                ? (dev_sigmoid(double(raw[33])) * cfg.asym_div_kick)
                                : 0.0;
                            #pragma unroll
                            for (int k = 0; k < 8; ++k) {
                                float hk = cfg.recurrent_enabled ? rec[size_t(s) * 8 + k] : 0.0f;
                                if (kick_amp > 0.0) {
                                    hk = fmaxf(-1.0f, fminf(1.0f, hk + float(kick_amp) * epi_kick[size_t(s) * 8 + k]));
                                }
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

    // 4g. Exhaustion / death settlement vs live commit (dead slots reclaimed AFTER births -> zero race!)
    if (budget <= 0.0) {
        alive[s] = 0;
        int32_t dq = atomicAdd(d_dead_count, 1);
        if (dq >= 0 && dq < cap) dead_queue[dq] = s;
        atomicAdd(&stats->deaths, 1u);
    } else {
        px[s] = nx; py[s] = ny; vx[s] = nvx; vy[s] = nvy;
        heading[s] = nth;
        energy[s] = budget;
        dE[s] = (budget - e0) / dt;
    }
}

// Reclaim dead slots back onto free_stack AFTER k_apply_births_warp completes (100% race-free!)
__global__ void k_reclaim_dead_slots(
    int32_t* __restrict__ free_stack,
    int32_t* __restrict__ d_free_top,
    const int32_t* __restrict__ dead_queue,
    int32_t dead_count,
    int32_t cap
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    // Clamp any negative free_top from concurrent refused births first via base offset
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
// Kernel 4c: Apply Atomic Deposits + Fluid Recoils + Strict Cone Contraction
// ---------------------------------------------------------------------------
__global__ void k_apply_deposits_and_cone(
    float* __restrict__ next_field,
    const float* __restrict__ dep_e,
    const float* __restrict__ dep_m,
    const float* __restrict__ dep_s,
    const float* __restrict__ imp_x,
    const float* __restrict__ imp_y,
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

    float e = fmaxf(0.0f, next_field[idx] + dep_e[idx]);
    next_field[idx] = e;
    double norm_sq = 0.0;
    double m[8];
    #pragma unroll
    for (int k = 0; k < 8; ++k) {
        double mk = double(next_field[(PLANE_MOMENT0 + k) * cells + idx]) + double(dep_m[k * cells + idx]);
        m[k] = mk;
        norm_sq += mk * mk;
    }
    if (e <= 0.0f) {
        #pragma unroll
        for (int k = 0; k < 8; ++k) next_field[(PLANE_MOMENT0 + k) * cells + idx] = 0.0f;
    } else {
        double norm = sqrt(norm_sq);
        double scale = (norm > double(e)) ? ((double(e) / norm) * (1.0 - 4.0 * 1.1920929e-7)) : 1.0;
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            next_field[(PLANE_MOMENT0 + k) * cells + idx] = float(m[k] * scale);
        }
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
//           (1 warp = 32 lanes per newborn -> ~30 ns per independent genome!)
// ---------------------------------------------------------------------------
__device__ __forceinline__ __half clamp_h16(double v) {
    if (!isfinite(v)) return __float2half(0.0f);
    return __float2half(float(fmax(-16.0, fmin(16.0, v))));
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

    if (cfg.variant == 3) {
        // FreshOffspring ablation: draw fresh founder genome from child_id
        double s_w0 = sqrt(1.0 / double(V3_INPUT_LEN));
        double s_w1 = sqrt(1.0 / double(cfg.hidden_width));
        double s_sk = 0.35 * s_w0;
        for (uint32_t base = lane * 4u; base < P; base += 128u) {
            PhiloxBlock b = philox4x64_10(cfg.seed, STREAM_FOUNDERS, br.child_id, 0ull, make_lane(2ull, 0ull), uint64_t(base >> 2));
            double n[4];
            box_muller_pair(b.w[0], b.w[1], n[0], n[1]);
            box_muller_pair(b.w[2], b.w[3], n[2], n[3]);
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                uint32_t idx = base + uint32_t(j);
                if (idx >= P) break;
                double sc = (idx < cfg.b0_offset) ? s_w0
                          : (idx < cfg.w1_offset) ? 0.25
                          : (idx < cfg.b1_offset) ? s_w1
                          : (idx < cfg.w_skip_offset) ? 0.15 : s_sk;
                dst_w[idx] = clamp_h16(n[j] * sc);
            }
        }
    } else {
        // Copy parent weights + optional point & correlated mutations
        bool fixed_ctrl = (cfg.variant == 2);
        for (uint32_t idx = lane; idx < P; idx += 32u) {
            double val = double(__half2float(src_w[idx]));
            if (!fixed_ctrl && cfg.mut_weight_prob > 0.0 && cfg.mut_weight_std > 0.0) {
                PhiloxBlock b = philox4x64_10(cfg.seed, STREAM_MUTATION, br.parent_id, cur_tick, make_lane(2ull, idx), 0ull);
                if (half_open_unit(b.w[0]) < cfg.mut_weight_prob) {
                    double z0, z1;
                    box_muller_pair(b.w[1], b.w[2], z0, z1);
                    val += z0 * cfg.mut_weight_std;
                }
            }
            dst_w[idx] = clamp_h16(val);
        }
        __syncwarp();

        // Correlated developmental mutations (neuron, morphogen channel triplet, skip-reflex)
        if (!fixed_ctrl && cfg.corr_std > 0.0) {
            PhiloxBlock gate = philox4x64_10(cfg.seed, STREAM_MUTATION, br.parent_id, cur_tick, make_lane(1ull, 0ull), 0ull);
            // 1. Correlated hidden neuron fan-in + fan-out + bias
            if (half_open_unit(gate.w[0]) < cfg.corr_neuron_prob) {
                uint32_t h = uint32_t(gate.w[1] % uint64_t(cfg.hidden_width));
                for (uint32_t i = lane; i < V3_INPUT_LEN; i += 32u) {
                    PhiloxBlock mb = philox4x64_10(cfg.seed, STREAM_MUTATION, br.parent_id, cur_tick, make_lane(4ull, 1000ull + i), 0ull);
                    double z0, z1; box_muller_pair(mb.w[0], mb.w[1], z0, z1);
                    uint32_t p = h * V3_INPUT_LEN + i;
                    dst_w[p] = clamp_h16(double(__half2float(dst_w[p])) + z0 * cfg.corr_std * 0.5);
                }
                for (uint32_t o = lane; o < V3_RAW_OUT_LEN; o += 32u) {
                    PhiloxBlock mb = philox4x64_10(cfg.seed, STREAM_MUTATION, br.parent_id, cur_tick, make_lane(4ull, 2000ull + o), 0ull);
                    double z0, z1; box_muller_pair(mb.w[0], mb.w[1], z0, z1);
                    uint32_t p = cfg.w1_offset + o * cfg.hidden_width + h;
                    dst_w[p] = clamp_h16(double(__half2float(dst_w[p])) + z0 * cfg.corr_std);
                }
                if (lane == 0) {
                    PhiloxBlock mb = philox4x64_10(cfg.seed, STREAM_MUTATION, br.parent_id, cur_tick, make_lane(3ull, h), 0ull);
                    double z0, z1; box_muller_pair(mb.w[0], mb.w[1], z0, z1);
                    uint32_t p = cfg.b0_offset + h;
                    dst_w[p] = clamp_h16(double(__half2float(dst_w[p])) + z0 * cfg.corr_std);
                }
            }
            // 2. Correlated morphogen-channel triplet (s_k, d_par s_k, d_perp s_k) -> hidden + skip
            if (half_open_unit(gate.w[2]) < cfg.corr_channel_prob) {
                uint32_t ch = uint32_t(gate.w[3] % 8ull);
                uint32_t in_base = 18u + 3u * ch;
                for (uint32_t h = lane; h < cfg.hidden_width; h += 32u) {
                    PhiloxBlock mb = philox4x64_10(cfg.seed, STREAM_MUTATION, br.parent_id, cur_tick, make_lane(4ull, 3000ull + h), 0ull);
                    double z0, z1, z2, z3;
                    box_muller_pair(mb.w[0], mb.w[1], z0, z1);
                    box_muller_pair(mb.w[2], mb.w[3], z2, z3);
                    double zs[3] = {z0, z1, z2};
                    for (uint32_t d = 0; d < 3u; ++d) {
                        uint32_t p = h * V3_INPUT_LEN + in_base + d;
                        dst_w[p] = clamp_h16(double(__half2float(dst_w[p])) + zs[d] * cfg.corr_std);
                    }
                }
            }
            // 3. Skip-reflex motor burst mutation
            if (cfg.skip_out > 0u) {
                PhiloxBlock sg = philox4x64_10(cfg.seed, STREAM_MUTATION, br.parent_id, cur_tick, make_lane(1ull, 1ull), 0ull);
                if (half_open_unit(sg.w[0]) < cfg.skip_reflex_prob) {
                    uint32_t row = uint32_t(sg.w[1] % uint64_t(cfg.skip_out));
                    for (uint32_t i = lane; i < V3_INPUT_LEN; i += 32u) {
                        PhiloxBlock mb = philox4x64_10(cfg.seed, STREAM_MUTATION, br.parent_id, cur_tick, make_lane(4ull, 4000ull + i), 0ull);
                        if (half_open_unit(mb.w[0]) < 0.25) {
                            double z0, z1; box_muller_pair(mb.w[1], mb.w[2], z0, z1);
                            uint32_t p = cfg.w_skip_offset + row * V3_INPUT_LEN + i;
                            dst_w[p] = clamp_h16(double(__half2float(dst_w[p])) + z0 * cfg.corr_std * 0.75);
                        }
                    }
                }
            }
        }
    }

    // Lane 0 commits metadata + mutated 8D affinity & epigenetic kick direction
    if (lane == 0) {
        org_id[cs] = br.child_id;
        lineage[cs] = br.lineage;
        gen[cs] = br.generation;
        birth_tick[cs] = br.birth_tick;
        cooldown_until[cs] = br.cooldown_until;
        phase[cs] = br.phase;
        held_valid[cs] = 0; // Newborn gets forced first evaluation (C.13)!
        px[cs] = br.px; py[cs] = br.py; vx[cs] = br.vx; vy[cs] = br.vy;
        heading[cs] = br.heading;
        energy[cs] = br.energy;
        dE[cs] = 0.0;
        for (int k = 0; k < V3_RAW_OUT_LEN; ++k) held_raw[size_t(cs) * V3_RAW_OUT_LEN + k] = 0.0f;
        for (int k = 0; k < 8; ++k) rec[size_t(cs) * 8 + k] = br.rec[k];

        // Mutate 8D affinity
        double na[8]; double nsq = 0.0;
        for (int p = 0; p < 4; ++p) {
            PhiloxBlock b = philox4x64_10(cfg.seed, cfg.variant == 3 ? STREAM_FOUNDERS : STREAM_MUTATION,
                                          cfg.variant == 3 ? br.child_id : br.parent_id,
                                          cfg.variant == 3 ? 0ull : cur_tick,
                                          make_lane(5ull, uint64_t(p)), 0ull);
            double z0, z1; box_muller_pair(b.w[0], b.w[1], z0, z1);
            if (cfg.variant == 3) {
                na[2 * p] = z0; na[2 * p + 1] = z1;
            } else {
                na[2 * p]     = double(affinity[size_t(ps) * 8 + 2 * p])     + z0 * cfg.chem_mut_std;
                na[2 * p + 1] = double(affinity[size_t(ps) * 8 + 2 * p + 1]) + z1 * cfg.chem_mut_std;
            }
            nsq += na[2 * p] * na[2 * p] + na[2 * p + 1] * na[2 * p + 1];
        }
        double inv = (nsq > 1e-24) ? rsqrt(nsq) : 0.0;
        for (int k = 0; k < 8; ++k) {
            affinity[size_t(cs) * 8 + k] = (inv > 0.0) ? float(na[k] * inv) : (k == 0 ? 1.0f : 0.0f);
        }

        // Mutate 8D epigenetic kick direction
        double ne[8]; double esq = 0.0;
        for (int p = 0; p < 4; ++p) {
            PhiloxBlock b = philox4x64_10(cfg.seed, cfg.variant == 3 ? STREAM_FOUNDERS : STREAM_MUTATION,
                                          cfg.variant == 3 ? br.child_id : br.parent_id,
                                          cfg.variant == 3 ? 0ull : cur_tick,
                                          make_lane(8ull, uint64_t(p)), 0ull);
            double z0, z1; box_muller_pair(b.w[0], b.w[1], z0, z1);
            if (cfg.variant == 3) {
                ne[2 * p] = z0; ne[2 * p + 1] = z1;
            } else {
                ne[2 * p]     = double(epi_kick[size_t(ps) * 8 + 2 * p])     + z0 * cfg.epi_bias_mut_std;
                ne[2 * p + 1] = double(epi_kick[size_t(ps) * 8 + 2 * p + 1]) + z1 * cfg.epi_bias_mut_std;
            }
            esq += ne[2 * p] * ne[2 * p] + ne[2 * p + 1] * ne[2 * p + 1];
        }
        double einv = (esq > 1e-24) ? rsqrt(esq) : 0.0;
        for (int k = 0; k < 8; ++k) {
            epi_kick[size_t(cs) * 8 + k] = (einv > 0.0) ? float(ne[k] * einv) : (k == 0 ? 1.0f : 0.0f);
        }

        alive[cs] = 1;
    }
}

// ---------------------------------------------------------------------------
// Kernel 6: Reduction Telemetry (Field Energy, Org Energy, Vorticity, Morphogen)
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

__global__ void k_reduce_org_stats(
    const uint8_t* __restrict__ alive,
    const double* __restrict__ energy,
    const float* __restrict__ rec,
    int cap,
    TickStatsDev* __restrict__ stats
) {
    int s = blockIdx.x * blockDim.x + threadIdx.x;
    if (s >= cap || !alive[s]) return;
    atomicAdd(&stats->live_count, 1u);
    atomicAdd(&stats->org_energy, energy[s]);
    #pragma unroll
    for (int k = 0; k < 8; ++k) {
        double h = double(rec[size_t(s) * 8 + k]);
        atomicAdd(&stats->epi_sum[k], h);
        atomicAdd(&stats->epi_sq[k], h * h);
    }
}

// Dual-GPU P2P field grid addition helper: dst[i] += src[i]
__global__ void k_add_arrays(float* __restrict__ dst, const float* __restrict__ src, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) dst[i] += src[i];
}
