#pragma once
// FrankenLife Version 4 (`field-ecology-v4` Multicellular Biophysics) CUDA Kernels
// Designed for 500K-1.5M+ live cells on NVIDIA RTX 4090 (`sm_89`) with exact
// 1:1 parity against CPU `flife-engine::v4_world`.

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstdint>
#include <cmath>
#include "v4_io.cuh"

// ---------------------------------------------------------------------------
// Device Philox-4x64-10 (bit-exact with Rust `flife_core::rng::SemanticRng`)
// ---------------------------------------------------------------------------
struct PhiloxBlock {
    uint64_t w[4];
};

__device__ __forceinline__ PhiloxBlock dev_philox4x64_10(
    uint64_t key0, uint64_t key1,
    uint64_t c0, uint64_t c1, uint64_t c2, uint64_t c3
) {
    constexpr uint64_t M0 = 0xD2E7470EE14C6C93ULL;
    constexpr uint64_t M1 = 0xCA5A826395121157ULL;
    constexpr uint64_t W0 = 0x9E3779B97F4A7C15ULL;
    constexpr uint64_t W1 = 0xBB67AE8584CAA73BULL;

    if (++c0 == 0ULL && ++c1 == 0ULL && ++c2 == 0ULL) ++c3;
    uint64_t k0 = key0, k1 = key1;
#pragma unroll
    for (int r = 0; r < 10; ++r) {
        uint64_t hi0 = __umul64hi(M0, c0);
        uint64_t lo0 = M0 * c0;
        uint64_t hi1 = __umul64hi(M1, c2);
        uint64_t lo1 = M1 * c2;
        c0 = hi1 ^ c1 ^ k0;
        c1 = lo1;
        c2 = hi0 ^ c3 ^ k1;
        c3 = lo0;
        k0 += W0;
        k1 += W1;
    }
    PhiloxBlock out;
    out.w[0] = c0; out.w[1] = c1; out.w[2] = c2; out.w[3] = c3;
    return out;
}

__device__ __forceinline__ double dev_half_open_unit(uint64_t word) {
    return double(word >> 11) * (1.0 / 9007199254740992.0);
}

__device__ __forceinline__ double dev_tri_noise(uint64_t word) {
    double a = double(word & 0xffffffffULL) * (1.0 / 4294967296.0);
    double b = double(word >> 32) * (1.0 / 4294967296.0);
    return (a - b) * 2.449489742783178;
}

__device__ __forceinline__ float dev_wrap_delta_f(float d, float span) {
    float half = 0.5f * span;
    if (d > half) return d - span;
    if (d < -half) return d + span;
    return d;
}

__device__ __forceinline__ double dev_rem_euclid(double x, double m) {
    double r = fmod(x, m);
    return (r < 0.0) ? (r + m) : r;
}

__device__ __forceinline__ double dev_sigmoid(double x) {
    double cx = fmin(24.0, fmax(-24.0, x));
    return 1.0 / (1.0 + exp(-cx));
}

__device__ __forceinline__ double dev_logit(double p) {
    double q = fmin(1.0 - 1e-4, fmax(1e-4, p));
    return log(q / (1.0 - q));
}

__device__ __forceinline__ float4 dev_normalize4(float4 v, float4 fallback) {
    double n2 = double(v.x)*double(v.x) + double(v.y)*double(v.y) +
                double(v.z)*double(v.z) + double(v.w)*double(v.w);
    if (n2 > 1e-12) {
        float inv = float(1.0 / sqrt(n2));
        return make_float4(v.x * inv, v.y * inv, v.z * inv, v.w * inv);
    }
    return fallback;
}

__device__ __forceinline__ int dev_bin_idx(double px, double py, int bx, int by, double inv_bw, double inv_bh) {
    int ix = int(floor(px * inv_bw)) % bx;
    if (ix < 0) ix += bx;
    int iy = int(floor(py * inv_bh)) % by;
    if (iy < 0) iy += by;
    return iy * bx + ix;
}

__device__ __forceinline__ int dev_field_cell(double px, double py, int gx, int gy, double inv_cw, double inv_ch) {
    int ix = int(floor(px * inv_cw)) % gx;
    if (ix < 0) ix += gx;
    int iy = int(floor(py * inv_ch)) % gy;
    if (iy < 0) iy += gy;
    return iy * gx + ix;
}

__device__ __forceinline__ bool dev_is_solid_pos(
    const float* barrier, double px, double py, int gx, int gy, double inv_cw, double inv_ch
) {
    int c = dev_field_cell(px, py, gx, gy, inv_cw, inv_ch);
    return barrier[c] >= 0.5f;
}

__device__ __forceinline__ void dev_deposit_conserved_cic(
    float* field_next, const float* barrier,
    int gx, int gy, double inv_cw, double inv_ch,
    double px, double py, double amount, float4 dir
) {
    if (amount <= 0.0 || !isfinite(amount)) return;
    int n_cells = gx * gy;
    double fx = dev_rem_euclid(px * inv_cw - 0.5, double(gx));
    double fy = dev_rem_euclid(py * inv_ch - 0.5, double(gy));
    int ix0 = int(floor(fx)) % gx;
    int iy0 = int(floor(fy)) % gy;
    int ix1 = (ix0 + 1) % gx;
    int iy1 = (iy0 + 1) % gy;
    double tx = fx - floor(fx);
    double ty = fy - floor(fy);

    int cells[4] = { iy0 * gx + ix0, iy0 * gx + ix1, iy1 * gx + ix0, iy1 * gx + ix1 };
    double raw_w[4] = { (1.0 - tx)*(1.0 - ty), tx*(1.0 - ty), (1.0 - tx)*ty, tx*ty };
    double w[4] = {0, 0, 0, 0};
    double open_sum = 0.0;
#pragma unroll
    for (int k = 0; k < 4; ++k) {
        if (barrier[cells[k]] < 0.5f) { w[k] = raw_w[k]; open_sum += raw_w[k]; }
    }
    if (open_sum <= 1e-12) return;
    double inv_o = 1.0 / open_sum;
#pragma unroll
    for (int k = 0; k < 4; ++k) {
        if (w[k] > 0.0) {
            float de = float(amount * w[k] * inv_o);
            int c = cells[k];
            atomicAdd(&field_next[PLANE_ENERGY * n_cells + c], de);
            atomicAdd(&field_next[(PLANE_MOMENT0 + 0) * n_cells + c], de * dir.x);
            atomicAdd(&field_next[(PLANE_MOMENT0 + 1) * n_cells + c], de * dir.y);
            atomicAdd(&field_next[(PLANE_MOMENT0 + 2) * n_cells + c], de * dir.z);
            atomicAdd(&field_next[(PLANE_MOMENT0 + 3) * n_cells + c], de * dir.w);
        }
    }
}

__device__ __forceinline__ void dev_deposit_morph_cic(
    float* field_next, const float* barrier, int ch,
    int gx, int gy, double inv_cw, double inv_ch,
    double px, double py, double mass
) {
    if (mass <= 0.0 || !isfinite(mass)) return;
    int n_cells = gx * gy;
    double fx = dev_rem_euclid(px * inv_cw - 0.5, double(gx));
    double fy = dev_rem_euclid(py * inv_ch - 0.5, double(gy));
    int ix0 = int(floor(fx)) % gx;
    int iy0 = int(floor(fy)) % gy;
    int ix1 = (ix0 + 1) % gx;
    int iy1 = (iy0 + 1) % gy;
    double tx = fx - floor(fx);
    double ty = fy - floor(fy);
    int cells[4] = { iy0 * gx + ix0, iy0 * gx + ix1, iy1 * gx + ix0, iy1 * gx + ix1 };
    double raw_w[4] = { (1.0 - tx)*(1.0 - ty), tx*(1.0 - ty), (1.0 - tx)*ty, tx*ty };
    double w[4] = {0, 0, 0, 0};
    double open_sum = 0.0;
#pragma unroll
    for (int k = 0; k < 4; ++k) {
        if (barrier[cells[k]] < 0.5f) { w[k] = raw_w[k]; open_sum += raw_w[k]; }
    }
    if (open_sum <= 1e-12) return;
    double inv_o = 1.0 / open_sum;
    int off = (PLANE_MORPH0 + ch) * n_cells;
#pragma unroll
    for (int k = 0; k < 4; ++k) {
        if (w[k] > 0.0) atomicAdd(&field_next[off + cells[k]], float(mass * w[k] * inv_o));
    }
}

// ---------------------------------------------------------------------------
// Pure-SoA Compact Organism Buffers & Window Telemetry
// ---------------------------------------------------------------------------
struct V4OrgBuf {
    uint64_t* id;
    uint64_t* lineage;
    uint64_t* age_ticks;
    uint64_t* cooldown_until;
    uint32_t* genome_slot;
    double*   px;
    double*   py;
    double*   vx;
    double*   vy;
    double*   heading;
    double*   energy;
    double*   prev_energy;
    float4*   rec;
    float4*   c_eff;
    float4*   c_base;
    float4*   epi_kick;
    float4*   traits; // x=hetero, y=base_pol, z=base_wedge, w=base_adh
    float4*   eff0;   // x=adh, y=con, z=shear, w=armor
    float4*   eff1;   // x=bite, y=pol, z=wedge, w=contacts
};

struct V4Pass1Buf {
    float2* f_mech;
    float*  torque_passive;
    double* gap_demand;
    double* gap_scale;
    double* prey_demand;
    double* prey_scale;
    float4* dens_quad;
    float4* kin_quad;
    float2* nonkin;       // x=front, y=any
    float4* h_nbr_sum;
    float2* nbr_stats;    // x=h_nbr_w, y=nbr_e_sum
    float*  contact_count;
    double* org_u_req;
    int*    org_cell;
};

struct V4WindowStats {
    unsigned long long births;
    unsigned long long deaths;
    unsigned long long refused_births;
    double gap_flow;
    double pred_flow;
    double sig_flow;
    double sum_org_energy;
    double sum_contacts;
    unsigned long long clustered_count;
    double sum_adhesion;
    double sum_armor;
    double sum_bite;
    double sum_speed;
    double sum_epi_div;
};

// ---------------------------------------------------------------------------
// Kernel 0 & 1: O(N) Uniform Spatial Hash Counting & Scatter
// ---------------------------------------------------------------------------
__global__ void k_bin_count(
    int n_orgs, const double* __restrict__ px, const double* __restrict__ py,
    int bx, int by, double inv_bw, double inv_bh, int* __restrict__ bin_counts
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n_orgs) return;
    int b = dev_bin_idx(px[i], py[i], bx, by, inv_bw, inv_bh);
    atomicAdd(&bin_counts[b], 1);
}

__global__ void k_bin_scatter(
    int n_orgs, const double* __restrict__ px, const double* __restrict__ py,
    int bx, int by, double inv_bw, double inv_bh,
    int* __restrict__ bin_cursor, int* __restrict__ bin_sorted
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n_orgs) return;
    int b = dev_bin_idx(px[i], py[i], bx, by, inv_bw, inv_bh);
    int pos = atomicAdd(&bin_cursor[b], 1);
    bin_sorted[pos] = i;
}

// ---------------------------------------------------------------------------
// Kernel 2: Pass 1 Fused Pairwise Biophysics, Quadrant Retina & Uptake Demand
// ---------------------------------------------------------------------------
__global__ void k_pass1_biophysics(
    int n_orgs, V4SimConfig cfg,
    int bx, int by, double inv_bw, double inv_bh,
    const int* __restrict__ bin_offsets,
    const int* __restrict__ bin_sorted,
    V4OrgBuf cur,
    const float* __restrict__ field_cur,
    V4Pass1Buf p1,
    double* __restrict__ cell_demand,
    float* __restrict__ cell_density
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n_orgs) return;

    const double ww = cfg.world_w, wh = cfg.world_h;
    const float wwf = float(ww), whf = float(wh);
    const double d0 = 2.0 * cfg.cell_radius;
    const float d0f = float(d0);
    const float d_jkr = 0.80f * d0f;
    const float inv_d0 = 1.0f / fmaxf(d0f, 1e-6f);
    const float r_adh = float(cfg.adhesion_range_diameters * d0);
    const float r_adh2 = r_adh * r_adh;
    const float inv_r_adh = 1.0f / fmaxf(r_adh, 1e-6f);
    const float inv_r_adh2 = inv_r_adh * inv_r_adh;
    const float inv_adh_span = 1.0f / fmaxf(r_adh - d_jkr, 1e-6f);
    const float r_bite = float(cfg.bite_range_diameters * d0);
    const float inv_r_bite = 1.0f / fmaxf(r_bite, 1e-6f);
    const float tau_cad = float(cfg.cadherin_threshold);
    const float inv_1m_tau = 1.0f / fmaxf(1.0f - tau_cad, 1e-6f);

    const double xi = cur.px[i], yi = cur.py[i];
    const float vxi = float(cur.vx[i]), vyi = float(cur.vy[i]);
    const double ei = cur.energy[i];
    const uint64_t idi = cur.id[i];
    const double th_i = cur.heading[i];
    const float px_i = float(cos(th_i));
    const float py_i = float(sin(th_i));
    const float perp_x = -py_i, perp_y = px_i;
    const float4 ci = cur.c_eff[i];
    const float4 cbi = cur.c_base[i];
    const float het_i = cur.traits[i].x;
    const float4 e0i = cur.eff0[i]; // adh, con, shear, armor
    const float4 e1i = cur.eff1[i]; // bite, pol, wedge, contacts

    int bix = int(floor(xi * inv_bw)) % bx; if (bix < 0) bix += bx;
    int biy = int(floor(yi * inv_bh)) % by; if (biy < 0) biy += by;

    float fx = 0.0f, fy = 0.0f, torque = 0.0f;
    double gap_dem = 0.0, prey_dem = 0.0;
    float dq0 = 0, dq1 = 0, dq2 = 0, dq3 = 0;
    float kq0 = 0, kq1 = 0, kq2 = 0, kq3 = 0;
    float nk_f = 0, nk_a = 0;
    float hn0 = 0, hn1 = 0, hn2 = 0, hn3 = 0, hnw = 0, nes = 0, cc = 0;

    for (int dy_b = -1; dy_b <= 1; ++dy_b) {
        int nby = biy + dy_b;
        if (nby < 0) nby += by; else if (nby >= by) nby -= by;
        for (int dx_b = -1; dx_b <= 1; ++dx_b) {
            int nbx = bix + dx_b;
            if (nbx < 0) nbx += bx; else if (nbx >= bx) nbx -= bx;
            int b = nby * bx + nbx;
            int start = bin_offsets[b];
            int end = min(bin_offsets[b + 1], start + V4_MAX_BIN_CELLS);
            for (int p = start; p < end; ++p) {
                int j = bin_sorted[p];
                if (j == i) continue;
                float dx = dev_wrap_delta_f(float(cur.px[j] - xi), wwf);
                float dy = dev_wrap_delta_f(float(cur.py[j] - yi), whf);
                float d2 = dx * dx + dy * dy;
                if (d2 >= r_adh2) continue;

                float d = sqrtf(d2);
                float rx, ry;
                if (d > 1e-6f) {
                    float inv_d = 1.0f / d;
                    rx = dx * inv_d; ry = dy * inv_d;
                } else {
                    rx = (idi < cur.id[j]) ? 1.0f : -1.0f;
                    ry = 0.0f;
                }
                float w_d = 1.0f - d * inv_r_adh;
                float s_act = fmaxf(0.0f, 1.0f - d2 * inv_r_adh2);

                float4 cj = cur.c_eff[j];
                float4 cbj = cur.c_base[j];
                float q_mhc = cbi.x*cbj.x + cbi.y*cbj.y + cbi.z*cbj.z + cbi.w*cbj.w;
                float q_homo = ci.x*cj.x + ci.y*cj.y + ci.z*cj.z + ci.w*cj.w;
                float q_het  = ci.x*cj.y + ci.y*cj.x + ci.z*cj.w + ci.w*cj.z;
                float eta_het = 0.5f * (het_i + cur.traits[j].x);
                float q_diff = (1.0f - eta_het) * q_homo + eta_het * q_het;
                float q_cad = 0.62f * q_mhc + 0.38f * q_diff;
                float cad_match = fminf(1.0f, fmaxf(0.0f, (q_cad - tau_cad) * inv_1m_tau));

                float4 e0j = cur.eff0[j];
                float4 e1j = cur.eff1[j];
                float a_ij = cfg.adhesion_enabled
                    ? sqrtf(fmaxf(0.0f, e0i.x * e0j.x)) * cad_match
                    : 0.0f;

                double th_j = cur.heading[j];
                float px_j = float(cos(th_j)), py_j = float(sin(th_j));
                float alpha_ij = sqrtf(fmaxf(0.0f, e1i.y * e1j.y));
                float bar_beta = 0.5f * (e1i.z + e1j.z);
                float p_dot = px_i * px_j + py_i * py_j;
                float ri = px_i * rx + py_i * ry;
                float rj = px_j * rx + py_j * ry;
                float s_wedge = 1.0f;
                if (cfg.pcp_enabled) {
                    float guard = fminf(1.0f, fmaxf(0.0f, 2.0f * p_dot));
                    float raw = (p_dot - ri * rj + bar_beta * (ri - rj)) / (1.0f + bar_beta * bar_beta);
                    s_wedge = guard * fminf(1.0f, fmaxf(0.0f, raw));
                }
                float a_eff_ij = a_ij * ((1.0f - 0.76f * alpha_ij) + 0.76f * alpha_ij * s_wedge);

                // Radial forces: Ruelle-stable nonlinear hard-core repulsion, short-range JKR adhesion, contraction
                float f_rad = 0.0f;
                if (d < d0f && cfg.hard_core_stiffness > 0.0) {
                    float x = d * inv_d0;
                    f_rad -= float(cfg.hard_core_stiffness) * (1.0f - x) / fmaxf(0.25f, x);
                }
                if (d > d_jkr && a_eff_ij > 0.0f && cfg.adhesion_stiffness > 0.0) {
                    float u = fminf(1.0f, fmaxf(0.0f, (d - d_jkr) * inv_adh_span));
                    f_rad += float(cfg.adhesion_stiffness) * a_eff_ij * (4.0f * u * (1.0f - u));
                }
                if (a_ij > 0.0f && cfg.contractile_gain > 0.0) {
                    f_rad += float(cfg.contractile_gain) * 0.5f * (e0i.y + e0j.y) * a_ij * s_act;
                }
                fx += f_rad * rx;
                fy += f_rad * ry;

                // Tangential crawl/shear (exact Newton's 3rd law)
                if (a_ij > 0.0f && cfg.shear_crawl_gain > 0.0) {
                    float tx = -ry, ty = rx;
                    float sh_i = e0i.z * (px_i * tx + py_i * ty);
                    float sh_j = e0j.z * (px_j * tx + py_j * ty);
                    float f_sh = float(cfg.shear_crawl_gain) * a_ij * s_act * (sh_i - sh_j);
                    fx += f_sh * tx;
                    fy += f_sh * ty;
                }

                // Kelvin-Voigt internal tissue viscosity (exact Newton's 3rd law)
                if (a_ij > 0.0f && cfg.viscous_coupling > 0.0) {
                    float vc = float(cfg.viscous_coupling) * a_ij * s_act;
                    fx += vc * (float(cur.vx[j]) - vxi);
                    fy += vc * (float(cur.vy[j]) - vyi);
                }

                // Deterministic PCP torque
                if (cfg.adhesion_enabled && cfg.pcp_enabled && a_ij > 0.0f && cfg.pcp_torque_rate > 0.0) {
                    float cross_p = px_i * py_j - py_i * px_j;
                    float ri_perp = perp_x * rx + perp_y * ry;
                    torque += alpha_ij * a_ij * s_act * (cross_p - ri * ri_perp + bar_beta * ri_perp);
                }

                // Gap-junction outgoing demand (E_i > E_j)
                double ej = cur.energy[j];
                if (cfg.gap_enabled && a_ij > 0.0f && ei > ej) {
                    gap_dem += cfg.gap_conductance * double(a_ij) * double(s_act) * (ei - ej) * cfg.dt;
                }

                // Contact predation incoming victim demand (d < R_bite, genetic MHC self/non-self)
                float mismatch = fminf(1.0f, fmaxf(0.0f, 0.5f * (1.0f - q_mhc)));
                float delta_min = float(cfg.kin_mismatch_threshold);
                if (cfg.predation_enabled && d < r_bite && mismatch > delta_min) {
                    double bw = cfg.bite_rate * double(e1j.x)
                        * double(mismatch - delta_min)
                        * (1.0 - cfg.armor_damage_reduction * double(e0i.w))
                        * double(1.0f - d * inv_r_bite) * cfg.dt;
                    if (bw > 0.0) prey_dem += bw;
                }

                // 4-Quadrant contact retina & gap-junction bioelectric sensing
                float f_par = rx * px_i + ry * py_i;
                float f_perp = rx * perp_x + ry * perp_y;
                float qf = fmaxf(0.0f, f_par), qb = fmaxf(0.0f, -f_par);
                float ql = fmaxf(0.0f, f_perp), qr = fmaxf(0.0f, -f_perp);
                dq0 += qf * w_d; dq1 += qb * w_d; dq2 += ql * w_d; dq3 += qr * w_d;
                if (a_ij > 0.0f) {
                    float kw = a_ij * w_d;
                    kq0 += qf * kw; kq1 += qb * kw; kq2 += ql * kw; kq3 += qr * kw;
                    float4 hj = cur.rec[j];
                    hn0 += a_ij * hj.x; hn1 += a_ij * hj.y; hn2 += a_ij * hj.z; hn3 += a_ij * hj.w;
                    nes += a_ij * float(ej);
                    hnw += a_ij;
                }
                float nk = fmaxf(0.0f, mismatch - delta_min) * w_d;
                nk_f += qf * nk;
                nk_a += nk;
                cc += w_d;
            }
        }
    }

    double g_scale = (gap_dem > 1e-12) ? fmin(1.0, (cfg.gap_max_frac * ei) / gap_dem) : 0.0;
    double e_after_gap = fmax(0.0, ei - g_scale * gap_dem);
    double p_scale = (prey_dem > 1e-12) ? fmin(1.0, e_after_gap / prey_dem) : 0.0;

    p1.f_mech[i] = make_float2(fx, fy);
    p1.torque_passive[i] = torque;
    p1.gap_demand[i] = gap_dem;
    p1.gap_scale[i] = g_scale;
    p1.prey_demand[i] = prey_dem;
    p1.prey_scale[i] = p_scale;
    p1.dens_quad[i] = make_float4(dq0, dq1, dq2, dq3);
    p1.kin_quad[i] = make_float4(kq0, kq1, kq2, kq3);
    p1.nonkin[i] = make_float2(nk_f, nk_a);
    p1.h_nbr_sum[i] = make_float4(hn0, hn1, hn2, hn3);
    p1.nbr_stats[i] = make_float2(hnw, nes);
    p1.contact_count[i] = cc;

    // Field uptake demand accumulation (`INV-04` Pass 1)
    int n_cells = cfg.gx * cfg.gy;
    double inv_cw = double(cfg.gx) / ww;
    double inv_ch = double(cfg.gy) / wh;
    int cell = dev_field_cell(xi, yi, cfg.gx, cfg.gy, inv_cw, inv_ch);
    p1.org_cell[i] = cell;
    atomicAdd(&cell_density[cell], 1.0f);
    double e_c = double(field_cur[PLANE_ENERGY * n_cells + cell]);
    double req = 0.0;
    if (e_c > 0.0 && field_cur[PLANE_BARRIER * n_cells + cell] < 0.5f) {
        double arm_f = fmin(1.0, fmax(0.05, 1.0 - cfg.armor_uptake_penalty * double(e0i.w)));
        double bite_f = fmin(1.0, fmax(0.05, 1.0 - cfg.bite_uptake_penalty * double(e1i.x)));
        req = cfg.uptake_cap * arm_f * bite_f * (e_c / (e_c + fmax(1e-6, cfg.uptake_half_sat))) * cfg.dt;
        atomicAdd(&cell_demand[cell], req);
    }
    p1.org_u_req[i] = req;
}

// ---------------------------------------------------------------------------
// Kernel 3: Exact Field Uptake Cell Debit (`INV-04`)
// ---------------------------------------------------------------------------
__global__ void k_uptake_debit(
    int n_cells,
    float* __restrict__ field_cur,
    float* __restrict__ field_next,
    const double* __restrict__ cell_demand,
    double* __restrict__ cell_grant_ratio,
    float4* __restrict__ cell_z_dir
) {
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= n_cells) return;

    // Copy all 8 planes from cur -> next first (then debit energy & moments on next)
    for (int p = 0; p < V4_PLANES; ++p) {
        field_next[p * n_cells + c] = field_cur[p * n_cells + c];
    }

    double dem = cell_demand[c];
    float e_old_f = field_cur[PLANE_ENERGY * n_cells + c];
    double e_old = double(e_old_f);
    if (dem <= 0.0 || e_old <= 0.0) {
        cell_grant_ratio[c] = 0.0;
        cell_z_dir[c] = make_float4(0, 0, 0, 0);
        return;
    }
    float inv_e = float(1.0 / e_old);
    float4 z = make_float4(
        field_cur[(PLANE_MOMENT0 + 0) * n_cells + c] * inv_e,
        field_cur[(PLANE_MOMENT0 + 1) * n_cells + c] * inv_e,
        field_cur[(PLANE_MOMENT0 + 2) * n_cells + c] * inv_e,
        field_cur[(PLANE_MOMENT0 + 3) * n_cells + c] * inv_e
    );
    cell_z_dir[c] = z;

    double want_debit = fmin(dem, e_old);
    float e_new_f = fmaxf(0.0f, e_old_f - float(want_debit));
    double actual_debit = double(e_old_f) - double(e_new_f);
    if (actual_debit <= 0.0) {
        cell_grant_ratio[c] = 0.0;
        return;
    }
    field_next[PLANE_ENERGY * n_cells + c] = e_new_f;
    float keep_r = float(double(e_new_f) / e_old);
    for (int k = 0; k < V4_MOMENTS; ++k) {
        field_next[(PLANE_MOMENT0 + k) * n_cells + c] *= keep_r;
    }
    cell_grant_ratio[c] = actual_debit / dem;
}

__device__ __forceinline__ int dev_try_pop_slot(int* free_top) {
    int old = *free_top;
    while (old > 0) {
        int assumed = old;
        old = atomicCAS(free_top, assumed, assumed - 1);
        if (old == assumed) return assumed - 1;
    }
    return -1;
}

// ---------------------------------------------------------------------------
// Kernel 4: Pass 2 Gather + F16 Neural Brain + Motion + Mitosis + Recycling
// ---------------------------------------------------------------------------
__global__ void k_pass2_neural_settle(
    int n_orgs, uint64_t cur_tick, V4SimConfig cfg,
    int bx, int by, double inv_bw, double inv_bh,
    const int* __restrict__ bin_offsets,
    const int* __restrict__ bin_sorted,
    V4OrgBuf cur, V4OrgBuf nxt,
    V4Pass1Buf p1,
    const float* __restrict__ field_cur,
    float* __restrict__ field_next,
    const double* __restrict__ cell_grant_ratio,
    const float4* __restrict__ cell_z_dir,
    uint16_t* __restrict__ weights_slab,
    int* __restrict__ free_slots,
    int* __restrict__ free_top,
    int* __restrict__ dead_slots,
    int* __restrict__ dead_count,
    int* __restrict__ next_count,
    unsigned long long* __restrict__ next_org_id,
    V4WindowStats* __restrict__ stats
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n_orgs) return;

    const double ww = cfg.world_w, wh = cfg.world_h;
    const float wwf = float(ww), whf = float(wh);
    const double d0 = 2.0 * cfg.cell_radius;
    const float r_adh = float(cfg.adhesion_range_diameters * d0);
    const float r_adh2 = r_adh * r_adh;
    const float inv_r_adh2 = 1.0f / fmaxf(r_adh2, 1e-6f);
    const float r_bite = float(cfg.bite_range_diameters * d0);
    const float inv_r_bite = 1.0f / fmaxf(r_bite, 1e-6f);
    const float tau_cad = float(cfg.cadherin_threshold);
    const float inv_1m_tau = 1.0f / fmaxf(1.0f - tau_cad, 1e-6f);
    const int n_cells = cfg.gx * cfg.gy;
    const double inv_cw = double(cfg.gx) / ww;
    const double inv_ch = double(cfg.gy) / wh;
    const float* barrier = field_cur + PLANE_BARRIER * n_cells;

    const double xi = cur.px[i], yi = cur.py[i];
    const double ei = cur.energy[i];
    const double th_i = cur.heading[i];
    const double px_i = cos(th_i), py_i = sin(th_i);
    const double perp_x = -py_i, perp_y = px_i;
    const float4 ci = cur.c_eff[i];
    const float4 c_base_i = cur.c_base[i];
    const float4 tr_i = cur.traits[i];
    const float4 e0i = cur.eff0[i];
    const float4 e1i = cur.eff1[i];
    const float4 h_cur = cur.rec[i];
    const uint32_t gslot_i = cur.genome_slot[i];

    // 1. Pass 2 gather: incoming gap-junction ATP + contact predation gain
    double gap_in = 0.0, pred_in = 0.0;
    if (cfg.gap_enabled || cfg.predation_enabled) {
        int bix = int(floor(xi * inv_bw)) % bx; if (bix < 0) bix += bx;
        int biy = int(floor(yi * inv_bh)) % by; if (biy < 0) biy += by;
        float delta_min = float(cfg.kin_mismatch_threshold);

        for (int dy_b = -1; dy_b <= 1; ++dy_b) {
            int nby = biy + dy_b;
            if (nby < 0) nby += by; else if (nby >= by) nby -= by;
            for (int dx_b = -1; dx_b <= 1; ++dx_b) {
                int nbx = bix + dx_b;
                if (nbx < 0) nbx += bx; else if (nbx >= bx) nbx -= bx;
                int b = nby * bx + nbx;
                int start = bin_offsets[b];
                int end = min(bin_offsets[b + 1], start + V4_MAX_BIN_CELLS);
                for (int p = start; p < end; ++p) {
                    int j = bin_sorted[p];
                    if (j == i) continue;
                    float dx = dev_wrap_delta_f(float(cur.px[j] - xi), wwf);
                    float dy = dev_wrap_delta_f(float(cur.py[j] - yi), whf);
                    float d2 = dx * dx + dy * dy;
                    if (d2 >= r_adh2) continue;
                    float d = sqrtf(d2);
                    float s_act = fmaxf(0.0f, 1.0f - d2 * inv_r_adh2);
                    float4 cj = cur.c_eff[j];
                    float q_homo = ci.x*cj.x + ci.y*cj.y + ci.z*cj.z + ci.w*cj.w;

                    if (cfg.gap_enabled && cur.energy[j] > ei) {
                        double gs_j = p1.gap_scale[j];
                        if (gs_j > 0.0) {
                            float4 cbj = cur.c_base[j];
                            float q_mhc = c_base_i.x*cbj.x + c_base_i.y*cbj.y + c_base_i.z*cbj.z + c_base_i.w*cbj.w;
                            float q_het = ci.x*cj.y + ci.y*cj.x + ci.z*cj.w + ci.w*cj.z;
                            float eta_het = 0.5f * (tr_i.x + cur.traits[j].x);
                            float q_diff = (1.0f - eta_het) * q_homo + eta_het * q_het;
                            float q_cad = 0.62f * q_mhc + 0.38f * q_diff;
                            float cad_match = fminf(1.0f, fmaxf(0.0f, (q_cad - tau_cad) * inv_1m_tau));
                            float a_ij = cfg.adhesion_enabled
                                ? sqrtf(fmaxf(0.0f, e0i.x * cur.eff0[j].x)) * cad_match
                                : 0.0f;
                            if (a_ij > 0.0f) {
                                double jw = cfg.gap_conductance * double(a_ij) * double(s_act)
                                    * (cur.energy[j] - ei) * cfg.dt;
                                gap_in += (1.0 - cfg.gap_loss_frac) * gs_j * jw;
                            }
                        }
                    }

                    if (cfg.predation_enabled && d < r_bite) {
                        double ps_j = p1.prey_scale[j];
                        if (ps_j > 0.0) {
                            float4 cbj = cur.c_base[j];
                            float q_mhc = c_base_i.x*cbj.x + c_base_i.y*cbj.y + c_base_i.z*cbj.z + c_base_i.w*cbj.w;
                            float mismatch = fminf(1.0f, fmaxf(0.0f, 0.5f * (1.0f - q_mhc)));
                            if (mismatch > delta_min) {
                                double bw = cfg.bite_rate * double(e1i.x)
                                    * double(mismatch - delta_min)
                                    * (1.0 - cfg.armor_damage_reduction * double(cur.eff0[j].w))
                                    * double(1.0f - d * inv_r_bite) * cfg.dt;
                                if (bw > 0.0) pred_in += cfg.predation_efficiency * ps_j * bw;
                            }
                        }
                    }
                }
            }
        }
    }

    double gap_out = p1.gap_scale[i] * p1.gap_demand[i];
    double pred_out = p1.prey_scale[i] * p1.prey_demand[i];
    if (gap_out > 0.0) atomicAdd(&stats->gap_flow, gap_out * (1.0 - cfg.gap_loss_frac));
    if (pred_out > 0.0) {
        double det = cfg.detritus_fraction * pred_out;
        if (det > 0.0) {
            dev_deposit_conserved_cic(field_next, barrier, cfg.gx, cfg.gy, inv_cw, inv_ch, xi, yi, det, ci);
        }
        atomicAdd(&stats->pred_flow, cfg.predation_efficiency * pred_out);
    }

    // 2. Uptake assimilation
    int cell = p1.org_cell[i];
    double u_grant = p1.org_u_req[i] * cell_grant_ratio[cell];
    double u_gain = 0.0, chem_match = 0.0;
    if (u_grant > 0.0) {
        float4 z = cell_z_dir[cell];
        chem_match = double(ci.x)*double(z.x) + double(ci.y)*double(z.y)
                   + double(ci.z)*double(z.z) + double(ci.w)*double(z.w);
        double eff = fmin(0.90, fmax(0.15, 0.55 + 0.35 * chem_match));
        u_gain = fmin(u_grant, u_grant * eff);
    }

    // 3. Bilinear field & morph0 sampling + gradient in body frame
    double fx_s = dev_rem_euclid(xi * inv_cw - 0.5, double(cfg.gx));
    double fy_s = dev_rem_euclid(yi * inv_ch - 0.5, double(cfg.gy));
    int ix0 = int(floor(fx_s)) % cfg.gx, iy0 = int(floor(fy_s)) % cfg.gy;
    int ix1 = (ix0 + 1) % cfg.gx, iy1 = (iy0 + 1) % cfg.gy;
    double tx = fx_s - floor(fx_s), ty = fy_s - floor(fy_s);
    int c00 = iy0*cfg.gx + ix0, c10 = iy0*cfg.gx + ix1, c01 = iy1*cfg.gx + ix0, c11 = iy1*cfg.gx + ix1;
    double w00 = (1.0-tx)*(1.0-ty), w10 = tx*(1.0-ty), w01 = (1.0-tx)*ty, w11 = tx*ty;

    double e00 = field_cur[c00], e10 = field_cur[c10], e01 = field_cur[c01], e11 = field_cur[c11];
    double q_loc = w00*e00 + w10*e10 + w01*e01 + w11*e11;
    double gq_x = ((e10 - e00)*(1.0 - ty) + (e11 - e01)*ty) * inv_cw;
    double gq_y = ((e01 - e00)*(1.0 - tx) + (e11 - e10)*tx) * inv_ch;
    double gq_par = gq_x * px_i + gq_y * py_i;
    double gq_perp = gq_x * perp_x + gq_y * perp_y;

    const float* m0p = field_cur + PLANE_MORPH0 * n_cells;
    double m00 = m0p[c00], m10 = m0p[c10], m01 = m0p[c01], m11 = m0p[c11];
    double m_loc = w00*m00 + w10*m10 + w01*m01 + w11*m11;
    double gm_x = ((m10 - m00)*(1.0 - ty) + (m11 - m01)*ty) * inv_cw;
    double gm_y = ((m01 - m00)*(1.0 - tx) + (m11 - m10)*tx) * inv_ch;
    double gm_par = gm_x * px_i + gm_y * py_i;
    double gm_perp = gm_x * perp_x + gm_y * perp_y;

    double e_scale = fmax(1e-6, cfg.internal_energy_scale);
    double sen_s = fmax(1.0, cfg.senescence_scale);
    double age_s = double(cur.age_ticks[i]) * cfg.dt;
    float4 dq = p1.dens_quad[i];
    float4 kq = p1.kin_quad[i];
    float2 nk = p1.nonkin[i];
    float4 hns = p1.h_nbr_sum[i];
    float2 nst = p1.nbr_stats[i];
    float inv_hn = 1.0f / (nst.x + 0.1f);
    double nbr_e_mean = (nst.x > 1e-6f) ? (double(nst.y) / double(nst.x)) : ei;
    float sc = float(cfg.signal_coupling);

    float inp[V4_INPUT_LEN];
    inp[0]  = float(ei / (ei + e_scale));
    inp[1]  = tanhf(float((ei - cur.prev_energy[i]) / (cfg.dt * 2.0)));
    inp[2]  = float(age_s / (age_s + sen_s));
    inp[3]  = tanhf(p1.contact_count[i] * 0.25f);
    inp[4]  = h_cur.x; inp[5] = h_cur.y; inp[6] = h_cur.z; inp[7] = h_cur.w;
    inp[8]  = tanhf(float(q_loc / 1.5));
    inp[9]  = tanhf(float(gq_par * 8.0));
    inp[10] = tanhf(float(gq_perp * 8.0));
    inp[11] = float(fmin(1.0, fmax(-1.0, chem_match)));
    inp[12] = tanhf(dq.x); inp[13] = tanhf(dq.y); inp[14] = tanhf(dq.z); inp[15] = tanhf(dq.w);
    inp[16] = tanhf(kq.x - kq.y);
    inp[17] = tanhf(kq.z - kq.w);
    inp[18] = tanhf(nk.x * 2.0f);
    inp[19] = tanhf(nk.y);
    inp[20] = tanhf(sc * hns.x * inv_hn);
    inp[21] = tanhf(sc * hns.y * inv_hn);
    inp[22] = tanhf(sc * hns.z * inv_hn);
    inp[23] = tanhf(sc * hns.w * inv_hn);
    inp[24] = tanhf(float(m_loc));
    inp[25] = tanhf(float(gm_par * 8.0));
    inp[26] = tanhf(float(gm_perp * 8.0));
    inp[27] = tanhf(float((nbr_e_mean - ei) / e_scale));

    // 4. Register-resident 28 -> H -> 16 F16 neural forward pass
    const uint16_t* wptr = weights_slab + size_t(gslot_i) * size_t(cfg.params_per_org);
    const int H = cfg.hidden_width;
    const int off_b1 = V4_INPUT_LEN * H;
    const int off_w2 = off_b1 + H;
    const int off_b2 = off_w2 + H * V4_RAW_OUT_LEN;
    const int off_ereg = off_b2 + V4_RAW_OUT_LEN;

    float raw_out[V4_RAW_OUT_LEN];
    if (cfg.variant == 1) {
#pragma unroll
        for (int o = 0; o < V4_RAW_OUT_LEN; ++o) raw_out[o] = 0.0f;
    } else {
        float hid[32];
        for (int h = 0; h < H; ++h) {
            float acc = __half2float(__ushort_as_half(wptr[off_b1 + h]));
            int row = h * V4_INPUT_LEN;
#pragma unroll
            for (int k = 0; k < V4_INPUT_LEN; ++k) {
                acc += __half2float(__ushort_as_half(wptr[row + k])) * inp[k];
            }
            hid[h] = tanhf(acc);
        }
#pragma unroll
        for (int o = 0; o < V4_RAW_OUT_LEN; ++o) {
            float acc = __half2float(__ushort_as_half(wptr[off_b2 + o]));
            int row = off_w2 + o * H;
            for (int h = 0; h < H; ++h) {
                acc += __half2float(__ushort_as_half(wptr[row + h])) * hid[h];
            }
            raw_out[o] = acc;
        }
    }

    double thrust_fwd = tanh(double(raw_out[0]));
    double thrust_lat = tanh(double(raw_out[1]));
    double turn_cmd   = tanh(double(raw_out[2]));
    float next_adh    = float(dev_sigmoid(double(raw_out[3]) + dev_logit(double(tr_i.w))));
    float next_con    = tanhf(raw_out[4]);
    float next_shear  = tanhf(raw_out[5]);
    float next_armor  = float(dev_sigmoid(double(raw_out[6]) - 0.65));
    float next_bite   = float(dev_sigmoid(double(raw_out[7]) - 0.65));
    float next_pol    = float(dev_sigmoid(double(raw_out[8]) + dev_logit(double(tr_i.y))));
    double bw_norm    = fmin(0.95, fmax(-0.95, double(tr_i.z) / fmax(1e-6, cfg.max_wedge)));
    float next_wedge  = float(cfg.max_wedge * tanh(double(raw_out[9]) + atanh(bw_norm)));
    double repro_gate = dev_sigmoid(double(raw_out[10]) + 0.5);
    double bud_rel    = V4_PI * tanh(double(raw_out[11]));

    float4 next_h = h_cur;
    if (cfg.epi_enabled) {
        float lr = float(cfg.epi_state_rate);
        float4 h_base = next_h;
        if (cfg.gap_enabled && nst.x > 1e-6f) {
            float gap_mix = 0.28f * (nst.x / (nst.x + 1.0f));
            float inv_w = 1.0f / nst.x;
            h_base.x = next_h.x + gap_mix * (hns.x * inv_w - next_h.x);
            h_base.y = next_h.y + gap_mix * (hns.y * inv_w - next_h.y);
            h_base.z = next_h.z + gap_mix * (hns.z * inv_w - next_h.z);
            h_base.w = next_h.w + gap_mix * (hns.w * inv_w - next_h.w);
        }
        next_h.x = fminf(1.0f, fmaxf(-1.0f, (1.0f - lr) * h_base.x + lr * tanhf(raw_out[12])));
        next_h.y = fminf(1.0f, fmaxf(-1.0f, (1.0f - lr) * h_base.y + lr * tanhf(raw_out[13])));
        next_h.z = fminf(1.0f, fmaxf(-1.0f, (1.0f - lr) * h_base.z + lr * tanhf(raw_out[14])));
        next_h.w = fminf(1.0f, fmaxf(-1.0f, (1.0f - lr) * h_base.w + lr * tanhf(raw_out[15])));
    }
    float4 next_c_eff = c_base_i;
    if (cfg.epi_enabled) {
        float alpha_e = float(cfg.epi_mod_strength);
        float hv[4] = { next_h.x, next_h.y, next_h.z, next_h.w };
        float rc[4] = { c_base_i.x, c_base_i.y, c_base_i.z, c_base_i.w };
#pragma unroll
        for (int r = 0; r < 4; ++r) {
            float dlt = 0.0f;
#pragma unroll
            for (int c = 0; c < 4; ++c) {
                dlt += __half2float(__ushort_as_half(wptr[off_ereg + r * 4 + c])) * hv[c];
            }
            rc[r] += alpha_e * dlt;
        }
        next_c_eff = dev_normalize4(make_float4(rc[0], rc[1], rc[2], rc[3]), c_base_i);
    }

    // 5. Single-spend energy settlement (`INV-05`)
    double e_rem = fmax(0.0, ei - gap_out - pred_out) + u_gain + gap_in + pred_in;

    // 5a. Maintenance + senescence + armor + bite + neural cost
    double sen_mult = 1.0;
    if (cfg.senescence_scale > 0.0) {
        double r = age_s / cfg.senescence_scale;
        sen_mult = 1.0 + fmin(cfg.senescence_max_mult, r * r);
    }
    double seal_mult = 0.12 + 0.88 * exp(-1.15 * double(nst.x));
    double maint_req = cfg.dt * (
        cfg.basal_cost * seal_mult * sen_mult
        + cfg.armor_maint * double(next_armor) * double(next_armor)
        + cfg.bite_maint * double(next_bite) * double(next_bite)
    ) + cfg.neural_param_cost * double(cfg.params_per_org);
    e_rem = fmax(0.0, e_rem - maint_req);

    // 5b. Viscoelastic motion & paid active work
    double new_px = xi, new_py = yi, new_vx = cur.vx[i], new_vy = cur.vy[i], new_hd = th_i;
    if (e_rem > 0.0) {
        double eff_sq = thrust_fwd*thrust_fwd + thrust_lat*thrust_lat
            + 0.35 * double(next_con * next_con) + 0.35 * double(next_shear * next_shear);
        double work_req = cfg.active_work_cost * eff_sq * cfg.dt;
        double afford = 1.0;
        if (work_req > 0.0) {
            if (work_req > e_rem) {
                afford = sqrt(fmax(0.0, e_rem / work_req));
                e_rem = 0.0;
            } else {
                e_rem -= work_req;
            }
        }
        double drag = fmax(0.0, cfg.drag_per_second);
        double decay = (drag > 0.0) ? exp(-drag * cfg.dt) : 1.0;
        double fcoef = (drag > 1e-12) ? (-expm1(-drag * cfg.dt) / drag) : cfg.dt;
        double ax_act = afford * cfg.max_acceleration * (thrust_fwd * px_i + cfg.lateral_thrust_ratio * thrust_lat * perp_x);
        double ay_act = afford * cfg.max_acceleration * (thrust_fwd * py_i + cfg.lateral_thrust_ratio * thrust_lat * perp_y);
        float2 fm = p1.f_mech[i];
        double vx_p = decay * cur.vx[i] + fcoef * (ax_act + double(fm.x));
        double vy_p = decay * cur.vy[i] + fcoef * (ay_act + double(fm.y));
        double spd = hypot(vx_p, vy_p);
        if (spd > cfg.max_speed && spd > 0.0) {
            double s = cfg.max_speed / spd;
            vx_p *= s; vy_p *= s;
        }
        double dth_pas = fmin(0.25, fmax(-0.25, cfg.pcp_torque_rate * double(p1.torque_passive[i]) * cfg.dt));
        double dth_act = afford * cfg.turn_rate_limit * turn_cmd * cfg.dt;
        new_hd = dev_rem_euclid(th_i + dth_pas + dth_act, V4_TAU);

        double cand_x = dev_rem_euclid(xi + vx_p * cfg.dt, ww);
        double cand_y = dev_rem_euclid(yi + vy_p * cfg.dt, wh);
        if (!dev_is_solid_pos(barrier, cand_x, cand_y, cfg.gx, cfg.gy, inv_cw, inv_ch)) {
            new_px = cand_x; new_py = cand_y; new_vx = vx_p; new_vy = vy_p;
        } else {
            if (!dev_is_solid_pos(barrier, cand_x, yi, cfg.gx, cfg.gy, inv_cw, inv_ch)) {
                new_px = cand_x; new_vx = vx_p;
            } else {
                new_vx = -vx_p * cfg.wall_restitution;
            }
            if (!dev_is_solid_pos(barrier, new_px, cand_y, cfg.gx, cfg.gy, inv_cw, inv_ch)) {
                new_py = cand_y; new_vy = vy_p;
            } else {
                new_vy = -vy_p * cfg.wall_restitution;
            }
        }
    }

    // 5c. Paid scent morphogen secretion driven by bioelectric h[0], h[1]
    if (e_rem > 0.0 && cfg.morph_enabled && cfg.morph_sec_rate > 0.0) {
        float hs[2] = { next_h.x, next_h.y };
        for (int ch = 0; ch < 2; ++ch) {
            if (e_rem <= 0.0) break;
            if (hs[ch] > 0.25f) {
                double frac = double(hs[ch] - 0.25f) / 0.75;
                double mreq = frac * cfg.morph_sec_rate * cfg.dt;
                double creq = mreq * cfg.morph_sec_cost;
                if (creq > 0.0) {
                    double paid = fmin(e_rem, creq);
                    e_rem -= paid;
                    atomicAdd(&stats->sig_flow, paid);
                    dev_deposit_morph_cic(field_next, barrier, ch, cfg.gx, cfg.gy, inv_cw, inv_ch,
                                          new_px, new_py, mreq * (paid / creq));
                } else {
                    dev_deposit_morph_cic(field_next, barrier, ch, cfg.gx, cfg.gy, inv_cw, inv_ch,
                                          new_px, new_py, mreq);
                }
            }
        }
    }

    // 5d. Hippo-YAP contact-inhibited oriented mitosis (`INV-06`, `INV-11`, `INV-12`)
    uint64_t next_cd = cur.cooldown_until[i];
    double hippo = fmin(1.0, fmax(0.0, 1.0 - double(p1.contact_count[i]) / cfg.hippo_crowding_limit));
    if (e_rem > 0.0 && cur_tick >= next_cd && e_rem >= cfg.min_parent_e_attempt && hippo > 0.0 && repro_gate > 0.0) {
        double rate = cfg.repro_max_rate * repro_gate * hippo;
        double p_birth = -expm1(-rate * cfg.dt);
        PhiloxBlock bw = dev_philox4x64_10(cfg.seed, STREAM_BIRTH, cur.id[i], cur_tick, LANE_TOPO_0, 0ULL);
        if (dev_half_open_unit(bw.w[0]) < p_birth) {
            double avail = e_rem - cfg.birth_energy;
            double child_e = avail * 0.48;
            double parent_after = avail - child_e;
            if (avail > 0.0 && child_e >= cfg.min_child_e && parent_after >= cfg.min_parent_e_after) {
                int fidx = dev_try_pop_slot(free_top);
                if (fidx < 0) {
                    atomicAdd(&stats->refused_births, 1ULL);
                } else {
                    int out_child = atomicAdd(next_count, 1);
                    if (out_child >= int(cfg.max_pop)) {
                        atomicSub(next_count, 1);
                        // Return unused genome slot to dead_slots for reclamation
                        int dpos = atomicAdd(dead_count, 1);
                        dead_slots[dpos] = free_slots[fidx];
                        atomicAdd(&stats->refused_births, 1ULL);
                    } else {
                        uint32_t child_gslot = uint32_t(free_slots[fidx]);
                        uint64_t child_id = uint64_t(atomicAdd(next_org_id, 1ULL));
                        e_rem = parent_after;
                        next_cd = cur_tick + cfg.cooldown_ticks;

                        // Mutate traits + weights directly into child_gslot
                        float4 ch_base = c_base_i;
                        float4 ch_tr = tr_i;
                        float4 ch_kick = cur.epi_kick[i];
                        uint16_t* cwptr = weights_slab + size_t(child_gslot) * size_t(cfg.params_per_org);

                        if (cfg.variant == 2) {
                            // FreshOffspring control
                            PhiloxBlock t0 = dev_philox4x64_10(cfg.seed, STREAM_FOUNDERS, child_id, 1ULL, LANE_AFF_2, 0ULL);
                            PhiloxBlock t1 = dev_philox4x64_10(cfg.seed, STREAM_FOUNDERS, child_id, 2ULL, LANE_AFF_2, 0ULL);
                            PhiloxBlock t2 = dev_philox4x64_10(cfg.seed, STREAM_FOUNDERS, child_id, 3ULL, LANE_AFF_2, 0ULL);
                            ch_base = dev_normalize4(make_float4(
                                float(dev_half_open_unit(t0.w[0])*2.0 - 1.0),
                                float(dev_half_open_unit(t0.w[1])*2.0 - 1.0),
                                float(dev_half_open_unit(t0.w[2])*2.0 - 1.0),
                                float(dev_half_open_unit(t0.w[3])*2.0 - 1.0)
                            ), make_float4(1,0,0,0));
                            ch_tr.x = float(dev_half_open_unit(t1.w[0]) * 0.35);
                            ch_tr.y = float(0.04 + dev_half_open_unit(t1.w[1]) * 0.88);
                            ch_tr.z = float((dev_half_open_unit(t1.w[2])*2.0 - 1.0) * 0.55 * cfg.max_wedge);
                            ch_tr.w = float(fmin(0.95, fmax(0.05, cfg.base_adhesion_init + (dev_half_open_unit(t1.w[3])*2.0 - 1.0)*0.15)));
                            ch_kick = make_float4(
                                float((dev_half_open_unit(t2.w[0])*2.0 - 1.0)*0.25),
                                float((dev_half_open_unit(t2.w[1])*2.0 - 1.0)*0.25),
                                float((dev_half_open_unit(t2.w[2])*2.0 - 1.0)*0.25),
                                float((dev_half_open_unit(t2.w[3])*2.0 - 1.0)*0.25)
                            );
                            double sw1 = (1.0 / sqrt(double(V4_INPUT_LEN))) * 0.9;
                            double sw2 = (1.0 / sqrt(double(H))) * 0.9;
                            int p = 0; uint64_t dr = 0;
                            while (p < cfg.params_per_org) {
                                PhiloxBlock bl = dev_philox4x64_10(cfg.seed, STREAM_FOUNDERS, child_id, 10ULL, LANE_WEIGHT_0, dr++);
                                for (int k = 0; k < 4 && p < cfg.params_per_org; ++k, ++p) {
                                    double u = dev_half_open_unit(bl.w[k])*2.0 - 1.0;
                                    double val = (p < off_b1) ? u*sw1 : (p < off_w2) ? 0.0 : (p < off_b2) ? u*sw2 : (p < off_ereg) ? 0.0 : u*0.45;
                                    cwptr[p] = __half_as_ushort(__float2half_rn(float(val)));
                                }
                            }
                        } else {
                            if (cfg.mut_trait_std > 0.0) {
                                PhiloxBlock t0 = dev_philox4x64_10(cfg.seed, STREAM_MUTATION, cur.id[i], cur_tick, LANE_AFF_3, 0ULL);
                                PhiloxBlock t1 = dev_philox4x64_10(cfg.seed, STREAM_MUTATION, cur.id[i], cur_tick, LANE_AFF_3, 1ULL);
                                PhiloxBlock t2 = dev_philox4x64_10(cfg.seed, STREAM_MUTATION, cur.id[i], cur_tick, LANE_AFF_3, 2ULL);
                                double ts = cfg.mut_trait_std;
                                ch_base = dev_normalize4(make_float4(
                                    ch_base.x + float(dev_tri_noise(t0.w[0]) * ts * 0.08),
                                    ch_base.y + float(dev_tri_noise(t0.w[1]) * ts * 0.08),
                                    ch_base.z + float(dev_tri_noise(t0.w[2]) * ts * 0.08),
                                    ch_base.w + float(dev_tri_noise(t0.w[3]) * ts * 0.08)
                                ), c_base_i);
                                ch_tr.x = float(fmin(1.0, fmax(0.0, double(ch_tr.x) + dev_tri_noise(t1.w[0])*ts*0.35)));
                                ch_tr.y = float(fmin(0.95, fmax(0.05, double(ch_tr.y) + dev_tri_noise(t1.w[1])*ts*0.45)));
                                ch_tr.z = float(fmin(cfg.max_wedge, fmax(-cfg.max_wedge, double(ch_tr.z) + dev_tri_noise(t1.w[2])*ts*0.25)));
                                ch_tr.w = float(fmin(0.95, fmax(0.05, double(ch_tr.w) + dev_tri_noise(t1.w[3])*ts*0.45)));
                                ch_kick.x = float(fmin(1.0, fmax(-1.0, double(ch_kick.x) + dev_tri_noise(t2.w[0])*ts*0.5)));
                                ch_kick.y = float(fmin(1.0, fmax(-1.0, double(ch_kick.y) + dev_tri_noise(t2.w[1])*ts*0.5)));
                                ch_kick.z = float(fmin(1.0, fmax(-1.0, double(ch_kick.z) + dev_tri_noise(t2.w[2])*ts*0.5)));
                                ch_kick.w = float(fmin(1.0, fmax(-1.0, double(ch_kick.w) + dev_tri_noise(t2.w[3])*ts*0.5)));
                            }
                            if (cfg.variant != 3 && cfg.mut_weight_std > 0.0 && (cfg.mut_weight_prob > 0.0 || cfg.mut_ereg_prob > 0.0)) {
                                int p = 0; uint64_t dr = 0;
                                while (p < cfg.params_per_org) {
                                    PhiloxBlock bl = dev_philox4x64_10(cfg.seed, STREAM_MUTATION, cur.id[i], cur_tick, LANE_WEIGHT_1, dr++);
                                    for (int pair = 0; pair < 2 && p < cfg.params_per_org; ++pair, ++p) {
                                        double prob = (p >= off_ereg) ? cfg.mut_ereg_prob : cfg.mut_weight_prob;
                                        uint16_t bits = wptr[p];
                                        if (dev_half_open_unit(bl.w[pair * 2]) < prob) {
                                            double cur_v = double(__half2float(__ushort_as_half(bits)));
                                            double nv = fmin(16.0, fmax(-16.0, cur_v + dev_tri_noise(bl.w[pair * 2 + 1]) * cfg.mut_weight_std));
                                            bits = __half_as_ushort(__float2half_rn(float(nv)));
                                        }
                                        cwptr[p] = bits;
                                    }
                                }
                            } else {
                                for (int p = 0; p < cfg.params_per_org; ++p) cwptr[p] = wptr[p];
                            }
                        }

                        double bud_ang = cfg.oriented_budding ? (new_hd + bud_rel) : (dev_half_open_unit(bw.w[1]) * V4_TAU);
                        double r_bud = cfg.budding_offset_diameters * d0;
                        double cpx = dev_rem_euclid(new_px + r_bud * cos(bud_ang), ww);
                        double cpy = dev_rem_euclid(new_py + r_bud * sin(bud_ang), wh);
                        if (dev_is_solid_pos(barrier, cpx, cpy, cfg.gx, cfg.gy, inv_cw, inv_ch)) {
                            cpx = new_px; cpy = new_py;
                        }

                        float4 ch_h = next_h;
                        if (cfg.epi_enabled) {
                            float km = float(cfg.asymmetric_kick);
                            ch_h.x = fminf(1.0f, fmaxf(-1.0f, next_h.x + km * ch_kick.x));
                            ch_h.y = fminf(1.0f, fmaxf(-1.0f, next_h.y + km * ch_kick.y));
                            ch_h.z = fminf(1.0f, fmaxf(-1.0f, next_h.z + km * ch_kick.z));
                            ch_h.w = fminf(1.0f, fmaxf(-1.0f, next_h.w + km * ch_kick.w));
                        }
                        float4 ch_ceff = ch_base;
                        if (cfg.epi_enabled) {
                            float alpha_e = float(cfg.epi_mod_strength);
                            float hv[4] = { ch_h.x, ch_h.y, ch_h.z, ch_h.w };
                            float rc[4] = { ch_base.x, ch_base.y, ch_base.z, ch_base.w };
#pragma unroll
                            for (int r = 0; r < 4; ++r) {
                                float dlt = 0.0f;
#pragma unroll
                                for (int c = 0; c < 4; ++c) {
                                    dlt += __half2float(__ushort_as_half(cwptr[off_ereg + r * 4 + c])) * hv[c];
                                }
                                rc[r] += alpha_e * dlt;
                            }
                            ch_ceff = dev_normalize4(make_float4(rc[0], rc[1], rc[2], rc[3]), ch_base);
                        }

                        nxt.id[out_child] = child_id;
                        nxt.lineage[out_child] = cur.lineage[i];
                        nxt.age_ticks[out_child] = 0ULL;
                        nxt.cooldown_until[out_child] = next_cd;
                        nxt.genome_slot[out_child] = child_gslot;
                        nxt.px[out_child] = cpx;
                        nxt.py[out_child] = cpy;
                        nxt.vx[out_child] = new_vx;
                        nxt.vy[out_child] = new_vy;
                        nxt.heading[out_child] = new_hd;
                        nxt.energy[out_child] = child_e;
                        nxt.prev_energy[out_child] = child_e;
                        nxt.rec[out_child] = ch_h;
                        nxt.c_eff[out_child] = ch_ceff;
                        nxt.c_base[out_child] = ch_base;
                        nxt.epi_kick[out_child] = ch_kick;
                        nxt.traits[out_child] = ch_tr;
                        nxt.eff0[out_child] = make_float4(ch_tr.w, 0.0f, 0.0f, next_armor);
                        nxt.eff1[out_child] = make_float4(next_bite, ch_tr.y, ch_tr.z, p1.contact_count[i]);
                        atomicAdd(&stats->births, 1ULL);
                    }
                }
            }
        }
    }

    // 5e. Death & corpse recycling OR write surviving parent to compact nxt buffer
    if (e_rem <= 1e-12) {
        atomicAdd(&stats->deaths, 1ULL);
        if (e_rem > 0.0) {
            dev_deposit_conserved_cic(field_next, barrier, cfg.gx, cfg.gy, inv_cw, inv_ch,
                                      new_px, new_py, e_rem * cfg.corpse_recycle_frac, next_c_eff);
        }
        int dpos = atomicAdd(dead_count, 1);
        dead_slots[dpos] = int(gslot_i);
    } else {
        int out_i = atomicAdd(next_count, 1);
        if (out_i < int(cfg.max_pop)) {
            nxt.id[out_i] = cur.id[i];
            nxt.lineage[out_i] = cur.lineage[i];
            nxt.age_ticks[out_i] = cur.age_ticks[i] + 1ULL;
            nxt.cooldown_until[out_i] = next_cd;
            nxt.genome_slot[out_i] = gslot_i;
            nxt.px[out_i] = new_px;
            nxt.py[out_i] = new_py;
            nxt.vx[out_i] = new_vx;
            nxt.vy[out_i] = new_vy;
            nxt.heading[out_i] = new_hd;
            nxt.energy[out_i] = e_rem;
            nxt.prev_energy[out_i] = ei;
            nxt.rec[out_i] = next_h;
            nxt.c_eff[out_i] = next_c_eff;
            nxt.c_base[out_i] = c_base_i;
            nxt.epi_kick[out_i] = cur.epi_kick[i];
            nxt.traits[out_i] = tr_i;
            nxt.eff0[out_i] = make_float4(next_adh, next_con, next_shear, next_armor);
            nxt.eff1[out_i] = make_float4(next_bite, next_pol, next_wedge, p1.contact_count[i]);
        } else {
            atomicSub(next_count, 1);
            int dpos = atomicAdd(dead_count, 1);
            dead_slots[dpos] = int(gslot_i);
        }
    }
}

__global__ void k_reclaim_dead_slots(
    const int* __restrict__ dead_slots,
    const int* __restrict__ dead_count,
    int* __restrict__ free_slots,
    int* __restrict__ free_top,
    int max_cap
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int dc = *dead_count;
    if (i >= dc) return;
    int pos = atomicAdd(free_top, 1);
    if (pos < max_cap) {
        free_slots[pos] = dead_slots[i];
    } else {
        atomicSub(free_top, 1);
    }
}

// ---------------------------------------------------------------------------
// Kernel 5: Positive Neumann Field Diffusion, Decay, Cone Guard & Drifting Blooms
// ---------------------------------------------------------------------------
__global__ void k_diffuse_plane_step(
    int gx, int gy,
    const float* __restrict__ src,
    const float* __restrict__ barrier,
    float* __restrict__ dst,
    float rx, float ry, float keep_scale, int clamp_nonneg
) {
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    int n = gx * gy;
    if (c >= n) return;
    if (barrier[c] >= 0.5f) { dst[c] = 0.0f; return; }
    int ix = c % gx, iy = c / gx;
    int c_l = iy * gx + ((ix == 0) ? (gx - 1) : (ix - 1));
    int c_r = iy * gx + ((ix + 1 == gx) ? 0 : (ix + 1));
    int c_d = ((iy == 0) ? (gy - 1) : (iy - 1)) * gx + ix;
    int c_u = ((iy + 1 == gy) ? 0 : (iy + 1)) * gx + ix;

    float v_c = src[c];
    float wl = (barrier[c_l] < 0.5f) ? rx : 0.0f;
    float wr = (barrier[c_r] < 0.5f) ? rx : 0.0f;
    float wd = (barrier[c_d] < 0.5f) ? ry : 0.0f;
    float wu = (barrier[c_u] < 0.5f) ? ry : 0.0f;
    float wc = 1.0f - (wl + wr + wd + wu);
    float val = (wc * v_c + wl * src[c_l] + wr * src[c_r] + wd * src[c_d] + wu * src[c_u]) * keep_scale;
    if (clamp_nonneg && val < 0.0f) val = 0.0f;
    dst[c] = val;
}

__global__ void k_field_cone_guard(int n_cells, float* __restrict__ field) {
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= n_cells) return;
    double e = double(field[PLANE_ENERGY * n_cells + c]);
    if (e <= 0.0) {
        field[PLANE_ENERGY * n_cells + c] = 0.0f;
        for (int k = 0; k < V4_MOMENTS; ++k) field[(PLANE_MOMENT0 + k) * n_cells + c] = 0.0f;
        return;
    }
    double m2 = 0.0;
    for (int k = 0; k < V4_MOMENTS; ++k) {
        double mk = double(field[(PLANE_MOMENT0 + k) * n_cells + c]);
        m2 += mk * mk;
    }
    double norm = sqrt(m2);
    if (norm > e && norm > 0.0) {
        double s = (e * (1.0 - 1e-6)) / norm;
        for (int k = 0; k < V4_MOMENTS; ++k) {
            int idx = (PLANE_MOMENT0 + k) * n_cells + c;
            field[idx] = float(double(field[idx]) * s);
        }
    }
}

__global__ void k_bloom_weight_sums(
    int n_blooms, uint64_t cur_tick, V4SimConfig cfg,
    const V4BloomDev* __restrict__ blooms,
    const float* __restrict__ barrier,
    const float* __restrict__ cell_density,
    double* __restrict__ w_sums
) {
    int bi = blockIdx.x;
    if (bi >= n_blooms) return;
    __shared__ double sh[256];

    const double t_sim = double(cur_tick) * cfg.dt;
    const double ww = cfg.world_w, wh = cfg.world_h;
    const double cw = ww / double(cfg.gx), ch = wh / double(cfg.gy);
    const double sigma = fmax(cw, cfg.bloom_radius);
    const double inv_2s2 = 1.0 / (2.0 * sigma * sigma);
    const double cutoff = 3.2 * sigma;
    const double cut2 = cutoff * cutoff;
    const double shade_k = fmax(0.0, cfg.canopy_shading);

    V4BloomDev b = blooms[bi];
    double bx = dev_rem_euclid(b.ox + t_sim * b.vx, ww);
    double by = dev_rem_euclid(b.oy + t_sim * b.vy, wh);

    int n_cells = cfg.gx * cfg.gy;
    double acc = 0.0;
    for (int c = threadIdx.x; c < n_cells; c += blockDim.x) {
        if (barrier[c] >= 0.5f) continue;
        int ix = c % cfg.gx, iy = c / cfg.gx;
        double dx = (double(ix) + 0.5) * cw - bx;
        if (dx > 0.5 * ww) dx -= ww; else if (dx < -0.5 * ww) dx += ww;
        double dy = (double(iy) + 0.5) * ch - by;
        if (dy > 0.5 * wh) dy -= wh; else if (dy < -0.5 * wh) dy += wh;
        double r2 = dx * dx + dy * dy;
        if (r2 <= cut2) {
            double shd = 1.0 / (1.0 + shade_k * double(cell_density[c]));
            acc += exp(-r2 * inv_2s2) * shd;
        }
    }
    sh[threadIdx.x] = acc;
    __syncthreads();
    for (int s = 128; s > 0; s >>= 1) {
        if (threadIdx.x < s) sh[threadIdx.x] += sh[threadIdx.x + s];
        __syncthreads();
    }
    if (threadIdx.x == 0) w_sums[bi] = sh[0];
}

__global__ void k_bloom_inject(
    int n_blooms, int open_cells, uint64_t cur_tick, V4SimConfig cfg,
    const V4BloomDev* __restrict__ blooms,
    const double* __restrict__ w_sums,
    const float* __restrict__ cell_density,
    float* __restrict__ field
) {
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    int n_cells = cfg.gx * cfg.gy;
    if (c >= n_cells || open_cells <= 0) return;
    if (field[PLANE_BARRIER * n_cells + c] >= 0.5f) return;

    const double t_sim = double(cur_tick) * cfg.dt;
    const double ww = cfg.world_w, wh = cfg.world_h;
    const double cw = ww / double(cfg.gx), ch = wh / double(cfg.gy);
    const double open_area = double(open_cells) * cw * ch;
    const double total_budget = cfg.ambient_power_area * open_area * cfg.dt;
    const double purity = fmin(1.0, fmax(0.0, cfg.ambient_purity));
    const double shade_k = fmax(0.0, cfg.canopy_shading);
    const double shd = 1.0 / (1.0 + shade_k * double(cell_density[c]));

    bool use_blooms = (n_blooms > 0);
    double bg_frac = use_blooms ? fmin(1.0, fmax(0.0, cfg.bloom_bg_frac)) : 1.0;

    double add_e = 0.0;
    double add_m[4] = {0, 0, 0, 0};

    if (bg_frac > 0.0) {
        add_e += (total_budget * bg_frac / double(open_cells)) * shd;
    }

    if (use_blooms && bg_frac < 1.0) {
        int ix = c % cfg.gx, iy = c / cfg.gx;
        double wx = (double(ix) + 0.5) * cw;
        double wy = (double(iy) + 0.5) * ch;
        double sigma = fmax(cw, cfg.bloom_radius);
        double inv_2s2 = 1.0 / (2.0 * sigma * sigma);
        double cut2 = (3.2 * sigma) * (3.2 * sigma);
        double per_bloom = (total_budget * (1.0 - bg_frac)) / double(n_blooms);

        for (int bi = 0; bi < n_blooms; ++bi) {
            double ws = w_sums[bi];
            if (ws <= 1e-18) continue;
            V4BloomDev b = blooms[bi];
            double bx = dev_rem_euclid(b.ox + t_sim * b.vx, ww);
            double by = dev_rem_euclid(b.oy + t_sim * b.vy, wh);
            double dx = wx - bx; if (dx > 0.5 * ww) dx -= ww; else if (dx < -0.5 * ww) dx += ww;
            double dy = wy - by; if (dy > 0.5 * wh) dy -= wh; else if (dy < -0.5 * wh) dy += wh;
            double r2 = dx * dx + dy * dy;
            if (r2 <= cut2) {
                double de = (per_bloom / ws) * exp(-r2 * inv_2s2) * shd;
                add_e += de;
                for (int k = 0; k < 4; ++k) add_m[k] += de * purity * b.dir[k];
            }
        }
    }

    if (add_e > 0.0) {
        field[PLANE_ENERGY * n_cells + c] += float(add_e);
        for (int k = 0; k < 4; ++k) {
            field[(PLANE_MOMENT0 + k) * n_cells + c] += float(add_m[k]);
        }
    }
}

// ---------------------------------------------------------------------------
// Kernel 6: Telemetry Reduction on Reporting Ticks
// ---------------------------------------------------------------------------
__global__ void k_reduce_org_telemetry(int n_orgs, V4OrgBuf cur, V4WindowStats* __restrict__ stats) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n_orgs) return;
    double e = cur.energy[i];
    float cc = cur.eff1[i].w;
    float adh = cur.eff0[i].x;
    float arm = cur.eff0[i].w;
    float bt = cur.eff1[i].x;
    double spd = hypot(cur.vx[i], cur.vy[i]);
    float4 ce = cur.c_eff[i], cb = cur.c_base[i];
    double ed = sqrt(double(ce.x-cb.x)*(ce.x-cb.x) + double(ce.y-cb.y)*(ce.y-cb.y)
                   + double(ce.z-cb.z)*(ce.z-cb.z) + double(ce.w-cb.w)*(ce.w-cb.w));
    atomicAdd(&stats->sum_org_energy, e);
    atomicAdd(&stats->sum_contacts, double(cc));
    if (cc >= 0.5f) atomicAdd(&stats->clustered_count, 1ULL);
    atomicAdd(&stats->sum_adhesion, double(adh));
    atomicAdd(&stats->sum_armor, double(arm));
    atomicAdd(&stats->sum_bite, double(bt));
    atomicAdd(&stats->sum_speed, spd);
    atomicAdd(&stats->sum_epi_div, ed);
}

__global__ void k_reduce_field_energy(int n_cells, const float* __restrict__ field, double* __restrict__ out_sum) {
    __shared__ double sh[256];
    double acc = 0.0;
    for (int c = blockIdx.x * blockDim.x + threadIdx.x; c < n_cells; c += blockDim.x * gridDim.x) {
        acc += double(field[PLANE_ENERGY * n_cells + c]);
    }
    sh[threadIdx.x] = acc;
    __syncthreads();
    for (int s = 128; s > 0; s >>= 1) {
        if (threadIdx.x < s) sh[threadIdx.x] += sh[threadIdx.x + s];
        __syncthreads();
    }
    if (threadIdx.x == 0) atomicAdd(out_sum, sh[0]);
}
