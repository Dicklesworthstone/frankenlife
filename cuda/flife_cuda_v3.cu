// FrankenLife Version 3 (`field-ecology-v3`) 100% GPU-Resident Ada Lovelace
// Single-GPU & Dual-RTX-4090 P2P CUDA Simulation Engine (`V3-10`).
//
// Ada Lovelace (`sm_89`) optimized driver:
// - Compact `active_slots` & `due_slots` lists (zero wasted warps at cap=3M!).
// - Batched 3D diffusion & upwind advection (9 conserved planes in 1 launch!).
// - Separated 1-thread/org FP32 sensing + 1-warp/due-org coalesced half2 MLP.
// - Single-shot contiguous 19-plane Dual-4090 P2P all-reduce.
// - Exact Checkpoint v4 (`FLIFEV3\0`) + `V3RenderEpoch` (`FLV3EPCH`) + NDJSON.

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <sys/stat.h>
#include <vector>

#include "v3_io.cuh"
#include "v3_kernels.cuh"

#define CUDA_CHECK(call)                                                                          \
    do {                                                                                          \
        cudaError_t _e = (call);                                                                  \
        if (_e != cudaSuccess) {                                                                  \
            std::ostringstream _oss;                                                              \
            _oss << "CUDA error at " << __FILE__ << ":" << __LINE__ << " (" << #call << "): "     \
                 << cudaGetErrorString(_e);                                                       \
            throw std::runtime_error(_oss.str());                                                 \
        }                                                                                         \
    } while (0)

static inline int diffusion_substeps_host(double hx, double hy, double diff, double dt) {
    if (diff <= 0.0 || dt <= 0.0) return 1;
    double courant = 2.0 * diff * dt * (1.0 / (hx * hx) + 1.0 / (hy * hy));
    if (courant <= 0.90) return 1;
    return std::max(1, int(std::ceil(courant / 0.90)));
}

// Exact Neumaier compensated sum matching `flife_core::ledger::CompensatedSum` bit-for-bit.
struct NeumaierSum {
    double sum = 0.0;
    double comp = 0.0;
    void add(double value) {
        double total = sum + value;
        if (std::fabs(sum) >= std::fabs(value)) {
            comp += (sum - total) + value;
        } else {
            comp += (value - total) + sum;
        }
        sum = total;
    }
    double value() const { return sum + comp; }
};

struct GpuReplica {
    int dev_id = 0;
    int cap = 0;
    int max_births_tick = 0;
    int gx = 0, gy = 0, cells = 0;
    uint32_t total_params = 0;
    cudaStream_t stream = nullptr;

    // Field & derived grids (22 MB on 512x512 -> 100% L2 resident!)
    float* d_field_cur = nullptr;   // 21 * cells
    float* d_field_next = nullptr;  // 21 * cells
    float* d_obs_field = nullptr;   // 21 * cells
    float* d_energy_far = nullptr;  // cells
    float* d_pressure = nullptr;    // cells
    float* d_vorticity = nullptr;   // cells
    float* d_wall_prox = nullptr;   // cells
    float* d_tmp_planes = nullptr;  // 9 * cells (for batched 3D diffusion & advection!)
    float* d_face_u = nullptr;      // cells
    float* d_face_v = nullptr;      // cells
    float* d_div = nullptr;         // cells
    float* d_phi = nullptr;         // cells
    float* d_demand = nullptr;      // cells
    float* d_grant_ratio = nullptr; // cells
    float* d_dep_all = nullptr;     // contiguous 19 * cells (1 e + 8 m + 8 s + 2 imp)
    float* d_p2p_buf = nullptr;     // 19 * cells (single-shot Dual-4090 P2P!)

    // Organism SoA arrays (O(1) free-list slot pool; zero per-tick compaction!)
    uint8_t*  d_alive = nullptr;
    uint64_t* d_id = nullptr;
    uint64_t* d_lineage = nullptr;
    uint32_t* d_gen = nullptr;
    uint64_t* d_birth_tick = nullptr;
    uint64_t* d_cooldown = nullptr;
    uint32_t* d_phase = nullptr;
    uint8_t*  d_held_valid = nullptr;
    double*   d_px = nullptr;
    double*   d_py = nullptr;
    double*   d_vx = nullptr;
    double*   d_vy = nullptr;
    double*   d_heading = nullptr;
    double*   d_energy = nullptr;
    double*   d_dE = nullptr;
    float*    d_held_raw = nullptr;   // cap * 52
    float*    d_rec = nullptr;        // cap * 8
    float*    d_affinity = nullptr;   // cap * 8
    float*    d_epi_kick = nullptr;   // cap * 8
    __half*   d_weights = nullptr;    // cap * total_params
    uint8_t*  d_eval_flag = nullptr;  // cap
    float*    d_req = nullptr;        // cap
    float*    d_obs_x = nullptr;      // cap * 64
    float*    d_obs_grads = nullptr;  // cap * 24

    int32_t*            d_active_slots = nullptr;
    int32_t*            d_due_slots = nullptr;
    int32_t*            d_counts = nullptr; // [0]=active, [1]=due, [2]=birth, [3]=dead
    int32_t*            h_counts = nullptr; // pinned host mirror!
    int32_t*            d_free_stack = nullptr;
    int32_t*            d_free_top = nullptr;
    int32_t*            d_dead_queue = nullptr;
    unsigned long long* d_next_org_id = nullptr;
    BirthReq*           d_birth_queue = nullptr;
    TickStatsDev*       d_stats = nullptr;

    int32_t n_active_cur = 0;

    void allocate(int device, int slot_cap, const V3SimConfig& cfg) {
        dev_id = device;
        cap = std::max(1, slot_cap);
        max_births_tick = std::max(4096, std::min(cap, 262144));
        gx = int(cfg.gx); gy = int(cfg.gy); cells = gx * gy;
        total_params = cfg.total_params;

        CUDA_CHECK(cudaSetDevice(dev_id));
        CUDA_CHECK(cudaStreamCreate(&stream));

        size_t fbytes = size_t(V3_PLANES) * cells * sizeof(float);
        size_t pbytes = size_t(cells) * sizeof(float);
        CUDA_CHECK(cudaMalloc(&d_field_cur, fbytes));
        CUDA_CHECK(cudaMalloc(&d_field_next, fbytes));
        CUDA_CHECK(cudaMalloc(&d_obs_field, fbytes));
        CUDA_CHECK(cudaMalloc(&d_energy_far, pbytes));
        CUDA_CHECK(cudaMalloc(&d_pressure, pbytes));
        CUDA_CHECK(cudaMalloc(&d_vorticity, pbytes));
        CUDA_CHECK(cudaMalloc(&d_wall_prox, pbytes));
        CUDA_CHECK(cudaMalloc(&d_tmp_planes, size_t(9) * pbytes));
        CUDA_CHECK(cudaMalloc(&d_face_u, pbytes));
        CUDA_CHECK(cudaMalloc(&d_face_v, pbytes));
        CUDA_CHECK(cudaMalloc(&d_div, pbytes));
        CUDA_CHECK(cudaMalloc(&d_phi, pbytes));
        CUDA_CHECK(cudaMalloc(&d_demand, pbytes));
        CUDA_CHECK(cudaMalloc(&d_grant_ratio, pbytes));
        CUDA_CHECK(cudaMalloc(&d_dep_all, size_t(DEP_PLANES) * pbytes));
        CUDA_CHECK(cudaMalloc(&d_p2p_buf, size_t(DEP_PLANES) * pbytes));

        size_t sc = size_t(cap);
        CUDA_CHECK(cudaMalloc(&d_alive, sc));
        CUDA_CHECK(cudaMalloc(&d_id, sc * sizeof(uint64_t)));
        CUDA_CHECK(cudaMalloc(&d_lineage, sc * sizeof(uint64_t)));
        CUDA_CHECK(cudaMalloc(&d_gen, sc * sizeof(uint32_t)));
        CUDA_CHECK(cudaMalloc(&d_birth_tick, sc * sizeof(uint64_t)));
        CUDA_CHECK(cudaMalloc(&d_cooldown, sc * sizeof(uint64_t)));
        CUDA_CHECK(cudaMalloc(&d_phase, sc * sizeof(uint32_t)));
        CUDA_CHECK(cudaMalloc(&d_held_valid, sc));
        CUDA_CHECK(cudaMalloc(&d_px, sc * sizeof(double)));
        CUDA_CHECK(cudaMalloc(&d_py, sc * sizeof(double)));
        CUDA_CHECK(cudaMalloc(&d_vx, sc * sizeof(double)));
        CUDA_CHECK(cudaMalloc(&d_vy, sc * sizeof(double)));
        CUDA_CHECK(cudaMalloc(&d_heading, sc * sizeof(double)));
        CUDA_CHECK(cudaMalloc(&d_energy, sc * sizeof(double)));
        CUDA_CHECK(cudaMalloc(&d_dE, sc * sizeof(double)));
        CUDA_CHECK(cudaMalloc(&d_held_raw, sc * V3_RAW_OUT_LEN * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_rec, sc * V3_REC_LEN * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_affinity, sc * V3_MOMENTS * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_epi_kick, sc * V3_REC_LEN * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_weights, sc * size_t(total_params) * sizeof(__half)));
        CUDA_CHECK(cudaMalloc(&d_eval_flag, sc));
        CUDA_CHECK(cudaMalloc(&d_req, sc * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_obs_x, sc * V3_INPUT_LEN * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_obs_grads, sc * 24 * sizeof(float)));

        CUDA_CHECK(cudaMalloc(&d_active_slots, sc * sizeof(int32_t)));
        CUDA_CHECK(cudaMalloc(&d_due_slots, sc * sizeof(int32_t)));
        CUDA_CHECK(cudaMalloc(&d_counts, 4 * sizeof(int32_t)));
        CUDA_CHECK(cudaMallocHost(&h_counts, 4 * sizeof(int32_t)));
        CUDA_CHECK(cudaMalloc(&d_free_stack, sc * sizeof(int32_t)));
        CUDA_CHECK(cudaMalloc(&d_free_top, sizeof(int32_t)));
        CUDA_CHECK(cudaMalloc(&d_dead_queue, sc * sizeof(int32_t)));
        CUDA_CHECK(cudaMalloc(&d_next_org_id, sizeof(unsigned long long)));
        CUDA_CHECK(cudaMalloc(&d_birth_queue, size_t(max_births_tick) * sizeof(BirthReq)));
        CUDA_CHECK(cudaMalloc(&d_stats, sizeof(TickStatsDev)));
    }

    void upload(
        const std::vector<float>& field_host,
        const std::vector<HostOrganism>& slice_orgs,
        uint64_t start_next_org_id
    ) {
        CUDA_CHECK(cudaSetDevice(dev_id));
        size_t fbytes = size_t(V3_PLANES) * cells * sizeof(float);
        CUDA_CHECK(cudaMemcpy(d_field_cur, field_host.data(), fbytes, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_field_next, field_host.data(), fbytes, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemset(d_vorticity, 0, size_t(cells) * sizeof(float)));
        CUDA_CHECK(cudaMemset(d_pressure, 0, size_t(cells) * sizeof(float)));

        // Rebuild smooth wall_proximity (12 passes matching Rust v3_env::rebuild_wall_proximity)
        CUDA_CHECK(cudaMemcpy(d_wall_prox, d_field_cur + PLANE_BARRIER * cells, size_t(cells) * sizeof(float), cudaMemcpyDeviceToDevice));
        dim3 b2(16, 16), g2((gx + 15) / 16, (gy + 15) / 16);
        for (int p = 0; p < 12; ++p) {
            k_wall_prox_step<<<g2, b2, 0, stream>>>(d_wall_prox, d_field_cur + PLANE_BARRIER * cells, d_tmp_planes, gx, gy);
            CUDA_CHECK(cudaMemcpyAsync(d_wall_prox, d_tmp_planes, size_t(cells) * sizeof(float), cudaMemcpyDeviceToDevice, stream));
        }

        int n = int(slice_orgs.size());
        if (n > cap) throw std::runtime_error("slice organisms exceed GPU slot capacity");

        std::vector<uint8_t>  h_alive(cap, 0), h_hv(cap, 0);
        std::vector<uint64_t> h_id(cap, 0), h_lin(cap, 0), h_bt(cap, 0), h_cd(cap, 0);
        std::vector<uint32_t> h_gen(cap, 0), h_ph(cap, 0);
        std::vector<double>   h_px(cap, 0), h_py(cap, 0), h_vx(cap, 0), h_vy(cap, 0), h_th(cap, 0), h_e(cap, 0), h_de(cap, 0);
        std::vector<float>    h_hr(size_t(cap) * V3_RAW_OUT_LEN, 0.0f);
        std::vector<float>    h_rc(size_t(cap) * V3_REC_LEN, 0.0f);
        std::vector<float>    h_af(size_t(cap) * V3_MOMENTS, 0.0f);
        std::vector<float>    h_ek(size_t(cap) * V3_REC_LEN, 0.0f);
        std::vector<uint16_t> h_w(size_t(n) * total_params, 0);

        for (int i = 0; i < n; ++i) {
            const auto& o = slice_orgs[i];
            h_alive[i] = 1; h_hv[i] = o.held_valid;
            h_id[i] = o.id; h_lin[i] = o.lineage; h_gen[i] = o.generation;
            h_bt[i] = o.birth_tick; h_cd[i] = o.cooldown_until; h_ph[i] = o.phase;
            h_px[i] = o.px; h_py[i] = o.py; h_vx[i] = o.vx; h_vy[i] = o.vy;
            h_th[i] = o.heading; h_e[i] = o.energy; h_de[i] = o.dE;
            std::memcpy(&h_hr[size_t(i) * V3_RAW_OUT_LEN], o.held_raw, V3_RAW_OUT_LEN * sizeof(float));
            std::memcpy(&h_rc[size_t(i) * V3_REC_LEN], o.rec, V3_REC_LEN * sizeof(float));
            for (int k = 0; k < V3_MOMENTS; ++k) h_af[size_t(i) * V3_MOMENTS + k] = float(o.affinity[k]);
            std::memcpy(&h_ek[size_t(i) * V3_REC_LEN], o.epi_kick, V3_REC_LEN * sizeof(float));
            std::memcpy(&h_w[size_t(i) * total_params], o.weights_f16.data(), size_t(total_params) * 2);
        }

        int32_t free_top = cap - n;
        std::vector<int32_t> h_free(cap, 0);
        for (int i = 0; i < free_top; ++i) h_free[i] = cap - 1 - i;

        size_t sc = size_t(cap);
        CUDA_CHECK(cudaMemcpy(d_alive, h_alive.data(), sc, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_id, h_id.data(), sc * sizeof(uint64_t), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_lineage, h_lin.data(), sc * sizeof(uint64_t), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_gen, h_gen.data(), sc * sizeof(uint32_t), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_birth_tick, h_bt.data(), sc * sizeof(uint64_t), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_cooldown, h_cd.data(), sc * sizeof(uint64_t), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_phase, h_ph.data(), sc * sizeof(uint32_t), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_held_valid, h_hv.data(), sc, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_px, h_px.data(), sc * sizeof(double), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_py, h_py.data(), sc * sizeof(double), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_vx, h_vx.data(), sc * sizeof(double), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_vy, h_vy.data(), sc * sizeof(double), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_heading, h_th.data(), sc * sizeof(double), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_energy, h_e.data(), sc * sizeof(double), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_dE, h_de.data(), sc * sizeof(double), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_held_raw, h_hr.data(), h_hr.size() * sizeof(float), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_rec, h_rc.data(), h_rc.size() * sizeof(float), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_affinity, h_af.data(), h_af.size() * sizeof(float), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_epi_kick, h_ek.data(), h_ek.size() * sizeof(float), cudaMemcpyHostToDevice));
        if (n > 0) CUDA_CHECK(cudaMemcpy(d_weights, h_w.data(), h_w.size() * 2, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_free_stack, h_free.data(), sc * sizeof(int32_t), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_free_top, &free_top, sizeof(int32_t), cudaMemcpyHostToDevice));
        unsigned long long nid = (unsigned long long)(start_next_org_id);
        CUDA_CHECK(cudaMemcpy(d_next_org_id, &nid, sizeof(unsigned long long), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemset(d_stats, 0, sizeof(TickStatsDev)));
        CUDA_CHECK(cudaStreamSynchronize(stream));
    }

    // Batched 3D diffusion for `n_planes <= 9` contiguous planes in ONE launch per substep!
    void diffuse_batch(
        const float* src_base, float* dst_base, int n_planes,
        double diff, double decay, double hx, double hy, double dt,
        int clamp_first_only, int clamp_all,
        const float* density = nullptr, float tj_kappa = 0.0f
    ) {
        const float* barrier = d_field_cur + PLANE_BARRIER * cells;
        float dec = (decay > 0.0 && dt > 0.0) ? float(std::exp(-decay * dt)) : 1.0f;
        dim3 b3(16, 16, 1), g3((gx + 15) / 16, (gy + 15) / 16, n_planes);
        if (diff <= 0.0) {
            k_diffuse_batch<<<g3, b3, 0, stream>>>(src_base, barrier, density, dst_base, gx, gy, n_planes, 0.0f, 0.0f, dec, clamp_first_only, clamp_all, tj_kappa);
            return;
        }
        int subs = diffusion_substeps_host(hx, hy, diff, dt);
        double dts = dt / double(subs);
        float ax = float(diff * dts / (hx * hx));
        float ay = float(diff * dts / (hy * hy));
        for (int st = 0; st < subs; ++st) {
            const float* in_p = (st == 0) ? src_base : (((subs - st) & 1) ? d_tmp_planes : dst_base);
            float* out_p = ((subs - 1 - st) & 1) ? d_tmp_planes : dst_base;
            float f_dec = (st == subs - 1) ? dec : 1.0f;
            k_diffuse_batch<<<g3, b3, 0, stream>>>(in_p, barrier, density, out_p, gx, gy, n_planes, ax, ay, f_dec, clamp_first_only, clamp_all, tj_kappa);
        }
    }

    // Phase 0 + 1a: Build compact active_slots & scatter committed tick-n density FIRST
    // (before P2P density sum, tight-junction diffusion, and Beer-Lambert shaded ambient!)
    void launch_phase1a(const V3SimConfig& cfg, uint64_t /*cur_tick*/) {
        CUDA_CHECK(cudaSetDevice(dev_id));
        CUDA_CHECK(cudaMemsetAsync(d_counts, 0, 4 * sizeof(int32_t), stream));

        // 0. Build compact active_slots list (1 launch across cap; ~0.03 ms!)
        int b1 = 256, g_cap = (cap + b1 - 1) / b1;
        k_build_active_list<<<g_cap, b1, 0, stream>>>(d_alive, d_active_slots, &d_counts[0], cap);
        CUDA_CHECK(cudaMemcpyAsync(&h_counts[0], &d_counts[0], sizeof(int32_t), cudaMemcpyDeviceToHost, stream));

        // Copy static barrier plane and fluid velocity into next while active count syncs
        CUDA_CHECK(cudaMemcpyAsync(d_field_next + PLANE_BARRIER * cells,
                                   d_field_cur + PLANE_BARRIER * cells,
                                   size_t(cells) * sizeof(float), cudaMemcpyDeviceToDevice, stream));
        CUDA_CHECK(cudaMemcpyAsync(d_field_next + PLANE_UX * cells, d_field_cur + PLANE_UX * cells,
                                   size_t(2 * cells) * sizeof(float), cudaMemcpyDeviceToDevice, stream));
        CUDA_CHECK(cudaMemsetAsync(d_field_next + PLANE_DENSITY * cells, 0, size_t(cells) * sizeof(float), stream));

        CUDA_CHECK(cudaStreamSynchronize(stream));
        n_active_cur = h_counts[0];

        if (n_active_cur > 0) {
            int g_act = (n_active_cur + b1 - 1) / b1;
            k_scatter_density_active<<<g_act, b1, 0, stream>>>(
                d_active_slots, n_active_cur, d_px, d_py,
                d_field_next + PLANE_BARRIER * cells,
                d_field_next + PLANE_DENSITY * cells,
                gx, gy, float(1.0 / cfg.hx), float(1.0 / cfg.hy));
        }
    }

    // Phase 1b + Phase 2: Tight-junction diffusion, shaded ambient, pressure, MAC fluid, upwind advection, sensing + due MLP + demand
    void launch_phase1b_and_2(const V3SimConfig& cfg, uint64_t cur_tick, uint64_t next_tick) {
        CUDA_CHECK(cudaSetDevice(dev_id));
        dim3 b2(16, 16), g2((gx + 15) / 16, (gy + 15) / 16);
        int b1 = 256, g_cell = (cells + b1 - 1) / b1;
        const float* barrier = d_field_next + PLANE_BARRIER * cells;
        float* density = d_field_next + PLANE_DENSITY * cells;

        // Batched diffusion: all 9 conserved planes (e + m_0..m_7) with optional tight-junction permeability!
        diffuse_batch(d_field_cur + PLANE_ENERGY * cells, d_field_next + PLANE_ENERGY * cells, 9,
                      cfg.field_diffusion, cfg.field_decay, cfg.hx, cfg.hy, cfg.dt, 1, 0,
                      density, float(cfg.tight_junction_kappa));

        // Batched diffusion: 4 morphogen octaves (2 planes each; free diffusing across membranes)
        if (cfg.morph_enabled) {
            for (int oct = 0; oct < 4; ++oct) {
                int ch0 = oct * 2;
                diffuse_batch(d_field_cur + (PLANE_MORPH0 + ch0) * cells,
                              d_field_next + (PLANE_MORPH0 + ch0) * cells, 2,
                              cfg.morph_diff[ch0], cfg.morph_decay[ch0], cfg.hx, cfg.hy, cfg.dt, 0, 1);
            }
        } else {
            CUDA_CHECK(cudaMemsetAsync(d_field_next + PLANE_MORPH0 * cells, 0,
                                       size_t(V3_MORPHOGENS) * cells * sizeof(float), stream));
        }

        if (cfg.ambient_enabled && cfg.ambient_power > 0.0) {
            k_ambient_sunlight<<<g2, b2, 0, stream>>>(d_field_next, gx, gy, cfg, cur_tick, &d_stats->ambient_injected);
        }

        k_compute_pressure<<<g_cell, b1, 0, stream>>>(
            density, barrier, d_pressure, cells, cfg);

        if (cfg.fluid_enabled) {
            float* ux = d_field_next + PLANE_UX * cells;
            float* uy = d_field_next + PLANE_UY * cells;
            // Batched 2-plane viscous diffusion of (u_x, u_y) using non-aliasing upper slice of d_tmp_planes!
            float* dst_uv = d_tmp_planes + size_t(4) * cells;
            diffuse_batch(ux, dst_uv, 2, cfg.fluid_viscosity, cfg.fluid_friction, cfg.hx, cfg.hy, cfg.dt, 0, 0);
            CUDA_CHECK(cudaMemcpyAsync(ux, dst_uv, size_t(2 * cells) * sizeof(float), cudaMemcpyDeviceToDevice, stream));
            k_clamp_fluid_speed<<<g_cell, b1, 0, stream>>>(ux, uy, barrier, cells, float(cfg.fluid_max_speed));

            if (cfg.fluid_proj_sweeps > 0) {
                float inv_hx = float(1.0 / cfg.hx), inv_hy = float(1.0 / cfg.hy);
                float inv_hx2 = inv_hx * inv_hx, inv_hy2 = inv_hy * inv_hy;
                k_fluid_mac_faces<<<g2, b2, 0, stream>>>(ux, uy, barrier, d_face_u, d_face_v, gx, gy);
                k_fluid_div<<<g2, b2, 0, stream>>>(d_face_u, d_face_v, barrier, d_div, gx, gy, inv_hx, inv_hy);
                CUDA_CHECK(cudaMemsetAsync(d_phi, 0, size_t(cells) * sizeof(float), stream));
                for (int sw = 0; sw < cfg.fluid_proj_sweeps; ++sw) {
                    k_fluid_rbgs<<<g2, b2, 0, stream>>>(d_phi, d_div, barrier, gx, gy, inv_hx2, inv_hy2, 0);
                    k_fluid_rbgs<<<g2, b2, 0, stream>>>(d_phi, d_div, barrier, gx, gy, inv_hx2, inv_hy2, 1);
                }
                k_fluid_project_faces<<<g2, b2, 0, stream>>>(d_phi, barrier, d_face_u, d_face_v, gx, gy, inv_hx, inv_hy);
                k_fluid_reconstruct_and_clamp<<<g2, b2, 0, stream>>>(d_face_u, d_face_v, barrier, ux, uy, gx, gy, float(cfg.fluid_max_speed));
            }
            k_compute_vorticity<<<g2, b2, 0, stream>>>(ux, uy, barrier, d_vorticity, gx, gy, float(0.5 / cfg.hx), float(0.5 / cfg.hy));

            double max_c = cfg.fluid_max_speed * cfg.dt * (1.0 / cfg.hx + 1.0 / cfg.hy);
            int adv_subs = (max_c > 0.80) ? std::max(1, int(std::ceil(max_c / 0.80))) : 1;
            float dt_sub = float(cfg.dt / double(adv_subs));
            float inv_hx = float(1.0 / cfg.hx), inv_hy = float(1.0 / cfg.hy);
            if (cfg.fluid_advect_conserved) {
                dim3 g3((gx + 15) / 16, (gy + 15) / 16, 9);
                for (int s = 0; s < adv_subs; ++s) {
                    k_upwind_advect_batch<<<g3, dim3(16, 16, 1), 0, stream>>>(
                        d_field_next + PLANE_ENERGY * cells, ux, uy, barrier, d_tmp_planes,
                        gx, gy, 9, dt_sub, inv_hx, inv_hy, 1, 0);
                    CUDA_CHECK(cudaMemcpyAsync(d_field_next + PLANE_ENERGY * cells, d_tmp_planes,
                                               size_t(9 * cells) * sizeof(float), cudaMemcpyDeviceToDevice, stream));
                }
            }
            if (cfg.fluid_advect_morphogens && cfg.morph_enabled) {
                dim3 g3((gx + 15) / 16, (gy + 15) / 16, 8);
                for (int s = 0; s < adv_subs; ++s) {
                    k_upwind_advect_batch<<<g3, dim3(16, 16, 1), 0, stream>>>(
                        d_field_next + PLANE_MORPH0 * cells, ux, uy, barrier, d_tmp_planes,
                        gx, gy, 8, dt_sub, inv_hx, inv_hy, 0, 1);
                    CUDA_CHECK(cudaMemcpyAsync(d_field_next + PLANE_MORPH0 * cells, d_tmp_planes,
                                               size_t(8 * cells) * sizeof(float), cudaMemcpyDeviceToDevice, stream));
                }
            }
        } else {
            CUDA_CHECK(cudaMemsetAsync(d_field_next + PLANE_UX * cells, 0, size_t(2 * cells) * sizeof(float), stream));
            CUDA_CHECK(cudaMemsetAsync(d_vorticity, 0, size_t(cells) * sizeof(float), stream));
        }

        // Compute 4-pass energy_far & immutable obs_field snapshot
        CUDA_CHECK(cudaMemcpyAsync(d_energy_far, d_field_next + PLANE_ENERGY * cells,
                                   size_t(cells) * sizeof(float), cudaMemcpyDeviceToDevice, stream));
        for (int p = 0; p < 4; ++p) {
            k_blur_energy_far<<<g2, b2, 0, stream>>>(d_energy_far, barrier, d_tmp_planes, gx, gy);
            CUDA_CHECK(cudaMemcpyAsync(d_energy_far, d_tmp_planes, size_t(cells) * sizeof(float), cudaMemcpyDeviceToDevice, stream));
        }
        CUDA_CHECK(cudaMemcpyAsync(d_obs_field, d_field_next,
                                   size_t(V3_PLANES) * cells * sizeof(float), cudaMemcpyDeviceToDevice, stream));

        // Phase 2a: 1-thread-per-active-organism FP32 sensing (32x faster!)
        CUDA_CHECK(cudaMemsetAsync(d_demand, 0, size_t(cells) * sizeof(float), stream));
        if (n_active_cur > 0) {
            int g_act = (n_active_cur + b1 - 1) / b1;
            k_sense_active<<<g_act, b1, 0, stream>>>(
                d_active_slots, n_active_cur,
                d_birth_tick, d_phase, d_held_valid,
                d_px, d_py, d_vx, d_vy, d_heading, d_energy, d_dE,
                d_affinity, d_rec, d_obs_x, d_obs_grads,
                d_due_slots, &d_counts[1], d_eval_flag,
                d_obs_field, d_energy_far, d_pressure, d_vorticity, d_wall_prox,
                next_tick, cfg);
            CUDA_CHECK(cudaMemcpyAsync(&h_counts[1], &d_counts[1], sizeof(int32_t), cudaMemcpyDeviceToHost, stream));
            CUDA_CHECK(cudaStreamSynchronize(stream));

            // Phase 2b: 1-warp-per-DUE-organism coalesced F16 skip-recurrent MLP!
            int n_due = h_counts[1];
            if (n_due > 0) {
                int mlp_threads = MLP_WARPS_PER_BLOCK * 32;
                int mlp_blocks = (n_due + MLP_WARPS_PER_BLOCK - 1) / MLP_WARPS_PER_BLOCK;
                k_mlp_due_warp<<<mlp_blocks, mlp_threads, 0, stream>>>(
                    d_due_slots, n_due, d_held_valid, d_obs_x, d_held_raw, d_rec, d_weights, cfg);
            }

            // Phase 2c: Scatter Michaelis-Menten uptake demand for active organisms
            k_scatter_demand_active<<<g_act, b1, 0, stream>>>(
                d_active_slots, n_active_cur, d_px, d_py, d_held_raw, d_obs_grads,
                d_obs_field + PLANE_BARRIER * cells, d_req, d_demand, cfg);
        }
    }

    // Phase 3 + Phase 4a/b: Exact two-pass uptake debit & active-organism settlement
    void launch_phase3_and_4(const V3SimConfig& cfg, uint64_t cur_tick, uint64_t id_stride) {
        CUDA_CHECK(cudaSetDevice(dev_id));
        int b1 = 256, g_cell = (cells + b1 - 1) / b1;

        k_uptake_debit<<<g_cell, b1, 0, stream>>>(d_obs_field, d_field_next, d_demand, d_grant_ratio, cells);
        CUDA_CHECK(cudaMemsetAsync(d_dep_all, 0, size_t(DEP_PLANES) * cells * sizeof(float), stream));

        if (n_active_cur > 0) {
            int g_act = (n_active_cur + b1 - 1) / b1;
            k_settle_active<<<g_act, b1, 0, stream>>>(
                d_active_slots, n_active_cur,
                d_alive, d_id, d_lineage, d_gen, d_birth_tick, d_cooldown,
                d_px, d_py, d_vx, d_vy, d_heading, d_energy, d_dE,
                d_affinity, d_rec, d_epi_kick, d_held_raw, d_eval_flag,
                d_req, d_obs_grads, d_obs_field, d_grant_ratio, d_dep_all,
                d_free_stack, d_free_top, d_dead_queue, &d_counts[3], d_next_org_id,
                d_birth_queue, &d_counts[2], max_births_tick, id_stride,
                d_stats, cap, cur_tick, cfg);
        }
    }

    // Phase 4c + Phase 5: Apply deposits, fluid recoil, strict cone, births, reclaim dead, publish!
    void launch_phase4c_and_5(const V3SimConfig& cfg, uint64_t cur_tick, bool collect_stats) {
        CUDA_CHECK(cudaSetDevice(dev_id));
        int b1 = 256, g_cell = (cells + b1 - 1) / b1;

        k_apply_deposits_and_cone<<<g_cell, b1, 0, stream>>>(
            d_field_next, d_dep_all, cells, float(cfg.fluid_max_speed), cfg.fluid_enabled ? 1 : 0);

        CUDA_CHECK(cudaMemcpyAsync(&h_counts[2], &d_counts[2], 2 * sizeof(int32_t), cudaMemcpyDeviceToHost, stream));
        CUDA_CHECK(cudaStreamSynchronize(stream));
        int32_t h_bc = std::min(h_counts[2], max_births_tick);
        int32_t h_dc = std::min(h_counts[3], cap);

        if (h_bc > 0) {
            int warps_blk = 4;
            int b_blocks = (h_bc + warps_blk - 1) / warps_blk;
            k_apply_births_warp<<<b_blocks, warps_blk * 32, 0, stream>>>(
                d_birth_queue, h_bc,
                d_alive, d_id, d_lineage, d_gen, d_birth_tick, d_cooldown, d_phase, d_held_valid,
                d_px, d_py, d_vx, d_vy, d_heading, d_energy, d_dE,
                d_affinity, d_rec, d_epi_kick, d_held_raw, d_weights, cur_tick, cfg);
        }
        if (h_dc > 0) {
            int g_d = (h_dc + b1 - 1) / b1;
            k_reclaim_dead_slots<<<g_d, b1, 0, stream>>>(d_free_stack, d_free_top, d_dead_queue, h_dc, cap);
        }
        if (h_bc > 0 || h_dc > 0) {
            k_finalize_free_top<<<1, 1, 0, stream>>>(d_free_top, h_dc, cap);
        }

        std::swap(d_field_cur, d_field_next);

        if (collect_stats) {
            // Rebuild fresh active list including newborns on report ticks only
            CUDA_CHECK(cudaMemsetAsync(&d_counts[0], 0, sizeof(int32_t), stream));
            int g_cap = (cap + b1 - 1) / b1;
            k_build_active_list<<<g_cap, b1, 0, stream>>>(d_alive, d_active_slots, &d_counts[0], cap);
            CUDA_CHECK(cudaMemcpyAsync(&h_counts[0], &d_counts[0], sizeof(int32_t), cudaMemcpyDeviceToHost, stream));
            CUDA_CHECK(cudaStreamSynchronize(stream));
            k_reduce_field_stats<<<g_cell, b1, 0, stream>>>(d_field_cur, d_vorticity, cells, d_stats);
            if (h_counts[0] > 0) {
                int g_act = (h_counts[0] + b1 - 1) / b1;
                k_reduce_org_stats_active<<<g_act, b1, 0, stream>>>(d_active_slots, h_counts[0], d_alive, d_energy, d_rec, d_stats);
            }
        }
    }

    TickStatsDev download_stats() {
        CUDA_CHECK(cudaSetDevice(dev_id));
        TickStatsDev out{};
        CUDA_CHECK(cudaMemcpyAsync(&out, d_stats, sizeof(TickStatsDev), cudaMemcpyDeviceToHost, stream));
        CUDA_CHECK(cudaMemsetAsync(d_stats, 0, sizeof(TickStatsDev), stream));
        CUDA_CHECK(cudaStreamSynchronize(stream));
        return out;
    }

    void download_cells(const V3SimConfig& cfg, std::vector<EpochCellRow>& out_cells) {
        CUDA_CHECK(cudaSetDevice(dev_id));
        CUDA_CHECK(cudaStreamSynchronize(stream));
        size_t sc = size_t(cap);
        std::vector<uint8_t> h_alive(sc);
        std::vector<uint64_t> h_lin(sc);
        std::vector<double> h_px(sc), h_py(sc), h_th(sc), h_e(sc);
        std::vector<float> h_af(sc * 8), h_rc(sc * 8);

        CUDA_CHECK(cudaMemcpy(h_alive.data(), d_alive, sc, cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(h_lin.data(), d_lineage, sc * sizeof(uint64_t), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(h_px.data(), d_px, sc * sizeof(double), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(h_py.data(), d_py, sc * sizeof(double), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(h_th.data(), d_heading, sc * sizeof(double), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(h_e.data(), d_energy, sc * sizeof(double), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(h_af.data(), d_affinity, sc * 8 * sizeof(float), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(h_rc.data(), d_rec, sc * 8 * sizeof(float), cudaMemcpyDeviceToHost));

        double e_scale = std::max(1e-6, cfg.internal_energy_scale);
        for (int s = 0; s < cap; ++s) {
            if (!h_alive[s]) continue;
            EpochCellRow r;
            r.x = float(h_px[s]); r.y = float(h_py[s]); r.heading = float(h_th[s]);
            r.e_norm = float(std::max(0.0, std::min(1.0, h_e[s] / (h_e[s] + e_scale))));
            r.h0 = h_rc[size_t(s) * 8];
            r.lineage_slot = uint16_t(h_lin[s] % 65535ull);
            v3_organism_rgb_host(&h_af[size_t(s) * 8], r.h0, h_rc[size_t(s) * 8 + 1], r.e_norm, r.lineage_slot, cfg.color_mode, r.rgb);
            out_cells.push_back(r);
        }
    }

    void download_full_orgs(std::vector<HostOrganism>& out, uint64_t& max_next_id) {
        CUDA_CHECK(cudaSetDevice(dev_id));
        CUDA_CHECK(cudaStreamSynchronize(stream));
        size_t sc = size_t(cap);
        std::vector<uint8_t> h_alive(sc), h_hv(sc);
        std::vector<uint64_t> h_id(sc), h_lin(sc), h_bt(sc), h_cd(sc);
        std::vector<uint32_t> h_gen(sc), h_ph(sc);
        std::vector<double> h_px(sc), h_py(sc), h_vx(sc), h_vy(sc), h_th(sc), h_e(sc), h_de(sc);
        std::vector<float> h_hr(sc * V3_RAW_OUT_LEN), h_rc(sc * 8), h_af(sc * 8), h_ek(sc * 8);
        std::vector<uint16_t> h_w(sc * total_params);

        CUDA_CHECK(cudaMemcpy(h_alive.data(), d_alive, sc, cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(h_id.data(), d_id, sc * sizeof(uint64_t), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(h_lin.data(), d_lineage, sc * sizeof(uint64_t), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(h_gen.data(), d_gen, sc * sizeof(uint32_t), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(h_bt.data(), d_birth_tick, sc * sizeof(uint64_t), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(h_cd.data(), d_cooldown, sc * sizeof(uint64_t), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(h_ph.data(), d_phase, sc * sizeof(uint32_t), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(h_hv.data(), d_held_valid, sc, cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(h_px.data(), d_px, sc * sizeof(double), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(h_py.data(), d_py, sc * sizeof(double), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(h_vx.data(), d_vx, sc * sizeof(double), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(h_vy.data(), d_vy, sc * sizeof(double), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(h_th.data(), d_heading, sc * sizeof(double), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(h_e.data(), d_energy, sc * sizeof(double), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(h_de.data(), d_dE, sc * sizeof(double), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(h_hr.data(), d_held_raw, h_hr.size() * sizeof(float), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(h_rc.data(), d_rec, h_rc.size() * sizeof(float), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(h_af.data(), d_affinity, h_af.size() * sizeof(float), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(h_ek.data(), d_epi_kick, h_ek.size() * sizeof(float), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(h_w.data(), d_weights, h_w.size() * 2, cudaMemcpyDeviceToHost));

        unsigned long long nid = 0;
        CUDA_CHECK(cudaMemcpy(&nid, d_next_org_id, sizeof(unsigned long long), cudaMemcpyDeviceToHost));
        if (uint64_t(nid) > max_next_id) max_next_id = uint64_t(nid);

        for (int s = 0; s < cap; ++s) {
            if (!h_alive[s]) continue;
            HostOrganism o;
            o.id = h_id[s]; o.lineage = h_lin[s]; o.generation = h_gen[s];
            o.birth_tick = h_bt[s]; o.cooldown_until = h_cd[s];
            o.phase = h_ph[s]; o.held_valid = h_hv[s];
            o.px = h_px[s]; o.py = h_py[s]; o.vx = h_vx[s]; o.vy = h_vy[s];
            o.heading = h_th[s]; o.energy = h_e[s]; o.dE = h_de[s];
            std::memcpy(o.held_raw, &h_hr[size_t(s) * V3_RAW_OUT_LEN], V3_RAW_OUT_LEN * sizeof(float));
            std::memcpy(o.rec, &h_rc[size_t(s) * 8], 8 * sizeof(float));
            for (int k = 0; k < 8; ++k) o.affinity[k] = double(h_af[size_t(s) * 8 + k]);
            std::memcpy(o.epi_kick, &h_ek[size_t(s) * 8], 8 * sizeof(float));
            o.weights_f16.assign(&h_w[size_t(s) * total_params], &h_w[size_t(s + 1) * total_params]);
            out.push_back(std::move(o));
        }
    }
};

// Single-shot peer-to-peer all-reduce sum between GPU 0 & GPU 1 (race-free two-phase sync!)
static inline void p2p_sum_pair(GpuReplica& g0, GpuReplica& g1, float* ptr0, float* ptr1, int n_floats) {
    size_t bytes = size_t(n_floats) * sizeof(float);
    CUDA_CHECK(cudaSetDevice(g0.dev_id));
    CUDA_CHECK(cudaStreamSynchronize(g0.stream));
    CUDA_CHECK(cudaSetDevice(g1.dev_id));
    CUDA_CHECK(cudaStreamSynchronize(g1.stream));

    CUDA_CHECK(cudaSetDevice(g0.dev_id));
    CUDA_CHECK(cudaMemcpyPeerAsync(g0.d_p2p_buf, g0.dev_id, ptr1, g1.dev_id, bytes, g0.stream));
    CUDA_CHECK(cudaSetDevice(g1.dev_id));
    CUDA_CHECK(cudaMemcpyPeerAsync(g1.d_p2p_buf, g1.dev_id, ptr0, g0.dev_id, bytes, g1.stream));

    // Wait for BOTH peer reads to finish before mutating ptr0 / ptr1!
    CUDA_CHECK(cudaSetDevice(g0.dev_id));
    CUDA_CHECK(cudaStreamSynchronize(g0.stream));
    CUDA_CHECK(cudaSetDevice(g1.dev_id));
    CUDA_CHECK(cudaStreamSynchronize(g1.stream));

    int b1 = 256, grid = (n_floats + b1 - 1) / b1;
    CUDA_CHECK(cudaSetDevice(g0.dev_id));
    k_add_arrays<<<grid, b1, 0, g0.stream>>>(ptr0, g0.d_p2p_buf, n_floats);
    CUDA_CHECK(cudaSetDevice(g1.dev_id));
    k_add_arrays<<<grid, b1, 0, g1.stream>>>(ptr1, g1.d_p2p_buf, n_floats);
}

static inline void mkdir_p(const std::string& dir) {
    std::string cur;
    for (size_t i = 0; i < dir.size(); ++i) {
        cur.push_back(dir[i]);
        if (dir[i] == '/' && cur.size() > 1) ::mkdir(cur.c_str(), 0755);
    }
    if (!cur.empty()) ::mkdir(cur.c_str(), 0755);
}

static inline void export_epoch_file(
    const std::string& render_dir, uint64_t tick, const V3SimConfig& cfg,
    std::vector<GpuReplica>& gpus
) {
    int cells = gpus[0].cells;
    std::vector<float> h_field(size_t(V3_PLANES) * cells);
    std::vector<float> h_pres(cells), h_vort(cells);
    CUDA_CHECK(cudaSetDevice(gpus[0].dev_id));
    CUDA_CHECK(cudaStreamSynchronize(gpus[0].stream));
    CUDA_CHECK(cudaMemcpy(h_field.data(), gpus[0].d_field_cur, h_field.size() * sizeof(float), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h_pres.data(), gpus[0].d_pressure, size_t(cells) * sizeof(float), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h_vort.data(), gpus[0].d_vorticity, size_t(cells) * sizeof(float), cudaMemcpyDeviceToHost));

    std::vector<EpochCellRow> rows;
    for (auto& g : gpus) g.download_cells(cfg, rows);

    char fname[64];
    std::snprintf(fname, sizeof(fname), "/epoch_%07llu.v3epoch", (unsigned long long)tick);
    write_v3_render_epoch(
        render_dir + fname, tick, cfg, rows,
        &h_field[PLANE_ENERGY * cells],
        &h_field[PLANE_BARRIER * cells],
        h_pres.data(),
        h_vort.data(),
        &h_field[PLANE_UX * cells],
        &h_field[PLANE_UY * cells],
        &h_field[(PLANE_MORPH0 + 0) * cells],
        &h_field[(PLANE_MORPH0 + 2) * cells],
        &h_field[(PLANE_MORPH0 + 4) * cells],
        &h_field[(PLANE_MORPH0 + 6) * cells]
    );
}

int main(int argc, char** argv) {
    try {
        std::string in_ckpt, out_ckpt, render_dir;
        uint64_t ticks = 1000, report_every = 100, render_every = 100;
        int device = 0;
        bool dual_gpu = false;
        bool trace = false;

        for (int i = 1; i < argc; ++i) {
            std::string a = argv[i];
            auto need_val = [&]() -> std::string {
                if (i + 1 >= argc) throw std::runtime_error("missing value for " + a);
                return argv[++i];
            };
            if (a == "--in-ckpt") in_ckpt = need_val();
            else if (a == "--out-ckpt") out_ckpt = need_val();
            else if (a == "--render-dir") render_dir = need_val();
            else if (a == "--ticks") ticks = std::stoull(need_val());
            else if (a == "--report-every") report_every = std::stoull(need_val());
            else if (a == "--render-every") render_every = std::stoull(need_val());
            else if (a == "--device") device = std::stoi(need_val());
            else if (a == "--dual-gpu") dual_gpu = true;
            else if (a == "--trace") trace = true;
            else throw std::runtime_error("unknown flag: " + a);
        }
        if (in_ckpt.empty()) throw std::runtime_error("required: --in-ckpt <path>");

        int dev_count = 0;
        CUDA_CHECK(cudaGetDeviceCount(&dev_count));
        if (dev_count <= 0) throw std::runtime_error("no CUDA devices available");
        if (dual_gpu && dev_count < 2) throw std::runtime_error("--dual-gpu requires >= 2 CUDA GPUs");

        if (trace) std::fprintf(stderr, "[trace] reading ckpt %s\n", in_ckpt.c_str());
        HostCheckpointV4 ck = read_checkpoint_v4(in_ckpt);
        if (trace) std::fprintf(stderr, "[trace] read ckpt ok: orgs=%zu grid=%ux%u H=%u\n", ck.orgs.size(), ck.cfg.gx, ck.cfg.gy, ck.cfg.hidden_width);
        const V3SimConfig& cfg = ck.cfg;
        if (!render_dir.empty()) mkdir_p(render_dir);

        int n_gpus = dual_gpu ? 2 : 1;
        std::vector<GpuReplica> gpus(n_gpus);
        int per_gpu_cap = (int(cfg.max_count) + n_gpus - 1) / n_gpus;

        if (dual_gpu) {
            int can01 = 0, can10 = 0;
            CUDA_CHECK(cudaDeviceCanAccessPeer(&can01, 0, 1));
            CUDA_CHECK(cudaDeviceCanAccessPeer(&can10, 1, 0));
            if (can01 && can10) {
                CUDA_CHECK(cudaSetDevice(0)); cudaDeviceEnablePeerAccess(1, 0);
                CUDA_CHECK(cudaSetDevice(1)); cudaDeviceEnablePeerAccess(0, 0);
            }
        }

        std::vector<std::vector<HostOrganism>> slices(n_gpus);
        for (size_t i = 0; i < ck.orgs.size(); ++i) slices[i % size_t(n_gpus)].push_back(std::move(ck.orgs[i]));
        ck.orgs.clear();
        for (int g = 0; g < n_gpus; ++g) {
            int dev = dual_gpu ? g : device;
            if (trace) std::fprintf(stderr, "[trace] alloc+upload gpu %d cap=%d n=%zu\n", dev, per_gpu_cap, slices[g].size());
            gpus[g].allocate(dev, per_gpu_cap, cfg);
            gpus[g].upload(ck.field, slices[g], ck.next_org_id + uint64_t(g));
            slices[g].clear();
            if (trace) std::fprintf(stderr, "[trace] upload gpu %d done\n", dev);
        }

        if (!render_dir.empty()) export_epoch_file(render_dir, ck.tick, cfg, gpus);

        uint64_t cur_tick = ck.tick;
        uint64_t rep_ev = std::max<uint64_t>(1, report_every);
        uint64_t ren_ev = std::max<uint64_t>(1, render_every);
        auto win_t0 = std::chrono::steady_clock::now();
        uint64_t win_ticks = 0, win_births = 0, win_deaths = 0, win_refused = 0;

        for (uint64_t step = 1; step <= ticks; ++step) {
            uint64_t next_tick = cur_tick + 1ull;
            bool do_report = (step % rep_ev == 0 || step == ticks);

            if (trace && step <= 3) std::fprintf(stderr, "[trace] step %llu p1a\n", (unsigned long long)step);
            for (int g = 0; g < n_gpus; ++g) gpus[g].launch_phase1a(cfg, cur_tick);
            if (dual_gpu) {
                p2p_sum_pair(gpus[0], gpus[1],
                             gpus[0].d_field_next + PLANE_DENSITY * gpus[0].cells,
                             gpus[1].d_field_next + PLANE_DENSITY * gpus[1].cells,
                             gpus[0].cells);
            }

            if (trace && step <= 3) std::fprintf(stderr, "[trace] step %llu p1b+2 (active=%d)\n", (unsigned long long)step, gpus[0].n_active_cur);
            for (int g = 0; g < n_gpus; ++g) gpus[g].launch_phase1b_and_2(cfg, cur_tick, next_tick);
            if (dual_gpu) {
                p2p_sum_pair(gpus[0], gpus[1], gpus[0].d_demand, gpus[1].d_demand, gpus[0].cells);
            }

            if (trace && step <= 3) std::fprintf(stderr, "[trace] step %llu p3+4\n", (unsigned long long)step);
            for (int g = 0; g < n_gpus; ++g) gpus[g].launch_phase3_and_4(cfg, cur_tick, uint64_t(n_gpus));
            if (dual_gpu) {
                // Single-shot 19-plane contiguous P2P all-reduce!
                p2p_sum_pair(gpus[0], gpus[1], gpus[0].d_dep_all, gpus[1].d_dep_all, DEP_PLANES * gpus[0].cells);
            }

            if (trace && step <= 3) std::fprintf(stderr, "[trace] step %llu p4c+5\n", (unsigned long long)step);
            for (int g = 0; g < n_gpus; ++g) gpus[g].launch_phase4c_and_5(cfg, cur_tick, do_report);
            cur_tick = next_tick;
            win_ticks += 1;

            if (do_report) {
                TickStatsDev st0 = gpus[0].download_stats();
                uint32_t live = st0.live_count;
                double org_e = st0.org_energy;
                double sig = st0.signaling_flow;
                double epi_s[8], epi_q[8];
                for (int k = 0; k < 8; ++k) { epi_s[k] = st0.epi_sum[k]; epi_q[k] = st0.epi_sq[k]; }
                uint32_t b_t = st0.births, d_t = st0.deaths;
                win_births += st0.births; win_deaths += st0.deaths; win_refused += st0.refused_births;
                if (dual_gpu) {
                    TickStatsDev st1 = gpus[1].download_stats();
                    live += st1.live_count;
                    org_e += st1.org_energy;
                    sig += st1.signaling_flow;
                    b_t += st1.births; d_t += st1.deaths;
                    win_births += st1.births; win_deaths += st1.deaths; win_refused += st1.refused_births;
                    for (int k = 0; k < 8; ++k) { epi_s[k] += st1.epi_sum[k]; epi_q[k] += st1.epi_sq[k]; }
                }
                double rms_vort = (st0.fluid_cells > 0) ? std::sqrt(st0.vort_sq_sum / double(st0.fluid_cells)) : 0.0;
                double epi_var = 0.0;
                if (live > 0) {
                    double inv_n = 1.0 / double(live);
                    for (int k = 0; k < 8; ++k) {
                        double mu = epi_s[k] * inv_n;
                        epi_var += std::max(0.0, epi_q[k] * inv_n - mu * mu);
                    }
                    epi_var /= 8.0;
                }
                auto now = std::chrono::steady_clock::now();
                double secs = std::max(1e-9, std::chrono::duration<double>(now - win_t0).count());
                double tps = double(win_ticks) / secs;
                double inv_wt = 1.0 / double(std::max<uint64_t>(1ull, win_ticks));

                std::cout << std::setprecision(10)
                          << "{\"schema\":\"frankenlife.v3.cuda.v1\""
                          << ",\"gpus\":" << n_gpus
                          << ",\"tick\":" << cur_tick
                          << ",\"population\":" << live
                          << ",\"births_window\":" << b_t
                          << ",\"deaths_window\":" << d_t
                          << ",\"refused_births\":" << win_refused
                          << ",\"ticks_per_second\":" << tps
                          << ",\"field_energy\":" << st0.field_energy
                          << ",\"organism_energy\":" << org_e
                          << ",\"signaling_flow\":" << (sig * inv_wt)
                          << ",\"rms_vorticity\":" << rms_vort
                          << ",\"total_morphogen_mass\":" << st0.morph_mass_sum
                          << ",\"epigenetic_variance\":" << epi_var
                          << "}\n" << std::flush;

                win_t0 = now;
                win_ticks = 0; win_births = 0; win_deaths = 0; win_refused = 0;
            }

            if (!render_dir.empty() && (step % ren_ev == 0 || step == ticks)) {
                export_epoch_file(render_dir, cur_tick, cfg, gpus);
            }
        }

        if (!out_ckpt.empty()) {
            CUDA_CHECK(cudaSetDevice(gpus[0].dev_id));
            CUDA_CHECK(cudaStreamSynchronize(gpus[0].stream));
            ck.field.resize(size_t(V3_PLANES) * gpus[0].cells);
            CUDA_CHECK(cudaMemcpy(ck.field.data(), gpus[0].d_field_cur,
                                  ck.field.size() * sizeof(float), cudaMemcpyDeviceToHost));
            ck.orgs.clear();
            uint64_t max_nid = ck.next_org_id;
            for (int g = 0; g < n_gpus; ++g) gpus[g].download_full_orgs(ck.orgs, max_nid);
            std::sort(ck.orgs.begin(), ck.orgs.end(),
                      [](const HostOrganism& a, const HostOrganism& b) { return a.id < b.id; });
            ck.tick = cur_tick;
            ck.next_org_id = max_nid;
            NeumaierSum fe, oe;
            for (int i = 0; i < gpus[0].cells; ++i) fe.add(double(ck.field[i]));
            for (const auto& o : ck.orgs) oe.add(o.energy);
            // Re-anchor CPU energy ledger to the exact restored GPU holdings with 0
            // CPU-audited ticks since GPU handoff so resuming on CPU opens with 0-ULP
            // parity and never fabricates unmeasured GPU flows (AGENTS.md Honesty Rule #3).
            ck.ledger = HostLedger{};
            ck.ledger.init_field = fe.value();
            ck.ledger.init_org = oe.value();
            ck.ledger.last_field = fe.value();
            ck.ledger.last_org = oe.value();
            ck.ledger.has_next_tick = 0;
            ck.ledger.next_tick = 0;
            ck.ledger.ticks = 0;
            write_checkpoint_v4(out_ckpt, ck);
        }
        return 0;
    } catch (const std::exception& ex) {
        std::cerr << "{\"schema\":\"frankenlife.error.v1\",\"kind\":\"cuda\",\"detail\":\""
                  << ex.what() << "\"}\n";
        return 2;
    }
}
