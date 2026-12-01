// FrankenLife Version 4 (`field-ecology-v4` Multicellular Biophysics)
// Native NVIDIA RTX 4090 (`sm_89`) CUDA Engine (`cuda/flife_cuda_v4.cu`).
//
// Runs 500K-1.5M+ live multicellular organisms at high tick rates with exact
// 1:1 biophysical parity against CPU `flife-engine::v4_world`, supporting
// `--device <gpu>` so dual RTX 4090 hosts can evolve two independent worlds
// simultaneously, plus `.v4epoch` (`FLV4EP06`) and Checkpoint v6 (`FLV4CK06`) I/O.

#include <cuda_runtime.h>
#include <thrust/device_ptr.h>
#include <thrust/execution_policy.h>
#include <thrust/scan.h>

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <iomanip>
#include <iostream>
#include <set>
#include <string>
#include <vector>

#include "v4_io.cuh"
#include "v4_kernels.cuh"

#define CUDA_CHECK(expr)                                                               \
    do {                                                                               \
        cudaError_t _err = (expr);                                                     \
        if (_err != cudaSuccess) {                                                     \
            std::fprintf(stderr, "CUDA error %s:%d: %s\n", __FILE__, __LINE__,         \
                         cudaGetErrorString(_err));                                    \
            std::exit(1);                                                              \
        }                                                                              \
    } while (0)

static void alloc_org_buf(V4OrgBuf& b, size_t cap) {
    CUDA_CHECK(cudaMalloc(&b.id,             cap * sizeof(uint64_t)));
    CUDA_CHECK(cudaMalloc(&b.lineage,        cap * sizeof(uint64_t)));
    CUDA_CHECK(cudaMalloc(&b.age_ticks,      cap * sizeof(uint64_t)));
    CUDA_CHECK(cudaMalloc(&b.cooldown_until, cap * sizeof(uint64_t)));
    CUDA_CHECK(cudaMalloc(&b.genome_slot,    cap * sizeof(uint32_t)));
    CUDA_CHECK(cudaMalloc(&b.px,             cap * sizeof(double)));
    CUDA_CHECK(cudaMalloc(&b.py,             cap * sizeof(double)));
    CUDA_CHECK(cudaMalloc(&b.vx,             cap * sizeof(double)));
    CUDA_CHECK(cudaMalloc(&b.vy,             cap * sizeof(double)));
    CUDA_CHECK(cudaMalloc(&b.heading,        cap * sizeof(double)));
    CUDA_CHECK(cudaMalloc(&b.energy,         cap * sizeof(double)));
    CUDA_CHECK(cudaMalloc(&b.prev_energy,    cap * sizeof(double)));
    CUDA_CHECK(cudaMalloc(&b.rec,            cap * sizeof(float4)));
    CUDA_CHECK(cudaMalloc(&b.c_eff,          cap * sizeof(float4)));
    CUDA_CHECK(cudaMalloc(&b.c_base,         cap * sizeof(float4)));
    CUDA_CHECK(cudaMalloc(&b.epi_kick,       cap * sizeof(float4)));
    CUDA_CHECK(cudaMalloc(&b.traits,         cap * sizeof(float4)));
    CUDA_CHECK(cudaMalloc(&b.eff0,           cap * sizeof(float4)));
    CUDA_CHECK(cudaMalloc(&b.eff1,           cap * sizeof(float4)));
}

static void free_org_buf(V4OrgBuf& b) {
    cudaFree(b.id); cudaFree(b.lineage); cudaFree(b.age_ticks); cudaFree(b.cooldown_until);
    cudaFree(b.genome_slot); cudaFree(b.px); cudaFree(b.py); cudaFree(b.vx); cudaFree(b.vy);
    cudaFree(b.heading); cudaFree(b.energy); cudaFree(b.prev_energy);
    cudaFree(b.rec); cudaFree(b.c_eff); cudaFree(b.c_base); cudaFree(b.epi_kick);
    cudaFree(b.traits); cudaFree(b.eff0); cudaFree(b.eff1);
}

static void alloc_pass1_buf(V4Pass1Buf& p, size_t cap) {
    CUDA_CHECK(cudaMalloc(&p.f_mech,         cap * sizeof(float2)));
    CUDA_CHECK(cudaMalloc(&p.torque_passive, cap * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&p.gap_demand,     cap * sizeof(double)));
    CUDA_CHECK(cudaMalloc(&p.gap_scale,      cap * sizeof(double)));
    CUDA_CHECK(cudaMalloc(&p.prey_demand,    cap * sizeof(double)));
    CUDA_CHECK(cudaMalloc(&p.prey_scale,     cap * sizeof(double)));
    CUDA_CHECK(cudaMalloc(&p.dens_quad,      cap * sizeof(float4)));
    CUDA_CHECK(cudaMalloc(&p.kin_quad,       cap * sizeof(float4)));
    CUDA_CHECK(cudaMalloc(&p.nonkin,         cap * sizeof(float2)));
    CUDA_CHECK(cudaMalloc(&p.h_nbr_sum,      cap * sizeof(float4)));
    CUDA_CHECK(cudaMalloc(&p.nbr_stats,      cap * sizeof(float2)));
    CUDA_CHECK(cudaMalloc(&p.contact_count,  cap * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&p.org_u_req,      cap * sizeof(double)));
    CUDA_CHECK(cudaMalloc(&p.org_cell,       cap * sizeof(int)));
}

static void free_pass1_buf(V4Pass1Buf& p) {
    cudaFree(p.f_mech); cudaFree(p.torque_passive);
    cudaFree(p.gap_demand); cudaFree(p.gap_scale);
    cudaFree(p.prey_demand); cudaFree(p.prey_scale);
    cudaFree(p.dens_quad); cudaFree(p.kin_quad); cudaFree(p.nonkin);
    cudaFree(p.h_nbr_sum); cudaFree(p.nbr_stats); cudaFree(p.contact_count);
    cudaFree(p.org_u_req); cudaFree(p.org_cell);
}

static void run_plane_diffusion(
    cudaStream_t stream, int gx, int gy,
    float* plane_ptr, float* scratch_ptr, const float* barrier_ptr,
    double diff, double decay, double dt_s, double dx, double dy, bool clamp_nonneg
) {
    int n = gx * gy;
    int blocks = (n + 255) / 256;
    double inv_dx2 = 1.0 / (dx * dx);
    double inv_dy2 = 1.0 / (dy * dy);
    int substeps = 1;
    if (diff > 0.0 && dt_s > 0.0) {
        double r_tot = diff * dt_s * (inv_dx2 + inv_dy2);
        if (r_tot > 0.42) substeps = std::min(64, std::max(1, int(std::ceil(r_tot / 0.42))));
    }
    double dt_sub = dt_s / double(substeps);
    float rx = float(diff * dt_sub * inv_dx2);
    float ry = float(diff * dt_sub * inv_dy2);
    float keep_final = float(std::exp(-decay * dt_s));

    for (int s = 0; s < substeps; ++s) {
        float ks = (s + 1 == substeps) ? keep_final : 1.0f;
        k_diffuse_plane_step<<<blocks, 256, 0, stream>>>(
            gx, gy, plane_ptr, barrier_ptr, scratch_ptr, rx, ry, ks, clamp_nonneg ? 1 : 0
        );
        CUDA_CHECK(cudaMemcpyAsync(plane_ptr, scratch_ptr, size_t(n) * sizeof(float),
                                   cudaMemcpyDeviceToDevice, stream));
    }
}

struct CudaV4Engine {
    int device_id = 0;
    cudaStream_t stream = nullptr;
    V4SimConfig cfg;
    std::string config_toml;
    uint64_t tick = 0;
    int live_count = 0;
    int max_cap = 0;
    int n_cells = 0;
    int open_cells = 0;
    int bx = 3, by = 3, n_bins = 9;
    double inv_bw = 1.0, inv_bh = 1.0;

    V4OrgBuf cur{}, nxt{};
    V4Pass1Buf p1{};
    uint16_t* d_weights_slab = nullptr;
    int* d_free_slots = nullptr;
    int* d_free_top = nullptr;
    int* d_dead_slots = nullptr;
    int* d_dead_count = nullptr;
    int* d_next_count = nullptr;
    unsigned long long* d_next_org_id = nullptr;

    int* d_bin_counts = nullptr;
    int* d_bin_offsets = nullptr;
    int* d_bin_cursor = nullptr;
    int* d_bin_sorted = nullptr;

    float* d_field_cur = nullptr;
    float* d_field_next = nullptr;
    float* d_plane_scratch = nullptr;
    double* d_cell_demand = nullptr;
    double* d_cell_grant_ratio = nullptr;
    float4* d_cell_z_dir = nullptr;
    float* d_cell_density = nullptr;

    int n_blooms = 0;
    V4BloomDev* d_blooms = nullptr;
    double* d_bloom_wsums = nullptr;

    V4WindowStats* d_stats = nullptr;
    double* d_field_e_sum = nullptr;

    void init_from_checkpoint(const V4HostCheckpoint& ck, int dev) {
        device_id = dev;
        CUDA_CHECK(cudaSetDevice(device_id));
        CUDA_CHECK(cudaStreamCreate(&stream));

        cfg = ck.cfg;
        config_toml = ck.config_toml;
        tick = ck.tick;
        live_count = int(ck.orgs.size());
        max_cap = std::max<int>(live_count, int(cfg.max_pop));
        cfg.max_pop = uint32_t(max_cap);
        n_cells = cfg.gx * cfg.gy;

        double r_adh = std::max(0.25, cfg.adhesion_range_diameters * 2.0 * cfg.cell_radius);
        bx = std::max(3, int(std::floor(cfg.world_w / r_adh)));
        by = std::max(3, int(std::floor(cfg.world_h / r_adh)));
        n_bins = bx * by;
        inv_bw = double(bx) / cfg.world_w;
        inv_bh = double(by) / cfg.world_h;

        alloc_org_buf(cur, size_t(max_cap));
        alloc_org_buf(nxt, size_t(max_cap));
        alloc_pass1_buf(p1, size_t(max_cap));

        CUDA_CHECK(cudaMalloc(&d_weights_slab, size_t(max_cap) * size_t(cfg.params_per_org) * sizeof(uint16_t)));
        CUDA_CHECK(cudaMalloc(&d_free_slots,   size_t(max_cap) * sizeof(int)));
        CUDA_CHECK(cudaMalloc(&d_free_top,     sizeof(int)));
        CUDA_CHECK(cudaMalloc(&d_dead_slots,   size_t(max_cap) * sizeof(int)));
        CUDA_CHECK(cudaMalloc(&d_dead_count,   sizeof(int)));
        CUDA_CHECK(cudaMalloc(&d_next_count,   sizeof(int)));
        CUDA_CHECK(cudaMalloc(&d_next_org_id,  sizeof(unsigned long long)));

        CUDA_CHECK(cudaMalloc(&d_bin_counts,  size_t(n_bins) * sizeof(int)));
        CUDA_CHECK(cudaMalloc(&d_bin_offsets, size_t(n_bins + 1) * sizeof(int)));
        CUDA_CHECK(cudaMalloc(&d_bin_cursor,  size_t(n_bins) * sizeof(int)));
        CUDA_CHECK(cudaMalloc(&d_bin_sorted,  size_t(max_cap) * sizeof(int)));

        size_t field_bytes = size_t(V4_PLANES) * size_t(n_cells) * sizeof(float);
        CUDA_CHECK(cudaMalloc(&d_field_cur,        field_bytes));
        CUDA_CHECK(cudaMalloc(&d_field_next,       field_bytes));
        CUDA_CHECK(cudaMalloc(&d_plane_scratch,    size_t(n_cells) * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_cell_demand,      size_t(n_cells) * sizeof(double)));
        CUDA_CHECK(cudaMalloc(&d_cell_grant_ratio, size_t(n_cells) * sizeof(double)));
        CUDA_CHECK(cudaMalloc(&d_cell_z_dir,       size_t(n_cells) * sizeof(float4)));
        CUDA_CHECK(cudaMalloc(&d_cell_density,     size_t(n_cells) * sizeof(float)));

        CUDA_CHECK(cudaMalloc(&d_stats,       sizeof(V4WindowStats)));
        CUDA_CHECK(cudaMalloc(&d_field_e_sum, sizeof(double)));
        CUDA_CHECK(cudaMemset(d_stats, 0, sizeof(V4WindowStats)));

        // Upload field & count open cells
        CUDA_CHECK(cudaMemcpy(d_field_cur, ck.field_planes.data(), field_bytes, cudaMemcpyHostToDevice));
        open_cells = 0;
        const float* bp = ck.field_planes.data() + size_t(PLANE_BARRIER) * size_t(n_cells);
        for (int c = 0; c < n_cells; ++c) if (bp[c] < 0.5f) ++open_cells;

        // Upload blooms
        auto blooms = build_host_blooms(cfg);
        n_blooms = int(blooms.size());
        if (n_blooms > 0) {
            CUDA_CHECK(cudaMalloc(&d_blooms,      size_t(n_blooms) * sizeof(V4BloomDev)));
            CUDA_CHECK(cudaMalloc(&d_bloom_wsums, size_t(n_blooms) * sizeof(double)));
            CUDA_CHECK(cudaMemcpy(d_blooms, blooms.data(), size_t(n_blooms) * sizeof(V4BloomDev), cudaMemcpyHostToDevice));
        }

        // Upload organisms SoA + weights slab + initialize free genome stack
        std::vector<uint64_t> h_id(live_count), h_lin(live_count), h_age(live_count), h_cd(live_count);
        std::vector<uint32_t> h_gs(live_count);
        std::vector<double> h_px(live_count), h_py(live_count), h_vx(live_count), h_vy(live_count);
        std::vector<double> h_hd(live_count), h_e(live_count), h_pe(live_count);
        std::vector<float4> h_rec(live_count), h_ce(live_count), h_cb(live_count), h_ek(live_count);
        std::vector<float4> h_tr(live_count), h_e0(live_count), h_e1(live_count);
        std::vector<uint16_t> h_w(size_t(live_count) * size_t(cfg.params_per_org));

        for (int i = 0; i < live_count; ++i) {
            const auto& o = ck.orgs[i];
            h_id[i] = o.id; h_lin[i] = o.lineage; h_age[i] = o.age_ticks; h_cd[i] = o.cooldown_until;
            h_gs[i] = uint32_t(i);
            h_px[i] = o.px; h_py[i] = o.py; h_vx[i] = o.vx; h_vy[i] = o.vy;
            h_hd[i] = o.heading; h_e[i] = o.energy; h_pe[i] = o.prev_energy;
            h_rec[i] = make_float4(o.rec[0], o.rec[1], o.rec[2], o.rec[3]);
            h_ce[i]  = make_float4(o.c_eff[0], o.c_eff[1], o.c_eff[2], o.c_eff[3]);
            h_cb[i]  = make_float4(o.c_base[0], o.c_base[1], o.c_base[2], o.c_base[3]);
            h_ek[i]  = make_float4(o.epi_kick[0], o.epi_kick[1], o.epi_kick[2], o.epi_kick[3]);
            h_tr[i]  = make_float4(o.traits[0], o.traits[1], o.traits[2], o.traits[3]);
            h_e0[i]  = make_float4(o.eff[0], o.eff[1], o.eff[2], o.eff[3]);
            h_e1[i]  = make_float4(o.eff[4], o.eff[5], o.eff[6], o.eff[7]);
            std::memcpy(h_w.data() + size_t(i) * size_t(cfg.params_per_org),
                        o.weights_f16.data(), size_t(cfg.params_per_org) * sizeof(uint16_t));
        }

        if (live_count > 0) {
            CUDA_CHECK(cudaMemcpy(cur.id,             h_id.data(),  live_count * sizeof(uint64_t), cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(cur.lineage,        h_lin.data(), live_count * sizeof(uint64_t), cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(cur.age_ticks,      h_age.data(), live_count * sizeof(uint64_t), cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(cur.cooldown_until, h_cd.data(),  live_count * sizeof(uint64_t), cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(cur.genome_slot,    h_gs.data(),  live_count * sizeof(uint32_t), cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(cur.px,             h_px.data(),  live_count * sizeof(double),   cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(cur.py,             h_py.data(),  live_count * sizeof(double),   cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(cur.vx,             h_vx.data(),  live_count * sizeof(double),   cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(cur.vy,             h_vy.data(),  live_count * sizeof(double),   cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(cur.heading,        h_hd.data(),  live_count * sizeof(double),   cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(cur.energy,         h_e.data(),   live_count * sizeof(double),   cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(cur.prev_energy,    h_pe.data(),  live_count * sizeof(double),   cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(cur.rec,            h_rec.data(), live_count * sizeof(float4),   cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(cur.c_eff,          h_ce.data(),  live_count * sizeof(float4),   cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(cur.c_base,         h_cb.data(),  live_count * sizeof(float4),   cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(cur.epi_kick,       h_ek.data(),  live_count * sizeof(float4),   cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(cur.traits,         h_tr.data(),  live_count * sizeof(float4),   cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(cur.eff0,           h_e0.data(),  live_count * sizeof(float4),   cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(cur.eff1,           h_e1.data(),  live_count * sizeof(float4),   cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(d_weights_slab,     h_w.data(),   h_w.size() * sizeof(uint16_t), cudaMemcpyHostToDevice));
        }

        int n_free = max_cap - live_count;
        std::vector<int> h_free(n_free);
        for (int k = 0; k < n_free; ++k) h_free[k] = live_count + k;
        if (n_free > 0) {
            CUDA_CHECK(cudaMemcpy(d_free_slots, h_free.data(), size_t(n_free) * sizeof(int), cudaMemcpyHostToDevice));
        }
        CUDA_CHECK(cudaMemcpy(d_free_top, &n_free, sizeof(int), cudaMemcpyHostToDevice));
        unsigned long long nid = (unsigned long long)(ck.next_org_id);
        CUDA_CHECK(cudaMemcpy(d_next_org_id, &nid, sizeof(unsigned long long), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaStreamSynchronize(stream));
    }

    void step_one() {
        CUDA_CHECK(cudaMemsetAsync(d_cell_demand,  0, size_t(n_cells) * sizeof(double), stream));
        CUDA_CHECK(cudaMemsetAsync(d_cell_density, 0, size_t(n_cells) * sizeof(float),  stream));
        CUDA_CHECK(cudaMemsetAsync(d_next_count,   0, sizeof(int), stream));
        CUDA_CHECK(cudaMemsetAsync(d_dead_count,   0, sizeof(int), stream));

        int org_blocks = (live_count + 255) / 256;
        int cell_blocks = (n_cells + 255) / 256;

        if (live_count > 0) {
            // Phase 1: Uniform spatial hash
            CUDA_CHECK(cudaMemsetAsync(d_bin_counts, 0, size_t(n_bins) * sizeof(int), stream));
            k_bin_count<<<org_blocks, 256, 0, stream>>>(
                live_count, cur.px, cur.py, bx, by, inv_bw, inv_bh, d_bin_counts
            );
            auto cnt_ptr = thrust::device_pointer_cast(d_bin_counts);
            auto off_ptr = thrust::device_pointer_cast(d_bin_offsets);
            thrust::exclusive_scan(thrust::cuda::par.on(stream), cnt_ptr, cnt_ptr + n_bins, off_ptr);
            CUDA_CHECK(cudaMemcpyAsync(d_bin_offsets + n_bins, &live_count, sizeof(int), cudaMemcpyHostToDevice, stream));
            CUDA_CHECK(cudaMemcpyAsync(d_bin_cursor, d_bin_offsets, size_t(n_bins) * sizeof(int), cudaMemcpyDeviceToDevice, stream));
            k_bin_scatter<<<org_blocks, 256, 0, stream>>>(
                live_count, cur.px, cur.py, bx, by, inv_bw, inv_bh, d_bin_cursor, d_bin_sorted
            );

            // Phase 2: Fused pairwise biophysics + sensors + uptake demand
            k_pass1_biophysics<<<org_blocks, 256, 0, stream>>>(
                live_count, cfg, bx, by, inv_bw, inv_bh, d_bin_offsets, d_bin_sorted,
                cur, d_field_cur, p1, d_cell_demand, d_cell_density
            );
        }

        // Phase 3: Field uptake debit (copies cur -> next first)
        k_uptake_debit<<<cell_blocks, 256, 0, stream>>>(
            n_cells, d_field_cur, d_field_next, d_cell_demand, d_cell_grant_ratio, d_cell_z_dir
        );

        // Phase 4: Pass 2 gather + F16 brain + settlement + mitosis + recycling
        if (live_count > 0) {
            k_pass2_neural_settle<<<org_blocks, 256, 0, stream>>>(
                live_count, tick, cfg, bx, by, inv_bw, inv_bh, d_bin_offsets, d_bin_sorted,
                cur, nxt, p1, d_field_cur, d_field_next, d_cell_grant_ratio, d_cell_z_dir,
                d_weights_slab, d_free_slots, d_free_top, d_dead_slots, d_dead_count,
                d_next_count, d_next_org_id, d_stats
            );
            k_reclaim_dead_slots<<<org_blocks, 256, 0, stream>>>(
                d_dead_slots, d_dead_count, d_free_slots, d_free_top, max_cap
            );
        }

        // Phase 5: Conserved 5-plane diffusion+decay, 2-plane morphogen diffusion+decay, drifting blooms
        double cw = cfg.world_w / double(cfg.gx);
        double ch = cfg.world_h / double(cfg.gy);
        const float* barrier_ptr = d_field_next + size_t(PLANE_BARRIER) * size_t(n_cells);
        for (int p = 0; p < 1 + V4_MOMENTS; ++p) {
            run_plane_diffusion(
                stream, cfg.gx, cfg.gy,
                d_field_next + size_t(p) * size_t(n_cells), d_plane_scratch, barrier_ptr,
                cfg.conserved_diffusion, cfg.conserved_decay, cfg.dt, cw, ch, p == PLANE_ENERGY
            );
        }
        k_field_cone_guard<<<cell_blocks, 256, 0, stream>>>(n_cells, d_field_next);

        if (cfg.morph_enabled) {
            run_plane_diffusion(
                stream, cfg.gx, cfg.gy,
                d_field_next + size_t(PLANE_MORPH0 + 0) * size_t(n_cells), d_plane_scratch, barrier_ptr,
                cfg.morph_diff_fast, cfg.morph_decay_fast, cfg.dt, cw, ch, true
            );
            run_plane_diffusion(
                stream, cfg.gx, cfg.gy,
                d_field_next + size_t(PLANE_MORPH0 + 1) * size_t(n_cells), d_plane_scratch, barrier_ptr,
                cfg.morph_diff_slow, cfg.morph_decay_slow, cfg.dt, cw, ch, true
            );
        }

        if (cfg.ambient_enabled && cfg.ambient_power_area > 0.0 && open_cells > 0) {
            if (n_blooms > 0) {
                k_bloom_weight_sums<<<n_blooms, 256, 0, stream>>>(
                    n_blooms, tick, cfg, d_blooms, barrier_ptr, d_cell_density, d_bloom_wsums
                );
            }
            k_bloom_inject<<<cell_blocks, 256, 0, stream>>>(
                n_blooms, open_cells, tick, cfg, d_blooms, d_bloom_wsums, d_cell_density, d_field_next
            );
            k_field_cone_guard<<<cell_blocks, 256, 0, stream>>>(n_cells, d_field_next);
        }

        // Swap ping-pong buffers & sync live_count
        std::swap(cur, nxt);
        std::swap(d_field_cur, d_field_next);
        int next_n = 0;
        CUDA_CHECK(cudaMemcpyAsync(&next_n, d_next_count, sizeof(int), cudaMemcpyDeviceToHost, stream));
        CUDA_CHECK(cudaStreamSynchronize(stream));
        live_count = next_n;
        tick += 1;
    }

    V4WindowStats sample_and_reset_window_stats(double& field_e_out) {
        CUDA_CHECK(cudaMemsetAsync(d_field_e_sum, 0, sizeof(double), stream));
        int cb = std::min(256, (n_cells + 255) / 256);
        k_reduce_field_energy<<<cb, 256, 0, stream>>>(n_cells, d_field_cur, d_field_e_sum);
        if (live_count > 0) {
            int ob = (live_count + 255) / 256;
            k_reduce_org_telemetry<<<ob, 256, 0, stream>>>(live_count, cur, d_stats);
        }
        V4WindowStats st{};
        CUDA_CHECK(cudaMemcpyAsync(&st, d_stats, sizeof(V4WindowStats), cudaMemcpyDeviceToHost, stream));
        CUDA_CHECK(cudaMemcpyAsync(&field_e_out, d_field_e_sum, sizeof(double), cudaMemcpyDeviceToHost, stream));
        CUDA_CHECK(cudaMemsetAsync(d_stats, 0, sizeof(V4WindowStats), stream));
        CUDA_CHECK(cudaStreamSynchronize(stream));
        return st;
    }

    void export_epoch(const std::string& path, int color_mode_override) {
        int cm = (color_mode_override >= 0) ? color_mode_override : cfg.color_mode;
        std::vector<float> h_field(size_t(V4_PLANES) * size_t(n_cells));
        CUDA_CHECK(cudaMemcpy(h_field.data(), d_field_cur, h_field.size() * sizeof(float), cudaMemcpyDeviceToHost));

        std::vector<V4EpochRow> rows;
        rows.resize(size_t(live_count));
        if (live_count > 0) {
            std::vector<uint64_t> h_id(live_count), h_lin(live_count);
            std::vector<double> h_px(live_count), h_py(live_count), h_hd(live_count), h_e(live_count);
            std::vector<float4> h_ce(live_count), h_cb(live_count), h_rec(live_count), h_e0(live_count), h_e1(live_count);
            CUDA_CHECK(cudaMemcpy(h_id.data(),  cur.id,      live_count * sizeof(uint64_t), cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(h_lin.data(), cur.lineage, live_count * sizeof(uint64_t), cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(h_px.data(),  cur.px,      live_count * sizeof(double),   cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(h_py.data(),  cur.py,      live_count * sizeof(double),   cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(h_hd.data(),  cur.heading, live_count * sizeof(double),   cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(h_e.data(),   cur.energy,  live_count * sizeof(double),   cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(h_ce.data(),  cur.c_eff,   live_count * sizeof(float4),   cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(h_cb.data(),  cur.c_base,  live_count * sizeof(float4),   cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(h_rec.data(), cur.rec,     live_count * sizeof(float4),   cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(h_e0.data(),  cur.eff0,    live_count * sizeof(float4),   cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(h_e1.data(),  cur.eff1,    live_count * sizeof(float4),   cudaMemcpyDeviceToHost));
            double es = std::max(1e-6, cfg.internal_energy_scale);
            for (int i = 0; i < live_count; ++i) {
                V4EpochRow& r = rows[i];
                r.id = h_id[i];
                r.x = float(h_px[i]);
                r.y = float(h_py[i]);
                r.heading = float(h_hd[i]);
                r.energy_norm = float(std::min(1.0, std::max(0.0, h_e[i] / (h_e[i] + es))));
                r.h0 = h_rec[i].x;
                r.lineage_slot = uint16_t(h_lin[i] % 65535ULL);
                float ce[4] = { h_ce[i].x, h_ce[i].y, h_ce[i].z, h_ce[i].w };
                float cb[4] = { h_cb[i].x, h_cb[i].y, h_cb[i].z, h_cb[i].w };
                v4_color_rgb(ce, cb, h_e0[i].w, h_e1[i].x, r.energy_norm, r.lineage_slot, cm, r.rgb);
            }
        }
        write_v4_epoch_file(path, tick, cfg, rows, h_field.data());
    }

    V4HostCheckpoint download_checkpoint() {
        V4HostCheckpoint ck{};
        ck.seed = cfg.seed;
        ck.tick = tick;
        unsigned long long nid = 1;
        CUDA_CHECK(cudaMemcpy(&nid, d_next_org_id, sizeof(unsigned long long), cudaMemcpyDeviceToHost));
        ck.next_org_id = uint64_t(nid);
        ck.hidden_width = uint32_t(cfg.hidden_width);
        ck.params_per_org = uint32_t(cfg.params_per_org);
        ck.gw = uint32_t(cfg.gx);
        ck.gh = uint32_t(cfg.gy);
        ck.config_toml = config_toml;
        ck.cfg = cfg;
        ck.field_planes.resize(size_t(V4_PLANES) * size_t(n_cells));
        CUDA_CHECK(cudaMemcpy(ck.field_planes.data(), d_field_cur,
                              ck.field_planes.size() * sizeof(float), cudaMemcpyDeviceToHost));

        ck.orgs.resize(size_t(live_count));
        if (live_count > 0) {
            std::vector<uint64_t> h_id(live_count), h_lin(live_count), h_age(live_count), h_cd(live_count);
            std::vector<uint32_t> h_gs(live_count);
            std::vector<double> h_px(live_count), h_py(live_count), h_vx(live_count), h_vy(live_count);
            std::vector<double> h_hd(live_count), h_e(live_count), h_pe(live_count);
            std::vector<float4> h_rec(live_count), h_ce(live_count), h_cb(live_count), h_ek(live_count);
            std::vector<float4> h_tr(live_count), h_e0(live_count), h_e1(live_count);
            std::vector<uint16_t> h_slab(size_t(max_cap) * size_t(cfg.params_per_org));

            CUDA_CHECK(cudaMemcpy(h_id.data(),   cur.id,             live_count * sizeof(uint64_t), cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(h_lin.data(),  cur.lineage,        live_count * sizeof(uint64_t), cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(h_age.data(),  cur.age_ticks,      live_count * sizeof(uint64_t), cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(h_cd.data(),   cur.cooldown_until, live_count * sizeof(uint64_t), cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(h_gs.data(),   cur.genome_slot,    live_count * sizeof(uint32_t), cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(h_px.data(),   cur.px,             live_count * sizeof(double),   cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(h_py.data(),   cur.py,             live_count * sizeof(double),   cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(h_vx.data(),   cur.vx,             live_count * sizeof(double),   cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(h_vy.data(),   cur.vy,             live_count * sizeof(double),   cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(h_hd.data(),   cur.heading,        live_count * sizeof(double),   cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(h_e.data(),    cur.energy,         live_count * sizeof(double),   cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(h_pe.data(),   cur.prev_energy,    live_count * sizeof(double),   cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(h_rec.data(),  cur.rec,            live_count * sizeof(float4),   cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(h_ce.data(),   cur.c_eff,          live_count * sizeof(float4),   cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(h_cb.data(),   cur.c_base,         live_count * sizeof(float4),   cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(h_ek.data(),   cur.epi_kick,       live_count * sizeof(float4),   cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(h_tr.data(),   cur.traits,         live_count * sizeof(float4),   cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(h_e0.data(),   cur.eff0,           live_count * sizeof(float4),   cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(h_e1.data(),   cur.eff1,           live_count * sizeof(float4),   cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(h_slab.data(), d_weights_slab,     h_slab.size() * sizeof(uint16_t), cudaMemcpyDeviceToHost));

            for (int i = 0; i < live_count; ++i) {
                V4HostOrganism& o = ck.orgs[i];
                o.id = h_id[i]; o.lineage = h_lin[i]; o.age_ticks = h_age[i]; o.cooldown_until = h_cd[i];
                o.px = h_px[i]; o.py = h_py[i]; o.vx = h_vx[i]; o.vy = h_vy[i];
                o.heading = h_hd[i]; o.energy = h_e[i]; o.prev_energy = h_pe[i];
                o.rec[0] = h_rec[i].x; o.rec[1] = h_rec[i].y; o.rec[2] = h_rec[i].z; o.rec[3] = h_rec[i].w;
                o.c_eff[0] = h_ce[i].x; o.c_eff[1] = h_ce[i].y; o.c_eff[2] = h_ce[i].z; o.c_eff[3] = h_ce[i].w;
                o.c_base[0] = h_cb[i].x; o.c_base[1] = h_cb[i].y; o.c_base[2] = h_cb[i].z; o.c_base[3] = h_cb[i].w;
                o.epi_kick[0] = h_ek[i].x; o.epi_kick[1] = h_ek[i].y; o.epi_kick[2] = h_ek[i].z; o.epi_kick[3] = h_ek[i].w;
                o.traits[0] = h_tr[i].x; o.traits[1] = h_tr[i].y; o.traits[2] = h_tr[i].z; o.traits[3] = h_tr[i].w;
                o.eff[0] = h_e0[i].x; o.eff[1] = h_e0[i].y; o.eff[2] = h_e0[i].z; o.eff[3] = h_e0[i].w;
                o.eff[4] = h_e1[i].x; o.eff[5] = h_e1[i].y; o.eff[6] = h_e1[i].z; o.eff[7] = h_e1[i].w;
                o.weights_f16.resize(size_t(cfg.params_per_org));
                std::memcpy(o.weights_f16.data(),
                            h_slab.data() + size_t(h_gs[i]) * size_t(cfg.params_per_org),
                            size_t(cfg.params_per_org) * sizeof(uint16_t));
            }
            std::sort(ck.orgs.begin(), ck.orgs.end(), [](const V4HostOrganism& a, const V4HostOrganism& b) {
                return a.id < b.id;
            });
        }
        return ck;
    }

    void destroy() {
        free_org_buf(cur); free_org_buf(nxt); free_pass1_buf(p1);
        cudaFree(d_weights_slab); cudaFree(d_free_slots); cudaFree(d_free_top);
        cudaFree(d_dead_slots); cudaFree(d_dead_count); cudaFree(d_next_count); cudaFree(d_next_org_id);
        cudaFree(d_bin_counts); cudaFree(d_bin_offsets); cudaFree(d_bin_cursor); cudaFree(d_bin_sorted);
        cudaFree(d_field_cur); cudaFree(d_field_next); cudaFree(d_plane_scratch);
        cudaFree(d_cell_demand); cudaFree(d_cell_grant_ratio); cudaFree(d_cell_z_dir); cudaFree(d_cell_density);
        if (d_blooms) cudaFree(d_blooms);
        if (d_bloom_wsums) cudaFree(d_bloom_wsums);
        cudaFree(d_stats); cudaFree(d_field_e_sum);
        if (stream) cudaStreamDestroy(stream);
    }
};

int main(int argc, char** argv) {
    std::string in_ckpt, out_ckpt, epoch_dir;
    uint64_t ticks = 1000, every = 100, epoch_every = 0;
    int device = 0, color_mode = -1;

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        auto next_arg = [&]() -> std::string {
            if (i + 1 >= argc) { std::cerr << "missing value for " << a << "\n"; std::exit(2); }
            return argv[++i];
        };
        if (a == "--in-ckpt")          in_ckpt = next_arg();
        else if (a == "--out-ckpt")    out_ckpt = next_arg();
        else if (a == "--ticks")       ticks = std::stoull(next_arg());
        else if (a == "--every")       every = std::stoull(next_arg());
        else if (a == "--epoch-dir")   epoch_dir = next_arg();
        else if (a == "--epoch-every") epoch_every = std::stoull(next_arg());
        else if (a == "--device")      device = std::stoi(next_arg());
        else if (a == "--color-mode") {
            std::string cm = next_arg();
            if (cm == "expressed") color_mode = 0;
            else if (cm == "genome") color_mode = 1;
            else if (cm == "lineage") color_mode = 2;
            else if (cm == "trophic") color_mode = 3;
            else {
                std::cerr << "unknown --color-mode `" << cm << "` (expected expressed|genome|lineage|trophic)\n";
                return 2;
            }
        } else {
            std::cerr << "unknown argument `" << a << "`\n";
            return 2;
        }
    }
    if (in_ckpt.empty()) {
        std::cerr << "Usage: flife_cuda_v4 --in-ckpt <ckpt.v6> --ticks <N> [--every <K>] [--out-ckpt <out.v6>] [--epoch-dir <dir> --epoch-every <M>] [--device <id>]\n";
        return 2;
    }

    V4HostCheckpoint ck = read_checkpoint_v6(in_ckpt);
    CudaV4Engine eng;
    eng.init_from_checkpoint(ck, device);

    if (!epoch_dir.empty()) {
        std::filesystem::create_directories(epoch_dir);
    }
    if (!epoch_dir.empty() && epoch_every > 0) {
        char buf[64];
        std::snprintf(buf, sizeof(buf), "epoch_%07llu.v4epoch", (unsigned long long)eng.tick);
        eng.export_epoch(epoch_dir + "/" + buf, color_mode);
    }

    auto win_t0 = std::chrono::steady_clock::now();
    uint64_t win_ticks = 0;

    for (uint64_t s = 1; s <= ticks; ++s) {
        eng.step_one();
        win_ticks += 1;

        if (!epoch_dir.empty() && epoch_every > 0 && (s % epoch_every == 0 || s == ticks)) {
            char buf[64];
            std::snprintf(buf, sizeof(buf), "epoch_%07llu.v4epoch", (unsigned long long)eng.tick);
            eng.export_epoch(epoch_dir + "/" + buf, color_mode);
        }

        if ((every > 0 && s % every == 0) || s == ticks) {
            double fe = 0.0;
            V4WindowStats st = eng.sample_and_reset_window_stats(fe);
            auto now = std::chrono::steady_clock::now();
            double secs = std::max(1e-9, std::chrono::duration<double>(now - win_t0).count());
            double tps = double(win_ticks) / secs;
            double inv_wt = 1.0 / double(std::max<uint64_t>(1ULL, win_ticks));
            double inv_n = (eng.live_count > 0) ? (1.0 / double(eng.live_count)) : 0.0;

            std::cout << std::setprecision(10)
                      << "{\"schema\":\"frankenlife.v4.cuda.v1\""
                      << ",\"device\":" << device
                      << ",\"tick\":" << eng.tick
                      << ",\"population\":" << eng.live_count
                      << ",\"births_window\":" << st.births
                      << ",\"deaths_window\":" << st.deaths
                      << ",\"refused_births\":" << st.refused_births
                      << ",\"ticks_per_second\":" << tps
                      << ",\"field_energy\":" << fe
                      << ",\"organism_energy\":" << st.sum_org_energy
                      << ",\"gap_flow\":" << (st.gap_flow * inv_wt)
                      << ",\"predation_flow\":" << (st.pred_flow * inv_wt)
                      << ",\"signaling_flow\":" << (st.sig_flow * inv_wt)
                      << ",\"mean_contacts\":" << (st.sum_contacts * inv_n)
                      << ",\"cluster_fraction\":" << (double(st.clustered_count) * inv_n)
                      << ",\"mean_adhesion\":" << (st.sum_adhesion * inv_n)
                      << ",\"mean_armor\":" << (st.sum_armor * inv_n)
                      << ",\"mean_bite\":" << (st.sum_bite * inv_n)
                      << ",\"mean_speed\":" << (st.sum_speed * inv_n)
                      << ",\"epigenetic_divergence\":" << (st.sum_epi_div * inv_n)
                      << "}\n" << std::flush;
            win_t0 = now;
            win_ticks = 0;
        }
    }

    if (!out_ckpt.empty()) {
        V4HostCheckpoint out = eng.download_checkpoint();
        write_checkpoint_v6(out_ckpt, out);
    }

    eng.destroy();
    return 0;
}
