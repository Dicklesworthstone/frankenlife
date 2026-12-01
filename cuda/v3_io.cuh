#pragma once
// FrankenLife Version 3 (`field-ecology-v3`) CUDA I/O, SHA-256 seal, canonical
// TOML parser, Checkpoint v4 (`FLIFEV3\0`) reader/writer, and `V3RenderEpoch`
// (`FLV3EPCH`) exporter (`V3-10`).

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iostream>
#include <map>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

static constexpr int V3_PLANES = 21;
static constexpr int V3_MOMENTS = 8;
static constexpr int V3_MORPHOGENS = 8;
static constexpr int V3_OBS_LEN = 56;
static constexpr int V3_REC_LEN = 8;
static constexpr int V3_INPUT_LEN = 64;
static constexpr int V3_ACTION_LEN = 36;
static constexpr int V3_RAW_OUT_LEN = 52;
static constexpr int V3_SKIP_OUT_LEN = 12;

static constexpr int PLANE_ENERGY = 0;
static constexpr int PLANE_MOMENT0 = 1;
static constexpr int PLANE_MORPH0 = 9;
static constexpr int PLANE_DENSITY = 17;
static constexpr int PLANE_UX = 18;
static constexpr int PLANE_UY = 19;
static constexpr int PLANE_BARRIER = 20;

static constexpr double V3_TAU = 6.283185307179586476925286766559;
static constexpr double V3_PI  = 3.141592653589793238462643383279;

// ---------------------------------------------------------------------------
// FIPS 180-4 SHA-256 (for exact Checkpoint v4 seal compatibility with Rust)
// ---------------------------------------------------------------------------
struct Sha256 {
    uint32_t h[8];
    uint64_t total_bits = 0;
    uint8_t buf[64];
    size_t buf_len = 0;

    Sha256() {
        h[0] = 0x6a09e667u; h[1] = 0xbb67ae85u; h[2] = 0x3c6ef372u; h[3] = 0xa54ff53au;
        h[4] = 0x510e527fu; h[5] = 0x9b05688cu; h[6] = 0x1f83d9abu; h[7] = 0x5be0cd19u;
    }

    static inline uint32_t rotr(uint32_t x, uint32_t n) { return (x >> n) | (x << (32u - n)); }

    void compress(const uint8_t block[64]) {
        static const uint32_t K[64] = {
            0x428a2f98u,0x71374491u,0xb5c0fbcfu,0xe9b5dba5u,0x3956c25bu,0x59f111f1u,0x923f82a4u,0xab1c5ed5u,
            0xd807aa98u,0x12835b01u,0x243185beu,0x550c7dc3u,0x72be5d74u,0x80deb1feu,0x9bdc06a7u,0xc19bf174u,
            0xe49b69c1u,0xefbe4786u,0x0fc19dc6u,0x240ca1ccu,0x2de92c6fu,0x4a7484aau,0x5cb0a9dcu,0x76f988dau,
            0x983e5152u,0xa831c66du,0xb00327c8u,0xbf597fc7u,0xc6e00bf3u,0xd5a79147u,0x06ca6351u,0x14292967u,
            0x27b70a85u,0x2e1b2138u,0x4d2c6dfcu,0x53380d13u,0x650a7354u,0x766a0abbu,0x81c2c92eu,0x92722c85u,
            0xa2bfe8a1u,0xa81a664bu,0xc24b8b70u,0xc76c51a3u,0xd192e819u,0xd6990624u,0xf40e3585u,0x106aa070u,
            0x19a4c116u,0x1e376c08u,0x2748774cu,0x34b0bcb5u,0x391c0cb3u,0x4ed8aa4au,0x5b9cca4fu,0x682e6ff3u,
            0x748f82eeu,0x78a5636fu,0x84c87814u,0x8cc70208u,0x90befffau,0xa4506cebu,0xbef9a3f7u,0xc67178f2u
        };
        uint32_t w[64];
        for (int i = 0; i < 16; ++i) {
            w[i] = (uint32_t(block[4 * i]) << 24) | (uint32_t(block[4 * i + 1]) << 16) |
                   (uint32_t(block[4 * i + 2]) << 8) | uint32_t(block[4 * i + 3]);
        }
        for (int i = 16; i < 64; ++i) {
            uint32_t s0 = rotr(w[i - 15], 7) ^ rotr(w[i - 15], 18) ^ (w[i - 15] >> 3);
            uint32_t s1 = rotr(w[i - 2], 17) ^ rotr(w[i - 2], 19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16] + s0 + w[i - 7] + s1;
        }
        uint32_t a = h[0], b = h[1], c = h[2], d = h[3], e = h[4], f = h[5], g = h[6], hh = h[7];
        for (int i = 0; i < 64; ++i) {
            uint32_t S1 = rotr(e, 6) ^ rotr(e, 11) ^ rotr(e, 25);
            uint32_t ch = (e & f) ^ ((~e) & g);
            uint32_t t1 = hh + S1 + ch + K[i] + w[i];
            uint32_t S0 = rotr(a, 2) ^ rotr(a, 13) ^ rotr(a, 22);
            uint32_t maj = (a & b) ^ (a & c) ^ (b & c);
            uint32_t t2 = S0 + maj;
            hh = g; g = f; f = e; e = d + t1;
            d = c; c = b; b = a; a = t1 + t2;
        }
        h[0] += a; h[1] += b; h[2] += c; h[3] += d;
        h[4] += e; h[5] += f; h[6] += g; h[7] += hh;
    }

    void update(const uint8_t* data, size_t len) {
        total_bits += uint64_t(len) * 8ull;
        size_t i = 0;
        if (buf_len > 0) {
            while (i < len && buf_len < 64) buf[buf_len++] = data[i++];
            if (buf_len == 64) { compress(buf); buf_len = 0; }
        }
        while (i + 64 <= len) { compress(data + i); i += 64; }
        while (i < len) buf[buf_len++] = data[i++];
    }

    std::array<uint8_t, 32> finish() {
        buf[buf_len++] = 0x80u;
        if (buf_len > 56) {
            while (buf_len < 64) buf[buf_len++] = 0;
            compress(buf);
            buf_len = 0;
        }
        while (buf_len < 56) buf[buf_len++] = 0;
        for (int i = 7; i >= 0; --i) buf[buf_len++] = uint8_t((total_bits >> (i * 8)) & 0xffu);
        compress(buf);
        std::array<uint8_t, 32> out{};
        for (int i = 0; i < 8; ++i) {
            out[4 * i]     = uint8_t((h[i] >> 24) & 0xffu);
            out[4 * i + 1] = uint8_t((h[i] >> 16) & 0xffu);
            out[4 * i + 2] = uint8_t((h[i] >> 8) & 0xffu);
            out[4 * i + 3] = uint8_t(h[i] & 0xffu);
        }
        return out;
    }

    static std::array<uint8_t, 32> hash(const uint8_t* data, size_t len) {
        Sha256 s;
        s.update(data, len);
        return s.finish();
    }
};

// ---------------------------------------------------------------------------
// Complete `field-ecology-v3` Simulation Parameters (matches Rust V3Config 1:1)
// ---------------------------------------------------------------------------
struct V3SimConfig {
    // Model variant: 0=Full, 1=ChemistryOnly, 2=FixedController, 3=FreshOffspring
    int variant = 0;
    uint64_t seed = 1;
    double world_w = 256.0;
    double world_h = 256.0;
    uint32_t gx = 256;
    uint32_t gy = 256;
    double hx = 1.0;
    double hy = 1.0;
    double dt = 0.05;
    uint32_t tick_num = 1;
    uint32_t tick_denom = 20;

    uint32_t initial_count = 1024;
    uint32_t max_count = 65536;
    uint32_t hidden_width = 24;
    uint32_t eval_interval = 4;
    uint32_t total_params = 0;
    uint32_t w0_offset = 0;
    uint32_t b0_offset = 0;
    uint32_t w1_offset = 0;
    uint32_t b1_offset = 0;
    uint32_t w_skip_offset = 0;
    uint32_t skip_out = 12;

    // Field & Chemistry
    double field_diffusion = 0.30;
    double field_decay = 0.002;
    double uptake_cap = 2.0;
    double uptake_half_sat = 0.25;
    double max_efficiency = 0.85;
    double toxicity_sens = 0.25;
    double max_accel = 12.0;
    double max_speed = 6.0;
    double drag_per_sec = 2.5;
    double drag_decay = 0.0;
    double drag_force_coeff = 0.0;

    // Costs, Emission, Reproduction, Death
    double basal_cost = 0.08;
    double sensor_cost = 0.005;
    double neural_cost_per_param = 1e-6;
    double motion_cost_coeff = 0.008;
    double birth_energy = 0.25;

    double emit_max_rate = 0.5;
    double emit_gate_thresh = 0.5;
    double emit_zero_dir = 1e-6;
    double emit_transfer_eff = 0.90;

    double repro_max_rate = 1.2;
    double repro_min_parent_before = 3.0;
    double repro_min_parent_after = 1.2;
    double repro_min_child = 1.2;
    double repro_min_frac = 0.30;
    double repro_max_frac = 0.55;
    double repro_cooldown_sec = 0.5;
    uint64_t cooldown_ticks = 10;

    double death_recycle = 0.90;

    // Sensors
    double energy_density_scale = 1.0;
    double comp_floor = 0.02;
    double grad_len_scale = 4.0;
    double internal_energy_scale = 5.0;
    double age_scale_sec = 120.0;
    double velocity_scale = 4.0;
    double energy_change_scale = 2.0;

    // Point mutations
    double mut_weight_prob = 0.008;
    double mut_weight_std = 0.08;

    // [v3.morphogens]
    bool morph_enabled = true;
    double morph_diff[8] = {2.5, 2.5, 9.0, 9.0, 36.0, 36.0, 120.0, 120.0};
    double morph_decay[8] = {1.0, 1.0, 0.5, 0.5, 0.25, 0.25, 0.10, 0.10};
    double morph_sec_cost = 0.04;
    double morph_max_rate = 2.5;
    double morph_sense_scale = 1.0;
    double morph_grad_scale = 4.0;
    bool weber_fechner_morphogens = false;
    float morph_lengths[8] = {1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f};

    // [v3.ambient]
    bool ambient_enabled = true;
    double ambient_power = 0.08;
    double ambient_grad_y = 0.0;
    double ambient_wave_amp = 0.15;
    double ambient_wave_period = 120.0;
    int ambient_chem_mode = 2; // 0=neutral, 1=bands, 2=biome-mosaic, 3=uniform-axis
    double ambient_chem_purity = 0.35;
    double canopy_shading = 0.0;

    // [v3.environment]
    bool env_enabled = true;
    double wall_restitution = 0.5;
    double gravity_x = 0.0;
    double gravity_y = 0.0;

    // [v3.pressure]
    bool pressure_enabled = true;
    int pressure_eos_mode = 2; // 1=linear, 2=quadratic, 3=cubic
    double pressure_kappa = 0.35;
    double pressure_rest_rho = 0.75;
    double pressure_max = 8.0;
    double pressure_force_gain = 1.5;
    double density_sense_scale = 4.0;
    double tight_junction_kappa = 0.0;

    // [v3.fluid]
    bool fluid_enabled = true;
    double fluid_viscosity = 0.35;
    double fluid_friction = 0.25;
    double fluid_react = 0.18;
    double fluid_max_speed = 6.0;
    int fluid_proj_sweeps = 4;
    bool fluid_advect_conserved = true;
    bool fluid_advect_morphogens = true;
    double fluid_vort_turn = 0.5;

    // [v3.control] (incl. A/B toggles!)
    bool skip_enabled = true;
    bool recurrent_enabled = true;
    bool oriented_budding = true;
    double nut_chemo_gain = 1.5;
    double morph_chemo_gain = 2.0;
    double thrust_gain = 1.5;
    double turn_rate_limit = 4.0;
    double epi_gate_bias = 2.0;
    double asym_div_kick = 0.65;
    double bud_offset_radius = 0.85;
    double uptake_throttle_floor = 0.15;

    // [v3.mutation]
    double corr_neuron_prob = 0.35;
    double corr_channel_prob = 0.35;
    double skip_reflex_prob = 0.30;
    double corr_std = 0.18;
    double chem_mut_std = 0.10;
    double epi_bias_mut_std = 0.12;
    double genome_mut_prob = 1.0;
    double chem_mut_prob = 1.0;

    // [v3.trophics]
    bool lysis_enabled = true;
    double lysis_rate = 0.5;
    double lysis_eff = 0.85;
    double symp_waste_frac = 0.50;
    double sen_scale_sec = 240.0;
    double sen_max_mult = 6.0;
    bool strict_trophics = false;
    int lysis_mode = 0; // 0=self-anti, 1=symplectic, 2=forward-kin

    // [v3.visual]
    float cell_radius = 0.55f;
    int color_mode = 0; // 0=epigenetic, 1=species, 2=lineage

    void finalize_derived() {
        hx = world_w / double(gx);
        hy = world_h / double(gy);
        dt = double(tick_num) / double(tick_denom);
        skip_out = skip_enabled ? V3_SKIP_OUT_LEN : 0;
        w0_offset = 0;
        b0_offset = hidden_width * V3_INPUT_LEN;
        w1_offset = b0_offset + hidden_width;
        b1_offset = w1_offset + V3_RAW_OUT_LEN * hidden_width;
        w_skip_offset = b1_offset + V3_RAW_OUT_LEN;
        total_params = w_skip_offset + skip_out * V3_INPUT_LEN;

        for (int k = 0; k < 8; ++k) {
            if (morph_diff[k] > 0.0 && morph_decay[k] > 0.0) {
                double lk = std::sqrt(morph_diff[k] / morph_decay[k]);
                morph_lengths[k] = float(std::max(0.5, std::min(128.0, lk)));
            } else {
                morph_lengths[k] = 1.0f;
            }
        }

        if (drag_per_sec > 0.0) {
            double gd = drag_per_sec * dt;
            drag_decay = std::exp(-gd);
            drag_force_coeff = -std::expm1(-gd) / drag_per_sec;
        } else {
            drag_decay = 1.0;
            drag_force_coeff = dt;
        }
        cooldown_ticks = uint64_t(std::ceil(repro_cooldown_sec / dt - 1e-12));
    }
};

static inline std::string trim_str(const std::string& s) {
    size_t a = 0;
    while (a < s.size() && (s[a] == ' ' || s[a] == '\t' || s[a] == '\r' || s[a] == '\n')) ++a;
    size_t b = s.size();
    while (b > a && (s[b - 1] == ' ' || s[b - 1] == '\t' || s[b - 1] == '\r' || s[b - 1] == '\n')) --b;
    return s.substr(a, b - a);
}

static inline std::string unquote_toml(const std::string& v) {
    if (v.size() >= 2 && v.front() == '"' && v.back() == '"') return v.substr(1, v.size() - 2);
    return v;
}

static inline V3SimConfig parse_canonical_v3_toml(const std::string& toml) {
    V3SimConfig c;
    std::string section;
    std::istringstream iss(toml);
    std::string line;
    auto as_d = [](const std::string& v) { return std::stod(v); };
    auto as_u64 = [](const std::string& v) { return std::stoull(v); };
    auto as_u32 = [](const std::string& v) { return uint32_t(std::stoull(v)); };
    auto as_bool = [](const std::string& v) { return v == "true"; };

    while (std::getline(iss, line)) {
        auto hash = line.find('#');
        if (hash != std::string::npos) line = line.substr(0, hash);
        line = trim_str(line);
        if (line.empty()) continue;
        if (line.front() == '[' && line.back() == ']') {
            section = trim_str(line.substr(1, line.size() - 2));
            continue;
        }
        auto eq = line.find('=');
        if (eq == std::string::npos) continue;
        std::string key = trim_str(line.substr(0, eq));
        std::string val = trim_str(line.substr(eq + 1));
        std::string full = section.empty() ? key : (section + "." + key);

        if (full == "model") {
            std::string m = unquote_toml(val);
            if (m == "field-ecology-v3-chemistry-only") c.variant = 1;
            else if (m == "field-ecology-v3-fixed-controller") c.variant = 2;
            else if (m == "field-ecology-v3-fresh-offspring") c.variant = 3;
            else c.variant = 0;
        } else if (full == "seed") c.seed = as_u64(val);
        else if (full == "world.width") c.world_w = as_d(val);
        else if (full == "world.height") c.world_h = as_d(val);
        else if (full == "world.grid_width") c.gx = as_u32(val);
        else if (full == "world.grid_height") c.gy = as_u32(val);
        else if (full == "world.tick_numerator" || full == "clock.tick_numerator") c.tick_num = as_u32(val);
        else if (full == "world.tick_denominator" || full == "clock.tick_denominator") c.tick_denom = as_u32(val);
        else if (full == "world.diffusion" || full == "field.diffusion") c.field_diffusion = as_d(val);
        else if (full == "world.decay_per_second" || full == "field.decay_per_second") c.field_decay = as_d(val);
        else if (full == "population.initial_count") c.initial_count = as_u32(val);
        else if (full == "population.maximum_count") c.max_count = as_u32(val);
        else if (full == "controller.evaluation_interval_ticks") c.eval_interval = as_u32(val);
        else if (full == "controller.hidden_widths") {
            auto lb = val.find('[');
            auto rb = val.find(']');
            if (lb != std::string::npos && rb != std::string::npos && rb > lb + 1) {
                std::string inner = trim_str(val.substr(lb + 1, rb - lb - 1));
                auto comma = inner.find(',');
                if (comma != std::string::npos) inner = trim_str(inner.substr(0, comma));
                c.hidden_width = as_u32(inner);
            }
        }
        else if (full == "field.diffusion") c.field_diffusion = as_d(val);
        else if (full == "field.decay_per_second") c.field_decay = as_d(val);
        else if (full == "chemistry.uptake_capacity_per_second") c.uptake_cap = as_d(val);
        else if (full == "chemistry.uptake_half_saturation_density") c.uptake_half_sat = as_d(val);
        else if (full == "chemistry.maximum_efficiency") c.max_efficiency = as_d(val);
        else if (full == "chemistry.toxicity_sensitivity") c.toxicity_sens = as_d(val);
        else if (full == "chemistry.maximum_acceleration") c.max_accel = as_d(val);
        else if (full == "chemistry.maximum_speed") c.max_speed = as_d(val);
        else if (full == "chemistry.drag_per_second") c.drag_per_sec = as_d(val);
        else if (full == "costs.basal_energy_per_second") c.basal_cost = as_d(val);
        else if (full == "costs.sensor_energy_per_second_at_unit_scale") c.sensor_cost = as_d(val);
        else if (full == "costs.neural_energy_per_parameter_evaluation") c.neural_cost_per_param = as_d(val);
        else if (full == "costs.motion_energy_per_speed_squared_second") c.motion_cost_coeff = as_d(val);
        else if (full == "costs.birth_energy") c.birth_energy = as_d(val);
        else if (full == "emission.maximum_fractional_rate_per_second") c.emit_max_rate = as_d(val);
        else if (full == "emission.gate_threshold") c.emit_gate_thresh = as_d(val);
        else if (full == "emission.direction_zero_threshold") c.emit_zero_dir = as_d(val);
        else if (full == "emission.transfer_efficiency") c.emit_transfer_eff = as_d(val);
        else if (full == "reproduction.maximum_attempt_rate_per_second") c.repro_max_rate = as_d(val);
        else if (full == "reproduction.minimum_parent_energy_before_attempt") c.repro_min_parent_before = as_d(val);
        else if (full == "reproduction.minimum_parent_energy_after_split") c.repro_min_parent_after = as_d(val);
        else if (full == "reproduction.minimum_child_energy") c.repro_min_child = as_d(val);
        else if (full == "reproduction.minimum_child_fraction") c.repro_min_frac = as_d(val);
        else if (full == "reproduction.maximum_child_fraction") c.repro_max_frac = as_d(val);
        else if (full == "reproduction.cooldown_seconds") c.repro_cooldown_sec = as_d(val);
        else if (full == "death.recycle_fraction" || full == "death.residual_energy_recycle_fraction") c.death_recycle = as_d(val);
        else if (full == "sensors.energy_density_scale") c.energy_density_scale = as_d(val);
        else if (full == "sensors.composition_energy_floor_density") c.comp_floor = as_d(val);
        else if (full == "sensors.gradient_length_scale_world_units") c.grad_len_scale = as_d(val);
        else if (full == "sensors.internal_energy_scale") c.internal_energy_scale = as_d(val);
        else if (full == "sensors.age_scale_seconds") c.age_scale_sec = as_d(val);
        else if (full == "sensors.velocity_scale") c.velocity_scale = as_d(val);
        else if (full == "sensors.energy_change_scale_per_second") c.energy_change_scale = as_d(val);
        else if (full == "mutation.weight_probability") c.mut_weight_prob = as_d(val);
        else if (full == "mutation.weight_standard_deviation") c.mut_weight_std = as_d(val);
        // [v3.morphogens]
        else if (full == "v3.morphogens.enabled") c.morph_enabled = as_bool(val);
        else if (full == "v3.morphogens.octave0_diffusion") c.morph_diff[0] = c.morph_diff[1] = as_d(val);
        else if (full == "v3.morphogens.octave0_decay_per_second") c.morph_decay[0] = c.morph_decay[1] = as_d(val);
        else if (full == "v3.morphogens.octave1_diffusion") c.morph_diff[2] = c.morph_diff[3] = as_d(val);
        else if (full == "v3.morphogens.octave1_decay_per_second") c.morph_decay[2] = c.morph_decay[3] = as_d(val);
        else if (full == "v3.morphogens.octave2_diffusion") c.morph_diff[4] = c.morph_diff[5] = as_d(val);
        else if (full == "v3.morphogens.octave2_decay_per_second") c.morph_decay[4] = c.morph_decay[5] = as_d(val);
        else if (full == "v3.morphogens.octave3_diffusion") c.morph_diff[6] = c.morph_diff[7] = as_d(val);
        else if (full == "v3.morphogens.octave3_decay_per_second") c.morph_decay[6] = c.morph_decay[7] = as_d(val);
        else if (full == "v3.morphogens.secretion_cost_per_unit") c.morph_sec_cost = as_d(val);
        else if (full == "v3.morphogens.max_secretion_rate_per_second") c.morph_max_rate = as_d(val);
        else if (full == "v3.morphogens.sensing_scale") c.morph_sense_scale = as_d(val);
        else if (full == "v3.morphogens.gradient_length_scale") c.morph_grad_scale = as_d(val);
        else if (full == "v3.morphogens.sensing_mode") {
            std::string m = unquote_toml(val);
            c.weber_fechner_morphogens = (m == "weber-fechner");
        }
        // [v3.ambient]
        else if (full == "v3.ambient.enabled") c.ambient_enabled = as_bool(val);
        else if (full == "v3.ambient.power_per_area") c.ambient_power = as_d(val);
        else if (full == "v3.ambient.spatial_gradient_y") c.ambient_grad_y = as_d(val);
        else if (full == "v3.ambient.wave_amplitude") c.ambient_wave_amp = as_d(val);
        else if (full == "v3.ambient.wave_period_seconds") c.ambient_wave_period = as_d(val);
        else if (full == "v3.ambient.chemical_mode") {
            std::string m = unquote_toml(val);
            c.ambient_chem_mode = (m == "neutral") ? 0 : (m == "bands" ? 1 : (m == "uniform-axis" ? 3 : 2));
        } else if (full == "v3.ambient.chemical_purity") c.ambient_chem_purity = as_d(val);
        else if (full == "v3.ambient.canopy_shading") c.canopy_shading = as_d(val);
        // [v3.environment]
        else if (full == "v3.environment.enabled") c.env_enabled = as_bool(val);
        else if (full == "v3.environment.wall_restitution") c.wall_restitution = as_d(val);
        else if (full == "v3.environment.gravity_x") c.gravity_x = as_d(val);
        else if (full == "v3.environment.gravity_y") c.gravity_y = as_d(val);
        // [v3.pressure]
        else if (full == "v3.pressure.enabled") c.pressure_enabled = as_bool(val);
        else if (full == "v3.pressure.eos_mode") {
            std::string m = unquote_toml(val);
            c.pressure_eos_mode = (m == "linear") ? 1 : (m == "cubic" ? 3 : 2);
        } else if (full == "v3.pressure.stiffness_kappa") c.pressure_kappa = as_d(val);
        else if (full == "v3.pressure.rest_density") c.pressure_rest_rho = as_d(val);
        else if (full == "v3.pressure.max_pressure") c.pressure_max = as_d(val);
        else if (full == "v3.pressure.force_gain") c.pressure_force_gain = as_d(val);
        else if (full == "v3.pressure.density_sensing_scale") c.density_sense_scale = as_d(val);
        else if (full == "v3.pressure.tight_junction_kappa") c.tight_junction_kappa = as_d(val);
        // [v3.fluid]
        else if (full == "v3.fluid.enabled") c.fluid_enabled = as_bool(val);
        else if (full == "v3.fluid.viscosity") c.fluid_viscosity = as_d(val);
        else if (full == "v3.fluid.friction_per_second") c.fluid_friction = as_d(val);
        else if (full == "v3.fluid.reaction_coupling") c.fluid_react = as_d(val);
        else if (full == "v3.fluid.max_speed") c.fluid_max_speed = as_d(val);
        else if (full == "v3.fluid.projection_sweeps") c.fluid_proj_sweeps = int(as_u32(val));
        else if (full == "v3.fluid.advect_conserved") c.fluid_advect_conserved = as_bool(val);
        else if (full == "v3.fluid.advect_morphogens") c.fluid_advect_morphogens = as_bool(val);
        else if (full == "v3.fluid.vorticity_turn_coupling") c.fluid_vort_turn = as_d(val);
        // [v3.control]
        else if (full == "v3.control.skip_enabled") c.skip_enabled = as_bool(val);
        else if (full == "v3.control.recurrent_enabled") c.recurrent_enabled = as_bool(val);
        else if (full == "v3.control.oriented_budding") c.oriented_budding = as_bool(val);
        else if (full == "v3.control.nutrient_chemotaxis_gain") c.nut_chemo_gain = as_d(val);
        else if (full == "v3.control.morphogen_chemotaxis_gain") c.morph_chemo_gain = as_d(val);
        else if (full == "v3.control.thrust_gain") c.thrust_gain = as_d(val);
        else if (full == "v3.control.turn_rate_limit") c.turn_rate_limit = as_d(val);
        else if (full == "v3.control.epigenetic_gate_bias") c.epi_gate_bias = as_d(val);
        else if (full == "v3.control.asymmetric_division_kick") c.asym_div_kick = as_d(val);
        else if (full == "v3.control.budding_offset_radius") c.bud_offset_radius = as_d(val);
        else if (full == "v3.control.uptake_throttle_floor") c.uptake_throttle_floor = as_d(val);
        // [v3.mutation]
        else if (full == "v3.mutation.correlated_neuron_probability") c.corr_neuron_prob = as_d(val);
        else if (full == "v3.mutation.correlated_channel_probability") c.corr_channel_prob = as_d(val);
        else if (full == "v3.mutation.skip_reflex_probability") c.skip_reflex_prob = as_d(val);
        else if (full == "v3.mutation.correlated_std") c.corr_std = as_d(val);
        else if (full == "v3.mutation.chemistry_mutation_std") c.chem_mut_std = as_d(val);
        else if (full == "v3.mutation.epigenetic_bias_mutation_std") c.epi_bias_mut_std = as_d(val);
        else if (full == "v3.mutation.genome_mutation_probability") c.genome_mut_prob = as_d(val);
        else if (full == "v3.mutation.chemistry_mutation_probability") c.chem_mut_prob = as_d(val);
        // [v3.trophics]
        else if (full == "v3.trophics.lysis_enabled") c.lysis_enabled = as_bool(val);
        else if (full == "v3.trophics.lysis_rate_per_second") c.lysis_rate = as_d(val);
        else if (full == "v3.trophics.lysis_efficiency") c.lysis_eff = as_d(val);
        else if (full == "v3.trophics.symplectic_waste_fraction") c.symp_waste_frac = as_d(val);
        else if (full == "v3.trophics.senescence_scale_seconds") c.sen_scale_sec = as_d(val);
        else if (full == "v3.trophics.senescence_max_multiplier") c.sen_max_mult = as_d(val);
        else if (full == "v3.trophics.strict_trophics") c.strict_trophics = as_bool(val);
        else if (full == "v3.trophics.lysis_mode") {
            std::string m = unquote_toml(val);
            c.lysis_mode = (m == "symplectic") ? 1 : (m == "forward-kin" ? 2 : 0);
        }
        // [v3.visual]
        else if (full == "v3.visual.cell_radius_world_units") c.cell_radius = float(as_d(val));
        else if (full == "v3.visual.color_mode") {
            std::string m = unquote_toml(val);
            c.color_mode = (m == "species") ? 1 : (m == "lineage" ? 2 : 0);
        }
    }
    c.finalize_derived();
    return c;
}

// ---------------------------------------------------------------------------
// Host representation of Checkpoint v4 (`FLIFEV3\0`)
// ---------------------------------------------------------------------------
struct HostOrganism {
    uint64_t id;
    uint64_t lineage;
    uint32_t generation;
    uint64_t birth_tick;
    uint64_t cooldown_until;
    uint32_t phase;
    uint8_t  held_valid;
    double   px, py, vx, vy, heading, energy, dE;
    float    held_raw[V3_RAW_OUT_LEN];
    float    rec[V3_REC_LEN];
    double   affinity[V3_MOMENTS];
    float    epi_kick[V3_REC_LEN];
    std::vector<uint16_t> weights_f16;
};

struct HostLedger {
    double init_field = 0.0, init_org = 0.0;
    double last_field = 0.0, last_org = 0.0;
    uint8_t has_next_tick = 0;
    uint64_t next_tick = 0;
    uint64_t ticks = 0;
    double sums[10] = {0}; // 5 compensated sums (a, b)
    double largest_residual = 0.0;
    double drift[5] = {0};
};

struct HostCheckpointV4 {
    std::string canonical_toml;
    V3SimConfig cfg;
    uint64_t tick = 0;
    uint8_t has_next_org_id = 1;
    uint64_t next_org_id = 1;
    uint8_t has_next_lin_id = 1;
    uint64_t next_lin_id = 1;
    HostLedger ledger;
    std::vector<float> field; // 21 * gx * gy
    std::vector<HostOrganism> orgs;
};

struct BinReader {
    const uint8_t* ptr;
    size_t len;
    size_t cur = 0;

    void need(size_t n) {
        if (cur + n > len) throw std::runtime_error("unexpected EOF in Checkpoint v4");
    }
    uint8_t u8() { need(1); return ptr[cur++]; }
    uint16_t u16() { need(2); uint16_t v; std::memcpy(&v, ptr + cur, 2); cur += 2; return v; }
    uint32_t u32() { need(4); uint32_t v; std::memcpy(&v, ptr + cur, 4); cur += 4; return v; }
    uint64_t u64() { need(8); uint64_t v; std::memcpy(&v, ptr + cur, 8); cur += 8; return v; }
    float f32() { need(4); float v; std::memcpy(&v, ptr + cur, 4); cur += 4; return v; }
    double f64() { need(8); double v; std::memcpy(&v, ptr + cur, 8); cur += 8; return v; }
    std::string bytes(size_t n) { need(n); std::string s((const char*)(ptr + cur), n); cur += n; return s; }
};

struct BinWriter {
    std::vector<uint8_t> buf;
    void raw(const void* p, size_t n) {
        const uint8_t* b = static_cast<const uint8_t*>(p);
        buf.insert(buf.end(), b, b + n);
    }
    void u8(uint8_t v) { buf.push_back(v); }
    void u16(uint16_t v) { raw(&v, 2); }
    void u32(uint32_t v) { raw(&v, 4); }
    void u64(uint64_t v) { raw(&v, 8); }
    void f32(float v) { raw(&v, 4); }
    void f64(double v) { raw(&v, 8); }
};

static inline HostCheckpointV4 read_checkpoint_v4(const std::string& path) {
    std::ifstream ifs(path, std::ios::binary | std::ios::ate);
    if (!ifs) throw std::runtime_error("cannot open checkpoint: " + path);
    size_t sz = size_t(ifs.tellg());
    if (sz < 48) throw std::runtime_error("checkpoint too small: " + path);
    ifs.seekg(0);
    std::vector<uint8_t> raw(sz);
    if (!ifs.read(reinterpret_cast<char*>(raw.data()), std::streamsize(sz)))
        throw std::runtime_error("failed reading checkpoint: " + path);

    size_t body_len = sz - 32;
    auto expected = Sha256::hash(raw.data(), body_len);
    if (std::memcmp(expected.data(), raw.data() + body_len, 32) != 0)
        throw std::runtime_error("checkpoint SHA-256 seal mismatch: " + path);

    BinReader r{raw.data(), body_len, 0};
    std::string magic = r.bytes(8);
    if (magic != std::string("FLIFEV3\0", 8))
        throw std::runtime_error("bad Checkpoint v4 magic");
    uint32_t ver = r.u32();
    if (ver != 4u)
        throw std::runtime_error("unsupported Checkpoint version (expected 4)");

    HostCheckpointV4 ck;
    uint32_t toml_len = r.u32();
    ck.canonical_toml = r.bytes(toml_len);
    ck.cfg = parse_canonical_v3_toml(ck.canonical_toml);

    ck.tick = r.u64();
    ck.has_next_org_id = r.u8(); ck.next_org_id = r.u64();
    ck.has_next_lin_id = r.u8(); ck.next_lin_id = r.u64();

    ck.ledger.init_field = r.f64(); ck.ledger.init_org = r.f64();
    ck.ledger.last_field = r.f64(); ck.ledger.last_org = r.f64();
    ck.ledger.has_next_tick = r.u8(); ck.ledger.next_tick = r.u64();
    ck.ledger.ticks = r.u64();
    for (int i = 0; i < 10; ++i) ck.ledger.sums[i] = r.f64();
    ck.ledger.largest_residual = r.f64();
    for (int i = 0; i < 5; ++i) ck.ledger.drift[i] = r.f64();

    uint64_t field_elems = r.u64();
    uint64_t expected_elems = uint64_t(V3_PLANES) * ck.cfg.gx * ck.cfg.gy;
    if (field_elems != expected_elems)
        throw std::runtime_error("checkpoint field size mismatch");
    ck.field.resize(field_elems);
    r.need(field_elems * sizeof(float));
    std::memcpy(ck.field.data(), r.ptr + r.cur, field_elems * sizeof(float));
    r.cur += field_elems * sizeof(float);

    uint32_t n_orgs = r.u32();
    uint32_t total_params = r.u32();
    if (total_params != ck.cfg.total_params)
        throw std::runtime_error("checkpoint total_params mismatch");
    ck.orgs.resize(n_orgs);
    size_t w_bytes = size_t(total_params) * sizeof(uint16_t);
    for (uint32_t i = 0; i < n_orgs; ++i) {
        HostOrganism& o = ck.orgs[i];
        o.id = r.u64();
        o.lineage = r.u64();
        o.generation = r.u32();
        o.birth_tick = r.u64();
        o.cooldown_until = r.u64();
        o.phase = r.u32();
        o.held_valid = r.u8();
        o.px = r.f64(); o.py = r.f64();
        o.vx = r.f64(); o.vy = r.f64();
        o.heading = r.f64();
        o.energy = r.f64();
        o.dE = r.f64();
        r.need(V3_RAW_OUT_LEN * sizeof(float));
        std::memcpy(o.held_raw, r.ptr + r.cur, V3_RAW_OUT_LEN * sizeof(float));
        r.cur += V3_RAW_OUT_LEN * sizeof(float);
        r.need(V3_REC_LEN * sizeof(float));
        std::memcpy(o.rec, r.ptr + r.cur, V3_REC_LEN * sizeof(float));
        r.cur += V3_REC_LEN * sizeof(float);
        r.need(V3_MOMENTS * sizeof(double));
        std::memcpy(o.affinity, r.ptr + r.cur, V3_MOMENTS * sizeof(double));
        r.cur += V3_MOMENTS * sizeof(double);
        r.need(V3_REC_LEN * sizeof(float));
        std::memcpy(o.epi_kick, r.ptr + r.cur, V3_REC_LEN * sizeof(float));
        r.cur += V3_REC_LEN * sizeof(float);
        o.weights_f16.resize(total_params);
        r.need(w_bytes);
        std::memcpy(o.weights_f16.data(), r.ptr + r.cur, w_bytes);
        r.cur += w_bytes;
    }
    return ck;
}

static inline void write_checkpoint_v4(const std::string& path, const HostCheckpointV4& ck) {
    BinWriter w;
    w.buf.reserve(128 + ck.canonical_toml.size() + ck.field.size() * 4 + ck.orgs.size() * (ck.cfg.total_params * 2 + 400));
    const char magic[8] = {'F','L','I','F','E','V','3','\0'};
    w.raw(magic, 8);
    w.u32(4u);
    w.u32(uint32_t(ck.canonical_toml.size()));
    w.raw(ck.canonical_toml.data(), ck.canonical_toml.size());

    w.u64(ck.tick);
    w.u8(ck.has_next_org_id); w.u64(ck.next_org_id);
    w.u8(ck.has_next_lin_id); w.u64(ck.next_lin_id);

    w.f64(ck.ledger.init_field); w.f64(ck.ledger.init_org);
    w.f64(ck.ledger.last_field); w.f64(ck.ledger.last_org);
    w.u8(ck.ledger.has_next_tick); w.u64(ck.ledger.next_tick);
    w.u64(ck.ledger.ticks);
    for (int i = 0; i < 10; ++i) w.f64(ck.ledger.sums[i]);
    w.f64(ck.ledger.largest_residual);
    for (int i = 0; i < 5; ++i) w.f64(ck.ledger.drift[i]);

    w.u64(uint64_t(ck.field.size()));
    for (float v : ck.field) w.f32(v);

    w.u32(uint32_t(ck.orgs.size()));
    w.u32(ck.cfg.total_params);
    for (const auto& o : ck.orgs) {
        w.u64(o.id); w.u64(o.lineage); w.u32(o.generation);
        w.u64(o.birth_tick); w.u64(o.cooldown_until);
        w.u32(o.phase); w.u8(o.held_valid);
        w.f64(o.px); w.f64(o.py); w.f64(o.vx); w.f64(o.vy);
        w.f64(o.heading); w.f64(o.energy); w.f64(o.dE);
        for (int k = 0; k < V3_RAW_OUT_LEN; ++k) w.f32(o.held_raw[k]);
        for (int k = 0; k < V3_REC_LEN; ++k) w.f32(o.rec[k]);
        for (int k = 0; k < V3_MOMENTS; ++k) w.f64(o.affinity[k]);
        for (int k = 0; k < V3_REC_LEN; ++k) w.f32(o.epi_kick[k]);
        for (uint16_t h : o.weights_f16) w.u16(h);
    }

    auto seal = Sha256::hash(w.buf.data(), w.buf.size());
    w.raw(seal.data(), 32);

    std::ofstream ofs(path, std::ios::binary | std::ios::trunc);
    if (!ofs) throw std::runtime_error("cannot write checkpoint: " + path);
    ofs.write(reinterpret_cast<const char*>(w.buf.data()), std::streamsize(w.buf.size()));
    if (!ofs) throw std::runtime_error("failed writing checkpoint: " + path);
}

// ---------------------------------------------------------------------------
// Exact `v3_chemistry_epigenetic_rgb` + `V3RenderEpoch` (`FLV3EPCH`) writer
// ---------------------------------------------------------------------------
static inline void v3_hsl_to_rgb(double h, double s, double l, float rgb[3]) {
    double c = (1.0 - std::abs(2.0 * l - 1.0)) * s;
    double hp = std::fmod(h * 6.0, 6.0);
    if (hp < 0.0) hp += 6.0;
    double rem2 = std::fmod(hp, 2.0);
    if (rem2 < 0.0) rem2 += 2.0;
    double x = c * (1.0 - std::abs(rem2 - 1.0));
    double r1 = 0, g1 = 0, b1 = 0;
    if (hp < 1.0)      { r1 = c; g1 = x; }
    else if (hp < 2.0) { r1 = x; g1 = c; }
    else if (hp < 3.0) { g1 = c; b1 = x; }
    else if (hp < 4.0) { g1 = x; b1 = c; }
    else if (hp < 5.0) { r1 = x; b1 = c; }
    else               { r1 = c; b1 = x; }
    double m = l - 0.5 * c;
    rgb[0] = float(std::max(0.0, std::min(1.0, r1 + m)));
    rgb[1] = float(std::max(0.0, std::min(1.0, g1 + m)));
    rgb[2] = float(std::max(0.0, std::min(1.0, b1 + m)));
}

static inline void v3_organism_rgb_host(
    const float aff[8], float h0, float h1, float e_norm, uint16_t lineage_slot, int color_mode, float rgb[3]
) {
    double e_c = std::max(0.0, std::min(1.0, double(e_norm)));
    if (color_mode == 1) {
        // "species": vivid jewel hues (~85%) + crisp porcelain white/silver at |cz| > 0.55 poles
        double cx = aff[0] + 0.707 * aff[2] - 0.707 * aff[4] + 0.5 * aff[6];
        double cy = aff[1] + 0.707 * aff[3] + 0.707 * aff[5] - 0.5 * aff[7];
        double cz = 0.5 * (aff[0] - aff[2] + aff[4] - aff[6] + aff[1] - aff[3] + aff[5] - aff[7]);
        double hue = std::fmod(std::atan2(cy, cx), V3_TAU);
        if (hue < 0.0) hue += V3_TAU;
        double pole = std::max(0.0, std::min(1.0, (std::abs(cz) - 0.55) / 0.35));
        double chroma = std::max(0.06, std::min(0.96, 0.94 * (1.0 - 0.90 * pole * pole)));
        double white_lift = pole * pole * 0.28;
        double light = std::max(0.20, std::min(0.94, 0.30 + 0.36 * e_c + 0.05 * double(h0) + white_lift));
        v3_hsl_to_rgb(hue / V3_TAU, chroma, light, rgb);
    } else if (color_mode == 2) {
        // "lineage": golden-angle lineage hue
        double frac = std::fmod(double(lineage_slot) * 0.6180339887498949, 1.0);
        if (frac < 0.0) frac += 1.0;
        double chroma = std::max(0.45, std::min(0.94, 0.72 + 0.16 * std::abs(double(h1))));
        double light = std::max(0.24, std::min(0.90, 0.36 + 0.40 * e_c + 0.05 * double(h0)));
        v3_hsl_to_rgb(frac, chroma, light, rgb);
    } else {
        double cx = aff[0] + 0.707 * aff[2] - 0.707 * aff[4] + 0.5 * aff[6];
        double cy = aff[1] + 0.707 * aff[3] + 0.707 * aff[5] - 0.5 * aff[7];
        double base_hue = std::atan2(cy, cx);
        double hue = std::fmod(base_hue + 0.65 * double(h0), V3_TAU);
        if (hue < 0.0) hue += V3_TAU;
        double chroma = std::max(0.35, std::min(0.96, 0.55 + 0.35 * std::min(1.0, std::hypot(cx, cy)) + 0.10 * std::abs(double(h1))));
        double light = std::max(0.24, std::min(0.92, 0.38 + 0.42 * e_c + 0.08 * double(h1)));
        v3_hsl_to_rgb(hue / V3_TAU, chroma, light, rgb);
    }
}

struct EpochCellRow {
    float x, y, heading, e_norm;
    float rgb[3];
    float h0;
    uint16_t lineage_slot;
};

static inline void write_v3_render_epoch(
    const std::string& path,
    uint64_t tick,
    const V3SimConfig& cfg,
    const std::vector<EpochCellRow>& cells,
    const float* energy,
    const float* barrier,
    const float* pressure,
    const float* vorticity,
    const float* ux,
    const float* uy,
    const float* morph0,
    const float* morph2,
    const float* morph4,
    const float* morph6
) {
    size_t grid_n = size_t(cfg.gx) * size_t(cfg.gy);
    BinWriter w;
    w.buf.reserve(64 + cells.size() * 34 + grid_n * 10 * 4);
    w.raw("FLV3EPCH", 8);
    w.u64(tick);
    w.f64(cfg.world_w);
    w.f64(cfg.world_h);
    w.u32(cfg.gx);
    w.u32(cfg.gy);
    w.f32(cfg.cell_radius);
    w.u32(uint32_t(cells.size()));
    for (const auto& c : cells) {
        w.f32(c.x); w.f32(c.y); w.f32(c.heading); w.f32(c.e_norm);
        w.f32(c.rgb[0]); w.f32(c.rgb[1]); w.f32(c.rgb[2]);
        w.f32(c.h0); w.u16(c.lineage_slot);
    }
    const float* planes[10] = {energy, barrier, pressure, vorticity, ux, uy, morph0, morph2, morph4, morph6};
    for (int p = 0; p < 10; ++p) {
        w.raw(planes[p], grid_n * sizeof(float));
    }
    std::ofstream ofs(path, std::ios::binary | std::ios::trunc);
    if (!ofs) throw std::runtime_error("cannot write render epoch: " + path);
    ofs.write(reinterpret_cast<const char*>(w.buf.data()), std::streamsize(w.buf.size()));
}
