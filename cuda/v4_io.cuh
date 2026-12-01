#pragma once
// FrankenLife Version 4 (`field-ecology-v4` Multicellular Biophysics) CUDA I/O:
// Philox-4x64-10 semantic RNG (bit-exact with Rust `flife_core::rng`), canonical
// TOML parser, Checkpoint v6 (`FLV4CK06`) reader/writer, deterministic bloom
// builder, and `.v4epoch` (`FLV4EP06`) exporter sorted by ascending OrganismId.

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

static constexpr int V4_PLANES = 8;
static constexpr int V4_MOMENTS = 4;
static constexpr int V4_MORPHOGENS = 2;
static constexpr int V4_REC_LEN = 4;
static constexpr int V4_INPUT_LEN = 28;
static constexpr int V4_RAW_OUT_LEN = 16;
static constexpr int V4_EREG_LEN = 16;
static constexpr int V4_MAX_BIN_CELLS = 48;

static constexpr int PLANE_ENERGY = 0;
static constexpr int PLANE_MOMENT0 = 1;
static constexpr int PLANE_MORPH0 = 5;
static constexpr int PLANE_BARRIER = 7;

static constexpr uint32_t V4_CKPT_VERSION = 6;
static constexpr double V4_TAU = 6.283185307179586476925286766559;
static constexpr double V4_PI  = 3.141592653589793238462643383279;

// Frozen Stream codes matching Rust `flife_core::rng::Stream::code()` (big-endian ASCII)
static constexpr uint64_t STREAM_FOUNDERS   = 0x666f756e64657273ULL; // "founders"
static constexpr uint64_t STREAM_MUTATION   = 0x6d75746174696f6eULL; // "mutation"
static constexpr uint64_t STREAM_SRC_CHEM   = 0x7372636368656d73ULL; // "srcchems"
static constexpr uint64_t STREAM_SRC_PLACE  = 0x737263706c616365ULL; // "srcplace"
static constexpr uint64_t STREAM_BIRTH      = 0x6269727468696e67ULL; // "birthing"

// Frozen Lane::new(0, kind, index) encodings: (kind_code << 48) | index
static constexpr uint64_t LANE_TOPO_0   = (1ULL << 48) | 0ULL;
static constexpr uint64_t LANE_WEIGHT_0 = (2ULL << 48) | 0ULL;
static constexpr uint64_t LANE_WEIGHT_1 = (2ULL << 48) | 1ULL;
static constexpr uint64_t LANE_AFF_0    = (5ULL << 48) | 0ULL;
static constexpr uint64_t LANE_AFF_2    = (5ULL << 48) | 2ULL;
static constexpr uint64_t LANE_AFF_3    = (5ULL << 48) | 3ULL;

// ---------------------------------------------------------------------------
// Host Philox-4x64-10 (bit-exact with Rust `flife_core::rng::SemanticRng`)
// ---------------------------------------------------------------------------
static inline std::array<uint64_t, 4> host_philox4x64_10(
    uint64_t key0, uint64_t key1,
    uint64_t c0, uint64_t c1, uint64_t c2, uint64_t c3
) {
    static constexpr uint64_t M0 = 0xD2E7470EE14C6C93ULL;
    static constexpr uint64_t M1 = 0xCA5A826395121157ULL;
    static constexpr uint64_t W0 = 0x9E3779B97F4A7C15ULL;
    static constexpr uint64_t W1 = 0xBB67AE8584CAA73BULL;

    // Pre-block little-endian +1 increment
    if (++c0 == 0 && ++c1 == 0 && ++c2 == 0) ++c3;
    uint64_t k0 = key0, k1 = key1;
    for (int r = 0; r < 10; ++r) {
        unsigned __int128 p0 = (unsigned __int128)M0 * (unsigned __int128)c0;
        unsigned __int128 p1 = (unsigned __int128)M1 * (unsigned __int128)c2;
        uint64_t hi0 = uint64_t(p0 >> 64), lo0 = uint64_t(p0);
        uint64_t hi1 = uint64_t(p1 >> 64), lo1 = uint64_t(p1);
        c0 = hi1 ^ c1 ^ k0;
        c1 = lo1;
        c2 = hi0 ^ c3 ^ k1;
        c3 = lo0;
        k0 += W0;
        k1 += W1;
    }
    return {c0, c1, c2, c3};
}

static inline double host_half_open_unit(uint64_t word) {
    return double(word >> 11) * (1.0 / 9007199254740992.0);
}

// ---------------------------------------------------------------------------
// Configuration & Bloom structures shared between host & CUDA kernels
// ---------------------------------------------------------------------------
struct V4BloomDev {
    double ox, oy;
    double vx, vy;
    double dir[4];
};

struct V4SimConfig {
    uint64_t seed = 401;
    int variant = 0; // 0=Full, 1=ChemistryOnly, 2=FreshOffspring, 3=FixedController
    int gx = 256, gy = 256;
    double world_w = 512.0, world_h = 512.0;
    double dt = 1.0 / 32.0;
    double conserved_diffusion = 0.40;
    double conserved_decay = 0.04;
    uint32_t max_pop = 524288;
    int hidden_width = 16;
    int params_per_org = 752;

    // Chemistry & costs & reproduction & death
    double uptake_cap = 5.5;
    double uptake_half_sat = 0.25;
    double internal_energy_scale = 8.0;
    double basal_cost = 0.28;
    double neural_param_cost = 1.5e-7;
    double birth_energy = 0.25;
    double repro_max_rate = 3.0;
    double min_parent_e_attempt = 5.5;
    double min_child_e = 1.8;
    double min_parent_e_after = 1.8;
    uint64_t cooldown_ticks = 14;
    double corpse_recycle_frac = 0.80;

    // [v4.mechanics]
    double cell_radius = 0.50;
    double drag_per_second = 5.0;
    double max_acceleration = 42.0;
    double max_speed = 10.0;
    double lateral_thrust_ratio = 0.65;
    double turn_rate_limit = 5.0;
    double hard_core_stiffness = 55.0;
    double viscous_coupling = 4.5;
    double contractile_gain = 14.0;
    double shear_crawl_gain = 10.0;
    double active_work_cost = 0.06;

    // [v4.adhesion]
    int adhesion_enabled = 1;
    double adhesion_range_diameters = 2.2;
    double adhesion_stiffness = 18.0;
    double cadherin_threshold = 0.15;
    int pcp_enabled = 1;
    double pcp_torque_rate = 4.0;
    double max_wedge = 0.35;
    double base_adhesion_init = 0.65;

    // [v4.gap_junctions]
    int gap_enabled = 1;
    double gap_conductance = 3.5;
    double gap_max_frac = 0.35;
    double gap_loss_frac = 0.05;
    double signal_coupling = 1.0;

    // [v4.trophics]
    int predation_enabled = 1;
    double bite_range_diameters = 1.45;
    double bite_rate = 6.5;
    double kin_mismatch_threshold = 0.18;
    double predation_efficiency = 0.72;
    double detritus_fraction = 0.18;
    double armor_damage_reduction = 0.88;
    double armor_maint = 0.22;
    double bite_maint = 0.18;
    double armor_uptake_penalty = 0.55;
    double bite_uptake_penalty = 0.68;
    double senescence_scale = 160.0;
    double senescence_max_mult = 8.0;

    // [v4.epigenetics]
    int epi_enabled = 1;
    double epi_state_rate = 0.25;
    double epi_mod_strength = 1.10;
    double hippo_crowding_limit = 6.5;
    int oriented_budding = 1;
    double budding_offset_diameters = 0.95;
    double asymmetric_kick = 0.25;

    // [v4.ambient]
    int ambient_enabled = 1;
    double ambient_power_area = 0.42;
    int bloom_count = 24;
    double bloom_radius = 18.0;
    double bloom_speed = 1.8;
    double bloom_bg_frac = 0.04;
    double ambient_purity = 0.45;
    double canopy_shading = 0.08;

    // [v4.morphogens]
    int morph_enabled = 1;
    double morph_diff_fast = 2.5;
    double morph_decay_fast = 1.2;
    double morph_diff_slow = 18.0;
    double morph_decay_slow = 0.25;
    double morph_sec_rate = 2.0;
    double morph_sec_cost = 0.008;

    // [v4.environment]
    double wall_restitution = 0.35;

    // [v4.mutation]
    double mut_weight_prob = 0.015;
    double mut_weight_std = 0.14;
    double mut_trait_std = 0.10;
    double mut_ereg_prob = 0.12;

    // [v4.visual]
    double visual_cell_radius = 0.50;
    int color_mode = 0; // 0=expressed, 1=genome, 2=lineage, 3=trophic
};

// Minimal canonical TOML parser for embedded Checkpoint v6 config
static inline std::string trim_ws(const std::string& s) {
    size_t a = s.find_first_not_of(" \t\r\n");
    if (a == std::string::npos) return "";
    size_t b = s.find_last_not_of(" \t\r\n");
    return s.substr(a, b - a + 1);
}

static inline std::string unquote_toml(const std::string& s) {
    std::string t = trim_ws(s);
    if (t.size() >= 2 && t.front() == '"' && t.back() == '"') {
        return t.substr(1, t.size() - 2);
    }
    return t;
}

static inline V4SimConfig parse_v4_toml(const std::string& toml) {
    V4SimConfig c{};
    uint32_t tick_num = 1, tick_den = 32;
    double cooldown_sec = 0.45;
    std::string section;
    std::istringstream iss(toml);
    std::string line;
    while (std::getline(iss, line)) {
        // Strip comments outside quotes
        bool in_q = false;
        for (size_t i = 0; i < line.size(); ++i) {
            if (line[i] == '"') in_q = !in_q;
            else if (line[i] == '#' && !in_q) { line.resize(i); break; }
        }
        line = trim_ws(line);
        if (line.empty()) continue;
        if (line.front() == '[' && line.back() == ']') {
            section = trim_ws(line.substr(1, line.size() - 2));
            continue;
        }
        size_t eq = line.find('=');
        if (eq == std::string::npos) continue;
        std::string key = trim_ws(line.substr(0, eq));
        std::string val = trim_ws(line.substr(eq + 1));
        std::string full = section.empty() ? key : (section + "." + key);
        auto as_d = [&]() { return std::stod(val); };
        auto as_u = [&]() { return std::stoull(val); };
        auto as_b = [&]() { return val == "true" ? 1 : 0; };

        if (full == "seed") c.seed = as_u();
        else if (full == "model") {
            std::string m = unquote_toml(val);
            if (m == "field-ecology-v4-chemistry-only") c.variant = 1;
            else if (m == "field-ecology-v4-fresh-offspring") c.variant = 2;
            else if (m == "field-ecology-v4-fixed-controller") c.variant = 3;
            else c.variant = 0;
        }
        else if (full == "world.width") c.world_w = as_d();
        else if (full == "world.height") c.world_h = as_d();
        else if (full == "world.grid_width") c.gx = int(as_u());
        else if (full == "world.grid_height") c.gy = int(as_u());
        else if (full == "world.tick_numerator") tick_num = uint32_t(as_u());
        else if (full == "world.tick_denominator") tick_den = uint32_t(as_u());
        else if (full == "world.diffusion") c.conserved_diffusion = as_d();
        else if (full == "world.decay_per_second") c.conserved_decay = as_d();
        else if (full == "population.maximum_count") c.max_pop = uint32_t(as_u());
        else if (full == "chemistry.uptake_capacity_per_second") c.uptake_cap = as_d();
        else if (full == "chemistry.uptake_half_saturation_density") c.uptake_half_sat = as_d();
        else if (full == "sensors.internal_energy_scale") c.internal_energy_scale = as_d();
        else if (full == "costs.basal_energy_per_second") c.basal_cost = as_d();
        else if (full == "costs.neural_energy_per_parameter_evaluation") c.neural_param_cost = as_d();
        else if (full == "costs.birth_energy") c.birth_energy = as_d();
        else if (full == "reproduction.maximum_attempt_rate_per_second") c.repro_max_rate = as_d();
        else if (full == "reproduction.minimum_parent_energy_before_attempt") c.min_parent_e_attempt = as_d();
        else if (full == "reproduction.minimum_child_energy") c.min_child_e = as_d();
        else if (full == "reproduction.minimum_parent_energy_after_split") c.min_parent_e_after = as_d();
        else if (full == "reproduction.cooldown_seconds") cooldown_sec = as_d();
        else if (full == "death.residual_energy_recycle_fraction") c.corpse_recycle_frac = as_d();
        // [v4.mechanics]
        else if (full == "v4.mechanics.cell_radius") c.cell_radius = as_d();
        else if (full == "v4.mechanics.drag_per_second") c.drag_per_second = as_d();
        else if (full == "v4.mechanics.max_acceleration") c.max_acceleration = as_d();
        else if (full == "v4.mechanics.max_speed") c.max_speed = as_d();
        else if (full == "v4.mechanics.lateral_thrust_ratio") c.lateral_thrust_ratio = as_d();
        else if (full == "v4.mechanics.turn_rate_limit") c.turn_rate_limit = as_d();
        else if (full == "v4.mechanics.hard_core_stiffness") c.hard_core_stiffness = as_d();
        else if (full == "v4.mechanics.viscous_coupling") c.viscous_coupling = as_d();
        else if (full == "v4.mechanics.contractile_gain") c.contractile_gain = as_d();
        else if (full == "v4.mechanics.shear_crawl_gain") c.shear_crawl_gain = as_d();
        else if (full == "v4.mechanics.active_work_cost") c.active_work_cost = as_d();
        // [v4.adhesion]
        else if (full == "v4.adhesion.enabled") c.adhesion_enabled = as_b();
        else if (full == "v4.adhesion.range_diameters") c.adhesion_range_diameters = as_d();
        else if (full == "v4.adhesion.stiffness") c.adhesion_stiffness = as_d();
        else if (full == "v4.adhesion.cadherin_threshold") c.cadherin_threshold = as_d();
        else if (full == "v4.adhesion.pcp_enabled") c.pcp_enabled = as_b();
        else if (full == "v4.adhesion.pcp_torque_rate") c.pcp_torque_rate = as_d();
        else if (full == "v4.adhesion.max_wedge") c.max_wedge = as_d();
        else if (full == "v4.adhesion.base_adhesion_init") c.base_adhesion_init = as_d();
        // [v4.gap_junctions]
        else if (full == "v4.gap_junctions.enabled") c.gap_enabled = as_b();
        else if (full == "v4.gap_junctions.conductance_per_second") c.gap_conductance = as_d();
        else if (full == "v4.gap_junctions.max_transfer_fraction") c.gap_max_frac = as_d();
        else if (full == "v4.gap_junctions.conduction_loss_fraction") c.gap_loss_frac = as_d();
        else if (full == "v4.gap_junctions.signal_coupling") c.signal_coupling = as_d();
        // [v4.trophics]
        else if (full == "v4.trophics.predation_enabled") c.predation_enabled = as_b();
        else if (full == "v4.trophics.bite_range_diameters") c.bite_range_diameters = as_d();
        else if (full == "v4.trophics.bite_rate_per_second") c.bite_rate = as_d();
        else if (full == "v4.trophics.kin_mismatch_threshold") c.kin_mismatch_threshold = as_d();
        else if (full == "v4.trophics.predation_efficiency") c.predation_efficiency = as_d();
        else if (full == "v4.trophics.detritus_fraction") c.detritus_fraction = as_d();
        else if (full == "v4.trophics.armor_damage_reduction") c.armor_damage_reduction = as_d();
        else if (full == "v4.trophics.armor_maintenance_per_second") c.armor_maint = as_d();
        else if (full == "v4.trophics.bite_maintenance_per_second") c.bite_maint = as_d();
        else if (full == "v4.trophics.armor_uptake_penalty") c.armor_uptake_penalty = as_d();
        else if (full == "v4.trophics.bite_uptake_penalty") c.bite_uptake_penalty = as_d();
        else if (full == "v4.trophics.senescence_scale_seconds") c.senescence_scale = as_d();
        else if (full == "v4.trophics.senescence_max_multiplier") c.senescence_max_mult = as_d();
        // [v4.epigenetics]
        else if (full == "v4.epigenetics.enabled") c.epi_enabled = as_b();
        else if (full == "v4.epigenetics.state_update_rate") c.epi_state_rate = as_d();
        else if (full == "v4.epigenetics.modulation_strength") c.epi_mod_strength = as_d();
        else if (full == "v4.epigenetics.hippo_crowding_limit") c.hippo_crowding_limit = as_d();
        else if (full == "v4.epigenetics.oriented_budding") c.oriented_budding = as_b();
        else if (full == "v4.epigenetics.budding_offset_diameters") c.budding_offset_diameters = as_d();
        else if (full == "v4.epigenetics.asymmetric_division_kick") c.asymmetric_kick = as_d();
        // [v4.ambient]
        else if (full == "v4.ambient.enabled") c.ambient_enabled = as_b();
        else if (full == "v4.ambient.power_per_area") c.ambient_power_area = as_d();
        else if (full == "v4.ambient.bloom_count") c.bloom_count = int(as_u());
        else if (full == "v4.ambient.bloom_radius") c.bloom_radius = as_d();
        else if (full == "v4.ambient.bloom_speed") c.bloom_speed = as_d();
        else if (full == "v4.ambient.bloom_background_fraction") c.bloom_bg_frac = as_d();
        else if (full == "v4.ambient.chemical_purity") c.ambient_purity = as_d();
        else if (full == "v4.ambient.canopy_shading") c.canopy_shading = as_d();
        // [v4.morphogens]
        else if (full == "v4.morphogens.enabled") c.morph_enabled = as_b();
        else if (full == "v4.morphogens.diffusion_fast") c.morph_diff_fast = as_d();
        else if (full == "v4.morphogens.decay_fast") c.morph_decay_fast = as_d();
        else if (full == "v4.morphogens.diffusion_slow") c.morph_diff_slow = as_d();
        else if (full == "v4.morphogens.decay_slow") c.morph_decay_slow = as_d();
        else if (full == "v4.morphogens.secretion_rate") c.morph_sec_rate = as_d();
        else if (full == "v4.morphogens.secretion_cost") c.morph_sec_cost = as_d();
        // [v4.environment]
        else if (full == "v4.environment.wall_restitution") c.wall_restitution = as_d();
        // [v4.mutation]
        else if (full == "v4.mutation.weight_probability") c.mut_weight_prob = as_d();
        else if (full == "v4.mutation.weight_std") c.mut_weight_std = as_d();
        else if (full == "v4.mutation.trait_std") c.mut_trait_std = as_d();
        else if (full == "v4.mutation.ereg_probability") c.mut_ereg_prob = as_d();
        // [v4.visual]
        else if (full == "v4.visual.cell_radius_world_units") c.visual_cell_radius = as_d();
        else if (full == "v4.visual.color_mode") {
            std::string cm = unquote_toml(val);
            if (cm == "genome") c.color_mode = 1;
            else if (cm == "lineage") c.color_mode = 2;
            else if (cm == "trophic") c.color_mode = 3;
            else c.color_mode = 0;
        }
    }
    c.dt = double(tick_num) / double(std::max<uint32_t>(1u, tick_den));
    c.cooldown_ticks = uint64_t(std::max<long long>(0LL, std::llround(cooldown_sec / c.dt)));
    return c;
}

static inline std::vector<V4BloomDev> build_host_blooms(const V4SimConfig& cfg) {
    std::vector<V4BloomDev> out;
    if (cfg.bloom_count <= 0) return out;
    out.reserve(size_t(cfg.bloom_count));
    double speed = std::max(0.0, cfg.bloom_speed);
    for (int i = 0; i < cfg.bloom_count; ++i) {
        auto w0 = host_philox4x64_10(cfg.seed, STREAM_SRC_PLACE, uint64_t(i), 0ULL, LANE_AFF_0, 0ULL);
        auto w1 = host_philox4x64_10(cfg.seed, STREAM_SRC_CHEM,  uint64_t(i), 1ULL, LANE_AFF_0, 0ULL);
        V4BloomDev b{};
        b.ox = host_half_open_unit(w0[0]) * cfg.world_w;
        b.oy = host_half_open_unit(w0[1]) * cfg.world_h;
        double ang = host_half_open_unit(w0[2]) * V4_TAU;
        b.vx = speed * std::cos(ang);
        b.vy = speed * std::sin(ang);
        double n2 = 0.0;
        for (int k = 0; k < 4; ++k) {
            b.dir[k] = host_half_open_unit(w1[k]) * 2.0 - 1.0;
            n2 += b.dir[k] * b.dir[k];
        }
        if (n2 > 1e-12) {
            double inv = 1.0 / std::sqrt(n2);
            for (int k = 0; k < 4; ++k) b.dir[k] *= inv;
        } else {
            b.dir[0] = 1.0;
        }
        out.push_back(b);
    }
    return out;
}

// ---------------------------------------------------------------------------
// Checkpoint v6 (`FLV4CK06`) Host Representation & Exact Reader / Writer
// ---------------------------------------------------------------------------
struct V4HostOrganism {
    uint64_t id, lineage, age_ticks, cooldown_until;
    double px, py, vx, vy, heading, energy, prev_energy;
    float rec[4], c_eff[4], c_base[4], epi_kick[4];
    float traits[4]; // hetero, base_pol, base_wedge, base_adh
    float eff[8];    // adh, con, shear, armor, bite, pol, wedge, contacts
    std::vector<uint16_t> weights_f16;
};

struct V4HostCheckpoint {
    uint64_t seed = 0, tick = 0, next_org_id = 1;
    uint32_t hidden_width = 16, params_per_org = 752;
    uint32_t gw = 0, gh = 0;
    std::string config_toml;
    V4SimConfig cfg;
    std::vector<float> field_planes; // 8 * gw * gh
    std::vector<V4HostOrganism> orgs;
};

template <typename T>
static inline T rd_le(const uint8_t* p) {
    T v{};
    std::memcpy(&v, p, sizeof(T));
    return v;
}

template <typename T>
static inline void wr_le(std::vector<uint8_t>& buf, T v) {
    uint8_t tmp[sizeof(T)];
    std::memcpy(tmp, &v, sizeof(T));
    buf.insert(buf.end(), tmp, tmp + sizeof(T));
}

static inline V4HostCheckpoint read_checkpoint_v6(const std::string& path) {
    std::ifstream f(path, std::ios::binary | std::ios::ate);
    if (!f) throw std::runtime_error("failed to open v6 checkpoint: " + path);
    size_t fsz = size_t(f.tellg());
    f.seekg(0, std::ios::beg);
    std::vector<uint8_t> raw(fsz);
    if (fsz > 0 && !f.read(reinterpret_cast<char*>(raw.data()), std::streamsize(fsz))) {
        throw std::runtime_error("failed to read v6 checkpoint: " + path);
    }
    if (raw.size() < 60 || std::memcmp(raw.data(), "FLV4CK06", 8) != 0) {
        throw std::runtime_error("invalid FLV4CK06 checkpoint magic");
    }
    uint32_t ver = rd_le<uint32_t>(raw.data() + 8);
    if (ver != V4_CKPT_VERSION) {
        throw std::runtime_error("unsupported FLV4CK06 checkpoint version");
    }
    V4HostCheckpoint ck{};
    ck.seed           = rd_le<uint64_t>(raw.data() + 12);
    ck.tick           = rd_le<uint64_t>(raw.data() + 20);
    ck.next_org_id    = rd_le<uint64_t>(raw.data() + 28);
    ck.hidden_width   = rd_le<uint32_t>(raw.data() + 36);
    ck.params_per_org = rd_le<uint32_t>(raw.data() + 40);
    uint32_t n_orgs   = rd_le<uint32_t>(raw.data() + 44);
    ck.gw             = rd_le<uint32_t>(raw.data() + 48);
    ck.gh             = rd_le<uint32_t>(raw.data() + 52);
    uint32_t toml_len = rd_le<uint32_t>(raw.data() + 56);

    size_t cur = 60;
    if (cur + toml_len > raw.size()) throw std::runtime_error("truncated config TOML");
    ck.config_toml.assign(reinterpret_cast<const char*>(raw.data() + cur), toml_len);
    cur += toml_len;
    ck.cfg = parse_v4_toml(ck.config_toml);
    ck.cfg.hidden_width = int(ck.hidden_width);
    ck.cfg.params_per_org = int(ck.params_per_org);

    size_t field_elems = size_t(V4_PLANES) * size_t(ck.gw) * size_t(ck.gh);
    size_t field_bytes = field_elems * sizeof(float);
    if (cur + field_bytes > raw.size()) throw std::runtime_error("truncated field planes");
    ck.field_planes.resize(field_elems);
    std::memcpy(ck.field_planes.data(), raw.data() + cur, field_bytes);
    cur += field_bytes;

    // Validate exact organism byte count BEFORE allocating (OOM-safe)
    size_t org_stride = 200 + size_t(ck.params_per_org) * 2;
    size_t expected_org_bytes = size_t(n_orgs) * org_stride;
    if (raw.size() - cur != expected_org_bytes) {
        throw std::runtime_error("organism payload byte length mismatch in FLV4CK06");
    }

    ck.orgs.resize(n_orgs);
    for (uint32_t i = 0; i < n_orgs; ++i) {
        const uint8_t* p = raw.data() + cur;
        V4HostOrganism& o = ck.orgs[i];
        o.id             = rd_le<uint64_t>(p + 0);
        o.lineage        = rd_le<uint64_t>(p + 8);
        o.age_ticks      = rd_le<uint64_t>(p + 16);
        o.cooldown_until = rd_le<uint64_t>(p + 24);
        o.px             = rd_le<double>(p + 32);
        o.py             = rd_le<double>(p + 40);
        o.vx             = rd_le<double>(p + 48);
        o.vy             = rd_le<double>(p + 56);
        o.heading        = rd_le<double>(p + 64);
        o.energy         = rd_le<double>(p + 72);
        o.prev_energy    = rd_le<double>(p + 80);
        std::memcpy(o.rec,      p + 88,  16);
        std::memcpy(o.c_eff,    p + 104, 16);
        std::memcpy(o.c_base,   p + 120, 16);
        std::memcpy(o.epi_kick, p + 136, 16);
        std::memcpy(o.traits,   p + 152, 16);
        std::memcpy(o.eff,      p + 168, 32);
        o.weights_f16.resize(ck.params_per_org);
        std::memcpy(o.weights_f16.data(), p + 200, size_t(ck.params_per_org) * 2);
        cur += org_stride;
    }
    return ck;
}

static inline void write_checkpoint_v6(const std::string& path, const V4HostCheckpoint& ck) {
    size_t org_stride = 200 + size_t(ck.params_per_org) * 2;
    std::vector<uint8_t> out;
    out.reserve(60 + ck.config_toml.size() + ck.field_planes.size() * 4 + ck.orgs.size() * org_stride);
    const char magic[8] = {'F','L','V','4','C','K','0','6'};
    out.insert(out.end(), magic, magic + 8);
    wr_le<uint32_t>(out, V4_CKPT_VERSION);
    wr_le<uint64_t>(out, ck.seed);
    wr_le<uint64_t>(out, ck.tick);
    wr_le<uint64_t>(out, ck.next_org_id);
    wr_le<uint32_t>(out, ck.hidden_width);
    wr_le<uint32_t>(out, ck.params_per_org);
    wr_le<uint32_t>(out, uint32_t(ck.orgs.size()));
    wr_le<uint32_t>(out, ck.gw);
    wr_le<uint32_t>(out, ck.gh);
    wr_le<uint32_t>(out, uint32_t(ck.config_toml.size()));
    out.insert(out.end(), ck.config_toml.begin(), ck.config_toml.end());

    const uint8_t* fp = reinterpret_cast<const uint8_t*>(ck.field_planes.data());
    out.insert(out.end(), fp, fp + ck.field_planes.size() * 4);

    for (const auto& o : ck.orgs) {
        wr_le<uint64_t>(out, o.id);
        wr_le<uint64_t>(out, o.lineage);
        wr_le<uint64_t>(out, o.age_ticks);
        wr_le<uint64_t>(out, o.cooldown_until);
        wr_le<double>(out, o.px);
        wr_le<double>(out, o.py);
        wr_le<double>(out, o.vx);
        wr_le<double>(out, o.vy);
        wr_le<double>(out, o.heading);
        wr_le<double>(out, o.energy);
        wr_le<double>(out, o.prev_energy);
        const uint8_t* fptr;
        fptr = reinterpret_cast<const uint8_t*>(o.rec);      out.insert(out.end(), fptr, fptr + 16);
        fptr = reinterpret_cast<const uint8_t*>(o.c_eff);    out.insert(out.end(), fptr, fptr + 16);
        fptr = reinterpret_cast<const uint8_t*>(o.c_base);   out.insert(out.end(), fptr, fptr + 16);
        fptr = reinterpret_cast<const uint8_t*>(o.epi_kick); out.insert(out.end(), fptr, fptr + 16);
        fptr = reinterpret_cast<const uint8_t*>(o.traits);   out.insert(out.end(), fptr, fptr + 16);
        fptr = reinterpret_cast<const uint8_t*>(o.eff);      out.insert(out.end(), fptr, fptr + 32);
        fptr = reinterpret_cast<const uint8_t*>(o.weights_f16.data());
        out.insert(out.end(), fptr, fptr + size_t(ck.params_per_org) * 2);
    }

    std::ofstream f(path, std::ios::binary | std::ios::trunc);
    if (!f) throw std::runtime_error("failed to create v6 checkpoint: " + path);
    f.write(reinterpret_cast<const char*>(out.data()), std::streamsize(out.size()));
    if (!f) throw std::runtime_error("failed to write v6 checkpoint: " + path);
}

// ---------------------------------------------------------------------------
// Organic RGB color mapping & `.v4epoch` (`FLV4EP06`) Exporter (sorted by id)
// ---------------------------------------------------------------------------
static inline void hsl_to_rgb_v4(double h, double s, double l, float rgb[3]) {
    double c = (1.0 - std::abs(2.0 * l - 1.0)) * s;
    double hp = std::fmod(h * 6.0, 6.0);
    if (hp < 0.0) hp += 6.0;
    double x = c * (1.0 - std::abs(std::fmod(hp, 2.0) - 1.0));
    double r1 = 0, g1 = 0, b1 = 0;
    if (hp < 1.0)      { r1 = c; g1 = x; }
    else if (hp < 2.0) { r1 = x; g1 = c; }
    else if (hp < 3.0) { g1 = c; b1 = x; }
    else if (hp < 4.0) { g1 = x; b1 = c; }
    else if (hp < 5.0) { r1 = x; b1 = c; }
    else               { r1 = c; b1 = x; }
    double m = l - 0.5 * c;
    rgb[0] = float(std::min(1.0, std::max(0.0, r1 + m)));
    rgb[1] = float(std::min(1.0, std::max(0.0, g1 + m)));
    rgb[2] = float(std::min(1.0, std::max(0.0, b1 + m)));
}

static inline void v4_color_rgb(
    const float c_eff[4], const float c_base[4],
    float armor, float bite, float energy_norm, uint16_t lineage_slot,
    int color_mode, float rgb[3]
) {
    if (color_mode == 2) {
        double hue = std::fmod(double(lineage_slot) * 0.618033988749895, 1.0);
        if (hue < 0.0) hue += 1.0;
        hsl_to_rgb_v4(hue, 0.82, 0.42 + 0.24 * double(energy_norm), rgb);
    } else if (color_mode == 3) {
        // Contrast-stretched trophic anatomy matching Rust `flife-render::v4_organism_rgb`.
        float arm = std::min(1.0f, std::max(0.0f, (armor - 0.12f) / 0.55f));
        float b = std::min(1.0f, std::max(0.0f, (bite - 0.12f) / 0.55f));
        float aut = std::min(1.0f, std::max(0.0f, (1.0f - arm) * (1.0f - b)));
        float boost = 0.50f + 0.50f * std::min(1.0f, std::max(0.0f, energy_norm));
        rgb[0] = std::min(1.0f, std::max(0.0f, (0.08f * aut + 0.28f * arm + 1.05f * b) * boost));
        rgb[1] = std::min(1.0f, std::max(0.0f, (0.88f * aut + 0.72f * arm + 0.24f * b) * boost));
        rgb[2] = std::min(1.0f, std::max(0.0f, (0.42f * aut + 1.05f * arm + 0.08f * b) * boost));
    } else {
        const float* c = (color_mode == 1) ? c_base : c_eff;
        double ang = std::atan2(double(c[1]), double(c[0]));
        if (ang < 0.0) ang += V4_TAU;
        double hue = ang / V4_TAU;
        double ivory = std::min(1.0, std::max(0.0, (double(c[2]) - 0.35) / 0.65));
        double sat = std::min(0.96, std::max(0.20, 0.90 - 0.62 * ivory));
        double en = std::min(1.0, std::max(0.0, double(energy_norm)));
        double lit = std::min(0.88, std::max(0.22, 0.40 + 0.20 * en + 0.22 * ivory + 0.08 * double(c[3])));
        hsl_to_rgb_v4(hue, sat, lit, rgb);
        float ag = 0.14f * std::min(1.0f, std::max(0.0f, armor));
        float bw = 0.16f * std::min(1.0f, std::max(0.0f, bite));
        rgb[0] = std::min(1.0f, std::max(0.0f, rgb[0] + ag + bw));
        rgb[1] = std::min(1.0f, std::max(0.0f, rgb[1] + ag * 0.95f - bw * 0.15f));
        rgb[2] = std::min(1.0f, std::max(0.0f, rgb[2] + ag * 1.10f - bw * 0.25f));
    }
}

struct V4EpochRow {
    uint64_t id;
    float x, y, heading, energy_norm;
    float rgb[3];
    float h0;
    uint16_t lineage_slot;
};

static inline void write_v4_epoch_file(
    const std::string& path,
    uint64_t tick,
    const V4SimConfig& cfg,
    std::vector<V4EpochRow>& rows,
    const float* field_planes
) {
    // Canonical deterministic order by ascending OrganismId
    std::sort(rows.begin(), rows.end(), [](const V4EpochRow& a, const V4EpochRow& b) {
        return a.id < b.id;
    });
    size_t grid_n = size_t(cfg.gx) * size_t(cfg.gy);
    std::vector<uint8_t> out;
    out.reserve(48 + rows.size() * 34 + grid_n * 16);
    const char magic[8] = {'F','L','V','4','E','P','0','6'};
    out.insert(out.end(), magic, magic + 8);
    wr_le<uint64_t>(out, tick);
    wr_le<double>(out, cfg.world_w);
    wr_le<double>(out, cfg.world_h);
    wr_le<uint32_t>(out, uint32_t(cfg.gx));
    wr_le<uint32_t>(out, uint32_t(cfg.gy));
    wr_le<float>(out, float(cfg.visual_cell_radius));
    wr_le<uint32_t>(out, uint32_t(rows.size()));
    for (const auto& r : rows) {
        wr_le<float>(out, r.x);
        wr_le<float>(out, r.y);
        wr_le<float>(out, r.heading);
        wr_le<float>(out, r.energy_norm);
        wr_le<float>(out, r.rgb[0]);
        wr_le<float>(out, r.rgb[1]);
        wr_le<float>(out, r.rgb[2]);
        wr_le<float>(out, r.h0);
        wr_le<uint16_t>(out, r.lineage_slot);
    }
    auto append_plane = [&](int plane_idx) {
        const uint8_t* p = reinterpret_cast<const uint8_t*>(field_planes + size_t(plane_idx) * grid_n);
        out.insert(out.end(), p, p + grid_n * 4);
    };
    append_plane(PLANE_ENERGY);
    append_plane(PLANE_BARRIER);
    append_plane(PLANE_MORPH0);
    append_plane(PLANE_MORPH0 + 1);

    std::ofstream f(path, std::ios::binary | std::ios::trunc);
    if (!f) throw std::runtime_error("failed to create .v4epoch: " + path);
    f.write(reinterpret_cast<const char*>(out.data()), std::streamsize(out.size()));
    if (!f) throw std::runtime_error("failed to write .v4epoch: " + path);
}
