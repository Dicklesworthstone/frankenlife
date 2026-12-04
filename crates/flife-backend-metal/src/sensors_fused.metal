// FrankenLife's fused GPU-resident Phase-3 sensor pyramid, bilinear sampler,
// F32 controller-input encoder, and F64 motion-acceleration dot product
// (flife-ksj / Gate G7).
//
// Five-stage low-register AoS-32 pipeline (all in ONE Metal command buffer,
// multi-shard compatible via per-shard `[shard_count, job_base, row, slot...]`):
// 1. `field_transpose_moments_aos`: 32x32 tiled transpose -> [cells][32] (~0.27 ms).
// 2. `pyramid_first_aos` / `pyramid_next_aos`: 1 SIMD-group/coarse cell (~0.75 ms).
// 3. `sensor_prep_energy` (per shard): 1 thread per organism computes wrapped
//    corners, energy sample, intrinsics, `regularized` NR prep, plane-0
//    `inputs_out`, and `acc0`. Writes compact 36-word `prep` at `job_base + id`.
// 4. `sensor_moments` (per shard): 1 SIMD-group (32 active lanes) per organism
//    reads coalesced 128 B moment lines, writes `inputs_out[1..33, 34..66, 67..99]`
//    and per-lane `prod_xy` at `job_base + group`.
// 5. `sensor_reduce_accel` (once globally): 2 threads/org exact left-to-right
//    32-step `d_add` reduction writing `accel_out[row]`.

constant d64 SF_QUARTER = 0x3FD0000000000000ul;
constant d64 SF_HALF = 0x3FE0000000000000ul;
constant d64 SF_TANH_SAT = 0x40220A3D70A3D70Aul;   // 9.02: 1 - tanh(9.02) < 0.49 ULP(1.0f) -> exact +/-1.0f
constant d64 SF_TANH_TINY = 0x3EF0000000000000ul;  // 2^-16
constant d64 SF_TANH_SUBN = 0x3810000000000000ul;  // 2^-126
constant d64 SF_TANH_RAT = 0x4002000000000000ul;   // 2.25

constant uint SF_PLANES = 33u;
constant uint SF_INPUT_WIDTH = 104u;
constant uint SF_DYNAMIC_WORDS = 14u;
constant uint SF_TRAIT_WORDS = 134u;
constant uint SF_SENSE_JOBS_HEADER = 2u;
constant uint SF_JOB_WORDS = 2u;
constant uint SF_PREP_WORDS = 36u;
constant uint SF_HEADER = 28u;
constant uint SF_LEVEL = 10u;

// Per-row `prep` buffer layout (36 u32 words = 144 bytes):
// [0]  status (0 = ok, 1 = fault/deferred)
// [1]  level
// [2]  blends
// [3]  reg_eb (as uint)
// [4]  lx0, [5] lx1, [6] ly0, [7] ly1
// [8]  hx0, [9] hx1, [10] hy0, [11] hy1
// [12..14] lfx, [14..16] lfy
// [16..18] hfx, [18..20] hfy
// [20..22] blend_t
// [22..24] density_x, [24..26] density_y
// [26..28] reg_sb, [28..30] reg_r1
// [30..32] acc0_x, [32..34] acc0_y
// [34]     trait_slot
// [35]     reserved

static inline d64 sf_word(device const uint *words, uint at) {
    return (ulong(words[at + 1u]) << 32) | ulong(words[at]);
}

static inline void sf_store(device uint *words, uint at, d64 value) {
    words[at] = uint(value & 0xFFFFFFFFul);
    words[at + 1u] = uint(value >> 32);
}

static inline d64 sf_quarter(d64 x) {
    int e = d_exp(x);
    if (e >= 3 && e < 0x7FF) {
        return x - (2ul << 52);
    }
    return d_mul(SF_QUARTER, x);
}

static inline d64 sf_quarter_sum(d64 a, d64 b, d64 c, d64 d) {
    return sf_quarter(d_add(d_add(a, b), d_add(c, d)));
}

static inline d64 sf_scale_pow2_or_fault(d64 value, uint mode, d64 op, thread uint &fault) {
    if (mode == 0u) {
        return value;
    }
    if (mode == 1u) {
        return d_mul(value, op);
    }
    fault = 1u;
    return 0ul;
}

static inline bool sf_finite_nonneg(d64 x) {
    return d_finite(x) && (!d_sign(x) || (x << 1) == 0ul);
}

struct sf_div_prep {
    int eb;
    ulong sb;
    ulong r1;
};

static inline sf_div_prep sf_prep_pos_div(d64 b) {
    int eb = d_exp(b);
    ulong sb = d_frac(b);
    if (eb == 0) {
        norm_subnormal(eb, sb);
    }
    sb |= D_HIDDEN;
    ulong r0 = ulong(as_type<float>(0x78800000u) / float(sb));
    ulong p_hi = mulhi(r0, sb << 11);
    ulong r1 = mulhi(r0, (1ul << 62) - p_hi) << 3;
    sf_div_prep prep;
    prep.eb = eb;
    prep.sb = sb;
    prep.r1 = r1;
    return prep;
}

static inline d64 sf_div_precomp(d64 a, sf_div_prep p) {
    bool sz = d_sign(a);
    int ea = d_exp(a);
    ulong sa = d_frac(a);
    if (ea == 0x7FF) {
        return D_QNAN;
    }
    if (ea == 0) {
        if (sa == 0ul) {
            return d_pack(sz, 0, 0ul);
        }
        norm_subnormal(ea, sa);
    }
    int ez = ea - p.eb + 0x3FE;
    sa |= D_HIDDEN;
    if (sa < p.sb) {
        ez -= 1;
        sa <<= 1;
    }
    ulong q = mulhi(sa << 3, p.r1);
    ulong a_hi = sa >> 11;
    ulong a_lo = sa << 53;
    ulong qb_hi = mulhi(q, p.sb);
    ulong qb_lo = q * p.sb;
    if (a_hi > qb_hi || (a_hi == qb_hi && a_lo >= qb_lo)) {
        ulong rem = a_lo - qb_lo;
        q += mulhi(rem, p.r1) >> 50;
    } else {
        ulong mag = qb_lo - a_lo;
        q -= (mulhi(mag, p.r1) >> 50) + 1ul;
    }
    long srem = long(a_lo - q * p.sb);
    while (srem < 0l) {
        q -= 1ul;
        srem += long(p.sb);
    }
    while (ulong(srem) >= p.sb) {
        q += 1ul;
        srem -= long(p.sb);
    }
    ulong sig = (q << 9) | ulong(srem != 0l);
    return round_pack(sz, ez, sig);
}

// ---------------------------------------------------------------------------
// Hardware F32 float-float (`ff`, ~48-bit) tanh(d64) -> f32 with exact
// GUARD = 2^-38 midpoint check (defers rare ties to CPU reference).
// ---------------------------------------------------------------------------

struct sf_ff {
    float hi;
    float lo;
};

static inline sf_ff sf_ff_make(float hi, float lo) {
    sf_ff r;
    r.hi = hi;
    r.lo = lo;
    return r;
}

static inline sf_ff sf_two_sum(float a, float b) {
    float s = a + b;
    float bb = s - a;
    float e = (a - (s - bb)) + (b - bb);
    return sf_ff_make(s, e);
}

static inline sf_ff sf_quick_two_sum(float a, float b) {
    float s = a + b;
    float e = b - (s - a);
    return sf_ff_make(s, e);
}

static inline sf_ff sf_two_prod(float a, float b) {
    float p = a * b;
    float e = fma(a, b, -p);
    return sf_ff_make(p, e);
}

static inline sf_ff sf_ff_add(sf_ff a, sf_ff b) {
    sf_ff s = sf_two_sum(a.hi, b.hi);
    sf_ff t = sf_two_sum(a.lo, b.lo);
    s.lo = s.lo + t.hi;
    s = sf_quick_two_sum(s.hi, s.lo);
    s.lo = s.lo + t.lo;
    return sf_quick_two_sum(s.hi, s.lo);
}

static inline sf_ff sf_ff_neg(sf_ff a) {
    return sf_ff_make(-a.hi, -a.lo);
}

static inline sf_ff sf_ff_mul(sf_ff a, sf_ff b) {
    sf_ff p = sf_two_prod(a.hi, b.hi);
    float cross = a.hi * b.lo;
    cross = cross + a.lo * b.hi;
    p.lo = p.lo + cross;
    return sf_quick_two_sum(p.hi, p.lo);
}

static inline sf_ff sf_ff_add_f32(sf_ff a, float b) {
    sf_ff s = sf_two_sum(a.hi, b);
    return sf_quick_two_sum(s.hi, s.lo + a.lo);
}

static inline sf_ff sf_ff_mul_f32(sf_ff a, float b) {
    sf_ff p = sf_two_prod(a.hi, b);
    return sf_quick_two_sum(p.hi, fma(a.lo, b, p.lo));
}

static inline sf_ff sf_ff_div2(sf_ff a, sf_ff b) {
    float q1 = a.hi / b.hi;
    sf_ff r = sf_ff_add(a, sf_ff_neg(sf_ff_mul_f32(b, q1)));
    float q2 = r.hi / b.hi;
    return sf_quick_two_sum(q1, q2);
}

constant float2 SF_RAT78_P[3] = {
    {as_type<float>(0x3E082820u), as_type<float>(0x319E91A0u)},
    {as_type<float>(0x3B5D2557u), as_type<float>(0xAEDA9135u)},
    {as_type<float>(0x378EE65Du), as_type<float>(0x2AEBDD9Eu)},
};
constant float2 SF_RAT78_Q[4] = {
    {as_type<float>(0x3EEEBEBBu), as_type<float>(0xB1B6CA20u)},
    {as_type<float>(0x3CD0AEF6u), as_type<float>(0xB049C80Du)},
    {as_type<float>(0x399F18B9u), as_type<float>(0x2CAB41CFu)},
    {as_type<float>(0x34F6C9E0u), as_type<float>(0x2866F77Cu)},
};
constant float2 SF_EXP_SERIES[14] = {
    {as_type<float>(0x3F800000u), as_type<float>(0x00000000u)},
    {as_type<float>(0xBF800000u), as_type<float>(0x00000000u)},
    {as_type<float>(0x3F000000u), as_type<float>(0x00000000u)},
    {as_type<float>(0xBE2AAAABu), as_type<float>(0x31AAAAABu)},
    {as_type<float>(0x3D2AAAABu), as_type<float>(0xB0AAAAABu)},
    {as_type<float>(0xBC088889u), as_type<float>(0x2FEEEEEFu)},
    {as_type<float>(0x3AB60B61u), as_type<float>(0xAE13E93Fu)},
    {as_type<float>(0xB9500D01u), as_type<float>(0x2C3FCBFDu)},
    {as_type<float>(0x37D00D01u), as_type<float>(0xAABFCBFDu)},
    {as_type<float>(0xB638EF1Du), as_type<float>(0xA92AD8E6u)},
    {as_type<float>(0x3493F27Eu), as_type<float>(0xA808760Au)},
    {as_type<float>(0xB2D7322Bu), as_type<float>(0xA5FEA89Cu)},
    {as_type<float>(0x310F76C7u), as_type<float>(0x24FF8D89u)},
    {as_type<float>(0xAF309231u), as_type<float>(0x22C5792Fu)},
};
constant float SF_LN2_1 = as_type<float>(0x3F317200u);
constant float SF_LN2_2 = as_type<float>(0x35BFBE8Eu);
constant float SF_LN2_3 = as_type<float>(0x29779ABDu);
constant float SF_INV_LN2 = as_type<float>(0x3FB8AA3Bu);
constant float SF_GUARD = as_type<float>(0x2C800000u);  // 2^-38

static sf_ff sf_tanh_rat78(sf_ff a) {
    sf_ff s = sf_ff_mul(a, a);
    sf_ff p = sf_ff_add(sf_ff_mul(sf_ff_make(SF_RAT78_P[2].x, SF_RAT78_P[2].y), s),
                        sf_ff_make(SF_RAT78_P[1].x, SF_RAT78_P[1].y));
    p = sf_ff_add(sf_ff_mul(p, s), sf_ff_make(SF_RAT78_P[0].x, SF_RAT78_P[0].y));
    p = sf_ff_add_f32(sf_ff_mul(p, s), 1.0f);

    sf_ff q = sf_ff_add(sf_ff_mul(sf_ff_make(SF_RAT78_Q[3].x, SF_RAT78_Q[3].y), s),
                        sf_ff_make(SF_RAT78_Q[2].x, SF_RAT78_Q[2].y));
    q = sf_ff_add(sf_ff_mul(q, s), sf_ff_make(SF_RAT78_Q[1].x, SF_RAT78_Q[1].y));
    q = sf_ff_add(sf_ff_mul(q, s), sf_ff_make(SF_RAT78_Q[0].x, SF_RAT78_Q[0].y));
    q = sf_ff_add_f32(sf_ff_mul(q, s), 1.0f);

    return sf_ff_div2(sf_ff_mul(p, a), q);
}

static sf_ff sf_tanh_exp(sf_ff a) {
    sf_ff t = sf_ff_make(a.hi + a.hi, a.lo + a.lo);
    float k = rint(t.hi * SF_INV_LN2);
    sf_ff r = sf_ff_add(sf_ff_make(t.hi - k * SF_LN2_1, t.lo),
                        sf_ff_neg(sf_two_prod(k, SF_LN2_2)));
    r = sf_ff_add_f32(r, -(k * SF_LN2_3));
    sf_ff acc = sf_ff_make(SF_EXP_SERIES[13].x, SF_EXP_SERIES[13].y);
    for (int n = 12; n >= 0; --n) {
        acc = sf_ff_add(sf_ff_mul(acc, r), sf_ff_make(SF_EXP_SERIES[n].x, SF_EXP_SERIES[n].y));
    }
    int shift = -int(k);
    sf_ff e = sf_ff_make(ldexp(acc.hi, shift), ldexp(acc.lo, shift));
    sf_ff fraction = sf_ff_div2(sf_ff_make(e.hi + e.hi, e.lo + e.lo), sf_ff_add_f32(e, 1.0f));
    return sf_ff_add_f32(sf_ff_neg(fraction), 1.0f);
}

static inline bool sf_settle(sf_ff v, thread float &out) {
    uint b = as_type<uint>(v.hi);
    float ulp = as_type<float>((b & 0x7F800000u) - (23u << 23));
    float above = 0.5f * ulp;
    float below = ((b & 0x007FFFFFu) == 0u) ? 0.25f * ulp : above;
    float margin = v.hi * SF_GUARD;
    out = v.hi;
    return (v.lo >= 0.0f) ? (v.lo + margin < above) : (margin - v.lo < below);
}

static float sf_tanh_fast_or_defer(d64 x, thread uint &fault) {
    if (!d_finite(x)) {
        fault = 1u;
        return 0.0f;
    }
    bool neg = d_sign(x);
    d64 a = x & ~D_SIGN;
    if (a == 0ul) {
        return neg ? -0.0f : 0.0f;
    }
    if (a >= SF_TANH_SAT) {
        return neg ? -1.0f : 1.0f;
    }
    if (a < SF_TANH_TINY) {
        if (a >= SF_TANH_SUBN) {
            uint frac29 = uint(a & 0x1FFFFFFFul);
            if (frac29 < 0x0FE00000u || frac29 > 0x10200000u) {
                return as_type<float>(d_to_f32_bits(x));
            }
        }
        return as_type<float>(d_to_f32_bits(d_tanh(x)));
    }
    float hi = as_type<float>(d_to_f32_bits(a));
    float lo = as_type<float>(d_to_f32_bits(d_sub(a, d_from_f32(hi))));
    sf_ff fa = sf_ff_make(hi, lo);
    float out;
    bool ok = (a <= SF_TANH_RAT) ? sf_settle(sf_tanh_rat78(fa), out)
                                 : sf_settle(sf_tanh_exp(fa), out);
    if (ok) {
        return neg ? -out : out;
    }
    return as_type<float>(d_to_f32_bits(d_tanh(x)));
}

// ---------------------------------------------------------------------------
// Kernel 1: Coalesced 32x32 shared-memory tiled transpose (~0.30 ms on 1024^2).
// Moments live in 16 disjoint 2-plane buffers (`m0..m15`) so host preupload
// copies all 17 field buffers (`energy` + `m0..m15`) concurrently across CPU
// workers with zero extra VRAM bytes.
// ---------------------------------------------------------------------------

kernel void field_transpose_moments_aos(
    device const uint *m0 [[buffer(0)]],
    device const uint *m1 [[buffer(1)]],
    device const uint *m2 [[buffer(2)]],
    device const uint *m3 [[buffer(3)]],
    device const uint *m4 [[buffer(4)]],
    device const uint *m5 [[buffer(5)]],
    device const uint *m6 [[buffer(6)]],
    device const uint *m7 [[buffer(7)]],
    device const uint *m8 [[buffer(8)]],
    device const uint *m9 [[buffer(9)]],
    device const uint *m10 [[buffer(10)]],
    device const uint *m11 [[buffer(11)]],
    device const uint *m12 [[buffer(12)]],
    device const uint *m13 [[buffer(13)]],
    device const uint *m14 [[buffer(14)]],
    device const uint *m15 [[buffer(15)]],
    device const uint *params [[buffer(16)]],
    device uint *moments_aos [[buffer(17)]],
    uint group [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]])
{
    uint cells = params[0];
    uint cell_base = group * 32u;
    uint lx = tid & 31u;
    uint ly = tid >> 5u;

    threadgroup uint tile[32][33];

    uint cell_in = cell_base + lx;
    if (cell_in < cells) {
        device const uint *band_lo =
            (ly == 0u) ? m0 :
            (ly == 1u) ? m2 :
            (ly == 2u) ? m4 :
            (ly == 3u) ? m6 :
            (ly == 4u) ? m8 :
            (ly == 5u) ? m10 :
            (ly == 6u) ? m12 : m14;
        device const uint *band_hi =
            (ly == 0u) ? m1 :
            (ly == 1u) ? m3 :
            (ly == 2u) ? m5 :
            (ly == 3u) ? m7 :
            (ly == 4u) ? m9 :
            (ly == 5u) ? m11 :
            (ly == 6u) ? m13 : m15;
        uint p_base = ly * 4u;
        tile[p_base + 0u][lx] = band_lo[cell_in];
        tile[p_base + 1u][lx] = band_lo[cells + cell_in];
        tile[p_base + 2u][lx] = band_hi[cell_in];
        tile[p_base + 3u][lx] = band_hi[cells + cell_in];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint c = ly; c < 32u; c += 8u) {
        uint cell_out = cell_base + c;
        if (cell_out < cells) {
            moments_aos[cell_out * 32u + lx] = tile[lx][c];
        }
    }
}

// ---------------------------------------------------------------------------
// Kernel 2: Coalesced AoS-32 pyramid builders (~0.65 ms for 4 levels on 1024^2).
// ---------------------------------------------------------------------------

kernel void pyramid_first_aos(
    device const uint *field [[buffer(0)]],
    device const uint *moments_aos [[buffer(1)]],
    device const uint *params [[buffer(2)]],
    device uint *pyr_energy [[buffer(3)]],
    device uint *pyr_moments [[buffer(4)]],
    uint tg [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]])
{
    uint group = tg * 4u + (tid >> 5u);
    uint lane = tid & 31u;
    uint fine_x = params[0], coarse_x = params[1], coarse_y = params[2];
    uint coarse_cells = coarse_x * coarse_y;
    if (group >= coarse_cells) {
        return;
    }
    uint x = group % coarse_x;
    uint y = group / coarse_x;
    uint base0 = 2u * y * fine_x + 2u * x;
    uint base1 = base0 + fine_x;
    uint area_mode = params[6];

    d64 a = d_from_f32_bits(moments_aos[base0 * 32u + lane]);
    d64 b = d_from_f32_bits(moments_aos[(base0 + 1u) * 32u + lane]);
    d64 c = d_from_f32_bits(moments_aos[base1 * 32u + lane]);
    d64 d = d_from_f32_bits(moments_aos[(base1 + 1u) * 32u + lane]);
    if (area_mode == 1u) {
        d64 inv_area = sf_word(params, 7u);
        a = d_mul(a, inv_area);
        b = d_mul(b, inv_area);
        c = d_mul(c, inv_area);
        d = d_mul(d, inv_area);
    } else if (area_mode == 2u) {
        d64 area = sf_word(params, 4u);
        a = d_div(a, area);
        b = d_div(b, area);
        c = d_div(c, area);
        d = d_div(d, area);
    }
    sf_store(pyr_moments, 2u * (group * 32u + lane), sf_quarter_sum(a, b, c, d));

    if (lane == 0u) {
        d64 ea = d_from_f32_bits(field[base0]);
        d64 eb = d_from_f32_bits(field[base0 + 1u]);
        d64 ec = d_from_f32_bits(field[base1]);
        d64 ed = d_from_f32_bits(field[base1 + 1u]);
        if (area_mode == 1u) {
            d64 inv_area = sf_word(params, 7u);
            ea = d_mul(ea, inv_area);
            eb = d_mul(eb, inv_area);
            ec = d_mul(ec, inv_area);
            ed = d_mul(ed, inv_area);
        } else if (area_mode == 2u) {
            d64 area = sf_word(params, 4u);
            ea = d_div(ea, area);
            eb = d_div(eb, area);
            ec = d_div(ec, area);
            ed = d_div(ed, area);
        }
        sf_store(pyr_energy, 2u * group, sf_quarter_sum(ea, eb, ec, ed));
    }
}

kernel void pyramid_next_aos(
    device const uint *params [[buffer(0)]],
    device uint *pyr_energy [[buffer(1)]],
    device uint *pyr_moments [[buffer(2)]],
    uint tg [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]])
{
    uint group = tg * 4u + (tid >> 5u);
    uint lane = tid & 31u;
    uint fine_x = params[0], coarse_x = params[1], coarse_y = params[2];
    uint from_cell = params[3], to_cell = params[4];
    uint coarse_cells = coarse_x * coarse_y;
    if (group >= coarse_cells) {
        return;
    }
    uint x = group % coarse_x;
    uint y = group / coarse_x;
    uint base0 = from_cell + 2u * y * fine_x + 2u * x;
    uint base1 = base0 + fine_x;

    d64 val = sf_quarter_sum(
        sf_word(pyr_moments, 2u * (base0 * 32u + lane)),
        sf_word(pyr_moments, 2u * ((base0 + 1u) * 32u + lane)),
        sf_word(pyr_moments, 2u * (base1 * 32u + lane)),
        sf_word(pyr_moments, 2u * ((base1 + 1u) * 32u + lane)));
    sf_store(pyr_moments, 2u * ((to_cell + group) * 32u + lane), val);

    if (lane == 0u) {
        d64 eval = sf_quarter_sum(
            sf_word(pyr_energy, 2u * base0),
            sf_word(pyr_energy, 2u * (base0 + 1u)),
            sf_word(pyr_energy, 2u * base1),
            sf_word(pyr_energy, 2u * (base1 + 1u)));
        sf_store(pyr_energy, 2u * (to_cell + group), eval);
    }
}

// ---------------------------------------------------------------------------
// Shared corner + bilinear helpers
// ---------------------------------------------------------------------------

static inline uint sf_wrap_cell(long index, uint cells) {
    long n = long(cells);
    if (index >= 0 && index < n) {
        return uint(index);
    }
    if (index == -1) {
        return cells - 1u;
    }
    if (index == n) {
        return 0u;
    }
    long r = index % n;
    return uint(r < 0 ? r + n : r);
}

static inline void sf_corners_pow2(
    device const uint *lvl,
    d64 wx,
    d64 wy,
    thread uint &x0,
    thread uint &x1,
    thread uint &y0,
    thread uint &y1,
    thread d64 &fx,
    thread d64 &fy,
    thread uint &fault)
{
    uint cx = lvl[0], cy = lvl[1];
    d64 ux = d_sub(sf_scale_pow2_or_fault(wx, lvl[4], sf_word(lvl, 6u), fault), SF_HALF);
    d64 uy = d_sub(sf_scale_pow2_or_fault(wy, lvl[5], sf_word(lvl, 8u), fault), SF_HALF);
    d64 flx = d_floor(ux);
    d64 fly = d_floor(uy);
    fx = d_sub(ux, flx);
    fy = d_sub(uy, fly);
    x0 = sf_wrap_cell(d_to_long(flx), cx);
    x1 = (x0 + 1u < cx) ? (x0 + 1u) : 0u;
    y0 = sf_wrap_cell(d_to_long(fly), cy);
    y1 = (y0 + 1u < cy) ? (y0 + 1u) : 0u;
}

static inline d64 sf_scale_l0_pow2(uint bits, device const uint *params, thread uint &fault) {
    d64 v = d_from_f32_bits(bits);
    uint area_mode = params[2];
    if (area_mode == 0u) {
        return v;
    }
    if (area_mode == 1u) {
        return d_mul(v, sf_word(params, 6u));
    }
    fault = 1u;
    return 0ul;
}

static inline void sf_bilinear_pow2(
    d64 v00,
    d64 v10,
    d64 v01,
    d64 v11,
    d64 fx,
    d64 fy,
    device const uint *lvl,
    thread d64 &value,
    thread d64 &dx,
    thread d64 &dy,
    thread uint &fault)
{
    d64 across_lower = d_sub(v10, v00);
    d64 across_upper = d_sub(v11, v01);
    d64 lower = d_add(v00, d_mul(fx, across_lower));
    d64 upper = d_add(v01, d_mul(fx, across_upper));
    d64 up_left = d_sub(v01, v00);
    d64 up_right = d_sub(v11, v10);
    value = d_add(lower, d_mul(fy, d_sub(upper, lower)));
    d64 dx_num = d_add(across_lower, d_mul(fy, d_sub(across_upper, across_lower)));
    d64 dy_num = d_add(up_left, d_mul(fx, d_sub(up_right, up_left)));
    dx = sf_scale_pow2_or_fault(dx_num, lvl[4], sf_word(lvl, 6u), fault);
    dy = sf_scale_pow2_or_fault(dy_num, lvl[5], sf_word(lvl, 8u), fault);
}

static inline d64 sf_shfl_d64(d64 v, ushort src_lane) {
    uint lo = simd_shuffle(uint(v & 0xFFFFFFFFul), src_lane);
    uint hi = simd_shuffle(uint(v >> 32), src_lane);
    return (ulong(hi) << 32) | ulong(lo);
}

// ---------------------------------------------------------------------------
// Kernel 3: `sensor_prep_energy` (1 thread per organism, 256 threads/group!)
// ---------------------------------------------------------------------------

kernel void sensor_prep_energy(
    device const uint *field [[buffer(0)]],
    device const uint *pyr_energy [[buffer(1)]],
    device const uint *params [[buffer(2)]],
    device const uint *dynamic [[buffer(3)]],
    device const uint *traits [[buffer(4)]],
    device const uint *sense_jobs [[buffer(5)]],
    device uint *prep_out [[buffer(6)]],
    device float *inputs_out [[buffer(7)]],
    uint id [[thread_position_in_grid]])
{
    uint shard_count = sense_jobs[0];
    if (id >= shard_count) {
        return;
    }
    uint job_base = sense_jobs[1];
    uint job_idx = job_base + id;
    uint row = sense_jobs[SF_SENSE_JOBS_HEADER + id * SF_JOB_WORDS];
    uint trait_slot = sense_jobs[SF_SENSE_JOBS_HEADER + id * SF_JOB_WORDS + 1u];
    uint dyn_base = row * SF_DYNAMIC_WORDS;
    uint trait_base = trait_slot * SF_TRAIT_WORDS;
    uint prep_base = job_idx * SF_PREP_WORDS;
    uint in_base = row * SF_INPUT_WIDTH;
    // Always record `row` first so `sensor_moments_and_accel` can zero `inputs_out[row]` on fault.
    prep_out[prep_base + 35u] = row;

    d64 px = sf_word(dynamic, dyn_base);
    d64 py = sf_word(dynamic, dyn_base + 2u);
    d64 vx = sf_word(dynamic, dyn_base + 4u);
    d64 vy = sf_word(dynamic, dyn_base + 6u);
    d64 energy = sf_word(dynamic, dyn_base + 8u);
    d64 age = sf_word(dynamic, dyn_base + 10u);
    d64 de_dt = sf_word(dynamic, dyn_base + 12u);

    uint level = traits[trait_base + 66u];
    uint blends = traits[trait_base + 67u];
    d64 blend_t = sf_word(traits, trait_base + 68u);
    uint max_level = params[26];
    d64 width = sf_word(params, 8u);
    d64 height = sf_word(params, 10u);

    uint fault = 0u;
    if (!d_finite(px) || !d_finite(py)
        || params[2] > 1u
        || level > max_level
        || (blends != 0u && level >= max_level)) {
        prep_out[prep_base] = 1u;
        return;
    }
    d64 wx = (!d_sign(px) && d_lt(px, width)) ? px : d_wrap(px, width);
    d64 wy = (!d_sign(py) && d_lt(py, height)) ? py : d_wrap(py, height);

    uint lx0 = 0u, lx1 = 0u, ly0 = 0u, ly1 = 0u;
    uint hx0 = 0u, hx1 = 0u, hy0 = 0u, hy1 = 0u;
    d64 lfx = 0ul, lfy = 0ul, hfx = 0ul, hfy = 0ul;
    device const uint *low_lvl = params + SF_HEADER + level * SF_LEVEL;
    sf_corners_pow2(low_lvl, wx, wy, lx0, lx1, ly0, ly1, lfx, lfy, fault);
    d64 density = 0ul, density_x = 0ul, density_y = 0ul;
    if (fault == 0u) {
        uint lw = low_lvl[0];
        uint r0 = ly0 * lw, r1 = ly1 * lw;
        d64 v00, v10, v01, v11;
        if (level == 0u) {
            v00 = sf_scale_l0_pow2(field[r0 + lx0], params, fault);
            v10 = sf_scale_l0_pow2(field[r0 + lx1], params, fault);
            v01 = sf_scale_l0_pow2(field[r1 + lx0], params, fault);
            v11 = sf_scale_l0_pow2(field[r1 + lx1], params, fault);
        } else {
            uint off = low_lvl[3];
            v00 = sf_word(pyr_energy, 2u * (off + r0 + lx0));
            v10 = sf_word(pyr_energy, 2u * (off + r0 + lx1));
            v01 = sf_word(pyr_energy, 2u * (off + r1 + lx0));
            v11 = sf_word(pyr_energy, 2u * (off + r1 + lx1));
        }
        sf_bilinear_pow2(v00, v10, v01, v11, lfx, lfy, low_lvl,
                         density, density_x, density_y, fault);
    }
    if (fault == 0u && blends != 0u) {
        device const uint *hi_lvl = params + SF_HEADER + (level + 1u) * SF_LEVEL;
        sf_corners_pow2(hi_lvl, wx, wy, hx0, hx1, hy0, hy1, hfx, hfy, fault);
        if (fault == 0u) {
            uint hw = hi_lvl[0];
            uint r0 = hy0 * hw, r1 = hy1 * hw;
            uint off = hi_lvl[3];
            d64 hd, hdx, hdy;
            sf_bilinear_pow2(
                sf_word(pyr_energy, 2u * (off + r0 + hx0)),
                sf_word(pyr_energy, 2u * (off + r0 + hx1)),
                sf_word(pyr_energy, 2u * (off + r1 + hx0)),
                sf_word(pyr_energy, 2u * (off + r1 + hx1)),
                hfx, hfy, hi_lvl, hd, hdx, hdy, fault);
            density = d_add(density, d_mul(blend_t, d_sub(hd, density)));
            density_x = d_add(density_x, d_mul(blend_t, d_sub(hdx, density_x)));
            density_y = d_add(density_y, d_mul(blend_t, d_sub(hdy, density_y)));
        }
    }

    d64 sc_ed = sf_word(params, 12u);
    d64 sc_l = sf_word(params, 14u);
    d64 sc_cf = sf_word(params, 16u);
    d64 sc_ie = sf_word(params, 18u);
    d64 sc_ag = sf_word(params, 20u);
    d64 sc_vel = sf_word(params, 22u);
    d64 sc_de = sf_word(params, 24u);

    d64 shifted = d_add(sc_ed, density);
    d64 regularized = d_add(density, sc_cf);
    d64 energy_denom = d_add(sc_ie, energy);
    d64 age_denom = d_add(sc_ag, age);

    if (fault != 0u
        || !sf_finite_nonneg(density)
        || !sf_finite_nonneg(energy)
        || !sf_finite_nonneg(age)
        || !d_finite(density_x)
        || !d_finite(density_y)
        || !d_finite(shifted)
        || !d_finite(regularized)
        || !d_finite(energy_denom)
        || !d_finite(age_denom)) {
        prep_out[prep_base] = 1u;
        return;
    }

    d64 slope = sf_div_precomp(sc_ed, sf_prep_pos_div(d_mul(shifted, shifted)));
    d64 q0 = sf_div_precomp(density, sf_prep_pos_div(shifted));
    d64 gx0 = d_mul(slope, density_x);
    d64 gy0 = d_mul(slope, density_y);
    d64 energy_norm = sf_div_precomp(energy, sf_prep_pos_div(energy_denom));
    d64 age_norm = sf_div_precomp(age, sf_prep_pos_div(age_denom));

    uint q0_bits = d_to_f32_bits(q0);
    uint en_bits = d_to_f32_bits(energy_norm);
    uint ag_bits = d_to_f32_bits(age_norm);
    if (!d_finite(gx0) || !d_finite(gy0)
        || (q0_bits & 0x7FFFFFFFu) >= 0x7F800000u
        || (en_bits & 0x7FFFFFFFu) >= 0x7F800000u
        || (ag_bits & 0x7FFFFFFFu) >= 0x7F800000u) {
        prep_out[prep_base] = 1u;
        return;
    }

    uint unit_l = params[3];
    sf_div_prep vel_p = sf_prep_pos_div(sc_vel);
    sf_div_prep de_p = sf_prep_pos_div(sc_de);
    float ex_f32 = sf_tanh_fast_or_defer(unit_l != 0u ? gx0 : d_mul(sc_l, gx0), fault);
    float ey_f32 = sf_tanh_fast_or_defer(unit_l != 0u ? gy0 : d_mul(sc_l, gy0), fault);
    float vx_f32 = sf_tanh_fast_or_defer(sf_div_precomp(vx, vel_p), fault);
    float vy_f32 = sf_tanh_fast_or_defer(sf_div_precomp(vy, vel_p), fault);
    float de_f32 = sf_tanh_fast_or_defer(sf_div_precomp(de_dt, de_p), fault);
    if (fault != 0u) {
        prep_out[prep_base] = 1u;
        return;
    }

    inputs_out[in_base] = as_type<float>(q0_bits);
    inputs_out[in_base + SF_PLANES] = ex_f32;
    inputs_out[in_base + 2u * SF_PLANES] = ey_f32;
    inputs_out[in_base + 99u] = as_type<float>(en_bits);
    inputs_out[in_base + 100u] = as_type<float>(ag_bits);
    inputs_out[in_base + 101u] = vx_f32;
    inputs_out[in_base + 102u] = vy_f32;
    inputs_out[in_base + 103u] = de_f32;

    sf_div_prep rp = sf_prep_pos_div(regularized);
    d64 c0 = sf_word(traits, trait_base);
    d64 acc0_x = d_add(0ul, d_mul(c0, gx0));
    d64 acc0_y = d_add(0ul, d_mul(c0, gy0));

    prep_out[prep_base] = 0u;
    prep_out[prep_base + 1u] = level;
    prep_out[prep_base + 2u] = blends;
    prep_out[prep_base + 3u] = uint(rp.eb);
    prep_out[prep_base + 4u] = lx0;
    prep_out[prep_base + 5u] = lx1;
    prep_out[prep_base + 6u] = ly0;
    prep_out[prep_base + 7u] = ly1;
    prep_out[prep_base + 8u] = hx0;
    prep_out[prep_base + 9u] = hx1;
    prep_out[prep_base + 10u] = hy0;
    prep_out[prep_base + 11u] = hy1;
    sf_store(prep_out, prep_base + 12u, lfx);
    sf_store(prep_out, prep_base + 14u, lfy);
    sf_store(prep_out, prep_base + 16u, hfx);
    sf_store(prep_out, prep_base + 18u, hfy);
    sf_store(prep_out, prep_base + 20u, blend_t);
    sf_store(prep_out, prep_base + 22u, density_x);
    sf_store(prep_out, prep_base + 24u, density_y);
    sf_store(prep_out, prep_base + 26u, rp.sb);
    sf_store(prep_out, prep_base + 28u, rp.r1);
    sf_store(prep_out, prep_base + 30u, acc0_x);
    sf_store(prep_out, prep_base + 32u, acc0_y);
    prep_out[prep_base + 34u] = trait_slot;
    prep_out[prep_base + 35u] = row;
}

// ---------------------------------------------------------------------------
// Kernel 4: `sensor_moments` (1 SIMD-group = 32 active lanes per organism,
// ZERO serial loop, fast `+0.0` moment shortcut, and 100%-SIMD-utilized
// `prod_xy` handoff to `sensor_reduce_accel`).
// Writes coalesced `inputs_out[1..33, 34..66, 67..99]` and per-lane
// `prod_x/prod_y`; rare unsettled midpoint lanes defer via `sensor_faults[row] = 1u`.
// ---------------------------------------------------------------------------

kernel void sensor_moments(
    device const uint *moments_aos [[buffer(0)]],
    device const uint *pyr_moments [[buffer(1)]],
    device const uint *params [[buffer(2)]],
    device const uint *prep_in [[buffer(3)]],
    device const uint *traits [[buffer(4)]],
    device float *inputs_out [[buffer(5)]],
    device uint *prod_xy_out [[buffer(6)]],
    device uint *sensor_faults [[buffer(7)]],
    device const uint *sense_jobs [[buffer(8)]],
    uint group [[threadgroup_position_in_grid]],
    uint lane [[thread_position_in_threadgroup]])
{
    uint shard_count = sense_jobs[0];
    if (group >= shard_count) {
        return;
    }
    uint job_base = sense_jobs[1];
    uint job_idx = job_base + group;
    uint prep_base = job_idx * SF_PREP_WORDS;
    uint status = prep_in[prep_base];
    uint row = prep_in[prep_base + 35u];
    uint in_base = row * SF_INPUT_WIDTH;
    if (status != 0u) {
        for (uint k = lane; k < SF_INPUT_WIDTH; k += 32u) {
            inputs_out[in_base + k] = 0.0f;
        }
        if (lane == 0u) {
            sensor_faults[row] = 1u;
        }
        return;
    }

    uint level = prep_in[prep_base + 1u];
    uint blends = prep_in[prep_base + 2u];
    uint lx0 = prep_in[prep_base + 4u];
    uint lx1 = prep_in[prep_base + 5u];
    uint ly0 = prep_in[prep_base + 6u];
    uint ly1 = prep_in[prep_base + 7u];
    uint trait_slot = prep_in[prep_base + 34u];
    uint plane = lane + 1u;
    d64 c = sf_word(traits, trait_slot * SF_TRAIT_WORDS + 2u * plane);

    uint lane_fault = 0u;
    uint z_bits = 0u;
    float sx = 0.0f;
    float sy = 0.0f;
    d64 prod_x = 0ul;
    d64 prod_y = 0ul;

    device const uint *low_lvl = params + SF_HEADER + level * SF_LEVEL;
    uint lw = low_lvl[0];
    uint r0 = ly0 * lw, r1 = ly1 * lw;
    bool all_pos_zero = false;
    d64 v00 = 0ul, v10 = 0ul, v01 = 0ul, v11 = 0ul;
    if (level == 0u) {
        uint b00 = moments_aos[(r0 + lx0) * 32u + lane];
        uint b10 = moments_aos[(r0 + lx1) * 32u + lane];
        uint b01 = moments_aos[(r1 + lx0) * 32u + lane];
        uint b11 = moments_aos[(r1 + lx1) * 32u + lane];
        if (blends == 0u && (b00 | b10 | b01 | b11) == 0u) {
            all_pos_zero = true;
        } else {
            v00 = sf_scale_l0_pow2(b00, params, lane_fault);
            v10 = sf_scale_l0_pow2(b10, params, lane_fault);
            v01 = sf_scale_l0_pow2(b01, params, lane_fault);
            v11 = sf_scale_l0_pow2(b11, params, lane_fault);
        }
    } else {
        uint off = low_lvl[3];
        v00 = sf_word(pyr_moments, 2u * ((off + r0 + lx0) * 32u + lane));
        v10 = sf_word(pyr_moments, 2u * ((off + r0 + lx1) * 32u + lane));
        v01 = sf_word(pyr_moments, 2u * ((off + r1 + lx0) * 32u + lane));
        v11 = sf_word(pyr_moments, 2u * ((off + r1 + lx1) * 32u + lane));
        if (blends == 0u && (v00 | v10 | v01 | v11) == 0ul) {
            all_pos_zero = true;
        }
    }

    if (all_pos_zero) {
        if (params[2] > 1u || low_lvl[4] > 1u || low_lvl[5] > 1u) {
            lane_fault = 1u;
        } else {
            d64 zero_prod = d_finite(c) ? (c & D_SIGN) : D_QNAN;
            prod_x = zero_prod;
            prod_y = zero_prod;
        }
    } else {
        d64 lfx = sf_word(prep_in, prep_base + 12u);
        d64 lfy = sf_word(prep_in, prep_base + 14u);
        d64 m, mx, my;
        sf_bilinear_pow2(v00, v10, v01, v11, lfx, lfy, low_lvl, m, mx, my, lane_fault);
        if (blends != 0u) {
            uint hx0 = prep_in[prep_base + 8u];
            uint hx1 = prep_in[prep_base + 9u];
            uint hy0 = prep_in[prep_base + 10u];
            uint hy1 = prep_in[prep_base + 11u];
            d64 hfx = sf_word(prep_in, prep_base + 16u);
            d64 hfy = sf_word(prep_in, prep_base + 18u);
            d64 blend_t = sf_word(prep_in, prep_base + 20u);
            device const uint *hi_lvl = params + SF_HEADER + (level + 1u) * SF_LEVEL;
            uint hw = hi_lvl[0];
            uint hr0 = hy0 * hw, hr1 = hy1 * hw;
            uint hoff = hi_lvl[3];
            d64 hm, hmx, hmy;
            sf_bilinear_pow2(
                sf_word(pyr_moments, 2u * ((hoff + hr0 + hx0) * 32u + lane)),
                sf_word(pyr_moments, 2u * ((hoff + hr0 + hx1) * 32u + lane)),
                sf_word(pyr_moments, 2u * ((hoff + hr1 + hx0) * 32u + lane)),
                sf_word(pyr_moments, 2u * ((hoff + hr1 + hx1) * 32u + lane)),
                hfx, hfy, hi_lvl, hm, hmx, hmy, lane_fault);
            m = d_add(m, d_mul(blend_t, d_sub(hm, m)));
            mx = d_add(mx, d_mul(blend_t, d_sub(hmx, mx)));
            my = d_add(my, d_mul(blend_t, d_sub(hmy, my)));
        }

        if (!d_finite(m) || !d_finite(mx) || !d_finite(my)) {
            lane_fault = 1u;
        }
        sf_div_prep reg_prep;
        reg_prep.eb = int(prep_in[prep_base + 3u]);
        reg_prep.sb = sf_word(prep_in, prep_base + 26u);
        reg_prep.r1 = sf_word(prep_in, prep_base + 28u);
        d64 density_x = sf_word(prep_in, prep_base + 22u);
        d64 density_y = sf_word(prep_in, prep_base + 24u);

        d64 z = sf_div_precomp(m, reg_prep);
        d64 gx = sf_div_precomp(d_sub(mx, d_mul(z, density_x)), reg_prep);
        d64 gy = sf_div_precomp(d_sub(my, d_mul(z, density_y)), reg_prep);
        z_bits = d_to_f32_bits(z);
        if ((z_bits & 0x7FFFFFFFu) >= 0x7F800000u || !d_finite(gx) || !d_finite(gy)) {
            lane_fault = 1u;
        }
        uint unit_l = params[3];
        d64 scale_l = sf_word(params, 14u);
        sx = sf_tanh_fast_or_defer(unit_l != 0u ? gx : d_mul(scale_l, gx), lane_fault);
        sy = sf_tanh_fast_or_defer(unit_l != 0u ? gy : d_mul(scale_l, gy), lane_fault);
        prod_x = d_mul(c, gx);
        prod_y = d_mul(c, gy);
    }

    uint any_fault = simd_or(lane_fault);
    if (any_fault != 0u) {
        for (uint k = lane; k < SF_INPUT_WIDTH; k += 32u) {
            inputs_out[in_base + k] = 0.0f;
        }
        if (lane == 0u) {
            sensor_faults[row] = 1u;
        }
        return;
    }

    inputs_out[in_base + plane] = as_type<float>(z_bits);
    inputs_out[in_base + SF_PLANES + plane] = sx;
    inputs_out[in_base + 2u * SF_PLANES + plane] = sy;

    // Layout: per job `job_idx`, 32 contiguous `prod_x` (64 u32) then 32 `prod_y` (64 u32).
    uint pbase = job_idx * 128u;
    sf_store(prod_xy_out, pbase + 2u * lane, prod_x);
    sf_store(prod_xy_out, pbase + 64u + 2u * lane, prod_y);
    if (lane == 0u) {
        sensor_faults[row] = 0u;
    }
}

// ---------------------------------------------------------------------------
// Kernel 5: `sensor_reduce_accel` (2 active threads per organism: axis 0 = x,
// axis 1 = y; 100% SIMD occupancy, exact left-to-right `d_add` order!).
// ---------------------------------------------------------------------------

kernel void sensor_reduce_accel(
    device const uint *params [[buffer(0)]],
    device const uint *prep_in [[buffer(1)]],
    device const uint *prod_xy [[buffer(2)]],
    device const uint *sensor_faults [[buffer(3)]],
    device uint *accel_out [[buffer(4)]],
    uint id [[thread_position_in_grid]])
{
    uint count = params[0];
    uint job = id >> 1u;
    if (job >= count) {
        return;
    }
    uint axis = id & 1u;
    uint prep_base = job * SF_PREP_WORDS;
    uint row = prep_in[prep_base + 35u];
    if (sensor_faults[row] != 0u) {
        sf_store(accel_out, row * 4u + axis * 2u, 0ul);
        return;
    }
    d64 acc = sf_word(prep_in, prep_base + 30u + axis * 2u);
    uint pbase = job * 128u + axis * 64u;
    for (uint k = 0u; k < 32u; ++k) {
        acc = d_add(acc, sf_word(prod_xy, pbase + 2u * k));
    }
    sf_store(accel_out, row * 4u + axis * 2u, acc);
}

// ---------------------------------------------------------------------------
// Kernel 6a + 6b: 100%-SIMD-occupancy two-pair chemistry dot-product pipeline
// with 4 SIMD-groups/TG (128 threads), lane-0 `sf_prep_pos_div` broadcast via
// `simd_shuffle`, and exact `+0.0` moment shortcut.
// ---------------------------------------------------------------------------

constant uint SF_CHEM_CELL_WORDS = 4u;
constant uint SF_CHEM_DOT_WORDS = 8u;
constant uint SF_CHEM_SKIP_CELL = 0xFFFFFFFFu;

static inline d64 chem_cell_term(
    device const uint *field,
    device const uint *moments_aos,
    uint cell,
    d64 aff,
    uint lane)
{
    d64 e = d_from_f32_bits(field[cell]);
    if (d_finite(e) && d_lt(0ul, e)) {
        uint eb_u = 0u;
        ulong sb = 0ul;
        ulong r1 = 0ul;
        if (lane == 0u) {
            sf_div_prep p = sf_prep_pos_div(e);
            eb_u = uint(p.eb);
            sb = p.sb;
            r1 = p.r1;
        }
        sf_div_prep p;
        p.eb = int(simd_shuffle(eb_u, 0));
        p.sb = sf_shfl_d64(sb, 0);
        p.r1 = sf_shfl_d64(r1, 0);
        uint m_bits = moments_aos[cell * 32u + lane];
        if (m_bits == 0u) {
            return d_finite(aff) ? (aff & D_SIGN) : D_QNAN;
        }
        d64 m = d_from_f32_bits(m_bits);
        return d_mul(aff, sf_div_precomp(m, p));
    }
    if (!d_finite(e)) {
        return D_QNAN;
    }
    return d_mul(aff, 0ul);
}

static inline void chemistry_terms_pair_impl(
    device const uint *field,
    device const uint *moments_aos,
    device const uint *chem_params,
    device const uint *traits,
    device const uint *sense_jobs,
    device const uint *prep_buf,
    device uint *terms_out,
    uint group,
    uint lane,
    uint pair)
{
    uint shard_count = sense_jobs[0];
    if (group >= shard_count) {
        return;
    }
    uint row = sense_jobs[SF_SENSE_JOBS_HEADER + group * SF_JOB_WORDS];
    uint trait_slot = sense_jobs[SF_SENSE_JOBS_HEADER + group * SF_JOB_WORDS + 1u];
    uint cells = chem_params[0];
    uint cells_off = chem_params[2];
    device const uint *row_cells = prep_buf + cells_off + row * SF_CHEM_CELL_WORDS;

    uint k0 = pair * 2u;
    uint c0 = row_cells[k0];
    uint c1 = row_cells[k0 + 1u];
    bool a0 = (c0 != SF_CHEM_SKIP_CELL && c0 < cells);
    bool a1 = (c1 != SF_CHEM_SKIP_CELL && c1 < cells);
    if (!a0 && !a1) {
        return;
    }

    d64 aff = sf_word(traits, trait_slot * SF_TRAIT_WORDS + 70u + 2u * lane);
    uint tbase = row * 128u;

    if (a0) {
        sf_store(terms_out, tbase + 2u * lane, chem_cell_term(field, moments_aos, c0, aff, lane));
    }
    if (a1) {
        sf_store(terms_out, tbase + 64u + 2u * lane, chem_cell_term(field, moments_aos, c1, aff, lane));
    }
}

kernel void chemistry_terms_pair0_v1(
    device const uint *field [[buffer(0)]],
    device const uint *moments_aos [[buffer(1)]],
    device const uint *chem_params [[buffer(2)]],
    device const uint *traits [[buffer(3)]],
    device const uint *sense_jobs [[buffer(4)]],
    device const uint *prep_buf [[buffer(5)]],
    device uint *terms_out [[buffer(6)]],
    uint tg [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]])
{
    chemistry_terms_pair_impl(
        field, moments_aos, chem_params, traits, sense_jobs,
        prep_buf, terms_out, tg * 4u + (tid >> 5u), tid & 31u, 0u);
}

kernel void chemistry_terms_pair1_v1(
    device const uint *field [[buffer(0)]],
    device const uint *moments_aos [[buffer(1)]],
    device const uint *chem_params [[buffer(2)]],
    device const uint *traits [[buffer(3)]],
    device const uint *sense_jobs [[buffer(4)]],
    device const uint *prep_buf [[buffer(5)]],
    device uint *terms_out [[buffer(6)]],
    uint tg [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]])
{
    chemistry_terms_pair_impl(
        field, moments_aos, chem_params, traits, sense_jobs,
        prep_buf, terms_out, tg * 4u + (tid >> 5u), tid & 31u, 1u);
}

static inline void chemistry_reduce_pair_impl(
    device const uint *chem_params,
    device const uint *terms_in,
    device uint *prep_buf,
    uint id,
    uint pair)
{
    uint count = chem_params[1];
    uint row = id >> 1u;
    if (row >= count) {
        return;
    }
    uint half_idx = id & 1u;
    uint k = pair * 2u + half_idx;
    uint cells = chem_params[0];
    uint cells_off = chem_params[2];
    uint cell = prep_buf[cells_off + row * SF_CHEM_CELL_WORDS + k];
    d64 dot = 0ul;
    if (cell != SF_CHEM_SKIP_CELL) {
        if (cell >= cells) {
            dot = D_QNAN;
        } else {
            uint tbase = row * 128u + half_idx * 64u;
            for (uint c = 0u; c < 32u; ++c) {
                dot = d_add(dot, sf_word(terms_in, tbase + 2u * c));
            }
        }
    }
    sf_store(prep_buf, row * SF_CHEM_DOT_WORDS + 2u * k, dot);
}

kernel void chemistry_reduce_pair0_v1(
    device const uint *chem_params [[buffer(0)]],
    device const uint *terms_in [[buffer(1)]],
    device uint *prep_buf [[buffer(2)]],
    uint id [[thread_position_in_grid]])
{
    chemistry_reduce_pair_impl(chem_params, terms_in, prep_buf, id, 0u);
}

kernel void chemistry_reduce_pair1_v1(
    device const uint *chem_params [[buffer(0)]],
    device const uint *terms_in [[buffer(1)]],
    device uint *prep_buf [[buffer(2)]],
    uint id [[thread_position_in_grid]])
{
    chemistry_reduce_pair_impl(chem_params, terms_in, prep_buf, id, 1u);
}
