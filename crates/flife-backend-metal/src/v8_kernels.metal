// field-ecology-v8 on Metal. It repeats crates/flife-engine/src/v8_world.rs
// operation for operation, so both engines hold the same bits after every tick.
//
// v8.rs puts a prelude before this file: the Metal headers, W, H, SLOTS,
// SPAWNS, COOLDOWN, UNIFORM, LIT, LIGHTS, FRESH, NO_PUSH, SEED, FOUNDER_ENERGY,
// S_FOUNDERS, S_MUTATION, S_BIRTH, and P_<key> with the exact bits of every
// float of the [v8] configuration.
#pragma clang fp contract(off)

constant int F = 32;
constant int INPUTS = 104;
constant int HIDDEN = 16;
constant int OUTPUTS = 68;
constant int PUSH = 32, RATE = 64, DAMPING = 96, PUSH_GAIN = 97;
constant int INPUT_WEIGHTS = 100;
constant int RECURRENT_WEIGHTS = INPUT_WEIGHTS + HIDDEN * INPUTS;
constant int HIDDEN_BIASES = RECURRENT_WEIGHTS + HIDDEN * HIDDEN;
constant int OUTPUT_WEIGHTS = HIDDEN_BIASES + HIDDEN;
constant int OUTPUT_BIASES = OUTPUT_WEIGHTS + OUTPUTS * HIDDEN;
constant int GENOME = OUTPUT_BIASES + OUTPUTS;
constant uint BLOCK = 256;
constant uint BLOCKS = (SLOTS + BLOCK - 1u) / BLOCK;
constant float QUANTA = 65536.0f;
// flife_core::rng::LaneKind's frozen codes.
constant ulong LANE_POSITION = 9ul << 48, LANE_ATTEMPT = 10ul << 48;
constant ulong LANE_STEP = 11ul << 48, LANE_GENES = 13ul << 48;

struct Cell {
    packed_float2 pos;
    packed_float2 vel;
    float energy;
    uint age;
    packed_uint2 id;
    packed_uint2 lineage;
    packed_uint2 key; // what its random draws are addressed by
};

// Counters that live on the device between ticks.
struct Clock {
    ulong tick, next_id, births, spawned, deaths, refused;
    uint row, wanting, newcomers, room, admitted, spare;
};

inline bool alive(uint2 id) { return (id.x | id.y) != 0u; }
inline ulong wide(uint2 v) { return ulong(v.x) | (ulong(v.y) << 32); }
inline uint2 narrow(ulong v) { return uint2(uint(v), uint(v >> 32)); }

// ------------------------------------------------------------ exact arithmetic
// flife_core::v8::math, operation for operation.
inline float fexp(float x) {
    x = clamp(x, -60.0f, 60.0f);
    float k = rint(x * 1.442695f);
    float r = (x - k * 0.6933594f) - k * -0.00021219444f;
    float p = 0.00019875692f;
    p = p * r + 0.0013982f;
    p = p * r + 0.008333452f;
    p = p * r + 0.041665796f;
    p = p * r + 0.16666667f;
    p = p * r + 0.5f;
    p = p * r * r + r + 1.0f;
    return p * as_type<float>(uint(int(k) + 127) << 23);
}
inline float fln(float x) {
    uint bits = as_type<uint>(x);
    int e = int(bits >> 23) - 126;
    float m = as_type<float>((bits & 0x007FFFFFu) | 0x3F000000u);
    if (m < 0.70710677f) { e -= 1; m += m; }
    m = m - 1.0f;
    float z = m * m;
    float p = 0.070376836f;
    p = p * m - 0.1151461f;
    p = p * m + 0.11676998f;
    p = p * m - 0.12420141f;
    p = p * m + 0.14249322f;
    p = p * m - 0.16668058f;
    p = p * m + 0.20000714f;
    p = p * m - 0.24999994f;
    p = p * m + 0.3333333f;
    float fe = float(e);
    float tail = p * m * z + fe * -0.00021219444f - 0.5f * z;
    return m + tail + fe * 0.6933594f;
}
inline float ftanh(float x) {
    float e = fexp(2.0f * clamp(x, -12.0f, 12.0f));
    return (e - 1.0f) / (e + 1.0f);
}
inline float fsigmoid(float x) { return 1.0f / (1.0f + fexp(-x)); }

struct Words { ulong w[4]; };
// flife_core::rng::SemanticRng::block: key (seed, stream), counter (entity,
// ordinal, lane, draw).
inline Words philox(ulong stream, ulong c0, ulong c1, ulong c2, ulong c3) {
    const ulong M0 = 0xD2E7470EE14C6C93ul, M1 = 0xCA5A826395121157ul;
    ulong k0 = SEED, k1 = stream;
    if (++c0 == 0ul && ++c1 == 0ul && ++c2 == 0ul) ++c3;
    for (int r = 0; r < 10; ++r) {
        ulong h0 = mulhi(M0, c0), l0 = M0 * c0, h1 = mulhi(M1, c2), l1 = M1 * c2;
        c0 = h1 ^ c1 ^ k0; c1 = l1; c2 = h0 ^ c3 ^ k1; c3 = l0;
        k0 += 0x9E3779B97F4A7C15ul; k1 += 0xBB67AE8584CAA73Bul;
    }
    Words out;
    out.w[0] = c0; out.w[1] = c1; out.w[2] = c2; out.w[3] = c3;
    return out;
}
inline uint low(ulong w) { return uint(w); }
inline uint high(ulong w) { return uint(w >> 32); }
inline float uniform_draw(uint bits) { return float(bits >> 8) * (1.0f / 16777216.0f); }
inline float normal_draw(ulong w) {
    float coins = float(popcount(low(w))) - 16.0f;
    return (coins + (uniform_draw(high(w)) - 0.5f)) * 0.35172623f;
}

inline int wrap(int i, int n) { return i < 0 ? i + n : (i >= n ? i - n : i); }
inline float around(float p, float size) {
    float q = p - size * floor(p / size);
    return q >= size ? 0.0f : q;
}
inline int stand_axis(float p, uint bits, int n) {
    float q = p - 0.5f, f = floor(q);
    return wrap(int(f) + (uniform_draw(bits) < q - f ? 1 : 0), n);
}
inline int standing_on(float2 pos, ulong w) {
    return stand_axis(pos.y, high(w), H) * W + stand_axis(pos.x, low(w), W);
}
inline float shortest(float d, float size) {
    float half_size = size * 0.5f;
    return d > half_size ? d - size : (d < -half_size ? d + size : d);
}

// ----------------------------------------------------------------------- field
kernel void v8_field(device const float* from [[buffer(0)]], device float* to [[buffer(1)]],
                     device const float* medium [[buffer(2)]], device const float4* lights [[buffer(3)]],
                     device const Clock& clock [[buffer(4)]], uint2 id [[thread_position_in_grid]]) {
    if (id.x >= uint(W) || id.y >= uint(H)) return;
    int x = int(id.x), y = int(id.y);
    int l = wrap(x - 1, W), r = wrap(x + 1, W), u = wrap(y - 1, H), d = wrap(y + 1, H);
    device const float* v = from + (y * W + x) * F;
    device const float* n0 = from + (y * W + l) * F;
    device const float* n1 = from + (y * W + r) * F;
    device const float* n2 = from + (u * W + x) * F;
    device const float* n3 = from + (d * W + x) * F;
    device const float* f0 = from + (u * W + l) * F;
    device const float* f1 = from + (u * W + r) * F;
    device const float* f2 = from + (d * W + l) * F;
    device const float* f3 = from + (d * W + r) * F;
    device float* out = to + (y * W + x) * F;
    float lit[F];
    for (int c = 0; c < F; ++c) {
        float here = v[c];
        float sides = n0[c] + n1[c] + n2[c] + n3[c];
        float corners = f0[c] + f1[c] + f2[c] + f3[c];
        float laplacian = (4.0f * sides + corners - 20.0f * here) * 0.16666667f;
        float moved = here + medium[c] * laplacian;
        float kept = moved * medium[F + c];
        lit[c] = kept < 1.0e-12f ? 0.0f : kept;
    }
    if (UNIFORM) {
        for (int c = 0; c < LIT; ++c) lit[c] += P_amplitude * max(1.0f - lit[c] * medium[2 * F], 0.0f);
    } else {
        device const float4* row = lights + clock.row * uint(LIGHTS);
        for (int s = 0; s < LIGHTS; ++s) {
            float dx = shortest(float(x) + 0.5f - row[s].x, float(W));
            float dy = shortest(float(y) + 0.5f - row[s].y, float(H));
            float q = (dx * dx + dy * dy) * row[s].z;
            if (!(q < 8.0f)) continue;
            int c = int(row[s].w);
            float glow = 1.0f - q * 0.125f;
            glow *= glow; glow *= glow; glow *= glow;
            lit[c] += P_amplitude * glow * max(1.0f - lit[c] * medium[2 * F], 0.0f);
        }
    }
    for (int c = 0; c < F; ++c) out[c] = lit[c];
}

kernel void v8_settle(device float* field [[buffer(0)]], device int* quanta [[buffer(1)]],
                      device uint* counts [[buffer(2)]], uint i [[thread_position_in_grid]]) {
    if (i >= uint(W * H)) return;
    counts[i] = 0u;
    device float* density = field + i * uint(F);
    device int* q = quanta + i * uint(F);
    for (int c = 0; c < F; ++c) {
        if (q[c] != 0) {
            density[c] = max(density[c] + float(q[c]) * (1.0f / QUANTA), 0.0f);
            q[c] = 0;
        }
    }
}

// ------------------------------------------------------------------- organisms
// Aim: a sharp softmax of 32 wishes. Returns the sum of the shares.
inline float aim_at(thread const float* wish, thread float* aim) {
    float best = wish[0], total = 0.0f;
    for (int c = 1; c < F; ++c) best = max(best, wish[c]);
    for (int c = 0; c < F; ++c) {
        aim[c] = fexp(P_aim_gain * (wish[c] - best));
        total += aim[c];
    }
    return total;
}
// An organism's colour: its push genes and its aim.
inline float3 hue_of(device const half* gene, thread const float* aim, float total) {
    float3 hue = float3(0.0f);
    for (int c = 0; c < F; ++c) {
        float z = float(gene[PUSH + c]) + P_aim_tint * aim[c] / total, turn = float(c) * 2.399963f;
        hue += float3(z * cos(turn), z * sin(turn), float(gene[c]) * ((c * 7) % 5 < 2 ? 1.0f : -0.7f));
    }
    return hue;
}

kernel void v8_count(device const Cell* cells [[buffer(0)]], device atomic_uint* counts [[buffer(1)]],
                     device const Clock& clock [[buffer(2)]], uint i [[thread_position_in_grid]]) {
    if (i >= SLOTS || !alive(cells[i].id)) return;
    Words w = philox(S_BIRTH, wide(cells[i].key), clock.tick, LANE_STEP, 0ul);
    atomic_fetch_add_explicit(&counts[standing_on(cells[i].pos, w.w[2])], 1u, memory_order_relaxed);
}

kernel void v8_live(device Cell* cells [[buffer(0)]], device const half* genomes [[buffer(1)]],
                    device half* memories [[buffer(2)]], device const float* field [[buffer(3)]],
                    device atomic_int* quanta [[buffer(4)]], device const uint* counts [[buffer(5)]],
                    device float* wants [[buffer(6)]], device packed_float3* tints [[buffer(7)]],
                    device const Clock& clock [[buffer(8)]], device atomic_uint* deaths [[buffer(9)]],
                    uint i [[thread_position_in_grid]]) {
    if (i >= SLOTS) return;
    wants[i] = 0.0f;
    if (!alive(cells[i].id)) return;
    Cell cell = cells[i];
    float2 pos = cell.pos, vel = cell.vel;
    device const half* gene = genomes + ulong(i) * ulong(GENOME);
    Words w = philox(S_BIRTH, wide(cell.key), clock.tick, LANE_STEP, 0ul);

    // Sense: a quadratic B-spline value and its continuous gradient.
    float qx = pos.x - 0.5f, qy = pos.y - 0.5f;
    float bx = floor(qx + 0.5f), by = floor(qy + 0.5f);
    float fx = qx - bx, fy = qy - by;
    float wx[3] = {0.5f * (0.5f - fx) * (0.5f - fx), 0.75f - fx * fx, 0.5f * (0.5f + fx) * (0.5f + fx)};
    float wy[3] = {0.5f * (0.5f - fy) * (0.5f - fy), 0.75f - fy * fy, 0.5f * (0.5f + fy) * (0.5f + fy)};
    float sx[3] = {fx - 0.5f, -2.0f * fx, fx + 0.5f};
    float sy[3] = {fy - 0.5f, -2.0f * fy, fy + 0.5f};
    float level[F], gx[F], gy[F];
    for (int c = 0; c < F; ++c) { level[c] = 0.0f; gx[c] = 0.0f; gy[c] = 0.0f; }
    for (int a = 0; a < 3; ++a) {
        int row = wrap(int(by) + a - 1, H) * W;
        for (int b = 0; b < 3; ++b) {
            device const float* z = field + (row + wrap(int(bx) + b - 1, W)) * F;
            float value = wx[b] * wy[a], slope_x = sx[b] * wy[a], slope_y = wx[b] * sy[a];
            for (int c = 0; c < F; ++c) {
                level[c] += value * z[c];
                gx[c] += slope_x * z[c];
                gy[c] += slope_y * z[c];
            }
        }
    }
#ifdef FAR_SENSE
    // Far sense: on each axis, the relative difference between two points an
    // inherited distance away on either side, read bilinearly and weighed by
    // how much there is to smell out there.
    const int SENSE_RANGE = 98, SENSE_FAR = 99;
    float share = 0.5f * (clamp(float(gene[SENSE_RANGE]), -1.0f, 1.0f) + 1.0f);
    float reach = fexp(share * fln(P_maximum_range));
    float weight = P_far_strength * float(gene[SENSE_FAR]);
    float beyond[2][F];
    for (int axis = 0; axis < 2; ++axis) {
        float seen[2][F];
        for (int side = 0; side < 2; ++side) {
            float step = side == 0 ? reach : -reach;
            float x = axis == 0 ? qx + step : qx, y = axis == 0 ? qy : qy + step;
            float x0 = floor(x), y0 = floor(y);
            float u = x - x0, v = y - y0;
            float ux[2] = {1.0f - u, u}, uy[2] = {1.0f - v, v};
            for (int c = 0; c < F; ++c) seen[side][c] = 0.0f;
            for (int a = 0; a < 2; ++a) {
                int row = wrap(int(y0) + a, H) * W;
                for (int b = 0; b < 2; ++b) {
                    device const float* z = field + (row + wrap(int(x0) + b, W)) * F;
                    float value = ux[b] * uy[a];
                    for (int c = 0; c < F; ++c) seen[side][c] += value * z[c];
                }
            }
        }
        for (int c = 0; c < F; ++c) {
            float sum = seen[0][c] + seen[1][c];
            float there = 0.5f * sum;
            float slope = weight * (seen[0][c] - seen[1][c]) / (sum + 2.0f * P_presence_floor);
            beyond[axis][c] = slope * (there / (there + P_half_presence));
        }
    }
#endif
    float input[INPUTS];
    for (int c = 0; c < F; ++c) {
        float scale = 1.0f / (level[c] + P_presence_floor);
        gx[c] *= scale;
        gy[c] *= scale;
        input[c] = 0.4f * fln(1.0f + level[c] / P_presence_floor);
        input[F + c] = clamp(gx[c] * P_gradient_gain, -2.0f, 2.0f);
        input[2 * F + c] = clamp(gy[c] * P_gradient_gain, -2.0f, 2.0f);
#ifdef FAR_SENSE
        input[F + c] = clamp((gx[c] + beyond[0][c]) * P_gradient_gain, -2.0f, 2.0f);
        input[2 * F + c] = clamp((gy[c] + beyond[1][c]) * P_gradient_gain, -2.0f, 2.0f);
#endif
    }
    int here = standing_on(pos, w.w[2]);
    float crowd = float(max(counts[here], 1u));
    input[96] = ftanh(cell.energy / P_energy_scale);
    input[97] = 1.0f;
    input[98] = vel.x;
    input[99] = vel.y;
    input[100] = 0.3f * fln(crowd);
    input[101] = 2.0f * uniform_draw(high(w.w[3])) - 1.0f;
    input[102] = min(float(cell.age) * 0.0005f, 1.0f);
    input[103] = 0.0f;

    // Think: one recurrent layer. Hidden values are multiples of 1/1024.
    device half* memory = memories + i * uint(HIDDEN);
    float last[HIDDEN], hidden[HIDDEN], output[OUTPUTS];
    for (int k = 0; k < HIDDEN; ++k) last[k] = float(memory[k]);
    for (int k = 0; k < HIDDEN; ++k) {
        float z = float(gene[HIDDEN_BIASES + k]);
        device const half* into = gene + INPUT_WEIGHTS + k * INPUTS;
        for (int j = 0; j < INPUTS; ++j) z += float(into[j]) * input[j];
        device const half* back = gene + RECURRENT_WEIGHTS + k * HIDDEN;
        for (int j = 0; j < HIDDEN; ++j) z += float(back[j]) * last[j];
        hidden[k] = rint(ftanh(z) * 1024.0f) * (1.0f / 1024.0f);
    }
    for (int k = 0; k < HIDDEN; ++k) memory[k] = half(hidden[k]);
    for (int k = 0; k < OUTPUTS; ++k) {
        float z = float(gene[OUTPUT_BIASES + k]);
        device const half* out = gene + OUTPUT_WEIGHTS + k * HIDDEN;
        for (int j = 0; j < HIDDEN; ++j) z += float(out[j]) * hidden[j];
        output[k] = z;
    }

    float aim[F];
    float total = aim_at(output + 4, aim);

    // Eat: shared among the organisms on this grid cell, in whole quanta
    // rounded down, so together they never take more than is there.
    float gate[F], appetite = 0.0f;
    for (int c = 0; c < F; ++c) {
        gate[c] = fsigmoid(output[4 + F + c]);
        appetite += gate[c] * float(gene[RATE + c]);
    }
    float diet = min(P_diet_breadth / max(appetite, 1.0e-6f), 1.0f);
    float thin = P_cooperative_half_saturation + 1.0e-9f;
    int taken[F];
    float eaten = 0.0f, nourishment = 0.0f, px = 0.0f, py = 0.0f;
    device const float* foods = field + here * F;
    for (int c = 0; c < F; ++c) {
        float food = foods[c];
        float grant = food * P_absorb_fraction * gate[c] * float(gene[RATE + c]);
        grant = grant * diet * (food / (food + thin)) / crowd;
        grant = min(grant, P_maximum_grant);
        taken[c] = int(floor(grant * QUANTA));
        grant = float(taken[c]) * (1.0f / QUANTA);
        eaten += grant;
#ifdef CROSSFEED
        // What it is writing itself does not feed it.
        nourishment += float(gene[c]) * grant * (1.0f - aim[c] / total);
#else
        nourishment += float(gene[c]) * grant;
#endif
        float presence = level[c] / (level[c] + P_half_presence);
        float strength = float(gene[PUSH + c]) * (1.0f + P_gate_coupling * (2.0f * gate[c] - 1.0f)) * presence;
        px += strength * gx[c];
        py += strength * gy[c];
#ifdef FAR_SENSE
        float drive = float(gene[PUSH + c]) * (1.0f + P_gate_coupling * (2.0f * gate[c] - 1.0f));
        px += drive * beyond[0][c];
        py += drive * beyond[1][c];
#endif
    }

    // Move.
    float strength = NO_PUSH ? 0.0f : P_push_strength * fexp(float(gene[PUSH_GAIN]) * 0.6931472f);
    px = px * strength;
    py = py * strength;
#ifdef PRESSURE
    // Pressure: the same spline over the count of organisms per grid cell.
    float density = 0.0f, rise_x = 0.0f, rise_y = 0.0f;
    for (int a = 0; a < 3; ++a) {
        int row = wrap(int(by) + a - 1, H) * W;
        for (int b = 0; b < 3; ++b) {
            float n = float(counts[row + wrap(int(bx) + b - 1, W)]);
            float value = wx[b] * wy[a], slope_x = sx[b] * wy[a], slope_y = wx[b] * sy[a];
            density += value * n;
            rise_x += slope_x * n;
            rise_y += slope_y * n;
        }
    }
    float over = density / P_rest_density - 1.0f;
    if (over > 0.0f) {
        float back = P_pressure_strength * over / density;
        px -= back * rise_x;
        py -= back * rise_y;
    }
#endif
    float squash = P_maximum_push / (P_maximum_push + precise::sqrt(px * px + py * py));
    float damping = clamp(P_damping * fexp(float(gene[DAMPING]) * 0.6931472f), 0.02f, 1.0f);
    vel.x = vel.x * (1.0f - damping) + px * squash + normal_draw(w.w[0]) * P_noise;
    vel.y = vel.y * (1.0f - damping) + py * squash + normal_draw(w.w[1]) * P_noise;
    float speed = precise::sqrt(vel.x * vel.x + vel.y * vel.y);
    if (speed > P_maximum_speed) {
        vel.x = vel.x * (P_maximum_speed / speed);
        vel.y = vel.y * (P_maximum_speed / speed);
    }

    // Spend, and return what is recycled along the aim.
    float spend = P_upkeep * (1.0f + float(cell.age) * P_ageing_rate);
#ifdef FAR_SENSE
    spend += P_range_cost * reach;
#endif
    spend += P_movement_cost * (vel.x * vel.x + vel.y * vel.y);
    if (output[2] > 0.0f) spend += P_write_fraction * fsigmoid(output[3]) * cell.energy;
    float left = cell.energy + nourishment - spend;
    bool died = left <= 0.0f || uniform_draw(low(w.w[3])) < P_hazard;
    float kept = died ? 0.0f : left;
    float released = max(cell.energy + eaten - kept, 0.0f);
    float recycled = released * P_recycle_fraction / total;
    for (int c = 0; c < F; ++c) {
        int change = int(floor(recycled * aim[c] * QUANTA)) - taken[c];
        if (change != 0) atomic_fetch_add_explicit(&quanta[here * F + c], change, memory_order_relaxed);
    }

    if (died) {
        cells[i].pos = float2(0.0f);
        cells[i].vel = float2(0.0f);
        cells[i].energy = 0.0f;
        cells[i].age = 0u;
        cells[i].id = uint2(0u);
        cells[i].lineage = uint2(0u);
        cells[i].key = uint2(0u);
        tints[i] = float3(0.0f);
        atomic_fetch_add_explicit(deaths, 1u, memory_order_relaxed);
        return;
    }

    // Colour, which nothing above reads (INV-09), slowly averaged so behaviour
    // shows without flicker. Zero means no tick has coloured it yet.
    float3 hue = hue_of(gene, aim, total), before = tints[i];
    tints[i] = all(before == float3(0.0f)) ? hue : mix(before, hue, 0.02f);

    cells[i].pos = float2(around(pos.x + vel.x, float(W)), around(pos.y + vel.y, float(H)));
    cells[i].vel = vel;
    cells[i].energy = kept;
    cells[i].age = cell.age + 1u;
    if (output[0] > 0.0f && kept > P_divide_minimum_energy && cell.age + 1u > COOLDOWN) {
        wants[i] = clamp(fsigmoid(output[1]), 0.15f, 0.85f);
    }
}

// --------------------------------------------- slots, in ascending slot order
// tallies holds, per block of 256 slots: free slots, organisms ready to
// divide, admitted divisions, unused. offer and rank turn counts into offsets.
kernel void v8_tally(device const Cell* cells [[buffer(0)]], device const float* wants [[buffer(1)]],
                     device uint* tallies [[buffer(2)]], uint b [[thread_position_in_grid]]) {
    if (b >= BLOCKS) return;
    uint empty = 0u, wanting = 0u;
    for (uint i = b * BLOCK; i < min((b + 1u) * BLOCK, SLOTS); ++i) {
        empty += alive(cells[i].id) ? 0u : 1u;
        wanting += wants[i] > 0.0f ? 1u : 0u;
    }
    tallies[b * 4u] = empty;
    tallies[b * 4u + 1u] = wanting;
}
kernel void v8_offer(device uint* tallies [[buffer(0)]], device Clock& clock [[buffer(1)]],
                     uint i [[thread_position_in_grid]]) {
    if (i != 0u) return;
    uint empty = 0u, wanting = 0u;
    for (uint b = 0u; b < BLOCKS; ++b) {
        uint here = tallies[b * 4u];
        tallies[b * 4u] = empty;
        empty += here;
        wanting += tallies[b * 4u + 1u];
    }
    clock.wanting = wanting;
    clock.newcomers = min(empty, SPAWNS);
    clock.room = empty - clock.newcomers;
}
kernel void v8_admit(device const Cell* cells [[buffer(0)]], device const float* wants [[buffer(1)]],
                     device uint* tallies [[buffer(2)]], device uint* open [[buffer(3)]],
                     device uint* ranks [[buffer(4)]], device const Clock& clock [[buffer(5)]],
                     uint b [[thread_position_in_grid]]) {
    if (b >= BLOCKS) return;
    uint empty = tallies[b * 4u], admitted = 0u;
    bool crowded = clock.wanting > clock.room;
    for (uint i = b * BLOCK; i < min((b + 1u) * BLOCK, SLOTS); ++i) {
        ranks[i] = 0u;
        if (!alive(cells[i].id)) { open[empty++] = i; continue; }
        if (!(wants[i] > 0.0f)) continue;
        if (crowded) {
            Words w = philox(S_BIRTH, wide(cells[i].key), clock.tick, LANE_ATTEMPT, 0ul);
            if (!(uniform_draw(low(w.w[0])) * float(clock.wanting) < float(clock.room))) continue;
        }
        ranks[i] = ++admitted;
    }
    tallies[b * 4u + 2u] = admitted;
}
kernel void v8_rank(device uint* tallies [[buffer(0)]], device Clock& clock [[buffer(1)]],
                    uint i [[thread_position_in_grid]]) {
    if (i != 0u) return;
    uint admitted = 0u;
    for (uint b = 0u; b < BLOCKS; ++b) {
        uint here = tallies[b * 4u + 2u];
        tallies[b * 4u + 2u] = admitted;
        admitted += here;
    }
    clock.admitted = min(admitted, clock.room);
}

// flife_genome::v8, operation for operation.
inline float quantize(float z) { return rint(clamp(z, -16.0f, 16.0f) * 128.0f) * (1.0f / 128.0f); }
inline float founder_gene(int g, ulong w) {
    float even = 2.0f * uniform_draw(low(w)) - 1.0f, z;
    if (g < PUSH) z = even;
    else if (g < RATE) z = uniform_draw(high(w)) < P_strong_push_fraction ? 1.7f * even : 0.1f * even;
    else if (g < DAMPING) z = uniform_draw(low(w));
    else if (g < INPUT_WEIGHTS) z = even;
    else if (g < RECURRENT_WEIGHTS) z = normal_draw(w) * P_input_weight_std;
    else if (g < HIDDEN_BIASES) z = normal_draw(w) * P_recurrent_weight_std;
    else if (g < OUTPUT_WEIGHTS) z = normal_draw(w) * 0.5f;
    else if (g < OUTPUT_BIASES) z = normal_draw(w) * P_output_weight_std;
    else {
        int o = g - OUTPUT_BIASES;
        if (o == 0) z = P_divide_bias + normal_draw(w) * 0.5f;
        else if (o < 4) z = normal_draw(w) * 0.5f;
        else if (o < 36) z = normal_draw(w) * P_aim_bias_std;
        else z = normal_draw(w) * 0.7f;
    }
    return quantize(z);
}
inline void found(device half* gene, ulong id) {
    for (int group = 0; group < GENOME / 4; ++group) {
        Words w = philox(S_FOUNDERS, id, 0ul, LANE_GENES | ulong(group), 0ul);
        for (int j = 0; j < 4; ++j) gene[group * 4 + j] = half(founder_gene(group * 4 + j, w.w[j]));
    }
}
inline float bounded(int g, float z) {
    if (g < PUSH) return clamp(z, -1.0f, 1.0f);
    if (g < RATE) return clamp(z, -2.0f, 2.0f);
    if (g < DAMPING) return clamp(z, 0.0f, 1.0f);
    if (g < INPUT_WEIGHTS) return clamp(z, -2.0f, 2.0f);
    return z;
}

kernel void v8_spawn(device Cell* cells [[buffer(0)]], device half* genomes [[buffer(1)]],
                     device half* memories [[buffer(2)]], device const uint* open [[buffer(3)]],
                     device const Clock& clock [[buffer(4)]], uint i [[thread_position_in_grid]]) {
    if (i >= clock.newcomers) return;
    uint slot = open[i];
    ulong id = clock.next_id + ulong(i);
    Words w = philox(S_FOUNDERS, id, 0ul, LANE_POSITION, 0ul);
    cells[slot].pos = float2(around(uniform_draw(low(w.w[0])) * float(W), float(W)),
                             around(uniform_draw(low(w.w[1])) * float(H), float(H)));
    cells[slot].vel = float2(0.0f);
    cells[slot].energy = FOUNDER_ENERGY;
    cells[slot].age = 0u;
    cells[slot].id = narrow(id);
    cells[slot].lineage = narrow(id);
    cells[slot].key = narrow(id);
    for (int k = 0; k < HIDDEN; ++k) memories[slot * uint(HIDDEN) + uint(k)] = 0.0h;
    found(genomes + ulong(slot) * ulong(GENOME), id);
}

kernel void v8_divide(device Cell* cells [[buffer(0)]], device half* genomes [[buffer(1)]],
                      device half* memories [[buffer(2)]], device const uint* open [[buffer(3)]],
                      device const uint* ranks [[buffer(4)]], device const uint* tallies [[buffer(5)]],
                      device const float* wants [[buffer(6)]], device packed_float3* tints [[buffer(7)]],
                      device const Clock& clock [[buffer(8)]], uint i [[thread_position_in_grid]]) {
    if (i >= SLOTS || ranks[i] == 0u) return;
    uint rank = tallies[(i / BLOCK) * 4u + 2u] + ranks[i] - 1u;
    if (rank >= clock.room) return;
    uint child = open[clock.newcomers + rank];
    ulong id = clock.next_id + ulong(clock.newcomers) + ulong(rank), parent = wide(cells[i].key);
    Words w = philox(S_BIRTH, parent, clock.tick, LANE_ATTEMPT, 0ul);
    float shared = cells[i].energy * (1.0f - P_division_loss);
    float given = shared * wants[i];
    Words offset = philox(S_BIRTH, parent, clock.tick, LANE_POSITION, 0ul);
    float2 pos = cells[i].pos;
    cells[i].energy = shared - given;
    cells[i].age = 0u;
    cells[child].pos = float2(around(pos.x + normal_draw(offset.w[0]) * P_bud_distance, float(W)),
                              around(pos.y + normal_draw(offset.w[1]) * P_bud_distance, float(H)));
    cells[child].vel = cells[i].vel;
    cells[child].energy = given;
    cells[child].age = 0u;
    cells[child].id = narrow(id);
    cells[child].lineage = cells[i].lineage;
    cells[child].key = narrow(w.w[2]);
    // A child of random genes must not wear its parent's colour.
    tints[child] = FRESH ? float3(0.0f) : float3(tints[i]);
    for (int k = 0; k < HIDDEN; ++k) memories[child * uint(HIDDEN) + uint(k)] = memories[i * uint(HIDDEN) + uint(k)];
    device const half* from = genomes + ulong(i) * ulong(GENOME);
    device half* to = genomes + ulong(child) * ulong(GENOME);
    if (FRESH) {
        found(to, w.w[2]);
        return;
    }
    bool mutates = uniform_draw(low(w.w[1])) < P_mutating_birth_probability;
    for (int group = 0; group < GENOME / 4; ++group) {
        int g = group * 4;
        if (!mutates) {
            for (int j = 0; j < 4; ++j) to[g + j] = from[g + j];
            continue;
        }
        Words chance = philox(S_MUTATION, parent, clock.tick, LANE_GENES | ulong(group), 0ul);
        for (int j = 0; j < 4; ++j) {
            float z = float(from[g + j]);
            if (uniform_draw(low(chance.w[j])) < (g + j < INPUT_WEIGHTS ? P_chemistry_probability : P_weight_probability)) {
                Words change = philox(S_MUTATION, parent, clock.tick, LANE_GENES | ulong(group), 1ul);
                z = quantize(bounded(g + j, z + normal_draw(change.w[j]) * P_mutation_std));
            }
            to[g + j] = half(z);
        }
    }
}

kernel void v8_finish(device Clock& clock [[buffer(0)]], device uint* deaths [[buffer(1)]],
                      uint i [[thread_position_in_grid]]) {
    if (i != 0u) return;
    clock.tick += 1ul;
    clock.next_id += ulong(clock.newcomers + clock.admitted);
    clock.births += ulong(clock.admitted);
    clock.spawned += ulong(clock.newcomers);
    clock.refused += ulong(clock.wanting - clock.admitted);
    clock.deaths += ulong(deaths[0]);
    deaths[0] = 0u;
    clock.row += 1u;
}

// ---------- picture (INV-09): each pixel shows the nearest organism's disc
struct View {
    packed_float2 centre;
    float scale, radius, exposure;
    uint width, height, slot;
};

// Copy one slot's body, genome and memory out, so that a look at one organism
// does not read every genome back.
kernel void v8_fetch(device const uint* cells [[buffer(0)]], device const uint* genomes [[buffer(1)]],
                     device const uint* hidden [[buffer(2)]], device const View& view [[buffer(3)]],
                     device uint* specimen [[buffer(4)]], uint i [[thread_position_in_grid]]) {
    const uint body = uint(sizeof(Cell) / 4), genes = uint(GENOME) / 2u, memory = uint(HIDDEN) / 2u;
    ulong slot = view.slot;
    if (i < body) {
        specimen[i] = cells[slot * body + i];
    } else if (i - body < genes) {
        specimen[i] = genomes[slot * genes + (i - body)];
    } else if (i - body - genes < memory) {
        specimen[i] = hidden[slot * memory + (i - body - genes)];
    }
}

kernel void v8_clear(device ulong* nearest_cell [[buffer(0)]], device const View& view [[buffer(1)]],
                     device uint* crowd [[buffer(2)]], uint i [[thread_position_in_grid]]) {
    if (i < view.width * view.height) nearest_cell[i] = ~0ul;
    if (i < uint(W * H)) crowd[i] = 0u;
}
kernel void v8_splat(device const Cell* cells [[buffer(0)]], device atomic_ulong* nearest_cell [[buffer(1)]],
                     device const View& view [[buffer(2)]], device atomic_uint* crowd [[buffer(3)]],
                     uint i [[thread_position_in_grid]]) {
    if (i >= SLOTS || !alive(cells[i].id)) return;
    int home = min(int(cells[i].pos.y), H - 1) * W + min(int(cells[i].pos.x), W - 1);
    atomic_fetch_add_explicit(&crowd[home], 1u, memory_order_relaxed);
    float2 size = float2(float(W), float(H));
    float2 middle = 0.5f * float2(float(view.width), float(view.height));
    float r = max(view.radius * view.scale, 0.75f);
    float2 d = float2(cells[i].pos) - float2(view.centre);
    d -= size * round(d / size);
    // A frame wider than the world shows it repeated.
    int2 reach = int2(floor((middle + r) / (size * view.scale) + 0.5f));
    for (int ty = -reach.y; ty <= reach.y; ++ty) {
        for (int tx = -reach.x; tx <= reach.x; ++tx) {
            float2 q = (d + size * float2(float(tx), float(ty))) * view.scale + middle;
            int x0 = max(0, int(floor(q.x - r))), x1 = min(int(view.width) - 1, int(ceil(q.x + r)));
            int y0 = max(0, int(floor(q.y - r))), y1 = min(int(view.height) - 1, int(ceil(q.y + r)));
            for (int y = y0; y <= y1; ++y) {
                for (int x = x0; x <= x1; ++x) {
                    float2 k = float2(float(x), float(y)) + 0.5f - q;
                    float dd = dot(k, k) / (r * r);
                    if (dd > 1.0f) continue;
                    ulong key = (ulong(uint(dd * 4.0e9f)) << 32) | ulong(i);
                    atomic_min_explicit(&nearest_cell[uint(y) * view.width + uint(x)], key, memory_order_relaxed);
                }
            }
        }
    }
}
inline float3 hsv(float h, float s, float v) {
    float3 k = abs(fract(h + float3(1.0f, 2.0f / 3.0f, 1.0f / 3.0f)) * 6.0f - 3.0f);
    return v * mix(float3(1.0f), clamp(k - 1.0f, 0.0f, 1.0f), s);
}
// The colour of an organism that no tick has coloured yet: a newcomer, or
// anyone in a world just reopened. Memory is what the last tick acted on, so
// it gives back that tick's aim.
inline float3 first_hue(device const half* gene, device const half* memory) {
    float wish[F], aim[F];
    for (int c = 0; c < F; ++c) {
        float z = float(gene[OUTPUT_BIASES + 4 + c]);
        device const half* out = gene + OUTPUT_WEIGHTS + (4 + c) * HIDDEN;
        for (int j = 0; j < HIDDEN; ++j) z += float(out[j]) * float(memory[j]);
        wish[c] = z;
    }
    float total = aim_at(wish, aim);
    return hue_of(gene, aim, total);
}
kernel void v8_shade(device const ulong* nearest_cell [[buffer(0)]], device const Cell* cells [[buffer(1)]],
                     device const packed_float3* tints [[buffer(2)]], device const View& view [[buffer(3)]],
                     device uchar4* out [[buffer(4)]], device const uint* crowd [[buffer(5)]],
                     device const half* genomes [[buffer(6)]], device const half* memories [[buffer(7)]],
                     uint2 id [[thread_position_in_grid]]) {
    if (id.x >= view.width || id.y >= view.height) return;
    uint at = id.y * view.width + id.x;
    ulong z = nearest_cell[at];
    if (z == ~0ul) {
        out[at] = uchar4(0, 0, 0, 255);
        return;
    }
    uint i = uint(z);
    float3 t = tints[i];
    if (all(t == float3(0.0f))) t = first_hue(genomes + ulong(i) * ulong(GENOME), memories + i * uint(HIDDEN));
    float3 colour = hsv(atan2(t.y, t.x) / 6.2831853f, clamp(0.45f + 0.16f * length(t.xy), 0.35f, 0.96f),
                        clamp(0.82f + 0.07f * t.z, 0.55f, 1.0f));
    float r = view.radius * view.scale;
    float2 size = float2(float(W), float(H));
    float2 middle = 0.5f * float2(float(view.width), float(view.height));
    float2 here = (float2(id) + 0.5f - middle) / view.scale + float2(view.centre);
    float afar = clamp((6.0f - r) / 3.0f, 0.0f, 1.0f);
    if (afar > 0.0f) {
        // Discs drawn over each other cannot be counted, so show the crowding,
        // smoothed over three grid cells each way, as brightness.
        float2 q = here - 0.5f, base = floor(q + 0.5f), f = q - base;
        float2 w[3] = {0.5f * (0.5f - f) * (0.5f - f), 0.75f - f * f, 0.5f * (0.5f + f) * (0.5f + f)};
        float density = 0.0f;
        for (int a = 0; a < 3; ++a) {
            int row = int(base.y) + a - 1;
            row = (row % H + H) % H;
            for (int b = 0; b < 3; ++b) {
                int column = int(base.x) + b - 1;
                density += w[b].x * w[a].y * float(crowd[row * W + (column % W + W) % W]);
            }
        }
        float light = 0.22f + 0.98f * density / (density + P_half_brightness_density);
        colour *= mix(1.0f, light, afar);
    }
    if (r > 5.0f) {
        // Close up, light each disc and darken where it meets a neighbour.
        float2 p = here - float2(cells[i].pos);
        p -= size * round(p / size);
        float light = 0.80f + 0.30f * dot(p / view.radius, float2(-0.6f, -0.7f));
        float e = float(max(1, int(r * 0.07f)));
        float2 edge = float2(0.0f);
        for (int a = 0; a < 8; ++a) {
            float2 way = float2(cos(float(a) * 0.7853982f), sin(float(a) * 0.7853982f));
            int2 q = int2(id) + int2(rint(way * e));
            if (q.x < 0 || q.y < 0 || q.x >= int(view.width) || q.y >= int(view.height)) continue;
            if (uint(nearest_cell[uint(q.y) * view.width + uint(q.x)]) != i) edge += way;
        }
        float n = length(edge);
        if (n > 0.0f) light *= 0.55f - 0.40f * dot(edge / n, float2(0.6f, 0.7f)) * min(n, 1.0f);
        colour *= light;
    }
    out[at] = uchar4(uchar3(clamp(colour * view.exposure, 0.0f, 1.0f) * 255.0f), 255);
}
