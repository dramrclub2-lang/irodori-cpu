// The ARM sets' side of the codec's residual convolutions through 32-point DFTs (spectral.h): the convolution alone,
// and the residual unit built on it.

#include <cstring>
#include <stdexcept>

#include "neon-products.h"
#include "spectral.h"

namespace irodori::neon {

namespace {

// spectral::Fft's operations on 4 channels at once. The file is built without contraction (CMakeLists.txt): GCC would
// otherwise fuse a mul and an add that the plain kernels round apart.
struct Lanes {
    using V = float32x4_t;
    static V add(V a, V b) { return vaddq_f32(a, b); }
    static V sub(V a, V b) { return vsubq_f32(a, b); }
    static V mul(V a, V b) { return vmulq_f32(a, b); }
    static V fmadd(V a, V b, V c) { return vfmaq_f32(c, a, b); }
    static V fmsub(V a, V b, V c) { return vfmaq_f32(vnegq_f32(c), a, b); }
    static V neg(V a) { return vnegq_f32(a); }
    static V set(float v) { return vdupq_n_f32(v); }
};
using Fft = spectral::Fft<Lanes>;

// A group of blocks of one phase goes through its products together, so that each bin's weights are read once for
// them: 16 blocks are 32 rows of a complex bin and 416 outputs.
constexpr int64_t kGroupBlocks = 16;

thread_local Scratch<float> t_spec_local, t_spec_scales, t_spec_y, t_spec_h, t_spec_a, t_spec_tmp;
thread_local Scratch<uint8_t> t_spec_rows, t_spec_rows2;

/**
 * A bin's input rows of a block in their form from its values v: a real bin's one row of c; a complex bin's [Ur, Ui]
 * rounded once, then the rows [Ur, -Ui] and [Ui, Ur], `bytes` apart. Negating a rounded value flips its sign, which
 * rounding the negated value gives too, int8's |q| being at most 127.
 */
void store_rows(Form f, const float * v, bool complex, int64_t c, uint8_t * r0, int64_t bytes, float * scale) {
    round_row(f, complex ? 2 * c : c, v, r0, scale);
    if (!complex) return;
    uint8_t * r1 = r0 + bytes;
    if (f == Form::Int8) {
        scale[1] = scale[0];
        int8_t * q0 = reinterpret_cast<int8_t *>(r0), * q1 = reinterpret_cast<int8_t *>(r1);
        for (int64_t i = 0; i < c; i += 16) {
            const int8x16_t re = vld1q_s8(q0 + i), im = vld1q_s8(q0 + c + i);
            vst1q_s8(q1 + i, im);
            vst1q_s8(q1 + c + i, re);
            vst1q_s8(q0 + c + i, vnegq_s8(im));
        }
        std::memset(q1 + 2 * c, 0, (size_t) (bytes - 2 * c));
        return;
    }
    if (f == Form::BF16) {
        uint16_t * b0 = reinterpret_cast<uint16_t *>(r0), * b1 = reinterpret_cast<uint16_t *>(r1);
        for (int64_t i = 0; i < c; i += 8) {
            const uint16x8_t re = vld1q_u16(b0 + i), im = vld1q_u16(b0 + c + i);
            vst1q_u16(b1 + i, im);
            vst1q_u16(b1 + c + i, re);
            vst1q_u16(b0 + c + i, veorq_u16(im, vdupq_n_u16(0x8000)));
        }
        return;
    }
    float * f0 = reinterpret_cast<float *>(r0), * f1 = reinterpret_cast<float *>(r1);
    for (int64_t i = 0; i < c; i += 4) {
        const float32x4_t re = vld1q_f32(f0 + i), im = vld1q_f32(f0 + c + i);
        vst1q_f32(f1 + i, im);
        vst1q_f32(f1 + c + i, re);
        vst1q_f32(f0 + c + i, vnegq_f32(im));
    }
}

/**
 * Outputs s0 to s1 of one phase of the spectral convolution (s0 a multiple of spectral::kStep, at most kGroupBlocks
 * blocks), bias added, into h[(s - s0) * c]. Input frame s of the phase is row(s): its c values, or null for zeros;
 * with `pre`, its snake is taken as it is read, as snake_row() takes it.
 */
template <class Row>
void spectral_rows(const Isa & isa, const Packed * bins, int64_t c, int64_t s0, int64_t s1, const Row & row, const Snake * pre,
                   const float * bias, float * h) {
    using namespace spectral;
    const int64_t nb = (s1 - s0 + kStep - 1) / kStep;
    const Form f = form(isa, bins[0].format);
    int64_t rows[kBins], at_bytes[kBins], at_rows[kBins], total_bytes = 0, total_rows = 0;
    for (int b = 0; b < kBins; b++) {
        rows[b] = is_real(b) ? nb : 2 * nb;
        at_bytes[b] = total_bytes;
        at_rows[b] = total_rows;
        total_bytes += rows[b] * row_bytes(f, bins[b].in);
        total_rows += rows[b];
    }
    float * local = t_spec_local.get(kBins * 2 * c);
    uint8_t * x = t_spec_rows.get(total_bytes);
    float * scales = t_spec_scales.get(total_rows);
    float * y = t_spec_y.get(total_rows * c);
    for (int64_t j = 0; j < nb; j++) {
        const int64_t first = s0 + j * kStep - kReach;
        const float * src[kSize];
        for (int n = 0; n < kSize; n++) src[n] = row(first + n);
        for (int64_t g = 0; g < c; g += 4) {
            float32x4_t u[kSize], ur[kBins], ui[kBins];
            for (int n = 0; n < kSize; n++) {
                if (!src[n]) {
                    u[n] = set(0);
                    continue;
                }
                const float32x4_t v = vld1q_f32(src[n] + g);
                u[n] = pre ? snake_ps(v, *pre, g, 4) : v;
            }
            Fft::forward(u, ur, ui);
            for (int b = 0; b < kBins; b++) {
                vst1q_f32(local + b * 2 * c + g, ur[b]);
                if (!is_real(b)) vst1q_f32(local + b * 2 * c + c + g, ui[b]);
            }
        }
        for (int b = 0; b < kBins; b++) {
            const int64_t bytes = row_bytes(f, bins[b].in), at = is_real(b) ? j : 2 * j;
            store_rows(f, local + b * 2 * c, !is_real(b), c, x + at_bytes[b] + at * bytes, bytes, scales + at_rows[b] + at);
        }
    }
    const std::vector<float> zero_bias((size_t) c, 0.0f);
    for (int b = 0; b < kBins; b++) {
        const Product q{y + at_rows[b] * c, c, rows[b], &bins[b], zero_bias.data(), f == Form::Int8 ? scales + at_rows[b] : nullptr,
                        {{x + at_bytes[b], 0, 0, rows[b], 0}}, 1};
        run_rows(isa, q, 0, rows[b], 0, panels(bins[b].out, layout(isa, bins[b].format)));
    }
    for (int64_t j = 0; j < nb; j++) {
        const int64_t outputs = std::min<int64_t>(kStep, s1 - s0 - j * kStep);
        for (int64_t g = 0; g < c; g += 4) {
            float32x4_t yr[kBins], yi[kBins], v[kSize];
            for (int b = 0; b < kBins; b++) {
                const float * yb = y + at_rows[b] * c + g;
                yr[b] = vld1q_f32(yb + (is_real(b) ? j : 2 * j) * c);
                yi[b] = is_real(b) ? set(0) : vld1q_f32(yb + (2 * j + 1) * c);
            }
            Fft::inverse(yr, yi, v);
            const float32x4_t bv = vld1q_f32(bias + g);
            for (int64_t m = 0; m < outputs; m++) vst1q_f32(h + (j * kStep + m) * c + g, vaddq_f32(v[m], bv));
        }
    }
}

int64_t spectral_channels(const Packed * bins) {
    const int64_t c = bins[0].in;
    if (bins[0].format == Format::F16 || bins[0].format == Format::Q8_0 || c % 16 != 0 || bins[1].in != 2 * c || bins[1].out != c) {
        throw std::logic_error("a spectral convolution is packed F32, BF16 or int8 for channels a multiple of 16");
    }
    return c;
}

}  // namespace

void spectral_unit(const Isa & isa, float * x, int64_t t, const ResidualUnit & u) {
    using namespace spectral;
    const Packed & w2 = *u.conv2;
    const int64_t c = spectral_channels(u.spectrum), d = u.dilation;
    if (w2.k != 1 || w2.in != c || w2.out != c) throw std::logic_error("a spectral residual unit's conv2 is not a linear layer back to its input");
    const Blocks blocks{t, d};
    struct Group {
        int64_t p, s0, s1;
    };
    std::vector<Group> groups;
    for (int64_t p = 0; p < d; p++) {
        const int64_t frames = blocks.frames(p);
        for (int64_t s0 = 0; s0 < frames; s0 += kGroupBlocks * kStep) groups.push_back({p, s0, std::min(frames, s0 + kGroupBlocks * kStep)});
    }
    // A group writes its sums over its input, so its neighbours read the frames beyond them from copies.
    std::vector<float> halo(groups.size() * 2 * kReach * (size_t) c);
    for (size_t i = 0; i < groups.size(); i++) {
        const Group & g = groups[i];
        for (int64_t k = 0; k < 2 * kReach; k++) {
            const int64_t s = k < kReach ? g.s0 - kReach + k : g.s1 + k - kReach;
            if (s >= 0 && s < blocks.frames(g.p)) std::memcpy(&halo[(i * 2 * kReach + (size_t) k) * (size_t) c], x + (s * d + g.p) * c, (size_t) c * 4);
        }
    }
    parallel_for((int64_t) groups.size(), [&](int64_t i) {
        const Group & g = groups[(size_t) i];
        const int64_t frames = blocks.frames(g.p), n = g.s1 - g.s0;
        const float * near = &halo[(size_t) (i * 2 * kReach * c)];
        auto row = [&](int64_t s) -> const float * {
            if (s < 0 || s >= frames) return nullptr;
            if (s < g.s0) return near + (s - g.s0 + kReach) * c;
            if (s >= g.s1) return near + (kReach + s - g.s1) * c;
            return x + (s * d + g.p) * c;
        };
        float * h = t_spec_h.get(n * c);
        spectral_rows(isa, u.spectrum, c, g.s0, g.s1, row, &u.snake1, u.bias1, h);
        const Form f2 = form(isa, w2.format);
        const int64_t bytes = row_bytes(f2, c);
        uint8_t * in = t_spec_rows2.get(n * bytes);
        float * scales = t_spec_scales.get(n);
        float * tmp = t_spec_tmp.get(c);
        for (int64_t r = 0; r < n; r++) snake_round_row(f2, c, h + r * c, u.snake2, tmp, in + r * bytes, scales + r);
        float * a = t_spec_a.get(n * c);
        const Product q{a, c, n, &w2, u.bias2, f2 == Form::Int8 ? scales : nullptr, {{in, 0, 0, n, 0}}, 1};
        run_rows(isa, q, 0, n, 0, panels(c, layout(isa, w2.format)));
        for (int64_t r = 0; r < n; r++) {
            float * xr = x + ((g.s0 + r) * d + g.p) * c;
            for (int64_t k = 0; k < c; k += 4) vst1q_f32(xr + k, vaddq_f32(vld1q_f32(xr + k), vld1q_f32(a + r * c + k)));
        }
    });
}

void conv1d_spectral(const Isa & isa, const float * x, int64_t t, const Packed * bins, const float * bias, int64_t dilation, float * y) {
    using namespace spectral;
    const int64_t c = spectral_channels(bins), d = dilation;
    const Blocks blocks{t, d};
    std::vector<std::pair<int64_t, int64_t>> groups;  // (phase, first output)
    for (int64_t p = 0; p < d; p++) {
        for (int64_t s0 = 0; s0 < blocks.frames(p); s0 += kGroupBlocks * kStep) groups.push_back({p, s0});
    }
    parallel_for((int64_t) groups.size(), [&](int64_t i) {
        const int64_t p = groups[(size_t) i].first, s0 = groups[(size_t) i].second;
        const int64_t frames = blocks.frames(p), s1 = std::min(frames, s0 + kGroupBlocks * kStep);
        auto row = [&](int64_t s) -> const float * { return s >= 0 && s < frames ? x + (s * d + p) * c : nullptr; };
        float * h = t_spec_h.get((s1 - s0) * c);
        spectral_rows(isa, bins, c, s0, s1, row, nullptr, bias, h);
        for (int64_t s = s0; s < s1; s++) std::memcpy(y + (s * d + p) * c, h + (s - s0) * c, (size_t) c * 4);
    });
}

void release_spectral_scratch() {
    t_spec_local = {};
    t_spec_scales = {};
    t_spec_y = {};
    t_spec_h = {};
    t_spec_a = {};
    t_spec_tmp = {};
    t_spec_rows = {};
    t_spec_rows2 = {};
}

}  // namespace irodori::neon
