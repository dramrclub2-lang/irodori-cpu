// The AVX-512 side of the codec's residual convolutions through 32-point DFTs (spectral.h): the convolution alone,
// and the residual unit built on it.

#include <immintrin.h>

#include <algorithm>
#include <cstring>
#include <stdexcept>
#include <vector>

#include "avx512-products.h"
#include "numeric.h"
#include "spectral.h"

namespace irodori {
namespace avx512 {

namespace {

// spectral::Fft's operations on 16 channels at once.
struct Lanes {
    using V = __m512;
    static V add(V a, V b) { return _mm512_add_ps(a, b); }
    static V sub(V a, V b) { return _mm512_sub_ps(a, b); }
    static V mul(V a, V b) { return _mm512_mul_ps(a, b); }
    static V fmadd(V a, V b, V c) { return _mm512_fmadd_ps(a, b, c); }
    static V fmsub(V a, V b, V c) { return _mm512_fmsub_ps(a, b, c); }
    static V neg(V a) { return _mm512_castsi512_ps(_mm512_xor_si512(_mm512_castps_si512(a), _mm512_set1_epi32(INT32_MIN))); }
    static V set(float v) { return _mm512_set1_ps(v); }
};
using Fft = spectral::Fft<Lanes>;

/**
 * The first channel of the vector at i = 0, 16, ... < c: the last vector ends at the last channel, so at 24 channels it
 * takes 8 of them again, whose values it writes again. A row's channels are loaded and stored whole, without masks.
 */
inline int64_t lane(int64_t i, int64_t c) { return std::min(i, c - 16); }

// Blocks go through their products in groups across phases so that tiles stay full and bin weights are read once per
// group; for c <= 192 (chunked blk.2/blk.3), 32 blocks halve bin-weight traffic while keeping scratch inside L2.
inline int64_t group_blocks(int64_t c) { return c <= 192 ? 32 : 16; }

/** Blocks one after the other in a phase: its outputs s0 to s1, s0 a multiple of spectral::kStep. */
struct Piece {
    int64_t phase, s0, s1;
};

/** All blocks of `dilation` phases as pieces; group g has the pieces first[g] to first[g + 1]. */
struct Groups {
    std::vector<Piece> pieces;
    std::vector<size_t> first;

    Groups(const spectral::Blocks & blocks, int64_t dilation, int64_t size) {
        int64_t room = 0;
        for (int64_t p = 0; p < dilation; p++) {
            for (int64_t s0 = 0, frames = blocks.frames(p); s0 < frames;) {
                if (room == 0) {
                    first.push_back(pieces.size());
                    room = size;
                }
                const int64_t s1 = std::min(frames, s0 + room * spectral::kStep);
                pieces.push_back({p, s0, s1});
                room -= (s1 - s0 + spectral::kStep - 1) / spectral::kStep;
                s0 = s1;
            }
        }
        first.push_back(pieces.size());
    }
    int64_t size() const { return (int64_t) first.size() - 1; }
};

// Floats between two bins' sums. Without them the 17 bins that a transform reads lie multiples of 4 KB apart at 96
// channels or more, colliding in L1d.
constexpr int64_t kSkew = 64;

thread_local Scratch<float> t_spec_local, t_spec_scales, t_spec_scales2, t_spec_y, t_spec_h, t_spec_a, t_spec_blk, t_spec_carry;
thread_local Scratch<uint8_t> t_spec_u8, t_spec_u8b;
thread_local std::vector<float> t_spec_zero_bias;
thread_local std::vector<uint8_t> t_spec_zeros;

const float * zero_bias_of(int64_t c) {
    if ((int64_t) t_spec_zero_bias.size() < c) t_spec_zero_bias.assign((size_t) c, 0.0f);
    return t_spec_zero_bias.data();
}

const uint8_t * zeros_of(int64_t n) {
    if ((int64_t) t_spec_zeros.size() < n) t_spec_zeros.assign((size_t) n, 0);
    return t_spec_zeros.data();
}

/**
 * A bin's input rows of a block in the bins' format from its values v (with max magnitude m already known for int8):
 * a real bin's one row of c; a complex bin's [Ur, -Ui] and [Ui, Ur], rb bytes apart, written in one pass without
 * reloading r0. Negating a rounded value flips its sign, which rounding the negated value gives too; int8's |q| <= 127,
 * so 0 - u negates q + 128.
 */
void store_rows(const Packed & w, const float * v, bool complex, int64_t c, float m, uint8_t * r0, int64_t rb, float * scale) {
    if (!complex) {
        if (w.format == Format::F32) {
            std::memcpy(r0, v, (size_t) c * 4);
        } else if (w.format == Format::BF16) {
            round_row(w, v, reinterpret_cast<uint16_t *>(r0), nullptr, nullptr);
        } else {
            *scale = quantize_row(v, c, m, r0);
        }
        return;
    }
    uint8_t * r1 = r0 + rb;
    if (w.format == Format::F32) {
        float * f0 = reinterpret_cast<float *>(r0), * f1 = reinterpret_cast<float *>(r1);
        for (int64_t at = 0; at < c; at += 16) {
            const int64_t i = lane(at, c);
            const __m512 re = _mm512_loadu_ps(v + i), im = _mm512_loadu_ps(v + c + i);
            _mm512_storeu_ps(f0 + i, re);
            _mm512_storeu_ps(f0 + c + i, Lanes::neg(im));
            _mm512_storeu_ps(f1 + i, im);
            _mm512_storeu_ps(f1 + c + i, re);
        }
        return;
    }
    if (w.format == Format::BF16) {
        uint16_t * b0 = reinterpret_cast<uint16_t *>(r0), * b1 = reinterpret_cast<uint16_t *>(r1);
        const __m256i sign = _mm256_set1_epi16((short) 0x8000);
        for (int64_t at = 0; at < c; at += 16) {
            const int64_t i = lane(at, c);
            const __m256i re = narrow(_mm512_loadu_ps(v + i));
            const __m256i im = narrow(_mm512_loadu_ps(v + c + i));
            _mm256_storeu_si256(reinterpret_cast<__m256i *>(b0 + i), re);
            _mm256_storeu_si256(reinterpret_cast<__m256i *>(b0 + c + i), _mm256_xor_si256(im, sign));
            _mm256_storeu_si256(reinterpret_cast<__m256i *>(b1 + i), im);
            _mm256_storeu_si256(reinterpret_cast<__m256i *>(b1 + c + i), re);
        }
        return;
    }
    const __m512 inverse = inverse_scale(m);
    scale[0] = scale[1] = m / 127.0f;
    int64_t at = 0;
    for (; at + 64 <= c; at += 64) {
        const int64_t i = at;
        const __m512i re = quantize_64(v + i, inverse), im = quantize_64(v + c + i, inverse);
        _mm512_storeu_si512(r0 + i, re);
        _mm512_storeu_si512(r0 + c + i, _mm512_sub_epi8(_mm512_setzero_si512(), im));
        _mm512_storeu_si512(r1 + i, im);
        _mm512_storeu_si512(r1 + c + i, re);
    }
    for (; at < c; at += 16) {
        const int64_t i = lane(at, c);
        const __m128i re = quantize_16(_mm512_loadu_ps(v + i), inverse), im = quantize_16(_mm512_loadu_ps(v + c + i), inverse);
        _mm_storeu_si128(reinterpret_cast<__m128i *>(r0 + i), re);
        _mm_storeu_si128(reinterpret_cast<__m128i *>(r0 + c + i), _mm_sub_epi8(_mm_setzero_si128(), im));
        _mm_storeu_si128(reinterpret_cast<__m128i *>(r1 + i), im);
        _mm_storeu_si128(reinterpret_cast<__m128i *>(r1 + c + i), re);
    }
    if (rb > 2 * c) {
        std::memset(r0 + 2 * c, 0x80, (size_t) (rb - 2 * c));
        std::memset(r1 + 2 * c, 0x80, (size_t) (rb - 2 * c));
    }
}

void forward_rows(const float * const * src, const Snake * pre, bool carried, int64_t c, float * carry, float * local, float * bin_max) {
    using namespace spectral;
    constexpr int kShared = 2 * kReach;
    const int first = carried ? kShared : 0;
    const int64_t room = (c + 15) / 16 * 16;  // each vector carries all of its channels, those it takes again too
    __m512 bmax[kBins];
    if (bin_max) {
        for (int b = 0; b < kBins; b++) bmax[b] = _mm512_setzero_ps();
    }
    for (int64_t at = 0; at < c; at += 16) {
        const int64_t g = lane(at, c);
        __m512 u[kSize], ur[kBins], ui[kBins];
        if (carried) {
            for (int n = 0; n < kShared; n++) u[n] = _mm512_loadu_ps(carry + n * room + at);
        }
        if (pre) {
            const __m512 alpha = _mm512_loadu_ps(pre->alpha + g);
            const __m512 inv_alpha = _mm512_loadu_ps(pre->inv_alpha + g);
            for (int n = first; n < kSize; n++) {
                if (!src[n]) {
                    u[n] = _mm512_setzero_ps();
                } else {
                    const __m512 v = _mm512_loadu_ps(src[n] + g);
                    u[n] = _mm512_fmadd_ps(sin2_ps(_mm512_mul_ps(v, alpha)), inv_alpha, v);
                }
            }
        } else {
            for (int n = first; n < kSize; n++) u[n] = src[n] ? _mm512_loadu_ps(src[n] + g) : _mm512_setzero_ps();
        }
        for (int n = 0; n < kShared; n++) _mm512_storeu_ps(carry + n * room + at, u[kStep + n]);
        Fft::forward(u, ur, ui);
        for (int b = 0; b < kBins; b++) {
            _mm512_storeu_ps(local + b * 2 * c + g, ur[b]);
            if (bin_max) bmax[b] = _mm512_max_ps(bmax[b], _mm512_abs_ps(ur[b]));
            if (!is_real(b)) {
                _mm512_storeu_ps(local + b * 2 * c + c + g, ui[b]);
                if (bin_max) bmax[b] = _mm512_max_ps(bmax[b], _mm512_abs_ps(ui[b]));
            }
        }
    }
    if (bin_max) {
        for (int b = 0; b < kBins; b++) bin_max[b] = _mm512_reduce_max_ps(bmax[b]);
    }
}

void inverse_rows(const float * const * yr, const float * const * yi, const float * bias, int64_t c, int64_t outputs, float * h) {
    using namespace spectral;
    for (int64_t at = 0; at < c; at += 16) {
        const int64_t g = lane(at, c);
        __m512 re[kBins], im[kBins], v[kSize];
        for (int b = 0; b < kBins; b++) {
            re[b] = _mm512_loadu_ps(yr[b] + g);
            im[b] = is_real(b) ? _mm512_setzero_ps() : _mm512_loadu_ps(yi[b] + g);
        }
        Fft::inverse(re, im, v);
        const __m512 bv = _mm512_loadu_ps(bias + g);
        for (int64_t m = 0; m < outputs; m++) _mm512_storeu_ps(h + m * c + g, _mm512_add_ps(v[m], bv));
    }
}

void inverse_snake_round_block(Format f2, const float * const * yr, const float * const * yi, const float * bias, const Snake & s2,
                               int64_t c, int64_t outputs, float * blk, uint8_t * dst, int64_t rb, float * scales) {
    using namespace spectral;
    if (f2 == Format::Int8) {
        __m512 rmax[kStep];
        for (int64_t m = 0; m < outputs; m++) rmax[m] = _mm512_setzero_ps();
        for (int64_t at = 0; at < c; at += 16) {
            const int64_t g = lane(at, c);
            __m512 re[kBins], im[kBins], v[kSize];
            for (int b = 0; b < kBins; b++) {
                re[b] = _mm512_loadu_ps(yr[b] + g);
                im[b] = is_real(b) ? _mm512_setzero_ps() : _mm512_loadu_ps(yi[b] + g);
            }
            Fft::inverse(re, im, v);
            const __m512 bv = _mm512_loadu_ps(bias + g);
            const __m512 al = _mm512_loadu_ps(s2.alpha + g);
            const __m512 ial = _mm512_loadu_ps(s2.inv_alpha + g);
            for (int64_t m = 0; m < outputs; m++) {
                const __m512 hv = _mm512_add_ps(v[m], bv);
                const __m512 sv = _mm512_fmadd_ps(sin2_ps(_mm512_mul_ps(hv, al)), ial, hv);
                _mm512_storeu_ps(blk + m * c + g, sv);
                rmax[m] = _mm512_max_ps(rmax[m], _mm512_abs_ps(sv));
            }
        }
        for (int64_t m = 0; m < outputs; m++) {
            scales[m] = quantize_row(blk + m * c, c, _mm512_reduce_max_ps(rmax[m]), dst + m * rb);
        }
        return;
    }
    for (int64_t at = 0; at < c; at += 16) {
        const int64_t g = lane(at, c);
        __m512 re[kBins], im[kBins], v[kSize];
        for (int b = 0; b < kBins; b++) {
            re[b] = _mm512_loadu_ps(yr[b] + g);
            im[b] = is_real(b) ? _mm512_setzero_ps() : _mm512_loadu_ps(yi[b] + g);
        }
        Fft::inverse(re, im, v);
        const __m512 bv = _mm512_loadu_ps(bias + g);
        const __m512 al = _mm512_loadu_ps(s2.alpha + g);
        const __m512 ial = _mm512_loadu_ps(s2.inv_alpha + g);
        for (int64_t m = 0; m < outputs; m++) {
            const __m512 hv = _mm512_add_ps(v[m], bv);
            const __m512 sv = _mm512_fmadd_ps(sin2_ps(_mm512_mul_ps(hv, al)), ial, hv);
            if (f2 == Format::BF16) {
                _mm256_storeu_si256(reinterpret_cast<__m256i *>(reinterpret_cast<uint16_t *>(dst + m * rb) + g), narrow(sv));
            } else {
                _mm512_storeu_ps(reinterpret_cast<float *>(dst + m * rb) + g, sv);
            }
        }
    }
}

struct Conv2Sink {
    Format format;
    Snake snake2;
    uint8_t * dst;
    int64_t rb;
    float * scales;
};

template <class Row>
void spectral_rows(const Products & products, const Packed * bins, int64_t c, const Piece * pieces, int64_t n, const Row & row,
                   const Snake * pre, const float * bias, float * h, const Conv2Sink * sink) {
    using namespace spectral;
    int64_t nb = 0;
    for (int64_t i = 0; i < n; i++) nb += (pieces[i].s1 - pieces[i].s0 + kStep - 1) / kStep;
    int64_t rows[kBins], at_u8[kBins], at_rows[kBins], at_y[kBins], u8_bytes = 0, total_rows = 0;
    for (int b = 0; b < kBins; b++) {
        rows[b] = is_real(b) ? nb : 2 * nb;
        at_u8[b] = u8_bytes;
        at_rows[b] = total_rows;
        at_y[b] = total_rows * c + b * kSkew;
        u8_bytes += rows[b] * row_bytes(bins[b]);
        total_rows += rows[b];
    }
    float * local = t_spec_local.get(kBins * 2 * c);
    float * carry = t_spec_carry.get(2 * kReach * (c + 15));
    uint8_t * u8 = t_spec_u8.get(u8_bytes);
    float * scales = t_spec_scales.get(total_rows);
    float * y = t_spec_y.get(total_rows * c + kBins * kSkew);
    float bin_max[kBins];
    float * bmax_ptr = bins[0].format == Format::Int8 ? bin_max : nullptr;
    for (int64_t i = 0, j = 0; i < n; i++) {
        for (int64_t s = pieces[i].s0; s < pieces[i].s1; s += kStep, j++) {
            const float * src[kSize];
            for (int k = 0; k < kSize; k++) src[k] = row(i, s - kReach + k);
            forward_rows(src, pre, s > pieces[i].s0, c, carry, local, bmax_ptr);
            for (int b = 0; b < kBins; b++) {
                const int64_t rb = row_bytes(bins[b]);
                const int64_t at = is_real(b) ? j : 2 * j;
                store_rows(bins[b], local + b * 2 * c, !is_real(b), c, bmax_ptr ? bin_max[b] : 0.0f, u8 + at_u8[b] + at * rb, rb,
                           scales + at_rows[b] + at);
            }
        }
    }
    const float * zero_bias = zero_bias_of(c);
    const uint8_t * zeros = zeros_of(8 * c);
    const float zero_scale = 0.0f;
    for (int b = 0; b < kBins; b++) {
        Product q{y + at_y[b], c, rows[b], &bins[b], zero_bias, bins[b].format == Format::Int8 ? scales + at_rows[b] : nullptr,
                  {{u8 + at_u8[b], 0, 0, rows[b], 0}}, 1};
        products.run_rows(q, 0, rows[b], 0, products.output_tiles(bins[b]), zeros, &zero_scale);
    }
    float * blk = (sink && sink->format == Format::Int8) ? t_spec_blk.get(kStep * c) : nullptr;
    int64_t out_row = 0;
    for (int64_t i = 0, j = 0; i < n; i++) {
        for (int64_t s = pieces[i].s0; s < pieces[i].s1; s += kStep, j++) {
            const float * yr[kBins], * yi[kBins];
            for (int b = 0; b < kBins; b++) {
                yr[b] = y + at_y[b] + (is_real(b) ? j : 2 * j) * c;
                yi[b] = yr[b] + c;
            }
            const int64_t outputs = std::min<int64_t>(kStep, pieces[i].s1 - s);
            if (sink) {
                inverse_snake_round_block(sink->format, yr, yi, bias, sink->snake2, c, outputs, blk, sink->dst + out_row * sink->rb,
                                          sink->rb, sink->scales ? sink->scales + out_row : nullptr);
            } else {
                inverse_rows(yr, yi, bias, c, outputs, h + out_row * c);
            }
            out_row += outputs;
        }
    }
}

int64_t spectral_channels(const Packed * bins) {
    const int64_t c = bins[0].in;
    if (bins[0].format == Format::F16 || bins[0].format == Format::Q8_0 || !spectral::takes(c) || bins[1].in != 2 * c || bins[1].out != c) {
        throw std::logic_error("a spectral convolution is packed F32, BF16 or int8 for channels a multiple of 8");
    }
    return c;
}

}  // namespace

void Products::spectral_unit(float * x, int64_t t, const ResidualUnit & u) const {
    using namespace spectral;
    const Packed & w2 = *u.conv2;
    const int64_t c = spectral_channels(u.spectrum), d = u.dilation;
    if (w2.k != 1 || w2.in != c || w2.out != c) {
        throw std::logic_error("a spectral residual unit's conv2 is not a linear layer back to its input");
    }
    const Blocks blocks{t, d};
    const Groups groups(blocks, d, group_blocks(c));
    std::vector<float> halo(groups.pieces.size() * 2 * kReach * (size_t) c);
    for (size_t i = 0; i < groups.pieces.size(); i++) {
        const Piece & g = groups.pieces[i];
        for (int64_t k = 0; k < 2 * kReach; k++) {
            const int64_t s = k < kReach ? g.s0 - kReach + k : g.s1 + k - kReach;
            if (s >= 0 && s < blocks.frames(g.phase)) std::memcpy(&halo[(i * 2 * kReach + (size_t) k) * (size_t) c], x + (s * d + g.phase) * c, (size_t) c * 4);
        }
    }
    const int64_t rb = row_bytes(w2);
    parallel_for(groups.size(), [&](int64_t group) {
        const size_t first = groups.first[(size_t) group];
        const Piece * pieces = &groups.pieces[first];
        const int64_t n_pieces = (int64_t) (groups.first[(size_t) group + 1] - first);
        int64_t n = 0;
        for (int64_t i = 0; i < n_pieces; i++) n += pieces[i].s1 - pieces[i].s0;
        auto row = [&](int64_t i, int64_t s) -> const float * {
            const Piece & g = pieces[i];
            const float * near = &halo[(first + (size_t) i) * 2 * kReach * (size_t) c];
            if (s < 0 || s >= blocks.frames(g.phase)) return nullptr;
            if (s < g.s0) return near + (s - g.s0 + kReach) * c;
            if (s >= g.s1) return near + (kReach + s - g.s1) * c;
            return x + (s * d + g.phase) * c;
        };
        uint8_t * in = t_spec_u8b.get(n * rb);
        float * scales = w2.format == Format::Int8 ? t_spec_scales2.get(n) : nullptr;
        const Conv2Sink sink{w2.format, u.snake2, in, rb, scales};
        spectral_rows(*this, u.spectrum, c, pieces, n_pieces, row, &u.snake1, u.bias1, nullptr, &sink);
        float * a = t_spec_a.get(n * c);
        const uint8_t * zeros = zeros_of(rb);
        const float zero_scale = 0.0f;
        Product q{a, c, n, &w2, u.bias2, scales, {{in, 0, 0, n, 0}}, 1};
        run_rows(q, 0, n, 0, output_tiles(w2), zeros, &zero_scale);
        for (int64_t i = 0; i < n_pieces; i++) {
            for (int64_t s = pieces[i].s0; s < pieces[i].s1; s++, a += c) {
                float * xr = x + (s * d + pieces[i].phase) * c;
                int64_t k = 0;
                for (; k + 16 <= c; k += 16) _mm512_storeu_ps(xr + k, _mm512_add_ps(_mm512_loadu_ps(xr + k), _mm512_loadu_ps(a + k)));
                if (k < c) _mm256_storeu_ps(xr + k, _mm256_add_ps(_mm256_loadu_ps(xr + k), _mm256_loadu_ps(a + k)));
            }
        }
    });
}

void Products::conv1d_spectral(const float * x, int64_t t, const Packed * bins, const float * bias, int64_t dilation, float * y) const {
    using namespace spectral;
    const int64_t c = spectral_channels(bins), d = dilation;
    const Blocks blocks{t, d};
    const Groups groups(blocks, d, group_blocks(c));
    parallel_for(groups.size(), [&](int64_t group) {
        const size_t first = groups.first[(size_t) group];
        const Piece * pieces = &groups.pieces[first];
        const int64_t n_pieces = (int64_t) (groups.first[(size_t) group + 1] - first);
        int64_t n = 0;
        for (int64_t i = 0; i < n_pieces; i++) n += pieces[i].s1 - pieces[i].s0;
        auto row = [&](int64_t i, int64_t s) -> const float * {
            return s >= 0 && s < blocks.frames(pieces[i].phase) ? x + (s * d + pieces[i].phase) * c : nullptr;
        };
        float * h = t_spec_h.get(n * c);
        spectral_rows(*this, bins, c, pieces, n_pieces, row, nullptr, bias, h, nullptr);
        for (int64_t i = 0; i < n_pieces; i++) {
            for (int64_t s = pieces[i].s0; s < pieces[i].s1; s++, h += c) std::memcpy(y + (s * d + pieces[i].phase) * c, h, (size_t) c * 4);
        }
    });
}

void release_spectral_scratch() {
    t_spec_local = {};
    t_spec_scales = {};
    t_spec_scales2 = {};
    t_spec_y = {};
    t_spec_h = {};
    t_spec_a = {};
    t_spec_blk = {};
    t_spec_carry = {};
    t_spec_u8 = {};
    t_spec_u8b = {};
    std::vector<float>().swap(t_spec_zero_bias);
    std::vector<uint8_t>().swap(t_spec_zeros);
}

}  // namespace avx512
}  // namespace irodori
