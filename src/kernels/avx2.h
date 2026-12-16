#pragma once

#include <immintrin.h>

#include <algorithm>
#include <cmath>

#include "kernels.h"
#include "numeric.h"

namespace irodori::avx2 {

// A packed weight's tiles of output channels, two vectors of 8, at every format: it divides each of the codec's widths
// (96 to 768) and the DiT's 1280, and the tiles leave room in the 16 vector registers for 6 rows of float32 sums.
constexpr int64_t kCols = 16;

// One Q8_0 block of 32 inputs across a tile, transposed so that its 16 outputs load contiguously.
struct Q8Panel {
    uint16_t d[kCols];
    int8_t q[kQ8Block][kCols];
};
static_assert(sizeof(Q8Panel) == 544, "a Q8Panel is 16 scales and 512 values");

inline int64_t tiles(int64_t out) { return (out + kCols - 1) / kCols; }
inline int64_t blocks(int64_t in) { return (in + kBlock - 1) / kBlock; }
inline int64_t even(int64_t in) { return (in + 1) / 2 * 2; }

void pack(const Source & w, Format format, Packed & p);
void pack_vnni(const Source & w, Format format, Packed & p);

void conv1d(const float * x, int64_t t, const Packed & w, const float * bias, int64_t dilation, float * y);
void conv1d_spectral(const float * x, int64_t t, const Packed * bins, const float * bias, int64_t dilation, float * y);
void linear_group(const float * x, int64_t t, const LinearOut * outs, int n, const RmsModulate * mod, float * work);
void conv_transpose(const float * x, int64_t t, const Packed & w, const float * bias, int64_t stride, float * y);
void snake(const float * x, float * y, int64_t t, int64_t c, const float * alpha, const float * inv_alpha);
void snake_conv1d(const float * x, int64_t t, const Snake & s, float * work, const Packed & w, const float * bias,
                  int64_t dilation, float * y);
void snake_conv_transpose(const float * x, int64_t t, const Snake & s, float * work, const Packed & w, const float * bias,
                          int64_t stride, float * y);
float * residual_units(float * x, int64_t t, const ResidualUnit * us, int n, float * work);
void rms_norm_modulate(const float * x, int64_t rows, int64_t dim, float eps, const float * shift, const float * scale, float * y);
void release_products_scratch();
void release_codec_scratch();
void release_spectral_scratch();
void release_pack_scratch();

/** The first n of 8 lanes all ones, as vmaskmovps takes them. */
inline __m256i lanes(int64_t n) {
    static const int32_t table[16] = {-1, -1, -1, -1, -1, -1, -1, -1, 0, 0, 0, 0, 0, 0, 0, 0};
    return _mm256_loadu_si256(reinterpret_cast<const __m256i *>(table + 8 - std::clamp<int64_t>(n, 0, 8)));
}

/** The first n of 8 values at p, zeros past them; nothing past them is read. */
inline __m256 load(const float * p, int64_t n) { return n >= 8 ? _mm256_loadu_ps(p) : _mm256_maskload_ps(p, lanes(n)); }

inline void store(float * p, int64_t n, __m256 v) {
    if (n >= 8) {
        _mm256_storeu_ps(p, v);
    } else if (n > 0) {
        _mm256_maskstore_ps(p, lanes(n), v);
    }
}

inline float hsum(__m256 v) {
    __m128 s = _mm_add_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps(v, 1));
    s = _mm_add_ps(s, _mm_movehl_ps(s, s));
    return _mm_cvtss_f32(_mm_add_ss(s, _mm_movehdup_ps(s)));
}

inline float hmax(__m256 v) {
    __m128 s = _mm_max_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps(v, 1));
    s = _mm_max_ps(s, _mm_movehl_ps(s, s));
    return _mm_cvtss_f32(_mm_max_ss(s, _mm_movehdup_ps(s)));
}

inline int32_t hsum_epi32(__m256i v) {
    __m128i s = _mm_add_epi32(_mm256_castsi256_si128(v), _mm256_extracti128_si256(v, 1));
    s = _mm_add_epi32(s, _mm_shuffle_epi32(s, 0x4e));
    return _mm_cvtsi128_si32(_mm_add_epi32(s, _mm_shuffle_epi32(s, 0xb1)));
}

inline __m256 abs_ps(__m256 v) { return _mm256_andnot_ps(_mm256_set1_ps(-0.0f), v); }

inline float rms_scale(const float * x, int64_t n, float eps) {
    __m256d s0 = _mm256_setzero_pd(), s1 = _mm256_setzero_pd();
    int64_t i = 0;
    for (; i + 8 <= n; i += 8) {
        const __m256d a = _mm256_cvtps_pd(_mm_loadu_ps(x + i));
        const __m256d b = _mm256_cvtps_pd(_mm_loadu_ps(x + i + 4));
        s0 = _mm256_fmadd_pd(a, a, s0);
        s1 = _mm256_fmadd_pd(b, b, s1);
    }
    const __m256d s = _mm256_add_pd(s0, s1);
    const __m128d h = _mm_add_pd(_mm256_castpd256_pd128(s), _mm256_extractf128_pd(s, 1));
    double sum = _mm_cvtsd_f64(_mm_add_sd(h, _mm_unpackhi_pd(h, h)));
    for (; i < n; i++) sum += (double) x[i] * x[i];
    return 1.0f / std::sqrt((float) (sum / (double) n) + eps);
}

/** v rounded to BF16 as numeric.h's bf16_bits rounds it, kept as float32: AVX2 has no instruction for it. */
inline __m256 bf16_round(__m256 v) {
    const __m256i u = _mm256_castps_si256(v);
    const __m256i high = _mm256_set1_epi32((int) 0xffff0000u);
    const __m256i lsb = _mm256_and_si256(_mm256_srli_epi32(u, 16), _mm256_set1_epi32(1));
    __m256i r = _mm256_and_si256(_mm256_add_epi32(_mm256_add_epi32(u, _mm256_set1_epi32(0x7fff)), lsb), high);
    const __m256i tiny = _mm256_cmpeq_epi32(_mm256_and_si256(u, _mm256_set1_epi32(0x7f800000)), _mm256_setzero_si256());
    const __m256i nan = _mm256_cmpgt_epi32(_mm256_and_si256(u, _mm256_set1_epi32(0x7fffffff)), _mm256_set1_epi32(0x7f800000));
    r = _mm256_blendv_epi8(r, _mm256_and_si256(u, _mm256_set1_epi32((int) 0x80000000u)), tiny);
    r = _mm256_blendv_epi8(r, _mm256_or_si256(_mm256_and_si256(u, high), _mm256_set1_epi32(0x00400000)), nan);
    return _mm256_castsi256_ps(r);
}

/** 32 values (four vectors, already scaled) to int8 by the MXCSR's rounding to nearest even, as nearbyint gives. */
inline __m256i to_int8(__m256 a, __m256 b, __m256 c, __m256 d) {
    const __m256i ab = _mm256_packs_epi32(_mm256_cvtps_epi32(a), _mm256_cvtps_epi32(b));
    const __m256i cd = _mm256_packs_epi32(_mm256_cvtps_epi32(c), _mm256_cvtps_epi32(d));
    return _mm256_permutevar8x32_epi32(_mm256_packs_epi16(ab, cd), _mm256_setr_epi32(0, 4, 1, 5, 2, 6, 3, 7));
}

/**
 * numeric.h's quantize() of n values whose largest magnitude is m, into whole blocks padded with zeros. With `offset`,
 * each value has 128 added, as vpdpbusd's unsigned bytes take it (AVX-VNNI); else they stay signed for vpmaddubsw.
 */
inline float quantize_row(const float * v, int64_t n, float m, bool offset, uint8_t * q) {
    const __m256 inverse = _mm256_set1_ps(m > 0 ? 127.0f / m : 0.0f);
    const __m256i flip = _mm256_set1_epi8(offset ? (char) 0x80 : 0);
    for (int64_t i = 0; i < blocks(n) * kBlock; i += 32) {
        const __m256 a = _mm256_mul_ps(load(v + i, n - i), inverse), b = _mm256_mul_ps(load(v + i + 8, n - i - 8), inverse);
        const __m256 c = _mm256_mul_ps(load(v + i + 16, n - i - 16), inverse), d = _mm256_mul_ps(load(v + i + 24, n - i - 24), inverse);
        _mm256_storeu_si256(reinterpret_cast<__m256i *>(q + i), _mm256_xor_si256(to_int8(a, b, c, d), flip));
    }
    return m / 127.0f;
}

inline float abs_max(const float * v, int64_t n) {
    __m256 most = _mm256_setzero_ps();
    for (int64_t i = 0; i < n; i += 8) most = _mm256_max_ps(most, abs_ps(load(v + i, n - i)));
    return hmax(most);
}

/** Whether an int8 weight's products take their input offset to unsigned bytes: the AVX-VNNI set packs its -128 sums. */
inline bool offset_input(const Packed & w) { return !w.sums.empty(); }

/**
 * A row of a product's input in the weight's format, by numeric.h's rounding, so that the plain kernels multiply the
 * same values: BF16 into f32[even(in)] as float32, or int8 into q, padded with zeros to whole blocks, and its scale into
 * *scale.
 */
inline void round_row(const Packed & w, const float * xr, float * f32, uint8_t * q, float * scale) {
    const int64_t in = w.in;
    if (w.format == Format::BF16) {
        for (int64_t i = 0; i < in; i += 8) store(f32 + i, in - i, bf16_round(load(xr + i, in - i)));
        if (even(in) > in) f32[in] = 0;
        return;
    }
    *scale = quantize_row(xr, in, abs_max(xr, in), offset_input(w), q);
}

/**
 * rms_norm_modulate() of a row and then round_row(), with the values of the two calls to the bit: BF16 rounds in
 * registers; int8 writes the row once to tmp[in] while it finds its largest magnitude.
 */
inline void round_modulated_row(const Packed & w, const float * xr, const RmsModulate & mod, float * tmp, float * f32,
                                uint8_t * q, float * scale) {
    const int64_t in = w.in;
    const __m256 norm = _mm256_set1_ps(rms_scale(xr, in, mod.eps));
    const __m256 one = _mm256_set1_ps(1.0f);
    auto value = [&](int64_t i) {
        const int64_t n = in - i;
        const __m256 sv = _mm256_add_ps(load(mod.scale + i, n), one);
        return _mm256_fmadd_ps(_mm256_mul_ps(load(xr + i, n), norm), sv, load(mod.shift + i, n));
    };
    if (w.format == Format::BF16) {
        for (int64_t i = 0; i < in; i += 8) store(f32 + i, in - i, bf16_round(value(i)));
        if (even(in) > in) f32[in] = 0;
        return;
    }
    __m256 most = _mm256_setzero_ps();
    for (int64_t i = 0; i < in; i += 8) {
        const __m256 y = value(i);  // zeros past in, as load() gives them
        store(tmp + i, in - i, y);
        most = _mm256_max_ps(most, abs_ps(y));
    }
    *scale = quantize_row(tmp, in, hmax(most), offset_input(w), q);
}

// sin^2 x for |x| below about 1e4, as the AVX-512 set takes it: x - q pi/2 = r in three parts, then sin r by the minimax
// polynomial of Cephes's sinf on [-pi/4, pi/4], squared, and for odd q cos^2 r = 1 - sin^2 r.
inline __m256 sin2_ps(__m256 x) {
    const __m256 qf = _mm256_round_ps(_mm256_mul_ps(x, _mm256_set1_ps(0.63661977236758134f)), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
    const __m256i q = _mm256_cvtps_epi32(qf);
    __m256 r = _mm256_fnmadd_ps(qf, _mm256_set1_ps(1.5703125f), x);
    r = _mm256_fnmadd_ps(qf, _mm256_set1_ps(4.837512969970703125e-4f), r);
    r = _mm256_fnmadd_ps(qf, _mm256_set1_ps(7.54978995489188216e-8f), r);
    const __m256 r2 = _mm256_mul_ps(r, r);
    __m256 s = _mm256_fmadd_ps(r2, _mm256_set1_ps(-1.9515295891e-4f), _mm256_set1_ps(8.3321608736e-3f));
    s = _mm256_fmadd_ps(s, r2, _mm256_set1_ps(-1.6666654611e-1f));
    s = _mm256_fmadd_ps(_mm256_mul_ps(s, r2), r, r);
    const __m256 s2 = _mm256_mul_ps(s, s);
    const __m256 odd = _mm256_castsi256_ps(_mm256_cmpeq_epi32(_mm256_and_si256(q, _mm256_set1_epi32(1)), _mm256_set1_epi32(1)));
    return _mm256_blendv_ps(s2, _mm256_sub_ps(_mm256_set1_ps(1.0f), s2), odd);
}

/** The snake of 8 values v of channels from i. */
inline __m256 snake_of(__m256 v, const Snake & s, int64_t i, int64_t n) {
    return _mm256_fmadd_ps(sin2_ps(_mm256_mul_ps(v, load(s.alpha + i, n))), load(s.inv_alpha + i, n), v);
}

/** y[c] = the snake of x[c]; y may be x. Two vectors at a time, so that one's sin2_ps runs while the other's waits. */
inline void snake_row(const float * x, float * y, int64_t c, const Snake & s) {
    int64_t i = 0;
    for (; i + 16 <= c; i += 16) {
        const __m256 v0 = _mm256_loadu_ps(x + i), v1 = _mm256_loadu_ps(x + i + 8);
        _mm256_storeu_ps(y + i, snake_of(v0, s, i, 8));
        _mm256_storeu_ps(y + i + 8, snake_of(v1, s, i + 8, 8));
    }
    for (; i < c; i += 8) store(y + i, c - i, snake_of(load(x + i, c - i), s, i, c - i));
}

/**
 * snake_row() and then round_row() of one row: the snake of xr, or with Add of xr + a, which is also stored into yr, so
 * that the next residual unit's input is rounded without reading the sum back. BF16 is rounded from the registers;
 * int8 writes the snake once to tmp[in] while finding its largest magnitude. The values are those of the separate calls
 * to the bit.
 */
template <bool Add>
inline void snake_round(const Packed & w, const float * xr, const float * a, float * yr, const Snake & s, float * tmp,
                        float * f32, uint8_t * q, float * scale) {
    const int64_t in = w.in;
    auto value = [&](int64_t i) {
        const int64_t n = in - i;
        __m256 v = load(xr + i, n);
        if (Add) {
            v = _mm256_add_ps(v, load(a + i, n));
            store(yr + i, n, v);
        }
        return snake_of(v, s, i, n);  // zeros past in, as load() gives them
    };
    if (w.format == Format::BF16) {
        for (int64_t i = 0; i < in; i += 8) store(f32 + i, in - i, bf16_round(value(i)));
        if (even(in) > in) f32[in] = 0;
        return;
    }
    __m256 most0 = _mm256_setzero_ps(), most1 = _mm256_setzero_ps();
    int64_t i = 0;
    for (; i + 16 <= in; i += 16) {
        const __m256 y0 = value(i), y1 = value(i + 8);
        _mm256_storeu_ps(tmp + i, y0);
        _mm256_storeu_ps(tmp + i + 8, y1);
        most0 = _mm256_max_ps(most0, abs_ps(y0));
        most1 = _mm256_max_ps(most1, abs_ps(y1));
    }
    for (; i < in; i += 8) {
        const __m256 y = value(i);
        store(tmp + i, in - i, y);
        most0 = _mm256_max_ps(most0, abs_ps(y));
    }
    *scale = quantize_row(tmp, in, hmax(_mm256_max_ps(most0, most1)), offset_input(w), q);
}

inline void snake_round_row(const Packed & w, const float * xr, const Snake & s, float * tmp, float * f32, uint8_t * q,
                            float * scale) {
    snake_round<false>(w, xr, nullptr, nullptr, s, tmp, f32, q, scale);
}

/** yr = xr + a, and the next unit's input rounded from the snake of yr. */
inline void add_snake_round_row(const Packed & w, const float * xr, const float * a, float * yr, const Snake & s, float * tmp,
                                float * f32, uint8_t * q, float * scale) {
    snake_round<true>(w, xr, a, yr, s, tmp, f32, q, scale);
}

}  // namespace irodori::avx2
