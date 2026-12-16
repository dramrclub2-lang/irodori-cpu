#pragma once

#include <immintrin.h>

#include <algorithm>
#include <cmath>

#include "kernels.h"
#include "numeric.h"

#if defined(__clang__)
#define UNROLL _Pragma("unroll")
#else
#define UNROLL _Pragma("GCC unroll 16")
#endif

namespace irodori::avx512 {

// Round to nearest even as bf16_bits does, including denormals and quiet NaNs.
inline __m256i narrow(__m512 x) {
    const __m512i u = _mm512_castps_si512(x);
    const __m512i mag = _mm512_and_si512(u, _mm512_set1_epi32(0x7fffffff));
    const __m512i lsb = _mm512_and_si512(_mm512_srli_epi32(u, 16), _mm512_set1_epi32(1));
    __m512i v = _mm512_add_epi32(u, _mm512_add_epi32(lsb, _mm512_set1_epi32(0x7fff)));
    v = _mm512_mask_and_epi32(v, _mm512_cmplt_epi32_mask(mag, _mm512_set1_epi32(0x00800000)), u, _mm512_set1_epi32(INT32_MIN));
    v = _mm512_mask_or_epi32(v, _mm512_cmpgt_epi32_mask(mag, _mm512_set1_epi32(0x7f800000)), u, _mm512_set1_epi32(0x400000));
    return _mm512_cvtepi32_epi16(_mm512_srli_epi32(v, 16));
}

inline __m512 high(__m512i x) {
    return _mm512_castsi512_ps(_mm512_and_si512(x, _mm512_set1_epi32(-65536)));
}

inline __m512 low(__m512i x) {
    return _mm512_castsi512_ps(_mm512_slli_epi32(x, 16));
}

// vdpbf16ps adds the high product first.
inline __m512 dot_bf16(__m512 acc, __m512i a, __m512i b) {
    return _mm512_fmadd_ps(low(a), low(b), _mm512_fmadd_ps(high(a), high(b), acc));
}


// The packed weights' tiles of output channels, which pack() lays out and the products read.
// int8 takes 48 (three vectors by 8 rows, 24 accumulators), which divides each of the codec's widths (96 to 768).
constexpr int64_t kCols = 32;
constexpr int64_t kCols8 = 48;

// One Q8_0 block of 32 inputs across a 32-column output tile, transposed so 16 adjacent outputs load contiguously.
struct Q8Panel {
    uint16_t d[kCols];
    int8_t q[kQ8Block][kCols];
};
static_assert(sizeof(Q8Panel) == 1088, "a Q8Panel is 17 cache lines");

inline int64_t tiles(int64_t out) { return (out + kCols - 1) / kCols; }
inline int64_t tiles8(int64_t out) { return (out + kCols8 - 1) / kCols8; }
inline int64_t blocks(int64_t in) { return (in + kBlock - 1) / kBlock; }
inline int64_t even(int64_t in) { return (in + 1) / 2 * 2; }

void pack_amx(const Source & w, Format format, Packed & p);
void pack(const Source & w, Format format, Packed & p);

void snake(const float * x, float * y, int64_t t, int64_t c, const float * alpha, const float * inv_alpha);
void rms_norm_modulate(const float * x, int64_t rows, int64_t dim, float eps, const float * shift, const float * scale, float * y);
void release_products_scratch();
void release_codec_scratch();
void release_upsample_scratch();
void release_spectral_scratch();
void release_pack_scratch();

inline __mmask16 lanes(int64_t n) { return n >= 16 ? (__mmask16) 0xffff : n <= 0 ? (__mmask16) 0 : (__mmask16) ((1u << n) - 1); }

inline float rms_scale(const float * x, int64_t n, float eps) {
    __m512d s0 = _mm512_setzero_pd(), s1 = _mm512_setzero_pd();
    int64_t i = 0;
    for (; i + 16 <= n; i += 16) {
        const __m512d a = _mm512_cvtps_pd(_mm256_loadu_ps(x + i));
        const __m512d b = _mm512_cvtps_pd(_mm256_loadu_ps(x + i + 8));
        s0 = _mm512_fmadd_pd(a, a, s0);
        s1 = _mm512_fmadd_pd(b, b, s1);
    }
    double sum = _mm512_reduce_add_pd(_mm512_add_pd(s0, s1));
    for (; i < n; i++) sum += (double) x[i] * x[i];
    return 1.0f / std::sqrt((float) (sum / (double) n) + eps);
}

/** The largest magnitude of n values. */
inline float largest(const float * x, int64_t n) {
    __m512 most[4] = {_mm512_setzero_ps(), _mm512_setzero_ps(), _mm512_setzero_ps(), _mm512_setzero_ps()};
    int64_t i = 0;
    for (; i + 64 <= n; i += 64) {
        UNROLL for (int j = 0; j < 4; j++) most[j] = _mm512_max_ps(most[j], _mm512_abs_ps(_mm512_loadu_ps(x + i + 16 * j)));
    }
    for (; i < n; i += 16) most[0] = _mm512_max_ps(most[0], _mm512_abs_ps(_mm512_maskz_loadu_ps(lanes(n - i), x + i)));
    return _mm512_reduce_max_ps(_mm512_max_ps(_mm512_max_ps(most[0], most[1]), _mm512_max_ps(most[2], most[3])));
}

inline __m512 inverse_scale(float most) { return _mm512_set1_ps(most > 0 ? 127.0f / most : 0.0f); }

inline __m512i quantize(__m512 v, __m512 inverse) {
    return _mm512_cvt_roundps_epi32(_mm512_mul_ps(v, inverse), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
}

// vpdpbusd multiplies unsigned bytes: q + 128, whose extra 128 times the weights' sum is taken off.
inline __m128i quantize_16(__m512 v, __m512 inverse) {
    return _mm_xor_si128(_mm512_cvtepi32_epi8(quantize(v, inverse)), _mm_set1_epi8((char) 0x80));
}

/** quantize_16() of 64 values. The packs take a quarter of each input in turn, so the 32-bit groups are put back in order. */
inline __m512i quantize_64(const float * x, __m512 inverse) {
    const __m512i lo = _mm512_packs_epi32(quantize(_mm512_loadu_ps(x), inverse), quantize(_mm512_loadu_ps(x + 16), inverse));
    const __m512i hi = _mm512_packs_epi32(quantize(_mm512_loadu_ps(x + 32), inverse), quantize(_mm512_loadu_ps(x + 48), inverse));
    const __m512i order = _mm512_setr_epi32(0, 4, 8, 12, 1, 5, 9, 13, 2, 6, 10, 14, 3, 7, 11, 15);
    return _mm512_xor_si512(_mm512_permutexvar_epi32(order, _mm512_packs_epi16(lo, hi)), _mm512_set1_epi8((char) 0x80));
}

/** n values whose largest magnitude is `most` as quantize_16() gives them, with zeros to whole blocks; returns their scale. */
inline float quantize_row(const float * x, int64_t n, float most, uint8_t * u8) {
    const __m512 inverse = inverse_scale(most);
    int64_t i = 0;
    for (; i + 64 <= n; i += 64) _mm512_storeu_si512(u8 + i, quantize_64(x + i, inverse));
    for (; i < blocks(n) * kBlock; i += 16) {
        _mm_storeu_si128(reinterpret_cast<__m128i *>(u8 + i), quantize_16(_mm512_maskz_loadu_ps(lanes(n - i), x + i), inverse));
    }
    return most / 127.0f;
}

/**
 * A row of a product's input in the weight's format, by the same rounding as numeric.h's, so that the plain kernels
 * multiply the same values: BF16 pairs into bf16[even(in)], or int8 offset to unsigned into u8, padded with zeros to
 * whole blocks, and its scale into *scale.
 */
inline void round_row(const Packed & w, const float * xr, uint16_t * bf16, uint8_t * u8, float * scale) {
    const int64_t in = w.in;
    if (w.format == Format::BF16) {
        int64_t i = 0;
        for (; i + 16 <= in; i += 16) {
            const __m256i rounded = narrow(_mm512_loadu_ps(xr + i));
            _mm256_storeu_si256(reinterpret_cast<__m256i *>(bf16 + i), rounded);
        }
        for (; i < in; i++) bf16[i] = bf16_bits(xr[i]);
        if (even(in) > in) bf16[in] = 0;
        return;
    }
    *scale = quantize_row(xr, in, largest(xr, in), u8);
}

/**
 * RMSNorm + AdaLN modulation fused directly into round_row(): BF16 converts in registers with zero intermediate writes;
 * int8 tracks max(|y|) while writing one L1 row buffer `tmp` [in], skipping round_row's first pass. Matches
 * rms_norm_modulate() followed by round_row() to the bit.
 */
inline void round_modulated_row(const Packed & w, const float * xr, const RmsModulate & mod, float * tmp,
                                uint16_t * bf16, uint8_t * u8, float * scale) {
    const int64_t in = w.in;
    const __m512 norm = _mm512_set1_ps(rms_scale(xr, in, mod.eps));
    const __m512 one = _mm512_set1_ps(1.0f);
    if (w.format == Format::BF16) {
        int64_t i = 0;
        for (; i + 16 <= in; i += 16) {
            const __m512 xv = _mm512_loadu_ps(xr + i);
            const __m512 sv = _mm512_add_ps(_mm512_loadu_ps(mod.scale + i), one);
            const __m512 sh = _mm512_loadu_ps(mod.shift + i);
            const __m512 yv = _mm512_fmadd_ps(_mm512_mul_ps(xv, norm), sv, sh);
            _mm256_storeu_si256(reinterpret_cast<__m256i *>(bf16 + i), narrow(yv));
        }
        if (i < in) {
            const __mmask16 m = lanes(in - i);
            const __m512 xv = _mm512_maskz_loadu_ps(m, xr + i);
            const __m512 sv = _mm512_add_ps(_mm512_maskz_loadu_ps(m, mod.scale + i), one);
            const __m512 sh = _mm512_maskz_loadu_ps(m, mod.shift + i);
            alignas(64) float tail[16];
            _mm512_store_ps(tail, _mm512_fmadd_ps(_mm512_mul_ps(xv, norm), sv, sh));
            for (int64_t k = 0; i + k < in; k++) bf16[i + k] = bf16_bits(tail[k]);
        }
        if (even(in) > in) bf16[in] = 0;
        return;
    }
    __m512 most = _mm512_setzero_ps();
    for (int64_t i = 0; i < in; i += 16) {
        const __mmask16 m = lanes(in - i);
        const __m512 xv = _mm512_maskz_loadu_ps(m, xr + i);
        const __m512 sv = _mm512_add_ps(_mm512_maskz_loadu_ps(m, mod.scale + i), one);
        const __m512 sh = _mm512_maskz_loadu_ps(m, mod.shift + i);
        const __m512 yv = _mm512_maskz_mov_ps(m, _mm512_fmadd_ps(_mm512_mul_ps(xv, norm), sv, sh));
        _mm512_mask_storeu_ps(tmp + i, m, yv);
        most = _mm512_max_ps(most, _mm512_abs_ps(yv));
    }
    *scale = quantize_row(tmp, in, _mm512_reduce_max_ps(most), u8);
}

// sin^2 x for |x| below about 1e3: u = x / pi, r = u - round(u) in [-1/2, 1/2], then sin(pi r) by a minimax odd
// polynomial of degree 9, squared (10 instructions, no integer or mask ops; ~130 dB for |x| <= 10).
inline __m512 sin2_ps(__m512 x) {
    const __m512 u = _mm512_mul_ps(x, _mm512_set1_ps(0.31830988618379067f));
    const __m512 r = _mm512_sub_ps(u, _mm512_roundscale_ps(u, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC));
    const __m512 r2 = _mm512_mul_ps(r, r);
    __m512 p = _mm512_fmadd_ps(r2, _mm512_set1_ps(0.0772219822f), _mm512_set1_ps(-0.598046124f));
    p = _mm512_fmadd_ps(p, r2, _mm512_set1_ps(2.55003142f));
    p = _mm512_fmadd_ps(p, r2, _mm512_set1_ps(-5.16770697f));
    p = _mm512_fmadd_ps(p, r2, _mm512_set1_ps(3.1415925f));
    const __m512 s = _mm512_mul_ps(r, p);
    return _mm512_mul_ps(s, s);
}

/** y[c] = the snake of x[c]; y may be x. Two vectors at a time, so that one's sin2_ps runs while the other's waits. */
inline void snake_row(const float * x, float * y, int64_t c, const Snake & s) {
    int64_t i = 0;
    for (; i + 32 <= c; i += 32) {
        const __m512 v0 = _mm512_loadu_ps(x + i);
        const __m512 v1 = _mm512_loadu_ps(x + i + 16);
        const __m512 s0 = sin2_ps(_mm512_mul_ps(v0, _mm512_loadu_ps(s.alpha + i)));
        const __m512 s1 = sin2_ps(_mm512_mul_ps(v1, _mm512_loadu_ps(s.alpha + i + 16)));
        _mm512_storeu_ps(y + i, _mm512_fmadd_ps(s0, _mm512_loadu_ps(s.inv_alpha + i), v0));
        _mm512_storeu_ps(y + i + 16, _mm512_fmadd_ps(s1, _mm512_loadu_ps(s.inv_alpha + i + 16), v1));
    }
    for (; i < c; i += 16) {
        const __mmask16 m = lanes(c - i);
        const __m512 v = _mm512_maskz_loadu_ps(m, x + i);
        const __m512 s2 = sin2_ps(_mm512_mul_ps(v, _mm512_maskz_loadu_ps(m, s.alpha + i)));
        _mm512_mask_storeu_ps(y + i, m, _mm512_fmadd_ps(s2, _mm512_maskz_loadu_ps(m, s.inv_alpha + i), v));
    }
}

/**
 * snake_row() and then round_row() of one row, kept in registers: the snake of xr, or with Add of xr + a, which is also
 * stored into yr, so that the next residual unit's input is rounded without reading the sum back. BF16 is rounded from
 * the registers; int8 writes the snake once to tmp[in] while finding its largest magnitude. The values are those of
 * the separate calls to the bit. Two vectors at a time, so that one's sin2_ps runs while the other's waits.
 */
template <bool Add>
inline void snake_round(const Packed & w, const float * xr, const float * a, float * yr, const Snake & s, float * tmp,
                        uint16_t * bf16, uint8_t * u8, float * scale) {
    const int64_t in = w.in;
    const __mmask16 all = (__mmask16) 0xffff;
    auto source = [&](int64_t i, __mmask16 m) {
        if (!Add) return _mm512_maskz_loadu_ps(m, xr + i);
        const __m512 v = _mm512_add_ps(_mm512_maskz_loadu_ps(m, xr + i), _mm512_maskz_loadu_ps(m, a + i));
        _mm512_mask_storeu_ps(yr + i, m, v);
        return v;
    };
    auto snake = [&](__m512 v, int64_t i, __mmask16 m) {
        const __m512 s2 = sin2_ps(_mm512_mul_ps(v, _mm512_maskz_loadu_ps(m, s.alpha + i)));
        return _mm512_maskz_mov_ps(m, _mm512_fmadd_ps(s2, _mm512_maskz_loadu_ps(m, s.inv_alpha + i), v));
    };
    if (w.format == Format::BF16) {
        auto store = [&](int64_t i, __m512 y) {
            _mm256_storeu_si256(reinterpret_cast<__m256i *>(bf16 + i), narrow(y));
        };
        int64_t i = 0;
        for (; i + 32 <= in; i += 32) {
            const __m512 v0 = source(i, all), v1 = source(i + 16, all);
            store(i, snake(v0, i, all));
            store(i + 16, snake(v1, i + 16, all));
        }
        for (; i + 16 <= in; i += 16) store(i, snake(source(i, all), i, all));
        if (i < in) {
            const __mmask16 m = lanes(in - i);
            alignas(64) float tail[16];
            _mm512_store_ps(tail, snake(source(i, m), i, m));
            for (int64_t k = 0; i + k < in; k++) bf16[i + k] = bf16_bits(tail[k]);
        }
        if (even(in) > in) bf16[in] = 0;
        return;
    }
    __m512 most0 = _mm512_setzero_ps(), most1 = _mm512_setzero_ps();
    int64_t i = 0;
    for (; i + 32 <= in; i += 32) {
        const __m512 v0 = source(i, all), v1 = source(i + 16, all);
        const __m512 y0 = snake(v0, i, all), y1 = snake(v1, i + 16, all);
        _mm512_storeu_ps(tmp + i, y0);
        _mm512_storeu_ps(tmp + i + 16, y1);
        most0 = _mm512_max_ps(most0, _mm512_abs_ps(y0));
        most1 = _mm512_max_ps(most1, _mm512_abs_ps(y1));
    }
    for (; i < in; i += 16) {
        const __mmask16 m = lanes(in - i);
        const __m512 y = snake(source(i, m), i, m);
        _mm512_mask_storeu_ps(tmp + i, m, y);
        most0 = _mm512_max_ps(most0, _mm512_abs_ps(y));
    }
    *scale = quantize_row(tmp, in, _mm512_reduce_max_ps(_mm512_max_ps(most0, most1)), u8);
}

inline void snake_round_row(const Packed & w, const float * xr, const Snake & s, float * tmp, uint16_t * bf16, uint8_t * u8,
                            float * scale) {
    snake_round<false>(w, xr, nullptr, nullptr, s, tmp, bf16, u8, scale);
}

/** yr = xr + a, and the next unit's input rounded from the snake of yr. */
inline void add_snake_round_row(const Packed & w, const float * xr, const float * a, float * yr, const Snake & s, float * tmp,
                                uint16_t * bf16, uint8_t * u8, float * scale) {
    snake_round<true>(w, xr, a, yr, s, tmp, bf16, u8, scale);
}

}  // namespace irodori::avx512
