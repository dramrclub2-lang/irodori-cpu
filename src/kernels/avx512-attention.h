#pragma once

#include "avx512-products.h"

namespace irodori::avx512 {

void native_attention(const float *, int64_t, const KvSegment *, int, int64_t, int64_t, float, float *);
void skx_attention(const float *, int64_t, const KvSegment *, int, int64_t, int64_t, float, float *);
void release_bf16_attention();

// e^x to within a few ulp: 2^n times e^r for r = x - n ln 2 in two parts, by the polynomial of Cephes's expf.
inline __m512 exp_ps(__m512 x) {
    x = _mm512_min_ps(_mm512_max_ps(x, _mm512_set1_ps(-87.3f)), _mm512_set1_ps(88.7f));
    const __m512 n = _mm512_roundscale_ps(_mm512_mul_ps(x, _mm512_set1_ps(1.44269504088896341f)),
                                          _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
    __m512 r = _mm512_fnmadd_ps(n, _mm512_set1_ps(0.693359375f), x);
    r = _mm512_fnmadd_ps(n, _mm512_set1_ps(-2.12194440e-4f), r);
    __m512 p = _mm512_fmadd_ps(_mm512_set1_ps(1.9875691500e-4f), r, _mm512_set1_ps(1.3981999507e-3f));
    p = _mm512_fmadd_ps(p, r, _mm512_set1_ps(8.3334519073e-3f));
    p = _mm512_fmadd_ps(p, r, _mm512_set1_ps(4.1665795894e-2f));
    p = _mm512_fmadd_ps(p, r, _mm512_set1_ps(1.6666665459e-1f));
    p = _mm512_fmadd_ps(p, r, _mm512_set1_ps(5.0000001201e-1f));
    p = _mm512_fmadd_ps(p, _mm512_mul_ps(r, r), _mm512_add_ps(r, _mm512_set1_ps(1.0f)));
    return _mm512_scalef_ps(p, n);
}

/** Transpose a 16x16 float block in AVX-512 registers, optionally multiplying every element by `scale`. */
template <bool Scaled>
inline void transpose16x16(const float * src, int64_t src_stride, float * dst, int64_t dst_stride, __m512 scale) {
    __m512 r[16], t[16], u[16], v[16];
    UNROLL for (int i = 0; i < 16; i++) {
        __m512 row = _mm512_loadu_ps(src + i * src_stride);
        if constexpr (Scaled) row = _mm512_mul_ps(row, scale);
        r[i] = row;
    }
    UNROLL for (int i = 0; i < 16; i += 2) {
        t[i] = _mm512_unpacklo_ps(r[i], r[i + 1]);
        t[i + 1] = _mm512_unpackhi_ps(r[i], r[i + 1]);
    }
    UNROLL for (int g = 0; g < 16; g += 4) {
        UNROLL for (int j = 0; j < 2; j++) {
            u[g + 2 * j] = _mm512_castpd_ps(_mm512_unpacklo_pd(_mm512_castps_pd(t[g + j]), _mm512_castps_pd(t[g + j + 2])));
            u[g + 2 * j + 1] = _mm512_castpd_ps(_mm512_unpackhi_pd(_mm512_castps_pd(t[g + j]), _mm512_castps_pd(t[g + j + 2])));
        }
    }
    UNROLL for (int p : {0, 8}) {
        UNROLL for (int q = 0; q < 4; q++) {
            v[p + q] = _mm512_shuffle_f32x4(u[p + q], u[p + 4 + q], 0x88);
            v[p + 4 + q] = _mm512_shuffle_f32x4(u[p + q], u[p + 4 + q], 0xdd);
        }
    }
    UNROLL for (int q = 0; q < 4; q++) {
        _mm512_storeu_ps(dst + (0 + q) * dst_stride, _mm512_shuffle_f32x4(v[0 + q], v[8 + q], 0x88));
        _mm512_storeu_ps(dst + (8 + q) * dst_stride, _mm512_shuffle_f32x4(v[0 + q], v[8 + q], 0xdd));
        _mm512_storeu_ps(dst + (4 + q) * dst_stride, _mm512_shuffle_f32x4(v[4 + q], v[12 + q], 0x88));
        _mm512_storeu_ps(dst + (12 + q) * dst_stride, _mm512_shuffle_f32x4(v[4 + q], v[12 + q], 0xdd));
    }
}

}  // namespace irodori::avx512
