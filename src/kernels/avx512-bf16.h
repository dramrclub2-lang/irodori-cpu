#pragma once

#include "avx512-products.h"

#include <cstring>

namespace irodori::avx512 {

template <class Dot> void tile_bf16(const Product & p, int64_t r0, int64_t nr, int64_t t, const void * zeros) {
    const Packed & w = *p.w;
    const int64_t cols = std::min<int64_t>(kCols, w.out - t * kCols), ot = tiles(w.out);
    const __mmask16 m0 = lanes(cols), m1 = lanes(cols - 16);
    const __m512 b0 = _mm512_maskz_loadu_ps(m0, p.bias + t * kCols), b1 = _mm512_maskz_loadu_ps(m1, p.bias + t * kCols + 16);
    __m512 acc0[kRows], acc1[kRows];
    UNROLL for (int rr = 0; rr < kRows; rr++) {
        acc0[rr] = b0;
        acc1[rr] = b1;
    }
    const int64_t row = even(w.in);
    for (int j = 0; j < p.n_terms; j++) {
        const Term & term = p.terms[j];
        const uint8_t * xr[kRows];
        term_rows<kRows>(term, r0, nr, row_bytes(w), zeros, xr);
        const uint16_t * wp = static_cast<const uint16_t *>(w.values) + (term.tap * ot + t) * row * kCols;
        for (int64_t i = 0; i < row; i += 2) {
            const __m512i w0 = _mm512_loadu_si512(wp + i * kCols), w1 = _mm512_loadu_si512(wp + i * kCols + 32);
            UNROLL for (int rr = 0; rr < kRows; rr++) {
                int32_t pair;
                std::memcpy(&pair, xr[rr] + i * 2, 4);
                const __m512i b = _mm512_set1_epi32(pair);
                acc0[rr] = Dot::add(acc0[rr], w0, b);
                acc1[rr] = Dot::add(acc1[rr], w1, b);
            }
        }
    }
    UNROLL for (int rr = 0; rr < kRows; rr++) {
        if (rr >= nr) break;
        float * yr = p.y + (r0 + rr - p.y_from) * p.y_stride + t * kCols;
        _mm512_mask_storeu_ps(yr, m0, acc0[rr]);
        _mm512_mask_storeu_ps(yr + 16, m1, acc1[rr]);
    }
}

template <class Dot> void out1_bf16(const Product & p, int64_t r_begin, int64_t r_end, const void * zeros) {
    const Packed & w = *p.w;
    const float bias0 = p.bias[0];
    const int64_t ot = tiles(w.out), in2 = even(w.in), padded = (in2 + 31) / 32 * 32;
    std::vector<uint16_t> w_flat((size_t) p.n_terms * (size_t) padded, 0);
    for (int j = 0; j < p.n_terms; j++) {
        const uint16_t * wp = static_cast<const uint16_t *>(w.values) + (p.terms[j].tap * ot) * in2 * kCols;
        uint16_t * dst = w_flat.data() + (size_t) j * (size_t) padded;
        for (int64_t i = 0; i < in2; i += 2) {
            dst[i] = wp[i * kCols];
            dst[i + 1] = wp[i * kCols + 1];
        }
    }
    const int64_t bytes = row_bytes(w);
    for (int64_t r = r_begin; r < r_end; r += 4) {
        const int64_t nr = std::min<int64_t>(4, r_end - r);
        __m512 acc[4] = {_mm512_setzero_ps(), _mm512_setzero_ps(), _mm512_setzero_ps(), _mm512_setzero_ps()};
        for (int j = 0; j < p.n_terms; j++) {
            const uint8_t * xr[4];
            term_rows<4>(p.terms[j], r, nr, bytes, zeros, xr);
            const uint16_t * wf = w_flat.data() + (size_t) j * (size_t) padded;
            int64_t i = 0;
            for (; i + 32 <= in2; i += 32) {
                const __m512i wv = _mm512_loadu_si512(wf + i);
                UNROLL for (int rr = 0; rr < 4; rr++) {
                    acc[rr] = Dot::add(acc[rr], wv, _mm512_loadu_si512(xr[rr] + i * 2));
                }
            }
            if (i < in2) {
                const __mmask32 m = (__mmask32) ((1u << (in2 - i)) - 1);
                const __m512i wv = _mm512_loadu_si512(wf + i);
                UNROLL for (int rr = 0; rr < 4; rr++) {
                    acc[rr] = Dot::add(acc[rr], wv, _mm512_maskz_loadu_epi16(m, xr[rr] + i * 2));
                }
            }
        }
        for (int64_t rr = 0; rr < nr; rr++) p.y[r + rr - p.y_from] = bias0 + _mm512_reduce_add_ps(acc[rr]);
    }
}

template <class Dot> void bf16_rows(const Product & p, int64_t r_begin, int64_t r_end, int64_t t_begin, int64_t t_end, const void * zeros,
              const float *) {
    if (p.w->out == 1 && p.y_stride == 1) return out1_bf16<Dot>(p, r_begin, r_end, zeros);
    for (int64_t t = t_begin; t < t_end; t++) {
        for (int64_t r = r_begin; r < r_end; r += kRows) tile_bf16<Dot>(p, r, std::min(kRows, r_end - r), t, zeros);
    }
}

}  // namespace irodori::avx512
