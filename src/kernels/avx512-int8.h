#pragma once

#include "avx512-products.h"

#include <cstring>

namespace irodori::avx512 {

// Each term's integer sums, corrected for any unsigned offset, times the weights' and the input row's scales, added to
// the float32 sums term after term, as the plain kernels add them. With a scale for each block of 32, as Q8_0 has, the
// conversions took a tenth of the products' time; a scale for each row cut the codec's time at int8 by 11% and a step
// of the DiT's by 10 to 12%, the CER unchanged (development machine, 2026-12-13).
//
// One tap (term j) of an int8 product over rows [r_begin, r_end) (at most kChunk rows so y stays in L1d).
// Keeping the tap loop outside the row loop keeps one tap's weight panel (9-37 KB in the codec) hot in L1d across all
// row tiles while writing/accumulating directly into p.y with zero stack acc buffer.
template <class Dot, int C, bool FirstTap>
void tap_int8_cols(const Product & p, int j, int64_t r_begin, int64_t r_end, int64_t t, int64_t cols,
                   const void * zeros, const float * zero_scale) {
    const Packed & w = *p.w;
    const int64_t ot = tiles8(w.out), padded = blocks(w.in) * kBlock;
    const Term & term = p.terms[j];
    const size_t at = (size_t) (term.tap * ot + t);
    const int8_t * wp = static_cast<const int8_t *>(w.values) + at * (size_t) padded * kCols8;

    __mmask16 mask[C];
    __m512 bias[C], cv[C];
    __m512i sum_init[C];
    UNROLL for (int c = 0; c < C; c++) {
        mask[c] = lanes(cols - c * 16);
        if constexpr (FirstTap) bias[c] = _mm512_maskz_loadu_ps(mask[c], p.bias + t * kCols8 + c * 16);
        cv[c] = _mm512_loadu_ps(w.scales.data() + at * kCols8 + c * 16);
        sum_init[c] = !Dot::offset ? _mm512_setzero_si512() : _mm512_loadu_si512(w.sums.data() + at * kCols8 + c * 16);
    }

    // A linear layer's panel is read from memory by its first rows and from the L2 cache by the rest, so the rows of one
    // bring the next into the L2 cache, a line for each four inputs: three tiles of rows bring the whole. The last panel
    // brings itself.
    const int8_t * next = wp + (p.n_terms == 1 && t + 1 < ot ? padded * kCols8 : 0);
    for (int64_t r0 = r_begin; r0 < r_end; r0 += Dot::rows) {
        const int64_t nr = std::min<int64_t>(Dot::rows, r_end - r0);
        const int8_t * ahead = next + (r0 - r_begin) / Dot::rows % 3 * padded * 16;
        __m512i iv[Dot::rows][C];
        UNROLL for (int rr = 0; rr < Dot::rows; rr++) {
            UNROLL for (int c = 0; c < C; c++) iv[rr][c] = sum_init[c];
        }
        const float * xs[Dot::rows];
        if (nr == Dot::rows && r0 >= term.lo && r0 + Dot::rows <= term.hi) {
            const int64_t first = r0 + term.offset;
            const uint8_t * xb = static_cast<const uint8_t *>(term.x) + first * padded;
            UNROLL for (int rr = 0; rr < Dot::rows; rr++) xs[rr] = p.x_scales + first + rr;
            for (int64_t k = 0; k < padded; k += 4) {
                const int8_t * wk = wp + k * kCols8;
                _mm_prefetch(reinterpret_cast<const char *>(ahead + k * 16), _MM_HINT_T1);
                __m512i wv[C];
                UNROLL for (int c = 0; c < C; c++) wv[c] = _mm512_loadu_si512(wk + c * 64);
                UNROLL for (int rr = 0; rr < Dot::rows; rr++) {
                    int32_t four;
                    std::memcpy(&four, xb + rr * padded + k, 4);
                    const __m512i x4 = _mm512_set1_epi32(four);
                    UNROLL for (int c = 0; c < C; c++) iv[rr][c] = Dot::add(iv[rr][c], x4, wv[c]);
                }
            }
        } else {
            const uint8_t * xr[Dot::rows];
            term_rows<Dot::rows>(term, r0, nr, padded, zeros, xr, p.x_scales, zero_scale, xs);
            for (int64_t k = 0; k < padded; k += 4) {
                const int8_t * wk = wp + k * kCols8;
                __m512i wv[C];
                UNROLL for (int c = 0; c < C; c++) wv[c] = _mm512_loadu_si512(wk + c * 64);
                UNROLL for (int rr = 0; rr < Dot::rows; rr++) {
                    int32_t four;
                    std::memcpy(&four, xr[rr] + k, 4);
                    const __m512i x4 = _mm512_set1_epi32(four);
                    UNROLL for (int c = 0; c < C; c++) iv[rr][c] = Dot::add(iv[rr][c], x4, wv[c]);
                }
            }
        }
        UNROLL for (int rr = 0; rr < Dot::rows; rr++) {
            if (rr >= nr) break;
            const __m512 scale = _mm512_set1_ps(*xs[rr]);
            float * yr = p.y + (r0 + rr - p.y_from) * p.y_stride + t * kCols8;
            UNROLL for (int c = 0; c < C; c++) {
                __m512 base;
                if constexpr (FirstTap) {
                    base = bias[c];
                } else {
                    base = _mm512_maskz_loadu_ps(mask[c], yr + c * 16);
                }
                _mm512_mask_storeu_ps(yr + c * 16, mask[c], _mm512_fmadd_ps(_mm512_cvtepi32_ps(iv[rr][c]), _mm512_mul_ps(cv[c], scale), base));
            }
        }
    }
}

template <class Dot> void run_int8_tile(const Product & p, int64_t r_begin, int64_t r_end, int64_t t, const void * zeros, const float * zero_scale) {
    const int64_t cols = std::min<int64_t>(kCols8, p.w->out - t * kCols8);
    if (p.n_terms <= 0 || r_begin >= r_end) return;
    const int64_t step = p.n_terms > 1 ? kChunk : (r_end - r_begin);
    for (int64_t rb = r_begin; rb < r_end; rb += step) {
        const int64_t re = std::min(r_end, rb + step);
        if (cols > 32) {
            tap_int8_cols<Dot, 3, true>(p, 0, rb, re, t, cols, zeros, zero_scale);
            for (int j = 1; j < p.n_terms; j++) tap_int8_cols<Dot, 3, false>(p, j, rb, re, t, cols, zeros, zero_scale);
        } else if (cols > 16) {
            tap_int8_cols<Dot, 2, true>(p, 0, rb, re, t, cols, zeros, zero_scale);
            for (int j = 1; j < p.n_terms; j++) tap_int8_cols<Dot, 2, false>(p, j, rb, re, t, cols, zeros, zero_scale);
        } else {
            tap_int8_cols<Dot, 1, true>(p, 0, rb, re, t, cols, zeros, zero_scale);
            for (int j = 1; j < p.n_terms; j++) tap_int8_cols<Dot, 1, false>(p, j, rb, re, t, cols, zeros, zero_scale);
        }
    }
}

template <class Dot> void out1_int8(const Product & p, int64_t r_begin, int64_t r_end, const void * zeros, const float * zero_scale) {
    const Packed & w = *p.w;
    const float bias0 = p.bias[0];
    const int64_t ot = tiles8(w.out), padded_in = blocks(w.in) * kBlock;
    const int64_t padded64 = (padded_in + 63) / 64 * 64;
    std::vector<int8_t> w_flat((size_t) p.n_terms * (size_t) padded64, 0);
    int32_t w_sum[8];
    float w_scale[8];
    for (int j = 0; j < p.n_terms; j++) {
        const size_t at = (size_t) (p.terms[j].tap * ot);
        const int8_t * wp = static_cast<const int8_t *>(w.values) + at * (size_t) padded_in * kCols8;
        int8_t * dst = w_flat.data() + (size_t) j * (size_t) padded64;
        for (int64_t k = 0; k < padded_in; k += 4) std::memcpy(dst + k, wp + k * kCols8, 4);
        w_sum[j] = w.sums[at * kCols8];
        w_scale[j] = w.scales[at * kCols8];
    }
    for (int64_t r = r_begin; r < r_end; r += 4) {
        const int64_t nr = std::min<int64_t>(4, r_end - r);
        float acc[4] = {bias0, bias0, bias0, bias0};
        for (int j = 0; j < p.n_terms; j++) {
            const uint8_t * xr[4];
            const float * xs[4];
            term_rows<4>(p.terms[j], r, nr, padded_in, zeros, xr, p.x_scales, zero_scale, xs);
            const int8_t * wf = w_flat.data() + (size_t) j * (size_t) padded64;
            __m512i iv[4] = {_mm512_setzero_si512(), _mm512_setzero_si512(), _mm512_setzero_si512(), _mm512_setzero_si512()};
            int64_t k = 0;
            for (; k + 64 <= padded_in; k += 64) {
                const __m512i wv = _mm512_loadu_si512(wf + k);
                UNROLL for (int rr = 0; rr < 4; rr++) iv[rr] = Dot::add(iv[rr], _mm512_loadu_si512(xr[rr] + k), wv);
            }
            if (k < padded_in) {
                const __m512i wv = _mm512_loadu_si512(wf + k);
                UNROLL for (int rr = 0; rr < 4; rr++) {
                    const __m512i xv = _mm512_zextsi256_si512(_mm256_loadu_si256(reinterpret_cast<const __m256i *>(xr[rr] + k)));
                    iv[rr] = Dot::add(iv[rr], xv, wv);
                }
            }
            const int32_t init = Dot::offset ? w_sum[j] : 0;
            const float ws = w_scale[j];
            UNROLL for (int rr = 0; rr < 4; rr++) {
                if (rr >= nr) break;
                const int32_t sum = init + _mm512_reduce_add_epi32(iv[rr]);
                acc[rr] = std::fma((float) sum, ws * (*xs[rr]), acc[rr]);
            }
        }
        for (int64_t rr = 0; rr < nr; rr++) p.y[r + rr - p.y_from] = acc[rr];
    }
}

}  // namespace irodori::avx512
