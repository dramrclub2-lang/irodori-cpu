#pragma once

// The int8 products' tiles and conv_out's int8 dot products, written once for the two ways an AVX2 CPU multiplies
// bytes: Dot is SignDot (avx2-products.cpp) or AVX-VNNI's (avx-vnni.cpp, the one file built for it). Everything here has
// internal linkage, so that no function built for AVX-VNNI stands in for one of the AVX2 build at link time.

#include <immintrin.h>

#include <algorithm>
#include <cstring>
#include <vector>

#include "avx2-products.h"

namespace irodori::avx2 {
namespace {

/**
 * Each term's integer sums, times the weights' and the input row's scales, added to the float32 sums term after term
 * from the bias, as the plain kernels add them. A term's tap runs over a chunk of rows before the next, so that its
 * panel stays in L1d.
 */
template <class Dot, int C, bool FirstTap>
void tap_int8(const Product & p, int j, int64_t r_begin, int64_t r_end, int64_t t, int64_t cols, const void * zeros,
              const float * zero_scale) {
    constexpr int R = Dot::kRows;
    const Packed & w = *p.w;
    const int64_t padded = blocks(w.in) * kBlock;
    const Term & term = p.terms[j];
    const size_t at = (size_t) (term.tap * tiles(w.out) + t);
    const int8_t * wp = static_cast<const int8_t *>(w.values) + at * (size_t) padded * kCols;
    __m256 bias[C], cv[C];
    __m256i init[C];
    AVX2_UNROLL for (int c = 0; c < C; c++) {
        if constexpr (FirstTap) bias[c] = load(p.bias + t * kCols + c * 8, cols - c * 8);
        cv[c] = _mm256_loadu_ps(w.scales.data() + at * kCols + c * 8);
        init[c] = Dot::init(w, at * kCols + c * 8);
    }
    for (int64_t r0 = r_begin; r0 < r_end; r0 += R) {
        const int64_t nr = std::min<int64_t>(R, r_end - r0);
        const uint8_t * xr[R];
        const float * xs[R];
        for (int rr = 0; rr < R; rr++) {
            const int64_t r = r0 + rr;
            const bool valid = rr < nr && r >= term.lo && r < term.hi;
            xr[rr] = valid ? static_cast<const uint8_t *>(term.x) + (r + term.offset) * padded : static_cast<const uint8_t *>(zeros);
            xs[rr] = valid ? p.x_scales + r + term.offset : zero_scale;
        }
        __m256i acc[R][C];
        AVX2_UNROLL for (int rr = 0; rr < R; rr++) {
            AVX2_UNROLL for (int c = 0; c < C; c++) acc[rr][c] = init[c];
        }
        for (int64_t k = 0; k < padded; k += 4) {
            const int8_t * wk = wp + k * kCols;
            __m256i wv[C];
            AVX2_UNROLL for (int c = 0; c < C; c++) wv[c] = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(wk + c * 32));
            AVX2_UNROLL for (int rr = 0; rr < R; rr++) {
                int32_t four;
                std::memcpy(&four, xr[rr] + k, 4);
                Dot::template step<C>(acc[rr], _mm256_set1_epi32(four), wv);
            }
        }
        AVX2_UNROLL for (int rr = 0; rr < R; rr++) {
            if (rr >= nr) break;
            const __m256 scale = _mm256_set1_ps(*xs[rr]);
            float * yr = p.y + (r0 + rr - p.y_from) * p.y_stride + t * kCols;
            AVX2_UNROLL for (int c = 0; c < C; c++) {
                const int64_t n = cols - c * 8;
                __m256 base;
                if constexpr (FirstTap) {
                    base = bias[c];
                } else {
                    base = load(yr + c * 8, n);
                }
                store(yr + c * 8, n, _mm256_fmadd_ps(_mm256_cvtepi32_ps(acc[rr][c]), _mm256_mul_ps(cv[c], scale), base));
            }
        }
    }
}

template <class Dot>
void int8_tile(const Product & p, int64_t r_begin, int64_t r_end, int64_t t, const void * zeros, const float * zero_scale) {
    const int64_t cols = std::min<int64_t>(kCols, p.w->out - t * kCols);
    if (p.n_terms <= 0 || r_begin >= r_end) return;
    const int64_t step = p.n_terms > 1 ? kChunk : (r_end - r_begin);
    for (int64_t rb = r_begin; rb < r_end; rb += step) {
        const int64_t re = std::min(r_end, rb + step);
        if (cols > 8) {
            tap_int8<Dot, 2, true>(p, 0, rb, re, t, cols, zeros, zero_scale);
            for (int j = 1; j < p.n_terms; j++) tap_int8<Dot, 2, false>(p, j, rb, re, t, cols, zeros, zero_scale);
        } else {
            tap_int8<Dot, 1, true>(p, 0, rb, re, t, cols, zeros, zero_scale);
            for (int j = 1; j < p.n_terms; j++) tap_int8<Dot, 1, false>(p, j, rb, re, t, cols, zeros, zero_scale);
        }
    }
}

/** conv_out's int8 product: its one channel's weights gathered from the panels, each row a dot product of 32 bytes a step. */
template <class Dot>
void out1_int8(const Product & p, int64_t r_begin, int64_t r_end, const void * zeros, const float * zero_scale) {
    const Packed & w = *p.w;
    const int64_t ot = tiles(w.out), padded = blocks(w.in) * kBlock;
    std::vector<int8_t> flat((size_t) (p.n_terms * padded));
    int32_t init[8];
    float scale[8];
    for (int j = 0; j < p.n_terms; j++) {
        const size_t at = (size_t) (p.terms[j].tap * ot);
        const int8_t * wp = static_cast<const int8_t *>(w.values) + at * (size_t) padded * kCols;
        for (int64_t k = 0; k < padded; k += 4) std::memcpy(&flat[(size_t) (j * padded + k)], wp + k * kCols, 4);
        init[j] = Dot::init1(w, at * kCols);
        scale[j] = w.scales[at * kCols];
    }
    for (int64_t r = r_begin; r < r_end; r += 4) {
        const int64_t nr = std::min<int64_t>(4, r_end - r);
        float acc[4] = {p.bias[0], p.bias[0], p.bias[0], p.bias[0]};
        for (int j = 0; j < p.n_terms; j++) {
            const Term & term = p.terms[j];
            const uint8_t * xr[4];
            const float * xs[4];
            for (int rr = 0; rr < 4; rr++) {
                const int64_t row = r + rr;
                const bool valid = rr < nr && row >= term.lo && row < term.hi;
                xr[rr] = valid ? static_cast<const uint8_t *>(term.x) + (row + term.offset) * padded : static_cast<const uint8_t *>(zeros);
                xs[rr] = valid ? p.x_scales + row + term.offset : zero_scale;
            }
            const int8_t * wf = &flat[(size_t) (j * padded)];
            __m256i iv[4] = {_mm256_setzero_si256(), _mm256_setzero_si256(), _mm256_setzero_si256(), _mm256_setzero_si256()};
            for (int64_t k = 0; k < padded; k += 32) {
                const __m256i wv = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(wf + k));
                AVX2_UNROLL for (int rr = 0; rr < 4; rr++) {
                    iv[rr] = Dot::dot(iv[rr], _mm256_loadu_si256(reinterpret_cast<const __m256i *>(xr[rr] + k)), wv);
                }
            }
            for (int rr = 0; rr < nr; rr++) acc[rr] = std::fma((float) (init[j] + hsum_epi32(iv[rr])), scale[j] * *xs[rr], acc[rr]);
        }
        for (int64_t rr = 0; rr < nr; rr++) p.y[r + rr - p.y_from] = acc[rr];
    }
}

}  // namespace
}  // namespace irodori::avx2
