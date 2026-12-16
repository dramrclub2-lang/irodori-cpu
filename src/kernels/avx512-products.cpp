// Convolutions and linear layers for the AVX-512 family. Each set supplies the products of rounded rows.

#include <immintrin.h>

#include <algorithm>
#include <cstring>
#include <memory>
#include <stdexcept>
#include <type_traits>

#include "avx512-products.h"
#include "numeric.h"

namespace irodori {
namespace avx512 {

// The rounded inputs, one product's at a time on each thread. Allocated for each product, the codec's largest (46 MB
// for 10 s of speech) were mapped and faulted in afresh every time, 1.7% of the codec's time at int8 under 1.5 CPUs
// (2026-12-13).
// Two sets, so that the codec's residual units can round the next unit's input while they read their own.
thread_local Scratch<uint16_t> t_bf16[2];
thread_local Scratch<uint8_t> t_u8[2];
thread_local Scratch<float> t_scales[2];
thread_local Scratch<float> t_pre_row;

namespace {

template <Format F> void tile(const Product & p, int64_t r0, int64_t nr, int64_t t, const void * zeros) {
    const Packed & w = *p.w;
    const int64_t cols = std::min<int64_t>(kCols, w.out - t * kCols), ot = tiles(w.out);
    const __mmask16 m0 = lanes(cols), m1 = lanes(cols - 16);
    const __m512 b0 = _mm512_maskz_loadu_ps(m0, p.bias + t * kCols), b1 = _mm512_maskz_loadu_ps(m1, p.bias + t * kCols + 16);
    __m512 acc0[kRows], acc1[kRows];
    UNROLL for (int rr = 0; rr < kRows; rr++) {
        acc0[rr] = b0;
        acc1[rr] = b1;
    }
    const int64_t row = w.in;
    for (int j = 0; j < p.n_terms; j++) {
        const Term & term = p.terms[j];
        const uint8_t * xr[kRows];
        term_rows<kRows>(term, r0, nr, row_bytes(w), zeros, xr);
        using W = std::conditional_t<F == Format::F16, uint16_t, float>;
        const W * wp = static_cast<const W *>(w.values) + (term.tap * ot + t) * row * kCols;
        for (int64_t i = 0; i < row; i++) {
            __m512 w0, w1;
            if constexpr (F == Format::F16) {
                w0 = _mm512_cvtph_ps(_mm256_loadu_si256(reinterpret_cast<const __m256i *>(wp + i * kCols)));
                w1 = _mm512_cvtph_ps(_mm256_loadu_si256(reinterpret_cast<const __m256i *>(wp + i * kCols + 16)));
            } else {
                w0 = _mm512_loadu_ps(wp + i * kCols);
                w1 = _mm512_loadu_ps(wp + i * kCols + 16);
            }
            UNROLL for (int rr = 0; rr < kRows; rr++) {
                const __m512 b = _mm512_set1_ps(reinterpret_cast<const float *>(xr[rr])[i]);
                acc0[rr] = _mm512_fmadd_ps(b, w0, acc0[rr]);
                acc1[rr] = _mm512_fmadd_ps(b, w1, acc1[rr]);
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

// On-the-fly Q8_0 dequantization in registers (no scratch tile expansion or F16 round-trip), specialized for R rows
// so single-row (duration mod) and short-tail products avoid wasted FMAs.
template <int R> void tile_q8(const Product & p, int64_t r0, int64_t nr, int64_t t) {
    const Packed & w = *p.w;
    const int64_t cols = std::min<int64_t>(kCols, w.out - t * kCols), nb = w.in / kQ8Block;
    const __mmask16 m0 = lanes(cols), m1 = lanes(cols - 16);
    const __m512 b0 = _mm512_maskz_loadu_ps(m0, p.bias + t * kCols), b1 = _mm512_maskz_loadu_ps(m1, p.bias + t * kCols + 16);
    __m512 acc0[R], acc1[R];
    UNROLL for (int rr = 0; rr < R; rr++) {
        acc0[rr] = b0;
        acc1[rr] = b1;
    }
    const float * xbase = static_cast<const float *>(p.terms[0].x);
    const float * xr[R];
    UNROLL for (int rr = 0; rr < R; rr++) xr[rr] = xbase + std::min(r0 + rr, p.rows - 1) * w.in;
    const auto * panels = static_cast<const Q8Panel *>(w.values) + t * nb;
    for (int64_t j = 0; j < nb; j++) {
        const Q8Panel & panel = panels[j];
        const __m512 s0 = _mm512_cvtph_ps(_mm256_loadu_si256(reinterpret_cast<const __m256i *>(panel.d)));
        const __m512 s1 = _mm512_cvtph_ps(_mm256_loadu_si256(reinterpret_cast<const __m256i *>(panel.d + 16)));
        const int64_t base = j * kQ8Block;
        for (int64_t i = 0; i < kQ8Block; i++) {
            const __m512 q0 = _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i *>(panel.q[i]))));
            const __m512 q1 = _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i *>(panel.q[i] + 16))));
            const __m512 w0 = _mm512_mul_ps(s0, q0);
            const __m512 w1 = _mm512_mul_ps(s1, q1);
            UNROLL for (int rr = 0; rr < R; rr++) {
                const __m512 xv = _mm512_set1_ps(xr[rr][base + i]);
                acc0[rr] = _mm512_fmadd_ps(xv, w0, acc0[rr]);
                acc1[rr] = _mm512_fmadd_ps(xv, w1, acc1[rr]);
            }
        }
    }
    UNROLL for (int rr = 0; rr < R; rr++) {
        if (rr >= nr) break;
        float * yr = p.y + (r0 + rr - p.y_from) * p.y_stride + t * kCols;
        _mm512_mask_storeu_ps(yr, m0, acc0[rr]);
        _mm512_mask_storeu_ps(yr + 16, m1, acc1[rr]);
    }
}

}  // namespace

/** The tiles of p's output columns t_begin to t_end over rows r_begin to r_end. */
void Products::run_rows(const Product & p, int64_t r_begin, int64_t r_end, int64_t t_begin, int64_t t_end, const void * zeros,
              const float * zero_scale) const {
    const Format f = p.w->format;
    if (f == Format::Int8) return int8(p, r_begin, r_end, t_begin, t_end, zeros, zero_scale);
    if (f == Format::BF16) return bf16(p, r_begin, r_end, t_begin, t_end, zeros, zero_scale);
    if (p.w->out == 1 && p.y_stride == 1 && t_begin == 0 && t_end == 1) {
        run_rows_out1(p, r_begin, r_end, zeros);
        return;
    }
    if (f == Format::Q8_0) {
        for (int64_t t = t_begin; t < t_end; t++) {
            for (int64_t r = r_begin; r < r_end; r += kRows) {
                const int64_t nr = std::min(kRows, r_end - r);
                if (nr == 1) tile_q8<1>(p, r, 1, t);
                else if (nr <= 4) tile_q8<4>(p, r, nr, t);
                else if (nr <= 8) tile_q8<8>(p, r, nr, t);
                else tile_q8<kRows>(p, r, nr, t);
            }
        }
        return;
    }
    for (int64_t t = t_begin; t < t_end; t++) {
        for (int64_t r = r_begin; r < r_end; r += kRows) {
            const int64_t nr = std::min(kRows, r_end - r);
            switch (f) {
                case Format::F32: tile<Format::F32>(p, r, nr, t, zeros); break;
                case Format::F16: tile<Format::F16>(p, r, nr, t, zeros); break;
                case Format::BF16:
                case Format::Int8:
                case Format::Q8_0: break;
            }
        }
    }
}

void Products::run(const std::vector<Product> & ps) const {
    struct Job {
        const Product * p;
        int64_t r_begin, r_end, t_begin, t_end;
    };
    int64_t chunks = 0, bytes = 0, total_ot = 0;
    bool all_linear_short = !ps.empty();
    for (const Product & p : ps) {
        chunks += (p.rows + kChunk - 1) / kChunk;
        bytes = std::max(bytes, row_bytes(*p.w));
        total_ot += output_tiles(*p.w);
        if (p.n_terms != 1 || p.rows > 512) all_linear_short = false;
    }
    // Enough jobs for every thread to take several, when the rows alone are too few.
    const int64_t want = 8 * (int64_t) threads();
    std::vector<Job> jobs;
    // For linear layers with moderate row counts and enough output tiles, partition along output columns only so each
    // weight panel is streamed once across all rows instead of once per kChunk.
    if (all_linear_short && total_ot >= 2 * (int64_t) threads()) {
        for (const Product & p : ps) {
            const int64_t ot = output_tiles(*p.w);
            const int64_t groups = std::max<int64_t>(1, std::min<int64_t>(ot, (want * ot + total_ot - 1) / total_ot));
            for (int64_t g = 0; g < groups; g++) {
                const int64_t t0 = g * ot / groups, t1 = (g + 1) * ot / groups;
                if (t0 < t1) jobs.push_back({&p, 0, p.rows, t0, t1});
            }
        }
    } else {
        for (const Product & p : ps) {
            const int64_t ot = output_tiles(*p.w);
            const int64_t groups = std::max<int64_t>(1, std::min<int64_t>(ot, (want + chunks - 1) / std::max<int64_t>(chunks, 1)));
            const int64_t per = (ot + groups - 1) / groups;
            for (int64_t r = 0; r < p.rows; r += kChunk) {
                for (int64_t t = 0; t < ot; t += per) jobs.push_back({&p, r, std::min(p.rows, r + kChunk), t, std::min(ot, t + per)});
            }
        }
    }
    const std::vector<uint8_t> zeros((size_t) bytes, 0);
    const float zero_scale = 0.0f;
    parallel_for((int64_t) jobs.size(), [&](int64_t j) {
        const Job & job = jobs[(size_t) j];
        run_rows(*job.p, job.r_begin, job.r_end, job.t_begin, job.t_end, zeros.data(), &zero_scale);
    });
}

/** conv1d's product: output row r of tap j reads input row r + j d - (k - 1) d / 2, zero beyond the input. */
Product convolution(const Input & in, int64_t t, const Packed & w, const float * bias, int64_t dilation, float * y) {
    if (w.k < 1) throw std::logic_error("a convolution needs at least one tap");
    if (w.k > 8) throw std::logic_error("convolutions wider than 8 taps are not written");
    Product p{y, w.out, t, &w, bias, in.scales, {}, (int) w.k};
    const int64_t pad = (w.k - 1) * dilation / 2;
    for (int64_t tap = 0; tap < w.k; tap++) {
        const int64_t offset = tap * dilation - pad;
        p.terms[tap] = {in.x, offset, std::max<int64_t>(0, -offset), std::min<int64_t>(t, t - offset), tap};
    }
    return p;
}

namespace {

void convolve(const Products & products, const float * x, int64_t t, const Packed & w, const float * bias, int64_t dilation, float * y, const Snake * pre) {
    const Input in(w, x, t, pre);
    products.run({convolution(in, t, w, bias, dilation, y)});
}

void convolve_transposed(const Products & products, const float * x, int64_t t, const Packed & w, const float * bias, int64_t stride, float * y,
                         const Snake * pre) {
    // Output sample f * s + j of phase j is tap j + s/2 of input frame f, plus tap j + s/2 + s of frame f - 1 in the
    // first half of the phases or tap j - s/2 of frame f + 1 in the second: two terms per phase.
    const Input in(w, x, t, pre);
    const int64_t half = stride / 2;
    std::vector<Product> ps;
    for (int64_t j = 0; j < stride; j++) {
        Product p{y + j * w.out, stride * w.out, t, &w, bias, in.scales, {}, 2};
        p.terms[0] = {in.x, 0, 0, t, j + half};
        p.terms[1] = j < half ? Term{in.x, -1, 1, t, j + half + stride} : Term{in.x, 1, 0, t - 1, j - half};
        // The two scaled integer sums must reach the FMA in tap order, as in the plain convolution.
        if (w.format == Format::Int8 && j >= half) std::swap(p.terms[0], p.terms[1]);
        ps.push_back(p);
    }
    products.run(ps);
}

}  // namespace

void release_products_scratch() {
    for (auto & a : t_bf16) a = {};
    for (auto & a : t_u8) a = {};
    for (auto & a : t_scales) a = {};
    t_pre_row = {};
}

void Products::conv1d(const float * x, int64_t t, const Packed & w, const float * bias, int64_t dilation, float * y) const {
    convolve(*this, x, t, w, bias, dilation, y, nullptr);
}

void Products::linear_group(const float * x, int64_t t, const LinearOut * outs, int n, const RmsModulate * mod, float * work) const {
    if (n <= 0) return;
    const float * src = x;
    const RmsModulate * fused_mod = nullptr;
    std::vector<float> tmp;
    if (mod) {
        if (rounds_input(*outs[0].w)) {
            fused_mod = mod;
        } else {
            const int64_t in = outs[0].w->in;
            if (!work) {
                tmp.resize((size_t) (t * in));
                work = tmp.data();
            }
            rms_norm_modulate(x, t, in, mod->eps, mod->shift, mod->scale, work);
            src = work;
        }
    }
    const Input in(*outs[0].w, src, t, nullptr, fused_mod);
    std::vector<Product> ps;
    ps.reserve((size_t) n);
    for (int i = 0; i < n; i++) {
        if (outs[i].w->k != 1 || outs[i].w->in != outs[0].w->in || outs[i].w->format != outs[0].w->format) {
            throw std::logic_error("linear_group outputs must be linear layers of the same input width and format");
        }
        ps.push_back(convolution(in, t, *outs[i].w, outs[i].bias, 1, outs[i].y));
    }
    run(ps);
}

void Products::conv_transpose(const float * x, int64_t t, const Packed & w, const float * bias, int64_t stride, float * y) const {
    convolve_transposed(*this, x, t, w, bias, stride, y, nullptr);
}

void Products::snake_conv1d(const float * x, int64_t t, const Snake & s, float * work, const Packed & w, const float * bias,
                  int64_t dilation, float * y) const {
    if (rounds_input(w)) return convolve(*this, x, t, w, bias, dilation, y, &s);
    snake(x, work, t, w.in, s.alpha, s.inv_alpha);
    convolve(*this, work, t, w, bias, dilation, y, nullptr);
}

void Products::snake_conv_transpose(const float * x, int64_t t, const Snake & s, float * work, const Packed & w, const float * bias,
                          int64_t stride, float * y) const {
    if (rounds_input(w)) return convolve_transposed(*this, x, t, w, bias, stride, y, &s);
    snake(x, work, t, w.in, s.alpha, s.inv_alpha);
    convolve_transposed(*this, work, t, w, bias, stride, y, nullptr);
}

}  // namespace avx512
}  // namespace irodori
