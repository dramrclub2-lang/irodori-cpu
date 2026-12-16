// The AVX2 matrix products: the tiles of F32, F16 (F16C), BF16 (widened to float32) and Q8_0 weights on FMA, and of
// int8 on vpmaddubsw, that convolutions, linear layers and the codec's residual units (avx2-codec.cpp) run on, over the
// weights avx2-pack.cpp packs.

#include <immintrin.h>

#include <algorithm>
#include <cstring>
#include <stdexcept>
#include <type_traits>
#include <utility>

#include "avx2-int8.h"
#include "avx2-products.h"
#include "numeric.h"

namespace irodori::avx2 {

thread_local Scratch<float> t_f32[2];
thread_local Scratch<uint8_t> t_q8[2];
thread_local Scratch<float> t_scales[2];
thread_local Scratch<float> t_pre_row;

namespace {

/**
 * Four bytes of a signed input row against four of a weight's in each lane, summed exactly: vpmaddubsw multiplies an
 * unsigned byte by a signed one and adds pairs with saturation at 16 bits, so it takes |x| and the weight with x's
 * sign. Both are at most 127 in magnitude (numeric.h's quantize()), so a pair is at most 32258 and never saturates;
 * vpmaddwd then adds the pairs into 32 bits.
 */
struct SignDot {
    // 4 rows by 2 vectors: 8 accumulators, two weight vectors, the input, its magnitude, the ones and a product.
    static constexpr int kRows = 4;
    static __m256i init(const Packed &, size_t) { return _mm256_setzero_si256(); }
    static int32_t init1(const Packed &, size_t) { return 0; }
    static __m256i dot(__m256i acc, __m256i x, __m256i w) {
        const __m256i pairs = _mm256_maddubs_epi16(_mm256_abs_epi8(x), _mm256_sign_epi8(w, x));
        return _mm256_add_epi32(acc, _mm256_madd_epi16(pairs, _mm256_set1_epi16(1)));
    }
    template <int C> static void step(__m256i (&acc)[C], __m256i x, const __m256i (&w)[C]) {
        const __m256i ax = _mm256_abs_epi8(x), ones = _mm256_set1_epi16(1);
        AVX2_UNROLL for (int c = 0; c < C; c++) {
            acc[c] = _mm256_add_epi32(acc[c], _mm256_madd_epi16(_mm256_maddubs_epi16(ax, _mm256_sign_epi8(w[c], x)), ones));
        }
    }
};

/** A float32 tile: kRows rows by kCols channels, each term's weights widened to float32 and summed by FMA. */
template <Format F> void tile(const Product & p, int64_t r0, int64_t nr, int64_t t, const void * zeros) {
    const Packed & w = *p.w;
    const int64_t cols = std::min<int64_t>(kCols, w.out - t * kCols), ot = tiles(w.out);
    const __m256 b0 = load(p.bias + t * kCols, cols), b1 = load(p.bias + t * kCols + 8, cols - 8);
    __m256 acc0[kRows], acc1[kRows];
    AVX2_UNROLL for (int rr = 0; rr < kRows; rr++) {
        acc0[rr] = b0;
        acc1[rr] = b1;
    }
    const int64_t row = F == Format::BF16 ? even(w.in) : w.in;
    for (int j = 0; j < p.n_terms; j++) {
        const Term & term = p.terms[j];
        const uint8_t * xb[kRows];
        term_rows<kRows>(term, r0, nr, row_bytes(w), zeros, xb);
        const float * xr[kRows];
        AVX2_UNROLL for (int rr = 0; rr < kRows; rr++) xr[rr] = reinterpret_cast<const float *>(xb[rr]);
        if constexpr (F == Format::BF16) {
            // A pair of inputs a lane, the first in its low half: shifted up, and masked, each is the float32 it rounds to.
            const uint16_t * wp = static_cast<const uint16_t *>(w.values) + (term.tap * ot + t) * row * kCols;
            const __m256i high = _mm256_set1_epi32((int) 0xffff0000u);
            for (int64_t i = 0; i < row; i += 2) {
                const __m256i * pair = reinterpret_cast<const __m256i *>(wp + i * kCols);
                const __m256 e0 = _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_loadu_si256(pair), 16));
                const __m256 e1 = _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_loadu_si256(pair + 1), 16));
                AVX2_UNROLL for (int rr = 0; rr < kRows; rr++) {
                    const __m256 b = _mm256_broadcast_ss(xr[rr] + i);
                    acc0[rr] = _mm256_fmadd_ps(b, e0, acc0[rr]);
                    acc1[rr] = _mm256_fmadd_ps(b, e1, acc1[rr]);
                }
                const __m256 o0 = _mm256_castsi256_ps(_mm256_and_si256(_mm256_loadu_si256(pair), high));
                const __m256 o1 = _mm256_castsi256_ps(_mm256_and_si256(_mm256_loadu_si256(pair + 1), high));
                AVX2_UNROLL for (int rr = 0; rr < kRows; rr++) {
                    const __m256 b = _mm256_broadcast_ss(xr[rr] + i + 1);
                    acc0[rr] = _mm256_fmadd_ps(b, o0, acc0[rr]);
                    acc1[rr] = _mm256_fmadd_ps(b, o1, acc1[rr]);
                }
            }
        } else {
            using W = std::conditional_t<F == Format::F16, uint16_t, float>;
            const W * wp = static_cast<const W *>(w.values) + (term.tap * ot + t) * row * kCols;
            for (int64_t i = 0; i < row; i++) {
                __m256 w0, w1;
                if constexpr (F == Format::F16) {
                    w0 = _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i *>(wp + i * kCols)));
                    w1 = _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i *>(wp + i * kCols + 8)));
                } else {
                    w0 = _mm256_loadu_ps(wp + i * kCols);
                    w1 = _mm256_loadu_ps(wp + i * kCols + 8);
                }
                AVX2_UNROLL for (int rr = 0; rr < kRows; rr++) {
                    const __m256 b = _mm256_broadcast_ss(xr[rr] + i);
                    acc0[rr] = _mm256_fmadd_ps(b, w0, acc0[rr]);
                    acc1[rr] = _mm256_fmadd_ps(b, w1, acc1[rr]);
                }
            }
        }
    }
    AVX2_UNROLL for (int rr = 0; rr < kRows; rr++) {
        if (rr >= nr) break;
        float * yr = p.y + (r0 + rr - p.y_from) * p.y_stride + t * kCols;
        store(yr, cols, acc0[rr]);
        store(yr + 8, cols - 8, acc1[rr]);
    }
}

// A Q8_0 linear layer run once a sentence, its blocks multiplied out in registers, R rows at a time so that one row
// (the duration predictor's modulation) and short tails waste no FMAs. The block's scales are read from L1d, which
// leaves the registers to 6 rows of sums.
template <int R> void tile_q8(const Product & p, int64_t r0, int64_t nr, int64_t t) {
    const Packed & w = *p.w;
    const int64_t cols = std::min<int64_t>(kCols, w.out - t * kCols), nb = w.in / kQ8Block;
    const __m256 b0 = load(p.bias + t * kCols, cols), b1 = load(p.bias + t * kCols + 8, cols - 8);
    __m256 acc0[R], acc1[R];
    AVX2_UNROLL for (int rr = 0; rr < R; rr++) {
        acc0[rr] = b0;
        acc1[rr] = b1;
    }
    const float * xbase = static_cast<const float *>(p.terms[0].x);
    const float * xr[R];
    AVX2_UNROLL for (int rr = 0; rr < R; rr++) xr[rr] = xbase + std::min(r0 + rr, p.rows - 1) * w.in;
    const auto * panels = static_cast<const Q8Panel *>(w.values) + t * nb;
    alignas(32) float scales[kCols];
    for (int64_t j = 0; j < nb; j++) {
        const Q8Panel & panel = panels[j];
        _mm256_store_ps(scales, _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i *>(panel.d))));
        _mm256_store_ps(scales + 8, _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i *>(panel.d + 8))));
        const int64_t base = j * kQ8Block;
        for (int64_t i = 0; i < kQ8Block; i++) {
            const __m256 q0 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64(reinterpret_cast<const __m128i *>(panel.q[i]))));
            const __m256 q1 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64(reinterpret_cast<const __m128i *>(panel.q[i] + 8))));
            const __m256 w0 = _mm256_mul_ps(_mm256_load_ps(scales), q0);
            const __m256 w1 = _mm256_mul_ps(_mm256_load_ps(scales + 8), q1);
            AVX2_UNROLL for (int rr = 0; rr < R; rr++) {
                const __m256 xv = _mm256_broadcast_ss(xr[rr] + base + i);
                acc0[rr] = _mm256_fmadd_ps(xv, w0, acc0[rr]);
                acc1[rr] = _mm256_fmadd_ps(xv, w1, acc1[rr]);
            }
        }
    }
    AVX2_UNROLL for (int rr = 0; rr < R; rr++) {
        if (rr >= nr) break;
        float * yr = p.y + (r0 + rr - p.y_from) * p.y_stride + t * kCols;
        store(yr, cols, acc0[rr]);
        store(yr + 8, cols - 8, acc1[rr]);
    }
}

}  // namespace

void run_out1_int8_sign(const Product & p, int64_t r_begin, int64_t r_end, const void * zeros, const float * zero_scale) {
    out1_int8<SignDot>(p, r_begin, r_end, zeros, zero_scale);
}

void run_rows(const Product & p, int64_t r_begin, int64_t r_end, int64_t t_begin, int64_t t_end, const void * zeros,
              const float * zero_scale) {
    if (p.w->out == 1 && p.y_stride == 1 && t_begin == 0 && t_end == 1) {
        run_rows_out1(p, r_begin, r_end, zeros, zero_scale);
        return;
    }
    const Format f = p.w->format;
    if (f == Format::Int8) {
        for (int64_t t = t_begin; t < t_end; t++) {
            if (offset_input(*p.w)) {
                run_int8_tile_vnni(p, r_begin, r_end, t, zeros, zero_scale);
            } else {
                int8_tile<SignDot>(p, r_begin, r_end, t, zeros, zero_scale);
            }
        }
        return;
    }
    if (f == Format::Q8_0) {
        for (int64_t t = t_begin; t < t_end; t++) {
            for (int64_t r = r_begin; r < r_end; r += kRows) {
                const int64_t nr = std::min(kRows, r_end - r);
                if (nr == 1) tile_q8<1>(p, r, 1, t);
                else if (nr <= 3) tile_q8<3>(p, r, nr, t);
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
                case Format::BF16: tile<Format::BF16>(p, r, nr, t, zeros); break;
                case Format::Int8:
                case Format::Q8_0: break;
            }
        }
    }
}

void run(const std::vector<Product> & ps) {
    struct Job {
        const Product * p;
        int64_t r_begin, r_end, t_begin, t_end;
    };
    int64_t chunks = 0, bytes = 0, total_ot = 0;
    bool all_linear_short = !ps.empty();
    for (const Product & p : ps) {
        chunks += (p.rows + kChunk - 1) / kChunk;
        bytes = std::max(bytes, row_bytes(*p.w));
        total_ot += tiles(p.w->out);
        if (p.n_terms != 1 || p.rows > 512) all_linear_short = false;
    }
    // Enough jobs for every thread to take several, when the rows alone are too few.
    const int64_t want = 8 * (int64_t) threads();
    std::vector<Job> jobs;
    // Linear layers of a few hundred rows with enough output tiles are split by columns alone, so that each weight
    // panel is read once for all the rows instead of once a chunk.
    if (all_linear_short && total_ot >= 2 * (int64_t) threads()) {
        for (const Product & p : ps) {
            const int64_t ot = tiles(p.w->out);
            const int64_t groups = std::max<int64_t>(1, std::min<int64_t>(ot, (want * ot + total_ot - 1) / total_ot));
            for (int64_t g = 0; g < groups; g++) {
                const int64_t t0 = g * ot / groups, t1 = (g + 1) * ot / groups;
                if (t0 < t1) jobs.push_back({&p, 0, p.rows, t0, t1});
            }
        }
    } else {
        for (const Product & p : ps) {
            const int64_t ot = tiles(p.w->out);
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

void convolve(const float * x, int64_t t, const Packed & w, const float * bias, int64_t dilation, float * y, const Snake * pre) {
    const Input in(w, x, t, pre);
    run({convolution(in, t, w, bias, dilation, y)});
}

void convolve_transposed(const float * x, int64_t t, const Packed & w, const float * bias, int64_t stride, float * y,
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
    run(ps);
}

}  // namespace

void release_products_scratch() {
    for (auto & a : t_f32) a = {};
    for (auto & a : t_q8) a = {};
    for (auto & a : t_scales) a = {};
    t_pre_row = {};
}

void conv1d(const float * x, int64_t t, const Packed & w, const float * bias, int64_t dilation, float * y) {
    convolve(x, t, w, bias, dilation, y, nullptr);
}

void linear_group(const float * x, int64_t t, const LinearOut * outs, int n, const RmsModulate * mod, float * work) {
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

void conv_transpose(const float * x, int64_t t, const Packed & w, const float * bias, int64_t stride, float * y) {
    convolve_transposed(x, t, w, bias, stride, y, nullptr);
}

void snake_conv1d(const float * x, int64_t t, const Snake & s, float * work, const Packed & w, const float * bias,
                  int64_t dilation, float * y) {
    if (rounds_input(w)) return convolve(x, t, w, bias, dilation, y, &s);
    snake(x, work, t, w.in, s.alpha, s.inv_alpha);
    convolve(work, t, w, bias, dilation, y, nullptr);
}

void snake_conv_transpose(const float * x, int64_t t, const Snake & s, float * work, const Packed & w, const float * bias,
                          int64_t stride, float * y) {
    if (rounds_input(w)) return convolve_transposed(x, t, w, bias, stride, y, &s);
    snake(x, work, t, w.in, s.alpha, s.inv_alpha);
    convolve_transposed(work, t, w, bias, stride, y, nullptr);
}

}  // namespace irodori::avx2
