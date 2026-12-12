// The AVX-512 matrix products: packing a weight once, and the tiles of F32, F16, BF16 (vdpbf16ps) and int8 (vpdpbusd)
// products that convolutions and linear layers run on. A precision's instructions run only once the CPU is known to
// have them.

#include <immintrin.h>

#include <algorithm>
#include <cstring>
#include <memory>
#include <stdexcept>
#include <type_traits>

#include "avx512.h"
#include "numeric.h"
#include "parallel.h"

#if defined(__clang__)
#define UNROLL _Pragma("unroll")
#else
#define UNROLL _Pragma("GCC unroll 16")
#endif

namespace irodori {
namespace avx512 {

namespace {

// A tile is 12 output rows by 32 output channels: 24 accumulators of the 32 registers, two weight vectors and a
// broadcast input. int8 keeps 6 rows, since each needs its block's integer sums beside its float32 ones.
constexpr int64_t kCols = 32;
constexpr int64_t kRows = 12;
constexpr int64_t kRows8 = 6;
constexpr int64_t kChunk = 96;

int64_t tiles(int64_t out) { return (out + kCols - 1) / kCols; }
int64_t blocks(int64_t in) { return (in + kBlock - 1) / kBlock; }
int64_t even(int64_t in) { return (in + 1) / 2 * 2; }

// Widening half precision is exact, so vcvtph2ps gives f16_to_f32's values.
void source_row(const Source & w, int64_t tap, int64_t o, float * row) {
    const int64_t at = (tap * w.out + o) * w.in;
    if (w.type == DType::F32) {
        std::copy(static_cast<const float *>(w.data) + at, static_cast<const float *>(w.data) + at + w.in, row);
    } else if (w.type == DType::F16) {
        const uint16_t * h = static_cast<const uint16_t *>(w.data) + at;
        int64_t i = 0;
        for (; i + 16 <= w.in; i += 16) _mm512_storeu_ps(row + i, _mm512_cvtph_ps(_mm256_loadu_si256(reinterpret_cast<const __m256i *>(h + i))));
        for (; i < w.in; i++) row[i] = f16_to_f32(h[i]);
    } else {
        const Q8Block * b = static_cast<const Q8Block *>(w.data) + at / kQ8Block;
        for (int64_t j = 0; j * kQ8Block < w.in; j++) {
            const float scale = f16_to_f32(b[j].d);
            for (int64_t i = 0; i < kQ8Block && j * kQ8Block + i < w.in; i++) row[j * kQ8Block + i] = scale * b[j].q[i];
        }
    }
}

/** One input of a product: output row r reads input row r + offset when lo <= r < hi, and zeros otherwise. */
struct Term {
    const void * x;  // the input's rows in the format's form
    int64_t offset, lo, hi;
    int64_t tap;
};

/** y[r * y_stride + o] = bias[o] + sum over terms of x[r + offset] times the tap's weight, for r < rows. */
struct Product {
    float * y;
    int64_t y_stride, rows;
    const Packed * w;
    const float * bias;
    const float * x_scales;  // int8: each input row's scale per block
    Term terms[8];
    int n_terms;
};

/** bf16_bits() of 16 values: the same integer rounding, a denormal to a signed zero and a NaN kept quiet. */
__m256i bf16_16(__m512 v) {
    const __m512i u = _mm512_castps_si512(v);
    const __m512i rounded = _mm512_srli_epi32(
        _mm512_add_epi32(_mm512_add_epi32(u, _mm512_set1_epi32(0x7fff)), _mm512_and_si512(_mm512_srli_epi32(u, 16), _mm512_set1_epi32(1))), 16);
    const __m512i abs = _mm512_and_si512(u, _mm512_set1_epi32(0x7fffffff));
    const __m512i sign = _mm512_and_si512(_mm512_srli_epi32(u, 16), _mm512_set1_epi32(0x8000));
    const __mmask16 denormal = _mm512_cmpeq_epi32_mask(_mm512_and_si512(u, _mm512_set1_epi32(0x7f800000)), _mm512_setzero_si512());
    const __mmask16 nan = _mm512_cmpgt_epi32_mask(abs, _mm512_set1_epi32(0x7f800000));
    __m512i out = _mm512_mask_mov_epi32(rounded, denormal, sign);
    out = _mm512_mask_mov_epi32(out, nan, _mm512_or_si512(_mm512_srli_epi32(u, 16), _mm512_set1_epi32(0x40)));
    return _mm512_cvtepi32_epi16(out);
}

/** quantize_block() of a whole block of kBlock values, offset by 128 to unsigned as vpdpbusd takes them. */
float quantize_32(const float * v, uint8_t * u) {
    const __m512 a = _mm512_loadu_ps(v), b = _mm512_loadu_ps(v + 16);
    const float most = _mm512_reduce_max_ps(_mm512_max_ps(_mm512_abs_ps(a), _mm512_abs_ps(b)));
    const __m512 inverse = _mm512_set1_ps(most > 0 ? 127.0f / most : 0.0f);
    const __m512i qa = _mm512_cvt_roundps_epi32(_mm512_mul_ps(a, inverse), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
    const __m512i qb = _mm512_cvt_roundps_epi32(_mm512_mul_ps(b, inverse), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
    const __m128i offset = _mm_set1_epi8((char) 0x80);
    _mm_storeu_si128(reinterpret_cast<__m128i *>(u), _mm_xor_si128(_mm512_cvtepi32_epi8(qa), offset));
    _mm_storeu_si128(reinterpret_cast<__m128i *>(u + 16), _mm_xor_si128(_mm512_cvtepi32_epi8(qb), offset));
    return most / 127.0f;
}

/** Storage kept for the thread and grown as needed, left uninitialized. */
template <typename T> class Scratch {
public:
    T * get(int64_t n) {
        if (n > size_) {
            data_.reset(new T[(size_t) n]);
            size_ = n;
        }
        return data_.get();
    }

private:
    std::unique_ptr<T[]> data_;
    int64_t size_ = 0;
};

// The rounded inputs, one product's at a time on each thread. Allocated for each product, the codec's largest (46 MB
// for 10 s of speech) were mapped and faulted in afresh every time, 1.7% of the codec's time at int8 under 1.5 CPUs
// (2026-12-13).
thread_local Scratch<uint16_t> t_bf16;
thread_local Scratch<uint8_t> t_u8;
thread_local Scratch<float> t_scales;

/**
 * The input of a product in the weight's format: float32 as given, BF16 pairs, or int8 blocks offset to unsigned, by
 * the same rounding as numeric.h's, so that the plain kernels multiply the same values. With `pre`, of the snake of x,
 * taken a row at a time as it is rounded, which spares writing it out and reading it back.
 */
struct Input {
    uint16_t * bf16 = nullptr;
    uint8_t * u8 = nullptr;
    float * scales = nullptr;
    const void * x;

    Input(const Packed & w, const float * x_in, int64_t t, const Snake * pre = nullptr) : x(x_in) {
        const int64_t in = w.in;
        // Row r of the input, through the chunk's buffer when it is a snake's.
        auto row_of = [&](int64_t r, float * snaked) -> const float * {
            if (!pre) return x_in + r * in;
            snake_row(x_in + r * in, snaked, in, *pre);
            return snaked;
        };
        if (w.format == Format::BF16) {
            const int64_t row = even(in);
            bf16 = t_bf16.get(t * row);
            parallel_for((t + kChunk - 1) / kChunk, [&](int64_t c) {
                const std::unique_ptr<float[]> snaked(pre ? new float[(size_t) in] : nullptr);
                for (int64_t r = c * kChunk; r < std::min(t, (c + 1) * kChunk); r++) {
                    const float * xr = row_of(r, snaked.get());
                    uint16_t * dst = &bf16[(size_t) (r * row)];
                    int64_t i = 0;
                    for (; i + 16 <= in; i += 16) _mm256_storeu_si256(reinterpret_cast<__m256i *>(dst + i), bf16_16(_mm512_loadu_ps(xr + i)));
                    for (; i < in; i++) dst[i] = bf16_bits(xr[i]);
                    if (row > in) dst[in] = 0;
                }
            });
            x = bf16;
        } else if (w.format == Format::Int8) {
            const int64_t nb = blocks(in), row = nb * kBlock;
            u8 = t_u8.get(t * row);
            scales = t_scales.get(t * nb);
            parallel_for((t + kChunk - 1) / kChunk, [&](int64_t c) {
                const std::unique_ptr<float[]> snaked(pre ? new float[(size_t) in] : nullptr);
                for (int64_t r = c * kChunk; r < std::min(t, (c + 1) * kChunk); r++) {
                    const float * xr = row_of(r, snaked.get());
                    for (int64_t j = 0; j < nb; j++) {
                        uint8_t * u = &u8[(size_t) (r * row + j * kBlock)];
                        const float * v = xr + j * kBlock;
                        if ((j + 1) * kBlock <= in) {
                            scales[(size_t) (r * nb + j)] = quantize_32(v, u);
                            continue;
                        }
                        scales[(size_t) (r * nb + j)] = quantize_block(v, in - j * kBlock, reinterpret_cast<int8_t *>(u));
                        // vpdpbusd multiplies unsigned bytes: q + 128, whose extra 128 times the weights' sum is taken off.
                        for (int64_t i = 0; i < kBlock; i++) u[i] ^= 0x80;
                    }
                }
            });
            x = u8;
        }
    }
};

int64_t row_bytes(const Packed & w) {
    switch (w.format) {
        case Format::F32: return w.in * 4;
        case Format::F16: return w.in * 4;  // its input is float32
        case Format::BF16: return even(w.in) * 2;
        case Format::Int8: return blocks(w.in) * kBlock;
    }
    return 0;
}

__mmask16 lanes(int64_t n) { return n >= 16 ? (__mmask16) 0xffff : n <= 0 ? (__mmask16) 0 : (__mmask16) ((1u << n) - 1); }

/** A tile's input rows of a term: rows of the input, or `zeros` where a row falls outside it. */
template <int64_t R> void term_rows(const Term & term, int64_t r0, int64_t nr, int64_t bytes, const void * zeros, const uint8_t * xr[R]) {
    for (int64_t rr = 0; rr < R; rr++) {
        const int64_t r = r0 + rr;
        xr[rr] = rr < nr && r >= term.lo && r < term.hi ? static_cast<const uint8_t *>(term.x) + (r + term.offset) * bytes
                                                         : static_cast<const uint8_t *>(zeros);
    }
}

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
    const int64_t row = F == Format::BF16 ? even(w.in) : w.in;
    for (int j = 0; j < p.n_terms; j++) {
        const Term & term = p.terms[j];
        const uint8_t * xr[kRows];
        term_rows<kRows>(term, r0, nr, row_bytes(w), zeros, xr);
        if constexpr (F == Format::BF16) {
            const uint16_t * wp = static_cast<const uint16_t *>(w.values) + (term.tap * ot + t) * row * kCols;
            for (int64_t i = 0; i < row; i += 2) {
                const __m512bh w0 = (__m512bh) _mm512_loadu_si512(wp + i * kCols), w1 = (__m512bh) _mm512_loadu_si512(wp + i * kCols + 32);
                UNROLL for (int rr = 0; rr < kRows; rr++) {
                    int32_t pair;
                    std::memcpy(&pair, xr[rr] + i * 2, 4);
                    const __m512bh b = (__m512bh) _mm512_set1_epi32(pair);
                    acc0[rr] = _mm512_dpbf16_ps(acc0[rr], w0, b);
                    acc1[rr] = _mm512_dpbf16_ps(acc1[rr], w1, b);
                }
            }
        } else {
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
    }
    UNROLL for (int rr = 0; rr < kRows; rr++) {
        if (rr >= nr) break;
        float * yr = p.y + (r0 + rr) * p.y_stride + t * kCols;
        _mm512_mask_storeu_ps(yr, m0, acc0[rr]);
        _mm512_mask_storeu_ps(yr + 16, m1, acc1[rr]);
    }
}

// Each block's integer sums, from -128 times the weights' sum, times the weights' and the input's scales, added to the
// float32 sums block after block, as the plain kernels add them.
void tile_int8(const Product & p, int64_t r0, int64_t nr, int64_t t, const void * zeros, const float * zero_scales) {
    const Packed & w = *p.w;
    const int64_t cols = std::min<int64_t>(kCols, w.out - t * kCols), ot = tiles(w.out), nb = blocks(w.in);
    const __mmask16 m0 = lanes(cols), m1 = lanes(cols - 16);
    const __m512 b0 = _mm512_maskz_loadu_ps(m0, p.bias + t * kCols), b1 = _mm512_maskz_loadu_ps(m1, p.bias + t * kCols + 16);
    __m512 acc0[kRows8], acc1[kRows8];
    UNROLL for (int rr = 0; rr < kRows8; rr++) {
        acc0[rr] = b0;
        acc1[rr] = b1;
    }
    for (int j = 0; j < p.n_terms; j++) {
        const Term & term = p.terms[j];
        const uint8_t * xr[kRows8];
        const float * xs[kRows8];
        term_rows<kRows8>(term, r0, nr, nb * kBlock, zeros, xr);
        for (int rr = 0; rr < kRows8; rr++) {
            const int64_t r = r0 + rr;
            xs[rr] = rr < nr && r >= term.lo && r < term.hi ? p.x_scales + (r + term.offset) * nb : zero_scales;
        }
        const size_t at = (size_t) ((term.tap * ot + t) * nb);
        const int8_t * wp = static_cast<const int8_t *>(w.values) + at * kBlock * kCols;
        const float * ws = w.scales.data() + at * kCols;
        const int32_t * sums = w.sums.data() + at * kCols;
        for (int64_t b = 0; b < nb; b++) {
            // Each row's integer sums start from the block's correction, which spares a subtraction per row.
            const __m512i s0 = _mm512_loadu_si512(sums + b * kCols), s1 = _mm512_loadu_si512(sums + b * kCols + 16);
            __m512i i0[kRows8], i1[kRows8];
            UNROLL for (int rr = 0; rr < kRows8; rr++) {
                i0[rr] = s0;
                i1[rr] = s1;
            }
            UNROLL for (int64_t g = 0; g < kBlock / 4; g++) {
                const int8_t * wg = wp + (b * kBlock / 4 + g) * kCols * 4;
                const __m512i w0 = _mm512_loadu_si512(wg), w1 = _mm512_loadu_si512(wg + 64);
                UNROLL for (int rr = 0; rr < kRows8; rr++) {
                    int32_t four;
                    std::memcpy(&four, xr[rr] + b * kBlock + g * 4, 4);
                    const __m512i x4 = _mm512_set1_epi32(four);
                    i0[rr] = _mm512_dpbusd_epi32(i0[rr], x4, w0);
                    i1[rr] = _mm512_dpbusd_epi32(i1[rr], x4, w1);
                }
            }
            const __m512 c0 = _mm512_loadu_ps(ws + b * kCols), c1 = _mm512_loadu_ps(ws + b * kCols + 16);
            UNROLL for (int rr = 0; rr < kRows8; rr++) {
                const __m512 scale = _mm512_set1_ps(xs[rr][b]);
                acc0[rr] = _mm512_fmadd_ps(_mm512_cvtepi32_ps(i0[rr]), _mm512_mul_ps(c0, scale), acc0[rr]);
                acc1[rr] = _mm512_fmadd_ps(_mm512_cvtepi32_ps(i1[rr]), _mm512_mul_ps(c1, scale), acc1[rr]);
            }
        }
    }
    UNROLL for (int rr = 0; rr < kRows8; rr++) {
        if (rr >= nr) break;
        float * yr = p.y + (r0 + rr) * p.y_stride + t * kCols;
        _mm512_mask_storeu_ps(yr, m0, acc0[rr]);
        _mm512_mask_storeu_ps(yr + 16, m1, acc1[rr]);
    }
}

void run(const std::vector<Product> & ps) {
    struct Job {
        const Product * p;
        int64_t r_begin, r_end, t_begin, t_end;
    };
    int64_t chunks = 0, bytes = 0, nb = 0;
    for (const Product & p : ps) {
        chunks += (p.rows + kChunk - 1) / kChunk;
        bytes = std::max(bytes, row_bytes(*p.w));
        nb = std::max(nb, blocks(p.w->in));
    }
    // Enough jobs for every thread to take several, when the rows alone are too few.
    const int64_t want = 8 * (int64_t) threads();
    std::vector<Job> jobs;
    for (const Product & p : ps) {
        const int64_t ot = tiles(p.w->out);
        const int64_t groups = std::max<int64_t>(1, std::min<int64_t>(ot, (want + chunks - 1) / std::max<int64_t>(chunks, 1)));
        const int64_t per = (ot + groups - 1) / groups;
        for (int64_t r = 0; r < p.rows; r += kChunk) {
            for (int64_t t = 0; t < ot; t += per) jobs.push_back({&p, r, std::min(p.rows, r + kChunk), t, std::min(ot, t + per)});
        }
    }
    const std::vector<uint8_t> zeros((size_t) bytes, 0);
    const std::vector<float> zero_scales((size_t) nb, 0.0f);
    parallel_for((int64_t) jobs.size(), [&](int64_t j) {
        const Job & job = jobs[(size_t) j];
        const Format f = job.p->w->format;
        const int64_t rows = f == Format::Int8 ? kRows8 : kRows;
        for (int64_t t = job.t_begin; t < job.t_end; t++) {
            for (int64_t r = job.r_begin; r < job.r_end; r += rows) {
                const int64_t nr = std::min(rows, job.r_end - r);
                switch (f) {
                    case Format::F32: tile<Format::F32>(*job.p, r, nr, t, zeros.data()); break;
                    case Format::F16: tile<Format::F16>(*job.p, r, nr, t, zeros.data()); break;
                    case Format::BF16: tile<Format::BF16>(*job.p, r, nr, t, zeros.data()); break;
                    case Format::Int8: tile_int8(*job.p, r, nr, t, zeros.data(), zero_scales.data()); break;
                }
            }
        }
    });
}

}  // namespace

/*
 * The layouts, so that a tile reads its weights in order, the channels past `out` zero:
 *   F32 and F16: [tap][tile][in][32];
 *   BF16: [tap][tile][in / 2][32][2], an input pair per 32-bit lane as vdpbf16ps takes it, `in` made even;
 *   int8: [tap][tile][block][8][32][4], four inputs per lane as vpdpbusd takes them, with a scale and -128 times the
 *   sum of the block's values for each [tap][tile][block][32].
 */
void pack(const Source & w, Format format, Packed & p) {
    p.format = format;
    p.in = w.in;
    p.out = w.out;
    p.k = w.k;
    const int64_t ot = tiles(w.out), in = w.in, nb = blocks(in), in2 = even(in);
    if (format == Format::F32 && w.type != DType::F32) throw std::logic_error("an F32 weight is packed from F32 alone");
    switch (format) {
        case Format::F32: p.store.assign((size_t) (w.k * ot * in * kCols) * 4, 0); break;
        case Format::F16: p.store.assign((size_t) (w.k * ot * in * kCols) * 2, 0); break;
        case Format::BF16: p.store.assign((size_t) (w.k * ot * in2 * kCols) * 2, 0); break;
        case Format::Int8:
            p.store.assign((size_t) (w.k * ot * nb * kBlock * kCols), 0);
            p.scales.assign((size_t) (w.k * ot * nb * kCols), 0.0f);
            p.sums.assign(p.scales.size(), 0);
            break;
    }
    // Each tile of 32 output channels goes into panels of its own, so the tiles are shared out to the threads. Packed
    // on one thread a value at a time, v5-Small-MF's Q8_0 file loaded at int8 in 1.58 s under CPUQuota=150% with 2
    // threads, and in 0.55 s so (development machine, 2026-12-12). From disk, the page cache dropped, both took 4.55 s:
    // reading the file sets the pace, and asking the system to read it ahead gained nothing.
    parallel_for(w.k * ot, [&](int64_t job) {
        const int64_t tap = job / ot, tile = job % ot;
        std::vector<float> row((size_t) in);
        int8_t q[kBlock];
        for (int64_t o = tile * kCols; o < std::min(w.out, (tile + 1) * kCols); o++) {
            if (format == Format::F16 && w.type != DType::F16) {
                // vcvtps2ph rounds to nearest even and overflows to infinity, as f16_bits does.
                source_row(w, tap, o, row.data());
                uint16_t * panel = reinterpret_cast<uint16_t *>(p.store.data()) + (tap * ot + tile) * in * kCols + o % kCols;
                alignas(32) uint16_t h[16];
                int64_t i = 0;
                for (; i + 16 <= in; i += 16) {
                    _mm256_store_si256(reinterpret_cast<__m256i *>(h), _mm512_cvtps_ph(_mm512_loadu_ps(row.data() + i), _MM_FROUND_TO_NEAREST_INT));
                    for (int64_t m = 0; m < 16; m++) panel[(i + m) * kCols] = h[m];
                }
                for (; i < in; i++) panel[i * kCols] = f16_bits(row[(size_t) i]);
            } else if (format == Format::F32 || format == Format::F16) {
                const size_t size = format == Format::F32 ? 4 : 2;
                const size_t at = (size_t) (((tap * ot + tile) * in) * kCols + o % kCols);
                const size_t from = (size_t) ((tap * w.out + o) * in);
                for (int64_t i = 0; i < in; i++) {
                    std::memcpy(&p.store[(at + (size_t) (i * kCols)) * size], static_cast<const uint8_t *>(w.data) + (from + (size_t) i) * size, size);
                }
            } else if (format == Format::BF16) {
                source_row(w, tap, o, row.data());
                uint16_t * panel = reinterpret_cast<uint16_t *>(p.store.data()) + (tap * ot + tile) * in2 * kCols;
                for (int64_t i = 0; i < in; i++) panel[(i / 2 * kCols + o % kCols) * 2 + i % 2] = bf16_bits(row[(size_t) i]);
            } else {
                if (w.type != DType::Q8_0) source_row(w, tap, o, row.data());
                for (int64_t j = 0; j < nb; j++) {
                    float scale;
                    if (w.type == DType::Q8_0) {
                        const Q8Block & b = static_cast<const Q8Block *>(w.data)[(tap * w.out + o) * nb + j];
                        std::copy(b.q, b.q + kBlock, q);
                        scale = f16_to_f32(b.d);
                    } else {
                        scale = quantize_block(row.data() + j * kBlock, std::min(kBlock, in - j * kBlock), q);
                    }
                    const size_t block = (size_t) ((tap * ot + tile) * nb + j);
                    int8_t * panel = reinterpret_cast<int8_t *>(p.store.data()) + block * kBlock * kCols;
                    int32_t sum = 0;
                    for (int64_t i = 0; i < kBlock; i++) sum += q[i];
                    for (int64_t i = 0; i < kBlock; i += 4) std::memcpy(panel + (i / 4 * kCols + o % kCols) * 4, q + i, 4);
                    p.scales[block * kCols + (size_t) (o % kCols)] = scale;
                    p.sums[block * kCols + (size_t) (o % kCols)] = -128 * sum;
                }
            }
        }
    });
    p.values = p.store.data();
}

namespace {

void convolve(const float * x, int64_t t, const Packed & w, const float * bias, int64_t dilation, float * y, const Snake * pre) {
    if (w.k > 8) throw std::logic_error("convolutions wider than 8 taps are not written");
    const Input in(w, x, t, pre);
    Product p{y, w.out, t, &w, bias, in.scales, {}, (int) w.k};
    const int64_t pad = (w.k - 1) * dilation / 2;
    for (int64_t tap = 0; tap < w.k; tap++) {
        const int64_t offset = tap * dilation - pad;
        p.terms[tap] = {in.x, offset, std::max<int64_t>(0, -offset), std::min<int64_t>(t, t - offset), tap};
    }
    run({p});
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
        ps.push_back(p);
    }
    run(ps);
}

bool rounds_input(const Packed & w) { return w.format == Format::BF16 || w.format == Format::Int8; }

}  // namespace

void conv1d(const float * x, int64_t t, const Packed & w, const float * bias, int64_t dilation, float * y) {
    convolve(x, t, w, bias, dilation, y, nullptr);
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

}  // namespace avx512
}  // namespace irodori
