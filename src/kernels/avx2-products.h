#pragma once

// What the AVX2 products share with the codec's kernels (avx2-codec.cpp, avx2-spectral.cpp) and the int8 tiles
// (avx2-int8.h): a product's terms, its input rounded for the weight's format, the thread's scratch and the runs of
// tiles.

#include <immintrin.h>

#include <algorithm>
#include <cstring>
#include <vector>

#include "avx2.h"
#include "parallel.h"

#if defined(__clang__)
#define AVX2_UNROLL _Pragma("unroll")
#else
#define AVX2_UNROLL _Pragma("GCC unroll 16")
#endif

namespace irodori::avx2 {

// A float32 tile is 6 rows by 16 output channels: 12 accumulators, two weight vectors and a broadcast input of the 16
// registers. Rows are taken in chunks of 96, whose sums stay in L1d.
constexpr int64_t kRows = 6;
constexpr int64_t kChunk = 96;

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
    const float * x_scales;  // int8: each input row's scale
    Term terms[8];
    int n_terms;
    int64_t y_from = 0;  // the row y begins at
};

/** Storage kept for the thread and grown as needed, left uninitialized. */
template <typename T> class Scratch {
public:
    T * get(int64_t n) {
        if (n > size_) {
            data_ = allocate_pages<T>((size_t) n);
            size_ = n;
        }
        return data_.get();
    }

private:
    Pages<T> data_;
    int64_t size_ = 0;
};

// The rounded inputs, one product's at a time on each thread; two sets, so that the codec's residual units can round
// the next unit's input while they read their own.
extern thread_local Scratch<float> t_f32[2];
extern thread_local Scratch<uint8_t> t_q8[2];
extern thread_local Scratch<float> t_scales[2];
extern thread_local Scratch<float> t_pre_row;

inline bool rounds_input(const Packed & w) { return w.format == Format::BF16 || w.format == Format::Int8; }

/**
 * The input of a product in the weight's format: float32 as given, or each row by round_row(). With `pre`, of the
 * snake of x, taken a row at a time as it is rounded; with `mod`, of x's RMSNorm and modulation.
 */
struct Input {
    float * f32 = nullptr;
    uint8_t * q = nullptr;
    float * scales = nullptr;
    const void * x = nullptr;
    int64_t row = 0;  // values a row: floats for BF16, bytes for int8

    /** Room for t rows of a rounding product's input in the thread's scratch `set`, each filled by round(). */
    Input(const Packed & w, int64_t t, int set) {
        if (w.format == Format::BF16) {
            row = even(w.in);
            f32 = t_f32[set].get(t * row);
            x = f32;
        } else {
            row = blocks(w.in) * kBlock;
            q = t_q8[set].get(t * row);
            scales = t_scales[set].get(t);
            x = q;
        }
    }

    Input(const Packed & w, const float * x_in, int64_t t, const Snake * pre = nullptr, const RmsModulate * mod = nullptr)
        : x(x_in) {
        if (!rounds_input(w)) return;
        *this = Input(w, t, 0);
        const int64_t in = w.in;
        // Rows in chunks of up to 96, at least four for each thread, so that a DiT of 54 to 240 frames keeps every
        // thread busy.
        const int64_t chunk = std::max<int64_t>(1, std::min<int64_t>(kChunk, (t + 4 * threads() - 1) / (4 * threads())));
        parallel_for((t + chunk - 1) / chunk, [&](int64_t c) {
            float * tmp = ((pre || mod) && w.format == Format::Int8) ? t_pre_row.get(in) : nullptr;
            for (int64_t r = c * chunk; r < std::min(t, (c + 1) * chunk); r++) {
                if (mod) {
                    round_modulated_row(w, x_in + r * in, *mod, tmp, at_f32(r), at_q(r), at_scale(r));
                } else if (pre) {
                    snake_round_row(w, x_in + r * in, *pre, tmp, at_f32(r), at_q(r), at_scale(r));
                } else {
                    round(w, r, x_in + r * in);
                }
            }
        });
    }

    float * at_f32(int64_t r) const { return f32 ? f32 + r * row : nullptr; }
    uint8_t * at_q(int64_t r) const { return q ? q + r * row : nullptr; }
    float * at_scale(int64_t r) const { return scales ? scales + r : nullptr; }

    /** Row r from the values xr. */
    void round(const Packed & w, int64_t r, const float * xr) const { round_row(w, xr, at_f32(r), at_q(r), at_scale(r)); }
};

inline int64_t row_bytes(const Packed & w) {
    switch (w.format) {
        case Format::F32:
        case Format::F16:
        case Format::Q8_0: return w.in * 4;  // its input is float32
        case Format::BF16: return even(w.in) * 4;
        case Format::Int8: return blocks(w.in) * kBlock;
    }
    return 0;
}

/** A tile's input rows of a term: rows of the input, or `zeros` where a row falls outside it. */
template <int64_t R>
void term_rows(const Term & term, int64_t r0, int64_t nr, int64_t bytes, const void * zeros, const uint8_t * xr[R],
               const float * scales = nullptr, const float * zero_scale = nullptr, const float ** xs = nullptr) {
    for (int64_t rr = 0; rr < R; rr++) {
        const int64_t r = r0 + rr;
        const bool valid = rr < nr && r >= term.lo && r < term.hi;
        xr[rr] = valid ? static_cast<const uint8_t *>(term.x) + (r + term.offset) * bytes : static_cast<const uint8_t *>(zeros);
        if (xs) xs[rr] = valid ? scales + (r + term.offset) : zero_scale;
    }
}

/** The tiles of p's output columns t_begin to t_end over rows r_begin to r_end. */
void run_rows(const Product & p, int64_t r_begin, int64_t r_end, int64_t t_begin, int64_t t_end, const void * zeros,
              const float * zero_scale);

/** A product with a single output channel, codec.dec.conv_out's (avx2-codec.cpp). */
void run_rows_out1(const Product & p, int64_t r_begin, int64_t r_end, const void * zeros, const float * zero_scale);

/** conv_out's int8 product on vpmaddubsw (avx2-products.cpp). */
void run_out1_int8_sign(const Product & p, int64_t r_begin, int64_t r_end, const void * zeros, const float * zero_scale);

/** The int8 tiles and conv_out of a weight packed by the AVX-VNNI set, on vpdpbusd (avx-vnni.cpp). */
void run_int8_tile_vnni(const Product & p, int64_t r_begin, int64_t r_end, int64_t t, const void * zeros, const float * zero_scale);
void run_out1_int8_vnni(const Product & p, int64_t r_begin, int64_t r_end, const void * zeros, const float * zero_scale);

/** The products, shared out to the threads by rows and output tiles. */
void run(const std::vector<Product> & ps);

/**
 * A residual unit whose conv1 runs through the DFT (avx2-spectral.cpp), in place: each group of blocks of a phase
 * reads its input frames as their snakes and writes its sums, so a group's neighbours read the frames beyond it from
 * copies taken before any is written.
 */
void spectral_unit(float * x, int64_t t, const ResidualUnit & u);

/** conv1d's product: output row r of tap j reads input row r + j d - (k - 1) d / 2, zero beyond the input. */
Product convolution(const Input & in, int64_t t, const Packed & w, const float * bias, int64_t dilation, float * y);

}  // namespace irodori::avx2
