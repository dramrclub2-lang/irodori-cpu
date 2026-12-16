#pragma once

// The codec's transposed convolutions of width 2s and stride s by Toom-Cook's F(3, 2) (Winograd's), which every set
// shares. Before its ends are cut by s / 2 frames, the output's frames f s to f s + s - 1 are U x[f] + L x[f - 1], U
// holding the taps 0 to s - 1 and L the taps s to 2s - 1 as matrices from the input's channels to s frames. Three of
// these rows take four products where they took six:
//
//   m0 = L (x[f - 1] - x[f + 1])              row f     = m1 + m2 + m0
//   m1 = (U + L) / 2 (x[f] + x[f + 1])        row f + 1 = m1 - m2
//   m2 = (U - L) / 2 (x[f] - x[f + 1])        row f + 2 = m1 + m2 + m3
//   m3 = U (x[f + 2] - x[f])
//
// The sums are written as plain loops, which each set's file compiles for its own instructions: adding rounds the same
// in any width, so every set computes the plain kernels' values.

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <vector>

#include "gguf.h"
#include "kernels.h"
#include "parallel.h"

namespace irodori::upsample {

constexpr int kProducts = 4;
constexpr int kOutputs = 3;         // rows of four products
constexpr int64_t kGroup = 64;      // the fours of products a thread takes at once, whose input stays in the L2 cache

/** The four products' weights, [s * out][in] each, of a transposed convolution's taps, w.k = 2s. */
inline std::vector<std::vector<float>> weights(const Source & w) {
    if (w.type != DType::F32 || w.k % 2 != 0) throw std::logic_error("an upsampling's products are made of an even number of F32 taps");
    const size_t n = (size_t) (w.in * w.out * (w.k / 2));
    const float * u = static_cast<const float *>(w.data), * l = u + n;
    std::vector<std::vector<float>> m((size_t) kProducts, std::vector<float>(n));
    for (size_t i = 0; i < n; i++) {
        m[0][i] = l[i];
        m[1][i] = 0.5f * (u[i] + l[i]);
        m[2][i] = 0.5f * (u[i] - l[i]);
        m[3][i] = u[i];
    }
    return m;
}

/** The fours of products of t input frames, whose t + 1 rows are cut by half a row at both ends. */
inline int64_t fours(int64_t t) { return (t + kOutputs) / kOutputs; }

/** The multiply-adds of t input frames, `out` being s times the output's channels. */
inline double macs(int64_t t, int64_t in, int64_t out) { return (double) fours(t) * kProducts * in * out; }

inline void input_sums(const float * __restrict a, const float * __restrict b, const float * __restrict c, const float * __restrict d,
                       int64_t n, float * __restrict m0, float * __restrict m1, float * __restrict m2, float * __restrict m3) {
    for (int64_t i = 0; i < n; i++) {
        m0[i] = a[i] - c[i];
        m1[i] = b[i] + c[i];
        m2[i] = b[i] - c[i];
        m3[i] = d[i] - b[i];
    }
}

inline void output_sums(const float * __restrict m0, const float * __restrict m1, const float * __restrict m2, const float * __restrict m3,
                        int64_t n, float * __restrict y0, float * __restrict y1, float * __restrict y2) {
    for (int64_t i = 0; i < n; i++) {
        const float sum = m1[i] + m2[i];
        y0[i] = sum + m0[i];
        y1[i] = m1[i] - m2[i];
        y2[i] = sum + m3[i];
    }
}

/**
 * y[t * s, C] from x[t, in], or from its snake with `pre`; w the four products packed, w->out = s C, and bias [s C], the
 * channels' s times over. A Set, one for each thread's group, gives
 *   cols()                   the output columns of one of its tiles;
 *   frames(n), sums(n)       room for n floats;
 *   at(m, i)                 where the group's input row i of product m goes as float32, and put(m, i), which rounds it
 *                            where the product does;
 *   snake(x, y, c, pre)      the snake of a frame;
 *   product(m, w, bias, tile, y)  the group's rows of product m over the columns of a tile, y[n, cols()].
 */
template <class Set>
void run(const float * x, int64_t t, const Snake * pre, const Packed * w, const float * bias, float * y, const typename Set::Products & products) {
    const int64_t in = w[0].in, out = w[0].out, cut = out / 2, total = fours(t);
    if (out % 2 != 0) throw std::logic_error("an upsampling's stride is even");
    const std::vector<float> none((size_t) out, 0.0f), zeros((size_t) in, 0.0f);
    parallel_for((total + kGroup - 1) / kGroup, [&](int64_t group) {
        const int64_t first = group * kGroup, n = std::min(kGroup, total - first), cols = Set::cols(products, w[0]);
        Set set(products, w[0], n);
        float * near = set.frames(4 * in);
        const auto frame = [&](int64_t f, float * to) {
            if (f < 0 || f >= t) std::fill(to, to + in, 0.0f);
            else if (pre) set.snake(x + f * in, to, in, *pre);
            else std::memcpy(to, x + f * in, (size_t) in * sizeof(float));
        };
        float * a = near, * b = near + in, * c = near + 2 * in, * d = near + 3 * in;
        frame(first * kOutputs - 1, a);
        for (int64_t i = 0; i < n; i++) {
            const int64_t f = (first + i) * kOutputs;
            frame(f, b);
            frame(f + 1, c);
            frame(f + 2, d);
            input_sums(a, b, c, d, in, set.at(0, i), set.at(1, i), set.at(2, i), set.at(3, i));
            for (int m = 0; m < kProducts; m++) set.put(m, i);
            std::swap(a, d);  // the next four's frame before its first
        }
        float * h = set.sums((kProducts * n + kOutputs) * cols);
        float * edge = h + kProducts * n * cols;
        for (int64_t tile = 0; tile * cols < out; tile++) {
            const int64_t at = tile * cols, width = std::min(cols, out - at);
            for (int m = 0; m < kProducts; m++) set.product(m, w[m], m == 1 ? bias : none.data(), tile, h + m * n * cols);
            for (int64_t i = 0; i < n; i++) {
                const float * m0 = h + i * cols, * m1 = m0 + n * cols, * m2 = m1 + n * cols, * m3 = m2 + n * cols;
                const int64_t f = (first + i) * kOutputs, to = f * out - cut + at;
                if (f > 0 && f + kOutputs <= t) {
                    output_sums(m0, m1, m2, m3, width, y + to, y + to + out, y + to + 2 * out);
                    continue;
                }
                output_sums(m0, m1, m2, m3, width, edge, edge + cols, edge + 2 * cols);
                for (int64_t r = 0; r < kOutputs; r++) {
                    const int64_t from = to + r * out, lo = std::max<int64_t>(0, -from), hi = std::min(width, t * out - from);
                    for (int64_t k = lo; k < hi; k++) y[from + k] = edge[r * cols + k];
                }
            }
        }
    });
}

/** The plain kernels' (plain-upsample.cpp). */
void plain(const float * x, int64_t t, const Snake * pre, const Packed * w, const float * bias, float * y);

}  // namespace irodori::upsample
