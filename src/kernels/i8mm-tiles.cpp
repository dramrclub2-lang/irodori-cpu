// The int8 and BF16 tiles of the i8mm set (Neoverse V1, N2 and V2, Apple M2 and later), 6 output rows by 16 channels:
// smmla and bfmmla take two rows and two channels at once, 8 int8 or 4 BF16 inputs deep; bfmlalb and bfmlalt sum one
// BF16 input of four channels each.

#include <arm_neon.h>

#include "neon-block.h"

#if defined(__clang__)
#define UNROLL _Pragma("unroll")
#else
#define UNROLL _Pragma("GCC unroll 16")
#endif

namespace irodori::neon {

void run_i8mm_int8(const Block & b);
void run_bfmmla(const Block & b);
void run_bfmlal(const Block & b);

namespace {

constexpr int64_t kRows = 6, kCols = 16;

/** Where a tile's row begins from: the bias for the first term, then y; `part` when fewer than 16 channels are there. */
inline const float * base_of(const float * bias, const float * y, bool first, int64_t cols, float * part) {
    if (first) return bias;
    if (cols == kCols) return y;
    for (int64_t c = 0; c < kCols; c++) part[c] = c < cols ? y[c] : 0.0f;
    return part;
}

inline void store_cols(float * y, const float32x4_t * v, int64_t cols) {
    if (cols == kCols) {
        UNROLL for (int c = 0; c < 4; c++) vst1q_f32(y + 4 * c, v[c]);
        return;
    }
    float part[kCols];
    UNROLL for (int c = 0; c < 4; c++) vst1q_f32(part + 4 * c, v[c]);
    for (int64_t c = 0; c < cols; c++) y[c] = part[c];
}

/** Two rows' next 8 bytes; a row without a partner stands in for it. */
inline uint8x16_t two_rows(const uint8_t * a, const uint8_t * b) { return vcombine_u8(vld1_u8(a), vld1_u8(b)); }

template <int R> void tile_int8(const Block & b, int j, int64_t r0, int64_t t) {
    constexpr int P = (R + 1) / 2;
    const int64_t cols = b.cols - t * kCols < kCols ? b.cols - t * kCols : kCols, in = (b.in + 7) / 8 * 8;
    const int8_t * w = static_cast<const int8_t *>(b.w[j]) + t * in * kCols;
    const uint8_t * x[2 * P];
    UNROLL for (int r = 0; r < 2 * P; r++) x[r] = static_cast<const uint8_t *>(b.x[j][r0 + (r < R ? r : R - 1)]);
    // A row and channel pair's four sums.
    int32x4_t acc[P][8];
    UNROLL for (int p = 0; p < P; p++) {
        UNROLL for (int c = 0; c < 8; c++) acc[p][c] = vdupq_n_s32(0);
    }
    int64_t i = 0;
    for (; i + 16 <= in; i += 16) {
        int8x16_t lo[P], hi[P];
        UNROLL for (int p = 0; p < P; p++) {
            const uint64x2_t a = vreinterpretq_u64_u8(vld1q_u8(x[2 * p] + i)), c = vreinterpretq_u64_u8(vld1q_u8(x[2 * p + 1] + i));
            lo[p] = vreinterpretq_s8_u64(vzip1q_u64(a, c));
            hi[p] = vreinterpretq_s8_u64(vzip2q_u64(a, c));
        }
        UNROLL for (int c = 0; c < 8; c++) {
            const int8x16_t wv = vld1q_s8(w + i * kCols + 16 * c);
            UNROLL for (int p = 0; p < P; p++) acc[p][c] = vmmlaq_s32(acc[p][c], lo[p], wv);
        }
        UNROLL for (int c = 0; c < 8; c++) {
            const int8x16_t wv = vld1q_s8(w + (i + 8) * kCols + 16 * c);
            UNROLL for (int p = 0; p < P; p++) acc[p][c] = vmmlaq_s32(acc[p][c], hi[p], wv);
        }
    }
    if (i < in) {
        int8x16_t pair[P];
        UNROLL for (int p = 0; p < P; p++) pair[p] = vreinterpretq_s8_u8(two_rows(x[2 * p] + i, x[2 * p + 1] + i));
        UNROLL for (int c = 0; c < 8; c++) {
            const int8x16_t wv = vld1q_s8(w + i * kCols + 16 * c);
            UNROLL for (int p = 0; p < P; p++) acc[p][c] = vmmlaq_s32(acc[p][c], pair[p], wv);
        }
    }
    UNROLL for (int r = 0; r < R; r++) {
        float * y = b.y + (r0 + r) * b.y_stride + t * kCols;
        float part[kCols];
        const float * base = base_of(b.bias + t * kCols, y, j == 0, cols, part);
        float32x4_t v[4];
        UNROLL for (int c = 0; c < 4; c++) {
            const int64x2_t lo = vreinterpretq_s64_s32(acc[r / 2][2 * c]), hi = vreinterpretq_s64_s32(acc[r / 2][2 * c + 1]);
            const int32x4_t sum = vreinterpretq_s32_s64(r % 2 == 0 ? vzip1q_s64(lo, hi) : vzip2q_s64(lo, hi));
            const float32x4_t scale = vmulq_n_f32(vld1q_f32(b.w_scales[j] + t * kCols + 4 * c), b.x_scales[j][r0 + r]);
            v[c] = vfmaq_f32(vld1q_f32(base + 4 * c), vcvtq_f32_s32(sum), scale);
        }
        store_cols(y, v, cols);
    }
}

template <int R> void tile_bfmmla(const Block & b, int64_t r0, int64_t t) {
    constexpr int P = (R + 1) / 2;
    const int64_t cols = b.cols - t * kCols < kCols ? b.cols - t * kCols : kCols, in = (b.in + 3) / 4 * 4;
    float32x4_t acc[P][8];
    UNROLL for (int c = 0; c < 4; c++) {
        const float64x2_t bias = vreinterpretq_f64_f32(vld1q_f32(b.bias + t * kCols + 4 * c));
        UNROLL for (int p = 0; p < P; p++) {
            acc[p][2 * c] = vreinterpretq_f32_f64(vzip1q_f64(bias, bias));
            acc[p][2 * c + 1] = vreinterpretq_f32_f64(vzip2q_f64(bias, bias));
        }
    }
    for (int j = 0; j < b.terms; j++) {
        const uint8_t * w = static_cast<const uint8_t *>(b.w[j]) + t * in * kCols * 2;
        const uint8_t * x[2 * P];
        UNROLL for (int r = 0; r < 2 * P; r++) x[r] = static_cast<const uint8_t *>(b.x[j][r0 + (r < R ? r : R - 1)]);
        for (int64_t i = 0; i < in; i += 4) {
            bfloat16x8_t pair[P];
            UNROLL for (int p = 0; p < P; p++) pair[p] = vreinterpretq_bf16_u8(two_rows(x[2 * p] + 2 * i, x[2 * p + 1] + 2 * i));
            UNROLL for (int c = 0; c < 8; c++) {
                const bfloat16x8_t wv = vreinterpretq_bf16_u8(vld1q_u8(w + i * kCols * 2 + 16 * c));
                UNROLL for (int p = 0; p < P; p++) acc[p][c] = vbfmmlaq_f32(acc[p][c], pair[p], wv);
            }
        }
    }
    UNROLL for (int r = 0; r < R; r++) {
        float32x4_t v[4];
        UNROLL for (int c = 0; c < 4; c++) {
            const float64x2_t lo = vreinterpretq_f64_f32(acc[r / 2][2 * c]), hi = vreinterpretq_f64_f32(acc[r / 2][2 * c + 1]);
            v[c] = vreinterpretq_f32_f64(r % 2 == 0 ? vzip1q_f64(lo, hi) : vzip2q_f64(lo, hi));
        }
        store_cols(b.y + (r0 + r) * b.y_stride + t * kCols, v, cols);
    }
}

// Pairs of inputs, the first of each summed by bfmlalb and the second by bfmlalt, one after the other as fmla would.
// Taken by element, as the other tiles take them, the rows must lie in v0 to v15; clang 21 then kept sums on the stack and
// the tile ran at 104 GFLOPS on one core of an Apple M5 where this one ran at 120 (2026-12-16).
template <int R> void tile_bfmlal(const Block & b, int64_t r0, int64_t t) {
    const int64_t cols = b.cols - t * kCols < kCols ? b.cols - t * kCols : kCols, in = (b.in + 1) / 2 * 2;
    float32x4_t acc[R][4];
    UNROLL for (int r = 0; r < R; r++) {
        UNROLL for (int c = 0; c < 4; c++) acc[r][c] = vld1q_f32(b.bias + t * kCols + 4 * c);
    }
    for (int j = 0; j < b.terms; j++) {
        const uint8_t * w = static_cast<const uint8_t *>(b.w[j]) + t * in * kCols * 2;
        const uint8_t * x[R];
        UNROLL for (int r = 0; r < R; r++) x[r] = static_cast<const uint8_t *>(b.x[j][r0 + r]);
        for (int64_t i = 0; i < in; i += 2) {
            bfloat16x8_t wv[4];
            UNROLL for (int c = 0; c < 4; c++) wv[c] = vreinterpretq_bf16_u8(vld1q_u8(w + i * kCols * 2 + 16 * c));
            UNROLL for (int r = 0; r < R; r++) {
                const bfloat16x8_t v = vreinterpretq_bf16_u32(vld1q_dup_u32(reinterpret_cast<const uint32_t *>(x[r] + 2 * i)));
                UNROLL for (int c = 0; c < 4; c++) acc[r][c] = vbfmlaltq_f32(vbfmlalbq_f32(acc[r][c], wv[c], v), wv[c], v);
            }
        }
    }
    UNROLL for (int r = 0; r < R; r++) store_cols(b.y + (r0 + r) * b.y_stride + t * kCols, acc[r], cols);
}

}  // namespace

void run_i8mm_int8(const Block & b) {
    // A tap's panel stays in the cache over the block's rows.
    for (int64_t t = 0; t * kCols < b.cols; t++) {
        for (int j = 0; j < b.terms; j++) {
            int64_t r = 0;
            for (; r + kRows <= b.rows; r += kRows) tile_int8<kRows>(b, j, r, t);
            switch (b.rows - r) {
                case 1: tile_int8<1>(b, j, r, t); break;
                case 2: tile_int8<2>(b, j, r, t); break;
                case 3: tile_int8<3>(b, j, r, t); break;
                case 4: tile_int8<4>(b, j, r, t); break;
                case 5: tile_int8<5>(b, j, r, t); break;
                default: break;
            }
        }
    }
}

void run_bfmmla(const Block & b) {
    for (int64_t t = 0; t * kCols < b.cols; t++) {
        int64_t r = 0;
        for (; r + kRows <= b.rows; r += kRows) tile_bfmmla<kRows>(b, r, t);
        switch (b.rows - r) {
            case 1: tile_bfmmla<1>(b, r, t); break;
            case 2: tile_bfmmla<2>(b, r, t); break;
            case 3: tile_bfmmla<3>(b, r, t); break;
            case 4: tile_bfmmla<4>(b, r, t); break;
            case 5: tile_bfmmla<5>(b, r, t); break;
            default: break;
        }
    }
}

void run_bfmlal(const Block & b) {
    for (int64_t t = 0; t * kCols < b.cols; t++) {
        int64_t r = 0;
        for (; r + kRows <= b.rows; r += kRows) tile_bfmlal<kRows>(b, r, t);
        switch (b.rows - r) {
            case 1: tile_bfmlal<1>(b, r, t); break;
            case 2: tile_bfmlal<2>(b, r, t); break;
            case 3: tile_bfmlal<3>(b, r, t); break;
            case 4: tile_bfmlal<4>(b, r, t); break;
            case 5: tile_bfmlal<5>(b, r, t); break;
            default: break;
        }
    }
}

}  // namespace irodori::neon
