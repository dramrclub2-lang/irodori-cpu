// The matrix products of the sme set (Apple M4 and later) as outer products in streaming mode: the four 32-bit tiles of
// ZA hold 32 output rows by 32 channels, to which each step adds the product of a column of 32 packed rows' inputs and
// a panel's 32 channels, one float32, two BF16 or four int8 inputs deep. The vectors are of 512 bits (sme_fit()).

#include <arm_sme.h>

#include "neon-block.h"

namespace irodori::neon {

void run_sme_f32(const Block & b);
void run_sme_f16(const Block & b);
void run_sme_bf16(const Block & b);
void run_sme_int8(const Block & b);
void run_sme_q8(const Block & b);
void pack_sme_f32(const void * const * x, int64_t rows, int64_t in, void * out);
void pack_sme_bf16(const void * const * x, int64_t rows, int64_t in, void * out);
void pack_sme_int8(const void * const * x, int64_t rows, int64_t in, void * out);

namespace {

constexpr int64_t kLanes = 16, kRows = 32, kCols = 32;
enum class Weight { F32, F16, BF16 };

/** Tile i's rows begin at 16 (i / 2) and its channels at 16 (i % 2). */
template <Weight W> void sums(const uint8_t * x, const uint8_t * w, int64_t steps) __arm_streaming __arm_inout("za") {
    const svbool_t all = svptrue_b32();
    const svcount_t both = svptrue_c32();
    for (int64_t i = 0; i < steps; i++, x += 128, w += W == Weight::F16 ? 64 : 128) {
        const svfloat32x2_t xv = svld1_f32_x2(both, reinterpret_cast<const float *>(x));
        svfloat32_t w0, w1;
        if constexpr (W == Weight::F16) {
            const uint16_t * h = reinterpret_cast<const uint16_t *>(w);
            w0 = svcvt_f32_f16_x(all, svreinterpret_f16_u32(svld1uh_u32(all, h)));
            w1 = svcvt_f32_f16_x(all, svreinterpret_f16_u32(svld1uh_vnum_u32(all, h, 1)));
        } else {
            const svfloat32x2_t wv = svld1_f32_x2(both, reinterpret_cast<const float *>(w));
            w0 = svget2_f32(wv, 0);
            w1 = svget2_f32(wv, 1);
        }
        const svfloat32_t x0 = svget2_f32(xv, 0), x1 = svget2_f32(xv, 1);
        if constexpr (W == Weight::BF16) {
            const svbool_t halves = svptrue_b16();
            svmopa_za32_bf16_m(0, halves, halves, svreinterpret_bf16_f32(x0), svreinterpret_bf16_f32(w0));
            svmopa_za32_bf16_m(1, halves, halves, svreinterpret_bf16_f32(x0), svreinterpret_bf16_f32(w1));
            svmopa_za32_bf16_m(2, halves, halves, svreinterpret_bf16_f32(x1), svreinterpret_bf16_f32(w0));
            svmopa_za32_bf16_m(3, halves, halves, svreinterpret_bf16_f32(x1), svreinterpret_bf16_f32(w1));
        } else {
            svmopa_za32_f32_m(0, all, all, x0, w0);
            svmopa_za32_f32_m(1, all, all, x0, w1);
            svmopa_za32_f32_m(2, all, all, x1, w0);
            svmopa_za32_f32_m(3, all, all, x1, w1);
        }
    }
}

/** The float sums of a tile of rows from r0 and panel t to y. */
inline void store_sums(const Block & b, int64_t r0, int64_t t, svbool_t c0, svbool_t c1) __arm_streaming __arm_in("za") {
    const int64_t n = b.rows - r0 < kRows ? b.rows - r0 : kRows;
    float * y = b.y + r0 * b.y_stride + t * kCols;
    for (int64_t r = 0; r < n && r < kLanes; r++) {
        svst1_hor_za32(0, (uint32_t) r, c0, y + r * b.y_stride);
        svst1_hor_za32(1, (uint32_t) r, c1, y + r * b.y_stride + kLanes);
    }
    for (int64_t r = kLanes; r < n; r++) {
        svst1_hor_za32(2, (uint32_t) (r - kLanes), c0, y + r * b.y_stride);
        svst1_hor_za32(3, (uint32_t) (r - kLanes), c1, y + r * b.y_stride + kLanes);
    }
}

template <Weight W> __arm_new("za") __arm_locally_streaming void run(const Block & b) {
    const int64_t group = W == Weight::BF16 ? 2 : 1, steps = (b.in + group - 1) / group;
    const int64_t panel = steps * kCols * (W == Weight::F16 ? 2 : 4), tile = steps * kRows * 4;
    const svbool_t all = svptrue_b32();
    const svfloat32_t one = svdup_n_f32(1.0f);
    for (int64_t t = 0; t * kCols < b.cols; t++) {
        const int64_t cols = b.cols - t * kCols;
        const svbool_t c0 = svwhilelt_b32_s64(0, cols), c1 = svwhilelt_b32_s64(kLanes, cols);
        const svfloat32_t b0 = svld1_f32(all, b.bias + t * kCols), b1 = svld1_f32(all, b.bias + t * kCols + kLanes);
        for (int64_t r0 = 0; r0 < b.rows; r0 += kRows) {
            svzero_za();
            // The bias as one more input, whose value is 1 in every row.
            svmopa_za32_f32_m(0, all, all, one, b0);
            svmopa_za32_f32_m(1, all, all, one, b1);
            svmopa_za32_f32_m(2, all, all, one, b0);
            svmopa_za32_f32_m(3, all, all, one, b1);
            for (int j = 0; j < b.terms; j++) {
                sums<W>(static_cast<const uint8_t *>(b.packed[j]) + r0 / kRows * tile, static_cast<const uint8_t *>(b.w[j]) + t * panel, steps);
            }
            store_sums(b, r0, t, c0, c1);
        }
    }
}

/** y = base + sum * scale for a row's 16 channels. */
inline __attribute__((always_inline)) void add_row(svfloat32_t sum, const float * base, svfloat32_t scale, svbool_t cols, float * y) __arm_streaming __arm_preserves("za") {
    svst1_f32(cols, y, svmla_f32_x(svptrue_b32(), svld1_f32(cols, base), sum, scale));
}

/**
 * Rows of tile Z from `slice`, four at once or the n that are left, times the channels' and the rows' scales, to y. What
 * is called here shares ZA: a call that did not (a lambda's too) would save and restore it, at about 1 us each.
 */
template <int Z> inline __attribute__((always_inline)) void add_sums(int64_t slice, int64_t n, const float * base, int64_t base_stride, const float * x_scales,
                                                                     svfloat32_t ws, svbool_t cols, float * y, int64_t y_stride) __arm_streaming __arm_in("za") {
    const svbool_t all = svptrue_b32();
    const svfloat32x4_t v = svcvt_f32_s32_x4(svread_hor_za32_s32_vg4(Z, (uint32_t) slice));
    add_row(svget4_f32(v, 0), base, svmul_n_f32_x(all, ws, x_scales[0]), cols, y);
    if (n > 1) add_row(svget4_f32(v, 1), base + base_stride, svmul_n_f32_x(all, ws, x_scales[1]), cols, y + y_stride);
    if (n > 2) add_row(svget4_f32(v, 2), base + 2 * base_stride, svmul_n_f32_x(all, ws, x_scales[2]), cols, y + 2 * y_stride);
    if (n > 3) add_row(svget4_f32(v, 3), base + 3 * base_stride, svmul_n_f32_x(all, ws, x_scales[3]), cols, y + 3 * y_stride);
}

/** rows[r]'s unit u of 4 bytes to out[tile][u][r], the rows past `rows` zeros. */
__arm_new("za") __arm_locally_streaming void pack_units(const void * const * x, int64_t rows, int64_t units, uint8_t * out) {
    const svbool_t all = svptrue_b32();
    for (int64_t r0 = 0; r0 < rows; r0 += kRows, out += units * kRows * 4) {
        for (int64_t u0 = 0; u0 < units; u0 += 2 * kLanes) {
            const svbool_t p0 = svwhilelt_b32_s64(u0, units), p1 = svwhilelt_b32_s64(u0 + kLanes, units);
            // A load into ZA zeroes what its predicate leaves out.
            for (int64_t r = 0; r < kLanes; r++) {
                const bool lo = r0 + r < rows, hi = r0 + kLanes + r < rows;
                const uint32_t * a = static_cast<const uint32_t *>(x[lo ? r0 + r : 0]) + u0;
                const uint32_t * c = static_cast<const uint32_t *>(x[hi ? r0 + kLanes + r : 0]) + u0;
                svld1_hor_za32(0, (uint32_t) r, lo ? p0 : svpfalse_b(), a);
                svld1_hor_za32(1, (uint32_t) r, lo ? p1 : svpfalse_b(), a + kLanes);
                svld1_hor_za32(2, (uint32_t) r, hi ? p0 : svpfalse_b(), c);
                svld1_hor_za32(3, (uint32_t) r, hi ? p1 : svpfalse_b(), c + kLanes);
            }
            uint32_t * to = reinterpret_cast<uint32_t *>(out) + u0 * kRows;
            const int64_t n = units - u0;
            for (int64_t u = 0; u < kLanes && u < n; u++) {
                svst1_ver_za32(0, (uint32_t) u, all, to + u * kRows);
                svst1_ver_za32(2, (uint32_t) u, all, to + u * kRows + kLanes);
            }
            for (int64_t u = 0; u < kLanes && u + kLanes < n; u++) {
                svst1_ver_za32(1, (uint32_t) u, all, to + (kLanes + u) * kRows);
                svst1_ver_za32(3, (uint32_t) u, all, to + (kLanes + u) * kRows + kLanes);
            }
        }
    }
}

}  // namespace

void run_sme_f32(const Block & b) { run<Weight::F32>(b); }
void run_sme_f16(const Block & b) { run<Weight::F16>(b); }
void run_sme_bf16(const Block & b) { run<Weight::BF16>(b); }

// The sums are converted and scaled here, though it takes the unit that a cluster's cores share: storing them for the
// cores to convert kept four threads' smopa at its peak in a loop of tiles alone, but a decoder pass then took 403 ms
// where it takes 387, the sums having to come back through the L2 cache (Apple M5, 4 threads, 2026-12-16).
__arm_new("za") __arm_locally_streaming void run_sme_int8(const Block & b) {
    const int64_t steps = (b.in + 3) / 4;
    const svbool_t bytes = svptrue_b8();
    const svcount_t both = svptrue_c8();
    for (int64_t t = 0; t * kCols < b.cols; t++) {
        const int64_t cols = b.cols - t * kCols;
        const svbool_t c0 = svwhilelt_b32_s64(0, cols), c1 = svwhilelt_b32_s64(kLanes, cols);
        for (int j = 0; j < b.terms; j++) {
            const svfloat32_t ws0 = svld1_f32(svptrue_b32(), b.w_scales[j] + t * kCols);
            const svfloat32_t ws1 = svld1_f32(svptrue_b32(), b.w_scales[j] + t * kCols + kLanes);
            for (int64_t r0 = 0; r0 < b.rows; r0 += kRows) {
                svzero_za();
                const int8_t * x = static_cast<const int8_t *>(b.packed[j]) + r0 / kRows * steps * 128;
                const int8_t * w = static_cast<const int8_t *>(b.w[j]) + t * steps * 128;
                for (int64_t i = 0; i < steps; i++, x += 128, w += 128) {
                    const svint8x2_t xv = svld1_s8_x2(both, x), wv = svld1_s8_x2(both, w);
                    svmopa_za32_s8_m(0, bytes, bytes, svget2_s8(xv, 0), svget2_s8(wv, 0));
                    svmopa_za32_s8_m(1, bytes, bytes, svget2_s8(xv, 0), svget2_s8(wv, 1));
                    svmopa_za32_s8_m(2, bytes, bytes, svget2_s8(xv, 1), svget2_s8(wv, 0));
                    svmopa_za32_s8_m(3, bytes, bytes, svget2_s8(xv, 1), svget2_s8(wv, 1));
                }
                const int64_t n = b.rows - r0 < kRows ? b.rows - r0 : kRows;
                for (int64_t r = 0; r < n; r += 4) {
                    float * y = b.y + (r0 + r) * b.y_stride + t * kCols;
                    const float * base = j == 0 ? b.bias + t * kCols : y;
                    const int64_t stride = j == 0 ? 0 : b.y_stride;
                    const float * xs = b.x_scales[j] + r0 + r;
                    if (r < kLanes) {
                        add_sums<0>(r, n - r, base, stride, xs, ws0, c0, y, b.y_stride);
                        add_sums<1>(r, n - r, base + kLanes, stride, xs, ws1, c1, y + kLanes, b.y_stride);
                    } else {
                        add_sums<2>(r - kLanes, n - r, base, stride, xs, ws0, c0, y, b.y_stride);
                        add_sums<3>(r - kLanes, n - r, base + kLanes, stride, xs, ws1, c1, y + kLanes, b.y_stride);
                    }
                }
            }
        }
    }
}

// Q8_0's panels hold 16 channels, so a tile takes two, the second again for an odd one's sums, which are not stored.
__arm_new("za") __arm_locally_streaming void run_sme_q8(const Block & b) {
    const svbool_t all = svptrue_b32();
    const svcount_t both = svptrue_c32();
    const svfloat32_t one = svdup_n_f32(1.0f);
    const int64_t blocks = b.in / 32;
    for (int64_t t = 0; t * kCols < b.cols; t++) {
        const int64_t cols = b.cols - t * kCols;
        const svbool_t c0 = svwhilelt_b32_s64(0, cols), c1 = svwhilelt_b32_s64(kLanes, cols);
        const svfloat32_t b0 = svld1_f32(all, b.bias + t * kCols), b1 = svld1_f32(c1, b.bias + t * kCols + kLanes);
        for (int64_t r0 = 0; r0 < b.rows; r0 += kRows) {
            svzero_za();
            svmopa_za32_f32_m(0, all, all, one, b0);
            svmopa_za32_f32_m(1, all, all, one, b1);
            svmopa_za32_f32_m(2, all, all, one, b0);
            svmopa_za32_f32_m(3, all, all, one, b1);
            for (int j = 0; j < b.terms; j++) {
                const float * x = static_cast<const float *>(b.packed[j]) + r0 * b.in;
                const Q8Panel * p0 = static_cast<const Q8Panel *>(b.w[j]) + 2 * t * blocks, * p1 = cols > kLanes ? p0 + blocks : p0;
                for (int64_t k = 0; k < blocks; k++, p0++, p1++) {
                    const svfloat32_t d0 = svcvt_f32_f16_x(all, svreinterpret_f16_u32(svld1uh_u32(all, p0->d)));
                    const svfloat32_t d1 = svcvt_f32_f16_x(all, svreinterpret_f16_u32(svld1uh_u32(all, p1->d)));
                    for (int64_t i = 0; i < 32; i++, x += kRows) {
                        const svfloat32x2_t xv = svld1_f32_x2(both, x);
                        const svfloat32_t w0 = svmul_f32_x(all, d0, svcvt_f32_s32_x(all, svld1sb_s32(all, p0->q[i])));
                        const svfloat32_t w1 = svmul_f32_x(all, d1, svcvt_f32_s32_x(all, svld1sb_s32(all, p1->q[i])));
                        svmopa_za32_f32_m(0, all, all, svget2_f32(xv, 0), w0);
                        svmopa_za32_f32_m(1, all, all, svget2_f32(xv, 0), w1);
                        svmopa_za32_f32_m(2, all, all, svget2_f32(xv, 1), w0);
                        svmopa_za32_f32_m(3, all, all, svget2_f32(xv, 1), w1);
                    }
                }
            }
            store_sums(b, r0, t, c0, c1);
        }
    }
}

void pack_sme_f32(const void * const * x, int64_t rows, int64_t in, void * out) { pack_units(x, rows, in, static_cast<uint8_t *>(out)); }
void pack_sme_bf16(const void * const * x, int64_t rows, int64_t in, void * out) { pack_units(x, rows, (in + 1) / 2, static_cast<uint8_t *>(out)); }
void pack_sme_int8(const void * const * x, int64_t rows, int64_t in, void * out) { pack_units(x, rows, (in + 3) / 4, static_cast<uint8_t *>(out)); }

}  // namespace irodori::neon
