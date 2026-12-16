// Packing a weight once for a set's tiles, in the layouts they read:
//   F32, F16, BF16 and int8: [tap][panel][ceil(in / group)][cols][group], the channels past `out` and the inputs past
//     `in` zero, int8 with a scale for each [tap][panel][cols];
//   Q8_0: [panel][in / 32] of Q8Panel, k = 1 alone;
//   a single output channel: [tap][in], `in` padded with zeros as the rows of a product's input are.

#include <cstring>
#include <stdexcept>

#include "neon-products.h"

namespace irodori::neon {

namespace {

/** One row of the file's weight in float32. */
void source_row(const Source & w, int64_t tap, int64_t o, float * row) {
    const int64_t at = (tap * w.out + o) * w.in;
    if (w.type == DType::F32) {
        std::memcpy(row, static_cast<const float *>(w.data) + at, (size_t) w.in * sizeof(float));
        return;
    }
    if (w.type == DType::F16) {
        const uint16_t * h = static_cast<const uint16_t *>(w.data) + at;
        int64_t i = 0;
        for (; i + 4 <= w.in; i += 4) vst1q_f32(row + i, vcvt_f32_f16(vreinterpret_f16_u16(vld1_u16(h + i))));
        for (; i < w.in; i++) row[i] = f16_to_f32(h[i]);
        return;
    }
    // A Q8_0 row is whole blocks.
    const Q8Block * b = static_cast<const Q8Block *>(w.data) + at / kQ8Block;
    for (int64_t j = 0; j * kQ8Block < w.in; j++) {
        const float32x4_t d = set(f16_to_f32(b[j].d));
        for (int64_t i = 0; i < kQ8Block; i += 8) {
            const int16x8_t q = vmovl_s8(vld1_s8(b[j].q + i));
            vst1q_f32(row + j * kQ8Block + i, vmulq_f32(d, vcvtq_f32_s32(vmovl_s16(vget_low_s16(q)))));
            vst1q_f32(row + j * kQ8Block + i + 4, vmulq_f32(d, vcvtq_f32_s32(vmovl_s16(vget_high_s16(q)))));
        }
    }
}

/** A row in the format's elements, zeros after it up to `padded`; int8's scale. */
void row_as(Format format, const float * row, int64_t in, int64_t padded, uint8_t * dst, float * scale) {
    if (format == Format::F32) {
        std::memcpy(dst, row, (size_t) in * sizeof(float));
        std::memset(dst + in * 4, 0, (size_t) (padded - in) * 4);
        return;
    }
    if (format == Format::Int8) {
        float32x4_t most = set(0);
        for (int64_t i = 0; i < in; i += 4) most = vmaxq_f32(most, vabsq_f32(load(row + i, in - i)));
        // quantize_row() pads to whole blocks, beyond a panel's row.
        thread_local std::vector<int8_t> q;
        q.resize((size_t) neon::padded(Form::Int8, in));
        *scale = quantize_row(row, in, vmaxvq_f32(most), q.data());
        std::memcpy(dst, q.data(), (size_t) padded);
        return;
    }
    uint16_t * h = reinterpret_cast<uint16_t *>(dst);
    int64_t i = 0;
    if (format == Format::F16) {
        // fcvtn rounds as f16_bits does: to nearest, ties to even.
        for (; i + 4 <= in; i += 4) vst1_u16(h + i, vreinterpret_u16_f16(vcvt_f16_f32(vld1q_f32(row + i))));
        for (; i < in; i++) h[i] = f16_bits(row[i]);
    } else {
        for (; i + 4 <= in; i += 4) vst1_u16(h + i, vshrn_n_u32(bf16_round(vld1q_f32(row + i)), 16));
        for (; i < in; i++) h[i] = bf16_bits(row[i]);
    }
    for (; i < padded; i++) h[i] = 0;
}

// Read as bytes, since a unit holds a value, or two or four narrower ones that were written as such.
inline uint8x16_t unit_bytes(const void * p) { return vld1q_u8(static_cast<const uint8_t *>(p)); }

// rows[o * stride + i] to panel[i * cols + o], units of U, for o < rows and i < n, 8, 4 or 2 each way at a time.
template <typename U> void transpose(const U * src, int64_t stride, int64_t rows, int64_t n, int64_t cols, U * dst) {
    int64_t i = 0;
    constexpr int64_t step = sizeof(U) == 2 ? 8 : sizeof(U) == 4 ? 4 : 2;
    const int64_t whole = rows / step * step;
    for (; i + step <= n; i += step) {
        for (int64_t o = 0; o < whole; o += step) {
            const U * s = src + o * stride + i;
            U * d = dst + i * cols + o;
            if constexpr (sizeof(U) == 2) {
                uint16x8_t a[8];
                uint32x4_t b[8];
                UNROLL for (int k = 0; k < 8; k++) a[k] = vreinterpretq_u16_u8(unit_bytes(s + k * stride));
                UNROLL for (int k = 0; k < 4; k++) {
                    const int r = (k & 1) | ((k & 2) << 1);  // 0, 1, 4, 5
                    b[k] = vreinterpretq_u32_u16(vzip1q_u16(a[r], a[r + 2]));
                    b[k + 4] = vreinterpretq_u32_u16(vzip2q_u16(a[r], a[r + 2]));
                }
                // b[k]: rows (0, 2), (1, 3), (4, 6), (5, 7) of inputs 0 to 3, and of 4 to 7 in b[k + 4].
                UNROLL for (int h = 0; h < 2; h++) {
                    const uint16x8_t lo = vzip1q_u16(vreinterpretq_u16_u32(b[4 * h]), vreinterpretq_u16_u32(b[4 * h + 1]));
                    const uint16x8_t hi = vzip2q_u16(vreinterpretq_u16_u32(b[4 * h]), vreinterpretq_u16_u32(b[4 * h + 1]));
                    const uint16x8_t lo2 = vzip1q_u16(vreinterpretq_u16_u32(b[4 * h + 2]), vreinterpretq_u16_u32(b[4 * h + 3]));
                    const uint16x8_t hi2 = vzip2q_u16(vreinterpretq_u16_u32(b[4 * h + 2]), vreinterpretq_u16_u32(b[4 * h + 3]));
                    uint16_t * at = reinterpret_cast<uint16_t *>(d) + 4 * h * cols;
                    vst1q_u16(at, vcombine_u16(vget_low_u16(lo), vget_low_u16(lo2)));
                    vst1q_u16(at + cols, vcombine_u16(vget_high_u16(lo), vget_high_u16(lo2)));
                    vst1q_u16(at + 2 * cols, vcombine_u16(vget_low_u16(hi), vget_low_u16(hi2)));
                    vst1q_u16(at + 3 * cols, vcombine_u16(vget_high_u16(hi), vget_high_u16(hi2)));
                }
            } else if constexpr (sizeof(U) == 4) {
                uint32x4_t a[4], b[4];
                UNROLL for (int k = 0; k < 4; k++) a[k] = vreinterpretq_u32_u8(unit_bytes(s + k * stride));
                b[0] = vzip1q_u32(a[0], a[2]);
                b[1] = vzip2q_u32(a[0], a[2]);
                b[2] = vzip1q_u32(a[1], a[3]);
                b[3] = vzip2q_u32(a[1], a[3]);
                uint32_t * at = reinterpret_cast<uint32_t *>(d);
                vst1q_u32(at, vzip1q_u32(b[0], b[2]));
                vst1q_u32(at + cols, vzip2q_u32(b[0], b[2]));
                vst1q_u32(at + 2 * cols, vzip1q_u32(b[1], b[3]));
                vst1q_u32(at + 3 * cols, vzip2q_u32(b[1], b[3]));
            } else {
                const uint64x2_t a0 = vreinterpretq_u64_u8(unit_bytes(s));
                const uint64x2_t a1 = vreinterpretq_u64_u8(unit_bytes(s + stride));
                vst1q_u64(reinterpret_cast<uint64_t *>(d), vzip1q_u64(a0, a1));
                vst1q_u64(reinterpret_cast<uint64_t *>(d + cols), vzip2q_u64(a0, a1));
            }
        }
        for (int64_t o = whole; o < rows; o++) {
            for (int64_t k = 0; k < step; k++) std::memcpy(dst + (i + k) * cols + o, src + o * stride + i + k, sizeof(U));
        }
    }
    for (; i < n; i++) {
        for (int64_t o = 0; o < rows; o++) std::memcpy(dst + i * cols + o, src + o * stride + i, sizeof(U));
    }
}

void pack_q8(const Source & w, Packed & p) {
    if (w.type != DType::Q8_0 || w.k != 1 || w.in % kQ8Block != 0) throw std::logic_error("Format::Q8_0 requires a Q8_0 linear layer");
    const int64_t ot = (w.out + kQ8Cols - 1) / kQ8Cols, nb = w.in / kQ8Block;
    const auto * src = static_cast<const Q8Block *>(w.data);
    const size_t panel_bytes = (size_t) nb * sizeof(Q8Panel);
    p.store = allocate_pages<uint8_t>((size_t) ot * panel_bytes);
    parallel_for(ot, [&](int64_t t) {
        const int64_t first = t * kQ8Cols, cols = std::min(kQ8Cols, w.out - first);
        auto * dst = reinterpret_cast<Q8Panel *>(p.store.get() + (size_t) t * panel_bytes);
        if (cols < kQ8Cols) std::memset(static_cast<void *>(dst), 0, panel_bytes);
        for (int64_t j = 0; j < nb; j++) {
            for (int64_t o = 0; o < cols; o++) {
                const Q8Block & b = src[(first + o) * nb + j];
                dst[j].d[o] = b.d;
                for (int64_t i = 0; i < kQ8Block; i++) dst[j].q[i][o] = b.q[i];
            }
        }
    });
    p.values = p.store.get();
}

void pack_dense(const Source & w, Format format, Packed & p) {
    // One row a tap, so half precision and Q8_0 are kept in float32, the first rounded to half as elsewhere.
    const Format f = format == Format::Q8_0 || format == Format::F16 ? Format::F32 : format;
    const int64_t in = padded(format == Format::Int8 ? Form::Int8 : Form::BF16, w.in), bytes = in * element_bytes(f);
    p.store = allocate_pages<uint8_t>((size_t) (w.k * bytes));
    if (format == Format::Int8) p.scales.assign((size_t) w.k, 0.0f);
    std::vector<float> row((size_t) w.in);
    for (int64_t tap = 0; tap < w.k; tap++) {
        source_row(w, tap, 0, row.data());
        if (format == Format::F16) {
            for (float & v : row) v = f16_to_f32(f16_bits(v));
        }
        row_as(f, row.data(), w.in, in, p.store.get() + tap * bytes, format == Format::Int8 ? &p.scales[(size_t) tap] : nullptr);
    }
    p.values = p.store.get();
}

}  // namespace

void transpose_units(const void * src, int64_t stride, int64_t rows, int64_t n, int64_t cols, int64_t bytes, void * dst) {
    if (bytes == 2) transpose(static_cast<const uint16_t *>(src), stride, rows, n, cols, static_cast<uint16_t *>(dst));
    else if (bytes == 4) transpose(static_cast<const uint32_t *>(src), stride, rows, n, cols, static_cast<uint32_t *>(dst));
    else if (bytes == 8) transpose(static_cast<const uint64_t *>(src), stride, rows, n, cols, static_cast<uint64_t *>(dst));
    else throw std::logic_error("a panel's groups are 2, 4 or 8 bytes");
}

void pack(const Isa & isa, const Source & w, Format format, Packed & p) {
    p.format = format;
    p.in = w.in;
    p.out = w.out;
    p.k = w.k;
    if (format == Format::F32 && w.type != DType::F32) throw std::logic_error("an F32 weight is packed from F32 alone");
    if (w.out == 1) return pack_dense(w, format, p);
    if (format == Format::Q8_0) return pack_q8(w, p);
    const Layout l = layout(isa, format);
    const int64_t ot = panels(w.out, l), in = grouped(w.in, l), bytes = in * element_bytes(format);
    const size_t panel_bytes = (size_t) (l.cols * bytes);
    p.store = allocate_pages<uint8_t>((size_t) (w.k * ot) * panel_bytes);
    if (format == Format::Int8) p.scales.assign((size_t) (w.k * ot * l.cols), 0.0f);
    // A panel to a job, so that each thread faults in its own panels' pages.
    parallel_for(w.k * ot, [&](int64_t job) {
        const int64_t tap = job / ot, first = job % ot * l.cols, cols = std::min(l.cols, w.out - first);
        uint8_t * panel = p.store.get() + (size_t) job * panel_bytes;
        if (cols < l.cols) std::memset(panel, 0, panel_bytes);
        thread_local std::vector<float> row;
        thread_local std::vector<uint8_t> rows;
        row.resize((size_t) w.in);
        rows.resize((size_t) (cols * bytes));
        for (int64_t o = 0; o < cols; o++) {
            source_row(w, tap, first + o, row.data());
            row_as(format, row.data(), w.in, in, rows.data() + o * bytes, format == Format::Int8 ? &p.scales[(size_t) (job * l.cols + o)] : nullptr);
        }
        const int64_t unit = l.group * element_bytes(format), n = bytes / unit;
        transpose_units(rows.data(), n, cols, n, l.cols, unit, panel);
    });
    p.values = p.store.get();
}

}  // namespace irodori::neon
