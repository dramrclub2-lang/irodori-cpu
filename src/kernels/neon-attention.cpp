// The DiT's attention on a set's matrix products: for each head, the queries times the keys packed as a weight of n_kv
// channels, the softmax, and its weights times the values packed as a weight of head_dim channels. At bf16 the scaled
// queries, the keys, the values and the softmax's weights are rounded to BF16, as the plain kernels round them.

#include <cstring>
#include <stdexcept>

#include "neon-products.h"

namespace irodori::neon {

namespace {

thread_local Scratch<uint8_t> t_head, t_keys, t_values, t_query, t_weights, t_packed;
thread_local Scratch<float> t_scores;

/** The values of x times scale in the format's elements. */
void convert_row(Format format, const float * x, int64_t n, float scale, uint8_t * y) {
    const float32x4_t s = set(scale);
    if (format == Format::F32) {
        float * f = reinterpret_cast<float *>(y);
        for (int64_t i = 0; i < n; i += 4) vst1q_f32(f + i, vmulq_f32(vld1q_f32(x + i), s));
    } else {
        uint16_t * h = reinterpret_cast<uint16_t *>(y);
        for (int64_t i = 0; i < n; i += 4) vst1_u16(h + i, vshrn_n_u32(bf16_round(vmulq_f32(vld1q_f32(x + i), s)), 16));
    }
}

/**
 * The values of keys j to j + group - 1 for channels of one panel, each channel's side by side; rows past `n` zero.
 * Elements of 2 bytes in groups of 1, 2 or 4, or of 4 bytes alone.
 */
void group_values(const uint8_t * head, int64_t row, int64_t j, int64_t n, int64_t first, int64_t cols, const Layout & l, int64_t element, uint8_t * dst) {
    if (l.group == 1) {
        std::memcpy(dst, head + j * row + first * element, (size_t) (cols * element));
        if (cols < l.cols) std::memset(dst + cols * element, 0, (size_t) ((l.cols - cols) * element));
        return;
    }
    uint16_t * d = reinterpret_cast<uint16_t *>(dst);
    for (int64_t g = 0; g < l.group; g++) {
        const uint16_t * v = reinterpret_cast<const uint16_t *>(head + (j + g) * row) + first;
        for (int64_t c = 0; c < l.cols; c++) d[c * l.group + g] = j + g < n && c < cols ? v[c] : 0;
    }
}

}  // namespace

void release_attention_scratch() {
    for (auto * a : {&t_head, &t_keys, &t_values, &t_query, &t_weights, &t_packed}) *a = {};
    t_scores = {};
}

void attention(const Isa & isa, Format format, const float * q, int64_t n_q, const KvSegment * segs, int n_segs, int64_t heads,
               int64_t head_dim, float scale, float * y) {
    if (head_dim <= 0 || head_dim % 16 != 0 || head_dim > 128) throw std::logic_error("heads must be a multiple of 16 values, at most 128");
    int64_t n_kv = 0;
    for (int s = 0; s < n_segs; s++) n_kv += segs[s].len;
    const Layout l = layout(isa, format);
    const Form f = form(isa, format);
    const int64_t element = element_bytes(format), width = heads * head_dim, row = head_dim * element;
    const int64_t key_panels = panels(n_kv, l), value_panels = panels(head_dim, l), keys = key_panels * l.cols;
    const int64_t in_keys = grouped(head_dim, l), in_values = grouped(n_kv, l);
    const auto run = format == Format::F32 ? isa.run_f32 : isa.run_bf16;
    const auto pack = format == Format::F32 ? isa.pack_f32 : isa.pack_bf16;
    const int64_t at_once = std::max<int64_t>(24, l.rows);
    const std::vector<float> zeros((size_t) std::max(keys, value_panels * l.cols), 0.0f);
    // `rows` rows of x, `bytes` apart, times the panels w into out.
    auto multiply = [&](const uint8_t * x, int64_t bytes, int64_t rows, int64_t in, const uint8_t * w, int64_t cols, float * out, int64_t stride) {
        const void * xr[kChunk];
        for (int64_t r = 0; r < rows; r++) xr[r] = x + r * bytes;
        Block b{};
        b.terms = 1;
        b.x[0] = xr;
        b.w[0] = w;
        b.rows = rows;
        b.cols = cols;
        b.in = in;
        b.bias = zeros.data();
        b.y = out;
        b.y_stride = stride;
        if (pack) {
            uint8_t * packed = t_packed.get((rows + l.rows - 1) / l.rows * l.rows * grouped(in, l) * element);
            pack(xr, rows, in, packed);
            b.packed[0] = packed;
        }
        run(b);
    };
    parallel_for(heads, [&](int64_t h) {
        uint8_t * head = t_head.get(n_kv * row);
        uint8_t * kt = t_keys.get(keys * in_keys * element);
        uint8_t * vt = t_values.get(value_panels * l.cols * in_values * element);
        auto gather = [&](const float * KvSegment::* from) {
            uint8_t * at = head;
            for (int s = 0; s < n_segs; s++) {
                for (int64_t j = 0; j < segs[s].len; j++, at += row) convert_row(format, segs[s].*from + j * width + h * head_dim, head_dim, segs[s].scale, at);
            }
        };
        gather(&KvSegment::k);
        const int64_t unit = l.group * element, units = head_dim / l.group;
        for (int64_t p = 0; p < key_panels; p++) {
            const int64_t first = p * l.cols, n = std::min(l.cols, n_kv - first);
            uint8_t * panel = kt + p * l.cols * in_keys * element;
            if (n < l.cols) std::memset(panel, 0, (size_t) (l.cols * in_keys * element));
            transpose_units(head + first * row, units, n, units, l.cols, unit, panel);
        }
        gather(&KvSegment::v);
        for (int64_t p = 0; p < value_panels; p++) {
            const int64_t first = p * l.cols, cols = std::min(l.cols, head_dim - first);
            uint8_t * panel = vt + p * l.cols * in_values * element;
            for (int64_t j = 0; j < in_values; j += l.group) group_values(head, row, j, n_kv, first, cols, l, element, panel + j * l.cols * element);
        }
        const int64_t query_bytes = row_bytes(f, head_dim), weight_bytes = row_bytes(f, n_kv);
        uint8_t * ql = t_query.get(at_once * query_bytes);
        uint8_t * wl = format == Format::F32 ? nullptr : t_weights.get(at_once * weight_bytes);
        float * s = t_scores.get(at_once * keys);
        for (int64_t r0 = 0; r0 < n_q; r0 += at_once) {
            const int64_t nr = std::min(at_once, n_q - r0);
            for (int64_t r = 0; r < nr; r++) {
                const float * from = q + (r0 + r) * width + h * head_dim;
                round_values(f, head_dim, [&](int64_t i, int64_t) { return vmulq_f32(vld1q_f32(from + i), set(scale)); }, nullptr, nullptr,
                             ql + r * query_bytes, nullptr);
            }
            multiply(ql, query_bytes, nr, head_dim, kt, keys, s, keys);
            float inverse[kChunk];
            for (int64_t r = 0; r < nr; r++) {
                float * sr = s + r * keys;
                float32x4_t most = set(-INFINITY);
                for (int64_t j = 0; j + 4 <= n_kv; j += 4) most = vmaxq_f32(most, vld1q_f32(sr + j));
                float m = vmaxvq_f32(most);
                for (int64_t j = n_kv / 4 * 4; j < n_kv; j++) m = std::max(m, sr[j]);
                float32x4_t sum = set(0);
                if (format == Format::F32) {
                    for (int64_t j = 0; j < n_kv; j += 4) {
                        // Scores past the keys become zeros, so that they add nothing.
                        const float32x4_t e = first_lanes(exp_ps(vsubq_f32(vld1q_f32(sr + j), set(m))), n_kv - j);
                        vst1q_f32(sr + j, e);
                        sum = vaddq_f32(sum, e);
                    }
                } else {
                    round_values(f, n_kv, [&](int64_t j, int64_t n) {
                        const float32x4_t e = first_lanes(exp_ps(vsubq_f32(vld1q_f32(sr + j), set(m))), n);
                        sum = vaddq_f32(sum, vreinterpretq_f32_u32(bf16_round(e)));
                        return e;
                    }, nullptr, nullptr, wl + r * weight_bytes, nullptr);
                }
                inverse[r] = 1.0f / vaddvq_f32(sum);
            }
            float * out = y + r0 * width + h * head_dim;
            multiply(wl ? wl : reinterpret_cast<const uint8_t *>(s), wl ? weight_bytes : keys * 4, nr, n_kv, vt, head_dim, out, width);
            for (int64_t r = 0; r < nr; r++) {
                for (int64_t i = 0; i < head_dim; i += 4) vst1q_f32(out + r * width + i, vmulq_f32(vld1q_f32(out + r * width + i), set(inverse[r])));
            }
        }
    });
}

}  // namespace irodori::neon
