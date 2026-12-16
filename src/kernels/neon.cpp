// The neon set, on ARMv8.0's Advanced SIMD alone (Cortex-A53 and A72), and the work outside the matrix products that
// every ARM set shares: the DiT's norms, gates and RoPE, the snake and tanh.

#include <cstring>
#include <stdexcept>

#include "neon-products.h"

namespace irodori {

namespace neon {

void run_neon_f32(const Block & b);
void run_neon_f16(const Block & b);
void run_neon_bf16(const Block & b);
void run_neon_int8(const Block & b);
void dot_neon_int8(const int8_t * const * x, int n, const int8_t * w, int64_t in, int32_t * sums);

extern const Isa kNeon;
const Isa kNeon = {"neon", {6, 16, 1}, {6, 16, 1}, {4, 16, 2}, Form::BF16Wide, run_neon_f32, run_neon_f16, run_neon_bf16, run_neon_int8,
                   run_neon_q8, nullptr, nullptr, nullptr, dot_neon_int8};

namespace {

/** f(i, n) for the vectors of [0, n), n the values left, cut into chunks for the threads. */
template <typename F> void elementwise(int64_t n, F && f) {
    constexpr int64_t chunk = 16 * 1024;
    parallel_for((n + chunk - 1) / chunk, [&](int64_t c) {
        for (int64_t i = c * chunk; i < std::min(n, (c + 1) * chunk); i += 4) f(i, n - i);
    });
}

/** f(r) for each row, 16 rows to a job. */
template <typename F> void each_row(int64_t rows, F && f) {
    parallel_for((rows + 15) / 16, [&](int64_t c) {
        for (int64_t r = c * 16; r < std::min(rows, c * 16 + 16); r++) f(r);
    });
}

}  // namespace

void swiglu(float * a, const float * b, int64_t n) {
    elementwise(n, [&](int64_t i, int64_t left) {
        const float32x4_t x = load(a + i, left);
        store(a + i, vmulq_f32(vmulq_f32(x, sigmoid_ps(x)), load(b + i, left)), left);
    });
}

void sigmoid_gate(float * y, const float * g, int64_t n) {
    elementwise(n, [&](int64_t i, int64_t left) { store(y + i, vmulq_f32(load(y + i, left), sigmoid_ps(load(g + i, left))), left); });
}

void tanh_op(float * x, int64_t n) {
    elementwise(n, [&](int64_t i, int64_t left) { store(x + i, tanh_ps(load(x + i, left)), left); });
}

void snake(const float * x, float * y, int64_t t, int64_t c, const float * alpha, const float * inv_alpha) {
    parallel_for((t + kChunk - 1) / kChunk, [&](int64_t chunk) {
        for (int64_t n = chunk * kChunk; n < std::min(t, (chunk + 1) * kChunk); n++) snake_row(x + n * c, y + n * c, c, {alpha, inv_alpha});
    });
}

void rms_norm_modulate(const float * x, int64_t rows, int64_t dim, float eps, const float * shift, const float * scale, float * y) {
    const RmsModulate mod{eps, shift, scale};
    each_row(rows, [&](int64_t r) {
        const float norm = rms_scale(x + r * dim, dim, eps);
        for (int64_t i = 0; i < dim; i += 4) store(y + r * dim + i, modulate_ps(x + r * dim, norm, mod, i, dim - i), dim - i);
    });
}

void qk_norm_rope(float * q, float * k, int64_t rows, int64_t frames, int64_t heads, int64_t rope_heads, int64_t head_dim, float eps,
                  const float * q_weight, const float * k_weight, const float * rope) {
    if (head_dim % 2 != 0) throw std::logic_error("qk_norm_rope requires an even head_dim");
    const int64_t dim = heads * head_dim;
    auto apply = [&](float * a, int64_t f, const float * w) {
        const float * rp = rope + f * head_dim;
        for (int64_t h = 0; h < heads; h++) {
            float * v = a + h * head_dim;
            const float32x4_t norm = set(rms_scale(v, head_dim, eps));
            for (int64_t d = 0; d < head_dim; d += 4) {
                const int64_t n = head_dim - d;
                float32x4_t x = vmulq_f32(vmulq_f32(load(v + d, n), norm), load(w + h * head_dim + d, n));
                if (h < rope_heads) {
                    // (x0 c - x1 s, x0 s + x1 c) from the pairs (c, s): x0 (c, s) + x1 (-s, c).
                    const float32x4_t cs = load(rp + d, n);
                    const uint32x4_t even = vreinterpretq_u32_u64(vdupq_n_u64(0x80000000u));
                    const float32x4_t sc = vreinterpretq_f32_u32(veorq_u32(vreinterpretq_u32_f32(vrev64q_f32(cs)), even));
                    x = vfmaq_f32(vmulq_f32(vtrn2q_f32(x, x), sc), vtrn1q_f32(x, x), cs);
                }
                store(v + d, x, n);
            }
        }
    };
    each_row(rows, [&](int64_t r) {
        apply(q + r * dim, r % frames, q_weight);
        if (k) apply(k + r * dim, r % frames, k_weight);
    });
}

void add_gated(float * x, const float * d, const float * gate, int64_t rows, int64_t dim) {
    each_row(rows, [&](int64_t r) {
        float * xr = x + r * dim;
        const float * dr = d + r * dim;
        for (int64_t i = 0; i < dim; i += 4) store(xr + i, vfmaq_f32(load(xr + i, dim - i), load(dr + i, dim - i), load(gate + i, dim - i)), dim - i);
    });
}

void release_scratch() {
    release_products_scratch();
    release_codec_scratch();
    release_upsample_scratch();
    release_spectral_scratch();
    release_attention_scratch();
}

}  // namespace neon

const Kernels & neon_kernels() { return neon::kernels_of<neon::kNeon>(); }

}  // namespace irodori
