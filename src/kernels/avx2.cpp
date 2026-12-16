// The x86 kernels with AVX2, FMA and F16C (Zen 1 to 4, Intel from Haswell), and the same with AVX-VNNI's vpdpbusd for
// int8 (Intel from Alder Lake, Zen 5 without AVX-512). The matrix products are in avx2-products.cpp; here the
// element-wise work and the attention.

#include <immintrin.h>

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <vector>

#include "avx2-products.h"
#include "parallel.h"

namespace irodori {

namespace {

using avx2::lanes;
using avx2::load;
using avx2::store;

// e^x to within a few ulp: 2^n times e^r for r = x - n ln 2 in two parts, by the polynomial of Cephes's expf. 2^n is
// built in the exponent's bits, so x stops at 88, where n is 127.
__m256 exp_ps(__m256 x) {
    x = _mm256_min_ps(_mm256_max_ps(x, _mm256_set1_ps(-87.3f)), _mm256_set1_ps(88.0f));
    const __m256 n = _mm256_round_ps(_mm256_mul_ps(x, _mm256_set1_ps(1.44269504088896341f)), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
    __m256 r = _mm256_fnmadd_ps(n, _mm256_set1_ps(0.693359375f), x);
    r = _mm256_fnmadd_ps(n, _mm256_set1_ps(-2.12194440e-4f), r);
    __m256 p = _mm256_fmadd_ps(_mm256_set1_ps(1.9875691500e-4f), r, _mm256_set1_ps(1.3981999507e-3f));
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(8.3334519073e-3f));
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(4.1665795894e-2f));
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(1.6666665459e-1f));
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(5.0000001201e-1f));
    p = _mm256_fmadd_ps(p, _mm256_mul_ps(r, r), _mm256_add_ps(r, _mm256_set1_ps(1.0f)));
    const __m256i e = _mm256_slli_epi32(_mm256_add_epi32(_mm256_cvtps_epi32(n), _mm256_set1_epi32(127)), 23);
    return _mm256_mul_ps(p, _mm256_castsi256_ps(e));
}

__m256 sigmoid_ps(__m256 x) {
    const __m256 one = _mm256_set1_ps(1.0f);
    return _mm256_div_ps(one, _mm256_add_ps(one, exp_ps(_mm256_sub_ps(_mm256_setzero_ps(), x))));
}

// (1 - exp(-2|x|)) / (1 + exp(-2|x|)) for |x| >= 0.5, where nothing cancels, and the odd Taylor polynomial of degree 15
// below it, as the AVX-512 set takes it. A NaN stays a NaN, which exp_ps's clamp would turn into 1.
__m256 tanh_ps(__m256 x) {
    const __m256 ax = avx2::abs_ps(x);
    const __m256 one = _mm256_set1_ps(1.0f);
    const __m256 e = exp_ps(_mm256_mul_ps(_mm256_set1_ps(-2.0f), ax));
    const __m256 hi = _mm256_div_ps(_mm256_sub_ps(one, e), _mm256_add_ps(one, e));
    const __m256 x2 = _mm256_mul_ps(ax, ax);
    __m256 p = _mm256_fmadd_ps(x2, _mm256_set1_ps(21844.0f / 6081075.0f), _mm256_set1_ps(-1382.0f / 155925.0f));
    p = _mm256_fmadd_ps(p, x2, _mm256_set1_ps(62.0f / 2835.0f));
    p = _mm256_fmadd_ps(p, x2, _mm256_set1_ps(-17.0f / 315.0f));
    p = _mm256_fmadd_ps(p, x2, _mm256_set1_ps(2.0f / 15.0f));
    p = _mm256_fmadd_ps(p, x2, _mm256_set1_ps(-1.0f / 3.0f));
    const __m256 lo = _mm256_fmadd_ps(_mm256_mul_ps(p, x2), ax, ax);
    const __m256 mag = _mm256_blendv_ps(hi, lo, _mm256_cmp_ps(ax, _mm256_set1_ps(0.5f), _CMP_LT_OQ));
    const __m256 y = _mm256_or_ps(mag, _mm256_and_ps(x, _mm256_set1_ps(-0.0f)));
    return _mm256_blendv_ps(y, x, _mm256_cmp_ps(x, x, _CMP_UNORD_Q));
}

/** f(i, n) for the vectors of [0, n), n the values left from i, cut into chunks for the threads. */
template <typename F> void elementwise(int64_t n, F && f) {
    constexpr int64_t chunk = 16 * 1024;
    parallel_for((n + chunk - 1) / chunk, [&](int64_t c) {
        for (int64_t i = c * chunk; i < std::min(n, (c + 1) * chunk); i += 8) f(i, n - i);
    });
}

void swiglu(float * a, const float * b, int64_t n) {
    elementwise(n, [&](int64_t i, int64_t m) {
        const __m256 x = load(a + i, m);
        store(a + i, m, _mm256_mul_ps(_mm256_mul_ps(x, sigmoid_ps(x)), load(b + i, m)));
    });
}

void sigmoid_gate(float * y, const float * g, int64_t n) {
    elementwise(n, [&](int64_t i, int64_t m) { store(y + i, m, _mm256_mul_ps(load(y + i, m), sigmoid_ps(load(g + i, m)))); });
}

void tanh_op(float * x, int64_t n) {
    elementwise(n, [&](int64_t i, int64_t m) { store(x + i, m, tanh_ps(load(x + i, m))); });
}

void qk_norm_rope(float * q, float * k, int64_t rows, int64_t frames, int64_t heads, int64_t rope_heads,
                  int64_t head_dim, float eps, const float * q_weight, const float * k_weight, const float * rope) {
    if (head_dim % 2 != 0) throw std::logic_error("qk_norm_rope requires an even head_dim");
    const int64_t dim = heads * head_dim;
    auto apply = [&](float * a, int64_t f, const float * w) {
        const float * rp = rope + f * head_dim;
        for (int64_t h = 0; h < heads; h++) {
            float * v = a + h * head_dim;
            const float * wh = w + h * head_dim;
            const __m256 norm = _mm256_set1_ps(avx2::rms_scale(v, head_dim, eps));
            const bool rot = h < rope_heads;
            for (int64_t d = 0; d < head_dim; d += 8) {
                const int64_t m = head_dim - d;
                __m256 x = _mm256_mul_ps(_mm256_mul_ps(load(v + d, m), norm), load(wh + d, m));
                if (rot) {
                    // Pairs (x0, x1) to (x0 c - x1 s, x0 s + x1 c), with rope's interleaved (c, s).
                    const __m256 cs = load(rp + d, m);
                    const __m256 sc = _mm256_permute_ps(cs, 0xb1);
                    x = _mm256_fmaddsub_ps(_mm256_moveldup_ps(x), cs, _mm256_mul_ps(_mm256_movehdup_ps(x), sc));
                }
                store(v + d, m, x);
            }
        }
    };
    parallel_for((rows + 15) / 16, [&](int64_t c) {
        for (int64_t r = c * 16; r < std::min(rows, c * 16 + 16); r++) {
            const int64_t f = r % frames;
            apply(q + r * dim, f, q_weight);
            if (k) apply(k + r * dim, f, k_weight);
        }
    });
}

void add_gated(float * x, const float * d, const float * gate, int64_t rows, int64_t dim) {
    parallel_for((rows + 15) / 16, [&](int64_t c) {
        for (int64_t r = c * 16; r < std::min(rows, c * 16 + 16); r++) {
            float * xr = x + r * dim;
            const float * dr = d + r * dim;
            for (int64_t i = 0; i < dim; i += 8) store(xr + i, dim - i, _mm256_fmadd_ps(load(dr + i, dim - i), load(gate + i, dim - i), load(xr + i, dim - i)));
        }
    });
}

// The attention: a tile of 6 queries by 16 keys takes 12 accumulators, the two key vectors and a broadcast query of the
// 16 registers, and so does the sum of the values, 6 queries by 16 of their dimensions.
constexpr int64_t kQ = 6, kKeys = 16;

/** 8 keys' head_dim values transposed into kt's [dimension][16] of their block, scaled, and with Round rounded to BF16. */
template <bool Round> __m256 kv_value(__m256 v, __m256 scale) {
    v = _mm256_mul_ps(v, scale);
    return Round ? avx2::bf16_round(v) : v;
}

template <bool Round>
void transpose8x8(const float * src, int64_t ss, float * dst, int64_t ds, __m256 scale) {
    __m256 r[8], t[8], u[8];
    for (int i = 0; i < 8; i++) r[i] = kv_value<Round>(_mm256_loadu_ps(src + i * ss), scale);
    for (int i = 0; i < 8; i += 2) {
        t[i] = _mm256_unpacklo_ps(r[i], r[i + 1]);
        t[i + 1] = _mm256_unpackhi_ps(r[i], r[i + 1]);
    }
    for (int g : {0, 4}) {
        u[g] = _mm256_shuffle_ps(t[g], t[g + 2], 0x44);
        u[g + 1] = _mm256_shuffle_ps(t[g], t[g + 2], 0xee);
        u[g + 2] = _mm256_shuffle_ps(t[g + 1], t[g + 3], 0x44);
        u[g + 3] = _mm256_shuffle_ps(t[g + 1], t[g + 3], 0xee);
    }
    for (int j = 0; j < 4; j++) {
        _mm256_storeu_ps(dst + j * ds, _mm256_permute2f128_ps(u[j], u[j + 4], 0x20));
        _mm256_storeu_ps(dst + (j + 4) * ds, _mm256_permute2f128_ps(u[j], u[j + 4], 0x31));
    }
}

/**
 * Head h's keys into kt, [block of 16 keys][dimension][16] with the padding's keys zero, and its values into vh, a key's
 * head_dim values a row; each segment's scaled by its scale, as the plain kernels scale them before they are used.
 */
template <bool Round>
void pack_head(const KvSegment * segs, int n_segs, int64_t width, int64_t h, int64_t head_dim, int64_t padded, float * kt, float * vh) {
    auto key = [&](int64_t j) { return kt + (j / kKeys) * head_dim * kKeys + j % kKeys; };
    int64_t dst = 0;
    for (int s = 0; s < n_segs; s++) {
        const KvSegment & seg = segs[s];
        const __m256 scale = _mm256_set1_ps(seg.scale);
        int64_t j = 0;
        auto one = [&]() {
            const float * kj = seg.k + j * width + h * head_dim;
            float * col = key(dst);
            for (int64_t d = 0; d < head_dim; d += 8) {
                alignas(32) float values[8];
                _mm256_store_ps(values, kv_value<Round>(_mm256_loadu_ps(kj + d), scale));
                for (int e = 0; e < 8; e++) col[(d + e) * kKeys] = values[e];
            }
        };
        // Keys one at a time until the next lands on a multiple of 8, then 8 at a time.
        for (; j < seg.len && dst % 8 != 0; j++, dst++) one();
        for (; j + 8 <= seg.len; j += 8, dst += 8) {
            for (int64_t d = 0; d < head_dim; d += 8) transpose8x8<Round>(seg.k + j * width + h * head_dim + d, width, key(dst) + d * kKeys, kKeys, scale);
        }
        for (; j < seg.len; j++, dst++) one();
        for (int64_t i = 0; i < seg.len; i++) {
            const float * vi = seg.v + i * width + h * head_dim;
            float * out = vh + (dst - seg.len + i) * head_dim;
            for (int64_t d = 0; d < head_dim; d += 8) _mm256_storeu_ps(out + d, kv_value<Round>(_mm256_loadu_ps(vi + d), scale));
        }
    }
    for (; dst < padded; dst++) {
        float * col = key(dst);
        for (int64_t d = 0; d < head_dim; d++) col[d * kKeys] = 0.0f;
    }
}

/** y_r = inv_r sum_j s_r[j] v_j over V vectors of v's columns, for 6 rows of scores at once. */
template <int V>
void weigh(const float * const * s, int64_t nr, const float * v, int64_t stride, int64_t n_kv, const float * inv, float * const * y) {
    __m256 out[kQ][V];
    AVX2_UNROLL for (int r = 0; r < kQ; r++) {
        AVX2_UNROLL for (int e = 0; e < V; e++) out[r][e] = _mm256_setzero_ps();
    }
    for (int64_t j = 0; j < n_kv; j++) {
        __m256 vj[V];
        AVX2_UNROLL for (int e = 0; e < V; e++) vj[e] = _mm256_loadu_ps(v + j * stride + e * 8);
        AVX2_UNROLL for (int r = 0; r < kQ; r++) {
            const __m256 p = _mm256_broadcast_ss(s[r] + j);
            AVX2_UNROLL for (int e = 0; e < V; e++) out[r][e] = _mm256_fmadd_ps(p, vj[e], out[r][e]);
        }
    }
    AVX2_UNROLL for (int r = 0; r < kQ; r++) {
        if (r >= nr) break;
        const __m256 scale = _mm256_set1_ps(inv[r]);
        AVX2_UNROLL for (int e = 0; e < V; e++) _mm256_storeu_ps(y[r] + e * 8, _mm256_mul_ps(out[r][e], scale));
    }
}

/** Queries r0 to r0 + nr of head h: their scores against every key, the softmax, and the sum of the values. */
template <bool Round>
void attend(const float * q, int64_t r0, int64_t nr, int64_t width, int64_t h, int64_t head_dim, float scale,
            const float * kt, const float * vh, int64_t n_kv, int64_t padded, float * s, float * y) {
    alignas(32) float ql[kQ * 128];
    const __m256 sc = _mm256_set1_ps(scale);
    for (int64_t rr = 0; rr < kQ; rr++) {
        const float * src = q + (r0 + std::min(rr, nr - 1)) * width + h * head_dim;
        for (int64_t d = 0; d < head_dim; d += 8) _mm256_store_ps(ql + rr * head_dim + d, kv_value<Round>(_mm256_loadu_ps(src + d), sc));
    }
    for (int64_t j = 0; j < padded; j += kKeys) {
        __m256 acc0[kQ], acc1[kQ];
        AVX2_UNROLL for (int rr = 0; rr < kQ; rr++) acc0[rr] = acc1[rr] = _mm256_setzero_ps();
        const float * block = kt + j * head_dim;
        for (int64_t d = 0; d < head_dim; d++) {
            const __m256 k0 = _mm256_loadu_ps(block + d * kKeys), k1 = _mm256_loadu_ps(block + d * kKeys + 8);
            AVX2_UNROLL for (int rr = 0; rr < kQ; rr++) {
                const __m256 x = _mm256_broadcast_ss(ql + rr * head_dim + d);
                acc0[rr] = _mm256_fmadd_ps(x, k0, acc0[rr]);
                acc1[rr] = _mm256_fmadd_ps(x, k1, acc1[rr]);
            }
        }
        AVX2_UNROLL for (int rr = 0; rr < kQ; rr++) {
            _mm256_storeu_ps(s + rr * padded + j, acc0[rr]);
            _mm256_storeu_ps(s + rr * padded + j + 8, acc1[rr]);
        }
    }
    float inv[kQ];
    const __m256 low = _mm256_set1_ps(-INFINITY);
    for (int64_t rr = 0; rr < nr; rr++) {
        float * sr = s + rr * padded;
        __m256 most = low;
        for (int64_t j = 0; j < n_kv; j += 8) most = _mm256_max_ps(most, _mm256_blendv_ps(low, _mm256_loadu_ps(sr + j), _mm256_castsi256_ps(lanes(n_kv - j))));
        const __m256 m = _mm256_set1_ps(avx2::hmax(most));
        __m256 sum = _mm256_setzero_ps();
        for (int64_t j = 0; j < padded; j += 8) {
            __m256 e = _mm256_and_ps(exp_ps(_mm256_sub_ps(_mm256_loadu_ps(sr + j), m)), _mm256_castsi256_ps(lanes(n_kv - j)));
            if (Round) e = avx2::bf16_round(e);
            _mm256_storeu_ps(sr + j, e);
            sum = _mm256_add_ps(sum, e);
        }
        inv[rr] = 1.0f / avx2::hsum(sum);
    }
    const float * sr[kQ];
    float * yr[kQ];
    for (int64_t rr = 0; rr < kQ; rr++) {
        const int64_t r = std::min(rr, nr - 1);
        sr[rr] = s + r * padded;
        yr[rr] = y + (r0 + r) * width + h * head_dim;
    }
    for (int64_t d = 0; d < head_dim; d += 16) {
        float * yd[kQ];
        for (int64_t rr = 0; rr < kQ; rr++) yd[rr] = yr[rr] + d;
        if (head_dim - d >= 16) {
            weigh<2>(sr, nr, vh + d, head_dim, n_kv, inv, yd);
        } else {
            weigh<1>(sr, nr, vh + d, head_dim, n_kv, inv, yd);
        }
    }
}

thread_local std::vector<float> t_attn_kt, t_attn_vh, t_attn_s;

// Each head's keys transposed in blocks of 16, 8 by 8, and its values in rows; then 6 queries at a time.
template <bool Round>
void attention_of(const float * q, int64_t n_q, const KvSegment * segs, int n_segs, int64_t heads, int64_t head_dim,
                  float scale, float * y) {
    if (head_dim <= 0 || head_dim % 8 != 0 || head_dim > 128) throw std::logic_error("heads must be a multiple of 8 values, at most 128");
    int64_t n_kv = 0;
    for (int s = 0; s < n_segs; s++) n_kv += segs[s].len;
    const int64_t width = heads * head_dim, padded = (n_kv + kKeys - 1) / kKeys * kKeys;
    parallel_for(heads, [&](int64_t h) {
        auto & kt = t_attn_kt, & vh = t_attn_vh, & s = t_attn_s;
        kt.resize((size_t) (head_dim * padded));
        vh.resize((size_t) (n_kv * head_dim));
        s.resize((size_t) (kQ * padded));
        pack_head<Round>(segs, n_segs, width, h, head_dim, padded, kt.data(), vh.data());
        for (int64_t r0 = 0; r0 < n_q; r0 += kQ) {
            attend<Round>(q, r0, std::min(kQ, n_q - r0), width, h, head_dim, scale, kt.data(), vh.data(), n_kv, padded, s.data(), y);
        }
    });
}

void attention(const float * q, int64_t n_q, const KvSegment * segs, int n_segs, int64_t heads, int64_t head_dim,
               float scale, float * y) {
    attention_of<false>(q, n_q, segs, n_segs, heads, head_dim, scale, y);
}

// AVX2 has no BF16 product: q, k, v and the softmax's weights are rounded as the plain kernels round them and
// multiplied in float32, where a product of two BF16 values is exact. It runs no faster than the float32 attention.
void attention_bf16(const float * q, int64_t n_q, const KvSegment * segs, int n_segs, int64_t heads, int64_t head_dim,
                    float scale, float * y) {
    attention_of<true>(q, n_q, segs, n_segs, heads, head_dim, scale, y);
}

void release_scratch() {
    std::vector<float>().swap(t_attn_kt);
    std::vector<float>().swap(t_attn_vh);
    std::vector<float>().swap(t_attn_s);
    avx2::release_products_scratch();
    avx2::release_codec_scratch();
    avx2::release_upsample_scratch();
    avx2::release_spectral_scratch();
    avx2::release_pack_scratch();
}

}  // namespace

namespace avx2 {

void snake(const float * x, float * y, int64_t t, int64_t c, const float * alpha, const float * inv_alpha) {
    parallel_for((t + kChunk - 1) / kChunk, [&](int64_t chunk) {
        for (int64_t n = chunk * kChunk; n < std::min(t, (chunk + 1) * kChunk); n++) snake_row(x + n * c, y + n * c, c, {alpha, inv_alpha});
    });
}

void rms_norm_modulate(const float * x, int64_t rows, int64_t dim, float eps, const float * shift, const float * scale, float * y) {
    const __m256 one = _mm256_set1_ps(1.0f);
    parallel_for((rows + 15) / 16, [&](int64_t c) {
        for (int64_t r = c * 16; r < std::min(rows, c * 16 + 16); r++) {
            const float * xr = x + r * dim;
            float * yr = y + r * dim;
            const __m256 norm = _mm256_set1_ps(rms_scale(xr, dim, eps));
            for (int64_t i = 0; i < dim; i += 8) {
                const int64_t n = dim - i;
                const __m256 sv = _mm256_add_ps(load(scale + i, n), one);
                store(yr + i, n, _mm256_fmadd_ps(_mm256_mul_ps(load(xr + i, n), norm), sv, load(shift + i, n)));
            }
        }
    });
}

}  // namespace avx2

const Kernels & avx2_kernels() {
    static const Kernels k{"avx2", Precision::F32, avx2::pack, avx2::conv1d, avx2::conv1d_spectral, avx2::linear_group,
                           avx2::conv_transpose, avx2::snake, avx2::snake_conv1d, avx2::snake_conv_transpose,
                           avx2::upsample,
                           avx2::residual_units, attention, swiglu, sigmoid_gate, tanh_op, avx2::rms_norm_modulate,
                           qk_norm_rope, add_gated, release_scratch, attention_bf16};
    return k;
}

// The same kernels, but int8 weights packed with their -128 sums, which sends their products to vpdpbusd
// (avx-vnni.cpp) and their inputs offset to unsigned bytes.
const Kernels & avx_vnni_kernels() {
    static const Kernels k = [] {
        Kernels v = avx2_kernels();
        v.name = "avx-vnni";
        v.pack = avx2::pack_vnni;
        return v;
    }();
    return k;
}

}  // namespace irodori
