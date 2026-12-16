#pragma once

#include <stdexcept>

#include "avx512-attention.h"

namespace irodori::avx512 {

// Keys: per block of 32 keys and pair of dimensions p, 32 words (key i's (d 2p, d 2p+1)), so that a query's pair
// broadcast meets 16 keys a vdpbf16ps. Values: per pair of keys and dimension d, the word (v[2j][d], v[2j+1][d]).
inline thread_local std::vector<uint32_t> t_ab_keys, t_ab_kt, t_ab_vt;
inline thread_local std::vector<float> t_ab_s;
inline thread_local std::vector<uint32_t> t_ab_e;

template <class Dot> inline __m512i bf16_words(const float * x, __m512 scale) {
    const __m512 lo = _mm512_mul_ps(_mm512_loadu_ps(x), scale), hi = _mm512_mul_ps(_mm512_loadu_ps(x + 16), scale);
    return Dot::pair(hi, lo);
}

template <class Dot> void pack_head_kv_bf16(const KvSegment * segs, int n_segs, int64_t width, int64_t h, int64_t head_dim, int64_t padded,
                       uint32_t * keys, uint32_t * kt, uint32_t * vt) {
    const int64_t pairs = head_dim / 2;
    int64_t j = 0;
    for (int s = 0; s < n_segs; s++) {
        const KvSegment & seg = segs[s];
        const __m512 sc = _mm512_set1_ps(seg.scale);
        for (int64_t i = 0; i < seg.len; i++, j++) {
            const float * kj = seg.k + i * width + h * head_dim;
            for (int64_t d = 0; d < head_dim; d += 32) _mm512_storeu_si512(keys + j * pairs + d / 2, bf16_words<Dot>(kj + d, sc));
            const float * vj = seg.v + i * width + h * head_dim;
            const int shift = (j & 1) ? 16 : 0;
            uint32_t * vw = vt + (j / 2) * head_dim;
            for (int64_t d = 0; d < head_dim; d += 16) {
                const __m256i b = Dot::narrow(_mm512_mul_ps(_mm512_loadu_ps(vj + d), sc));
                const __m512i w = _mm512_sll_epi32(_mm512_cvtepu16_epi32(b), _mm_cvtsi32_si128(shift));
                if (shift) {
                    _mm512_storeu_si512(vw + d, _mm512_or_si512(_mm512_loadu_si512(vw + d), w));
                } else {
                    _mm512_storeu_si512(vw + d, w);
                }
            }
        }
    }
    const int64_t n_kv = j;
    for (; j < padded; j++) {
        for (int64_t p = 0; p < pairs; p++) keys[j * pairs + p] = 0;
    }
    if (n_kv % 2) {
        uint32_t * vw = vt + (n_kv / 2) * head_dim;
        for (int64_t d = 0; d < head_dim; d++) vw[d] &= 0xffffu;
    }
    // [key][pair] to [block of 32][pair][key], 16 keys and 16 pairs at a time.
    for (int64_t g = 0; g < padded / 16; g++) {
        const int64_t block = g / 2, half = g % 2;
        for (int64_t p0 = 0; p0 < pairs; p0 += 16) {
            transpose16x16<false>(reinterpret_cast<const float *>(keys + g * 16 * pairs + p0), pairs,
                                  reinterpret_cast<float *>(kt + (block * pairs + p0) * 32 + half * 16), 32, _mm512_set1_ps(1.0f));
        }
    }
}

template <class Dot, int V, int R>
void weigh_values_bf16(const uint32_t * const * e, int64_t nr, const uint32_t * vt, int64_t n_pairs, const float * inv,
                       float * const * y) {
    __m512 out[R][V];
    UNROLL for (int r = 0; r < R; r++) {
        UNROLL for (int c = 0; c < V; c++) out[r][c] = _mm512_setzero_ps();
    }
    for (int64_t j = 0; j < n_pairs; j++) {
        __m512i vj[V];
        UNROLL for (int c = 0; c < V; c++) vj[c] = _mm512_loadu_si512(vt + j * V * 16 + c * 16);
        UNROLL for (int r = 0; r < R; r++) {
            const __m512i p = _mm512_set1_epi32((int) e[r][j]);
            UNROLL for (int c = 0; c < V; c++) out[r][c] = Dot::add(out[r][c], p, vj[c]);
        }
    }
    UNROLL for (int r = 0; r < R; r++) {
        if (r >= nr) break;
        const __m512 scale = _mm512_set1_ps(inv[r]);
        UNROLL for (int c = 0; c < V; c++) _mm512_storeu_ps(y[r] + 16 * c, _mm512_mul_ps(out[r][c], scale));
    }
}

template <class Dot> void score_and_weigh_bf16(const float * q, int64_t r0, int64_t nr, int64_t width, int64_t h, int64_t head_dim, float scale,
                          const uint32_t * kt, const uint32_t * vt, int64_t n_kv, int64_t padded, float * s, uint32_t * e, float * y) {
    constexpr int64_t kQ = 12;
    const int64_t pairs = head_dim / 2;
    alignas(64) uint32_t ql[kQ * 64];
    const __m512 sc = _mm512_set1_ps(scale);
    for (int64_t rr = 0; rr < kQ; rr++) {
        const float * src = q + (r0 + std::min(rr, nr - 1)) * width + h * head_dim;
        for (int64_t d = 0; d < head_dim; d += 32) _mm512_store_si512(ql + rr * pairs + d / 2, bf16_words<Dot>(src + d, sc));
    }
    for (int64_t j = 0; j < padded; j += 32) {
        __m512 acc0[kQ], acc1[kQ];
        UNROLL for (int rr = 0; rr < kQ; rr++) acc0[rr] = acc1[rr] = _mm512_setzero_ps();
        const uint32_t * block = kt + j * pairs;
        for (int64_t p = 0; p < pairs; p++) {
            const __m512i k0 = _mm512_loadu_si512(block + p * 32);
            const __m512i k1 = _mm512_loadu_si512(block + p * 32 + 16);
            UNROLL for (int rr = 0; rr < kQ; rr++) {
                const __m512i x = _mm512_set1_epi32((int) ql[rr * pairs + p]);
                acc0[rr] = Dot::add(acc0[rr], x, k0);
                acc1[rr] = Dot::add(acc1[rr], x, k1);
            }
        }
        UNROLL for (int rr = 0; rr < kQ; rr++) {
            _mm512_storeu_ps(s + rr * padded + j, acc0[rr]);
            _mm512_storeu_ps(s + rr * padded + j + 16, acc1[rr]);
        }
    }
    float inv[kQ];
    uint16_t * eh = reinterpret_cast<uint16_t *>(e);
    for (int64_t rr = 0; rr < nr; rr++) {
        float * sr = s + rr * padded;
        uint16_t * er = eh + rr * padded;
        __m512 most = _mm512_set1_ps(-INFINITY);
        for (int64_t j = 0; j < n_kv; j += 16) most = _mm512_max_ps(most, _mm512_mask_loadu_ps(most, lanes(n_kv - j), sr + j));
        const __m512 m = _mm512_set1_ps(_mm512_reduce_max_ps(most));
        __m512 sum = _mm512_setzero_ps();
        for (int64_t j = 0; j < padded; j += 16) {
            const __mmask16 l = lanes(n_kv - j);
            const __m512 ev = _mm512_maskz_mov_ps(l, exp_ps(_mm512_sub_ps(_mm512_loadu_ps(sr + j), m)));
            const __m256i b = Dot::narrow(ev);
            _mm256_storeu_si256(reinterpret_cast<__m256i *>(er + j), b);
            sum = _mm512_add_ps(sum, _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(b), 16)));
        }
        inv[rr] = 1.0f / _mm512_reduce_add_ps(sum);
    }
    const int64_t n_pairs = (n_kv + 1) / 2;
    for (int64_t g = 0; g < nr; g += 6) {
        const int64_t ng = std::min<int64_t>(6, nr - g);
        const uint32_t * er[6];
        float * yr[6];
        for (int64_t rr = 0; rr < 6; rr++) {
            const int64_t r = g + std::min(rr, ng - 1);
            er[rr] = e + r * (padded / 2);
            yr[rr] = y + (r0 + r) * width + h * head_dim;
        }
        if (head_dim == 32) weigh_values_bf16<Dot, 2, 6>(er, ng, vt, n_pairs, inv + g, yr);
        else weigh_values_bf16<Dot, 4, 6>(er, ng, vt, n_pairs, inv + g, yr);
    }
}

template <class Dot> void attention_bf16(const float * q, int64_t n_q, const KvSegment * segs, int n_segs, int64_t heads, int64_t head_dim,
                    float scale, float * y) {
    if (head_dim != 32 && head_dim != 64) throw std::logic_error("the BF16 attention takes heads of 32 or 64 values");
    int64_t n_kv = 0;
    for (int s = 0; s < n_segs; s++) n_kv += segs[s].len;
    constexpr int64_t kQ = 12;
    const int64_t width = heads * head_dim, padded = (n_kv + 31) / 32 * 32, pairs = head_dim / 2;
    parallel_for(heads, [&](int64_t h) {
        auto & keys = t_ab_keys, & kt = t_ab_kt, & vt = t_ab_vt;
        auto & s = t_ab_s;
        auto & e = t_ab_e;
        keys.resize((size_t) (padded * pairs));
        kt.resize((size_t) (padded * pairs));
        vt.assign((size_t) (padded / 2 * head_dim), 0u);
        s.resize((size_t) (kQ * padded));
        e.resize((size_t) (kQ * padded / 2));
        pack_head_kv_bf16<Dot>(segs, n_segs, width, h, head_dim, padded, keys.data(), kt.data(), vt.data());
        for (int64_t r0 = 0; r0 < n_q; r0 += kQ) {
            score_and_weigh_bf16<Dot>(q, r0, std::min(kQ, n_q - r0), width, h, head_dim, scale, kt.data(), vt.data(), n_kv, padded,
                                 s.data(), e.data(), y);
        }
    });
}

}  // namespace irodori::avx512
