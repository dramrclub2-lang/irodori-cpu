#include "avx512-attention-bf16.h"
#include "avx512-bf16.h"
#include "avx512-int8.h"

namespace irodori::avx512 {

struct Signed {
    static constexpr int rows = 4;
    static constexpr bool offset = false;

    // Undo the unsigned offset. With the sign of x on w, each pair is at most 2 * 127^2, so vpmaddubsw never saturates.
    static __m512i add(__m512i acc, __m512i u, __m512i w) {
        const __m512i x = _mm512_xor_si512(u, _mm512_set1_epi8(-128));
        const __m512i signed_w = _mm512_mask_sub_epi8(w, _mm512_movepi8_mask(x), _mm512_setzero_si512(), w);
        const __m512i pairs = _mm512_maddubs_epi16(_mm512_abs_epi8(x), signed_w);
        return _mm512_add_epi32(acc, _mm512_madd_epi16(pairs, _mm512_set1_epi16(1)));
    }
};

void run_skx_int8(const Product & p, int64_t r_begin, int64_t r_end, int64_t t_begin, int64_t t_end, const void * zeros,
                  const float * zero_scale) {
    if (p.w->out == 1 && p.y_stride == 1) return out1_int8<Signed>(p, r_begin, r_end, zeros, zero_scale);
    for (int64_t t = t_begin; t < t_end; t++) run_int8_tile<Signed>(p, r_begin, r_end, t, zeros, zero_scale);
}

struct Widen {
    static __m256i narrow(__m512 x) { return avx512::narrow(x); }
    static __m512i pair(__m512 hi, __m512 lo) {
        return _mm512_inserti64x4(_mm512_castsi256_si512(narrow(lo)), narrow(hi), 1);
    }
    static __m512 add(__m512 acc, __m512i a, __m512i b) { return dot_bf16(acc, a, b); }
};

void run_skx_bf16(const Product & p, int64_t r_begin, int64_t r_end, int64_t t_begin, int64_t t_end, const void * zeros,
                  const float * zero_scale) {
    bf16_rows<Widen>(p, r_begin, r_end, t_begin, t_end, zeros, zero_scale);
}

void skx_attention(const float * q, int64_t n_q, const KvSegment * segs, int n_segs, int64_t heads, int64_t head_dim,
                   float scale, float * y) {
    attention_bf16<Widen>(q, n_q, segs, n_segs, heads, head_dim, scale, y);
}

void release_bf16_attention() {
    std::vector<uint32_t>().swap(t_ab_keys);
    std::vector<uint32_t>().swap(t_ab_kt);
    std::vector<uint32_t>().swap(t_ab_vt);
    std::vector<float>().swap(t_ab_s);
    std::vector<uint32_t>().swap(t_ab_e);
}

}  // namespace irodori::avx512
