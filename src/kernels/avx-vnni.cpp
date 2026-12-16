// The int8 products of the AVX-VNNI set on vpdpbusd of 256 bits, the one file built for AVX-VNNI: it runs only on
// weights avx2::pack_vnni packed, which the set is chosen for when the CPU has it.

#include <immintrin.h>

#include "avx2-int8.h"

namespace irodori::avx2 {

namespace {

/**
 * Four unsigned bytes of the input, offset by 128, against four signed ones of a weight in each lane: the sums start
 * from -128 times the weights' sums, so that they are the signed products' exactly.
 */
struct VnniDot {
    // 6 rows by 2 vectors: 12 accumulators, two weight vectors and the input.
    static constexpr int kRows = 6;
    static __m256i init(const Packed & w, size_t at) { return _mm256_loadu_si256(reinterpret_cast<const __m256i *>(w.sums.data() + at)); }
    static int32_t init1(const Packed & w, size_t at) { return w.sums[at]; }
    static __m256i dot(__m256i acc, __m256i x, __m256i w) { return _mm256_dpbusd_avx_epi32(acc, x, w); }
    template <int C> static void step(__m256i (&acc)[C], __m256i x, const __m256i (&w)[C]) {
        AVX2_UNROLL for (int c = 0; c < C; c++) acc[c] = _mm256_dpbusd_avx_epi32(acc[c], x, w[c]);
    }
};

}  // namespace

void run_int8_tile_vnni(const Product & p, int64_t r_begin, int64_t r_end, int64_t t, const void * zeros, const float * zero_scale) {
    int8_tile<VnniDot>(p, r_begin, r_end, t, zeros, zero_scale);
}

void run_out1_int8_vnni(const Product & p, int64_t r_begin, int64_t r_end, const void * zeros, const float * zero_scale) {
    out1_int8<VnniDot>(p, r_begin, r_end, zeros, zero_scale);
}

}  // namespace irodori::avx2
