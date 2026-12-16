#include "avx512-int8.h"

namespace irodori::avx512 {

namespace {

// vpdpbusd by its intrinsic. An inline asm with a "+v" operand, which GCC 14 ran 1.3% faster in the codec, made GCC
// 11 (CI's, which builds the releases) keep all 24 accumulators on the stack, a load and a store around every
// vpdpbusd: 0.1.6's release ran its int8 products at 0.44 of the speed, the whole worker at 0.6 of 0.1.5's on Muse and
// the development machine. With the intrinsic, GCC 11, 12, 13 and 14 and clang 18 ran within 1.5% of each other
// (development machine, 2026-12-15).
struct Vnni {
    static constexpr int rows = kRows8;
    static constexpr bool offset = true;
    static __m512i add(__m512i acc, __m512i a, __m512i b) { return _mm512_dpbusd_epi32(acc, a, b); }
};

}  // namespace

void run_vnni(const Product & p, int64_t r_begin, int64_t r_end, int64_t t_begin, int64_t t_end, const void * zeros,
              const float * zero_scale) {
    if (p.w->out == 1 && p.y_stride == 1) return out1_int8<Vnni>(p, r_begin, r_end, zeros, zero_scale);
    for (int64_t t = t_begin; t < t_end; t++) run_int8_tile<Vnni>(p, r_begin, r_end, t, zeros, zero_scale);
}

}  // namespace irodori::avx512
