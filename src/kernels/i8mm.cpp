// The i8mm set: the neon set with the int8 matrix product and BF16's instructions, float32 as there.

#include "neon-products.h"

namespace irodori {

namespace neon {

void run_neon_f32(const Block & b);
void run_neon_f16(const Block & b);
void run_dotprod_int8(const Block & b);
void run_i8mm_int8(const Block & b);
void run_bfmmla(const Block & b);
void run_bfmlal(const Block & b);
void dot_dotprod_int8(const int8_t * const * x, int n, const int8_t * w, int64_t in, int32_t * sums);

// The matrix instructions are for cores that run them as fast as the others, as Arm's do. On one core of an Apple M5
// (2026-12-16) bfmmla runs at 73 GFLOPS where fmla, bfmlalb and bfmlalt run at 129 (bench/peak-arm.cpp), and smmla does
// the work of sdot, whose tile ran at 523 G operations a second where smmla's ran at 496. IRODORI_MMLA builds the matrix
// tiles there too, to check them.
extern const Isa kI8mm;
#if defined(__APPLE__) && !defined(IRODORI_MMLA)
const Isa kI8mm = {"i8mm", {6, 16, 1}, {6, 16, 2}, {6, 16, 4}, Form::BF16, run_neon_f32, run_neon_f16, run_bfmlal,
                   run_dotprod_int8, run_neon_q8, nullptr, nullptr, nullptr, dot_dotprod_int8};
#else
const Isa kI8mm = {"i8mm", {6, 16, 1}, {6, 16, 4}, {6, 16, 8}, Form::BF16, run_neon_f32, run_neon_f16, run_bfmmla,
                   run_i8mm_int8, run_neon_q8, nullptr, nullptr, nullptr, dot_dotprod_int8};
#endif

}  // namespace neon

const Kernels & i8mm_kernels() { return neon::kernels_of<neon::kI8mm>(); }

}  // namespace irodori
