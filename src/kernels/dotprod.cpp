// The dotprod set: the neon set with sdot's int8 tiles, float32 and BF16 as there.

#include "neon-products.h"

namespace irodori {

namespace neon {

void run_neon_f32(const Block & b);
void run_neon_f16(const Block & b);
void run_neon_bf16(const Block & b);
void run_dotprod_int8(const Block & b);
void dot_dotprod_int8(const int8_t * const * x, int n, const int8_t * w, int64_t in, int32_t * sums);

extern const Isa kDotprod;
const Isa kDotprod = {"dotprod", {6, 16, 1}, {6, 16, 1}, {6, 16, 4}, Form::BF16Wide, run_neon_f32, run_neon_f16, run_neon_bf16,
                      run_dotprod_int8, run_neon_q8, nullptr, nullptr, nullptr, dot_dotprod_int8};

}  // namespace neon

const Kernels & dotprod_kernels() { return neon::kernels_of<neon::kDotprod>(); }

}  // namespace irodori
